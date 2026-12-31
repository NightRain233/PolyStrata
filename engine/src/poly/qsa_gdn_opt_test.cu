// src/poly/qsa_gdn_opt_test.cu - Standalone GPU parity test suite for Track P2-C opt-in kernels:
//   1. STRATA_QSA_V3: QSA v3 warp TC prompt attention + TC verify_attn / attn_chunk_v2 (FP16/Q8_0/NVFP4) + fused gate/Q8_1
//   2. STRATA_POLY_FDEC_XOR: XOR-swizzled HD=256 NTL=1/2 dense GQA decode (FP16/Q8_0/NVFP4) + ml_out merge
//   3. STRATA_POLY_GDN_PROMPT: NInfer-style fused chunk-16 GDN prompt recurrence (HV=32/48, sigmoid/SiLU, strided inputs)
//   4. STRATA_QSA_SELECT_V2: Register/BF16/3xTF32 QSA scoring + partitioned prompt top-k + cluster/reg/wide decode top-k
#include "cuda_hw_topo.hpp"
#include "fattn.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "qwen4_qsa_score_f16acc_ada.hpp"
#include "qwen4_qsa_score_v3_ldm.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

using namespace strata::poly;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

// Deterministic cross-platform RNG (Box-Muller from raw mt19937 output).
double u01(std::mt19937& rng) { return (rng() + 0.5) / 4294967296.0; }
float randn(std::mt19937& rng, float sd = 1.0f) {
    const double u = u01(rng), v = u01(rng);
    return (float) (sd * std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
}

std::vector<float> make_randn(size_t n, std::mt19937& rng, float sd = 1.0f) {
    std::vector<float> out(n);
    for (float& x : out) x = randn(rng, sd);
    return out;
}

template <typename T>
T* d_alloc(size_t count) {
    T* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(1, count) * sizeof(T)), "cudaMalloc");
    return p;
}

template <typename T>
T* d_upload(const std::vector<T>& h) {
    T* p = d_alloc<T>(h.size());
    if (!h.empty()) ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    return p;
}

template <typename T>
std::vector<T> d_download(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n) ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    return h;
}

struct DiffStats {
    float max_abs = 0.0f;
    float max_ref = 0.0f;
    double cosine = 1.0;
    int nans = 0;
};

DiffStats compare_vec(const std::vector<float>& got, const std::vector<float>& ref) {
    DiffStats s{};
    if (got.size() != ref.size()) fail("size mismatch in compare_vec");
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++s.nans;
            continue;
        }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > s.max_abs) s.max_abs = d;
        const float ar = std::fabs(ref[i]);
        if (ar > s.max_ref) s.max_ref = ar;
        dot += (double) got[i] * ref[i];
        ng += (double) got[i] * got[i];
        nr += (double) ref[i] * ref[i];
    }
    if (ng > 0.0 && nr > 0.0) s.cosine = dot / std::sqrt(ng * nr);
    return s;
}

// Reconstruct Q8_1 blocks (block_q8_1: half2 ds + int8_t qs[32], 36 bytes per 32 floats) to float for parity check.
std::vector<float> dequant_q8_1_bytes(const std::vector<uint8_t>& buf, size_t n_floats) {
    std::vector<float> out(n_floats);
    const size_t n_blk = n_floats / 32;
    for (size_t b = 0; b < n_blk; ++b) {
        const uint8_t* p = buf.data() + b * 36;
        uint16_t d_bits;
        std::memcpy(&d_bits, p, 2);
        const float d = __half2float(__ushort_as_half(d_bits));
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 4);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float) qs[j];
    }
    return out;
}

float fp64_sparse_attn_one(const std::vector<float>& q, const std::vector<float>& k_deq,
                           const std::vector<float>& v_deq, const std::vector<int32_t>& sel, int sel_n,
                           int row, int head, int dim, int n_head, int n_kv, float scale, int ring, int out_d) {
    const int g = n_head / n_kv;
    const int kvh = head / g;
    const float* qp = q.data() + ((size_t) row * n_head + head) * dim;
    if (sel_n <= 0) return 0.0f;
    std::vector<double> sc(sel_n);
    double mx = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < sel_n; ++i) {
        int id = sel[i];
        if (ring > 0) id %= ring;
        const float* kp = k_deq.data() + ((size_t) id * n_kv + kvh) * dim;
        double dot = 0.0;
        for (int d = 0; d < dim; ++d) dot += (double) qp[d] * kp[d];
        sc[i] = dot * scale;
        if (sc[i] > mx) mx = sc[i];
    }
    double sum = 0.0, acc = 0.0;
    for (int i = 0; i < sel_n; ++i) {
        const double w = std::exp(sc[i] - mx);
        sum += w;
        int id = sel[i];
        if (ring > 0) id %= ring;
        const float* vp = v_deq.data() + ((size_t) id * n_kv + kvh) * dim;
        acc += w * vp[out_d];
    }
    return sum > 0.0 ? (float) (acc / sum) : 0.0f;
}

// ============================================================================
// Test 0: Default-ON + rollback override contract
// ============================================================================
void test_default_on_and_override() {
    auto unset = [](const char* k) {
        const char* v = std::getenv(k);
        return !v || !v[0];
    };
    if (unset("STRATA_QSA_V3") && !q4_qsa_v3_enabled()) fail("STRATA_QSA_V3 disabled by default");
    if (unset("STRATA_POLY_FDEC_XOR") && !fdec_xor_enabled()) fail("STRATA_POLY_FDEC_XOR disabled by default");
    if (unset("STRATA_POLY_GDN_PROMPT") && !q4_gdn_prompt_enabled()) fail("STRATA_POLY_GDN_PROMPT disabled by default");
    if (unset("STRATA_QSA_SELECT_V2") && !q4_qsa_select_v2_enabled()) fail("STRATA_QSA_SELECT_V2 disabled by default");
    q4_qsa_v3_override(0);
    fdec_xor_override(0);
    q4_gdn_prompt_override(0);
    q4_qsa_select_v2_override(0);
    if (q4_qsa_v3_enabled() || fdec_xor_enabled() || q4_gdn_prompt_enabled() || q4_qsa_select_v2_enabled())
        fail("override(0) failed to disable QSA/GDN/FDEC flags");
    q4_qsa_v3_override(-1);
    fdec_xor_override(-1);
    q4_gdn_prompt_override(-1);
    q4_qsa_select_v2_override(-1);
    std::printf("[PASS] test_default_on_and_override\n");
}

// ============================================================================
// Test 1: QSA v3 Warp TC Attention + TC verify_attn + attn_chunk_v2 + fattn_nvfp4_v3
// ============================================================================
void test_qsa_v3(std::mt19937& rng, cudaStream_t st) {
    constexpr int dim = 256;
    constexpr int n_head = 16;
    constexpr int n_kv = 2;
    constexpr int width = n_kv * dim;
    constexpr int kv_rows = 2200;
    const float scale = 1.0f / std::sqrt((float) dim);

    // Build synthetic K/V and populate FP16, interleaved Q8_0 (rs = 2 * width), and unrotated NVFP4-G16 caches.
    const auto h_kf = make_randn((size_t) kv_rows * width, rng, 0.7f);
    const auto h_vf = make_randn((size_t) kv_rows * width, rng, 0.7f);
    float* d_kf = d_upload(h_kf);
    float* d_vf = d_upload(h_vf);

    uint16_t* d_k16 = d_alloc<uint16_t>((size_t) kv_rows * width);
    uint16_t* d_v16 = d_alloc<uint16_t>((size_t) kv_rows * width);
    store_f16(d_kf, d_k16, width, 0, kv_rows, st);
    store_f16(d_vf, d_v16, width, 0, kv_rows, st);

    // Interleaved Q8_0 stride rs = 2 * width (tests non-default Kvq8::rs handling!).
    const size_t rs_q8 = (size_t) 2 * width;
    int8_t* d_kq8_c = d_alloc<int8_t>((size_t) kv_rows * rs_q8);
    uint16_t* d_kq8_s = d_alloc<uint16_t>((size_t) kv_rows * (rs_q8 / 32));
    int8_t* d_vq8_c = d_alloc<int8_t>((size_t) kv_rows * rs_q8);
    uint16_t* d_vq8_s = d_alloc<uint16_t>((size_t) kv_rows * (rs_q8 / 32));
    ck(cudaMemset(d_kq8_c, 0x55, (size_t) kv_rows * rs_q8), "memset kq8");
    ck(cudaMemset(d_vq8_c, 0x55, (size_t) kv_rows * rs_q8), "memset vq8");
    store_q8(d_kf, d_kq8_c, d_kq8_s, width, 0, kv_rows, st, rs_q8);
    store_q8(d_vf, d_vq8_c, d_vq8_s, width, 0, kv_rows, st, rs_q8);
    const Kvq8 kq8{d_kq8_c, d_kq8_s, rs_q8, 0};
    const Kvq8 vq8{d_vq8_c, d_vq8_s, rs_q8, 0};

    const size_t nvfp4_row_b = kv_nvfp4_bytes_per_row(n_kv, dim);
    uint8_t* d_k4 = d_alloc<uint8_t>((size_t) kv_rows * nvfp4_row_b);
    uint8_t* d_v4 = d_alloc<uint8_t>((size_t) kv_rows * nvfp4_row_b);
    q4_kv_store_nvfp4(d_kf, d_vf, d_k4, d_v4, n_kv, dim, 0, kv_rows, st, 0);
    ck(cudaStreamSynchronize(st), "sync caches");

    // Host FP16 dequantized K/V for exact FP64 reference spot checks.
    const auto h_k16_raw = d_download(d_k16, (size_t) kv_rows * width);
    const auto h_v16_raw = d_download(d_v16, (size_t) kv_rows * width);
    std::vector<float> h_k16_deq(h_k16_raw.size()), h_v16_deq(h_v16_raw.size());
    for (size_t i = 0; i < h_k16_raw.size(); ++i) {
        h_k16_deq[i] = __half2float(__ushort_as_half(h_k16_raw[i]));
        h_v16_deq[i] = __half2float(__ushort_as_half(h_v16_raw[i]));
    }

    constexpr int max_rows = 129;
    constexpr int sel_cap = 2051;
    const size_t part_floats = 16ull << 20;
    float* d_part = d_alloc<float>(part_floats);
    float* d_out_ref = d_alloc<float>((size_t) max_rows * n_head * dim);
    float* d_out_v3 = d_alloc<float>((size_t) max_rows * n_head * dim);
    const size_t q8_bytes = (size_t) max_rows * strata::kernels::native_q8_1_bytes(n_head * dim);
    uint8_t* d_q8_ref = d_alloc<uint8_t>(q8_bytes);
    uint8_t* d_q8_v3 = d_alloc<uint8_t>(q8_bytes);

    struct SparseCase {
        int rows;
        int sel_n;
        int ring;
        int mode;   // 1 = verify_attn/prompt_warp, 2 = attn_chunk_v2/prompt_warp
    };
    const SparseCase cases[] = {
        {1, 1, 0, 1},       {1, 7, 0, 1},      {1, 31, 0, 1},      {1, 32, 0, 1},
        {1, 33, 0, 1},      {1, 2051, 0, 1},   {1, 2051, 2048, 1}, {2, 127, 0, 1},
        {7, 513, 0, 1},     {8, 2051, 0, 1},   {16, 2051, 0, 1},   {1, 2051, 0, 2},
        {4, 513, 0, 2},     {8, 2051, 0, 2},   {16, 2051, 0, 2},   {17, 32, 0, 1},
        {33, 127, 0, 1},    {64, 513, 0, 1},   {129, 2051, 0, 1},  {1, 0, 0, 1},
        {8, 0, 0, 2},       {32, 0, 0, 1},
    };

    for (const auto& tc : cases) {
        const auto h_q = make_randn((size_t) tc.rows * n_head * dim, rng, 0.8f);
        // QG interleaved [rows, n_head, 2 * dim] (first dim=q, second dim=gate)
        const auto h_qg = make_randn((size_t) tc.rows * n_head * 2 * dim, rng, 1.0f);
        std::vector<int32_t> h_sel((size_t) tc.rows * sel_cap, 0);
        std::vector<int32_t> h_cnt(tc.rows, 0);
        for (int r = 0; r < tc.rows; ++r) {
            const int cnt = (tc.sel_n == 0) ? 0 : std::max(1, tc.sel_n - (r % 5));
            h_cnt[r] = cnt;
            const int pool_lim = tc.ring > 0 ? (tc.ring + 100) : kv_rows;
            std::vector<int32_t> pool(pool_lim);
            std::iota(pool.begin(), pool.end(), 0);
            // Pick `cnt` sorted distinct positions deterministically.
            const int step = std::max(1, pool_lim / std::max(1, cnt));
            for (int i = 0; i < cnt; ++i) {
                const int id = std::min(pool_lim - 1, (i * step + (r * 7) % step) % pool_lim);
                h_sel[(size_t) r * sel_cap + i] = id;
            }
            std::sort(h_sel.begin() + (size_t) r * sel_cap, h_sel.begin() + (size_t) r * sel_cap + cnt);
        }

        float* d_q = d_upload(h_q);
        float* d_qg = d_upload(h_qg);
        int32_t* d_sel = d_upload(h_sel);
        int32_t* d_cnt = d_upload(h_cnt);
        const size_t n_out = (size_t) tc.rows * n_head * dim;
        const size_t q8_b_here = (size_t) tc.rows * strata::kernels::native_q8_1_bytes(n_head * dim);

        for (int kv_mode = 0; kv_mode < 3; ++kv_mode) {
            // 1) Stock reference (STRATA_QSA_V3=0)
            q4_qsa_v3_override(0);
            ck(cudaMemsetAsync(d_out_ref, 0, n_out * 4, st), "zero ref");
            if (kv_mode == 0) {
                q4_qsa_attend(d_q, d_k16, d_v16, Kvq8{}, Kvq8{}, d_sel, sel_cap, d_cnt, d_out_ref, d_part, part_floats,
                              dim, n_head, n_kv, tc.rows, scale, tc.ring, st);
            } else if (kv_mode == 1) {
                q4_qsa_attend(d_q, nullptr, nullptr, kq8, vq8, d_sel, sel_cap, d_cnt, d_out_ref, d_part, part_floats,
                              dim, n_head, n_kv, tc.rows, scale, tc.ring, st);
            } else {
                q4_qsa_attend_nvfp4(d_q, d_k4, d_v4, d_sel, sel_cap, d_cnt, d_out_ref, d_part, part_floats,
                                    dim, n_head, n_kv, tc.rows, scale, tc.ring, st);
            }

            // 2) QSA v3 ungated
            q4_qsa_v3_override(tc.mode);
            ck(cudaMemsetAsync(d_out_v3, 0, n_out * 4, st), "zero v3");
            const bool ok_ung = q4_qsa_attend_v3(
                d_q, kv_mode == 0 ? d_k16 : nullptr, kv_mode == 0 ? d_v16 : nullptr,
                kv_mode == 1 ? kq8 : Kvq8{}, kv_mode == 1 ? vq8 : Kvq8{},
                kv_mode == 2 ? d_k4 : nullptr, kv_mode == 2 ? d_v4 : nullptr,
                d_sel, sel_cap, d_cnt, d_out_v3, d_part, part_floats,
                dim, n_head, n_kv, tc.rows, scale, tc.ring, st, nullptr, nullptr);
            if (!ok_ung) fail("q4_qsa_attend_v3 returned false on supported shape");
            ck(cudaStreamSynchronize(st), "sync v3 ung");

            const auto h_ref = d_download(d_out_ref, n_out);
            const auto h_v3 = d_download(d_out_v3, n_out);
            const auto st_ung = compare_vec(h_v3, h_ref);
            // FP16 TC MMA vs FP32 SIMT has ~2e-3 tolerance; empty sel_count==0 must be exact 0.0f with 0 NaNs.
            const float tol = (tc.sel_n == 0) ? 0.0f : (kv_mode == 0 ? 5e-3f : 8e-3f);
            if (st_ung.nans > 0 || st_ung.max_abs > tol) {
                std::fprintf(stderr,
                             "FAIL QSA_V3 ungated kv=%d mode=%d rows=%d sel=%d ring=%d: max_abs=%.6g nans=%d cos=%.6f\n",
                             kv_mode, tc.mode, tc.rows, tc.sel_n, tc.ring, st_ung.max_abs, st_ung.nans, st_ung.cosine);
                std::exit(1);
            }
            // Spot-check FP16 against FP64 host reference on first row.
            if (kv_mode == 0 && tc.sel_n > 0) {
                std::vector<int32_t> sel0(h_sel.begin(), h_sel.begin() + h_cnt[0]);
                for (int h = 0; h < n_head; h += 5) {
                    const float ref64 = fp64_sparse_attn_one(h_q, h_k16_deq, h_v16_deq, sel0, h_cnt[0],
                                                             0, h, dim, n_head, n_kv, scale, tc.ring, (h * 13) % dim);
                    const float got = h_v3[(size_t) h * dim + (h * 13) % dim];
                    if (std::fabs(got - ref64) > 5e-3f) {
                        std::fprintf(stderr, "FAIL QSA_V3 FP64 spot check: got=%.6g ref64=%.6g\n", got, ref64);
                        std::exit(1);
                    }
                }
            }

            // 3) Fused sigmoid gate + Q8_1 quantization vs stock (q4_mul_sigmoid_q8_1 + mul_sigmoid)
            if (tc.sel_n > 0) {
                ck(cudaMemsetAsync(d_out_v3, 0, n_out * 4, st), "zero v3g");
                ck(cudaMemsetAsync(d_q8_v3, 0, q8_b_here, st), "zero q8v3");
                ck(cudaMemsetAsync(d_q8_ref, 0, q8_b_here, st), "zero q8ref");
                q4_mul_sigmoid_q8_1(d_out_ref, d_qg, d_q8_ref, dim, n_head, tc.rows, st);
                mul_sigmoid(d_out_ref, d_qg + dim, dim, tc.rows * n_head, 2 * dim, false, st);

                const bool ok_g = q4_qsa_attend_v3(
                    d_q, kv_mode == 0 ? d_k16 : nullptr, kv_mode == 0 ? d_v16 : nullptr,
                    kv_mode == 1 ? kq8 : Kvq8{}, kv_mode == 1 ? vq8 : Kvq8{},
                    kv_mode == 2 ? d_k4 : nullptr, kv_mode == 2 ? d_v4 : nullptr,
                    d_sel, sel_cap, d_cnt, d_out_v3, d_part, part_floats,
                    dim, n_head, n_kv, tc.rows, scale, tc.ring, st, d_qg, d_q8_v3);
                if (!ok_g) fail("q4_qsa_attend_v3 fused gate+Q8_1 returned false");
                ck(cudaStreamSynchronize(st), "sync v3 gate");

                const auto st_g = compare_vec(d_download(d_out_v3, n_out), d_download(d_out_ref, n_out));
                const auto q8_r = dequant_q8_1_bytes(d_download(d_q8_ref, q8_b_here), n_out);
                const auto q8_v = dequant_q8_1_bytes(d_download(d_q8_v3, q8_b_here), n_out);
                const auto st_q8 = compare_vec(q8_v, q8_r);
                if (st_g.nans > 0 || st_g.max_abs > tol || st_q8.nans > 0 || st_q8.max_abs > 0.03f) {
                    std::fprintf(stderr,
                                 "FAIL QSA_V3 gated+Q8_1 kv=%d mode=%d rows=%d sel=%d: g_diff=%.6g q8_diff=%.6g\n",
                                 kv_mode, tc.mode, tc.rows, tc.sel_n, st_g.max_abs, st_q8.max_abs);
                    std::exit(1);
                }
            }
        }
        cudaFree(d_q);
        cudaFree(d_qg);
        cudaFree(d_sel);
        cudaFree(d_cnt);
    }

    // 4) Dense causal NVFP4 prompt: q4_fattn_nvfp4_v3 vs stock q4_attend_nvfp4 (+ fused gate + Q8_1).
    for (auto [pos, n] : std::vector<std::pair<int64_t, int>>{{0, 17}, {63, 64}, {512, 129}}) {
        const auto h_q = make_randn((size_t) n * n_head * dim, rng, 0.8f);
        const auto h_qg = make_randn((size_t) n * n_head * 2 * dim, rng, 1.0f);
        float* d_q = d_upload(h_q);
        float* d_qg = d_upload(h_qg);
        const size_t n_out = (size_t) n * n_head * dim;
        const size_t q8_b_here = (size_t) n * strata::kernels::native_q8_1_bytes(n_head * dim);

        q4_qsa_v3_override(0);
        ck(cudaMemsetAsync(d_out_ref, 0, n_out * 4, st), "zero dense ref");
        q4_attend_nvfp4(d_q, d_k4, d_v4, pos, n, d_out_ref, d_part, part_floats, dim, n_head, n_kv, scale, st);

        q4_qsa_v3_override(1);
        ck(cudaMemsetAsync(d_out_v3, 0, n_out * 4, st), "zero dense v3");
        if (!q4_fattn_nvfp4_v3(d_q, d_k4, d_v4, pos, n, d_out_v3, dim, n_head, n_kv, scale, st))
            fail("q4_fattn_nvfp4_v3 returned false");
        ck(cudaStreamSynchronize(st), "sync dense nvfp4 v3");
        const auto st_d = compare_vec(d_download(d_out_v3, n_out), d_download(d_out_ref, n_out));
        if (st_d.nans > 0 || st_d.max_abs > 8e-3f) {
            std::fprintf(stderr, "FAIL fattn_nvfp4_v3 pos=%lld n=%d: max_abs=%.6g nans=%d\n",
                         (long long) pos, n, st_d.max_abs, st_d.nans);
            std::exit(1);
        }

        // Gated + Q8_1
        q4_mul_sigmoid_q8_1(d_out_ref, d_qg, d_q8_ref, dim, n_head, n, st);
        mul_sigmoid(d_out_ref, d_qg + dim, dim, n * n_head, 2 * dim, false, st);
        if (!q4_fattn_nvfp4_v3(d_q, d_k4, d_v4, pos, n, d_out_v3, dim, n_head, n_kv, scale, st, d_qg, d_q8_v3))
            fail("q4_fattn_nvfp4_v3 gated returned false");
        ck(cudaStreamSynchronize(st), "sync dense nvfp4 v3 gate");
        const auto st_dg = compare_vec(d_download(d_out_v3, n_out), d_download(d_out_ref, n_out));
        const auto st_dq = compare_vec(dequant_q8_1_bytes(d_download(d_q8_v3, q8_b_here), n_out),
                                       dequant_q8_1_bytes(d_download(d_q8_ref, q8_b_here), n_out));
        if (st_dg.nans > 0 || st_dg.max_abs > 8e-3f || st_dq.max_abs > 0.03f) {
            std::fprintf(stderr, "FAIL fattn_nvfp4_v3 gated pos=%lld n=%d: g=%.6g q8=%.6g\n",
                         (long long) pos, n, st_dg.max_abs, st_dq.max_abs);
            std::exit(1);
        }
        cudaFree(d_q);
        cudaFree(d_qg);
    }

    q4_qsa_v3_override(-1);
    cudaFree(d_kf);
    cudaFree(d_vf);
    cudaFree(d_k16);
    cudaFree(d_v16);
    cudaFree(d_kq8_c);
    cudaFree(d_kq8_s);
    cudaFree(d_vq8_c);
    cudaFree(d_vq8_s);
    cudaFree(d_k4);
    cudaFree(d_v4);
    cudaFree(d_part);
    cudaFree(d_out_ref);
    cudaFree(d_out_v3);
    cudaFree(d_q8_ref);
    cudaFree(d_q8_v3);
    std::printf("[PASS] test_qsa_v3 (FP16/Q8_0+rs/NVFP4, verify_attn + attn_chunk_v2 + prompt_warp + fattn_nvfp4_v3 + gate/Q8_1 + sel=0)\n");
}

// ============================================================================
// Test 2: XOR-Swizzled HD=256 NTL=1/2 Dense GQA Decode (STRATA_POLY_FDEC_XOR)
// ============================================================================
void test_fdec_xor(std::mt19937& rng, cudaStream_t st) {
    constexpr int dim = 256;
    constexpr int n_kv = 2;
    constexpr int width = n_kv * dim;
    constexpr int kv_rows = 4200;
    const float scale = 1.0f / std::sqrt((float) dim);

    const auto h_kf = make_randn((size_t) kv_rows * width, rng, 0.7f);
    const auto h_vf = make_randn((size_t) kv_rows * width, rng, 0.7f);
    float* d_kf = d_upload(h_kf);
    float* d_vf = d_upload(h_vf);

    uint16_t* d_k16 = d_alloc<uint16_t>((size_t) kv_rows * width);
    uint16_t* d_v16 = d_alloc<uint16_t>((size_t) kv_rows * width);
    store_f16(d_kf, d_k16, width, 0, kv_rows, st);
    store_f16(d_vf, d_v16, width, 0, kv_rows, st);

    // Interleaved Q8_0 (rs = 2 * width)
    const size_t rs_q8 = (size_t) 2 * width;
    int8_t* d_kq8_c = d_alloc<int8_t>((size_t) kv_rows * rs_q8);
    uint16_t* d_kq8_s = d_alloc<uint16_t>((size_t) kv_rows * (rs_q8 / 32));
    int8_t* d_vq8_c = d_alloc<int8_t>((size_t) kv_rows * rs_q8);
    uint16_t* d_vq8_s = d_alloc<uint16_t>((size_t) kv_rows * (rs_q8 / 32));
    store_q8(d_kf, d_kq8_c, d_kq8_s, width, 0, kv_rows, st, rs_q8);
    store_q8(d_vf, d_vq8_c, d_vq8_s, width, 0, kv_rows, st, rs_q8);
    const Kvq8 kq8{d_kq8_c, d_kq8_s, rs_q8, 0};
    const Kvq8 vq8{d_vq8_c, d_vq8_s, rs_q8, 0};

    const size_t nvfp4_row_b = kv_nvfp4_bytes_per_row(n_kv, dim);
    uint8_t* d_k4 = d_alloc<uint8_t>((size_t) kv_rows * nvfp4_row_b);
    uint8_t* d_v4 = d_alloc<uint8_t>((size_t) kv_rows * nvfp4_row_b);
    q4_kv_store_nvfp4(d_kf, d_vf, d_k4, d_v4, n_kv, dim, 0, kv_rows, st, 0);
    ck(cudaStreamSynchronize(st), "sync fdec caches");

    const size_t work_floats = 16ull << 20;
    float* d_work = d_alloc<float>(work_floats);
    long long* d_at = d_alloc<long long>(2);

    for (int n_head : {16, 32}) {   // Group = 8 and Group = 16
        float* d_out_ref = d_alloc<float>((size_t) 4 * n_head * dim);
        float* d_out_xor = d_alloc<float>((size_t) 4 * n_head * dim);
        float* d_out_p1 = d_alloc<float>((size_t) 4 * n_head * dim);
        float* d_ml0 = d_alloc<float>((size_t) 4 * n_head * 2);
        float* d_ml1 = d_alloc<float>((size_t) 4 * n_head * 2);

        struct DecCase {
            int64_t pos;
            int n;
            bool whole;
            bool use_at;
        };
        const DecCase cases[] = {
            {0, 1, false, false},    {15, 2, false, false},   {63, 3, true, false},
            {2047, 1, false, true},  {2047, 4, false, false}, {4096, 2, false, true},
            {4096, 4, true, false},
        };

        for (const auto& tc : cases) {
            const auto h_q = make_randn((size_t) tc.n * n_head * dim, rng, 0.8f);
            float* d_q = d_upload(h_q);
            const long long at_val[2] = {(long long) tc.pos, 0};
            ck(cudaMemcpyAsync(d_at, at_val, sizeof(at_val), cudaMemcpyHostToDevice, st), "at");
            const long long* at_ptr = tc.use_at ? d_at : nullptr;
            const int room = tc.use_at ? (int) (tc.pos + tc.n + 64) : 0;
            const size_t n_out = (size_t) tc.n * n_head * dim;

            for (int kv_mode = 0; kv_mode < 3; ++kv_mode) {
                fdec_xor_override(0);
                ck(cudaMemsetAsync(d_out_ref, 0, n_out * 4, st), "zero ref");
                if (kv_mode == 0) {
                    attend(d_q, d_k16, d_v16, tc.pos, tc.n, d_work, tc.n, d_out_ref, dim, n_head, n_kv, scale, st,
                           0, 0, tc.whole, at_ptr, room, work_floats);
                } else if (kv_mode == 1) {
                    attend(d_q, nullptr, nullptr, tc.pos, tc.n, d_work, tc.n, d_out_ref, dim, n_head, n_kv, scale, st,
                           0, 0, tc.whole, at_ptr, room, work_floats, kq8, vq8);
                } else {
                    q4_attend_nvfp4(d_q, d_k4, d_v4, tc.pos, tc.n, d_out_ref, d_work, work_floats, dim, n_head, n_kv,
                                    scale, st, tc.whole, at_ptr, room, 0, nullptr);
                }

                fdec_xor_override(1);
                ck(cudaMemsetAsync(d_out_xor, 0, n_out * 4, st), "zero xor");
                bool ok = false;
                if (kv_mode == 0) {
                    ok = fdec_f16(d_q, d_k16, d_v16, tc.pos, tc.n, at_ptr, room, d_out_xor, dim, n_head, n_kv, scale,
                                  d_work, work_floats, st, tc.whole);
                } else if (kv_mode == 1) {
                    ok = fdec_q8(d_q, kq8, vq8, tc.pos, tc.n, at_ptr, room, d_out_xor, dim, n_head, n_kv, scale,
                                 d_work, work_floats, st, tc.whole);
                } else {
                    ok = fdec_nvfp4(d_q, d_k4, d_v4, tc.pos, tc.n, at_ptr, room, d_out_xor, dim, n_head, n_kv, scale,
                                    d_work, work_floats, st, tc.whole);
                }
                if (!ok) fail("fdec_xor returned false on supported HD=256 decode shape");
                ck(cudaStreamSynchronize(st), "sync fdec");

                const auto ds = compare_vec(d_download(d_out_xor, n_out), d_download(d_out_ref, n_out));
                if (ds.nans > 0 || ds.max_abs > 5e-3f) {
                    std::fprintf(stderr,
                                 "FAIL fdec_xor G=%d kv=%d pos=%lld n=%d whole=%d at=%d: max_abs=%.6g nans=%d\n",
                                 n_head / n_kv, kv_mode, (long long) tc.pos, tc.n, (int) tc.whole, (int) tc.use_at,
                                 ds.max_abs, ds.nans);
                    std::exit(1);
                }
            }
            cudaFree(d_q);
        }

        // Piece-merge ml_out parity: split 3000-row KV cache into [0..1500) + [1500..3000), merge with merge_attn_piece.
        {
            const int n = 2;
            const int half_rows = 1500;
            const auto h_q = make_randn((size_t) n * n_head * dim, rng, 0.8f);
            float* d_q = d_upload(h_q);
            const size_t n_out = (size_t) n * n_head * dim;
            for (int kv_mode = 0; kv_mode < 3; ++kv_mode) {
                // Full 3000-row reference (whole=true, pos=2999-n+1 so len = 3000)
                fdec_xor_override(1);
                if (kv_mode == 0) {
                    fdec_f16(d_q, d_k16, d_v16, 2 * half_rows - n, n, nullptr, 0, d_out_ref, dim, n_head, n_kv, scale,
                             d_work, work_floats, st, true);
                    fdec_f16(d_q, d_k16, d_v16, half_rows - n, n, nullptr, 0, d_out_xor, dim, n_head, n_kv, scale,
                             d_work, work_floats, st, true, d_ml0);
                    fdec_f16(d_q, d_k16 + (size_t) half_rows * width, d_v16 + (size_t) half_rows * width,
                             half_rows - n, n, nullptr, 0, d_out_p1, dim, n_head, n_kv, scale, d_work, work_floats,
                             st, true, d_ml1);
                } else if (kv_mode == 1) {
                    const Kvq8 kq_hi{d_kq8_c + (size_t) half_rows * rs_q8, d_kq8_s + (size_t) half_rows * (rs_q8 / 32), rs_q8, 0};
                    const Kvq8 vq_hi{d_vq8_c + (size_t) half_rows * rs_q8, d_vq8_s + (size_t) half_rows * (rs_q8 / 32), rs_q8, 0};
                    fdec_q8(d_q, kq8, vq8, 2 * half_rows - n, n, nullptr, 0, d_out_ref, dim, n_head, n_kv, scale,
                            d_work, work_floats, st, true);
                    fdec_q8(d_q, kq8, vq8, half_rows - n, n, nullptr, 0, d_out_xor, dim, n_head, n_kv, scale,
                            d_work, work_floats, st, true, d_ml0);
                    fdec_q8(d_q, kq_hi, vq_hi, half_rows - n, n, nullptr, 0, d_out_p1, dim, n_head, n_kv, scale,
                            d_work, work_floats, st, true, d_ml1);
                } else {
                    fdec_nvfp4(d_q, d_k4, d_v4, 2 * half_rows - n, n, nullptr, 0, d_out_ref, dim, n_head, n_kv, scale,
                               d_work, work_floats, st, true);
                    fdec_nvfp4(d_q, d_k4, d_v4, half_rows - n, n, nullptr, 0, d_out_xor, dim, n_head, n_kv, scale,
                               d_work, work_floats, st, true, d_ml0);
                    fdec_nvfp4(d_q, d_k4 + (size_t) half_rows * nvfp4_row_b, d_v4 + (size_t) half_rows * nvfp4_row_b,
                               half_rows - n, n, nullptr, 0, d_out_p1, dim, n_head, n_kv, scale, d_work, work_floats,
                               st, true, d_ml1);
                }
                merge_attn_piece(d_out_xor, d_ml0, d_out_p1, d_ml1, n, n_head, dim, st);
                ck(cudaStreamSynchronize(st), "sync ml merge");
                const auto ds = compare_vec(d_download(d_out_xor, n_out), d_download(d_out_ref, n_out));
                if (ds.nans > 0 || ds.max_abs > 1e-4f) {
                    std::fprintf(stderr, "FAIL fdec_xor ml_out merge G=%d kv=%d: max_abs=%.6g nans=%d\n",
                                 n_head / n_kv, kv_mode, ds.max_abs, ds.nans);
                    std::exit(1);
                }
            }
            cudaFree(d_q);
        }

        cudaFree(d_out_ref);
        cudaFree(d_out_xor);
        cudaFree(d_out_p1);
        cudaFree(d_ml0);
        cudaFree(d_ml1);
    }

    fdec_xor_override(-1);
    cudaFree(d_kf);
    cudaFree(d_vf);
    cudaFree(d_k16);
    cudaFree(d_v16);
    cudaFree(d_kq8_c);
    cudaFree(d_kq8_s);
    cudaFree(d_vq8_c);
    cudaFree(d_vq8_s);
    cudaFree(d_k4);
    cudaFree(d_v4);
    cudaFree(d_work);
    cudaFree(d_at);
    std::printf("[PASS] test_fdec_xor (G=8/16, FP16/Q8_0+rs/NVFP4, NTL=1/2, whole/at, ml_out merge)\n");
}

// ============================================================================
// Test 3: NInfer-Style Fused Chunk-16 GDN Prompt Recurrence (STRATA_POLY_GDN_PROMPT)
// ============================================================================
void test_gdn_prompt(std::mt19937& rng, cudaStream_t st) {
    constexpr int s_dim = 128;
    constexpr int k_heads = 16;
    const float eps = 1e-6f;

    for (int v_heads : {32, 48}) {
        const int kd = k_heads * s_dim;
        const int d_inner = v_heads * s_dim;
        const int conv_dim = 2 * kd + d_inner;

        // Shared layer weights
        const auto h_cw = make_randn((size_t) 4 * conv_dim, rng, 0.5f);
        const auto h_dt = make_randn(v_heads, rng, 0.5f);
        std::vector<float> h_a(v_heads);
        for (int h = 0; h < v_heads; ++h) h_a[h] = -0.1f - 0.4f * (float) u01(rng);   // negative decay rate
        const auto h_on = make_randn(s_dim, rng, 1.0f);

        float* d_cw = d_upload(h_cw);
        float* d_dt = d_upload(h_dt);
        float* d_a = d_upload(h_a);
        float* d_on = d_upload(h_on);

        for (bool sigmoid_gate : {true, false}) {
            for (int rows : {16, 17, 31, 32, 33, 64, 129}) {
                // Non-zero initial conv hist [conv_dim, 3] and GDN state [v_heads, s_dim, s_dim].
                const auto h_hist0 = make_randn((size_t) conv_dim * 3, rng, 0.5f);
                const auto h_state0 = make_randn((size_t) v_heads * s_dim * s_dim, rng, 0.25f);

                // Build merged strided buffers matching Qwen4::gdn layout:
                //   qkv_gate [rows, conv_dim + d_inner]
                //   beta_alpha [rows, 2 * v_heads] (beta FIRST, alpha SECOND!)
                const auto h_qkv_gate = make_randn((size_t) rows * (conv_dim + d_inner), rng, 0.5f);
                const auto h_beta_alpha = make_randn((size_t) rows * 2 * v_heads, rng, 0.8f);

                // Extract contiguous copies for stock reference path.
                std::vector<float> h_proj((size_t) rows * conv_dim);
                std::vector<float> h_z((size_t) rows * d_inner);
                std::vector<float> h_beta((size_t) rows * v_heads);
                std::vector<float> h_alpha((size_t) rows * v_heads);
                for (int r = 0; r < rows; ++r) {
                    std::memcpy(h_proj.data() + (size_t) r * conv_dim,
                                h_qkv_gate.data() + (size_t) r * (conv_dim + d_inner), conv_dim * 4);
                    std::memcpy(h_z.data() + (size_t) r * d_inner,
                                h_qkv_gate.data() + (size_t) r * (conv_dim + d_inner) + conv_dim, d_inner * 4);
                    std::memcpy(h_beta.data() + (size_t) r * v_heads,
                                h_beta_alpha.data() + (size_t) r * 2 * v_heads, v_heads * 4);
                    std::memcpy(h_alpha.data() + (size_t) r * v_heads,
                                h_beta_alpha.data() + (size_t) r * 2 * v_heads + v_heads, v_heads * 4);
                }

                // Stock reference: conv4_silu + gdn_step_sigmoid / gdn_step
                float* d_proj = d_upload(h_proj);
                float* d_z = d_upload(h_z);
                float* d_alpha = d_upload(h_alpha);
                float* d_beta = d_upload(h_beta);
                float* d_hist_ref = d_upload(h_hist0);
                float* d_state_ref = d_upload(h_state0);
                float* d_qkv_tmp = d_alloc<float>((size_t) rows * conv_dim);
                float* d_out_ref = d_alloc<float>((size_t) rows * d_inner);

                conv4_silu(d_proj, d_hist_ref, d_cw, d_qkv_tmp, conv_dim, rows, st);
                if (sigmoid_gate) {
                    gdn_step_sigmoid(d_qkv_tmp, d_alpha, d_beta, d_dt, d_a, d_state_ref, d_z, d_on, d_out_ref,
                                     s_dim, v_heads, k_heads, rows, eps, st);
                } else {
                    gdn_step(d_qkv_tmp, d_alpha, d_beta, d_dt, d_a, d_state_ref, d_z, d_on, d_out_ref,
                             s_dim, v_heads, k_heads, rows, eps, st);
                }

                // Fused chunk-16 path reading strided qkv_gate + beta_alpha directly!
                float* d_qg = d_upload(h_qkv_gate);
                float* d_ba = d_upload(h_beta_alpha);
                float* d_hist_new = d_upload(h_hist0);
                float* d_state_new = d_upload(h_state0);
                float* d_gate_tmp = d_alloc<float>((size_t) rows * v_heads);
                float* d_beta_tmp = d_alloc<float>((size_t) rows * v_heads);
                float* d_out_new = d_alloc<float>((size_t) rows * d_inner);
                const size_t wbytes = q4_gdn_prompt_work_bytes(rows, v_heads);
                void* d_work = d_alloc<uint8_t>(wbytes);

                q4_gdn_prompt_override(1);
                const bool ok = q4_gdn_prompt_fused(
                    d_qg, conv_dim + d_inner, d_qg + conv_dim, conv_dim + d_inner,
                    d_ba + v_heads, d_ba, 2 * v_heads, d_cw, d_hist_new, d_dt, d_a,
                    d_state_new, d_on, d_out_new, d_gate_tmp, d_beta_tmp, d_work, wbytes,
                    s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, st);
                if (!ok) fail("q4_gdn_prompt_fused returned false on supported shape");
                ck(cudaStreamSynchronize(st), "sync gdn");

                const auto st_out = compare_vec(d_download(d_out_new, (size_t) rows * d_inner),
                                                d_download(d_out_ref, (size_t) rows * d_inner));
                const auto st_hist = compare_vec(d_download(d_hist_new, h_hist0.size()),
                                                 d_download(d_hist_ref, h_hist0.size()));
                const auto st_state = compare_vec(d_download(d_state_new, h_state0.size()),
                                                  d_download(d_state_ref, h_state0.size()));

                const float out_tol = std::max(5e-2f, 1.5e-2f * st_out.max_ref);
                if (st_out.nans > 0 || st_hist.nans > 0 || st_state.nans > 0 ||
                    st_hist.max_abs > 1e-6f || st_out.cosine < 0.9999 || st_state.cosine < 0.9999 ||
                    st_out.max_abs > out_tol || st_state.max_abs > 3e-2f) {
                    std::fprintf(stderr,
                                 "FAIL GDN_PROMPT hv=%d sig=%d rows=%d: out(max=%.5g ref=%.5g cos=%.6f) hist(max=%.5g) state(max=%.5g cos=%.6f)\n",
                                 v_heads, (int) sigmoid_gate, rows, st_out.max_abs, st_out.max_ref, st_out.cosine,
                                 st_hist.max_abs, st_state.max_abs, st_state.cosine);
                    std::exit(1);
                }

                cudaFree(d_proj);
                cudaFree(d_z);
                cudaFree(d_alpha);
                cudaFree(d_beta);
                cudaFree(d_hist_ref);
                cudaFree(d_state_ref);
                cudaFree(d_qkv_tmp);
                cudaFree(d_out_ref);
                cudaFree(d_qg);
                cudaFree(d_ba);
                cudaFree(d_hist_new);
                cudaFree(d_state_new);
                cudaFree(d_gate_tmp);
                cudaFree(d_beta_tmp);
                cudaFree(d_out_new);
                cudaFree(d_work);
            }
        }
        cudaFree(d_cw);
        cudaFree(d_dt);
        cudaFree(d_a);
        cudaFree(d_on);
    }
    q4_gdn_prompt_override(-1);
    std::printf("[PASS] test_gdn_prompt (HV=32/48, sigmoid+SiLU, strided qkv_gate/beta_alpha, partial chunks, state+hist parity)\n");
}

// ============================================================================
// Test 4: QSA Select V2 (Scorers + Partitioned Prompt Top-K + Cluster/Reg/Wide Decode Top-K)
// ============================================================================
void test_qsa_select_v2(std::mt19937& rng, cudaStream_t st) {
    constexpr int idx_heads = 4;
    constexpr int idx_dim = 128;
    constexpr int idx_block = 4;
    constexpr int top_blocks = 512;
    constexpr int sel_cap = top_blocks * idx_block + idx_block;

    // ---- 4A. Scorers: register decode (rows<=8), BF16 TC (mode=1), 3xTF32 TC (mode=2) ----
    {
        const int max_blocks = 600;
        const int score_stride = 640;   // intentionally > max_blocks
        const auto h_pool = make_randn((size_t) max_blocks * idx_dim, rng, 0.7f);
        float* d_pool = d_upload(h_pool);
        long long* d_at = d_alloc<long long>(2);

        for (int rows : {1, 2, 4, 7, 8, 16, 33, 64, 129}) {
            const int64_t pos = 1800;   // nv ~ 450..482 < max_blocks=600 -> tests valid AND -INF masked tail!
            const auto h_iq = make_randn((size_t) rows * idx_heads * idx_dim, rng, 0.7f);
            float* d_iq = d_upload(h_iq);
            float* d_sc_ref = d_alloc<float>((size_t) rows * score_stride);
            float* d_sc_v2 = d_alloc<float>((size_t) rows * score_stride);
            const long long at_v[2] = {(long long) pos, 0};
            ck(cudaMemcpyAsync(d_at, at_v, sizeof(at_v), cudaMemcpyHostToDevice, st), "at sc");

            for (bool use_at : {false, true}) {
                if (use_at && rows > 8) continue;
                const long long* at_p = use_at ? d_at : nullptr;

                // Stock score
                q4_qsa_select_v2_override(0);
                q4_qsa_score_tiled(false);
                ck(cudaMemsetAsync(d_sc_ref, 0, (size_t) rows * score_stride * 4, st), "z ref");
                q4_qsa_score(d_iq, d_pool, d_sc_ref, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                             pos, rows, st, at_p);
                ck(cudaStreamSynchronize(st), "sync sc ref");
                const auto h_ref = d_download(d_sc_ref, (size_t) rows * score_stride);

                for (int mode : {1, 2}) {
                    if (rows <= 8 && mode == 2) continue;
                    q4_qsa_select_v2_override(mode);
                    ck(cudaMemsetAsync(d_sc_v2, 0, (size_t) rows * score_stride * 4, st), "z v2");
                    q4_qsa_score(d_iq, d_pool, d_sc_v2, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                                 pos, rows, st, at_p);
                    ck(cudaStreamSynchronize(st), "sync sc v2");
                    const auto h_v2 = d_download(d_sc_v2, (size_t) rows * score_stride);

                    float max_err = 0.0f;
                    for (int r = 0; r < rows; ++r) {
                        const int nv = (int) ((pos + r + 1) / idx_block);
                        for (int b = 0; b < max_blocks; ++b) {
                            const float a = h_v2[(size_t) r * score_stride + b];
                            const float e = h_ref[(size_t) r * score_stride + b];
                            if (b >= nv) {
                                if (!(std::isinf(a) && a < 0.0f)) {
                                    std::fprintf(stderr, "FAIL score_v2 mask rows=%d mode=%d r=%d b=%d: got=%g\n",
                                                 rows, mode, r, b, a);
                                    std::exit(1);
                                }
                            } else {
                                if (rows <= 8) {
                                    // Register decode scorer uses FP32 butterfly sum (within 1-2 ULPs of stock
                                    // runtime rsqrtf(idx_dim)).
                                    if (std::fabs(a - e) > 1e-5f) {
                                        std::fprintf(stderr,
                                                     "FAIL score_v2 rg rows=%d at=%d r=%d b=%d: got=%.8g ref=%.8g\n",
                                                     rows, (int) use_at, r, b, a, e);
                                        std::exit(1);
                                    }
                                } else {
                                    max_err = std::max(max_err, std::fabs(a - e));
                                }
                            }
                        }
                    }
                    const float tol = (mode == 2) ? 2e-4f : 5e-2f;   // 3xTF32 ~1e-5, BF16 ~2e-2
                    if (rows > 8 && max_err > tol) {
                        std::fprintf(stderr, "FAIL score_v2 TC rows=%d mode=%d: max_err=%.6g (tol=%.6g)\n",
                                     rows, mode, max_err, tol);
                        std::exit(1);
                    }
                }
            }
            cudaFree(d_iq);
            cudaFree(d_sc_ref);
            cudaFree(d_sc_v2);
        }
        q4_qsa_score_tiled(true);
        cudaFree(d_pool);
        cudaFree(d_at);
    }

#if defined(STRATA_POLY_HAS_KV_COW)
    // ---- 4A-2. 2-Segment KV CoW q4_qsa_score_v2 & q4_qsa_score parity (0-ULP vs single-seg v2 + scalar parity) ----
    {
        auto f32_bits = [](float x) {
            uint32_t u = 0;
            std::memcpy(&u, &x, sizeof(u));
            return u;
        };
        const uint32_t neg_inf_bits = f32_bits(-std::numeric_limits<float>::infinity());
        const uint32_t pad_bits = f32_bits(777.0f);

        struct CowScoreV2Case {
            int mode;
            int rows;
            int max_blocks;
            int score_stride;
            int64_t pos;
            int pfx_blocks;
            bool null_sfx;
            bool use_at;
        };
        std::vector<CowScoreV2Case> cases;
        // Boundary & unaligned pfx_blocks across rg (rows=1,4,8,15), BF16 TC (rows=64,129), 3xTF32 TC (rows=64).
        for (int pb : {1, 7, 63, 64, 65, 116}) {
            cases.push_back({1, 1, 200, 216, 680, pb, false, pb == 63});
            cases.push_back({1, 4, 200, 216, 680, pb, false, pb == 64});
            cases.push_back({1, 8, 200, 216, 680, pb, false, false});
            cases.push_back({1, 15, 200, 216, 680, pb, false, false});
            cases.push_back({1, 64, 200, 216, 520, pb, false, false});
            cases.push_back({1, 129, 200, 216, 260, pb, false, false});
            cases.push_back({2, 64, 200, 216, 520, pb, false, false});
        }
        // Pure-prefix CoW: pfx_blocks == max_blocks with idx_pool == nullptr across all 3 score_v2 paths.
        for (auto [mode, rows, pos] : std::vector<std::tuple<int, int, int64_t>>{
                 {1, 1, 400}, {1, 4, 400}, {1, 8, 400}, {1, 15, 400},
                 {1, 64, 200}, {1, 129, 100}, {2, 64, 200}}) {
            cases.push_back({mode, rows, 116, 128, pos, 116, true, rows == 4});
        }

        long long* d_at = d_alloc<long long>(2);
        for (const auto& tc : cases) {
            const int64_t nv_max = (tc.pos + tc.rows) / idx_block;
            auto h_pool = make_randn((size_t) tc.max_blocks * idx_dim, rng, 0.7f);
            for (int b = 0; b < tc.max_blocks; ++b) {
                if (b >= nv_max) {
                    for (int d = 0; d < idx_dim; ++d)
                        h_pool[(size_t) b * idx_dim + d] = std::numeric_limits<float>::quiet_NaN();
                }
            }
            const size_t pfx_f = (size_t) tc.pfx_blocks * idx_dim;
            std::vector<float> h_pfx(h_pool.begin(), h_pool.begin() + (ptrdiff_t) pfx_f);
            std::vector<float> h_sfx(h_pool.begin() + (ptrdiff_t) pfx_f, h_pool.end());

            const auto h_iq = make_randn((size_t) tc.rows * idx_heads * idx_dim, rng, 0.7f);
            const std::vector<float> sentinel((size_t) tc.rows * tc.score_stride, 777.0f);

            float* d_pool_full = d_upload(h_pool);
            float* d_pfx = d_upload(h_pfx);
            float* d_sfx = tc.null_sfx ? nullptr : d_upload(h_sfx);
            float* d_iq = d_upload(h_iq);
            float* d_sc_single = d_upload(sentinel);
            float* d_sc_2seg_v2 = d_upload(sentinel);
            float* d_sc_2seg_pub = d_upload(sentinel);
            float* d_sc_scalar = d_upload(sentinel);

            const long long at_v[2] = {(long long) tc.pos, 0};
            ck(cudaMemcpyAsync(d_at, at_v, sizeof(at_v), cudaMemcpyHostToDevice, st), "at cow sc");
            const long long* at_p = tc.use_at ? d_at : nullptr;
            const int64_t call_pos = tc.use_at ? 0 : tc.pos;

            QsaKv2Seg pfx{};
            pfx.idx_pool = d_pfx;
            pfx.pfx_blocks = tc.pfx_blocks;

            q4_qsa_select_v2_override(tc.mode);
            if (!q4_qsa_score_v2(d_iq, d_pool_full, d_sc_single, tc.score_stride, tc.max_blocks,
                                 idx_heads, idx_dim, idx_block, call_pos, tc.rows, st, at_p, nullptr)) {
                fail("2-seg test: single-seg q4_qsa_score_v2 returned false");
            }
            if (!q4_qsa_score_v2(d_iq, d_sfx, d_sc_2seg_v2, tc.score_stride, tc.max_blocks,
                                 idx_heads, idx_dim, idx_block, call_pos, tc.rows, st, at_p, &pfx)) {
                fail("2-seg test: two-seg q4_qsa_score_v2 returned false");
            }
            q4_qsa_score(d_iq, d_sfx, d_sc_2seg_pub, tc.score_stride, tc.max_blocks,
                         idx_heads, idx_dim, idx_block, call_pos, tc.rows, st, at_p, &pfx);

            // Scalar 2-seg fallback ground truth (q4_qsa_score_kernel<true>).
            q4_qsa_select_v2_override(0);
            q4_qsa_score(d_iq, d_sfx, d_sc_scalar, tc.score_stride, tc.max_blocks,
                         idx_heads, idx_dim, idx_block, call_pos, tc.rows, st, at_p, &pfx);
            ck(cudaStreamSynchronize(st), "sync cow score_v2");

            const auto hs = d_download(d_sc_single, sentinel.size());
            const auto h2 = d_download(d_sc_2seg_v2, sentinel.size());
            const auto hp = d_download(d_sc_2seg_pub, sentinel.size());
            const auto hk = d_download(d_sc_scalar, sentinel.size());

            float max_err_scalar = 0.0f;
            for (int r = 0; r < tc.rows; ++r) {
                const int64_t nv = (tc.pos + r + 1) / idx_block;
                for (int b = 0; b < tc.score_stride; ++b) {
                    const size_t idx = (size_t) r * tc.score_stride + (size_t) b;
                    if (b >= tc.max_blocks) {
                        if (f32_bits(h2[idx]) != pad_bits || f32_bits(hp[idx]) != pad_bits) {
                            std::fprintf(stderr, "FAIL score_v2 2seg pad mode=%d rows=%d pb=%d r=%d b=%d\n",
                                         tc.mode, tc.rows, tc.pfx_blocks, r, b);
                            std::exit(1);
                        }
                        continue;
                    }
                    if (f32_bits(h2[idx]) != f32_bits(hs[idx]) || f32_bits(hp[idx]) != f32_bits(hs[idx])) {
                        std::fprintf(stderr,
                                     "FAIL score_v2 2seg 0-ULP mismatch mode=%d rows=%d pb=%d null=%d r=%d b=%d: "
                                     "single=%.8g (0x%08x) 2seg=%.8g (0x%08x) pub=%.8g (0x%08x)\n",
                                     tc.mode, tc.rows, tc.pfx_blocks, (int) tc.null_sfx, r, b,
                                     hs[idx], f32_bits(hs[idx]), h2[idx], f32_bits(h2[idx]),
                                     hp[idx], f32_bits(hp[idx]));
                        std::exit(1);
                    }
                    if (b >= nv) {
                        if (f32_bits(h2[idx]) != neg_inf_bits) {
                            std::fprintf(stderr, "FAIL score_v2 2seg -INF mode=%d rows=%d pb=%d r=%d b=%d: got=%g\n",
                                         tc.mode, tc.rows, tc.pfx_blocks, r, b, h2[idx]);
                            std::exit(1);
                        }
                    } else {
                        if (!std::isfinite(h2[idx])) {
                            std::fprintf(stderr, "FAIL score_v2 2seg nonfinite mode=%d rows=%d pb=%d r=%d b=%d\n",
                                         tc.mode, tc.rows, tc.pfx_blocks, r, b);
                            std::exit(1);
                        }
                        max_err_scalar = std::max(max_err_scalar, std::fabs(h2[idx] - hk[idx]));
                    }
                }
            }
            const float tol_scalar = (tc.rows <= 16) ? 1e-5f : (tc.mode == 2 ? 2e-4f : 5e-2f);
            if (max_err_scalar > tol_scalar) {
                std::fprintf(stderr, "FAIL score_v2 2seg vs scalar mode=%d rows=%d pb=%d: max_err=%.6g tol=%.6g\n",
                             tc.mode, tc.rows, tc.pfx_blocks, max_err_scalar, tol_scalar);
                std::exit(1);
            }

            cudaFree(d_pool_full);
            cudaFree(d_pfx);
            if (d_sfx) cudaFree(d_sfx);
            cudaFree(d_iq);
            cudaFree(d_sc_single);
            cudaFree(d_sc_2seg_v2);
            cudaFree(d_sc_2seg_pub);
            cudaFree(d_sc_scalar);
        }

        // Fail-closed / fallback guards for 2-seg q4_qsa_score_v2:
        //  (1) pfx_blocks > 0 with pfx->idx_pool == nullptr -> returns false
        //  (2) misaligned pfx->idx_pool -> returns false
        //  (3) idx_pool == nullptr with max_blocks > pfx_blocks -> returns false
        //  (4) unsupported idx_dim == 64 with 2-seg -> q4_qsa_score falls back to q4_qsa_score_kernel<true> (never single-seg!)
        {
            q4_qsa_select_v2_override(1);
            const auto h_iq = make_randn((size_t) 32 * idx_heads * idx_dim, rng, 0.7f);
            const auto h_pool = make_randn((size_t) 64 * idx_dim, rng, 0.7f);
            float* d_iq = d_upload(h_iq);
            float* d_pool = d_upload(h_pool);
            float* d_sc = d_alloc<float>((size_t) 32 * 64);

            QsaKv2Seg bad_null{};
            bad_null.idx_pool = nullptr;
            bad_null.pfx_blocks = 16;
            if (q4_qsa_score_v2(d_iq, d_pool, d_sc, 64, 64, idx_heads, idx_dim, idx_block, 128, 32, st, nullptr,
                                &bad_null)) {
                fail("q4_qsa_score_v2 accepted pfx_blocks > 0 with null pfx->idx_pool");
            }
            QsaKv2Seg bad_align{};
            bad_align.idx_pool = d_pool + 1;   // 4B-aligned, non-16B
            bad_align.pfx_blocks = 16;
            if (q4_qsa_score_v2(d_iq, d_pool, d_sc, 64, 64, idx_heads, idx_dim, idx_block, 128, 32, st, nullptr,
                                &bad_align)) {
                fail("q4_qsa_score_v2 accepted misaligned pfx->idx_pool");
            }
            QsaKv2Seg good_pfx{};
            good_pfx.idx_pool = d_pool;
            good_pfx.pfx_blocks = 16;
            if (q4_qsa_score_v2(d_iq, nullptr, d_sc, 64, 64, idx_heads, idx_dim, idx_block, 128, 32, st, nullptr,
                                &good_pfx)) {
                fail("q4_qsa_score_v2 accepted null idx_pool when max_blocks > pfx_blocks");
            }

            // idx_dim=64 fallback: q4_qsa_score(v2_on) must route to 2-seg scalar kernel (NOT single-seg!), matching v2_off bit-exact.
            constexpr int d64 = 64, mb64 = 48, pb64 = 20, r64 = 20;
            const auto h_iq64 = make_randn((size_t) r64 * idx_heads * d64, rng, 0.7f);
            const auto h_p64 = make_randn((size_t) mb64 * d64, rng, 0.7f);
            std::vector<float> h_pfx64(h_p64.begin(), h_p64.begin() + (ptrdiff_t) pb64 * d64);
            std::vector<float> h_sfx64(h_p64.begin() + (ptrdiff_t) pb64 * d64, h_p64.end());
            float* d_iq64 = d_upload(h_iq64);
            float* d_pfx64 = d_upload(h_pfx64);
            float* d_sfx64 = d_upload(h_sfx64);
            float* d_sc_on = d_alloc<float>((size_t) r64 * mb64);
            float* d_sc_off = d_alloc<float>((size_t) r64 * mb64);
            QsaKv2Seg pfx64{};
            pfx64.idx_pool = d_pfx64;
            pfx64.pfx_blocks = pb64;
            q4_qsa_select_v2_override(1);
            q4_qsa_score(d_iq64, d_sfx64, d_sc_on, mb64, mb64, idx_heads, d64, idx_block, 120, r64, st, nullptr,
                         &pfx64);
            q4_qsa_select_v2_override(0);
            q4_qsa_score(d_iq64, d_sfx64, d_sc_off, mb64, mb64, idx_heads, d64, idx_block, 120, r64, st, nullptr,
                         &pfx64);
            ck(cudaStreamSynchronize(st), "sync 2seg d64 fallback");
            const auto g_on = d_download(d_sc_on, (size_t) r64 * mb64);
            const auto g_off = d_download(d_sc_off, (size_t) r64 * mb64);
            if (std::memcmp(g_on.data(), g_off.data(), g_on.size() * sizeof(float)) != 0) {
                fail("q4_qsa_score 2-seg fallback (idx_dim=64) diverged from q4_qsa_score_kernel<true>");
            }
            cudaFree(d_iq);
            cudaFree(d_pool);
            cudaFree(d_sc);
            cudaFree(d_iq64);
            cudaFree(d_pfx64);
            cudaFree(d_sfx64);
            cudaFree(d_sc_on);
            cudaFree(d_sc_off);
        }
        q4_qsa_select_v2_override(-1);
        cudaFree(d_at);
        std::printf("[PASS] test_qsa_select_v2_2seg_cow (0-ULP rg/BF16/3xTF32 across pb={1,7,63,64,65,116,pure-pfx null}, guards)\n");
    }
#endif

    // ---- 4A-3. SM80+ V3-LDM BF16 Scorer + QsaScoreBf16PoolScope 0-ULP bit-exact parity vs block_scores_bf16_kernel ----
    {
        q4_qsa_score_f16acc_ada_override(0);
        auto f32_bits = [](float x) {
            uint32_t u = 0;
            std::memcpy(&u, &x, sizeof(u));
            return u;
        };
        const uint32_t neg_inf_bits = f32_bits(-std::numeric_limits<float>::infinity());
        const uint32_t pad_bits = f32_bits(777.0f);

        struct V3LdmCase {
            const char* name;
            int rows;
            int max_blocks;
            int score_stride;
            int64_t pos;
            int pfx_blocks;
            bool null_sfx;
        };
        const V3LdmCase cases[] = {
            {"32x512_single", 32, 512, 512, 1600, 0, false},
            {"64x1024_single", 64, 1024, 1024, 3840, 0, false},
            {"97x777_s779_causal_single", 97, 777, 779, 2100, 0, false},
            {"97x777_s779_full_single", 97, 777, 779, 3200, 0, false},
            {"256x4096_mid8192_single", 256, 4096, 4096, 8192, 0, false},
#if defined(STRATA_POLY_HAS_KV_COW)
            {"32x512_cow195", 32, 512, 512, 1600, 195, false},
            {"64x1024_cow195", 64, 1024, 1024, 3840, 195, false},
            {"97x777_s779_cow195", 97, 777, 779, 2100, 195, false},
            {"97x777_s779_pure_pfx", 97, 777, 779, 3200, 777, true},
            {"256x4096_mid8192_cow195", 256, 4096, 4096, 8192, 195, false},
#endif
        };

        for (const auto& tc : cases) {
            const int64_t nv_max = (tc.pos + tc.rows) / idx_block;
            const int conv_blocks = (int) std::clamp<int64_t>(nv_max, 0, tc.max_blocks);
            const bool expect_unscoped = (tc.rows >= 64 && conv_blocks >= 512);
            auto h_pool = make_randn((size_t) tc.max_blocks * idx_dim, rng, 0.7f);
            for (int b = 0; b < tc.max_blocks; ++b) {
                if (b >= nv_max) {
                    for (int d = 0; d < idx_dim; ++d)
                        h_pool[(size_t) b * idx_dim + d] = std::numeric_limits<float>::quiet_NaN();
                }
            }
            const auto h_iq = make_randn((size_t) tc.rows * idx_heads * idx_dim, rng, 0.7f);
            const std::vector<float> sentinel((size_t) tc.rows * tc.score_stride, 777.0f);

            float* d_iq = d_upload(h_iq);
            float* d_pfx = nullptr;
            float* d_pool = nullptr;
            if (tc.pfx_blocks > 0) {
                const size_t pfx_f = (size_t) tc.pfx_blocks * idx_dim;
                std::vector<float> h_pfx(h_pool.begin(), h_pool.begin() + (ptrdiff_t) pfx_f);
                std::vector<float> h_sfx(h_pool.begin() + (ptrdiff_t) pfx_f, h_pool.end());
                d_pfx = d_upload(h_pfx);
                d_pool = tc.null_sfx ? nullptr : d_upload(h_sfx);
            } else {
                d_pool = d_upload(h_pool);
            }

            float* d_sc_ref = d_upload(sentinel);
            float* d_sc_dir = d_upload(sentinel);
            float* d_sc_scoped = d_upload(sentinel);

#if defined(STRATA_POLY_HAS_KV_COW)
            QsaKv2Seg pfx{};
            pfx.idx_pool = d_pfx;
            pfx.pfx_blocks = tc.pfx_blocks;
            const QsaKv2Seg* pfx_arg = (tc.pfx_blocks > 0) ? &pfx : nullptr;
#endif

            // 1) Reference: block_scores_bf16_kernel (V3-LDM forced OFF).
            q4_qsa_score_v3_ldm_override(0);
            q4_qsa_select_v2_override(1);
            if (!q4_qsa_score_v2(d_iq, d_pool, d_sc_ref, tc.score_stride, tc.max_blocks,
                                 idx_heads, idx_dim, idx_block, tc.pos, tc.rows, st, nullptr
#if defined(STRATA_POLY_HAS_KV_COW)
                                 , pfx_arg
#endif
                                 )) {
                fail("v3_ldm test: reference block_scores_bf16_kernel returned false");
            }

            // 2) Direct un-scoped q4_qsa_score_v3_ldm_try (on-demand BF16 conversion when rows>=64 && conv_blocks>=512).
            q4_qsa_score_v3_ldm_override(-1);
            const bool dir_ok = q4_qsa_score_v3_ldm_try(d_iq, d_pool, d_pfx, tc.pfx_blocks, d_sc_dir, tc.score_stride,
                                                        tc.max_blocks, idx_heads, idx_dim, idx_block, tc.pos, tc.rows,
                                                        st, nullptr);
            if (dir_ok != expect_unscoped) {
                std::fprintf(stderr, "FAIL v3_ldm direct returned %d (expected %d) on %s\n",
                             (int) dir_ok, (int) expect_unscoped, tc.name);
                std::exit(1);
            }

            // 3) Scoped QsaScoreBf16PoolScope + multi-chunk q4_qsa_score_v2 (tests pool reuse & tail < 32).
            {
                QsaScoreBf16PoolScope scope(d_pool, d_pfx, tc.pfx_blocks, tc.max_blocks, st);
                if (!scope.active()) {
                    std::fprintf(stderr, "FAIL v3_ldm QsaScoreBf16PoolScope inactive on %s\n", tc.name);
                    std::exit(1);
                }
                std::vector<int> chunks;
                if (tc.rows == 97) {
                    chunks = {40, 37, 20};   // exercises non-32-aligned chunks + scoped tail cm=20 (< 32, > 16)
                } else if (tc.rows >= 64) {
                    chunks = {tc.rows / 2, tc.rows - tc.rows / 2};
                } else {
                    chunks = {tc.rows};
                }
                int off = 0;
                for (int cm : chunks) {
                    if (!q4_qsa_score_v2(d_iq + (size_t) off * idx_heads * idx_dim, d_pool,
                                         d_sc_scoped + (size_t) off * tc.score_stride, tc.score_stride,
                                         tc.max_blocks, idx_heads, idx_dim, idx_block, tc.pos + off, cm, st, nullptr
#if defined(STRATA_POLY_HAS_KV_COW)
                                         , pfx_arg
#endif
                                         )) {
                        std::fprintf(stderr, "FAIL v3_ldm scoped q4_qsa_score_v2 returned false on %s off=%d cm=%d\n",
                                     tc.name, off, cm);
                        std::exit(1);
                    }
                    off += cm;
                }
            }
            ck(cudaStreamSynchronize(st), "sync v3_ldm parity");

            const auto h_ref = d_download(d_sc_ref, sentinel.size());
            const auto h_dir = d_download(d_sc_dir, sentinel.size());
            const auto h_scp = d_download(d_sc_scoped, sentinel.size());

            // 0-ULP bit-exact equality (exact uint32_t bit match across valid, -INF causal tail, and stride padding).
            const bool dir_mismatch =
                expect_unscoped && (std::memcmp(h_dir.data(), h_ref.data(), h_ref.size() * sizeof(float)) != 0);
            const bool scp_mismatch = (std::memcmp(h_scp.data(), h_ref.data(), h_ref.size() * sizeof(float)) != 0);
            if (dir_mismatch || scp_mismatch) {
                for (int r = 0; r < tc.rows; ++r) {
                    for (int b = 0; b < tc.score_stride; ++b) {
                        const size_t idx = (size_t) r * tc.score_stride + (size_t) b;
                        if ((expect_unscoped && f32_bits(h_dir[idx]) != f32_bits(h_ref[idx])) ||
                            f32_bits(h_scp[idx]) != f32_bits(h_ref[idx])) {
                            std::fprintf(stderr,
                                         "FAIL v3_ldm 0-ULP mismatch %s r=%d b=%d: "
                                         "ref=%.8g (0x%08x) dir=%.8g (0x%08x) scoped=%.8g (0x%08x)\n",
                                         tc.name, r, b,
                                         h_ref[idx], f32_bits(h_ref[idx]),
                                         h_dir[idx], f32_bits(h_dir[idx]),
                                         h_scp[idx], f32_bits(h_scp[idx]));
                            std::exit(1);
                        }
                    }
                }
                fail("v3_ldm memcmp mismatch");
            }

            // Explicit causal -INF bits and stride-padding sentinel checks.
            for (int r = 0; r < tc.rows; ++r) {
                const int64_t nv = (tc.pos + r + 1) / idx_block;
                for (int b = 0; b < tc.score_stride; ++b) {
                    const size_t idx = (size_t) r * tc.score_stride + (size_t) b;
                    if (b >= tc.max_blocks) {
                        if ((expect_unscoped && f32_bits(h_dir[idx]) != pad_bits) ||
                            f32_bits(h_scp[idx]) != pad_bits) {
                            std::fprintf(stderr, "FAIL v3_ldm pad clobbered %s r=%d b=%d\n", tc.name, r, b);
                            std::exit(1);
                        }
                    } else if (b >= nv) {
                        if ((expect_unscoped && f32_bits(h_dir[idx]) != neg_inf_bits) ||
                            f32_bits(h_scp[idx]) != neg_inf_bits) {
                            std::fprintf(stderr, "FAIL v3_ldm causal -INF bits %s r=%d b=%d: 0x%08x / 0x%08x\n",
                                         tc.name, r, b, f32_bits(h_dir[idx]), f32_bits(h_scp[idx]));
                            std::exit(1);
                        }
                    } else if (!std::isfinite(h_scp[idx]) || (expect_unscoped && !std::isfinite(h_dir[idx]))) {
                        std::fprintf(stderr, "FAIL v3_ldm non-finite score %s r=%d b=%d\n", tc.name, r, b);
                        std::exit(1);
                    }
                }
            }

            cudaFree(d_iq);
            if (d_pfx) cudaFree(d_pfx);
            if (d_pool) cudaFree(d_pool);
            cudaFree(d_sc_ref);
            cudaFree(d_sc_dir);
            cudaFree(d_sc_scoped);
        }

        // Un-scoped causal hi_all < max_blocks safety:
        // pos=2048, rows=64, max_blocks=1024 -> conv_blocks = (2048 + 64) / 4 = 528 < max_blocks.
        // Verifies strictly conv_blocks=528 are read/converted (zero OOB read past 528 backed blocks) for both
        // single-segment and pure-prefix CoW (pfx_blocks=528 < max_blocks=1024, idx_pool=nullptr) with 0-ULP parity.
        {
            constexpr int c_rows = 64;
            constexpr int c_mb = 1024;
            constexpr int64_t c_pos = 2048;
            constexpr int c_hi = (int) ((c_pos + c_rows) / idx_block);   // 528
            const auto h_iq = make_randn((size_t) c_rows * idx_heads * idx_dim, rng, 0.7f);
            const auto h_backed = make_randn((size_t) c_hi * idx_dim, rng, 0.7f);
            const std::vector<float> sentinel((size_t) c_rows * c_mb, 777.0f);

            float* d_iq = d_upload(h_iq);
            float* d_backed = d_upload(h_backed);   // exact 528 blocks allocated; reading >= 528 would be OOB
            float* d_sc_ref = d_upload(sentinel);
            float* d_sc_single = d_upload(sentinel);
            float* d_sc_pure_pfx = d_upload(sentinel);

            q4_qsa_score_v3_ldm_override(0);
            q4_qsa_select_v2_override(1);
            if (!q4_qsa_score_v2(d_iq, d_backed, d_sc_ref, c_mb, c_mb, idx_heads, idx_dim, idx_block, c_pos, c_rows, st,
                                 nullptr)) {
                fail("v3_ldm causal hi_all < max_blocks ref failed");
            }
            q4_qsa_score_v3_ldm_override(-1);
            if (!q4_qsa_score_v3_ldm_try(d_iq, d_backed, nullptr, 0, d_sc_single, c_mb, c_mb,
                                         idx_heads, idx_dim, idx_block, c_pos, c_rows, st, nullptr)) {
                fail("v3_ldm causal hi_all < max_blocks single-seg returned false");
            }
            if (!q4_qsa_score_v3_ldm_try(d_iq, nullptr, d_backed, c_hi, d_sc_pure_pfx, c_mb, c_mb,
                                         idx_heads, idx_dim, idx_block, c_pos, c_rows, st, nullptr)) {
                fail("v3_ldm causal hi_all < max_blocks pure-prefix (pfx=528 < mb=1024, idx_pool=null) returned false");
            }
            ck(cudaStreamSynchronize(st), "sync v3_ldm causal hi_all < max_blocks");

            const auto h_ref = d_download(d_sc_ref, sentinel.size());
            const auto h_sng = d_download(d_sc_single, sentinel.size());
            const auto h_pfx = d_download(d_sc_pure_pfx, sentinel.size());
            if (std::memcmp(h_sng.data(), h_ref.data(), h_ref.size() * sizeof(float)) != 0 ||
                std::memcmp(h_pfx.data(), h_ref.data(), h_ref.size() * sizeof(float)) != 0) {
                fail("v3_ldm causal hi_all < max_blocks 0-ULP mismatch");
            }
            for (int r = 0; r < c_rows; ++r) {
                const int64_t nv = (c_pos + r + 1) / idx_block;
                for (int b = (int) nv; b < c_mb; ++b) {
                    const size_t idx = (size_t) r * c_mb + (size_t) b;
                    if (f32_bits(h_sng[idx]) != neg_inf_bits || f32_bits(h_pfx[idx]) != neg_inf_bits) {
                        fail("v3_ldm causal hi_all < max_blocks -INF tail mismatch");
                    }
                }
            }
            cudaFree(d_iq);
            cudaFree(d_backed);
            cudaFree(d_sc_ref);
            cudaFree(d_sc_single);
            cudaFree(d_sc_pure_pfx);
        }

        // Scope invalidation / mismatch safety, threshold guards, autotune=0 rollback, and CUDA graph capture guard.
        {
            constexpr int rows = 64;
            constexpr int mb_a = 512;
            constexpr int mb_b = 600;
            constexpr int64_t pos = 2200;
            const auto h_iq = make_randn((size_t) rows * idx_heads * idx_dim, rng, 0.7f);
            const auto h_pool_a = make_randn((size_t) mb_b * idx_dim, rng, 0.7f);
            const auto h_pool_b = make_randn((size_t) mb_a * idx_dim, rng, 0.7f);
            const auto h_pfx_a = make_randn((size_t) 195 * idx_dim, rng, 0.7f);

            float* d_iq = d_upload(h_iq);
            float* d_pool_a = d_upload(h_pool_a);
            float* d_pool_b = d_upload(h_pool_b);
            float* d_pfx_a = d_upload(h_pfx_a);
            float* d_sc_ref_a = d_alloc<float>((size_t) rows * mb_a);
            float* d_sc_ref_b = d_alloc<float>((size_t) rows * mb_a);
            float* d_sc_ref_a600 = d_alloc<float>((size_t) rows * mb_b);
            float* d_sc_got = d_alloc<float>((size_t) rows * mb_b);
            long long* d_at_guard = d_alloc<long long>(2);

            q4_qsa_score_v3_ldm_override(0);
            q4_qsa_select_v2_override(1);
            if (!q4_qsa_score_v2(d_iq, d_pool_a, d_sc_ref_a, mb_a, mb_a, idx_heads, idx_dim, idx_block, pos, rows, st,
                                 nullptr) ||
                !q4_qsa_score_v2(d_iq, d_pool_b, d_sc_ref_b, mb_a, mb_a, idx_heads, idx_dim, idx_block, pos, rows, st,
                                 nullptr) ||
                !q4_qsa_score_v2(d_iq, d_pool_a, d_sc_ref_a600, mb_b, mb_b, idx_heads, idx_dim, idx_block, pos, rows, st,
                                 nullptr)) {
                fail("v3_ldm scope safety: ref calls failed");
            }
            ck(cudaStreamSynchronize(st), "sync v3_ldm scope refs");
            const auto h_ref_a = d_download(d_sc_ref_a, (size_t) rows * mb_a);
            const auto h_ref_b = d_download(d_sc_ref_b, (size_t) rows * mb_a);
            const auto h_ref_a600 = d_download(d_sc_ref_a600, (size_t) rows * mb_b);
            if (std::memcmp(h_ref_a.data(), h_ref_b.data(), h_ref_a.size() * sizeof(float)) == 0) {
                fail("v3_ldm scope safety: pool A and pool B unexpectedly produced identical scores");
            }

            q4_qsa_score_v3_ldm_override(-1);

            // Un-scoped threshold & device-at guards:
            // rows < 64 (20, 32, 63), conv_blocks < 512 (both max_blocks < 512 and causal hi < 512), and at != nullptr.
            for (int bad_r : {20, 32, 63}) {
                if (q4_qsa_score_v3_ldm_try(d_iq, d_pool_a, nullptr, 0, d_sc_got, mb_a, mb_a,
                                            idx_heads, idx_dim, idx_block, pos, bad_r, st, nullptr)) {
                    std::fprintf(stderr, "FAIL v3_ldm accepted un-scoped rows=%d (< 64)\n", bad_r);
                    std::exit(1);
                }
            }
            if (q4_qsa_score_v3_ldm_try(d_iq, d_pool_a, nullptr, 0, d_sc_got, 256, 256,
                                        idx_heads, idx_dim, idx_block, 1024, 64, st, nullptr)) {
                fail("v3_ldm accepted un-scoped max_blocks=256 (< 512)");
            }
            if (q4_qsa_score_v3_ldm_try(d_iq, d_pool_a, nullptr, 0, d_sc_got, mb_b, mb_b,
                                        idx_heads, idx_dim, idx_block, 1800, 64, st, nullptr)) {
                fail("v3_ldm accepted un-scoped conv_blocks=466 (< 512) even with max_blocks=600");
            }
            if (q4_qsa_score_v3_ldm_try(d_iq, d_pool_a, nullptr, 0, d_sc_got, mb_a, mb_a,
                                        idx_heads, idx_dim, idx_block, pos, 64, st, d_at_guard)) {
                fail("v3_ldm accepted non-null device at pointer");
            }

            // STRATA_CUDA_AUTOTUNE=0 atomic rollback: disables both QsaScoreBf16PoolScope and un-scoped V3-LDM.
            cuda_detail::set_cuda_autotune_override_for_test(0);
            {
                QsaScoreBf16PoolScope auto0_scope(d_pool_a, nullptr, 0, mb_a, st);
                if (auto0_scope.active()) fail("v3_ldm QsaScoreBf16PoolScope active under STRATA_CUDA_AUTOTUNE=0");
                if (q4_qsa_score_v3_ldm_try(d_iq, d_pool_a, nullptr, 0, d_sc_got, mb_a, mb_a,
                                            idx_heads, idx_dim, idx_block, pos, rows, st, nullptr)) {
                    fail("v3_ldm q4_qsa_score_v3_ldm_try active under STRATA_CUDA_AUTOTUNE=0");
                }
            }
            cuda_detail::set_cuda_autotune_override_for_test(-1);

            // Active scope for (pool_a, max_blocks=512): mismatched idx_pool / max_blocks / pfx MUST NOT reuse pool_a.
            {
                QsaScoreBf16PoolScope scope_a(d_pool_a, nullptr, 0, mb_a, st);
                if (!scope_a.active()) fail("v3_ldm scope_a inactive");

                if (q4_qsa_score_v3_ldm_try(d_iq, d_pool_b, nullptr, 0, d_sc_got, mb_a, mb_a,
                                            idx_heads, idx_dim, idx_block, pos, rows, st, nullptr)) {
                    fail("v3_ldm reused stale scope_a BF16 pool for different idx_pool B");
                }
                if (q4_qsa_score_v3_ldm_try(d_iq, d_pool_a, nullptr, 0, d_sc_got, mb_b, mb_b,
                                            idx_heads, idx_dim, idx_block, pos, rows, st, nullptr)) {
                    fail("v3_ldm reused stale scope_a BF16 pool for different max_blocks=600");
                }
                if (q4_qsa_score_v3_ldm_try(d_iq, d_pool_a, d_pfx_a, 195, d_sc_got, mb_a, mb_a,
                                            idx_heads, idx_dim, idx_block, pos, rows, st, nullptr)) {
                    fail("v3_ldm reused stale scope_a BF16 pool for different pfx_pool/pfx_blocks");
                }

                // q4_qsa_score_v2 with mismatched pool_b and max_blocks=600 falls back cleanly and matches 0-ULP!
                if (!q4_qsa_score_v2(d_iq, d_pool_b, d_sc_got, mb_a, mb_a, idx_heads, idx_dim, idx_block, pos, rows, st,
                                     nullptr)) {
                    fail("v3_ldm mismatch fallback for pool_b failed");
                }
                ck(cudaStreamSynchronize(st), "sync mismatch b");
                const auto got_b = d_download(d_sc_got, (size_t) rows * mb_a);
                if (std::memcmp(got_b.data(), h_ref_b.data(), h_ref_b.size() * sizeof(float)) != 0) {
                    fail("v3_ldm mismatch fallback for pool_b diverged (stale BF16 pool reused!)");
                }

                if (!q4_qsa_score_v2(d_iq, d_pool_a, d_sc_got, mb_b, mb_b, idx_heads, idx_dim, idx_block, pos, rows, st,
                                     nullptr)) {
                    fail("v3_ldm mismatch fallback for max_blocks=600 failed");
                }
                ck(cudaStreamSynchronize(st), "sync mismatch a600");
                const auto got_a600 = d_download(d_sc_got, (size_t) rows * mb_b);
                if (std::memcmp(got_a600.data(), h_ref_a600.data(), h_ref_a600.size() * sizeof(float)) != 0) {
                    fail("v3_ldm mismatch fallback for max_blocks=600 diverged");
                }

                // Matching call for pool_a inside the still-open scope_a must still hit and stay uncorrupted!
                if (!q4_qsa_score_v3_ldm_try(d_iq, d_pool_a, nullptr, 0, d_sc_got, mb_a, mb_a,
                                             idx_heads, idx_dim, idx_block, pos, rows, st, nullptr)) {
                    fail("v3_ldm matching call inside scope_a returned false");
                }
                ck(cudaStreamSynchronize(st), "sync match a");
                const auto got_a = d_download(d_sc_got, (size_t) rows * mb_a);
                if (std::memcmp(got_a.data(), h_ref_a.data(), h_ref_a.size() * sizeof(float)) != 0) {
                    fail("v3_ldm matching call inside scope_a corrupted");
                }
            }

            // After scope_a exits, pool_b must work directly via q4_qsa_score_v3_ldm_try with 0-ULP parity!
            if (!q4_qsa_score_v3_ldm_try(d_iq, d_pool_b, nullptr, 0, d_sc_got, mb_a, mb_a,
                                         idx_heads, idx_dim, idx_block, pos, rows, st, nullptr)) {
                fail("v3_ldm post-scope call for pool_b returned false");
            }
            ck(cudaStreamSynchronize(st), "sync post-scope b");
            const auto got_b_post = d_download(d_sc_got, (size_t) rows * mb_a);
            if (std::memcmp(got_b_post.data(), h_ref_b.data(), h_ref_b.size() * sizeof(float)) != 0) {
                fail("v3_ldm post-scope call for pool_b diverged");
            }

            // Stream capture guard: neither QsaScoreBf16PoolScope nor q4_qsa_score_v3_ldm_try may activate during capture.
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture v3_ldm");
            {
                QsaScoreBf16PoolScope cap_scope(d_pool_a, nullptr, 0, mb_a, st);
                if (cap_scope.active()) fail("v3_ldm QsaScoreBf16PoolScope activated during CUDA graph capture");
                if (q4_qsa_score_v3_ldm_try(d_iq, d_pool_a, nullptr, 0, d_sc_got, mb_a, mb_a,
                                            idx_heads, idx_dim, idx_block, pos, rows, st, nullptr)) {
                    fail("v3_ldm q4_qsa_score_v3_ldm_try activated during CUDA graph capture");
                }
            }
            cudaGraph_t cap_graph = nullptr;
            ck(cudaStreamEndCapture(st, &cap_graph), "end capture v3_ldm");
            if (cap_graph) ck(cudaGraphDestroy(cap_graph), "destroy capture graph v3_ldm");

            cudaFree(d_iq);
            cudaFree(d_pool_a);
            cudaFree(d_pool_b);
            cudaFree(d_pfx_a);
            cudaFree(d_sc_ref_a);
            cudaFree(d_sc_ref_b);
            cudaFree(d_sc_ref_a600);
            cudaFree(d_sc_got);
            cudaFree(d_at_guard);
        }
        q4_qsa_score_f16acc_ada_override(-1);
        q4_qsa_score_v3_ldm_override(-1);
        q4_qsa_select_v2_override(-1);
        std::printf("[PASS] test_qsa_score_v3_ldm (0-ULP bit-exact vs block_scores_bf16_kernel: single/2-seg CoW, odd rows/blocks/stride, causal tails, scope mismatch & capture guards)\n");
    }

    // ---- 4A-4. SM80+/Ada FP16-acc QSA Block-Score Prompt Kernel (QT=64, 311 TF/s, 0 B scratch, CUDA Graph safe) ----
    {
        auto f32_bits = [](float x) {
            uint32_t u = 0;
            std::memcpy(&u, &x, sizeof(u));
            return u;
        };
        const uint32_t neg_inf_bits = f32_bits(-std::numeric_limits<float>::infinity());
        const uint32_t pad_bits = f32_bits(777.0f);
        constexpr size_t kCanaryBytes = 256;
        constexpr uint8_t kCanaryByte = 0x5au;

        // 0) Cold un-preloaded CUDA Graph capture MUST fail closed cleanly without invalidating
        //    capture or poisoning state[dev]; subsequent preload() + warm capture MUST succeed!
        {
            constexpr int w_rows = 64, w_mb = 256;
            constexpr int64_t w_pos = 512;
            const auto h_iq = make_randn((size_t) w_rows * idx_heads * idx_dim, rng, 0.7f);
            const auto h_pool = make_randn((size_t) w_mb * idx_dim, rng, 0.7f);
            const std::vector<float> sentinel((size_t) w_rows * w_mb, 777.0f);
            float* d_iq = d_upload(h_iq);
            float* d_pool = d_upload(h_pool);
            float* d_sc_eager = d_upload(sentinel);
            float* d_sc_warm = d_upload(sentinel);

            q4_qsa_score_f16acc_ada_override(1);
            cudaGraph_t cold_gr = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin cold capture f16acc_ada");
            if (q4_qsa_score_f16acc_ada_ready(st)) {
                fail("f16acc_ada_ready returned true during cold un-preloaded CUDA graph capture");
            }
            if (q4_qsa_score_f16acc_ada_try(d_iq, d_pool, nullptr, 0, d_sc_warm, w_mb, w_mb,
                                            idx_heads, idx_dim, idx_block, w_pos, w_rows, st, nullptr)) {
                fail("f16acc_ada_try returned true during cold un-preloaded CUDA graph capture");
            }
            ck(cudaStreamEndCapture(st, &cold_gr), "end cold capture f16acc_ada (must not be invalidated)");
            if (cold_gr) ck(cudaGraphDestroy(cold_gr), "destroy cold capture graph");

            // Now preload eagerly outside capture: state[dev] must NOT have been poisoned!
            q4_qsa_score_f16acc_ada_preload();
            if (!q4_qsa_score_f16acc_ada_ready(st)) {
                fail("f16acc_ada_ready remained false after preload (cold capture poisoned state[dev])");
            }
            if (!q4_qsa_score_f16acc_ada_try(d_iq, d_pool, nullptr, 0, d_sc_eager, w_mb, w_mb,
                                             idx_heads, idx_dim, idx_block, w_pos, w_rows, st, nullptr)) {
                fail("f16acc_ada_try eager failed after cold capture + preload");
            }
            cudaGraph_t warm_gr = nullptr;
            cudaGraphExec_t warm_ge = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin warm capture f16acc_ada");
            if (!q4_qsa_score_f16acc_ada_ready(st)) {
                fail("f16acc_ada_ready returned false during warm preloaded CUDA graph capture");
            }
            if (!q4_qsa_score_f16acc_ada_try(d_iq, d_pool, nullptr, 0, d_sc_warm, w_mb, w_mb,
                                             idx_heads, idx_dim, idx_block, w_pos, w_rows, st, nullptr)) {
                fail("f16acc_ada_try returned false during warm preloaded CUDA graph capture");
            }
            ck(cudaStreamEndCapture(st, &warm_gr), "end warm capture f16acc_ada");
            ck(cudaGraphInstantiate(&warm_ge, warm_gr, nullptr, nullptr, 0), "instantiate warm f16acc_ada graph");
            ck(cudaGraphLaunch(warm_ge, st), "launch warm f16acc_ada graph");
            ck(cudaStreamSynchronize(st), "sync warm f16acc_ada graph");
            ck(cudaGraphExecDestroy(warm_ge), "destroy warm f16acc_ada exec");
            ck(cudaGraphDestroy(warm_gr), "destroy warm f16acc_ada graph");

            const auto h_e = d_download(d_sc_eager, sentinel.size());
            const auto h_w = d_download(d_sc_warm, sentinel.size());
            if (std::memcmp(h_e.data(), h_w.data(), h_e.size() * sizeof(float)) != 0) {
                fail("f16acc_ada warm graph replay diverged from eager run");
            }
            cudaFree(d_iq);
            cudaFree(d_pool);
            cudaFree(d_sc_eager);
            cudaFree(d_sc_warm);
        }

        q4_qsa_score_f16acc_ada_override(1);
        q4_qsa_select_v2_override(1);

        struct AdaF16Case {
            const char* name;
            int rows;
            int max_blocks;
            int score_stride;
            int64_t pos;
            int pfx_blocks;
            bool null_sfx;
            bool extreme_outliers;
            bool zero_and_subnormal;
        };
        const AdaF16Case cases[] = {
            {"17x1_odd_tiny", 17, 1, 5, 0, 0, false, false, false},
            {"20x64_neg_pos_nv0", 20, 64, 67, -30, 0, false, false, false},
            {"33x63_unaligned", 33, 63, 65, 200, 0, false, false, false},
            {"65x65_causal", 65, 65, 69, 120, 0, false, false, false},
            {"97x777_s779_causal", 97, 777, 779, 2100, 0, false, false, false},
            {"97x777_s779_full_clamped", 97, 777, 779, 3200, 0, false, false, false},
            {"131x256_zero_subnorm", 131, 256, 259, 900, 0, false, false, true},
            {"256x4096_realistic_topk", 256, 4096, 4096, 16128, 0, false, false, false},
            {"256x4096_extreme_outliers", 256, 4096, 4096, 16128, 0, false, true, false},
#if defined(STRATA_POLY_HAS_KV_COW)
            {"97x256_cow_pb1", 97, 256, 259, 900, 1, false, false, false},
            {"97x256_cow_pb7", 97, 256, 259, 900, 7, false, false, false},
            {"97x256_cow_pb63", 97, 256, 259, 900, 63, false, false, false},
            {"97x256_cow_pb64", 97, 256, 259, 900, 64, false, false, false},
            {"97x256_cow_pb65", 97, 256, 259, 900, 65, false, false, false},
            {"97x256_cow_pb116", 97, 256, 259, 900, 116, false, false, false},
            {"97x777_cow_pure_pfx_full", 97, 777, 779, 3200, 777, true, false, false},
#endif
        };

        for (const auto& tc : cases) {
            const int64_t hi_num = tc.pos + tc.rows;
            const int64_t nv_max = hi_num > 0 ? (hi_num / idx_block) : 0;
            auto h_pool = make_randn((size_t) tc.max_blocks * idx_dim, rng, 0.8f);
            auto h_iq = make_randn((size_t) tc.rows * idx_heads * idx_dim, rng, 0.8f);
            if (tc.extreme_outliers) {
                for (int qi = 0; qi < tc.rows; ++qi) {
                    const float rs = (qi % 8 == 0) ? 50.0f : ((qi % 8 == 1) ? 1e-3f : 1.0f);
                    for (int h = 0; h < idx_heads; ++h) {
                        const float hs = (h == 3 && (qi % 4 == 0)) ? 0.02f : 1.0f;
                        for (int d = 0; d < idx_dim; ++d) {
                            float v = h_iq[(size_t) (qi * idx_heads + h) * idx_dim + d] * rs * hs;
                            if (d == 7 || d == 71) v *= 3.0f;
                            h_iq[(size_t) (qi * idx_heads + h) * idx_dim + d] = v;
                        }
                    }
                }
                for (int b = 0; b < tc.max_blocks; ++b) {
                    if (b % 31 == 0) {
                        h_pool[(size_t) b * idx_dim + 7] = 120.0f;
                        h_pool[(size_t) b * idx_dim + 71] = -120.0f;
                    }
                }
            }
            if (tc.zero_and_subnormal) {
                for (int qi = 0; qi < tc.rows; ++qi) {
                    if (qi % 5 == 0) {
                        std::fill(h_iq.begin() + (size_t) qi * idx_heads * idx_dim,
                                  h_iq.begin() + (size_t) (qi + 1) * idx_heads * idx_dim, 0.0f);
                    } else if (qi % 5 == 1) {
                        std::fill(h_iq.begin() + (size_t) qi * idx_heads * idx_dim,
                                  h_iq.begin() + (size_t) (qi + 1) * idx_heads * idx_dim, 1e-38f);
                    }
                }
            }
            if (tc.max_blocks == 4096) {
                // Plant 16 needle blocks to make top-512 recall representative of real attention.
                for (int ni = 0; ni < 16; ++ni) {
                    const int nb = (ni * 239 + 17) % 3900;
                    for (int d = 0; d < idx_dim; ++d) {
                        h_pool[(size_t) nb * idx_dim + d] = 1.2f * h_iq[(size_t) ((ni * 13) * idx_heads) * idx_dim + d];
                    }
                }
            }
            // Poison idx_pool entries past nv_max with NaN to verify zero reads past causal hi.
            for (int b = 0; b < tc.max_blocks; ++b) {
                if (b >= nv_max) {
                    for (int d = 0; d < idx_dim; ++d)
                        h_pool[(size_t) b * idx_dim + d] = std::numeric_limits<float>::quiet_NaN();
                }
            }

            float* d_iq = d_upload(h_iq);
            float* d_pfx = nullptr;
            float* d_pool = nullptr;
            float* d_pool_full = d_upload(h_pool);
            if (tc.pfx_blocks > 0) {
                const size_t pfx_f = (size_t) tc.pfx_blocks * idx_dim;
                std::vector<float> h_pfx(h_pool.begin(), h_pool.begin() + (ptrdiff_t) pfx_f);
                std::vector<float> h_sfx(h_pool.begin() + (ptrdiff_t) pfx_f, h_pool.end());
                d_pfx = d_upload(h_pfx);
                d_pool = tc.null_sfx ? nullptr : d_upload(h_sfx);
            } else {
                d_pool = d_upload(h_pool);
            }

            const size_t sc_elems = (size_t) tc.rows * (size_t) tc.score_stride;
            const size_t sc_bytes = sc_elems * sizeof(float);
            std::vector<uint8_t> raw_init(2 * kCanaryBytes + sc_bytes, kCanaryByte);
            const std::vector<float> sentinel(sc_elems, 777.0f);
            std::memcpy(raw_init.data() + kCanaryBytes, sentinel.data(), sc_bytes);

            uint8_t* d_got_buf = nullptr;
            ck(cudaMalloc(&d_got_buf, raw_init.size()), "alloc f16acc canary buf");
            ck(cudaMemcpy(d_got_buf, raw_init.data(), raw_init.size(), cudaMemcpyHostToDevice), "upload f16acc canary");
            float* d_sc_got = reinterpret_cast<float*>(d_got_buf + kCanaryBytes);
            float* d_sc_dir = d_upload(sentinel);
            float* d_sc_fp32 = d_upload(sentinel);

            // Reference: exact FP32 stock q4_qsa_score (v2 disabled).
            q4_qsa_select_v2_override(0);
            q4_qsa_score(d_iq, d_pool_full, d_sc_fp32, tc.score_stride, tc.max_blocks,
                         idx_heads, idx_dim, idx_block, tc.pos, tc.rows, st, nullptr);

            // Candidate: verify direct q4_qsa_score_f16acc_ada_try returns true AND q4_qsa_score_v2 matches it bit-exact
            // (proves q4_qsa_score_v2 dispatched f16acc_ada rather than silently falling back to V3-LDM/V0).
            q4_qsa_select_v2_override(1);
            q4_qsa_score_f16acc_ada_override(1);
            if (!q4_qsa_score_f16acc_ada_try(d_iq, d_pool, d_pfx, tc.pfx_blocks, d_sc_dir, tc.score_stride,
                                             tc.max_blocks, idx_heads, idx_dim, idx_block, tc.pos, tc.rows, st,
                                             nullptr)) {
                std::fprintf(stderr, "FAIL f16acc_ada direct try returned false on %s\n", tc.name);
                std::exit(1);
            }
#if defined(STRATA_POLY_HAS_KV_COW)
            QsaKv2Seg pfx{};
            pfx.idx_pool = d_pfx;
            pfx.pfx_blocks = tc.pfx_blocks;
            const QsaKv2Seg* pfx_arg = (tc.pfx_blocks > 0) ? &pfx : nullptr;
#endif
            if (!q4_qsa_score_v2(d_iq, d_pool, d_sc_got, tc.score_stride, tc.max_blocks,
                                 idx_heads, idx_dim, idx_block, tc.pos, tc.rows, st, nullptr
#if defined(STRATA_POLY_HAS_KV_COW)
                                 , pfx_arg
#endif
                                 )) {
                std::fprintf(stderr, "FAIL f16acc_ada q4_qsa_score_v2 returned false on %s\n", tc.name);
                std::exit(1);
            }
            ck(cudaStreamSynchronize(st), "sync f16acc_ada");

            std::vector<uint8_t> raw_got(raw_init.size());
            ck(cudaMemcpy(raw_got.data(), d_got_buf, raw_got.size(), cudaMemcpyDeviceToHost), "download f16acc canary");
            for (size_t i = 0; i < kCanaryBytes; ++i) {
                if (raw_got[i] != kCanaryByte || raw_got[kCanaryBytes + sc_bytes + i] != kCanaryByte) {
                    std::fprintf(stderr, "FAIL f16acc_ada 0x5a canary corrupted on %s at byte %zu\n", tc.name, i);
                    std::exit(1);
                }
            }
            std::vector<float> h_got(sc_elems);
            std::memcpy(h_got.data(), raw_got.data() + kCanaryBytes, sc_bytes);
            const auto h_dir = d_download(d_sc_dir, sc_elems);
            if (std::memcmp(h_got.data(), h_dir.data(), sc_bytes) != 0) {
                std::fprintf(stderr, "FAIL f16acc_ada q4_qsa_score_v2 did not match direct f16acc_ada_try on %s\n",
                             tc.name);
                std::exit(1);
            }
            const auto h_ref = d_download(d_sc_fp32, sc_elems);

            double num = 0.0, den = 0.0;
            for (int r = 0; r < tc.rows; ++r) {
                const long long pv = (long long) tc.pos + r + 1LL;
                const int64_t nv = pv > 0LL ? (pv / idx_block) : 0LL;
                for (int b = 0; b < tc.score_stride; ++b) {
                    const size_t idx = (size_t) r * tc.score_stride + (size_t) b;
                    if (b >= tc.max_blocks) {
                        if (f32_bits(h_got[idx]) != pad_bits) {
                            std::fprintf(stderr, "FAIL f16acc_ada pad clobbered %s r=%d b=%d\n", tc.name, r, b);
                            std::exit(1);
                        }
                    } else if (b >= nv) {
                        if (f32_bits(h_got[idx]) != neg_inf_bits) {
                            std::fprintf(stderr, "FAIL f16acc_ada -INF tail %s r=%d b=%d got=0x%08x\n",
                                         tc.name, r, b, f32_bits(h_got[idx]));
                            std::exit(1);
                        }
                    } else {
                        if (!std::isfinite(h_got[idx])) {
                            std::fprintf(stderr, "FAIL f16acc_ada non-finite %s r=%d b=%d val=%g\n",
                                         tc.name, r, b, h_got[idx]);
                            std::exit(1);
                        }
                        if (tc.zero_and_subnormal && (r % 5 == 0 || r % 5 == 1) && h_got[idx] != 0.0f) {
                            std::fprintf(stderr, "FAIL f16acc_ada zero/subnormal row %s r=%d b=%d got=%g\n",
                                         tc.name, r, b, h_got[idx]);
                            std::exit(1);
                        }
                        const double d = (double) h_got[idx] - (double) h_ref[idx];
                        num += d * d;
                        den += (double) h_ref[idx] * (double) h_ref[idx];
                    }
                }
            }
            const double rel_l2 = (den > 0.0) ? std::sqrt(num / den) : 0.0;
            if (rel_l2 > 2.0e-3) {
                std::fprintf(stderr, "FAIL f16acc_ada rel_l2=%.3e > 2e-3 on %s\n", rel_l2, tc.name);
                std::exit(1);
            }

            if (tc.max_blocks == 4096) {
                constexpr int top_k = 512;
                double rec_sum = 0.0;
                std::vector<int> ord(tc.max_blocks);
                for (int r = 0; r < tc.rows; ++r) {
                    const int nv = (int) ((tc.pos + r + 1) / idx_block);
                    const float* rr = h_ref.data() + (size_t) r * tc.score_stride;
                    const float* gr = h_got.data() + (size_t) r * tc.score_stride;
                    std::iota(ord.begin(), ord.begin() + nv, 0);
                    std::nth_element(ord.begin(), ord.begin() + top_k, ord.begin() + nv, [&](int a, int b) {
                        return (rr[a] != rr[b]) ? (rr[a] > rr[b]) : (a < b);
                    });
                    std::unordered_set<int> rset;
                    rset.reserve(top_k * 2);
                    for (int k = 0; k < top_k; ++k) rset.insert(ord[k]);
                    std::iota(ord.begin(), ord.begin() + nv, 0);
                    std::nth_element(ord.begin(), ord.begin() + top_k, ord.begin() + nv, [&](int a, int b) {
                        return (gr[a] != gr[b]) ? (gr[a] > gr[b]) : (a < b);
                    });
                    int ov = 0;
                    for (int k = 0; k < top_k; ++k) if (rset.count(ord[k])) ++ov;
                    rec_sum += (double) ov / (double) top_k;
                }
                const double recall = 100.0 * rec_sum / (double) tc.rows;
                if (recall < 99.9) {
                    std::fprintf(stderr, "FAIL f16acc_ada top-512 recall=%.3f%% < 99.9%% on %s\n", recall, tc.name);
                    std::exit(1);
                }
            }

            cudaFree(d_iq);
            if (d_pfx) cudaFree(d_pfx);
            if (d_pool) cudaFree(d_pool);
            cudaFree(d_pool_full);
            cudaFree(d_got_buf);
            cudaFree(d_sc_dir);
            cudaFree(d_sc_fp32);
        }

        // Extreme 1e5x cross-head scale imbalance + +/-1e5 key clamp (0*Inf=NaN immunity) + STRATA_QSA_SELECT_V2=2 bypass.
        {
            constexpr int e_rows = 96, e_mb = 256;
            constexpr int64_t e_pos = 1024;
            auto h_iq = make_randn((size_t) e_rows * idx_heads * idx_dim, rng, 0.5f);
            auto h_pool = make_randn((size_t) e_mb * idx_dim, rng, 0.5f);
            for (int r = 0; r < e_rows; ++r) {
                if (r % 8 == 0) {
                    // Pure zero row paired with +/-1e5 keys must produce exact 0.0f (zero 0*Inf=NaN!).
                    std::fill(h_iq.begin() + (size_t) r * idx_heads * idx_dim,
                              h_iq.begin() + (size_t) (r + 1) * idx_heads * idx_dim, 0.0f);
                } else {
                    const float hscale[4] = {1.0f, 1e5f, 1e-5f, 1.0f};
                    for (int h = 0; h < idx_heads; ++h) {
                        for (int d = 0; d < idx_dim; ++d) {
                            float v = h_iq[(size_t) (r * idx_heads + h) * idx_dim + d] * hscale[h];
                            if (h == 1 && (d == 0 || d == 1)) v = 0.0f;  // zero Q entry multiplied by +/-1e5 key!
                            h_iq[(size_t) (r * idx_heads + h) * idx_dim + d] = v;
                        }
                    }
                }
            }
            std::vector<float> h_pool_clamped = h_pool;
            for (int b = 0; b < e_mb; ++b) {
                if (b % 7 == 0) {
                    h_pool[(size_t) b * idx_dim + 0] = 1e5f;
                    h_pool[(size_t) b * idx_dim + 1] = -1e5f;
                }
                for (int d = 0; d < idx_dim; ++d) {
                    h_pool_clamped[(size_t) b * idx_dim + d] =
                        std::clamp(h_pool[(size_t) b * idx_dim + d], -65504.0f, 65504.0f);
                }
            }

            const std::vector<float> sentinel((size_t) e_rows * e_mb, 777.0f);
            float* d_iq = d_upload(h_iq);
            float* d_pool = d_upload(h_pool);
            float* d_pool_c = d_upload(h_pool_clamped);
            float* d_sc_got = d_upload(sentinel);
            float* d_sc_ref = d_upload(sentinel);
            float* d_sc_m2_on = d_upload(sentinel);
            float* d_sc_m2_off = d_upload(sentinel);

            // Reference on clamped keys (exact FP32).
            q4_qsa_select_v2_override(0);
            q4_qsa_score(d_iq, d_pool_c, d_sc_ref, e_mb, e_mb, idx_heads, idx_dim, idx_block, e_pos, e_rows, st, nullptr);

            // Candidate on unclamped +/-1e5 keys with 1e5x cross-head imbalance.
            q4_qsa_select_v2_override(1);
            q4_qsa_score_f16acc_ada_override(1);
            if (!q4_qsa_score_f16acc_ada_try(d_iq, d_pool, nullptr, 0, d_sc_got, e_mb, e_mb,
                                             idx_heads, idx_dim, idx_block, e_pos, e_rows, st, nullptr)) {
                fail("f16acc_ada extreme 1e5x imbalance/key-clamp test returned false");
            }

            // STRATA_QSA_SELECT_V2=2 (3xTF32 mode) MUST bypass f16acc_ada completely!
            q4_qsa_select_v2_override(2);
            q4_qsa_score_f16acc_ada_override(1);
            if (!q4_qsa_score_v2(d_iq, d_pool_c, d_sc_m2_on, e_mb, e_mb, idx_heads, idx_dim, idx_block,
                                 e_pos, e_rows, st, nullptr)) {
                fail("q4_qsa_score_v2 mode=2 (f16acc override=1) failed");
            }
            q4_qsa_score_f16acc_ada_override(0);
            if (!q4_qsa_score_v2(d_iq, d_pool_c, d_sc_m2_off, e_mb, e_mb, idx_heads, idx_dim, idx_block,
                                 e_pos, e_rows, st, nullptr)) {
                fail("q4_qsa_score_v2 mode=2 (f16acc override=0) failed");
            }
            ck(cudaStreamSynchronize(st), "sync f16acc_ada extreme & mode=2");

            const auto h_got = d_download(d_sc_got, sentinel.size());
            const auto h_ref = d_download(d_sc_ref, sentinel.size());
            const auto h_m2_on = d_download(d_sc_m2_on, sentinel.size());
            const auto h_m2_off = d_download(d_sc_m2_off, sentinel.size());
            if (std::memcmp(h_m2_on.data(), h_m2_off.data(), h_m2_on.size() * sizeof(float)) != 0) {
                fail("STRATA_QSA_SELECT_V2=2 did not bypass f16acc_ada");
            }
            double num = 0.0, den = 0.0;
            for (int r = 0; r < e_rows; ++r) {
                for (int b = 0; b < e_mb; ++b) {
                    const size_t idx = (size_t) r * e_mb + (size_t) b;
                    if (!std::isfinite(h_got[idx])) {
                        std::fprintf(stderr, "FAIL f16acc_ada 1e5x test non-finite r=%d b=%d val=%g\n", r, b, h_got[idx]);
                        std::exit(1);
                    }
                    if (r % 8 == 0 && h_got[idx] != 0.0f) {
                        std::fprintf(stderr, "FAIL f16acc_ada 1e5x zero row non-zero r=%d b=%d val=%g\n", r, b, h_got[idx]);
                        std::exit(1);
                    }
                    const double d = (double) h_got[idx] - (double) h_ref[idx];
                    num += d * d;
                    den += (double) h_ref[idx] * (double) h_ref[idx];
                }
            }
            const double rel_l2 = (den > 0.0) ? std::sqrt(num / den) : 0.0;
            if (rel_l2 > 2.0e-3) {
                std::fprintf(stderr, "FAIL f16acc_ada 1e5x imbalance rel_l2=%.3e > 2e-3\n", rel_l2);
                std::exit(1);
            }
            cudaFree(d_iq);
            cudaFree(d_pool);
            cudaFree(d_pool_c);
            cudaFree(d_sc_got);
            cudaFree(d_sc_ref);
            cudaFree(d_sc_m2_on);
            cudaFree(d_sc_m2_off);
        }

        // Causal pure-prefix CoW (pfx_blocks == c_hi < max_blocks, idx_pool == nullptr) +
        // CUDA Graph capture & replay + QsaScoreBf16PoolScope suppression + rollback + fail-closed guards.
        {
            constexpr int c_rows = 96;
            constexpr int c_mb = 1024;
            constexpr int64_t c_pos = 2048;
            constexpr int c_hi = (int) ((c_pos + c_rows) / idx_block);  // 536 < 1024
            const auto h_iq = make_randn((size_t) c_rows * idx_heads * idx_dim, rng, 0.7f);
            const auto h_backed = make_randn((size_t) c_hi * idx_dim, rng, 0.7f);
            const std::vector<float> sentinel((size_t) c_rows * c_mb, 777.0f);

            float* d_iq = d_upload(h_iq);
            float* d_backed = d_upload(h_backed);
            float* d_sc_sng = d_upload(sentinel);
            float* d_sc_pfx = d_upload(sentinel);
            float* d_sc_graph = d_upload(sentinel);
            float* d_sc_v3 = d_upload(sentinel);
            float* d_sc_rb = d_upload(sentinel);
            long long* d_at = nullptr;
            ck(cudaMalloc(&d_at, sizeof(long long)), "alloc f16acc at");

            q4_qsa_score_f16acc_ada_override(1);
            if (!q4_qsa_score_f16acc_ada_try(d_iq, d_backed, nullptr, 0, d_sc_sng, c_mb, c_mb,
                                             idx_heads, idx_dim, idx_block, c_pos, c_rows, st, nullptr)) {
                fail("f16acc_ada single-seg causal hi < max_blocks returned false");
            }
            if (!q4_qsa_score_f16acc_ada_try(d_iq, nullptr, d_backed, c_hi, d_sc_pfx, c_mb, c_mb,
                                             idx_heads, idx_dim, idx_block, c_pos, c_rows, st, nullptr)) {
                fail("f16acc_ada pure-prefix causal hi < max_blocks returned false");
            }
            // Must fail closed when idx_pool == nullptr and conv_blocks > pfx_blocks, or at != nullptr, or rows <= 16.
            if (q4_qsa_score_f16acc_ada_try(d_iq, nullptr, d_backed, c_hi - 1, d_sc_pfx, c_mb, c_mb,
                                             idx_heads, idx_dim, idx_block, c_pos, c_rows, st, nullptr)) {
                fail("f16acc_ada accepted null suffix when conv_blocks > pfx_blocks");
            }
            if (q4_qsa_score_f16acc_ada_try(d_iq, d_backed, nullptr, 0, d_sc_sng, c_mb, c_mb,
                                             idx_heads, idx_dim, idx_block, c_pos, c_rows, st, d_at)) {
                fail("f16acc_ada accepted non-null at");
            }
            if (q4_qsa_score_f16acc_ada_try(d_iq, d_backed, nullptr, 0, d_sc_sng, c_mb, c_mb,
                                             idx_heads, idx_dim, idx_block, c_pos, 16, st, nullptr)) {
                fail("f16acc_ada accepted rows <= 16");
            }

            // CUDA Graph capture & replay must succeed and match eager output bit-for-bit!
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ge = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture f16acc_ada");
            if (!q4_qsa_score_f16acc_ada_try(d_iq, d_backed, nullptr, 0, d_sc_graph, c_mb, c_mb,
                                             idx_heads, idx_dim, idx_block, c_pos, c_rows, st, nullptr)) {
                fail("f16acc_ada returned false during CUDA graph capture");
            }
            ck(cudaStreamEndCapture(st, &gr), "end capture f16acc_ada");
            ck(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "instantiate f16acc_ada graph");
            ck(cudaGraphLaunch(ge, st), "launch f16acc_ada graph");
            ck(cudaStreamSynchronize(st), "sync f16acc_ada graph");
            ck(cudaGraphExecDestroy(ge), "destroy f16acc_ada graph exec");
            ck(cudaGraphDestroy(gr), "destroy f16acc_ada graph");

            const auto h_sng = d_download(d_sc_sng, sentinel.size());
            const auto h_pfx = d_download(d_sc_pfx, sentinel.size());
            const auto h_gr = d_download(d_sc_graph, sentinel.size());
            if (std::memcmp(h_sng.data(), h_pfx.data(), h_sng.size() * sizeof(float)) != 0 ||
                std::memcmp(h_sng.data(), h_gr.data(), h_sng.size() * sizeof(float)) != 0) {
                fail("f16acc_ada pure-prefix or CUDA graph output diverged from eager single-seg");
            }

            // Tier-default activation, QsaScoreBf16PoolScope suppression, AUTOTUNE=0 rollback, and override(0) -> V3-LDM.
            q4_qsa_score_f16acc_ada_override(-1);
            cuda_detail::CudaTierDefaults d_tier{};
            d_tier.cuda_qsa_bscores_f16acc = true;
            cuda_detail::set_active_cuda_tier_defaults(d_tier);
            cuda_detail::set_cuda_autotune_override_for_test(1);
            if (!q4_qsa_score_f16acc_ada_enabled()) fail("f16acc_ada not enabled by tier default");
            {
                QsaScoreBf16PoolScope suppressed(d_backed, nullptr, 0, c_hi, st);
                if (suppressed.active()) fail("QsaScoreBf16PoolScope activated while f16acc_ada was enabled");
            }
            cuda_detail::set_cuda_autotune_override_for_test(0);
            if (q4_qsa_score_f16acc_ada_enabled()) fail("f16acc_ada stayed enabled under STRATA_CUDA_AUTOTUNE=0");
            if (q4_qsa_score_f16acc_ada_try(d_iq, d_backed, nullptr, 0, d_sc_sng, c_mb, c_mb,
                                             idx_heads, idx_dim, idx_block, c_pos, c_rows, st, nullptr)) {
                fail("f16acc_ada_try activated under STRATA_CUDA_AUTOTUNE=0");
            }

            // override(0) rolls back cleanly to V3-LDM (0-ULP bit-exact match + QsaScoreBf16PoolScope active).
            cuda_detail::set_cuda_autotune_override_for_test(1);
            q4_qsa_score_f16acc_ada_override(0);
            q4_qsa_score_v3_ldm_override(-1);
            q4_qsa_select_v2_override(1);
            {
                QsaScoreBf16PoolScope active_v3(d_backed, nullptr, 0, c_hi, st);
                if (!active_v3.active()) fail("QsaScoreBf16PoolScope did not reactivate after f16acc_ada override(0)");
                if (!q4_qsa_score_v2(d_iq, d_backed, d_sc_rb, c_hi, c_hi, idx_heads, idx_dim, idx_block,
                                     c_pos, c_rows, st, nullptr)) {
                    fail("q4_qsa_score_v2 rollback to V3-LDM failed");
                }
            }
            if (!q4_qsa_score_v3_ldm_try(d_iq, d_backed, nullptr, 0, d_sc_v3, c_hi, c_hi,
                                         idx_heads, idx_dim, idx_block, c_pos, c_rows, st, nullptr)) {
                fail("direct V3-LDM reference failed");
            }
            ck(cudaStreamSynchronize(st), "sync f16acc_ada rollback");
            const auto h_rb = d_download(d_sc_rb, (size_t) c_rows * c_hi);
            const auto h_v3 = d_download(d_sc_v3, (size_t) c_rows * c_hi);
            if (std::memcmp(h_rb.data(), h_v3.data(), h_rb.size() * sizeof(float)) != 0) {
                fail("f16acc_ada override(0) did not fall back 0-ULP identically to V3-LDM");
            }

            cuda_detail::reset_active_cuda_tier_defaults();
            cuda_detail::set_cuda_autotune_override_for_test(-1);
            cudaFree(d_iq);
            cudaFree(d_backed);
            cudaFree(d_sc_sng);
            cudaFree(d_sc_pfx);
            cudaFree(d_sc_graph);
            cudaFree(d_sc_v3);
            cudaFree(d_sc_rb);
            cudaFree(d_at);
        }

        q4_qsa_score_f16acc_ada_override(-1);
        q4_qsa_score_v3_ldm_override(-1);
        q4_qsa_select_v2_override(-1);
        std::printf("[PASS] test_qsa_score_f16acc_ada (single/2-seg CoW pb={1,7,63,64,65,116}, pure-pfx, odd rows/blocks/stride, pos<0, zero/subnorm, +/-150 outliers, top-512>=99.9%%, 0x5a canary, CUDA graph capture, scope suppression & rollback)\n");
    }

    // ---- 4B. Top-K: exact bitwise equality of (sel_count, sel_ids) across ALL regimes ----
    {
        struct TopKCase {
            const char* name;
            int64_t pos;
            int rows;
            int score_stride;
            int pattern;   // 0=random, 1=heavy ties (5 levels), 2=NaNs & -INF mixed
            bool use_at;
        };
        const TopKCase cases[] = {
            {"identity_dec", 500, 1, 600, 0, false},
            {"identity_prompt", 500, 32, 600, 0, false},
            {"single_part_dec", 2403, 1, 700, 0, false},
            {"single_part_dec_at", 2403, 4, 700, 0, true},
            {"single_part_prompt", 2403, 32, 700, 0, false},
            {"ties_dec_8", 4003, 8, 1200, 1, false},
            {"ties_prompt_32", 4003, 32, 1200, 1, false},
            {"nan_inf_dec", 3203, 2, 1000, 2, false},
            {"nan_inf_prompt", 3203, 32, 1000, 2, false},
            {"boundary_4096_prompt", 16380, 32, 4200, 0, false},   // crosses nv=4096 inside one batch!
            {"multi_part2_prompt", 20000, 32, 5100, 0, false},     // parts=2 merge
            {"multi_part2_ties", 20000, 32, 5100, 1, false},       // parts=2 heavy ties!
            {"multi_part3_prompt", 40000, 65, 10100, 0, false},    // parts=3 merge, non-pow2 rows
            {"multi_part3_dec", 40000, 16, 10100, 1, false},       // 16-row cluster / reg decode
            {"wide_35k_dec", 140000, 2, 35100, 0, false},          // nv=35000 > 33,792 -> wide path!
            {"wide_35k_ties", 140000, 1, 35100, 1, true},          // wide path + ties + device `at`!
        };

        long long* d_at = d_alloc<long long>(2);
        for (const auto& tc : cases) {
            std::vector<float> h_sc((size_t) tc.rows * tc.score_stride, -std::numeric_limits<float>::infinity());
            for (int r = 0; r < tc.rows; ++r) {
                const int nv = (int) ((tc.pos + r + 1) / idx_block);
                for (int b = 0; b < nv; ++b) {
                    float v = 0.0f;
                    if (tc.pattern == 0) {
                        v = randn(rng, 2.0f);
                    } else if (tc.pattern == 1) {
                        // Heavy ties: only 5 distinct scores -> stresses lowest-block-index tie-breaking!
                        v = (float) ((int) (rng() % 5) - 2) * 0.5f;
                    } else {
                        const unsigned m = rng() % 10;
                        if (m == 0) v = std::numeric_limits<float>::quiet_NaN();
                        else if (m == 1) v = -std::numeric_limits<float>::infinity();
                        else if (m == 2) v = -0.0f;
                        else v = randn(rng, 2.0f);
                    }
                    h_sc[(size_t) r * tc.score_stride + b] = v;
                }
            }

            float* d_sc = d_upload(h_sc);
            int32_t* d_ids_ref = d_alloc<int32_t>((size_t) tc.rows * sel_cap);
            int32_t* d_cnt_ref = d_alloc<int32_t>(tc.rows);
            int32_t* d_ids_v2 = d_alloc<int32_t>((size_t) tc.rows * sel_cap);
            int32_t* d_cnt_v2 = d_alloc<int32_t>(tc.rows);
            const long long at_v[2] = {(long long) tc.pos, 0};
            ck(cudaMemcpyAsync(d_at, at_v, sizeof(at_v), cudaMemcpyHostToDevice, st), "at tk");
            const long long* at_p = tc.use_at ? d_at : nullptr;

            // Stock top-k
            q4_qsa_select_v2_override(0);
            ck(cudaMemsetAsync(d_ids_ref, 0xff, (size_t) tc.rows * sel_cap * 4, st), "z id ref");
            ck(cudaMemsetAsync(d_cnt_ref, 0, (size_t) tc.rows * 4, st), "z cnt ref");
            q4_qsa_topk(d_sc, tc.score_stride, d_ids_ref, sel_cap, d_cnt_ref, top_blocks, idx_block, tc.pos,
                        tc.rows, st, at_p);
            ck(cudaStreamSynchronize(st), "sync tk ref");
            const auto h_ids_ref = d_download(d_ids_ref, (size_t) tc.rows * sel_cap);
            const auto h_cnt_ref = d_download(d_cnt_ref, tc.rows);

            // Test BOTH mode=1 (cluster on sm_90+ / reg on sm_89 / partitioned prompt) AND mode=3 (force reg/wide)
            for (int mode : {1, 3}) {
                if (tc.rows > 16 && mode == 3) continue;
                q4_qsa_select_v2_override(mode);
                ck(cudaMemsetAsync(d_ids_v2, 0xff, (size_t) tc.rows * sel_cap * 4, st), "z id v2");
                ck(cudaMemsetAsync(d_cnt_v2, 0, (size_t) tc.rows * 4, st), "z cnt v2");
                q4_qsa_topk(d_sc, tc.score_stride, d_ids_v2, sel_cap, d_cnt_v2, top_blocks, idx_block, tc.pos,
                            tc.rows, st, at_p);
                ck(cudaStreamSynchronize(st), "sync tk v2");
                const auto h_ids_v2 = d_download(d_ids_v2, (size_t) tc.rows * sel_cap);
                const auto h_cnt_v2 = d_download(d_cnt_v2, tc.rows);

                for (int r = 0; r < tc.rows; ++r) {
                    if (h_cnt_v2[r] != h_cnt_ref[r]) {
                        std::fprintf(stderr, "FAIL topk_v2 %s mode=%d r=%d: cnt got=%d ref=%d\n",
                                     tc.name, mode, r, h_cnt_v2[r], h_cnt_ref[r]);
                        std::exit(1);
                    }
                    const int c = h_cnt_ref[r];
                    for (int i = 0; i < c; ++i) {
                        const int32_t g = h_ids_v2[(size_t) r * sel_cap + i];
                        const int32_t e = h_ids_ref[(size_t) r * sel_cap + i];
                        if (g != e) {
                            std::fprintf(stderr, "FAIL topk_v2 %s mode=%d r=%d idx=%d/%d: got=%d ref=%d\n",
                                         tc.name, mode, r, i, c, g, e);
                            std::exit(1);
                        }
                    }
                }
            }
            cudaFree(d_sc);
            cudaFree(d_ids_ref);
            cudaFree(d_cnt_ref);
            cudaFree(d_ids_v2);
            cudaFree(d_cnt_v2);
        }
        cudaFree(d_at);
    }

    // ---- 4C. SMEM-512 bitonic sort + select_topk_fast merge parity vs CPU reference ----
    {
        auto cpu_order_key = [](float s) -> uint32_t {
            const float v = s + 0.0f;
            if (!(v == v)) return 0u;
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        };
        auto cpu_block_key = [&](float s, int b) -> uint64_t {
            return (static_cast<uint64_t>(cpu_order_key(s)) << 32) |
                   static_cast<uint32_t>(0xffffffffu - static_cast<uint32_t>(b));
        };
        std::vector<uint64_t> cpu_keys;
        std::vector<int32_t> cpu_blks;
        auto cpu_topk_row = [&](const float* sc_row, int nv, int n_tail, int k_top, int ib,
                                std::vector<int32_t>& out_ids, int32_t& out_cnt) {
            const int n_kv = nv * ib + n_tail;
            if (nv <= k_top) {
                out_cnt = n_kv;
                out_ids.resize((size_t) n_kv);
                for (int j = 0; j < n_kv; ++j) out_ids[(size_t) j] = j;
                return;
            }
            cpu_keys.resize((size_t) nv);
            for (int b = 0; b < nv; ++b) cpu_keys[(size_t) b] = cpu_block_key(sc_row[b], b);
            std::nth_element(cpu_keys.begin(), cpu_keys.begin() + k_top, cpu_keys.end(),
                             [](uint64_t a, uint64_t b) { return a > b; });
            cpu_blks.resize((size_t) k_top);
            for (int i = 0; i < k_top; ++i) {
                cpu_blks[(size_t) i] = static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(cpu_keys[(size_t) i]));
            }
            std::sort(cpu_blks.begin(), cpu_blks.end());
            out_cnt = k_top * ib + n_tail;
            out_ids.resize((size_t) out_cnt);
            for (int i = 0; i < k_top; ++i) {
                const int32_t base = cpu_blks[(size_t) i] * ib;
                for (int c = 0; c < ib; ++c) out_ids[(size_t) i * ib + c] = base + c;
            }
            const int head = k_top * ib;
            for (int c = 0; c < n_tail; ++c) out_ids[(size_t) head + c] = nv * ib + c;
        };

        struct PartTopKCase {
            const char* name;
            int64_t pos;       // row 0 pos; n_kv(r) = pos + r + 1
            int rows;          // > 16 to exercise partitioned prompt path
            int top_blocks;
            int idx_block;
            int pattern;       // 0=random, 1=heavy ties (>128 equal), 2=all constant, 3=NaN/-INF/narrow ties
            int misalign_off;  // int32 element offset applied to d_ids base pointer
            int cap_pad;       // extra int32s added to sel_cap (odd pad exercises alternating row alignment)
        };
        const PartTopKCase pcases[] = {
            // Single-part (nv <= 4096) covering top_blocks in {1, 17, 256, 511, 512}, idx_block in {1, 4, 8}, n_tail in {0, 1, 3}
            {"nv513_k1_ib4_t0",       513LL * 4 + 0 - 1,  20,   1, 4, 0, 0, 0},
            {"nv513_k17_ib4_t1",      513LL * 4 + 1 - 1,  20,  17, 4, 0, 0, 0},
            {"nv513_k256_ib4_t3",     513LL * 4 + 3 - 1,  20, 256, 4, 1, 0, 0},
            {"nv513_k511_ib1_t0",     513LL * 1 + 0 - 1,  20, 511, 1, 0, 0, 0},
            {"nv513_k512_ib4_mis",    513LL * 4 + 3 - 1,  20, 512, 4, 3, 1, 1},
            {"nv4096_k512_ib4_exact", 4096LL * 4 - 20,    20, 512, 4, 0, 0, 0},  // nv_max == 4096 (parts == 1)
            {"nv4096_k511_ib4_ties",  4096LL * 4 - 20,    20, 511, 4, 1, 1, 1},  // >128 ties + misaligned out
            {"nv4096_k17_ib8_const",  4096LL * 8 - 20,    20,  17, 8, 2, 0, 0},  // idx_block=8, all equal scores
            // Multi-part merge (kItemsFew, parts == 2)
            {"nv4097_k1_ib4_t0",      4097LL * 4 + 0 - 1, 20,   1, 4, 0, 0, 0},
            {"nv4097_k17_ib1_ties",   4097LL * 1 + 0 - 1, 20,  17, 1, 1, 0, 0},
            {"nv4097_k256_ib4_t1",    4097LL * 4 + 1 - 1, 20, 256, 4, 3, 1, 0},
            {"nv4097_k511_ib4_t3",    4097LL * 4 + 3 - 1, 20, 511, 4, 1, 0, 1},
            {"nv4097_k512_ib4_const", 4097LL * 4 + 0 - 1, 20, 512, 4, 2, 0, 0},
            // Multi-part FAN merge (kItemsFan, parts == 8 / 9)
            {"nv32768_k256_ib4_t0",   32768LL * 4 - 20,   20, 256, 4, 0, 0, 0},  // parts == 8 (kItemsFan, Last=true)
            {"nv32768_k512_ib4_ties", 32768LL * 4 + 1 - 1,20, 512, 4, 1, 1, 1},  // parts == 9, >128 ties, misaligned
            {"nv32768_k511_ib1_nan",  32768LL * 1 - 20,   20, 511, 1, 3, 0, 0},
            // 256K scale (nv == 65536, parts == 16 -> single FAN=16 merge; and parts == 17 -> 2-level merge)
            {"nv65536_k512_r64_p16",  65536LL * 4 - 64,   64, 512, 4, 0, 0, 0},  // 64 rows, exact parts == 16
            {"nv65536_k512_r64_ties", 65536LL * 4 - 64,   64, 512, 4, 1, 0, 0},  // 64 rows, parts == 16, >128 ties in merge!
            {"nv65536_k511_r20_p17",  65536LL * 4 + 3 - 1,20, 511, 4, 1, 1, 1},  // parts == 17 (2-level merge), misaligned
            {"nv65536_k512_r20_p17_rand", 65536LL * 4 - 1, 20, 512, 4, 0, 0, 0}, // parts == 17, Last==false fast<32> + bit 31
            {"nv65536_k512_r280_p16_scratch", 65536LL * 4 - 280, 280, 512, 4, 0, 0, 0}, // 17.5 MiB > 16 MiB scratch growth / sub-batch
            {"nv65536_k17_r20_ib1",   65536LL * 1 - 20,   20,  17, 1, 3, 0, 0},
        };

        q4_qsa_select_v2_override(1);
        std::vector<int32_t> ref_ids;
        for (const auto& tc : pcases) {
            const int nv_max = (int) ((tc.pos + tc.rows) / tc.idx_block);
            const int stride = nv_max + 7;
            const int base_cap = tc.top_blocks * tc.idx_block + tc.idx_block;
            const int row_cap = base_cap + tc.cap_pad;
            std::vector<float> h_sc((size_t) tc.rows * stride, -std::numeric_limits<float>::infinity());
            for (int r = 0; r < tc.rows; ++r) {
                const int nv = (int) ((tc.pos + r + 1) / tc.idx_block);
                float* row_p = h_sc.data() + (size_t) r * stride;
                for (int b = 0; b < nv; ++b) {
                    if (tc.pattern == 0) {
                        row_p[b] = randn(rng, 2.0f);
                    } else if (tc.pattern == 1) {
                        // Heavy ties: 5 distinct levels guarantee >128 equal scores in boundary bin.
                        row_p[b] = (float) ((int) (rng() % 5) - 2) * 0.5f;
                    } else if (tc.pattern == 2) {
                        row_p[b] = 1.0f;
                    } else {
                        const unsigned m = rng() % 12;
                        if (m == 0) row_p[b] = std::numeric_limits<float>::quiet_NaN();
                        else if (m == 1) row_p[b] = -std::numeric_limits<float>::infinity();
                        else if (m == 2) row_p[b] = -0.0f;
                        else if (m == 3) row_p[b] = 0.0f;
                        else row_p[b] = 1.0f + (float) (rng() % 64) * 1e-6f;  // narrow-range near-ties
                    }
                }
            }

            float* d_sc = d_upload(h_sc);
            const size_t total_ids = (size_t) tc.rows * row_cap + (size_t) tc.misalign_off + 4;
            int32_t* d_ids_raw = d_alloc<int32_t>(total_ids);
            int32_t* d_ids = d_ids_raw + tc.misalign_off;
            int32_t* d_cnt = d_alloc<int32_t>(tc.rows);
            ck(cudaMemsetAsync(d_ids_raw, 0x5a, total_ids * sizeof(int32_t), st), "canary ids");
            ck(cudaMemsetAsync(d_cnt, 0, (size_t) tc.rows * sizeof(int32_t), st), "zero cnt");

            const bool launched = q4_qsa_topk_v2(d_sc, stride, d_ids, row_cap, d_cnt,
                                                 tc.top_blocks, tc.idx_block, tc.pos, tc.rows, st, nullptr);
            if (!launched) {
                std::fprintf(stderr, "FAIL topk_v2_part %s: q4_qsa_topk_v2 returned false\n", tc.name);
                std::exit(1);
            }
            ck(cudaStreamSynchronize(st), "sync topk_v2_part");
            const auto h_ids_raw = d_download(d_ids_raw, total_ids);
            const auto h_cnt = d_download(d_cnt, tc.rows);

            const int32_t kCanary = 0x5a5a5a5a;
            for (int pre = 0; pre < tc.misalign_off; ++pre) {
                if (h_ids_raw[(size_t) pre] != kCanary) {
                    std::fprintf(stderr, "FAIL topk_v2_part %s: pre-canary clobbered at %d\n", tc.name, pre);
                    std::exit(1);
                }
            }
            for (int r = 0; r < tc.rows; ++r) {
                const int n_kv = (int) (tc.pos + r + 1);
                const int nv = n_kv / tc.idx_block;
                const int n_tail = n_kv - nv * tc.idx_block;
                int32_t ref_cnt = 0;
                cpu_topk_row(h_sc.data() + (size_t) r * stride, nv, n_tail, tc.top_blocks, tc.idx_block,
                             ref_ids, ref_cnt);
                if (h_cnt[(size_t) r] != ref_cnt) {
                    std::fprintf(stderr, "FAIL topk_v2_part %s r=%d: cnt got=%d ref=%d\n",
                                 tc.name, r, h_cnt[(size_t) r], ref_cnt);
                    std::exit(1);
                }
                const size_t row_off = (size_t) tc.misalign_off + (size_t) r * row_cap;
                for (int i = 0; i < ref_cnt; ++i) {
                    const int32_t g = h_ids_raw[row_off + (size_t) i];
                    const int32_t e = ref_ids[(size_t) i];
                    if (g != e) {
                        std::fprintf(stderr, "FAIL topk_v2_part %s r=%d idx=%d/%d: got=%d ref=%d\n",
                                     tc.name, r, i, ref_cnt, g, e);
                        std::exit(1);
                    }
                }
                for (int i = ref_cnt; i < row_cap; ++i) {
                    if (h_ids_raw[row_off + (size_t) i] != kCanary) {
                        std::fprintf(stderr, "FAIL topk_v2_part %s r=%d: post-row canary clobbered at %d\n",
                                     tc.name, r, i);
                        std::exit(1);
                    }
                }
            }
            cudaFree(d_sc);
            cudaFree(d_ids_raw);
            cudaFree(d_cnt);
        }

        // Cross-stream reuse (st -> st2 non-blocking) + prealloc + CUDA Graph capture safety on parts > 1.
        {
            int cur_dev = 0;
            ck(cudaGetDevice(&cur_dev), "cudaGetDevice part_ms");
            q4_qsa_select_prealloc(cur_dev, 262144, 4, 280);
            constexpr int kRows = 20;
            constexpr int kTop = 512;
            constexpr int kIb = 4;
            constexpr int64_t kPos = 65536LL * kIb - kRows;
            constexpr int kStride = 65536 + 4;
            constexpr int kCap = kTop * kIb + kIb;
            std::vector<float> h_sc1((size_t) kRows * kStride, -std::numeric_limits<float>::infinity());
            std::vector<float> h_sc2((size_t) kRows * kStride, -std::numeric_limits<float>::infinity());
            for (int r = 0; r < kRows; ++r) {
                const int nv = (int) ((kPos + r + 1) / kIb);
                for (int b = 0; b < nv; ++b) {
                    h_sc1[(size_t) r * kStride + b] = randn(rng, 2.0f);
                    h_sc2[(size_t) r * kStride + b] = randn(rng, 2.0f);
                }
            }
            float* d_sc1 = d_upload(h_sc1);
            float* d_sc2 = d_upload(h_sc2);
            int32_t* d_ids1 = d_alloc<int32_t>((size_t) kRows * kCap);
            int32_t* d_cnt1 = d_alloc<int32_t>(kRows);
            int32_t* d_ids2 = d_alloc<int32_t>((size_t) kRows * kCap);
            int32_t* d_cnt2 = d_alloc<int32_t>(kRows);

            cudaStream_t st2 = nullptr;
            ck(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking), "create st2");
            // Launch back-to-back on st then st2 without host sync -> exercises cudaStreamWaitEvent ordering.
            if (!q4_qsa_topk_v2(d_sc1, kStride, d_ids1, kCap, d_cnt1, kTop, kIb, kPos, kRows, st, nullptr))
                fail("topk_v2_part_ms st1 returned false");
            if (!q4_qsa_topk_v2(d_sc2, kStride, d_ids2, kCap, d_cnt2, kTop, kIb, kPos, kRows, st2, nullptr))
                fail("topk_v2_part_ms st2 returned false");
            ck(cudaStreamSynchronize(st), "sync st1");
            ck(cudaStreamSynchronize(st2), "sync st2");

            auto verify_buf = [&](const char* tag, int64_t pos_v, int stride_v, const std::vector<float>& h_sc,
                                  const int32_t* d_ids, const int32_t* d_cnt) {
                const auto got_ids = d_download(d_ids, (size_t) kRows * kCap);
                const auto got_cnt = d_download(d_cnt, kRows);
                for (int r = 0; r < kRows; ++r) {
                    const int n_kv = (int) (pos_v + r + 1);
                    const int nv = n_kv / kIb;
                    const int n_tail = n_kv - nv * kIb;
                    int32_t ref_cnt = 0;
                    cpu_topk_row(h_sc.data() + (size_t) r * stride_v, nv, n_tail, kTop, kIb, ref_ids, ref_cnt);
                    if (got_cnt[(size_t) r] != ref_cnt) {
                        std::fprintf(stderr, "FAIL %s r=%d cnt got=%d ref=%d\n", tag, r, got_cnt[(size_t) r], ref_cnt);
                        std::exit(1);
                    }
                    for (int i = 0; i < ref_cnt; ++i) {
                        if (got_ids[(size_t) r * kCap + i] != ref_ids[(size_t) i]) {
                            std::fprintf(stderr, "FAIL %s r=%d idx=%d got=%d ref=%d\n",
                                         tag, r, i, got_ids[(size_t) r * kCap + i], ref_ids[(size_t) i]);
                            std::exit(1);
                        }
                    }
                }
            };
            verify_buf("topk_v2_part_ms_st1", kPos, kStride, h_sc1, d_ids1, d_cnt1);
            verify_buf("topk_v2_part_ms_st2", kPos, kStride, h_sc2, d_ids2, d_cnt2);

            // (a) CUDA Graph capture on parts > 1 (nv=65536) must fail closed (return false) without invalidating capture.
            ck(cudaStreamSynchronize(st2), "pre-cap p16 sync");
            cudaGraph_t graph_p16 = nullptr;
            ck(cudaStreamBeginCapture(st2, cudaStreamCaptureModeThreadLocal), "begin capture part16");
            const bool cap_p16 = q4_qsa_topk_v2(d_sc2, kStride, d_ids2, kCap, d_cnt2, kTop, kIb, kPos, kRows, st2, nullptr);
            ck(cudaStreamEndCapture(st2, &graph_p16), "end capture part16");
            if (cap_p16) fail("topk_v2_part parts>1 capture must fail closed and return false");
            ck(cudaGraphDestroy(graph_p16), "destroy graph_p16");

            // (b) CUDA Graph capture on parts == 1 (nv=4096, 0 scratch) must return true and survive an intervening
            //     eager parts == 16 call (which touches ps.ptr) before graph replay.
            constexpr int64_t kPos1 = 4096LL * kIb - kRows;
            constexpr int kStride1 = 4096 + 4;
            std::vector<float> h_sc_p1((size_t) kRows * kStride1, -std::numeric_limits<float>::infinity());
            for (int r = 0; r < kRows; ++r) {
                const int nv = (int) ((kPos1 + r + 1) / kIb);
                for (int b = 0; b < nv; ++b) h_sc_p1[(size_t) r * kStride1 + b] = randn(rng, 2.0f);
            }
            float* d_sc_p1 = d_upload(h_sc_p1);
            ck(cudaMemsetAsync(d_ids2, 0xff, (size_t) kRows * kCap * sizeof(int32_t), st2), "reset ids2 p1");
            ck(cudaMemsetAsync(d_cnt2, 0, (size_t) kRows * sizeof(int32_t), st2), "reset cnt2 p1");
            ck(cudaStreamSynchronize(st2), "pre-cap p1 sync");
            cudaGraph_t graph_p1 = nullptr;
            cudaGraphExec_t exec_p1 = nullptr;
            ck(cudaStreamBeginCapture(st2, cudaStreamCaptureModeThreadLocal), "begin capture part1");
            const bool cap_p1 = q4_qsa_topk_v2(d_sc_p1, kStride1, d_ids2, kCap, d_cnt2, kTop, kIb, kPos1, kRows, st2, nullptr);
            ck(cudaStreamEndCapture(st2, &graph_p1), "end capture part1");
            if (!cap_p1) fail("topk_v2_part parts==1 capture returned false");
            ck(cudaGraphInstantiate(&exec_p1, graph_p1, 0), "instantiate part1 graph");

            // Intervening eager parts == 16 call on st (exercises ps.ptr) before graph replay on st2.
            ck(cudaMemsetAsync(d_ids1, 0xff, (size_t) kRows * kCap * sizeof(int32_t), st), "reset ids1 eager");
            ck(cudaMemsetAsync(d_cnt1, 0, (size_t) kRows * sizeof(int32_t), st), "reset cnt1 eager");
            if (!q4_qsa_topk_v2(d_sc1, kStride, d_ids1, kCap, d_cnt1, kTop, kIb, kPos, kRows, st, nullptr))
                fail("topk_v2_part eager parts==16 before graph replay returned false");
            ck(cudaStreamSynchronize(st), "sync eager p16");
            verify_buf("topk_v2_part_eager_p16", kPos, kStride, h_sc1, d_ids1, d_cnt1);

            ck(cudaGraphLaunch(exec_p1, st2), "launch part1 graph");
            ck(cudaStreamSynchronize(st2), "sync part1 graph");
            verify_buf("topk_v2_part1_graph", kPos1, kStride1, h_sc_p1, d_ids2, d_cnt2);

            ck(cudaGraphExecDestroy(exec_p1), "destroy exec_p1");
            ck(cudaGraphDestroy(graph_p1), "destroy graph_p1");
            cudaFree(d_sc_p1);
            ck(cudaStreamDestroy(st2), "destroy st2");
            cudaFree(d_sc1);
            cudaFree(d_sc2);
            cudaFree(d_ids1);
            cudaFree(d_cnt1);
            cudaFree(d_ids2);
            cudaFree(d_cnt2);
        }
        std::printf("[PASS] test_qsa_select_v2_part_bitonic (0-ULP vs CPU ref across nv=513..65536, parts=1..17, k=1..512, ib=1/4/8, ties/const/NaN, misaligned out, rows=280@256K, multi-stream & graph capture fail-closed/parts==1 replay)\n");
    }

    q4_qsa_select_v2_override(-1);
    std::printf("[PASS] test_qsa_select_v2 (rg bitwise + BF16/3xTF32 TC scores + partitioned/cluster/reg/wide top-k bitwise + ties + NaN)\n");
}

// ============================================================================
// Test 5: Batched RO GDN + PLE Verify & Partial Commit + Batch DF2 Tap Gather
// ============================================================================
void test_batch_ro_gdn_ple_taps(std::mt19937& rng, cudaStream_t st) {
    constexpr int s_dim = 128;
    constexpr int k_heads = 4;
    constexpr int v_heads = 8;
    constexpr int conv_dim = (2 * k_heads + v_heads) * s_dim;
    constexpr int d_inner = v_heads * s_dim;
    constexpr int n_segs = 4;
    constexpr int m_per = 4;
    constexpr int total_rows = n_segs * m_per;
    const int kept_arr[n_segs] = {0, 1, 2, 4};

    // --- 5a. GDN RO verify + partial commit vs in-place ground truth ---
    {
        auto h_qkv_gate = make_randn((size_t) total_rows * (conv_dim + d_inner), rng, 0.35f);
        auto h_beta_alpha = make_randn((size_t) total_rows * (2 * v_heads), rng, 0.5f);
        auto h_conv_w = make_randn((size_t) conv_dim * 4, rng, 0.25f);
        auto h_dt = make_randn(v_heads, rng, 0.3f);
        auto h_a = make_randn(v_heads, rng, 0.2f);
        for (float& x : h_a) x = -std::fabs(x) - 0.1f;
        auto h_onorm = make_randn(s_dim, rng, 0.2f);
        for (float& x : h_onorm) x += 1.0f;

        const size_t past_f = (size_t) 3 * conv_dim;
        const size_t st_f = (size_t) v_heads * s_dim * s_dim;
        const size_t seq_f = past_f + st_f;

        std::vector<std::vector<float>> init_past(n_segs), init_state(n_segs);
        for (int s = 0; s < n_segs; ++s) {
            init_past[(size_t) s] = make_randn(past_f, rng, 0.3f);
            init_state[(size_t) s] = make_randn(st_f, rng, 0.2f);
        }

        float* d_qg = d_upload(h_qkv_gate);
        float* d_ba = d_upload(h_beta_alpha);
        float* d_cw = d_upload(h_conv_w);
        float* d_dt = d_upload(h_dt);
        float* d_a = d_upload(h_a);
        float* d_on = d_upload(h_onorm);

        float* d_ro_raw = d_alloc<float>((size_t) total_rows * conv_dim);
        float* d_ro_qkv = d_alloc<float>((size_t) total_rows * conv_dim);
        float* d_ro_alpha = d_alloc<float>((size_t) total_rows * v_heads);
        float* d_ro_beta = d_alloc<float>((size_t) total_rows * v_heads);
        float* d_ro_out = d_alloc<float>((size_t) total_rows * d_inner);

        float* d_ref_qkv = d_alloc<float>((size_t) total_rows * conv_dim);
        float* d_ref_alpha = d_alloc<float>((size_t) total_rows * v_heads);
        float* d_ref_beta = d_alloc<float>((size_t) total_rows * v_heads);
        float* d_ref_out = d_alloc<float>((size_t) total_rows * d_inner);

        float* d_seq_mem = d_alloc<float>((size_t) n_segs * seq_f);
        std::vector<float*> ref_past(n_segs), ref_state(n_segs);
        std::vector<float*> ref_keep_past(n_segs), ref_keep_state(n_segs);
        Q4GdnSegs ro_segs{}, ref_segs{};
        ro_segs.n_segs = ref_segs.n_segs = n_segs;
        for (int s = 0; s < n_segs; ++s) {
            float* sbase = d_seq_mem + (size_t) s * seq_f;
            ck(cudaMemcpyAsync(sbase, init_past[(size_t) s].data(), past_f * sizeof(float), cudaMemcpyHostToDevice, st),
               "cp ro past");
            ck(cudaMemcpyAsync(sbase + past_f, init_state[(size_t) s].data(), st_f * sizeof(float),
                               cudaMemcpyHostToDevice, st),
               "cp ro state");
            ref_past[(size_t) s] = d_upload(init_past[(size_t) s]);
            ref_state[(size_t) s] = d_upload(init_state[(size_t) s]);
            ref_keep_past[(size_t) s] = d_upload(init_past[(size_t) s]);
            ref_keep_state[(size_t) s] = d_upload(init_state[(size_t) s]);
            ro_segs.first[s] = ref_segs.first[s] = s * m_per;
            ro_segs.rows[s] = ref_segs.rows[s] = m_per;
            ro_segs.past[s] = sbase;
            ro_segs.state[s] = sbase + past_f;
            ref_segs.past[s] = ref_past[(size_t) s];
            ref_segs.state[s] = ref_state[(size_t) s];
        }

        // 1. RO verify must match full in-place decode outputs AND leave d_seq_mem UNMODIFIED!
        q4_gdn_decode_fused_seqs_ro(d_qg, d_ba, d_cw, ro_segs, d_ro_raw, d_ro_qkv, d_ro_alpha, d_ro_beta,
                                    d_dt, d_a, d_on, d_ro_out, nullptr, s_dim, v_heads, k_heads, total_rows, 1e-6f, st);
        q4_gdn_decode_fused_seqs(d_qg, d_ba, d_cw, ref_segs, d_ref_qkv, d_ref_alpha, d_ref_beta,
                                 d_dt, d_a, d_on, d_ref_out, nullptr, s_dim, v_heads, k_heads, total_rows, 1e-6f, st);
        ck(cudaStreamSynchronize(st), "sync gdn ro vs ref");

        const auto h_ro_out = d_download(d_ro_out, (size_t) total_rows * d_inner);
        const auto h_ref_out = d_download(d_ref_out, (size_t) total_rows * d_inner);
        for (size_t i = 0; i < h_ro_out.size(); ++i) {
            if (std::fabs(h_ro_out[i] - h_ref_out[i]) > 1e-5f) {
                std::fprintf(stderr, "FAIL gdn_ro output mismatch at %zu: ro=%g ref=%g\n", i, h_ro_out[i], h_ref_out[i]);
                std::exit(1);
            }
        }
        for (int s = 0; s < n_segs; ++s) {
            const auto hp = d_download(d_seq_mem + (size_t) s * seq_f, past_f);
            const auto hs = d_download(d_seq_mem + (size_t) s * seq_f + past_f, st_f);
            if (hp != init_past[(size_t) s] || hs != init_state[(size_t) s]) {
                std::fprintf(stderr, "FAIL gdn_ro mutated state on seg %d before commit!\n", s);
                std::exit(1);
            }
        }

        // 2. Partial commit kept={0, 1, 2, 4} via q4_gdn_commit_segs_all_layers must match in-place kept[s] rows!
        Q4BatchGdnRoLayer layer{};
        layer.past_off = 0;
        layer.state_off = past_f;
        layer.raw_qkv = d_ro_raw;
        layer.qkv = d_ro_qkv;
        layer.alpha = d_ro_alpha;
        layer.beta = d_ro_beta;
        Q4BatchGdnRoLayer* d_layers = d_alloc<Q4BatchGdnRoLayer>(1);
        ck(cudaMemcpyAsync(d_layers, &layer, sizeof(layer), cudaMemcpyHostToDevice, st), "cp gdn ro layer");

        Q4BatchCommitSegs csegs{};
        csegs.n_segs = n_segs;
        for (int s = 0; s < n_segs; ++s) {
            csegs.first[s] = s * m_per;
            csegs.keep[s] = kept_arr[s];
            csegs.state_base[s] = d_seq_mem + (size_t) s * seq_f;
        }
        q4_gdn_commit_segs_all_layers(d_layers, 1, csegs, s_dim, v_heads, k_heads, st);

        // Reference: run in-place on exactly kept[s] rows for s with kept[s] > 0
        Q4GdnSegs ksegs{};
        for (int s = 0; s < n_segs; ++s) {
            if (kept_arr[s] <= 0) continue;
            const int k = ksegs.n_segs++;
            ksegs.first[k] = s * m_per;
            ksegs.rows[k] = kept_arr[s];
            ksegs.past[k] = ref_keep_past[(size_t) s];
            ksegs.state[k] = ref_keep_state[(size_t) s];
        }
        q4_gdn_decode_fused_seqs(d_qg, d_ba, d_cw, ksegs, d_ref_qkv, d_ref_alpha, d_ref_beta,
                                 d_dt, d_a, d_on, d_ref_out, nullptr, s_dim, v_heads, k_heads, total_rows, 1e-6f, st);
        ck(cudaStreamSynchronize(st), "sync gdn commit");

        for (int s = 0; s < n_segs; ++s) {
            const auto got_p = d_download(d_seq_mem + (size_t) s * seq_f, past_f);
            const auto got_s = d_download(d_seq_mem + (size_t) s * seq_f + past_f, st_f);
            const auto exp_p = d_download(ref_keep_past[(size_t) s], past_f);
            const auto exp_s = d_download(ref_keep_state[(size_t) s], st_f);
            for (size_t i = 0; i < past_f; ++i) {
                if (std::fabs(got_p[i] - exp_p[i]) > 1e-6f) {
                    std::fprintf(stderr, "FAIL gdn_commit past seg=%d kept=%d i=%zu: got=%g exp=%g\n",
                                 s, kept_arr[s], i, got_p[i], exp_p[i]);
                    std::exit(1);
                }
            }
            for (size_t i = 0; i < st_f; ++i) {
                if (std::fabs(got_s[i] - exp_s[i]) > 1e-5f) {
                    std::fprintf(stderr, "FAIL gdn_commit state seg=%d kept=%d i=%zu: got=%g exp=%g\n",
                                 s, kept_arr[s], i, got_s[i], exp_s[i]);
                    std::exit(1);
                }
            }
        }
        cudaFree(d_seq_mem);
        cudaFree(d_layers);
        for (int s = 0; s < n_segs; ++s) {
            cudaFree(ref_past[(size_t) s]);
            cudaFree(ref_state[(size_t) s]);
            cudaFree(ref_keep_past[(size_t) s]);
            cudaFree(ref_keep_state[(size_t) s]);
        }
        cudaFree(d_qg); cudaFree(d_ba); cudaFree(d_cw); cudaFree(d_dt); cudaFree(d_a); cudaFree(d_on);
        cudaFree(d_ro_raw); cudaFree(d_ro_qkv); cudaFree(d_ro_alpha); cudaFree(d_ro_beta); cudaFree(d_ro_out);
        cudaFree(d_ref_qkv); cudaFree(d_ref_alpha); cudaFree(d_ref_beta); cudaFree(d_ref_out);
    }

    // --- 5b. PLE RO verify + partial commit vs in-place ground truth ---
    {
        constexpr int hc_dim = 512;
        constexpr int ple_k = 3;
        constexpr int ple_dil = 2;
        constexpr int hlen = (ple_k - 1) * ple_dil;
        auto h_ple_in = make_randn((size_t) total_rows * hc_dim, rng, 0.4f);
        auto h_ple_gate = make_randn((size_t) total_rows * hc_dim, rng, 0.4f);
        auto h_r_init = make_randn((size_t) total_rows * hc_dim, rng, 0.4f);
        auto h_w = make_randn((size_t) ple_k * hc_dim, rng, 0.3f);
        auto h_hist_init = make_randn((size_t) n_segs * hlen * hc_dim, rng, 0.3f);

        float* d_in = d_upload(h_ple_in);
        float* d_gate = d_upload(h_ple_gate);
        float* d_ro_in = d_alloc<float>((size_t) total_rows * hc_dim);
        float* d_r_ro = d_upload(h_r_init);
        float* d_r_ref = d_upload(h_r_init);
        float* d_w = d_upload(h_w);
        float* d_hist_ro = d_upload(h_hist_init);
        float* d_hist_ref = d_upload(h_hist_init);
        float* d_hist_keep = d_upload(h_hist_init);

        SeqStates ro_s{}, ref_s{}, keep_s{};
        ro_s.n = ref_s.n = n_segs;
        Q4BatchCommitSegs csegs{};
        csegs.n_segs = n_segs;
        for (int s = 0; s < n_segs; ++s) {
            ro_s.first[s] = ref_s.first[s] = s * m_per;
            ro_s.rows[s] = ref_s.rows[s] = m_per;
            ro_s.state[s] = d_hist_ro + (size_t) s * hlen * hc_dim;
            ref_s.state[s] = d_hist_ref + (size_t) s * hlen * hc_dim;
            csegs.first[s] = s * m_per;
            csegs.keep[s] = kept_arr[s];
            csegs.state_base[s] = d_hist_ro + (size_t) s * hlen * hc_dim;
            if (kept_arr[s] > 0) {
                const int k = keep_s.n++;
                keep_s.first[k] = s * m_per;
                keep_s.rows[k] = kept_arr[s];
                keep_s.state[k] = d_hist_keep + (size_t) s * hlen * hc_dim;
            }
        }
        q4_ple_conv_res_segs_ro(d_in, d_gate, d_w, ro_s, d_ro_in, d_r_ro, hc_dim, ple_k, ple_dil, st);
        q4_ple_conv_res_seqs(d_in, d_gate, d_w, ref_s, d_r_ref, hc_dim, ple_k, ple_dil, st);
        ck(cudaStreamSynchronize(st), "sync ple ro");

        const auto h_r_ro_out = d_download(d_r_ro, h_r_init.size());
        const auto h_r_ref_out = d_download(d_r_ref, h_r_init.size());
        for (size_t i = 0; i < h_r_ro_out.size(); ++i) {
            if (std::fabs(h_r_ro_out[i] - h_r_ref_out[i]) > 1e-6f) {
                std::fprintf(stderr, "FAIL ple_ro output mismatch at %zu: ro=%g ref=%g\n",
                             i, h_r_ro_out[i], h_r_ref_out[i]);
                std::exit(1);
            }
        }
        if (d_download(d_hist_ro, h_hist_init.size()) != h_hist_init) {
            std::fprintf(stderr, "FAIL ple_ro mutated hist before commit!\n");
            std::exit(1);
        }
        q4_ple_hist_commit_segs(d_ro_in, 0, csegs, hc_dim, ple_k, ple_dil, st);
        q4_ple_conv_res_seqs(d_in, d_gate, d_w, keep_s, d_r_ref, hc_dim, ple_k, ple_dil, st);
        ck(cudaStreamSynchronize(st), "sync ple commit");
        const auto got_h = d_download(d_hist_ro, h_hist_init.size());
        const auto exp_h = d_download(d_hist_keep, h_hist_init.size());
        if (got_h != exp_h) {
            std::fprintf(stderr, "FAIL ple_commit hist mismatch!\n");
            std::exit(1);
        }
        cudaFree(d_in); cudaFree(d_gate); cudaFree(d_ro_in); cudaFree(d_r_ro); cudaFree(d_r_ref); cudaFree(d_w);
        cudaFree(d_hist_ro); cudaFree(d_hist_ref); cudaFree(d_hist_keep);
    }

    // --- 5c. q4_gather_batch_df2_taps ---
    {
        constexpr int tap_floats = 5 * 128;
        auto h_src = make_randn((size_t) total_rows * tap_floats, rng, 1.0f);
        float* d_src = d_upload(h_src);
        Q4TapGatherMap gmap{};
        const int picks[] = {0, 4, 5, 8, 9, 10, 12};
        gmap.n_rows = 7;
        for (int i = 0; i < gmap.n_rows; ++i) gmap.src_row[i] = picks[i];
        float* d_dst = d_alloc<float>((size_t) gmap.n_rows * tap_floats);
        q4_gather_batch_df2_taps(d_src, d_dst, gmap, tap_floats, st);
        ck(cudaStreamSynchronize(st), "sync tap gather");
        const auto h_dst = d_download(d_dst, (size_t) gmap.n_rows * tap_floats);
        for (int r = 0; r < gmap.n_rows; ++r) {
            for (int c = 0; c < tap_floats; ++c) {
                const float g = h_dst[(size_t) r * tap_floats + c];
                const float e = h_src[(size_t) picks[r] * tap_floats + c];
                if (g != e) {
                    std::fprintf(stderr, "FAIL tap_gather r=%d c=%d: got=%g exp=%g\n", r, c, g, e);
                    std::exit(1);
                }
            }
        }
        cudaFree(d_src);
        cudaFree(d_dst);
    }

    std::printf("[PASS] test_batch_ro_gdn_ple_taps (GDN RO+partial commit kept={0,1,2,4}, PLE RO+commit, DF2 tap gather)\n");
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("SKIP: no CUDA GPU available\n");
        return 77;
    }
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("poly_qsa_gdn_opt_test on %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount);
    if (prop.major < 8) {
        std::printf("SKIP: requires SM80+ (found sm_%d%d)\n", prop.major, prop.minor);
        return 77;
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    std::mt19937 rng(20261207u);

    test_default_on_and_override();
    test_qsa_v3(rng, st);
    test_fdec_xor(rng, st);
    test_gdn_prompt(rng, st);
    test_qsa_select_v2(rng, st);
    test_batch_ro_gdn_ple_taps(rng, st);

    ck(cudaStreamDestroy(st), "cudaStreamDestroy");
    std::printf("ALL PASSED\n");
    return 0;
}
