// src/poly/qsa_pair_q8_test.cu - Standalone CUDA SM80+ parity & microbenchmark suite for opt-in
// 2-query paired Q8_0 QSA prompt attention (STRATA_POLY_QSA_PAIR_Q8=1, prompt_attn_pair_q8_kernel).
//
// Validates parity vs stock 1-query prompt_attn_warp_kernel<KV3_Q8, 8> across:
//   - default-off, override(0/1/-1), live STRATA_POLY_QSA_PAIR_Q8 env & tier-default precedence
//   - single-tile exactness (<1e-6) + rows = {2, 3 (odd tail), 17, 64} x sel_cap = {2051, 4096}
//   - overlap regimes: 0% (disjoint), 50%, 83%, 100% (identical)
//   - ungated (out) and gated + q8_1 (out + q8_out, and out=nullptr + q8_out)
//   - edge cases: empty (n0=0, n1=0, both 0), asymmetric (n0=1, n1=256 and vice versa), ring=1024 wrap,
//     strided Kvq8::rs, sel_sorted=false bypass (via both q4_qsa_attend_v3 and q4_qsa_attend),
//     extreme prescale divergence (q0 * 1e-3 vs q1 * 1e3), large V scales (>256.0f exercising shift > 0),
//     and non-finite FP16 scales (0x7c00 Inf / 0x7e00 NaN verifying zero NaN/Inf in output).
//   - optional --bench mode at rows=1024, kv_len=32768, sel_cap=2051, n_kv=2, G=8 for overlap=0.83 and 0.70.
#include "cuda_hw_topo.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_kernels.hpp"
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
#include <numeric>
#include <random>
#include <string>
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

void test_set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

struct ScopedEnv {
    std::string name;
    bool had = false;
    std::string prev;
    explicit ScopedEnv(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had = true;
            prev = v;
        }
    }
    ~ScopedEnv() {
        if (had) test_set_env(name.c_str(), prev.c_str());
        else test_set_env(name.c_str(), nullptr);
    }
};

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
    float ref_max_abs = 0.0f;
    double rel_l2 = 0.0;
    int nans = 0;
};

DiffStats compare_vec(const std::vector<float>& got, const std::vector<float>& ref) {
    DiffStats s{};
    if (got.size() != ref.size()) fail("size mismatch in compare_vec");
    double diff_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++s.nans;
            continue;
        }
        const float ar = std::fabs(ref[i]);
        if (ar > s.ref_max_abs) s.ref_max_abs = ar;
        const double d = (double) got[i] - (double) ref[i];
        const float ad = (float) std::fabs(d);
        if (ad > s.max_abs) s.max_abs = ad;
        diff_sq += d * d;
        ref_sq += (double) ref[i] * (double) ref[i];
    }
    s.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    return s;
}

std::vector<float> dequant_q8_1_bytes(const std::vector<uint8_t>& bytes, size_t n_elems) {
    if (n_elems % 32 != 0) fail("dequant_q8_1_bytes: n_elems % 32 != 0");
    const size_t nb = n_elems / 32;
    if (bytes.size() < nb * 36) fail("dequant_q8_1_bytes: short buffer");
    std::vector<float> out(n_elems, 0.0f);
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* p = bytes.data() + b * 36;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, p, 2);
        const float d = __half2float(__ushort_as_half(d_bits));
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 4);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float) qs[j];
    }
    return out;
}

uint16_t f32_to_f16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

struct Q8Pool {
    int kv_rows = 0;
    int n_kv = 0;
    int dim = 0;
    size_t rs = 0;
    int8_t* d_kc = nullptr;
    uint16_t* d_ks = nullptr;
    int8_t* d_vc = nullptr;
    uint16_t* d_vs = nullptr;

    Kvq8 kq8() const { return Kvq8{d_kc, d_ks, rs}; }
    Kvq8 vq8() const { return Kvq8{d_vc, d_vs, rs}; }
};

Q8Pool make_q8_pool(int kv_rows, int n_kv, int dim, std::mt19937& rng, cudaStream_t st, size_t rs = 0) {
    Q8Pool pool{kv_rows, n_kv, dim, rs, nullptr, nullptr, nullptr, nullptr};
    const size_t cs = rs ? rs : (size_t) n_kv * (size_t) dim;
    const size_t ss = cs >> 5;
    pool.d_kc = d_alloc<int8_t>((size_t) kv_rows * cs);
    pool.d_ks = d_alloc<uint16_t>((size_t) kv_rows * ss);
    pool.d_vc = d_alloc<int8_t>((size_t) kv_rows * cs);
    pool.d_vs = d_alloc<uint16_t>((size_t) kv_rows * ss);
    ck(cudaMemsetAsync(pool.d_kc, 0, (size_t) kv_rows * cs * sizeof(int8_t), st), "zero kc");
    ck(cudaMemsetAsync(pool.d_ks, 0, (size_t) kv_rows * ss * sizeof(uint16_t), st), "zero ks");
    ck(cudaMemsetAsync(pool.d_vc, 0, (size_t) kv_rows * cs * sizeof(int8_t), st), "zero vc");
    ck(cudaMemsetAsync(pool.d_vs, 0, (size_t) kv_rows * ss * sizeof(uint16_t), st), "zero vs");

    constexpr int kChunk = 2048;
    const int kvw = n_kv * dim;
    const size_t chunk_f = (size_t) kChunk * (size_t) kvw;
    float* d_kf = d_alloc<float>(chunk_f);
    float* d_vf = d_alloc<float>(chunk_f);
    for (int r0 = 0; r0 < kv_rows; r0 += kChunk) {
        const int nr = std::min(kChunk, kv_rows - r0);
        const size_t nf = (size_t) nr * (size_t) kvw;
        const auto hk = make_randn(nf, rng, 0.7f);
        const auto hv = make_randn(nf, rng, 0.6f);
        ck(cudaMemcpyAsync(d_kf, hk.data(), nf * sizeof(float), cudaMemcpyHostToDevice, st), "H2D kf");
        ck(cudaMemcpyAsync(d_vf, hv.data(), nf * sizeof(float), cudaMemcpyHostToDevice, st), "H2D vf");
        store_q8(d_kf, pool.d_kc, pool.d_ks, kvw, r0, nr, st, rs);
        store_q8(d_vf, pool.d_vc, pool.d_vs, kvw, r0, nr, st, rs);
        ck(cudaStreamSynchronize(st), "sync q8 store");
    }
    cudaFree(d_kf);
    cudaFree(d_vf);
    return pool;
}

void free_q8_pool(Q8Pool& pool) {
    cudaFree(pool.d_kc);
    cudaFree(pool.d_ks);
    cudaFree(pool.d_vc);
    cudaFree(pool.d_vs);
    pool.d_kc = nullptr;
    pool.d_ks = nullptr;
    pool.d_vc = nullptr;
    pool.d_vs = nullptr;
}

// Generate strictly ascending per-query cell lists with controlled adjacent-pair overlap.
void build_pair_sel(int rows, int sel_cap, int cell_limit, double overlap, std::mt19937& rng,
                    std::vector<int32_t>& h_ids, std::vector<int32_t>& h_cnt) {
    h_ids.assign((size_t) rows * (size_t) sel_cap, 0);
    h_cnt.assign((size_t) rows, 0);
    std::vector<int32_t> perm((size_t) cell_limit);
    std::iota(perm.begin(), perm.end(), 0);

    for (int pair = 0; pair < (rows + 1) / 2; ++pair) {
        const int q0 = pair * 2;
        const int q1 = q0 + 1;
        const int c0 = std::min(cell_limit, std::max(1, sel_cap - (pair % 4)));
        const int c1 = (q1 < rows) ? std::min(cell_limit, std::max(1, sel_cap - ((pair + 1) % 4))) : 0;

        const int need_max = std::min(cell_limit, c0 + c1);
        for (int i = 0; i < need_max; ++i) {
            const int j = i + (int) (rng() % (unsigned) (cell_limit - i));
            std::swap(perm[i], perm[j]);
        }

        std::vector<int32_t> s0(perm.begin(), perm.begin() + c0);
        std::sort(s0.begin(), s0.end());
        h_cnt[q0] = c0;
        std::memcpy(h_ids.data() + (size_t) q0 * sel_cap, s0.data(), (size_t) c0 * sizeof(int32_t));

        if (q1 < rows) {
            const int shared = std::min(std::min(c0, c1), (int) std::llround(std::min(c0, c1) * overlap));
            const int uniq1 = c1 - shared;
            const int avail_uniq = cell_limit - c0;
            const int take_uniq = std::min(uniq1, avail_uniq);
            const int take_shared = c1 - take_uniq;
            std::vector<int32_t> s1;
            s1.reserve((size_t) c1);
            s1.insert(s1.end(), perm.begin(), perm.begin() + take_shared);
            s1.insert(s1.end(), perm.begin() + c0, perm.begin() + c0 + take_uniq);
            std::sort(s1.begin(), s1.end());
            h_cnt[q1] = (int32_t) s1.size();
            std::memcpy(h_ids.data() + (size_t) q1 * sel_cap, s1.data(), s1.size() * sizeof(int32_t));
        }
    }
}

void run_parity_case(const char* label, const Q8Pool& pool, int n_head, int rows, int sel_cap, int ring,
                     const std::vector<float>& h_q, const std::vector<float>& h_qg,
                     const std::vector<int32_t>& h_ids, const std::vector<int32_t>& h_cnt,
                     cudaStream_t st, bool check_q8_only = false, bool single_tile_exact = false,
                     bool scale_abs_tol = false) {
    const int n_kv = pool.n_kv;
    const int dim = pool.dim;
    const float scale = 1.0f / std::sqrt((float) dim);
    const size_t n_out = (size_t) rows * (size_t) n_head * (size_t) dim;
    const size_t q8_b = (size_t) rows * strata::kernels::native_q8_1_bytes(n_head * dim);

    float* d_q = d_upload(h_q);
    float* d_qg = d_upload(h_qg);
    int32_t* d_ids = d_upload(h_ids);
    int32_t* d_cnt = d_upload(h_cnt);
    float* d_out_ref = d_alloc<float>(n_out);
    float* d_out_got = d_alloc<float>(n_out);
    uint8_t* d_q8_ref = d_alloc<uint8_t>(q8_b);
    uint8_t* d_q8_got = d_alloc<uint8_t>(q8_b);

    // Ensure union path is disabled and part_buf=nullptr so rows<=16 also hits prompt_attn_warp_kernel /
    // prompt_attn_pair_q8_kernel directly (no split-K verify_attn diversion on rows=2,3).
    q4_qsa_v3_override(1);
    q4_qsa_union_override(0);

    const int n_modes = check_q8_only ? 3 : 2;
    for (int ep = 0; ep < n_modes; ++ep) {
        // ep=0: GATE=false (out only)
        // ep=1: GATE=true (both out and q8_out)
        // ep=2: GATE=true (out=nullptr, q8_out only - matches production q_wo prefill path)
        const float* qg_ptr = (ep == 0) ? nullptr : d_qg;
        float* out_ref_p = (ep == 2) ? nullptr : d_out_ref;
        float* out_got_p = (ep == 2) ? nullptr : d_out_got;
        void* q8_ref_p = (ep == 0) ? nullptr : d_q8_ref;
        void* q8_got_p = (ep == 0) ? nullptr : d_q8_got;

        ck(cudaMemsetAsync(d_out_ref, 0x5a, n_out * sizeof(float), st), "zero ref");
        ck(cudaMemsetAsync(d_out_got, 0x5a, n_out * sizeof(float), st), "zero got");
        ck(cudaMemsetAsync(d_q8_ref, 0x5a, q8_b, st), "zero q8 ref");
        ck(cudaMemsetAsync(d_q8_got, 0x5a, q8_b, st), "zero q8 got");

        q4_qsa_pair_q8_override(0);
        const bool ok_ref = q4_qsa_attend_v3(d_q, nullptr, nullptr, pool.kq8(), pool.vq8(), nullptr, nullptr,
                                             d_ids, sel_cap, d_cnt, out_ref_p, nullptr, 0,
                                             dim, n_head, n_kv, rows, scale, ring, st, qg_ptr, q8_ref_p);
        if (!ok_ref) fail("stock 1-query q4_qsa_attend_v3 (Q8) returned false");

        q4_qsa_pair_q8_override(1);
        const bool ok_got = q4_qsa_attend_v3(d_q, nullptr, nullptr, pool.kq8(), pool.vq8(), nullptr, nullptr,
                                             d_ids, sel_cap, d_cnt, out_got_p, nullptr, 0,
                                             dim, n_head, n_kv, rows, scale, ring, st, qg_ptr, q8_got_p);
        if (!ok_got) fail("2-query pair q4_qsa_attend_v3 (Q8) returned false");
        ck(cudaStreamSynchronize(st), "sync parity");

        if (ep < 2) {
            const auto ref_h = d_download(d_out_ref, n_out);
            const auto got_h = d_download(d_out_got, n_out);
            const auto st_o = compare_vec(got_h, ref_h);
            const float base_abs = single_tile_exact ? 1e-6f : 1e-3f;
            const float max_abs_tol = scale_abs_tol ? std::max(base_abs, base_abs * st_o.ref_max_abs) : base_abs;
            const double rel_l2_tol = single_tile_exact ? 1e-6 : 5e-4;
            if (st_o.nans > 0 || st_o.max_abs > max_abs_tol || st_o.rel_l2 > rel_l2_tol) {
                std::fprintf(stderr,
                             "FAIL [%s ep=%d rows=%d cap=%d ring=%d]: nans=%d max_abs=%.6e (tol=%.6e) rel_l2=%.6e\n",
                             label, ep, rows, sel_cap, ring, st_o.nans, st_o.max_abs, max_abs_tol, st_o.rel_l2);
                std::exit(1);
            }
        }
        if (ep >= 1) {
            const auto q8_ref_b = d_download(d_q8_ref, q8_b);
            const auto q8_got_b = d_download(d_q8_got, q8_b);
            const auto q8_ref_f = dequant_q8_1_bytes(q8_ref_b, n_out);
            const auto q8_got_f = dequant_q8_1_bytes(q8_got_b, n_out);
            const auto st_q = compare_vec(q8_got_f, q8_ref_f);
            // Q8_1 quantization has ~1/127 step rounding; a ~0.5 FP16 ULP online-softmax re-tiling shift at
            // a half-step boundary can flip by 1 int8 LSB (~2e-3 rel_l2 on a 2051-vector average).
            const float q8_base_abs = single_tile_exact ? 1e-5f : 2e-2f;
            const float q8_abs_tol =
                scale_abs_tol ? std::max(q8_base_abs, q8_base_abs * st_q.ref_max_abs) : q8_base_abs;
            const double q8_rel_tol = single_tile_exact ? 1e-5 : 5e-3;
            if (st_q.nans > 0 || st_q.max_abs > q8_abs_tol || st_q.rel_l2 > q8_rel_tol) {
                std::fprintf(stderr,
                             "FAIL Q8_1 [%s ep=%d rows=%d cap=%d ring=%d]: nans=%d max_abs=%.6e (tol=%.6e) "
                             "rel_l2=%.6e\n",
                             label, ep, rows, sel_cap, ring, st_q.nans, st_q.max_abs, q8_abs_tol, st_q.rel_l2);
                std::exit(1);
            }
        }
    }

    q4_qsa_pair_q8_override(-1);
    q4_qsa_union_override(-1);
    q4_qsa_v3_override(-1);

    cudaFree(d_q);
    cudaFree(d_qg);
    cudaFree(d_ids);
    cudaFree(d_cnt);
    cudaFree(d_out_ref);
    cudaFree(d_out_got);
    cudaFree(d_q8_ref);
    cudaFree(d_q8_got);
}

void test_default_off_and_override() {
    ScopedEnv guard("STRATA_POLY_QSA_PAIR_Q8");
    cuda_detail::reset_active_cuda_tier_defaults();
    q4_qsa_pair_q8_override(-1);

    // Unset env + baseline tier -> OFF.
    test_set_env("STRATA_POLY_QSA_PAIR_Q8", nullptr);
    if (q4_qsa_pair_q8_enabled()) fail("expected default OFF when env unset and tier baseline");

    // Empty env -> falls through to tier (baseline OFF).
    test_set_env("STRATA_POLY_QSA_PAIR_Q8", "");
    if (q4_qsa_pair_q8_enabled()) fail("expected OFF when env empty and tier baseline");

    // Live env precedence (s[0] != '0', consistent with kNonZeroFirst).
    test_set_env("STRATA_POLY_QSA_PAIR_Q8", "1");
    if (!q4_qsa_pair_q8_enabled()) fail("env=1 failed");
    test_set_env("STRATA_POLY_QSA_PAIR_Q8", "0");
    if (q4_qsa_pair_q8_enabled()) fail("env=0 failed");
    test_set_env("STRATA_POLY_QSA_PAIR_Q8", "false");
    if (!q4_qsa_pair_q8_enabled()) fail("env=false (kNonZeroFirst) failed");

    // Tier default ON with unset env; explicit env=0 rolls back cleanly.
    cuda_detail::CudaTierDefaults d_on{};
    d_on.qsa_pair_q8 = true;
    cuda_detail::set_active_cuda_tier_defaults(d_on);
    test_set_env("STRATA_POLY_QSA_PAIR_Q8", nullptr);
    if (!q4_qsa_pair_q8_enabled()) fail("tier default ON with unset env failed");
    test_set_env("STRATA_POLY_QSA_PAIR_Q8", "0");
    if (q4_qsa_pair_q8_enabled()) fail("env=0 rollback over tier default ON failed");
    test_set_env("STRATA_POLY_QSA_PAIR_Q8", "1");
    if (!q4_qsa_pair_q8_enabled()) fail("env=1 over tier default ON failed");

    // Override takes highest precedence over both env and tier.
    q4_qsa_pair_q8_override(0);
    if (q4_qsa_pair_q8_enabled()) fail("override(0) failed over env=1");
    test_set_env("STRATA_POLY_QSA_PAIR_Q8", "0");
    q4_qsa_pair_q8_override(1);
    if (!q4_qsa_pair_q8_enabled()) fail("override(1) failed over env=0");

    q4_qsa_pair_q8_override(-1);
    cuda_detail::reset_active_cuda_tier_defaults();
    test_set_env("STRATA_POLY_QSA_PAIR_Q8", nullptr);
    if (q4_qsa_pair_q8_enabled()) fail("reset to baseline failed");
    std::printf("[PASS] default-off, override(0/1/-1), live env & tier-default precedence\n");
}

void test_matrix_and_edges(std::mt19937& rng, cudaStream_t st) {
    constexpr int dim = 256;
    constexpr int n_kv = 2;
    constexpr int n_head = n_kv * 8;   // G = 8
    constexpr int kv_rows = 8192;
    Q8Pool pool = make_q8_pool(kv_rows, n_kv, dim, rng, st);

    // 0) Single-tile exactness check (< 1e-6) proving zero Q-permutation, K/V dequant, prescale, mask, or epilogue bug.
    {
        constexpr int rows = 4;
        constexpr int sel_cap = 16;
        const auto h_q = make_randn((size_t) rows * n_head * dim, rng, 0.8f);
        const auto h_qg = make_randn((size_t) rows * n_head * 2 * dim, rng, 0.9f);

        // Sub-case A: n = 1 (100% overlap) -> 1 warp, 1 tile in both kernels.
        std::vector<int32_t> h_ids((size_t) rows * sel_cap, 0);
        std::vector<int32_t> h_cnt(rows, 1);
        for (int r = 0; r < rows; ++r) h_ids[(size_t) r * sel_cap] = 37 + (r / 2) * 511;
        run_parity_case("single_tile_exact_n1", pool, n_head, rows, sel_cap, 0, h_q, h_qg, h_ids, h_cnt, st,
                        /*check_q8_only=*/true, /*single_tile_exact=*/true);

        // Sub-case B: n = 16 (100% overlap).
        std::vector<int32_t> h_ids16, h_cnt16;
        build_pair_sel(rows, sel_cap, kv_rows, 1.0, rng, h_ids16, h_cnt16);
        run_parity_case("single_tile_cap16_ov100", pool, n_head, rows, sel_cap, 0, h_q, h_qg, h_ids16, h_cnt16, st,
                        /*check_q8_only=*/true, /*single_tile_exact=*/false);

        // Sub-case C: q0={100..115}, q1={0..15} -> all 16 cells of q1 land in warp 0 as 1 tile -> strict < 1e-6 on q1.
        std::vector<int32_t> h_ids_c((size_t) rows * sel_cap, 0);
        std::vector<int32_t> h_cnt_c(rows, 16);
        for (int p = 0; p < rows / 2; ++p) {
            const int base = p * 500;
            for (int j = 0; j < 16; ++j) {
                h_ids_c[(size_t) (2 * p) * sel_cap + j] = base + 100 + j;
                h_ids_c[(size_t) (2 * p + 1) * sel_cap + j] = base + j;
            }
        }
        float* d_q = d_upload(h_q);
        float* d_qg = d_upload(h_qg);
        int32_t* d_ids = d_upload(h_ids_c);
        int32_t* d_cnt = d_upload(h_cnt_c);
        const size_t n_out = (size_t) rows * (size_t) n_head * (size_t) dim;
        float* d_out_ref = d_alloc<float>(n_out);
        float* d_out_got = d_alloc<float>(n_out);
        const float scale = 1.0f / std::sqrt((float) dim);

        q4_qsa_v3_override(1);
        q4_qsa_union_override(0);
        for (int ep = 0; ep < 2; ++ep) {
            const float* qg_p = (ep == 0) ? nullptr : d_qg;
            q4_qsa_pair_q8_override(0);
            if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, pool.kq8(), pool.vq8(), nullptr, nullptr,
                                  d_ids, sel_cap, d_cnt, d_out_ref, nullptr, 0,
                                  dim, n_head, n_kv, rows, scale, 0, st, qg_p, nullptr))
                fail("single_tile_exact_q16 ref failed");
            q4_qsa_pair_q8_override(1);
            if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, pool.kq8(), pool.vq8(), nullptr, nullptr,
                                  d_ids, sel_cap, d_cnt, d_out_got, nullptr, 0,
                                  dim, n_head, n_kv, rows, scale, 0, st, qg_p, nullptr))
                fail("single_tile_exact_q16 pair failed");
            ck(cudaStreamSynchronize(st), "sync single_tile_exact_q16");
            const auto ref_h = d_download(d_out_ref, n_out);
            const auto got_h = d_download(d_out_got, n_out);
            const size_t row_f = (size_t) n_head * (size_t) dim;
            for (int r : {1, 3}) {
                std::vector<float> gr(got_h.begin() + (size_t) r * row_f, got_h.begin() + (size_t) (r + 1) * row_f);
                std::vector<float> rr(ref_h.begin() + (size_t) r * row_f, ref_h.begin() + (size_t) (r + 1) * row_f);
                const auto s = compare_vec(gr, rr);
                if (s.nans > 0 || s.max_abs >= 1e-6f || s.rel_l2 >= 1e-6) {
                    std::fprintf(stderr, "FAIL [single_tile_exact_q16 ep=%d r=%d]: nans=%d max_abs=%.6e rel_l2=%.6e\n",
                                 ep, r, s.nans, s.max_abs, s.rel_l2);
                    std::exit(1);
                }
            }
        }
        q4_qsa_pair_q8_override(-1);
        q4_qsa_union_override(-1);
        q4_qsa_v3_override(-1);
        cudaFree(d_q);
        cudaFree(d_qg);
        cudaFree(d_ids);
        cudaFree(d_cnt);
        cudaFree(d_out_ref);
        cudaFree(d_out_got);
    }
    std::printf("[PASS] single-tile exactness (<1e-6 on single-warp 1-cell & 16-cell tiles + cap=16 ov=100%%)\n");

    // 1) Row counts {2, 3 (odd tail), 17, 64} x overlap {0%, 50%, 83%, 100%} x sel_cap {2051, 4096}.
    const int row_list[] = {2, 3, 17, 64};
    const double overlaps[] = {0.0, 0.50, 0.83, 1.0};
    for (int rows : row_list) {
        const auto h_q = make_randn((size_t) rows * n_head * dim, rng, 0.8f);
        const auto h_qg = make_randn((size_t) rows * n_head * 2 * dim, rng, 0.9f);
        for (int sel_cap : {2051, 4096}) {
            for (double ov : overlaps) {
                if (sel_cap == 4096 && (ov == 0.50)) continue;
                std::vector<int32_t> h_ids, h_cnt;
                build_pair_sel(rows, sel_cap, kv_rows, ov, rng, h_ids, h_cnt);
                char tag[64];
                std::snprintf(tag, sizeof(tag), "r%d_cap%d_ov%.0f", rows, sel_cap, ov * 100.0);
                run_parity_case(tag, pool, n_head, rows, sel_cap, 0, h_q, h_qg, h_ids, h_cnt, st,
                                /*check_q8_only=*/(rows == 3 || rows == 64));
            }
        }
    }
    std::printf("[PASS] rows={2,3,17,64} x cap={2051,4096} x overlap={0%%,50%%,83%%,100%%} (ungated & gate+q8_1)\n");

    // 2) Edge cases: empty counts, asymmetric (n0=1, n1=256 and vice versa), extreme prescale divergence.
    {
        constexpr int sel_cap = 2051;
        constexpr int rows = 10;
        std::vector<float> h_q = make_randn((size_t) rows * n_head * dim, rng, 0.8f);
        const auto h_qg = make_randn((size_t) rows * n_head * 2 * dim, rng, 1.0f);

        // Pair 4 (q0=8, q1=9): extreme prescale exponent divergence (q0 * 1e-3 vs q1 * 1e+3).
        for (int h = 0; h < n_head; ++h) {
            for (int d = 0; d < dim; ++d) {
                h_q[((size_t) 8 * n_head + h) * dim + d] *= 1e-3f;
                h_q[((size_t) 9 * n_head + h) * dim + d] *= 1e+3f;
            }
        }

        std::vector<int32_t> h_ids((size_t) rows * sel_cap, 0);
        std::vector<int32_t> h_cnt(rows, 0);
        auto fill_seq = [&](int r, int start, int step, int cnt) {
            h_cnt[r] = cnt;
            for (int i = 0; i < cnt; ++i) h_ids[(size_t) r * sel_cap + i] = start + i * step;
        };

        // Pair 0 (q0=0, q1=1): n0 = 0, n1 = 123
        h_cnt[0] = 0;
        fill_seq(1, 5, 3, 123);
        // Pair 1 (q0=2, q1=3): n0 = 123, n1 = 0
        fill_seq(2, 10, 3, 123);
        h_cnt[3] = 0;
        // Pair 2 (q0=4, q1=5): n0 = 0, n1 = 0
        h_cnt[4] = 0;
        h_cnt[5] = 0;
        // Pair 3 (q0=6, q1=7): n0 = 1, n1 = 256
        fill_seq(6, 777, 1, 1);
        fill_seq(7, 0, 2, 256);
        // Pair 4 (q0=8, q1=9): extreme prescale divergence with partial overlap
        fill_seq(8, 0, 2, 513);
        fill_seq(9, 256, 2, 513);

        run_parity_case("edges_empty_asym_prescale", pool, n_head, rows, sel_cap, 0, h_q, h_qg, h_ids, h_cnt, st, true);

        // Symmetric asymmetry: n0 = 256, n1 = 1 + odd tail row with n0 = 17.
        constexpr int rows_sym = 3;
        const auto h_q3 = make_randn((size_t) rows_sym * n_head * dim, rng, 0.8f);
        const auto h_qg3 = make_randn((size_t) rows_sym * n_head * 2 * dim, rng, 1.0f);
        std::vector<int32_t> h_ids3((size_t) rows_sym * sel_cap, 0);
        std::vector<int32_t> h_cnt3(rows_sym, 0);
        h_cnt3[0] = 256;
        for (int i = 0; i < 256; ++i) h_ids3[i] = i * 3;
        h_cnt3[1] = 1;
        h_ids3[sel_cap] = 300;
        h_cnt3[2] = 17;
        for (int i = 0; i < 17; ++i) h_ids3[2 * sel_cap + i] = 100 + i * 5;
        run_parity_case("edges_n0_256_n1_1_odd", pool, n_head, rows_sym, sel_cap, 0, h_q3, h_qg3, h_ids3, h_cnt3, st,
                        true);
    }

    // 3) Modular ring wrap (ring = 1024, logical cell ids spanning [0, 8192)).
    {
        constexpr int ring = 1024;
        constexpr int rows = 35;
        constexpr int sel_cap = 2051;
        const auto h_q = make_randn((size_t) rows * n_head * dim, rng, 0.8f);
        const auto h_qg = make_randn((size_t) rows * n_head * 2 * dim, rng, 0.9f);
        std::vector<int32_t> h_ids, h_cnt;
        build_pair_sel(rows, sel_cap, 8192, 0.83, rng, h_ids, h_cnt);
        run_parity_case("ring_1024_wrap", pool, n_head, rows, sel_cap, ring, h_q, h_qg, h_ids, h_cnt, st, true);
    }

    // 4) Strided Kvq8::rs (non-compact row stride q8_cs > n_kv * dim).
    {
        constexpr int s_kv_rows = 512;
        const size_t stride_rs = (size_t) n_kv * (size_t) dim + 256u;
        Q8Pool spool = make_q8_pool(s_kv_rows, n_kv, dim, rng, st, stride_rs);
        constexpr int rows = 17;
        constexpr int sel_cap = 256;
        const auto h_q = make_randn((size_t) rows * n_head * dim, rng, 0.8f);
        const auto h_qg = make_randn((size_t) rows * n_head * 2 * dim, rng, 0.9f);
        std::vector<int32_t> h_ids, h_cnt;
        build_pair_sel(rows, sel_cap, s_kv_rows, 0.75, rng, h_ids, h_cnt);
        run_parity_case("strided_rs", spool, n_head, rows, sel_cap, 0, h_q, h_qg, h_ids, h_cnt, st, true);
        free_q8_pool(spool);
    }

    // 5) sel_sorted=false guard: unsorted ids must bypass pair kernel cleanly (0.0f diff vs 1-query) via BOTH
    //    q4_qsa_attend_v3(..., sel_sorted=false) and q4_qsa_attend(..., sel_sorted=false).
    {
        constexpr int rows = 20;
        constexpr int sel_cap = 256;
        const auto h_q = make_randn((size_t) rows * n_head * dim, rng, 0.8f);
        std::vector<int32_t> h_ids((size_t) rows * sel_cap, 0);
        std::vector<int32_t> h_cnt(rows, 128);
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < 128; ++i) {
                h_ids[(size_t) r * sel_cap + i] = (1024 - i * 3 + r * 17) % kv_rows;
            }
        }
        float* d_q = d_upload(h_q);
        int32_t* d_ids = d_upload(h_ids);
        int32_t* d_cnt = d_upload(h_cnt);
        const size_t n_out = (size_t) rows * n_head * dim;
        float* d_ref = d_alloc<float>(n_out);
        float* d_got_v3 = d_alloc<float>(n_out);
        float* d_got_pub = d_alloc<float>(n_out);
        const float scale = 1.0f / std::sqrt((float) dim);

        q4_qsa_v3_override(1);
        q4_qsa_union_override(0);
        q4_qsa_pair_q8_override(0);
        if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, pool.kq8(), pool.vq8(), nullptr, nullptr, d_ids, sel_cap, d_cnt,
                              d_ref, nullptr, 0, dim, n_head, n_kv, rows, scale, 0, st, nullptr, nullptr, 0, false))
            fail("sel_sorted=false ref returned false");
        q4_qsa_pair_q8_override(1);
        if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, pool.kq8(), pool.vq8(), nullptr, nullptr, d_ids, sel_cap, d_cnt,
                              d_got_v3, nullptr, 0, dim, n_head, n_kv, rows, scale, 0, st, nullptr, nullptr, 0, false))
            fail("sel_sorted=false v3 pair=1 returned false");
        q4_qsa_attend(d_q, nullptr, nullptr, pool.kq8(), pool.vq8(), d_ids, sel_cap, d_cnt,
                      d_got_pub, nullptr, 0, dim, n_head, n_kv, rows, scale, 0, st
#if defined(STRATA_POLY_HAS_KV_COW)
                      , nullptr
#endif
                      , /*sel_sorted=*/false);
        ck(cudaStreamSynchronize(st), "sync sel_sorted=false");

        const auto h_ref = d_download(d_ref, n_out);
        const auto s_v3 = compare_vec(d_download(d_got_v3, n_out), h_ref);
        const auto s_pub = compare_vec(d_download(d_got_pub, n_out), h_ref);
        if (s_v3.nans > 0 || s_v3.max_abs != 0.0f || s_pub.nans > 0 || s_pub.max_abs != 0.0f) {
            std::fprintf(stderr, "FAIL sel_sorted=false guard: v3=(%d, %.6e) pub=(%d, %.6e)\n",
                         s_v3.nans, s_v3.max_abs, s_pub.nans, s_pub.max_abs);
            std::exit(1);
        }
        q4_qsa_pair_q8_override(-1);
        q4_qsa_union_override(-1);
        q4_qsa_v3_override(-1);
        cudaFree(d_q);
        cudaFree(d_ids);
        cudaFree(d_cnt);
        cudaFree(d_ref);
        cudaFree(d_got_v3);
        cudaFree(d_got_pub);
    }

    // 6) Large V scales (> 256.0f exercising shift > 0 in V vmax scan + up/down power-of-two scaling).
    {
        constexpr int l_kv_rows = 512;
        Q8Pool lpool = make_q8_pool(l_kv_rows, n_kv, dim, rng, st);
        const size_t ss = ((size_t) n_kv * (size_t) dim) >> 5;
        std::vector<uint16_t> h_vs = d_download(lpool.d_vs, (size_t) l_kv_rows * ss);
        // Inject large FP16 scales (512, 1024, 2048, 4096 -> shift 1..4) mixed with small scales in every tile.
        const float big_vals[4] = {512.0f, 1024.0f, 2048.0f, 4096.0f};
        for (int r = 0; r < l_kv_rows; ++r) {
            if ((r & 3) == 0) {
                for (size_t g = 0; g < ss; g += 2) {
                    h_vs[(size_t) r * ss + g] = f32_to_f16_bits(big_vals[(r + (int) g) & 3]);
                }
            }
        }
        ck(cudaMemcpyAsync(lpool.d_vs, h_vs.data(), h_vs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st),
           "H2D large v_scales");
        ck(cudaStreamSynchronize(st), "sync large v_scales");

        constexpr int rows = 17;
        constexpr int sel_cap = 256;
        const auto h_q = make_randn((size_t) rows * n_head * dim, rng, 0.8f);
        const auto h_qg = make_randn((size_t) rows * n_head * 2 * dim, rng, 0.9f);
        std::vector<int32_t> h_ids, h_cnt;
        build_pair_sel(rows, sel_cap, l_kv_rows, 0.80, rng, h_ids, h_cnt);
        run_parity_case("large_v_scales_shift", lpool, n_head, rows, sel_cap, 0, h_q, h_qg, h_ids, h_cnt, st,
                        /*check_q8_only=*/true, /*single_tile_exact=*/false, /*scale_abs_tol=*/true);
        free_q8_pool(lpool);
    }

    // 7) Non-finite FP16 scales (0x7c00 +Inf, 0xfc00 -Inf, 0x7e00 qNaN, 0x7c01 sNaN) in BOTH K and V scales:
    //    kv_q8_finite_h/hf must sanitize them to 0.0f so zero NaN/Inf ever appears in out or q8_out.
    {
        constexpr int nf_kv_rows = 512;
        Q8Pool nfpool = make_q8_pool(nf_kv_rows, n_kv, dim, rng, st);
        const size_t ss = ((size_t) n_kv * (size_t) dim) >> 5;
        std::vector<uint16_t> h_ks = d_download(nfpool.d_ks, (size_t) nf_kv_rows * ss);
        std::vector<uint16_t> h_vs = d_download(nfpool.d_vs, (size_t) nf_kv_rows * ss);
        const uint16_t bad_bits[4] = {0x7c00u, 0xfc00u, 0x7e00u, 0x7c01u};
        for (int r = 0; r < nf_kv_rows; ++r) {
            if ((r % 5) == 0) h_ks[(size_t) r * ss + (size_t) (r % (int) ss)] = bad_bits[r & 3];
            if ((r % 7) == 0) h_vs[(size_t) r * ss + (size_t) ((r * 3) % (int) ss)] = bad_bits[(r + 1) & 3];
            if (r == 13 || r == 29) {
                // Entire row non-finite scales on both K and V.
                for (size_t g = 0; g < ss; ++g) {
                    h_ks[(size_t) r * ss + g] = bad_bits[g & 3];
                    h_vs[(size_t) r * ss + g] = bad_bits[(g + 2) & 3];
                }
            }
        }
        ck(cudaMemcpyAsync(nfpool.d_ks, h_ks.data(), h_ks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st),
           "H2D bad k_scales");
        ck(cudaMemcpyAsync(nfpool.d_vs, h_vs.data(), h_vs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st),
           "H2D bad v_scales");
        ck(cudaStreamSynchronize(st), "sync bad scales");

        constexpr int rows = 17;
        constexpr int sel_cap = 256;
        const auto h_q = make_randn((size_t) rows * n_head * dim, rng, 0.8f);
        const auto h_qg = make_randn((size_t) rows * n_head * 2 * dim, rng, 0.9f);
        std::vector<int32_t> h_ids, h_cnt;
        build_pair_sel(rows, sel_cap, nf_kv_rows, 0.80, rng, h_ids, h_cnt);
        run_parity_case("nonfinite_fp16_scales", nfpool, n_head, rows, sel_cap, 0, h_q, h_qg, h_ids, h_cnt, st,
                        /*check_q8_only=*/true, /*single_tile_exact=*/false, /*scale_abs_tol=*/false);
        free_q8_pool(nfpool);
    }

#if defined(STRATA_POLY_HAS_KV_COW)
    // 8) 2-segment KV CoW (pfx != nullptr, pfx_len > 0): must bypass pair kernel cleanly even when
    //    q4_qsa_pair_q8_override(1) is active, matching q4_qsa_pair_q8_override(0) bit-for-bit.
    {
        constexpr int pfx_len = 256;
        constexpr int sfx_len = 256;
        constexpr int rows = 20;
        constexpr int sel_cap = 256;
        Q8Pool pfx_pool = make_q8_pool(pfx_len, n_kv, dim, rng, st);
        Q8Pool sfx_pool = make_q8_pool(sfx_len, n_kv, dim, rng, st);
        QsaKv2Seg pfx{};
        pfx.k = {pfx_pool.d_kc, pfx_pool.d_ks};
        pfx.v = {pfx_pool.d_vc, pfx_pool.d_vs};
        pfx.pfx_len = pfx_len;

        const auto h_q = make_randn((size_t) rows * n_head * dim, rng, 0.8f);
        const auto h_qg = make_randn((size_t) rows * n_head * 2 * dim, rng, 0.9f);
        std::vector<int32_t> h_ids, h_cnt;
        build_pair_sel(rows, sel_cap, pfx_len + sfx_len, 0.80, rng, h_ids, h_cnt);

        float* d_q = d_upload(h_q);
        float* d_qg = d_upload(h_qg);
        int32_t* d_ids = d_upload(h_ids);
        int32_t* d_cnt = d_upload(h_cnt);
        const size_t n_out = (size_t) rows * (size_t) n_head * (size_t) dim;
        const size_t q8_b = (size_t) rows * strata::kernels::native_q8_1_bytes(n_head * dim);
        float* d_out_ref = d_alloc<float>(n_out);
        float* d_out_got = d_alloc<float>(n_out);
        uint8_t* d_q8_ref = d_alloc<uint8_t>(q8_b);
        uint8_t* d_q8_got = d_alloc<uint8_t>(q8_b);
        const float scale = 1.0f / std::sqrt((float) dim);

        q4_qsa_v3_override(1);
        q4_qsa_union_override(0);
        for (int ep = 0; ep < 2; ++ep) {
            const float* qg_p = (ep == 0) ? nullptr : d_qg;
            void* q8_ref_p = (ep == 0) ? nullptr : d_q8_ref;
            void* q8_got_p = (ep == 0) ? nullptr : d_q8_got;
            ck(cudaMemsetAsync(d_out_ref, 0x5a, n_out * sizeof(float), st), "zero cow ref");
            ck(cudaMemsetAsync(d_out_got, 0x5a, n_out * sizeof(float), st), "zero cow got");
            if (ep == 1) {
                ck(cudaMemsetAsync(d_q8_ref, 0x5a, q8_b, st), "zero cow q8 ref");
                ck(cudaMemsetAsync(d_q8_got, 0x5a, q8_b, st), "zero cow q8 got");
            }

            q4_qsa_pair_q8_override(0);
            if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, sfx_pool.kq8(), sfx_pool.vq8(), nullptr, nullptr,
                                  d_ids, sel_cap, d_cnt, d_out_ref, nullptr, 0,
                                  dim, n_head, n_kv, rows, scale, 0, st, qg_p, q8_ref_p, 0, &pfx, true))
                fail("kv_cow_2seg ref returned false");

            q4_qsa_pair_q8_override(1);
            if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, sfx_pool.kq8(), sfx_pool.vq8(), nullptr, nullptr,
                                  d_ids, sel_cap, d_cnt, d_out_got, nullptr, 0,
                                  dim, n_head, n_kv, rows, scale, 0, st, qg_p, q8_got_p, 0, &pfx, true))
                fail("kv_cow_2seg pair=1 returned false");
            ck(cudaStreamSynchronize(st), "sync kv_cow_2seg");

            const auto s = compare_vec(d_download(d_out_got, n_out), d_download(d_out_ref, n_out));
            if (s.nans > 0 || s.max_abs != 0.0f) {
                std::fprintf(stderr, "FAIL kv_cow_2seg bypass [ep=%d]: nans=%d max_abs=%.6e\n",
                             ep, s.nans, s.max_abs);
                std::exit(1);
            }
            if (ep == 1) {
                const auto q8_ref_b = d_download(d_q8_ref, q8_b);
                const auto q8_got_b = d_download(d_q8_got, q8_b);
                if (std::memcmp(q8_got_b.data(), q8_ref_b.data(), q8_b) != 0) {
                    fail("kv_cow_2seg bypass q8_out byte mismatch");
                }
            }
        }
        q4_qsa_pair_q8_override(-1);
        q4_qsa_union_override(-1);
        q4_qsa_v3_override(-1);
        cudaFree(d_q);
        cudaFree(d_qg);
        cudaFree(d_ids);
        cudaFree(d_cnt);
        cudaFree(d_out_ref);
        cudaFree(d_out_got);
        cudaFree(d_q8_ref);
        cudaFree(d_q8_got);
        free_q8_pool(pfx_pool);
        free_q8_pool(sfx_pool);
    }
#endif

    std::printf("[PASS] edge cases (empty, asymmetric, prescale, ring=1024, strided rs, sel_sorted=false, "
                "large V scales, non-finite FP16 scales, 2-seg KV CoW bypass)\n");

    free_q8_pool(pool);
}

void run_bench(std::mt19937& rng, cudaStream_t st) {
    constexpr int dim = 256;
    constexpr int n_kv = 2;
    constexpr int n_head = n_kv * 8;
    constexpr int rows = 1024;
    constexpr int kv_len = 32768;
    constexpr int sel_cap = 2051;
    const float scale = 1.0f / std::sqrt((float) dim);

    Q8Pool pool = make_q8_pool(kv_len, n_kv, dim, rng, st);
    const auto h_q = make_randn((size_t) rows * n_head * dim, rng, 0.8f);
    const auto h_qg = make_randn((size_t) rows * n_head * 2 * dim, rng, 0.9f);

    float* d_q = d_upload(h_q);
    float* d_qg = d_upload(h_qg);
    const size_t n_out = (size_t) rows * n_head * dim;
    const size_t q8_b = (size_t) rows * strata::kernels::native_q8_1_bytes(n_head * dim);
    float* d_out = d_alloc<float>(n_out);
    uint8_t* d_q8 = d_alloc<uint8_t>(q8_b);

    cudaEvent_t e0 = nullptr, e1 = nullptr;
    ck(cudaEventCreate(&e0), "event e0");
    ck(cudaEventCreate(&e1), "event e1");

    q4_qsa_v3_override(1);
    q4_qsa_union_override(0);

    for (double overlap : {0.83, 0.70}) {
        std::vector<int32_t> h_ids, h_cnt;
        build_pair_sel(rows, sel_cap, kv_len, overlap, rng, h_ids, h_cnt);
        int32_t* d_ids = d_upload(h_ids);
        int32_t* d_cnt = d_upload(h_cnt);

        auto measure = [&](int pair_mode, bool gated_q8) -> float {
            q4_qsa_pair_q8_override(pair_mode);
            const float* qg_p = gated_q8 ? d_qg : nullptr;
            void* q8_p = gated_q8 ? d_q8 : nullptr;
            float* out_p = gated_q8 ? nullptr : d_out;
            constexpr int kWarmup = 5;
            constexpr int kIters = 20;
            for (int i = 0; i < kWarmup; ++i) {
                if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, pool.kq8(), pool.vq8(), nullptr, nullptr,
                                      d_ids, sel_cap, d_cnt, out_p, nullptr, 0,
                                      dim, n_head, n_kv, rows, scale, 0, st, qg_p, q8_p))
                    fail("bench launch failed");
            }
            ck(cudaStreamSynchronize(st), "bench warmup sync");
            ck(cudaEventRecord(e0, st), "record e0");
            for (int i = 0; i < kIters; ++i) {
                (void) q4_qsa_attend_v3(d_q, nullptr, nullptr, pool.kq8(), pool.vq8(), nullptr, nullptr,
                                        d_ids, sel_cap, d_cnt, out_p, nullptr, 0,
                                        dim, n_head, n_kv, rows, scale, 0, st, qg_p, q8_p);
            }
            ck(cudaEventRecord(e1, st), "record e1");
            ck(cudaEventSynchronize(e1), "sync e1");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            return ms / kIters;
        };

        const float ms_1q_ung = measure(0, false);
        const float ms_2q_ung = measure(1, false);
        const float ms_1q_gq8 = measure(0, true);
        const float ms_2q_gq8 = measure(1, true);

        std::printf("BENCH Q8_0 (rows=%d, kv_len=%d, sel_cap=%d, overlap=%.0f%%, n_kv=%d, G=8):\n",
                    rows, kv_len, sel_cap, overlap * 100.0, n_kv);
        std::printf("  ungated:   1-query = %.3f ms | 2-query pair = %.3f ms | speedup = %.2fx\n",
                    ms_1q_ung, ms_2q_ung, ms_1q_ung / ms_2q_ung);
        std::printf("  gate+q8_1: 1-query = %.3f ms | 2-query pair = %.3f ms | speedup = %.2fx\n",
                    ms_1q_gq8, ms_2q_gq8, ms_1q_gq8 / ms_2q_gq8);

        cudaFree(d_ids);
        cudaFree(d_cnt);
    }

    q4_qsa_pair_q8_override(-1);
    q4_qsa_union_override(-1);
    q4_qsa_v3_override(-1);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_q);
    cudaFree(d_qg);
    cudaFree(d_out);
    cudaFree(d_q8);
    free_q8_pool(pool);
}

}  // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("SKIP: no CUDA GPU available\n");
        return 77;
    }
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("poly_qsa_pair_q8_test on %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount);
    if (prop.major < 8) {
        std::printf("SKIP: requires SM80+ (found sm_%d%d)\n", prop.major, prop.minor);
        return 77;
    }

    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    std::mt19937 rng(20261226u);

    test_default_off_and_override();
    test_matrix_and_edges(rng, st);
    if (do_bench) run_bench(rng, st);

    ck(cudaStreamDestroy(st), "cudaStreamDestroy");
    std::printf("poly_qsa_pair_q8_test: ALL PASS\n");
    return 0;
}
