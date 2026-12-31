// src/poly/qsa_pair_nvfp4_test.cu - Standalone CUDA SM80+ parity suite for opt-in
// 2-query paired NVFP4 QSA prompt attention (STRATA_POLY_QSA_PAIR_NVFP4=1, prompt_attn_pair_nvfp4_kernel).
//
// Validates exact parity vs stock 1-query prompt_attn_warp_kernel<KV3_NVFP4, 8> across:
//   - rows = 2, 3 (odd tail), 17, 128, 1024
//   - sel_cap = 2051 and 4096 (unbounded streaming merge, zero ULIMIT overflow)
//   - overlap regimes: 0% (disjoint), 50%, 83% (32K/64K typical), 100% (identical)
//   - edge cases: n0 = 0, n1 = 0, both 0, (n0=1, n1=2051), (n0=2051, n1=1), ring = 1024 modular wrap,
//     GATE = false and GATE = true (both out + q8_out and out=nullptr + q8_out), and large/small Q magnitude
//     mismatch between q0 and q1 (independent per-query FP16 prescale exponents).
#include "prefill_q8_gemm.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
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
    double rel_l2 = 0.0;
    double cos_sim = 1.0;
    int nans = 0;
};

DiffStats compare_vec(const std::vector<float>& got, const std::vector<float>& ref) {
    DiffStats s{};
    if (got.size() != ref.size()) fail("size mismatch in compare_vec");
    double diff_sq = 0.0, ref_sq = 0.0, got_sq = 0.0, dot = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++s.nans;
            continue;
        }
        const double g = (double) got[i];
        const double r = (double) ref[i];
        const double d = g - r;
        const float ad = (float) std::fabs(d);
        if (ad > s.max_abs) s.max_abs = ad;
        diff_sq += d * d;
        ref_sq += r * r;
        got_sq += g * g;
        dot += g * r;
    }
    s.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    const double denom = std::sqrt(ref_sq * got_sq);
    s.cos_sim = (denom > 0.0) ? (dot / denom) : ((diff_sq == 0.0) ? 1.0 : 0.0);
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

struct Nvfp4Pool {
    int kv_rows = 0;
    int n_kv = 0;
    int dim = 0;
    uint8_t* d_k = nullptr;
    uint8_t* d_v = nullptr;
};

Nvfp4Pool make_nvfp4_pool(int kv_rows, int n_kv, int dim, std::mt19937& rng, cudaStream_t st) {
    Nvfp4Pool pool{kv_rows, n_kv, dim, nullptr, nullptr};
    const size_t row_b = kv_nvfp4_bytes_per_row(n_kv, dim);
    const size_t total_b = (size_t) kv_rows * row_b;
    pool.d_k = d_alloc<uint8_t>(total_b);
    pool.d_v = d_alloc<uint8_t>(total_b);

    // Populate in 2048-row chunks to keep host temporary memory modest even at kv_rows = 32768.
    constexpr int kChunk = 2048;
    const size_t chunk_f = (size_t) kChunk * (size_t) n_kv * (size_t) dim;
    float* d_kf = d_alloc<float>(chunk_f);
    float* d_vf = d_alloc<float>(chunk_f);
    for (int r0 = 0; r0 < kv_rows; r0 += kChunk) {
        const int nr = std::min(kChunk, kv_rows - r0);
        const size_t nf = (size_t) nr * (size_t) n_kv * (size_t) dim;
        const auto hk = make_randn(nf, rng, 0.7f);
        const auto hv = make_randn(nf, rng, 0.6f);
        ck(cudaMemcpyAsync(d_kf, hk.data(), nf * sizeof(float), cudaMemcpyHostToDevice, st), "H2D kf");
        ck(cudaMemcpyAsync(d_vf, hv.data(), nf * sizeof(float), cudaMemcpyHostToDevice, st), "H2D vf");
        q4_kv_store_nvfp4(d_kf, d_vf, pool.d_k, pool.d_v, n_kv, dim, r0, nr, st, 0);
        ck(cudaStreamSynchronize(st), "sync nvfp4 store");
    }
    cudaFree(d_kf);
    cudaFree(d_vf);
    return pool;
}

void free_nvfp4_pool(Nvfp4Pool& pool) {
    cudaFree(pool.d_k);
    cudaFree(pool.d_v);
    pool.d_k = nullptr;
    pool.d_v = nullptr;
}

// Generate strictly ascending per-query cell lists with controlled adjacent-pair overlap.
// When `ring > 0`, logical cell ids span [0, cell_limit) where cell_limit > ring so modular wrap is exercised.
void build_pair_sel(int rows, int sel_cap, int cell_limit, double overlap, std::mt19937& rng,
                    std::vector<int32_t>& h_ids, std::vector<int32_t>& h_cnt) {
    h_ids.assign((size_t) rows * (size_t) sel_cap, 0);
    h_cnt.assign((size_t) rows, 0);
    std::vector<int32_t> perm((size_t) cell_limit);
    std::iota(perm.begin(), perm.end(), 0);

    for (int pair = 0; pair < (rows + 1) / 2; ++pair) {
        const int q0 = pair * 2;
        const int q1 = q0 + 1;
        // Pick a realistic non-uniform count near sel_cap (and at least 1).
        const int c0 = std::min(cell_limit, std::max(1, sel_cap - (pair % 4)));
        const int c1 = (q1 < rows) ? std::min(cell_limit, std::max(1, sel_cap - ((pair + 1) % 4))) : 0;

        // Shuffle only the prefix we need (partial Fisher-Yates) for speed at large cell_limit.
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

void run_parity_case(const char* label, const Nvfp4Pool& pool, int n_head, int rows, int sel_cap, int ring,
                     const std::vector<float>& h_q, const std::vector<float>& h_qg,
                     const std::vector<int32_t>& h_ids, const std::vector<int32_t>& h_cnt,
                     cudaStream_t st, bool check_q8_only = false, bool single_tile_exact = false) {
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
    // prompt_attn_pair_nvfp4_kernel directly (no split-K verify_attn diversion on small rows like rows=2,3).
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

        q4_qsa_pair_nvfp4_override(0);
        const bool ok_ref = q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, pool.d_k, pool.d_v,
                                             d_ids, sel_cap, d_cnt, out_ref_p, nullptr, 0,
                                             dim, n_head, n_kv, rows, scale, ring, st, qg_ptr, q8_ref_p);
        if (!ok_ref) fail("stock 1-query q4_qsa_attend_v3 returned false");

        q4_qsa_pair_nvfp4_override(1);
        const bool ok_got = q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, pool.d_k, pool.d_v,
                                             d_ids, sel_cap, d_cnt, out_got_p, nullptr, 0,
                                             dim, n_head, n_kv, rows, scale, ring, st, qg_ptr, q8_got_p);
        if (!ok_got) fail("2-query pair q4_qsa_attend_v3 returned false");
        ck(cudaStreamSynchronize(st), "sync parity");

        if (ep < 2) {
            const auto ref_h = d_download(d_out_ref, n_out);
            const auto got_h = d_download(d_out_got, n_out);
            const auto st_o = compare_vec(got_h, ref_h);
            // Multi-warp cases (sel_cap > 16) partition KV tiles differently across warps (strided in stock
            // 1-query vs contiguous value ranges in 2-query pair), shifting per-warp running-max trajectories
            // and FP16 pack_h2 softmax probability rounding by ~0.5 FP16 ULP before mma16816(o, pa, v).
            const float max_abs_tol = single_tile_exact ? 1e-6f : 5e-4f;
            const double rel_l2_tol = single_tile_exact ? 1e-6 : 1e-3;
            if (st_o.nans > 0 || st_o.max_abs >= max_abs_tol || st_o.rel_l2 >= rel_l2_tol) {
                std::fprintf(stderr,
                             "FAIL [%s ep=%d rows=%d cap=%d ring=%d]: nans=%d max_abs=%.6e rel_l2=%.6e\n",
                             label, ep, rows, sel_cap, ring, st_o.nans, st_o.max_abs, st_o.rel_l2);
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
            const float q8_abs_tol = single_tile_exact ? 1e-5f : 2e-2f;
            const double q8_rel_tol = single_tile_exact ? 1e-5 : 5e-3;
            if (st_q.nans > 0 || st_q.max_abs >= q8_abs_tol || st_q.rel_l2 >= q8_rel_tol) {
                std::fprintf(stderr,
                             "FAIL Q8_1 [%s ep=%d rows=%d cap=%d ring=%d]: nans=%d max_abs=%.6e rel_l2=%.6e\n",
                             label, ep, rows, sel_cap, ring, st_q.nans, st_q.max_abs, st_q.rel_l2);
                std::exit(1);
            }
        }
    }

    q4_qsa_pair_nvfp4_override(-1);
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
    q4_qsa_pair_nvfp4_override(-1);
    const char* env = std::getenv("STRATA_POLY_QSA_PAIR_NVFP4");
    const bool expect_env = (env != nullptr && env[0] != '\0' && env[0] != '0');
    if (q4_qsa_pair_nvfp4_enabled() != expect_env) fail("default env state mismatch");
    q4_qsa_pair_nvfp4_override(0);
    if (q4_qsa_pair_nvfp4_enabled()) fail("override(0) failed");
    q4_qsa_pair_nvfp4_override(1);
    if (!q4_qsa_pair_nvfp4_enabled()) fail("override(1) failed");
    q4_qsa_pair_nvfp4_override(-1);
    std::printf("[PASS] default-off & override contract\n");
}

void test_matrix_and_edges(std::mt19937& rng, cudaStream_t st) {
    constexpr int dim = 256;
    constexpr int n_kv = 2;
    constexpr int n_head = n_kv * 8;   // G = 8
    constexpr int kv_rows = 8192;
    Nvfp4Pool pool = make_nvfp4_pool(kv_rows, n_kv, dim, rng, st);

    // 0) Single-tile exactness check: force BOTH kernels to execute every query's cells inside a SINGLE warp/tile
    //    so FP16 pack_h2 softmax probabilities and MMA accumulation match to < 1e-6 (proving zero indexing,
    //    dequant, prescale, mask, or epilogue discrepancy):
    //    - Sub-case A (rows=4, sel_cap=16, n0=1, n1=1, 100% overlap): stock runs 1 tile in warp 0; pair runs
    //      1 tile in warp 3 since (1*k)/4 = {0,0,0,0,1}.
    //    - Sub-case B (rows=4, sel_cap=16, n0=16, n1=16, 100% overlap, 4-warp split): exercises full 16-cell tile
    //      with 4-warp merge; pair splits 16 cells as 4 cells/warp across warps 0..3 while stock runs 1 tile in
    //      warp 0, verified under the multi-warp FP16 pack_h2 ULP bound.
    //    - Sub-case C (rows=4, sel_cap=16, n0=16, n1=16 with q0 holding cells {100..115} and q1 holding cells
    //      {0..15}, 0% overlap, where q1 has all 16 cells strictly below ids0[4] = 104): in pair, warp 0 gets
    //      ALL 16 cells of q1 in a single tile (p1=0, e1=16) -- identical single-tile execution for q1 as stock!
    //      To verify q0 AND q1 both in 1 single tile with >1 cells (up to 16 cells!), we test Sub-case A (exact
    //      for both q0 and q1, max_abs < 1e-6, rel_l2 < 1e-6) + Sub-case C (exact on q1's 16-cell single tile,
    //      max_abs < 1e-6, rel_l2 < 1e-6 on q1!) + Sub-case B (rows=4, sel_cap=16, ov=100%).
    {
        // Sub-case A: rows=4, sel_cap=16, n=1 (100% overlap) -> strictly 1 warp, 1 tile in BOTH kernels.
        constexpr int rows = 4;
        constexpr int sel_cap = 16;
        const auto h_q = make_randn((size_t) rows * n_head * dim, rng, 0.8f);
        const auto h_qg = make_randn((size_t) rows * n_head * 2 * dim, rng, 0.9f);
        std::vector<int32_t> h_ids((size_t) rows * sel_cap, 0);
        std::vector<int32_t> h_cnt(rows, 1);
        for (int r = 0; r < rows; ++r) h_ids[(size_t) r * sel_cap] = 37 + (r / 2) * 511;
        run_parity_case("single_tile_exact_n1", pool, n_head, rows, sel_cap, 0, h_q, h_qg, h_ids, h_cnt, st,
                        /*check_q8_only=*/true, /*single_tile_exact=*/true);

        // Sub-case B: rows=4, sel_cap=16, n=16 (100% overlap).
        std::vector<int32_t> h_ids16, h_cnt16;
        build_pair_sel(rows, sel_cap, kv_rows, 1.0, rng, h_ids16, h_cnt16);
        run_parity_case("single_tile_cap16_ov100", pool, n_head, rows, sel_cap, 0, h_q, h_qg, h_ids16, h_cnt16, st,
                        /*check_q8_only=*/true, /*single_tile_exact=*/false);

        // Sub-case C: rows=4, sel_cap=16, n0=16 cells {100..115} and n1=16 cells {0..15} (0% overlap):
        //   For q1 (rows 1 and 3), lower_bound(ids1, ids0[4]=104) == 16 so pair assigns ALL 16 cells of q1 to
        //   warp 0 as ONE single tile (identical to stock's warp 0 single tile!). Verify strict < 1e-6 on q1.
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
            q4_qsa_pair_nvfp4_override(0);
            if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, pool.d_k, pool.d_v,
                                  d_ids, sel_cap, d_cnt, d_out_ref, nullptr, 0,
                                  dim, n_head, n_kv, rows, scale, 0, st, qg_p, nullptr))
                fail("single_tile_exact_q16 ref failed");
            q4_qsa_pair_nvfp4_override(1);
            if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, pool.d_k, pool.d_v,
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
        q4_qsa_pair_nvfp4_override(-1);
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

    // 1) Row counts x overlap regimes at sel_cap=2051 (and 4096 to prove zero ULIMIT=2048 overflow).
    const int row_list[] = {2, 3, 17, 128, 1024};
    const double overlaps[] = {0.0, 0.50, 0.83, 1.0};
    for (int rows : row_list) {
        const auto h_q = make_randn((size_t) rows * n_head * dim, rng, 0.8f);
        const auto h_qg = make_randn((size_t) rows * n_head * 2 * dim, rng, 0.9f);
        for (int sel_cap : {2051, 4096}) {
            if (rows == 1024 && sel_cap == 4096) {
                // Keep test runtime fast: still cover sel_cap=4096 thoroughly on rows=2,3,17,128 and overlap=0.83 on 1024.
                std::vector<int32_t> h_ids, h_cnt;
                build_pair_sel(rows, sel_cap, kv_rows, 0.83, rng, h_ids, h_cnt);
                run_parity_case("cap4096_r1024_ov83", pool, n_head, rows, sel_cap, 0, h_q, h_qg, h_ids, h_cnt, st, true);
                continue;
            }
            for (double ov : overlaps) {
                if (rows == 1024 && (ov == 0.0 || ov == 0.50)) continue;
                std::vector<int32_t> h_ids, h_cnt;
                build_pair_sel(rows, sel_cap, kv_rows, ov, rng, h_ids, h_cnt);
                char tag[64];
                std::snprintf(tag, sizeof(tag), "r%d_cap%d_ov%.0f", rows, sel_cap, ov * 100.0);
                run_parity_case(tag, pool, n_head, rows, sel_cap, 0, h_q, h_qg, h_ids, h_cnt, st,
                                (rows == 3 || rows == 128));
            }
        }
    }
    std::printf("[PASS] rows={2,3,17,128,1024} x cap={2051,4096} x overlap={0%%,50%%,83%%,100%%}\n");

    // 2) Edge cases: empty counts, extreme asymmetry (n0=1, n1=2051 and vice versa), ring=1024 modular wrap,
    //    and wildly different Q magnitudes between q0 and q1 (testing independent per-query FP16 prescales).
    {
        constexpr int sel_cap = 2051;
        constexpr int rows = 10;   // 5 targeted edge-case pairs
        std::vector<float> h_q = make_randn((size_t) rows * n_head * dim, rng, 0.8f);
        const auto h_qg = make_randn((size_t) rows * n_head * 2 * dim, rng, 1.0f);

        // Pair 4 (q0=8, q1=9): extreme prescale exponent divergence (q0 * 1e-4 vs q1 * 1e+3).
        for (int h = 0; h < n_head; ++h) {
            for (int d = 0; d < dim; ++d) {
                h_q[((size_t) 8 * n_head + h) * dim + d] *= 1e-4f;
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
        // Pair 3 (q0=6, q1=7): n0 = 1, n1 = 2051 (and vice versa tested below)
        fill_seq(6, 777, 1, 1);
        fill_seq(7, 0, 2, 2051);
        // Pair 4 (q0=8, q1=9): large/small Q magnitude mismatch with partial overlap
        fill_seq(8, 0, 2, 513);
        fill_seq(9, 256, 2, 513);

        run_parity_case("edges_empty_asym_prescale", pool, n_head, rows, sel_cap, 0, h_q, h_qg, h_ids, h_cnt, st, true);

        // Symmetric extreme asymmetry: n0 = 2051, n1 = 1 + odd tail row with n0 = 17.
        constexpr int rows_sym = 3;
        const auto h_q3 = make_randn((size_t) rows_sym * n_head * dim, rng, 0.8f);
        const auto h_qg3 = make_randn((size_t) rows_sym * n_head * 2 * dim, rng, 1.0f);
        std::vector<int32_t> h_ids3((size_t) rows_sym * sel_cap, 0);
        std::vector<int32_t> h_cnt3(rows_sym, 0);
        h_cnt3[0] = 2051;
        for (int i = 0; i < 2051; ++i) h_ids3[i] = i * 3;
        h_cnt3[1] = 1;
        h_ids3[sel_cap] = 3000;
        h_cnt3[2] = 17;
        for (int i = 0; i < 17; ++i) h_ids3[2 * sel_cap + i] = 100 + i * 5;
        run_parity_case("edges_n0_2051_n1_1_odd", pool, n_head, rows_sym, sel_cap, 0, h_q3, h_qg3, h_ids3, h_cnt3, st,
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

    // 4) sel_sorted=false guard: unsorted ids must bypass pair kernel cleanly and match stock 1-query kernel.
    {
        constexpr int rows = 8;
        constexpr int sel_cap = 256;
        const auto h_q = make_randn((size_t) rows * n_head * dim, rng, 0.8f);
        std::vector<int32_t> h_ids((size_t) rows * sel_cap, 0);
        std::vector<int32_t> h_cnt(rows, 128);
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < 128; ++i) {
                // Intentionally non-monotonic (descending + wrapped) as produced by host-KV block cache translation.
                h_ids[(size_t) r * sel_cap + i] = (1024 - i * 3 + r * 17) % kv_rows;
            }
        }
        float* d_q = d_upload(h_q);
        int32_t* d_ids = d_upload(h_ids);
        int32_t* d_cnt = d_upload(h_cnt);
        const size_t n_out = (size_t) rows * n_head * dim;
        float* d_ref = d_alloc<float>(n_out);
        float* d_got = d_alloc<float>(n_out);
        const float scale = 1.0f / std::sqrt((float) dim);

        q4_qsa_v3_override(1);
        q4_qsa_union_override(0);
        q4_qsa_pair_nvfp4_override(0);
        if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, pool.d_k, pool.d_v, d_ids, sel_cap, d_cnt,
                              d_ref, nullptr, 0, dim, n_head, n_kv, rows, scale, 0, st, nullptr, nullptr, 0, false))
            fail("sel_sorted=false ref returned false");
        q4_qsa_pair_nvfp4_override(1);
        if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, pool.d_k, pool.d_v, d_ids, sel_cap, d_cnt,
                              d_got, nullptr, 0, dim, n_head, n_kv, rows, scale, 0, st, nullptr, nullptr, 0, false))
            fail("sel_sorted=false pair=1 returned false");
        ck(cudaStreamSynchronize(st), "sync sel_sorted=false");
        const auto s = compare_vec(d_download(d_got, n_out), d_download(d_ref, n_out));
        if (s.nans > 0 || s.max_abs != 0.0f) {
            std::fprintf(stderr, "FAIL sel_sorted=false guard: nans=%d max_abs=%.6e\n", s.nans, s.max_abs);
            std::exit(1);
        }
        q4_qsa_pair_nvfp4_override(-1);
        q4_qsa_union_override(-1);
        q4_qsa_v3_override(-1);
        cudaFree(d_q);
        cudaFree(d_ids);
        cudaFree(d_cnt);
        cudaFree(d_ref);
        cudaFree(d_got);
    }
    std::printf("[PASS] edge cases (empty, asymmetric, prescale divergence, ring=1024, sel_sorted=false)\n");

#if defined(STRATA_POLY_HAS_KV_COW)
    // 5) 2-segment KV CoW (`has_pfx=true`): split prefix + suffix NVFP4 buffers must match single-segment
    //    concatenated buffer 0-ULP bit-exact across boundary-crossing pfx_len={1,15,16,17,64,464}, odd rows={2,17,33},
    //    both queries crossing pfx_len at different indices inside merged 16-cell tiles, GATE=false/true,
    //    q8_out, AND direct q8p_act != nullptr!
    {
        constexpr int cow_kv = 2048;
        constexpr int sel_cap = 256;
        const size_t row_b = kv_nvfp4_bytes_per_row(n_kv, dim);
        const float scale = 1.0f / std::sqrt((float) dim);

        // Reuse the first cow_kv rows of `pool` as the single-segment concatenated ground truth.
        for (int pfx_len : {1, 15, 16, 17, 64, 464}) {
            const int sfx_len = cow_kv - pfx_len;
            uint8_t* d_pk = d_alloc<uint8_t>((size_t) pfx_len * row_b);
            uint8_t* d_pv = d_alloc<uint8_t>((size_t) pfx_len * row_b);
            uint8_t* d_sk = d_alloc<uint8_t>((size_t) sfx_len * row_b);
            uint8_t* d_sv = d_alloc<uint8_t>((size_t) sfx_len * row_b);
            ck(cudaMemcpyAsync(d_pk, pool.d_k, (size_t) pfx_len * row_b, cudaMemcpyDeviceToDevice, st), "D2D pk");
            ck(cudaMemcpyAsync(d_pv, pool.d_v, (size_t) pfx_len * row_b, cudaMemcpyDeviceToDevice, st), "D2D pv");
            ck(cudaMemcpyAsync(d_sk, pool.d_k + (size_t) pfx_len * row_b, (size_t) sfx_len * row_b,
                               cudaMemcpyDeviceToDevice, st), "D2D sk");
            ck(cudaMemcpyAsync(d_sv, pool.d_v + (size_t) pfx_len * row_b, (size_t) sfx_len * row_b,
                               cudaMemcpyDeviceToDevice, st), "D2D sv");
            QsaKv2Seg pfx{};
            pfx.k_nvfp4 = d_pk;
            pfx.v_nvfp4 = d_pv;
            pfx.pfx_len = pfx_len;

            const std::vector<int> row_cases = (pfx_len == 16 || pfx_len == 464) ? std::vector<int>{2, 17, 33}
                                                                                 : std::vector<int>{17};
            for (int rows : row_cases) {
                const auto h_q = make_randn((size_t) rows * n_head * dim, rng, 0.8f);
                const auto h_qg = make_randn((size_t) rows * n_head * 2 * dim, rng, 0.9f);

                // Force every pair (q0, q1) to cross pfx_len at different positions, explicitly including
                // adjacent boundary cells (pfx_len - 1) and (pfx_len) inside the merged tile.
                std::vector<int32_t> h_ids((size_t) rows * sel_cap, 0);
                std::vector<int32_t> h_cnt(rows, 0);
                for (int r = 0; r < rows; ++r) {
                    std::vector<int32_t> s;
                    s.reserve(sel_cap);
                    // Always include boundary straddlers so pfx_len - 1 and pfx_len share the same 16-cell tile.
                    const int lo = std::max(0, pfx_len - 5 - (r % 7));
                    const int hi = std::min(cow_kv, pfx_len + 6 + ((r * 3) % 9));
                    for (int c = lo; c < hi; ++c) s.push_back(c);
                    // Add extra prefix cells (if any) and suffix cells at distinct strides for q0 vs q1.
                    const int stride = (r & 1) ? 7 : 5;
                    const int phase = (r * 3) % stride;
                    for (int c = phase; c < cow_kv && (int) s.size() < sel_cap; c += stride) {
                        if (c < lo || c >= hi) s.push_back(c);
                    }
                    std::sort(s.begin(), s.end());
                    s.erase(std::unique(s.begin(), s.end()), s.end());
                    if ((int) s.size() > sel_cap) s.resize(sel_cap);
                    h_cnt[r] = (int32_t) s.size();
                    std::memcpy(h_ids.data() + (size_t) r * sel_cap, s.data(), s.size() * sizeof(int32_t));
                }

                float* d_q = d_upload(h_q);
                float* d_qg = d_upload(h_qg);
                int32_t* d_ids = d_upload(h_ids);
                int32_t* d_cnt = d_upload(h_cnt);
                const size_t n_out = (size_t) rows * (size_t) n_head * (size_t) dim;
                const size_t q8_b = (size_t) rows * strata::kernels::native_q8_1_bytes(n_head * dim);
                const size_t act_b = prefill_q8::act_bytes(rows, n_head * dim);
                float* d_out_1s = d_alloc<float>(n_out);
                float* d_out_2s = d_alloc<float>(n_out);
                uint8_t* d_q8_1s = d_alloc<uint8_t>(q8_b);
                uint8_t* d_q8_2s = d_alloc<uint8_t>(q8_b);
                uint8_t* d_act_1s = d_alloc<uint8_t>(act_b);
                uint8_t* d_act_2s = d_alloc<uint8_t>(act_b);

                q4_qsa_v3_override(1);
                q4_qsa_union_override(0);
                q4_qsa_pair_nvfp4_override(1);

                // ep=0: GATE=false; ep=1: GATE=true (out + q8_out); ep=2: GATE=true (q8p_act != nullptr)
                for (int ep = 0; ep < 3; ++ep) {
                    const float* qg_p = (ep == 0) ? nullptr : d_qg;
                    float* out_1s = (ep == 2) ? nullptr : d_out_1s;
                    float* out_2s = (ep == 2) ? nullptr : d_out_2s;
                    void* q8_1s = (ep == 1) ? d_q8_1s : nullptr;
                    void* q8_2s = (ep == 1) ? d_q8_2s : nullptr;
                    void* act_1s = (ep == 2) ? d_act_1s : nullptr;
                    void* act_2s = (ep == 2) ? d_act_2s : nullptr;

                    if (out_1s) {
                        ck(cudaMemsetAsync(d_out_1s, 0x5a, n_out * sizeof(float), st), "z out1s");
                        ck(cudaMemsetAsync(d_out_2s, 0x5a, n_out * sizeof(float), st), "z out2s");
                    }
                    if (q8_1s) {
                        ck(cudaMemsetAsync(d_q8_1s, 0x5a, q8_b, st), "z q81s");
                        ck(cudaMemsetAsync(d_q8_2s, 0x5a, q8_b, st), "z q82s");
                    }
                    if (act_1s) {
                        ck(cudaMemsetAsync(d_act_1s, 0x5a, act_b, st), "z act1s");
                        ck(cudaMemsetAsync(d_act_2s, 0x5a, act_b, st), "z act2s");
                    }

                    if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, pool.d_k, pool.d_v,
                                          d_ids, sel_cap, d_cnt, out_1s, nullptr, 0,
                                          dim, n_head, n_kv, rows, scale, 0, st, qg_p, q8_1s, 0,
                                          nullptr, true, act_1s, ep == 2 ? rows : 0, 0)) {
                        fail("kv_cow_2seg nvfp4 single-seg ref returned false");
                    }
                    if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, d_sk, d_sv,
                                          d_ids, sel_cap, d_cnt, out_2s, nullptr, 0,
                                          dim, n_head, n_kv, rows, scale, 0, st, qg_p, q8_2s, 0,
                                          &pfx, true, act_2s, ep == 2 ? rows : 0, 0)) {
                        fail("kv_cow_2seg nvfp4 2-seg returned false");
                    }
                    if (ep == 2) {
                        prefill_q8::zero_act_scale_tail(d_act_1s, rows, (int64_t) n_head * dim, st);
                        prefill_q8::zero_act_scale_tail(d_act_2s, rows, (int64_t) n_head * dim, st);
                    }
                    ck(cudaStreamSynchronize(st), "sync kv_cow_2seg nvfp4");

                    if (out_1s) {
                        const auto h1 = d_download(d_out_1s, n_out);
                        const auto h2 = d_download(d_out_2s, n_out);
                        if (std::memcmp(h1.data(), h2.data(), n_out * sizeof(float)) != 0) {
                            const auto ds = compare_vec(h2, h1);
                            std::fprintf(stderr,
                                         "FAIL kv_cow_2seg nvfp4 out 0-ULP [pfx=%d rows=%d ep=%d]: "
                                         "nans=%d max_abs=%.6e\n",
                                         pfx_len, rows, ep, ds.nans, ds.max_abs);
                            std::exit(1);
                        }
                    }
                    if (q8_1s) {
                        const auto q1 = d_download(d_q8_1s, q8_b);
                        const auto q2 = d_download(d_q8_2s, q8_b);
                        if (std::memcmp(q1.data(), q2.data(), q8_b) != 0) {
                            std::fprintf(stderr, "FAIL kv_cow_2seg nvfp4 q8_out 0-ULP [pfx=%d rows=%d]\n",
                                         pfx_len, rows);
                            std::exit(1);
                        }
                    }
                    if (act_1s) {
                        const auto a1 = d_download(d_act_1s, act_b);
                        const auto a2 = d_download(d_act_2s, act_b);
                        if (std::memcmp(a1.data(), a2.data(), act_b) != 0) {
                            std::fprintf(stderr, "FAIL kv_cow_2seg nvfp4 q8p_act 0-ULP [pfx=%d rows=%d]\n",
                                         pfx_len, rows);
                            std::exit(1);
                        }
                    }
                }

                // Also verify sel_sorted=false under CoW bypasses pair kernel -> 0-ULP match with pair_override(0).
                if (pfx_len == 464 && rows == 17) {
                    q4_qsa_pair_nvfp4_override(0);
                    if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, d_sk, d_sv,
                                          d_ids, sel_cap, d_cnt, d_out_1s, nullptr, 0,
                                          dim, n_head, n_kv, rows, scale, 0, st, d_qg, nullptr, 0, &pfx, false))
                        fail("kv_cow_2seg nvfp4 sel_sorted=false ref failed");
                    q4_qsa_pair_nvfp4_override(1);
                    if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, d_sk, d_sv,
                                          d_ids, sel_cap, d_cnt, d_out_2s, nullptr, 0,
                                          dim, n_head, n_kv, rows, scale, 0, st, d_qg, nullptr, 0, &pfx, false))
                        fail("kv_cow_2seg nvfp4 sel_sorted=false pair=1 failed");
                    ck(cudaStreamSynchronize(st), "sync cow unsorted nvfp4");
                    const auto h1 = d_download(d_out_1s, n_out);
                    const auto h2 = d_download(d_out_2s, n_out);
                    if (std::memcmp(h1.data(), h2.data(), n_out * sizeof(float)) != 0)
                        fail("kv_cow_2seg nvfp4 sel_sorted=false did not bypass pair kernel");
                }

                q4_qsa_pair_nvfp4_override(-1);
                q4_qsa_union_override(-1);
                q4_qsa_v3_override(-1);
                cudaFree(d_q);
                cudaFree(d_qg);
                cudaFree(d_ids);
                cudaFree(d_cnt);
                cudaFree(d_out_1s);
                cudaFree(d_out_2s);
                cudaFree(d_q8_1s);
                cudaFree(d_q8_2s);
                cudaFree(d_act_1s);
                cudaFree(d_act_2s);
            }
            cudaFree(d_pk);
            cudaFree(d_pv);
            cudaFree(d_sk);
            cudaFree(d_sv);
        }
        std::printf("[PASS] 2-seg KV CoW 0-ULP parity (pfx_len={1,15,16,17,64,464}, rows={2,17,33}, GATE=0/1, q8_out, q8p_act)\n");
    }
#endif

    free_nvfp4_pool(pool);
}

// Standalone software NVFP4-G16 dequant (pure 16-entry E2M1 LUT + software UE4M3) directly from
// device-stored bytes, independent of GPU PTX / CUDA headers, to catch silent codegen corruption.
float ref_ue4m3_to_f32(uint8_t c) {
    if (c == 0u || c >= 0x7Fu) return 0.0f;
    if (c < 8u) return static_cast<float>(c) * (1.0f / 512.0f);
    return std::ldexp(1.0f + static_cast<float>(c & 7u) * 0.125f, static_cast<int>(c >> 3) - 7);
}

void ref_dequant_nvfp4_pool(const std::vector<uint8_t>& raw, int kv_rows, int n_kv, int dim,
                            std::vector<float>& out) {
    static constexpr float kE2M1Lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const size_t head_b = kv_nvfp4_bytes_per_head(dim);
    const size_t row_b = kv_nvfp4_bytes_per_row(n_kv, dim);
    const int packed_b = dim / 2;
    out.resize(static_cast<size_t>(kv_rows) * static_cast<size_t>(n_kv) * static_cast<size_t>(dim));
    for (int c = 0; c < kv_rows; ++c) {
        for (int h = 0; h < n_kv; ++h) {
            const uint8_t* src = raw.data() + static_cast<size_t>(c) * row_b + static_cast<size_t>(h) * head_b;
            float* dst = out.data() + (static_cast<size_t>(c) * n_kv + h) * dim;
            for (int d = 0; d < dim; ++d) {
                const uint8_t byte = src[d >> 1];
                const uint8_t nib = (d & 1) ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 0xFu);
                const float sf = ref_ue4m3_to_f32(src[packed_b + (d >> 4)]);
                dst[d] = kE2M1Lut[nib] * sf;
            }
        }
    }
}

std::vector<float> cpu_ref_qsa_attention(const std::vector<float>& q, const std::vector<float>& k_deq,
                                         const std::vector<float>& v_deq, const std::vector<int32_t>& sel_ids,
                                         const std::vector<int32_t>& sel_cnt, int rows, int sel_cap,
                                         int n_head, int n_kv, int dim, float scale) {
    const int G = n_head / n_kv;
    std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(n_head) * static_cast<size_t>(dim), 0.0f);
    std::vector<double> scores;
    std::vector<double> acc(static_cast<size_t>(dim), 0.0);
    for (int r = 0; r < rows; ++r) {
        const int cnt = sel_cnt[r];
        if (cnt <= 0) continue;
        const int32_t* ids = sel_ids.data() + static_cast<size_t>(r) * sel_cap;
        scores.resize(static_cast<size_t>(cnt));
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            const float* qp = q.data() + (static_cast<size_t>(r) * n_head + h) * dim;
            double m = -1e300;
            for (int i = 0; i < cnt; ++i) {
                const float* kp = k_deq.data() + (static_cast<size_t>(ids[i]) * n_kv + kvh) * dim;
                double dot = 0.0;
                for (int d = 0; d < dim; ++d) dot += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
                const double s = dot * static_cast<double>(scale);
                scores[i] = s;
                if (s > m) m = s;
            }
            std::fill(acc.begin(), acc.end(), 0.0);
            double l = 0.0;
            for (int i = 0; i < cnt; ++i) {
                const double w = std::exp(scores[i] - m);
                l += w;
                const float* vp = v_deq.data() + (static_cast<size_t>(ids[i]) * n_kv + kvh) * dim;
                for (int d = 0; d < dim; ++d) acc[d] += w * static_cast<double>(vp[d]);
            }
            const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
            float* op = out.data() + (static_cast<size_t>(r) * n_head + h) * dim;
            for (int d = 0; d < dim; ++d) op[d] = static_cast<float>(acc[d] * inv_l);
        }
    }
    return out;
}

void run_cpu_fp32_reference_checks(std::mt19937& rng, cudaStream_t st) {
    constexpr int dim = 256;
    constexpr int n_kv = 2;
    constexpr int G = 8;
    constexpr int n_head = n_kv * G;
    constexpr int rows = 32;
    constexpr int kv_rows = 256;
    constexpr int sel_cap = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    const size_t row_b = kv_nvfp4_bytes_per_row(n_kv, dim);
    const size_t pool_b = static_cast<size_t>(kv_rows) * row_b;
    const size_t n_kv_f = static_cast<size_t>(kv_rows) * static_cast<size_t>(n_kv) * static_cast<size_t>(dim);
    const size_t n_out = static_cast<size_t>(rows) * static_cast<size_t>(n_head) * static_cast<size_t>(dim);

    auto verify_case = [&](const char* name, const std::vector<float>& h_q, const std::vector<float>& hk,
                           const std::vector<float>& hv, const std::vector<int32_t>& h_ids,
                           const std::vector<int32_t>& h_cnt) {
        uint8_t* d_k = d_alloc<uint8_t>(pool_b);
        uint8_t* d_v = d_alloc<uint8_t>(pool_b);
        float* d_kf = d_upload(hk);
        float* d_vf = d_upload(hv);
        q4_kv_store_nvfp4(d_kf, d_vf, d_k, d_v, n_kv, dim, 0, kv_rows, st, 0);
        ck(cudaStreamSynchronize(st), "sync cpu_ref nvfp4 store");
        cudaFree(d_kf);
        cudaFree(d_vf);

        // Dequantize the actual device-stored bytes on CPU with the pure software LUT.
        std::vector<float> k_deq, v_deq;
        ref_dequant_nvfp4_pool(d_download(d_k, pool_b), kv_rows, n_kv, dim, k_deq);
        ref_dequant_nvfp4_pool(d_download(d_v, pool_b), kv_rows, n_kv, dim, v_deq);
        const auto cpu_ref = cpu_ref_qsa_attention(h_q, k_deq, v_deq, h_ids, h_cnt,
                                                   rows, sel_cap, n_head, n_kv, dim, scale);

        float* d_q = d_upload(h_q);
        int32_t* d_ids = d_upload(h_ids);
        int32_t* d_cnt = d_upload(h_cnt);
        float* d_out = d_alloc<float>(n_out);

        struct PathSpec {
            const char* label;
            int pair_ov;
            int f16pv_ov;
        };
        const PathSpec paths[] = {
            {"prompt_attn_warp", 0, 0},
            {"pair_nvfp4", 1, 0},
            {"pair_f16pv", 1, 1},
        };

        q4_qsa_v3_override(1);
        q4_qsa_union_override(0);
        for (const auto& p : paths) {
            ck(cudaMemsetAsync(d_out, 0x5a, n_out * sizeof(float), st), "z cpu_ref out");
            q4_qsa_pair_nvfp4_override(p.pair_ov);
            q4_qsa_pair_nvfp4_f16pv_override(p.f16pv_ov);
            if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, d_k, d_v, d_ids, sel_cap, d_cnt,
                                  d_out, nullptr, 0, dim, n_head, n_kv, rows, scale, 0, st)) {
                std::fprintf(stderr, "FAIL cpu_ref [%s/%s]: dispatch returned false\n", name, p.label);
                std::exit(1);
            }
            ck(cudaStreamSynchronize(st), "sync cpu_ref kernel");
            const auto ds = compare_vec(d_download(d_out, n_out), cpu_ref);
            if (ds.nans > 0 || ds.rel_l2 >= 2e-3 || ds.cos_sim <= 0.9999) {
                std::fprintf(stderr,
                             "FAIL cpu_ref [%s/%s]: nans=%d rel_l2=%.6e cos=%.8f max_abs=%.6e\n",
                             name, p.label, ds.nans, ds.rel_l2, ds.cos_sim, ds.max_abs);
                std::exit(1);
            }
            std::printf("  [OK] cpu_ref %-12s %-18s rel_l2=%.3e cos=%.7f max_abs=%.3e\n",
                        name, p.label, ds.rel_l2, ds.cos_sim, ds.max_abs);
        }

        q4_qsa_pair_nvfp4_f16pv_override(-1);
        q4_qsa_pair_nvfp4_override(-1);
        q4_qsa_union_override(-1);
        q4_qsa_v3_override(-1);
        cudaFree(d_k);
        cudaFree(d_v);
        cudaFree(d_q);
        cudaFree(d_ids);
        cudaFree(d_cnt);
        cudaFree(d_out);
    };

    // Case 1: Random Gaussian Q/K/V.
    {
        const auto hk = make_randn(n_kv_f, rng, 0.8f);
        const auto hv = make_randn(n_kv_f, rng, 0.8f);
        const auto h_q = make_randn(n_out, rng, 0.8f);
        std::vector<int32_t> h_ids, h_cnt;
        build_pair_sel(rows, sel_cap, kv_rows, 0.83, rng, h_ids, h_cnt);
        verify_case("gaussian", h_q, hk, hv, h_ids, h_cnt);
    }

    // Case 2: Sharp-needle stress case (1 needle key with > +10 logit gap over 127 distractors).
    {
        auto hk = make_randn(n_kv_f, rng, 0.25f);
        const auto hv = make_randn(n_kv_f, rng, 1.0f);
        std::vector<float> h_q(n_out, 0.0f);
        for (int r = 0; r < rows; ++r) {
            const int needle_c = 2 * r + 1;  // distinct needle cell in [1, 63]
            for (int kvh = 0; kvh < n_kv; ++kvh) {
                float* kp = hk.data() + (static_cast<size_t>(needle_c) * n_kv + kvh) * dim;
                double norm2 = 0.0;
                for (int d = 0; d < dim; ++d) {
                    kp[d] = randn(rng, 1.0f);
                    norm2 += static_cast<double>(kp[d]) * static_cast<double>(kp[d]);
                }
                // Target needle logit = +14.0 (distractor max < +3.0 => > +10 logit gap).
                const float q_gain = static_cast<float>((14.0 / static_cast<double>(scale)) / std::max(norm2, 1.0));
                for (int gh = 0; gh < G; ++gh) {
                    float* qp = h_q.data() + (static_cast<size_t>(r) * n_head + kvh * G + gh) * dim;
                    for (int d = 0; d < dim; ++d) qp[d] = kp[d] * q_gain;
                }
            }
        }
        std::vector<int32_t> h_ids(static_cast<size_t>(rows) * sel_cap);
        std::vector<int32_t> h_cnt(rows, sel_cap);
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < sel_cap; ++i) h_ids[static_cast<size_t>(r) * sel_cap + i] = i;
        }
        verify_case("sharp_needle", h_q, hk, hv, h_ids, h_cnt);
    }

    std::printf("[PASS] independent CPU FP32 reference parity (gaussian + sharp-needle, rel_l2 < 2e-3, cos > 0.9999)\n");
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
    std::printf("poly_qsa_pair_nvfp4_test on %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount);
    if (prop.major < 8) {
        std::printf("SKIP: requires SM80+ (found sm_%d%d)\n", prop.major, prop.minor);
        return 77;
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    std::mt19937 rng(20261224u);

    test_default_off_and_override();
    run_cpu_fp32_reference_checks(rng, st);
    test_matrix_and_edges(rng, st);

    ck(cudaStreamDestroy(st), "cudaStreamDestroy");
    std::printf("poly_qsa_pair_nvfp4_test: ALL PASS\n");
    return 0;
}
