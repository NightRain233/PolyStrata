// src/poly/prefill_q8_wide_tc_test.cu - Unit, parity, edge-case & CUDA Graph capture test for
// opt-in wide COLS=32/64 q8_planes INT8 Tensor Core decode (STRATA_POLY_Q8P_WIDE_TC=1):
//   (1) Default-OFF verification and override toggle
//   (2) mmvq_multi / mmvq parity (1, 2, 3, and 5 matrices; non-multiple-of-32 n_out; K=256/512/2048;
//       ncols = 1, 8, 16, 17, 31, 32, 33, 63, 64, 65) vs default chunked-16 reference
//   (3) mmvq_swiglu_q8_1 parity (n_in=2048/256, n_out=512, clamp=7.0, unit & non-unit scales;
//       ncols = 1, 8, 16, 17, 31, 32, 33, 63, 64) vs default chunked-16 reference
//   (4) CUDA Graph capture & replay safety after warmup_wide_tc(dev)
//   (5) Split-K=4 mmvq_swiglu_q8_1 (LOW_CTA_OCC=1) parity & CUDA Graph
//   (6) Opt-in cuda_cpasync_ca (STRATA_POLY_Q8P_WIDE_TC=ca, cp.async.ca + 2-barrier) 0-ULP bit-exact parity vs
//       default cg across q8p_multi_tc, q8p_swiglu_q8_1_tc, gemm_cpasync (64x64 & 128x128), and CUDA Graph capture
#include "cuda_cpasync_ca.hpp"
#include "cuda_hw_topo.hpp"
#include "cuda_sm120_decode_opt_policy.hpp"
#include "poly_env.hpp"
#include "prefill_q8_gemm.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace q8 = strata::poly::prefill_q8;

namespace {

struct alignas(2) BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block size");

struct alignas(4) BlockQ8_1 {
    uint16_t d;
    uint16_t s;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_1) == 36, "Q8_1 block size");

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

double u01(std::mt19937& rng) { return (rng() + 0.5) / 4294967296.0; }

float randn(std::mt19937& rng, float sd = 0.7f) {
    const double u = u01(rng), v = u01(rng);
    return static_cast<float>(sd * std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
}

std::vector<float> make_randn(size_t n, std::mt19937& rng, float sd = 0.7f) {
    std::vector<float> out(n);
    for (float& x : out) x = randn(rng, sd);
    return out;
}

void make_q8_0(const std::vector<float>& wf, int64_t rows, int64_t cols, std::vector<BlockQ8_0>& out) {
    const int64_t nb = cols / 32;
    out.resize(static_cast<size_t>(rows * nb));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            const float* p = &wf[static_cast<size_t>(r * cols + b * 32)];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
            const float d = amax / 127.0f;
            const __half dh = __float2half(d);
            const float d_eff = __half2float(dh);
            const float id = d_eff > 0.0f ? (1.0f / d_eff) : 0.0f;
            BlockQ8_0 blk{};
            std::memcpy(&blk.d, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::lrintf(p[i] * id));
                q = std::max(-127, std::min(127, q));
                blk.qs[i] = static_cast<int8_t>(q);
            }
            out[static_cast<size_t>(r * nb + b)] = blk;
        }
    }
}

uint8_t* make_device_q8_planes(int n_out, int n_in, std::mt19937& rng, cudaStream_t st) {
    std::vector<BlockQ8_0> wb;
    make_q8_0(make_randn(static_cast<size_t>(n_out) * static_cast<size_t>(n_in), rng, 0.5f), n_out, n_in, wb);
    const size_t bytes = q8::q8_planes_bytes(n_out, n_in);
    uint8_t* d_pln = d_alloc<uint8_t>(bytes);
    uint8_t* d_tmp = d_alloc<uint8_t>(bytes);
    ck(cudaMemcpy(d_pln, wb.data(), bytes, cudaMemcpyHostToDevice), "q8_0 upload");
    if (!q8::repack_q8_0_to_planes_inplace(d_pln, n_out, n_in, d_tmp, bytes, st)) {
        fail("repack_q8_0_to_planes_inplace failed");
    }
    ck(cudaStreamSynchronize(st), "sync repack");
    cudaFree(d_tmp);
    return d_pln;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b, size_t& nans) {
    if (a.size() != b.size()) fail("size mismatch");
    float mx = 0.0f;
    nans = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            ++nans;
            continue;
        }
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

float max_dequant_q8_1_diff(const std::vector<BlockQ8_1>& a, const std::vector<BlockQ8_1>& b,
                            size_t& nans, size_t& byte_diffs, float& max_sum_err) {
    if (a.size() != b.size()) fail("Q8_1 block count mismatch");
    float mx = 0.0f;
    nans = 0;
    byte_diffs = 0;
    max_sum_err = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(BlockQ8_1)) != 0) ++byte_diffs;
        const float da = __half2float(__ushort_as_half(a[i].d));
        const float db = __half2float(__ushort_as_half(b[i].d));
        const float sa = __half2float(__ushort_as_half(a[i].s));
        const float sb = __half2float(__ushort_as_half(b[i].s));
        if (!std::isfinite(da) || !std::isfinite(db) || !std::isfinite(sa) || !std::isfinite(sb)) {
            ++nans;
            continue;
        }
        max_sum_err = std::max(max_sum_err, std::fabs(sa - sb));
        for (int k = 0; k < 32; ++k) {
            const float va = da * static_cast<float>(a[i].qs[k]);
            const float vb = db * static_cast<float>(b[i].qs[k]);
            mx = std::max(mx, std::fabs(va - vb));
        }
    }
    return mx;
}

void test_default_off_and_override() {
    q8::q8p_wide_tc_override(-1);
    const char* env = std::getenv("STRATA_POLY_Q8P_WIDE_TC");
    if (!env || env[0] == '\0' || env[0] == '0') {
        if (q8::q8p_wide_tc_enabled()) fail("q8p_wide_tc_enabled() must be false by default when unset or 0");
    }
    q8::q8p_wide_tc_override(0);
    if (q8::q8p_wide_tc_enabled()) fail("q8p_wide_tc_override(0) did not disable wide TC");
    q8::q8p_wide_tc_override(1);
    if (!q8::q8p_wide_tc_enabled()) fail("q8p_wide_tc_override(1) did not enable wide TC on SM80+");
    q8::q8p_wide_tc_override(-1);

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    {
        namespace cd = strata::poly::cuda_detail;
        q8::q8_tma_bk64_narrow_override(-1);
        cd::reset_active_cuda_tier_defaults();
        const char* narrow_env = strata::poly::env::env_nonempty_str("STRATA_POLY_Q8_TMA_BK64_NARROW");
        if (!narrow_env) {
            if (q8::q8_tma_bk64_narrow_enabled()) {
                fail("q8_tma_bk64_narrow_enabled() must be false on baseline when unset");
            }
            cd::CudaHwTopo gb10{};
            gb10.sm_major = 12;
            gb10.sm_minor = 1;
            gb10.sm_count = 48;
            gb10.total_vram_bytes = uint64_t(128) << 30;
            gb10.host_ram_bytes = uint64_t(128) << 30;
            cd::CudaTierContext ctx{};
            ctx.all_cached = true;
            ctx.free_vram_bytes = uint64_t(64) << 30;
            const cd::CudaTierDefaults gb10_q4 = cd::cuda_tier_defaults(gb10, ctx, /*autotune=*/true);
            cd::set_active_cuda_tier_defaults(gb10_q4);
            if (!q8::q8_tma_bk64_narrow_enabled()) {
                fail("q8_tma_bk64_narrow_enabled() must be true under sm121-gb10-128g-uma Qwen4 tier defaults");
            }
            cd::reset_active_cuda_tier_defaults();
            if (q8::q8_tma_bk64_narrow_enabled()) {
                fail("q8_tma_bk64_narrow_enabled() must return to false after reset_active_cuda_tier_defaults()");
            }
        }
        q8::q8_tma_bk64_narrow_override(0);
        if (q8::q8_tma_bk64_narrow_enabled()) fail("q8_tma_bk64_narrow_override(0) did not disable");
        q8::q8_tma_bk64_narrow_override(1);
        if (!q8::q8_tma_bk64_narrow_enabled()) fail("q8_tma_bk64_narrow_override(1) did not enable");
        q8::q8_tma_bk64_narrow_override(-1);
    }
#endif
    std::printf("[PASS] (1) Default-OFF and override toggle\n");
}

void test_mmvq_multi_wide(std::mt19937& rng, cudaStream_t st) {
    const int k = 2048;
    const int n0 = 12352;  // Qwen4 GDN wqkv_gate shape
    const int n1 = 256;    // beta_alpha / router-sized
    const int n2 = 2048;   // wo / sh_down shape
    const int n3 = 260;    // non-multiple-of-32 tail-row test
    const int n4 = 512;    // 5th matrix (full kMaxDecodeMats = 5)
    const int max_c = 65;

    uint8_t* d_w0 = make_device_q8_planes(n0, k, rng, st);
    uint8_t* d_w1 = make_device_q8_planes(n1, k, rng, st);
    uint8_t* d_w2 = make_device_q8_planes(n2, k, rng, st);
    uint8_t* d_w3 = make_device_q8_planes(n3, k, rng, st);
    uint8_t* d_w4 = make_device_q8_planes(n4, k, rng, st);

    float* d_x = d_upload(make_randn(static_cast<size_t>(max_c) * k, rng, 0.7f));
    void* d_xq = d_alloc<uint8_t>(strata::kernels::native_q8_1_bytes(k, 1) * static_cast<size_t>(max_c) + 4096);
    strata::kernels::native_quantize_q8_1(d_x, d_xq, k * max_c, 1, st);
    ck(cudaStreamSynchronize(st), "quantize x");

    const int ns[5] = {n0, n1, n2, n3, n4};
    const uint8_t* ws[5] = {d_w0, d_w1, d_w2, d_w3, d_w4};
    const float scs[5] = {1.0f, 0.75f, 1.25f, 0.5f, 1.0f};
    float* d_ref[5];
    float* d_got[5];
    for (int i = 0; i < 5; ++i) {
        d_ref[i] = d_alloc<float>(static_cast<size_t>(max_c) * ns[i]);
        d_got[i] = d_alloc<float>(static_cast<size_t>(max_c) * ns[i]);
    }

    const int ncols_list[] = {1, 8, 16, 17, 31, 32, 33, 63, 64, 65};
    float worst_err = 0.0f;

    for (int nc : ncols_list) {
        // Case A: single matrix [12352, 2048]
        {
            q8::q8p_wide_tc_override(0);
            q8::mmvq(d_w0, d_xq, d_ref[0], k, n0, nc, st, 1.0f);
            q8::q8p_wide_tc_override(1);
            q8::mmvq(d_w0, d_xq, d_got[0], k, n0, nc, st, 1.0f);
            ck(cudaStreamSynchronize(st), "sync single");
            size_t nans = 0;
            const float err = max_abs_diff(d_download(d_got[0], static_cast<size_t>(nc) * n0),
                                           d_download(d_ref[0], static_cast<size_t>(nc) * n0), nans);
            worst_err = std::max(worst_err, err);
            if (nans || err >= 1e-4f) {
                std::fprintf(stderr, "FAIL mmvq single [12352,2048] nc=%d: nans=%zu err=%.3e\n", nc, nans, err);
                std::exit(1);
            }
        }

        // Case B: 2 matrices [256, 2048] + [2048, 2048] with non-unit scale
        {
            const q8::DecodeMat m_ref[2] = {{ws[1], d_ref[1], ns[1], scs[1]}, {ws[2], d_ref[2], ns[2], scs[2]}};
            const q8::DecodeMat m_got[2] = {{ws[1], d_got[1], ns[1], scs[1]}, {ws[2], d_got[2], ns[2], scs[2]}};
            q8::q8p_wide_tc_override(0);
            q8::mmvq_multi(m_ref, 2, d_xq, k, nc, st);
            q8::q8p_wide_tc_override(1);
            q8::mmvq_multi(m_got, 2, d_xq, k, nc, st);
            ck(cudaStreamSynchronize(st), "sync 2-mat");
            for (int i = 1; i <= 2; ++i) {
                size_t nans = 0;
                const float err = max_abs_diff(d_download(d_got[i], static_cast<size_t>(nc) * ns[i]),
                                               d_download(d_ref[i], static_cast<size_t>(nc) * ns[i]), nans);
                worst_err = std::max(worst_err, err);
                if (nans || err >= 1e-4f) {
                    std::fprintf(stderr, "FAIL mmvq_multi 2-mat[%d] nc=%d: nans=%zu err=%.3e\n", i, nc, nans, err);
                    std::exit(1);
                }
            }
        }

        // Case C: 3 matrices [12352, 2048] + [256, 2048] + [2048, 2048]
        {
            q8::DecodeMat m_ref[3], m_got[3];
            for (int i = 0; i < 3; ++i) {
                m_ref[i] = {ws[i], d_ref[i], ns[i], scs[i]};
                m_got[i] = {ws[i], d_got[i], ns[i], scs[i]};
            }
            q8::q8p_wide_tc_override(0);
            q8::mmvq_multi(m_ref, 3, d_xq, k, nc, st);
            q8::q8p_wide_tc_override(1);
            q8::mmvq_multi(m_got, 3, d_xq, k, nc, st);
            ck(cudaStreamSynchronize(st), "sync 3-mat");
            for (int i = 0; i < 3; ++i) {
                size_t nans = 0;
                const float err = max_abs_diff(d_download(d_got[i], static_cast<size_t>(nc) * ns[i]),
                                               d_download(d_ref[i], static_cast<size_t>(nc) * ns[i]), nans);
                worst_err = std::max(worst_err, err);
                if (nans || err >= 1e-4f) {
                    std::fprintf(stderr, "FAIL mmvq_multi 3-mat[%d] nc=%d: nans=%zu err=%.3e\n", i, nc, nans, err);
                    std::exit(1);
                }
            }
        }

        // Case D: 5 matrices including non-multiple-of-32 n_out=260
        {
            q8::DecodeMat m_ref[5], m_got[5];
            for (int i = 0; i < 5; ++i) {
                m_ref[i] = {ws[i], d_ref[i], ns[i], scs[i]};
                m_got[i] = {ws[i], d_got[i], ns[i], scs[i]};
            }
            q8::q8p_wide_tc_override(0);
            q8::mmvq_multi(m_ref, 5, d_xq, k, nc, st);
            q8::q8p_wide_tc_override(1);
            q8::mmvq_multi(m_got, 5, d_xq, k, nc, st);
            ck(cudaStreamSynchronize(st), "sync 5-mat");
            for (int i = 0; i < 5; ++i) {
                size_t nans = 0;
                const float err = max_abs_diff(d_download(d_got[i], static_cast<size_t>(nc) * ns[i]),
                                               d_download(d_ref[i], static_cast<size_t>(nc) * ns[i]), nans);
                worst_err = std::max(worst_err, err);
                if (nans || err >= 1e-4f) {
                    std::fprintf(stderr, "FAIL mmvq_multi 5-mat[%d] nc=%d: nans=%zu err=%.3e\n", i, nc, nans, err);
                    std::exit(1);
                }
            }
        }
    }

    // Case E: short-K cp.async pipeline tail safety (K=256 -> steps=2 < NS=3,4; K=512 -> steps=4)
    for (int ks : {256, 512}) {
        const int no = 516;  // non-multiple-of-32
        uint8_t* d_ws = make_device_q8_planes(no, ks, rng, st);
        float* d_xs = d_upload(make_randn(static_cast<size_t>(64) * ks, rng, 0.7f));
        void* d_xqs = d_alloc<uint8_t>(strata::kernels::native_q8_1_bytes(ks, 1) * 64u + 4096);
        strata::kernels::native_quantize_q8_1(d_xs, d_xqs, ks * 64, 1, st);
        float* d_yr = d_alloc<float>(static_cast<size_t>(64) * no);
        float* d_yg = d_alloc<float>(static_cast<size_t>(64) * no);
        for (int nc : {17, 31, 32, 33, 63, 64}) {
            q8::q8p_wide_tc_override(0);
            q8::mmvq(d_ws, d_xqs, d_yr, ks, no, nc, st, 1.0f);
            q8::q8p_wide_tc_override(1);
            q8::mmvq(d_ws, d_xqs, d_yg, ks, no, nc, st, 1.0f);
            ck(cudaStreamSynchronize(st), "sync short-K");
            size_t nans = 0;
            const float err = max_abs_diff(d_download(d_yg, static_cast<size_t>(nc) * no),
                                           d_download(d_yr, static_cast<size_t>(nc) * no), nans);
            worst_err = std::max(worst_err, err);
            if (nans || err >= 1e-4f) {
                std::fprintf(stderr, "FAIL mmvq short-K=%d nc=%d: nans=%zu err=%.3e\n", ks, nc, nans, err);
                std::exit(1);
            }
        }
        cudaFree(d_ws);
        cudaFree(d_xs);
        cudaFree(d_xqs);
        cudaFree(d_yr);
        cudaFree(d_yg);
    }

    for (int i = 0; i < 5; ++i) {
        cudaFree(d_ref[i]);
        cudaFree(d_got[i]);
    }
    cudaFree(d_w0);
    cudaFree(d_w1);
    cudaFree(d_w2);
    cudaFree(d_w3);
    cudaFree(d_w4);
    cudaFree(d_x);
    cudaFree(d_xq);
    q8::q8p_wide_tc_override(-1);
    std::printf("[PASS] (2) mmvq / mmvq_multi wide TC parity (1/2/3/5 mats, K=256/512/2048, max_abs_err=%.2e)\n",
                worst_err);
}

void test_swiglu_wide(std::mt19937& rng, cudaStream_t st) {
    const int n_out = 512;
    const float clamp_limit = 7.0f;
    const int ncols_list[] = {1, 8, 16, 17, 31, 32, 33, 63, 64};

    float worst_err = 0.0f;
    float worst_sum_err = 0.0f;
    size_t total_byte_diffs = 0;

    for (int n_in : {2048, 256}) {
        uint8_t* d_gate = make_device_q8_planes(n_out, n_in, rng, st);
        uint8_t* d_up = make_device_q8_planes(n_out, n_in, rng, st);

        const int max_c = 64;
        float* d_x = d_upload(make_randn(static_cast<size_t>(max_c) * n_in, rng, 0.7f));
        const size_t x_col_bytes = strata::kernels::native_q8_1_bytes(n_in, 1);
        const size_t o_col_bytes = strata::kernels::native_q8_1_bytes(n_out, 1);
        uint8_t* d_xq = d_alloc<uint8_t>(x_col_bytes * static_cast<size_t>(max_c) + 4096);
        strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in * max_c, 1, st);
        ck(cudaStreamSynchronize(st), "quantize swiglu x");

        BlockQ8_1* d_ref = d_alloc<BlockQ8_1>(static_cast<size_t>(max_c) * (n_out / 32));
        BlockQ8_1* d_got = d_alloc<BlockQ8_1>(static_cast<size_t>(max_c) * (n_out / 32));

        // Verify default-OFF refuses ncols > 16 and wide-ON refuses ncols > 64
        q8::q8p_wide_tc_override(0);
        if (q8::mmvq_swiglu_q8_1(d_gate, 1.0f, d_up, 1.0f, d_xq, d_got, n_in, n_out, 17, clamp_limit, st)) {
            fail("mmvq_swiglu_q8_1 must return false for ncols=17 when wide TC is OFF");
        }
        if (q8::mmvq_swiglu_q8_1(d_gate, 1.0f, d_up, 1.0f, d_xq, d_got, n_in, n_out, 64, clamp_limit, st)) {
            fail("mmvq_swiglu_q8_1 must return false for ncols=64 when wide TC is OFF");
        }
        q8::q8p_wide_tc_override(1);
        if (q8::mmvq_swiglu_q8_1(d_gate, 1.0f, d_up, 1.0f, d_xq, d_got, n_in, n_out, 65, clamp_limit, st)) {
            fail("mmvq_swiglu_q8_1 must return false for ncols=65 even when wide TC is ON");
        }

        const float g_scale = (n_in == 2048) ? 1.0f : 0.85f;
        const float u_scale = (n_in == 2048) ? 1.0f : 1.15f;

        for (int nc : ncols_list) {
            const size_t n_blk = static_cast<size_t>(nc) * static_cast<size_t>(n_out / 32);
            ck(cudaMemsetAsync(d_ref, 0, n_blk * sizeof(BlockQ8_1), st), "memset ref");
            ck(cudaMemsetAsync(d_got, 0, n_blk * sizeof(BlockQ8_1), st), "memset got");

            // Chunked-16 reference with wide TC OFF
            q8::q8p_wide_tc_override(0);
            for (int c0 = 0; c0 < nc; c0 += 16) {
                const int chunk = std::min(16, nc - c0);
                if (!q8::mmvq_swiglu_q8_1(d_gate, g_scale, d_up, u_scale,
                                          d_xq + static_cast<size_t>(c0) * x_col_bytes,
                                          reinterpret_cast<uint8_t*>(d_ref) + static_cast<size_t>(c0) * o_col_bytes,
                                          n_in, n_out, chunk, clamp_limit, st)) {
                    fail("chunked-16 reference mmvq_swiglu_q8_1 returned false");
                }
            }

            // Single-launch wide TC candidate
            q8::q8p_wide_tc_override(1);
            if (!q8::mmvq_swiglu_q8_1(d_gate, g_scale, d_up, u_scale, d_xq, d_got,
                                      n_in, n_out, nc, clamp_limit, st)) {
                std::fprintf(stderr, "FAIL wide mmvq_swiglu_q8_1 returned false at n_in=%d nc=%d\n", n_in, nc);
                std::exit(1);
            }
            ck(cudaStreamSynchronize(st), "sync swiglu");

            size_t nans = 0, byte_diffs = 0;
            float sum_err = 0.0f;
            const float err = max_dequant_q8_1_diff(d_download(d_got, n_blk), d_download(d_ref, n_blk),
                                                    nans, byte_diffs, sum_err);
            worst_err = std::max(worst_err, err);
            worst_sum_err = std::max(worst_sum_err, sum_err);
            total_byte_diffs += byte_diffs;
            if (nans || err >= 1e-3f || sum_err >= 1e-2f) {
                std::fprintf(stderr,
                             "FAIL mmvq_swiglu_q8_1 n_in=%d nc=%d: nans=%zu err=%.3e sum_err=%.3e byte_diffs=%zu\n",
                             n_in, nc, nans, err, sum_err, byte_diffs);
                std::exit(1);
            }
        }

        cudaFree(d_gate);
        cudaFree(d_up);
        cudaFree(d_x);
        cudaFree(d_xq);
        cudaFree(d_ref);
        cudaFree(d_got);
    }

    q8::q8p_wide_tc_override(-1);
    std::printf(
        "[PASS] (3) mmvq_swiglu_q8_1 wide TC parity (K=2048/256, max_dequant_err=%.2e, max_sum_err=%.2e, byte_diffs=%zu)\n",
        worst_err, worst_sum_err, total_byte_diffs);
}

void test_cuda_graph_capture(int dev, std::mt19937& rng, cudaStream_t st) {
    const int k = 2048, n_mm = 1024, n_swi = 512;
    uint8_t* d_w = make_device_q8_planes(n_mm, k, rng, st);
    uint8_t* d_gate = make_device_q8_planes(n_swi, k, rng, st);
    uint8_t* d_up = make_device_q8_planes(n_swi, k, rng, st);
    float* d_x = d_upload(make_randn(static_cast<size_t>(64) * k, rng, 0.7f));
    void* d_xq = d_alloc<uint8_t>(strata::kernels::native_q8_1_bytes(k, 1) * 64u + 4096);
    strata::kernels::native_quantize_q8_1(d_x, d_xq, k * 64, 1, st);
    float* d_y_ref = d_alloc<float>(static_cast<size_t>(64) * n_mm);
    float* d_y_grp = d_alloc<float>(static_cast<size_t>(64) * n_mm);
    BlockQ8_1* d_q_ref = d_alloc<BlockQ8_1>(static_cast<size_t>(64) * (n_swi / 32));
    BlockQ8_1* d_q_grp = d_alloc<BlockQ8_1>(static_cast<size_t>(64) * (n_swi / 32));
    ck(cudaStreamSynchronize(st), "graph prep");

    q8::q8p_wide_tc_override(1);
    q8::warmup_wide_tc(dev);

    for (int nc : {31, 32, 64}) {
        // Eager reference
        q8::mmvq(d_w, d_xq, d_y_ref, k, n_mm, nc, st, 1.0f);
        if (!q8::mmvq_swiglu_q8_1(d_gate, 1.0f, d_up, 1.0f, d_xq, d_q_ref, k, n_swi, nc, 7.0f, st)) {
            fail("eager wide swiglu failed in graph test");
        }
        ck(cudaStreamSynchronize(st), "graph eager");

        // Capture & replay
        ck(cudaMemsetAsync(d_y_grp, 0, static_cast<size_t>(nc) * n_mm * sizeof(float), st), "zero y_grp");
        ck(cudaMemsetAsync(d_q_grp, 0, static_cast<size_t>(nc) * (n_swi / 32) * sizeof(BlockQ8_1), st), "zero q_grp");
        ck(cudaStreamSynchronize(st), "zero sync");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "begin capture");
        q8::mmvq(d_w, d_xq, d_y_grp, k, n_mm, nc, st, 1.0f);
        if (!q8::mmvq_swiglu_q8_1(d_gate, 1.0f, d_up, 1.0f, d_xq, d_q_grp, k, n_swi, nc, 7.0f, st)) {
            fail("captured wide swiglu returned false");
        }
        ck(cudaStreamEndCapture(st, &graph), "end capture");
        ck(cudaGraphInstantiateWithFlags(&exec, graph, 0), "instantiate graph");
        ck(cudaGraphDestroy(graph), "destroy graph");
        ck(cudaGraphLaunch(exec, st), "launch graph");
        ck(cudaStreamSynchronize(st), "sync graph");
        ck(cudaGraphExecDestroy(exec), "destroy exec");

        size_t nans_mm = 0, nans_sw = 0, byte_diffs = 0;
        float sum_err_sw = 0.0f;
        const float err_mm = max_abs_diff(d_download(d_y_grp, static_cast<size_t>(nc) * n_mm),
                                          d_download(d_y_ref, static_cast<size_t>(nc) * n_mm), nans_mm);
        const float err_sw = max_dequant_q8_1_diff(d_download(d_q_grp, static_cast<size_t>(nc) * (n_swi / 32)),
                                                   d_download(d_q_ref, static_cast<size_t>(nc) * (n_swi / 32)),
                                                   nans_sw, byte_diffs, sum_err_sw);
        if (nans_mm || nans_sw || err_mm > 0.0f || err_sw > 0.0f || sum_err_sw > 0.0f || byte_diffs != 0) {
            std::fprintf(stderr,
                         "FAIL CUDA Graph replay nc=%d: nans_mm=%zu nans_sw=%zu mm_err=%.3e sw_err=%.3e "
                         "sw_sum_err=%.3e byte_diffs=%zu\n",
                         nc, nans_mm, nans_sw, err_mm, err_sw, sum_err_sw, byte_diffs);
            std::exit(1);
        }
    }

    cudaFree(d_w);
    cudaFree(d_gate);
    cudaFree(d_up);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_y_ref);
    cudaFree(d_y_grp);
    cudaFree(d_q_ref);
    cudaFree(d_q_grp);
    q8::q8p_wide_tc_override(-1);
    std::printf("[PASS] (4) CUDA Graph capture & replay safety (ncols=31/32/64)\n");
}

void test_swiglu_fsk4_parity(int dev, std::mt19937& rng, cudaStream_t st) {
    (void) dev;
    std::printf("Testing (5) W2-2b Split-K=4 mmvq_swiglu_q8_1 (LOW_CTA_OCC=1) parity & CUDA Graph...\n");

    struct Shape {
        int n_in;
        int n_out;
    };
    const Shape shapes[] = {{2048, 512}, {1024, 1024}};
    const int col_cases[] = {4, 8, 16, 24, 32};
    const float clamps[] = {std::numeric_limits<float>::infinity(), 7.0f, 0.0f};
    const float scales[][2] = {{1.0f, 1.0f}, {0.73f, 1.37f}};

    strata::poly::cuda_low_cta_occ_override(1);
    q8::warm_shexp_splitk(st);

    for (const Shape& sh : shapes) {
        uint8_t* d_gate = make_device_q8_planes(sh.n_out, sh.n_in, rng, st);
        uint8_t* d_up = make_device_q8_planes(sh.n_out, sh.n_in, rng, st);
        const int max_nc = 32;
        const auto h_x = make_randn(static_cast<size_t>(max_nc) * static_cast<size_t>(sh.n_in), rng, 0.8f);
        float* d_x = d_upload(h_x);
        const size_t xq_bytes = static_cast<size_t>(max_nc) * strata::kernels::native_q8_1_bytes(sh.n_in);
        uint8_t* d_xq = d_alloc<uint8_t>(xq_bytes);
        strata::kernels::native_quantize_q8_1(d_x, d_xq, sh.n_in * max_nc, 1, st);
        ck(cudaStreamSynchronize(st), "fsk4 xq");

        const size_t out_blocks = static_cast<size_t>(max_nc) * static_cast<size_t>(sh.n_out / 32);
        BlockQ8_1* d_ref = d_alloc<BlockQ8_1>(out_blocks);
        BlockQ8_1* d_got = d_alloc<BlockQ8_1>(out_blocks);
        BlockQ8_1* d_grp = d_alloc<BlockQ8_1>(out_blocks);

        for (int nc : col_cases) {
            for (float clamp_lim : clamps) {
                for (const auto& sc : scales) {
                    const size_t cur_blks = static_cast<size_t>(nc) * static_cast<size_t>(sh.n_out / 32);
                    ck(cudaMemsetAsync(d_ref, 0, cur_blks * sizeof(BlockQ8_1), st), "z ref");
                    ck(cudaMemsetAsync(d_got, 0, cur_blks * sizeof(BlockQ8_1), st), "z got");

                    // Baseline: LOW_CTA_OCC=0, WIDE_TC=1 (supports ncols=4..32)
                    strata::poly::cuda_low_cta_occ_override(0);
                    q8::q8p_wide_tc_override(1);
                    if (!q8::mmvq_swiglu_q8_1(d_gate, sc[0], d_up, sc[1], d_xq, d_ref,
                                              sh.n_in, sh.n_out, nc, clamp_lim, st)) {
                        fail("baseline mmvq_swiglu_q8_1 returned false");
                    }

                    // Candidate: LOW_CTA_OCC=1 (Split-K=4 fsk4)
                    strata::poly::cuda_low_cta_occ_override(1);
                    if (!q8::mmvq_swiglu_q8_1(d_gate, sc[0], d_up, sc[1], d_xq, d_got,
                                              sh.n_in, sh.n_out, nc, clamp_lim, st)) {
                        fail("fsk4 mmvq_swiglu_q8_1 returned false");
                    }
                    ck(cudaStreamSynchronize(st), "fsk4 sync");

                    const auto h_ref = d_download(d_ref, cur_blks);
                    const auto h_got = d_download(d_got, cur_blks);
                    size_t nans = 0, byte_diffs = 0;
                    float sum_err = 0.0f;
                    const float max_err = max_dequant_q8_1_diff(h_got, h_ref, nans, byte_diffs, sum_err);
                    float max_abs_sum = 0.0f;
                    float max_abs_val = 0.0f;
                    for (const BlockQ8_1& blk : h_ref) {
                        max_abs_sum = std::max(max_abs_sum, std::fabs(__half2float(__ushort_as_half(blk.s))));
                        max_abs_val = std::max(max_abs_val, std::fabs(__half2float(__ushort_as_half(blk.d))) * 127.0f);
                    }
                    // Split-K=4 sums 4 independent K-quarter FP32 accumulators; allow <= 1 Q8_1 step and <= 2 FP16 ULPs on s.
                    const float val_tol = std::max(5e-2f, 1e-2f * max_abs_val);
                    const float sum_tol = std::max(1e-1f, 2e-3f * max_abs_sum);
                    if (nans != 0 || max_err > val_tol || sum_err > sum_tol) {
                        std::fprintf(stderr,
                                     "FAIL fsk4 parity (%dx%d nc=%d clamp=%.1f sc=%.2f/%.2f): "
                                     "nans=%zu max_err=%.4e sum_err=%.4e byte_diffs=%zu\n",
                                     sh.n_in, sh.n_out, nc, clamp_lim, sc[0], sc[1], nans, max_err, sum_err,
                                     byte_diffs);
                        std::exit(1);
                    }

                    // CUDA Graph capture & replay (0-bit diffs vs eager fsk4).
                    if (sh.n_in == 2048 && clamp_lim == 7.0f && sc[0] == 1.0f && (nc == 8 || nc == 16 || nc == 32)) {
                        ck(cudaMemsetAsync(d_grp, 0, cur_blks * sizeof(BlockQ8_1), st), "z grp");
                        cudaGraph_t g = nullptr;
                        cudaGraphExec_t ge = nullptr;
                        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "fsk4 cap begin");
                        if (!q8::mmvq_swiglu_q8_1(d_gate, sc[0], d_up, sc[1], d_xq, d_grp,
                                                  sh.n_in, sh.n_out, nc, clamp_lim, st)) {
                            fail("fsk4 graph capture returned false");
                        }
                        ck(cudaStreamEndCapture(st, &g), "fsk4 cap end");
                        ck(cudaGraphInstantiate(&ge, g, 0), "fsk4 inst");
                        ck(cudaGraphDestroy(g), "fsk4 destroy g");
                        ck(cudaGraphLaunch(ge, st), "fsk4 launch");
                        ck(cudaStreamSynchronize(st), "fsk4 sync g");
                        ck(cudaGraphExecDestroy(ge), "fsk4 destroy ge");
                        const auto h_grp = d_download(d_grp, cur_blks);
                        size_t gnans = 0, gdiffs = 0;
                        float gsum = 0.0f;
                        (void) max_dequant_q8_1_diff(h_grp, h_got, gnans, gdiffs, gsum);
                        if (gnans != 0 || gdiffs != 0) {
                            std::fprintf(stderr, "FAIL fsk4 graph replay nc=%d: gnans=%zu gdiffs=%zu\n",
                                         nc, gnans, gdiffs);
                            std::exit(1);
                        }
                    }
                }
            }
        }

        cudaFree(d_gate);
        cudaFree(d_up);
        cudaFree(d_x);
        cudaFree(d_xq);
        cudaFree(d_ref);
        cudaFree(d_got);
        cudaFree(d_grp);
    }

    q8::release_shexp_splitk(st);
    q8::q8p_wide_tc_override(-1);
    strata::poly::cuda_low_cta_occ_override(-1);
    std::printf("[PASS] (5) W2-2b Split-K=4 mmvq_swiglu_q8_1 (ncols=4..32, clamps, scales, CUDA Graph)\n");
}

void check_bit_exact_f32(const std::vector<float>& got, const std::vector<float>& ref, const char* label) {
    if (got.size() != ref.size()) fail("check_bit_exact_f32: size mismatch");
    size_t nans = 0;
    const float err = max_abs_diff(got, ref, nans);
    const bool bytes_eq = got.empty() || std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0;
    if (nans != 0 || err != 0.0f || !bytes_eq) {
        size_t first_idx = 0;
        for (; first_idx < got.size(); ++first_idx) {
            uint32_t ga = 0, ra = 0;
            std::memcpy(&ga, &got[first_idx], sizeof(ga));
            std::memcpy(&ra, &ref[first_idx], sizeof(ra));
            if (ga != ra) break;
        }
        std::fprintf(stderr, "FAIL bit-exact %s: nans=%zu max_abs=%.3e first_diff_idx=%zu\n",
                     label, nans, err, first_idx);
        std::exit(1);
    }
}

void check_bit_exact_q8_1(const std::vector<BlockQ8_1>& got, const std::vector<BlockQ8_1>& ref, const char* label) {
    if (got.size() != ref.size()) fail("check_bit_exact_q8_1: size mismatch");
    size_t nans = 0, byte_diffs = 0;
    float sum_err = 0.0f;
    const float err = max_dequant_q8_1_diff(got, ref, nans, byte_diffs, sum_err);
    const bool bytes_eq = got.empty() || std::memcmp(got.data(), ref.data(), got.size() * sizeof(BlockQ8_1)) == 0;
    if (nans != 0 || err != 0.0f || sum_err != 0.0f || byte_diffs != 0 || !bytes_eq) {
        std::fprintf(stderr, "FAIL bit-exact %s: nans=%zu err=%.3e sum_err=%.3e byte_diffs=%zu\n",
                     label, nans, err, sum_err, byte_diffs);
        std::exit(1);
    }
}

void test_cpasync_ca_bit_exact(int dev, std::mt19937& rng, cudaStream_t st) {
    strata::poly::cuda_low_cta_occ_override(0);
    // (a) q8p_multi_tc (single/multi-matrix, K=2048 & short K=256, M=1..64)
    {
        const int k = 2048;
        const int ns[3] = {2048, 260, 512};
        const float scs[3] = {1.0f, 0.75f, 1.25f};
        const int max_c = 64;
        uint8_t* d_w[3] = {
            make_device_q8_planes(ns[0], k, rng, st),
            make_device_q8_planes(ns[1], k, rng, st),
            make_device_q8_planes(ns[2], k, rng, st),
        };
        float* d_x = d_upload(make_randn(static_cast<size_t>(max_c) * k, rng, 0.7f));
        void* d_xq = d_alloc<uint8_t>(strata::kernels::native_q8_1_bytes(k, 1) * static_cast<size_t>(max_c) + 4096);
        strata::kernels::native_quantize_q8_1(d_x, d_xq, k * max_c, 1, st);
        ck(cudaStreamSynchronize(st), "cpasync_ca quantize x");

        float* d_ref[3];
        float* d_got[3];
        for (int i = 0; i < 3; ++i) {
            d_ref[i] = d_alloc<float>(static_cast<size_t>(max_c) * ns[i]);
            d_got[i] = d_alloc<float>(static_cast<size_t>(max_c) * ns[i]);
        }

        q8::q8p_wide_tc_override(1);
        const int ncols_list[] = {1, 4, 7, 8, 9, 16, 17, 31, 32, 33, 63, 64};
        for (int nc : ncols_list) {
            q8::DecodeMat m_ref[3], m_got[3];
            for (int i = 0; i < 3; ++i) {
                const size_t n_el = static_cast<size_t>(nc) * ns[i];
                ck(cudaMemsetAsync(d_ref[i], 0, n_el * sizeof(float), st), "zero ref");
                ck(cudaMemsetAsync(d_got[i], 0, n_el * sizeof(float), st), "zero got");
                m_ref[i] = {d_w[i], d_ref[i], ns[i], scs[i]};
                m_got[i] = {d_w[i], d_got[i], ns[i], scs[i]};
            }
            strata::poly::cuda_cpasync_ca_override(0);
            q8::mmvq_multi(m_ref, 3, d_xq, k, nc, st);
            strata::poly::cuda_cpasync_ca_override(1);
            q8::mmvq_multi(m_got, 3, d_xq, k, nc, st);
            ck(cudaStreamSynchronize(st), "sync cpasync_ca mmvq_multi");

            for (int i = 0; i < 3; ++i) {
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "q8p_multi_tc mat=%d nc=%d", i, nc);
                check_bit_exact_f32(d_download(d_got[i], static_cast<size_t>(nc) * ns[i]),
                                    d_download(d_ref[i], static_cast<size_t>(nc) * ns[i]), lbl);
            }
        }

        // Short-K (K=256 -> steps=2 < NS=3,4,8)
        {
            const int ks = 256, no = 260;
            uint8_t* d_ws = make_device_q8_planes(no, ks, rng, st);
            float* d_xs = d_upload(make_randn(static_cast<size_t>(max_c) * ks, rng, 0.7f));
            void* d_xqs = d_alloc<uint8_t>(strata::kernels::native_q8_1_bytes(ks, 1) * static_cast<size_t>(max_c) + 4096);
            strata::kernels::native_quantize_q8_1(d_xs, d_xqs, ks * max_c, 1, st);
            float* d_yr = d_alloc<float>(static_cast<size_t>(max_c) * no);
            float* d_yg = d_alloc<float>(static_cast<size_t>(max_c) * no);
            for (int nc : {4, 8, 16, 32, 64}) {
                ck(cudaMemsetAsync(d_yr, 0, static_cast<size_t>(nc) * no * sizeof(float), st), "z yr");
                ck(cudaMemsetAsync(d_yg, 0, static_cast<size_t>(nc) * no * sizeof(float), st), "z yg");
                strata::poly::cuda_cpasync_ca_override(0);
                q8::mmvq(d_ws, d_xqs, d_yr, ks, no, nc, st, 1.0f);
                strata::poly::cuda_cpasync_ca_override(1);
                q8::mmvq(d_ws, d_xqs, d_yg, ks, no, nc, st, 1.0f);
                ck(cudaStreamSynchronize(st), "sync cpasync_ca short-K");
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "q8p_multi_tc short-K=256 nc=%d", nc);
                check_bit_exact_f32(d_download(d_yg, static_cast<size_t>(nc) * no),
                                    d_download(d_yr, static_cast<size_t>(nc) * no), lbl);
            }
            cudaFree(d_ws);
            cudaFree(d_xs);
            cudaFree(d_xqs);
            cudaFree(d_yr);
            cudaFree(d_yg);
        }

        for (int i = 0; i < 3; ++i) {
            cudaFree(d_w[i]);
            cudaFree(d_ref[i]);
            cudaFree(d_got[i]);
        }
        cudaFree(d_x);
        cudaFree(d_xq);
    }

    // (b) q8p_swiglu_q8_1_tc (K=2048 & K=256, unit & non-unit scales, M=1..64)
    {
        const int n_out = 512;
        const int max_c = 64;
        const float clamp_limit = 7.0f;
        const int ncols_list[] = {1, 4, 7, 8, 9, 16, 17, 31, 32, 33, 63, 64};
        q8::q8p_wide_tc_override(1);
        for (int n_in : {2048, 256}) {
            uint8_t* d_gate = make_device_q8_planes(n_out, n_in, rng, st);
            uint8_t* d_up = make_device_q8_planes(n_out, n_in, rng, st);
            float* d_x = d_upload(make_randn(static_cast<size_t>(max_c) * n_in, rng, 0.7f));
            void* d_xq = d_alloc<uint8_t>(strata::kernels::native_q8_1_bytes(n_in, 1) * static_cast<size_t>(max_c) + 4096);
            strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in * max_c, 1, st);
            BlockQ8_1* d_ref = d_alloc<BlockQ8_1>(static_cast<size_t>(max_c) * (n_out / 32));
            BlockQ8_1* d_got = d_alloc<BlockQ8_1>(static_cast<size_t>(max_c) * (n_out / 32));
            const float g_sc = (n_in == 2048) ? 1.0f : 0.85f;
            const float u_sc = (n_in == 2048) ? 1.0f : 1.15f;
            for (int nc : ncols_list) {
                const size_t n_blk = static_cast<size_t>(nc) * static_cast<size_t>(n_out / 32);
                ck(cudaMemsetAsync(d_ref, 0, n_blk * sizeof(BlockQ8_1), st), "z sw ref");
                ck(cudaMemsetAsync(d_got, 0, n_blk * sizeof(BlockQ8_1), st), "z sw got");
                strata::poly::cuda_cpasync_ca_override(0);
                if (!q8::mmvq_swiglu_q8_1(d_gate, g_sc, d_up, u_sc, d_xq, d_ref, n_in, n_out, nc, clamp_limit, st)) {
                    fail("cpasync_ca=0 mmvq_swiglu_q8_1 returned false");
                }
                strata::poly::cuda_cpasync_ca_override(1);
                if (!q8::mmvq_swiglu_q8_1(d_gate, g_sc, d_up, u_sc, d_xq, d_got, n_in, n_out, nc, clamp_limit, st)) {
                    fail("cpasync_ca=1 mmvq_swiglu_q8_1 returned false");
                }
                ck(cudaStreamSynchronize(st), "sync cpasync_ca swiglu");
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "q8p_swiglu_q8_1_tc K=%d nc=%d", n_in, nc);
                check_bit_exact_q8_1(d_download(d_got, n_blk), d_download(d_ref, n_blk), lbl);
            }
            cudaFree(d_gate);
            cudaFree(d_up);
            cudaFree(d_x);
            cudaFree(d_xq);
            cudaFree(d_ref);
            cudaFree(d_got);
        }
    }

    // (c) gemm_cpasync (RAW_MODE == 1 direct Q8_0 prefill GEMM, both 64x64 and 128x128 tiles)
    {
        const int n0 = 512, n1 = 260;
        const int max_m = 130;
        for (int w_cols : {256, 2048}) {
            std::vector<BlockQ8_0> wb0, wb1;
            make_q8_0(make_randn(static_cast<size_t>(n0) * w_cols, rng, 0.5f), n0, w_cols, wb0);
            make_q8_0(make_randn(static_cast<size_t>(n1) * w_cols, rng, 0.5f), n1, w_cols, wb1);
            BlockQ8_0* d_wb0 = d_upload(wb0);
            BlockQ8_0* d_wb1 = d_upload(wb1);
            float* d_x = d_upload(make_randn(static_cast<size_t>(max_m) * w_cols, rng, 0.7f));
            void* d_act = d_alloc<uint8_t>(q8::act_bytes(max_m, w_cols));
            float* d_ref0 = d_alloc<float>(static_cast<size_t>(max_m) * n0);
            float* d_got0 = d_alloc<float>(static_cast<size_t>(max_m) * n0);
            float* d_ref1 = d_alloc<float>(static_cast<size_t>(max_m) * n1);
            float* d_got1 = d_alloc<float>(static_cast<size_t>(max_m) * n1);

            for (q8::TileHint hint : {q8::TileHint::Tile64, q8::TileHint::Tile128}) {
                q8::set_tile_hint(hint);
                for (int m : {1, 7, 16, 32, 64, 130}) {
                    q8::quantize_f32(d_x, m, w_cols, w_cols, d_act, st);
                    ck(cudaMemsetAsync(d_ref0, 0, static_cast<size_t>(m) * n0 * sizeof(float), st), "z g ref0");
                    ck(cudaMemsetAsync(d_got0, 0, static_cast<size_t>(m) * n0 * sizeof(float), st), "z g got0");
                    ck(cudaMemsetAsync(d_ref1, 0, static_cast<size_t>(m) * n1 * sizeof(float), st), "z g ref1");
                    ck(cudaMemsetAsync(d_got1, 0, static_cast<size_t>(m) * n1 * sizeof(float), st), "z g got1");

                    const q8::Q80Segment s_ref[2] = {
                        {d_wb0, n0, d_ref0, n0, 1.0f},
                        {d_wb1, n1, d_ref1, n1, 0.85f},
                    };
                    const q8::Q80Segment s_got[2] = {
                        {d_wb0, n0, d_got0, n0, 1.0f},
                        {d_wb1, n1, d_got1, n1, 0.85f},
                    };
                    strata::poly::cuda_cpasync_ca_override(0);
                    if (!q8::gemm_q8_0_segmented(s_ref, 2, w_cols, d_act, m, q8::Epilogue::Store, st)) {
                        fail("cpasync_ca=0 gemm_q8_0_segmented returned false");
                    }
                    strata::poly::cuda_cpasync_ca_override(1);
                    if (!q8::gemm_q8_0_segmented(s_got, 2, w_cols, d_act, m, q8::Epilogue::Store, st)) {
                        fail("cpasync_ca=1 gemm_q8_0_segmented returned false");
                    }
                    ck(cudaStreamSynchronize(st), "sync cpasync_ca gemm_q8_0");

                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "gemm_cpasync seg0 K=%d M=%d tile=%d", w_cols, m,
                                  hint == q8::TileHint::Tile128 ? 128 : 64);
                    check_bit_exact_f32(d_download(d_got0, static_cast<size_t>(m) * n0),
                                        d_download(d_ref0, static_cast<size_t>(m) * n0), lbl);
                    std::snprintf(lbl, sizeof(lbl), "gemm_cpasync seg1 K=%d M=%d tile=%d", w_cols, m,
                                  hint == q8::TileHint::Tile128 ? 128 : 64);
                    check_bit_exact_f32(d_download(d_got1, static_cast<size_t>(m) * n1),
                                        d_download(d_ref1, static_cast<size_t>(m) * n1), lbl);
                }
            }
            q8::set_tile_hint(q8::TileHint::Auto);
            cudaFree(d_wb0);
            cudaFree(d_wb1);
            cudaFree(d_x);
            cudaFree(d_act);
            cudaFree(d_ref0);
            cudaFree(d_got0);
            cudaFree(d_ref1);
            cudaFree(d_got1);
        }
    }

    // (d) Warmup + CUDA Graph capture & replay with cpasync_ca=1 across all 4 bucket sizes (8/16/32/64)
    {
        const int k = 2048, n_mm = 1024, n_swi = 512;
        uint8_t* d_w = make_device_q8_planes(n_mm, k, rng, st);
        uint8_t* d_gate = make_device_q8_planes(n_swi, k, rng, st);
        uint8_t* d_up = make_device_q8_planes(n_swi, k, rng, st);
        float* d_x = d_upload(make_randn(static_cast<size_t>(64) * k, rng, 0.7f));
        void* d_xq = d_alloc<uint8_t>(strata::kernels::native_q8_1_bytes(k, 1) * 64u + 4096);
        strata::kernels::native_quantize_q8_1(d_x, d_xq, k * 64, 1, st);
        float* d_y_ref = d_alloc<float>(static_cast<size_t>(64) * n_mm);
        float* d_y_grp = d_alloc<float>(static_cast<size_t>(64) * n_mm);
        BlockQ8_1* d_q_ref = d_alloc<BlockQ8_1>(static_cast<size_t>(64) * (n_swi / 32));
        BlockQ8_1* d_q_grp = d_alloc<BlockQ8_1>(static_cast<size_t>(64) * (n_swi / 32));
        ck(cudaStreamSynchronize(st), "cpasync_ca graph prep");

        q8::q8p_wide_tc_override(1);
        strata::poly::cuda_cpasync_ca_override(1);
        q8::warm_mmvq();
        q8::warmup_wide_tc(dev);

        for (int nc : {8, 16, 32, 64}) {
            q8::mmvq(d_w, d_xq, d_y_ref, k, n_mm, nc, st, 1.0f);
            if (!q8::mmvq_swiglu_q8_1(d_gate, 1.0f, d_up, 1.0f, d_xq, d_q_ref, k, n_swi, nc, 7.0f, st)) {
                fail("eager cpasync_ca=1 swiglu failed in graph test");
            }
            ck(cudaStreamSynchronize(st), "cpasync_ca graph eager");

            ck(cudaMemsetAsync(d_y_grp, 0, static_cast<size_t>(nc) * n_mm * sizeof(float), st), "z y_grp");
            ck(cudaMemsetAsync(d_q_grp, 0, static_cast<size_t>(nc) * (n_swi / 32) * sizeof(BlockQ8_1), st), "z q_grp");
            ck(cudaStreamSynchronize(st), "z graph sync");

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "cpasync_ca begin capture");
            q8::mmvq(d_w, d_xq, d_y_grp, k, n_mm, nc, st, 1.0f);
            if (!q8::mmvq_swiglu_q8_1(d_gate, 1.0f, d_up, 1.0f, d_xq, d_q_grp, k, n_swi, nc, 7.0f, st)) {
                fail("captured cpasync_ca=1 swiglu returned false");
            }
            ck(cudaStreamEndCapture(st, &graph), "cpasync_ca end capture");
            ck(cudaGraphInstantiateWithFlags(&exec, graph, 0), "cpasync_ca inst graph");
            ck(cudaGraphDestroy(graph), "cpasync_ca destroy graph");
            ck(cudaGraphLaunch(exec, st), "cpasync_ca launch graph");
            ck(cudaStreamSynchronize(st), "cpasync_ca sync graph");
            ck(cudaGraphExecDestroy(exec), "cpasync_ca destroy exec");

            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "cpasync_ca=1 graph mmvq nc=%d", nc);
            check_bit_exact_f32(d_download(d_y_grp, static_cast<size_t>(nc) * n_mm),
                                d_download(d_y_ref, static_cast<size_t>(nc) * n_mm), lbl);
            std::snprintf(lbl, sizeof(lbl), "cpasync_ca=1 graph swiglu nc=%d", nc);
            check_bit_exact_q8_1(d_download(d_q_grp, static_cast<size_t>(nc) * (n_swi / 32)),
                                 d_download(d_q_ref, static_cast<size_t>(nc) * (n_swi / 32)), lbl);
        }

        cudaFree(d_w);
        cudaFree(d_gate);
        cudaFree(d_up);
        cudaFree(d_x);
        cudaFree(d_xq);
        cudaFree(d_y_ref);
        cudaFree(d_y_grp);
        cudaFree(d_q_ref);
        cudaFree(d_q_grp);
    }

    strata::poly::cuda_cpasync_ca_override(-1);
    strata::poly::cuda_low_cta_occ_override(-1);
    q8::q8p_wide_tc_override(-1);
    q8::set_tile_hint(q8::TileHint::Auto);
    std::printf(
        "[PASS] (6) cuda_cpasync_ca (STRATA_POLY_Q8P_WIDE_TC=ca) 0-ULP bit-exact parity "
        "(q8p_multi_tc, q8p_swiglu_q8_1_tc, gemm_cpasync 64/128, graph replay)\n");
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    if (prop.major < 8) {
        std::printf("SKIP: SM %d.%d < 8.0 (INT8 TC requires SM80+)\n", prop.major, prop.minor);
        return 77;
    }
    std::printf("prefill_q8_wide_tc_test on %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    std::mt19937 rng(20261224u);

    test_default_off_and_override();
    q8::warmup_wide_tc(dev);
    test_mmvq_multi_wide(rng, st);
    test_swiglu_wide(rng, st);
    test_cuda_graph_capture(dev, rng, st);
    test_swiglu_fsk4_parity(dev, rng, st);
    test_cpasync_ca_bit_exact(dev, rng, st);

    ck(cudaStreamDestroy(st), "cudaStreamDestroy");
    std::printf("ALL prefill_q8_wide_tc_test CHECKS PASSED\n");
    return 0;
}
