// src/poly/prefill_q8_gemm_test.cu - Comprehensive GPU unit, parity, edge-case & microbench suite for W1-C:
//   (a) W8A8 Q8_0 INT8 Tensor Core GEMM (128x128 & 64x64, raw Q8_0 direct & q8_planes, 1..3 fused segments,
//       non-multiple M/N/K edge shapes, FP32/FP16/BF16 quantizers, Store/Add/StoreBF16, out_scale, DenseTc)
//   (b) Zero-extra-VRAM in-place q8_planes repack roundtrip & bitwise parity (#2015)
//   (d) QSA Prompt Block-Union Attention (ULIMIT=2048) vs per-query warp TC across FP16/Q8_0/NVFP4,
//       including fused gate + Q8_1, empty queries, and overflow > ULIMIT fallback (#1964)
//   (e) INT8 KV Finite-Scale Guard (#1999): extreme outlier (1e8, +-inf, NaN) write clamp + corrupted inf/NaN
//       stored scale read guard across dequant, attend, prompt warp, prompt union, verify_attn & attn_chunk_v2.
#include "cuda_hw_topo.hpp"
#include "dense_tc.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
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
#include <string>
#include <vector>

using namespace strata::poly;
namespace q8 = strata::poly::prefill_q8;

namespace {

struct alignas(2) BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block size");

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
float randn(std::mt19937& rng, float sd = 1.0f) {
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

void ref_w8a8_double(const std::vector<float>& x, int64_t ntok, int64_t cols,
                     const std::vector<BlockQ8_0>& w, int64_t rows,
                     std::vector<float>& out, bool add, float out_scale = 1.0f) {
    const int64_t nb = cols / 32;
    std::vector<int8_t> aq(static_cast<size_t>(ntok * cols));
    std::vector<float> ad(static_cast<size_t>(ntok * nb));
    for (int64_t t = 0; t < ntok; ++t) {
        for (int64_t b = 0; b < nb; ++b) {
            const float* p = &x[static_cast<size_t>(t * cols + b * 32)];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
            const float d = amax * (1.0f / 127.0f);
            const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
            ad[static_cast<size_t>(t * nb + b)] = d;
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::lrintf(p[i] * id));
                aq[static_cast<size_t>(t * cols + b * 32 + i)] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
            }
        }
    }
    if (!add) out.assign(static_cast<size_t>(ntok * rows), 0.0f);
    for (int64_t t = 0; t < ntok; ++t) {
        for (int64_t r = 0; r < rows; ++r) {
            double s = 0.0;
            for (int64_t b = 0; b < nb; ++b) {
                const BlockQ8_0& blk = w[static_cast<size_t>(r * nb + b)];
                const __half dh = __ushort_as_half(blk.d);
                int idot = 0;
                for (int i = 0; i < 32; ++i)
                    idot += static_cast<int>(aq[static_cast<size_t>(t * cols + b * 32 + i)]) *
                            static_cast<int>(blk.qs[i]);
                s += static_cast<double>(idot) *
                     (static_cast<double>(ad[static_cast<size_t>(t * nb + b)]) * static_cast<double>(__half2float(dh)));
            }
            const float v = static_cast<float>(s * static_cast<double>(out_scale));
            if (add) out[static_cast<size_t>(t * rows + r)] += v;
            else out[static_cast<size_t>(t * rows + r)] = v;
        }
    }
}

struct DiffStats {
    double max_abs = 0.0;
    double max_ref = 0.0;
    double cosine = 1.0;
    int nans = 0;
};

DiffStats compare_vec(const std::vector<float>& got, const std::vector<float>& ref) {
    DiffStats s{};
    if (got.size() != ref.size()) fail("compare_vec size mismatch");
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++s.nans;
            continue;
        }
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        if (d > s.max_abs) s.max_abs = d;
        const double ar = std::fabs(static_cast<double>(ref[i]));
        if (ar > s.max_ref) s.max_ref = ar;
        dot += static_cast<double>(got[i]) * ref[i];
        ng += static_cast<double>(got[i]) * got[i];
        nr += static_cast<double>(ref[i]) * ref[i];
    }
    if (ng > 0.0 && nr > 0.0) s.cosine = dot / std::sqrt(ng * nr);
    return s;
}

std::vector<float> dequant_q8_1_bytes(const std::vector<uint8_t>& buf, size_t n_floats) {
    std::vector<float> out(n_floats);
    const size_t n_blk = n_floats / 32;
    for (size_t b = 0; b < n_blk; ++b) {
        const uint8_t* p = buf.data() + b * 36;
        uint16_t d_bits;
        std::memcpy(&d_bits, p, 2);
        const float d = __half2float(__ushort_as_half(d_bits));
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 4);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * static_cast<float>(qs[j]);
    }
    return out;
}

// ============================================================================
// Test (a): W8A8 Q8_0 GEMM (128x128 & 64x64, single & 3-output fused, edge shapes)
// ============================================================================
void test_w8a8_q8_gemm(std::mt19937& rng, cudaStream_t st) {
    struct Case {
        int64_t m, n, k, ld_pad;
        bool add;
        float out_scale;
        q8::TileHint hint;
    };
    const Case cases[] = {
        {17, 64, 64, 0, false, 1.0f, q8::TileHint::Tile64},
        {17, 65, 96, 3, false, 1.0f, q8::TileHint::Tile64},       // odd N, K%64!=0, odd pad
        {63, 127, 160, 5, true, 0.75f, q8::TileHint::Tile64},     // non-mult M/N/K + Add + scale
        {65, 260, 192, 0, false, 1.0f, q8::TileHint::Tile64},     // Qwen4 hc_down N=260, K%128=64
        {129, 260, 320, 4, false, 1.0f, q8::TileHint::Tile128},   // 128x128 non-mult M/N/K
        {257, 514, 256, 2, true, 1.25f, q8::TileHint::Tile128},   // 128x128 Add + scale
        {512, 512, 512, 0, false, 1.0f, q8::TileHint::Tile128},
        {512, 512, 512, 0, false, 1.0f, q8::TileHint::Tile64},
    };

    for (const auto& tc : cases) {
        const auto hx = make_randn(static_cast<size_t>(tc.m * tc.k), rng, 0.8f);
        const auto hwf = make_randn(static_cast<size_t>(tc.n * tc.k), rng, 0.5f);
        std::vector<BlockQ8_0> hwb;
        make_q8_0(hwf, tc.n, tc.k, hwb);

        const int64_t ld = tc.n + tc.ld_pad;
        std::vector<float> base(static_cast<size_t>(tc.m * tc.n), 0.0f);
        if (tc.add) base = make_randn(static_cast<size_t>(tc.m * tc.n), rng, 2.0f);
        std::vector<float> ref = base;
        ref_w8a8_double(hx, tc.m, tc.k, hwb, tc.n, ref, tc.add, tc.out_scale);

        float* d_x = d_upload(hx);
        void* d_act = d_alloc<uint8_t>(q8::act_bytes(tc.m, tc.k));
        BlockQ8_0* d_wb = d_upload(hwb);
        int8_t* d_wc = d_alloc<int8_t>(static_cast<size_t>(tc.n * tc.k));
        uint16_t* d_ws = d_alloc<uint16_t>(q8::scale_plane_bytes(tc.n, tc.k) / 2);

        std::vector<float> y_init(static_cast<size_t>(tc.m * ld), 123.45f);
        if (tc.add) {
            for (int64_t t = 0; t < tc.m; ++t)
                for (int64_t r = 0; r < tc.n; ++r)
                    y_init[static_cast<size_t>(t * ld + r)] = base[static_cast<size_t>(t * tc.n + r)];
        }
        float* d_y_raw = d_upload(y_init);
        float* d_y_pln = d_upload(y_init);

        q8::set_tile_hint(tc.hint);
        q8::quantize_f32(d_x, tc.m, tc.k, tc.k, d_act, st);
        q8::from_q8_0(d_wb, 0, tc.n, tc.k, d_wc, d_ws, st);

        const q8::Epilogue epi = tc.add ? q8::Epilogue::Add : q8::Epilogue::Store;
        if (!q8::gemm_q8_0(d_wb, tc.n, tc.k, d_act, tc.m, d_y_raw, ld, epi, st, tc.out_scale))
            fail("gemm_q8_0 returned false");
        if (!q8::gemm(d_wc, d_ws, tc.n, tc.k, d_act, tc.m, d_y_pln, ld, epi, st, tc.out_scale))
            fail("gemm (planes) returned false");
        ck(cudaStreamSynchronize(st), "sync w8a8 case");

        const auto got_raw = d_download(d_y_raw, static_cast<size_t>(tc.m * ld));
        const auto got_pln = d_download(d_y_pln, static_cast<size_t>(tc.m * ld));

        double max_abs = 0.0, max_ref = 0.0;
        size_t bit_diff = 0;
        for (int64_t t = 0; t < tc.m; ++t) {
            for (int64_t r = 0; r < tc.n; ++r) {
                const float gr = got_raw[static_cast<size_t>(t * ld + r)];
                const float gp = got_pln[static_cast<size_t>(t * ld + r)];
                const float e = ref[static_cast<size_t>(t * tc.n + r)];
                if (!std::isfinite(gr) || !std::isfinite(gp)) fail("NaN/inf in W8A8 GEMM output");
                if (gr != gp) ++bit_diff;
                max_abs = std::max(max_abs, static_cast<double>(std::fabs(gr - e)));
                max_ref = std::max(max_ref, static_cast<double>(std::fabs(e)));
            }
            for (int64_t r = tc.n; r < ld; ++r) {
                if (got_raw[static_cast<size_t>(t * ld + r)] != 123.45f ||
                    got_pln[static_cast<size_t>(t * ld + r)] != 123.45f)
                    fail("OOB write past N in W8A8 GEMM");
            }
        }
        const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
        if (bit_diff != 0 || rel > 3e-5) {
            std::fprintf(stderr, "FAIL W8A8 [%lldx%lldx%lld hint=%d]: bit_diff=%zu rel=%.3e\n",
                         (long long) tc.m, (long long) tc.n, (long long) tc.k, (int) tc.hint, bit_diff, rel);
            std::exit(1);
        }

        cudaFree(d_x);
        cudaFree(d_act);
        cudaFree(d_wb);
        cudaFree(d_wc);
        cudaFree(d_ws);
        cudaFree(d_y_raw);
        cudaFree(d_y_pln);
    }

    // 3-output fused segmented test + token-count invariance + quantize_h16 + StoreBF16.
    {
        const int64_t k = 256;
        const int64_t n0 = 260, n1 = 127, n2 = 65;
        const int64_t m_s = 19, m_b = 257;
        const auto hx = make_randn(static_cast<size_t>(m_b * k), rng, 0.8f);
        std::vector<BlockQ8_0> wb0, wb1, wb2;
        make_q8_0(make_randn(static_cast<size_t>(n0 * k), rng, 0.5f), n0, k, wb0);
        make_q8_0(make_randn(static_cast<size_t>(n1 * k), rng, 0.5f), n1, k, wb1);
        make_q8_0(make_randn(static_cast<size_t>(n2 * k), rng, 0.5f), n2, k, wb2);

        float* d_x = d_upload(hx);
        void* d_act_s = d_alloc<uint8_t>(q8::act_bytes(m_s, k));
        void* d_act_b = d_alloc<uint8_t>(q8::act_bytes(m_b, k));
        q8::quantize_f32(d_x, m_s, k, k, d_act_s, st);
        q8::quantize_f32(d_x, m_b, k, k, d_act_b, st);

        BlockQ8_0 *dw0 = d_upload(wb0), *dw1 = d_upload(wb1), *dw2 = d_upload(wb2);
        float *y0s = d_alloc<float>(static_cast<size_t>(m_s * n0));
        float *y0b = d_alloc<float>(static_cast<size_t>(m_b * n0));
        float *y1b = d_alloc<float>(static_cast<size_t>(m_b * n1));
        float *y2b = d_alloc<float>(static_cast<size_t>(m_b * n2));
        float *y0f = d_alloc<float>(static_cast<size_t>(m_b * n0));
        float *y1f = d_alloc<float>(static_cast<size_t>(m_b * n1));
        float *y2f = d_alloc<float>(static_cast<size_t>(m_b * n2));

        for (q8::TileHint hint : {q8::TileHint::Tile64, q8::TileHint::Tile128}) {
            q8::set_tile_hint(hint);
            q8::gemm_q8_0(dw0, n0, k, d_act_s, m_s, y0s, n0, q8::Epilogue::Store, st);
            q8::gemm_q8_0(dw0, n0, k, d_act_b, m_b, y0b, n0, q8::Epilogue::Store, st);
            q8::gemm_q8_0(dw1, n1, k, d_act_b, m_b, y1b, n1, q8::Epilogue::Store, st);
            q8::gemm_q8_0(dw2, n2, k, d_act_b, m_b, y2b, n2, q8::Epilogue::Store, st);
            const q8::Q80Segment segs[3] = {
                {dw0, n0, y0f, n0, 1.0f},
                {dw1, n1, y1f, n1, 1.0f},
                {dw2, n2, y2f, n2, 1.0f},
            };
            if (!q8::gemm_q8_0_segmented(segs, 3, k, d_act_b, m_b, q8::Epilogue::Store, st))
                fail("gemm_q8_0_segmented(3) failed");
            ck(cudaStreamSynchronize(st), "sync seg3");

            auto eq = [](const float* a, const float* b, size_t cnt, const char* tag) {
                const auto ha = d_download(a, cnt), hb = d_download(b, cnt);
                if (std::memcmp(ha.data(), hb.data(), cnt * sizeof(float)) != 0) fail(tag);
            };
            eq(y0s, y0b, static_cast<size_t>(m_s * n0), "token-count invariance mismatch");
            eq(y0b, y0f, static_cast<size_t>(m_b * n0), "seg3[0] mismatch");
            eq(y1b, y1f, static_cast<size_t>(m_b * n1), "seg3[1] mismatch");
            eq(y2b, y2f, static_cast<size_t>(m_b * n2), "seg3[2] mismatch");
        }

        // Test quantize_h16 (BF16 & FP16) + StoreBF16 epilogue.
        std::vector<uint16_t> hx_bf(static_cast<size_t>(m_s * k));
        std::vector<float> hx_bf_w(static_cast<size_t>(m_s * k));
        for (size_t i = 0; i < hx_bf.size(); ++i) {
            const __nv_bfloat16 b = __float2bfloat16_rn(hx[i]);
            std::memcpy(&hx_bf[i], &b, 2);
            hx_bf_w[i] = __bfloat162float(b);
        }
        uint16_t* d_xbf = d_upload(hx_bf);
        float* d_xbf_w = d_upload(hx_bf_w);
        void* d_act_h = d_alloc<uint8_t>(q8::act_bytes(m_s, k));
        void* d_act_w = d_alloc<uint8_t>(q8::act_bytes(m_s, k));
        q8::quantize_h16(d_xbf, true, m_s, k, k, d_act_h, st);
        q8::quantize_f32(d_xbf_w, m_s, k, k, d_act_w, st);
        uint16_t* d_ybf = d_alloc<uint16_t>(static_cast<size_t>(m_s * n0));
        q8::set_tile_hint(q8::TileHint::Auto);
        if (!q8::gemm_q8_0(dw0, n0, k, d_act_h, m_s, reinterpret_cast<float*>(d_ybf), n0, q8::Epilogue::StoreBF16, st))
            fail("StoreBF16 failed");
        if (!q8::gemm_q8_0(dw0, n0, k, d_act_w, m_s, y0s, n0, q8::Epilogue::Store, st))
            fail("quantize_h16 ref failed");
        ck(cudaStreamSynchronize(st), "sync h16");
        const auto h_ybf = d_download(d_ybf, static_cast<size_t>(m_s * n0));
        const auto h_yref = d_download(y0s, static_cast<size_t>(m_s * n0));
        for (size_t i = 0; i < h_ybf.size(); ++i) {
            uint16_t exp_b;
            const __nv_bfloat16 eb = __float2bfloat16_rn(h_yref[i]);
            std::memcpy(&exp_b, &eb, 2);
            if (h_ybf[i] != exp_b) fail("StoreBF16 / quantize_h16 bitwise mismatch");
        }

        cudaFree(d_x);
        cudaFree(d_act_s);
        cudaFree(d_act_b);
        cudaFree(dw0);
        cudaFree(dw1);
        cudaFree(dw2);
        cudaFree(y0s);
        cudaFree(y0b);
        cudaFree(y1b);
        cudaFree(y2b);
        cudaFree(y0f);
        cudaFree(y1f);
        cudaFree(y2f);
        cudaFree(d_xbf);
        cudaFree(d_xbf_w);
        cudaFree(d_act_h);
        cudaFree(d_act_w);
        cudaFree(d_ybf);
    }

    // DenseTc Q8_0 integration (mul + mul_pair, STRATA_POLY_Q8_TC=1 vs =0 rollback).
    {
        cublasHandle_t blas = nullptr;
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) fail("cublasCreate");
        cublasSetStream(blas, st);

        const int m = 160, k = 256, n1 = 128, n2 = 260;
        const auto hx = make_randn(static_cast<size_t>(m * k), rng, 0.7f);
        std::vector<BlockQ8_0> wb1, wb2;
        make_q8_0(make_randn(static_cast<size_t>(n1 * k), rng, 0.5f), n1, k, wb1);
        make_q8_0(make_randn(static_cast<size_t>(n2 * k), rng, 0.5f), n2, k, wb2);

        std::vector<float> ref1, ref2;
        ref_w8a8_double(hx, m, k, wb1, n1, ref1, false, 1.0f);
        ref_w8a8_double(hx, m, k, wb2, n2, ref2, false, 0.5f);

        float* d_x = d_upload(hx);
        BlockQ8_0 *d_w1 = d_upload(wb1), *d_w2 = d_upload(wb2);
        float *d_y1 = d_alloc<float>(static_cast<size_t>(m * n1));
        float *d_y2 = d_alloc<float>(static_cast<size_t>(m * n2));

        DenseTc dtc;
        q8::q8_tc_override(0);
        if (dtc.supported(8, k, n1, m)) fail("DenseTc should decline Q8_0 when STRATA_POLY_Q8_TC=0");
        q8::q8_tc_override(1);
        if (!dtc.supported(8, k, n1, m)) fail("DenseTc should accept Q8_0 when STRATA_POLY_Q8_TC=1");
        if (!dtc.mul_pair(blas, 8, d_w1, 1.0f, n1, 8, d_w2, 0.5f, n2, k, d_x, d_y1, d_y2, m, st))
            fail("DenseTc::mul_pair Q8_0 failed");
        ck(cudaStreamSynchronize(st), "sync dtc q8");
        const auto st1 = compare_vec(d_download(d_y1, static_cast<size_t>(m * n1)), ref1);
        const auto st2 = compare_vec(d_download(d_y2, static_cast<size_t>(m * n2)), ref2);
        if (st1.nans || st2.nans || st1.cosine < 0.999999 || st2.cosine < 0.999999)
            fail("DenseTc Q8_0 mul_pair parity failed");
        if (!dtc.has_scratch()) fail("DenseTc::has_scratch should be true after Q8_0 mul");
        dtc.release();
        if (dtc.has_scratch()) fail("DenseTc::has_scratch should be false after release");
        q8::q8_tc_override(-1);

        cudaFree(d_x);
        cudaFree(d_w1);
        cudaFree(d_w2);
        cudaFree(d_y1);
        cudaFree(d_y2);
        cublasDestroy(blas);
    }

    // 2-segment narrow-output Q8_0 parity & OOB canary check (unmerged GR down + inject shapes: rows2 = 4, 3, and 1).
    {
        struct NarrowPairCase {
            int m, n1, n2, k;
            float s1, s2;
        };
        const NarrowPairCase cases[] = {
            {64,  256, 4, 512, 1.25f, 0.75f},
            {130, 256, 4, 512, 0.85f, 1.35f},
            {64,  256, 3, 512, 0.60f, 1.40f},
            {130, 256, 3, 512, 1.15f, 0.65f},
            {130, 256, 1, 512, 0.90f, 1.10f},
        };
        constexpr size_t kCanary = 16;  // 64 bytes -> preserves 16-byte alignment of dst
        constexpr float kSentinel = -777.25f;

        DenseTc dtc;
        q8::q8_tc_override(1);

        for (const auto& tc : cases) {
            const auto hx = make_randn(static_cast<size_t>(tc.m) * static_cast<size_t>(tc.k), rng, 0.7f);
            std::vector<BlockQ8_0> wb1, wb2;
            make_q8_0(make_randn(static_cast<size_t>(tc.n1) * static_cast<size_t>(tc.k), rng, 0.5f), tc.n1, tc.k, wb1);
            make_q8_0(make_randn(static_cast<size_t>(tc.n2) * static_cast<size_t>(tc.k), rng, 0.5f), tc.n2, tc.k, wb2);

            std::vector<float> ref1, ref2;
            ref_w8a8_double(hx, tc.m, tc.k, wb1, tc.n1, ref1, false, tc.s1);
            ref_w8a8_double(hx, tc.m, tc.k, wb2, tc.n2, ref2, false, tc.s2);

            float* d_x = d_upload(hx);
            BlockQ8_0* d_w1 = d_upload(wb1);
            BlockQ8_0* d_w2 = d_upload(wb2);
            void* d_act = d_alloc<uint8_t>(q8::act_bytes(tc.m, tc.k));

            const size_t sz1 = static_cast<size_t>(tc.m) * static_cast<size_t>(tc.n1);
            const size_t sz2 = static_cast<size_t>(tc.m) * static_cast<size_t>(tc.n2);
            const std::vector<float> init1(sz1 + 2 * kCanary, kSentinel);
            const std::vector<float> init2(sz2 + 2 * kCanary, kSentinel);
            float* d_y1_seg = d_upload(init1);
            float* d_y2_seg = d_upload(init2);
            float* d_y1_dtc = d_upload(init1);
            float* d_y2_dtc = d_upload(init2);

            auto check_canary = [&](const std::vector<float>& buf, size_t body_sz, const char* tag) {
                for (size_t i = 0; i < kCanary; ++i) {
                    if (buf[i] != kSentinel || buf[kCanary + body_sz + i] != kSentinel) fail(tag);
                }
            };

            for (q8::TileHint hint : {q8::TileHint::Tile64, q8::TileHint::Tile128}) {
                q8::set_tile_hint(hint);
                ck(cudaMemcpyAsync(d_y1_seg, init1.data(), init1.size() * sizeof(float), cudaMemcpyHostToDevice, st), "rst y1_seg");
                ck(cudaMemcpyAsync(d_y2_seg, init2.data(), init2.size() * sizeof(float), cudaMemcpyHostToDevice, st), "rst y2_seg");
                ck(cudaMemcpyAsync(d_y1_dtc, init1.data(), init1.size() * sizeof(float), cudaMemcpyHostToDevice, st), "rst y1_dtc");
                ck(cudaMemcpyAsync(d_y2_dtc, init2.data(), init2.size() * sizeof(float), cudaMemcpyHostToDevice, st), "rst y2_dtc");

                q8::quantize_f32(d_x, tc.m, tc.k, tc.k, d_act, st);
                const q8::Q80Segment segs[2] = {
                    {d_w1, tc.n1, d_y1_seg + kCanary, tc.n1, tc.s1},
                    {d_w2, tc.n2, d_y2_seg + kCanary, tc.n2, tc.s2},
                };
                if (!q8::gemm_q8_0_segmented(segs, 2, tc.k, d_act, tc.m, q8::Epilogue::Store, st))
                    fail("gemm_q8_0_segmented narrow 2-seg failed");
                if (!dtc.mul_q8_0_pair(d_w1, tc.s1, tc.n1, d_w2, tc.s2, tc.n2, tc.k,
                                       d_x, d_y1_dtc + kCanary, d_y2_dtc + kCanary, tc.m, st))
                    fail("DenseTc::mul_q8_0_pair narrow 2-seg failed");
                ck(cudaStreamSynchronize(st), "sync narrow 2-seg");

                const auto h1_seg = d_download(d_y1_seg, init1.size());
                const auto h2_seg = d_download(d_y2_seg, init2.size());
                const auto h1_dtc = d_download(d_y1_dtc, init1.size());
                const auto h2_dtc = d_download(d_y2_dtc, init2.size());

                check_canary(h1_seg, sz1, "OOB canary write in seg[0] (gemm_q8_0_segmented)");
                check_canary(h2_seg, sz2, "OOB canary write in seg[1] (gemm_q8_0_segmented)");
                check_canary(h1_dtc, sz1, "OOB canary write in seg[0] (DenseTc::mul_q8_0_pair)");
                check_canary(h2_dtc, sz2, "OOB canary write in seg[1] (DenseTc::mul_q8_0_pair)");

                if (std::memcmp(h1_seg.data(), h1_dtc.data(), init1.size() * sizeof(float)) != 0 ||
                    std::memcmp(h2_seg.data(), h2_dtc.data(), init2.size() * sizeof(float)) != 0) {
                    fail("DenseTc::mul_q8_0_pair != gemm_q8_0_segmented");
                }

                const std::vector<float> got1(h1_dtc.begin() + kCanary, h1_dtc.begin() + kCanary + sz1);
                const std::vector<float> got2(h2_dtc.begin() + kCanary, h2_dtc.begin() + kCanary + sz2);
                const auto st1 = compare_vec(got1, ref1);
                const auto st2 = compare_vec(got2, ref2);
                const double rel1 = st1.max_ref > 0.0 ? st1.max_abs / st1.max_ref : st1.max_abs;
                const double rel2 = st2.max_ref > 0.0 ? st2.max_abs / st2.max_ref : st2.max_abs;
                if (st1.nans || st2.nans || rel1 > 3e-5 || rel2 > 3e-5 ||
                    st1.cosine < 0.999999 || st2.cosine < 0.999999) {
                    std::fprintf(stderr, "FAIL narrow 2-seg [m=%d n1=%d n2=%d k=%d hint=%d]: rel1=%.3e rel2=%.3e\n",
                                 tc.m, tc.n1, tc.n2, tc.k, (int) hint, rel1, rel2);
                    std::exit(1);
                }
            }

            // Guard checks: n<32, n_out<=0, n_in<64, non-mult-32 k, and q8_tc_override(0) return false cleanly.
            if (dtc.mul_q8_0_pair(d_w1, tc.s1, tc.n1, d_w2, tc.s2, tc.n2, tc.k, d_x, d_y1_dtc + kCanary, d_y2_dtc + kCanary, 31, st))
                fail("DenseTc::mul_q8_0_pair should reject n < 32");
            if (dtc.mul_q8_0_pair(d_w1, tc.s1, tc.n1, d_w2, tc.s2, 0, tc.k, d_x, d_y1_dtc + kCanary, d_y2_dtc + kCanary, tc.m, st))
                fail("DenseTc::mul_q8_0_pair should reject n_out2 <= 0");
            if (dtc.mul_q8_0_pair(d_w1, tc.s1, tc.n1, d_w2, tc.s2, tc.n2, 48, d_x, d_y1_dtc + kCanary, d_y2_dtc + kCanary, tc.m, st))
                fail("DenseTc::mul_q8_0_pair should reject n_in < 64");
            if (dtc.mul_q8_0_pair(d_w1, tc.s1, tc.n1, d_w2, tc.s2, tc.n2, 80, d_x, d_y1_dtc + kCanary, d_y2_dtc + kCanary, tc.m, st))
                fail("DenseTc::mul_q8_0_pair should reject non-multiple-of-32 n_in");
            q8::q8_tc_override(0);
            if (dtc.mul_q8_0_pair(d_w1, tc.s1, tc.n1, d_w2, tc.s2, tc.n2, tc.k, d_x, d_y1_dtc + kCanary, d_y2_dtc + kCanary, tc.m, st))
                fail("DenseTc::mul_q8_0_pair should decline when STRATA_POLY_Q8_TC=0");
            q8::q8_tc_override(1);

            cudaFree(d_x);
            cudaFree(d_w1);
            cudaFree(d_w2);
            cudaFree(d_act);
            cudaFree(d_y1_seg);
            cudaFree(d_y2_seg);
            cudaFree(d_y1_dtc);
            cudaFree(d_y2_dtc);
        }
        dtc.release();
        q8::q8_tc_override(-1);
    }

    q8::set_tile_hint(q8::TileHint::Auto);
    std::printf("[PASS] (a) W8A8 Q8_0 GEMM (128x128 & 64x64, single & 3-seg, edge shapes, DenseTc)\n");
}

// ============================================================================
// Test (a2): Opt-in BK=64 SM90+ TMA q8_planes GEMM (STRATA_POLY_Q8_TMA_BK64=1)
//            Env parser, default-OFF, 0-ULP bit-exact parity vs BK=128 TMA & FP64 ref
// ============================================================================
void test_w8a8_q8_tma_bk64(std::mt19937& rng, cudaStream_t st) {
    // 1. Strict ASCII case-insensitive env parser checks.
    static_assert(q8::parse_q8_tma_bk64_env("1"));
    static_assert(q8::parse_q8_tma_bk64_env("true"));
    static_assert(q8::parse_q8_tma_bk64_env("TRUE"));
    static_assert(q8::parse_q8_tma_bk64_env("on"));
    static_assert(q8::parse_q8_tma_bk64_env("YES"));
    static_assert(!q8::parse_q8_tma_bk64_env(nullptr));
    static_assert(!q8::parse_q8_tma_bk64_env(""));
    static_assert(!q8::parse_q8_tma_bk64_env("0"));
    static_assert(!q8::parse_q8_tma_bk64_env("false"));
    static_assert(!q8::parse_q8_tma_bk64_env(" 1"));
    static_assert(!q8::parse_q8_tma_bk64_env("1 "));

    const char* truthy[] = {"1", "true", "TRUE", "True", "tRuE", "on", "ON", "On", "oN", "yes", "YES", "Yes", "yEs"};
    for (const char* s : truthy) {
        if (!q8::parse_q8_tma_bk64_env(s)) fail("parse_q8_tma_bk64_env rejected valid truthy value");
    }
    const char* falsy[] = {
        nullptr, "", "0", "false", "FALSE", "off", "OFF", "no", "NO",
        "2", "-1", "01", "10", " 1", "1 ", "\t1", "1\n", " true", "true ",
        "true1", "on1", "yes!", "enable", "enabled", "y", "t"
    };
    for (const char* s : falsy) {
        if (q8::parse_q8_tma_bk64_env(s)) fail("parse_q8_tma_bk64_env accepted invalid value");
    }

    // 2. Default-OFF and override toggle checks.
    q8::q8_tma_bk64_override(-1);
#if defined(CUDART_VERSION)
#if CUDART_VERSION >= 12000
    const char* env_v = std::getenv("STRATA_POLY_Q8_TMA_BK64");
    const bool expect_env = q8::parse_q8_tma_bk64_env(env_v);
    if (q8::q8_tma_bk64_enabled() != expect_env) fail("q8_tma_bk64_enabled() does not match env");
    q8::q8_tma_bk64_override(0);
    if (q8::q8_tma_bk64_enabled()) fail("q8_tma_bk64_override(0) did not disable BK64 TMA");
    q8::q8_tma_bk64_override(1);
    if (!q8::q8_tma_bk64_enabled()) fail("q8_tma_bk64_override(1) did not enable BK64 TMA on SM80+");
    q8::q8_tma_bk64_override(-1);
#else
    if (q8::q8_tma_bk64_enabled()) fail("q8_tma_bk64_enabled() must be false without CUDA 12+ TMA headers");
#endif
#endif

    int dev = 0, major = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc major");
    const bool tma_hw = (major >= 9);

    // Deterministic FP64 spot-check reference for arbitrary (t, r) coordinates (avoids O(M*N*K) host runtime on
    // 1024x6144x2048 while checking all tile boundaries and interior positions against the exact quantized dot product).
    auto check_fp64_ref_subset = [&](const std::vector<float>& hx, int64_t m, int64_t k,
                                     const std::vector<BlockQ8_0>& hwb, int64_t n, int64_t ld,
                                     const std::vector<float>& got_f32, const std::vector<uint16_t>& got_bf16,
                                     const std::vector<float>& init_add, q8::Epilogue epi, float out_scale,
                                     const char* tag) {
        const int64_t nb = k / 32;
        std::vector<int64_t> ts, rs;
        const int64_t cand_t[] = {0, 1, 7, 8, 15, 16, 63, 64, 127, 128, 129, m / 2, m - 2, m - 1};
        const int64_t cand_r[] = {0, 1, 7, 8, 15, 16, 31, 32, 127, 128, 129, n / 2, n - 2, n - 1};
        for (int64_t t : cand_t)
            if (t >= 0 && t < m) ts.push_back(t);
        for (int64_t r : cand_r)
            if (r >= 0 && r < n) rs.push_back(r);
        std::sort(ts.begin(), ts.end());
        ts.erase(std::unique(ts.begin(), ts.end()), ts.end());
        std::sort(rs.begin(), rs.end());
        rs.erase(std::unique(rs.begin(), rs.end()), rs.end());

        double max_abs = 0.0, max_ref = 0.0;
        for (int64_t t : ts) {
            std::vector<int8_t> aq(static_cast<size_t>(k));
            std::vector<float> ad(static_cast<size_t>(nb));
            for (int64_t b = 0; b < nb; ++b) {
                const float* p = &hx[static_cast<size_t>(t * k + b * 32)];
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
                ad[static_cast<size_t>(b)] = amax * (1.0f / 127.0f);
                const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(p[i] * id))));
                    aq[static_cast<size_t>(b * 32 + i)] = static_cast<int8_t>(q);
                }
            }
            for (int64_t r : rs) {
                double s = 0.0;
                for (int64_t b = 0; b < nb; ++b) {
                    const BlockQ8_0& blk = hwb[static_cast<size_t>(r * nb + b)];
                    const float dw = __half2float(__ushort_as_half(blk.d));
                    int idot = 0;
                    for (int i = 0; i < 32; ++i)
                        idot += static_cast<int>(aq[static_cast<size_t>(b * 32 + i)]) * static_cast<int>(blk.qs[i]);
                    s += static_cast<double>(idot) * (static_cast<double>(ad[static_cast<size_t>(b)]) * dw);
                }
                float expected = static_cast<float>(s * static_cast<double>(out_scale));
                if (epi == q8::Epilogue::Add) expected += init_add[static_cast<size_t>(t * ld + r)];
                float got = 0.0f;
                if (epi == q8::Epilogue::StoreBF16) {
                    const __nv_bfloat16 eb = __float2bfloat16_rn(expected);
                    expected = __bfloat162float(eb);
                    __nv_bfloat16 gb;
                    std::memcpy(&gb, &got_bf16[static_cast<size_t>(t * ld + r)], 2);
                    got = __bfloat162float(gb);
                } else {
                    got = got_f32[static_cast<size_t>(t * ld + r)];
                }
                if (!std::isfinite(got)) {
                    std::fprintf(stderr, "FAIL BK64 TMA (%s): non-finite output at (%lld,%lld)\n",
                                 tag, (long long) t, (long long) r);
                    std::exit(1);
                }
                max_abs = std::max(max_abs, static_cast<double>(std::fabs(got - expected)));
                max_ref = std::max(max_ref, static_cast<double>(std::fabs(expected)));
            }
        }
        const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
        const double tol = (epi == q8::Epilogue::StoreBF16) ? 1.5e-2 : 3e-5;
        if (rel > tol) {
            std::fprintf(stderr, "FAIL BK64 TMA (%s): FP64 ref rel=%.3e (max_abs=%.3e max_ref=%.3e tol=%.3e)\n",
                         tag, rel, max_abs, max_ref, tol);
            std::exit(1);
        }
    };

    // 3. Single-segment parity: aligned production shapes + non-multiple-of-128 tails + all 3 epilogues.
    struct Case {
        const char* tag;
        int64_t m, n, k, ld_pad;
        q8::Epilogue epi;
        float out_scale;
        q8::TileHint hint;
    };
    const Case cases[] = {
        {"aligned 1024x6144x2048",     1024, 6144, 2048, 0, q8::Epilogue::Store,     1.0f,   q8::TileHint::Tile128},
        {"aligned 1024x4096x2048",     1024, 4096, 2048, 0, q8::Epilogue::Store,     1.0f,   q8::TileHint::Tile128},
        {"aligned 1024x2048x2048",     1024, 2048, 2048, 0, q8::Epilogue::Store,     1.0f,   q8::TileHint::Tile128},
        {"aligned 1024x512x2048",      1024,  512, 2048, 0, q8::Epilogue::Store,     1.0f,   q8::TileHint::Tile128},
        {"auto 1024x4096x2048",        1024, 4096, 2048, 0, q8::Epilogue::Store,     1.0f,   q8::TileHint::Auto},
        {"tail 263x2050x2048 Store",    263, 2050, 2048, 3, q8::Epilogue::Store,     1.0f,   q8::TileHint::Tile128},
        {"tail 385x3072x192 Store",     385, 3072,  192, 5, q8::Epilogue::Store,     0.75f,  q8::TileHint::Tile128},
        {"tail 129x131x64 k1",          129,  131,   64, 3, q8::Epilogue::Store,     1.25f,  q8::TileHint::Tile128},
        {"tail 131x259x320 Add",        131,  259,  320, 1, q8::Epilogue::Add,       0.625f, q8::TileHint::Tile128},
        {"tail 263x2050x192 Add",       263, 2050,  192, 3, q8::Epilogue::Add,       1.5f,   q8::TileHint::Tile128},
        {"tail 263x2050x192 BF16",      263, 2050,  192, 3, q8::Epilogue::StoreBF16, 0.875f, q8::TileHint::Tile128},
        {"aligned 256x256x128 BF16",    256,  256,  128, 0, q8::Epilogue::StoreBF16, 1.0f,   q8::TileHint::Tile128},
        {"tail 1x1x128",                  1,    1,  128, 7, q8::Epilogue::Store,     1.0f,   q8::TileHint::Tile128},
    };

    for (const auto& tc : cases) {
        const auto hx = make_randn(static_cast<size_t>(tc.m * tc.k), rng, 0.7f);
        const auto hwf = make_randn(static_cast<size_t>(tc.n * tc.k), rng, 0.5f);
        std::vector<BlockQ8_0> hwb;
        make_q8_0(hwf, tc.n, tc.k, hwb);

        float* d_x = d_upload(hx);
        void* d_act = d_alloc<uint8_t>(q8::act_bytes(tc.m, tc.k));
        BlockQ8_0* d_wb = d_upload(hwb);
        int8_t* d_wc = d_alloc<int8_t>(static_cast<size_t>(tc.n * tc.k));
        uint16_t* d_ws = d_alloc<uint16_t>(q8::scale_plane_bytes(tc.n, tc.k) / sizeof(uint16_t));
        q8::quantize_f32(d_x, tc.m, tc.k, tc.k, d_act, st);
        q8::from_q8_0(d_wb, 0, tc.n, tc.k, d_wc, d_ws, st);

        const int64_t ld = tc.n + tc.ld_pad;
        q8::set_tile_hint(tc.hint);

        if (tc.epi == q8::Epilogue::StoreBF16) {
            constexpr uint16_t kSent16 = 0x5a5au;
            std::vector<uint16_t> y_init(static_cast<size_t>(tc.m * ld), kSent16);
            uint16_t* d_y0 = d_upload(y_init);
            uint16_t* d_y1 = d_upload(y_init);

            q8::q8_tma_bk64_override(0);
            if (!q8::gemm(d_wc, d_ws, tc.n, tc.k, d_act, tc.m, reinterpret_cast<float*>(d_y0), ld, tc.epi, st,
                          tc.out_scale))
                fail("BK128 TMA StoreBF16 failed");
            q8::q8_tma_bk64_override(1);
            if (!q8::gemm(d_wc, d_ws, tc.n, tc.k, d_act, tc.m, reinterpret_cast<float*>(d_y1), ld, tc.epi, st,
                          tc.out_scale))
                fail("BK64 TMA StoreBF16 failed");
            ck(cudaStreamSynchronize(st), "sync bk64 bf16");

            const auto h0 = d_download(d_y0, y_init.size());
            const auto h1 = d_download(d_y1, y_init.size());
            if (std::memcmp(h0.data(), h1.data(), h0.size() * sizeof(uint16_t)) != 0) {
                std::fprintf(stderr, "FAIL BK64 TMA (%s): BF16 bit mismatch vs BK128 TMA\n", tc.tag);
                std::exit(1);
            }
            for (int64_t t = 0; t < tc.m; ++t) {
                for (int64_t r = tc.n; r < ld; ++r) {
                    if (h1[static_cast<size_t>(t * ld + r)] != kSent16) fail("BK64 TMA OOB write in StoreBF16");
                }
            }
            check_fp64_ref_subset(hx, tc.m, tc.k, hwb, tc.n, ld, {}, h1, {}, tc.epi, tc.out_scale, tc.tag);
            cudaFree(d_y0);
            cudaFree(d_y1);
        } else {
            constexpr float kSentF = 123.45f;
            std::vector<float> y_init(static_cast<size_t>(tc.m * ld), kSentF);
            if (tc.epi == q8::Epilogue::Add) {
                const auto hbase = make_randn(static_cast<size_t>(tc.m * tc.n), rng, 1.5f);
                for (int64_t t = 0; t < tc.m; ++t)
                    for (int64_t r = 0; r < tc.n; ++r)
                        y_init[static_cast<size_t>(t * ld + r)] = hbase[static_cast<size_t>(t * tc.n + r)];
            }
            float* d_y0 = d_upload(y_init);
            float* d_y1 = d_upload(y_init);

            q8::q8_tma_bk64_override(0);
            if (!q8::gemm(d_wc, d_ws, tc.n, tc.k, d_act, tc.m, d_y0, ld, tc.epi, st, tc.out_scale))
                fail("BK128 TMA gemm failed");
            q8::q8_tma_bk64_override(1);
            if (!q8::gemm(d_wc, d_ws, tc.n, tc.k, d_act, tc.m, d_y1, ld, tc.epi, st, tc.out_scale))
                fail("BK64 TMA gemm failed");
            ck(cudaStreamSynchronize(st), "sync bk64 f32");

            const auto h0 = d_download(d_y0, y_init.size());
            const auto h1 = d_download(d_y1, y_init.size());
            float max_abs_diff = 0.0f;
            size_t bit_diff = 0;
            for (int64_t t = 0; t < tc.m; ++t) {
                for (int64_t r = 0; r < tc.n; ++r) {
                    const size_t idx = static_cast<size_t>(t * ld + r);
                    if (!std::isfinite(h1[idx])) fail("BK64 TMA produced non-finite output");
                    max_abs_diff = std::max(max_abs_diff, std::fabs(h1[idx] - h0[idx]));
                    if (std::memcmp(&h0[idx], &h1[idx], sizeof(float)) != 0) ++bit_diff;
                }
                for (int64_t r = tc.n; r < ld; ++r) {
                    if (h1[static_cast<size_t>(t * ld + r)] != kSentF) fail("BK64 TMA OOB write past N");
                }
            }
            if (max_abs_diff != 0.0f || bit_diff != 0) {
                std::fprintf(stderr, "FAIL BK64 TMA (%s): max_abs_diff=%.3e bit_diff=%zu vs BK128 TMA\n",
                             tc.tag, max_abs_diff, bit_diff);
                std::exit(1);
            }
            check_fp64_ref_subset(hx, tc.m, tc.k, hwb, tc.n, ld, h1, {}, y_init, tc.epi, tc.out_scale, tc.tag);
            cudaFree(d_y0);
            cudaFree(d_y1);
        }

        cudaFree(d_x);
        cudaFree(d_act);
        cudaFree(d_wb);
        cudaFree(d_wc);
        cudaFree(d_ws);
    }

    // 4. Multi-segment gemm_segmented (nseg = 2 and nseg = 3) across all 3 epilogues, mixed rows/ld_dst/out_scale.
    struct SegCase {
        const char* tag;
        int nseg;
        int64_t m, k;
        int64_t rows[3];
        int64_t lds[3];
        float scales[3];
    };
    const SegCase seg_cases[] = {
        {"seg2 263x(1024,515)x2048",      2, 263, 2048, {1024, 515, 0},   {1028, 520, 0},   {0.75f, 1.25f, 1.0f}},
        {"seg3 385x(2050,513,259)x192",   3, 385,  192, {2050, 513, 259}, {2056, 516, 264}, {1.0f,  0.5f,  1.375f}},
        {"seg3 263x(2050,513,259)x2048",  3, 263, 2048, {2050, 513, 259}, {2053, 517, 261}, {0.875f, 1.125f, 0.5f}},
    };

    q8::set_tile_hint(q8::TileHint::Tile128);
    for (const auto& sc : seg_cases) {
        const auto hx = make_randn(static_cast<size_t>(sc.m * sc.k), rng, 0.7f);
        float* d_x = d_upload(hx);
        void* d_act = d_alloc<uint8_t>(q8::act_bytes(sc.m, sc.k));
        q8::quantize_f32(d_x, sc.m, sc.k, sc.k, d_act, st);

        std::vector<BlockQ8_0> hwb[3];
        BlockQ8_0* d_wb[3] = {};
        int8_t* d_wc[3] = {};
        uint16_t* d_ws[3] = {};
        for (int i = 0; i < sc.nseg; ++i) {
            make_q8_0(make_randn(static_cast<size_t>(sc.rows[i] * sc.k), rng, 0.5f), sc.rows[i], sc.k, hwb[i]);
            d_wb[i] = d_upload(hwb[i]);
            d_wc[i] = d_alloc<int8_t>(static_cast<size_t>(sc.rows[i] * sc.k));
            d_ws[i] = d_alloc<uint16_t>(q8::scale_plane_bytes(sc.rows[i], sc.k) / sizeof(uint16_t));
            q8::from_q8_0(d_wb[i], 0, sc.rows[i], sc.k, d_wc[i], d_ws[i], st);
        }

        for (q8::Epilogue epi : {q8::Epilogue::Store, q8::Epilogue::Add, q8::Epilogue::StoreBF16}) {
            q8::Segment segs0[3]{}, segs1[3]{};
            if (epi == q8::Epilogue::StoreBF16) {
                constexpr uint16_t kSent16 = 0x5a5au;
                uint16_t* d_y0[3] = {};
                uint16_t* d_y1[3] = {};
                for (int i = 0; i < sc.nseg; ++i) {
                    std::vector<uint16_t> init(static_cast<size_t>(sc.m * sc.lds[i]), kSent16);
                    d_y0[i] = d_upload(init);
                    d_y1[i] = d_upload(init);
                    segs0[i] = {d_wc[i], sc.rows[i], d_ws[i], reinterpret_cast<float*>(d_y0[i]), sc.lds[i], sc.scales[i]};
                    segs1[i] = {d_wc[i], sc.rows[i], d_ws[i], reinterpret_cast<float*>(d_y1[i]), sc.lds[i], sc.scales[i]};
                }
                q8::q8_tma_bk64_override(0);
                if (!q8::gemm_segmented(segs0, sc.nseg, sc.k, d_act, sc.m, epi, st)) fail("BK128 TMA seg BF16 failed");
                q8::q8_tma_bk64_override(1);
                if (!q8::gemm_segmented(segs1, sc.nseg, sc.k, d_act, sc.m, epi, st)) fail("BK64 TMA seg BF16 failed");
                ck(cudaStreamSynchronize(st), "sync bk64 seg bf16");
                for (int i = 0; i < sc.nseg; ++i) {
                    const size_t cnt = static_cast<size_t>(sc.m * sc.lds[i]);
                    const auto h0 = d_download(d_y0[i], cnt);
                    const auto h1 = d_download(d_y1[i], cnt);
                    if (std::memcmp(h0.data(), h1.data(), cnt * sizeof(uint16_t)) != 0) {
                        std::fprintf(stderr, "FAIL BK64 TMA (%s seg=%d BF16): bit mismatch vs BK128 TMA\n", sc.tag, i);
                        std::exit(1);
                    }
                    for (int64_t t = 0; t < sc.m; ++t) {
                        for (int64_t r = sc.rows[i]; r < sc.lds[i]; ++r) {
                            if (h1[static_cast<size_t>(t * sc.lds[i] + r)] != kSent16)
                                fail("BK64 TMA OOB write in multi-seg BF16");
                        }
                    }
                    check_fp64_ref_subset(hx, sc.m, sc.k, hwb[i], sc.rows[i], sc.lds[i], {}, h1, {}, epi,
                                          sc.scales[i], sc.tag);
                    cudaFree(d_y0[i]);
                    cudaFree(d_y1[i]);
                }
            } else {
                constexpr float kSentF = 123.45f;
                std::vector<float> init[3];
                float* d_y0[3] = {};
                float* d_y1[3] = {};
                for (int i = 0; i < sc.nseg; ++i) {
                    init[i].assign(static_cast<size_t>(sc.m * sc.lds[i]), kSentF);
                    if (epi == q8::Epilogue::Add) {
                        const auto hbase = make_randn(static_cast<size_t>(sc.m * sc.rows[i]), rng, 1.5f);
                        for (int64_t t = 0; t < sc.m; ++t)
                            for (int64_t r = 0; r < sc.rows[i]; ++r)
                                init[i][static_cast<size_t>(t * sc.lds[i] + r)] =
                                    hbase[static_cast<size_t>(t * sc.rows[i] + r)];
                    }
                    d_y0[i] = d_upload(init[i]);
                    d_y1[i] = d_upload(init[i]);
                    segs0[i] = {d_wc[i], sc.rows[i], d_ws[i], d_y0[i], sc.lds[i], sc.scales[i]};
                    segs1[i] = {d_wc[i], sc.rows[i], d_ws[i], d_y1[i], sc.lds[i], sc.scales[i]};
                }
                q8::q8_tma_bk64_override(0);
                if (!q8::gemm_segmented(segs0, sc.nseg, sc.k, d_act, sc.m, epi, st)) fail("BK128 TMA seg f32 failed");
                q8::q8_tma_bk64_override(1);
                if (!q8::gemm_segmented(segs1, sc.nseg, sc.k, d_act, sc.m, epi, st)) fail("BK64 TMA seg f32 failed");
                ck(cudaStreamSynchronize(st), "sync bk64 seg f32");
                for (int i = 0; i < sc.nseg; ++i) {
                    const size_t cnt = static_cast<size_t>(sc.m * sc.lds[i]);
                    const auto h0 = d_download(d_y0[i], cnt);
                    const auto h1 = d_download(d_y1[i], cnt);
                    float max_abs_diff = 0.0f;
                    size_t bit_diff = 0;
                    for (int64_t t = 0; t < sc.m; ++t) {
                        for (int64_t r = 0; r < sc.rows[i]; ++r) {
                            const size_t idx = static_cast<size_t>(t * sc.lds[i] + r);
                            if (!std::isfinite(h1[idx])) fail("BK64 TMA multi-seg non-finite output");
                            max_abs_diff = std::max(max_abs_diff, std::fabs(h1[idx] - h0[idx]));
                            if (std::memcmp(&h0[idx], &h1[idx], sizeof(float)) != 0) ++bit_diff;
                        }
                        for (int64_t r = sc.rows[i]; r < sc.lds[i]; ++r) {
                            if (h1[static_cast<size_t>(t * sc.lds[i] + r)] != kSentF)
                                fail("BK64 TMA OOB write in multi-seg");
                        }
                    }
                    if (max_abs_diff != 0.0f || bit_diff != 0) {
                        std::fprintf(stderr, "FAIL BK64 TMA (%s seg=%d epi=%d): max_abs_diff=%.3e bit_diff=%zu\n",
                                     sc.tag, i, static_cast<int>(epi), max_abs_diff, bit_diff);
                        std::exit(1);
                    }
                    check_fp64_ref_subset(hx, sc.m, sc.k, hwb[i], sc.rows[i], sc.lds[i], h1, {}, init[i], epi,
                                          sc.scales[i], sc.tag);
                    cudaFree(d_y0[i]);
                    cudaFree(d_y1[i]);
                }
            }
        }

        for (int i = 0; i < sc.nseg; ++i) {
            cudaFree(d_wb[i]);
            cudaFree(d_wc[i]);
            cudaFree(d_ws[i]);
        }
        cudaFree(d_x);
        cudaFree(d_act);
    }

    q8::q8_tma_bk64_override(-1);
    q8::set_tile_hint(q8::TileHint::Auto);
    std::printf("[PASS] (a2) BK=64 SM90+ TMA q8_planes GEMM (env, aligned/tail, 2/3-seg, Store/Add/BF16, 0-ULP, tma_hw=%d)\n",
                tma_hw ? 1 : 0);
}

// ============================================================================
// Test (b): Zero-extra-VRAM in-place q8_planes repack roundtrip & parity (#2015)
// ============================================================================
void test_inplace_q8_planes_repack(std::mt19937& rng, cudaStream_t st) {
    const int64_t rows = 260, cols = 512, ntok = 131;
    const size_t bytes = q8::q8_planes_bytes(rows, cols);
    if (bytes != static_cast<size_t>(rows * (cols / 32) * 34)) fail("q8_planes_bytes mismatch");

    std::vector<BlockQ8_0> hwb;
    make_q8_0(make_randn(static_cast<size_t>(rows * cols), rng, 0.6f), rows, cols, hwb);
    const auto hx = make_randn(static_cast<size_t>(ntok * cols), rng, 0.7f);

    uint8_t* d_buf = d_alloc<uint8_t>(bytes);
    uint8_t* d_raw_orig = d_alloc<uint8_t>(bytes);
    uint8_t* d_tmp = d_alloc<uint8_t>(bytes);
    uint8_t* d_roundtrip = d_alloc<uint8_t>(bytes);
    ck(cudaMemcpy(d_buf, hwb.data(), bytes, cudaMemcpyHostToDevice), "upload buf");
    ck(cudaMemcpy(d_raw_orig, hwb.data(), bytes, cudaMemcpyHostToDevice), "upload raw");

    // Too-small temp must cleanly return false without corrupting d_buf.
    if (q8::repack_q8_0_to_planes_inplace(d_buf, rows, cols, d_tmp, bytes - 1, st))
        fail("inplace repack should reject undersized temp_buf");

    // In-place repack Q8_0 -> q8_planes using reusable temp buffer.
    if (!q8::repack_q8_0_to_planes_inplace(d_buf, rows, cols, d_tmp, bytes, st))
        fail("inplace repack failed");

    // Roundtrip q8_planes -> Q8_0 must match original bytes 100% identically.
    q8::unpack_planes_to_q8_0(d_buf, rows, cols, d_roundtrip, st);
    ck(cudaStreamSynchronize(st), "sync repack");
    const auto h_rt = d_download(d_roundtrip, bytes);
    if (std::memcmp(h_rt.data(), hwb.data(), bytes) != 0) fail("in-place q8_planes roundtrip byte mismatch");

    // GEMM parity: in-place q8_planes + transpose_scales vs direct raw Q8_0 must be bitwise identical.
    uint16_t* d_scales_t = d_alloc<uint16_t>(q8::scale_plane_bytes(rows, cols) / 2);
    const uint16_t* row_scales = reinterpret_cast<const uint16_t*>(d_buf + rows * cols);
    q8::transpose_scales(row_scales, rows, cols, d_scales_t, st);

    float* d_x = d_upload(hx);
    void* d_act = d_alloc<uint8_t>(q8::act_bytes(ntok, cols));
    q8::quantize_f32(d_x, ntok, cols, cols, d_act, st);
    float* d_y_pln = d_alloc<float>(static_cast<size_t>(ntok * rows));
    float* d_y_raw = d_alloc<float>(static_cast<size_t>(ntok * rows));

    if (!q8::gemm(reinterpret_cast<const int8_t*>(d_buf), d_scales_t, rows, cols, d_act, ntok, d_y_pln, rows,
                  q8::Epilogue::Store, st))
        fail("gemm on in-place q8_planes failed");
    if (!q8::gemm_q8_0(d_raw_orig, rows, cols, d_act, ntok, d_y_raw, rows, q8::Epilogue::Store, st))
        fail("gemm_q8_0 failed");
    ck(cudaStreamSynchronize(st), "sync repack gemm");

    const auto h_pln = d_download(d_y_pln, static_cast<size_t>(ntok * rows));
    const auto h_raw = d_download(d_y_raw, static_cast<size_t>(ntok * rows));
    if (std::memcmp(h_pln.data(), h_raw.data(), h_pln.size() * sizeof(float)) != 0)
        fail("in-place q8_planes GEMM not bitwise equal to direct Q8_0 GEMM");

    cudaFree(d_buf);
    cudaFree(d_raw_orig);
    cudaFree(d_tmp);
    cudaFree(d_roundtrip);
    cudaFree(d_scales_t);
    cudaFree(d_x);
    cudaFree(d_act);
    cudaFree(d_y_pln);
    cudaFree(d_y_raw);
    std::printf("[PASS] (b) In-place q8_planes repack roundtrip & bitwise parity (#2015)\n");
}

// ============================================================================
// Test (b2): q8_planes Decode MMVQ (single & fused 1..3 matrices, ncols=1..20)
// ============================================================================
void test_q8_planes_mmvq_decode(std::mt19937& rng, cudaStream_t st) {
    q8::warm_mmvq();
    const int ncols_list[] = {1, 2, 3, 4, 7, 8, 9, 15, 16, 20};
    const int k = 2048;
    const int n0 = 1024, n1 = 512, n2 = 256;
    const float s0 = 1.0f, s1 = 0.75f, s2 = 1.25f;

    std::vector<BlockQ8_0> wb0, wb1, wb2;
    make_q8_0(make_randn(static_cast<size_t>(n0) * k, rng, 0.5f), n0, k, wb0);
    make_q8_0(make_randn(static_cast<size_t>(n1) * k, rng, 0.5f), n1, k, wb1);
    make_q8_0(make_randn(static_cast<size_t>(n2) * k, rng, 0.5f), n2, k, wb2);

    const size_t b0 = q8::q8_planes_bytes(n0, k);
    const size_t b1 = q8::q8_planes_bytes(n1, k);
    const size_t b2 = q8::q8_planes_bytes(n2, k);
    uint8_t *d_raw0 = d_alloc<uint8_t>(b0), *d_raw1 = d_alloc<uint8_t>(b1), *d_raw2 = d_alloc<uint8_t>(b2);
    uint8_t *d_pln0 = d_alloc<uint8_t>(b0), *d_pln1 = d_alloc<uint8_t>(b1), *d_pln2 = d_alloc<uint8_t>(b2);
    uint8_t* d_tmp = d_alloc<uint8_t>(std::max({b0, b1, b2}));
    ck(cudaMemcpy(d_raw0, wb0.data(), b0, cudaMemcpyHostToDevice), "mmvq raw0");
    ck(cudaMemcpy(d_raw1, wb1.data(), b1, cudaMemcpyHostToDevice), "mmvq raw1");
    ck(cudaMemcpy(d_raw2, wb2.data(), b2, cudaMemcpyHostToDevice), "mmvq raw2");
    ck(cudaMemcpy(d_pln0, wb0.data(), b0, cudaMemcpyHostToDevice), "mmvq pln0");
    ck(cudaMemcpy(d_pln1, wb1.data(), b1, cudaMemcpyHostToDevice), "mmvq pln1");
    ck(cudaMemcpy(d_pln2, wb2.data(), b2, cudaMemcpyHostToDevice), "mmvq pln2");

    if (!q8::repack_q8_0_to_planes_inplace(d_pln0, n0, k, d_tmp, std::max({b0, b1, b2}), st) ||
        !q8::repack_q8_0_to_planes_inplace(d_pln1, n1, k, d_tmp, std::max({b0, b1, b2}), st) ||
        !q8::repack_q8_0_to_planes_inplace(d_pln2, n2, k, d_tmp, std::max({b0, b1, b2}), st)) {
        fail("mmvq decode test: inplace repack failed");
    }

    const int max_c = 20;
    const auto hx = make_randn(static_cast<size_t>(max_c) * k, rng, 0.7f);
    float* d_x = d_upload(hx);
    void* d_xq = d_alloc<uint8_t>(strata::kernels::native_q8_1_bytes(k, 1) * (size_t) max_c + 4096);
    float *d_ref0 = d_alloc<float>(static_cast<size_t>(max_c) * n0);
    float *d_ref1 = d_alloc<float>(static_cast<size_t>(max_c) * n1);
    float *d_ref2 = d_alloc<float>(static_cast<size_t>(max_c) * n2);
    float *d_got0 = d_alloc<float>(static_cast<size_t>(max_c) * n0);
    float *d_got1 = d_alloc<float>(static_cast<size_t>(max_c) * n1);
    float *d_got2 = d_alloc<float>(static_cast<size_t>(max_c) * n2);

    for (int nc : ncols_list) {
        strata::kernels::native_quantize_q8_1(d_x, d_xq, k * nc, 1, st);
        const size_t q8_col_bytes = strata::kernels::native_q8_1_bytes(k, 1);
        for (int off = 0; off < nc; off += 8) {
            const int chunk = std::min(8, nc - off);
            const uint8_t* xq_off = reinterpret_cast<const uint8_t*>(d_xq) + (size_t) off * q8_col_bytes;
            strata::kernels::native_mmvq(8, d_raw0, xq_off, d_ref0 + (size_t) off * n0, k, n0, chunk, st);
            strata::kernels::native_mmvq(8, d_raw1, xq_off, d_ref1 + (size_t) off * n1, k, n1, chunk, st);
            strata::kernels::native_mmvq(8, d_raw2, xq_off, d_ref2 + (size_t) off * n2, k, n2, chunk, st);
        }

        // Single-matrix mmvq (s0 == 1.0f)
        q8::mmvq(d_pln0, d_xq, d_got0, k, n0, nc, st, s0);
        ck(cudaStreamSynchronize(st), "sync mmvq single");
        const auto st_single = compare_vec(d_download(d_got0, static_cast<size_t>(nc) * n0),
                                           d_download(d_ref0, static_cast<size_t>(nc) * n0));
        const double rel_s = st_single.max_abs / std::max(st_single.max_ref, 1e-6);
        if (st_single.nans || st_single.cosine < 0.999999 || rel_s > 1e-4) {
            std::fprintf(stderr, "FAIL q8::mmvq single nc=%d: cos=%.8f rel=%.3e max=%.3e\n",
                         nc, st_single.cosine, rel_s, st_single.max_abs);
            std::exit(1);
        }

        // Fused 3-matrix mmvq_multi with non-unit scales
        const q8::DecodeMat mats[3] = {
            {d_pln0, d_got0, n0, s0},
            {d_pln1, d_got1, n1, s1},
            {d_pln2, d_got2, n2, s2},
        };
        q8::mmvq_multi(mats, 3, d_xq, k, nc, st);
        ck(cudaStreamSynchronize(st), "sync mmvq multi");

        auto check_scaled = [&](const float* d_g, const float* d_r, int n_out, float sc, int idx) {
            const auto hg = d_download(d_g, static_cast<size_t>(nc) * n_out);
            auto hr = d_download(d_r, static_cast<size_t>(nc) * n_out);
            if (sc != 1.0f) for (float& v : hr) v *= sc;
            const auto st_m = compare_vec(hg, hr);
            const double rel_m = st_m.max_abs / std::max(st_m.max_ref, 1e-6);
            if (st_m.nans || st_m.cosine < 0.999999 || rel_m > 1e-4) {
                std::fprintf(stderr, "FAIL q8::mmvq_multi[%d] nc=%d: cos=%.8f rel=%.3e max=%.3e\n",
                             idx, nc, st_m.cosine, rel_m, st_m.max_abs);
                std::exit(1);
            }
        };
        check_scaled(d_got0, d_ref0, n0, s0, 0);
        check_scaled(d_got1, d_ref1, n1, s1, 1);
        check_scaled(d_got2, d_ref2, n2, s2, 2);
    }

    // Verify 4-chain bitwise parity across DP4A (ncols=1,4) and TC (ncols=5,8,16) paths AND K=512 (sh_down shape).
    {
        strata::kernels::native_quantize_q8_1(d_x, d_xq, k * 16, 1, st);
        q8::mmvq(d_pln0, d_xq, d_got0, k, n0, 1, st, 1.0f);
        ck(cudaStreamSynchronize(st), "sync mmvq bit1");
        const auto h1 = d_download(d_got0, static_cast<size_t>(n0));
        for (int nc : {4, 5, 8, 16}) {
            q8::mmvq(d_pln0, d_xq, d_got0, k, n0, nc, st, 1.0f);
            ck(cudaStreamSynchronize(st), "sync mmvq bitN");
            const auto hn = d_download(d_got0, static_cast<size_t>(n0));  // col 0
            if (std::memcmp(h1.data(), hn.data(), h1.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL q8::mmvq bitwise 4-chain parity: nc=1 != nc=%d col0\n", nc);
                std::exit(1);
            }
        }
        // K=512, N=2048 (Qwen4 shared expert down projection shape)
        const int ks = 512, ns = 2048;
        std::vector<BlockQ8_0> wbs;
        make_q8_0(make_randn(static_cast<size_t>(ns) * ks, rng, 0.5f), ns, ks, wbs);
        const size_t bs = q8::q8_planes_bytes(ns, ks);
        uint8_t* d_rs = d_alloc<uint8_t>(bs);
        uint8_t* d_ps = d_alloc<uint8_t>(bs);
        uint8_t* d_ts = d_alloc<uint8_t>(bs);
        ck(cudaMemcpy(d_rs, wbs.data(), bs, cudaMemcpyHostToDevice), "mmvq sh_down raw");
        ck(cudaMemcpy(d_ps, wbs.data(), bs, cudaMemcpyHostToDevice), "mmvq sh_down pln");
        if (!q8::repack_q8_0_to_planes_inplace(d_ps, ns, ks, d_ts, bs, st)) fail("sh_down inplace repack failed");
        float* d_yref = d_alloc<float>(static_cast<size_t>(ns) * 8);
        float* d_ygot = d_alloc<float>(static_cast<size_t>(ns) * 8);
        for (int nc : {1, 4, 8}) {
            strata::kernels::native_quantize_q8_1(d_x, d_xq, ks * nc, 1, st);
            strata::kernels::native_mmvq(8, d_rs, d_xq, d_yref, ks, ns, nc, st);
            q8::mmvq(d_ps, d_xq, d_ygot, ks, ns, nc, st, 1.0f);
            ck(cudaStreamSynchronize(st), "sync sh_down");
            const auto st_s = compare_vec(d_download(d_ygot, static_cast<size_t>(ns) * nc),
                                          d_download(d_yref, static_cast<size_t>(ns) * nc));
            const double rel_sh = st_s.max_abs / std::max(st_s.max_ref, 1e-6);
            if (st_s.nans || st_s.cosine < 0.999999 || rel_sh > 1e-4) {
                std::fprintf(stderr, "FAIL q8::mmvq K=512 N=2048 nc=%d: cos=%.8f rel=%.3e\n", nc, st_s.cosine, rel_sh);
                std::exit(1);
            }
        }
        cudaFree(d_rs); cudaFree(d_ps); cudaFree(d_ts); cudaFree(d_yref); cudaFree(d_ygot);
    }

    cudaFree(d_raw0); cudaFree(d_raw1); cudaFree(d_raw2);
    cudaFree(d_pln0); cudaFree(d_pln1); cudaFree(d_pln2);
    cudaFree(d_tmp); cudaFree(d_x); cudaFree(d_xq);
    cudaFree(d_ref0); cudaFree(d_ref1); cudaFree(d_ref2);
    cudaFree(d_got0); cudaFree(d_got1); cudaFree(d_got2);
    std::printf("[PASS] (b2) q8_planes decode MMVQ (single & 3-mat fused, ncols=1..20, 4-chain bitwise & K=512)\n");
}

// ============================================================================
// Test (d): QSA Prompt Block-Union (ULIMIT=2048) vs per-query warp TC across
//           FP16, Q8_0, NVFP4, including overflow > ULIMIT fallback (#1964)
// ============================================================================
void test_qsa_prompt_union(std::mt19937& rng, cudaStream_t st) {
    constexpr int dim = 256;
    constexpr int n_head = 16;
    constexpr int n_kv = 2;
    constexpr int width = n_kv * dim;
    constexpr int kv_rows = 4096;
    constexpr int rows = 35;  // non-multiple of 8 -> 5 tiles
    constexpr int sel_cap = 2051;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));

    const auto h_kf = make_randn(static_cast<size_t>(kv_rows * width), rng, 0.7f);
    const auto h_vf = make_randn(static_cast<size_t>(kv_rows * width), rng, 0.7f);
    float* d_kf = d_upload(h_kf);
    float* d_vf = d_upload(h_vf);

    // FP16 KV
    uint16_t* d_k16 = d_alloc<uint16_t>(static_cast<size_t>(kv_rows * width));
    uint16_t* d_v16 = d_alloc<uint16_t>(static_cast<size_t>(kv_rows * width));
    store_f16(d_kf, d_k16, width, 0, kv_rows, st);
    store_f16(d_vf, d_v16, width, 0, kv_rows, st);

    // Q8_0 KV (strided rs = 2 * width to exercise Kvq8::rs)
    const size_t rs_q8 = static_cast<size_t>(2 * width);
    int8_t* d_kq8_c = d_alloc<int8_t>(static_cast<size_t>(kv_rows * rs_q8));
    uint16_t* d_kq8_s = d_alloc<uint16_t>(static_cast<size_t>(kv_rows * (rs_q8 / 32)));
    int8_t* d_vq8_c = d_alloc<int8_t>(static_cast<size_t>(kv_rows * rs_q8));
    uint16_t* d_vq8_s = d_alloc<uint16_t>(static_cast<size_t>(kv_rows * (rs_q8 / 32)));
    store_q8(d_kf, d_kq8_c, d_kq8_s, width, 0, kv_rows, st, rs_q8);
    store_q8(d_vf, d_vq8_c, d_vq8_s, width, 0, kv_rows, st, rs_q8);
    const Kvq8 kq8{d_kq8_c, d_kq8_s, rs_q8, 0};
    const Kvq8 vq8{d_vq8_c, d_vq8_s, rs_q8, 0};

    // Unrotated NVFP4-G16 KV
    const size_t nv4_row_b = kv_nvfp4_bytes_per_row(n_kv, dim);
    uint8_t* d_k4 = d_alloc<uint8_t>(static_cast<size_t>(kv_rows * nv4_row_b));
    uint8_t* d_v4 = d_alloc<uint8_t>(static_cast<size_t>(kv_rows * nv4_row_b));
    q4_kv_store_nvfp4(d_kf, d_vf, d_k4, d_v4, n_kv, dim, 0, kv_rows, st, 0);

    // Build realistic overlapping 4-cell block selections for rows:
    //  - Tile 0 (q 0..7): shared ~256 blocks (union ~320 blocks <= cap)
    //  - Tile 1 (q 8..15): disjoint blocks per query (~100 unique blocks/q -> union ~800 blocks -> overflows cap=200!)
    //  - Tile 2 (q 16..23): empty queries mixed with partial-block tails (tests sel_count==0 + incomplete 4-cell tail)
    //  - Tile 3..4 (q 24..34): dense 512 blocks + tail (2051 cells, realistic Qwen4 top_k=2048!)
    std::vector<int32_t> h_ids(static_cast<size_t>(rows * sel_cap), 0);
    std::vector<int32_t> h_cnt(rows, 0);
    for (int q = 0; q < rows; ++q) {
        std::vector<int32_t> cells;
        if (q < 8) {
            for (int b = 0; b < 60; ++b)
                for (int j = 0; j < 4; ++j) cells.push_back((b * 3 + (q & 3)) * 4 + j);
            cells.push_back(4000 + (q % 3));
        } else if (q < 16) {
            const int base_b = (q - 8) * 40;
            for (int b = 0; b < 40; ++b)
                for (int j = 0; j < 4; ++j) cells.push_back((base_b + b) * 4 + j);
        } else if (q < 24) {
            if (q == 16 || q == 20) {
                // empty query (sel_count == 0)
            } else {
                for (int b = 0; b < 12; ++b)
                    for (int j = 0; j < 4; ++j) cells.push_back((b * 2) * 4 + j);
                cells.push_back(2001);
            }
        } else {
            for (int b = 0; b < 512; ++b)
                for (int j = 0; j < 4; ++j) cells.push_back((b + (q - 24)) * 4 + j);
            for (int j = 0; j < 3; ++j) cells.push_back(4090 + j);
        }
        std::sort(cells.begin(), cells.end());
        cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
        if (static_cast<int>(cells.size()) > sel_cap) cells.resize(sel_cap);
        h_cnt[q] = static_cast<int32_t>(cells.size());
        std::memcpy(h_ids.data() + static_cast<size_t>(q) * sel_cap, cells.data(), cells.size() * sizeof(int32_t));
    }

    const auto h_q = make_randn(static_cast<size_t>(rows * n_head * dim), rng, 0.8f);
    const auto h_qg = make_randn(static_cast<size_t>(rows * n_head * 2 * dim), rng, 0.7f);
    float* d_q = d_upload(h_q);
    float* d_qg = d_upload(h_qg);
    int32_t* d_ids = d_upload(h_ids);
    int32_t* d_cnt = d_upload(h_cnt);

    const size_t part_floats = 8ull << 20;  // 32 MiB scratch
    float* d_part = d_alloc<float>(part_floats);
    const size_t out_n = static_cast<size_t>(rows * n_head * dim);
    const size_t q8_b = static_cast<size_t>(rows) * strata::kernels::native_q8_1_bytes(n_head * dim);
    float* d_out_ref = d_alloc<float>(out_n);
    float* d_out_u = d_alloc<float>(out_n);
    uint8_t* d_q8_ref = d_alloc<uint8_t>(q8_b);
    uint8_t* d_q8_u = d_alloc<uint8_t>(q8_b);

    q4_qsa_v3_override(1);
    const char* names[3] = {"FP16", "Q8_0", "NVFP4"};
    const int caps[2] = {2048, 200};  // 2048 = normal union; 200 = forces Tile 1 & 3..4 overflow fallback!

    for (int kv = 0; kv < 3; ++kv) {
        for (int cap_lim : caps) {
            for (int ep = 0; ep < 3; ++ep) {
                // ep=0: unfused out; ep=1: fused gate out; ep=2: fused gate + Q8_1 (out=nullptr)
                const float* qg_ptr = (ep > 0) ? d_qg : nullptr;
                void* q8_ref_ptr = (ep == 2) ? d_q8_ref : nullptr;
                void* q8_u_ptr = (ep == 2) ? d_q8_u : nullptr;
                float* out_ref_ptr = (ep == 2) ? nullptr : d_out_ref;
                float* out_u_ptr = (ep == 2) ? nullptr : d_out_u;

                ck(cudaMemsetAsync(d_out_ref, 0x5a, out_n * sizeof(float), st), "memset ref");
                ck(cudaMemsetAsync(d_out_u, 0x5a, out_n * sizeof(float), st), "memset u");
                ck(cudaMemsetAsync(d_q8_ref, 0x5a, q8_b, st), "memset q8 ref");
                ck(cudaMemsetAsync(d_q8_u, 0x5a, q8_b, st), "memset q8 u");

                auto run_v3 = [&](float* out_p, void* q8_p) {
                    const bool ok = (kv == 0)
                        ? q4_qsa_attend_v3(d_q, d_k16, d_v16, Kvq8{}, Kvq8{}, nullptr, nullptr, d_ids, sel_cap, d_cnt,
                                           out_p, d_part, part_floats, dim, n_head, n_kv, rows, scale, 0, st, qg_ptr, q8_p)
                        : (kv == 1)
                        ? q4_qsa_attend_v3(d_q, nullptr, nullptr, kq8, vq8, nullptr, nullptr, d_ids, sel_cap, d_cnt,
                                           out_p, d_part, part_floats, dim, n_head, n_kv, rows, scale, 0, st, qg_ptr, q8_p)
                        : q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, d_k4, d_v4, d_ids, sel_cap, d_cnt,
                                           out_p, d_part, part_floats, dim, n_head, n_kv, rows, scale, 0, st, qg_ptr, q8_p);
                    if (!ok) fail("q4_qsa_attend_v3 returned false");
                };

                q4_qsa_union_override(0);
                run_v3(out_ref_ptr, q8_ref_ptr);

                q4_qsa_union_override(1);
                q4_qsa_union_set_cap(cap_lim);
                run_v3(out_u_ptr, q8_u_ptr);
                ck(cudaStreamSynchronize(st), "sync qsa union");

                std::vector<float> got, ref;
                if (ep < 2) {
                    got = d_download(d_out_u, out_n);
                    ref = d_download(d_out_ref, out_n);
                } else {
                    got = dequant_q8_1_bytes(d_download(d_q8_u, q8_b), out_n);
                    ref = dequant_q8_1_bytes(d_download(d_q8_ref, q8_b), out_n);
                }
                const auto s = compare_vec(got, ref);
                const double tol = (ep == 2) ? 2.5e-2 : 3e-3;
                if (s.nans > 0 || s.cosine < 0.9999 || s.max_abs > tol) {
                    std::fprintf(stderr, "FAIL QSA Union (%s cap=%d ep=%d): nans=%d cos=%.7f max_abs=%.4e\n",
                                 names[kv], cap_lim, ep, s.nans, s.cosine, s.max_abs);
                    std::exit(1);
                }
            }
        }
    }

    q4_qsa_union_set_cap(0);
    q4_qsa_union_override(-1);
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
    cudaFree(d_q);
    cudaFree(d_qg);
    cudaFree(d_ids);
    cudaFree(d_cnt);
    cudaFree(d_part);
    cudaFree(d_out_ref);
    cudaFree(d_out_u);
    cudaFree(d_q8_ref);
    cudaFree(d_q8_u);
    std::printf("[PASS] (d) QSA Prompt Block-Union (FP16/Q8_0/NVFP4, fused gate+Q8_1, overflow fallback)\n");
}

// ============================================================================
// Test (e): INT8 KV Finite-Scale Guard (#1999) — write clamp & read 0-NaN guard
// ============================================================================
void test_kv_q8_finite_scale_guard(std::mt19937& rng, cudaStream_t st) {
    constexpr int n_head = 16, n_kv = 2, dim = 256, width = n_kv * dim;
    constexpr int kv_rows = 32;

    // Part 1: Extreme outliers (1e8, -1e8, +inf, -inf, NaN) mixed with zeros and normal values.
    std::vector<float> hx(static_cast<size_t>(kv_rows * width), 0.0f);
    for (int r = 0; r < kv_rows; ++r) {
        for (int c = 0; c < width; ++c) hx[static_cast<size_t>(r * width + c)] = randn(rng, 0.5f);
    }
    // Row 0 block 0: 1e8 outlier + zeros
    for (int j = 0; j < 32; ++j) hx[j] = 0.0f;
    hx[0] = 1.0e8f;
    hx[1] = -1.0e8f;
    // Row 1 block 0: +inf / -inf + zeros
    for (int j = 0; j < 32; ++j) hx[width + j] = 0.0f;
    hx[width + 0] = std::numeric_limits<float>::infinity();
    hx[width + 5] = -std::numeric_limits<float>::infinity();
    // Row 2 block 0: NaN + finite
    hx[2 * width + 0] = std::numeric_limits<float>::quiet_NaN();
    hx[2 * width + 1] = 2.5f;
    // Row 3 block 0: exact FP16-max boundary (65504.0f)
    for (int j = 0; j < 32; ++j) hx[3 * width + j] = 0.0f;
    hx[3 * width + 0] = 65504.0f;
    hx[3 * width + 1] = -65504.0f;

    float* d_x = d_upload(hx);
    int8_t* d_c = d_alloc<int8_t>(static_cast<size_t>(kv_rows * width));
    uint16_t* d_s = d_alloc<uint16_t>(static_cast<size_t>(kv_rows * (width / 32)));
    int8_t* d_c_i8 = d_alloc<int8_t>(static_cast<size_t>(kv_rows * width));
    uint16_t* d_s_i8 = d_alloc<uint16_t>(static_cast<size_t>(kv_rows * (width / 32)));
    uint16_t* d_f16 = d_alloc<uint16_t>(static_cast<size_t>(kv_rows * width));

    store_q8(d_x, d_c, d_s, width, 0, kv_rows, st);
    store_int8(d_x, d_c_i8, d_s_i8, n_kv, dim, 0, kv_rows, st);
    dequant_int8_to_f16(d_c_i8, d_s_i8, d_f16, static_cast<int64_t>(kv_rows) * (width / 32), st);
    ck(cudaStreamSynchronize(st), "sync #1999 write");

    auto check_finite_scales = [](const std::vector<uint16_t>& sc, const char* tag) {
        for (size_t i = 0; i < sc.size(); ++i) {
            if ((sc[i] & 0x7c00u) == 0x7c00u) {
                std::fprintf(stderr, "FAIL #1999 (%s): non-finite scale 0x%04x at %zu\n", tag, sc[i], i);
                std::exit(1);
            }
            const float f = __half2float(__ushort_as_half(sc[i]));
            if (!std::isfinite(f) || f > 515.5f) {
                std::fprintf(stderr, "FAIL #1999 (%s): scale %.3f exceeds 515.5 at %zu\n", tag, f, i);
                std::exit(1);
            }
        }
    };
    check_finite_scales(d_download(d_s, static_cast<size_t>(kv_rows * (width / 32))), "store_q8");
    check_finite_scales(d_download(d_s_i8, static_cast<size_t>(kv_rows * (width / 32))), "store_int8");

    const auto h_f16 = d_download(d_f16, static_cast<size_t>(kv_rows * width));
    for (size_t i = 0; i < h_f16.size(); ++i) {
        if ((h_f16[i] & 0x7c00u) == 0x7c00u) {
            std::fprintf(stderr, "FAIL #1999 dequant_int8_to_f16: non-finite half 0x%04x at %zu\n", h_f16[i], i);
            std::exit(1);
        }
    }

    // Part 2: Inject corrupted non-finite scales (+inf = 0x7c00, -inf = 0xfc00, NaN = 0x7e00) with code=0
    // and verify ALL Q8 KV read paths (dequant_int8_to_f16, attend, QSA prompt warp, QSA prompt union,
    // verify_attn, attn_chunk_v2) produce 0 NaN and 0 inf!
    std::vector<uint16_t> h_corrupt_s = d_download(d_s, static_cast<size_t>(kv_rows * (width / 32)));
    std::vector<int8_t> h_corrupt_c = d_download(d_c, static_cast<size_t>(kv_rows * width));
    for (int j = 0; j < 32; ++j) h_corrupt_c[j] = 0;
    h_corrupt_s[0] = 0x7c00u;  // +inf scale with 0 codes -> 0 * inf = NaN if unguarded!
    h_corrupt_s[1] = 0xfc00u;  // -inf scale
    h_corrupt_s[2] = 0x7e00u;  // NaN scale
    ck(cudaMemcpy(d_c, h_corrupt_c.data(), h_corrupt_c.size(), cudaMemcpyHostToDevice), "upload corrupt c");
    ck(cudaMemcpy(d_s, h_corrupt_s.data(), h_corrupt_s.size() * 2, cudaMemcpyHostToDevice), "upload corrupt s");

    dequant_int8_to_f16(d_c, d_s, d_f16, static_cast<int64_t>(kv_rows) * (width / 32), st);
    ck(cudaStreamSynchronize(st), "sync corrupt dequant");
    for (uint16_t b : d_download(d_f16, static_cast<size_t>(kv_rows * width))) {
        if ((b & 0x7c00u) == 0x7c00u) fail("#1999 corrupt-scale dequant_int8_to_f16 produced NaN/inf");
    }

    const int nq = 24;
    const auto h_q = make_randn(static_cast<size_t>(nq * n_head * dim), rng, 0.5f);
    float* d_q = d_upload(h_q);
    float* d_out = d_alloc<float>(static_cast<size_t>(nq * n_head * dim));
    float* d_part = d_alloc<float>(4ull << 20);
    std::vector<int32_t> h_ids(static_cast<size_t>(nq * kv_rows));
    std::vector<int32_t> h_cnt(nq, kv_rows);
    for (int r = 0; r < nq; ++r)
        for (int c = 0; c < kv_rows; ++c) h_ids[static_cast<size_t>(r * kv_rows + c)] = c;
    int32_t* d_ids = d_upload(h_ids);
    int32_t* d_cnt = d_upload(h_cnt);
    const Kvq8 kq{d_c, d_s, static_cast<size_t>(width), 0};
    const float sc = 1.0f / std::sqrt(static_cast<float>(dim));

    auto check_out_finite = [&](int rows_chk, const char* tag) {
        ck(cudaStreamSynchronize(st), tag);
        const auto ho = d_download(d_out, static_cast<size_t>(rows_chk * n_head * dim));
        for (float v : ho) {
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "FAIL #1999 corrupt-scale %s produced non-finite output\n", tag);
                std::exit(1);
            }
        }
    };

    q4_qsa_v3_override(1);
    // 1) verify_attn (rows=4 <= 16)
    if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, kq, kq, nullptr, nullptr, d_ids, kv_rows, d_cnt, d_out, d_part,
                          4ull << 20, dim, n_head, n_kv, 4, sc, 0, st))
        fail("#1999 verify_attn launch");
    check_out_finite(4, "verify_attn");

    // 2) attn_chunk_v2 (mode=2, rows=4 <= 16)
    q4_qsa_v3_override(2);
    if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, kq, kq, nullptr, nullptr, d_ids, kv_rows, d_cnt, d_out, d_part,
                          4ull << 20, dim, n_head, n_kv, 4, sc, 0, st))
        fail("#1999 attn_chunk_v2 launch");
    check_out_finite(4, "attn_chunk_v2");

    // 3) prompt_attn_warp_kernel (rows=24 > 16, union=0)
    q4_qsa_v3_override(1);
    q4_qsa_union_override(0);
    if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, kq, kq, nullptr, nullptr, d_ids, kv_rows, d_cnt, d_out, d_part,
                          4ull << 20, dim, n_head, n_kv, nq, sc, 0, st))
        fail("#1999 prompt_warp launch");
    check_out_finite(nq, "prompt_warp");

    // 4) q4_qsa_prompt_union_kernel (rows=24 > 16, union=1)
    q4_qsa_union_override(1);
    if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, kq, kq, nullptr, nullptr, d_ids, kv_rows, d_cnt, d_out, d_part,
                          4ull << 20, dim, n_head, n_kv, nq, sc, 0, st))
        fail("#1999 prompt_union launch");
    check_out_finite(nq, "prompt_union");

    // 5) kernels.cu attend() over Kvq8
    attend(d_q, nullptr, nullptr, kv_rows - 1, 1, d_part, 1, d_out, dim, n_head, n_kv, sc, st,
           0, 0, false, nullptr, 0, 0, kq, kq, nullptr, 4ull << 20);
    check_out_finite(1, "kernels::attend Kvq8");

    q4_qsa_union_override(-1);
    q4_qsa_v3_override(-1);

    cudaFree(d_x);
    cudaFree(d_c);
    cudaFree(d_s);
    cudaFree(d_c_i8);
    cudaFree(d_s_i8);
    cudaFree(d_f16);
    cudaFree(d_q);
    cudaFree(d_out);
    cudaFree(d_part);
    cudaFree(d_ids);
    cudaFree(d_cnt);
    std::printf("[PASS] (e) INT8 KV Finite-Scale Guard (#1999: outlier clamp + corrupt inf/NaN read 0-NaN)\n");
}

// ============================================================================
// Test (f): Fused GR Norm -> direct q8_planes activation quant + DenseTc::mul_q8_prepared
//           (bit-exact vs quantize_f32, xn==nullptr parity, 256 / 260 q8_planes & 4 Q8_0 with OOB canaries)
// ============================================================================
void test_gr_norm_rs_q8_planes_and_prepared(std::mt19937& rng, cudaStream_t st) {
    constexpr int kEmbd = 2048;
    constexpr int kHc = 4;
    constexpr int kCols = kEmbd * kHc;  // 8192
    constexpr float kEps = 1e-6f;
    constexpr float kCanary = -123456.25f;
    constexpr size_t kCanaryCount = 64;

    // 1) Kernel parity across non-tile-multiple (32, 130) and tile-multiple (256) row counts,
    //    both block_out == nullptr and block_out != nullptr, including an all-zero row.
    for (int rows : {32, 130, 256}) {
        auto h_r0 = make_randn(static_cast<size_t>(rows) * kCols, rng, 1.3f);
        // Zero out row 0 stream 2 to verify amax == 0 handling matches quantize_f32 bit-for-bit.
        std::fill(h_r0.begin() + 2 * kEmbd, h_r0.begin() + 3 * kEmbd, 0.0f);
        auto h_bo = make_randn(static_cast<size_t>(rows) * kEmbd, rng, 0.9f);
        std::fill(h_bo.begin(), h_bo.begin() + kEmbd, 0.0f);
        auto h_pinj = make_randn(static_cast<size_t>(rows) * kHc, rng, 1.5f);
        auto h_wn = make_randn(kCols, rng, 1.1f);

        const size_t act_b = q8::act_bytes(rows, kCols);
        float* d_r_got = d_alloc<float>(h_r0.size());
        float* d_r_null = d_alloc<float>(h_r0.size());
        float* d_r_stock = d_alloc<float>(h_r0.size());
        float* d_bo = d_upload(h_bo);
        float* d_pinj = d_upload(h_pinj);
        float* d_wn = d_upload(h_wn);
        float* d_xn_got = d_alloc<float>(h_r0.size());
        float* d_xn_stock = d_alloc<float>(h_r0.size());
        float* d_rs_got = d_alloc<float>(static_cast<size_t>(rows) * kHc);
        float* d_rs_null = d_alloc<float>(static_cast<size_t>(rows) * kHc);
        float* d_rs_stock = d_alloc<float>(static_cast<size_t>(rows) * kHc);
        uint8_t* d_act_got = d_alloc<uint8_t>(act_b);
        uint8_t* d_act_null = d_alloc<uint8_t>(act_b);
        uint8_t* d_act_ref = d_alloc<uint8_t>(act_b);

        for (int write_prev = 0; write_prev < 2; ++write_prev) {
            ck(cudaMemcpy(d_r_got, h_r0.data(), h_r0.size() * sizeof(float), cudaMemcpyHostToDevice), "r_got");
            ck(cudaMemcpy(d_r_null, h_r0.data(), h_r0.size() * sizeof(float), cudaMemcpyHostToDevice), "r_null");
            ck(cudaMemcpy(d_r_stock, h_r0.data(), h_r0.size() * sizeof(float), cudaMemcpyHostToDevice), "r_stock");
            // Poison activation buffers so any unzeroed scale tail [rows..act_scale_ld(rows)) fails immediately.
            ck(cudaMemsetAsync(d_act_got, 0xA5, act_b, st), "poison got");
            ck(cudaMemsetAsync(d_act_null, 0x5A, act_b, st), "poison null");
            ck(cudaMemsetAsync(d_act_ref, 0xC3, act_b, st), "poison ref");

            const float* bo = write_prev ? d_bo : nullptr;
            const float* pinj = write_prev ? d_pinj : nullptr;

            q4_gr_norm_rs_q8_planes(d_r_got, bo, pinj, d_wn, d_rs_got, d_xn_got, d_act_got,
                                    kEmbd, kHc, rows, kEps, st);
            q8::quantize_f32(d_xn_got, rows, kCols, kCols, d_act_ref, st);
            q4_gr_norm_rs_q8_planes(d_r_null, bo, pinj, d_wn, d_rs_null, nullptr, d_act_null,
                                    kEmbd, kHc, rows, kEps, st);
            q4_gr_norm_rs_quant(d_r_stock, bo, pinj, d_wn, d_rs_stock, d_xn_stock, nullptr,
                                kEmbd, kHc, rows, kEps, st);
            ck(cudaStreamSynchronize(st), "gr_norm_rs_q8_planes sync");

            const auto act_got = d_download(d_act_got, act_b);
            const auto act_null = d_download(d_act_null, act_b);
            const auto act_ref = d_download(d_act_ref, act_b);
            if (std::memcmp(act_got.data(), act_ref.data(), act_b) != 0) {
                std::fprintf(stderr, "FAIL gr_norm_rs_q8_planes q8_act != quantize_f32(xn_got) (rows=%d write=%d)\n",
                             rows, write_prev);
                std::exit(1);
            }
            if (std::memcmp(act_null.data(), act_got.data(), act_b) != 0) {
                std::fprintf(stderr, "FAIL gr_norm_rs_q8_planes(xn=nullptr) q8_act mismatch (rows=%d write=%d)\n",
                             rows, write_prev);
                std::exit(1);
            }

            const auto r_got = d_download(d_r_got, h_r0.size());
            const auto r_null = d_download(d_r_null, h_r0.size());
            const auto r_stock = d_download(d_r_stock, h_r0.size());
            if (std::memcmp(r_null.data(), r_got.data(), h_r0.size() * sizeof(float)) != 0 ||
                std::memcmp(r_got.data(), r_stock.data(), h_r0.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL gr_norm_rs_q8_planes r_io mismatch (rows=%d write=%d)\n", rows, write_prev);
                std::exit(1);
            }

            const auto rs_got = d_download(d_rs_got, static_cast<size_t>(rows) * kHc);
            const auto rs_null = d_download(d_rs_null, static_cast<size_t>(rows) * kHc);
            const auto rs_stock = d_download(d_rs_stock, static_cast<size_t>(rows) * kHc);
            if (std::memcmp(rs_null.data(), rs_got.data(), rs_got.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL gr_norm_rs_q8_planes(xn=nullptr) rs mismatch (rows=%d write=%d)\n",
                             rows, write_prev);
                std::exit(1);
            }
            const DiffStats rs_diff = compare_vec(rs_got, rs_stock);
            if (rs_diff.nans != 0 || rs_diff.max_abs > 1e-5) {
                std::fprintf(stderr, "FAIL gr_norm_rs_q8_planes rs vs stock (rows=%d write=%d): max_abs=%.3e nans=%d\n",
                             rows, write_prev, rs_diff.max_abs, rs_diff.nans);
                std::exit(1);
            }
            const auto xn_got = d_download(d_xn_got, h_r0.size());
            const auto xn_stock = d_download(d_xn_stock, h_r0.size());
            const DiffStats xn_diff = compare_vec(xn_got, xn_stock);
            if (xn_diff.nans != 0 || xn_diff.max_abs > 1e-5) {
                std::fprintf(stderr, "FAIL gr_norm_rs_q8_planes xn vs stock (rows=%d write=%d): max_abs=%.3e nans=%d\n",
                             rows, write_prev, xn_diff.max_abs, xn_diff.nans);
                std::exit(1);
            }
        }

        cudaFree(d_r_got);
        cudaFree(d_r_null);
        cudaFree(d_r_stock);
        cudaFree(d_bo);
        cudaFree(d_pinj);
        cudaFree(d_wn);
        cudaFree(d_xn_got);
        cudaFree(d_xn_stock);
        cudaFree(d_rs_got);
        cudaFree(d_rs_null);
        cudaFree(d_rs_stock);
        cudaFree(d_act_got);
        cudaFree(d_act_null);
        cudaFree(d_act_ref);
    }

    // 2) End-to-end DenseTc::prepare_q8_act + q4_gr_norm_rs_q8_planes(xn=nullptr) + DenseTc::mul_q8_prepared
    //    for kTypeQ8Planes [256, 8192], kTypeQ8Planes [260, 8192] (repacked in-place), and Q8_0 [4, 8192],
    //    with leading & trailing OOB sentinel canaries.
    q8::q8_tc_override(1);
    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) fail("cublasCreate");
    cublasSetStream(blas, st);
    DenseTc tc(/*keep_scratch=*/false);
    const int rows = 130;
    auto h_r0 = make_randn(static_cast<size_t>(rows) * kCols, rng, 1.1f);
    auto h_bo = make_randn(static_cast<size_t>(rows) * kEmbd, rng, 0.7f);
    auto h_pinj = make_randn(static_cast<size_t>(rows) * kHc, rng, 1.2f);
    auto h_wn = make_randn(kCols, rng, 1.0f);

    std::vector<BlockQ8_0> wb_256, wb_260, wb_4;
    make_q8_0(make_randn(static_cast<size_t>(256) * kCols, rng, 0.4f), 256, kCols, wb_256);
    make_q8_0(make_randn(static_cast<size_t>(260) * kCols, rng, 0.4f), 260, kCols, wb_260);
    make_q8_0(make_randn(static_cast<size_t>(4) * kCols, rng, 0.4f), 4, kCols, wb_4);

    const size_t bytes_256 = q8::q8_planes_bytes(256, kCols);
    const size_t bytes_260 = q8::q8_planes_bytes(260, kCols);
    const size_t bytes_4 = q8::q8_planes_bytes(4, kCols);
    uint8_t* d_w256_planes = d_alloc<uint8_t>(bytes_256);
    uint8_t* d_w260_raw = d_alloc<uint8_t>(bytes_260);
    uint8_t* d_w260_planes = d_alloc<uint8_t>(bytes_260);
    uint8_t* d_w4_raw = d_alloc<uint8_t>(bytes_4);
    uint8_t* d_tmp = d_alloc<uint8_t>(bytes_260);
    ck(cudaMemcpy(d_w256_planes, wb_256.data(), bytes_256, cudaMemcpyHostToDevice), "w256");
    ck(cudaMemcpy(d_w260_raw, wb_260.data(), bytes_260, cudaMemcpyHostToDevice), "w260 raw");
    ck(cudaMemcpy(d_w260_planes, wb_260.data(), bytes_260, cudaMemcpyHostToDevice), "w260 pln");
    ck(cudaMemcpy(d_w4_raw, wb_4.data(), bytes_4, cudaMemcpyHostToDevice), "w4 raw");

    if (!q8::repack_q8_0_to_planes_inplace(d_w256_planes, 256, kCols, d_tmp, bytes_260, st))
        fail("repack_q8_0_to_planes_inplace(256, 8192)");
    if (!q8::repack_q8_0_to_planes_inplace(d_w260_planes, 260, kCols, d_tmp, bytes_260, st))
        fail("repack_q8_0_to_planes_inplace(260, 8192)");

    float* d_r = d_upload(h_r0);
    float* d_r_stock = d_upload(h_r0);
    float* d_bo = d_upload(h_bo);
    float* d_pinj = d_upload(h_pinj);
    float* d_wn = d_upload(h_wn);
    float* d_rs = d_alloc<float>(static_cast<size_t>(rows) * kHc);
    float* d_rs_stock = d_alloc<float>(static_cast<size_t>(rows) * kHc);
    float* d_xn_stock = d_alloc<float>(h_r0.size());

    auto make_canary_buf = [&](size_t elems) {
        std::vector<float> h(elems + 2 * kCanaryCount, kCanary);
        return d_upload(h);
    };
    auto check_canaries = [&](const float* d_buf, size_t elems, const char* tag) {
        const auto h = d_download(d_buf, elems + 2 * kCanaryCount);
        for (size_t i = 0; i < kCanaryCount; ++i) {
            if (h[i] != kCanary || h[kCanaryCount + elems + i] != kCanary) {
                std::fprintf(stderr, "FAIL OOB canary clobbered in %s (idx=%zu)\n", tag, i);
                std::exit(1);
            }
        }
        return std::vector<float>(h.begin() + kCanaryCount, h.begin() + kCanaryCount + elems);
    };

    float* d_y256_buf = make_canary_buf(static_cast<size_t>(rows) * 256);
    float* d_y260_buf = make_canary_buf(static_cast<size_t>(rows) * 260);
    float* d_y4_buf = make_canary_buf(static_cast<size_t>(rows) * 4);
    float* d_y256_ref = d_alloc<float>(static_cast<size_t>(rows) * 256);
    float* d_y260_ref = d_alloc<float>(static_cast<size_t>(rows) * 260);

    // Stock baseline: q4_gr_norm_rs_quant + DenseTc::mul
    q4_gr_norm_rs_quant(d_r_stock, d_bo, d_pinj, d_wn, d_rs_stock, d_xn_stock, nullptr,
                        kEmbd, kHc, rows, kEps, st);
    if (!tc.mul(nullptr, static_cast<int>(q8::kTypeQ8Planes), d_w256_planes, kCols, 256,
                d_xn_stock, d_y256_ref, rows, st)) {
        fail("DenseTc::mul stock 256 q8_planes");
    }
    if (!tc.mul(blas, 8, d_w260_raw, kCols, 260,
                d_xn_stock, d_y260_ref, rows, st)) {
        fail("DenseTc::mul stock 260 Q8_0");
    }
    ck(cudaStreamSynchronize(st), "stock mul sync");
    const auto h_xn_stock = d_download(d_xn_stock, h_r0.size());
    const auto y256_stock = d_download(d_y256_ref, static_cast<size_t>(rows) * 256);
    const auto y260_stock = d_download(d_y260_ref, static_cast<size_t>(rows) * 260);

    // Fused path: prepare_q8_act -> q4_gr_norm_rs_q8_planes(xn=nullptr) -> 3x mul_q8_prepared sharing q8_act
    void* q8_act = tc.prepare_q8_act(rows, kCols, 260, st);
    if (!q8_act) fail("DenseTc::prepare_q8_act returned nullptr");
    q4_gr_norm_rs_q8_planes(d_r, d_bo, d_pinj, d_wn, d_rs, nullptr, q8_act, kEmbd, kHc, rows, kEps, st);
    if (!tc.mul_q8_prepared(static_cast<int>(q8::kTypeQ8Planes), d_w256_planes, 1.0f, kCols, 256,
                            d_y256_buf + kCanaryCount, rows, st)) {
        fail("DenseTc::mul_q8_prepared(Q8Planes 256x8192)");
    }
    if (!tc.mul_q8_prepared(static_cast<int>(q8::kTypeQ8Planes), d_w260_planes, 1.0f, kCols, 260,
                            d_y260_buf + kCanaryCount, rows, st)) {
        fail("DenseTc::mul_q8_prepared(Q8Planes 260x8192)");
    }
    if (!tc.mul_q8_prepared(8, d_w4_raw, 1.0f, kCols, 4,
                            d_y4_buf + kCanaryCount, rows, st)) {
        fail("DenseTc::mul_q8_prepared(Q8_0 4x8192)");
    }
    // Narrow Q8Planes (n_out < 32) and unaligned Q8Planes must be rejected cleanly without modifying output.
    if (tc.mul_q8_prepared(static_cast<int>(q8::kTypeQ8Planes), d_w4_raw, 1.0f, kCols, 4,
                           d_y4_buf + kCanaryCount, rows, st)) {
        fail("DenseTc::mul_q8_prepared accepted narrow Q8Planes n_out=4");
    }
    if (tc.mul_q8_prepared(static_cast<int>(q8::kTypeQ8Planes), d_w256_planes + 1, 1.0f, kCols, 256,
                           d_y256_buf + kCanaryCount, rows, st)) {
        fail("DenseTc::mul_q8_prepared accepted unaligned Q8Planes weight");
    }
    ck(cudaStreamSynchronize(st), "prepared mul sync");

    const auto y256_got = check_canaries(d_y256_buf, static_cast<size_t>(rows) * 256, "y256");
    const auto y260_got = check_canaries(d_y260_buf, static_cast<size_t>(rows) * 260, "y260");
    const auto y4_got = check_canaries(d_y4_buf, static_cast<size_t>(rows) * 4, "y4");

    std::vector<float> y256_fp64, y260_fp64, y4_fp64;
    ref_w8a8_double(h_xn_stock, rows, kCols, wb_256, 256, y256_fp64, false, 1.0f);
    ref_w8a8_double(h_xn_stock, rows, kCols, wb_260, 260, y260_fp64, false, 1.0f);
    ref_w8a8_double(h_xn_stock, rows, kCols, wb_4, 4, y4_fp64, false, 1.0f);

    const DiffStats d256_stock = compare_vec(y256_got, y256_stock);
    const DiffStats d260_stock = compare_vec(y260_got, y260_stock);
    const DiffStats d256_fp64 = compare_vec(y256_got, y256_fp64);
    const DiffStats d260_fp64 = compare_vec(y260_got, y260_fp64);
    const DiffStats d4_fp64 = compare_vec(y4_got, y4_fp64);

    if (d256_stock.nans != 0 || d256_stock.cosine < 0.99999 || d256_fp64.cosine < 0.99999 ||
        d256_stock.max_abs > 1e-3 * d256_stock.max_ref + 1e-3) {
        std::fprintf(stderr, "FAIL mul_q8_prepared 256: stock(abs=%.3e ref=%.3e cos=%.8f) fp64(abs=%.3e cos=%.8f)\n",
                     d256_stock.max_abs, d256_stock.max_ref, d256_stock.cosine, d256_fp64.max_abs, d256_fp64.cosine);
        std::exit(1);
    }
    if (d260_stock.nans != 0 || d260_stock.cosine < 0.99999 || d260_fp64.cosine < 0.99999 ||
        d260_stock.max_abs > 1e-3 * d260_stock.max_ref + 1e-3) {
        std::fprintf(stderr, "FAIL mul_q8_prepared 260: stock(abs=%.3e ref=%.3e cos=%.8f) fp64(abs=%.3e cos=%.8f)\n",
                     d260_stock.max_abs, d260_stock.max_ref, d260_stock.cosine, d260_fp64.max_abs, d260_fp64.cosine);
        std::exit(1);
    }
    if (d4_fp64.nans != 0 || d4_fp64.cosine < 0.99999 ||
        d4_fp64.max_abs > 1e-3 * d4_fp64.max_ref + 1e-3) {
        std::fprintf(stderr, "FAIL mul_q8_prepared 4: fp64(abs=%.3e ref=%.3e cos=%.8f)\n",
                     d4_fp64.max_abs, d4_fp64.max_ref, d4_fp64.cosine);
        std::exit(1);
    }

    // 3) Decode prefill_q8::mmvq coverage on repacked 256x8192 and 260x8192 q8_planes (n in {1, 4, 9, 16})
    //    against FP32 CPU reference with OOB canaries.
    {
        constexpr int kMaxDecCols = 16;
        const auto h_xd = make_randn(static_cast<size_t>(kMaxDecCols) * kCols, rng, 0.7f);
        float* d_xd = d_upload(h_xd);
        const size_t xq_col_b = strata::kernels::native_q8_1_bytes(kCols, 1);
        uint8_t* d_xd_q8 = d_alloc<uint8_t>(xq_col_b * kMaxDecCols + 4096);
        float* d_dec256_buf = make_canary_buf(static_cast<size_t>(kMaxDecCols) * 256);
        float* d_dec260_buf = make_canary_buf(static_cast<size_t>(kMaxDecCols) * 260);
        q8::warm_mmvq();

        auto ref_mmvq_f32_cpu = [&](const std::vector<uint8_t>& xq_bytes, const std::vector<BlockQ8_0>& wb,
                                    int n_out, int nc) {
            const int nb = kCols / 32;
            std::vector<float> out(static_cast<size_t>(nc) * n_out, 0.0f);
            for (int c = 0; c < nc; ++c) {
                for (int r = 0; r < n_out; ++r) {
                    double acc = 0.0;
                    for (int b = 0; b < nb; ++b) {
                        const uint8_t* xp = xq_bytes.data() + (static_cast<size_t>(c) * nb + b) * 36u;
                        uint16_t xd_bits = 0;
                        std::memcpy(&xd_bits, xp, 2);
                        const float dx = __half2float(__ushort_as_half(xd_bits));
                        const int8_t* xqs = reinterpret_cast<const int8_t*>(xp + 4);
                        const BlockQ8_0& blk = wb[static_cast<size_t>(r) * nb + b];
                        const float dw = __half2float(__ushort_as_half(blk.d));
                        int idot = 0;
                        for (int j = 0; j < 32; ++j) idot += static_cast<int>(xqs[j]) * static_cast<int>(blk.qs[j]);
                        acc += static_cast<double>(idot) * static_cast<double>(dx) * static_cast<double>(dw);
                    }
                    out[static_cast<size_t>(c) * n_out + r] = static_cast<float>(acc);
                }
            }
            return out;
        };

        for (int nc : {1, 4, 9, 16}) {
            const std::vector<float> c256(static_cast<size_t>(nc) * 256 + 2 * kCanaryCount, kCanary);
            const std::vector<float> c260(static_cast<size_t>(nc) * 260 + 2 * kCanaryCount, kCanary);
            ck(cudaMemcpy(d_dec256_buf, c256.data(), c256.size() * sizeof(float), cudaMemcpyHostToDevice), "dec256 c");
            ck(cudaMemcpy(d_dec260_buf, c260.data(), c260.size() * sizeof(float), cudaMemcpyHostToDevice), "dec260 c");

            strata::kernels::native_quantize_q8_1(d_xd, d_xd_q8, kCols * nc, 1, st);
            q8::mmvq(d_w256_planes, d_xd_q8, d_dec256_buf + kCanaryCount, kCols, 256, nc, st, 1.0f);
            q8::mmvq(d_w260_planes, d_xd_q8, d_dec260_buf + kCanaryCount, kCols, 260, nc, st, 1.0f);
            ck(cudaStreamSynchronize(st), "dec mmvq sync");

            const auto xq_bytes = d_download(d_xd_q8, static_cast<size_t>(nc) * (kCols / 32) * 36u);
            const auto got256 = check_canaries(d_dec256_buf, static_cast<size_t>(nc) * 256, "mmvq256");
            const auto got260 = check_canaries(d_dec260_buf, static_cast<size_t>(nc) * 260, "mmvq260");
            const auto ref256 = ref_mmvq_f32_cpu(xq_bytes, wb_256, 256, nc);
            const auto ref260 = ref_mmvq_f32_cpu(xq_bytes, wb_260, 260, nc);
            const DiffStats s256 = compare_vec(got256, ref256);
            const DiffStats s260 = compare_vec(got260, ref260);
            const double rel256 = s256.max_abs / std::max(s256.max_ref, 1e-6);
            const double rel260 = s260.max_abs / std::max(s260.max_ref, 1e-6);
            if (s256.nans != 0 || s256.cosine < 0.999999 || rel256 > 1e-4) {
                std::fprintf(stderr, "FAIL mmvq 256x8192 nc=%d: cos=%.8f rel=%.3e max=%.3e\n",
                             nc, s256.cosine, rel256, s256.max_abs);
                std::exit(1);
            }
            if (s260.nans != 0 || s260.cosine < 0.999999 || rel260 > 1e-4) {
                std::fprintf(stderr, "FAIL mmvq 260x8192 nc=%d: cos=%.8f rel=%.3e max=%.3e\n",
                             nc, s260.cosine, rel260, s260.max_abs);
                std::exit(1);
            }
        }
        cudaFree(d_xd);
        cudaFree(d_xd_q8);
        cudaFree(d_dec256_buf);
        cudaFree(d_dec260_buf);
    }

    tc.release();
    cublasDestroy(blas);
    q8::q8_tc_override(-1);
    cudaFree(d_w256_planes);
    cudaFree(d_w260_raw);
    cudaFree(d_w260_planes);
    cudaFree(d_w4_raw);
    cudaFree(d_tmp);
    cudaFree(d_r);
    cudaFree(d_r_stock);
    cudaFree(d_bo);
    cudaFree(d_pinj);
    cudaFree(d_wn);
    cudaFree(d_rs);
    cudaFree(d_rs_stock);
    cudaFree(d_xn_stock);
    cudaFree(d_y256_buf);
    cudaFree(d_y260_buf);
    cudaFree(d_y4_buf);
    cudaFree(d_y256_ref);
    cudaFree(d_y260_ref);
    std::printf("[PASS] (f) GR Norm -> q8_planes bit-exact + DenseTc::mul_q8_prepared + decode mmvq (256/260 planes & 4 Q8_0, OOB clean)\n");
}

// Test (g): Block-grouped G128/G256 quantize_f32_grp + gemm_grp_segmented (Store/Add/StoreBF16, 1/2 segs, tail rows).
void test_grp_gemm_g128_g256(std::mt19937& rng, cudaStream_t st) {
    // 1. q8_prefill_grp override/env policy (default 32 when unset/0/32).
    q8::q8_prefill_grp_override(0);
    if (q8::q8_prefill_grp() != 32) fail("q8_prefill_grp_override(0) must yield 32");
    q8::q8_prefill_grp_override(32);
    if (q8::q8_prefill_grp() != 32) fail("q8_prefill_grp_override(32) must yield 32");
    q8::q8_prefill_grp_override(128);
    if (q8::q8_prefill_grp() != 128) fail("q8_prefill_grp_override(128) must yield 128");
    q8::q8_prefill_grp_override(256);
    if (q8::q8_prefill_grp() != 256) fail("q8_prefill_grp_override(256) must yield 256");
    q8::q8_prefill_grp_override(-1);

    auto quantize_weight_grp_host = [](const std::vector<float>& wf, int64_t rows, int64_t cols, int gsize,
                                       std::vector<int8_t>& codes_out, std::vector<uint16_t>& sc_t_out) {
        const int64_t ng = cols / gsize;
        const int64_t sc_ld = q8::scale_plane_ld(rows);
        codes_out.assign(static_cast<size_t>(rows * cols), 0);
        sc_t_out.assign(static_cast<size_t>(ng * sc_ld), 0u);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t g = 0; g < ng; ++g) {
                const float* p = &wf[static_cast<size_t>(r * cols + g * gsize)];
                float amax = 0.0f;
                for (int i = 0; i < gsize; ++i) amax = std::max(amax, std::fabs(p[i]));
                const __half dh = __float2half(amax * (1.0f / 127.0f));
                uint16_t dbits = 0;
                std::memcpy(&dbits, &dh, 2);
                const float d = __half2float(dh);
                const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
                sc_t_out[static_cast<size_t>(g * sc_ld + r)] = dbits;
                for (int i = 0; i < gsize; ++i) {
                    const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(p[i] * inv))));
                    codes_out[static_cast<size_t>(r * cols + g * gsize + i)] = static_cast<int8_t>(q);
                }
            }
        }
    };

    auto spot_check_grp_gemm = [&](const std::vector<int8_t>& aq, const std::vector<float>& asc,
                                   int64_t m, int64_t k, int gsize,
                                   const std::vector<int8_t>& wq, const std::vector<uint16_t>& wsc,
                                   int64_t n, int64_t ld,
                                   const std::vector<float>& got_f32, const std::vector<uint16_t>& got_bf16,
                                   const std::vector<float>& init_add, q8::Epilogue epi, float out_scale,
                                   const char* tag) {
        const int64_t ng = k / gsize;
        const int64_t a_sc_ld = q8::act_scale_ld(m);
        const int64_t w_sc_ld = q8::scale_plane_ld(n);
        const int64_t cand_t[] = {0, 1, 7, 15, 63, 127, 128, m / 2, m - 2, m - 1};
        const int64_t cand_r[] = {0, 1, 7, 15, 63, 127, 128, n / 2, n - 2, n - 1};
        std::vector<int64_t> ts, rs;
        for (int64_t t : cand_t) if (t >= 0 && t < m) ts.push_back(t);
        for (int64_t r : cand_r) if (r >= 0 && r < n) rs.push_back(r);
        std::sort(ts.begin(), ts.end());
        ts.erase(std::unique(ts.begin(), ts.end()), ts.end());
        std::sort(rs.begin(), rs.end());
        rs.erase(std::unique(rs.begin(), rs.end()), rs.end());

        double max_abs = 0.0, max_ref = 0.0;
        for (int64_t t : ts) {
            for (int64_t r : rs) {
                double acc = 0.0;
                for (int64_t g = 0; g < ng; ++g) {
                    int idot = 0;
                    for (int i = 0; i < gsize; ++i) {
                        idot += static_cast<int>(aq[static_cast<size_t>(t * k + g * gsize + i)]) *
                                static_cast<int>(wq[static_cast<size_t>(r * k + g * gsize + i)]);
                    }
                    const float sa = asc[static_cast<size_t>(g * a_sc_ld + t)];
                    __half sh;
                    std::memcpy(&sh, &wsc[static_cast<size_t>(g * w_sc_ld + r)], 2);
                    const float sw = __half2float(sh);
                    acc += static_cast<double>(idot) * (static_cast<double>(sa) * static_cast<double>(sw));
                }
                float expected = static_cast<float>(acc * static_cast<double>(out_scale));
                if (epi == q8::Epilogue::Add) expected += init_add[static_cast<size_t>(t * ld + r)];
                float got = 0.0f;
                if (epi == q8::Epilogue::StoreBF16) {
                    expected = __bfloat162float(__float2bfloat16_rn(expected));
                    __nv_bfloat16 gb;
                    std::memcpy(&gb, &got_bf16[static_cast<size_t>(t * ld + r)], 2);
                    got = __bfloat162float(gb);
                } else {
                    got = got_f32[static_cast<size_t>(t * ld + r)];
                }
                if (!std::isfinite(got)) {
                    std::fprintf(stderr, "FAIL gemm_grp (%s G%d): non-finite at (%lld,%lld)\n",
                                 tag, gsize, (long long) t, (long long) r);
                    std::exit(1);
                }
                max_abs = std::max(max_abs, static_cast<double>(std::fabs(got - expected)));
                max_ref = std::max(max_ref, static_cast<double>(std::fabs(expected)));
            }
        }
        const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
        const double tol = (epi == q8::Epilogue::StoreBF16) ? 1.5e-2 : 3e-5;
        if (rel > tol) {
            std::fprintf(stderr, "FAIL gemm_grp (%s G%d): rel=%.3e (max_abs=%.3e max_ref=%.3e tol=%.3e)\n",
                         tag, gsize, rel, max_abs, max_ref, tol);
            std::exit(1);
        }
    };

    // 2. gemm_grp_segmented across G128 & G256: Store / Add / StoreBF16 / non-mult M,N / 2-segment / rejections.
    for (int gsize : {128, 256}) {
        if (!q8::gemm_grp_supported(gsize)) fail("gemm_grp_supported must be true on SM80+");
        struct GrpCase {
            const char* tag;
            int64_t m, n1, n2, k, ld_pad;
            q8::Epilogue epi;
            float s1, s2;
        };
        const GrpCase cases[] = {
            {"single-group ng==1",   131, 259,   0, gsize, 3, q8::Epilogue::Store,   1.0f,   1.0f},
            {"aligned 1seg Store",   256, 256,   0, 512, 0, q8::Epilogue::Store,     1.0f,   1.0f},
            {"tail 1seg Store",      263, 389,   0, 768, 5, q8::Epilogue::Store,     0.75f,  1.0f},
            {"tail 1seg Add",        131, 259,   0, 512, 3, q8::Epilogue::Add,       0.625f, 1.0f},
            {"tail 1seg StoreBF16",  137, 271,   0, 512, 3, q8::Epilogue::StoreBF16, 1.25f,  1.0f},
            {"tail 2seg Store",      261, 259, 387, 768, 4, q8::Epilogue::Store,     0.8f,   1.2f},
            {"tail 2seg Add",        135, 131, 263, 512, 2, q8::Epilogue::Add,       1.1f,   0.7f},
        };

        for (const auto& tc : cases) {
            const int nseg = tc.n2 > 0 ? 2 : 1;
            const auto hx = make_randn(static_cast<size_t>(tc.m * tc.k), rng, 0.7f);
            float* d_x = d_upload(hx);
            const size_t abytes = q8::act_bytes_grp(tc.m, tc.k, gsize);
            void* d_act = d_alloc<uint8_t>(abytes);
            ck(cudaMemsetAsync(d_act, 0x7f, abytes, st), "poison grp act");
            q8::quantize_f32_grp(d_x, tc.m, tc.k, tc.k, gsize, d_act, st);
            ck(cudaStreamSynchronize(st), "sync grp quant");

            const int64_t a_sc_ld = q8::act_scale_ld(tc.m);
            const int64_t ng = tc.k / gsize;
            const auto h_aq = d_download(static_cast<const int8_t*>(d_act), static_cast<size_t>(tc.m * tc.k));
            const auto h_asc = d_download(q8::act_scales_grp(d_act, tc.m, tc.k), static_cast<size_t>(ng * a_sc_ld));
            for (int64_t g = 0; g < ng; ++g) {
                for (int64_t t = tc.m; t < a_sc_ld; ++t) {
                    if (h_asc[static_cast<size_t>(g * a_sc_ld + t)] != 0.0f) {
                        fail("quantize_f32_grp did not zero scale tail rows");
                    }
                }
            }

            std::vector<int8_t> hwq[2];
            std::vector<uint16_t> hwsc[2];
            int8_t* d_wq[2] = {nullptr, nullptr};
            uint16_t* d_wsc[2] = {nullptr, nullptr};
            void* d_y[2] = {nullptr, nullptr};
            std::vector<float> y_init_f[2];
            std::vector<uint16_t> y_init_b[2];
            const int64_t ns[2] = {tc.n1, tc.n2};
            const float scs[2] = {tc.s1, tc.s2};
            q8::Segment segs[2]{};
            constexpr float kSentF = 123.45f;
            constexpr uint16_t kSent16 = 0x5a5au;

            for (int s = 0; s < nseg; ++s) {
                const auto hwf = make_randn(static_cast<size_t>(ns[s] * tc.k), rng, 0.5f);
                quantize_weight_grp_host(hwf, ns[s], tc.k, gsize, hwq[s], hwsc[s]);
                d_wq[s] = d_upload(hwq[s]);
                d_wsc[s] = d_upload(hwsc[s]);
                const int64_t ld = ns[s] + tc.ld_pad;
                if (tc.epi == q8::Epilogue::StoreBF16) {
                    y_init_b[s].assign(static_cast<size_t>(tc.m * ld), kSent16);
                    d_y[s] = d_upload(y_init_b[s]);
                } else {
                    y_init_f[s].assign(static_cast<size_t>(tc.m * ld), kSentF);
                    if (tc.epi == q8::Epilogue::Add) {
                        const auto hb = make_randn(static_cast<size_t>(tc.m * ns[s]), rng, 1.0f);
                        for (int64_t t = 0; t < tc.m; ++t)
                            for (int64_t r = 0; r < ns[s]; ++r)
                                y_init_f[s][static_cast<size_t>(t * ld + r)] = hb[static_cast<size_t>(t * ns[s] + r)];
                    }
                    d_y[s] = d_upload(y_init_f[s]);
                }
                segs[s] = {d_wq[s], ns[s], d_wsc[s], static_cast<float*>(d_y[s]), ld, scs[s]};
            }

            if (!q8::gemm_grp_segmented(segs, nseg, tc.k, d_act, tc.m, gsize, tc.epi, st)) {
                fail("gemm_grp_segmented returned false on valid case");
            }
            ck(cudaStreamSynchronize(st), "sync gemm_grp");

            for (int s = 0; s < nseg; ++s) {
                const int64_t ld = ns[s] + tc.ld_pad;
                if (tc.epi == q8::Epilogue::StoreBF16) {
                    const auto hb = d_download(static_cast<const uint16_t*>(d_y[s]), static_cast<size_t>(tc.m * ld));
                    for (int64_t t = 0; t < tc.m; ++t)
                        for (int64_t r = ns[s]; r < ld; ++r)
                            if (hb[static_cast<size_t>(t * ld + r)] != kSent16) fail("gemm_grp OOB BF16 write");
                    spot_check_grp_gemm(h_aq, h_asc, tc.m, tc.k, gsize, hwq[s], hwsc[s], ns[s], ld,
                                        {}, hb, {}, tc.epi, scs[s], tc.tag);
                } else {
                    const auto hf = d_download(static_cast<const float*>(d_y[s]), static_cast<size_t>(tc.m * ld));
                    for (int64_t t = 0; t < tc.m; ++t)
                        for (int64_t r = ns[s]; r < ld; ++r)
                            if (hf[static_cast<size_t>(t * ld + r)] != kSentF) fail("gemm_grp OOB F32 write");
                    spot_check_grp_gemm(h_aq, h_asc, tc.m, tc.k, gsize, hwq[s], hwsc[s], ns[s], ld,
                                        hf, {}, y_init_f[s], tc.epi, scs[s], tc.tag);
                }
                cudaFree(d_wq[s]);
                cudaFree(d_wsc[s]);
                cudaFree(d_y[s]);
            }
            cudaFree(d_x);
            cudaFree(d_act);
        }

        // Precondition rejections must return false cleanly without launching.
        q8::Segment dummy{};
        if (q8::gemm_grp_segmented(&dummy, 0, 512, reinterpret_cast<void*>(0x1000), 128, gsize,
                                   q8::Epilogue::Store, st))
            fail("gemm_grp_segmented accepted nseg=0");
        if (q8::gemm_grp_segmented(&dummy, 1, 512, reinterpret_cast<void*>(0x1000), 64, gsize,
                                   q8::Epilogue::Store, st))
            fail("gemm_grp_segmented accepted ntok < 128");
        if (q8::gemm_grp_segmented(&dummy, 1, gsize + 32, reinterpret_cast<void*>(0x1000), 128, gsize,
                                   q8::Epilogue::Store, st))
            fail("gemm_grp_segmented accepted k_cols % gsize != 0");
    }
    {
        q8::Segment dummy{};
        if (q8::gemm_grp_segmented(&dummy, 1, 512, reinterpret_cast<void*>(0x1000), 128, 64,
                                   q8::Epilogue::Store, st))
            fail("gemm_grp_segmented accepted invalid gsize=64");
    }

    // 3. Fused swiglu_clamp_quantize_q8 (G32/G128/G256, INFINITY + finite clamp, tail scale zeroing).
    for (int gsize : {32, 128, 256}) {
        for (float clamp_val : {INFINITY, 2.0f}) {
            const int64_t rows = 131;
            const int64_t cols = 512;
            const auto hg = make_randn(static_cast<size_t>(rows * cols), rng, 2.5f);
            const auto hu = make_randn(static_cast<size_t>(rows * cols), rng, 2.5f);
            float* d_g = d_upload(hg);
            float* d_u = d_upload(hu);
            const size_t abytes = q8::act_bytes_grp(rows, cols, gsize);
            void* d_act = d_alloc<uint8_t>(abytes);
            ck(cudaMemsetAsync(d_act, 0x7f, abytes, st), "poison swiglu act");
            q8::swiglu_clamp_quantize_q8(d_g, d_u, rows, cols, clamp_val, gsize, d_act, st);
            ck(cudaStreamSynchronize(st), "sync swiglu_q8");

            const int64_t sc_ld = q8::act_scale_ld(rows);
            const int64_t ng = cols / gsize;
            const auto got_q = d_download(static_cast<const int8_t*>(d_act), static_cast<size_t>(rows * cols));
            const auto got_sc = d_download(q8::act_scales_grp(d_act, rows, cols), static_cast<size_t>(ng * sc_ld));

            for (int64_t g = 0; g < ng; ++g)
                for (int64_t r = rows; r < sc_ld; ++r)
                    if (got_sc[static_cast<size_t>(g * sc_ld + r)] != 0.0f)
                        fail("swiglu_clamp_quantize_q8 did not zero tail scale rows");

            const bool has_clamp = std::isfinite(clamp_val) && clamp_val > 0.0f;
            double max_sc_diff = 0.0;
            int max_code_diff = 0;
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t g = 0; g < ng; ++g) {
                    std::vector<float> href(static_cast<size_t>(gsize));
                    float amax = 0.0f;
                    for (int i = 0; i < gsize; ++i) {
                        const size_t idx = static_cast<size_t>(r * cols + g * gsize + i);
                        float gv = hg[idx];
                        float uv = hu[idx];
                        if (has_clamp) {
                            gv = std::min(gv, clamp_val);
                            uv = std::min(std::max(uv, -clamp_val), clamp_val);
                        }
                        const float hv = (gv / (1.0f + std::exp(-gv))) * uv;
                        href[static_cast<size_t>(i)] = hv;
                        amax = std::max(amax, std::fabs(hv));
                    }
                    const float ref_sc = amax * (1.0f / 127.0f);
                    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                    const float g_sc = got_sc[static_cast<size_t>(g * sc_ld + r)];
                    max_sc_diff = std::max(max_sc_diff, static_cast<double>(std::fabs(g_sc - ref_sc)));
                    for (int i = 0; i < gsize; ++i) {
                        const size_t idx = static_cast<size_t>(r * cols + g * gsize + i);
                        const int ref_q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(href[static_cast<size_t>(i)] * inv))));
                        max_code_diff = std::max(max_code_diff, std::abs(static_cast<int>(got_q[idx]) - ref_q));
                    }
                }
            }
            if (max_sc_diff > 1e-5 || max_code_diff > 1) {
                std::fprintf(stderr, "FAIL swiglu_clamp_quantize_q8 G%d clamp=%g: sc_diff=%.3e max_code_diff=%d\n",
                             gsize, clamp_val, max_sc_diff, max_code_diff);
                std::exit(1);
            }
            cudaFree(d_g);
            cudaFree(d_u);
            cudaFree(d_act);
        }
    }

    // 4. Fused post_add_pre_rms_norm_quantize_q8 & add_rms_norm_quantize_q8 (G32/G128/G256, xn_opt null & non-null).
    for (int gsize : {32, 128, 256}) {
        const int64_t rows = 131;
        const int64_t n_embd = 512;
        const float post_eps = 1e-8f;
        const float pre_eps = 1e-5f;
        const auto h_sub = make_randn(static_cast<size_t>(rows * n_embd), rng, 1.2f);
        const auto h_r0 = make_randn(static_cast<size_t>(rows * n_embd), rng, 0.9f);
        const auto h_wp = make_randn(static_cast<size_t>(n_embd), rng, 0.5f);
        const auto h_wr = make_randn(static_cast<size_t>(n_embd), rng, 0.5f);

        // Compute exact FP64 reference for post_add_pre.
        std::vector<float> ref_r(h_r0.size()), ref_xn(h_r0.size());
        for (int64_t t = 0; t < rows; ++t) {
            double ss_sub = 0.0;
            for (int64_t c = 0; c < n_embd; ++c) {
                const double v = h_sub[static_cast<size_t>(t * n_embd + c)];
                ss_sub += v * v;
            }
            const double inv_sub = 1.0 / std::sqrt(ss_sub / static_cast<double>(n_embd) + post_eps);
            double ss_r = 0.0;
            for (int64_t c = 0; c < n_embd; ++c) {
                const size_t idx = static_cast<size_t>(t * n_embd + c);
                const double rv = static_cast<double>(h_r0[idx]) +
                                  static_cast<double>(h_sub[idx]) * inv_sub * static_cast<double>(h_wp[static_cast<size_t>(c)]);
                ref_r[idx] = static_cast<float>(rv);
                ss_r += rv * rv;
            }
            const double inv_r = 1.0 / std::sqrt(ss_r / static_cast<double>(n_embd) + pre_eps);
            for (int64_t c = 0; c < n_embd; ++c) {
                const size_t idx = static_cast<size_t>(t * n_embd + c);
                ref_xn[idx] = static_cast<float>(static_cast<double>(ref_r[idx]) * inv_r *
                                                 static_cast<double>(h_wr[static_cast<size_t>(c)]));
            }
        }

        float* d_sub = d_upload(h_sub);
        float* d_wp = d_upload(h_wp);
        float* d_wr = d_upload(h_wr);
        const size_t abytes = q8::act_bytes_grp(rows, n_embd, gsize);
        void* d_act = d_alloc<uint8_t>(abytes);
        float* d_xn = d_alloc<float>(ref_xn.size());

        for (bool write_xn : {false, true}) {
            float* d_r = d_upload(h_r0);
            ck(cudaMemsetAsync(d_act, 0x7f, abytes, st), "poison norm act");
            q8::post_add_pre_rms_norm_quantize_q8(d_sub, d_wp, post_eps, d_r, d_wr, pre_eps,
                                                  write_xn ? d_xn : nullptr, d_act,
                                                  static_cast<int>(n_embd), static_cast<int>(rows), gsize, st);
            ck(cudaStreamSynchronize(st), "sync post_add_pre_q8");

            const auto got_r = d_download(d_r, ref_r.size());
            float max_r = 0.0f;
            for (size_t i = 0; i < ref_r.size(); ++i) max_r = std::max(max_r, std::fabs(got_r[i] - ref_r[i]));
            if (max_r > 2e-5f) {
                std::fprintf(stderr, "FAIL post_add_pre_rms_norm_quantize_q8 G%d: max_r=%.3e\n", gsize, max_r);
                std::exit(1);
            }
            if (write_xn) {
                const auto got_xn = d_download(d_xn, ref_xn.size());
                float max_xn = 0.0f;
                for (size_t i = 0; i < ref_xn.size(); ++i) max_xn = std::max(max_xn, std::fabs(got_xn[i] - ref_xn[i]));
                if (max_xn > 2e-5f) {
                    std::fprintf(stderr, "FAIL post_add_pre_rms_norm_quantize_q8 G%d: max_xn=%.3e\n", gsize, max_xn);
                    std::exit(1);
                }
            }
            const int64_t sc_ld = q8::act_scale_ld(rows);
            const int64_t ng = n_embd / gsize;
            const auto got_q = d_download(static_cast<const int8_t*>(d_act), static_cast<size_t>(rows * n_embd));
            const auto got_sc = d_download(q8::act_scales_grp(d_act, rows, n_embd), static_cast<size_t>(ng * sc_ld));
            for (int64_t g = 0; g < ng; ++g)
                for (int64_t r = rows; r < sc_ld; ++r)
                    if (got_sc[static_cast<size_t>(g * sc_ld + r)] != 0.0f)
                        fail("post_add_pre_rms_norm_quantize_q8 did not zero tail scale rows");
            double max_sc_diff = 0.0;
            int max_code_diff = 0;
            for (int64_t t = 0; t < rows; ++t) {
                for (int64_t g = 0; g < ng; ++g) {
                    float amax = 0.0f;
                    for (int i = 0; i < gsize; ++i) {
                        amax = std::max(amax, std::fabs(ref_xn[static_cast<size_t>(t * n_embd + g * gsize + i)]));
                    }
                    const float ref_sc = amax * (1.0f / 127.0f);
                    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                    const float sc = got_sc[static_cast<size_t>(g * sc_ld + t)];
                    max_sc_diff = std::max(max_sc_diff, static_cast<double>(std::fabs(sc - ref_sc)));
                    for (int i = 0; i < gsize; ++i) {
                        const size_t idx = static_cast<size_t>(t * n_embd + g * gsize + i);
                        const int ref_q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(ref_xn[idx] * inv))));
                        max_code_diff = std::max(max_code_diff, std::abs(static_cast<int>(got_q[idx]) - ref_q));
                    }
                }
            }
            if (max_sc_diff > 1e-5 || max_code_diff > 1) {
                std::fprintf(stderr, "FAIL post_add_pre_rms_norm_quantize_q8 G%d: sc_diff=%.3e max_code_diff=%d\n",
                             gsize, max_sc_diff, max_code_diff);
                std::exit(1);
            }
            cudaFree(d_r);
        }

        // Also test add_rms_norm_quantize_q8 (both add_opt == nullptr and add_opt != nullptr).
        for (bool has_add : {false, true}) {
            std::vector<float> ref_r2(h_r0.size()), ref_xn2(h_r0.size());
            for (int64_t t = 0; t < rows; ++t) {
                double ss = 0.0;
                for (int64_t c = 0; c < n_embd; ++c) {
                    const size_t idx = static_cast<size_t>(t * n_embd + c);
                    const double rv = static_cast<double>(h_r0[idx]) + (has_add ? static_cast<double>(h_sub[idx]) : 0.0);
                    ref_r2[idx] = static_cast<float>(rv);
                    ss += rv * rv;
                }
                const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n_embd) + pre_eps);
                for (int64_t c = 0; c < n_embd; ++c) {
                    const size_t idx = static_cast<size_t>(t * n_embd + c);
                    ref_xn2[idx] = static_cast<float>(static_cast<double>(ref_r2[idx]) * inv *
                                                      static_cast<double>(h_wr[static_cast<size_t>(c)]));
                }
            }
            float* d_r = d_upload(h_r0);
            ck(cudaMemsetAsync(d_act, 0x7f, abytes, st), "poison add_rms act");
            q8::add_rms_norm_quantize_q8(d_r, has_add ? d_sub : nullptr, d_wr, pre_eps, d_xn, d_act,
                                         static_cast<int>(n_embd), static_cast<int>(rows), gsize, st);
            ck(cudaStreamSynchronize(st), "sync add_rms_q8");
            const auto got_r = d_download(d_r, ref_r2.size());
            const auto got_xn = d_download(d_xn, ref_xn2.size());
            float max_r = 0.0f, max_xn = 0.0f;
            for (size_t i = 0; i < ref_r2.size(); ++i) {
                max_r = std::max(max_r, std::fabs(got_r[i] - ref_r2[i]));
                max_xn = std::max(max_xn, std::fabs(got_xn[i] - ref_xn2[i]));
            }
            if (max_r > 2e-5f || max_xn > 2e-5f) {
                std::fprintf(stderr, "FAIL add_rms_norm_quantize_q8 G%d add=%d: r=%.3e xn=%.3e\n",
                             gsize, (int) has_add, max_r, max_xn);
                std::exit(1);
            }
            const int64_t sc_ld = q8::act_scale_ld(rows);
            const int64_t ng = n_embd / gsize;
            const auto got_q = d_download(static_cast<const int8_t*>(d_act), static_cast<size_t>(rows * n_embd));
            const auto got_sc = d_download(q8::act_scales_grp(d_act, rows, n_embd), static_cast<size_t>(ng * sc_ld));
            for (int64_t g = 0; g < ng; ++g)
                for (int64_t r = rows; r < sc_ld; ++r)
                    if (got_sc[static_cast<size_t>(g * sc_ld + r)] != 0.0f)
                        fail("add_rms_norm_quantize_q8 did not zero tail scale rows");
            double max_sc_diff = 0.0;
            int max_code_diff = 0;
            for (int64_t t = 0; t < rows; ++t) {
                for (int64_t g = 0; g < ng; ++g) {
                    float amax = 0.0f;
                    for (int i = 0; i < gsize; ++i) {
                        amax = std::max(amax, std::fabs(ref_xn2[static_cast<size_t>(t * n_embd + g * gsize + i)]));
                    }
                    const float ref_sc = amax * (1.0f / 127.0f);
                    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                    const float sc = got_sc[static_cast<size_t>(g * sc_ld + t)];
                    max_sc_diff = std::max(max_sc_diff, static_cast<double>(std::fabs(sc - ref_sc)));
                    for (int i = 0; i < gsize; ++i) {
                        const size_t idx = static_cast<size_t>(t * n_embd + g * gsize + i);
                        const int ref_q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(ref_xn2[idx] * inv))));
                        max_code_diff = std::max(max_code_diff, std::abs(static_cast<int>(got_q[idx]) - ref_q));
                    }
                }
            }
            if (max_sc_diff > 1e-5 || max_code_diff > 1) {
                std::fprintf(stderr, "FAIL add_rms_norm_quantize_q8 G%d: sc_diff=%.3e max_code_diff=%d\n",
                             gsize, max_sc_diff, max_code_diff);
                std::exit(1);
            }
            cudaFree(d_r);
        }

        cudaFree(d_sub);
        cudaFree(d_wp);
        cudaFree(d_wr);
        cudaFree(d_act);
        cudaFree(d_xn);
    }

    std::printf("[PASS] (g) Block-grouped G128/G256 gemm_grp_segmented + fused SwiGLU->q8 & Norm->q8 (G32/G128/G256)\n");
}

// Optional microbenchmark mode (--bench) for tuning 128x128 vs 64x64 vs i8m_kernel on RTX 4090 D.
void run_microbench(std::mt19937& rng, cudaStream_t st) {
    struct Shape {
        const char* name;
        int m, n, k;
    };
    const Shape shapes[] = {
        {"attn_qkv_gate [1024x12288x2048]", 1024, 12288, 2048},
        {"attn_q        [1024x 8192x2048]", 1024, 8192, 2048},
        {"ssm_out       [1024x 2048x4096]", 1024, 2048, 4096},
        {"hc_down_inj   [1024x  260x8192]", 1024, 260, 8192},
        {"hc_up         [1024x 8192x 256]", 1024, 8192, 256},
        {"wk/wv/shexp   [1024x  512x2048]", 1024, 512, 2048},
        {"beta_alpha    [1024x   64x2048]", 1024, 64, 2048},
    };
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");
    constexpr int WARM = 10, ITERS = 50;

    std::printf("\n--- W8A8 Q8_0 Microbench (us/call, includes quantize) ---\n");
    for (const auto& s : shapes) {
        std::vector<BlockQ8_0> wb;
        make_q8_0(make_randn(static_cast<size_t>(s.n) * s.k, rng, 0.5f), s.n, s.k, wb);
        float* d_x = d_upload(make_randn(static_cast<size_t>(s.m) * s.k, rng, 0.7f));
        BlockQ8_0* d_w = d_upload(wb);
        float* d_y = d_alloc<float>(static_cast<size_t>(s.m) * s.n);
        void* d_act = d_alloc<uint8_t>(q8::act_bytes(s.m, s.k));
        void* d_i8x = d_alloc<uint8_t>(static_cast<size_t>(s.m) * s.k + static_cast<size_t>(s.m) * (s.k / 32) * 8);
        int32_t h_b[2] = {0, s.m};
        int32_t* d_b = d_alloc<int32_t>(2);
        ck(cudaMemcpy(d_b, h_b, sizeof(h_b), cudaMemcpyHostToDevice), "b");

        auto bench_fn = [&](auto fn) {
            for (int i = 0; i < WARM; ++i) fn();
            ck(cudaEventRecord(e0, st), "rec0");
            for (int i = 0; i < ITERS; ++i) fn();
            ck(cudaEventRecord(e1, st), "rec1");
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            return (ms * 1000.0f) / ITERS;
        };

        const float us_i8m = bench_fn([&]() {
            strata::kernels::gemm_iq_i8_quantize(d_x, nullptr, s.k, s.m, s.k, d_i8x, st);
            strata::kernels::gemm_iq_i8_grouped(8, d_w, wb.size() * 34, s.n, s.k, d_i8x, s.m, d_b, 1, s.m,
                                                nullptr, d_y, s.n, st, nullptr, nullptr);
        });
        q8::set_tile_hint(q8::TileHint::Tile64);
        const float us_64 = bench_fn([&]() {
            q8::quantize_f32(d_x, s.m, s.k, s.k, d_act, st);
            q8::gemm_q8_0(d_w, s.n, s.k, d_act, s.m, d_y, s.n, q8::Epilogue::Store, st);
        });
        q8::set_tile_hint(q8::TileHint::Tile128);
        const float us_128 = bench_fn([&]() {
            q8::quantize_f32(d_x, s.m, s.k, s.k, d_act, st);
            q8::gemm_q8_0(d_w, s.n, s.k, d_act, s.m, d_y, s.n, q8::Epilogue::Store, st);
        });
        q8::set_tile_hint(q8::TileHint::Auto);
        int8_t* d_wc = d_alloc<int8_t>(static_cast<size_t>(s.n) * s.k);
        uint16_t* d_ws = d_alloc<uint16_t>(q8::scale_plane_bytes(s.n, s.k) / sizeof(uint16_t));
        q8::from_q8_0(d_w, 0, s.n, s.k, d_wc, d_ws, st);
        ck(cudaStreamSynchronize(st), "from_q8_0 bench");
        const q8::TileHint prev_hint = q8::tile_hint();
        q8::q8_tma_bk64_override(0);
        const float us_pln = bench_fn([&]() {
            q8::quantize_f32(d_x, s.m, s.k, s.k, d_act, st);
            q8::gemm(d_wc, d_ws, s.n, s.k, d_act, s.m, d_y, s.n, q8::Epilogue::Store, st);
        });
        q8::set_tile_hint(q8::TileHint::Tile128);
        const float us_pln_128 = bench_fn([&]() {
            q8::quantize_f32(d_x, s.m, s.k, s.k, d_act, st);
            q8::gemm(d_wc, d_ws, s.n, s.k, d_act, s.m, d_y, s.n, q8::Epilogue::Store, st);
        });
        q8::q8_tma_bk64_override(1);
        const float us_pln_bk64 = bench_fn([&]() {
            q8::quantize_f32(d_x, s.m, s.k, s.k, d_act, st);
            q8::gemm(d_wc, d_ws, s.n, s.k, d_act, s.m, d_y, s.n, q8::Epilogue::Store, st);
        });
        q8::q8_tma_bk64_override(-1);
        q8::set_tile_hint(prev_hint);
        cudaFree(d_wc);
        cudaFree(d_ws);

        std::printf(
            "  %s: i8m=%6.1f us | q8_64=%6.1f (%.2fx) | q8_128=%6.1f (%.2fx) | planes=%6.1f (%.2fx) | pln128=%6.1f | bk64=%6.1f (%.2fx vs pln128)\n",
            s.name, us_i8m, us_64, us_i8m / us_64, us_128, us_i8m / us_128, us_pln, us_i8m / us_pln,
            us_pln_128, us_pln_bk64, us_pln_128 / us_pln_bk64);
        cudaFree(d_x);
        cudaFree(d_w);
        cudaFree(d_y);
        cudaFree(d_act);
        cudaFree(d_i8x);
        cudaFree(d_b);
    }

    // Fused 2-segment lin_pair microbench (wk+wv & wqkv+wz) vs 2x i8m calls (how engine.cpp lin_pair runs baseline).
    struct PairShape {
        const char* name;
        int m, n1, n2, k;
    };
    const PairShape pairs[] = {
        {"pair wk+wv   [1024x(512+512)x2048] ", 1024, 512, 512, 2048},
        {"pair wqkv+wz [1024x(8192+4096)x2048]", 1024, 8192, 4096, 2048},
    };
    for (const auto& ps : pairs) {
        std::vector<BlockQ8_0> wb1, wb2;
        make_q8_0(make_randn(static_cast<size_t>(ps.n1) * ps.k, rng, 0.5f), ps.n1, ps.k, wb1);
        make_q8_0(make_randn(static_cast<size_t>(ps.n2) * ps.k, rng, 0.5f), ps.n2, ps.k, wb2);
        float* d_x = d_upload(make_randn(static_cast<size_t>(ps.m) * ps.k, rng, 0.7f));
        BlockQ8_0* d_w1 = d_upload(wb1);
        BlockQ8_0* d_w2 = d_upload(wb2);
        float* d_y1 = d_alloc<float>(static_cast<size_t>(ps.m) * ps.n1);
        float* d_y2 = d_alloc<float>(static_cast<size_t>(ps.m) * ps.n2);
        void* d_act = d_alloc<uint8_t>(q8::act_bytes(ps.m, ps.k));
        void* d_i8x = d_alloc<uint8_t>(static_cast<size_t>(ps.m) * ps.k + static_cast<size_t>(ps.m) * (ps.k / 32) * 8);
        int32_t h_b[2] = {0, ps.m};
        int32_t* d_b = d_alloc<int32_t>(2);
        ck(cudaMemcpy(d_b, h_b, sizeof(h_b), cudaMemcpyHostToDevice), "pb");
        auto bench_fn = [&](auto fn) {
            for (int i = 0; i < WARM; ++i) fn();
            ck(cudaEventRecord(e0, st), "rec0");
            for (int i = 0; i < ITERS; ++i) fn();
            ck(cudaEventRecord(e1, st), "rec1");
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            return (ms * 1000.0f) / ITERS;
        };
        const float us_i8m2 = bench_fn([&]() {
            strata::kernels::gemm_iq_i8_quantize(d_x, nullptr, ps.k, ps.m, ps.k, d_i8x, st);
            strata::kernels::gemm_iq_i8_grouped(8, d_w1, wb1.size() * 34, ps.n1, ps.k, d_i8x, ps.m, d_b, 1, ps.m,
                                                nullptr, d_y1, ps.n1, st, nullptr, nullptr);
            strata::kernels::gemm_iq_i8_quantize(d_x, nullptr, ps.k, ps.m, ps.k, d_i8x, st);
            strata::kernels::gemm_iq_i8_grouped(8, d_w2, wb2.size() * 34, ps.n2, ps.k, d_i8x, ps.m, d_b, 1, ps.m,
                                                nullptr, d_y2, ps.n2, st, nullptr, nullptr);
        });
        const q8::Q80Segment segs[2] = {{d_w1, ps.n1, d_y1, ps.n1, 1.0f}, {d_w2, ps.n2, d_y2, ps.n2, 1.0f}};
        const float us_pair = bench_fn([&]() {
            q8::quantize_f32(d_x, ps.m, ps.k, ps.k, d_act, st);
            q8::gemm_q8_0_segmented(segs, 2, ps.k, d_act, ps.m, q8::Epilogue::Store, st);
        });
        std::printf("  %s: 2x_i8m=%6.1f us | fused_q8=%6.1f (%.2fx)\n",
                    ps.name, us_i8m2, us_pair, us_i8m2 / us_pair);
        cudaFree(d_x);
        cudaFree(d_w1);
        cudaFree(d_w2);
        cudaFree(d_y1);
        cudaFree(d_y2);
        cudaFree(d_act);
        cudaFree(d_i8x);
        cudaFree(d_b);
    }

    // Decode MMVQ microbench: q8_planes mmvq / mmvq_multi vs native_mmvq across ncols = 1, 4, 8, 16
    std::printf("\n--- Decode MMVQ Microbench (q8_planes vs raw Q8_0 native_mmvq) ---\n");
    {
        const int k = 2048;
        const int n_big = 8192, n_small = 2048;
        std::vector<BlockQ8_0> wb_a, wb_b;
        make_q8_0(make_randn(static_cast<size_t>(n_big) * k, rng, 0.5f), n_big, k, wb_a);
        make_q8_0(make_randn(static_cast<size_t>(n_small) * k, rng, 0.5f), n_small, k, wb_b);
        const size_t ba = q8::q8_planes_bytes(n_big, k);
        const size_t bb = q8::q8_planes_bytes(n_small, k);
        uint8_t *d_ra = d_alloc<uint8_t>(ba), *d_pa = d_alloc<uint8_t>(ba);
        uint8_t *d_rb = d_alloc<uint8_t>(bb), *d_pb = d_alloc<uint8_t>(bb);
        uint8_t* d_tmp = d_alloc<uint8_t>(ba);
        ck(cudaMemcpy(d_ra, wb_a.data(), ba, cudaMemcpyHostToDevice), "db ra");
        ck(cudaMemcpy(d_pa, wb_a.data(), ba, cudaMemcpyHostToDevice), "db pa");
        ck(cudaMemcpy(d_rb, wb_b.data(), bb, cudaMemcpyHostToDevice), "db rb");
        ck(cudaMemcpy(d_pb, wb_b.data(), bb, cudaMemcpyHostToDevice), "db pb");
        q8::repack_q8_0_to_planes_inplace(d_pa, n_big, k, d_tmp, ba, st);
        q8::repack_q8_0_to_planes_inplace(d_pb, n_small, k, d_tmp, ba, st);
        float* d_x = d_upload(make_randn(16u * k, rng, 0.7f));
        void* d_xq = d_alloc<uint8_t>(strata::kernels::native_q8_1_bytes(k, 1) * 16u + 4096);
        float *d_ya = d_alloc<float>(16u * n_big), *d_yb = d_alloc<float>(16u * n_small);
        q8::warm_mmvq();
        const size_t q8_col_b = strata::kernels::native_q8_1_bytes(k, 1);
        for (int nc : {1, 4, 8, 16}) {
            strata::kernels::native_quantize_q8_1(d_x, d_xq, k * nc, 1, st);
            auto bench_fn = [&](auto fn) {
                for (int i = 0; i < WARM; ++i) fn();
                ck(cudaEventRecord(e0, st), "rec0");
                for (int i = 0; i < ITERS; ++i) fn();
                ck(cudaEventRecord(e1, st), "rec1");
                ck(cudaEventSynchronize(e1), "sync");
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                return (ms * 1000.0f) / ITERS;
            };
            const float us_raw = bench_fn([&]() {
                for (int off = 0; off < nc; off += 8) {
                    const int ch = std::min(8, nc - off);
                    strata::kernels::native_mmvq(8, d_ra, reinterpret_cast<const uint8_t*>(d_xq) + (size_t) off * q8_col_b,
                                                 d_ya + (size_t) off * n_big, k, n_big, ch, st);
                }
            });
            const float us_pln = bench_fn([&]() {
                q8::mmvq(d_pa, d_xq, d_ya, k, n_big, nc, st, 1.0f);
            });
            const q8::DecodeMat pair[2] = {{d_pa, d_ya, n_big, 1.0f}, {d_pb, d_yb, n_small, 1.0f}};
            const float us_raw2 = bench_fn([&]() {
                for (int off = 0; off < nc; off += 8) {
                    const int ch = std::min(8, nc - off);
                    const uint8_t* xqo = reinterpret_cast<const uint8_t*>(d_xq) + (size_t) off * q8_col_b;
                    strata::kernels::native_mmvq(8, d_ra, xqo, d_ya + (size_t) off * n_big, k, n_big, ch, st);
                    strata::kernels::native_mmvq(8, d_rb, xqo, d_yb + (size_t) off * n_small, k, n_small, ch, st);
                }
            });
            const float us_pln2 = bench_fn([&]() {
                q8::mmvq_multi(pair, 2, d_xq, k, nc, st);
            });
            std::printf("  decode nc=%2d [8192x2048]: raw=%5.1f us | q8p=%5.1f us (%.2fx) | pair[+2048]: raw=%5.1f us | q8p=%5.1f us (%.2fx)\n",
                        nc, us_raw, us_pln, us_raw / us_pln, us_raw2, us_pln2, us_raw2 / us_pln2);
        }
        cudaFree(d_ra); cudaFree(d_pa); cudaFree(d_rb); cudaFree(d_pb);
        cudaFree(d_tmp); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_ya); cudaFree(d_yb);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

// Test (h): Ada sm_89 zero-permanent-VRAM on-the-fly q8_planes -> G256 repack + DenseTc dispatch + rollback.
void test_sm89_onthefly_g256(std::mt19937& rng, cudaStream_t st) {
    // 1) Pure eligibility policy checks (all platforms / SM80+): strictly G=256, n >= 1024.
    if (strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, -1, true, 2048, 2048, 2048, false))
        fail("sm89 on-the-fly G256 policy accepted unset GRP=-1 (must default OFF)");
    if (!strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 256, true, 1024, 2048, 1024, false))
        fail("sm89 on-the-fly G256 policy rejected opt-in GRP=256 n=1024");
    if (!strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 256, true, 2048, 2048, 2048, false))
        fail("sm89 on-the-fly G256 policy rejected opt-in GRP=256 n=2048");
    if (!strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 256, true, 4096, 2048, 1024, false))
        fail("sm89 on-the-fly G256 policy rejected opt-in GRP=256 n=4096");
    if (strata::poly::dense_tc_sm89_onthefly_g256_eligible(false, true, 256, true, 2048, 2048, 2048, false))
        fail("sm89 on-the-fly G256 policy accepted non-sm89");
    if (strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, false, 256, true, 2048, 2048, 2048, false))
        fail("sm89 on-the-fly G256 policy accepted autotune=0");
    if (strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 32, true, 2048, 2048, 2048, false))
        fail("sm89 on-the-fly G256 policy accepted explicit GRP=32");
    if (strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 128, true, 2048, 2048, 2048, false))
        fail("sm89 on-the-fly G256 policy accepted explicit GRP=128");
    if (strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 1, true, 2048, 2048, 2048, false))
        fail("sm89 on-the-fly G256 policy accepted explicit GRP=1");
    if (strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 256, true, 512, 2048, 2048, false))
        fail("sm89 on-the-fly G256 policy accepted n=512 < 1024");
    if (strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 256, true, 1023, 2048, 2048, false))
        fail("sm89 on-the-fly G256 policy accepted n=1023 < 1024");
    if (strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 256, true, 2048, 128, 2048, false))
        fail("sm89 on-the-fly G256 policy accepted n_in % 256 != 0");
    if (strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 256, true, 2048, 2048, 512, false))
        fail("sm89 on-the-fly G256 policy accepted sum_n_out < 1024");
    if (strata::poly::dense_tc_sm89_onthefly_g256_eligible(true, true, 256, true, 2048, 2048, 2048, true))
        fail("sm89 on-the-fly G256 policy accepted recording=true");

    if (!q8::gemm_grp_supported(256)) {
        std::printf("[SKIP] (h) sm89 on-the-fly G256 GPU parity (gemm_grp_supported(256) == false)\n");
        return;
    }

    constexpr int kCols = 2048;
    constexpr int kOut0 = 1024;
    constexpr int kOut1 = 1024;
    const auto h_w0_f = make_randn(static_cast<size_t>(kOut0) * kCols, rng, 0.05f);
    const auto h_w1_f = make_randn(static_cast<size_t>(kOut1) * kCols, rng, 0.05f);
    std::vector<BlockQ8_0> wb0, wb1;
    make_q8_0(h_w0_f, kOut0, kCols, wb0);
    make_q8_0(h_w1_f, kOut1, kCols, wb1);

    BlockQ8_0* d_w0_raw = d_upload(wb0);
    BlockQ8_0* d_w1_raw = d_upload(wb1);
    uint8_t* d_w0_planes = d_alloc<uint8_t>(q8::q8_planes_bytes(kOut0, kCols));
    uint8_t* d_w1_planes = d_alloc<uint8_t>(q8::q8_planes_bytes(kOut1, kCols));
    q8::repack_q8_0_to_planes(d_w0_raw, kOut0, kCols, d_w0_planes, st);
    q8::repack_q8_0_to_planes(d_w1_raw, kOut1, kCols, d_w1_planes, st);
    ck(cudaStreamSynchronize(st), "repack planes");

    strata::poly::DenseTc tc(/*keep_scratch=*/false);
    q8::q8_tc_override(1);

    for (const int n : {1024, 2048, 4096}) {
        const auto h_x = make_randn(static_cast<size_t>(n) * kCols, rng, 0.5f);
        const auto h_rg = make_randn(static_cast<size_t>(n), rng, 1.0f);
        float* d_x = d_upload(h_x);
        float* d_rg = d_upload(h_rg);
        float* d_y0_g32 = d_alloc<float>(static_cast<size_t>(n) * kOut0);
        float* d_y1_g32 = d_alloc<float>(static_cast<size_t>(n) * kOut1);
        float* d_y0_g256 = d_alloc<float>(static_cast<size_t>(n) * kOut0);
        float* d_y1_g256 = d_alloc<float>(static_cast<size_t>(n) * kOut1);
        uint16_t* d_y0_bf16_g32 = d_alloc<uint16_t>(static_cast<size_t>(n) * kOut0);
        uint16_t* d_y0_bf16_g256 = d_alloc<uint16_t>(static_cast<size_t>(n) * kOut0);

        // A) Direct repack_q8_planes_to_grp_sm80 + repack_act_b32_to_grp_sm80 + gemm_grp_segmented (runs on all SM80+).
        uint8_t* d_act32 = d_alloc<uint8_t>(q8::act_bytes(n, kCols));
        uint8_t* d_act256 = d_alloc<uint8_t>(q8::act_bytes_grp(n, kCols, 256));
        int8_t* d_wc0 = d_alloc<int8_t>(static_cast<size_t>(kOut0) * kCols);
        uint16_t* d_ws0 = d_alloc<uint16_t>(q8::scale_plane_bytes_grp(kOut0, kCols, 256) / sizeof(uint16_t));
        uint16_t* d_ws0_32 = d_alloc<uint16_t>(q8::scale_plane_bytes(kOut0, kCols) / sizeof(uint16_t));
        q8::quantize_f32(d_x, n, kCols, kCols, d_act32, st);
        q8::transpose_scales(q8::q8_planes_scales(d_w0_planes, kOut0, kCols), kOut0, kCols, d_ws0_32, st);
        if (!q8::repack_act_b32_to_grp_sm80(d_act32, n, kCols, 256, d_act256, st))
            fail("repack_act_b32_to_grp_sm80 failed");
        if (!q8::repack_q8_planes_to_grp_sm80(d_w0_planes, kOut0, kCols, 256, d_wc0, d_ws0, st))
            fail("repack_q8_planes_to_grp_sm80 failed");
        const q8::Segment s32{reinterpret_cast<const int8_t*>(d_w0_planes), kOut0, d_ws0_32, d_y0_g32, kOut0, 1.0f, d_rg};
        const q8::Segment s256{d_wc0, kOut0, d_ws0, d_y0_g256, kOut0, 1.0f, d_rg};
        if (!q8::gemm_segmented(&s32, 1, kCols, d_act32, n, q8::Epilogue::Store, st))
            fail("g32 ref gemm_segmented failed");
        if (!q8::gemm_grp_segmented(&s256, 1, kCols, d_act256, n, 256, q8::Epilogue::Store, st))
            fail("g256 gemm_grp_segmented failed");
        // StoreBF16 parity
        const q8::Segment s32_b{reinterpret_cast<const int8_t*>(d_w0_planes), kOut0, d_ws0_32,
                                reinterpret_cast<float*>(d_y0_bf16_g32), kOut0, 1.0f, nullptr};
        const q8::Segment s256_b{d_wc0, kOut0, d_ws0, reinterpret_cast<float*>(d_y0_bf16_g256), kOut0, 1.0f, nullptr};
        if (!q8::gemm_segmented(&s32_b, 1, kCols, d_act32, n, q8::Epilogue::StoreBF16, st))
            fail("g32 ref StoreBF16 failed");
        if (!q8::gemm_grp_segmented(&s256_b, 1, kCols, d_act256, n, 256, q8::Epilogue::StoreBF16, st))
            fail("g256 StoreBF16 failed");
        ck(cudaStreamSynchronize(st), "sync direct g256");

        auto check_rel_l2 = [&](const std::vector<float>& got, const std::vector<float>& ref, const char* tag) {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) {
                    std::fprintf(stderr, "FAIL %s n=%d: non-finite output\n", tag, n);
                    std::exit(1);
                }
                const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
                num += d * d;
                den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            }
            const double rel = std::sqrt(num / std::max(den, 1e-12));
            if (rel >= 1e-2) {
                std::fprintf(stderr, "FAIL %s n=%d: rel_l2=%.4e >= 1e-2\n", tag, n, rel);
                std::exit(1);
            }
        };
        check_rel_l2(d_download(d_y0_g256, static_cast<size_t>(n) * kOut0),
                     d_download(d_y0_g32, static_cast<size_t>(n) * kOut0), "direct_g256_store_rowgate");
        {
            const auto b32 = d_download(d_y0_bf16_g32, static_cast<size_t>(n) * kOut0);
            const auto b256 = d_download(d_y0_bf16_g256, static_cast<size_t>(n) * kOut0);
            std::vector<float> f32(b32.size()), f256(b256.size());
            for (size_t i = 0; i < b32.size(); ++i) {
                uint32_t u0 = static_cast<uint32_t>(b32[i]) << 16;
                uint32_t u1 = static_cast<uint32_t>(b256[i]) << 16;
                std::memcpy(&f32[i], &u0, 4);
                std::memcpy(&f256[i], &u1, 4);
            }
            check_rel_l2(f256, f32, "direct_g256_store_bf16");
        }

        // B) DenseTc::mul_q8_planes_multi_prepared: default unset (-1) runs G32, explicit GRP=256 opts into
        //    on-the-fly G256 (2 segments + epoch reuse + StoreBF16) + release() 0 B Decode VRAM.
        const void* ws[2] = {d_w0_planes, d_w1_planes};
        const float scs[2] = {1.0f, 1.0f};
        const int outs[2] = {kOut0, kOut1};
        float* ys32[2] = {d_y0_g32, d_y1_g32};
        float* ys256[2] = {d_y0_g256, d_y1_g256};

        q8::q8_prefill_grp_override(-1);  // default unset stays G32
        void* act_p = tc.prepare_q8_act(n, kCols, kOut0, st);
        if (!act_p) fail("tc.prepare_q8_act failed");
        q8::quantize_f32(d_x, n, kCols, kCols, act_p, st);
        if (!tc.mul_q8_planes_multi_prepared(ws, scs, outs, ys32, 2, kCols, n, st))
            fail("DenseTc mul_q8_planes_multi_prepared default G32 failed");
        ck(cudaStreamSynchronize(st), "sync tc g32");

        q8::q8_prefill_grp_override(256);  // explicit opt-in on-the-fly G256 on sm_89
        if (!tc.mul_q8_planes_multi_prepared(ws, scs, outs, ys256, 2, kCols, n, st))
            fail("DenseTc mul_q8_planes_multi_prepared opt-in GRP=256 failed");
        // Second call sharing same q8_act_epoch_ exercises epoch-cached q8_act_grp_ reuse.
        if (!tc.mul_q8_prepared(static_cast<int>(q8::kTypeQ8Planes), d_w0_planes, 1.0f, kCols, kOut0,
                                reinterpret_cast<float*>(d_y0_bf16_g256), n, st, nullptr, true))
            fail("DenseTc mul_q8_prepared StoreBF16 failed");
        ck(cudaStreamSynchronize(st), "sync tc opt-in g256");

        check_rel_l2(d_download(d_y0_g256, static_cast<size_t>(n) * kOut0),
                     d_download(d_y0_g32, static_cast<size_t>(n) * kOut0), "dense_tc_prepared_seg0");
        check_rel_l2(d_download(d_y1_g256, static_cast<size_t>(n) * kOut1),
                     d_download(d_y1_g32, static_cast<size_t>(n) * kOut1), "dense_tc_prepared_seg1");

        tc.release();
        if (tc.has_scratch()) fail("DenseTc::release() left transient scratch allocated (must be 0 B Decode VRAM)");

        cudaFree(d_act32); cudaFree(d_act256); cudaFree(d_wc0); cudaFree(d_ws0); cudaFree(d_ws0_32);
        cudaFree(d_x); cudaFree(d_rg); cudaFree(d_y0_g32); cudaFree(d_y1_g32);
        cudaFree(d_y0_g256); cudaFree(d_y1_g256); cudaFree(d_y0_bf16_g32); cudaFree(d_y0_bf16_g256);
    }

    // C) Multi-entry bump-arena cache coverage at n=1024:
    //    (1) Repeat cache HIT with varied x, scales, row_gate, and seg_bf16
    //    (2) Arena wrap-around / overflow reset (>8 entries)
    //    (3) Tier default activation (override=-1 + partial q8_prefill_grp=256) + override(32)/autotune=0 rollback
    //        + effective_q8_requant_grp non-creep on partial-cache tiers
    //    (4) clear_pretransposed_scales() invalidation on reused buffer + cross-stream fail-closed behavior
    {
        constexpr int n = 1024;
        auto check_rel_l2_c = [&](const std::vector<float>& got, const std::vector<float>& ref, const char* tag) {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) {
                    std::fprintf(stderr, "FAIL %s: non-finite output\n", tag);
                    std::exit(1);
                }
                const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
                num += d * d;
                den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            }
            const double rel = std::sqrt(num / std::max(den, 1e-12));
            if (rel >= 1.5e-2) {
                std::fprintf(stderr, "FAIL %s: rel_l2=%.4e >= 1.5e-2\n", tag, rel);
                std::exit(1);
            }
            return rel;
        };
        auto bf16_to_f32 = [](const std::vector<uint16_t>& b) {
            std::vector<float> f(b.size());
            for (size_t i = 0; i < b.size(); ++i) {
                uint32_t u = static_cast<uint32_t>(b[i]) << 16;
                std::memcpy(&f[i], &u, 4);
            }
            return f;
        };

        const auto h_x1 = make_randn(static_cast<size_t>(n) * kCols, rng, 0.5f);
        const auto h_x2 = make_randn(static_cast<size_t>(n) * kCols, rng, 0.4f);
        const auto h_rg = make_randn(static_cast<size_t>(n), rng, 1.0f);
        float* d_x1 = d_upload(h_x1);
        float* d_x2 = d_upload(h_x2);
        float* d_rg = d_upload(h_rg);
        float* d_y0_ref = d_alloc<float>(static_cast<size_t>(n) * kOut0);
        float* d_y1_ref = d_alloc<float>(static_cast<size_t>(n) * kOut1);
        uint16_t* d_y1_bf16_ref = d_alloc<uint16_t>(static_cast<size_t>(n) * kOut1);
        float* d_y0_got = d_alloc<float>(static_cast<size_t>(n) * kOut0);
        float* d_y1_got = d_alloc<float>(static_cast<size_t>(n) * kOut1);
        uint16_t* d_y1_bf16_got = d_alloc<uint16_t>(static_cast<size_t>(n) * kOut1);

        const void* ws2[2] = {d_w0_planes, d_w1_planes};
        const int outs2[2] = {kOut0, kOut1};
        const float sc_a[2] = {1.0f, 1.0f};
        const float sc_b[2] = {0.75f, 1.25f};
        const bool bf16_mix[2] = {false, true};

        // C1: Repeat cache HIT with varied x, scales, seg_bf16, and row_gate
        q8::q8_prefill_grp_override(32);
        float* ys_ref_mix[2] = {d_y0_ref, reinterpret_cast<float*>(d_y1_bf16_ref)};
        if (!tc.mul_q8_planes_multi(ws2, sc_b, outs2, ys_ref_mix, 2, kCols, d_x2, n, st, bf16_mix))
            fail("C1 ref G32 multi mixed failed");
        void* ap = tc.prepare_q8_act(n, kCols, kOut0, st);
        if (!ap) fail("C1 prepare_q8_act failed");
        q8::quantize_f32(d_x2, n, kCols, kCols, ap, st);
        if (!tc.mul_q8_prepared(static_cast<int>(q8::kTypeQ8Planes), d_w0_planes, 0.6f, kCols, kOut0,
                                d_y1_ref, n, st, d_rg, false))
            fail("C1 ref G32 row_gate failed");
        ck(cudaStreamSynchronize(st), "C1 ref sync");

        q8::q8_prefill_grp_override(256);
        float* ys_got_a[2] = {d_y0_got, d_y1_got};
        float* ys_got_mix[2] = {d_y0_got, reinterpret_cast<float*>(d_y1_bf16_got)};
        if (!tc.mul_q8_planes_multi(ws2, sc_a, outs2, ys_got_a, 2, kCols, d_x1, n, st))
            fail("C1 G256 miss call failed");
        // Cache HIT on same (ws2, outs2) with different x2, scales, and seg_bf16
        if (!tc.mul_q8_planes_multi(ws2, sc_b, outs2, ys_got_mix, 2, kCols, d_x2, n, st, bf16_mix))
            fail("C1 G256 hit call failed");
        // Single-segment miss (no row_gate) then cache HIT with row_gate + different scale
        ap = tc.prepare_q8_act(n, kCols, kOut0, st);
        if (!ap) fail("C1 prepare_q8_act 2 failed");
        q8::quantize_f32(d_x2, n, kCols, kCols, ap, st);
        if (!tc.mul_q8_prepared(static_cast<int>(q8::kTypeQ8Planes), d_w0_planes, 1.0f, kCols, kOut0,
                                d_y1_got, n, st, nullptr, false))
            fail("C1 G256 single miss failed");
        if (!tc.mul_q8_prepared(static_cast<int>(q8::kTypeQ8Planes), d_w0_planes, 0.6f, kCols, kOut0,
                                d_y1_got, n, st, d_rg, false))
            fail("C1 G256 single hit row_gate failed");
        ck(cudaStreamSynchronize(st), "C1 got sync");

        const auto h_c1_hit_y0 = d_download(d_y0_got, static_cast<size_t>(n) * kOut0);
        const auto h_c1_hit_y1_bf16 = d_download(d_y1_bf16_got, static_cast<size_t>(n) * kOut1);
        check_rel_l2_c(h_c1_hit_y0,
                       d_download(d_y0_ref, static_cast<size_t>(n) * kOut0), "C1_hit_varied_x_scale_fp32");
        check_rel_l2_c(bf16_to_f32(h_c1_hit_y1_bf16),
                       bf16_to_f32(d_download(d_y1_bf16_ref, static_cast<size_t>(n) * kOut1)),
                       "C1_hit_varied_x_scale_bf16");
        check_rel_l2_c(d_download(d_y1_got, static_cast<size_t>(n) * kOut0),
                       d_download(d_y1_ref, static_cast<size_t>(n) * kOut0), "C1_hit_single_row_gate");
        // Verify cache HIT is 0-ULP bit-exact with a fresh post-release cache MISS
        tc.release();
        if (!tc.mul_q8_planes_multi(ws2, sc_b, outs2, ys_got_mix, 2, kCols, d_x2, n, st, bf16_mix))
            fail("C1 fresh post-release G256 call failed");
        ck(cudaStreamSynchronize(st), "C1 fresh sync");
        if (d_download(d_y0_got, static_cast<size_t>(n) * kOut0) != h_c1_hit_y0 ||
            d_download(d_y1_bf16_got, static_cast<size_t>(n) * kOut1) != h_c1_hit_y1_bf16)
            fail("C1 cache HIT output diverged from fresh G256 cache MISS");

        // C2: Arena wrap-around (>8 entries forces reset back to offset 0 with exact numerical parity)
        constexpr int kNumWrap = 10;
        const size_t pbytes = q8::q8_planes_bytes(kOut0, kCols);
        std::vector<uint8_t*> wrap_ws(kNumWrap, nullptr);
        for (int e = 0; e < kNumWrap; ++e) {
            wrap_ws[e] = d_alloc<uint8_t>(pbytes);
            ck(cudaMemcpyAsync(wrap_ws[e], (e & 1) ? d_w1_planes : d_w0_planes, pbytes, cudaMemcpyDeviceToDevice, st),
               "C2 copy wrap weight");
        }
        q8::q8_prefill_grp_override(32);
        const float sc1 = 1.0f;
        const void* pw0 = d_w0_planes;
        const void* pw1 = d_w1_planes;
        if (!tc.mul_q8_planes_multi(&pw0, &sc1, &kOut0, &d_y0_ref, 1, kCols, d_x1, n, st) ||
            !tc.mul_q8_planes_multi(&pw1, &sc1, &kOut1, &d_y1_ref, 1, kCols, d_x1, n, st))
            fail("C2 G32 ref failed");
        ck(cudaStreamSynchronize(st), "C2 ref sync");
        const auto h_ref_w0 = d_download(d_y0_ref, static_cast<size_t>(n) * kOut0);
        const auto h_ref_w1 = d_download(d_y1_ref, static_cast<size_t>(n) * kOut1);

        tc.release();
        q8::q8_prefill_grp_override(256);
        for (int e = 0; e < kNumWrap; ++e) {
            const void* pwe = wrap_ws[e];
            if (!tc.mul_q8_planes_multi(&pwe, &sc1, &kOut0, &d_y0_got, 1, kCols, d_x1, n, st))
                fail("C2 wrap entry failed");
            if (e == 0 || e == 8 || e == 9) {
                ck(cudaStreamSynchronize(st), "C2 wrap sync");
                check_rel_l2_c(d_download(d_y0_got, static_cast<size_t>(n) * kOut0),
                               (e & 1) ? h_ref_w1 : h_ref_w0, "C2_wrap_entry");
            }
        }
        // Re-hit entry 9 (resident after wrap) and re-load entry 0 (evicted by wrap)
        for (int e : {9, 0}) {
            const void* pwe = wrap_ws[e];
            if (!tc.mul_q8_planes_multi(&pwe, &sc1, &kOut0, &d_y0_got, 1, kCols, d_x1, n, st))
                fail("C2 post-wrap check failed");
            ck(cudaStreamSynchronize(st), "C2 post-wrap sync");
            check_rel_l2_c(d_download(d_y0_got, static_cast<size_t>(n) * kOut0),
                           (e & 1) ? h_ref_w1 : h_ref_w0, "C2_post_wrap");
        }
        for (uint8_t* p : wrap_ws) cudaFree(p);

        // C3: Tier default activation (override=-1 + partial tier q8_prefill_grp=256) + rollbacks + requant non-creep
        tc.release();
        const auto saved_td = strata::poly::cuda_detail::active_cuda_tier_defaults();
        strata::poly::cuda_detail::CudaTierDefaults td_part{};
        td_part.cuda_moe_agg = true;
        td_part.dense_q8_requant = true;
        td_part.q8_prefill_grp = 256;
        strata::poly::cuda_detail::set_active_cuda_tier_defaults(td_part);
        q8::q8_prefill_grp_override(-1);
        DenseTc::q8_requant_override(1);
        if (DenseTc::effective_q8_requant_grp(12 /*GGML_TYPE_Q4_K*/, kCols, n) != 32)
            fail("C3 partial-cache tier q8_prefill_grp=256 must NOT creep into effective_q8_requant_grp");
        DenseTc::q8_requant_override(-1);

        if (!tc.mul_q8_planes_multi(&pw0, &sc1, &kOut0, &d_y0_got, 1, kCols, d_x1, n, st))
            fail("C3 tier default G256 failed");
        ck(cudaStreamSynchronize(st), "C3 tier default sync");
        check_rel_l2_c(d_download(d_y0_got, static_cast<size_t>(n) * kOut0), h_ref_w0, "C3_tier_default_g256");

        // Rollback via explicit override(32) -> bit-exact G32
        q8::q8_prefill_grp_override(32);
        if (!tc.mul_q8_planes_multi(&pw0, &sc1, &kOut0, &d_y0_got, 1, kCols, d_x1, n, st))
            fail("C3 override(32) rollback failed");
        ck(cudaStreamSynchronize(st), "C3 ov32 sync");
        if (d_download(d_y0_got, static_cast<size_t>(n) * kOut0) != h_ref_w0)
            fail("C3 override(32) did not roll back bit-exact to G32");

        // Rollback via STRATA_CUDA_AUTOTUNE=0 -> bit-exact G32
        q8::q8_prefill_grp_override(-1);
        strata::poly::cuda_detail::set_cuda_autotune_override_for_test(0);
        if (!tc.mul_q8_planes_multi(&pw0, &sc1, &kOut0, &d_y0_got, 1, kCols, d_x1, n, st))
            fail("C3 autotune=0 rollback failed");
        ck(cudaStreamSynchronize(st), "C3 at0 sync");
        if (d_download(d_y0_got, static_cast<size_t>(n) * kOut0) != h_ref_w0)
            fail("C3 autotune=0 did not roll back bit-exact to G32");
        strata::poly::cuda_detail::set_cuda_autotune_override_for_test(-1);
        strata::poly::cuda_detail::set_active_cuda_tier_defaults(saved_td);

        // C4: clear_pretransposed_scales() invalidates reused GPU address + cross-stream fail-closed to G32
        tc.release();
        uint8_t* d_w_reuse = d_alloc<uint8_t>(pbytes);
        ck(cudaMemcpyAsync(d_w_reuse, d_w0_planes, pbytes, cudaMemcpyDeviceToDevice, st), "C4 init w0");
        q8::q8_prefill_grp_override(256);
        const void* preuse = d_w_reuse;
        if (!tc.mul_q8_planes_multi(&preuse, &sc1, &kOut0, &d_y0_got, 1, kCols, d_x1, n, st))
            fail("C4 initial w0 call failed");
        ck(cudaStreamSynchronize(st), "C4 w0 sync");
        check_rel_l2_c(d_download(d_y0_got, static_cast<size_t>(n) * kOut0), h_ref_w0, "C4_reuse_w0");

        // Overwrite same GPU address with w1 and invalidate via clear_pretransposed_scales()
        ck(cudaMemcpyAsync(d_w_reuse, d_w1_planes, pbytes, cudaMemcpyDeviceToDevice, st), "C4 overwrite w1");
        tc.clear_pretransposed_scales();
        if (!tc.mul_q8_planes_multi(&preuse, &sc1, &kOut0, &d_y0_got, 1, kCols, d_x1, n, st))
            fail("C4 post-invalidate w1 call failed");
        ck(cudaStreamSynchronize(st), "C4 w1 sync");
        const auto h_got_w1 = d_download(d_y0_got, static_cast<size_t>(n) * kOut0);
        check_rel_l2_c(h_got_w1, h_ref_w1, "C4_reuse_w1_after_invalidate");
        {
            double diff_old = 0.0, den_old = 0.0;
            for (size_t i = 0; i < h_got_w1.size(); ++i) {
                const double d = static_cast<double>(h_got_w1[i]) - static_cast<double>(h_ref_w0[i]);
                diff_old += d * d;
                den_old += static_cast<double>(h_ref_w0[i]) * static_cast<double>(h_ref_w0[i]);
            }
            if (std::sqrt(diff_old / std::max(den_old, 1e-12)) < 0.5)
                fail("C4 clear_pretransposed_scales() served stale w0 cache entry");
        }

        // Cross-stream fail-closed: cache is owned by `st`; calling on `st2 != st` must fall back to G32 cleanly.
        cudaStream_t st2 = nullptr;
        ck(cudaStreamCreate(&st2), "C4 create st2");
        if (!tc.mul_q8_planes_multi(&preuse, &sc1, &kOut0, &d_y1_got, 1, kCols, d_x1, n, st2))
            fail("C4 cross-stream fallback call failed");
        ck(cudaStreamSynchronize(st2), "C4 st2 sync");
        ck(cudaStreamSynchronize(st), "C4 st sync");
        if (d_download(d_y1_got, static_cast<size_t>(n) * kOut0) != h_ref_w1)
            fail("C4 cross-stream call did not fail closed to G32");
        ck(cudaStreamDestroy(st2), "C4 destroy st2");

        tc.release();
        if (tc.has_scratch()) fail("C4 release() left transient scratch allocated");
        cudaFree(d_w_reuse);
        cudaFree(d_x1); cudaFree(d_x2); cudaFree(d_rg);
        cudaFree(d_y0_ref); cudaFree(d_y1_ref); cudaFree(d_y1_bf16_ref);
        cudaFree(d_y0_got); cudaFree(d_y1_got); cudaFree(d_y1_bf16_got);
    }

    q8::q8_prefill_grp_override(-1);
    q8::q8_tc_override(-1);
    cudaFree(d_w0_raw); cudaFree(d_w1_raw); cudaFree(d_w0_planes); cudaFree(d_w1_planes);
    std::printf("[PASS] (h) sm89 on-the-fly q8_planes -> G256 (n=1024/2048/4096, multi-entry arena HIT/wrap/invalidate/cross-stream, tier default+rollbacks, 0 B release)\n");
}

}  // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("prefill_q8_gemm_test: no CUDA GPU (SKIP)\n");
        return 77;
    }
    if (!q8::q8_tc_device_supported()) {
        std::printf("prefill_q8_gemm_test: GPU < SM80 (SKIP)\n");
        return 77;
    }
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(20261209u);

    test_w8a8_q8_gemm(rng, st);
    test_w8a8_q8_tma_bk64(rng, st);
    test_inplace_q8_planes_repack(rng, st);
    test_q8_planes_mmvq_decode(rng, st);
    test_qsa_prompt_union(rng, st);
    test_kv_q8_finite_scale_guard(rng, st);
    test_gr_norm_rs_q8_planes_and_prepared(rng, st);
    test_grp_gemm_g128_g256(rng, st);
    test_sm89_onthefly_g256(rng, st);
    if (do_bench) run_microbench(rng, st);

    ck(cudaStreamDestroy(st), "destroy stream");
    std::printf("prefill_q8_gemm_test: ALL PASS\n");
    return 0;
}
