// src/poly/nvfp4_ada_test.cu - Parity, overflow-proof adversarial, CUDA Graph capture/replay,
// and policy/rollback unit tests for Ada Lovelace (sm_89) native open-source NVFP4 kernels.
#include "cuda_hw_topo.hpp"
#include "mmq.hpp"
#include "mmq_nvfp4_ada.hpp"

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

namespace {

using namespace strata::poly;

constexpr int kTypeNvfp4 = 40;
constexpr int kBlock = nvfp4_ada::kBlock;
constexpr int kBlockBytes = nvfp4_ada::kBlockBytes;

struct BlockNvfp4 {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(BlockNvfp4) == 36, "block_nvfp4 layout");

int g_fails = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
            ++g_fails;                                                                          \
        }                                                                                       \
    } while (0)

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

float ue4m3_to_f32_host(uint8_t b) {
    if (b == 0u || b >= 0x7Fu) return 0.0f;
    if (b < 8u) return static_cast<float>(b) * (1.0f / 512.0f);
    const uint32_t bits = (static_cast<uint32_t>((b >> 3) + 120u) << 23) | (static_cast<uint32_t>(b & 7u) << 20);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint8_t f32_to_ue4m3_host(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    uint8_t best = 0u;
    float best_err = std::numeric_limits<float>::infinity();
    for (int code = 1; code < 0x7F; ++code) {
        const float val = ue4m3_to_f32_host(static_cast<uint8_t>(code));
        const float err = std::fabs(val - v);
        if (err < best_err) {
            best_err = err;
            best = static_cast<uint8_t>(code);
        }
    }
    return best;
}

constexpr float kE2M1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

uint8_t quant_e2m1_host(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = std::fabs(v);
    uint8_t best = 0u;
    float best_err = std::fabs(a - kE2M1Mag[0]);
    for (uint8_t c = 1; c < 8; ++c) {
        const float err = std::fabs(a - kE2M1Mag[c]);
        if (err < best_err) {
            best_err = err;
            best = c;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

float e2m1_val_host(uint8_t code) {
    const float m = kE2M1Mag[code & 7u];
    return (code & 8u) ? -m : m;
}

// Quantize row-major FP32 weights [rows, cols] into block_nvfp4 (with ModelOpt 1x16 scales) and also produce
// exact FP64 dequantized weights matching the block_nvfp4 representation bit-for-bit.
void quantize_weights_nvfp4(const std::vector<float>& src, int rows, int cols, float w_scale,
                            std::vector<BlockNvfp4>& out_blk, std::vector<double>& out_deq) {
    const int n_kb = cols / kBlock;
    out_blk.assign(static_cast<size_t>(rows) * n_kb, BlockNvfp4{});
    out_deq.assign(static_cast<size_t>(rows) * cols, 0.0);
    const float inv_ws = (w_scale != 0.0f) ? (1.0f / w_scale) : 1.0f;

    for (int r = 0; r < rows; ++r) {
        for (int kb = 0; kb < n_kb; ++kb) {
            BlockNvfp4 b{};
            for (int sb = 0; sb < 4; ++sb) {
                float amax = 0.0f;
                const int k0 = kb * kBlock + sb * 16;
                for (int i = 0; i < 16; ++i) {
                    amax = std::max(amax, std::fabs(src[static_cast<size_t>(r) * cols + k0 + i] * inv_ws));
                }
                const uint8_t d_code = f32_to_ue4m3_host(amax / 6.0f);
                b.d[sb] = d_code;
                const float d_val = ue4m3_to_f32_host(d_code);
                const float inv_d = (d_val > 0.0f) ? (1.0f / d_val) : 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const float v_lo = src[static_cast<size_t>(r) * cols + k0 + j] * inv_ws * inv_d;
                    const float v_hi = src[static_cast<size_t>(r) * cols + k0 + j + 8] * inv_ws * inv_d;
                    const uint8_t q_lo = quant_e2m1_host(v_lo);
                    const uint8_t q_hi = quant_e2m1_host(v_hi);
                    b.qs[8 * sb + j] = static_cast<uint8_t>((q_lo & 0xFu) | ((q_hi & 0xFu) << 4));
                    out_deq[static_cast<size_t>(r) * cols + k0 + j] =
                        static_cast<double>(e2m1_val_host(q_lo)) * static_cast<double>(d_val) * w_scale;
                    out_deq[static_cast<size_t>(r) * cols + k0 + j + 8] =
                        static_cast<double>(e2m1_val_host(q_hi)) * static_cast<double>(d_val) * w_scale;
                }
            }
            out_blk[static_cast<size_t>(r) * n_kb + kb] = b;
        }
    }
}

uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

double swiglu_clamp_f64(double raw_g, double raw_u, double gs, double us, double limit) {
    const double g = std::min(raw_g * gs, limit);
    const double u = std::min(std::max(raw_u * us, -limit), limit);
    if (g < -88.0) return 0.0;
    return (g / (1.0 + std::exp(-g))) * u;
}

struct ErrMetrics {
    double cos_sim = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    int non_finite = 0;
};

ErrMetrics compare_f64(const std::vector<float>& got, const std::vector<double>& ref) {
    ErrMetrics m{};
    double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float gf = got[i];
        if (!std::isfinite(gf)) {
            ++m.non_finite;
            continue;
        }
        const double g = static_cast<double>(gf);
        const double r = ref[i];
        const double e = g - r;
        dot += g * r;
        ng += g * g;
        nr += r * r;
        diff2 += e * e;
        m.max_abs = std::max(m.max_abs, std::fabs(e));
    }
    m.cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : (diff2 == 0.0 ? 1.0 : 0.0);
    m.rel_l2 = (nr > 0.0) ? std::sqrt(diff2 / nr) : std::sqrt(diff2);
    return m;
}

void fill_activations(std::mt19937& rng, std::vector<float>& x, int M, int K, const char* dist) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    x.resize(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < x.size(); ++i) {
        float v = nd(rng);
        if (std::strcmp(dist, "heavy_tail") == 0) {
            if (ud(rng) < 0.01f) v *= 12.0f;
        } else if (std::strcmp(dist, "extreme_1e20") == 0) {
            v *= 1.0e20f;
        }
        x[i] = v;
    }
}

void test_policy_and_rollback_pure() {
    using cuda_detail::CudaTierDefaults;
    CudaTierDefaults d_on{};
    d_on.nvfp4_gpu_group = true;
    d_on.nvfp4_fast = true;
    CudaTierDefaults d_off{};
    d_off.nvfp4_gpu_group = false;
    d_off.nvfp4_fast = true;

    // Hardware & SM120 exclusion gates
    CHECK(!nvfp4_ada::resolve_active(1, "w4a16", nullptr, true, /*device_ok=*/false, /*x2_built=*/false, d_on));
    CHECK(!nvfp4_ada::resolve_active(1, "w4a16", nullptr, true, /*device_ok=*/true, /*x2_built=*/true, d_on));

    // Override precedence
    CHECK(nvfp4_ada::resolve_active(1, "off", "0", false, true, false, d_off));
    CHECK(!nvfp4_ada::resolve_active(0, "w4a16", nullptr, true, true, false, d_on));

    // STRATA_POLY_NVFP4_FAST falsy atomic rollback ("0", "false", "off", "no") vs truthy ("1", "true", "on")
    for (const char* falsy : {"0", "false", "FALSE", "off", "OFF", "no", "NO"}) {
        CHECK(!nvfp4_ada::resolve_active(-1, "w4a16", falsy, true, true, false, d_on));
        CHECK(!nvfp4_ada::resolve_active(-1, nullptr, falsy, true, true, false, d_on));
    }
    for (const char* truthy : {"1", "true", "on", "yes"}) {
        CHECK(nvfp4_ada::resolve_active(-1, "w4a16", truthy, true, true, false, d_on));
        CHECK(nvfp4_ada::resolve_active(-1, nullptr, truthy, true, true, false, d_on));
    }

    // STRATA_PREFILL_NVFP4 explicit values
    CHECK(nvfp4_ada::resolve_active(-1, "w4a16", nullptr, false, true, false, d_off));
    CHECK(!nvfp4_ada::resolve_active(-1, "off", nullptr, true, true, false, d_on));
    CHECK(!nvfp4_ada::resolve_active(-1, "fp16", nullptr, true, true, false, d_on));
    CHECK(!nvfp4_ada::resolve_active(-1, "w4a8", nullptr, true, true, false, d_on));
    CHECK(!nvfp4_ada::resolve_active(-1, "w4a4x2", nullptr, true, true, false, d_on));

    // Auto default: gated on autotune && nvfp4_gpu_group && nvfp4_fast
    CHECK(nvfp4_ada::resolve_active(-1, nullptr, nullptr, true, true, false, d_on));
    CHECK(nvfp4_ada::resolve_active(-1, "", "", true, true, false, d_on));
    CHECK(!nvfp4_ada::resolve_active(-1, nullptr, nullptr, false, true, false, d_on));
    CHECK(!nvfp4_ada::resolve_active(-1, nullptr, nullptr, true, true, false, d_off));
    CudaTierDefaults d_nofast = d_on;
    d_nofast.nvfp4_fast = false;
    CHECK(!nvfp4_ada::resolve_active(-1, nullptr, nullptr, true, true, false, d_nofast));

    // Packed buffer byte size parity with Mmq::q8_bytes
    for (int m : {1, 7, 16, 64, 129}) {
        for (int k : {64, 128, 512, 2048}) {
            CHECK(nvfp4_ada::dense_xq_bytes(m, k) == Mmq::q8_bytes(m, k));
        }
    }
    std::printf("[PASS] policy_and_rollback_pure\n");
}

void test_dense_gemm(cudaStream_t st) {
    std::mt19937 rng(42);
    struct Shape { int N; int K; };
    const Shape shapes[] = {{1024, 2048}, {2048, 512}, {6144, 2048}, {133, 192}};
    const int ms[] = {1, 7, 16, 64, 129, 512};
    const float w_scale = 1.2e-4f;

    for (const Shape& sh : shapes) {
        std::normal_distribution<float> wdist(0.0f, 0.02f);
        std::vector<float> hw_raw(static_cast<size_t>(sh.N) * sh.K);
        for (float& v : hw_raw) v = wdist(rng);
        std::vector<BlockNvfp4> hw_blk;
        std::vector<double> hw_deq;
        quantize_weights_nvfp4(hw_raw, sh.N, sh.K, w_scale, hw_blk, hw_deq);

        void* d_w = nullptr;
        ck(cudaMalloc(&d_w, hw_blk.size() * sizeof(BlockNvfp4)), "d_w");
        ck(cudaMemcpy(d_w, hw_blk.data(), hw_blk.size() * sizeof(BlockNvfp4), cudaMemcpyHostToDevice), "h2d d_w");

        for (int M : ms) {
            if (sh.N == 6144 && (M == 7 || M == 129)) continue;  // keep runtime fast while covering all M
            const char* dists[] = {"gaussian", "heavy_tail"};
            for (const char* dist : dists) {
                std::vector<float> hx;
                fill_activations(rng, hx, M, sh.K, dist);
                // Force row 0 (when M >= 4) to all-zeros to verify zero-row handling!
                if (M >= 4) std::fill(hx.begin(), hx.begin() + sh.K, 0.0f);

                std::vector<double> ref(static_cast<size_t>(M) * sh.N, 0.0);
                for (int m = 0; m < M; ++m) {
                    for (int n = 0; n < sh.N; ++n) {
                        double acc = 0.0;
                        const float* xr = hx.data() + static_cast<size_t>(m) * sh.K;
                        const double* wr = hw_deq.data() + static_cast<size_t>(n) * sh.K;
                        for (int k = 0; k < sh.K; ++k) acc += static_cast<double>(xr[k]) * wr[k];
                        ref[static_cast<size_t>(m) * sh.N + n] = acc;
                    }
                }

                float *d_x = nullptr, *d_y = nullptr;
                void* d_xq = nullptr;
                const size_t xq_b = nvfp4_ada::dense_xq_bytes(M, sh.K);
                ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "d_x");
                ck(cudaMalloc(&d_y, ref.size() * sizeof(float)), "d_y");
                ck(cudaMalloc(&d_xq, xq_b), "d_xq");
                ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");

                CHECK(nvfp4_ada::dense_gemm_f32(d_w, w_scale, d_x, d_y, M, sh.N, sh.K, st, d_xq, xq_b));
                ck(cudaStreamSynchronize(st), "sync dense_f32");
                std::vector<float> hy(ref.size());
                ck(cudaMemcpy(hy.data(), d_y, hy.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y");

                const ErrMetrics em = compare_f64(hy, ref);
                if (em.non_finite != 0 || em.cos_sim < 0.99999 || em.rel_l2 > 2e-3) {
                    std::fprintf(stderr, "DENSE M=%d N=%d K=%d dist=%s cos=%.8f rel=%.3e nf=%d\n",
                                 M, sh.N, sh.K, dist, em.cos_sim, em.rel_l2, em.non_finite);
                }
                CHECK(em.non_finite == 0);
                CHECK(em.cos_sim >= 0.99999);
                CHECK(em.rel_l2 <= 2e-3);
                if (M >= 4) {
                    for (int n = 0; n < sh.N; ++n) CHECK(hy[n] == 0.0f);
                }

                // Also verify pre-packed dense_gemm_f16 path matches
                CHECK(nvfp4_ada::quantize_f32(d_x, nullptr, d_xq, sh.K, sh.K, M, st));
                CHECK(nvfp4_ada::dense_gemm_f16(d_w, w_scale, d_xq, d_y, M, sh.N, sh.K, st));
                ck(cudaStreamSynchronize(st), "sync dense_f16");
                std::vector<float> hy16(ref.size());
                ck(cudaMemcpy(hy16.data(), d_y, hy16.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y16");
                if (M <= 4) {
                    CHECK(std::memcmp(hy.data(), hy16.data(), hy.size() * sizeof(float)) == 0);
                } else {
                    // TC path may use Split-K atomicAdd whose FP32 reduction order differs by 1-2 ULP across runs.
                    std::vector<double> hy_d(hy.begin(), hy.end());
                    const ErrMetrics em_eq = compare_f64(hy16, hy_d);
                    CHECK(em_eq.non_finite == 0);
                    CHECK(em_eq.cos_sim >= 0.9999999);
                    CHECK(em_eq.rel_l2 <= 1e-5);
                }

                ck(cudaFree(d_xq), "free xq");
                ck(cudaFree(d_y), "free y");
                ck(cudaFree(d_x), "free x");
            }
        }
        ck(cudaFree(d_w), "free d_w");
    }

    // Adversarial extreme overflow test: |x| = 1e20 AND worst-case max weight (UE4M3=448, E2M1=6.0)
    {
        const int M = 19, N = 256, K = 512;
        std::vector<BlockNvfp4> hw_blk(static_cast<size_t>(N) * (K / kBlock));
        std::vector<double> hw_deq(static_cast<size_t>(N) * K, 0.0);
        for (int n = 0; n < N; ++n) {
            for (int kb = 0; kb < K / kBlock; ++kb) {
                BlockNvfp4 b{};
                for (int sb = 0; sb < 4; ++sb) {
                    b.d[sb] = 0x7Eu;  // max UE4M3 = 448.0
                    for (int j = 0; j < 8; ++j) {
                        // +6.0 (0x7) on all positive values -> maximal partial sum accumulation!
                        b.qs[8 * sb + j] = 0x77u;
                        const int k0 = kb * kBlock + sb * 16;
                        hw_deq[static_cast<size_t>(n) * K + k0 + j] = 448.0 * 6.0 * w_scale;
                        hw_deq[static_cast<size_t>(n) * K + k0 + j + 8] = 448.0 * 6.0 * w_scale;
                    }
                }
                hw_blk[static_cast<size_t>(n) * (K / kBlock) + kb] = b;
            }
        }
        std::vector<float> hx;
        fill_activations(rng, hx, M, K, "extreme_1e20");
        for (float& v : hx) v = std::fabs(v);  // all positive -> worst-case FP16 sum without cancellation!

        std::vector<double> ref(static_cast<size_t>(M) * N, 0.0);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += static_cast<double>(hx[static_cast<size_t>(m) * K + k]) * hw_deq[static_cast<size_t>(n) * K + k];
                ref[static_cast<size_t>(m) * N + n] = acc;
            }
        }

        void* d_w = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        ck(cudaMalloc(&d_w, hw_blk.size() * sizeof(BlockNvfp4)), "adv w");
        ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "adv x");
        ck(cudaMalloc(&d_y, ref.size() * sizeof(float)), "adv y");
        ck(cudaMemcpy(d_w, hw_blk.data(), hw_blk.size() * sizeof(BlockNvfp4), cudaMemcpyHostToDevice), "h2d adv w");
        ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d adv x");

        // Also exercises internal cached scratch path (xq_scratch == nullptr)
        CHECK(nvfp4_ada::dense_gemm_f32(d_w, w_scale, d_x, d_y, M, N, K, st));
        ck(cudaStreamSynchronize(st), "sync adv");
        std::vector<float> hy(ref.size());
        ck(cudaMemcpy(hy.data(), d_y, hy.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h adv y");
        const ErrMetrics em = compare_f64(hy, ref);
        CHECK(em.non_finite == 0);
        CHECK(em.cos_sim >= 0.99999);
        CHECK(em.rel_l2 <= 2e-3);

        ck(cudaFree(d_y), "free adv y");
        ck(cudaFree(d_x), "free adv x");
        ck(cudaFree(d_w), "free adv w");
        nvfp4_ada::release_scratch(st);
    }
    // Adversarial extreme overflow test 2: |x| = 2.5e37 (>= 2^124) x all-zero weight rows
    // verifies back_out * 16.0f stays finite (no 0 * +Inf = NaN) on both dense_gemm_f32 and mul.
    {
        const int M = 16, N = 128, K = 256;
        std::vector<BlockNvfp4> hw_zero(static_cast<size_t>(N) * (K / kBlock), BlockNvfp4{});
        std::vector<float> hx(static_cast<size_t>(M) * K, 2.5e37f);
        void *d_w = nullptr, *d_xq = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        const size_t xq_b = nvfp4_ada::dense_xq_bytes(M, K);
        ck(cudaMalloc(&d_w, hw_zero.size() * sizeof(BlockNvfp4)), "z w");
        ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "z x");
        ck(cudaMalloc(&d_y, static_cast<size_t>(M) * N * sizeof(float)), "z y");
        ck(cudaMalloc(&d_xq, xq_b), "z xq");
        ck(cudaMemcpy(d_w, hw_zero.data(), hw_zero.size() * sizeof(BlockNvfp4), cudaMemcpyHostToDevice), "h2d zw");
        ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d zx");

        CHECK(nvfp4_ada::dense_gemm_f32(d_w, 1.0f, d_x, d_y, M, N, K, st, d_xq, xq_b));
        ck(cudaStreamSynchronize(st), "sync z dense");
        std::vector<float> hy(static_cast<size_t>(M) * N, 1.0f);
        ck(cudaMemcpy(hy.data(), d_y, hy.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h zy");
        int nf = 0;
        for (float v : hy) {
            if (!std::isfinite(v)) ++nf;
            CHECK(v == 0.0f);
        }
        CHECK(nf == 0);

        CHECK(nvfp4_ada::quantize_f32(d_x, nullptr, d_xq, K, K, M, st));
        CHECK(nvfp4_ada::mul(d_w, N, K, 0, 1, d_xq, nullptr, nullptr, M, M, d_y, N, st, nullptr));
        ck(cudaStreamSynchronize(st), "sync z mul");
        ck(cudaMemcpy(hy.data(), d_y, hy.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h zmy");
        nf = 0;
        for (float v : hy) {
            if (!std::isfinite(v)) ++nf;
            CHECK(v == 0.0f);
        }
        CHECK(nf == 0);

        // Input validation guards: 2B-misaligned xq & multi-matrix mul without bounds must return false
        uint8_t* bad_xq = static_cast<uint8_t*>(d_xq) + 2;
        CHECK(!nvfp4_ada::quantize_f32(d_x, nullptr, bad_xq, K, K, M, st));
        CHECK(!nvfp4_ada::mul(d_w, N, K, 0, 1, bad_xq, nullptr, nullptr, M, M, d_y, N, st, nullptr));
        CHECK(!nvfp4_ada::mul(d_w, N, K, hw_zero.size() * sizeof(BlockNvfp4), 2, d_xq, nullptr, nullptr, M, M, d_y, N,
                              st, nullptr));
        int64_t dummy_at = 0;
        int32_t dummy_i32 = 0;
        uint32_t dummy_u32 = 0;
        CHECK(!nvfp4_ada::mul_at_flat_swiglu(d_w, &dummy_at, 64, K, bad_xq, &dummy_i32, &dummy_u32, &dummy_i32, 1, M,
                                             d_y, 64, 7.0f, 1.0f, 1.0f, nullptr, nullptr, st, nullptr));

        ck(cudaFree(d_xq), "f"); ck(cudaFree(d_y), "f"); ck(cudaFree(d_x), "f"); ck(cudaFree(d_w), "f");
    }
    std::printf("[PASS] dense_gemm (gaussian + heavy_tail + adversarial 1e20 & 2.5e37x0 + zero rows + guards)\n");
}

void test_moe_prefill(cudaStream_t st) {
    std::mt19937 rng(123);
    const int n_expert = 16, n_used = 4, n_tok = 97, n_embd = 512, n_ff = 256;
    const int rr = n_tok * n_used;
    const size_t gu_row = static_cast<size_t>(n_embd / kBlock) * kBlockBytes;
    const size_t d_row = static_cast<size_t>(n_ff / kBlock) * kBlockBytes;
    const size_t gu_bytes = static_cast<size_t>(n_ff) * gu_row;
    const size_t down_bytes = static_cast<size_t>(n_embd) * d_row;
    const size_t slot_stride = ((2 * gu_bytes + down_bytes + 255u) / 256u) * 256u;

    std::vector<uint8_t> h_pool(static_cast<size_t>(n_expert) * slot_stride, 0u);
    std::vector<int64_t> h_at(n_expert);
    std::vector<std::vector<double>> g_deq(n_expert), u_deq(n_expert), d_deq(n_expert);
    std::vector<float> h_gs(n_expert), h_us(n_expert), h_ds(n_expert);
    std::normal_distribution<float> wdist(0.0f, 0.05f);
    std::uniform_real_distribution<float> sdist(0.5f, 1.5f);

    for (int e = 0; e < n_expert; ++e) {
        h_at[e] = static_cast<int64_t>(e * slot_stride);
        h_gs[e] = sdist(rng);
        h_us[e] = sdist(rng);
        h_ds[e] = sdist(rng);

        std::vector<float> raw_g(static_cast<size_t>(n_ff) * n_embd), raw_u(static_cast<size_t>(n_ff) * n_embd);
        std::vector<float> raw_d(static_cast<size_t>(n_embd) * n_ff);
        for (float& v : raw_g) v = wdist(rng);
        for (float& v : raw_u) v = wdist(rng);
        for (float& v : raw_d) v = wdist(rng);

        std::vector<BlockNvfp4> bg, bu, bd;
        quantize_weights_nvfp4(raw_g, n_ff, n_embd, 1.0f, bg, g_deq[e]);
        quantize_weights_nvfp4(raw_u, n_ff, n_embd, 1.0f, bu, u_deq[e]);
        quantize_weights_nvfp4(raw_d, n_embd, n_ff, 1.0f, bd, d_deq[e]);

        uint8_t* slot = h_pool.data() + h_at[e];
        std::memcpy(slot, bg.data(), gu_bytes);
        std::memcpy(slot + gu_bytes, bu.data(), gu_bytes);
        std::memcpy(slot + 2 * gu_bytes, bd.data(), down_bytes);
    }

    std::vector<float> hx;
    fill_activations(rng, hx, n_tok, n_embd, "heavy_tail");
    std::vector<uint16_t> hx_bf16(hx.size());
    std::vector<float> hx_bf16_f32(hx.size());
    for (size_t i = 0; i < hx.size(); ++i) {
        hx_bf16[i] = f32_to_bf16_rn(hx[i]);
        hx_bf16_f32[i] = bf16_to_f32(hx_bf16[i]);
    }

    std::vector<int32_t> h_ids(rr);
    std::vector<float> h_wts(rr);
    std::uniform_int_distribution<int> edist(0, n_expert - 1);
    for (int t = 0; t < n_tok; ++t) {
        for (int u = 0; u < n_used; ++u) {
            h_ids[t * n_used + u] = (edist(rng) + u) % n_expert;
            h_wts[t * n_used + u] = 0.25f * (1.0f + 0.1f * u);
        }
    }

    const int max_tiles = std::min(rr, n_expert + (rr + 63) / 64);
    uint8_t* d_pool = nullptr;
    int64_t* d_at = nullptr;
    int32_t *d_ids = nullptr, *d_bounds = nullptr, *d_offsets = nullptr, *d_tok = nullptr, *d_ex = nullptr, *d_ntiles = nullptr;
    uint32_t* d_tiles = nullptr;
    float *d_wts = nullptr, *d_row_w = nullptr, *d_gs = nullptr, *d_us = nullptr, *d_ds = nullptr;
    float *d_x = nullptr, *d_hx = nullptr, *d_gu = nullptr, *d_fo = nullptr;
    uint16_t* d_x_bf16 = nullptr;
    void *d_mq = nullptr, *d_mq2 = nullptr;

    ck(cudaMalloc(&d_pool, h_pool.size()), "pool");
    ck(cudaMalloc(&d_at, h_at.size() * sizeof(int64_t)), "at");
    ck(cudaMalloc(&d_ids, rr * sizeof(int32_t)), "ids");
    ck(cudaMalloc(&d_wts, rr * sizeof(float)), "wts");
    ck(cudaMalloc(&d_bounds, (n_expert + 1) * sizeof(int32_t)), "bounds");
    ck(cudaMalloc(&d_offsets, n_expert * sizeof(int32_t)), "offsets");
    ck(cudaMalloc(&d_tok, rr * sizeof(int32_t)), "tok");
    ck(cudaMalloc(&d_row_w, rr * sizeof(float)), "row_w");
    ck(cudaMalloc(&d_ex, rr * sizeof(int32_t)), "ex");
    ck(cudaMalloc(&d_tiles, max_tiles * sizeof(uint32_t)), "tiles");
    ck(cudaMalloc(&d_ntiles, sizeof(int32_t)), "ntiles");
    ck(cudaMalloc(&d_gs, n_expert * sizeof(float)), "gs");
    ck(cudaMalloc(&d_us, n_expert * sizeof(float)), "us");
    ck(cudaMalloc(&d_ds, n_expert * sizeof(float)), "ds");
    ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "x");
    ck(cudaMalloc(&d_x_bf16, hx_bf16.size() * sizeof(uint16_t)), "x_bf16");
    ck(cudaMalloc(&d_hx, static_cast<size_t>(rr) * n_ff * sizeof(float)), "hx");
    ck(cudaMalloc(&d_gu, static_cast<size_t>(rr) * 2 * n_ff * sizeof(float)), "gu");
    ck(cudaMalloc(&d_fo, static_cast<size_t>(n_tok) * n_embd * sizeof(float)), "fo");
    ck(cudaMalloc(&d_mq, nvfp4_ada::dense_xq_bytes(n_tok, n_embd)), "mq");
    ck(cudaMalloc(&d_mq2, nvfp4_ada::dense_xq_bytes(rr, n_ff)), "mq2");

    ck(cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice), "h2d pool");
    ck(cudaMemcpy(d_at, h_at.data(), h_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice), "h2d at");
    ck(cudaMemcpy(d_ids, h_ids.data(), rr * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids");
    ck(cudaMemcpy(d_wts, h_wts.data(), rr * sizeof(float), cudaMemcpyHostToDevice), "h2d wts");
    ck(cudaMemcpy(d_gs, h_gs.data(), n_expert * sizeof(float), cudaMemcpyHostToDevice), "h2d gs");
    ck(cudaMemcpy(d_us, h_us.data(), n_expert * sizeof(float), cudaMemcpyHostToDevice), "h2d us");
    ck(cudaMemcpy(d_ds, h_ds.data(), n_expert * sizeof(float), cudaMemcpyHostToDevice), "h2d ds");
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
    ck(cudaMemcpy(d_x_bf16, hx_bf16.data(), hx_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d x_bf16");

    const float limits[2] = {7.0f, std::numeric_limits<float>::infinity()};
    for (int use_bf16 = 0; use_bf16 < 2; ++use_bf16) {
        const std::vector<float>& x_ref = use_bf16 ? hx_bf16_f32 : hx;
        for (float lim : limits) {
            std::vector<double> ref_fo(static_cast<size_t>(n_tok) * n_embd, 0.0);
            for (int t = 0; t < n_tok; ++t) {
                for (int u = 0; u < n_used; ++u) {
                    const int e = h_ids[t * n_used + u];
                    const double wt = static_cast<double>(h_wts[t * n_used + u]) * static_cast<double>(h_ds[e]);
                    std::vector<double> h_mid(n_ff);
                    for (int f = 0; f < n_ff; ++f) {
                        double rg = 0.0, ru = 0.0;
                        for (int k = 0; k < n_embd; ++k) {
                            const double xv = static_cast<double>(x_ref[static_cast<size_t>(t) * n_embd + k]);
                            rg += xv * g_deq[e][static_cast<size_t>(f) * n_embd + k];
                            ru += xv * u_deq[e][static_cast<size_t>(f) * n_embd + k];
                        }
                        h_mid[f] = swiglu_clamp_f64(rg, ru, h_gs[e], h_us[e], lim);
                    }
                    for (int c = 0; c < n_embd; ++c) {
                        double acc = 0.0;
                        for (int f = 0; f < n_ff; ++f) acc += h_mid[f] * d_deq[e][static_cast<size_t>(c) * n_ff + f];
                        ref_fo[static_cast<size_t>(t) * n_embd + c] += acc * wt;
                    }
                }
            }

            // 1) Fused flat SwiGLU + flat scatter path
            ck(cudaMemsetAsync(d_fo, 0, ref_fo.size() * sizeof(float), st), "zero fo");
            CHECK(nvfp4_ada::group_route(d_ids, d_wts, d_ds, n_expert, n_used, n_tok, d_bounds, d_offsets, d_tok,
                                         d_row_w, d_ex, d_tiles, d_ntiles, max_tiles, st));
            if (use_bf16) {
                CHECK(nvfp4_ada::quantize_bf16(d_x_bf16, nullptr, d_mq, n_embd, n_embd, n_tok, st));
            } else {
                CHECK(nvfp4_ada::quantize_f32(d_x, nullptr, d_mq, n_embd, n_embd, n_tok, st));
            }
            CHECK(nvfp4_ada::mul_at_flat_swiglu(d_pool, d_at, n_ff, n_embd, d_mq, d_bounds, d_tiles, d_ntiles,
                                                max_tiles, n_tok, d_hx, n_ff, lim, 1.0f, 1.0f, d_gs, d_us, st, d_tok));
            CHECK(nvfp4_ada::quantize_f32(d_hx, nullptr, d_mq2, n_ff, n_ff, rr, st));
            CHECK(nvfp4_ada::mul_at_scatter_flat(d_pool + 2 * gu_bytes, d_at, n_embd, n_ff, d_mq2, d_bounds, d_tiles,
                                                 d_ntiles, max_tiles, d_tok, d_row_w, rr, d_fo, n_embd, st, nullptr));
            ck(cudaStreamSynchronize(st), "sync moe prefill flat");

            std::vector<float> got_fo(ref_fo.size());
            ck(cudaMemcpy(got_fo.data(), d_fo, got_fo.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h fo");
            const ErrMetrics em = compare_f64(got_fo, ref_fo);
            CHECK(em.non_finite == 0);
            CHECK(em.cos_sim >= 0.99999);
            CHECK(em.rel_l2 <= 2e-3);

            // 2) Unfused fallback path: mul_at_flat + swiglu_quantize + mul_at_scatter_flat
            if (use_bf16 == 0) {
                ck(cudaMemsetAsync(d_fo, 0, ref_fo.size() * sizeof(float), st), "zero fo2");
                CHECK(nvfp4_ada::mul_at_flat(d_pool, d_at, 2 * n_ff, n_embd, d_mq, d_bounds, d_tiles, d_ntiles,
                                             max_tiles, nullptr, n_tok, d_gu, 2 * n_ff, st, d_tok));
                CHECK(nvfp4_ada::swiglu_quantize(d_gu, d_mq2, n_ff, rr, lim, 1.0f, 1.0f, d_ex, d_gs, d_us, st));
                CHECK(nvfp4_ada::mul_at_scatter_flat(d_pool + 2 * gu_bytes, d_at, n_embd, n_ff, d_mq2, d_bounds,
                                                     d_tiles, d_ntiles, max_tiles, d_tok, d_row_w, rr, d_fo, n_embd,
                                                     st, nullptr));
                ck(cudaStreamSynchronize(st), "sync moe prefill fallback");
                ck(cudaMemcpy(got_fo.data(), d_fo, got_fo.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h fo2");
                const ErrMetrics em2 = compare_f64(got_fo, ref_fo);
                CHECK(em2.non_finite == 0);
                CHECK(em2.cos_sim >= 0.99999);
                CHECK(em2.rel_l2 <= 2e-3);

                // 3) Grouped (non-flat) mul_at + swiglu_quantize + mul_at_scatter & quantize_f32_slice
                ck(cudaMemsetAsync(d_fo, 0, ref_fo.size() * sizeof(float), st), "zero fo3");
                const int half_tok = n_tok / 2;
                CHECK(nvfp4_ada::quantize_f32_slice(d_x, nullptr, d_mq, n_embd, n_embd, half_tok, 0, n_tok, st));
                CHECK(nvfp4_ada::quantize_f32_slice(d_x + static_cast<size_t>(half_tok) * n_embd, nullptr, d_mq,
                                                    n_embd, n_embd, n_tok - half_tok, half_tok, n_tok, st));
                CHECK(nvfp4_ada::mul_at(d_pool, d_at, 2 * n_ff, n_embd, n_expert, d_mq, d_bounds, nullptr, n_tok, rr,
                                        d_gu, 2 * n_ff, st, d_tok));
                CHECK(nvfp4_ada::swiglu_quantize(d_gu, d_mq2, n_ff, rr, lim, 1.0f, 1.0f, d_ex, d_gs, d_us, st));
                CHECK(nvfp4_ada::mul_at_scatter(d_pool + 2 * gu_bytes, d_at, n_embd, n_ff, n_expert, d_mq2, d_bounds,
                                                d_tok, d_row_w, rr, rr, d_fo, n_embd, st, nullptr));
                ck(cudaStreamSynchronize(st), "sync moe prefill grouped");
                ck(cudaMemcpy(got_fo.data(), d_fo, got_fo.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h fo3");
                const ErrMetrics em3 = compare_f64(got_fo, ref_fo);
                CHECK(em3.non_finite == 0);
                CHECK(em3.cos_sim >= 0.99999);
                CHECK(em3.rel_l2 <= 2e-3);
            }
        }
    }

    ck(cudaFree(d_mq2), "f"); ck(cudaFree(d_mq), "f"); ck(cudaFree(d_fo), "f"); ck(cudaFree(d_gu), "f");
    ck(cudaFree(d_hx), "f"); ck(cudaFree(d_x_bf16), "f"); ck(cudaFree(d_x), "f"); ck(cudaFree(d_ds), "f");
    ck(cudaFree(d_us), "f"); ck(cudaFree(d_gs), "f"); ck(cudaFree(d_ntiles), "f"); ck(cudaFree(d_tiles), "f");
    ck(cudaFree(d_ex), "f"); ck(cudaFree(d_row_w), "f"); ck(cudaFree(d_tok), "f"); ck(cudaFree(d_offsets), "f");
    ck(cudaFree(d_bounds), "f"); ck(cudaFree(d_wts), "f"); ck(cudaFree(d_ids), "f"); ck(cudaFree(d_at), "f");
    ck(cudaFree(d_pool), "f");
    std::printf("[PASS] moe_prefill (f32 + bf16 + flat_swiglu + fallback + scatter)\n");
}

void test_dense_and_prefill_graph_capture(cudaStream_t st) {
    std::mt19937 rng(777);
    const int N = 1024, K = 2048;
    const float w_scale = 1.2e-4f;
    std::normal_distribution<float> wdist(0.0f, 0.02f);
    std::vector<float> hw_raw(static_cast<size_t>(N) * K);
    for (float& v : hw_raw) v = wdist(rng);
    std::vector<BlockNvfp4> hw_blk;
    std::vector<double> hw_deq;
    quantize_weights_nvfp4(hw_raw, N, K, w_scale, hw_blk, hw_deq);

    void* d_w = nullptr;
    ck(cudaMalloc(&d_w, hw_blk.size() * sizeof(BlockNvfp4)), "cg d_w");
    ck(cudaMemcpy(d_w, hw_blk.data(), hw_blk.size() * sizeof(BlockNvfp4), cudaMemcpyHostToDevice), "cg h2d w");

    // 1) Caller-provided scratch: 2x CUDA Graph capture/replay (M=1,4 bit-exact 0-ULP; M=16 Split-K consistent)
    for (int M : {1, 4, 16}) {
        std::vector<float> hx;
        fill_activations(rng, hx, M, K, "heavy_tail");
        float *d_x = nullptr, *d_y = nullptr;
        void* d_xq = nullptr;
        const size_t xq_b = nvfp4_ada::dense_xq_bytes(M, K);
        const size_t out_n = static_cast<size_t>(M) * N;
        ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "cg d_x");
        ck(cudaMalloc(&d_y, out_n * sizeof(float)), "cg d_y");
        ck(cudaMalloc(&d_xq, xq_b), "cg d_xq");
        ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "cg h2d x");

        CHECK(nvfp4_ada::dense_gemm_f32(d_w, w_scale, d_x, d_y, M, N, K, st, d_xq, xq_b));
        ck(cudaStreamSynchronize(st), "cg sync eager");
        std::vector<float> y_eager(out_n), y_g1(out_n), y_g2(out_n);
        ck(cudaMemcpy(y_eager.data(), d_y, out_n * sizeof(float), cudaMemcpyDeviceToHost), "cg d2h eager");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "cg begin");
        CHECK(nvfp4_ada::dense_gemm_f32(d_w, w_scale, d_x, d_y, M, N, K, st, d_xq, xq_b));
        ck(cudaStreamEndCapture(st, &graph), "cg end");
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "cg inst");

        ck(cudaMemsetAsync(d_y, 0, out_n * sizeof(float), st), "cg zero 1");
        ck(cudaGraphLaunch(exec, st), "cg launch 1");
        ck(cudaStreamSynchronize(st), "cg sync 1");
        ck(cudaMemcpy(y_g1.data(), d_y, out_n * sizeof(float), cudaMemcpyDeviceToHost), "cg d2h 1");

        ck(cudaMemsetAsync(d_y, 0, out_n * sizeof(float), st), "cg zero 2");
        ck(cudaGraphLaunch(exec, st), "cg launch 2");
        ck(cudaStreamSynchronize(st), "cg sync 2");
        ck(cudaMemcpy(y_g2.data(), d_y, out_n * sizeof(float), cudaMemcpyDeviceToHost), "cg d2h 2");

        if (M <= 4) {
            CHECK(std::memcmp(y_g1.data(), y_g2.data(), out_n * sizeof(float)) == 0);
            CHECK(std::memcmp(y_eager.data(), y_g1.data(), out_n * sizeof(float)) == 0);
        } else {
            std::vector<double> ye_d(y_eager.begin(), y_eager.end());
            std::vector<double> yg1_d(y_g1.begin(), y_g1.end());
            const ErrMetrics m1 = compare_f64(y_g1, ye_d);
            const ErrMetrics m2 = compare_f64(y_g2, yg1_d);
            CHECK(m1.non_finite == 0 && m1.cos_sim >= 0.9999999 && m1.rel_l2 <= 1e-5);
            CHECK(m2.non_finite == 0 && m2.cos_sim >= 0.9999999 && m2.rel_l2 <= 1e-5);
        }

        ck(cudaGraphExecDestroy(exec), "cg destroy exec");
        ck(cudaGraphDestroy(graph), "cg destroy graph");
        ck(cudaFree(d_xq), "f"); ck(cudaFree(d_y), "f"); ck(cudaFree(d_x), "f");
    }

    // 2) Fail-closed inside capture when caller passes no scratch on an unprepared stream (zero alloc)
    {
        cudaStream_t fresh_st = nullptr;
        ck(cudaStreamCreate(&fresh_st), "fresh stream");
        const int M = 16;
        float *d_x = nullptr, *d_y = nullptr;
        ck(cudaMalloc(&d_x, static_cast<size_t>(M) * K * sizeof(float)), "fx");
        ck(cudaMalloc(&d_y, static_cast<size_t>(M) * N * sizeof(float)), "fy");
        cudaGraph_t g_empty = nullptr;
        ck(cudaStreamBeginCapture(fresh_st, cudaStreamCaptureModeRelaxed), "unprep begin");
        CHECK(!nvfp4_ada::dense_gemm_f32(d_w, w_scale, d_x, d_y, M, N, K, fresh_st, nullptr, 0));
        ck(cudaStreamEndCapture(fresh_st, &g_empty), "unprep end");
        ck(cudaGraphDestroy(g_empty), "destroy empty");
        ck(cudaFree(d_y), "f"); ck(cudaFree(d_x), "f");
        ck(cudaStreamDestroy(fresh_st), "destroy fresh");
    }

    ck(cudaFree(d_w), "cg free w");
    std::printf("[PASS] dense_and_prefill_graph_capture (M=1,4 0-ULP + M=16 + fail-closed capture)\n");
}

void test_mmq_live_policy() {
    cuda_detail::CudaTierDefaults d_res{};
    d_res.nvfp4_gpu_group = true;
    d_res.nvfp4_down_scatter = true;
    d_res.nvfp4_swiglu_fuse = true;
    d_res.nvfp4_fast = true;

    cuda_detail::set_cuda_autotune_override_for_test(1);
    cuda_detail::set_active_cuda_tier_defaults(d_res);
    nvfp4_ada::set_override(1);
    CHECK(Mmq::nvfp4(kTypeNvfp4, 2048));
    CHECK(Mmq::nvfp4(kTypeNvfp4, 512));
    CHECK(Mmq::reads_by_index(kTypeNvfp4, 2048));
    CHECK(Mmq::nvfp4_fast());
    CHECK(Mmq::supports_quantize_slice(kTypeNvfp4, 128));
    CHECK(!Mmq::supports_quantize_slice(kTypeNvfp4, 64));

    nvfp4_ada::set_override(0);
    CHECK(!Mmq::nvfp4(kTypeNvfp4, 2048));
    CHECK(!Mmq::nvfp4_fast());

    nvfp4_ada::set_override(-1);
    cuda_detail::set_cuda_autotune_override_for_test(0);
    CHECK(!nvfp4_ada::active());
    CHECK(!Mmq::nvfp4_fast());
    cuda_detail::set_cuda_autotune_override_for_test(-1);
    cuda_detail::set_active_cuda_tier_defaults(cuda_detail::CudaTierDefaults{});
    std::printf("[PASS] mmq_live_policy\n");
}

}  // namespace

int main() {
    test_policy_and_rollback_pure();

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("SKIP: no CUDA device available (pure policy checks passed)\n");
        return g_fails ? 1 : 77;
    }
    if (!nvfp4_ada::device_supported()) {
        std::printf("SKIP: current CUDA device is not Ada sm_89 (pure policy checks passed)\n");
        return g_fails ? 1 : 77;
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "create stream");
    test_mmq_live_policy();
    test_dense_gemm(st);
    test_moe_prefill(st);
    test_dense_and_prefill_graph_capture(st);
    ck(cudaStreamDestroy(st), "destroy stream");

    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("ALL PASS (poly_nvfp4_ada_test)\n");
    return 0;
}
