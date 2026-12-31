// src/poly/nvfp4_ada_test.cu - Parity, overflow-proof adversarial, CUDA Graph capture/replay,
// and policy/rollback unit tests for Ada Lovelace (sm_89) native open-source NVFP4 kernels.
#include "cuda_hw_topo.hpp"
#include "mmq.hpp"
#include "mmq_nvfp4_ada.hpp"
#include "mmq_nvfp4_ada_v2.hpp"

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

void test_phase2_pure_policies() {
    // 1) nvfp4_ada_v2_eligible: K >= 256, K % 256 == 0, 16B aligned w/xq, at_aligned16 == true.
    CHECK(nvfp4_ada::nvfp4_ada_v2_eligible(256, 0x1000u, 0x2000u, true));
    CHECK(nvfp4_ada::nvfp4_ada_v2_eligible(512, 0x1010u, 0x2020u, true));
    CHECK(nvfp4_ada::nvfp4_ada_v2_eligible(2048, 0x1000u, 0x2000u, true));
    CHECK(!nvfp4_ada::nvfp4_ada_v2_eligible(64, 0x1000u, 0x2000u, true));
    CHECK(!nvfp4_ada::nvfp4_ada_v2_eligible(128, 0x1000u, 0x2000u, true));
    CHECK(!nvfp4_ada::nvfp4_ada_v2_eligible(192, 0x1000u, 0x2000u, true));
    CHECK(!nvfp4_ada::nvfp4_ada_v2_eligible(320, 0x1000u, 0x2000u, true));
    CHECK(!nvfp4_ada::nvfp4_ada_v2_eligible(2048, 0x1004u, 0x2000u, true));
    CHECK(!nvfp4_ada::nvfp4_ada_v2_eligible(2048, 0x1008u, 0x2000u, true));
    CHECK(!nvfp4_ada::nvfp4_ada_v2_eligible(2048, 0x1000u, 0x2004u, true));
    CHECK(!nvfp4_ada::nvfp4_ada_v2_eligible(2048, 0x1000u, 0x2000u, false));

    // 1a) q64_xq_bytes & nvfp4_ada_q64_eligible pure checks.
    static_assert(nvfp4_ada::q64_xq_bytes(0, 512) == 0u);
    static_assert(nvfp4_ada::q64_xq_bytes(16, 0) == 0u);
    static_assert(nvfp4_ada::q64_xq_bytes(16, 96) == 0u);
    static_assert(nvfp4_ada::q64_xq_bytes(1, 256) == 768u);
    static_assert(nvfp4_ada::q64_xq_bytes(16384, 512) == 16384u * (512u * 2u + 8u * 4u));
    CHECK(nvfp4_ada::q64_xq_bytes(1, 512) == 1280u);
    CHECK((nvfp4_ada::q64_xq_bytes(37, 512) % 256u) == 0u);
    CHECK(nvfp4_ada::nvfp4_ada_q64_eligible(256, 256, 0x1000u, 0x2000u, 0x3000u, true));
    CHECK(nvfp4_ada::nvfp4_ada_q64_eligible(512, 2048, 0x1010u, 0x2020u, 0x3030u, true));
    CHECK(!nvfp4_ada::nvfp4_ada_q64_eligible(192, 2048, 0x1000u, 0x2000u, 0x3000u, true));
    CHECK(!nvfp4_ada::nvfp4_ada_q64_eligible(512, 192, 0x1000u, 0x2000u, 0x3000u, true));
    CHECK(!nvfp4_ada::nvfp4_ada_q64_eligible(512, 2048, 0x1008u, 0x2000u, 0x3000u, true));
    CHECK(!nvfp4_ada::nvfp4_ada_q64_eligible(512, 2048, 0x1000u, 0x2008u, 0x3000u, true));
    CHECK(!nvfp4_ada::nvfp4_ada_q64_eligible(512, 2048, 0x1000u, 0x2000u, 0x3008u, true));
    CHECK(!nvfp4_ada::nvfp4_ada_q64_eligible(512, 2048, 0x1000u, 0x2000u, 0x3000u, false));

    // 1b) nvfp4_ada_v2_grouped_eligible: host precondition & grid/overflow boundary checks.
    {
        alignas(16) uint8_t dw[16] = {};
        alignas(16) uint8_t dxq[16] = {};
        int64_t dat = 0;
        int32_t dbnd[2] = {0, 1};
        int32_t dids = 0;
        float drw = 1.0f;
        float ddst = 0.0f;
        constexpr int64_t kMaxMost = static_cast<int64_t>(65535) * 64;
        constexpr int64_t kMaxWRows = static_cast<int64_t>(65535) * 128;
        constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();
        CHECK(nvfp4_ada::nvfp4_ada_v2_grouped_eligible(dw, nullptr, 256u, 1024, 2048, 8, dxq, dbnd, nullptr, nullptr,
                                                       130, &ddst, 1024, false, false));
        CHECK(nvfp4_ada::nvfp4_ada_v2_grouped_eligible(dw, nullptr, 4u, 1024, 2048, 1, dxq, dbnd, nullptr, nullptr,
                                                       130, &ddst, 1024, false, false));
        CHECK(!nvfp4_ada::nvfp4_ada_v2_grouped_eligible(dw, nullptr, 4u, 1024, 2048, 2, dxq, dbnd, nullptr, nullptr,
                                                        130, &ddst, 1024, false, false));
        CHECK(nvfp4_ada::nvfp4_ada_v2_grouped_eligible(dw, &dat, 0u, 1024, 2048, 8, dxq, dbnd, &dids, &drw, 130,
                                                       &ddst, 1024, true, true));
        CHECK(!nvfp4_ada::nvfp4_ada_v2_grouped_eligible(dw, &dat, 0u, 1024, 2048, 8, dxq, dbnd, &dids, &drw, 130,
                                                        &ddst, 1024, false, true));
        CHECK(!nvfp4_ada::nvfp4_ada_v2_grouped_eligible(dw, &dat, 0u, 1024, 2048, 8, dxq, dbnd, nullptr, &drw, 130,
                                                        &ddst, 1024, true, true));
        CHECK(!nvfp4_ada::nvfp4_ada_v2_grouped_eligible(dw, &dat, 0u, 1024, 2048, 8, dxq, dbnd, &dids, nullptr, 130,
                                                        &ddst, 1024, true, true));
        CHECK(!nvfp4_ada::nvfp4_ada_v2_grouped_eligible(dw, nullptr, 256u, 1024, 2048, 1, dxq, nullptr, nullptr,
                                                        nullptr, 130, &ddst, 1024, false, false));
        CHECK(!nvfp4_ada::nvfp4_ada_v2_grouped_eligible(dw, nullptr, 256u, 1024, 2048, 65536, dxq, dbnd, nullptr,
                                                        nullptr, 130, &ddst, 1024, false, false));
        CHECK(nvfp4_ada::nvfp4_ada_v2_grouped_eligible(dw, nullptr, 256u, kMaxWRows, 2048, 65535, dxq, dbnd, nullptr,
                                                       nullptr, kMaxMost, &ddst, kMaxWRows, false, false));
        CHECK(!nvfp4_ada::nvfp4_ada_v2_grouped_eligible(dw, nullptr, 256u, 1024, 2048, 1, dxq, dbnd, nullptr, nullptr,
                                                        kMaxMost + 1, &ddst, 1024, false, false));
        CHECK(!nvfp4_ada::nvfp4_ada_v2_grouped_eligible(dw, nullptr, 256u, 1024, 2048, 1, dxq, dbnd, nullptr, nullptr,
                                                        kI64Max, &ddst, 1024, false, false));
        CHECK(!nvfp4_ada::nvfp4_ada_v2_grouped_eligible(dw, nullptr, 256u, kMaxWRows + 1, 2048, 1, dxq, dbnd, nullptr,
                                                        nullptr, 64, &ddst, kMaxWRows + 1, false, false));
        CHECK(!nvfp4_ada::nvfp4_ada_v2_grouped_eligible(dw, nullptr, 256u, kI64Max, 2048, 1, dxq, dbnd, nullptr,
                                                        nullptr, 64, &ddst, kI64Max, false, false));
    }

    // 2) nvfp4_ada_prompt_trim_eligible matrix.
    nvfp4_ada::Nvfp4AdaPromptTrimInputs trim{};
    trim.custom_moe = false;
    trim.all_cached = true;
    trim.dump = false;
    trim.ada_active = true;
    trim.gpu_group_enabled = true;
    trim.down_scatter_enabled = true;
    trim.swiglu_fuse_enabled = true;
    trim.card_route_ok = true;
    trim.has_pool = false;
    trim.gpu_pruned = false;
    trim.trim_disabled = false;
    trim.n_ff_exp = 512;
    trim.n_embd = 2048;
    trim.n_expert = 256;
    trim.gelu = false;
    trim.situ_beta = 0.0f;
    trim.all_moe_layers_nvfp4_ok = true;
    CHECK(nvfp4_ada::nvfp4_ada_prompt_trim_eligible(trim));
    { auto t = trim; t.custom_moe = true; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }
    { auto t = trim; t.all_cached = false; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }
    { auto t = trim; t.dump = true; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }
    { auto t = trim; t.ada_active = false; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }
    { auto t = trim; t.gpu_group_enabled = false; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }
    { auto t = trim; t.down_scatter_enabled = false; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }
    { auto t = trim; t.swiglu_fuse_enabled = false; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }
    { auto t = trim; t.card_route_ok = false; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }
    { auto t = trim; t.has_pool = true; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }
    { auto t = trim; t.gpu_pruned = true; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }
    { auto t = trim; t.trim_disabled = true; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }
    { auto t = trim; t.n_ff_exp = 96; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }
    { auto t = trim; t.n_embd = 100; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }
    { auto t = trim; t.n_expert = 0; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }
    { auto t = trim; t.n_expert = 513; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }
    { auto t = trim; t.gelu = true; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }
    { auto t = trim; t.situ_beta = 0.5f; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }
    { auto t = trim; t.all_moe_layers_nvfp4_ok = false; CHECK(!nvfp4_ada::nvfp4_ada_prompt_trim_eligible(t)); }

    // 3) resolve_nvfp4_ada_solo_prompt_batch calibrated 2-tier 4096 -> 2048 -> 1024 KV-aware ladder (RTX 4090D 24 GiB).
    constexpr uint64_t kMiB = uint64_t(1) << 20;
    nvfp4_ada::Nvfp4AdaSoloPbInputs pb{};
    CHECK(pb.min_headroom_bytes == (uint64_t(384) << 20));
    pb.is_sm89_24g_linux_resident_tier = true;
    pb.autotune_on = true;
    pb.prompt_batch_explicit = false;
    pb.current_prompt_batch = 1024;
    pb.max_context = 65536;
    pb.batch = 0;
    pb.dump = false;
    pb.split = false;
    pb.is_muse_glimmer = false;
    pb.has_external_drafter = false;
    pb.ada_nvfp4_will_be_active = true;
    pb.all_moe_layers_trim_eligible = true;
    pb.free_vram_bytes = 21376u * kMiB;
    pb.reserve_bytes = 832u * kMiB;
    pb.expert_vram_bytes = 17812u * kMiB;
    pb.est_kv_total_bytes = 849u * kMiB;          // 64K --kv q8_0
    pb.est_pb4096_overhead_bytes = 2177u * kMiB;
    pb.est_pb2048_overhead_bytes = 1296u * kMiB;
    // 16K / 64K q8_0 / 128K nvfp4 -> 2048 on 24G 4090D (0 evictions)
    CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(pb) == 2048);
    {
        auto p = pb;
        p.max_context = 16384;
        p.est_kv_total_bytes = 209u * kMiB;
        CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 2048);
    }
    {
        auto p = pb;
        p.max_context = 131072;
        p.est_kv_total_bytes = 976u * kMiB;
        CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 2048);
    }
    // Larger headroom (smaller model / bigger card) -> 4096
    {
        auto p = pb;
        p.expert_vram_bytes = 16500u * kMiB;
        CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 4096);
    }
    // 256K nvfp4 (1,860 MiB) -> stays 1024
    {
        auto p = pb;
        p.max_context = 262144;
        p.est_kv_total_bytes = 1860u * kMiB;
        CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024);
    }
    // 256K q8_0 (2,760 MiB) -> stays 1024
    {
        auto p = pb;
        p.max_context = 262144;
        p.est_kv_total_bytes = 2760u * kMiB;
        CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024);
    }
    // Tight KV above 2048 threshold -> stays 1024
    {
        auto p = pb;
        p.est_kv_total_bytes = 1700u * kMiB;
        CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024);
    }
    // batch > 0 -> stays 1024
    { auto p = pb; p.batch = 4; CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }
    // external drafter (df2/dmtp) -> stays 1024
    { auto p = pb; p.has_external_drafter = true; CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }
    // --max-vram-mib 16384 -> stays 1024
    { auto p = pb; p.free_vram_bytes = 13584u * kMiB; CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }
    // STRATA_CUDA_AUTOTUNE=0 -> stays 1024
    { auto p = pb; p.autotune_on = false; CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }
    // explicit --prompt-batch -> stays 1024
    { auto p = pb; p.prompt_batch_explicit = true; CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }
    // is_muse_glimmer / dump / split / non-sm89-tier -> stays 1024
    { auto p = pb; p.is_muse_glimmer = true; CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }
    { auto p = pb; p.dump = true; CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }
    { auto p = pb; p.split = true; CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }
    { auto p = pb; p.is_sm89_24g_linux_resident_tier = false; CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }
    { auto p = pb; p.max_context = 2048; CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 2048); }
    { auto p = pb; p.max_context = 1024; CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }
    { auto p = pb; p.est_kv_total_bytes = 0u; CHECK(nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(p) == 1024); }
    std::printf("[PASS] phase2_pure_policies (v2_eligible + prompt_trim_eligible + solo_pb4096)\n");
}

void test_v2_2cta_parity_and_determinism(cudaStream_t st) {
    std::mt19937 rng(20261230u);
    const std::vector<int> expert_counts = {1, 17, 63, 64, 65, 193};
    const int n_expert = static_cast<int>(expert_counts.size());

    for (const int K : {512, 2048}) {
        const int n_ff = 256;       // 4 tiles of 64 for Gate+Up SwiGLU
        const int w_rows = 192;     // non-128 multiple to exercise OOB row zeroing in v2
        const int rr = 1 + 17 + 63 + 64 + 65 + 193;
        const int n_tok = 96;

        std::vector<int32_t> h_bounds(n_expert + 1, 0);
        std::vector<uint32_t> h_tiles;
        for (int e = 0; e < n_expert; ++e) {
            h_bounds[e + 1] = h_bounds[e] + expert_counts[e];
            const int nt = (expert_counts[e] + 63) / 64;
            for (int ty = 0; ty < nt; ++ty) {
                h_tiles.push_back((static_cast<uint32_t>(e) << 16) | static_cast<uint32_t>(ty));
            }
        }
        const int n_tiles = static_cast<int>(h_tiles.size());

        std::uniform_int_distribution<int> tok_dist(0, n_tok - 1);
        std::uniform_real_distribution<float> rw_dist(0.05f, 0.95f);
        std::uniform_real_distribution<float> sc_dist(0.015f, 0.045f);
        std::vector<int32_t> h_from(rr), h_row_tok(rr);
        std::vector<float> h_row_w(rr), h_gs(n_expert), h_us(n_expert);
        for (int r = 0; r < rr; ++r) {
            h_from[r] = tok_dist(rng);
            h_row_tok[r] = tok_dist(rng);
            h_row_w[r] = rw_dist(rng);
        }
        for (int e = 0; e < n_expert; ++e) {
            h_gs[e] = sc_dist(rng);
            h_us[e] = sc_dist(rng);
        }

        std::vector<float> hx;
        fill_activations(rng, hx, n_tok, K, "normal");
        const int kb = K / kBlock;
        const size_t gu_bytes = static_cast<size_t>(2 * n_ff) * kb * kBlockBytes;
        const size_t dn_bytes = static_cast<size_t>(w_rows) * kb * kBlockBytes;
        const size_t gu_stride = ((gu_bytes + 255u) / 256u) * 256u;
        const size_t dn_stride = ((dn_bytes + 255u) / 256u) * 256u;

        // Realistic ModelOpt NVFP4 dynamic range: UE4M3 block scales live in normal range while
        // g_scales/u_scales carry the FP32 tensor scale (avoiding subnormal FP16 weight underflow).
        std::normal_distribution<float> wdist(0.0f, 1.0f);
        std::vector<uint8_t> h_wgu(n_expert * gu_stride, 0), h_wdn(n_expert * dn_stride, 0);
        std::vector<std::vector<double>> gu_deq(n_expert), dn_deq(n_expert);
        std::vector<int64_t> h_at_gu(n_expert), h_at_dn(n_expert);
        for (int e = 0; e < n_expert; ++e) {
            h_at_gu[e] = static_cast<int64_t>(e * gu_stride);
            h_at_dn[e] = static_cast<int64_t>(e * dn_stride);
            std::vector<float> raw_gu(static_cast<size_t>(2 * n_ff) * K);
            std::vector<float> raw_dn(static_cast<size_t>(w_rows) * K);
            for (float& v : raw_gu) v = wdist(rng);
            for (float& v : raw_dn) v = wdist(rng);
            std::vector<BlockNvfp4> blk_gu, blk_dn;
            quantize_weights_nvfp4(raw_gu, 2 * n_ff, K, 1.0f, blk_gu, gu_deq[e]);
            quantize_weights_nvfp4(raw_dn, w_rows, K, 1.0f, blk_dn, dn_deq[e]);
            std::memcpy(h_wgu.data() + h_at_gu[e], blk_gu.data(), gu_bytes);
            std::memcpy(h_wdn.data() + h_at_dn[e], blk_dn.data(), dn_bytes);
        }

        // FP64 reference for SwiGLU, non-scatter flat, and scatter flat
        const float lim = 7.0f;
        std::vector<double> ref_swiglu(static_cast<size_t>(rr) * n_ff, 0.0);
        std::vector<double> ref_flat(static_cast<size_t>(rr) * w_rows, 0.0);
        std::vector<double> ref_scat(static_cast<size_t>(n_tok) * w_rows, 0.0);
        for (int e = 0; e < n_expert; ++e) {
            for (int r = h_bounds[e]; r < h_bounds[e + 1]; ++r) {
                const int xr = h_from[r];
                for (int c = 0; c < n_ff; ++c) {
                    double dg = 0.0, du = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const double xv = static_cast<double>(hx[static_cast<size_t>(xr) * K + k]);
                        dg += xv * gu_deq[e][static_cast<size_t>(c) * K + k];
                        du += xv * gu_deq[e][static_cast<size_t>(n_ff + c) * K + k];
                    }
                    const double g = std::min(dg * static_cast<double>(h_gs[e]), static_cast<double>(lim));
                    const double u = std::clamp(du * static_cast<double>(h_us[e]),
                                                -static_cast<double>(lim), static_cast<double>(lim));
                    const double sw = (g < -88.0) ? 0.0 : ((g / (1.0 + std::exp(-g))) * u);
                    ref_swiglu[static_cast<size_t>(r) * n_ff + c] = sw;
                }
                for (int c = 0; c < w_rows; ++c) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) {
                        acc += static_cast<double>(hx[static_cast<size_t>(xr) * K + k]) *
                               dn_deq[e][static_cast<size_t>(c) * K + k];
                    }
                    ref_flat[static_cast<size_t>(r) * w_rows + c] = acc;
                    ref_scat[static_cast<size_t>(h_row_tok[r]) * w_rows + c] += acc * static_cast<double>(h_row_w[r]);
                }
            }
        }

        uint8_t *d_wgu = nullptr, *d_wdn = nullptr;
        int64_t *d_at_gu = nullptr, *d_at_dn = nullptr;
        int32_t *d_bounds = nullptr, *d_from = nullptr, *d_row_tok = nullptr, *d_ntiles = nullptr;
        uint32_t* d_tiles = nullptr;
        float *d_x = nullptr, *d_row_w = nullptr, *d_gs = nullptr, *d_us = nullptr;
        float *d_sw_v1 = nullptr, *d_sw_v2 = nullptr, *d_fl_v1 = nullptr, *d_fl_v2 = nullptr;
        float *d_sc_v1 = nullptr, *d_sc_v2 = nullptr;
        void* d_xq = nullptr;

        ck(cudaMalloc(&d_wgu, h_wgu.size()), "v2 wgu");
        ck(cudaMalloc(&d_wdn, h_wdn.size()), "v2 wdn");
        ck(cudaMalloc(&d_at_gu, h_at_gu.size() * sizeof(int64_t)), "v2 at_gu");
        ck(cudaMalloc(&d_at_dn, h_at_dn.size() * sizeof(int64_t)), "v2 at_dn");
        ck(cudaMalloc(&d_bounds, h_bounds.size() * sizeof(int32_t)), "v2 bounds");
        ck(cudaMalloc(&d_from, h_from.size() * sizeof(int32_t)), "v2 from");
        ck(cudaMalloc(&d_row_tok, h_row_tok.size() * sizeof(int32_t)), "v2 rtok");
        ck(cudaMalloc(&d_tiles, h_tiles.size() * sizeof(uint32_t)), "v2 tiles");
        ck(cudaMalloc(&d_ntiles, sizeof(int32_t)), "v2 ntiles");
        ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "v2 x");
        ck(cudaMalloc(&d_xq, nvfp4_ada::dense_xq_bytes(n_tok, K)), "v2 xq");
        ck(cudaMalloc(&d_row_w, h_row_w.size() * sizeof(float)), "v2 rw");
        ck(cudaMalloc(&d_gs, h_gs.size() * sizeof(float)), "v2 gs");
        ck(cudaMalloc(&d_us, h_us.size() * sizeof(float)), "v2 us");
        ck(cudaMalloc(&d_sw_v1, ref_swiglu.size() * sizeof(float)), "v2 sw1");
        ck(cudaMalloc(&d_sw_v2, ref_swiglu.size() * sizeof(float)), "v2 sw2");
        ck(cudaMalloc(&d_fl_v1, ref_flat.size() * sizeof(float)), "v2 fl1");
        ck(cudaMalloc(&d_fl_v2, ref_flat.size() * sizeof(float)), "v2 fl2");
        ck(cudaMalloc(&d_sc_v1, ref_scat.size() * sizeof(float)), "v2 sc1");
        ck(cudaMalloc(&d_sc_v2, ref_scat.size() * sizeof(float)), "v2 sc2");

        ck(cudaMemcpy(d_wgu, h_wgu.data(), h_wgu.size(), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_wdn, h_wdn.data(), h_wdn.size(), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_at_gu, h_at_gu.data(), h_at_gu.size() * sizeof(int64_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_at_dn, h_at_dn.data(), h_at_dn.size() * sizeof(int64_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_bounds, h_bounds.data(), h_bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_from, h_from.data(), h_from.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_row_tok, h_row_tok.data(), h_row_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_ntiles, &n_tiles, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_row_w, h_row_w.data(), h_row_w.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_gs, h_gs.data(), h_gs.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_us, h_us.data(), h_us.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");

        CHECK(nvfp4_ada::quantize_f32(d_x, nullptr, d_xq, K, K, n_tok, st));

        // 1) Paired Gate+Up SwiGLU: v1 (at_aligned16=false) vs v2 (at_aligned16=true) vs FP64 ref
        CHECK(nvfp4_ada::mul_at_flat_swiglu(d_wgu, d_at_gu, n_ff, K, d_xq, d_bounds, d_tiles, d_ntiles, n_tiles,
                                            n_tok, d_sw_v1, n_ff, lim, 1.0f, 1.0f, d_gs, d_us, st, d_from, false));
        CHECK(nvfp4_ada::mul_at_flat_swiglu(d_wgu, d_at_gu, n_ff, K, d_xq, d_bounds, d_tiles, d_ntiles, n_tiles,
                                            n_tok, d_sw_v2, n_ff, lim, 1.0f, 1.0f, d_gs, d_us, st, d_from, true));

        // 2) Non-scatter flat: v1 vs v2 vs FP64 ref + 3/3 bit-identical determinism
        CHECK(nvfp4_ada::mul_at_flat(d_wdn, d_at_dn, w_rows, K, d_xq, d_bounds, d_tiles, d_ntiles, n_tiles, nullptr,
                                     n_tok, d_fl_v1, w_rows, st, d_from, false));
        CHECK(nvfp4_ada::mul_at_flat(d_wdn, d_at_dn, w_rows, K, d_xq, d_bounds, d_tiles, d_ntiles, n_tiles, nullptr,
                                     n_tok, d_fl_v2, w_rows, st, d_from, true));

        // 3) Scatter flat: v1 vs v2 vs FP64 ref
        ck(cudaMemsetAsync(d_sc_v1, 0, ref_scat.size() * sizeof(float), st), "zero sc1");
        ck(cudaMemsetAsync(d_sc_v2, 0, ref_scat.size() * sizeof(float), st), "zero sc2");
        CHECK(nvfp4_ada::mul_at_scatter_flat(d_wdn, d_at_dn, w_rows, K, d_xq, d_bounds, d_tiles, d_ntiles, n_tiles,
                                             d_row_tok, d_row_w, n_tok, d_sc_v1, w_rows, st, d_from, false));
        CHECK(nvfp4_ada::mul_at_scatter_flat(d_wdn, d_at_dn, w_rows, K, d_xq, d_bounds, d_tiles, d_ntiles, n_tiles,
                                             d_row_tok, d_row_w, n_tok, d_sc_v2, w_rows, st, d_from, true));
        ck(cudaStreamSynchronize(st), "v2 sync");

        std::vector<float> sw1(ref_swiglu.size()), sw2(ref_swiglu.size());
        std::vector<float> fl1(ref_flat.size()), fl2(ref_flat.size());
        std::vector<float> sc1(ref_scat.size()), sc2(ref_scat.size());
        ck(cudaMemcpy(sw1.data(), d_sw_v1, sw1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(sw2.data(), d_sw_v2, sw2.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(fl1.data(), d_fl_v1, fl1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(fl2.data(), d_fl_v2, fl2.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(sc1.data(), d_sc_v1, sc1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(sc2.data(), d_sc_v2, sc2.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");

        auto check_pair = [&](const std::vector<float>& got, const std::vector<double>& ref, const char* tag,
                              double max_rel_l2) {
            const ErrMetrics em = compare_f64(got, ref);
            std::printf("  v2 %-18s K=%-4d: nan=%d rel_l2=%.3e cos=%.8f\n",
                        tag, K, em.non_finite, em.rel_l2, em.cos_sim);
            if (em.non_finite != 0 || em.rel_l2 >= max_rel_l2 || em.cos_sim < 0.999999) {
                std::fprintf(stderr, "FAIL v2 %s K=%d: nan=%d rel_l2=%.3e (lim %.1e) cos=%.8f\n",
                             tag, K, em.non_finite, em.rel_l2, max_rel_l2, em.cos_sim);
                ++g_fails;
            }
        };
        // Quadratic SwiGLU(g, u) = SiLU(g)*u multiplies two K_flush=256 FP16-accumulated GEMMs (~1.9x linear error);
        // linear GEMMs (flat & scatter) hold < 1e-3, quadratic SwiGLU holds < 1.5e-3 (cos >= 0.999999).
        check_pair(sw1, ref_swiglu, "swiglu_v1_vs_fp64", 1.5e-3);
        check_pair(sw2, ref_swiglu, "swiglu_v2_vs_fp64", 1.5e-3);
        check_pair(sw2, std::vector<double>(sw1.begin(), sw1.end()), "swiglu_v2_vs_v1", 1.5e-3);
        check_pair(fl2, ref_flat, "flat_v2_vs_fp64", 1e-3);
        check_pair(fl2, std::vector<double>(fl1.begin(), fl1.end()), "flat_v2_vs_v1", 1e-3);
        check_pair(sc2, ref_scat, "scatter_v2_vs_fp64", 1e-3);
        check_pair(sc2, std::vector<double>(sc1.begin(), sc1.end()), "scatter_v2_vs_v1", 1e-3);

        // 3/3 bit-identical determinism for non-scatter mul_at_flat_v2
        for (int rep = 0; rep < 2; ++rep) {
            ck(cudaMemsetAsync(d_fl_v2, 0, fl2.size() * sizeof(float), st), "zero fl2");
            CHECK(nvfp4_ada_v2::mul_at_flat_v2(d_wdn, d_at_dn, w_rows, K, d_xq, d_bounds, d_tiles, d_ntiles, n_tiles,
                                               nullptr, n_tok, d_fl_v2, w_rows, st, d_from));
            ck(cudaStreamSynchronize(st), "det sync");
            std::vector<float> fl_rep(fl2.size());
            ck(cudaMemcpy(fl_rep.data(), d_fl_v2, fl_rep.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h det");
            CHECK(std::memcmp(fl_rep.data(), fl2.data(), fl2.size() * sizeof(float)) == 0);
        }

        ck(cudaFree(d_sc_v2), "f"); ck(cudaFree(d_sc_v1), "f"); ck(cudaFree(d_fl_v2), "f"); ck(cudaFree(d_fl_v1), "f");
        ck(cudaFree(d_sw_v2), "f"); ck(cudaFree(d_sw_v1), "f"); ck(cudaFree(d_us), "f"); ck(cudaFree(d_gs), "f");
        ck(cudaFree(d_row_w), "f"); ck(cudaFree(d_xq), "f"); ck(cudaFree(d_x), "f"); ck(cudaFree(d_ntiles), "f");
        ck(cudaFree(d_tiles), "f"); ck(cudaFree(d_row_tok), "f"); ck(cudaFree(d_from), "f"); ck(cudaFree(d_bounds), "f");
        ck(cudaFree(d_at_dn), "f"); ck(cudaFree(d_at_gu), "f"); ck(cudaFree(d_wdn), "f"); ck(cudaFree(d_wgu), "f");
    }

    // Adversarial worst-case K_flush=256 zero-overflow test: UE4M3=448.0, E2M1=+6.0, x=+1.0 (K=2048).
    // Worst-case 4-block FP16 accumulator = 256 * (448 * 6 / 16) * 1.0 = 43,008 < 65,504 -> zero overflow!
    {
        constexpr int K = 2048, W = 128, M = 65;
        const int kb = K / kBlock;
        std::vector<BlockNvfp4> hw(static_cast<size_t>(W) * kb);
        for (auto& b : hw) {
            std::memset(b.d, 0x7Eu, 4);
            std::memset(b.qs, 0x77u, 32);
        }
        std::vector<float> hx(static_cast<size_t>(M) * K, 1.0f);
        const int64_t h_at = 0;
        const int32_t h_bounds[2] = {0, M};
        const uint32_t h_tiles[2] = {0u, 1u};
        const int32_t h_ntiles = 2;
        uint8_t* d_w = nullptr;
        int64_t* d_at = nullptr;
        int32_t *d_bounds = nullptr, *d_ntiles = nullptr;
        uint32_t* d_tiles = nullptr;
        float *d_x = nullptr, *d_out = nullptr;
        void* d_xq = nullptr;
        ck(cudaMalloc(&d_w, hw.size() * sizeof(BlockNvfp4)), "adv2 w");
        ck(cudaMalloc(&d_at, sizeof(int64_t)), "adv2 at");
        ck(cudaMalloc(&d_bounds, sizeof(h_bounds)), "adv2 bnd");
        ck(cudaMalloc(&d_tiles, sizeof(h_tiles)), "adv2 tiles");
        ck(cudaMalloc(&d_ntiles, sizeof(int32_t)), "adv2 nt");
        ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "adv2 x");
        ck(cudaMalloc(&d_xq, nvfp4_ada::dense_xq_bytes(M, K)), "adv2 xq");
        ck(cudaMalloc(&d_out, static_cast<size_t>(M) * W * sizeof(float)), "adv2 out");
        ck(cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(BlockNvfp4), cudaMemcpyHostToDevice), "adv2 h2d");
        ck(cudaMemcpy(d_at, &h_at, sizeof(int64_t), cudaMemcpyHostToDevice), "adv2 h2d");
        ck(cudaMemcpy(d_bounds, h_bounds, sizeof(h_bounds), cudaMemcpyHostToDevice), "adv2 h2d");
        ck(cudaMemcpy(d_tiles, h_tiles, sizeof(h_tiles), cudaMemcpyHostToDevice), "adv2 h2d");
        ck(cudaMemcpy(d_ntiles, &h_ntiles, sizeof(int32_t), cudaMemcpyHostToDevice), "adv2 h2d");
        ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "adv2 h2d");
        CHECK(nvfp4_ada::quantize_f32(d_x, nullptr, d_xq, K, K, M, st));
        CHECK(nvfp4_ada_v2::mul_at_flat_v2(d_w, d_at, W, K, d_xq, d_bounds, d_tiles, d_ntiles, 2, nullptr, M,
                                           d_out, W, st, nullptr));
        ck(cudaStreamSynchronize(st), "adv2 sync");
        std::vector<float> got(static_cast<size_t>(M) * W);
        ck(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "adv2 d2h");
        const double expected = static_cast<double>(K) * 448.0 * 6.0;
        std::vector<double> ref(got.size(), expected);
        const ErrMetrics em = compare_f64(got, ref);
        CHECK(em.non_finite == 0);
        CHECK(em.rel_l2 < 1e-3);
        ck(cudaFree(d_out), "f"); ck(cudaFree(d_xq), "f"); ck(cudaFree(d_x), "f"); ck(cudaFree(d_ntiles), "f");
        ck(cudaFree(d_tiles), "f"); ck(cudaFree(d_bounds), "f"); ck(cudaFree(d_at), "f"); ck(cudaFree(d_w), "f");
    }
    std::printf("[PASS] v2_2cta_parity_and_determinism (K=512,2048; M_e=1,17,63,64,65,193; rel_l2<1e-3; 3/3 det; K_flush=256 adv)\n");
}

void test_v2_grouped_parity_and_guards(cudaStream_t st) {
    std::mt19937 rng(20261231u);
    const std::vector<int> expert_counts = {0, 1, 17, 64, 65, 130, 0, 33};
    const int n_expert = static_cast<int>(expert_counts.size());  // 8 experts (empty, odd, multi-tile)
    const int most = 130;                                         // 3 M-tiles (ceil(130/64) == 3)
    int rr = 0;
    std::vector<int32_t> h_bounds(n_expert + 1, 0);
    for (int e = 0; e < n_expert; ++e) {
        rr += expert_counts[e];
        h_bounds[e + 1] = rr;
    }
    const int n_tok = 96;

    struct ShapeCase {
        const char* name;
        int w_rows;
        int w_cols;
        bool use_from;
    };
    const ShapeCase cases[] = {
        {"qwen4_gu", 1024, 2048, true},
        {"qwen4_dn", 2048, 512, false},
    };

    for (const ShapeCase& sc : cases) {
        const int W = sc.w_rows;
        const int K = sc.w_cols;
        const int x_rows = sc.use_from ? n_tok : rr;

        std::uniform_int_distribution<int> tok_dist(0, n_tok - 1);
        std::uniform_real_distribution<float> rw_dist(0.05f, 0.95f);
        std::vector<int32_t> h_from(rr), h_ids(rr), h_row_tok(rr);
        std::vector<float> h_row_w(rr);
        for (int r = 0; r < rr; ++r) {
            h_from[r] = tok_dist(rng);
            h_ids[r] = rr - 1 - r;  // reversed output permutation to verify ids[] mapping
            h_row_tok[r] = tok_dist(rng);
            h_row_w[r] = rw_dist(rng);
        }

        std::vector<float> hx;
        fill_activations(rng, hx, x_rows, K, "normal");
        const int kb = K / kBlock;
        const size_t exp_bytes = static_cast<size_t>(W) * kb * kBlockBytes;
        const size_t stride = ((exp_bytes + 255u) / 256u) * 256u;

        // Pack experts both contiguously (stride) and with non-trivial shuffled 16B-aligned offsets (at[]).
        std::normal_distribution<float> wdist(0.0f, 1.0f);
        std::vector<uint8_t> h_w_strided(static_cast<size_t>(n_expert) * stride, 0);
        std::vector<uint8_t> h_w_at(static_cast<size_t>(n_expert) * (stride + 16u), 0);
        std::vector<int64_t> h_at(n_expert, 0);
        const int perm[8] = {5, 2, 7, 0, 4, 1, 6, 3};
        std::vector<std::vector<double>> w_deq(n_expert);
        for (int e = 0; e < n_expert; ++e) {
            std::vector<float> raw_w(static_cast<size_t>(W) * K);
            for (float& v : raw_w) v = wdist(rng);
            std::vector<BlockNvfp4> blk_w;
            quantize_weights_nvfp4(raw_w, W, K, 1.0f, blk_w, w_deq[e]);
            std::memcpy(h_w_strided.data() + static_cast<size_t>(e) * stride, blk_w.data(), exp_bytes);
            const int64_t off = static_cast<int64_t>(static_cast<size_t>(perm[e]) * (stride + 16u));
            h_at[e] = off;
            std::memcpy(h_w_at.data() + off, blk_w.data(), exp_bytes);
        }

        // FP64 reference for grouped non-scatter (with ids[]) and grouped scatter-add.
        std::vector<double> ref_mul(static_cast<size_t>(rr) * W, 0.0);
        std::vector<double> ref_scat(static_cast<size_t>(n_tok) * W, 0.0);
        for (int e = 0; e < n_expert; ++e) {
            for (int r = h_bounds[e]; r < h_bounds[e + 1]; ++r) {
                const int xr = sc.use_from ? h_from[r] : r;
                const int dst_r = h_ids[r];
                const int scat_r = h_row_tok[r];
                const double rw = static_cast<double>(h_row_w[r]);
                for (int c = 0; c < W; ++c) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) {
                        acc += static_cast<double>(hx[static_cast<size_t>(xr) * K + k]) *
                               w_deq[e][static_cast<size_t>(c) * K + k];
                    }
                    ref_mul[static_cast<size_t>(dst_r) * W + c] = acc;
                    ref_scat[static_cast<size_t>(scat_r) * W + c] += acc * rw;
                }
            }
        }

        uint8_t *d_ws = nullptr, *d_wa = nullptr;
        int64_t* d_at = nullptr;
        int32_t *d_bounds = nullptr, *d_from = nullptr, *d_ids = nullptr, *d_row_tok = nullptr;
        float *d_x = nullptr, *d_row_w = nullptr;
        float *d_mul_v1 = nullptr, *d_mul_v2 = nullptr, *d_mul_disp = nullptr;
        float *d_mulat_v2 = nullptr, *d_mulat_disp = nullptr;
        float *d_sc_v1 = nullptr, *d_sc_v2 = nullptr, *d_sc_disp = nullptr;
        float *d_scat_v2 = nullptr, *d_scat_disp = nullptr;
        void* d_xq = nullptr;

        ck(cudaMalloc(&d_ws, h_w_strided.size()), "v2g ws");
        ck(cudaMalloc(&d_wa, h_w_at.size()), "v2g wa");
        ck(cudaMalloc(&d_at, h_at.size() * sizeof(int64_t)), "v2g at");
        ck(cudaMalloc(&d_bounds, h_bounds.size() * sizeof(int32_t)), "v2g bnd");
        ck(cudaMalloc(&d_from, h_from.size() * sizeof(int32_t)), "v2g from");
        ck(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)), "v2g ids");
        ck(cudaMalloc(&d_row_tok, h_row_tok.size() * sizeof(int32_t)), "v2g rtok");
        ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "v2g x");
        ck(cudaMalloc(&d_xq, nvfp4_ada::dense_xq_bytes(x_rows, K)), "v2g xq");
        ck(cudaMalloc(&d_row_w, h_row_w.size() * sizeof(float)), "v2g rw");
        ck(cudaMalloc(&d_mul_v1, ref_mul.size() * sizeof(float)), "v2g mv1");
        ck(cudaMalloc(&d_mul_v2, ref_mul.size() * sizeof(float)), "v2g mv2");
        ck(cudaMalloc(&d_mul_disp, ref_mul.size() * sizeof(float)), "v2g md");
        ck(cudaMalloc(&d_mulat_v2, ref_mul.size() * sizeof(float)), "v2g mav2");
        ck(cudaMalloc(&d_mulat_disp, ref_mul.size() * sizeof(float)), "v2g mad");
        ck(cudaMalloc(&d_sc_v1, ref_scat.size() * sizeof(float)), "v2g sv1");
        ck(cudaMalloc(&d_sc_v2, ref_scat.size() * sizeof(float)), "v2g sv2");
        ck(cudaMalloc(&d_sc_disp, ref_scat.size() * sizeof(float)), "v2g sd");
        ck(cudaMalloc(&d_scat_v2, ref_scat.size() * sizeof(float)), "v2g sav2");
        ck(cudaMalloc(&d_scat_disp, ref_scat.size() * sizeof(float)), "v2g sad");

        ck(cudaMemcpy(d_ws, h_w_strided.data(), h_w_strided.size(), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_wa, h_w_at.data(), h_w_at.size(), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_at, h_at.data(), h_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_bounds, h_bounds.data(), h_bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_from, h_from.data(), h_from.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_row_tok, h_row_tok.data(), h_row_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_row_w, h_row_w.data(), h_row_w.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");

        const int32_t* const from_arg = sc.use_from ? d_from : nullptr;
        CHECK(nvfp4_ada::quantize_f32(d_x, nullptr, d_xq, K, K, x_rows, st));

        // 1) Non-scatter: v1 (mul_at at_aligned16=false), direct v2 (mul_v2, mul_at_v2), dispatched (mul, mul_at true)
        CHECK(nvfp4_ada::mul_at(d_wa, d_at, W, K, n_expert, d_xq, d_bounds, d_ids, x_rows, most, d_mul_v1, W, st,
                                from_arg, false));
        CHECK(nvfp4_ada_v2::mul_v2(d_ws, W, K, stride, n_expert, d_xq, d_bounds, d_ids, x_rows, most, d_mul_v2, W, st,
                                   from_arg));
        CHECK(nvfp4_ada::mul(d_ws, W, K, stride, n_expert, d_xq, d_bounds, d_ids, x_rows, most, d_mul_disp, W, st,
                             from_arg));
        CHECK(nvfp4_ada_v2::mul_at_v2(d_wa, d_at, W, K, n_expert, d_xq, d_bounds, d_ids, x_rows, most, d_mulat_v2, W,
                                      st, from_arg));
        CHECK(nvfp4_ada::mul_at(d_wa, d_at, W, K, n_expert, d_xq, d_bounds, d_ids, x_rows, most, d_mulat_disp, W, st,
                                from_arg, true));

        // 2) Scatter: v1 (mul_at_scatter false), direct v2 (mul_scatter_v2, mul_at_scatter_v2), dispatched (mul_scatter, mul_at_scatter true)
        ck(cudaMemsetAsync(d_sc_v1, 0, ref_scat.size() * sizeof(float), st), "z");
        ck(cudaMemsetAsync(d_sc_v2, 0, ref_scat.size() * sizeof(float), st), "z");
        ck(cudaMemsetAsync(d_sc_disp, 0, ref_scat.size() * sizeof(float), st), "z");
        ck(cudaMemsetAsync(d_scat_v2, 0, ref_scat.size() * sizeof(float), st), "z");
        ck(cudaMemsetAsync(d_scat_disp, 0, ref_scat.size() * sizeof(float), st), "z");
        CHECK(nvfp4_ada::mul_at_scatter(d_wa, d_at, W, K, n_expert, d_xq, d_bounds, d_row_tok, d_row_w, x_rows, most,
                                        d_sc_v1, W, st, from_arg, false));
        CHECK(nvfp4_ada_v2::mul_scatter_v2(d_ws, W, K, stride, n_expert, d_xq, d_bounds, d_row_tok, d_row_w, x_rows,
                                           most, d_sc_v2, W, st, from_arg));
        CHECK(nvfp4_ada::mul_scatter(d_ws, W, K, stride, n_expert, d_xq, d_bounds, d_row_tok, d_row_w, x_rows, most,
                                     d_sc_disp, W, st, from_arg));
        CHECK(nvfp4_ada_v2::mul_at_scatter_v2(d_wa, d_at, W, K, n_expert, d_xq, d_bounds, d_row_tok, d_row_w, x_rows,
                                              most, d_scat_v2, W, st, from_arg));
        CHECK(nvfp4_ada::mul_at_scatter(d_wa, d_at, W, K, n_expert, d_xq, d_bounds, d_row_tok, d_row_w, x_rows, most,
                                        d_scat_disp, W, st, from_arg, true));
        ck(cudaStreamSynchronize(st), "v2g sync");

        std::vector<float> mv1(ref_mul.size()), mv2(ref_mul.size()), md(ref_mul.size());
        std::vector<float> mav2(ref_mul.size()), mad(ref_mul.size());
        std::vector<float> sv1(ref_scat.size()), sv2(ref_scat.size()), sd(ref_scat.size());
        std::vector<float> sav2(ref_scat.size()), sad(ref_scat.size());
        ck(cudaMemcpy(mv1.data(), d_mul_v1, mv1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(mv2.data(), d_mul_v2, mv2.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(md.data(), d_mul_disp, md.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(mav2.data(), d_mulat_v2, mav2.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(mad.data(), d_mulat_disp, mad.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(sv1.data(), d_sc_v1, sv1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(sv2.data(), d_sc_v2, sv2.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(sd.data(), d_sc_disp, sd.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(sav2.data(), d_scat_v2, sav2.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(sad.data(), d_scat_disp, sad.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");

        auto check_pair = [&](const std::vector<float>& got, const std::vector<double>& ref, const char* tag) {
            const ErrMetrics em = compare_f64(got, ref);
            std::printf("  v2g %-9s %-20s: nan=%d rel_l2=%.3e cos=%.8f\n",
                        sc.name, tag, em.non_finite, em.rel_l2, em.cos_sim);
            if (em.non_finite != 0 || em.rel_l2 >= 1e-3 || em.cos_sim < 0.999999) {
                std::fprintf(stderr, "FAIL v2g %s %s: nan=%d rel_l2=%.3e cos=%.8f\n",
                             sc.name, tag, em.non_finite, em.rel_l2, em.cos_sim);
                ++g_fails;
            }
        };
        const std::vector<double> mv1_d(mv1.begin(), mv1.end());
        const std::vector<double> sv1_d(sv1.begin(), sv1.end());
        check_pair(mv2, ref_mul, "mul_v2_vs_fp64");
        check_pair(mv2, mv1_d, "mul_v2_vs_v1");
        check_pair(mav2, ref_mul, "mul_at_v2_vs_fp64");
        check_pair(mav2, mv1_d, "mul_at_v2_vs_v1");
        check_pair(sv2, ref_scat, "mul_scat_v2_vs_fp64");
        check_pair(sv2, sv1_d, "mul_scat_v2_vs_v1");
        check_pair(sav2, ref_scat, "mul_at_sc_v2_vs_fp64");
        check_pair(sav2, sv1_d, "mul_at_sc_v2_vs_v1");
        check_pair(sd, ref_scat, "mul_scat_disp_vs_fp64");
        check_pair(sad, ref_scat, "mul_at_sc_disp_vs_fp64");

        // v1 (K_flush=128) and v2 (K_flush=256) differ at ULP level, so memcmp(dispatched, v2) == 0 strictly
        // proves nvfp4_ada::mul / mul_at dispatched the v2 kernel rather than falling back to v1.
        CHECK(std::memcmp(mv1.data(), mv2.data(), mv2.size() * sizeof(float)) != 0);
        // Non-scatter dispatch MUST be bit-identical to direct v2 (proving v2 dispatch + determinism).
        CHECK(std::memcmp(md.data(), mv2.data(), mv2.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(mad.data(), mav2.data(), mav2.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(mv2.data(), mav2.data(), mv2.size() * sizeof(float)) == 0);

        // 3/3 bit-identical determinism for grouped non-scatter mul_at_v2.
        for (int rep = 0; rep < 2; ++rep) {
            ck(cudaMemsetAsync(d_mulat_v2, 0, mav2.size() * sizeof(float), st), "zero det");
            CHECK(nvfp4_ada_v2::mul_at_v2(d_wa, d_at, W, K, n_expert, d_xq, d_bounds, d_ids, x_rows, most, d_mulat_v2,
                                          W, st, from_arg));
            ck(cudaStreamSynchronize(st), "det sync");
            std::vector<float> rep_buf(mav2.size());
            ck(cudaMemcpy(rep_buf.data(), d_mulat_v2, rep_buf.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
            CHECK(std::memcmp(rep_buf.data(), mav2.data(), mav2.size() * sizeof(float)) == 0);
        }

        ck(cudaFree(d_scat_disp), "f"); ck(cudaFree(d_scat_v2), "f"); ck(cudaFree(d_sc_disp), "f");
        ck(cudaFree(d_sc_v2), "f"); ck(cudaFree(d_sc_v1), "f"); ck(cudaFree(d_mulat_disp), "f");
        ck(cudaFree(d_mulat_v2), "f"); ck(cudaFree(d_mul_disp), "f"); ck(cudaFree(d_mul_v2), "f");
        ck(cudaFree(d_mul_v1), "f"); ck(cudaFree(d_row_w), "f"); ck(cudaFree(d_xq), "f"); ck(cudaFree(d_x), "f");
        ck(cudaFree(d_row_tok), "f"); ck(cudaFree(d_ids), "f"); ck(cudaFree(d_from), "f");
        ck(cudaFree(d_bounds), "f"); ck(cudaFree(d_at), "f"); ck(cudaFree(d_wa), "f"); ck(cudaFree(d_ws), "f");
    }

    // 3) Fail-closed fallback & guardrail tests: stride % 16 != 0, at_aligned16 == false, null at/bounds, no-ops.
    {
        constexpr int W = 128, K = 512, n_exp = 2, m0 = 19, m1 = 67, rr_fb = m0 + m1, n_tok_fb = 32;
        const int kb = K / kBlock;
        const size_t exp_bytes = static_cast<size_t>(W) * kb * kBlockBytes;  // 36,864 B (16B aligned)
        const size_t unaligned_stride = exp_bytes + 4u;                      // 4B aligned, NOT 16B aligned!
        const int32_t h_bounds_fb[3] = {0, m0, rr_fb};
        const int64_t h_at_unaligned[2] = {0, static_cast<int64_t>(unaligned_stride)};

        std::vector<float> hx_fb;
        fill_activations(rng, hx_fb, rr_fb, K, "normal");
        std::uniform_int_distribution<int> tok_d(0, n_tok_fb - 1);
        std::uniform_real_distribution<float> rw_d(0.1f, 0.9f);
        std::vector<int32_t> h_rtok_fb(rr_fb);
        std::vector<float> h_rw_fb(rr_fb);
        for (int r = 0; r < rr_fb; ++r) {
            h_rtok_fb[r] = tok_d(rng);
            h_rw_fb[r] = rw_d(rng);
        }

        std::normal_distribution<float> wdist(0.0f, 1.0f);
        std::vector<uint8_t> h_w_unaligned(unaligned_stride + exp_bytes, 0);
        std::vector<std::vector<double>> w_deq(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            std::vector<float> raw_w(static_cast<size_t>(W) * K);
            for (float& v : raw_w) v = wdist(rng);
            std::vector<BlockNvfp4> blk_w;
            quantize_weights_nvfp4(raw_w, W, K, 1.0f, blk_w, w_deq[e]);
            std::memcpy(h_w_unaligned.data() + static_cast<size_t>(e) * unaligned_stride, blk_w.data(), exp_bytes);
        }

        std::vector<double> ref_m(static_cast<size_t>(rr_fb) * W, 0.0);
        std::vector<double> ref_s(static_cast<size_t>(n_tok_fb) * W, 0.0);
        std::vector<double> ref_single(static_cast<size_t>(rr_fb) * W, 0.0);
        for (int e = 0; e < n_exp; ++e) {
            for (int r = h_bounds_fb[e]; r < h_bounds_fb[e + 1]; ++r) {
                for (int c = 0; c < W; ++c) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) {
                        acc += static_cast<double>(hx_fb[static_cast<size_t>(r) * K + k]) *
                               w_deq[e][static_cast<size_t>(c) * K + k];
                    }
                    ref_m[static_cast<size_t>(r) * W + c] = acc;
                    ref_s[static_cast<size_t>(h_rtok_fb[r]) * W + c] += acc * static_cast<double>(h_rw_fb[r]);
                }
            }
        }
        for (int r = 0; r < rr_fb; ++r) {
            for (int c = 0; c < W; ++c) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(hx_fb[static_cast<size_t>(r) * K + k]) *
                           w_deq[0][static_cast<size_t>(c) * K + k];
                }
                ref_single[static_cast<size_t>(r) * W + c] = acc;
            }
        }

        uint8_t* d_wu = nullptr;
        int64_t* d_atu = nullptr;
        int32_t *d_bnd = nullptr, *d_rtok = nullptr;
        float *d_x = nullptr, *d_rw = nullptr, *d_om = nullptr, *d_os = nullptr;
        void* d_xq = nullptr;
        ck(cudaMalloc(&d_wu, h_w_unaligned.size()), "fb wu");
        ck(cudaMalloc(&d_atu, sizeof(h_at_unaligned)), "fb atu");
        ck(cudaMalloc(&d_bnd, sizeof(h_bounds_fb)), "fb bnd");
        ck(cudaMalloc(&d_rtok, h_rtok_fb.size() * sizeof(int32_t)), "fb rtok");
        ck(cudaMalloc(&d_x, hx_fb.size() * sizeof(float)), "fb x");
        ck(cudaMalloc(&d_xq, nvfp4_ada::dense_xq_bytes(rr_fb, K)), "fb xq");
        ck(cudaMalloc(&d_rw, h_rw_fb.size() * sizeof(float)), "fb rw");
        ck(cudaMalloc(&d_om, ref_m.size() * sizeof(float)), "fb om");
        ck(cudaMalloc(&d_os, ref_s.size() * sizeof(float)), "fb os");
        ck(cudaMemcpy(d_wu, h_w_unaligned.data(), h_w_unaligned.size(), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_atu, h_at_unaligned, sizeof(h_at_unaligned), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_bnd, h_bounds_fb, sizeof(h_bounds_fb), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_rtok, h_rtok_fb.data(), h_rtok_fb.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_x, hx_fb.data(), hx_fb.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_rw, h_rw_fb.data(), h_rw_fb.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        CHECK(nvfp4_ada::quantize_f32(d_x, nullptr, d_xq, K, K, rr_fb, st));

        // Direct v2 MUST fail closed on stride % 16 != 0, null at, null bounds, and INT64_MAX/grid overflow.
        constexpr int64_t kMaxMost = static_cast<int64_t>(65535) * 64;
        constexpr int64_t kMaxWRows = static_cast<int64_t>(65535) * 128;
        constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();
        CHECK(!nvfp4_ada_v2::mul_v2(d_wu, W, K, unaligned_stride, n_exp, d_xq, d_bnd, nullptr, rr_fb, m1, d_om, W, st,
                                    nullptr));
        CHECK(!nvfp4_ada_v2::mul_scatter_v2(d_wu, W, K, unaligned_stride, n_exp, d_xq, d_bnd, d_rtok, d_rw, rr_fb, m1,
                                            d_os, W, st, nullptr));
        CHECK(!nvfp4_ada_v2::mul_at_v2(d_wu, nullptr, W, K, n_exp, d_xq, d_bnd, nullptr, rr_fb, m1, d_om, W, st,
                                       nullptr));
        CHECK(!nvfp4_ada_v2::mul_at_scatter_v2(d_wu, nullptr, W, K, n_exp, d_xq, d_bnd, d_rtok, d_rw, rr_fb, m1, d_os,
                                               W, st, nullptr));
        CHECK(!nvfp4_ada_v2::mul_v2(d_wu, W, K, 0, 1, d_xq, nullptr, nullptr, rr_fb, rr_fb, d_om, W, st, nullptr));
        CHECK(!nvfp4_ada_v2::mul_v2(d_wu, W, K, 0, 1, d_xq, d_bnd, nullptr, rr_fb, kI64Max, d_om, W, st, nullptr));
        CHECK(!nvfp4_ada_v2::mul_at_v2(d_wu, d_atu, W, K, 1, d_xq, d_bnd, nullptr, rr_fb, kMaxMost + 1, d_om, W, st,
                                       nullptr));
        CHECK(!nvfp4_ada_v2::mul_scatter_v2(d_wu, kI64Max, K, 0, 1, d_xq, d_bnd, d_rtok, d_rw, rr_fb, m1, d_os,
                                            kI64Max, st, nullptr));
        CHECK(!nvfp4_ada_v2::mul_at_scatter_v2(d_wu, d_atu, kMaxWRows + 1, K, 1, d_xq, d_bnd, d_rtok, d_rw, rr_fb, m1,
                                               d_os, kMaxWRows + 1, st, nullptr));

        // No-op parity for direct v2 grouped entrypoints.
        CHECK(nvfp4_ada_v2::mul_v2(d_wu, W, K, 0, 0, d_xq, d_bnd, nullptr, rr_fb, m1, d_om, W, st, nullptr));
        CHECK(nvfp4_ada_v2::mul_at_v2(d_wu, d_atu, W, K, n_exp, d_xq, d_bnd, nullptr, rr_fb, 0, d_om, W, st, nullptr));
        CHECK(nvfp4_ada_v2::mul_scatter_v2(d_wu, 0, K, 0, n_exp, d_xq, d_bnd, d_rtok, d_rw, rr_fb, m1, d_os, 0, st,
                                           nullptr));
        CHECK(nvfp4_ada_v2::mul_at_scatter_v2(d_wu, d_atu, W, K, n_exp, d_xq, d_bnd, d_rtok, d_rw, 0, m1, d_os, W, st,
                                              nullptr));

        // Gated nvfp4_ada::mul / mul_scatter with stride % 16 != 0 MUST fall back cleanly to v1 and match FP64 ref.
        CHECK(nvfp4_ada::mul(d_wu, W, K, unaligned_stride, n_exp, d_xq, d_bnd, nullptr, rr_fb, m1, d_om, W, st,
                             nullptr));
        ck(cudaMemsetAsync(d_os, 0, ref_s.size() * sizeof(float), st), "z");
        CHECK(nvfp4_ada::mul_scatter(d_wu, W, K, unaligned_stride, n_exp, d_xq, d_bnd, d_rtok, d_rw, rr_fb, m1, d_os,
                                     W, st, nullptr));
        ck(cudaStreamSynchronize(st), "fb stride sync");
        std::vector<float> got_m(ref_m.size()), got_s(ref_s.size());
        ck(cudaMemcpy(got_m.data(), d_om, got_m.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(got_s.data(), d_os, got_s.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        CHECK(compare_f64(got_m, ref_m).rel_l2 < 1e-3);
        CHECK(compare_f64(got_s, ref_s).rel_l2 < 1e-3);

        // Gated nvfp4_ada::mul_at / mul_at_scatter with at_aligned16 == false MUST stay on v1 even with unaligned at[].
        ck(cudaMemsetAsync(d_om, 0, ref_m.size() * sizeof(float), st), "z");
        ck(cudaMemsetAsync(d_os, 0, ref_s.size() * sizeof(float), st), "z");
        CHECK(nvfp4_ada::mul_at(d_wu, d_atu, W, K, n_exp, d_xq, d_bnd, nullptr, rr_fb, m1, d_om, W, st, nullptr,
                                /*at_aligned16=*/false));
        CHECK(nvfp4_ada::mul_at_scatter(d_wu, d_atu, W, K, n_exp, d_xq, d_bnd, d_rtok, d_rw, rr_fb, m1, d_os, W, st,
                                        nullptr, /*at_aligned16=*/false));
        ck(cudaStreamSynchronize(st), "fb at sync");
        ck(cudaMemcpy(got_m.data(), d_om, got_m.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(got_s.data(), d_os, got_s.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        CHECK(compare_f64(got_m, ref_m).rel_l2 < 1e-3);
        CHECK(compare_f64(got_s, ref_s).rel_l2 < 1e-3);

        // Single-expert null bounds fallback on nvfp4_ada::mul (v2 returns false -> v1 handles bounds==nullptr).
        ck(cudaMemsetAsync(d_om, 0, ref_single.size() * sizeof(float), st), "z");
        CHECK(nvfp4_ada::mul(d_wu, W, K, 0, 1, d_xq, nullptr, nullptr, rr_fb, rr_fb, d_om, W, st, nullptr));
        ck(cudaStreamSynchronize(st), "fb single sync");
        ck(cudaMemcpy(got_m.data(), d_om, got_m.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        CHECK(compare_f64(got_m, ref_single).rel_l2 < 1e-3);

        ck(cudaFree(d_os), "f"); ck(cudaFree(d_om), "f"); ck(cudaFree(d_rw), "f"); ck(cudaFree(d_xq), "f");
        ck(cudaFree(d_x), "f"); ck(cudaFree(d_rtok), "f"); ck(cudaFree(d_bnd), "f"); ck(cudaFree(d_atu), "f");
        ck(cudaFree(d_wu), "f");
    }

    // 4) Non-128-multiple w_rows=192, ld_dst=195 (vec4==false scalar epilogue + cols<kCtaN tail + r>=w_rows zero-fill),
    //    n=1 with bounds[0]>0 (d_bounds+j slice pattern), and non-sticky CUDA error non-swallowing / no double-scatter.
    {
        constexpr int W = 192, K = 512, ld_dst = 195, n_exp = 3, n_tok_t = 48;
        const int32_t h_bnd[4] = {0, 17, 41, 108};  // expert 2 slice: b0=41, b1=108, len=67 (2 M-tiles)
        constexpr int rr_t = 108, most_t = 67;
        constexpr float kSentinel = -1234.5f;

        std::vector<float> hx_t;
        fill_activations(rng, hx_t, rr_t, K, "normal");
        std::uniform_int_distribution<int> tok_d(0, n_tok_t - 1);
        std::uniform_real_distribution<float> rw_d(0.1f, 0.9f);
        std::vector<int32_t> h_rtok(rr_t);
        std::vector<float> h_rw(rr_t);
        for (int r = 0; r < rr_t; ++r) {
            h_rtok[r] = tok_d(rng);
            h_rw[r] = rw_d(rng);
        }

        const int kb = K / kBlock;
        const size_t exp_bytes = static_cast<size_t>(W) * kb * kBlockBytes;
        const size_t stride = ((exp_bytes + 255u) / 256u) * 256u;
        std::normal_distribution<float> wdist(0.0f, 1.0f);
        std::vector<uint8_t> h_w(static_cast<size_t>(n_exp) * stride, 0);
        std::vector<int64_t> h_at(n_exp, 0);
        std::vector<std::vector<double>> w_deq(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            h_at[e] = static_cast<int64_t>(static_cast<size_t>(e) * stride);
            std::vector<float> raw_w(static_cast<size_t>(W) * K);
            for (float& v : raw_w) v = wdist(rng);
            std::vector<BlockNvfp4> blk_w;
            quantize_weights_nvfp4(raw_w, W, K, 1.0f, blk_w, w_deq[e]);
            std::memcpy(h_w.data() + h_at[e], blk_w.data(), exp_bytes);
        }

        std::vector<double> ref_m_all(static_cast<size_t>(rr_t) * W, 0.0);
        std::vector<double> ref_s_all(static_cast<size_t>(n_tok_t) * W, 0.0);
        std::vector<double> ref_s_e2(static_cast<size_t>(n_tok_t) * W, 0.0);
        for (int e = 0; e < n_exp; ++e) {
            for (int r = h_bnd[e]; r < h_bnd[e + 1]; ++r) {
                for (int c = 0; c < W; ++c) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) {
                        acc += static_cast<double>(hx_t[static_cast<size_t>(r) * K + k]) *
                               w_deq[e][static_cast<size_t>(c) * K + k];
                    }
                    ref_m_all[static_cast<size_t>(r) * W + c] = acc;
                    ref_s_all[static_cast<size_t>(h_rtok[r]) * W + c] += acc * static_cast<double>(h_rw[r]);
                    if (e == 2) ref_s_e2[static_cast<size_t>(h_rtok[r]) * W + c] += acc * static_cast<double>(h_rw[r]);
                }
            }
        }

        uint8_t* d_w = nullptr;
        int64_t* d_at = nullptr;
        int32_t *d_bnd = nullptr, *d_rtok = nullptr;
        float *d_x = nullptr, *d_rw = nullptr, *d_om = nullptr, *d_os = nullptr;
        void* d_xq = nullptr;
        const size_t om_elems = static_cast<size_t>(rr_t) * ld_dst;
        const size_t os_elems = static_cast<size_t>(n_tok_t) * ld_dst;
        ck(cudaMalloc(&d_w, h_w.size()), "tail w");
        ck(cudaMalloc(&d_at, h_at.size() * sizeof(int64_t)), "tail at");
        ck(cudaMalloc(&d_bnd, sizeof(h_bnd)), "tail bnd");
        ck(cudaMalloc(&d_rtok, h_rtok.size() * sizeof(int32_t)), "tail rtok");
        ck(cudaMalloc(&d_x, hx_t.size() * sizeof(float)), "tail x");
        ck(cudaMalloc(&d_xq, nvfp4_ada::dense_xq_bytes(rr_t, K)), "tail xq");
        ck(cudaMalloc(&d_rw, h_rw.size() * sizeof(float)), "tail rw");
        ck(cudaMalloc(&d_om, om_elems * sizeof(float)), "tail om");
        ck(cudaMalloc(&d_os, os_elems * sizeof(float)), "tail os");
        ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_at, h_at.data(), h_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_bnd, h_bnd, sizeof(h_bnd), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_rtok, h_rtok.data(), h_rtok.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_x, hx_t.data(), hx_t.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        CHECK(nvfp4_ada::quantize_f32(d_x, nullptr, d_xq, K, K, rr_t, st));

        std::vector<float> h_om_init(om_elems, kSentinel);
        std::vector<float> h_os_init(os_elems, 0.0f);
        for (int r = 0; r < n_tok_t; ++r) {
            for (int c = W; c < ld_dst; ++c) h_os_init[static_cast<size_t>(r) * ld_dst + c] = kSentinel;
        }
        std::vector<float> got_om(om_elems), got_os(os_elems);

        auto verify_strided_rows = [&](const std::vector<float>& buf, const std::vector<double>& ref, int row_begin,
                                       int row_end, int total_r, bool untouched_prefix) {
            std::vector<float> active;
            std::vector<double> active_ref;
            active.reserve(static_cast<size_t>(row_end - row_begin) * W);
            active_ref.reserve(static_cast<size_t>(row_end - row_begin) * W);
            for (int r = 0; r < total_r; ++r) {
                for (int c = W; c < ld_dst; ++c) {
                    CHECK(buf[static_cast<size_t>(r) * ld_dst + c] == kSentinel);
                }
                if (r < row_begin) {
                    if (untouched_prefix) {
                        for (int c = 0; c < W; ++c) CHECK(buf[static_cast<size_t>(r) * ld_dst + c] == kSentinel);
                    }
                } else if (r < row_end) {
                    for (int c = 0; c < W; ++c) {
                        active.push_back(buf[static_cast<size_t>(r) * ld_dst + c]);
                        active_ref.push_back(ref[static_cast<size_t>(r) * W + c]);
                    }
                }
            }
            const ErrMetrics em = compare_f64(active, active_ref);
            CHECK(em.non_finite == 0);
            CHECK(em.rel_l2 < 1e-3);
            CHECK(em.cos_sim >= 0.999999);
        };

        // 4a) Multi-expert w_rows=192, ld_dst=195 (vec4==false) via mul / mul_at / mul_scatter / mul_at_scatter.
        ck(cudaMemcpyAsync(d_om, h_om_init.data(), om_elems * sizeof(float), cudaMemcpyHostToDevice, st), "init om");
        CHECK(nvfp4_ada::mul(d_w, W, K, stride, n_exp, d_xq, d_bnd, nullptr, rr_t, most_t, d_om, ld_dst, st, nullptr));
        ck(cudaStreamSynchronize(st), "tail mul sync");
        ck(cudaMemcpy(got_om.data(), d_om, om_elems * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        verify_strided_rows(got_om, ref_m_all, 0, rr_t, rr_t, false);

        ck(cudaMemcpyAsync(d_om, h_om_init.data(), om_elems * sizeof(float), cudaMemcpyHostToDevice, st), "init om");
        CHECK(nvfp4_ada::mul_at(d_w, d_at, W, K, n_exp, d_xq, d_bnd, nullptr, rr_t, most_t, d_om, ld_dst, st, nullptr,
                                /*at_aligned16=*/true));
        ck(cudaStreamSynchronize(st), "tail mul_at sync");
        ck(cudaMemcpy(got_om.data(), d_om, om_elems * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        verify_strided_rows(got_om, ref_m_all, 0, rr_t, rr_t, false);

        ck(cudaMemcpyAsync(d_os, h_os_init.data(), os_elems * sizeof(float), cudaMemcpyHostToDevice, st), "init os");
        CHECK(nvfp4_ada::mul_scatter(d_w, W, K, stride, n_exp, d_xq, d_bnd, d_rtok, d_rw, rr_t, most_t, d_os, ld_dst,
                                     st, nullptr));
        ck(cudaStreamSynchronize(st), "tail mul_scat sync");
        ck(cudaMemcpy(got_os.data(), d_os, os_elems * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        verify_strided_rows(got_os, ref_s_all, 0, n_tok_t, n_tok_t, false);

        ck(cudaMemcpyAsync(d_os, h_os_init.data(), os_elems * sizeof(float), cudaMemcpyHostToDevice, st), "init os");
        CHECK(nvfp4_ada::mul_at_scatter(d_w, d_at, W, K, n_exp, d_xq, d_bnd, d_rtok, d_rw, rr_t, most_t, d_os, ld_dst,
                                        st, nullptr, /*at_aligned16=*/true));
        ck(cudaStreamSynchronize(st), "tail mul_at_scat sync");
        ck(cudaMemcpy(got_os.data(), d_os, os_elems * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        verify_strided_rows(got_os, ref_s_all, 0, n_tok_t, n_tok_t, false);

        // 4b) Single-expert slice n=1 with bounds[0] > 0 (d_bnd + 2 -> rows [41, 108)), verifying rows [0, 41) stay untouched.
        ck(cudaMemcpyAsync(d_om, h_om_init.data(), om_elems * sizeof(float), cudaMemcpyHostToDevice, st), "init om");
        CHECK(nvfp4_ada_v2::mul_v2(d_w + 2 * stride, W, K, stride, 1, d_xq, d_bnd + 2, nullptr, rr_t, most_t, d_om,
                                   ld_dst, st, nullptr));
        ck(cudaStreamSynchronize(st), "slice mul sync");
        ck(cudaMemcpy(got_om.data(), d_om, om_elems * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        verify_strided_rows(got_om, ref_m_all, h_bnd[2], h_bnd[3], rr_t, true);

        ck(cudaMemcpyAsync(d_om, h_om_init.data(), om_elems * sizeof(float), cudaMemcpyHostToDevice, st), "init om");
        CHECK(nvfp4_ada_v2::mul_at_v2(d_w, d_at + 2, W, K, 1, d_xq, d_bnd + 2, nullptr, rr_t, most_t, d_om, ld_dst,
                                      st, nullptr));
        ck(cudaStreamSynchronize(st), "slice mul_at sync");
        ck(cudaMemcpy(got_om.data(), d_om, om_elems * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        verify_strided_rows(got_om, ref_m_all, h_bnd[2], h_bnd[3], rr_t, true);

        ck(cudaMemcpyAsync(d_os, h_os_init.data(), os_elems * sizeof(float), cudaMemcpyHostToDevice, st), "init os");
        CHECK(nvfp4_ada_v2::mul_scatter_v2(d_w + 2 * stride, W, K, stride, 1, d_xq, d_bnd + 2, d_rtok, d_rw, rr_t,
                                           most_t, d_os, ld_dst, st, nullptr));
        ck(cudaStreamSynchronize(st), "slice sc sync");
        ck(cudaMemcpy(got_os.data(), d_os, os_elems * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        verify_strided_rows(got_os, ref_s_e2, 0, n_tok_t, n_tok_t, false);

        ck(cudaMemcpyAsync(d_os, h_os_init.data(), os_elems * sizeof(float), cudaMemcpyHostToDevice, st), "init os");
        CHECK(nvfp4_ada_v2::mul_at_scatter_v2(d_w, d_at + 2, W, K, 1, d_xq, d_bnd + 2, d_rtok, d_rw, rr_t, most_t,
                                              d_os, ld_dst, st, nullptr));
        ck(cudaStreamSynchronize(st), "slice at_sc sync");
        ck(cudaMemcpy(got_os.data(), d_os, os_elems * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        verify_strided_rows(got_os, ref_s_e2, 0, n_tok_t, n_tok_t, false);

        // 4c) Regression test: pre-existing harmless non-sticky CUDA error must NOT be swallowed by falling through
        //     from v2 to v1, and dst must NOT be double-accumulated (1x reference, never 2x).
        for (int use_at = 0; use_at < 2; ++use_at) {
            ck(cudaMemcpyAsync(d_os, h_os_init.data(), os_elems * sizeof(float), cudaMemcpyHostToDevice, st), "init err");
            ck(cudaStreamSynchronize(st), "pre-err sync");
            CHECK(cudaSetDevice(-1) == cudaErrorInvalidDevice);
            CHECK(cudaPeekAtLastError() == cudaErrorInvalidDevice);
            const bool ok_call =
                use_at ? nvfp4_ada::mul_at_scatter(d_w, d_at, W, K, n_exp, d_xq, d_bnd, d_rtok, d_rw, rr_t, most_t,
                                                   d_os, ld_dst, st, nullptr, /*at_aligned16=*/true)
                       : nvfp4_ada::mul_scatter(d_w, W, K, stride, n_exp, d_xq, d_bnd, d_rtok, d_rw, rr_t, most_t,
                                                d_os, ld_dst, st, nullptr);
            CHECK(!ok_call);                         // error MUST propagate as false (never swallowed!)
            CHECK(cudaGetLastError() == cudaSuccess); // consumed by launch_ok(), context remains clean
            ck(cudaStreamSynchronize(st), "post-err sync");
            ck(cudaMemcpy(got_os.data(), d_os, os_elems * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
            verify_strided_rows(got_os, ref_s_all, 0, n_tok_t, n_tok_t, false);  // 1x ref (strictly NOT 2x!)
        }

        ck(cudaFree(d_os), "f"); ck(cudaFree(d_om), "f"); ck(cudaFree(d_rw), "f"); ck(cudaFree(d_xq), "f");
        ck(cudaFree(d_x), "f"); ck(cudaFree(d_rtok), "f"); ck(cudaFree(d_bnd), "f"); ck(cudaFree(d_at), "f");
        ck(cudaFree(d_w), "f");
    }
    std::printf("[PASS] v2_grouped_parity_and_guards (Qwen4 GU 1024x2048 & DN 2048x512, n=8 M_e={0,1,17,64,65,130,0,33}, w_rows=192 ld_dst=195, bounds[0]>0 slice, no-double-scatter & overflow guards)\n");
}

void test_v2_dyn16_and_q64_parity_and_guards(cudaStream_t st) {
    // 1) Exhaustive Dyn16/32/64 boundary parity: active = {1,7,15,16,17,31,32,33,48,63,64,65,129}
    //    across flat & grouped, GU & Down vs v1 and FP64 reference.
    {
        std::mt19937 rng(20261231u);
        const std::vector<int> counts = {1, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 129};
        const int n_exp = static_cast<int>(counts.size());
        const int K = 512, n_ff = 256, w_rows = 256, n_tok = 96;
        int rr = 0, most = 0;
        std::vector<int32_t> h_bounds(n_exp + 1, 0);
        std::vector<uint32_t> h_tiles;
        for (int e = 0; e < n_exp; ++e) {
            h_bounds[e] = rr;
            rr += counts[e];
            most = std::max(most, counts[e]);
            const int nt = (counts[e] + 63) / 64;
            for (int ty = 0; ty < nt; ++ty) {
                h_tiles.push_back((static_cast<uint32_t>(e) << 16) | static_cast<uint32_t>(ty));
            }
        }
        h_bounds[n_exp] = rr;
        const int n_tiles = static_cast<int>(h_tiles.size());

        std::uniform_int_distribution<int> tok_d(0, n_tok - 1);
        std::uniform_real_distribution<float> rw_d(0.05f, 0.95f), sc_d(0.015f, 0.05f);
        std::vector<int32_t> h_from(rr), h_rtok(rr);
        std::vector<float> h_rw(rr), h_gs(n_exp), h_us(n_exp);
        for (int r = 0; r < rr; ++r) {
            h_from[r] = tok_d(rng);
            h_rtok[r] = tok_d(rng);
            h_rw[r] = rw_d(rng);
        }
        for (int e = 0; e < n_exp; ++e) {
            h_gs[e] = sc_d(rng);
            h_us[e] = sc_d(rng);
        }

        std::vector<float> hx;
        fill_activations(rng, hx, n_tok, K, "normal");
        const int kb = K / kBlock;
        const size_t gu_bytes = static_cast<size_t>(2 * n_ff) * kb * kBlockBytes;
        const size_t dn_bytes = static_cast<size_t>(w_rows) * kb * kBlockBytes;
        const size_t gu_stride = ((gu_bytes + 255u) / 256u) * 256u;
        const size_t dn_stride = ((dn_bytes + 255u) / 256u) * 256u;

        std::normal_distribution<float> wdist(0.0f, 1.0f);
        std::vector<uint8_t> h_wgu(n_exp * gu_stride, 0), h_wdn(n_exp * dn_stride, 0);
        std::vector<int64_t> h_at_gu(n_exp), h_at_dn(n_exp);
        std::vector<std::vector<double>> gu_deq(n_exp), dn_deq(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            h_at_gu[e] = static_cast<int64_t>(e * gu_stride);
            h_at_dn[e] = static_cast<int64_t>(e * dn_stride);
            std::vector<float> rgu(static_cast<size_t>(2 * n_ff) * K), rdn(static_cast<size_t>(w_rows) * K);
            for (float& v : rgu) v = wdist(rng);
            for (float& v : rdn) v = wdist(rng);
            std::vector<BlockNvfp4> bgu, bdn;
            quantize_weights_nvfp4(rgu, 2 * n_ff, K, 1.0f, bgu, gu_deq[e]);
            quantize_weights_nvfp4(rdn, w_rows, K, 1.0f, bdn, dn_deq[e]);
            std::memcpy(h_wgu.data() + h_at_gu[e], bgu.data(), gu_bytes);
            std::memcpy(h_wdn.data() + h_at_dn[e], bdn.data(), dn_bytes);
        }

        const float lim = 7.0f;
        std::vector<double> ref_sw(static_cast<size_t>(rr) * n_ff, 0.0);
        std::vector<double> ref_fl(static_cast<size_t>(rr) * w_rows, 0.0);
        std::vector<double> ref_sc(static_cast<size_t>(n_tok) * w_rows, 0.0);
        for (int e = 0; e < n_exp; ++e) {
            for (int r = h_bounds[e]; r < h_bounds[e + 1]; ++r) {
                const int xr = h_from[r];
                for (int c = 0; c < n_ff; ++c) {
                    double dg = 0.0, du = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const double xv = static_cast<double>(hx[static_cast<size_t>(xr) * K + k]);
                        dg += xv * gu_deq[e][static_cast<size_t>(c) * K + k];
                        du += xv * gu_deq[e][static_cast<size_t>(n_ff + c) * K + k];
                    }
                    ref_sw[static_cast<size_t>(r) * n_ff + c] = swiglu_clamp_f64(dg, du, h_gs[e], h_us[e], lim);
                }
                for (int c = 0; c < w_rows; ++c) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) {
                        acc += static_cast<double>(hx[static_cast<size_t>(xr) * K + k]) *
                               dn_deq[e][static_cast<size_t>(c) * K + k];
                    }
                    ref_fl[static_cast<size_t>(r) * w_rows + c] = acc;
                    ref_sc[static_cast<size_t>(h_rtok[r]) * w_rows + c] += acc * static_cast<double>(h_rw[r]);
                }
            }
        }

        uint8_t *d_wgu = nullptr, *d_wdn = nullptr;
        int64_t *d_at_gu = nullptr, *d_at_dn = nullptr;
        int32_t *d_bnd = nullptr, *d_from = nullptr, *d_rtok = nullptr, *d_nt = nullptr;
        uint32_t* d_tiles = nullptr;
        float *d_x = nullptr, *d_rw = nullptr, *d_gs = nullptr, *d_us = nullptr;
        float *d_sw = nullptr, *d_fl = nullptr, *d_grp = nullptr, *d_sc = nullptr, *d_gsc = nullptr;
        void* d_xq = nullptr;

        ck(cudaMalloc(&d_wgu, h_wgu.size()), "d16 wgu");
        ck(cudaMalloc(&d_wdn, h_wdn.size()), "d16 wdn");
        ck(cudaMalloc(&d_at_gu, h_at_gu.size() * sizeof(int64_t)), "d16 agu");
        ck(cudaMalloc(&d_at_dn, h_at_dn.size() * sizeof(int64_t)), "d16 adn");
        ck(cudaMalloc(&d_bnd, h_bounds.size() * sizeof(int32_t)), "d16 bnd");
        ck(cudaMalloc(&d_from, h_from.size() * sizeof(int32_t)), "d16 from");
        ck(cudaMalloc(&d_rtok, h_rtok.size() * sizeof(int32_t)), "d16 rtok");
        ck(cudaMalloc(&d_tiles, h_tiles.size() * sizeof(uint32_t)), "d16 tiles");
        ck(cudaMalloc(&d_nt, sizeof(int32_t)), "d16 nt");
        ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "d16 x");
        ck(cudaMalloc(&d_xq, nvfp4_ada::dense_xq_bytes(n_tok, K)), "d16 xq");
        ck(cudaMalloc(&d_rw, h_rw.size() * sizeof(float)), "d16 rw");
        ck(cudaMalloc(&d_gs, h_gs.size() * sizeof(float)), "d16 gs");
        ck(cudaMalloc(&d_us, h_us.size() * sizeof(float)), "d16 us");
        ck(cudaMalloc(&d_sw, ref_sw.size() * sizeof(float)), "d16 sw");
        ck(cudaMalloc(&d_fl, ref_fl.size() * sizeof(float)), "d16 fl");
        ck(cudaMalloc(&d_grp, ref_fl.size() * sizeof(float)), "d16 grp");
        ck(cudaMalloc(&d_sc, ref_sc.size() * sizeof(float)), "d16 sc");
        ck(cudaMalloc(&d_gsc, ref_sc.size() * sizeof(float)), "d16 gsc");

        ck(cudaMemcpy(d_wgu, h_wgu.data(), h_wgu.size(), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_wdn, h_wdn.data(), h_wdn.size(), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_at_gu, h_at_gu.data(), h_at_gu.size() * sizeof(int64_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_at_dn, h_at_dn.data(), h_at_dn.size() * sizeof(int64_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_bnd, h_bounds.data(), h_bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_from, h_from.data(), h_from.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_rtok, h_rtok.data(), h_rtok.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_nt, &n_tiles, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_gs, h_gs.data(), h_gs.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_us, h_us.data(), h_us.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        CHECK(nvfp4_ada::quantize_f32(d_x, nullptr, d_xq, K, K, n_tok, st));

        ck(cudaMemsetAsync(d_sc, 0, ref_sc.size() * sizeof(float), st), "z");
        ck(cudaMemsetAsync(d_gsc, 0, ref_sc.size() * sizeof(float), st), "z");
        CHECK(nvfp4_ada::mul_at_flat_swiglu(d_wgu, d_at_gu, n_ff, K, d_xq, d_bnd, d_tiles, d_nt, n_tiles, n_tok,
                                            d_sw, n_ff, lim, 1.0f, 1.0f, d_gs, d_us, st, d_from, true));
        CHECK(nvfp4_ada::mul_at_flat(d_wdn, d_at_dn, w_rows, K, d_xq, d_bnd, d_tiles, d_nt, n_tiles, nullptr, n_tok,
                                     d_fl, w_rows, st, d_from, true));
        CHECK(nvfp4_ada::mul_at(d_wdn, d_at_dn, w_rows, K, n_exp, d_xq, d_bnd, nullptr, n_tok, most, d_grp, w_rows,
                                st, d_from, true));
        CHECK(nvfp4_ada::mul_at_scatter_flat(d_wdn, d_at_dn, w_rows, K, d_xq, d_bnd, d_tiles, d_nt, n_tiles, d_rtok,
                                             d_rw, n_tok, d_sc, w_rows, st, d_from, true));
        CHECK(nvfp4_ada::mul_at_scatter(d_wdn, d_at_dn, w_rows, K, n_exp, d_xq, d_bnd, d_rtok, d_rw, n_tok, most,
                                        d_gsc, w_rows, st, d_from, true));
        ck(cudaStreamSynchronize(st), "d16 sync");

        std::vector<float> sw(ref_sw.size()), fl(ref_fl.size()), grp(ref_fl.size()), sc(ref_sc.size()), gsc(ref_sc.size());
        ck(cudaMemcpy(sw.data(), d_sw, sw.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(fl.data(), d_fl, fl.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(grp.data(), d_grp, grp.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(sc.data(), d_sc, sc.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(gsc.data(), d_gsc, gsc.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");

        auto chk_m = [&](const std::vector<float>& g, const std::vector<double>& r, double lim_l2) {
            const ErrMetrics em = compare_f64(g, r);
            CHECK(em.non_finite == 0);
            CHECK(em.rel_l2 < lim_l2);
            CHECK(em.cos_sim >= 0.999999);
        };
        chk_m(sw, ref_sw, 1.5e-3);
        chk_m(fl, ref_fl, 1e-3);
        chk_m(grp, ref_fl, 1e-3);
        chk_m(sc, ref_sc, 1e-3);
        chk_m(gsc, ref_sc, 1e-3);
        // Flat non-scatter vs grouped non-scatter must be bit-identical
        CHECK(std::memcmp(fl.data(), grp.data(), fl.size() * sizeof(float)) == 0);

        ck(cudaFree(d_gsc), "f"); ck(cudaFree(d_sc), "f"); ck(cudaFree(d_grp), "f"); ck(cudaFree(d_fl), "f");
        ck(cudaFree(d_sw), "f"); ck(cudaFree(d_us), "f"); ck(cudaFree(d_gs), "f"); ck(cudaFree(d_rw), "f");
        ck(cudaFree(d_xq), "f"); ck(cudaFree(d_x), "f"); ck(cudaFree(d_nt), "f"); ck(cudaFree(d_tiles), "f");
        ck(cudaFree(d_rtok), "f"); ck(cudaFree(d_from), "f"); ck(cudaFree(d_bnd), "f"); ck(cudaFree(d_at_dn), "f");
        ck(cudaFree(d_at_gu), "f"); ck(cudaFree(d_wdn), "f"); ck(cudaFree(d_wgu), "f");
    }

    // 2) Q64 E2E parity (Zipf E=64 mix of 1..16, 17..32, 33..64, >64 experts; non-uniform per-expert g/u scales;
    //    limit=7.0 & 1e6; from!=nullptr & from==nullptr; zero/subnormal/large rows -> 0 NaN/Inf)
    {
        std::mt19937 rng(20270101u);
        const int E = 64, n_embd = 512, n_ff = 256, n_tok = 256;
        // Zipf-like counts covering all regimes: 0, 1..16, 17..32, 33..64, >64 multi-tile
        std::vector<int> counts(E, 0);
        for (int e = 0; e < E; ++e) {
            if (e == 0) counts[e] = 137;
            else if (e < 4) counts[e] = 75 + e * 5;
            else if (e < 12) counts[e] = 33 + (e * 3) % 32;
            else if (e < 28) counts[e] = 17 + e % 16;
            else if (e < 56) counts[e] = 1 + e % 16;
            else counts[e] = 0;
        }
        std::vector<int32_t> h_bounds(E + 1, 0);
        std::vector<uint32_t> h_tiles;
        int rr = 0;
        for (int e = 0; e < E; ++e) {
            h_bounds[e] = rr;
            rr += counts[e];
            const int nt = (counts[e] + 63) / 64;
            for (int ty = 0; ty < nt; ++ty) {
                h_tiles.push_back((static_cast<uint32_t>(e) << 16) | static_cast<uint32_t>(ty));
            }
        }
        h_bounds[E] = rr;
        const int n_tiles = static_cast<int>(h_tiles.size());

        std::uniform_int_distribution<int> tok_d(0, n_tok - 1);
        std::uniform_real_distribution<float> rw_d(0.05f, 0.95f), sc_d(0.015f, 0.055f);
        std::vector<int32_t> h_tok(rr);
        std::vector<float> h_rw(rr), h_gs(E), h_us(E);
        for (int r = 0; r < rr; ++r) {
            h_tok[r] = tok_d(rng);
            h_rw[r] = rw_d(rng);
        }
        // Dedicate special tokens for adversarial edge-value testing and force them into both large and <=16 experts:
        // tok 0: exact zero row; tok 1: subnormal 1e-40 row; tok 2: large +-1e3 row
        h_tok[0] = 0;
        h_tok[1] = 1;
        h_tok[2] = 2;
        h_tok[h_bounds[28]] = 0;
        h_tok[h_bounds[29]] = 1;
        h_tok[h_bounds[30]] = 2;
        for (int e = 0; e < E; ++e) {
            h_gs[e] = sc_d(rng);
            h_us[e] = sc_d(rng);
        }

        std::vector<float> hx_tok;
        fill_activations(rng, hx_tok, n_tok, n_embd, "heavy_tail");
        for (int c = 0; c < n_embd; ++c) {
            hx_tok[static_cast<size_t>(0) * n_embd + c] = 0.0f;
            hx_tok[static_cast<size_t>(1) * n_embd + c] = 1e-40f;
            hx_tok[static_cast<size_t>(2) * n_embd + c] = (c & 1) ? 1e3f : -1e3f;
        }
        // Direct-order copy (for from == nullptr test)
        std::vector<float> hx_direct(static_cast<size_t>(rr) * n_embd);
        for (int r = 0; r < rr; ++r) {
            std::memcpy(hx_direct.data() + static_cast<size_t>(r) * n_embd,
                        hx_tok.data() + static_cast<size_t>(h_tok[r]) * n_embd,
                        static_cast<size_t>(n_embd) * sizeof(float));
        }

        const size_t gu_bytes = static_cast<size_t>(2 * n_ff) * (n_embd / kBlock) * kBlockBytes;
        const size_t dn_bytes = static_cast<size_t>(n_embd) * (n_ff / kBlock) * kBlockBytes;
        const size_t slot_bytes = ((gu_bytes + dn_bytes + 255u) / 256u) * 256u;
        std::vector<uint8_t> h_pool(E * slot_bytes, 0);
        std::vector<int64_t> h_at(E);
        std::normal_distribution<float> wdist(0.0f, 0.8f);
        for (int e = 0; e < E; ++e) {
            h_at[e] = static_cast<int64_t>(static_cast<size_t>(e) * slot_bytes);
            std::vector<float> rgu(static_cast<size_t>(2 * n_ff) * n_embd), rdn(static_cast<size_t>(n_embd) * n_ff);
            for (float& v : rgu) v = wdist(rng);
            for (float& v : rdn) v = wdist(rng);
            std::vector<BlockNvfp4> bgu, bdn;
            std::vector<double> dgu, ddn;
            quantize_weights_nvfp4(rgu, 2 * n_ff, n_embd, 1.0f, bgu, dgu);
            quantize_weights_nvfp4(rdn, n_embd, n_ff, 1.0f, bdn, ddn);
            std::memcpy(h_pool.data() + h_at[e], bgu.data(), gu_bytes);
            std::memcpy(h_pool.data() + h_at[e] + gu_bytes, bdn.data(), dn_bytes);
        }

        uint8_t* d_pool = nullptr;
        int64_t* d_at = nullptr;
        int32_t *d_bnd = nullptr, *d_tok = nullptr, *d_nt = nullptr;
        uint32_t* d_tiles = nullptr;
        float *d_rw = nullptr, *d_gs = nullptr, *d_us = nullptr;
        float *d_x_tok = nullptr, *d_x_dir = nullptr, *d_hx = nullptr, *d_fo_ref = nullptr, *d_fo_q64 = nullptr;
        void *d_xq_tok = nullptr, *d_xq_dir = nullptr, *d_mq2 = nullptr, *d_hq64 = nullptr;

        ck(cudaMalloc(&d_pool, h_pool.size()), "q64 pool");
        ck(cudaMalloc(&d_at, E * sizeof(int64_t)), "q64 at");
        ck(cudaMalloc(&d_bnd, (E + 1) * sizeof(int32_t)), "q64 bnd");
        ck(cudaMalloc(&d_tok, rr * sizeof(int32_t)), "q64 tok");
        ck(cudaMalloc(&d_tiles, n_tiles * sizeof(uint32_t)), "q64 tiles");
        ck(cudaMalloc(&d_nt, sizeof(int32_t)), "q64 nt");
        ck(cudaMalloc(&d_rw, rr * sizeof(float)), "q64 rw");
        ck(cudaMalloc(&d_gs, E * sizeof(float)), "q64 gs");
        ck(cudaMalloc(&d_us, E * sizeof(float)), "q64 us");
        ck(cudaMalloc(&d_x_tok, hx_tok.size() * sizeof(float)), "q64 xt");
        ck(cudaMalloc(&d_x_dir, hx_direct.size() * sizeof(float)), "q64 xd");
        ck(cudaMalloc(&d_xq_tok, nvfp4_ada::dense_xq_bytes(n_tok, n_embd)), "q64 xqt");
        ck(cudaMalloc(&d_xq_dir, nvfp4_ada::dense_xq_bytes(rr, n_embd)), "q64 xqd");
        ck(cudaMalloc(&d_hx, static_cast<size_t>(rr) * n_ff * sizeof(float)), "q64 hx");
        ck(cudaMalloc(&d_mq2, nvfp4_ada::dense_xq_bytes(rr, n_ff)), "q64 mq2");
        ck(cudaMalloc(&d_hq64, nvfp4_ada::q64_xq_bytes(rr, n_ff)), "q64 hq64");
        ck(cudaMalloc(&d_fo_ref, static_cast<size_t>(n_tok) * n_embd * sizeof(float)), "q64 foref");
        ck(cudaMalloc(&d_fo_q64, static_cast<size_t>(n_tok) * n_embd * sizeof(float)), "q64 foq64");

        ck(cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_at, h_at.data(), E * sizeof(int64_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_bnd, h_bounds.data(), (E + 1) * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_tok, h_tok.data(), rr * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_tiles, h_tiles.data(), n_tiles * sizeof(uint32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_nt, &n_tiles, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_rw, h_rw.data(), rr * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_gs, h_gs.data(), E * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_us, h_us.data(), E * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_x_tok, hx_tok.data(), hx_tok.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_x_dir, hx_direct.data(), hx_direct.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");

        CHECK(nvfp4_ada::quantize_f32(d_x_tok, nullptr, d_xq_tok, n_embd, n_embd, n_tok, st));
        CHECK(nvfp4_ada::quantize_f32(d_x_dir, nullptr, d_xq_dir, n_embd, n_embd, rr, st));

        const float limits[3] = {7.0f, 1e6f, std::numeric_limits<float>::infinity()};
        for (float lim : limits) {
            for (int use_from = 0; use_from < 2; ++use_from) {
                const void* xq_in = use_from ? d_xq_tok : d_xq_dir;
                const int64_t xq_rows = use_from ? n_tok : rr;
                const int32_t* from_p = use_from ? d_tok : nullptr;

                ck(cudaMemsetAsync(d_fo_ref, 0, static_cast<size_t>(n_tok) * n_embd * sizeof(float), st), "z ref");
                ck(cudaMemsetAsync(d_fo_q64, 0, static_cast<size_t>(n_tok) * n_embd * sizeof(float), st), "z q64");

                // Baseline: mul_at_flat_swiglu + quantize_f32 + mul_at_scatter_flat
                CHECK(nvfp4_ada::mul_at_flat_swiglu(d_pool, d_at, n_ff, n_embd, xq_in, d_bnd, d_tiles, d_nt, n_tiles,
                                                    xq_rows, d_hx, n_ff, lim, 1.0f, 1.0f, d_gs, d_us, st, from_p,
                                                    true));
                CHECK(nvfp4_ada::quantize_f32(d_hx, nullptr, d_mq2, n_ff, n_ff, rr, st));
                CHECK(nvfp4_ada::mul_at_scatter_flat(d_pool + gu_bytes, d_at, n_embd, n_ff, d_mq2, d_bnd, d_tiles,
                                                     d_nt, n_tiles, d_tok, d_rw, rr, d_fo_ref, n_embd, st, nullptr,
                                                     true));

                // Q64 fused: mul_at_flat_swiglu_q64 + mul_at_scatter_flat_q64
                CHECK(nvfp4_ada::mul_at_flat_swiglu_q64(d_pool, d_at, n_ff, n_embd, xq_in, d_bnd, d_tiles, d_nt,
                                                        n_tiles, xq_rows, rr, d_hq64, lim, 1.0f, 1.0f, d_gs, d_us, st,
                                                        from_p, true));
                CHECK(nvfp4_ada::mul_at_scatter_flat_q64(d_pool + gu_bytes, d_at, n_embd, n_ff, d_hq64, d_bnd, d_tiles,
                                                         d_nt, n_tiles, d_tok, d_rw, rr, d_fo_q64, n_embd, st, nullptr,
                                                         true));
                ck(cudaStreamSynchronize(st), "q64 sync");

                std::vector<float> fo_ref(static_cast<size_t>(n_tok) * n_embd);
                std::vector<float> fo_q64(static_cast<size_t>(n_tok) * n_embd);
                ck(cudaMemcpy(fo_ref.data(), d_fo_ref, fo_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
                ck(cudaMemcpy(fo_q64.data(), d_fo_q64, fo_q64.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");

                std::vector<double> fo_ref_d(fo_ref.begin(), fo_ref.end());
                const ErrMetrics em = compare_f64(fo_q64, fo_ref_d);
                std::printf("  q64_e2e lim=%.0f from=%d: nan=%d rel_l2=%.3e cos=%.8f\n",
                            lim, use_from, em.non_finite, em.rel_l2, em.cos_sim);
                CHECK(em.non_finite == 0);
                CHECK(em.rel_l2 < 1e-3);
                CHECK(em.cos_sim >= 0.999999);
                // Token 0 had strictly zero input -> exact 0 output
                for (int c = 0; c < n_embd; ++c) {
                    CHECK(fo_q64[static_cast<size_t>(0) * n_embd + c] == 0.0f);
                }
            }
        }

        // 3) Fail-closed guardrails on Q64 APIs (zero kernel launch, clean CUDA error state)
        const uint8_t* unal_w = d_pool + 4;
        const uint8_t* unal_xq = static_cast<const uint8_t*>(d_xq_tok) + 4;
        uint8_t* unal_hq = static_cast<uint8_t*>(d_hq64) + 4;
        CHECK(!nvfp4_ada::mul_at_flat_swiglu_q64(unal_w, d_at, n_ff, n_embd, d_xq_tok, d_bnd, d_tiles, d_nt, n_tiles,
                                                 n_tok, rr, d_hq64, 7.0f, 1.0f, 1.0f, d_gs, d_us, st, d_tok, true));
        CHECK(!nvfp4_ada::mul_at_flat_swiglu_q64(d_pool, d_at, n_ff, n_embd, unal_xq, d_bnd, d_tiles, d_nt, n_tiles,
                                                 n_tok, rr, d_hq64, 7.0f, 1.0f, 1.0f, d_gs, d_us, st, d_tok, true));
        CHECK(!nvfp4_ada::mul_at_flat_swiglu_q64(d_pool, d_at, n_ff, n_embd, d_xq_tok, d_bnd, d_tiles, d_nt, n_tiles,
                                                 n_tok, rr, unal_hq, 7.0f, 1.0f, 1.0f, d_gs, d_us, st, d_tok, true));
        CHECK(!nvfp4_ada::mul_at_flat_swiglu_q64(d_pool, d_at, 192, n_embd, d_xq_tok, d_bnd, d_tiles, d_nt, n_tiles,
                                                 n_tok, rr, d_hq64, 7.0f, 1.0f, 1.0f, d_gs, d_us, st, d_tok, true));
        CHECK(!nvfp4_ada::mul_at_flat_swiglu_q64(d_pool, d_at, n_ff, 192, d_xq_tok, d_bnd, d_tiles, d_nt, n_tiles,
                                                 n_tok, rr, d_hq64, 7.0f, 1.0f, 1.0f, d_gs, d_us, st, d_tok, true));
        CHECK(!nvfp4_ada::mul_at_flat_swiglu_q64(d_pool, d_at, n_ff, n_embd, d_xq_tok, d_bnd, d_tiles, d_nt, 65536,
                                                 n_tok, rr, d_hq64, 7.0f, 1.0f, 1.0f, d_gs, d_us, st, d_tok, true));
        CHECK(!nvfp4_ada::mul_at_flat_swiglu_q64(d_pool, d_at, n_ff, n_embd, d_xq_tok, d_bnd, d_tiles, d_nt, n_tiles,
                                                 n_tok, rr, nullptr, 7.0f, 1.0f, 1.0f, d_gs, d_us, st, d_tok, true));
        CHECK(!nvfp4_ada::mul_at_flat_swiglu_q64(d_pool, d_at, n_ff, n_embd, d_xq_tok, d_bnd, d_tiles, d_nt, n_tiles,
                                                 n_tok, rr, d_hq64, 7.0f, 1.0f, 1.0f, d_gs, d_us, st, d_tok, false));
        CHECK(!nvfp4_ada::mul_at_scatter_flat_q64(unal_w, d_at, n_embd, n_ff, d_hq64, d_bnd, d_tiles, d_nt, n_tiles,
                                                  d_tok, d_rw, rr, d_fo_q64, n_embd, st, nullptr, true));
        CHECK(!nvfp4_ada::mul_at_scatter_flat_q64(d_pool + gu_bytes, d_at, n_embd, n_ff, unal_hq, d_bnd, d_tiles, d_nt,
                                                  n_tiles, d_tok, d_rw, rr, d_fo_q64, n_embd, st, nullptr, true));
        CHECK(!nvfp4_ada::mul_at_scatter_flat_q64(d_pool + gu_bytes, d_at, n_embd, 192, d_hq64, d_bnd, d_tiles, d_nt,
                                                  n_tiles, d_tok, d_rw, rr, d_fo_q64, n_embd, st, nullptr, true));
        CHECK(!nvfp4_ada::mul_at_scatter_flat_q64(d_pool + gu_bytes, d_at, n_embd, n_ff, d_hq64, d_bnd, d_tiles, d_nt,
                                                  65536, d_tok, d_rw, rr, d_fo_q64, n_embd, st, nullptr, true));
        CHECK(!nvfp4_ada::mul_at_scatter_flat_q64(d_pool + gu_bytes, d_at, n_embd, n_ff, nullptr, d_bnd, d_tiles, d_nt,
                                                  n_tiles, d_tok, d_rw, rr, d_fo_q64, n_embd, st, nullptr, true));
        CHECK(!nvfp4_ada::mul_at_scatter_flat_q64(d_pool + gu_bytes, d_at, n_embd, n_ff, d_hq64, d_bnd, d_tiles, d_nt,
                                                  n_tiles, d_tok, d_rw, rr, d_fo_q64, n_embd, st, nullptr, false));
        CHECK(cudaGetLastError() == cudaSuccess);

        ck(cudaFree(d_fo_q64), "f"); ck(cudaFree(d_fo_ref), "f"); ck(cudaFree(d_hq64), "f"); ck(cudaFree(d_mq2), "f");
        ck(cudaFree(d_hx), "f"); ck(cudaFree(d_xq_dir), "f"); ck(cudaFree(d_xq_tok), "f"); ck(cudaFree(d_x_dir), "f");
        ck(cudaFree(d_x_tok), "f"); ck(cudaFree(d_us), "f"); ck(cudaFree(d_gs), "f"); ck(cudaFree(d_rw), "f");
        ck(cudaFree(d_nt), "f"); ck(cudaFree(d_tiles), "f"); ck(cudaFree(d_tok), "f"); ck(cudaFree(d_bnd), "f");
        ck(cudaFree(d_at), "f"); ck(cudaFree(d_pool), "f");
    }
    std::printf("[PASS] v2_dyn16_and_q64_parity_and_guards (active={1..129} Dyn16/32/64 + Zipf E=64 Q64 E2E + edge values + fail-closed)\n");
}

}  // namespace

int main() {
    test_policy_and_rollback_pure();
    test_phase2_pure_policies();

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
    test_v2_2cta_parity_and_determinism(st);
    test_v2_grouped_parity_and_guards(st);
    test_v2_dyn16_and_q64_parity_and_guards(st);
    test_dense_and_prefill_graph_capture(st);
    ck(cudaStreamDestroy(st), "destroy stream");

    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("ALL PASS (poly_nvfp4_ada_test)\n");
    return 0;
}
