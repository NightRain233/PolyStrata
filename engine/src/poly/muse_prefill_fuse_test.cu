// src/poly/muse_prefill_fuse_test.cu - L1 unit tests for SM121 GB10 128G UMA
// L2-hot N-paired FFN & fused non-GEMM prefill kernels for native ModelOpt NVFP4 Muse-Glimmer.
//
// Exit 0: all checks passed; 77: no SM120+ NVFP4 GPU device available (policy test still runs first).
#include "cuda_hw_topo.hpp"
#include "muse_kernels.hpp"
#include "muse_nvfp4_dense.hpp"
#include "muse_prefill_fuse.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strata::poly;

#define CHECK(cond, msg)                                                                                \
    do {                                                                                                \
        if (!(cond)) {                                                                                  \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                      \
            std::exit(1);                                                                               \
        }                                                                                               \
    } while (0)

inline void ck_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct PolicyGuard {
    ~PolicyGuard() {
        muse_nvfp4_dense::set_sm121_l2_prefill_for_test(-1);
        cuda_detail::set_cuda_autotune_override_for_test(-1);
        cuda_detail::set_cuda_hw_topo_override_for_test(nullptr);
    }
};

// Deterministic PRNG (xorshift64*)
struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint32_t next_u32() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return static_cast<uint32_t>((s * 0x2545F4914F6CDD1Dull) >> 32);
    }
    float uniform(float lo, float hi) {
        const float u = static_cast<float>(next_u32() & 0x00FFFFFFu) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
};

inline size_t sf_swizzle_128x4_host(int r, int k_blk, int k_sc_pad16) noexcept {
    const size_t tile_r = static_cast<size_t>(r) >> 7;
    const size_t tile_k = static_cast<size_t>(k_blk) >> 2;
    const size_t r_mod = static_cast<size_t>(r) & 31u;
    const size_t r_grp = (static_cast<size_t>(r) >> 5) & 3u;
    const size_t k_in = static_cast<size_t>(k_blk) & 3u;
    const size_t tiles_per_row = static_cast<size_t>(k_sc_pad16) >> 2;
    return (tile_r * tiles_per_row + tile_k) * 512u + r_mod * 16u + r_grp * 4u + k_in;
}

inline int pad16(int n) noexcept { return (n + 15) & ~15; }
inline int pad128(int n) noexcept { return (n + 127) & ~127; }
inline int k_sc_pad(int k) noexcept { return (((k / 16) + 3) / 4) * 4; }

float ue4m3_to_f32(uint8_t x) {
    const uint8_t ax = x & 0x7Fu;
    if (ax == 0u || ax == 0x7Fu) return 0.0f;
    const uint32_t e = (ax >> 3) & 0x0Fu;
    const uint32_t m = ax & 0x07u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    const uint32_t bits = ((e + 120u) << 23) | (m << 20);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint8_t f32_to_ue4m3(float v) {
    if (!(v > 0.0f)) return 0u;
    const float vc = std::min(v, 448.0f);
    uint8_t best = 1u;
    float best_err = std::fabs(vc - ue4m3_to_f32(1u));
    for (uint32_t c = 2u; c <= 0x7Eu; ++c) {
        const float d = std::fabs(vc - ue4m3_to_f32(static_cast<uint8_t>(c)));
        if (d < best_err) {
            best_err = d;
            best = static_cast<uint8_t>(c);
        }
    }
    return best;
}

uint8_t f32_to_e2m1(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = std::fabs(v);
    static constexpr float kPos[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint8_t best = 0u;
    float best_err = std::fabs(a - kPos[0]);
    for (uint8_t i = 1u; i < 8u; ++i) {
        const float d = std::fabs(a - kPos[i]);
        if (d < best_err) {
            best_err = d;
            best = i;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

float e2m1_to_f32(uint8_t nib) {
    static constexpr float kTab[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kTab[nib & 15u];
}

__nv_bfloat16 f32_to_bf16_host(float v) {
    return __float2bfloat16(v);
}

float bf16_to_f32_host(__nv_bfloat16 b) {
    return __bfloat162float(b);
}

double cosine_and_max_err(const std::vector<float>& a, const std::vector<float>& b, float& out_max_err) {
    CHECK(a.size() == b.size() && !a.empty(), "cosine_and_max_err: size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite value detected");
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    out_max_err = mx;
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

void dequant_cublaslt_nvfp4(const std::vector<uint8_t>& fp4, const std::vector<uint8_t>& sf,
                            int rows, int cols, int k_sc_pad16, float gx, std::vector<float>& out) {
    out.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    const int row_bytes = cols / 2;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; c += 16) {
            const int sb = c / 16;
            const uint8_t sc_b = sf[sf_swizzle_128x4_host(r, sb, k_sc_pad16)];
            const float sc = ue4m3_to_f32(sc_b) * gx;
            for (int k = 0; k < 16; k += 2) {
                const uint8_t byte = fp4[static_cast<size_t>(r) * row_bytes + (c + k) / 2];
                out[static_cast<size_t>(r) * cols + c + k] = e2m1_to_f32(byte & 0x0Fu) * sc;
                out[static_cast<size_t>(r) * cols + c + k + 1] = e2m1_to_f32(byte >> 4) * sc;
            }
        }
    }
}

void quant_dequant_nvfp4_ref(const std::vector<float>& src, int rows, int cols, float gx, std::vector<float>& out) {
    out.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; c += 16) {
            float amax = 0.0f;
            for (int k = 0; k < 16; ++k) amax = std::max(amax, std::fabs(src[static_cast<size_t>(r) * cols + c + k]));
            const uint8_t sc_b = f32_to_ue4m3((gx > 0.0f) ? (amax / (6.0f * gx)) : 0.0f);
            const float sc = ue4m3_to_f32(sc_b) * gx;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (int k = 0; k < 16; ++k) {
                const uint8_t q = f32_to_e2m1(src[static_cast<size_t>(r) * cols + c + k] * inv);
                out[static_cast<size_t>(r) * cols + c + k] = e2m1_to_f32(q) * sc;
            }
        }
    }
}

void pack_ggml_nvfp4(const std::vector<float>& vals, int n_out, int n_in, float w_scale,
                     std::vector<uint8_t>& ggml_out) {
    const int bpr = n_in / 64;
    ggml_out.assign(static_cast<size_t>(n_out) * static_cast<size_t>(bpr) * 36u, 0u);
    for (int r = 0; r < n_out; ++r) {
        for (int g = 0; g < bpr; ++g) {
            uint8_t* blk = ggml_out.data() + (static_cast<size_t>(r) * bpr + g) * 36u;
            for (int sb = 0; sb < 4; ++sb) {
                const float* src = vals.data() + static_cast<size_t>(r) * n_in + static_cast<size_t>(g) * 64u + sb * 16;
                float amax = 0.0f;
                for (int k = 0; k < 16; ++k) amax = std::max(amax, std::fabs(src[k]));
                const uint8_t sc_b = f32_to_ue4m3((w_scale > 0.0f) ? (amax / (6.0f * w_scale)) : 0.0f);
                const float sc = ue4m3_to_f32(sc_b) * w_scale;
                const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                blk[sb] = sc_b;
                uint8_t nib[16];
                for (int k = 0; k < 16; ++k) nib[k] = f32_to_e2m1(src[k] * inv);
                for (int j = 0; j < 8; ++j) {
                    blk[4 + sb * 8 + j] = static_cast<uint8_t>((nib[j] & 0x0Fu) | ((nib[8 + j] & 0x0Fu) << 4));
                }
            }
        }
    }
}

void host_rms_norm_row(const float* in, const float* w, float eps, int n, float* out) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += static_cast<double>(in[i]) * static_cast<double>(in[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    for (int i = 0; i < n; ++i) out[i] = in[i] * inv * (w ? w[i] : 1.0f);
}

// ------------------------------------------------------------------ Test 7: Policy / Rollback

void test_policy_and_rollback() {
    std::printf("[Test 7] Policy whitelist & atomic rollback...\n");
    PolicyGuard guard;
    muse_nvfp4_dense::set_sm121_l2_prefill_for_test(-1);
    cuda_detail::set_cuda_autotune_override_for_test(1);

    // 1. sm_120 96G Linux (188 SMs) -> MUST be false
    cuda_detail::CudaHwTopo t120{};
    t120.sm_major = 12;
    t120.sm_minor = 0;
    t120.sm_count = 188;
    t120.total_vram_bytes = uint64_t(96) << 30;
    t120.host_ram_bytes = uint64_t(128) << 30;
    cuda_detail::set_cuda_hw_topo_override_for_test(&t120);
    CHECK(!muse_nvfp4_dense::sm121_l2_prefill_enabled(188), "sm120 188-SM must be false");
    CHECK(!muse_nvfp4_dense::sm121_l2_prefill_enabled(0), "sm120 default sm_count must be false");

    // 2. sm_89 24G Linux (128 SMs) -> MUST be false
    cuda_detail::CudaHwTopo t89{};
    t89.sm_major = 8;
    t89.sm_minor = 9;
    t89.sm_count = 128;
    t89.total_vram_bytes = uint64_t(24) << 30;
    t89.host_ram_bytes = uint64_t(128) << 30;
    cuda_detail::set_cuda_hw_topo_override_for_test(&t89);
    CHECK(!muse_nvfp4_dense::sm121_l2_prefill_enabled(128), "sm89 must be false");
    CHECK(!muse_nvfp4_dense::sm121_l2_prefill_enabled(0), "sm89 sm_count=0 must be false");

    // 3. sm_121 Windows/WDDM -> MUST be false
    cuda_detail::CudaHwTopo t121_win{};
    t121_win.sm_major = 12;
    t121_win.sm_minor = 1;
    t121_win.sm_count = 48;
    t121_win.total_vram_bytes = uint64_t(128) << 30;
    t121_win.host_ram_bytes = uint64_t(128) << 30;
    t121_win.is_windows = true;
    t121_win.is_wddm = true;
    cuda_detail::set_cuda_hw_topo_override_for_test(&t121_win);
    CHECK(!muse_nvfp4_dense::sm121_l2_prefill_enabled(48), "sm121 Windows/WDDM must be false");

    // 4. sm_121 < 100 GiB -> MUST be false
    cuda_detail::CudaHwTopo t121_64g{};
    t121_64g.sm_major = 12;
    t121_64g.sm_minor = 1;
    t121_64g.sm_count = 48;
    t121_64g.total_vram_bytes = uint64_t(64) << 30;
    t121_64g.host_ram_bytes = uint64_t(64) << 30;
    cuda_detail::set_cuda_hw_topo_override_for_test(&t121_64g);
    CHECK(!muse_nvfp4_dense::sm121_l2_prefill_enabled(48), "sm121 64G must be false");

    // 5. Verified sm_121 GB10 128G UMA Linux -> true iff AUTOTUNE=1 && !sm120_plan_enabled
    cuda_detail::CudaHwTopo t121{};
    t121.sm_major = 12;
    t121.sm_minor = 1;
    t121.sm_count = 48;
    t121.total_vram_bytes = uint64_t(120) << 30;
    t121.host_ram_bytes = uint64_t(120) << 30;
    t121.is_integrated = true;
    cuda_detail::set_cuda_hw_topo_override_for_test(&t121);
    CHECK(muse_nvfp4_dense::sm121_l2_prefill_enabled(48), "verified sm121 GB10 128G UMA must be true");
    CHECK(!muse_nvfp4_dense::sm121_l2_prefill_enabled(128), "high-SM sm120_plan_enabled must disable sm121_l2_prefill");

    // Atomic rollback: AUTOTUNE=0 -> false
    cuda_detail::set_cuda_autotune_override_for_test(0);
    CHECK(!muse_nvfp4_dense::sm121_l2_prefill_enabled(48), "AUTOTUNE=0 must disable sm121_l2_prefill");

    // C++ test override
    cuda_detail::set_cuda_autotune_override_for_test(1);
    muse_nvfp4_dense::set_sm121_l2_prefill_for_test(0);
    CHECK(!muse_nvfp4_dense::sm121_l2_prefill_enabled(48), "override=0 must force false");
    cuda_detail::set_cuda_hw_topo_override_for_test(&t89);
    cuda_detail::set_cuda_autotune_override_for_test(0);
    muse_nvfp4_dense::set_sm121_l2_prefill_for_test(1);
    CHECK(muse_nvfp4_dense::sm121_l2_prefill_enabled(128), "override=1 must force true");
    std::printf("  PASS\n");
}

// ------------------------------------------------------------------ Test 1: swiglu_pair_bf16_slice_to_nvfp4

void test_swiglu_pair_slice() {
    std::printf("[Test 1] swiglu_pair_bf16_slice_to_nvfp4 (M={16,17,300,2048}, n_ff={256,896,1536})...\n");
    Rng rng(101);
    const int Ms[] = {16, 17, 300, 2048};
    const int Nffs[] = {256, 896, 1536};
    const float static_gx = 0.0025f;

    for (int n_ff : Nffs) {
        const int pair_n = (n_ff >= 768) ? 768 : n_ff;
        const int ksp = k_sc_pad(n_ff);
        for (int M : Ms) {
            const int mg = pad16(M);
            const int mp128 = pad128(M);
            const size_t fp4_bytes = static_cast<size_t>(mg) * static_cast<size_t>(n_ff / 2);
            const size_t sf_bytes = static_cast<size_t>(mp128) * static_cast<size_t>(ksp);

            std::vector<float> h_gate(static_cast<size_t>(M) * n_ff);
            std::vector<float> h_up(static_cast<size_t>(M) * n_ff);
            std::vector<float> h_ref_f32(static_cast<size_t>(M) * n_ff);
            for (size_t i = 0; i < h_gate.size(); ++i) {
                const float g = bf16_to_f32_host(f32_to_bf16_host(rng.uniform(-3.0f, 3.0f)));
                const float u = bf16_to_f32_host(f32_to_bf16_host(rng.uniform(-3.0f, 3.0f)));
                h_gate[i] = g;
                h_up[i] = u;
                h_ref_f32[i] = (g / (1.0f + std::exp(-g))) * u;
            }
            std::vector<float> h_ref_nv4;
            quant_dequant_nvfp4_ref(h_ref_f32, M, n_ff, static_gx, h_ref_nv4);

            uint8_t *d_fp4 = nullptr, *d_sf = nullptr;
            __nv_bfloat16* d_pair = nullptr;
            ck_cuda(cudaMalloc(&d_fp4, fp4_bytes), "t1 d_fp4");
            ck_cuda(cudaMalloc(&d_sf, sf_bytes), "t1 d_sf");
            ck_cuda(cudaMalloc(&d_pair, static_cast<size_t>(mg) * static_cast<size_t>(2 * pair_n) * sizeof(__nv_bfloat16)),
                    "t1 d_pair");
            ck_cuda(cudaMemset(d_fp4, 0xA5, fp4_bytes), "t1 poison fp4");
            ck_cuda(cudaMemset(d_sf, 0xA5, sf_bytes), "t1 poison sf");

            for (int col0 = 0; col0 < n_ff; col0 += pair_n) {
                const int ns_cur = std::min(pair_n, n_ff - col0);
                std::vector<__nv_bfloat16> h_pair(static_cast<size_t>(mg) * static_cast<size_t>(2 * ns_cur),
                                                  f32_to_bf16_host(0.0f));
                for (int r = 0; r < M; ++r) {
                    for (int c = 0; c < ns_cur; ++c) {
                        h_pair[static_cast<size_t>(r) * (2 * ns_cur) + c] =
                            f32_to_bf16_host(h_gate[static_cast<size_t>(r) * n_ff + col0 + c]);
                        h_pair[static_cast<size_t>(r) * (2 * ns_cur) + ns_cur + c] =
                            f32_to_bf16_host(h_up[static_cast<size_t>(r) * n_ff + col0 + c]);
                    }
                }
                ck_cuda(cudaMemcpy(d_pair, h_pair.data(), h_pair.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
                        "t1 h2d pair");
                muse_prefill_fuse::swiglu_pair_bf16_slice_to_nvfp4(
                    d_pair, d_fp4, d_sf, M, mg, mp128, n_ff, col0, ns_cur, ksp, static_gx, nullptr);
            }
            ck_cuda(cudaDeviceSynchronize(), "t1 sync");

            std::vector<uint8_t> h_fp4(fp4_bytes), h_sf(sf_bytes);
            ck_cuda(cudaMemcpy(h_fp4.data(), d_fp4, fp4_bytes, cudaMemcpyDeviceToHost), "t1 d2h fp4");
            ck_cuda(cudaMemcpy(h_sf.data(), d_sf, sf_bytes, cudaMemcpyDeviceToHost), "t1 d2h sf");

            // Check padding rows strictly zeroed.
            for (int r = M; r < mg; ++r) {
                for (int b = 0; b < n_ff / 2; ++b) {
                    CHECK(h_fp4[static_cast<size_t>(r) * (n_ff / 2) + b] == 0u, "t1 fp4 pad row not zeroed");
                }
            }
            for (int r = M; r < mp128; ++r) {
                for (int sb = 0; sb < n_ff / 16; ++sb) {
                    CHECK(h_sf[sf_swizzle_128x4_host(r, sb, ksp)] == 0u, "t1 sf pad row not zeroed");
                }
            }

            std::vector<float> h_got;
            dequant_cublaslt_nvfp4(h_fp4, h_sf, M, n_ff, ksp, static_gx, h_got);
            float max_err = 0.0f;
            const double cos_nv4 = cosine_and_max_err(h_got, h_ref_nv4, max_err);
            float max_err_f32 = 0.0f;
            const double cos_f32 = cosine_and_max_err(h_got, h_ref_f32, max_err_f32);
            CHECK(cos_nv4 >= 0.9995, "t1 cos vs ref nvfp4 < 0.9995");
            CHECK(cos_f32 >= 0.992, "t1 cos vs ref f32 < 0.992");

            (void) cudaFree(d_pair);
            (void) cudaFree(d_sf);
            (void) cudaFree(d_fp4);
        }
    }
    std::printf("  PASS\n");
}

// ------------------------------------------------------------------ Test 2: muse_post_add_pre_norm_to_nvfp4_static

void test_post_add_pre_norm_to_nvfp4_static() {
    std::printf("[Test 2] muse_post_add_pre_norm_to_nvfp4_static (n_embd={256,4096,5120}, bf16 & f32)...\n");
    Rng rng(202);
    const int Embs[] = {256, 4096, 5120};
    const int Ms[] = {17, 300};
    const float post_eps = 1e-8f;
    const float pre_eps = 1e-6f;
    const float static_gx = 0.0020f;

    for (int n_embd : Embs) {
        const int ksp = k_sc_pad(n_embd);
        for (int M : Ms) {
            for (bool y_is_bf16 : {false, true}) {
                const int mg = pad16(M);
                const int mp128 = pad128(M);
                const size_t n_el = static_cast<size_t>(M) * n_embd;

                std::vector<float> h_y_f32(n_el), h_r0(n_el), h_wp(n_embd), h_wr(n_embd);
                std::vector<__nv_bfloat16> h_y_bf16(n_el);
                for (size_t i = 0; i < n_el; ++i) {
                    const float yv = rng.uniform(-2.0f, 2.0f);
                    h_y_bf16[i] = f32_to_bf16_host(yv);
                    h_y_f32[i] = y_is_bf16 ? bf16_to_f32_host(h_y_bf16[i]) : yv;
                    h_r0[i] = rng.uniform(-2.0f, 2.0f);
                }
                for (int i = 0; i < n_embd; ++i) {
                    h_wp[i] = rng.uniform(0.5f, 1.5f);
                    h_wr[i] = rng.uniform(0.5f, 1.5f);
                }

                float *d_y_f32 = nullptr, *d_r_ref = nullptr, *d_r_got = nullptr;
                float *d_wp = nullptr, *d_wr = nullptr, *d_xn_ref = nullptr;
                __nv_bfloat16* d_y_bf16 = nullptr;
                uint8_t *d_fp4 = nullptr, *d_sf = nullptr;
                const size_t fp4_b = static_cast<size_t>(mg) * static_cast<size_t>(n_embd / 2);
                const size_t sf_b = static_cast<size_t>(mp128) * static_cast<size_t>(ksp);

                ck_cuda(cudaMalloc(&d_y_f32, n_el * sizeof(float)), "t2 y_f32");
                ck_cuda(cudaMalloc(&d_y_bf16, n_el * sizeof(__nv_bfloat16)), "t2 y_bf16");
                ck_cuda(cudaMalloc(&d_r_ref, n_el * sizeof(float)), "t2 r_ref");
                ck_cuda(cudaMalloc(&d_r_got, n_el * sizeof(float)), "t2 r_got");
                ck_cuda(cudaMalloc(&d_wp, n_embd * sizeof(float)), "t2 wp");
                ck_cuda(cudaMalloc(&d_wr, n_embd * sizeof(float)), "t2 wr");
                ck_cuda(cudaMalloc(&d_xn_ref, n_el * sizeof(float)), "t2 xn_ref");
                ck_cuda(cudaMalloc(&d_fp4, fp4_b), "t2 fp4");
                ck_cuda(cudaMalloc(&d_sf, sf_b), "t2 sf");

                ck_cuda(cudaMemcpy(d_y_f32, h_y_f32.data(), n_el * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d yf");
                ck_cuda(cudaMemcpy(d_y_bf16, h_y_bf16.data(), n_el * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
                        "t2 h2d yb");
                ck_cuda(cudaMemcpy(d_r_ref, h_r0.data(), n_el * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d rref");
                ck_cuda(cudaMemcpy(d_r_got, h_r0.data(), n_el * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d rgot");
                ck_cuda(cudaMemcpy(d_wp, h_wp.data(), n_embd * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d wp");
                ck_cuda(cudaMemcpy(d_wr, h_wr.data(), n_embd * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d wr");
                ck_cuda(cudaMemset(d_fp4, 0xA5, fp4_b), "t2 poison fp4");
                ck_cuda(cudaMemset(d_sf, 0xA5, sf_b), "t2 poison sf");

                // Reference: existing muse_post_add_pre_rms_norm_f32
                muse_post_add_pre_rms_norm_f32(d_y_f32, d_wp, post_eps, d_r_ref, d_wr, pre_eps, d_xn_ref,
                                               n_embd, M, nullptr);
                // Fused candidate
                muse_prefill_fuse::muse_post_add_pre_norm_to_nvfp4_static(
                    y_is_bf16 ? static_cast<const void*>(d_y_bf16) : static_cast<const void*>(d_y_f32),
                    y_is_bf16, d_wp, post_eps, d_r_got, d_wr, pre_eps, d_fp4, d_sf,
                    n_embd, M, mg, mp128, ksp, static_gx, nullptr);
                ck_cuda(cudaDeviceSynchronize(), "t2 sync");

                std::vector<float> h_r_ref(n_el), h_r_got(n_el), h_xn_ref(n_el);
                std::vector<uint8_t> h_fp4(fp4_b), h_sf(sf_b);
                ck_cuda(cudaMemcpy(h_r_ref.data(), d_r_ref, n_el * sizeof(float), cudaMemcpyDeviceToHost), "t2 d2h rr");
                ck_cuda(cudaMemcpy(h_r_got.data(), d_r_got, n_el * sizeof(float), cudaMemcpyDeviceToHost), "t2 d2h rg");
                ck_cuda(cudaMemcpy(h_xn_ref.data(), d_xn_ref, n_el * sizeof(float), cudaMemcpyDeviceToHost), "t2 d2h xn");
                ck_cuda(cudaMemcpy(h_fp4.data(), d_fp4, fp4_b, cudaMemcpyDeviceToHost), "t2 d2h fp4");
                ck_cuda(cudaMemcpy(h_sf.data(), d_sf, sf_b, cudaMemcpyDeviceToHost), "t2 d2h sf");

                float r_max_err = 0.0f;
                const double r_cos = cosine_and_max_err(h_r_got, h_r_ref, r_max_err);
                CHECK(r_max_err < 1e-5f && r_cos >= 0.999999, "t2 FP32 residual r_ mismatch");

                for (int r = M; r < mg; ++r) {
                    for (int b = 0; b < n_embd / 2; ++b) {
                        CHECK(h_fp4[static_cast<size_t>(r) * (n_embd / 2) + b] == 0u, "t2 fp4 pad row not zeroed");
                    }
                }
                for (int r = M; r < mp128; ++r) {
                    for (int sb = 0; sb < n_embd / 16; ++sb) {
                        CHECK(h_sf[sf_swizzle_128x4_host(r, sb, ksp)] == 0u, "t2 sf pad row not zeroed");
                    }
                }

                std::vector<float> h_got_nv4, h_ref_nv4;
                dequant_cublaslt_nvfp4(h_fp4, h_sf, M, n_embd, ksp, static_gx, h_got_nv4);
                quant_dequant_nvfp4_ref(h_xn_ref, M, n_embd, static_gx, h_ref_nv4);
                float nv4_err = 0.0f;
                const double nv4_cos = cosine_and_max_err(h_got_nv4, h_ref_nv4, nv4_err);
                CHECK(nv4_cos >= 0.9995, "t2 NVFP4 activation cosine < 0.9995");

                (void) cudaFree(d_sf);
                (void) cudaFree(d_fp4);
                (void) cudaFree(d_xn_ref);
                (void) cudaFree(d_wr);
                (void) cudaFree(d_wp);
                (void) cudaFree(d_r_got);
                (void) cudaFree(d_r_ref);
                (void) cudaFree(d_y_bf16);
                (void) cudaFree(d_y_f32);
            }
        }
    }
    std::printf("  PASS\n");
}

// ------------------------------------------------------------------ Test 3: BF16 Norm + Amax Kernels

void test_bf16_norm_amax_kernels() {
    std::printf("[Test 3] muse_post_add_pre_norm_amax_bf16, muse_pre_norm_amax_bf16, muse_post_norm_add_r_bf16...\n");
    Rng rng(303);
    const int Embs[] = {256, 4096, 5120};
    const int M = 65;
    const float post_eps = 1e-8f;
    const float pre_eps = 1e-6f;

    for (int n_embd : Embs) {
        const size_t n_el = static_cast<size_t>(M) * n_embd;
        std::vector<float> h_y(n_el), h_r0(n_el), h_wp(n_embd), h_wr(n_embd);
        std::vector<__nv_bfloat16> h_y_bf16(n_el);
        for (size_t i = 0; i < n_el; ++i) {
            h_y_bf16[i] = f32_to_bf16_host(rng.uniform(-2.5f, 2.5f));
            h_y[i] = bf16_to_f32_host(h_y_bf16[i]);
            h_r0[i] = rng.uniform(-2.0f, 2.0f);
        }
        for (int i = 0; i < n_embd; ++i) {
            h_wp[i] = rng.uniform(0.5f, 1.5f);
            h_wr[i] = rng.uniform(0.5f, 1.5f);
        }

        // Host references
        std::vector<float> h_r_post_ref(n_el), h_xn_post_ref(n_el), h_xn_pre_ref(n_el);
        std::vector<float> tmp(n_embd);
        for (int r = 0; r < M; ++r) {
            host_rms_norm_row(h_y.data() + r * n_embd, h_wp.data(), post_eps, n_embd, tmp.data());
            for (int c = 0; c < n_embd; ++c) h_r_post_ref[r * n_embd + c] = h_r0[r * n_embd + c] + tmp[c];
            host_rms_norm_row(h_r_post_ref.data() + r * n_embd, h_wr.data(), pre_eps, n_embd,
                              h_xn_post_ref.data() + r * n_embd);
            host_rms_norm_row(h_r0.data() + r * n_embd, h_wr.data(), pre_eps, n_embd,
                              h_xn_pre_ref.data() + r * n_embd);
        }

        __nv_bfloat16 *d_y = nullptr, *d_dst = nullptr;
        float *d_r = nullptr, *d_wp = nullptr, *d_wr = nullptr;
        uint32_t* d_amax = nullptr;
        ck_cuda(cudaMalloc(&d_y, n_el * sizeof(__nv_bfloat16)), "t3 y");
        ck_cuda(cudaMalloc(&d_dst, n_el * sizeof(__nv_bfloat16)), "t3 dst");
        ck_cuda(cudaMalloc(&d_r, n_el * sizeof(float)), "t3 r");
        ck_cuda(cudaMalloc(&d_wp, n_embd * sizeof(float)), "t3 wp");
        ck_cuda(cudaMalloc(&d_wr, n_embd * sizeof(float)), "t3 wr");
        ck_cuda(cudaMalloc(&d_amax, sizeof(uint32_t)), "t3 amax");
        ck_cuda(cudaMemcpy(d_y, h_y_bf16.data(), n_el * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "t3 h2d y");
        ck_cuda(cudaMemcpy(d_wp, h_wp.data(), n_embd * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d wp");
        ck_cuda(cudaMemcpy(d_wr, h_wr.data(), n_embd * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d wr");

        // 3a. muse_post_add_pre_norm_amax_bf16
        ck_cuda(cudaMemcpy(d_r, h_r0.data(), n_el * sizeof(float), cudaMemcpyHostToDevice), "t3a h2d r");
        ck_cuda(cudaMemset(d_amax, 0, sizeof(uint32_t)), "t3a zero amax");
        muse_prefill_fuse::muse_post_add_pre_norm_amax_bf16(
            d_y, /*y_is_bf16=*/true, d_wp, post_eps, d_r, d_wr, pre_eps, d_dst, d_amax, n_embd, M, nullptr);
        ck_cuda(cudaDeviceSynchronize(), "t3a sync");
        std::vector<float> h_r_got(n_el);
        std::vector<__nv_bfloat16> h_dst(n_el);
        uint32_t amax_bits = 0;
        ck_cuda(cudaMemcpy(h_r_got.data(), d_r, n_el * sizeof(float), cudaMemcpyDeviceToHost), "t3a d2h r");
        ck_cuda(cudaMemcpy(h_dst.data(), d_dst, n_el * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "t3a d2h dst");
        ck_cuda(cudaMemcpy(&amax_bits, d_amax, sizeof(uint32_t), cudaMemcpyDeviceToHost), "t3a d2h amax");
        float amax_got = 0.0f;
        std::memcpy(&amax_got, &amax_bits, 4);
        float r_err = 0.0f;
        (void) cosine_and_max_err(h_r_got, h_r_post_ref, r_err);
        CHECK(r_err < 1e-4f, "t3a r_ mismatch");
        std::vector<float> h_dst_f32(n_el);
        float true_amax = 0.0f;
        for (size_t i = 0; i < n_el; ++i) {
            h_dst_f32[i] = bf16_to_f32_host(h_dst[i]);
            true_amax = std::max(true_amax, std::fabs(h_dst_f32[i]));
        }
        float xn_err = 0.0f;
        const double xn_cos = cosine_and_max_err(h_dst_f32, h_xn_post_ref, xn_err);
        CHECK(xn_cos >= 0.9999 && std::fabs(amax_got - true_amax) < 1e-5f, "t3a bf16/amax mismatch");

        // 3b. muse_pre_norm_amax_bf16
        ck_cuda(cudaMemcpy(d_r, h_r0.data(), n_el * sizeof(float), cudaMemcpyHostToDevice), "t3b h2d r");
        ck_cuda(cudaMemset(d_amax, 0, sizeof(uint32_t)), "t3b zero amax");
        muse_prefill_fuse::muse_pre_norm_amax_bf16(d_r, d_wr, pre_eps, d_dst, d_amax, n_embd, M, nullptr);
        ck_cuda(cudaDeviceSynchronize(), "t3b sync");
        ck_cuda(cudaMemcpy(h_dst.data(), d_dst, n_el * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "t3b d2h dst");
        ck_cuda(cudaMemcpy(&amax_bits, d_amax, sizeof(uint32_t), cudaMemcpyDeviceToHost), "t3b d2h amax");
        std::memcpy(&amax_got, &amax_bits, 4);
        true_amax = 0.0f;
        for (size_t i = 0; i < n_el; ++i) {
            h_dst_f32[i] = bf16_to_f32_host(h_dst[i]);
            true_amax = std::max(true_amax, std::fabs(h_dst_f32[i]));
        }
        const double pre_cos = cosine_and_max_err(h_dst_f32, h_xn_pre_ref, xn_err);
        CHECK(pre_cos >= 0.9999 && std::fabs(amax_got - true_amax) < 1e-5f, "t3b pre_norm bf16/amax mismatch");

        // 3c. muse_post_norm_add_r_bf16
        ck_cuda(cudaMemcpy(d_r, h_r0.data(), n_el * sizeof(float), cudaMemcpyHostToDevice), "t3c h2d r");
        muse_prefill_fuse::muse_post_norm_add_r_bf16(d_y, d_wp, post_eps, d_r, n_embd, M, nullptr);
        ck_cuda(cudaDeviceSynchronize(), "t3c sync");
        ck_cuda(cudaMemcpy(h_r_got.data(), d_r, n_el * sizeof(float), cudaMemcpyDeviceToHost), "t3c d2h r");
        (void) cosine_and_max_err(h_r_got, h_r_post_ref, r_err);
        CHECK(r_err < 1e-4f, "t3c post_norm_add_r mismatch");

        (void) cudaFree(d_amax);
        (void) cudaFree(d_wr);
        (void) cudaFree(d_wp);
        (void) cudaFree(d_r);
        (void) cudaFree(d_dst);
        (void) cudaFree(d_y);
    }
    std::printf("  PASS\n");
}

// ------------------------------------------------------------------ Test 4: muse_qk_norm_rope_v_extract_bf16_strided

void test_qk_norm_rope_v_extract() {
    std::printf("[Test 4] muse_qk_norm_rope_v_extract_bf16_strided (SWA rot=-128 +/- freq, Global rot=0, pos=4096)...\n");
    Rng rng(404);
    const int n_head = 32;
    const int n_kv = 2;
    const int head_dim = 128;
    const int q_dim = n_head * head_dim;
    const int kv_dim = n_kv * head_dim;
    const int stride = 2 * q_dim + 2 * kv_dim;
    const int rows = 300;
    const long long pos = 4096;
    const float eps = 1e-6f;
    const float theta_scale = static_cast<float>(std::pow(500000.0, -2.0 / 128.0));

    std::vector<__nv_bfloat16> h_qkvg_bf16(static_cast<size_t>(rows) * stride);
    std::vector<float> h_qkvg_f32(static_cast<size_t>(rows) * stride);
    for (size_t i = 0; i < h_qkvg_bf16.size(); ++i) {
        h_qkvg_bf16[i] = f32_to_bf16_host(rng.uniform(-3.0f, 3.0f));
        h_qkvg_f32[i] = bf16_to_f32_host(h_qkvg_bf16[i]);
    }
    std::vector<float> h_qw(head_dim), h_kw(head_dim), h_freq(64);
    for (int i = 0; i < head_dim; ++i) {
        h_qw[i] = rng.uniform(0.5f, 1.5f);
        h_kw[i] = rng.uniform(0.5f, 1.5f);
    }
    for (int i = 0; i < 64; ++i) h_freq[i] = rng.uniform(0.8f, 1.25f);

    __nv_bfloat16* d_qkvg_bf16 = nullptr;
    float *d_qkvg_f32 = nullptr, *d_qw = nullptr, *d_kw = nullptr, *d_freq = nullptr;
    float *d_qraw = nullptr, *d_kraw = nullptr, *d_v_ref = nullptr, *d_gate = nullptr;
    float *d_q_ref = nullptr, *d_k_ref = nullptr;
    float *d_q_got = nullptr, *d_k_got = nullptr, *d_v_got = nullptr;
    ck_cuda(cudaMalloc(&d_qkvg_bf16, h_qkvg_bf16.size() * sizeof(__nv_bfloat16)), "t4 qkvg_bf16");
    ck_cuda(cudaMalloc(&d_qkvg_f32, h_qkvg_f32.size() * sizeof(float)), "t4 qkvg_f32");
    ck_cuda(cudaMalloc(&d_qw, head_dim * sizeof(float)), "t4 qw");
    ck_cuda(cudaMalloc(&d_kw, head_dim * sizeof(float)), "t4 kw");
    ck_cuda(cudaMalloc(&d_freq, 64 * sizeof(float)), "t4 freq");
    ck_cuda(cudaMalloc(&d_qraw, static_cast<size_t>(rows) * q_dim * sizeof(float)), "t4 qraw");
    ck_cuda(cudaMalloc(&d_kraw, static_cast<size_t>(rows) * kv_dim * sizeof(float)), "t4 kraw");
    ck_cuda(cudaMalloc(&d_v_ref, static_cast<size_t>(rows) * kv_dim * sizeof(float)), "t4 vref");
    ck_cuda(cudaMalloc(&d_gate, static_cast<size_t>(rows) * q_dim * sizeof(float)), "t4 gate");
    ck_cuda(cudaMalloc(&d_q_ref, static_cast<size_t>(rows) * q_dim * sizeof(float)), "t4 qref");
    ck_cuda(cudaMalloc(&d_k_ref, static_cast<size_t>(rows) * kv_dim * sizeof(float)), "t4 kref");
    ck_cuda(cudaMalloc(&d_q_got, static_cast<size_t>(rows) * q_dim * sizeof(float)), "t4 qgot");
    ck_cuda(cudaMalloc(&d_k_got, static_cast<size_t>(rows) * kv_dim * sizeof(float)), "t4 kgot");
    ck_cuda(cudaMalloc(&d_v_got, static_cast<size_t>(rows) * kv_dim * sizeof(float)), "t4 vgot");

    ck_cuda(cudaMemcpy(d_qkvg_bf16, h_qkvg_bf16.data(), h_qkvg_bf16.size() * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice), "t4 h2d qb");
    ck_cuda(cudaMemcpy(d_qkvg_f32, h_qkvg_f32.data(), h_qkvg_f32.size() * sizeof(float), cudaMemcpyHostToDevice),
            "t4 h2d qf");
    ck_cuda(cudaMemcpy(d_qw, h_qw.data(), head_dim * sizeof(float), cudaMemcpyHostToDevice), "t4 h2d qw");
    ck_cuda(cudaMemcpy(d_kw, h_kw.data(), head_dim * sizeof(float), cudaMemcpyHostToDevice), "t4 h2d kw");
    ck_cuda(cudaMemcpy(d_freq, h_freq.data(), 64 * sizeof(float), cudaMemcpyHostToDevice), "t4 h2d freq");

    muse_nvfp4_dense::split_qkv_gate(d_qkvg_f32, d_qraw, d_kraw, d_v_ref, d_gate, rows, q_dim, kv_dim, nullptr);

    const struct {
        int rot;
        bool use_freq;
    } cases[3] = {
        {-128, false},
        {-128, true},
        {0, false},
    };
    for (const auto& tc : cases) {
        const float* fp = tc.use_freq ? d_freq : nullptr;
        launch_head_norm_rope_fast(d_qraw, head_dim, d_qw, d_q_ref, head_dim, n_head, tc.rot, theta_scale, fp, pos,
                                   rows, eps, nullptr, 0, nullptr, 0, nullptr);
        launch_head_norm_rope_fast(d_kraw, head_dim, d_kw, d_k_ref, head_dim, n_kv, tc.rot, theta_scale, fp, pos,
                                   rows, eps, nullptr, 0, nullptr, 0, nullptr);
        muse_prefill_fuse::muse_qk_norm_rope_v_extract_bf16_strided(
            d_qkvg_bf16, stride, d_qw, d_kw, d_q_got, d_k_got, d_v_got,
            n_head, n_kv, head_dim, tc.rot, theta_scale, fp, pos, rows, eps, nullptr);
        ck_cuda(cudaDeviceSynchronize(), "t4 sync");

        std::vector<float> q_ref(static_cast<size_t>(rows) * q_dim), q_got(static_cast<size_t>(rows) * q_dim);
        std::vector<float> k_ref(static_cast<size_t>(rows) * kv_dim), k_got(static_cast<size_t>(rows) * kv_dim);
        std::vector<float> v_ref(static_cast<size_t>(rows) * kv_dim), v_got(static_cast<size_t>(rows) * kv_dim);
        ck_cuda(cudaMemcpy(q_ref.data(), d_q_ref, q_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "t4 qref");
        ck_cuda(cudaMemcpy(q_got.data(), d_q_got, q_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "t4 qgot");
        ck_cuda(cudaMemcpy(k_ref.data(), d_k_ref, k_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "t4 kref");
        ck_cuda(cudaMemcpy(k_got.data(), d_k_got, k_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "t4 kgot");
        ck_cuda(cudaMemcpy(v_ref.data(), d_v_ref, v_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "t4 vref");
        ck_cuda(cudaMemcpy(v_got.data(), d_v_got, v_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "t4 vgot");

        float qe = 0.0f, ke = 0.0f, ve = 0.0f;
        const double qc = cosine_and_max_err(q_got, q_ref, qe);
        const double kc = cosine_and_max_err(k_got, k_ref, ke);
        const double vc = cosine_and_max_err(v_got, v_ref, ve);
        CHECK(qc >= 0.9999 && qe < 1e-2f, "t4 Q mismatch");
        CHECK(kc >= 0.9999 && ke < 1e-2f, "t4 K mismatch");
        CHECK(vc >= 0.999999 && ve == 0.0f, "t4 V mismatch");
    }

    (void) cudaFree(d_v_got);
    (void) cudaFree(d_k_got);
    (void) cudaFree(d_q_got);
    (void) cudaFree(d_k_ref);
    (void) cudaFree(d_q_ref);
    (void) cudaFree(d_gate);
    (void) cudaFree(d_v_ref);
    (void) cudaFree(d_kraw);
    (void) cudaFree(d_qraw);
    (void) cudaFree(d_freq);
    (void) cudaFree(d_kw);
    (void) cudaFree(d_qw);
    (void) cudaFree(d_qkvg_f32);
    (void) cudaFree(d_qkvg_bf16);
    std::printf("  PASS\n");
}

// ------------------------------------------------------------------ Test 5: muse_mul_sigmoid_bf16_gate_to_bf16_amax

void test_mul_sigmoid_bf16_gate_amax() {
    std::printf("[Test 5] muse_mul_sigmoid_bf16_gate_to_bf16_amax...\n");
    Rng rng(505);
    const int q_dim = 4096;
    const int kv_dim = 256;
    const int stride = 2 * q_dim + 2 * kv_dim;
    const int gate_off = q_dim + 2 * kv_dim;
    const int rows = 300;

    std::vector<float> h_att(static_cast<size_t>(rows) * q_dim);
    std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(rows) * stride);
    std::vector<float> h_ref(static_cast<size_t>(rows) * q_dim);
    for (size_t i = 0; i < h_att.size(); ++i) h_att[i] = rng.uniform(-3.0f, 3.0f);
    for (size_t i = 0; i < h_qkvg.size(); ++i) h_qkvg[i] = f32_to_bf16_host(rng.uniform(-4.0f, 4.0f));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < q_dim; ++c) {
            const float g = bf16_to_f32_host(h_qkvg[static_cast<size_t>(r) * stride + gate_off + c]);
            h_ref[static_cast<size_t>(r) * q_dim + c] =
                h_att[static_cast<size_t>(r) * q_dim + c] / (1.0f + std::exp(-g));
        }
    }

    float* d_att = nullptr;
    __nv_bfloat16 *d_qkvg = nullptr, *d_dst = nullptr;
    uint32_t* d_amax = nullptr;
    ck_cuda(cudaMalloc(&d_att, h_att.size() * sizeof(float)), "t5 att");
    ck_cuda(cudaMalloc(&d_qkvg, h_qkvg.size() * sizeof(__nv_bfloat16)), "t5 qkvg");
    ck_cuda(cudaMalloc(&d_dst, h_att.size() * sizeof(__nv_bfloat16)), "t5 dst");
    ck_cuda(cudaMalloc(&d_amax, sizeof(uint32_t)), "t5 amax");
    ck_cuda(cudaMemcpy(d_att, h_att.data(), h_att.size() * sizeof(float), cudaMemcpyHostToDevice), "t5 h2d att");
    ck_cuda(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
            "t5 h2d qkvg");
    ck_cuda(cudaMemset(d_amax, 0, sizeof(uint32_t)), "t5 zero amax");

    muse_prefill_fuse::muse_mul_sigmoid_bf16_gate_to_bf16_amax(
        d_att, d_qkvg, stride, gate_off, d_dst, d_amax, q_dim, rows, nullptr);
    ck_cuda(cudaDeviceSynchronize(), "t5 sync");

    std::vector<__nv_bfloat16> h_dst(h_att.size());
    uint32_t amax_bits = 0;
    ck_cuda(cudaMemcpy(h_dst.data(), d_dst, h_dst.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "t5 d2h dst");
    ck_cuda(cudaMemcpy(&amax_bits, d_amax, sizeof(uint32_t), cudaMemcpyDeviceToHost), "t5 d2h amax");
    float amax_got = 0.0f;
    std::memcpy(&amax_got, &amax_bits, 4);

    std::vector<float> h_got(h_att.size());
    float true_amax = 0.0f;
    for (size_t i = 0; i < h_got.size(); ++i) {
        h_got[i] = bf16_to_f32_host(h_dst[i]);
        true_amax = std::max(true_amax, std::fabs(h_got[i]));
    }
    float max_err = 0.0f;
    const double cos = cosine_and_max_err(h_got, h_ref, max_err);
    CHECK(cos >= 0.9999 && max_err < 2e-2f, "t5 mul_sigmoid output mismatch");
    CHECK(std::fabs(amax_got - true_amax) < 1e-5f, "t5 amax mismatch");

    (void) cudaFree(d_amax);
    (void) cudaFree(d_dst);
    (void) cudaFree(d_qkvg);
    (void) cudaFree(d_att);
    std::printf("  PASS\n");
}

// ------------------------------------------------------------------ Test 6: End-to-End Nvfp4LinearCtx Paired FFN

void test_e2e_paired_ffn_and_graph() {
    std::printf("[Test 6] End-to-end Nvfp4LinearCtx paired FFN (decode + Graph + L2 prefill + matmul_from_bf16)...\n");
    PolicyGuard guard;
    muse_nvfp4_dense::set_sm121_l2_prefill_for_test(1);

    Rng rng(606);
    const int n_embd = 256;
    const int Nffs[] = {896, 1536};
    const float w_scale_gu = 0.0015f;
    const float w_scale_dn = 0.0014f;
    const float in_scale_gu = 0.0022f;
    const float in_scale_dn = 0.0025f;
    const float post_eps = 1e-8f;
    const float pre_eps = 1e-6f;

    cudaStream_t st = nullptr;
    ck_cuda(cudaStreamCreate(&st), "t6 stream");

    for (int n_ff : Nffs) {
        const int pair_n = 768;
        std::vector<float> h_wg(static_cast<size_t>(n_ff) * n_embd);
        std::vector<float> h_wu(static_cast<size_t>(n_ff) * n_embd);
        std::vector<float> h_wd(static_cast<size_t>(n_embd) * n_ff);
        for (float& v : h_wg) v = rng.uniform(-0.4f, 0.4f);
        for (float& v : h_wu) v = rng.uniform(-0.4f, 0.4f);
        for (float& v : h_wd) v = rng.uniform(-0.4f, 0.4f);

        std::vector<uint8_t> raw_g, raw_u, raw_d;
        pack_ggml_nvfp4(h_wg, n_ff, n_embd, w_scale_gu, raw_g);
        pack_ggml_nvfp4(h_wu, n_ff, n_embd, w_scale_gu, raw_u);
        pack_ggml_nvfp4(h_wd, n_embd, n_ff, w_scale_dn, raw_d);

        // Reference context (standard fused gate_up + swiglu_down)
        muse_nvfp4_dense::Nvfp4LinearCtx ref_ctx;
        muse_nvfp4_dense::Nvfp4Matrix ref_gu{}, ref_dn{}, ref_dn_dyn{};
        const void* parts[2] = {raw_g.data(), raw_u.data()};
        const int prows[2] = {n_ff, n_ff};
        for (int pass = 0; pass < 2; ++pass) {
            ref_ctx.begin_pass(pass, 0);
            ref_gu = ref_ctx.reserve_or_upload_ggml_fused(pass, parts, prows, 2, n_embd, w_scale_gu, in_scale_gu, true,
                                                          st);
            ref_dn = ref_ctx.reserve_or_upload_ggml(pass, raw_d.data(), n_embd, n_ff, w_scale_dn, in_scale_dn, true,
                                                    st);
            ref_dn_dyn =
                ref_ctx.reserve_or_upload_ggml(pass, raw_d.data(), n_embd, n_ff, w_scale_dn, 0.0f, false, st);
        }
        ref_ctx.end_upload(st);

        // Paired context (interleaved pair_n = 768)
        muse_nvfp4_dense::Nvfp4LinearCtx pair_ctx;
        muse_nvfp4_dense::Nvfp4Matrix pair_gu{}, pair_dn{}, pair_dn_dyn{};
        for (int pass = 0; pass < 2; ++pass) {
            pair_ctx.begin_pass(pass, 0);
            pair_gu = pair_ctx.reserve_or_upload_ggml_paired(pass, raw_g.data(), raw_u.data(), n_ff, pair_n, n_embd,
                                                             w_scale_gu, in_scale_gu, true, st);
            pair_dn = pair_ctx.reserve_or_upload_ggml(pass, raw_d.data(), n_embd, n_ff, w_scale_dn, in_scale_dn, true,
                                                      st);
            pair_dn_dyn =
                pair_ctx.reserve_or_upload_ggml(pass, raw_d.data(), n_embd, n_ff, w_scale_dn, 0.0f, false, st);
        }
        pair_ctx.end_upload(st);
        CHECK(pair_ctx.arena_bytes() == ref_ctx.arena_bytes(), "t6 paired upload must use 0 extra weight VRAM");
        CHECK(pair_gu.pair_n == pair_n, "t6 pair_n metadata mismatch");

        const int nk[4] = {2 * n_ff, n_embd, n_embd, n_ff};
        const int mb[] = {15, 16, 32, 64, 128, 256, 384, 512, 1024, 2048, 4096};
        const int dec_mb[] = {15, 16, 32, 64, 128, 256, 384, 512};
        ref_ctx.prewarm(4096, n_ff, pad128(2 * n_ff), nk, 2, mb, 11, st);
        pair_ctx.prewarm(4096, n_ff, pad128(2 * n_ff), nk, 2, mb, 11, st);
        pair_ctx.prewarm_sm121_prefill(4096, n_embd, n_embd, 2 * n_ff, n_ff, pair_n, dec_mb, 8, st);

        const int max_m = 4112;
        float *d_xn = nullptr, *d_gu = nullptr, *d_h = nullptr;
        float *d_fo_ref = nullptr, *d_fo_got = nullptr;
        float *d_ao_f32 = nullptr, *d_r_ref = nullptr, *d_r_got = nullptr;
        float *d_wp = nullptr, *d_wr = nullptr;
        __nv_bfloat16 *d_ao_bf16 = nullptr, *d_fo_bf16 = nullptr;
        ck_cuda(cudaMalloc(&d_xn, static_cast<size_t>(max_m) * n_embd * sizeof(float)), "t6 xn");
        ck_cuda(cudaMalloc(&d_gu, static_cast<size_t>(max_m) * (2 * n_ff) * sizeof(float)), "t6 gu");
        ck_cuda(cudaMalloc(&d_h, static_cast<size_t>(max_m) * n_ff * sizeof(float)), "t6 h");
        ck_cuda(cudaMalloc(&d_fo_ref, static_cast<size_t>(max_m) * n_embd * sizeof(float)), "t6 fo_ref");
        ck_cuda(cudaMalloc(&d_fo_got, static_cast<size_t>(max_m) * n_embd * sizeof(float)), "t6 fo_got");
        ck_cuda(cudaMalloc(&d_ao_f32, static_cast<size_t>(max_m) * n_embd * sizeof(float)), "t6 ao_f32");
        ck_cuda(cudaMalloc(&d_ao_bf16, static_cast<size_t>(max_m) * n_embd * sizeof(__nv_bfloat16)), "t6 ao_bf16");
        ck_cuda(cudaMalloc(&d_fo_bf16, static_cast<size_t>(max_m) * n_embd * sizeof(__nv_bfloat16)), "t6 fo_bf16");
        ck_cuda(cudaMalloc(&d_r_ref, static_cast<size_t>(max_m) * n_embd * sizeof(float)), "t6 r_ref");
        ck_cuda(cudaMalloc(&d_r_got, static_cast<size_t>(max_m) * n_embd * sizeof(float)), "t6 r_got");
        ck_cuda(cudaMalloc(&d_wp, n_embd * sizeof(float)), "t6 wp");
        ck_cuda(cudaMalloc(&d_wr, n_embd * sizeof(float)), "t6 wr");

        std::vector<float> h_xn(static_cast<size_t>(max_m) * n_embd);
        std::vector<float> h_ao_f32(static_cast<size_t>(max_m) * n_embd);
        std::vector<__nv_bfloat16> h_ao_bf16(static_cast<size_t>(max_m) * n_embd);
        std::vector<float> h_r0(static_cast<size_t>(max_m) * n_embd);
        std::vector<float> h_wp(n_embd), h_wr(n_embd);
        for (size_t i = 0; i < h_xn.size(); ++i) {
            h_xn[i] = rng.uniform(-1.5f, 1.5f);
            h_ao_bf16[i] = f32_to_bf16_host(rng.uniform(-1.5f, 1.5f));
            h_ao_f32[i] = bf16_to_f32_host(h_ao_bf16[i]);
            h_r0[i] = rng.uniform(-1.5f, 1.5f);
        }
        for (int i = 0; i < n_embd; ++i) {
            h_wp[i] = rng.uniform(0.6f, 1.4f);
            h_wr[i] = rng.uniform(0.6f, 1.4f);
        }
        ck_cuda(cudaMemcpy(d_xn, h_xn.data(), h_xn.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 h2d xn");
        ck_cuda(cudaMemcpy(d_ao_f32, h_ao_f32.data(), h_ao_f32.size() * sizeof(float), cudaMemcpyHostToDevice),
                "t6 h2d aof");
        ck_cuda(cudaMemcpy(d_ao_bf16, h_ao_bf16.data(), h_ao_bf16.size() * sizeof(__nv_bfloat16),
                           cudaMemcpyHostToDevice), "t6 h2d aob");
        ck_cuda(cudaMemcpy(d_wp, h_wp.data(), n_embd * sizeof(float), cudaMemcpyHostToDevice), "t6 h2d wp");
        ck_cuda(cudaMemcpy(d_wr, h_wr.data(), n_embd * sizeof(float), cudaMemcpyHostToDevice), "t6 h2d wr");

        // 6a. ffn_paired_decode at M = {1, 2, 16, 64, 256, 384, 512}
        const int dec_ms[] = {1, 2, 16, 64, 256, 384, 512};
        for (int M : dec_ms) {
            ref_ctx.matmul(ref_gu, d_xn, d_gu, M, st);
            ref_ctx.swiglu_down(ref_dn, d_gu, d_fo_ref, d_h, M, n_ff, st);
            pair_ctx.ffn_paired_decode(pair_gu, pair_dn, d_xn, d_gu, d_fo_got, d_h, M, n_ff, st);
            ck_cuda(cudaStreamSynchronize(st), "t6a sync");

            std::vector<float> y_ref(static_cast<size_t>(M) * n_embd), y_got(static_cast<size_t>(M) * n_embd);
            ck_cuda(cudaMemcpy(y_ref.data(), d_fo_ref, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "t6a ref");
            ck_cuda(cudaMemcpy(y_got.data(), d_fo_got, y_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "t6a got");
            float err = 0.0f;
            const double cos = cosine_and_max_err(y_got, y_ref, err);
            CHECK(cos >= 0.999, "t6a ffn_paired_decode cosine < 0.999");
        }

        // 6b. CUDA Graph capture + 3x replay for ffn_paired_decode (M=16 & M=384, static & dynamic down scale)
        for (int M : {16, 384}) {
            for (bool dyn_down : {false, true}) {
                const auto& dn_ref = dyn_down ? ref_dn_dyn : ref_dn;
                const auto& dn_pair = dyn_down ? pair_dn_dyn : pair_dn;

                ref_ctx.matmul(ref_gu, d_xn, d_gu, M, st);
                ref_ctx.swiglu_down(dn_ref, d_gu, d_fo_ref, d_h, M, n_ff, st);
                ck_cuda(cudaStreamSynchronize(st), "t6b ref sync");
                std::vector<float> y_ref(static_cast<size_t>(M) * n_embd);
                ck_cuda(cudaMemcpy(y_ref.data(), d_fo_ref, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost),
                        "t6b ref");

                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                ck_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "t6b begin cap");
                pair_ctx.ffn_paired_decode(pair_gu, dn_pair, d_xn, d_gu, d_fo_got, d_h, M, n_ff, st);
                ck_cuda(cudaStreamEndCapture(st, &graph), "t6b end cap");
                ck_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "t6b inst");

                std::vector<float> y_first(static_cast<size_t>(M) * n_embd);
                for (int rep = 0; rep < 3; ++rep) {
                    ck_cuda(cudaMemsetAsync(d_fo_got, 0, y_first.size() * sizeof(float), st), "t6b zero");
                    ck_cuda(cudaGraphLaunch(exec, st), "t6b launch");
                    ck_cuda(cudaStreamSynchronize(st), "t6b rep sync");
                    std::vector<float> y_rep(static_cast<size_t>(M) * n_embd);
                    ck_cuda(cudaMemcpy(y_rep.data(), d_fo_got, y_rep.size() * sizeof(float), cudaMemcpyDeviceToHost),
                            "t6b d2h");
                    float err = 0.0f;
                    const double cos = cosine_and_max_err(y_rep, y_ref, err);
                    CHECK(cos >= 0.999, "t6b CUDA Graph replay cosine < 0.999");
                    if (rep == 0) {
                        y_first = y_rep;
                    } else {
                        CHECK(std::memcmp(y_first.data(), y_rep.data(), y_first.size() * sizeof(float)) == 0,
                              "t6b CUDA Graph replay not bit-identical");
                    }
                }
                ck_cuda(cudaGraphExecDestroy(exec), "t6b destroy exec");
                ck_cuda(cudaGraphDestroy(graph), "t6b destroy graph");
            }
        }

        // 6c. ffn_paired_l2_prefill at M = {300, 2048, 4096}
        const int pf_ms[] = {300, 2048, 4096};
        for (int M : pf_ms) {
            const size_t n_el = static_cast<size_t>(M) * n_embd;
            ck_cuda(cudaMemcpy(d_r_ref, h_r0.data(), n_el * sizeof(float), cudaMemcpyHostToDevice), "t6c r_ref");
            ck_cuda(cudaMemcpy(d_r_got, h_r0.data(), n_el * sizeof(float), cudaMemcpyHostToDevice), "t6c r_got");

            muse_post_add_pre_rms_norm_f32(d_ao_f32, d_wp, post_eps, d_r_ref, d_wr, pre_eps, d_xn, n_embd, M, st);
            ref_ctx.matmul(ref_gu, d_xn, d_gu, M, st);
            ref_ctx.swiglu_down(ref_dn, d_gu, d_fo_ref, d_h, M, n_ff, st);

            pair_ctx.ffn_paired_l2_prefill(pair_gu, pair_dn, d_ao_bf16, /*ao_is_bf16=*/true,
                                           d_wp, post_eps, d_r_got, d_wr, pre_eps,
                                           d_fo_bf16, /*fo_is_bf16=*/true, M, n_ff, st);
            ck_cuda(cudaStreamSynchronize(st), "t6c sync");

            std::vector<float> r_ref(n_el), r_got(n_el), fo_ref(n_el);
            std::vector<__nv_bfloat16> fo_got_bf16(n_el);
            ck_cuda(cudaMemcpy(r_ref.data(), d_r_ref, n_el * sizeof(float), cudaMemcpyDeviceToHost), "t6c d2h rr");
            ck_cuda(cudaMemcpy(r_got.data(), d_r_got, n_el * sizeof(float), cudaMemcpyDeviceToHost), "t6c d2h rg");
            ck_cuda(cudaMemcpy(fo_ref.data(), d_fo_ref, n_el * sizeof(float), cudaMemcpyDeviceToHost), "t6c d2h fr");
            ck_cuda(cudaMemcpy(fo_got_bf16.data(), d_fo_bf16, n_el * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
                    "t6c d2h fg");

            float r_err = 0.0f;
            (void) cosine_and_max_err(r_got, r_ref, r_err);
            CHECK(r_err < 1e-4f, "t6c FP32 residual r_ mismatch");

            std::vector<float> fo_got(n_el);
            for (size_t i = 0; i < n_el; ++i) fo_got[i] = bf16_to_f32_host(fo_got_bf16[i]);
            float fo_err = 0.0f;
            const double fo_cos = cosine_and_max_err(fo_got, fo_ref, fo_err);
            CHECK(fo_cos >= 0.999, "t6c ffn_paired_l2_prefill cosine < 0.999");
        }

        // 6d. matmul_from_bf16 with multi-chunk M > 4096 (M=4112) + pre-computed slot amax (dynamic matrix!)
        if (n_ff == 896) {
            std::vector<float> h_wo(static_cast<size_t>(n_embd) * n_embd);
            for (float& v : h_wo) v = rng.uniform(-0.4f, 0.4f);
            std::vector<uint8_t> raw_wo;
            pack_ggml_nvfp4(h_wo, n_embd, n_embd, w_scale_dn, raw_wo);
            muse_nvfp4_dense::Nvfp4LinearCtx wo_ctx;
            muse_nvfp4_dense::Nvfp4Matrix wo_dyn{};
            for (int pass = 0; pass < 2; ++pass) {
                wo_ctx.begin_pass(pass, 0);
                wo_dyn = wo_ctx.reserve_or_upload_ggml(pass, raw_wo.data(), n_embd, n_embd, w_scale_dn, 0.0f, false, st);
            }
            wo_ctx.end_upload(st);
            const int wo_nk[2] = {n_embd, n_embd};
            wo_ctx.prewarm(4096, n_embd, pad128(n_embd), wo_nk, 1, mb, 11, st);
            wo_ctx.prewarm_sm121_prefill(4096, n_embd, n_embd, n_embd, n_embd, n_embd, dec_mb, 8, st);

            for (int M : {300, 4112}) {
                const size_t n_el = static_cast<size_t>(M) * n_embd;
                ck_cuda(cudaMemcpy(d_r_ref, h_r0.data(), n_el * sizeof(float), cudaMemcpyHostToDevice), "t6d r");
                muse_prefill_fuse::muse_pre_norm_amax_bf16(
                    d_r_ref, d_wr, pre_eps, d_ao_bf16, wo_ctx.slot_amax_u32(0), n_embd, M, st);
                wo_ctx.matmul_from_bf16(wo_dyn, d_ao_bf16, /*amax_already_in_slot=*/true,
                                        d_fo_bf16, /*y_is_bf16=*/true, M, st);
                ck_cuda(cudaStreamSynchronize(st), "t6d sync");

                uint32_t amax_after = 123u;
                ck_cuda(cudaMemcpy(&amax_after, wo_ctx.slot_amax_u32(0), sizeof(uint32_t), cudaMemcpyDeviceToHost),
                        "t6d amax reset");
                CHECK(amax_after == 0u, "t6d slot_amax_u32 must auto-reset to 0");

                // Compare against reference matmul on f32(d_ao_bf16)
                std::vector<__nv_bfloat16> h_x_bf16(n_el), h_y_bf16(n_el);
                ck_cuda(cudaMemcpy(h_x_bf16.data(), d_ao_bf16, n_el * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
                        "t6d x");
                ck_cuda(cudaMemcpy(h_y_bf16.data(), d_fo_bf16, n_el * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
                        "t6d y");
                std::vector<float> h_x_f32(n_el), y_got(n_el), y_ref(n_el);
                for (size_t i = 0; i < n_el; ++i) {
                    h_x_f32[i] = bf16_to_f32_host(h_x_bf16[i]);
                    y_got[i] = bf16_to_f32_host(h_y_bf16[i]);
                }
                ck_cuda(cudaMemcpy(d_xn, h_x_f32.data(), n_el * sizeof(float), cudaMemcpyHostToDevice), "t6d xf");
                wo_ctx.matmul(wo_dyn, d_xn, d_fo_ref, M, st);
                ck_cuda(cudaStreamSynchronize(st), "t6d ref sync");
                ck_cuda(cudaMemcpy(y_ref.data(), d_fo_ref, n_el * sizeof(float), cudaMemcpyDeviceToHost), "t6d yref");
                float err = 0.0f;
                const double cos = cosine_and_max_err(y_got, y_ref, err);
                CHECK(cos >= 0.999, "t6d matmul_from_bf16 cosine < 0.999");
            }
        }

        (void) cudaFree(d_wr);
        (void) cudaFree(d_wp);
        (void) cudaFree(d_r_got);
        (void) cudaFree(d_r_ref);
        (void) cudaFree(d_fo_bf16);
        (void) cudaFree(d_ao_bf16);
        (void) cudaFree(d_ao_f32);
        (void) cudaFree(d_fo_got);
        (void) cudaFree(d_fo_ref);
        (void) cudaFree(d_h);
        (void) cudaFree(d_gu);
        (void) cudaFree(d_xn);
    }

    // 6e. Dynamic-scale w_gate_up with small FFN (n_embd=512, n_ff=512, pair_n=128 -> 2*pair_n < n_embd)
    //     + decode-only prewarm_sm121_prefill (q_dim=0, qkvg_n=0) skipping prefill-only scratch.
    {
        const int s_embd = 512;
        const int s_ff = 512;
        const int s_pair_n = 128;
        const int s_M = 300;
        const size_t s_el = static_cast<size_t>(s_M) * s_embd;

        std::vector<float> h_wg(static_cast<size_t>(s_ff) * s_embd);
        std::vector<float> h_wu(static_cast<size_t>(s_ff) * s_embd);
        std::vector<float> h_wd(static_cast<size_t>(s_embd) * s_ff);
        for (float& v : h_wg) v = rng.uniform(-0.4f, 0.4f);
        for (float& v : h_wu) v = rng.uniform(-0.4f, 0.4f);
        for (float& v : h_wd) v = rng.uniform(-0.4f, 0.4f);

        std::vector<uint8_t> raw_g, raw_u, raw_d;
        pack_ggml_nvfp4(h_wg, s_ff, s_embd, w_scale_gu, raw_g);
        pack_ggml_nvfp4(h_wu, s_ff, s_embd, w_scale_gu, raw_u);
        pack_ggml_nvfp4(h_wd, s_embd, s_ff, w_scale_dn, raw_d);

        muse_nvfp4_dense::Nvfp4LinearCtx ref_s, dyn_s, dec_only_s;
        muse_nvfp4_dense::Nvfp4Matrix ref_gu{}, ref_dn{}, dyn_gu{}, dyn_dn{}, dec_gu{}, dec_dn{};
        const void* parts[2] = {raw_g.data(), raw_u.data()};
        const int prows[2] = {s_ff, s_ff};
        for (int pass = 0; pass < 2; ++pass) {
            ref_s.begin_pass(pass, 0);
            ref_gu = ref_s.reserve_or_upload_ggml_fused(pass, parts, prows, 2, s_embd, w_scale_gu, 0.0f, false, st);
            ref_dn = ref_s.reserve_or_upload_ggml(pass, raw_d.data(), s_embd, s_ff, w_scale_dn, in_scale_dn, true, st);

            dyn_s.begin_pass(pass, 0);
            dyn_gu = dyn_s.reserve_or_upload_ggml_paired(pass, raw_g.data(), raw_u.data(), s_ff, s_pair_n, s_embd,
                                                         w_scale_gu, 0.0f, false, st);
            dyn_dn = dyn_s.reserve_or_upload_ggml(pass, raw_d.data(), s_embd, s_ff, w_scale_dn, in_scale_dn, true, st);

            dec_only_s.begin_pass(pass, 0);
            dec_gu = dec_only_s.reserve_or_upload_ggml_paired(pass, raw_g.data(), raw_u.data(), s_ff, s_pair_n, s_embd,
                                                              w_scale_gu, 0.0f, false, st);
            dec_dn = dec_only_s.reserve_or_upload_ggml(pass, raw_d.data(), s_embd, s_ff, w_scale_dn, in_scale_dn, true,
                                                       st);
        }
        ref_s.end_upload(st);
        dyn_s.end_upload(st);
        dec_only_s.end_upload(st);

        const int s_nk[4] = {2 * s_ff, s_embd, s_embd, s_ff};
        const int s_mb[] = {15, 16, 64, 256, 384, 512};
        ref_s.prewarm(512, s_ff, pad128(2 * s_ff), s_nk, 2, s_mb, 6, st);
        dyn_s.prewarm(512, s_ff, pad128(2 * s_ff), s_nk, 2, s_mb, 6, st);
        dyn_s.prewarm_sm121_prefill(512, s_embd, s_embd, 2 * s_ff, s_ff, s_pair_n, s_mb, 6, st,
                                    /*need_dyn_gu_bf16=*/true);
        dec_only_s.prewarm(512, s_ff, pad128(2 * s_ff), s_nk, 2, s_mb, 6, st);
        dec_only_s.prewarm_sm121_prefill(512, s_embd, /*q_dim=*/0, /*qkvg_n=*/0, s_ff, s_pair_n, s_mb, 6, st,
                                         /*need_dyn_gu_bf16=*/false);
        CHECK(dec_only_s.scratch_bytes() < dyn_s.scratch_bytes(),
              "t6e decode-only prewarm_sm121_prefill must skip prefill-only scratch");

        float *d_xn = nullptr, *d_gu = nullptr, *d_h = nullptr, *d_ao_f32 = nullptr;
        float *d_r_ref = nullptr, *d_r_got = nullptr, *d_fo_ref = nullptr, *d_wp = nullptr, *d_wr = nullptr;
        __nv_bfloat16 *d_ao_bf16 = nullptr, *d_fo_bf16 = nullptr;
        ck_cuda(cudaMalloc(&d_xn, s_el * sizeof(float)), "t6e xn");
        ck_cuda(cudaMalloc(&d_gu, static_cast<size_t>(s_M) * (2 * s_ff) * sizeof(float)), "t6e gu");
        ck_cuda(cudaMalloc(&d_h, static_cast<size_t>(s_M) * s_ff * sizeof(float)), "t6e h");
        ck_cuda(cudaMalloc(&d_ao_f32, s_el * sizeof(float)), "t6e ao_f32");
        ck_cuda(cudaMalloc(&d_ao_bf16, s_el * sizeof(__nv_bfloat16)), "t6e ao_bf16");
        ck_cuda(cudaMalloc(&d_r_ref, s_el * sizeof(float)), "t6e r_ref");
        ck_cuda(cudaMalloc(&d_r_got, s_el * sizeof(float)), "t6e r_got");
        ck_cuda(cudaMalloc(&d_fo_ref, s_el * sizeof(float)), "t6e fo_ref");
        ck_cuda(cudaMalloc(&d_fo_bf16, s_el * sizeof(__nv_bfloat16)), "t6e fo_bf16");
        ck_cuda(cudaMalloc(&d_wp, s_embd * sizeof(float)), "t6e wp");
        ck_cuda(cudaMalloc(&d_wr, s_embd * sizeof(float)), "t6e wr");

        std::vector<float> h_ao_f32(s_el), h_r0(s_el), h_wp(s_embd), h_wr(s_embd);
        std::vector<__nv_bfloat16> h_ao_bf16(s_el);
        for (size_t i = 0; i < s_el; ++i) {
            h_ao_bf16[i] = f32_to_bf16_host(rng.uniform(-1.5f, 1.5f));
            h_ao_f32[i] = bf16_to_f32_host(h_ao_bf16[i]);
            h_r0[i] = rng.uniform(-1.5f, 1.5f);
        }
        for (int i = 0; i < s_embd; ++i) {
            h_wp[i] = rng.uniform(0.6f, 1.4f);
            h_wr[i] = rng.uniform(0.6f, 1.4f);
        }
        ck_cuda(cudaMemcpy(d_ao_f32, h_ao_f32.data(), s_el * sizeof(float), cudaMemcpyHostToDevice), "t6e h2d aof");
        ck_cuda(cudaMemcpy(d_ao_bf16, h_ao_bf16.data(), s_el * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
                "t6e h2d aob");
        ck_cuda(cudaMemcpy(d_r_ref, h_r0.data(), s_el * sizeof(float), cudaMemcpyHostToDevice), "t6e h2d rr");
        ck_cuda(cudaMemcpy(d_r_got, h_r0.data(), s_el * sizeof(float), cudaMemcpyHostToDevice), "t6e h2d rg");
        ck_cuda(cudaMemcpy(d_wp, h_wp.data(), s_embd * sizeof(float), cudaMemcpyHostToDevice), "t6e h2d wp");
        ck_cuda(cudaMemcpy(d_wr, h_wr.data(), s_embd * sizeof(float), cudaMemcpyHostToDevice), "t6e h2d wr");

        muse_post_add_pre_rms_norm_f32(d_ao_f32, d_wp, post_eps, d_r_ref, d_wr, pre_eps, d_xn, s_embd, s_M, st);
        ck_cuda(cudaStreamSynchronize(st), "t6e norm sync");
        // Match the BF16 normalized activation produced by the dynamic-scale L2 prefill path (same as Test 6d)
        // so FP32-vs-BF16 E2M1 boundary flips do not mask real kernel parity.
        std::vector<float> h_xn_bf16r(s_el);
        ck_cuda(cudaMemcpy(h_xn_bf16r.data(), d_xn, s_el * sizeof(float), cudaMemcpyDeviceToHost), "t6e xn d2h");
        for (float& v : h_xn_bf16r) v = bf16_to_f32_host(f32_to_bf16_host(v));
        ck_cuda(cudaMemcpy(d_xn, h_xn_bf16r.data(), s_el * sizeof(float), cudaMemcpyHostToDevice), "t6e xn h2d");
        ref_s.matmul(ref_gu, d_xn, d_gu, s_M, st);
        ref_s.swiglu_down(ref_dn, d_gu, d_fo_ref, d_h, s_M, s_ff, st);

        // Must succeed without throwing even though 2*pair_n (256) < n_embd (512) and n_ff/2 (256) < 2*n_embd (1024).
        dyn_s.ffn_paired_l2_prefill(dyn_gu, dyn_dn, d_ao_bf16, /*ao_is_bf16=*/true,
                                    d_wp, post_eps, d_r_got, d_wr, pre_eps,
                                    d_fo_bf16, /*fo_is_bf16=*/true, s_M, s_ff, st);
        ck_cuda(cudaStreamSynchronize(st), "t6e sync");

        std::vector<float> r_ref(s_el), r_got(s_el), fo_ref(s_el), fo_got(s_el);
        std::vector<__nv_bfloat16> fo_got_bf16(s_el);
        ck_cuda(cudaMemcpy(r_ref.data(), d_r_ref, s_el * sizeof(float), cudaMemcpyDeviceToHost), "t6e d2h rr");
        ck_cuda(cudaMemcpy(r_got.data(), d_r_got, s_el * sizeof(float), cudaMemcpyDeviceToHost), "t6e d2h rg");
        ck_cuda(cudaMemcpy(fo_ref.data(), d_fo_ref, s_el * sizeof(float), cudaMemcpyDeviceToHost), "t6e d2h fr");
        ck_cuda(cudaMemcpy(fo_got_bf16.data(), d_fo_bf16, s_el * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
                "t6e d2h fg");
        float r_err = 0.0f;
        (void) cosine_and_max_err(r_got, r_ref, r_err);
        CHECK(r_err < 1e-4f, "t6e FP32 residual r_ mismatch");
        for (size_t i = 0; i < s_el; ++i) fo_got[i] = bf16_to_f32_host(fo_got_bf16[i]);
        float fo_err = 0.0f;
        const double fo_cos = cosine_and_max_err(fo_got, fo_ref, fo_err);
        CHECK(fo_cos >= 0.9995, "t6e dynamic w_gate_up small-FFN ffn_paired_l2_prefill cosine < 0.9995");

        // Also verify decode-only prewarmed context runs ffn_paired_decode cleanly at M=256.
        dec_only_s.ffn_paired_decode(dec_gu, dec_dn, d_xn, d_gu, d_r_got, d_h, 256, s_ff, st);
        ck_cuda(cudaStreamSynchronize(st), "t6e dec_only sync");

        (void) cudaFree(d_wr);
        (void) cudaFree(d_wp);
        (void) cudaFree(d_fo_bf16);
        (void) cudaFree(d_fo_ref);
        (void) cudaFree(d_r_got);
        (void) cudaFree(d_r_ref);
        (void) cudaFree(d_ao_bf16);
        (void) cudaFree(d_ao_f32);
        (void) cudaFree(d_h);
        (void) cudaFree(d_gu);
        (void) cudaFree(d_xn);
    }

    ck_cuda(cudaStreamDestroy(st), "t6 destroy stream");
    std::printf("  PASS\n");
}

}  // namespace

int main() {
    test_policy_and_rollback();

    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0 || !muse_nvfp4_dense::device_supported(0)) {
        std::printf("SKIP: SM120+ NVFP4 device required for GPU kernel parity tests (policy checks passed)\n");
        return 77;
    }
    ck_cuda(cudaSetDevice(0), "cudaSetDevice(0)");

    test_swiglu_pair_slice();
    test_post_add_pre_norm_to_nvfp4_static();
    test_bf16_norm_amax_kernels();
    test_qk_norm_rope_v_extract();
    test_mul_sigmoid_bf16_gate_amax();
    test_e2e_paired_ffn_and_graph();

    std::printf("ALL poly_muse_prefill_fuse_test CHECKS PASSED!\n");
    return 0;
}
