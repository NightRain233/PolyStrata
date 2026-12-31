// src/poly/mmq_nvfp4_ada_v2.hpp - Dedicated Ada Lovelace (sm_89) V4_128x64_16B_W1 (2-CTA/SM)
// native open-source block_nvfp4 (type 40) grouped & flattened-tile MoE prefill kernels.
//
// Architecture (tuned for Ada Lovelace sm_89):
//   - CTA_N = 128, CTA_M = 64, WARPS_N = 4, WARPS_M = 2 (256 threads, __launch_bounds__(256, 2)).
//   - W_STAGES = 1 (K=256 = 4 * 36B = 144B/row = 9 * 16B via cp.async.cg.shared.global -> 18,432 B)
//     + X_STAGES = 2 (K=64 = 144B padded stride -> 2 * 64 * 144 = 18,432 B) = 36,864 B static SMEM
//     (+ 256 B s_xr[64] = 37,120 B <= 48 KiB -> guaranteed 2 CTAs/SM without opt-in).
//   - K_flush = 256: flush FP16 mma accumulators to FP32 once per 4-block group:
//     worst-case 256 * (448 * 6 / 16) * 1.0 = 43,008 < 65,504 (FP16 max) -> mathematically zero overflow.
//   - Requires K >= 256, K % 256 == 0, 16-byte aligned w, xq, and stride/at[e] offsets (nvfp4_ada_v2_eligible()).
//   - Compiles to zero-overhead inline stubs on Metal, HIP, SYCL, and non-CUDA builds.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::nvfp4_ada_v2 {

#if !defined(STRATA_POLY_NVFP4_ADA) || defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || \
    defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

inline bool check_ptx80() noexcept { return false; }

inline bool mul_v2(const void*, int64_t, int64_t, size_t, int, const void*, const int32_t*, const int32_t*, int64_t,
                   int64_t, float*, int64_t, void*, const int32_t* = nullptr) {
    return false;
}

inline bool mul_at_v2(const void*, const int64_t*, int64_t, int64_t, int, const void*, const int32_t*, const int32_t*,
                      int64_t, int64_t, float*, int64_t, void*, const int32_t* = nullptr) {
    return false;
}

inline bool mul_scatter_v2(const void*, int64_t, int64_t, size_t, int, const void*, const int32_t*, const int32_t*,
                           const float*, int64_t, int64_t, float*, int64_t, void*, const int32_t* = nullptr) {
    return false;
}

inline bool mul_at_scatter_v2(const void*, const int64_t*, int64_t, int64_t, int, const void*, const int32_t*,
                              const int32_t*, const float*, int64_t, int64_t, float*, int64_t, void*,
                              const int32_t* = nullptr) {
    return false;
}

inline bool mul_at_flat_v2(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*, const uint32_t*,
                           const int32_t*, int, const int32_t*, int64_t, float*, int64_t, void*,
                           const int32_t* = nullptr) {
    return false;
}

inline bool mul_at_flat_swiglu_v2(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*,
                                  const uint32_t*, const int32_t*, int, int64_t, float*, int64_t, float, float, float,
                                  const float*, const float*, void*, const int32_t* = nullptr) {
    return false;
}

inline bool mul_at_scatter_flat_v2(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*,
                                   const uint32_t*, const int32_t*, int, const int32_t*, const float*, int64_t, float*,
                                   int64_t, void*, const int32_t* = nullptr) {
    return false;
}

inline bool mul_at_flat_swiglu_q64_v2(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*,
                                      const uint32_t*, const int32_t*, int, int64_t, int64_t, void*, float, float,
                                      float, const float*, const float*, void*, const int32_t* = nullptr) {
    return false;
}

inline bool mul_at_scatter_flat_q64_v2(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*,
                                       const uint32_t*, const int32_t*, int, const int32_t*, const float*, int64_t,
                                       float*, int64_t, void*, const int32_t* = nullptr) {
    return false;
}

#else

/// Verifies PTX >= 8.0 kernel images and warms CUDA_MODULE_LOADING=LAZY cubins for all ada_v2 kernels.
bool check_ptx80() noexcept;

/// Grouped strided NVFP4 GEMM (2-CTA/SM, 16B cp.async.cg, K_flush=256).
bool mul_v2(const void* w, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq, const int32_t* bounds,
            const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst, void* stream,
            const int32_t* from = nullptr);

/// Grouped offset-table NVFP4 GEMM (2-CTA/SM, 16B cp.async.cg, K_flush=256; requires 16B-aligned at[e]).
bool mul_at_v2(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, int n, const void* xq,
               const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
               int64_t ld_dst, void* stream, const int32_t* from = nullptr);

/// Grouped strided NVFP4 GEMM + fused weighted FP32 atomic scatter-add (2-CTA/SM, 16B cp.async.cg, K_flush=256).
bool mul_scatter_v2(const void* w, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                    const int32_t* bounds, const int32_t* row_tok, const float* row_w, int64_t total_rows,
                    int64_t max_rows, float* dst, int64_t ld_dst, void* stream, const int32_t* from = nullptr);

/// Grouped offset-table NVFP4 GEMM + fused weighted FP32 atomic scatter-add (2-CTA/SM, 16B cp.async.cg, K_flush=256).
bool mul_at_scatter_v2(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, int n, const void* xq,
                       const int32_t* bounds, const int32_t* row_tok, const float* row_w, int64_t total_rows,
                       int64_t max_rows, float* dst, int64_t ld_dst, void* stream, const int32_t* from = nullptr);

/// Single-launch flattened-tile non-scatter NVFP4 GEMM (2-CTA/SM, 16B cp.async.cg, K_flush=256).
bool mul_at_flat_v2(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                    const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                    const int32_t* ids, int64_t total_rows, float* dst, int64_t ld_dst, void* stream,
                    const int32_t* from = nullptr);

/// Single-launch flattened-tile paired Gate+Up NVFP4 GEMM + fused FP32 SwiGLU + clamp (2-CTA/SM, 16B cp.async.cg).
bool mul_at_flat_swiglu_v2(const void* w, const int64_t* at, int64_t n_ff, int64_t w_cols, const void* xq,
                           const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                           int64_t total_rows, float* dst, int64_t ld_dst, float limit, float g_scale, float u_scale,
                           const float* g_scales, const float* u_scales, void* stream, const int32_t* from = nullptr);

/// Single-launch flattened-tile NVFP4 Down GEMM + fused weighted FP32 atomic scatter-add (2-CTA/SM, 16B cp.async.cg).
bool mul_at_scatter_flat_v2(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                            const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                            const int32_t* row_tok, const float* row_w, int64_t total_rows, float* dst, int64_t ld_dst,
                            void* stream, const int32_t* from = nullptr);

/// Single-launch flattened-tile paired Gate+Up NVFP4 GEMM with warp-fused SwiGLU -> per-64 FP16 (`hq_q64`).
bool mul_at_flat_swiglu_q64_v2(const void* w, const int64_t* at, int64_t n_ff, int64_t w_cols, const void* xq,
                               const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                               int64_t total_rows, int64_t out_rows, void* hq_q64, float limit, float g_scale,
                               float u_scale, const float* g_scales, const float* u_scales, void* stream,
                               const int32_t* from = nullptr);

/// Single-launch flattened-tile NVFP4 Down GEMM consuming per-64 `hq_q64` + weighted atomic scatter-add.
bool mul_at_scatter_flat_q64_v2(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* hq_q64,
                                const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                                const int32_t* row_tok, const float* row_w, int64_t total_rows, float* dst,
                                int64_t ld_dst, void* stream, const int32_t* from = nullptr);

#endif

}  // namespace strata::poly::nvfp4_ada_v2
