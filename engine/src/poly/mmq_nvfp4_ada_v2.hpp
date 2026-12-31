// src/poly/mmq_nvfp4_ada_v2.hpp - Dedicated Ada Lovelace (sm_89) W2_X1_smem (2-CTA/SM)
// native open-source block_nvfp4 (type 40) grouped & flattened-tile MoE prefill kernels.
//
// Architecture (tuned for Ada Lovelace sm_89):
//   - CTA_N = 128, CTA_M = 64 (with dynamic 16/32/64 active-row dispatch), WARPS_N = 4, WARPS_M = 2
//     (256 threads, __launch_bounds__(256, 2)).
//   - W_STAGES = 2 (K=256 = 4 * 36B = 144B/row = 9 * 16B via cp.async.cg.shared.global -> 36,864 B)
//     + X_STAGES = 1 (K=64 = 144B padded stride via LDG.128 -> reg -> STS.128, 0 cp.async groups -> 9,216 B)
//     = 46,080 B main SMEM; total static SMEM 46,336..48,896 B (<= 49,152 B -> 2 CTAs/SM on sm_89 with
//     cudaFuncAttributePreferredSharedMemoryCarveout = 100 configured in check_ptx80()).
//   - GU_swz4 (GROUP_N = 4, STRIP_T = 64) L2-gated (L2 >= 48 MiB) CTA swizzle on flattened paired Gate+Up
//     SwiGLU kernels (bit-exact with linear CTA order).
//   - Down_dir direct register -> FP32 atomicAdd scatter epilogue (skipping SMEM transpose) when
//     total_rows <= 32768; coalesced SMEM transpose epilogue preserved for total_rows > 32768.
//   - K_flush = 256 (non-Q64) / K_flush = 64 (Q64): flush FP16 mma accumulators to FP32 with provably zero overflow:
//     worst-case 256 * (448 * 6 / 16) * 1.0 = 43,008 < 65,504 (FP16 max).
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

/// Verifies PTX >= 8.0 kernel images, warms CUDA_MODULE_LOADING=LAZY cubins, and sets 100% SMEM carveout
/// (2 CTAs/SM on sm_89) for all ada_v2 kernels.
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
