// src/poly/mmq_nvfp4_ada.hpp - Native Ada Lovelace (sm_89) open-source block_nvfp4 (type 40)
// W4A16 Tensor Core GEMM & GPU-grouped MoE prefill operators.
//
// Uses exact UE4M3 * E2M1 -> FP16 weight fusion (2^-4 power-of-2 prescale) with per-row power-of-2
// normalized FP16 activations (|xq| < 1.0, float back[r] = 2^e) and K=128 FP16 -> FP32 accumulator
// flushing on mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16:
//   - Worst-case 128-step partial sum <= 128 * (448 * 6 / 16) * 1.0 = 21,504 << 65,504 (FP16 max),
//     guaranteeing zero FP16 overflow for any finite weight/activation input.
//   - Zero activation quantization error beyond FP16 (11-bit significand) and zero extra scratch
//     beyond Mmq::q8_bytes(rows, cols).
//   - Dense primitives in strata::poly::nvfp4_ada have zero Engine/Qwen4/Mmq coupling.
//   - Strictly activates on compute capability 8.9 (Ada) only; compiles to zero-overhead inline
//     stubs on Metal, HIP, SYCL, and non-CUDA builds.
#pragma once

#include "cuda_hw_topo.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::poly::nvfp4_ada {

inline constexpr int kBlock = 64;
inline constexpr int kBlockBytes = 36;
inline constexpr int kTileM = 64;

/// Byte size of `rows` FP16 activation rows of `cols` values (rounded up to 4 bytes so `back[]` is 4-byte aligned).
inline constexpr size_t halves_bytes(int64_t rows, int64_t cols) noexcept {
    return (rows > 0 && cols > 0)
               ? (((static_cast<size_t>(rows) * static_cast<size_t>(cols) * 2u + 3u) / 4u) * 4u)
               : 0u;
}

/// Packed activation buffer size matching Mmq::q8_bytes(M, K): FP16 [M, K] followed by float back[M] (256B aligned).
inline constexpr size_t dense_xq_bytes(int M, int K) noexcept {
    return (M > 0 && K > 0)
               ? (((halves_bytes(M, K) + static_cast<size_t>(M) * sizeof(float) + 255u) / 256u) * 256u)
               : 0u;
}

/// Pure policy resolver for Ada sm_89 native NVFP4 activation (zero env/CUDA side effects; unit-testable).
/// Precedence:
///   1. `override_mode >= 0` -> `(override_mode != 0) && device_ok && !x2_built`
///   2. Explicit `STRATA_POLY_NVFP4_FAST=0` rollback -> `false`
///   3. Explicit `STRATA_PREFILL_NVFP4`: `"w4a16"` -> `device_ok && !x2_built`; any other non-empty -> `false`
///   4. Auto default -> `device_ok && !x2_built && autotune_on && d.nvfp4_gpu_group && d.nvfp4_fast`
inline bool resolve_active(int override_mode, const char* prefill_env, const char* fast_env, bool autotune_on,
                           bool device_ok, bool x2_built, const cuda_detail::CudaTierDefaults& d) noexcept {
    if (!device_ok || x2_built) return false;
    if (override_mode >= 0) return override_mode != 0;
    if (fast_env && *fast_env && cuda_detail::parse_optional_bool_str(fast_env) == 0) return false;
    if (prefill_env && *prefill_env) {
        return std::strcmp(prefill_env, "w4a16") == 0;
    }
    return autotune_on && d.nvfp4_gpu_group && d.nvfp4_fast;
}

#if !defined(STRATA_POLY_NVFP4_ADA) || defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || \
    defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

inline bool device_supported(int = -1) noexcept { return false; }
inline bool active() noexcept { return false; }
inline void set_override(int) noexcept {}
inline void release_scratch(void* = nullptr) noexcept {}

inline bool quantize_f32(const float*, const int32_t*, void*, int64_t, int64_t, int64_t, void*) { return false; }
inline bool quantize_f32_slice(const float*, const int32_t*, void*, int64_t, int64_t, int64_t, int64_t, int64_t,
                               void*) {
    return false;
}
inline bool quantize_bf16(const uint16_t*, const int32_t*, void*, int64_t, int64_t, int64_t, void*) { return false; }
inline bool swiglu_quantize(const float*, void*, int, int64_t, float, float, float, const int32_t*, const float*,
                            const float*, void*) {
    return false;
}

inline bool dense_gemm_f32(const void*, float, const float*, float*, int, int, int, void*, void* = nullptr,
                           size_t = 0) {
    return false;
}
inline bool dense_gemm_f16(const void*, float, const void*, float*, int, int, int, void*) { return false; }

inline bool group_route(const int32_t*, const float*, const float*, int, int, int, int32_t*, int32_t*, int32_t*,
                        float*, int32_t*, uint32_t*, int32_t*, int, void*) {
    return false;
}
inline bool mul(const void*, int64_t, int64_t, size_t, int, const void*, const int32_t*, const int32_t*, int64_t,
                int64_t, float*, int64_t, void*, const int32_t* = nullptr) {
    return false;
}
inline bool mul_at(const void*, const int64_t*, int64_t, int64_t, int, const void*, const int32_t*, const int32_t*,
                   int64_t, int64_t, float*, int64_t, void*, const int32_t* = nullptr) {
    return false;
}
inline bool mul_scatter(const void*, int64_t, int64_t, size_t, int, const void*, const int32_t*, const int32_t*,
                        const float*, int64_t, int64_t, float*, int64_t, void*, const int32_t* = nullptr) {
    return false;
}
inline bool mul_at_scatter(const void*, const int64_t*, int64_t, int64_t, int, const void*, const int32_t*,
                           const int32_t*, const float*, int64_t, int64_t, float*, int64_t, void*,
                           const int32_t* = nullptr) {
    return false;
}
inline bool mul_at_flat(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*, const uint32_t*,
                        const int32_t*, int, const int32_t*, int64_t, float*, int64_t, void*,
                        const int32_t* = nullptr) {
    return false;
}
inline bool mul_at_flat_swiglu(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*,
                               const uint32_t*, const int32_t*, int, int64_t, float*, int64_t, float, float, float,
                               const float*, const float*, void*, const int32_t* = nullptr) {
    return false;
}
inline bool mul_at_scatter_flat(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*,
                                const uint32_t*, const int32_t*, int, const int32_t*, const float*, int64_t, float*,
                                int64_t, void*, const int32_t* = nullptr) {
    return false;
}

#else

/// True iff `device` (or the current CUDA device when `device < 0`) is Ada Lovelace (cc == 8.9) and the binary
/// contains valid kernel images for it. Capture-safe (never allocates or launches kernels).
bool device_supported(int device = -1) noexcept;

/// True iff the Ada sm_89 native NVFP4 path is currently active (see resolve_active()).
bool active() noexcept;

/// Test override: -1 = follow env / CudaTierDefaults, 0 = force off, 1 = force on (still gated on device_supported()).
void set_override(int mode) noexcept;

/// Releases any cached per-(device, stream) scratch allocated by dense_gemm_f32() when caller passed nullptr.
void release_scratch(void* stream = nullptr) noexcept;

/// Quantizes `rows` FP32 rows (`ids[r]` or `r`) of length `cols` (multiple of 64) into packed FP16 (|xq| < 1.0)
/// followed by `float back[rows]`.
bool quantize_f32(const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t rows, void* stream);

/// Quantizes `pack_rows` FP32 rows into `[row_offset, row_offset + pack_rows)` of a `total_rows` packed xq buffer.
bool quantize_f32_slice(const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t pack_rows,
                        int64_t row_offset, int64_t total_rows, void* stream);

/// Quantizes `rows` BF16 rows (`uint16_t` bit representation, 16-byte aligned, `ld % 8 == 0`) directly into packed
/// FP16 (|xq| < 1.0) + `float back[rows]`.
bool quantize_bf16(const uint16_t* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t rows,
                   void* stream);

/// Fused SwiGLU + clamp on interleaved [rows, 2 * n_ff] gate|up FP32 rows -> packed FP16 (|xq| < 1.0) + `back[rows]`.
bool swiglu_quantize(const float* gu, void* xq, int n_ff, int64_t rows, float limit, float g_scale, float u_scale,
                     const int32_t* ex_ids, const float* g_scales, const float* u_scales, void* stream);

/// Dense NVFP4 GEMM: `Y[M, N] = X[M, K] @ W[N, K]^T * w_scale` (`K >= 64, K % 64 == 0, M >= 1, N >= 1`).
/// When `xq_scratch` is non-null and `xq_scratch_bytes >= dense_xq_bytes(M, K)`, uses caller scratch (zero alloc,
/// CUDA Graph capture safe).
bool dense_gemm_f32(const void* w_nvfp4, float w_scale, const float* x_f32, float* y_f32, int M, int N, int K,
                    void* stream, void* xq_scratch = nullptr, size_t xq_scratch_bytes = 0);

/// Dense NVFP4 GEMM on pre-packed FP16 + `back[M]` activations written by quantize_f32()/quantize_bf16().
bool dense_gemm_f16(const void* w_nvfp4, float w_scale, const void* x_xq_packed, float* y_f32, int M, int N, int K,
                    void* stream);

/// GPU MoE routing histogram + exclusive prefix sum + flattened 64-row tile plan `(e << 16) | ty` (`n_expert <= 512`).
bool group_route(const int32_t* d_ids, const float* d_wts, const float* d_s_down, int n_expert, int n_used, int n_tok,
                 int32_t* d_bounds, int32_t* d_offsets, int32_t* d_tok, float* d_row_w, int32_t* d_ex,
                 uint32_t* d_tiles, int32_t* d_num_tiles, int max_tiles, void* stream);

/// Grouped strided NVFP4 GEMM matching Mmq::mul().
bool mul(const void* w, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq, const int32_t* bounds,
         const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst, void* stream,
         const int32_t* from = nullptr);

/// Grouped offset-table NVFP4 GEMM matching Mmq::mul_at().
bool mul_at(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, int n, const void* xq,
            const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
            int64_t ld_dst, void* stream, const int32_t* from = nullptr);

/// Grouped strided NVFP4 GEMM + weighted atomic scatter-add matching Mmq::mul_scatter().
bool mul_scatter(const void* w, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                 const int32_t* bounds, const int32_t* row_tok, const float* row_w, int64_t total_rows,
                 int64_t max_rows, float* dst, int64_t ld_dst, void* stream, const int32_t* from = nullptr);

/// Grouped offset-table NVFP4 GEMM + weighted atomic scatter-add matching Mmq::mul_at_scatter().
bool mul_at_scatter(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, int n, const void* xq,
                    const int32_t* bounds, const int32_t* row_tok, const float* row_w, int64_t total_rows,
                    int64_t max_rows, float* dst, int64_t ld_dst, void* stream, const int32_t* from = nullptr);

/// Single-launch flattened-tile NVFP4 GEMM at 64-bit byte offsets `at[e]` matching Mmq::mul_at_flat().
bool mul_at_flat(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                 const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                 const int32_t* ids, int64_t total_rows, float* dst, int64_t ld_dst, void* stream,
                 const int32_t* from = nullptr);

/// Single-launch flattened-tile paired Gate+Up NVFP4 GEMM with fused FP32 SwiGLU + clamp epilogue (`n_ff % 64 == 0`).
bool mul_at_flat_swiglu(const void* w, const int64_t* at, int64_t n_ff, int64_t w_cols, const void* xq,
                        const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                        int64_t total_rows, float* dst, int64_t ld_dst, float limit, float g_scale, float u_scale,
                        const float* g_scales, const float* u_scales, void* stream, const int32_t* from = nullptr);

/// Single-launch flattened-tile NVFP4 GEMM + fused weighted atomic scatter-add into `dst[row_tok[r], :]`.
bool mul_at_scatter_flat(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                         const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                         const int32_t* row_tok, const float* row_w, int64_t total_rows, float* dst, int64_t ld_dst,
                         void* stream, const int32_t* from = nullptr);

#endif

}  // namespace strata::poly::nvfp4_ada
