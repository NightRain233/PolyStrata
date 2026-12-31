// src/poly/mmq_nvfp4_x2_sm120.hpp - Blackwell sm_120a 128x128 planar-activation two-term NVFP4
// MoE prefill kernels (ldmatrix.x4 on tokens + 16B cp.async weights + row_tile-major v4 scatter).
//
// Pure C++17 header (zero CUDA/OS/heavy headers). Compiled into strata_poly_nvfp4_x2 (12xa).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// True when the active GPU is Blackwell (CC 12.x) and this binary contains the sm_120a planar x2 kernels.
bool nvfp4_x2_sm120_built();

/// True when the Blackwell sm_120a 128x128 planar x2 MoE prefill path is enabled (honors test override,
/// requires nvfp4_x2_sm120_built(), nvfp4_x2_built(), nvfp4_x2_fast_enabled(), nvfp4_x2_scatter_strip_enabled(),
/// and active_cuda_tier_defaults().nvfp4_x2_sm120; STRATA_CUDA_AUTOTUNE=0 and STRATA_POLY_NVFP4_FAST=0 roll back).
bool nvfp4_x2_sm120_enabled();

/// Test override: -1 = follow tier/env policy, 0 = force OFF, 1 = force ON (when built on sm_120).
void nvfp4_x2_sm120_set_override(int mode);

/// Quantize `rows` FP32 rows (`ld` floats apart, `cols` a positive multiple of 128) into planar two-term
/// NVFP4 layout (identical total byte count to x2::rows_bytes(rows, cols); 0-ULP bit-exact E2M1/UE4M3 values
/// vs nvfp4_x2_quantize).
void nvfp4_x2_sm120_quantize_f32(const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld,
                                 int64_t rows, void* stream);

/// Direct BF16-input planar two-term NVFP4 quantizer (`ld` BF16 elements apart, `ld % 8 == 0`, 16-byte aligned).
void nvfp4_x2_sm120_quantize_bf16(const uint16_t* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld,
                                  int64_t rows, void* stream);

/// GPU MoE routing grouper + 128-token flattened `(e << 16) | ty128` tile-plan builder (n_expert in [1, 512]).
void nvfp4_x2_sm120_group_route(const int32_t* d_ids, const float* d_wts, const float* d_s_down,
                                int n_expert, int n_used, int n_tok,
                                int32_t* d_bounds, int32_t* d_offsets, int32_t* d_tok,
                                float* d_row_w, int32_t* d_ex, uint32_t* d_tiles,
                                int32_t* d_num_tiles, int max_tiles, void* stream);

/// 128x128 flattened-tile NVFP4 product at 64-bit byte offsets `at[e]` from planar activations `xq` -> FP32 `dst`.
void nvfp4_x2_sm120_mul_at_flat(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                                const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                                const int32_t* ids, int64_t total_rows, float* dst, int64_t ld_dst, void* stream,
                                const int32_t* from, bool at_aligned16 = true);

/// 128x128 flattened-tile paired Gate+Up product with fused FP32 SwiGLU + clamp epilogue (`n_ff % 64 == 0`).
void nvfp4_x2_sm120_mul_at_flat_swiglu(const void* w, const int64_t* at, int64_t n_ff, int64_t w_cols, const void* xq,
                                       const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles,
                                       int max_tiles, int64_t total_rows, float* dst, int64_t ld_dst, float limit,
                                       float g_scale, float u_scale, const float* g_scales, const float* u_scales,
                                       void* stream, const int32_t* from, bool at_aligned16 = true);

/// 128x128 flattened-tile paired Gate+Up product with fused SFU SwiGLU + clamp epilogue writing BF16 (`uint16_t`)
/// directly into `dst_bf16` (`n_ff % 64 == 0`, `ld_dst % 8 == 0`, `dst_bf16` 16-byte aligned).
void nvfp4_x2_sm120_mul_at_flat_swiglu_bf16(const void* w, const int64_t* at, int64_t n_ff, int64_t w_cols,
                                            const void* xq, const int32_t* bounds, const uint32_t* tiles,
                                            const int32_t* num_tiles, int max_tiles, int64_t total_rows,
                                            uint16_t* dst_bf16, int64_t ld_dst, float limit, float g_scale,
                                            float u_scale, const float* g_scales, const float* u_scales, void* stream,
                                            const int32_t* from, bool at_aligned16 = true);

/// 128x128 flattened-tile NVFP4 Down projection with L2-resident row_tile-major grid `dim3(max_tiles, n_blocks, 1)`
/// (uses STAGES=2 when `w_cols / 128 <= 4` and STAGES=3 otherwise) and vectorized `red.relaxed.gpu.global.add.v4.f32`
/// weighted scatter-add into `dst[row_tok[r], :]`.
void nvfp4_x2_sm120_mul_at_scatter_flat(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols,
                                        const void* xq, const int32_t* bounds, const uint32_t* tiles,
                                        const int32_t* num_tiles, int max_tiles, const int32_t* row_tok,
                                        const float* row_w, int64_t total_rows, float* dst, int64_t ld_dst,
                                        void* stream, const int32_t* from, bool at_aligned16 = true);

}  // namespace strata::poly
