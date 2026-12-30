// src/poly/muse_prefill_fuse.hpp - Standalone fused SM121 GB10 UMA L2-hot N-paired FFN
// and non-GEMM prefill kernels for native ModelOpt NVFP4 Muse-Glimmer-1.5-30B.
//
// All new CUDA kernels live in this standalone translation unit (`muse_prefill_fuse.cu`)
// compiled with 0 B stack frame (`STACK:0 LOCAL:0`) under sm_120a/sm_121a.
// Compiles cleanly as zero-cost inline stubs on Metal / SYCL / HIP / GFX906 / NO_GPU / CUDA < 12.8.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::muse_prefill_fuse {

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_HIP_GFX906) || defined(STRATA_NO_GPU)

inline void swiglu_pair_bf16_slice_to_nvfp4(const void*, uint8_t*, uint8_t*, int, int, int, int, int, int, int, float,
                                            void*) {}
inline void swiglu_paired_m1_f32(const float*, float*, int, int, void*) {}
inline void swiglu_paired_bf16_to_nvfp4(const void*, uint8_t*, uint8_t*, int, int, int, int, int, int, float,
                                        const float*, void*) {}
inline void swiglu_paired_bf16_amax_reduce_u32(const void*, int, int, int, uint32_t*, void*) {}
inline void muse_post_add_pre_norm_to_nvfp4_static(const void*, bool, const float*, float, float*, const float*, float,
                                                   uint8_t*, uint8_t*, int, int, int, int, int, float, void*) {}
inline void muse_post_add_pre_norm_amax_bf16(const void*, bool, const float*, float, float*, const float*, float, void*,
                                             uint32_t*, int, int, void*) {}
inline void muse_pre_norm_amax_bf16(const float*, const float*, float, void*, uint32_t*, int, int, void*) {}
inline void muse_post_norm_add_r_bf16(const void*, const float*, float, float*, int, int, void*) {}
inline void quant_bf16_to_nvfp4_swizzled(const void*, uint8_t*, uint8_t*, int, int, int, int, int, float, const float*,
                                         void*) {}
inline void amax_bf16_reduce_u32(const void*, size_t, uint32_t*, void*) {}
inline void muse_qk_norm_rope_v_extract_bf16_strided(const void*, int, const float*, const float*, float*, float*,
                                                     float*, int, int, int, int, float, const float*, long long, int,
                                                     float, void*) {}
inline void muse_mul_sigmoid_bf16_gate_to_bf16_amax(const float*, const void*, int, int, void*, uint32_t*, int, int,
                                                    void*) {}

#else

/// Streaming paired-tile SwiGLU: reads BF16 `[rows, 2 * ns_cur]` (`[gate(ns_cur), up(ns_cur)]` per row)
/// and writes NVFP4 activation slice at column offset `col_offset` into full `dst_fp4 [rows_gemm, n_ff / 2]`
/// and 128x4-swizzled `dst_sf [rows_pad128, k_sc_pad16]` using static `static_gx`, zeroing padding rows.
void swiglu_pair_bf16_slice_to_nvfp4(const void* d_gu_pair_bf16,
                                     uint8_t* dst_fp4,
                                     uint8_t* dst_sf,
                                     int rows,
                                     int rows_gemm,
                                     int rows_pad128,
                                     int n_ff,
                                     int col_offset,
                                     int ns_cur,
                                     int k_sc_pad16,
                                     float static_gx,
                                     void* stream);

/// M == 1 W4A32 paired-layout SwiGLU: reads FP32 paired `[2 * n_ff]` (`pair_n` interleaved `[gate, up]` chunks),
/// writes flat FP32 `dst_h[n_ff] = silu(gate) * up`.
void swiglu_paired_m1_f32(const float* gate_up_paired, float* dst_h, int n_ff, int pair_n, void* stream);

/// Full-width paired BF16 SwiGLU -> cuBLASLt NVFP4 (`dst_fp4` + 128x4-swizzled `dst_sf`, padding rows zeroed).
/// Uses dynamic device scale `d_gx_ptr` when non-null, else `static_gx`.
void swiglu_paired_bf16_to_nvfp4(const void* gate_up_paired_bf16,
                                 uint8_t* dst_fp4,
                                 uint8_t* dst_sf,
                                 int rows,
                                 int rows_gemm,
                                 int rows_pad128,
                                 int n_ff,
                                 int pair_n,
                                 int k_sc_pad16,
                                 float static_gx,
                                 const float* d_gx_ptr,
                                 void* stream);

/// Multi-block dynamic amax reduction over full-width paired BF16 `[rows, 2 * n_ff]` SwiGLU output into `d_amax_u32`.
void swiglu_paired_bf16_amax_reduce_u32(const void* gate_up_paired_bf16,
                                        int rows,
                                        int n_ff,
                                        int pair_n,
                                        uint32_t* d_amax_u32,
                                        void* stream);

/// Single-launch fused Post-Norm + FP32 residual add + Pre-Norm + register-resident NVFP4 quantization (static scale).
/// Updates FP32 `r` in-place, never writes `xn`, and zeros padding rows `[rows, rows_pad128)` in `(dst_fp4, dst_sf)`.
void muse_post_add_pre_norm_to_nvfp4_static(const void* y_in,
                                            bool y_is_bf16,
                                            const float* w_post,
                                            float post_eps,
                                            float* r,
                                            const float* w_pre,
                                            float pre_eps,
                                            uint8_t* dst_fp4,
                                            uint8_t* dst_sf,
                                            int n_embd,
                                            int rows,
                                            int rows_gemm,
                                            int rows_pad128,
                                            int k_sc_pad16,
                                            float static_gx,
                                            void* stream);

/// Single-launch fused Post-Norm + FP32 residual add + Pre-Norm -> BF16 `dst_bf16` + optional `atomicMax(d_amax_u32)`.
void muse_post_add_pre_norm_amax_bf16(const void* y_in,
                                      bool y_is_bf16,
                                      const float* w_post,
                                      float post_eps,
                                      float* r,
                                      const float* w_pre,
                                      float pre_eps,
                                      void* dst_bf16,
                                      uint32_t* d_amax_u32,
                                      int n_embd,
                                      int rows,
                                      void* stream);

/// Single-launch Pre-Norm from FP32 `r` -> BF16 `dst_bf16` + optional `atomicMax(d_amax_u32)`.
void muse_pre_norm_amax_bf16(const float* r,
                             const float* w_pre,
                             float pre_eps,
                             void* dst_bf16,
                             uint32_t* d_amax_u32,
                             int n_embd,
                             int rows,
                             void* stream);

/// Single-launch Post-Norm from BF16 `y_in_bf16` + in-place FP32 residual add into `r`.
void muse_post_norm_add_r_bf16(const void* y_in_bf16,
                               const float* w_post,
                               float post_eps,
                               float* r,
                               int n_embd,
                               int rows,
                               void* stream);

/// Vectorized BF16 -> cuBLASLt NVFP4 (`dst_fp4` + 128x4-swizzled `dst_sf`, padding rows zeroed).
/// Uses dynamic device scale `d_gx_ptr` when non-null, else `static_gx`.
void quant_bf16_to_nvfp4_swizzled(const void* src_bf16,
                                  uint8_t* dst_fp4,
                                  uint8_t* dst_sf,
                                  int rows,
                                  int rows_gemm,
                                  int rows_pad128,
                                  int n_in,
                                  int k_sc_pad16,
                                  float static_gx,
                                  const float* d_gx_ptr,
                                  void* stream);

/// Multi-block amax reduction over contiguous BF16 elements into positive-float `d_amax_u32`.
void amax_bf16_reduce_u32(const void* src_bf16, size_t n_elems, uint32_t* d_amax_u32, void* stream);

/// Single-launch 1-warp-per-head strided BF16 QK-RMSNorm + adjacent-pair NORM RoPE (`rot=-128`) or NoPE (`rot=0`)
/// + V BF16->FP32 extraction directly from packed BF16 `[rows, qkvg_stride]` (`Q | K | V | gate`).
void muse_qk_norm_rope_v_extract_bf16_strided(const void* qkvg_bf16,
                                              int qkvg_stride,
                                              const float* q_norm_w,
                                              const float* k_norm_w,
                                              float* q_out,
                                              float* k_out,
                                              float* v_out,
                                              int n_head,
                                              int n_kv,
                                              int head_dim,
                                              int rot,
                                              float theta_scale,
                                              const float* freq,
                                              long long pos,
                                              int rows,
                                              float eps,
                                              void* stream);

/// Single-launch `dst_bf16 = bf16(att_f32 * sigmoid(bf16_strided_gate))` + optional `atomicMax(d_amax_u32)`.
void muse_mul_sigmoid_bf16_gate_to_bf16_amax(const float* att_f32,
                                             const void* qkvg_bf16,
                                             int qkvg_stride,
                                             int gate_col_offset,
                                             void* dst_bf16,
                                             uint32_t* d_amax_u32,
                                             int q_dim,
                                             int rows,
                                             void* stream);

#endif

}  // namespace strata::poly::muse_prefill_fuse
