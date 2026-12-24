// metal/src/poly/df2_batch_a10.hpp - Opt-in Apple10 Metal 4 batched DFlash2 shared-KV MPP attention
// (up to 64 reqs), zero-atomic M=17..32 Q8_0 GEMM (STRATA_METAL_DF2_BATCH_A10_MPP, default OFF),
// and Large-M (>=64) cached INT8 MPP GEMM (STRATA_METAL_DF2_LARGE_M, default OFF).
#pragma once

#include "strata/gpu/metal.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Binary-compatible argument layout matching Df2AttnBatchArgs in dflash2.metal / dflash2_poly.cpp.
struct Df2BatchAttnMppArgs {
    const void* q = nullptr;
    const void* kblk = nullptr;
    const void* vblk = nullptr;
    const void* meta = nullptr;
    void* part = nullptr;
    const void* spec_k = nullptr;
    const void* spec_v = nullptr;
    const void* kring[64]{};
    const void* vring[64]{};
    const void* tag[64]{};
    int32_t ring_slots = 0;
    int32_t window = 0;
    int32_t n_heads = 0;
    int32_t n_kv = 0;
    int32_t q_tiles = 0;
    int32_t n_blk = 0;
    int32_t is_causal = 0;
    int32_t n_spec = 0;
    int32_t n_reqs = 0;
    int32_t meta_stride = 0;
    int32_t s_off = 0;
    int32_t ep_off = 0;
};
static_assert(sizeof(Df2BatchAttnMppArgs) == 1640, "Df2BatchAttnMppArgs must match 1640-byte Df2AttnBatchArgs ABI");

/// Test override for STRATA_METAL_DF2_BATCH_A10_MPP: -1 = env (default OFF), 0 = force off, 1 = force on.
void metal_df2_batch_a10_mpp_set_override(int mode) noexcept;

/// True when opt-in Apple10 Metal 4 batched DFlash2 MPP attention is enabled and its pipeline compiled.
bool metal_df2_batch_a10_mpp_enabled() noexcept;

/// Test/ablation override for zero-atomic M=17..32 sk=1 Q8_0 GEMM (total_rows >= 2048):
/// -1 = follow metal_df2_batch_a10_mpp_enabled(), 0 = force off, 1 = force on (still requires Apple10 + Metal 4).
void metal_df2_batch_m32_nosk_set_override(int mode) noexcept;

/// True when zero-atomic M=17..32 sk=1 Q8_0 GEMM is enabled on Apple10 Metal 4.
bool metal_df2_batch_m32_nosk_enabled() noexcept;

/// True when the dedicated Metal 4 library "poly_dflash2_batch_attn_mpp" compiled on Apple10 Metal 4.
bool metal_df2_batch_attn_mpp_ready() noexcept;

/// Attempt to dispatch df2_attn_part_batch_f16_mpp (32-Q shared-KV MPP attention for n_reqs <= 64, n_blk == 8, gqa % 4 == 0).
/// Returns false cleanly (without dispatching) when disabled or any shape/pointer guard fails.
bool metal_df2_batch_attn_mpp_try(const Df2BatchAttnMppArgs& args, void* stream, gpu::metal::Resources res);

// ---- Opt-in Large-M (ncols >= 64) cached per-row INT8 MPP DF2 GEMM (STRATA_METAL_DF2_LARGE_M, default OFF) ----

/// Test override for STRATA_METAL_DF2_LARGE_M: -1 = env (default OFF), 0 = force off, 1 = force on.
void metal_df2_large_m_set_override(int mode) noexcept;

/// True when opt-in Large-M INT8 MPP DF2 GEMM is enabled on Apple10 Metal 4 with >= 96 GiB host RAM.
bool metal_df2_large_m_enabled() noexcept;

/// True when the dedicated Metal 4 library "poly_dflash2_large_m_a10" compiled on Apple10 Metal 4 (>= 96 GiB RAM).
bool metal_df2_large_m_ready() noexcept;

/// Test/bench tile override for Large-M DF2 INT8 GEMM: 0 = auto, 1 = 64x32_4, 2 = 64x64_4, 3 = 128x64_4.
void metal_df2_large_m_tile_set_override(int tile_id) noexcept;

/// Convert one split-planar Q8_0 DF2 weight matrix [n_out, n_in] -> per-row INT8 [n_out, n_in] + FP32 scale [n_out].
bool metal_df2_q8_to_i8_row(const void* w_q, const void* w_d, void* w_i8_out, float* w_s_out,
                            int n_out, int n_in, void* stream);

/// Quantize FP16 activations [ncols, n_in] -> per-row INT8 [ncols, n_in] + FP32 scale [ncols].
bool metal_df2_large_m_half_to_i8(const void* x_h, void* x_i8_out, float* x_s_out,
                                  int ncols, int n_in, void* stream);

/// Dispatch Large-M INT8 MPP GEMM (quantizes x_h -> x_i8/x_s then runs single INT8 MPP GEMM for n_mats in [1,3];
/// caller supplies reusable device scratch x_i8 [>= ncols * n_in bytes] and x_s [>= ncols floats]).
/// Precondition: emits two dependent dispatches (half_to_i8 -> gemm_i8) and MUST NOT be called inside
/// gpu::metal::ParallelScope (which disables inter-dispatch barriers).
bool metal_df2_large_m_gemm_i8(const void* const* w_i8, const void* const* w_s,
                               const void* x_h, void* x_i8_scratch, float* x_s_scratch,
                               float* const* ys, const int* n_outs, int n_mats,
                               int n_in, int ncols, void* stream);

}  // namespace strata::poly
