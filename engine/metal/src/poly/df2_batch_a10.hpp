// metal/src/poly/df2_batch_a10.hpp - Opt-in Apple10 Metal 4 batched DFlash2 shared-KV MPP attention
// and zero-atomic M=17..32 Q8_0 GEMM policy toggles (STRATA_METAL_DF2_BATCH_A10_MPP, default OFF).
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
    const void* kring[8]{};
    const void* vring[8]{};
    const void* tag[8]{};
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
static_assert(sizeof(Df2BatchAttnMppArgs) == 296, "Df2BatchAttnMppArgs must match 296-byte Df2AttnBatchArgs ABI");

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

/// Attempt to dispatch df2_attn_part_batch_f16_mpp (32-Q shared-KV MPP attention for n_blk == 8, gqa % 4 == 0).
/// Returns false cleanly (without dispatching) when disabled or any shape/pointer guard fails.
bool metal_df2_batch_attn_mpp_try(const Df2BatchAttnMppArgs& args, void* stream, gpu::metal::Resources res);

}  // namespace strata::poly
