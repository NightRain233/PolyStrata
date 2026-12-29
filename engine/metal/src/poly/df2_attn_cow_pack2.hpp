// metal/src/poly/df2_attn_cow_pack2.hpp - Opt-in Metal causal block trim and Apple10 Metal 4
// in-TGSM P=2 shared-prefix packed CoW batched DFlash2 attention (STRATA_METAL_DF2_CAUSAL_TRIM_BLK).
#pragma once

#include "df2_batch_a10.hpp"

#include <cstddef>

namespace strata::poly {

/// Test override for STRATA_METAL_DF2_CAUSAL_TRIM_BLK: -1 = env (default OFF), 0 = force off, 1 = force on.
void metal_df2_causal_trim_blk_set_override(int mode) noexcept;

/// True when opt-in Metal causal block trim (STRATA_METAL_DF2_CAUSAL_TRIM_BLK) is enabled.
/// Pure Metal toggle (override > env, default OFF on all tiers); allowed on all Metal Macs for causal block trim,
/// while the P=2 packed CoW MPP kernel additionally requires Apple10 Metal 4 MPP.
bool metal_df2_causal_trim_blk_enabled() noexcept;

/// Explicit chunk-count override for df2_attn_cow_pack2 (0 = auto, 1..33 explicit for test/bench).
void metal_df2_attn_cow_pack2_chunks_override(int chunks) noexcept;

/// Current explicit chunk-count override for df2_attn_cow_pack2 (0 = auto).
int metal_df2_attn_cow_pack2_chunks_override_value() noexcept;

/// Pure chunk-count selector by packed group count (pairs + singletons, base_tgs = n_groups * n_tiles):
/// rejects n_groups < 1, n_tiles < 1, max_chunks < 0 or max_chunks > 33 (returning 0); honors explicit override
/// if set (> 0) and within [1, 33] and (max_chunks == 0 || ov <= max_chunks), else returns 0; in auto mode returns 1
/// when base_tgs >= 128, else smallest c in {2,4,8,16,32} with base_tgs * c >= 128 (clamped to max_chunks when
/// max_chunks > 0, and <= 33).
int metal_df2_attn_cow_pack2_select_chunks_groups(int n_groups, int n_tiles, int max_chunks = 0) noexcept;

/// Pure chunk-count selector for P=2 packed CoW attention (n_pairs = n_reqs / 2, base_tgs = n_pairs * n_tiles):
/// returns 0 unless n_reqs >= 2 and even; otherwise delegates to metal_df2_attn_cow_pack2_select_chunks_groups().
int metal_df2_attn_cow_pack2_select_chunks(int n_reqs, int n_tiles, int max_chunks = 0) noexcept;

/// True when the dedicated Metal 4 library "poly_dflash2_attn_cow_pack2" compiled on Apple10 Metal 4.
bool metal_df2_attn_cow_pack2_ready() noexcept;

/// Attempt to run in-TGSM P=2 shared-prefix packed CoW batched MPP attention (n_blk in [2, 4], n_reqs in [2, 64]
/// even or odd, n_spec == 0, deterministic greedy homogeneous-subset pairing + singleton support, requiring at least
/// one homogeneous CoW pair) with 0 B extra GPU memory.
/// Returns false cleanly (without dispatching) when disabled or any shape/homogeneity/pointer guard fails.
bool metal_df2_attn_cow_pack2_try(const Df2BatchAttnAdaptArgs& args, size_t meta_bytes, void* stream);

}  // namespace strata::poly
