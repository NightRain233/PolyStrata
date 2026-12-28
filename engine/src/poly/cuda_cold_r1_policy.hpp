#pragma once
// src/poly/cuda_cold_r1_policy.hpp - Pure C++17 policy helpers for Windows Cold-R1
// read_cached() standby-list retention (STRATA_POLY_WIN_READ_CACHED_NORMAL) and
// RingStagePipe non-blocking async-overlap chunk acquisition
// (STRATA_POLY_CUDA_AGG_ASYNC_OVERLAP).
//
// Zero CUDA/HIP/Windows headers so all backends and standalone host unit tests share
// the exact logic.

#include "cuda_hw_topo.hpp"

#include <cstdint>

namespace strata::poly {

/// Pure tri-state resolver for STRATA_POLY_WIN_READ_CACHED_NORMAL:
/// - Explicit non-empty env wins ("1"/"on"/"true"/"yes", ASCII case-insensitive -> true;
///   any other non-empty string -> false).
/// - Unset or empty env falls back to `tier_default`.
inline bool resolve_win_read_cached_normal(const char* raw_env, bool tier_default) noexcept {
    const int env = cuda_detail::parse_optional_bool_str(raw_env);
    if (env >= 0) return env != 0;
    return tier_default;
}

/// Pure tri-state resolver for STRATA_POLY_CUDA_AGG_ASYNC_OVERLAP:
/// - Explicit non-empty env wins ("1"/"on"/"true"/"yes", ASCII case-insensitive -> true;
///   any other non-empty string -> false).
/// - Unset or empty env falls back to `tier_default`.
inline bool resolve_cuda_agg_async_overlap(const char* raw_env, bool tier_default) noexcept {
    const int env = cuda_detail::parse_optional_bool_str(raw_env);
    if (env >= 0) return env != 0;
    return tier_default;
}

/// Select CreateFileA dwFlagsAndAttributes for Windows read_cached():
/// - When `use_normal_flag` is true, returns `normal_flag` (FILE_ATTRIBUTE_NORMAL) so pages stay
///   at normal standby priority instead of Priority-1 Standby under FILE_FLAG_SEQUENTIAL_SCAN.
/// - When false, preserves legacy `seq_scan_flag` (FILE_FLAG_SEQUENTIAL_SCAN).
inline constexpr uint32_t win_read_cached_create_flags(bool use_normal_flag, uint32_t normal_flag,
                                                       uint32_t seq_scan_flag) noexcept {
    return use_normal_flag ? normal_flag : seq_scan_flag;
}

/// True iff RingStagePipe::acquire_chunk() must synchronously wait on the in-flight `Aside`
/// staging task before using `chunk_idx`:
/// - If `!async_pending` -> false (nothing to wait on).
/// - If `!overlap_enabled` -> true (byte-identical legacy behavior: always drain async first).
/// - If `chunk_idx < 0 || layer_enqueued_count <= chunk_idx` -> true (must drain async before
///   synchronous `enqueue_next_for()` touches `up_`).
/// - If `queued_slot < 0 || queued_slot == async_slot` -> true (target chunk is missing or still
///   being staged on `Aside`).
/// - Otherwise -> false (target chunk is already staged and ready in VRAM; submit without
///   blocking behind `async_slot`).
inline constexpr bool cuda_agg_ring_acquire_needs_wait(bool overlap_enabled, bool async_pending,
                                                       int layer_enqueued_count, int chunk_idx,
                                                       int queued_slot, int async_slot) noexcept {
    if (!async_pending) return false;
    if (!overlap_enabled) return true;
    if (chunk_idx < 0 || layer_enqueued_count <= chunk_idx) return true;
    if (queued_slot < 0 || queued_slot == async_slot) return true;
    return false;
}

}  // namespace strata::poly
