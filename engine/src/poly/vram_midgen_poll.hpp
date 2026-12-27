#pragma once

// src/poly/vram_midgen_poll.hpp - Fail-closed policy predicate for skipping redundant mid-generation
// cudaMemGetInfo() stalls on Linux non-WDDM all_cached() GPUs with ample free VRAM headroom.

#include "strata/poly/vram_budget.hpp"

#include <cstdint>

namespace strata::poly {

inline constexpr uint64_t kMidGenVramAmpleFreeFloorBytes = uint64_t(4) << 30;    // 4 GiB excess cushion above reserve_bytes
inline constexpr uint64_t kMidGenVramKvGrowthTriggerBytes = uint64_t(64) << 20;  // >= 64 MiB KV growth polls immediately
inline constexpr int64_t kMidGenVramAmpleRefreshIntervalMs = 5000;               // refresh at least every 5,000 ms

struct MidGenVramPollInput {
    bool mid_gen = false;
    bool allow_grow = true;
    bool is_windows = false;
    bool is_wddm = false;
    bool is_uma = false;
    bool all_cached = false;
    bool has_prior_snapshot = false;
    uint64_t last_cuda_free_bytes = 0;
    uint64_t reserve_bytes = 0;
    uint64_t max_vram_bytes = 0;
    uint64_t cur_kv_mapped_bytes = 0;
    uint64_t last_poll_kv_mapped_bytes = 0;
    uint64_t cur_kv_step_bytes = 0;
    uint64_t last_poll_kv_step_bytes = 0;
    uint64_t cur_ledger_bytes = 0;
    uint64_t last_poll_ledger_bytes = 0;
    int64_t now_ms = 0;
    int64_t last_poll_ms = -1;
};

/// Fail-closed predicate: returns true ONLY when a mid-generation mind_card_vram(false, true) check can safely
/// skip calling cudaMemGetInfo() because a recent real snapshot proved ample free VRAM headroom on a Linux
/// non-WDDM, non-UMA all_cached() GPU and engine VRAM/KV footprint has grown by strictly less than 64 MiB
/// since that snapshot (with >= 4 GiB headroom below --max-vram-mib when configured).
inline bool should_skip_midgen_vram_poll(const MidGenVramPollInput& in) noexcept {
    if (!in.mid_gen || in.allow_grow) return false;
    if (in.is_windows || in.is_wddm || in.is_uma) return false;
    if (!in.all_cached) return false;
    if (!in.has_prior_snapshot || in.last_poll_ms < 0) return false;
    if (in.now_ms < in.last_poll_ms) return false;

    const uint64_t elapsed_ms = static_cast<uint64_t>(in.now_ms - in.last_poll_ms);
    if (elapsed_ms >= static_cast<uint64_t>(kMidGenVramAmpleRefreshIntervalMs)) return false;

    const uint64_t free_floor =
        vram_saturating_add(in.reserve_bytes, kMidGenVramAmpleFreeFloorBytes);
    if (in.last_cuda_free_bytes < free_floor) return false;

    if (in.max_vram_bytes > 0 &&
        vram_saturating_sub(in.max_vram_bytes, in.cur_ledger_bytes) < kMidGenVramAmpleFreeFloorBytes) {
        return false;
    }

    const uint64_t kv_mapped_growth = vram_saturating_sub(in.cur_kv_mapped_bytes, in.last_poll_kv_mapped_bytes);
    if (kv_mapped_growth >= kMidGenVramKvGrowthTriggerBytes) return false;

    const uint64_t kv_step_growth = vram_saturating_sub(in.cur_kv_step_bytes, in.last_poll_kv_step_bytes);
    if (kv_step_growth >= kMidGenVramKvGrowthTriggerBytes) return false;

    const uint64_t ledger_growth = vram_saturating_sub(in.cur_ledger_bytes, in.last_poll_ledger_bytes);
    if (ledger_growth >= kMidGenVramKvGrowthTriggerBytes) return false;

    return true;
}

}  // namespace strata::poly
