#pragma once
// src/poly/cuda_vmm_inplace_resize.hpp - Pure C++17 policy and byte-delta math for
// O(delta) in-place CUDA VMM expert-cache resize (STRATA_POLY_CUDA_VMM_INPLACE_RESIZE).
//
// Zero CUDA/HIP/Windows headers so all backends and standalone host unit tests share
// the exact logic.

#include "cuda_hw_topo.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::poly {

namespace detail {

inline constexpr size_t sat_add_sz(size_t a, size_t b) noexcept {
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    return a > kMax - b ? kMax : a + b;
}

inline constexpr size_t align_up_sat_sz(size_t v, size_t unit) noexcept {
    if (unit <= 1) return v;
    const size_t rem = v % unit;
    return rem == 0 ? v : sat_add_sz(v, unit - rem);
}

}  // namespace detail

/// Pure tri-state resolver for STRATA_POLY_CUDA_VMM_INPLACE_RESIZE:
/// - Explicit non-empty env wins ("1"/"on"/"true"/"yes", ASCII case-insensitive -> true;
///   any other non-empty string -> false).
/// - Unset or empty env falls back to `tier_default`.
inline bool resolve_cuda_vmm_inplace_resize(const char* raw_env, bool tier_default) noexcept {
    const int env = cuda_detail::parse_optional_bool_str(raw_env);
    if (env >= 0) return env != 0;
    return tier_default;
}

struct CudaVmmPostCacheInput {
    size_t extra = 0;
    size_t graphs = 0;
    size_t draft = 0;
    size_t batch = 0;
    size_t dmtp = 0;
    size_t screen = 0;
    size_t stage = 0;
    int expert_cap = -1;
    bool solo_graphs_live = false;
    bool batch_graphs_live = false;
};

/// Compute the remaining post-cache VRAM reservation needed by in-place CUDA VMM resize.
/// Avoids double-counting graphs that are already captured and resident in VRAM while still
/// preserving uncaptured reserves (such as `--batch` step graphs when only solo graphs have run).
inline constexpr size_t cuda_vmm_inplace_remaining_post_cache_bytes(const CudaVmmPostCacheInput& in) noexcept {
    if (in.expert_cap >= 0) return in.extra;
    size_t total = detail::sat_add_sz(in.extra, detail::sat_add_sz(in.dmtp, detail::sat_add_sz(in.screen, in.stage)));
    if (!in.solo_graphs_live) {
        total = detail::sat_add_sz(total, detail::sat_add_sz(in.graphs, in.draft));
    }
    if (!in.batch_graphs_live) {
        total = detail::sat_add_sz(total, in.batch);
    }
    return total;
}

/// 75th-percentile unprofiled draft seed over all positive finite trunk expert values
/// (shared by `Engine::compute_unprofiled_draft_seed` and host unit tests).
inline double compute_unprofiled_draft_seed_75p(std::vector<double> trunk_values) {
    trunk_values.erase(
        std::remove_if(trunk_values.begin(), trunk_values.end(),
                       [](double v) { return !(v > 0.0) || !std::isfinite(v); }),
        trunk_values.end());
    if (trunk_values.empty()) return 0.0;
    const size_t idx = std::min((trunk_values.size() * 3) / 4, trunk_values.size() - 1);
    std::nth_element(trunk_values.begin(), trunk_values.begin() + (ptrdiff_t) idx, trunk_values.end());
    return trunk_values[idx];
}

enum class CudaVmmResizeAction : uint8_t {
    FallbackFullWipe = 0,
    NoOp = 1,
    ShrinkInPlace = 2,
    GrowInPlace = 3,
};

struct CudaVmmInplaceEligibility {
    bool enabled = false;
    bool vmm = false;
    bool has_exp = false;
    bool slab_experts = false;
    bool mxfp8_mode_changed = false;
    bool all_cached = false;
    bool freeze_experts = false;
    bool prompt_lent = false;
    bool work_lent = false;
    bool stage_decode_lent = false;
    bool stage_trims = false;
    size_t stage_full = 0;
    size_t stage_bytes = 0;
};

/// True iff `Engine::resize_card_cache()` may execute the O(delta) in-place CUDA VMM resize path.
/// Note: `prompt_lent`, `work_lent`, and `stage_decode_lent` are intentionally non-blocking because
/// `end_read()` routinely lends prompt/work/stage buffers between turns; `shrink_cache()` and
/// `grow_cache()` never remap those buffers, and `finish_inplace()` preserves their lent state
/// (reclaiming `prompt_map_`/`work_map_` automatically if a grow transitions to `all_cached()`).
inline constexpr bool cuda_vmm_inplace_resize_eligible(const CudaVmmInplaceEligibility& in) noexcept {
    return in.enabled && in.vmm && in.has_exp && !in.slab_experts && !in.mxfp8_mode_changed &&
           !in.all_cached && !in.freeze_experts &&
           !(in.stage_trims && in.stage_full > in.stage_bytes);
}

struct CudaVmmInplacePlanInput {
    CudaVmmInplaceEligibility elig{};
    size_t held_bytes = 0;                 ///< current arena_.mapped
    size_t free_bytes = 0;                 ///< effective free VRAM after platform clamps
    size_t reserve_bytes = 0;              ///< (new_reserve_mib << 20) + post_cache
    size_t all_bytes = 0;                  ///< sum of L.slot_bytes * n_expert_ across cacheable layers
    size_t arena_reserved_bytes = 0;       ///< arena_.reserved (0 = uncapped)
    size_t stage_pool_cap_bytes = 0;       ///< max arena under --stage-pool when has_stage_pool_cap == true
    bool has_stage_pool_cap = false;
    size_t max_vram_cap_bytes = 0;         ///< max arena under --max-vram-mib when has_max_vram_cap == true
    bool has_max_vram_cap = false;
    size_t piece_bytes = size_t(64) << 20; ///< kArenaPiece (minimum delta threshold & shrink piece alignment)
    size_t grain_bytes = size_t(2) << 20;  ///< VMM allocation granularity (0 -> piece_bytes)
    size_t tail_bytes = 256;               ///< trailing kTail guard bytes
    bool equal_pieces = false;             ///< true when VMM requires uniform piece_bytes slices
};

struct CudaVmmInplacePlan {
    CudaVmmResizeAction action = CudaVmmResizeAction::FallbackFullWipe;
    size_t target_bytes = 0;
    size_t need_shrink_bytes = 0;
    size_t need_grow_bytes = 0;
};

/// Compute the O(delta) in-place CUDA VMM resize action and aligned byte delta.
/// Returns `FallbackFullWipe` when ineligible, when `all_bytes == 0` / `held_bytes == 0`,
/// or when `target_bytes` drops to `<= tail_bytes` (full cache eviction).
inline constexpr CudaVmmInplacePlan plan_cuda_vmm_inplace_resize(const CudaVmmInplacePlanInput& in) noexcept {
    CudaVmmInplacePlan out{};
    if (!cuda_vmm_inplace_resize_eligible(in.elig)) return out;
    if (in.all_bytes == 0 || in.held_bytes == 0 || in.piece_bytes == 0) return out;

    const size_t avail = detail::sat_add_sz(in.free_bytes, in.held_bytes);
    size_t max_arena = detail::sat_add_sz(in.all_bytes, in.tail_bytes);
    if (in.arena_reserved_bytes > 0) max_arena = std::min(max_arena, in.arena_reserved_bytes);
    if (in.has_stage_pool_cap) max_arena = std::min(max_arena, in.stage_pool_cap_bytes);
    if (in.has_max_vram_cap) max_arena = std::min(max_arena, in.max_vram_cap_bytes);

    const size_t room = avail > in.reserve_bytes ? (avail - in.reserve_bytes) : 0;
    const size_t target = std::min(max_arena, room);
    if (target <= in.tail_bytes) return out;  // target == 0 or unusable -> FallbackFullWipe

    if (target < in.held_bytes) {
        const size_t diff = in.held_bytes - target;
        if (diff < in.piece_bytes) {
            out.action = CudaVmmResizeAction::NoOp;
            out.target_bytes = target;
            return out;
        }
        const size_t need_shrink = detail::align_up_sat_sz(diff, in.piece_bytes);
        if (need_shrink >= in.held_bytes || (in.held_bytes - need_shrink) < in.piece_bytes ||
            (in.held_bytes - need_shrink) <= in.tail_bytes) {
            return out;  // shrinking could empty the entire arena -> FallbackFullWipe
        }
        out.action = CudaVmmResizeAction::ShrinkInPlace;
        out.need_shrink_bytes = need_shrink;
        out.target_bytes = in.held_bytes - need_shrink;
        return out;
    }

    if (target > in.held_bytes) {
        const size_t diff = target - in.held_bytes;
        if (diff < in.piece_bytes) {
            out.action = CudaVmmResizeAction::NoOp;
            out.target_bytes = target;
            return out;
        }
        const size_t grow_unit =
            (in.equal_pieces || in.grain_bytes == 0 || in.grain_bytes > in.piece_bytes) ? in.piece_bytes
                                                                                         : in.grain_bytes;
        const size_t target_up = detail::align_up_sat_sz(target, grow_unit);
        size_t need_grow = 0;
        if (target == max_arena && room >= target_up &&
            (in.arena_reserved_bytes == 0 || target_up <= in.arena_reserved_bytes)) {
            need_grow = diff;
        } else {
            need_grow = (diff / grow_unit) * grow_unit;
        }
        if (need_grow == 0) {
            out.action = CudaVmmResizeAction::NoOp;
            out.target_bytes = target;
            return out;
        }
        out.action = CudaVmmResizeAction::GrowInPlace;
        out.need_grow_bytes = need_grow;
        out.target_bytes = detail::sat_add_sz(in.held_bytes, need_grow);
        return out;
    }

    out.action = CudaVmmResizeAction::NoOp;
    out.target_bytes = target;
    return out;
}

}  // namespace strata::poly
