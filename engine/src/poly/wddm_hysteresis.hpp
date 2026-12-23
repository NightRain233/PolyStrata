#pragma once
// src/poly/wddm_hysteresis.hpp - Windows WDDM cache-resize hysteresis, stale cliff-cap recovery,
// and tight-VRAM KV demotion recovery / proactive demotion policies.
//
// Pure C++20 header with zero platform or GPU runtime headers so CUDA, HIP, Metal, SYCL, and
// standalone host unit tests compile and exercise the exact same deterministic policy logic.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::poly {

namespace detail {

inline int64_t hyst_safe_elapsed_ms(int64_t now_ms, int64_t since_ms) noexcept {
    if (now_ms <= since_ms) return 0;
    const uint64_t diff = static_cast<uint64_t>(now_ms) - static_cast<uint64_t>(since_ms);
    constexpr uint64_t kMaxI64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    return static_cast<int64_t>(std::min(diff, kMaxI64));
}

}  // namespace detail

struct WddmHysteresisConfig {
    int64_t shrink_cooldown_ms = 4000;                            ///< Block GrowCache for 4 s after any real shrink/release.
    size_t initial_grow_step_bytes = size_t(256) << 20;           ///< Cap first `ramp_grows` post-shrink grows to 256 MiB.
    size_t steady_grow_step_bytes = size_t(512) << 20;            ///< Relax grow step cap to 512 MiB once stable.
    int ramp_grows = 2;                                           ///< Consecutive successful grows before relaxing to steady cap.
    int64_t cliff_relax_cooldown_ms = 10000;                      ///< Wait 10 s after last shrink before relaxing cliff cap.
    int cliff_relax_stable_polls = 5;                             ///< Consecutive non-pressure polls required per relaxation step.
    uint64_t cliff_relax_headroom_bytes = uint64_t(512) << 20;    ///< Required raw DXGI headroom above latched cliff to start relaxing.
    uint64_t cliff_relax_step_bytes = uint64_t(512) << 20;        ///< Upward cliff-cap relaxation step (clears to 0 at raw budget).
    uint64_t cliff_clear_dxgi_headroom_bytes = uint64_t(512) << 20;  ///< Required raw DXGI free bytes before clearing cliff cap to 0.
    uint64_t cliff_clear_cuda_free_bytes = uint64_t(384) << 20;      ///< Required CUDA free bytes before clearing cliff cap to 0.
};

struct WddmVpoolGrowStep {
    size_t claim_add_bytes = 0;   ///< Incremental bytes to claim into vpool_ this poll.
    size_t remap_cap_bytes = 0;   ///< Max bytes to remap from vpool_ into arena_ this poll.
};

/// Computes stepped per-poll claim and remap limits for `--vram-pool` so `vpool_` can always grow
/// incrementally past `2 * kv_step + 16 MiB` slack across polls without deadlocking while bounding
/// each poll's incremental DXGI claim and arena remap to `step_cap_bytes`.
inline WddmVpoolGrowStep plan_wddm_vpool_grow_step(size_t full_grow_budget, size_t current_vpool_bytes,
                                                   size_t room_cap_bytes, size_t step_cap_bytes) noexcept {
    WddmVpoolGrowStep s{};
    if (step_cap_bytes == 0) return s;
    if (current_vpool_bytes < full_grow_budget) {
        const size_t need_more = full_grow_budget - current_vpool_bytes;
        s.claim_add_bytes = std::min(room_cap_bytes, std::min(step_cap_bytes, need_more));
    }
    s.remap_cap_bytes = step_cap_bytes;
    return s;
}

/// Anti-oscillation grow damping and stale `wddm_cliff_cap_` recovery for Windows WDDM GPUs.
///
/// Prevents transient external VRAM pressure (e.g., desktop compositing or a temporary Vision pass)
/// from triggering rapid ShrinkAndFree <-> GrowCache sawtooth thrashing or permanently latching
/// `wddm_cliff_cap_` low for the rest of the server lifetime after the external workload exits.
class WddmCacheHysteresis {
  public:
    WddmCacheHysteresis() = default;
    explicit WddmCacheHysteresis(WddmHysteresisConfig cfg) noexcept : cfg_(cfg) {}

    void reset() noexcept {
        has_shrunk_ = false;
        last_shrink_ms_ = 0;
        consecutive_grows_ = 0;
        cliff_stable_polls_ = 0;
        cliff_relaxed_once_ = false;
        last_observed_cliff_cap_ = 0;
    }

    void note_shrink(int64_t now_ms) noexcept {
        has_shrunk_ = true;
        last_shrink_ms_ = now_ms;
        ++shrink_seq_;
        consecutive_grows_ = 0;
        cliff_stable_polls_ = 0;
        cliff_relaxed_once_ = false;
    }

    bool in_shrink_cooldown(int64_t now_ms) const noexcept {
        if (!has_shrunk_ || cfg_.shrink_cooldown_ms <= 0) return false;
        if (now_ms < last_shrink_ms_) return true;
        return detail::hyst_safe_elapsed_ms(now_ms, last_shrink_ms_) < cfg_.shrink_cooldown_ms;
    }

    size_t current_grow_step_bytes() const noexcept {
        if (has_shrunk_ && consecutive_grows_ < cfg_.ramp_grows) return cfg_.initial_grow_step_bytes;
        return cfg_.steady_grow_step_bytes;
    }

    size_t filter_grow_bytes(int64_t now_ms, size_t requested_bytes) const noexcept {
        if (requested_bytes == 0 || in_shrink_cooldown(now_ms)) return 0;
        const size_t cap = current_grow_step_bytes();
        return cap > 0 ? std::min(requested_bytes, cap) : requested_bytes;
    }

    void note_grow(int64_t /*now_ms*/, size_t grew_bytes) noexcept {
        if (grew_bytes == 0) return;
        if (has_shrunk_ && consecutive_grows_ < cfg_.ramp_grows) ++consecutive_grows_;
    }

    /// Evaluates whether a stale `wddm_cliff_cap_` can step upward or clear to 0 once raw DXGI
    /// budget has stably recovered after cooldown. Clearing to 0 additionally requires raw DXGI
    /// and CUDA free headroom so raising the unclamped WDDM shrink floor cannot immediately trip
    /// a recoil ShrinkAndFree.
    uint64_t maybe_relax_cliff_cap(int64_t now_ms, uint64_t current_cliff_cap, uint64_t raw_dxgi_budget,
                                   uint64_t raw_dxgi_usage, bool under_pressure,
                                   uint64_t cuda_free_bytes = std::numeric_limits<uint64_t>::max()) noexcept {
        if (current_cliff_cap == 0) {
            cliff_stable_polls_ = 0;
            cliff_relaxed_once_ = false;
            last_observed_cliff_cap_ = 0;
            return 0;
        }
        if (last_observed_cliff_cap_ > 0 && current_cliff_cap < last_observed_cliff_cap_) {
            // A lower cliff was freshly latched: restart stability counting from scratch.
            cliff_stable_polls_ = 0;
            cliff_relaxed_once_ = false;
        }
        last_observed_cliff_cap_ = current_cliff_cap;

        if (under_pressure || raw_dxgi_budget == 0 || raw_dxgi_usage >= raw_dxgi_budget) {
            cliff_stable_polls_ = 0;
            return current_cliff_cap;
        }
        if (has_shrunk_ && cfg_.cliff_relax_cooldown_ms > 0) {
            if (now_ms < last_shrink_ms_ ||
                detail::hyst_safe_elapsed_ms(now_ms, last_shrink_ms_) < cfg_.cliff_relax_cooldown_ms) {
                cliff_stable_polls_ = 0;
                return current_cliff_cap;
            }
        }

        const bool has_headroom =
            cliff_relaxed_once_
                ? (raw_dxgi_budget > current_cliff_cap)
                : (raw_dxgi_budget >= current_cliff_cap &&
                   (raw_dxgi_budget - current_cliff_cap) >= cfg_.cliff_relax_headroom_bytes);
        if (!has_headroom) {
            cliff_stable_polls_ = 0;
            return current_cliff_cap;
        }

        const int need_polls = std::max(1, cfg_.cliff_relax_stable_polls);
        if (cliff_stable_polls_ < need_polls) ++cliff_stable_polls_;
        if (cliff_stable_polls_ < need_polls) return current_cliff_cap;

        cliff_stable_polls_ = 0;
        const uint64_t step = cfg_.cliff_relax_step_bytes > 0 ? cfg_.cliff_relax_step_bytes : (uint64_t(512) << 20);
        const bool reaches_raw_budget =
            (raw_dxgi_budget <= current_cliff_cap) || ((raw_dxgi_budget - current_cliff_cap) <= step);
        if (reaches_raw_budget) {
            const bool can_clear_dxgi =
                raw_dxgi_budget >= raw_dxgi_usage &&
                (raw_dxgi_budget - raw_dxgi_usage) >= cfg_.cliff_clear_dxgi_headroom_bytes;
            const bool can_clear_cuda = cuda_free_bytes >= cfg_.cliff_clear_cuda_free_bytes;
            if (!can_clear_dxgi || !can_clear_cuda) {
                return current_cliff_cap;
            }
            cliff_relaxed_once_ = false;
            last_observed_cliff_cap_ = 0;
            return 0;
        }
        const uint64_t next_cap = current_cliff_cap + step;
        cliff_relaxed_once_ = true;
        last_observed_cliff_cap_ = next_cap;
        return next_cap;
    }

    bool has_shrunk() const noexcept { return has_shrunk_; }
    uint64_t shrink_seq() const noexcept { return shrink_seq_; }
    int consecutive_grows() const noexcept { return consecutive_grows_; }
    int cliff_stable_polls() const noexcept { return cliff_stable_polls_; }
    int64_t last_shrink_ms() const noexcept { return last_shrink_ms_; }

  private:
    WddmHysteresisConfig cfg_{};
    bool has_shrunk_ = false;
    int64_t last_shrink_ms_ = 0;
    uint64_t shrink_seq_ = 0;
    int consecutive_grows_ = 0;
    int cliff_stable_polls_ = 0;
    bool cliff_relaxed_once_ = false;
    uint64_t last_observed_cliff_cap_ = 0;
};

struct DemoteCacheLayout {
    int ring_rows = 0;
    int cache_blocks = 0;
    int bypass_blocks = 0;
    int resident_rows = 0;
};

/// Computes an ordered, strictly decreasing sequence of valid 32-aligned fallback block-cache layouts
/// for `Engine::demote_kv()` when mapping the full requested `kv_stage_resident_` fails under tight VRAM.
///
/// `bypass_blocks` is always preserved verbatim so single-row QSA set-collision overflow can never
/// violate the bypass trap invariant in `q4_hk_translate()`. Only `cache_blocks` steps down
/// (32-aligned, `>= min_cache_blocks`). When `mapped_kv_rows` already covers a valid reduced layout,
/// that largest zero-additional-VRAM layout is placed first.
inline std::vector<DemoteCacheLayout> plan_fallback_demote_layout(int ring_rows, int cur_cache_blocks,
                                                                  int bypass_blocks, int64_t mapped_kv_rows,
                                                                  int min_cache_blocks = 1024) {
    constexpr int kMinRingRows = 128;   // 2 * kHkSlack
    constexpr int kCacheAlign = 32;     // 32-way set associativity in q4_hk_translate()
    std::vector<DemoteCacheLayout> out;
    if (ring_rows < kMinRingRows || cur_cache_blocks < kCacheAlign || bypass_blocks < 0) return out;

    const int aligned_min_cache =
        min_cache_blocks <= kCacheAlign ? kCacheAlign : ((min_cache_blocks + kCacheAlign - 1) / kCacheAlign) * kCacheAlign;
    if (cur_cache_blocks <= aligned_min_cache) return out;

    const int64_t cur_res =
        static_cast<int64_t>(ring_rows) +
        4LL * (static_cast<int64_t>(cur_cache_blocks) + static_cast<int64_t>(bypass_blocks));
    constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());

    auto push_if_valid = [&](int cache_b, int64_t max_res_exclusive) {
        cache_b = (cache_b / kCacheAlign) * kCacheAlign;
        if (cache_b < aligned_min_cache || cache_b >= cur_cache_blocks) return;
        const int64_t res =
            static_cast<int64_t>(ring_rows) +
            4LL * (static_cast<int64_t>(cache_b) + static_cast<int64_t>(bypass_blocks));
        if (res <= ring_rows || res >= max_res_exclusive || res > kMaxInt) return;
        if (!out.empty() && out.back().resident_rows <= static_cast<int>(res)) return;
        out.push_back(DemoteCacheLayout{ring_rows, cache_b, bypass_blocks, static_cast<int>(res)});
    };

    // 1. Largest valid layout that fits within already-mapped KV rows (0 additional VRAM bytes).
    int64_t upper_res = cur_res;
    if (mapped_kv_rows > ring_rows) {
        const int64_t avail_blocks = (mapped_kv_rows - ring_rows) / 4;
        const int64_t avail_cache = avail_blocks - static_cast<int64_t>(bypass_blocks);
        if (avail_cache >= aligned_min_cache && avail_cache < cur_cache_blocks) {
            const int fit_cache = static_cast<int>((avail_cache / kCacheAlign) * kCacheAlign);
            push_if_valid(fit_cache, cur_res);
            if (!out.empty()) upper_res = out.back().resident_rows;
        }
    }

    // 2. Geometric halving step-down chain (32-aligned cache, bypass preserved verbatim).
    int c = cur_cache_blocks;
    while (c > aligned_min_cache) {
        int next_c = ((c / 2) / kCacheAlign) * kCacheAlign;
        if (next_c < aligned_min_cache) next_c = aligned_min_cache;
        if (next_c >= c) break;
        push_if_valid(next_c, upper_res);
        if (!out.empty()) upper_res = out.back().resident_rows;
        c = next_c;
    }

    // 3. Minimal safe layout at `(aligned_min_cache, bypass_blocks)`.
    push_if_valid(aligned_min_cache, upper_res);
    return out;
}

/// Decides whether `Engine::cover()` should proactively cut a staged whole-KV cache to the ring +
/// block cache before mapping more whole-KV rows. Never triggers unless growing whole-KV would
/// strictly exceed `demote_resident_rows` (so demotion genuinely saves KV rows rather than inflating
/// short-context KV) AND the shortfall beyond `avail_free_bytes` would force > 25% expert eviction.
inline bool should_proactive_demote_kv(int64_t pos, int64_t target_whole_rows, int64_t demote_resident_rows,
                                       int kv_stage_above, size_t kv_grow_more_bytes, size_t avail_free_bytes,
                                       size_t expert_cache_bytes, size_t min_free_headroom_bytes) noexcept {
    if (kv_stage_above <= 0 || pos <= 0 || pos < kv_stage_above || kv_grow_more_bytes == 0) {
        return false;
    }
    if (demote_resident_rows <= 0 || target_whole_rows <= demote_resident_rows) {
        return false;
    }
    const size_t usable_free =
        avail_free_bytes > min_free_headroom_bytes ? (avail_free_bytes - min_free_headroom_bytes) : 0;
    if (kv_grow_more_bytes <= usable_free) return false;

    const size_t shortfall = kv_grow_more_bytes - usable_free;
    // If no expert cache remains to absorb the shortfall, growing whole KV will immediately exhaust VRAM.
    if (expert_cache_bytes == 0) return true;
    // Trigger proactive demotion when growing whole KV would force evicting > 25% of the resident expert cache.
    return shortfall > (expert_cache_bytes / 4);
}

}  // namespace strata::poly
