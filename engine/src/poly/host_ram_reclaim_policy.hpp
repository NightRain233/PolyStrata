#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::poly {

namespace detail {

inline uint64_t host_ram_sat_add_u64(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return a > kMax - b ? kMax : a + b;
}

}   // namespace detail

// Bytes to request from Engine::shrink_host_ram() during mild host-RAM pressure so available RAM
// rises past recover_bytes + margin_bytes (clearing HostRamPressurePolicy::active_ hysteresis).
inline uint64_t host_ram_mild_shrink_target(uint64_t avail_bytes, uint64_t recover_bytes,
                                            uint64_t margin_bytes = uint64_t(256) << 20) noexcept {
    const uint64_t deficit = avail_bytes < recover_bytes ? (recover_bytes - avail_bytes) : 0;
    return detail::host_ram_sat_add_u64(deficit, margin_bytes);
}

// Never skip trimming reclaimable mapped cold experts due to the 5-second mild cooldown when
// available RAM is strictly below soft_floor and parked conversations would otherwise be evicted.
// In the [soft_floor, recover_bytes) hysteresis band (below_soft_floor == false), parked eviction
// is already a no-op so the 5-second mild cooldown stays active and prevents 250 ms spinning.
inline bool should_bypass_mild_cooldown_for_mapped_trim(bool trim_mapped, size_t parked_count,
                                                        bool below_soft_floor, bool empty_cooldown) noexcept {
    return trim_mapped && parked_count > 0 && below_soft_floor && !empty_cooldown;
}

// Absolute physical-RAM goal watermark for lightweight Windows mapped cold-expert reclamation
// (reclaim_mapped_cold_experts). Because VirtualUnlock only increases ullAvailPhys (never Windows
// commit ullAvailPageFile or --memory-limit-mib), callers pass an absolute target watermark
// (e.g. recover_bytes or max(recover_bytes, floor + allocation)) rather than phys_now + need:
// when physical RAM is already >= goal, reclaim returns 0 without stripping mapped experts.
inline uint64_t win_mapped_reclaim_goal_phys(uint64_t goal_bytes,
                                             uint64_t margin_bytes = uint64_t(512) << 20) noexcept {
    return goal_bytes > 0 ? detail::host_ram_sat_add_u64(goal_bytes, margin_bytes) : 0;
}

// Absolute post-reclaim physical free RAM watermark for Windows mapped cold-expert dropping inside
// Engine::shrink_host_ram(). Derived strictly from host_min_free_bytes (never phys_now + need) so
// commit-bound or --memory-limit-mib pressure skips VirtualUnlock whenever physical RAM already
// meets the watermark. SIZE_MAX requests an unconditional emergency drop (UINT64_MAX).
inline uint64_t win_reclaim_desired_phys_free(uint64_t host_min_free_bytes, size_t target_bytes,
                                              size_t already_freed = 0,
                                              uint64_t max_above_floor_bytes = uint64_t(512) << 20) noexcept {
    if (target_bytes == std::numeric_limits<size_t>::max()) {
        return std::numeric_limits<uint64_t>::max();
    }
    if (host_min_free_bytes == 0) return 0;
    const uint64_t need =
        target_bytes > already_freed ? static_cast<uint64_t>(target_bytes - already_freed) : 0;
    const uint64_t above_floor = std::min<uint64_t>(need, max_above_floor_bytes);
    return detail::host_ram_sat_add_u64(host_min_free_bytes, above_floor);
}

// Physical-RAM floor below which Windows background map_pages() / read_cached() stops warming
// mapped cold experts so background page faults do not push the host below host_min_free_bytes.
inline uint64_t win_map_pages_stop_phys_floor(uint64_t host_min_free_bytes,
                                              uint64_t headroom_bytes = uint64_t(1) << 30) noexcept {
    return host_min_free_bytes > 0 ? detail::host_ram_sat_add_u64(host_min_free_bytes, headroom_bytes) : 0;
}

// Physical-RAM floor above which Windows per-layer win_release_cold_layer_pages() skips stream
// synchronization and cold-page dropping because sufficient physical headroom already exists.
inline uint64_t win_release_cold_keep_floor(uint64_t host_min_free_bytes,
                                            uint64_t headroom_bytes = uint64_t(1) << 30) noexcept {
    return host_min_free_bytes > 0 ? detail::host_ram_sat_add_u64(host_min_free_bytes, headroom_bytes)
                                   : (uint64_t(4) << 30);
}

// Bytes of VRAM-cached expert pages to subtract from Windows auto-RAM budget sizing.
// When win_low_ram_policy is active with tier_win_mirror_off and no explicit STRATA_POLY_MIRROR=1
// (or when win_direct / bulk_pin_mirror is active), fill_expert_cache() did not populate a working-set
// copy that Windows moved to standby, so cached_file_bytes must not be subtracted from avail.
// Off win_low_ram_policy, preserves the exact baseline `(win_direct || bulk_pin_asked) ? 0 : cached_file_bytes`.
inline size_t win_auto_ram_budget_held_bytes(bool win_direct, bool bulk_pin_asked,
                                             bool win_low_ram_policy, bool tier_win_mirror_off,
                                             bool mirror_explicit_on,
                                             size_t cached_file_bytes) noexcept {
    return (win_direct || bulk_pin_asked ||
            (win_low_ram_policy && tier_win_mirror_off && !mirror_explicit_on))
               ? size_t(0)
               : cached_file_bytes;
}

// Decide whether CUDA token-aggregated Window-Outer prefill should release unkept (!kept_[x]) cold
// pages after window `wi` of `n_wins`. When `win_low_ram_policy` is active and physical RAM is tight
// (avail < win_release_cold_keep_floor), release on every window so avail_phys does not collapse across
// multi-window prefills; otherwise preserve the zero-overhead last-window-only check (wi + 1 == n_wins)
// and skip when ring_stage > 0 with >= max(4 GiB, sat 2 * host_min_free_bytes) available.
inline bool should_cuda_agg_win_release_cold_layer(int wi, int n_wins, bool win_layer_release,
                                                   int ring_stage, uint64_t avail_phys_bytes,
                                                   uint64_t host_min_free_bytes,
                                                   bool win_low_ram_policy = false) noexcept {
    if (!win_layer_release || n_wins <= 0 || wi < 0 || wi >= n_wins) return false;
    if (win_low_ram_policy) {
        const uint64_t tight_floor = win_release_cold_keep_floor(host_min_free_bytes);
        if (avail_phys_bytes > 0 && avail_phys_bytes < tight_floor) return true;
    }
    if (wi + 1 != n_wins) return false;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t min_free_2x = host_min_free_bytes <= (kMax / 2u) ? (host_min_free_bytes * 2u) : kMax;
    const uint64_t keep_floor = std::max<uint64_t>(uint64_t(4) << 30, min_free_2x);
    return !(ring_stage > 0 && avail_phys_bytes >= keep_floor);
}

// Target physical-RAM watermark for Windows emergency hot-expert trim inside Engine::trim_soft_budget()
// when hot_target_free == UINT64_MAX. Returns UINT64_MAX (unconditional full hot trim) when
// !win_low_ram_policy, host_min_free_bytes is unset/max, or post-cold available RAM is unknown;
// otherwise returns win_mapped_reclaim_goal_phys(host_min_free_bytes) (floor + 512 MiB) so hot (kept_)
// experts remain intact whenever dropping cold (!kept_) experts already satisfied the watermark.
inline uint64_t win_soft_budget_emergency_hot_goal(uint64_t host_min_free_bytes,
                                                   uint64_t post_cold_avail_bytes,
                                                   bool win_low_ram_policy = false) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    if (!win_low_ram_policy || host_min_free_bytes == 0 || host_min_free_bytes == kMax ||
        post_cold_avail_bytes == 0) {
        return kMax;
    }
    return win_mapped_reclaim_goal_phys(host_min_free_bytes);
}

// True iff Windows win_release_cold_layer_pages() must synchronously drain GPU/DMA streams
// before releasing unkept cold mapped pages. Under `win_low_ram_policy`, during Engine::read()
// (layer_major_read == true, after settle_swaps()) with no pinned host mirror
// (mirror_empty && bulk_pin_empty), Engine::stage() copies mapped cold experts on the CPU into
// pinned h_stage_ before cudaMemcpyAsync, so no GPU stream reads MapViewOfFile memory directly.
// Off `win_low_ram_policy`, always drains streams (100% byte-identical to baseline).
constexpr bool win_release_cold_needs_stream_sync(bool layer_major_read, bool mirror_empty,
                                                  bool bulk_pin_empty,
                                                  bool win_low_ram_policy = false) noexcept {
    return !(win_low_ram_policy && layer_major_read && mirror_empty && bulk_pin_empty);
}

// True iff Windows auto ram_experts_mib sizing targets read-only soft_mmap_ (which consumes
// physical working set only, zero pagefile commit) under `win_low_ram_policy` when no mirror,
// bulk pin, expert locking, or uncached/cold pool is active.
constexpr bool win_auto_ram_budget_use_phys_avail(bool win_low_ram_policy, bool win_direct,
                                                  bool mirror_explicit_on, bool bulk_pin_asked,
                                                  bool lock_experts, bool pool_uncached,
                                                  bool cold_pool_requested) noexcept {
    return win_low_ram_policy && !win_direct && !mirror_explicit_on && !bulk_pin_asked &&
           !lock_experts && !pool_uncached && !cold_pool_requested;
}

// Headroom held back when auto-sizing ram_experts_mib: 2 GiB base on low-RAM soft_mmap_
// (vs 4 GiB default elsewhere), floored by host_min_free_bytes.
constexpr size_t win_auto_ram_budget_headroom(bool use_low_ram_soft_mmap,
                                              uint64_t host_min_free_bytes) noexcept {
    const size_t base = use_low_ram_soft_mmap ? (size_t(2) << 30) : (size_t(4) << 30);
    const size_t floor_sz = host_min_free_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())
                                ? std::numeric_limits<size_t>::max()
                                : static_cast<size_t>(host_min_free_bytes);
    return base > floor_sz ? base : floor_sz;
}

// Default --conversation-cache-min-free-mib on Windows CUDA when STRATA_CUDA_WIN8G_LOW_RAM=1,
// STRATA_CUDA_AUTOTUNE is active, and host RAM is >= 12 GiB (2048 MiB vs 2560 MiB baseline).
constexpr long long cuda_win8g_low_ram_default_min_free_mib(bool autotune, bool low_ram_opt_in,
                                                            uint64_t host_ram_bytes,
                                                            long long baseline_mib = 2560) noexcept {
    return (autotune && low_ram_opt_in && host_ram_bytes >= (uint64_t(12) << 30)) ? 2048 : baseline_mib;
}

}   // namespace strata::poly
