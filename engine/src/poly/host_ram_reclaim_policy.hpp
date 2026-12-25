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

}   // namespace strata::poly
