#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace strata::poly {

// Pure balanced Metal budget arithmetic shared by Engine (on Metal) and host-only C++ tests (all platforms).
constexpr size_t kMetalHostReserveBytes = size_t(4) << 30;
constexpr uint64_t kMetalSmallRamThresholdBytes = uint64_t(24) << 30;
constexpr uint64_t kMetal16GbThresholdBytes = uint64_t(16) << 30;
inline constexpr uint64_t kMetal16GbTierMaxBytes = uint64_t(18) << 30;
constexpr size_t kMetal16GbHostReserveBytes = size_t(1536) << 20;
constexpr size_t kMetalSmallInitCushionBytes = size_t(128) << 20;
constexpr size_t kMetalGrowthMarginBytes = size_t(512) << 20;
constexpr size_t kMetalGrowHeadroomBytes = size_t(512) << 20;
constexpr size_t kMetalMaxGrowStepBytes = size_t(1024) << 20;
constexpr size_t kMetalRefillCushionBytes = size_t(256) << 20;
constexpr size_t kMetalFastGrowthDeltaBytes = size_t(1024) << 20;
constexpr size_t kMetalShrinkHysteresisBytes = size_t(512) << 20;
constexpr uint64_t kMetalGrowShrinkCooldownMs = 45000;
constexpr uint64_t kMetalSwapPressureBytes = uint64_t(2) << 30;
constexpr uint64_t kMetalSevereSwapBytes = uint64_t(4) << 30;
constexpr uint64_t kMetalCalmSwapCeilingBytes = uint64_t(13) << 29;   // 6.5 GiB
constexpr uint64_t kMetalCalmSwapMaxTrimBytes = uint64_t(768) << 20;
constexpr uint64_t kMetalSwapJumpBytes = uint64_t(32) << 20;
constexpr uint64_t kMetalSwapCreepBytes = uint64_t(128) << 20;
constexpr uint64_t kMetalSwapThrashBytes = uint64_t(128) << 20;
constexpr uint64_t kMetalNormalPressureSwapCeilingBytes = uint64_t(12) << 30;
constexpr uint64_t kMetalNormalCalmSwapMaxTrimBytes = uint64_t(1024) << 20;     // 1 GiB gentle trim in [6.5, 12) GiB under non-critical pressure
constexpr uint64_t kMetalPressureCriticalMinTrimBytes = uint64_t(1024) << 20;   // 1 GiB min trim under XNU CRITICAL pressure
constexpr uint64_t kMetalElastic16GbCapPct = 55;                             // 55% of 16 GiB = 9,011 MiB (8.80 GiB)
constexpr size_t kMetalElastic16GbMaxFootprintBytes = size_t(9216) << 20;    // 9.00 GiB hard cap for <= 16 GiB tier
constexpr uint64_t kMetalElasticMildSwapTrimBytes = uint64_t(768) << 20;     // 768 MiB smooth trim on active swapout > 32 MiB
constexpr uint64_t kMetalElasticGrowMaxCompPct = 35;                         // 35% compressor ceiling to pause elastic regrowth
constexpr uint32_t kMetalVmPressureNormal = 1;
constexpr uint32_t kMetalVmPressureWarn = 2;
constexpr uint32_t kMetalVmPressureCritical = 4;
constexpr size_t kMetalEndReadMinFreedBytes = size_t(64) << 20;
constexpr size_t kMetalEndReadMinGrowBytes = size_t(32) << 20;
constexpr size_t kMetalEndReadMinShrunkBytes = size_t(64) << 20;
constexpr size_t kMetalEndReadSwapReclaimMinFreedBytes = size_t(512) << 20;
constexpr size_t kMetalEndReadSwapReclaimMinReturnBytes = size_t(256) << 20;

// On 16 GiB Macs with a ~7 GiB Metal working set, XNU routinely reports WARN (2) as normal steady-state
// immediately after model load; only CRITICAL (4) (or active swapout/wired/compressor growth) is an emergency.
constexpr bool metal_pressure_is_non_critical(uint32_t pressure_level) noexcept {
    return pressure_level == kMetalVmPressureNormal || pressure_level == kMetalVmPressureWarn;
}

constexpr uint64_t metal_calm_swap_ceiling(uint32_t pressure_level) noexcept {
    if (pressure_level >= kMetalVmPressureCritical) return 0;
    if (metal_pressure_is_non_critical(pressure_level)) return kMetalNormalPressureSwapCeilingBytes;
    return kMetalCalmSwapCeilingBytes;
}

constexpr uint32_t metal_effective_pressure(uint32_t pressure_level, bool valid) noexcept {
    if (pressure_level >= kMetalVmPressureCritical) return pressure_level;
    return valid ? pressure_level : 0u;
}

constexpr bool metal_elastic_compressor_exceeds_grow_limit(uint64_t compressor_bytes,
                                                           uint64_t total_ram_bytes) noexcept {
    if (total_ram_bytes == 0) return false;
    const uint64_t comp_grow_limit =
        (total_ram_bytes / 100) * kMetalElasticGrowMaxCompPct +
        ((total_ram_bytes % 100) * kMetalElasticGrowMaxCompPct) / 100;
    return compressor_bytes > comp_grow_limit;
}

constexpr bool metal_vm_wired_or_comp_exceeds_limit(uint64_t wired_bytes,
                                                    uint64_t compressor_bytes,
                                                    uint64_t total_ram_bytes) noexcept {
    if (total_ram_bytes == 0) return false;
    const uint64_t wired_limit = (total_ram_bytes / 100) * 55 + ((total_ram_bytes % 100) * 55) / 100;
    const uint64_t pressure_limit = (total_ram_bytes / 100) * 65 + ((total_ram_bytes % 100) * 65) / 100;
    const uint64_t pinned_or_compressed =
        wired_bytes > UINT64_MAX - compressor_bytes ? UINT64_MAX : wired_bytes + compressor_bytes;
    return wired_bytes > wired_limit || pinned_or_compressed > pressure_limit;
}

struct MetalVmSample {
    uint64_t wired_bytes = 0;
    uint64_t compressor_bytes = 0;
    uint64_t reclaimable_bytes = 0;
    uint64_t swap_used_bytes = 0;
    bool valid = false;
    uint32_t pressure_level = 0;   // macOS kern.memorystatus_vm_pressure_level: 0=unknown, 1=normal, 2=warn, 4=critical
    uint64_t swapout_bytes = 0;    // cumulative vm_statistics64.swapouts * page_size
};

struct MetalPendingFreeSnapshot {
    size_t freed_bytes = 0;            // wired Metal GPU buffers freed (e.g. expert cache slabs)
    std::optional<uint64_t> pre_file_backed;
    MetalVmSample pre_vm{};
    size_t pageable_freed_bytes = 0;   // pageable host heap freed (e.g. Conversations delete[]); never lowers wired_bytes

    bool has_pending() const noexcept { return freed_bytes > 0 || pageable_freed_bytes > 0; }
};

// Compose a newly reclaimed free snapshot with any already-active pending-free snapshot:
// when an outer snapshot is already active, preserve its pre-free baseline and saturating-add
// wired and pageable freed bytes independently; otherwise install the fresh snapshot.
inline MetalPendingFreeSnapshot metal_compose_pending_free_snapshot(
    const MetalPendingFreeSnapshot& existing,
    size_t wired_freed_bytes,
    size_t pageable_freed_bytes,
    std::optional<uint64_t> pre_file_backed,
    const MetalVmSample& pre_vm) noexcept {
    if (wired_freed_bytes == 0 && pageable_freed_bytes == 0) return existing;
    const auto sat_add = [](size_t a, size_t b) noexcept {
        return a > SIZE_MAX - b ? SIZE_MAX : a + b;
    };
    if (existing.has_pending()) {
        MetalPendingFreeSnapshot merged = existing;
        merged.freed_bytes = sat_add(merged.freed_bytes, wired_freed_bytes);
        merged.pageable_freed_bytes = sat_add(merged.pageable_freed_bytes, pageable_freed_bytes);
        return merged;
    }
    return MetalPendingFreeSnapshot{wired_freed_bytes, pre_file_backed, pre_vm, pageable_freed_bytes};
}

struct MetalKvGrowthReclaimPlan {
    size_t host_cache_target = 0;      // bytes to request from external host cache (Conversations)
    size_t metal_or_cap_need = 0;      // max(vram_need, cap_need) before host-cache phys_footprint reduction
    size_t engine_scratch_target = 0;  // total shortfall = max(avail_need, vram_need, cap_need)
    size_t avail_need = 0;
    size_t vram_need = 0;
    size_t cap_need = 0;
    size_t cap_host_credit = 0;        // min(cap_need, cap_reclaimable_host_bytes) reducible via Conversations heap

    size_t scratch_target_after_host_cache(size_t host_cache_freed) const noexcept {
        const size_t rem_avail = avail_need > host_cache_freed ? avail_need - host_cache_freed : 0;
        const size_t cap_reduced = std::min(host_cache_freed, cap_host_credit);
        const size_t rem_cap = cap_need - cap_reduced;
        return std::max({rem_avail, vram_need, rem_cap});
    }
};

// Compute exact reclaim targets when balanced Metal KV growth needs `peak` bytes.
// Unlike `peak - clamped_room`, this preserves any shortfall where `*avail_opt < host_reserve`
// (which `metal_host_headroom()` clamps to 0), and keeps Metal-only `vram_need` and engine-tracked
// `cap_need` out of `host_cache_target` so external conversations are not evicted when only Metal
// VRAM or engine buffers are short. Under STRATA_METAL_ELASTIC_UMA=1, `cap_reclaimable_host_bytes`
// carries `ri_phys_footprint - (metal_allocated + host_own)` (e.g. in-process Conversations C++ heap
// counted against `cap_room`), allowing up to `min(cap_need, cap_reclaimable_host_bytes)` to be
// reclaimed from Conversations before shrinking engine scratch or throwing KvFull.
inline MetalKvGrowthReclaimPlan metal_kv_growth_reclaim_plan(
    size_t peak,
    size_t vram_room,
    std::optional<uint64_t> avail_opt,
    size_t host_reserve,
    size_t cap_room,
    size_t cap_reclaimable_host_bytes = 0) noexcept {
    const size_t vram_need = peak > vram_room ? peak - vram_room : 0;
    size_t avail_need = 0;
    if (avail_opt) {
        const uint64_t want_avail =
            uint64_t(host_reserve) > UINT64_MAX - uint64_t(peak)
                ? UINT64_MAX
                : uint64_t(host_reserve) + uint64_t(peak);
        if (*avail_opt < want_avail) {
            const uint64_t diff = want_avail - *avail_opt;
            avail_need = diff > uint64_t(SIZE_MAX) ? SIZE_MAX : size_t(diff);
        }
    }
    const size_t cap_need = peak > cap_room ? peak - cap_room : 0;
    const size_t cap_host_credit = std::min(cap_need, cap_reclaimable_host_bytes);
    const size_t host_cache_target = std::max(avail_need, cap_host_credit);
    const size_t metal_or_cap_need = std::max(vram_need, cap_need);
    const size_t engine_scratch_target = std::max(avail_need, metal_or_cap_need);
    return {host_cache_target, metal_or_cap_need, engine_scratch_target,
            avail_need, vram_need, cap_need, cap_host_credit};
}

inline size_t metal_external_reserve_bytes_calc(int vram_reserve_mib, int asked_reserve_mib) noexcept {
    const int base_mib = asked_reserve_mib >= 0 ? std::max(asked_reserve_mib, 256) : 256;
    if (vram_reserve_mib <= base_mib) return 0;
    const uint64_t delta_mib = uint64_t(vram_reserve_mib) - uint64_t(base_mib);
    if (delta_mib > (uint64_t(SIZE_MAX) >> 20)) return SIZE_MAX;
    return size_t(delta_mib) << 20;
}

inline bool metal_elastic_vision_skip_cushion_calc(size_t old_ext,
                                                   size_t new_ext,
                                                   bool is_small_ram_tier,
                                                   bool vision_return,
                                                   bool vm_valid,
                                                   uint32_t pressure_level,
                                                   uint64_t swap_used_bytes,
                                                   bool elastic_uma = false,
                                                   bool swap_growing = false,
                                                   uint64_t compressor_bytes = 0,
                                                   uint64_t total_ram_bytes = 0) noexcept {
    if (elastic_uma) {
        // Under STRATA_METAL_ELASTIC_UMA=1, <= 16 GiB already targets the 55% / 9.00 GiB ceiling
        // (kMetalElastic16GbMaxFootprintBytes), so vision_return MUST NOT skip kMetalRefillCushionBytes;
        // 0-cushion refill parks right on the ceiling and risks overshooting on the next prefill allocation.
        (void) old_ext;
        (void) new_ext;
        (void) is_small_ram_tier;
        (void) vision_return;
        (void) vm_valid;
        (void) pressure_level;
        (void) swap_used_bytes;
        (void) swap_growing;
        (void) compressor_bytes;
        (void) total_ram_bytes;
        return false;
    }
    return vision_return && is_small_ram_tier && old_ext > new_ext && vm_valid &&
           metal_pressure_is_non_critical(pressure_level) &&
           swap_used_bytes < metal_calm_swap_ceiling(pressure_level);
}

// Whether vision_return may credit lagging post-exit wired bytes from the exiting vision child.
// When elastic_uma == false, preserves the exact legacy <= 24 GiB + non-critical + static-swap gate.
// When elastic_uma == true, applies across all RAM tiers (including 64 GiB+), decouples static
// historical swap_used_bytes, and deliberately decouples lagging-wired credit (allowed under non-critical
// pressure NORMAL/WARN and !swap_growing, even when compressor > 35%) from the stricter Grow-pause guard
// in metal_evaluate_resize_cache_action_calc() (which still pauses growth on WARN or comp > 35%) so
// stale post-vision wired pages cannot falsely trip the 65% wired+comp fallback and trigger spurious Shrink.
inline bool metal_elastic_vision_return_allowed_calc(size_t old_ext,
                                                     size_t new_ext,
                                                     bool is_small_ram_tier,
                                                     bool vision_return,
                                                     bool vm_valid,
                                                     uint32_t pressure_level,
                                                     uint64_t swap_used_bytes,
                                                     bool elastic_uma = false,
                                                     bool swap_growing = false,
                                                     uint64_t compressor_bytes = 0,
                                                     uint64_t total_ram_bytes = 0) noexcept {
    (void) compressor_bytes;
    (void) total_ram_bytes;
    if (!vision_return || old_ext <= new_ext || !vm_valid) return false;
    if (elastic_uma) {
        return metal_pressure_is_non_critical(pressure_level) && !swap_growing;
    }
    return is_small_ram_tier && metal_pressure_is_non_critical(pressure_level) &&
           swap_used_bytes < metal_calm_swap_ceiling(pressure_level);
}

inline size_t metal_elastic_vision_return_bytes_calc(size_t old_ext,
                                                     size_t new_ext,
                                                     bool is_small_ram_tier,
                                                     bool vision_return,
                                                     bool vm_valid,
                                                     uint32_t pressure_level,
                                                     uint64_t swap_used_bytes,
                                                     bool has_pre_vision_vm,
                                                     uint64_t pre_vision_wired_bytes,
                                                     uint64_t post_exit_wired_bytes,
                                                     bool elastic_uma = false,
                                                     bool swap_growing = false,
                                                     uint64_t compressor_bytes = 0,
                                                     uint64_t total_ram_bytes = 0) noexcept {
    if (!metal_elastic_vision_return_allowed_calc(
            old_ext, new_ext, is_small_ram_tier, vision_return, vm_valid, pressure_level,
            swap_used_bytes, elastic_uma, swap_growing, compressor_bytes, total_ram_bytes)) {
        return 0;
    }
    if (!has_pre_vision_vm || post_exit_wired_bytes <= pre_vision_wired_bytes) return 0;
    const uint64_t wired_delta = post_exit_wired_bytes - pre_vision_wired_bytes;
    const size_t max_return = old_ext - new_ext;
    return wired_delta < uint64_t(max_return) ? size_t(wired_delta) : max_return;
}

inline size_t metal_apply_refill_cushion_calc(size_t target,
                                              size_t held,
                                              size_t cache_limit,
                                              bool force_refill_cushion,
                                              bool skip_refill_cushion) noexcept {
    if (cache_limit != SIZE_MAX) return std::min(target, cache_limit);
    if (!skip_refill_cushion && target > held && (target > (size_t(512) << 20) || force_refill_cushion)) {
        return std::max(held, target > kMetalRefillCushionBytes ? target - kMetalRefillCushionBytes : size_t(0));
    }
    return target;
}

inline size_t metal_effective_small_cap_calc(size_t small_cap, size_t external_reserve_bytes) noexcept {
    if (small_cap == SIZE_MAX) return SIZE_MAX;
    return small_cap > external_reserve_bytes ? small_cap - external_reserve_bytes : 0;
}

// System-wide host availability already deducts any running external GPU process (such as strata-vision).
// On <= 24 GiB Macs (small_cap != SIZE_MAX), eff_small_cap = small_cap - ext already enforces the exact
// process-local reduction both before and after the external process starts; adding ext to host_reserve
// would double-deduct the external process on system-wide host availability and trigger shrink/grow thrashing.
// On > 24 GiB Macs (small_cap == SIZE_MAX), add ext to host_reserve only during pre-launch sizing
// (!for_runtime_mind), and keep base_host_reserve during runtime metal_mind_memory() once the external
// process is resident in system RAM.
inline size_t metal_effective_host_reserve_calc(size_t base_host_reserve,
                                                size_t external_reserve_bytes,
                                                size_t small_cap,
                                                bool for_runtime_mind) noexcept {
    if (small_cap != SIZE_MAX || for_runtime_mind) return base_host_reserve;
    return base_host_reserve > SIZE_MAX - external_reserve_bytes ? SIZE_MAX
                                                                 : base_host_reserve + external_reserve_bytes;
}

inline size_t metal_host_reserve_for_ram_calc(uint64_t total_ram) noexcept {
    if (total_ram == 0 || total_ram > kMetalSmallRamThresholdBytes) return kMetalHostReserveBytes;
    if (total_ram <= kMetal16GbThresholdBytes) return kMetal16GbHostReserveBytes;
    return std::clamp<size_t>(size_t(total_ram / 8), kMetal16GbHostReserveBytes, kMetalHostReserveBytes);
}

inline std::optional<uint64_t> metal_small_ram_avail_from_vm_calc(
    std::optional<uint64_t> file_backed_avail,
    uint64_t total_ram,
    uint64_t wired_bytes,
    uint64_t reclaimable_bytes,
    uint64_t compressor_bytes = 0,
    uint64_t swap_used_bytes = 0,
    uint32_t pressure_level = 0,
    bool elastic_uma = false) noexcept {
    if (!file_backed_avail || total_ram == 0) return file_backed_avail;
    // Hard OOM / swap-thrash / external-GPU-pressure guard: XNU CRITICAL memory pressure (4),
    // wired alone > 55% (unpageable kernel/GPU pressure), wired + compressor > 65% (macOS routinely holds
    // 35-55% in idle compressed pages on 16 GiB dev Macs), or (when !elastic_uma) swap >= pressure-aware calm ceiling
    // (12 GiB under non-critical XNU NORMAL/WARN pressure, 6.5 GiB when pressure level is unknown) falls back strictly
    // to conservative file-backed availability; below that, `non_pinned` already deducts every wired and compressed byte.
    const uint64_t pinned_or_compressed =
        wired_bytes > UINT64_MAX - compressor_bytes ? UINT64_MAX : wired_bytes + compressor_bytes;
    const bool swap_blocked = !elastic_uma && swap_used_bytes >= metal_calm_swap_ceiling(pressure_level);
    if (pressure_level >= kMetalVmPressureCritical ||
        metal_vm_wired_or_comp_exceeds_limit(wired_bytes, compressor_bytes, total_ram) || swap_blocked)
        return file_backed_avail;
    const uint64_t non_pinned = total_ram > pinned_or_compressed ? total_ram - pinned_or_compressed : 0;
    const uint64_t reclaim = std::min(reclaimable_bytes, non_pinned);
    return std::min(non_pinned, std::max(*file_backed_avail, reclaim));
}

// Opt-in elastic UMA host availability applicable to all RAM tiers (16G, 24G, and 64G+) when
// memory_limit_bytes() == 0: decouples static historical swap_used_bytes while preserving CRITICAL,
// wired > 55%, and wired + compressor > 65% fallbacks to file-backed availability.
inline std::optional<uint64_t> metal_elastic_host_avail_from_vm_calc(
    std::optional<uint64_t> file_backed_avail,
    uint64_t total_ram,
    uint64_t wired_bytes,
    uint64_t reclaimable_bytes,
    uint64_t compressor_bytes = 0,
    uint64_t swap_used_bytes = 0,
    uint32_t pressure_level = 0) noexcept {
    return metal_small_ram_avail_from_vm_calc(
        file_backed_avail, total_ram, wired_bytes, reclaimable_bytes,
        compressor_bytes, swap_used_bytes, pressure_level, /*elastic_uma=*/true);
}

inline size_t metal_small_ram_cap_for_calc(uint64_t total_ram, uint64_t swap_used_bytes,
                                           bool swap_growing = false, uint32_t pressure_level = 0,
                                           bool severe_swap_thrash = false,
                                           bool elastic_uma = false) noexcept {
    if (total_ram == 0 || total_ram > kMetalSmallRamThresholdBytes) return SIZE_MAX;
    const size_t floor = size_t((total_ram / 100) * 30 + ((total_ram % 100) * 30) / 100);
    if (elastic_uma) {
        // <= 16 GiB uses the calibrated 55% footprint ceiling clamped at 9.00 GiB;
        // 18..24 GiB stays at conservative 48% until calibrated on hardware while still decoupling static swap.
        const size_t base =
            total_ram <= kMetal16GbThresholdBytes
                ? std::min(size_t((total_ram / 100) * kMetalElastic16GbCapPct +
                                  ((total_ram % 100) * kMetalElastic16GbCapPct) / 100),
                           kMetalElastic16GbMaxFootprintBytes)
                : size_t((total_ram / 100) * 48 + ((total_ram % 100) * 48) / 100);
        uint64_t trim = 0;
        if (pressure_level >= kMetalVmPressureCritical) {
            trim = (swap_growing || severe_swap_thrash) ? (uint64_t(2) << 30)
                                                        : kMetalPressureCriticalMinTrimBytes;
        } else if (swap_growing || severe_swap_thrash) {
            trim = severe_swap_thrash ? (uint64_t(2) << 30) : kMetalElasticMildSwapTrimBytes;
        } else {
            return base;
        }
        const size_t trimmed = base > (size_t) trim ? base - (size_t) trim : 0;
        return std::max(floor, trimmed);
    }
    const size_t base = size_t((total_ram / 100) * 48 + ((total_ram % 100) * 48) / 100);
    // Under XNU CRITICAL pressure (4), immediately trim >= 1 GiB (up to 2 GiB with high swap).
    // Calm static desktop swap in [4, 6.5) GiB trims gently by up to 768 MiB; in [6.5, 12) GiB under non-critical
    // XNU NORMAL/WARN pressure trims gently by 1 GiB so <= 24 GiB Macs with idle background swap retain VRAM experts.
    // Mild swap_growing below the calm ceiling applies a smooth bounded trim (<= 1 GiB) instead of a 2 GiB cliff;
    // severe swap thrashing (> 128 MiB swapout jump) or swap at/above the calm ceiling keeps the full 1..2 GiB trim.
    uint64_t trim = 0;
    const uint64_t calm_ceiling = metal_calm_swap_ceiling(pressure_level);
    if (pressure_level >= kMetalVmPressureCritical) {
        const uint64_t swap_trim = swap_used_bytes > (uint64_t(3) << 30)
                                       ? std::min<uint64_t>(swap_used_bytes - (uint64_t(3) << 30), uint64_t(2) << 30)
                                       : 0;
        trim = std::max(kMetalPressureCriticalMinTrimBytes, swap_trim);
    } else if (swap_used_bytes < kMetalSevereSwapBytes) {
        return base;
    } else if (swap_used_bytes >= calm_ceiling || (swap_growing && severe_swap_thrash)) {
        trim = std::min<uint64_t>(swap_used_bytes - (uint64_t(3) << 30), uint64_t(2) << 30);
    } else {
        const uint64_t calm_trim =
            swap_used_bytes < kMetalCalmSwapCeilingBytes
                ? std::min<uint64_t>((swap_used_bytes - kMetalSevereSwapBytes) / 2, kMetalCalmSwapMaxTrimBytes)
                : kMetalNormalCalmSwapMaxTrimBytes;
        if (!swap_growing) {
            trim = calm_trim;
        } else {
            const uint64_t prop =
                swap_used_bytes > (uint64_t(3) << 30) ? (swap_used_bytes - (uint64_t(3) << 30)) / 2
                                                      : (uint64_t(512) << 20);
            trim = std::min<uint64_t>(std::max<uint64_t>(calm_trim + (uint64_t(256) << 20), prop),
                                      uint64_t(1024) << 20);
        }
    }
    const size_t trimmed = base > (size_t) trim ? base - (size_t) trim : 0;
    return std::max(floor, trimmed);
}

inline bool metal_swap_is_growing_calc(const MetalVmSample& vm,
                                       uint64_t prev_swap_bytes,
                                       uint64_t low_swap_bytes, uint64_t prev_swapout_bytes = UINT64_MAX,
                                       bool elastic_uma = false) noexcept {
    if (!vm.valid) return false;
    const bool thrashing = prev_swapout_bytes != UINT64_MAX && vm.swapout_bytes > prev_swapout_bytes &&
                           (vm.swapout_bytes - prev_swapout_bytes) > kMetalSwapJumpBytes;
    if (elastic_uma) return thrashing;
    bool jumped = false;
    bool crept = false;
    if (prev_swap_bytes != UINT64_MAX && vm.swap_used_bytes >= kMetalSwapPressureBytes) {
        jumped = vm.swap_used_bytes > prev_swap_bytes &&
                 (vm.swap_used_bytes - prev_swap_bytes) > kMetalSwapJumpBytes;
        crept = low_swap_bytes != UINT64_MAX && vm.swap_used_bytes > low_swap_bytes &&
                (vm.swap_used_bytes - low_swap_bytes) > kMetalSwapCreepBytes;
    }
    return jumped || crept || thrashing;
}

struct MetalSwapActivity {
    bool swap_growing = false;
    bool severe_swap_thrash = false;
};

// Shared swapout jump / creep / thrash classifier used by metal_mind_memory(),
// Engine::metal_small_ram_cap() (under elastic_uma), and Engine::resize_card_cache() (under elastic_uma)
// so cap trimming and growth pausing observe identical active swapout state.
inline MetalSwapActivity metal_swap_activity_calc(const MetalVmSample& vm,
                                                  uint64_t prev_swap_bytes,
                                                  uint64_t low_swap_bytes,
                                                  uint64_t prev_swapout_bytes,
                                                  uint64_t swapout_window_base_bytes,
                                                  bool elastic_uma) noexcept {
    const uint32_t eff_pressure = metal_effective_pressure(vm.pressure_level, vm.valid);
    const bool swapout_creep =
        elastic_uma && vm.valid && swapout_window_base_bytes != UINT64_MAX &&
        vm.swapout_bytes > swapout_window_base_bytes &&
        (vm.swapout_bytes - swapout_window_base_bytes) > kMetalSwapCreepBytes;
    const bool swap_growing =
        metal_swap_is_growing_calc(vm, prev_swap_bytes, low_swap_bytes, prev_swapout_bytes, elastic_uma) ||
        swapout_creep;
    const bool swapout_jump_severe =
        vm.valid && prev_swapout_bytes != UINT64_MAX && vm.swapout_bytes > prev_swapout_bytes &&
        (vm.swapout_bytes - prev_swapout_bytes) > kMetalSwapThrashBytes;
    const bool swapout_window_severe =
        vm.valid && swapout_window_base_bytes != UINT64_MAX && vm.swapout_bytes > swapout_window_base_bytes &&
        (vm.swapout_bytes - swapout_window_base_bytes) > 2 * kMetalSwapThrashBytes;
    const bool severe_swap_thrash =
        swapout_jump_severe || swapout_window_severe ||
        (!elastic_uma && vm.swap_used_bytes >= metal_calm_swap_ceiling(eff_pressure));
    return {swap_growing, severe_swap_thrash};
}

inline bool metal_swapout_calm_for_rebaseline_calc(bool elastic_uma,
                                                    uint64_t cur_swapout_bytes,
                                                    uint64_t prev_swapout_bytes,
                                                    uint64_t cur_swap_used_bytes,
                                                    uint64_t prev_swap_used_bytes) noexcept {
    const bool swapout_calm =
        prev_swapout_bytes == UINT64_MAX || cur_swapout_bytes <= prev_swapout_bytes ||
        (!elastic_uma && (cur_swapout_bytes - prev_swapout_bytes) <= kMetalSwapJumpBytes);
    const bool swap_calm =
        elastic_uma || (prev_swap_used_bytes != UINT64_MAX && cur_swap_used_bytes <= prev_swap_used_bytes);
    return swap_calm && swapout_calm;
}

struct MetalUnreclaimedFree {
    uint64_t wired_bytes = 0;
    uint64_t pageable_bytes = 0;

    uint64_t total_bytes() const noexcept {
        return wired_bytes > UINT64_MAX - pageable_bytes ? UINT64_MAX : wired_bytes + pageable_bytes;
    }
};

// Compute how much of just-freed wired GPU slabs and/or pageable host heap XNU has not yet reflected
// in host_statistics64 / available_host_bytes. Wired frees reconcile against file-backed, reclaimable,
// and wired drops; pageable frees reconcile only against leftover file-backed / reclaimable gains and
// are tracked separately so they never lower effective wired_bytes.
inline MetalUnreclaimedFree metal_unreclaimed_free_split_calc(const MetalPendingFreeSnapshot& pending,
                                                              std::optional<uint64_t> post_file_backed,
                                                              const MetalVmSample& post_vm) noexcept {
    if (!pending.has_pending()) return {};
    uint64_t reclaim_gain = 0;
    if (pending.pre_file_backed && post_file_backed && *post_file_backed > *pending.pre_file_backed) {
        reclaim_gain = std::max(reclaim_gain, *post_file_backed - *pending.pre_file_backed);
    }
    uint64_t wired_drop = 0;
    if (pending.pre_vm.valid && post_vm.valid) {
        if (post_vm.reclaimable_bytes > pending.pre_vm.reclaimable_bytes) {
            reclaim_gain = std::max(reclaim_gain, post_vm.reclaimable_bytes - pending.pre_vm.reclaimable_bytes);
        }
        if (pending.pre_vm.wired_bytes > post_vm.wired_bytes) {
            wired_drop = pending.pre_vm.wired_bytes - post_vm.wired_bytes;
        }
    }
    const uint64_t wired_freed = uint64_t(pending.freed_bytes);
    const uint64_t wired_reclaimed = std::min(wired_freed, std::max(reclaim_gain, wired_drop));
    const uint64_t unreturned_wired = wired_freed - wired_reclaimed;
    const uint64_t reclaim_used_by_wired = std::min(reclaim_gain, wired_reclaimed);
    const uint64_t pageable_reclaimed = reclaim_gain - reclaim_used_by_wired;
    const uint64_t pageable_freed = uint64_t(pending.pageable_freed_bytes);
    const uint64_t unreturned_pageable =
        pageable_freed > pageable_reclaimed ? pageable_freed - pageable_reclaimed : 0;
    return {unreturned_wired, unreturned_pageable};
}

inline uint64_t metal_unreclaimed_free_bytes_calc(const MetalPendingFreeSnapshot& pending,
                                                  std::optional<uint64_t> post_file_backed,
                                                  const MetalVmSample& post_vm) noexcept {
    return metal_unreclaimed_free_split_calc(pending, post_file_backed, post_vm).total_bytes();
}

inline std::optional<uint64_t> metal_avail_with_pending_free_calc(
    std::optional<uint64_t> post_file_backed,
    uint64_t total_ram,
    uint64_t cap_ram,
    const MetalVmSample& post_vm,
    bool use_small_ram_vm,
    const MetalPendingFreeSnapshot& pending,
    bool elastic_uma = false) noexcept {
    if (!post_file_backed) return std::nullopt;
    const MetalUnreclaimedFree unreturned = metal_unreclaimed_free_split_calc(pending, post_file_backed, post_vm);
    const uint64_t unreturned_total = unreturned.total_bytes();
    const auto sat_add = [cap_ram](uint64_t a, uint64_t b) noexcept -> uint64_t {
        const uint64_t sum = a > UINT64_MAX - b ? UINT64_MAX : a + b;
        return cap_ram > 0 ? std::min(sum, cap_ram) : sum;
    };
    const uint64_t eff_file_backed = sat_add(*post_file_backed, unreturned_total);
    if (!use_small_ram_vm || total_ram == 0 || !post_vm.valid) {
        return eff_file_backed;
    }
    // Only wired Metal frees reduce effective wired_bytes; pageable host-heap frees must never
    // weaken the 55% wired or 65% wired+compressor hard OOM guards.
    const uint64_t eff_wired =
        post_vm.wired_bytes > unreturned.wired_bytes ? post_vm.wired_bytes - unreturned.wired_bytes : 0;
    const uint64_t eff_reclaim = sat_add(post_vm.reclaimable_bytes, unreturned_total);
    return metal_small_ram_avail_from_vm_calc(
        eff_file_backed, total_ram, eff_wired, eff_reclaim,
        post_vm.compressor_bytes, post_vm.swap_used_bytes, post_vm.pressure_level, elastic_uma);
}

enum class MetalMindAction {
    None,
    Shrink,
    Grow,
};

inline size_t metal_used_non_cache_calc(size_t metal_allocated_bytes,
                                        size_t held_cache_bytes,
                                        size_t host_footprint_bytes,
                                        size_t process_phys_footprint_bytes,
                                        bool elastic_uma) noexcept {
    const size_t metal_non_cache =
        metal_allocated_bytes > held_cache_bytes ? metal_allocated_bytes - held_cache_bytes : 0;
    const size_t tracked =
        metal_non_cache > SIZE_MAX - host_footprint_bytes ? SIZE_MAX : metal_non_cache + host_footprint_bytes;
    if (!elastic_uma || process_phys_footprint_bytes == 0) return tracked;
    const size_t measured_non_cache =
        process_phys_footprint_bytes > held_cache_bytes ? process_phys_footprint_bytes - held_cache_bytes : 0;
    return std::max(tracked, measured_non_cache);
}

// Excess of live process ri_phys_footprint above engine-tracked (metal_allocated + host_own) under
// STRATA_METAL_ELASTIC_UMA=1 (for example in-process Conversations C++ heap snapshots counted against
// cap_room). Returns 0 when elastic_uma == false or phys_footprint is unavailable / <= tracked.
inline size_t metal_phys_untracked_excess_calc(size_t metal_allocated_bytes,
                                               size_t host_footprint_bytes,
                                               size_t process_phys_footprint_bytes,
                                               bool elastic_uma) noexcept {
    if (!elastic_uma || process_phys_footprint_bytes == 0) return 0;
    const size_t tracked = metal_allocated_bytes > SIZE_MAX - host_footprint_bytes
                               ? SIZE_MAX
                               : metal_allocated_bytes + host_footprint_bytes;
    return process_phys_footprint_bytes > tracked ? process_phys_footprint_bytes - tracked : 0;
}

struct MetalMindInput {
    size_t free_vram_bytes = 0;
    size_t reserve_bytes = 0;
    size_t external_reserve_bytes = 0;
    size_t base_host_reserve_bytes = 0;
    uint64_t total_ram_bytes = 0;
    MetalVmSample vm{};
    std::optional<uint64_t> host_avail_bytes;
    size_t held_cache_bytes = 0;
    size_t metal_allocated_bytes = 0;
    size_t host_footprint_bytes = 0;
    bool all_cached = false;
    bool allow_grow = true;
    bool mid_gen = false;
    bool swap_growing = false;
    bool growth_cooldown = false;
    bool growth_sample_due = true;
    unsigned growth_samples = 0;
    bool shrink_cooldown = false;
    bool severe_swap_thrash = false;
    size_t max_cache_bytes = SIZE_MAX;
    size_t process_phys_footprint_bytes = 0;
    bool elastic_uma = false;
};

struct MetalMindResult {
    MetalMindAction action = MetalMindAction::None;
    size_t target_bytes = 0;
    size_t eff_small_cap = SIZE_MAX;
    size_t cap_target = SIZE_MAX;
    size_t host_reserve_bytes = 0;
    size_t metal_non_cache_bytes = 0;
    bool cap_clamped = false;
    unsigned next_growth_samples = 0;
    const char* reason = "none";
};

inline MetalMindResult metal_evaluate_mind_calc(const MetalMindInput& in) noexcept {
    MetalMindResult res{};
    const uint32_t pressure = metal_effective_pressure(in.vm.pressure_level, in.vm.valid);
    const uint64_t calm_ceiling = metal_calm_swap_ceiling(pressure);
    const bool severe_thrash =
        in.severe_swap_thrash || (!in.elastic_uma && in.vm.swap_used_bytes >= calm_ceiling);
    const size_t small_cap = metal_small_ram_cap_for_calc(
        in.total_ram_bytes, in.vm.swap_used_bytes, in.swap_growing, pressure, severe_thrash,
        in.elastic_uma);
    res.eff_small_cap = metal_effective_small_cap_calc(small_cap, in.external_reserve_bytes);
    res.host_reserve_bytes = metal_effective_host_reserve_calc(
        in.base_host_reserve_bytes, in.external_reserve_bytes, small_cap, /*for_runtime_mind=*/true);

    const size_t held = in.held_cache_bytes;
    const size_t available = in.free_vram_bytes > SIZE_MAX - held ? SIZE_MAX : in.free_vram_bytes + held;
    size_t target = available > in.reserve_bytes ? available - in.reserve_bytes : 0;
    const char* shrink_reason = "shrink-vram";

    if (in.host_avail_bytes) {
        const size_t host_total =
            *in.host_avail_bytes > SIZE_MAX - held ? SIZE_MAX : size_t(*in.host_avail_bytes) + held;
        const size_t host_target = host_total > res.host_reserve_bytes ? host_total - res.host_reserve_bytes : 0;
        if (host_target < target) {
            target = host_target;
            shrink_reason = "shrink-host";
        }
    }

    if (res.eff_small_cap != SIZE_MAX) {
        res.metal_non_cache_bytes = in.metal_allocated_bytes > held ? in.metal_allocated_bytes - held : 0;
        const size_t used_non_cache = metal_used_non_cache_calc(
            in.metal_allocated_bytes, held, in.host_footprint_bytes,
            in.process_phys_footprint_bytes, in.elastic_uma);
        res.cap_target = res.eff_small_cap > used_non_cache ? res.eff_small_cap - used_non_cache : 0;
        if (res.cap_target < target) {
            res.cap_clamped = true;
            target = res.cap_target;
            shrink_reason = "shrink-cap";
        }
    }

    if (in.max_cache_bytes < target) {
        target = in.max_cache_bytes;
        shrink_reason = "shrink-max-vram";
    }

    res.target_bytes = target;
    if (target < held) {
        res.next_growth_samples = 0;
        const bool emergency_critical = pressure >= kMetalVmPressureCritical;
        const bool emergency_zero = target == 0;
        // Shrink hysteresis (512 MiB deadband): avoid thrashing on minor macOS VM fluctuations;
        // always shrink immediately if target == 0 (hard reserve deficit).
        if (!emergency_zero && (held - target) < kMetalShrinkHysteresisBytes) {
            res.reason = "deadband";
            return res;
        }
        // Only a hard reserve deficit or CRITICAL pressure warrants shrinking mid-generation (mid_gen).
        if (in.mid_gen && !emergency_zero && !emergency_critical) {
            res.reason = "defer-midgen";
            return res;
        }
        // Honor post-grow shrink cooldown for non-emergency shrinks (never suppress target == 0 or CRITICAL!).
        if (in.shrink_cooldown && !emergency_zero && !emergency_critical) {
            res.reason = "grow-shrink-cooldown";
            return res;
        }
        res.action = MetalMindAction::Shrink;
        res.reason = emergency_zero ? "hard-deficit" : (emergency_critical ? "critical" : shrink_reason);
        return res;
    }

    if (!in.allow_grow) {
        res.next_growth_samples = in.growth_samples;
        res.reason = "allow-grow-off";
        return res;
    }

    if (in.growth_cooldown) {
        res.next_growth_samples = 0;
        res.reason = "cooldown";
        return res;
    }

    const bool elastic_grow_blocked =
        in.elastic_uma &&
        (pressure >= kMetalVmPressureWarn ||
         metal_elastic_compressor_exceeds_grow_limit(in.vm.compressor_bytes, in.total_ram_bytes));
    const bool swap_or_comp_pressure =
        !in.vm.valid || in.swap_growing || elastic_grow_blocked ||
        (!in.elastic_uma && in.vm.swap_used_bytes >= calm_ceiling) ||
        metal_vm_wired_or_comp_exceeds_limit(in.vm.wired_bytes, in.vm.compressor_bytes, in.total_ram_bytes);
    if (swap_or_comp_pressure) {
        res.next_growth_samples = 0;
        res.reason = "vm-pressure";
        return res;
    }

    if (in.all_cached) {
        res.next_growth_samples = 0;
        res.reason = "all-cached";
        return res;
    }

    // Damped grow target with 512 MiB safety headroom below target so runtime growth never parks on the shrink cliff.
    const size_t safe_grow_target = target > kMetalGrowHeadroomBytes ? target - kMetalGrowHeadroomBytes : 0;
    const size_t host_grow_min = kMetalGrowHeadroomBytes + kMetalGrowthMarginBytes;
    if (safe_grow_target <= held || (safe_grow_target - held) < kMetalGrowthMarginBytes ||
        (in.host_avail_bytes &&
         (*in.host_avail_bytes < res.host_reserve_bytes ||
          size_t(*in.host_avail_bytes - res.host_reserve_bytes) < host_grow_min))) {
        res.next_growth_samples = 0;
        res.reason = "deadband";
        return res;
    }

    const size_t growth_delta = safe_grow_target - held;
    // <= 24 GiB Macs (eff_small_cap != SIZE_MAX) ALWAYS require 2 calm samples before growing;
    // 1-sample severe_underfill fast-path is only permitted on > 24 GiB machines.
    const bool static_mid_swap =
        !in.elastic_uma && in.vm.valid && in.vm.swap_used_bytes >= kMetalSwapPressureBytes;
    const bool severe_underfill =
        (res.eff_small_cap == SIZE_MAX) &&
        !static_mid_swap &&
        growth_delta >= kMetalFastGrowthDeltaBytes &&
        (!in.host_avail_bytes ||
         (*in.host_avail_bytes >= res.host_reserve_bytes &&
          size_t(*in.host_avail_bytes - res.host_reserve_bytes) >=
              kMetalFastGrowthDeltaBytes + kMetalGrowHeadroomBytes));
    if (!severe_underfill && (!in.growth_samples || !in.growth_sample_due)) {
        res.next_growth_samples = 1;
        res.reason = "confirm-sample";
        return res;
    }
    res.next_growth_samples = 0;
    res.action = MetalMindAction::Grow;
    const size_t step_cap = held > SIZE_MAX - kMetalMaxGrowStepBytes ? SIZE_MAX : held + kMetalMaxGrowStepBytes;
    res.target_bytes = std::min(safe_grow_target, step_cap);
    res.reason = "grow-headroom";
    return res;
}

struct MetalResizeCacheActionInput {
    size_t old_ext_bytes = 0;
    size_t new_ext_bytes = 0;
    bool vision_return = false;
    bool elastic_uma = false;
    uint64_t total_ram_bytes = 0;
    MetalVmSample vm{};
    bool swap_growing = false;
    bool severe_swap_thrash = false;
    size_t returned_ext_bytes = 0;
    size_t held_cache_bytes = 0;
    size_t raw_target_bytes = 0;
    // Elastic working-set cap target derived from pre_vm's trimmed small_cap - used_non_cache;
    // SIZE_MAX on > 24 GiB (no small-RAM cap) or when elastic_uma == false.
    size_t elastic_cap_target_bytes = SIZE_MAX;
    size_t cache_limit_bytes = SIZE_MAX;
};

struct MetalResizeCacheActionResult {
    MetalMindAction action = MetalMindAction::None;
    size_t target_bytes = 0;
    bool cap_clamped = false;
    const char* reason = "vram-resize";
};

// Shared live-pressure permission predicate for elastic UMA regrowth (resize_card_cache and
// metal_cover transient refill): requires valid VM counters, NORMAL pressure (< WARN; rejects
// unknown 0, WARN 2, CRITICAL 4), no active swap_growing / severe_swap_thrash, compressor <= 35%,
// and effective wired / wired+comp (after crediting pending wired frees) within 55% / 65%.
inline bool metal_elastic_grow_allowed_calc(const MetalVmSample& vm,
                                            uint64_t total_ram_bytes,
                                            bool swap_growing,
                                            bool severe_swap_thrash,
                                            size_t credited_wired_bytes = 0) noexcept {
    if (!vm.valid || swap_growing || severe_swap_thrash) return false;
    const uint32_t eff_pressure = metal_effective_pressure(vm.pressure_level, vm.valid);
    const uint64_t eff_wired =
        vm.wired_bytes > uint64_t(credited_wired_bytes)
            ? vm.wired_bytes - uint64_t(credited_wired_bytes)
            : 0;
    return eff_pressure == kMetalVmPressureNormal &&
           !metal_elastic_compressor_exceeds_grow_limit(vm.compressor_bytes, total_ram_bytes) &&
           !metal_vm_wired_or_comp_exceeds_limit(eff_wired, vm.compressor_bytes, total_ram_bytes);
}

// Decide the final shrink/grow/pause action for Engine::resize_card_cache().
// When elastic_uma == false, passes raw_target_bytes straight through (100% byte-identical to legacy).
// When elastic_uma == true:
//   1. Enforces the pre_vm trimmed elastic cap (with kMetalRefillCushionBytes live cushion when growing,
//      never parking with 0 cushion on the <= 16 GiB 55% / 9.00 GiB footprint ceiling).
//   2. Always allows shrinking below held (external reserve increase, CRITICAL, swap_growing/thrash trim,
//      or phys_footprint exceeding the elastic ceiling).
//   3. Pauses regrowth (returns Action::None, target = held) if increasing external reserve (new_ext > old_ext),
//      or if metal_elastic_grow_allowed_calc() rejects growth (invalid VM, swap_growing/thrash, pressure != NORMAL,
//      compressor > 35%, or effective wired / wired+comp > 55% / 65%).
inline MetalResizeCacheActionResult metal_evaluate_resize_cache_action_calc(
    const MetalResizeCacheActionInput& in) noexcept {
    MetalResizeCacheActionResult res{};
    size_t target = in.raw_target_bytes;
    if (!in.elastic_uma) {
        res.target_bytes = target;
        if (target < in.held_cache_bytes) {
            res.action = MetalMindAction::Shrink;
        } else if (target > in.held_cache_bytes) {
            res.action = MetalMindAction::Grow;
        }
        return res;
    }

    if (in.elastic_cap_target_bytes != SIZE_MAX) {
        const size_t cap_with_cushion = metal_apply_refill_cushion_calc(
            in.elastic_cap_target_bytes, in.held_cache_bytes, in.cache_limit_bytes,
            /*force_refill_cushion=*/true, /*skip_refill_cushion=*/false);
        if (cap_with_cushion <= target) {
            target = cap_with_cushion;
            res.cap_clamped = true;
        }
    }

    if (target < in.held_cache_bytes) {
        res.action = MetalMindAction::Shrink;
        res.target_bytes = target;
        res.reason = res.cap_clamped ? "vram-resize-cap-trim" : "vram-resize";
        return res;
    }

    if (target == in.held_cache_bytes) {
        res.action = MetalMindAction::None;
        res.target_bytes = in.held_cache_bytes;
        res.reason = "vram-resize-noop";
        return res;
    }

    if (in.new_ext_bytes > in.old_ext_bytes) {
        res.action = MetalMindAction::None;
        res.target_bytes = in.held_cache_bytes;
        res.reason = "vram-resize-ext-increase";
        return res;
    }

    if (!in.vm.valid) {
        res.action = MetalMindAction::None;
        res.target_bytes = in.held_cache_bytes;
        res.reason = "vm-unavailable";
        return res;
    }
    if (in.swap_growing || in.severe_swap_thrash) {
        res.action = MetalMindAction::None;
        res.target_bytes = in.held_cache_bytes;
        res.reason = "swap-growing";
        return res;
    }
    if (!metal_elastic_grow_allowed_calc(
            in.vm, in.total_ram_bytes, /*swap_growing=*/false, /*severe_swap_thrash=*/false,
            in.returned_ext_bytes)) {
        res.action = MetalMindAction::None;
        res.target_bytes = in.held_cache_bytes;
        res.reason = "vm-pressure";
        return res;
    }

    res.action = MetalMindAction::Grow;
    res.target_bytes = target;
    res.reason = in.vision_return ? "vram-resize-vision-return" : "vram-resize";
    return res;
}

enum class MetalCacheCooldownUpdate {
    None,
    ArmShrinkCooldown,  // arm metal_last_shrink_ms_ (and under elastic_uma, clear stale metal_last_grow_ms_)
    ArmGrowCooldown,    // arm metal_last_grow_ms_ (45s kMetalGrowShrinkCooldownMs)
};

// Cooldown invariant shared by metal_mind_memory() and resize_card_cache():
//   - ArmShrinkCooldown strictly when cache bytes decreased (after_bytes < before_bytes).
//   - ArmGrowCooldown strictly when growth was planned (planned_action == Grow) AND actual cache
//     bytes or recycled-slot experts increased (after_bytes > before_bytes || after_experts > before_experts).
//   - None on any no-op, paused/clamped regrowth (WARN / comp > 35% / swap_growing / ext increase),
//     zero-slab shrink, or zero-expert grow; under elastic_uma, None also leaves VM swapout baselines intact.
inline MetalCacheCooldownUpdate metal_cache_cooldown_update_calc(
    MetalMindAction planned_action,
    size_t before_bytes,
    size_t after_bytes,
    int before_experts,
    int after_experts) noexcept {
    if (after_bytes < before_bytes) return MetalCacheCooldownUpdate::ArmShrinkCooldown;
    if (planned_action == MetalMindAction::Grow &&
        (after_bytes > before_bytes || after_experts > before_experts)) {
        return MetalCacheCooldownUpdate::ArmGrowCooldown;
    }
    return MetalCacheCooldownUpdate::None;
}

struct MetalEndReadReclaimInput {
    bool allow_refill = true;
    size_t held_cache_bytes = 0;
    size_t target_cache_bytes = 0;
    size_t freed_prompt_bytes = 0;
    size_t peak_cache_bytes = 0;
    uint32_t eff_pressure = 0;
    bool swap_growing = false;
    bool all_cached = false;
    bool unclamp = true;
    bool allow_swap_reclaim = false;
    bool vm_valid = true;
    uint64_t swap_used_bytes = 0;
    bool settled_from_critical = false;
    bool elastic_uma = false;
    uint64_t compressor_bytes = 0;
    uint64_t total_ram_bytes = 0;
};

struct MetalEndReadReclaimResult {
    bool should_grow = false;
    size_t target_bytes = 0;
    const char* reason = "none";
};

// STRATA_METAL_END_READ_SWAP_RECLAIM is strictly opt-in (default off on all hardware tiers; =1 enables).
constexpr bool metal_end_read_swap_reclaim_enabled_calc(bool metal_balanced, bool all_cached,
                                                        int env_override) noexcept {
    if (!metal_balanced || all_cached) return false;
    return env_override > 0;
}

// Decide whether end_read() should immediately grow the balanced Metal expert cache back into
// safe Decode headroom after releasing temporary prefill buffers (h_res, agg, dq_cache, temp stage_).
// When unclamp == true (<= 18 GiB default; STRATA_METAL_END_READ_UNCLAMP=0 rolls back), skips the
// held + freed_prompt_bytes clamp so a mid-prefill hard-deficit shrink can recover up to the full
// safe target_cache_bytes (which already enforces eff_small_cap, host_reserve, vram_reserve,
// max_vram_mib, and kMetalRefillCushionBytes). When allow_swap_reclaim == true and prefill caused
// transient swap growth or brief CRITICAL pressure (settled to non-critical), allows strictly
// net-negative reclaim (>= 512 MiB freed wired prompt memory, returning >= max(25%, 256 MiB) to XNU)
// while swap_used stays below the pressure-aware calm ceiling. Strictly grow-only: end_read() never shrinks.
inline MetalEndReadReclaimResult metal_evaluate_end_read_reclaim_calc(
    const MetalEndReadReclaimInput& in) noexcept {
    if (!in.allow_refill) return {false, in.held_cache_bytes, "refill-disabled"};
    if (in.all_cached) return {false, in.held_cache_bytes, "all-cached"};
    if (in.eff_pressure >= kMetalVmPressureCritical) return {false, in.held_cache_bytes, "critical"};
    if (in.elastic_uma) {
        if (in.eff_pressure >= kMetalVmPressureWarn ||
            metal_elastic_compressor_exceeds_grow_limit(in.compressor_bytes, in.total_ram_bytes)) {
            return {false, in.held_cache_bytes, "vm-pressure"};
        }
    }
    bool net_negative_cap = false;
    if (in.swap_growing) {
        if (!in.allow_swap_reclaim) return {false, in.held_cache_bytes, "swap-growing"};
        if (!in.vm_valid) return {false, in.held_cache_bytes, "vm-unavailable"};
        if (in.settled_from_critical && !metal_pressure_is_non_critical(in.eff_pressure)) {
            return {false, in.held_cache_bytes, "critical"};
        }
        if (in.freed_prompt_bytes < kMetalEndReadSwapReclaimMinFreedBytes) {
            return {false, in.held_cache_bytes, "swap-growing"};
        }
        if (!in.elastic_uma && in.swap_used_bytes >= metal_calm_swap_ceiling(in.eff_pressure)) {
            return {false, in.held_cache_bytes, "swap-ceiling"};
        }
        net_negative_cap = true;
    } else if (in.settled_from_critical) {
        if (!in.allow_swap_reclaim) return {false, in.held_cache_bytes, "critical"};
        if (!in.vm_valid) return {false, in.held_cache_bytes, "vm-unavailable"};
        if (!metal_pressure_is_non_critical(in.eff_pressure)) {
            return {false, in.held_cache_bytes, "critical"};
        }
        if (in.freed_prompt_bytes < kMetalEndReadSwapReclaimMinFreedBytes) {
            return {false, in.held_cache_bytes, "critical"};
        }
        if (!in.elastic_uma && in.swap_used_bytes >= metal_calm_swap_ceiling(in.eff_pressure)) {
            return {false, in.held_cache_bytes, "swap-ceiling"};
        }
        net_negative_cap = true;
    }
    const bool shrunk_during_prompt =
        in.unclamp && in.peak_cache_bytes > in.held_cache_bytes &&
        (in.peak_cache_bytes - in.held_cache_bytes) >= kMetalEndReadMinShrunkBytes;
    if (in.freed_prompt_bytes < kMetalEndReadMinFreedBytes && !shrunk_during_prompt) {
        return {false, in.held_cache_bytes, "below-trigger"};
    }
    size_t target = in.target_cache_bytes;
    if (!in.unclamp) {
        const size_t max_reclaim =
            in.held_cache_bytes > SIZE_MAX - in.freed_prompt_bytes
                ? SIZE_MAX
                : in.held_cache_bytes + in.freed_prompt_bytes;
        target = std::min(target, max_reclaim);
    }
    if (net_negative_cap) {
        const size_t net_margin = std::max(in.freed_prompt_bytes / 4, kMetalEndReadSwapReclaimMinReturnBytes);
        const size_t max_grow = in.freed_prompt_bytes > net_margin ? (in.freed_prompt_bytes - net_margin) : 0;
        const size_t net_cap =
            in.held_cache_bytes > SIZE_MAX - max_grow ? SIZE_MAX : (in.held_cache_bytes + max_grow);
        target = std::min(target, net_cap);
    }
    if (target <= in.held_cache_bytes || (target - in.held_cache_bytes) < kMetalEndReadMinGrowBytes) {
        return {false, in.held_cache_bytes, "no-headroom"};
    }
    return {true, target, net_negative_cap ? "end-read-swap-reclaim" : "end-read-reclaim"};
}

// Gate uncaptured DqStore release in end_read() / dq_cache_free() via STRATA_METAL_DQ_STORE_RELEASE:
// env_override == 0 disables, > 0 enables, unset (< 0) defaults ON strictly on <= 18 GiB unified memory
// and otherwise preserves the #955 condition so unmeasured tiers stay byte-identical.
constexpr bool metal_dq_store_release_enabled_calc(uint64_t host_ram_bytes,
                                                   int env_override,
                                                   bool legacy_955_enabled) noexcept {
    if (env_override == 0) return false;
    if (env_override > 0) return true;
    if (host_ram_bytes > 0 && host_ram_bytes <= kMetal16GbTierMaxBytes) return true;
    return legacy_955_enabled;
}

}  // namespace strata::poly
