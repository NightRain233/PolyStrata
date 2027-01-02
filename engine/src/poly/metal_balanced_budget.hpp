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
inline constexpr uint64_t kMetal24GbTierMaxBytes = uint64_t(28) << 30;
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
constexpr uint64_t kMetalProcFpJumpBytes = uint64_t(64) << 20;
constexpr uint64_t kMetalProcFpCreepBytes = uint64_t(128) << 20;
constexpr uint64_t kMetalProcFpCalmJitterBytes = uint64_t(4) << 20;
constexpr uint64_t kMetalWarnCompressorPausePct = 35;
constexpr uint64_t kMetalNormalPressureSwapCeilingBytes = uint64_t(12) << 30;
constexpr uint64_t kMetalNormalCalmSwapMaxTrimBytes = uint64_t(1024) << 20;     // 1 GiB gentle trim in [6.5, 12) GiB under non-critical pressure
constexpr uint64_t kMetalPressureCriticalMinTrimBytes = uint64_t(1024) << 20;   // 1 GiB min trim under XNU CRITICAL pressure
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

constexpr bool metal_is_small_ram_tier(uint64_t total_ram) noexcept {
    return total_ram > 0 && total_ram <= kMetalSmallRamThresholdBytes;
}

constexpr bool metal_aimd_is_24gb_band(uint64_t total_ram) noexcept {
    return total_ram > kMetal16GbTierMaxBytes && total_ram <= kMetal24GbTierMaxBytes;
}

constexpr uint64_t metal_pct_u64(uint64_t bytes, uint64_t pct) noexcept {
    return (bytes / 100) * pct + ((bytes % 100) * pct) / 100;
}

constexpr uint64_t metal_sat_add_u64(uint64_t a, uint64_t b) noexcept {
    return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

constexpr uint64_t metal_sat_sub_u64(uint64_t a, uint64_t b) noexcept {
    return a > b ? a - b : 0;
}

constexpr size_t metal_sat_add_sz(size_t a, size_t b) noexcept {
    return a > SIZE_MAX - b ? SIZE_MAX : a + b;
}

constexpr size_t metal_sat_sub_sz(size_t a, size_t b) noexcept {
    return a > b ? a - b : 0;
}

constexpr size_t metal_clamp_u64_to_sz(uint64_t v) noexcept {
    return v > uint64_t(SIZE_MAX) ? SIZE_MAX : size_t(v);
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

struct MetalVmSample {
    uint64_t wired_bytes = 0;
    uint64_t compressor_bytes = 0;
    uint64_t reclaimable_bytes = 0;
    uint64_t swap_used_bytes = 0;
    bool valid = false;
    uint32_t pressure_level = 0;   // macOS kern.memorystatus_vm_pressure_level: 0=unknown, 1=normal, 2=warn, 4=critical
    uint64_t swapout_bytes = 0;    // cumulative vm_statistics64.swapouts * page_size
    uint64_t proc_phys_footprint_bytes = 0;  // macOS proc_pid_rusage(RUSAGE_INFO_V4).ri_phys_footprint
    bool proc_phys_footprint_valid = false;
    uint64_t compressions_bytes = 0;         // cumulative vm_statistics64.compressions * page_size
    uint64_t decompressions_bytes = 0;       // cumulative vm_statistics64.decompressions * page_size
};

struct MetalPendingFreeSnapshot {
    size_t freed_bytes = 0;                 // self-process wired Metal GPU buffers freed (e.g. expert cache slabs)
    std::optional<uint64_t> pre_file_backed;
    MetalVmSample pre_vm{};
    size_t pageable_freed_bytes = 0;        // self-process pageable host heap freed; never lowers wired_bytes
    size_t external_wired_freed_bytes = 0;  // external-process wired GPU memory freed; never lowers self ri_phys_footprint
    bool prompt_owned = false;              // true iff owned by read() prompt shrink/alloc net-accounting (TTL-bounded)
    uint64_t prompt_ts_ms = UINT64_MAX;     // timestamp when prompt_owned snapshot was last added/refreshed

    bool has_pending() const noexcept {
        return freed_bytes > 0 || pageable_freed_bytes > 0 || external_wired_freed_bytes > 0;
    }
};

// Compose a newly reclaimed free snapshot with any already-active pending-free snapshot:
// when an outer snapshot is already active, preserve its pre-free baseline and saturating-add
// self wired, self pageable, and external wired freed bytes independently; otherwise install the fresh snapshot.
// Non-prompt callers transfer ownership to their RAII MetalPendingFreeGuard (prompt_owned = false);
// prompt net-accounting explicitly re-tags prompt_owned / prompt_ts_ms after composing.
inline MetalPendingFreeSnapshot metal_compose_pending_free_snapshot(
    const MetalPendingFreeSnapshot& existing,
    size_t wired_freed_bytes,
    size_t pageable_freed_bytes,
    std::optional<uint64_t> pre_file_backed,
    const MetalVmSample& pre_vm,
    size_t external_wired_freed_bytes = 0) noexcept {
    if (wired_freed_bytes == 0 && pageable_freed_bytes == 0 && external_wired_freed_bytes == 0) return existing;
    const auto sat_add = [](size_t a, size_t b) noexcept {
        return a > SIZE_MAX - b ? SIZE_MAX : a + b;
    };
    if (existing.has_pending()) {
        MetalPendingFreeSnapshot merged = existing;
        merged.freed_bytes = sat_add(merged.freed_bytes, wired_freed_bytes);
        merged.pageable_freed_bytes = sat_add(merged.pageable_freed_bytes, pageable_freed_bytes);
        merged.external_wired_freed_bytes =
            sat_add(merged.external_wired_freed_bytes, external_wired_freed_bytes);
        merged.prompt_owned = false;
        merged.prompt_ts_ms = UINT64_MAX;
        return merged;
    }
    return MetalPendingFreeSnapshot{
        wired_freed_bytes, pre_file_backed, pre_vm, pageable_freed_bytes, external_wired_freed_bytes,
        /*prompt_owned=*/false, /*prompt_ts_ms=*/UINT64_MAX};
}

struct MetalKvGrowthReclaimPlan {
    size_t host_cache_target = 0;      // bytes to request from external host cache (Conversations): avail_need only
    size_t metal_or_cap_need = 0;      // max(vram_need, cap_need): only engine-owned Metal/host buffers reduce this
    size_t engine_scratch_target = 0;  // total shortfall = max(host_cache_target, metal_or_cap_need)

    size_t scratch_target_after_host_cache(size_t host_cache_freed) const noexcept {
        const size_t rem_host = host_cache_target > host_cache_freed ? host_cache_target - host_cache_freed : 0;
        return std::max(rem_host, metal_or_cap_need);
    }
};

// Compute exact reclaim targets when balanced Metal KV growth needs `peak` bytes.
// Unlike `peak - clamped_room`, this preserves any shortfall where `*avail_opt < host_reserve`
// (which `metal_host_headroom()` clamps to 0), and keeps Metal-only `vram_need` and <= 24 GiB
// process-local `cap_need` out of `host_cache_target` so external conversations are not evicted
// when only Metal VRAM or engine working-set cap is short.
inline MetalKvGrowthReclaimPlan metal_kv_growth_reclaim_plan(
    size_t peak,
    size_t vram_room,
    std::optional<uint64_t> avail_opt,
    size_t host_reserve,
    size_t cap_room) noexcept {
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
    const size_t host_cache_target = avail_need;
    const size_t metal_or_cap_need = std::max(vram_need, cap_need);
    const size_t engine_scratch_target = std::max(host_cache_target, metal_or_cap_need);
    return {host_cache_target, metal_or_cap_need, engine_scratch_target};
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
                                                   uint64_t swap_used_bytes) noexcept {
    return vision_return && is_small_ram_tier && old_ext > new_ext && vm_valid &&
           metal_pressure_is_non_critical(pressure_level) &&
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
                                                     uint64_t post_exit_wired_bytes) noexcept {
    if (!metal_elastic_vision_skip_cushion_calc(
            old_ext, new_ext, is_small_ram_tier, vision_return, vm_valid, pressure_level, swap_used_bytes)) {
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
    uint32_t pressure_level = 0) noexcept {
    if (!file_backed_avail || total_ram == 0) return file_backed_avail;
    // Hard OOM / swap-thrash / external-GPU-pressure guard: XNU CRITICAL memory pressure (4),
    // wired alone > 55% (unpageable kernel/GPU pressure), wired + compressor > 65% (macOS routinely holds
    // 35-55% in idle compressed pages on 16 GiB dev Macs), or swap >= pressure-aware calm ceiling (12 GiB
    // under non-critical XNU NORMAL/WARN pressure, 6.5 GiB when pressure level is unknown) falls back strictly
    // to conservative file-backed availability; below that, `non_pinned` already deducts every wired and compressed byte.
    const uint64_t wired_limit = (total_ram / 100) * 55 + ((total_ram % 100) * 55) / 100;
    const uint64_t pressure_limit = (total_ram / 100) * 65 + ((total_ram % 100) * 65) / 100;
    const uint64_t pinned_or_compressed =
        wired_bytes > UINT64_MAX - compressor_bytes ? UINT64_MAX : wired_bytes + compressor_bytes;
    if (pressure_level >= kMetalVmPressureCritical || wired_bytes > wired_limit ||
        pinned_or_compressed > pressure_limit ||
        swap_used_bytes >= metal_calm_swap_ceiling(pressure_level))
        return file_backed_avail;
    const uint64_t non_pinned = total_ram > pinned_or_compressed ? total_ram - pinned_or_compressed : 0;
    const uint64_t reclaim = std::min(reclaimable_bytes, non_pinned);
    return std::min(non_pinned, std::max(*file_backed_avail, reclaim));
}

inline size_t metal_small_ram_cap_for_calc(uint64_t total_ram, uint64_t swap_used_bytes,
                                           bool swap_growing = false, uint32_t pressure_level = 0,
                                           bool severe_swap_thrash = false) noexcept {
    if (total_ram == 0 || total_ram > kMetalSmallRamThresholdBytes) return SIZE_MAX;
    const size_t base = size_t((total_ram / 100) * 48 + ((total_ram % 100) * 48) / 100);
    const size_t floor = size_t((total_ram / 100) * 30 + ((total_ram % 100) * 30) / 100);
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
                                       uint64_t low_swap_bytes, uint64_t prev_swapout_bytes = UINT64_MAX) noexcept {
    if (!vm.valid) return false;
    bool jumped = false;
    bool crept = false;
    if (prev_swap_bytes != UINT64_MAX && vm.swap_used_bytes >= kMetalSwapPressureBytes) {
        jumped = vm.swap_used_bytes > prev_swap_bytes &&
                 (vm.swap_used_bytes - prev_swap_bytes) > kMetalSwapJumpBytes;
        crept = low_swap_bytes != UINT64_MAX && vm.swap_used_bytes > low_swap_bytes &&
                (vm.swap_used_bytes - low_swap_bytes) > kMetalSwapCreepBytes;
    }
    const bool thrashing = prev_swapout_bytes != UINT64_MAX && vm.swapout_bytes > prev_swapout_bytes &&
                           (vm.swapout_bytes - prev_swapout_bytes) > kMetalSwapJumpBytes;
    return jumped || crept || thrashing;
}

inline bool metal_proc_fp_is_growing_calc(const MetalVmSample& vm,
                                          uint64_t prev_proc_fp_bytes,
                                          uint64_t low_proc_fp_bytes) noexcept {
    if (!vm.proc_phys_footprint_valid || prev_proc_fp_bytes == UINT64_MAX) return true;
    const bool jumped = vm.proc_phys_footprint_bytes > prev_proc_fp_bytes &&
                        (vm.proc_phys_footprint_bytes - prev_proc_fp_bytes) > kMetalProcFpJumpBytes;
    const bool crept = low_proc_fp_bytes != UINT64_MAX &&
                       vm.proc_phys_footprint_bytes > low_proc_fp_bytes &&
                       (vm.proc_phys_footprint_bytes - low_proc_fp_bytes) > kMetalProcFpCreepBytes;
    return jumped || crept;
}

struct MetalCalmSwapRebaselineState {
    uint64_t swap_low_bytes = UINT64_MAX;
    uint64_t swapout_window_base_bytes = UINT64_MAX;
    int calm_samples = 0;
    uint64_t calm_last_ms = UINT64_MAX;
};

// Advance calm-plateau rebaselining for swap and swapout window low-water marks (independent of proc_fp).
// Requires 2 calm samples spaced >= sample_spacing_ms apart where swap is non-increasing and swapout delta is
// within kMetalSwapJumpBytes under non-critical pressure. Returns true when rebaselining fired on this sample.
inline bool metal_step_calm_swap_rebaseline_calc(
    MetalCalmSwapRebaselineState& st,
    const MetalVmSample& vm,
    uint64_t prev_swap,
    uint64_t prev_swapout,
    uint64_t now_ms,
    uint64_t sample_spacing_ms) noexcept {
    if (!vm.valid) {
        st.calm_samples = 0;
        st.calm_last_ms = UINT64_MAX;
        return false;
    }
    const uint32_t eff_pressure = metal_effective_pressure(vm.pressure_level, vm.valid);
    const bool need_calm_rebaseline =
        (st.swap_low_bytes < vm.swap_used_bytes) ||
        (st.swapout_window_base_bytes != UINT64_MAX && st.swapout_window_base_bytes < vm.swapout_bytes);
    const bool swap_calm =
        need_calm_rebaseline &&
        prev_swap != UINT64_MAX && vm.swap_used_bytes <= prev_swap;
    const bool swapout_calm =
        prev_swapout == UINT64_MAX || vm.swapout_bytes <= prev_swapout ||
        (vm.swapout_bytes - prev_swapout) <= kMetalSwapJumpBytes;
    bool rebaselined = false;
    if (swap_calm && swapout_calm && eff_pressure < kMetalVmPressureCritical) {
        if (st.calm_samples == 0) {
            st.calm_samples = 1;
            st.calm_last_ms = now_ms;
        } else if (now_ms < st.calm_last_ms || (now_ms - st.calm_last_ms) >= sample_spacing_ms) {
            ++st.calm_samples;
            st.calm_last_ms = now_ms;
        }
        if (st.calm_samples >= 2) {
            st.swap_low_bytes = vm.swap_used_bytes;
            st.swapout_window_base_bytes = vm.swapout_bytes;
            st.calm_samples = 0;
            st.calm_last_ms = UINT64_MAX;
            rebaselined = true;
        }
    } else {
        st.calm_samples = 0;
        st.calm_last_ms = UINT64_MAX;
    }
    if (st.swapout_window_base_bytes != UINT64_MAX && vm.swapout_bytes < st.swapout_window_base_bytes) {
        st.swapout_window_base_bytes = vm.swapout_bytes;
    }
    return rebaselined;
}

struct MetalCalmProcFpRebaselineState {
    uint64_t proc_fp_low_bytes = UINT64_MAX;
    uint64_t calm_anchor_bytes = UINT64_MAX;
    int calm_samples = 0;
    uint64_t calm_last_ms = UINT64_MAX;
};

// Advance calm-plateau rebaselining for process-local ri_phys_footprint low-water mark (independent of swap).
// Anchors a window on the first sample above proc_fp_low_bytes and tolerates minor page jitter within
// kMetalProcFpCalmJitterBytes (4 MiB) above the window anchor across sample_spacing_ms; any rise exceeding
// anchor + 4 MiB resets the window so sustained slow creep never masks itself.
inline bool metal_step_calm_proc_fp_rebaseline_calc(
    MetalCalmProcFpRebaselineState& st,
    const MetalVmSample& vm,
    uint64_t now_ms,
    uint64_t sample_spacing_ms) noexcept {
    if (!vm.valid || !vm.proc_phys_footprint_valid) {
        st.calm_samples = 0;
        st.calm_last_ms = UINT64_MAX;
        st.calm_anchor_bytes = UINT64_MAX;
        return false;
    }
    const uint32_t eff_pressure = metal_effective_pressure(vm.pressure_level, vm.valid);
    const bool need_rebaseline =
        st.proc_fp_low_bytes != UINT64_MAX &&
        st.proc_fp_low_bytes < vm.proc_phys_footprint_bytes;
    if (!need_rebaseline || eff_pressure >= kMetalVmPressureCritical) {
        st.calm_samples = 0;
        st.calm_last_ms = UINT64_MAX;
        st.calm_anchor_bytes = UINT64_MAX;
        return false;
    }
    if (st.calm_samples == 0) {
        st.calm_anchor_bytes = vm.proc_phys_footprint_bytes;
        st.calm_samples = 1;
        st.calm_last_ms = now_ms;
        return false;
    }
    const uint64_t anchor_ceil =
        st.calm_anchor_bytes > UINT64_MAX - kMetalProcFpCalmJitterBytes
            ? UINT64_MAX
            : st.calm_anchor_bytes + kMetalProcFpCalmJitterBytes;
    if (vm.proc_phys_footprint_bytes > anchor_ceil) {
        st.calm_samples = 0;
        st.calm_last_ms = UINT64_MAX;
        st.calm_anchor_bytes = UINT64_MAX;
        return false;
    }
    if (vm.proc_phys_footprint_bytes < st.calm_anchor_bytes) {
        if ((st.calm_anchor_bytes - vm.proc_phys_footprint_bytes) > kMetalProcFpCalmJitterBytes) {
            st.calm_last_ms = now_ms;
        }
        st.calm_anchor_bytes = vm.proc_phys_footprint_bytes;
    }
    if (now_ms < st.calm_last_ms || (now_ms - st.calm_last_ms) >= sample_spacing_ms) {
        ++st.calm_samples;
        st.calm_last_ms = now_ms;
        if (st.calm_samples >= 2) {
            st.proc_fp_low_bytes = vm.proc_phys_footprint_bytes;
            st.calm_samples = 0;
            st.calm_last_ms = UINT64_MAX;
            st.calm_anchor_bytes = UINT64_MAX;
            return true;
        }
    }
    return false;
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
    const uint64_t wired_freed =
        metal_sat_add_u64(uint64_t(pending.freed_bytes), uint64_t(pending.external_wired_freed_bytes));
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
    const MetalPendingFreeSnapshot& pending) noexcept {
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
        post_vm.compressor_bytes, post_vm.swap_used_bytes, post_vm.pressure_level);
}

enum class MetalMindAction {
    None,
    Shrink,
    Grow,
};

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
    bool proc_fp_growing = true;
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
    const bool own_swap_growing = in.swap_growing && in.proc_fp_growing;
    const bool own_severe_thrash =
        (in.severe_swap_thrash && in.proc_fp_growing) || in.vm.swap_used_bytes >= calm_ceiling;
    const size_t small_cap = metal_small_ram_cap_for_calc(
        in.total_ram_bytes, in.vm.swap_used_bytes, own_swap_growing, pressure, own_severe_thrash);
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
        const size_t used_non_cache = res.metal_non_cache_bytes > SIZE_MAX - in.host_footprint_bytes
                                          ? SIZE_MAX
                                          : res.metal_non_cache_bytes + in.host_footprint_bytes;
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

    const uint64_t pinned_or_compressed =
        in.vm.wired_bytes > UINT64_MAX - in.vm.compressor_bytes ? UINT64_MAX
                                                                : in.vm.wired_bytes + in.vm.compressor_bytes;
    const uint64_t growth_pressure_limit =
        (in.total_ram_bytes / 100) * 65 + ((in.total_ram_bytes % 100) * 65) / 100;
    const uint64_t wired_limit = (in.total_ram_bytes / 100) * 55 + ((in.total_ram_bytes % 100) * 55) / 100;
    const uint64_t warn_comp_limit =
        (in.total_ram_bytes / 100) * kMetalWarnCompressorPausePct +
        ((in.total_ram_bytes % 100) * kMetalWarnCompressorPausePct) / 100;
    const bool swap_or_comp_pressure =
        !in.vm.valid || in.swap_growing ||
        in.vm.swap_used_bytes >= calm_ceiling ||
        (in.total_ram_bytes > 0 &&
         (in.vm.wired_bytes > wired_limit || pinned_or_compressed > growth_pressure_limit ||
          (pressure >= kMetalVmPressureWarn && in.vm.compressor_bytes > warn_comp_limit)));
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
    const bool static_mid_swap = in.vm.valid && in.vm.swap_used_bytes >= kMetalSwapPressureBytes;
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
    bool vision_grow_deferred = false;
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
        if (in.swap_used_bytes >= metal_calm_swap_ceiling(in.eff_pressure)) {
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
        if (in.swap_used_bytes >= metal_calm_swap_ceiling(in.eff_pressure)) {
            return {false, in.held_cache_bytes, "swap-ceiling"};
        }
        net_negative_cap = true;
    }
    const bool shrunk_during_prompt =
        in.unclamp && in.peak_cache_bytes > in.held_cache_bytes &&
        (in.peak_cache_bytes - in.held_cache_bytes) >= kMetalEndReadMinShrunkBytes;
    if (in.freed_prompt_bytes < kMetalEndReadMinFreedBytes && !shrunk_during_prompt &&
        !in.vision_grow_deferred) {
        return {false, in.held_cache_bytes, "below-trigger"};
    }
    size_t target = in.target_cache_bytes;
    if (!in.unclamp && !in.vision_grow_deferred) {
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
    return {true, target,
            net_negative_cap ? "end-read-swap-reclaim"
                             : (in.vision_grow_deferred ? "end-read-vision-reclaim" : "end-read-reclaim")};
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

// ---- Unified Closed-Loop AIMD UMA Memory Controller (STRATA_METAL_AIMD_UMA) ----

// Default-ON on verified Layer 2 tiers (tier_default = true: apple9-m4-16g, apple9-m3-24g,
// apple10-m5-16g), opt-in on all other tiers, and atomically disabled whenever STRATA_METAL_AUTOTUNE=0.
constexpr bool metal_aimd_uma_enabled_calc(bool metal_balanced,
                                           bool autotune_enabled,
                                           int env_override,
                                           bool tier_default = false) noexcept {
    if (!metal_balanced || !autotune_enabled) return false;
    if (env_override >= 0) return env_override != 0;
    return tier_default;
}

constexpr size_t kMetalAimdFlatPrefillExtraBytes = size_t(256) << 20;

struct MetalAimdEnvelope {
    size_t calm_cap_bytes = SIZE_MAX;   // Clean-host ceiling on total eff_proc_fp
    size_t start_cap_bytes = SIZE_MAX;  // Conservative clean-host starting point
    size_t safe_floor_bytes = 0;        // Minimum floor under MD retreat
    size_t ai_step_bytes = 0;           // Additive-increase step (384 MiB <=18G, 512 MiB >18G)
    size_t host_reserve_bytes = 0;      // Host reserve matching metal_host_reserve_for_ram_calc(R)
};

// Continuous unified-memory physical envelope parameterized only by total RAM and recommended
// Metal working-set size (no discontinuous step cliff across 8G/16G/18G/24G/32G/36G/48G/64G+).
inline MetalAimdEnvelope metal_aimd_envelope_calc(uint64_t total_ram, uint64_t rec_wset) noexcept {
    MetalAimdEnvelope env{};
    if (total_ram == 0) {
        env.ai_step_bytes = size_t(512) << 20;
        env.host_reserve_bytes = kMetalHostReserveBytes;
        return env;
    }
    const uint64_t eff_wrec =
        (rec_wset > 0 && rec_wset <= total_ram) ? rec_wset : metal_pct_u64(total_ram, 74);
    const uint64_t r_os =
        total_ram < (uint64_t(12) << 30)
            ? std::max<uint64_t>(uint64_t(2560) << 20, metal_pct_u64(total_ram, 40))
            : std::clamp<uint64_t>(metal_sat_add_u64(uint64_t(3584) << 20, total_ram / 8),
                                   uint64_t(3584) << 20, uint64_t(10) << 30);
    const uint64_t m_gpu = std::clamp<uint64_t>(total_ram / 16, uint64_t(768) << 20, uint64_t(2048) << 20);
    const uint64_t calm_u64 =
        std::min(metal_sat_sub_u64(total_ram, r_os), metal_sat_sub_u64(eff_wrec, m_gpu));
    const uint64_t floor_u64 = std::min(metal_pct_u64(total_ram, 32), calm_u64 / 2);
    const uint64_t delta_probe = std::clamp<uint64_t>(
        metal_pct_u64(total_ram, 13), uint64_t(1536) << 20, uint64_t(2560) << 20);
    const uint64_t start_u64 = std::max(floor_u64, metal_sat_sub_u64(calm_u64, delta_probe));

    env.calm_cap_bytes = metal_clamp_u64_to_sz(calm_u64);
    env.safe_floor_bytes = metal_clamp_u64_to_sz(floor_u64);
    env.start_cap_bytes = metal_clamp_u64_to_sz(start_u64);
    env.ai_step_bytes = (total_ram <= kMetal16GbTierMaxBytes) ? (size_t(384) << 20) : (size_t(512) << 20);
    env.host_reserve_bytes = metal_host_reserve_for_ram_calc(total_ram);
    return env;
}

// Compute OS wired + compressor footprint at boot. If XNU already unwired part or all of
// metal_allocated_bytes (vm.wired_bytes < metal_allocated_bytes), vm.wired_bytes reflects OS wired
// directly and must NOT saturate to 0.
constexpr uint64_t metal_aimd_boot_os_wired_plus_comp_calc(const MetalVmSample& vm,
                                                           size_t metal_allocated_bytes) noexcept {
    if (!vm.valid) return 0;
    const uint64_t alloc_u64 = uint64_t(metal_allocated_bytes);
    const uint64_t os_wired = (vm.wired_bytes >= alloc_u64) ? (vm.wired_bytes - alloc_u64) : vm.wired_bytes;
    return metal_sat_add_u64(os_wired, vm.compressor_bytes);
}

// Track non-Metal OS wired baseline and idle-stretch wired floor for (18, 28] GiB partial-unwire
// projection without double-counting partially wired Metal buffers.
// - Ignores invalid VM samples; skips baseline/floor updates when pending_wired_freed > 0.
// - Active (!unwired_idle): resets idle_wired_min_bytes = UINT64_MAX, and when allow_os_wired_raise
//   && pending_wired_freed == 0 && vm.wired_bytes >= metal_alloc, raises known_os_wired_bytes
//   monotonically upward (active_os_wired = wired - metal_alloc is a lower bound under partial unwire,
//   so it must never reduce known_os_wired_bytes; allow_os_wired_raise=false shields transient external
//   GPU reserves and untracked frees from permanently inflating the baseline).
// - Unwired idle (metal_alloc >= 2 GiB && eff_wired < metal_alloc): lowers idle_wired_min_bytes = min(...)
//   so subsequent wired jumps from concurrent GPU/kernel workloads while still idle are detected.
inline void metal_aimd_observe_os_wired_calc(uint64_t& known_os_wired_bytes,
                                             uint64_t& idle_wired_min_bytes,
                                             const MetalVmSample& vm,
                                             size_t metal_allocated_bytes,
                                             uint64_t pending_wired_freed,
                                             bool allow_os_wired_raise = true) noexcept {
    if (!vm.valid) return;
    const uint64_t eff_wired = metal_sat_sub_u64(vm.wired_bytes, pending_wired_freed);
    const uint64_t alloc_u64 = uint64_t(metal_allocated_bytes);
    const bool unwired_idle =
        metal_allocated_bytes >= (size_t(2048) << 20) && eff_wired < alloc_u64;
    if (!unwired_idle) {
        idle_wired_min_bytes = UINT64_MAX;
        if (allow_os_wired_raise && pending_wired_freed == 0 && vm.wired_bytes >= alloc_u64) {
            const uint64_t active_os_wired = vm.wired_bytes - alloc_u64;
            known_os_wired_bytes =
                (known_os_wired_bytes == UINT64_MAX)
                    ? active_os_wired
                    : std::max(known_os_wired_bytes, active_os_wired);
        }
    } else if (pending_wired_freed == 0) {
        idle_wired_min_bytes =
            (idle_wired_min_bytes == UINT64_MAX)
                ? eff_wired
                : std::min(idle_wired_min_bytes, eff_wired);
    }
}

// Clamp the initial AIMD cap down to available boot-time host headroom, OS wired+compressor
// budget, and (on <= 18 GiB hosts with >= 4 GiB historical swap) the untrimmed 48% + 256 MiB
// prefill envelope so busy desktops start safely below their swapout knee without boot-to-4K sawtooth.
inline size_t metal_aimd_initial_cap_calc(const MetalAimdEnvelope& env,
                                          size_t boot_eff_proc_fp,
                                          std::optional<uint64_t> boot_avail_aimd,
                                          uint64_t total_ram_bytes = 0,
                                          uint64_t boot_os_wired_plus_comp_bytes = 0,
                                          uint64_t boot_swap_used_bytes = 0) noexcept {
    if (env.start_cap_bytes == SIZE_MAX) return SIZE_MAX;
    size_t cap = std::clamp(env.start_cap_bytes, env.safe_floor_bytes, env.calm_cap_bytes);
    if (boot_avail_aimd) {
        const size_t headroom = metal_clamp_u64_to_sz(
            metal_sat_sub_u64(*boot_avail_aimd, uint64_t(env.host_reserve_bytes)));
        const size_t host_bound = metal_sat_add_sz(boot_eff_proc_fp, headroom);
        const size_t clamped_host = std::max(env.safe_floor_bytes, host_bound);
        cap = std::min(cap, clamped_host);
    }
    if (total_ram_bytes > 0 && boot_os_wired_plus_comp_bytes > 0) {
        const size_t boot_wc_bound = metal_clamp_u64_to_sz(
            metal_sat_sub_u64(metal_pct_u64(total_ram_bytes, 78), boot_os_wired_plus_comp_bytes));
        cap = std::min(cap, std::max(env.safe_floor_bytes, boot_wc_bound));
    }
    if (total_ram_bytes > 0 && total_ram_bytes <= kMetal16GbTierMaxBytes &&
        boot_swap_used_bytes >= (uint64_t(4096) << 20)) {
        const size_t base_small =
            metal_small_ram_cap_for_calc(total_ram_bytes, /*swap_used_bytes=*/0, /*swap_growing=*/false,
                                         kMetalVmPressureNormal);
        if (base_small != SIZE_MAX) {
            const size_t high_swap_bound = metal_sat_add_sz(base_small, kMetalAimdFlatPrefillExtraBytes);
            cap = std::min(cap, std::max(env.safe_floor_bytes, high_swap_bound));
        }
    }
    return std::clamp(cap, env.safe_floor_bytes, env.calm_cap_bytes);
}

enum class MetalAimdSignal : uint8_t {
    Calm,       // Safe for Type 2 AI probe
    Hold,       // Quiet enough to hold & allow Type 1 recovery, pause AI
    Mild,       // Pre-knee dynamic swap/churn or high wired+compressor ratio
    Severe,     // Active swapout growth or severe two-way compressor churn -> fast MD
    Emergency,  // CRITICAL pressure (4) or eff_wired > rec_wset -> immediate hard MD
};

constexpr const char* metal_aimd_signal_name(MetalAimdSignal sig) noexcept {
    switch (sig) {
    case MetalAimdSignal::Calm: return "calm";
    case MetalAimdSignal::Hold: return "hold";
    case MetalAimdSignal::Mild: return "mild";
    case MetalAimdSignal::Severe: return "severe";
    case MetalAimdSignal::Emergency: return "emergency";
    }
    return "hold";
}

constexpr uint64_t kMetalAimdRateWindowMs = 5000;
constexpr uint64_t kMetalAimdSwapWindowMaxMs = 30000;

constexpr long long metal_aimd_signed_mib(int64_t bytes) noexcept {
    return static_cast<long long>(bytes / (int64_t(1) << 20));
}

constexpr int64_t metal_aimd_signed_diff_u64(uint64_t cur, uint64_t prev) noexcept {
    constexpr uint64_t kMaxI64 = static_cast<uint64_t>(INT64_MAX);
    if (cur >= prev) {
        const uint64_t d = cur - prev;
        return d >= kMaxI64 ? INT64_MAX : static_cast<int64_t>(d);
    }
    const uint64_t d = prev - cur;
    return d >= kMaxI64 ? -INT64_MAX : -static_cast<int64_t>(d);
}

// Scale a counter delta observed over dt_ms to an equivalent kMetalAimdRateWindowMs (5s) rate:
// - dt_ms <= window_ms (including 0): return raw delta unchanged so bursts fire immediately on
//   500ms/1s polls while sustained rates accumulate cleanly across the 5s window.
// - dt_ms > window_ms: overflow-safe floor(delta * window_ms / dt_ms).
constexpr uint64_t metal_aimd_scale_rate_u64(uint64_t delta,
                                             uint64_t dt_ms,
                                             uint64_t window_ms = kMetalAimdRateWindowMs) noexcept {
    if (delta == 0 || dt_ms <= window_ms || window_ms == 0) return delta;
    const uint64_t q = delta / dt_ms;
    const uint64_t r = delta % dt_ms;
    const uint64_t q_part = q > UINT64_MAX / window_ms ? UINT64_MAX : q * window_ms;
    const uint64_t r_part =
        (r <= UINT64_MAX / window_ms)
            ? (r * window_ms) / dt_ms
            : (r / (dt_ms / window_ms));
    return metal_sat_add_u64(q_part, r_part);
}

// Compute pending-free-reconciled file-backed availability (UINT64_MAX if file_backed_avail is empty).
inline uint64_t metal_aimd_eff_file_backed_calc(std::optional<uint64_t> file_backed_avail,
                                                uint64_t total_ram,
                                                uint64_t memory_limit_bytes,
                                                const MetalUnreclaimedFree& unreturned) noexcept {
    if (!file_backed_avail) return UINT64_MAX;
    const uint64_t cap_ram =
        (memory_limit_bytes > 0 && (total_ram == 0 || memory_limit_bytes < total_ram))
            ? memory_limit_bytes
            : total_ram;
    const uint64_t sum = metal_sat_add_u64(*file_backed_avail, unreturned.total_bytes());
    return cap_ram > 0 ? std::min(sum, cap_ram) : sum;
}

struct MetalAimdTelemetry {
    const char* sub_reason = "hold";
    uint64_t dt_ms = 0;
    uint64_t wired_bytes = 0;          // eff_wired (after pending wired free)
    uint64_t comp_pool_bytes = 0;      // vm.compressor_bytes
    uint32_t wc_pct = 0;               // (eff_wired + comp_pool) * 100 / total_ram
    uint64_t reclaimable_bytes = 0;    // vm.reclaimable_bytes
    uint64_t file_backed_bytes = 0;    // reconciled eff_file_backed (0 if unavailable)
    uint64_t dso_bytes = 0;            // 5s-scaled swapout step
    uint64_t win_so_bytes = 0;         // rolling 30s swapout window delta (0 if expired)
    int64_t dsw_signed_bytes = 0;      // signed swap_used delta (cur - prev)
    uint64_t dsw_u_bytes = 0;          // 5s-scaled positive swap_used delta
    uint64_t win_sw_u_bytes = 0;       // rolling 30s positive swap_used window delta (0 if expired)
    uint64_t dco_bytes = 0;            // 5s-scaled compressions step
    uint64_t ddc_bytes = 0;            // 5s-scaled decompressions step
    int64_t dcn_signed_bytes = 0;      // signed comp_pool delta (cur - prev)
    bool unwired_idle = false;
    bool wakeup_rewire = false;
    bool heavy_severe = false;
    bool mild_dynamic = false;
    size_t metal_allocated_bytes = 0;
};

// 5-level pressure classifier with full diagnostic telemetry:
// - Requires net swap_used growth (dsw_u / win_sw_u) alongside swapouts to reject XNU swap-file compaction.
// - Detects XNU unwired-idle (metal_allocated >= 2 GiB && eff_wired < metal_allocated) and wakeup rewire
//   (unwired_idle -> active transition or decomp_ops >= 512 MiB && comp_pool_drop >= decomp_ops / 2) to
//   prevent false MD cascades while idle or waking up, while still catching Emergency (CRITICAL/W_rec)
//   and idle host squeezes.
// - Replaces one-way compression triggers with genuine two-way churn (comp_ops && decomp_ops) gated on
//   real memory pressure (WARN, tight file-backed headroom, or high wired+compressor ratio >= 73%/75%),
//   and separates dynamic Mild triggers (mild-swap/mild-churn) from static wc% Mild triggers.
inline MetalAimdSignal metal_aimd_classify_with_telemetry_calc(
    const MetalVmSample& vm,
    uint64_t prev_swapout,
    uint64_t swapout_window_base,
    uint64_t prev_comp_ops,
    uint64_t prev_decomp_ops,
    uint64_t prev_comp_pool,
    uint64_t total_ram,
    uint64_t rec_wset,
    uint64_t pending_wired_freed,
    uint64_t dt_ms,
    uint64_t prev_swap_used,
    uint64_t swap_used_win_base,
    uint64_t swapout_win_elapsed_ms,
    size_t metal_allocated_bytes,
    uint64_t eff_file_backed_bytes,
    size_t host_reserve_bytes,
    MetalAimdTelemetry& tel,
    bool was_unwired_idle = false,
    uint64_t known_os_wired_bytes = UINT64_MAX,
    uint64_t idle_wired_min_bytes = UINT64_MAX) noexcept {
    tel = MetalAimdTelemetry{};
    tel.dt_ms = dt_ms;
    tel.metal_allocated_bytes = metal_allocated_bytes;
    tel.file_backed_bytes = (eff_file_backed_bytes != UINT64_MAX) ? eff_file_backed_bytes : 0;

    const auto finish = [&](MetalAimdSignal sig, const char* sub, bool is_mild_dyn = false) noexcept {
        tel.sub_reason = sub;
        tel.mild_dynamic = is_mild_dyn;
        return sig;
    };

    const uint64_t eff_wired = vm.valid ? metal_sat_sub_u64(vm.wired_bytes, pending_wired_freed) : 0;
    const uint32_t eff_pressure = metal_effective_pressure(vm.pressure_level, vm.valid);
    const uint64_t pinned_plus_comp = vm.valid ? metal_sat_add_u64(eff_wired, vm.compressor_bytes) : 0;

    const uint64_t raw_swapout_step =
        (vm.valid && prev_swapout != UINT64_MAX && vm.swapout_bytes > prev_swapout)
            ? (vm.swapout_bytes - prev_swapout)
            : 0;
    const uint64_t dso = metal_aimd_scale_rate_u64(raw_swapout_step, dt_ms);

    const uint64_t raw_swap_used_pos =
        (vm.valid && prev_swap_used != UINT64_MAX && vm.swap_used_bytes > prev_swap_used)
            ? (vm.swap_used_bytes - prev_swap_used)
            : 0;
    const uint64_t dsw_u = metal_aimd_scale_rate_u64(raw_swap_used_pos, dt_ms);

    const bool win_valid = (swapout_win_elapsed_ms <= kMetalAimdSwapWindowMaxMs);
    const uint64_t win_so =
        (vm.valid && win_valid && swapout_window_base != UINT64_MAX && vm.swapout_bytes > swapout_window_base)
            ? (vm.swapout_bytes - swapout_window_base)
            : 0;
    const uint64_t win_sw_u =
        (vm.valid && win_valid && swap_used_win_base != UINT64_MAX && vm.swap_used_bytes > swap_used_win_base)
            ? (vm.swap_used_bytes - swap_used_win_base)
            : 0;

    const uint64_t raw_comp_ops_step =
        (vm.valid && prev_comp_ops != UINT64_MAX && vm.compressions_bytes > prev_comp_ops)
            ? (vm.compressions_bytes - prev_comp_ops)
            : 0;
    const uint64_t comp_ops_step = metal_aimd_scale_rate_u64(raw_comp_ops_step, dt_ms);

    const uint64_t raw_decomp_ops_step =
        (vm.valid && prev_decomp_ops != UINT64_MAX && vm.decompressions_bytes > prev_decomp_ops)
            ? (vm.decompressions_bytes - prev_decomp_ops)
            : 0;
    const uint64_t decomp_ops_step = metal_aimd_scale_rate_u64(raw_decomp_ops_step, dt_ms);

    const uint64_t raw_comp_pool_drop =
        (vm.valid && prev_comp_pool != UINT64_MAX && prev_comp_pool > vm.compressor_bytes)
            ? (prev_comp_pool - vm.compressor_bytes)
            : 0;
    const uint64_t comp_pool_drop = metal_aimd_scale_rate_u64(raw_comp_pool_drop, dt_ms);

    const bool fb_tight =
        (eff_file_backed_bytes != UINT64_MAX) &&
        (eff_file_backed_bytes < metal_sat_add_u64(uint64_t(host_reserve_bytes), uint64_t(512) << 20));
    const bool fb_below_reserve =
        (eff_file_backed_bytes != UINT64_MAX) &&
        (eff_file_backed_bytes < uint64_t(host_reserve_bytes));
    const bool unwired_idle =
        vm.valid && metal_allocated_bytes >= (size_t(2048) << 20) && eff_wired < uint64_t(metal_allocated_bytes);
    const bool wakeup_transition = vm.valid && was_unwired_idle && !unwired_idle;
    const bool wakeup_rewire =
        wakeup_transition ||
        ((decomp_ops_step >= (uint64_t(512) << 20)) && (comp_pool_drop >= decomp_ops_step / 2));
    const bool churn_pressure_gate =
        (eff_pressure >= kMetalVmPressureWarn || fb_tight ||
         (total_ram > 0 && pinned_plus_comp >= metal_pct_u64(total_ram, 73)));
    const bool mild_churn_pressure_gate =
        (eff_pressure >= kMetalVmPressureWarn || fb_tight ||
         (total_ram > 0 && pinned_plus_comp >= metal_pct_u64(total_ram, 75)));
    const bool heavy_severe =
        (dso > (uint64_t(256) << 20) && dsw_u > (uint64_t(192) << 20)) ||
        (std::min(comp_ops_step, decomp_ops_step) >= (uint64_t(4096) << 20) && !wakeup_rewire && churn_pressure_gate);

    if (vm.valid) {
        tel.wired_bytes = eff_wired;
        tel.comp_pool_bytes = vm.compressor_bytes;
        tel.reclaimable_bytes = vm.reclaimable_bytes;
        if (total_ram > 0) {
            const uint64_t ram_mib = std::max<uint64_t>(1, total_ram >> 20);
            const uint64_t wc_mib = pinned_plus_comp >> 20;
            tel.wc_pct = static_cast<uint32_t>(std::min<uint64_t>(999, (wc_mib * 100) / ram_mib));
        }
        tel.dso_bytes = dso;
        tel.win_so_bytes = win_so;
        tel.dsw_signed_bytes =
            (prev_swap_used != UINT64_MAX) ? metal_aimd_signed_diff_u64(vm.swap_used_bytes, prev_swap_used) : 0;
        tel.dsw_u_bytes = dsw_u;
        tel.win_sw_u_bytes = win_sw_u;
        tel.dco_bytes = comp_ops_step;
        tel.ddc_bytes = decomp_ops_step;
        tel.dcn_signed_bytes =
            (prev_comp_pool != UINT64_MAX) ? metal_aimd_signed_diff_u64(vm.compressor_bytes, prev_comp_pool) : 0;
        tel.unwired_idle = unwired_idle;
        tel.wakeup_rewire = wakeup_rewire;
        tel.heavy_severe = heavy_severe;
    }

    // 1. Emergency (NEVER gated by unwired_idle).
    if (vm.pressure_level >= kMetalVmPressureCritical || eff_pressure >= kMetalVmPressureCritical) {
        return finish(MetalAimdSignal::Emergency, "crit");
    }
    if (vm.valid && rec_wset > 0 && eff_wired > rec_wset) {
        return finish(MetalAimdSignal::Emergency, "wrec");
    }

    // 2. Fail-closed Hold if VM stats or total RAM are unavailable.
    if (!vm.valid || total_ram == 0) {
        return finish(MetalAimdSignal::Hold, "vm-invalid");
    }

    const uint64_t calm_wc_limit = metal_pct_u64(total_ram, eff_pressure >= kMetalVmPressureWarn ? 70 : 76);
    const bool use_os_wired_proj =
        unwired_idle && metal_aimd_is_24gb_band(total_ram) && known_os_wired_bytes != UINT64_MAX;
    uint64_t projected_wired = eff_wired;
    if (unwired_idle) {
        if (use_os_wired_proj) {
            const uint64_t idle_ext_wired_growth =
                (was_unwired_idle && idle_wired_min_bytes != UINT64_MAX && eff_wired > idle_wired_min_bytes)
                    ? (eff_wired - idle_wired_min_bytes)
                    : 0;
            const uint64_t eff_os_wired =
                std::min(eff_wired, metal_sat_add_u64(known_os_wired_bytes, idle_ext_wired_growth));
            projected_wired = std::max(eff_wired, metal_sat_add_u64(eff_os_wired, uint64_t(metal_allocated_bytes)));
        } else {
            projected_wired = metal_sat_add_u64(eff_wired, uint64_t(metal_allocated_bytes));
        }
    }
    const uint64_t projected_wc = metal_sat_add_u64(projected_wired, vm.compressor_bytes);
    const bool calm_metrics =
        eff_pressure != 0 && dso <= (uint64_t(8) << 20) && dsw_u <= (uint64_t(8) << 20) &&
        comp_ops_step < (uint64_t(256) << 20) && decomp_ops_step < (uint64_t(256) << 20) &&
        projected_wc < calm_wc_limit;

    // 3. XNU unwired-idle: reject benign idle unwire/compaction noise while preserving real host squeeze.
    if (unwired_idle) {
        const bool idle_squeeze =
            (fb_below_reserve &&
             ((dso > (uint64_t(64) << 20) && dsw_u > (uint64_t(48) << 20)) ||
              win_sw_u > (uint64_t(96) << 20))) ||
            ((fb_below_reserve || eff_pressure >= kMetalVmPressureWarn) &&
             ((dso > (uint64_t(128) << 20) && dsw_u > (uint64_t(96) << 20)) ||
              (win_so > (uint64_t(192) << 20) && win_sw_u > (uint64_t(128) << 20))));
        if (idle_squeeze) return finish(MetalAimdSignal::Severe, "idle-host-squeeze");
        if (calm_metrics) return finish(MetalAimdSignal::Calm, "idle-calm");
        return finish(MetalAimdSignal::Hold, "unwired-idle");
    }

    // 4. Active (!unwired_idle) classification.
    const bool swap_active_step =
        (dso > (uint64_t(128) << 20) && dsw_u > (uint64_t(96) << 20)) ||
        (dso > (uint64_t(64) << 20) && dsw_u > (uint64_t(48) << 20) &&
         (eff_pressure >= kMetalVmPressureWarn || fb_tight));
    if (swap_active_step) return finish(MetalAimdSignal::Severe, "swap-step");

    const bool swap_active_win =
        (win_so > (uint64_t(192) << 20) && win_sw_u > (uint64_t(96) << 20) &&
         (eff_pressure >= kMetalVmPressureWarn || fb_tight));
    if (swap_active_win) return finish(MetalAimdSignal::Severe, "swap-win");

    const bool swap_steady_thrash =
        (dso > (uint64_t(192) << 20) &&
         (prev_swap_used == UINT64_MAX || vm.swap_used_bytes >= prev_swap_used) &&
         decomp_ops_step >= (uint64_t(512) << 20) && !wakeup_rewire);
    if (swap_steady_thrash) return finish(MetalAimdSignal::Severe, "swap-steady");

    const bool two_way_churn_severe =
        (comp_ops_step >= (uint64_t(1536) << 20) && decomp_ops_step >= (uint64_t(1536) << 20) &&
         !wakeup_rewire && churn_pressure_gate);
    if (two_way_churn_severe) return finish(MetalAimdSignal::Severe, "churn");

    if (dso > (uint64_t(24) << 20) && dsw_u > (uint64_t(16) << 20)) {
        return finish(MetalAimdSignal::Mild, "mild-swap", /*is_mild_dyn=*/true);
    }
    if (comp_ops_step >= (uint64_t(768) << 20) && decomp_ops_step >= (uint64_t(512) << 20) &&
        !wakeup_rewire && mild_churn_pressure_gate) {
        return finish(MetalAimdSignal::Mild, "mild-churn", /*is_mild_dyn=*/true);
    }
    if (eff_pressure >= kMetalVmPressureWarn && pinned_plus_comp >= metal_pct_u64(total_ram, 75)) {
        return finish(MetalAimdSignal::Mild, "mild-warn-wc", /*is_mild_dyn=*/false);
    }
    if (pinned_plus_comp >= metal_pct_u64(total_ram, 80)) {
        return finish(MetalAimdSignal::Mild, "mild-wc80", /*is_mild_dyn=*/false);
    }
    if (calm_metrics) return finish(MetalAimdSignal::Calm, "calm");
    return finish(MetalAimdSignal::Hold, wakeup_rewire ? "wakeup-rewire" : "hold");
}

inline MetalAimdSignal metal_aimd_classify_pressure_calc(
    const MetalVmSample& vm,
    uint64_t prev_swapout,
    uint64_t swapout_window_base,
    uint64_t prev_comp_ops,
    uint64_t prev_decomp_ops,
    uint64_t prev_comp_pool,
    uint64_t total_ram,
    uint64_t rec_wset,
    uint64_t pending_wired_freed,
    uint64_t dt_ms = 0,
    uint64_t prev_swap_used = UINT64_MAX,
    uint64_t swap_used_win_base = UINT64_MAX,
    uint64_t swapout_win_elapsed_ms = 0,
    size_t metal_allocated_bytes = 0,
    uint64_t eff_file_backed_bytes = UINT64_MAX,
    size_t host_reserve_bytes = 0,
    const char** sub_reason_out = nullptr,
    bool was_unwired_idle = false,
    uint64_t known_os_wired_bytes = UINT64_MAX,
    uint64_t idle_wired_min_bytes = UINT64_MAX) noexcept {
    MetalAimdTelemetry tel{};
    const MetalAimdSignal sig = metal_aimd_classify_with_telemetry_calc(
        vm, prev_swapout, swapout_window_base, prev_comp_ops, prev_decomp_ops, prev_comp_pool,
        total_ram, rec_wset, pending_wired_freed, dt_ms, prev_swap_used, swap_used_win_base,
        swapout_win_elapsed_ms, metal_allocated_bytes, eff_file_backed_bytes, host_reserve_bytes,
        tel, was_unwired_idle, known_os_wired_bytes, idle_wired_min_bytes);
    if (sub_reason_out) *sub_reason_out = tel.sub_reason;
    return sig;
}

struct MetalAimdCalmSwapoutState {
    uint64_t swapout_window_base_bytes = UINT64_MAX;
    uint64_t swap_used_window_base_bytes = UINT64_MAX;
    uint64_t window_start_ms = UINT64_MAX;
    int calm_samples = 0;
    uint64_t calm_last_ms = UINT64_MAX;
};

// Advance calm-plateau rebaselining for AIMD swapout/swap_used rolling windows (100% decoupled from
// static historical vm.swap_used_bytes level). Requires both dso <= 8 MiB and dsw_u <= 8 MiB under
// non-critical pressure and resets after 1 calm 5s window (>= sample_spacing_ms).
inline bool metal_aimd_step_calm_swapout_rebaseline_calc(
    MetalAimdCalmSwapoutState& st,
    const MetalVmSample& vm,
    uint64_t prev_swapout,
    uint64_t now_ms,
    uint64_t sample_spacing_ms,
    uint64_t rate_dt_ms = 0,
    uint64_t prev_swap_used = UINT64_MAX) noexcept {
    if (!vm.valid) {
        st.calm_samples = 0;
        st.calm_last_ms = UINT64_MAX;
        return false;
    }
    if (st.swapout_window_base_bytes != UINT64_MAX && vm.swapout_bytes < st.swapout_window_base_bytes) {
        st.swapout_window_base_bytes = vm.swapout_bytes;
    }
    if (st.swap_used_window_base_bytes != UINT64_MAX && vm.swap_used_bytes < st.swap_used_window_base_bytes) {
        st.swap_used_window_base_bytes = vm.swap_used_bytes;
    }
    const uint32_t eff_pressure = metal_effective_pressure(vm.pressure_level, vm.valid);
    const bool need_rebaseline =
        (st.swapout_window_base_bytes != UINT64_MAX && st.swapout_window_base_bytes < vm.swapout_bytes) ||
        (st.swap_used_window_base_bytes != UINT64_MAX && st.swap_used_window_base_bytes < vm.swap_used_bytes);
    if (!need_rebaseline) {
        if (st.swapout_window_base_bytes != UINT64_MAX && st.swap_used_window_base_bytes != UINT64_MAX) {
            st.window_start_ms = now_ms;
        }
        st.calm_samples = 0;
        st.calm_last_ms = UINT64_MAX;
        return false;
    }
    const uint64_t raw_so_step =
        (prev_swapout != UINT64_MAX && vm.swapout_bytes > prev_swapout)
            ? (vm.swapout_bytes - prev_swapout)
            : 0;
    const uint64_t scaled_so_step = metal_aimd_scale_rate_u64(raw_so_step, rate_dt_ms);
    const uint64_t raw_sw_u_step =
        (prev_swap_used != UINT64_MAX && vm.swap_used_bytes > prev_swap_used)
            ? (vm.swap_used_bytes - prev_swap_used)
            : 0;
    const uint64_t scaled_sw_u_step = metal_aimd_scale_rate_u64(raw_sw_u_step, rate_dt_ms);
    const bool swapout_calm =
        need_rebaseline && prev_swapout != UINT64_MAX &&
        scaled_so_step <= (uint64_t(8) << 20) && scaled_sw_u_step <= (uint64_t(8) << 20);
    if (swapout_calm && eff_pressure < kMetalVmPressureCritical) {
        bool ready =
            (sample_spacing_ms > 0 && rate_dt_ms >= sample_spacing_ms &&
             raw_so_step <= (uint64_t(8) << 20) && raw_sw_u_step <= (uint64_t(8) << 20));
        if (!ready) {
            if (st.calm_samples == 0) {
                st.calm_samples = 1;
                st.calm_last_ms = now_ms;
            } else if (now_ms < st.calm_last_ms || (now_ms - st.calm_last_ms) >= sample_spacing_ms) {
                ready = true;
            }
        }
        if (ready) {
            st.swapout_window_base_bytes = vm.swapout_bytes;
            st.swap_used_window_base_bytes = vm.swap_used_bytes;
            st.window_start_ms = now_ms;
            st.calm_samples = 0;
            st.calm_last_ms = UINT64_MAX;
            return true;
        }
    } else {
        st.calm_samples = 0;
        st.calm_last_ms = UINT64_MAX;
    }
    return false;
}

// Smooth continuous host availability under AIMD UMA (eliminates the legacy 55%/65% step cliff).
// Strictly falls back to reconciled file-backed availability on Severe/Emergency, !vm.valid,
// eff_wired > rec_wset, or when a cgroup memory_limit_bytes > 0 is active.
inline std::optional<uint64_t> metal_aimd_avail_from_vm_calc(
    std::optional<uint64_t> file_backed_avail,
    uint64_t total_ram,
    uint64_t rec_wset,
    const MetalVmSample& vm,
    const MetalPendingFreeSnapshot& pending,
    MetalAimdSignal signal,
    uint64_t memory_limit_bytes = 0) noexcept {
    if (!file_backed_avail) return std::nullopt;
    const MetalUnreclaimedFree unreturned = metal_unreclaimed_free_split_calc(pending, file_backed_avail, vm);
    const uint64_t cap_ram =
        (memory_limit_bytes > 0 && (total_ram == 0 || memory_limit_bytes < total_ram))
            ? memory_limit_bytes
            : total_ram;
    const auto sat_cap = [cap_ram](uint64_t a, uint64_t b) noexcept -> uint64_t {
        const uint64_t sum = metal_sat_add_u64(a, b);
        return cap_ram > 0 ? std::min(sum, cap_ram) : sum;
    };
    const uint64_t eff_file = sat_cap(*file_backed_avail, unreturned.total_bytes());
    if (memory_limit_bytes > 0 || total_ram == 0 || !vm.valid ||
        signal == MetalAimdSignal::Emergency || signal == MetalAimdSignal::Severe) {
        return eff_file;
    }
    const uint64_t eff_wired = metal_sat_sub_u64(vm.wired_bytes, unreturned.wired_bytes);
    if (rec_wset > 0 && eff_wired > rec_wset) {
        return eff_file;
    }
    const uint64_t eff_reclaim = sat_cap(vm.reclaimable_bytes, unreturned.total_bytes());
    const uint64_t non_pinned = metal_sat_sub_u64(total_ram, metal_sat_add_u64(eff_wired, vm.compressor_bytes));
    const uint64_t reclaim_eff =
        (signal == MetalAimdSignal::Mild)
            ? metal_sat_add_u64(eff_file, metal_sat_sub_u64(eff_reclaim, eff_file) / 2)
            : std::max(eff_file, eff_reclaim);
    return std::min(non_pinned, reclaim_eff);
}

// Compute how much of THIS process's just-freed allocations (self wired + self pageable; NEVER
// external_wired_freed_bytes from another process) XNU has not yet subtracted from ri_phys_footprint.
inline uint64_t metal_unreclaimed_self_fp_bytes_calc(const MetalPendingFreeSnapshot& pending,
                                                     const MetalVmSample& cur_vm) noexcept {
    const uint64_t self_freed =
        metal_sat_add_u64(uint64_t(pending.freed_bytes), uint64_t(pending.pageable_freed_bytes));
    if (self_freed == 0) return 0;
    const uint64_t fp_drop =
        (pending.pre_vm.proc_phys_footprint_valid && cur_vm.proc_phys_footprint_valid)
            ? metal_sat_sub_u64(pending.pre_vm.proc_phys_footprint_bytes, cur_vm.proc_phys_footprint_bytes)
            : 0;
    return metal_sat_sub_u64(self_freed, fp_drop);
}

// Reconcile pending-free bytes against XNU's lagging ri_phys_footprint so just-freed self Metal slabs
// and host allocations are credited immediately without under-counting tracked engine allocations.
inline size_t metal_aimd_eff_proc_fp_calc(size_t metal_allocated_bytes,
                                          size_t host_footprint_bytes,
                                          uint64_t proc_fp_bytes,
                                          bool proc_fp_valid,
                                          uint64_t pending_unreclaimed_self_fp_bytes) noexcept {
    const size_t tracked = metal_sat_add_sz(metal_allocated_bytes, host_footprint_bytes);
    if (!proc_fp_valid || proc_fp_bytes == 0) return tracked;
    const size_t reconciled_fp = metal_clamp_u64_to_sz(
        metal_sat_sub_u64(proc_fp_bytes, pending_unreclaimed_self_fp_bytes));
    return std::max(tracked, reconciled_fp);
}

inline size_t metal_aimd_eff_proc_fp_calc(size_t metal_allocated_bytes,
                                          size_t host_footprint_bytes,
                                          const MetalVmSample& cur_vm,
                                          const MetalPendingFreeSnapshot& pending) noexcept {
    const uint64_t unreturned_self_fp = metal_unreclaimed_self_fp_bytes_calc(pending, cur_vm);
    return metal_aimd_eff_proc_fp_calc(
        metal_allocated_bytes, host_footprint_bytes,
        cur_vm.proc_phys_footprint_bytes, cur_vm.proc_phys_footprint_valid, unreturned_self_fp);
}

// AIMD rekeep() / pool_reseed() admission gate (decoupled from legacy 55%/65% wired+comp cliff).
inline bool metal_aimd_pool_reseed_allowed_calc(bool vm_valid,
                                                MetalAimdSignal sig,
                                                bool in_place,
                                                size_t avail,
                                                size_t min_free,
                                                const char** deny_reason = nullptr) noexcept {
    const auto deny = [&](const char* why) noexcept {
        if (deny_reason) *deny_reason = why;
        return false;
    };
    if (!vm_valid) return deny("vm-unavailable");
    if (sig == MetalAimdSignal::Emergency || sig == MetalAimdSignal::Severe) {
        return deny("aimd-pressure");
    }
    if (sig == MetalAimdSignal::Mild) {
        if (!in_place) return deny("aimd-mild-pressure");
    } else if (!in_place && avail < min_free) {
        return deny("low-host-ram");
    }
    if (deny_reason) *deny_reason = nullptr;
    return true;
}

inline size_t metal_aimd_used_non_cache_calc(size_t eff_proc_fp_bytes,
                                             size_t held_cache_bytes,
                                             size_t metal_allocated_bytes,
                                             size_t host_footprint_bytes) noexcept {
    const size_t tracked_non_cache =
        metal_sat_add_sz(metal_sat_sub_sz(metal_allocated_bytes, held_cache_bytes), host_footprint_bytes);
    return std::max(tracked_non_cache, metal_sat_sub_sz(eff_proc_fp_bytes, held_cache_bytes));
}

// Temporary AIMD cap during active prompt prefill (in_read_ && metal_prompt_active_ or STRATA_METAL_HK_FLAT_PREFILL):
// holds peak prefill working set (scratch + MMQ + flat KV + h_res + agg_*) near untrimmed 48% + 256 MiB
// so 4K..200K prompts do not overshoot into XNU swapout spikes, then rebounds immediately to full
// aimd_cap_bytes once prompt buffers release at end_read().
constexpr size_t metal_aimd_effective_cap_calc(size_t aimd_cap_bytes,
                                               size_t small_ram_cap_bytes,
                                               bool prompt_prefill_active) noexcept {
    if (!prompt_prefill_active || aimd_cap_bytes == SIZE_MAX || small_ram_cap_bytes == SIZE_MAX) {
        return aimd_cap_bytes;
    }
    return std::min(aimd_cap_bytes, metal_sat_add_sz(small_ram_cap_bytes, kMetalAimdFlatPrefillExtraBytes));
}

// RAM-tier-aware AIMD cap during active prompt prefill:
// - <= 18 GiB (and unknown total_ram_bytes == 0): preserve exact 48% + 256 MiB prefill clamp.
// - > 18 GiB (e.g. 24 GiB UMA): non-flat prompts follow live aimd_cap_bytes (respecting MD retreats
//   without a 2.0..3.6 GiB cliff against start_cap/calm_cap), while heavy flat prefill smoothly caps
//   at min(aimd_cap_bytes, start_cap_bytes).
constexpr size_t metal_aimd_effective_cap_calc(size_t aimd_cap_bytes,
                                               size_t small_ram_cap_bytes,
                                               bool prompt_prefill_active,
                                               uint64_t total_ram_bytes,
                                               size_t start_cap_bytes,
                                               bool flat_prefill_active) noexcept {
    if (!prompt_prefill_active || aimd_cap_bytes == SIZE_MAX || small_ram_cap_bytes == SIZE_MAX) {
        return aimd_cap_bytes;
    }
    if (total_ram_bytes == 0 || total_ram_bytes <= kMetal16GbTierMaxBytes) {
        return std::min(aimd_cap_bytes, metal_sat_add_sz(small_ram_cap_bytes, kMetalAimdFlatPrefillExtraBytes));
    }
    if (flat_prefill_active && start_cap_bytes != SIZE_MAX) {
        return std::min(aimd_cap_bytes, start_cap_bytes);
    }
    return aimd_cap_bytes;
}

// Conservative unallocated runtime buffer reserves for AIMD partial-cache prediction during load_shape():
// prevents over-estimating available expert-cache room before scratch_, stage_, KV, and draft weights allocate.
constexpr size_t kMetalPredictPendingScratchKvBytes = size_t(768) << 20;
constexpr size_t kMetalPredictPendingStageFallbackBytes = size_t(330) << 20;
constexpr size_t kMetalPredictPendingDrafterBytes = size_t(256) << 20;

constexpr size_t metal_predict_partial_cache_pending_bytes_calc(bool scratch_alloc,
                                                                bool stage_alloc,
                                                                size_t stage_bytes,
                                                                bool drafter_pending) noexcept {
    size_t pending = 0;
    if (!scratch_alloc) pending = metal_sat_add_sz(pending, kMetalPredictPendingScratchKvBytes);
    if (!stage_alloc) {
        pending = metal_sat_add_sz(
            pending, stage_bytes > 0 ? stage_bytes : kMetalPredictPendingStageFallbackBytes);
    }
    if (drafter_pending) pending = metal_sat_add_sz(pending, kMetalPredictPendingDrafterBytes);
    return pending;
}

// Compute AIMD cap-room for partial-cache prediction without double-deducting reserve or external
// reserve (free_b - reserve already enforces --vram-reserve-mib, and eff_cap = active_cap - ext
// already enforces external reserve). Subtracts held_cache_bytes from eff_fp so post-fill queries
// never double-count resident expert slabs.
constexpr size_t metal_predict_partial_cache_cap_room_calc(size_t eff_cap,
                                                           size_t eff_fp,
                                                           size_t held_cache_bytes,
                                                           size_t pending_runtime_bytes) noexcept {
    if (eff_cap == SIZE_MAX) return SIZE_MAX;
    const size_t non_cache_fp = metal_sat_sub_sz(eff_fp, held_cache_bytes);
    const size_t committed = metal_sat_add_sz(non_cache_fp, pending_runtime_bytes);
    return metal_sat_sub_sz(eff_cap, committed);
}

// Compute available expert-cache bytes for AIMD metal_predict_partial_cache():
// - <= 18 GiB (and unknown total_ram_bytes == 0): byte-identical to baseline (no post-fill addback or pending_rt).
// - > 18 GiB (e.g. 24 GiB / 64 GiB UMA): adds held_cache_bytes back to free_b and host_mem on post-fill
//   calls (matching metal_compute_target_cache_bytes()), and deducts unallocated runtime buffers from eff_cap.
inline size_t metal_predict_partial_cache_aimd_avail_calc(size_t free_b,
                                                          size_t reserve,
                                                          std::optional<uint64_t> host_mem,
                                                          size_t host_reserve,
                                                          size_t eff_cap,
                                                          size_t eff_fp,
                                                          size_t held_cache_bytes,
                                                          uint64_t total_ram_bytes,
                                                          size_t pending_runtime_bytes) noexcept {
    const bool gt_18g = total_ram_bytes > kMetal16GbTierMaxBytes;
    const size_t avail_vram = gt_18g ? metal_sat_add_sz(free_b, held_cache_bytes) : free_b;
    size_t avail = metal_sat_sub_sz(avail_vram, reserve);
    if (host_mem) {
        const uint64_t host_total = gt_18g ? metal_sat_add_u64(*host_mem, uint64_t(held_cache_bytes)) : *host_mem;
        const size_t host_room = metal_clamp_u64_to_sz(metal_sat_sub_u64(host_total, uint64_t(host_reserve)));
        avail = std::min(avail, host_room);
    }
    if (eff_cap != SIZE_MAX) {
        const size_t cap_room =
            gt_18g ? metal_predict_partial_cache_cap_room_calc(eff_cap, eff_fp, held_cache_bytes, pending_runtime_bytes)
                   : metal_sat_sub_sz(eff_cap, eff_fp);
        avail = std::min(avail, cap_room);
    }
    return avail;
}

// TTL (ms) for prompt-owned pending-free snapshots under AIMD UMA: bounds XNU ri_phys_footprint
// settlement lag so long multi-minute prefills cannot blind metal_mind_memory() pressure detection.
constexpr uint64_t kMetalPromptPendingFreeTtlMs = 2000;

// Read-side effective pending-free view: hides prompt-owned snapshots once !in_read or TTL has elapsed,
// while passing through all non-prompt MetalPendingFreeGuard snapshots unchanged.
inline MetalPendingFreeSnapshot metal_pending_free_effective_calc(const MetalPendingFreeSnapshot& pending,
                                                                  bool in_read,
                                                                  uint64_t now_ms) noexcept {
    if (!pending.has_pending()) return {};
    if (pending.prompt_owned &&
        (!in_read || now_ms < pending.prompt_ts_ms ||
         (now_ms - pending.prompt_ts_ms) >= kMetalPromptPendingFreeTtlMs)) {
        return {};
    }
    return pending;
}

// Expire or force-clear a prompt-owned pending-free snapshot without touching any snapshot owned
// by an outer MetalPendingFreeGuard (where prompt_owned == false).
inline void metal_prompt_pending_free_expire_calc(MetalPendingFreeSnapshot& pending,
                                                  uint64_t now_ms,
                                                  bool force_clear) noexcept {
    if (!pending.prompt_owned) return;
    if (force_clear || now_ms < pending.prompt_ts_ms ||
        (now_ms - pending.prompt_ts_ms) >= kMetalPromptPendingFreeTtlMs) {
        pending = {};
    }
}

// Net-accounting update for prompt-owned pending-free snapshots inside read():
// maintains the invariant `stale_fp - pending.freed_bytes == tracked` across consecutive shrink + alloc
// operations by adding only excess freed bytes (`actual_freed > allocated_need`) and deducting net
// consumption (`allocated_need > actual_freed`, including `actual_freed == 0`), while never hijacking
// an outer MetalPendingFreeGuard snapshot (`pending.has_pending() && !pending.prompt_owned`).
inline void metal_prompt_pending_free_apply_calc(MetalPendingFreeSnapshot& pending,
                                                 size_t actual_freed_bytes,
                                                 size_t allocated_need_bytes,
                                                 const std::optional<uint64_t>& pre_fb,
                                                 const MetalVmSample& pre_vm,
                                                 uint64_t now_ms) noexcept {
    if (pending.has_pending() && !pending.prompt_owned) return;
    metal_prompt_pending_free_expire_calc(pending, now_ms, /*force_clear=*/false);
    if (actual_freed_bytes > allocated_need_bytes) {
        const size_t net_add = actual_freed_bytes - allocated_need_bytes;
        pending = metal_compose_pending_free_snapshot(
            pending, net_add, /*pageable_freed_bytes=*/0, pre_fb, pre_vm);
        pending.prompt_owned = true;
        pending.prompt_ts_ms = now_ms;
        return;
    }
    const size_t net_consume = allocated_need_bytes - actual_freed_bytes;
    if (pending.prompt_owned && net_consume > 0) {
        pending.freed_bytes = metal_sat_sub_sz(pending.freed_bytes, net_consume);
        if (!pending.has_pending()) {
            pending = {};
        }
    }
}

// Deduct newly-pinned allocations from an active MetalPendingFreeSnapshot, consuming self wired
// `freed_bytes` first and then `pageable_freed_bytes`, clearing the snapshot once exhausted.
inline void metal_pending_free_deduct_bytes(MetalPendingFreeSnapshot& pending,
                                            size_t consumed_bytes) noexcept {
    if (!pending.has_pending() || consumed_bytes == 0) return;
    const size_t use_wired = std::min(pending.freed_bytes, consumed_bytes);
    pending.freed_bytes -= use_wired;
    const size_t rem = consumed_bytes - use_wired;
    const size_t use_pageable = std::min(pending.pageable_freed_bytes, rem);
    pending.pageable_freed_bytes -= use_pageable;
    if (!pending.has_pending()) pending = {};
}

// Two-layer KV admission cap under AIMD UMA: while expert cache is non-empty, enforce active
// cap_bytes so expert slabs evict cleanly; once held_cache_bytes == 0, relax the soft cap to
// calm_cap so only hard OS/hardware limits can reject KV growth.
inline size_t metal_aimd_kv_admission_cap_calc(const MetalAimdEnvelope& env,
                                               size_t active_cap_bytes,
                                               size_t external_reserve_bytes,
                                               size_t held_cache_bytes) noexcept {
    const size_t base_cap =
        held_cache_bytes > 0 ? active_cap_bytes : std::max(active_cap_bytes, env.calm_cap_bytes);
    return metal_effective_small_cap_calc(base_cap, external_reserve_bytes);
}

// Lagging-wired credit on elastic vision teardown under AIMD UMA (decoupled from static swap_used_bytes).
inline size_t metal_aimd_vision_return_bytes_calc(size_t old_ext,
                                                  size_t new_ext,
                                                  bool vision_return,
                                                  bool vm_valid,
                                                  MetalAimdSignal signal,
                                                  bool has_pre_vision_vm,
                                                  uint64_t pre_vision_wired_bytes,
                                                  uint64_t post_exit_wired_bytes) noexcept {
    if (!vision_return || old_ext <= new_ext || !vm_valid) return 0;
    if (signal != MetalAimdSignal::Calm && signal != MetalAimdSignal::Hold) return 0;
    if (!has_pre_vision_vm || post_exit_wired_bytes <= pre_vision_wired_bytes) return 0;
    const uint64_t wired_delta = post_exit_wired_bytes - pre_vision_wired_bytes;
    const size_t max_return = old_ext - new_ext;
    return wired_delta < uint64_t(max_return) ? size_t(wired_delta) : max_return;
}

constexpr uint64_t kMetal24GbAiActiveCeilingPct = 60;
constexpr uint64_t kMetal24GbAiPromptMarginBytes = uint64_t(1024) << 20;

// Dynamic AI probe ceiling for the (18, 28] GiB UMA band (e.g. 24 GiB Apple Silicon):
// - Outside (18, 28] GiB (including total_ram_bytes == 0, <= 18 GiB, and > 28 GiB): byte-identical calm_cap_bytes.
// - While active (!unwired_idle): allow at most +1 AI step above start_cap, bounded by 60% of total RAM
//   (14,602 MiB on 24 GiB M3, strictly below the 15,114 MiB desktop swap cliff), without altering calm_cap_bytes.
// - While unwired_idle: cap AI at min(start_cap_bytes, active_cap) so idle desktop polls never climb blindly
//   above start_cap or above the 60% active ceiling (preserving lo <= idle <= active <= calm_cap monotonicity
//   even if iogpu.wired_limit_mb pushes start_cap > 60%(total_ram)), while still allowing recovery up to it.
inline size_t metal_aimd_ai_ceiling_calc(const MetalAimdEnvelope& env,
                                         uint64_t total_ram_bytes,
                                         bool unwired_idle) noexcept {
    if (env.calm_cap_bytes == SIZE_MAX || !metal_aimd_is_24gb_band(total_ram_bytes)) {
        return env.calm_cap_bytes;
    }
    const size_t lo = std::min(env.safe_floor_bytes, env.calm_cap_bytes);
    const size_t active_cap = std::min(
        metal_sat_add_sz(env.start_cap_bytes, env.ai_step_bytes),
        metal_clamp_u64_to_sz(metal_pct_u64(total_ram_bytes, kMetal24GbAiActiveCeilingPct)));
    const size_t raw_cap = unwired_idle ? std::min(env.start_cap_bytes, active_cap) : active_cap;
    return std::clamp(raw_cap, lo, env.calm_cap_bytes);
}

struct MetalAimdState {
    bool initialized = false;
    size_t cap_bytes = SIZE_MAX;        // Current dynamic cap on eff_proc_fp
    size_t ssthresh_bytes = SIZE_MAX;   // Learned safe knee ceiling
    uint32_t calm_streak = 0;           // Consecutive spaced Calm samples
    uint64_t last_calm_ms = UINT64_MAX; // Spacing timer for calm_streak
    uint64_t backoff_until_ms = 0;      // Do not AI before this timestamp
    uint32_t md_streak = 0;             // Consecutive MD events for backoff & ssthresh latching
    uint64_t last_md_ms = UINT64_MAX;   // Timestamp of most recent MD (inter-MD refractory settling)
    bool idle_ai_pending = false;       // At most 1 unverified AI step while unwired_idle
    bool streak_self_caused = false;    // True if any MD in the current md_streak had proc_fp_growing
    uint64_t known_os_wired_bytes = UINT64_MAX;  // Monotonic OS wired floor seeded at boot, raised on active obs
    uint64_t idle_wired_min_bytes = UINT64_MAX;  // Min eff_wired in current continuous unwired_idle stretch
};

// Seed OS wired baseline at AIMD init (before GPU submits wire shared buffers): vm.wired_bytes directly
// bounds os_wired without subtracting unwired boot allocations, and clears idle_wired_min_bytes.
inline void metal_aimd_seed_boot_os_wired_calc(MetalAimdState& st, const MetalVmSample& vm) noexcept {
    st.known_os_wired_bytes = vm.valid ? vm.wired_bytes : UINT64_MAX;
    st.idle_wired_min_bytes = UINT64_MAX;
}

struct MetalAimdStepInput {
    MetalAimdEnvelope env{};
    MetalAimdSignal signal = MetalAimdSignal::Hold;
    size_t eff_proc_fp = 0;
    bool proc_fp_growing = false;
    std::optional<uint64_t> avail_aimd_bytes;
    uint64_t swapout_step_bytes = 0;
    uint64_t swapout_win_bytes = 0;
    uint64_t swap_used_win_bytes = 0;
    uint64_t now_ms = 0;
    uint64_t sample_spacing_ms = 5000;
    bool mid_gen = false;
    bool allow_grow = true;
    bool all_cached = false;
    size_t external_reserve_bytes = 0;
    bool heavy_severe = false;
    bool mild_dynamic = false;
    bool unwired_idle = false;
    uint64_t eff_file_backed_bytes = UINT64_MAX;
    uint64_t total_ram_bytes = 0;
};

struct MetalAimdStepResult {
    bool cap_changed = false;
    bool cap_decreased = false;
    bool cap_increased = false;
    bool bypass_cooldown = false;
    bool allow_midgen_shrink = false;
    size_t prev_cap_bytes = SIZE_MAX;
    size_t new_cap_bytes = SIZE_MAX;
    const char* reason = "aimd-hold";
};

inline MetalAimdStepResult metal_aimd_step_calc(MetalAimdState& st,
                                                const MetalAimdStepInput& in) noexcept {
    MetalAimdStepResult res{};
    if (in.env.calm_cap_bytes == SIZE_MAX) {
        res.prev_cap_bytes = st.cap_bytes;
        res.new_cap_bytes = st.cap_bytes;
        res.reason = "aimd-unbounded";
        return res;
    }
    if (!st.initialized) {
        st.initialized = true;
        st.cap_bytes = std::clamp(in.env.start_cap_bytes, in.env.safe_floor_bytes, in.env.calm_cap_bytes);
        st.ssthresh_bytes = in.env.calm_cap_bytes;
    }
    st.cap_bytes = std::clamp(st.cap_bytes, in.env.safe_floor_bytes, in.env.calm_cap_bytes);
    st.ssthresh_bytes = std::clamp(st.ssthresh_bytes, in.env.safe_floor_bytes, in.env.calm_cap_bytes);
    if (!in.unwired_idle) {
        st.idle_ai_pending = false;
    }

    const size_t prev_cap = st.cap_bytes;
    const uint32_t prev_md_streak = st.md_streak;
    res.prev_cap_bytes = prev_cap;

    // Eliminate ref_fp cushion amplification: anchor to st.cap_bytes unless slack > 512 MiB.
    const size_t anchor =
        (in.eff_proc_fp < st.cap_bytes && (st.cap_bytes - in.eff_proc_fp) > (size_t(512) << 20))
            ? std::max(in.eff_proc_fp, in.env.safe_floor_bytes)
            : st.cap_bytes;
    const size_t span = metal_sat_sub_sz(anchor, in.env.safe_floor_bytes);
    const auto in_md_refractory = [&](uint64_t window_ms) noexcept {
        return st.last_md_ms != UINT64_MAX && in.now_ms >= st.last_md_ms &&
               (in.now_ms - st.last_md_ms) < window_ms;
    };
    const bool self_caused = in.proc_fp_growing || st.streak_self_caused;
    const auto update_ssthresh = [&](size_t latch_cap) noexcept {
        if (self_caused || prev_md_streak >= 2u) {
            st.ssthresh_bytes = std::min(st.ssthresh_bytes, latch_cap);
        } else if (prev_md_streak == 0u) {
            st.ssthresh_bytes = std::min(st.ssthresh_bytes, prev_cap);
        }
        st.streak_self_caused = self_caused;
    };

    switch (in.signal) {
    case MetalAimdSignal::Emergency: {
        // Emergency ALWAYS bypasses the inter-MD refractory window.
        const size_t cut = std::max<size_t>(size_t(1024) << 20, span / 2);
        st.cap_bytes = std::max(in.env.safe_floor_bytes, metal_sat_sub_sz(anchor, cut));
        update_ssthresh(metal_sat_add_sz(st.cap_bytes, size_t(256) << 20));
        st.calm_streak = 0;
        st.last_calm_ms = UINT64_MAX;
        st.md_streak = std::min<uint32_t>(prev_md_streak + 1u, 3u);
        st.last_md_ms = in.now_ms;
        st.idle_ai_pending = false;
        const uint64_t bo_ms = st.md_streak >= 2u ? uint64_t(60000) : uint64_t(30000);
        st.backoff_until_ms = std::max(st.backoff_until_ms, metal_sat_add_u64(in.now_ms, bo_ms));
        res.bypass_cooldown = true;
        res.allow_midgen_shrink = true;
        res.reason = "aimd-emergency";
        break;
    }
    case MetalAimdSignal::Severe: {
        st.calm_streak = 0;
        st.last_calm_ms = UINT64_MAX;
        const uint64_t ref_ms = in.heavy_severe ? uint64_t(5000) : uint64_t(10000);
        if (in_md_refractory(ref_ms)) {
            res.reason = "aimd-md-refractory";
            break;
        }
        const size_t span_35 = (span / 100) * 35 + ((span % 100) * 35) / 100;
        const size_t cut = in.heavy_severe
                               ? std::max<size_t>(size_t(768) << 20, span_35)
                               : std::max<size_t>(size_t(512) << 20, span / 4);
        st.cap_bytes = std::max(in.env.safe_floor_bytes, metal_sat_sub_sz(anchor, cut));
        update_ssthresh(st.cap_bytes);
        st.md_streak = std::min<uint32_t>(prev_md_streak + 1u, 3u);
        st.last_md_ms = in.now_ms;
        st.idle_ai_pending = false;
        const uint64_t bo_ms = st.md_streak >= 2u ? uint64_t(40000) : uint64_t(20000);
        st.backoff_until_ms = std::max(st.backoff_until_ms, metal_sat_add_u64(in.now_ms, bo_ms));
        res.bypass_cooldown = true;
        res.allow_midgen_shrink =
            in.heavy_severe ||
            (in.swapout_win_bytes > (uint64_t(256) << 20) && in.swap_used_win_bytes > (uint64_t(128) << 20)) ||
            (in.avail_aimd_bytes && *in.avail_aimd_bytes < uint64_t(in.env.host_reserve_bytes / 2));
        res.reason = "aimd-severe";
        break;
    }
    case MetalAimdSignal::Mild: {
        // MD fires ONLY on dynamic Mild (mild-swap/mild-churn) or host availability below reserve,
        // NEVER on static wc% alone when avail >= host_reserve.
        const bool do_mild_md =
            in.mild_dynamic ||
            (in.avail_aimd_bytes && *in.avail_aimd_bytes < uint64_t(in.env.host_reserve_bytes));
        st.calm_streak = 0;
        st.last_calm_ms = UINT64_MAX;
        if (do_mild_md) {
            if (in_md_refractory(uint64_t(10000))) {
                res.reason = "aimd-md-refractory";
                break;
            }
            const size_t cut = std::max<size_t>(size_t(384) << 20, span / 4);
            st.cap_bytes = std::max(in.env.safe_floor_bytes, metal_sat_sub_sz(anchor, cut));
            update_ssthresh(st.cap_bytes);
            st.md_streak = std::min<uint32_t>(prev_md_streak + 1u, 3u);
            st.last_md_ms = in.now_ms;
            st.idle_ai_pending = false;
            const uint64_t bo_ms = st.md_streak >= 2u ? uint64_t(30000) : uint64_t(15000);
            st.backoff_until_ms = std::max(st.backoff_until_ms, metal_sat_add_u64(in.now_ms, bo_ms));
            res.bypass_cooldown = true;
            res.reason = "aimd-mild-md";
        } else {
            res.reason = "aimd-mild-hold";
        }
        break;
    }
    case MetalAimdSignal::Hold: {
        st.calm_streak = 0;
        st.last_calm_ms = UINT64_MAX;
        res.reason = "aimd-hold";
        break;
    }
    case MetalAimdSignal::Calm: {
        if (in.mid_gen || !in.allow_grow) {
            res.reason = "aimd-calm-paused";
            break;
        }
        const size_t ai_ceiling = metal_aimd_ai_ceiling_calc(in.env, in.total_ram_bytes, in.unwired_idle);
        if (in.all_cached || in.external_reserve_bytes != 0 || st.cap_bytes >= ai_ceiling) {
            st.calm_streak = 0;
            st.last_calm_ms = UINT64_MAX;
            res.reason = in.all_cached ? "aimd-all-cached" : "aimd-calm-capped";
            break;
        }
        if (in.unwired_idle && st.idle_ai_pending) {
            st.calm_streak = 0;
            st.last_calm_ms = UINT64_MAX;
            res.reason = "aimd-idle-ai-pending";
            break;
        }
        const bool below_ssthresh = (st.cap_bytes < st.ssthresh_bytes);
        const uint64_t ready_ms =
            below_ssthresh ? st.backoff_until_ms : metal_sat_add_u64(st.backoff_until_ms, uint64_t(60000));
        const uint32_t req_samples = below_ssthresh ? 2u : 4u;
        const size_t step = below_ssthresh ? in.env.ai_step_bytes : (size_t(256) << 20);
        const bool is_24g_band = metal_aimd_is_24gb_band(in.total_ram_bytes);
        const uint64_t base_need = metal_sat_add_u64(uint64_t(in.env.host_reserve_bytes), uint64_t(step));
        const uint64_t prompt_need = metal_sat_add_u64(base_need, kMetal24GbAiPromptMarginBytes);
        const uint64_t need_avail =
            (is_24g_band && st.cap_bytes >= in.env.start_cap_bytes) ? prompt_need : base_need;
        if (in.now_ms < ready_ms) {
            st.calm_streak = 0;
            st.last_calm_ms = UINT64_MAX;
            res.reason = "aimd-backoff";
            break;
        }
        if (in.unwired_idle &&
            (in.eff_file_backed_bytes == UINT64_MAX || in.eff_file_backed_bytes < need_avail)) {
            st.calm_streak = 0;
            st.last_calm_ms = UINT64_MAX;
            res.reason = "aimd-low-headroom";
            break;
        }
        if (in.avail_aimd_bytes && *in.avail_aimd_bytes < need_avail) {
            st.calm_streak = 0;
            st.last_calm_ms = UINT64_MAX;
            res.reason = "aimd-low-headroom";
            break;
        }
        if (st.last_calm_ms == UINT64_MAX || in.now_ms < st.last_calm_ms ||
            (in.now_ms - st.last_calm_ms) >= in.sample_spacing_ms) {
            ++st.calm_streak;
            st.last_calm_ms = in.now_ms;
        }
        if (st.calm_streak >= req_samples) {
            size_t ceiling =
                std::min(ai_ceiling, below_ssthresh ? st.ssthresh_bytes : in.env.calm_cap_bytes);
            if (is_24g_band && st.cap_bytes < in.env.start_cap_bytes &&
                in.avail_aimd_bytes && *in.avail_aimd_bytes < prompt_need) {
                ceiling = std::min(ceiling, in.env.start_cap_bytes);
            }
            st.cap_bytes = std::min(ceiling, metal_sat_add_sz(st.cap_bytes, step));
            if (st.cap_bytes > st.ssthresh_bytes) st.ssthresh_bytes = st.cap_bytes;
            st.calm_streak = 0;
            st.last_calm_ms = UINT64_MAX;
            st.md_streak = 0;
            st.streak_self_caused = false;
            if (in.unwired_idle) st.idle_ai_pending = true;
            res.reason = below_ssthresh ? "aimd-ai" : "aimd-reprobe";
        } else {
            res.reason = "aimd-calm-confirm";
        }
        break;
    }
    }

    st.cap_bytes = std::clamp(st.cap_bytes, in.env.safe_floor_bytes, in.env.calm_cap_bytes);
    st.ssthresh_bytes = std::clamp(st.ssthresh_bytes, in.env.safe_floor_bytes, in.env.calm_cap_bytes);
    res.new_cap_bytes = st.cap_bytes;
    res.cap_changed = (st.cap_bytes != prev_cap);
    res.cap_decreased = (st.cap_bytes < prev_cap);
    res.cap_increased = (st.cap_bytes > prev_cap);
    return res;
}

// Turn-boundary AIMD AI recovery for (18, 28] GiB UMA at end_read():
// - Strictly gated on metal_aimd_is_24gb_band(total_ram_bytes) && st.initialized; no-op on <= 18 GiB,
//   > 28 GiB, and total_ram_bytes == 0.
// - Clears idle_ai_pending when a real GPU prefill completes under Calm/Hold (leaving any freshly seeded
//   idle_wired_min_bytes intact for the upcoming idle stretch).
// - Always resets calm_streak / last_calm_ms on any non-Calm post_sig (Hold/Mild/Severe/Emergency).
// - When post_sig == Calm && allow_grow && cap is below the current AI ceiling, runs metal_aimd_step_calc()
//   so back-to-back requests can recover smoothly while obeying cooldown, backoff, spacing, headroom, and ceiling rules.
inline MetalAimdStepResult metal_aimd_end_read_step_calc(
    MetalAimdState& st,
    const MetalAimdEnvelope& env,
    MetalAimdSignal post_sig,
    const MetalAimdTelemetry& post_tel,
    std::optional<uint64_t> post_avail,
    uint64_t post_eff_fb,
    size_t eff_proc_fp,
    bool was_prompt_active,
    bool allow_grow,
    bool all_cached,
    size_t external_reserve_bytes,
    uint64_t total_ram_bytes,
    uint64_t now_ms,
    uint64_t sample_spacing_ms) noexcept {
    MetalAimdStepResult res{};
    res.prev_cap_bytes = st.cap_bytes;
    res.new_cap_bytes = st.cap_bytes;
    res.reason = "aimd-end-read-noop";
    if (!metal_aimd_is_24gb_band(total_ram_bytes) || !st.initialized) {
        return res;
    }
    if (was_prompt_active && (post_sig == MetalAimdSignal::Calm || post_sig == MetalAimdSignal::Hold)) {
        st.idle_ai_pending = false;
    }
    if (post_sig != MetalAimdSignal::Calm) {
        st.calm_streak = 0;
        st.last_calm_ms = UINT64_MAX;
        return res;
    }
    if (!allow_grow) {
        res.reason = "aimd-calm-paused";
        return res;
    }
    if (st.cap_bytes < metal_aimd_ai_ceiling_calc(env, total_ram_bytes, post_tel.unwired_idle)) {
        MetalAimdStepInput sin{};
        sin.env = env;
        sin.signal = MetalAimdSignal::Calm;
        sin.eff_proc_fp = eff_proc_fp;
        sin.avail_aimd_bytes = post_avail;
        sin.now_ms = now_ms;
        sin.sample_spacing_ms = sample_spacing_ms;
        sin.mid_gen = false;
        sin.allow_grow = allow_grow;
        sin.all_cached = all_cached;
        sin.external_reserve_bytes = external_reserve_bytes;
        sin.unwired_idle = post_tel.unwired_idle;
        sin.eff_file_backed_bytes = post_eff_fb;
        sin.total_ram_bytes = total_ram_bytes;
        return metal_aimd_step_calc(st, sin);
    }
    return res;
}

struct MetalAimdMindInput {
    MetalAimdEnvelope env{};
    size_t free_vram_bytes = 0;
    size_t reserve_bytes = 0;
    size_t external_reserve_bytes = 0;
    uint64_t total_ram_bytes = 0;
    uint64_t rec_wset_bytes = 0;
    MetalVmSample vm{};
    std::optional<uint64_t> file_backed_avail_bytes;
    MetalPendingFreeSnapshot pending{};
    uint64_t prev_swapout_bytes = UINT64_MAX;
    uint64_t swapout_window_base_bytes = UINT64_MAX;
    uint64_t prev_comp_ops_bytes = UINT64_MAX;
    uint64_t prev_decomp_ops_bytes = UINT64_MAX;
    uint64_t prev_comp_pool_bytes = UINT64_MAX;
    size_t held_cache_bytes = 0;
    size_t metal_allocated_bytes = 0;
    size_t host_footprint_bytes = 0;
    bool all_cached = false;
    bool allow_grow = true;
    bool mid_gen = false;
    bool proc_fp_growing = false;
    bool growth_cooldown = false;
    bool growth_sample_due = true;
    unsigned growth_samples = 0;
    bool shrink_cooldown = false;
    uint64_t now_ms = 0;
    uint64_t sample_spacing_ms = 5000;
    size_t max_cache_bytes = SIZE_MAX;
    uint64_t rate_anchor_ms = UINT64_MAX;
    uint64_t memory_limit_bytes = 0;
    uint64_t prev_swap_used_bytes = UINT64_MAX;
    uint64_t swap_used_window_base_bytes = UINT64_MAX;
    uint64_t swapout_win_start_ms = UINT64_MAX;
    bool was_unwired_idle = false;
};

struct MetalAimdMindResult {
    MetalMindAction action = MetalMindAction::None;
    MetalAimdSignal signal = MetalAimdSignal::Hold;
    MetalAimdStepResult step{};
    MetalAimdTelemetry telemetry{};
    std::optional<uint64_t> avail_aimd_bytes;
    size_t eff_proc_fp_bytes = 0;
    size_t eff_cap_bytes = SIZE_MAX;
    size_t cap_target_bytes = SIZE_MAX;
    size_t target_bytes = 0;
    bool cap_clamped = false;
    bool stepped = false;
    unsigned next_growth_samples = 0;
    const char* reason = "aimd-none";
};

inline MetalAimdMindResult metal_evaluate_aimd_mind_calc(MetalAimdState& st,
                                                         const MetalAimdMindInput& in) noexcept {
    MetalAimdMindResult res{};
    const uint64_t dt_ms =
        (in.rate_anchor_ms != UINT64_MAX && in.now_ms >= in.rate_anchor_ms) ? (in.now_ms - in.rate_anchor_ms) : 0;
    const uint64_t win_elapsed_ms =
        (in.swapout_win_start_ms != UINT64_MAX && in.now_ms >= in.swapout_win_start_ms)
            ? (in.now_ms - in.swapout_win_start_ms)
            : 0;
    const MetalUnreclaimedFree unreturned =
        metal_unreclaimed_free_split_calc(in.pending, in.file_backed_avail_bytes, in.vm);
    const uint64_t eff_fb = metal_aimd_eff_file_backed_calc(
        in.file_backed_avail_bytes, in.total_ram_bytes, in.memory_limit_bytes, unreturned);
    res.signal = metal_aimd_classify_with_telemetry_calc(
        in.vm, in.prev_swapout_bytes, in.swapout_window_base_bytes,
        in.prev_comp_ops_bytes, in.prev_decomp_ops_bytes, in.prev_comp_pool_bytes,
        in.total_ram_bytes, in.rec_wset_bytes, unreturned.wired_bytes, dt_ms,
        in.prev_swap_used_bytes, in.swap_used_window_base_bytes, win_elapsed_ms,
        in.metal_allocated_bytes, eff_fb, in.env.host_reserve_bytes, res.telemetry,
        in.was_unwired_idle, st.known_os_wired_bytes, st.idle_wired_min_bytes);
    metal_aimd_observe_os_wired_calc(
        st.known_os_wired_bytes, st.idle_wired_min_bytes,
        in.vm, in.metal_allocated_bytes, unreturned.wired_bytes,
        /*allow_os_wired_raise=*/(in.external_reserve_bytes == 0));
    res.avail_aimd_bytes = metal_aimd_avail_from_vm_calc(
        in.file_backed_avail_bytes, in.total_ram_bytes, in.rec_wset_bytes,
        in.vm, in.pending, res.signal, in.memory_limit_bytes);
    res.eff_proc_fp_bytes = metal_aimd_eff_proc_fp_calc(
        in.metal_allocated_bytes, in.host_footprint_bytes, in.vm, in.pending);

    const bool midgen_urgent =
        (res.signal == MetalAimdSignal::Emergency) ||
        (res.signal == MetalAimdSignal::Severe &&
         (res.telemetry.heavy_severe ||
          (res.telemetry.win_so_bytes > (uint64_t(256) << 20) &&
           res.telemetry.win_sw_u_bytes > (uint64_t(128) << 20)) ||
          (res.avail_aimd_bytes && *res.avail_aimd_bytes < uint64_t(in.env.host_reserve_bytes / 2))));

    if (!in.mid_gen || midgen_urgent) {
        MetalAimdStepInput sin{};
        sin.env = in.env;
        sin.signal = res.signal;
        sin.eff_proc_fp = res.eff_proc_fp_bytes;
        sin.proc_fp_growing = in.proc_fp_growing;
        sin.avail_aimd_bytes = res.avail_aimd_bytes;
        sin.swapout_step_bytes = res.telemetry.dso_bytes;
        sin.swapout_win_bytes = res.telemetry.win_so_bytes;
        sin.swap_used_win_bytes = res.telemetry.win_sw_u_bytes;
        sin.now_ms = in.now_ms;
        sin.sample_spacing_ms = in.sample_spacing_ms;
        sin.mid_gen = in.mid_gen;
        sin.allow_grow = in.allow_grow && !in.growth_cooldown;
        sin.all_cached = in.all_cached;
        sin.external_reserve_bytes = in.external_reserve_bytes;
        sin.heavy_severe = res.telemetry.heavy_severe;
        sin.mild_dynamic = res.telemetry.mild_dynamic;
        sin.unwired_idle = res.telemetry.unwired_idle;
        sin.eff_file_backed_bytes = eff_fb;
        sin.total_ram_bytes = in.total_ram_bytes;
        res.step = metal_aimd_step_calc(st, sin);
        res.stepped = true;
    } else {
        res.step.prev_cap_bytes = st.cap_bytes;
        res.step.new_cap_bytes = st.cap_bytes;
        res.step.reason = "aimd-midgen-defer";
    }

    const size_t held = in.held_cache_bytes;
    const size_t avail_vram = metal_sat_add_sz(in.free_vram_bytes, held);
    size_t target = metal_sat_sub_sz(avail_vram, in.reserve_bytes);
    const char* shrink_reason = "aimd-shrink-vram";

    if (res.avail_aimd_bytes) {
        const size_t host_total =
            metal_clamp_u64_to_sz(metal_sat_add_u64(*res.avail_aimd_bytes, uint64_t(held)));
        const size_t host_target = metal_sat_sub_sz(host_total, in.env.host_reserve_bytes);
        if (host_target < target) {
            target = host_target;
            shrink_reason = "aimd-shrink-host";
        }
    }

    res.eff_cap_bytes = metal_effective_small_cap_calc(st.cap_bytes, in.external_reserve_bytes);
    if (res.eff_cap_bytes != SIZE_MAX) {
        const size_t used_non_cache = metal_aimd_used_non_cache_calc(
            res.eff_proc_fp_bytes, held, in.metal_allocated_bytes, in.host_footprint_bytes);
        res.cap_target_bytes = metal_sat_sub_sz(res.eff_cap_bytes, used_non_cache);
        if (res.cap_target_bytes < target) {
            res.cap_clamped = true;
            target = res.cap_target_bytes;
            shrink_reason = res.step.cap_decreased ? res.step.reason : "aimd-shrink-cap";
        }
    }

    if (in.max_cache_bytes < target) {
        target = in.max_cache_bytes;
        shrink_reason = "aimd-shrink-max-vram";
    }

    res.target_bytes = target;
    if (target < held) {
        res.next_growth_samples = 0;
        const bool emergency_zero = (target == 0);
        const bool emergency_sig = (res.signal == MetalAimdSignal::Emergency);
        const bool bypass_cd = res.step.bypass_cooldown || emergency_zero || emergency_sig;
        const bool allow_mg = res.step.allow_midgen_shrink || emergency_zero || emergency_sig;
        const size_t min_delta =
            (res.step.cap_decreased || emergency_sig) ? (size_t(64) << 20) : kMetalShrinkHysteresisBytes;
        if (!emergency_zero && (held - target) < min_delta) {
            res.reason = "aimd-deadband";
            return res;
        }
        if (in.mid_gen && !allow_mg) {
            res.reason = "aimd-defer-midgen";
            return res;
        }
        if (in.shrink_cooldown && !bypass_cd) {
            res.reason = "aimd-grow-shrink-cooldown";
            return res;
        }
        res.action = MetalMindAction::Shrink;
        res.reason = emergency_zero ? "aimd-hard-deficit" : shrink_reason;
        return res;
    }

    if (!in.allow_grow || in.mid_gen) {
        res.next_growth_samples = in.growth_samples;
        res.reason = "aimd-allow-grow-off";
        return res;
    }
    if (in.growth_cooldown) {
        res.next_growth_samples = 0;
        res.reason = "aimd-cooldown";
        return res;
    }
    if (in.all_cached) {
        res.next_growth_samples = 0;
        res.reason = "aimd-all-cached";
        return res;
    }
    if (res.signal != MetalAimdSignal::Calm) {
        res.next_growth_samples = 0;
        res.reason = res.step.reason ? res.step.reason : "aimd-pressure-hold";
        return res;
    }

    const size_t safe_grow_target = metal_sat_sub_sz(target, kMetalRefillCushionBytes);
    if (res.step.cap_increased) {
        res.next_growth_samples = 0;
        if (safe_grow_target <= held || (safe_grow_target - held) < (size_t(128) << 20)) {
            res.reason = "aimd-ai-no-slab";
            return res;
        }
        res.action = MetalMindAction::Grow;
        res.target_bytes = std::min(safe_grow_target, metal_sat_add_sz(held, kMetalMaxGrowStepBytes));
        res.reason = res.step.reason;
        return res;
    }

    const size_t host_grow_min = kMetalRefillCushionBytes + kMetalGrowthMarginBytes;
    const bool idle_host_tight =
        res.telemetry.unwired_idle &&
        (eff_fb == UINT64_MAX || eff_fb < uint64_t(in.env.host_reserve_bytes) ||
         (eff_fb - uint64_t(in.env.host_reserve_bytes)) < uint64_t(host_grow_min));
    if (in.now_ms < st.backoff_until_ms || idle_host_tight ||
        safe_grow_target <= held || (safe_grow_target - held) < kMetalGrowthMarginBytes ||
        (res.avail_aimd_bytes &&
         (*res.avail_aimd_bytes < uint64_t(in.env.host_reserve_bytes) ||
          (*res.avail_aimd_bytes - uint64_t(in.env.host_reserve_bytes)) < uint64_t(host_grow_min)))) {
        res.next_growth_samples = 0;
        res.reason = res.step.reason ? res.step.reason : "aimd-deadband";
        return res;
    }

    if (!in.growth_samples || !in.growth_sample_due) {
        res.next_growth_samples = 1;
        res.reason = "aimd-confirm-sample";
        return res;
    }
    res.next_growth_samples = 0;
    res.action = MetalMindAction::Grow;
    const size_t step_limit = std::max(in.env.ai_step_bytes, kMetalGrowthMarginBytes);
    res.target_bytes = std::min(safe_grow_target, metal_sat_add_sz(held, step_limit));
    res.reason = "aimd-grow-headroom";
    return res;
}

struct MetalAimdEndReadReclaimInput {
    bool allow_refill = true;
    size_t held_cache_bytes = 0;
    size_t target_cache_bytes = 0;
    size_t freed_prompt_bytes = 0;
    size_t peak_cache_bytes = 0;
    MetalAimdSignal signal = MetalAimdSignal::Hold;
    bool all_cached = false;
    bool unclamp = true;
    bool vm_valid = true;
    bool vision_grow_deferred = false;
};

// Type 1 end_read() recovery under AIMD UMA: allows recovery on Calm/Hold (including steady-state
// WARN(2)), allows net-negative reclaim on Mild (>= 512 MiB freed, returning >= max(25%, 256 MiB)),
// and pauses only on Emergency/Severe.
inline MetalEndReadReclaimResult metal_evaluate_aimd_end_read_reclaim_calc(
    const MetalAimdEndReadReclaimInput& in) noexcept {
    if (!in.allow_refill) return {false, in.held_cache_bytes, "aimd-refill-disabled"};
    if (in.all_cached) return {false, in.held_cache_bytes, "aimd-all-cached"};
    if (in.signal == MetalAimdSignal::Emergency || in.signal == MetalAimdSignal::Severe) {
        return {false, in.held_cache_bytes,
                in.signal == MetalAimdSignal::Emergency ? "aimd-emergency" : "aimd-severe"};
    }
    bool net_negative_cap = false;
    if (in.signal == MetalAimdSignal::Mild) {
        if (!in.vm_valid) return {false, in.held_cache_bytes, "aimd-vm-unavailable"};
        if (in.freed_prompt_bytes < kMetalEndReadSwapReclaimMinFreedBytes) {
            return {false, in.held_cache_bytes, "aimd-mild-below-min-freed"};
        }
        net_negative_cap = true;
    }
    const bool shrunk_during_prompt =
        in.unclamp && in.peak_cache_bytes > in.held_cache_bytes &&
        (in.peak_cache_bytes - in.held_cache_bytes) >= kMetalEndReadMinShrunkBytes;
    if (in.freed_prompt_bytes < kMetalEndReadMinFreedBytes && !shrunk_during_prompt &&
        !in.vision_grow_deferred) {
        return {false, in.held_cache_bytes, "aimd-below-trigger"};
    }
    size_t target = in.target_cache_bytes;
    if (!in.unclamp && !in.vision_grow_deferred) {
        const size_t max_reclaim = metal_sat_add_sz(in.held_cache_bytes, in.freed_prompt_bytes);
        target = std::min(target, max_reclaim);
    }
    if (net_negative_cap) {
        const size_t net_margin = std::max(in.freed_prompt_bytes / 4, kMetalEndReadSwapReclaimMinReturnBytes);
        const size_t max_grow = in.freed_prompt_bytes > net_margin ? (in.freed_prompt_bytes - net_margin) : 0;
        const size_t net_cap = metal_sat_add_sz(in.held_cache_bytes, max_grow);
        target = std::min(target, net_cap);
    }
    if (target <= in.held_cache_bytes || (target - in.held_cache_bytes) < kMetalEndReadMinGrowBytes) {
        return {false, in.held_cache_bytes, "aimd-no-headroom"};
    }
    return {true, target,
            net_negative_cap ? "aimd-end-read-mild-reclaim"
                             : (in.vision_grow_deferred ? "aimd-end-read-vision-reclaim" : "aimd-end-read-reclaim")};
}

constexpr bool metal_cstr_eq(const char* a, const char* b) noexcept {
    if (a == b) return true;
    if (!a || !b) return false;
    while (*a && *b) {
        if (*a != *b) return false;
        ++a;
        ++b;
    }
    return *a == *b;
}

// Reconcile reserve deltas when a synchronous `VRAM ... vision-return` fallback arrives after an
// earlier `VRAM ... vision-return defer-grow` already dropped `old_ext` back to `new_ext`.
struct MetalDeferredVisionReturnPlan {
    bool is_deferred_restore = false;
    bool is_vision_return_drop = false;
    size_t effective_ext_released = 0;
    size_t effective_old_ext = 0;
    bool defer_this_grow = false;
};

inline MetalDeferredVisionReturnPlan metal_deferred_vision_return_plan_calc(
    size_t old_ext,
    size_t new_ext,
    bool vision_return,
    bool defer_grow,
    bool was_grow_deferred,
    size_t saved_deferred_ext_delta) noexcept {
    MetalDeferredVisionReturnPlan p{};
    p.is_deferred_restore = vision_return && !defer_grow && was_grow_deferred;
    const size_t direct_released = old_ext > new_ext ? (old_ext - new_ext) : 0;
    p.defer_this_grow =
        vision_return && defer_grow && (direct_released > 0 || (old_ext == new_ext && was_grow_deferred));
    p.effective_ext_released =
        direct_released > 0
            ? direct_released
            : ((p.is_deferred_restore || p.defer_this_grow) ? saved_deferred_ext_delta : 0);
    p.effective_old_ext = metal_sat_add_sz(new_ext, p.effective_ext_released);
    p.is_vision_return_drop = vision_return && (direct_released > 0 || p.is_deferred_restore);
    return p;
}

// Clear deferred vision grow in AIMD end_read() only when cache is full, growth actually ran,
// or calm/hold evaluation confirmed no headroom; preserve across transient Mild/Severe/Emergency pauses.
inline bool metal_aimd_end_read_should_clear_vision_defer_calc(
    bool vision_grow_deferred,
    bool all_cached,
    bool grew,
    bool grow_executed,
    MetalAimdSignal post_sig,
    const char* reclaim_reason) noexcept {
    if (!vision_grow_deferred) return false;
    if (all_cached || grew) return true;
    if (post_sig == MetalAimdSignal::Calm || post_sig == MetalAimdSignal::Hold) {
        if (grow_executed) return true;
        if (reclaim_reason && metal_cstr_eq(reclaim_reason, "aimd-no-headroom")) return true;
    }
    return false;
}

// Clear deferred vision grow in legacy balanced end_read() only when cache is full, growth actually ran,
// or non-critical non-swap-growing evaluation confirmed no headroom; preserve across transient pauses.
inline bool metal_legacy_end_read_should_clear_vision_defer_calc(
    bool vision_grow_deferred,
    bool all_cached,
    bool grew,
    bool grow_executed,
    bool can_attempt_reclaim,
    uint32_t post_pressure,
    bool swap_growing,
    const char* reclaim_reason) noexcept {
    if (!vision_grow_deferred) return false;
    if (all_cached || grew) return true;
    if (can_attempt_reclaim && post_pressure < kMetalVmPressureCritical && !swap_growing) {
        if (grow_executed) return true;
        if (reclaim_reason && metal_cstr_eq(reclaim_reason, "no-headroom")) return true;
    }
    return false;
}

// Pure host-testable policy for bounded Metal host RAM expert pool sizing & auto uncached 512 MiB
// promotion (strictly on verified tier_pool_uncached_512 under --metal-memory balanced with <= 16 GiB RAM).
struct MetalAutoPoolPlan {
    bool enable_uncached = false;
    int64_t auto_ram_experts_mib = 512;
    bool auto_512_active = false;
};

constexpr MetalAutoPoolPlan metal_auto_pool_plan_calc(
    bool metal_balanced,
    bool tier_pool_uncached_512,
    bool opt_pool_uncached,
    bool opt_pool_uncached_explicit,
    bool pool_uncached_already,
    bool opt_lock_experts,
    int64_t opt_ram_experts_mib,
    uint64_t total_ram_bytes,
    size_t budget_bytes,
    bool has_uncached_io) noexcept {
    const bool uncached = pool_uncached_already || opt_pool_uncached;
    const bool auto_512_active =
        metal_balanced &&
        tier_pool_uncached_512 &&
        !opt_pool_uncached_explicit &&
        !uncached &&
        !opt_lock_experts &&
        opt_ram_experts_mib < -1 &&
        total_ram_bytes > 0 &&
        total_ram_bytes <= kMetal16GbThresholdBytes &&
        has_uncached_io;
    if (auto_512_active) {
        return {/*enable_uncached=*/true, /*auto_ram_experts_mib=*/512, /*auto_512_active=*/true};
    }
    int64_t mib = 512;
    if (total_ram_bytes > 0 && total_ram_bytes <= kMetal16GbThresholdBytes) {
        // On <= 16 GiB UMA, bound auto ram_experts_mib so Metal + host pool + PLE stays under the 48%
        // process footprint cap: 512 MiB (!uncached -> 128 MiB pool_ heap + 384 MiB clean mmap) or
        // 256 MiB (uncached -> 256 MiB anonymous pool_ heap).
        mib = uncached ? int64_t(256) : int64_t(512);
    } else if (total_ram_bytes > 0 && total_ram_bytes <= kMetalSmallRamThresholdBytes) {
        const int64_t hi = uncached ? int64_t(512) : int64_t(1024);
        mib = std::clamp<int64_t>(static_cast<int64_t>(budget_bytes >> 20), int64_t(512), hi);
    } else {
        mib = std::max<int64_t>(int64_t(1024), static_cast<int64_t>(budget_bytes >> 20));
    }
    return {/*enable_uncached=*/uncached, /*auto_ram_experts_mib=*/mib, /*auto_512_active=*/false};
}

constexpr size_t metal_planned_pool_bytes_calc(
    bool pool_allocated,
    size_t pool_bytes,
    bool metal_balanced,
    bool tier_pool_uncached_512,
    bool opt_pool_uncached,
    bool opt_pool_uncached_explicit,
    bool pool_uncached_already,
    bool opt_lock_experts,
    int64_t opt_ram_experts_mib,
    uint64_t total_ram_bytes,
    size_t slot_max,
    bool has_uncached_io) noexcept {
    if (pool_allocated || pool_bytes > 0 || opt_ram_experts_mib == -1) return 0;
    const auto mib_to_bytes = [](int64_t mib) noexcept -> size_t {
        if (mib <= 0) return 0;
        const uint64_t u = static_cast<uint64_t>(mib);
        return u > (uint64_t(SIZE_MAX) >> 20) ? SIZE_MAX : (size_t(u) << 20);
    };
    const auto apply_min_slots = [slot_max](size_t full, size_t want) noexcept -> size_t {
        if (slot_max == 0 || full == 0) return want;
        const size_t min_slots = slot_max <= SIZE_MAX / 64 ? size_t(64) * slot_max : SIZE_MAX;
        return std::min(full, std::max(want, min_slots));
    };
    if (opt_ram_experts_mib >= 0) {
        const bool uncached = pool_uncached_already || opt_pool_uncached;
        const size_t full = mib_to_bytes(opt_ram_experts_mib);
        if (opt_lock_experts) return full;
        const size_t want = uncached ? full : (full / 4);
        return apply_min_slots(full, want);
    }
    const MetalAutoPoolPlan plan = metal_auto_pool_plan_calc(
        metal_balanced, tier_pool_uncached_512, opt_pool_uncached, opt_pool_uncached_explicit,
        pool_uncached_already, opt_lock_experts, opt_ram_experts_mib, total_ram_bytes,
        /*budget_bytes=*/size_t(1024) << 20, has_uncached_io);
    const int64_t max_mib =
        plan.auto_512_active
            ? plan.auto_ram_experts_mib
            : ((total_ram_bytes > 0 && total_ram_bytes <= kMetal16GbThresholdBytes)
                   ? (plan.enable_uncached ? int64_t(256) : int64_t(512))
                   : (plan.enable_uncached ? int64_t(512) : int64_t(1024)));
    const size_t full = mib_to_bytes(max_mib);
    const size_t want = plan.enable_uncached ? full : (full / 4);
    return apply_min_slots(full, want);
}

}  // namespace strata::poly
