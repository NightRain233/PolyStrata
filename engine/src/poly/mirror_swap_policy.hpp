// src/poly/mirror_swap_policy.hpp - Host-only policy for STRATA_POLY_MIRROR mode parsing,
// opt-in persistent read-only host expert mirrors (STRATA_POLY_MIRROR=persistent),
// low-prior resident pre-mirror budgeting, and spare-watermark retention guards.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::poly {

enum class MirrorEnvMode : int {
    kAuto = 0,        ///< unset / "" / unrecognized: default mirror + async retiring reclaim, persistent OFF
    kOff = 1,         ///< "0" / "off" / "false" / "no": mirror disabled
    kOn = 2,          ///< "1" / "on" / "true" / "yes": normal mirror explicitly enabled + async reclaim, persistent OFF
    kPersistent = 3,  ///< "persistent": mirror explicitly enabled + opt-in persistent retention/pre-mirror (if RAM fits)
};

inline constexpr size_t kPersistentMirrorMinHeadroomBytes = size_t(6) << 30;  // 6 GiB
inline constexpr size_t kPersistentMirrorMinSpareBytes = size_t(256) << 20;   // 256 MiB
inline constexpr size_t kPersistentMirrorMaxPreMirror = 1024;
inline constexpr size_t kWinAutoPersistentMaxPreMirror = 1536;
inline constexpr size_t kPersistentMirrorMaxExtraSpares = 256;
inline constexpr size_t kPersistentMirrorPreBudgetPct = 60;
inline constexpr size_t kPersistentMirrorSpareBudgetPct = 20;

inline constexpr size_t kWinAutoPersistentMaxOutsideBytes = size_t(10) << 30;  // 10.0 GiB: full-fit IQ3_S (excl. NVFP4/UD-Q4)
inline constexpr size_t kWinAutoPersistentMinHeadroomBytes = size_t(8) << 30;  // 8.0 GiB above outside_bytes for pre-mirror/spares/OS
inline constexpr size_t kWinAutoPersistentMaxTotalBytes = size_t(12) << 30;    // 12.0 GiB ceiling strictly below 13 GiB WDDM cliff
inline constexpr size_t kWinWddmPinnedTotalPct = 43;                           // 43% of physical RAM (~13.63 GiB on 31.7 GiB host, below ~14.86 GiB WDDM cliff)
inline constexpr size_t kWinWddmRuntimePinnedReserveBytes = size_t(256) << 20; // 256 MiB runtime pinned headroom (cuda_agg, h_res, events)

struct PersistentMirrorPolicyInput {
    bool persistent_opt_in = false;        ///< true only when STRATA_POLY_MIRROR=persistent is explicitly requested
    bool is_windows = false;
    bool lock_experts = false;
    size_t avail_bytes = 0;                ///< available host RAM (ram_available())
    size_t base_mirror_bytes = 0;          ///< required cold + lent + base spares mirror bytes
    size_t headroom_bytes = 0;             ///< conservative host RAM headroom floor
    size_t avg_slot_bytes = 0;             ///< average expert slot stride across cached trade classes
    size_t remaining_cached_experts = 0;   ///< initially-resident experts not already in want[]
    bool is_sycl = false;                  ///< SYCL backend
    bool is_uma = false;                   ///< integrated/unified-memory device (VRAM == system RAM)
    size_t max_pre_mirror = kPersistentMirrorMaxPreMirror;  ///< cap on pre-mirrored resident experts
};

struct PersistentMirrorPlan {
    bool persistent_keep = false;
    size_t pre_mirror_resident_count = 0;
    size_t extra_spare_count = 0;
};

namespace detail {

inline constexpr char mirror_policy_ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool mirror_policy_ieq(const char* s, const char* lower_lit) noexcept {
    if (!s || !lower_lit) return false;
    while (*s != '\0' && *lower_lit != '\0') {
        if (mirror_policy_ascii_lower(*s) != *lower_lit) return false;
        ++s;
        ++lower_lit;
    }
    return *s == '\0' && *lower_lit == '\0';
}

/// Overflow-safe `bytes * pct / 100`.
inline constexpr size_t mirror_policy_percent_bytes(size_t bytes, size_t pct) noexcept {
    return (bytes / 100u) * pct + ((bytes % 100u) * pct) / 100u;
}

/// Overflow-safe saturating addition.
inline constexpr size_t mirror_policy_sat_add(size_t a, size_t b) noexcept {
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
    return (a > kMaxSz - b) ? kMaxSz : (a + b);
}

}  // namespace detail

/// Parse STRATA_POLY_MIRROR into its mode:
/// - nullptr / "" / unrecognized -> kAuto (normal mirror per OS/tier + async retiring reclaim, persistent OFF)
/// - "0" / "off" / "false" / "no" (case-insensitive) -> kOff (mirror disabled)
/// - "1" / "on" / "true" / "yes" (case-insensitive) -> kOn (normal mirror explicitly enabled, persistent OFF)
/// - "persistent" (case-insensitive) -> kPersistent (mirror explicitly enabled + opt-in persistent mode)
inline MirrorEnvMode parse_mirror_env(const char* raw) noexcept {
    if (!raw || *raw == '\0') return MirrorEnvMode::kAuto;
    if (detail::mirror_policy_ieq(raw, "0") || detail::mirror_policy_ieq(raw, "off") ||
        detail::mirror_policy_ieq(raw, "false") || detail::mirror_policy_ieq(raw, "no")) {
        return MirrorEnvMode::kOff;
    }
    if (detail::mirror_policy_ieq(raw, "1") || detail::mirror_policy_ieq(raw, "on") ||
        detail::mirror_policy_ieq(raw, "true") || detail::mirror_policy_ieq(raw, "yes")) {
        return MirrorEnvMode::kOn;
    }
    if (detail::mirror_policy_ieq(raw, "persistent")) {
        return MirrorEnvMode::kPersistent;
    }
    return MirrorEnvMode::kAuto;
}

inline constexpr bool mirror_env_explicit_on(MirrorEnvMode mode) noexcept {
    return mode == MirrorEnvMode::kOn || mode == MirrorEnvMode::kPersistent;
}

inline constexpr bool mirror_env_wants_persistent(MirrorEnvMode mode) noexcept {
    return mode == MirrorEnvMode::kPersistent;
}

/// Watermark guard for opt-in persistent read-only host mirror retention:
/// Keep an expert's pinned mirror attached after promotion ONLY while its trade class retains at least
/// `base_spares` spare slots (including in-flight retiring / pending-return spares). When evictions
/// draw spares below `base_spares`, callers return the promoted expert's mirror so `mirror_spare_[c]`
/// can never permanently exhaust.
inline constexpr bool should_keep_persistent_mirror_for_trade(bool persistent_keep, size_t spares_available,
                                                              size_t base_spares) noexcept {
    return persistent_keep && base_spares > 0 && spares_available >= base_spares;
}

/// True iff verified sm120-8g-wddm-32g should auto-promote the cache-less direct-I/O persistent
/// host mirror (`mirror_of_`) in place of `bulk_pin_mirror` for a full-fit checkpoint (`outside_bytes <= 10 GiB`).
/// Yields immediately to any explicit STRATA_POLY_MIRROR / STRATA_POLY_BULK_PIN_* override, RAM cap/pool,
/// oversize checkpoints (`outside_bytes > 10 GiB`), or insufficient host RAM headroom.
inline bool should_auto_win_persistent_mirror(bool tier_default, MirrorEnvMode mirror_mode,
                                              bool bulk_pin_env_explicit, bool ram_pool_or_cap_active,
                                              size_t outside_bytes, size_t avail_bytes,
                                              size_t host_min_free_bytes) noexcept {
    if (!tier_default || mirror_mode != MirrorEnvMode::kAuto || bulk_pin_env_explicit || ram_pool_or_cap_active ||
        outside_bytes == 0 || outside_bytes > kWinAutoPersistentMaxOutsideBytes || avail_bytes <= outside_bytes) {
        return false;
    }
    constexpr size_t kFloorExtra = size_t(4) << 30;
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
    const size_t floor_plus_4g =
        (host_min_free_bytes > kMaxSz - kFloorExtra) ? kMaxSz : (host_min_free_bytes + kFloorExtra);
    const size_t min_headroom = std::max(kWinAutoPersistentMinHeadroomBytes, floor_plus_4g);
    return (avail_bytes - outside_bytes) >= min_headroom;
}

/// Maximum pinned host-RAM bytes available for the expert mirror on Windows WDDM.
/// Accounts for already-pinned host memory (`pre_pinned_bytes`, e.g. eager host-KV + locked ranges)
/// and runtime pinned staging headroom (`kWinWddmRuntimePinnedReserveBytes`) so total process
/// pinned memory stays strictly below Windows 11's WDDM `cudaHostAlloc` cliff.
/// Non-Windows, Windows-TCC (`is_win_wddm == false`), and Windows-UMA (`is_uma == true`) hosts
/// return `SIZE_MAX` (unchanged).
inline constexpr size_t win_wddm_mirror_pinned_cap_bytes(uint64_t total_ram_bytes, size_t pre_pinned_bytes,
                                                         bool is_win_wddm, bool is_uma,
                                                         bool auto_win_persist) noexcept {
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
    if (!is_win_wddm || is_uma) return kMaxSz;
    size_t wddm_total_cap = kWinAutoPersistentMaxTotalBytes;
    if (total_ram_bytes > 0) {
        const size_t ram_sz = (total_ram_bytes > static_cast<uint64_t>(kMaxSz))
                                  ? kMaxSz
                                  : static_cast<size_t>(total_ram_bytes);
        wddm_total_cap = detail::mirror_policy_percent_bytes(ram_sz, kWinWddmPinnedTotalPct);
    }
    const size_t reserved = detail::mirror_policy_sat_add(pre_pinned_bytes, kWinWddmRuntimePinnedReserveBytes);
    const size_t avail_for_mirror = (wddm_total_cap > reserved) ? (wddm_total_cap - reserved) : 0u;
    if (auto_win_persist) {
        return avail_for_mirror < kWinAutoPersistentMaxTotalBytes ? avail_for_mirror
                                                                  : kWinAutoPersistentMaxTotalBytes;
    }
    return avail_for_mirror;
}

/// Clamp auto-promoted Windows persistent mirror extra budget so `base_total_bytes + extra` stays
/// strictly <= `max_total_bytes` (default `kWinAutoPersistentMaxTotalBytes`, 12.0 GiB < 13 GiB WDDM cliff).
/// Explicit `STRATA_POLY_MIRROR=persistent` (`auto_win_persist == false`) passes through unchanged.
inline constexpr size_t clamp_win_auto_persistent_budget(
    size_t persist_budget, size_t base_total_bytes, bool auto_win_persist,
    size_t max_total_bytes = kWinAutoPersistentMaxTotalBytes) noexcept {
    if (!auto_win_persist) return persist_budget;
    if (base_total_bytes >= max_total_bytes) return 0;
    const size_t room = max_total_bytes - base_total_bytes;
    return persist_budget < room ? persist_budget : room;
}

/// True iff auto-promoted Windows persistent mirror should drop optional `lent` experts so at least
/// `kPersistentMirrorMinSpareBytes` (256 MiB) remains below `max_total_bytes`
/// for `compute_persistent_mirror_plan()` (which selects pre-mirrored residents from `low[]` + extra spares).
inline constexpr bool win_auto_persistent_should_drop_lent(
    size_t total_with_lent, bool auto_win_persist,
    size_t max_total_bytes = kWinAutoPersistentMaxTotalBytes) noexcept {
    static_assert(kWinAutoPersistentMaxTotalBytes > kPersistentMirrorMinSpareBytes,
                  "auto persistent ceiling must exceed minimum persistent spare threshold");
    if (!auto_win_persist) return false;
    if (max_total_bytes <= kPersistentMirrorMinSpareBytes) return true;
    return total_with_lent > max_total_bytes - kPersistentMirrorMinSpareBytes;
}

/// True iff `base_total_bytes` still exceeds the `max_total_bytes` auto ceiling.
inline constexpr bool win_auto_persistent_exceeds_ceiling(
    size_t base_total_bytes, bool auto_win_persist,
    size_t max_total_bytes = kWinAutoPersistentMaxTotalBytes) noexcept {
    return auto_win_persist && (base_total_bytes > max_total_bytes);
}

/// General Windows WDDM cap check for dropping optional `lent` experts from the mirror.
/// When `wddm_cap == SIZE_MAX` (non-Windows / Windows-UMA), delegates identically to
/// `win_auto_persistent_should_drop_lent()`.
inline constexpr bool win_wddm_mirror_should_drop_lent(size_t total_with_lent, bool auto_win_persist,
                                                       size_t wddm_cap) noexcept {
    if (wddm_cap == std::numeric_limits<size_t>::max()) {
        return win_auto_persistent_should_drop_lent(total_with_lent, auto_win_persist);
    }
    if (auto_win_persist) {
        return win_auto_persistent_should_drop_lent(total_with_lent, true, wddm_cap);
    }
    return total_with_lent > wddm_cap;
}

/// General Windows WDDM cap check for base mirror bytes (after optional lent drop).
/// When `wddm_cap == SIZE_MAX` (non-Windows / Windows-UMA), delegates identically to
/// `win_auto_persistent_exceeds_ceiling()`.
inline constexpr bool win_wddm_mirror_exceeds_cap(size_t base_total_bytes, bool auto_win_persist,
                                                  size_t wddm_cap) noexcept {
    if (wddm_cap == std::numeric_limits<size_t>::max()) {
        return win_auto_persistent_exceeds_ceiling(base_total_bytes, auto_win_persist);
    }
    return base_total_bytes > wddm_cap;
}

/// General Windows WDDM cap clamp for persistent mirror extra budget (`pre-mirror + extra spares`).
/// Keeps `base_total_bytes + extra <= wddm_cap` on Windows WDDM for both auto-promoted and explicit
/// `STRATA_POLY_MIRROR=persistent`. When `wddm_cap == SIZE_MAX`, delegates identically to
/// `clamp_win_auto_persistent_budget()`.
inline constexpr size_t clamp_win_mirror_persistent_budget(size_t persist_budget, size_t base_total_bytes,
                                                           bool auto_win_persist, size_t wddm_cap) noexcept {
    if (wddm_cap == std::numeric_limits<size_t>::max()) {
        return clamp_win_auto_persistent_budget(persist_budget, base_total_bytes, auto_win_persist);
    }
    if (base_total_bytes >= wddm_cap) return 0u;
    const size_t room = wddm_cap - base_total_bytes;
    return persist_budget < room ? persist_budget : room;
}

/// Cap on pre-mirrored initially-resident experts: auto-promoted Windows persistent mirror allows up to
/// 1,536 when headroom below 12.0 GiB permits; explicit STRATA_POLY_MIRROR=persistent stays at 1,024.
inline constexpr size_t win_auto_persistent_max_pre_mirror(bool auto_win_persist) noexcept {
    return auto_win_persist ? kWinAutoPersistentMaxPreMirror : kPersistentMirrorMaxPreMirror;
}

/// True iff zero-wake direct swap submission and expanded swap thresholds/budget should be active
/// (either via bulk_pin_ or via persistent read-only host mirror_of_).
inline constexpr bool should_use_direct_swap(bool direct_bulk_swap_enabled, bool bulk_pin_has_experts,
                                             bool persistent_mirror_keep) noexcept {
    return direct_bulk_swap_enabled && (bulk_pin_has_experts || persistent_mirror_keep);
}

/// Compute the opt-in persistent read-only host mirror plan during Engine::build_mirror().
///
/// Default (persistent_opt_in == false): always returns disabled ({false, 0, 0}) with 0 extra host RAM
/// and 0 extra startup latency; non-blocking retiring mirror reclaim handles swap retirement cleanly.
///
/// When explicitly opted in via STRATA_POLY_MIRROR=persistent (persistent_opt_in == true) and spare host
/// RAM above `base_mirror_bytes + headroom_bytes` is at least 256 MiB:
/// - Promoted experts retain their read-only pinned host mirror while their trade class stays at or
///   above its baseline spare watermark, eliminating redundant D2H copies on subsequent evictions.
/// - Up to 1,024 lowest-prior initially-resident experts are pre-mirrored at load time (capped by
///   60% of spare RAM above headroom_bytes) so first-time evictions also skip D2H.
/// - Up to 256 extra persistent spares are allocated (capped by 20% of remaining spare RAM) so
///   evictions beyond the pre-mirrored set perform at most one D2H copy.
inline PersistentMirrorPlan compute_persistent_mirror_plan(const PersistentMirrorPolicyInput& in) noexcept {
    (void) in.is_windows;
    (void) in.lock_experts;
    (void) in.is_sycl;
    (void) in.is_uma;
    if (!in.persistent_opt_in) return {};
    if (in.avg_slot_bytes == 0) return {};
    if (in.avail_bytes <= in.base_mirror_bytes) return {};
    const size_t after_base = in.avail_bytes - in.base_mirror_bytes;
    if (after_base <= in.headroom_bytes) return {};
    const size_t spare_ram = after_base - in.headroom_bytes;
    if (spare_ram < kPersistentMirrorMinSpareBytes) return {};

    PersistentMirrorPlan plan{};
    plan.persistent_keep = true;
    if (in.remaining_cached_experts == 0) return plan;

    const size_t pre_budget = detail::mirror_policy_percent_bytes(spare_ram, kPersistentMirrorPreBudgetPct);
    const size_t max_pre_by_ram = pre_budget / in.avg_slot_bytes;
    const size_t want_pre = std::min(in.remaining_cached_experts, in.max_pre_mirror);
    plan.pre_mirror_resident_count = std::min(want_pre, max_pre_by_ram);

    const size_t pre_used_bytes = plan.pre_mirror_resident_count * in.avg_slot_bytes;
    const size_t rem_spare_ram = spare_ram > pre_used_bytes ? (spare_ram - pre_used_bytes) : 0;
    const size_t rem_cached = in.remaining_cached_experts - plan.pre_mirror_resident_count;
    if (rem_cached > 0 && rem_spare_ram > 0) {
        const size_t spare_budget =
            detail::mirror_policy_percent_bytes(rem_spare_ram, kPersistentMirrorSpareBudgetPct);
        const size_t max_spares_by_ram = spare_budget / in.avg_slot_bytes;
        const size_t want_spares = std::min(rem_cached, kPersistentMirrorMaxExtraSpares);
        plan.extra_spare_count = std::min(want_spares, max_spares_by_ram);
    }
    if (in.remaining_cached_experts > 0 && plan.pre_mirror_resident_count == 0 && plan.extra_spare_count == 0) {
        return {};
    }
    return plan;
}

inline PersistentMirrorPlan compute_persistent_mirror_plan(bool persistent_opt_in, bool is_windows, bool lock_experts,
                                                           size_t avail_bytes, size_t base_mirror_bytes,
                                                           size_t headroom_bytes, size_t avg_slot_bytes,
                                                           size_t remaining_cached_experts,
                                                           bool is_sycl = false,
                                                           bool is_uma = false,
                                                           size_t max_pre_mirror = kPersistentMirrorMaxPreMirror) noexcept {
    PersistentMirrorPolicyInput in{};
    in.persistent_opt_in = persistent_opt_in;
    in.is_windows = is_windows;
    in.lock_experts = lock_experts;
    in.avail_bytes = avail_bytes;
    in.base_mirror_bytes = base_mirror_bytes;
    in.headroom_bytes = headroom_bytes;
    in.avg_slot_bytes = avg_slot_bytes;
    in.remaining_cached_experts = remaining_cached_experts;
    in.is_sycl = is_sycl;
    in.is_uma = is_uma;
    in.max_pre_mirror = max_pre_mirror;
    return compute_persistent_mirror_plan(in);
}

}  // namespace strata::poly
