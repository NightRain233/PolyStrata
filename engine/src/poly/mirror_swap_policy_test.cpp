// No GPU or model required: verifies STRATA_POLY_MIRROR mode parsing (default async-reclaim-only vs
// disabled vs opt-in persistent), compute_persistent_mirror_plan() host-RAM budgeting, zero-buffer guard,
// and persistent spare watermark retention policy.
#include "mirror_swap_policy.hpp"
#include "direct_mirror_swap.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

using strata::poly::MirrorEnvMode;
using strata::poly::PersistentMirrorPlan;
using strata::poly::clamp_win_auto_persistent_budget;
using strata::poly::clamp_win_mirror_persistent_budget;
using strata::poly::compute_persistent_mirror_plan;
using strata::poly::kPersistentMirrorMaxExtraSpares;
using strata::poly::kPersistentMirrorMaxPreMirror;
using strata::poly::kPersistentMirrorMinHeadroomBytes;
using strata::poly::kPersistentMirrorMinSpareBytes;
using strata::poly::kWinAutoPersistentMaxOutsideBytes;
using strata::poly::kWinAutoPersistentMaxPreMirror;
using strata::poly::kWinAutoPersistentMaxTotalBytes;
using strata::poly::kWinAutoPersistentMinHeadroomBytes;
using strata::poly::kWinWddmPinnedTotalPct;
using strata::poly::kWinWddmRuntimePinnedReserveBytes;
using strata::poly::mirror_env_explicit_on;
using strata::poly::mirror_env_wants_persistent;
using strata::poly::parse_mirror_env;
using strata::poly::should_auto_win_persistent_mirror;
using strata::poly::should_keep_persistent_mirror_for_trade;
using strata::poly::should_use_direct_swap;
using strata::poly::win_auto_persistent_exceeds_ceiling;
using strata::poly::win_auto_persistent_max_pre_mirror;
using strata::poly::win_auto_persistent_should_drop_lent;
using strata::poly::win_wddm_mirror_exceeds_cap;
using strata::poly::win_wddm_mirror_pinned_cap_bytes;
using strata::poly::win_wddm_mirror_should_drop_lent;

int main() {
    int bad = 0;
    const auto check = [&](bool ok, const char* why) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", why);
            ++bad;
        }
    };

    constexpr size_t kMiB = size_t(1) << 20;
    constexpr size_t kGiB = size_t(1) << 30;
    constexpr size_t kAvgSlot = 2 * kMiB + 256 * size_t(1024);   // 2.25 MiB

    // 1) STRATA_POLY_MIRROR parser contract: default/auto, off, normal on, opt-in persistent.
    for (const char* v : {static_cast<const char*>(nullptr), "", "auto", "unknown", "2"}) {
        const MirrorEnvMode m = parse_mirror_env(v);
        check(m == MirrorEnvMode::kAuto && !mirror_env_explicit_on(m) && !mirror_env_wants_persistent(m),
              v ? v : "<nullptr>");
    }
    for (const char* v : {"0", "off", "OFF", "false", "FALSE", "no", "NO"}) {
        const MirrorEnvMode m = parse_mirror_env(v);
        check(m == MirrorEnvMode::kOff && !mirror_env_explicit_on(m) && !mirror_env_wants_persistent(m), v);
    }
    for (const char* v : {"1", "on", "ON", "true", "TRUE", "yes", "YES"}) {
        const MirrorEnvMode m = parse_mirror_env(v);
        check(m == MirrorEnvMode::kOn && mirror_env_explicit_on(m) && !mirror_env_wants_persistent(m), v);
    }
    for (const char* v : {"persistent", "PERSISTENT", "Persistent"}) {
        const MirrorEnvMode m = parse_mirror_env(v);
        check(m == MirrorEnvMode::kPersistent && mirror_env_explicit_on(m) && mirror_env_wants_persistent(m), v);
    }

    // 2) Default (persistent_opt_in == false) ALWAYS disables persistent_keep across all OSes/backends (0 B extra RAM).
    {
        for (bool is_win : {false, true}) {
            for (bool is_sycl : {false, true}) {
                for (bool is_uma : {false, true}) {
                    const PersistentMirrorPlan p = compute_persistent_mirror_plan(
                        /*persistent_opt_in=*/false, is_win, /*lock_experts=*/false,
                        64 * kGiB, 9 * kGiB + 512 * kMiB, 6 * kGiB, kAvgSlot, 6313, is_sycl, is_uma);
                    check(!p.persistent_keep && p.pre_mirror_resident_count == 0 && p.extra_spare_count == 0,
                          "default (persistent_opt_in=false) disables persistent mirror everywhere");
                }
            }
        }
    }

    // 3) Explicit STRATA_POLY_MIRROR=persistent enables on Linux/Windows/SYCL/UMA when host RAM headroom allows.
    {
        const PersistentMirrorPlan p_linux = compute_persistent_mirror_plan(
            true, false, false, 45 * kGiB, 9 * kGiB + 512 * kMiB, 6 * kGiB, kAvgSlot, 6313, false, false);
        check(p_linux.persistent_keep && p_linux.pre_mirror_resident_count == kPersistentMirrorMaxPreMirror &&
                  p_linux.extra_spare_count == kPersistentMirrorMaxExtraSpares,
              "Linux opt-in persistent enables within 1024/256 caps");

        const PersistentMirrorPlan p_win = compute_persistent_mirror_plan(
            true, true, false, 45 * kGiB, 9 * kGiB + 512 * kMiB, 6 * kGiB, kAvgSlot, 6313, false, false);
        check(p_win.persistent_keep && p_win.pre_mirror_resident_count == kPersistentMirrorMaxPreMirror &&
                  p_win.extra_spare_count == kPersistentMirrorMaxExtraSpares,
              "Windows opt-in persistent enables within caps when RAM headroom fits");

        const PersistentMirrorPlan p_sycl = compute_persistent_mirror_plan(
            true, false, false, 45 * kGiB, 9 * kGiB + 512 * kMiB, 6 * kGiB, kAvgSlot, 6313, true, false);
        check(p_sycl.persistent_keep && p_sycl.pre_mirror_resident_count == kPersistentMirrorMaxPreMirror &&
                  p_sycl.extra_spare_count == kPersistentMirrorMaxExtraSpares,
              "SYCL opt-in persistent enables within caps when RAM headroom fits");

        const PersistentMirrorPlan p_uma = compute_persistent_mirror_plan(
            true, false, false, 45 * kGiB, 9 * kGiB + 512 * kMiB, 6 * kGiB, kAvgSlot, 6313, false, true);
        check(p_uma.persistent_keep && p_uma.pre_mirror_resident_count == kPersistentMirrorMaxPreMirror &&
                  p_uma.extra_spare_count == kPersistentMirrorMaxExtraSpares,
              "UMA opt-in persistent enables within caps when RAM headroom fits");
    }

    // 4) Tight RAM disables even when STRATA_POLY_MIRROR=persistent is requested (headroom guard).
    {
        const PersistentMirrorPlan p_exact = compute_persistent_mirror_plan(
            true, false, false, 16 * kGiB, 10 * kGiB, 6 * kGiB, kAvgSlot, 4000);
        check(!p_exact.persistent_keep && p_exact.pre_mirror_resident_count == 0 && p_exact.extra_spare_count == 0,
              "avail == base + headroom disables persistent mirror");

        const PersistentMirrorPlan p_below = compute_persistent_mirror_plan(
            true, false, false, 14 * kGiB, 10 * kGiB, 6 * kGiB, kAvgSlot, 4000);
        check(!p_below.persistent_keep && p_below.pre_mirror_resident_count == 0 && p_below.extra_spare_count == 0,
              "avail < base + headroom disables persistent mirror");

        const PersistentMirrorPlan p_tiny = compute_persistent_mirror_plan(
            true, false, false, 16 * kGiB + kPersistentMirrorMinSpareBytes - 1,
            10 * kGiB, 6 * kGiB, kAvgSlot, 4000);
        check(!p_tiny.persistent_keep && p_tiny.pre_mirror_resident_count == 0 && p_tiny.extra_spare_count == 0,
              "spare_ram < 256 MiB disables persistent mirror");
    }

    // 5) High-RAM 16G-VRAM opt-in scenario: avail=45 GiB, base=9.5 GiB, headroom=6 GiB, remaining_cached=6313.
    {
        const size_t avail = 45 * kGiB;
        const size_t base = 9 * kGiB + 512 * kMiB;
        const size_t headroom = kPersistentMirrorMinHeadroomBytes;
        const PersistentMirrorPlan p = compute_persistent_mirror_plan(
            true, false, false, avail, base, headroom, kAvgSlot, 6313);
        const size_t spare_ram = avail - base - headroom;
        const size_t extra_bytes = (p.pre_mirror_resident_count + p.extra_spare_count) * kAvgSlot;
        check(p.persistent_keep, "opt-in high-RAM enables persistent_keep");
        check(p.pre_mirror_resident_count == 1024, "opt-in high-RAM pre_mirror == 1024");
        check(p.extra_spare_count == 256, "opt-in high-RAM extra_spares == 256");
        check(extra_bytes < spare_ram, "opt-in high-RAM extra bytes well below spare RAM");
    }

    // 6) Medium RAM opt-in scenario: avail=20 GiB, base=12 GiB, headroom=6 GiB -> spare_ram=2 GiB, gracefully capped.
    {
        const size_t avail = 20 * kGiB;
        const size_t base = 12 * kGiB;
        const size_t headroom = 6 * kGiB;
        const size_t spare_ram = avail - base - headroom;   // 2 GiB
        const PersistentMirrorPlan p = compute_persistent_mirror_plan(
            true, false, true, avail, base, headroom, kAvgSlot, 6313);
        const size_t pre_bytes = p.pre_mirror_resident_count * kAvgSlot;
        const size_t extra_bytes = (p.pre_mirror_resident_count + p.extra_spare_count) * kAvgSlot;
        check(p.persistent_keep, "Medium RAM opt-in enables persistent_keep");
        check(p.pre_mirror_resident_count > 0 && p.pre_mirror_resident_count < 1024,
              "Medium RAM caps pre_mirror below 1024 within 60% spare budget");
        check(pre_bytes <= (spare_ram * 60) / 100, "Medium RAM pre_mirror stays within 60% of spare RAM");
        check(p.extra_spare_count > 0 && p.extra_spare_count < 256,
              "Medium RAM caps extra_spares below 256 within 20% remaining budget");
        check(extra_bytes <= spare_ram, "Medium RAM total extra stays inside spare_ram");
    }

    // 7) Bounded by remaining_cached_experts when smaller than 1024 / 1280.
    {
        const PersistentMirrorPlan p_small = compute_persistent_mirror_plan(
            true, false, false, 45 * kGiB, 9 * kGiB, 6 * kGiB, kAvgSlot, 500);
        check(p_small.persistent_keep && p_small.pre_mirror_resident_count == 500 && p_small.extra_spare_count == 0,
              "remaining_cached=500 -> pre_mirror=500, extra_spares=0");

        const PersistentMirrorPlan p_mid = compute_persistent_mirror_plan(
            true, false, false, 45 * kGiB, 9 * kGiB, 6 * kGiB, kAvgSlot, 1100);
        check(p_mid.persistent_keep && p_mid.pre_mirror_resident_count == 1024 && p_mid.extra_spare_count == 76,
              "remaining_cached=1100 -> pre_mirror=1024, extra_spares=76");
    }

    // 8) Zero-buffer guard: when remaining_cached > 0 but avg_slot_bytes exceeds both budgets, keep disabled.
    {
        const PersistentMirrorPlan p_nobuf = compute_persistent_mirror_plan(
            true, false, false, 16 * kGiB + 300 * kMiB, 10 * kGiB, 6 * kGiB, 200 * kMiB, 100);
        check(!p_nobuf.persistent_keep && p_nobuf.pre_mirror_resident_count == 0 && p_nobuf.extra_spare_count == 0,
              "huge avg_slot_bytes producing 0 pre_mirror and 0 extra_spares disables persistent_keep");
    }

    // 9) Edge cases: avg_slot_bytes == 0, remaining_cached == 0, avail_bytes == 0, overflow inputs.
    {
        const PersistentMirrorPlan p_zero_slot = compute_persistent_mirror_plan(
            true, false, false, 45 * kGiB, 9 * kGiB, 6 * kGiB, 0, 6313);
        check(!p_zero_slot.persistent_keep && p_zero_slot.pre_mirror_resident_count == 0 &&
                  p_zero_slot.extra_spare_count == 0,
              "avg_slot_bytes==0 disables cleanly without div0");

        const PersistentMirrorPlan p_zero_cached = compute_persistent_mirror_plan(
            true, false, false, 45 * kGiB, 9 * kGiB, 6 * kGiB, kAvgSlot, 0);
        check(p_zero_cached.persistent_keep && p_zero_cached.pre_mirror_resident_count == 0 &&
                  p_zero_cached.extra_spare_count == 0,
              "remaining_cached==0 keeps persistent_keep=true with 0 extra");

        const PersistentMirrorPlan p_zero_avail = compute_persistent_mirror_plan(
            true, false, false, 0, 9 * kGiB, 6 * kGiB, kAvgSlot, 6313);
        check(!p_zero_avail.persistent_keep && p_zero_avail.pre_mirror_resident_count == 0 &&
                  p_zero_avail.extra_spare_count == 0,
              "avail_bytes==0 disables cleanly without underflow");

        const size_t kMax = std::numeric_limits<size_t>::max();
        const PersistentMirrorPlan p_ovf = compute_persistent_mirror_plan(
            true, false, false, 64 * kGiB, kMax - 1024, 6 * kGiB, kAvgSlot, 6313);
        check(!p_ovf.persistent_keep && p_ovf.pre_mirror_resident_count == 0 && p_ovf.extra_spare_count == 0,
              "base_mirror_bytes + headroom_bytes overflow disables cleanly");
    }

    // 10) Watermark guard: should_keep_persistent_mirror_for_trade().
    {
        check(!should_keep_persistent_mirror_for_trade(false, 100, 65),
              "watermark: disabled persistent_keep always returns false");
        check(!should_keep_persistent_mirror_for_trade(true, 100, 0),
              "watermark: base_spares==0 returns false safely");
        check(!should_keep_persistent_mirror_for_trade(true, 0, 65),
              "watermark: exhausted spares (0 < 65) returns false so spares refill");
        check(!should_keep_persistent_mirror_for_trade(true, 64, 65),
              "watermark: just below base_spares (64 < 65) returns false");
        check(should_keep_persistent_mirror_for_trade(true, 65, 65),
              "watermark: at base_spares (65 == 65) keeps mirror persistent");
        check(should_keep_persistent_mirror_for_trade(true, 321, 65),
              "watermark: above base_spares (321 >= 65) keeps mirror persistent");
    }

    // 11) Windows sm120-8g-wddm-32g auto persistent mirror policy: should_auto_win_persistent_mirror().
    {
        constexpr size_t kIQ3S = size_t(9114) * kMiB;      // ~8.9 GiB cold experts
        constexpr size_t kPole4 = kWinAutoPersistentMaxOutsideBytes;  // exact 10.0 GiB ceiling
        constexpr size_t kNVFP4 = size_t(14131) * kMiB;    // ~13.8 GiB cold experts
        constexpr size_t kUDQ4 = size_t(17613) * kMiB;     // ~17.2 GiB cold experts
        constexpr size_t kFloor3G = 3 * kGiB;

        // IQ3_S (8.9 GiB) & Pole 4 exact ceiling (10.0 GiB) with >= 8 GiB headroom -> auto-promote!
        check(should_auto_win_persistent_mirror(true, MirrorEnvMode::kAuto, false, false, kIQ3S, 20 * kGiB, kFloor3G),
              "auto_win_persist: IQ3_S 8.9G @ 20G avail -> true");
        check(should_auto_win_persistent_mirror(true, MirrorEnvMode::kAuto, false, false, kIQ3S,
                                                kIQ3S + kWinAutoPersistentMinHeadroomBytes, kFloor3G),
              "auto_win_persist: IQ3_S 8.9G at exact 8G headroom -> true");
        check(should_auto_win_persistent_mirror(true, MirrorEnvMode::kAuto, false, false, kPole4, 18 * kGiB, kFloor3G),
              "auto_win_persist: Pole 4 exact 10.0G outside @ 18G avail -> true");

        // Oversize checkpoints (> 10.0 GiB): NVFP4, UD-Q4_K_XL, and 10G+1 -> false (stay on bulk_pin_mirror).
        check(!should_auto_win_persistent_mirror(true, MirrorEnvMode::kAuto, false, false, kPole4 + 1, 24 * kGiB,
                                                 kFloor3G),
              "auto_win_persist: 10.0G + 1 -> false");
        check(!should_auto_win_persistent_mirror(true, MirrorEnvMode::kAuto, false, false, kNVFP4, 24 * kGiB, kFloor3G),
              "auto_win_persist: NVFP4 13.8G -> false");
        check(!should_auto_win_persistent_mirror(true, MirrorEnvMode::kAuto, false, false, kUDQ4, 28 * kGiB, kFloor3G),
              "auto_win_persist: UD-Q4_K_XL 17.2G -> false");
        check(!should_auto_win_persistent_mirror(true, MirrorEnvMode::kAuto, false, false, 0, 24 * kGiB, kFloor3G),
              "auto_win_persist: outside == 0 -> false");

        // Tight RAM & host_min_free_bytes headroom/overflow checks.
        check(!should_auto_win_persistent_mirror(true, MirrorEnvMode::kAuto, false, false, kIQ3S, kIQ3S, kFloor3G),
              "auto_win_persist: avail == outside -> false");
        check(!should_auto_win_persistent_mirror(true, MirrorEnvMode::kAuto, false, false, kIQ3S, kIQ3S - 1, kFloor3G),
              "auto_win_persist: avail < outside -> false");
        check(!should_auto_win_persistent_mirror(true, MirrorEnvMode::kAuto, false, false, kIQ3S,
                                                 kIQ3S + kWinAutoPersistentMinHeadroomBytes - 1, kFloor3G),
              "auto_win_persist: avail - outside == 8G - 1 -> false");
        // host_min_free_bytes = 5 GiB -> floor + 4 GiB = 9 GiB > 8 GiB.
        check(!should_auto_win_persistent_mirror(true, MirrorEnvMode::kAuto, false, false, kIQ3S, kIQ3S + 9 * kGiB - 1,
                                                 5 * kGiB),
              "auto_win_persist: high host_min_free_bytes (5G -> 9G headroom) blocks 9G-1");
        check(should_auto_win_persistent_mirror(true, MirrorEnvMode::kAuto, false, false, kIQ3S, kIQ3S + 9 * kGiB,
                                                5 * kGiB),
              "auto_win_persist: high host_min_free_bytes (5G -> 9G headroom) allows exact 9G");
        constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
        check(!should_auto_win_persistent_mirror(true, MirrorEnvMode::kAuto, false, false, kIQ3S, 24 * kGiB, kMaxSz),
              "auto_win_persist: host_min_free_bytes == SIZE_MAX saturates safely to false");
        check(!should_auto_win_persistent_mirror(true, MirrorEnvMode::kAuto, false, false, kIQ3S, 24 * kGiB,
                                                 kMaxSz - kGiB),
              "auto_win_persist: host_min_free_bytes near SIZE_MAX saturates safely to false");

        // Explicit env / cap / tier-off overrides MUST suppress auto-promotion.
        check(!should_auto_win_persistent_mirror(false, MirrorEnvMode::kAuto, false, false, kIQ3S, 20 * kGiB, kFloor3G),
              "auto_win_persist: tier_default=false -> false");
        check(!should_auto_win_persistent_mirror(true, MirrorEnvMode::kOff, false, false, kIQ3S, 20 * kGiB, kFloor3G),
              "auto_win_persist: STRATA_POLY_MIRROR=0 -> false");
        check(!should_auto_win_persistent_mirror(true, MirrorEnvMode::kOn, false, false, kIQ3S, 20 * kGiB, kFloor3G),
              "auto_win_persist: STRATA_POLY_MIRROR=1 -> false");
        check(!should_auto_win_persistent_mirror(true, MirrorEnvMode::kPersistent, false, false, kIQ3S, 20 * kGiB,
                                                 kFloor3G),
              "auto_win_persist: explicit STRATA_POLY_MIRROR=persistent -> false");
        check(!should_auto_win_persistent_mirror(true, MirrorEnvMode::kAuto, true, false, kIQ3S, 20 * kGiB, kFloor3G),
              "auto_win_persist: explicit bulk_pin env -> false");
        check(!should_auto_win_persistent_mirror(true, MirrorEnvMode::kAuto, false, true, kIQ3S, 20 * kGiB, kFloor3G),
              "auto_win_persist: ram_pool_or_cap_active -> false");
    }

    // 12) Auto persistent mirror 12.0 GiB WDDM cliff clamp: clamp_win_auto_persistent_budget().
    {
        // auto_win_persist == false: explicit STRATA_POLY_MIRROR=persistent passes through untouched.
        check(clamp_win_auto_persistent_budget(10 * kGiB, 9 * kGiB, false) == 10 * kGiB,
              "clamp_win_auto: auto=false passes large budget unchanged");
        check(clamp_win_auto_persistent_budget(4 * kGiB, 14 * kGiB, false) == 4 * kGiB,
              "clamp_win_auto: auto=false passes budget unchanged even when base > 12G");

        // auto_win_persist == true: strictly caps base + budget <= 12.0 GiB.
        check(clamp_win_auto_persistent_budget(6 * kGiB, 9 * kGiB, true) == 3 * kGiB,
              "clamp_win_auto: auto=true clamps 9G + 6G down to 3G room (12G total)");
        check(clamp_win_auto_persistent_budget(2 * kGiB, 9 * kGiB, true) == 2 * kGiB,
              "clamp_win_auto: auto=true preserves budget when base + budget < 12G");
        check(clamp_win_auto_persistent_budget(4 * kGiB, kWinAutoPersistentMaxTotalBytes, true) == 0,
              "clamp_win_auto: auto=true base == 12G -> 0");
        check(clamp_win_auto_persistent_budget(4 * kGiB, kWinAutoPersistentMaxTotalBytes + kGiB, true) == 0,
              "clamp_win_auto: auto=true base > 12G -> 0");

        // End-to-end check with compute_persistent_mirror_plan on IQ3_S (base=9.2 GiB, avail=22 GiB, slot=1.3 MiB):
        const size_t base = 9 * kGiB + 200 * kMiB;
        const size_t avail = 22 * kGiB;
        const size_t headroom = kPersistentMirrorMinHeadroomBytes;
        const size_t raw_budget = avail - base - headroom;
        const size_t clamped = clamp_win_auto_persistent_budget(raw_budget, base, true);
        const size_t eff_avail = base + headroom + clamped;
        const size_t iq3_slot = size_t(1310720);  // 1.25 MiB
        const PersistentMirrorPlan p = compute_persistent_mirror_plan(
            true, true, false, eff_avail, base, headroom, iq3_slot, 3000, false, false);
        const size_t extra = (p.pre_mirror_resident_count + p.extra_spare_count) * iq3_slot;
        check(p.persistent_keep && p.pre_mirror_resident_count == 1024 && p.extra_spare_count > 0,
              "auto_win_persist E2E IQ3_S: enables 1024 pre-mirror + extra spares");
        check(base + extra <= kWinAutoPersistentMaxTotalBytes,
              "auto_win_persist E2E IQ3_S: total pinned stays strictly <= 12.0 GiB");
    }

    // 13) Auto persistent mirror lent-drop & ceiling guards:
    //     win_auto_persistent_should_drop_lent() & win_auto_persistent_exceeds_ceiling().
    {
        constexpr size_t kDropLimit = kWinAutoPersistentMaxTotalBytes - kPersistentMirrorMinSpareBytes;  // 11.75 GiB
        // Exact 11.75 GiB boundary for lent drop:
        check(!win_auto_persistent_should_drop_lent(kDropLimit, true),
              "should_drop_lent: 11.75 GiB exact -> false (256 MiB spare remains)");
        check(win_auto_persistent_should_drop_lent(kDropLimit + 1, true),
              "should_drop_lent: 11.75 GiB + 1 -> true");
        check(win_auto_persistent_should_drop_lent(12 * kGiB + 512 * kMiB, true),
              "should_drop_lent: 12.5 GiB -> true");
        check(!win_auto_persistent_should_drop_lent(12 * kGiB + 512 * kMiB, false),
              "should_drop_lent: auto=false always returns false");

        // Exact 12.0 GiB boundary for base ceiling:
        check(!win_auto_persistent_exceeds_ceiling(kWinAutoPersistentMaxTotalBytes, true),
              "exceeds_ceiling: 12.0 GiB exact -> false");
        check(win_auto_persistent_exceeds_ceiling(kWinAutoPersistentMaxTotalBytes + 1, true),
              "exceeds_ceiling: 12.0 GiB + 1 -> true");
        check(!win_auto_persistent_exceeds_ceiling(14 * kGiB, false),
              "exceeds_ceiling: auto=false always returns false");

        // E2E scenario: outside = 9.8 GiB, spares = 0.1 GiB, lent = 2.5 GiB -> total_with_lent = 12.4 GiB.
        // should_drop_lent drops lent -> base_total = 9.9 GiB (<= 12.0 GiB), clamp gives 2.1 GiB,
        // compute_persistent_mirror_plan keeps persistent_keep=true with total strictly <= 12.0 GiB!
        const size_t base_no_lent = 9 * kGiB + 922 * kMiB;      // ~9.9 GiB (9.8G cold + 0.1G spares)
        const size_t lent_bytes = 2 * kGiB + 512 * kMiB;        // 2.5 GiB lent
        const size_t total_with_lent = base_no_lent + lent_bytes;  // ~12.4 GiB
        check(win_auto_persistent_should_drop_lent(total_with_lent, true),
              "E2E 9.8G+2.5G lent: triggers lent drop (> 11.75 GiB)");
        check(!win_auto_persistent_exceeds_ceiling(base_no_lent, true),
              "E2E 9.8G+2.5G lent: post-drop base_total ~9.9 GiB fits <= 12.0 GiB");
        const size_t avail = 22 * kGiB;
        const size_t headroom = kPersistentMirrorMinHeadroomBytes;
        const size_t raw_budget = avail - base_no_lent - headroom;
        const size_t clamped = clamp_win_auto_persistent_budget(raw_budget, base_no_lent, true);
        check(clamped == kWinAutoPersistentMaxTotalBytes - base_no_lent,
              "E2E 9.8G+2.5G lent: clamped budget equals exact 12.0 GiB - base_total (~2.1 GiB)");
        const size_t eff_avail = base_no_lent + headroom + clamped;
        const size_t iq3_slot = size_t(1310720);  // 1.25 MiB
        const PersistentMirrorPlan p = compute_persistent_mirror_plan(
            true, true, false, eff_avail, base_no_lent, headroom, iq3_slot, 3000, false, false);
        const size_t extra = (p.pre_mirror_resident_count + p.extra_spare_count) * iq3_slot;
        check(p.persistent_keep && p.pre_mirror_resident_count > 0 && p.extra_spare_count > 0,
              "E2E 9.8G+2.5G lent: persistent_keep stays ON after dropping lent");
        check(base_no_lent + extra <= kWinAutoPersistentMaxTotalBytes,
              "E2E 9.8G+2.5G lent: final pinned total stays strictly <= 12.0 GiB");
    }

    // 14) Auto persistent mirror pre-mirror cap expansion (1536 vs 1024) + should_use_direct_swap().
    {
        check(win_auto_persistent_max_pre_mirror(false) == kPersistentMirrorMaxPreMirror,
              "max_pre_mirror(auto=false) stays at 1024");
        check(win_auto_persistent_max_pre_mirror(true) == kWinAutoPersistentMaxPreMirror &&
                  kWinAutoPersistentMaxPreMirror == 1536,
              "max_pre_mirror(auto=true) expands to 1536");

        // With ample clamped budget below 12.0 GiB (base=8.8 GiB -> 3.2 GiB room, 60% = 1.92 GiB, slot=1.25 MiB -> 1572 -> cap 1536):
        const size_t base = 8 * kGiB + 800 * kMiB;
        const size_t avail = 24 * kGiB;
        const size_t headroom = kPersistentMirrorMinHeadroomBytes;
        const size_t raw_budget = avail - base - headroom;
        const size_t clamped = clamp_win_auto_persistent_budget(raw_budget, base, true);
        const size_t eff_avail = base + headroom + clamped;
        const size_t iq3_slot = size_t(1310720);  // 1.25 MiB
        const PersistentMirrorPlan p_auto = compute_persistent_mirror_plan(
            true, true, false, eff_avail, base, headroom, iq3_slot, 3000, false, false,
            win_auto_persistent_max_pre_mirror(true));
        const size_t extra_auto = (p_auto.pre_mirror_resident_count + p_auto.extra_spare_count) * iq3_slot;
        check(p_auto.persistent_keep && p_auto.pre_mirror_resident_count == kWinAutoPersistentMaxPreMirror &&
                  p_auto.extra_spare_count > 0,
              "auto_win_persist with 1536 cap reaches 1536 pre-mirrored residents + extra spares");
        check(base + extra_auto <= kWinAutoPersistentMaxTotalBytes,
              "auto_win_persist 1536 cap still respects 12.0 GiB WDDM ceiling");

        // Explicit STRATA_POLY_MIRROR=persistent (auto=false) stays capped at 1024 even with abundant RAM.
        const PersistentMirrorPlan p_explicit = compute_persistent_mirror_plan(
            true, true, false, 48 * kGiB, base, headroom, iq3_slot, 3000, false, false,
            win_auto_persistent_max_pre_mirror(false));
        check(p_explicit.persistent_keep && p_explicit.pre_mirror_resident_count == kPersistentMirrorMaxPreMirror,
              "explicit persistent stays capped at 1024");

        // should_use_direct_swap() truth table across all 8 combinations:
        check(!should_use_direct_swap(false, false, false), "direct_swap(0,0,0)==false");
        check(!should_use_direct_swap(false, false, true), "direct_swap(0,0,1)==false");
        check(!should_use_direct_swap(false, true, false), "direct_swap(0,1,0)==false");
        check(!should_use_direct_swap(false, true, true), "direct_swap(0,1,1)==false");
        check(!should_use_direct_swap(true, false, false), "direct_swap(1,0,0)==false");
        check(should_use_direct_swap(true, false, true), "direct_swap(1,0,1)==true (persistent mirror_of_)");
        check(should_use_direct_swap(true, true, false), "direct_swap(1,1,0)==true (bulk_pin_)");
        check(should_use_direct_swap(true, true, true), "direct_swap(1,1,1)==true");
    }

    // 15) Host unit tests for try_submit_direct_mirror_swap_with_ops(): happy paths, rejection guards,
    //     pre-enqueue rollback, and post-enqueue rollback (including sync-before-spare-return ordering).
    {
        struct MockSwap {
            enum { kFree, kAsked, kSent };
            std::atomic<int> at{kFree};
            uint8_t* slot = nullptr;
            void* done = nullptr;
            int32_t from = -1;
            int64_t takes = -1;
            const uint8_t* mirror = nullptr;
            uint8_t* spare = nullptr;
            int64_t out = -1;
            void* freed = nullptr;
            bool wait_freed = false;
        };

        struct MockOps {
            std::vector<std::vector<uint8_t*>>* mirror_spare = nullptr;
            int out_trade = 0;
            std::vector<std::string> log;
            std::vector<size_t> copy_sizes;
            int fail_wait = 0;
            int fail_d2h = 0;
            int fail_h2d_idx = -1;  // 0-based h2d call index to fail
            int fail_h2d_err = 0;
            int fail_record = 0;
            int h2d_calls = 0;
            int sync_calls = 0;
            size_t spare_count_at_sync = std::numeric_limits<size_t>::max();

            int wait_event(void* ev) {
                (void) ev;
                log.push_back("wait");
                return fail_wait;
            }
            int memcpy_d2h(void* dst, const void* src, size_t bytes) {
                (void) dst;
                (void) src;
                log.push_back("d2h");
                copy_sizes.push_back(bytes);
                return fail_d2h;
            }
            int memcpy_h2d(void* dst, const void* src, size_t bytes) {
                (void) dst;
                (void) src;
                const int idx = h2d_calls++;
                log.push_back("h2d");
                copy_sizes.push_back(bytes);
                return (idx == fail_h2d_idx) ? fail_h2d_err : 0;
            }
            int record_event(void* ev) {
                (void) ev;
                log.push_back("record");
                return fail_record;
            }
            void sync_stream() {
                ++sync_calls;
                log.push_back("sync");
                if (mirror_spare && out_trade >= 0 && static_cast<size_t>(out_trade) < mirror_spare->size()) {
                    spare_count_at_sync = (*mirror_spare)[static_cast<size_t>(out_trade)].size();
                }
            }
        };

        int done_tok = 1;
        int freed_tok = 2;
        uint8_t vram_slot[64] = {};
        uint8_t mirror_buf[64] = {};
        uint8_t spare_buf[64] = {};
        uint8_t bulk_gu_buf[64] = {};
        uint8_t bulk_d_buf[64] = {};

        struct Fixture {
            MockSwap swaps[2];
            std::mutex swap_m;
            std::mutex swap_st_m;
            bool swap_busy = false;
            uint8_t* out_slot_ref = nullptr;
            std::vector<std::vector<uint8_t*>> mirror_spare = {{}};
            std::vector<size_t> mirror_stride = {1024};
            std::vector<uint8_t> coming = {0, 1, 0, 0};
            std::vector<uint8_t> kept = {1, 0, 1, 0};
            int cached = 10;
            bool slots_table_dirty = false;
            std::atomic<int64_t> htod_bytes{0};
            std::atomic<int64_t> htod_count{0};
            MockOps ops;

            void init_mirror(uint8_t* slot_ptr, const uint8_t* mir_ptr, uint8_t* sp_ptr,
                             void* done_ptr, void* freed_ptr, bool wait_freed) {
                swaps[0].at.store(MockSwap::kFree);
                swaps[1].at.store(MockSwap::kFree);
                swaps[0].slot = slot_ptr;
                swaps[0].done = done_ptr;
                swaps[0].freed = freed_ptr;
                swaps[0].wait_freed = wait_freed;
                swaps[0].from = -1;
                swaps[0].takes = -1;
                swaps[0].mirror = mir_ptr;
                swaps[0].spare = sp_ptr;
                swaps[0].out = sp_ptr ? 2 : -1;
                out_slot_ref = nullptr;
                mirror_spare = {{}};
                coming = {0, 1, 0, 0};
                kept = {1, 0, 1, 0};
                cached = 10;
                slots_table_dirty = false;
                htod_bytes.store(0);
                htod_count.store(0);
                ops = MockOps{};
                ops.mirror_spare = &mirror_spare;
                ops.out_trade = 0;
            }
        };

        // 15a) Happy path: mirror without spare -> [h2d, record], htod_count += 1, kSent.
        {
            Fixture f;
            f.init_mirror(vram_slot, mirror_buf, nullptr, &done_tok, &freed_tok, false);
            const auto r = strata::poly::try_submit_direct_mirror_swap_with_ops(
                true, false, true, &f.swaps[0], f.swaps, 2, f.swap_m, f.swap_st_m, f.swap_busy, f.out_slot_ref, false,
                1024, 0, f.mirror_spare, f.mirror_stride, 600, 300, false, nullptr, nullptr, 1, 2, f.coming, false, 0,
                f.kept, f.cached, f.slots_table_dirty, f.htod_bytes, f.htod_count, 0, f.ops);
            check(r.handled && r.err == 0, "15a: mirror no-spare succeeds");
            check(f.swaps[0].at.load() == MockSwap::kSent, "15a: state == kSent");
            check(f.ops.log.size() == 2 && f.ops.log[0] == "h2d" && f.ops.log[1] == "record",
                  "15a: exact op sequence [h2d, record]");
            check(f.ops.copy_sizes.size() == 1 && f.ops.copy_sizes[0] == 900, "15a: H2D size == gu2 + d_bytes");
            check(f.htod_bytes.load() == 900 && f.htod_count.load() == 1, "15a: htod telemetry +900 / +1");
            check(f.cached == 10 && f.out_slot_ref == nullptr, "15a: cached & out_slot_ref unchanged");
        }

        // 15b) Happy path: mirror with spare + wait_freed -> [wait, d2h, h2d, record], htod_count += 1, kSent.
        {
            Fixture f;
            f.init_mirror(vram_slot, mirror_buf, spare_buf, &done_tok, &freed_tok, true);
            const auto r = strata::poly::try_submit_direct_mirror_swap_with_ops(
                true, false, true, &f.swaps[0], f.swaps, 2, f.swap_m, f.swap_st_m, f.swap_busy, f.out_slot_ref, false,
                960, 0, f.mirror_spare, f.mirror_stride, 600, 300, false, nullptr, nullptr, 1, 2, f.coming, false, 0,
                f.kept, f.cached, f.slots_table_dirty, f.htod_bytes, f.htod_count, 0, f.ops);
            check(r.handled && r.err == 0, "15b: mirror with spare + wait_freed succeeds");
            check(f.swaps[0].at.load() == MockSwap::kSent && !f.swaps[0].wait_freed, "15b: kSent & wait_freed cleared");
            check(f.ops.log.size() == 4 && f.ops.log[0] == "wait" && f.ops.log[1] == "d2h" &&
                      f.ops.log[2] == "h2d" && f.ops.log[3] == "record",
                  "15b: exact op order [wait, d2h, h2d, record]");
            check(f.ops.copy_sizes.size() == 2 && f.ops.copy_sizes[0] == 960 && f.ops.copy_sizes[1] == 900,
                  "15b: D2H copies out_slot_bytes (960) before H2D (900)");
            check(f.htod_bytes.load() == 900 && f.htod_count.load() == 1, "15b: htod telemetry +900 / +1");
        }

        // 15c) Happy path: bulk_pin 2-copy + wait_freed -> [wait, h2d(gu), h2d(d), record], htod_count += 2, kSent.
        {
            Fixture f;
            f.init_mirror(vram_slot, nullptr, nullptr, &done_tok, &freed_tok, true);
            const auto r = strata::poly::try_submit_direct_mirror_swap_with_ops(
                true, false, true, &f.swaps[0], f.swaps, 2, f.swap_m, f.swap_st_m, f.swap_busy, f.out_slot_ref, false,
                960, 0, f.mirror_spare, f.mirror_stride, 600, 300, false, bulk_gu_buf, bulk_d_buf, 1, 2, f.coming,
                false, 0, f.kept, f.cached, f.slots_table_dirty, f.htod_bytes, f.htod_count, 0, f.ops);
            check(r.handled && r.err == 0, "15c: bulk_pin 2-copy succeeds");
            check(f.swaps[0].at.load() == MockSwap::kSent && !f.swaps[0].wait_freed, "15c: kSent & wait_freed cleared");
            check(f.ops.log.size() == 4 && f.ops.log[0] == "wait" && f.ops.log[1] == "h2d" &&
                      f.ops.log[2] == "h2d" && f.ops.log[3] == "record",
                  "15c: exact op order [wait, h2d, h2d, record]");
            check(f.ops.copy_sizes.size() == 2 && f.ops.copy_sizes[0] == 600 && f.ops.copy_sizes[1] == 300,
                  "15c: bulk copy sizes [gu2=600, d=300]");
            check(f.htod_bytes.load() == 900 && f.htod_count.load() == 2, "15c: htod telemetry +900 / +2");
        }

        // 15d) Rejection guards: handled==false, zero ops called, zero state mutation.
        {
            const auto check_rejected = [&](const char* label, bool active, bool asked, bool busy, bool peer_asked,
                                            bool out_planar, size_t out_bytes, bool warm_pin, bool use_bulk) {
                Fixture f;
                f.init_mirror(vram_slot, use_bulk ? nullptr : mirror_buf, use_bulk ? nullptr : spare_buf,
                              &done_tok, &freed_tok, true);
                f.swap_busy = busy;
                if (peer_asked) f.swaps[1].at.store(MockSwap::kAsked);
                const auto r = strata::poly::try_submit_direct_mirror_swap_with_ops(
                    active, asked, true, &f.swaps[0], f.swaps, 2, f.swap_m, f.swap_st_m, f.swap_busy, f.out_slot_ref,
                    out_planar, out_bytes, 0, f.mirror_spare, f.mirror_stride, 600, 300, warm_pin,
                    use_bulk ? bulk_gu_buf : nullptr, use_bulk ? bulk_d_buf : nullptr, 1, 2, f.coming, true, 0,
                    f.kept, f.cached, f.slots_table_dirty, f.htod_bytes, f.htod_count, 0, f.ops);
                check(!r.handled && r.err == 0 && f.ops.log.empty() && f.swaps[0].at.load() == MockSwap::kFree &&
                          f.swaps[0].slot == vram_slot && f.swaps[0].wait_freed && f.coming[1] == 1 &&
                          f.cached == 10 && f.mirror_spare[0].empty(),
                      label);
            };
            check_rejected("15d: direct_swap_active=false rejected", false, false, false, false, false, 960, false, false);
            check_rejected("15d: asked=true rejected", true, true, false, false, false, 960, false, false);
            check_rejected("15d: swap_busy=true rejected", true, false, true, false, false, 960, false, false);
            check_rejected("15d: peer kAsked rejected", true, false, false, true, false, 960, false, false);
            check_rejected("15d: out_planar=true with spare rejected", true, false, false, false, true, 960, false, false);
            check_rejected("15d: out_slot_bytes > mirror_stride rejected", true, false, false, false, false, 1025, false, false);
            check_rejected("15d: has_warm_pin=true on bulk rejected", true, false, false, false, false, 960, true, true);
        }

        // 15e) Pre-enqueue failure rollbacks: wait_event fails, d2h fails, no-spare h2d fails, bulk gu fails.
        {
            // wait_event fails with spare + moved_kept=true (prev_kept_xo=0).
            {
                Fixture f;
                f.init_mirror(vram_slot, mirror_buf, spare_buf, &done_tok, &freed_tok, true);
                f.ops.fail_wait = 11;
                const auto r = strata::poly::try_submit_direct_mirror_swap_with_ops(
                    true, false, true, &f.swaps[0], f.swaps, 2, f.swap_m, f.swap_st_m, f.swap_busy, f.out_slot_ref,
                    false, 960, 0, f.mirror_spare, f.mirror_stride, 600, 300, false, nullptr, nullptr, 1, 2, f.coming,
                    true, 0, f.kept, f.cached, f.slots_table_dirty, f.htod_bytes, f.htod_count, 0, f.ops);
                check(r.handled && r.err == 11, "15e-wait: returns failing wait error");
                check(f.out_slot_ref == vram_slot, "15e-wait: restores out_slot_ref");
                check(f.cached == 10 && !f.slots_table_dirty, "15e-wait: cached & dirty untouched");
                check(f.ops.sync_calls == 0, "15e-wait: sync_stream NOT called");
                check(f.mirror_spare[0].size() == 1 && f.mirror_spare[0][0] == spare_buf,
                      "15e-wait: returns s->spare to mirror_spare[0]");
                check(f.swaps[0].spare == nullptr && f.swaps[0].out == -1 && f.swaps[0].mirror == nullptr &&
                          f.swaps[0].slot == nullptr && f.swaps[0].at.load() == MockSwap::kFree,
                      "15e-wait: clears Swap fields & kFree");
                check(f.coming[1] == 0 && f.kept[1] == 1 && f.kept[2] == 0, "15e-wait: clears coming & restores kept");
                check(f.htod_bytes.load() == 0 && f.htod_count.load() == 0, "15e-wait: htod unchanged");
            }
            // d2h fails (first copy fails -> !any_enqueued -> restore out_slot_ref, no sync_stream).
            {
                Fixture f;
                f.init_mirror(vram_slot, mirror_buf, spare_buf, &done_tok, &freed_tok, false);
                f.ops.fail_d2h = 12;
                const auto r = strata::poly::try_submit_direct_mirror_swap_with_ops(
                    true, false, true, &f.swaps[0], f.swaps, 2, f.swap_m, f.swap_st_m, f.swap_busy, f.out_slot_ref,
                    false, 960, 0, f.mirror_spare, f.mirror_stride, 600, 300, false, nullptr, nullptr, 1, 2, f.coming,
                    true, 1, f.kept, f.cached, f.slots_table_dirty, f.htod_bytes, f.htod_count, 0, f.ops);
                check(r.handled && r.err == 12 && f.out_slot_ref == vram_slot && f.cached == 10 &&
                          !f.slots_table_dirty && f.ops.sync_calls == 0 && f.mirror_spare[0].size() == 1 &&
                          f.mirror_spare[0][0] == spare_buf && f.swaps[0].at.load() == MockSwap::kFree &&
                          f.coming[1] == 0 && f.kept[1] == 1 && f.kept[2] == 1,
                      "15e-d2h: pre-enqueue rollback restores slot & returns spare without sync");
            }
            // no-spare mirror first copy (h2d) fails -> !any_enqueued -> restore out_slot_ref, no sync_stream.
            {
                Fixture f;
                f.init_mirror(vram_slot, mirror_buf, nullptr, &done_tok, &freed_tok, false);
                f.ops.fail_h2d_idx = 0;
                f.ops.fail_h2d_err = 14;
                const auto r = strata::poly::try_submit_direct_mirror_swap_with_ops(
                    true, false, true, &f.swaps[0], f.swaps, 2, f.swap_m, f.swap_st_m, f.swap_busy, f.out_slot_ref,
                    false, 960, 0, f.mirror_spare, f.mirror_stride, 600, 300, false, nullptr, nullptr, 1, 2, f.coming,
                    true, 0, f.kept, f.cached, f.slots_table_dirty, f.htod_bytes, f.htod_count, 0, f.ops);
                check(r.handled && r.err == 14 && f.out_slot_ref == vram_slot && f.cached == 10 &&
                          !f.slots_table_dirty && f.ops.sync_calls == 0 && f.swaps[0].at.load() == MockSwap::kFree &&
                          f.coming[1] == 0 && f.kept[1] == 1 && f.kept[2] == 0,
                      "15e-mirror-h2d: pre-enqueue rollback restores slot cleanly without sync");
            }
            // bulk first copy (gu) fails -> !any_enqueued -> restore out_slot_ref, no sync_stream.
            {
                Fixture f;
                f.init_mirror(vram_slot, nullptr, nullptr, &done_tok, &freed_tok, false);
                f.ops.fail_h2d_idx = 0;
                f.ops.fail_h2d_err = 13;
                const auto r = strata::poly::try_submit_direct_mirror_swap_with_ops(
                    true, false, true, &f.swaps[0], f.swaps, 2, f.swap_m, f.swap_st_m, f.swap_busy, f.out_slot_ref,
                    false, 960, 0, f.mirror_spare, f.mirror_stride, 600, 300, false, bulk_gu_buf, bulk_d_buf, 1, 2,
                    f.coming, true, 0, f.kept, f.cached, f.slots_table_dirty, f.htod_bytes, f.htod_count, 0, f.ops);
                check(r.handled && r.err == 13 && f.out_slot_ref == vram_slot && f.cached == 10 &&
                          !f.slots_table_dirty && f.ops.sync_calls == 0 && f.swaps[0].at.load() == MockSwap::kFree &&
                          f.coming[1] == 0 && f.kept[1] == 1 && f.kept[2] == 0,
                      "15e-bulk-gu: pre-enqueue rollback restores slot cleanly");
            }
        }

        // 15f) Post-enqueue failure rollbacks:
        //      (1) d2h succeeds then h2d fails -> sync_stream strictly BEFORE returning s->spare!
        //      (2) d2h + h2d succeed then record_event fails -> sync_stream strictly BEFORE returning s->spare!
        //      (3) no-spare h2d succeeds then record_event fails -> cached--, dirty=true, no sync_stream!
        //      (4) bulk gu succeeds then d fails -> cached--, dirty=true, no sync_stream!
        {
            // (1) d2h ok -> h2d fails.
            {
                Fixture f;
                f.init_mirror(vram_slot, mirror_buf, spare_buf, &done_tok, &freed_tok, false);
                f.ops.fail_h2d_idx = 0;
                f.ops.fail_h2d_err = 21;
                const auto r = strata::poly::try_submit_direct_mirror_swap_with_ops(
                    true, false, true, &f.swaps[0], f.swaps, 2, f.swap_m, f.swap_st_m, f.swap_busy, f.out_slot_ref,
                    false, 960, 0, f.mirror_spare, f.mirror_stride, 600, 300, false, nullptr, nullptr, 1, 2, f.coming,
                    true, 0, f.kept, f.cached, f.slots_table_dirty, f.htod_bytes, f.htod_count, 0, f.ops);
                check(r.handled && r.err == 21, "15f-1: d2h->h2d failure returns err 21");
                check(f.out_slot_ref == nullptr && f.cached == 9 && f.slots_table_dirty,
                      "15f-1: out_slot_ref stays null, cached decremented, dirty=true");
                check(f.ops.sync_calls == 1 && f.ops.spare_count_at_sync == 0,
                      "15f-1: sync_stream called strictly BEFORE s->spare returned to mirror_spare[0]");
                check(f.mirror_spare[0].size() == 1 && f.mirror_spare[0][0] == spare_buf,
                      "15f-1: s->spare returned to mirror_spare[0] after sync");
                check(f.swaps[0].spare == nullptr && f.swaps[0].out == -1 && f.swaps[0].mirror == nullptr &&
                          f.swaps[0].slot == nullptr && f.swaps[0].at.load() == MockSwap::kFree &&
                          f.coming[1] == 0 && f.kept[1] == 1 && f.kept[2] == 0,
                      "15f-1: clears Swap, coming, restores kept");
            }
            // (2) d2h ok -> h2d ok -> record_event fails.
            {
                Fixture f;
                f.init_mirror(vram_slot, mirror_buf, spare_buf, &done_tok, &freed_tok, false);
                f.ops.fail_record = 22;
                const auto r = strata::poly::try_submit_direct_mirror_swap_with_ops(
                    true, false, true, &f.swaps[0], f.swaps, 2, f.swap_m, f.swap_st_m, f.swap_busy, f.out_slot_ref,
                    false, 960, 0, f.mirror_spare, f.mirror_stride, 600, 300, false, nullptr, nullptr, 1, 2, f.coming,
                    true, 0, f.kept, f.cached, f.slots_table_dirty, f.htod_bytes, f.htod_count, 0, f.ops);
                check(r.handled && r.err == 22 && f.out_slot_ref == nullptr && f.cached == 9 && f.slots_table_dirty &&
                          f.ops.sync_calls == 1 && f.ops.spare_count_at_sync == 0 && f.mirror_spare[0].size() == 1 &&
                          f.mirror_spare[0][0] == spare_buf && f.swaps[0].at.load() == MockSwap::kFree &&
                          f.coming[1] == 0 && f.kept[1] == 1 && f.kept[2] == 0,
                      "15f-2: record_event failure syncs stream strictly before returning spare");
            }
            // (3) no-spare mirror h2d ok -> record_event fails.
            {
                Fixture f;
                f.init_mirror(vram_slot, mirror_buf, nullptr, &done_tok, &freed_tok, false);
                f.ops.fail_record = 23;
                const auto r = strata::poly::try_submit_direct_mirror_swap_with_ops(
                    true, false, true, &f.swaps[0], f.swaps, 2, f.swap_m, f.swap_st_m, f.swap_busy, f.out_slot_ref,
                    false, 960, 0, f.mirror_spare, f.mirror_stride, 600, 300, false, nullptr, nullptr, 1, 2, f.coming,
                    false, 0, f.kept, f.cached, f.slots_table_dirty, f.htod_bytes, f.htod_count, 0, f.ops);
                check(r.handled && r.err == 23 && f.out_slot_ref == nullptr && f.cached == 9 && f.slots_table_dirty &&
                          f.ops.sync_calls == 0 && f.swaps[0].at.load() == MockSwap::kFree && f.coming[1] == 0,
                      "15f-3: no-spare record failure decrements cached without sync_stream");
            }
            // (4) bulk gu ok -> d fails.
            {
                Fixture f;
                f.init_mirror(vram_slot, nullptr, nullptr, &done_tok, &freed_tok, false);
                f.ops.fail_h2d_idx = 1;
                f.ops.fail_h2d_err = 24;
                const auto r = strata::poly::try_submit_direct_mirror_swap_with_ops(
                    true, false, true, &f.swaps[0], f.swaps, 2, f.swap_m, f.swap_st_m, f.swap_busy, f.out_slot_ref,
                    false, 960, 0, f.mirror_spare, f.mirror_stride, 600, 300, false, bulk_gu_buf, bulk_d_buf, 1, 2,
                    f.coming, true, 0, f.kept, f.cached, f.slots_table_dirty, f.htod_bytes, f.htod_count, 0, f.ops);
                check(r.handled && r.err == 24 && f.out_slot_ref == nullptr && f.cached == 9 && f.slots_table_dirty &&
                          f.ops.sync_calls == 0 && f.swaps[0].at.load() == MockSwap::kFree &&
                          f.coming[1] == 0 && f.kept[1] == 1 && f.kept[2] == 0,
                      "15f-4: bulk d failure rolls back after gu enqueued");
            }
        }

        // 15g) #1333 lock discipline: swap_m_ and swap_st_m_ are strictly disjoint (never nested),
        //      swap_st_m_ is held across every stream op (including rollback sync_stream) and released on return,
        //      and swap_st_m_ is never acquired when direct submission is rejected.
        {
            struct TrackingMutex {
                TrackingMutex* peer = nullptr;
                int locked = 0;
                int lock_count = 0;
                bool overlapped_peer = false;
                void lock() {
                    if (peer && peer->locked > 0) overlapped_peer = true;
                    ++locked;
                    ++lock_count;
                }
                void unlock() { --locked; }
            };
            struct LockCheckOps {
                TrackingMutex* swap_m = nullptr;
                TrackingMutex* swap_st_m = nullptr;
                int fail_h2d_err = 0;
                int ops_seen = 0;
                bool all_under_st_lock = true;
                bool any_under_swap_lock = false;

                void note_op() {
                    ++ops_seen;
                    if (!swap_st_m || swap_st_m->locked != 1) all_under_st_lock = false;
                    if (swap_m && swap_m->locked != 0) any_under_swap_lock = true;
                }
                int wait_event(void*) {
                    note_op();
                    return 0;
                }
                int memcpy_d2h(void*, const void*, size_t) {
                    note_op();
                    return 0;
                }
                int memcpy_h2d(void*, const void*, size_t) {
                    note_op();
                    return fail_h2d_err;
                }
                int record_event(void*) {
                    note_op();
                    return 0;
                }
                void sync_stream() { note_op(); }
            };

            // Happy path: wait + d2h + h2d + record all execute under swap_st_m (with swap_m unlocked).
            {
                Fixture f;
                f.init_mirror(vram_slot, mirror_buf, spare_buf, &done_tok, &freed_tok, true);
                TrackingMutex tm_swap, tm_st;
                tm_swap.peer = &tm_st;
                tm_st.peer = &tm_swap;
                LockCheckOps lops{&tm_swap, &tm_st, 0, 0, true, false};
                const auto r = strata::poly::try_submit_direct_mirror_swap_with_ops(
                    true, false, true, &f.swaps[0], f.swaps, 2, tm_swap, tm_st, f.swap_busy, f.out_slot_ref, false, 960,
                    0, f.mirror_spare, f.mirror_stride, 600, 300, false, nullptr, nullptr, 1, 2, f.coming, false, 0,
                    f.kept, f.cached, f.slots_table_dirty, f.htod_bytes, f.htod_count, 0, lops);
                check(r.handled && r.err == 0 && lops.ops_seen == 4 && lops.all_under_st_lock &&
                          !lops.any_under_swap_lock && !tm_swap.overlapped_peer && !tm_st.overlapped_peer &&
                          tm_swap.locked == 0 && tm_st.locked == 0 && tm_swap.lock_count == 1 && tm_st.lock_count == 1,
                      "15g-happy: swap_m & swap_st_m strictly disjoint; all 4 ops serialized under swap_st_m");
            }
            // Error path with enqueued D2H + spare: sync_stream also executes under swap_st_m.
            {
                Fixture f;
                f.init_mirror(vram_slot, mirror_buf, spare_buf, &done_tok, &freed_tok, true);
                TrackingMutex tm_swap, tm_st;
                tm_swap.peer = &tm_st;
                tm_st.peer = &tm_swap;
                LockCheckOps lops{&tm_swap, &tm_st, 31, 0, true, false};
                const auto r = strata::poly::try_submit_direct_mirror_swap_with_ops(
                    true, false, true, &f.swaps[0], f.swaps, 2, tm_swap, tm_st, f.swap_busy, f.out_slot_ref, false, 960,
                    0, f.mirror_spare, f.mirror_stride, 600, 300, false, nullptr, nullptr, 1, 2, f.coming, true, 0,
                    f.kept, f.cached, f.slots_table_dirty, f.htod_bytes, f.htod_count, 0, lops);
                check(r.handled && r.err == 31 && lops.ops_seen == 4 && lops.all_under_st_lock &&
                          !lops.any_under_swap_lock && !tm_swap.overlapped_peer && !tm_st.overlapped_peer &&
                          tm_swap.locked == 0 && tm_st.locked == 0 && tm_st.lock_count == 1,
                      "15g-rollback: wait+d2h+h2d(fail)+sync_stream serialized under swap_st_m, disjoint from swap_m");
            }
            // Rejected path (swap_busy=true): swap_st_m is never acquired.
            {
                Fixture f;
                f.init_mirror(vram_slot, mirror_buf, spare_buf, &done_tok, &freed_tok, true);
                f.swap_busy = true;
                TrackingMutex tm_swap, tm_st;
                tm_swap.peer = &tm_st;
                tm_st.peer = &tm_swap;
                LockCheckOps lops{&tm_swap, &tm_st, 0, 0, true, false};
                const auto r = strata::poly::try_submit_direct_mirror_swap_with_ops(
                    true, false, true, &f.swaps[0], f.swaps, 2, tm_swap, tm_st, f.swap_busy, f.out_slot_ref, false, 960,
                    0, f.mirror_spare, f.mirror_stride, 600, 300, false, nullptr, nullptr, 1, 2, f.coming, false, 0,
                    f.kept, f.cached, f.slots_table_dirty, f.htod_bytes, f.htod_count, 0, lops);
                check(!r.handled && lops.ops_seen == 0 && tm_swap.lock_count == 1 && tm_st.lock_count == 0 &&
                          tm_swap.locked == 0 && tm_st.locked == 0,
                      "15g-rejected: swap_st_m is not acquired when follow_loop is busy");
            }
        }
    }

    // 16) Windows 11 WDDM pinned-RAM mirror budget cap (accounting for pre-pinned host-KV + runtime staging):
    //     win_wddm_mirror_pinned_cap_bytes(), win_wddm_mirror_should_drop_lent(), win_wddm_mirror_exceeds_cap(),
    //     clamp_win_mirror_persistent_budget(), and extended max_total_bytes on win_auto_persistent_*().
    {
        constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
        constexpr uint64_t kRam31_7G = static_cast<uint64_t>(31.7 * static_cast<double>(kGiB));
        constexpr uint64_t kRam32G = uint64_t(32) << 30;
        constexpr uint64_t kRam16G = uint64_t(16) << 30;
        constexpr uint64_t kRam64G = uint64_t(64) << 30;
        // Exact Qwen4-35B-A3B 270,336-ctx x 11 attn slots (22 KV heads):
        //   q8_0: 270336 * 22 * 544 B = 3,235,381,248 B (~3.013 GiB)
        //   nvfp4: 270336 * 22 * 288 B = 1,712,848,896 B (~1.595 GiB)
        constexpr size_t kPrePinnedQ8 = size_t(270336) * 22u * 544u;
        constexpr size_t kPrePinnedNvfp4 = size_t(270336) * 22u * 288u;
        constexpr size_t kWddmCliff14_86G = size_t(15216) * kMiB;  // ~14.86 GiB observed Win11 cliff

        // 16a) Overflow-safe saturating addition helper.
        check(strata::poly::detail::mirror_policy_sat_add(100u, 200u) == 300u, "16a: sat_add normal");
        check(strata::poly::detail::mirror_policy_sat_add(kMaxSz, 1u) == kMaxSz, "16a: sat_add max+1");
        check(strata::poly::detail::mirror_policy_sat_add(kMaxSz - 10u, 20u) == kMaxSz, "16a: sat_add near max");
        check(strata::poly::detail::mirror_policy_sat_add(kMaxSz, kMaxSz) == kMaxSz, "16a: sat_add max+max");

        // 16b) Non-Windows (Linux/macOS), Windows TCC (is_win_wddm=false), and Windows UMA always return SIZE_MAX.
        check(win_wddm_mirror_pinned_cap_bytes(kRam31_7G, kPrePinnedQ8, /*is_win_wddm=*/false, false, false) == kMaxSz,
              "16b: Linux / Windows TCC auto=false -> SIZE_MAX");
        check(win_wddm_mirror_pinned_cap_bytes(kRam31_7G, kPrePinnedQ8, /*is_win_wddm=*/false, false, true) == kMaxSz,
              "16b: Linux / Windows TCC auto=true -> SIZE_MAX");
        check(win_wddm_mirror_pinned_cap_bytes(kRam64G, kPrePinnedQ8, /*is_win_wddm=*/false, false, false) == kMaxSz,
              "16b: Windows TCC 64 GiB workstation -> SIZE_MAX (not capped at 43%)");
        check(win_wddm_mirror_pinned_cap_bytes(kRam31_7G, kPrePinnedQ8, /*is_win_wddm=*/true, /*is_uma=*/true, false) ==
                  kMaxSz,
              "16b: Windows UMA auto=false -> SIZE_MAX");
        check(win_wddm_mirror_pinned_cap_bytes(kRam31_7G, kPrePinnedQ8, /*is_win_wddm=*/true, /*is_uma=*/true, true) ==
                  kMaxSz,
              "16b: Windows UMA auto=true -> SIZE_MAX");
        // Verify SIZE_MAX delegation matches legacy helpers identically.
        check(!win_wddm_mirror_should_drop_lent(14 * kGiB, false, kMaxSz),
              "16b: SIZE_MAX drop_lent auto=false -> false");
        check(win_wddm_mirror_should_drop_lent(12 * kGiB, true, kMaxSz),
              "16b: SIZE_MAX drop_lent auto=true >11.75G -> true");
        check(!win_wddm_mirror_exceeds_cap(14 * kGiB, false, kMaxSz),
              "16b: SIZE_MAX exceeds_cap auto=false -> false");
        check(win_wddm_mirror_exceeds_cap(kWinAutoPersistentMaxTotalBytes + 1, true, kMaxSz),
              "16b: SIZE_MAX exceeds_cap auto=true >12G -> true");
        check(clamp_win_mirror_persistent_budget(5 * kGiB, 10 * kGiB, false, kMaxSz) == 5 * kGiB,
              "16b: SIZE_MAX clamp auto=false -> unchanged");
        check(clamp_win_mirror_persistent_budget(5 * kGiB, 10 * kGiB, true, kMaxSz) == 2 * kGiB,
              "16b: SIZE_MAX clamp auto=true -> 2 GiB room");

        // 16c) 5070 8G 32 GiB IQ3_S without host-KV (pre_pinned=0): cap == 12.0 GiB (byte-identical).
        const size_t cap_5070_32g = win_wddm_mirror_pinned_cap_bytes(kRam32G, 0u, true, false, true);
        const size_t cap_5070_31_7g = win_wddm_mirror_pinned_cap_bytes(kRam31_7G, 0u, true, false, true);
        check(cap_5070_32g == kWinAutoPersistentMaxTotalBytes,
              "16c: 5070 8G 32 GiB IQ3_S pre_pinned=0 auto=true -> exact 12.0 GiB");
        check(cap_5070_31_7g == kWinAutoPersistentMaxTotalBytes,
              "16c: 5070 8G 31.7 GiB IQ3_S pre_pinned=0 auto=true -> exact 12.0 GiB");

        // 16d) 4060 Ti 16G 31.7 GiB NVFP4 --kv q8_0 (pre_pinned=3.01 GiB): cap ~= 10.37 GiB,
        //      keeps bounce (6.44 GiB) + lent (1.75 GiB) and pre-mirror/spares <= cap.
        const size_t cap_4060ti_q8 = win_wddm_mirror_pinned_cap_bytes(kRam31_7G, kPrePinnedQ8, true, false, true);
        const double cap_4060ti_q8_gib = static_cast<double>(cap_4060ti_q8) / static_cast<double>(kGiB);
        check(cap_4060ti_q8_gib > 10.30 && cap_4060ti_q8_gib < 10.45,
              "16d: 4060 Ti 16G 31.7G --kv q8_0 cap ~= 10.37 GiB");
        {
            const size_t bounce = size_t(6595) * kMiB;  // ~6.44 GiB
            const size_t lent = size_t(1792) * kMiB;    // 1.75 GiB
            const size_t spares = 64 * kMiB;
            const size_t total_with_lent = bounce + lent + spares;  // ~8.25 GiB
            check(!win_wddm_mirror_should_drop_lent(total_with_lent, true, cap_4060ti_q8),
                  "16d: NVFP4 q8_0 keeps bounce (6.44G) + lent (1.75G) below cap");
            check(!win_wddm_mirror_exceeds_cap(total_with_lent, true, cap_4060ti_q8),
                  "16d: NVFP4 q8_0 base+lent fits inside cap");
            const size_t avail = 20 * kGiB;
            const size_t headroom = kPersistentMirrorMinHeadroomBytes;
            const size_t raw_budget = avail - total_with_lent - headroom;
            const size_t clamped =
                clamp_win_mirror_persistent_budget(raw_budget, total_with_lent, true, cap_4060ti_q8);
            const size_t eff_avail = total_with_lent + headroom + clamped;
            const PersistentMirrorPlan plan = compute_persistent_mirror_plan(
                true, true, false, eff_avail, total_with_lent, headroom, kAvgSlot, 4000, false, false,
                win_auto_persistent_max_pre_mirror(true));
            const size_t extra = (plan.pre_mirror_resident_count + plan.extra_spare_count) * kAvgSlot;
            check(plan.persistent_keep && plan.pre_mirror_resident_count > 0,
                  "16d: NVFP4 q8_0 enables persistent pre-mirror within cap");
            check(total_with_lent + extra <= cap_4060ti_q8,
                  "16d: NVFP4 q8_0 total mirror stays strictly <= 10.37 GiB cap");
            check(kPrePinnedQ8 + total_with_lent + extra + kWinWddmRuntimePinnedReserveBytes <= kWddmCliff14_86G,
                  "16d: NVFP4 q8_0 total pinned + runtime reserve stays safely below 14.86 GiB WDDM cliff");
        }

        // 16e) 4060 Ti 16G 31.7 GiB NVFP4 --kv nvfp4 (pre_pinned=1.60 GiB): cap ~= 11.78 GiB.
        const size_t cap_4060ti_nvfp4 =
            win_wddm_mirror_pinned_cap_bytes(kRam31_7G, kPrePinnedNvfp4, true, false, true);
        const double cap_4060ti_nvfp4_gib = static_cast<double>(cap_4060ti_nvfp4) / static_cast<double>(kGiB);
        check(cap_4060ti_nvfp4_gib > 11.70 && cap_4060ti_nvfp4_gib < 11.85,
              "16e: 4060 Ti 16G 31.7G --kv nvfp4 cap ~= 11.78 GiB");

        // 16f) 4060 Ti 16G 31.7 GiB UD-Q4_K_XL --kv q8_0 (pre_pinned=3.01 GiB, bounce=9.71 GiB, lent=1.75 GiB):
        //      drops lent (11.46 GiB), accepts post-drop 9.75 GiB, clamps persistent budget <= 10.37 GiB
        //      so total process pinned <= 13.38 GiB (>1.4 GiB below 14.86 GiB WDDM cliff!).
        {
            const size_t bounce_plus_spares = size_t(9984) * kMiB;      // 9.75 GiB (9.71G bounce + ~0.04G spares)
            const size_t total_with_lent = size_t(11735) * kMiB;        // ~11.46 GiB (9.71G + 1.75G)
            check(win_wddm_mirror_should_drop_lent(total_with_lent, true, cap_4060ti_q8),
                  "16f: UD-Q4_K_XL q8_0 auto=true drops lent at 11.46 GiB");
            check(!win_wddm_mirror_exceeds_cap(bounce_plus_spares, true, cap_4060ti_q8),
                  "16f: UD-Q4_K_XL q8_0 auto=true fits post-drop 9.75 GiB inside cap");
            const size_t avail = 20 * kGiB;
            const size_t headroom = kPersistentMirrorMinHeadroomBytes;
            const size_t raw_budget = avail - bounce_plus_spares - headroom;
            const size_t clamped =
                clamp_win_mirror_persistent_budget(raw_budget, bounce_plus_spares, true, cap_4060ti_q8);
            check(clamped == cap_4060ti_q8 - bounce_plus_spares,
                  "16f: UD-Q4_K_XL q8_0 clamps persistent extra to exact room below cap");
            const size_t eff_avail = bounce_plus_spares + headroom + clamped;
            const PersistentMirrorPlan plan = compute_persistent_mirror_plan(
                true, true, false, eff_avail, bounce_plus_spares, headroom, kAvgSlot, 4000, false, false,
                win_auto_persistent_max_pre_mirror(true));
            const size_t extra = (plan.pre_mirror_resident_count + plan.extra_spare_count) * kAvgSlot;
            const size_t total_mirror = bounce_plus_spares + extra;
            const size_t total_process_pinned = kPrePinnedQ8 + total_mirror;
            check(total_mirror <= cap_4060ti_q8,
                  "16f: UD-Q4_K_XL q8_0 total mirror <= 10.37 GiB");
            check(total_process_pinned <= size_t(13702) * kMiB,  // <= 13.38 GiB
                  "16f: UD-Q4_K_XL q8_0 total process pinned <= 13.38 GiB");
            check(total_process_pinned + size_t(1434) * kMiB < kWddmCliff14_86G,  // >1.4 GiB margin below 14.86 GiB
                  "16f: UD-Q4_K_XL q8_0 keeps >1.4 GiB margin below 14.86 GiB WDDM cliff");
        }

        // 16g) 4060 Ti 16G normal Windows mirror (auto_win_persist=false, e.g. Pole 4 / outside > 10 GiB)
        //      and explicit STRATA_POLY_MIRROR=persistent on Windows WDDM: drops lent and caps total mirror at cap.
        {
            const size_t cap_norm = win_wddm_mirror_pinned_cap_bytes(kRam31_7G, kPrePinnedQ8, true, false, false);
            check(cap_norm == cap_4060ti_q8, "16g: 31.7G q8_0 normal cap equals auto cap (~10.37 GiB < 12 GiB)");
            const size_t total_with_lent = size_t(11735) * kMiB;  // ~11.46 GiB
            const size_t post_drop_ok = size_t(9984) * kMiB;      // 9.75 GiB
            const size_t post_drop_too_big = size_t(11000) * kMiB;
            check(win_wddm_mirror_should_drop_lent(total_with_lent, false, cap_norm),
                  "16g: normal Win mirror drops lent when total_with_lent > cap");
            check(!win_wddm_mirror_should_drop_lent(cap_norm, false, cap_norm),
                  "16g: normal Win mirror keeps lent at exact cap");
            check(!win_wddm_mirror_exceeds_cap(post_drop_ok, false, cap_norm),
                  "16g: normal Win mirror accepts 9.75 GiB <= cap");
            check(win_wddm_mirror_exceeds_cap(post_drop_too_big, false, cap_norm),
                  "16g: normal Win mirror rejects 10.74 GiB > cap");
            // Explicit STRATA_POLY_MIRROR=persistent (auto_win_persist=false) also clamps to cap_norm on WDDM.
            check(clamp_win_mirror_persistent_budget(4 * kGiB, post_drop_ok, false, cap_norm) ==
                      cap_norm - post_drop_ok,
                  "16g: explicit persistent on Win WDDM clamps extra to cap_norm - base");
            check(clamp_win_mirror_persistent_budget(4 * kGiB, cap_norm, false, cap_norm) == 0u,
                  "16g: explicit persistent on Win WDDM at base == cap_norm -> 0");
            check(clamp_win_mirror_persistent_budget(4 * kGiB, cap_norm + kMiB, false, cap_norm) == 0u,
                  "16g: explicit persistent on Win WDDM at base > cap_norm -> 0");
        }

        // 16h) 16 GiB RAM Windows host, 64 GiB RAM Windows host, total_ram=0 fallback,
        //      pre_pinned >= wddm_total_cap -> 0, SIZE_MAX overflow safety, and optional max_total_bytes.
        {
            // 16 GiB Windows host: 43% = 6.88 GiB, minus 256 MiB = 6.63 GiB.
            const size_t cap_16g_0 = win_wddm_mirror_pinned_cap_bytes(kRam16G, 0u, true, false, false);
            const size_t exp_16g_0 =
                strata::poly::detail::mirror_policy_percent_bytes(size_t(kRam16G), kWinWddmPinnedTotalPct) -
                kWinWddmRuntimePinnedReserveBytes;
            check(cap_16g_0 == exp_16g_0, "16h: 16 GiB Win host pre_pinned=0 -> 43% - 256 MiB (~6.63 GiB)");
            check(win_wddm_mirror_pinned_cap_bytes(kRam16G, 0u, true, false, true) == exp_16g_0,
                  "16h: 16 GiB Win host auto=true capped at ~6.63 GiB (< 12 GiB)");

            // 64 GiB Windows host: 43% = 27.52 GiB; normal allows ~24.26 GiB with q8_0 KV, auto caps at 12.0 GiB.
            const size_t cap_64g_norm = win_wddm_mirror_pinned_cap_bytes(kRam64G, kPrePinnedQ8, true, false, false);
            const size_t cap_64g_auto = win_wddm_mirror_pinned_cap_bytes(kRam64G, kPrePinnedQ8, true, false, true);
            const size_t exp_64g_norm =
                strata::poly::detail::mirror_policy_percent_bytes(size_t(kRam64G), kWinWddmPinnedTotalPct) -
                (kPrePinnedQ8 + kWinWddmRuntimePinnedReserveBytes);
            check(cap_64g_norm == exp_64g_norm && cap_64g_norm > 24 * kGiB,
                  "16h: 64 GiB Win host normal cap allows ~24.26 GiB");
            check(cap_64g_auto == kWinAutoPersistentMaxTotalBytes,
                  "16h: 64 GiB Win host auto cap still honors 12.0 GiB auto ceiling");

            // total_ram == 0 fallback uses kWinAutoPersistentMaxTotalBytes (12.0 GiB) minus reserved.
            check(win_wddm_mirror_pinned_cap_bytes(0u, 0u, true, false, false) ==
                      kWinAutoPersistentMaxTotalBytes - kWinWddmRuntimePinnedReserveBytes,
                  "16h: total_ram=0 pre_pinned=0 -> 12 GiB - 256 MiB (11.75 GiB)");
            check(win_wddm_mirror_pinned_cap_bytes(0u, kPrePinnedQ8, true, false, true) ==
                      kWinAutoPersistentMaxTotalBytes - kPrePinnedQ8 - kWinWddmRuntimePinnedReserveBytes,
                  "16h: total_ram=0 pre_pinned=3.01G -> 12 GiB - 3.01 GiB - 256 MiB");

            // pre_pinned >= wddm_total_cap and saturation overflow safety -> 0.
            check(win_wddm_mirror_pinned_cap_bytes(kRam32G, 14 * kGiB, true, false, false) == 0u,
                  "16h: pre_pinned > wddm_total_cap -> 0");
            check(win_wddm_mirror_pinned_cap_bytes(kRam32G, 14 * kGiB, true, false, true) == 0u,
                  "16h: pre_pinned > wddm_total_cap auto=true -> 0");
            check(win_wddm_mirror_pinned_cap_bytes(kRam32G, kMaxSz, true, false, false) == 0u,
                  "16h: pre_pinned == SIZE_MAX saturates cleanly to 0");
            check(win_wddm_mirror_pinned_cap_bytes(kRam32G, kMaxSz - 128u, true, false, true) == 0u,
                  "16h: pre_pinned near SIZE_MAX saturates cleanly to 0");
            check(win_wddm_mirror_pinned_cap_bytes(std::numeric_limits<uint64_t>::max(), 0u, true, false, true) ==
                      kWinAutoPersistentMaxTotalBytes,
                  "16h: total_ram == UINT64_MAX saturates cleanly without overflow");

            // Extended trailing max_total_bytes parameter on win_auto_persistent_* helpers (including <= 256 MiB).
            check(win_auto_persistent_should_drop_lent(100u, true, kPersistentMirrorMinSpareBytes),
                  "16h: max_total_bytes == 256 MiB -> drop_lent returns true safely without underflow");
            check(win_auto_persistent_should_drop_lent(0u, true, 0u),
                  "16h: max_total_bytes == 0 -> drop_lent returns true safely");
            check(!win_auto_persistent_should_drop_lent(10 * kGiB, false, 100u),
                  "16h: auto=false with small max_total_bytes -> drop_lent returns false");
            check(win_auto_persistent_exceeds_ceiling(8 * kGiB + 1, true, 8 * kGiB),
                  "16h: exceeds_ceiling honors custom max_total_bytes");
            check(clamp_win_auto_persistent_budget(3 * kGiB, 7 * kGiB, true, 8 * kGiB) == 1 * kGiB,
                  "16h: clamp_win_auto_persistent_budget honors custom max_total_bytes");
        }
    }

    std::printf("poly_mirror_swap_policy_test: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
