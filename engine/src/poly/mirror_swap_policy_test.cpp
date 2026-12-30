// No GPU or model required: verifies STRATA_POLY_MIRROR mode parsing (default async-reclaim-only vs
// disabled vs opt-in persistent), compute_persistent_mirror_plan() host-RAM budgeting, zero-buffer guard,
// and persistent spare watermark retention policy.
#include "mirror_swap_policy.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>

using strata::poly::MirrorEnvMode;
using strata::poly::PersistentMirrorPlan;
using strata::poly::clamp_win_auto_persistent_budget;
using strata::poly::compute_persistent_mirror_plan;
using strata::poly::kPersistentMirrorMaxExtraSpares;
using strata::poly::kPersistentMirrorMaxPreMirror;
using strata::poly::kPersistentMirrorMinHeadroomBytes;
using strata::poly::kPersistentMirrorMinSpareBytes;
using strata::poly::kWinAutoPersistentMaxOutsideBytes;
using strata::poly::kWinAutoPersistentMaxTotalBytes;
using strata::poly::kWinAutoPersistentMinHeadroomBytes;
using strata::poly::mirror_env_explicit_on;
using strata::poly::mirror_env_wants_persistent;
using strata::poly::parse_mirror_env;
using strata::poly::should_auto_win_persistent_mirror;
using strata::poly::should_keep_persistent_mirror_for_trade;
using strata::poly::win_auto_persistent_exceeds_ceiling;
using strata::poly::win_auto_persistent_should_drop_lent;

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

    std::printf("poly_mirror_swap_policy_test: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
