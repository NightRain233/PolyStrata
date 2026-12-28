#include "host_ram_reclaim_policy.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>

using namespace strata::poly;

namespace {

int g_fail = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_mild_shrink_target() {
    constexpr uint64_t kMiB = uint64_t(1) << 20;
    constexpr uint64_t kMargin = uint64_t(256) * kMiB;

    // 7680 MiB hard floor -> soft_floor 8192 MiB -> recover_bytes 8448 MiB.
    // With avail = 7900 MiB (below recover_bytes), target must raise avail past recover_bytes + 256 MiB.
    const uint64_t avail_7900 = 7900 * kMiB;
    const uint64_t recover_8448 = 8448 * kMiB;
    const uint64_t t_7680 = host_ram_mild_shrink_target(avail_7900, recover_8448);
    expect(t_7680 == (8448 - 7900 + 256) * kMiB, "7680 MiB floor hysteresis: target = (recover - avail) + 256 MiB");
    expect(avail_7900 + t_7680 == recover_8448 + kMargin, "7680 MiB floor hysteresis: reaches recover + 256 MiB");

    // In-hysteresis band (soft_floor <= avail < recover_bytes): still targets recover_bytes + margin.
    const uint64_t avail_8300 = 8300 * kMiB;
    expect(host_ram_mild_shrink_target(avail_8300, recover_8448) == (148 + 256) * kMiB,
           "hysteresis band (soft <= avail < recover): targets recover + 256 MiB");

    // avail >= recover_bytes: never underflows, returns margin_bytes.
    expect(host_ram_mild_shrink_target(recover_8448, recover_8448) == kMargin,
           "avail == recover returns margin_bytes");
    expect(host_ram_mild_shrink_target(recover_8448 + 500 * kMiB, recover_8448) == kMargin,
           "avail > recover returns margin_bytes without underflow");

    // Zero margin and zero recover edge cases.
    expect(host_ram_mild_shrink_target(0, 0, 0) == 0, "all zero returns 0");
    expect(host_ram_mild_shrink_target(100, 250, 0) == 150, "custom zero margin returns exact deficit");
    expect(host_ram_mild_shrink_target(300, 250, 0) == 0, "avail > recover with zero margin returns 0");

    // Overflow saturation.
    expect(host_ram_mild_shrink_target(0, UINT64_MAX, kMargin) == UINT64_MAX,
           "deficit + margin saturates at UINT64_MAX");
    expect(host_ram_mild_shrink_target(0, UINT64_MAX - 10, 100) == UINT64_MAX,
           "near-max deficit + margin saturates at UINT64_MAX");
}

void test_bypass_mild_cooldown_matrix() {
    // Exhaustive 2x2x2x2 truth table: only (trim_mapped=true, parked>0, below_soft_floor=true, empty_cooldown=false)
    // bypasses the 5-second mild cooldown. In the [soft_b, recover_b) hysteresis band (below_soft_floor=false),
    // parked eviction is already a no-op so mild cooldown MUST NOT be bypassed.
    for (int tm = 0; tm <= 1; ++tm) {
        for (size_t parked : {size_t(0), size_t(1), size_t(4)}) {
            for (int below = 0; below <= 1; ++below) {
                for (int empty_cd = 0; empty_cd <= 1; ++empty_cd) {
                    const bool expected = (tm != 0) && (parked > 0) && (below != 0) && (empty_cd == 0);
                    const bool got = should_bypass_mild_cooldown_for_mapped_trim(tm != 0, parked, below != 0,
                                                                                 empty_cd != 0);
                    expect(got == expected, "bypass_mild_cooldown 4D truth table");
                }
            }
        }
    }
    // Explicit named regression checks for hysteresis-band spin prevention and empty_cooldown.
    expect(!should_bypass_mild_cooldown_for_mapped_trim(true, 3, false, false),
           "hysteresis band (below_soft_floor=false): never bypass mild cooldown");
    expect(should_bypass_mild_cooldown_for_mapped_trim(true, 3, true, false),
           "below soft floor with parked conversations: bypass mild cooldown");
    expect(!should_bypass_mild_cooldown_for_mapped_trim(true, 3, true, true),
           "empty_cooldown=true still blocks bypass to prevent spinning");
}

void test_win_mapped_reclaim_goal_and_desired_phys_free() {
    constexpr uint64_t kMiB = uint64_t(1) << 20;
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    constexpr size_t kSizeMax = std::numeric_limits<size_t>::max();

    // win_mapped_reclaim_goal_phys: absolute physical-RAM target watermark (512 MiB default cushion).
    expect(win_mapped_reclaim_goal_phys(0) == 0, "goal 0 disables reclaim");
    expect(win_mapped_reclaim_goal_phys(8448 * kMiB) == 8960 * kMiB,
           "recover 8448 MiB -> absolute phys goal 8960 MiB (+512 MiB default cushion)");
    expect(win_mapped_reclaim_goal_phys(3840 * kMiB, 256 * kMiB) == 4096 * kMiB,
           "custom margin added to absolute goal");
    expect(win_mapped_reclaim_goal_phys(UINT64_MAX - 100) == UINT64_MAX,
           "goal + margin saturates at UINT64_MAX");

    // Emergency SIZE_MAX always maps to UINT64_MAX.
    expect(win_reclaim_desired_phys_free(0, kSizeMax, 0) == UINT64_MAX, "SIZE_MAX -> UINT64_MAX (floor=0)");
    expect(win_reclaim_desired_phys_free(8192 * kMiB, kSizeMax, 1024 * kMiB) == UINT64_MAX,
           "SIZE_MAX -> UINT64_MAX (normal floor)");

    // host_min_free_bytes == 0 with finite target returns 0 (no physical floor to target).
    expect(win_reclaim_desired_phys_free(0, (size_t) (512 * kMiB), 0) == 0,
           "floor=0 with finite target returns 0");

    // Absolute watermark relative to host_min_free_bytes, capped at +512 MiB above floor:
    // At 7680 MiB floor -> soft_floor 8192 MiB -> desired caps at 8704 MiB (= recover 8448 + 256 MiB).
    const uint64_t desired_mild =
        win_reclaim_desired_phys_free(8192 * kMiB, (size_t) (804 * kMiB), 0);
    expect(desired_mild == 8704 * kMiB, "8192 MiB floor + 804 MiB need caps at 8704 MiB (+512 MiB)");

    // Commit-bound / --memory-limit-mib guard: even with a huge 4 GiB target_bytes, desired_phys_free
    // stays anchored at floor + 512 MiB (8.5 GiB), NEVER phys_now + need — so when physical RAM is
    // 14 GiB (only Windows commit or --memory-limit-mib is tight), phys_now >= desired_phys_free -> 0 drops!
    const uint64_t desired_commit_bound =
        win_reclaim_desired_phys_free(8192 * kMiB, (size_t) (4 * kGiB), 0);
    expect(desired_commit_bound == 8704 * kMiB,
           "commit-bound 4 GiB target still anchors desired_phys_free at floor + 512 MiB");
    expect(14 * kGiB >= desired_commit_bound,
           "commit-bound: phys_now (14 GiB) >= desired_phys_free (8.5 GiB) skips VirtualUnlock");

    // Small target (< 512 MiB) adds exact remaining need above floor.
    expect(win_reclaim_desired_phys_free(8192 * kMiB, (size_t) (300 * kMiB), (size_t) (100 * kMiB)) == 8392 * kMiB,
           "small remaining need (200 MiB) adds 200 MiB above floor");

    // already_freed >= target_bytes: need == 0, never underflows, returns host_min_free_bytes.
    expect(win_reclaim_desired_phys_free(8192 * kMiB, (size_t) (200 * kMiB), (size_t) (300 * kMiB)) == 8192 * kMiB,
           "already_freed > target returns host_min_free_bytes without underflow");
    expect(win_reclaim_desired_phys_free(8192 * kMiB, (size_t) (200 * kMiB), (size_t) (200 * kMiB)) == 8192 * kMiB,
           "already_freed == target returns host_min_free_bytes");

    // Overflow saturation.
    expect(win_reclaim_desired_phys_free(UINT64_MAX - 100, 500, 0) == UINT64_MAX,
           "floor + above_floor saturates at UINT64_MAX");
}

void test_win_map_pages_and_release_floors() {
    constexpr uint64_t kMiB = uint64_t(1) << 20;
    constexpr uint64_t kGiB = uint64_t(1) << 30;

    // win_map_pages_stop_phys_floor: 0 disables; non-zero adds 1 GiB default headroom.
    expect(win_map_pages_stop_phys_floor(0) == 0, "map_pages floor 0 disables watermark");
    expect(win_map_pages_stop_phys_floor(3584 * kMiB) == 4608 * kMiB,
           "map_pages floor at 3.5 GiB -> 4.5 GiB");
    expect(win_map_pages_stop_phys_floor(7680 * kMiB) == 8704 * kMiB,
           "map_pages floor at 7.5 GiB -> 8.5 GiB");
    expect(win_map_pages_stop_phys_floor(3 * kGiB, 512 * kMiB) == 3584 * kMiB,
           "map_pages custom headroom");
    expect(win_map_pages_stop_phys_floor(UINT64_MAX - 100) == UINT64_MAX,
           "map_pages saturates at UINT64_MAX");

    // win_release_cold_keep_floor: 0 -> 4 GiB fallback; non-zero adds 1 GiB (not 2x floor!).
    expect(win_release_cold_keep_floor(0) == 4 * kGiB, "release keep floor at 0 -> 4 GiB");
    expect(win_release_cold_keep_floor(3584 * kMiB) == 4608 * kMiB,
           "release keep floor at 3.5 GiB -> 4.5 GiB");
    expect(win_release_cold_keep_floor(7680 * kMiB) == 8704 * kMiB,
           "release keep floor at 7.5 GiB -> 8.5 GiB (not 15 GiB)");
    expect(win_release_cold_keep_floor(3 * kGiB, 512 * kMiB) == 3584 * kMiB,
           "release keep floor custom headroom");
    expect(win_release_cold_keep_floor(UINT64_MAX - 100) == UINT64_MAX,
           "release keep floor saturates at UINT64_MAX");
}

void test_win_auto_ram_budget_held_bytes() {
    constexpr size_t kCached = size_t(5) << 30;
    for (int wd = 0; wd <= 1; ++wd) {
        for (int bp = 0; bp <= 1; ++bp) {
            for (int lrp = 0; lrp <= 1; ++lrp) {
                for (int tmo = 0; tmo <= 1; ++tmo) {
                    for (int meo = 0; meo <= 1; ++meo) {
                        const size_t expected =
                            (wd || bp || (lrp && tmo && !meo)) ? size_t(0) : kCached;
                        expect(win_auto_ram_budget_held_bytes(wd != 0, bp != 0, lrp != 0, tmo != 0, meo != 0, kCached) ==
                                   expected,
                               "win_auto_ram_budget_held_bytes 5D truth table");
                    }
                }
            }
        }
    }
    // 32G byte-identity even if STRATA_POLY_BULK_PIN_MIRROR=0 (win_low_ram_policy == false).
    expect(win_auto_ram_budget_held_bytes(false, false, false, true, false, kCached) == kCached,
           "32G with BULK_PIN_MIRROR=0 preserves baseline cached_file_bytes held");
    // Explicit STRATA_POLY_MIRROR=1 on 16G keeps cached_file_bytes held.
    expect(win_auto_ram_budget_held_bytes(false, false, true, true, true, kCached) == kCached,
           "16G with explicit STRATA_POLY_MIRROR=1 preserves cached_file_bytes held");
    expect(win_auto_ram_budget_held_bytes(false, false, false, false, false, 0) == 0,
           "zero cached_file_bytes returns 0");
}

void test_should_cuda_agg_win_release_cold_layer() {
    constexpr uint64_t kMiB = uint64_t(1) << 20;
    constexpr uint64_t kGiB = uint64_t(1) << 30;

    // Invalid / disabled inputs always return false.
    expect(!should_cuda_agg_win_release_cold_layer(0, 4, false, 3, 1 * kGiB, 2560 * kMiB, true),
           "win_layer_release=false always skips");
    expect(!should_cuda_agg_win_release_cold_layer(0, 0, true, 3, 1 * kGiB, 2560 * kMiB, true),
           "n_wins=0 returns false");
    expect(!should_cuda_agg_win_release_cold_layer(0, -1, true, 3, 1 * kGiB, 2560 * kMiB, true),
           "n_wins<0 returns false");
    expect(!should_cuda_agg_win_release_cold_layer(-1, 4, true, 3, 1 * kGiB, 2560 * kMiB, true),
           "wi<0 returns false");
    expect(!should_cuda_agg_win_release_cold_layer(4, 4, true, 3, 1 * kGiB, 2560 * kMiB, true),
           "wi>=n_wins returns false");

    // Off win_low_ram_policy (32G / baseline / AUTOTUNE=0): strictly last-window-only check,
    // even when avail_phys_bytes < tight_floor (100% byte-identical to origin/main).
    const uint64_t floor_32g = 7 * kGiB;
    for (int wi = 0; wi < 3; ++wi) {
        expect(!should_cuda_agg_win_release_cold_layer(wi, 4, true, 3, 16 * kGiB, floor_32g, false),
               "32G abundant: non-last window skips");
        expect(!should_cuda_agg_win_release_cold_layer(wi, 4, true, 3, 10 * kGiB, floor_32g, false),
               "32G mid-headroom: non-last window skips");
        expect(!should_cuda_agg_win_release_cold_layer(wi, 4, true, 3, 2 * kGiB, floor_32g, false),
               "off win_low_ram_policy: non-last window ALWAYS skips even under low avail");
        expect(!should_cuda_agg_win_release_cold_layer(wi, 4, true, 0, 16 * kGiB, floor_32g, false),
               "32G abundant ring=0: non-last window skips");
    }
    expect(!should_cuda_agg_win_release_cold_layer(3, 4, true, 3, 16 * kGiB, floor_32g, false),
           "32G abundant ring>0: last window skips when avail >= 2*floor");
    expect(!should_cuda_agg_win_release_cold_layer(3, 4, true, 3, 14 * kGiB, floor_32g, false),
           "32G abundant ring>0: exact keep_floor boundary skips");
    expect(should_cuda_agg_win_release_cold_layer(3, 4, true, 3, 14 * kGiB - 1, floor_32g, false),
           "32G below keep_floor: last window releases");
    expect(should_cuda_agg_win_release_cold_layer(3, 4, true, 0, 16 * kGiB, floor_32g, false),
           "32G ring=0: last window releases");

    // 16 GiB tight RAM with win_low_ram_policy=true (host_min_free = 2560 MiB -> tight_floor = 3584 MiB):
    // triggers release on EVERY window when avail < tight_floor.
    const uint64_t floor_16g = 2560 * kMiB;
    for (int wi = 0; wi < 4; ++wi) {
        expect(should_cuda_agg_win_release_cold_layer(wi, 4, true, 3, 3000 * kMiB, floor_16g, true),
               "16G tight RAM (avail < tight_floor): releases on every window");
        expect(should_cuda_agg_win_release_cold_layer(wi, 4, true, 3, 3584 * kMiB - 1, floor_16g, true),
               "16G just below tight_floor: releases on every window");
    }
    // At exact tight_floor (3584 MiB), non-last windows skip, last window releases (< 5120 MiB).
    expect(!should_cuda_agg_win_release_cold_layer(0, 4, true, 3, 3584 * kMiB, floor_16g, true),
           "16G exact tight_floor: non-last window skips");
    expect(should_cuda_agg_win_release_cold_layer(3, 4, true, 3, 3584 * kMiB, floor_16g, true),
           "16G exact tight_floor: last window releases");
    expect(!should_cuda_agg_win_release_cold_layer(3, 4, true, 3, 5120 * kMiB, floor_16g, true),
           "16G ample >= 2*floor: last window skips with ring>0");

    // floor == 0 fallback under win_low_ram_policy=true: tight_floor = 4 GiB, keep_floor = 4 GiB.
    expect(should_cuda_agg_win_release_cold_layer(0, 4, true, 3, 3 * kGiB, 0, true),
           "floor=0 low_ram avail=3 GiB < 4 GiB releases on non-last window");
    expect(!should_cuda_agg_win_release_cold_layer(0, 4, true, 3, 3 * kGiB, 0, false),
           "floor=0 !low_ram avail=3 GiB skips non-last window");
    expect(!should_cuda_agg_win_release_cold_layer(0, 4, true, 3, 4 * kGiB, 0, true),
           "floor=0 avail=4 GiB skips non-last window");
    expect(!should_cuda_agg_win_release_cold_layer(3, 4, true, 3, 4 * kGiB, 0, true),
           "floor=0 avail=4 GiB ring>0 skips last window");
    expect(should_cuda_agg_win_release_cold_layer(3, 4, true, 0, 4 * kGiB, 0, true),
           "floor=0 avail=4 GiB ring=0 releases last window");

    // avail == 0 (unknown): preserves legacy behavior (non-last skips, last releases).
    expect(!should_cuda_agg_win_release_cold_layer(0, 4, true, 3, 0, floor_16g, true),
           "avail=0: non-last window skips");
    expect(should_cuda_agg_win_release_cold_layer(3, 4, true, 3, 0, floor_16g, true),
           "avail=0: last window releases");

    // Saturating floor overflow does not wrap.
    expect(should_cuda_agg_win_release_cold_layer(0, 4, true, 3, 16 * kGiB, UINT64_MAX, true),
           "UINT64_MAX floor saturates tight_floor -> releases");
    expect(should_cuda_agg_win_release_cold_layer(3, 4, true, 3, 16 * kGiB, (UINT64_MAX / 2u) + 1u, true),
           "overflowing 2*floor saturates keep_floor -> releases");
}

void test_win_soft_budget_emergency_hot_goal() {
    constexpr uint64_t kMiB = uint64_t(1) << 20;
    constexpr uint64_t kGiB = uint64_t(1) << 30;

    // Off win_low_ram_policy: ALWAYS UINT64_MAX (100% byte-identical unconditional hot trim).
    expect(win_soft_budget_emergency_hot_goal(2560 * kMiB, 3500 * kMiB, false) == UINT64_MAX,
           "off win_low_ram_policy returns UINT64_MAX");
    expect(win_soft_budget_emergency_hot_goal(7168 * kMiB, 4000 * kMiB, false) == UINT64_MAX,
           "32G off win_low_ram_policy returns UINT64_MAX");

    // On win_low_ram_policy:
    expect(win_soft_budget_emergency_hot_goal(0, 4 * kGiB, true) == UINT64_MAX,
           "floor=0 returns UINT64_MAX (unconditional trim)");
    expect(win_soft_budget_emergency_hot_goal(UINT64_MAX, 4 * kGiB, true) == UINT64_MAX,
           "floor=UINT64_MAX returns UINT64_MAX (preserves regression test)");
    expect(win_soft_budget_emergency_hot_goal(2560 * kMiB, 0, true) == UINT64_MAX,
           "unknown post_cold_avail=0 returns UINT64_MAX");
    expect(win_soft_budget_emergency_hot_goal(2560 * kMiB, 3500 * kMiB, true) == 3072 * kMiB,
           "2560 MiB floor -> 3072 MiB (+512 MiB) hot goal");
    expect(win_soft_budget_emergency_hot_goal(7168 * kMiB, 4000 * kMiB, true) == 7680 * kMiB,
           "7168 MiB floor -> 7680 MiB (+512 MiB) hot goal");
    expect(win_soft_budget_emergency_hot_goal(UINT64_MAX - 100, 4 * kGiB, true) == UINT64_MAX,
           "near-max floor saturates to UINT64_MAX");
}

void test_win_release_cold_needs_stream_sync() {
    static_assert(!win_release_cold_needs_stream_sync(true, true, true, true));
    static_assert(win_release_cold_needs_stream_sync(true, true, true, false));
    static_assert(win_release_cold_needs_stream_sync(false, true, true, true));
    static_assert(win_release_cold_needs_stream_sync(true, false, true, true));
    static_assert(win_release_cold_needs_stream_sync(true, true, false, true));
    for (int lmr = 0; lmr <= 1; ++lmr) {
        for (int me = 0; me <= 1; ++me) {
            for (int bpe = 0; bpe <= 1; ++bpe) {
                for (int lrp = 0; lrp <= 1; ++lrp) {
                    const bool expected = !((lrp != 0) && (lmr != 0) && (me != 0) && (bpe != 0));
                    expect(win_release_cold_needs_stream_sync(lmr != 0, me != 0, bpe != 0, lrp != 0) == expected,
                           "win_release_cold_needs_stream_sync 4D truth table");
                }
            }
        }
    }
}

void test_win_auto_ram_budget_low_ram_helpers() {
    constexpr uint64_t kMiB = uint64_t(1) << 20;
    constexpr uint64_t kGiB = uint64_t(1) << 30;

    // 1. win_auto_ram_budget_use_phys_avail: exhaustive 128-state 7D truth table.
    static_assert(win_auto_ram_budget_use_phys_avail(true, false, false, false, false, false, false));
    static_assert(!win_auto_ram_budget_use_phys_avail(false, false, false, false, false, false, false));
    static_assert(!win_auto_ram_budget_use_phys_avail(true, true, false, false, false, false, false));
    static_assert(!win_auto_ram_budget_use_phys_avail(true, false, true, false, false, false, false));
    for (int lrp = 0; lrp <= 1; ++lrp) {
        for (int wd = 0; wd <= 1; ++wd) {
            for (int meo = 0; meo <= 1; ++meo) {
                for (int bp = 0; bp <= 1; ++bp) {
                    for (int lk = 0; lk <= 1; ++lk) {
                        for (int pu = 0; pu <= 1; ++pu) {
                            for (int cp = 0; cp <= 1; ++cp) {
                                const bool expected = (lrp != 0) && !wd && !meo && !bp && !lk && !pu && !cp;
                                expect(win_auto_ram_budget_use_phys_avail(lrp != 0, wd != 0, meo != 0, bp != 0,
                                                                          lk != 0, pu != 0, cp != 0) == expected,
                                       "win_auto_ram_budget_use_phys_avail 7D truth table");
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. win_auto_ram_budget_headroom: 2 GiB base on low-RAM soft_mmap_, 4 GiB default elsewhere, floored by host_min_free_bytes.
    expect(win_auto_ram_budget_headroom(false, 0) == 4 * kGiB, "default headroom with floor=0 -> 4 GiB");
    expect(win_auto_ram_budget_headroom(false, 2048 * kMiB) == 4 * kGiB, "default headroom with floor=2 GiB -> 4 GiB");
    expect(win_auto_ram_budget_headroom(false, 7 * kGiB) == 7 * kGiB, "default headroom with floor=7 GiB -> 7 GiB");
    expect(win_auto_ram_budget_headroom(true, 0) == 2 * kGiB, "low-RAM headroom with floor=0 -> 2 GiB");
    expect(win_auto_ram_budget_headroom(true, 2048 * kMiB) == 2 * kGiB, "low-RAM headroom with floor=2048 MiB -> 2 GiB");
    expect(win_auto_ram_budget_headroom(true, 2560 * kMiB) == 2560 * kMiB, "low-RAM headroom with floor=2560 MiB -> 2560 MiB");
    expect(win_auto_ram_budget_headroom(true, 5 * kGiB) == 5 * kGiB, "low-RAM headroom with floor=5 GiB -> 5 GiB");
    expect(win_auto_ram_budget_headroom(true, UINT64_MAX) == std::numeric_limits<size_t>::max(),
           "low-RAM headroom saturates to SIZE_MAX");

    // 3. cuda_win8g_low_ram_default_min_free_mib: 2048 iff autotune && low_ram_opt_in && host_ram_bytes >= 12 GiB.
    static_assert(cuda_win8g_low_ram_default_min_free_mib(true, true, 16 * kGiB) == 2048);
    static_assert(cuda_win8g_low_ram_default_min_free_mib(true, true, 12 * kGiB) == 2048);
    static_assert(cuda_win8g_low_ram_default_min_free_mib(true, true, 12 * kGiB - 1) == 2560);
    static_assert(cuda_win8g_low_ram_default_min_free_mib(true, true, 8 * kGiB) == 2560);
    static_assert(cuda_win8g_low_ram_default_min_free_mib(true, true, 0) == 2560);
    static_assert(cuda_win8g_low_ram_default_min_free_mib(true, false, 16 * kGiB) == 2560);
    static_assert(cuda_win8g_low_ram_default_min_free_mib(false, true, 16 * kGiB) == 2560);
    static_assert(cuda_win8g_low_ram_default_min_free_mib(false, false, 16 * kGiB) == 2560);
    expect(cuda_win8g_low_ram_default_min_free_mib(true, true, 16 * kGiB, 1024) == 2048,
           "low-RAM default min_free_mib returns 2048 when autotune && low_ram && >=12 GiB");
    expect(cuda_win8g_low_ram_default_min_free_mib(true, true, 8 * kGiB, 1024) == 1024,
           "low-RAM default min_free_mib preserves baseline when host_ram < 12 GiB");
    expect(cuda_win8g_low_ram_default_min_free_mib(true, false, 16 * kGiB, 1024) == 1024,
           "low-RAM default min_free_mib preserves custom baseline when low_ram=false");
    expect(cuda_win8g_low_ram_default_min_free_mib(false, true, 16 * kGiB, 1024) == 1024,
           "low-RAM default min_free_mib preserves custom baseline when autotune=false");
}

}   // namespace

int main() {
    test_mild_shrink_target();
    test_bypass_mild_cooldown_matrix();
    test_win_mapped_reclaim_goal_and_desired_phys_free();
    test_win_map_pages_and_release_floors();
    test_win_auto_ram_budget_held_bytes();
    test_should_cuda_agg_win_release_cold_layer();
    test_win_soft_budget_emergency_hot_goal();
    test_win_release_cold_needs_stream_sync();
    test_win_auto_ram_budget_low_ram_helpers();
    if (g_fail != 0) {
        std::fprintf(stderr, "poly_host_ram_reclaim_policy_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("poly_host_ram_reclaim_policy_test: ALL PASSED\n");
    return 0;
}
