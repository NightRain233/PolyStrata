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

}   // namespace

int main() {
    test_mild_shrink_target();
    test_bypass_mild_cooldown_matrix();
    test_win_mapped_reclaim_goal_and_desired_phys_free();
    test_win_map_pages_and_release_floors();
    if (g_fail != 0) {
        std::fprintf(stderr, "poly_host_ram_reclaim_policy_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("poly_host_ram_reclaim_policy_test: ALL PASSED\n");
    return 0;
}
