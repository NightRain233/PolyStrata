// src/poly/settled_mmq_policy_test.cpp - Host-only unit tests for settled CUDA MMQ work
// reservation reconciliation.

#include "settled_mmq_policy.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

using strata::poly::SettledMmqWorkPlan;
using strata::poly::plan_settled_mmq_work_reconcile;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "settled_mmq_policy_test:%d: FAILED: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

constexpr size_t kMiB = size_t(1) << 20;
constexpr size_t kGrain = 2 * kMiB;

// Compile-time constexpr sanity checks.
static_assert(plan_settled_mmq_work_reconcile(72 * kMiB, 0, 0, kGrain).release_all);
static_assert(!plan_settled_mmq_work_reconcile(72 * kMiB, 0, 0, kGrain).shrink_reserve);
static_assert(!plan_settled_mmq_work_reconcile(0, 0, 0, kGrain).release_all);

void test_plan_noops() {
    // 1. current_work_bytes == 0 -> no-op even when settled need is 0.
    {
        const SettledMmqWorkPlan p = plan_settled_mmq_work_reconcile(0, 0, 0, kGrain);
        CHECK(!p.release_all);
        CHECK(!p.shrink_reserve);
        CHECK(p.floats_bytes == 0);
        CHECK(p.halves_bytes == 0);
        CHECK(p.raw_work_bytes == 0);
        CHECK(p.aligned_work_bytes == 0);
    }
    // 1b. current_work_bytes == 0 with non-zero settled need -> still no-op.
    {
        const SettledMmqWorkPlan p = plan_settled_mmq_work_reconcile(0, 1024, 512, kGrain);
        CHECK(!p.release_all);
        CHECK(!p.shrink_reserve);
        CHECK(p.floats_bytes == 4096);
        CHECK(p.halves_bytes == 1024);
        CHECK(p.raw_work_bytes == 5120);
        CHECK(p.aligned_work_bytes == 0);
    }
    // 2. grain == 0 -> no-op (both zero and non-zero settled need).
    {
        const SettledMmqWorkPlan p0 = plan_settled_mmq_work_reconcile(72 * kMiB, 0, 0, 0);
        CHECK(!p0.release_all);
        CHECK(!p0.shrink_reserve);
        CHECK(p0.aligned_work_bytes == 0);

        const SettledMmqWorkPlan p1 = plan_settled_mmq_work_reconcile(72 * kMiB, 1024, 0, 0);
        CHECK(!p1.release_all);
        CHECK(!p1.shrink_reserve);
        CHECK(p1.floats_bytes == 4096);
        CHECK(p1.aligned_work_bytes == 0);
    }
}

void test_plan_release_and_shrink() {
    // 3. Full release: 72 MiB -> 0 (e.g. Ada sm_89 native NVFP4 settles active).
    {
        const SettledMmqWorkPlan p = plan_settled_mmq_work_reconcile(72 * kMiB, 0, 0, kGrain);
        CHECK(p.release_all);
        CHECK(!p.shrink_reserve);
        CHECK(p.floats_bytes == 0);
        CHECK(p.halves_bytes == 0);
        CHECK(p.raw_work_bytes == 0);
        CHECK(p.aligned_work_bytes == 0);
    }
    // 4. Partial shrink: 72 MiB -> 1M floats (4 MiB exact), grain 2 MiB -> 4 MiB.
    {
        const SettledMmqWorkPlan p = plan_settled_mmq_work_reconcile(72 * kMiB, kMiB, 0, kGrain);
        CHECK(!p.release_all);
        CHECK(p.shrink_reserve);
        CHECK(p.floats_bytes == 4 * kMiB);
        CHECK(p.halves_bytes == 0);
        CHECK(p.raw_work_bytes == 4 * kMiB);
        CHECK(p.aligned_work_bytes == 4 * kMiB);
    }
    // 5. Mixed floats + halves: 256-byte rounding for each component + grain rounding.
    {
        // 1 float = 4 B -> 256 B; 1 half = 2 B -> 256 B; raw = 512 B; aligned = 2 MiB.
        const SettledMmqWorkPlan p = plan_settled_mmq_work_reconcile(6 * kMiB, 1, 1, kGrain);
        CHECK(!p.release_all);
        CHECK(p.shrink_reserve);
        CHECK(p.floats_bytes == 256);
        CHECK(p.halves_bytes == 256);
        CHECK(p.raw_work_bytes == 512);
        CHECK(p.aligned_work_bytes == kGrain);
    }
    {
        // Cross 256-byte and grain boundaries:
        // floats: 65 floats = 260 B -> 512 B; halves: (kMiB + 1) halves = 2 MiB + 2 B -> 2 MiB + 256 B;
        // raw = 2 MiB + 768 B -> aligned to 2 MiB grain = 4 MiB (< 6 MiB -> shrink).
        const SettledMmqWorkPlan p = plan_settled_mmq_work_reconcile(6 * kMiB, 65, kMiB + 1, kGrain);
        CHECK(!p.release_all);
        CHECK(p.shrink_reserve);
        CHECK(p.floats_bytes == 512);
        CHECK(p.halves_bytes == 2 * kMiB + 256);
        CHECK(p.raw_work_bytes == 2 * kMiB + 768);
        CHECK(p.aligned_work_bytes == 4 * kMiB);
    }
    {
        // Exact 256-byte multiples (64 floats = 256 B, 128 halves = 256 B) and exact grain multiple.
        const SettledMmqWorkPlan p = plan_settled_mmq_work_reconcile(4 * kMiB, 64, 128, 512);
        CHECK(!p.release_all);
        CHECK(p.shrink_reserve);
        CHECK(p.floats_bytes == 256);
        CHECK(p.halves_bytes == 256);
        CHECK(p.raw_work_bytes == 512);
        CHECK(p.aligned_work_bytes == 512);
    }
}

void test_plan_same_or_larger_is_noop() {
    // 6a. Exact equality: aligned == current -> no-op.
    {
        const SettledMmqWorkPlan p = plan_settled_mmq_work_reconcile(4 * kMiB, kMiB, 0, kGrain);
        CHECK(!p.release_all);
        CHECK(!p.shrink_reserve);
        CHECK(p.aligned_work_bytes == 4 * kMiB);
    }
    // 6b. Rounding up reaches current -> no-op (raw < current, but grain-aligned == current).
    {
        const SettledMmqWorkPlan p = plan_settled_mmq_work_reconcile(2 * kMiB, 1, 0, kGrain);
        CHECK(!p.release_all);
        CHECK(!p.shrink_reserve);
        CHECK(p.raw_work_bytes == 256);
        CHECK(p.aligned_work_bytes == 2 * kMiB);
    }
    // 6c. Strictly larger settled need -> no-op (never grows).
    {
        const SettledMmqWorkPlan p = plan_settled_mmq_work_reconcile(4 * kMiB, 2 * kMiB, 0, kGrain);
        CHECK(!p.release_all);
        CHECK(!p.shrink_reserve);
        CHECK(p.aligned_work_bytes == 8 * kMiB);
    }
}

void test_plan_overflow_guards() {
    constexpr size_t kMax = std::numeric_limits<size_t>::max();

    // 7a. settled_floats multiplication / align256 overflow.
    {
        const SettledMmqWorkPlan p1 = plan_settled_mmq_work_reconcile(72 * kMiB, kMax, 0, kGrain);
        CHECK(!p1.release_all);
        CHECK(!p1.shrink_reserve);

        const size_t just_over_floats = (kMax - 255u) / sizeof(float) + 1u;
        const SettledMmqWorkPlan p2 = plan_settled_mmq_work_reconcile(72 * kMiB, just_over_floats, 0, kGrain);
        CHECK(!p2.release_all);
        CHECK(!p2.shrink_reserve);
    }
    // 7b. settled_halves multiplication / align256 overflow.
    {
        const SettledMmqWorkPlan p1 = plan_settled_mmq_work_reconcile(72 * kMiB, 0, kMax, kGrain);
        CHECK(!p1.release_all);
        CHECK(!p1.shrink_reserve);

        const size_t just_over_halves = (kMax - 255u) / sizeof(uint16_t) + 1u;
        const SettledMmqWorkPlan p2 = plan_settled_mmq_work_reconcile(72 * kMiB, 0, just_over_halves, kGrain);
        CHECK(!p2.release_all);
        CHECK(!p2.shrink_reserve);
    }
    // 7c. Sum floats_bytes + halves_bytes overflow (each individually valid).
    {
        const size_t max_valid_floats = (kMax - 255u) / sizeof(float);
        const SettledMmqWorkPlan p = plan_settled_mmq_work_reconcile(72 * kMiB, max_valid_floats, 128, kGrain);
        CHECK(!p.release_all);
        CHECK(!p.shrink_reserve);
    }
    // 7d. Grain rounding overflow (raw_work_bytes valid, rounding up to grain exceeds SIZE_MAX).
    {
        const size_t max_valid_floats = (kMax - 255u) / sizeof(float);
        const SettledMmqWorkPlan p = plan_settled_mmq_work_reconcile(kMax, max_valid_floats, 0, kGrain);
        CHECK(!p.release_all);
        CHECK(!p.shrink_reserve);
    }
    // 7e. Exact boundary with grain == 1 (no padding needed, raw == aligned <= current -> shrink if < kMax).
    {
        const size_t max_valid_floats = (kMax - 255u) / sizeof(float);
        const SettledMmqWorkPlan p = plan_settled_mmq_work_reconcile(kMax, max_valid_floats, 0, 1);
        CHECK(!p.release_all);
        CHECK(p.shrink_reserve);
        CHECK(p.aligned_work_bytes == kMax - 255u);
    }
}

}  // namespace

int main() {
    test_plan_noops();
    test_plan_release_and_shrink();
    test_plan_same_or_larger_is_noop();
    test_plan_overflow_guards();
    if (g_failures != 0) {
        std::fprintf(stderr, "settled_mmq_policy_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("settled_mmq_policy_test: PASS\n");
    return 0;
}
