#include "metal_batch_df2_policy.hpp"

#include <cstdio>
#include <cstdlib>

using strata::poly::compute_metal_batch_df2_k;
using strata::poly::parse_metal_batch_df2_max_rows;

namespace {

int g_failures = 0;

void check_eq(const char* name, int got, int want) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: got %d, want %d\n", name, got, want);
        ++g_failures;
    }
}

}  // namespace

// Compile-time checks for compute_metal_batch_df2_k.
// Crash-prevention case: C=4, k_env=3, step_multi_cap=15 -> k=2 (R=12 <= 15), NOT 3 (R=16 > 15).
static_assert(compute_metal_batch_df2_k(4, 3, 2, 15, 0, 3, 7) == 2);
// Row-budget dynamic scaling with max_rows_budget=4 on step_multi_cap=15:
static_assert(compute_metal_batch_df2_k(2, -1, 3, 15, 4, 3, 7) == 1);  // C=2 -> k=1 (R=4)
static_assert(compute_metal_batch_df2_k(3, -1, 2, 15, 4, 3, 7) == 0);  // C=3 -> k=0 (R=3 plain step)
static_assert(compute_metal_batch_df2_k(4, -1, 2, 15, 4, 3, 7) == 0);  // C=4 -> k=0 (R=4 plain step)
static_assert(compute_metal_batch_df2_k(5, -1, 2, 15, 4, 3, 7) == 0);  // C=5 -> eff_rows < active_slots
// Explicit k_env=0 returns 0 even with positive budget.
static_assert(compute_metal_batch_df2_k(2, 0, 3, 15, 8, 3, 7) == 0);
// Invalid / degenerate bounds fail closed to 0.
static_assert(compute_metal_batch_df2_k(1, 3, 3, 15, 0, 3, 7) == 0);
static_assert(compute_metal_batch_df2_k(0, 3, 3, 15, 0, 3, 7) == 0);
static_assert(compute_metal_batch_df2_k(2, 3, 3, 0, 0, 3, 7) == 0);
static_assert(compute_metal_batch_df2_k(2, 3, 3, 1, 0, 3, 7) == 0);
static_assert(compute_metal_batch_df2_k(2, 3, 3, 15, 0, 0, 7) == 0);
static_assert(compute_metal_batch_df2_k(2, 3, 3, 15, 0, -1, 7) == 0);
static_assert(compute_metal_batch_df2_k(2, 3, 3, 15, 0, 3, 0) == 0);
static_assert(compute_metal_batch_df2_k(2, -1, -2, 15, 0, 3, 7) == 0);
// Budget larger than step_multi_cap never exceeds step_multi_cap.
static_assert(compute_metal_batch_df2_k(4, 3, 2, 15, 32, 3, 7) == 2);
// Legacy default formula preserved when within step_multi_cap.
static_assert(compute_metal_batch_df2_k(2, -1, 3, 15, 0, 3, 7) == 3);
static_assert(compute_metal_batch_df2_k(3, -1, 2, 15, 0, 3, 7) == 2);
static_assert(compute_metal_batch_df2_k(5, -1, 2, 15, 0, 3, 7) == 2);
static_assert(compute_metal_batch_df2_k(6, -1, 1, 15, 0, 3, 7) == 1);
static_assert(compute_metal_batch_df2_k(8, -1, 1, 15, 0, 3, 7) == 0);
static_assert(compute_metal_batch_df2_k(8, -1, 1, 16, 0, 3, 7) == 1);
// Block cap and max_drafts clamps honored.
static_assert(compute_metal_batch_df2_k(2, 7, 3, 32, 0, 2, 7) == 2);
static_assert(compute_metal_batch_df2_k(2, 7, 3, 32, 0, 7, 4) == 4);

int main() {
    // 1. parse_metal_batch_df2_max_rows
    check_eq("parse null", parse_metal_batch_df2_max_rows(nullptr), 0);
    check_eq("parse empty", parse_metal_batch_df2_max_rows(""), 0);
    check_eq("parse zero", parse_metal_batch_df2_max_rows("0"), 0);
    check_eq("parse neg", parse_metal_batch_df2_max_rows("-4"), 0);
    check_eq("parse plus", parse_metal_batch_df2_max_rows("+4"), 0);
    check_eq("parse alpha", parse_metal_batch_df2_max_rows("abc"), 0);
    check_eq("parse trailing", parse_metal_batch_df2_max_rows("4x"), 0);
    check_eq("parse hex", parse_metal_batch_df2_max_rows("0x10"), 0);
    check_eq("parse lead space", parse_metal_batch_df2_max_rows(" 4"), 0);
    check_eq("parse trail space", parse_metal_batch_df2_max_rows("4 "), 0);
    check_eq("parse 1", parse_metal_batch_df2_max_rows("1"), 1);
    check_eq("parse 4", parse_metal_batch_df2_max_rows("4"), 4);
    check_eq("parse 64", parse_metal_batch_df2_max_rows("64"), 64);
    check_eq("parse 65 clamp", parse_metal_batch_df2_max_rows("65"), 64);
    check_eq("parse 999 clamp", parse_metal_batch_df2_max_rows("999"), 64);
    check_eq("parse overflow", parse_metal_batch_df2_max_rows("99999999999999999999999999"), 0);
    check_eq("parse llong_max+1 overflow", parse_metal_batch_df2_max_rows("9223372036854775808"), 0);

    // 2. compute_metal_batch_df2_k (runtime verification)
    check_eq("k crash prevention C=4 cap=15", compute_metal_batch_df2_k(4, 3, 2, 15, 0, 3, 7), 2);
    check_eq("k budget=4 C=2", compute_metal_batch_df2_k(2, -1, 3, 15, 4, 3, 7), 1);
    check_eq("k budget=4 C=3", compute_metal_batch_df2_k(3, -1, 2, 15, 4, 3, 7), 0);
    check_eq("k budget=4 C=4", compute_metal_batch_df2_k(4, -1, 2, 15, 4, 3, 7), 0);
    check_eq("k env=0 with budget", compute_metal_batch_df2_k(2, 0, 3, 15, 4, 3, 7), 0);
    check_eq("k cap=0", compute_metal_batch_df2_k(2, 2, 2, 0, 4, 3, 7), 0);
    check_eq("k active<2", compute_metal_batch_df2_k(1, 2, 2, 15, 4, 3, 7), 0);
    check_eq("k block_cap<=0", compute_metal_batch_df2_k(2, 2, 2, 15, 4, 0, 7), 0);
    check_eq("k legacy within cap", compute_metal_batch_df2_k(2, -1, 3, 15, 0, 3, 7), 3);

    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL metal_batch_df2_policy_test: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::puts("PASS metal_batch_df2_policy_test: env parser and step_multi_cap/max_rows clamping");
    return EXIT_SUCCESS;
}
