#include "metal_batch_df2_policy.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

using strata::poly::compute_metal_batch_df2_k;
using strata::poly::parse_metal_batch_df2_max_rows;
using strata::poly::resolve_batch_df2_conf_cut;
using strata::poly::resolve_metal_batch_df2_max_rows;

namespace {

int g_failures = 0;

void check_eq(const char* name, int got, int want) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: got %d, want %d\n", name, got, want);
        ++g_failures;
    }
}

void check_feq(const char* name, float got, float want) {
    if (!std::isfinite(got) || std::fabs(got - want) > 1e-6f) {
        std::fprintf(stderr, "FAIL %s: got %.6g, want %.6g\n", name, double(got), double(want));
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
// Row-budget dynamic scaling with max_rows_budget=6 (apple9-m4-16g tier default) on step_multi_cap=15:
static_assert(compute_metal_batch_df2_k(2, -1, 3, 15, 6, 3, 7) == 2);  // C=2 -> k=2 (R=6)
static_assert(compute_metal_batch_df2_k(3, -1, 2, 15, 6, 3, 7) == 1);  // C=3 -> k=1 (R=6)
static_assert(compute_metal_batch_df2_k(4, -1, 2, 15, 6, 3, 7) == 0);  // C=4 -> k=0 (R=4 plain step)
static_assert(compute_metal_batch_df2_k(5, -1, 2, 15, 6, 3, 7) == 0);  // C=5 -> k=0 (R=5 plain step)
static_assert(compute_metal_batch_df2_k(7, -1, 1, 15, 6, 3, 7) == 0);  // C=7 -> eff_rows < active_slots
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
    check_eq("parse 6", parse_metal_batch_df2_max_rows("6"), 6);
    check_eq("parse 64", parse_metal_batch_df2_max_rows("64"), 64);
    check_eq("parse 65 clamp", parse_metal_batch_df2_max_rows("65"), 64);
    check_eq("parse 999 clamp", parse_metal_batch_df2_max_rows("999"), 64);
    check_eq("parse overflow", parse_metal_batch_df2_max_rows("99999999999999999999999999"), 0);
    check_eq("parse llong_max+1 overflow", parse_metal_batch_df2_max_rows("9223372036854775808"), 0);

    // 2. resolve_metal_batch_df2_max_rows (explicit env vs tier default override/rollback)
    check_eq("resolve null tier=6", resolve_metal_batch_df2_max_rows(nullptr, 6), 6);
    check_eq("resolve empty tier=6", resolve_metal_batch_df2_max_rows("", 6), 6);
    check_eq("resolve explicit 0 overrides tier=6", resolve_metal_batch_df2_max_rows("0", 6), 0);
    check_eq("resolve explicit 4 overrides tier=6", resolve_metal_batch_df2_max_rows("4", 6), 4);
    check_eq("resolve invalid fails closed over tier=6", resolve_metal_batch_df2_max_rows("invalid", 6), 0);
    check_eq("resolve neg fails closed over tier=6", resolve_metal_batch_df2_max_rows("-2", 6), 0);
    check_eq("resolve null tier=0", resolve_metal_batch_df2_max_rows(nullptr, 0), 0);
    check_eq("resolve empty tier=0", resolve_metal_batch_df2_max_rows("", 0), 0);
    check_eq("resolve explicit 6 overrides tier=0", resolve_metal_batch_df2_max_rows("6", 0), 6);
    check_eq("resolve tier clamp high", resolve_metal_batch_df2_max_rows(nullptr, 128), 64);
    check_eq("resolve tier clamp neg", resolve_metal_batch_df2_max_rows(nullptr, -3), 0);
    // Explicit STRATA_METAL_BATCH_DF2_K=N bypasses implicit tier default when MAX_ROWS is unset/empty,
    // while explicit MAX_ROWS=M still caps k_want.
    check_eq("resolve k_explicit null bypasses tier=6", resolve_metal_batch_df2_max_rows(nullptr, 6, true), 0);
    check_eq("resolve k_explicit empty bypasses tier=6", resolve_metal_batch_df2_max_rows("", 6, true), 0);
    check_eq("resolve k_explicit explicit MAX_ROWS=6 still applies", resolve_metal_batch_df2_max_rows("6", 6, true), 6);
    check_eq("resolve k_explicit explicit MAX_ROWS=4 still applies", resolve_metal_batch_df2_max_rows("4", 6, true), 4);
    check_eq("k k_explicit C=4 k=2 unblocked when MAX_ROWS unset",
             compute_metal_batch_df2_k(4, 2, 2, 15, resolve_metal_batch_df2_max_rows(nullptr, 6, true), 3, 7), 2);
    check_eq("k k_explicit C=2 k=3 unblocked when MAX_ROWS unset",
             compute_metal_batch_df2_k(2, 3, 3, 15, resolve_metal_batch_df2_max_rows(nullptr, 6, true), 3, 7), 3);
    check_eq("k k_explicit C=4 k=3 still capped by step_multi_cap=15",
             compute_metal_batch_df2_k(4, 3, 2, 15, resolve_metal_batch_df2_max_rows(nullptr, 6, true), 3, 7), 2);
    check_eq("k k_explicit C=4 k=2 still capped by explicit MAX_ROWS=6",
             compute_metal_batch_df2_k(4, 2, 2, 15, resolve_metal_batch_df2_max_rows("6", 6, true), 3, 7), 0);
    check_eq("k k_explicit C=2 k=3 still capped by explicit MAX_ROWS=6",
             compute_metal_batch_df2_k(2, 3, 3, 15, resolve_metal_batch_df2_max_rows("6", 6, true), 3, 7), 2);

    // 3. compute_metal_batch_df2_k (runtime verification)
    check_eq("k crash prevention C=4 cap=15", compute_metal_batch_df2_k(4, 3, 2, 15, 0, 3, 7), 2);
    check_eq("k budget=4 C=2", compute_metal_batch_df2_k(2, -1, 3, 15, 4, 3, 7), 1);
    check_eq("k budget=4 C=3", compute_metal_batch_df2_k(3, -1, 2, 15, 4, 3, 7), 0);
    check_eq("k budget=4 C=4", compute_metal_batch_df2_k(4, -1, 2, 15, 4, 3, 7), 0);
    check_eq("k budget=6 C=2 (R=6)", compute_metal_batch_df2_k(2, -1, 3, 15, 6, 3, 7), 2);
    check_eq("k budget=6 C=3 (R=6)", compute_metal_batch_df2_k(3, -1, 2, 15, 6, 3, 7), 1);
    check_eq("k budget=6 C=4 (R=4)", compute_metal_batch_df2_k(4, -1, 2, 15, 6, 3, 7), 0);
    check_eq("k env=0 with budget", compute_metal_batch_df2_k(2, 0, 3, 15, 6, 3, 7), 0);
    check_eq("k cap=0", compute_metal_batch_df2_k(2, 2, 2, 0, 6, 3, 7), 0);
    check_eq("k active<2", compute_metal_batch_df2_k(1, 2, 2, 15, 6, 3, 7), 0);
    check_eq("k block_cap<=0", compute_metal_batch_df2_k(2, 2, 2, 15, 6, 0, 7), 0);
    check_eq("k legacy within cap", compute_metal_batch_df2_k(2, -1, 3, 15, 0, 3, 7), 3);

    // 4. resolve_batch_df2_conf_cut
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    check_feq("conf disabled explicit+auto", resolve_batch_df2_conf_cut(false, 0.40f, 0.55f), 0.f);
    check_feq("conf disabled nan/inf", resolve_batch_df2_conf_cut(false, kNan, kInf), 0.f);
    check_feq("conf enabled explicit 0.40", resolve_batch_df2_conf_cut(true, 0.40f, 0.55f), 0.40f);
    check_feq("conf enabled explicit >1 clamp", resolve_batch_df2_conf_cut(true, 1.50f, 0.55f), 1.0f);
    check_feq("conf enabled 0 -> auto fallback 0.55", resolve_batch_df2_conf_cut(true, 0.f, 0.55f), 0.55f);
    check_feq("conf enabled 0 -> auto fallback 0.50", resolve_batch_df2_conf_cut(true, 0.f, 0.50f), 0.50f);
    check_feq("conf enabled 0 + 0 fallback -> 0", resolve_batch_df2_conf_cut(true, 0.f, 0.f), 0.f);
    check_feq("conf enabled 0 + >1 fallback clamp", resolve_batch_df2_conf_cut(true, 0.f, 2.0f), 1.0f);
    check_feq("conf enabled neg engine -> auto", resolve_batch_df2_conf_cut(true, -0.25f, 0.55f), 0.55f);
    check_feq("conf enabled NaN engine -> auto", resolve_batch_df2_conf_cut(true, kNan, 0.55f), 0.55f);
    check_feq("conf enabled +Inf engine -> auto", resolve_batch_df2_conf_cut(true, kInf, 0.55f), 0.55f);
    check_feq("conf enabled -Inf engine -> auto", resolve_batch_df2_conf_cut(true, -kInf, 0.55f), 0.55f);
    check_feq("conf enabled 0 + neg fallback -> 0", resolve_batch_df2_conf_cut(true, 0.f, -0.50f), 0.f);
    check_feq("conf enabled 0 + NaN fallback -> 0", resolve_batch_df2_conf_cut(true, 0.f, kNan), 0.f);
    check_feq("conf enabled 0 + Inf fallback -> 0", resolve_batch_df2_conf_cut(true, 0.f, kInf), 0.f);
    check_feq("conf enabled NaN + NaN -> 0", resolve_batch_df2_conf_cut(true, kNan, kNan), 0.f);

    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL metal_batch_df2_policy_test: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::puts("PASS metal_batch_df2_policy_test: env parser, row-budget clamping, and conf_cut resolution");
    return EXIT_SUCCESS;
}
