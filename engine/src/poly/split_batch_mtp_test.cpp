// src/poly/split_batch_mtp_test.cpp - Host-only unit tests for opt-in cross-stage --batch-mtp policy
// under --layer-split (STRATA_POLY_SPLIT_BATCH_MTP=1, default OFF).
#include "split_batch_mtp.hpp"

#include <climits>
#include <cstdio>
#include <cstdlib>

namespace {

int g_fails = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

using strata::poly::parse_split_batch_mtp_env;
using strata::poly::split_batch_mtp_enabled;
using strata::poly::split_batch_mtp_override;
using strata::poly::split_stage_needs_step_snap;
using strata::poly::split_steps_guesses_eligible;

// Compile-time checks for strict exact-"1" env parsing.
static_assert(!parse_split_batch_mtp_env(nullptr));
static_assert(!parse_split_batch_mtp_env(""));
static_assert(!parse_split_batch_mtp_env("0"));
static_assert(!parse_split_batch_mtp_env("false"));
static_assert(!parse_split_batch_mtp_env("true"));
static_assert(!parse_split_batch_mtp_env("on"));
static_assert(!parse_split_batch_mtp_env("yes"));
static_assert(!parse_split_batch_mtp_env("10"));
static_assert(!parse_split_batch_mtp_env("1 "));
static_assert(!parse_split_batch_mtp_env(" 1"));
static_assert(!parse_split_batch_mtp_env("2"));
static_assert(!parse_split_batch_mtp_env("-1"));
static_assert(parse_split_batch_mtp_env("1"));

// Compile-time checks for split_stage_needs_step_snap.
static_assert(split_stage_needs_step_snap(true, true, true, true, true, 4, true, true));
static_assert(!split_stage_needs_step_snap(false, true, true, true, true, 4, true, true));
static_assert(!split_stage_needs_step_snap(true, false, true, true, true, 4, true, true));
static_assert(!split_stage_needs_step_snap(true, true, false, true, true, 4, true, true));
static_assert(!split_stage_needs_step_snap(true, true, true, false, true, 4, true, true));
static_assert(!split_stage_needs_step_snap(true, true, true, true, false, 4, true, true));
static_assert(!split_stage_needs_step_snap(true, true, true, true, true, 0, true, true));
static_assert(!split_stage_needs_step_snap(true, true, true, true, true, -1, true, true));
static_assert(!split_stage_needs_step_snap(true, true, true, true, true, 4, false, true));
static_assert(!split_stage_needs_step_snap(true, true, true, true, true, 4, true, false));

// Compile-time checks for split_steps_guesses_eligible.
// Default OFF always returns false.
static_assert(!split_steps_guesses_eligible(false, true, true, true, true, true, false, false, false, false));
static_assert(!split_steps_guesses_eligible(false, false, true, true, true, false, true, true, true, true));
// Non-last stage (has_next=true): ignores draft/block_layer/step_h/block_guess; requires downstream.
static_assert(split_steps_guesses_eligible(true, true, true, true, true, true, false, false, false, false));
static_assert(!split_steps_guesses_eligible(true, true, true, true, true, false, true, true, true, true));
static_assert(!split_steps_guesses_eligible(true, true, false, true, true, true, false, false, false, false));
static_assert(!split_steps_guesses_eligible(true, true, true, false, true, true, false, false, false, false));
static_assert(!split_steps_guesses_eligible(true, true, true, true, false, true, false, false, false, false));
// Last stage (has_next=false): ignores downstream_eligible; requires draft/block_layer/step_h/block_guess_ok.
static_assert(split_steps_guesses_eligible(true, false, true, true, true, false, true, true, true, true));
static_assert(!split_steps_guesses_eligible(true, false, false, true, true, false, true, true, true, true));
static_assert(!split_steps_guesses_eligible(true, false, true, false, true, false, true, true, true, true));
static_assert(!split_steps_guesses_eligible(true, false, true, true, false, false, true, true, true, true));
static_assert(!split_steps_guesses_eligible(true, false, true, true, true, false, false, true, true, true));
static_assert(!split_steps_guesses_eligible(true, false, true, true, true, false, true, false, true, true));
static_assert(!split_steps_guesses_eligible(true, false, true, true, true, false, true, true, false, true));
static_assert(!split_steps_guesses_eligible(true, false, true, true, true, false, true, true, true, false));

void test_env_and_override() {
    check(!parse_split_batch_mtp_env(nullptr), "parse nullptr == false");
    check(!parse_split_batch_mtp_env(""), "parse empty == false");
    check(!parse_split_batch_mtp_env("0"), "parse \"0\" == false");
    check(!parse_split_batch_mtp_env("10"), "parse \"10\" == false");
    check(!parse_split_batch_mtp_env("1 "), "parse \"1 \" == false");
    check(!parse_split_batch_mtp_env("true"), "parse \"true\" == false");
    check(parse_split_batch_mtp_env("1"), "parse \"1\" == true");

    const char* kEnvName = "STRATA_POLY_SPLIT_BATCH_MTP";
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const bool expected_env_on = parse_split_batch_mtp_env(std::getenv(kEnvName));
    if (std::getenv(kEnvName) == nullptr) {
        check(!split_batch_mtp_enabled(), "split_batch_mtp_enabled() defaults false when env unset on CUDA/HIP");
    } else {
        check(split_batch_mtp_enabled() == expected_env_on, "split_batch_mtp_enabled() matches env on CUDA/HIP");
    }
#else
    (void) kEnvName;
    const bool expected_env_on = false;
    check(!split_batch_mtp_enabled(), "split_batch_mtp_enabled() ignores env and stays false on Metal/SYCL");
#endif

    split_batch_mtp_override(1);
    check(split_batch_mtp_enabled(), "override(1) forces enabled");
    split_batch_mtp_override(0);
    check(!split_batch_mtp_enabled(), "override(0) forces disabled");

    // Out-of-range modes must normalize to -1 (env/backend default), never silently force enabled.
    const int out_of_range[] = {2, -2, 42, -99, INT_MAX, INT_MIN};
    for (int mode : out_of_range) {
        split_batch_mtp_override(1);
        check(split_batch_mtp_enabled(), "precondition override(1) enabled before out-of-range reset");
        split_batch_mtp_override(mode);
        check(split_batch_mtp_enabled() == expected_env_on,
              "out-of-range override normalizes to -1 (env/backend)");
        split_batch_mtp_override(0);
        check(!split_batch_mtp_enabled(), "precondition override(0) disabled before out-of-range reset");
        split_batch_mtp_override(mode);
        check(split_batch_mtp_enabled() == expected_env_on,
              "out-of-range override normalizes to -1 from disabled state");
    }

    split_batch_mtp_override(-1);
    check(split_batch_mtp_enabled() == expected_env_on, "override(-1) restores env/backend behavior");
}

void test_stage_snap_allocation_predicates() {
    // Stage 0 in 2-stage split with --batch-mtp and opt-in flag ON allocates step_snap_.
    check(split_stage_needs_step_snap(true, true, true, true, true, 8, true, true),
          "stage 0 allocates step_snap_ when all conditions hold");
    // Last stage (end_ < 0 -> has_downstream_stage=false) uses normal use_batch_mtp path, not split_stage_snap.
    check(!split_stage_needs_step_snap(true, false, true, true, true, 8, true, true),
          "last stage does not trigger split_stage_snap");
    // Single-card (split=false) never triggers split_stage_snap.
    check(!split_stage_needs_step_snap(false, true, true, true, true, 8, true, true),
          "single-card does not trigger split_stage_snap");
    // Default OFF (split_batch_mtp_on=false) leaves non-last stage allocation byte-identical (0 extra bytes).
    check(!split_stage_needs_step_snap(true, true, false, true, true, 8, true, true),
          "default OFF allocates 0 extra snapshot bytes on non-last stage");
    // --no-draft or --window 1 (split_has_draft=false) does not allocate step_snap_.
    check(!split_stage_needs_step_snap(true, true, true, false, true, 8, true, true),
          "no draft/window=1 skips step_snap_");
    // --batch-mtp off or --batch 0 does not allocate step_snap_.
    check(!split_stage_needs_step_snap(true, true, true, true, false, 8, true, true),
          "batch_mtp off skips step_snap_");
    check(!split_stage_needs_step_snap(true, true, true, true, true, 0, true, true),
          "batch == 0 skips step_snap_");
    // Missing batch_heads or rows_snaps when rec_dev_n > 0 skips step_snap_.
    check(!split_stage_needs_step_snap(true, true, true, true, true, 8, false, true),
          "!batch_heads skips step_snap_");
    check(!split_stage_needs_step_snap(true, true, true, true, true, 8, true, false),
          "!rec_snap_ok skips step_snap_");
}

void test_multistage_steps_guesses_chain() {
    // 2-stage split (Stage 0 -> Stage 1) happy path:
    // Stage 1 has draft_, block_layer_, step_h_, step_snap_ (and pass_ != nullptr during step_impl(), not rejected).
    const bool s1_ok = split_steps_guesses_eligible(true, false, true, true, true, false, true, true, true, true);
    const bool s0_ok = split_steps_guesses_eligible(true, true, true, true, true, s1_ok, false, false, false, false);
    check(s1_ok && s0_ok, "2-stage split chain eligible when opt-in ON and both stages ready");

    // 2-stage split when last stage ended up without a draft block (e.g. model has no blk.40):
    // Stage 0 allocated harmless step_snap_, but steps_guesses() cleanly evaluates to false.
    const bool s1_nodraft = split_steps_guesses_eligible(true, false, true, true, true, false, false, false, false, true);
    const bool s0_nodraft = split_steps_guesses_eligible(true, true, true, true, true, s1_nodraft, false, false, false, false);
    check(!s1_nodraft && !s0_nodraft, "2-stage split cleanly false when last stage has no draft block");

    // 2-stage split when Stage 0 lacks step_snap_ despite rec_dev_n_ > 0:
    const bool s0_nosnap = split_steps_guesses_eligible(true, true, true, true, false, s1_ok, false, false, false, false);
    check(!s0_nosnap, "2-stage split false when stage 0 lacks step_snap_");

    // 3-stage split (Stage 0 -> Stage 1 -> Stage 2):
    const bool m2_ok = split_steps_guesses_eligible(true, false, true, true, true, false, true, true, true, true);
    const bool m1_ok = split_steps_guesses_eligible(true, true, true, true, true, m2_ok, false, false, false, false);
    const bool m0_ok = split_steps_guesses_eligible(true, true, true, true, true, m1_ok, false, false, false, false);
    check(m2_ok && m1_ok && m0_ok, "3-stage split chain eligible when all 3 stages ready");

    // 3-stage split fails closed if middle stage lacks step_snap_:
    const bool m1_bad = split_steps_guesses_eligible(true, true, true, true, false, m2_ok, false, false, false, false);
    const bool m0_bad = split_steps_guesses_eligible(true, true, true, true, true, m1_bad, false, false, false, false);
    check(!m1_bad && !m0_bad, "3-stage split fails closed if middle stage lacks step_snap_");

    // Default OFF rejects every stage regardless of resources.
    check(!split_steps_guesses_eligible(false, true, true, true, true, true, true, true, true, true),
          "default OFF rejects non-last stage");
    check(!split_steps_guesses_eligible(false, false, true, true, true, true, true, true, true, true),
          "default OFF rejects last stage");
}

}  // namespace

int main() {
    test_env_and_override();
    test_stage_snap_allocation_predicates();
    test_multistage_steps_guesses_chain();
    if (g_fails != 0) {
        std::fprintf(stderr, "FAIL poly_split_batch_mtp_test: %d failure(s)\n", g_fails);
        return EXIT_FAILURE;
    }
    std::puts("PASS poly_split_batch_mtp_test");
    return EXIT_SUCCESS;
}
