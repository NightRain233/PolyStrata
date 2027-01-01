// src/poly/batch_df2_policy_test.cpp - Standalone unit tests for batch DFlash2 single-in-prefill policy
// and single-lane (n_act=1) safety across BatchBudgetAllocator, BatchDraftCapTracker, and ConcaveStepCostModel.

#include "batch_budget.hpp"
#include "batch_df2_policy.hpp"
#include "batch_step_policy.hpp"
#include "cuda_hw_topo.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL batch_df2_policy_test.cpp:%d: %s\n", line, msg);
        ++g_fail;
    } else {
        ++g_pass;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void test_env_truthy() {
    using strata::poly::batch_df2_env_truthy;

    CHECK(batch_df2_env_truthy("1"));
    CHECK(batch_df2_env_truthy("true"));
    CHECK(batch_df2_env_truthy("TRUE"));
    CHECK(batch_df2_env_truthy("on"));
    CHECK(batch_df2_env_truthy("ON"));
    CHECK(batch_df2_env_truthy("yes"));
    CHECK(batch_df2_env_truthy("YES"));

    CHECK(!batch_df2_env_truthy(nullptr));
    CHECK(!batch_df2_env_truthy(""));
    CHECK(!batch_df2_env_truthy("0"));
    CHECK(!batch_df2_env_truthy("false"));
    CHECK(!batch_df2_env_truthy("FALSE"));
    CHECK(!batch_df2_env_truthy("off"));
    CHECK(!batch_df2_env_truthy("OFF"));
    CHECK(!batch_df2_env_truthy("no"));
    CHECK(!batch_df2_env_truthy("NO"));
    CHECK(!batch_df2_env_truthy("2"));
    CHECK(!batch_df2_env_truthy(" 1"));
    CHECK(!batch_df2_env_truthy("true "));
    CHECK(!batch_df2_env_truthy("True"));
}

void test_min_decode_seqs_truth_table() {
    using strata::poly::batch_df2_min_decode_seqs;

    // All 8 combinations of (prefill_seq < 0 vs >= 0, allow_in_prefill, allow_single_in_prefill).
    struct Case {
        int prefill_seq;
        bool allow_in_prefill;
        bool allow_single_in_prefill;
        size_t expected;
    };
    const Case cases[] = {
        // prefill_seq < 0: ALWAYS 2 (solo non-prefill path stays untouched).
        {-1, false, false, 2u},
        {-1, false, true,  2u},
        {-1, true,  false, 2u},
        {-1, true,  true,  2u},
        // prefill_seq >= 0: 1 iff BOTH allow_in_prefill AND allow_single_in_prefill are true.
        {0,  false, false, 2u},
        {0,  false, true,  2u},
        {0,  true,  false, 2u},
        {0,  true,  true,  1u},
    };
    for (const auto& c : cases) {
        CHECK(batch_df2_min_decode_seqs(c.prefill_seq, c.allow_in_prefill, c.allow_single_in_prefill) == c.expected);
    }

    // Additional prefill_seq values (negative and positive slot/sequence indices).
    CHECK(batch_df2_min_decode_seqs(-42, true, true) == 2u);
    CHECK(batch_df2_min_decode_seqs(1, true, true) == 1u);
    CHECK(batch_df2_min_decode_seqs(7, true, true) == 1u);
    CHECK(batch_df2_min_decode_seqs(7, true, false) == 2u);
    CHECK(batch_df2_min_decode_seqs(7, false, true) == 2u);
}

void test_batch_mini_tree_can_try() {
    using strata::poly::batch_mini_tree_can_try;
    using strata::poly::kBatchMiniTreeMaxRows;

    static_assert(kBatchMiniTreeMaxRows == 24);

    // Disabled tree_mode or empty draft_seqs -> always false.
    CHECK(!batch_mini_tree_can_try(false, 4, 4, 4, 24));
    CHECK(!batch_mini_tree_can_try(false, 4, 4, 4, 256));
    CHECK(!batch_mini_tree_can_try(true, 4, 0, 4, 24));
    CHECK(!batch_mini_tree_can_try(true, 4, 0, 2, 64));

    // tree_m outside [4, 6] -> always false.
    CHECK(!batch_mini_tree_can_try(true, 0, 2, 2, 24));
    CHECK(!batch_mini_tree_can_try(true, 3, 2, 2, 24));
    CHECK(!batch_mini_tree_can_try(true, 7, 2, 2, 256));

    // n_act boundaries with tree_m = 4:
    // n_act = 1 -> false; n_act = 2..6 -> true (preserves C=2..6); n_act = 7..16 -> false (stops C=8/16 starvation).
    for (int r_cap : {24, 64, 256}) {
        CHECK(!batch_mini_tree_can_try(true, 4, 1, 1, r_cap));
        for (size_t n_act = 2; n_act <= 6; ++n_act) {
            CHECK(batch_mini_tree_can_try(true, 4, n_act, n_act, r_cap));
            CHECK(batch_mini_tree_can_try(true, 4, 1, n_act, r_cap));
        }
        for (size_t n_act = 7; n_act <= 16; ++n_act) {
            CHECK(!batch_mini_tree_can_try(true, 4, n_act, n_act, r_cap));
        }
        CHECK(!batch_mini_tree_can_try(true, 4, 17, 17, r_cap));
    }

    // tree_m = 5: n_act <= 4 fits (20 <= 24), n_act >= 5 overflows (25 > 24).
    CHECK(batch_mini_tree_can_try(true, 5, 4, 4, 24));
    CHECK(batch_mini_tree_can_try(true, 5, 4, 4, 64));
    CHECK(!batch_mini_tree_can_try(true, 5, 5, 5, 24));
    CHECK(!batch_mini_tree_can_try(true, 5, 5, 5, 256));

    // tree_m = 6: n_act <= 4 fits (24 <= 24), n_act >= 5 overflows (30 > 24).
    CHECK(batch_mini_tree_can_try(true, 6, 4, 4, 24));
    CHECK(batch_mini_tree_can_try(true, 6, 4, 4, 256));
    CHECK(!batch_mini_tree_can_try(true, 6, 5, 5, 24));
    CHECK(!batch_mini_tree_can_try(true, 6, 5, 5, 64));

    // Tight r_cap below kBatchMiniTreeMaxRows (24) and non-positive caps.
    CHECK(batch_mini_tree_can_try(true, 4, 4, 4, 16));
    CHECK(!batch_mini_tree_can_try(true, 4, 4, 4, 15));
    CHECK(batch_mini_tree_can_try(true, 4, 2, 2, 8));
    CHECK(!batch_mini_tree_can_try(true, 4, 2, 2, 7));
    CHECK(!batch_mini_tree_can_try(true, 4, 2, 2, 0));
    CHECK(!batch_mini_tree_can_try(true, 4, 2, 2, -1));
}

void test_single_lane_allocator_and_models() {
    using strata::poly::BatchBudgetAllocator;
    using strata::poly::BatchDraftCapTracker;
    using strata::poly::BudgetPlan;
    using strata::poly::ConcaveStepCostModel;
    using strata::poly::LaneDraftInput;
    using strata::poly::MultiLaneDepthCalibrator;

    constexpr int kBlkCap = 8;
    constexpr int kMaxD = kBlkCap - 1;
    const float probs_hi[kMaxD] = {0.95f, 0.92f, 0.90f, 0.88f, 0.85f, 0.82f, 0.80f};
    const float probs_lo[kMaxD] = {0.20f, 0.10f, 0.05f, 0.02f, 0.01f, 0.01f, 0.01f};
    const float probs_edge[kMaxD] = {
        0.90f,
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -0.5f,
        0.0f,
        0.95f,
        0.95f,
    };

    ConcaveStepCostModel cost(/*n_experts=*/128, /*n_used=*/8, /*max_rows=*/32, /*fresh_rounds=*/64);
    MultiLaneDepthCalibrator cal;
    BatchBudgetAllocator alloc;

    const int64_t rem_news[] = {1, 2, 4, 8, 128};
    const int64_t rem_ctxs[] = {1, 2, 4, 8, 4096};
    const int r_caps[] = {1, 2, 5, 8, 31};

    // Exhaustive single-lane parameter sweep across avail 0..7, rem_new, rem_ctx, stop, force_max, waterfill, r_cap.
    for (int stage = 0; stage < 3; ++stage) {
        if (stage == 1) {
            cost.observe_step(/*R=*/8, /*verify_ms=*/12.5, /*draft_ms=*/2.2, /*exclude=*/false);
            CHECK(cost.has_observations() && !cost.has_fitted());
        } else if (stage == 2) {
            cost.observe_step(/*R=*/4, /*verify_ms=*/10.2, /*draft_ms=*/2.1, /*exclude=*/false);
            cost.observe_step(/*R=*/2, /*verify_ms=*/9.4, /*draft_ms=*/2.0, /*exclude=*/false);
            CHECK(cost.has_observations() && cost.has_fitted());
        }

        for (int avail = 0; avail <= kMaxD; ++avail) {
            for (int64_t rem_new : rem_news) {
                for (int64_t rem_ctx : rem_ctxs) {
                    for (bool stop : {false, true}) {
                        for (bool force_max : {false, true}) {
                            for (bool waterfill : {false, true}) {
                                for (int r_cap : r_caps) {
                                    LaneDraftInput lane{};
                                    lane.probs = probs_hi;
                                    lane.avail = avail;
                                    lane.rem_new = rem_new;
                                    lane.rem_ctx = rem_ctx;
                                    lane.max_win = kBlkCap;
                                    lane.stop = stop;

                                    const BudgetPlan p = alloc.allocate(
                                        &lane, /*n_lanes=*/1, r_cap, cost, cal,
                                        force_max, /*draft_ms_override=*/2.0,
                                        /*snap_shapes=*/!force_max,
                                        /*waterfill_buckets=*/waterfill);

                                    CHECK(p.n_lanes == 1);
                                    CHECK(p.win_counts[0] >= 1 && p.win_counts[0] <= kBlkCap);
                                    CHECK(p.total_rows == p.win_counts[0]);
                                    CHECK(p.total_rows <= std::max(1, r_cap));
                                    CHECK(std::isfinite(p.expected_tokens) && p.expected_tokens >= 1.0);
                                    CHECK(std::isfinite(p.expected_ms) && p.expected_ms > 0.0);
                                    CHECK(std::isfinite(p.expected_tps_per_ms) && p.expected_tps_per_ms > 0.0);

                                    const int max_allowed =
                                        stop ? 1
                                             : (int) std::min<int64_t>(
                                                   {1 + avail, kBlkCap, rem_new, rem_ctx, std::max(1, r_cap)});
                                    CHECK(p.win_counts[0] <= max_allowed);
                                    if (stop || avail == 0 || rem_new <= 1 || rem_ctx <= 1 || r_cap <= 1) {
                                        CHECK(p.win_counts[0] == 1);
                                    } else if (force_max) {
                                        CHECK(p.win_counts[0] == max_allowed);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Low-probability and malformed/NaN/null probability vectors must never crash or produce NaN.
    {
        LaneDraftInput low_lane{probs_lo, kMaxD, 64, 4096, kBlkCap, false};
        const BudgetPlan p_low = alloc.allocate(&low_lane, 1, 31, cost, cal, false, 2.0, false, false);
        CHECK(p_low.win_counts[0] >= 1 && p_low.win_counts[0] <= kBlkCap);
        CHECK(std::isfinite(p_low.expected_tps_per_ms));

        LaneDraftInput edge_lane{probs_edge, kMaxD, 64, 4096, kBlkCap, false};
        const BudgetPlan p_edge = alloc.allocate(&edge_lane, 1, 31, cost, cal, true, 2.0, false, true);
        // Only index 0 (0.90f) is valid before NaN at index 1 stops accumulation.
        CHECK(p_edge.win_counts[0] == 2);
        CHECK(std::isfinite(p_edge.expected_tokens) && std::isfinite(p_edge.expected_tps_per_ms));

        LaneDraftInput null_lane{nullptr, kMaxD, 64, 4096, kBlkCap, false};
        const BudgetPlan p_null = alloc.allocate(&null_lane, 1, 31, cost, cal, true, 2.0, true, true);
        CHECK(p_null.win_counts[0] == 1 && p_null.total_rows == 1);
    }

    // Calibrator observation with single lane (early stop & full eval).
    cal.observe_lane(probs_hi, /*sent=*/7, /*accepted=*/4, /*evaluated_cap=*/7);
    cal.observe_lane(probs_hi, /*sent=*/5, /*accepted=*/5, /*evaluated_cap=*/5);
    cal.observe_lane(probs_edge, /*sent=*/7, /*accepted=*/1, /*evaluated_cap=*/2);
    for (int d = 0; d < kMaxD; ++d) {
        const double f = cal.factor(d);
        CHECK(std::isfinite(f) && f >= 0.50 && f <= 1.25);
    }
}

void test_n_act_transitions_and_nd_tracker() {
    using strata::poly::BatchBudgetAllocator;
    using strata::poly::BatchDraftCapTracker;
    using strata::poly::BudgetPlan;
    using strata::poly::ConcaveStepCostModel;
    using strata::poly::LaneDraftInput;
    using strata::poly::MultiLaneDepthCalibrator;

    constexpr int kBlkCap = 8;
    constexpr int kMaxD = kBlkCap - 1;
    const float probs_hi[kMaxD] = {0.92f, 0.88f, 0.85f, 0.80f, 0.75f, 0.70f, 0.65f};
    const float probs_med[kMaxD] = {0.70f, 0.50f, 0.35f, 0.15f, 0.08f, 0.05f, 0.02f};

    ConcaveStepCostModel cost(128, 8, 31, 64);
    MultiLaneDepthCalibrator cal;
    BatchBudgetAllocator alloc;
    BatchDraftCapTracker tracker;
    size_t last_n_act = 0;

    auto run_step = [&](size_t n_act, bool reset_on_change, const float* pvec, double verify_ms) {
        if (reset_on_change && n_act != last_n_act) {
            cost.reset();
            tracker.reset();
            last_n_act = n_act;
        }
        std::vector<LaneDraftInput> lanes(n_act);
        for (size_t i = 0; i < n_act; ++i) {
            lanes[i] = LaneDraftInput{pvec, kMaxD, 64, 4096, kBlkCap, false};
        }
        const int cap = tracker.next_cap((int) n_act, (int) n_act, kMaxD, cost.has_fitted(), false, false);
        CHECK(cap >= BatchDraftCapTracker::kMinCap && cap <= kMaxD);
        if (n_act == 1) {
            CHECK(cap == kMaxD);
        }

        const BudgetPlan plan = alloc.allocate(
            lanes.data(), (int) n_act, /*r_cap=*/31, cost, cal,
            /*force_max=*/false, /*draft_ms_override=*/2.0,
            /*snap_shapes=*/(n_act >= 2), /*waterfill_buckets=*/true);
        CHECK(plan.n_lanes == (int) n_act);
        CHECK(plan.total_rows >= (int) n_act && plan.total_rows <= 31);
        for (size_t i = 0; i < n_act; ++i) {
            CHECK(plan.win_counts[i] >= 1 && plan.win_counts[i] <= kBlkCap);
        }

        tracker.observe_plan(lanes.data(), (int) n_act, plan.win_counts.data(), plan.total_rows,
                             cap, kMaxD, cost.has_fitted(), false, false, cal);
        cost.observe_step(plan.total_rows, verify_ms, 2.0, false);
        for (size_t i = 0; i < n_act; ++i) {
            const int sent = plan.win_counts[i] - 1;
            if (sent > 0) cal.observe_lane(pvec, sent, std::min(sent, 2), sent);
        }
    };

    // Transition 1 -> 2 -> 4 -> 1 with main.cpp-style reset on n_act change.
    for (int step = 0; step < 5; ++step) run_step(1, true, probs_hi, 10.0 + 0.5 * step);
    CHECK(cost.has_observations());
    for (int step = 0; step < 5; ++step) run_step(2, true, probs_med, 14.0 + 0.5 * step);
    for (int step = 0; step < 5; ++step) run_step(4, true, probs_med, 18.0 + 0.5 * step);
    for (int step = 0; step < 5; ++step) run_step(1, true, probs_hi, 10.0 + 0.4 * step);

    // Direct BatchDraftCapTracker transition 4 -> 1 -> 2 -> 1 without external reset (defensive invariant).
    cost.reset();
    cost.observe_step(4, 12.0, 2.0, false);
    cost.observe_step(16, 18.0, 2.0, false);
    CHECK(cost.has_fitted());
    for (int step = 0; step < 4; ++step) run_step(4, false, probs_med, 15.0);
    for (int step = 0; step < 4; ++step) run_step(1, false, probs_hi, 10.5);
    CHECK(tracker.active_cap() == 0);
    for (int step = 0; step < 4; ++step) run_step(2, false, probs_med, 13.5);
    for (int step = 0; step < 4; ++step) run_step(1, false, probs_hi, 10.5);
    CHECK(tracker.active_cap() == 0);
}

void test_empirical_mode_policy_and_transitions() {
    using strata::poly::BatchBudgetAllocator;
    using strata::poly::BatchDraftCapTracker;
    using strata::poly::BudgetPlan;
    using strata::poly::ConcaveStepCostModel;
    using strata::poly::LaneDraftInput;
    using strata::poly::MultiLaneDepthCalibrator;
    using strata::poly::empirical_next_adjacent_probe_r;
    using strata::poly::metal_step_r256_effective_r_cap;

    constexpr int kBlkCap = 8;
    constexpr int kMaxD = kBlkCap - 1;
    const float probs_hi[kMaxD] = {0.92f, 0.88f, 0.85f, 0.80f, 0.75f, 0.70f, 0.65f};

    // Default-OFF invariant and preserved n_act <= 16 -> 64 cap under step_r256.
    ConcaveStepCostModel cost(256, 8, 256, 64);
    CHECK(!cost.empirical_mode());
    CHECK(metal_step_r256_effective_r_cap(true, 16, 256) == 64);
    CHECK(metal_step_r256_effective_r_cap(true, 1, 256) == 64);
    CHECK(metal_step_r256_effective_r_cap(true, 16, 48) == 48);
    CHECK(metal_step_r256_effective_r_cap(true, 17, 256) == 256);
    CHECK(metal_step_r256_effective_r_cap(true, 64, 256) == 256);
    CHECK(metal_step_r256_effective_r_cap(false, 16, 256) == 256);

    cost.set_empirical_mode(true);
    CHECK(cost.empirical_mode());

    MultiLaneDepthCalibrator cal;
    BatchBudgetAllocator alloc;
    BatchDraftCapTracker tracker;

    // Single-lane safety under empirical mode across Stage 0 / Stage 1 / Stage 2,
    // including probe_force_max=true and attempted_mask blacklisting.
    LaneDraftInput solo{probs_hi, kMaxD, 64, 4096, kBlkCap, false};
    const BudgetPlan p0 = alloc.allocate(&solo, 1, 8, cost, cal, false, 2.0, false, true);
    CHECK(p0.n_lanes == 1 && p0.total_rows >= 1 && p0.total_rows <= 8);
    CHECK(std::isfinite(p0.expected_ms) && p0.expected_ms > 0.0);
    CHECK(empirical_next_adjacent_probe_r(cost, p0.total_rows, 1, 8, 0u) == 0);

    cost.observe_step(p0.total_rows, 11.0, 2.0, false);
    CHECK(cost.has_observations() && !cost.has_fitted());
    // Single lane with r_cap=8 stays within bucket 0 (16), so no higher or lower bucket probe.
    CHECK(empirical_next_adjacent_probe_r(cost, p0.total_rows, 1, 8, 0u) == 0);

    const BudgetPlan p1 = alloc.allocate(&solo, 1, 8, cost, cal, false, 2.0, false, true);
    CHECK(p1.n_lanes == 1 && p1.total_rows >= 1 && p1.total_rows <= 8);
    CHECK(std::isfinite(p1.expected_tps_per_ms) && p1.expected_tps_per_ms > 0.0);
    const BudgetPlan p1_probe = alloc.allocate(&solo, 1, 8, cost, cal, false, 2.0, false, true, true);
    CHECK(p1_probe.n_lanes == 1 && p1_probe.total_rows == 8);

    // n_act transition 1 -> 16 -> 64 -> 1: reset() preserves empirical_mode_ == true and resets probes cleanly.
    size_t last_n_act = 1;
    int last_chosen_r = p1.total_rows;
    uint32_t probed_mask = 0u;
    for (size_t n_act : {size_t(16), size_t(64), size_t(1)}) {
        if (n_act != last_n_act) {
            cost.reset();
            tracker.reset();
            last_chosen_r = 0;
            probed_mask = 0u;
            last_n_act = n_act;
        }
        CHECK(cost.empirical_mode());
        CHECK(!cost.has_observations());
        CHECK(cost.fresh_distinct_count() == 0);

        const int r_cap = metal_step_r256_effective_r_cap(true, (int) n_act, 256);
        std::vector<LaneDraftInput> lanes(n_act, LaneDraftInput{probs_hi, kMaxD, 64, 4096, kBlkCap, false});
        const int probe_r_cap = std::min(r_cap, (int) n_act * kBlkCap);

        const BudgetPlan plan = alloc.allocate(
            lanes.data(), (int) n_act, r_cap, cost, cal, false, 4.0, (n_act >= 2), true);
        CHECK(plan.n_lanes == (int) n_act);
        CHECK(plan.total_rows >= (int) n_act && plan.total_rows <= probe_r_cap);
        last_chosen_r = plan.total_rows;

        cost.observe_step(plan.total_rows, 20.0 + 0.25 * (double) plan.total_rows, 4.0, false);
        CHECK(cost.fresh_distinct_count() == 1);
        const int next_p = empirical_next_adjacent_probe_r(cost, last_chosen_r, (int) n_act, probe_r_cap, probed_mask);
        if (n_act == 16) {
            CHECK(r_cap == 64);
            CHECK(next_p == 48);
            probed_mask |= (1u << static_cast<unsigned>(ConcaveStepCostModel::empirical_bucket_index(next_p)));
            CHECK(empirical_next_adjacent_probe_r(cost, last_chosen_r, (int) n_act, probe_r_cap, probed_mask) == 0);
            cost.observe_step(next_p, 18.0 + 0.25 * (double) next_p, 4.0, false);
            CHECK(cost.fresh_distinct_count() == 2);
            CHECK(empirical_next_adjacent_probe_r(cost, next_p, (int) n_act, probe_r_cap, 0u) == 0);
        } else if (n_act == 64) {
            CHECK(r_cap == 256);
            CHECK(next_p == 192);
            probed_mask |= (1u << static_cast<unsigned>(ConcaveStepCostModel::empirical_bucket_index(next_p)));
            CHECK(empirical_next_adjacent_probe_r(cost, last_chosen_r, (int) n_act, probe_r_cap, probed_mask) == 0);
            cost.observe_step(next_p, 18.0 + 0.25 * (double) next_p, 4.0, false);
            CHECK(cost.fresh_distinct_count() == 2);
            CHECK(empirical_next_adjacent_probe_r(cost, next_p, (int) n_act, probe_r_cap, 0u) == 0);
        } else {
            CHECK(next_p == 0);
        }
    }
}

void test_batch_step_needs_keep_policy() {
    using strata::poly::batch_mtp_draft_attempted;
    using strata::poly::batch_step_needs_keep;

    // Compile-time full truth table for batch_step_needs_keep(batch_df2, guessing, draft_attempted).
    static_assert(!batch_step_needs_keep(false, false, false));
    static_assert(!batch_step_needs_keep(false, false, true));
    static_assert(!batch_step_needs_keep(false, true, false));
    static_assert(batch_step_needs_keep(false, true, true));
    static_assert(batch_step_needs_keep(true, false, false));
    static_assert(batch_step_needs_keep(true, false, true));
    static_assert(batch_step_needs_keep(true, true, false));
    static_assert(batch_step_needs_keep(true, true, true));

    // C >= 32 (e.g. 64x4K --batch-mtp): row_budget == 0 -> cap == 0 -> no draft attempted -> skip keep_step().
    CHECK(!batch_mtp_draft_attempted(/*chain_mtp_no_drafts=*/false, /*cap=*/0, /*draft_seqs_count=*/0u));
    CHECK(!batch_mtp_draft_attempted(/*chain_mtp_no_drafts=*/false, /*cap=*/0, /*draft_seqs_count=*/8u));
    CHECK(!batch_mtp_draft_attempted(/*chain_mtp_no_drafts=*/false, /*cap=*/-1, /*draft_seqs_count=*/8u));
    CHECK(!batch_step_needs_keep(/*batch_df2=*/false, /*guessing=*/true,
                                 batch_mtp_draft_attempted(false, 0, 0u)));

    // C < 32 (cap > 0), but every active slot is stopping / at max_new / at max_context / think_budget-blocked.
    CHECK(!batch_mtp_draft_attempted(/*chain_mtp_no_drafts=*/false, /*cap=*/8, /*draft_seqs_count=*/0u));
    CHECK(!batch_step_needs_keep(/*batch_df2=*/false, /*guessing=*/true,
                                 batch_mtp_draft_attempted(false, 8, 0u)));

    // C < 32 (cap > 0) with >= 1 eligible slot: draft_many() ran -> keep_step() MUST run even if all guesses
    // become -1 (e.g. grammar prunes every draft to -1, BatchMtpMode::kAuto skips, or 1-step draft_pos_ heal
    // after draining from C >= 32 to C < 32).
    const bool attempted_c24 = batch_mtp_draft_attempted(/*chain_mtp_no_drafts=*/false, /*cap=*/8, /*draft_seqs_count=*/8u);
    CHECK(attempted_c24);
    CHECK(batch_step_needs_keep(/*batch_df2=*/false, /*guessing=*/true, attempted_c24));

    // Metal batch-mtp-chain fallback (chain_mtp_no_drafts == true at C <= 16): draft_many_chain() already ran
    // on this step and produced 0 drafts -> keep_step() stays active so draft_pos_ heals without deadlocking.
    CHECK(batch_mtp_draft_attempted(/*chain_mtp_no_drafts=*/true, /*cap=*/0, /*draft_seqs_count=*/0u));
    CHECK(batch_mtp_draft_attempted(/*chain_mtp_no_drafts=*/true, /*cap=*/8, /*draft_seqs_count=*/0u));
    CHECK(batch_step_needs_keep(/*batch_df2=*/false, /*guessing=*/true,
                                batch_mtp_draft_attempted(true, 8, 0u)));

    // batch_df2 == true always settles via keep_step(); guessing == false never does.
    CHECK(batch_step_needs_keep(/*batch_df2=*/true, /*guessing=*/false, /*draft_attempted=*/false));
    CHECK(batch_step_needs_keep(/*batch_df2=*/true, /*guessing=*/true, /*draft_attempted=*/false));
    CHECK(!batch_step_needs_keep(/*batch_df2=*/false, /*guessing=*/false, /*draft_attempted=*/true));
    CHECK(!batch_step_needs_keep(/*batch_df2=*/false, /*guessing=*/false, /*draft_attempted=*/false));

    // Concurrency drain sequence: C=64 -> C=32 -> C=24 (1-step heal) -> C=24 (grammar prunes all) -> C=24 (final tok).
    struct StepCase {
        int cap;
        size_t draft_seqs_count;
        bool chain_no_drafts;
        bool expect_keep;
    };
    const StepCase seq[] = {
        {0, 0u, false, false},   // C=64: skip deadweight keep_step()
        {0, 0u, false, false},   // C=32: skip deadweight keep_step()
        {8, 8u, false, true},    // C=24 first step: draft_many() runs (all -1 from draft_pos_ gap), keep_step() heals
        {8, 8u, false, true},    // C=24 grammar prunes all drafts to -1: keep_step() preserves ahead_pos_/draft_pos_
        {8, 0u, false, false},   // C=24 all slots ending on this token: skip keep_step()
    };
    for (const auto& sc : seq) {
        const bool da = batch_mtp_draft_attempted(sc.chain_no_drafts, sc.cap, sc.draft_seqs_count);
        CHECK(batch_step_needs_keep(/*batch_df2=*/false, /*guessing=*/true, da) == sc.expect_keep);
    }
}

void test_cuda_batch_df2_wide_policy() {
    using strata::poly::cuda_batch_df2_wide_enabled;
    using strata::poly::cuda_batch_df2_wide_override;
    using strata::poly::cuda_batch_df2_wide_ro_rows;
    using strata::poly::cuda_batch_df2_wide_slots;
    using strata::poly::parse_cuda_batch_df2_wide_env;

    CHECK(parse_cuda_batch_df2_wide_env(nullptr) == 0);
    CHECK(parse_cuda_batch_df2_wide_env("") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("0") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("00") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("off") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("OFF") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("false") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("FALSE") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("no") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("NO") == 0);

    CHECK(parse_cuda_batch_df2_wide_env("1") == 16);
    CHECK(parse_cuda_batch_df2_wide_env("true") == 16);
    CHECK(parse_cuda_batch_df2_wide_env("TRUE") == 16);
    CHECK(parse_cuda_batch_df2_wide_env("on") == 16);
    CHECK(parse_cuda_batch_df2_wide_env("ON") == 16);
    CHECK(parse_cuda_batch_df2_wide_env("yes") == 16);
    CHECK(parse_cuda_batch_df2_wide_env("YES") == 16);

    CHECK(parse_cuda_batch_df2_wide_env("2") == 8);
    CHECK(parse_cuda_batch_df2_wide_env("8") == 8);
    CHECK(parse_cuda_batch_df2_wide_env("12") == 12);
    CHECK(parse_cuda_batch_df2_wide_env("16") == 16);
    CHECK(parse_cuda_batch_df2_wide_env("32") == 32);
    CHECK(parse_cuda_batch_df2_wide_env("64") == 64);
    CHECK(parse_cuda_batch_df2_wide_env("65") == 64);
    CHECK(parse_cuda_batch_df2_wide_env("128") == 64);

    CHECK(parse_cuda_batch_df2_wide_env("-1") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("+16") == 0);
    CHECK(parse_cuda_batch_df2_wide_env(" 16") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("16 ") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("16x") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("abc") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("999999999999999999") == 0);

    CHECK(cuda_batch_df2_wide_ro_rows(0) == 31);
    CHECK(cuda_batch_df2_wide_ro_rows(8) == 64);
    CHECK(cuda_batch_df2_wide_ro_rows(16) == 64);
    CHECK(cuda_batch_df2_wide_ro_rows(24) == 96);
    CHECK(cuda_batch_df2_wide_ro_rows(32) == 128);
    CHECK(cuda_batch_df2_wide_ro_rows(64) == 256);

    cuda_batch_df2_wide_override(0);
    CHECK(cuda_batch_df2_wide_slots() == 0);
    CHECK(!cuda_batch_df2_wide_enabled());

    cuda_batch_df2_wide_override(16);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    CHECK(cuda_batch_df2_wide_slots() == 16);
    CHECK(cuda_batch_df2_wide_enabled());
    cuda_batch_df2_wide_override(64);
    CHECK(cuda_batch_df2_wide_slots() == 64);
    cuda_batch_df2_wide_override(100);
    CHECK(cuda_batch_df2_wide_slots() == 64);
    cuda_batch_df2_wide_override(4);
    CHECK(cuda_batch_df2_wide_slots() == 8);
#else
    CHECK(cuda_batch_df2_wide_slots() == 0);
    CHECK(!cuda_batch_df2_wide_enabled());
#endif
    cuda_batch_df2_wide_override(-1);

    // Hardware-capability tier fallback: default baseline stays 0; verified resident batch tier publishes 16/32.
    strata::poly::cuda_detail::reset_active_cuda_tier_defaults();
    CHECK(cuda_batch_df2_wide_slots() == 0);
    CHECK(!cuda_batch_df2_wide_enabled());
    {
        strata::poly::cuda_detail::CudaTierDefaults td{};
        td.cuda_batch_df2_wide_slots = 16;
        strata::poly::cuda_detail::set_active_cuda_tier_defaults(td);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        CHECK(cuda_batch_df2_wide_slots() == 16);
        CHECK(cuda_batch_df2_wide_enabled());
        cuda_batch_df2_wide_override(0);
        CHECK(cuda_batch_df2_wide_slots() == 0);
        cuda_batch_df2_wide_override(-1);
        td.cuda_batch_df2_wide_slots = 32;
        strata::poly::cuda_detail::set_active_cuda_tier_defaults(td);
        CHECK(cuda_batch_df2_wide_slots() == 32);
        // Dynamic autotune kill-switch suppresses tier fallback to 0.
        strata::poly::cuda_detail::set_cuda_autotune_override_for_test(0);
        CHECK(cuda_batch_df2_wide_slots() == 0);
        CHECK(!cuda_batch_df2_wide_enabled());
        strata::poly::cuda_detail::set_cuda_autotune_override_for_test(-1);
        CHECK(cuda_batch_df2_wide_slots() == 32);
#else
        CHECK(cuda_batch_df2_wide_slots() == 0);
#endif
        strata::poly::cuda_detail::reset_active_cuda_tier_defaults();
        CHECK(cuda_batch_df2_wide_slots() == 0);
    }
}

void test_dense_vs_moe_cost_prior() {
    using strata::poly::ConcaveStepCostModel;

    // Default constructor / omitted prior_concave_ratio stays 100% byte-identical (0.15) for BOTH MoE and Dense!
    ConcaveStepCostModel moe(128, 8, 32, 64);
    CHECK(std::fabs(moe.params().c2 - ConcaveStepCostModel::kPriorConcaveRatio) < 1e-12);
    const double moe_r8_stage0 = moe.predict_ms(8);
    CHECK(std::fabs(moe_r8_stage0 - (1.0 + 0.15 * (moe.basis_phi(8) - 1.0))) < 1e-12);

    ConcaveStepCostModel dense_default(0, 0, 32, 64);
    CHECK(std::fabs(dense_default.params().c2 - ConcaveStepCostModel::kPriorConcaveRatio) < 1e-12);
    CHECK(std::fabs(dense_default.predict_ms(8) - (1.0 + 0.15 * 7.0)) < 1e-12);

    // Explicit opt-in prior (Muse apple10-64g+ !ultra) uses kPriorDenseRatio (0.025) across Stage 0 and Stage 1.
    ConcaveStepCostModel dense_opt(0, 0, 32, 64, ConcaveStepCostModel::kPriorDenseRatio);
    CHECK(std::fabs(dense_opt.params().c2 - ConcaveStepCostModel::kPriorDenseRatio) < 1e-12);
    CHECK(std::fabs(dense_opt.predict_ms(1) - 1.0) < 1e-12);
    CHECK(std::fabs(dense_opt.predict_ms(8) - (1.0 + 0.025 * 7.0)) < 1e-12);

    dense_opt.observe_step(/*R=*/8, /*verify_ms=*/20.0, /*draft_ms=*/2.0, /*exclude=*/false);
    CHECK(dense_opt.has_observations() && !dense_opt.has_fitted());
    const double expected_scale = 20.0 / (1.0 + 0.025 * 7.0);
    CHECK(std::fabs(dense_opt.params().c0 - expected_scale) < 1e-9);
    CHECK(std::fabs(dense_opt.params().c2 - 0.025 * expected_scale) < 1e-9);
    CHECK(std::fabs(dense_opt.predict_ms(8) - 20.0) < 1e-9);
}

void test_waterfill_bucket_31_vs_32() {
    using strata::poly::BatchBudgetAllocator;
    using strata::poly::BudgetPlan;
    using strata::poly::ConcaveStepCostModel;
    using strata::poly::LaneDraftInput;
    using strata::poly::MultiLaneDepthCalibrator;

    MultiLaneDepthCalibrator cal;
    BatchBudgetAllocator alloc;

    // 1) C=8, r_cap=64 (e.g. Qwen4 Ultra): buckets {16,24,31,48,64} vs {16,24,32,48,64}.
    //    With probs high through depth 3 (total_rows=32 -> 4/lane) and low past depth 3,
    //    31/32 beats both 24 and 48; default use_bucket_32=false MUST stay bit-identical at 31!
    {
        const float probs_d3[7] = {0.95f, 0.92f, 0.90f, 0.15f, 0.10f, 0.08f, 0.05f};
        LaneDraftInput lanes8[8];
        for (int i = 0; i < 8; ++i) {
            lanes8[i] = LaneDraftInput{probs_d3, 7, 128, 4096, 8, false};
        }
        ConcaveStepCostModel cost(0, 0, 64, 64, ConcaveStepCostModel::kPriorDenseRatio);
        const BudgetPlan p_off = alloc.allocate(lanes8, 8, /*r_cap=*/64, cost, cal,
                                                /*force_max=*/false, /*draft_ms_override=*/2.0,
                                                /*snap_shapes=*/true, /*waterfill_buckets=*/true,
                                                /*probe_force_max=*/false, /*clamp_draft_spike=*/false,
                                                /*use_bucket_32=*/false);
        CHECK(p_off.total_rows == 31);

        const BudgetPlan p_on = alloc.allocate(lanes8, 8, /*r_cap=*/64, cost, cal,
                                               /*force_max=*/false, /*draft_ms_override=*/2.0,
                                               /*snap_shapes=*/true, /*waterfill_buckets=*/true,
                                               /*probe_force_max=*/false, /*clamp_draft_spike=*/false,
                                               /*use_bucket_32=*/true);
        CHECK(p_on.total_rows == 32);
        for (int i = 0; i < 8; ++i) CHECK(p_on.win_counts[i] == 4);
    }

    // 2) C=4: r_cap==31 stays 31 (8,8,8,7) regardless of use_bucket_32; r_cap==64 + use_bucket_32=true -> 32 (8,8,8,8).
    {
        const float probs_hi[7] = {0.98f, 0.97f, 0.96f, 0.95f, 0.94f, 0.93f, 0.92f};
        LaneDraftInput lanes4[4];
        for (int i = 0; i < 4; ++i) {
            lanes4[i] = LaneDraftInput{probs_hi, 7, 128, 4096, 8, false};
        }
        for (bool use32 : {false, true}) {
            ConcaveStepCostModel cost(0, 0, 31, 64, ConcaveStepCostModel::kPriorDenseRatio);
            const BudgetPlan p = alloc.allocate(lanes4, 4, /*r_cap=*/31, cost, cal,
                                                /*force_max=*/false, /*draft_ms_override=*/2.0,
                                                /*snap_shapes=*/true, /*waterfill_buckets=*/true,
                                                /*probe_force_max=*/false, /*clamp_draft_spike=*/false,
                                                /*use_bucket_32=*/use32);
            CHECK(p.total_rows == 31);
            CHECK(p.win_counts[0] == 8 && p.win_counts[1] == 8 && p.win_counts[2] == 8 && p.win_counts[3] == 7);
        }
        ConcaveStepCostModel cost64(0, 0, 64, 64, ConcaveStepCostModel::kPriorDenseRatio);
        const BudgetPlan p = alloc.allocate(lanes4, 4, /*r_cap=*/64, cost64, cal,
                                            /*force_max=*/false, /*draft_ms_override=*/2.0,
                                            /*snap_shapes=*/true, /*waterfill_buckets=*/true,
                                            /*probe_force_max=*/false, /*clamp_draft_spike=*/false,
                                            /*use_bucket_32=*/true);
        CHECK(p.total_rows == 32);
        CHECK(p.win_counts[0] == 8 && p.win_counts[1] == 8 && p.win_counts[2] == 8 && p.win_counts[3] == 8);
    }
}

void test_muse_batch_df2_auto_w_policy() {
    using strata::poly::muse_batch_df2_auto_w_policy;

    // Explicit override always wins.
    CHECK(muse_batch_df2_auto_w_policy(4, 64, 4, /*is_ultra=*/false, /*q4k_wide_on=*/true) == 4);
    CHECK(muse_batch_df2_auto_w_policy(4, 64, 6, /*is_ultra=*/true, /*q4k_wide_on=*/true) == 6);
    // Non-Ultra Apple10 with Q4_K wide + max_r >= 32: C <= 4 unlocks W=7.
    for (int c : {1, 2, 3, 4}) {
        CHECK(muse_batch_df2_auto_w_policy(c, 64, 0, /*is_ultra=*/false, /*q4k_wide_on=*/true) == 7);
        CHECK(muse_batch_df2_auto_w_policy(c, 32, 0, /*is_ultra=*/false, /*q4k_wide_on=*/true) == 7);
        // Ultra, max_r < 32, or q4k_wide OFF stay byte-identical at W=5.
        CHECK(muse_batch_df2_auto_w_policy(c, 64, 0, /*is_ultra=*/true, /*q4k_wide_on=*/true) == 5);
        CHECK(muse_batch_df2_auto_w_policy(c, 24, 0, /*is_ultra=*/false, /*q4k_wide_on=*/true) == 5);
        CHECK(muse_batch_df2_auto_w_policy(c, 64, 0, /*is_ultra=*/false, /*q4k_wide_on=*/false) == 5);
    }
    // C in 5..8 -> 3; C >= 9 -> min(3, max(1, max_r/C - 1)).
    CHECK(muse_batch_df2_auto_w_policy(8, 64, 0, false, true) == 3);
    CHECK(muse_batch_df2_auto_w_policy(16, 64, 0, false, true) == 3);
    CHECK(muse_batch_df2_auto_w_policy(16, 48, 0, false, true) == 2);
}

}  // namespace

int main() {
    test_env_truthy();
    test_min_decode_seqs_truth_table();
    test_batch_mini_tree_can_try();
    test_single_lane_allocator_and_models();
    test_n_act_transitions_and_nd_tracker();
    test_empirical_mode_policy_and_transitions();
    test_batch_step_needs_keep_policy();
    test_cuda_batch_df2_wide_policy();
    test_dense_vs_moe_cost_prior();
    test_waterfill_bucket_31_vs_32();
    test_muse_batch_df2_auto_w_policy();
    if (g_fail != 0) {
        std::fprintf(stderr, "batch_df2_policy_test: FAILED (%d failures, %d passed)\n", g_fail, g_pass);
        return 1;
    }
    std::printf("batch_df2_policy_test: ALL PASSED (%d checks)\n", g_pass);
    return 0;
}
