// src/poly/batch_df2_policy_test.cpp - Standalone unit tests for batch DFlash2 single-in-prefill policy
// and single-lane (n_act=1) safety across BatchBudgetAllocator, BatchDraftCapTracker, and ConcaveStepCostModel.

#include "batch_budget.hpp"
#include "batch_df2_policy.hpp"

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

}  // namespace

int main() {
    test_env_truthy();
    test_min_decode_seqs_truth_table();
    test_single_lane_allocator_and_models();
    test_n_act_transitions_and_nd_tracker();
    if (g_fail != 0) {
        std::fprintf(stderr, "batch_df2_policy_test: FAILED (%d failures, %d passed)\n", g_fail, g_pass);
        return 1;
    }
    std::printf("batch_df2_policy_test: ALL PASSED (%d checks)\n", g_pass);
    return 0;
}
