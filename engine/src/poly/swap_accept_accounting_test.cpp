// src/poly/swap_accept_accounting_test.cpp - pure CPU unit tests for DraftPrefillScale,
// accepted-only speculative window pick filtering, and follow()/draft() decay token accounting.
#include "swap_accept_accounting.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL swap_accept_accounting_test.cpp:%d: %s\n", line, expr);
        ++g_fail;
    }
}

#define CHECK(x) check((x), #x, __LINE__)

bool approx(double a, double b, double tol = 1e-6) {
    return std::fabs(a - b) <= tol * (1.0 + std::max(std::fabs(a), std::fabs(b)));
}

using namespace strata::poly;

void test_draft_prefill_scale_profiled_64k() {
    // 40 trunk layers x 256 experts = 10,240 trunk experts; 1 draft layer x 256 experts.
    // Profile has non-uniform expert weights (10..265 per expert, mean = 137.5).
    // 64K prefill adds ~2048 picks/expert to trunk use_ and recent_ and prompt_use_, 0 to draft.
    constexpr int kTrunkLayers = 40;
    constexpr int kExperts = 256;
    std::vector<double> draft_prior(kExperts);
    double draft_prior_sum = 0.0;
    for (int e = 0; e < kExperts; ++e) {
        draft_prior[e] = 10.0 + static_cast<double>(e);
        draft_prior_sum += draft_prior[e];
    }
    const double mean_prior = draft_prior_sum / static_cast<double>(kExperts);

    DraftPrefillInputs in{};
    in.has_prior = true;
    in.trunk_count = static_cast<int64_t>(kTrunkLayers) * kExperts;
    in.draft_count = kExperts;
    in.trunk_prior_sum = mean_prior * static_cast<double>(in.trunk_count);
    in.trunk_use_sum = 2048.0 * static_cast<double>(in.trunk_count);
    in.trunk_recent_sum = 2048.0 * static_cast<double>(in.trunk_count);
    in.trunk_prompt_use_sum = 2048.0 * static_cast<double>(in.trunk_count);
    in.draft_prior_sum = draft_prior_sum;
    in.draft_use_sum = 0.0;
    in.draft_recent_sum = 0.0;

    const DraftPrefillScale sc = compute_draft_prefill_scale(in);
    CHECK(sc.active);
    CHECK(sc.use_prior_weight);
    const double expected_scale = (mean_prior + 2048.0) / mean_prior;
    CHECK(approx(sc.use_scale, expected_scale, 1e-9));
    CHECK(approx(sc.mean_draft_prior, mean_prior, 1e-9));

    // Verify mean aligned prior+use, recent, and prompt_use match trunk means exactly,
    // and strict per-expert ordering inside the draft layer is preserved.
    double aligned_pu_sum = 0.0;
    double aligned_rec_sum = 0.0;
    double aligned_prompt_sum = 0.0;
    double prev_pu = -1.0;
    double prev_rec = -1.0;
    for (int e = 0; e < kExperts; ++e) {
        const double pu = sc.aligned_prior_plus_use(draft_prior[e], 0.0);
        const double rec = sc.recent_add(draft_prior[e]);
        const double pru = sc.prompt_use_add(draft_prior[e]);
        CHECK(pu > prev_pu);
        CHECK(rec > prev_rec);
        prev_pu = pu;
        prev_rec = rec;
        aligned_pu_sum += pu;
        aligned_rec_sum += rec;
        aligned_prompt_sum += pru;
    }
    CHECK(approx(aligned_pu_sum / kExperts, mean_prior + 2048.0, 1e-9));
    CHECK(approx(aligned_rec_sum / kExperts, 2048.0, 1e-9));
    CHECK(approx(aligned_prompt_sum / kExperts, 2048.0, 1e-9));

    // Verify apply_to_held() and grow_used() helpers match direct formulas identically.
    {
        float rec = 0.0f;
        int64_t pr = static_cast<int64_t>(draft_prior[100]);
        sc.apply_to_held(draft_prior[100], 0.0, /*has_recent=*/true, rec, pr);
        CHECK(pr == static_cast<int64_t>(std::llround(sc.aligned_prior_plus_use(draft_prior[100], 0.0))));
        CHECK(approx(rec, sc.recent_add(draft_prior[100]), 1e-4));

        float rec_no_recent = 3.0f;
        int64_t pr_no_recent = 0;
        sc.apply_to_held(draft_prior[100], 0.0, /*has_recent=*/false, rec_no_recent, pr_no_recent);
        CHECK(approx(rec_no_recent, 3.0f));
        CHECK(pr_no_recent == pr);

        const double g_loan = sc.grow_used(/*align=*/true, draft_prior[100], 0.0, /*add_prompt=*/true, 0.0,
                                           /*add_recent=*/true, 0.0);
        const double expected_loan = sc.aligned_prior_plus_use(draft_prior[100], 0.0) +
                                     10.0 * sc.prompt_use_add(draft_prior[100]) + sc.recent_add(draft_prior[100]);
        CHECK(approx(g_loan, expected_loan, 1e-9));

        const double g_unaligned = sc.grow_used(/*align=*/false, draft_prior[100], 5.0, /*add_prompt=*/true, 2.0,
                                                /*add_recent=*/true, 3.0);
        CHECK(approx(g_unaligned, draft_prior[100] + 5.0 + 10.0 * 2.0 + 3.0, 1e-9));
    }

    // Simulate a tight 27% VRAM budget (e.g., 8 GB VRAM) where trunk and draft share the exact
    // same per-expert distribution: balanced retention should keep ~27% of draft experts
    // (neither evicted to 0% nor over-boosted to 100%).
    struct Cand {
        bool is_draft;
        double rec;
        double pu;
    };
    std::vector<Cand> all;
    all.reserve(static_cast<size_t>(in.trunk_count + in.draft_count));
    for (int il = 0; il < kTrunkLayers; ++il) {
        for (int e = 0; e < kExperts; ++e) {
            const double w = draft_prior[e] / mean_prior;
            all.push_back({false, 2048.0 * w, draft_prior[e] + 2048.0 * w});
        }
    }
    for (int e = 0; e < kExperts; ++e) {
        all.push_back({true, sc.recent_add(draft_prior[e]), sc.aligned_prior_plus_use(draft_prior[e], 0.0)});
    }
    std::stable_sort(all.begin(), all.end(), [](const Cand& a, const Cand& b) {
        return a.rec != b.rec ? a.rec > b.rec : a.pu > b.pu;
    });
    const size_t keep_total = (all.size() * 27) / 100;
    int kept_draft = 0;
    for (size_t i = 0; i < keep_total; ++i) {
        if (all[i].is_draft) ++kept_draft;
    }
    const double draft_share = static_cast<double>(kept_draft) / static_cast<double>(kExperts);
    CHECK(draft_share >= 0.24 && draft_share <= 0.30);
}

void test_draft_prefill_scale_steady_state_noop() {
    DraftPrefillInputs in{};
    in.has_prior = true;
    in.trunk_count = 40 * 256;
    in.draft_count = 256;
    in.trunk_prior_sum = 100.0 * static_cast<double>(in.trunk_count);
    in.draft_prior_sum = 100.0 * static_cast<double>(in.draft_count);
    // Steady-state decode: draft layer executes at least as often per expert as trunk layers.
    in.trunk_use_sum = 50.0 * static_cast<double>(in.trunk_count);
    in.draft_use_sum = 60.0 * static_cast<double>(in.draft_count);
    in.trunk_recent_sum = 12.0 * static_cast<double>(in.trunk_count);
    in.draft_recent_sum = 15.0 * static_cast<double>(in.draft_count);
    in.trunk_prompt_use_sum = 0.0;

    const DraftPrefillScale sc = compute_draft_prefill_scale(in);
    CHECK(!sc.active);
    CHECK(approx(sc.use_scale, 1.0));
    CHECK(approx(sc.recent_add(100.0), 0.0));
    CHECK(approx(sc.prompt_use_add(100.0), 0.0));
    CHECK(approx(sc.aligned_prior_plus_use(100.0, 60.0), 160.0));

    // Exact equality is also a no-op.
    in.draft_use_sum = 50.0 * static_cast<double>(in.draft_count);
    in.draft_recent_sum = 12.0 * static_cast<double>(in.draft_count);
    const DraftPrefillScale eq = compute_draft_prefill_scale(in);
    CHECK(!eq.active);
    CHECK(approx(eq.use_scale, 1.0));
    CHECK(approx(eq.recent_add(100.0), 0.0));
    CHECK(approx(eq.prompt_use_add(100.0), 0.0));
}

void test_draft_prefill_scale_partial_recovery_and_clamp() {
    DraftPrefillInputs in{};
    in.has_prior = true;
    in.trunk_count = 1000;
    in.draft_count = 100;
    in.trunk_prior_sum = 1000.0;    // mean 1
    in.draft_prior_sum = 100.0;     // mean 1
    in.trunk_use_sum = 9000.0;      // ratio = 10
    in.draft_use_sum = 100.0;       // ratio = 2 -> scale = 5
    in.trunk_recent_sum = 5000.0;   // mean 5
    in.draft_recent_sum = 200.0;    // mean 2 -> delta = 3
    in.trunk_prompt_use_sum = 4000.0;

    const DraftPrefillScale sc = compute_draft_prefill_scale(in);
    CHECK(sc.active);
    CHECK(approx(sc.use_scale, 5.0));
    CHECK(approx(sc.recent_add(1.0), 3.0));
    CHECK(approx(sc.prompt_use_add(1.0), 4.0));
    CHECK(approx(sc.aligned_prior_plus_use(1.0, 1.0), 10.0));

    // Extreme ratio clamps use_scale at 1000.0.
    in.trunk_use_sum = 1e9;
    in.draft_use_sum = 0.0;
    const DraftPrefillScale clamped = compute_draft_prefill_scale(in);
    CHECK(clamped.active);
    CHECK(approx(clamped.use_scale, 1000.0));
}

void test_draft_prefill_scale_unprofiled() {
    DraftPrefillInputs in{};
    in.has_prior = false;
    in.trunk_count = 40 * 256;
    in.draft_count = 256;
    in.trunk_use_sum = 2048.0 * static_cast<double>(in.trunk_count);
    in.trunk_recent_sum = 1024.0 * static_cast<double>(in.trunk_count);
    in.trunk_prompt_use_sum = 512.0 * static_cast<double>(in.trunk_count);
    in.draft_use_sum = 0.0;
    in.draft_recent_sum = 0.0;

    const DraftPrefillScale sc = compute_draft_prefill_scale(in);
    CHECK(sc.active);
    CHECK(!sc.use_prior_weight);
    CHECK(approx(sc.use_scale, 1.0));
    CHECK(approx(sc.aligned_prior_plus_use(0.0, 0.0), 2048.0));
    CHECK(approx(sc.recent_add(0.0), 1024.0));
    CHECK(approx(sc.prompt_use_add(0.0), 512.0));

    // Turn 2 multi-turn unprofiled 64K prefill after Turn 1 decoded tokens:
    // draft has nonzero Turn 1 decode counts (mean use=5, mean recent=2), then Turn 2 prefill
    // adds 2048 to trunk (mean use=2053, mean recent=2050, mean prompt_use=2048).
    {
        DraftPrefillInputs t2{};
        t2.has_prior = false;
        t2.trunk_count = 40 * 256;
        t2.draft_count = 256;
        t2.trunk_use_sum = 2053.0 * static_cast<double>(t2.trunk_count);
        t2.trunk_recent_sum = 2050.0 * static_cast<double>(t2.trunk_count);
        t2.trunk_prompt_use_sum = 2048.0 * static_cast<double>(t2.trunk_count);
        t2.draft_use_sum = 5.0 * static_cast<double>(t2.draft_count);
        t2.draft_recent_sum = 2.0 * static_cast<double>(t2.draft_count);

        const DraftPrefillScale sc2 = compute_draft_prefill_scale(t2);
        CHECK(sc2.active);
        CHECK(!sc2.use_prior_weight);
        CHECK(approx(sc2.use_scale, 1.0));
        CHECK(approx(sc2.aligned_prior_plus_use(0.0, 5.0), 2053.0));
        CHECK(approx(2.0 + sc2.recent_add(0.0), 2050.0));
        CHECK(approx(sc2.prompt_use_add(0.0), 2048.0));
        // Turn 1 hot draft expert (use=20) remains strictly hotter than cold draft expert (use=0).
        CHECK(sc2.aligned_prior_plus_use(0.0, 20.0) > sc2.aligned_prior_plus_use(0.0, 0.0));
    }

    // Unprofiled steady-state decode (draft >= trunk): exact no-op.
    {
        DraftPrefillInputs steady{};
        steady.has_prior = false;
        steady.trunk_count = 40 * 256;
        steady.draft_count = 256;
        steady.trunk_use_sum = 50.0 * static_cast<double>(steady.trunk_count);
        steady.trunk_recent_sum = 10.0 * static_cast<double>(steady.trunk_count);
        steady.draft_use_sum = 55.0 * static_cast<double>(steady.draft_count);
        steady.draft_recent_sum = 12.0 * static_cast<double>(steady.draft_count);

        const DraftPrefillScale after = compute_draft_prefill_scale(steady);
        CHECK(!after.active);
        CHECK(approx(after.aligned_prior_plus_use(0.0, 55.0), 55.0));
        CHECK(approx(after.recent_add(0.0), 0.0));
        CHECK(approx(after.prompt_use_add(0.0), 0.0));
    }
}

void test_draft_prefill_scale_degenerate() {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // Zero counts -> safe no-op.
    {
        DraftPrefillInputs in{};
        in.has_prior = true;
        in.trunk_count = 0;
        in.draft_count = 256;
        in.trunk_use_sum = 1000.0;
        const DraftPrefillScale sc = compute_draft_prefill_scale(in);
        CHECK(!sc.active);
        CHECK(std::isfinite(sc.use_scale) && approx(sc.use_scale, 1.0));
    }
    {
        DraftPrefillInputs in{};
        in.has_prior = true;
        in.trunk_count = 256;
        in.draft_count = 0;
        in.trunk_use_sum = 1000.0;
        const DraftPrefillScale sc = compute_draft_prefill_scale(in);
        CHECK(!sc.active);
        CHECK(std::isfinite(sc.use_scale) && approx(sc.use_scale, 1.0));
    }
    // Zero trunk_prior_sum with has_prior=true and zero draft activity -> falls back to unprofiled neutral alignment.
    {
        DraftPrefillInputs in{};
        in.has_prior = true;
        in.trunk_count = 256;
        in.draft_count = 256;
        in.trunk_prior_sum = 0.0;
        in.draft_prior_sum = 100.0;
        in.trunk_use_sum = 256.0 * 100.0;
        const DraftPrefillScale sc = compute_draft_prefill_scale(in);
        CHECK(sc.active);
        CHECK(std::isfinite(sc.aligned_prior_plus_use(0.0, 0.0)));
        CHECK(approx(sc.aligned_prior_plus_use(0.0, 0.0), 100.0));
    }
    // NaN / Inf / negative inputs -> no NaN or Inf outputs.
    {
        DraftPrefillInputs in{};
        in.has_prior = true;
        in.trunk_count = 256;
        in.draft_count = 256;
        in.trunk_prior_sum = qnan;
        in.trunk_use_sum = inf;
        in.trunk_recent_sum = -50.0;
        in.draft_prior_sum = -10.0;
        in.draft_use_sum = qnan;
        in.draft_recent_sum = inf;
        const DraftPrefillScale sc = compute_draft_prefill_scale(in);
        CHECK(!sc.active);
        CHECK(std::isfinite(sc.use_scale));
        CHECK(std::isfinite(sc.aligned_prior_plus_use(qnan, inf)));
        CHECK(std::isfinite(sc.recent_add(qnan)));
        CHECK(std::isfinite(sc.prompt_use_add(inf)));
    }
}

void test_win_keep_rows_linear_and_tree() {
    // Linear n=2 out of t=8 accepts ONLY rows {0, 1}, rejects {2..7}.
    const WinKeepRows lin = build_win_keep_rows(/*n=*/2, /*tree_verify=*/false, nullptr);
    CHECK(lin.n == 2);
    CHECK(win_keep_contains_row(lin, 0));
    CHECK(win_keep_contains_row(lin, 1));
    for (int r = 2; r < 8; ++r) CHECK(!win_keep_contains_row(lin, r));
    CHECK(!win_keep_contains_row(lin, -1));
    CHECK(!win_keep_contains_row(lin, 16));

    // Tree8/Tree16 verify path={0, 3, 5} accepts ONLY {0, 3, 5}.
    const int8_t path[3] = {0, 3, 5};
    const WinKeepRows tree = build_win_keep_rows(/*n=*/3, /*tree_verify=*/true, path);
    CHECK(tree.n == 3);
    for (int r = 0; r < 16; ++r) {
        const bool expected = (r == 0 || r == 3 || r == 5);
        CHECK(win_keep_contains_row(tree, r) == expected);
    }

    // Tree verify with null path falls back to linear 0..n-1.
    const WinKeepRows fallback = build_win_keep_rows(/*n=*/4, /*tree_verify=*/true, nullptr);
    CHECK(fallback.n == 4);
    for (int r = 0; r < 8; ++r) CHECK(win_keep_contains_row(fallback, r) == (r < 4));

    // Clamping edge cases: n <= 0 and n > kWinKeepMaxRows.
    const WinKeepRows zero = build_win_keep_rows(0, false, nullptr);
    CHECK(zero.n == 0);
    CHECK(!win_keep_contains_row(zero, 0));

    const WinKeepRows neg = build_win_keep_rows(-3, false, nullptr);
    CHECK(neg.n == 0);

    const WinKeepRows big = build_win_keep_rows(24, false, nullptr);
    CHECK(big.n == kWinKeepMaxRows);
    CHECK(win_keep_contains_row(big, 0));
    CHECK(win_keep_contains_row(big, 15));
    CHECK(!win_keep_contains_row(big, 16));
}

void test_follow_decay_and_draft_pred_written() {
    constexpr int kStageMin = 32;
    // Prefill -> always 0.
    CHECK(compute_follow_decay_tokens(false, 32, kStageMin, 0) == 0);
    CHECK(compute_follow_decay_tokens(false, 512, kStageMin, 4) == 0);
    CHECK(compute_follow_decay_tokens(true, 64, kStageMin, 3) == 0);
    CHECK(compute_follow_decay_tokens(false, 0, kStageMin, 2) == 0);

    // Non-windowed eval(1) -> 1 (ignores stale last_kept_tokens).
    CHECK(compute_follow_decay_tokens(false, 1, kStageMin, 0) == 1);
    CHECK(compute_follow_decay_tokens(false, 1, kStageMin, 5) == 1);

    // Windowed speculative decode: uses last_kept_tokens when > 0, else run_n.
    CHECK(compute_follow_decay_tokens(true, 8, kStageMin, 2) == 2);
    CHECK(compute_follow_decay_tokens(true, 8, kStageMin, 1) == 1);
    CHECK(compute_follow_decay_tokens(true, 16, kStageMin, 3) == 3);
    CHECK(compute_follow_decay_tokens(true, 8, kStageMin, 0) == 8);

    // Draft async-rank prediction matches follow(follow_written) whenever last_kept_tokens > 0.
    CHECK(compute_draft_pred_written(/*i=*/0, /*opt_window=*/8, /*last_kept=*/2) == 2);
    CHECK(compute_draft_pred_written(/*i=*/4, /*opt_window=*/8, /*last_kept=*/2) == 2);
    CHECK(compute_draft_pred_written(/*i=*/0, /*opt_window=*/8, /*last_kept=*/0) == 2);
    CHECK(compute_draft_pred_written(/*i=*/6, /*opt_window=*/8, /*last_kept=*/0) == 8);
    CHECK(compute_draft_pred_written(/*i=*/7, /*opt_window=*/8, /*last_kept=*/0) == 8);
}

void test_keep_draft_end_read_window_follow_lifecycle() {
    // Models the exact speculative decode loop:
    //   keep(n=2) -> draft(i=0..6) -> window(t=8) { end_read(); run(t=8) -> follow(); }
    // end_read() runs on every window() and MUST NOT clear last_kept_tokens_;
    // run() consumes/clears last_kept_tokens_ after computing follow_written (except on keep replay).
    constexpr int kOptWindow = 8;
    constexpr int kStageMin = 32;
    int last_kept_tokens = 0;

    // 1. keep(n=2) commits 2 accepted tokens.
    last_kept_tokens = 2;

    // 2. draft(i=0..6) predicts written tokens for kick_async_rank().
    int async_rank_req_written = 0;
    for (int i = 0; i < 7; ++i) {
        async_rank_req_written = compute_draft_pred_written(i, kOptWindow, last_kept_tokens);
        CHECK(async_rank_req_written == 2);
    }

    // 3. window(t=8) invokes end_read() first: last_kept_tokens MUST survive end_read().
    CHECK(last_kept_tokens == 2);

    // 4. window(t=8) invokes run(t=8) with windowed=true: follow_written matches async_rank_req_written.
    const int follow_written = compute_follow_decay_tokens(/*windowed=*/true, /*run_n=*/8, kStageMin, last_kept_tokens);
    CHECK(follow_written == 2);
    CHECK(follow_written == async_rank_req_written);
    // run() clears last_kept_tokens (!keep_replaying_).
    last_kept_tokens = 0;

    // 5. Next turn prefill read() calls run(n=512): returns 0 and clears any stale last_kept_tokens.
    last_kept_tokens = 3;
    const int prefill_written =
        compute_follow_decay_tokens(/*windowed=*/false, /*run_n=*/512, kStageMin, last_kept_tokens);
    CHECK(prefill_written == 0);
    last_kept_tokens = 0;

    // 6. First window after prefill (before any keep()): last_kept_tokens == 0 -> uses run_n.
    const int first_win_written =
        compute_follow_decay_tokens(/*windowed=*/true, /*run_n=*/8, kStageMin, last_kept_tokens);
    CHECK(first_win_written == 8);
}

void test_host_pick_replay_filtering_simulation() {
    // Simulate 2 MoE layers, 16 experts, window t=8, 2 experts per row:
    // row r selects experts {r, r + 8}.
    constexpr int kLayers = 2;
    constexpr int kExperts = 16;
    std::vector<WinHostPick> picks;
    for (int il = 0; il < kLayers; ++il) {
        for (int row = 0; row < 8; ++row) {
            picks.push_back({il, row, row});
            picks.push_back({il, row, row + 8});
        }
    }

    // Tree verify commits path {0, 3, 5}: ONLY experts {0, 8, 3, 11, 5, 13} in each layer should count.
    const int8_t path[3] = {0, 3, 5};
    const WinKeepRows kr = build_win_keep_rows(3, true, path);
    std::vector<int64_t> use(kLayers * kExperts, 0);
    std::vector<float> recent(kLayers * kExperts, 0.f);
    for (const WinHostPick& p : picks) {
        if (!win_keep_contains_row(kr, p.row)) continue;
        const size_t idx = static_cast<size_t>(p.il) * kExperts + static_cast<size_t>(p.e);
        ++use[idx];
        recent[idx] += 1.f;
    }
    for (int il = 0; il < kLayers; ++il) {
        for (int e = 0; e < kExperts; ++e) {
            const int row = e % 8;
            const bool accepted = (row == 0 || row == 3 || row == 5);
            const size_t idx = static_cast<size_t>(il) * kExperts + static_cast<size_t>(e);
            CHECK(use[idx] == (accepted ? 1 : 0));
            CHECK(approx(recent[idx], accepted ? 1.0 : 0.0));
        }
    }
}

}  // namespace

int main() {
    test_draft_prefill_scale_profiled_64k();
    test_draft_prefill_scale_steady_state_noop();
    test_draft_prefill_scale_partial_recovery_and_clamp();
    test_draft_prefill_scale_unprofiled();
    test_draft_prefill_scale_degenerate();
    test_win_keep_rows_linear_and_tree();
    test_follow_decay_and_draft_pred_written();
    test_keep_draft_end_read_window_follow_lifecycle();
    test_host_pick_replay_filtering_simulation();
    if (g_fail != 0) {
        std::fprintf(stderr, "swap_accept_accounting_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("swap_accept_accounting_test: ALL PASSED\n");
    return 0;
}
