// No GPU or model required: unit tests for card_picks greedy policy and dual-window async swap ranking.
#include "mtp_host_io_policy.hpp"

#include <cstdio>

using namespace strata::poly;

int main() {
    int bad = 0;
    const auto check = [&](bool ok, const char* why) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", why);
            ++bad;
        }
    };

    // 1. Hard disables: non-greedy (T > 0 / penalties), follow mode, or --top-probs (reads_logits).
    check(!should_use_card_picks_for_greedy(false, false, false, false, false, false, false, 248320, false),
          "non-greedy sampling disables card_picks");
    check(!should_use_card_picks_for_greedy(true, true, false, false, false, false, false, 248320, false),
          "follow mode disables card_picks");
    check(!should_use_card_picks_for_greedy(true, false, true, false, false, false, false, 248320, false),
          "reads_logits (--top-probs) disables card_picks");

    // 2. Non-drafting greedy decode always uses card_picks (both non-Metal and Metal).
    check(should_use_card_picks_for_greedy(true, false, false, false, false, false, true, 151936, false),
          "greedy non-drafting decode uses card_picks on non-Metal even when all_cached and small vocab");
    check(should_use_card_picks_for_greedy(true, false, false, false, false, false, true, 151936, true),
          "greedy non-drafting decode uses card_picks on Metal");

    // 3. Non-Metal token-at-a-time drafting (drafts=true, guesses_at_once=false, has_bitplane_picks=false):
    //    - all_cached + vocab < 200k stays OFF (byte-identical for all-resident smaller-vocab MTP models)
    //    - partial-cache (!all_cached) unlocks card_picks even for smaller vocab
    //    - vocab >= 200k unlocks card_picks even when all_cached
    check(!should_use_card_picks_for_greedy(true, false, false, true, false, false, true, 151936, false),
          "all_cached small-vocab (151936) token-at-a-time drafting keeps host logits path");
    check(!should_use_card_picks_for_greedy(true, false, false, true, false, false, true, 199999, false),
          "all_cached vocab 199999 stays below 200000 threshold");
    check(should_use_card_picks_for_greedy(true, false, false, true, false, false, true, 200000, false),
          "all_cached vocab == 200000 unlocks card_picks on non-Metal");
    check(should_use_card_picks_for_greedy(true, false, false, true, false, false, true, 248320, false),
          "all_cached large-vocab (248320) unlocks card_picks on non-Metal");
    check(should_use_card_picks_for_greedy(true, false, false, true, false, false, false, 151936, false),
          "partial-cache (!all_cached) unlocks card_picks for small vocab (151936) on non-Metal");
    check(should_use_card_picks_for_greedy(true, false, false, true, false, false, false, 248320, false),
          "partial-cache (!all_cached) unlocks card_picks for large vocab (248320) on non-Metal");

    // 4. Metal UMA preserves exact baseline gate for token-at-a-time drafting (byte-identical on all tiers).
    check(!should_use_card_picks_for_greedy(true, false, false, true, false, false, false, 151936, true),
          "Metal partial-cache small-vocab token-at-a-time drafting stays on UMA host logits");
    check(!should_use_card_picks_for_greedy(true, false, false, true, false, false, false, 248320, true),
          "Metal partial-cache large-vocab token-at-a-time drafting stays on UMA host logits");
    check(!should_use_card_picks_for_greedy(true, false, false, true, false, false, true, 200000, true),
          "Metal all_cached vocab == 200000 token-at-a-time drafting stays on UMA host logits");
    check(!should_use_card_picks_for_greedy(true, false, false, true, false, false, true, 248320, true),
          "Metal all_cached large-vocab (248320) token-at-a-time drafting stays on UMA host logits");

    // 5. Block-at-once drafting (guesses_at_once) and bit-plane LM head (has_bitplane_picks) always unlock.
    check(should_use_card_picks_for_greedy(true, false, false, true, true, false, true, 151936, false),
          "guesses_at_once unlocks card_picks for all_cached small vocab on non-Metal");
    check(should_use_card_picks_for_greedy(true, false, false, true, true, false, true, 151936, true),
          "guesses_at_once unlocks card_picks on Metal");
    check(should_use_card_picks_for_greedy(true, false, false, true, false, true, true, 151936, false),
          "has_bitplane_picks unlocks card_picks for all_cached small vocab on non-Metal");
    check(should_use_card_picks_for_greedy(true, false, false, true, false, true, true, 151936, true),
          "has_bitplane_picks unlocks card_picks on Metal");

    // 5. plan_async_rank_windows() and draft_async_rank_windows() normalization and deduplication.
    {
        const AsyncRankWindowPlan p = plan_async_rank_windows(2, 3);
        check(p.count == 2 && p.written[0] == 2 && p.written[1] == 3,
              "distinct (w_break=2, w_cont=3) produces two slots");
    }
    {
        const AsyncRankWindowPlan p = plan_async_rank_windows(4, 4);
        check(p.count == 1 && p.written[0] == 4 && p.written[1] == 0,
              "equal (w_break==w_cont) deduplicates to single slot");
    }
    {
        const AsyncRankWindowPlan p = plan_async_rank_windows(3, 0);
        check(p.count == 1 && p.written[0] == 3 && p.written[1] == 0,
              "alt_written==0 keeps backwards-compatible single-slot plan");
    }
    {
        const AsyncRankWindowPlan p = plan_async_rank_windows(0, 0);
        check(p.count == 0, "non-positive window counts produce empty plan");
    }
    {
        const AsyncRankWindowPlan p0 = draft_async_rank_windows(0, 8);
        check(p0.count == 2 && p0.written[0] == 1 && p0.written[1] == 2,
              "draft_idx=0, window=8 plans (1, 2)");
        const AsyncRankWindowPlan p6 = draft_async_rank_windows(6, 8);
        check(p6.count == 2 && p6.written[0] == 7 && p6.written[1] == 8,
              "draft_idx=6, window=8 plans (7, 8)");
        const AsyncRankWindowPlan p7 = draft_async_rank_windows(7, 8);
        check(p7.count == 1 && p7.written[0] == 8,
              "draft_idx=7, window=8 clamps and deduplicates to single slot (8)");
        const AsyncRankWindowPlan p_win1 = draft_async_rank_windows(0, 1);
        check(p_win1.count == 1 && p_win1.written[0] == 1,
              "window=1 deduplicates to single slot (1)");
    }

    // 6. select_async_rank_slot() matching and rejection rules.
    {
        const AsyncRankWindowPlan dual = plan_async_rank_windows(2, 3);
        check(select_async_rank_slot(1, dual.count, dual.written, 4, 2, 2, 4, 2) == 0,
              "w_break matches slot 0");
        check(select_async_rank_slot(1, dual.count, dual.written, 4, 2, 3, 2, 2) == 1,
              "w_cont matches slot 1 when n_free <= req_n_free");
        check(select_async_rank_slot(1, dual.count, dual.written, 4, 2, 4, 2, 2) == -1,
              "unmatched written returns -1");
        check(select_async_rank_slot(1, dual.count, dual.written, 4, 2, 2, 5, 2) == -1,
              "n_free > req_n_free rejected");
        check(select_async_rank_slot(1, dual.count, dual.written, 4, 2, 2, 0, 2) == -1,
              "n_free <= 0 rejected");
        check(select_async_rank_slot(0, dual.count, dual.written, 4, 2, 2, 2, 2) == -1,
              "req_seq == 0 rejected");
        check(select_async_rank_slot(1, dual.count, dual.written, 4, 2, 2, 2, 3) == -1,
              "n_trade mismatch rejected");
        check(select_async_rank_slot(1, dual.count, dual.written, 4, 2, 0, 2, 2) == -1,
              "written <= 0 rejected");
    }
    {
        // Deduplicated single-slot case (w_break == w_cont == 8): slot 1 must never match.
        const AsyncRankWindowPlan single = plan_async_rank_windows(8, 8);
        check(single.count == 1, "single deduplicated slot count is 1");
        check(select_async_rank_slot(5, single.count, single.written, 4, 1, 8, 4, 1) == 0,
              "single deduplicated slot matches slot 0");
        check(select_async_rank_slot(5, single.count, single.written, 4, 1, 0, 4, 1) == -1,
              "unused slot 1 value (0) never matches");
        check(select_async_rank_slot(5, single.count, single.written, 4, 1, 7, 4, 1) == -1,
              "unmatched written rejected on single slot");
    }

    std::printf("poly_mtp_host_io_policy_test: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
