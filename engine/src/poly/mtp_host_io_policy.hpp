// Host-only policy helpers for greedy GPU argmax selection and dual-window async swap ranking.
#pragma once

#include <cstdint>

namespace strata::poly {

// Vocabularies at or above this threshold pay enough FP32 D2H bandwidth per verify step to prefer GPU argmax
// even when all routed experts are resident and token-at-a-time drafting is active.
inline constexpr int kCardPicksLargeVocabThreshold = 200000;

// Decide whether greedy decode should run GPU argmax (card_picks) instead of copying full FP32 logits to host.
// On non-Metal backends (CUDA/HIP/SYCL), partial-cache runs (!all_cached) and large-vocab models (>= 200k)
// unlock GPU argmax for token-at-a-time MTP drafting while preserving the host path for all-resident small-vocab
// token-at-a-time draft models. Metal UMA reads zero-copy host logits (wlogits_host_) and stays byte-identical
// to the baseline gate (!drafts || guesses_at_once || has_bitplane_picks).
inline constexpr bool should_use_card_picks_for_greedy(
    bool is_greedy, bool follow, bool reads_logits, bool drafts, bool guesses_at_once,
    bool has_bitplane_picks, bool all_cached, int n_vocab, bool is_metal) noexcept {
    const bool allow_mtp_card_picks =
        !is_metal && (!all_cached || n_vocab >= kCardPicksLargeVocabThreshold);
    return is_greedy && !follow && !reads_logits &&
           (!drafts || guesses_at_once || has_bitplane_picks || allow_mtp_card_picks);
}

// Up to two distinct speculative verify window lengths evaluated from the same pre-decay recent_ snapshot.
struct AsyncRankWindowPlan {
    int count = 0;
    int written[2] = {0, 0};
};

// Normalize primary and optional alternate predicted written counts into 0..2 deduplicated positive slots.
inline constexpr AsyncRankWindowPlan plan_async_rank_windows(
    int primary_written, int alt_written = 0) noexcept {
    AsyncRankWindowPlan plan{};
    if (primary_written > 0) {
        plan.written[plan.count++] = primary_written;
    }
    if (alt_written > 0 && (plan.count == 0 || alt_written != plan.written[0])) {
        plan.written[plan.count++] = alt_written;
    }
    return plan;
}

// Compute the two verify-window outcomes after draft step `draft_idx`:
//   - w_break: early stop after this draft step (written = draft_idx + 1)
//   - w_cont:  accepting this draft into the verify window (written = draft_idx + 2)
// Both clamped to [1, max(1, window_cap)] and deduplicated when equal.
inline constexpr AsyncRankWindowPlan draft_async_rank_windows(int draft_idx, int window_cap) noexcept {
    const int cap = window_cap > 1 ? window_cap : 1;
    const int raw_break = draft_idx + 1;
    const int raw_cont = draft_idx + 2;
    const int w_break = raw_break < 1 ? 1 : (raw_break > cap ? cap : raw_break);
    const int w_cont = raw_cont < 1 ? 1 : (raw_cont > cap ? cap : raw_cont);
    return plan_async_rank_windows(w_break, w_cont);
}

// Select the matching precomputed async-rank slot in [0, req_slots), or -1 on mismatch or insufficient n_free.
inline constexpr int select_async_rank_slot(
    uint64_t req_seq, int req_slots, const int req_written[2],
    int req_n_free, int req_n_trade,
    int written, int n_free, int n_trade) noexcept {
    if (req_seq == 0 || req_slots <= 0 || req_slots > 2 || req_written == nullptr ||
        written <= 0 || n_free <= 0 || n_free > req_n_free || req_n_trade != n_trade) {
        return -1;
    }
    for (int slot = 0; slot < req_slots; ++slot) {
        if (req_written[slot] == written) return slot;
    }
    return -1;
}

}  // namespace strata::poly
