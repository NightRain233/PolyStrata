#pragma once

// src/poly/batch_step_policy.hpp - Pure policy helpers for batch serve decode step/keep_step() gating.
//
// Zero engine or GPU dependencies so the decision logic can be unit-tested standalone across all backends.

#include <cstddef>

namespace strata::poly {

/// True when a batch MTP step attempted drafting for at least one active slot (either via draft_many_chain()
/// falling back with `chain_mtp_no_drafts == true`, or via draft_many() with `cap > 0 && draft_seqs_count > 0`).
///
/// False when no drafting was attempted at all:
/// - `cap <= 0` (e.g. C >= 32 where row_budget == 0, such as 64x4K --batch-mtp), or
/// - `draft_seqs_count == 0` (every active slot is stopping, at max_new/max_context, or blocked by think_budget).
///
/// Note on `chain_mtp_no_drafts == true` (Metal batch-mtp-chain fallback at C <= 16): draft_many_chain() already
/// ran on this step and produced 0 drafts (due to draft_pos_ < pos_, grammar pruning, or kAuto gating), so
/// treating it as attempted keeps keep_step() active to heal draft_pos_ cleanly on the next step.
inline constexpr bool batch_mtp_draft_attempted(bool chain_mtp_no_drafts, int cap,
                                                size_t draft_seqs_count) noexcept {
    return chain_mtp_no_drafts || (cap > 0 && draft_seqs_count > 0);
}

/// True when the batch decode step in main.cpp must pass non-null guesses to Engine::step() (or runs
/// Engine::step_windows()) and settle via Engine::keep_step().
///
/// Invariants:
/// - `batch_df2 == true`: always uses step_windows() + keep_step().
/// - `guessing == false`: pure AR step(seqs, feed, n), never calls keep_step().
/// - `guessing == true && draft_attempted == false` (e.g. C >= 32 where cap == 0, or all active slots
///   ineligible to draft): skip deadweight hn_ scatter and keep_step() by invoking the 3-arg AR overload
///   step(seqs, feed, n).
/// - `guessing == true && draft_attempted == true` (C < 32 and drafting was attempted): keep
///   step(..., guess.data()) + keep_step() even if all returned guesses are -1 (from a post-(C >= 32)
///   draft_pos_ < pos_ gap, grammar pruning, or BatchMtpMode::kAuto gating). That guarantees:
///   (a) automatic 1-step zero_draft_gap + hn_ healing when concurrency drains from C >= 32 to C < 32,
///   (b) zero deadlock after grammar all-pruned steps (where draft_many() already set ahead_pos_ == pos_),
///   (c) byte-identical BatchMtpMode::kAuto partial-cache gating and single-step re-probe behavior.
inline constexpr bool batch_step_needs_keep(bool batch_df2, bool guessing,
                                            bool draft_attempted) noexcept {
    return batch_df2 || (guessing && draft_attempted);
}

}  // namespace strata::poly
