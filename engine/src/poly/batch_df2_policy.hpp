#pragma once

// src/poly/batch_df2_policy.hpp - Pure policy helpers for batch DFlash2 step_windows() gating.
//
// Zero engine or GPU dependencies so the decision logic can be unit-tested standalone across all backends.

#include <cstddef>
#include <cstring>

namespace strata::poly {

/// Truthy parser for batch DFlash2 opt-in environment flags.
/// Matches main.cpp's boolean env convention: "1", "true", "TRUE", "on", "ON", "yes", "YES".
inline bool batch_df2_env_truthy(const char* v) noexcept {
    if (!v || !*v) return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 ||
           std::strcmp(v, "ON") == 0 || std::strcmp(v, "yes") == 0 ||
           std::strcmp(v, "YES") == 0;
}

/// Minimum active decode sequence count required to enter the unified batch DFlash2 step_windows() path.
///
/// Guarantees:
/// - Default OFF (allow_single_in_prefill == false): always returns 2 (byte-identical to baseline).
/// - No active prefill (prefill_seq < 0): always returns 2 (solo non-prefill path stays untouched).
/// - Prefill batch DFlash2 disabled (allow_in_prefill == false): always returns 2 (single flag never overrides).
/// - Active prefill with both opt-ins enabled: returns 1 so a single active decode slot uses linear DFlash2
///   speculative verify during chunked prefill pauses instead of falling back to 1-token decode.
inline size_t batch_df2_min_decode_seqs(int prefill_seq, bool allow_in_prefill,
                                        bool allow_single_in_prefill) noexcept {
    return (prefill_seq >= 0 && allow_in_prefill && allow_single_in_prefill) ? 1u : 2u;
}

/// Maximum combined rows supported by batch mini-tree verification.
inline constexpr int kBatchMiniTreeMaxRows = 24;

/// Whether batch mini-tree speculation can fit a full tree_m-node tree per active sequence
/// inside the mini-tree row budget (min(r_cap, 24)) without truncating trees into short linear
/// chains or starving high-concurrency linear batching (e.g. C=8/16 when r_cap > 24).
inline bool batch_mini_tree_can_try(bool tree_mode, int tree_m, size_t n_draft_seqs,
                                    size_t n_act, int r_cap) noexcept {
    if (!tree_mode || tree_m < 4 || tree_m > 6 || n_draft_seqs == 0 || n_act < 2 || n_act > 16) {
        return false;
    }
    const int tree_r_cap = (r_cap < kBatchMiniTreeMaxRows) ? r_cap : kBatchMiniTreeMaxRows;
    return tree_r_cap >= static_cast<int>(n_act) * tree_m;
}

}  // namespace strata::poly
