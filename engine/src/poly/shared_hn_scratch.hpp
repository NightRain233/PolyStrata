// src/poly/shared_hn_scratch.hpp - opt-in shared draft hn_ tail scratch sizing and routing
// (STRATA_POLY_SHARED_HN_SCRATCH=1).
#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace strata::poly {

inline constexpr int kPerSeqHnMinRows = 16;

/// Compute the per-sequence `hn_` tail row capacity (beyond row 0 stored inside `state_dev_n_`).
/// - Default (`!shared_hn_scratch || !draft`): returns `rows` (byte-identical baseline allocation).
/// - Opt-in (`shared_hn_scratch && draft`): shrinks per-sequence tail to
///   `min(rows, max({window, tree16_cap, dmtp_max_rows, batch_mtp_max_rows, kPerSeqHnMinRows}))`
///   so batched `step()`/`keep_step()`/`window()`/DMTP/Tree16 keep the exact per-sequence `hn_` layout
///   while a single engine-global `hn_read_buf_` (`(1 + rows) * dh`) handles single-sequence writes
///   with `n > per_seq_hn_rows`.
inline constexpr int compute_per_seq_hn_rows(bool shared_hn_scratch, bool draft, int rows, int window,
                                             int tree16_cap, int dmtp_max_rows = 8,
                                             int batch_mtp_max_rows = 4) noexcept {
    if (!shared_hn_scratch || !draft || rows <= 0) return rows;
    int need = kPerSeqHnMinRows;
    if (window > need) need = window;
    if (tree16_cap > need) need = tree16_cap;
    if (dmtp_max_rows > need) need = dmtp_max_rows;
    if (batch_mtp_max_rows > need) need = batch_mtp_max_rows;
    return std::min(rows, need);
}

/// Resolve the destination tail pointer (`base + dh`) for writing `n` draft hidden-state rows for
/// `bound_seq`, updating `shared_seq` to track whether `bound_seq`'s uncommitted tail currently lives
/// in `hn_read_buf`.
inline float* resolve_hn_write_tail(float* hn, float* hn_read_buf, size_t dh, int rows, int per_seq_hn_rows,
                                    int bound_seq, int& shared_seq, int n) {
    if (n < 0) throw std::logic_error("hn_write_tail: negative row count");
    if (hn_read_buf != nullptr && n > per_seq_hn_rows) {
        if (n > rows) throw std::logic_error("hn_write_tail: n exceeds rows_");
        shared_seq = bound_seq;
        return hn_read_buf + dh;
    }
    if (shared_seq == bound_seq) shared_seq = -1;
    return hn + dh;
}

/// Resolved read base (`base[0..n]`) for `draft_rows()`.
struct HnReadBase {
    float* base = nullptr;            ///< `hn_read_buf` (shared) or `hn` (per-seq)
    bool copy_row0_to_shared = false; ///< true iff row 0 must be copied `hn -> hn_read_buf` before draft_input()
};

/// Consume `bound_seq`'s uncommitted draft hidden-state tail for `draft_rows(tokens, first, n)`.
/// - When `shared_seq == bound_seq && hn_read_buf != nullptr`: consumes `hn_read_buf` (clearing
///   `shared_seq = -1`) and sets `copy_row0_to_shared` iff row 0 is needed by `draft_input()`.
/// - Otherwise: fails closed if `hn_read_buf != nullptr && n > per_seq_hn_rows`, else returns `hn`.
inline HnReadBase resolve_consume_hn_read_base(float* hn, float* hn_read_buf, int per_seq_hn_rows, int bound_seq,
                                               int& shared_seq, bool draft_pos_ge_pos, bool has_block_layer,
                                               int first, int n) {
    if (shared_seq == bound_seq && hn_read_buf != nullptr) {
        shared_seq = -1;
        const bool need_row0 = draft_pos_ge_pos && has_block_layer && first == 0 && first < n;
        return HnReadBase{hn_read_buf, need_row0};
    }
    if (hn_read_buf != nullptr && n > per_seq_hn_rows) {
        throw std::logic_error("draft_rows: n exceeds per_seq_hn_rows_ without shared hn_read_buf_");
    }
    return HnReadBase{hn, false};
}

}  // namespace strata::poly
