// src/poly/bco_fold_last.hpp - eligibility, buffer bounds, and logits pool for BCO final-token folding.
//
// Header-only, GPU-free C++20 helpers used under opt-in STRATA_POLY_BCO_FOLD_LAST=1 so
// BCO lead and non-exact follower prompts fold their final token directly into Engine::read()
// and evaluate their batched LM-head logits once at the end of the last layer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace strata::poly {

struct BcoFoldLastPrereqs {
    bool env_enabled = false;
    bool decision_empty = false;
    bool admit_valid = false;
    bool prefill_only = false;
    bool ephemeral = false;
    bool pictures_empty = false;
    bool co_set_non_empty = false;
    bool any_co_non_exact = false;
    bool engine_co_reads = false;
    bool basinkv_paged = false;
    bool chunk_co = false;
    bool stable = false;
    bool bco_split_active = false;
    int64_t max_new = 0;
    int64_t prompt_len = 0;
    int64_t lead_resumed = 0;
    int64_t max_read = 0;
    int64_t first_most = 0;
    bool can_bco_read_with_logits = false;
};

inline bool bco_fold_last_eligible(const BcoFoldLastPrereqs& p) noexcept {
    if (!p.env_enabled || !p.decision_empty || !p.admit_valid || p.prefill_only || p.ephemeral ||
        !p.pictures_empty || !p.co_set_non_empty || !p.any_co_non_exact || !p.engine_co_reads ||
        p.basinkv_paged || p.chunk_co || p.stable || p.bco_split_active ||
        p.max_new != 1 || p.prompt_len < 2 || !p.can_bco_read_with_logits) {
        return false;
    }
    if (p.lead_resumed < 0 || p.max_read < 1 || p.first_most < 1) {
        return false;
    }
    const int64_t lead_rem = p.prompt_len - p.lead_resumed;
    return lead_rem >= 1 && lead_rem <= p.max_read && lead_rem <= p.first_most;
}

struct BcoFoldChunkCheck {
    bool bco_fold_this = false;
    bool has_co_read = false;
    bool text = false;
    bool last = false;
    bool bco_split_active = false;
    bool stable = false;
    bool chunk_co = false;
    bool can_bco_read_with_logits = false;
    int64_t pos = 0;
    int64_t chunk_m = 0;
    int64_t prompt_len = 0;
};

enum class BcoFoldChunkAction {
    normal,        // bco_fold_this == false: run standard non-folded path
    fold_execute,  // safe to execute folded Engine::read(..., want_bco_logits=true)
    abort_fold,    // fail-closed: disarm fold, clear co_read, set co_done=false, retry solo iter
};

/// Ironclad chunk-loop guard for BCO final-token folding: never allow folded `co_read` entries to run
/// without `want_bco_logits=true` when any chunk split (`stable`, `bco_split_active`, `max_lead` truncation,
/// piece budget, etc.) prevents a single-pass final-chunk alignment (`pos + chunk_m == prompt_len`).
inline BcoFoldChunkAction bco_fold_last_chunk_action(const BcoFoldChunkCheck& c) noexcept {
    if (!c.bco_fold_this) return BcoFoldChunkAction::normal;
    const bool aligned_final =
        c.has_co_read && c.text && !c.last && !c.bco_split_active && !c.stable && !c.chunk_co &&
        c.can_bco_read_with_logits && c.pos >= 0 && c.prompt_len >= 2 && c.pos < c.prompt_len &&
        c.chunk_m > 0 && c.chunk_m == (c.prompt_len - c.pos);
    return aligned_final ? BcoFoldChunkAction::fold_execute : BcoFoldChunkAction::abort_fold;
}

/// Pass 1 resident/RAM prefix-restored followers (`STRATA_POLY_BCO_PREFIX_RESTORE=1`) are explicitly excluded
/// from final-token folding so their suffix stops at `len - 1` and their final token runs through `engine.step()`.
inline bool bco_follower_fold_allowed(bool bco_fold_active, bool prefix_restore) noexcept {
    return bco_fold_active && !prefix_restore;
}

inline int64_t bco_follower_read_len(int64_t prompt_len, int64_t start_pos, bool fold_follower) noexcept {
    return fold_follower ? (prompt_len - start_pos) : (prompt_len - start_pos - 1);
}

enum class BcoFoldResolveKind {
    copy_exact_lead,
    use_folded_logits,
    step_last_token,
    drop_invalid,
};

/// Resolve how each admitted BCO follower obtains its first-token logits after a folded `Engine::read()`:
/// - exact prompts copy the leader's final state & folded logits;
/// - folded followers (`folded_read_idx >= 0`) move `co_folded_logits[folded_read_idx]` directly;
/// - explicitly non-folded followers (`folded_read_idx < 0`, e.g., Pass 1 prefix-restored) run `engine.step()`
///   for their final token with zero dropped tokens and zero misaligned logits.
inline BcoFoldResolveKind bco_fold_resolve_follower(bool is_exact,
                                                    int folded_read_idx,
                                                    size_t co_folded_logits_size,
                                                    bool folded_slot_valid,
                                                    bool lead_at_n,
                                                    bool lead_logits_valid) noexcept {
    if (is_exact) {
        return (lead_at_n && lead_logits_valid) ? BcoFoldResolveKind::copy_exact_lead
                                                : BcoFoldResolveKind::drop_invalid;
    }
    if (folded_read_idx >= 0) {
        return (static_cast<size_t>(folded_read_idx) < co_folded_logits_size && folded_slot_valid)
                   ? BcoFoldResolveKind::use_folded_logits
                   : BcoFoldResolveKind::drop_invalid;
    }
    return BcoFoldResolveKind::step_last_token;
}

inline bool bco_fold_last_can_fit_logits(bool next, bool split, bool draft, bool dump, bool co_reads,
                                         bool has_wlogits, int total_seqs, int wlogits_rows, int rows,
                                         int buf_rows, int streams, int n_embd, int n_vocab) noexcept {
    if (next || split || draft || dump || !co_reads || !has_wlogits) return false;
    if (total_seqs < 1 || total_seqs > wlogits_rows || total_seqs > rows || total_seqs > buf_rows) return false;
    if (streams < 1 || n_embd < 1 || n_vocab < 1) return false;
    // Non-UMA staging temporarily holds `total_seqs * streams * n_embd` floats inside `wlogits_`
    // (`wlogits_rows * n_vocab` floats) before copying to `r0` and running LM-head projection.
    const uint64_t seqs_u = static_cast<uint64_t>(total_seqs);
    const uint64_t streams_u = static_cast<uint64_t>(streams);
    const uint64_t embd_u = static_cast<uint64_t>(n_embd);
    const uint64_t wrows_u = static_cast<uint64_t>(wlogits_rows);
    const uint64_t vocab_u = static_cast<uint64_t>(n_vocab);
    if (seqs_u > UINT64_MAX / streams_u) return false;
    const uint64_t row_streams = seqs_u * streams_u;
    if (row_streams > UINT64_MAX / embd_u) return false;
    const uint64_t need_floats = row_streams * embd_u;
    if (wrows_u > UINT64_MAX / vocab_u) return true;
    const uint64_t cap_floats = wrows_u * vocab_u;
    return need_floats <= cap_floats;
}

struct BcoLogitsPool {
    size_t max_cap = 0;
    std::vector<std::vector<float>> free_list;

    void set_max_cap(size_t cap) {
        max_cap = cap;
        if (free_list.size() > max_cap) free_list.resize(max_cap);
    }

    std::vector<float> acquire_copy(const float* src, size_t n_vocab) {
        std::vector<float> buf;
        if (!free_list.empty()) {
            buf = std::move(free_list.back());
            free_list.pop_back();
        }
        if (n_vocab == 0) {
            buf.clear();
            return buf;
        }
        if (src != nullptr) {
            buf.assign(src, src + n_vocab);
        } else {
            buf.assign(n_vocab, 0.0f);
        }
        return buf;
    }

    void recycle(std::vector<float>& buf) {
        if (buf.capacity() > 0 && free_list.size() < max_cap) {
            buf.clear();
            free_list.push_back(std::move(buf));
        } else {
            std::vector<float>{}.swap(buf);
        }
    }

    void recycle_all(std::vector<std::vector<float>>& bufs) {
        for (auto& b : bufs) recycle(b);
        bufs.clear();
    }
};

}  // namespace strata::poly
