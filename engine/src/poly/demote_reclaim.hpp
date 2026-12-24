// src/poly/demote_reclaim.hpp - opt-in resident-fit demote_kv skip, generation-overflow
// proactive demotion, and post-demote un-lent loan cut reclaim helpers.
//
// Pure C++17 header with zero platform or GPU runtime headers so CUDA, HIP, Metal, SYCL, and
// standalone host unit tests compile and exercise the exact same policy logic.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::poly {

/// Strict opt-in parser for `STRATA_POLY_DEMOTE_RECLAIM`: returns true iff `v` is `"1"`.
constexpr bool demote_reclaim_flag_on(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

/// True when `Engine::demote_kv()` should skip demotion because both the whole resident KV cache
/// needed at `pos_` (`whole_rows_needed = kv_rows_for(pos_)`) and the currently mapped whole-KV
/// footprint (`kv_rows_mapped = kv_rows_`) already fit within the post-demote ring + block-cache
/// footprint (`kv_stage_resident`).
///
/// Never skips when the opt-in flag is off, when `force` is set (such as proactive/reactive
/// demotion from `Engine::cover()`), when `kv_stage_resident` or `whole_rows_needed` are
/// non-positive, or when a prior long turn left `kv_rows_mapped > kv_stage_resident`.
constexpr bool should_skip_demote_for_resident_fit(bool flag_on, bool force,
                                                   int64_t whole_rows_needed,
                                                   int64_t kv_rows_mapped,
                                                   int kv_stage_resident) noexcept {
    if (!flag_on || force || kv_stage_resident <= 0 || whole_rows_needed <= 0) return false;
    const int64_t resident = static_cast<int64_t>(kv_stage_resident);
    return whole_rows_needed <= resident && kv_rows_mapped <= resident;
}

/// True when `Engine::cover()` should immediately force-demote a staged whole-KV cache whose
/// post-prefill `demote_kv()` was skipped (`kv_demote_skipped`), because subsequent decode
/// generation is now about to map `target_whole_rows > kv_stage_resident`.
///
/// Prevents gradual expert eviction across consecutive 4K-row KV steps during long generation
/// while leaving full-VRAM prefill staging untouched (`kv_demote_skipped` is cleared on `read()`).
constexpr bool should_proactive_demote_on_resident_overflow(bool flag_on, bool kv_demote_skipped,
                                                            bool kv_staged, bool kv_demoted,
                                                            bool kv_promoting, int64_t pos,
                                                            int64_t target_whole_rows,
                                                            int kv_stage_resident) noexcept {
    return flag_on && kv_demote_skipped && kv_staged && !kv_demoted && !kv_promoting &&
           pos > 0 && kv_stage_resident > 0 &&
           target_whole_rows > static_cast<int64_t>(kv_stage_resident);
}

/// Number of whole-KV rows currently valid in VRAM that `Engine::demote_kv()` must copy to the
/// host mirror before switching layouts. During multi-chunk `Engine::load_rows()`, prior chunks
/// `[0, load_rows_hi)` are already in VRAM before `load_state()` advances `pos_`.
constexpr int64_t demote_kv_live_rows(bool flag_on, int64_t pos, int64_t load_rows_hi) noexcept {
    if (!flag_on) return pos;
    return load_rows_hi > pos ? load_rows_hi : pos;
}

/// Snapshot of pending expert-cache loan cuts and whether each transient buffer is still mapped.
/// A cut is eligible for post-demote reclaim only while its corresponding `*_mapped` flag is false.
struct PendingLoanCuts {
    size_t stage_cut = 0;
    size_t prompt_cut = 0;
    size_t carry_cut = 0;
    size_t lend_cut = 0;
    bool stage_mapped = false;   ///< true while wide staging buffer is still mapped (`stage_lent_`)
    bool prompt_mapped = false;  ///< true while prompt/work buffers are still mapped
    bool carry_mapped = false;   ///< true while carry buffer is still mapped (`carry_lent_`)
    bool lend_mapped = false;    ///< true while any `lent_maps_` buffer is still mapped
};

constexpr size_t saturating_add_demote_bytes(size_t a, size_t b) noexcept {
    return (std::numeric_limits<size_t>::max() - a < b) ? std::numeric_limits<size_t>::max() : (a + b);
}

/// Sums pending cut bytes across all four loan types whose transient buffers are already unmapped.
constexpr size_t sum_unlent_cuts(const PendingLoanCuts& c) noexcept {
    size_t total = 0;
    if (!c.stage_mapped) total = saturating_add_demote_bytes(total, c.stage_cut);
    if (!c.prompt_mapped) total = saturating_add_demote_bytes(total, c.prompt_cut);
    if (!c.carry_mapped) total = saturating_add_demote_bytes(total, c.carry_cut);
    if (!c.lend_mapped) total = saturating_add_demote_bytes(total, c.lend_cut);
    return total;
}

/// Sums pending cut bytes across all four loan types regardless of mapped state (used to measure
/// total credits already applied by `mind_card_vram()`'s `credit_loans()`).
constexpr size_t sum_all_cuts(const PendingLoanCuts& c) noexcept {
    size_t total = c.stage_cut;
    total = saturating_add_demote_bytes(total, c.prompt_cut);
    total = saturating_add_demote_bytes(total, c.carry_cut);
    total = saturating_add_demote_bytes(total, c.lend_cut);
    return total;
}

/// Deducts up to `actual_grown` bytes from un-lent pending cuts in deterministic order
/// (`stage_cut` -> `prompt_cut` -> `carry_cut` -> `lend_cut`). Mapped cuts are never modified.
/// Returns the total number of bytes deducted.
constexpr size_t deduct_unlent_cuts(PendingLoanCuts& c, size_t actual_grown) noexcept {
    size_t rem = actual_grown;
    const auto take = [&](bool mapped, size_t& cut) noexcept {
        if (mapped || rem == 0 || cut == 0) return;
        const size_t d = std::min(cut, rem);
        cut -= d;
        rem -= d;
    };
    take(c.stage_mapped, c.stage_cut);
    take(c.prompt_mapped, c.prompt_cut);
    take(c.carry_mapped, c.carry_cut);
    take(c.lend_mapped, c.lend_cut);
    return actual_grown - rem;
}

/// Computes cache growth achieved by `mind_vram()` / `grow_from_pool()` that has NOT already been
/// credited against any pending cuts (mapped or un-lent), preventing double-deduction when
/// `mind_card_vram()` already ran `credit_loans()` on mapped or un-lent cut fields.
constexpr size_t compute_uncredited_refill_growth(size_t before_bytes, size_t after_bytes,
                                                  size_t before_all_cuts, size_t after_all_cuts) noexcept {
    const size_t grew = after_bytes > before_bytes ? (after_bytes - before_bytes) : 0;
    const size_t already_credited = before_all_cuts > after_all_cuts ? (before_all_cuts - after_all_cuts) : 0;
    return grew > already_credited ? (grew - already_credited) : 0;
}

/// Computes the byte budget to reclaim back into the expert cache from pending un-lent cuts
/// after `Engine::demote_kv()` trims the full prefill KV cache.
constexpr size_t compute_post_demote_cut_grow(size_t pending_cut, size_t headroom) noexcept {
    return std::min(pending_cut, headroom);
}

}  // namespace strata::poly
