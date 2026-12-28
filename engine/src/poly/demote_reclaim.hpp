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

/// True when a sequence's growing KV vector (`kv_` or `q.kv`) can still map more rows in VRAM.
/// Matches the resident-cap guard used by `Engine::cover()` / `Engine::metal_cover()` /
/// `Engine::projected_step_kv_bytes()`: once `demote_kv()` caps the fixed ring at `kv_resident > 0`
/// and `kv_rows >= kv_resident` (outside Metal's ephemeral flat prefill), `kv_` cannot grow further,
/// whereas `kv_lazy_` (QSA `idx_pool`) continues to grow lazily across `max_context`.
constexpr bool kv_vec_can_grow(int kv_resident, int64_t kv_rows,
                               bool metal_hk_flat_prefill_active = false) noexcept {
    return !(kv_resident > 0 && kv_rows >= static_cast<int64_t>(kv_resident) && !metal_hk_flat_prefill_active);
}

/// Snapshot of pending expert-cache loan cuts and whether each transient buffer is still mapped.
/// A cut is eligible for post-demote reclaim only while its corresponding `*_mapped` flag is false.
struct PendingLoanCuts {
    size_t stage_cut = 0;
    size_t prompt_cut = 0;
    size_t carry_cut = 0;
    size_t lend_cut = 0;
    size_t cuda_agg_cut = 0;
    bool stage_mapped = false;     ///< true while wide staging buffer is still mapped (`stage_lent_`)
    bool prompt_mapped = false;    ///< true while prompt/work buffers are still mapped
    bool carry_mapped = false;     ///< true while carry buffer is still mapped (`carry_lent_`)
    bool lend_mapped = false;      ///< true while any `lent_maps_` buffer is still mapped
    bool cuda_agg_mapped = false;  ///< true while `cuda_agg_map_` is still mapped (`cuda_agg_lent_`)
};

constexpr size_t saturating_add_demote_bytes(size_t a, size_t b) noexcept {
    return (std::numeric_limits<size_t>::max() - a < b) ? std::numeric_limits<size_t>::max() : (a + b);
}

/// Sums pending cut bytes across all five loan types whose transient buffers are already unmapped.
constexpr size_t sum_unlent_cuts(const PendingLoanCuts& c) noexcept {
    size_t total = 0;
    if (!c.stage_mapped) total = saturating_add_demote_bytes(total, c.stage_cut);
    if (!c.prompt_mapped) total = saturating_add_demote_bytes(total, c.prompt_cut);
    if (!c.carry_mapped) total = saturating_add_demote_bytes(total, c.carry_cut);
    if (!c.lend_mapped) total = saturating_add_demote_bytes(total, c.lend_cut);
    if (!c.cuda_agg_mapped) total = saturating_add_demote_bytes(total, c.cuda_agg_cut);
    return total;
}

/// Sums pending cut bytes across all five loan types regardless of mapped state (used to measure
/// total credits already applied by `mind_card_vram()`'s `credit_loans()`).
constexpr size_t sum_all_cuts(const PendingLoanCuts& c) noexcept {
    size_t total = c.stage_cut;
    total = saturating_add_demote_bytes(total, c.prompt_cut);
    total = saturating_add_demote_bytes(total, c.carry_cut);
    total = saturating_add_demote_bytes(total, c.lend_cut);
    total = saturating_add_demote_bytes(total, c.cuda_agg_cut);
    return total;
}

/// Deducts up to `actual_grown` bytes from un-lent pending cuts in deterministic order
/// (`stage_cut` -> `prompt_cut` -> `carry_cut` -> `lend_cut` -> `cuda_agg_cut`).
/// Mapped cuts are never modified. Returns the total number of bytes deducted.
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
    take(c.cuda_agg_mapped, c.cuda_agg_cut);
    return actual_grown - rem;
}

/// Computes cache growth achieved by `mind_vram()` / `grow_from_pool()` that has NOT already been
/// credited against any pending cuts, preventing double-deduction when `mind_card_vram()` already
/// credited un-lent cut fields via `deduct_unlent_cuts()`.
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

/// Pure O(1) pre-check deciding whether `Engine::end_read()` should drain remaining post-demote
/// `vpool_` headroom into the expert cache beyond `total_reclaim`.
///
/// Gated on `demote_reclaim` (so `STRATA_CUDA_AUTOTUNE=0` and unmeasured tiers stay byte-identical),
/// requires an actual post-prefill transition (`total_reclaim > 0 || unmapped_any`) so steady-state
/// `window()` / `burst_window()` decode steps never bypass the WDDM poll limiter or spin `grow_cache()`,
/// and requires at least one full `arena_piece` of absorbable `vpool_` headroom above
/// `slack = max(arena_piece, 2 * kv_step_bytes)`.
constexpr bool should_attempt_end_read_vpool_drain(bool demote_reclaim, bool pool_on, bool kv_demoted,
                                                   bool allow_refill, bool freeze_experts, bool all_cached,
                                                   bool in_shrink_cooldown, bool unmapped_any,
                                                   size_t total_reclaim, size_t vpool_bytes,
                                                   size_t kv_step_bytes, size_t arena_piece,
                                                   bool has_arena_room, bool loan_ret_active) noexcept {
    if (!demote_reclaim || !pool_on || !kv_demoted || !allow_refill || freeze_experts || all_cached ||
        in_shrink_cooldown || !has_arena_room || loan_ret_active || arena_piece == 0) {
        return false;
    }
    if (total_reclaim == 0 && !unmapped_any) return false;
    const size_t two_kv_step = saturating_add_demote_bytes(kv_step_bytes, kv_step_bytes);
    const size_t slack = std::max(arena_piece, two_kv_step);
    return vpool_bytes >= slack && (vpool_bytes - slack) >= arena_piece;
}

/// Computes the expert-cache growth budget in `Engine::end_read()`.
/// When `drain_demoted_vpool` is true (validated by `should_attempt_end_read_vpool_drain()`),
/// returns the full `headroom` returned by `reclaimable_cache_headroom()` (which already enforces
/// DXGI budget release and reserves `slack = max(kArenaPiece, 2 * kv_step_bytes)` covering `kv_lazy_`
/// growth). Otherwise preserves the exact existing `std::min(total_reclaim, headroom)` behavior.
constexpr size_t compute_end_read_vpool_grow(size_t total_reclaim, size_t headroom,
                                             bool drain_demoted_vpool) noexcept {
    return drain_demoted_vpool ? headroom : std::min(total_reclaim, headroom);
}

}  // namespace strata::poly
