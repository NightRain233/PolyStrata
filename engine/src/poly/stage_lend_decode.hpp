#pragma once
// src/poly/stage_lend_decode.hpp - Pure policy helpers for opt-in VMM Decode stage lending
// (STRATA_POLY_STAGE_LEND_DECODE=1).
//
// Zero platform or GPU runtime headers so CUDA, HIP, Metal, SYCL, and standalone host unit tests
// (poly_vram_budget_test) compile and validate the exact same state-transition and sizing rules.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace strata::poly {

inline constexpr size_t kStageDecodeFloorMinBytes = size_t(16) << 20;  ///< >= 16 MiB floor during decode

/// Strict opt-in parser for `STRATA_POLY_STAGE_LEND_DECODE`:
/// only exact `"1"` enables decode-time staging lend; nullptr, empty, `"0"`, or any other value returns false.
inline bool parse_stage_lend_decode_env(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

/// Computes the usable staging capacity `floor_bytes` kept mapped in `stage_map_` during decode.
///
/// `stage_narrow`: narrow staging capacity (excluding `tail_pad`, i.e., `stage_narrow_`).
/// `one_expert`: largest single-expert staging footprint (`gu_step + d_bytes`).
/// `tail_pad`: extra mapping overhead (`256 + kTail`).
/// `grain`: VMM allocation granularity (`pool_on_ ? pg_ : grain_`).
///
/// Guarantees:
/// - Floor target is at least `max(16 MiB, one_expert)` so small fallback staging still works cleanly.
/// - Returns 0 (ineligible) whenever unmapping would reclaim less than 16 MiB or when `stage_narrow`
///   is already at or below the aligned floor, or on invalid/overflowing inputs.
/// - Otherwise returns `mapped_floor - tail_pad`, strictly `>= one_expert` and `< stage_narrow`.
inline size_t compute_stage_decode_floor_bytes(size_t stage_narrow, size_t one_expert, size_t tail_pad,
                                               size_t grain) noexcept {
    if (stage_narrow == 0 || one_expert == 0 || grain == 0) return 0;
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    if (stage_narrow > kMax - tail_pad) return 0;

    auto align_up = [grain](size_t n) noexcept -> size_t {
        if (n == 0) return 0;
        const size_t rem = n % grain;
        if (rem == 0) return n;
        const size_t add = grain - rem;
        return (std::numeric_limits<size_t>::max() - n < add) ? 0 : (n + add);
    };

    const size_t mapped_narrow = align_up(stage_narrow + tail_pad);
    if (mapped_narrow == 0) return 0;

    const size_t floor_target = std::max(kStageDecodeFloorMinBytes, one_expert);
    if (floor_target > kMax - tail_pad) return 0;
    const size_t mapped_floor = align_up(floor_target + tail_pad);
    if (mapped_floor == 0 || mapped_floor <= tail_pad) return 0;

    // Require at least 16 MiB of actual mapped-page savings and ensure narrow mapping strictly exceeds floor.
    if (stage_narrow + tail_pad <= mapped_floor) return 0;
    if (mapped_narrow <= mapped_floor || (mapped_narrow - mapped_floor) < kStageDecodeFloorMinBytes) return 0;

    const size_t floor_bytes = mapped_floor - tail_pad;
    if (floor_bytes < one_expert || floor_bytes >= stage_narrow) return 0;
    return floor_bytes;
}

struct StageLendEndReadInput {
    bool allow_refill = false;
    bool stage_lend_decode = false;
    bool vmm = false;
    bool split = false;
    bool all_cached = false;
    bool recording = false;
    bool stage_lent = false;
    bool stage_decode_lent = false;
    bool in_read = false;
    bool has_exp = false;
    bool freeze_experts = false;
    bool card_far = false;
    int ahead_slots = 0;
    size_t stage_decode_floor = 0;
    size_t stage_mapped = 0;
    size_t stage_tail_pad = 0;
    size_t grain = 0;
};

/// Returns true iff `Engine::end_read()` may shrink `stage_map_` down to `stage_decode_floor`
/// and lend the freed VMM pages to the expert cache for Decode.
inline bool should_lend_stage_on_end_read(const StageLendEndReadInput& in) noexcept {
    if (!in.allow_refill || !in.stage_lend_decode || !in.vmm || in.split || in.all_cached || in.recording ||
        in.stage_lent || in.stage_decode_lent || in.in_read || !in.has_exp || in.freeze_experts || in.card_far ||
        in.ahead_slots > 0 || in.stage_decode_floor == 0 || in.grain == 0) {
        return false;
    }
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    if (in.stage_decode_floor > kMax - in.stage_tail_pad) return false;
    const size_t raw = in.stage_decode_floor + in.stage_tail_pad;
    const size_t rem = raw % in.grain;
    const size_t add = rem == 0 ? 0 : (in.grain - rem);
    if (kMax - raw < add) return false;
    const size_t floor_mapped = raw + add;
    return in.stage_mapped > floor_mapped;
}

/// Returns true iff a staging write requiring `need_bytes` (including offset + down + tail)
/// exceeds the currently mapped decode-lent `stage_bytes` and must restore `stage_narrow_` first.
inline bool stage_needs_restore_for_bytes(bool decode_lent, size_t stage_bytes, size_t need_bytes,
                                          size_t tail_pad = 0) noexcept {
    if (!decode_lent) return false;
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    const size_t limit = (kMax - stage_bytes < tail_pad) ? kMax : (stage_bytes + tail_pad);
    return need_bytes > limit;
}

struct WidenStageCutSplit {
    size_t decode_restore_cut = 0;  ///< cache bytes shrunk to restore `[floor, narrow)` (reclaimed by lend_stage_for_decode)
    size_t wide_cut = 0;            ///< cache bytes shrunk for `[narrow, wide)` (tracked in `stage_cut_` for narrow_stage)
};

/// Splits total cache bytes shrunk during `widen_stage()` into:
/// - `decode_restore_cut`: bytes attributable to restoring `[floor, narrow)` (up to `decode_restore_bytes`),
///   which MUST NOT be added to `stage_cut_` once `stage_narrow_` is restored because `narrow_stage()` stops at
///   `stage_narrow_` and the next `end_read()` -> `lend_stage_for_decode()` reclaims `[floor, narrow)` again.
/// - `wide_cut`: the remainder attributable to `[narrow, wide)`, which belongs in `stage_cut_` for `narrow_stage()`.
/// When `narrow_restored == false` (mapping `[floor, narrow)` failed and rolled back to floor), `decode_restore_cut`
/// holds `shrunk` (returned directly on OOM rollback) and `wide_cut` is 0 so no residual `stage_cut_` leaks.
inline WidenStageCutSplit split_widen_stage_cut(size_t shrunk, size_t decode_restore_bytes,
                                                bool narrow_restored) noexcept {
    WidenStageCutSplit out{};
    if (!narrow_restored) {
        out.decode_restore_cut = shrunk;
        out.wide_cut = 0;
        return out;
    }
    out.decode_restore_cut = std::min(shrunk, decode_restore_bytes);
    out.wide_cut = shrunk - out.decode_restore_cut;
    return out;
}

/// Computes the residual `stage_cut_` to preserve when `end_read()` merges regular loan reclaim
/// (`loan_reclaim`: from `stage_cut_` / `carry_cut_` / `prompt_cut_`) with decode-time stage lend
/// (`decode_freed`: freed by unmapping `[floor, narrow)`) into a single `grow_cache(grow, true)` call.
///
/// `grow` is credited to `loan_reclaim` first; `[floor, narrow)` bytes are never carried into `stage_cut_`
/// so `stage_cut_` returns to 0 whenever `grow >= loan_reclaim`.
inline size_t residual_stage_cut_after_merged_reclaim(size_t loan_reclaim, size_t actual_grow) noexcept {
    return loan_reclaim > actual_grow ? (loan_reclaim - actual_grow) : 0;
}

}  // namespace strata::poly
