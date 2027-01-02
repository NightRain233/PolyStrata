// metal/src/poly/df2_head_slice_policy.hpp - Self-contained header-only policy & monotonic
// per-slot tier tracker for dynamic 2-segment contiguous-offset Qwen4 DFlash2 LM head slicing.
//
// Exploits Qwen4's 248,320 contiguous vocabulary layout with 0 B extra VRAM, 0 offline repack,
// and 0 remap tables:
//   - Tier 0 (EN/Code):     [0, 95744)  U [247776, 248320) ->  96,288 rows (-61.22% weight reads)
//   - Tier 1 (EN/Code/Han): [0, 148480) U [247776, 248320) -> 149,024 rows (-39.99% weight reads)
//   - Tier 2 (Full):        [0, 248320)                    -> 248,320 rows (exact 1-segment path)
//
// Per-slot escalation is strictly monotonic within a session (0 -> 1 -> 2; zero mid-session
// de-escalation so long English thinking spans inside Chinese/bilingual sessions never drop out of
// Tier 1 or thrash graph capture). Slots reset cleanly to Tier 0 at true session boundaries via
// `reset_slice_tier` / `load_slot_ring_host` / `release_all`, while `batch_tier()` drops
// immediately when a higher-tier slot exits the active concurrent batch.
//
// All segment boundaries are 32-row aligned for TileQ6K_N8, TileQ6K_N16, wt64_32x32, and
// sm128_tn32_fast. Tail length 544 (> 512) guarantees select_planar_sk(2048, 544) == 1 (zero
// split-K scratch/atomics) and fits in the block-63 register fast path (<= 4096).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace strata::poly::metal_detail {

inline constexpr int32_t kDf2SliceQwen4Vocab = 248320;
inline constexpr int32_t kDf2SliceQwen4MaskTok = 248077;
inline constexpr int32_t kDf2SliceTailStart = 247776;     // 7743 * 32; covers all control tokens 248044..248076
inline constexpr int32_t kDf2SliceTailRows = 544;         // 17 * 32; > 512 (sk == 1) and <= 4096 (block-63 fast path)
inline constexpr int32_t kDf2SliceTier0HeadRows = 95744;  // 2992 * 32 = 1496 * 64; EN/Code band [0, 95744)
inline constexpr int32_t kDf2SliceTier1HeadRows = 148480; // 4640 * 32 = 2320 * 64; EN+Code+Han band [0, 148480)

// 64-row TG-aligned tail segment for the 2-bit TileQ2G32 draft shortlist head
// (superset [247744, 248320) covering all control tokens and 100% of [247776, 248320)).
inline constexpr int32_t kDf2ScreenSliceTailStart = kDf2SliceTailStart & ~63;  // 247744 = 3871 * 64
inline constexpr int32_t kDf2ScreenSliceTailRows =
    kDf2SliceQwen4Vocab - kDf2ScreenSliceTailStart;  // 576 = 9 * 64

inline constexpr uint8_t kTierEnCode = 0;
inline constexpr uint8_t kTierEnZh = 1;
inline constexpr uint8_t kTierFull = 2;

static_assert((kDf2SliceTailStart % 32) == 0, "tail start must be 32-row aligned");
static_assert((kDf2SliceTailRows % 32) == 0 && kDf2SliceTailRows > 512 && kDf2SliceTailRows <= 4096,
              "tail rows must be 32-row aligned, > 512 (sk=1), and <= 4096");
static_assert(kDf2SliceTailStart + kDf2SliceTailRows == kDf2SliceQwen4Vocab,
              "tail segment must terminate exactly at Qwen4 vocab end");
static_assert((kDf2SliceTier0HeadRows % 32) == 0 && (kDf2SliceTier1HeadRows % 32) == 0,
              "tier head row counts must be 32-row aligned");
static_assert(kDf2SliceTier0HeadRows < kDf2SliceTier1HeadRows &&
                  kDf2SliceTier1HeadRows < kDf2SliceTailStart,
              "tier boundaries must be strictly ordered");
static_assert((kDf2SliceTier0HeadRows % 64) == 0 && (kDf2SliceTier1HeadRows % 64) == 0 &&
                  (kDf2ScreenSliceTailStart % 64) == 0 && (kDf2ScreenSliceTailRows % 64) == 0,
              "screen slice boundaries must be 64-row TG aligned (95744, 148480, 247744, 576)");
static_assert(kDf2ScreenSliceTailStart == 247744 && kDf2ScreenSliceTailRows == 576 &&
                  kDf2SliceTier1HeadRows < kDf2ScreenSliceTailStart &&
                  kDf2ScreenSliceTailStart <= kDf2SliceTailStart &&
                  kDf2ScreenSliceTailStart + kDf2ScreenSliceTailRows == kDf2SliceQwen4Vocab,
              "screen slice tail must be strictly ordered and cover full tail to Qwen4 vocab end");

struct Df2HeadSliceSpec {
    uint8_t tier;
    int32_t n0;
    int32_t v_tail;
    int32_t n1;
};

inline constexpr Df2HeadSliceSpec df2_head_slice_spec(uint8_t tier) noexcept {
    if (tier == kTierEnCode) {
        return Df2HeadSliceSpec{kTierEnCode, kDf2SliceTier0HeadRows, kDf2SliceTailStart, kDf2SliceTailRows};
    }
    if (tier == kTierEnZh) {
        return Df2HeadSliceSpec{kTierEnZh, kDf2SliceTier1HeadRows, kDf2SliceTailStart, kDf2SliceTailRows};
    }
    return Df2HeadSliceSpec{kTierFull, kDf2SliceQwen4Vocab, kDf2SliceQwen4Vocab, 0};
}

inline constexpr Df2HeadSliceSpec df2_screen_slice_spec(uint8_t tier) noexcept {
    if (tier == kTierEnCode) {
        return Df2HeadSliceSpec{kTierEnCode, kDf2SliceTier0HeadRows, kDf2ScreenSliceTailStart, kDf2ScreenSliceTailRows};
    }
    if (tier == kTierEnZh) {
        return Df2HeadSliceSpec{kTierEnZh, kDf2SliceTier1HeadRows, kDf2ScreenSliceTailStart, kDf2ScreenSliceTailRows};
    }
    return Df2HeadSliceSpec{kTierFull, kDf2SliceQwen4Vocab, kDf2SliceQwen4Vocab, 0};
}

inline constexpr bool df2_tok_in_han_band(int32_t t) noexcept {
    return t >= kDf2SliceTier0HeadRows && t < kDf2SliceTier1HeadRows;
}

inline constexpr bool df2_tok_in_multi_band(int32_t t) noexcept {
    return t >= kDf2SliceTier1HeadRows && t < kDf2SliceTailStart;
}

inline constexpr int df2_slice_popcount32(uint32_t x) noexcept {
    int c = 0;
    while (x != 0u) {
        x &= (x - 1u);
        ++c;
    }
    return c;
}

struct Df2SlotSliceState {
    static constexpr uint8_t kTierEnCode = metal_detail::kTierEnCode;
    static constexpr uint8_t kTierEnZh = metal_detail::kTierEnZh;
    static constexpr uint8_t kTierFull = metal_detail::kTierFull;
    static constexpr int kMultiTriggerCount = 2;  // 2+ multi-band hits in 32-step window triggers Tier 2

    uint8_t tier = kTierEnCode;
    uint32_t multi_win_mask = 0;

    void reset() noexcept {
        tier = kTierEnCode;
        multi_win_mask = 0;
    }

    void observe_prompt(const int32_t* tokens, int64_t n) noexcept {
        if (!tokens || n <= 0) return;
        const int64_t tail_start = (n > 512) ? (n - 512) : 0;
        const int64_t tail64_start = (n > 64) ? (n - 64) : 0;

        bool any_han = false;
        int64_t tail64_multi = 0;
        int64_t total_multi = 0;
        int64_t scanned = 0;

        auto inspect = [&](int32_t t, bool in_tail64) noexcept {
            if (t < 0 || t >= kDf2SliceQwen4Vocab) return;
            ++scanned;
            if (df2_tok_in_han_band(t)) {
                any_han = true;
            } else if (df2_tok_in_multi_band(t)) {
                ++total_multi;
                if (in_tail64) ++tail64_multi;
            }
        };

        // Sample up to 256 evenly spaced tokens across [0, tail_start) when n > 512.
        if (tail_start > 0) {
            if (tail_start <= 256) {
                for (int64_t i = 0; i < tail_start; ++i) inspect(tokens[i], false);
            } else {
                const int64_t q = tail_start / 256;
                const int64_t rem = tail_start % 256;
                for (int64_t k = 0; k < 256; ++k) {
                    const int64_t idx = q * k + (rem * k) / 256;
                    inspect(tokens[idx], false);
                }
            }
        }
        // Always scan the full trailing 512 tokens.
        for (int64_t i = tail_start; i < n; ++i) {
            inspect(tokens[i], i >= tail64_start);
        }

        if (any_han) {
            tier = std::max<uint8_t>(tier, kTierEnZh);
        }
        if (tail64_multi >= 2 || (scanned > 0 && total_multi >= 3 && total_multi * 50 >= scanned)) {
            tier = kTierFull;
            multi_win_mask |= 0x3u;
        }
    }

    void observe_anchor(int32_t anchor) noexcept {
        if (anchor < 0 || anchor >= kDf2SliceQwen4Vocab) return;
        const bool is_han = df2_tok_in_han_band(anchor);
        const bool is_multi = df2_tok_in_multi_band(anchor);

        multi_win_mask = (multi_win_mask << 1) | (is_multi ? 1u : 0u);

        // Zero-latency monotonic per-session escalation (0 -> 1 -> 2; never downgrades mid-session):
        // - Only Han-band tokens escalate Tier 0 -> Tier 1 (so a single rare multi-band token
        //   does not bump EN/Code sessions into Tier 1).
        // - 2+ multi-band tokens in the 32-step sliding window escalate immediately to Tier 2.
        if (is_han && tier < kTierEnZh) tier = kTierEnZh;
        if (is_multi && df2_slice_popcount32(multi_win_mask) >= kMultiTriggerCount) {
            tier = kTierFull;
        }
    }
};

template <size_t MaxSlots>
struct Df2SliceTracker {
    std::array<Df2SlotSliceState, MaxSlots> slots{};

    void reset_all() noexcept {
        for (auto& s : slots) s.reset();
    }

    void reset_slot(int s) noexcept {
        if (s < 0 || static_cast<size_t>(s) >= MaxSlots) return;
        slots[static_cast<size_t>(s)].reset();
    }

    void copy_slot(int from, int to) noexcept {
        if (from < 0 || static_cast<size_t>(from) >= MaxSlots ||
            to < 0 || static_cast<size_t>(to) >= MaxSlots) {
            return;
        }
        slots[static_cast<size_t>(to)] = slots[static_cast<size_t>(from)];
    }

    void observe_prompt(int s, const int32_t* toks, int64_t n) noexcept {
        if (s < 0 || static_cast<size_t>(s) >= MaxSlots) return;
        slots[static_cast<size_t>(s)].observe_prompt(toks, n);
    }

    void observe_anchor(int s, int32_t tok) noexcept {
        if (s < 0 || static_cast<size_t>(s) >= MaxSlots) return;
        slots[static_cast<size_t>(s)].observe_anchor(tok);
    }

    uint8_t slot_tier(int s) const noexcept {
        if (s < 0 || static_cast<size_t>(s) >= MaxSlots) return kTierFull;
        return slots[static_cast<size_t>(s)].tier;
    }

    uint8_t batch_tier(const int* active_slots, int n) const noexcept {
        if (!active_slots || n <= 0) return kTierFull;
        uint8_t max_t = kTierEnCode;
        for (int i = 0; i < n; ++i) {
            const int s = active_slots[i];
            if (s < 0 || static_cast<size_t>(s) >= MaxSlots) return kTierFull;
            max_t = std::max(max_t, slots[static_cast<size_t>(s)].tier);
        }
        return max_t;
    }
};

}  // namespace strata::poly::metal_detail
