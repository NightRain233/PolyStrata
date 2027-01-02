// src/poly/df2_head_slice_policy.hpp - Self-contained header-only policy & monotonic
// per-slot tier tracker for dynamic 2-segment contiguous-offset Qwen4 DFlash2 2-bit shortlist slicing.
//
// Mirrors engine/metal/src/poly/df2_head_slice_policy.hpp for CUDA `draft_head_screen_topk_sliced`
// with 0 B extra VRAM, 0 offline repack, and 0 remap tables. All segment boundaries are 32-row aligned
// to match the CUDA 32-row TileQ2G32 shortlist kernel (`screen_score_cols_kernel`):
//   - Tier 0 (EN/Code):     [0, 95744)  U [247776, 248320) ->  2992 + 17 = 3009 tiles ( 96,288 rows)
//   - Tier 1 (EN/Code/Han): [0, 148480) U [247776, 248320) ->  4640 + 17 = 4657 tiles (149,024 rows)
//   - Tier 2 (Full):        [0, 248320)                    ->  7760 +  0 = 7760 tiles (248,320 rows)
//
// Escalation is strictly monotonic within a session (0 -> 1 -> 2; zero mid-session de-escalation).
// Slots reset cleanly to Tier 0 at true session boundaries via `reset()`.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::poly {

inline constexpr int32_t kDf2SliceQwen4Vocab = 248320;
inline constexpr int32_t kDf2SliceQwen4MaskTok = 248077;
inline constexpr int32_t kDf2SliceTailStart = 247776;     // 7743 * 32; covers control tokens 248044..248076
inline constexpr int32_t kDf2SliceTailRows = 544;         // 17 * 32; > 512 and <= 4096
inline constexpr int32_t kDf2SliceTier0HeadRows = 95744;  // 2992 * 32; EN/Code band [0, 95744)
inline constexpr int32_t kDf2SliceTier1HeadRows = 148480; // 4640 * 32; EN+Code+Han band [0, 148480)

inline constexpr int64_t kDf2SliceTier0Tiles = kDf2SliceTier0HeadRows / 32;    // 2992
inline constexpr int64_t kDf2SliceTier1Tiles = kDf2SliceTier1HeadRows / 32;    // 4640
inline constexpr int64_t kDf2SliceTailTileStart = kDf2SliceTailStart / 32;     // 7743
inline constexpr int64_t kDf2SliceTailTiles = kDf2SliceTailRows / 32;          // 17
inline constexpr int64_t kDf2SliceFullTiles = kDf2SliceQwen4Vocab / 32;        // 7760

inline constexpr uint8_t kDf2SliceTierEnCode = 0;
inline constexpr uint8_t kDf2SliceTierEnZh = 1;
inline constexpr uint8_t kDf2SliceTierFull = 2;

static_assert((kDf2SliceQwen4Vocab % 32) == 0, "Qwen4 vocab must be 32-row aligned");
static_assert((kDf2SliceTailStart % 32) == 0, "tail start must be 32-row aligned");
static_assert((kDf2SliceTailRows % 32) == 0 && kDf2SliceTailRows > 512 && kDf2SliceTailRows <= 4096,
              "tail rows must be 32-row aligned, > 512, and <= 4096");
static_assert(kDf2SliceTailStart + kDf2SliceTailRows == kDf2SliceQwen4Vocab,
              "tail segment must terminate exactly at Qwen4 vocab end");
static_assert((kDf2SliceTier0HeadRows % 32) == 0 && (kDf2SliceTier1HeadRows % 32) == 0,
              "tier head row counts must be 32-row aligned");
static_assert(kDf2SliceTier0HeadRows < kDf2SliceTier1HeadRows &&
                  kDf2SliceTier1HeadRows < kDf2SliceTailStart,
              "tier boundaries must be strictly ordered");
static_assert(kDf2SliceTier0Tiles == 2992 && kDf2SliceTier1Tiles == 4640 &&
                  kDf2SliceTailTileStart == 7743 && kDf2SliceTailTiles == 17 &&
                  kDf2SliceFullTiles == 7760,
              "unexpected Qwen4 32-row slice tile counts");

struct Df2HeadSliceSpec {
    uint8_t tier;
    int32_t n0;
    int32_t v_tail;
    int32_t n1;
};

inline constexpr Df2HeadSliceSpec df2_head_slice_spec(uint8_t tier) noexcept {
    if (tier == kDf2SliceTierEnCode) {
        return Df2HeadSliceSpec{kDf2SliceTierEnCode, kDf2SliceTier0HeadRows, kDf2SliceTailStart, kDf2SliceTailRows};
    }
    if (tier == kDf2SliceTierEnZh) {
        return Df2HeadSliceSpec{kDf2SliceTierEnZh, kDf2SliceTier1HeadRows, kDf2SliceTailStart, kDf2SliceTailRows};
    }
    return Df2HeadSliceSpec{kDf2SliceTierFull, kDf2SliceQwen4Vocab, kDf2SliceQwen4Vocab, 0};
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
    static constexpr uint8_t kTierEnCode = kDf2SliceTierEnCode;
    static constexpr uint8_t kTierEnZh = kDf2SliceTierEnZh;
    static constexpr uint8_t kTierFull = kDf2SliceTierFull;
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

    void observe_token(int32_t tok) noexcept {
        if (tok < 0 || tok >= kDf2SliceQwen4Vocab) return;
        const bool is_han = df2_tok_in_han_band(tok);
        const bool is_multi = df2_tok_in_multi_band(tok);

        multi_win_mask = (multi_win_mask << 1) | (is_multi ? 1u : 0u);

        // Zero-latency monotonic per-session escalation (0 -> 1 -> 2; never downgrades mid-session):
        // - Only Han-band tokens escalate Tier 0 -> Tier 1.
        // - 2+ multi-band tokens in the 32-step sliding window escalate immediately to Tier 2.
        if (is_han && tier < kTierEnZh) tier = kTierEnZh;
        if (is_multi && df2_slice_popcount32(multi_win_mask) >= kMultiTriggerCount) {
            tier = kTierFull;
        }
    }
};

}  // namespace strata::poly
