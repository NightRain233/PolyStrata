// src/poly/bco_cold_split.hpp - two-stage cold/partial-warm shared-prefix BCO split planner.
//
// Header-only, GPU-free C++20 helpers used by serve() / Session::generate() under opt-in
// STRATA_POLY_BCO_COLD_PREFIX_SPLIT=1 (default OFF). When a concurrent BCO batch shares a
// long aligned prefix past `lead_resumed`, splits Lead's prefill into:
//   Stage 1: Lead reads `[lead_resumed, split_at)` alone (0 follower slots allocated).
//   Stage 2: Capture/pin `[0, split_at)`, fork fitting shared followers via copy_seq_many(),
//            and coalesce Lead + follower suffixes in a single read() pass.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::poly {

// Parses STRATA_POLY_BCO_COLD_PREFIX_SPLIT (strictly opt-in, default OFF).
// Trims ASCII whitespace; case-insensitive "1", "on", "true", "yes" -> true; everything else -> false.
inline bool parse_bco_cold_prefix_split_env(const char* raw) noexcept {
    if (!raw) return false;
    auto is_ws = [](unsigned char ch) noexcept {
        return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f';
    };
    const char* p = raw;
    while (*p && is_ws(static_cast<unsigned char>(*p))) ++p;
    const char* end = p + std::strlen(p);
    while (end > p && is_ws(static_cast<unsigned char>(end[-1]))) --end;
    const size_t n = static_cast<size_t>(end - p);
    if (n == 0 || n > 4) return false;
    char buf[5] = {};
    for (size_t i = 0; i < n; ++i) {
        unsigned char ch = static_cast<unsigned char>(p[i]);
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<unsigned char>(ch - 'A' + 'a');
        buf[i] = static_cast<char>(ch);
    }
    return std::strcmp(buf, "1") == 0 || std::strcmp(buf, "on") == 0 || std::strcmp(buf, "true") == 0 ||
           std::strcmp(buf, "yes") == 0;
}

// Prevents warm-lead BCO from downgrading a follower with a substantial shared prefix
// (`lcp >= min_prefix_guard`) but `lcp < fork_pos` into a cold `reused = 0` full prefill.
// Skipping it lets the follower coalesce with prefix reuse on the next turn without starvation
// (the lead drains from the wait queue as soon as its read finishes).
inline bool bco_allow_cold_fallback(int64_t fork_pos, int64_t lcp, int64_t min_prefix_guard = 256) noexcept {
    return !(fork_pos > 0 && lcp >= min_prefix_guard);
}

// Computes the Stage-2 lead row reservation shared identically by plan_bco_cold_prefix_split()
// and serve()'s attach_bco_followers(..., /*is_split_stage=*/true).
// When `first_most` caps the slice below `max_read` (active-writer fairness), preserves
// `min(lead_rem, first_most)` so `m + co_sum` stays strictly within `co_row_budget`.
// Otherwise (full-wave budget `most >= max_read`), reserves the minimum 1 row for Lead
// so Lead makes forward progress (`m >= 1`) in Wave 1 while admitting shared followers up
// to `max_read - 1`; Session::generate() packs `min(lead_rem, max_read - co_sum, most)` in
// Wave 1 and drains remaining Lead rows in Wave 2.
inline int64_t bco_stage2_lead_reserve(int64_t lead_rem, int64_t max_read, int64_t first_most) noexcept {
    if (lead_rem <= 0 || max_read <= 0) return 0;
    const int64_t most = first_most > 0 ? first_most : max_read;
    if (most < max_read) return std::min<int64_t>(lead_rem, most);
    return 1;
}

struct BcoColdCandidate {
    const int32_t* ids = nullptr;
    int64_t len = 0;
};

struct BcoColdSplitPlan {
    int64_t split_at = 0;
    int64_t saved_tokens = 0;
    size_t shared_followers = 0;
};

// Selects an aligned shared-prefix split point `split_at > lead_resumed` maximizing
// `(split_at - lead_resumed) * fitting_shared_followers`, tie-breaking on larger `split_at`.
// Returns `{}` when no non-exact follower meets alignment, minimum length, minimum gain,
// and Stage-2 `max_read` budget constraints.
inline BcoColdSplitPlan plan_bco_cold_prefix_split(const int32_t* lead_ids,
                                                   int64_t lead_len,
                                                   int64_t lead_resumed,
                                                   const std::vector<BcoColdCandidate>& cands,
                                                   int64_t max_read,
                                                   int64_t lead_first_most,
                                                   int64_t kv_cow_align,
                                                   int64_t min_prefix_len,
                                                   int64_t min_gain = 256) noexcept {
    if (!lead_ids || lead_len < 2 || max_read < 2 || lead_resumed < 0 || lead_resumed >= lead_len - 1 ||
        cands.empty()) {
        return {};
    }
    const int64_t align = std::max<int64_t>(1, kv_cow_align);
    const int64_t min_abs = std::max<int64_t>(1, min_prefix_len);
    const int64_t eff_min_gain = std::max<int64_t>(1, min_gain);

    try {
        struct CandInfo {
            int64_t alcp = 0;
            int64_t len = 0;
        };
        std::vector<CandInfo> info;
        info.reserve(cands.size());
        std::vector<int64_t> split_points;
        split_points.reserve(cands.size());

        for (const BcoColdCandidate& c : cands) {
            if (!c.ids || c.len < 2) continue;
            if (c.len == lead_len &&
                std::memcmp(c.ids, lead_ids, static_cast<size_t>(lead_len) * sizeof(int32_t)) == 0) {
                continue;
            }
            const int64_t lim = std::min<int64_t>(lead_len - 1, c.len - 1);
            int64_t raw_lcp = 0;
            while (raw_lcp < lim && c.ids[raw_lcp] == lead_ids[raw_lcp]) ++raw_lcp;
            const int64_t alcp = (raw_lcp / align) * align;
            info.push_back({alcp, c.len});
            if (alcp >= min_abs && alcp - lead_resumed >= eff_min_gain &&
                std::find(split_points.begin(), split_points.end(), alcp) == split_points.end()) {
                split_points.push_back(alcp);
            }
        }
        if (split_points.empty()) return {};

        BcoColdSplitPlan best{};
        for (const int64_t sp : split_points) {
            const int64_t lead_rem = lead_len - 1 - sp;
            const int64_t lead_budget = bco_stage2_lead_reserve(lead_rem, max_read, lead_first_most);
            int64_t co_rows = lead_budget;
            size_t cnt = 0;
            for (const CandInfo& ci : info) {
                if (ci.alcp < sp) continue;
                const int64_t suffix_n = ci.len - 1 - sp;
                if (suffix_n < 0) continue;
                if (co_rows + suffix_n <= max_read) {
                    co_rows += suffix_n;
                    ++cnt;
                }
            }
            if (cnt == 0) continue;
            const int64_t saved = (sp - lead_resumed) * static_cast<int64_t>(cnt);
            if (saved > best.saved_tokens || (saved == best.saved_tokens && sp > best.split_at)) {
                best.split_at = sp;
                best.saved_tokens = saved;
                best.shared_followers = cnt;
            }
        }
        return best;
    } catch (...) {
        return {};
    }
}

}  // namespace strata::poly
