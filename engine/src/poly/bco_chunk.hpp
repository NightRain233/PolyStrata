// src/poly/bco_chunk.hpp - piece-budgeted chunk planning for BCO (co_read) prefill.
//
// Header-only, GPU-free C++20 helpers used by Session::generate() under opt-in
// STRATA_POLY_BCO_CHUNK=1 so lead and follower BCO prompts advance together inside
// each bounded prefill piece (<= min(piece_budget, max_read)) and yield to active
// decode bursts between pieces.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::poly {

// Plans one bounded prefill piece across the lead prompt (`lead_avail` tokens remaining
// before the final token) and remaining BCO followers (`co_rem`).
//
// CoReadT must expose `.seq`, `.tokens`, `.n`, and `.start_pos` (e.g. Engine::CoRead).
// Uses two-pass proportional water-filling:
//   Pass 1 distributes a fair share across lead + active followers so they advance together
//   in the same Engine::read() pass (preserving BCO MoE amortization).
//   Pass 2 tops up any leftover budget across streams with remaining capacity so pieces stay
//   maximally full when some streams are shorter than their fair share.
//
// Guarantees (when `std::min(piece_budget, max_read) >= 1`):
//   - `0 <= out_lead_m <= std::max<int64_t>(0, lead_avail)`
//   - `lead_avail > 0` => `out_lead_m >= 1` (strict forward progress)
//   - `lead_avail <= 0` and any `co_rem[k].n > 0` => `!out_co_piece.empty()` and sum(`n`) >= 1
//   - `out_lead_m + sum(out_co_piece[j].n) <= std::min(piece_budget, max_read)`
//   - Every entry in `out_co_piece` has `n >= 1` and exact `seq`, `tokens`, `start_pos` from `co_rem`.
template <class CoReadT>
inline void plan_bco_piece(int64_t lead_avail,
                           const std::vector<CoReadT>& co_rem,
                           int64_t piece_budget,
                           int64_t max_read,
                           int64_t& out_lead_m,
                           std::vector<CoReadT>& out_co_piece,
                           std::vector<size_t>& out_co_indices) {
    out_lead_m = 0;
    out_co_piece.clear();
    out_co_indices.clear();

    const int64_t budget = std::min(piece_budget, max_read);
    if (budget < 1) return;

    const int64_t eff_lead = std::max<int64_t>(0, lead_avail);
    int64_t active_followers = 0;
    for (const auto& c : co_rem) {
        if (c.n > 0) ++active_followers;
    }
    const int64_t active_streams = (eff_lead > 0 ? 1 : 0) + active_followers;
    if (active_streams == 0) return;

    int64_t rem = budget;
    if (eff_lead > 0) {
        const int64_t share = std::max<int64_t>(1, rem / active_streams);
        out_lead_m = std::min(eff_lead, std::min(share, rem));
        rem -= out_lead_m;
    }

    out_co_piece.reserve(co_rem.size());
    out_co_indices.reserve(co_rem.size());
    int64_t rem_f = active_followers;
    for (size_t k = 0; k < co_rem.size() && rem > 0; ++k) {
        if (co_rem[k].n <= 0) continue;
        const int64_t f_share = std::max<int64_t>(1, rem / rem_f);
        const int64_t take = std::min<int64_t>(co_rem[k].n, std::min(f_share, rem));
        CoReadT item = co_rem[k];
        item.n = static_cast<int>(take);
        out_co_piece.push_back(item);
        out_co_indices.push_back(k);
        rem -= take;
        --rem_f;
    }

    // Pass 2: redistribute any leftover budget when earlier streams finished early.
    if (rem > 0 && out_lead_m < eff_lead) {
        const int64_t add = std::min(rem, eff_lead - out_lead_m);
        out_lead_m += add;
        rem -= add;
    }
    for (size_t j = 0; j < out_co_piece.size() && rem > 0; ++j) {
        const size_t k = out_co_indices[j];
        const int64_t avail = static_cast<int64_t>(co_rem[k].n) - static_cast<int64_t>(out_co_piece[j].n);
        if (avail > 0) {
            const int64_t add = std::min(rem, avail);
            out_co_piece[j].n += static_cast<int>(add);
            rem -= add;
        }
    }
}

// Advances each follower in `co_rem` by the tokens read in `co_piece` and erases
// completed followers (`n <= 0`), preserving the relative order of remaining followers.
template <class CoReadT>
inline void commit_bco_piece(std::vector<CoReadT>& co_rem,
                             const std::vector<CoReadT>& co_piece,
                             const std::vector<size_t>& co_indices) {
    const size_t count = std::min(co_piece.size(), co_indices.size());
    for (size_t j = 0; j < count; ++j) {
        const size_t k = co_indices[j];
        if (k >= co_rem.size()) continue;
        const int taken = co_piece[j].n;
        if (taken <= 0) continue;
        const int step = std::min(taken, co_rem[k].n);
        if (co_rem[k].tokens != nullptr) co_rem[k].tokens += step;
        co_rem[k].start_pos += step;
        co_rem[k].n -= step;
    }
    co_rem.erase(
        std::remove_if(co_rem.begin(), co_rem.end(), [](const CoReadT& c) { return c.n <= 0; }),
        co_rem.end());
}

}  // namespace strata::poly
