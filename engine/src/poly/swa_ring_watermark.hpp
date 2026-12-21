// src/poly/swa_ring_watermark.hpp - per-sequence monotonic earliest-intact-row watermark for SWA KV rings.
//
// Invariant: for every sequence `s` and every token position `t in [lo(s), pos(s))`, ring slot `t % ring` holds
// token `t`'s exact K/V row. Therefore live-rewinding to any `at <= pos(s)` preserves all `keep` SWA rows
// `[max(0, at - keep), at)` iff `lo(s) == 0` (ring never wrapped) or `at >= lo(s) + keep`.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::poly {

struct SwaRingWatermark {
    std::vector<int64_t> lo_;

    void clear() { lo_.clear(); }

    void ensure(int seq_cap) {
        if (seq_cap <= 0) return;
        const size_t need = (size_t) seq_cap;
        if (lo_.size() < need) lo_.resize(need, 0);
    }

    void reset(int seq) {
        if (seq >= 0 && (size_t) seq < lo_.size()) lo_[(size_t) seq] = 0;
    }

    void copy(int dst, int src) {
        if (dst < 0 || src < 0) return;
        ensure(std::max(dst, src) + 1);
        lo_[(size_t) dst] = lo_[(size_t) src];
    }

    /// Record that tokens up to `end_pos` (exclusive) were written into `seq`'s SWA ring of length `ring`.
    /// Must include speculative/draft tokens (e.g. full `pos + t` in window/burst) even if keep() discards the tail.
    void note_write(int seq, int64_t end_pos, int ring) {
        if (ring <= 0 || seq < 0) return;
        ensure(seq + 1);
        if (end_pos > ring) lo_[(size_t) seq] = std::max<int64_t>(lo_[(size_t) seq], end_pos - ring);
    }

    /// Record that a saved snapshot at `pos` loaded `keep` rows `[max(0, pos - keep), pos)` into `seq`'s ring.
    void note_load(int seq, int64_t pos, int keep) {
        if (keep <= 0 || seq < 0) return;
        ensure(seq + 1);
        lo_[(size_t) seq] = std::max<int64_t>(0, pos - keep);
    }

    /// Earliest token position directly reachable via `load_state(nullptr, at)` for `seq` (`INT64_MAX` if invalid).
    int64_t floor(int seq, int keep) const {
        if (keep <= 0 || seq < 0 || (size_t) seq >= lo_.size()) return INT64_MAX;
        const int64_t v = lo_[(size_t) seq];
        return v == 0 ? 0 : v + keep;
    }

    int64_t lo(int seq) const {
        return (seq >= 0 && (size_t) seq < lo_.size()) ? lo_[(size_t) seq] : 0;
    }
};

}  // namespace strata::poly
