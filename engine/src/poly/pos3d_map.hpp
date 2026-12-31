// src/poly/pos3d_map.hpp - sparse 3D rotary position overrides (Canvas M-RoPE / multimodal frames).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace strata::poly {

/// One contiguous run of sequence rows `[at, at + n)` carrying explicit `(t, h, w)` rotary positions.
/// Rows following the span (until the next span, if any) advance linearly on all three axes starting at `after_pos`.
struct Pos3dSpan {
    int64_t at = 0;
    int64_t n = 0;
    int64_t after_pos = 0;
    std::vector<int32_t> thw;   ///< flat length `3 * n`: `[t0, h0, w0, t1, h1, w1, ...]`
};

/// Linear rotary anchor introduced by KV compaction (`compact()`): rows starting at physical index `at`
/// continue advancing linearly on all three axes from `base_pos` until superseded by a later span or anchor.
struct Pos3dLinearAnchor {
    int64_t at = 0;
    int64_t base_pos = 0;
};

/// Filters spans strictly covered by `[0, prefix_len)` (symmetric to `clip_images_to_prefix`).
inline std::vector<Pos3dSpan> clip_pos3d_to_prefix(const std::vector<Pos3dSpan>& spans, int64_t prefix_len) {
    std::vector<Pos3dSpan> out;
    if (prefix_len <= 0 || spans.empty()) return out;
    out.reserve(spans.size());
    for (const auto& sp : spans) {
        if (sp.n > 0 && sp.at <= prefix_len - sp.n) out.push_back(sp);
    }
    return out;
}

class Pos3dMap {
public:
    static constexpr int64_t kMaxSpanRows = 1LL << 24;

    bool empty() const noexcept { return spans_.empty() && anchors_.empty(); }
    const std::vector<Pos3dSpan>& spans() const noexcept { return spans_; }
    const std::vector<Pos3dLinearAnchor>& anchors() const noexcept { return anchors_; }
    uint64_t version() const noexcept { return version_; }

    /// Deterministic 64-bit FNV-1a hash over all spans, 3D coordinates, and compaction linear anchors.
    uint64_t hash() const noexcept {
        uint64_t h = 14695981039346656037ULL;
        const auto mix_u64 = [&](uint64_t v) noexcept {
            for (int i = 0; i < 8; ++i) {
                h ^= static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
                h *= 1099511628211ULL;
            }
        };
        const auto mix_u32 = [&](uint32_t v) noexcept {
            for (int i = 0; i < 4; ++i) {
                h ^= static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
                h *= 1099511628211ULL;
            }
        };
        mix_u64(static_cast<uint64_t>(spans_.size()));
        for (const auto& sp : spans_) {
            mix_u64(static_cast<uint64_t>(sp.at));
            mix_u64(static_cast<uint64_t>(sp.n));
            mix_u64(static_cast<uint64_t>(sp.after_pos));
            for (int32_t c : sp.thw) mix_u32(static_cast<uint32_t>(c));
        }
        mix_u64(static_cast<uint64_t>(anchors_.size()));
        for (const auto& a : anchors_) {
            mix_u64(static_cast<uint64_t>(a.at));
            mix_u64(static_cast<uint64_t>(a.base_pos));
        }
        return h;
    }

    void clear() noexcept {
        spans_.clear();
        anchors_.clear();
        ++version_;
    }

    /// Replaces the map with `spans`, validating ordering, non-overlap, bounds, and `thw.size() == 3 * n`.
    void set(std::vector<Pos3dSpan> spans) {
        int64_t min_at = 0;
        for (const auto& sp : spans) {
            validate_span(sp, min_at);
            min_at = sp.at + sp.n;
        }
        spans_ = std::move(spans);
        anchors_.clear();
        ++version_;
    }

    /// Appends one validated span strictly at or after the previous span's end (streaming seam).
    void append(Pos3dSpan span) {
        const int64_t min_at = spans_.empty() ? 0 : (spans_.back().at + spans_.back().n);
        validate_span(span, min_at);
        spans_.push_back(std::move(span));
        ++version_;
    }

    /// Truncates the map to sequence length `new_pos`, dropping any span not fully within `[0, new_pos)`
    /// and any compaction anchor strictly beyond `new_pos`.
    void truncate(int64_t new_pos) {
        if (new_pos < 0) throw std::logic_error("pos3d: truncate position must be non-negative");
        while (!spans_.empty() && spans_.back().at + spans_.back().n > new_pos) spans_.pop_back();
        while (!anchors_.empty() && anchors_.back().at > new_pos) anchors_.pop_back();
        ++version_;
    }

    /// Returns true iff KV rows `[keep_prefix, drop_end)` can be compacted without splitting any 3D span.
    bool can_compact(int64_t keep_prefix, int64_t drop_end) const noexcept {
        if (keep_prefix < 0 || drop_end <= keep_prefix) return false;
        for (const auto& sp : spans_) {
            const int64_t sp_end = sp.at + sp.n;
            if ((sp.at < keep_prefix && keep_prefix < sp_end) || (sp.at < drop_end && drop_end < sp_end)) {
                return false;
            }
        }
        return true;
    }

    /// Shifts spans and anchors after dropping KV rows `[keep_prefix, drop_end)`, preserving monotonic
    /// 3D rotary coordinates for all retained rows `[keep_prefix, ...)` and future rows without re-rotating keys.
    void compact(int64_t keep_prefix, int64_t drop_end) {
        if (!can_compact(keep_prefix, drop_end)) {
            throw std::logic_error("pos3d: cannot compact across invalid range or split 3D span");
        }
        int32_t thw_drop[3] = {0, 0, 0};
        turn_of(drop_end, thw_drop);
        const int64_t delta = drop_end - keep_prefix;
        bool span_at_drop = false;

        std::vector<Pos3dSpan> new_spans;
        new_spans.reserve(spans_.size());
        for (const auto& sp : spans_) {
            const int64_t sp_end = sp.at + sp.n;
            if (sp_end <= keep_prefix) {
                new_spans.push_back(sp);
            } else if (sp.at >= drop_end) {
                if (sp.at == drop_end) span_at_drop = true;
                Pos3dSpan shifted = sp;
                shifted.at -= delta;
                new_spans.push_back(std::move(shifted));
            }
        }

        std::vector<Pos3dLinearAnchor> new_anchors;
        new_anchors.reserve(anchors_.size() + 1u);
        for (const auto& a : anchors_) {
            if (a.at < keep_prefix) {
                new_anchors.push_back(a);
            } else if (a.at >= drop_end) {
                new_anchors.push_back(Pos3dLinearAnchor{a.at - delta, a.base_pos});
            }
        }

        if (!span_at_drop) {
            const Pos3dLinearAnchor anc{keep_prefix, static_cast<int64_t>(thw_drop[0])};
            const auto it = std::lower_bound(
                new_anchors.begin(), new_anchors.end(), keep_prefix,
                [](const Pos3dLinearAnchor& a, int64_t k) noexcept { return a.at < k; });
            if (it != new_anchors.end() && it->at == keep_prefix) {
                *it = anc;
            } else {
                new_anchors.insert(it, anc);
            }
        }

        spans_.swap(new_spans);
        anchors_.swap(new_anchors);
        ++version_;
    }

    std::vector<Pos3dSpan> clip_to_prefix(int64_t prefix_len) const {
        return clip_pos3d_to_prefix(spans_, prefix_len);
    }

    /// True iff any span intersects `[pos, pos + count)` or any linear anchor seam lies strictly inside `(pos, end)`.
    bool overlaps(int64_t pos, int64_t count) const noexcept {
        if (count <= 0 || (spans_.empty() && anchors_.empty())) return false;
        const int64_t end = (pos > std::numeric_limits<int64_t>::max() - count)
                                ? std::numeric_limits<int64_t>::max()
                                : (pos + count);
        if (!spans_.empty()) {
            const auto it = std::upper_bound(spans_.begin(), spans_.end(), pos,
                                             [](int64_t p, const Pos3dSpan& s) noexcept { return p < s.at + s.n; });
            if (it != spans_.end() && it->at < end) return true;
        }
        if (!anchors_.empty()) {
            const auto ait = std::upper_bound(anchors_.begin(), anchors_.end(), pos,
                                              [](int64_t p, const Pos3dLinearAnchor& a) noexcept { return p < a.at; });
            if (ait != anchors_.end() && ait->at < end) return true;
        }
        return false;
    }

    /// Updates `in_span` if row `i` lies inside a span, else lowers `next_at = min(next_at, boundary)` for the first
    /// span or linear anchor starting after `i` within `end_limit`.
    void next_boundary(int64_t i, int64_t end_limit, bool& in_span, int64_t& next_at) const noexcept {
        if (i >= end_limit) return;
        if (!spans_.empty()) {
            const auto it = std::upper_bound(spans_.begin(), spans_.end(), i,
                                             [](int64_t p, const Pos3dSpan& s) noexcept { return p < s.at + s.n; });
            if (it != spans_.end()) {
                if (i >= it->at) {
                    in_span = true;
                } else if (it->at < end_limit && it->at < next_at) {
                    next_at = it->at;
                }
            }
        }
        if (!in_span && !anchors_.empty()) {
            const auto ait = std::upper_bound(anchors_.begin(), anchors_.end(), i,
                                              [](int64_t p, const Pos3dLinearAnchor& a) noexcept { return p < a.at; });
            if (ait != anchors_.end() && ait->at < end_limit && ait->at < next_at) {
                next_at = ait->at;
            }
        }
    }

    /// Resolves `(t, h, w)` for sequence row `row` in `O(log K)` time.
    void turn_of(int64_t row, int32_t* thw_out) const noexcept {
        const auto sp_it = std::upper_bound(spans_.begin(), spans_.end(), row,
                                            [](int64_t r, const Pos3dSpan& s) noexcept { return r < s.at; });
        const bool has_sp = (sp_it != spans_.begin());
        int64_t sp_end = 0;
        int64_t sp_after = 0;
        if (has_sp) {
            const Pos3dSpan& sp = *(sp_it - 1);
            sp_end = sp.at + sp.n;
            if (row < sp_end) {
                const size_t off = static_cast<size_t>(row - sp.at) * 3u;
                thw_out[0] = sp.thw[off];
                thw_out[1] = sp.thw[off + 1];
                thw_out[2] = sp.thw[off + 2];
                return;
            }
            sp_after = sp.after_pos;
        }
        const auto anc_it = std::upper_bound(anchors_.begin(), anchors_.end(), row,
                                             [](int64_t r, const Pos3dLinearAnchor& a) noexcept { return r < a.at; });
        int64_t p = row;
        if (anc_it != anchors_.begin()) {
            const Pos3dLinearAnchor& anc = *(anc_it - 1);
            if (!has_sp || anc.at >= sp_end) {
                p = anc.base_pos + (row - anc.at);
            } else {
                p = sp_after + (row - sp_end);
            }
        } else if (has_sp) {
            p = sp_after + (row - sp_end);
        }
        thw_out[0] = static_cast<int32_t>(p);
        thw_out[1] = static_cast<int32_t>(p);
        thw_out[2] = static_cast<int32_t>(p);
    }

private:
    static void validate_span(const Pos3dSpan& sp, int64_t min_at) {
        if (sp.at < 0) throw std::logic_error("pos3d: span start must be non-negative");
        if (sp.n < 1 || sp.n > kMaxSpanRows) throw std::logic_error("pos3d: span length out of range");
        if (sp.at > std::numeric_limits<int64_t>::max() - sp.n)
            throw std::logic_error("pos3d: span end overflows int64");
        if (sp.at < min_at) throw std::logic_error("pos3d: spans must be strictly sorted and non-overlapping");
        if (sp.after_pos < 0) throw std::logic_error("pos3d: after_pos must be non-negative");
        if (sp.thw.size() != static_cast<size_t>(sp.n) * 3u)
            throw std::logic_error("pos3d: thw length must equal 3 * n");
    }

    std::vector<Pos3dSpan> spans_;
    std::vector<Pos3dLinearAnchor> anchors_;
    uint64_t version_ = 0;
};

}   // namespace strata::poly
