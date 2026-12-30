// src/poly/cuda_uma.hpp - Pure C++17 interval merging, protected-range exclusion, and inward page alignment
// helpers for Linux integrated UMA duplicate GGUF page-cache eviction (zero platform/CUDA headers).
#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace strata::poly {

/// Sort and merge overlapping or adjacent raw byte intervals [lo, hi), dropping empty/inverted entries.
inline std::vector<std::pair<size_t, size_t>> merge_raw_spans(
    std::vector<std::pair<size_t, size_t>> raw_intervals) {
    std::vector<std::pair<size_t, size_t>> merged;
    if (raw_intervals.empty()) return merged;
    std::sort(raw_intervals.begin(), raw_intervals.end());
    merged.reserve(raw_intervals.size());
    for (const auto& iv : raw_intervals) {
        if (iv.second <= iv.first) continue;
        if (!merged.empty() && iv.first <= merged.back().second) {
            merged.back().second = std::max(merged.back().second, iv.second);
        } else {
            merged.push_back(iv);
        }
    }
    return merged;
}

/// Subtract any protected byte intervals (e.g. CPU-resident `tok_embd_`) from sorted, disjoint `merged` spans.
/// Output remains sorted and disjoint.
inline std::vector<std::pair<size_t, size_t>> subtract_protected_spans(
    const std::vector<std::pair<size_t, size_t>>& merged,
    std::vector<std::pair<size_t, size_t>> protected_intervals) {
    if (merged.empty() || protected_intervals.empty()) return merged;
    const auto prot = merge_raw_spans(std::move(protected_intervals));
    if (prot.empty()) return merged;

    std::vector<std::pair<size_t, size_t>> out;
    out.reserve(merged.size() + prot.size());
    size_t pi = 0;
    for (const auto& iv : merged) {
        size_t lo = iv.first;
        const size_t hi = iv.second;
        if (hi <= lo) continue;
        while (pi < prot.size() && prot[pi].second <= lo) ++pi;
        size_t pj = pi;
        while (pj < prot.size() && prot[pj].first < hi) {
            if (prot[pj].first > lo) {
                out.emplace_back(lo, prot[pj].first);
            }
            if (prot[pj].second >= hi) {
                lo = hi;
                break;
            }
            lo = std::max(lo, prot[pj].second);
            ++pj;
        }
        if (lo < hi) out.emplace_back(lo, hi);
    }
    return out;
}

/// Merge overlapping/adjacent raw byte intervals [lo, hi) FIRST, subtract any protected ranges (such as
/// `tok_embd_`), and THEN apply inward page alignment (ceil start, floor end).
/// Preserves exact safety boundaries against unuploaded or protected neighbors while evicting 100% of
/// interior pages across contiguous uploaded spans (including on 64 KiB ARM64 kernels).
inline std::vector<std::pair<size_t, size_t>> merge_and_page_align_inward(
    std::vector<std::pair<size_t, size_t>> raw_intervals, size_t page_size,
    std::vector<std::pair<size_t, size_t>> protected_intervals = {}) {
    std::vector<std::pair<size_t, size_t>> out;
    if (raw_intervals.empty() || page_size == 0) return out;
    const auto merged = merge_raw_spans(std::move(raw_intervals));
    const auto safe = subtract_protected_spans(merged, std::move(protected_intervals));
    out.reserve(safe.size());
    for (const auto& iv : safe) {
        const size_t rem = iv.first % page_size;
        if (rem != 0 && iv.first > std::numeric_limits<size_t>::max() - (page_size - rem)) continue;
        const size_t a = rem == 0 ? iv.first : iv.first + (page_size - rem);
        const size_t b = iv.second - (iv.second % page_size);
        if (b > a) out.emplace_back(a, b);
    }
    return out;
}

}  // namespace strata::poly
