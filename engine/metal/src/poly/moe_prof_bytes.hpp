#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace strata::poly {

/// Analytical coupon-collector expectation of distinct experts touched when `n_tok`
/// tokens each route to `k = clamp(n_used, 1, n_expert)` distinct experts out of `n_expert`,
/// given `count` total routed expert slots executed in the dispatch.
///
/// Pure C++17, zero GPU sync, zero heap allocations.
inline double expected_unique_experts(int n_expert, int n_used, int n_tok, int count) noexcept {
    if (count <= 0) return 0.0;
    if (n_expert <= 0) return static_cast<double>(count);
    const int k = std::clamp(n_used, 1, n_expert);
    if (n_tok <= 1 || count <= k) {
        return static_cast<double>(std::min(count, n_expert));
    }
    if (k >= n_expert) {
        return static_cast<double>(n_expert);
    }
    const double e = static_cast<double>(n_expert);
    const double p_miss = 1.0 - static_cast<double>(k) / e;
    const double raw = e * (1.0 - std::pow(p_miss, static_cast<double>(n_tok)));
    const double lo = static_cast<double>(std::min(count, k));
    const double hi = static_cast<double>(std::min(count, n_expert));
    return std::clamp(raw, lo, hi);
}

/// Exact count of distinct non-null pointers in `ptrs[0..count)` using stack storage only
/// (zero heap allocations).
inline int exact_unique_ptrs(const void* const* ptrs, int count) noexcept {
    if (!ptrs || count <= 0) return 0;
    constexpr int kStackCap = 64;
    const void* seen[kStackCap];
    int n_seen = 0;
    int extra_unique = 0;
    for (int i = 0; i < count; ++i) {
        const void* p = ptrs[i];
        if (!p) continue;
        bool dup = false;
        for (int j = 0; j < n_seen; ++j) {
            if (seen[j] == p) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        if (n_seen < kStackCap) {
            seen[n_seen++] = p;
        } else {
            for (int j = 0; j < i; ++j) {
                if (ptrs[j] == p) {
                    dup = true;
                    break;
                }
            }
            if (!dup) ++extra_unique;
        }
    }
    return n_seen + extra_unique;
}

/// Weight bytes read by an MoE dispatch scaled by expected distinct experts `E_uniq`
/// instead of total routed slots `count`.
inline uint64_t moe_weight_bytes_euniq(uint64_t bytes_per_expert, int n_expert, int n_used, int n_tok,
                                       int count) noexcept {
    if (bytes_per_expert == 0 || count <= 0) return 0ULL;
    const double e_uniq = expected_unique_experts(n_expert, n_used, n_tok, count);
    if (!(e_uniq > 0.0)) return 0ULL;
    const double scaled = static_cast<double>(bytes_per_expert) * e_uniq;
    if (!(scaled > 0.0)) return 0ULL;
    return static_cast<uint64_t>(std::llround(scaled));
}

}  // namespace strata::poly
