#pragma once
// src/poly/cuda_agg_route_scatter.hpp - Pure C++17 bit-exact multi-threaded (and sequential)
// CPU routing histogram and expert-grouped scatter helper for Engine::cuda_moe_rows_agg().
//
// Zero CUDA/HIP/OS/heavy headers so all backends and standalone host unit tests share the exact logic.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::poly {

inline constexpr int kCudaAggRouteScatterMinTokens = 2048;
inline constexpr int kCudaAggRouteScatterMaxExperts = 1024;
inline constexpr int kCudaAggRouteScatterMaxParts = 16;
inline constexpr int kCudaAggRouteScatterMinTokensPerPart = 1024;

struct CudaAggRouteScatterCounts {
    int rg_all = 0;
    int rc_all = 0;
};

/// Number of parallel token partitions to use for cuda_agg_route_scatter().
/// Returns 1 (sequential) unless parallel execution is enabled, max_threads >= 2,
/// win_tokens >= 2048, n_used > 0, and 0 < n_expert <= 1024.
constexpr int cuda_agg_route_scatter_parts(int win_tokens, int n_used, int n_expert,
                                           int max_threads, bool allow_parallel = true) noexcept {
    if (!allow_parallel || max_threads < 2 || win_tokens < kCudaAggRouteScatterMinTokens ||
        n_used <= 0 || n_expert <= 0 || n_expert > kCudaAggRouteScatterMaxExperts) {
        return 1;
    }
    const int by_tok = win_tokens / kCudaAggRouteScatterMinTokensPerPart;
    int parts = max_threads;
    if (parts > kCudaAggRouteScatterMaxParts) parts = kCudaAggRouteScatterMaxParts;
    if (parts > by_tok) parts = by_tok;
    return parts >= 2 ? parts : 1;
}

/// Exact inclusive start token index for partition p in [0, parts].
constexpr int cuda_agg_route_scatter_range_begin(int win_tokens, int parts, int p) noexcept {
    return static_cast<int>((static_cast<int64_t>(win_tokens) * static_cast<int64_t>(p)) /
                            static_cast<int64_t>(parts));
}

namespace detail {

inline CudaAggRouteScatterCounts cuda_agg_route_scatter_seq(
    int win_tokens, int n_used, int n_expert,
    const int32_t* ids, const float* wts,
    const uint8_t* const* slot_ptrs, const float* h_s_down,
    std::vector<int32_t>& count, std::vector<int32_t>& exp_off,
    std::vector<int32_t>& exp_cnt, std::vector<int32_t>& row_tok,
    std::vector<float>& row_w) {
    if (n_expert <= 0) {
        count.clear();
        exp_off.clear();
        exp_cnt.clear();
        row_tok.clear();
        row_w.clear();
        return {0, 0};
    }
    count.assign(static_cast<size_t>(n_expert), 0);
    exp_off.assign(static_cast<size_t>(n_expert), 0);
    exp_cnt.assign(static_cast<size_t>(n_expert), 0);
    if (win_tokens <= 0 || n_used <= 0 || ids == nullptr || wts == nullptr) {
        row_tok.clear();
        row_w.clear();
        return {0, 0};
    }

    const uint32_t ne_u = static_cast<uint32_t>(n_expert);
    const size_t nu_sz = static_cast<size_t>(n_used);
    const size_t rr_all = static_cast<size_t>(win_tokens) * nu_sz;
    int32_t* const cnt_ptr = count.data();
    for (size_t i = 0; i < rr_all; ++i) {
        const int32_t id = ids[i];
        if (static_cast<uint32_t>(id) >= ne_u) continue;
        ++cnt_ptr[static_cast<size_t>(id)];
    }

    int off = 0;
    int rc_all = 0;
    int32_t* const off_ptr = exp_off.data();
    for (int e = 0; e < n_expert; ++e) {
        const size_t ue = static_cast<size_t>(e);
        const int32_t c = cnt_ptr[ue];
        off_ptr[ue] = off;
        off += c;
        if (slot_ptrs != nullptr && slot_ptrs[ue] != nullptr) rc_all += c;
    }
    const int rg_all = off;
    row_tok.resize(static_cast<size_t>(rg_all));
    row_w.resize(static_cast<size_t>(rg_all));
    if (rg_all == 0) return {0, 0};

    int32_t* const cur_ptr = exp_cnt.data();
    int32_t* const out_tok = row_tok.data();
    float* const out_w = row_w.data();
    if (h_s_down != nullptr) {
        for (int t = 0; t < win_tokens; ++t) {
            const size_t base = static_cast<size_t>(t) * nu_sz;
            for (int k = 0; k < n_used; ++k) {
                const int32_t id = ids[base + static_cast<size_t>(k)];
                if (static_cast<uint32_t>(id) >= ne_u) continue;
                const size_t u_id = static_cast<size_t>(id);
                const int32_t pos = off_ptr[u_id] + cur_ptr[u_id]++;
                out_tok[static_cast<size_t>(pos)] = t;
                out_w[static_cast<size_t>(pos)] = wts[base + static_cast<size_t>(k)] * h_s_down[u_id];
            }
        }
    } else {
        for (int t = 0; t < win_tokens; ++t) {
            const size_t base = static_cast<size_t>(t) * nu_sz;
            for (int k = 0; k < n_used; ++k) {
                const int32_t id = ids[base + static_cast<size_t>(k)];
                if (static_cast<uint32_t>(id) >= ne_u) continue;
                const size_t u_id = static_cast<size_t>(id);
                const int32_t pos = off_ptr[u_id] + cur_ptr[u_id]++;
                out_tok[static_cast<size_t>(pos)] = t;
                out_w[static_cast<size_t>(pos)] = wts[base + static_cast<size_t>(k)];
            }
        }
    }
    return {rg_all, rc_all};
}

}  // namespace detail

/// Bit-exact expert histogram and scatter for Engine::cuda_moe_rows_agg().
///
/// Produces identical count, exp_off, exp_cnt (== count), row_tok, row_w, rg_all, and rc_all
/// to the sequential loop. When parallel execution is active (parts >= 2), partitions tokens
/// into contiguous non-overlapping ranges [t0, t1), tallies disjoint 64-byte-aligned per-worker
/// histograms, computes exact per-worker prefix write offsets in-place on the main thread, and
/// scatters in exact ascending (t, k) order within each worker's disjoint output sub-ranges.
template <typename Pool>
CudaAggRouteScatterCounts cuda_agg_route_scatter(
    int win_tokens, int n_used, int n_expert,
    const int32_t* ids, const float* wts,
    const uint8_t* const* slot_ptrs, const float* h_s_down,
    std::vector<int32_t>& count, std::vector<int32_t>& exp_off,
    std::vector<int32_t>& exp_cnt, std::vector<int32_t>& row_tok,
    std::vector<float>& row_w,
    Pool* workers, bool allow_parallel = true) {
    if (n_expert <= 0 || win_tokens <= 0 || n_used <= 0 || ids == nullptr || wts == nullptr) {
        return detail::cuda_agg_route_scatter_seq(
            win_tokens, n_used, n_expert, ids, wts, slot_ptrs, h_s_down,
            count, exp_off, exp_cnt, row_tok, row_w);
    }
    const int max_threads = (allow_parallel && workers != nullptr) ? workers->threads() : 1;
    const int parts = cuda_agg_route_scatter_parts(win_tokens, n_used, n_expert, max_threads, allow_parallel);
    if (parts <= 1) {
        return detail::cuda_agg_route_scatter_seq(
            win_tokens, n_used, n_expert, ids, wts, slot_ptrs, h_s_down,
            count, exp_off, exp_cnt, row_tok, row_w);
    }

    // Pad per-worker slice to 64-byte cache lines (16 x int32_t) and align the base pointer
    // to 64 bytes to eliminate false sharing across workers. Avoid heap allocation on the
    // common <= 256-expert path (<= 16 KiB on the calling thread stack).
    const size_t stride = static_cast<size_t>((n_expert + 15) & ~15);
    const size_t total_cells = static_cast<size_t>(parts) * stride;
    constexpr size_t kStackCells = 4096u;  // 16 parts x 256 experts = 16 KiB
    alignas(64) int32_t stack_buf[kStackCells];
    std::vector<int32_t> heap_buf;
    int32_t* scratch = stack_buf;
    if (total_cells > kStackCells) {
        heap_buf.resize(total_cells + 16u);
        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(heap_buf.data());
        const size_t align_pad = static_cast<size_t>((64u - (raw_addr & 63u)) & 63u) / sizeof(int32_t);
        scratch = heap_buf.data() + align_pad;
    }

    const uint32_t ne_u = static_cast<uint32_t>(n_expert);
    const size_t nu_sz = static_cast<size_t>(n_used);
    const size_t cnt_bytes = static_cast<size_t>(n_expert) * sizeof(int32_t);

    // Pass 1: per-partition local expert histogram on strictly disjoint token ranges [t0, t1).
    workers->run(parts, [win_tokens, parts, nu_sz, ne_u, cnt_bytes, ids, scratch, stride](int p) {
        const int t0 = cuda_agg_route_scatter_range_begin(win_tokens, parts, p);
        const int t1 = cuda_agg_route_scatter_range_begin(win_tokens, parts, p + 1);
        const size_t i0 = static_cast<size_t>(t0) * nu_sz;
        const size_t i1 = static_cast<size_t>(t1) * nu_sz;
        int32_t* const my_cnt = scratch + static_cast<size_t>(p) * stride;
        std::memset(my_cnt, 0, cnt_bytes);
        for (size_t i = i0; i < i1; ++i) {
            const int32_t id = ids[i];
            if (static_cast<uint32_t>(id) >= ne_u) continue;
            ++my_cnt[static_cast<size_t>(id)];
        }
    });

    // Main-thread prefix sum (O(parts * n_expert)): compute global count, exp_off, exp_cnt,
    // rg_all, rc_all, and turn scratch[p * stride + e] in-place into exact per-worker write offsets.
    count.resize(static_cast<size_t>(n_expert));
    exp_off.resize(static_cast<size_t>(n_expert));
    exp_cnt.resize(static_cast<size_t>(n_expert));
    int32_t* const cnt_ptr = count.data();
    int32_t* const off_ptr = exp_off.data();
    int32_t* const exp_cnt_ptr = exp_cnt.data();
    int off = 0;
    int rc_all = 0;
    for (int e = 0; e < n_expert; ++e) {
        const size_t ue = static_cast<size_t>(e);
        off_ptr[ue] = off;
        int sum = 0;
        for (int p = 0; p < parts; ++p) {
            int32_t& cell = scratch[static_cast<size_t>(p) * stride + ue];
            const int32_t c = cell;
            cell = off + sum;
            sum += c;
        }
        cnt_ptr[ue] = sum;
        exp_cnt_ptr[ue] = sum;
        off += sum;
        if (slot_ptrs != nullptr && slot_ptrs[ue] != nullptr) rc_all += sum;
    }
    const int rg_all = off;
    row_tok.resize(static_cast<size_t>(rg_all));
    row_w.resize(static_cast<size_t>(rg_all));
    if (rg_all == 0) return {0, 0};

    // Pass 2: each worker scans its exact same [t0, t1) range in ascending (t, k) order and
    // scatters into disjoint pre-assigned output sub-ranges.
    int32_t* const out_tok = row_tok.data();
    float* const out_w = row_w.data();
    workers->run(parts, [win_tokens, parts, n_used, nu_sz, ne_u, ids, wts, h_s_down, scratch, stride, out_tok, out_w](int p) {
        const int t0 = cuda_agg_route_scatter_range_begin(win_tokens, parts, p);
        const int t1 = cuda_agg_route_scatter_range_begin(win_tokens, parts, p + 1);
        int32_t* const my_off = scratch + static_cast<size_t>(p) * stride;
        if (h_s_down != nullptr) {
            for (int t = t0; t < t1; ++t) {
                const size_t base = static_cast<size_t>(t) * nu_sz;
                for (int k = 0; k < n_used; ++k) {
                    const int32_t id = ids[base + static_cast<size_t>(k)];
                    if (static_cast<uint32_t>(id) >= ne_u) continue;
                    const size_t u_id = static_cast<size_t>(id);
                    const int32_t pos = my_off[u_id]++;
                    out_tok[static_cast<size_t>(pos)] = t;
                    out_w[static_cast<size_t>(pos)] = wts[base + static_cast<size_t>(k)] * h_s_down[u_id];
                }
            }
        } else {
            for (int t = t0; t < t1; ++t) {
                const size_t base = static_cast<size_t>(t) * nu_sz;
                for (int k = 0; k < n_used; ++k) {
                    const int32_t id = ids[base + static_cast<size_t>(k)];
                    if (static_cast<uint32_t>(id) >= ne_u) continue;
                    const size_t u_id = static_cast<size_t>(id);
                    const int32_t pos = my_off[u_id]++;
                    out_tok[static_cast<size_t>(pos)] = t;
                    out_w[static_cast<size_t>(pos)] = wts[base + static_cast<size_t>(k)];
                }
            }
        }
    });

    return {rg_all, rc_all};
}

/// Overload accepting nullptr directly for sequential execution without a worker pool type.
inline CudaAggRouteScatterCounts cuda_agg_route_scatter(
    int win_tokens, int n_used, int n_expert,
    const int32_t* ids, const float* wts,
    const uint8_t* const* slot_ptrs, const float* h_s_down,
    std::vector<int32_t>& count, std::vector<int32_t>& exp_off,
    std::vector<int32_t>& exp_cnt, std::vector<int32_t>& row_tok,
    std::vector<float>& row_w,
    std::nullptr_t, bool /*allow_parallel*/ = true) {
    return detail::cuda_agg_route_scatter_seq(
        win_tokens, n_used, n_expert, ids, wts, slot_ptrs, h_s_down,
        count, exp_off, exp_cnt, row_tok, row_w);
}

}  // namespace strata::poly
