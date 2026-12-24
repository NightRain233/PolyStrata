#pragma once
// src/poly/cuda_moe_agg.hpp - Pure C++17 planning, layout, ring-slot, and policy helpers for
// opt-in CUDA/HIP large-M token-aggregated MoE prefill (STRATA_POLY_CUDA_MOE_AGG=1).
//
// Zero CUDA/HIP/Windows headers so all backends and standalone host unit tests share the exact logic.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::poly {

inline constexpr int kCudaAggMaxWindow = 4096;
inline constexpr int kCudaAggMaxPacksPerWin = 6;
inline constexpr int kCudaAggRingSlots = 6;   // 2 existing slots in r0 + 4 extra slots in cuda_agg_r_
inline constexpr int kCudaAggTabSlots = 16;   // 16 device/host metadata ring slots (zero mid-layer sync)
inline constexpr int kCudaAggWinOuterDefault = 8192;
inline constexpr int kCudaAggWinOuterMin = 2048;
inline constexpr int kCudaAggWinOuterMax = 16384;

/// Strict opt-in parser for STRATA_POLY_CUDA_MOE_AGG: true iff v == "1".
constexpr bool cuda_moe_agg_flag_on(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

/// Opt-in parser for STRATA_POLY_CUDA_AGG_WIN_OUTER:
/// - nullptr, "", "0", or any non-numeric/negative/trailing-garbage string -> 0 (disabled)
/// - "1" -> 8192 (default Window-Outer token budget)
/// - positive decimal integer -> clamped to [2048, 16384]
constexpr int parse_cuda_agg_win_outer(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 0;
    int64_t val = 0;
    for (size_t i = 0; v[i] != '\0'; ++i) {
        const char c = v[i];
        if (c < '0' || c > '9') return 0;
        if (val <= kCudaAggWinOuterMax) {
            val = val * 10 + (c - '0');
        }
    }
    if (val <= 0) return 0;
    if (val == 1) return kCudaAggWinOuterDefault;
    if (val < kCudaAggWinOuterMin) return kCudaAggWinOuterMin;
    if (val > kCudaAggWinOuterMax) return kCudaAggWinOuterMax;
    return static_cast<int>(val);
}

/// Strict opt-in parser for STRATA_POLY_CUDA_AGG_ASYNC_RETURN: true iff v == "1".
constexpr bool cuda_agg_async_return_flag_on(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

struct CudaAggWindow {
    int p0 = 0;      ///< inclusive first pack index
    int p1 = 0;      ///< exclusive end pack index
    int tokens = 0;  ///< total tokens across packs [p0, p1)
};

/// Partitions packs [0, n_packs) into contiguous windows with (p1 - p0) <= max_packs and tokens <= max_window.
/// If a single pack exceeds max_window, it forms a 1-pack window on its own.
inline std::vector<CudaAggWindow> partition_cuda_agg_windows(const int* pack_m, int n_packs,
                                                             int max_window = kCudaAggMaxWindow,
                                                             int max_packs = kCudaAggMaxPacksPerWin) {
    std::vector<CudaAggWindow> out;
    if (!pack_m || n_packs <= 0) return out;
    if (max_window <= 0) max_window = kCudaAggMaxWindow;
    if (max_packs <= 0) max_packs = kCudaAggMaxPacksPerWin;
    int p = 0;
    while (p < n_packs) {
        const int p0 = p;
        int tokens = 0;
        while (p < n_packs && (p - p0) < max_packs) {
            const int m = pack_m[p] > 0 ? pack_m[p] : 0;
            if (p > p0 && tokens + m > max_window) break;
            tokens += m;
            ++p;
            if (tokens >= max_window) break;
        }
        out.push_back({p0, p, tokens});
    }
    return out;
}

struct CudaAggExpertEntry {
    int32_t expert_id = 0;
    int count = 0;
    int aux_idx = 0;  ///< caller-defined index (e.g., staging slot index)
};

struct CudaAggExpertSlice {
    int32_t expert_id = 0;
    int row_offset = 0;  ///< offset inside [0, entry.count)
    int len = 0;         ///< rows in this slice (1..rr_cap)
    int aux_idx = 0;
};

struct CudaAggSubbatch {
    int total_rows = 0;
    int max_rows = 0;
    std::vector<CudaAggExpertSlice> slices;
};

/// Plans coarse descending-count sub-batches with total_rows <= rr_cap:
/// - Any single expert with count > rr_cap is sliced into chunks of <= rr_cap rows, each its own sub-batch.
/// - Remaining experts are sorted descending by count (tie-break expert_id) and greedily packed up to rr_cap,
///   starting a new sub-batch only when total_rows + count > rr_cap or when max_rows > 128 && max_rows > 2 * count.
inline std::vector<CudaAggSubbatch> plan_cuda_agg_subbatches(const std::vector<CudaAggExpertEntry>& entries,
                                                             int rr_cap) {
    std::vector<CudaAggSubbatch> out;
    if (entries.empty() || rr_cap <= 0) return out;
    std::vector<CudaAggExpertEntry> sorted;
    sorted.reserve(entries.size());
    for (const CudaAggExpertEntry& e : entries) {
        if (e.count > 0) sorted.push_back(e);
    }
    if (sorted.empty()) return out;
    std::sort(sorted.begin(), sorted.end(), [](const CudaAggExpertEntry& a, const CudaAggExpertEntry& b) {
        return a.count != b.count ? a.count > b.count : a.expert_id < b.expert_id;
    });

    for (const CudaAggExpertEntry& e : sorted) {
        if (e.count > rr_cap) {
            for (int off = 0; off < e.count; off += rr_cap) {
                const int len = std::min(rr_cap, e.count - off);
                CudaAggSubbatch sb;
                sb.total_rows = len;
                sb.max_rows = len;
                sb.slices.push_back({e.expert_id, off, len, e.aux_idx});
                out.push_back(std::move(sb));
            }
            continue;
        }
        const bool can_pack =
            !out.empty() &&
            !(out.back().slices.size() == 1 && out.back().slices[0].row_offset > 0) &&
            out.back().total_rows + e.count <= rr_cap &&
            !(out.back().max_rows > 128 && static_cast<int64_t>(out.back().max_rows) > 2LL * e.count);
        if (can_pack) {
            CudaAggSubbatch& cur = out.back();
            cur.slices.push_back({e.expert_id, 0, e.count, e.aux_idx});
            cur.total_rows += e.count;
            cur.max_rows = std::max(cur.max_rows, e.count);
        } else {
            CudaAggSubbatch sb;
            sb.total_rows = e.count;
            sb.max_rows = e.count;
            sb.slices.push_back({e.expert_id, 0, e.count, e.aux_idx});
            out.push_back(std::move(sb));
        }
    }
    return out;
}

/// Monotonic 6-slot residual ring mapping across all (layer_turn, pack_idx) executions.
constexpr int cuda_agg_ring_slot(int layer_turn, int n_packs, int pack_idx) noexcept {
    return static_cast<int>((static_cast<int64_t>(layer_turn) * n_packs + pack_idx) % kCudaAggRingSlots);
}

/// True iff pack next_pack_idx of layer (cur_turn + 1) can safely be prefetched onto FIFO rs_ during
/// Phase B of the current window [cur_win_p0, ...) of cur_turn: its cur_turn D2H has already been
/// queued onto rs_ in an earlier window (next_pack_idx < cur_win_p0).
constexpr bool cuda_agg_can_prefetch_next_layer(int next_pack_idx, int cur_win_p0, int cur_turn,
                                                int turns) noexcept {
    return cur_turn + 1 < turns && next_pack_idx >= 0 && next_pack_idx < cur_win_p0;
}

/// True iff ring slot reuse requires recording ev_agg_out_[s] on st_ and waiting on rs_ after pack_idx
/// finishes on st_ (every turn before the last for D2H + reuse, and on the final turn whenever another
/// pack in [pack_idx + kCudaAggRingSlots, n_packs) will reuse the same ring slot via H2D on rs_).
constexpr bool cuda_agg_needs_out_sync(int layer_turn, int turns, int pack_idx, int n_packs) noexcept {
    return layer_turn < turns - 1 || pack_idx + kCudaAggRingSlots < n_packs;
}

constexpr size_t cuda_agg_align_up(size_t n, size_t align) noexcept {
    return (n + align - 1u) & ~(align - 1u);
}

struct CudaAggVramLayout {
    int extra_r_slots = 0;
    size_t off_r = 0;
    size_t bytes_r = 0;
    size_t off_xq = 0;
    size_t bytes_xq = 0;
    size_t off_fo = 0;
    size_t bytes_fo = 0;
    size_t off_tail = 0;
    size_t bytes_tail = 0;
    size_t off_d_ids = 0;
    size_t bytes_d_ids = 0;
    size_t off_d_wts = 0;
    size_t bytes_d_wts = 0;
    size_t off_d_tab = 0;
    size_t bytes_d_tab = 0;
    size_t off_xn = 0;
    size_t bytes_xn = 0;
    size_t tab_slot_bytes = 0;  ///< 256-byte aligned worst-case capacity per metadata ring slot
    size_t total_bytes = 0;
};

/// Computes 256-byte aligned offsets and total bytes for the temporary VMM loan buffer.
/// When single_window || win_outer, extra_r_slots = max(0, max_win_packs - 2); otherwise kCudaAggRingSlots - 2.
/// When need_xn_buf is true, allocates max_win_rows * n_embd * sizeof(float) at off_xn/bytes_xn;
/// when false, leaves off_xn = 0 and bytes_xn = 0 (reuses dx_ with zero extra VRAM).
inline CudaAggVramLayout compute_cuda_agg_vram_layout(int max_win_rows, int n_embd, int tail_floats,
                                                      int n_used, int n_expert, int rr_cap,
                                                      size_t ids_tail, size_t xq_bytes,
                                                      bool single_window, int max_win_packs,
                                                      size_t part_floats,
                                                      bool win_outer = false,
                                                      bool need_xn_buf = false) noexcept {
    CudaAggVramLayout L{};
    if (max_win_rows <= 0 || n_embd <= 0 || n_used <= 0 || n_expert <= 0 || rr_cap <= 0) return L;

    // Worst-case 16-byte aligned per-slot metadata capacity for dynamic packing within a slot:
    // sub_tok[rr_cap + ids_tail], sub_bounds[n_expert + 1], sub_at_gu[n_expert], sub_at_dn[n_expert],
    // sub_ex[rr_cap], tok_ids[max_win_rows], tok_off[max_win_rows + 1], gather_row[rr_cap], gather_w[rr_cap].
    size_t tpos = 0;
    const auto t_add = [&](size_t bytes) noexcept {
        tpos = cuda_agg_align_up(tpos, 16u) + bytes;
    };
    t_add((static_cast<size_t>(rr_cap) + ids_tail) * sizeof(int32_t));
    t_add((static_cast<size_t>(n_expert) + 1u) * sizeof(int32_t));
    t_add(static_cast<size_t>(n_expert) * sizeof(int64_t));
    t_add(static_cast<size_t>(n_expert) * sizeof(int64_t));
    t_add(static_cast<size_t>(rr_cap) * sizeof(int32_t));
    t_add(static_cast<size_t>(max_win_rows) * sizeof(int32_t));
    t_add((static_cast<size_t>(max_win_rows) + 1u) * sizeof(int32_t));
    t_add(static_cast<size_t>(rr_cap) * sizeof(int32_t));
    t_add(static_cast<size_t>(rr_cap) * sizeof(float));
    L.tab_slot_bytes = cuda_agg_align_up(tpos, 256u);

    size_t pos = 0;
    const auto v_alloc = [&](size_t bytes, size_t& out_off, size_t& out_bytes) noexcept {
        pos = cuda_agg_align_up(pos, 256u);
        out_off = pos;
        out_bytes = bytes;
        pos += bytes;
    };

    L.extra_r_slots = (single_window || win_outer) ? std::max(0, max_win_packs - 2) : (kCudaAggRingSlots - 2);
    v_alloc(static_cast<size_t>(L.extra_r_slots) * part_floats * sizeof(float), L.off_r, L.bytes_r);
    v_alloc(xq_bytes, L.off_xq, L.bytes_xq);
    v_alloc(static_cast<size_t>(max_win_rows) * static_cast<size_t>(n_embd) * sizeof(float), L.off_fo, L.bytes_fo);
    v_alloc(tail_floats > 0 ? static_cast<size_t>(max_win_rows) * static_cast<size_t>(tail_floats) * sizeof(float)
                            : 0u,
            L.off_tail, L.bytes_tail);
    v_alloc(static_cast<size_t>(max_win_rows) * static_cast<size_t>(n_used) * sizeof(int32_t), L.off_d_ids,
            L.bytes_d_ids);
    v_alloc(static_cast<size_t>(max_win_rows) * static_cast<size_t>(n_used) * sizeof(float), L.off_d_wts,
            L.bytes_d_wts);
    v_alloc(static_cast<size_t>(kCudaAggTabSlots) * L.tab_slot_bytes, L.off_d_tab, L.bytes_d_tab);
    if (need_xn_buf) {
        v_alloc(static_cast<size_t>(max_win_rows) * static_cast<size_t>(n_embd) * sizeof(float), L.off_xn, L.bytes_xn);
    } else {
        L.off_xn = 0;
        L.bytes_xn = 0;
    }
    L.total_bytes = cuda_agg_align_up(pos, 256u);
    return L;
}

}  // namespace strata::poly
