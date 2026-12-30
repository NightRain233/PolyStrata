#pragma once
// src/poly/cuda_moe_agg.hpp - Pure C++17 planning, layout, ring-slot, and policy helpers for
// opt-in CUDA/HIP large-M token-aggregated MoE prefill (STRATA_POLY_CUDA_MOE_AGG=1).
//
// Zero CUDA/HIP/Windows headers so all backends and standalone host unit tests share the exact logic.

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::poly {

inline constexpr int kCudaAggMaxWindow = 4096;
inline constexpr int kCudaAggMaxPacksPerWin = 6;
inline constexpr int kCudaAggRingSlots = 6;   // 2 existing slots in r0 + 4 extra slots in cuda_agg_r_
inline constexpr int kCudaAggTabSlots = 16;   // 16 device/host metadata ring slots (zero mid-layer sync)
inline constexpr int kCudaAggWinOuterDefault = 8192;
inline constexpr int kCudaAggWinOuterMin = 2048;
inline constexpr int kCudaAggWinOuterMax = 16384;
inline constexpr int kCudaAggWinOuterRingMax = 20480;
inline constexpr int kCudaAggRingStageMax = 4;
inline constexpr int kCudaAggRingStageDefault = 3;
inline constexpr int kCudaAggRingStageCapAutoMib = 192;
inline constexpr int kCudaAggRingStageCapMinMib = 64;
inline constexpr int kCudaAggRingStageCapMaxMib = 1024;

/// Strict opt-in parser for STRATA_POLY_CUDA_MOE_AGG: true iff v == "1".
constexpr bool cuda_moe_agg_flag_on(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

/// True iff CUDA/HIP token-aggregated MoE prefill (STRATA_POLY_CUDA_MOE_AGG=1) should run for a
/// read() call. Only partial-cache (!all_cached) models benefit from cross-pack cold-expert upload
/// amortization; when all experts are already resident in VRAM (all_cached == true), bypassing
/// cuda_agg avoids multi-window host-residual PCIe traffic, prevents cuda_agg_take() from evicting
/// resident experts on tight-VRAM GPUs, and preserves all_cached() fast paths
/// (can_read_with_logits() and in-pass trailing mark merge).
constexpr bool cuda_agg_should_use_for_residency(bool cuda_moe_agg_enabled, bool all_cached) noexcept {
    return cuda_moe_agg_enabled && !all_cached;
}

namespace detail {

constexpr char cuda_agg_ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

constexpr bool cuda_agg_ieq(const char* a, const char* b) noexcept {
    if (a == nullptr || b == nullptr) return false;
    while (*a != '\0' && *b != '\0') {
        if (cuda_agg_ascii_lower(*a) != *b) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

/// Strict ASCII case-insensitive bool env parser: accepts "1", "true", "on", "yes" only;
/// nullptr/empty/"0"/"false"/"off"/"no"/whitespace/other -> false.
constexpr bool cuda_agg_parse_bool_env(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return false;
    return cuda_agg_ieq(v, "1") || cuda_agg_ieq(v, "true") ||
           cuda_agg_ieq(v, "on") || cuda_agg_ieq(v, "yes");
}

}  // namespace detail

/// Strict ASCII case-insensitive opt-in parser for STRATA_POLY_CUDA_AGG_EMBED_BCAST:
/// accepts "1", "true", "on", "yes" only; nullptr/empty/"0"/"false"/"off"/"no"/other -> false.
constexpr bool parse_cuda_agg_embed_bcast_env(const char* v) noexcept {
    return detail::cuda_agg_parse_bool_env(v);
}

/// Strict ASCII case-insensitive opt-in parser for STRATA_POLY_CUDA_AGG_ASYNC_RETURN:
/// accepts "1", "true", "on", "yes" only; nullptr/empty/"0"/"false"/"off"/"no"/other -> false.
constexpr bool parse_cuda_agg_async_return_env(const char* v) noexcept {
    return detail::cuda_agg_parse_bool_env(v);
}

/// Strict ASCII case-insensitive opt-in parser for STRATA_POLY_CUDA_AGG_ASYNC_STAGE:
/// accepts "1", "true", "on", "yes" only; nullptr/empty/"0"/"false"/"off"/"no"/other -> false.
constexpr bool parse_cuda_agg_async_stage_env(const char* v) noexcept {
    return detail::cuda_agg_parse_bool_env(v);
}

/// Strict ASCII case-insensitive opt-in parser for STRATA_POLY_CUDA_AGG_BCO:
/// accepts "1", "true", "on", "yes" only; nullptr/empty/"0"/"false"/"off"/"no"/other -> false.
constexpr bool parse_cuda_agg_bco_env(const char* v) noexcept {
    return detail::cuda_agg_parse_bool_env(v);
}

/// Tri-state resolver for STRATA_POLY_CUDA_AGG_BCO: explicit env > tier_default.
constexpr bool resolve_cuda_agg_bco_env(const char* raw, bool tier_default) noexcept {
    if (raw == nullptr || raw[0] == '\0') return tier_default;
    return parse_cuda_agg_bco_env(raw);
}

/// True iff Engine::end_read() must synchronously drain async loan_ret_ after reclaiming cuda_agg_map_.
/// Default-OFF (async_return_opt == false), freeze_experts == true, or force_sync_drain == true
/// (multi-window or already-demoted long prefills): always true when cuda_agg_reclaimed.
constexpr bool cuda_agg_end_read_drains_loan_ret(bool cuda_agg_reclaimed, bool async_return_opt,
                                                 bool freeze_experts,
                                                 bool force_sync_drain = false) noexcept {
    return cuda_agg_reclaimed && (!async_return_opt || freeze_experts || force_sync_drain);
}

/// True iff Engine::run() must synchronously drain async loan_ret_ inside settle_swaps().
/// Default-OFF, freeze_experts, or prefill-sized calls (n >= moe_stage_min_rows): always true.
/// Opt-in STRATA_POLY_CUDA_AGG_ASYNC_RETURN=1 during Decode-sized Engine::run(): false, allowing
/// loan_ret_ to stream 64-expert batches on up_ while settle_swaps(false) drains only swap_st_ and
/// polls finish_async_loan_return(false) without dispatching competing swap_st_ trades.
constexpr bool cuda_agg_run_drains_loan_ret(bool async_return_opt, bool freeze_experts, int n,
                                            int moe_stage_min_rows) noexcept {
    return !(async_return_opt && !freeze_experts && n > 0 && n < moe_stage_min_rows);
}

/// Opt-in check for STRATA_POLY_CUDA_AGG_EMBED_BCAST (explicit env overrides CudaTierDefaults; CUDA/HIP only).
inline bool cuda_agg_embed_bcast_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (const char* val = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_AGG_EMBED_BCAST"))
        return parse_cuda_agg_embed_bcast_env(val);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return cuda_detail::active_cuda_tier_defaults().cuda_agg_embed_bcast;
#else
    return false;
#endif
#else
    return false;
#endif
}

/// Opt-in check for STRATA_POLY_CUDA_AGG_BCO (explicit env overrides CudaTierDefaults on CUDA;
/// explicit env-only on HIP; disabled on Metal/SYCL).
inline bool cuda_agg_bco_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const char* raw = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_AGG_BCO");
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return resolve_cuda_agg_bco_env(raw, cuda_detail::active_cuda_tier_defaults().cuda_agg_bco);
#else
    return parse_cuda_agg_bco_env(raw);
#endif
#else
    return false;
#endif
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
/// 0-ULP GPU stream broadcast (CUDA/HIP): for t in [0, rows), c in [0, n_streams), d in [0, n_embd),
/// copies dst[((size_t)t * n_streams + c) * n_embd + d] = src[(size_t)t * n_embd + d] bit-for-bit.
void broadcast_streams_f32(const float* src, float* dst, int rows, int n_embd, int n_streams, void* stream);
#endif

/// Opt-in parser for STRATA_POLY_CUDA_AGG_WIN_OUTER:
/// - nullptr, "", "0", or any non-numeric/negative/trailing-garbage string -> 0 (disabled)
/// - "1" -> 8192 (default Window-Outer token budget)
/// - positive decimal integer -> clamped to [2048, max_cap] (16384 by default; 20480 with ring staging)
constexpr int parse_cuda_agg_win_outer(const char* v, int max_cap = kCudaAggWinOuterMax) noexcept {
    if (v == nullptr || v[0] == '\0') return 0;
    const int eff_max = max_cap >= kCudaAggWinOuterMin ? max_cap : kCudaAggWinOuterMax;
    int64_t val = 0;
    for (size_t i = 0; v[i] != '\0'; ++i) {
        const char c = v[i];
        if (c < '0' || c > '9') return 0;
        if (val <= eff_max) {
            val = val * 10 + (c - '0');
        }
    }
    if (val <= 0) return 0;
    if (val == 1) return kCudaAggWinOuterDefault;
    if (val < kCudaAggWinOuterMin) return kCudaAggWinOuterMin;
    if (val > eff_max) return eff_max;
    return static_cast<int>(val);
}

/// Opt-in parser for STRATA_POLY_CUDA_AGG_RING_STAGE:
/// - nullptr, "", "0", or any non-numeric/negative/trailing-garbage string -> 0 (disabled)
/// - "1" -> 3 (default 3-slot sub-layer ring inside existing stage_bytes_)
/// - "2".."4" -> 2..4 ring slots; >4 clamped to 4
constexpr int parse_cuda_agg_ring_stage(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 0;
    int64_t val = 0;
    for (size_t i = 0; v[i] != '\0'; ++i) {
        const char c = v[i];
        if (c < '0' || c > '9') return 0;
        if (val <= kCudaAggRingStageMax) {
            val = val * 10 + (c - '0');
        }
    }
    if (val <= 0) return 0;
    if (val == 1) return kCudaAggRingStageDefault;
    if (val > kCudaAggRingStageMax) return kCudaAggRingStageMax;
    return static_cast<int>(val);
}

/// Opt-in parser for STRATA_POLY_CUDA_AGG_RING_STAGE_CAP_MIB:
/// - nullptr, "", "0", or any invalid/negative/trailing-garbage string -> 0 (disabled, unchanged baseline)
/// - "auto" (ASCII case-insensitive) -> 192 MiB
/// - positive decimal integer -> clamped to [64, 1024] MiB
constexpr int parse_cuda_agg_ring_stage_cap_mib(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 0;
    if (detail::cuda_agg_ieq(v, "auto")) return kCudaAggRingStageCapAutoMib;
    int64_t val = 0;
    for (size_t i = 0; v[i] != '\0'; ++i) {
        const char c = v[i];
        if (c < '0' || c > '9') return 0;
        if (val <= kCudaAggRingStageCapMaxMib) {
            val = val * 10 + (c - '0');
        }
    }
    if (val <= 0) return 0;
    if (val < kCudaAggRingStageCapMinMib) return kCudaAggRingStageCapMinMib;
    if (val > kCudaAggRingStageCapMaxMib) return kCudaAggRingStageCapMaxMib;
    return static_cast<int>(val);
}

constexpr size_t cuda_agg_align_up(size_t n, size_t align) noexcept {
    return (n + align - 1u) & ~(align - 1u);
}

struct CudaAggRingChunk {
    int offset = 0;  ///< start index inside L.ahead
    int count = 0;   ///< number of experts in this chunk (1..per_slot)
};

/// 256-byte aligned byte stride per ring slot carved out of existing stage_bytes_ (0 extra VRAM).
constexpr size_t cuda_agg_ring_slot_stride(size_t stage_bytes, int k_slots) noexcept {
    if (k_slots < 2 || k_slots > kCudaAggRingStageMax) return 0;
    return (stage_bytes / static_cast<size_t>(k_slots)) & ~size_t(255);
}

/// Maximum number of experts that safely fit inside one ring slot of slot_stride bytes, leaving room for
/// 256-byte down-offset padding plus tail_bytes zero padding past the last expert.
constexpr int cuda_agg_ring_per_slot(size_t slot_stride, size_t gu_step, size_t d_bytes,
                                     size_t tail_bytes = 256) noexcept {
    const size_t expert_bytes = gu_step + d_bytes;
    if (expert_bytes == 0 || slot_stride <= tail_bytes + 256u) return 0;
    const size_t fit = (slot_stride - tail_bytes - 256u) / expert_bytes;
    return fit > static_cast<size_t>(0x7fffffff) ? 0x7fffffff : static_cast<int>(fit);
}

/// Computes the capped stage_bytes target when RingStagePipe (k_slots >= 2) and STRATA_POLY_CUDA_AGG_RING_STAGE_CAP_MIB
/// are active, preserving:
/// - cap_bytes == 0 (OFF) -> returns wide unchanged
/// - wide <= narrow -> returns wide unchanged
/// - result >= narrow
/// - result >= k_slots * align256(max_exp_bytes + tail + 256) whenever k_slots >= 2 and max_exp_bytes > 0
///   (guaranteeing cuda_agg_ring_per_slot() >= 1 for every MoE layer)
/// - result <= wide (never widens beyond natural stage_wide target)
constexpr size_t cuda_agg_capped_stage_bytes(size_t wide, size_t narrow, size_t cap_bytes, int k_slots,
                                             size_t max_exp_bytes, size_t tail) noexcept {
    if (cap_bytes == 0 || wide <= narrow) return wide;
    size_t min_ring_bytes = 0;
    if (k_slots >= 2 && max_exp_bytes > 0) {
        constexpr size_t kMaxSz = ~size_t(0);
        const size_t pad_overhead = (tail <= kMaxSz - 256u) ? (tail + 256u) : kMaxSz;
        if (pad_overhead > kMaxSz - 255u || max_exp_bytes > kMaxSz - pad_overhead - 255u) {
            return wide;
        }
        const size_t min_slot_stride = cuda_agg_align_up(max_exp_bytes + pad_overhead, 256u);
        const size_t k = static_cast<size_t>(k_slots);
        if (min_slot_stride > kMaxSz / k) return wide;
        min_ring_bytes = k * min_slot_stride;
    }
    const size_t floor_bytes = narrow > min_ring_bytes ? narrow : min_ring_bytes;
    const size_t target = cap_bytes > floor_bytes ? cap_bytes : floor_bytes;
    return wide < target ? wide : target;
}

/// Splits n_ahead experts into C = ceil(n_ahead / per_slot) balanced chunks (counts differ by at most 1,
/// every chunk <= per_slot), avoiding tiny trailing crumbs.
inline std::vector<CudaAggRingChunk> plan_cuda_agg_ring_chunks(int n_ahead, int per_slot) {
    std::vector<CudaAggRingChunk> out;
    if (n_ahead <= 0 || per_slot <= 0) return out;
    const int num_chunks = (n_ahead + per_slot - 1) / per_slot;
    const int base = n_ahead / num_chunks;
    const int rem = n_ahead % num_chunks;
    out.reserve(static_cast<size_t>(num_chunks));
    int off = 0;
    for (int i = 0; i < num_chunks; ++i) {
        const int cnt = base + (i < rem ? 1 : 0);
        out.push_back({off, cnt});
        off += cnt;
    }
    return out;
}

/// True iff RingStagePipe should submit at most one lookahead chunk to Aside right now.
constexpr bool cuda_agg_ring_can_kick_async(bool async_eligible, bool async_pending, int in_flight,
                                            int max_in_flight) noexcept {
    return async_eligible && !async_pending && in_flight < max_in_flight;
}

/// True iff RingStagePipe can stage chunks without stalling the main compute thread:
/// either pinned host mirror/bulk-pin is active, or opt-in async staging on Aside is enabled
/// and available.
constexpr bool cuda_agg_ring_stage_eligible(bool has_pinned_mirror, bool async_stage_opt,
                                            bool has_aside) noexcept {
    return has_pinned_mirror || (async_stage_opt && has_aside);
}

/// True iff cuda_agg_ring_stage_cap_mib should cap wide stage_bytes_ for `n_wins` windows:
/// single-window preserves existing behavior for all paths; multi-window (n_wins > 1) activates
/// strictly for Window-Outer (`want_win_outer`) on the unpinned async-stage path so Case B
/// (`!want_win_outer`) and 32G pinned-mirror multi-window remain unchanged.
constexpr bool cuda_agg_ring_cap_multi_window_eligible(bool has_pinned_mirror, bool async_stage_opt,
                                                       size_t n_wins, bool want_win_outer = true) noexcept {
    return n_wins == 1 || (n_wins > 1 && want_win_outer && !has_pinned_mirror && async_stage_opt);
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

/// Partitions packs [0, n_packs) into the minimal feasible number of contiguous windows W (matching
/// partition_cuda_agg_windows()), minimizing the maximum window token count and balancing token counts across
/// windows subject to (p1 - p0) <= max_packs and tokens <= max_window (except any single pack > max_window,
/// which forms its own 1-pack window).
inline std::vector<CudaAggWindow> partition_cuda_agg_windows_balanced(const int* pack_m, int n_packs,
                                                                      int max_window = kCudaAggMaxWindow,
                                                                      int max_packs = kCudaAggMaxPacksPerWin) {
    auto greedy = partition_cuda_agg_windows(pack_m, n_packs, max_window, max_packs);
    const int W = static_cast<int>(greedy.size());
    if (W <= 1) return greedy;
    if (max_window <= 0) max_window = kCudaAggMaxWindow;
    if (max_packs <= 0) max_packs = kCudaAggMaxPacksPerWin;

    std::vector<int64_t> prefix(static_cast<size_t>(n_packs) + 1u, 0);
    int64_t max_single = 0;
    for (int p = 0; p < n_packs; ++p) {
        const int64_t m = pack_m[p] > 0 ? static_cast<int64_t>(pack_m[p]) : 0;
        prefix[static_cast<size_t>(p) + 1u] = prefix[static_cast<size_t>(p)] + m;
        if (m > max_single) max_single = m;
    }
    const int64_t total_tokens = prefix[static_cast<size_t>(n_packs)];
    if (total_tokens <= 0) return greedy;

    int64_t hi = 0;
    for (const CudaAggWindow& w : greedy) {
        if (w.tokens > hi) hi = w.tokens;
    }
    int64_t lo = std::max<int64_t>({1, (total_tokens + W - 1) / W, max_single});
    if (lo > hi) lo = hi;

    const auto count_windows = [&](int64_t cap) -> int {
        const int64_t eff_cap = std::min<int64_t>(cap, max_window);
        int count = 0;
        int p = 0;
        while (p < n_packs) {
            const int p0 = p;
            int64_t tokens = 0;
            while (p < n_packs && (p - p0) < max_packs) {
                const int64_t m = pack_m[p] > 0 ? static_cast<int64_t>(pack_m[p]) : 0;
                if (p > p0 && tokens + m > eff_cap) break;
                tokens += m;
                ++p;
                if (tokens > eff_cap) break;
            }
            ++count;
        }
        return count;
    };

    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (count_windows(mid) <= W) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    const int64_t eff_cap = std::min<int64_t>(lo, max_window);

    // Backward greedy suffix bounds: suff_start[k] is the earliest start index from which the remaining (W - k)
    // windows can cover [suff_start[k], n_packs) under (eff_cap, max_packs).
    std::vector<int> suff_start(static_cast<size_t>(W) + 1u, n_packs);
    for (int k = W - 1; k >= 0; --k) {
        const int end = suff_start[static_cast<size_t>(k) + 1u];
        int start = end;
        int64_t tokens = 0;
        while (start > 0 && (end - start) < max_packs) {
            const int64_t m = pack_m[start - 1] > 0 ? static_cast<int64_t>(pack_m[start - 1]) : 0;
            if (start < end && tokens + m > eff_cap) break;
            tokens += m;
            --start;
            if (tokens > eff_cap) break;
        }
        suff_start[static_cast<size_t>(k)] = start;
    }

    // Forward balanced selection within each window's feasible [min_p1, max_p1] range.
    std::vector<CudaAggWindow> out;
    out.reserve(static_cast<size_t>(W));
    int p0 = 0;
    for (int k = 0; k < W; ++k) {
        const int rem_w = W - k;
        if (rem_w == 1) {
            const int64_t toks = prefix[static_cast<size_t>(n_packs)] - prefix[static_cast<size_t>(p0)];
            out.push_back({p0, n_packs, static_cast<int>(toks)});
            break;
        }
        const int min_p1 = std::max(p0 + 1, suff_start[static_cast<size_t>(k) + 1u]);
        int max_p1 = p0;
        {
            int64_t tokens = 0;
            const int limit_p1 = std::min(n_packs - (rem_w - 1), p0 + max_packs);
            while (max_p1 < limit_p1) {
                const int64_t m = pack_m[max_p1] > 0 ? static_cast<int64_t>(pack_m[max_p1]) : 0;
                if (max_p1 > p0 && tokens + m > eff_cap) break;
                tokens += m;
                ++max_p1;
                if (tokens > eff_cap) break;
            }
        }
        const int lo_p1 = std::min(min_p1, max_p1);
        const int64_t rem_tokens = prefix[static_cast<size_t>(n_packs)] - prefix[static_cast<size_t>(p0)];
        int best_p1 = lo_p1;
        int64_t best_err = -1;
        for (int p1 = lo_p1; p1 <= max_p1; ++p1) {
            const int64_t cand = prefix[static_cast<size_t>(p1)] - prefix[static_cast<size_t>(p0)];
            const int64_t lhs = cand * rem_w;
            const int64_t err = lhs >= rem_tokens ? (lhs - rem_tokens) : (rem_tokens - lhs);
            if (best_err < 0 || err < best_err) {
                best_err = err;
                best_p1 = p1;
            }
        }
        const int64_t toks = prefix[static_cast<size_t>(best_p1)] - prefix[static_cast<size_t>(p0)];
        out.push_back({p0, best_p1, static_cast<int>(toks)});
        p0 = best_p1;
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

    constexpr size_t kMaxSz = ~size_t(0);
    const auto sat_add = [](size_t a, size_t b) noexcept -> size_t {
        return a > kMaxSz - b ? kMaxSz : (a + b);
    };
    const auto sat_mul = [](size_t a, size_t b) noexcept -> size_t {
        if (a == 0 || b == 0) return 0;
        return a > kMaxSz / b ? kMaxSz : (a * b);
    };
    const auto sat_align_up = [&](size_t n, size_t align) noexcept -> size_t {
        if (n == 0 || align <= 1) return n;
        const size_t rem = n % align;
        return rem == 0 ? n : sat_add(n, align - rem);
    };

    // Worst-case 16-byte aligned per-slot metadata capacity for dynamic packing within a slot:
    // sub_tok[rr_cap + ids_tail], sub_bounds[n_expert + 1], sub_at_gu[n_expert], sub_at_dn[n_expert],
    // sub_ex[rr_cap], tok_ids[max_win_rows], tok_off[max_win_rows + 1], gather_row[rr_cap], gather_w[rr_cap].
    size_t tpos = 0;
    const auto t_add = [&](size_t bytes) noexcept {
        tpos = sat_add(sat_align_up(tpos, 16u), bytes);
    };
    t_add(sat_mul(sat_add(static_cast<size_t>(rr_cap), ids_tail), sizeof(int32_t)));
    t_add(sat_mul(sat_add(static_cast<size_t>(n_expert), 1u), sizeof(int32_t)));
    t_add(sat_mul(static_cast<size_t>(n_expert), sizeof(int64_t)));
    t_add(sat_mul(static_cast<size_t>(n_expert), sizeof(int64_t)));
    t_add(sat_mul(static_cast<size_t>(rr_cap), sizeof(int32_t)));
    t_add(sat_mul(static_cast<size_t>(max_win_rows), sizeof(int32_t)));
    t_add(sat_mul(sat_add(static_cast<size_t>(max_win_rows), 1u), sizeof(int32_t)));
    t_add(sat_mul(static_cast<size_t>(rr_cap), sizeof(int32_t)));
    t_add(sat_mul(static_cast<size_t>(rr_cap), sizeof(float)));
    L.tab_slot_bytes = sat_align_up(tpos, 256u);

    size_t pos = 0;
    const auto v_alloc = [&](size_t bytes, size_t& out_off, size_t& out_bytes) noexcept {
        pos = sat_align_up(pos, 256u);
        out_off = pos;
        out_bytes = bytes;
        pos = sat_add(pos, bytes);
    };

    L.extra_r_slots = (single_window || win_outer) ? std::max(0, max_win_packs - 2) : (kCudaAggRingSlots - 2);
    v_alloc(sat_mul(sat_mul(static_cast<size_t>(L.extra_r_slots), part_floats), sizeof(float)), L.off_r, L.bytes_r);
    v_alloc(xq_bytes, L.off_xq, L.bytes_xq);
    const size_t win_embd_bytes =
        sat_mul(sat_mul(static_cast<size_t>(max_win_rows), static_cast<size_t>(n_embd)), sizeof(float));
    v_alloc(win_embd_bytes, L.off_fo, L.bytes_fo);
    v_alloc(tail_floats > 0
                ? sat_mul(sat_mul(static_cast<size_t>(max_win_rows), static_cast<size_t>(tail_floats)), sizeof(float))
                : 0u,
            L.off_tail, L.bytes_tail);
    v_alloc(sat_mul(sat_mul(static_cast<size_t>(max_win_rows), static_cast<size_t>(n_used)), sizeof(int32_t)),
            L.off_d_ids, L.bytes_d_ids);
    v_alloc(sat_mul(sat_mul(static_cast<size_t>(max_win_rows), static_cast<size_t>(n_used)), sizeof(float)),
            L.off_d_wts, L.bytes_d_wts);
    v_alloc(sat_mul(static_cast<size_t>(kCudaAggTabSlots), L.tab_slot_bytes), L.off_d_tab, L.bytes_d_tab);
    if (need_xn_buf) {
        v_alloc(win_embd_bytes, L.off_xn, L.bytes_xn);
    } else {
        L.off_xn = 0;
        L.bytes_xn = 0;
    }
    L.total_bytes = sat_align_up(pos, 256u);
    return L;
}

}  // namespace strata::poly
