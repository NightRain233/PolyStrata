#pragma once
// src/poly/cuda_moe_agg.hpp - Pure C++17 planning, layout, ring-slot, and policy helpers for
// opt-in CUDA/HIP large-M token-aggregated MoE prefill (STRATA_POLY_CUDA_MOE_AGG=1).
//
// Zero CUDA/HIP/Windows headers so all backends and standalone host unit tests share the exact logic.

#include "cuda_tier_query.hpp"
#include "poly_env.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace strata::poly {

inline constexpr int kCudaAggMaxWindow = 4096;
inline constexpr int kCudaAggMaxPacksPerWin = 6;
inline constexpr int kCudaAggRingSlots = 6;   // 2 existing slots in r0 + 4 extra slots in cuda_agg_r_
inline constexpr int kCudaAggTabSlots = 16;   // 16 device/host metadata ring slots (zero mid-layer sync)
inline constexpr int kCudaAggWinOuterDefault = 8192;
inline constexpr int kCudaAggWinOuterMin = 2048;
inline constexpr int kCudaAggWinOuterMax = 16384;
inline constexpr int kCudaAggWinOuterRingMax = 65536;
inline constexpr int kCudaAggDxAliasRrCapMax = 32768;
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

struct CudaAggAsyncReturnPolicy {
    bool enabled = false;
    int min_tokens = 0;
};

/// Tri-state policy resolver for STRATA_POLY_CUDA_AGG_ASYNC_RETURN:
/// - Explicit non-empty env ("1"/"true"/"on"/"yes" -> {true, 0}; "0"/"false"/"off"/"no"/other -> {false, 0})
///   always overrides tier defaults (setting min_tokens = 0 so explicit user opt-in stays unconditional).
/// - Unset/empty env defers to tier defaults (`min_tokens` clamped to 0 when `!tier_enabled || tier_min_tokens <= 0`).
constexpr CudaAggAsyncReturnPolicy resolve_cuda_agg_async_return_policy(
    const char* env_raw, bool tier_enabled, int tier_min_tokens) noexcept {
    if (env_raw != nullptr && env_raw[0] != '\0') {
        return {parse_cuda_agg_async_return_env(env_raw), 0};
    }
    return {tier_enabled, (tier_enabled && tier_min_tokens > 0) ? tier_min_tokens : 0};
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
/// Default-OFF (async_return_opt == false), freeze_experts == true, force_sync_drain == true
/// (multi-window or already-demoted long prefills), or `min_async_tokens > 0 && last_agg_tokens <= min_async_tokens`:
/// always true when cuda_agg_reclaimed.
constexpr bool cuda_agg_end_read_drains_loan_ret(bool cuda_agg_reclaimed, bool async_return_opt,
                                                 bool freeze_experts,
                                                 bool force_sync_drain = false,
                                                 int last_agg_tokens = 0,
                                                 int min_async_tokens = 0) noexcept {
    const bool below_min_tok = (min_async_tokens > 0 && last_agg_tokens <= min_async_tokens);
    return cuda_agg_reclaimed && (!async_return_opt || freeze_experts || force_sync_drain || below_min_tok);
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

/// True iff Engine::run() / Engine::follow() may defer draining an active loan_ret_ during Decode.
/// When min_async_tokens <= 0 (legacy sm120-8g-wddm-16g or explicit env=1): identical to async_return_opt.
/// When min_async_tokens > 0: strictly true only while a qualifying (> min_async_tokens) cuda_agg loan is active.
constexpr bool cuda_agg_decode_async_return_active(bool async_return_opt, int min_async_tokens,
                                                   bool qualified_loan_active) noexcept {
    return async_return_opt && (min_async_tokens <= 0 || qualified_loan_active);
}

/// Opt-in check for STRATA_POLY_CUDA_AGG_EMBED_BCAST (explicit env overrides CudaTierDefaults; CUDA/HIP only).
inline bool cuda_agg_embed_bcast_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (const char* val = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_AGG_EMBED_BCAST"))
        return parse_cuda_agg_embed_bcast_env(val);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return STRATA_CUDA_TIER_BOOL("cuda_agg_embed_bcast");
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
    return resolve_cuda_agg_bco_env(raw, STRATA_CUDA_TIER_BOOL("cuda_agg_bco"));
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
/// - positive decimal integer -> clamped to [2048, max_cap] (16384 by default; 65536 with ring staging)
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
/// - n_wins == 1: preserves existing behavior for all paths.
/// - n_wins > 1 && want_win_outer: activates for unpinned async-stage (existing behavior), and for
///   pinned-mirror tiers ONLY when explicitly enabled by `pinned_multi_win_cap` (zero extrapolation
///   on unmeasured WDDM tiers where `pinned_multi_win_cap == false`).
constexpr bool cuda_agg_ring_cap_multi_window_eligible(bool has_pinned_mirror, bool async_stage_opt,
                                                       size_t n_wins, bool want_win_outer = true,
                                                       bool pinned_multi_win_cap = false) noexcept {
    return n_wins == 1 ||
           (n_wins > 1 && want_win_outer &&
            ((!has_pinned_mirror && async_stage_opt) || (has_pinned_mirror && pinned_multi_win_cap)));
}

/// Returns whether pinned-mirror multi-window stage capping is enabled (tiers > 20480 or forced coread_borrow).
constexpr bool cuda_agg_pinned_multi_win_cap(int eff_win_outer_cap, bool force_pinned_cap) noexcept {
    return (eff_win_outer_cap > 20480) || force_pinned_cap;
}

/// Conservative lower bound on currently-resident pinned lent bytes after prior live evictions.
constexpr size_t cuda_agg_live_lent_bytes(size_t total_lent, size_t stage_cut, size_t prompt_cut,
                                          size_t cuda_agg_cut, size_t carry_cut) noexcept {
    constexpr size_t kMaxSz = ~size_t(0);
    const auto sat_add = [](size_t a, size_t b) noexcept -> size_t {
        return a > kMaxSz - b ? kMaxSz : (a + b);
    };
    const size_t evicted = sat_add(sat_add(stage_cut, prompt_cut), sat_add(cuda_agg_cut, carry_cut));
    return total_lent > evicted ? (total_lent - evicted) : 0u;
}

/// Exact live co-read VRAM budget guard: true iff total_need_bytes <= saturating_add(live_free_bytes, max_borrow_bytes).
constexpr bool cuda_agg_coread_budget_ok(size_t total_need_bytes, size_t live_free_bytes,
                                         size_t max_borrow_bytes) noexcept {
    constexpr size_t kMaxSz = ~size_t(0);
    const size_t limit =
        (live_free_bytes > kMaxSz - max_borrow_bytes) ? kMaxSz : (live_free_bytes + max_borrow_bytes);
    return total_need_bytes <= limit;
}

/// Adaptive Window-Outer borrow budget for partial-cache CUDA prefill.
struct CudaAggBorrowBudget {
    int prompt_tokens = 0;
    int base_win_outer_cap = 0;
    int max_rows = 1024;
    bool is_solo_no_active_decode = false;
    bool has_pinned_mirror = false;
    bool allow_bf16_r = false;       ///< Opt-in cross-layer native BF16 cuda_agg_r_ storage on verified tiers
    int fp32_fallback_cap = 0;       ///< Optional FP32 cap clamp (e.g. 18432 on 8 GiB WDDM) when BF16 r_ is inactive
    size_t free_vram_bytes = 0;
    size_t resident_cache_bytes = 0;
    size_t bulk_pin_lent_bytes = 0;
    double max_borrow_ratio = 0.08;  ///< Strictly protects Top-92% hot experts
    size_t per_tok_bytes = 0;        ///< Marginal FP32 VRAM bytes per win_outer token
    size_t bf16_per_tok_bytes = 0;   ///< Marginal BF16-residual VRAM bytes per win_outer token (0 = unused)
    size_t fixed_overhead_bytes = 0; ///< Fixed cuda_agg_map_ overhead (d_tab_, save_snap, alignment)
    bool allow_coread_borrow = false;
    bool has_other_active_seq = false;
    int coread_win_outer_cap = 0;
};

struct CudaAggAdaptivePlan {
    int win_outer_cap = 0;
    bool use_bf16_r = false;
    size_t projected_borrow_bytes = 0;
    bool used_coread_borrow = false;
    size_t max_borrow_bytes = 0;
    bool coread_borrow_active = false;
};

/// Marginal per-token VRAM bytes of cuda_agg_map_ (residual r_, fo_, tail_, d_ids_, d_wts_, xq_, optional xn_).
inline size_t cuda_agg_win_outer_per_tok_bytes(int streams, int n_embd, int tail_floats, int n_used,
                                               size_t xq_per_tok_bytes, bool direct_quant,
                                               bool use_bf16_r = false) noexcept {
    if (n_embd <= 0) return 0u;
    const size_t r_b = static_cast<size_t>(std::max(1, streams)) * static_cast<size_t>(n_embd) *
                       (use_bf16_r ? sizeof(uint16_t) : sizeof(float));
    const size_t fo_b = static_cast<size_t>(n_embd) * sizeof(float);
    const size_t tail_b = static_cast<size_t>(std::max(0, tail_floats)) * sizeof(float);
    const size_t idw_b = static_cast<size_t>(std::max(0, n_used)) * (sizeof(int32_t) + sizeof(float));
    const size_t xn_b = direct_quant ? 0u : fo_b;
    return r_b + fo_b + tail_b + idw_b + xq_per_tok_bytes + xn_b;
}

/// Plans effective Window-Outer token budget under strict hot-expert and concurrent-decode guards:
/// - Concurrent decode (!is_solo_no_active_decode): use_bf16_r = false (FP32 preserved). Unless
///   allow_coread_borrow && has_pinned_mirror && bulk_pin_lent_bytes > 0, borrow_cap = 0 and hard_cap <= 20480.
///   When co-read borrowing is eligible:
///     1. Fails closed ({}) if eff_per_tok == 0.
///     2. First tries 0-borrow within free_vram_bytes up to min(hard_cap, 20480) with floor = 8192 (avoiding
///        unnecessary clamping when VRAM already suffices).
///     3. Only when borrowing is needed: clamps hard_cap to coread_win_outer_cap (if > 0) and <= 8192 when
///        has_other_active_seq is true; allows borrow up to min(hot_guard_cap, bulk_pin_lent_bytes) when
///        !has_other_active_seq (ratio clamped to [0, 0.15]) or min(resident_cache_bytes * min(ratio, 0.05),
///        bulk_pin_lent_bytes) when has_other_active_seq; allows floor_cap down to min(hard_cap, 4096); sets
///        coread_borrow_active = true and max_borrow_bytes = borrow_cap.
/// - Without pinned lent coverage (!has_pinned_mirror || bulk_pin_lent_bytes == 0): borrow_cap = 0.
/// - Solo with pinned lent coverage: borrows at most min(resident_cache_bytes * clamp(max_borrow_ratio, 0, 0.15),
///   bulk_pin_lent_bytes) on top of free_vram_bytes, shrinking gracefully down to floor = min(hard_cap, 8192)
///   or disabling Window-Outer (0) if even floor exceeds free_vram_bytes + borrow_cap.
/// - When solo and allow_bf16_r && bf16_per_tok_bytes > 0, prices the window using bf16_per_tok_bytes and sets
///   use_bf16_r = true; when per_tok_bytes == 0 (unbudgeted tier), returns hard_cap with use_bf16_r = solo && allow_bf16_r.
/// - Invariant: projected_borrow_bytes <= borrow_cap unconditionally.
inline CudaAggAdaptivePlan plan_cuda_agg_adaptive_win_outer(const CudaAggBorrowBudget& b) noexcept {
    CudaAggAdaptivePlan out{};
    if (b.base_win_outer_cap <= 0) return out;
    int hard_cap = std::min(b.base_win_outer_cap, kCudaAggWinOuterRingMax);
    const bool coread_borrow_eligible = !b.is_solo_no_active_decode && b.allow_coread_borrow &&
                                        b.has_pinned_mirror && b.bulk_pin_lent_bytes > 0;
    if (!b.is_solo_no_active_decode) {
        hard_cap = std::min(hard_cap, 20480);
    }
    const bool want_bf16 = b.allow_bf16_r && b.is_solo_no_active_decode;
    if (!want_bf16 && b.fp32_fallback_cap > 0) {
        hard_cap = std::min(hard_cap, b.fp32_fallback_cap);
    }
    const bool priced_bf16 = want_bf16 && b.bf16_per_tok_bytes > 0;
    const size_t eff_per_tok = priced_bf16 ? b.bf16_per_tok_bytes : b.per_tok_bytes;
    if (eff_per_tok == 0) {
        if (b.allow_coread_borrow && !b.is_solo_no_active_decode) {
            return out;  // Fail closed: never ignore VRAM budget when co-read borrow is requested.
        }
        out.win_outer_cap = hard_cap;
        out.use_bf16_r = want_bf16;
        return out;
    }
    constexpr size_t kMaxSz = ~size_t(0);
    const int align_rows = std::max(1, b.max_rows);
    if (coread_borrow_eligible) {
        const size_t tok_budget_free =
            (b.free_vram_bytes > b.fixed_overhead_bytes) ? (b.free_vram_bytes - b.fixed_overhead_bytes) : 0u;
        const size_t fit_raw_free = tok_budget_free / eff_per_tok;
        const size_t fit_aligned_free =
            (fit_raw_free / static_cast<size_t>(align_rows)) * static_cast<size_t>(align_rows);
        const int fit_tok_free =
            fit_aligned_free > static_cast<size_t>(hard_cap) ? hard_cap : static_cast<int>(fit_aligned_free);
        const int floor_free = std::min(hard_cap, kCudaAggWinOuterDefault);
        if (fit_tok_free >= floor_free) {
            out.win_outer_cap = fit_tok_free;
            return out;  // Fits in free VRAM alone (0 borrow, no unnecessary clamp below 20480).
        }
        if (b.coread_win_outer_cap > 0) {
            hard_cap = std::min(hard_cap, b.coread_win_outer_cap);
        }
        if (b.has_other_active_seq) {
            hard_cap = std::min(hard_cap, 8192);
        }
    }
    const double ratio = (b.max_borrow_ratio > 0.0) ? std::min(b.max_borrow_ratio, 0.15) : 0.0;
    const size_t hot_guard_cap = static_cast<size_t>(static_cast<double>(b.resident_cache_bytes) * ratio);
    size_t borrow_cap = 0u;
    if (b.is_solo_no_active_decode) {
        if (b.has_pinned_mirror && b.bulk_pin_lent_bytes > 0) {
            borrow_cap = std::min(hot_guard_cap, b.bulk_pin_lent_bytes);
        }
    } else if (coread_borrow_eligible) {
        if (!b.has_other_active_seq) {
            borrow_cap = std::min(hot_guard_cap, b.bulk_pin_lent_bytes);
        } else {
            const double c_ratio = std::min(ratio, 0.05);
            const size_t c_guard = static_cast<size_t>(static_cast<double>(b.resident_cache_bytes) * c_ratio);
            borrow_cap = std::min(c_guard, b.bulk_pin_lent_bytes);
        }
    }
    const size_t total_budget =
        (b.free_vram_bytes > kMaxSz - borrow_cap) ? kMaxSz : (b.free_vram_bytes + borrow_cap);
    const size_t tok_budget =
        (total_budget > b.fixed_overhead_bytes) ? (total_budget - b.fixed_overhead_bytes) : 0u;
    const size_t fit_raw = tok_budget / eff_per_tok;
    const size_t fit_aligned = (fit_raw / static_cast<size_t>(align_rows)) * static_cast<size_t>(align_rows);
    const int fit_tok = fit_aligned > static_cast<size_t>(hard_cap) ? hard_cap : static_cast<int>(fit_aligned);
    const int floor_cap =
        coread_borrow_eligible ? std::min(hard_cap, 4096) : std::min(hard_cap, kCudaAggWinOuterDefault);
    if (fit_tok < floor_cap) {
        return out;  // Even minimum Window-Outer exceeds free_vram + borrow_cap -> fall back to 4K ring (0 borrow).
    }
    const int eff_cap = std::min(fit_tok, hard_cap);
    const int planned_tok = (b.prompt_tokens > 0 && b.prompt_tokens < eff_cap) ? b.prompt_tokens : eff_cap;
    const size_t tok_need = (static_cast<size_t>(planned_tok) > kMaxSz / eff_per_tok)
                                ? kMaxSz
                                : (static_cast<size_t>(planned_tok) * eff_per_tok);
    const size_t need = (tok_need > kMaxSz - b.fixed_overhead_bytes) ? kMaxSz : (tok_need + b.fixed_overhead_bytes);
    out.win_outer_cap = eff_cap;
    out.use_bf16_r = priced_bf16;
    out.projected_borrow_bytes = need > b.free_vram_bytes ? (need - b.free_vram_bytes) : 0u;
    out.used_coread_borrow = coread_borrow_eligible && (out.projected_borrow_bytes > 0u);
    if (coread_borrow_eligible) {
        out.max_borrow_bytes = borrow_cap;
        out.coread_borrow_active = true;
    }
    return out;
}

/// Target rr_cap used to size cuda_agg metadata ring slots (tab_slot_bytes) so direct-quant Window-Outer
/// layers can safely alias idle dx_ up to kCudaAggDxAliasRrCapMax without slot_off() overflow.
constexpr int cuda_agg_tab_rr_cap(int base_rr_cap, bool win_outer, bool direct_quant) noexcept {
    if (base_rr_cap <= 0) return 0;
    return (win_outer && direct_quant) ? std::max(base_rr_cap, kCudaAggDxAliasRrCapMax) : base_rr_cap;
}

/// Max sub-batch rows that satisfy both GroupDesc scratch capacity and the 65535-tile grid ceiling
/// (`m_sub + sub_rows / 64 <= min(scratch_cap_bytes / desc_bytes, 65535)` for any m_sub <= n_expert).
constexpr int cuda_agg_tc_max_rr_cap(int n_expert, size_t scratch_cap_bytes, size_t desc_bytes,
                                     int max_cap = kCudaAggDxAliasRrCapMax) noexcept {
    if (n_expert <= 0 || scratch_cap_bytes == 0 || desc_bytes == 0 || max_cap <= 0) return 0;
    const size_t max_descs = std::min<size_t>(scratch_cap_bytes / desc_bytes, 65535u);
    if (max_descs <= static_cast<size_t>(n_expert)) return 0;
    const size_t extra_tiles = max_descs - static_cast<size_t>(n_expert);
    const size_t max_rows = (extra_tiles > static_cast<size_t>(max_cap) / 64u)
                                ? static_cast<size_t>(max_cap)
                                : (extra_tiles * 64u + 63u);
    return static_cast<int>(std::min<size_t>(max_rows, static_cast<size_t>(max_cap)));
}

/// Idle solo partial-cache server prefill unlock: lifts kPiece=8 to ceil(win_outer_cap / max_rows)
/// on verified >20480 Window-Outer tiers when idle (0 active decode slots, 0 queued/BCO waiters,
/// non-bg, non-preempt, partial-cache MoE). Preserves base_piece_calls identically on all <=20480 tiers.
/// Trade-off: a new request arriving mid-slice on an idle server waits for at most that single slice.
constexpr int cuda_agg_idle_solo_piece_calls(int base_piece_calls, bool bg_slice,
                                             bool preempt_writing, bool piece_was_no_preempt, bool is_dense,
                                             bool all_cached, int active_decode_slots, int queued_waiters,
                                             int win_outer_cap, int max_rows) noexcept {
    if (bg_slice || preempt_writing || piece_was_no_preempt || is_dense || all_cached ||
        active_decode_slots != 0 || queued_waiters != 0 || win_outer_cap <= 20480 || max_rows <= 0) {
        return base_piece_calls;
    }
    const int64_t calls =
        (static_cast<int64_t>(win_outer_cap) + static_cast<int64_t>(max_rows) - 1) / static_cast<int64_t>(max_rows);
    const int capped = calls > static_cast<int64_t>(0x7fffffff) ? 0x7fffffff : static_cast<int>(calls);
    return capped > base_piece_calls ? capped : base_piece_calls;
}

struct CudaAggWindow {
    int p0 = 0;      ///< inclusive first pack index
    int p1 = 0;      ///< exclusive end pack index
    int tokens = 0;  ///< total tokens across packs [p0, p1)
};

/// Saturating non-negative token accumulator for cuda_agg prefill windows (clamps <=0 to 0, saturates at INT_MAX).
constexpr int cuda_agg_add_tokens_sat(int cur, int add) noexcept {
    const int64_t a = cur > 0 ? static_cast<int64_t>(cur) : int64_t(0);
    const int64_t b = add > 0 ? static_cast<int64_t>(add) : int64_t(0);
    constexpr int64_t kMax = static_cast<int64_t>(std::numeric_limits<int>::max());
    return (a >= kMax - b) ? std::numeric_limits<int>::max() : static_cast<int>(a + b);
}

/// Saturating sum of `w.tokens` across planned cuda_agg windows.
inline int cuda_agg_sum_window_tokens(const std::vector<CudaAggWindow>& wins) noexcept {
    int total = 0;
    for (const CudaAggWindow& w : wins) {
        total = cuda_agg_add_tokens_sat(total, w.tokens);
    }
    return total;
}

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
    size_t off_wup_cache = 0;
    size_t bytes_wup_cache = 0;
    size_t tab_slot_bytes = 0;  ///< 256-byte aligned worst-case capacity per metadata ring slot
    size_t total_bytes = 0;
};

/// Computes 256-byte aligned offsets and total bytes for the temporary VMM loan buffer.
/// When single_window || win_outer:
/// - use_bf16_r == false: r0 holds 2 FP32 slots; extra_r_slots = max(0, max_win_packs - 2), sizeof(float) each.
/// - use_bf16_r == true:  r0 holds 4 BF16 slots; extra_r_slots = max(0, max_win_packs - 4), sizeof(uint16_t) each.
/// Otherwise (6-slot ring): extra_r_slots = kCudaAggRingSlots - 2, sizeof(float) each.
/// When need_xn_buf is true, allocates max_win_rows * n_embd * sizeof(float) at off_xn/bytes_xn;
/// when false, leaves off_xn = 0 and bytes_xn = 0 (reuses dx_ with zero extra VRAM).
/// When win_outer && wup_cache_bytes > 0, allocates a 256B-aligned transient BF16 gr_wup_ cache tail
/// at off_wup_cache/bytes_wup_cache; ignored (0 B) when !win_outer or wup_cache_bytes == 0.
inline CudaAggVramLayout compute_cuda_agg_vram_layout(int max_win_rows, int n_embd, int tail_floats,
                                                      int n_used, int n_expert, int rr_cap,
                                                      size_t ids_tail, size_t xq_bytes,
                                                      bool single_window, int max_win_packs,
                                                      size_t part_floats,
                                                      bool win_outer = false,
                                                      bool need_xn_buf = false,
                                                      bool use_bf16_r = false,
                                                      size_t wup_cache_bytes = 0u) noexcept {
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

    const bool r_bf16 = use_bf16_r && (single_window || win_outer);
    const int base_r_slots = r_bf16 ? 4 : 2;
    const size_t r_elem_bytes = r_bf16 ? sizeof(uint16_t) : sizeof(float);
    L.extra_r_slots = (single_window || win_outer) ? std::max(0, max_win_packs - base_r_slots) : (kCudaAggRingSlots - 2);
    v_alloc(sat_mul(sat_mul(static_cast<size_t>(L.extra_r_slots), part_floats), r_elem_bytes), L.off_r, L.bytes_r);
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
    if (win_outer && wup_cache_bytes > 0u) {
        v_alloc(sat_align_up(wup_cache_bytes, 256u), L.off_wup_cache, L.bytes_wup_cache);
    } else {
        L.off_wup_cache = 0;
        L.bytes_wup_cache = 0;
    }
    L.total_bytes = sat_align_up(pos, 256u);
    return L;
}

/// Pure host-side 2-slot ring metadata for transient BF16 `gr_wup_` caching inside `cuda_agg_map_`
/// during partial-cache `win_outer` prefill (caches `hc_attn.up` + `hc_ffn.up` across packs in a window).
/// Zero CUDA/OS dependencies so all backends and standalone host unit tests share the exact logic.
struct CudaAggWupCache {
    struct Slot {
        const void* w_ptr = nullptr;
        uint32_t w_type = 0;
        int n_out = 0;
        int n_in = 0;
        uint16_t* buf = nullptr;
        bool valid = false;
    };
    void* base_ptr = nullptr;
    size_t slot_bytes = 0;
    Slot slots[2]{};
    int next_slot = 0;

    static constexpr size_t slot_stride_bytes(int hc_dim, int hc_lr) noexcept {
        if (hc_dim <= 0 || hc_lr <= 0) return 0u;
        constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
        const size_t d = static_cast<size_t>(hc_dim);
        const size_t lr = static_cast<size_t>(hc_lr);
        if (d > kMaxSz / lr) return 0u;
        const size_t elems = d * lr;
        if (elems > (kMaxSz - 255u) / sizeof(uint16_t)) return 0u;
        const size_t raw = elems * sizeof(uint16_t);
        return (raw + 255u) & ~size_t(255u);
    }

    static constexpr size_t total_needed_bytes(int hc_dim, int hc_lr) noexcept {
        const size_t s = slot_stride_bytes(hc_dim, hc_lr);
        if (s == 0u || s > std::numeric_limits<size_t>::max() / 2u) return 0u;
        return 2u * s;
    }

    static constexpr size_t planned_bytes(bool prefill_bf16_act_on, bool gr_up_latched, bool dump,
                                          int hc, int hc_dim, int hc_lr, bool hc_fp8) noexcept {
        if (!prefill_bf16_act_on || !gr_up_latched || dump || hc != 4 || hc_dim <= 0 || hc_lr <= 0 || hc_fp8) {
            return 0u;
        }
        return total_needed_bytes(hc_dim, hc_lr);
    }

    void invalidate() noexcept {
        base_ptr = nullptr;
        slot_bytes = 0;
        slots[0] = Slot{};
        slots[1] = Slot{};
        next_slot = 0;
    }

    /// Binds to `(base, bytes)` for 2 slots of `need_slot_bytes`. Auto-invalidates whenever `base` or
    /// `need_slot_bytes` changes. Returns false if unavailable, unaligned (< 16B), or too small.
    bool bind(void* base, size_t bytes, size_t need_slot_bytes) noexcept {
        if (!base || need_slot_bytes == 0u || (reinterpret_cast<uintptr_t>(base) & 15u) != 0u ||
            (need_slot_bytes & 15u) != 0u ||
            need_slot_bytes > (std::numeric_limits<size_t>::max() / 2u) ||
            bytes < 2u * need_slot_bytes) {
            invalidate();
            return false;
        }
        if (base_ptr != base || slot_bytes != need_slot_bytes) {
            invalidate();
            base_ptr = base;
            slot_bytes = need_slot_bytes;
            auto* const b = static_cast<uint8_t*>(base);
            slots[0].buf = reinterpret_cast<uint16_t*>(b);
            slots[1].buf = reinterpret_cast<uint16_t*>(b + need_slot_bytes);
        }
        return true;
    }

    uint16_t* find(const void* w_ptr, uint32_t w_type, int n_out, int n_in) const noexcept {
        if (!base_ptr || !w_ptr || n_out <= 0 || n_in <= 0) return nullptr;
        for (const Slot& s : slots) {
            if (s.valid && s.w_ptr == w_ptr && s.w_type == w_type && s.n_out == n_out && s.n_in == n_in) {
                return s.buf;
            }
        }
        return nullptr;
    }

    /// Marks the victim slot invalid BEFORE caller dequantizes into it, so a failed/thrown dequant
    /// can never leave stale valid metadata.
    uint16_t* prepare_miss() noexcept {
        if (!base_ptr) return nullptr;
        Slot& s = slots[next_slot & 1];
        s.valid = false;
        s.w_ptr = nullptr;
        return s.buf;
    }

    /// Commits metadata ONLY after dequant into `prepare_miss()` succeeded, then advances the 2-slot ring.
    uint16_t* commit_miss(const void* w_ptr, uint32_t w_type, int n_out, int n_in) noexcept {
        if (!base_ptr || !w_ptr || n_out <= 0 || n_in <= 0) return nullptr;
        Slot& s = slots[next_slot & 1];
        s.w_ptr = w_ptr;
        s.w_type = w_type;
        s.n_out = n_out;
        s.n_in = n_in;
        s.valid = true;
        next_slot = (next_slot + 1) & 1;
        return s.buf;
    }
};

/// Largest rr_cap in [0, max_cap] whose worst-case metadata layout fits within `tab_slot_bytes`.
inline int cuda_agg_max_rr_cap_for_tab_slot(size_t tab_slot_bytes, int n_expert, int max_win_rows,
                                            size_t ids_tail, int max_cap = kCudaAggDxAliasRrCapMax) noexcept {
    if (tab_slot_bytes == 0 || n_expert <= 0 || max_win_rows <= 0 || max_cap <= 0) return 0;
    auto fits = [&](int cand) noexcept -> bool {
        const auto lay = compute_cuda_agg_vram_layout(max_win_rows, 1, 0, 1, n_expert, cand, ids_tail,
                                                      0, true, 1, 0, false, false);
        return lay.tab_slot_bytes > 0 && lay.tab_slot_bytes <= tab_slot_bytes;
    };
    if (fits(max_cap)) return max_cap;
    int lo = 0, hi = max_cap;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (fits(mid)) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

/// Binary-searches the largest row count in [0, cap_hi] whose `q8_bytes_fn(rows)` fits in `buf_bytes`.
template <class Q8BytesFn>
inline int cuda_agg_max_hq_rows_fit(size_t buf_bytes, int cap_hi, Q8BytesFn&& q8_bytes_fn) noexcept {
    if (buf_bytes == 0 || cap_hi <= 0) return 0;
    if (q8_bytes_fn(cap_hi) <= buf_bytes) return cap_hi;
    int lo = 0, hi = cap_hi;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (q8_bytes_fn(mid) <= buf_bytes) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

/// Verifies all expert pointers in `entries` are non-null, 16-byte aligned, and within INT64_MAX of `slot0_out`.
template <class EntryVec, class SlotPtrFn>
inline bool cuda_agg_cached_slots_aligned16(const EntryVec& entries, size_t gu2, SlotPtrFn&& slot_ptr_fn,
                                            const uint8_t*& slot0_out) noexcept {
    slot0_out = nullptr;
    for (const auto& item : entries) {
        const uint8_t* p = slot_ptr_fn(item);
        if (!slot0_out || reinterpret_cast<uintptr_t>(p) < reinterpret_cast<uintptr_t>(slot0_out)) slot0_out = p;
    }
    if (!slot0_out || ((reinterpret_cast<uintptr_t>(slot0_out) & 15u) != 0u) || ((gu2 & 15u) != 0u)) return false;
    const uintptr_t s0 = reinterpret_cast<uintptr_t>(slot0_out);
    for (const auto& item : entries) {
        const uint8_t* p = slot_ptr_fn(item);
        const uintptr_t pa = reinterpret_cast<uintptr_t>(p);
        if (!p || pa < s0 || (pa - s0) > static_cast<uintptr_t>(INT64_MAX) || ((pa - s0) & 15u) != 0u) return false;
    }
    return true;
}

/// Exact 16-byte aligned metadata bytes needed inside one `cuda_agg` tab_slot for Ada NVFP4 Q64 flat scatter:
/// sub_tok[sub_rows + ids_tail], sub_bounds[m_sub + 1], sub_at_gu[m_sub], sub_at_dn[m_sub],
/// optional sub_ex[sub_rows], sub_w[sub_rows], sub_tiles[n_tiles], sub_ntiles[1],
/// optional sub_gs[m_sub], optional sub_us[m_sub].
constexpr size_t cuda_agg_q64_tab_slot_needed_bytes(int sub_rows, int m_sub, int n_tiles, size_t ids_tail,
                                                    bool need_ex) noexcept {
    if (sub_rows <= 0 || m_sub <= 0 || n_tiles <= 0) return 0u;
    constexpr size_t kMaxSz = ~size_t(0);
    const auto sat_add = [](size_t a, size_t b) noexcept -> size_t {
        return a > kMaxSz - b ? kMaxSz : (a + b);
    };
    const auto sat_mul = [](size_t a, size_t b) noexcept -> size_t {
        if (a == 0 || b == 0) return 0;
        return a > kMaxSz / b ? kMaxSz : (a * b);
    };
    const auto sat_align16 = [&](size_t n) noexcept -> size_t {
        const size_t rem = n & 15u;
        return rem == 0 ? n : sat_add(n, 16u - rem);
    };
    size_t pos = 0;
    const auto add_slot = [&](size_t bytes) noexcept {
        pos = sat_add(sat_align16(pos), bytes > 0 ? bytes : size_t(1));
    };
    add_slot(sat_mul(sat_add(static_cast<size_t>(sub_rows), ids_tail), sizeof(int32_t)));
    add_slot(sat_mul(sat_add(static_cast<size_t>(m_sub), 1u), sizeof(int32_t)));
    add_slot(sat_mul(static_cast<size_t>(m_sub), sizeof(int64_t)));
    add_slot(sat_mul(static_cast<size_t>(m_sub), sizeof(int64_t)));
    if (need_ex) add_slot(sat_mul(static_cast<size_t>(sub_rows), sizeof(int32_t)));
    add_slot(sat_mul(static_cast<size_t>(sub_rows), sizeof(float)));
    add_slot(sat_mul(static_cast<size_t>(n_tiles), sizeof(uint32_t)));
    add_slot(sizeof(int32_t));
    if (need_ex) {
        add_slot(sat_mul(static_cast<size_t>(m_sub), sizeof(float)));
        add_slot(sat_mul(static_cast<size_t>(m_sub), sizeof(float)));
    }
    return pos;
}

/// Largest rr_cap in [0, max_cap] whose worst-case Q64 flat scatter metadata fits within `tab_slot_bytes`
/// and satisfies the 65535-tile grid ceiling (`min(r, min(n_expert, r) + r / 64) <= 65535`).
inline int cuda_agg_max_rr_cap_for_tab_slot_q64(size_t tab_slot_bytes, int n_expert, size_t ids_tail, bool need_ex,
                                                int max_cap = kCudaAggDxAliasRrCapMax) noexcept {
    if (tab_slot_bytes == 0 || n_expert <= 0 || n_expert > 65535 || max_cap <= 0) return 0;
    auto fits = [&](int cand) noexcept -> bool {
        const int m_worst = std::min(n_expert, cand);
        const int tiles_worst = std::min(cand, m_worst + cand / 64);
        if (tiles_worst <= 0 || tiles_worst > 65535) return false;
        return cuda_agg_q64_tab_slot_needed_bytes(cand, m_worst, tiles_worst, ids_tail, need_ex) <= tab_slot_bytes;
    };
    if (fits(max_cap)) return max_cap;
    int lo = 0, hi = max_cap;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (fits(mid)) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

/// Result of zero-VRAM `dx_` alias planning in `cuda_moe_rows_agg()`:
/// - mode == 0: baseline (`gu_` / `mq2_`, `rr_cap = base_rr_cap`)
/// - mode == 1: K-quant / IQ3_S fused GU+DN scatter (`hq = dx_`, `eff_rr_cap <= 32768`)
/// - mode == 2: NVFP4 fused SwiGLU+scatter (`gu = dx_`, `hq = gu_`, `gu_ids = nullptr`, `eff_rr_cap <= 16384`)
/// - mode == 3: Ada sm_89 NVFP4 flat warp-fused Q64+scatter (`hq = dx_`, zero `gu_`, `eff_rr_cap <= 32768`)
struct CudaAggDxAliasPlan {
    int eff_rr_cap = 0;
    int mode = 0;
};

constexpr CudaAggDxAliasPlan resolve_cuda_agg_dx_alias_mode(int base_rr_cap, bool tc_ok, int tc_cap,
                                                            bool nvfp4_ok, int nvfp4_cap,
                                                            bool nvfp4_q64_ok = false,
                                                            int nvfp4_q64_cap = 0) noexcept {
    if (tc_ok && tc_cap > base_rr_cap) return {tc_cap, 1};
    if (nvfp4_q64_ok && nvfp4_q64_cap >= base_rr_cap && nvfp4_q64_cap > 0) return {nvfp4_q64_cap, 3};
    if (nvfp4_ok && nvfp4_cap > base_rr_cap) return {nvfp4_cap, 2};
    return {base_rr_cap, 0};
}

/// Target `marks_wanted_` to pre-pin before `stage_marks()` on the first multi-mark `cuda_agg` read
/// (capped at 4 extra slots; returns 0 when fewer than 2 marks carry state).
constexpr size_t cuda_agg_prepin_marks_target(size_t marks_with_state) noexcept {
    return marks_with_state >= 2 ? std::min<size_t>(marks_with_state - 1, 4u) : 0u;
}

}  // namespace strata::poly
