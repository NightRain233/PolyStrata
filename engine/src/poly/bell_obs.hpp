// src/poly/bell_obs.hpp - doorbell event-query stride policy and decode-only stats deltas.
#pragma once

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace strata::poly {

// Idle spin stride between cudaEventQuery() polls in Engine::bell_serve().
// Polls host mailbox rings every spin (~10 ns) and checks the completion event once per 64 idle
// spins (~0.5-1 us), avoiding ~64x redundant driver lock traffic while keeping completion latency
// sub-microsecond and preserving an immediate query at spin 0.
constexpr unsigned kBellEventQueryStride = 64u;
constexpr unsigned kBellWatchdogStride = 4096u;
constexpr unsigned kBellPostRingSpin = 1u;

// Opt-in adaptive exponential backoff thresholds and strides (STRATA_POLY_BELL_SPIN_BACKOFF=1).
// Preserves the fine 64-spin stride through spin 256 so fast all-GPU steps keep sub-microsecond
// completion latency, then widens to 256 through spin 4096 and caps at 1024 beyond 4096.
constexpr unsigned kBellBackoffMidThreshold = 256u;
constexpr unsigned kBellBackoffMidStride = 256u;
constexpr unsigned kBellBackoffMaxThreshold = 4096u;
constexpr unsigned kBellBackoffMaxStride = 1024u;

static_assert(kBellEventQueryStride > 0u && (kBellEventQueryStride & (kBellEventQueryStride - 1u)) == 0u,
              "kBellEventQueryStride must be a power of two");
static_assert(kBellWatchdogStride > 0u && (kBellWatchdogStride & (kBellWatchdogStride - 1u)) == 0u,
              "kBellWatchdogStride must be a power of two");
static_assert((kBellWatchdogStride & (kBellEventQueryStride - 1u)) == 0u,
              "kBellWatchdogStride must be a multiple of kBellEventQueryStride");
static_assert(kBellBackoffMidStride > 0u && (kBellBackoffMidStride & (kBellBackoffMidStride - 1u)) == 0u,
              "kBellBackoffMidStride must be a power of two");
static_assert(kBellBackoffMaxStride > 0u && (kBellBackoffMaxStride & (kBellBackoffMaxStride - 1u)) == 0u,
              "kBellBackoffMaxStride must be a power of two");
static_assert(kBellBackoffMidStride >= kBellEventQueryStride && kBellBackoffMaxStride >= kBellBackoffMidStride,
              "backoff strides must be monotonically non-decreasing");
static_assert(kBellBackoffMidThreshold < kBellBackoffMaxThreshold,
              "kBellBackoffMidThreshold must be less than kBellBackoffMaxThreshold");
static_assert((kBellWatchdogStride & (kBellBackoffMaxStride - 1u)) == 0u,
              "kBellWatchdogStride must be a multiple of kBellBackoffMaxStride");

/// True on idle spins where Engine::bell_serve() should call cudaEventQuery().
constexpr bool bell_query_due(unsigned spins) noexcept {
    return (spins & (kBellEventQueryStride - 1u)) == 0u;
}

/// Adaptive exponential backoff variant of bell_query_due() (opt-in via STRATA_POLY_BELL_SPIN_BACKOFF=1).
/// Keeps stride 64 through spin 256 (including immediate spin 0), widens to stride 256 through spin 4096,
/// and caps at stride 1024 beyond 4096.
constexpr bool bell_query_due_backoff(unsigned spins) noexcept {
    if (spins <= kBellBackoffMidThreshold) {
        return (spins & (kBellEventQueryStride - 1u)) == 0u;
    }
    if (spins <= kBellBackoffMaxThreshold) {
        return (spins & (kBellBackoffMidStride - 1u)) == 0u;
    }
    return (spins & (kBellBackoffMaxStride - 1u)) == 0u;
}

namespace detail {

constexpr bool bell_ascii_ieq(const char* a, const char* b) noexcept {
    if (!a || !b) return false;
    while (*a && *b) {
        const char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a - 'A' + 'a') : *a;
        const char cb = (*b >= 'A' && *b <= 'Z') ? static_cast<char>(*b - 'A' + 'a') : *b;
        if (ca != cb) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

}  // namespace detail

/// Parses STRATA_POLY_BELL_SPIN_BACKOFF: accepts "1", "true", "yes", "on" (ASCII case-insensitive); default false.
constexpr bool parse_bell_spin_backoff_env(const char* raw) noexcept {
    if (!raw || !*raw) return false;
    return detail::bell_ascii_ieq(raw, "1") ||
           detail::bell_ascii_ieq(raw, "true") ||
           detail::bell_ascii_ieq(raw, "yes") ||
           detail::bell_ascii_ieq(raw, "on");
}

/// Process-cached opt-in flag reading STRATA_POLY_BELL_SPIN_BACKOFF (default OFF; explicit env overrides CudaTierDefaults).
inline bool bell_spin_backoff_enabled() noexcept {
    static const int env = []() noexcept {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_BELL_SPIN_BACKOFF");
        if (!v) return -1;
        return parse_bell_spin_backoff_env(v) ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return cuda_detail::active_cuda_tier_defaults().bell_spin_backoff;
#else
    return false;
#endif
}

/// True on idle spins where Engine::bell_serve() should check the 60-second watchdog.
constexpr bool bell_watchdog_due(unsigned spins) noexcept {
    return (spins & (kBellWatchdogStride - 1u)) == 0u;
}

/// Saturating positive difference `clamp(post - pre, 0, INT64_MAX)` without signed overflow.
inline int64_t saturating_pos_diff_i64(int64_t pre, int64_t post) noexcept {
    if (post <= pre) return 0;
    const uint64_t diff = static_cast<uint64_t>(post) - static_cast<uint64_t>(pre);
    const uint64_t max_i64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    return diff > max_i64 ? std::numeric_limits<int64_t>::max() : static_cast<int64_t>(diff);
}

/// Saturating non-negative sum `clamp(max(0, a) + max(0, b), 0, INT64_MAX)` without signed overflow.
inline int64_t saturating_add_nonneg_i64(int64_t a, int64_t b) noexcept {
    const int64_t ca = std::max<int64_t>(0, a);
    const int64_t cb = std::max<int64_t>(0, b);
    const int64_t max_i64 = std::numeric_limits<int64_t>::max();
    return ca > max_i64 - cb ? max_i64 : (ca + cb);
}

/// Clamps non-finite or non-positive doubles to 0.0.
inline double finite_nonneg_double(double v) noexcept {
    return (std::isfinite(v) && v > 0.0) ? v : 0.0;
}

/// Finite positive difference `post - pre`, clamping non-finite or non-positive results to 0.0.
inline double finite_pos_diff_double(double pre, double post) noexcept {
    if (!std::isfinite(pre) || !std::isfinite(post) || post <= pre) return 0.0;
    return finite_nonneg_double(post - pre);
}

/// Decode-only expert, latency, and swap counters isolated from prompt prefill.
struct DecodeStatsDelta {
    int64_t gpu_experts = 0;
    int64_t cpu_experts = 0;
    int64_t total_experts = 0;
    double cpu_ms = 0.0;
    double route_wait_ms = 0.0;
    int64_t swapped_experts = 0;
    int64_t gen_tokens = 0;
    int64_t decode_steps = 0;
    double vram_hit_pct = 0.0;
    double cpu_ms_per_gen_token = 0.0;
    double route_wait_ms_per_gen_token = 0.0;
    double swaps_per_step = 0.0;
};

/// True when once() should emit the decode-only summary line.
inline bool should_print_decode_only(int64_t produced, int64_t decode_gpu_experts,
                                     int64_t decode_cpu_experts) noexcept {
    return produced > 1 || decode_gpu_experts > 0 || decode_cpu_experts > 0;
}

/// Computes derived decode-only rates from raw deltas in `d`.
///
/// In Session::generate(), token 1 is sampled from the final prefill logits before any decode
/// forward step runs, so decode generates `max(0, produced - 1)` tokens. When `actual_steps >= 0`
/// is supplied, it is used directly as the step count; otherwise steps are inferred as
/// `max(1, (produced - 1) - max(0, guessed_right))` for `produced > 1` (and 0 for `produced <= 1`).
inline void compute_decode_stats_rates(DecodeStatsDelta& d, int64_t produced, int64_t guessed_right,
                                       int64_t actual_steps = -1) noexcept {
    d.gpu_experts = std::max<int64_t>(0, d.gpu_experts);
    d.cpu_experts = std::max<int64_t>(0, d.cpu_experts);
    d.total_experts = saturating_add_nonneg_i64(d.gpu_experts, d.cpu_experts);
    d.cpu_ms = finite_nonneg_double(d.cpu_ms);
    d.route_wait_ms = finite_nonneg_double(d.route_wait_ms);
    d.swapped_experts = std::max<int64_t>(0, d.swapped_experts);

    d.gen_tokens = produced > 1 ? (produced - 1) : 0;
    if (actual_steps >= 0) {
        d.decode_steps = actual_steps;
    } else if (d.gen_tokens > 0) {
        const int64_t accepted = std::max<int64_t>(0, guessed_right);
        d.decode_steps = accepted < d.gen_tokens ? (d.gen_tokens - accepted) : 1;
    } else {
        d.decode_steps = 0;
    }

    if (d.gpu_experts > 0 || d.cpu_experts > 0) {
        const double denom = static_cast<double>(d.gpu_experts) + static_cast<double>(d.cpu_experts);
        d.vram_hit_pct = finite_nonneg_double(100.0 * static_cast<double>(d.gpu_experts) / denom);
    } else {
        d.vram_hit_pct = 0.0;
    }
    if (d.gen_tokens > 0) {
        const double denom = static_cast<double>(d.gen_tokens);
        d.cpu_ms_per_gen_token = finite_nonneg_double(d.cpu_ms / denom);
        d.route_wait_ms_per_gen_token = finite_nonneg_double(d.route_wait_ms / denom);
    } else {
        d.cpu_ms_per_gen_token = 0.0;
        d.route_wait_ms_per_gen_token = 0.0;
    }
    d.swaps_per_step =
        d.decode_steps > 0
            ? finite_nonneg_double(static_cast<double>(d.swapped_experts) / static_cast<double>(d.decode_steps))
            : 0.0;
}

/// Computes clamped decode-only deltas and derived per-token/per-step rates between `st_pre` and `st_post`.
template <class StatsT>
inline DecodeStatsDelta compute_decode_stats_delta(const StatsT& st_pre, const StatsT& st_post,
                                                   int64_t produced, int64_t guessed_right,
                                                   int64_t actual_steps = -1) noexcept {
    DecodeStatsDelta d;
    d.gpu_experts = saturating_pos_diff_i64(st_pre.gpu_experts, st_post.gpu_experts);
    d.cpu_experts = saturating_pos_diff_i64(st_pre.cpu_experts, st_post.cpu_experts);
    d.cpu_ms = finite_pos_diff_double(st_pre.cpu_ms, st_post.cpu_ms);
    d.route_wait_ms = finite_pos_diff_double(st_pre.route_wait_ms, st_post.route_wait_ms);
    d.swapped_experts = saturating_pos_diff_i64(st_pre.swapped_experts, st_post.swapped_experts);
    compute_decode_stats_rates(d, produced, guessed_right, actual_steps);
    return d;
}

}  // namespace strata::poly
