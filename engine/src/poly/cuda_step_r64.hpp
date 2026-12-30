// src/poly/cuda_step_r64.hpp - CUDA high-concurrency decode scaling switches
// (STRATA_POLY_CUDA_STEP_R64 including bmtp/2/nobmtp tokens, STRATA_POLY_CUDA_GPU_EMBED; always false on HIP/Metal/SYCL).
#pragma once

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace strata::poly {

inline constexpr int kCudaStepR64MaxRows = 64;
inline constexpr int kCudaStepWideMaxRows = 256;

/// Parses STRATA_POLY_CUDA_STEP_RMAX: null/empty/non-numeric/<=64 -> 64, else clamped to [64, 256].
inline int parse_cuda_step_rmax_env(const char* v) noexcept {
    if (!v || !*v) return kCudaStepR64MaxRows;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || !end || *end != '\0') return kCudaStepR64MaxRows;
    if (parsed <= static_cast<long>(kCudaStepR64MaxRows)) return kCudaStepR64MaxRows;
    if (parsed >= static_cast<long>(kCudaStepWideMaxRows)) return kCudaStepWideMaxRows;
    return static_cast<int>(parsed);
}

/// Pure tri-state resolver for STRATA_POLY_CUDA_STEP_RMAX honoring STRATA_CUDA_AUTOTUNE=0 rollback.
inline int resolve_cuda_step_rmax_limit(const char* raw_env, bool autotune_enabled,
                                        int tier_rmax = kCudaStepR64MaxRows) noexcept {
    if (!autotune_enabled) return kCudaStepR64MaxRows;
    if (raw_env && *raw_env) return parse_cuda_step_rmax_env(raw_env);
    return std::clamp(tier_rmax, kCudaStepR64MaxRows, kCudaStepWideMaxRows);
}

inline bool parse_cuda_flag_env(const char* v) noexcept {
    return v != nullptr && v[0] == '1';
}

/// Pure parser for STRATA_POLY_CUDA_STEP_R64 step-R64 flag (preserving backward compatibility with "1"/"0"):
///   nullptr / "" -> -1 (defer to active_cuda_tier_defaults().cuda_step_r64)
///   "1" / "2" / "bmtp" / "nobmtp" (ASCII case-insensitive) -> 1 (explicit ON)
///   "0" / "0,bmtp" / other -> 0 (explicit OFF)
inline int parse_cuda_step_r64_env(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return -1;
    using strata::poly::env::detail::ieq_literal;
    if (ieq_literal(v, "1") || ieq_literal(v, "2") || ieq_literal(v, "bmtp") || ieq_literal(v, "nobmtp")) return 1;
    return 0;
}

/// Pure parser for STRATA_POLY_CUDA_STEP_R64 batch-MTP R64 cap-lift token:
///   nullptr / "" / "1" / other -> -1 (defer to active_cuda_tier_defaults().cuda_bmtp_r64)
///   "2" / "bmtp" / "0,bmtp" (ASCII case-insensitive) -> 1 (explicit ON)
///   "0" / "nobmtp" (ASCII case-insensitive) -> 0 (explicit OFF)
inline int parse_cuda_bmtp_r64_env(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return -1;
    using strata::poly::env::detail::ieq_literal;
    if (ieq_literal(v, "2") || ieq_literal(v, "bmtp") || ieq_literal(v, "0,bmtp")) return 1;
    if (ieq_literal(v, "0") || ieq_literal(v, "nobmtp")) return 0;
    return -1;
}

/// Companion wide-R CUDA kernel switches required for R=32..64 step scaling to beat the baseline 31-row cap.
/// Kept as a name table so this change does not register companion flags owned by separate PRs.
inline constexpr const char* kCudaStepR64CompanionEnvs[3] = {
    "STRATA_POLY_CUDA_GR_PLANES_MMA",
    "STRATA_POLY_Q8P_WIDE_TC",
    "STRATA_POLY_CUDA_BF16_WIDE_GEMV",
};

inline bool parse_cuda_step_r64_companions_env(const char* gr_planes_mma, const char* q8p_wide_tc,
                                               const char* bf16_wide_gemv) noexcept {
    return parse_cuda_flag_env(gr_planes_mma) && parse_cuda_flag_env(q8p_wide_tc) &&
           parse_cuda_flag_env(bf16_wide_gemv);
}

/// Companion wide-R switches (`STRATA_POLY_CUDA_GR_PLANES_MMA`, `STRATA_POLY_Q8P_WIDE_TC`,
/// `STRATA_POLY_CUDA_BF16_WIDE_GEMV`) parse any non-empty value with `v[0] != '0'` as truthy.
inline bool parse_cuda_companion_env(const char* v) noexcept {
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

/// Pure resolver for STRATA_POLY_CUDA_STEP_R64 with static prerequisite guard:
/// explicit non-empty step_env wins; when unset (auto from tier_default), fails closed if any
/// required wide-row partner env was explicitly disabled (`0`, matching their `v[0] != '0'` parser).
inline bool resolve_cuda_step_r64_enabled(const char* step_env, const char* gr_planes_mma,
                                          const char* q8p_wide_tc, const char* bf16_wide_gemv,
                                          bool tier_default) noexcept {
    if (step_env && *step_env) return parse_cuda_step_r64_env(step_env) > 0;
    if (!tier_default) return false;
    if (cuda_detail::cuda_step_r64_excluded_by_companions(step_env, gr_planes_mma, q8p_wide_tc, bf16_wide_gemv,
                                                          tier_default)) {
        return false;
    }
    return true;
}

/// Pure resolver for companion readiness: explicit non-empty env (`v[0] != '0'`) overrides CudaTierDefaults per companion.
inline bool resolve_cuda_step_r64_companions_ready(const char* gr_planes_mma, const char* q8p_wide_tc,
                                                   const char* bf16_wide_gemv,
                                                   const cuda_detail::CudaTierDefaults& d) noexcept {
    const bool gr_ok = (gr_planes_mma && *gr_planes_mma) ? parse_cuda_companion_env(gr_planes_mma) : d.cuda_gr_planes_mma;
    const bool q8p_ok = (q8p_wide_tc && *q8p_wide_tc) ? parse_cuda_companion_env(q8p_wide_tc) : d.q8p_wide_tc;
    const bool bf16_ok =
        (bf16_wide_gemv && *bf16_wide_gemv) ? parse_cuda_companion_env(bf16_wide_gemv) : d.cuda_bf16_wide_gemv;
    return gr_ok && q8p_ok && bf16_ok;
}

namespace detail {
inline std::atomic<int>& cuda_step_r64_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
inline std::atomic<int>& cuda_gpu_embed_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
inline std::atomic<int>& cuda_step_r64_companions_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
inline std::atomic<int>& cuda_step_rmax_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
inline std::atomic<int>& cuda_step_rmax_env_cache_ref() noexcept {
    static std::atomic<int> c{-2};  // -2 = uninit, -1 = unset/empty, >=64 = parsed explicit limit
    return c;
}
inline std::atomic<int>& cuda_bmtp_r64_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
inline const char* cuda_step_r64_env_raw() noexcept {
    static const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_STEP_R64");
    return v;
}
inline int parse_cuda_companion_env_tri(const char* name) noexcept {
    const char* v = strata::poly::env::env_nonempty_str(name);
    if (!v) return -1;
    return parse_cuda_companion_env(v) ? 1 : 0;
}
}  // namespace detail

/// Test override for STRATA_POLY_CUDA_STEP_R64 (-1 = read env, 0 = force off, 1 = force on on CUDA).
inline void cuda_step_r64_override(int mode) noexcept {
    detail::cuda_step_r64_override_ref().store(mode, std::memory_order_relaxed);
}

/// Test override for STRATA_POLY_CUDA_GPU_EMBED (-1 = read env, 0 = force off, 1 = force on on CUDA).
inline void cuda_gpu_embed_override(int mode) noexcept {
    detail::cuda_gpu_embed_override_ref().store(mode, std::memory_order_relaxed);
}

/// True when STRATA_POLY_CUDA_STEP_R64 is enabled on CUDA (explicit env overrides CudaTierDefaults;
/// auto mode fails closed if any wide-row companion env was explicitly set to 0; always false on HIP/Metal/SYCL).
inline bool cuda_step_r64_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const int ov = detail::cuda_step_r64_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int step_env = parse_cuda_step_r64_env(detail::cuda_step_r64_env_raw());
    if (step_env >= 0) return step_env != 0;
    if (!cuda_detail::active_cuda_tier_defaults().cuda_step_r64) return false;
    static const bool any_partner_env_off = []() noexcept {
        return detail::parse_cuda_companion_env_tri(kCudaStepR64CompanionEnvs[0]) == 0 ||
               detail::parse_cuda_companion_env_tri(kCudaStepR64CompanionEnvs[1]) == 0 ||
               detail::parse_cuda_companion_env_tri(kCudaStepR64CompanionEnvs[2]) == 0;
    }();
    return !any_partner_env_off;
#else
    return false;
#endif
}

/// True when STRATA_POLY_CUDA_GPU_EMBED is enabled on CUDA (explicit env overrides CudaTierDefaults;
/// always false on HIP/Metal/SYCL).
inline bool cuda_gpu_embed_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const int ov = detail::cuda_gpu_embed_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = []() noexcept {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_GPU_EMBED");
        if (!v) return -1;
        return parse_cuda_flag_env(v) ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    return cuda_detail::active_cuda_tier_defaults().cuda_gpu_embed;
#else
    return false;
#endif
}

/// Test override for companion wide-R CUDA switches (-1 = read env, 0 = force off, 1 = force on on CUDA).
inline void cuda_step_r64_companions_override(int mode) noexcept {
    detail::cuda_step_r64_companions_override_ref().store(mode, std::memory_order_relaxed);
}

/// Test override for STRATA_POLY_CUDA_STEP_RMAX (-1 = read env + tier default, 0 or <=64 = force 64, >64 = clamp [64, 256] on CUDA).
inline void cuda_step_rmax_override(int limit) noexcept {
    detail::cuda_step_rmax_override_ref().store(limit, std::memory_order_relaxed);
}

/// Resets cached STRATA_POLY_CUDA_STEP_RMAX env state for unit tests mutating process environment variables.
inline void cuda_step_rmax_reset_env_cache_for_test() noexcept {
    detail::cuda_step_rmax_env_cache_ref().store(-2, std::memory_order_relaxed);
}

/// Wide step row ceiling (STRATA_POLY_CUDA_STEP_RMAX, 64 baseline / 256 on verified sm120-96g-linux;
/// forced to 64 when STRATA_CUDA_AUTOTUNE=0; explicit env overrides tier default; always 64 on HIP/Metal/SYCL).
inline int cuda_step_rmax_limit() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const int ov = detail::cuda_step_rmax_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov <= kCudaStepR64MaxRows ? kCudaStepR64MaxRows
                                         : std::clamp(ov, kCudaStepR64MaxRows, kCudaStepWideMaxRows);
    }
    if (!cuda_detail::cuda_autotune_enabled()) return kCudaStepR64MaxRows;
    int cached = detail::cuda_step_rmax_env_cache_ref().load(std::memory_order_relaxed);
    if (cached == -2) {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_STEP_RMAX");
        cached = v ? parse_cuda_step_rmax_env(v) : -1;
        detail::cuda_step_rmax_env_cache_ref().store(cached, std::memory_order_relaxed);
    }
    if (cached >= 0) return cached;
    return std::clamp(cuda_detail::active_cuda_tier_defaults().cuda_step_rmax,
                      kCudaStepR64MaxRows, kCudaStepWideMaxRows);
#else
    return kCudaStepR64MaxRows;
#endif
}

/// True when all 3 companion wide-R CUDA switches are enabled (explicit env overrides CudaTierDefaults;
/// always false on HIP/Metal/SYCL).
inline bool cuda_step_r64_companions_ready() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const int ov = detail::cuda_step_r64_companions_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int gr_env = detail::parse_cuda_companion_env_tri(kCudaStepR64CompanionEnvs[0]);
    static const int q8p_env = detail::parse_cuda_companion_env_tri(kCudaStepR64CompanionEnvs[1]);
    static const int bf16_env = detail::parse_cuda_companion_env_tri(kCudaStepR64CompanionEnvs[2]);
    const cuda_detail::CudaTierDefaults d = cuda_detail::active_cuda_tier_defaults();
    const bool gr_ok = (gr_env >= 0) ? (gr_env != 0) : d.cuda_gr_planes_mma;
    const bool q8p_ok = (q8p_env >= 0) ? (q8p_env != 0) : d.q8p_wide_tc;
    const bool bf16_ok = (bf16_env >= 0) ? (bf16_env != 0) : d.cuda_bf16_wide_gemv;
    return gr_ok && q8p_ok && bf16_ok;
#else
    return false;
#endif
}

/// Exact row capacity for CUDA R=32..64 all-cached single-GPU step() decode.
inline int compute_cuda_step_r64_cap(int rows, int buf_rows, int n_used, int card_rows,
                                     int max_group_slots = 512, int wlogits_rows = 0,
                                     int d_picks_rows = 0) noexcept {
    if (rows < 1 || buf_rows < 1) return 0;
    const int by_card = n_used > 0 ? std::max(1, card_rows / n_used) : kCudaStepR64MaxRows;
    const int by_grp = (n_used > 0 && max_group_slots > 0)
                           ? std::max(1, max_group_slots / n_used)
                           : kCudaStepR64MaxRows;
    int cap = std::min({rows, buf_rows, kCudaStepR64MaxRows, by_card, by_grp});
    if (wlogits_rows > 0) cap = std::min(cap, wlogits_rows);
    if (d_picks_rows > 0) cap = std::min(cap, d_picks_rows);
    return std::max(1, cap);
}

/// Exact row capacity for CUDA wide step() decode up to rmax_limit (clamped to [64, 256]).
/// Identical to compute_cuda_step_r64_cap() whenever rmax_limit <= 64.
inline int compute_cuda_step_wide_cap(int rows, int buf_rows, int n_used, int card_rows,
                                      int max_group_slots = 512, int wlogits_rows = 0,
                                      int d_picks_rows = 0,
                                      int rmax_limit = kCudaStepR64MaxRows) noexcept {
    if (rows < 1 || buf_rows < 1) return 0;
    const int rmax = std::clamp(rmax_limit, kCudaStepR64MaxRows, kCudaStepWideMaxRows);
    const int by_card = n_used > 0 ? std::max(1, card_rows / n_used) : rmax;
    const int by_grp = (n_used > 0 && max_group_slots > 0)
                           ? std::max(1, max_group_slots / n_used)
                           : rmax;
    int cap = std::min({rows, buf_rows, rmax, by_card, by_grp});
    if (wlogits_rows > 0) cap = std::min(cap, wlogits_rows);
    if (d_picks_rows > 0) cap = std::min(cap, d_picks_rows);
    return std::max(1, cap);
}

/// Pure eligibility predicate for CUDA R=32..64 all-cached single-GPU step() decode.
/// Requires compute_cuda_step_r64_cap(...) >= 32 and companions_ready so step_rows_alone() falls back
/// to the baseline 31-row cap when the companion wide-R CUDA kernels are not all enabled.
inline bool compute_cuda_step_r64_active(bool flag_enabled, bool all_cached, bool split, bool has_next,
                                         bool dump, int batch, int rows, int buf_rows,
                                         int n_used, int card_rows, int max_group_slots = 512,
                                         int wlogits_rows = 0, int d_picks_rows = 0,
                                         bool companions_ready = true) noexcept {
    if (!flag_enabled || !companions_ready || !all_cached || split || has_next || dump || batch <= 0 ||
        rows < 32 || buf_rows < 32 || n_used <= 0 ||
        static_cast<int64_t>(n_used) * 32 > static_cast<int64_t>(card_rows)) {
        return false;
    }
    return compute_cuda_step_r64_cap(rows, buf_rows, n_used, card_rows, max_group_slots,
                                     wlogits_rows, d_picks_rows) >= 32;
}

/// Test override for batch-MTP R64 cap lift (-1 = read env / active tier default, 0 = force off, 1 = force on on CUDA).
inline void cuda_bmtp_r64_override(int mode) noexcept {
    detail::cuda_bmtp_r64_override_ref().store(mode, std::memory_order_relaxed);
}

/// True when STRATA_POLY_CUDA_STEP_R64=bmtp|2|0,bmtp on CUDA, or auto-promoted by
/// active_cuda_tier_defaults().cuda_bmtp_r64 when unset/"1" (default OFF on all tiers; always false on HIP/Metal/SYCL).
inline bool cuda_bmtp_r64_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const int ov = detail::cuda_bmtp_r64_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env_mode = parse_cuda_bmtp_r64_env(detail::cuda_step_r64_env_raw());
    if (env_mode >= 0) return env_mode != 0;
    return cuda_detail::active_cuda_tier_defaults().cuda_bmtp_r64;
#else
    return false;
#endif
}

/// Pure batch-MTP verify step row cap:
///   - When rmax_limit > kCudaStepR64MaxRows (wide RMAX mode): preserves full step_rows_alone.
///   - Else when cuda_bmtp_r64_active is true: lifts the default 32-row cap up to min(step_rows_alone, 64).
///   - Else (default OFF): caps at min(step_rows_alone, 32).
inline int compute_bmtp_step_cap(int step_rows_alone, bool cuda_bmtp_r64_active,
                                 int rmax_limit = kCudaStepR64MaxRows) noexcept {
    if (rmax_limit > kCudaStepR64MaxRows) return step_rows_alone;
    return cuda_bmtp_r64_active ? std::min(step_rows_alone, kCudaStepR64MaxRows) : std::min(step_rows_alone, 32);
}

/// Pure batch-MTP draft row budget for a verify step of `active_seqs` concurrent sequences.
inline int compute_bmtp_row_budget(int step_rows_alone, int active_seqs, bool cuda_bmtp_r64_active,
                                   int rmax_limit = kCudaStepR64MaxRows) noexcept {
    return std::max(0, compute_bmtp_step_cap(step_rows_alone, cuda_bmtp_r64_active, rmax_limit) - active_seqs);
}

}  // namespace strata::poly
