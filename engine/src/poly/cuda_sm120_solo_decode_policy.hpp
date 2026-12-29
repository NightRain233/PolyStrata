// src/poly/cuda_sm120_solo_decode_policy.hpp - Centralized policy gates, zero-new-env opt-in
// triggers, C++ test overrides, and STRATA_CUDA_AUTOTUNE=0 atomic rollback for CUDA SM80+/SM120
// solo decode and side-stream overlap features (D1 window full graph, D2 side_st_ overlap,
// D4A persistent 1-kernel GDN mid-chain).
//
// Pure C++17 header with zero CUDA, OS, or heavy headers. Unconditionally inline-false stubs on
// Metal, HIP, and SYCL. Default ON strictly on the verified sm120-96g-linux tier via
// CudaTierDefaults; default OFF on all unmeasured tiers (zero extrapolation).
//
// Reuses three already-registered environment switches for cross-tier A/B benchmarking with zero
// new env names and byte-identical preservation of existing "0"/"1"/unset semantics:
//   - STRATA_POLY_FULL_GRAPH:       "0" -> off; "window"/"2" -> force D1 ON on any CUDA SM80+;
//                                   unset/"1"/other -> defer to active_cuda_tier_defaults().
//   - STRATA_POLY_SHEXP_FUSED:      "0" -> off; "3"/"overlap" -> force D2 ON on any CUDA SM80+;
//                                   unset/"1"/"2"/other -> defer to active_cuda_tier_defaults().
//   - STRATA_POLY_CUDA_GDN_RO_WIDE: "no_midchain" -> off; "midchain"/"2" -> force D4A ON on any
//                                   CUDA SM80+; unset/"0"/"1"/other -> defer to tier defaults.
//
// Setting STRATA_CUDA_AUTOTUNE=0 forces all 3 gates OFF atomically (unless overridden in tests).
#pragma once

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strata::poly {

namespace sm120_solo_detail {

inline constexpr bool ascii_ieq(const char* a, const char* b) noexcept {
    if (!a || !b) return false;
    while (*a != '\0' && *b != '\0') {
        const char la = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a - 'A' + 'a') : *a;
        if (la != *b) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

inline std::atomic<int>& window_full_graph_ov() noexcept {
    static std::atomic<int> v{-1};
    return v;
}

inline std::atomic<int>& shexp_side_overlap_ov() noexcept {
    static std::atomic<int> v{-1};
    return v;
}

inline std::atomic<int>& gdn_mid_chain_ov() noexcept {
    static std::atomic<int> v{-1};
    return v;
}

inline std::atomic<int>& window_full_graph_env_cache() noexcept {
    static std::atomic<int> v{-2};  // -2 = uninit, -1 = defer to tier, 0 = force off, 1 = force on
    return v;
}

inline std::atomic<int>& shexp_side_overlap_env_cache() noexcept {
    static std::atomic<int> v{-2};
    return v;
}

inline std::atomic<int>& gdn_mid_chain_env_cache() noexcept {
    static std::atomic<int> v{-2};
    return v;
}

}  // namespace sm120_solo_detail

/// Tri-state parser for D1 via existing STRATA_POLY_FULL_GRAPH:
///   "0" -> 0 (off); "window" / "2" (ASCII CI) -> 1 (force on); unset / "1" / other -> -1 (defer to tier).
inline constexpr int parse_cuda_window_full_graph_env(const char* raw) noexcept {
    if (!raw || !*raw) return -1;
    if (sm120_solo_detail::ascii_ieq(raw, "0")) return 0;
    if (sm120_solo_detail::ascii_ieq(raw, "2") || sm120_solo_detail::ascii_ieq(raw, "window")) return 1;
    return -1;
}

/// Tri-state parser for D2 via existing STRATA_POLY_SHEXP_FUSED:
///   "0" -> 0 (off); "3" / "overlap" (ASCII CI) -> 1 (force on); unset / "1" / "2" / other -> -1 (defer to tier).
inline constexpr int parse_cuda_shexp_side_overlap_env(const char* raw) noexcept {
    if (!raw || !*raw) return -1;
    if (sm120_solo_detail::ascii_ieq(raw, "0")) return 0;
    if (sm120_solo_detail::ascii_ieq(raw, "3") || sm120_solo_detail::ascii_ieq(raw, "overlap")) return 1;
    return -1;
}

/// Mode parser for Qwen4::moe_shared() STRATA_POLY_SHEXP_FUSED:
///   unset / empty -> 1 (default); "overlap" (ASCII CI) -> 1 (so enabling D2 overlap never disables
///   fused fallback via atoi("overlap") == 0); numeric strings preserve exact std::atoi() behavior.
inline constexpr int parse_shexp_fused_mode_env(const char* raw) noexcept {
    if (!raw || !*raw) return 1;
    if (sm120_solo_detail::ascii_ieq(raw, "overlap")) return 1;
    const char* p = raw;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == '\f' || *p == '\v') ++p;
    int sign = 1;
    if (*p == '-') {
        sign = -1;
        ++p;
    } else if (*p == '+') {
        ++p;
    }
    if (*p < '0' || *p > '9') return 0;
    int acc = 0;
    while (*p >= '0' && *p <= '9') {
        acc = acc * 10 + (*p - '0');
        ++p;
    }
    return sign * acc;
}

/// Tri-state parser for D4A via existing STRATA_POLY_CUDA_GDN_RO_WIDE:
///   "no_midchain" (ASCII CI) -> 0 (off); "midchain" / "2" (ASCII CI) -> 1 (force on);
///   unset / "0" / "1" / other -> -1 (defer to tier).
inline constexpr int parse_cuda_gdn_mid_chain_env(const char* raw) noexcept {
    if (!raw || !*raw) return -1;
    if (sm120_solo_detail::ascii_ieq(raw, "no_midchain")) return 0;
    if (sm120_solo_detail::ascii_ieq(raw, "2") || sm120_solo_detail::ascii_ieq(raw, "midchain")) return 1;
    return -1;
}

inline constexpr bool resolve_cuda_window_full_graph(const char* raw_env, bool autotune_on,
                                                     bool tier_default) noexcept {
    if (!autotune_on) return false;
    const int tri = parse_cuda_window_full_graph_env(raw_env);
    return (tri >= 0) ? (tri != 0) : tier_default;
}

inline constexpr bool resolve_cuda_shexp_side_overlap(const char* raw_env, bool autotune_on,
                                                      bool tier_default) noexcept {
    if (!autotune_on) return false;
    const int tri = parse_cuda_shexp_side_overlap_env(raw_env);
    return (tri >= 0) ? (tri != 0) : tier_default;
}

inline constexpr bool resolve_cuda_gdn_mid_chain(const char* raw_env, bool autotune_on,
                                                 bool tier_default) noexcept {
    if (!autotune_on) return false;
    const int tri = parse_cuda_gdn_mid_chain_env(raw_env);
    return (tri >= 0) ? (tri != 0) : tier_default;
}

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

inline bool cuda_window_full_graph_enabled() noexcept { return false; }
inline void cuda_window_full_graph_override(int mode) noexcept { (void) mode; }

inline bool cuda_shexp_side_overlap_enabled() noexcept { return false; }
inline void cuda_shexp_side_overlap_override(int mode) noexcept { (void) mode; }

inline bool cuda_gdn_mid_chain_enabled() noexcept { return false; }
inline void cuda_gdn_mid_chain_override(int mode) noexcept { (void) mode; }

inline void cuda_sm120_solo_decode_reset_env_cache_for_test() noexcept {}

#else

namespace sm120_solo_detail {

template <int (*Parser)(const char*) noexcept>
inline int cached_tri(const char* env_name, std::atomic<int>& cache) noexcept {
    int v = cache.load(std::memory_order_relaxed);
    if (v == -2) {
        v = Parser(strata::poly::env::env_str(env_name));
        cache.store(v, std::memory_order_relaxed);
    }
    return v;
}

}  // namespace sm120_solo_detail

/// Resets cached env parse state for unit tests mutating process environment variables.
inline void cuda_sm120_solo_decode_reset_env_cache_for_test() noexcept {
    sm120_solo_detail::window_full_graph_env_cache().store(-2, std::memory_order_relaxed);
    sm120_solo_detail::shexp_side_overlap_env_cache().store(-2, std::memory_order_relaxed);
    sm120_solo_detail::gdn_mid_chain_env_cache().store(-2, std::memory_order_relaxed);
}

/// D1: Single-graph CUDA window(t) + decoupled warmed inline PLE.
inline bool cuda_window_full_graph_enabled() noexcept {
    const int ov = sm120_solo_detail::window_full_graph_ov().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    const int tri = sm120_solo_detail::cached_tri<parse_cuda_window_full_graph_env>(
        "STRATA_POLY_FULL_GRAPH", sm120_solo_detail::window_full_graph_env_cache());
    if (tri >= 0) return tri != 0;
    return cuda_detail::active_cuda_tier_defaults().cuda_window_full_graph;
}

/// Test override: -1 = read env + tier default + autotune, 0 = force OFF, 1 = force ON.
inline void cuda_window_full_graph_override(int mode) noexcept {
    sm120_solo_detail::window_full_graph_ov().store(mode, std::memory_order_relaxed);
}

/// D2: High-priority side_st_ overlap of moe_shared concurrently with moe_card.
inline bool cuda_shexp_side_overlap_enabled() noexcept {
    const int ov = sm120_solo_detail::shexp_side_overlap_ov().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    const int tri = sm120_solo_detail::cached_tri<parse_cuda_shexp_side_overlap_env>(
        "STRATA_POLY_SHEXP_FUSED", sm120_solo_detail::shexp_side_overlap_env_cache());
    if (tri >= 0) return tri != 0;
    return cuda_detail::active_cuda_tier_defaults().cuda_shexp_side_overlap;
}

/// Test override: -1 = read env + tier default + autotune, 0 = force OFF, 1 = force ON.
inline void cuda_shexp_side_overlap_override(int mode) noexcept {
    sm120_solo_detail::shexp_side_overlap_ov().store(mode, std::memory_order_relaxed);
}

/// D4A: Persistent 1-kernel GDN mid-chain (q8_planes wqkv_gate+beta_alpha + conv/L2/gates/rec + RMSNorm/sigmoid/Q8 + wo).
inline bool cuda_gdn_mid_chain_enabled() noexcept {
    const int ov = sm120_solo_detail::gdn_mid_chain_ov().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    const int tri = sm120_solo_detail::cached_tri<parse_cuda_gdn_mid_chain_env>(
        "STRATA_POLY_CUDA_GDN_RO_WIDE", sm120_solo_detail::gdn_mid_chain_env_cache());
    if (tri >= 0) return tri != 0;
    return cuda_detail::active_cuda_tier_defaults().cuda_gdn_mid_chain;
}

/// Test override: -1 = read env + tier default + autotune, 0 = force OFF, 1 = force ON.
inline void cuda_gdn_mid_chain_override(int mode) noexcept {
    sm120_solo_detail::gdn_mid_chain_ov().store(mode, std::memory_order_relaxed);
}

#endif

}  // namespace strata::poly
