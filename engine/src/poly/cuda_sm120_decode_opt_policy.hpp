// src/poly/cuda_sm120_decode_opt_policy.hpp - Centralized opt-in switches, strict env parsing,
// test overrides, and STRATA_CUDA_AUTOTUNE=0 atomic rollback for lossless SM120 4x128K decode optimizations.
//
// All 4 switches are strictly Default OFF on CUDA and unconditionally inline-false stubs on Metal, HIP, and SYCL:
//   - STRATA_POLY_CUDA_DRAFT_CHAIN_GRAPH   (Track 1b: 1-graph device-chained draft_many_chain)
//   - STRATA_POLY_CUDA_QSA_TOPK_SPLIT      (Track 5c: multi-CTA split-radix QSA TopK)
//   - STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX (W2-1: fused route + group + 1-pass x2_quant for MoE-NVFP4 TC)
//   - STRATA_POLY_CUDA_LOW_CTA_OCC         (Track 5b + W2-2b: low-CTA occupancy split for GR up & shexp SwiGLU)
//
// Setting STRATA_CUDA_AUTOTUNE=0 forces all 4 switches OFF atomically (unless explicitly overridden in unit tests).
#pragma once

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <atomic>
#include <cstdlib>

namespace strata::poly {

namespace sm120_opt_detail {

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

inline std::atomic<int>& draft_chain_graph_ov() noexcept {
    static std::atomic<int> v{-1};
    return v;
}

inline std::atomic<int>& qsa_topk_split_ov() noexcept {
    static std::atomic<int> v{-1};
    return v;
}

inline std::atomic<int>& moe_nvfp4_fused_aux_ov() noexcept {
    static std::atomic<int> v{-1};
    return v;
}

inline std::atomic<int>& low_cta_occ_ov() noexcept {
    static std::atomic<int> v{-1};
    return v;
}

inline std::atomic<int>& draft_chain_graph_env_cache() noexcept {
    static std::atomic<int> v{-1};
    return v;
}

inline std::atomic<int>& qsa_topk_split_env_cache() noexcept {
    static std::atomic<int> v{-1};
    return v;
}

inline std::atomic<int>& moe_nvfp4_fused_aux_env_cache() noexcept {
    static std::atomic<int> v{-1};
    return v;
}

inline std::atomic<int>& low_cta_occ_env_cache() noexcept {
    static std::atomic<int> v{-1};
    return v;
}

}  // namespace sm120_opt_detail

/// Strict ASCII case-insensitive opt-in flag parser: true iff exact "1", "true", "on", or "yes".
inline constexpr bool parse_cuda_sm120_opt_flag(const char* raw) noexcept {
    if (!raw || !*raw) return false;
    return sm120_opt_detail::ascii_ieq(raw, "1") ||
           sm120_opt_detail::ascii_ieq(raw, "true") ||
           sm120_opt_detail::ascii_ieq(raw, "on") ||
           sm120_opt_detail::ascii_ieq(raw, "yes");
}

/// Pure resolver combining env flag with STRATA_CUDA_AUTOTUNE atomic rollback.
inline constexpr bool resolve_cuda_sm120_opt_flag(const char* raw_env, bool autotune_enabled) noexcept {
    if (!autotune_enabled) return false;
    return parse_cuda_sm120_opt_flag(raw_env);
}

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

inline bool cuda_draft_chain_graph_enabled() noexcept { return false; }
inline void cuda_draft_chain_graph_override(int mode) noexcept { (void) mode; }

inline bool cuda_qsa_topk_split_enabled() noexcept { return false; }
inline void cuda_qsa_topk_split_override(int mode) noexcept { (void) mode; }

inline bool cuda_moe_nvfp4_fused_aux_enabled() noexcept { return false; }
inline void cuda_moe_nvfp4_fused_aux_override(int mode) noexcept { (void) mode; }

inline bool cuda_low_cta_occ_enabled() noexcept { return false; }
inline void cuda_low_cta_occ_override(int mode) noexcept { (void) mode; }

inline void cuda_sm120_opt_reset_env_cache_for_test() noexcept {}

#else

namespace sm120_opt_detail {

// Note: env_name is the first argument so tools/settings_register.py recognizes every env read statically.
inline bool cached_env_flag(const char* env_name, std::atomic<int>& cache) noexcept {
    int v = cache.load(std::memory_order_relaxed);
    if (v < 0) {
        v = parse_cuda_sm120_opt_flag(strata::poly::env::env_str(env_name)) ? 1 : 0;
        cache.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

}  // namespace sm120_opt_detail

/// Resets cached env flags to uninitialized (-1) for unit tests mutating process environment variables.
inline void cuda_sm120_opt_reset_env_cache_for_test() noexcept {
    sm120_opt_detail::draft_chain_graph_env_cache().store(-1, std::memory_order_relaxed);
    sm120_opt_detail::qsa_topk_split_env_cache().store(-1, std::memory_order_relaxed);
    sm120_opt_detail::moe_nvfp4_fused_aux_env_cache().store(-1, std::memory_order_relaxed);
    sm120_opt_detail::low_cta_occ_env_cache().store(-1, std::memory_order_relaxed);
}

/// Track 1b: opt-in 1-graph device-chained draft_many_chain (STRATA_POLY_CUDA_DRAFT_CHAIN_GRAPH=1, default OFF).
inline bool cuda_draft_chain_graph_enabled() noexcept {
    const int ov = sm120_opt_detail::draft_chain_graph_ov().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    return sm120_opt_detail::cached_env_flag("STRATA_POLY_CUDA_DRAFT_CHAIN_GRAPH",
                                             sm120_opt_detail::draft_chain_graph_env_cache());
}

/// Test override: -1 = read env + autotune, 0 = force OFF, 1 = force ON.
inline void cuda_draft_chain_graph_override(int mode) noexcept {
    sm120_opt_detail::draft_chain_graph_ov().store(mode, std::memory_order_relaxed);
}

/// Track 5c: opt-in multi-CTA split-radix QSA TopK (STRATA_POLY_CUDA_QSA_TOPK_SPLIT=1, default OFF).
inline bool cuda_qsa_topk_split_enabled() noexcept {
    const int ov = sm120_opt_detail::qsa_topk_split_ov().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    return sm120_opt_detail::cached_env_flag("STRATA_POLY_CUDA_QSA_TOPK_SPLIT",
                                             sm120_opt_detail::qsa_topk_split_env_cache());
}

/// Test override: -1 = read env + autotune, 0 = force OFF, 1 = force ON.
inline void cuda_qsa_topk_split_override(int mode) noexcept {
    sm120_opt_detail::qsa_topk_split_ov().store(mode, std::memory_order_relaxed);
}

/// W2-1: opt-in fused route + group + 1-pass x2_quant for MoE-NVFP4 TC (STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX=1, default OFF).
inline bool cuda_moe_nvfp4_fused_aux_enabled() noexcept {
    const int ov = sm120_opt_detail::moe_nvfp4_fused_aux_ov().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    return sm120_opt_detail::cached_env_flag("STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX",
                                             sm120_opt_detail::moe_nvfp4_fused_aux_env_cache());
}

/// Test override: -1 = read env + autotune, 0 = force OFF, 1 = force ON.
inline void cuda_moe_nvfp4_fused_aux_override(int mode) noexcept {
    sm120_opt_detail::moe_nvfp4_fused_aux_ov().store(mode, std::memory_order_relaxed);
}

/// Track 5b + W2-2b: opt-in low-CTA occupancy split for GR up & shexp SwiGLU (STRATA_POLY_CUDA_LOW_CTA_OCC=1, default OFF).
inline bool cuda_low_cta_occ_enabled() noexcept {
    const int ov = sm120_opt_detail::low_cta_occ_ov().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    return sm120_opt_detail::cached_env_flag("STRATA_POLY_CUDA_LOW_CTA_OCC",
                                             sm120_opt_detail::low_cta_occ_env_cache());
}

/// Test override: -1 = read env + autotune, 0 = force OFF, 1 = force ON.
inline void cuda_low_cta_occ_override(int mode) noexcept {
    sm120_opt_detail::low_cta_occ_ov().store(mode, std::memory_order_relaxed);
}

#endif

}  // namespace strata::poly
