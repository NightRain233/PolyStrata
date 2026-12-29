#pragma once
// src/poly/nvfp4_down_scatter_policy.hpp - Pure C++17 host policy for opt-in Blackwell sm_120
// NVFP4 2-stage pipeline and fused Down-projection scatter-add (STRATA_POLY_NVFP4_DOWN_SCATTER=1).
//
// Zero CUDA/HIP/Windows headers so all backends and standalone host unit tests share the exact logic.

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::poly {

namespace detail {

constexpr char nvfp4_down_scatter_ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

constexpr bool nvfp4_down_scatter_ieq(const char* a, const char* b) noexcept {
    if (a == nullptr || b == nullptr) return false;
    while (*a != '\0' && *b != '\0') {
        if (nvfp4_down_scatter_ascii_lower(*a) != *b) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

inline std::atomic<int>& nvfp4_gpu_group_override() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

}  // namespace detail

/// Strict ASCII case-insensitive opt-in parser for STRATA_POLY_NVFP4_DOWN_SCATTER:
/// accepts "1", "true", "on", "yes" only; nullptr/empty/other -> false.
constexpr bool parse_nvfp4_down_scatter_env(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0') return false;
    return detail::nvfp4_down_scatter_ieq(val, "1") ||
           detail::nvfp4_down_scatter_ieq(val, "true") ||
           detail::nvfp4_down_scatter_ieq(val, "on") ||
           detail::nvfp4_down_scatter_ieq(val, "yes");
}

/// Process-level check for STRATA_POLY_NVFP4_DOWN_SCATTER (explicit env overrides CudaTierDefaults).
/// Compiles to false on Metal, SYCL, and HIP builds.
inline bool nvfp4_down_scatter_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(GGML_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    static const int env = []() noexcept {
        const char* val = strata::poly::env::env_nonempty_str("STRATA_POLY_NVFP4_DOWN_SCATTER");
        if (!val) return -1;
        return parse_nvfp4_down_scatter_env(val) ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    return cuda_detail::active_cuda_tier_defaults().nvfp4_down_scatter;
#else
    return false;
#endif
}

/// Strict ASCII case-insensitive opt-in parser for STRATA_POLY_NVFP4_SCATTER_STRIP:
/// accepts "1", "true", "on", "yes" only; nullptr/empty/other -> false.
constexpr bool parse_nvfp4_scatter_strip_env(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0') return false;
    return detail::nvfp4_down_scatter_ieq(val, "1") ||
           detail::nvfp4_down_scatter_ieq(val, "true") ||
           detail::nvfp4_down_scatter_ieq(val, "on") ||
           detail::nvfp4_down_scatter_ieq(val, "yes");
}

/// Process-level check for STRATA_POLY_NVFP4_SCATTER_STRIP (L2 column-strip swizzle +
/// vectorized v4.f32 global atomic reduction on Blackwell sm_12x flat scatter; explicit env overrides CudaTierDefaults).
/// Compiles to false on Metal, SYCL, and HIP builds.
inline bool nvfp4_scatter_strip_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(GGML_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    static const int env = []() noexcept {
        const char* val = strata::poly::env::env_nonempty_str("STRATA_POLY_NVFP4_SCATTER_STRIP");
        if (!val) return -1;
        return parse_nvfp4_scatter_strip_env(val) ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    return cuda_detail::active_cuda_tier_defaults().nvfp4_scatter_strip;
#else
    return false;
#endif
}

/// Eligibility predicate for fused NVFP4 Down-projection scatter-add.
constexpr bool nvfp4_down_scatter_eligible(bool enabled, bool nvfp4_down, int64_t n_embd, int64_t n_ff,
                                           int sub_rows) noexcept {
    return enabled && nvfp4_down && n_embd > 0 && n_ff > 0 && (n_ff % 128 == 0) && sub_rows > 0;
}

/// Eligibility predicate for fused NVFP4 Down-projection scatter-add inside Engine::moe_rows().
constexpr bool nvfp4_moe_rows_scatter_eligible(bool scatter_enabled, bool by_at, bool guard, int n_cpu,
                                               int64_t prefill_pruned, int rg, int rc, bool mixed,
                                               bool moe_sum_later, bool nvfp4_down_supported,
                                               bool has_fo) noexcept {
    return scatter_enabled && by_at && !guard && n_cpu == 0 && prefill_pruned == 0 && rg == rc && rc > 0 &&
           !mixed && !moe_sum_later && nvfp4_down_supported && has_fo;
}

/// Test override for STRATA_POLY_NVFP4_GPU_GROUP (-1 = follow env / CudaTierDefaults, 0 = off, 1 = on).
inline void nvfp4_gpu_group_set_override(int mode) noexcept {
    detail::nvfp4_gpu_group_override().store(mode, std::memory_order_relaxed);
}

/// Process-level check for STRATA_POLY_NVFP4_GPU_GROUP (all-cached GPU MoE routing grouper +
/// single-launch flattened tile schedule on Blackwell sm_120).
/// Compiles to false on Metal, SYCL, and HIP builds.
inline bool nvfp4_gpu_group_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(GGML_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    const int ov = detail::nvfp4_gpu_group_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = cuda_detail::parse_optional_bool_env("STRATA_POLY_NVFP4_GPU_GROUP");
    if (env >= 0) return env != 0;
    return cuda_detail::active_cuda_tier_defaults().nvfp4_gpu_group;
#else
    return false;
#endif
}

/// Eligibility predicate for zero-sync all-cached GPU MoE grouper + flattened NVFP4 prefill schedule.
constexpr bool nvfp4_gpu_group_eligible(bool gpu_group_enabled, bool down_scatter_enabled, bool swiglu_fuse_enabled,
                                        bool nvfp4_fast, bool all_cached, bool on_card, bool dump, bool has_pool,
                                        bool mixed, bool gelu, float situ_beta, bool pbias, bool mxfp8_slots,
                                        bool moe_sum_later, bool gpu_pruned, bool recording, int n_expert, int rr,
                                        size_t cap, bool has_fo, bool has_tab_ptrs, bool guard, bool nvfp4_gu,
                                        bool nvfp4_down, bool reads_by_index_gu, bool slots_valid) noexcept {
    return gpu_group_enabled && down_scatter_enabled && swiglu_fuse_enabled && nvfp4_fast &&
           all_cached && on_card && !dump && !has_pool && !mixed && !gelu && (situ_beta <= 0.f) && !pbias &&
           !mxfp8_slots && !moe_sum_later && !gpu_pruned && !recording &&
           n_expert >= 1 && n_expert <= 512 && rr > 0 && static_cast<size_t>(rr) <= cap &&
           has_fo && has_tab_ptrs && !guard && nvfp4_gu && nvfp4_down && reads_by_index_gu && slots_valid;
}

}  // namespace strata::poly
