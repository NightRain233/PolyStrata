#pragma once
// src/poly/nvfp4_down_scatter_policy.hpp - Pure C++17 host policy for opt-in Blackwell sm_120
// NVFP4 2-stage pipeline and fused Down-projection scatter-add (STRATA_POLY_NVFP4_DOWN_SCATTER=1).
//
// Zero CUDA/HIP/Windows headers so all backends and standalone host unit tests share the exact logic.

#include "cuda_hw_topo.hpp"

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
        const char* val = std::getenv("STRATA_POLY_NVFP4_DOWN_SCATTER");
        if (!val || !*val) return -1;
        return parse_nvfp4_down_scatter_env(val) ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    return cuda_detail::active_cuda_tier_defaults().nvfp4_down_scatter;
#else
    return false;
#endif
}

/// Eligibility predicate for fused NVFP4 Down-projection scatter-add.
constexpr bool nvfp4_down_scatter_eligible(bool enabled, bool nvfp4_down, int64_t n_embd, int64_t n_ff,
                                           int sub_rows) noexcept {
    return enabled && nvfp4_down && n_embd > 0 && n_ff > 0 && (n_ff % 128 == 0) && sub_rows > 0;
}

}  // namespace strata::poly
