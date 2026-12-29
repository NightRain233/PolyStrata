// src/poly/nvfp4_swiglu_fuse_policy.hpp - Pure-C++17 host policy for opt-in fused SwiGLU + clamp -> NVFP4-x2
// activation quantization on Blackwell sm_120 (STRATA_POLY_NVFP4_SWIGLU_FUSE=1, default OFF).
#pragma once

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <cstdlib>

namespace strata::poly {

namespace detail {

inline constexpr bool nvfp4_swiglu_ascii_ieq(const char* a, const char* b) noexcept {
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

/// Strict ASCII case-insensitive opt-in env parser: accepts only "1", "true", "on", "yes" (default false).
inline constexpr bool parse_nvfp4_swiglu_fuse_env(const char* val) noexcept {
    if (!val || !*val) return false;
    return detail::nvfp4_swiglu_ascii_ieq(val, "1") ||
           detail::nvfp4_swiglu_ascii_ieq(val, "true") ||
           detail::nvfp4_swiglu_ascii_ieq(val, "on") ||
           detail::nvfp4_swiglu_ascii_ieq(val, "yes");
}

/// Process-cached opt-in flag reading STRATA_POLY_NVFP4_SWIGLU_FUSE
/// (default OFF; always false on Metal/SYCL/HIP; explicit env overrides CudaTierDefaults).
inline bool nvfp4_swiglu_fuse_enabled() noexcept {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(GGML_USE_HIP) || \
    defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)
    return false;
#else
    static const int env = []() noexcept {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_NVFP4_SWIGLU_FUSE");
        if (!v) return -1;
        return parse_nvfp4_swiglu_fuse_env(v) ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    return cuda_detail::active_cuda_tier_defaults().nvfp4_swiglu_fuse;
#endif
}

/// Pure eligibility predicate for taking the fused SwiGLU + clamp -> NVFP4-x2 activation quantization path.
inline constexpr bool nvfp4_swiglu_fuse_eligible(bool enabled, bool nvfp4_down, int n_ff, int rows,
                                                 bool gelu, float situ_beta) noexcept {
    return enabled && nvfp4_down && n_ff > 0 && (n_ff % 64) == 0 && rows > 0 && !gelu && situ_beta <= 0.0f;
}

}  // namespace strata::poly
