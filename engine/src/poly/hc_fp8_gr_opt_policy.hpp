// src/poly/hc_fp8_gr_opt_policy.hpp - Pure-C++17 opt-in policy for CUDA --hc-fp8 Hyper-Connection (GR)
// unmerged down+inject load-time merge and fused FP8 up+gate-mean prefill (STRATA_POLY_HC_FP8_GR_OPT=1,
// default OFF; active only when --hc-fp8 is also enabled).
#pragma once

#include "cuda_hw_topo.hpp"
#include "hc_fp8.hpp"
#include "poly_env.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::poly {

namespace detail {

constexpr bool hc_fp8_ascii_ieq(const char* a, const char* b_lower) noexcept {
    if (!a || !b_lower) return false;
    size_t i = 0;
    for (; a[i] != '\0' && b_lower[i] != '\0'; ++i) {
        unsigned char c = static_cast<unsigned char>(a[i]);
        if (c >= static_cast<unsigned char>('A') && c <= static_cast<unsigned char>('Z')) {
            c = static_cast<unsigned char>(c + ('a' - 'A'));
        }
        if (c != static_cast<unsigned char>(b_lower[i])) return false;
    }
    return a[i] == '\0' && b_lower[i] == '\0';
}

}  // namespace detail

/// Strict ASCII case-insensitive parser for STRATA_POLY_HC_FP8_GR_OPT.
/// Returns true only for exact "1", "true", "on", or "yes"; all other values (and nullptr/empty) return false.
constexpr bool parse_hc_fp8_gr_opt_env(const char* val) noexcept {
    if (!val || val[0] == '\0') return false;
    return detail::hc_fp8_ascii_ieq(val, "1") || detail::hc_fp8_ascii_ieq(val, "true") ||
           detail::hc_fp8_ascii_ieq(val, "on") || detail::hc_fp8_ascii_ieq(val, "yes");
}

/// Process-level switch for STRATA_POLY_HC_FP8_GR_OPT (CUDA only; explicit env overrides CudaTierDefaults;
/// always false on Metal/SYCL/HIP).
inline bool hc_fp8_gr_opt_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906) && !defined(__HIPCC__)
    static const int env = []() noexcept {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_HC_FP8_GR_OPT");
        if (!v) return -1;
        return parse_hc_fp8_gr_opt_env(v) ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    return cuda_detail::active_cuda_tier_defaults().hc_fp8_gr_opt;
#else
    return false;
#endif
}

/// Returns true iff separate hc_*.down and hc_*.inject tensors are eligible to be quantized and merged at load time
/// into a single kTypeHcFp8 down_inject matrix [n_in, hc_lr + hc].
inline bool hc_fp8_can_merge_down_inject(bool opt_on, bool hc_fp8_on, bool need_inject, bool has_merged_tensor,
                                         bool has_down, bool has_inject, uint32_t down_type, uint32_t inject_type,
                                         int n_in) noexcept {
    if (!opt_on || !hc_fp8_on || !need_inject || has_merged_tensor || !has_down || !has_inject) return false;
    if (n_in <= 0 || (n_in % 32) != 0) return false;
    return hc_fp8::source_type_eligible(down_type) && hc_fp8::source_type_eligible(inject_type);
}

}  // namespace strata::poly
