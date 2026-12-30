// src/poly/cuda_cpasync_ca.hpp - Opt-in CUDA cp.async.ca (L1+L2 cached) + 2-barrier Q8_0/q8_planes
// decode/prefill/GR switch (reuses STRATA_POLY_Q8P_WIDE_TC token "ca"/"2"/"0,ca" and CudaTierDefaults::cuda_cpasync_ca;
// strictly Default-OFF across all tiers, always false on HIP/Metal/SYCL).
//
// Header-only pure C++17 with zero CUDA/HIP/Metal/SYCL headers so all backends and standalone host unit tests
// share the exact switch logic.
#pragma once

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <atomic>

namespace strata::poly {

/// Tri-state parser for `cuda_cpasync_ca` tokens in STRATA_POLY_Q8P_WIDE_TC (ASCII case-insensitive):
///   - nullptr / ""   -> -1 (unset: defer to active_cuda_tier_defaults().cuda_cpasync_ca)
///   - "ca" / "2" / "0,ca" -> 1 (explicit ON; "0,ca" keeps q8p_wide_tc_enabled() false for isolated A/B)
///   - "0" / "noca"   -> 0 (explicit OFF)
///   - "1" / other    -> -1 (defer to active_cuda_tier_defaults().cuda_cpasync_ca)
inline int parse_cuda_cpasync_ca_env(const char* v) noexcept {
    if (!v || !*v) return -1;
    if (env::detail::ieq_literal(v, "ca") || env::detail::ieq_literal(v, "2") ||
        env::detail::ieq_literal(v, "0,ca")) {
        return 1;
    }
    if (env::detail::ieq_literal(v, "0") || env::detail::ieq_literal(v, "noca")) {
        return 0;
    }
    return -1;
}

namespace detail {
inline std::atomic<int>& cuda_cpasync_ca_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
}  // namespace detail

/// Test override for cuda_cpasync_ca (-1 = read env / tier default, 0 = force off, 1 = force on on CUDA).
inline void cuda_cpasync_ca_override(int mode) noexcept {
    detail::cuda_cpasync_ca_override_ref().store(mode, std::memory_order_relaxed);
}

/// True when cuda_cpasync_ca is active on CUDA (override -> STRATA_POLY_Q8P_WIDE_TC token ->
/// active_cuda_tier_defaults().cuda_cpasync_ca; default OFF, always false on HIP/Metal/SYCL).
inline bool cuda_cpasync_ca_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
    const int ov = detail::cuda_cpasync_ca_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env_mode = parse_cuda_cpasync_ca_env(
        strata::poly::env::env_nonempty_str("STRATA_POLY_Q8P_WIDE_TC"));
    if (env_mode >= 0) return env_mode != 0;
    return cuda_detail::active_cuda_tier_defaults().cuda_cpasync_ca;
#else
    return false;
#endif
}

}  // namespace strata::poly
