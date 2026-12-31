// src/poly/cuda_qwen4_preload.hpp - Selective startup CUDA_MODULE_LOADING=LAZY cubin preloader for Qwen4.
// Pure C++17 header: zero CUDA/HIP/Metal/SYCL headers and zero heavy STL headers.
#pragma once

#include "cuda_hw_topo.hpp"

#include <atomic>
#include <cstdint>

namespace strata::poly {

namespace detail {
inline std::atomic<int>& cuda_qwen4_lazy_preload_override_ref() noexcept {
    static std::atomic<int> ov{-1};  // -1 = tier default, 0 = off, 1 = on
    return ov;
}
}  // namespace detail

/// Test-only runtime override for selective Qwen4 CUDA LAZY cubin preloading
/// (-1 = tier default, 0 = off, 1 = on).
inline void cuda_qwen4_lazy_preload_override(int mode) noexcept {
    detail::cuda_qwen4_lazy_preload_override_ref().store(mode, std::memory_order_release);
}

/// Pure policy resolver: explicit test override wins; otherwise requires both autotune_on and tier_default.
constexpr bool resolve_cuda_qwen4_lazy_preload_enabled(int test_override, bool autotune_on,
                                                       bool tier_default) noexcept {
    if (test_override >= 0) return test_override != 0;
    return autotune_on && tier_default;
}

/// Runtime gate for selective startup CUDA_MODULE_LOADING=LAZY cubin preloading
/// (strictly OFF when STRATA_CUDA_AUTOTUNE=0 and strictly OFF on non-whitelisted tiers, Metal, SYCL, HIP, and NO_GPU).
inline bool cuda_qwen4_lazy_preload_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && \
    !defined(STRATA_NO_GPU)
    const int ov = detail::cuda_qwen4_lazy_preload_override_ref().load(std::memory_order_acquire);
    return resolve_cuda_qwen4_lazy_preload_enabled(
        ov, cuda_detail::cuda_autotune_enabled(),
        cuda_detail::active_cuda_tier_defaults().cuda_qwen4_lazy_preload);
#else
    return false;
#endif
}

/// Preload active Qwen4 hot CUDA .cu cubins once per device at the end of Qwen4::on_loaded()
/// (after VRAM expert sizing and post-cache admissions, so zero VRAM experts are evicted).
/// No-op on Metal, SYCL, HIP, NO_GPU, non-whitelisted tiers, and when STRATA_CUDA_AUTOTUNE=0.
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_NO_GPU)
inline void preload_qwen4_hot_cuda_modules(int, void* = nullptr, void* = nullptr) noexcept {}
#else
void preload_qwen4_hot_cuda_modules(int device, void* stream = nullptr, void* blas = nullptr) noexcept;
#endif

}  // namespace strata::poly
