// src/poly/qwen4_gr_up_overlap_ada.hpp - Dual-mbarrier warp-split K-loop x r_bf16 DRAM overlap
// for Qwen4 BF16-residual Gated Residual up-projection + mean + Q8_0 planes epilogue (sm_80+/sm_89 CUDA).
// Pure C++17 header (zero CUDA, OS, or heavy headers); clean inline no-op stubs on HIP/Metal/SYCL.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(STRATA_GPU_METAL) || \
    defined(STRATA_GPU_SYCL) || defined(STRATA_HIP_GFX906) || defined(STRATA_NO_GPU)

inline bool q4_gr_up_overlap_ada_enabled() noexcept { return false; }
inline void q4_gr_up_overlap_ada_override(int) noexcept {}
inline void q4_gr_up_overlap_ada_preload(int) noexcept {}
inline bool q4_gr_up_overlap_ada_try(const uint16_t*, const uint16_t*, const uint16_t*, const float*, const float*,
                                     void*, int8_t*, float*, int64_t, int, int, int, int, void*) {
    return false;
}

#else

/// True when active CUDA tier defaults enable the dual-mbarrier GR up-projection overlap kernel
/// (verified sm89-24g-linux-resident and sm89-16g-wddm-32g non-Muse non-dump), or overridden for tests.
/// Atomically rolls back to false under STRATA_CUDA_AUTOTUNE=0.
bool q4_gr_up_overlap_ada_enabled() noexcept;

/// Test override: -1 = active CUDA tier default, 0 = force OFF, 1 = force ON.
void q4_gr_up_overlap_ada_override(int mode) noexcept;

/// Opts into 49,184 B dynamic SMEM (2 CTAs/SM on Ada 100 KiB SMEM) and preloads cubin attributes
/// for all 3 MIXED_MODE instantiations once per device before first launch or CUDA Graph capture.
void q4_gr_up_overlap_ada_preload(int device) noexcept;

/// Attempts to dispatch the dual-mbarrier K-loop x r_bf16 overlap kernel (H == 4, BD == 32, K % 32 == 0).
/// Returns false cleanly (falling back to q4_gr_up_mean_tc_q8p_bf16_kernel) if disabled, unsupported,
/// unpreloaded during CUDA Graph capture, or if any alignment/shape precondition is not met.
bool q4_gr_up_overlap_ada_try(const uint16_t* lo, const uint16_t* wup, const uint16_t* r_bf16, const float* rs,
                              const float* w_norm, void* mixed, int8_t* codes, float* scales, int64_t sc_ld,
                              int n, int n_embd, int k, int mixed_mode, void* stream);

#endif

}  // namespace strata::poly
