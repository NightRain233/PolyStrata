// src/poly/muse_nvfp4_d128_sm120.hpp - Blackwell sm_120a native mxf4nvf4 2-term FP4 QK +
// FP16-acc PV prefill for Muse-Glimmer NVFP4-G16 D=128 (G=16, kKeys=64, 51,200 B dynamic SMEM).
// Pure C++17 header (zero CUDA, OS, or heavy headers).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::muse_nvfp4_d128_sm120 {

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_HIP_GFX906) || \
    defined(STRATA_NO_GPU) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

inline bool fattn_2seg_enabled() noexcept { return false; }

inline bool try_fattn_2seg(const float*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*,
                           int64_t, int64_t, int, float*, size_t, float*, int, int, int, float,
                           void*, int* = nullptr) {
    return false;
}

#else

/// True when the sm_120a mxf4nvf4 2-term QK prefill path is enabled via active CUDA tier defaults
/// with STRATA_CUDA_AUTOTUNE enabled.
bool fattn_2seg_enabled() noexcept;

/// Attempts to launch the sm_120a mxf4nvf4 2-term FP4 QK + FP16-acc PV prefill kernel for causal
/// D=128 G=16 attention over 1-segment or 2-segment NVFP4-G16 KV with adaptive Split-K.
/// Returns false cleanly (fallback to legacy static-SMEM fattn_nvfp4_d128_2seg_kernel) when disabled,
/// unsupported, during cold stream capture, or on any precondition mismatch.
/// When returning true and `out_sk != nullptr`, writes the chosen split factor (`> 1` means the
/// caller must launch `join_nvfp4_d128_kernel` on `score`).
bool try_fattn_2seg(const float* q, const uint8_t* pfx_k, const uint8_t* pfx_v,
                    const uint8_t* sfx_k, const uint8_t* sfx_v,
                    int64_t pfx_len, int64_t pos, int rows,
                    float* score, size_t score_floats, float* out,
                    int dim, int n_head, int kv_heads, float scale,
                    void* stream, int* out_sk = nullptr);

#endif

}  // namespace strata::poly::muse_nvfp4_d128_sm120
