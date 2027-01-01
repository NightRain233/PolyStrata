// src/poly/qwen4_qsa_pair_f16pv_sm120.hpp - Blackwell sm_120a native mxf4nvf4 2-Term FP4 QK +
// FP16-acc PV paired NVFP4 QSA prompt attention (G == 8, HD == 256, 3 CTAs/SM, 25,152 B SMEM,
// 0 __syncthreads() in main loop, 0 B extra VRAM, CUDA Graph capture safe).
// Pure C++17 header (zero CUDA, OS, or heavy headers).
#pragma once

#include "qwen4_qsa_pair_f16pv.hpp"

namespace strata::poly {

#if defined(STRATA_NO_GPU) || defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || \
    defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

inline bool q4_qsa_pair_f16pv_sm120_enabled() noexcept { return false; }
inline void q4_qsa_pair_f16pv_sm120_set_override(int) noexcept {}
inline bool q4_qsa_pair_f16pv_sm120_ready(void* = nullptr) noexcept { return false; }
inline void q4_qsa_pair_f16pv_sm120_preload(void* = nullptr) noexcept {}
inline bool q4_qsa_pair_f16pv_sm120_try_launch(const QsaPairNvfp4F16PvArgs&, bool, int, void*) { return false; }

#else

/// True when the sm_120a mxf4nvf4 2-term QK paired NVFP4 QSA path is active (via test override
/// or whitelisted active CUDA tier defaults with STRATA_CUDA_AUTOTUNE enabled).
bool q4_qsa_pair_f16pv_sm120_enabled() noexcept;

/// Test-only override: -1 = follow tier defaults + autotune, 0 = force off (fallback to FP16 QK
/// pair_f16pv), 1 = force on. No environment variable is read.
void q4_qsa_pair_f16pv_sm120_set_override(int mode) noexcept;

/// True when q4_qsa_pair_f16pv_sm120_enabled() is true AND the current CUDA device/stream can
/// launch the sm_120a mxf4nvf4 cubins (capture-safe: fails closed during cold capture without
/// poisoning readiness state).
bool q4_qsa_pair_f16pv_sm120_ready(void* stream = nullptr) noexcept;

/// Preloads all 4 <GATE, HAS_PFX> cubins and sets shared-memory carveout on the current device
/// outside capture so CUDA_MODULE_LOADING=LAZY never stalls the first prefill or fails capture.
/// Safe no-op on unsupported devices.
void q4_qsa_pair_f16pv_sm120_preload(void* stream = nullptr) noexcept;

/// Tries to launch prompt_attn_pair_nvfp4_f16pv_sm120_kernel<GATE, HAS_PFX>.
/// Returns false cleanly (fallback to prompt_attn_pair_nvfp4_f16pv_kernel) when disabled,
/// unsupported, during cold graph capture, or on any precondition mismatch.
bool q4_qsa_pair_f16pv_sm120_try_launch(const QsaPairNvfp4F16PvArgs& a, bool has_pfx, int dev, void* stream);

#endif

}  // namespace strata::poly
