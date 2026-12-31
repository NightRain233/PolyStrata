// src/poly/qwen4_qsa_score_f16acc_ada.hpp - CUDA Ada (sm_89) FP16-acc QSA prompt scorer
// (QT=64, 512 threads, 32 KiB XOR-swizzled SMEM, ldmatrix.x4, full-rate 311 TF/s mma.m16n8k16.f16,
// overflow/underflow-safe query prescaling, 1-wave exact-fit grid, 0 B extra VRAM, CUDA Graph safe).
//
// Zero new env switches: controlled by hardware-tier whitelist (cuda_qsa_bscores_f16acc on verified
// sm89-24g-linux-resident and sm89-16g-wddm-32g), STRATA_QSA_SELECT_V2 (mode 1/3), and
// STRATA_CUDA_AUTOTUNE=0 atomic rollback. Clean inline no-op stubs on Metal/SYCL/HIP.
#pragma once

#include <cstdint>

namespace strata::poly {

#if defined(STRATA_NO_GPU) || defined(STRATA_POLY_NO_SM80_CUDA) || \
    defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

inline bool q4_qsa_score_f16acc_ada_enabled() noexcept { return false; }
inline bool q4_qsa_score_f16acc_ada_ready(void* = nullptr) noexcept { return false; }
inline void q4_qsa_score_f16acc_ada_override(int) noexcept {}
inline void q4_qsa_score_f16acc_ada_preload() noexcept {}

inline bool q4_qsa_score_f16acc_ada_try(const float*, const float*, const float*, int,
                                        float*, int, int, int, int, int,
                                        int64_t, int, void*, const long long* = nullptr) noexcept {
    return false;
}

#else

/// True when the Ada FP16-acc QSA prompt scorer is active (via test override or whitelisted
/// active CUDA tier defaults with STRATA_CUDA_AUTOTUNE enabled).
bool q4_qsa_score_f16acc_ada_enabled() noexcept;

/// True when q4_qsa_score_f16acc_ada_enabled() is true AND the current CUDA device/stream can
/// actually launch the SM80+ FP16-acc kernels (capture-safe: fails closed during cold capture
/// without poisoning readiness).
bool q4_qsa_score_f16acc_ada_ready(void* stream = nullptr) noexcept;

/// Test-only override: -1 = default/tier-auto, 0 = force off (fall back to V3-LDM / BF16), 1 = force on.
/// No environment variable is read.
void q4_qsa_score_f16acc_ada_override(int mode) noexcept;

/// Preloads both single-segment and 2-segment CoW cubins on the current device so
/// CUDA_MODULE_LOADING=LAZY never stalls the first prefill prompt. Safe no-op if unsupported.
void q4_qsa_score_f16acc_ada_preload() noexcept;

/// Tries to launch the SM80+/Ada FP16-acc QSA prompt scorer directly over FP32 idx_pool (single-seg
/// or 2-segment KV CoW), requiring 0 B extra VRAM and remaining 100% CUDA Graph capture safe.
/// Preserves the exact causal -INF tail and stride-padding contract of block_scores_bf16_kernel.
/// Returns false cleanly (never throws) if disabled, unsupported, or on any precondition mismatch.
bool q4_qsa_score_f16acc_ada_try(const float* idx_q, const float* idx_pool,
                                 const float* pfx_pool, int pfx_blocks,
                                 float* score, int score_stride,
                                 int max_blocks, int idx_heads, int idx_dim, int idx_block,
                                 int64_t pos, int rows, void* stream, const long long* at = nullptr) noexcept;

#endif

}  // namespace strata::poly
