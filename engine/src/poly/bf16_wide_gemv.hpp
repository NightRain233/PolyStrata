// src/poly/bf16_wide_gemv.hpp - Opt-in wide BF16 multi-row GEMV (1 <= rows <= 64) for CUDA Graphs.
// Default OFF (set STRATA_POLY_CUDA_BF16_WIDE_GEMV=1 on CUDA to enable; always false on HIP/Metal/SYCL).
#pragma once

#include <cstdint>

namespace strata::poly {

inline constexpr int kBf16WideGemvMaxRows = 64;

/// True when a single (n_out2 == 0) or paired (n_out2 > 0) BF16 GEMV fits the wide vec8/4out CUDA kernels.
inline bool cuda_bf16_wide_gemv_fit(const void* w1, const void* w2, const float* x,
                                    int n_in, int n_out1, int n_out2, int rows) noexcept {
    if (rows < 1 || rows > kBf16WideGemvMaxRows || n_in < 256 || n_in > 2048 || (n_in & 7) != 0) return false;
    if (n_out1 < 0 || n_out2 < 0 || (n_out1 + n_out2) <= 0 || !x) return false;
    if ((n_out1 > 0 && !w1) || (n_out2 > 0 && !w2)) return false;
    const std::uintptr_t bits =
        (n_out1 > 0 ? reinterpret_cast<std::uintptr_t>(w1) : std::uintptr_t(0)) |
        (n_out2 > 0 ? reinterpret_cast<std::uintptr_t>(w2) : std::uintptr_t(0)) |
        reinterpret_cast<std::uintptr_t>(x);
    return (bits & std::uintptr_t(15)) == 0;
}

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
inline bool cuda_bf16_wide_gemv_enabled() noexcept { return false; }
inline void cuda_bf16_wide_gemv_override(int) noexcept {}
inline bool cuda_fuse_sh_gate_wide_enabled() noexcept { return false; }
inline void cuda_fuse_sh_gate_wide_override(int) noexcept {}
#else
/// True when STRATA_POLY_CUDA_BF16_WIDE_GEMV=1 on CUDA (default OFF; always false on HIP/Metal/SYCL).
bool cuda_bf16_wide_gemv_enabled() noexcept;

/// Test override: -1 = read env, 0 = force OFF, 1 = force ON (no-op on HIP/Metal/SYCL).
void cuda_bf16_wide_gemv_override(int mode) noexcept;

/// True when STRATA_POLY_CUDA_FUSE_SH_GATE_WIDE=1 on CUDA (default OFF; always false on HIP/Metal/SYCL).
bool cuda_fuse_sh_gate_wide_enabled() noexcept;

/// Test override: -1 = read env, 0 = force OFF, 1 = force ON (no-op on HIP/Metal/SYCL).
void cuda_fuse_sh_gate_wide_override(int mode) noexcept;
#endif

}  // namespace strata::poly
