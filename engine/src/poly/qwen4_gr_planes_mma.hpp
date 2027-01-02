// src/poly/qwen4_gr_planes_mma.hpp - Opt-in CUDA SM80+ q8_planes INT8 Tensor Core Gated Residual (HC/GR) kernels
// for Qwen4 (STRATA_POLY_CUDA_GR_PLANES_MMA=1, default OFF).
//
// Operates directly on zero-extra-VRAM in-place repacked q8_planes weights (prefill_q8::kTypeQ8Planes):
//   - Down (+inject) projection: cp.async 16B + ldmatrix.x4 + mma.sync.m16n8k32.s8 split-K across R=1..64
//     (and chunked for prefill R > 64), followed by deterministic reduce + SiLU(/hc) + optional Q8_1 quant.
//   - Up + sigmoid gate + stream mean + inline Q8_1 quant: 32 output rows/CTA, 8 warps (2 row-halves x 4 streams)
//     fusing inline warp Q8_1 quantization of mixed directly into mixed_xq with zero trailing quant launch.
//
// Clean inline stubs on non-CUDA backends (HIP, Metal, SYCL).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// True iff q4_gr_planes_down_silu_q8 / q4_gr_planes_up_gate_mean_q8 should handle `n` rows.
/// For decode/verify (`1 <= n <= cap`, e.g. <= 64), during CUDA Graph recording, or when DenseTc
/// does not support the pair, run the fused q8_planes GR MMA path directly.
/// For eager multi-chunk prefill (`n > cap`) when DenseTc supports both kTypeQ8Planes projections,
/// hand off to DenseTc prefill_q8::gemm_segmented so GR weights are read once instead of ceil(n / cap) times.
inline constexpr bool q4_gr_planes_mma_use_for_rows(int n, int cap, bool recording, bool dense_tc_ok) noexcept {
    return n >= 1 && cap > 0 && (n <= cap || recording || !dense_tc_ok);
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || \
    defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_POLY_NO_SM80_CUDA)

inline bool q4_gr_planes_mma_enabled() noexcept { return false; }
inline void q4_gr_planes_mma_override(int) noexcept {}
inline bool q4_gr_planes_mma_supported(int) noexcept { return false; }
inline bool q4_gr_planes_mma_warmup(int) { return false; }

inline bool q4_gr_planes_down_silu_q8(const void*, const void*, float*, void*, float*,
                                      float*, size_t, int, int, int, bool, int, void*) {
    return false;
}

inline bool q4_gr_planes_up_gate_mean_q8(const void*, const void*, const float*,
                                         float*, void*, int, int, int, int, void*) {
    return false;
}

inline uint64_t q4_gr_down_2row_launch_count_for_test() noexcept { return 0; }
inline size_t q4_gr_down_2row_max_local_bytes_for_test() noexcept { return 0; }

#else

/// Returns true iff STRATA_POLY_CUDA_GR_PLANES_MMA=1 is set in the environment (default OFF),
/// unless overridden by q4_gr_planes_mma_override().
bool q4_gr_planes_mma_enabled() noexcept;

/// Test override for STRATA_POLY_CUDA_GR_PLANES_MMA: -1 = read env, 0 = force OFF, 1 = force ON.
void q4_gr_planes_mma_override(int mode) noexcept;

/// Returns true iff CUDA device `dev` (or active device if dev < 0) is SM80+ and the binary contains
/// SM80+ device code for the q8_planes GR MMA kernels (cached per device).
bool q4_gr_planes_mma_supported(int dev) noexcept;

/// Pre-configures dynamic shared memory attributes once per device for all dynamic-SMEM kernels.
/// Must be called on an idle device before any CUDA Graph capture.
/// Returns true iff all dynamic-SMEM tiers opt in cleanly on `dev`.
bool q4_gr_planes_mma_warmup(int dev);

/// q8_planes INT8 Tensor Core GR down(+inject) projection + SiLU(/hc) + optional Q8_1 quantization:
///   - w_planes: q8_planes [n_out, hc_dim] where n_out = has_inject ? (hc_lr + hc) : hc_lr
///   - xn_xq: Q8_1 quantized normalized streams [rows, hc_dim / 32] (16B aligned)
///   - lo: FP32 output [rows, hc_lr] = silu(down / hc)
///   - lo_xq: optional Q8_1 output [rows, hc_lr / 32] (may be nullptr)
///   - inject: optional FP32 inject output [rows, hc] (written when has_inject && inject != nullptr)
///   - scratch: FP32 split-K workspace of `scratch_floats` elements
/// Supports hc == 4, hc_lr == 256, hc_dim multiple of 128 (e.g. 8192), and any rows >= 1 (chunks > 64).
/// Returns true if launched, false if preconditions are not met (no kernels launched).
bool q4_gr_planes_down_silu_q8(const void* w_planes, const void* xn_xq, float* lo, void* lo_xq,
                               float* inject, float* scratch, size_t scratch_floats,
                               int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream);

/// q8_planes INT8 Tensor Core GR up projection + sigmoid gate + stream mean + optional inline Q8_1 quant:
///   - w_planes: q8_planes [hc * n_embd, hc_lr]
///   - lo_xq: Q8_1 quantized lo [rows, hc_lr / 32] (16B aligned)
///   - xn: FP32 normalized streams [rows, hc, n_embd]
///   - mixed: FP32 output [rows, n_embd] = (1 / hc) * sum_c xn[t, c, d] * sigmoid(gate[t, c, d])
///   - mixed_xq: optional Q8_1 output [rows, n_embd / 32] (fused inline when non-null)
/// Supports hc == 4, hc_lr == 256, n_embd multiple of 32 (e.g. 2048), and any rows >= 1.
/// Returns true if launched, false if preconditions are not met (no kernels launched).
bool q4_gr_planes_up_gate_mean_q8(const void* w_planes, const void* lo_xq, const float* xn,
                                  float* mixed, void* mixed_xq,
                                  int n_embd, int hc, int hc_lr, int rows, void* stream);

/// Test-only counter of gr_down_2row_130cta_q8_kernel launches.
uint64_t q4_gr_down_2row_launch_count_for_test() noexcept;

/// Test-only max localSizeBytes across gr_down_2row_130cta_q8_kernel<1..4> instantiations.
size_t q4_gr_down_2row_max_local_bytes_for_test() noexcept;

#endif

}  // namespace strata::poly
