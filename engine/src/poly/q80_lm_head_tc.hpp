// src/poly/q80_lm_head_tc.hpp - Opt-in (STRATA_POLY_CUDA_Q80_WIDE_TC=1) CUDA SM80+ raw Q8_0 x Q8_1
// unmasked INT8 Tensor Core GEMM (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32) for wide decode/verify
// (ncols >= 16, zero extra VRAM, 1x-read column-major grid for L2 weight reuse across column tiles).
#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Parses STRATA_POLY_CUDA_Q80_WIDE_TC: active iff the string is exact "1".
constexpr bool parse_cuda_q80_wide_tc_env(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

/// Pure resolver honoring STRATA_CUDA_AUTOTUNE=0 atomic rollback and optional tier default.
constexpr bool resolve_cuda_q80_wide_tc_env(const char* raw, bool autotune_enabled,
                                            bool tier_default = false) noexcept {
    if (!autotune_enabled) return false;
    if (raw && *raw) return parse_cuda_q80_wide_tc_env(raw);
    return tier_default;
}

/// Shape, nullability, grid-bound, and alignment guard for raw Q8_0 x Q8_1 unmasked INT8 TC GEMM.
inline bool cuda_q80_wide_tc_fit(const void* w, const void* x_q8_1, const float* y,
                                 int n_in, int n_out, int ncols) noexcept {
    if (!w || !x_q8_1 || !y) return false;
    if (ncols < 16 || n_out < 1) return false;
    if (n_in < 128 || (n_in % 128) != 0) return false;
    if (static_cast<int64_t>(n_out) > static_cast<int64_t>(INT_MAX) - 63) return false;
    if (static_cast<int64_t>(ncols) > static_cast<int64_t>(INT_MAX) - 63) return false;
    if ((static_cast<int64_t>(n_out) + 63) / 64 > 65535) return false;
    if ((static_cast<int64_t>(ncols) + 63) / 64 > 65535) return false;
    if ((reinterpret_cast<uintptr_t>(w) & 1u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0u) return false;
    return true;
}

/// Shape, nullability, grid-bound, and alignment guard for 1-pass 64x64 indexed raw Q8_0 x Q8_1 INT8 TC GEMM.
inline bool cuda_q80_indexed_wide_tc_fit(const void* w, const int32_t* ids, const void* x_q8_1,
                                         const float* y, int n_in, int count, int cols) noexcept {
    if (!w || !ids || !x_q8_1 || !y) return false;
    if (cols <= 8 || count < 1) return false;
    if (n_in < 256 || (n_in % 256) != 0) return false;
    if (static_cast<int64_t>(count) > static_cast<int64_t>(INT_MAX) - 63) return false;
    if (static_cast<int64_t>(cols) > static_cast<int64_t>(INT_MAX) - 63) return false;
    if ((static_cast<int64_t>(count) + 63) / 64 > 65535) return false;
    if ((static_cast<int64_t>(cols) + 63) / 64 > 65535) return false;
    if ((reinterpret_cast<uintptr_t>(w) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0u) return false;
    return true;
}

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || \
    defined(STRATA_POLY_NO_SM80_CUDA)

inline bool cuda_q80_wide_tc_enabled() noexcept { return false; }

inline void cuda_q80_wide_tc_override(int mode) noexcept { (void) mode; }

inline void cuda_q80_wide_tc_warm() noexcept {}

inline bool try_cuda_q80_wide_tc(const void* w, const void* x_q8_1, float* y,
                                 int n_in, int n_out, int ncols, void* stream) noexcept {
    (void) w;
    (void) x_q8_1;
    (void) y;
    (void) n_in;
    (void) n_out;
    (void) ncols;
    (void) stream;
    return false;
}

inline bool try_cuda_q80_indexed_wide_tc(const void* w, const int32_t* ids, const void* x_q8_1,
                                         float* y, int n_in, int count, int cols, void* stream) noexcept {
    (void) w;
    (void) ids;
    (void) x_q8_1;
    (void) y;
    (void) n_in;
    (void) count;
    (void) cols;
    (void) stream;
    return false;
}

#else

/// True on CUDA SM80+ when STRATA_POLY_CUDA_Q80_WIDE_TC=1 (default OFF; forced OFF when STRATA_CUDA_AUTOTUNE=0),
/// unless overridden via cuda_q80_wide_tc_override().
bool cuda_q80_wide_tc_enabled() noexcept;

/// Test override: -1 = read env, 0 = force OFF, 1 = force ON (still checks SM80+ capability).
void cuda_q80_wide_tc_override(int mode) noexcept;

/// Pre-warms SM80+ capability and cudaFuncGetAttributes caches for all specializations before graph capture.
void cuda_q80_wide_tc_warm() noexcept;

/// Launches raw Q8_0 x Q8_1 unmasked INT8 TC GEMM:
///   y[c * n_out + o] = dot(dequant_q8_0(w[o, :]), dequant_q8_1(x_q8_1[c, :]))
/// Returns false without launching if shape/alignment do not fit or device/binary lacks SM80+.
/// Throws std::runtime_error if cudaGetLastError() reports a launch error.
bool try_cuda_q80_wide_tc(const void* w, const void* x_q8_1, float* y,
                          int n_in, int n_out, int ncols, void* stream);

/// Launches 1-pass 64x64 indexed raw Q8_0 x Q8_1 INT8 TC GEMM for curated draft heads (cols > 8, +0 B VRAM):
///   y[c * count + r] = dot(dequant_q8_0(w[ids[r], :]), dequant_q8_1(x_q8_1[c, :]))
/// Returns false without launching if disabled, shape/alignment do not fit, or device/binary lacks SM80+.
/// Throws std::runtime_error if cudaGetLastError() reports a launch error.
bool try_cuda_q80_indexed_wide_tc(const void* w, const int32_t* ids, const void* x_q8_1,
                                  float* y, int n_in, int count, int cols, void* stream);

#endif

}  // namespace strata::poly
