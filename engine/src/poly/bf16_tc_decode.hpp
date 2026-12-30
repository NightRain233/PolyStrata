// src/poly/bf16_tc_decode.hpp - Opt-in (STRATA_POLY_CUDA_BF16_TC_DECODE=1) SM80+ BF16 Tensor Core
// decode GEMM (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32) for wide BF16 dense projections
// (n_out1 + n_out2 >= 1024, rows = 8..64).
//
// Design:
//  - Single-pass over weights for rows <= 64 with warp-split-K shared-memory reduction (zero atomics,
//    zero extra VRAM/scratch, static SMEM <= 27 KiB -> 100% CUDA Graph capture safe).
//  - Strictly rejects narrow projections (n_out1 + n_out2 < 1024) where 16-row TC tiles under-fill
//    high-SM-count GPUs and vectorized GEMV is faster.
//  - Unconditionally disabled (inline false stubs) on HIP, Metal, and SYCL, and runtime-gated to
//    CUDA SM80+ (returns false on pre-SM80 CUDA or when compiled without SM80+ PTX/SASS).
#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>

namespace strata::poly {

inline constexpr int kBf16TcDecodeMaxRows = 64;
inline constexpr int kBf16TcDecodeMinRows = 8;
inline constexpr int kBf16TcDecodeMinOutSum = 1024;

inline constexpr int kBf16TcR128MaxRows = 128;
inline constexpr int kBf16TcR128MinRows = 8;
inline constexpr int kBf16TcR128MinK = 128;
inline constexpr int kBf16TcR128NarrowMinRows = 32;
inline constexpr int kBf16TcR128NarrowMinOutSum = 16;
/// Caller-owned per-stream FP32 Split-K scratch size (4 MiB: SPLIT_K <= 8, rows <= 128, n_out1 + n_out2 <= 1024).
inline constexpr size_t kBf16TcR128ScratchFloats = size_t(8) * 128u * 1024u;

/// Parses STRATA_POLY_CUDA_BF16_TC_DECODE: active iff the string is exact "1".
constexpr bool parse_cuda_bf16_tc_decode_env(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

/// Parses STRATA_POLY_CUDA_BF16_TC_R128: active iff the string is exact "1".
constexpr bool parse_cuda_bf16_tc_r128_env(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

/// Shape, nullability, and 16-byte alignment check for single or paired wide BF16 TC decode.
inline bool cuda_bf16_tc_decode_fit(const void* w1, const void* w2, const float* x,
                                    int n_in, int n_out1, int n_out2, int rows) noexcept {
    if (rows < kBf16TcDecodeMinRows || rows > kBf16TcDecodeMaxRows) return false;
    if (n_in < 512 || (n_in & 63) != 0) return false;
    if (n_out1 < 0 || n_out2 < 0) return false;
    if (n_out1 > INT_MAX - 15 || n_out2 > INT_MAX - 15) return false;
    if (static_cast<int64_t>(n_out1) + static_cast<int64_t>(n_out2) < kBf16TcDecodeMinOutSum) return false;
    const int64_t b1 = (static_cast<int64_t>(n_out1) + 15) >> 4;
    const int64_t b2 = (static_cast<int64_t>(n_out2) + 15) >> 4;
    if (b1 + b2 > INT_MAX) return false;
    if ((n_out1 > 0 && b1 * 16 > INT_MAX) || (n_out2 > 0 && b2 * 16 > INT_MAX)) return false;
    if ((n_out1 > 0 && w1 == nullptr) || (n_out2 > 0 && w2 == nullptr) || x == nullptr) return false;
    const uintptr_t bits = reinterpret_cast<uintptr_t>(w1) |
                           reinterpret_cast<uintptr_t>(w2) |
                           reinterpret_cast<uintptr_t>(x);
    return (bits & 15u) == 0u;
}

/// Shape, nullability, and 16-byte alignment check for opt-in R<=128/256 + deterministic Split-K BF16 TC decode
/// (covers both wide n_out1+n_out2 >= 1024 at rows=8..max_rows and narrow n_out1+n_out2 >= 16 at
/// rows=narrow_min_rows..max_rows; `max_rows` is clamped to [kBf16TcR128MinRows, 256]).
inline bool cuda_bf16_tc_r128_fit(const void* w1, const void* w2, const float* x,
                                  int n_in, int n_out1, int n_out2, int rows,
                                  int max_rows = kBf16TcR128MaxRows,
                                  int narrow_min_rows = kBf16TcR128NarrowMinRows) noexcept {
    const int eff_max_rows =
        max_rows < kBf16TcR128MinRows ? kBf16TcR128MinRows : (max_rows > 256 ? 256 : max_rows);
    const int eff_narrow_min =
        narrow_min_rows < kBf16TcR128MinRows ? kBf16TcR128MinRows : narrow_min_rows;
    if (rows < kBf16TcR128MinRows || rows > eff_max_rows) return false;
    if (n_in < kBf16TcR128MinK || (n_in & 63) != 0) return false;
    if (n_out1 < 0 || n_out2 < 0) return false;
    if (n_out1 > INT_MAX - 15 || n_out2 > INT_MAX - 15) return false;
    const int64_t out_sum = static_cast<int64_t>(n_out1) + static_cast<int64_t>(n_out2);
    if (out_sum < kBf16TcDecodeMinOutSum &&
        !(rows >= eff_narrow_min && out_sum >= kBf16TcR128NarrowMinOutSum)) {
        return false;
    }
    const int64_t b1 = (static_cast<int64_t>(n_out1) + 15) >> 4;
    const int64_t b2 = (static_cast<int64_t>(n_out2) + 15) >> 4;
    if (b1 + b2 > INT_MAX) return false;
    if ((n_out1 > 0 && b1 * 16 > INT_MAX) || (n_out2 > 0 && b2 * 16 > INT_MAX)) return false;
    if ((n_out1 > 0 && w1 == nullptr) || (n_out2 > 0 && w2 == nullptr) || x == nullptr) return false;
    const uintptr_t bits = reinterpret_cast<uintptr_t>(w1) |
                           reinterpret_cast<uintptr_t>(w2) |
                           reinterpret_cast<uintptr_t>(x);
    return (bits & 15u) == 0u;
}

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(STRATA_POLY_NO_SM80_CUDA)

inline bool cuda_bf16_tc_decode_enabled() noexcept { return false; }

inline void cuda_bf16_tc_decode_override(int mode) noexcept { (void) mode; }

inline void cuda_bf16_tc_decode_warm() noexcept {}

inline bool try_cuda_bf16_tc_decode(const uint16_t* w1, const uint16_t* w2, const float* x,
                                    float* y1, float* y2, int n_in, int n_out1, int n_out2,
                                    int rows, void* stream) noexcept {
    (void) w1;
    (void) w2;
    (void) x;
    (void) y1;
    (void) y2;
    (void) n_in;
    (void) n_out1;
    (void) n_out2;
    (void) rows;
    (void) stream;
    return false;
}

inline bool cuda_bf16_tc_r128_enabled() noexcept { return false; }

inline void cuda_bf16_tc_r128_override(int mode) noexcept { (void) mode; }

inline void cuda_bf16_tc_r128_warm() noexcept {}

inline bool try_cuda_bf16_tc_decode_r128(const uint16_t* w1, const uint16_t* w2, const float* x,
                                         float* y1, float* y2, int n_in, int n_out1, int n_out2,
                                         int rows, void* stream,
                                         float* splitk_scratch = nullptr,
                                         size_t splitk_scratch_floats = 0,
                                         int max_rows = kBf16TcR128MaxRows,
                                         int narrow_min_rows = kBf16TcR128NarrowMinRows) noexcept {
    (void) w1;
    (void) w2;
    (void) x;
    (void) y1;
    (void) y2;
    (void) n_in;
    (void) n_out1;
    (void) n_out2;
    (void) rows;
    (void) stream;
    (void) splitk_scratch;
    (void) splitk_scratch_floats;
    (void) max_rows;
    (void) narrow_min_rows;
    return false;
}

#else

/// True on CUDA SM80+ when STRATA_POLY_CUDA_BF16_TC_DECODE=1 (or overridden via cuda_bf16_tc_decode_override).
bool cuda_bf16_tc_decode_enabled() noexcept;

/// Test override: -1 = read env, 0 = force OFF, 1 = force ON.
void cuda_bf16_tc_decode_override(int mode) noexcept;

/// Pre-warms SM80+ capability and cudaFuncGetAttributes caches for all kernel specializations before graph capture.
void cuda_bf16_tc_decode_warm() noexcept;

/// Launches single (n_out2 == 0) or paired (n_out1 > 0 && n_out2 > 0) wide BF16 Tensor Core decode:
///   y1[c, o] = dot(bf16(w1[o, :]), bf16(x[c, :])),  y2[c, o] = dot(bf16(w2[o, :]), bf16(x[c, :])).
/// Returns false without launching if shape/alignment do not fit or device/binary lacks SM80+.
/// Throws std::runtime_error if cudaGetLastError() reports a launch error.
bool try_cuda_bf16_tc_decode(const uint16_t* w1, const uint16_t* w2, const float* x,
                             float* y1, float* y2, int n_in, int n_out1, int n_out2,
                             int rows, void* stream);

/// True on CUDA SM80+ when STRATA_POLY_CUDA_BF16_TC_R128=1 (or overridden via cuda_bf16_tc_r128_override).
/// Strictly opt-in (default OFF when unset).
bool cuda_bf16_tc_r128_enabled() noexcept;

/// Test override for STRATA_POLY_CUDA_BF16_TC_R128: -1 = read env, 0 = force OFF, 1 = force ON.
void cuda_bf16_tc_r128_override(int mode) noexcept;

/// Pre-warms SM80+ capability and cudaFuncGetAttributes caches for all R<=128 kernel specializations before capture.
void cuda_bf16_tc_r128_warm() noexcept;

/// Launches single or paired R<=128 BF16 Tensor Core decode (with deterministic Split-K reduction on narrow outputs
/// when caller provides per-stream `splitk_scratch` with sufficient `splitk_scratch_floats`, falling back cleanly to
/// SPLIT_K=1 when `splitk_scratch == nullptr`). Zero atomicAdd, zero shared global scratch, 100% graph-capture safe.
bool try_cuda_bf16_tc_decode_r128(const uint16_t* w1, const uint16_t* w2, const float* x,
                                  float* y1, float* y2, int n_in, int n_out1, int n_out2,
                                  int rows, void* stream,
                                  float* splitk_scratch = nullptr,
                                  size_t splitk_scratch_floats = 0,
                                  int max_rows = kBf16TcR128MaxRows,
                                  int narrow_min_rows = kBf16TcR128NarrowMinRows);

#endif

}  // namespace strata::poly
