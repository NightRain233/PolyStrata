// metal/src/poly/dense_a10_b32.hpp - Opt-in Apple10 Metal 4 TM=32 (rows in [17, 64])
// TileQ8_0_K8 dense decode GEMM (sk=1, zero atomics, multi-matrix count = 1..8).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Opt-in gate (STRATA_METAL_DENSE_A10_B32, default 0). Returns true only when enabled AND running on
/// Apple10 with Metal4Mpp, COOP_K4 layout, gpu::metal::optimize(), and all 3 b32 pipelines ready.
/// When disabled or on non-Apple10: allocates 0 bytes of GPU scratch and compiles 0 pipelines.
bool metal_dense_a10_b32_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_DENSE_A10_B32 (-1 = env default, 0 = off, 1 = on).
void metal_dense_a10_b32_set_override(int v) noexcept;

/// Compile all 3 dense_a10_b32 Metal 4 pipelines and pre-allocate the 1.0 MiB FP16 scratch buffer
/// once on Apple10 when enabled, so the first call inside Metal ICB graph capture needs no allocation.
/// Zero-cost immediate return (0 pipelines, 0 bytes) when disabled or on non-Apple10.
void warm_dense_a10_b32_pipelines();

/// Eligibility check for single-matrix TileQ8_0_K8 dense_a10_b32 GEMM (type=8, rows in [17, 64]).
bool metal_dense_a10_b32_fits(int type, const void* w, int ni, int no, int rows) noexcept;

/// Eligibility check for multi-matrix single-dispatch TileQ8_0_K8 dense_a10_b32 GEMM (count = 1..8).
bool metal_dense_a10_b32_many_fits(int type, const void* const* ws, int ni, const int* n_outs,
                                   int count, int rows) noexcept;

/// Convert FP32 x[rows, ni] -> internal 1.0 MiB FP16 scratch (clamped to [-65504, 65504]) and return device half*.
/// Returns nullptr if disabled, invalid args, out of scratch bounds, or stream is capturing with unallocated scratch.
void* metal_dense_a10_b32_to_half(const float* x, int ni, int rows, void* stream);

/// Single-matrix TileQ8_0_K8 TM=32 GEMM over FP16 x_h[rows, ni] -> FP32 y[rows, no].
bool metal_dense_a10_b32_mul_f16(int type, const void* w, const void* x_h, float* y,
                                 int ni, int no, int rows, void* stream);

/// Multi-matrix single-dispatch TileQ8_0_K8 TM=32 GEMM (count = 1..8) over shared FP16 x_h.
/// Selects poly_a10_b32_pipe_q8_k8_16_k8 for sum_no < 4096 and poly_a10_b32_q8_k8_32_k4 for sum_no >= 4096.
bool metal_dense_a10_b32_mul_many_f16(int type, const void* const* ws, const void* x_h,
                                      float* const* ys, const int* n_outs, int count,
                                      int ni, int rows, void* stream);

namespace metal_detail {

/// Read MSL source for dense_a10_b32.metal (for compile-checks and parity tests).
const std::string& dense_a10_b32_source();

/// Bytes currently allocated in DenseA10B32Scratch (guaranteed 0 when OFF or on non-Apple10).
size_t dense_a10_b32_scratch_allocated_bytes() noexcept;

/// Pure env/override flag state for STRATA_METAL_DENSE_A10_B32 (for policy tests on all Macs).
bool dense_a10_b32_flag_on() noexcept;

/// True iff b32 pipeline compilation has been triggered (guaranteed false when OFF or on non-Apple10).
bool dense_a10_b32_pipelines_probed() noexcept;

}  // namespace metal_detail
}  // namespace strata::poly
