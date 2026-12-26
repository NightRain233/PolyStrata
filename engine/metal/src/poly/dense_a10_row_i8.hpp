// metal/src/poly/dense_a10_row_i8.hpp - Opt-in Apple10 Ultra Metal 4 Row-INT8
// dense decode GEMM (rows in [24, 128], TileQ8_0_K8, PersistentWCache fmt_tag=1).
//
// Callers must invoke outside gpu::metal::ParallelScope (metal.hpp does not expose an
// in_parallel_scope() query, and each call rewrites the shared x_i8/x_s activation scratch).
// Single-stream only: the shared x_i8/x_s scratch is not isolated per stream, matching
// DenseA10B32Scratch, so concurrent calls across multiple streams are unsupported.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Opt-in gate (STRATA_METAL_DENSE_A10_ROW_I8, default 0). Returns true only when enabled AND
/// running on verified Apple10 Ultra (is_apple10_ultra_96g_tier: gpu_gen == 17, >= 48 GPU cores,
/// >= 96 GiB RAM) with Metal4Mpp, optimize(), PersistentWCache enabled, COOP_K4 layout, and the
/// base 4 pipelines ready (plus optional 32x32_tk128_k2 for rows > 32 && sum_no > 2048, falling
/// back to 32x16_tk128_k4 if unavailable).
/// When disabled or on unsupported tiers: allocates 0 bytes of scratch and compiles 0 pipelines.
bool metal_dense_a10_row_i8_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_DENSE_A10_ROW_I8 (-1 = env default, 0 = off, 1 = on).
void metal_dense_a10_row_i8_set_override(int v) noexcept;

/// Compile dense_a10_row_i8 Metal 4 pipelines (4 required + optional 32x32_tk128_k2) and
/// pre-allocate the ~1 MiB activation scratch buffer once on Apple10 Ultra when enabled.
/// Immediate no-op when disabled or unsupported.
void warm_dense_a10_row_i8_pipelines();

/// Eligibility check for single-matrix TileQ8_0_K8 Row-INT8 dense decode GEMM (rows in [24, 128]).
bool metal_dense_a10_row_i8_fits(int type, const void* w, int ni, int no, int rows) noexcept;

/// Eligibility check for multi-matrix single-dispatch TileQ8_0_K8 Row-INT8 dense decode GEMM (count = 1..8).
/// Requires ni >= 512 (% 256 == 0) and sum_no >= 1024 when rows <= 64, sum_no >= 512 when rows > 64.
bool metal_dense_a10_row_i8_many_fits(int type, const void* const* ws, int ni, const int* n_outs,
                                      int count, int rows) noexcept;

/// Single-matrix Row-INT8 GEMM over FP32 (x_is_half=false) or FP16 (x_is_half=true) x[rows, ni] -> FP32 y[rows, no].
/// Returns false cleanly (without mutating cache or leaking allocations) during stream capture or if ineligible.
bool metal_dense_a10_row_i8_mul(int type, const void* w, const void* x, bool x_is_half,
                                float* y, int ni, int no, int rows, void* stream);

/// Multi-matrix single-dispatch Row-INT8 GEMM (count = 1..8) over shared FP32 or FP16 x.
/// Reuses PersistentWCache (fmt_tag=1, DenseI8Mode::Row); rolls back any newly allocated entries on failure.
bool metal_dense_a10_row_i8_mul_many(int type, const void* const* ws, const void* x, bool x_is_half,
                                     float* const* ys, const int* n_outs, int count,
                                     int ni, int rows, void* stream);

namespace metal_detail {

/// Read MSL source for dense_a10_row_i8.metal (for compile-checks and parity tests).
const std::string& dense_a10_row_i8_source();

/// Bytes currently allocated in DenseA10RowI8Scratch (guaranteed 0 when OFF or on unsupported tiers).
size_t dense_a10_row_i8_scratch_allocated_bytes() noexcept;

/// Pure env/override flag state for STRATA_METAL_DENSE_A10_ROW_I8 (for policy tests on all Macs).
bool dense_a10_row_i8_flag_on() noexcept;

/// True iff row_i8 pipeline compilation has been triggered (guaranteed false when OFF or unsupported).
bool dense_a10_row_i8_pipelines_probed() noexcept;

/// Shape-split tile routing predicate: true selects 32x32_tk128_k2 (when available), false selects 32x16_tk128_k4.
bool dense_a10_row_i8_select_32x32(int rows, uint64_t sum_no) noexcept;

/// Tile-N (16 or 32) dispatched by the most recent successful metal_dense_a10_row_i8_mul_many call (0 if none).
int dense_a10_row_i8_last_tile_n() noexcept;

}  // namespace metal_detail
}  // namespace strata::poly
