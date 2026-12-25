// metal/src/poly/gemm_swizzle.hpp - Opt-in Apple10 Metal 4 MPP 2D Swizzle-M (GROUP_M=8)
// dense GEMM acceleration (STRATA_METAL_GEMM_SWIZZLE=1, default OFF).
#pragma once

#include "strata/gpu/metal.hpp"
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly::metal_detail {

enum class GemmSwizzleTile : int { Auto = 0, Tile64x64Sg2 = 1, Tile128x64Sg4 = 2 };
enum class GemmSwizzlePrec : int { F16 = 0, F16_BF16 = 1, BF16 = 2 };

struct GemmSwizzleChoice {
    int tm = 64;
    int tn = 64;
    int sg = 2;
    int group_m = 8;
};

/// Pure env/override flag state for STRATA_METAL_GEMM_SWIZZLE (default false).
bool metal_gemm_swizzle_flag_on() noexcept;

/// True when opt-in 2D Swizzle-M Metal 4 MPP GEMM is active:
/// requires flag_on() && (is_apple10() || force_non_a10) && gpu::metal::optimize() &&
/// coop_k4() && gemm_swizzle_ready(). Compiles pipelines lazily only once enabled.
bool metal_gemm_swizzle_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GEMM_SWIZZLE (-1 = env default, 0 = off, 1 = on).
void metal_gemm_swizzle_set_override(int mode, bool force_non_a10 = false) noexcept;

/// Test-only runtime tile override (Auto = heuristic selector).
void metal_gemm_swizzle_set_tile_override(GemmSwizzleTile tile) noexcept;

/// Read-only MSL source for poly_gemm_swiz (gemm_swizzle.metal), for compile checks and parity tests.
const std::string& gemm_swizzle_source();

/// Closed-form tile selector for Swizzle-M MPP GEMM (group_m is always 8; honors tile override).
GemmSwizzleChoice pick_gemm_swizzle_tile(int m, int n, int k, int gpu_cores, bool is_i8 = false) noexcept;

/// Dispatch Swizzle-M FP16/BF16 dense GEMM (Y[m,n] = A[m,k] * B[n,k]^T).
/// Returns false without queueing work when disabled, ineligible, or failed closed.
bool try_dispatch_gemm_swizzle(const void* a, const void* b, float* y,
                               int m, int n, int k, GemmSwizzlePrec prec,
                               void* stream,
                               const gpu::metal::Access modes[3],
                               const size_t sizes[3]);

/// Dispatch Swizzle-M per-row INT8 dense GEMM (Y[m,n] = (X_i8 * Xs) * (W_i8 * Ws)^T).
/// Returns false without queueing work when disabled, ineligible, or failed closed.
bool try_dispatch_gemm_i8_row_swizzle(const void* x_i8, const void* w_i8,
                                      const void* xs, const void* ws, float* y,
                                      int m, int n, int k, void* stream,
                                      const gpu::metal::Access modes[5],
                                      const size_t sizes[5]);

}  // namespace strata::poly::metal_detail
