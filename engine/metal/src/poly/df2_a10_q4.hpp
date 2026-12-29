// metal/src/poly/df2_a10_q4.hpp - Internal Apple10 Metal 4 Planar Q4_0 DFlash2 GEMM seam.
// Separates the "poly_dflash2_a10_q4" library, pipeline compilation, and dispatchers from
// dflash2_poly.cpp while sharing dflash2_poly.cpp's Split-K scratch and A10 gate.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::metal_detail {

// Shared Split-K scratch constants & callbacks defined in dflash2_poly.cpp.
inline constexpr uint32_t kDf2A10MaxSkTiles = 256u;
inline constexpr uint32_t kDf2A10MaxSk      = 4u;
inline constexpr size_t kDf2A10PartSkBytes  = size_t(kDf2A10MaxSkTiles) * size_t(kDf2A10MaxSk) * 16ULL * 16ULL * 4ULL;
inline constexpr size_t kDf2A10ArriveBytes  = size_t(kDf2A10MaxSkTiles) * sizeof(uint32_t);

/// Pure A10 gate check from dflash2_poly.cpp (does NOT compile Q8 pipelines).
bool df2_a10_flag_is_on() noexcept;

/// Ensures per-stream Split-K scratch buffers owned by dflash2_poly.cpp's Df2A10Scratch.
bool df2_a10_ensure_sk_scratch(void* stream, void** out_part, void** out_arrive);

/// True when Apple10 Planar Q4_0 DFlash2 GEMM is enabled and ready (tier default / override).
bool df2_a10_q4_enabled_impl() noexcept;

/// Occupancy-aware routing mode for wide-M Q4_0 context/batch GEMM (0=off, 1=2*cores, 2=4*cores).
int df2_q4_occ_route_mode_impl() noexcept;

/// Single-dispatch Apple10 Planar Q4_0 GEMM for ncols in [4, 16] (1..3 fused matrices).
bool dispatch_df2_a10_q4(const void* const* w_q, const void* const* w_d, const void* x_h,
                         float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                         void* stream);

/// Single-dispatch Apple10 Wide-M Planar Q4_0 context/batch GEMM for ncols >= 17 (n_in % 128 == 0).
bool dispatch_df2_a10_q4_ctx(const void* const* w_q, const void* const* w_d, const void* x_h,
                             float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                             void* stream, int tm_override = 0);

}  // namespace strata::poly::metal_detail
