// metal/src/poly/df2_a10_q4.hpp - Opt-in Apple10 Metal 4 pipelined planar Q4_0 body GEMM
// (STRATA_METAL_DF2_Q4_MPP, default OFF) and contiguous TileQ4_0_N16 private draft LM head
// (STRATA_METAL_DF2_HEAD_Q4_N16, default OFF) in separate Metal 4 library "poly_dflash2_a10_q4".
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

// ---- Component 1: STRATA_METAL_DF2_Q4_MPP (default OFF) ----

/// Test override: -1 = env (default OFF), 0 = force off, 1 = force on.
void metal_df2_q4_mpp_set_override(int mode) noexcept;

/// True when STRATA_METAL_DF2_Q4_MPP=1 on Apple10 Metal 4 + optimize + COOP_K4 and pipelines compiled.
bool metal_df2_q4_mpp_enabled() noexcept;

/// Pure K_SG selector for planar Q4_0 body GEMM (returns 8/4/2, or 0 if unsupported).
int metal_df2_q4_mpp_pick_ksg(int n_in) noexcept;

/// Dispatch pipelined Apple10 Metal 4 planar Q4_0 GEMM for n_mats in [1,3], ncols in [1,16].
/// k_sg_override == 0 selects automatically via metal_df2_q4_mpp_pick_ksg(n_in).
bool metal_df2_a10_q4_gemm(const void* const* w_q, const void* const* w_d, const void* x_h,
                           float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                           void* stream, int k_sg_override = 0);

// ---- Component 2: STRATA_METAL_DF2_HEAD_Q4_N16 (default OFF) ----

/// Test override: -1 = env (default OFF), 0 = force off, 1 = force on.
void metal_df2_head_q4_n16_set_override(int mode) noexcept;

/// True when STRATA_METAL_DF2_HEAD_Q4_N16=1 on Apple10 Metal 4 + optimize + COOP_K4 and pipelines compiled.
bool metal_df2_head_q4_n16_enabled() noexcept;

/// Pure K_SG selector for TileQ4_0_N16 draft LM head (returns 2 or 4, or 0 if unsupported).
int metal_df2_head_q4_n16_pick_ksg(int n_in, int64_t pad_rows) noexcept;

/// Compute padded row count and total byte size for TileQ4_0_N16 layout (1152 B per 16x128 superblock).
/// Returns false on invalid dimensions or integer overflow.
bool metal_df2_head_q4_n16_layout(int n_in, int64_t active_rows,
                                  int64_t& pad_rows_out, size_t& bytes_out) noexcept;

/// GPU quantize + repack raw target LM head (head_type in {0=F32, 8=Q8_0, 14=Q6_K, 30=BF16})
/// into private contiguous TileQ4_0_N16 buffer `dst` (never modifies `src`).
/// `row_idx` may be nullptr (identity rows 0..active_rows-1) or int32[active_rows] gather indices.
/// Rows [active_rows .. pad_rows-1] are zero-padded (d = 0.0h, q = 8).
bool metal_df2_head_repack_to_q4_n16(uint32_t head_type, const void* src, const int32_t* row_idx,
                                     void* dst, int n_in, int64_t active_rows, int64_t pad_rows,
                                     void* stream);

/// Dispatch pipelined Apple10 Metal 4 TileQ4_0_N16 draft LM head GEMM for ncols in [1,16].
/// Writes float[ncols, pad_rows] to `y`. k_sg_override == 0 selects via metal_df2_head_q4_n16_pick_ksg.
bool metal_df2_a10_q4_n16_head(const void* w_tile, const void* x_h, float* y,
                               int n_in, int64_t pad_rows, int ncols, void* stream,
                               int k_sg_override = 0);

// ---- Diagnostics / Test hooks ----

/// Library name ("poly_dflash2_a10_q4") and inline Metal 4 MSL source.
const char* metal_df2_a10_q4_lib_name() noexcept;
const std::string& metal_df2_a10_q4_source();

/// True if the "poly_dflash2_a10_q4" library has ever been compiled in this process.
bool metal_df2_a10_q4_ever_compiled() noexcept;

/// Compile-check all pipelines in "poly_dflash2_a10_q4" (fast_math=true, requires Metal4Mpp).
bool metal_df2_a10_q4_compile_all_pipelines() noexcept;

/// Test-only raw GPU repack dispatch (bypasses is_apple10 gate; requires Metal4Mpp).
bool metal_df2_head_repack_to_q4_n16_test_raw(uint32_t head_type, const void* src, const int32_t* row_idx,
                                              void* dst, int n_in, int64_t active_rows, int64_t pad_rows,
                                              void* stream);

}  // namespace strata::poly
