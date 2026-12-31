// metal/src/poly/dense_a10_b64.hpp - Opt-in Apple10 Metal 4 pure-lossless FP16
// (rows in [17, 256]) TileQ8_0_K8 dense decode GEMM (register-direct rw, sk=1,
// zero atomics, multi-matrix count = 1..8).
#pragma once

#include "hw_topo.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Tier-aware opt-in gate (STRATA_METAL_DENSE_A10_B64; default ON on apple10-ultra-96g+
/// under STRATA_METAL_AUTOTUNE=1, OFF on all other tiers). Returns true only when enabled AND
/// running on Apple10 with Metal4Mpp, optimize(), !force_m3, and all 8 pipelines ready.
/// When disabled or ineligible: allocates 0 bytes of scratch and compiles 0 pipelines.
bool metal_dense_a10_b64_enabled() noexcept;

/// Decode row range where dense_a10_b64 is preferred over wider-batch INT8/MPP dense paths.
/// Covering R in [17, 127] eliminates the R=65..127 dense dead zone while preserving
/// dense_i8_r256_opt at R >= 128. Direct kernel callers/tests still support n <= 256 via
/// metal_dense_a10_b64_fits().
inline constexpr bool metal_dense_a10_b64_decode_rows_ok(int n) noexcept {
    return n >= 17 && n <= 127;
}

/// Test-only runtime override for STRATA_METAL_DENSE_A10_B64 (-1 = env default, 0 = off, 1 = on).
void metal_dense_a10_b64_set_override(int v) noexcept;

/// Compile all 8 dense_a10_b64 Metal 4 pipelines and pre-allocate the 2.0 MiB FP16 activation
/// scratch once on Apple10 when enabled so Metal ICB graph capture is lazy-free.
/// Immediate no-op when disabled or ineligible.
void warm_dense_a10_b64_pipelines();

/// Eligibility check for single-matrix TileQ8_0_K8 pure-FP16 dense decode GEMM (rows in [17, 256]).
bool metal_dense_a10_b64_fits(int type, const void* w, int ni, int no, int rows) noexcept;

/// Eligibility check for multi-matrix single-dispatch TileQ8_0_K8 pure-FP16 dense decode GEMM
/// (count = 1..8, rows in [17, 256], rows * ni <= 1048576).
bool metal_dense_a10_b64_many_fits(int type, const void* const* ws, int ni, const int* n_outs,
                                   int count, int rows) noexcept;

/// Convert FP32 x[rows, ni] -> clamped FP16 in the shared 2.0 MiB scratch buffer.
/// Returns nullptr cleanly (with 0 allocations) if disabled, ineligible, invalid args,
/// or if scratch is not pre-warmed during Metal ICB graph capture.
void* metal_dense_a10_b64_to_half(const float* x, int ni, int rows, void* stream);

/// Single-matrix pure-FP16 GEMM over pre-converted FP16 x_h[rows, ni] -> FP32 y[rows, no].
bool metal_dense_a10_b64_mul_f16(int type, const void* w, const void* x_h, float* y,
                                 int ni, int no, int rows, void* stream);

/// Multi-matrix single-dispatch pure-FP16 GEMM (count = 1..8) over shared FP16 x_h[rows, ni].
bool metal_dense_a10_b64_mul_many_f16(int type, const void* const* ws, const void* x_h,
                                      float* const* ys, const int* n_outs, int count,
                                      int ni, int rows, void* stream);

/// Eligibility check for verified apple10-64g+ fused TileQ8_0_K8 Shared-Expert Gate+Up+SwiGLU -> FP16
/// (rows in [2, 64], ni >= 256 && ni % 256 == 0, rows * n_ff <= 131072). Strictly false on
/// apple10-ultra-96g+, unmeasured tiers, AUTOTUNE=0, FORCE_M3=1, or dense_a10_b64 OFF (0 probes).
bool metal_dense_a10_pro_sh_gu_fits(int gate_type, const void* w_gate,
                                    int up_type, const void* w_up,
                                    int ni, int n_ff, int rows) noexcept;

/// Verified apple10-64g+ fused TileQ8_0_K8 Shared-Expert Gate+Up+SwiGLU(clamp) -> FP16.
/// Writes into dedicated non-aliasing 256 KiB scratch (`sh_xh`, unless `out_h_override != nullptr`)
/// and returns the FP16 output pointer (or nullptr cleanly with 0 allocations if ineligible or
/// un-warmed during Metal ICB capture).
void* metal_dense_a10_pro_sh_gu_swiglu_f16(const void* w_gate, const void* w_up,
                                           const void* x_h, int ni, int n_ff, int rows,
                                           float clamp_limit, void* stream,
                                           void* out_h_override = nullptr);

namespace metal_detail {

/// Read MSL source for dense_a10_b64.metal (for compile-checks and parity tests).
const std::string& dense_a10_b64_source();

/// Embedded MSL source for dense_a10_pro_msl.hpp companion library ("poly_dense_a10_pro").
const std::string& dense_a10_pro_source();

/// Total bytes currently allocated in DenseA10B64Scratch (`xh` + Pro `sh_xh`; 0 when OFF/ineligible).
size_t dense_a10_b64_scratch_allocated_bytes() noexcept;

/// Bytes currently allocated for the dedicated Pro `sh_xh` scratch (256 KiB on apple10-64g+; 0 on Ultra/OFF).
size_t dense_a10_pro_sh_xh_allocated_bytes() noexcept;

/// Pure env/override flag state for STRATA_METAL_DENSE_A10_B64 (for policy tests on all Macs).
bool dense_a10_b64_flag_on() noexcept;

/// True iff dense_a10_b64 pipeline compilation has been triggered (false when OFF or ineligible).
bool dense_a10_b64_pipelines_probed() noexcept;

/// True iff the Pro companion library ("poly_dense_a10_pro") compilation has been triggered
/// (strictly false on apple10-ultra-96g+, Apple9, unmeasured tiers, AUTOTUNE=0, FORCE_M3=1, or OFF).
bool dense_a10_pro_pipelines_probed() noexcept;

/// Pure tier-isolation policy predicate for verified apple10-64g+ Pro companion kernels.
inline bool dense_a10_pro_policy_for(const MetalHwTopo& topo,
                                     bool autotune,
                                     bool force_m3) noexcept {
    return autotune && !force_m3 &&
           is_apple10_pro_64g_tier(topo) &&
           !is_apple10_ultra_96g_tier(topo);
}

/// Deterministic baseline kernel dispatch selector for (rows, sum_no); optionally outputs threadgroup width
/// and M tile height (`tile_m_out`: 32 for 1x32_k64_sg4, 64 for all other kernels).
const char* dense_a10_b64_pick_kernel(int rows, uint64_t sum_no,
                                      uint32_t* threads_out = nullptr,
                                      uint32_t* tile_m_out = nullptr) noexcept;

/// Pure tier-aware kernel dispatch selector: activates verified apple10-64g+ 4-bucket dense b64
/// routing (R in [17, 64]) strictly when dense_a10_pro_policy_for(topo, autotune, force_m3) is true;
/// on ALL other tiers (including apple10-ultra-96g+), returns byte-identical baseline kernel with
/// `*use_pro_lib_out = false`.
const char* dense_a10_b64_pick_kernel(const MetalHwTopo& topo, bool autotune, bool force_m3,
                                      int count, int ni, int rows, uint64_t sum_no,
                                      uint32_t* threads_out = nullptr,
                                      uint32_t* tile_m_out = nullptr,
                                      bool* use_pro_lib_out = nullptr) noexcept;

/// Pure tier-aware selector for verified apple10-64g+ fused sh_gu_swiglu_f16 (rows in [2, 64]).
/// Returns nullptr on all non-Pro tiers, AUTOTUNE=0, FORCE_M3=1, or out-of-range rows.
const char* dense_a10_pro_sh_gu_pick_kernel(const MetalHwTopo& topo, bool autotune, bool force_m3,
                                            int rows,
                                            uint32_t* threads_out = nullptr,
                                            uint32_t* tile_m_out = nullptr) noexcept;

}  // namespace metal_detail
}  // namespace strata::poly
