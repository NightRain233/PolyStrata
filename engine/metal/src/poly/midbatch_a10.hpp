// metal/src/poly/midbatch_a10.hpp - Apple10 Ultra (>=48c, >=96 GiB) opt-in mid-batch
// bandwidth optimization policy & lazy MSL library plumbing:
//   - Whole-step Metal ICB DN upgrade for R in [12, 31] (m=1..3 SIMT + TM=8/TM=16 NAX,
//     grid_y=count; keeps baseline TM=16 GU untouched unless STRATA_METAL_MOE_N16_ADAPTIVE=1)
//   - Batched R=32..64 Hybrid m==1 SIMT+NAX Routed MoE (moe_mpp_a10_n16)
//   - Dense TileQ8_0_K8 D1_1x48 (R in [33, 48])
// Activated strictly by STRATA_METAL_PLANAR_MOE_N16=2|midbatch on apple10-ultra-96g+
// under STRATA_METAL_AUTOTUNE=1 with Metal 4 MPP (!STRATA_METAL_FORCE_M3).
#pragma once

#include "hw_topo.hpp"

#include <cstddef>
#include <string>

namespace strata::poly {

/// Returns true iff the Apple10 Ultra mid-batch path is enabled
/// (STRATA_METAL_PLANAR_MOE_N16=2|midbatch + autotune + !force_m3 + Metal4Mpp + apple10-ultra-96g+).
bool metal_midbatch_a10_enabled() noexcept;

/// Max rows per expert routed to the SIMT half-dot kernels in R=32..64 Hybrid MoE:
///   n in [32, 64] -> 1 (F1: m == 1 on SIMT, m >= 2 and multi-tile on NAX)
///   otherwise     -> 0 (hybrid disabled)
int midbatch_a10_simt_max_m(int n) noexcept;

/// Persistent grid.y cap for whole-step ICB adaptive Planar N=16 routed MoE:
///   count <= 1 -> 1; n_tok <= 5 -> cap 28; midbatch_on && n_tok >= 25 -> cap 128; else cap 48.
inline int midbatch_a10_icb_grid_y(int n_tok, int count, bool midbatch_on) noexcept {
    if (count <= 1) return 1;
    int cap = 48;
    if (n_tok <= 5) cap = 28;
    else if (midbatch_on && n_tok >= 25) cap = 128;
    return (count < cap) ? count : cap;
}

/// Test-only runtime override for the mid-batch flag (-1 = env/flag, 0 = force off, 1 = force flag on).
/// Hardware/autotune/force_m3/backend gating still applies via metal_midbatch_a10_policy_for().
void set_metal_midbatch_a10_override_for_test(int v) noexcept;

namespace metal_detail {

inline constexpr const char* kMidbatchMoeLibName = "poly_a10_midbatch_moe";
inline constexpr const char* kMidbatchDenseR48LibName = "poly_a10_midbatch_dense_r48";

/// Pure tier-whitelist policy predicate for Apple10 Ultra mid-batch optimization.
inline bool metal_midbatch_a10_policy_for(const MetalHwTopo& topo,
                                          bool autotune_on,
                                          bool flag_on,
                                          bool force_m3,
                                          bool m4_backend) noexcept {
    return flag_on && autotune_on && !force_m3 && m4_backend && is_apple10_ultra_96g_tier(topo);
}

/// Embedded/read MSL source for qwen4_a10_midbatch_moe.metal.
const std::string& midbatch_a10_moe_source();

/// Embedded/read MSL source for qwen4_a10_midbatch_dense_r48.metal.
const std::string& midbatch_a10_dense_r48_source();

/// Lazy compilation & max_threads probe for all 7 mid-batch MoE kernels.
/// Short-circuits with 0 PSO compiles while !metal_midbatch_a10_enabled().
bool midbatch_a10_moe_ready() noexcept;

/// Lazy compilation & max_threads probe for both D1_1x48 dense kernels.
/// Short-circuits with 0 PSO compiles while !metal_midbatch_a10_enabled().
bool midbatch_a10_dense_r48_ready() noexcept;

/// Pre-warm all 7 mid-batch MoE pipelines (no-op when !metal_midbatch_a10_enabled()).
void warm_midbatch_a10_moe_pipelines(std::string& err);

/// Pre-warm both D1_1x48 dense pipelines (no-op when !metal_midbatch_a10_enabled()).
void warm_midbatch_a10_dense_r48_pipelines(std::string& err);

/// Test inspection counters (strictly 0 / false while mid-batch is OFF or ineligible).
size_t midbatch_a10_warmed_moe_pipelines_for_test() noexcept;
size_t midbatch_a10_warmed_dense_r48_pipelines_for_test() noexcept;
bool midbatch_a10_moe_pipelines_probed_for_test() noexcept;
bool midbatch_a10_dense_r48_pipelines_probed_for_test() noexcept;

}  // namespace metal_detail
}  // namespace strata::poly
