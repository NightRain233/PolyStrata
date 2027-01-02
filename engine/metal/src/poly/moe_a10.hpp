// metal/src/poly/moe_a10.hpp - Apple10 Metal 4 Routed MoE (Q4_K, Q5_K, Q6_K; plus Q2_K, IQ2_XXS,
// IQ2_XS, IQ2_S, Q3_K, IQ3_XXS, IQ3_S, IQ4_XS via STRATA_METAL_MOE_A10_Q3, default ON on verified
// apple10-ultra-96g+ under STRATA_METAL_AUTOTUNE) using descending-m GPU group sort, direct FP16
// input read, 3-regime (_r1/_r8/_mb) 0-TGSM SIMT / Dual-SG COOP_K4 NAX gate+up+SwiGLU -> FP16, and
// 4-SG 32-col low-bit Down / Planar N=16 chained Down -> FP32.
#pragma once

#include "hw_topo.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {

/// Opt-in gate (requires metal_dense_a10_enabled() AND moe_a10 pipelines ready).
/// On non-Apple10 GPUs or when disabled: allocates 0 bytes and compiles 0 Metal 4 pipelines.
bool metal_moe_a10_enabled() noexcept;

/// Gate (STRATA_METAL_MOE_A10_Q3; default ON on verified apple10-ultra-96g+ under STRATA_METAL_AUTOTUNE,
/// opt-in elsewhere): extends moe_a10 to Q2_K (10), Q3_K (11), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18),
/// IQ3_S (21), IQ2_S (22), and IQ4_XS (23) with lazy per-type pipeline compilation (0 extra pipelines or
/// VRAM when OFF or on Q4_K/Q5_K/Q6_K models).
bool metal_moe_a10_q3_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_MOE_A10_Q3 (-1 = env/tier default, 0 = off, 1 = on).
void metal_moe_a10_set_q3_override(int v) noexcept;

/// Model-load lazy warmup for low-bit non-planar formats present in the loaded model.
/// Batch-compiles only the unique low-bit types used by the model into a single MTL::Library
/// (0 compile cost and 0 B VRAM when OFF or on Q4_K/Q5_K/Q6_K models).
void warm_moe_a10_iq_types(const std::vector<int>& types);

/// Strictly Default-OFF opt-in switch (STRATA_METAL_MOE_N16_ADAPTIVE=1):
/// Routes Planar N=16 solo routed MoE through adaptive TM=8 / m=1..3 SIMT / persistent-grid kernels
/// in lazy library "poly_moe_a10_n16_opt" (0 compile cost and byte-identical moe_a10_n16.metal when OFF).
/// Requires metal_moe_a10_enabled() + Apple10 Metal 4 MPP + !metal_force_m3_enabled() + opt pipelines ready.
bool metal_moe_n16_adaptive_enabled() noexcept;

/// Pure env/override check for STRATA_METAL_MOE_N16_ADAPTIVE (for policy tests on all Macs).
bool metal_moe_n16_adaptive_flag_on() noexcept;

/// Test-only runtime override for STRATA_METAL_MOE_N16_ADAPTIVE (-1 = env default [off], 0 = off, 1 = on).
void metal_moe_n16_adaptive_set_override(int v) noexcept;

/// Indirect non-persistent planar N=16 MoE V2 (m=1..3 FP32 SIMT + m>=4 TM=8 NAX, fast_math=false).
/// Hardware-tier whitelisted strictly on apple10-64g+ non-Muse (+0 new env switches; honors
/// STRATA_METAL_AUTOTUNE, STRATA_METAL_FORCE_M3, and STRATA_METAL_MOE_N16_ADAPTIVE precedence).
/// Returns false whenever !metal_moe_a10_enabled() or metal_force_m3_enabled().
bool metal_moe_n16_v2_enabled() noexcept;

/// Pure tier/override policy check for planar N=16 MoE V2 (for synthetic MetalHwTopo tests on all Macs).
bool metal_moe_n16_v2_flag_on() noexcept;

/// Test-only runtime override for planar N=16 MoE V2 (-1 = tier default, 0 = off, 1 = on).
void metal_moe_n16_v2_set_override(int v) noexcept;

/// Eligibility check for indirect non-persistent planar N=16 MoE V2 (requires active MTL4 + V2 enabled).
bool metal_moe_a10_n16_v2_fits(int gu_type, int d_type, int n_embd, int n_ff_exp,
                               int n_tok, int n_used, bool planar_moe_n16) noexcept;

/// Return device pointer to the lazy 64 B separate GU/DN indirect dispatch buffer
/// (offset 0 = GU {gu_tiles, n_groups, 1, 0}, offset 16 = DN {dn_tiles, n_groups, 1, 0}).
/// Allocates +0 B when V2 indirect is unused; returns nullptr if unavailable or capturing before warm.
uint32_t* metal_moe_a10_v2_ind_ptr(void* stream = nullptr) noexcept;

/// Compile all moe_a10 Metal 4 pipelines and pre-allocate fixed scratch (512 KiB mid_h)
/// on Apple10 when enabled. Zero-cost immediate return when disabled or on non-Apple10.
/// Safe before ICB capture.
void warm_moe_a10_pipelines();

/// Eligibility check for moe_a10 routed MoE on (gu_type, d_type, n_embd, n_ff_exp, n_tok, n_used).
/// When `planar_moe_n16` is true, requires gu_type in {12, 13}, d_type in {13, 14}, and N16 pipelines ready.
bool metal_moe_a10_fits(int gu_type, int d_type, int n_embd, int n_ff_exp, int n_tok, int n_used,
                        bool planar_moe_n16 = false) noexcept;

/// 1-TG 256-thread GPU descending-m sorted MmvqIdsGroup builder (ascending expert_id tie-break).
/// Writes exact 3080-byte MmvqIdsGroup layout into group_buf (>= kMmvqIdsGroupBytes).
/// When chained_ind != nullptr:
///  - if ind_gu_tiles > 0 && ind_dn_tiles > 0, writes separate GU/DN indirect grids at offsets 0 and 16;
///  - else if chained_slots > 0, writes chained indirect grid {n_groups, chained_slots, 1}.
void metal_moe_a10_group_sort_desc(const int32_t* ids, int count, void* group_buf, void* stream,
                                   uint32_t* chained_ind = nullptr, uint32_t chained_slots = 0u,
                                   uint32_t ind_gu_tiles = 0u, uint32_t ind_dn_tiles = 0u);

/// Execute unified Dual-SG COOP_K4 (m>=2) + 0-TGSM native half4 (m==1) gate+up+SwiGLU -> internal mid_h,
/// reading FP16 x_h[n_tok, n_embd] directly in a single dispatch.
/// When `planar_moe_n16` is true, requires gu_type in {12, 13} and 16-byte-aligned up_off (Tile*K_N16 layout).
/// Pass `use_ind_v2 = true` ONLY when `metal_moe_a10_v2_ind_ptr()` was populated for this layer.
bool metal_moe_a10_gu(int gu_type, const void* const* table, uint64_t up_off, const void* group_buf,
                      const void* x_h, int n_embd, int n_ff_exp, int n_tok, int n_used, void* stream,
                      bool planar_moe_n16 = false, bool use_ind_v2 = false);

/// Execute unified K_SG=2 COOP_K4 (m>=2) + 0-TGSM native half4 (m==1) down projection (16 cols/TG)
/// reading internal mid_h[count, n_ff_exp] -> FP32 d_out[count, n_embd] scattered by grp->member.
/// When `planar_q6_n8` is true, requires d_type == 14 and 16-byte-aligned down_off (TileQ6K_N8 layout).
/// When `planar_moe_n16` is true, requires d_type in {13, 14} and 16-byte-aligned down_off (Tile*K_N16 layout).
/// Pass `use_ind_v2 = true` ONLY when `metal_moe_a10_v2_ind_ptr()` was populated for this layer.
bool metal_moe_a10_down(int d_type, const void* const* table, uint64_t down_off, const void* group_buf,
                        float* d_out, int n_ff_exp, int n_embd, int n_tok, int n_used, void* stream,
                        bool planar_q6_n8 = false, bool planar_moe_n16 = false, bool use_ind_v2 = false);

/// Single-dispatch tile-chained Planar N=16 MoE GU -> Down gate.
/// Hardware-tier whitelisted strictly to apple10-ultra-96g+ with native Metal 4 active,
/// autotune enabled, !STRATA_METAL_FORCE_M3, and !STRATA_METAL_MOE_N16_ADAPTIVE (+0 new env switches;
/// instant rollback via STRATA_METAL_AUTOTUNE=0, STRATA_METAL_FORCE_M3=1, or STRATA_METAL_MTL4=0).
bool metal_moe_a10_gu_dn_chained_enabled() noexcept;

/// Eligibility check for single-dispatch tile-chained Planar N=16 MoE GU -> Down
/// (strictly bounded to hardware-measured decode rows n_tok <= 16).
bool metal_moe_a10_gu_dn_chained_fits(int gu_type, int d_type, int n_embd, int n_ff_exp,
                                      int n_tok, int n_used, bool planar_moe_n16) noexcept;

/// Return device pointer to the 16 B indirect grid slot ({n_groups, gu_tiles+dn_tiles, 1}) inside
/// MoeA10Scratch::chained_sync (lazily allocated on first use; nullptr if unavailable or capturing before warm).
uint32_t* metal_moe_a10_chained_grid_ind_ptr(void* stream = nullptr) noexcept;

/// Execute single-dispatch tile-chained Planar N=16 MoE GU -> Down (GU-first indirect grid
/// {grp->n_groups, n_ff_exp/16 + n_embd/16, 1}, coherent(device) mid_h with coh->sg_buf staging,
/// seq_cst fences, bounded spin-poll, self-resetting packed sync counters, and optional conditional
/// masked 0-TG indirect fallback).
/// Requires caller to have populated metal_moe_a10_chained_grid_ind_ptr(stream) via
/// metal_router_a10_route_group_desc or metal_moe_a10_group_sort_desc.
/// Set run_fallback=false to overlap independent work (e.g. shared-expert down) with the chained
/// kernel before invoking metal_moe_a10_gu_dn_chained_fallback() in the next wave.
bool metal_moe_a10_gu_dn_chained(int gu_type, int d_type, const void* const* table,
                                 uint64_t up_off, uint64_t down_off, const void* group_buf,
                                 const void* x_h, float* d_out, int n_embd, int n_ff_exp,
                                 int n_tok, int n_used, void* stream, bool planar_moe_n16,
                                 bool run_fallback = true);

/// Execute conditional masked indirect fallback DN after metal_moe_a10_gu_dn_chained(..., run_fallback=false).
/// Launches 0 TGs on the GPU in normal non-timeout runs; guarded by metal_moe_a10_gu_dn_chained_enabled().
void metal_moe_a10_gu_dn_chained_fallback(int d_type, const void* const* table,
                                          uint64_t down_off, const void* group_buf,
                                          float* d_out, int n_embd, int n_ff_exp,
                                          int n_tok, int n_used, void* stream,
                                          bool planar_moe_n16);

namespace metal_detail {

/// Embedded/read MSL source for moe_a10.metal (for compile-checks and parity tests).
const std::string& moe_a10_source();

/// Embedded/read MSL source for moe_a10_n16.metal (lazy opt-in planar N=16 library).
const std::string& moe_a10_n16_source();

/// Embedded/read MSL source for moe_a10_n16_opt.metal (lazy opt-in adaptive planar N=16 library).
const std::string& moe_a10_n16_opt_source();

/// Embedded/read MSL source for moe_a10_n16_v2.metal (lazy indirect non-persistent planar N=16 V2 library).
const std::string& moe_a10_n16_v2_source();

/// Embedded/read MSL source for moe_a10_n16_chained.metal (lazy tile-chained planar N=16 library).
const std::string& moe_a10_n16_chained_source();

/// Parameterized single-format MSL source for moe_a10_iq.metal (6 kernels: gu/dn x r1/r8/mb).
std::string moe_a10_iq_source(int fmt);

/// Count of planar N=16 pipelines warmed by warm_moe_a10_pipelines() (strictly 0 while gate is OFF).
size_t moe_a10_warmed_n16_pipelines_for_test() noexcept;

/// Count of adaptive planar N=16 opt pipelines warmed by warm_moe_a10_pipelines() (strictly 0 while gate is OFF).
size_t moe_a10_warmed_n16_opt_pipelines_for_test() noexcept;

/// Count of planar N=16 V2 pipelines warmed by warm_moe_a10_pipelines() (strictly 0 while gate is OFF).
size_t moe_a10_warmed_n16_v2_pipelines_for_test() noexcept;

/// Bytes currently allocated in MoeA10Scratch (guaranteed 0 on non-Apple10 or when disabled).
size_t moe_a10_scratch_allocated_bytes() noexcept;

/// Bytes currently allocated in MoeA10Scratch for chained sync scratch (0 while chained unused/OFF).
size_t moe_a10_chained_sync_scratch_bytes() noexcept;

/// Bytes currently allocated in MoeA10Scratch for V2 separate GU/DN indirect grid scratch (0 when unused/OFF).
size_t moe_a10_v2_ind_scratch_bytes() noexcept;

/// Test-only host view of the V2 separate GU/DN indirect grid buffer sep_ind[0..7] (nullptr if not allocated).
const uint32_t* moe_a10_v2_ind_host_view_for_test() noexcept;

/// Pure hardware-tier whitelist + atomic rollback policy for tile-chained Planar N=16 MoE GU -> Down.
/// Strictly apple10-ultra-96g+ with autotune, !FORCE_M3, active MTL4, and !MOE_N16_ADAPTIVE (zero extrapolation).
inline bool moe_a10_chained_tier_allowed(const MetalHwTopo& topo, bool autotune_on,
                                         bool force_m3, bool mtl4_on, bool adaptive_on) noexcept {
    return autotune_on && !force_m3 && mtl4_on && !adaptive_on &&
           is_apple10_ultra_96g_tier(topo);
}

/// Direct tile-chained GU -> Down launcher for Apple10 L1 parity & fallback verification tests.
/// Runs on any Apple10 GPU with metal_moe_a10_enabled() regardless of hardware-tier whitelist.
/// When use_indirect_grid is true, launches via indirect grid {grp->n_groups, gu_tiles+dn_tiles, 1}
/// written to metal_moe_a10_chained_grid_ind_ptr(stream) and returns false if dispatch_indirect fails.
bool moe_a10_gu_dn_chained_raw(int gu_type, int d_type, const void* const* table,
                               uint64_t gate_off, uint64_t up_off, uint64_t down_off,
                               const void* group_buf, const void* x_h, void* mid_h, float* d_out,
                               int n_embd, int n_ff_exp, int n_tok, int count, int n_used,
                               void* stream, bool use_midbatch = false, bool run_fallback = true,
                               uint32_t max_poll = 50000u, bool use_indirect_grid = false);

/// Direct conditional masked indirect fallback DN launcher for split-wave L1 parity tests.
bool moe_a10_gu_dn_chained_fallback_raw(int d_type, const void* const* table, uint64_t down_off,
                                        const void* group_buf, const void* mid_h, float* d_out,
                                        int n_embd, int n_ff_exp, int count, int n_used,
                                        void* stream, bool use_midbatch = false);

/// Test-only host view of the self-resetting chained sync+fb_mask+fb_ind region (nullptr if not allocated).
const uint32_t* moe_a10_chained_sync_host_view_for_test(size_t* out_u32_count = nullptr) noexcept;

/// Test-only host view of the chained indirect grid slot grid_ind[0..3] (nullptr if not allocated).
const uint32_t* moe_a10_chained_grid_ind_host_view_for_test() noexcept;

/// Offset alignment check for moe_a10 weight sub-buffers (8B for Q4_K/Q5_K/IQ4_XS, 2B for Q3_K/Q6_K/IQ3_XXS/IQ3_S).
bool moe_a10_offset_aligned(int type, uint64_t off) noexcept;

/// Direct utility kernel launcher into caller-supplied device buffer (for unit parity tests on M4 & Apple10).
void moe_a10_group_sort_desc_raw(const int32_t* ids, int count, void* group_buf, void* stream,
                                 uint32_t* chained_ind = nullptr, uint32_t chained_slots = 0u,
                                 uint32_t ind_gu_tiles = 0u, uint32_t ind_dn_tiles = 0u);

/// Direct gu/down launchers into caller-supplied device buffers (for Apple10 parity & micro-benchmarks).
bool moe_a10_gu_direct_raw(int gu_type, const void* const* table, uint64_t gate_off, uint64_t up_off,
                           const void* group_buf, const void* x_h, void* mid_h,
                           int n_embd, int n_ff_exp, int n_tok, int count, int n_used, void* stream,
                           bool planar_moe_n16 = false, bool use_ind_v2 = false);
bool moe_a10_down_raw(int d_type, const void* const* table, uint64_t down_off,
                      const void* group_buf, const void* mid_h, float* d_out,
                      int n_ff_exp, int n_embd, int count, int n_used, void* stream,
                      bool planar_q6_n8 = false, bool planar_moe_n16 = false, bool use_ind_v2 = false);

}  // namespace metal_detail
}  // namespace strata::poly
