// metal/src/poly/moe_a10.hpp - Apple10 Metal 4 Routed MoE (Q4_K, Q5_K, Q6_K; opt-in Q3_K,
// IQ3_XXS, IQ3_S, IQ4_XS via STRATA_METAL_MOE_A10_Q3=1) using descending-m GPU group sort,
// direct FP16 input read, unified Dual-SG COOP_K4 gate+up+SwiGLU->FP16 with 0-TGSM native
// half4 m==1 path, and K_SG=2 COOP_K4 down->FP32 (16 cols/TG) with m==1 path.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Opt-in gate (requires metal_dense_a10_enabled() AND moe_a10 pipelines ready).
/// On non-Apple10 GPUs or when disabled: allocates 0 bytes and compiles 0 Metal 4 pipelines.
bool metal_moe_a10_enabled() noexcept;

/// Opt-in gate (STRATA_METAL_MOE_A10_Q3, default 0): extends moe_a10 to Q3_K (11), IQ3_XXS (18),
/// IQ3_S (21), and IQ4_XS (23) with lazy per-type pipeline compilation (0 extra pipelines or VRAM when OFF).
bool metal_moe_a10_q3_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_MOE_A10_Q3 (-1 = env default [off], 0 = off, 1 = on).
void metal_moe_a10_set_q3_override(int v) noexcept;

/// Strictly Default-OFF opt-in switch (STRATA_METAL_MOE_N16_ADAPTIVE=1):
/// Routes Planar N=16 solo routed MoE through adaptive TM=8 / m=1..3 SIMT / persistent-grid kernels
/// in lazy library "poly_moe_a10_n16_opt" (0 compile cost and byte-identical moe_a10_n16.metal when OFF).
/// Requires metal_moe_a10_enabled() + Apple10 Metal 4 MPP + !metal_force_m3_enabled() + opt pipelines ready.
bool metal_moe_n16_adaptive_enabled() noexcept;

/// Pure env/override check for STRATA_METAL_MOE_N16_ADAPTIVE (for policy tests on all Macs).
bool metal_moe_n16_adaptive_flag_on() noexcept;

/// Test-only runtime override for STRATA_METAL_MOE_N16_ADAPTIVE (-1 = env default [off], 0 = off, 1 = on).
void metal_moe_n16_adaptive_set_override(int v) noexcept;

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
void metal_moe_a10_group_sort_desc(const int32_t* ids, int count, void* group_buf, void* stream);

/// Execute unified Dual-SG COOP_K4 (m>=2) + 0-TGSM native half4 (m==1) gate+up+SwiGLU -> internal mid_h,
/// reading FP16 x_h[n_tok, n_embd] directly in a single dispatch.
/// When `planar_moe_n16` is true, requires gu_type in {12, 13} and 16-byte-aligned up_off (Tile*K_N16 layout).
bool metal_moe_a10_gu(int gu_type, const void* const* table, uint64_t up_off, const void* group_buf,
                      const void* x_h, int n_embd, int n_ff_exp, int n_tok, int n_used, void* stream,
                      bool planar_moe_n16 = false);

/// Execute unified K_SG=2 COOP_K4 (m>=2) + 0-TGSM native half4 (m==1) down projection (16 cols/TG)
/// reading internal mid_h[count, n_ff_exp] -> FP32 d_out[count, n_embd] scattered by grp->member.
/// When `planar_q6_n8` is true, requires d_type == 14 and 16-byte-aligned down_off (TileQ6K_N8 layout).
/// When `planar_moe_n16` is true, requires d_type in {13, 14} and 16-byte-aligned down_off (Tile*K_N16 layout).
bool metal_moe_a10_down(int d_type, const void* const* table, uint64_t down_off, const void* group_buf,
                        float* d_out, int n_ff_exp, int n_embd, int n_tok, int n_used, void* stream,
                        bool planar_q6_n8 = false, bool planar_moe_n16 = false);

namespace metal_detail {

/// Embedded/read MSL source for moe_a10.metal (for compile-checks and parity tests).
const std::string& moe_a10_source();

/// Embedded/read MSL source for moe_a10_n16.metal (lazy opt-in planar N=16 library).
const std::string& moe_a10_n16_source();

/// Embedded/read MSL source for moe_a10_n16_opt.metal (lazy opt-in adaptive planar N=16 library).
const std::string& moe_a10_n16_opt_source();

/// Count of planar N=16 pipelines warmed by warm_moe_a10_pipelines() (strictly 0 while gate is OFF).
size_t moe_a10_warmed_n16_pipelines_for_test() noexcept;

/// Count of adaptive planar N=16 opt pipelines warmed by warm_moe_a10_pipelines() (strictly 0 while gate is OFF).
size_t moe_a10_warmed_n16_opt_pipelines_for_test() noexcept;

/// Bytes currently allocated in MoeA10Scratch (guaranteed 0 on non-Apple10 or when disabled).
size_t moe_a10_scratch_allocated_bytes() noexcept;

/// Offset alignment check for moe_a10 weight sub-buffers (8B for Q4_K/Q5_K/IQ4_XS, 2B for Q3_K/Q6_K/IQ3_XXS/IQ3_S).
bool moe_a10_offset_aligned(int type, uint64_t off) noexcept;

/// Direct utility kernel launcher into caller-supplied device buffer (for unit parity tests on M4 & Apple10).
void moe_a10_group_sort_desc_raw(const int32_t* ids, int count, void* group_buf, void* stream);

/// Direct gu/down launchers into caller-supplied device buffers (for Apple10 parity & micro-benchmarks).
bool moe_a10_gu_direct_raw(int gu_type, const void* const* table, uint64_t gate_off, uint64_t up_off,
                           const void* group_buf, const void* x_h, void* mid_h,
                           int n_embd, int n_ff_exp, int n_tok, int count, int n_used, void* stream,
                           bool planar_moe_n16 = false);
bool moe_a10_down_raw(int d_type, const void* const* table, uint64_t down_off,
                      const void* group_buf, const void* mid_h, float* d_out,
                      int n_ff_exp, int n_embd, int count, int n_used, void* stream,
                      bool planar_q6_n8 = false, bool planar_moe_n16 = false);

}  // namespace metal_detail
}  // namespace strata::poly
