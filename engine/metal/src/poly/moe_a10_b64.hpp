// metal/src/poly/moe_a10_b64.hpp - Opt-in Apple10 Metal 4 Unified Single-PSO Batched-64 Routed MoE
// (n in [32, 64], Q4_K / Q5_K / Q6_K / TileQ6K_N8): GPU group512 + f32_to_f16 (ParallelScope) ->
// unified single-PSO GU (inline m==1 native half4 dot + m>=2 dual-acc TM=32 COOP_K4 matmul2d) ->
// unified single-PSO NW=1 DN (16 cols/TG, 64 th/TG, 2 KiB TGSM) -> deterministic combine_f32.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// True when opt-in Apple10 Batched-64 Routed MoE is active (STRATA_METAL_MOE_A10_B64=1, default 0).
/// Always returns false on non-Apple10 GPUs, when !metal_moe_a10_enabled(), or when pipelines fail probe.
bool metal_moe_a10_b64_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_MOE_A10_B64 (-1 = env default, 0 = off, 1 = on).
void metal_moe_a10_b64_set_override(int mode) noexcept;

/// True when opt-in m==2 pure-SIMT fast path is active (STRATA_METAL_MOE_A10_B64_M2_SIMT=1, default 0).
/// Gated strictly on metal_moe_a10_b64_enabled() and successful *_m2simt pipeline probe.
bool metal_moe_a10_b64_m2_simt_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_MOE_A10_B64_M2_SIMT (-1 = env default, 0 = off, 1 = on).
void metal_moe_a10_b64_m2_simt_set_override(int v) noexcept;

/// Compile active moe_a10_b64 Metal 4 pipelines and pre-allocate fixed scratch so Metal ICB Graph
/// capture never allocates mid-graph. Zero-cost immediate return (0 pipelines, 0 scratch bytes)
/// when disabled or on non-Apple10.
void warm_moe_a10_b64_pipelines();

/// Eligibility check for n in [32, 64] (rr <= 512, n_expert <= 512, Q4_K / Q5_K / Q6_K / TileQ6K_N8).
bool metal_moe_a10_b64_fits(int gu_type, int d_type, int n_expert, int n_used,
                            int n_embd, int n_ff_exp, int n_tok,
                            bool planar_q6_n8 = false) noexcept;

/// Execute full zero-sync batched routed MoE for n in [1, 64] (called from moe_rows at n in [32, 64]):
/// group512 + f32_to_f16 (ParallelScope) -> b64_gu -> b64_dn[_n8] -> combine_f32 into fo.
bool metal_moe_a10_b64_run(const void* const* table, int gu_type, int d_type,
                           uint64_t up_off, uint64_t down_off,
                           int n_expert, int n_used, int n_embd, int n_ff_exp,
                           int n_tok, float clamp_limit,
                           const float* xn, const int32_t* ids, const float* d_wts,
                           float* fo, void* stream,
                           bool add_to_out = true, bool planar_q6_n8 = false);

namespace metal_detail {

constexpr size_t kMoeA10B64Group512Bytes = 6152ULL;

/// Embedded/read MSL source for moe_a10_b64.metal (for compile-checks and parity tests).
const std::string& moe_a10_b64_source();

/// Pure env/override flag value before Apple10 hardware gating (for policy tests on all Macs).
bool moe_a10_b64_flag_enabled() noexcept;

/// Pure env/override flag value for m==2 SIMT before b64/hardware gating (for policy tests on all Macs).
bool moe_a10_b64_m2_simt_flag_enabled() noexcept;

/// Total device bytes currently allocated in MoeA10B64Scratch (strictly 0 when OFF or non-Apple10).
size_t moe_a10_b64_scratch_allocated_bytes() noexcept;

/// Direct non-MPP utility launchers into caller-supplied device buffers (for unit parity on Apple9 & Apple10).
void moe_a10_b64_group512_raw(const int32_t* ids, int count, int n_expert, void* grp512_buf, void* stream);
void moe_a10_b64_f32_to_f16_raw(const float* src, void* dst_h, int total, void* stream);
void moe_a10_b64_combine_f32_raw(const float* d_out, const int32_t* ids, const float* d_wts,
                                 float* fo, int n_tok, int no, int n_used, int n_expert,
                                 bool add_to_out, void* stream);

/// Direct unified single-PSO b64 GU / Down launchers into caller-supplied buffers (for Apple10 parity & bench).
bool moe_a10_b64_gu_raw(int gu_type, const void* const* table, uint64_t gate_off, uint64_t up_off,
                        const void* grp512_buf, const void* x_h, void* mid_h,
                        int n_embd, int n_ff_exp, int n_tok, int count, int n_used,
                        float clamp_limit, int n_expert_cap, void* stream);

bool moe_a10_b64_down_raw(int d_type, const void* const* table, uint64_t down_off,
                          const void* grp512_buf, const void* mid_h, float* d_out,
                          int n_ff_exp, int n_embd, int count, int n_used,
                          int n_expert_cap, void* stream, bool planar_q6_n8 = false);

}  // namespace metal_detail
}  // namespace strata::poly
