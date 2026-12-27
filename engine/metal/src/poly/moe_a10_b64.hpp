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

/// Test-only runtime override for STRATA_METAL_MOE_A10_B64_INDIRECT (-1 = env/tier default, 0 = off, 1 = on).
void metal_moe_a10_b64_indirect_set_override(int mode) noexcept;

/// Compile active moe_a10_b64 Metal 4 pipelines and pre-allocate fixed scratch so Metal ICB Graph
/// capture never allocates mid-graph. Zero-cost immediate return (0 pipelines, 0 scratch bytes)
/// when disabled or on non-Apple10.
void warm_moe_a10_b64_pipelines();

/// Eligibility check for n in [32, 64] (rr <= 512, n_expert <= 512, Q4_K / Q5_K / Q6_K / TileQ6K_N8).
bool metal_moe_a10_b64_fits(int gu_type, int d_type, int n_expert, int n_used,
                            int n_embd, int n_ff_exp, int n_tok,
                            bool planar_q6_n8 = false) noexcept;

/// Execute full zero-sync batched routed MoE for n in [1, 64] (called from moe_rows at n in [32, 64]
/// and moe_card at n in [17, 31]): group512 (+ optional f32_to_f16 when xn_h_pre is null) ->
/// b64_gu -> b64_dn[_n8] -> combine_f32 into fo. Optional 8B-aligned clamped FP16 xn_h_pre skips f32_to_f16.
bool metal_moe_a10_b64_run(const void* const* table, int gu_type, int d_type,
                           uint64_t up_off, uint64_t down_off,
                           int n_expert, int n_used, int n_embd, int n_ff_exp,
                           int n_tok, float clamp_limit,
                           const float* xn, const int32_t* ids, const float* d_wts,
                           float* fo, void* stream,
                           bool add_to_out = true, bool planar_q6_n8 = false,
                           const void* xn_h_pre = nullptr);

namespace metal_detail {

constexpr size_t kMoeA10B64Group512Bytes = 6152ULL;
constexpr size_t kMoeA10B64IndArgsOffset = 6208ULL;      // 64B-aligned tail after 6152 B Group512
constexpr size_t kMoeA10B64IndDnOffset   = 6224ULL;      // 16B-aligned second slot ({dn_gx, gy, 1})
constexpr size_t kMoeA10B64IndArgsBytes  = 64ULL;
constexpr size_t kMoeA10B64Group512IndBytes = kMoeA10B64IndArgsOffset + kMoeA10B64IndArgsBytes;

/// Embedded/read MSL source for moe_a10_b64.metal (for compile-checks and parity tests).
const std::string& moe_a10_b64_source();

/// Pure env/override flag value before Apple10 hardware gating (for policy tests on all Macs).
bool moe_a10_b64_flag_enabled() noexcept;

/// Flag helper for STRATA_METAL_MOE_A10_B64_INDIRECT
/// (override > explicit env > metal_tier_defaults_now().moe_a10_b64_indirect):
/// default ON on apple10-ultra-96g+ when STRATA_METAL_AUTOTUNE=1; OFF on all other tiers and under
/// STRATA_METAL_AUTOTUNE=0; explicit STRATA_METAL_MOE_A10_B64_INDIRECT=0/1 always wins.
bool moe_a10_b64_indirect_flag_enabled() noexcept;

/// True when indirect gy dispatch is active (flag ON, b64 enabled, and group512_ind pipeline ready).
bool moe_a10_b64_indirect_enabled() noexcept;

/// Total device bytes currently allocated in MoeA10B64Scratch (strictly 0 when OFF or non-Apple10).
size_t moe_a10_b64_scratch_allocated_bytes() noexcept;

/// Direct non-MPP utility launchers into caller-supplied device buffers (for unit parity on Apple9 & Apple10).
void moe_a10_b64_group512_raw(const int32_t* ids, int count, int n_expert, void* grp512_buf, void* stream);
/// `grp512_buf` must be >= kMoeA10B64Group512IndBytes (6272 B) to hold the aligned indirect args tail.
void moe_a10_b64_group512_ind_raw(const int32_t* ids, int count, int n_expert,
                                  uint32_t gu_gx, uint32_t dn_gx, void* grp512_buf, void* stream);
void moe_a10_b64_f32_to_f16_raw(const float* src, void* dst_h, int total, void* stream);
void moe_a10_b64_combine_f32_raw(const float* d_out, const int32_t* ids, const float* d_wts,
                                 float* fo, int n_tok, int no, int n_used, int n_expert,
                                 bool add_to_out, void* stream);

/// Direct unified single-PSO b64 GU / Down launchers into caller-supplied buffers (for Apple10 parity & bench).
/// When `ind_buf` is non-null, it must come from moe_a10_b64_group512_ind_raw with matching (count, n_expert, gx);
/// mismatch, capture mode, or dispatch_indirect failure falls back cleanly to regular gy=min(count, n_expert_cap).
bool moe_a10_b64_gu_raw(int gu_type, const void* const* table, uint64_t gate_off, uint64_t up_off,
                        const void* grp512_buf, const void* x_h, void* mid_h,
                        int n_embd, int n_ff_exp, int n_tok, int count, int n_used,
                        float clamp_limit, int n_expert_cap, void* stream,
                        const void* ind_buf = nullptr, size_t ind_off = 0,
                        uint32_t ind_expected_gx = 0);

bool moe_a10_b64_down_raw(int d_type, const void* const* table, uint64_t down_off,
                          const void* grp512_buf, const void* mid_h, float* d_out,
                          int n_ff_exp, int n_embd, int count, int n_used,
                          int n_expert_cap, void* stream, bool planar_q6_n8 = false,
                          const void* ind_buf = nullptr, size_t ind_off = 0,
                          uint32_t ind_expected_gx = 0);

}  // namespace metal_detail
}  // namespace strata::poly
