// metal/src/poly/moe_mpp_a10.hpp - Apple10 Metal 4 Prefill Routed MoE On-the-Fly MPP v2:
// 256-thread (SG=8) 8 x execution_simdgroup FP16 (mode=1,2; M_CAP=128),
// opt-in SLC-Tiled 0-Barrier Per-Row INT8 + 128x64 execution_simdgroups<4> NAX (mode=3;
// M_CAP=128, 0 extra VRAM via ye_h/xs_i8 weight chunk aliasing, auto-fallback to mode=2 on small chunks),
// and opt-in SLC-Hot Persistent M_CAP=64 INT8 + static-K NAX + coalesced TGSM epilogue (mode=4;
// M_CAP=64, 2-slot ping-pong e_chunk<=16, block_th=512, 0 extra VRAM <= mode=3, auto-fallback to mode=2 on small chunks),
// hoisted superblock weight decoders (Q4_K/Q5_K/Q6_K/Q8_0/TileQ6K_N8, plus opt-in Q3_K/IQ3_XXS/IQ3_S/IQ4_XS),
// FP16 YE, and vectorized FP16 combine.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Active Apple10 prefill MoE MPP v2 mode gated by STRATA_METAL_PREFILL_A10 and
/// STRATA_METAL_PREFILL_A10_MOE:
///   0 = disabled (byte-identical legacy metal_moe_mpp_run; 0 pipelines compiled, 0 bytes allocated)
///   1 = Zero-Gather 8 x execution_simdgroup FP16 (gu: 16 KiB tg x tg; down: 8 KiB dev x tg)
///   2 = Unpadded-Gather 8 x execution_simdgroup dev x tg FP16 (default; gu: 16 KiB sG+sU, M_CAP=128; down: 8 KiB)
///   3 = Opt-in SLC-Tiled 0-Barrier Per-Row INT8 + 128x64 execution_simdgroups<4> NAX (0 extra VRAM, net lower scratch)
///   4 = Opt-in SLC-Hot Persistent M_CAP=64 Per-Row INT8 + static-K 16/32/64x64 NAX + coalesced epilogue (<= mode=3 scratch)
int metal_moe_mpp_a10_mode() noexcept;

/// Convenience predicate: metal_moe_mpp_a10_mode() > 0.
bool metal_moe_mpp_a10_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_PREFILL_A10_MOE
/// (-1 = env/default, 0 = off, 1 = zero-gather tg x tg FP16, 2 = unpadded-gather dev x tg FP16,
///  3 = SLC-tiled 0-barrier per-row INT8 NAX, 4 = SLC-hot persistent M_CAP=64 per-row INT8 NAX).
void metal_moe_mpp_a10_set_override(int mode) noexcept;

/// Gate for Q2_K / IQ2_XXS / IQ2_XS / IQ2_S / Q3_K / IQ3_XXS / IQ3_S / IQ4_XS routed MoE support
/// under STRATA_METAL_PREFILL_A10_MOE_Q3 (default ON on Apple10 prefill_a10 tiers; set =0 to roll back).
/// Always returns false when !metal_moe_mpp_a10_enabled().
bool metal_moe_mpp_a10_q3_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_PREFILL_A10_MOE_Q3 (-1 = env/default, 0 = off, 1 = on).
void metal_moe_mpp_a10_set_q3_override(int v) noexcept;

/// Tier-aware Apple10 mode=2 FP16 GU 2-SG 4 KiB TN=16 + zero-VRAM indirect dispatch under
/// STRATA_METAL_MOE_GU_F16_TN16 (default ON on apple10-ultra-96g+ under STRATA_METAL_AUTOTUNE=1;
/// OFF on all other tiers). Flag-first short-circuits with 0 PSO compiles when OFF, and fails closed
/// on non-Metal4Mpp, non-Apple10, mode=0/1, or pipeline unavailability.
bool metal_moe_gu_f16_tn16_enabled() noexcept;

/// Opt-in Apple10 mode=2 FP16 GU 4-SG 16 KiB K=256 superblock TN=16 + fused 1-TG plan + zero-VRAM
/// indirect dispatch under STRATA_METAL_MOE_GU_F16_K256 (default OFF across all tiers to avoid T=0
/// non-determinism and sampled accuracy degradation on M5 Ultra; opt-in via STRATA_METAL_MOE_GU_F16_K256=1).
/// Flag-first short-circuits with 0 PSO compiles when OFF, and fails closed on non-Metal4Mpp,
/// non-Apple10, mode=0/1, or pipeline unavailability.
bool metal_moe_gu_f16_k256_enabled() noexcept;

/// Eligibility check for (gu_type, d_type, n_expert, n_embd, n_ff) under current gate state.
/// When `planar_q6_n8` is true, also requires d_type == 14 and the active mode's q6_K_n8 Down kernel ready.
/// When `planar_moe_n16` is true, requires mode in {2, 3, 4}, gu_type in {12, 13}, d_type in {13, 14},
/// and the planar N=16 kernel library ready (mutually exclusive with planar_q6_n8).
bool metal_moe_mpp_a10_ready_for(int gu_type, int d_type, int n_expert, int n_embd, int n_ff,
                                 bool planar_q6_n8 = false, bool planar_moe_n16 = false) noexcept;

/// Required byte alignment for a superblock-quantized weight offset in moe_mpp_a10 kernels.
bool metal_moe_mpp_a10_off_aligned(int type, size_t off) noexcept;

/// Pre-warm active moe_mpp_a10 pipelines during Engine::alloc(). Zero-cost immediate return
/// (0 pipelines compiled, 0 scratch bytes allocated) when disabled or on non-Apple10.
void warm_moe_mpp_a10_pipelines();

/// Release MoeMppA10Scratch device allocations (current + retired slabs) when stream is not capturing.
/// Safe to call in Engine::end_read() after synchronizing stream; subsequent prefill re-allocates lazily.
void metal_moe_mpp_a10_release_scratch(void* stream) noexcept;

struct MetalDeferredMoeCombine;

/// Execute zero-sync Apple10 prefill routed MoE (Gate+Up+SwiGLU -> Down -> Combine into fo).
/// Matches metal_moe_mpp_run semantics: when add_to_out is true (default), adds weighted routed
/// expert output into existing fo (after moe_shared). Optional xn_h_pre bypasses FP32->FP16 conversion.
/// When defer_mc != nullptr, runs only when single unchunked pass is eligible and defers poly_a10_moe_combine_f16
/// into *defer_mc (pinning MoeMppA10Scratch lease until consumed/reset); returns false with zero side effects on fo
/// if defer_mc preconditions fail.
bool metal_moe_mpp_a10_run(const void* const* table, int gu_type, int d_type,
                           size_t up_off, size_t down_off, int n_expert, int n_used,
                           int n_embd, int n_ff, int n, float clamp_limit,
                           const float* xn, const int32_t* ids,
                           const float* d_wts, float* fo, void* stream,
                           const void* xn_h_pre = nullptr, bool add_to_out = true,
                           bool planar_q6_n8 = false, bool planar_moe_n16 = false,
                           MetalDeferredMoeCombine* defer_mc = nullptr);

/// Deterministic eligibility check for passing non-null defer_mc to metal_moe_mpp_a10_run (single unchunked pass).
bool metal_moe_mpp_a10_can_defer_combine(int gu_type, int d_type, size_t up_off, size_t down_off,
                                         int n_expert, int n_used, int n_embd, int n_ff, int n,
                                         bool planar_q6_n8, bool planar_moe_n16, void* stream) noexcept;

namespace metal_detail {

struct MetalHwTopo;

struct Slc4ChunkLimits {
    int max_ec_gu = 16;
    int want_dn_k = 1;
};

/// Pure resolver for STRATA_METAL_MOE_SLC4_ECHUNK and STRATA_METAL_MOE_SLC4_DN_K.
/// Unset/empty follows metal_tier_defaults(topo, autotune_on).moe_slc4_echunk_auto -> {3, dn_k_override > 0 ?
/// dn_k_override : 2} on Apple10 Pro 16..24c 64..<96 GiB with autotune on, else {16, 1}.
/// Explicit "0"/"off"/"false"/"no" (or invalid strings) always return {16, 1} (ignoring dn_k_raw).
/// "auto"/"on"/"true"/"yes"/"slc" -> {3, dn_k_override > 0 ? dn_k_override : 2} ONLY when
/// autotune_on && is_apple10_pro_64g_tier(topo) && topo.host_ram_bytes < 96 GiB, else {16, 1}.
/// Explicit integer "1".."64" -> {ec, dn_k} where dn_k defaults to 1 (or explicit "1".."16").
/// Note: literal "1" means ec_gu=1 (NOT boolean true). Invalid strings cleanly fall back to {16, 1}.
Slc4ChunkLimits resolve_slc4_chunk_limits(const MetalHwTopo& topo, bool autotune_on,
                                          const char* echunk_raw, const char* dn_k_raw) noexcept;

/// Embedded/read MSL source for moe_mpp_a10.metal (for compile-checks and parity tests).
const std::string& moe_mpp_a10_source();

/// Embedded/read MSL source for moe_mpp_a10_n16.metal (lazy opt-in planar N=16 library).
const std::string& moe_mpp_a10_n16_source();

/// Embedded/read MSL source for moe_mpp_a10_q2.metal (lazy Q2_K/IQ2_XXS/IQ2_XS/IQ2_S library).
const std::string& moe_mpp_a10_q2_source();

/// Count of planar N=16 pipelines warmed by warm_moe_mpp_a10_pipelines() (strictly 0 while gate is OFF).
size_t moe_mpp_a10_warmed_n16_pipelines_for_test() noexcept;

/// Total bytes currently allocated in MoeMppA10Scratch (strictly 0 when disabled or non-Apple10).
size_t moe_mpp_a10_scratch_allocated_bytes() noexcept;

/// Count of Q3/IQ4 pipelines warmed by warm_moe_mpp_a10_pipelines() (strictly 0 while Q3 gate is OFF).
size_t moe_mpp_a10_warmed_q3_pipelines_for_test() noexcept;

/// Pure env/override flag for STRATA_METAL_MOE_GU_F16_TN16 (before hardware/mode gating).
bool moe_gu_f16_tn16_flag_on() noexcept;

/// Test-only runtime override for STRATA_METAL_MOE_GU_F16_TN16 (-1 = env/default, 0 = off, 1 = on).
void set_metal_moe_gu_f16_tn16_for_test(int mode) noexcept;

/// Count of TN=16 GU pipelines warmed by warm_moe_mpp_a10_pipelines() (strictly 0 while TN16 gate is OFF).
size_t moe_mpp_a10_warmed_tn16_pipelines_for_test() noexcept;

/// Pure env/override flag for STRATA_METAL_MOE_GU_F16_K256 (before hardware/mode gating).
bool moe_gu_f16_k256_flag_on() noexcept;

/// Test-only runtime override for STRATA_METAL_MOE_GU_F16_K256 (-1 = env/default, 0 = off, 1 = on).
void set_metal_moe_gu_f16_k256_for_test(int mode) noexcept;

/// Count of K=256 plan+GU pipelines warmed by warm_moe_mpp_a10_pipelines() (strictly 0 while K256 gate is OFF).
size_t moe_mpp_a10_warmed_k256_pipelines_for_test() noexcept;

/// Test-only override for mode=3/4 SLC-tiled minimum token count threshold (< 0 restores default 2560).
void set_moe_mpp_a10_i8_min_n_for_test(int min_n) noexcept;

/// Test-only override for mode=4 SLC4 (max_ec_gu, want_dn_k) limits (<= 0 restores env/policy default).
void set_moe_mpp_a10_slc4_limits_for_test(int max_ec_gu, int want_dn_k) noexcept;

/// Effective per-chunk routed entry cap (n * n_used) for moe_mpp_a10 execution modes:
/// 131072 for mode >= 3 (SLC-tiled INT8) on apple10-ultra-192g+ under autotune and !FORCE_M3,
/// and 65536 everywhere else (including mode 1/2 FP16 paths and rollback states).
int moe_mpp_a10_max_ent_cap(int mode = 4) noexcept;

/// Effective per-chunk max token rows `max_n` for moe_mpp_a10: clamps `max_ent_cap` back to 65536
/// whenever `mode >= 3` falls back to `eff_mode < 3` (FP16) so FP16 fallback never exceeds 65536 entries.
int moe_mpp_a10_resolve_chunk_rows(int mode, int n_expert, int n_used, int n_embd, int n_ff,
                                   int n, bool has_xn_h_pre, bool unchunked = false,
                                   bool planar_moe_n16 = false, bool midbatch_on = false) noexcept;

/// Explicit mode launcher for parity tests and A/B benchmarks (mode in {1, 2, 3, 4}, bypasses Apple10 gate).
bool moe_mpp_a10_run_mode(int mode, const void* const* table, int gu_type, int d_type,
                          size_t up_off, size_t down_off, int n_expert, int n_used,
                          int n_embd, int n_ff, int n, float clamp_limit,
                          const float* xn, const int32_t* ids,
                          const float* d_wts, float* fo, void* stream,
                          const void* xn_h_pre = nullptr, bool add_to_out = true,
                          bool unchunked = false, bool planar_q6_n8 = false,
                          bool planar_moe_n16 = false,
                          MetalDeferredMoeCombine* defer_mc = nullptr);

/// Raw Sub-3c L1 parity helpers: dispatch baseline gather_unpadded_i8_row_{f32,h16} vs
/// 1x quant_xn_i8_row_{f32,h16} + 0-barrier gather_unpadded_i8_copy directly on caller buffers.
bool moe_mpp_a10_gather_i8_raw_for_test(const void* meta, const void* srt_tok,
                                        const void* src_x, bool from_h16,
                                        void* dst_i8, void* dst_s,
                                        void* tmp_xn_i8, void* tmp_xn_s,
                                        uint32_t n_tok, uint32_t n_ent, uint32_t cols,
                                        bool use_copy_gather, void* stream);

}  // namespace metal_detail
}  // namespace strata::poly
