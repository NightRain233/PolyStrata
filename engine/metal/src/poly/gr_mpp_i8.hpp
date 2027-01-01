// metal/src/poly/gr_mpp_i8.hpp - Apple10 Metal 4 prefill Gated Residual acceleration (STRATA_METAL_PREFILL_A10_GR,
// STRATA_METAL_GR_PREFILL_I8, STRATA_METAL_GR_PREFILL_I8_V2):
//   1) Zero-extra-VRAM fused GR up-projection + sigmoid gate-mean via Metal 4 MPP (FP16 / INT8 V1 / INT8 V2)
//      reusing Qwen4's existing gr_lo_, gr_lo_inj_, gr_gate_, and mqx_ buffers.
//   2) 1-TG-per-row 4-stream register-resident RMSNorm (+optional residual write) -> FP16 mqx_ (and optional dual
//      Row-INT8 output via DenseI8PrequantSlot).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {
namespace metal_detail {
struct MetalHwTopo;
}  // namespace metal_detail

/// Independent env switch (STRATA_METAL_PREFILL_A10_GR, default ON when STRATA_METAL_PREFILL_A10=1 on Apple10).
/// Returns true only when metal_prefill_a10_enabled(), STRATA_METAL_PREFILL_A10_GR != 0, AND gr_mpp_i8 pipelines compile.
/// On non-Apple10 GPUs or when disabled: allocates 0 bytes and compiles 0 Metal 4 pipelines.
bool metal_prefill_a10_gr_enabled() noexcept;

/// Lossless FP16 GR up+gate-mean Metal 4 MPP gate:
/// Returns true when metal_optimize is ON, Metal4Mpp is active, STRATA_METAL_PREFILL_A10_GR != 0,
/// (metal_prefill_a10_enabled() || metal_tier_defaults_now().prefill_gr_f16), AND the FP16 GR up+gate-mean
/// pipelines compile and meet threadgroup occupancy requirements.
bool metal_prefill_gr_f16_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_PREFILL_A10_GR (-1 = env default, 0 = off, 1 = on).
void metal_prefill_a10_gr_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_GR_PREFILL_I8, default OFF):
/// Zero-barrier/zero-TGSM INT8 GR up+gate-mean (K=256) + dual-output gr_{write_}norm_half_4s_i8
/// skipping poly_half_to_i8_row via DenseI8XCache pre-quantization.
/// Returns true only when metal_prefill_a10_gr_enabled(), STRATA_METAL_GR_PREFILL_I8 == 1, AND GR INT8 pipelines compile.
bool metal_gr_prefill_i8_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_PREFILL_I8 (-1 = env default, 0 = off, 1 = on).
void metal_gr_prefill_i8_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_GR_PREFILL_I8_V2, default OFF):
/// 4-SG 64x64x256 TGSM-staged INT8 GR up+gate-mean V2 (hc_lr == 256) with 8-wide uint4 xn_h loads
/// and clamped fast::exp2 sigmoid.
/// Returns true only when metal_gr_prefill_i8_enabled(), STRATA_METAL_GR_PREFILL_I8_V2 == 1, AND V2 pipeline compiles.
bool metal_gr_prefill_i8_v2_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_PREFILL_I8_V2 (-1 = env default, 0 = off, 1 = on).
void metal_gr_prefill_i8_v2_set_override(int v) noexcept;

/// Pure hardware-tier whitelist predicate for verified Apple10 >= 64 GiB (Pro 16..24c >= 64 GiB and
/// Ultra >= 48c >= 96 GiB; non-Muse only) GR inline-inject + deferred MoE combine fusion (Sub-3a / Sub-3b).
/// Zero extrapolation: returns true strictly when autotune && !force_m3 && !is_muse_glimmer &&
/// is_apple10_verified_tier(topo). Muse-Glimmer and all other tiers (M5 16G, 48G Pro, Max, Apple9, Apple11)
/// stay byte-identical.
bool metal_gr_prefill_a10_ultra_fuse_enabled_for(const metal_detail::MetalHwTopo& topo,
                                                 bool autotune, bool force_m3,
                                                 bool is_muse_glimmer = false) noexcept;

/// Runtime gate for verified Apple10 >= 64 GiB (non-Muse) GR inline-inject + deferred MoE combine fusion
/// (Sub-3a / Sub-3b). Requires metal_gr_prefill_i8_enabled(), Metal4Mpp, the verified non-Muse Apple10 >= 64 GiB
/// tier whitelist (unless overridden for unit tests), and lazy compilation of the 16 ultra-fuse pipelines
/// (0 extra compilation on other tiers).
bool metal_gr_prefill_a10_ultra_fuse_enabled() noexcept;

/// Test-only runtime override for metal_gr_prefill_a10_ultra_fuse_enabled() (-1 = tier auto, 0 = off, 1 = on).
void metal_gr_prefill_a10_ultra_fuse_set_override(int v) noexcept;

/// Compile gr_mpp_i8 pipelines once when enabled: warms full GR FP16/INT8 pipelines when
/// metal_prefill_a10_gr_enabled(), or FP16 up+gate-mean pipelines on apple9-m4-16g when
/// metal_prefill_gr_f16_enabled(). Zero-cost immediate return when both are disabled.
/// Allocates 0 persistent GPU bytes.
void warm_gr_mpp_i8_pipelines();

/// Optional inline 4-row hc_inject specification for poly_a10_gr_{write_}norm_half_4s_i8 (Sub-3a).
struct MetalGrInlineInj {
    const void* w_down_inject = nullptr;
    int w_type = 0;
    float w_scale = 1.0f;
    int w_n_in = 0;
    int w_n_out = 0;
    int hc_lr = 0;
    float* out_inj = nullptr;
};

/// Deferred prefill routed-MoE combine state (Sub-3b): pins MoeMppA10Scratch lease across
/// layer il -> layer il+1 so next-layer poly_a10_gr_write_norm_half_4s_i8_combine consumes
/// (ye_h, pos, d_wts, sh_fo, sg) directly without running q4_shexp_gate_mul or poly_a10_moe_combine_f16.
struct MetalDeferredMoeCombine {
    bool active = false;
    const void* ye_h = nullptr;
    size_t ye_h_b = 0;
    const void* pos = nullptr;
    size_t pos_b = 0;
    const void* d_wts = nullptr;
    size_t wts_b = 0;
    float* sh_fo = nullptr;
    const float* sg = nullptr;
    int n_used = 0;
    int rows = 0;
    int n_embd = 0;
    void* stream = nullptr;
    void* lease_ctx = nullptr;
    void (*release_lease)(void*) noexcept = nullptr;

    MetalDeferredMoeCombine() = default;
    MetalDeferredMoeCombine(const MetalDeferredMoeCombine&) = delete;
    MetalDeferredMoeCombine& operator=(const MetalDeferredMoeCombine&) = delete;
    MetalDeferredMoeCombine(MetalDeferredMoeCombine&& o) noexcept
        : active(o.active), ye_h(o.ye_h), ye_h_b(o.ye_h_b), pos(o.pos), pos_b(o.pos_b),
          d_wts(o.d_wts), wts_b(o.wts_b), sh_fo(o.sh_fo), sg(o.sg),
          n_used(o.n_used), rows(o.rows), n_embd(o.n_embd), stream(o.stream),
          lease_ctx(o.lease_ctx), release_lease(o.release_lease) {
        o.clear_fields();
    }
    MetalDeferredMoeCombine& operator=(MetalDeferredMoeCombine&& o) noexcept {
        if (this != &o) {
            reset();
            active = o.active; ye_h = o.ye_h; ye_h_b = o.ye_h_b; pos = o.pos; pos_b = o.pos_b;
            d_wts = o.d_wts; wts_b = o.wts_b; sh_fo = o.sh_fo; sg = o.sg;
            n_used = o.n_used; rows = o.rows; n_embd = o.n_embd; stream = o.stream;
            lease_ctx = o.lease_ctx; release_lease = o.release_lease;
            o.clear_fields();
        }
        return *this;
    }
    ~MetalDeferredMoeCombine() { reset(); }

    void reset() noexcept {
        if (release_lease && lease_ctx) release_lease(lease_ctx);
        clear_fields();
    }

private:
    void clear_fields() noexcept {
        active = false;
        ye_h = nullptr; ye_h_b = 0;
        pos = nullptr; pos_b = 0;
        d_wts = nullptr; wts_b = 0;
        sh_fo = nullptr; sg = nullptr;
        n_used = 0; rows = 0; n_embd = 0;
        stream = nullptr;
        lease_ctx = nullptr;
        release_lease = nullptr;
    }
};

/// 1-TG-per-row 4-stream GR RMSNorm -> FP16 mq (+ optional FP32 xn or inv_out, optional inline 4-row hc_inject).
/// Returns false before dispatching if disabled or ineligible (caller falls back to legacy q4_gr_norm_half).
bool metal_gr_mpp_norm_half_4s(const float* r, const float* w_norm, float* xn, void* mq,
                               int n_embd, int hc, int rows, float eps, void* stream, float* inv = nullptr,
                               const MetalGrInlineInj* inj = nullptr, bool* inj_done = nullptr);

/// 1-TG-per-row 4-stream GR residual write + RMSNorm -> FP16 mq (+ optional FP32 xn or inv_out, optional inline inject).
/// Reads block_out once per element across all 4 streams with 1 TG barrier per row.
/// Returns false before dispatching if disabled or ineligible (caller falls back to legacy q4_gr_write_norm_half).
bool metal_gr_mpp_write_norm_half_4s(float* r, const float* block_out, const float* prev_inject,
                                     const float* w_norm, float* xn, void* mq,
                                     int n_embd, int hc, int rows, float eps, void* stream, float* inv = nullptr,
                                     const MetalGrInlineInj* inj = nullptr, bool* inj_done = nullptr);

/// Fused deferred MoE combine (sh_fo * sg + sum(ye_h * d_wts)) + 4-stream GR residual write + RMSNorm -> FP16 mq +
/// Row-INT8 (+ optional inline 4-row hc_inject). Returns false with zero side effects on r/mc if ineligible.
bool metal_gr_mpp_write_norm_half_4s_combine(float* r, const MetalDeferredMoeCombine& mc, const float* prev_inject,
                                             const float* w_norm, float* xn, void* mq,
                                             int n_embd, int hc, int rows, float eps, void* stream,
                                             float* inv = nullptr, const MetalGrInlineInj* inj = nullptr,
                                             bool* inj_done = nullptr);

/// Zero-TGSM shared-expert scalar gate sigmoid: sg_out[t] = sigmoid(dot(w_gate, xn[t])) without touching fo_.
bool metal_gr_shexp_gate_sig_f32(const float* w_gate, const float* xn, float* sg_out,
                                 int n_embd, int rows, void* stream);

/// Fail-safe flush for an unconsumed MetalDeferredMoeCombine: materializes
/// mc.sh_fo = mc.sh_fo * mc.sg + sum(mc.ye_h * mc.d_wts) and releases the scratch lease.
void metal_gr_flush_deferred_moe_combine(MetalDeferredMoeCombine& mc);

/// Shared prefill GR MPP up+gate-mean eligibility helper (keeps Qwen4::gr_finish compact).
bool metal_gr_mpp_up_can_run(bool metal_optimize, bool held_ok, const void* out_xq,
                             int hc, const void* w_up_p, float w_up_scale, uint32_t w_up_type,
                             int w_up_n_in, int w_up_n_out, int hc_lr, int hc_dim, int n_embd,
                             int n, int stage_rows, const void* gr_lo, const void* gr_lo_inj,
                             const void* gr_gate, const void* mqx, const void* out_mixed) noexcept;

/// Zero-extra-VRAM fused GR (split+)SiLU + Q8_0 / TileQ8_0_K8 dequant(w_up) + Metal 4 MPP up+gate-mean.
/// - has_split == true: reads FP32 lo_in[rows, hc_lr + hc], writes optional out_inj[rows, hc] and lo into lo_h_scratch.
/// - has_split == false: reads FP32 lo_in[rows, hc_lr], writes lo into lo_h_scratch (must not alias lo_in).
/// - w_up_q8: Q8_0 or TileQ8_0_K8 weights [4 * n_embd, hc_lr]; dequantized into w_up_h_scratch (reuses gr_gate_; requires 2*rows >= hc_lr).
/// - xn_h: FP16 normalized streams [rows, 4, n_embd] (reuses mqx_ left intact after lin(w.down_inject / w.down)).
/// Returns false before dispatching anything if disabled or any precondition fails.
bool metal_gr_mpp_up_gate_mean(bool has_split, const float* lo_in, void* lo_h_scratch, float* out_inj,
                               const void* w_up_q8, void* w_up_h_scratch, const void* xn_h,
                               float* out_mixed, int n_embd, int hc, int hc_lr, int rows, void* stream);

namespace metal_detail {

/// Embedded/read MSL source for gr_mpp_i8.metal (for compile-checks and parity tests).
const std::string& gr_mpp_i8_source();

/// Pure env/override check for STRATA_METAL_PREFILL_A10_GR (independent of PREFILL_A10 master / Apple10).
bool prefill_a10_gr_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_GR_PREFILL_I8 (independent of PREFILL_A10 / GR master).
bool gr_prefill_i8_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_GR_PREFILL_I8_V2 (independent of PREFILL_A10 / GR / GR_I8 master).
bool gr_prefill_i8_v2_flag_on() noexcept;

/// Direct raw launchers for unit parity tests & micro-benchmarks (bypass Apple10 policy gate).
void gr_mpp_norm_half_4s_raw(const float* r, const float* w_norm, float* xn, void* mq,
                             int n_embd, int rows, float eps, void* stream, float* inv = nullptr);
void gr_mpp_write_norm_half_4s_raw(float* r, const float* block_out, const float* prev_inject,
                                   const float* w_norm, float* xn, void* mq,
                                   int n_embd, int rows, float eps, void* stream, float* inv = nullptr);
void gr_mpp_norm_half_4s_i8_raw(const float* r, const float* w_norm, float* xn, void* mq,
                                void* x_i8, void* xs, int n_embd, int rows, float eps, void* stream,
                                float* inv = nullptr);
void gr_mpp_write_norm_half_4s_i8_raw(float* r, const float* block_out, const float* prev_inject,
                                      const float* w_norm, float* xn, void* mq, void* x_i8, void* xs,
                                      int n_embd, int rows, float eps, void* stream, float* inv = nullptr);
void gr_mpp_norm_half_4s_i8_inj_raw(const float* r, const float* w_norm, float* xn, void* mq,
                                    void* x_i8, void* xs, const MetalGrInlineInj& inj, bool is_k8,
                                    int n_embd, int rows, float eps, void* stream, float* inv = nullptr);
void gr_mpp_write_norm_half_4s_i8_inj_raw(float* r, const float* block_out, const float* prev_inject,
                                          const float* w_norm, float* xn, void* mq, void* x_i8, void* xs,
                                          const MetalGrInlineInj& inj, bool is_k8,
                                          int n_embd, int rows, float eps, void* stream, float* inv = nullptr);
void gr_mpp_write_norm_half_4s_i8_combine_raw(float* r, const MetalDeferredMoeCombine& mc,
                                              const float* prev_inject, const float* w_norm, float* xn, void* mq,
                                              void* x_i8, void* xs, const MetalGrInlineInj* inj, bool is_k8,
                                              int n_embd, int rows, float eps, void* stream, float* inv = nullptr);
void gr_mpp_shexp_gate_sig_f32_raw(const float* w_gate, const float* xn, float* sg_out,
                                   int n_embd, int rows, void* stream);
void gr_mpp_moe_combine_f16_sg_raw(const void* ye_h, size_t ye_h_b, const void* pos, size_t pos_b,
                                   const void* d_wts, size_t wts_b, const float* sg, float* fo,
                                   int n_embd, int n_used, int rows, void* stream);
void gr_mpp_split_silu_h_raw(const float* lo_inj, void* lo_h, float* out_inj,
                             int hc_lr, int hc, int rows, void* stream);
void gr_mpp_silu_h_raw(const float* lo, void* lo_h,
                       int hc_lr, int hc, int rows, void* stream);
void gr_mpp_dequant_q8_0_to_half_raw(const void* w_q8, void* dst_h,
                                     int no, int ni, void* stream);
void gr_mpp_up_gate_mean_f16_raw(const void* lo_h, const void* w_up_h, const void* xn_h,
                                 float* out_mixed, int n_embd, int hc_lr, int rows, void* stream);
void gr_mpp_up_gate_mean_f16_64x64_raw(const void* lo_h, const void* w_up_h, const void* xn_h,
                                       float* out_mixed, int n_embd, int hc_lr, int rows, void* stream);
void gr_mpp_split_silu_i8_k256_raw(const float* lo_inj, void* lo_i8, void* lo_s, float* out_inj,
                                   int hc_lr, int hc, int rows, void* stream);
void gr_mpp_silu_i8_k256_raw(const float* lo, void* lo_i8, void* lo_s,
                             int hc_lr, int hc, int rows, void* stream);
void gr_mpp_dequant_q8_0_to_i8_k256_raw(const void* w_q8, void* dst_i8, void* dst_s,
                                        int no, int ni, void* stream, bool is_k8 = false);
void gr_mpp_up_gate_mean_i8_raw(const void* lo_i8, const void* lo_s, const void* w_up_i8, const void* w_up_s,
                                const void* xn_h, float* out_mixed, int n_embd, int hc_lr, int rows, void* stream);
void gr_mpp_up_gate_mean_i8_v2_raw(const void* lo_i8, const void* lo_s, const void* w_up_i8, const void* w_up_s,
                                   const void* xn_h, float* out_mixed, int n_embd, int hc_lr, int rows, void* stream);

}  // namespace metal_detail
}  // namespace strata::poly
