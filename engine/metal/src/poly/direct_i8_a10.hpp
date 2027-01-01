// metal/src/poly/direct_i8_a10.hpp - Verified Apple10 >= 64 GiB (non-Muse) zero-copy direct-INT8
// prefill policy and fused direct-INT8 producers (QSA mul_sigmoid -> B.wo, ShExp swiglu_clamp -> L.sh_down).
// Zero new STRATA_* env vars: strictly gated on is_apple10_verified_tier(hw_topo()) &&
// !metal_muse_glimmer_active() && metal_autotune_enabled() && !metal_force_m3_enabled(),
// with a C++ test-only override hook.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// True iff zero-copy direct-INT8 prefill (Sub-3c MoE 1x quant+copy gather and Sub-3d
/// GDN/QSA/ShExp direct-INT8 producers) is active on this host (verified Apple10 >= 64 GiB,
/// non-Muse only). Honors STRATA_METAL_AUTOTUNE=0 and STRATA_METAL_FORCE_M3=1 rollback;
/// Muse-Glimmer and unmeasured tiers return false.
bool metal_a10_direct_i8_prefill_enabled() noexcept;

/// Test-only runtime override for metal_a10_direct_i8_prefill_enabled():
/// -1 = hardware-tier policy default, 0 = force off, 1 = force on.
void set_metal_a10_direct_i8_prefill_for_test(int mode) noexcept;

/// Pre-warm direct_i8_a10.metal pipelines when metal_a10_direct_i8_prefill_enabled() is true.
/// Zero-cost immediate return (0 pipelines compiled, 0 bytes allocated) when disabled.
void warm_direct_i8_a10_pipelines();

/// Sub-3d-2 (QSA): Fused `att * sigmoid(qg_gate)` -> per-row INT8 in leased DqStore -> DenseI8 GEMM `B.wo`.
/// Strictly read-only on `att` and `qg_gate` (skips FP32 `att_` write and `poly_f32_to_i8_row`).
/// Fail-closed: returns false with zero side effects on `att`/`qg_gate` when disabled, ineligible,
/// misaligned, `w_scale != 1.0f`, or if DenseI8 preconditions fail.
bool metal_direct_i8_mul_sigmoid_wo(const float* att, const float* qg_gate,
                                    int head_dim, int n_head, int rows,
                                    const void* w, int w_type, int w_n_out, int w_n_in, float w_scale,
                                    float* out, void* stream) noexcept;

/// Sub-3d-3 (ShExp): Fused `silu(min(g, lim)) * clamp(u, -lim, lim)` -> per-row INT8 in leased DqStore
/// -> DenseI8 GEMM `L.sh_down`. Strictly read-only on `g` and `u` (skips FP16 `mqx_` write and
/// `poly_half_to_i8_row`). Fail-closed: returns false cleanly when disabled, ineligible, or `w_scale != 1.0f`.
bool metal_direct_i8_swiglu_down(const float* g, const float* u, int n_ff, int rows, float limit,
                                 const void* w, int w_type, int w_n_out, int w_n_in, float w_scale,
                                 float* out, void* stream) noexcept;

/// Sub-3c + 3d (ShExp Gate+Up -> MoE DenseI8XCache reuse): Direct FP32 -> per-row INT8 GEMM for
/// `L.sh_gate` and `L.sh_up` at `rows > 512`, eliminating `poly_tohalf(xn -> mqx)` and
/// `poly_half_to_i8_row(mqx -> x_i8)` and seeding DenseI8XCache with `src_f32 = xn_f32` (preserved
/// across `metal_direct_i8_swiglu_down` so `metal_moe_mpp_a10_run` borrows `(x_i8, xs)` with 0 quant).
bool metal_direct_i8_shexp_gu_f32(const void* w_gate, int type_gate,
                                  const void* w_up, int type_up,
                                  int n_out_gate, int n_out_up, int n_in,
                                  const float* xn_f32, int rows,
                                  float* g, float* u, void* stream) noexcept;

namespace metal_detail {

/// Embedded/read MSL source for direct_i8_a10.metal (for compile-checks and parity tests).
const std::string& direct_i8_a10_source();

/// Raw kernel launchers for L1 parity unit tests (bypass hardware-tier policy gate).
bool direct_i8_mul_sigmoid_to_i8_raw(const float* att, const float* qg_gate,
                                     void* dst_i8, void* dst_s,
                                     int head_dim, int n_head, int rows, void* stream);

bool direct_i8_swiglu_clamp_to_i8_raw(const float* g, const float* u,
                                      void* dst_i8, void* dst_s,
                                      int cols, int rows, float limit, void* stream);

}  // namespace metal_detail
}  // namespace strata::poly
