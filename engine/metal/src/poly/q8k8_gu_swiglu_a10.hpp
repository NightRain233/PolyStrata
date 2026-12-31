// metal/src/poly/q8k8_gu_swiglu_a10.hpp - Standalone Apple10 Metal 4 fused TileQ8_0_K8
// Gate+Up+SwiGLU -> FP16 kernel for shared-expert FFN waves (STRATA_METAL_Q8K8_GU_SWIGLU, default ON on Apple10).
// Eliminates separate sh_gate + sh_up DRAM writes (g_, u_), cuts ffn_xh reads in half, removes the
// standalone poly_a10_swiglu_to_half dispatch, and allows sh_down to overlap route_group_desc in Wave 2.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Gate (STRATA_METAL_Q8K8_GU_SWIGLU, tri-state -1=auto/0=off/1=on; default ON on Apple10 Metal 4
/// when metal_dense_a10_enabled() is true, OFF elsewhere).
/// When disabled or ineligible: compiles 0 pipelines and allocates 0 GPU bytes.
bool metal_q8k8_gu_swiglu_a10_enabled() noexcept;

/// Test-only runtime override (-1 = env default, 0 = off, 1 = on).
void metal_q8k8_gu_swiglu_a10_set_override(int v) noexcept;

/// Eagerly compile pipelines and pre-warm scratch when enabled (no-op with 0 allocations when OFF).
void warm_q8k8_gu_swiglu_a10_pipelines();

/// True iff (w_gate, w_up) are both registered TileQ8_0_K8 tensors matching [n_ff, ni] and
/// geometry fits the fused Gate+Up+SwiGLU -> FP16 path (rows in [1, 32], ni >= 512 && ni % 256 == 0).
bool metal_q8k8_gu_swiglu_a10_fits(int gate_type, const void* w_gate,
                                   int up_type, const void* w_up,
                                   int ni, int n_ff, int rows) noexcept;

/// Compute dst_h = half(clamp(silu(x_h @ w_gate^T) * (x_h @ w_up^T))) in a single fused dispatch.
/// Returns device pointer to internal FP16 scratch [rows, n_ff], or nullptr on fallback.
void* metal_q8k8_gu_swiglu_a10_f16(const void* w_gate, const void* w_up, const void* x_h,
                                   int ni, int n_ff, int rows, float clamp_limit, void* stream);

namespace metal_detail {

/// Read MSL source for q8k8_gu_swiglu_a10.metal (for compile-checks and parity tests).
const std::string& q8k8_gu_swiglu_a10_source();

/// Pure env/override flag state (for policy tests on all Macs).
bool q8k8_gu_swiglu_a10_flag_on() noexcept;

/// Total GPU scratch bytes allocated by q8k8_gu_swiglu_a10 (0 when unused/disabled).
size_t q8k8_gu_swiglu_a10_scratch_allocated_bytes() noexcept;

/// Raw launcher writing directly to caller-supplied FP16 buffer dst_h [rows, n_ff] (for L1 parity tests).
bool q8k8_gu_swiglu_a10_raw(const void* w_gate, const void* w_up, const void* x_h, void* dst_h,
                            int ni, int n_ff, int rows, float clamp_limit, void* stream);

}  // namespace metal_detail
}  // namespace strata::poly
