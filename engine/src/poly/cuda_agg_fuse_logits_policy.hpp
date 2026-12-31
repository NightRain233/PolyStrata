#pragma once
// src/poly/cuda_agg_fuse_logits_policy.hpp - Pure C++17 policy predicates for fusing
// single-sequence `want_last_logits=true` into partial-cache CUDA `cuda_agg` prefill.
//
// Zero CUDA/HIP/Windows/heavy headers so all backends and standalone host unit tests
// share the exact constexpr gating logic.

#include "cuda_moe_agg.hpp"

namespace strata::poly {

/// Compile-time backend gate: strictly CUDA only. Metal, HIP, and SYCL stay 100% byte-identical.
inline constexpr bool kCudaAggFuseLastLogitsBackend =
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    true;
#else
    false;
#endif

struct CudaAggFuseLogitsInputs {
    bool backend_cuda = kCudaAggFuseLastLogitsBackend;
    bool next = false;
    bool split = false;
    bool dump = false;
    bool pass = false;
    bool block_pass = false;
    bool moe_tiles = false;
    bool cuda_agg_layers_ok = false;
    bool cuda_moe_agg_enabled = false;
    bool vmm = false;
    bool supports_moe_agg = false;
    bool all_cached = false;
    bool reads_by_layer = true;
    bool no_carry = true;         // carry_rows() == 0
    bool no_gelu = true;          // !gelu_
    bool no_situ = true;          // situ_beta_ <= 0.f
    bool has_moe_routing = true;  // n_used_ > 0 && n_expert_ > 0
};

/// True iff single-sequence partial-cache CUDA `read(..., want_last_logits=true)` may fuse the final
/// prompt token's FP32 logits directly inside `cuda_agg` (falling back cleanly to call-major `eval()`
/// whenever a specific read is too short or otherwise ineligible for `cuda_agg`).
///
/// Guarantees:
/// - Always false on Metal, HIP, and SYCL (`backend_cuda == false`).
/// - Always false on `all_cached == true` (handled by the existing `all_cached()` fast path).
/// - Always false when `STRATA_CUDA_AUTOTUNE=0` (or explicit env) disables `cuda_moe_agg_enabled`.
/// - Always false on multi-card (`next` / `split` / `pass` / `block_pass`), `--dump`, or
///   non-`cuda_agg` architectures/activations (`!reads_by_layer`, `carry_rows() > 0`, `gelu_`,
///   `situ_beta_ > 0`, or missing MoE routing).
constexpr bool cuda_agg_can_read_with_logits(bool next, bool split, bool dump, bool pass, bool block_pass,
                                             bool moe_tiles, bool cuda_agg_layers_ok,
                                             bool cuda_moe_agg_enabled, bool vmm, bool supports_moe_agg,
                                             bool all_cached,
                                             bool backend_cuda = kCudaAggFuseLastLogitsBackend,
                                             bool reads_by_layer = true, bool no_carry = true,
                                             bool no_gelu = true, bool no_situ = true,
                                             bool has_moe_routing = true) noexcept {
    return backend_cuda && !next && !split && !dump && !pass && !block_pass && moe_tiles &&
           cuda_agg_layers_ok && reads_by_layer && no_carry && no_gelu && no_situ && has_moe_routing &&
           cuda_agg_should_use_for_residency(cuda_moe_agg_enabled && vmm && supports_moe_agg, all_cached);
}

constexpr bool cuda_agg_can_read_with_logits(const CudaAggFuseLogitsInputs& in) noexcept {
    return cuda_agg_can_read_with_logits(in.next, in.split, in.dump, in.pass, in.block_pass, in.moe_tiles,
                                         in.cuda_agg_layers_ok, in.cuda_moe_agg_enabled, in.vmm,
                                         in.supports_moe_agg, in.all_cached, in.backend_cuda,
                                         in.reads_by_layer, in.no_carry, in.no_gelu, in.no_situ,
                                         in.has_moe_routing);
}

/// Combined non-Metal/non-SYCL `Engine::can_read_with_logits()` decision:
/// preserves the existing `all_cached()` rule verbatim on both CUDA and HIP, and enables partial-cache
/// `cuda_agg` last-token logits fusion strictly on CUDA (`backend_cuda == true`).
constexpr bool cuda_or_hip_can_read_with_logits(const CudaAggFuseLogitsInputs& in) noexcept {
    const bool all_cached_fast =
        !in.next && !in.split && in.all_cached &&
        !cuda_agg_should_use_for_residency(in.cuda_moe_agg_enabled && in.vmm && in.supports_moe_agg, in.all_cached);
    return all_cached_fast || cuda_agg_can_read_with_logits(in);
}

/// True iff `cuda_agg_shape_ok` accepts `(want_last_logits, n_co)` on the active backend.
/// On CUDA: allows `want_last_logits` when `n_co == 0` (BCO `n_co > 0` stays excluded).
/// On Metal/HIP/SYCL: requires `!want_last_logits` (byte-identical to baseline).
constexpr bool cuda_agg_allows_want_last_logits(bool want_last_logits, int n_co,
                                                bool backend_cuda = kCudaAggFuseLastLogitsBackend) noexcept {
    return !want_last_logits || (backend_cuda && n_co == 0);
}

/// True iff `Engine::read()`'s call-major `eval()` branch must trigger due to `want_last_logits`.
/// On CUDA: routes to call-major `eval()` whenever `want_last_logits && !cuda_agg_plan_ok` (e.g. short
/// prompts `n <= rows_`, `n == 1`, non-agg plan); otherwise enters `cuda_agg`.
/// On Metal/HIP/SYCL: always routes `want_last_logits` to call-major `eval()` (byte-identical).
constexpr bool cuda_agg_call_major_for_logits(bool want_last_logits, bool cuda_agg_plan_ok,
                                              bool backend_cuda = kCudaAggFuseLastLogitsBackend) noexcept {
    return want_last_logits && !(backend_cuda && cuda_agg_plan_ok);
}

/// True iff the final pack of the final turn inside CUDA `read()` should emit next-token FP32 logits.
/// Fires at most once per `read()`, strictly for `want_last_logits && n_co == 0 && k == turns - 1 && p == n_packs - 1`.
constexpr bool cuda_agg_should_emit_last_logits(bool want_last_logits, int n_co, int k, int turns, int p,
                                                int n_packs,
                                                bool backend_cuda = kCudaAggFuseLastLogitsBackend) noexcept {
    return backend_cuda && want_last_logits && n_co == 0 && turns > 0 && n_packs > 0 &&
           k == turns - 1 && p == n_packs - 1;
}

}  // namespace strata::poly
