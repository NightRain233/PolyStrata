// src/poly/split_step_graph.hpp - Opt-in policy and eligibility helpers for layer-split
// step_picks() propagation, Stage 0 whole-stage step CUDA/HIP graph capture/replay, and
// zero-copy pinned pass_ H2D DMA hand-off in Engine::step_impl().
//
// Controlled by STRATA_POLY_SPLIT_WHOLE_STEP (default OFF; exact "1" enables on CUDA/HIP).
// Zero engine or GPU runtime dependencies so the decision logic can be unit-tested standalone
// across all backends.
#pragma once

#include "poly_env.hpp"

#include <atomic>
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include <cstdlib>
#endif

namespace strata::poly {

namespace detail {

inline std::atomic<int>& split_whole_step_override_slot() noexcept {
    static std::atomic<int> v{-1};
    return v;
}

}  // namespace detail

/// True on backends that support opt-in layer-split whole-step optimizations (CUDA and HIP only).
inline constexpr bool split_whole_step_backend_supported() noexcept {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    return false;
#else
    return true;
#endif
}

/// Strict opt-in parser for `STRATA_POLY_SPLIT_WHOLE_STEP`:
/// only exact `"1"` enables; nullptr, empty, `"0"`, `"true"`, `"2"`, or any other value returns false.
inline bool parse_split_whole_step_env(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

/// Thread-safe test override for `split_whole_step_enabled()`:
/// -1 = read env, 0 = force off, 1 = force on.
inline void split_whole_step_override(int mode) noexcept {
    detail::split_whole_step_override_slot().store(mode, std::memory_order_relaxed);
}

/// True iff opt-in layer-split whole-step optimizations (`STRATA_POLY_SPLIT_WHOLE_STEP=1`) are active.
/// Always false by default (env unset or != "1"), and false on Metal/SYCL unless overridden for tests.
inline bool split_whole_step_enabled() noexcept {
    const int ov = detail::split_whole_step_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    return false;
#else
    static const bool env_on = parse_split_whole_step_env(strata::poly::env::env_str("STRATA_POLY_SPLIT_WHOLE_STEP"));
    return env_on;
#endif
}

/// True iff `Engine::step_picks()` on a non-last layer-split stage should forward to `next_->step_picks()`
/// so the final stage computes GPU argmax picks instead of copying full logits D2H (CUDA/HIP only).
inline constexpr bool split_step_picks_propagate(bool has_next, bool enabled) noexcept {
    return split_whole_step_backend_supported() && has_next && enabled;
}

/// True iff `Engine::step_impl()` may attempt whole-stage graph capture/replay over `[lo_, hi_)`.
/// Single-card and last-stage calls (`!has_next`) preserve baseline eligibility regardless of `enabled`;
/// earlier layer-split stages (`has_next`) require CUDA/HIP and `enabled`.
inline constexpr bool split_stage_whole_step_eligible(bool replay, bool card, bool batch_heads,
                                                      bool has_next, bool enabled) noexcept {
    return replay && card && batch_heads &&
           (!has_next || (split_whole_step_backend_supported() && enabled));
}

/// True iff a downstream layer-split stage (`has_pass`) in `Engine::step_impl()` may copy directly
/// from the pinned `pass_` host buffer to device `r_` via `cudaMemcpyAsync` H2D DMA instead of
/// staging through a host `std::memcpy` into `h_r_` (CUDA/HIP only).
inline constexpr bool split_step_zero_copy_pass(bool has_pass, bool enabled) noexcept {
    return split_whole_step_backend_supported() && has_pass && enabled;
}

}  // namespace strata::poly
