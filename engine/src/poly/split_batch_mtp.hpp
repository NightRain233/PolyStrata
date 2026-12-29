// src/poly/split_batch_mtp.hpp - Pure-C++17 opt-in policy for cross-stage --batch-mtp speculative batching
// under --layer-split (STRATA_POLY_SPLIT_BATCH_MTP=1, default OFF).
#pragma once

#include "poly_env.hpp"

#include <atomic>
#include <cstdlib>

namespace strata::poly {

/// Strict opt-in env parser: exact "1" enables; unset, empty, or any other value returns false.
inline constexpr bool parse_split_batch_mtp_env(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

namespace detail {
inline std::atomic<int>& split_batch_mtp_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
}  // namespace detail

/// Test override for STRATA_POLY_SPLIT_BATCH_MTP (-1 = read env, 0 = force off, 1 = force on;
/// any value outside {0, 1} normalizes to -1).
inline void split_batch_mtp_override(int mode) noexcept {
    const int normalized = (mode == 0 || mode == 1) ? mode : -1;
    detail::split_batch_mtp_override_ref().store(normalized, std::memory_order_relaxed);
}

/// True when STRATA_POLY_SPLIT_BATCH_MTP=1 on CUDA/HIP (default OFF; always false from env on Metal/SYCL;
/// overridable in tests via split_batch_mtp_override()).
inline bool split_batch_mtp_enabled() noexcept {
    const int ov = detail::split_batch_mtp_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    static const bool env_on = []() noexcept {
        const char* v = strata::poly::env::env_str("STRATA_POLY_SPLIT_BATCH_MTP");
        return v && v[0] == '1' && parse_split_batch_mtp_env(v);
    }();
    return env_on;
#else
    return false;
#endif
}

/// Pure allocation predicate for non-last --layer-split stages during Engine::alloc().
/// Non-last stages need per-sequence rollback snapshots (step_snap_) and 2x step position/at_ buffers,
/// never step_h_/h_guesses_/2x wlogits_.
inline constexpr bool split_stage_needs_step_snap(bool split, bool has_downstream_stage, bool split_batch_mtp_on,
                                                  bool split_has_draft, bool batch_mtp_on, int opt_batch,
                                                  bool batch_heads, bool rec_snap_ok) noexcept {
    return split && has_downstream_stage && split_batch_mtp_on && split_has_draft && batch_mtp_on && opt_batch > 0 &&
           batch_heads && rec_snap_ok;
}

/// Pure eligibility predicate for Engine::steps_guesses() when split_ is true.
/// - Default OFF (!split_batch_mtp_on): always false (byte-identical to baseline).
/// - Non-last stage (has_next == true): requires batch_mtp_on, batch_heads, rec_snap_ok, and downstream_eligible.
/// - Last stage (has_next == false): requires batch_mtp_on, batch_heads, rec_snap_ok, draft, block_layer, has_step_h,
///   and block_guess_ok (does not reject pass_ != nullptr, which is active during Stage 1 step_impl()).
inline constexpr bool split_steps_guesses_eligible(bool split_batch_mtp_on, bool has_next, bool batch_mtp_on,
                                                   bool batch_heads, bool rec_snap_ok, bool downstream_eligible,
                                                   bool draft, bool block_layer, bool has_step_h,
                                                   bool block_guess_ok) noexcept {
    if (!split_batch_mtp_on || !batch_mtp_on || !batch_heads || !rec_snap_ok) return false;
    if (has_next) return downstream_eligible;
    return draft && block_layer && has_step_h && block_guess_ok;
}

}  // namespace strata::poly
