#pragma once

#include "poly_env.hpp"
// src/poly/split_ro_verify.hpp - Opt-in cross-stage zero-replay RO-GDN verification policy for --layer-split
// (STRATA_POLY_SPLIT_RO_VERIFY=1).
//
// Zero GPU runtime headers so CUDA, HIP, Metal, SYCL, and standalone host unit tests (poly_split_ro_verify_test)
// compile and validate the exact same opt-in parser and multi-stage coordination predicates.

#include <atomic>
#include <cstddef>
#include <cstdlib>

namespace strata::poly {

/// Strict opt-in parser for `STRATA_POLY_SPLIT_RO_VERIFY`:
/// exact `"1"` enables; nullptr, empty, `"0"`, or any other value returns false.
constexpr bool parse_split_ro_verify_env(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

inline std::atomic<int>& split_ro_verify_override_cell() noexcept {
    static std::atomic<int> cell{-1};   // -1 = env, 0 = force off, 1 = force on
    return cell;
}

/// Test hook override for STRATA_POLY_SPLIT_RO_VERIFY: -1 = read env, 0 = force off, 1 = force on.
inline void split_ro_verify_override(int mode) noexcept {
    const int normalized = (mode == 0 || mode == 1) ? mode : -1;
    split_ro_verify_override_cell().store(normalized, std::memory_order_relaxed);
}

inline bool split_ro_verify_enabled() noexcept {
    const int ov = split_ro_verify_override_cell().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    static const bool env_on = []() noexcept {
        const char* raw = strata::poly::env::env_str("STRATA_POLY_SPLIT_RO_VERIFY");
        return raw && raw[0] == '1' && parse_split_ro_verify_env(raw);
    }();
    return env_on;
#else
    return false;
#endif
}

/// Per-stage capability snapshot used to coordinate all stages of a `--layer-split` pipeline.
struct SplitRoStageState {
    bool ro_active = false;       ///< stage has active RO-GDN stash for the current window size
    bool has_recurrent = false;   ///< stage owns non-zero recurrent state (rec_dev_n_ > 0)
};

/// Pure per-stage RO-GDN verify admission predicate.
/// - Single-card (`!is_split && !has_next && !has_pass`): preserves baseline `stage_ro_active`.
/// - Multi-stage (`is_split || has_next || has_pass`): fail-closed unless `is_split`, opt-in enabled,
///   this stage is RO-ready (`stage_ro_active`), and all peer stages are coordinated (`downstream_ok`).
constexpr bool split_ro_verify_stage_ok(bool is_split,
                                        bool has_next,
                                        bool has_pass,
                                        bool opt_in_enabled,
                                        bool stage_ro_active,
                                        bool downstream_ok) noexcept {
    if (!is_split && !has_next && !has_pass) return stage_ro_active;
    return is_split && opt_in_enabled && stage_ro_active && downstream_ok;
}

/// Coordinated all-stage readiness predicate for `--layer-split`:
/// returns true iff opt-in is enabled, at least one stage has active RO-GDN verify, and every stage either
/// has active RO-GDN verify or owns zero recurrent state (`has_recurrent == false`).
constexpr bool split_ro_verify_pipeline_ready(bool opt_in_enabled,
                                              const SplitRoStageState* stages,
                                              size_t n_stages) noexcept {
    if (!opt_in_enabled || stages == nullptr || n_stages == 0) return false;
    bool any_ro_active = false;
    for (size_t i = 0; i < n_stages; ++i) {
        if (stages[i].ro_active) {
            any_ro_active = true;
        } else if (stages[i].has_recurrent) {
            return false;
        }
    }
    return any_ro_active;
}

}  // namespace strata::poly
