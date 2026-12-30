// src/poly/gdn_step_adjoint.hpp - Opt-in policy and eligibility helpers for routing Qwen4::gdn()
// multi-sequence step verify (`gdn_ro_step_fits`) through Apple10 read-only adjoint GDN decode.
// Controlled by STRATA_METAL_GDN_STEP_ADJOINT (default OFF / 0).
#pragma once

#include <atomic>
#include <cstddef>
#if defined(STRATA_GPU_METAL)
#include "../../metal/src/poly/hw_topo.hpp"
#include <cstdlib>
#endif

namespace strata::poly {

namespace detail {

inline std::atomic<int>& gdn_step_adjoint_override_slot() noexcept {
    static std::atomic<int> v{-1};
    return v;
}

}  // namespace detail

/// Parse STRATA_METAL_GDN_STEP_ADJOINT value (default OFF; only ASCII case-insensitive "1", "true", "on" enable).
inline bool parse_gdn_step_adjoint_env(const char* raw) noexcept {
    if (!raw || !*raw) return false;
    auto eq_ci = [raw](const char* lit) noexcept -> bool {
        size_t i = 0;
        for (; lit[i] != '\0'; ++i) {
            unsigned char c = static_cast<unsigned char>(raw[i]);
            if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c + ('a' - 'A'));
            if (c != static_cast<unsigned char>(lit[i])) return false;
        }
        return raw[i] == '\0';
    };
    return eq_ci("1") || eq_ci("true") || eq_ci("on");
}

/// Test-only runtime override for STRATA_METAL_GDN_STEP_ADJOINT (-1 = env default, 0 = off, 1 = on).
inline void set_gdn_step_adjoint_for_test(int v) noexcept {
    detail::gdn_step_adjoint_override_slot().store(v, std::memory_order_relaxed);
}

/// True iff opt-in step-verify GDN adjoint routing is enabled (always false on non-Metal when override < 0).
inline bool gdn_step_adjoint_enabled() noexcept {
    const int ov = detail::gdn_step_adjoint_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
#if defined(STRATA_GPU_METAL)
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_STEP_ADJOINT");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().gdn_step_adjoint;
#else
    return false;
#endif
}

/// Pure B.wo eligibility predicate matching the Metal RO-GDN direct-FP16 output guard contract in Qwen4::gdn()
/// so lin_half(B.wo, ..., wo_xh) never falls back to pre-RMSNorm gated_. On Metal, `rows_lt_stage` (rows_ok)
/// allows up to n <= 64 when the caller concurrently verifies `wo_accepts_a10_half(B.wo, n)` for n >= kStageRows.
inline constexpr bool gdn_step_adjoint_wo_eligible(bool metal_optimize, bool rows_lt_stage, bool q_wo, bool dump,
                                                   bool wo_valid, float wo_scale,
                                                   int wo_n_in, int wo_n_out,
                                                   int d_inner, int n_embd,
                                                   bool dense_fits,
                                                   bool seqs_adjoint_enabled) noexcept {
    return metal_optimize && rows_lt_stage && !q_wo && !dump && wo_valid && wo_scale == 1.0f &&
           wo_n_in == d_inner && wo_n_out == n_embd &&
           dense_fits && seqs_adjoint_enabled;
}

}  // namespace strata::poly
