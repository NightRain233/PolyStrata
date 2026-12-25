// Host-only policy helpers for Metal multi-slot batched DFlash2 (step_multi path):
//   - strict env parsing and tier-default resolution for STRATA_METAL_BATCH_DF2_MAX_ROWS
//   - RO-capacity and row-budget clamping for per-slot draft depth k_batch
//   - effective confidence-cut resolution for STRATA_POLY_BATCH_DF2_CONF_CUT
#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>

namespace strata::poly {

/// Strict base-10 positive integer parser for STRATA_METAL_BATCH_DF2_MAX_ROWS.
/// Null/empty/invalid/non-positive/overflow values fail closed to 0 (disabled).
/// Valid positive values clamp to [1, 64].
inline int parse_metal_batch_df2_max_rows(const char* raw) noexcept {
    if (!raw || raw[0] < '0' || raw[0] > '9') return 0;
    const int saved_errno = errno;
    errno = 0;
    char* end = nullptr;
    const long long val = std::strtoll(raw, &end, 10);
    const bool overflow = (errno == ERANGE);
    errno = saved_errno;
    if (overflow || end == raw || !end || *end != '\0' || val <= 0) return 0;
    return val > 64 ? 64 : static_cast<int>(val);
}

/// Resolves effective STRATA_METAL_BATCH_DF2_MAX_ROWS:
/// - Explicit non-empty env always wins via parse_metal_batch_df2_max_rows() (so "0" or invalid
///   overrides a positive tier default back to 0).
/// - Null/empty env falls back to `tier_default` (clamped to [0, 64]), unless `k_explicit` is true
///   (user explicitly set STRATA_METAL_BATCH_DF2_K), in which case the implicit tier default is bypassed (0).
inline int resolve_metal_batch_df2_max_rows(const char* raw_env, int tier_default,
                                            bool k_explicit = false) noexcept {
    if (raw_env && *raw_env) return parse_metal_batch_df2_max_rows(raw_env);
    if (k_explicit || tier_default <= 0) return 0;
    return tier_default > 64 ? 64 : tier_default;
}

/// Resolves effective confidence cutoff for Metal multi-slot batched DFlash2 drafts.
/// - When `enabled` is false (Default-OFF): strictly 0.f (no pruning).
/// - When `enabled` is true: prefers a finite positive `engine_conf_cut` (clamped to <= 1.f);
///   otherwise falls back to a finite positive `auto_fallback_cut` (clamped to <= 1.f),
///   or 0.f if neither is positive and finite.
inline float resolve_batch_df2_conf_cut(bool enabled, float engine_conf_cut,
                                        float auto_fallback_cut) noexcept {
    if (!enabled) return 0.f;
    if (std::isfinite(engine_conf_cut) && engine_conf_cut > 0.f) {
        return std::min(engine_conf_cut, 1.f);
    }
    if (std::isfinite(auto_fallback_cut) && auto_fallback_cut > 0.f) {
        return std::min(auto_fallback_cut, 1.f);
    }
    return 0.f;
}

/// Computes the per-slot draft count k_batch for Metal multi-slot batched DFlash2 (step_multi()).
/// Clamps to active RO/logits/picks capacity (step_multi_cap) and optional row budget (max_rows_budget > 0)
/// so active_slots * (1 + k_batch) never exceeds step_multi_cap.
inline constexpr int compute_metal_batch_df2_k(int active_slots, int k_env, int default_k, int step_multi_cap,
                                               int max_rows_budget, int block_cap, int max_drafts) noexcept {
    if (active_slots < 2 || step_multi_cap < active_slots || block_cap <= 0 || max_drafts <= 0) return 0;
    const int eff_rows = (max_rows_budget > 0) ? std::min(step_multi_cap, max_rows_budget) : step_multi_cap;
    if (eff_rows < active_slots) return 0;
    const int max_row_k = std::max(0, (eff_rows / active_slots) - 1);
    const int k_want = (k_env >= 0) ? k_env : default_k;
    return std::max(0, std::min({k_want, max_row_k, block_cap, max_drafts}));
}

}  // namespace strata::poly
