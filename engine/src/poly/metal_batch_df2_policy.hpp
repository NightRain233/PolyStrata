// Host-only policy helpers for Metal multi-slot batched DFlash2 (step_multi path):
//   - strict env parsing for STRATA_METAL_BATCH_DF2_MAX_ROWS
//   - RO-capacity and row-budget clamping for per-slot draft depth k_batch
#pragma once

#include <algorithm>
#include <cerrno>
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
