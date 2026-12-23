#pragma once

// src/poly/batch_df2_policy.hpp - Pure policy helpers for batch DFlash2 step_windows() gating.
//
// Zero engine or GPU dependencies so the decision logic can be unit-tested standalone across all backends.

#include <cstddef>
#include <cstring>

namespace strata::poly {

/// Truthy parser for batch DFlash2 opt-in environment flags.
/// Matches main.cpp's boolean env convention: "1", "true", "TRUE", "on", "ON", "yes", "YES".
inline bool batch_df2_env_truthy(const char* v) noexcept {
    if (!v || !*v) return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 ||
           std::strcmp(v, "ON") == 0 || std::strcmp(v, "yes") == 0 ||
           std::strcmp(v, "YES") == 0;
}

/// Minimum active decode sequence count required to enter the unified batch DFlash2 step_windows() path.
///
/// Guarantees:
/// - Default OFF (allow_single_in_prefill == false): always returns 2 (byte-identical to baseline).
/// - No active prefill (prefill_seq < 0): always returns 2 (solo non-prefill path stays untouched).
/// - Prefill batch DFlash2 disabled (allow_in_prefill == false): always returns 2 (single flag never overrides).
/// - Active prefill with both opt-ins enabled: returns 1 so a single active decode slot uses linear DFlash2
///   speculative verify during chunked prefill pauses instead of falling back to 1-token decode.
inline size_t batch_df2_min_decode_seqs(int prefill_seq, bool allow_in_prefill,
                                        bool allow_single_in_prefill) noexcept {
    return (prefill_seq >= 0 && allow_in_prefill && allow_single_in_prefill) ? 1u : 2u;
}

}  // namespace strata::poly
