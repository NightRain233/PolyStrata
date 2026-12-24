// src/poly/dense_tc_note_policy.hpp - Host-only policy for skipping DenseTc::note()
// on output.weight during Engine::upload() so DenseTc::reserve() does not pre-allocate
// unused Q8_0 transposed-scale or BF16 scratch VRAM before expert cache sizing.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace strata::poly {

enum class DenseTcNoteAction : int {
    kNoteFull = 0,
    kNoteQ8ActOnly = 1,
    kSkip = 2,
};

/// Strict opt-in parser for STRATA_POLY_DENSE_TC_SKIP_OUTPUT_NOTE.
/// Returns true only for "1", "true", "on", or "yes" (ASCII case-insensitive);
/// returns false for null, empty, or any other value.
inline bool parse_dense_tc_skip_output_note_env(const char* val) noexcept {
    if (!val || !*val) return false;
    auto ieq = [val](const char* lit) noexcept -> bool {
        std::size_t i = 0;
        for (; lit[i] != '\0'; ++i) {
            const unsigned char c = static_cast<unsigned char>(val[i]);
            if (c == '\0') return false;
            const char lo = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
            if (lo != lit[i]) return false;
        }
        return val[i] == '\0';
    };
    return ieq("1") || ieq("true") || ieq("on") || ieq("yes");
}

/// Process-cached opt-in flag from STRATA_POLY_DENSE_TC_SKIP_OUTPUT_NOTE (default OFF).
inline bool dense_tc_skip_output_note_enabled() noexcept {
    static const bool enabled = parse_dense_tc_skip_output_note_env(
        std::getenv("STRATA_POLY_DENSE_TC_SKIP_OUTPUT_NOTE"));
    return enabled;
}

/// Returns true when the engine configuration can pass enough rows to output.weight
/// in a single call to reach DenseTc (all_logits, wide speculative window, or wide batch step).
inline bool output_can_run_wide_dense_tc(bool all_logits, int opt_window, int opt_batch, int min_rows) noexcept {
    if (all_logits) return true;
    const int threshold = std::min(32, std::max(16, min_rows));
    if (opt_window >= threshold) return true;
    const int64_t max_step_rows = (static_cast<int64_t>(std::max(opt_batch, 0)) + 1) * 2;
    return max_step_rows >= threshold;
}

/// Decides how Engine::upload() should pass a dense tensor to DenseTc::note().
/// When `skip_output_note` is false, preserves the default behavior (kNoteFull).
/// When enabled:
///  - non-output tensors are always noted in full;
///  - Q8_0 (type 8) output.weight is never repacked to q8_planes and gemm_q8_0 never
///    uses q8_wscale_, so it uses kNoteQ8ActOnly when output_can_run_wide is true
///    and kSkip otherwise;
///  - non-Q8_0 output.weight uses kNoteFull when output_can_run_wide is true and
///    kSkip otherwise.
inline DenseTcNoteAction classify_dense_tc_note(std::string_view name, int ggml_type, bool output_can_run_wide,
                                                bool skip_output_note) noexcept {
    if (!skip_output_note) return DenseTcNoteAction::kNoteFull;
    if (name != "output.weight") return DenseTcNoteAction::kNoteFull;
    if (ggml_type == 8 /* GGML_TYPE_Q8_0 */) {
        return output_can_run_wide ? DenseTcNoteAction::kNoteQ8ActOnly : DenseTcNoteAction::kSkip;
    }
    return output_can_run_wide ? DenseTcNoteAction::kNoteFull : DenseTcNoteAction::kSkip;
}

}  // namespace strata::poly
