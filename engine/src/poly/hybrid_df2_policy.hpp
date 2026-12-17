#pragma once

#include <cctype>
#include <string>

namespace strata::poly::detail {

/// Tri-state parser for STRATA_POLY_HYBRID_DF2:
/// - unset / empty: true (auto-enable Hybrid DFlash2 when --batch > 0 --dflash2 is passed)
/// - 0 / off / false / no: false (disable DFlash2 in --batch > 0; embedded MTP still runs when enabled)
/// - 1 / on / true / yes: true
inline bool parse_hybrid_df2_env(const char* v) noexcept {
    if (!v || !*v) return true;
    std::string s(v);
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "0" || s == "off" || s == "false" || s == "no") return false;
    if (s == "1" || s == "on" || s == "true" || s == "yes") return true;
    return true;
}

/// Whether Engine::load_shape() must keep the embedded MTP block (blk.40) loaded when an external
/// block drafter (--dflash2) is configured. Always true for --batch > 0 && !split && batch_mtp_enabled
/// regardless of STRATA_POLY_HYBRID_DF2 so both Hybrid DFlash2 (unset/1) and --batch-mtp fallback (=0)
/// keep speculation active instead of falling into silent zero speculation.
inline bool keep_embedded_draft_for_batch(int opt_batch, bool split, bool ext_block_drafter,
                                          bool batch_mtp_en) noexcept {
    return opt_batch > 0 && !split && ext_block_drafter && batch_mtp_en;
}

/// Whether Qwen4::load_block_drafter() allows loading DFlash2 under the current split/batch/hybrid config.
inline bool allow_dflash2_drafter(bool split, int opt_batch, bool hybrid_en) noexcept {
    return !split && (opt_batch <= 0 || hybrid_en);
}

/// Narrow gate for metal_zero_blit_picks()'s Hybrid DFlash2 term so non-DFlash2 or batch==0 runs stay untouched.
inline bool zero_blit_for_hybrid_df2(bool hybrid_en, int opt_batch, bool has_draft_model) noexcept {
    return hybrid_en && opt_batch > 0 && has_draft_model;
}

}  // namespace strata::poly::detail
