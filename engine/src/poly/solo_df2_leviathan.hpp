// src/poly/solo_df2_leviathan.hpp - Pure helpers for solo DFlash2 + Leviathan D-cut & verification accounting.
#pragma once

#include "poly_env.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::poly {

/// Parse STRATA_POLY_LEVIATHAN_DCUT (opt-in, default OFF):
/// - nullptr, empty, or whitespace-only -> false
/// - explicit "1", "on", "true", or "yes" (case-insensitive, optional surrounding ASCII whitespace) -> true
/// - any other value (including "0", "off", "false", "no", unknown/long strings) -> false
inline bool parse_leviathan_dcut_env(const char* raw) noexcept {
    if (!raw) return false;
    auto is_space = [](unsigned char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (*raw && is_space(static_cast<unsigned char>(*raw))) ++raw;
    const char* end = raw;
    while (*end) ++end;
    while (end > raw && is_space(static_cast<unsigned char>(end[-1]))) --end;
    const size_t len = static_cast<size_t>(end - raw);
    if (len == 0 || len >= 16) return false;

    char buf[16];
    for (size_t i = 0; i < len; ++i) {
        const char c = raw[i];
        buf[i] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    }
    buf[len] = '\0';
    return std::strcmp(buf, "1") == 0 || std::strcmp(buf, "on") == 0 ||
           std::strcmp(buf, "true") == 0 || std::strcmp(buf, "yes") == 0;
}

/// Process-wide opt-in switch for AngelSpec D-cut under --leviathan (STRATA_POLY_LEVIATHAN_DCUT, default OFF).
inline bool leviathan_dcut_enabled() noexcept {
    static const bool on = parse_leviathan_dcut_env(strata::poly::env::env_str("STRATA_POLY_LEVIATHAN_DCUT"));
    return on;
}

/// Decide whether AngelSpec D-cut (`Guesses::choose_block`) runs for 1-shot block drafting.
/// Default T=0 (`use_leviathan == false`) is identical to `guesses_at_once && !is_dmtp_active && dcut_enabled`.
inline bool should_use_solo_dcut(bool guesses_at_once, bool is_dmtp_active, bool use_leviathan,
                                 bool dcut_enabled, bool leviathan_dcut_enabled) noexcept {
    return guesses_at_once && !is_dmtp_active && dcut_enabled && (!use_leviathan || leviathan_dcut_enabled);
}

struct SoloDf2LeviathanResult {
    int32_t next_token = 0;
    int kept_n = 1;
    int right = 0;
    int acc_step = 0;
    bool more = true;
    bool any_override = false;
};

/// Exact verification and token-accounting loop for the `serve_batch` `solo_df2` Leviathan path.
///
/// Precondition: anchor `w[0]` has already been pushed into the slot's held history (`kept_n` starts at 1).
/// - Checks forced think-budget tokens first; matches draft iff `forced == w[j + 1]`.
/// - Otherwise invokes `verify_row(j, w[j + 1], tok_out)` (exact Leviathan rejection sampling).
/// - Observes every verified/forced token into grammar/think-budget before `emit_tok(tok_out)`.
/// - On accepted EOS/max_new (`acc && !more`), counts the draft as accepted (`++right`) without pushing the
///   terminal token into held history or incrementing `kept_n`, matching the non-Leviathan `engine.keep()` invariant.
/// - When all drafts are accepted and `more` remains true, samples and emits the bonus token via `pick_bonus`.
template <class NextForcedFn, class VerifyRowFn, class ObserveTokenFn, class EmitTokenFn, class PushHeldFn,
          class PickBonusFn>
inline SoloDf2LeviathanResult run_solo_df2_leviathan_verify(
    const int32_t* w, int use_t, NextForcedFn&& next_forced, VerifyRowFn&& verify_row,
    ObserveTokenFn&& observe_tok, EmitTokenFn&& emit_tok, PushHeldFn&& push_held, PickBonusFn&& pick_bonus) {
    SoloDf2LeviathanResult out{};
    out.kept_n = 1;
    out.right = 0;
    out.acc_step = 0;
    out.more = true;
    out.any_override = false;

    bool accepted_all = true;
    for (int j = 0; j < use_t - 1; ++j) {
        const int32_t draft_tok = w[j + 1];
        int32_t forced = -1;
        int32_t tok_out = 0;
        bool acc = false;
        if (next_forced(forced)) {
            out.any_override = true;
            tok_out = forced;
            acc = (forced == draft_tok);
        } else {
            acc = verify_row(j, draft_tok, tok_out);
        }
        observe_tok(tok_out);
        out.next_token = tok_out;
        out.more = emit_tok(tok_out);
        if (acc) {
            ++out.right;
            if (!out.more) {
                accepted_all = false;
                break;
            }
            push_held(tok_out);
            ++out.kept_n;
        } else {
            accepted_all = false;
            break;
        }
    }
    if (accepted_all && out.more) {
        out.next_token = pick_bonus(out.right, out.any_override);
        out.more = emit_tok(out.next_token);
    }
    out.acc_step = out.right;
    return out;
}

}  // namespace strata::poly
