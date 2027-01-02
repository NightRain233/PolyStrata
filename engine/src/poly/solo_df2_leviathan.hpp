// src/poly/solo_df2_leviathan.hpp - Pure helpers for solo DFlash2 + Leviathan D-cut & verification accounting.
#pragma once

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::poly {

namespace detail {

inline std::atomic<int>& leviathan_dcut_env_cache() noexcept {
    static std::atomic<int> cached{-2};  // -2 = uninit, -1 = unset, 0 = explicit off, 1 = explicit on
    return cached;
}

}  // namespace detail

/// Tri-state parser for STRATA_POLY_LEVIATHAN_DCUT:
/// - nullptr, empty, or whitespace-only -> -1 (unset, follow hardware-tier default)
/// - explicit "1", "on", "true", or "yes" (case-insensitive, optional surrounding ASCII whitespace) -> 1 (explicit ON)
/// - any other non-empty value (including "0", "off", "false", "no", unknown/long strings) -> 0 (explicit OFF)
inline int parse_leviathan_dcut_env_tri(const char* raw) noexcept {
    if (!raw) return -1;
    auto is_space = [](unsigned char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (*raw && is_space(static_cast<unsigned char>(*raw))) ++raw;
    const char* end = raw;
    while (*end) ++end;
    while (end > raw && is_space(static_cast<unsigned char>(end[-1]))) --end;
    const size_t len = static_cast<size_t>(end - raw);
    if (len == 0) return -1;
    if (len >= 16) return 0;

    char buf[16];
    for (size_t i = 0; i < len; ++i) {
        const char c = raw[i];
        buf[i] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    }
    buf[len] = '\0';
    return (std::strcmp(buf, "1") == 0 || std::strcmp(buf, "on") == 0 ||
            std::strcmp(buf, "true") == 0 || std::strcmp(buf, "yes") == 0)
               ? 1
               : 0;
}

/// Parse STRATA_POLY_LEVIATHAN_DCUT as boolean (opt-in helper):
/// - explicit "1", "on", "true", or "yes" (case-insensitive, optional surrounding ASCII whitespace) -> true
/// - nullptr, empty/whitespace-only, or any other value -> false
inline bool parse_leviathan_dcut_env(const char* raw) noexcept {
    return parse_leviathan_dcut_env_tri(raw) == 1;
}

/// Pure resolver combining STRATA_POLY_LEVIATHAN_DCUT, hardware-tier default, and STRATA_CUDA_AUTOTUNE rollback.
inline bool resolve_leviathan_dcut_env(const char* raw, bool autotune_enabled,
                                       bool tier_default = false) noexcept {
    if (!autotune_enabled) return false;
    const int tri = parse_leviathan_dcut_env_tri(raw);
    if (tri >= 0) return tri != 0;
    return tier_default;
}

/// Resets cached STRATA_POLY_LEVIATHAN_DCUT env state for unit tests mutating process environment variables.
inline void leviathan_dcut_reset_env_cache_for_test() noexcept {
    detail::leviathan_dcut_env_cache().store(-2, std::memory_order_relaxed);
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(GGML_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
namespace detail {

inline int cached_leviathan_dcut_env_tri() noexcept {
    int cached = leviathan_dcut_env_cache().load(std::memory_order_relaxed);
    if (cached == -2) {
        cached = parse_leviathan_dcut_env_tri(strata::poly::env::env_str("STRATA_POLY_LEVIATHAN_DCUT"));
        leviathan_dcut_env_cache().store(cached, std::memory_order_relaxed);
    }
    return cached;
}

}  // namespace detail
#endif

/// Process-wide switch for AngelSpec D-cut under --leviathan (STRATA_POLY_LEVIATHAN_DCUT) for C=1 solo verify:
/// - On CUDA: tri-state; default ON on verified sm120-96g-linux under STRATA_CUDA_AUTOTUNE, OFF elsewhere;
///   explicit 0/1 env overrides; forced OFF atomically when STRATA_CUDA_AUTOTUNE=0.
/// - On non-CUDA backends: opt-in (default OFF).
inline bool leviathan_dcut_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(GGML_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    const int cached = detail::cached_leviathan_dcut_env_tri();
    if (cached >= 0) return cached != 0;
    return cuda_detail::active_cuda_tier_defaults().solo_leviathan_dcut;
#else
    static const bool on = parse_leviathan_dcut_env(strata::poly::env::env_str("STRATA_POLY_LEVIATHAN_DCUT"));
    return on;
#endif
}

/// Model-aware overload of `leviathan_dcut_enabled()` that also accepts a verified per-model default
/// (e.g. `Engine::default_solo_leviathan_dcut()`), while still honoring explicit `STRATA_POLY_LEVIATHAN_DCUT=0/1`
/// and `STRATA_CUDA_AUTOTUNE=0` atomic rollback.
inline bool leviathan_dcut_enabled(bool model_default) noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(GGML_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    const int cached = detail::cached_leviathan_dcut_env_tri();
    if (cached >= 0) return cached != 0;
    return model_default || cuda_detail::active_cuda_tier_defaults().solo_leviathan_dcut;
#else
    const int tri = parse_leviathan_dcut_env_tri(strata::poly::env::env_str("STRATA_POLY_LEVIATHAN_DCUT"));
    if (tri >= 0) return tri != 0;
    return model_default;
#endif
}

/// True ONLY when STRATA_POLY_LEVIATHAN_DCUT is explicitly set truthy in the environment (and on CUDA,
/// STRATA_CUDA_AUTOTUNE is not disabled). Keeps C >= 2 batch Leviathan causal-budgeting isolated from the
/// C=1 solo `solo_leviathan_dcut` hardware-tier default.
inline bool leviathan_dcut_explicit_env_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(GGML_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    return detail::cached_leviathan_dcut_env_tri() == 1;
#else
    return leviathan_dcut_enabled();
#endif
}

/// Guard against `HYBRID_DF2` entering `solo_df2` on the final draining slot of a concurrent wave
/// (e.g., `8x64k` last 10 tokens triggering a cold `solo_df2` capture + DF2 ring reset, dragging `agg` -25.8%).
/// - If already in `solo_df2` for this slot (`already_in_solo_df2`), keep decoding while `rem_tokens >= 2`.
/// - If `!was_multi_slot` (true solo start), enter immediately when `rem_tokens >= 2` (zero latency penalty).
/// - If `was_multi_slot` (draining after a `C >= 2` wave), only transition when `rem_tokens >= min_tail_tokens`
///   (default `32`) AND `lone_slot_streak >= min_streak` (default `2`).
inline constexpr bool should_enter_hybrid_solo_df2(bool already_in_solo_df2, bool was_multi_slot,
                                                   int64_t rem_tokens, int lone_slot_streak,
                                                   int64_t min_tail_tokens = 32, int min_streak = 2) noexcept {
    if (rem_tokens < 2) return false;
    if (already_in_solo_df2 || !was_multi_slot) return true;
    return rem_tokens >= min_tail_tokens && lone_slot_streak >= min_streak;
}

/// Decide whether AngelSpec D-cut (`Guesses::choose_block`) runs for 1-shot block drafting.
/// Default T=0 (`use_leviathan == false`) is identical to `guesses_at_once && !is_dmtp_active && dcut_enabled`.
inline bool should_use_solo_dcut(bool guesses_at_once, bool is_dmtp_active, bool use_leviathan,
                                 bool dcut_enabled, bool leviathan_dcut_enabled) noexcept {
    return guesses_at_once && !is_dmtp_active && dcut_enabled && (!use_leviathan || leviathan_dcut_enabled);
}

/// Resolve whether solo/tail 1-shot block drafting forces the full draft window (`choose_block(..., force_max=true)`):
/// - Always OFF when block drafting is inactive, DMTP is active, or `STRATA_DCUT=0` (`!dcut_enabled`).
/// - Explicit `STRATA_POLY_DCUT_FORCE_MAX=0/1` (`force_max_mode >= 0`) takes precedence over both `df2_conf_cut`
///   and the hardware-tier default.
/// - Otherwise, an explicit `df2_conf_cut > 0.f` takes precedence over `engine_default_full` so auto defaults
///   never silently swallow `--dflash2-conf-cut` / `STRATA_POLY_DF2_CONF_CUT`.
/// - Otherwise follows `engine_default_full`.
inline bool resolve_solo_full_draft_window(bool guesses_at_once, bool is_dmtp_active,
                                           bool dcut_enabled, int force_max_mode,
                                           bool engine_default_full,
                                           float df2_conf_cut) noexcept {
    if (!guesses_at_once || is_dmtp_active || !dcut_enabled) return false;
    if (force_max_mode >= 0) return force_max_mode != 0;
    if (df2_conf_cut > 0.f) return false;
    return engine_default_full;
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
