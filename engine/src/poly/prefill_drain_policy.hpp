#pragma once
// Bounded drain-decode-first interleave policy for ultra-long prefills under strata-poly --batch.
//
// Pure, deterministic, host-testable policy header (zero heavy headers, zero raw getenv()).
// Activated strictly on hardware-verified apple10-64g+ (non-Muse, wave=1) and apple10-ultra-96g+
// (wave=4), wired in prefill_slice.hpp via metal_detail::metal_ul_prefill_drain_decode_enabled().
// Pro Muse, all unmeasured/other Metal tiers, CUDA, HIP,
// SYCL, STRATA_METAL_AUTOTUNE=0, STRATA_METAL_FORCE_M3=1, !all_cached streaming, and explicit
// user env overrides (STRATA_POLY_MIXED_BATCH=1, STRATA_POLY_PREFILL_DECODE_GAP_MS>0, or
// explicit STRATA_POLY_BATCH_DECODE_CAP_MS) stay 100% disabled / byte-identical to baseline.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::poly {

struct UlPrefillDrainConfig {
    bool enabled = false;
    int64_t min_ul_prompt_tokens = 65536;
    int64_t min_ul_unread_tokens = 32768;
    double min_ul_piece_ms = 120.0;
    int64_t short_waiter_threshold = 8192;
    double drain_budget_ms = 2000.0;
    int max_drain_steps = 256;
    int wave_max_slots = 1;
    double wave_max_wait_ms = 25000.0;
};

struct UlReqDrainUsage {
    double ms_used = 0.0;
    int steps_used = 0;

    void reset() noexcept {
        ms_used = 0.0;
        steps_used = 0;
    }
};

template <class T>
struct ScopedPtrBind {
    T*& slot;
    T* prev;
    ScopedPtrBind(T*& target, T* value) noexcept : slot(target), prev(target) { slot = value; }
    ~ScopedPtrBind() { slot = prev; }
    ScopedPtrBind(const ScopedPtrBind&) = delete;
    ScopedPtrBind& operator=(const ScopedPtrBind&) = delete;
};

struct UlDrainRunResult {
    int steps = 0;
    double elapsed_ms = 0.0;
    bool step_failed = false;
};

/// Resolve effective activation flag: explicit user policy overrides always win unconditionally.
inline bool resolve_ul_prefill_drain_enabled(bool tier_default,
                                             bool mixed_batch_enabled,
                                             double decode_gap_ms,
                                             bool batch_decode_cap_explicit) noexcept {
    if (!tier_default || mixed_batch_enabled || batch_decode_cap_explicit) return false;
    if (std::isfinite(decode_gap_ms) && decode_gap_ms > 0.0) return false;
    return true;
}

/// Sanitize bounds and apply user-override precedence to UlPrefillDrainConfig.
inline UlPrefillDrainConfig sanitize_ul_prefill_drain_config(UlPrefillDrainConfig cfg,
                                                             bool mixed_batch_enabled,
                                                             double decode_gap_ms,
                                                             bool batch_decode_cap_explicit) noexcept {
    cfg.enabled = resolve_ul_prefill_drain_enabled(
        cfg.enabled, mixed_batch_enabled, decode_gap_ms, batch_decode_cap_explicit);
    if (cfg.min_ul_prompt_tokens < 0) cfg.min_ul_prompt_tokens = 0;
    if (cfg.min_ul_unread_tokens < 0) cfg.min_ul_unread_tokens = 0;
    if (!std::isfinite(cfg.min_ul_piece_ms) || cfg.min_ul_piece_ms < 0.0) cfg.min_ul_piece_ms = 0.0;
    if (cfg.short_waiter_threshold < 0) cfg.short_waiter_threshold = 0;
    if (!std::isfinite(cfg.drain_budget_ms) || cfg.drain_budget_ms < 0.0) cfg.drain_budget_ms = 0.0;
    if (cfg.max_drain_steps < 0) cfg.max_drain_steps = 0;
    if (!cfg.enabled) {
        cfg.wave_max_slots = 1;
    } else {
        cfg.wave_max_slots = std::clamp(cfg.wave_max_slots, 1, 8);
    }
    if (!std::isfinite(cfg.wave_max_wait_ms) || cfg.wave_max_wait_ms < 0.0) cfg.wave_max_wait_ms = 0.0;
    return cfg;
}

/// Whether ultra-long prefill micro-wave batch staging is enabled for the active tier and batch capacity.
inline bool ul_wave_enabled(const UlPrefillDrainConfig& cfg, size_t batch_slots) noexcept {
    return cfg.enabled && cfg.wave_max_slots >= 2 && batch_slots >= 2;
}

/// Whether an incoming ultra-long BGEN should arm micro-wave staging before generate() (suppressing T <first>
/// during admission so all K wave slots receive Token 0 simultaneously via BT and decode in parallel at C=K).
inline bool should_arm_ul_wave_stage(const UlPrefillDrainConfig& cfg,
                                     size_t batch_slots,
                                     int staged_count,
                                     double wave_elapsed_ms,
                                     bool req_ul_wave,
                                     bool writing,
                                     bool all_cached,
                                     bool is_bg,
                                     bool no_preempt,
                                     bool ahead,
                                     bool has_co_set,
                                     bool prefill_only,
                                     bool ephemeral,
                                     bool has_decision,
                                     bool has_pictures,
                                     int admit,
                                     long long admit_max,
                                     int64_t prompt_tokens,
                                     bool has_short_waiter) noexcept {
    if (!ul_wave_enabled(cfg, batch_slots) || !req_ul_wave || writing || !all_cached ||
        is_bg || no_preempt || ahead || has_co_set || prefill_only || ephemeral ||
        has_decision || has_pictures || admit < 0 || admit_max <= 1 || has_short_waiter) {
        return false;
    }
    if (cfg.min_ul_prompt_tokens <= 0 || prompt_tokens < cfg.min_ul_prompt_tokens) return false;
    const int wave_lim = static_cast<int>(std::min<size_t>(batch_slots, static_cast<size_t>(cfg.wave_max_slots)));
    if (staged_count < 0 || staged_count + 1 >= wave_lim) return false;
    if (staged_count > 0) {
        if (!(cfg.wave_max_wait_ms > 0.0 && std::isfinite(wave_elapsed_ms) &&
              wave_elapsed_ms >= 0.0 && wave_elapsed_ms < cfg.wave_max_wait_ms)) {
            return false;
        }
    }
    return true;
}

/// Whether an armed BGEN should commit into the micro-wave stage after generate() completes.
/// Checking actual prompt_read_tokens >= min_ul_unread_tokens guarantees warm multi-turn cache hits
/// emit T <first> immediately with zero TTFT staging delay.
inline bool should_commit_ul_wave_stage(const UlPrefillDrainConfig& cfg,
                                        int staged_count,
                                        double wave_elapsed_ms,
                                        bool armed,
                                        bool badm_goes_on,
                                        int64_t prompt_read_tokens,
                                        bool all_cached,
                                        bool has_short_waiter,
                                        bool gave_way,
                                        bool stopping) noexcept {
    if (!armed || !badm_goes_on || gave_way || stopping || !all_cached || has_short_waiter) return false;
    if (cfg.min_ul_unread_tokens <= 0 || prompt_read_tokens < cfg.min_ul_unread_tokens) return false;
    if (staged_count > 0) {
        if (!(cfg.wave_max_wait_ms > 0.0 && std::isfinite(wave_elapsed_ms) &&
              wave_elapsed_ms >= 0.0 && wave_elapsed_ms < cfg.wave_max_wait_ms)) {
            return false;
        }
    }
    return true;
}

/// Whether an incoming stdin protocol command may execute without first releasing staged micro-wave slots.
inline bool ul_wave_cmd_keeps_staged(const char* line, size_t line_len) noexcept {
    if (!line || line_len == 0) return false;
    auto has_prefix = [&](const char* lit, size_t n) noexcept {
        return line_len >= n && std::memcmp(line, lit, n) == 0;
    };
    auto is_exact_or_arg = [&](const char* lit, size_t n) noexcept {
        return (line_len == n && std::memcmp(line, lit, n) == 0) ||
               (line_len > n && std::memcmp(line, lit, n) == 0 && line[n] == ' ');
    };
    return has_prefix("BSTOP ", 6) || has_prefix("BGEN ", 5) ||
           is_exact_or_arg("GSTOP", 5) || is_exact_or_arg("GCOMP", 5) ||
           is_exact_or_arg("PROBE_PREFIX", 12) ||
           (line_len == 4 && std::memcmp(line, "PINS", 4) == 0) ||
           is_exact_or_arg("UNPIN", 5);
}

/// Whether an incoming BGEN must release currently staged micro-wave slots BEFORE prefilling.
/// Valid ultra-long wave members (both intermediate slots and the final K-th slot) return false so they
/// prefill at 100% unfragmented !writing() speed before releasing the whole wave together.
inline bool ul_wave_bgen_should_release_before_read(const UlPrefillDrainConfig& cfg,
                                                    int staged_count,
                                                    double wave_elapsed_ms,
                                                    bool all_cached,
                                                    bool is_bg,
                                                    bool no_preempt,
                                                    bool prefill_only,
                                                    bool ephemeral,
                                                    bool has_decision,
                                                    bool has_pictures,
                                                    bool has_co_set,
                                                    int64_t prompt_tokens,
                                                    bool has_short_waiter) noexcept {
    if (staged_count <= 0) return false;
    if (!all_cached || is_bg || no_preempt || prefill_only || ephemeral || has_decision ||
        has_pictures || has_co_set || has_short_waiter ||
        cfg.min_ul_prompt_tokens <= 0 || prompt_tokens < cfg.min_ul_prompt_tokens) {
        return true;
    }
    if (!(cfg.wave_max_wait_ms > 0.0 && std::isfinite(wave_elapsed_ms) &&
          wave_elapsed_ms >= 0.0 && wave_elapsed_ms < cfg.wave_max_wait_ms)) {
        return true;
    }
    return false;
}

/// Remaining per-request cumulative UL drain wall-clock budget (ms). Fail-closed (0.0) on non-finite inputs.
inline double remaining_ul_drain_budget_ms(const UlPrefillDrainConfig& cfg,
                                           double req_drain_ms_used) noexcept {
    if (!std::isfinite(cfg.drain_budget_ms) || cfg.drain_budget_ms <= 0.0 ||
        !std::isfinite(req_drain_ms_used)) {
        return 0.0;
    }
    const double used = std::max(0.0, req_drain_ms_used);
    return std::max(0.0, cfg.drain_budget_ms - used);
}

/// Remaining per-request cumulative UL drain step budget.
inline int remaining_ul_drain_steps(const UlPrefillDrainConfig& cfg,
                                    int req_drain_steps_used) noexcept {
    if (cfg.max_drain_steps <= 0) return 0;
    const int used = std::max(0, req_drain_steps_used);
    return std::max(0, cfg.max_drain_steps - used);
}

/// Whether serve() should run a bounded decode drain BEFORE chunk 0 of an incoming ultra-long BGEN
/// so active decode slots finish cleanly without taking a ~240-360 ms chunk-0 ITL stall, freeing
/// their KV and letting the incoming ultra-long prompt prefill at full unfragmented chunk speed.
/// Requires BOTH incoming_prompt_tokens >= min_ul_prompt_tokens (64K) AND
/// incoming_unread_tokens >= min_ul_unread_tokens (32K).
inline bool should_drain_before_ul_prefill(const UlPrefillDrainConfig& cfg,
                                           bool writing,
                                           bool all_cached,
                                           int64_t incoming_prompt_tokens,
                                           int64_t incoming_unread_tokens,
                                           bool has_short_waiter,
                                           bool is_bg) noexcept {
    if (!cfg.enabled || !writing || !all_cached || has_short_waiter || is_bg) return false;
    if (!std::isfinite(cfg.drain_budget_ms) || cfg.drain_budget_ms <= 0.0 || cfg.max_drain_steps <= 0) {
        return false;
    }
    return cfg.min_ul_prompt_tokens > 0 && incoming_prompt_tokens >= cfg.min_ul_prompt_tokens &&
           cfg.min_ul_unread_tokens > 0 && incoming_unread_tokens >= cfg.min_ul_unread_tokens;
}

/// Whether bounded UL decode drain should engage on a between() prefill chunk boundary.
/// Requires ALL conditions simultaneously (&&):
///   - total_prompt_tokens >= min_ul_prompt_tokens (64K)
///   - remaining_unread_tokens >= min_ul_unread_tokens (32K)
///   - piece_ms >= min_ul_piece_ms (120 ms)
///   - remaining per-request cumulative UL drain budget > 0 ms and > 0 steps.
inline bool ul_prefill_drain_between_active(const UlPrefillDrainConfig& cfg,
                                            bool all_cached,
                                            int64_t total_prompt_tokens,
                                            int64_t remaining_unread_tokens,
                                            double piece_ms,
                                            bool has_short_waiter,
                                            bool is_bg,
                                            double req_drain_ms_used = 0.0,
                                            int req_drain_steps_used = 0) noexcept {
    if (!cfg.enabled || !all_cached || has_short_waiter || is_bg) return false;
    if (remaining_ul_drain_budget_ms(cfg, req_drain_ms_used) <= 0.0 ||
        remaining_ul_drain_steps(cfg, req_drain_steps_used) <= 0) {
        return false;
    }
    const bool ul_prompt = cfg.min_ul_prompt_tokens > 0 && total_prompt_tokens >= cfg.min_ul_prompt_tokens;
    const bool ul_tokens = cfg.min_ul_unread_tokens > 0 && remaining_unread_tokens >= cfg.min_ul_unread_tokens;
    const bool ul_piece = std::isfinite(piece_ms) && std::isfinite(cfg.min_ul_piece_ms) &&
                          cfg.min_ul_piece_ms > 0.0 && piece_ms >= cfg.min_ul_piece_ms;
    return ul_prompt && ul_tokens && ul_piece;
}

/// True when UL drain is active in between() AND its remaining per-request ms budget strictly
/// exceeds base_budget_ms (so UL drain actually extends this between() burst beyond baseline).
inline bool ul_prefill_drain_between_extends(const UlPrefillDrainConfig& cfg,
                                             double base_budget_ms,
                                             bool all_cached,
                                             int64_t total_prompt_tokens,
                                             int64_t remaining_unread_tokens,
                                             double piece_ms,
                                             bool has_short_waiter,
                                             bool is_bg,
                                             double req_drain_ms_used = 0.0,
                                             int req_drain_steps_used = 0) noexcept {
    if (!ul_prefill_drain_between_active(
            cfg, all_cached, total_prompt_tokens, remaining_unread_tokens, piece_ms,
            has_short_waiter, is_bg, req_drain_ms_used, req_drain_steps_used)) {
        return false;
    }
    const double rem_ms = remaining_ul_drain_budget_ms(cfg, req_drain_ms_used);
    return !std::isfinite(base_budget_ms) || rem_ms > base_budget_ms;
}

/// Effective decode burst budget (ms) inside between(): returns exact base_budget_ms whenever UL drain
/// is inactive or exhausted, or max(base_budget_ms, remaining_ul_drain_budget_ms) when engaged.
inline double effective_between_decode_budget_ms(const UlPrefillDrainConfig& cfg,
                                                 double base_budget_ms,
                                                 bool all_cached,
                                                 int64_t total_prompt_tokens,
                                                 int64_t remaining_unread_tokens,
                                                 double piece_ms,
                                                 bool has_short_waiter,
                                                 bool is_bg,
                                                 double req_drain_ms_used = 0.0,
                                                 int req_drain_steps_used = 0) noexcept {
    if (!ul_prefill_drain_between_active(
            cfg, all_cached, total_prompt_tokens, remaining_unread_tokens, piece_ms,
            has_short_waiter, is_bg, req_drain_ms_used, req_drain_steps_used)) {
        return base_budget_ms;
    }
    const double rem_ms = remaining_ul_drain_budget_ms(cfg, req_drain_ms_used);
    return std::isfinite(base_budget_ms) ? std::max(base_budget_ms, rem_ms) : rem_ms;
}

/// Whether an active UL decode drain should execute another decode step.
/// Enforces BOTH remaining per-request step budget and full-step predictive wall-clock budget
/// (elapsed_ms + last_step_ms < budget_ms), guaranteeing >= 1 step when steps_done == 0 and bounds are valid.
inline bool drain_continue(const UlPrefillDrainConfig& cfg,
                           int steps_done,
                           double elapsed_ms,
                           double budget_ms,
                           double last_step_ms,
                           int req_drain_steps_used = 0) noexcept {
    const int rem_steps = remaining_ul_drain_steps(cfg, req_drain_steps_used);
    if (steps_done < 0 || rem_steps <= 0 || steps_done >= rem_steps) return false;
    if (!std::isfinite(elapsed_ms) || !std::isfinite(budget_ms) || budget_ms <= 0.0) return false;
    if (steps_done == 0) return true;
    const double pad = (last_step_ms > 0.0 && std::isfinite(last_step_ms)) ? last_step_ms : 0.0;
    return elapsed_ms + pad < budget_ms;
}

/// Inspect a queued stdin protocol command to detect short interactive waiters, BYIELD, or QUIT
/// without heap allocation. BSTOP lines are NOT short waiters (handled separately by drain_bstop_active).
inline bool queued_line_is_short_waiter(const char* line,
                                        size_t line_len,
                                        size_t bin_ids_size,
                                        int64_t short_waiter_threshold) noexcept {
    if (!line || line_len == 0) return false;
    auto has_prefix = [&](const char* lit, size_t n) noexcept {
        return line_len >= n && std::memcmp(line, lit, n) == 0;
    };
    if ((line_len == 6 && std::memcmp(line, "BYIELD", 6) == 0) || has_prefix("BYIELD ", 7) ||
        (line_len == 4 && std::memcmp(line, "QUIT", 4) == 0)) {
        return true;
    }
    if (short_waiter_threshold <= 0) return false;
    const bool is_bco = has_prefix("BCO ", 4);
    const bool is_gen = has_prefix("GEN ", 4) || has_prefix("GENI ", 5) ||
                        has_prefix("BGEN ", 5) || has_prefix("BGENI ", 6);
    if (!is_bco && !is_gen) return false;
    if (bin_ids_size > 0 && static_cast<int64_t>(bin_ids_size) < short_waiter_threshold) return true;
    if (is_gen) {
        constexpr const char kNp[] = " no_preempt=1";
        constexpr size_t kNpLen = sizeof(kNp) - 1;
        for (size_t i = 0; i + kNpLen <= line_len; ++i) {
            if (std::memcmp(line + i, kNp, kNpLen) == 0 &&
                (i + kNpLen == line_len || line[i + kNpLen] == ' ')) {
                return true;
            }
        }
    }
    if (bin_ids_size > 0) return false;

    if (is_bco) {
        size_t i = 4;
        while (i < line_len && line[i] == ' ') ++i;
        while (i < line_len && line[i] != ' ') ++i;
        int64_t n_toks = 0;
        while (i < line_len) {
            while (i < line_len && (line[i] == ' ' || line[i] == ',')) ++i;
            if (i >= line_len) break;
            ++n_toks;
            if (n_toks >= short_waiter_threshold) return false;
            while (i < line_len && line[i] != ' ' && line[i] != ',') ++i;
        }
        return true;
    }

    size_t end = line_len;
    while (end > 0 && line[end - 1] == ' ') --end;
    size_t start = end;
    while (start > 0 && line[start - 1] != ' ') --start;
    if (start >= end) return true;
    int64_t n_toks = 1;
    for (size_t i = start; i < end; ++i) {
        if (line[i] == ',') {
            ++n_toks;
            if (n_toks >= short_waiter_threshold) return false;
        }
    }
    return true;
}

/// Generic bounded decode-drain loop driver (injectable clock; zero <chrono> dependency).
template <class NowMsFn, class CanContinueFn, class DrainBstopFn, class StepFn, class AfterStepFn>
inline UlDrainRunResult run_ul_decode_drain(const UlPrefillDrainConfig& cfg,
                                            double budget_ms,
                                            NowMsFn&& now_ms,
                                            CanContinueFn&& can_continue,
                                            DrainBstopFn&& drain_bstop,
                                            StepFn&& do_step,
                                            AfterStepFn&& after_step,
                                            int req_drain_steps_used = 0) {
    UlDrainRunResult res{};
    const double t0 = now_ms();
    double last_step_ms = 0.0;
    while (can_continue() &&
           drain_continue(cfg, res.steps, now_ms() - t0, budget_ms, last_step_ms, req_drain_steps_used)) {
        drain_bstop();
        if (!can_continue()) break;
        const double st0 = now_ms();
        if (!do_step()) {
            res.elapsed_ms = std::max(0.0, now_ms() - t0);
            res.step_failed = true;
            return res;
        }
        last_step_ms = now_ms() - st0;
        ++res.steps;
        after_step();
    }
    if (res.steps > 0) res.elapsed_ms = std::max(0.0, now_ms() - t0);
    return res;
}

}  // namespace strata::poly
