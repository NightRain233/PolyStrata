// src/poly/guesses.hpp - a round's guesses from the draft block: whether it is asked, and how many join the window.
//
// A round feeds the token the model wrote and, when they pay, guesses at what follows it (Engine::window).  The
// block guesses, each guess from the one before.  A guess joins the window while the window is then expected to
// write more tokens a millisecond.  The chance that the guesses up to it are all right is the product of the
// block's own, and what a token more costs is what the rounds so far have measured: what a round takes, by the
// tokens of its window, and what asking the block takes.
//
// A length the rule gives up is not run, and a block that is not asked takes no time, so a time that once stopped
// the guesses was never measured again: one slow stretch ended the guessing for the rest of an answer.  The
// stretch can be a busy machine, or the first answer after a start, when the model's pages still come from the
// disk.  So a time older than kFresh rounds is not believed.  Until its length is run again a token more counts
// as the policy counts one it has not seen, and asking as free, and the time measured then stands as it is.  A
// round among fresh ones counts for twice the time before it at most, so one stall moves a time by a tenth.
//
// Nothing here knows the model or the engine.
#pragma once

#include "metal_batch_df2_policy.hpp"
#include "poly_env.hpp"
#include "poly_tree.hpp"
#include "strata/spec/draft_policy.hpp"
#if defined(STRATA_GPU_METAL)
#include "../../metal/src/poly/hw_topo.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::poly {

inline constexpr int kStreamWarmupMaxRounds = 64;

/// Parse STRATA_METAL_STREAM_WARMUP_ROUNDS:
/// - nullptr, empty, non-digit characters (including spaces or signs), or value <= 0 -> 0 (Default-OFF)
/// - positive integer -> clamped to [1, kStreamWarmupMaxRounds]
inline int parse_stream_warmup_rounds_env(const char* raw) noexcept {
    if (!raw || !*raw) return 0;
    int val = 0;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(raw); *p; ++p) {
        if (*p < '0' || *p > '9') return 0;
        const int d = static_cast<int>(*p - '0');
        if (val > kStreamWarmupMaxRounds) continue;
        val = val * 10 + d;
        if (val > kStreamWarmupMaxRounds) val = kStreamWarmupMaxRounds + 1;
    }
    if (val <= 0) return 0;
    return val > kStreamWarmupMaxRounds ? kStreamWarmupMaxRounds : val;
}

/// Warmup predicate for Guesses::end():
/// - Default-OFF (warmup_rounds <= 0) or all_cached: legacy swap-delta check (swaps_now > swaps0).
/// - Opt-in partial-cache streaming (warmup_rounds > 0 && !all_cached): only the first `warmup_rounds`
///   decode steps of a request count as warmup, so continuous cold-expert swapping does not permanently
///   discard verify/draft latency samples.
inline bool is_stream_warmup_round(int warmup_rounds, bool all_cached, int64_t decode_step,
                                   int64_t swaps_now, int64_t swaps0) noexcept {
    if (warmup_rounds <= 0 || all_cached) return swaps_now > swaps0;
    return decode_step <= static_cast<int64_t>(warmup_rounds);
}

/// DFlash2 cumulative confidence cap: return the longest prefix of `p[0..n-1]` whose cumulative
/// probability product stays >= `conf_cut`. Returns `n` unchanged when `conf_cut <= 0` or non-finite.
inline int df2_conf_cap(const float* p, int n, float conf_cut) noexcept {
    if (n <= 0 || !p) return 0;
    if (!(conf_cut > 0.f) || !std::isfinite(conf_cut)) return n;
    double chain = 1.0;
    int keep = 0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(p[i]) || p[i] <= 0.f) break;
        chain *= std::min((double) p[i], 1.0);
        if (chain < (double) conf_cut) break;
        ++keep;
    }
    return keep;
}

/// Hardware-tier auto threshold for DFlash2 cumulative confidence cutoff (`--dflash2-conf-cut auto`).
/// Applies steeper cutoffs on partial-cache streaming and lower-core Apple Silicon GPUs while staying
/// off (0.0f) on high-core flat-verify GPUs (>40 cores) and all-cached non-Metal backends.
/// Apple10 16..40 core GPUs (hardware-validated on 20-core M5 Pro) use 0.35f; unmeasured <=15-core
/// Apple10 SKUs stay at 0.50f.
inline float resolve_df2_conf_cut_auto(int gpu_cores, bool all_cached, bool is_apple10 = false) noexcept {
    if (!all_cached) return 0.55f;
    if (is_apple10 && gpu_cores >= 16 && gpu_cores <= 40) return 0.35f;
    if (gpu_cores > 0 && gpu_cores <= 24) return 0.50f;
    if (gpu_cores > 24 && gpu_cores <= 40) return 0.35f;
    return 0.0f;
}

/// Resolve effective DFlash2 cumulative confidence cutoff for batched `step_windows()` verification.
/// - Default-OFF when `batch_df2_conf_cut_on` is false (protects C >= 2 even when solo conf-cut is active).
/// - Suppressed (`0.0f`) when `force_max` (`Guesses::dcut_force_max()`) or `use_trees` is true.
/// - Otherwise delegates to `resolve_batch_df2_conf_cut()` (explicit `engine_conf_cut` wins over `auto_conf_cut`).
inline float resolve_step_windows_df2_conf_cut(bool batch_df2_conf_cut_on, bool force_max, bool use_trees,
                                               float engine_conf_cut, float auto_conf_cut) noexcept {
    if (!batch_df2_conf_cut_on || force_max || use_trees) return 0.0f;
    return resolve_batch_df2_conf_cut(true, engine_conf_cut, auto_conf_cut);
}

/// Parse STRATA_POLY_DF2_CONF_CUT value:
/// - null/empty/whitespace, case-insensitive 0/off/false/no, or non-negative float 0 -> 0.0f (off, *valid = true)
/// - case-insensitive auto/on/true/yes -> -1.0f (auto, *valid = true)
/// - finite float x in (0, 1] -> x (*valid = true)
/// - anything else -> 0.0f (*valid = false, fail closed to off)
inline float parse_df2_conf_cut_env(const char* raw, bool* valid = nullptr) noexcept {
    auto finish = [&](float v, bool ok) noexcept {
        if (valid) *valid = ok;
        return v;
    };
    if (!raw) return finish(0.0f, true);
    auto is_space = [](unsigned char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (*raw && is_space(static_cast<unsigned char>(*raw))) ++raw;
    const char* end_trim = raw;
    while (*end_trim) ++end_trim;
    while (end_trim > raw && is_space(static_cast<unsigned char>(end_trim[-1]))) --end_trim;
    const size_t len = static_cast<size_t>(end_trim - raw);
    if (len == 0) return finish(0.0f, true);

    if (len >= 64) return finish(0.0f, false);
    char buf[64];
    for (size_t i = 0; i < len; ++i) {
        const char c = raw[i];
        buf[i] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    }
    buf[len] = '\0';

    if (std::strcmp(buf, "0") == 0 || std::strcmp(buf, "off") == 0 ||
        std::strcmp(buf, "false") == 0 || std::strcmp(buf, "no") == 0) {
        return finish(0.0f, true);
    }
    if (std::strcmp(buf, "auto") == 0 || std::strcmp(buf, "on") == 0 ||
        std::strcmp(buf, "true") == 0 || std::strcmp(buf, "yes") == 0) {
        return finish(-1.0f, true);
    }
    if (buf[0] == '-') return finish(0.0f, false);
    char* num_end = nullptr;
    const float x = std::strtof(buf, &num_end);
    if (num_end == buf || *num_end != '\0' || !std::isfinite(x) || std::signbit(x) || x < 0.0f || x > 1.0f) {
        return finish(0.0f, false);
    }
    return finish(x == 0.0f ? 0.0f : x, true);
}

/// Drafter family whose cumulative acceptance bin table is queried (Basalt c30aefe1).
/// MTP and DFlash2 keep separate calibration tables so MTP's conservative RAM-spill tuning never slows DFlash2
/// and DFlash2's higher-acceptance bins never over-draft MTP chains.
enum class DraftCumTable : int {
    Mtp,
    Dflash2,
};

/// Acceptance rate assigned to a draft by its probability bin (Basalt c30aefe1).
inline float draft_cum_acc(DraftCumTable t, float p) noexcept {
    if (t == DraftCumTable::Dflash2)
        return p < 0.30f ? 0.12f : p < 0.50f ? 0.32f : p < 0.70f ? 0.50f : p < 0.80f ? 0.64f
             : p < 0.90f ? 0.75f : p < 0.95f ? 0.85f : p < 0.99f ? 0.93f : 0.99f;
    return p < 0.30f ? 0.12f : p < 0.50f ? 0.26f : p < 0.70f ? 0.43f : p < 0.80f ? 0.51f
         : p < 0.90f ? 0.59f : p < 0.95f ? 0.66f : p < 0.99f ? 0.79f : 0.96f;
}

/// Whether draft `j` stays in the window under the cumulative acceptance rule:
/// prod_{i <= j} draft_cum_acc(t, probs[i]) >= th.
inline bool draft_keep(DraftCumTable t, const float* probs, int j, float th) noexcept {
    float c = 1.0f;
    for (int i = 0; i <= j; ++i) c *= draft_cum_acc(t, probs[i]);
    return c >= th;
}

/// Per-request adaptive cumulative confidence threshold.
/// Starts at `base = 0.35 * cpu_scale` and relaxes linearly toward `lo = 0.25 * cpu_scale`
/// when observed acceptance beats the bin table's prediction (ratio in [0.9, 1.1]).
struct DraftCumAdapt {
    static constexpr float kBase0 = 0.35f;
    static constexpr float kLo0 = 0.25f;

    DraftCumTable table = DraftCumTable::Mtp;
    float cpu_scale = 1.0f;    ///< [1.0, 1.5]: higher when routed experts spill to CPU RAM
    float base = kBase0;
    float lo = kLo0;
    double obs = 0.0, exp = 0.0;
    float cur = kBase0;

    explicit DraftCumAdapt(DraftCumTable t = DraftCumTable::Mtp) noexcept : table(t) { recompute_bounds(); }

    void set_scales(float cpu_s) noexcept {
        cpu_scale = std::clamp(cpu_s, 1.0f, 1.5f);
        recompute_bounds();
        reset();
    }

    void reset() noexcept {
        obs = 0.0;
        exp = 0.0;
        cur = base;
    }

    float th() const noexcept { return cur; }
    bool keep(const float* probs, int j) const noexcept { return draft_keep(table, probs, j, cur); }

    void observe(const float* probs, int n, int acc) noexcept {
        if (n <= 0) return;
        double c = 1.0, e = 0.0;
        for (int j = 0; j < n; ++j) {
            c *= (double) draft_cum_acc(table, probs[j]);
            e += c;
        }
        observe_expected(e, acc);
    }

    void observe_expected(double e, int acc) noexcept {
        constexpr double kDecay = 0.97, kRlo = 0.9, kRhi = 1.1;
        obs = obs * kDecay + (double) acc;
        exp = exp * kDecay + e;
        if (exp < 0.5) return;
        const double t = std::clamp((obs / exp - kRlo) / (kRhi - kRlo), 0.0, 1.0);
        cur = base + (float) t * (std::min(lo, base) - base);
    }

private:
    void recompute_bounds() noexcept {
        base = kBase0 * cpu_scale;
        lo = kLo0 * cpu_scale;
        cur = base;
    }
};

// Whether asking the block pays at all.  A guess costs a run of the block before it is known to be worth a
// window, and a window costs more the less its layers' matrices like several tokens at once, so with some
// models, or with most experts on the CPU, an answer is written faster without the block.  The tokens a
// millisecond of the rounds that asked it and of the rounds that did not are compared, and the side that is
// behind still gets a round now and then, so that it stays measured; its few rounds each count for more, so
// that both sides remember about as long a stretch of the answer.  How often depends on what the round
// costs.  The block behind is asked every 8th round: that costs little, and a stretch of text it guesses
// badly ends.  A round without the block costs the most where the block is far ahead: every 96th when it is
// more than a tenth ahead, else every 24th.  The block's first rounds are not counted: its windows are short
// until the policy has seen some.
struct Gate {
    double tokens[2] = {}, ms[2] = {};   // [asked]: sums that forget
    int seen[2] = {};
    long long rounds = 0;
    bool pays = true;

    bool ask() {
        ++rounds;
        if (seen[1] < 24) return true;
        if (seen[0] < 2) return false;
        const double with = tokens[1] * ms[0], without = tokens[0] * ms[1];   // the two rates, over one divisor
        pays = pays ? with >= 0.90 * without : with >= without;
        return rounds % (!pays ? 4 : with > 1.05 * without ? 96 : 32) == 0 ? !pays : pays;
    }
    void saw(bool asked, int n, double round_ms) {
        if (++seen[asked] <= 8 && asked) return;
        const double keep = asked == pays ? 0.97 : 0.7;
        tokens[asked] = tokens[asked] * keep + n;
        ms[asked] = ms[asked] * keep + round_ms;
    }
};

class Guesses {
public:
    static constexpr int kFresh = 32;             ///< the rounds for which a time is believed
    static constexpr int kFreshAtOnce = 64;       ///< extended freshness for at-once block drafters (8 verify widths)
    /// A token more, of a token alone, where it is not measured: the step of the policy's shape (draft_policy.cpp).
    static constexpr double kUnmeasured = 0.35;
    static constexpr double kSlopeClampLo = 0.20;
    static constexpr double kSlopeClampHi = 0.80;

    Gate gate;

    /// Reset per-request acceptance calibration and round state for a new request on the SAME loaded engine,
    /// while preserving fresh learned verify latencies (`ms_[]`), draft latency (`ask_ms_`), prefetched wait EMA
    /// (`prefetched_wait_ms_`), and warmed positive `gate` state so sequential solo requests do not re-learn cold.
    void soft_reset_for_request() {
        const bool ask_ok = fresh(asked_at_) && ask_ms_ > 0.0;
        const bool pref_ok = fresh(prefetched_at_);
        bool t_ok[spec::DraftPolicy::kMaxT + 1] = {};
        bool have_timing = ask_ok || pref_ok;
        for (int t = 1; t <= spec::DraftPolicy::kMaxT; ++t) {
            t_ok[t] = (t == 1 ? (at_[1] > 0) : knows(t)) && ms_[t] > 0.0;
            if (t_ok[t]) have_timing = true;
        }
        round_ = have_timing ? 1 : 0;
        for (int t = 1; t <= spec::DraftPolicy::kMaxT; ++t) {
            if (t_ok[t]) {
                at_[t] = 1;
            } else {
                at_[t] = 0;
                ms_[t] = 0.0;
            }
        }
        if (ask_ok) {
            asked_at_ = 1;
        } else {
            asked_at_ = 0;
            ask_ms_ = 0.0;
        }
        if (pref_ok) {
            prefetched_at_ = 1;
        } else {
            prefetched_at_ = 0;
            prefetched_wait_ms_ = 0.0;
        }
        prev_ask_ms_ = ask_ms_;
        prev_asked_at_ = asked_at_;
        prev_prefetched_wait_ms_ = prefetched_wait_ms_;
        prev_prefetched_at_ = prefetched_at_;
        for (int i = 0; i < kMaxD; ++i) {
            pred_sum_[i] = 0.0;
            acc_sum_[i] = 0.0;
            last_p_[i] = 0.0f;
        }
        last_n_ = 0;
        mtp_adapt_.reset();
        mtp_cum_ = 1.0f;
        asked_ = 0;
        round_ask_ms_ = 0.0;
        sure_ = tokens_ = 1.0;
        more_ = unmeasured_;
        if (at_once_ && gate.pays && gate.seen[1] > 0) {
            gate.rounds = 0;
        } else {
            gate = Gate{};
        }
    }

    /// A round begins.  `blocks`: the block may be asked in it.  `at_once`: the first draft call makes the whole
    /// block's guesses and the later ones only read them.  Returns whether it is asked at all.
    bool begin(bool blocks, const spec::DraftPolicy& policy, bool at_once = false) {
        ++round_;
        blocks_ = blocks;
        at_once_ = at_once;
        fixed_ = policy.fixed();
        asked_ = 0;
        round_ask_ms_ = 0.0;
        prev_ask_ms_ = ask_ms_;
        prev_asked_at_ = asked_at_;
        prev_prefetched_wait_ms_ = prefetched_wait_ms_;
        prev_prefetched_at_ = prefetched_at_;
        sure_ = tokens_ = 1.0;
        more_ = unmeasured_;
        mtp_cum_ = 1.0f;
        last_n_ = 0;
        one_ = (!fixed_ && at_[1]) ? ms_[1] : policy.cost_ms(1);   // a token alone is the measure, old or not
        // For fast at-once block drafters (e.g. DFlash2 with ask_ms < 0.25 * one_) already beating single-token
        // throughput, seed Gate's AR baseline from one_ instead of forcing two un-speculated AR probe rounds
        // (~44 ms) on rounds 25-26 of short generations. Periodic 96-round probes and slow-drafter gating stay intact.
        if (blocks && !fixed_ && at_once_ && gate.seen[0] == 0 && gate.seen[1] >= 24 &&
            fresh(asked_at_) && ask_ms_ > 0.0 && one_ > 0.0 && ask_ms_ < 0.25 * one_ &&
            gate.tokens[1] > 0.0 && gate.ms[1] > 0.0 && gate.tokens[1] * one_ > 1.05 * gate.ms[1]) {
            gate.seen[0] = 2;
            gate.tokens[0] = 2.0;
            gate.ms[0] = 2.0 * one_;
        }
        return blocks && (fixed_ || gate.ask());
    }

    /// Whether the block is asked for a guess more, the window having n of them.
    bool wants(int n) {
        const int to = n + 2;   // the window's tokens with this guess
        more_ = (!fixed_ && knows(to))
                    ? std::clamp((ms_[to] - round_ms(to - 1)) / one_, slope_clamp_lo_, kSlopeClampHi)
                    : unmeasured_;
        // asking takes time too: not when a guess the block were sure of would not pay for it (with at_once, only
        // the first call runs the block; later guesses are already computed)
        const double ask = (!fixed_ && measured_ && fresh(asked_at_) && (!at_once_ || n == 0)) ? ask_ms_ : 0.0;
        return sure_ * round_ms(to - 1) > tokens_ * (more_ * one_ + ask);
    }

    /// The block's guess after n others, right with probability p; asking took `ms`.  Returns whether it joins
    /// the window.
    bool takes(int n, double p, double ms) {
        round_ask_ms_ += ms;
        if (!fixed_) {
            if (ms > 0.0 && (!at_once_ || n == 0)) {
                ask_ms_ = fresh(asked_at_) ? ask_ms_ + 0.1 * (std::min(ms, 2.0 * ask_ms_) - ask_ms_) : ms;
                asked_at_ = round_;
            } else if (ms == 0.0 && asked_at_) {
                asked_at_ = round_;
            }
        }
        ++asked_;
        sure_ *= p;
        if (sure_ * round_ms(n + 1) <= tokens_ * more_ * one_) return false;
        tokens_ += sure_;
        return true;
    }

    /// AngelSpec D-cut: given an at-once block drafter's n draft probabilities p[0..n-1] (computed in `ask_ms` ms, or
    /// 0 when fused into the prior verify pass), choose the verification depth k in [0, n] maximizing expected
    /// tokens / ms using online per-position confidence calibration and measured verify latencies.
    /// Optional `conf_cut > 0` caps candidate depths via `df2_conf_cap(p, n, conf_cut)`.
    /// When `prefetched` is true and a fresh fused-wait EMA is available, uses the real exposed prefetched wait
    /// (`>= 0.2 ms`) as `ask_base` instead of standalone `ask_ms_` so async overlap does not over-bias toward wide k.
    int choose_block(const float* p, int n, double ask_ms, float conf_cut = 0.0f, bool prefetched = false,
                     bool force_max = false) {
        n = p ? std::clamp(n, 0, kMaxD) : 0;
        round_ask_ms_ += ask_ms;
        if (!fixed_) {
            if (ask_ms > 0.0) {
                ask_ms_ = fresh(asked_at_) ? ask_ms_ + 0.1 * (std::min(ask_ms, 2.0 * ask_ms_) - ask_ms_) : ask_ms;
                asked_at_ = round_;
            } else if (asked_at_) {
                asked_at_ = round_;   // keep measured draft cost fresh across consecutive fused single-sync rounds
            }
        }
        asked_ = n;
        for (int i = 0; i < n; ++i) last_p_[i] = p[i];
        last_n_ = n;
        if (n <= 0) return 0;
        if (force_max || dcut_force_max()) return n;
        const int cap = (conf_cut > 0.0f) ? df2_conf_cap(p, n, conf_cut) : n;
        if (cap <= 0) return 0;

        // Estimate marginal verify cost per extra token from fresh measured latencies
        const double step = fixed_ ? (0.25 * one_) : estimate_step_ms(n + 1);
        const double ask_base = fixed_
                                    ? 0.0
                                    : (prefetched && fresh(prefetched_at_))
                                          ? std::max(0.2, prefetched_wait_ms_)
                                          : (fresh(asked_at_) ? ask_ms_ : 0.0);
        auto cost_for = [&](int t) -> double {
            if (t <= 1) return ask_base + one_;
            if (!fixed_ && knows(t)) return ask_base + ms_[t];
            if (fixed_) return ask_base + one_ + step * double(t - 1);
            // Interpolate if bracketed by two fresh measurements, else extrapolate with measured marginal slope
            int lo = -1, hi = -1;
            for (int j = t - 1; j >= 1; --j)
                if (j == 1 || knows(j)) {
                    lo = j;
                    break;
                }
            for (int j = t + 1; j <= spec::DraftPolicy::kMaxT; ++j)
                if (knows(j)) {
                    hi = j;
                    break;
                }
            if (lo >= 1 && hi > lo) {
                const double vlo = lo == 1 ? one_ : ms_[lo];
                const double vhi = ms_[hi];
                return ask_base + vlo + (vhi - vlo) * double(t - lo) / double(hi - lo);
            }
            if (lo >= 1) {
                const double vlo = lo == 1 ? one_ : ms_[lo];
                return ask_base + vlo + step * double(t - lo);
            }
            return ask_base + one_ + step * double(t - 1);
        };

        int best_k = 0;
        double best_rate = 1.0 / std::max(1e-6, cost_for(1));
        double joint = 1.0;
        double exp_tok = 1.0;
        for (int k = 1; k <= cap; ++k) {
            const double pk = std::clamp(double(p[k - 1]) * cal(k - 1), 0.0, 0.995);
            joint *= pk;
            exp_tok += joint;
            const double rate = exp_tok / std::max(1e-6, cost_for(1 + k));
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        return best_k;
    }

    /// Update online per-position acceptance calibration after verifying `sent` draft tokens and accepting `right`.
    void observe_block(int sent, int right) {
        const int tested = std::min({sent, last_n_, right + 1});
        for (int i = 0; i < tested; ++i) {
            const double q = std::clamp(double(last_p_[i]), 0.01, 0.999);
            const double y = i < right ? 1.0 : 0.0;
            pred_sum_[i] = pred_sum_[i] * 0.92 + q;
            acc_sum_[i] = acc_sum_[i] * 0.92 + y;
        }
    }

    bool has_ask_ms() const { return fresh(asked_at_) && ask_ms_ > 0.0; }
    double ask_ms() const { return (!fixed_ && fresh(asked_at_)) ? ask_ms_ : 0.0; }
    double round_ask_ms() const { return round_ask_ms_; }

    /// Estimated verify window cost (ms) for `t` tokens using live measured latencies + `ask_base` draft cost.
    double estimate_window_ms(int t, double ask_base = -1.0) const {
        const double ab = ask_base >= 0.0 ? ask_base : ((!fixed_ && fresh(asked_at_)) ? ask_ms_ : 0.0);
        if (t <= 1) return ab + one_;
        if (!fixed_ && knows(t)) return ab + ms_[t];
        const double step = fixed_ ? (0.25 * one_) : estimate_step_ms(t);
        if (fixed_) return ab + one_ + step * double(t - 1);
        int lo = -1, hi = -1;
        for (int j = t - 1; j >= 1; --j)
            if (j == 1 || knows(j)) { lo = j; break; }
        for (int j = t + 1; j <= spec::DraftPolicy::kMaxT; ++j)
            if (knows(j)) { hi = j; break; }
        if (lo >= 1 && hi > lo) {
            const double vlo = lo == 1 ? one_ : ms_[lo];
            return ab + vlo + (ms_[hi] - vlo) * double(t - lo) / double(hi - lo);
        }
        if (lo >= 1) return ab + (lo == 1 ? one_ : ms_[lo]) + step * double(t - lo);
        return ab + one_ + step * double(t - 1);
    }

    /// Online calibrated per-position multiplier for depth `d` (0-based draft depth).
    double depth_cal(int d) const { return cal(std::clamp(d, 0, kMaxD - 1)); }

    /// MTP window > 4 cumulative confidence rule (separate DraftCumTable::Mtp bins + per-request adaptive threshold).
    void reset_mtp_request() { mtp_adapt_.reset(); }
    void set_mtp_cpu_scale(float cpu_scale) { mtp_adapt_.set_scales(cpu_scale); }
    float mtp_threshold() const { return mtp_adapt_.th(); }

    /// Whether asking the MTP block for draft `n` pays under BOTH the separate MTP cumulative confidence policy
    /// (`DraftCumTable::Mtp`, Basalt c30aefe1) AND measured per-round cost-aware rate maximization (`Guesses`).
    bool mtp_wants(int n) {
        if (n <= 0) return true;
        if (mtp_cum_ * draft_cum_acc(DraftCumTable::Mtp, 1.0f) < mtp_adapt_.th()) return false;
        if (fixed_ || !measured_) return true;
        const int to = n + 2;
        more_ = knows(to) ? std::clamp((ms_[to] - round_ms(to - 1)) / one_, 0.12, 0.85)
                          : std::clamp(estimate_step_ms(to) / std::max(1e-6, one_), 0.12, 0.85);
        const double ask = fresh(asked_at_) ? ask_ms_ : 0.0;
        const double next_e = (double) mtp_cum_ * (double) draft_cum_acc(DraftCumTable::Mtp, 1.0f);
        return next_e * (round_ms(to - 1) + round_ask_ms_) > tokens_ * (more_ * one_ + ask);
    }

    /// Record MTP draft `n` (probability `p`, latency `ms`) and return whether it joins the verify window.
    /// Drops drafts that fail either the adaptive `DraftCumTable::Mtp` threshold or marginal verify cost-rate
    /// (matching Basalt `qfn_session.cpp:366` / `decode.cpp:247` window trimming so unprofitable tail drafts never
    /// trigger wasted CPU RAM expert reads or extra D2H logits copies).
    bool mtp_takes(int n, double p, double ms) {
        round_ask_ms_ += ms;
        if (!fixed_) {
            if (ms > 0.0) {
                ask_ms_ = fresh(asked_at_) ? ask_ms_ + 0.1 * (std::min(ms, 2.0 * ask_ms_) - ask_ms_) : ms;
                asked_at_ = round_;
            } else if (ms == 0.0 && asked_at_) {
                asked_at_ = round_;
            }
        }
        ++asked_;
        if (n >= 0 && n < kMaxD) {
            last_p_[n] = (float) p;
            last_n_ = std::max(last_n_, n + 1);
        }
        mtp_cum_ *= draft_cum_acc(DraftCumTable::Mtp, (float) p);
        if (mtp_cum_ < mtp_adapt_.th()) return false;
        if (!fixed_ && measured_) {
            const int to = n + 2;
            const double m = knows(to) ? std::clamp((ms_[to] - round_ms(to - 1)) / one_, 0.12, 0.85)
                                       : std::clamp(estimate_step_ms(to) / std::max(1e-6, one_), 0.12, 0.85);
            if ((double) mtp_cum_ * (round_ms(n + 1) + round_ask_ms_) <= tokens_ * m * one_) return false;
        }
        tokens_ += (double) mtp_cum_;
        return true;
    }

    /// Update per-request MTP cumulative threshold from verified window (`sent` drafts offered, `right` accepted).
    void observe_mtp(int sent, int right) {
        const int n = std::min(sent, last_n_);
        if (n > 0) mtp_adapt_.observe(last_p_, n, right);
    }

    /// STRATA_POLY_MTP_CUM override: -1 unset (auto: on when mtp_window > 4), 0 forced off, 1 forced on.
    static int mtp_cum_env() {
        const char* v = env::env_nonempty_str("STRATA_POLY_MTP_CUM");
        if (!v) return -1;
        return v[0] == '0' ? 0 : 1;
    }

    /// Set default dcut minimum marginal slope (fraction of one_ per extra token) used when
    /// STRATA_POLY_DCUT_MIN_SLOPE is unset (default 0.16).
    void set_default_min_slope(double v) noexcept {
        if (v > 0.0 && v < 0.9) default_min_slope_ = v;
    }

    /// Opt-in Step-1 flat slope prior (default false): when true and `min_slope < 0.10`,
    /// `estimate_step_ms()` uses `min_slope * one_` before the first `t >= 2` measurement instead
    /// of the legacy `0.25 * one_` fallback. Preserved across `soft_reset_for_request()`.
    void set_flat_step1_prior(bool on) noexcept { flat_step1_prior_ = on; }

    /// Configure marginal cost prior (`unmeasured`) and measured-slope lower clamp (`clamp_lo`) for
    /// linear `wants()/takes()` drafting (both as fractions of `one_`). Invalid or non-positive values
    /// fail closed to the baseline defaults (`kUnmeasured=0.35`, `kSlopeClampLo=0.20`).
    /// Preserved across `soft_reset_for_request()`.
    void set_linear_slope_bounds(double unmeasured, double clamp_lo) noexcept {
        unmeasured_ = (std::isfinite(unmeasured) && unmeasured > 0.0 && unmeasured <= kSlopeClampHi)
                          ? unmeasured
                          : kUnmeasured;
        slope_clamp_lo_ = (std::isfinite(clamp_lo) && clamp_lo > 0.0 && clamp_lo <= kSlopeClampHi)
                              ? clamp_lo
                              : kSlopeClampLo;
        more_ = unmeasured_;
    }

    double linear_unmeasured() const noexcept { return unmeasured_; }
    double linear_clamp_lo() const noexcept { return slope_clamp_lo_; }

    /// Configure per-request/slot priors in one call (default dcut min_slope, step-1 flat prior,
    /// and Metal hardware-tier linear wants()/takes() slope bounds when all_cached is true).
    void configure_priors(double min_slope, bool flat_step1_prior, bool all_cached) noexcept {
        set_default_min_slope(min_slope);
        set_flat_step1_prior(flat_step1_prior);
#if defined(STRATA_GPU_METAL)
        double unmeasured = 0.0;
        double clamp_lo = 0.0;
        if (all_cached && metal_detail::metal_linear_guess_slope_defaults(unmeasured, clamp_lo)) {
            set_linear_slope_bounds(unmeasured, clamp_lo);
        } else {
            set_linear_slope_bounds(kUnmeasured, kSlopeClampLo);
        }
#else
        (void) all_cached;
        set_linear_slope_bounds(kUnmeasured, kSlopeClampLo);
#endif
    }

    static bool dcut_enabled() {
        static const bool on = env::env_flag_default("STRATA_DCUT", true);
        return on;
    }

    /// Test-only runtime override for dcut_force_max_mode(): -1 = env, 0 = off, 1 = on.
    static void set_dcut_force_max_for_test(int mode) noexcept { dcut_force_max_override_() = mode; }

    /// Tri-state STRATA_POLY_DCUT_FORCE_MAX mode: -1 = unset (defer to engine), 0 = explicitly off, 1 = explicitly on.
    static int dcut_force_max_mode() noexcept {
        const int ov = dcut_force_max_override_();
        if (ov >= 0) return ov != 0 ? 1 : 0;
        static const int env_mode = []() noexcept -> int {
            const char* v = env::env_nonempty_str("STRATA_POLY_DCUT_FORCE_MAX");
            if (!v) return -1;
            return v[0] == '1' ? 1 : 0;
        }();
        return env_mode;
    }

    static bool dcut_force_max() noexcept { return dcut_force_max_mode() == 1; }

    /// Record actual host wait time spent finishing an async fused draft (e.g. async finish_fused_draft)
    /// without perturbing ask_ms_ (which tracks full standalone draft latency). Updates prefetched_wait_ms_ EMA.
    void add_fused_wait_ms(double ms) {
        if (ms > 0.0) round_ask_ms_ += ms;
        if (!fixed_) {
            const double w = std::max(0.0, ms);
            prefetched_wait_ms_ =
                fresh(prefetched_at_)
                    ? prefetched_wait_ms_ +
                          0.15 * (std::min(w, std::max(2.0 * prefetched_wait_ms_, 4.0)) - prefetched_wait_ms_)
                    : w;
            prefetched_at_ = round_;
        }
    }

    /// Test-only runtime override for tree16_adapt_enabled(): -1 = env, 0 = off, 1 = on.
    static void set_tree16_adapt_override_for_test(int mode) noexcept { tree16_adapt_override_() = mode; }

    /// Opt-in Apple10 Metal depth-adaptive Tree16 selector + 3-bucket {4, 8, 12} controller (default OFF).
    static bool tree16_adapt_enabled() noexcept {
        const int ov = tree16_adapt_override_();
        if (ov >= 0) return ov != 0;
#if defined(STRATA_GPU_METAL)
        static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_TREE16_ADAPT");
        if (env >= 0) return env != 0;
        return metal_detail::metal_tier_defaults_now().tree16_adapt;
#else
        return false;
#endif
    }

    /// Estimated round time (verify+draft+keep, ms) for fixed Tree16 ICB buckets b in {4, 8, 12}.
    /// Unmeasured buckets scale smoothly from any measured bucket via prior ratios (1.00 : 1.09 : 1.18)
    /// so cold-start rounds never thrash or probe bogus bucket sizes.
    double tree16_bucket_ms(int b) const noexcept {
        const int idx = tree16_adapt_bucket_idx_(b);
        if (idx < 0) return kTree16PriorMs[1];
        if (t16_measured_[idx]) return t16_ms_[idx];
        int anchor = -1;
        int best_dist = 99;
        for (int i = 0; i < 3; ++i) {
            if (!t16_measured_[i]) continue;
            const int d = std::abs(i - idx);
            if (d < best_dist) {
                best_dist = d;
                anchor = i;
            }
        }
        if (anchor >= 0) {
            return t16_ms_[anchor] * (kTree16PriorRatio[idx] / kTree16PriorRatio[anchor]);
        }
        return kTree16PriorMs[idx];
    }

    int tree16_bucket_seen(int b) const noexcept {
        const int idx = tree16_adapt_bucket_idx_(b);
        return idx >= 0 ? t16_seen_[idx] : 0;
    }

    bool tree16_bucket_measured(int b) const noexcept {
        const int idx = tree16_adapt_bucket_idx_(b);
        return idx >= 0 && t16_measured_[idx];
    }

    /// Observe actual round time for a Tree16 fixed bucket b in {4, 8, 12}.
    /// Ignores ICB-capture (`recorded`), cold-swap (`warmup`), each bucket's very first observation
    /// (`t16_seen_[idx] == 0`), and transient `> 2x` latency spikes so cold captures never pollute the EMA.
    void observe_tree16_bucket(int b, double round_ms, bool recorded, bool warmup) noexcept {
        const int idx = tree16_adapt_bucket_idx_(b);
        if (idx < 0) return;
        if (recorded || warmup || !std::isfinite(round_ms) || round_ms <= 0.1) return;
        if (t16_seen_[idx] == 0) {
            ++t16_seen_[idx];
            return;
        }
        const double ref = tree16_bucket_ms(b);
        if (!t16_measured_[idx]) {
            if (round_ms > 2.0 * ref && t16_high_streak_[idx] < 2) {
                ++t16_high_streak_[idx];
                return;
            }
            t16_ms_[idx] = round_ms;
            t16_measured_[idx] = true;
            t16_high_streak_[idx] = 0;
            ++t16_seen_[idx];
            return;
        }
        if (round_ms > 2.0 * t16_ms_[idx] && t16_high_streak_[idx] < 2) {
            ++t16_high_streak_[idx];
            return;
        }
        t16_high_streak_[idx] = 0;
        const double sample = std::clamp(round_ms, 0.5 * t16_ms_[idx], 2.0 * t16_ms_[idx]);
        t16_ms_[idx] += 0.15 * (sample - t16_ms_[idx]);
        ++t16_seen_[idx];
    }

    /// Update online per-depth acceptance calibration from a verified PolyTreeSpec16 window.
    /// `depth[0..n-1]` is `tree.depth`, `prob[0..n-1]` holds cumulative hit probabilities (`prob[0] = 1.0f`,
    /// `prob[b] = dp[b - 1]` for `b >= 1`), and `accepted_depth` is the accepted draft count (`right`).
    /// When `stopped_early` is true (EOS/max_new cut verification short), only accepted depths are updated.
    void observe_tree16_depths(const uint8_t* depth, const float* prob, int n, int accepted_depth,
                               bool stopped_early = false) noexcept {
        if (!depth || !prob || n <= 1) return;
        const int lim = std::min(n, PolyTreeSpec16::kMaxN);
        double sum_p[kMaxD] = {};
        int cnt[kMaxD] = {};
        int max_d = 0;
        for (int b = 1; b < lim; ++b) {
            const int dep = (int) depth[b];
            if (dep >= 1 && dep <= kMaxD) {
                const int di = dep - 1;
                const double p = std::isfinite(prob[b]) ? std::clamp((double) prob[b], 0.0, 1.0) : 0.0;
                sum_p[di] += p;
                ++cnt[di];
                if (dep > max_d) max_d = dep;
            }
        }
        const int update_lim = stopped_early ? std::min(max_d, accepted_depth) : max_d;
        for (int dep = 1; dep <= update_lim; ++dep) {
            const int di = dep - 1;
            if (cnt[di] <= 0) continue;
            const double q = std::clamp(sum_p[di], 0.01, 0.999);
            const double y = (accepted_depth >= dep) ? 1.0 : 0.0;
            pred_sum_[di] = pred_sum_[di] * 0.95 + q;
            acc_sum_[di] = acc_sum_[di] * 0.95 + y;
        }
    }

    /// Record a real 1-token verify duration (e.g. from df2_needs_seed() eval) into `ms_[1]` and
    /// `policy`'s 1-token cost without incrementing `round_` or perturbing `gate.seen/tokens/ms`.
    void seed_one_ms(spec::DraftPolicy& policy, double ms) {
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        if (!fixed_) {
            const double sample = (at_[1] > 0 && ms_[1] > 0.0) ? std::min(ms, 2.0 * ms_[1]) : ms;
            ms_[1] = (at_[1] > 0 && ms_[1] > 0.0) ? (ms_[1] + 0.1 * (sample - ms_[1])) : sample;
            at_[1] = std::max<long long>(round_, 1);
            measured_ = true;
        }
        policy.observe_forced(1, ms);
    }

    /// The round is over: a window of t tokens wrote `wrote` of them in `ms`.  Returns the time as it counts,
    /// which is the policy's too: none for a round that recorded launches or had cold-expert swap warm-up churn,
    /// which took many rounds' time and would otherwise pollute `ms_[t]` or falsely trip `gate`.
    /// `fused`: true when the window also ran the next round's draft block inside the same GPU sync.
    /// `warmup`: true when cold experts were swapped into VRAM during this round (Magnitude 60f1ffe3e).
    double end(int t, int wrote, double ms, bool recorded, bool fused = false, bool warmup = false) {
        if (recorded || warmup) {
            ask_ms_ = prev_ask_ms_;
            asked_at_ = prev_asked_at_;
            prefetched_wait_ms_ = prev_prefetched_wait_ms_;
            prefetched_at_ = prev_prefetched_at_;
            return 0.0;
        }
        if (fixed_) return ms;
        t = std::clamp(t, 1, spec::DraftPolicy::kMaxT);
        // ms_[t] tracks verify time without draft time so fused single-sync drafts do not inflate marginal verify cost.
        // Never double-subtract when this round already ran an explicit draft (round_ask_ms_ > 0).
        const double fused_draft_ms = (fused && round_ask_ms_ <= 0.0 && fresh(asked_at_)) ? ask_ms_ : 0.0;
        const double vms = std::max(0.0, ms - round_ask_ms_ - fused_draft_ms);
        const double sample = knows(t) ? std::min(vms, 2.0 * ms_[t]) : vms;
        ms_[t] = knows(t) ? ms_[t] + 0.1 * (sample - ms_[t]) : sample;
        at_[t] = round_;
        measured_ = true;
        const double ask_cap = asked_ > 0 && fresh(asked_at_)
                                   ? std::min(round_ask_ms_, 2.0 * ask_ms_ * (at_once_ ? 1 : asked_))
                                   : round_ask_ms_;
        const double seen_ms = sample + ask_cap + fused_draft_ms;
        if (blocks_) gate.saw(asked_ > 0, wrote, seen_ms);
        return seen_ms;
    }

private:
    static constexpr double kTree16PriorMs[3] = {13.8, 15.0, 16.3};
    static constexpr double kTree16PriorRatio[3] = {1.00, 1.09, 1.18};
    static int tree16_adapt_bucket_idx_(int b) noexcept {
        return (b == 4) ? 0 : ((b == 8) ? 1 : ((b == 12) ? 2 : -1));
    }
    static int& tree16_adapt_override_() noexcept {
        static int mode = -1;
        return mode;
    }
    static int& dcut_force_max_override_() noexcept {
        static int mode = -1;
        return mode;
    }
    static constexpr int kMaxD = spec::DraftPolicy::kMaxT;
    bool fresh(long long at) const { return at && round_ - at <= (at_once_ ? kFreshAtOnce : kFresh); }
    bool knows(int t) const { return t >= 1 && t <= spec::DraftPolicy::kMaxT && fresh(at_[t]); }
    double cal(int i) const {
        // Empirical-Bayes pooled shrinkage: tail positions with few observations inherit overall
        // drafter over/under-confidence from observed positions, adapting rapidly on short generations.
        double tot_acc = 0.0, tot_pred = 0.0;
        for (int j = 0; j < kMaxD; ++j) {
            tot_acc += acc_sum_[j];
            tot_pred += pred_sum_[j];
        }
        const double g_cal = (tot_acc + 4.0) / (tot_pred + 4.0);
        return std::clamp((acc_sum_[i] + 4.0 * g_cal) / (pred_sum_[i] + 4.0), 0.55, 1.15);
    }
    double estimate_step_ms(int max_t) const {
        static const double env_min_slope = [] {
            const char* v = env::env_nonempty_str("STRATA_POLY_DCUT_MIN_SLOPE");
            if (v) {
                const double x = std::atof(v);
                if (x > 0.0 && x < 0.9) return x;
            }
            return -1.0;
        }();
        const double min_slope = env_min_slope > 0.0 ? env_min_slope : default_min_slope_;
        int hi = -1;
        for (int t = std::min(max_t, spec::DraftPolicy::kMaxT); t >= 2; --t)
            if (knows(t)) {
                hi = t;
                break;
            }
        if (hi >= 2 && one_ > 0.0) {
            const double slope = (ms_[hi] - one_) / double(hi - 1);
            return std::clamp(slope, min_slope * one_, 0.95 * one_);
        }
        if (flat_step1_prior_ && one_ > 0.0 && min_slope < 0.10) {
            return min_slope * one_;
        }
        return 0.25 * one_;
    }
    // what a round with a window of t tokens takes: as measured, or a token more than the next shorter one
    double round_ms(int t) const {
        return t <= 1 ? one_ : (!fixed_ && knows(t)) ? ms_[t] : round_ms(t - 1) + unmeasured_ * one_;
    }

    long long round_ = 0;                            // the first is 1
    double ms_[spec::DraftPolicy::kMaxT + 1] = {};   // a round's verify time by its window's tokens
    long long at_[spec::DraftPolicy::kMaxT + 1] = {};   // the round that time is of; 0: none yet
    double ask_ms_ = 0.0, prev_ask_ms_ = 0.0;        // what one guess (or block) takes
    long long asked_at_ = 0, prev_asked_at_ = 0;
    double prefetched_wait_ms_ = 0.0, prev_prefetched_wait_ms_ = 0.0;
    long long prefetched_at_ = 0, prev_prefetched_at_ = 0;
    bool measured_ = false;                          // some round's time is known: asking can be weighed against it
    // online per-position calibration for AngelSpec D-cut
    double pred_sum_[kMaxD] = {};
    double acc_sum_[kMaxD] = {};
    float last_p_[kMaxD] = {};
    int last_n_ = 0;
    // separate MTP cumulative confidence policy (DraftCumTable::Mtp; c30aefe1)
    DraftCumAdapt mtp_adapt_{DraftCumTable::Mtp};
    float mtp_cum_ = 1.0f;
    // of the round
    bool blocks_ = false;
    bool at_once_ = false;
    bool fixed_ = false;
    int asked_ = 0;
    double round_ask_ms_ = 0.0;
    double one_ = 1.0, more_ = kUnmeasured, sure_ = 1.0, tokens_ = 1.0;
    double unmeasured_ = kUnmeasured;
    double slope_clamp_lo_ = kSlopeClampLo;
    double default_min_slope_ = 0.16;
    bool flat_step1_prior_ = false;
    // online fixed-bucket {4, 8, 12} round-time EMA for opt-in STRATA_METAL_TREE16_ADAPT=1
    double t16_ms_[3] = {kTree16PriorMs[0], kTree16PriorMs[1], kTree16PriorMs[2]};
    int t16_seen_[3] = {};
    int t16_high_streak_[3] = {};
    bool t16_measured_[3] = {};
};

/// Select the highest expected-tokens/ms fixed Tree16 ICB bucket B in {4, 8, 12} (<= bt16.n and <= max_allowed)
/// by greedily growing nested best-first connected subtrees rooted at node 0.
/// Writes the chosen node indices (in `bt16` DFS numbering) into `sel_order_out[0..B-1]` if non-null.
/// Never emits unbucketed sizes (5, 6, 7, 9, 10, 11, 13..15) when `bt16.n >= 4 && max_allowed >= 4`.
/// Falls back to `bt16.n` if `bt16.n < 4 && bt16.n <= max_allowed`, else `0`.
inline int choose_tree16_bucket(const PolyTreeSpec16& bt16, const float* bt_prob, int max_allowed,
                                const Guesses& guesses, int* sel_order_out = nullptr) noexcept {
    const int tn = std::clamp((int) bt16.n, 0, PolyTreeSpec16::kMaxN);
    if (tn <= 0 || max_allowed <= 0 || !bt_prob) return 0;
    if (tn < 4 || max_allowed < 4) {
        if (tn <= max_allowed) {
            if (sel_order_out) {
                for (int i = 0; i < tn; ++i) sel_order_out[i] = i;
            }
            return tn;
        }
        return 0;
    }

    bool in_sub[PolyTreeSpec16::kMaxN] = {};
    int sel_order[PolyTreeSpec16::kMaxN] = {};
    double exp_at[PolyTreeSpec16::kMaxN + 1] = {};
    in_sub[0] = true;
    sel_order[0] = 0;
    exp_at[1] = 1.0;

    int built = 1;
    for (int sz = 2; sz <= tn; ++sz) {
        int best_b = -1;
        double best_p = -1.0;
        for (int b = 1; b < tn; ++b) {
            if (in_sub[b]) continue;
            const int par = (int) bt16.parent[b];
            if (par < 0 || par >= tn || !in_sub[par]) continue;
            const int dep = (int) bt16.depth[b];
            const double raw_p = std::isfinite(bt_prob[b]) ? std::max(0.0, (double) bt_prob[b]) : 0.0;
            const double cal_p = std::clamp(raw_p * guesses.depth_cal(std::max(0, dep - 1)), 0.0, 0.995);
            if (cal_p > best_p) {
                best_p = cal_p;
                best_b = b;
            }
        }
        if (best_b < 0) break;
        in_sub[best_b] = true;
        sel_order[sz - 1] = best_b;
        exp_at[sz] = exp_at[sz - 1] + best_p;
        built = sz;
    }

    const bool has4 = (4 <= built && 4 <= max_allowed);
    const bool has8 = (8 <= built && 8 <= max_allowed);
    const bool has12 = (12 <= built && 12 <= max_allowed);
    int best_B = 0;
    if (!has8) {
        best_B = has4 ? 4 : 0;
    } else {
        // Anchor cold start smoothly on B=8 and require a clear margin before triggering an unmeasured bucket capture.
        const double r8 = exp_at[8] / std::max(1e-6, guesses.tree16_bucket_ms(8));
        best_B = 8;
        double best_rate = r8;
        if (has12) {
            const double r12 = exp_at[12] / std::max(1e-6, guesses.tree16_bucket_ms(12));
            const double m12 = guesses.tree16_bucket_measured(12) ? 1.00 : 1.03;
            if (r12 > m12 * r8) {
                best_B = 12;
                best_rate = r12;
            }
        }
        if (has4 && guesses.tree16_bucket_seen(8) >= 1) {
            const double r4 = exp_at[4] / std::max(1e-6, guesses.tree16_bucket_ms(4));
            const double m4 = guesses.tree16_bucket_measured(4) ? 1.01 : 1.05;
            if (r4 > m4 * r8 && r4 > best_rate) {
                best_B = 4;
                best_rate = r4;
            }
        }
    }
    if (best_B <= 0) return 0;
    if (sel_order_out) {
        for (int i = 0; i < best_B; ++i) sel_order_out[i] = sel_order[i];
    }
    return best_B;
}

/// Select the optimal fixed bucket B in {4, 8, 12} (<= min(bt16.n, max_allowed)) and, when B < bt16.n,
/// rebuild a canonical DFS PolyTreeSpec16 into `pruned_out` with remapped draft tokens/probs in `out_d`/`out_dp`.
/// Returns `&bt16` when B == bt16.n, `&pruned_out` when pruned, or `nullptr` if no valid bucket fits.
inline const PolyTreeSpec16* select_and_prune_tree16_bucket(
    const PolyTreeSpec16& bt16, const int32_t* bt_tok, const float* bt_prob, int max_allowed,
    const Guesses& guesses, PolyTreeSpec16& pruned_out, int32_t* out_d, float* out_dp, int& out_t) noexcept {
    const int tn = std::clamp((int) bt16.n, 0, PolyTreeSpec16::kMaxN);
    if (tn < 4 || max_allowed < 4 || !bt_tok || !bt_prob || !out_d || !out_dp) return nullptr;
    int sel_order[PolyTreeSpec16::kMaxN] = {};
    const int best_B = choose_tree16_bucket(bt16, bt_prob, max_allowed, guesses, sel_order);
    if ((best_B != 4 && best_B != 8 && best_B != 12) || best_B > tn || best_B > max_allowed) return nullptr;
    if (best_B == tn) {
        for (int b = 1; b < tn; ++b) {
            out_d[b - 1] = bt_tok[b];
            out_dp[b - 1] = bt_prob[b];
        }
        out_t = tn;
        return &bt16;
    }
    int old_to_sub[PolyTreeSpec16::kMaxN];
    for (int i = 0; i < PolyTreeSpec16::kMaxN; ++i) old_to_sub[i] = -1;
    int8_t raw_par[PolyTreeSpec16::kMaxN] = {};
    for (int i = 0; i < best_B; ++i) {
        const int ob = sel_order[i];
        old_to_sub[ob] = i;
        raw_par[i] = (i == 0) ? (int8_t) -1 : (int8_t) old_to_sub[(int) bt16.parent[ob]];
    }
    int new_to_sub[PolyTreeSpec16::kMaxN] = {};
    rebuild_poly_tree16_dfs(raw_par, best_B, &pruned_out, nullptr, new_to_sub);
    if ((int) pruned_out.n != best_B || pruned_out.n < 2) return nullptr;
    for (int b = 1; b < best_B; ++b) {
        const int ob = sel_order[new_to_sub[b]];
        out_d[b - 1] = bt_tok[ob];
        out_dp[b - 1] = bt_prob[ob];
    }
    out_t = best_B;
    return &pruned_out;
}

}  // namespace strata::poly
