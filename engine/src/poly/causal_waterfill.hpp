#pragma once

// engine/src/poly/causal_waterfill.hpp - Standalone, header-only F0-causal pre-sampling
// unary waterfilling and lossless batched Leviathan budget-deadlock helpers.
//
// Zero engine/GPU dependencies (C++20 stdlib + batch_budget.hpp value types only), zero heap
// allocations on hot paths, pure value types with no mutable global state.

#include "batch_budget.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::poly {

/// Compute max_j softmax(v_j / draw_temp)_j strictly from pre-sampling unary top-K logits
/// `topval[0..top_k-1]`. Never reads any sampled draft token or RNG output, so the result
/// is 100% F0-measurable (guarantees exact TVD == 0 under Leviathan rejection sampling).
inline float compute_f0_unary_max_prob(const float* topval, int top_k, float draw_temp,
                                       float output_multiplier = 1.0f,
                                       float logit_softcap = 0.0f) noexcept {
    constexpr float kFallback = 0.75f;
    constexpr float kMinProb = 0.05f;
    constexpr float kMaxProb = 0.995f;
    constexpr double kMinTemp = 1e-4;

    if (!topval || top_k <= 0 || !std::isfinite(draw_temp) || !(draw_temp > 0.0f) ||
        !std::isfinite(output_multiplier)) {
        return kFallback;
    }

    const bool use_softcap = std::isfinite(logit_softcap) && logit_softcap > 0.0f;
    const double mult = static_cast<double>(output_multiplier);
    const double sc = static_cast<double>(logit_softcap);
    const double inv_dt = 1.0 / std::max(static_cast<double>(draw_temp), kMinTemp);

    auto transform = [&](float raw, double& out) noexcept -> bool {
        if (!std::isfinite(raw)) return false;
        double s = static_cast<double>(raw) * mult;
        if (use_softcap) {
            s = sc * std::tanh(s / sc);
        }
        if (!std::isfinite(s)) return false;
        out = s;
        return true;
    };

    double sum_exp = 0.0;
    if (top_k <= 64) {
        double vals[64];
        int n_valid = 0;
        double max_s = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < top_k; ++j) {
            double s = 0.0;
            if (!transform(topval[j], s)) continue;
            vals[n_valid++] = s;
            if (s > max_s) max_s = s;
        }
        if (n_valid == 0 || !std::isfinite(max_s)) return kFallback;
        for (int j = 0; j < n_valid; ++j) {
            sum_exp += std::exp((vals[j] - max_s) * inv_dt);
        }
    } else {
        int n_valid = 0;
        double max_s = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < top_k; ++j) {
            double s = 0.0;
            if (!transform(topval[j], s)) continue;
            ++n_valid;
            if (s > max_s) max_s = s;
        }
        if (n_valid == 0 || !std::isfinite(max_s)) return kFallback;
        for (int j = 0; j < top_k; ++j) {
            double s = 0.0;
            if (!transform(topval[j], s)) continue;
            sum_exp += std::exp((s - max_s) * inv_dt);
        }
    }

    if (!std::isfinite(sum_exp) || !(sum_exp >= 1.0)) return kFallback;
    const double p_max = 1.0 / sum_exp;
    if (!std::isfinite(p_max)) return kFallback;
    return std::clamp(static_cast<float>(p_max), kMinProb, kMaxProb);
}

/// Fixed-size 4-bin x 16-depth online Bayesian calibrator mapping F0 pre-sampling unary
/// max-probabilities to calibrated per-depth acceptance probabilities, with exact right-censoring.
class CausalUnaryBinCalibrator {
public:
    static constexpr int kMaxDepth = 16;
    static constexpr int kNumBins = 4;
    // Bin edges {0.50, 0.75, 0.95} align the 0.75 fallback / causal proxy with neutral bin 2 (prior 0.75).
    static constexpr std::array<float, kNumBins - 1> kBinEdges = {0.50f, 0.75f, 0.95f};
    static constexpr std::array<double, kNumBins> kBinPrior = {0.55, 0.65, 0.75, 0.86};
    static constexpr double kDefaultDecay = 0.97;
    static constexpr double kDefaultPriorStrength = 4.0;
    static constexpr double kClampLo = 0.15;
    static constexpr double kClampHi = 0.96;

    CausalUnaryBinCalibrator(double decay = kDefaultDecay,
                             double prior_strength = kDefaultPriorStrength) noexcept
        : decay_((std::isfinite(decay) && decay > 0.0 && decay <= 1.0) ? decay : kDefaultDecay),
          prior_strength_((std::isfinite(prior_strength) && prior_strength > 0.0)
                              ? prior_strength
                              : kDefaultPriorStrength) {
        reset();
    }

    /// Quantize raw unary max-prob into [0, 3]; non-finite values and 0.75f map to neutral bin 2 (0.75 prior).
    static int bin_of(float raw_u) noexcept {
        if (!std::isfinite(raw_u)) return 2;
        if (raw_u < kBinEdges[0]) return 0;
        if (raw_u < kBinEdges[1]) return 1;
        if (raw_u < kBinEdges[2]) return 2;
        return 3;
    }

    double calibrated_prob(int depth, float raw_u) const noexcept {
        const size_t d = static_cast<size_t>(std::clamp(depth, 0, kMaxDepth - 1));
        const size_t b = static_cast<size_t>(bin_of(raw_u));
        const double num = acc_sum_[d][b] + prior_strength_ * kBinPrior[b];
        const double den = cnt_sum_[d][b] + prior_strength_;
        const double p = (den > 0.0 && std::isfinite(num / den)) ? (num / den) : kBinPrior[b];
        return std::clamp(p, kClampLo, kClampHi);
    }

    /// Observe verification outcomes for one lane with exact right-censoring: only depths
    /// [0 .. min(eval_limit, accepted + 1) - 1] were actually tested; drafts after the first
    /// rejection or beyond evaluated_cap (e.g. EOS / max_new stop) are right-censored.
    void observe_lane(const float* unary_probs, int sent, int accepted,
                      int evaluated_cap = -1) noexcept {
        if (!unary_probs || sent <= 0) return;
        const int s = std::min(sent, kMaxDepth);
        const int acc = std::clamp(accepted, 0, s);
        const int eval_limit = (evaluated_cap >= 0) ? std::min(s, evaluated_cap) : s;
        const int tested = std::min(eval_limit, acc + 1);

        for (int d = 0; d < tested; ++d) {
            const float raw = unary_probs[d];
            if (!std::isfinite(raw)) continue;
            const size_t sd = static_cast<size_t>(d);
            const size_t sb = static_cast<size_t>(bin_of(raw));
            const double y = (d < acc) ? 1.0 : 0.0;
            cnt_sum_[sd][sb] = cnt_sum_[sd][sb] * decay_ + 1.0;
            acc_sum_[sd][sb] = acc_sum_[sd][sb] * decay_ + y;
            obs_count_[sd][sb] += 1;
        }
    }

    void reset() noexcept {
        for (auto& row : cnt_sum_) row.fill(0.0);
        for (auto& row : acc_sum_) row.fill(0.0);
        for (auto& row : obs_count_) row.fill(0);
    }

    uint64_t observations(int depth, int bin) const noexcept {
        if (depth < 0 || depth >= kMaxDepth || bin < 0 || bin >= kNumBins) return 0;
        return obs_count_[static_cast<size_t>(depth)][static_cast<size_t>(bin)];
    }

    double decay() const noexcept { return decay_; }
    double prior_strength() const noexcept { return prior_strength_; }

private:
    double decay_ = kDefaultDecay;
    double prior_strength_ = kDefaultPriorStrength;
    std::array<std::array<double, kNumBins>, kMaxDepth> cnt_sum_{};
    std::array<std::array<double, kNumBins>, kMaxDepth> acc_sum_{};
    std::array<std::array<uint64_t, kNumBins>, kMaxDepth> obs_count_{};
};

/// Output window-count allocation for fixed total row budget R under F0-causal waterfilling.
struct CausalWaterfillPlan {
    int n_lanes = 0;
    int total_rows = 0;
    std::array<int, 64> win_counts{};
};

/// Compute a cross-lane symmetric per-depth calibrated probability vector by averaging
/// `cal.calibrated_prob(d, lanes[i].probs[d])` across all eligible lanes with `avail > d`
/// (fallback `0.75f` when no lane has depth `d` available).
/// Feeding this identical vector into all stochastic lanes during `BatchBudgetAllocator::allocate()`
/// preserves batch-mean E(R) while keeping R < 32 shape snapping strictly 1 canonical ICB tuple per bucket.
inline void compute_symmetric_causal_probs(
    const LaneDraftInput* lanes, int n_lanes,
    const CausalUnaryBinCalibrator& cal,
    std::array<float, CausalUnaryBinCalibrator::kMaxDepth>& out_probs) noexcept {
    constexpr int kMaxD = CausalUnaryBinCalibrator::kMaxDepth;
    out_probs.fill(0.75f);
    if (!lanes || n_lanes <= 0) return;

    const int B = std::min(n_lanes, 64);
    for (int d = 0; d < kMaxD; ++d) {
        double sum = 0.0;
        int cnt = 0;
        for (int i = 0; i < B; ++i) {
            const LaneDraftInput& L = lanes[i];
            if (L.stop || !L.probs || L.avail <= d || L.max_win <= 1 ||
                L.rem_new <= 1 || L.rem_ctx <= 1) {
                continue;
            }
            sum += cal.calibrated_prob(d, L.probs[d]);
            ++cnt;
        }
        if (cnt > 0) {
            out_probs[static_cast<size_t>(d)] =
                static_cast<float>(std::clamp(sum / static_cast<double>(cnt),
                                              CausalUnaryBinCalibrator::kClampLo,
                                              CausalUnaryBinCalibrator::kClampHi));
        }
    }
}

namespace detail {

template <class ProbFn>
inline CausalWaterfillPlan plan_causal_waterfill_fixed_r_impl(
    const LaneDraftInput* lanes, int n_lanes, int target_r,
    int min_elig_win, ProbFn&& prob_at) noexcept {
    CausalWaterfillPlan plan{};
    if (!lanes || n_lanes <= 0) return plan;

    constexpr int kMaxLanes = 64;
    constexpr int kMaxDepth = CausalUnaryBinCalibrator::kMaxDepth;
    const int B = std::min(n_lanes, kMaxLanes);
    plan.n_lanes = B;

    std::array<int, kMaxLanes> max_w{};
    std::array<std::array<double, kMaxDepth>, kMaxLanes> gain{};

    for (int i = 0; i < B; ++i) {
        const size_t si = static_cast<size_t>(i);
        plan.win_counts[si] = 1;
        const LaneDraftInput& L = lanes[i];
        if (L.stop || !L.probs || L.avail <= 0 || L.max_win <= 1 ||
            L.rem_new <= 1 || L.rem_ctx <= 1) {
            max_w[si] = 1;
            continue;
        }
        const int64_t extra = std::min<int64_t>({
            static_cast<int64_t>(L.avail),
            static_cast<int64_t>(L.max_win - 1),
            L.rem_new - 1,
            L.rem_ctx - 1,
            static_cast<int64_t>(kMaxDepth),
        });
        const int cap_i = static_cast<int>(std::max<int64_t>(0, extra));

        double cum = 1.0;
        int valid = 0;
        for (int d = 0; d < cap_i; ++d) {
            const double p = prob_at(d, L.probs[d]);
            if (!std::isfinite(p) || !(p > 0.0)) break;
            cum *= p;
            if (!(cum > 0.0)) break;
            gain[si][static_cast<size_t>(d)] = cum;
            valid = d + 1;
        }
        max_w[si] = 1 + valid;
    }

    int total_rows = B;
    int rem = std::max(0, target_r - B);

    const auto pick_best = [&](int cap_override) noexcept -> int {
        double max_g = -1.0;
        for (int i = 0; i < B; ++i) {
            const size_t si = static_cast<size_t>(i);
            const int lim = (cap_override > 0) ? std::min(max_w[si], cap_override) : max_w[si];
            if (plan.win_counts[si] >= lim) continue;
            const double g = gain[si][static_cast<size_t>(plan.win_counts[si] - 1)];
            if (g > max_g) max_g = g;
        }
        if (!(max_g > 0.0)) return -1;

        int best_i = -1;
        int best_w = std::numeric_limits<int>::max();
        for (int i = 0; i < B; ++i) {
            const size_t si = static_cast<size_t>(i);
            const int lim = (cap_override > 0) ? std::min(max_w[si], cap_override) : max_w[si];
            if (plan.win_counts[si] >= lim) continue;
            const double g = gain[si][static_cast<size_t>(plan.win_counts[si] - 1)];
            if (max_g - g <= 1e-9 && plan.win_counts[si] < best_w) {
                best_w = plan.win_counts[si];
                best_i = i;
            }
        }
        return best_i;
    };

    if (min_elig_win >= 2 && rem > 0) {
        while (rem > 0) {
            const int best_i = pick_best(min_elig_win);
            if (best_i < 0) break;
            plan.win_counts[static_cast<size_t>(best_i)] += 1;
            ++total_rows;
            --rem;
        }
    }

    while (rem > 0) {
        const int best_i = pick_best(0);
        if (best_i < 0) break;
        plan.win_counts[static_cast<size_t>(best_i)] += 1;
        ++total_rows;
        --rem;
    }

    plan.total_rows = total_rows;
    return plan;
}

}  // namespace detail

/// Allocate a fixed total row budget `target_r` across `n_lanes` concurrent lanes using
/// F0-causal pre-sampling unary marginal expected accepted-token gains calibrated via `cal`.
inline CausalWaterfillPlan plan_causal_waterfill_fixed_r(
    const LaneDraftInput* lanes, int n_lanes, int target_r,
    const CausalUnaryBinCalibrator& cal, int min_elig_win = 2) noexcept {
    return detail::plan_causal_waterfill_fixed_r_impl(
        lanes, n_lanes, target_r, min_elig_win,
        [&](int d, float raw_u) noexcept -> double { return cal.calibrated_prob(d, raw_u); });
}

/// Allocate a fixed total row budget `target_r` across `n_lanes` concurrent lanes using
/// already-calibrated per-lane probabilities in `lanes[i].probs[d]` (supports mixed batches
/// combining stochastic F0-calibrated lanes and greedy depth-calibrated lanes).
inline CausalWaterfillPlan plan_causal_waterfill_fixed_r_calibrated(
    const LaneDraftInput* lanes, int n_lanes, int target_r,
    int min_elig_win = 2) noexcept {
    return detail::plan_causal_waterfill_fixed_r_impl(
        lanes, n_lanes, target_r, min_elig_win,
        [](int, float p) noexcept -> double {
            return std::isfinite(p) ? std::clamp(static_cast<double>(p), 0.0, 0.995) : 0.75;
        });
}

/// Lift per-lane draft depth headroom for 8..16-lane stochastic Leviathan batches under R<=64
/// (budget_nd in [2, 3], e.g. 16x32k budget_nd=3 -> 4) so F0-causal waterfilling can reallocate
/// drafts (e.g. w_i in {2..5}, sum=64) across lanes at half the DFlash2 draft tax of nd=5.
/// Leaves budget_nd >= 4, n_elig < 8, n_elig > 16 (e.g. 64x4k), greedy batches, and default-OFF untouched.
inline int causal_waterfill_r64_nd_cap(bool enabled, bool any_stoch, int n_elig,
                                       int budget_nd, int max_d) noexcept {
    if (enabled && any_stoch && n_elig >= 8 && n_elig <= 16 &&
        budget_nd >= 2 && budget_nd <= 3) {
        return std::min(max_d, std::min(4, budget_nd + 1));
    }
    return budget_nd;
}

/// Suppress `BatchDraftCapTracker` nd=7->3 latching on low/mid-concurrency stochastic Leviathan
/// batches (n_act <= 8) when causal waterfilling is enabled, preventing dead 0.85-escape R=16
/// latches and cold DFlash2 ICB capture spikes under DF2_CAUSAL_TRIM_BLK.
inline bool should_suppress_adapt_nd_for_causal_lev(bool causal_wf_on,
                                                    bool batch_lev_causal_budget,
                                                    int n_act) noexcept {
    return causal_wf_on && batch_lev_causal_budget && n_act > 0 && n_act <= 8;
}

/// Detect cold DFlash2 draft capture spikes (> 3x fresh EMA).
inline bool should_exclude_cold_draft_spike(double batch_draft_ms,
                                            double ema_draft_ms) noexcept {
    return std::isfinite(batch_draft_ms) && std::isfinite(ema_draft_ms) &&
           ema_draft_ms > 0.0 && batch_draft_ms > 3.0 * ema_draft_ms;
}

/// Bounded cold-draft spike filter for `ConcaveStepCostModel::observe_step`.
/// Omits only `draft_ms` (returning -1.0 while still observing `verify_ms` and advancing `round_`)
/// for up to `max_consecutive` transient >3x spikes; on a sustained regime shift, passes
/// `batch_draft_ms` through so `update_draft_ema_`'s 2x winsorization absorbs it cleanly (zero livelock).
inline double filter_cold_draft_spike(double batch_draft_ms, double ema_draft_ms,
                                      int& consecutive_spikes,
                                      int max_consecutive = 2) noexcept {
    if (should_exclude_cold_draft_spike(batch_draft_ms, ema_draft_ms) &&
        consecutive_spikes < max_consecutive) {
        ++consecutive_spikes;
        return -1.0;
    }
    consecutive_spikes = 0;
    return batch_draft_ms;
}

}  // namespace strata::poly
