#pragma once

// engine/src/poly/batch_budget.hpp - Standalone, header-only data-driven MoE concave-cost
// adaptive cross-lane verification budget allocator (Phase 3).
//
// Zero external dependencies (C++20 standard library only), zero VRAM, zero heap allocation
// on hot paths, zero hardware-specific constants. Pure value types with no mutable global state.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::poly {

/// Tri-state parser for STRATA_POLY_BATCH_ADAPT_BUDGET (or equivalent toggle):
/// - unset / empty / "auto" / unrecognized: -1 (auto)
/// - "0" / "off" / "false" / "no":          0 (forced off / static fallback)
/// - "1" / "on" / "true" / "yes":           1 (forced on)
inline int parse_batch_adapt_budget_env(const char* v) noexcept {
    if (!v) return -1;
    while (*v && std::isspace(static_cast<unsigned char>(*v))) ++v;
    if (!*v) return -1;

    char buf[16] = {};
    size_t len = 0;
    const char* p = v;
    while (*p && !std::isspace(static_cast<unsigned char>(*p))) {
        if (len + 1 >= sizeof(buf)) return -1;
        buf[len++] = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
        ++p;
    }
    while (*p) {
        if (!std::isspace(static_cast<unsigned char>(*p))) return -1;
        ++p;
    }
    buf[len] = '\0';

    const auto eq = [&](const char* lit) noexcept -> bool {
        size_t i = 0;
        while (i < len && lit[i] != '\0') {
            if (buf[i] != lit[i]) return false;
            ++i;
        }
        return i == len && lit[i] == '\0';
    };

    if (eq("0") || eq("off") || eq("false") || eq("no")) return 0;
    if (eq("1") || eq("on") || eq("true") || eq("yes")) return 1;
    return -1;
}

/// Quad-state parser for STRATA_POLY_BATCH_BUDGET_WATERFILL (trim whitespace, ASCII case-insensitive):
/// - unset / empty / "auto" / unrecognized:  -1 (follow tier default)
/// - "0" / "off" / "false" / "no":            0 (forced off / rollback)
/// - "1" / "on" / "true" / "yes":             1 (standard waterfilling only)
/// - "2" / "causal" / "leviathan" / "lev":    2 (waterfilling + opt-in F0-causal Leviathan mode)
inline int parse_batch_budget_waterfill_env(const char* v) noexcept {
    if (!v) return -1;
    auto is_ascii_space = [](unsigned char c) noexcept -> bool {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
    };
    while (*v && is_ascii_space(static_cast<unsigned char>(*v))) ++v;
    if (!*v) return -1;

    char buf[16] = {};
    size_t len = 0;
    const char* p = v;
    while (*p && !is_ascii_space(static_cast<unsigned char>(*p))) {
        if (len + 1 >= sizeof(buf)) return -1;
        unsigned char c = static_cast<unsigned char>(*p);
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
        buf[len++] = static_cast<char>(c);
        ++p;
    }
    while (*p) {
        if (!is_ascii_space(static_cast<unsigned char>(*p))) return -1;
        ++p;
    }
    buf[len] = '\0';

    const auto eq = [&](const char* lit) noexcept -> bool {
        size_t i = 0;
        while (i < len && lit[i] != '\0') {
            if (buf[i] != lit[i]) return false;
            ++i;
        }
        return i == len && lit[i] == '\0';
    };

    if (eq("0") || eq("off") || eq("false") || eq("no")) return 0;
    if (eq("1") || eq("on") || eq("true") || eq("yes")) return 1;
    if (eq("2") || eq("causal") || eq("leviathan") || eq("lev")) return 2;
    return -1;
}

struct BatchBudgetWaterfillModes {
    bool waterfill = false;
    bool causal_leviathan = false;
};

constexpr BatchBudgetWaterfillModes resolve_batch_budget_waterfill_modes(
    int env_mode, bool tier_waterfill, bool tier_causal_wf) noexcept {
    if (env_mode >= 0) {
        return {env_mode != 0, env_mode == 2};
    }
    return {tier_waterfill, tier_causal_wf};
}

/// Cap effective verification row budget at <= 64 for n_act <= 16 when STRATA_METAL_STEP_R256=1
/// so <= 16-way concurrent decode stays inside Apple10 fast paths while preserving >= 4 rows/req.
inline int metal_step_r256_effective_r_cap(bool step_r256_on, int n_act, int r_cap) noexcept {
    if (step_r256_on && n_act > 0 && n_act <= 16 && r_cap > 64) return 64;
    return r_cap;
}

/// Online data-driven latency model T(R) for batch verification of R in [1, R_max] total rows,
/// plus batched drafter overhead T_draft.
///
/// Uses the MoE coupon-collector concave basis derived solely from model metadata (n_experts, n_used):
///   phi(R) = (1 - (1 - k/E)^R) / (k/E)    for E > 1 and 1 <= k < E
///   phi(R) = R                             otherwise (dense fallback)
/// and fits the strictly monotone non-decreasing, concave family:
///   T(R) = c0 + c1 * (R - 1) + c2 * (phi(R) - 1),   c0 > 0, c1 >= 0, c2 >= 0
/// via exact 3-variable active-set Non-Negative Least Squares (NNLS).
class ConcaveStepCostModel {
public:
    static constexpr int kMaxRows = 256;
    static constexpr double kPriorConcaveRatio = 0.15;
    static constexpr double kPriorDenseRatio = 0.025;
    static constexpr size_t kNumEmpiricalBuckets = 11;
    static constexpr std::array<int, kNumEmpiricalBuckets> kEmpiricalBuckets = {
        16, 24, 31, 48, 64, 96, 128, 192, 256, 320, 384};
    static constexpr int kEmpiricalMaxRows = 384;
    static constexpr double kEmpiricalAlpha = 0.25;

    struct Params {
        double c0 = 1.0;
        double c1 = 0.0;
        double c2 = kPriorConcaveRatio;
    };

    ConcaveStepCostModel() noexcept { reset(); }

    ConcaveStepCostModel(int n_experts, int n_used, int max_rows = 32,
                         int fresh_rounds = 64,
                         double prior_concave_ratio = kPriorConcaveRatio) noexcept {
        configure(n_experts, n_used, max_rows, fresh_rounds, prior_concave_ratio);
    }

    void configure(int n_experts, int n_used, int max_rows = 32,
                   int fresh_rounds = 64,
                   double prior_concave_ratio = kPriorConcaveRatio) noexcept {
        n_experts_ = n_experts;
        n_used_ = n_used;
        max_rows_ = std::clamp(max_rows, 1, kMaxRows);
        fresh_rounds_ = std::clamp(fresh_rounds, 4, 10000);
        prior_ratio_ = (std::isfinite(prior_concave_ratio) && prior_concave_ratio > 0.0)
                           ? prior_concave_ratio
                           : kPriorConcaveRatio;
        reset();
    }

    void set_max_rows(int max_rows) noexcept {
        max_rows_ = std::clamp(max_rows, 1, kMaxRows);
    }

    void set_empirical_mode(bool on) noexcept {
        empirical_mode_ = on;
        reset();
    }

    bool empirical_mode() const noexcept { return empirical_mode_; }

    /// Smallest empirical bucket index b in [0, kNumEmpiricalBuckets - 1] with
    /// kEmpiricalBuckets[b] >= R (clamped to 0 for R <= 16 and last bucket for R >= 384).
    /// Bucket 2 (31) and bucket 3 (48) keep R=31 and R=32 disjoint across the 32-row boundary.
    static int empirical_bucket_index(int R) noexcept {
        for (size_t b = 0; b < kNumEmpiricalBuckets; ++b) {
            if (kEmpiricalBuckets[b] >= R) return static_cast<int>(b);
        }
        return static_cast<int>(kNumEmpiricalBuckets - 1);
    }

    static int empirical_bucket_rows(int b) noexcept {
        const int bc = std::clamp(b, 0, static_cast<int>(kNumEmpiricalBuckets) - 1);
        return kEmpiricalBuckets[static_cast<size_t>(bc)];
    }

    bool bucket_observed_fresh(int b) const noexcept {
        if (b < 0 || b >= static_cast<int>(kNumEmpiricalBuckets)) return false;
        const size_t sb = static_cast<size_t>(b);
        return is_fresh_round_(bucket_last_round_[sb]) && bucket_count_[sb] > 0u &&
               std::isfinite(bucket_ms_[sb]) && bucket_ms_[sb] > 0.0;
    }

    double bucket_ema_ms(int b) const noexcept {
        if (!bucket_observed_fresh(b)) return 0.0;
        return bucket_ms_[static_cast<size_t>(b)];
    }

    int min_observed_bucket_index() const noexcept {
        for (int b = 0; b < static_cast<int>(kNumEmpiricalBuckets); ++b) {
            if (bucket_observed_fresh(b)) return b;
        }
        return -1;
    }

    void reset() noexcept {
        round_ = 0;
        ema_ms_.fill(0.0);
        count_.fill(0);
        last_round_.fill(0);
        bucket_ms_.fill(0.0);
        bucket_count_.fill(0);
        bucket_last_round_.fill(0);
        emp_obs_idx_.fill(0);
        emp_obs_r_.fill(0);
        emp_obs_y_.fill(0.0);
        emp_obs_m_ = 0;
        draft_ema_ms_ = 0.0;
        draft_count_ = 0;
        draft_last_round_ = 0;
        c0_ = 1.0;
        c1_ = 0.0;
        c2_ = prior_ratio_;
        has_observations_ = false;
        has_fitted_ = false;
        fresh_distinct_ = 0;
    }

    /// Normalized concave unique-expert basis phi(R) with phi(1) == 1.0.
    double basis_phi(int R) const noexcept {
        const int rc = (R < 1) ? 1 : R;
        if (rc == 1) return 1.0;
        if (n_experts_ > 1 && n_used_ >= 1 && n_used_ < n_experts_) {
            const double p = static_cast<double>(n_used_) / static_cast<double>(n_experts_);
            // -expm1(R * log1p(-p)) / p == (1 - (1 - p)^R) / p without cancellation for small p.
            const double num = -std::expm1(static_cast<double>(rc) * std::log1p(-p));
            return num / p;
        }
        return static_cast<double>(rc);
    }

    /// Record one observed verification step (and optional batched drafter latency).
    /// Excluded rounds (e.g. warmup or graph capture) and invalid inputs are ignored without
    /// mutating state or advancing observation round counters.
    void observe_step(int R, double verify_ms, double draft_ms = -1.0,
                      bool exclude = false) noexcept {
        if (empirical_mode_) {
            observe_step_empirical_(R, verify_ms, draft_ms, exclude);
            return;
        }
        if (exclude) return;
        if (R < 1 || R > max_rows_) return;
        if (!std::isfinite(verify_ms) || verify_ms <= 0.0) return;

        ++round_;

        const size_t idx = static_cast<size_t>(R);
        if (is_fresh_round_(last_round_[idx])) {
            const double sample = std::min(verify_ms, 2.0 * ema_ms_[idx]);
            const double alpha = (count_[idx] < 4u)
                                     ? (1.0 / static_cast<double>(count_[idx] + 1u))
                                     : 0.15;
            ema_ms_[idx] = (1.0 - alpha) * ema_ms_[idx] + alpha * sample;
            if (count_[idx] < std::numeric_limits<uint32_t>::max()) ++count_[idx];
        } else {
            ema_ms_[idx] = verify_ms;
            count_[idx] = 1u;
        }
        last_round_[idx] = round_;

        update_draft_ema_(draft_ms);

        refit_();
    }

    /// Predicted verification step latency in milliseconds for R >= 1 rows.
    /// Guaranteed finite, strictly positive, monotonically non-decreasing, and concave in R.
    double predict_ms(int R) const noexcept {
        if (empirical_mode_) {
            if (!has_observations_) return prior_curve_(R);
            return predict_empirical_verify_ms_(R);
        }
        const int rc = (R < 1) ? 1 : R;
        const double ell = static_cast<double>(rc - 1);
        const double psi = basis_phi(rc) - 1.0;
        const double val = c0_ + c1_ * ell + c2_ * psi;
        return (std::isfinite(val) && val > 1e-9) ? val : 1e-9;
    }

    /// Fresh batched drafter latency in milliseconds, or 0.0 if never observed or stale.
    double draft_ms() const noexcept {
        if (!is_fresh_round_(draft_last_round_)) return 0.0;
        return (std::isfinite(draft_ema_ms_) && draft_ema_ms_ >= 0.0) ? draft_ema_ms_ : 0.0;
    }

    /// Total step latency T(R) + T_draft (using draft_override_ms when finite and >= 0).
    /// In Stage 0 (!has_observations_), predict_ms(R) is a dimensionless relative prior (~1.0..3.5),
    /// so real-ms draft latency is omitted until Stage 1+ establishes real millisecond units.
    /// In empirical mode, per-bucket EMA tracks verify_ms only and adds shared draft_ms (clamping
    /// transient draft_override_ms spikes to 1.5x fresh draft_ms() so cold draft spikes never
    /// distort bucket comparisons).
    double total_ms(int R, double draft_override_ms = -1.0,
                    bool clamp_draft_spike = false) const noexcept {
        if (empirical_mode_) {
            if (!has_observations_) return prior_curve_(R);
            const double ema_d = draft_ms();
            double d = ema_d;
            if (std::isfinite(draft_override_ms) && draft_override_ms >= 0.0) {
                d = (ema_d > 0.0) ? std::min(draft_override_ms, 1.5 * ema_d) : draft_override_ms;
            }
            return predict_empirical_verify_ms_(R) + d;
        }
        if (!has_observations_) return predict_ms(R);
        const double ema_d = draft_ms();
        double d = ema_d;
        if (std::isfinite(draft_override_ms) && draft_override_ms >= 0.0) {
            d = (clamp_draft_spike && ema_d > 0.0)
                    ? std::min(draft_override_ms, 1.5 * ema_d)
                    : draft_override_ms;
        }
        return predict_ms(R) + d;
    }

    bool has_observations() const noexcept { return has_observations_; }
    bool has_fitted() const noexcept { return has_fitted_; }
    int fresh_distinct_count() const noexcept { return fresh_distinct_; }
    Params params() const noexcept { return Params{c0_, c1_, c2_}; }

    int n_experts() const noexcept { return n_experts_; }
    int n_used() const noexcept { return n_used_; }
    int max_rows() const noexcept { return max_rows_; }
    int fresh_rounds() const noexcept { return fresh_rounds_; }
    uint64_t round() const noexcept { return round_; }

private:
    bool is_fresh_round_(uint64_t obs_round) const noexcept {
        return obs_round > 0 && round_ >= obs_round &&
               (round_ - obs_round) <= static_cast<uint64_t>(fresh_rounds_);
    }

    double prior_curve_(int R) const noexcept {
        return 1.0 + prior_ratio_ * (basis_phi(R) - 1.0);
    }

    /// Exact Cholesky solver for n x n (n in {1, 2, 3}) symmetric positive-definite linear system.
    static bool solve_spd_small_(int n, const double A[3][3], const double r[3],
                                 double x[3]) noexcept {
        double L[3][3] = {};
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                double sum = A[i][j];
                for (int k = 0; k < j; ++k) {
                    sum -= L[i][k] * L[j][k];
                }
                if (i == j) {
                    if (!(sum > 0.0) || !std::isfinite(sum)) return false;
                    L[i][j] = std::sqrt(sum);
                } else {
                    L[i][j] = sum / L[j][j];
                }
            }
        }
        double y[3] = {};
        for (int i = 0; i < n; ++i) {
            double sum = r[i];
            for (int k = 0; k < i; ++k) {
                sum -= L[i][k] * y[k];
            }
            y[i] = sum / L[i][i];
        }
        for (int i = n - 1; i >= 0; --i) {
            double sum = y[i];
            for (int k = i + 1; k < n; ++k) {
                sum -= L[k][i] * x[k];
            }
            x[i] = sum / L[i][i];
            if (!std::isfinite(x[i])) return false;
        }
        return true;
    }

    void refit_() noexcept {
        int fresh_r[kMaxRows];
        double fresh_w[kMaxRows];
        double fresh_ell[kMaxRows];
        double fresh_psi[kMaxRows];
        double fresh_y[kMaxRows];
        int n_fresh = 0;

        const double pr = prior_ratio_;
        double total_w = 0.0;
        double wy_sum = 0.0;
        double w_prior_sum = 0.0;

        for (int r = 1; r <= max_rows_; ++r) {
            const size_t idx = static_cast<size_t>(r);
            if (!is_fresh_round_(last_round_[idx]) || count_[idx] == 0u) continue;
            const double y = ema_ms_[idx];
            if (!std::isfinite(y) || y <= 0.0) continue;

            const uint64_t age = round_ - last_round_[idx];
            const double recency =
                0.5 + 0.5 * (1.0 - static_cast<double>(age) / static_cast<double>(fresh_rounds_));
            const double w = static_cast<double>(std::min<uint32_t>(count_[idx], 8u)) * recency;
            const double ell = static_cast<double>(r - 1);
            const double psi = basis_phi(r) - 1.0;

            fresh_r[n_fresh] = r;
            fresh_w[n_fresh] = w;
            fresh_ell[n_fresh] = ell;
            fresh_psi[n_fresh] = psi;
            fresh_y[n_fresh] = y;
            ++n_fresh;

            total_w += w;
            wy_sum += w * y;
            w_prior_sum += w * (1.0 + pr * psi);
        }

        fresh_distinct_ = n_fresh;

        // Stage 0: 0 fresh observations -> dimensionless concave prior.
        if (n_fresh == 0 || !(total_w > 0.0)) {
            c0_ = 1.0;
            c1_ = 0.0;
            c2_ = pr;
            has_observations_ = false;
            has_fitted_ = false;
            return;
        }

        // Stage 1: 1 fresh distinct R -> scale dimensionless concave prior to match ema_ms[R0].
        if (n_fresh == 1) {
            const double scale = fresh_y[0] / prior_curve_(fresh_r[0]);
            c0_ = scale;
            c1_ = 0.0;
            c2_ = pr * scale;
            has_observations_ = true;
            has_fitted_ = false;
            return;
        }

        // Stage 2: >= 2 fresh distinct R -> exact 3-variable active-set NNLS with vanishing ridge.
        const double y_bar = wy_sum / total_w;
        const double scale_prior = wy_sum / w_prior_sum;
        const double c1_prior = 0.0;
        const double c2_prior = pr * scale_prior;
        const double lambda_reg = 1e-3 / total_w;

        const double lb[3] = {1e-4 * y_bar, 0.0, 0.0};
        const double feas_tol = 1e-12 * std::max(y_bar, 1e-12);

        double H[3][3] = {};
        double b[3] = {};
        for (int m = 0; m < n_fresh; ++m) {
            const double w = fresh_w[m];
            const double f[3] = {1.0, fresh_ell[m], fresh_psi[m]};
            const double y = fresh_y[m];
            for (int i = 0; i < 3; ++i) {
                b[i] += w * f[i] * y;
                for (int j = 0; j < 3; ++j) {
                    H[i][j] += w * f[i] * f[j];
                }
            }
        }
        H[1][1] += lambda_reg;
        H[2][2] += lambda_reg;
        b[1] += lambda_reg * c1_prior;
        b[2] += lambda_reg * c2_prior;

        const auto eval_obj = [&](const double c[3]) noexcept -> double {
            double obj = 0.0;
            for (int m = 0; m < n_fresh; ++m) {
                const double pred = c[0] + c[1] * fresh_ell[m] + c[2] * fresh_psi[m];
                const double err = pred - fresh_y[m];
                obj += fresh_w[m] * err * err;
            }
            const double d1 = c[1] - c1_prior;
            const double d2 = c[2] - c2_prior;
            obj += lambda_reg * (d1 * d1 + d2 * d2);
            return obj;
        };

        double best_c[3] = {y_bar, 0.0, 0.0};
        double best_obj = eval_obj(best_c);

        // Enumerate all 2^3 = 8 active sets (bit i == 1 => variable i is free; 0 => fixed at lb[i]).
        for (int mask = 0; mask < 8; ++mask) {
            int free_idx[3];
            int n_free = 0;
            double cand[3] = {lb[0], lb[1], lb[2]};
            for (int i = 0; i < 3; ++i) {
                if ((mask & (1 << i)) != 0) {
                    free_idx[n_free++] = i;
                }
            }

            if (n_free > 0) {
                double A_sub[3][3] = {};
                double r_sub[3] = {};
                for (int ii = 0; ii < n_free; ++ii) {
                    const int i = free_idx[ii];
                    double rhs = b[i];
                    for (int j = 0; j < 3; ++j) {
                        if ((mask & (1 << j)) == 0) {
                            rhs -= H[i][j] * lb[j];
                        }
                    }
                    r_sub[ii] = rhs;
                    for (int jj = 0; jj < n_free; ++jj) {
                        A_sub[ii][jj] = H[i][free_idx[jj]];
                    }
                }
                double sol[3] = {};
                if (!solve_spd_small_(n_free, A_sub, r_sub, sol)) {
                    continue;
                }
                bool feasible = true;
                for (int ii = 0; ii < n_free; ++ii) {
                    const int i = free_idx[ii];
                    if (sol[ii] < lb[i] - feas_tol) {
                        feasible = false;
                        break;
                    }
                    cand[i] = std::max(sol[ii], lb[i]);
                }
                if (!feasible) continue;
            }

            const double obj = eval_obj(cand);
            if (std::isfinite(obj) && obj < best_obj) {
                best_obj = obj;
                best_c[0] = cand[0];
                best_c[1] = cand[1];
                best_c[2] = cand[2];
            }
        }

        c0_ = std::max(best_c[0], lb[0]);
        c1_ = std::max(best_c[1], 0.0);
        c2_ = std::max(best_c[2], 0.0);
        has_observations_ = true;
        has_fitted_ = true;
    }

    void update_draft_ema_(double draft_ms) noexcept {
        if (std::isfinite(draft_ms) && draft_ms >= 0.0) {
            if (is_fresh_round_(draft_last_round_)) {
                double sample = draft_ms;
                if (draft_ema_ms_ > 0.0 && sample > 0.0) {
                    sample = std::min(sample, 2.0 * draft_ema_ms_);
                }
                const double alpha = (draft_count_ < 4u)
                                         ? (1.0 / static_cast<double>(draft_count_ + 1u))
                                         : 0.15;
                draft_ema_ms_ = (1.0 - alpha) * draft_ema_ms_ + alpha * sample;
                if (draft_count_ < std::numeric_limits<uint32_t>::max()) ++draft_count_;
            } else {
                draft_ema_ms_ = draft_ms;
                draft_count_ = 1u;
            }
            draft_last_round_ = round_;
        }
    }

    void observe_step_empirical_(int R, double verify_ms, double draft_ms,
                                 bool exclude) noexcept {
        if (exclude) return;
        const int emp_max_r = std::max(max_rows_, kEmpiricalMaxRows);
        if (R < 1 || R > emp_max_r) return;
        if (!std::isfinite(verify_ms) || verify_ms <= 0.0) return;

        ++round_;

        const size_t sb = static_cast<size_t>(empirical_bucket_index(R));
        if (is_fresh_round_(bucket_last_round_[sb]) && bucket_count_[sb] > 0u) {
            const double sample = std::min(verify_ms, 2.0 * bucket_ms_[sb]);
            bucket_ms_[sb] =
                (1.0 - kEmpiricalAlpha) * bucket_ms_[sb] + kEmpiricalAlpha * sample;
            if (bucket_count_[sb] < std::numeric_limits<uint32_t>::max()) ++bucket_count_[sb];
        } else {
            bucket_ms_[sb] = verify_ms;
            bucket_count_[sb] = 1u;
        }
        bucket_last_round_[sb] = round_;

        update_draft_ema_(draft_ms);
        refit_empirical_();
    }

    void refit_empirical_() noexcept {
        int obs_b[kNumEmpiricalBuckets];
        double obs_y[kNumEmpiricalBuckets];
        double obs_w[kNumEmpiricalBuckets];
        int m = 0;

        for (int b = 0; b < static_cast<int>(kNumEmpiricalBuckets); ++b) {
            const size_t sb = static_cast<size_t>(b);
            if (!is_fresh_round_(bucket_last_round_[sb]) || bucket_count_[sb] == 0u) continue;
            const double y = bucket_ms_[sb];
            if (!std::isfinite(y) || y <= 0.0) continue;

            const uint64_t age = round_ - bucket_last_round_[sb];
            const double recency =
                0.5 + 0.5 * (1.0 - static_cast<double>(age) / static_cast<double>(fresh_rounds_));
            const double w = static_cast<double>(std::min<uint32_t>(bucket_count_[sb], 8u)) * recency;
            obs_b[m] = b;
            obs_y[m] = y;
            obs_w[m] = (std::isfinite(w) && w > 0.0) ? w : 1.0;
            ++m;
        }

        if (m == 0) {
            emp_obs_m_ = 0;
            fresh_distinct_ = 0;
            has_observations_ = false;
            has_fitted_ = false;
            return;
        }

        // Weighted Pool Adjacent Violators Algorithm (PAVA) for monotone non-decreasing enforcement.
        int blk_start[kNumEmpiricalBuckets];
        int blk_end[kNumEmpiricalBuckets];
        double blk_w[kNumEmpiricalBuckets];
        double blk_wy[kNumEmpiricalBuckets];
        double blk_val[kNumEmpiricalBuckets];
        int nb = 0;

        for (int i = 0; i < m; ++i) {
            blk_start[nb] = i;
            blk_end[nb] = i;
            blk_w[nb] = obs_w[i];
            blk_wy[nb] = obs_w[i] * obs_y[i];
            blk_val[nb] = obs_y[i];
            ++nb;
            while (nb >= 2 && blk_val[nb - 2] > blk_val[nb - 1]) {
                blk_end[nb - 2] = blk_end[nb - 1];
                blk_w[nb - 2] += blk_w[nb - 1];
                blk_wy[nb - 2] += blk_wy[nb - 1];
                blk_val[nb - 2] = blk_wy[nb - 2] / blk_w[nb - 2];
                --nb;
            }
        }

        emp_obs_m_ = m;
        for (int k = 0; k < nb; ++k) {
            const double iso = std::max(1e-9, blk_val[k]);
            for (int i = blk_start[k]; i <= blk_end[k]; ++i) {
                const size_t si = static_cast<size_t>(i);
                emp_obs_idx_[si] = obs_b[i];
                emp_obs_r_[si] = kEmpiricalBuckets[static_cast<size_t>(obs_b[i])];
                emp_obs_y_[si] = iso;
            }
        }
        fresh_distinct_ = m;
        has_observations_ = (m >= 1);
        has_fitted_ = (m >= 2);
    }

    double predict_empirical_verify_ms_(int R) const noexcept {
        const int rc = (R < 1) ? 1 : R;
        if (emp_obs_m_ == 0) {
            return prior_curve_(rc);
        }
        if (emp_obs_m_ == 1) {
            const double val = emp_obs_y_[0] * (prior_curve_(rc) / prior_curve_(emp_obs_r_[0]));
            return (std::isfinite(val) && val > 1e-9) ? val : 1e-9;
        }

        const int b = empirical_bucket_index(rc);
        if (rc >= 16) {
            for (int k = 0; k < emp_obs_m_; ++k) {
                if (emp_obs_idx_[static_cast<size_t>(k)] == b) {
                    return emp_obs_y_[static_cast<size_t>(k)];
                }
            }
        }

        const double r = (rc < 16) ? static_cast<double>(rc)
                                   : static_cast<double>(kEmpiricalBuckets[static_cast<size_t>(b)]);
        const int m = emp_obs_m_;
        const double r_0 = static_cast<double>(emp_obs_r_[0]);
        const double y_0 = emp_obs_y_[0];

        // Below smallest observed bucket.
        if (r < r_0) {
            const double r_1 = static_cast<double>(emp_obs_r_[1]);
            const double y_1 = emp_obs_y_[1];
            const double slope_01 = (y_1 - y_0) / (r_1 - r_0);
            const double tan_below = y_0 - slope_01 * (r_0 - r);
            const double prior_below = y_0 * (prior_curve_(rc) / prior_curve_(emp_obs_r_[0]));
            const double raw = std::max(tan_below, prior_below);
            const double val = std::clamp(raw, 1e-4 * y_0, y_0);
            return (std::isfinite(val) && val > 1e-9) ? val : 1e-9;
        }

        // Above largest observed bucket.
        const double r_last = static_cast<double>(emp_obs_r_[static_cast<size_t>(m - 1)]);
        const double y_last = emp_obs_y_[static_cast<size_t>(m - 1)];
        if (r > r_last) {
            const double r_prev = static_cast<double>(emp_obs_r_[static_cast<size_t>(m - 2)]);
            const double y_prev = emp_obs_y_[static_cast<size_t>(m - 2)];
            const double slope_last = (y_last - y_prev) / (r_last - r_prev);
            const double val = std::max(y_last, y_last + slope_last * (r - r_last));
            return (std::isfinite(val) && val > 1e-9) ? val : 1e-9;
        }

        // Strictly between adjacent observed buckets (r_L < r < r_H, H = L + 1):
        // upper-hull concave envelope avoids optimistic linear chord under-estimation.
        int L = 0;
        while (L + 1 < m && static_cast<double>(emp_obs_r_[static_cast<size_t>(L + 1)]) < r) {
            ++L;
        }
        const int H = L + 1;
        const double r_L = static_cast<double>(emp_obs_r_[static_cast<size_t>(L)]);
        const double y_L = emp_obs_y_[static_cast<size_t>(L)];
        const double r_H = static_cast<double>(emp_obs_r_[static_cast<size_t>(H)]);
        const double y_H = emp_obs_y_[static_cast<size_t>(H)];

        const double chord = y_L + (y_H - y_L) * (r - r_L) / (r_H - r_L);
        const double slope_L =
            (L > 0)
                ? ((y_L - emp_obs_y_[static_cast<size_t>(L - 1)]) /
                   (r_L - static_cast<double>(emp_obs_r_[static_cast<size_t>(L - 1)])))
                : (y_L / r_L);
        const double u_left = y_L + slope_L * (r - r_L);
        const double slope_R =
            (H + 1 < m)
                ? ((emp_obs_y_[static_cast<size_t>(H + 1)] - y_H) /
                   (static_cast<double>(emp_obs_r_[static_cast<size_t>(H + 1)]) - r_H))
                : 0.0;
        const double u_right = y_H - slope_R * (r_H - r);
        const double lo = std::min(chord, y_H);
        const double val = std::clamp(std::min(u_left, u_right), lo, y_H);
        return (std::isfinite(val) && val > 1e-9) ? val : 1e-9;
    }

    int n_experts_ = 0;
    int n_used_ = 0;
    int max_rows_ = 32;
    int fresh_rounds_ = 64;
    uint64_t round_ = 0;
    bool empirical_mode_ = false;

    std::array<double, kMaxRows + 1> ema_ms_{};
    std::array<uint32_t, kMaxRows + 1> count_{};
    std::array<uint64_t, kMaxRows + 1> last_round_{};

    std::array<double, kNumEmpiricalBuckets> bucket_ms_{};
    std::array<uint32_t, kNumEmpiricalBuckets> bucket_count_{};
    std::array<uint64_t, kNumEmpiricalBuckets> bucket_last_round_{};
    std::array<int, kNumEmpiricalBuckets> emp_obs_idx_{};
    std::array<int, kNumEmpiricalBuckets> emp_obs_r_{};
    std::array<double, kNumEmpiricalBuckets> emp_obs_y_{};
    int emp_obs_m_ = 0;

    double draft_ema_ms_ = 0.0;
    uint32_t draft_count_ = 0;
    uint64_t draft_last_round_ = 0;

    double prior_ratio_ = kPriorConcaveRatio;
    double c0_ = 1.0;
    double c1_ = 0.0;
    double c2_ = kPriorConcaveRatio;
    bool has_observations_ = false;
    bool has_fitted_ = false;
    int fresh_distinct_ = 0;
};

/// Select the single adjacent empirical bucket row target to probe, or 0 when no probe is needed.
/// - Stage 1 (1 fresh observed bucket): probe adjacent higher bucket if <= r_cap and strictly
///   above the observed bucket & last_chosen_r; otherwise probe adjacent lower bucket > n_act.
/// - Stage 2+ (>= 2 fresh observed buckets): return 0 (strictly bounded 1-probe budget per
///   active-lane regime so no extra cold graph captures are triggered mid-wave).
/// Any bucket whose bit is set in attempted_mask is skipped (preventing repeated retries on
/// buckets that already completed or exhausted probe attempts in the current epoch).
inline int empirical_next_adjacent_probe_r(const ConcaveStepCostModel& model,
                                           int last_chosen_r, int n_act, int r_cap,
                                           uint32_t attempted_mask = 0u) noexcept {
    if (!model.empirical_mode() || !model.has_observations() || n_act <= 0 || r_cap <= n_act) {
        return 0;
    }
    if (model.fresh_distinct_count() != 1) {
        return 0;
    }

    const auto is_blacklisted = [attempted_mask](int b) noexcept -> bool {
        return b >= 0 && b < 32 && ((attempted_mask & (1u << static_cast<unsigned>(b))) != 0u);
    };

    const int b_obs = model.min_observed_bucket_index();
    if (b_obs < 0) return 0;
    if (b_obs + 1 < static_cast<int>(ConcaveStepCostModel::kNumEmpiricalBuckets)) {
        const int cand_hi = std::min(
            r_cap, ConcaveStepCostModel::kEmpiricalBuckets[static_cast<size_t>(b_obs + 1)]);
        const int b_hi = ConcaveStepCostModel::empirical_bucket_index(cand_hi);
        if (cand_hi > ConcaveStepCostModel::kEmpiricalBuckets[static_cast<size_t>(b_obs)] &&
            cand_hi > last_chosen_r &&
            b_hi != b_obs && !is_blacklisted(b_hi)) {
            return cand_hi;
        }
    }
    const int b_lo = b_obs - 1;
    if (b_lo >= 0 && !is_blacklisted(b_lo)) {
        const int cand_lo = ConcaveStepCostModel::kEmpiricalBuckets[static_cast<size_t>(b_lo)];
        if (cand_lo > n_act && cand_lo <= r_cap) {
            return cand_lo;
        }
    }
    return 0;
}

/// Online Bayesian per-depth draft probability calibrator shared across concurrent lanes.
/// Correctly handles right-censoring after first mismatch and early-stop truncation (evaluated_cap).
class MultiLaneDepthCalibrator {
public:
    static constexpr int kMaxDepth = 16;

    MultiLaneDepthCalibrator(double decay = 0.97, double prior_strength = 8.0,
                             double lo = 0.50, double hi = 1.25) noexcept {
        reset(decay, prior_strength, lo, hi);
    }

    void reset(double decay = 0.97, double prior_strength = 8.0,
               double lo = 0.50, double hi = 1.25) noexcept {
        decay_ = (std::isfinite(decay) && decay > 0.0 && decay <= 1.0) ? decay : 0.97;
        prior_strength_ =
            (std::isfinite(prior_strength) && prior_strength > 0.0) ? prior_strength : 8.0;
        lo_ = (std::isfinite(lo) && lo > 0.0) ? lo : 0.50;
        hi_ = (std::isfinite(hi) && hi >= lo_) ? hi : std::max(1.25, lo_);
        pred_sum_.fill(0.0);
        acc_sum_.fill(0.0);
        obs_count_.fill(0);
    }

    /// Observe verification outcome for a single lane.
    /// Only depths [0 .. min(eval_limit, accepted + 1) - 1] were actually tested; drafts after
    /// the first rejection or beyond evaluated_cap (e.g. EOS / max_new stop) are right-censored.
    void observe_lane(const float* draft_probs, int sent, int accepted,
                      int evaluated_cap = -1) noexcept {
        if (!draft_probs || sent <= 0) return;
        const int s = std::min(sent, kMaxDepth);
        const int acc = std::clamp(accepted, 0, s);
        const int eval_limit = (evaluated_cap >= 0) ? std::min(s, evaluated_cap) : s;
        const int tested = std::min(eval_limit, acc + 1);

        for (int d = 0; d < tested; ++d) {
            const float raw = draft_probs[d];
            if (!std::isfinite(raw)) continue;
            const double q = std::clamp(static_cast<double>(raw), 0.01, 0.999);
            const double y = (d < acc) ? 1.0 : 0.0;
            const size_t idx = static_cast<size_t>(d);
            pred_sum_[idx] = pred_sum_[idx] * decay_ + q;
            acc_sum_[idx] = acc_sum_[idx] * decay_ + y;
            obs_count_[idx] += 1;
        }
    }

    double factor(int depth) const noexcept {
        const size_t idx = static_cast<size_t>(std::clamp(depth, 0, kMaxDepth - 1));
        const double num = acc_sum_[idx] + prior_strength_;
        const double den = pred_sum_[idx] + prior_strength_;
        return std::clamp(num / den, lo_, hi_);
    }

    double calibrated_prob(int depth, float raw_prob) const noexcept {
        if (!std::isfinite(raw_prob) || raw_prob <= 0.0f) return 0.0;
        return std::clamp(static_cast<double>(raw_prob) * factor(depth), 0.0, 0.995);
    }

    uint64_t observations(int depth) const noexcept {
        if (depth < 0 || depth >= kMaxDepth) return 0;
        return obs_count_[static_cast<size_t>(depth)];
    }

private:
    double decay_ = 0.97;
    double prior_strength_ = 8.0;
    double lo_ = 0.50;
    double hi_ = 1.25;
    std::array<double, kMaxDepth> pred_sum_{};
    std::array<double, kMaxDepth> acc_sum_{};
    std::array<uint64_t, kMaxDepth> obs_count_{};
};

/// Per-lane draft availability and structural constraints for cross-lane budget allocation.
struct LaneDraftInput {
    const float* probs = nullptr;  // raw draft probabilities [0..avail-1]
    int avail = 0;                 // available drafts after grammar pruning & draft_cnt
    int64_t rem_new = 1;           // max_new - produced (>= 1 means at least base token)
    int64_t rem_ctx = 1;           // max_context - held.size() - 1
    int max_win = 8;               // per-lane max window (including base token, e.g. blk_cap=8)
    bool stop = false;             // cancelled/stopping lane -> window forced to 1
};

/// Output verification budget plan across concurrent lanes.
struct BudgetPlan {
    int n_lanes = 0;
    int total_rows = 0;
    double expected_tokens = 0.0;
    double expected_ms = 0.0;
    double expected_tps_per_ms = 0.0;  // expected_tokens / expected_ms
    std::array<int, 64> win_counts{};  // window size per lane (>= 1 for i < n_lanes)
};

/// O(B * K) globally optimal cross-lane verification row-budget allocator.
///
/// Exploits the nested matroid structure of cumulative acceptance probabilities across lanes
/// (each lane's marginal gain is monotonically non-increasing) and sweeps every feasible total
/// row budget R in [B, R_cap] to find the exact global maximizer of E(R) / T(R) under concave,
/// linear, or arbitrary positive step-cost models.
class BatchBudgetAllocator {
public:
    static constexpr int kMaxLanes = 64;
    static constexpr int kMaxExtra = kMaxLanes * MultiLaneDepthCalibrator::kMaxDepth;

    BudgetPlan allocate(const LaneDraftInput* lanes, int n_lanes, int r_cap,
                        const ConcaveStepCostModel& cost_model,
                        const MultiLaneDepthCalibrator& calibrator,
                        bool force_max = false,
                        double draft_ms_override = -1.0,
                        bool snap_shapes = false,
                        bool waterfill_buckets = false,
                        bool probe_force_max = false,
                        bool clamp_draft_spike = false,
                        bool use_bucket_32 = false) const noexcept {
        BudgetPlan plan{};
        if (!lanes || n_lanes <= 0) return plan;

        const int B = std::min(n_lanes, kMaxLanes);
        plan.n_lanes = B;
        for (int i = 0; i < B; ++i) {
            plan.win_counts[static_cast<size_t>(i)] = 1;
        }

        const auto safe_total_ms = [&](int rows) noexcept -> double {
            const double ms = cost_model.total_ms(rows, draft_ms_override, clamp_draft_spike);
            return (std::isfinite(ms) && ms > 1e-9) ? ms : 1e-9;
        };

        const double base_E = static_cast<double>(B);
        const double base_ms = safe_total_ms(B);
        if (r_cap <= B) {
            plan.total_rows = B;
            plan.expected_tokens = base_E;
            plan.expected_ms = base_ms;
            plan.expected_tps_per_ms = base_E / base_ms;
            return plan;
        }

        std::array<int, kMaxLanes> cap{};
        std::array<std::array<double, MultiLaneDepthCalibrator::kMaxDepth>, kMaxLanes> gain{};
        int64_t total_cap = 0;

        for (int i = 0; i < B; ++i) {
            const LaneDraftInput& L = lanes[i];
            if (L.stop || !L.probs || L.avail <= 0 || L.max_win <= 1 ||
                L.rem_new <= 1 || L.rem_ctx <= 1) {
                cap[static_cast<size_t>(i)] = 0;
                continue;
            }
            const int64_t raw_cap = std::min<int64_t>(
                {static_cast<int64_t>(L.avail),
                 static_cast<int64_t>(L.max_win - 1),
                 L.rem_new - 1,
                 L.rem_ctx - 1,
                 static_cast<int64_t>(MultiLaneDepthCalibrator::kMaxDepth)});
            const int c = static_cast<int>(std::max<int64_t>(0, raw_cap));

            double cum = 1.0;
            int valid = 0;
            for (int m = 0; m < c; ++m) {
                const float raw_p = L.probs[m];
                if (!std::isfinite(raw_p) || raw_p <= 0.0f) break;
                const double p = calibrator.calibrated_prob(m, raw_p);
                if (!(p > 0.0)) break;
                cum *= p;
                if (!(cum > 0.0)) break;
                gain[static_cast<size_t>(i)][static_cast<size_t>(m)] = cum;
                valid = m + 1;
            }
            cap[static_cast<size_t>(i)] = valid;
            total_cap += valid;
        }

        // Low-cardinality discrete shape snapping for ICB / CUDA-graph cache reuse:
        // avoids hashing hundreds of continuous B-tuples into Engine::step_passes_.
        if (snap_shapes && !force_max && B >= 2) {
            auto eval_cand = [&](const std::array<int, kMaxLanes>& cand, int& out_r) noexcept -> double {
                double e = 0.0;
                int r = 0;
                for (int i = 0; i < B; ++i) {
                    const size_t si = static_cast<size_t>(i);
                    const int w = cand[si];
                    r += w;
                    e += 1.0;
                    for (int m = 0; m < w - 1; ++m) {
                        e += gain[si][static_cast<size_t>(m)];
                    }
                }
                out_r = r;
                return e;
            };

            std::array<int, kMaxLanes> best_win{};
            for (int i = 0; i < B; ++i) best_win[static_cast<size_t>(i)] = 1;
            int best_R = B;
            double best_E = base_E;
            double best_ms = base_ms;
            double best_rate = base_E / base_ms;

            if (B >= 3 && waterfill_buckets) {
                // Discrete total-R bucket snapping + bounded-cardinality cap-aware distribution
                // (STRATA_POLY_BATCH_BUDGET_WATERFILL=1, opt-in):
                // 1) Sweep positive-gain extra rows via shared greedy_marginal_sweep() to find r_max.
                // 2) Evaluate discrete total-R buckets {16, 24, 31, 48, 64} clamped to [B, r_max].
                // 3) Distribute each target R in canonical near-uniform cap-aware order: lanes with
                //    hard cap 1 + cap[i] < q (cold/no-draft/stopping/near-EOS) take their full cap
                //    and redistribute remaining budget evenly across uncapped lanes (q+1 to highest
                //    marginal-gain / earliest lanes, q to the rest, deterministic tie-break by index).
                //    For B=4 warm lanes across {4, 16, 24, 31}, this emits <= 7 distinct ordered tuples
                //    (fitting cleanly inside Engine::step_windows()'s 16-entry ICB LRU cache).
                const int64_t r_extra_cap = static_cast<int64_t>(r_cap) - static_cast<int64_t>(B);
                const int max_extra = static_cast<int>(std::min<int64_t>(r_extra_cap, total_cap));
                if (max_extra > 0) {
                    std::array<uint8_t, kMaxExtra> chosen_lane{};
                    std::array<double, kMaxExtra + 1> cum_E{};
                    const int actual_extra =
                        greedy_marginal_sweep(B, max_extra, base_E, cap, gain, chosen_lane, cum_E);
                    const int r_max = B + actual_extra;
                    const bool use_emp_buckets = cost_model.empirical_mode();
                    const int model_cap =
                        use_emp_buckets
                            ? std::max(cost_model.max_rows(), ConcaveStepCostModel::kEmpiricalMaxRows)
                            : std::max(64, cost_model.max_rows());
                    const int bucket_cap = std::min(r_cap, model_cap);
                    const int b32 = (use_bucket_32 && bucket_cap >= 32) ? 32 : 31;
                    const int legacy_buckets[] = {16, 24, b32, 48, 64, 96, 128, 192, 256};
                    const int* bucket_ptr = use_emp_buckets
                                                ? ConcaveStepCostModel::kEmpiricalBuckets.data()
                                                : legacy_buckets;
                    const size_t n_buckets = use_emp_buckets
                                                 ? ConcaveStepCostModel::kNumEmpiricalBuckets
                                                 : (sizeof(legacy_buckets) / sizeof(legacy_buckets[0]));
                    int cand_rs[ConcaveStepCostModel::kNumEmpiricalBuckets + 1] = {};
                    int n_cands = 0;
                    for (size_t bi = 0; bi < n_buckets; ++bi) {
                        const int b_r = bucket_ptr[bi];
                        if (b_r > bucket_cap) break;
                        const int cr = std::clamp(b_r, B, r_max);
                        if (cr <= B) continue;
                        if (n_cands == 0 || cand_rs[n_cands - 1] != cr) {
                            cand_rs[n_cands++] = cr;
                        }
                    }
                    if (r_max > B && (n_cands == 0 || cand_rs[n_cands - 1] < r_max)) {
                        cand_rs[n_cands++] = r_max;
                    }

                    for (int ci = 0; ci < n_cands; ++ci) {
                        const int target_R = cand_rs[ci];
                        std::array<int, kMaxLanes> cand{};
                        for (int i = 0; i < B; ++i) cand[static_cast<size_t>(i)] = 1;
                        int rem = target_R - B;
                        while (rem > 0) {
                            int n_open = 0;
                            int min_headroom = std::numeric_limits<int>::max();
                            for (int i = 0; i < B; ++i) {
                                const size_t si = static_cast<size_t>(i);
                                const int headroom = (1 + cap[si]) - cand[si];
                                if (headroom > 0) {
                                    ++n_open;
                                    if (headroom < min_headroom) min_headroom = headroom;
                                }
                            }
                            if (n_open == 0) break;
                            const int q = rem / n_open;
                            if (q == 0) {
                                std::array<uint8_t, kMaxLanes> picked{};
                                for (int r_i = 0; r_i < rem; ++r_i) {
                                    int best_i = -1;
                                    double best_g = -1.0;
                                    for (int i = 0; i < B; ++i) {
                                        const size_t si = static_cast<size_t>(i);
                                        if (picked[si] || cand[si] >= 1 + cap[si]) continue;
                                        const double g = gain[si][static_cast<size_t>(cand[si] - 1)];
                                        if (best_i < 0 || g > best_g + 1e-9) {
                                            best_g = g;
                                            best_i = i;
                                        }
                                    }
                                    if (best_i < 0) break;
                                    picked[static_cast<size_t>(best_i)] = 1;
                                    cand[static_cast<size_t>(best_i)] += 1;
                                }
                                rem = 0;
                                break;
                            }
                            const int add = std::min(q, min_headroom);
                            for (int i = 0; i < B; ++i) {
                                const size_t si = static_cast<size_t>(i);
                                if (cand[si] < 1 + cap[si]) {
                                    cand[si] += add;
                                    rem -= add;
                                }
                            }
                        }
                        int R = 0;
                        const double E = eval_cand(cand, R);
                        const double ms = safe_total_ms(R);
                        const double rate = E / ms;
                        const bool better =
                            probe_force_max
                                ? (R > best_R || (R == best_R && rate > best_rate * (1.0 + 1e-6)))
                                : (rate > best_rate * (1.0 + 1e-6));
                        if (better) {
                            best_win = cand;
                            best_R = R;
                            best_E = E;
                            best_ms = ms;
                            best_rate = rate;
                        }
                    }
                }
            } else if (B >= 3) {
                // Uniform canonical window k across active non-stopping lanes (at most ~8 distinct shapes).
                int max_k = 1;
                for (int i = 0; i < B; ++i) {
                    max_k = std::max(max_k, 1 + cap[static_cast<size_t>(i)]);
                }
                for (int k = 2; k <= max_k; ++k) {
                    std::array<int, kMaxLanes> cand{};
                    int sum_r = 0;
                    for (int i = 0; i < B; ++i) {
                        const int w = std::min(k, 1 + cap[static_cast<size_t>(i)]);
                        cand[static_cast<size_t>(i)] = w;
                        sum_r += w;
                    }
                    // Trim canonically round-robin from the last lane downward so e.g. (8,8,8,7) is unique.
                    while (sum_r > r_cap) {
                        bool trimmed = false;
                        for (int i = B - 1; i >= 0 && sum_r > r_cap; --i) {
                            int& wi = cand[static_cast<size_t>(i)];
                            if (wi > 1) {
                                --wi;
                                --sum_r;
                                trimmed = true;
                            }
                        }
                        if (!trimmed) break;
                    }
                    int R = 0;
                    const double E = eval_cand(cand, R);
                    const double ms = safe_total_ms(R);
                    const double rate = E / ms;
                    const bool better =
                        probe_force_max
                            ? (R > best_R || (R == best_R && rate > best_rate * (1.0 + 1e-6)))
                            : (rate > best_rate * (1.0 + 1e-6));
                    if (better) {
                        best_win = cand;
                        best_R = R;
                        best_E = E;
                        best_ms = ms;
                        best_rate = rate;
                    }
                }
            } else {
                // B == 2: snap each lane to the discrete grid {1, 2, 4, 6, 8, ...} (<= 25 steady-state pairs).
                static constexpr int kGrid[] = {1, 2, 4, 6, 8, 12, 16};
                int opts[2][8]{};
                int n_opts[2] = {0, 0};
                for (int i = 0; i < 2; ++i) {
                    const int hi = 1 + cap[static_cast<size_t>(i)];
                    for (int g : kGrid) {
                        const int v = std::min(g, hi);
                        if (n_opts[i] == 0 || opts[i][n_opts[i] - 1] != v) {
                            opts[i][n_opts[i]++] = v;
                        }
                    }
                }
                const int max_r = std::min(r_cap, 2 + cap[0] + cap[1]);
                for (int target_r = 3; target_r <= max_r; ++target_r) {
                    bool found = false;
                    std::array<int, kMaxLanes> r_best_win{};
                    double r_best_E = -1.0;
                    for (int i0 = 0; i0 < n_opts[0]; ++i0) {
                        const int w0 = opts[0][i0];
                        for (int i1 = 0; i1 < n_opts[1]; ++i1) {
                            const int w1 = opts[1][i1];
                            if (w0 + w1 != target_r) continue;
                            std::array<int, kMaxLanes> cand{};
                            cand[0] = w0;
                            cand[1] = w1;
                            int R = 0;
                            const double E = eval_cand(cand, R);
                            if (!found || E > r_best_E) {
                                found = true;
                                r_best_win = cand;
                                r_best_E = E;
                            }
                        }
                    }
                    if (!found) continue;
                    const double ms = safe_total_ms(target_r);
                    const double rate = r_best_E / ms;
                    const bool better =
                        probe_force_max
                            ? (target_r > best_R || (target_r == best_R && rate > best_rate * (1.0 + 1e-6)))
                            : (rate > best_rate * (1.0 + 1e-6));
                    if (better) {
                        best_win = r_best_win;
                        best_R = target_r;
                        best_E = r_best_E;
                        best_ms = ms;
                        best_rate = rate;
                    }
                }
            }

            for (int i = 0; i < B; ++i) {
                plan.win_counts[static_cast<size_t>(i)] = best_win[static_cast<size_t>(i)];
            }
            plan.total_rows = best_R;
            plan.expected_tokens = best_E;
            plan.expected_ms = best_ms;
            plan.expected_tps_per_ms = best_E / best_ms;
            return plan;
        }

        const int64_t r_extra_cap = static_cast<int64_t>(r_cap) - static_cast<int64_t>(B);
        const int max_extra = static_cast<int>(std::min<int64_t>(r_extra_cap, total_cap));

        std::array<uint8_t, kMaxExtra> chosen_lane{};
        std::array<double, kMaxExtra + 1> cum_E{};
        const int actual_extra =
            greedy_marginal_sweep(B, max_extra, base_E, cap, gain, chosen_lane, cum_E);

        int best_step = 0;
        double best_E = base_E;
        double best_ms = base_ms;
        double best_rate = base_E / base_ms;

        for (int step = 1; step <= actual_extra; ++step) {
            const int R = B + step;
            const double E = cum_E[static_cast<size_t>(step)];
            const double ms = safe_total_ms(R);
            const double rate = E / ms;
            if (force_max || probe_force_max || rate > best_rate * (1.0 + 1e-6)) {
                best_step = step;
                best_E = E;
                best_ms = ms;
                best_rate = rate;
            }
        }

        for (int s = 0; s < best_step; ++s) {
            plan.win_counts[static_cast<size_t>(chosen_lane[static_cast<size_t>(s)])] += 1;
        }
        plan.total_rows = B + best_step;
        plan.expected_tokens = best_E;
        plan.expected_ms = best_ms;
        plan.expected_tps_per_ms = best_E / best_ms;
        return plan;
    }

private:
    /// Shared O(B * K) greedy marginal-gain sweep with deterministic tie-breaking
    /// (within 1e-9 of max_g, prefer smaller cur_k[i], then smaller lane index i).
    static int greedy_marginal_sweep(
        int B, int max_extra, double base_E,
        const std::array<int, kMaxLanes>& cap,
        const std::array<std::array<double, MultiLaneDepthCalibrator::kMaxDepth>, kMaxLanes>& gain,
        std::array<uint8_t, kMaxExtra>& chosen_lane,
        std::array<double, kMaxExtra + 1>& cum_E) noexcept {
        std::array<int, kMaxLanes> cur_k{};
        cum_E[0] = base_E;
        int actual_extra = 0;
        double E = base_E;
        for (int step = 1; step <= max_extra; ++step) {
            double max_g = 0.0;
            for (int i = 0; i < B; ++i) {
                const size_t si = static_cast<size_t>(i);
                if (cur_k[si] < cap[si]) {
                    const double g = gain[si][static_cast<size_t>(cur_k[si])];
                    if (g > max_g) max_g = g;
                }
            }
            if (!(max_g > 0.0)) break;

            int best_i = -1;
            int best_k = std::numeric_limits<int>::max();
            for (int i = 0; i < B; ++i) {
                const size_t si = static_cast<size_t>(i);
                if (cur_k[si] < cap[si]) {
                    const double g = gain[si][static_cast<size_t>(cur_k[si])];
                    if (max_g - g <= 1e-9) {
                        if (cur_k[si] < best_k) {
                            best_k = cur_k[si];
                            best_i = i;
                        }
                    }
                }
            }
            if (best_i < 0) break;

            const size_t bi = static_cast<size_t>(best_i);
            const double chosen_g = gain[bi][static_cast<size_t>(cur_k[bi])];
            chosen_lane[static_cast<size_t>(step - 1)] = static_cast<uint8_t>(best_i);
            cur_k[bi] += 1;
            E += chosen_g;
            cum_E[static_cast<size_t>(step)] = E;
            actual_extra = step;
        }
        return actual_extra;
    }
};

/// Allocator-coupled dynamic `nd_cap` state machine for batched DFlash2 drafting
/// (opt-in STRATA_POLY_BATCH_DF2_ADAPT_ND=1).
///
/// Tracks consecutive fitted rounds where the budget allocator stays inside the single 16-row
/// decode tile (`total_rows <= 16`), dynamically capping Step C LM head / selector rows `D = n_elig * nd`
/// to `<= 16` without graph thrashing (DFlash2 caches `nd=3`, `nd=4`, `nd=7` graphs simultaneously).
/// Automatically resets to full `max_d` whenever active lane count changes (e.g. 4 -> 3 stragglers),
/// on periodic reprobes every `kReprobeInterval` capped steps, or immediately via hysteresis escape
/// when all eligible lanes saturate `nd_cap` with high calibrated probability (`>= 0.85`).
class BatchDraftCapTracker {
public:
    static constexpr int kReprobeInterval = 32;
    static constexpr int kSettleSteps = 2;
    static constexpr int kTargetTileRows = 16;
    static constexpr int kMinCap = 3;
    static constexpr double kEscapeProbThreshold = 0.85;

    void reset() noexcept {
        last_n_act_ = 0;
        last_n_elig_ = 0;
        settled_steps_ = 0;
        active_cap_ = 0;
        capped_steps_since_probe_ = 0;
        force_next_probe_ = false;
    }

    int next_cap(int n_act, int n_elig, int max_d, bool cost_fitted, bool dcut_force_max,
                 bool alt_probe_active) const noexcept {
        if (max_d <= 0) return 0;
        if (dcut_force_max || !cost_fitted || n_elig <= 1 || alt_probe_active) {
            return max_d;
        }
        if (n_act != last_n_act_ || n_elig != last_n_elig_) {
            return max_d;
        }
        if (active_cap_ <= 0 || active_cap_ >= max_d) {
            return max_d;
        }
        if (force_next_probe_ || capped_steps_since_probe_ >= kReprobeInterval) {
            return max_d;
        }
        const int tile_cap = std::min(max_d, std::max(kMinCap, kTargetTileRows / n_elig));
        return std::min(max_d, std::max(kMinCap, std::min(active_cap_, tile_cap)));
    }

    void observe_plan(const LaneDraftInput* lanes, int n_act, const int* win_counts, int total_rows,
                      int used_cap, int max_d, bool cost_fitted, bool dcut_force_max,
                      bool alt_probe_active, const MultiLaneDepthCalibrator& calibrator) noexcept {
        if (!lanes || !win_counts || n_act <= 0 || max_d <= 0) return;

        int elig_cnt = 0;
        int max_elig_drafts = 0;
        int sat_cnt = 0;
        double sat_prob_sum = 0.0;
        for (int i = 0; i < n_act; ++i) {
            const LaneDraftInput& L = lanes[i];
            if (L.stop || !L.probs || L.avail <= 0) continue;
            ++elig_cnt;
            const int d_chosen = std::max(0, win_counts[i] - 1);
            if (d_chosen > max_elig_drafts) max_elig_drafts = d_chosen;
            if (used_cap > 0 && used_cap < max_d && d_chosen == used_cap && (used_cap - 1) < L.avail) {
                ++sat_cnt;
                sat_prob_sum += calibrator.calibrated_prob(used_cap - 1, L.probs[used_cap - 1]);
            }
        }

        if (n_act != last_n_act_ || elig_cnt != last_n_elig_) {
            reset();
            last_n_act_ = n_act;
            last_n_elig_ = elig_cnt;
        }
        if (dcut_force_max) {
            settled_steps_ = 0;
            active_cap_ = 0;
            capped_steps_since_probe_ = 0;
            force_next_probe_ = false;
            return;
        }

        if (elig_cnt <= 1 || !cost_fitted || alt_probe_active) return;

        if (used_cap > 0 && used_cap < max_d) {
            ++capped_steps_since_probe_;
            const bool high_prob_escape =
                (sat_cnt > 0) &&
                ((sat_prob_sum / static_cast<double>(sat_cnt)) >= kEscapeProbThreshold) &&
                ((sat_cnt * 2 >= elig_cnt) || (total_rows + sat_cnt <= kTargetTileRows));
            if (high_prob_escape || (total_rows > kTargetTileRows && max_elig_drafts >= used_cap)) {
                force_next_probe_ = true;
            }
            return;
        }

        // Uncapped fitted step (initial settling, periodic reprobe, or escape probe): consume probe flags here.
        force_next_probe_ = false;
        capped_steps_since_probe_ = 0;
        const int tile_cap = std::min(max_d, std::max(kMinCap, kTargetTileRows / elig_cnt));
        if (total_rows <= kTargetTileRows && max_elig_drafts <= tile_cap) {
            if (settled_steps_ < kSettleSteps) ++settled_steps_;
            if (settled_steps_ >= kSettleSteps) {
                const int target = (max_elig_drafts <= kMinCap) ? kMinCap : std::min(tile_cap, max_elig_drafts);
                active_cap_ = std::min(max_d, std::max(kMinCap, target));
            }
        } else {
            settled_steps_ = 0;
            active_cap_ = 0;
        }
    }

    int active_cap() const noexcept { return active_cap_; }
    int settled_steps() const noexcept { return settled_steps_; }
    int capped_steps_since_probe() const noexcept { return capped_steps_since_probe_; }
    bool force_next_probe() const noexcept { return force_next_probe_; }

private:
    int last_n_act_ = 0;
    int last_n_elig_ = 0;
    int settled_steps_ = 0;
    int active_cap_ = 0;
    int capped_steps_since_probe_ = 0;
    bool force_next_probe_ = false;
};

}  // namespace strata::poly
