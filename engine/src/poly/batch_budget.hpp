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
    static constexpr int kMaxRows = 64;
    static constexpr double kPriorConcaveRatio = 0.15;

    struct Params {
        double c0 = 1.0;
        double c1 = 0.0;
        double c2 = kPriorConcaveRatio;
    };

    ConcaveStepCostModel() noexcept { reset(); }

    ConcaveStepCostModel(int n_experts, int n_used, int max_rows = 32,
                         int fresh_rounds = 64) noexcept {
        configure(n_experts, n_used, max_rows, fresh_rounds);
    }

    void configure(int n_experts, int n_used, int max_rows = 32,
                   int fresh_rounds = 64) noexcept {
        n_experts_ = n_experts;
        n_used_ = n_used;
        max_rows_ = std::clamp(max_rows, 1, kMaxRows);
        fresh_rounds_ = std::clamp(fresh_rounds, 4, 10000);
        reset();
    }

    void reset() noexcept {
        round_ = 0;
        ema_ms_.fill(0.0);
        count_.fill(0);
        last_round_.fill(0);
        draft_ema_ms_ = 0.0;
        draft_count_ = 0;
        draft_last_round_ = 0;
        c0_ = 1.0;
        c1_ = 0.0;
        c2_ = kPriorConcaveRatio;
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

        refit_();
    }

    /// Predicted verification step latency in milliseconds for R >= 1 rows.
    /// Guaranteed finite, strictly positive, monotonically non-decreasing, and concave in R.
    double predict_ms(int R) const noexcept {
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
    double total_ms(int R, double draft_override_ms = -1.0) const noexcept {
        if (!has_observations_) return predict_ms(R);
        const double d = (std::isfinite(draft_override_ms) && draft_override_ms >= 0.0)
                             ? draft_override_ms
                             : draft_ms();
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
        return 1.0 + kPriorConcaveRatio * (basis_phi(R) - 1.0);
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
            w_prior_sum += w * (1.0 + kPriorConcaveRatio * psi);
        }

        fresh_distinct_ = n_fresh;

        // Stage 0: 0 fresh observations -> dimensionless concave prior.
        if (n_fresh == 0 || !(total_w > 0.0)) {
            c0_ = 1.0;
            c1_ = 0.0;
            c2_ = kPriorConcaveRatio;
            has_observations_ = false;
            has_fitted_ = false;
            return;
        }

        // Stage 1: 1 fresh distinct R -> scale dimensionless concave prior to match ema_ms[R0].
        if (n_fresh == 1) {
            const double scale = fresh_y[0] / prior_curve_(fresh_r[0]);
            c0_ = scale;
            c1_ = 0.0;
            c2_ = kPriorConcaveRatio * scale;
            has_observations_ = true;
            has_fitted_ = false;
            return;
        }

        // Stage 2: >= 2 fresh distinct R -> exact 3-variable active-set NNLS with vanishing ridge.
        const double y_bar = wy_sum / total_w;
        const double scale_prior = wy_sum / w_prior_sum;
        const double c1_prior = 0.0;
        const double c2_prior = kPriorConcaveRatio * scale_prior;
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

    int n_experts_ = 0;
    int n_used_ = 0;
    int max_rows_ = 32;
    int fresh_rounds_ = 64;
    uint64_t round_ = 0;

    std::array<double, kMaxRows + 1> ema_ms_{};
    std::array<uint32_t, kMaxRows + 1> count_{};
    std::array<uint64_t, kMaxRows + 1> last_round_{};

    double draft_ema_ms_ = 0.0;
    uint32_t draft_count_ = 0;
    uint64_t draft_last_round_ = 0;

    double c0_ = 1.0;
    double c1_ = 0.0;
    double c2_ = kPriorConcaveRatio;
    bool has_observations_ = false;
    bool has_fitted_ = false;
    int fresh_distinct_ = 0;
};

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
                        double draft_ms_override = -1.0) const noexcept {
        BudgetPlan plan{};
        if (!lanes || n_lanes <= 0) return plan;

        const int B = std::min(n_lanes, kMaxLanes);
        plan.n_lanes = B;
        for (int i = 0; i < B; ++i) {
            plan.win_counts[static_cast<size_t>(i)] = 1;
        }

        const auto safe_total_ms = [&](int rows) noexcept -> double {
            const double ms = cost_model.total_ms(rows, draft_ms_override);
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

        const int64_t r_extra_cap = static_cast<int64_t>(r_cap) - static_cast<int64_t>(B);
        const int max_extra = static_cast<int>(std::min<int64_t>(r_extra_cap, total_cap));

        std::array<int, kMaxLanes> cur_k{};
        std::array<uint8_t, kMaxExtra> chosen_lane{};

        int best_step = 0;
        double best_E = base_E;
        double best_ms = base_ms;
        double best_rate = base_E / base_ms;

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

            // Deterministic tie-breaking: within 1e-9 of max_g, prefer smaller cur_k[i], then smaller i.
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

            const int R = B + step;
            const double ms = safe_total_ms(R);
            const double rate = E / ms;
            if (force_max || rate > best_rate * (1.0 + 1e-6)) {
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
};

}  // namespace strata::poly
