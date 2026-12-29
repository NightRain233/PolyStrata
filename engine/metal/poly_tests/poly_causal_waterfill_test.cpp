// metal/poly_tests/poly_causal_waterfill_test.cpp - Standalone unit & mathematical verification
// suite for lossless batched Leviathan budget deadlock fixes and F0-causal pre-sampling
// unary waterfilling.
#include "batch_budget.hpp"
#include "batch_leviathan_ctx.hpp"
#include "causal_waterfill.hpp"
#include "hw_topo.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <set>
#include <vector>

namespace {

using strata::poly::BatchBudgetAllocator;
using strata::poly::BatchBudgetWaterfillModes;
using strata::poly::BatchDFlash2DrawContext;
using strata::poly::BudgetPlan;
using strata::poly::CausalUnaryBinCalibrator;
using strata::poly::CausalWaterfillPlan;
using strata::poly::ConcaveStepCostModel;
using strata::poly::LaneDraftInput;
using strata::poly::MultiLaneDepthCalibrator;
using strata::poly::causal_waterfill_r64_nd_cap;
using strata::poly::compute_f0_unary_max_prob;
using strata::poly::compute_symmetric_causal_probs;
using strata::poly::filter_cold_draft_spike;
using strata::poly::parse_batch_budget_waterfill_env;
using strata::poly::plan_causal_waterfill_fixed_r;
using strata::poly::plan_causal_waterfill_fixed_r_calibrated;
using strata::poly::resolve_batch_budget_waterfill_modes;
using strata::poly::should_exclude_cold_draft_spike;
using strata::poly::should_suppress_adapt_nd_for_causal_lev;

using strata::poly::metal_detail::MetalHwTopo;
using strata::poly::metal_detail::MetalTierDefaults;
using strata::poly::metal_detail::is_apple10_m5_16g_tier;
using strata::poly::metal_detail::is_apple10_pro_64g_tier;
using strata::poly::metal_detail::is_apple10_ultra_96g_tier;
using strata::poly::metal_detail::is_apple9_m4_tier;

int g_fail = 0;
int g_pass = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL poly_causal_waterfill_test.cpp:%d: %s\n", line, expr);
        ++g_fail;
    } else {
        ++g_pass;
    }
}

#define CHECK(x) check_impl((x), #x, __LINE__)

bool near(double a, double b, double eps = 1e-6) {
    return std::fabs(a - b) <= eps;
}

// -----------------------------------------------------------------------------
// Exact __int128 rational arithmetic for exact TVD == 0/1 proof
// -----------------------------------------------------------------------------
struct Rat {
    __int128 num = 0;
    __int128 den = 1;

    static __int128 abs128(__int128 x) noexcept { return x < 0 ? -x : x; }

    static __int128 gcd128(__int128 a, __int128 b) noexcept {
        a = abs128(a);
        b = abs128(b);
        while (b != 0) {
            const __int128 r = a % b;
            a = b;
            b = r;
        }
        return a == 0 ? 1 : a;
    }

    static Rat make(__int128 n, __int128 d) noexcept {
        if (d < 0) {
            n = -n;
            d = -d;
        }
        if (n == 0) return Rat{0, 1};
        const __int128 g = gcd128(n, d);
        return Rat{n / g, d / g};
    }

    Rat operator+(const Rat& o) const noexcept {
        const __int128 g = gcd128(den, o.den);
        const __int128 a = den / g;
        const __int128 b = o.den / g;
        return make(num * b + o.num * a, a * o.den);
    }

    Rat operator-(const Rat& o) const noexcept {
        const __int128 g = gcd128(den, o.den);
        const __int128 a = den / g;
        const __int128 b = o.den / g;
        return make(num * b - o.num * a, a * o.den);
    }

    Rat operator*(const Rat& o) const noexcept {
        if (num == 0 || o.num == 0) return Rat{0, 1};
        const __int128 g1 = gcd128(num, o.den);
        const __int128 g2 = gcd128(o.num, den);
        return make((num / g1) * (o.num / g2), (den / g2) * (o.den / g1));
    }

    Rat operator/(const Rat& o) const noexcept {
        return (*this) * Rat::make(o.den, o.num);
    }

    bool operator<(const Rat& o) const noexcept { return num * o.den < o.num * den; }
    bool operator<=(const Rat& o) const noexcept { return num * o.den <= o.num * den; }
    bool operator>(const Rat& o) const noexcept { return num * o.den > o.num * den; }

    Rat abs_val() const noexcept { return num < 0 ? Rat{-num, den} : *this; }
};

constexpr int kV = 5;
using RatDist = std::array<Rat, kV>;
using RatTrans = std::array<RatDist, kV>;
using RatJoint = std::array<std::array<Rat, kV>, kV>;

RatDist exact_dist_from_logits(const std::array<float, kV>& logits, float temp) {
    constexpr int kDen = 1000;
    double max_l = logits[0];
    for (int i = 1; i < kV; ++i) max_l = std::max(max_l, static_cast<double>(logits[i]));
    std::array<double, kV> ex{};
    double sum = 0.0;
    for (int i = 0; i < kV; ++i) {
        ex[i] = std::exp((static_cast<double>(logits[i]) - max_l) / static_cast<double>(temp));
        sum += ex[i];
    }
    std::array<int, kV> cnt{};
    int total = 0;
    int best_i = 0;
    for (int i = 0; i < kV; ++i) {
        cnt[i] = std::max(1, static_cast<int>(std::llround((ex[i] / sum) * kDen)));
        total += cnt[i];
        if (cnt[i] > cnt[best_i]) best_i = i;
    }
    cnt[best_i] += (kDen - total);
    RatDist out{};
    for (int i = 0; i < kV; ++i) out[i] = Rat::make(cnt[i], kDen);
    return out;
}

RatDist exact_residual(const RatDist& p, const RatDist& q) {
    RatDist diff{};
    Rat z = Rat::make(0, 1);
    for (int x = 0; x < kV; ++x) {
        const Rat d = p[x] - q[x];
        if (d.num > 0) {
            diff[x] = d;
            z = z + d;
        } else {
            diff[x] = Rat::make(0, 1);
        }
    }
    RatDist r{};
    if (z.num == 0) {
        for (int x = 0; x < kV; ++x) r[x] = Rat::make(0, 1);
        return r;
    }
    for (int x = 0; x < kV; ++x) r[x] = diff[x] / z;
    return r;
}

// Compute exact rational 2-token joint distribution P~(x0, x1) under Leviathan speculative
// verification with window size w in {1, 2, 3} (0, 1, or 2 drafts verified in the step).
RatJoint exact_2step_leviathan_joint(const RatDist& p0, const RatTrans& p1,
                                     const RatDist& q0, const RatTrans& q1, int w) {
    RatJoint joint{};
    for (int a = 0; a < kV; ++a) {
        for (int b = 0; b < kV; ++b) joint[a][b] = Rat::make(0, 1);
    }

    if (w <= 1) {
        for (int x0 = 0; x0 < kV; ++x0) {
            for (int x1 = 0; x1 < kV; ++x1) {
                joint[x0][x1] = p0[x0] * p1[x0][x1];
            }
        }
        return joint;
    }

    const RatDist r0 = exact_residual(p0, q0);
    if (w == 2) {
        for (int c0 = 0; c0 < kV; ++c0) {
            const Rat acc0 = (p0[c0] < q0[c0]) ? p0[c0] : q0[c0];       // q0(c0) * alpha0(c0)
            const Rat rej0 = q0[c0] - acc0;                             // q0(c0) * (1 - alpha0(c0))
            // Accept c0 -> bonus x1 ~ p1(. | c0).
            for (int x1 = 0; x1 < kV; ++x1) {
                joint[c0][x1] = joint[c0][x1] + acc0 * p1[c0][x1];
            }
            // Reject c0 -> x0 ~ r0(.), next step x1 ~ p1(. | x0).
            if (rej0.num > 0) {
                for (int x0 = 0; x0 < kV; ++x0) {
                    if (r0[x0].num == 0) continue;
                    const Rat w0 = rej0 * r0[x0];
                    for (int x1 = 0; x1 < kV; ++x1) {
                        joint[x0][x1] = joint[x0][x1] + w0 * p1[x0][x1];
                    }
                }
            }
        }
        return joint;
    }

    // w >= 3: 2 sequential Leviathan drafts (c0, c1).
    for (int c0 = 0; c0 < kV; ++c0) {
        const Rat acc0 = (p0[c0] < q0[c0]) ? p0[c0] : q0[c0];
        const Rat rej0 = q0[c0] - acc0;
        const RatDist r1 = exact_residual(p1[c0], q1[c0]);

        // Reject at depth 0 -> x0 ~ r0(.), next step x1 ~ p1(. | x0).
        if (rej0.num > 0) {
            for (int x0 = 0; x0 < kV; ++x0) {
                if (r0[x0].num == 0) continue;
                const Rat w0 = rej0 * r0[x0];
                for (int x1 = 0; x1 < kV; ++x1) {
                    joint[x0][x1] = joint[x0][x1] + w0 * p1[x0][x1];
                }
            }
        }

        // Accept c0 -> verify c1 ~ q1(. | c0) against p1(. | c0).
        for (int c1 = 0; c1 < kV; ++c1) {
            const Rat q1c = q1[c0][c1];
            const Rat p1c = p1[c0][c1];
            const Rat acc1 = (p1c < q1c) ? p1c : q1c;
            const Rat rej1 = q1c - acc1;
            joint[c0][c1] = joint[c0][c1] + acc0 * acc1;
            if (rej1.num > 0) {
                for (int x1 = 0; x1 < kV; ++x1) {
                    if (r1[x1].num == 0) continue;
                    joint[c0][x1] = joint[c0][x1] + acc0 * rej1 * r1[x1];
                }
            }
        }
    }
    return joint;
}

Rat exact_joint_tvd(const RatJoint& got, const RatDist& p0, const RatTrans& p1) {
    Rat sum = Rat::make(0, 1);
    for (int x0 = 0; x0 < kV; ++x0) {
        for (int x1 = 0; x1 < kV; ++x1) {
            const Rat target = p0[x0] * p1[x0][x1];
            sum = sum + (got[x0][x1] - target).abs_val();
        }
    }
    return sum * Rat::make(1, 2);
}

// -----------------------------------------------------------------------------
// 1. Exact Rational TVD == 0/1 Proof + Non-Causal Negative Control
// -----------------------------------------------------------------------------
void test_exact_rational_tvd_zero_and_negative_control() {
    constexpr float kTemp = 0.6f;

    // 4 anchor regimes with distinct F0 unary confidence profiles -> drives variable w in {1, 2, 3}.
    const std::array<std::array<float, kV>, 4> anchor_unary_logits = {{
        {6.0f, 0.2f, 0.1f, 0.0f, -0.5f},   // Regime 0: very peaked unary -> bin 3 (w=3)
        {2.2f, 0.8f, 0.2f, 0.0f, -0.2f},   // Regime 1: moderate unary -> bin 2 (w=2)
        {1.0f, 0.9f, 0.8f, 0.7f, 0.6f},    // Regime 2: flat unary -> bin 0 (w=1)
        {3.5f, 0.5f, 0.2f, 0.1f, -0.1f},   // Regime 3: high unary -> bin 3 (w=3)
    }};
    const std::array<std::array<float, kV>, 4> target_logits_0 = {{
        {5.2f, 0.9f, 0.2f, -0.3f, -0.6f},
        {1.8f, 1.5f, 0.4f, -0.1f, -0.5f},
        {0.4f, 1.7f, 0.9f, 0.3f, -0.4f},
        {2.0f, 2.4f, 0.1f, -0.2f, -0.8f},
    }};
    const std::array<std::array<float, kV>, 4> draft_logits_0 = {{
        {5.8f, 0.3f, 0.1f, 0.0f, -0.5f},
        {2.1f, 0.9f, 0.3f, 0.0f, -0.3f},
        {1.1f, 0.8f, 0.7f, 0.6f, 0.5f},
        {3.4f, 0.6f, 0.2f, 0.1f, -0.2f},
    }};

    CausalUnaryBinCalibrator cal;
    std::array<std::array<float, 2>, 4> lane_u{};
    std::array<LaneDraftInput, 4> lanes{};
    for (int r = 0; r < 4; ++r) {
        const float u0 = compute_f0_unary_max_prob(anchor_unary_logits[r].data(), kV, kTemp);
        const float u1 = compute_f0_unary_max_prob(draft_logits_0[r].data(), kV, kTemp);
        lane_u[r] = {u0, u1};
        lanes[r] = LaneDraftInput{lane_u[r].data(), 2, 16, 16, 3, false};
    }

    // Target R = 9 across 4 lanes with min_elig_win = 1 -> variable windows spanning {1, 2, 3}.
    const CausalWaterfillPlan plan =
        plan_causal_waterfill_fixed_r(lanes.data(), 4, /*target_r=*/9, cal, /*min_elig_win=*/1);
    CHECK(plan.n_lanes == 4);
    CHECK(plan.total_rows == 9);
    bool seen_w1 = false, seen_w2 = false, seen_w3 = false;
    for (int r = 0; r < 4; ++r) {
        const int w = plan.win_counts[static_cast<size_t>(r)];
        CHECK(w >= 1 && w <= 3);
        if (w == 1) seen_w1 = true;
        if (w == 2) seen_w2 = true;
        if (w == 3) seen_w3 = true;
    }
    CHECK(seen_w1 && seen_w2 && seen_w3);

    // Exact rational TVD == 0/1 for every regime under its F0-causal window w(anchor), and for all w in {1,2,3}.
    for (int r = 0; r < 4; ++r) {
        const RatDist p0 = exact_dist_from_logits(target_logits_0[r], kTemp);
        const RatDist q0 = exact_dist_from_logits(draft_logits_0[r], kTemp);
        RatTrans p1{}, q1{};
        for (int x0 = 0; x0 < kV; ++x0) {
            std::array<float, kV> tp1{}, dq1{};
            for (int x1 = 0; x1 < kV; ++x1) {
                tp1[x1] = 0.6f * static_cast<float>((x0 + 2 * x1 + r) % kV) - 0.3f * static_cast<float>(x1);
                dq1[x1] = 0.5f * static_cast<float>((2 * x0 + x1 + r + 1) % kV) - 0.2f * static_cast<float>(x1);
            }
            p1[x0] = exact_dist_from_logits(tp1, kTemp);
            q1[x0] = exact_dist_from_logits(dq1, kTemp);
        }

        const int w_causal = plan.win_counts[static_cast<size_t>(r)];
        const RatJoint j_causal = exact_2step_leviathan_joint(p0, p1, q0, q1, w_causal);
        const Rat tvd_causal = exact_joint_tvd(j_causal, p0, p1);
        CHECK(tvd_causal.num == 0 && tvd_causal.den == 1);

        // Also prove every individual w in {1, 2, 3} gives exact TVD == 0/1.
        for (int w = 1; w <= 3; ++w) {
            const RatJoint jw = exact_2step_leviathan_joint(p0, p1, q0, q1, w);
            const Rat tvd_w = exact_joint_tvd(jw, p0, p1);
            CHECK(tvd_w.num == 0 && tvd_w.den == 1);
        }
    }

    // Negative control: conditioning window size w(c0) on the realized sampled draft token c0
    // (keep w=2 if q0(c0) >= 0.25 else cut to w=1 and sample p0 directly) produces strictly positive TVD > 0!
    {
        const RatDist p0 = exact_dist_from_logits({0.3f, 2.2f, 0.8f, 0.1f, -0.4f}, kTemp);
        const RatDist q0 = exact_dist_from_logits({2.1f, 0.6f, 0.5f, 0.2f, -0.2f}, kTemp);
        const RatDist r0 = exact_residual(p0, q0);
        const Rat thresh = Rat::make(1, 4);
        RatDist biased{};
        for (int x = 0; x < kV; ++x) biased[x] = Rat::make(0, 1);

        bool has_kept = false;
        bool has_cut = false;
        for (int c0 = 0; c0 < kV; ++c0) {
            if (thresh <= q0[c0]) {
                // Keep draft c0 (w=2): verify with Leviathan acceptance & full residual r0.
                has_kept = true;
                const Rat acc = (p0[c0] < q0[c0]) ? p0[c0] : q0[c0];
                const Rat rej = q0[c0] - acc;
                biased[c0] = biased[c0] + acc;
                for (int x = 0; x < kV; ++x) {
                    biased[x] = biased[x] + rej * r0[x];
                }
            } else {
                // Cut window to w=1 after observing low-prob c0: draw directly from target p0.
                has_cut = true;
                for (int x = 0; x < kV; ++x) {
                    biased[x] = biased[x] + q0[c0] * p0[x];
                }
            }
        }
        CHECK(has_kept && has_cut);
        Rat sum_b = Rat::make(0, 1);
        Rat tvd_biased = Rat::make(0, 1);
        for (int x = 0; x < kV; ++x) {
            sum_b = sum_b + biased[x];
            tvd_biased = tvd_biased + (biased[x] - p0[x]).abs_val();
        }
        tvd_biased = tvd_biased * Rat::make(1, 2);
        CHECK(sum_b.num == 1 && sum_b.den == 1);
        CHECK(tvd_biased.num > 0);
    }
}

// -----------------------------------------------------------------------------
// 2. Monte Carlo chi^2 Goodness-of-Fit (N = 200,000 trials, T = 0.6, 4 lanes R=16)
// -----------------------------------------------------------------------------
struct XorShift64 {
    uint64_t state;
    explicit XorShift64(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next_u64() noexcept {
        uint64_t x = state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        state = x;
        return x;
    }
    double u01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

int sample_cat(const std::array<double, kV>& probs, XorShift64& rng) noexcept {
    const double u = rng.u01();
    double c = 0.0;
    for (int i = 0; i < kV - 1; ++i) {
        c += probs[static_cast<size_t>(i)];
        if (u < c) return i;
    }
    return kV - 1;
}

std::array<double, kV> softmax_v(const std::array<float, kV>& logits, float temp) noexcept {
    double max_l = logits[0];
    for (int i = 1; i < kV; ++i) max_l = std::max(max_l, static_cast<double>(logits[i]));
    std::array<double, kV> p{};
    double sum = 0.0;
    for (int i = 0; i < kV; ++i) {
        p[static_cast<size_t>(i)] =
            std::exp((static_cast<double>(logits[static_cast<size_t>(i)]) - max_l) / static_cast<double>(temp));
        sum += p[static_cast<size_t>(i)];
    }
    for (int i = 0; i < kV; ++i) p[static_cast<size_t>(i)] /= sum;
    return p;
}

std::array<double, kV> residual_v(const std::array<double, kV>& p,
                                  const std::array<double, kV>& q) noexcept {
    std::array<double, kV> r{};
    double z = 0.0;
    for (int i = 0; i < kV; ++i) {
        const double d = std::max(0.0, p[static_cast<size_t>(i)] - q[static_cast<size_t>(i)]);
        r[static_cast<size_t>(i)] = d;
        z += d;
    }
    if (z > 0.0) {
        for (int i = 0; i < kV; ++i) r[static_cast<size_t>(i)] /= z;
    } else {
        r = p;
    }
    return r;
}

void test_monte_carlo_chi2_gof() {
    constexpr int kLanes = 4;
    constexpr int kTargetR = 16;
    constexpr int kTrials = 200000;
    constexpr float kTemp = 0.6f;

    // 4 lanes with distinct F0 unary confidence -> non-uniform waterfill w_i summing to 16.
    const std::array<std::array<float, kV>, kLanes> unary_logits = {{
        {5.5f, 0.3f, 0.1f, -0.2f, -0.6f},  // Lane 0: very high confidence -> large w
        {3.2f, 0.6f, 0.2f, -0.1f, -0.4f},  // Lane 1: high confidence
        {1.9f, 0.9f, 0.4f, 0.1f, -0.2f},   // Lane 2: medium confidence
        {0.8f, 0.7f, 0.6f, 0.5f, 0.4f},    // Lane 3: low confidence -> small w
    }};
    const std::array<std::array<float, kV>, kLanes> target_logits = {{
        {1.6f, 0.8f, 0.3f, -0.2f, -0.5f},
        {0.9f, 1.4f, 0.5f, 0.0f, -0.4f},
        {0.4f, 0.9f, 1.2f, 0.3f, -0.2f},
        {0.6f, 0.5f, 0.7f, 0.9f, 0.2f},
    }};
    const std::array<std::array<float, kV>, kLanes> draft_logits = {{
        {1.9f, 0.6f, 0.2f, 0.0f, -0.4f},
        {1.2f, 1.0f, 0.4f, 0.1f, -0.3f},
        {0.8f, 0.6f, 1.0f, 0.4f, 0.0f},
        {0.2f, 0.8f, 0.5f, 0.6f, 0.7f},
    }};

    CausalUnaryBinCalibrator cal;
    std::array<std::array<float, 6>, kLanes> lane_u{};
    std::array<LaneDraftInput, kLanes> lanes{};
    std::array<std::array<double, kV>, kLanes> p0{};
    std::array<std::array<double, kV>, kLanes> q0{};
    std::array<std::array<double, kV>, kLanes> r0{};
    std::array<std::array<std::array<double, kV>, kV>, kLanes> p1{};
    std::array<std::array<std::array<double, kV>, kV>, kLanes> q1{};
    std::array<std::array<std::array<double, kV>, kV>, kLanes> r1{};

    for (int i = 0; i < kLanes; ++i) {
        const float u = compute_f0_unary_max_prob(unary_logits[static_cast<size_t>(i)].data(), kV, kTemp);
        lane_u[static_cast<size_t>(i)].fill(u);
        lanes[static_cast<size_t>(i)] =
            LaneDraftInput{lane_u[static_cast<size_t>(i)].data(), 6, 32, 32, 7, false};
        p0[static_cast<size_t>(i)] = softmax_v(target_logits[static_cast<size_t>(i)], kTemp);
        q0[static_cast<size_t>(i)] = softmax_v(draft_logits[static_cast<size_t>(i)], kTemp);
        r0[static_cast<size_t>(i)] = residual_v(p0[static_cast<size_t>(i)], q0[static_cast<size_t>(i)]);
        for (int x0 = 0; x0 < kV; ++x0) {
            std::array<float, kV> tp1{}, dq1{};
            for (int x1 = 0; x1 < kV; ++x1) {
                tp1[static_cast<size_t>(x1)] =
                    0.35f * static_cast<float>((x0 + 2 * x1 + i) % kV) - 0.15f * static_cast<float>(x1);
                dq1[static_cast<size_t>(x1)] =
                    0.30f * static_cast<float>((2 * x0 + x1 + i + 1) % kV) - 0.10f * static_cast<float>(x1);
            }
            p1[static_cast<size_t>(i)][static_cast<size_t>(x0)] = softmax_v(tp1, kTemp);
            q1[static_cast<size_t>(i)][static_cast<size_t>(x0)] = softmax_v(dq1, kTemp);
            r1[static_cast<size_t>(i)][static_cast<size_t>(x0)] = residual_v(
                p1[static_cast<size_t>(i)][static_cast<size_t>(x0)],
                q1[static_cast<size_t>(i)][static_cast<size_t>(x0)]);
        }
    }

    const CausalWaterfillPlan wf =
        plan_causal_waterfill_fixed_r(lanes.data(), kLanes, kTargetR, cal, /*min_elig_win=*/2);
    CHECK(wf.total_rows == kTargetR);
    CHECK(wf.win_counts[0] > wf.win_counts[3]);  // confirms non-uniform variable windows!

    XorShift64 rng(0x5eed1234cafe9876ULL);
    for (int i = 0; i < kLanes; ++i) {
        const size_t si = static_cast<size_t>(i);
        const int w = wf.win_counts[si];
        CHECK(w >= 2 && w <= 7);

        std::array<int64_t, kV> obs0{};
        std::array<int64_t, kV * kV> obs_joint{};

        for (int t = 0; t < kTrials; ++t) {
            // Sequential Leviathan rejection sampling on w - 1 drafts (at least 1 draft since w >= 2).
            int x0 = 0;
            int x1 = 0;
            const int c0 = sample_cat(q0[si], rng);
            const double alpha0 =
                std::min(1.0, p0[si][static_cast<size_t>(c0)] / q0[si][static_cast<size_t>(c0)]);
            if (rng.u01() < alpha0) {
                x0 = c0;
                if (w >= 3) {
                    const int c1 = sample_cat(q1[si][static_cast<size_t>(x0)], rng);
                    const double alpha1 = std::min(
                        1.0,
                        p1[si][static_cast<size_t>(x0)][static_cast<size_t>(c1)] /
                            q1[si][static_cast<size_t>(x0)][static_cast<size_t>(c1)]);
                    if (rng.u01() < alpha1) {
                        x1 = c1;
                    } else {
                        x1 = sample_cat(r1[si][static_cast<size_t>(x0)], rng);
                    }
                } else {
                    // w == 2: accepted c0 -> bonus token x1 ~ p1(. | x0).
                    x1 = sample_cat(p1[si][static_cast<size_t>(x0)], rng);
                }
            } else {
                x0 = sample_cat(r0[si], rng);
                x1 = sample_cat(p1[si][static_cast<size_t>(x0)], rng);
            }
            obs0[static_cast<size_t>(x0)] += 1;
            obs_joint[static_cast<size_t>(x0 * kV + x1)] += 1;
        }

        // Marginal x0 chi^2 (df = 4).
        double chi2_0 = 0.0;
        for (int a = 0; a < kV; ++a) {
            const double exp_c = static_cast<double>(kTrials) * p0[si][static_cast<size_t>(a)];
            const double diff = static_cast<double>(obs0[static_cast<size_t>(a)]) - exp_c;
            chi2_0 += (diff * diff) / exp_c;
        }
        const double z0 = (chi2_0 - 4.0) / std::sqrt(8.0);
        CHECK(z0 < 3.5);

        // Joint (x0, x1) chi^2 (df = 24).
        double chi2_j = 0.0;
        for (int a = 0; a < kV; ++a) {
            for (int b = 0; b < kV; ++b) {
                const double exp_c = static_cast<double>(kTrials) *
                                     p0[si][static_cast<size_t>(a)] *
                                     p1[si][static_cast<size_t>(a)][static_cast<size_t>(b)];
                const double diff = static_cast<double>(obs_joint[static_cast<size_t>(a * kV + b)]) - exp_c;
                chi2_j += (diff * diff) / exp_c;
            }
        }
        const double zj = (chi2_j - 24.0) / std::sqrt(48.0);
        CHECK(zj < 3.5);
    }
}

// -----------------------------------------------------------------------------
// 3. compute_f0_unary_max_prob & CausalUnaryBinCalibrator Unit Tests
// -----------------------------------------------------------------------------
void test_unary_max_prob_and_calibrator() {
    // Exact softmax hand-check.
    {
        const float tv[4] = {2.0f, 1.0f, 0.0f, -1.0f};
        const float got = compute_f0_unary_max_prob(tv, 4, 1.0f);
        const double ref = 1.0 / (1.0 + std::exp(-1.0) + std::exp(-2.0) + std::exp(-3.0));
        CHECK(near(got, ref, 1e-6));

        // Shift invariance with huge offset (+1000).
        const float tv_shift[4] = {1002.0f, 1001.0f, 1000.0f, 999.0f};
        CHECK(near(compute_f0_unary_max_prob(tv_shift, 4, 1.0f), ref, 1e-6));
    }

    // output_multiplier & logit_softcap (matches dflash2.metal).
    {
        const float tv[3] = {4.0f, 2.0f, 0.0f};
        const float mult = 0.5f;
        const float sc = 1.5f;
        const float dt = 0.6f;
        const double s0 = sc * std::tanh((4.0 * mult) / sc);
        const double s1 = sc * std::tanh((2.0 * mult) / sc);
        const double s2 = sc * std::tanh((0.0 * mult) / sc);
        const double ref =
            1.0 / (1.0 + std::exp((s1 - s0) / dt) + std::exp((s2 - s0) / dt));
        const float got = compute_f0_unary_max_prob(tv, 3, dt, mult, sc);
        CHECK(near(got, ref, 1e-5));
    }

    // Extreme draw_temp & clamping [0.05, 0.995].
    {
        const float peaked[2] = {5.0f, 0.0f};
        CHECK(near(compute_f0_unary_max_prob(peaked, 2, 1e-8f), 0.995f, 1e-6));
        const float flat32[32] = {};
        CHECK(near(compute_f0_unary_max_prob(flat32, 32, 1.0f), 0.05f, 1e-6));
        const float flat16[16] = {};
        CHECK(near(compute_f0_unary_max_prob(flat16, 16, 1e6f), 1.0f / 16.0f, 1e-5));
        // Large top_k (> 64 stack fast-path), strictly inside [0.05, 0.995].
        std::array<float, 100> big{};
        big.fill(0.0f);
        big[42] = 3.6f;
        const double ref_big = 1.0 / (1.0 + 99.0 * std::exp(-3.6 / 0.6));
        CHECK(near(compute_f0_unary_max_prob(big.data(), 100, 0.6f), ref_big, 1e-5));
    }

    // Hostile inputs -> safe fallback 0.75f or skipping non-finite entries.
    {
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const float inf_v = std::numeric_limits<float>::infinity();
        const float ok_tv[2] = {2.0f, 1.0f};
        CHECK(near(compute_f0_unary_max_prob(nullptr, 16, 0.6f), 0.75f, 1e-7));
        CHECK(near(compute_f0_unary_max_prob(ok_tv, 0, 0.6f), 0.75f, 1e-7));
        CHECK(near(compute_f0_unary_max_prob(ok_tv, -3, 0.6f), 0.75f, 1e-7));
        CHECK(near(compute_f0_unary_max_prob(ok_tv, 2, 0.0f), 0.75f, 1e-7));
        CHECK(near(compute_f0_unary_max_prob(ok_tv, 2, -0.6f), 0.75f, 1e-7));
        CHECK(near(compute_f0_unary_max_prob(ok_tv, 2, nan_v), 0.75f, 1e-7));
        CHECK(near(compute_f0_unary_max_prob(ok_tv, 2, inf_v), 0.75f, 1e-7));
        CHECK(near(compute_f0_unary_max_prob(ok_tv, 2, 0.6f, nan_v), 0.75f, 1e-7));

        const float all_bad[4] = {nan_v, -inf_v, inf_v, nan_v};
        CHECK(near(compute_f0_unary_max_prob(all_bad, 4, 0.6f), 0.75f, 1e-7));

        // Mix of finite and non-finite matches finite subset exactly.
        const float mixed[5] = {nan_v, 2.0f, -inf_v, 1.0f, inf_v};
        CHECK(near(compute_f0_unary_max_prob(mixed, 5, 1.0f),
                   compute_f0_unary_max_prob(ok_tv, 2, 1.0f), 1e-7));
    }

    // CausalUnaryBinCalibrator: bins, priors, right-censoring, convergence, clamping, reset.
    {
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const float inf_v = std::numeric_limits<float>::infinity();
        CHECK(CausalUnaryBinCalibrator::bin_of(0.05f) == 0);
        CHECK(CausalUnaryBinCalibrator::bin_of(0.4999f) == 0);
        CHECK(CausalUnaryBinCalibrator::bin_of(0.50f) == 1);
        CHECK(CausalUnaryBinCalibrator::bin_of(0.7499f) == 1);
        CHECK(CausalUnaryBinCalibrator::bin_of(0.75f) == 2);
        CHECK(CausalUnaryBinCalibrator::bin_of(0.80f) == 2);
        CHECK(CausalUnaryBinCalibrator::bin_of(0.9499f) == 2);
        CHECK(CausalUnaryBinCalibrator::bin_of(0.95f) == 3);
        CHECK(CausalUnaryBinCalibrator::bin_of(0.995f) == 3);
        CHECK(CausalUnaryBinCalibrator::bin_of(nan_v) == 2);
        CHECK(CausalUnaryBinCalibrator::bin_of(inf_v) == 2);
        CHECK(CausalUnaryBinCalibrator::bin_of(-inf_v) == 2);

        CausalUnaryBinCalibrator cal;
        for (int d = 0; d < CausalUnaryBinCalibrator::kMaxDepth; ++d) {
            CHECK(near(cal.calibrated_prob(d, 0.30f), 0.55, 1e-9));
            CHECK(near(cal.calibrated_prob(d, 0.65f), 0.65, 1e-9));
            CHECK(near(cal.calibrated_prob(d, 0.75f), 0.75, 1e-9));
            CHECK(near(cal.calibrated_prob(d, 0.85f), 0.75, 1e-9));
            CHECK(near(cal.calibrated_prob(d, 0.98f), 0.86, 1e-9));
            CHECK(near(cal.calibrated_prob(d, nan_v), 0.75, 1e-9));
        }

        // Exact right-censoring: sent=5, accepted=2 -> only depths 0, 1, 2 observed!
        const float u5[5] = {0.98f, 0.85f, 0.30f, 0.60f, 0.99f};
        cal.observe_lane(u5, /*sent=*/5, /*accepted=*/2);
        CHECK(cal.observations(0, 3) == 1);
        CHECK(cal.observations(1, 2) == 1);
        CHECK(cal.observations(2, 0) == 1);
        CHECK(cal.observations(3, 1) == 0);
        CHECK(cal.observations(4, 3) == 0);

        // evaluated_cap truncation (e.g. EOS stopped at depth 2): depth 2 NOT updated!
        cal.reset();
        cal.observe_lane(u5, /*sent=*/5, /*accepted=*/2, /*evaluated_cap=*/2);
        CHECK(cal.observations(0, 3) == 1);
        CHECK(cal.observations(1, 2) == 1);
        CHECK(cal.observations(2, 0) == 0);

        // Non-finite unary_probs[d] skipped safely.
        cal.reset();
        const float u_bad[3] = {0.98f, nan_v, 0.30f};
        cal.observe_lane(u_bad, 3, 2);
        CHECK(cal.observations(0, 3) == 1);
        CHECK(cal.observations(1, 2) == 0);
        CHECK(cal.observations(2, 0) == 1);

        // Convergence + clamp bounds [0.15, 0.96].
        cal.reset();
        const float u_lo[1] = {0.20f};
        const float u_hi[1] = {0.99f};
        for (int s = 0; s < 300; ++s) {
            cal.observe_lane(u_lo, 1, 0);  // 0% accept -> hits 0.15 floor
            cal.observe_lane(u_hi, 1, 1);  // 100% accept -> hits 0.96 ceiling
        }
        CHECK(near(cal.calibrated_prob(0, 0.20f), 0.15, 1e-6));
        CHECK(near(cal.calibrated_prob(0, 0.99f), 0.96, 1e-6));

        // Reset idempotency.
        cal.reset();
        cal.reset();
        CHECK(cal.observations(0, 0) == 0);
        CHECK(cal.observations(0, 3) == 0);
        CHECK(near(cal.calibrated_prob(0, 0.20f), 0.55, 1e-9));
        CHECK(near(cal.calibrated_prob(0, 0.99f), 0.86, 1e-9));
    }
}

// -----------------------------------------------------------------------------
// 4. Waterfilling, R64 nd_cap, and Lossless Leviathan Budget Deadlock Fix Tests
// -----------------------------------------------------------------------------
void test_waterfill_and_p1a_deadlock_fixes() {
    CausalUnaryBinCalibrator cal;

    // Empty / invalid inputs.
    {
        const auto p0 = plan_causal_waterfill_fixed_r(nullptr, 4, 16, cal);
        CHECK(p0.n_lanes == 0 && p0.total_rows == 0);
        LaneDraftInput dummy{};
        const auto p1 = plan_causal_waterfill_fixed_r(&dummy, 0, 16, cal);
        CHECK(p1.n_lanes == 0 && p1.total_rows == 0);
    }

    // Uniform 16x32k R=64 -> exact uniform (4, ..., 4).
    {
        std::array<float, 5> u_unif = {0.75f, 0.75f, 0.75f, 0.75f, 0.75f};
        std::array<LaneDraftInput, 16> lanes{};
        for (int i = 0; i < 16; ++i) {
            lanes[static_cast<size_t>(i)] = LaneDraftInput{u_unif.data(), 5, 128, 1024, 8, false};
        }
        const auto wf = plan_causal_waterfill_fixed_r(lanes.data(), 16, 64, cal, /*min_elig_win=*/2);
        CHECK(wf.n_lanes == 16);
        CHECK(wf.total_rows == 64);
        for (int i = 0; i < 16; ++i) {
            CHECK(wf.win_counts[static_cast<size_t>(i)] == 4);
        }
        // Determinism check.
        const auto wf2 = plan_causal_waterfill_fixed_r(lanes.data(), 16, 64, cal, /*min_elig_win=*/2);
        for (int i = 0; i < 16; ++i) {
            CHECK(wf2.win_counts[static_cast<size_t>(i)] == wf.win_counts[static_cast<size_t>(i)]);
        }
    }

    // Heterogeneous 16x32k R=64 (with nd=4 headroom from causal_waterfill_r64_nd_cap):
    // 8 easy lanes (0.98) + 8 hard lanes (0.35) -> reallocates to w_i in {3, 5}, sum=64, strictly higher E[tok]!
    {
        const int nd_cap = causal_waterfill_r64_nd_cap(true, true, 16, 3, 7);
        CHECK(nd_cap == 4);
        std::array<float, 4> u_easy = {0.98f, 0.98f, 0.98f, 0.98f};
        std::array<float, 4> u_hard = {0.35f, 0.35f, 0.35f, 0.35f};
        std::array<LaneDraftInput, 16> lanes{};
        for (int i = 0; i < 16; ++i) {
            const float* up = (i < 8) ? u_easy.data() : u_hard.data();
            lanes[static_cast<size_t>(i)] = LaneDraftInput{up, nd_cap, 128, 1024, 8, false};
        }
        const auto wf = plan_causal_waterfill_fixed_r(lanes.data(), 16, 64, cal, /*min_elig_win=*/2);
        CHECK(wf.total_rows == 64);
        int sum_w = 0;
        double e_wf = 0.0;
        double e_unif = 0.0;
        for (int i = 0; i < 16; ++i) {
            const int wi = wf.win_counts[static_cast<size_t>(i)];
            sum_w += wi;
            CHECK(wi >= 2 && wi <= 5);
            if (i < 8) CHECK(wi == 5);
            else CHECK(wi == 3);

            double cum = 1.0;
            e_wf += 1.0;
            e_unif += 1.0;
            for (int d = 0; d < 4; ++d) {
                cum *= cal.calibrated_prob(d, lanes[static_cast<size_t>(i)].probs[d]);
                if (d < wi - 1) e_wf += cum;
                if (d < 3) e_unif += cum;
            }
        }
        CHECK(sum_w == 64);
        CHECK(e_wf > e_unif + 3.0);
    }

    // Structural constraints: stop / avail=0 / !probs / rem_new=1 / rem_ctx=1 / max_win=1 -> forced to 1.
    {
        std::array<float, 5> u_hi = {0.98f, 0.98f, 0.98f, 0.98f, 0.98f};
        std::array<LaneDraftInput, 8> lanes = {{
            LaneDraftInput{u_hi.data(), 5, 100, 100, 8, true},   // stop -> 1
            LaneDraftInput{u_hi.data(), 0, 100, 100, 8, false},  // avail=0 -> 1
            LaneDraftInput{nullptr,     5, 100, 100, 8, false},  // !probs -> 1
            LaneDraftInput{u_hi.data(), 5,   1, 100, 8, false},  // rem_new=1 -> 1
            LaneDraftInput{u_hi.data(), 5, 100,   1, 8, false},  // rem_ctx=1 -> 1
            LaneDraftInput{u_hi.data(), 5, 100, 100, 1, false},  // max_win=1 -> 1
            LaneDraftInput{u_hi.data(), 5, 100, 100, 8, false},  // eligible -> up to 6
            LaneDraftInput{u_hi.data(), 3, 100, 100, 8, false},  // eligible -> up to 4
        }};
        const auto wf = plan_causal_waterfill_fixed_r(lanes.data(), 8, 64, cal, /*min_elig_win=*/2);
        for (int i = 0; i < 6; ++i) CHECK(wf.win_counts[static_cast<size_t>(i)] == 1);
        CHECK(wf.win_counts[6] == 6);
        CHECK(wf.win_counts[7] == 4);
        CHECK(wf.total_rows == 16);  // min(64, sum(max_w)=16)
    }

    // causal_waterfill_r64_nd_cap boundary matrix (16x32k 3->4, 2->3; budget_nd>=4, 64x4k, C=4, greedy, OFF untouched).
    CHECK(causal_waterfill_r64_nd_cap(true,  true,  16, 3, 7) == 4);
    CHECK(causal_waterfill_r64_nd_cap(true,  true,  16, 2, 7) == 3);
    CHECK(causal_waterfill_r64_nd_cap(true,  true,  16, 3, 3) == 3);  // clamped by max_d
    CHECK(causal_waterfill_r64_nd_cap(true,  true,  12, 4, 7) == 4);  // budget_nd >= 4 untouched
    CHECK(causal_waterfill_r64_nd_cap(true,  true,   8, 4, 7) == 4);  // budget_nd >= 4 untouched
    CHECK(causal_waterfill_r64_nd_cap(true,  true,   8, 3, 7) == 4);
    CHECK(causal_waterfill_r64_nd_cap(true,  true,  64, 3, 7) == 3);  // 64x4k untouched
    CHECK(causal_waterfill_r64_nd_cap(true,  true,  17, 3, 7) == 3);
    CHECK(causal_waterfill_r64_nd_cap(true,  true,   7, 3, 7) == 3);
    CHECK(causal_waterfill_r64_nd_cap(true,  true,   4, 3, 7) == 3);  // C=4 untouched
    CHECK(causal_waterfill_r64_nd_cap(true,  true,  16, 1, 7) == 1);
    CHECK(causal_waterfill_r64_nd_cap(true,  true,  16, 5, 7) == 5);
    CHECK(causal_waterfill_r64_nd_cap(false, true,  16, 3, 7) == 3);  // default OFF untouched
    CHECK(causal_waterfill_r64_nd_cap(true,  false, 16, 3, 7) == 3);  // greedy untouched

    // should_suppress_adapt_nd_for_causal_lev matrix.
    CHECK(should_suppress_adapt_nd_for_causal_lev(true,  true,  1));
    CHECK(should_suppress_adapt_nd_for_causal_lev(true,  true,  4));
    CHECK(should_suppress_adapt_nd_for_causal_lev(true,  true,  8));
    CHECK(!should_suppress_adapt_nd_for_causal_lev(true,  true,  9));
    CHECK(!should_suppress_adapt_nd_for_causal_lev(true,  true, 16));
    CHECK(!should_suppress_adapt_nd_for_causal_lev(true,  true,  0));
    CHECK(!should_suppress_adapt_nd_for_causal_lev(false, true,  4));
    CHECK(!should_suppress_adapt_nd_for_causal_lev(true,  false, 4));

    // should_exclude_cold_draft_spike matrix.
    {
        const double nan_d = std::numeric_limits<double>::quiet_NaN();
        CHECK(should_exclude_cold_draft_spike(139.0, 6.0));
        CHECK(should_exclude_cold_draft_spike(18.01, 6.0));
        CHECK(!should_exclude_cold_draft_spike(18.0, 6.0));
        CHECK(!should_exclude_cold_draft_spike(10.0, 6.0));
        CHECK(!should_exclude_cold_draft_spike(139.0, 0.0));
        CHECK(!should_exclude_cold_draft_spike(139.0, -1.0));
        CHECK(!should_exclude_cold_draft_spike(nan_d, 6.0));
        CHECK(!should_exclude_cold_draft_spike(139.0, nan_d));
    }

    // ConcaveStepCostModel clamp_draft_spike=false (default byte-identical) vs true,
    // plus upward alt-probe deadlock escape (R=16 -> R=24/32)!
    {
        ConcaveStepCostModel cost(128, 8, 64, 64);
        MultiLaneDepthCalibrator cal_m;
        BatchBudgetAllocator alloc;

        // Observe steady-state R=16 (verify=20ms, draft=6ms) -> Stage 1 (fresh_distinct==1).
        cost.observe_step(16, 20.0, 6.0, false);
        CHECK(cost.fresh_distinct_count() == 1);
        CHECK(near(cost.draft_ms(), 6.0, 1e-6));

        // Cold 139 ms draft spike: default clamp=false passes raw 139ms; clamp=true caps to 1.5*6 = 9ms.
        const double pred16 = cost.predict_ms(16);
        CHECK(near(cost.total_ms(16, 139.0), pred16 + 139.0, 1e-6));
        CHECK(near(cost.total_ms(16, 139.0, /*clamp_draft_spike=*/false), pred16 + 139.0, 1e-6));
        CHECK(near(cost.total_ms(16, 139.0, /*clamp_draft_spike=*/true), pred16 + 9.0, 1e-6));

        // Exclude cold spike from observe_step via should_exclude_cold_draft_spike -> draft EMA stays 6.0ms!
        const bool ex = should_exclude_cold_draft_spike(139.0, cost.draft_ms());
        CHECK(ex);
        cost.observe_step(16, 20.0, 139.0, ex);
        CHECK(near(cost.draft_ms(), 6.0, 1e-6));

        // Simulate C=4 stochastic Leviathan lanes (calibrated 0.55 acceptance) stuck at R=16 in Stage 1:
        std::array<float, 7> p_lane = {0.55f, 0.55f, 0.55f, 0.55f, 0.55f, 0.55f, 0.55f};
        std::array<LaneDraftInput, 4> lanes{};
        for (int i = 0; i < 4; ++i) {
            lanes[static_cast<size_t>(i)] = LaneDraftInput{p_lane.data(), 7, 128, 1024, 8, false};
        }

        // Without upward probe_force_max: probing eff_r_cap=24 stays deadlocked at R=16!
        const BudgetPlan stuck = alloc.allocate(
            lanes.data(), 4, /*r_cap=*/24, cost, cal_m,
            /*force_max=*/false, /*draft_ms_override=*/6.0,
            /*snap_shapes=*/true, /*waterfill_buckets=*/true,
            /*probe_force_max=*/false, /*clamp_draft_spike=*/true);
        CHECK(stuck.total_rows == 16);

        // With upward probe_force_max=true: probes R=24!
        const BudgetPlan probe = alloc.allocate(
            lanes.data(), 4, /*r_cap=*/24, cost, cal_m,
            /*force_max=*/false, /*draft_ms_override=*/6.0,
            /*snap_shapes=*/true, /*waterfill_buckets=*/true,
            /*probe_force_max=*/true, /*clamp_draft_spike=*/true);
        CHECK(probe.total_rows == 24);

        // Observe flat Apple10 latency at R=24 (20.5 ms vs 20.0 ms at R=16) -> fits Stage 2!
        cost.observe_step(24, 20.5, 6.0, false);
        CHECK(cost.has_fitted());
        CHECK(cost.fresh_distinct_count() == 2);

        // Normal allocation (probe_force_max=false) now escapes R=16 to R >= 24!
        const BudgetPlan escaped = alloc.allocate(
            lanes.data(), 4, /*r_cap=*/32, cost, cal_m,
            /*force_max=*/false, /*draft_ms_override=*/6.0,
            /*snap_shapes=*/true, /*waterfill_buckets=*/true,
            /*probe_force_max=*/false, /*clamp_draft_spike=*/true);
        CHECK(escaped.total_rows >= 24);
    }
}

// -----------------------------------------------------------------------------
// 5. hw_topo.hpp Tier Defaults, Env Tri-State Resolution & DrawContext Clear
// -----------------------------------------------------------------------------
void test_hw_topo_defaults_and_draw_ctx() {
    // MetalTierDefaults baseline default MUST be strictly false.
    const MetalTierDefaults d_base{};
    CHECK(!d_base.batch_lev_causal_wf);

    // Exhaustive parse_batch_budget_waterfill_env checks.
    CHECK(parse_batch_budget_waterfill_env(nullptr) == -1);
    CHECK(parse_batch_budget_waterfill_env("") == -1);
    CHECK(parse_batch_budget_waterfill_env("   \t\r\n") == -1);
    CHECK(parse_batch_budget_waterfill_env("auto") == -1);
    CHECK(parse_batch_budget_waterfill_env("AUTO") == -1);
    CHECK(parse_batch_budget_waterfill_env(" auto ") == -1);
    CHECK(parse_batch_budget_waterfill_env("0") == 0);
    CHECK(parse_batch_budget_waterfill_env("off") == 0);
    CHECK(parse_batch_budget_waterfill_env("OFF") == 0);
    CHECK(parse_batch_budget_waterfill_env("false") == 0);
    CHECK(parse_batch_budget_waterfill_env("no") == 0);
    CHECK(parse_batch_budget_waterfill_env(" 0 ") == 0);
    CHECK(parse_batch_budget_waterfill_env("1") == 1);
    CHECK(parse_batch_budget_waterfill_env("on") == 1);
    CHECK(parse_batch_budget_waterfill_env("ON") == 1);
    CHECK(parse_batch_budget_waterfill_env("true") == 1);
    CHECK(parse_batch_budget_waterfill_env("yes") == 1);
    CHECK(parse_batch_budget_waterfill_env(" yes ") == 1);
    CHECK(parse_batch_budget_waterfill_env("2") == 2);
    CHECK(parse_batch_budget_waterfill_env("causal") == 2);
    CHECK(parse_batch_budget_waterfill_env("CAUSAL") == 2);
    CHECK(parse_batch_budget_waterfill_env(" causal ") == 2);
    CHECK(parse_batch_budget_waterfill_env("leviathan") == 2);
    CHECK(parse_batch_budget_waterfill_env("Leviathan") == 2);
    CHECK(parse_batch_budget_waterfill_env("lev") == 2);
    CHECK(parse_batch_budget_waterfill_env(" LEV ") == 2);
    CHECK(parse_batch_budget_waterfill_env("3") == -1);
    CHECK(parse_batch_budget_waterfill_env("invalid") == -1);
    CHECK(parse_batch_budget_waterfill_env("1 2") == -1);
    CHECK(parse_batch_budget_waterfill_env("causal 1") == -1);
    CHECK(parse_batch_budget_waterfill_env("very_long_invalid_token") == -1);

    // Exhaustive resolve_batch_budget_waterfill_modes matrix across Metal tiers, AUTOTUNE=0, and non-Metal.
    auto check_wf = [](const char* raw, bool tier_wf, bool tier_causal,
                       bool want_wf, bool want_causal) {
        const int env_m = parse_batch_budget_waterfill_env(raw);
        const BatchBudgetWaterfillModes m =
            resolve_batch_budget_waterfill_modes(env_m, tier_wf, tier_causal);
        CHECK(m.waterfill == want_wf);
        CHECK(m.causal_leviathan == want_causal);
    };

    // Metal apple10-64g+ / apple10-ultra-96g+ defaults: tier_wf=true, tier_causal=false.
    check_wf(nullptr,     true,  false, true,  false);
    check_wf("",          true,  false, true,  false);
    check_wf("auto",      true,  false, true,  false);
    check_wf("invalid",   true,  false, true,  false);
    check_wf("0",         true,  false, false, false);
    check_wf("off",       true,  false, false, false);
    check_wf("1",         true,  false, true,  false);  // =1 MUST NOT trigger causal
    check_wf("on",        true,  false, true,  false);
    check_wf("2",         true,  false, true,  true);   // =2 enables both
    check_wf("causal",    true,  false, true,  true);
    check_wf("CAUSAL",    true,  false, true,  true);
    check_wf(" causal ",  true,  false, true,  true);
    check_wf("leviathan", true,  false, true,  true);
    check_wf("lev",       true,  false, true,  true);

    // Metal apple9-m4-16g default, STRATA_METAL_AUTOTUNE=0 (d_base), and non-Metal: tier_wf=false, tier_causal=false.
    CHECK(!d_base.batch_budget_waterfill);
    CHECK(!d_base.batch_lev_causal_wf);
    check_wf(nullptr,     d_base.batch_budget_waterfill, d_base.batch_lev_causal_wf, false, false);
    check_wf("auto",      d_base.batch_budget_waterfill, d_base.batch_lev_causal_wf, false, false);
    check_wf("0",         d_base.batch_budget_waterfill, d_base.batch_lev_causal_wf, false, false);
    check_wf("1",         d_base.batch_budget_waterfill, d_base.batch_lev_causal_wf, true,  false);
    check_wf("2",         d_base.batch_budget_waterfill, d_base.batch_lev_causal_wf, true,  true);
    check_wf("causal",    d_base.batch_budget_waterfill, d_base.batch_lev_causal_wf, true,  true);

    // Explicit non-Metal path (tier_wf=false, tier_causal=false).
    check_wf(nullptr,     false, false, false, false);
    check_wf("auto",      false, false, false, false);
    check_wf("0",         false, false, false, false);
    check_wf("1",         false, false, true,  false);
    check_wf("2",         false, false, true,  true);
    check_wf("causal",    false, false, true,  true);

    // Hypothetical tier with causal default ON still respects =0 rollback and =1 standard-only override.
    check_wf(nullptr,     true,  true,  true,  true);
    check_wf("0",         true,  true,  false, false);
    check_wf("1",         true,  true,  true,  false);
    check_wf("2",         true,  true,  true,  true);

    // Synthetic MetalHwTopo tier classification sanity check.
    constexpr uint64_t GiB = uint64_t(1) << 30;
    auto make_topo = [](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * GiB;
        return t;
    };
    CHECK(is_apple10_ultra_96g_tier(make_topo(true, false, 17, 64, 256)));
    CHECK(is_apple10_pro_64g_tier(make_topo(true, false, 17, 20, 64)));
    CHECK(is_apple9_m4_tier(make_topo(false, false, 16, 10, 16)));
    CHECK(is_apple10_m5_16g_tier(make_topo(true, false, 17, 8, 16)));
    const MetalHwTopo a11 = make_topo(true, true, 18, 64, 256);
    CHECK(!is_apple10_ultra_96g_tier(a11));
    CHECK(!is_apple10_pro_64g_tier(a11));

    // BatchDFlash2DrawContext default state & clear() hygiene.
    BatchDFlash2DrawContext ctx{};
    CHECK(!ctx.active);
    CHECK(!ctx.capture_unary);
    CHECK(!ctx.valid);
    CHECK(!ctx.unary_valid);
    CHECK(!ctx.unary_failed);
    ctx.active = true;
    ctx.capture_unary = true;
    ctx.n_reqs = 4;
    ctx.stride_d = 7;
    ctx.valid = true;
    ctx.unary_valid = true;
    ctx.unary_failed = true;
    ctx.unary_max[0] = 0.91f;
    ctx.unary_max[27] = 0.42f;
    ctx.clear();
    CHECK(!ctx.active);
    CHECK(!ctx.capture_unary);
    CHECK(!ctx.valid);
    CHECK(!ctx.unary_valid);
    CHECK(!ctx.unary_failed);
    CHECK(ctx.unary_max[0] == 0.0f);
    CHECK(ctx.unary_max[27] == 0.0f);

    // Also verify clear() zeroes unary_max when only unary_failed was set.
    ctx.n_reqs = 2;
    ctx.stride_d = 7;
    ctx.unary_failed = true;
    ctx.unary_max[13] = 0.77f;
    ctx.clear();
    CHECK(!ctx.unary_failed);
    CHECK(!ctx.unary_valid);
    CHECK(ctx.unary_max[13] == 0.0f);
}

// -----------------------------------------------------------------------------
// 6. Reviewer Regression Tests (R<32 ICB Symmetry, Spike Filter Livelock Freedom,
//    Mixed Greedy+Stochastic Waterfill, 0.75 Bin Alignment & Gating Alignment)
// -----------------------------------------------------------------------------
void test_reviewer_regressions() {
    // 6.1 R < 32 (C=4 R=31, n_act=7 R=24 & R=31): symmetric averaged causal probs fed to
    // BatchBudgetAllocator::allocate() MUST emit strictly 1 canonical tuple across wildly
    // varying per-lane unary distributions (zero Metal 16-entry ICB LRU cache thrashing).
    {
        CausalUnaryBinCalibrator ucal;
        const MultiLaneDepthCalibrator kNeutralCal;
        BatchBudgetAllocator alloc;
        ConcaveStepCostModel flat_cost(128, 8, 64, 64);
        flat_cost.observe_step(16, 20.0, 6.0, false);
        flat_cost.observe_step(31, 20.2, 6.0, false);

        auto check_single_canonical_shape = [&](int B, int r_cap, const std::vector<int>& want) {
            std::set<std::vector<int>> shapes;
            std::set<std::vector<int>> raw_hetero_shapes;
            for (int step = 0; step < 12; ++step) {
                std::array<std::array<float, 7>, 8> raw_u{};
                std::array<std::array<float, 7>, 8> cal_u{};
                std::array<LaneDraftInput, 8> raw_lanes{};
                std::array<LaneDraftInput, 8> hetero_lanes{};
                for (int i = 0; i < B; ++i) {
                    // Rotate high/low confidence across lanes every step!
                    const bool hi = ((i + step) % 2 == 0);
                    const float u = hi ? 0.98f : 0.30f;
                    raw_u[static_cast<size_t>(i)].fill(u);
                    for (int d = 0; d < 7; ++d) {
                        cal_u[static_cast<size_t>(i)][static_cast<size_t>(d)] =
                            static_cast<float>(ucal.calibrated_prob(d, u));
                    }
                    raw_lanes[static_cast<size_t>(i)] =
                        LaneDraftInput{raw_u[static_cast<size_t>(i)].data(), 7, 128, 1024, 8, false};
                    hetero_lanes[static_cast<size_t>(i)] =
                        LaneDraftInput{cal_u[static_cast<size_t>(i)].data(), 7, 128, 1024, 8, false};
                }

                std::array<float, 16> sym_p{};
                compute_symmetric_causal_probs(raw_lanes.data(), B, ucal, sym_p);
                // Verify symmetric prob reflects true arithmetic mean of calibrated bins (0.55 & 0.86).
                CHECK(sym_p[0] > 0.65f && sym_p[0] < 0.78f);

                std::array<LaneDraftInput, 8> sym_lanes{};
                for (int i = 0; i < B; ++i) {
                    sym_lanes[static_cast<size_t>(i)] =
                        LaneDraftInput{sym_p.data(), 7, 128, 1024, 8, false};
                }
                const BudgetPlan plan = alloc.allocate(
                    sym_lanes.data(), B, r_cap, flat_cost, kNeutralCal,
                    /*force_max=*/false, /*draft_ms_override=*/6.0,
                    /*snap_shapes=*/true, /*waterfill_buckets=*/true,
                    /*probe_force_max=*/false, /*clamp_draft_spike=*/true);
                CHECK(plan.total_rows == r_cap);
                std::vector<int> tuple(plan.win_counts.begin(), plan.win_counts.begin() + B);
                shapes.insert(tuple);

                const BudgetPlan hplan = alloc.allocate(
                    hetero_lanes.data(), B, r_cap, flat_cost, kNeutralCal,
                    /*force_max=*/false, /*draft_ms_override=*/6.0,
                    /*snap_shapes=*/true, /*waterfill_buckets=*/true,
                    /*probe_force_max=*/false, /*clamp_draft_spike=*/true);
                std::vector<int> htuple(hplan.win_counts.begin(), hplan.win_counts.begin() + B);
                raw_hetero_shapes.insert(htuple);
            }
            CHECK(shapes.size() == 1u);
            CHECK(*shapes.begin() == want);
            // Confirm raw heterogeneous probs would indeed have thrashed (> 1 distinct tuple).
            CHECK(raw_hetero_shapes.size() > 1u);
        };

        check_single_canonical_shape(4, 31, {8, 8, 8, 7});
        check_single_canonical_shape(7, 24, {4, 4, 4, 3, 3, 3, 3});
        check_single_canonical_shape(7, 31, {5, 5, 5, 4, 4, 4, 4});
    }

    // 6.2 filter_cold_draft_spike: drops 1-2 transient spikes while STILL observing verify_ms and
    // advancing round_, then on step 3 of a sustained >3x shift absorbs the new draft_ms cleanly
    // so ConcaveStepCostModel::draft_ms() converges with ZERO livelock!
    {
        ConcaveStepCostModel cost(128, 8, 64, 64);
        int streak = 0;

        // Establish steady baseline: verify=20ms, draft=6ms.
        for (int s = 0; s < 5; ++s) {
            const double d = filter_cold_draft_spike(6.0, cost.draft_ms(), streak);
            CHECK(near(d, 6.0, 1e-9));
            CHECK(streak == 0);
            cost.observe_step(16, 20.0, d, false);
        }
        const uint64_t r_before = cost.round();
        CHECK(near(cost.draft_ms(), 6.0, 1e-6));

        // 1 transient spike (139 ms): draft_ms omitted (-1.0), verify_ms STILL observed, round_ advances!
        {
            const double d1 = filter_cold_draft_spike(139.0, cost.draft_ms(), streak);
            CHECK(d1 < 0.0);
            CHECK(streak == 1);
            cost.observe_step(24, 21.0, d1, false);
            CHECK(cost.round() == r_before + 1);
            CHECK(cost.fresh_distinct_count() == 2);  // verify_ms at R=24 was NOT lost!
            CHECK(near(cost.draft_ms(), 6.0, 1e-6));  // draft EMA protected from 139ms spike!
        }

        // Back to normal resets streak.
        {
            const double dn = filter_cold_draft_spike(6.0, cost.draft_ms(), streak);
            CHECK(near(dn, 6.0, 1e-9));
            CHECK(streak == 0);
            cost.observe_step(24, 21.0, dn, false);
        }

        // Sustained >3x regime shift (draft jumps 6ms -> 24ms, e.g. n_elig jump or thermal shift):
        // Steps 1 & 2 return -1.0 (verify still recorded); step 3 passes 24ms through; model converges!
        const double s1 = filter_cold_draft_spike(24.0, cost.draft_ms(), streak);
        CHECK(s1 < 0.0 && streak == 1);
        cost.observe_step(24, 21.0, s1, false);

        const double s2 = filter_cold_draft_spike(24.0, cost.draft_ms(), streak);
        CHECK(s2 < 0.0 && streak == 2);
        cost.observe_step(24, 21.0, s2, false);

        const double s3 = filter_cold_draft_spike(24.0, cost.draft_ms(), streak);
        CHECK(near(s3, 24.0, 1e-9) && streak == 0);
        const double ema_pre = cost.draft_ms();
        cost.observe_step(24, 21.0, s3, false);
        CHECK(cost.draft_ms() > ema_pre + 0.5);

        // Over subsequent steady steps at 24ms, draft_ms() smoothly converges near 24ms (zero livelock).
        for (int k = 0; k < 60; ++k) {
            const double dk = filter_cold_draft_spike(24.0, cost.draft_ms(), streak);
            cost.observe_step(24, 21.0, dk, false);
        }
        CHECK(cost.draft_ms() > 22.0 && cost.draft_ms() <= 24.01);
    }

    // 6.3 Mixed greedy (0.98) + stochastic (0.55) 16-lane R=64 waterfill via
    // plan_causal_waterfill_fixed_r_calibrated: greedy high-confidence lanes MUST NOT be starved!
    {
        std::array<float, 5> p_greedy_hi = {0.98f, 0.98f, 0.98f, 0.98f, 0.98f};
        std::array<float, 5> p_stoch_lo = {0.55f, 0.55f, 0.55f, 0.55f, 0.55f};
        std::array<LaneDraftInput, 16> lanes{};
        for (int i = 0; i < 16; ++i) {
            const float* pp = (i < 8) ? p_greedy_hi.data() : p_stoch_lo.data();
            lanes[static_cast<size_t>(i)] = LaneDraftInput{pp, 5, 128, 1024, 8, false};
        }
        const auto wf = plan_causal_waterfill_fixed_r_calibrated(
            lanes.data(), 16, /*target_r=*/64, /*min_elig_win=*/2);
        CHECK(wf.total_rows == 64);
        for (int i = 0; i < 8; ++i) CHECK(wf.win_counts[static_cast<size_t>(i)] == 6);
        for (int i = 8; i < 16; ++i) CHECK(wf.win_counts[static_cast<size_t>(i)] == 2);
    }

    // 6.4 Pre-draft gating alignment: causal_waterfill_r64_nd_cap stays strictly at budget_nd (3)
    // whenever upstream gate is false (adapt_budget_on=0, dcut_force_max=true, or n_act=20 > 16).
    {
        const auto gated_nd = [](bool wf_on, bool adapt_on, bool dcut_en, bool lev_dcut,
                                 bool force_max, int n_act, bool any_stoch, int n_elig,
                                 int budget_nd, int max_d) {
            const bool step_en = wf_on && adapt_on && dcut_en && !lev_dcut;
            return causal_waterfill_r64_nd_cap(
                step_en && !force_max && n_act >= 8 && n_act <= 16,
                any_stoch, n_elig, budget_nd, max_d);
        };
        CHECK(gated_nd(true, true,  true, false, false, 16, true, 16, 3, 7) == 4);  // 16x32k active (3 -> 4)
        CHECK(gated_nd(true, false, true, false, false, 16, true, 16, 3, 7) == 3);  // adapt_budget_on=0
        CHECK(gated_nd(true, true,  true, false, true,  16, true, 16, 3, 7) == 3);  // dcut_force_max
        CHECK(gated_nd(true, true,  true, false, false, 20, true, 16, 3, 7) == 3);  // n_act=20 > 16
        CHECK(gated_nd(true, true,  true, true,  false, 16, true, 16, 3, 7) == 3);  // leviathan_dcut=1
    }
}

}  // namespace

int main() {
    test_exact_rational_tvd_zero_and_negative_control();
    test_monte_carlo_chi2_gof();
    test_unary_max_prob_and_calibrator();
    test_waterfill_and_p1a_deadlock_fixes();
    test_hw_topo_defaults_and_draw_ctx();
    test_reviewer_regressions();

    if (g_fail != 0) {
        std::fprintf(stderr, "poly_causal_waterfill_test: %d FAILED (%d passed)\n", g_fail, g_pass);
        return 1;
    }
    std::printf("poly_causal_waterfill_test: OK (%d checks passed)\n", g_pass);
    return 0;
}
