// src/poly/guesses_test.cpp - Guesses on a machine whose times are set: the block goes on guessing after a slow
// stretch, a stalled round and a stalled ask, comes back when windows begin to pay, and costs little where they
// do not.
//
//   g++ -std=c++20 -Iinclude src/poly/guesses_test.cpp src/spec/draft_policy.cpp -o guesses_test && ./guesses_test
#include "guesses.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <random>

using strata::poly::Guesses;
using strata::poly::df2_conf_cap;
using strata::poly::is_stream_warmup_round;
using strata::poly::kStreamWarmupMaxRounds;
using strata::poly::parse_df2_conf_cut_env;
using strata::poly::parse_stream_warmup_rounds_env;
using strata::poly::resolve_df2_conf_cut_auto;
using strata::poly::resolve_step_windows_df2_conf_cut;
using strata::spec::DraftPolicy;

namespace {

int checks = 0;
void check(bool ok, const char* what, double got) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s (%.3f)\n", what, got);
        std::exit(1);
    }
}

// A token alone takes `one` ms, a token more in a window `step` of that, and asking the block `ask`: a block that
// is a model of its own, as Gemma 4's, takes about this much of a token.  A round's time is multiplied by
// slow(round), an ask's by slow_ask(round).
struct Machine {
    double one = 18.0, step = 0.33, ask = 5.0;
    std::function<double(long long)> slow = [](long long) { return 1.0; };
    std::function<double(long long)> slow_ask = [](long long) { return 1.0; };
};

struct Sum {
    long long rounds = 0, windows = 0, tokens = 0;
    double ms = 0.0;
    double share() const { return double(windows) / double(rounds); }   // of the rounds, those with a guess in
    double rate() const { return 1000.0 * double(tokens) / ms; }        // tokens a second
};

// Rounds as Session::generate() makes them, without repeats.  More than half of the block's guesses are nearly
// sure, some are likely and a few are not, and a guess is right as often as the block says.
template<class G>
struct Play {
    G g;
    DraftPolicy policy{4};
    std::mt19937 rng{20261010};
    long long round = 0;

    Sum rounds(const Machine& m, long long n) {
        Sum s;
        std::uniform_real_distribution<double> u(0.0, 1.0);
        for (long long i = 0; i < n; ++i, ++round) {
            const bool ask = g.begin(true, policy);
            bool right[3] = {};
            double asking = 0.0;
            int n_d = 0;
            if (ask)
                for (; n_d < 3 && g.wants(n_d); ++n_d) {
                    const double kind = u(rng);
                    const double p = kind < 0.55 ? 0.85 + 0.14 * u(rng) : kind < 0.85 ? 0.5 + 0.35 * u(rng) : 0.05 + 0.45 * u(rng);
                    const double took = m.ask * m.slow_ask(round);
                    asking += took;
                    right[n_d] = u(rng) < p;
                    if (!g.takes(n_d, p, took)) break;
                }
            const int t = 1 + n_d;
            int ok = 0;
            while (ok < n_d && right[ok]) ++ok;
            const double ms = m.one * (1.0 + m.step * (t - 1)) * m.slow(round) + asking;
            policy.observe(false, t, ok, 0, g.end(t, 1 + ok, ms, false));
            ++s.rounds, s.windows += t > 1, s.tokens += 1 + ok, s.ms += ms;
        }
        return s;
    }
};

// What each case measures, for any rule with Guesses' four calls.
struct Cases {
    double steady = 0, steady_rate = 0;   // the share of rounds with a guess on the machine as it is, and tokens/s
    double after_stretch = 0;             // that share after 30 rounds that took 20 times as long
    double after_round = 0;               // after one round that took 30 times as long
    double after_ask = 0;                 // after one ask that took 100 times as long
    double after_cold = 0;                // after 400 rounds in which a token more cost nearly a token
    double dear_rate = 0;                 // tokens/s where a token more always costs nearly a token
};

template<class G>
Cases cases() {
    Cases c;
    const Machine plain;
    {
        Play<G> p;
        p.rounds(plain, 300);
        const Sum s = p.rounds(plain, 2000);
        c.steady = s.share(), c.steady_rate = s.rate();
    }
    {
        Play<G> p;
        Machine m;
        m.slow = [](long long r) { return r >= 300 && r < 330 ? 20.0 : 1.0; };
        p.rounds(m, 300 + 30 + 100);
        c.after_stretch = p.rounds(m, 300).share();
    }
    {
        Play<G> p;
        Machine m;
        m.slow = [](long long r) { return r == 300 ? 30.0 : 1.0; };
        p.rounds(m, 301);
        c.after_round = p.rounds(m, 300).share();
    }
    {
        Play<G> p;
        Machine m;
        m.slow_ask = [](long long r) { return r == 300 ? 100.0 : 1.0; };
        p.rounds(m, 301);
        c.after_ask = p.rounds(m, 300).share();
    }
    {
        Play<G> p;
        Machine dear;
        dear.step = 0.97;
        p.rounds(dear, 400);
        p.rounds(plain, 150);
        c.after_cold = p.rounds(plain, 300).share();
    }
    {
        Play<G> p;
        Machine dear;
        dear.step = 0.97;
        p.rounds(dear, 300);
        c.dear_rate = p.rounds(dear, 4000).rate();
    }
    return c;
}

}  // namespace

#ifndef GUESSES_TEST_NO_MAIN
int main() {
    const Cases c = cases<Guesses>();
    const double alone = 1000.0 / Machine().one;   // tokens a second without a guess
    check(c.steady > 0.8, "on a machine as it is, most rounds have a guess", c.steady);
    check(c.steady_rate > 1.05 * alone, "and the answer is written faster for them", c.steady_rate / alone);
    check(c.after_stretch > 0.9 * c.steady, "the guesses come back after a slow stretch", c.after_stretch);
    check(c.after_round > 0.9 * c.steady, "one stalled round does not stop them", c.after_round);
    check(c.after_ask > 0.9 * c.steady, "nor does one stalled ask", c.after_ask);
    check(c.after_cold > 0.9 * c.steady, "they begin when windows begin to pay", c.after_cold);
    check(c.dear_rate > 0.97 * alone, "where a window does not pay, looking again costs under 3%", c.dear_rate / alone);

    // AngelSpec D-cut: fast full-VRAM GPU (step = 0.05) should keep deeper windows; slow verify (step = 0.45) with
    // overconfident tail probabilities should truncate and beat naive full-block verify.
    {
        std::mt19937 rng{4242};
        std::uniform_real_distribution<double> u(0.0, 1.0);
        // Overconfident top-16 probabilities (reported ~0.85 while true acceptance decays by slot)
        const double true_p[7] = {0.82, 0.72, 0.60, 0.45, 0.30, 0.20, 0.15};
        const float rep_p[7] = {0.92f, 0.88f, 0.85f, 0.80f, 0.75f, 0.70f, 0.65f};
        auto run_sim = [&](double step, bool use_dcut) {
            Guesses g;
            DraftPolicy pol{8};
            double tot_ms = 0.0;
            long long tot_tok = 0, tot_k = 0;
            const int rounds = 600;
            for (int r = 0; r < rounds; ++r) {
                g.begin(true, pol, true);
                const int k = use_dcut ? g.choose_block(rep_p, 7, 1.5) : 7;
                int ok = 0;
                while (ok < k && u(rng) < true_p[ok]) ++ok;
                const double vms = 10.0 * (1.0 + step * double(k));
                const double ms = vms + 1.5;
                if (use_dcut) g.observe_block(k, ok);
                g.end(1 + k, 1 + ok, ms, false);
                if (r >= 100) {
                    tot_ms += ms;
                    tot_tok += 1 + ok;
                    tot_k += k;
                }
            }
            return std::pair<double, double>{1000.0 * double(tot_tok) / tot_ms, double(tot_k) / 500.0};
        };
        const auto [fast_rate, fast_k] = run_sim(0.05, true);
        const auto [fast_full, _f] = run_sim(0.05, false);
        const auto [slow_dcut, slow_k] = run_sim(0.45, true);
        const auto [slow_full, _s] = run_sim(0.45, false);
        check(fast_k > slow_k + 1.0, "D-cut keeps deeper windows on fast GPU than slow verify", fast_k - slow_k);
        check(slow_dcut > slow_full * 1.10, "D-cut beats naive full-block when verify is expensive", slow_dcut / slow_full);
        check(fast_rate >= fast_full * 0.99 && fast_rate > 205.0,
              "D-cut matches or beats full-block on fast full-VRAM GPU", fast_rate / fast_full);
    }
    // Cold-expert swap warm-up protection (Magnitude 60f1ffe3e): warmup=true rounds must not pollute ms_[t],
    // ask_ms_, or trip Gate::pays even under severe transient SSD/RAM-to-VRAM swap latency spikes.
    {
        Guesses g;
        DraftPolicy pol{8};
        const float p[4] = {0.9f, 0.85f, 0.8f, 0.75f};
        for (int r = 0; r < 30; ++r) {
            const bool ask = g.begin(true, pol, true);
            if (ask) {
                (void) g.choose_block(p, 4, 1.5);
                g.end(5, 4, 14.0, false, false, false);
            } else {
                g.end(1, 1, 10.0, false, false, false);
            }
        }
        const double est_before = g.estimate_window_ms(5);
        const int seen1_before = g.gate.seen[1];
        const double ms1_before = g.gate.ms[1];
        check(g.gate.pays, "steady-state drafting pays before cold-swap burst", est_before);
        for (int w = 0; w < 20; ++w) {
            (void) g.begin(true, pol, true);
            (void) g.choose_block(p, 4, 40.0);
            const double counted = g.end(5, 1, 500.0, false, false, /*warmup=*/true);
            check(counted == 0.0, "cold-swap warmup round returns 0.0 counted ms", counted);
        }
        check(g.gate.pays, "cold-swap warmup burst does not falsely trip DraftGate", g.gate.ms[1]);
        check(g.gate.seen[1] == seen1_before && g.gate.ms[1] == ms1_before,
              "cold-swap warmup burst leaves Gate counters and EMA untouched", g.gate.ms[1] - ms1_before);
        check(std::fabs(g.estimate_window_ms(5) - est_before) < 1e-6,
              "cold-swap warmup burst leaves verify/ask latency estimates untouched",
              g.estimate_window_ms(5) - est_before);
    }

    // DFlash2 cumulative confidence cutoff helpers (df2_conf_cap, resolve_df2_conf_cut_auto, parse_df2_conf_cut_env).
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        const float p4[4] = {0.95f, 0.85f, 0.70f, 0.55f};
        check(df2_conf_cap(p4, 4, 0.0f) == 4, "df2_conf_cap: 0.0f returns n", df2_conf_cap(p4, 4, 0.0f));
        check(df2_conf_cap(p4, 4, -0.5f) == 4, "df2_conf_cap: negative cutoff returns n", df2_conf_cap(p4, 4, -0.5f));
        check(df2_conf_cap(p4, 4, qnan) == 4, "df2_conf_cap: NaN cutoff returns n", df2_conf_cap(p4, 4, qnan));
        check(df2_conf_cap(p4, 4, inf) == 4, "df2_conf_cap: +Inf cutoff returns n", df2_conf_cap(p4, 4, inf));
        // Cumulative products: 0.95, 0.8075, 0.56525, 0.3108875
        check(df2_conf_cap(p4, 4, 0.50f) == 3, "df2_conf_cap: [0.95,0.85,0.70,0.55] @ 0.50 -> 3",
              df2_conf_cap(p4, 4, 0.50f));
        check(df2_conf_cap(p4, 4, 0.80f) == 2, "df2_conf_cap: [0.95,0.85,0.70,0.55] @ 0.80 -> 2",
              df2_conf_cap(p4, 4, 0.80f));
        check(df2_conf_cap(p4, 4, 0.96f) == 0, "df2_conf_cap: [0.95,0.85,0.70,0.55] @ 0.96 -> 0",
              df2_conf_cap(p4, 4, 0.96f));
        const float p_exact[3] = {1.0f, 1.0f, 0.99f};
        check(df2_conf_cap(p_exact, 3, 1.0f) == 2, "df2_conf_cap: exact 1.0 cutoff keeps 1.0 prefix",
              df2_conf_cap(p_exact, 3, 1.0f));

        // Hostile inputs: nullptr, n<=0, NaN, -Inf, +Inf, negative, zero, >1.0 clamping
        check(df2_conf_cap(nullptr, 4, 0.50f) == 0, "df2_conf_cap: nullptr returns 0",
              df2_conf_cap(nullptr, 4, 0.50f));
        check(df2_conf_cap(p4, 0, 0.50f) == 0, "df2_conf_cap: n=0 returns 0", df2_conf_cap(p4, 0, 0.50f));
        check(df2_conf_cap(p4, -3, 0.50f) == 0, "df2_conf_cap: n<0 returns 0", df2_conf_cap(p4, -3, 0.50f));
        const float p_nan[3] = {0.95f, qnan, 0.95f};
        const float p_ninf[3] = {0.95f, -inf, 0.95f};
        const float p_pinf[3] = {0.95f, inf, 0.95f};
        const float p_neg[3] = {0.95f, -0.5f, 0.95f};
        const float p_zero[3] = {0.95f, 0.0f, 0.95f};
        const float p_over[3] = {1.5f, 0.60f, 0.60f};   // clamped: 1.0, 0.60, 0.36
        check(df2_conf_cap(p_nan, 3, 0.50f) == 1, "df2_conf_cap: breaks on NaN probability",
              df2_conf_cap(p_nan, 3, 0.50f));
        check(df2_conf_cap(p_ninf, 3, 0.50f) == 1, "df2_conf_cap: breaks on -Inf probability",
              df2_conf_cap(p_ninf, 3, 0.50f));
        check(df2_conf_cap(p_pinf, 3, 0.50f) == 1, "df2_conf_cap: breaks on +Inf probability",
              df2_conf_cap(p_pinf, 3, 0.50f));
        check(df2_conf_cap(p_neg, 3, 0.50f) == 1, "df2_conf_cap: breaks on negative probability",
              df2_conf_cap(p_neg, 3, 0.50f));
        check(df2_conf_cap(p_zero, 3, 0.50f) == 1, "df2_conf_cap: breaks on zero probability",
              df2_conf_cap(p_zero, 3, 0.50f));
        check(df2_conf_cap(p_over, 3, 0.50f) == 2, "df2_conf_cap: clamps p>1.0 to 1.0",
              df2_conf_cap(p_over, 3, 0.50f));

        // Hardware-tier auto thresholds
        check(std::fabs(resolve_df2_conf_cut_auto(10, false) - 0.55f) < 1e-6f,
              "resolve_df2_conf_cut_auto: !all_cached (10 cores) -> 0.55",
              resolve_df2_conf_cut_auto(10, false));
        check(std::fabs(resolve_df2_conf_cut_auto(64, false) - 0.55f) < 1e-6f,
              "resolve_df2_conf_cut_auto: !all_cached (64 cores) -> 0.55",
              resolve_df2_conf_cut_auto(64, false));
        check(std::fabs(resolve_df2_conf_cut_auto(0, false) - 0.55f) < 1e-6f,
              "resolve_df2_conf_cut_auto: !all_cached (non-Metal) -> 0.55",
              resolve_df2_conf_cut_auto(0, false));
        check(std::fabs(resolve_df2_conf_cut_auto(10, true) - 0.50f) < 1e-6f,
              "resolve_df2_conf_cut_auto: 10 cores all_cached -> 0.50",
              resolve_df2_conf_cut_auto(10, true));
        check(std::fabs(resolve_df2_conf_cut_auto(20, true) - 0.50f) < 1e-6f,
              "resolve_df2_conf_cut_auto: 20 cores all_cached -> 0.50",
              resolve_df2_conf_cut_auto(20, true));
        check(std::fabs(resolve_df2_conf_cut_auto(24, true) - 0.50f) < 1e-6f,
              "resolve_df2_conf_cut_auto: 24 cores all_cached -> 0.50",
              resolve_df2_conf_cut_auto(24, true));
        check(std::fabs(resolve_df2_conf_cut_auto(32, true) - 0.35f) < 1e-6f,
              "resolve_df2_conf_cut_auto: 32 cores all_cached -> 0.35",
              resolve_df2_conf_cut_auto(32, true));
        check(std::fabs(resolve_df2_conf_cut_auto(40, true) - 0.35f) < 1e-6f,
              "resolve_df2_conf_cut_auto: 40 cores all_cached -> 0.35",
              resolve_df2_conf_cut_auto(40, true));
        check(resolve_df2_conf_cut_auto(64, true) == 0.0f,
              "resolve_df2_conf_cut_auto: 64 cores all_cached -> 0.0",
              resolve_df2_conf_cut_auto(64, true));
        check(resolve_df2_conf_cut_auto(0, true) == 0.0f,
              "resolve_df2_conf_cut_auto: 0 cores all_cached -> 0.0",
              resolve_df2_conf_cut_auto(0, true));

        // Apple10 16..40 core tier (hardware-validated on 20-core M5 Pro) -> 0.35f; unmeasured tiers unchanged.
        check(std::fabs(resolve_df2_conf_cut_auto(16, true, true) - 0.35f) < 1e-6f,
              "resolve_df2_conf_cut_auto: Apple10 16 cores all_cached -> 0.35",
              resolve_df2_conf_cut_auto(16, true, true));
        check(std::fabs(resolve_df2_conf_cut_auto(20, true, true) - 0.35f) < 1e-6f,
              "resolve_df2_conf_cut_auto: Apple10 20 cores all_cached -> 0.35",
              resolve_df2_conf_cut_auto(20, true, true));
        check(std::fabs(resolve_df2_conf_cut_auto(40, true, true) - 0.35f) < 1e-6f,
              "resolve_df2_conf_cut_auto: Apple10 40 cores all_cached -> 0.35",
              resolve_df2_conf_cut_auto(40, true, true));
        check(std::fabs(resolve_df2_conf_cut_auto(10, true, true) - 0.50f) < 1e-6f,
              "resolve_df2_conf_cut_auto: Apple10 10 cores all_cached stays 0.50",
              resolve_df2_conf_cut_auto(10, true, true));
        check(std::fabs(resolve_df2_conf_cut_auto(8, true, true) - 0.50f) < 1e-6f,
              "resolve_df2_conf_cut_auto: Apple10 8 cores all_cached stays 0.50",
              resolve_df2_conf_cut_auto(8, true, true));
        check(std::fabs(resolve_df2_conf_cut_auto(15, true, true) - 0.50f) < 1e-6f,
              "resolve_df2_conf_cut_auto: Apple10 15 cores all_cached stays 0.50",
              resolve_df2_conf_cut_auto(15, true, true));
        check(std::fabs(resolve_df2_conf_cut_auto(20, true, false) - 0.50f) < 1e-6f,
              "resolve_df2_conf_cut_auto: non-Apple10 20 cores all_cached stays 0.50",
              resolve_df2_conf_cut_auto(20, true, false));
        check(resolve_df2_conf_cut_auto(64, true, true) == 0.0f,
              "resolve_df2_conf_cut_auto: Apple10 64 cores Ultra stays 0.0",
              resolve_df2_conf_cut_auto(64, true, true));
        check(std::fabs(resolve_df2_conf_cut_auto(20, false, true) - 0.55f) < 1e-6f,
              "resolve_df2_conf_cut_auto: Apple10 20 cores streaming stays 0.55",
              resolve_df2_conf_cut_auto(20, false, true));

        // step_windows() opt-in STRATA_POLY_BATCH_DF2_CONF_CUT gating helper.
        check(resolve_step_windows_df2_conf_cut(false, false, false, 0.35f, 0.50f) == 0.0f,
              "resolve_step_windows_df2_conf_cut: opt-in off stays 0.0 even with engine_conf_cut",
              resolve_step_windows_df2_conf_cut(false, false, false, 0.35f, 0.50f));
        check(std::fabs(resolve_step_windows_df2_conf_cut(true, false, false, 0.35f, 0.50f) - 0.35f) < 1e-6f,
              "resolve_step_windows_df2_conf_cut: opt-in on uses explicit engine_conf_cut",
              resolve_step_windows_df2_conf_cut(true, false, false, 0.35f, 0.50f));
        check(std::fabs(resolve_step_windows_df2_conf_cut(true, false, false, 0.0f, 0.35f) - 0.35f) < 1e-6f,
              "resolve_step_windows_df2_conf_cut: opt-in on with engine=0 falls back to auto",
              resolve_step_windows_df2_conf_cut(true, false, false, 0.0f, 0.35f));
        check(resolve_step_windows_df2_conf_cut(true, false, false, 0.0f, 0.0f) == 0.0f,
              "resolve_step_windows_df2_conf_cut: opt-in on with engine=0 and auto=0 -> 0.0",
              resolve_step_windows_df2_conf_cut(true, false, false, 0.0f, 0.0f));
        check(resolve_step_windows_df2_conf_cut(true, true, false, 0.35f, 0.50f) == 0.0f,
              "resolve_step_windows_df2_conf_cut: force_max suppresses conf_cut",
              resolve_step_windows_df2_conf_cut(true, true, false, 0.35f, 0.50f));
        check(resolve_step_windows_df2_conf_cut(true, false, true, 0.35f, 0.50f) == 0.0f,
              "resolve_step_windows_df2_conf_cut: use_trees suppresses conf_cut",
              resolve_step_windows_df2_conf_cut(true, false, true, 0.35f, 0.50f));
        check(std::fabs(resolve_step_windows_df2_conf_cut(true, false, false, qnan, 0.35f) - 0.35f) < 1e-6f,
              "resolve_step_windows_df2_conf_cut: NaN engine_conf_cut falls back to auto",
              resolve_step_windows_df2_conf_cut(true, false, false, qnan, 0.35f));
        check(std::fabs(resolve_step_windows_df2_conf_cut(true, false, false, 1.5f, 0.35f) - 1.0f) < 1e-6f,
              "resolve_step_windows_df2_conf_cut: >1 engine_conf_cut clamps to 1.0",
              resolve_step_windows_df2_conf_cut(true, false, false, 1.5f, 0.35f));

        // Env parsing helper
        bool ok = false;
        check(parse_df2_conf_cut_env(nullptr, &ok) == 0.0f && ok, "parse_df2_conf_cut_env: nullptr -> off", ok);
        check(parse_df2_conf_cut_env("", &ok) == 0.0f && ok, "parse_df2_conf_cut_env: empty -> off", ok);
        check(parse_df2_conf_cut_env("  \t ", &ok) == 0.0f && ok, "parse_df2_conf_cut_env: whitespace -> off", ok);
        check(parse_df2_conf_cut_env("0", &ok) == 0.0f && ok, "parse_df2_conf_cut_env: 0 -> off", ok);
        check(parse_df2_conf_cut_env("0.0", &ok) == 0.0f && ok, "parse_df2_conf_cut_env: 0.0 -> off", ok);
        check(parse_df2_conf_cut_env("OFF", &ok) == 0.0f && ok, "parse_df2_conf_cut_env: OFF -> off", ok);
        check(parse_df2_conf_cut_env("false", &ok) == 0.0f && ok, "parse_df2_conf_cut_env: false -> off", ok);
        check(parse_df2_conf_cut_env("No", &ok) == 0.0f && ok, "parse_df2_conf_cut_env: No -> off", ok);
        check(parse_df2_conf_cut_env("auto", &ok) == -1.0f && ok, "parse_df2_conf_cut_env: auto -> -1", ok);
        check(parse_df2_conf_cut_env("AUTO", &ok) == -1.0f && ok, "parse_df2_conf_cut_env: AUTO -> -1", ok);
        check(parse_df2_conf_cut_env("On", &ok) == -1.0f && ok, "parse_df2_conf_cut_env: On -> -1", ok);
        check(parse_df2_conf_cut_env("TRUE", &ok) == -1.0f && ok, "parse_df2_conf_cut_env: TRUE -> -1", ok);
        check(parse_df2_conf_cut_env("yes", &ok) == -1.0f && ok, "parse_df2_conf_cut_env: yes -> -1", ok);
        check(std::fabs(parse_df2_conf_cut_env(" 0.55 ", &ok) - 0.55f) < 1e-6f && ok,
              "parse_df2_conf_cut_env: 0.55 -> 0.55", ok);
        check(std::fabs(parse_df2_conf_cut_env("1.0", &ok) - 1.0f) < 1e-6f && ok,
              "parse_df2_conf_cut_env: 1.0 -> 1.0", ok);
        check(parse_df2_conf_cut_env("-0.5", &ok) == 0.0f && !ok, "parse_df2_conf_cut_env: negative fails closed", ok);
        check(parse_df2_conf_cut_env("-0", &ok) == 0.0f && !ok, "parse_df2_conf_cut_env: -0 fails closed", ok);
        check(parse_df2_conf_cut_env("1.5", &ok) == 0.0f && !ok, "parse_df2_conf_cut_env: >1 fails closed", ok);
        check(parse_df2_conf_cut_env("nan", &ok) == 0.0f && !ok, "parse_df2_conf_cut_env: nan fails closed", ok);
        check(parse_df2_conf_cut_env("inf", &ok) == 0.0f && !ok, "parse_df2_conf_cut_env: inf fails closed", ok);
        check(parse_df2_conf_cut_env("0.5abc", &ok) == 0.0f && !ok, "parse_df2_conf_cut_env: trailing garbage fails", ok);
        check(parse_df2_conf_cut_env("bogus", &ok) == 0.0f && !ok, "parse_df2_conf_cut_env: bogus fails closed", ok);
    }

    // Guesses::choose_block with conf_cut: identical to 3-arg call when 0.f, trims over-proposed tails when > 0.f,
    // and preserves dcut_force_max override.
    {
        struct ForceMaxGuard {
            ~ForceMaxGuard() { Guesses::set_dcut_force_max_for_test(-1); }
        } guard;
        Guesses::set_dcut_force_max_for_test(0);

        const float probs[7] = {0.95f, 0.85f, 0.70f, 0.55f, 0.50f, 0.45f, 0.40f};
        Guesses g_ref, g_zero, g_cut;
        DraftPolicy pol_ref{8}, pol_zero{8}, pol_cut{8};
        // Warm up with flat verify curve (step = 0.05) so unconstrained choose_block picks k > 3.
        for (int r = 0; r < 20; ++r) {
            (void) g_ref.begin(true, pol_ref, true);
            (void) g_zero.begin(true, pol_zero, true);
            (void) g_cut.begin(true, pol_cut, true);
            const int k_ref = g_ref.choose_block(probs, 7, 1.5);
            const int k_zero = g_zero.choose_block(probs, 7, 1.5, 0.0f);
            const int k_cut = g_cut.choose_block(probs, 7, 1.5, 0.50f);
            check(k_zero == k_ref, "choose_block(conf_cut=0.0f) matches 3-arg call", k_zero - k_ref);
            check(k_cut <= 3, "choose_block(conf_cut=0.50f) caps depth at df2_conf_cap=3", k_cut);
            if (r >= 5) {
                check(k_ref > 3, "unconstrained choose_block keeps >3 on flat verify curve", k_ref);
                check(k_cut < k_ref, "conf_cut=0.50f trims over-proposed tail vs unconstrained", k_ref - k_cut);
            }
            const double ms_ref = 10.0 * (1.0 + 0.05 * double(k_ref)) + 1.5;
            const double ms_cut = 10.0 * (1.0 + 0.05 * double(k_cut)) + 1.5;
            g_ref.observe_block(k_ref, std::min(k_ref, 2));
            g_zero.observe_block(k_zero, std::min(k_zero, 2));
            g_cut.observe_block(k_cut, std::min(k_cut, 2));
            g_ref.end(1 + k_ref, 1 + std::min(k_ref, 2), ms_ref, false);
            g_zero.end(1 + k_zero, 1 + std::min(k_zero, 2), ms_ref, false);
            g_cut.end(1 + k_cut, 1 + std::min(k_cut, 2), ms_cut, false);
        }

        // Cutoff > p[0] returns 0 cleanly.
        (void) g_cut.begin(true, pol_cut, true);
        const int k_none = g_cut.choose_block(probs, 7, 1.5, 0.99f);
        check(k_none == 0, "choose_block(conf_cut=0.99f > p[0]) returns 0", k_none);

        // Tri-state dcut_force_max_mode() (-1 unset / 0 explicit off / 1 explicit on) and choose_block force_max param.
        Guesses::set_dcut_force_max_for_test(-1);
        {
            const char* raw_fm = std::getenv("STRATA_POLY_DCUT_FORCE_MAX");
            const int expect_unset = (!raw_fm || !*raw_fm) ? -1 : (raw_fm[0] == '1' ? 1 : 0);
            check(Guesses::dcut_force_max_mode() == expect_unset,
                  "dcut_force_max_mode() unset override defers to tri-state env",
                  Guesses::dcut_force_max_mode() - expect_unset);
        }

        Guesses::set_dcut_force_max_for_test(0);
        check(Guesses::dcut_force_max_mode() == 0 && !Guesses::dcut_force_max(),
              "dcut_force_max_mode() override=0 returns 0 and dcut_force_max()==false",
              Guesses::dcut_force_max_mode());
        (void) g_cut.begin(true, pol_cut, true);
        const int k_unforced = g_cut.choose_block(probs, 7, 1.5, 0.99f, false, /*force_max=*/false);
        check(k_unforced == 0, "choose_block(force_max=false) respects conf_cut", k_unforced);
        (void) g_cut.begin(true, pol_cut, true);
        const int k_param_forced = g_cut.choose_block(probs, 7, 1.5, 0.99f, false, /*force_max=*/true);
        check(k_param_forced == 7, "choose_block(force_max=true) returns n even when override==0", k_param_forced);

        // dcut_force_max overrides conf_cut.
        Guesses::set_dcut_force_max_for_test(1);
        check(Guesses::dcut_force_max_mode() == 1 && Guesses::dcut_force_max(),
              "dcut_force_max_mode() override=1 returns 1 and dcut_force_max()==true",
              Guesses::dcut_force_max_mode());
        (void) g_cut.begin(true, pol_cut, true);
        const int k_forced = g_cut.choose_block(probs, 7, 1.5, 0.99f);
        check(k_forced == 7, "dcut_force_max overrides conf_cut and returns n", k_forced);
    }

    // soft_reset_for_request(), add_fused_wait_ms(), prefetched choose_block(), and end() no-double-subtract guard.
    {
        Guesses g;
        DraftPolicy pol{8};
        const float probs[4] = {0.92f, 0.85f, 0.78f, 0.70f};
        for (int r = 0; r < 10; ++r) {
            (void) g.begin(true, pol, true);
            (void) g.choose_block(probs, 4, 2.0);
            g.observe_block(4, 3);
            g.end(5, 4, 14.0, false);
        }
        // Async fused wait updates prefetched wait without perturbing standalone ask_ms_.
        const double ask_before = g.ask_ms();
        (void) g.begin(true, pol, true);
        g.add_fused_wait_ms(0.6);
        check(std::fabs(g.ask_ms() - ask_before) < 1e-9,
              "add_fused_wait_ms does not perturb standalone ask_ms", g.ask_ms() - ask_before);
        const int k_pref = g.choose_block(probs, 4, 0.0, 0.0f, /*prefetched=*/true);
        check(k_pref >= 0 && k_pref <= 4, "choose_block(prefetched=true) returns valid depth", k_pref);
        // Verify recorded=true rolls back prefetched wait cleanly without crashing or NaN.
        const double ms_rec = g.end(1 + k_pref, 1, 200.0, /*recorded=*/true);
        check(ms_rec == 0.0, "recorded round returns 0.0 after add_fused_wait_ms", ms_rec);
        // Normal round with both explicit round_ask_ms_ > 0 and fused=true must not double-subtract ask_ms_.
        (void) g.begin(true, pol, true);
        g.add_fused_wait_ms(0.5);
        (void) g.choose_block(probs, 4, 0.0, 0.0f, /*prefetched=*/true);
        g.end(5, 4, 14.0, false, /*fused=*/true);
        const double est5_before = g.estimate_window_ms(5);
        // soft_reset_for_request preserves fresh verify/ask timings and positive gate across sequential requests.
        g.soft_reset_for_request();
        check(g.has_ask_ms() && std::fabs(g.ask_ms() - ask_before) < 1e-6,
              "soft_reset_for_request preserves fresh ask_ms", g.ask_ms());
        check(std::fabs(g.estimate_window_ms(5) - est5_before) < 1e-6,
              "soft_reset_for_request preserves learned window latency", g.estimate_window_ms(5) - est5_before);
        check(g.gate.pays && g.gate.rounds == 0,
              "soft_reset_for_request keeps warmed positive gate and resets gate.rounds", g.gate.rounds);
    }

    // Opt-in Metal partial-cache streaming warmup round cap (parse_stream_warmup_rounds_env, is_stream_warmup_round).
    {
        check(parse_stream_warmup_rounds_env(nullptr) == 0, "parse_stream_warmup_rounds_env: nullptr -> 0",
              parse_stream_warmup_rounds_env(nullptr));
        check(parse_stream_warmup_rounds_env("") == 0, "parse_stream_warmup_rounds_env: empty -> 0",
              parse_stream_warmup_rounds_env(""));
        check(parse_stream_warmup_rounds_env("0") == 0, "parse_stream_warmup_rounds_env: 0 -> 0",
              parse_stream_warmup_rounds_env("0"));
        check(parse_stream_warmup_rounds_env("000") == 0, "parse_stream_warmup_rounds_env: 000 -> 0",
              parse_stream_warmup_rounds_env("000"));
        check(parse_stream_warmup_rounds_env("-1") == 0, "parse_stream_warmup_rounds_env: -1 -> 0",
              parse_stream_warmup_rounds_env("-1"));
        check(parse_stream_warmup_rounds_env("+4") == 0, "parse_stream_warmup_rounds_env: +4 -> 0",
              parse_stream_warmup_rounds_env("+4"));
        check(parse_stream_warmup_rounds_env(" 4") == 0, "parse_stream_warmup_rounds_env: leading space -> 0",
              parse_stream_warmup_rounds_env(" 4"));
        check(parse_stream_warmup_rounds_env("4 ") == 0, "parse_stream_warmup_rounds_env: trailing space -> 0",
              parse_stream_warmup_rounds_env("4 "));
        check(parse_stream_warmup_rounds_env("4abc") == 0, "parse_stream_warmup_rounds_env: 4abc -> 0",
              parse_stream_warmup_rounds_env("4abc"));
        check(parse_stream_warmup_rounds_env("abc") == 0, "parse_stream_warmup_rounds_env: abc -> 0",
              parse_stream_warmup_rounds_env("abc"));
        check(parse_stream_warmup_rounds_env("1") == 1, "parse_stream_warmup_rounds_env: 1 -> 1",
              parse_stream_warmup_rounds_env("1"));
        check(parse_stream_warmup_rounds_env("04") == 4, "parse_stream_warmup_rounds_env: 04 -> 4",
              parse_stream_warmup_rounds_env("04"));
        check(parse_stream_warmup_rounds_env("4") == 4, "parse_stream_warmup_rounds_env: 4 -> 4",
              parse_stream_warmup_rounds_env("4"));
        check(parse_stream_warmup_rounds_env("64") == kStreamWarmupMaxRounds,
              "parse_stream_warmup_rounds_env: 64 -> kStreamWarmupMaxRounds",
              parse_stream_warmup_rounds_env("64"));
        check(parse_stream_warmup_rounds_env("65") == kStreamWarmupMaxRounds,
              "parse_stream_warmup_rounds_env: 65 clamps to kStreamWarmupMaxRounds",
              parse_stream_warmup_rounds_env("65"));
        check(parse_stream_warmup_rounds_env("999999999999999999999999") == kStreamWarmupMaxRounds,
              "parse_stream_warmup_rounds_env: huge digit string clamps without overflow",
              parse_stream_warmup_rounds_env("999999999999999999999999"));
        check(parse_stream_warmup_rounds_env("999999999999999999999999x") == 0,
              "parse_stream_warmup_rounds_env: huge digit string with trailing non-digit -> 0",
              parse_stream_warmup_rounds_env("999999999999999999999999x"));

        // Default-OFF (warmup_rounds == 0): matches swaps_now > swaps0 regardless of all_cached or decode_step.
        for (bool all_cached : {false, true}) {
            for (int64_t step : {int64_t{1}, int64_t{4}, int64_t{5}, int64_t{100}}) {
                check(!is_stream_warmup_round(0, all_cached, step, 10, 10),
                      "is_stream_warmup_round(0): swaps_now == swaps0 -> false", (double) step);
                check(is_stream_warmup_round(0, all_cached, step, 11, 10),
                      "is_stream_warmup_round(0): swaps_now > swaps0 -> true", (double) step);
            }
        }

        // all_cached == true with warmup_rounds == 4: still matches swaps_now > swaps0.
        for (int64_t step : {int64_t{1}, int64_t{4}, int64_t{5}, int64_t{20}}) {
            check(!is_stream_warmup_round(4, true, step, 10, 10),
                  "is_stream_warmup_round(4, all_cached): swaps_now == swaps0 -> false", (double) step);
            check(is_stream_warmup_round(4, true, step, 12, 10),
                  "is_stream_warmup_round(4, all_cached): swaps_now > swaps0 -> true", (double) step);
        }

        // all_cached == false with warmup_rounds == 4: step <= 4 -> true (even without swaps),
        // step >= 5 -> false (even with swaps), and multi-request reset (step == 1) -> true again.
        for (int64_t step = 1; step <= 4; ++step) {
            check(is_stream_warmup_round(4, false, step, 10, 10),
                  "is_stream_warmup_round(4, partial): step <= 4 -> true even when swaps unchanged", (double) step);
            check(is_stream_warmup_round(4, false, step, 18, 10),
                  "is_stream_warmup_round(4, partial): step <= 4 -> true when swaps increased", (double) step);
        }
        for (int64_t step : {int64_t{5}, int64_t{6}, int64_t{20}}) {
            check(!is_stream_warmup_round(4, false, step, 10, 10),
                  "is_stream_warmup_round(4, partial): step >= 5 -> false when swaps unchanged", (double) step);
            check(!is_stream_warmup_round(4, false, step, 18, 10),
                  "is_stream_warmup_round(4, partial): step >= 5 -> false even when swaps increased", (double) step);
        }
        check(is_stream_warmup_round(4, false, 1, 50, 50),
              "is_stream_warmup_round(4, partial): next request reset decode_step=1 -> true", 1.0);

        // Integration test with Guesses: 20 partial-cache rounds where cold experts swap every round.
        struct ForceMaxGuard {
            ~ForceMaxGuard() { Guesses::set_dcut_force_max_for_test(-1); }
        } guard;
        Guesses::set_dcut_force_max_for_test(0);

        Guesses g_off, g_on;
        DraftPolicy pol_off{8}, pol_on{8};
        const float probs[4] = {0.90f, 0.72f, 0.58f, 0.48f};
        int64_t swaps = 0;
        int last_k_off = 0, last_k_on = 0;
        for (int64_t step = 1; step <= 20; ++step) {
            const int64_t swaps0 = swaps;
            swaps += 12;   // continuous partial-cache expert swap churn every decode step

            (void) g_off.begin(true, pol_off, true);
            (void) g_on.begin(true, pol_on, true);
            const int k_off = g_off.choose_block(probs, 4, 2.0);
            const int k_on = g_on.choose_block(probs, 4, 2.0);
            last_k_off = k_off;
            last_k_on = k_on;

            // Steep partial-cache verify curve: 20 ms base + 18 ms per extra draft token, plus 2 ms draft cost.
            const double ms_off = 20.0 + 18.0 * double(k_off) + 2.0;
            const double ms_on = 20.0 + 18.0 * double(k_on) + 2.0;
            const bool wu_off = is_stream_warmup_round(0, false, step, swaps, swaps0);
            const bool wu_on = is_stream_warmup_round(4, false, step, swaps, swaps0);

            const double counted_off = g_off.end(1 + k_off, 1 + std::min(k_off, 1), ms_off, false, false, wu_off);
            const double counted_on = g_on.end(1 + k_on, 1 + std::min(k_on, 1), ms_on, false, false, wu_on);
            pol_off.observe(false, 1 + k_off, std::min(k_off, 1), 0, counted_off);
            pol_on.observe(false, 1 + k_on, std::min(k_on, 1), 0, counted_on);

            check(counted_off == 0.0, "partial-cache warmup=0: Guesses::end() returns 0.0 every round", counted_off);
            check(!g_off.has_ask_ms(), "partial-cache warmup=0: ask_ms_ remains unpopulated", g_off.ask_ms());
            if (step <= 4) {
                check(counted_on == 0.0, "partial-cache warmup=4: rounds 1..4 return 0.0", counted_on);
                check(!g_on.has_ask_ms(), "partial-cache warmup=4: rounds 1..4 do not populate ask_ms_", g_on.ask_ms());
            } else {
                check(counted_on > 0.0, "partial-cache warmup=4: rounds 5..20 record non-zero latency", counted_on);
                check(g_on.has_ask_ms(), "partial-cache warmup=4: rounds 5..20 populate ask_ms_", g_on.ask_ms());
            }
        }
        check(g_on.estimate_window_ms(5) > 50.0,
              "partial-cache warmup=4: learned window latency reflects real streaming verify cost",
              g_on.estimate_window_ms(5));
        check(g_off.estimate_window_ms(5) < 5.0,
              "partial-cache warmup=0: blinded Guesses stays stuck at uncalibrated prior",
              g_off.estimate_window_ms(5));
        check(last_k_on < last_k_off,
              "partial-cache warmup=4: choose_block adapts to steep learned verify curve vs blinded default",
              double(last_k_off - last_k_on));
    }

    // seed_one_ms() + opt-in flat_step1_prior_ (< 0.10 min_slope) Step-1 prior:
    // - Default flat_step1_prior_ == false MUST keep legacy 0.25 * one_ even when default_min_slope == 0.02
    //   (preserving CUDA sm120, M5 Pro, and all non-Ultra/non-Muse paths byte-identical to baseline).
    // - With set_flat_step1_prior(true) and default_min_slope == 0.02, Step 1 uses 0.02 * one_ and
    //   seed_one_ms() seeds ms_[1] cleanly without perturbing Gate counters.
    {
        struct ForceMaxGuard {
            ~ForceMaxGuard() { Guesses::set_dcut_force_max_for_test(-1); }
        } guard;
        Guesses::set_dcut_force_max_for_test(0);

        Guesses g_dense, g_low_slope_off, g_default;
        DraftPolicy pol_dense{16}, pol_low_slope_off{16}, pol_default{16};
        pol_dense.set_all_cached(true);
        g_dense.set_default_min_slope(0.02);
        g_dense.set_flat_step1_prior(true);
        g_low_slope_off.set_default_min_slope(0.02);  // flat_step1_prior_ stays default false

        g_dense.seed_one_ms(pol_dense, 29.0);
        g_low_slope_off.seed_one_ms(pol_low_slope_off, 29.0);
        g_default.seed_one_ms(pol_default, 29.0);
        check(g_dense.gate.seen[0] == 0 && g_dense.gate.seen[1] == 0 && g_dense.gate.rounds == 0,
              "seed_one_ms must not perturb Gate counters", double(g_dense.gate.seen[0] + g_dense.gate.seen[1]));
        check(std::fabs(pol_dense.cost_ms(1) - 29.0) < 1e-6,
              "seed_one_ms updates DraftPolicy 1-token cost", pol_dense.cost_ms(1));

        // Invalid/non-finite seed values are ignored safely.
        g_dense.seed_one_ms(pol_dense, 0.0);
        g_dense.seed_one_ms(pol_dense, -5.0);
        g_dense.seed_one_ms(pol_dense, std::numeric_limits<double>::quiet_NaN());
        check(std::fabs(pol_dense.cost_ms(1) - 29.0) < 1e-6,
              "seed_one_ms ignores non-positive / NaN inputs", pol_dense.cost_ms(1));

        // soft_reset_for_request() must preserve flat_step1_prior_ just like default_min_slope_.
        g_dense.soft_reset_for_request();

        (void) g_dense.begin(true, pol_dense, true);
        (void) g_low_slope_off.begin(true, pol_low_slope_off, true);
        (void) g_default.begin(true, pol_default, true);
        // Before any t >= 2 measurement:
        // - g_dense (flat_step1_prior=true, min_slope=0.02): 29 + 0.02*29*15 = 37.7 ms
        // - g_low_slope_off (flat_step1_prior=false, min_slope=0.02): legacy 29 + 0.25*29*15 = 137.75 ms
        // - g_default (flat_step1_prior=false, min_slope=0.16): legacy 29 + 0.25*29*15 = 137.75 ms
        const double est_dense_16 = g_dense.estimate_window_ms(16, 0.0);
        const double est_low_off_16 = g_low_slope_off.estimate_window_ms(16, 0.0);
        const double est_default_16 = g_default.estimate_window_ms(16, 0.0);
        check(std::fabs(est_dense_16 - (29.0 + 0.02 * 29.0 * 15.0)) < 1e-6,
              "flat_step1_prior=true + min_slope<0.10 uses min_slope * one_ before first window measurement", est_dense_16);
        check(std::fabs(est_low_off_16 - (29.0 + 0.25 * 29.0 * 15.0)) < 1e-6,
              "flat_step1_prior=false keeps legacy 0.25 * one_ even when min_slope=0.02", est_low_off_16);
        check(std::fabs(est_default_16 - (29.0 + 0.25 * 29.0 * 15.0)) < 1e-6,
              "default min_slope (0.16) preserves legacy 0.25 * one_ before first window measurement", est_default_16);

        // On Step 1 with realistic Muse probabilities, dense model keeps deep window instead of chopping to ~4..7.
        float p15[15];
        for (int i = 0; i < 15; ++i) p15[i] = 0.85f;
        const int k_dense = g_dense.choose_block(p15, 15, 2.5);
        const int k_low_off = g_low_slope_off.choose_block(p15, 15, 2.5);
        const int k_default = g_default.choose_block(p15, 15, 2.5);
        check(k_dense >= 12 && k_dense > k_low_off && k_low_off == k_default,
              "seeded dense model keeps deep Step-1 window while flat_step1_prior=false matches legacy",
              double(k_dense - k_low_off));
    }

    // Linear wants()/takes() slope bounds:
    // 1. Default-constructed Guesses keeps exact baseline (0.35, 0.20).
    // 2. On a high-bandwidth low-slope machine (one=10.0 ms, ms[t]=10.0+0.45*(t-1), p=0.80),
    //    baseline (0.35, 0.20) truncates at low depth whereas (0.08, 0.06) extends to deeper windows (5..7).
    // 3. soft_reset_for_request() preserves (0.08, 0.06) and resets more_ to 0.08.
    // 4. Invalid/out-of-range inputs fail closed to baseline (0.35, 0.20).
    // 5. configure_priors(..., all_cached=false) forces baseline (0.35, 0.20).
    {
        Guesses g_def;
        check(g_def.linear_unmeasured() == Guesses::kUnmeasured && g_def.linear_unmeasured() == 0.35,
              "default Guesses linear_unmeasured is 0.35", g_def.linear_unmeasured());
        check(g_def.linear_clamp_lo() == Guesses::kSlopeClampLo && g_def.linear_clamp_lo() == 0.20,
              "default Guesses linear_clamp_lo is 0.20", g_def.linear_clamp_lo());

        auto run_linear = [](Guesses& g, DraftPolicy& pol, int rounds, bool preseed_all) {
            g.seed_one_ms(pol, 10.0);
            if (preseed_all) {
                for (int t = 1; t <= 8; ++t) {
                    (void) g.begin(true, pol, /*at_once=*/true);
                    g.end(t, 1, 10.0 + 0.45 * double(t - 1), false);
                }
            }
            int last_nd = 0;
            for (int r = 0; r < rounds; ++r) {
                const bool ask = g.begin(true, pol, /*at_once=*/true);
                int n_d = 0;
                if (ask) {
                    for (; n_d < 7 && g.wants(n_d); ++n_d) {
                        if (!g.takes(n_d, 0.80, 0.0)) break;
                    }
                }
                const int t = 1 + n_d;
                const double ms = 10.0 + 0.45 * double(t - 1);
                g.end(t, 1 + std::min(n_d, 3), ms, false);
                last_nd = n_d;
            }
            return last_nd;
        };

        // Cold-start steady-state comparison (unmeasured prior + measured clamp).
        Guesses g_base, g_low;
        DraftPolicy pol_base{8}, pol_low{8};
        g_low.set_linear_slope_bounds(0.08, 0.06);
        check(std::fabs(g_low.linear_unmeasured() - 0.08) < 1e-12,
              "set_linear_slope_bounds sets linear_unmeasured=0.08", g_low.linear_unmeasured());
        check(std::fabs(g_low.linear_clamp_lo() - 0.06) < 1e-12,
              "set_linear_slope_bounds sets linear_clamp_lo=0.06", g_low.linear_clamp_lo());

        const int cold_base_r = run_linear(g_base, pol_base, 16, /*preseed_all=*/false);
        const int cold_low_r = run_linear(g_low, pol_low, 16, /*preseed_all=*/false);
        check(cold_base_r <= 3, "baseline (0.35, 0.20) truncates cold-start linear depth <= 3", cold_base_r);
        check(cold_low_r >= 5 && cold_low_r <= 7,
              "low slope bounds (0.08, 0.06) extend cold-start linear depth to 5..7", cold_low_r);
        check(cold_low_r > cold_base_r + 1, "low slope bounds strictly deepen cold-start linear drafting",
              double(cold_low_r - cold_base_r));

        // Fully-measured curve comparison (verifies measured slope lower clamp 0.20 vs 0.06).
        Guesses g_base_m, g_low_m;
        DraftPolicy pol_base_m{8}, pol_low_m{8};
        g_low_m.set_linear_slope_bounds(0.08, 0.06);
        const int meas_base_r = run_linear(g_base_m, pol_base_m, 8, /*preseed_all=*/true);
        const int meas_low_r = run_linear(g_low_m, pol_low_m, 8, /*preseed_all=*/true);
        check(meas_base_r <= 3, "baseline 0.20 lower clamp truncates measured linear depth <= 3", meas_base_r);
        check(meas_low_r >= 6 && meas_low_r <= 7,
              "0.06 lower clamp extends measured linear depth to 6..7", meas_low_r);

        // soft_reset_for_request() preserves (0.08, 0.06) and resets more_ to 0.08.
        g_low.soft_reset_for_request();
        check(std::fabs(g_low.linear_unmeasured() - 0.08) < 1e-12,
              "soft_reset_for_request preserves linear_unmeasured=0.08", g_low.linear_unmeasured());
        check(std::fabs(g_low.linear_clamp_lo() - 0.06) < 1e-12,
              "soft_reset_for_request preserves linear_clamp_lo=0.06", g_low.linear_clamp_lo());
        // Directly verify more_ was reset to 0.08 (not 0.35): with one_=10.0, p=0.15 gives
        // sure*round_ms(1) = 1.5 > 1.0*0.08*10.0 = 0.8 (true), whereas 0.35 would give 1.5 <= 3.5 (false).
        (void) g_low.begin(true, pol_low, /*at_once=*/true);
        check(g_low.takes(0, 0.15, 0.0), "soft_reset_for_request resets more_ to unmeasured_=0.08", 0.15);

        // Invalid / hostile inputs fail closed to baseline (0.35, 0.20).
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double pinf = std::numeric_limits<double>::infinity();
        const double ninf = -std::numeric_limits<double>::infinity();
        for (double bad : {0.0, -0.1, qnan, pinf, ninf, 0.95}) {
            Guesses g_bad;
            g_bad.set_linear_slope_bounds(0.08, 0.06);
            g_bad.set_linear_slope_bounds(bad, bad);
            check(g_bad.linear_unmeasured() == Guesses::kUnmeasured,
                  "invalid unmeasured fails closed to 0.35", g_bad.linear_unmeasured());
            check(g_bad.linear_clamp_lo() == Guesses::kSlopeClampLo,
                  "invalid clamp_lo fails closed to 0.20", g_bad.linear_clamp_lo());
        }
        // Independent per-parameter validation: valid unmeasured with invalid clamp_lo and vice versa.
        {
            Guesses g_mix;
            g_mix.set_linear_slope_bounds(0.08, 0.95);
            check(std::fabs(g_mix.linear_unmeasured() - 0.08) < 1e-12 &&
                      g_mix.linear_clamp_lo() == Guesses::kSlopeClampLo,
                  "mixed valid unmeasured + invalid clamp_lo falls back per-field", g_mix.linear_clamp_lo());
            g_mix.set_linear_slope_bounds(-0.1, 0.06);
            check(g_mix.linear_unmeasured() == Guesses::kUnmeasured &&
                      std::fabs(g_mix.linear_clamp_lo() - 0.06) < 1e-12,
                  "mixed invalid unmeasured + valid clamp_lo falls back per-field", g_mix.linear_unmeasured());
        }

        // configure_priors(..., all_cached=false) forces baseline (0.35, 0.20), even after explicit override
        // and measured rounds (refreshes per-round scratch more_ to 0.35 so takes() never sees stale 0.06).
        {
            Guesses g_cfg;
            DraftPolicy pol_cfg{8};
            g_cfg.set_linear_slope_bounds(0.08, 0.06);
            (void) run_linear(g_cfg, pol_cfg, 8, /*preseed_all=*/true);
            g_cfg.configure_priors(0.16, false, /*all_cached=*/false);
            check(g_cfg.linear_unmeasured() == Guesses::kUnmeasured &&
                      g_cfg.linear_clamp_lo() == Guesses::kSlopeClampLo,
                  "configure_priors(all_cached=false) resets linear slope bounds to baseline (0.35, 0.20)",
                  g_cfg.linear_unmeasured());
            (void) g_cfg.begin(true, pol_cfg, /*at_once=*/true);
            check(!g_cfg.takes(0, 0.15, 0.0),
                  "configure_priors(all_cached=false) after measured rounds refreshes more_ to 0.35 (not stale 0.06)",
                  0.15);
#if !defined(STRATA_GPU_METAL)
            g_cfg.set_linear_slope_bounds(0.08, 0.06);
            g_cfg.configure_priors(0.16, false, /*all_cached=*/true);
            check(g_cfg.linear_unmeasured() == Guesses::kUnmeasured &&
                      g_cfg.linear_clamp_lo() == Guesses::kSlopeClampLo,
                  "non-Metal configure_priors(all_cached=true) keeps baseline (0.35, 0.20)",
                  g_cfg.linear_unmeasured());
#endif
        }
    }
    std::printf("guesses_test: %d checks passed\n", checks);
    return 0;
}
#endif
