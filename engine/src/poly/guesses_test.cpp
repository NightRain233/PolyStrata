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

        // dcut_force_max overrides conf_cut.
        Guesses::set_dcut_force_max_for_test(1);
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

    // Opt-in Apple10 Tree16 Adaptive v2 ({4, 6, 8, 12}, uniform-W, calibrated ratios) vs legacy mode 1 ({4, 8, 12}).
    {
        struct Tree16AdaptGuard {
            ~Tree16AdaptGuard() { Guesses::set_tree16_adapt_override_for_test(-1); }
        } guard;

        using strata::poly::PolyTreeSpec16;
        using strata::poly::choose_tree16_bucket;
        using strata::poly::rebuild_poly_tree16_dfs;
        using strata::poly::select_and_prune_tree16_bucket;

        // Build a 12-node branching tree: spine 0->1->2->3->4->5, branches from 0 (6,7), 1 (8,9), 2 (10,11).
        int8_t raw_par12[12] = {-1, 0, 1, 2, 3, 4, 0, 0, 1, 1, 2, 2};
        PolyTreeSpec16 t12{};
        rebuild_poly_tree16_dfs(raw_par12, 12, &t12);
        int32_t tok12[12];
        for (int i = 0; i < 12; ++i) tok12[i] = 1000 + i;

        auto verify_dfs_invariants = [&](const PolyTreeSpec16& ts, const char* tag) {
            check(ts.n >= 2 && ts.n <= PolyTreeSpec16::kMaxN, tag, ts.n);
            check(ts.parent[0] == -1 && ts.depth[0] == 0 && ts.mask[0] == 1u && ts.anc[0][0] == 0, tag, ts.depth[0]);
            int nch[PolyTreeSpec16::kMaxN] = {};
            for (int b = 1; b < int(ts.n); ++b) {
                const int par = int(ts.parent[b]);
                check(par >= 0 && par < b, tag, par);
                check(int(ts.depth[b]) == int(ts.depth[par]) + 1, tag, ts.depth[b]);
                check(ts.mask[b] == uint16_t(ts.mask[par] | (1u << b)), tag, ts.mask[b]);
                check(int(ts.anc[b][ts.depth[b]]) == b, tag, ts.anc[b][ts.depth[b]]);
                ++nch[par];
            }
            int expected_bslots = 0;
            for (int b = 0; b < int(ts.n); ++b) {
                if (nch[b] >= 2) ++expected_bslots;
            }
            check(int(ts.max_branch_slot) == expected_bslots, tag, ts.max_branch_slot);
        };

        // (1) Default-OFF (mode == 0) and mode override transitions.
        Guesses::set_tree16_adapt_override_for_test(0);
        check(Guesses::tree16_adapt_mode() == 0 && !Guesses::tree16_adapt_enabled(),
              "tree16_adapt_mode(0): off", Guesses::tree16_adapt_mode());
        Guesses::set_tree16_adapt_override_for_test(1);
        check(Guesses::tree16_adapt_mode() == 1 && Guesses::tree16_adapt_enabled(),
              "tree16_adapt_mode(1): legacy enabled", Guesses::tree16_adapt_mode());
        Guesses::set_tree16_adapt_override_for_test(2);
        check(Guesses::tree16_adapt_mode() == 2 && Guesses::tree16_adapt_enabled(),
              "tree16_adapt_mode(2): v2 enabled", Guesses::tree16_adapt_mode());
        // Non-Metal build without override defaults to 0.
#if !defined(STRATA_GPU_METAL)
        Guesses::set_tree16_adapt_override_for_test(-1);
        check(Guesses::tree16_adapt_mode() == 0 && !Guesses::tree16_adapt_enabled(),
              "tree16_adapt_mode(-1) on non-Metal defaults to 0", Guesses::tree16_adapt_mode());
#endif

        // (2) Legacy mode == 1 preserves exact {13.8, 15.0, 16.3} priors, {1.00, 1.09, 1.18} scaling,
        // ignores B=6 as an anchor, and never selects B=6 across any max_allowed / confidence profile.
        {
            Guesses::set_tree16_adapt_override_for_test(1);
            Guesses g1;
            check(std::fabs(g1.tree16_bucket_ms(4) - 13.8) < 1e-9, "mode=1 prior B=4 is 13.8", g1.tree16_bucket_ms(4));
            check(std::fabs(g1.tree16_bucket_ms(8) - 15.0) < 1e-9, "mode=1 prior B=8 is 15.0", g1.tree16_bucket_ms(8));
            check(std::fabs(g1.tree16_bucket_ms(12) - 16.3) < 1e-9, "mode=1 prior B=12 is 16.3", g1.tree16_bucket_ms(12));

            // Even if B=6 was observed, mode=1 never uses B=6 as an anchor for {4, 8, 12}.
            g1.observe_tree16_bucket(6, 20.0, false, false);
            g1.observe_tree16_bucket(6, 20.0, false, false);
            check(g1.tree16_bucket_measured(6), "observe_tree16_bucket records B=6", g1.tree16_bucket_ms(6));
            check(std::fabs(g1.tree16_bucket_ms(4) - 13.8) < 1e-9 &&
                      std::fabs(g1.tree16_bucket_ms(8) - 15.0) < 1e-9 &&
                      std::fabs(g1.tree16_bucket_ms(12) - 16.3) < 1e-9,
                  "mode=1 ignores B=6 anchor when scaling {4,8,12}", g1.tree16_bucket_ms(8));

            // Scaling from measured B=8 uses legacy 1.00 : 1.09 : 1.18.
            g1.observe_tree16_bucket(8, 10.9, false, false);
            g1.observe_tree16_bucket(8, 10.9, false, false);
            check(std::fabs(g1.tree16_bucket_ms(4) - 10.0) < 1e-5 &&
                      std::fabs(g1.tree16_bucket_ms(12) - 11.8) < 1e-5,
                  "mode=1 scales from B=8 via 1.00:1.09:1.18", g1.tree16_bucket_ms(12));

            // Sweep max_allowed in [4..12]: mode=1 never emits 6.
            float p_med6[12] = {1.0f, 0.90f, 0.85f, 0.80f, 0.75f, 0.70f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
            for (int max_a = 4; max_a <= 12; ++max_a) {
                const int b = choose_tree16_bucket(t12, p_med6, max_a, g1);
                check(b == 4 || b == 8 || b == 12, "mode=1 never selects B=6 or unbucketed", b);
                check(b <= max_a, "mode=1 bucket respects max_allowed", b);
            }
            check(choose_tree16_bucket(t12, p_med6, 6, g1) == 4, "mode=1 max_allowed=6 falls back to 4",
                  choose_tree16_bucket(t12, p_med6, 6, g1));
            check(choose_tree16_bucket(t12, p_med6, 7, g1) == 4, "mode=1 max_allowed=7 falls back to 4",
                  choose_tree16_bucket(t12, p_med6, 7, g1));
        }

        // (3) Mode == 2 calibrated priors {13.0, 14.0, 15.1, 16.4} and ratio scaling 1.00 : 1.08 : 1.16 : 1.26.
        {
            Guesses::set_tree16_adapt_override_for_test(2);
            Guesses g2;
            check(std::fabs(g2.tree16_bucket_ms(4) - 13.0) < 1e-9, "mode=2 prior B=4 is 13.0", g2.tree16_bucket_ms(4));
            check(std::fabs(g2.tree16_bucket_ms(6) - 14.0) < 1e-9, "mode=2 prior B=6 is 14.0", g2.tree16_bucket_ms(6));
            check(std::fabs(g2.tree16_bucket_ms(8) - 15.1) < 1e-9, "mode=2 prior B=8 is 15.1", g2.tree16_bucket_ms(8));
            check(std::fabs(g2.tree16_bucket_ms(12) - 16.4) < 1e-9, "mode=2 prior B=12 is 16.4", g2.tree16_bucket_ms(12));

            // Spike / warmup / recorded / first-obs protection on B=6.
            g2.observe_tree16_bucket(6, 99.0, /*recorded=*/true, /*warmup=*/false);
            g2.observe_tree16_bucket(6, 99.0, /*recorded=*/false, /*warmup=*/true);
            g2.observe_tree16_bucket(6, 70.0, /*recorded=*/false, /*warmup=*/false);  // seen 0 -> 1, skipped
            check(g2.tree16_bucket_seen(6) == 1 && !g2.tree16_bucket_measured(6),
                  "mode=2 B=6 first obs skipped", g2.tree16_bucket_seen(6));
            g2.observe_tree16_bucket(6, 40.0, false, false);  // > 2x prior 14.0, skipped
            check(!g2.tree16_bucket_measured(6), "mode=2 B=6 >2x spike skipped", g2.tree16_bucket_ms(6));

            // Measure B=6 at 10.8 ms -> anchors B=4 (10.0), B=8 (11.6), B=12 (12.6) via 1.00:1.08:1.16:1.26.
            g2.observe_tree16_bucket(6, 10.8, false, false);
            check(g2.tree16_bucket_measured(6), "mode=2 B=6 measured after steady obs", g2.tree16_bucket_ms(6));
            check(std::fabs(g2.tree16_bucket_ms(4) - 10.0) < 1e-5 &&
                      std::fabs(g2.tree16_bucket_ms(6) - 10.8) < 1e-5 &&
                      std::fabs(g2.tree16_bucket_ms(8) - 11.6) < 1e-5 &&
                      std::fabs(g2.tree16_bucket_ms(12) - 12.6) < 1e-5,
                  "mode=2 scales {4,8,12} from B=6 anchor via 1.00:1.08:1.16:1.26", g2.tree16_bucket_ms(12));
        }

        // (4) Mode == 2 regime selection: cold-start anchor B=8, high -> B=12, medium -> B=6 (over 4 & 8),
        // low -> B=4, max_allowed=6 -> B=6, max_allowed=7 -> B=6 (never unbucketed 7).
        {
            Guesses::set_tree16_adapt_override_for_test(2);
            Guesses g_cold;

            // Medium-confidence profile peaking cleanly at 6 nodes:
            // Nodes 1..5 have strong cumulative probs (spine 0->1->2->3->4->5), nodes 6..11 are tiny.
            // exp_at[4] = 1 + 0.90 + 0.85 + 0.80 = 3.55 -> r4 = 3.55/13.0 = 0.2731
            // exp_at[6] = 3.55 + 0.75 + 0.70 = 5.00     -> r6 = 5.00/14.0 = 0.3571 (> 1.04 * r8 = 0.3457, > r4)
            // exp_at[8] = 5.00 + 0.01 + 0.01 = 5.02     -> r8 = 5.02/15.1 = 0.3325
            float p_med6[12] = {1.0f, 0.90f, 0.85f, 0.80f, 0.75f, 0.70f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};

            // Cold start (seen(8) == 0): must anchor on B=8 rather than immediately jumping to B=6 or B=4.
            check(choose_tree16_bucket(t12, p_med6, 12, g_cold) == 8,
                  "mode=2 cold start anchors on B=8", choose_tree16_bucket(t12, p_med6, 12, g_cold));

            // max_allowed=6 and max_allowed=7 when !has8 -> cleanly selects B=6 (never unbucketed 7!).
            check(choose_tree16_bucket(t12, p_med6, 6, g_cold) == 6,
                  "mode=2 max_allowed=6 -> B=6", choose_tree16_bucket(t12, p_med6, 6, g_cold));
            check(choose_tree16_bucket(t12, p_med6, 7, g_cold) == 6,
                  "mode=2 max_allowed=7 -> B=6 (never unbucketed 7)", choose_tree16_bucket(t12, p_med6, 7, g_cold));

            // After seeing B=8 once:
            g_cold.observe_tree16_bucket(8, 15.1, false, false);
            check(g_cold.tree16_bucket_seen(8) == 1, "mode=2 seen(8) == 1", g_cold.tree16_bucket_seen(8));

            // Medium-confidence selects B=6 distinctively over 4 and 8.
            const int b_med = choose_tree16_bucket(t12, p_med6, 12, g_cold);
            check(b_med == 6, "mode=2 medium-confidence selects B=6 over 4 and 8", b_med);

            // High-confidence selects B=12.
            // exp_at[8] = 1 + 7*0.60 = 5.20 -> r8 = 5.20/15.1 = 0.3444
            // exp_at[12] = 5.20 + 4*0.40 = 6.80 -> r12 = 6.80/16.4 = 0.4146 (> 1.03 * r8)
            float p_hi[12] = {1.0f, 0.60f, 0.60f, 0.60f, 0.60f, 0.60f, 0.60f, 0.60f, 0.40f, 0.40f, 0.40f, 0.40f};
            check(choose_tree16_bucket(t12, p_hi, 12, g_cold) == 12,
                  "mode=2 high-confidence selects B=12", choose_tree16_bucket(t12, p_hi, 12, g_cold));

            // Low-confidence selects B=4.
            // exp_at[4] = 1 + 0.35 + 0.15 + 0.05 = 1.55 -> r4 = 1.55/13.0 = 0.1192
            // exp_at[6] = 1.57 -> r6 = 1.57/14.0 = 0.1121
            // exp_at[8] = 1.59 -> r8 = 1.59/15.1 = 0.1053 (r4/r8 = 1.132 > 1.05, r4 > r6)
            float p_low[12] = {1.0f, 0.35f, 0.15f, 0.05f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
            check(choose_tree16_bucket(t12, p_low, 12, g_cold) == 4,
                  "mode=2 low-confidence selects B=4", choose_tree16_bucket(t12, p_low, 12, g_cold));

            // B=6 hysteresis check: unmeasured requires 1.04 vs r8, measured requires 1.01 vs r8.
            // exp_at[6] = 1 + 0.70 + 0.60 + 0.50 + 0.30 + 0.20 = 3.30 -> r6 = 3.30/14.0 = 0.23571
            // exp_at[8] = 3.30 + 0.10 + 0.08 = 3.48 -> r8 = 3.48/15.1 = 0.23046 -> r6/r8 = 1.0228 in (1.01, 1.04)
            // exp_at[4] = 1 + 0.70 + 0.60 + 0.50 = 2.80 -> r4 = 2.80/13.0 = 0.21538 (< r8)
            float p_hyst6[12] = {1.0f, 0.70f, 0.60f, 0.50f, 0.30f, 0.20f, 0.10f, 0.08f, 0.01f, 0.01f, 0.01f, 0.01f};
            check(choose_tree16_bucket(t12, p_hyst6, 12, g_cold) == 8,
                  "mode=2 B=6 unmeasured hysteresis (1.04) keeps B=8", choose_tree16_bucket(t12, p_hyst6, 12, g_cold));
            g_cold.observe_tree16_bucket(6, 14.0, false, false);
            g_cold.observe_tree16_bucket(6, 14.0, false, false);
            check(g_cold.tree16_bucket_measured(6), "mode=2 B=6 becomes measured", g_cold.tree16_bucket_ms(6));
            check(choose_tree16_bucket(t12, p_hyst6, 12, g_cold) == 6,
                  "mode=2 B=6 measured hysteresis (1.01) switches to B=6", choose_tree16_bucket(t12, p_hyst6, 12, g_cold));

            // Sweep all tn in {6, 8, 12, 16} and max_allowed in [4..16]: never emit unbucketed size.
            float p_sw[16];
            p_sw[0] = 1.0f;
            for (int i = 1; i < 16; ++i) p_sw[i] = 0.50f - 0.025f * float(i);
            for (int tn : {6, 8, 12, 16}) {
                int8_t rp[16] = {};
                rp[0] = -1;
                for (int i = 1; i < tn; ++i) rp[i] = int8_t((i - 1) / 2);
                PolyTreeSpec16 ts{};
                rebuild_poly_tree16_dfs(rp, tn, &ts);
                for (int max_a = 4; max_a <= 16; ++max_a) {
                    const int b = choose_tree16_bucket(ts, p_sw, max_a, g_cold);
                    check(b == 4 || b == 6 || b == 8 || b == 12, "mode=2 sweep emits only {4,6,8,12}", b);
                    check(b <= tn && b <= max_a, "mode=2 sweep respects min(tn, max_allowed)", b);
                }
            }
        }

        // (5) select_and_prune_tree16_bucket for B=6 produces a valid canonical DFS PolyTreeSpec16
        // with exact remapped parent->child tokens and probabilities (branching subtree).
        {
            Guesses::set_tree16_adapt_override_for_test(2);
            Guesses g2;
            g2.observe_tree16_bucket(8, 15.1, false, false);

            // Make a branching 6-node top set: root 0 + two children of 0 + child of each + branch.
            // Assign high probs to DFS indices 1, 2, 6, 7, 8 (so the 6 selected nodes include root 0 plus
            // branches off root 0 and node 1, exercising non-trivial DFS renumbering).
            float p_br6[12] = {1.0f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
            // Find children of root 0 in t12 and children of the first child of 0.
            int root_children[4] = {};
            int n_rc = 0;
            for (int b = 1; b < 12 && n_rc < 4; ++b) {
                if (t12.parent[b] == 0) root_children[n_rc++] = b;
            }
            check(n_rc >= 3, "t12 root has >= 3 children", n_rc);
            p_br6[root_children[0]] = 0.92f;
            p_br6[root_children[1]] = 0.82f;
            p_br6[root_children[2]] = 0.74f;
            int child_of_c0[4] = {};
            int n_c0 = 0;
            for (int b = 1; b < 12 && n_c0 < 4; ++b) {
                if (t12.parent[b] == root_children[0]) child_of_c0[n_c0++] = b;
            }
            check(n_c0 >= 2, "t12 first child has >= 2 children", n_c0);
            p_br6[child_of_c0[0]] = 0.86f;
            p_br6[child_of_c0[1]] = 0.78f;

            PolyTreeSpec16 pruned{};
            int32_t out_d[16] = {};
            float out_dp[16] = {};
            int out_t = 0;
            const PolyTreeSpec16* sel =
                select_and_prune_tree16_bucket(t12, tok12, p_br6, 12, g2, pruned, out_d, out_dp, out_t);
            check(sel == &pruned && out_t == 6, "mode=2 select_and_prune_tree16_bucket builds B=6 pruned tree", out_t);
            verify_dfs_invariants(*sel, "pruned_B6_branching");
            check(sel->is_linear == 0 && sel->max_branch_slot >= 2,
                  "pruned B=6 tree preserves branching structure", sel->max_branch_slot);

            // Verify every remapped node has exact parent->child edge and exact probability from t12.
            bool seen_orig[12] = {};
            seen_orig[0] = true;
            for (int b = 1; b < out_t; ++b) {
                const int32_t ctok = out_d[b - 1];
                const int orig_c = ctok - 1000;
                check(orig_c >= 1 && orig_c < 12 && !seen_orig[orig_c],
                      "pruned B=6 remapped token is valid and unique", orig_c);
                seen_orig[orig_c] = true;
                const int par = int(sel->parent[b]);
                const int32_t ptok = (par == 0) ? tok12[0] : out_d[par - 1];
                const int orig_p = int(t12.parent[orig_c]);
                check(orig_p >= 0 && tok12[orig_p] == ptok, "pruned B=6 preserves exact parent->child edge", b);
                check(std::fabs(out_dp[b - 1] - p_br6[orig_c]) < 1e-6f,
                      "pruned B=6 preserves exact node probability", out_dp[b - 1] - p_br6[orig_c]);
            }
            check(seen_orig[root_children[0]] && seen_orig[root_children[1]] && seen_orig[root_children[2]] &&
                      seen_orig[child_of_c0[0]] && seen_orig[child_of_c0[1]],
                  "pruned B=6 contains exact top-5 high-prob nodes", 1.0);
        }

        // (6) Hostile inputs: NaN/Inf/negative probs, tn < 4, max_allowed < 4, null pointers fail closed cleanly.
        {
            Guesses::set_tree16_adapt_override_for_test(2);
            Guesses g2;
            g2.observe_tree16_bucket(8, 15.1, false, false);

            const float qnan = std::numeric_limits<float>::quiet_NaN();
            const float inf = std::numeric_limits<float>::infinity();
            float p_hostile[12] = {1.0f, qnan, inf, -inf, -0.5f, qnan, 0.0f, qnan, -1.0f, inf, qnan, -2.0f};
            PolyTreeSpec16 pruned{};
            int32_t out_d[16] = {};
            float out_dp[16] = {};
            int out_t = 0;

            const int b_nan = choose_tree16_bucket(t12, p_hostile, 12, g2);
            check(b_nan == 4 || b_nan == 6 || b_nan == 8 || b_nan == 12,
                  "mode=2 NaN/Inf probs still yield valid bucket without NaN crash", b_nan);
            const PolyTreeSpec16* sel_nan =
                select_and_prune_tree16_bucket(t12, tok12, p_hostile, 12, g2, pruned, out_d, out_dp, out_t);
            check(sel_nan != nullptr && out_t == b_nan, "mode=2 select_and_prune handles NaN/Inf probs cleanly", out_t);
            verify_dfs_invariants(*sel_nan, "pruned_hostile_nan");

            // tn < 4 fails closed (returns nullptr from select_and_prune; choose_tree16_bucket falls back cleanly).
            int8_t rp3[3] = {-1, 0, 1};
            PolyTreeSpec16 t3{};
            rebuild_poly_tree16_dfs(rp3, 3, &t3);
            float p3[3] = {1.0f, 0.9f, 0.8f};
            int32_t tok3[3] = {1, 2, 3};
            check(choose_tree16_bucket(t3, p3, 12, g2) == 3, "choose_tree16_bucket tn=3 <= max_allowed returns 3",
                  choose_tree16_bucket(t3, p3, 12, g2));
            check(choose_tree16_bucket(t3, p3, 2, g2) == 0, "choose_tree16_bucket tn=3 > max_allowed=2 returns 0",
                  choose_tree16_bucket(t3, p3, 2, g2));
            check(select_and_prune_tree16_bucket(t3, tok3, p3, 12, g2, pruned, out_d, out_dp, out_t) == nullptr,
                  "select_and_prune_tree16_bucket tn<4 fails closed (nullptr)", 0.0);

            // max_allowed < 4 fails closed cleanly.
            check(choose_tree16_bucket(t12, p_hostile, 3, g2) == 0, "choose_tree16_bucket max_allowed=3 returns 0",
                  choose_tree16_bucket(t12, p_hostile, 3, g2));
            check(choose_tree16_bucket(t12, p_hostile, 0, g2) == 0, "choose_tree16_bucket max_allowed=0 returns 0",
                  choose_tree16_bucket(t12, p_hostile, 0, g2));
            check(choose_tree16_bucket(t12, p_hostile, -5, g2) == 0, "choose_tree16_bucket max_allowed=-5 returns 0",
                  choose_tree16_bucket(t12, p_hostile, -5, g2));
            check(select_and_prune_tree16_bucket(t12, tok12, p_hostile, 3, g2, pruned, out_d, out_dp, out_t) == nullptr,
                  "select_and_prune_tree16_bucket max_allowed<4 fails closed (nullptr)", 0.0);

            // Null pointers fail closed cleanly.
            check(choose_tree16_bucket(t12, nullptr, 12, g2) == 0, "choose_tree16_bucket nullptr probs -> 0", 0.0);
            check(select_and_prune_tree16_bucket(t12, nullptr, p_hostile, 12, g2, pruned, out_d, out_dp, out_t) ==
                      nullptr,
                  "select_and_prune_tree16_bucket nullptr bt_tok -> nullptr", 0.0);
            check(select_and_prune_tree16_bucket(t12, tok12, nullptr, 12, g2, pruned, out_d, out_dp, out_t) == nullptr,
                  "select_and_prune_tree16_bucket nullptr bt_prob -> nullptr", 0.0);
            check(select_and_prune_tree16_bucket(t12, tok12, p_hostile, 12, g2, pruned, nullptr, out_dp, out_t) ==
                      nullptr,
                  "select_and_prune_tree16_bucket nullptr out_d -> nullptr", 0.0);
            check(select_and_prune_tree16_bucket(t12, tok12, p_hostile, 12, g2, pruned, out_d, nullptr, out_t) ==
                      nullptr,
                  "select_and_prune_tree16_bucket nullptr out_dp -> nullptr", 0.0);

            // observe_tree16_bucket ignores NaN/Inf/<=0.1/invalid bucket sizes.
            g2.observe_tree16_bucket(6, qnan, false, false);
            g2.observe_tree16_bucket(6, inf, false, false);
            g2.observe_tree16_bucket(6, 0.05, false, false);
            g2.observe_tree16_bucket(7, 14.0, false, false);
            check(g2.tree16_bucket_seen(6) == 0 && !g2.tree16_bucket_measured(6),
                  "observe_tree16_bucket ignores hostile round_ms", g2.tree16_bucket_seen(6));
            check(g2.tree16_bucket_seen(7) == 0 && !g2.tree16_bucket_measured(7),
                  "observe_tree16_bucket ignores invalid bucket 7", g2.tree16_bucket_seen(7));
        }
    }
    std::printf("guesses_test: %d checks passed\n", checks);
    return 0;
}
#endif
