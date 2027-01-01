// src/poly/cuda_h2d_probe_test.cpp - Pure host unit tests for Cold-WDDM P8 PCIe H2D probe policy
// and RAII pipelined H2D wake-kick runner.
#include "cuda_h2d_probe.hpp"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

bool near(double actual, double expected, double tol = 1e-6) {
    return std::isfinite(actual) && std::fabs(actual - expected) <= tol;
}

double sec_for_gbps(size_t probe_bytes, double gbps) {
    return static_cast<double>(probe_bytes) / (gbps * 1e9);
}

void test_default_config() {
    using namespace strata::poly;

    const H2dProbeConfig cfg{};
    check(cfg.probe_bytes == (size_t(16) << 20), "default probe_bytes == 16 MiB");
    check(cfg.initial_warmup == 2 && cfg.initial_timed == 3 && cfg.warm_extra_timed == 2,
          "default warm burst layout == 2 + 3 + 2 (7 total)");
    check(near(cfg.warm_threshold_gbps, 10.0), "default warm_threshold_gbps == 10.0");
    check(cfg.max_wake_rounds == 6, "default max_wake_rounds == 6");
    check(cfg.wake_pipe_copies == 8, "default wake_pipe_copies == 8");
    check(cfg.wake_bursts_per_round == 4, "default wake_bursts_per_round == 4");
    check(near(cfg.max_total_wake_ms, 600.0), "default max_total_wake_ms == 600.0");
    check(near(cfg.plateau_ratio, 0.85), "default plateau_ratio == 0.85");
}

void test_warm_fast_paths() {
    using namespace strata::poly;

    // Warm Gen 5 (26.0 GB/s): 0 wake kicks, exact 7 bursts, returns peak.
    // Warmup bursts report a huge fake speed (80.0 GB/s) that MUST be ignored.
    {
        const H2dProbeConfig cfg{};
        const std::vector<double> gbps_seq = {80.0, 80.0, 24.5, 25.2, 25.8, 26.0, 25.7};
        size_t idx = 0;
        int kicks = 0;
        int elapsed_calls = 0;
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double {
                const double g = idx < gbps_seq.size() ? gbps_seq[idx] : gbps_seq.back();
                ++idx;
                return sec_for_gbps(cfg.probe_bytes, g);
            },
            [&]() -> bool {
                ++kicks;
                return true;
            },
            [&]() -> double {
                ++elapsed_calls;
                return 0.0;
            });
        check(near(res, 26.0), "warm Gen 5: returns peak 26.0 GB/s (ignoring warmup 80.0)");
        check(idx == 7, "warm Gen 5: executes exact 7 bursts (2 warmup + 3 initial + 2 extra)");
        check(kicks == 0, "warm Gen 5: 0 wake kicks");
        check(elapsed_calls == 0, "warm Gen 5: elapsed_ms never polled");
    }

    // Warm Gen 4 (14.2 GB/s): 0 wake kicks, exact 7 bursts, returns peak.
    {
        const H2dProbeConfig cfg{};
        const std::vector<double> gbps_seq = {13.5, 13.8, 13.9, 14.2, 14.0, 14.1, 13.9};
        size_t idx = 0;
        int kicks = 0;
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double {
                const double g = idx < gbps_seq.size() ? gbps_seq[idx] : gbps_seq.back();
                ++idx;
                return sec_for_gbps(cfg.probe_bytes, g);
            },
            [&]() -> bool {
                ++kicks;
                return true;
            },
            [&]() -> double { return 0.0; });
        check(near(res, 14.2), "warm Gen 4: returns peak 14.2 GB/s");
        check(idx == 7, "warm Gen 4: executes exact 7 bursts");
        check(kicks == 0, "warm Gen 4: 0 wake kicks");
    }
}

void test_cold_p8_ramp_settles_at_plateau() {
    using namespace strata::poly;

    // Cold P8 ramp: 1.6 -> 1.6 -> 3.3 -> 12.5 (mid-ramp) -> 25.8 -> 26.0 GB/s.
    // Must NOT latch mid-ramp 12.5 GB/s; must run confirmation rounds until steady 26.0 plateau.
    {
        const H2dProbeConfig cfg{};
        const std::vector<double> gbps_seq = {
            // Initial: 2 warmup + 3 timed (best = 3.3 < 10.0)
            1.6, 1.6, 1.6, 1.6, 3.3,
            // Wake round 0: crosses threshold at mid-ramp 12.5 GB/s (prev_best = 3.3 < 10.0 -> continue)
            3.3, 6.4, 12.5, 12.5,
            // Wake round 1: ramps to full Gen 5 26.0 GB/s (prev_best 12.5 < 26.0 * 0.85 -> confirm)
            18.0, 25.8, 26.0, 25.9,
            // Wake round 2: steady plateau at 26.0 GB/s (prev_best 26.0 >= 26.0 * 0.85 -> break!)
            25.9, 26.0, 25.8, 26.0,
            // Wake round 3+ (must not run because plateau confirmed on round 2)
            30.0, 30.0, 30.0, 30.0,
        };
        size_t idx = 0;
        int kicks = 0;
        double wake_ms = 0.0;
        bool in_wake = false;
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double {
                const double g = idx < gbps_seq.size() ? gbps_seq[idx] : gbps_seq.back();
                ++idx;
                const double sec = sec_for_gbps(cfg.probe_bytes, g);
                if (in_wake) wake_ms += sec * 1000.0;
                return sec;
            },
            [&]() -> bool {
                in_wake = true;
                ++kicks;
                wake_ms += 10.0;
                return true;
            },
            [&]() -> double { return wake_ms; });
        check(near(res, 26.0), "cold P8 ramp: latches full Gen 5 26.0 GB/s (not mid-ramp 12.5)");
        check(kicks == 3, "cold P8 ramp: stops after 3 rounds once plateau confirmed");
        check(idx == 5 + 3 * 4, "cold P8 ramp: exact burst count 5 initial + 12 wake bursts");
        check(wake_ms < cfg.max_total_wake_ms, "cold P8 ramp: finishes well under 600 ms budget");
    }

    // Real-hardware H1b flat-then-jump trace: stays flat at Gen 1 (1.6 GB/s) for 2 full wake
    // rounds (~250 ms WDDM PCIe ASPM retrain hysteresis), then jumps Gen 2 -> Gen 5 (1.8 -> 23.5 -> 25.0).
    // Must NOT early-stop below warm_threshold_gbps!
    {
        const H2dProbeConfig cfg{};
        const std::vector<double> gbps_seq = {
            // Initial: deep P8 Gen 1 (1.6 GB/s)
            1.6, 1.6, 1.6, 1.6, 1.6,
            // Wake round 0: still flat at Gen 1 (1.6 GB/s)
            1.6, 1.6, 1.6, 1.6,
            // Wake round 1: still flat at Gen 1 (1.6 GB/s, ~250 ms total wake)
            1.6, 1.6, 1.6, 1.6,
            // Wake round 2: PCIe retrains Gen 1 -> Gen 2 -> Gen 5 (1.8 -> 23.5 -> 24.4 GB/s)
            1.8, 12.0, 23.5, 24.4,
            // Wake round 3: confirmation round settles at Gen 5 plateau (25.0 GB/s) -> break!
            24.8, 25.0, 24.9, 25.0,
            // Wake round 4+ (must not run)
            30.0, 30.0, 30.0, 30.0,
        };
        const double kick_ms_by_round[] = {84.0, 84.0, 75.0, 5.5, 5.5, 5.5};
        size_t idx = 0;
        int kicks = 0;
        double wake_ms = 0.0;
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double {
                const double g = idx < gbps_seq.size() ? gbps_seq[idx] : gbps_seq.back();
                ++idx;
                const double sec = sec_for_gbps(cfg.probe_bytes, g);
                if (kicks > 0) wake_ms += sec * 1000.0;
                return sec;
            },
            [&]() -> bool {
                wake_ms += kick_ms_by_round[kicks < 6 ? kicks : 5];
                ++kicks;
                return true;
            },
            [&]() -> double { return wake_ms; });
        check(near(res, 25.0), "H1b flat-then-jump trace: wakes past 2 flat Gen 1 rounds to 25.0 GB/s");
        check(kicks == 4, "H1b flat-then-jump trace: 2 flat + 1 jump + 1 confirmation round (skips rounds 5-6)");
        check(idx == 5 + 4 * 4, "H1b flat-then-jump trace: exact 21 bursts");
        check(wake_ms < cfg.max_total_wake_ms, "H1b flat-then-jump trace: finishes under 600 ms budget");
    }

    // Fast wake: jumps from 1.6 to 26.0 in round 0, confirms flat 25.9 in round 1 -> 2 rounds total.
    {
        const H2dProbeConfig cfg{};
        const std::vector<double> gbps_seq = {
            1.6, 1.6, 1.6, 1.6, 1.6,
            12.5, 25.8, 26.0, 26.0,
            25.9, 25.9, 25.8, 25.9,
        };
        size_t idx = 0;
        int kicks = 0;
        double wake_ms = 0.0;
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double {
                const double g = idx < gbps_seq.size() ? gbps_seq[idx] : 25.9;
                ++idx;
                const double sec = sec_for_gbps(cfg.probe_bytes, g);
                if (kicks > 0) wake_ms += sec * 1000.0;
                return sec;
            },
            [&]() -> bool {
                ++kicks;
                return true;
            },
            [&]() -> double { return wake_ms; });
        check(near(res, 26.0), "fast wake: latches 26.0 GB/s");
        check(kicks == 2, "fast wake: 1 wake round + 1 confirmation round");
        check(idx == 5 + 8, "fast wake: exact 13 bursts");
    }

    // Transient preemption dip during confirmation round does not prematurely confirm plateau.
    {
        const H2dProbeConfig cfg{};
        const std::vector<double> gbps_seq = {
            1.6, 1.6, 1.6, 1.6, 1.6,
            // Round 0: crosses threshold at 12.5
            3.3, 6.0, 12.5, 12.5,
            // Round 1: OS preemption dip to 8.0 (< 10.0 threshold) -> must NOT confirm 12.5
            8.0, 8.0, 8.0, 8.0,
            // Round 2: recovers and reaches Gen 5 26.0
            25.5, 26.0, 25.8, 26.0,
            // Round 3: confirms 26.0 plateau
            25.9, 26.0, 26.0, 25.9,
        };
        size_t idx = 0;
        int kicks = 0;
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double {
                const double g = idx < gbps_seq.size() ? gbps_seq[idx] : 26.0;
                ++idx;
                return sec_for_gbps(cfg.probe_bytes, g);
            },
            [&]() -> bool {
                ++kicks;
                return true;
            },
            [&]() -> double { return 10.0 * static_cast<double>(kicks); });
        check(near(res, 26.0), "transient dip: recovers to 26.0 GB/s instead of locking 12.5");
        check(kicks == 4, "transient dip: uses confirmation rounds to settle at 26.0");
    }
}

void test_slow_egpu_and_wake_budget() {
    using namespace strata::poly;

    // Constant 3.2 GB/s eGPU: 6 rounds of (8 pipe copies + 4 bursts) = ~378 ms <= 600 ms budget, returns 3.2 GB/s.
    {
        const H2dProbeConfig cfg{};
        size_t bursts = 0;
        int kicks = 0;
        double wake_ms = 0.0;
        const double sec = sec_for_gbps(cfg.probe_bytes, 3.2);
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double {
                ++bursts;
                if (kicks > 0) wake_ms += sec * 1000.0;
                return sec;
            },
            [&]() -> bool {
                ++kicks;
                wake_ms += static_cast<double>(cfg.wake_pipe_copies) * sec * 1000.0;
                return true;
            },
            [&]() -> double { return wake_ms; });
        check(near(res, 3.2), "slow eGPU 3.2 GB/s: returns 3.2 GB/s");
        check(kicks == cfg.max_wake_rounds, "slow eGPU 3.2 GB/s: runs at most max_wake_rounds (6)");
        check(bursts == static_cast<size_t>(cfg.initial_warmup + cfg.initial_timed +
                                            cfg.max_wake_rounds * cfg.wake_bursts_per_round),
              "slow eGPU 3.2 GB/s: exact total burst count (5 + 6*4 = 29)");
        check(wake_ms <= cfg.max_total_wake_ms, "slow eGPU 3.2 GB/s: wake time <= 600 ms budget");
    }

    // Ultra-slow link (0.25 GB/s -> ~67.1 ms/burst) hits 600 ms budget mid-round and stops early.
    {
        const H2dProbeConfig cfg{};
        size_t bursts = 0;
        int kicks = 0;
        double wake_ms = 0.0;
        const double sec = sec_for_gbps(cfg.probe_bytes, 0.25);  // ~67.108864 ms
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double {
                ++bursts;
                if (kicks > 0) wake_ms += sec * 1000.0;
                return sec;
            },
            [&]() -> bool {
                ++kicks;
                wake_ms += 5.0;
                return true;
            },
            [&]() -> double { return wake_ms; });
        // Round 0: 5 + 4*67.11 = 273.44 ms (< 600)
        // Round 1: 273.44 + 5 + 4*67.11 = 546.87 ms (< 600)
        // Round 2: 546.87 + 5 + 1*67.11 = 618.98 ms (>= 600 after burst 0 -> stops mid-round!)
        check(near(res, 0.25), "ultra-slow 0.25 GB/s: returns 0.25 GB/s");
        check(kicks == 3, "ultra-slow 0.25 GB/s: stops on round 3 due to 600 ms budget");
        check(bursts == 5 + 4 + 4 + 1, "ultra-slow 0.25 GB/s: aborts round early once elapsed_ms >= 600 ms");
    }

    // Over-budget after kick on still-slow link (< warm_threshold_gbps): runs exactly 1 burst then stops.
    {
        const H2dProbeConfig cfg{};
        size_t bursts = 0;
        int kicks = 0;
        double wake_ms = 0.0;
        const double sec = sec_for_gbps(cfg.probe_bytes, 3.2);
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double {
                ++bursts;
                return sec;
            },
            [&]() -> bool {
                ++kicks;
                wake_ms = cfg.max_total_wake_ms + 5.0;
                return true;
            },
            [&]() -> double { return wake_ms; });
        check(near(res, 3.2), "over-budget after kick (slow): still returns valid 3.2 GB/s");
        check(kicks == 1, "over-budget after kick (slow): stops after 1 round");
        check(bursts == 5 + 1, "over-budget after kick (slow): runs exactly 1 burst in round then stops");
    }

    // Over-budget after kick when link JUST woke up (>= warm_threshold_gbps on burst 0):
    // finishes the remaining wake_bursts_per_round bursts (< 2 ms at Gen 5) to capture true peak!
    {
        const H2dProbeConfig cfg{};
        const std::vector<double> gbps_seq = {
            // Initial: cold Gen 1 (1.6 GB/s)
            1.6, 1.6, 1.6, 1.6, 1.6,
            // Wake round 0 bursts (elapsed already >= 600 ms after kick):
            // burst 0 jumps to 23.5 (>= 10.0), so bursts 1..3 MUST still run to latch 25.4 GB/s!
            23.5, 24.8, 25.4, 25.1,
        };
        size_t idx = 0;
        int kicks = 0;
        double wake_ms = 0.0;
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double {
                const double g = idx < gbps_seq.size() ? gbps_seq[idx] : gbps_seq.back();
                ++idx;
                return sec_for_gbps(cfg.probe_bytes, g);
            },
            [&]() -> bool {
                ++kicks;
                wake_ms = cfg.max_total_wake_ms + 5.0;
                return true;
            },
            [&]() -> double { return wake_ms; });
        check(near(res, 25.4), "over-budget after kick (woke Gen 5): finishes round and latches 25.4 GB/s");
        check(kicks == 1, "over-budget after kick (woke Gen 5): does not start another round");
        check(idx == 5 + 4, "over-budget after kick (woke Gen 5): completes all 4 bursts in the round");
    }

    // Already at/over budget or non-finite elapsed_ms before round 0: 0 wake kicks.
    {
        const H2dProbeConfig cfg{};
        const double sec = sec_for_gbps(cfg.probe_bytes, 3.2);
        int kicks_over = 0;
        const double r_over = run_h2d_probe_policy(
            cfg,
            [&]() -> double { return sec; },
            [&]() -> bool {
                ++kicks_over;
                return true;
            },
            [&]() -> double { return cfg.max_total_wake_ms; });
        check(near(r_over, 3.2) && kicks_over == 0, "elapsed_ms == budget before wake: 0 kicks, returns 3.2");

        int kicks_nan = 0;
        const double r_nan = run_h2d_probe_policy(
            cfg,
            [&]() -> double { return sec; },
            [&]() -> bool {
                ++kicks_nan;
                return true;
            },
            [&]() -> double { return std::numeric_limits<double>::quiet_NaN(); });
        check(near(r_nan, 3.2) && kicks_nan == 0, "NaN elapsed_ms: fail-safe 0 kicks, returns 3.2");
    }
}

void test_fatal_errors_abort_immediately() {
    using namespace strata::poly;

    const H2dProbeConfig cfg{};
    const double fast_sec = sec_for_gbps(cfg.probe_bytes, 26.0);
    const double slow_sec = sec_for_gbps(cfg.probe_bytes, 1.6);

    // Fatal error during initial warmup.
    {
        size_t bursts = 0;
        int kicks = 0;
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double {
                ++bursts;
                return -1.0;
            },
            [&]() -> bool {
                ++kicks;
                return true;
            },
            [&]() -> double { return 0.0; });
        check(res == 0.0 && bursts == 1 && kicks == 0, "fatal error in warmup: immediate 0.0 after 1 burst");
    }

    // Fatal error during initial timed (burst index 3 -> 4th call).
    {
        size_t bursts = 0;
        int kicks = 0;
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double {
                ++bursts;
                return bursts == 4 ? -1.0 : fast_sec;
            },
            [&]() -> bool {
                ++kicks;
                return true;
            },
            [&]() -> double { return 0.0; });
        check(res == 0.0 && bursts == 4 && kicks == 0, "fatal error in initial timed: immediate 0.0");
    }

    // Fatal error during warm extra timed (burst index 5 -> 6th call).
    {
        size_t bursts = 0;
        int kicks = 0;
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double {
                ++bursts;
                return bursts == 6 ? -1.0 : fast_sec;
            },
            [&]() -> bool {
                ++kicks;
                return true;
            },
            [&]() -> double { return 0.0; });
        check(res == 0.0 && bursts == 6 && kicks == 0, "fatal error in warm extra timed: immediate 0.0");
    }

    // Fatal error during wake kick.
    {
        size_t bursts = 0;
        int kicks = 0;
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double {
                ++bursts;
                return slow_sec;
            },
            [&]() -> bool {
                ++kicks;
                return false;
            },
            [&]() -> double { return 0.0; });
        check(res == 0.0 && bursts == 5 && kicks == 1, "fatal error in wake kick: immediate 0.0");
    }

    // Fatal error during wake burst (2nd burst of round 0 -> 7th total burst).
    {
        size_t bursts = 0;
        int kicks = 0;
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double {
                ++bursts;
                return bursts == 7 ? -1.0 : slow_sec;
            },
            [&]() -> bool {
                ++kicks;
                return true;
            },
            [&]() -> double { return 0.0; });
        check(res == 0.0 && bursts == 7 && kicks == 1, "fatal error in wake burst: immediate 0.0");
    }
}

void test_invalid_durations_skipped_safely() {
    using namespace strata::poly;

    const H2dProbeConfig cfg{};
    const double kNan = std::numeric_limits<double>::quiet_NaN();
    const double kInf = std::numeric_limits<double>::infinity();
    const double fast_sec = sec_for_gbps(cfg.probe_bytes, 26.0);
    const double slow_sec = sec_for_gbps(cfg.probe_bytes, 2.0);

    // All invalid timed samples (0.0, NaN, +Inf): returns 0.0 (not Inf/NaN), 0 wake kicks.
    {
        const std::vector<double> secs = {0.0, kNan, 0.0, kNan, kInf};
        size_t idx = 0;
        int kicks = 0;
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double { return idx < secs.size() ? secs[idx++] : 0.0; },
            [&]() -> bool {
                ++kicks;
                return true;
            },
            [&]() -> double { return 0.0; });
        check(std::isfinite(res) && res == 0.0 && idx == 5 && kicks == 0,
              "all invalid durations (0.0, NaN, +Inf): returns finite 0.0 with 0 kicks");
    }

    // Subnormal positive duration causing gbps overflow to +Inf is also skipped safely.
    {
        const std::vector<double> secs = {fast_sec, fast_sec, 1e-320, kNan, fast_sec, 0.0, kInf};
        size_t idx = 0;
        int kicks = 0;
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double { return idx < secs.size() ? secs[idx++] : fast_sec; },
            [&]() -> bool {
                ++kicks;
                return true;
            },
            [&]() -> double { return 0.0; });
        check(near(res, 26.0) && idx == 7 && kicks == 0,
              "mixed invalid (0.0, NaN, +Inf, subnormal) + 26.0 GB/s: skipped safely, returns 26.0");
    }

    // Invalid samples inside cold wake round are skipped while valid wake samples succeed.
    {
        const std::vector<double> secs = {
            // Initial: 2 warmup + 3 timed (slow 2.0 GB/s)
            slow_sec, slow_sec, slow_sec, 0.0, kNan,
            // Wake round 0: invalid samples + 26.0 GB/s
            0.0, kNan, kInf, fast_sec,
            // Wake round 1: confirm 26.0 GB/s
            fast_sec, 0.0, fast_sec, kInf,
        };
        size_t idx = 0;
        int kicks = 0;
        const double res = run_h2d_probe_policy(
            cfg,
            [&]() -> double { return idx < secs.size() ? secs[idx++] : fast_sec; },
            [&]() -> bool {
                ++kicks;
                return true;
            },
            [&]() -> double { return 10.0 * static_cast<double>(kicks); });
        check(near(res, 26.0) && kicks == 2,
              "invalid durations inside cold wake rounds: skipped safely, settles at 26.0 GB/s");
    }
}

void test_invalid_and_edge_configs() {
    using namespace strata::poly;

    const double kNan = std::numeric_limits<double>::quiet_NaN();
    const double kInf = std::numeric_limits<double>::infinity();

    auto assert_rejected = [&](const H2dProbeConfig& bad_cfg, const char* msg) {
        size_t calls = 0;
        int kicks = 0;
        const double res = run_h2d_probe_policy(
            bad_cfg,
            [&]() -> double {
                ++calls;
                return 0.001;
            },
            [&]() -> bool {
                ++kicks;
                return true;
            },
            [&]() -> double { return 0.0; });
        check(res == 0.0 && calls == 0 && kicks == 0, msg);
    };

    {
        H2dProbeConfig c{};
        c.probe_bytes = 0;
        assert_rejected(c, "probe_bytes == 0 rejected with 0 calls");
    }
    {
        H2dProbeConfig c{};
        c.initial_warmup = -1;
        assert_rejected(c, "negative initial_warmup rejected");
    }
    {
        H2dProbeConfig c{};
        c.initial_timed = 0;
        assert_rejected(c, "initial_timed == 0 rejected");
    }
    {
        H2dProbeConfig c{};
        c.warm_extra_timed = -1;
        assert_rejected(c, "negative warm_extra_timed rejected");
    }
    {
        H2dProbeConfig c{};
        c.max_wake_rounds = -1;
        assert_rejected(c, "negative max_wake_rounds rejected");
    }
    {
        H2dProbeConfig c{};
        c.wake_pipe_copies = 0;
        assert_rejected(c, "wake_pipe_copies == 0 rejected");
    }
    {
        H2dProbeConfig c{};
        c.wake_pipe_copies = -2;
        assert_rejected(c, "negative wake_pipe_copies rejected");
    }
    {
        H2dProbeConfig c{};
        c.wake_bursts_per_round = -1;
        assert_rejected(c, "negative wake_bursts_per_round rejected");
    }
    {
        H2dProbeConfig c{};
        c.warm_threshold_gbps = 0.0;
        assert_rejected(c, "warm_threshold_gbps <= 0 rejected");
    }
    {
        H2dProbeConfig c{};
        c.warm_threshold_gbps = kNan;
        assert_rejected(c, "NaN warm_threshold_gbps rejected");
    }
    {
        H2dProbeConfig c{};
        c.max_total_wake_ms = -1.0;
        assert_rejected(c, "negative max_total_wake_ms rejected");
    }
    {
        H2dProbeConfig c{};
        c.max_total_wake_ms = kInf;
        assert_rejected(c, "+Inf max_total_wake_ms rejected");
    }
    {
        H2dProbeConfig c{};
        c.plateau_ratio = 0.0;
        assert_rejected(c, "plateau_ratio <= 0 rejected");
    }
    {
        H2dProbeConfig c{};
        c.plateau_ratio = 1.05;
        assert_rejected(c, "plateau_ratio > 1.0 rejected");
    }

    // Valid edge config: max_wake_rounds == 0 skips wake loop cleanly.
    {
        H2dProbeConfig c{};
        c.max_wake_rounds = 0;
        size_t calls = 0;
        int kicks = 0;
        const double sec = sec_for_gbps(c.probe_bytes, 2.5);
        const double res = run_h2d_probe_policy(
            c,
            [&]() -> double {
                ++calls;
                return sec;
            },
            [&]() -> bool {
                ++kicks;
                return true;
            },
            [&]() -> double { return 0.0; });
        check(near(res, 2.5) && calls == 5 && kicks == 0,
              "max_wake_rounds == 0: returns initial 2.5 GB/s with 0 kicks");
    }

    // Valid edge config: wake_bursts_per_round == 0 does not emit spurious wake kicks.
    {
        H2dProbeConfig c{};
        c.wake_bursts_per_round = 0;
        size_t calls = 0;
        int kicks = 0;
        const double sec = sec_for_gbps(c.probe_bytes, 2.5);
        const double res = run_h2d_probe_policy(
            c,
            [&]() -> double {
                ++calls;
                return sec;
            },
            [&]() -> bool {
                ++kicks;
                return true;
            },
            [&]() -> double { return 0.0; });
        check(near(res, 2.5) && calls == 5 && kicks == 0,
              "wake_bursts_per_round == 0: returns initial 2.5 GB/s with 0 kicks");
    }
}

struct MockStreamOps {
    int host_allocs = 0;
    int host_frees = 0;
    int dev_allocs = 0;
    int dev_frees = 0;
    int copies = 0;
    int syncs = 0;
    int clear_errors = 0;
    int inflight_copies = 0;
    std::vector<int> synced_batch_sizes;

    bool fail_host_alloc = false;
    bool fail_dev_alloc = false;
    int fail_copy_on = -1;
    int fail_sync_on = -1;

    double now_sec = 0.0;
    std::vector<double> copy_dt_seq;
    size_t copy_idx = 0;

    bool alloc_host(void** p, size_t n) noexcept {
        if (fail_host_alloc) return false;
        *p = std::malloc(n);
        if (!*p) return false;
        ++host_allocs;
        return true;
    }
    void free_host(void* p) noexcept {
        if (p) {
            ++host_frees;
            std::free(p);
        }
    }
    bool alloc_dev(void** p, size_t n) noexcept {
        if (fail_dev_alloc) return false;
        *p = std::malloc(n);
        if (!*p) return false;
        ++dev_allocs;
        return true;
    }
    void free_dev(void* p) noexcept {
        if (p) {
            ++dev_frees;
            std::free(p);
        }
    }
    bool memcpy_h2d_async(void*, const void*, size_t) noexcept {
        ++copies;
        if (fail_copy_on == copies) return false;
        ++inflight_copies;
        const double dt = copy_idx < copy_dt_seq.size()
                              ? copy_dt_seq[copy_idx++]
                              : (copy_dt_seq.empty() ? 0.001 : copy_dt_seq.back());
        now_sec += dt;
        return true;
    }
    bool sync_stream() noexcept {
        ++syncs;
        synced_batch_sizes.push_back(inflight_copies);
        inflight_copies = 0;
        return fail_sync_on != syncs;
    }
    void clear_error() noexcept { ++clear_errors; }
};

void test_pipelined_stream_ops_and_raii() {
    using namespace strata::poly;

    H2dProbeConfig cfg{};
    cfg.probe_bytes = 4096;  // compact for host unit test malloc/memset
    auto dt_for = [&](double gbps) { return sec_for_gbps(cfg.probe_bytes, gbps); };

    // 1. Invalid config short-circuits before allocating any host or device buffers.
    {
        H2dProbeConfig bad = cfg;
        bad.wake_pipe_copies = 0;
        MockStreamOps ops{};
        const double r = run_h2d_probe_with_ops(ops, [&]() noexcept { return ops.now_sec; }, bad);
        check(r == 0.0 && ops.host_allocs == 0 && ops.dev_allocs == 0,
              "stream ops: invalid wake_pipe_copies == 0 allocates 0 buffers");
    }

    // 2. Host alloc failure -> 0.0, clears error, 0 leaks.
    {
        MockStreamOps ops{};
        ops.fail_host_alloc = true;
        const double r = run_h2d_probe_with_ops(ops, [&]() noexcept { return ops.now_sec; }, cfg);
        check(r == 0.0 && ops.host_allocs == 0 && ops.host_frees == 0 && ops.dev_allocs == 0 &&
                  ops.clear_errors == 1,
              "stream ops: host alloc fail returns 0.0 with 0 leaks");
    }

    // 3. Device alloc failure -> RAII frees host buffer automatically.
    {
        MockStreamOps ops{};
        ops.fail_dev_alloc = true;
        const double r = run_h2d_probe_with_ops(ops, [&]() noexcept { return ops.now_sec; }, cfg);
        check(r == 0.0 && ops.host_allocs == 1 && ops.host_frees == 1 && ops.dev_allocs == 0 &&
                  ops.dev_frees == 0 && ops.clear_errors == 1,
              "stream ops: dev alloc fail frees host buffer via RAII");
    }

    // 4. Cold H1b flat-then-jump wake via pipelined H2D wake_kick:
    //    Verifies exact 8 back-to-back async H2D copies with 0 inter-copy syncs + 1 end sync per kick!
    {
        MockStreamOps ops{};
        auto push_n = [&](double gbps, int n) {
            for (int i = 0; i < n; ++i) ops.copy_dt_seq.push_back(dt_for(gbps));
        };
        // Initial: 5 bursts @ 1.6 GB/s
        push_n(1.6, 5);
        // Round 0: 8 pipe copies + 4 timed bursts @ 1.6 GB/s (flat)
        push_n(1.6, 8);
        push_n(1.6, 4);
        // Round 1: 8 pipe copies + 4 timed bursts @ 1.6 GB/s (flat)
        push_n(1.6, 8);
        push_n(1.6, 4);
        // Round 2: 8 pipe copies @ 3.3 + 4 timed bursts ramping 1.8 -> 12.0 -> 23.5 -> 24.4 GB/s
        push_n(3.3, 8);
        ops.copy_dt_seq.push_back(dt_for(1.8));
        ops.copy_dt_seq.push_back(dt_for(12.0));
        ops.copy_dt_seq.push_back(dt_for(23.5));
        ops.copy_dt_seq.push_back(dt_for(24.4));
        // Round 3: 8 pipe copies @ 24.5 + 4 confirmation bursts @ 25.0 GB/s -> plateau break
        push_n(24.5, 8);
        push_n(25.0, 4);

        const double r = run_h2d_probe_with_ops(ops, [&]() noexcept { return ops.now_sec; }, cfg);
        check(near(r, 25.0), "stream ops H1b ramp: latches 25.0 GB/s");
        check(ops.host_allocs == 1 && ops.host_frees == 1 && ops.dev_allocs == 1 && ops.dev_frees == 1,
              "stream ops H1b ramp: frees host and dev buffers via RAII");
        check(ops.copies == 5 + 4 * (8 + 4),
              "stream ops H1b ramp: exact 53 copies (5 initial + 4*(8 pipe + 4 timed))");
        check(ops.syncs == 5 + 4 * (1 + 4),
              "stream ops H1b ramp: exact 25 syncs (1 single sync per 8-copy wake pipe)");
        int pipe_sync_count = 0;
        for (int batch_n : ops.synced_batch_sizes) {
            if (batch_n == cfg.wake_pipe_copies) ++pipe_sync_count;
        }
        check(pipe_sync_count == 4,
              "stream ops H1b ramp: every wake kick batched all 8 H2D copies before syncing once");
    }

    // 5. Mid-pipeline memcpy failure on copy #4 of wake kick drains enqueued copies 0..2 before RAII free.
    {
        MockStreamOps ops{};
        ops.copy_dt_seq.assign(16, dt_for(1.6));
        ops.fail_copy_on = 5 + 4;  // 5 initial + 3 succeeded pipe copies + fail on 4th (i == 3)
        const double r = run_h2d_probe_with_ops(ops, [&]() noexcept { return ops.now_sec; }, cfg);
        check(r == 0.0 && ops.inflight_copies == 0 && ops.syncs == 6 && ops.clear_errors == 1 &&
                  ops.host_frees == 1 && ops.dev_frees == 1,
              "stream ops: mid-pipe copy failure drains 3 in-flight copies before RAII free");
    }

    // 6. First copy of wake kick fails (i == 0): no spurious stream sync, frees both buffers via RAII.
    {
        MockStreamOps ops{};
        ops.copy_dt_seq.assign(16, dt_for(1.6));
        ops.fail_copy_on = 5 + 1;  // fail on i == 0 of wake kick
        const double r = run_h2d_probe_with_ops(ops, [&]() noexcept { return ops.now_sec; }, cfg);
        check(r == 0.0 && ops.inflight_copies == 0 && ops.syncs == 5 && ops.clear_errors == 1 &&
                  ops.host_frees == 1 && ops.dev_frees == 1,
              "stream ops: first pipe copy failure skips spurious sync and frees both buffers");
    }

    // 7. Final sync_stream() of wake kick fails: returns 0.0, clears error, frees both buffers via RAII.
    {
        MockStreamOps ops{};
        ops.copy_dt_seq.assign(32, dt_for(1.6));
        ops.fail_sync_on = 5 + 1;  // 5 initial syncs + fail on wake kick's sync
        const double r = run_h2d_probe_with_ops(ops, [&]() noexcept { return ops.now_sec; }, cfg);
        check(r == 0.0 && ops.copies == 5 + 8 && ops.syncs == 6 && ops.clear_errors == 1 &&
                  ops.host_frees == 1 && ops.dev_frees == 1,
              "stream ops: wake kick sync failure returns 0.0 and frees both buffers");
    }

    // 8. now_sec() returning NaN or +Inf on first elapsed_ms() check stops wake loop with 0 kicks.
    {
        const double bad_clocks[] = {std::numeric_limits<double>::quiet_NaN(),
                                     std::numeric_limits<double>::infinity()};
        for (double bad_now : bad_clocks) {
            MockStreamOps ops{};
            ops.copy_dt_seq.assign(32, dt_for(1.6));
            int now_calls = 0;
            const double r = run_h2d_probe_with_ops(
                ops,
                [&]() noexcept -> double {
                    ++now_calls;
                    // 5 initial bursts make 2 now_sec() calls each (= 10 calls); 11th call is first elapsed_ms().
                    return now_calls > 10 ? bad_now : ops.now_sec;
                },
                cfg);
            check(near(r, 1.6) && ops.copies == 5 && ops.syncs == 5 && ops.host_frees == 1 && ops.dev_frees == 1,
                  "stream ops: non-finite now_sec() on first elapsed_ms() stops wake loop with 0 kicks");
        }
    }

    // 9. now_sec() turning NaN or +Inf mid-loop stops after at most 1 wake kick + 1 burst.
    {
        const double bad_clocks[] = {std::numeric_limits<double>::quiet_NaN(),
                                     std::numeric_limits<double>::infinity()};
        for (double bad_now : bad_clocks) {
            MockStreamOps ops{};
            ops.copy_dt_seq.assign(32, dt_for(1.6));
            int now_calls = 0;
            const double r = run_h2d_probe_with_ops(
                ops,
                [&]() noexcept -> double {
                    ++now_calls;
                    // Calls 1..10: 5 initial bursts; call 11: initial elapsed_ms() (finite -> enters round 0);
                    // calls 12..13: round 0 burst 0; call 14+: mid-loop elapsed_ms() becomes non-finite.
                    return now_calls >= 14 ? bad_now : ops.now_sec;
                },
                cfg);
            // 5 initial + 8 wake pipe copies + 1 wake burst = 14 copies; 5 initial + 1 wake + 1 burst = 7 syncs.
            check(near(r, 1.6) && ops.copies == 5 + 8 + 1 && ops.syncs == 5 + 1 + 1 && ops.host_frees == 1 &&
                      ops.dev_frees == 1,
                  "stream ops: non-finite now_sec() mid-loop aborts wake loop after 1 kick + 1 burst");
        }
    }

    // 10. copy_timed_sec fails in memcpy_h2d_async during initial timed burst -> 0.0 + RAII cleanup.
    {
        MockStreamOps ops{};
        ops.copy_dt_seq.assign(16, dt_for(26.0));
        ops.fail_copy_on = 4;  // 2nd initial timed burst
        const double r = run_h2d_probe_with_ops(ops, [&]() noexcept { return ops.now_sec; }, cfg);
        check(r == 0.0 && ops.copies == 4 && ops.syncs == 3 && ops.clear_errors == 1 &&
                  ops.host_frees == 1 && ops.dev_frees == 1,
              "stream ops: copy_timed_sec memcpy failure returns 0.0 and frees both buffers via RAII");
    }

    // 11. copy_timed_sec fails in sync_stream() during initial timed burst -> 0.0 + RAII cleanup.
    {
        MockStreamOps ops{};
        ops.copy_dt_seq.assign(16, dt_for(26.0));
        ops.fail_sync_on = 4;  // 2nd initial timed burst sync
        const double r = run_h2d_probe_with_ops(ops, [&]() noexcept { return ops.now_sec; }, cfg);
        check(r == 0.0 && ops.copies == 4 && ops.syncs == 4 && ops.clear_errors == 1 &&
                  ops.host_frees == 1 && ops.dev_frees == 1,
              "stream ops: copy_timed_sec sync failure returns 0.0 and frees both buffers via RAII");
    }
}

}  // namespace

int main() {
    test_default_config();
    test_warm_fast_paths();
    test_cold_p8_ramp_settles_at_plateau();
    test_slow_egpu_and_wake_budget();
    test_fatal_errors_abort_immediately();
    test_invalid_durations_skipped_safely();
    test_invalid_and_edge_configs();
    test_pipelined_stream_ops_and_raii();

    if (g_fails != 0) {
        std::fprintf(stderr, "poly_cuda_h2d_probe_test: %d/%d failure(s)\n", g_fails, g_checks);
        return 1;
    }
    std::printf("poly_cuda_h2d_probe_test: PASS (%d checks)\n", g_checks);
    return 0;
}
