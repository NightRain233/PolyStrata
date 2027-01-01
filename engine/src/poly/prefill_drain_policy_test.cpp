// Host-only unit tests for bounded ultra-long prefill drain-decode-first policy (no GPU required).
#include "prefill_drain_policy.hpp"
#include "prefill_slice.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strata::poly::PrefillPieceDecision;
using strata::poly::PrefillPieceInput;
using strata::poly::PrefillSliceConfig;
using strata::poly::PrefillSliceController;
using strata::poly::ScopedPtrBind;
using strata::poly::UlDrainRunResult;
using strata::poly::UlPrefillDrainConfig;
using strata::poly::UlReqDrainUsage;
using strata::poly::compute_prefill_piece;
using strata::poly::drain_continue;
using strata::poly::effective_between_decode_budget_ms;
using strata::poly::format_prefill_chunk_trace_head;
using strata::poly::queued_line_is_short_waiter;
using strata::poly::remaining_ul_drain_budget_ms;
using strata::poly::remaining_ul_drain_steps;
using strata::poly::resolve_ul_prefill_drain_enabled;
using strata::poly::run_ul_decode_drain;
using strata::poly::sanitize_ul_prefill_drain_config;
using strata::poly::should_arm_ul_wave_stage;
using strata::poly::should_commit_ul_wave_stage;
using strata::poly::should_drain_before_ul_prefill;
using strata::poly::ul_prefill_drain_between_active;
using strata::poly::ul_prefill_drain_between_extends;
using strata::poly::ul_wave_bgen_should_release_before_read;
using strata::poly::ul_wave_cmd_keeps_staged;
using strata::poly::ul_wave_enabled;

void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "prefill_drain_policy_test FAILED: %s\n", msg);
        std::exit(1);
    }
}

UlPrefillDrainConfig make_enabled_cfg() {
    UlPrefillDrainConfig cfg{};
    cfg.enabled = true;
    return cfg;
}

void test_default_disabled_and_non_ultra_byte_identical() {
    UlPrefillDrainConfig def{};
    require(!def.enabled, "default UlPrefillDrainConfig must be disabled");
    require(def.min_ul_prompt_tokens == 65536, "default min_ul_prompt_tokens == 65536");
    require(def.min_ul_unread_tokens == 32768, "default min_ul_unread_tokens == 32768");
    require(std::fabs(def.min_ul_piece_ms - 120.0) < 1e-9, "default min_ul_piece_ms == 120.0");
    require(def.short_waiter_threshold == 8192, "default short_waiter_threshold == 8192");
    require(std::fabs(def.drain_budget_ms - 2000.0) < 1e-9, "default drain_budget_ms == 2000.0");
    require(def.max_drain_steps == 256, "default max_drain_steps == 256");

    require(!should_drain_before_ul_prefill(def, true, true, 262144, 262144, false, false),
            "disabled config never drains before prefill");
    require(!ul_prefill_drain_between_active(def, true, 262144, 200000, 350.0, false, false),
            "disabled config never activates in between()");
    require(std::fabs(effective_between_decode_budget_ms(def, 40.0, true, 262144, 200000, 350.0, false, false) -
                      40.0) < 1e-9,
            "disabled config returns exact base_budget_ms");

    // Non-Metal host build keeps PrefillSliceConfig::from_env().ul_drain.enabled == false.
    PrefillSliceConfig cfg = PrefillSliceConfig::from_env();
    require(!cfg.ul_drain.enabled, "host/non-Metal default ul_drain must be disabled");
    cfg.auto_large_writing_chunk = true;
    PrefillSliceController ctl(cfg);
    require(!ctl.ul_drain_enabled(), "controller keeps ul_drain disabled");
    require(!ctl.should_drain_before_ul_prefill(true, true, 262144, 262144, false, false),
            "disabled controller never pre-drains");
    require(std::fabs(ctl.decode_budget_ms_between(350.0, true, 2048, 262144, 200000, false, false) - 40.0) < 1e-9,
            "disabled controller keeps exact 40 ms cap");
    require(!ctl.decode_burst_continue_between(1, 40.0, 350.0, true, 2048, 0.0, 262144, 200000, false, false),
            "disabled controller stops at exact 40 ms cap");
    // Legacy <=512 writing chunk keeps strict < 0.5*piece_ms (steps_done==0 with piece_ms==0 returns false).
    require(!ctl.decode_burst_continue_between(0, 0.0, 0.0, true, 512, 0.0, 262144, 200000, false, false),
            "disabled controller preserves strict legacy writing_chunk=512 behavior");
    std::printf("PASS prefill_drain_policy_test (default disabled / non-Ultra byte-identical)\n");
}

void test_strict_ul_thresholds_and_zero_false_triggers() {
    const UlPrefillDrainConfig cfg = make_enabled_cfg();

    // 1) Explicit regression matrix (Major #2):
    //    - 16x32K S0 (prompt=32K, unread=32K) -> FALSE
    require(!should_drain_before_ul_prefill(cfg, true, true, 32768, 32768, false, false),
            "16x32K S0 pre-read must NOT trigger");
    require(!ul_prefill_drain_between_active(cfg, true, 32768, 32768, 200.0, false, false),
            "16x32K S0 between() must NOT trigger");

    //    - 16x32K S75 (prompt=32K, unread=8K, piece=200ms) -> FALSE
    require(!should_drain_before_ul_prefill(cfg, true, true, 32768, 8192, false, false),
            "16x32K S75 pre-read must NOT trigger");
    require(!ul_prefill_drain_between_active(cfg, true, 32768, 8192, 200.0, false, false),
            "16x32K S75 between() must NOT trigger even on 200ms piece");

    //    - 64x4K (prompt=4K, unread=4K) -> FALSE
    require(!should_drain_before_ul_prefill(cfg, true, true, 4096, 4096, false, false),
            "64x4K pre-read must NOT trigger");
    require(!ul_prefill_drain_between_active(cfg, true, 4096, 4096, 200.0, false, false),
            "64x4K between() must NOT trigger");

    //    - warm 8x64K (prompt=64K, unread=15) -> FALSE
    require(!should_drain_before_ul_prefill(cfg, true, true, 65536, 15, false, false),
            "warm 8x64K pre-read must NOT trigger");
    require(!ul_prefill_drain_between_active(cfg, true, 65536, 15, 200.0, false, false),
            "warm 8x64K between() must NOT trigger");

    //    - warm 4x128K (prompt=128K, unread=16K) -> FALSE
    require(!should_drain_before_ul_prefill(cfg, true, true, 131072, 16384, false, false),
            "warm 4x128K pre-read must NOT trigger");
    require(!ul_prefill_drain_between_active(cfg, true, 131072, 16384, 250.0, false, false),
            "warm 4x128K between() must NOT trigger");

    //    - early low-latency chunk on 256K (prompt=256K, unread=240K, piece=50ms) -> between() MUST be FALSE (&&)
    require(should_drain_before_ul_prefill(cfg, true, true, 262144, 240000, false, false),
            "256K cold pre-read triggers");
    require(!ul_prefill_drain_between_active(cfg, true, 262144, 240000, 50.0, false, false),
            "early low-latency 50ms chunk on 256K must NOT trigger between() UL drain (strict &&)");
    require(!ul_prefill_drain_between_active(cfg, true, 262144, 240000, 119.99, false, false),
            "piece_ms=119.99 < 120.0 must NOT trigger between() UL drain");

    //    - exact off-by-one boundaries
    require(!should_drain_before_ul_prefill(cfg, true, true, 65535, 32768, false, false),
            "prompt=65535 < 65536 must NOT trigger pre-read");
    require(!should_drain_before_ul_prefill(cfg, true, true, 65536, 32767, false, false),
            "unread=32767 < 32768 must NOT trigger pre-read");
    require(!ul_prefill_drain_between_active(cfg, true, 65535, 32768, 120.0, false, false),
            "prompt=65535 < 65536 must NOT trigger between()");
    require(!ul_prefill_drain_between_active(cfg, true, 65536, 32767, 250.0, false, false),
            "remaining_unread=32767 < 32768 must NOT trigger between()");

    //    - exact positive boundary & 16x256K S75 (prompt=207K, unread=52K, piece=250ms) -> TRUE
    require(should_drain_before_ul_prefill(cfg, true, true, 65536, 32768, false, false),
            "exact 64K prompt + 32K unread triggers pre-read");
    require(ul_prefill_drain_between_active(cfg, true, 65536, 32768, 120.0, false, false),
            "exact 64K prompt + 32K unread + 120ms piece triggers between()");
    require(should_drain_before_ul_prefill(cfg, true, true, 207000, 52000, false, false),
            "16x256K S75 (207K prompt, 52K unread) triggers pre-read");
    require(ul_prefill_drain_between_active(cfg, true, 207000, 52000, 250.0, false, false),
            "16x256K S75 (207K prompt, 52K unread, 250ms piece) triggers between()");
    require(!should_drain_before_ul_prefill(cfg, false, true, 207000, 52000, false, false),
            "!writing must not trigger pre-read");
    require(!should_drain_before_ul_prefill(cfg, true, true, 207000, 52000, true, false),
            "has_short_waiter blocks pre-read");

    // 2) Short interactive prompts stay at exact 40 ms cap.
    PrefillSliceConfig sc{};
    sc.auto_large_writing_chunk = true;
    sc.ul_drain.enabled = true;
    PrefillSliceController ctl(sc);
    require(ctl.ul_drain_enabled(), "enabled Ultra config activates ul_drain");

    require(!ctl.ul_drain_active_between(true, 4096, 4096, 35.0, false, false),
            "4096 prompt must not engage UL drain");
    require(std::fabs(ctl.decode_budget_ms_between(35.0, true, 2048, 4096, 4096, false, false) - 17.5) < 1e-9,
            "4096 prompt + 35 ms piece keeps base 17.5 ms budget");
    require(std::fabs(ctl.decode_budget_ms_between(200.0, true, 2048, 4096, 4096, true, false) - 40.0) < 1e-9,
            "short prompt stays capped at 40 ms even on 200 ms hiccup");
    require(std::fabs(effective_between_decode_budget_ms(cfg, 40.0, true, 207000, 52000, 250.0, false, false) -
                      2000.0) < 1e-9,
            "engaged UL drain lifts budget to 2000 ms");
    require(std::fabs(effective_between_decode_budget_ms(cfg, 2500.0, true, 207000, 52000, 250.0, false, false) -
                      2500.0) < 1e-9,
            "UL drain never shrinks base_budget_ms when base > drain_budget_ms");
    std::printf("PASS prefill_drain_policy_test (strict UL thresholds & zero false triggers)\n");
}

void test_cumulative_per_request_budget_across_128_chunks() {
    const UlPrefillDrainConfig cfg = make_enabled_cfg();

    // Pure remaining budget helpers (normal, clamped, exhausted, non-finite fail-closed).
    require(std::fabs(remaining_ul_drain_budget_ms(cfg, 0.0) - 2000.0) < 1e-9, "0 used -> 2000 remaining");
    require(std::fabs(remaining_ul_drain_budget_ms(cfg, -50.0) - 2000.0) < 1e-9, "negative used clamps to 0");
    require(std::fabs(remaining_ul_drain_budget_ms(cfg, 1250.5) - 749.5) < 1e-9, "partial used subtracts");
    require(remaining_ul_drain_budget_ms(cfg, 2000.0) == 0.0, "exact 2000 used -> 0 remaining");
    require(remaining_ul_drain_budget_ms(cfg, 3500.0) == 0.0, "over 2000 used -> 0 remaining");
    require(remaining_ul_drain_budget_ms(cfg, std::nan("")) == 0.0, "NaN used fail-closed to 0");
    require(remaining_ul_drain_steps(cfg, 0) == 256, "0 steps used -> 256 remaining");
    require(remaining_ul_drain_steps(cfg, -5) == 256, "negative steps clamps to 0");
    require(remaining_ul_drain_steps(cfg, 100) == 156, "100 steps used -> 156 remaining");
    require(remaining_ul_drain_steps(cfg, 256) == 0, "256 steps used -> 0 remaining");
    require(remaining_ul_drain_steps(cfg, 500) == 0, "500 steps used -> 0 remaining");

    // Exhausted budget forces ul_prefill_drain_between_active == false and base_budget_ms == 40.0.
    require(!ul_prefill_drain_between_active(cfg, true, 262144, 200000, 250.0, false, false, 2000.0, 100),
            "ms exhausted -> between_active strictly false");
    require(!ul_prefill_drain_between_active(cfg, true, 262144, 200000, 250.0, false, false, 500.0, 256),
            "steps exhausted -> between_active strictly false");
    require(std::fabs(effective_between_decode_budget_ms(cfg, 40.0, true, 262144, 200000, 250.0, false, false,
                                                         2000.0, 100) - 40.0) < 1e-9,
            "ms exhausted -> exact base 40 ms");
    require(std::fabs(effective_between_decode_budget_ms(cfg, 40.0, true, 262144, 200000, 250.0, false, false,
                                                         1995.0, 133) - 40.0) < 1e-9,
            "5 ms left <= base 40 ms -> stays 40 ms without shrinking below baseline");
    require(!ul_prefill_drain_between_extends(cfg, 40.0, true, 262144, 200000, 250.0, false, false, 1995.0, 133),
            "5 ms left <= base 40 ms -> does not extend beyond baseline");
    require(ul_prefill_drain_between_extends(cfg, 40.0, true, 262144, 200000, 250.0, false, false, 1500.0, 100),
            "500 ms left > base 40 ms -> extends up to 500 ms");
    require(std::fabs(effective_between_decode_budget_ms(cfg, 40.0, true, 262144, 200000, 250.0, false, false,
                                                         1500.0, 100) - 500.0) < 1e-9,
            "1500 ms used -> between() budget strictly capped at remaining 500 ms");

    PrefillSliceConfig sc{};
    sc.auto_large_writing_chunk = true;
    sc.ul_drain.enabled = true;
    PrefillSliceController ctl(sc);

    // Helper simulating one 256K request (pre-read + 128 chunks of 2048 tokens) against an active
    // max_tokens=4096 decode slot, mirroring serve() + between() cumulative accounting.
    auto run_128_chunk_sim = [&](double step_ms, int pre_read_abort_after_steps) {
        UlReqDrainUsage usage{};
        double sim_clock_ms = 0.0;
        int baseline_between_steps = 0;
        int ul_chunks_engaged = 0;

        // 1) Pre-read drain before chunk 0.
        if (ctl.should_drain_before_ul_prefill(true, true, 262144, 262144, false, false)) {
            int pre_steps = 0;
            const double t0 = sim_clock_ms;
            const UlDrainRunResult dr = run_ul_decode_drain(
                ctl.ul_drain_config(), ctl.ul_drain_config().drain_budget_ms,
                [&]() { return sim_clock_ms - t0; },
                [&]() { return pre_read_abort_after_steps < 0 || pre_steps < pre_read_abort_after_steps; },
                []() {},
                [&]() {
                    sim_clock_ms += step_ms;
                    ++pre_steps;
                    return true;
                },
                []() {});
            require(!dr.step_failed, "sim pre-read step succeeded");
            usage.ms_used += dr.elapsed_ms;
            usage.steps_used += dr.steps;
        }

        // 2) 128 prefill chunks of 2048 tokens each (piece_ms = 250 ms).
        for (int chunk = 0; chunk < 128; ++chunk) {
            const int64_t at = int64_t(chunk + 1) * 2048;
            const int64_t rem_unread = std::max<int64_t>(0, 262144 - at);
            const double piece_ms = 250.0;
            const double bt0 = sim_clock_ms;
            const UlReqDrainUsage entry = usage;
            int burst_steps = 0;
            double last_step_ms = 0.0;
            bool engaged_here = false;
            while (true) {
                const bool ul_now = ctl.ul_drain_extends_between(
                    piece_ms, true, 2048, 262144, rem_unread, false, false, entry.ms_used, entry.steps_used);
                if (!ctl.decode_burst_continue_between(
                        burst_steps, sim_clock_ms - bt0, piece_ms, true, 2048, last_step_ms,
                        262144, rem_unread, false, false, entry.ms_used, entry.steps_used)) {
                    break;
                }
                if (ul_now) engaged_here = true;
                sim_clock_ms += step_ms;
                last_step_ms = step_ms;
                ++burst_steps;
                if (ul_now) {
                    usage.ms_used = entry.ms_used + (sim_clock_ms - bt0);
                    ++usage.steps_used;
                } else {
                    ++baseline_between_steps;
                }
            }
            if (engaged_here) ++ul_chunks_engaged;
            require(burst_steps >= 1, "every between() chunk guarantees >= 1 decode step");
        }
        return std::make_pair(usage, std::make_pair(ul_chunks_engaged, baseline_between_steps));
    };

    // Case A: Full pre-read at 15 ms/step -> 133 steps = 1995 ms; all 128 between() chunks stay on baseline 40 ms!
    {
        const auto [u, stats] = run_128_chunk_sim(15.0, -1);
        require(u.ms_used <= 2000.0 && u.ms_used == 1995.0,
                "Case A: total cumulative UL drain strictly <= 2000.0 ms across pre-read + 128 chunks");
        require(u.steps_used <= 256 && u.steps_used == 133, "Case A: total UL steps == 133 <= 256");
        require(stats.first == 0, "Case A: 0 chunks engage extra UL drain after pre-read exhausted ms budget");
        require(stats.second > 0, "Case A: remaining 128 chunks fell back to baseline 40 ms bursts");
    }

    // Case B: Pre-read interrupted early after 20 steps (240 ms at 12 ms/step), then between() drains remaining
    //         budget (~1752 ms across chunk 0), and chunks 1..127 fall back to baseline 40 ms!
    {
        const auto [u, stats] = run_128_chunk_sim(12.0, 20);
        require(u.ms_used <= 2000.0 && u.ms_used == 1992.0,
                "Case B: cumulative pre-read + between() UL drain strictly <= 2000.0 ms (166 * 12 = 1992 ms)");
        require(u.steps_used <= 256 && u.steps_used == 166, "Case B: total UL steps == 166 <= 256");
        require(stats.first == 1, "Case B: only chunk 0 consumes remaining UL budget; chunks 1..127 stay baseline");
    }

    // Case C: Fast 2 ms/step hits exact 256-step cumulative cap across pre-read (100 steps) + chunk 0 (156 steps),
    //         and chunks 1..127 strictly revert to baseline 40 ms!
    {
        const auto [u, stats] = run_128_chunk_sim(2.0, 100);
        require(u.steps_used == 256, "Case C: total cumulative UL steps hits exact 256 cap");
        require(u.ms_used == 512.0 && u.ms_used <= 2000.0, "Case C: total UL ms == 512.0 <= 2000.0");
        require(stats.first == 1, "Case C: chunks 1..127 do not engage UL drain once 256 steps used");
    }
    std::printf("PASS prefill_drain_policy_test (cumulative 2000ms / 256-step cap across 128 chunks)\n");
}

void test_mixed_load_short_waiter_and_active_co_set_abort() {
    PrefillSliceConfig sc{};
    sc.auto_large_writing_chunk = true;
    sc.ul_drain.enabled = true;
    PrefillSliceController ctl(sc);

    // Simulate between() on a 256K prefill (piece_ms = 320 ms, remaining = 200K):
    // Steps 0..4 drain freely; at step 5 (elapsed = 60 ms > 40 ms), short 2K waiter arrives -> aborts immediately!
    double elapsed_ms = 0.0;
    int steps = 0;
    for (; steps < 5; ++steps) {
        require(ctl.decode_burst_continue_between(
                    steps, elapsed_ms, 320.0, true, 2048, 12.0, 262144, 200000, false, false),
                "UL drain continues before short waiter arrives");
        elapsed_ms += 12.0;
    }
    require(elapsed_ms == 60.0, "5 steps * 12 ms == 60 ms");
    require(!ctl.decode_burst_continue_between(
                steps, elapsed_ms, 320.0, true, 2048, 12.0, 262144, 200000, true, false),
            "short waiter arrival mid-drain immediately aborts and returns to 40 ms cap");

    // Simulate Major #3: ScopedPtrBind binds active_co_set during generate() (including exception unwind),
    // so between() detects a short (<8192) BCO follower inside co_set and disables UL drain.
    {
        struct MockCoReq {
            int slot;
            int64_t len;
        };
        const std::vector<MockCoReq>* active_co_set = nullptr;
        auto has_short_co = [&]() {
            if (!active_co_set) return false;
            const int64_t thr = ctl.ul_drain_config().short_waiter_threshold;
            for (const auto& c : *active_co_set) {
                if (c.len < thr) return true;
            }
            return false;
        };
        std::vector<MockCoReq> short_co{{1, 2048}};
        std::vector<MockCoReq> long_co{{1, 131072}};
        {
            ScopedPtrBind<const std::vector<MockCoReq>> bind_short{active_co_set, &short_co};
            require(active_co_set == &short_co && has_short_co(), "active_co_set detects 2048-tok short BCO follower");
            require(!ctl.ul_drain_active_between(true, 262144, 200000, 300.0, has_short_co(), false),
                    "short BCO follower in active_co_set disables between() UL drain");
        }
        require(active_co_set == nullptr && !has_short_co(), "ScopedPtrBind resets active_co_set on normal exit");

        bool caught = false;
        try {
            ScopedPtrBind<const std::vector<MockCoReq>> bind_long{active_co_set, &long_co};
            require(active_co_set == &long_co && !has_short_co(), "128K BCO follower is not short");
            require(ctl.ul_drain_active_between(true, 262144, 200000, 300.0, has_short_co(), false),
                    "128K BCO follower allows between() UL drain");
            throw std::runtime_error("simulated generate failure");
        } catch (const std::runtime_error&) {
            caught = true;
        }
        require(caught && active_co_set == nullptr, "ScopedPtrBind resets active_co_set on exception exit");
    }

    // Simulate pre-read drain with run_ul_decode_drain(): short waiter arrives after step 3.
    double sim_ms = 0.0;
    bool short_arrived = false;
    const UlDrainRunResult res = run_ul_decode_drain(
        ctl.ul_drain_config(), ctl.ul_drain_config().drain_budget_ms,
        [&]() { return sim_ms; },
        [&]() { return !short_arrived; },
        []() {},
        [&]() {
            sim_ms += 15.0;
            if (sim_ms >= 45.0) short_arrived = true;
            return true;
        },
        []() {});
    require(!res.step_failed && res.steps == 3 && std::fabs(res.elapsed_ms - 45.0) < 1e-9,
            "pre-read drain aborts immediately at step 3 on short waiter and records elapsed_ms");

    // queued_line_is_short_waiter protocol parsing matrix.
    auto qcheck = [](const std::string& line, size_t bin_n, int64_t thr = 8192) {
        return queued_line_is_short_waiter(line.data(), line.size(), bin_n, thr);
    };
    require(!queued_line_is_short_waiter(nullptr, 0, 0, 8192), "nullptr -> false");
    require(!qcheck("", 0), "empty -> false");
    require(qcheck("BYIELD", 0), "BYIELD -> true");
    require(qcheck("BYIELD 0", 0), "BYIELD 0 -> true");
    require(!qcheck("BYIELDX", 0), "BYIELDX -> false");
    require(qcheck("QUIT", 0), "QUIT -> true");
    require(!qcheck("BSTOP 0", 0), "BSTOP is handled separately, not a short waiter");
    require(!qcheck("GSTOP 1,2,3", 0), "GSTOP -> false");
    require(!qcheck("PROBE_PREFIX 1,2,3", 0), "PROBE_PREFIX -> false");

    // Binary frames (exact token count in bin_ids_size).
    require(qcheck("BGEN 1 128", 2048), "binary BGEN 2048 < 8192 -> short waiter");
    require(qcheck("BGEN 1 128", 8191), "binary BGEN 8191 < 8192 -> short waiter");
    require(!qcheck("BGEN 1 128", 8192), "binary BGEN 8192 >= 8192 -> not short");
    require(!qcheck("BGEN 1 128", 262144), "binary BGEN 256K -> not short");
    require(qcheck("BGEN 1 128 no_preempt=1", 262144), "binary BGEN with no_preempt=1 -> short waiter");
    require(!qcheck("BGEN 1 128 no_preempt=10", 262144), "no_preempt=10 must not match no_preempt=1");
    require(qcheck("GEN 64", 512), "binary GEN 512 -> short waiter");
    require(qcheck("BGENI 2 64 image_pad=10 img.bin", 1024), "binary BGENI 1024 -> short waiter");
    require(!qcheck("BGENI 2 64 image_pad=10 img.bin", 16384), "binary BGENI 16384 -> not short");
    require(qcheck("BCO 2", 4096), "binary BCO 4096 -> short waiter");
    require(!qcheck("BCO 2", 262144), "binary BCO 256K -> not short");

    // Text-encoded frames (comma/space token counts).
    require(qcheck("BGEN 1 128 1,2,3", 0), "text BGEN 3 toks -> short waiter");
    require(qcheck("BGEN 1 128 think_end=1,2,3 1,2,3", 0), "text BGEN ignores commas in opts");
    std::string long_toks = "1";
    for (int i = 1; i < 8192; ++i) long_toks += ",1";
    require(!qcheck("BGEN 1 128 " + long_toks, 0), "text BGEN 8192 toks -> not short");
    std::string short_toks = "1";
    for (int i = 1; i < 8191; ++i) short_toks += ",1";
    require(qcheck("BGEN 1 128 " + short_toks, 0), "text BGEN 8191 toks -> short waiter");
    require(qcheck("BCO 1 10,20,30", 0), "text comma BCO 3 toks -> short waiter");
    require(qcheck("BCO 1 10 20 30", 0), "text space BCO 3 toks -> short waiter");
    require(!qcheck("BCO 1 " + long_toks, 0), "text BCO 8192 toks -> not short");
    std::printf("PASS prefill_drain_policy_test (mixed load short-waiter, active_co_set & line parser)\n");
}

void test_bounded_drain_caps_long_stream_and_simulated_64x256k() {
    const UlPrefillDrainConfig cfg = make_enabled_cfg();

    // 1) Long streaming output (max_tokens=4096) at 15 ms/step: bounded by 2000 ms wall clock.
    {
        double sim_ms = 0.0;
        const UlDrainRunResult r = run_ul_decode_drain(
            cfg, cfg.drain_budget_ms,
            [&]() { return sim_ms; },
            []() { return true; },
            []() {},
            [&]() { sim_ms += 15.0; return true; },
            []() {});
        require(!r.step_failed, "time-capped drain succeeds");
        require(r.steps == 133, "133 steps * 15 ms = 1995 ms; 1995 + 15 >= 2000 stops cleanly");
        require(sim_ms <= 2000.0 && r.elapsed_ms == 1995.0, "never overshoots 2000 ms budget");
    }

    // 2) Fast long streaming output at 2 ms/step: bounded by exact max_drain_steps = 256.
    {
        double sim_ms = 0.0;
        const UlDrainRunResult r = run_ul_decode_drain(
            cfg, cfg.drain_budget_ms,
            [&]() { return sim_ms; },
            []() { return true; },
            []() {},
            [&]() { sim_ms += 2.0; return true; },
            []() {});
        require(!r.step_failed && r.steps == 256, "fast stream stops at exact max_drain_steps=256");
        require(sim_ms < 2000.0 && r.elapsed_ms == 512.0, "step cap tripped before time cap");
    }

    // 3) Full-step predictive pad and non-finite fail-closed behavior in drain_continue().
    require(drain_continue(cfg, 0, 0.0, 2000.0, 0.0), "step 0 always runs when bounds valid");
    require(drain_continue(cfg, 10, 1984.0, 2000.0, 15.0), "1984 + 15 < 2000 continues");
    require(!drain_continue(cfg, 10, 1985.0, 2000.0, 15.0), "1985 + 15 >= 2000 stops cleanly without overshoot");
    require(!drain_continue(cfg, 256, 100.0, 2000.0, 1.0), "steps_done == 256 stops");
    require(!drain_continue(cfg, 10, 100.0, 2000.0, 1.0, 246), "10 + 246 == 256 cumulative steps stops");
    require(drain_continue(cfg, 9, 100.0, 2000.0, 1.0, 246), "9 + 246 < 256 cumulative steps continues");
    require(!drain_continue(cfg, -1, 0.0, 2000.0, 0.0), "negative steps_done fail-closed");
    require(!drain_continue(cfg, 1, std::nan(""), 2000.0, 10.0), "NaN elapsed fail-closed");
    require(!drain_continue(cfg, 1, 100.0, std::nan(""), 10.0), "NaN budget fail-closed");
    require(!drain_continue(cfg, 1, 100.0, 0.0, 10.0), "zero budget fail-closed");
    require(drain_continue(cfg, 1, 100.0, 2000.0, std::nan("")), "NaN last_step_ms clamps pad to 0");
    require(drain_continue(cfg, 1, 100.0, 2000.0, -50.0), "negative last_step_ms clamps pad to 0");

    // 4) Simulated 64x256K handoff: Slot 0 finishes 128 tokens inside pre-read drain -> 0 stalls,
    //    then Slot 1 enters prefill with writing==false -> full unfragmented 4096-tok chunks!
    {
        PrefillSliceConfig sc{};
        sc.auto_large_writing_chunk = true;
        sc.ul_drain.enabled = true;
        PrefillSliceController ctl(sc);

        int slot0_rem = 127;
        double sim_ms = 0.0;
        double max_itl_ms = 0.0;
        require(ctl.should_drain_before_ul_prefill(slot0_rem > 0, true, 262144, 262144, false, false),
                "incoming 256K triggers pre-read drain while Slot 0 is active");
        const UlDrainRunResult r = run_ul_decode_drain(
            ctl.ul_drain_config(), ctl.ul_drain_config().drain_budget_ms,
            [&]() { return sim_ms; },
            [&]() { return slot0_rem > 0; },
            []() {},
            [&]() {
                const double step_dt = 15.0;
                sim_ms += step_dt;
                if (step_dt > max_itl_ms) max_itl_ms = step_dt;
                slot0_rem = std::max(0, slot0_rem - 4);
                return true;
            },
            []() {});
        require(!r.step_failed && slot0_rem == 0 && r.steps == 32,
                "Slot 0 finishes all 128 tokens inside pre-read drain");
        require(max_itl_ms <= 15.0 && sim_ms == 480.0 && r.elapsed_ms == 480.0, "Slot 0 suffers zero 356 ms stalls");

        PrefillPieceInput pin{};
        pin.is_writing = (slot0_rem > 0);
        pin.cached = true;
        pin.is_dense = false;
        pin.max_rows = 4096;
        pin.max_read = 32768;
        pin.default_piece_calls = 8;
        const PrefillPieceDecision dec = compute_prefill_piece(ctl, pin);
        require(dec.piece_calls == 8 && dec.piece_max_tokens == 0,
                "after Slot 0 finishes, Slot 1 runs full unfragmented 4096-tok solo prefill");
    }
    std::printf("PASS prefill_drain_policy_test (bounded 2000ms / 256-step caps & 64x256K simulation)\n");
}

void test_mid_drain_bstop_and_step_failure() {
    const UlPrefillDrainConfig cfg = make_enabled_cfg();

    // Mid-drain BSTOP arrives after step 4: drain_bstop sets slot_stop, step 5 finishes cancelled slot -> stops!
    double sim_ms = 0.0;
    bool slot_active = true;
    bool slot_stop = false;
    bool bstop_queued = false;
    int drain_bstop_calls = 0;
    const UlDrainRunResult r = run_ul_decode_drain(
        cfg, cfg.drain_budget_ms,
        [&]() { return sim_ms; },
        [&]() { return slot_active; },
        [&]() {
            ++drain_bstop_calls;
            if (bstop_queued) {
                slot_stop = true;
                bstop_queued = false;
            }
        },
        [&]() {
            sim_ms += 12.0;
            if (slot_stop) {
                slot_active = false;
            } else if (sim_ms >= 48.0) {
                bstop_queued = true;
            }
            return true;
        },
        []() {});
    require(!r.step_failed && !slot_active && r.steps == 5 && drain_bstop_calls == 5,
            "mid-drain BSTOP stops cancelled slot cleanly on the very next step");

    // Step failure propagates immediately.
    int calls = 0;
    const UlDrainRunResult rf = run_ul_decode_drain(
        cfg, cfg.drain_budget_ms,
        [&]() { return double(calls) * 10.0; },
        []() { return true; },
        []() {},
        [&]() { return ++calls < 3; },
        []() {});
    require(rf.step_failed && rf.steps == 2, "step failure aborts immediately and sets step_failed");
    std::printf("PASS prefill_drain_policy_test (mid-drain BSTOP cancellation & step failure)\n");
}

void test_explicit_env_overrides_win_unconditionally() {
    require(resolve_ul_prefill_drain_enabled(true, false, 0.0, false), "tier default true with no overrides -> true");
    require(!resolve_ul_prefill_drain_enabled(false, false, 0.0, false), "tier default false -> false");
    require(!resolve_ul_prefill_drain_enabled(true, true, 0.0, false), "MIXED_BATCH=1 overrides to false");
    require(!resolve_ul_prefill_drain_enabled(true, false, 200.0, false), "decode_gap_ms>0 overrides to false");
    require(!resolve_ul_prefill_drain_enabled(true, false, 0.0, true), "explicit BATCH_DECODE_CAP_MS overrides to false");

    {
        PrefillSliceConfig c1{};
        c1.enabled = true;
        c1.ul_drain.enabled = true;
        require(!PrefillSliceController(c1).ul_drain_enabled(), "MIXED_BATCH=1 disables ul_drain in controller");

        PrefillSliceConfig c2{};
        c2.decode_gap_ms = 200.0;
        c2.ul_drain.enabled = true;
        require(!PrefillSliceController(c2).ul_drain_enabled(), "decode_gap_ms>0 disables ul_drain in controller");

        PrefillSliceConfig c3{};
        c3.batch_decode_cap_explicit = true;
        c3.batch_decode_cap_ms = 40.0;
        c3.ul_drain.enabled = true;
        require(!PrefillSliceController(c3).ul_drain_enabled(), "explicit batch_decode_cap_ms disables ul_drain");
    }

#if !defined(_WIN32)
    auto save_env = [](const char* k, bool& had, std::string& val) {
        if (const char* v = std::getenv(k)) {
            had = true;
            val = v;
        } else {
            had = false;
            val.clear();
        }
    };
    auto restore_env = [](const char* k, bool had, const std::string& val) {
        if (had) setenv(k, val.c_str(), 1);
        else unsetenv(k);
    };
    bool h_cap = false, h_mb = false, h_gap = false;
    std::string v_cap, v_mb, v_gap;
    save_env("STRATA_POLY_BATCH_DECODE_CAP_MS", h_cap, v_cap);
    save_env("STRATA_POLY_MIXED_BATCH", h_mb, v_mb);
    save_env("STRATA_POLY_PREFILL_DECODE_GAP_MS", h_gap, v_gap);

    unsetenv("STRATA_POLY_BATCH_DECODE_CAP_MS");
    unsetenv("STRATA_POLY_MIXED_BATCH");
    unsetenv("STRATA_POLY_PREFILL_DECODE_GAP_MS");
    {
        PrefillSliceConfig e0 = PrefillSliceConfig::from_env();
        require(!e0.batch_decode_cap_explicit, "unset BATCH_DECODE_CAP_MS -> batch_decode_cap_explicit == false");
        e0.ul_drain.enabled = true;
        require(PrefillSliceController(e0).ul_drain_enabled(), "unset overrides allow Ultra ul_drain");
    }
    setenv("STRATA_POLY_BATCH_DECODE_CAP_MS", "40", 1);
    {
        PrefillSliceConfig e1 = PrefillSliceConfig::from_env();
        require(e1.batch_decode_cap_explicit && std::fabs(e1.batch_decode_cap_ms - 40.0) < 1e-9,
                "explicit BATCH_DECODE_CAP_MS=40 sets batch_decode_cap_explicit");
        e1.ul_drain.enabled = true;
        require(!PrefillSliceController(e1).ul_drain_enabled(), "explicit BATCH_DECODE_CAP_MS=40 disables ul_drain");
    }
    setenv("STRATA_POLY_BATCH_DECODE_CAP_MS", "0", 1);
    {
        PrefillSliceConfig e2 = PrefillSliceConfig::from_env();
        require(e2.batch_decode_cap_explicit && e2.batch_decode_cap_ms == 0.0,
                "explicit BATCH_DECODE_CAP_MS=0 sets batch_decode_cap_explicit");
        e2.ul_drain.enabled = true;
        require(!PrefillSliceController(e2).ul_drain_enabled(), "explicit BATCH_DECODE_CAP_MS=0 disables ul_drain");
    }
    setenv("STRATA_POLY_BATCH_DECODE_CAP_MS", "", 1);
    {
        PrefillSliceConfig e3 = PrefillSliceConfig::from_env();
        require(!e3.batch_decode_cap_explicit, "empty BATCH_DECODE_CAP_MS stays implicit");
    }
    unsetenv("STRATA_POLY_BATCH_DECODE_CAP_MS");
    setenv("STRATA_POLY_MIXED_BATCH", "1", 1);
    {
        PrefillSliceConfig e4 = PrefillSliceConfig::from_env();
        e4.ul_drain.enabled = true;
        require(!PrefillSliceController(e4).ul_drain_enabled(), "MIXED_BATCH=1 env disables ul_drain");
    }
    unsetenv("STRATA_POLY_MIXED_BATCH");
    setenv("STRATA_POLY_PREFILL_DECODE_GAP_MS", "250", 1);
    {
        PrefillSliceConfig e5 = PrefillSliceConfig::from_env();
        e5.ul_drain.enabled = true;
        require(!PrefillSliceController(e5).ul_drain_enabled(), "DECODE_GAP_MS=250 env disables ul_drain");
    }
    setenv("STRATA_POLY_PREFILL_DECODE_GAP_MS", "0", 1);
    {
        PrefillSliceConfig e6 = PrefillSliceConfig::from_env();
        e6.ul_drain.enabled = true;
        require(PrefillSliceController(e6).ul_drain_enabled(), "DECODE_GAP_MS=0 does not disable ul_drain");
    }

    restore_env("STRATA_POLY_BATCH_DECODE_CAP_MS", h_cap, v_cap);
    restore_env("STRATA_POLY_MIXED_BATCH", h_mb, v_mb);
    restore_env("STRATA_POLY_PREFILL_DECODE_GAP_MS", h_gap, v_gap);
#endif
    std::printf("PASS prefill_drain_policy_test (explicit env overrides win unconditionally)\n");
}

void test_partial_cache_and_bg_guards() {
    PrefillSliceConfig sc{};
    sc.auto_large_writing_chunk = true;
    sc.ul_drain.enabled = true;
    PrefillSliceController ctl(sc);

    // !all_cached (partial-cache streaming): strictly disabled!
    require(!ctl.should_drain_before_ul_prefill(true, /*all_cached=*/false, 262144, 262144, false, false),
            "!all_cached must never pre-drain");
    require(!ctl.ul_drain_active_between(/*all_cached=*/false, 262144, 200000, 500.0, false, false),
            "!all_cached must never engage UL drain in between()");
    require(std::fabs(ctl.decode_budget_ms_between(500.0, false, 2048, 262144, 200000, false, false) - 250.0) < 1e-9,
            "!all_cached keeps exact legacy 0.5*piece_ms budget");
    require(!ctl.decode_burst_continue_between(0, 0.0, 0.0, false, 2048, 0.0, 262144, 200000, false, false),
            "!all_cached keeps strict legacy < 0.5*piece_ms");

    // is_bg=true keeps explicit bg_prefill_chunk scheduling undisturbed.
    require(!ctl.should_drain_before_ul_prefill(true, true, 262144, 262144, false, /*is_bg=*/true),
            "is_bg=true skips pre-read UL drain");
    require(!ctl.ul_drain_active_between(true, 262144, 200000, 350.0, false, /*is_bg=*/true),
            "is_bg=true skips between() UL drain");
    require(std::fabs(ctl.decode_budget_ms_between(350.0, true, 2048, 262144, 200000, false, true) - 40.0) < 1e-9,
            "is_bg=true keeps base budget");

    // Trace head helper smoke check.
    char head[256];
    format_prefill_chunk_trace_head(head, sizeof(head), ctl, 4096, 262144, 2048, 0, 2048);
    require(std::strstr(head, "\"tokens_done\":4096") != nullptr &&
                std::strstr(head, "\"tokens_total\":262144") != nullptr,
            "format_prefill_chunk_trace_head formats baseline fields");
    std::printf("PASS prefill_drain_policy_test (!all_cached & is_bg guards)\n");
}

void test_ul_wave_sanitize_and_enabled() {
    UlPrefillDrainConfig def{};
    require(def.wave_max_slots == 1, "default wave_max_slots == 1 (disabled)");
    require(std::fabs(def.wave_max_wait_ms - 25000.0) < 1e-9, "default wave_max_wait_ms == 25000.0");
    require(!ul_wave_enabled(def, 8), "default config disables ul_wave");

    // Disabled config or explicit user overrides force wave_max_slots = 1.
    {
        UlPrefillDrainConfig c{};
        c.enabled = false;
        c.wave_max_slots = 4;
        const auto s = sanitize_ul_prefill_drain_config(c, false, 0.0, false);
        require(!s.enabled && s.wave_max_slots == 1, "!enabled forces wave_max_slots = 1");
    }
    {
        UlPrefillDrainConfig c{};
        c.enabled = true;
        c.wave_max_slots = 4;
        const auto s_mb = sanitize_ul_prefill_drain_config(c, true, 0.0, false);
        const auto s_gap = sanitize_ul_prefill_drain_config(c, false, 200.0, false);
        const auto s_cap = sanitize_ul_prefill_drain_config(c, false, 0.0, true);
        require(!s_mb.enabled && s_mb.wave_max_slots == 1, "MIXED_BATCH=1 forces wave_max_slots = 1");
        require(!s_gap.enabled && s_gap.wave_max_slots == 1, "decode_gap_ms>0 forces wave_max_slots = 1");
        require(!s_cap.enabled && s_cap.wave_max_slots == 1, "explicit batch_decode_cap forces wave_max_slots = 1");
    }

    // Enabled config clamps wave_max_slots to [1, 8] and sanitizes NaN / negative wave_max_wait_ms.
    {
        UlPrefillDrainConfig lo = make_enabled_cfg();
        lo.wave_max_slots = 0;
        lo.wave_max_wait_ms = -10.0;
        const auto slo = sanitize_ul_prefill_drain_config(lo, false, 0.0, false);
        require(slo.enabled && slo.wave_max_slots == 1 && slo.wave_max_wait_ms == 0.0,
                "wave_max_slots < 1 clamps to 1 and negative wait clamps to 0");

        UlPrefillDrainConfig hi = make_enabled_cfg();
        hi.wave_max_slots = 32;
        hi.wave_max_wait_ms = std::nan("");
        const auto shi = sanitize_ul_prefill_drain_config(hi, false, 0.0, false);
        require(shi.enabled && shi.wave_max_slots == 8 && shi.wave_max_wait_ms == 0.0,
                "wave_max_slots > 8 clamps to 8 and NaN wait clamps to 0");

        UlPrefillDrainConfig infc = make_enabled_cfg();
        infc.wave_max_slots = 4;
        infc.wave_max_wait_ms = INFINITY;
        const auto sinf = sanitize_ul_prefill_drain_config(infc, false, 0.0, false);
        require(sinf.wave_max_slots == 4 && sinf.wave_max_wait_ms == 0.0,
                "Inf wait clamps to 0");
    }

    // ul_wave_enabled checks enabled && wave_max_slots >= 2 && batch_slots >= 2.
    {
        UlPrefillDrainConfig c = make_enabled_cfg();
        c.wave_max_slots = 1;
        require(!ul_wave_enabled(c, 8), "wave_max_slots=1 -> ul_wave_enabled false");
        c.wave_max_slots = 4;
        require(!ul_wave_enabled(c, 0), "batch_slots=0 -> ul_wave_enabled false");
        require(!ul_wave_enabled(c, 1), "batch_slots=1 -> ul_wave_enabled false");
        require(ul_wave_enabled(c, 2), "batch_slots=2 -> ul_wave_enabled true");
        require(ul_wave_enabled(c, 8), "batch_slots=8 -> ul_wave_enabled true");
        c.enabled = false;
        require(!ul_wave_enabled(c, 8), "enabled=false -> ul_wave_enabled false");
    }
    std::printf("PASS prefill_drain_policy_test (ul_wave sanitize & enabled)\n");
}

void test_ul_wave_arm_commit_and_guards() {
    UlPrefillDrainConfig cfg = make_enabled_cfg();
    cfg.wave_max_slots = 4;
    cfg.wave_max_wait_ms = 25000.0;

    auto arm = [&](int staged, double elapsed, bool req_w = true, bool writing = false,
                   bool all_cached = true, bool is_bg = false, bool no_preempt = false,
                   bool ahead = false, bool has_co = false, bool prefill_only = false,
                   bool ephemeral = false, bool has_dec = false, bool has_pic = false,
                   int admit = 0, long long admit_max = 128, int64_t ptoks = 262144,
                   bool short_w = false, size_t bslots = 8) {
        return should_arm_ul_wave_stage(cfg, bslots, staged, elapsed, req_w, writing, all_cached,
                                        is_bg, no_preempt, ahead, has_co, prefill_only, ephemeral,
                                        has_dec, has_pic, admit, admit_max, ptoks, short_w);
    };

    // K=4 wave: slots 0, 1, 2 stage; slot 3 (staged_count == 3, 3+1 == 4) does NOT stage.
    require(arm(0, 0.0), "K=4 slot 0 arms");
    require(arm(1, 5500.0), "K=4 slot 1 arms");
    require(arm(2, 11000.0), "K=4 slot 2 arms");
    require(!arm(3, 16500.0), "K=4 slot 3 (staged=3) must NOT arm");
    require(!arm(-1, 0.0), "negative staged_count rejected");

    // batch_slots < wave_max_slots caps effective K (batch_slots=2 -> stages slot 0 only, releases at slot 1).
    require(arm(0, 0.0, true, false, true, false, false, false, false, false, false, false, false, 0, 128, 262144, false, 2),
            "batch_slots=2 slot 0 arms");
    require(!arm(1, 1000.0, true, false, true, false, false, false, false, false, false, false, false, 1, 128, 262144, false, 2),
            "batch_slots=2 slot 1 (staged=1) must NOT arm");

    // All negative guard conditions for should_arm_ul_wave_stage.
    require(!arm(0, 0.0, /*req_w=*/false), "req_ul_wave=false rejected");
    require(!arm(0, 0.0, true, /*writing=*/true), "writing=true rejected");
    require(!arm(0, 0.0, true, false, /*all_cached=*/false), "!all_cached rejected");
    require(!arm(0, 0.0, true, false, true, /*is_bg=*/true), "is_bg rejected");
    require(!arm(0, 0.0, true, false, true, false, /*no_preempt=*/true), "no_preempt rejected");
    require(!arm(0, 0.0, true, false, true, false, false, /*ahead=*/true), "ahead rejected");
    require(!arm(0, 0.0, true, false, true, false, false, false, /*has_co=*/true), "has_co_set rejected");
    require(!arm(0, 0.0, true, false, true, false, false, false, false, /*prefill_only=*/true), "prefill_only rejected");
    require(!arm(0, 0.0, true, false, true, false, false, false, false, false, /*ephemeral=*/true), "ephemeral rejected");
    require(!arm(0, 0.0, true, false, true, false, false, false, false, false, false, /*has_dec=*/true), "has_decision rejected");
    require(!arm(0, 0.0, true, false, true, false, false, false, false, false, false, false, /*has_pic=*/true), "has_pictures rejected");
    require(!arm(0, 0.0, true, false, true, false, false, false, false, false, false, false, false, /*admit=*/-1), "admit<0 rejected");
    require(!arm(0, 0.0, true, false, true, false, false, false, false, false, false, false, false, 0, /*admit_max=*/1), "admit_max==1 rejected");
    require(!arm(0, 0.0, true, false, true, false, false, false, false, false, false, false, false, 0, 128, /*ptoks=*/65535), "prompt<65536 rejected");
    require(arm(0, 0.0, true, false, true, false, false, false, false, false, false, false, false, 0, 128, /*ptoks=*/65536), "prompt==65536 arms");
    require(!arm(0, 0.0, true, false, true, false, false, false, false, false, false, false, false, 0, 128, 262144, /*short_w=*/true), "has_short_waiter rejected");
    require(!arm(1, 25000.0), "wave_elapsed_ms == wave_max_wait_ms rejected");
    require(!arm(1, 30000.0), "wave_elapsed_ms > wave_max_wait_ms rejected");
    require(!arm(1, -1.0), "negative wave_elapsed_ms rejected");
    require(!arm(1, std::nan("")), "NaN wave_elapsed_ms rejected");

    // should_commit_ul_wave_stage matrix.
    require(should_commit_ul_wave_stage(cfg, 0, 0.0, true, true, 32768, true, false, false, false),
            "exact 32768 read commits slot 0");
    require(should_commit_ul_wave_stage(cfg, 2, 12000.0, true, true, 262144, true, false, false, false),
            "256K cold read commits slot 2 within wait cap");
    require(!should_commit_ul_wave_stage(cfg, 0, 0.0, true, true, 32767, true, false, false, false),
            "warm cache hit (32767 < 32768) must NOT commit");
    require(!should_commit_ul_wave_stage(cfg, 0, 0.0, true, true, 128, true, false, false, false),
            "warm multi-turn hit (128 read) must NOT commit");
    require(!should_commit_ul_wave_stage(cfg, 0, 0.0, false, true, 262144, true, false, false, false),
            "not armed -> false");
    require(!should_commit_ul_wave_stage(cfg, 0, 0.0, true, false, 262144, true, false, false, false),
            "!badm_goes_on (EOS/cancel) -> false");
    require(!should_commit_ul_wave_stage(cfg, 0, 0.0, true, true, 262144, false, false, false, false),
            "!all_cached -> false");
    require(!should_commit_ul_wave_stage(cfg, 0, 0.0, true, true, 262144, true, true, false, false),
            "has_short_waiter -> false");
    require(!should_commit_ul_wave_stage(cfg, 0, 0.0, true, true, 262144, true, false, true, false),
            "gave_way -> false");
    require(!should_commit_ul_wave_stage(cfg, 0, 0.0, true, true, 262144, true, false, false, true),
            "stopping -> false");
    require(!should_commit_ul_wave_stage(cfg, 1, 25000.0, true, true, 262144, true, false, false, false),
            "wave_elapsed_ms >= wave_max_wait_ms -> false");
    require(!should_commit_ul_wave_stage(cfg, 1, std::nan(""), true, true, 262144, true, false, false, false),
            "NaN wave_elapsed_ms -> false");
    std::printf("PASS prefill_drain_policy_test (ul_wave arm & commit guards)\n");
}

void test_ul_wave_cmd_filter_and_bgen_release() {
    auto keep = [](const std::string& s) {
        return ul_wave_cmd_keeps_staged(s.data(), s.size());
    };
    require(!ul_wave_cmd_keeps_staged(nullptr, 0), "nullptr -> false");
    require(!keep(""), "empty -> false");

    // Kept commands.
    require(keep("BSTOP 0"), "BSTOP kept");
    require(keep("BGEN 1 128 ul_wave=1 1,2,3"), "BGEN kept");
    require(keep("GSTOP"), "GSTOP exact kept");
    require(keep("GSTOP 1,2"), "GSTOP args kept");
    require(keep("GCOMP"), "GCOMP exact kept");
    require(keep("GCOMP g1 json 1 12"), "GCOMP args kept");
    require(keep("PROBE_PREFIX"), "PROBE_PREFIX exact kept");
    require(keep("PROBE_PREFIX 1,2,3"), "PROBE_PREFIX args kept");
    require(keep("PINS"), "PINS exact kept");
    require(keep("UNPIN"), "UNPIN exact kept");
    require(keep("UNPIN foo"), "UNPIN args kept");

    // Commands that must release staged slots immediately.
    require(!keep("GEN 128 1,2,3"), "GEN releases");
    require(!keep("GENI 128 image_pad=1 f 1,2,3"), "GENI releases");
    require(!keep("BGENI 1 128 image_pad=1 f 1,2,3"), "BGENI releases");
    require(!keep("BCO 1 1,2,3"), "BCO releases");
    require(!keep("BYIELD"), "BYIELD releases");
    require(!keep("BYIELD 0"), "BYIELD 0 releases");
    require(!keep("VRAM"), "VRAM releases");
    require(!keep("VRAM 1024"), "VRAM args release");
    require(!keep("PIN foo 1,2,3"), "PIN releases");
    require(!keep("PIN_CUR foo"), "PIN_CUR releases");
    require(!keep("PIN_LOAD foo"), "PIN_LOAD releases");
    require(!keep("SAVE /tmp/a"), "SAVE releases");
    require(!keep("RESTORE /tmp/a"), "RESTORE releases");
    require(!keep("FLUSH_CACHE"), "FLUSH_CACHE releases");
    require(!keep("FLUSH_CONV"), "FLUSH_CONV releases");
    require(!keep("SOPEN"), "SOPEN releases");
    require(!keep("PINS extra"), "PINS with extra arg does not match exact PINS");
    require(!keep("GSTOPX 1"), "GSTOPX does not match GSTOP");

    // ul_wave_bgen_should_release_before_read matrix.
    UlPrefillDrainConfig cfg = make_enabled_cfg();
    cfg.wave_max_slots = 4;
    cfg.wave_max_wait_ms = 25000.0;

    // 0 staged -> always false.
    require(!ul_wave_bgen_should_release_before_read(cfg, 0, 99999.0, false, true, true, true, true, true, true, true, 10, true),
            "staged_count==0 never releases");
    // Valid UL member (intermediate or final K-th slot) -> false (keep staged while prefilling).
    require(!ul_wave_bgen_should_release_before_read(cfg, 1, 5500.0, true, false, false, false, false, false, false, false, 262144, false),
            "valid UL slot 1 keeps staged");
    require(!ul_wave_bgen_should_release_before_read(cfg, 3, 16500.0, true, false, false, false, false, false, false, false, 65536, false),
            "valid final UL slot 3 keeps staged");
    // Any disqualifier releases before read.
    require(ul_wave_bgen_should_release_before_read(cfg, 1, 5500.0, false, false, false, false, false, false, false, false, 262144, false),
            "!all_cached releases before read");
    require(ul_wave_bgen_should_release_before_read(cfg, 1, 5500.0, true, false, false, false, false, false, false, false, 65535, false),
            "short prompt (<65536) releases before read");
    require(ul_wave_bgen_should_release_before_read(cfg, 1, 5500.0, true, true, false, false, false, false, false, false, 262144, false),
            "is_bg releases before read");
    require(ul_wave_bgen_should_release_before_read(cfg, 1, 5500.0, true, false, true, false, false, false, false, false, 262144, false),
            "no_preempt releases before read");
    require(ul_wave_bgen_should_release_before_read(cfg, 1, 5500.0, true, false, false, true, false, false, false, false, 262144, false),
            "prefill_only releases before read");
    require(ul_wave_bgen_should_release_before_read(cfg, 1, 5500.0, true, false, false, false, true, false, false, false, 262144, false),
            "ephemeral releases before read");
    require(ul_wave_bgen_should_release_before_read(cfg, 1, 5500.0, true, false, false, false, false, true, false, false, 262144, false),
            "has_decision releases before read");
    require(ul_wave_bgen_should_release_before_read(cfg, 1, 5500.0, true, false, false, false, false, false, true, false, 262144, false),
            "has_pictures releases before read");
    require(ul_wave_bgen_should_release_before_read(cfg, 1, 5500.0, true, false, false, false, false, false, false, true, 262144, false),
            "has_co_set releases before read");
    require(ul_wave_bgen_should_release_before_read(cfg, 1, 5500.0, true, false, false, false, false, false, false, false, 262144, true),
            "has_short_waiter releases before read");
    require(ul_wave_bgen_should_release_before_read(cfg, 1, 25000.0, true, false, false, false, false, false, false, false, 262144, false),
            "wave_elapsed_ms >= wave_max_wait_ms releases before read");
    require(ul_wave_bgen_should_release_before_read(cfg, 1, -1.0, true, false, false, false, false, false, false, false, 262144, false),
            "negative wave_elapsed_ms releases before read");
    require(ul_wave_bgen_should_release_before_read(cfg, 1, std::nan(""), true, false, false, false, false, false, false, false, 262144, false),
            "NaN wave_elapsed_ms releases before read");
    {
        UlPrefillDrainConfig zero_wait = cfg;
        zero_wait.wave_max_wait_ms = 0.0;
        require(ul_wave_bgen_should_release_before_read(zero_wait, 1, 0.0, true, false, false, false, false, false, false, false, 262144, false),
                "wave_max_wait_ms==0.0 fails closed and releases before read");
        UlPrefillDrainConfig nan_wait = cfg;
        nan_wait.wave_max_wait_ms = std::nan("");
        require(ul_wave_bgen_should_release_before_read(nan_wait, 1, 100.0, true, false, false, false, false, false, false, false, 262144, false),
                "NaN wave_max_wait_ms fails closed and releases before read");
        UlPrefillDrainConfig zero_min = cfg;
        zero_min.min_ul_prompt_tokens = 0;
        require(ul_wave_bgen_should_release_before_read(zero_min, 1, 100.0, true, false, false, false, false, false, false, false, 262144, false),
                "min_ul_prompt_tokens==0 fails closed and releases before read");
    }
    std::printf("PASS prefill_drain_policy_test (ul_wave cmd filter & bgen release)\n");
}

}  // namespace

int main() {
    test_default_disabled_and_non_ultra_byte_identical();
    test_strict_ul_thresholds_and_zero_false_triggers();
    test_cumulative_per_request_budget_across_128_chunks();
    test_mixed_load_short_waiter_and_active_co_set_abort();
    test_bounded_drain_caps_long_stream_and_simulated_64x256k();
    test_mid_drain_bstop_and_step_failure();
    test_explicit_env_overrides_win_unconditionally();
    test_partial_cache_and_bg_guards();
    test_ul_wave_sanitize_and_enabled();
    test_ul_wave_arm_commit_and_guards();
    test_ul_wave_cmd_filter_and_bgen_release();
    std::printf("ALL prefill_drain_policy_test PASSED\n");
    return 0;
}
