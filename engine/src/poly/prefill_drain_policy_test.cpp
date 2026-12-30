// Host-only unit tests for bounded ultra-long prefill drain-decode-first policy (no GPU required).
#include "prefill_drain_policy.hpp"
#include "prefill_slice.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

using strata::poly::PrefillPieceDecision;
using strata::poly::PrefillPieceInput;
using strata::poly::PrefillSliceConfig;
using strata::poly::PrefillSliceController;
using strata::poly::UlDrainRunResult;
using strata::poly::UlPrefillDrainConfig;
using strata::poly::compute_prefill_piece;
using strata::poly::drain_continue;
using strata::poly::effective_between_decode_budget_ms;
using strata::poly::format_prefill_chunk_trace_head;
using strata::poly::queued_line_is_short_waiter;
using strata::poly::resolve_ul_prefill_drain_enabled;
using strata::poly::run_ul_decode_drain;
using strata::poly::should_drain_before_ul_prefill;
using strata::poly::ul_prefill_drain_between_active;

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
    require(def.min_ul_unread_tokens == 16384, "default min_ul_unread_tokens == 16384");
    require(std::fabs(def.min_ul_piece_ms - 120.0) < 1e-9, "default min_ul_piece_ms == 120.0");
    require(def.short_waiter_threshold == 8192, "default short_waiter_threshold == 8192");
    require(std::fabs(def.drain_budget_ms - 2000.0) < 1e-9, "default drain_budget_ms == 2000.0");
    require(def.max_drain_steps == 256, "default max_drain_steps == 256");

    require(!should_drain_before_ul_prefill(def, true, true, 262144, false, false),
            "disabled config never drains before prefill");
    require(!ul_prefill_drain_between_active(def, true, 262144, 350.0, false, false),
            "disabled config never activates in between()");
    require(std::fabs(effective_between_decode_budget_ms(def, 40.0, true, 262144, 350.0, false, false) - 40.0) < 1e-9,
            "disabled config returns exact base_budget_ms");

    // Non-Metal host build keeps PrefillSliceConfig::from_env().ul_drain.enabled == false.
    PrefillSliceConfig cfg = PrefillSliceConfig::from_env();
    require(!cfg.ul_drain.enabled, "host/non-Metal default ul_drain must be disabled");
    cfg.auto_large_writing_chunk = true;
    PrefillSliceController ctl(cfg);
    require(!ctl.ul_drain_enabled(), "controller keeps ul_drain disabled");
    require(!ctl.should_drain_before_ul_prefill(true, true, 262144, false, false),
            "disabled controller never pre-drains");
    require(std::fabs(ctl.decode_budget_ms_between(350.0, true, 2048, 262144, false, false) - 40.0) < 1e-9,
            "disabled controller keeps exact 40 ms cap");
    require(!ctl.decode_burst_continue_between(1, 40.0, 350.0, true, 2048, 0.0, 262144, false, false),
            "disabled controller stops at exact 40 ms cap");
    // Legacy <=512 writing chunk keeps strict < 0.5*piece_ms (steps_done==0 with piece_ms==0 returns false).
    require(!ctl.decode_burst_continue_between(0, 0.0, 0.0, true, 512, 0.0, 262144, false, false),
            "disabled controller preserves strict legacy writing_chunk=512 behavior");
    std::printf("PASS prefill_drain_policy_test (default disabled / non-Ultra byte-identical)\n");
}

void test_short_interactive_zero_starvation() {
    const UlPrefillDrainConfig cfg = make_enabled_cfg();

    // Pre-read drain: short and medium unread prompts (< 16384) never engage.
    for (int64_t unread : {int64_t(0), int64_t(512), int64_t(2048), int64_t(4096), int64_t(8191),
                           int64_t(8192), int64_t(16383)}) {
        require(!should_drain_before_ul_prefill(cfg, true, true, unread, false, false),
                "unread < 16384 must not trigger pre-read drain");
    }
    // Exact threshold 16384 and 256K engage when writing && all_cached && !has_short_waiter && !is_bg.
    require(should_drain_before_ul_prefill(cfg, true, true, 16384, false, false),
            "unread == 16384 triggers pre-read drain");
    require(should_drain_before_ul_prefill(cfg, true, true, 262144, false, false),
            "unread == 256K triggers pre-read drain");
    require(!should_drain_before_ul_prefill(cfg, false, true, 262144, false, false),
            "!writing must not trigger pre-read drain");
    require(!should_drain_before_ul_prefill(cfg, true, true, 262144, true, false),
            "has_short_waiter blocks pre-read drain");

    // between(): short interactive requests (512, 4096) stay at exact 40 ms cap.
    PrefillSliceConfig sc{};
    sc.auto_large_writing_chunk = true;
    sc.ul_drain.enabled = true;
    PrefillSliceController ctl(sc);
    require(ctl.ul_drain_enabled(), "enabled Ultra config activates ul_drain");

    // 4096-tok request with normal 35 ms piece -> base min(17.5, 40) = 17.5 ms.
    require(!ctl.ul_drain_active_between(true, 4096, 35.0, false, false),
            "4096 unread + 35 ms piece must not engage UL drain");
    require(std::fabs(ctl.decode_budget_ms_between(35.0, true, 2048, 4096, false, false) - 17.5) < 1e-9,
            "4096 unread + 35 ms piece keeps base 17.5 ms budget");
    // Short 4096 prompt with OS hiccup piece_ms=200 ms: caller sets has_short_waiter=true (ids_n < 8192) -> exact 40 ms!
    require(!ctl.ul_drain_active_between(true, 2048, 200.0, /*has_short_waiter=*/true, false),
            "short prompt (has_short_waiter=true) blocks UL drain even on 200 ms hiccup");
    require(std::fabs(ctl.decode_budget_ms_between(200.0, true, 2048, 2048, true, false) - 40.0) < 1e-9,
            "short prompt stays capped at 40 ms");
    require(!ctl.decode_burst_continue_between(2, 40.0, 200.0, true, 2048, 12.0, 2048, true, false),
            "short prompt stops at 40 ms");

    // Boundary checks: 16383 + 119.99 ms -> off; 16384 + 50 ms -> on; 4096 (tail of 256K, !short_waiter) + 120.0 ms -> on.
    require(!ul_prefill_drain_between_active(cfg, true, 16383, 119.99, false, false),
            "below both 16384 tok and 120 ms thresholds stays off");
    require(ul_prefill_drain_between_active(cfg, true, 16384, 50.0, false, false),
            "exact 16384 unread engages UL drain");
    require(ul_prefill_drain_between_active(cfg, true, 4096, 120.0, false, false),
            "tail of 256K (!short_waiter) with exact 120.0 ms piece engages UL drain");
    require(std::fabs(effective_between_decode_budget_ms(cfg, 40.0, true, 4096, 120.0, false, false) - 2000.0) < 1e-9,
            "engaged UL drain lifts budget to 2000 ms");
    require(std::fabs(effective_between_decode_budget_ms(cfg, 2500.0, true, 200000, 300.0, false, false) - 2500.0) < 1e-9,
            "UL drain never shrinks base_budget_ms when base > drain_budget_ms");
    std::printf("PASS prefill_drain_policy_test (short interactive zero starvation)\n");
}

void test_mixed_load_short_waiter_aborts_immediately() {
    PrefillSliceConfig sc{};
    sc.auto_large_writing_chunk = true;
    sc.ul_drain.enabled = true;
    PrefillSliceController ctl(sc);

    // Simulate between() on a 256K prefill (piece_ms = 320 ms, remaining = 200K):
    // Steps 0..4 drain freely under 2000 ms budget; at step 5 (elapsed = 60 ms > 40 ms),
    // a short 2K interactive request arrives -> has_short_waiter flips true -> aborts immediately!
    double elapsed_ms = 0.0;
    int steps = 0;
    for (; steps < 5; ++steps) {
        require(ctl.decode_burst_continue_between(steps, elapsed_ms, 320.0, true, 2048, 12.0, 200000, false, false),
                "UL drain continues before short waiter arrives");
        elapsed_ms += 12.0;
    }
    require(elapsed_ms == 60.0, "5 steps * 12 ms == 60 ms");
    require(!ctl.decode_burst_continue_between(steps, elapsed_ms, 320.0, true, 2048, 12.0, 200000, true, false),
            "short waiter arrival mid-drain immediately aborts and returns to 40 ms cap");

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
    require(!res.step_failed && res.steps == 3, "pre-read drain aborts immediately at step 3 on short waiter");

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
    std::printf("PASS prefill_drain_policy_test (mixed load short-waiter abort & line parser)\n");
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
        require(r.steps == 133, "133 steps * 15 ms = 1995 ms; 1995 + 7.5 >= 2000 stops cleanly");
        require(sim_ms <= 2000.0, "never overshoots 2000 ms budget");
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
        require(sim_ms < 2000.0, "step cap tripped before time cap");
    }

    // 3) Predictive pad and non-finite fail-closed behavior in drain_continue().
    require(drain_continue(cfg, 0, 0.0, 2000.0, 0.0), "step 0 always runs when bounds valid");
    require(drain_continue(cfg, 10, 1990.0, 2000.0, 15.0), "1990 + 7.5 < 2000 continues");
    require(!drain_continue(cfg, 10, 1995.0, 2000.0, 15.0), "1995 + 7.5 >= 2000 stops");
    require(!drain_continue(cfg, 256, 100.0, 2000.0, 1.0), "steps_done == 256 stops");
    require(!drain_continue(cfg, -1, 0.0, 2000.0, 0.0), "negative steps_done fail-closed");
    require(!drain_continue(cfg, 1, std::nan(""), 2000.0, 10.0), "NaN elapsed fail-closed");
    require(!drain_continue(cfg, 1, 100.0, std::nan(""), 10.0), "NaN budget fail-closed");
    require(!drain_continue(cfg, 1, 100.0, 0.0, 10.0), "zero budget fail-closed");
    require(drain_continue(cfg, 1, 100.0, 2000.0, std::nan("")), "NaN last_step_ms clamps pad to 0");
    require(drain_continue(cfg, 1, 100.0, 2000.0, -50.0), "negative last_step_ms clamps pad to 0");

    // 4) Simulated 64x256K handoff: Slot 0 generates 128 tokens (32 steps * 15 ms = 480 ms)
    //    during pre-read drain before Slot 1 chunk 0 -> 0 prefill stalls (max ITL == 15 ms),
    //    then Slot 1 enters prefill with writing==false -> full unfragmented 4096-tok chunks!
    {
        PrefillSliceConfig sc{};
        sc.auto_large_writing_chunk = true;
        sc.ul_drain.enabled = true;
        PrefillSliceController ctl(sc);

        int slot0_rem = 127;
        double sim_ms = 0.0;
        double max_itl_ms = 0.0;
        require(ctl.should_drain_before_ul_prefill(slot0_rem > 0, true, 262144, false, false),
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
        require(max_itl_ms <= 15.0 && sim_ms == 480.0, "Slot 0 suffers zero 356 ms stalls");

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
                slot_active = false;  // step() ends the cancelled slot on this very step
            } else if (sim_ms >= 48.0) {
                bstop_queued = true;  // BSTOP arrives after step 4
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
    // Direct resolver checks.
    require(resolve_ul_prefill_drain_enabled(true, false, 0.0, false), "tier default true with no overrides -> true");
    require(!resolve_ul_prefill_drain_enabled(false, false, 0.0, false), "tier default false -> false");
    require(!resolve_ul_prefill_drain_enabled(true, true, 0.0, false), "MIXED_BATCH=1 overrides to false");
    require(!resolve_ul_prefill_drain_enabled(true, false, 200.0, false), "decode_gap_ms>0 overrides to false");
    require(!resolve_ul_prefill_drain_enabled(true, false, 0.0, true), "explicit BATCH_DECODE_CAP_MS overrides to false");

    // PrefillSliceController constructor enforces override precedence even if caller flips ul_drain.enabled=true.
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
    // Env round-trip for batch_decode_cap_explicit (zero new getenv() calls; reuses STRATA_POLY_BATCH_DECODE_CAP_MS).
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
    require(!ctl.should_drain_before_ul_prefill(true, /*all_cached=*/false, 262144, false, false),
            "!all_cached must never pre-drain");
    require(!ctl.ul_drain_active_between(/*all_cached=*/false, 262144, 500.0, false, false),
            "!all_cached must never engage UL drain in between()");
    require(std::fabs(ctl.decode_budget_ms_between(500.0, false, 2048, 262144, false, false) - 250.0) < 1e-9,
            "!all_cached keeps exact legacy 0.5*piece_ms budget");
    require(!ctl.decode_burst_continue_between(0, 0.0, 0.0, false, 2048, 0.0, 262144, false, false),
            "!all_cached keeps strict legacy < 0.5*piece_ms");

    // is_bg=true keeps explicit bg_prefill_chunk scheduling undisturbed.
    require(!ctl.should_drain_before_ul_prefill(true, true, 262144, false, /*is_bg=*/true),
            "is_bg=true skips pre-read UL drain");
    require(!ctl.ul_drain_active_between(true, 262144, 350.0, false, /*is_bg=*/true),
            "is_bg=true skips between() UL drain");
    require(std::fabs(ctl.decode_budget_ms_between(350.0, true, 2048, 262144, false, true) - 40.0) < 1e-9,
            "is_bg=true keeps base budget");

    // Trace head helper smoke check.
    char head[256];
    format_prefill_chunk_trace_head(head, sizeof(head), ctl, 4096, 262144, 2048, 0, 2048);
    require(std::strstr(head, "\"tokens_done\":4096") != nullptr &&
                std::strstr(head, "\"tokens_total\":262144") != nullptr,
            "format_prefill_chunk_trace_head formats baseline fields");
    std::printf("PASS prefill_drain_policy_test (!all_cached & is_bg guards)\n");
}

}  // namespace

int main() {
    test_default_disabled_and_non_ultra_byte_identical();
    test_short_interactive_zero_starvation();
    test_mixed_load_short_waiter_aborts_immediately();
    test_bounded_drain_caps_long_stream_and_simulated_64x256k();
    test_mid_drain_bstop_and_step_failure();
    test_explicit_env_overrides_win_unconditionally();
    test_partial_cache_and_bg_guards();
    std::printf("ALL prefill_drain_policy_test PASSED\n");
    return 0;
}
