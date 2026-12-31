// Host-only unit tests for PrefillSliceController (no GPU required).
#include "prefill_slice.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using strata::poly::PrefillSliceConfig;
using strata::poly::PrefillSliceController;

void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "prefill_slice_test FAILED: %s\n", msg);
        std::exit(1);
    }
}

void test_disabled_default_is_legacy_byte_identical() {
    PrefillSliceConfig cfg;  // enabled = false
    PrefillSliceController ctl(cfg);
    require(!ctl.enabled(), "default must be disabled (opt-in)");
    require(ctl.next_chunk(1024, false, true) == 0, "not writing -> 0");
    require(ctl.next_chunk(1024, true, true) == 512, "disabled -> exact 512");
    require(ctl.next_chunk(256, true, true) == 256, "disabled -> min(max_rows, 512)");
    require(std::fabs(ctl.decode_budget_ms(100.0, true) - 50.0) < 1e-9, "disabled -> 0.5 * piece_ms");
    require(!ctl.decode_burst_continue(0, 0.0, 0.0, true), "disabled -> strict < 0.5*piece_ms");
    ctl.observe_chunk(512, 120.0, 1024, true);
    require(ctl.next_chunk(1024, true, true) == 512, "disabled ignores observations");
}

void test_partial_cache_m4_never_shrinks_below_512() {
    PrefillSliceConfig cfg;
    cfg.enabled = true;
    cfg.target_slice_ms = 20.0;
    cfg.min_chunk = 64;
    cfg.max_chunk = 512;
    PrefillSliceController ctl(cfg);

    require(!ctl.active(/*all_cached=*/false), "!all_cached must keep controller inactive");
    require(ctl.next_chunk(1024, true, false) == 512, "!all_cached must return exact 512");
    require(ctl.next_chunk(256, true, false) == 256, "!all_cached respects max_rows < 512");
    require(std::fabs(ctl.decode_budget_ms(800.0, false) - 400.0) < 1e-9, "!all_cached keeps legacy 0.5*piece_ms");
    ctl.observe_chunk(512, 950.0, 1024, false);
    require(ctl.next_chunk(1024, true, false) == 512, "!all_cached never shrinks below 512");
}

void test_all_cached_multiples_of_64_and_adaptation() {
    PrefillSliceConfig cfg;
    cfg.enabled = true;
    cfg.target_slice_ms = 20.0;
    cfg.min_chunk = 64;
    cfg.max_chunk = 512;
    PrefillSliceController ctl(cfg);

    // Cold start conservatively at 128 (multiple of 64 in [64, 512])
    const int64_t c0 = ctl.next_chunk(1024, true, true);
    require(c0 == 128 && (c0 % 64 == 0), "cold start chunk should be 128");

    // Slow chunk (>20 ms) shrinks to 64
    ctl.observe_chunk(128, 36.0, 1024, true);
    const int64_t c1 = ctl.next_chunk(1024, true, true);
    require(c1 == 64 && (c1 % 64 == 0), "36ms at 128 tok should shrink to 64");

    // Anomalous OS pause outlier (>10x target = 200ms) is ignored
    const double ewma_before = ctl.ewma_chunk_ms();
    ctl.observe_chunk(64, 250.0, 1024, true);
    require(std::fabs(ctl.ewma_chunk_ms() - ewma_before) < 1e-9, "outlier >10x target must be ignored");

    // Fast chunks (<0.75 * target = 15 ms) ramp up smoothly by +64 up to 512
    for (int i = 0; i < 20; ++i) {
        const int64_t cur = ctl.next_chunk(1024, true, true);
        require(cur >= 64 && cur <= 512 && (cur % 64 == 0), "chunk must stay 64-aligned in [64,512]");
        ctl.observe_chunk(cur, 8.0, 1024, true);
    }
    require(ctl.next_chunk(1024, true, true) == 512, "fast prefill should ramp up to 512");

    // When writing stops, reverts to 0 (full solo kPiece * max_rows)
    require(ctl.next_chunk(1024, false, true) == 0, "solo prefill reverts to 0");

    // Active (MIXED_BATCH=1) predictive decode cap respects steps_done==0 guarantee and 0.5*last_step_ms pad
    require(ctl.decode_burst_continue(0, 0.0, 40.0, true, 0, 18.0), "active steps_done==0 always returns true");
    require(!ctl.decode_burst_continue(1, 15.0, 40.0, true, 0, 12.0), "active 15 + 6 >= 20 stops");
    require(ctl.decode_burst_continue(1, 13.0, 40.0, true, 0, 12.0), "active 13 + 6 < 20 continues");
}

void test_weight_floor_guard_prevents_collapse() {
    PrefillSliceConfig cfg;
    cfg.enabled = true;
    cfg.target_slice_ms = 20.0;
    cfg.min_chunk = 64;
    cfg.max_chunk = 512;
    PrefillSliceController ctl(cfg);

    // Ramp up to >=256 first
    for (int i = 0; i < 3; ++i) ctl.observe_chunk(ctl.next_chunk(1024, true, true), 10.0, 1024, true);
    const int64_t c_hi = ctl.next_chunk(1024, true, true);
    require(c_hi >= 256, "ramped to >=256");

    // First >target sample shrinks
    ctl.observe_chunk(c_hi, 25.0, 1024, true);
    const int64_t after_first = ctl.next_chunk(1024, true, true);
    require(after_first < c_hi, "first >target sample shrinks");

    // Now suppose shrinking to `after_first` still took 23ms (<15% drop from 25ms -> weight floor!)
    ctl.observe_chunk(after_first, 23.0, 1024, true);
    require(ctl.next_chunk(1024, true, true) == after_first, "weight-floor guard must hold chunk steady");
}

void test_simulated_clock_room_a_tpot_under_25ms() {
    // Injectable simulated clock: Room A decoding at 4 ms/step alongside Room B 16K prefill
    // at M5+MPP speed (T(c) = 6 ms fixed + 0.08 ms/tok -> 128 tok = 16.24 ms, 256 tok = 26.48 ms).
    PrefillSliceConfig cfg;
    cfg.enabled = true;
    cfg.target_slice_ms = 20.0;
    cfg.min_chunk = 64;
    cfg.max_chunk = 512;
    cfg.decode_share = 0.5;
    PrefillSliceController ctl(cfg);

    double sim_clock_ms = 0.0;
    const double step_ms = 4.0;
    int64_t prefill_rem = 16384;
    double last_tok_ms = 0.0;
    double max_tpot_ms = 0.0;
    int decode_tokens = 0;

    while (prefill_rem > 0) {
        const int64_t c = std::min(prefill_rem, ctl.next_chunk(1024, true, true));
        require(c >= 64 && c <= 512 && (c % 64 == 0), "simulated chunk 64-aligned");
        const double piece_ms = 6.0 + 0.08 * static_cast<double>(c);
        sim_clock_ms += piece_ms;
        prefill_rem -= c;

        ctl.observe_chunk(c, piece_ms, 1024, true);

        const double burst_t0 = sim_clock_ms;
        int steps = 0;
        while (ctl.decode_burst_continue(steps, sim_clock_ms - burst_t0, piece_ms, true)) {
            sim_clock_ms += step_ms;
            const double gap = sim_clock_ms - last_tok_ms;
            if (decode_tokens > 0 && gap > max_tpot_ms) max_tpot_ms = gap;
            last_tok_ms = sim_clock_ms;
            ++decode_tokens;
            ++steps;
        }
        require(steps >= 1, "at least 1 decode step per prefill slice");
    }

    require(decode_tokens > 100, "Room A produced continuous decode tokens");
    // Steady-state max gap should stay well below 25 ms (16.24 ms slice + 4 ms step = 20.24 ms)
    require(max_tpot_ms < 25.0, "simulated Room A max TPOT must stay < 25 ms");
    std::printf("PASS prefill_slice_test (simulated 16K concurrent max_tpot=%.2f ms, decode_toks=%d)\n",
                max_tpot_ms, decode_tokens);
}

void test_byield_min_remaining_512_alignment() {
    // Matches server.py YIELD_MIN_REMAINING_TOKENS = 512 and main.cpp kBatchDenseSoloPieceMax = 512
    // with inclusive remaining >= yield_min check.
    require(PrefillSliceController::kLegacyWritingChunk == 512, "legacy writing chunk must be 512");

    PrefillSliceController legacy_ctl(PrefillSliceConfig{});  // enabled = false
    const int64_t legacy_min_cached = legacy_ctl.byield_min_remaining(512, true);
    const int64_t legacy_min_partial = legacy_ctl.byield_min_remaining(512, false);
    require(legacy_min_cached == 512, "legacy byield_min_remaining(512, true) == 512");
    require(legacy_min_partial == 512, "legacy byield_min_remaining(512, false) == 512");
    require(512 >= legacy_min_cached, "exact 512 remaining must be eligible for BYIELD");
    require(!(511 >= legacy_min_cached), "511 remaining must be rejected for BYIELD");

    PrefillSliceConfig active_cfg;
    active_cfg.enabled = true;
    PrefillSliceController active_ctl(active_cfg);
    require(active_ctl.byield_min_remaining(512, true) == 512, "active 512 piece -> 512 min remaining");
    require(active_ctl.byield_min_remaining(256, true) == 256, "active 256 piece -> 256 min remaining");
    require(active_ctl.byield_min_remaining(64, true) == 128, "active 64 piece floors min remaining at 128");
    require(active_ctl.byield_min_remaining(512, false) == 512, "inactive (!all_cached) keeps 512");
}

void test_batch_prefill_chunk_and_decode_cap() {
    // 1) Auto Apple10 PREFILL_A10=1 with all_cached -> min(max_rows, 2048); default config stays false -> 512
    {
        PrefillSliceConfig def_cfg;
        require(!def_cfg.auto_large_writing_chunk, "auto_large_writing_chunk must default to false");
        PrefillSliceConfig cfg;
        cfg.enabled = false;
        cfg.auto_large_writing_chunk = true;
        PrefillSliceController ctl(cfg);
        require(ctl.next_chunk(2048, false, true) == 0, "auto A10 not writing -> 0");
        require(ctl.next_chunk(2048, true, true) == 2048, "auto A10 all_cached max_rows=2048 -> 2048");
        require(ctl.next_chunk(1024, true, true) == 1024, "auto A10 all_cached max_rows=1024 -> 1024");
        require(ctl.next_chunk(4096, true, true) == 2048, "auto A10 all_cached max_rows=4096 -> capped at 2048");
        // !all_cached guard (e.g. 16 GB M4 partial expert cache): strictly 512 + legacy 0.5*piece_ms!
        require(ctl.next_chunk(2048, true, false) == 512, "auto A10 !all_cached -> strictly 512");
        require(std::fabs(ctl.decode_budget_ms(300.0, false, 2048) - 150.0) < 1e-9,
                "!all_cached must keep legacy 0.5 * piece_ms even if chunk arg > 512");
        require(!ctl.decode_burst_continue(0, 0.0, 0.0, false, 2048),
                "!all_cached keeps strict legacy < 0.5 * piece_ms");
        // When writing_chunk > 512 and all_cached: capped at batch_decode_cap_ms (40 ms default) with >=1 step!
        require(std::fabs(ctl.decode_budget_ms(300.0, true, 2048) - 40.0) < 1e-9,
                "writing_chunk=2048 caps decode budget at 40 ms instead of 150 ms");
        require(std::fabs(ctl.decode_budget_ms(40.0, true, 2048) - 20.0) < 1e-9,
                "writing_chunk=2048 keeps min(0.5*piece_ms, 40 ms)");
        require(ctl.decode_burst_continue(0, 0.0, 0.0, true, 2048),
                "writing_chunk>512 guarantees >=1 decode step at chunk boundary");
        require(ctl.decode_burst_continue(1, 39.0, 300.0, true, 2048),
                "writing_chunk>512 continues below 40 ms cap when last_step_ms=0");
        require(!ctl.decode_burst_continue(1, 40.0, 300.0, true, 2048),
                "writing_chunk>512 stops at 40 ms cap");
        // Predictive cap: a 35 ms step at elapsed=39 ms (39 + 17.5 = 56.5 >= 40) must NOT launch a 2nd step!
        require(!ctl.decode_burst_continue(1, 39.0, 300.0, true, 2048, 35.0),
                "predictive cap blocks 2nd 35 ms step at elapsed=39 ms (budget=40 ms)");
        require(!ctl.decode_burst_continue(1, 25.0, 300.0, true, 2048, 35.0),
                "predictive cap blocks 2nd 35 ms step at elapsed=25 ms (25 + 17.5 = 42.5 >= 40)");
        require(ctl.decode_burst_continue(1, 20.0, 300.0, true, 2048, 35.0),
                "predictive cap allows 2nd step when elapsed + 0.5*last_step_ms < budget (20 + 17.5 < 40)");
        require(ctl.decode_burst_continue(0, 100.0, 0.0, true, 2048, 35.0),
                "steps_done==0 always guarantees >=1 decode step even with large last_step_ms");
        require(ctl.decode_burst_continue(1, 39.0, 300.0, true, 2048, -10.0),
                "negative last_step_ms clamped to 0");
        require(ctl.decode_burst_continue(1, 39.0, 300.0, true, 2048, std::nan("")),
                "NaN last_step_ms ignored safely");
        // When writing_chunk <= 512: legacy 0.5 * piece_ms
        require(std::fabs(ctl.decode_budget_ms(300.0, true, 512) - 150.0) < 1e-9,
                "writing_chunk=512 keeps legacy 0.5 * piece_ms");
        require(!ctl.decode_burst_continue(0, 0.0, 0.0, true, 512),
                "writing_chunk=512 keeps strict legacy < 0.5 * piece_ms");
    }

    // 2) Rollback: explicit 0 or 512 overrides auto A10 back to exact 512
    {
        PrefillSliceConfig cfg;
        cfg.auto_large_writing_chunk = true;
        cfg.batch_prefill_chunk = 0;
        PrefillSliceController ctl0(cfg);
        require(ctl0.next_chunk(2048, true, true) == 512, "explicit chunk=0 reverts auto A10 to 512");

        cfg.batch_prefill_chunk = 512;
        PrefillSliceController ctl512(cfg);
        require(ctl512.next_chunk(2048, true, true) == 512, "explicit chunk=512 returns 512");
    }

    // 3) Explicit positive chunks (1024, 1500->1472, 4096 without truncation) + custom decode cap
    {
        PrefillSliceConfig cfg;
        cfg.auto_large_writing_chunk = false;
        cfg.batch_prefill_chunk = 1024;
        cfg.batch_decode_cap_ms = 25.0;
        PrefillSliceController ctl(cfg);
        require(ctl.next_chunk(2048, true, true) == 1024, "explicit 1024 honored when all_cached");
        require(ctl.next_chunk(2048, true, false) == 512, "explicit 1024 blocked when !all_cached");
        require(std::fabs(ctl.decode_budget_ms(200.0, true, 1024) - 25.0) < 1e-9,
                "custom batch_decode_cap_ms=25.0 honored");

        cfg.batch_prefill_chunk = 1500;
        PrefillSliceController ctl_round(cfg);
        require(ctl_round.next_chunk(2048, true, true) == 1472, "non-multiple of 64 rounds down to 1472");
        cfg.batch_prefill_chunk = 4096;
        PrefillSliceController ctl4k(cfg);
        require(ctl4k.next_chunk(4096, true, true) == 4096, "explicit 4096 chunk honored without truncation");
        require(ctl4k.next_chunk(2048, true, true) == 2048, "explicit 4096 clamped to max_rows=2048");
        require(ctl4k.next_chunk(4096, true, false) == 512, "explicit 4096 blocked when !all_cached");
    }

    // 4) Environment parsing round-trip via PrefillSliceConfig::from_env()
    {
#if !defined(_WIN32)
        setenv("STRATA_POLY_BATCH_PREFILL_CHUNK", "4096", 1);
        setenv("STRATA_POLY_BATCH_DECODE_CAP_MS", "35.5", 1);
        const PrefillSliceConfig env_cfg = PrefillSliceConfig::from_env();
        require(env_cfg.batch_prefill_chunk == 4096, "from_env parses STRATA_POLY_BATCH_PREFILL_CHUNK=4096");
        require(std::fabs(env_cfg.batch_decode_cap_ms - 35.5) < 1e-9,
                "from_env parses STRATA_POLY_BATCH_DECODE_CAP_MS=35.5");

        setenv("STRATA_POLY_BATCH_PREFILL_CHUNK", "0", 1);
        const PrefillSliceConfig env_zero = PrefillSliceConfig::from_env();
        require(env_zero.batch_prefill_chunk == 0, "from_env parses STRATA_POLY_BATCH_PREFILL_CHUNK=0");

        setenv("STRATA_POLY_BATCH_PREFILL_CHUNK", "-1", 1);
        PrefillSliceConfig env_auto = PrefillSliceConfig::from_env();
        require(env_auto.batch_prefill_chunk == -1, "from_env parses STRATA_POLY_BATCH_PREFILL_CHUNK=-1 as auto");
        env_auto.auto_large_writing_chunk = true;
        require(PrefillSliceController(env_auto).next_chunk(4096, true, true) == 2048,
                "STRATA_POLY_BATCH_PREFILL_CHUNK=-1 with auto_large_writing_chunk=true returns 2048");
        env_auto.auto_large_writing_chunk = false;
        require(PrefillSliceController(env_auto).next_chunk(4096, true, true) == 512,
                "STRATA_POLY_BATCH_PREFILL_CHUNK=-1 with auto_large_writing_chunk=false returns 512");
        unsetenv("STRATA_POLY_BATCH_PREFILL_CHUNK");
        unsetenv("STRATA_POLY_BATCH_DECODE_CAP_MS");
        const PrefillSliceConfig env_unset = PrefillSliceConfig::from_env();
        require(env_unset.batch_prefill_chunk == -1, "unset STRATA_POLY_BATCH_PREFILL_CHUNK defaults to -1 (auto)");
        require(std::fabs(env_unset.batch_decode_cap_ms - 40.0) < 1e-9,
                "unset STRATA_POLY_BATCH_DECODE_CAP_MS defaults to 40.0");
#endif
    }
    std::printf("PASS prefill_slice_test (batch_prefill_chunk + batch_decode_cap_ms + !all_cached guard)\n");
}

void test_decode_gap_ms_mode() {
    // 1) decode_gap_ms == 0 is byte-identical to legacy
    {
        PrefillSliceConfig cfg;
        cfg.decode_gap_ms = 0.0;
        PrefillSliceController ctl(cfg);
        require(!ctl.gap_active(true), "decode_gap_ms=0 -> gap_active false");
        require(ctl.next_chunk(4096, true, true) == 512, "decode_gap_ms=0 -> 512");
        require(std::fabs(ctl.decode_budget_ms(100.0, true) - 50.0) < 1e-9, "decode_gap_ms=0 -> 0.5 * piece_ms");
        require(!ctl.decode_burst_continue(0, 0.0, 0.0, true), "decode_gap_ms=0 -> strict legacy");
        require(ctl.byield_min_remaining(64, true) == 64, "decode_gap_ms=0 -> legacy byield_min_remaining");
    }

    // 2) decode_gap_ms == 400: conservative start 512, shrink on slow 2.0 ms/tok -> 192, weight-floor guard
    {
        PrefillSliceConfig cfg;
        cfg.decode_gap_ms = 400.0;
        PrefillSliceController ctl(cfg);
        require(ctl.gap_active(true), "decode_gap_ms=400 all_cached -> gap_active");
        require(!ctl.gap_active(false), "decode_gap_ms=400 !all_cached -> inactive");
        require(ctl.next_chunk(4096, false, true) == 0, "decode_gap_ms=400 not writing -> 0");
        require(ctl.next_chunk(4096, true, true) == 512, "decode_gap_ms=400 conservative first chunk -> 512");
        require(ctl.next_chunk(4096, true, false) == 512, "decode_gap_ms=400 !all_cached floor -> 512");
        require(ctl.byield_min_remaining(64, true) == 128, "decode_gap_ms=400 byield min 128");
        require(ctl.byield_min_remaining(64, false) == 64, "decode_gap_ms=400 !all_cached byield legacy");

        // Anomalous pause (> 10 * 400 = 4000 ms) ignored
        ctl.observe_chunk(512, 5000.0, 4096, true);
        require(ctl.next_chunk(4096, true, true) == 512, "decode_gap_ms ignores >10x outlier");

        // Slow 2.0 ms/tok: 512 * 2.0 = 1024 ms -> floor(400 / 2.0) = 200 -> round_down_64 = 192
        ctl.observe_chunk(512, 1024.0, 4096, true);
        require(ctl.next_chunk(4096, true, true) == 192, "decode_gap_ms slow 2.0 ms/tok shrinks to 192");

        // Weight-floor guard: shrinking 512 -> 192 only dropped 1024 -> 950 (<15%) and still > 400 ms -> hold 192
        ctl.observe_chunk(192, 950.0, 4096, true);
        require(ctl.next_chunk(4096, true, true) == 192, "decode_gap_ms weight-floor guard holds 192");

        // !all_cached never shrinks below 512 and ignores observation
        ctl.observe_chunk(512, 2000.0, 4096, false);
        require(ctl.next_chunk(4096, true, false) == 512, "decode_gap_ms !all_cached stays 512");

        // At least 1 decode step guaranteed per chunk boundary, then bounded by min(decode_share*piece_ms, cap)
        require(ctl.decode_burst_continue(0, 0.0, 0.0, true, 192, 50.0), "decode_gap_ms guarantees >=1 step");
        require(std::fabs(ctl.decode_budget_ms(400.0, true, 192) - 40.0) < 1e-9, "decode_gap_ms caps at batch_decode_cap_ms");
        require(std::fabs(ctl.decode_budget_ms(50.0, true, 192) - 25.0) < 1e-9, "decode_gap_ms uses min(share*piece, cap)");
        require(!ctl.decode_burst_continue(1, 30.0, 400.0, true, 192, 25.0), "decode_gap_ms stops when elapsed+pad >= budget");
    }

    // 3) Fast 0.1 ms/tok grows beyond 512 up to round_down_64(400/0.1)=3968 (and 0.09 -> max_rows=4096)
    {
        PrefillSliceConfig cfg;
        cfg.decode_gap_ms = 400.0;
        PrefillSliceController ctl(cfg);
        ctl.observe_chunk(512, 51.2, 4096, true);
        require(ctl.next_chunk(4096, true, true) == 3968, "decode_gap_ms fast 0.1 ms/tok grows to 3968");
        ctl.observe_chunk(512, 51.2, 2048, true);
        require(ctl.next_chunk(2048, true, true) == 2048, "decode_gap_ms fast 0.1 ms/tok clamps to max_rows=2048");
        ctl.observe_chunk(512, 40.0, 4096, true);
        require(ctl.next_chunk(4096, true, true) == 4096, "decode_gap_ms very fast grows to max_rows=4096");
    }

    // 4) MIXED_BATCH=1 takes precedence over decode_gap_ms
    {
        PrefillSliceConfig cfg;
        cfg.enabled = true;
        cfg.target_slice_ms = 20.0;
        cfg.min_chunk = 64;
        cfg.max_chunk = 512;
        cfg.decode_gap_ms = 400.0;
        PrefillSliceController ctl(cfg);
        require(ctl.active(true) && !ctl.gap_active(true), "MIXED_BATCH=1 takes precedence over decode_gap_ms");
        require(ctl.next_chunk(4096, true, true) == 128, "MIXED_BATCH=1 cold start stays 128");
        ctl.observe_chunk(128, 12.8, 4096, true);
        require(ctl.next_chunk(4096, true, true) == 192, "MIXED_BATCH=1 adapts by +64 up to 512");
    }

    // 5) Environment parsing & clamping
    {
#if !defined(_WIN32)
        unsetenv("STRATA_POLY_PREFILL_DECODE_GAP_MS");
        require(PrefillSliceConfig::from_env().decode_gap_ms == 0.0, "unset DECODE_GAP_MS defaults to 0.0");
        setenv("STRATA_POLY_PREFILL_DECODE_GAP_MS", "400", 1);
        require(std::fabs(PrefillSliceConfig::from_env().decode_gap_ms - 400.0) < 1e-9, "DECODE_GAP_MS=400");
        setenv("STRATA_POLY_PREFILL_DECODE_GAP_MS", "5", 1);
        require(std::fabs(PrefillSliceConfig::from_env().decode_gap_ms - 20.0) < 1e-9, "DECODE_GAP_MS clamps low to 20");
        setenv("STRATA_POLY_PREFILL_DECODE_GAP_MS", "25000", 1);
        require(std::fabs(PrefillSliceConfig::from_env().decode_gap_ms - 10000.0) < 1e-9, "DECODE_GAP_MS clamps high to 10000");
        unsetenv("STRATA_POLY_PREFILL_DECODE_GAP_MS");
#endif
    }
    std::printf("PASS prefill_slice_test (decode_gap_ms mode)\n");
}

void test_align_cache_every_for_max_rows() {
    using strata::poly::align_cache_every_for_max_rows;

    // 1) Default OFF: keeps original every regardless of max_rows.
    require(align_cache_every_for_max_rows(2048, 4096, false, false) == 2048,
            "align_cache_every OFF keeps every=2048");
    // 2) Enabled + implicit every + max_rows > every: raises every to max_rows.
    require(align_cache_every_for_max_rows(2048, 4096, false, true) == 4096,
            "align_cache_every ON raises every 2048 -> 4096");
    // 3) Explicit --prompt-cache-every always wins even when enabled.
    require(align_cache_every_for_max_rows(2048, 4096, true, true) == 2048,
            "align_cache_every ON preserves explicit --prompt-cache-every");
    // 4) Small max_rows (e.g. 1024 <= 2048): does not shrink every.
    require(align_cache_every_for_max_rows(2048, 1024, false, true) == 2048,
            "align_cache_every ON does not shrink every when max_rows <= every");
    // 5) Periodic checkpoints disabled (every == 0): stays 0.
    require(align_cache_every_for_max_rows(0, 4096, false, true) == 0,
            "align_cache_every ON keeps every=0");

#if !defined(_WIN32)
    unsetenv("STRATA_POLY_ALIGN_CACHE_EVERY");
    require(!PrefillSliceConfig::env_truthy("STRATA_POLY_ALIGN_CACHE_EVERY", false),
            "unset STRATA_POLY_ALIGN_CACHE_EVERY defaults to false");
    require(PrefillSliceConfig::env_truthy("STRATA_POLY_ALIGN_CACHE_EVERY", true),
            "unset STRATA_POLY_ALIGN_CACHE_EVERY follows true tier default");
    require(align_cache_every_for_max_rows(
                2048, 4096, false, PrefillSliceConfig::env_truthy("STRATA_POLY_ALIGN_CACHE_EVERY", true)) == 4096,
            "unset STRATA_POLY_ALIGN_CACHE_EVERY with true tier default aligns 2048 -> 4096");
    setenv("STRATA_POLY_ALIGN_CACHE_EVERY", "1", 1);
    require(PrefillSliceConfig::env_truthy("STRATA_POLY_ALIGN_CACHE_EVERY", false),
            "STRATA_POLY_ALIGN_CACHE_EVERY=1 parses true");
    setenv("STRATA_POLY_ALIGN_CACHE_EVERY", "0", 1);
    require(!PrefillSliceConfig::env_truthy("STRATA_POLY_ALIGN_CACHE_EVERY", false),
            "STRATA_POLY_ALIGN_CACHE_EVERY=0 parses false");
    require(!PrefillSliceConfig::env_truthy("STRATA_POLY_ALIGN_CACHE_EVERY", true),
            "STRATA_POLY_ALIGN_CACHE_EVERY=0 overrides true tier default");
    require(align_cache_every_for_max_rows(
                2048, 4096, false, PrefillSliceConfig::env_truthy("STRATA_POLY_ALIGN_CACHE_EVERY", true)) == 2048,
            "STRATA_POLY_ALIGN_CACHE_EVERY=0 keeps 2048 even when tier default is true");
    unsetenv("STRATA_POLY_ALIGN_CACHE_EVERY");
#endif
    std::printf("PASS prefill_slice_test (align_cache_every_for_max_rows)\n");
}

void test_partial_writing_chunk() {
    // 1) Default OFF (0): byte-identical legacy writing_chunk=512 and piece_calls=1 when !all_cached.
    {
        PrefillSliceConfig cfg;
        require(cfg.partial_writing_chunk == 0, "partial_writing_chunk must default to 0 (off)");
        PrefillSliceController ctl(cfg);
        require(!ctl.partial_writing_active(/*all_cached=*/false, /*is_dense=*/false),
                "default partial_writing_chunk=0 must be inactive");
        require(!ctl.partial_writing_active(/*all_cached=*/true, /*is_dense=*/false),
                "default partial_writing_chunk=0 inactive when all_cached");
        require(!ctl.partial_writing_active(/*all_cached=*/false, /*is_dense=*/true),
                "default partial_writing_chunk=0 inactive when dense");
        require(ctl.partial_piece_calls(1024, 8) == 1, "default partial_piece_calls -> 1");
        require(ctl.partial_writing_tokens(1024, 8192, 8) == 512, "default partial_writing_tokens -> 512");
        require(ctl.next_chunk(1024, true, false) == 512, "default next_chunk(!all_cached) -> exact 512");
    }

    // 2) Opt-in 2048 and 4096 with max_rows=1024, max_read=8192, kPiece=8:
    //    active ONLY for !all_cached && !is_dense; enters layer-major (n_calls>=2, tokens>=1024).
    for (const int64_t target : {int64_t(2048), int64_t(4096)}) {
        PrefillSliceConfig cfg;
        cfg.partial_writing_chunk = target;
        PrefillSliceController ctl(cfg);
        require(ctl.partial_writing_active(/*all_cached=*/false, /*is_dense=*/false),
                "opt-in partial_writing_chunk active for !all_cached && !is_dense");
        require(!ctl.partial_writing_active(/*all_cached=*/true, /*is_dense=*/false),
                "opt-in partial_writing_chunk must leave all_cached untouched");
        require(!ctl.partial_writing_active(/*all_cached=*/false, /*is_dense=*/true),
                "opt-in partial_writing_chunk must leave dense (total_experts==0) untouched");
        require(!ctl.partial_writing_active(/*all_cached=*/true, /*is_dense=*/true),
                "opt-in partial_writing_chunk must leave all_cached dense untouched");
        const int64_t expected_calls = target / 1024;
        const int64_t calls = ctl.partial_piece_calls(1024, 8, 8192);
        const int64_t toks = ctl.partial_writing_tokens(1024, 8192, 8);
        require(ctl.partial_piece_calls(1024, 8) == expected_calls, "2-arg partial_piece_calls matches target/max_rows");
        require(calls == expected_calls, "3-arg partial_piece_calls matches target/max_rows");
        require(toks == target, "partial_writing_tokens matches requested 2048/4096 chunk");
        require(calls >= 2 && toks >= 1024 && toks <= 8192 && toks <= calls * 1024,
                "partial writing piece satisfies layer-major and max_read bounds");
        // Between pieces, active decode slots keep legacy 0.5 * piece_ms burst budget so they never starve.
        require(std::fabs(ctl.decode_budget_ms(2000.0, false, toks) - 1000.0) < 1e-9,
                "!all_cached keeps 0.5 * piece_ms decode burst between partial writing pieces");
        require(ctl.decode_burst_continue(0, 0.0, 2000.0, false, toks),
                "!all_cached runs decode burst after layer-major piece");
    }

    // 3) Clamping, 64-rounding, max_read bound, and kPiece * max_rows bound.
    {
        PrefillSliceConfig cfg_neg;
        cfg_neg.partial_writing_chunk = -128;
        require(PrefillSliceController(cfg_neg).config().partial_writing_chunk == 0, "negative clamps to 0 (off)");

        PrefillSliceConfig cfg_lo;
        cfg_lo.partial_writing_chunk = 512;
        PrefillSliceController ctl_lo(cfg_lo);
        require(ctl_lo.config().partial_writing_chunk == 1024, "positive < 1024 clamps up to 1024");
        require(ctl_lo.partial_piece_calls(512, 8, 8192) == 2, "1024 with max_rows=512 -> 2 calls");
        require(ctl_lo.partial_writing_tokens(512, 8192, 8) == 1024, "1024 with max_rows=512 -> 1024 tokens");
        require(ctl_lo.partial_piece_calls(1024, 8, 8192) == 1,
                "1024 with max_rows=1024 -> 1 call (consistent single eval slice)");
        require(ctl_lo.partial_writing_tokens(1024, 8192, 8) == 1024, "1024 honors requested token cap");

        PrefillSliceConfig cfg_round;
        cfg_round.partial_writing_chunk = 2500;
        PrefillSliceController ctl_round(cfg_round);
        require(ctl_round.config().partial_writing_chunk == 2496, "2500 rounds down to 2496 (mult of 64)");
        require(ctl_round.partial_piece_calls(1024, 8, 8192) == 3, "2496 with max_rows=1024 -> 3 calls");
        require(ctl_round.partial_writing_tokens(1024, 8192, 8) == 2496, "2496 tokens within 3*1024 and max_read");

        PrefillSliceConfig cfg_hi;
        cfg_hi.partial_writing_chunk = 16384;
        PrefillSliceController ctl_hi(cfg_hi);
        require(ctl_hi.config().partial_writing_chunk == 8192, "16384 clamps down to 8192");
        require(ctl_hi.partial_piece_calls(1024, 8, 4096) == 4, "max_read=4096 caps partial_piece_calls to 4");
        require(ctl_hi.partial_writing_tokens(1024, 4096, 8) == 4096, "max_read=4096 caps partial_writing_tokens");
        require(ctl_hi.partial_piece_calls(512, 8, 16384) == 8, "kPiece=8 caps partial_piece_calls to 8");
        require(ctl_hi.partial_writing_tokens(512, 16384, 8) == 4096,
                "partial_writing_tokens never exceeds piece_calls * max_rows");
        require(ctl_hi.partial_piece_calls(1024, 8, 1024) == 1, "single-buffer max_read==max_rows caps calls to 1");
        require(ctl_hi.partial_writing_tokens(1024, 1024, 8) == 1024,
                "single-buffer max_read==max_rows caps tokens to max_read");
    }

    // 4) Environment parsing round-trip via PrefillSliceConfig::from_env()
    {
#if !defined(_WIN32)
        unsetenv("STRATA_POLY_PARTIAL_WRITING_CHUNK");
        require(PrefillSliceConfig::from_env().partial_writing_chunk == 0,
                "unset STRATA_POLY_PARTIAL_WRITING_CHUNK defaults to 0");
        setenv("STRATA_POLY_PARTIAL_WRITING_CHUNK", "0", 1);
        require(PrefillSliceConfig::from_env().partial_writing_chunk == 0,
                "STRATA_POLY_PARTIAL_WRITING_CHUNK=0 disables");
        setenv("STRATA_POLY_PARTIAL_WRITING_CHUNK", "-1", 1);
        require(PrefillSliceConfig::from_env().partial_writing_chunk == 0,
                "STRATA_POLY_PARTIAL_WRITING_CHUNK=-1 disables");
        setenv("STRATA_POLY_PARTIAL_WRITING_CHUNK", "512", 1);
        require(PrefillSliceConfig::from_env().partial_writing_chunk == 1024,
                "STRATA_POLY_PARTIAL_WRITING_CHUNK=512 clamps to 1024");
        setenv("STRATA_POLY_PARTIAL_WRITING_CHUNK", "2048", 1);
        require(PrefillSliceConfig::from_env().partial_writing_chunk == 2048,
                "STRATA_POLY_PARTIAL_WRITING_CHUNK=2048");
        setenv("STRATA_POLY_PARTIAL_WRITING_CHUNK", "2500", 1);
        require(PrefillSliceConfig::from_env().partial_writing_chunk == 2496,
                "STRATA_POLY_PARTIAL_WRITING_CHUNK=2500 rounds down to 2496");
        setenv("STRATA_POLY_PARTIAL_WRITING_CHUNK", "4096", 1);
        require(PrefillSliceConfig::from_env().partial_writing_chunk == 4096,
                "STRATA_POLY_PARTIAL_WRITING_CHUNK=4096");
        setenv("STRATA_POLY_PARTIAL_WRITING_CHUNK", "16384", 1);
        require(PrefillSliceConfig::from_env().partial_writing_chunk == 8192,
                "STRATA_POLY_PARTIAL_WRITING_CHUNK=16384 clamps to 8192");
        unsetenv("STRATA_POLY_PARTIAL_WRITING_CHUNK");
#endif
    }
    std::printf("PASS prefill_slice_test (partial_writing_chunk)\n");
}

void test_batch_interleave_fair() {
    const double kNan = std::nan("");
    const double kInf = HUGE_VAL;

    // 1) Default OFF (interleave_fair = false): exact legacy byte-identical behavior.
    {
        PrefillSliceConfig cfg;
        require(!cfg.interleave_fair, "interleave_fair must default to false (opt-in)");
        PrefillSliceController ctl(cfg);
        require(!ctl.interleave_fair_enabled(), "default interleave_fair_enabled() must be false");

        // Legacy allow_no_preempt_piece ignores wall-clock elapsed_no_preempt_ms (token cap 4096 only).
        require(!ctl.allow_no_preempt_piece(false, 0, 0.0), "legacy req_no_preempt=false -> false");
        require(ctl.allow_no_preempt_piece(true, 0, 0.0), "legacy no_preempt 0 toks -> true");
        require(ctl.allow_no_preempt_piece(true, 4095, 9999.0), "legacy no_preempt ignores 9999ms below 4096 toks");
        require(ctl.allow_no_preempt_piece(true, 4095, kNan), "legacy no_preempt ignores NaN below 4096 toks");
        require(!ctl.allow_no_preempt_piece(true, 4096, 0.0), "legacy no_preempt stops at 4096 toks");

        // Legacy should_run_between_decode is exact !allow_no_preempt_piece.
        require(ctl.should_run_between_decode(false, 0, 0.0), "legacy non-no_preempt runs decode");
        require(!ctl.should_run_between_decode(true, 512, 500.0), "legacy no_preempt suppresses decode <4096 toks");
        require(ctl.should_run_between_decode(true, 4096, 10.0), "legacy no_preempt runs decode at >=4096 toks");

        // Legacy no_preempt_piece_tokens returns exact 4096 - done_unread regardless of max_rows.
        require(ctl.no_preempt_piece_tokens(0, 1024) == 4096, "legacy no_preempt_piece_tokens(0, 1024) == 4096");
        require(ctl.no_preempt_piece_tokens(512, 256) == 3584, "legacy no_preempt_piece_tokens(512, 256) == 3584");
        require(ctl.no_preempt_piece_tokens(4096, 1024) == 0, "legacy no_preempt_piece_tokens(4096, 1024) == 0");
        require(ctl.no_preempt_piece_tokens(5000, 1024) == 0, "legacy no_preempt_piece_tokens clamps >4096 to 0");

        // Legacy BYIELD / post-BGEN fairness hooks are strict no-ops.
        require(!ctl.need_step_before_byield(true, 100.0), "legacy need_step_before_byield always false");
        require(!ctl.need_step_before_byield(false, 100.0), "legacy need_step_before_byield !writing false");
        require(!ctl.need_step_before_next_cmd(true, true), "legacy need_step_before_next_cmd always false");
        require(!ctl.is_heavy_bgen_work(false, 100.0), "legacy is_heavy_bgen_work always false");
        require(!ctl.is_heavy_bgen_work(true, 100.0), "legacy is_heavy_bgen_work ahead always false");
    }

    // 2) Opt-in ON (interleave_fair = true): 150ms no_preempt cap + 4096 tok cap, BYIELD step, heavy BGEN step, BCOK exemption.
    {
        PrefillSliceConfig cfg;
        cfg.interleave_fair = true;
        PrefillSliceController ctl(cfg);
        require(ctl.interleave_fair_enabled(), "opt-in interleave_fair_enabled() must be true");

        // no_preempt: both 4096-tok cap and 150ms wall-clock cap enforced (whichever hits first), fail-closed on NaN/Inf.
        require(!ctl.allow_no_preempt_piece(false, 0, 0.0), "fair req_no_preempt=false -> false");
        require(ctl.allow_no_preempt_piece(true, 0, 0.0), "fair no_preempt 0 toks 0ms -> true");
        require(ctl.allow_no_preempt_piece(true, 4095, 149.99), "fair no_preempt below both caps -> true");
        require(!ctl.allow_no_preempt_piece(true, 4096, 10.0), "fair no_preempt stops at 4096-tok cap first");
        require(!ctl.allow_no_preempt_piece(true, 512, 150.0), "fair no_preempt stops at 150ms wall-clock cap first");
        require(!ctl.allow_no_preempt_piece(true, 512, 250.0), "fair no_preempt stops above 150ms");
        require(!ctl.allow_no_preempt_piece(true, 512, kNan), "fair no_preempt fail-closed on NaN");
        require(!ctl.allow_no_preempt_piece(true, 512, kInf), "fair no_preempt fail-closed on +Inf");
        require(!ctl.allow_no_preempt_piece(true, 512, -kInf), "fair no_preempt fail-closed on -Inf");

        require(ctl.should_run_between_decode(false, 0, 0.0), "fair non-no_preempt runs decode");
        require(!ctl.should_run_between_decode(true, 512, 149.9), "fair no_preempt suppresses decode under caps");
        require(ctl.should_run_between_decode(true, 512, 150.0), "fair no_preempt unblocks decode at 150ms");
        require(ctl.should_run_between_decode(true, 4096, 10.0), "fair no_preempt unblocks decode at 4096 toks");
        require(ctl.should_run_between_decode(true, 512, kNan), "fair no_preempt unblocks decode on NaN");

        // Opt-in no_preempt_piece_tokens caps each piece at min(4096 - done_unread, min(max_rows, 512)).
        require(ctl.no_preempt_piece_tokens(0, 1024) == 512, "fair no_preempt_piece_tokens(0, 1024) == 512");
        require(ctl.no_preempt_piece_tokens(0, 2048) == 512, "fair no_preempt_piece_tokens(0, 2048) == 512");
        require(ctl.no_preempt_piece_tokens(0, 256) == 256, "fair no_preempt_piece_tokens(0, 256) == 256");
        require(ctl.no_preempt_piece_tokens(0, 0) == 1, "fair no_preempt_piece_tokens(0, 0) floors max_rows at 1");
        require(ctl.no_preempt_piece_tokens(3800, 1024) == 296, "fair no_preempt_piece_tokens(3800, 1024) == 296");
        require(ctl.no_preempt_piece_tokens(4095, 1024) == 1, "fair no_preempt_piece_tokens(4095, 1024) == 1");
        require(ctl.no_preempt_piece_tokens(4096, 1024) == 0, "fair no_preempt_piece_tokens(4096, 1024) == 0");

        // Pre-BYIELD guaranteed decode step: >=15ms while writing, false when !writing or <15ms or non-finite.
        require(!ctl.need_step_before_byield(false, 100.0), "fair BYIELD !writing -> false");
        require(!ctl.need_step_before_byield(true, 0.0), "fair BYIELD 0ms -> false");
        require(!ctl.need_step_before_byield(true, 14.99), "fair BYIELD 14.99ms < 15ms -> false");
        require(ctl.need_step_before_byield(true, 15.0), "fair BYIELD 15.0ms >= 15ms -> true");
        require(ctl.need_step_before_byield(true, 45.0), "fair BYIELD 45.0ms -> true");
        require(!ctl.need_step_before_byield(true, -5.0), "fair BYIELD negative ms -> false");
        require(!ctl.need_step_before_byield(true, kNan), "fair BYIELD NaN -> false");
        require(!ctl.need_step_before_byield(true, kInf), "fair BYIELD +Inf -> false");
        require(!ctl.need_step_before_byield(true, -kInf), "fair BYIELD -Inf -> false");

        // Post-heavy-BGEN guaranteed decode step before next command.
        require(!ctl.need_step_before_next_cmd(false, true), "fair next_cmd !writing -> false");
        require(!ctl.need_step_before_next_cmd(true, false), "fair next_cmd !heavy -> false");
        require(!ctl.need_step_before_next_cmd(false, false), "fair next_cmd neither -> false");
        require(ctl.need_step_before_next_cmd(true, true), "fair next_cmd writing && heavy -> true");

        // is_heavy_bgen_work: >=15ms non-ahead; BCOK follower (ahead=true) ALWAYS exempt!
        require(!ctl.is_heavy_bgen_work(true, 0.0), "fair ahead=true 0ms -> false");
        require(!ctl.is_heavy_bgen_work(true, 15.0), "fair ahead=true 15ms -> exempt (false)");
        require(!ctl.is_heavy_bgen_work(true, 100.0), "fair ahead=true 100ms -> exempt (false)");
        require(!ctl.is_heavy_bgen_work(true, 5000.0), "fair ahead=true 5000ms -> exempt (false)");
        require(!ctl.is_heavy_bgen_work(false, 0.0), "fair ahead=false 0ms -> false");
        require(!ctl.is_heavy_bgen_work(false, 14.99), "fair ahead=false 14.99ms -> false");
        require(ctl.is_heavy_bgen_work(false, 15.0), "fair ahead=false 15.0ms -> true");
        require(ctl.is_heavy_bgen_work(false, 120.0), "fair ahead=false 120.0ms -> true");
        require(!ctl.is_heavy_bgen_work(false, -10.0), "fair ahead=false negative -> false");
        require(!ctl.is_heavy_bgen_work(false, kNan), "fair ahead=false NaN -> false");
        require(!ctl.is_heavy_bgen_work(false, kInf), "fair ahead=false +Inf -> false");
        require(!ctl.is_heavy_bgen_work(false, -kInf), "fair ahead=false -Inf -> false");
    }

    // 3) Environment parsing round-trip via PrefillSliceConfig::from_env().
    {
#if !defined(_WIN32)
        unsetenv("STRATA_POLY_BATCH_INTERLEAVE_FAIR");
        require(!PrefillSliceConfig::from_env().interleave_fair,
                "unset STRATA_POLY_BATCH_INTERLEAVE_FAIR defaults to false");
        setenv("STRATA_POLY_BATCH_INTERLEAVE_FAIR", "0", 1);
        require(!PrefillSliceConfig::from_env().interleave_fair,
                "STRATA_POLY_BATCH_INTERLEAVE_FAIR=0 parses false");
        setenv("STRATA_POLY_BATCH_INTERLEAVE_FAIR", "false", 1);
        require(!PrefillSliceConfig::from_env().interleave_fair,
                "STRATA_POLY_BATCH_INTERLEAVE_FAIR=false parses false");
        setenv("STRATA_POLY_BATCH_INTERLEAVE_FAIR", "1", 1);
        require(PrefillSliceConfig::from_env().interleave_fair,
                "STRATA_POLY_BATCH_INTERLEAVE_FAIR=1 parses true");
        setenv("STRATA_POLY_BATCH_INTERLEAVE_FAIR", "true", 1);
        require(PrefillSliceConfig::from_env().interleave_fair,
                "STRATA_POLY_BATCH_INTERLEAVE_FAIR=true parses true");
        setenv("STRATA_POLY_BATCH_INTERLEAVE_FAIR", "off", 1);
        require(!PrefillSliceConfig::from_env().interleave_fair,
                "STRATA_POLY_BATCH_INTERLEAVE_FAIR=off parses false");
        unsetenv("STRATA_POLY_BATCH_INTERLEAVE_FAIR");
#endif
    }
    std::printf("PASS prefill_slice_test (batch_interleave_fair)\n");
}

void test_auto_burst_writing_chunk() {
    // 1) Default config keeps auto_burst_writing_chunk == 0 (no behavior change when prefill_burst=true).
    {
        PrefillSliceConfig def_cfg;
        require(def_cfg.auto_burst_writing_chunk == 0, "auto_burst_writing_chunk must default to 0");
        PrefillSliceController ctl(def_cfg);
        require(ctl.writing_chunk(4096, true, true) == 512, "default burst=true stays 512");
        require(ctl.next_chunk(4096, true, true, true) == 512, "default next_chunk burst=true stays 512");
    }

    // 2) Apple10 64 GiB tier: auto_large_writing_chunk=true + auto_burst_writing_chunk=4096.
    //    - 1D+1P (prefill_burst=false) stays 2048
    //    - C>=3 / co_wait (prefill_burst=true) promotes to 4096
    //    - !all_cached stays strictly 512 even when prefill_burst=true
    {
        PrefillSliceConfig cfg;
        cfg.auto_large_writing_chunk = true;
        cfg.auto_burst_writing_chunk = 4096;
        PrefillSliceController ctl(cfg);
        require(ctl.config().auto_burst_writing_chunk == 4096, "4096 preserved");
        require(ctl.next_chunk(4096, false, true, true) == 0, "!writing returns 0 even with prefill_burst=true");
        require(ctl.writing_chunk(4096, true) == 2048, "default prefill_burst=false -> 2048");
        require(ctl.writing_chunk(4096, true, false) == 2048, "1D+1P prefill_burst=false -> 2048");
        require(ctl.next_chunk(4096, true, true) == 2048, "next_chunk default prefill_burst=false -> 2048");
        require(ctl.next_chunk(4096, true, true, false) == 2048, "next_chunk prefill_burst=false -> 2048");
        require(ctl.writing_chunk(4096, true, true) == 4096, "C>=3 / co_wait prefill_burst=true -> 4096");
        require(ctl.next_chunk(4096, true, true, true) == 4096, "next_chunk prefill_burst=true -> 4096");
        // Streaming (!all_cached) guard: strictly 512 even under burst.
        require(ctl.writing_chunk(4096, false, true) == 512, "!all_cached burst=true stays 512");
        require(ctl.next_chunk(4096, true, false, true) == 512, "next_chunk !all_cached burst=true stays 512");
        // Clamping by max_rows (2048, 1024, non-64-multiple >=64, and <64).
        require(ctl.writing_chunk(2048, true, true) == 2048, "burst clamps to max_rows=2048");
        require(ctl.next_chunk(2048, true, true, true) == 2048, "next_chunk burst clamps to max_rows=2048");
        require(ctl.writing_chunk(1024, true, true) == 1024, "burst clamps to max_rows=1024");
        require(ctl.next_chunk(1024, true, true, true) == 1024, "next_chunk burst clamps to max_rows=1024");
        require(ctl.writing_chunk(100, true, true) == 64, "burst clamps non-64-multiple max_rows=100 to 64");
        require(ctl.writing_chunk(32, true, true) == 32, "max_rows < 64 returns legacy max_rows");
        require(ctl.next_chunk(32, true, true, true) == 32, "next_chunk max_rows < 64 returns legacy max_rows");
    }

    // 3) Explicit batch_prefill_chunk overrides auto_burst_writing_chunk (0 -> 512, 2048 -> 2048, 1024 -> 1024).
    {
        PrefillSliceConfig cfg;
        cfg.auto_large_writing_chunk = true;
        cfg.auto_burst_writing_chunk = 4096;

        cfg.batch_prefill_chunk = 0;
        PrefillSliceController ctl0(cfg);
        require(ctl0.writing_chunk(4096, true, true) == 512, "explicit batch_prefill_chunk=0 -> 512 under burst");
        require(ctl0.next_chunk(4096, true, true, true) == 512, "next_chunk explicit 0 -> 512 under burst");

        cfg.batch_prefill_chunk = 2048;
        PrefillSliceController ctl2k(cfg);
        require(ctl2k.writing_chunk(4096, true, true) == 2048, "explicit batch_prefill_chunk=2048 overrides burst");
        require(ctl2k.next_chunk(4096, true, true, true) == 2048, "next_chunk explicit 2048 overrides burst");

        cfg.batch_prefill_chunk = 1024;
        PrefillSliceController ctl1k(cfg);
        require(ctl1k.writing_chunk(4096, true, true) == 1024, "explicit batch_prefill_chunk=1024 overrides burst");
        require(ctl1k.next_chunk(4096, true, true, true) == 1024, "next_chunk explicit 1024 overrides burst");
    }

    // 4) MIXED_BATCH=1 (enabled=true) and decode_gap_ms > 0 take precedence over auto_burst_writing_chunk.
    {
        PrefillSliceConfig cfg_mb;
        cfg_mb.enabled = true;
        cfg_mb.auto_large_writing_chunk = true;
        cfg_mb.auto_burst_writing_chunk = 4096;
        PrefillSliceController ctl_mb(cfg_mb);
        require(ctl_mb.next_chunk(4096, true, true, true) == 128,
                "MIXED_BATCH=1 takes precedence over auto_burst_writing_chunk");

        PrefillSliceConfig cfg_gap;
        cfg_gap.decode_gap_ms = 400.0;
        cfg_gap.auto_large_writing_chunk = true;
        cfg_gap.auto_burst_writing_chunk = 4096;
        PrefillSliceController ctl_gap(cfg_gap);
        require(ctl_gap.next_chunk(4096, true, true, true) == 512,
                "decode_gap_ms > 0 takes precedence over auto_burst_writing_chunk");
    }

    // 5) Constructor normalization: non-64-multiple rounds down (4100 -> 4096), small positive floors at 64, <=0 -> 0.
    {
        PrefillSliceConfig cfg_round;
        cfg_round.auto_burst_writing_chunk = 4100;
        PrefillSliceController ctl_round(cfg_round);
        require(ctl_round.config().auto_burst_writing_chunk == 4096, "4100 normalizes down to 4096");
        require(ctl_round.writing_chunk(8192, true, true) == 4096, "normalized 4100 -> 4096");

        PrefillSliceConfig cfg_small;
        cfg_small.auto_burst_writing_chunk = 32;
        PrefillSliceController ctl_small(cfg_small);
        require(ctl_small.config().auto_burst_writing_chunk == 64, "positive <64 floors at 64");
        require(ctl_small.writing_chunk(4096, true, true) == 64, "normalized 32 -> 64");

        PrefillSliceConfig cfg_neg;
        cfg_neg.auto_large_writing_chunk = true;
        cfg_neg.auto_burst_writing_chunk = -100;
        PrefillSliceController ctl_neg(cfg_neg);
        require(ctl_neg.config().auto_burst_writing_chunk == 0, "negative normalizes to 0");
        require(ctl_neg.writing_chunk(4096, true, true) == 2048, "negative burst falls back to auto_large 2048");
    }

    std::printf("PASS prefill_slice_test (auto_burst_writing_chunk)\n");
}

void test_bg_prefill_chunk() {
    {
        PrefillSliceController off;
        require(!off.bg_slice_active(false), "default bg_slice_active(false) == false");
        require(!off.bg_slice_active(true), "default bg_slice_active(true) == false");
        require(off.bg_chunk_tokens(1024) == 0, "default bg_chunk_tokens == 0");
    }
    {
        PrefillSliceConfig cfg;
        cfg.bg_prefill_chunk = 500;  // rounds down to 448
        PrefillSliceController ctl(cfg);
        require(!ctl.bg_slice_active(false), "fg not sliced by bg_prefill_chunk");
        require(ctl.bg_slice_active(true), "bg sliced by bg_prefill_chunk");
        require(ctl.bg_chunk_tokens(1024) == 448, "bg_prefill_chunk rounds down to mult of 64");
        require(ctl.bg_chunk_tokens(256) == 256, "bg_chunk_tokens clamps to max_rows");
    }
    {
        PrefillSliceConfig lo;
        lo.bg_prefill_chunk = 16;  // clamps up to 128
        PrefillSliceController clo(lo);
        require(clo.bg_chunk_tokens(1024) == 128, "bg_prefill_chunk clamps low to 128");

        PrefillSliceConfig hi;
        hi.bg_prefill_chunk = 16384;  // clamps down to 4096
        PrefillSliceController chi(hi);
        require(chi.bg_chunk_tokens(8192) == 4096, "bg_prefill_chunk clamps high to 4096");
    }
#if !defined(_WIN32)
    {
        unsetenv("STRATA_POLY_BG_PREFILL_CHUNK");
        require(PrefillSliceConfig::from_env().bg_prefill_chunk == 0, "unset BG chunk == 0");
        setenv("STRATA_POLY_BG_PREFILL_CHUNK", "512", 1);
        require(PrefillSliceConfig::from_env().bg_prefill_chunk == 512, "BG chunk 512");
        setenv("STRATA_POLY_BG_PREFILL_CHUNK", "0", 1);
        require(PrefillSliceConfig::from_env().bg_prefill_chunk == 0, "BG chunk 0 off");
        setenv("STRATA_POLY_BG_PREFILL_CHUNK", "bad", 1);
        require(PrefillSliceConfig::from_env().bg_prefill_chunk == 0, "BG chunk bad off");
        setenv("STRATA_POLY_BG_PREFILL_CHUNK", "512abc", 1);
        require(PrefillSliceConfig::from_env().bg_prefill_chunk == 0, "BG chunk trailing junk off");
        unsetenv("STRATA_POLY_BG_PREFILL_CHUNK");
    }
#endif
    std::printf("PASS prefill_slice_test (bg_prefill_chunk)\n");
}

void test_fair_no_preempt_ms() {
    const double kNan = std::nan("");
    const double kInf = HUGE_VAL;

    // 1) Default-OFF byte-identity: fair_no_preempt_max_ms == 150.0.
    {
        PrefillSliceConfig def_cfg;
        require(std::fabs(def_cfg.fair_no_preempt_max_ms - 150.0) < 1e-9,
                "fair_no_preempt_max_ms must default to 150.0");
        PrefillSliceController def_ctl(def_cfg);
        require(std::fabs(def_ctl.config().fair_no_preempt_max_ms - 150.0) < 1e-9,
                "controller preserves default fair_no_preempt_max_ms=150.0");

        // With interleave_fair=true and MIXED_BATCH=1 at default 150.0, no_preempt_piece_tokens stays 512.
        PrefillSliceConfig fair_def;
        fair_def.interleave_fair = true;
        fair_def.enabled = true;
        PrefillSliceController fair_ctl(fair_def);
        require(fair_ctl.no_preempt_piece_tokens(0, 1024, true) == 512,
                "default 150ms fair_no_preempt_max_ms keeps 512 no_preempt_piece_tokens");
    }

    // 2) fair_no_preempt_max_ms == 0.0: disables bypass ONLY when interleave_fair=true;
    //    interleave_fair=false stays exact legacy, and solo (!writing) stays untouched.
    {
        PrefillSliceConfig leg_cfg;
        leg_cfg.interleave_fair = false;
        leg_cfg.fair_no_preempt_max_ms = 0.0;
        PrefillSliceController leg_ctl(leg_cfg);
        require(leg_ctl.allow_no_preempt_piece(true, 0, 0.0),
                "interleave_fair=false stays legacy even when fair_no_preempt_max_ms=0");
        require(leg_ctl.allow_no_preempt_piece(true, 4095, 9999.0),
                "interleave_fair=false ignores wall-clock even when fair_no_preempt_max_ms=0");
        require(!leg_ctl.should_run_between_decode(true, 512, 500.0),
                "interleave_fair=false suppresses decode <4096 toks");
        require(leg_ctl.no_preempt_piece_tokens(0, 1024) == 4096,
                "interleave_fair=false keeps legacy 4096 piece span");

        PrefillSliceConfig cfg;
        cfg.interleave_fair = true;
        cfg.enabled = true;
        cfg.fair_no_preempt_max_ms = 0.0;
        PrefillSliceController ctl(cfg);
        require(std::fabs(ctl.config().fair_no_preempt_max_ms) < 1e-12, "0.0 preserved");
        require(!ctl.allow_no_preempt_piece(true, 0, 0.0),
                "fair_no_preempt_max_ms=0 disables no_preempt bypass at 0ms");
        require(!ctl.allow_no_preempt_piece(true, 0, -1.0),
                "fair_no_preempt_max_ms=0 disables no_preempt bypass even at negative elapsed");
        require(ctl.should_run_between_decode(true, 0, 0.0),
                "fair_no_preempt_max_ms=0 runs between() decode on every slice");
        require(ctl.no_preempt_piece_tokens(0, 1024, true) == 0,
                "fair_no_preempt_max_ms=0 returns 0 no_preempt_piece_tokens");
        // Solo prefill (writing=false) remains 100% untouched; writing=true uses MIXED_BATCH next_chunk.
        require(ctl.next_chunk(1024, false, true) == 0, "solo prefill (!writing) stays 0");
        require(ctl.next_chunk(1024, true, true) == 128, "concurrent writing routes through MIXED_BATCH chunk");
    }

    // 3) Positive tighter cap (e.g. 25.0 ms): enforces elapsed < 25.0 and caps MIXED_BATCH piece by cur_chunk_.
    {
        PrefillSliceConfig cfg;
        cfg.interleave_fair = true;
        cfg.fair_no_preempt_max_ms = 25.0;
        PrefillSliceController ctl(cfg);
        require(ctl.allow_no_preempt_piece(true, 0, 0.0), "25ms cap allows 0ms");
        require(ctl.allow_no_preempt_piece(true, 512, 24.99), "25ms cap allows 24.99ms");
        require(!ctl.allow_no_preempt_piece(true, 512, 25.0), "25ms cap stops at 25.0ms");
        require(!ctl.allow_no_preempt_piece(true, 512, 40.0), "25ms cap stops above 25.0ms");
        require(!ctl.allow_no_preempt_piece(true, 4096, 5.0), "25ms cap still enforces 4096-tok cap");
        require(!ctl.allow_no_preempt_piece(true, 512, kNan), "25ms cap fail-closed on NaN");
        require(!ctl.should_run_between_decode(true, 512, 24.9), "25ms cap suppresses decode <25ms");
        require(ctl.should_run_between_decode(true, 512, 25.0), "25ms cap unblocks decode at 25ms");
        require(ctl.no_preempt_piece_tokens(0, 1024, true) == 512,
                "without MIXED_BATCH, 25ms cap keeps min(max_rows, 512)");

        cfg.enabled = true;
        PrefillSliceController ctl_mb(cfg);
        require(ctl_mb.no_preempt_piece_tokens(0, 1024, true) == 128,
                "with MIXED_BATCH + tighter 25ms cap, no_preempt piece capped by cur_chunk_=128");
        require(ctl_mb.no_preempt_piece_tokens(4000, 1024, true) == 96,
                "with MIXED_BATCH + tighter 25ms cap, respects remaining tokens");
        require(ctl_mb.no_preempt_piece_tokens(0, 1024, false) == 512,
                "!all_cached never shrinks no_preempt piece below 512");
        require(ctl_mb.no_preempt_piece_tokens(0, 2048) == 512,
                "2-arg no_preempt_piece_tokens defaults fail-safe to all_cached=false (512)");
        ctl_mb.observe_chunk(128, 36.0, 1024, true);
        require(ctl_mb.no_preempt_piece_tokens(0, 1024, true) == 64,
                "tighter 25ms cap tracks adapted cur_chunk_=64");
        require(ctl_mb.no_preempt_piece_tokens(0, 2048) == 512,
                "2-arg no_preempt_piece_tokens stays 512 even after cur_chunk_ shrinks to 64");
    }

    // 4) Constructor clamping and fail-closed normalization.
    {
        PrefillSliceConfig cfg_hi;
        cfg_hi.fair_no_preempt_max_ms = 250.0;
        require(std::fabs(PrefillSliceController(cfg_hi).config().fair_no_preempt_max_ms - 150.0) < 1e-9,
                ">150.0 clamps to 150.0");

        for (double bad : {-1.0, -0.0, kNan, kInf, -kInf}) {
            PrefillSliceConfig cfg_bad;
            cfg_bad.fair_no_preempt_max_ms = bad;
            require(std::fabs(PrefillSliceController(cfg_bad).config().fair_no_preempt_max_ms - 150.0) < 1e-9,
                    "negative/NaN/Inf fair_no_preempt_max_ms fails closed to 150.0");
        }
    }

    // 5) Environment parsing round-trip via PrefillSliceConfig::from_env().
#if !defined(_WIN32)
    {
        unsetenv("STRATA_POLY_FAIR_NO_PREEMPT_MS");
        require(std::fabs(PrefillSliceConfig::from_env().fair_no_preempt_max_ms - 150.0) < 1e-9,
                "unset STRATA_POLY_FAIR_NO_PREEMPT_MS defaults to 150.0");
        setenv("STRATA_POLY_FAIR_NO_PREEMPT_MS", "", 1);
        require(std::fabs(PrefillSliceConfig::from_env().fair_no_preempt_max_ms - 150.0) < 1e-9,
                "empty STRATA_POLY_FAIR_NO_PREEMPT_MS defaults to 150.0");
        setenv("STRATA_POLY_FAIR_NO_PREEMPT_MS", "0", 1);
        require(std::fabs(PrefillSliceConfig::from_env().fair_no_preempt_max_ms - 0.0) < 1e-12,
                "STRATA_POLY_FAIR_NO_PREEMPT_MS=0 sets 0.0");
        setenv("STRATA_POLY_FAIR_NO_PREEMPT_MS", "0.0", 1);
        require(std::fabs(PrefillSliceConfig::from_env().fair_no_preempt_max_ms - 0.0) < 1e-12,
                "STRATA_POLY_FAIR_NO_PREEMPT_MS=0.0 sets 0.0");
        setenv("STRATA_POLY_FAIR_NO_PREEMPT_MS", " 0 ", 1);
        require(std::fabs(PrefillSliceConfig::from_env().fair_no_preempt_max_ms - 0.0) < 1e-12,
                "STRATA_POLY_FAIR_NO_PREEMPT_MS=' 0 ' sets 0.0");
        setenv("STRATA_POLY_FAIR_NO_PREEMPT_MS", "25.0", 1);
        require(std::fabs(PrefillSliceConfig::from_env().fair_no_preempt_max_ms - 25.0) < 1e-9,
                "STRATA_POLY_FAIR_NO_PREEMPT_MS=25.0 sets 25.0");
        setenv("STRATA_POLY_FAIR_NO_PREEMPT_MS", "300.0", 1);
        require(std::fabs(PrefillSliceConfig::from_env().fair_no_preempt_max_ms - 150.0) < 1e-9,
                "STRATA_POLY_FAIR_NO_PREEMPT_MS=300.0 clamps to 150.0");
        for (const char* bad : {"-1", "-0.5", "-0.0", "nan", "NaN", "inf", "+inf", "-inf", "INFINITY",
                                "1e500", "bad", "25ms", "0abc"}) {
            setenv("STRATA_POLY_FAIR_NO_PREEMPT_MS", bad, 1);
            require(std::fabs(PrefillSliceConfig::from_env().fair_no_preempt_max_ms - 150.0) < 1e-9,
                    "invalid STRATA_POLY_FAIR_NO_PREEMPT_MS fails closed to 150.0");
        }
        unsetenv("STRATA_POLY_FAIR_NO_PREEMPT_MS");
    }
#endif
    std::printf("PASS prefill_slice_test (fair_no_preempt_ms)\n");
}

void test_prefill_ul_min_chunk() {
    // 1) Default-OFF byte-identity: ul_min_chunk == 0 and kUlCtxThreshold == 65536.
    {
        require(PrefillSliceConfig::kUlCtxThreshold == 65536, "kUlCtxThreshold must be 65536");
        require(PrefillSliceController::kUlCtxThreshold == 65536, "controller kUlCtxThreshold must be 65536");
        PrefillSliceConfig def_cfg;
        require(def_cfg.ul_min_chunk == 0, "ul_min_chunk must default to 0 (off)");

        def_cfg.enabled = true;
        PrefillSliceController ctl(def_cfg);
        require(ctl.next_chunk(2048, true, true, false, 0) == 128, "ul off ctx=0 -> 128");
        require(ctl.next_chunk(2048, true, true, false, 220000) == 128, "ul off ctx=220K -> 128");
        ctl.observe_chunk(128, 36.0, 2048, true, 220000);
        require(ctl.next_chunk(2048, true, true, false, 0) == 64, "ul off observes normally at 220K");
    }

    // 2) MIXED_BATCH=1 + ul_min_chunk (512 and 1024):
    //    - ctx_pos < 65536 keeps fine [min_chunk, max_chunk] slicing
    //    - ctx_pos >= 65536 enforces ul_min_chunk floor (clamped to max_rows)
    //    - observe_chunk at ctx_pos >= 65536 NEVER poisons short-context cur_chunk_ / ewma_chunk_ms_
    for (const int64_t ul_floor : {int64_t(512), int64_t(1024)}) {
        PrefillSliceConfig cfg;
        cfg.enabled = true;
        cfg.target_slice_ms = 20.0;
        cfg.min_chunk = 64;
        cfg.max_chunk = 512;
        cfg.ul_min_chunk = ul_floor;
        PrefillSliceController ctl(cfg);

        require(ctl.next_chunk(2048, false, true, false, 220000) == 0, "ul solo !writing -> 0");
        require(ctl.next_chunk(2048, true, false, false, 220000) == 512, "ul !all_cached stays exact 512");
        require(ctl.next_chunk(2048, true, true, false, 0) == 128, "ul ctx=0 keeps cold start 128");
        require(ctl.next_chunk(2048, true, true, false, 65535) == 128, "ul ctx=65535 (<64K) keeps 128");
        require(ctl.next_chunk(2048, true, true, false, 65536) == ul_floor, "ul ctx=65536 enforces ul_min_chunk");
        require(ctl.next_chunk(2048, true, true, false, 220000) == ul_floor, "ul ctx=220K enforces ul_min_chunk");
        require(ctl.next_chunk(256, true, true, false, 220000) == 256, "ul ctx=220K clamps to max_rows=256");
        require(ctl.next_chunk(700, true, true, false, 220000) == std::min<int64_t>(ul_floor, 640),
                "ul ctx=220K rounds max_rows=700 down to mult of 64");

        // Calibrate short-context cur_chunk_ upward to 256 via fast < 64K slices.
        ctl.observe_chunk(128, 8.0, 2048, true, 4096);
        ctl.observe_chunk(192, 10.0, 2048, true, 16384);
        const int64_t short_chunk = ctl.current_chunk();
        const double short_ewma = ctl.ewma_chunk_ms();
        require(short_chunk == 256, "fast <64K slices ramp cur_chunk_ to 256");
        require(ctl.next_chunk(2048, true, true, false, 4096) == 256, "short ctx=4K uses calibrated 256");
        require(ctl.next_chunk(2048, true, true, false, 32768) == 256, "short ctx=32K uses calibrated 256");

        // Ultra-long slices at >=64K taking 168ms / 95ms must NOT poison short-context cur_chunk_ or ewma!
        ctl.observe_chunk(ul_floor, 168.0, 2048, true, 220000);
        ctl.observe_chunk(ul_floor, 95.0, 2048, true, 65536);
        ctl.observe_chunk(ul_floor, 180.0, 2048, true, 131072);
        require(ctl.current_chunk() == short_chunk, "observe_chunk(>=64K) must not poison cur_chunk_");
        require(std::fabs(ctl.ewma_chunk_ms() - short_ewma) < 1e-9,
                "observe_chunk(>=64K) must not poison ewma_chunk_ms_");
        require(ctl.next_chunk(2048, true, true, false, 4096) == short_chunk,
                "subsequent 4K tool injection stays calibrated at 256");
        require(ctl.next_chunk(2048, true, true, false, 220000) == ul_floor,
                "subsequent 220K slice stays floored at ul_min_chunk");
    }

    // 3) When ul_min_chunk < cur_chunk_ (e.g. ul_min_chunk=256, cur_chunk_=512), floor does not shrink cur_chunk_.
    {
        PrefillSliceConfig cfg;
        cfg.enabled = true;
        cfg.ul_min_chunk = 256;
        PrefillSliceController ctl(cfg);
        for (int i = 0; i < 10; ++i) ctl.observe_chunk(ctl.next_chunk(2048, true, true, false, 4096), 8.0, 2048, true, 4096);
        require(ctl.current_chunk() == 512, "short-context cur_chunk_ ramped to 512");
        require(ctl.next_chunk(2048, true, true, false, 131072) == 512,
                "ul_min_chunk=256 does not shrink cur_chunk_=512");

        // Shrink cur_chunk_ down to 64 via slow short-context samples -> >=64K still floors at 256.
        for (int i = 0; i < 10; ++i) ctl.observe_chunk(ctl.next_chunk(2048, true, true, false, 4096), 40.0, 2048, true, 4096);
        require(ctl.next_chunk(2048, true, true, false, 4096) < 256, "short-context shrank below 256");
        require(ctl.next_chunk(2048, true, true, false, 131072) == 256, "ul ctx>=64K floors at 256");
    }

    // 4) gap_active (decode_gap_ms > 0) + ul_min_chunk=1024: respects floor at >=64K and ignores >=64K samples.
    {
        PrefillSliceConfig cfg;
        cfg.decode_gap_ms = 400.0;
        cfg.ul_min_chunk = 1024;
        PrefillSliceController ctl(cfg);
        require(ctl.next_chunk(4096, true, true, false, 0) == 512, "gap_active ctx=0 cold start 512");
        require(ctl.next_chunk(4096, true, true, false, 65536) == 1024, "gap_active ctx=64K cold start floors 1024");
        ctl.observe_chunk(512, 1024.0, 4096, true, 4096);  // 2.0 ms/tok -> cur_gap_chunk_=192
        const double ewma_after_short = ctl.ewma_chunk_ms();
        require(ctl.next_chunk(4096, true, true, false, 4096) == 192, "gap_active ctx=4K shrinks to 192");
        require(ctl.next_chunk(4096, true, true, false, 65536) == 1024, "gap_active ctx=64K floors at 1024");
        require(ctl.next_chunk(512, true, true, false, 65536) == 512, "gap_active ctx=64K clamps to max_rows=512");
        ctl.observe_chunk(1024, 3000.0, 4096, true, 220000);
        require(std::fabs(ctl.ewma_chunk_ms() - ewma_after_short) < 1e-9,
                "gap_active observe_chunk(>=64K) does not poison ewma");
        require(ctl.next_chunk(4096, true, true, false, 4096) == 192,
                "gap_active ctx=4K stays 192 after >=64K observation");
    }

    // 5) Constructor clamping [128, 2048] mult of 64, <=0 -> 0.
    {
        PrefillSliceConfig cfg_neg;
        cfg_neg.ul_min_chunk = -128;
        require(PrefillSliceController(cfg_neg).config().ul_min_chunk == 0, "negative ul_min_chunk -> 0");

        PrefillSliceConfig cfg_lo;
        cfg_lo.ul_min_chunk = 64;
        require(PrefillSliceController(cfg_lo).config().ul_min_chunk == 128, "64 clamps low to 128");

        PrefillSliceConfig cfg_round;
        cfg_round.ul_min_chunk = 500;
        require(PrefillSliceController(cfg_round).config().ul_min_chunk == 448, "500 rounds down to 448");

        PrefillSliceConfig cfg_hi;
        cfg_hi.ul_min_chunk = 4096;
        require(PrefillSliceController(cfg_hi).config().ul_min_chunk == 2048, "4096 clamps high to 2048");
    }

    // 6) Environment parsing round-trip via PrefillSliceConfig::from_env().
#if !defined(_WIN32)
    {
        unsetenv("STRATA_POLY_PREFILL_UL_MIN_CHUNK");
        require(PrefillSliceConfig::from_env().ul_min_chunk == 0, "unset UL_MIN_CHUNK -> 0");
        setenv("STRATA_POLY_PREFILL_UL_MIN_CHUNK", "", 1);
        require(PrefillSliceConfig::from_env().ul_min_chunk == 0, "empty UL_MIN_CHUNK -> 0");
        setenv("STRATA_POLY_PREFILL_UL_MIN_CHUNK", "0", 1);
        require(PrefillSliceConfig::from_env().ul_min_chunk == 0, "0 UL_MIN_CHUNK -> 0");
        setenv("STRATA_POLY_PREFILL_UL_MIN_CHUNK", "-64", 1);
        require(PrefillSliceConfig::from_env().ul_min_chunk == 0, "negative UL_MIN_CHUNK -> 0");
        setenv("STRATA_POLY_PREFILL_UL_MIN_CHUNK", "bad", 1);
        require(PrefillSliceConfig::from_env().ul_min_chunk == 0, "garbage UL_MIN_CHUNK -> 0");
        setenv("STRATA_POLY_PREFILL_UL_MIN_CHUNK", "512abc", 1);
        require(PrefillSliceConfig::from_env().ul_min_chunk == 0, "trailing junk UL_MIN_CHUNK -> 0");
        setenv("STRATA_POLY_PREFILL_UL_MIN_CHUNK", "99999999999999999999999999", 1);
        require(PrefillSliceConfig::from_env().ul_min_chunk == 0, "ERANGE UL_MIN_CHUNK -> 0");
        setenv("STRATA_POLY_PREFILL_UL_MIN_CHUNK", "64", 1);
        require(PrefillSliceConfig::from_env().ul_min_chunk == 128, "64 UL_MIN_CHUNK clamps low to 128");
        setenv("STRATA_POLY_PREFILL_UL_MIN_CHUNK", "500", 1);
        require(PrefillSliceConfig::from_env().ul_min_chunk == 448, "500 UL_MIN_CHUNK rounds down to 448");
        setenv("STRATA_POLY_PREFILL_UL_MIN_CHUNK", "512", 1);
        require(PrefillSliceConfig::from_env().ul_min_chunk == 512, "512 UL_MIN_CHUNK -> 512");
        setenv("STRATA_POLY_PREFILL_UL_MIN_CHUNK", " 1024 ", 1);
        require(PrefillSliceConfig::from_env().ul_min_chunk == 1024, "' 1024 ' UL_MIN_CHUNK -> 1024");
        setenv("STRATA_POLY_PREFILL_UL_MIN_CHUNK", "2048", 1);
        require(PrefillSliceConfig::from_env().ul_min_chunk == 2048, "2048 UL_MIN_CHUNK -> 2048");
        setenv("STRATA_POLY_PREFILL_UL_MIN_CHUNK", "4096", 1);
        require(PrefillSliceConfig::from_env().ul_min_chunk == 2048, "4096 UL_MIN_CHUNK clamps high to 2048");
        unsetenv("STRATA_POLY_PREFILL_UL_MIN_CHUNK");
    }
#endif
    std::printf("PASS prefill_slice_test (prefill_ul_min_chunk)\n");
}

void test_bco_row_budget() {
    constexpr int64_t kBase = 16384;

    // 1) Default fair_no_preempt_max_ms == 150.0 or !interleave_fair -> returns base_budget unchanged.
    {
        PrefillSliceConfig def_cfg;  // interleave_fair = false, fair_no_preempt_max_ms = 150.0
        PrefillSliceController def_ctl(def_cfg);
        require(def_ctl.bco_row_budget(kBase, 256, true, false) == kBase,
                "default off returns base_budget unchanged");

        PrefillSliceConfig no_fair_cfg;
        no_fair_cfg.interleave_fair = false;
        no_fair_cfg.fair_no_preempt_max_ms = 0.0;
        PrefillSliceController no_fair_ctl(no_fair_cfg);
        require(no_fair_ctl.bco_row_budget(kBase, 256, true, false) == kBase,
                "!interleave_fair returns base_budget even when fair_no_preempt_max_ms=0");

        PrefillSliceConfig fair_def_cfg;
        fair_def_cfg.interleave_fair = true;
        fair_def_cfg.fair_no_preempt_max_ms = 150.0;
        PrefillSliceController fair_def_ctl(fair_def_cfg);
        require(fair_def_ctl.bco_row_budget(kBase, 256, true, false) == kBase,
                "fair_no_preempt_max_ms=150.0 returns base_budget unchanged");
    }

    // 2) fair_no_preempt_max_ms == 0.0 with !is_writing (solo / cold wave-1) -> base_budget unchanged.
    {
        PrefillSliceConfig cfg;
        cfg.interleave_fair = true;
        cfg.fair_no_preempt_max_ms = 0.0;
        PrefillSliceController ctl(cfg);
        require(ctl.bco_row_budget(kBase, 256, false, false) == kBase,
                "!is_writing returns base_budget unchanged");
    }

    // 3) fair_no_preempt_max_ms == 25.0 with piece_is_no_preempt == true -> base_budget unchanged;
    //    when grace window expires (piece_is_no_preempt == false) while writing -> capped to first_most.
    {
        PrefillSliceConfig cfg;
        cfg.interleave_fair = true;
        cfg.fair_no_preempt_max_ms = 25.0;
        PrefillSliceController ctl(cfg);
        require(ctl.bco_row_budget(kBase, 256, true, true) == kBase,
                "piece_is_no_preempt=true preserves base_budget during grace window");
        require(ctl.bco_row_budget(kBase, 256, true, false) == 256,
                "piece_is_no_preempt=false caps BCO row budget to first_most");
    }

    // 4) fair_no_preempt_max_ms == 0.0 with is_writing == true && !piece_is_no_preempt ->
    //    caps to first_most (256), while first_most <= 0 or > base_budget returns base_budget.
    {
        PrefillSliceConfig cfg;
        cfg.interleave_fair = true;
        cfg.fair_no_preempt_max_ms = 0.0;
        PrefillSliceController ctl(cfg);
        require(ctl.bco_row_budget(kBase, 256, true, false) == 256,
                "active writing with fair_no_preempt_max_ms=0 caps BCO budget to 256");
        require(ctl.bco_row_budget(kBase, 0, true, false) == kBase,
                "first_most == 0 returns base_budget");
        require(ctl.bco_row_budget(kBase, -64, true, false) == kBase,
                "first_most < 0 returns base_budget");
        require(ctl.bco_row_budget(kBase, 32768, true, false) == kBase,
                "first_most > base_budget clamps to base_budget");
        require(ctl.bco_row_budget(kBase, kBase, true, false) == kBase,
                "first_most == base_budget returns base_budget");
    }

    std::printf("PASS prefill_slice_test (bco_row_budget)\n");
}

void test_prompt_burst_whole() {
    using strata::poly::compute_prefill_piece;
    using strata::poly::kPromptBurstMax;
    using strata::poly::PrefillPieceInput;
    using strata::poly::prompt_burst_whole;
    using strata::poly::PromptBurstSlotView;

    // 1) Null/empty slots or signed-overflow boundary inputs -> false
    {
        const PromptBurstSlotView slots[2] = {{false, 0, 0}, {false, 0, 0}};
        require(!prompt_burst_whole(nullptr, 2, 1024, 0, 4096), "null slots -> false");
        require(!prompt_burst_whole(slots, 0, 1024, 0, 4096), "zero n_slots -> false");
        require(!prompt_burst_whole(slots, 2, 1024, 0, 4096), "no active slot -> false");
        const PromptBurstSlotView fresh_slot[1] = {{true, 1, 0}};
        require(!prompt_burst_whole(fresh_slot, 1, 1024, INT64_MAX, 4096), "INT64_MAX held_rows -> false without overflow");
        require(!prompt_burst_whole(fresh_slot, 1, 1024, kPromptBurstMax + 1, 4096), "held_rows > cap -> false");
    }
    // 2) Slot 0 just admitted with produced=1, windows=0 -> true while under burst_rows & kPromptBurstMax
    {
        const PromptBurstSlotView slots[2] = {{true, 1, 0}, {false, 0, 0}};
        require(prompt_burst_whole(slots, 2, 2048, 0, 4096), "fresh slot 0 allows short burst read whole");
        require(!prompt_burst_whole(slots, 2, 4096, 0, 4096), "unread == burst_rows rejected");
        require(!prompt_burst_whole(slots, 2, 2048, kPromptBurstMax - 1024, 4096), "exceeding kPromptBurstMax rejected");
        require(prompt_burst_whole(slots, 2, 1024, kPromptBurstMax - 1024, 4096), "exact kPromptBurstMax allowed");
    }
    // 3) Any active slot that ran a decode window (windows > 0) or produced > 1 -> false (never hold started replies)
    {
        const PromptBurstSlotView ran_win[2] = {{true, 1, 1}, {true, 0, 0}};
        require(!prompt_burst_whole(ran_win, 2, 1024, 0, 4096), "slot with windows > 0 ends burst");
        const PromptBurstSlotView multi_prod[2] = {{true, 2, 0}, {true, 1, 0}};
        require(!prompt_burst_whole(multi_prod, 2, 1024, 0, 4096), "slot with produced > 1 ends burst");
    }
    // 4) compute_prefill_piece with prompt_burst_whole=true reads whole (piece_max_tokens=0, default_piece_calls)
    {
        PrefillSliceController ctl(PrefillSliceConfig{});
        PrefillPieceInput in{};
        in.is_writing = true;
        in.cached = true;
        in.max_rows = 2048;
        in.default_piece_calls = 8;
        in.prompt_burst_whole = false;
        const auto sliced = compute_prefill_piece(ctl, in);
        require(sliced.piece_max_tokens == 512 && sliced.piece_calls == 1, "default writing slices to 512");
        in.prompt_burst_whole = true;
        const auto whole = compute_prefill_piece(ctl, in);
        require(whole.piece_max_tokens == 0 && whole.piece_calls == 8, "prompt_burst_whole reads whole");
    }
    // 5) PromptBurstTracker idempotence: repeated set_prefill_piece(0, ...) calls on one request never double-debit
    {
        strata::poly::PromptBurstTracker tr{};
        std::vector<PromptBurstSlotView> slots = {{true, 1, 0}, {false, 0, 0}};
        tr.begin_request();
        require(tr.evaluate(slots, true, true, false, false, 0, 2000, 0, 2048), "first call debits 2000");
        require(tr.held_rows == 2000 && tr.req_debited == 2000, "held == 2000");
        // Resumed 1000 tokens -> second evaluate updates debit from 2000 to 1000 (not 3000!)
        require(tr.evaluate(slots, true, true, false, false, 0, 2000, 1000, 2048), "second call idempotent");
        require(tr.held_rows == 1000 && tr.req_debited == 1000, "held adjusted to 1000");
        // Third call with same ctx_pos stays 1000
        require(tr.evaluate(slots, true, true, false, false, 0, 2000, 1000, 2048), "third call idempotent");
        require(tr.held_rows == 1000 && tr.req_debited == 1000, "still 1000");
        // Next request adds on top of 1000 cleanly
        tr.begin_request();
        require(tr.evaluate(slots, true, true, false, false, 0, 1500, 0, 2048), "second request debits 1500");
        require(tr.held_rows == 2500 && tr.req_debited == 1500, "held == 2500");
        tr.on_decode_step();
        require(tr.held_rows == 0 && tr.req_debited == 0, "decode step resets held");
    }
    std::printf("PASS prefill_slice_test (prompt_burst_whole)\n");
}

void test_large_max_rows_mixed_decode_cap() {
    // Verify that raising engine.max_rows() to 8192 / 16384 (apple10-ultra-192g+) NEVER widens
    // active mixed-decode prefill chunks past <= 2048 (0-env Apple10), <= 512 (MIXED_BATCH=1),
    // or <= 4096 (no_preempt), while solo prefill (!writing) runs full macro-chunks (pmax == 0).
    PrefillSliceConfig cfg_a10;
    cfg_a10.auto_large_writing_chunk = true;
    cfg_a10.auto_burst_writing_chunk = 0;  // Ultra: burst stays at auto_large 2048
    PrefillSliceController ctl_a10(cfg_a10);

    for (int64_t max_rows : {int64_t(8192), int64_t(16384)}) {
        require(ctl_a10.writing_chunk(max_rows, true, false) == 2048,
                "active decode (writing=true) caps 8K/16K max_rows to <= 2048");
        require(ctl_a10.writing_chunk(max_rows, true, true) == 2048,
                "active decode burst caps 8K/16K max_rows to <= 2048 on Ultra");
        require(ctl_a10.next_chunk(max_rows, false, true) == 0,
                "solo prefill (writing=false) uses full 8K/16K macro-chunks");
        require(strata::poly::align_cache_every_for_max_rows(2048, max_rows, false, true) == max_rows,
                "align_cache_every_for_max_rows aligns default 2048 to 8K/16K");

        strata::poly::PrefillPieceInput in_mix{};
        in_mix.is_writing = true;
        in_mix.cached = true;
        in_mix.max_rows = max_rows;
        in_mix.max_read = 65536;
        in_mix.has_batch_slots = true;
        in_mix.sequences = 64;
        const auto dec_mix = strata::poly::compute_prefill_piece(ctl_a10, in_mix);
        require(dec_mix.piece_calls == 1 && dec_mix.piece_max_tokens == 2048,
                "compute_prefill_piece caps mixed-decode piece to 1 call x 2048 tokens");

        strata::poly::PrefillPieceInput in_np = in_mix;
        in_np.req_no_preempt = true;
        const auto dec_np = strata::poly::compute_prefill_piece(ctl_a10, in_np);
        require(dec_np.piece_was_no_preempt && dec_np.piece_max_tokens == 4096,
                "no_preempt piece stays capped at 4096 even with 16K max_rows");

        strata::poly::PrefillPieceInput in_solo = in_mix;
        in_solo.is_writing = false;
        const auto dec_solo = strata::poly::compute_prefill_piece(ctl_a10, in_solo);
        require(dec_solo.piece_calls == 8 && dec_solo.piece_max_tokens == 0,
                "solo prefill (!writing) stays uncapped for full 16K macro-chunks");
    }

    // MIXED_BATCH=1 stays strictly <= 512 even with max_rows=16384.
    PrefillSliceConfig cfg_mb;
    cfg_mb.enabled = true;
    cfg_mb.auto_large_writing_chunk = true;
    PrefillSliceController ctl_mb(cfg_mb);
    require(ctl_mb.next_chunk(16384, true, true) == 128,
            "MIXED_BATCH=1 starts at 128 (<= 512) even with max_rows=16384");

    // Cold-start PromptBurstTracker stays capped at burst_rows <= 8192 even with max_rows=16384.
    {
        strata::poly::PromptBurstTracker tr{};
        std::vector<strata::poly::PromptBurstSlotView> slots = {{true, 1, 0}, {false, 0, 0}};
        tr.begin_request();
        require(!tr.evaluate(slots, true, true, false, false, 0, 12000, 0, 16384),
                "unread=12000 at max_rows=16384 must NOT trigger prompt_burst_whole (burst_rows capped at 8192)");
        tr.begin_request();
        require(!tr.evaluate(slots, true, true, false, false, 0, 8192, 0, 16384),
                "unread=8192 at max_rows=16384 must NOT trigger prompt_burst_whole");
        tr.begin_request();
        require(tr.evaluate(slots, true, true, false, false, 0, 4096, 0, 16384),
                "unread=4096 (<8192) at max_rows=16384 still triggers prompt_burst_whole");
    }

    std::printf("PASS prefill_slice_test (large_max_rows_mixed_decode_cap)\n");
}

}  // namespace

int main() {
    test_disabled_default_is_legacy_byte_identical();
    test_partial_cache_m4_never_shrinks_below_512();
    test_all_cached_multiples_of_64_and_adaptation();
    test_weight_floor_guard_prevents_collapse();
    test_simulated_clock_room_a_tpot_under_25ms();
    test_byield_min_remaining_512_alignment();
    test_batch_prefill_chunk_and_decode_cap();
    test_decode_gap_ms_mode();
    test_align_cache_every_for_max_rows();
    test_partial_writing_chunk();
    test_batch_interleave_fair();
    test_auto_burst_writing_chunk();
    test_bg_prefill_chunk();
    test_fair_no_preempt_ms();
    test_prefill_ul_min_chunk();
    test_bco_row_budget();
    test_prompt_burst_whole();
    test_large_max_rows_mixed_decode_cap();
    return 0;
}
