// src/poly/solo_df2_leviathan_test.cpp - host-only tests for solo DFlash2 + Leviathan helpers.
#include "cuda_hw_topo.hpp"
#include "solo_df2_leviathan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

using strata::poly::leviathan_dcut_enabled;
using strata::poly::leviathan_dcut_explicit_env_enabled;
using strata::poly::leviathan_dcut_reset_env_cache_for_test;
using strata::poly::parse_leviathan_dcut_env;
using strata::poly::parse_leviathan_dcut_env_tri;
using strata::poly::resolve_leviathan_dcut_env;
using strata::poly::resolve_solo_full_draft_window;
using strata::poly::run_solo_df2_leviathan_verify;
using strata::poly::should_enter_hybrid_solo_df2;
using strata::poly::should_use_solo_dcut;
using strata::poly::SoloDf2LeviathanResult;

namespace {

int failures = 0;

void check(bool ok, const char* what, int line) {
    if (ok) return;
    std::fprintf(stderr, "solo_df2_leviathan_test:%d: FAILED: %s\n", line, what);
    ++failures;
}
#define CHECK(x) check((x), #x, __LINE__)

void test_parse_leviathan_dcut_env() {
    // Default OFF: nullptr, empty, whitespace-only.
    CHECK(!parse_leviathan_dcut_env(nullptr));
    CHECK(!parse_leviathan_dcut_env(""));
    CHECK(!parse_leviathan_dcut_env("   "));
    CHECK(!parse_leviathan_dcut_env("\t\r\n"));

    // Explicit disable / unrecognized / long strings stay OFF.
    CHECK(!parse_leviathan_dcut_env("0"));
    CHECK(!parse_leviathan_dcut_env("off"));
    CHECK(!parse_leviathan_dcut_env("OFF"));
    CHECK(!parse_leviathan_dcut_env("Off"));
    CHECK(!parse_leviathan_dcut_env("false"));
    CHECK(!parse_leviathan_dcut_env("FALSE"));
    CHECK(!parse_leviathan_dcut_env("False"));
    CHECK(!parse_leviathan_dcut_env("no"));
    CHECK(!parse_leviathan_dcut_env("NO"));
    CHECK(!parse_leviathan_dcut_env("No"));
    CHECK(!parse_leviathan_dcut_env(" 0 "));
    CHECK(!parse_leviathan_dcut_env("\tOFF\n"));
    CHECK(!parse_leviathan_dcut_env("  false "));
    CHECK(!parse_leviathan_dcut_env("2"));
    CHECK(!parse_leviathan_dcut_env("01"));
    CHECK(!parse_leviathan_dcut_env("on1"));
    CHECK(!parse_leviathan_dcut_env("truthy"));
    CHECK(!parse_leviathan_dcut_env("0123456789abcdef0123456789"));

    // Explicit opt-in values (case-insensitive, optional surrounding ASCII whitespace).
    CHECK(parse_leviathan_dcut_env("1"));
    CHECK(parse_leviathan_dcut_env(" 1 "));
    CHECK(parse_leviathan_dcut_env("\t1\n"));
    CHECK(parse_leviathan_dcut_env("on"));
    CHECK(parse_leviathan_dcut_env("ON"));
    CHECK(parse_leviathan_dcut_env("On"));
    CHECK(parse_leviathan_dcut_env("true"));
    CHECK(parse_leviathan_dcut_env("True"));
    CHECK(parse_leviathan_dcut_env("TRUE"));
    CHECK(parse_leviathan_dcut_env("yes"));
    CHECK(parse_leviathan_dcut_env("Yes"));
    CHECK(parse_leviathan_dcut_env("YES"));
    CHECK(parse_leviathan_dcut_env("  true "));
}

void test_should_use_solo_dcut() {
    // Exhaustive truth-table verification over all 32 boolean combinations.
    for (int g = 0; g <= 1; ++g) {
        for (int dmtp = 0; dmtp <= 1; ++dmtp) {
            for (int lev = 0; lev <= 1; ++lev) {
                for (int dcut = 0; dcut <= 1; ++dcut) {
                    for (int lev_dcut = 0; lev_dcut <= 1; ++lev_dcut) {
                        const bool expected =
                            (g != 0) && (dmtp == 0) && (dcut != 0) && ((lev == 0) || (lev_dcut != 0));
                        CHECK(should_use_solo_dcut(g != 0, dmtp != 0, lev != 0, dcut != 0, lev_dcut != 0) == expected);
                    }
                }
            }
        }
    }

    // Explicit scenario checks.
    // Default T=0 (use_leviathan=false) must be identical regardless of STRATA_POLY_LEVIATHAN_DCUT.
    CHECK(should_use_solo_dcut(true, false, false, true, true));
    CHECK(should_use_solo_dcut(true, false, false, true, false));
    // 1-shot DFlash2 + Leviathan D-cut is opt-in (disabled by default when leviathan_dcut_enabled=false).
    CHECK(should_use_solo_dcut(true, false, true, true, true));
    CHECK(!should_use_solo_dcut(true, false, true, true, false));
    // DMTP, non-at-once MTP, or global STRATA_DCUT=0 always disable D-cut.
    CHECK(!should_use_solo_dcut(true, true, true, true, true));
    CHECK(!should_use_solo_dcut(false, false, true, true, true));
    CHECK(!should_use_solo_dcut(true, false, true, false, true));
}

void test_resolve_solo_full_draft_window() {
    // Exhaustive truth-table over all combinations of booleans, tri-state force_max_mode (-1/0/1),
    // and df2_conf_cut values (<=0, >0, NaN).
    const float conf_cuts[] = {-0.25f, 0.0f, 0.5f, std::numeric_limits<float>::quiet_NaN()};
    for (int g = 0; g <= 1; ++g) {
        for (int dmtp = 0; dmtp <= 1; ++dmtp) {
            for (int dcut = 0; dcut <= 1; ++dcut) {
                for (int fm : {-1, 0, 1}) {
                    for (int def_full = 0; def_full <= 1; ++def_full) {
                        for (float cut : conf_cuts) {
                            bool expected = false;
                            if (g != 0 && dmtp == 0 && dcut != 0) {
                                if (fm >= 0) {
                                    expected = (fm != 0);
                                } else if (cut > 0.f) {
                                    expected = false;
                                } else {
                                    expected = (def_full != 0);
                                }
                            }
                            CHECK(resolve_solo_full_draft_window(g != 0, dmtp != 0, dcut != 0, fm, def_full != 0,
                                                                 cut) == expected);
                        }
                    }
                }
            }
        }
    }

    // Explicit precedence regressions:
    // 1. STRATA_DCUT=0 (dcut_enabled=false) ALWAYS returns false, even with explicit force_max_mode=1 or default=true.
    CHECK(!resolve_solo_full_draft_window(true, false, false, 1, true, 0.0f));
    CHECK(!resolve_solo_full_draft_window(true, false, false, -1, true, 0.0f));
    // 2. Explicit STRATA_POLY_DCUT_FORCE_MAX=0 overrides engine_default_full=true.
    CHECK(!resolve_solo_full_draft_window(true, false, true, 0, true, 0.0f));
    // 3. Explicit STRATA_POLY_DCUT_FORCE_MAX=1 overrides both engine_default_full=false and df2_conf_cut>0.
    CHECK(resolve_solo_full_draft_window(true, false, true, 1, false, 0.5f));
    // 4. Explicit df2_conf_cut>0 beats unset auto engine_default_full=true.
    CHECK(!resolve_solo_full_draft_window(true, false, true, -1, true, 0.5f));
    // 5. Unset force_max_mode with df2_conf_cut<=0 follows engine_default_full.
    CHECK(resolve_solo_full_draft_window(true, false, true, -1, true, 0.0f));
    CHECK(!resolve_solo_full_draft_window(true, false, true, -1, false, 0.0f));
    // 6. Non-at-once or DMTP always returns false.
    CHECK(!resolve_solo_full_draft_window(false, false, true, 1, true, 0.0f));
    CHECK(!resolve_solo_full_draft_window(true, true, true, 1, true, 0.0f));
}

void test_should_enter_hybrid_solo_df2() {
    // Compile-time constant evaluation checks.
    static_assert(!should_enter_hybrid_solo_df2(false, false, 1, 1));
    static_assert(should_enter_hybrid_solo_df2(false, false, 2, 1));
    static_assert(!should_enter_hybrid_solo_df2(false, true, 10, 5));
    static_assert(!should_enter_hybrid_solo_df2(false, true, 32, 1));
    static_assert(should_enter_hybrid_solo_df2(false, true, 32, 2));
    static_assert(should_enter_hybrid_solo_df2(true, true, 2, 1));
    static_assert(!should_enter_hybrid_solo_df2(true, true, 1, 10));

    // 1. rem_tokens < 2 always blocks entry (even if already_in_solo_df2 or !was_multi_slot).
    for (int64_t rem : {-5, -1, 0, 1}) {
        CHECK(!should_enter_hybrid_solo_df2(false, false, rem, 0));
        CHECK(!should_enter_hybrid_solo_df2(false, false, rem, 10));
        CHECK(!should_enter_hybrid_solo_df2(true, false, rem, 10));
        CHECK(!should_enter_hybrid_solo_df2(true, true, rem, 10));
        CHECK(!should_enter_hybrid_solo_df2(false, true, rem, 10, 0, 0));
    }

    // 2. True solo start (!was_multi_slot): enters immediately when rem_tokens >= 2 (zero latency penalty).
    CHECK(should_enter_hybrid_solo_df2(false, false, 2, 0));
    CHECK(should_enter_hybrid_solo_df2(false, false, 2, 1));
    CHECK(should_enter_hybrid_solo_df2(false, false, 10, 1));
    CHECK(should_enter_hybrid_solo_df2(false, false, 128, 1));

    // 3. Already in solo_df2 for this slot: keeps decoding while rem_tokens >= 2 regardless of tail/streak.
    CHECK(should_enter_hybrid_solo_df2(true, true, 2, 0));
    CHECK(should_enter_hybrid_solo_df2(true, true, 10, 1));
    CHECK(should_enter_hybrid_solo_df2(true, true, 31, 1));
    CHECK(should_enter_hybrid_solo_df2(true, false, 2, 1));

    // 4. Draining after a C >= 2 wave (was_multi_slot && !already_in_solo_df2):
    //    must satisfy BOTH rem_tokens >= min_tail_tokens (default 32) AND lone_slot_streak >= min_streak (default 2).
    //    (a) Short tail (e.g., 8x64k final 10 tokens): stays in --batch-mtp even for large streak.
    CHECK(!should_enter_hybrid_solo_df2(false, true, 10, 1));
    CHECK(!should_enter_hybrid_solo_df2(false, true, 10, 2));
    CHECK(!should_enter_hybrid_solo_df2(false, true, 10, 10));
    CHECK(!should_enter_hybrid_solo_df2(false, true, 31, 2));
    CHECK(!should_enter_hybrid_solo_df2(false, true, 31, 100));
    //    (b) Long tail but streak < 2 (first lone step after wave): waits 1 step for hysteresis.
    CHECK(!should_enter_hybrid_solo_df2(false, true, 32, 0));
    CHECK(!should_enter_hybrid_solo_df2(false, true, 32, 1));
    CHECK(!should_enter_hybrid_solo_df2(false, true, 256, 1));
    //    (c) Exact threshold & above: enters solo_df2 cleanly.
    CHECK(should_enter_hybrid_solo_df2(false, true, 32, 2));
    CHECK(should_enter_hybrid_solo_df2(false, true, 33, 2));
    CHECK(should_enter_hybrid_solo_df2(false, true, 128, 5));

    // 5. Custom min_tail_tokens and min_streak parameters.
    CHECK(!should_enter_hybrid_solo_df2(false, true, 63, 3, 64, 3));
    CHECK(!should_enter_hybrid_solo_df2(false, true, 64, 2, 64, 3));
    CHECK(should_enter_hybrid_solo_df2(false, true, 64, 3, 64, 3));

    // 6. Multi-step wave drain state-machine simulation:
    //    8x64k wave -> 7 slots finish -> last slot has 100 tokens -> step 1 skips (streak=1),
    //    step 2 enters (streak=2, rem=98>=32), subsequent steps stay in solo_df2 even when rem drops < 32.
    {
        bool in_solo = false;
        const bool saw_multi = true;
        int streak = 0;
        int64_t rem = 100;
        // Step 1 alone: streak=1 -> stay on batch-mtp.
        ++streak;
        CHECK(!should_enter_hybrid_solo_df2(in_solo, saw_multi, rem, streak));
        rem -= 2;
        // Step 2 alone: streak=2, rem=98 -> enter solo_df2!
        ++streak;
        CHECK(should_enter_hybrid_solo_df2(in_solo, saw_multi, rem, streak));
        in_solo = true;
        // Later when rem drops to 10: still stays in solo_df2!
        rem = 10;
        CHECK(should_enter_hybrid_solo_df2(in_solo, saw_multi, rem, streak));
        // When rem drops to 1: exits solo_df2!
        rem = 1;
        CHECK(!should_enter_hybrid_solo_df2(in_solo, saw_multi, rem, streak));
    }
}

void test_leviathan_dcut_autotune_rollback() {
    // Pure tri-state & resolver checks.
    CHECK(parse_leviathan_dcut_env_tri(nullptr) == -1);
    CHECK(parse_leviathan_dcut_env_tri("") == -1);
    CHECK(parse_leviathan_dcut_env_tri(" \t\n ") == -1);
    CHECK(parse_leviathan_dcut_env_tri("0") == 0);
    CHECK(parse_leviathan_dcut_env_tri("off") == 0);
    CHECK(parse_leviathan_dcut_env_tri("1") == 1);
    CHECK(parse_leviathan_dcut_env_tri(" Yes ") == 1);

    CHECK(!resolve_leviathan_dcut_env(nullptr, true));
    CHECK(!resolve_leviathan_dcut_env("0", true));
    CHECK(resolve_leviathan_dcut_env("1", true));
    CHECK(resolve_leviathan_dcut_env("true", true));
    CHECK(!resolve_leviathan_dcut_env("1", false));
    CHECK(!resolve_leviathan_dcut_env("true", false));
    CHECK(!resolve_leviathan_dcut_env("YES", false));
    // Tier-default tri-state precedence: unset/whitespace defers to tier_default; explicit 0/1 overrides;
    // STRATA_CUDA_AUTOTUNE=0 overrides everything.
    CHECK(resolve_leviathan_dcut_env(nullptr, true, /*tier_default=*/true));
    CHECK(resolve_leviathan_dcut_env("   ", true, /*tier_default=*/true));
    CHECK(!resolve_leviathan_dcut_env("0", true, /*tier_default=*/true));
    CHECK(!resolve_leviathan_dcut_env("off", true, /*tier_default=*/true));
    CHECK(!resolve_leviathan_dcut_env(nullptr, false, /*tier_default=*/true));
    CHECK(!resolve_leviathan_dcut_env("1", false, /*tier_default=*/true));

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(GGML_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    using namespace strata::poly::cuda_detail;
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    const char* const kEnv = "STRATA_POLY_LEVIATHAN_DCUT";
    const char* prev_raw = std::getenv(kEnv);
    const bool had_prev = (prev_raw != nullptr);
    const std::string prev_val = had_prev ? std::string(prev_raw) : std::string();
    auto set_var = [](const char* k, const char* v) {
#if defined(_WIN32)
        _putenv_s(k, v ? v : "");
#else
        if (v) setenv(k, v, 1);
        else unsetenv(k);
#endif
    };

    // Baseline tier: default OFF when unset and autotune=1.
    reset_active_cuda_tier_defaults();
    set_cuda_autotune_override_for_test(1);
    set_var(kEnv, nullptr);
    leviathan_dcut_reset_env_cache_for_test();
    CHECK(!leviathan_dcut_enabled());

    // Opt-in ON when STRATA_POLY_LEVIATHAN_DCUT=1 and autotune=1.
    set_var(kEnv, "1");
    leviathan_dcut_reset_env_cache_for_test();
    CHECK(leviathan_dcut_enabled());

    // Atomic rollback: STRATA_CUDA_AUTOTUNE=0 disables even cached STRATA_POLY_LEVIATHAN_DCUT=1.
    set_cuda_autotune_override_for_test(0);
    CHECK(!leviathan_dcut_enabled());

    // Restoring autotune=1 restores cached opt-in value.
    set_cuda_autotune_override_for_test(1);
    CHECK(leviathan_dcut_enabled());

    // Topology-pinned tier defaults (explicit synthetic CudaHwTopo fixtures, independent of build host GPU):
    CudaHwTopo t96{};
    t96.sm_major = 12;
    t96.sm_minor = 0;
    t96.sm_count = 188;
    t96.total_vram_bytes = 96 * kGiB;
    t96.host_ram_bytes = 128 * kGiB;

    CudaHwTopo t89{};
    t89.sm_major = 8;
    t89.sm_minor = 9;
    t89.sm_count = 128;
    t89.total_vram_bytes = 24 * kGiB;
    t89.host_ram_bytes = 64 * kGiB;

    CudaHwTopo tw8{};
    tw8.sm_major = 12;
    tw8.sm_minor = 0;
    tw8.sm_count = 26;
    tw8.total_vram_bytes = 8 * kGiB;
    tw8.host_ram_bytes = 32 * kGiB;
    tw8.is_windows = true;
    tw8.is_wddm = true;

    CudaHwTopo tgb10{};
    tgb10.sm_major = 12;
    tgb10.sm_minor = 1;
    tgb10.sm_count = 48;
    tgb10.total_vram_bytes = 128 * kGiB;
    tgb10.host_ram_bytes = 128 * kGiB;

    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 20 * kGiB;
    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;

    // 1) sm120-96g-linux: solo_leviathan_dcut defaults OFF (eliminates non-F0-measurable TVD distortion);
    //    both solo and C>=2 batch stay OFF when unset, while explicit STRATA_POLY_LEVIATHAN_DCUT=1 opt-in works!
    set_active_cuda_tier_defaults(cuda_tier_defaults(t96, ctx_res, true));
    set_var(kEnv, nullptr);
    leviathan_dcut_reset_env_cache_for_test();
    CHECK(!leviathan_dcut_enabled());
    CHECK(!leviathan_dcut_explicit_env_enabled());
    CHECK(resolve_cuda_default_dcut_min_slope(active_cuda_tier_defaults(), true) == 0.02);
    CHECK(resolve_cuda_default_dcut_min_slope(active_cuda_tier_defaults(), false) == 0.16);

    // Explicit =1 enables both solo and C>=2 explicit-env helper; AUTOTUNE=0 rolls back both atomically.
    set_var(kEnv, "1");
    leviathan_dcut_reset_env_cache_for_test();
    CHECK(leviathan_dcut_enabled());
    CHECK(leviathan_dcut_explicit_env_enabled());
    set_cuda_autotune_override_for_test(0);
    CHECK(!leviathan_dcut_enabled());
    CHECK(!leviathan_dcut_explicit_env_enabled());
    set_cuda_autotune_override_for_test(1);

    set_var(kEnv, "0");
    leviathan_dcut_reset_env_cache_for_test();
    CHECK(!leviathan_dcut_enabled());
    CHECK(!leviathan_dcut_explicit_env_enabled());

    set_var(kEnv, nullptr);
    leviathan_dcut_reset_env_cache_for_test();
    CHECK(!leviathan_dcut_enabled());
    CHECK(!leviathan_dcut_explicit_env_enabled());
    set_cuda_autotune_override_for_test(0);
    CHECK(!leviathan_dcut_enabled());
    CHECK(!leviathan_dcut_explicit_env_enabled());
    set_cuda_autotune_override_for_test(1);

    // 2) Non-96g tiers (sm89-24g, sm120-8g-wddm, sm121-gb10): default OFF when unset, slope stays 0.16.
    //    Model-aware overload leviathan_dcut_enabled(model_default) honors model_default=true when env is unset,
    //    lets explicit =0 override model_default=true, and rolls back atomically on STRATA_CUDA_AUTOTUNE=0.
    const CudaTierDefaults others[] = {
        cuda_tier_defaults(t89, ctx_res, true),
        cuda_tier_defaults(tw8, ctx_part, true),
        cuda_tier_defaults(tgb10, ctx_res, true),
    };
    for (const auto& d : others) {
        set_active_cuda_tier_defaults(d);
        set_var(kEnv, nullptr);
        leviathan_dcut_reset_env_cache_for_test();
        CHECK(!leviathan_dcut_enabled());
        CHECK(!leviathan_dcut_enabled(false));
        CHECK(leviathan_dcut_enabled(true));
        CHECK(!leviathan_dcut_explicit_env_enabled());
        CHECK(resolve_cuda_default_dcut_min_slope(active_cuda_tier_defaults(), true) == 0.16);

        set_cuda_autotune_override_for_test(0);
        CHECK(!leviathan_dcut_enabled(true));
        set_cuda_autotune_override_for_test(1);

        set_var(kEnv, "0");
        leviathan_dcut_reset_env_cache_for_test();
        CHECK(!leviathan_dcut_enabled(true));

        set_var(kEnv, "1");
        leviathan_dcut_reset_env_cache_for_test();
        CHECK(leviathan_dcut_enabled());
        CHECK(leviathan_dcut_enabled(false));
        CHECK(leviathan_dcut_enabled(true));
        CHECK(leviathan_dcut_explicit_env_enabled());
    }

    // Restore process env, active defaults & autotune override.
    reset_active_cuda_tier_defaults();
    if (had_prev) set_var(kEnv, prev_val.c_str());
    else set_var(kEnv, nullptr);
    leviathan_dcut_reset_env_cache_for_test();
    set_cuda_autotune_override_for_test(-1);
#else
    const char* const kEnv = "STRATA_POLY_LEVIATHAN_DCUT";
    const char* prev_raw = std::getenv(kEnv);
    const bool had_prev = (prev_raw != nullptr);
    const std::string prev_val = had_prev ? std::string(prev_raw) : std::string();
    auto set_var = [](const char* k, const char* v) {
#if defined(_WIN32)
        _putenv_s(k, v ? v : "");
#else
        if (v) setenv(k, v, 1);
        else unsetenv(k);
#endif
    };
    set_var(kEnv, nullptr);
    CHECK(!leviathan_dcut_enabled(false));
    CHECK(leviathan_dcut_enabled(true));
    set_var(kEnv, "0");
    CHECK(!leviathan_dcut_enabled(true));
    set_var(kEnv, "1");
    CHECK(leviathan_dcut_enabled(false));
    if (had_prev) set_var(kEnv, prev_val.c_str());
    else set_var(kEnv, nullptr);
#endif
}

struct MockStep {
    bool accepted = false;
    int32_t tok_out = 0;
};

void test_verify_case1_reject_at_0() {
    const int32_t w[4] = {10, 20, 30, 40};
    std::vector<int32_t> held = {10};
    std::vector<int32_t> emitted;
    std::vector<int32_t> observed;
    std::vector<int> verified_rows;
    int bonus_calls = 0;

    const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
        w, 4,
        [](int32_t&) { return false; },
        [&](int row, int32_t draft_tok, int32_t& tok_out) {
            CHECK(row == 0 && draft_tok == 20);
            CHECK(held == std::vector<int32_t>{10});
            verified_rows.push_back(row);
            tok_out = 99;
            return false;
        },
        [&](int32_t tok) { observed.push_back(tok); },
        [&](int32_t tok) {
            emitted.push_back(tok);
            return true;
        },
        [&](int32_t tok) { held.push_back(tok); },
        [&](int, bool&) {
            ++bonus_calls;
            return 77;
        });

    CHECK(r.next_token == 99);
    CHECK(r.kept_n == 1);
    CHECK(r.right == 0);
    CHECK(r.acc_step == 0);
    CHECK(r.more);
    CHECK(!r.any_override);
    CHECK(held == std::vector<int32_t>{10});
    CHECK(emitted == std::vector<int32_t>{99});
    CHECK(observed == std::vector<int32_t>{99});
    CHECK(verified_rows == std::vector<int>{0});
    CHECK(bonus_calls == 0);
}

void test_verify_case2_accept_0_reject_1() {
    const int32_t w[4] = {10, 20, 30, 40};
    const MockStep steps[2] = {{true, 20}, {false, 88}};
    std::vector<int32_t> held = {10};
    std::vector<std::vector<int32_t>> held_seen;
    std::vector<int32_t> emitted;
    std::vector<int32_t> observed;
    int bonus_calls = 0;

    const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
        w, 4,
        [](int32_t&) { return false; },
        [&](int row, int32_t draft_tok, int32_t& tok_out) {
            CHECK(draft_tok == w[row + 1]);
            held_seen.push_back(held);
            tok_out = steps[row].tok_out;
            return steps[row].accepted;
        },
        [&](int32_t tok) { observed.push_back(tok); },
        [&](int32_t tok) {
            emitted.push_back(tok);
            return true;
        },
        [&](int32_t tok) { held.push_back(tok); },
        [&](int, bool&) {
            ++bonus_calls;
            return 77;
        });

    CHECK(r.next_token == 88);
    CHECK(r.kept_n == 2);
    CHECK(r.right == 1);
    CHECK(r.acc_step == 1);
    CHECK(r.more);
    CHECK(!r.any_override);
    CHECK(held == (std::vector<int32_t>{10, 20}));
    CHECK(held_seen.size() == 2);
    CHECK(held_seen[0] == std::vector<int32_t>{10});
    CHECK(held_seen[1] == (std::vector<int32_t>{10, 20}));
    CHECK(emitted == (std::vector<int32_t>{20, 88}));
    CHECK(observed == (std::vector<int32_t>{20, 88}));
    CHECK(bonus_calls == 0);
}

void test_verify_case3_accept_all_plus_bonus() {
    const int32_t w[4] = {10, 20, 30, 40};
    std::vector<int32_t> held = {10};
    std::vector<int32_t> emitted;
    std::vector<int32_t> observed;
    std::vector<int32_t> held_at_bonus;
    int bonus_calls = 0;
    int bonus_row = -1;

    const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
        w, 4,
        [](int32_t&) { return false; },
        [&](int row, int32_t draft_tok, int32_t& tok_out) {
            CHECK(draft_tok == w[row + 1]);
            tok_out = draft_tok;
            return true;
        },
        [&](int32_t tok) { observed.push_back(tok); },
        [&](int32_t tok) {
            emitted.push_back(tok);
            return true;
        },
        [&](int32_t tok) { held.push_back(tok); },
        [&](int row, bool&) {
            ++bonus_calls;
            bonus_row = row;
            held_at_bonus = held;
            // pick_row() observes the bonus token internally; run_solo_df2_leviathan_verify must not double-observe.
            observed.push_back(77);
            return 77;
        });

    CHECK(r.next_token == 77);
    CHECK(r.kept_n == 4);
    CHECK(r.right == 3);
    CHECK(r.acc_step == 3);
    CHECK(r.more);
    CHECK(!r.any_override);
    CHECK(held == (std::vector<int32_t>{10, 20, 30, 40}));
    CHECK(held_at_bonus == (std::vector<int32_t>{10, 20, 30, 40}));
    CHECK(emitted == (std::vector<int32_t>{20, 30, 40, 77}));
    CHECK(observed == (std::vector<int32_t>{20, 30, 40, 77}));
    CHECK(bonus_calls == 1);
    CHECK(bonus_row == 3);
}

void test_verify_case4_accept_eos_no_double_count() {
    constexpr int32_t kEos = 2;
    // Subcase 4a: accept j=0 & hit EOS (more=false).
    {
        const int32_t w[4] = {10, kEos, 30, 40};
        std::vector<int32_t> held = {10};
        std::vector<int32_t> emitted;
        std::vector<int32_t> observed;
        int bonus_calls = 0;

        const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
            w, 4,
            [](int32_t&) { return false; },
            [&](int row, int32_t draft_tok, int32_t& tok_out) {
                CHECK(row == 0);
                tok_out = draft_tok;
                return true;
            },
            [&](int32_t tok) { observed.push_back(tok); },
            [&](int32_t tok) {
                emitted.push_back(tok);
                return tok != kEos;
            },
            [&](int32_t tok) { held.push_back(tok); },
            [&](int, bool&) {
                ++bonus_calls;
                return 77;
            });

        CHECK(r.next_token == kEos);
        CHECK(r.kept_n == 1);
        CHECK(r.right == 1);
        CHECK(r.acc_step == 1);
        CHECK(!r.more);
        CHECK(held == std::vector<int32_t>{10});
        CHECK(emitted == std::vector<int32_t>{kEos});
        CHECK(observed == std::vector<int32_t>{kEos});
        CHECK(bonus_calls == 0);
    }

    // Subcase 4b: accept j=0, j=1, then final draft j=2 hits EOS (more=false): must NOT call bonus or push EOS.
    {
        const int32_t w[4] = {10, 20, 30, kEos};
        std::vector<int32_t> held = {10};
        std::vector<int32_t> emitted;
        int bonus_calls = 0;

        const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
            w, 4,
            [](int32_t&) { return false; },
            [&](int, int32_t draft_tok, int32_t& tok_out) {
                tok_out = draft_tok;
                return true;
            },
            [](int32_t) {},
            [&](int32_t tok) {
                emitted.push_back(tok);
                return tok != kEos;
            },
            [&](int32_t tok) { held.push_back(tok); },
            [&](int, bool&) {
                ++bonus_calls;
                return 77;
            });

        CHECK(r.next_token == kEos);
        CHECK(r.kept_n == 3);
        CHECK(r.right == 3);
        CHECK(r.acc_step == 3);
        CHECK(!r.more);
        CHECK(held == (std::vector<int32_t>{10, 20, 30}));
        CHECK(emitted == (std::vector<int32_t>{20, 30, kEos}));
        CHECK(bonus_calls == 0);
    }
}

void test_verify_case5_forced_tokens() {
    // Subcase 5a: forced token at j=0 matches draft w[1], then j=1 accepted by verify, j=2 rejected.
    {
        const int32_t w[4] = {10, 20, 30, 40};
        std::vector<int32_t> held = {10};
        std::vector<int32_t> emitted;
        std::vector<int32_t> observed;
        std::vector<int> verified_rows;
        int forced_calls = 0;
        int bonus_calls = 0;

        const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
            w, 4,
            [&](int32_t& forced) {
                if (forced_calls++ == 0) {
                    forced = 20;
                    return true;
                }
                return false;
            },
            [&](int row, int32_t draft_tok, int32_t& tok_out) {
                verified_rows.push_back(row);
                if (row == 1) {
                    tok_out = draft_tok;
                    return true;
                }
                tok_out = 66;
                return false;
            },
            [&](int32_t tok) { observed.push_back(tok); },
            [&](int32_t tok) {
                emitted.push_back(tok);
                return true;
            },
            [&](int32_t tok) { held.push_back(tok); },
            [&](int, bool&) {
                ++bonus_calls;
                return 77;
            });

        CHECK(r.next_token == 66);
        CHECK(r.kept_n == 3);
        CHECK(r.right == 2);
        CHECK(r.acc_step == 2);
        CHECK(r.more);
        CHECK(r.any_override);
        CHECK(held == (std::vector<int32_t>{10, 20, 30}));
        CHECK(emitted == (std::vector<int32_t>{20, 30, 66}));
        CHECK(observed == (std::vector<int32_t>{20, 30, 66}));
        CHECK(verified_rows == (std::vector<int>{1, 2}));
        CHECK(bonus_calls == 0);
    }

    // Subcase 5b: forced token matches draft AND hits EOS/max_new (more=false).
    {
        constexpr int32_t kEos = 2;
        const int32_t w[4] = {10, kEos, 30, 40};
        std::vector<int32_t> held = {10};
        std::vector<int32_t> emitted;
        std::vector<int32_t> observed;
        int verify_calls = 0;
        int bonus_calls = 0;

        const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
            w, 4,
            [](int32_t& forced) {
                forced = kEos;
                return true;
            },
            [&](int, int32_t, int32_t&) {
                ++verify_calls;
                return false;
            },
            [&](int32_t tok) { observed.push_back(tok); },
            [&](int32_t tok) {
                emitted.push_back(tok);
                return tok != kEos;
            },
            [&](int32_t tok) { held.push_back(tok); },
            [&](int, bool&) {
                ++bonus_calls;
                return 77;
            });

        CHECK(r.next_token == kEos);
        CHECK(r.kept_n == 1);
        CHECK(r.right == 1);
        CHECK(r.acc_step == 1);
        CHECK(!r.more);
        CHECK(r.any_override);
        CHECK(held == std::vector<int32_t>{10});
        CHECK(emitted == std::vector<int32_t>{kEos});
        CHECK(observed == std::vector<int32_t>{kEos});
        CHECK(verify_calls == 0);
        CHECK(bonus_calls == 0);
    }

    // Subcase 5c: forced token mismatches draft at j=0.
    {
        const int32_t w[4] = {10, 20, 30, 40};
        std::vector<int32_t> held = {10};
        std::vector<int32_t> emitted;
        std::vector<int32_t> observed;
        int verify_calls = 0;
        int bonus_calls = 0;

        const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
            w, 4,
            [](int32_t& forced) {
                forced = 55;
                return true;
            },
            [&](int, int32_t, int32_t&) {
                ++verify_calls;
                return true;
            },
            [&](int32_t tok) { observed.push_back(tok); },
            [&](int32_t tok) {
                emitted.push_back(tok);
                return true;
            },
            [&](int32_t tok) { held.push_back(tok); },
            [&](int, bool&) {
                ++bonus_calls;
                return 77;
            });

        CHECK(r.next_token == 55);
        CHECK(r.kept_n == 1);
        CHECK(r.right == 0);
        CHECK(r.acc_step == 0);
        CHECK(r.more);
        CHECK(r.any_override);
        CHECK(held == std::vector<int32_t>{10});
        CHECK(emitted == std::vector<int32_t>{55});
        CHECK(observed == std::vector<int32_t>{55});
        CHECK(verify_calls == 0);
        CHECK(bonus_calls == 0);
    }
}

void test_verify_case6_bonus_hits_eos() {
    constexpr int32_t kEos = 2;
    const int32_t w[4] = {10, 20, 30, 40};
    std::vector<int32_t> held = {10};
    std::vector<int32_t> emitted;
    std::vector<int32_t> observed;
    int bonus_calls = 0;

    const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
        w, 4,
        [](int32_t&) { return false; },
        [&](int row, int32_t draft_tok, int32_t& tok_out) {
            CHECK(draft_tok == w[row + 1]);
            tok_out = draft_tok;
            return true;
        },
        [&](int32_t tok) { observed.push_back(tok); },
        [&](int32_t tok) {
            emitted.push_back(tok);
            return tok != kEos;
        },
        [&](int32_t tok) { held.push_back(tok); },
        [&](int row, bool&) {
            ++bonus_calls;
            CHECK(row == 3);
            observed.push_back(kEos);
            return kEos;
        });

    CHECK(r.next_token == kEos);
    CHECK(r.kept_n == 4);
    CHECK(r.right == 3);
    CHECK(r.acc_step == 3);
    CHECK(!r.more);
    CHECK(!r.any_override);
    CHECK(held == (std::vector<int32_t>{10, 20, 30, 40}));
    CHECK(emitted == (std::vector<int32_t>{20, 30, 40, kEos}));
    CHECK(observed == (std::vector<int32_t>{20, 30, 40, kEos}));
    CHECK(bonus_calls == 1);
}

void test_verify_case7_reject_hits_eos() {
    constexpr int32_t kEos = 2;
    const int32_t w[4] = {10, 20, 30, 40};
    std::vector<int32_t> held = {10};
    std::vector<int32_t> emitted;
    std::vector<int32_t> observed;
    int bonus_calls = 0;

    const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
        w, 4,
        [](int32_t&) { return false; },
        [&](int row, int32_t draft_tok, int32_t& tok_out) {
            CHECK(row == 0 && draft_tok == 20);
            tok_out = kEos;
            return false;
        },
        [&](int32_t tok) { observed.push_back(tok); },
        [&](int32_t tok) {
            emitted.push_back(tok);
            return tok != kEos;
        },
        [&](int32_t tok) { held.push_back(tok); },
        [&](int, bool&) {
            ++bonus_calls;
            return 77;
        });

    CHECK(r.next_token == kEos);
    CHECK(r.kept_n == 1);
    CHECK(r.right == 0);
    CHECK(r.acc_step == 0);
    CHECK(!r.more);
    CHECK(!r.any_override);
    CHECK(held == std::vector<int32_t>{10});
    CHECK(emitted == std::vector<int32_t>{kEos});
    CHECK(observed == std::vector<int32_t>{kEos});
    CHECK(bonus_calls == 0);
}

}  // namespace

int main() {
    test_parse_leviathan_dcut_env();
    test_should_use_solo_dcut();
    test_resolve_solo_full_draft_window();
    test_should_enter_hybrid_solo_df2();
    test_leviathan_dcut_autotune_rollback();
    test_verify_case1_reject_at_0();
    test_verify_case2_accept_0_reject_1();
    test_verify_case3_accept_all_plus_bonus();
    test_verify_case4_accept_eos_no_double_count();
    test_verify_case5_forced_tokens();
    test_verify_case6_bonus_hits_eos();
    test_verify_case7_reject_hits_eos();
    if (failures != 0) {
        std::fprintf(stderr, "solo_df2_leviathan_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("solo_df2_leviathan_test: OK\n");
    return 0;
}
