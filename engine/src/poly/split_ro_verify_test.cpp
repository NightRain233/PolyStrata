// src/poly/split_ro_verify_test.cpp - Host-only unit tests for split_ro_verify.hpp:
// STRATA_POLY_SPLIT_RO_VERIFY env parsing, atomic override semantics, per-stage admission,
// and coordinated all-stage --layer-split RO-GDN verify readiness (zero split-brain).
#include "split_ro_verify.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using strata::poly::SplitRoStageState;
using strata::poly::parse_split_ro_verify_env;
using strata::poly::split_ro_verify_enabled;
using strata::poly::split_ro_verify_override;
using strata::poly::split_ro_verify_pipeline_ready;
using strata::poly::split_ro_verify_stage_ok;

namespace {

static_assert(!parse_split_ro_verify_env(nullptr));
static_assert(!parse_split_ro_verify_env(""));
static_assert(!parse_split_ro_verify_env("0"));
static_assert(parse_split_ro_verify_env("1"));
static_assert(!parse_split_ro_verify_env("2"));
static_assert(!parse_split_ro_verify_env("10"));
static_assert(!parse_split_ro_verify_env("1 "));
static_assert(!parse_split_ro_verify_env(" 1"));
static_assert(!parse_split_ro_verify_env("true"));
static_assert(!parse_split_ro_verify_env("on"));

// Single-card baseline ignores opt_in_enabled and downstream_ok.
static_assert(split_ro_verify_stage_ok(false, false, false, false, true, false));
static_assert(!split_ro_verify_stage_ok(false, false, false, true, false, true));
// Split requires opt_in_enabled, stage_ro_active, and downstream_ok.
static_assert(!split_ro_verify_stage_ok(true, true, false, false, true, true));
static_assert(split_ro_verify_stage_ok(true, true, false, true, true, true));
static_assert(split_ro_verify_stage_ok(true, false, true, true, true, true));
static_assert(!split_ro_verify_stage_ok(true, true, false, true, true, false));
static_assert(!split_ro_verify_stage_ok(true, false, true, true, false, true));
// Non-split with next/pass flags is fail-closed.
static_assert(!split_ro_verify_stage_ok(false, true, false, true, true, true));
static_assert(!split_ro_verify_stage_ok(false, false, true, true, true, true));

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const char* what, int line) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "split_ro_verify_test:%d: FAILED: %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

void set_env_var(const char* key, const char* value) {
#if defined(_WIN32)
    _putenv_s(key, value ? value : "");
#else
    if (value) {
        setenv(key, value, 1);
    } else {
        unsetenv(key);
    }
#endif
}

struct ScopedEnv {
    const char* key;
    bool had_old = false;
    std::string old_val;

    explicit ScopedEnv(const char* k) : key(k) {
        if (const char* cur = std::getenv(k); cur != nullptr) {
            had_old = true;
            old_val = cur;
        }
    }

    ~ScopedEnv() {
        split_ro_verify_override(-1);
        set_env_var(key, had_old ? old_val.c_str() : nullptr);
    }
};

void test_env_parser() {
    CHECK(!parse_split_ro_verify_env(nullptr));
    CHECK(!parse_split_ro_verify_env(""));
    CHECK(!parse_split_ro_verify_env("0"));
    CHECK(parse_split_ro_verify_env("1"));
    CHECK(!parse_split_ro_verify_env("2"));
    CHECK(!parse_split_ro_verify_env("-1"));
    CHECK(!parse_split_ro_verify_env("10"));
    CHECK(!parse_split_ro_verify_env("11"));
    CHECK(!parse_split_ro_verify_env("1 "));
    CHECK(!parse_split_ro_verify_env(" 1"));
    CHECK(!parse_split_ro_verify_env("true"));
    CHECK(!parse_split_ro_verify_env("on"));
    CHECK(!parse_split_ro_verify_env("yes"));
}

void test_env_and_override() {
    constexpr const char* kEnv = "STRATA_POLY_SPLIT_RO_VERIFY";
    ScopedEnv guard(kEnv);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const bool expected_env = parse_split_ro_verify_env(std::getenv(kEnv));
#else
    const bool expected_env = false;
#endif

    split_ro_verify_override(-1);
    CHECK(split_ro_verify_enabled() == expected_env);

    // Env decision is cached once per process; mutating the env after latch must not flip it.
    set_env_var(kEnv, expected_env ? "0" : "1");
    CHECK(split_ro_verify_enabled() == expected_env);

    // Override 0 forces OFF regardless of env/backend.
    split_ro_verify_override(0);
    CHECK(!split_ro_verify_enabled());

    // Override 1 forces ON regardless of env/backend.
    split_ro_verify_override(1);
    CHECK(split_ro_verify_enabled());

    // Override -1 restores cached env-driven behavior (false on Metal/SYCL).
    split_ro_verify_override(-1);
    CHECK(split_ro_verify_enabled() == expected_env);

    // Out-of-range override values normalize to -1 (env).
    split_ro_verify_override(1);
    CHECK(split_ro_verify_enabled());
    split_ro_verify_override(2);
    CHECK(split_ro_verify_enabled() == expected_env);

    split_ro_verify_override(0);
    CHECK(!split_ro_verify_enabled());
    split_ro_verify_override(-99);
    CHECK(split_ro_verify_enabled() == expected_env);

    split_ro_verify_override(-1);
}

void test_stage_predicate() {
    // Unsplit single-card path: purely stage_ro_active.
    CHECK(!split_ro_verify_stage_ok(false, false, false, false, false, false));
    CHECK(split_ro_verify_stage_ok(false, false, false, false, true, false));
    CHECK(split_ro_verify_stage_ok(false, false, false, true, true, false));
    CHECK(!split_ro_verify_stage_ok(false, false, false, true, false, true));

    // Malformed non-split with next/pass: fail-closed.
    CHECK(!split_ro_verify_stage_ok(false, true, false, true, true, true));
    CHECK(!split_ro_verify_stage_ok(false, false, true, true, true, true));
    CHECK(!split_ro_verify_stage_ok(false, true, true, true, true, true));

    // Split Stage 0 (has_next=true, has_pass=false), middle stage (both), final stage (has_pass=true).
    const bool topologies[3][2] = {{true, false}, {true, true}, {false, true}};
    for (const auto& topo : topologies) {
        const bool has_next = topo[0];
        const bool has_pass = topo[1];
        // Flag OFF -> always false.
        CHECK(!split_ro_verify_stage_ok(true, has_next, has_pass, false, true, true));
        // Flag ON, stage ready, downstream ready -> true.
        CHECK(split_ro_verify_stage_ok(true, has_next, has_pass, true, true, true));
        // Stage not ready -> false.
        CHECK(!split_ro_verify_stage_ok(true, has_next, has_pass, true, false, true));
        // Downstream not ready -> false.
        CHECK(!split_ro_verify_stage_ok(true, has_next, has_pass, true, true, false));
    }
}

void test_pipeline_coordination() {
    // Empty / null inputs are fail-closed.
    CHECK(!split_ro_verify_pipeline_ready(true, nullptr, 0));
    CHECK(!split_ro_verify_pipeline_ready(true, nullptr, 2));

    // 1. All stages GDN + RO -> true when opt-in ON, false when OFF.
    const SplitRoStageState all_gdn_ro[2] = {{true, true}, {true, true}};
    CHECK(split_ro_verify_pipeline_ready(true, all_gdn_ro, 2));
    CHECK(!split_ro_verify_pipeline_ready(false, all_gdn_ro, 2));
    CHECK(!split_ro_verify_pipeline_ready(true, all_gdn_ro, 0));

    // 2. One stage GDN + RO + one stage 0-GDN -> true (both stage orders).
    const SplitRoStageState gdn_then_zero[2] = {{true, true}, {false, false}};
    const SplitRoStageState zero_then_gdn[2] = {{false, false}, {true, true}};
    CHECK(split_ro_verify_pipeline_ready(true, gdn_then_zero, 2));
    CHECK(split_ro_verify_pipeline_ready(true, zero_then_gdn, 2));
    CHECK(!split_ro_verify_pipeline_ready(false, gdn_then_zero, 2));
    CHECK(!split_ro_verify_pipeline_ready(false, zero_then_gdn, 2));

    // 3. One stage GDN + RO + one stage GDN without RO -> false (both stage orders).
    const SplitRoStageState missing_s1[2] = {{true, true}, {false, true}};
    const SplitRoStageState missing_s0[2] = {{false, true}, {true, true}};
    CHECK(!split_ro_verify_pipeline_ready(true, missing_s1, 2));
    CHECK(!split_ro_verify_pipeline_ready(true, missing_s0, 2));

    // 4. All stages 0-GDN (pure attention model) -> false.
    const SplitRoStageState pure_attn[2] = {{false, false}, {false, false}};
    CHECK(!split_ro_verify_pipeline_ready(true, pure_attn, 2));

    // 5. 3-stage pipelines.
    const SplitRoStageState three_all_ro[3] = {{true, true}, {true, true}, {true, true}};
    const SplitRoStageState three_with_zero[3] = {{true, true}, {false, false}, {true, true}};
    const SplitRoStageState three_one_missing[3] = {{true, true}, {false, true}, {true, true}};
    CHECK(split_ro_verify_pipeline_ready(true, three_all_ro, 3));
    CHECK(split_ro_verify_pipeline_ready(true, three_with_zero, 3));
    CHECK(!split_ro_verify_pipeline_ready(true, three_one_missing, 3));

    // 6. Exhaustive zero-split-brain invariant across all 2-stage state combinations.
    for (int opt_in = 0; opt_in <= 1; ++opt_in) {
        for (int s0_ro = 0; s0_ro <= 1; ++s0_ro) {
            for (int s0_rec = 0; s0_rec <= 1; ++s0_rec) {
                for (int s1_ro = 0; s1_ro <= 1; ++s1_ro) {
                    for (int s1_rec = 0; s1_rec <= 1; ++s1_rec) {
                        const SplitRoStageState pipe[2] = {
                            {s0_ro != 0, s0_rec != 0},
                            {s1_ro != 0, s1_rec != 0},
                        };
                        const bool split_ro_ok = split_ro_verify_pipeline_ready(opt_in != 0, pipe, 2);
                        const bool s0_ready = pipe[0].ro_active || (split_ro_ok && !pipe[0].has_recurrent);
                        const bool s1_ready = pipe[1].ro_active || (split_ro_ok && !pipe[1].has_recurrent);
                        const bool use_ro_0 = split_ro_verify_stage_ok(
                            true, true, false, opt_in != 0, s0_ready, split_ro_ok);
                        const bool use_ro_1 = split_ro_verify_stage_ok(
                            true, false, true, opt_in != 0, s1_ready, split_ro_ok);
                        // Both stages must strictly agree on RO-GDN vs snapshot replay.
                        CHECK(use_ro_0 == use_ro_1);
                        CHECK(use_ro_0 == split_ro_ok);
                    }
                }
            }
        }
    }
}

}  // namespace

int main() {
    test_env_parser();
    test_env_and_override();
    test_stage_predicate();
    test_pipeline_coordination();
    if (g_failed != 0) {
        std::fprintf(stderr, "split_ro_verify_test: %d/%d checks FAILED\n", g_failed, g_checks);
        return 1;
    }
    std::printf("split_ro_verify_test: %d checks OK\n", g_checks);
    return 0;
}
