// src/poly/bell_obs_test.cpp - host-only unit tests for doorbell query stride and decode-only stats deltas.
#include "bell_obs.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {

int failed = 0;
#define CHECK(x)                                                              \
    do {                                                                      \
        if (!(x)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); \
            ++failed;                                                         \
        }                                                                     \
    } while (0)

bool approx(double a, double b, double eps = 1e-6) {
    return std::fabs(a - b) <= eps;
}

struct FakeStats {
    int64_t tokens = 0;
    int64_t gpu_experts = 0;
    int64_t cpu_experts = 0;
    int64_t swapped_experts = 0;
    double cpu_ms = 0.0;
    double route_wait_ms = 0.0;
};

static_assert(strata::poly::kBellEventQueryStride == 64u);
static_assert(strata::poly::kBellWatchdogStride == 4096u);
static_assert(strata::poly::kBellPostRingSpin == 1u);
static_assert(strata::poly::bell_query_due(0u));
static_assert(!strata::poly::bell_query_due(1u));
static_assert(!strata::poly::bell_query_due(63u));
static_assert(strata::poly::bell_query_due(64u));
static_assert(!strata::poly::bell_query_due(65u));
static_assert(strata::poly::bell_query_due(4096u));
static_assert(strata::poly::bell_watchdog_due(0u));
static_assert(!strata::poly::bell_watchdog_due(1u));
static_assert(!strata::poly::bell_watchdog_due(64u));
static_assert(strata::poly::bell_watchdog_due(4096u));

static_assert(strata::poly::kBellBackoffMidThreshold == 256u);
static_assert(strata::poly::kBellBackoffMidStride == 256u);
static_assert(strata::poly::kBellBackoffMaxThreshold == 4096u);
static_assert(strata::poly::kBellBackoffMaxStride == 1024u);
static_assert(strata::poly::bell_query_due_backoff(0u));
static_assert(!strata::poly::bell_query_due_backoff(1u));
static_assert(!strata::poly::bell_query_due_backoff(63u));
static_assert(strata::poly::bell_query_due_backoff(64u));
static_assert(strata::poly::bell_query_due_backoff(128u));
static_assert(strata::poly::bell_query_due_backoff(192u));
static_assert(strata::poly::bell_query_due_backoff(256u));
static_assert(!strata::poly::bell_query_due_backoff(257u));
static_assert(!strata::poly::bell_query_due_backoff(320u));
static_assert(!strata::poly::bell_query_due_backoff(511u));
static_assert(strata::poly::bell_query_due_backoff(512u));
static_assert(strata::poly::bell_query_due_backoff(768u));
static_assert(strata::poly::bell_query_due_backoff(4096u));
static_assert(!strata::poly::bell_query_due_backoff(4097u));
static_assert(!strata::poly::bell_query_due_backoff(4352u));
static_assert(!strata::poly::bell_query_due_backoff(5119u));
static_assert(strata::poly::bell_query_due_backoff(5120u));
static_assert(strata::poly::bell_query_due_backoff(6144u));
static_assert(!strata::poly::bell_query_due_backoff(std::numeric_limits<unsigned>::max()));
static_assert(strata::poly::bell_query_due_backoff(std::numeric_limits<unsigned>::max() + 1u));

static_assert(!strata::poly::parse_bell_spin_backoff_env(nullptr));
static_assert(!strata::poly::parse_bell_spin_backoff_env(""));
static_assert(!strata::poly::parse_bell_spin_backoff_env("0"));
static_assert(!strata::poly::parse_bell_spin_backoff_env("false"));
static_assert(!strata::poly::parse_bell_spin_backoff_env("off"));
static_assert(!strata::poly::parse_bell_spin_backoff_env("no"));
static_assert(strata::poly::parse_bell_spin_backoff_env("1"));
static_assert(strata::poly::parse_bell_spin_backoff_env("true"));
static_assert(strata::poly::parse_bell_spin_backoff_env("TRUE"));
static_assert(strata::poly::parse_bell_spin_backoff_env("yes"));
static_assert(strata::poly::parse_bell_spin_backoff_env("YES"));
static_assert(strata::poly::parse_bell_spin_backoff_env("on"));
static_assert(strata::poly::parse_bell_spin_backoff_env("ON"));

void set_test_env(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

void test_bell_query_stride() {
    using strata::poly::bell_query_due;
    using strata::poly::bell_watchdog_due;
    using strata::poly::kBellEventQueryStride;
    using strata::poly::kBellPostRingSpin;
    using strata::poly::kBellWatchdogStride;

    CHECK(bell_query_due(0u));
    for (unsigned s = 1u; s < kBellEventQueryStride; ++s) {
        CHECK(!bell_query_due(s));
    }
    CHECK(bell_query_due(kBellEventQueryStride));

    // Post-ring spin resets to 1 so handling a mid-step layer ring skips an immediate redundant query.
    CHECK(!bell_query_due(kBellPostRingSpin));
    CHECK(!bell_watchdog_due(kBellPostRingSpin));

    // Watchdog aligns with the query stride across multiple watchdog periods.
    unsigned queries_in_watchdog_window = 0;
    for (unsigned s = 0u; s < kBellWatchdogStride; ++s) {
        if (bell_query_due(s)) ++queries_in_watchdog_window;
        if (s == 0u) CHECK(bell_watchdog_due(s));
        else CHECK(!bell_watchdog_due(s));
    }
    CHECK(queries_in_watchdog_window == kBellWatchdogStride / kBellEventQueryStride);
    CHECK(bell_watchdog_due(kBellWatchdogStride));
    CHECK(bell_query_due(kBellWatchdogStride));

    // Unsigned 32-bit wraparound preserves stride cleanly.
    CHECK(!bell_query_due(std::numeric_limits<unsigned>::max()));
    CHECK(bell_query_due(std::numeric_limits<unsigned>::max() + 1u));
}

void test_bell_query_backoff_and_env() {
    using strata::poly::bell_query_due;
    using strata::poly::bell_query_due_backoff;
    using strata::poly::bell_spin_backoff_enabled;
    using strata::poly::bell_watchdog_due;
    using strata::poly::kBellBackoffMaxStride;
    using strata::poly::kBellBackoffMaxThreshold;
    using strata::poly::kBellBackoffMidStride;
    using strata::poly::kBellBackoffMidThreshold;
    using strata::poly::kBellEventQueryStride;
    using strata::poly::kBellPostRingSpin;
    using strata::poly::kBellWatchdogStride;
    using strata::poly::parse_bell_spin_backoff_env;

    // Band 1: spins <= 256 -> immediate spin 0 plus fine stride 64 (64, 128, 192, 256).
    CHECK(bell_query_due_backoff(0u));
    CHECK(!bell_query_due_backoff(kBellPostRingSpin));
    for (unsigned s = 1u; s <= kBellBackoffMidThreshold; ++s) {
        const bool expected = (s % kBellEventQueryStride) == 0u;
        CHECK(bell_query_due_backoff(s) == expected);
    }

    // Band 2: 256 < spins <= 4096 -> stride 256 (257..511 false; 512, 768, ..., 4096 true).
    for (unsigned s = kBellBackoffMidThreshold + 1u; s <= kBellBackoffMaxThreshold; ++s) {
        const bool expected = (s % kBellBackoffMidStride) == 0u;
        CHECK(bell_query_due_backoff(s) == expected);
    }

    // Band 3: spins > 4096 -> stride 1024 (4097..5119 false; 5120, 6144, ... true).
    for (unsigned s = kBellBackoffMaxThreshold + 1u; s < 65536u; ++s) {
        const bool expected = (s % kBellBackoffMaxStride) == 0u;
        CHECK(bell_query_due_backoff(s) == expected);
    }

    // Query-count reduction across [0, 65535] (65,536 idle spins) vs fixed stride 64:
    //   fixed:   65536 / 64 = 1024 queries
    //   backoff: 1 (spin 0) + 4 (64..256) + 15 (512..4096) + 59 (5120..64512) = 79 queries (~12.96x fewer)
    // Including spin 65536 adds +1 (60 in the >4096 band, 80 total vs 1025 fixed).
    unsigned fixed_count = 0u;
    unsigned backoff_count = 0u;
    for (unsigned s = 0u; s < 65536u; ++s) {
        if (bell_query_due(s)) ++fixed_count;
        if (bell_query_due_backoff(s)) ++backoff_count;
        if (bell_watchdog_due(s)) {
            CHECK(bell_query_due_backoff(s));
        }
    }
    CHECK(fixed_count == 1024u);
    CHECK(backoff_count == 1u + 4u + 15u + 59u);
    CHECK(backoff_count == 79u);
    CHECK(bell_query_due_backoff(65536u));
    CHECK(bell_watchdog_due(kBellWatchdogStride));
    CHECK(bell_query_due_backoff(kBellWatchdogStride));

    // Unsigned wrap-around safety.
    CHECK(!bell_query_due_backoff(std::numeric_limits<unsigned>::max()));
    CHECK(bell_query_due_backoff(std::numeric_limits<unsigned>::max() + 1u));

    // Strict ASCII case-insensitive env parser: truthy values.
    const char* truthy[] = {"1", "true", "TRUE", "True", "tRuE", "yes", "YES", "Yes", "yEs", "on", "ON", "On", "oN"};
    for (const char* s : truthy) {
        CHECK(parse_bell_spin_backoff_env(s));
    }

    // Strict ASCII case-insensitive env parser: default-OFF / falsy / invalid values.
    const char* falsy[] = {
        nullptr, "", "0", "false", "FALSE", "False", "off", "OFF", "Off", "no", "NO",
        "2", "-1", "01", "10", " 1", "1 ", "\t1", "1\n", " true", "true ",
        "true1", "on1", "yes!", "enable", "enabled", "y", "t"
    };
    for (const char* s : falsy) {
        CHECK(!parse_bell_spin_backoff_env(s));
    }

    // Process-cached env getter matches initial environment and ignores subsequent mutations.
    constexpr const char* kEnvVar = "STRATA_POLY_BELL_SPIN_BACKOFF";
    const bool expected_env = parse_bell_spin_backoff_env(std::getenv(kEnvVar));
    const bool first = bell_spin_backoff_enabled();
    CHECK(first == expected_env);
    set_test_env(kEnvVar, expected_env ? "0" : "1");
    CHECK(bell_spin_backoff_enabled() == first);
}

void test_decode_stats_normal_and_prefill_dilution_immunity() {
    // Simulate a 64K prefill followed by 128 generated tokens (127 decode-generated tokens, 0 drafts).
    FakeStats pre;
    pre.tokens = 65536;
    pre.gpu_experts = 900000;
    pre.cpu_experts = 100000;
    pre.swapped_experts = 500;
    pre.cpu_ms = 12000.0;
    pre.route_wait_ms = 400.0;

    FakeStats post = pre;
    post.tokens += 127;
    post.gpu_experts += 32000;
    post.cpu_experts += 8000;
    post.swapped_experts += 254;
    post.cpu_ms += 952.5;
    post.route_wait_ms += 25.4;

    const auto d = strata::poly::compute_decode_stats_delta(pre, post, /*produced=*/128, /*guessed_right=*/0);
    CHECK(d.gpu_experts == 32000);
    CHECK(d.cpu_experts == 8000);
    CHECK(d.total_experts == 40000);
    CHECK(d.swapped_experts == 254);
    CHECK(d.gen_tokens == 127);
    CHECK(d.decode_steps == 127);
    CHECK(approx(d.vram_hit_pct, 80.0));
    CHECK(approx(d.cpu_ms, 952.5));
    CHECK(approx(d.route_wait_ms, 25.4));
    // Immune to 65536 prefill tokens: 952.5 / 127 == 7.50 ms/gen-token (vs 12952.5 / 65663 == 0.197 ms/tok).
    CHECK(approx(d.cpu_ms_per_gen_token, 7.5));
    CHECK(approx(d.route_wait_ms_per_gen_token, 0.2));
    CHECK(approx(d.swaps_per_step, 2.0));
    CHECK(strata::poly::should_print_decode_only(128, d.gpu_experts, d.cpu_experts));
}

void test_decode_stats_speculative_steps_denominator() {
    FakeStats pre;
    FakeStats post;
    post.gpu_experts = 8500;
    post.cpu_experts = 1500;
    post.swapped_experts = 94;
    post.cpu_ms = 635.0;
    post.route_wait_ms = 12.7;

    // 128 produced tokens (127 decode-generated), 80 accepted drafts -> 47 decode steps.
    const auto inferred = strata::poly::compute_decode_stats_delta(pre, post, /*produced=*/128, /*guessed_right=*/80);
    CHECK(inferred.gen_tokens == 127);
    CHECK(inferred.decode_steps == 47);
    CHECK(approx(inferred.vram_hit_pct, 85.0));
    CHECK(approx(inferred.cpu_ms_per_gen_token, 5.0));
    CHECK(approx(inferred.route_wait_ms_per_gen_token, 0.1));
    CHECK(approx(inferred.swaps_per_step, 2.0));

    // Mid-verify termination on an accepted draft: 8 produced, 6 guessed_right, 2 actual forward steps.
    FakeStats post2;
    post2.swapped_experts = 10;
    const auto exact = strata::poly::compute_decode_stats_delta(pre, post2, /*produced=*/8, /*guessed_right=*/6,
                                                                /*actual_steps=*/2);
    CHECK(exact.decode_steps == 2);
    CHECK(approx(exact.swaps_per_step, 5.0));

    // All 4 drafts accepted in a single step hitting max_new=5 -> inferred clamps (4 - 4) to 1 step.
    const auto clamp_step = strata::poly::compute_decode_stats_delta(pre, post2, /*produced=*/5, /*guessed_right=*/4);
    CHECK(clamp_step.decode_steps == 1);
    CHECK(approx(clamp_step.swaps_per_step, 10.0));

    // Negative guessed_right must not inflate decode_steps above gen_tokens.
    const auto neg_guess = strata::poly::compute_decode_stats_delta(pre, post2, /*produced=*/11, /*guessed_right=*/-3);
    CHECK(neg_guess.decode_steps == 10);
    CHECK(approx(neg_guess.swaps_per_step, 1.0));
}

void test_decode_stats_zero_and_one_produced() {
    FakeStats pre;
    pre.tokens = 4096;
    pre.gpu_experts = 10000;
    pre.cpu_experts = 2000;
    pre.swapped_experts = 12;
    pre.cpu_ms = 500.0;
    pre.route_wait_ms = 20.0;
    const FakeStats post = pre;

    // produced == 0 (e.g. --max-new 0)
    const auto d0 = strata::poly::compute_decode_stats_delta(pre, post, /*produced=*/0, /*guessed_right=*/0);
    CHECK(d0.gpu_experts == 0 && d0.cpu_experts == 0 && d0.total_experts == 0);
    CHECK(d0.swapped_experts == 0 && d0.gen_tokens == 0 && d0.decode_steps == 0);
    CHECK(d0.vram_hit_pct == 0.0 && d0.cpu_ms == 0.0 && d0.route_wait_ms == 0.0);
    CHECK(d0.cpu_ms_per_gen_token == 0.0 && d0.route_wait_ms_per_gen_token == 0.0 && d0.swaps_per_step == 0.0);
    CHECK(!strata::poly::should_print_decode_only(0, d0.gpu_experts, d0.cpu_experts));

    // produced == 1 (first token sampled directly from prefill logits, 0 decode forward steps)
    const auto d1 = strata::poly::compute_decode_stats_delta(pre, post, /*produced=*/1, /*guessed_right=*/0);
    CHECK(d1.gpu_experts == 0 && d1.cpu_experts == 0 && d1.total_experts == 0);
    CHECK(d1.swapped_experts == 0 && d1.gen_tokens == 0 && d1.decode_steps == 0);
    CHECK(d1.vram_hit_pct == 0.0 && d1.cpu_ms_per_gen_token == 0.0 && d1.route_wait_ms_per_gen_token == 0.0);
    CHECK(d1.swaps_per_step == 0.0);
    CHECK(!strata::poly::should_print_decode_only(1, d1.gpu_experts, d1.cpu_experts));
}

void test_decode_stats_counter_reset_clamp() {
    FakeStats pre;
    pre.gpu_experts = 5000;
    pre.cpu_experts = 1000;
    pre.swapped_experts = 50;
    pre.cpu_ms = 250.0;
    pre.route_wait_ms = 15.0;

    // Simulate stats reset/rollback where post < pre on every counter.
    FakeStats post;
    post.gpu_experts = 100;
    post.cpu_experts = 10;
    post.swapped_experts = 5;
    post.cpu_ms = 1.0;
    post.route_wait_ms = 0.5;

    const auto d = strata::poly::compute_decode_stats_delta(pre, post, /*produced=*/65, /*guessed_right=*/0);
    CHECK(d.gpu_experts == 0);
    CHECK(d.cpu_experts == 0);
    CHECK(d.total_experts == 0);
    CHECK(d.swapped_experts == 0);
    CHECK(d.cpu_ms == 0.0);
    CHECK(d.route_wait_ms == 0.0);
    CHECK(d.vram_hit_pct == 0.0);
    CHECK(d.cpu_ms_per_gen_token == 0.0);
    CHECK(d.route_wait_ms_per_gen_token == 0.0);
    CHECK(d.swaps_per_step == 0.0);
    CHECK(d.gen_tokens == 64);
    CHECK(d.decode_steps == 64);
}

void test_decode_stats_overflow_and_negative_inputs() {
    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
    constexpr int64_t kMin = std::numeric_limits<int64_t>::min();

    // should_print_decode_only must not overflow on INT64_MAX + INT64_MAX or INT64_MIN + INT64_MIN,
    // and must stay consistent with clamping negative expert counts to 0.
    CHECK(strata::poly::should_print_decode_only(0, kMax, kMax));
    CHECK(strata::poly::should_print_decode_only(1, -10, 5));
    CHECK(strata::poly::should_print_decode_only(1, 5, -10));
    CHECK(!strata::poly::should_print_decode_only(1, -10, -5));
    CHECK(!strata::poly::should_print_decode_only(0, kMin, kMin));
    CHECK(!strata::poly::should_print_decode_only(kMin, 0, 0));

    // Saturating signed subtraction and addition without signed overflow UB.
    FakeStats pre;
    pre.gpu_experts = kMin;
    pre.cpu_experts = -5;
    pre.swapped_experts = kMin;

    FakeStats post;
    post.gpu_experts = kMax;
    post.cpu_experts = kMax;
    post.swapped_experts = kMax;

    const auto d = strata::poly::compute_decode_stats_delta(pre, post, /*produced=*/kMax, /*guessed_right=*/kMin);
    CHECK(d.gpu_experts == kMax);
    CHECK(d.cpu_experts == kMax);
    CHECK(d.total_experts == kMax);
    CHECK(d.swapped_experts == kMax);
    CHECK(d.gen_tokens == kMax - 1);
    CHECK(d.decode_steps == kMax - 1);
    CHECK(std::isfinite(d.vram_hit_pct) && approx(d.vram_hit_pct, 50.0, 1e-4));
    CHECK(std::isfinite(d.swaps_per_step) && approx(d.swaps_per_step, 1.0, 1e-6));

    // Direct negative inputs and extreme guessed_right clamp cleanly in compute_decode_stats_rates.
    strata::poly::DecodeStatsDelta raw;
    raw.gpu_experts = -100;
    raw.cpu_experts = -200;
    raw.swapped_experts = -50;
    raw.cpu_ms = -12.5;
    raw.route_wait_ms = -3.0;
    strata::poly::compute_decode_stats_rates(raw, /*produced=*/16, /*guessed_right=*/kMax);
    CHECK(raw.gpu_experts == 0 && raw.cpu_experts == 0 && raw.total_experts == 0);
    CHECK(raw.swapped_experts == 0);
    CHECK(raw.cpu_ms == 0.0 && raw.route_wait_ms == 0.0);
    CHECK(raw.gen_tokens == 15 && raw.decode_steps == 1);
    CHECK(raw.vram_hit_pct == 0.0 && raw.cpu_ms_per_gen_token == 0.0 && raw.route_wait_ms_per_gen_token == 0.0);
    CHECK(raw.swaps_per_step == 0.0);

    // Negative produced clamps gen_tokens and decode_steps to 0 without underflow.
    strata::poly::DecodeStatsDelta neg_prod;
    neg_prod.gpu_experts = 10;
    strata::poly::compute_decode_stats_rates(neg_prod, /*produced=*/kMin, /*guessed_right=*/0);
    CHECK(neg_prod.gen_tokens == 0 && neg_prod.decode_steps == 0);
    CHECK(neg_prod.cpu_ms_per_gen_token == 0.0 && neg_prod.swaps_per_step == 0.0);
}

void test_decode_stats_non_finite_doubles() {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double dmax = std::numeric_limits<double>::max();

    // +inf / NaN in post must clamp to 0.0 (not propagate +inf or NaN into rates).
    {
        FakeStats pre;
        pre.cpu_ms = 10.0;
        pre.route_wait_ms = 2.0;
        FakeStats post;
        post.cpu_ms = inf;
        post.route_wait_ms = nan;
        const auto d = strata::poly::compute_decode_stats_delta(pre, post, /*produced=*/33, /*guessed_right=*/0);
        CHECK(std::isfinite(d.cpu_ms) && d.cpu_ms == 0.0);
        CHECK(std::isfinite(d.route_wait_ms) && d.route_wait_ms == 0.0);
        CHECK(std::isfinite(d.cpu_ms_per_gen_token) && d.cpu_ms_per_gen_token == 0.0);
        CHECK(std::isfinite(d.route_wait_ms_per_gen_token) && d.route_wait_ms_per_gen_token == 0.0);
    }

    // -inf / NaN in pre and finite-overflowing difference (+DBL_MAX - (-DBL_MAX) -> +inf) must clamp to 0.0.
    {
        FakeStats pre;
        pre.cpu_ms = -inf;
        pre.route_wait_ms = -dmax;
        FakeStats post;
        post.cpu_ms = 5.0;
        post.route_wait_ms = dmax;
        const auto d = strata::poly::compute_decode_stats_delta(pre, post, /*produced=*/33, /*guessed_right=*/0);
        CHECK(std::isfinite(d.cpu_ms) && d.cpu_ms == 0.0);
        CHECK(std::isfinite(d.route_wait_ms) && d.route_wait_ms == 0.0);
        CHECK(std::isfinite(d.cpu_ms_per_gen_token) && d.cpu_ms_per_gen_token == 0.0);
        CHECK(std::isfinite(d.route_wait_ms_per_gen_token) && d.route_wait_ms_per_gen_token == 0.0);
    }

    // Direct non-finite inputs into compute_decode_stats_rates must also clamp to 0.0.
    {
        strata::poly::DecodeStatsDelta raw;
        raw.cpu_ms = inf;
        raw.route_wait_ms = nan;
        strata::poly::compute_decode_stats_rates(raw, /*produced=*/17, /*guessed_right=*/0);
        CHECK(std::isfinite(raw.cpu_ms) && raw.cpu_ms == 0.0);
        CHECK(std::isfinite(raw.route_wait_ms) && raw.route_wait_ms == 0.0);
        CHECK(std::isfinite(raw.cpu_ms_per_gen_token) && raw.cpu_ms_per_gen_token == 0.0);
        CHECK(std::isfinite(raw.route_wait_ms_per_gen_token) && raw.route_wait_ms_per_gen_token == 0.0);
    }
}

}  // namespace

int main() {
    test_bell_query_stride();
    test_bell_query_backoff_and_env();
    test_decode_stats_normal_and_prefill_dilution_immunity();
    test_decode_stats_speculative_steps_denominator();
    test_decode_stats_zero_and_one_produced();
    test_decode_stats_counter_reset_clamp();
    test_decode_stats_overflow_and_negative_inputs();
    test_decode_stats_non_finite_doubles();

    if (failed) {
        std::fprintf(stderr, "poly_bell_obs_test: %d checks failed\n", failed);
        return 1;
    }
    std::printf("poly_bell_obs_test: OK\n");
    return 0;
}
