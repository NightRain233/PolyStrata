// src/poly/split_step_graph_test.cpp - CPU-only unit tests for split_step_graph.hpp.
#include "split_step_graph.hpp"

#include <cstdio>
#include <cstdlib>

using strata::poly::parse_split_whole_step_env;
using strata::poly::split_stage_whole_step_eligible;
using strata::poly::split_step_picks_propagate;
using strata::poly::split_step_zero_copy_pass;
using strata::poly::split_whole_step_backend_supported;
using strata::poly::split_whole_step_enabled;
using strata::poly::split_whole_step_override;

namespace {

int failures = 0;

void check(bool ok, const char* what, int line) {
    if (ok) return;
    std::fprintf(stderr, "split_step_graph_test:%d: FAILED: %s\n", line, what);
    ++failures;
}
#define CHECK(x) check((x), #x, __LINE__)

void test_backend_support() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    CHECK(!split_whole_step_backend_supported());
#else
    CHECK(split_whole_step_backend_supported());
#endif
}

void test_env_parsing() {
    CHECK(!parse_split_whole_step_env(nullptr));
    CHECK(!parse_split_whole_step_env(""));
    CHECK(!parse_split_whole_step_env("0"));
    CHECK(parse_split_whole_step_env("1"));
    CHECK(!parse_split_whole_step_env("true"));
    CHECK(!parse_split_whole_step_env("TRUE"));
    CHECK(!parse_split_whole_step_env("on"));
    CHECK(!parse_split_whole_step_env("yes"));
    CHECK(!parse_split_whole_step_env("2"));
    CHECK(!parse_split_whole_step_env("10"));
    CHECK(!parse_split_whole_step_env(" 1"));
    CHECK(!parse_split_whole_step_env("1 "));
    CHECK(!parse_split_whole_step_env("-1"));
}

void test_override_semantics() {
    constexpr const char* kEnvVar = "STRATA_POLY_SPLIT_WHOLE_STEP";
    split_whole_step_override(-1);
    const char* raw_env = std::getenv(kEnvVar);
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    const bool expected_env = false;
    (void) raw_env;
#else
    const bool expected_env = parse_split_whole_step_env(raw_env);
    if (raw_env == nullptr) {
        CHECK(!split_whole_step_enabled());
    }
#endif
    CHECK(split_whole_step_enabled() == expected_env);

    split_whole_step_override(1);
    CHECK(split_whole_step_enabled());

    split_whole_step_override(0);
    CHECK(!split_whole_step_enabled());

    split_whole_step_override(1);
    CHECK(split_whole_step_enabled());

    split_whole_step_override(-1);
    CHECK(split_whole_step_enabled() == expected_env);
}

void test_step_picks_propagate() {
    const bool supported = split_whole_step_backend_supported();
    CHECK(!split_step_picks_propagate(false, false));
    CHECK(!split_step_picks_propagate(false, true));
    CHECK(!split_step_picks_propagate(true, false));
    CHECK(split_step_picks_propagate(true, true) == supported);
}

void test_stage_whole_step_eligible() {
    const bool supported = split_whole_step_backend_supported();
    for (int replay = 0; replay <= 1; ++replay) {
        for (int card = 0; card <= 1; ++card) {
            for (int bh = 0; bh <= 1; ++bh) {
                for (int has_next = 0; has_next <= 1; ++has_next) {
                    for (int enabled = 0; enabled <= 1; ++enabled) {
                        const bool got = split_stage_whole_step_eligible(
                            replay != 0, card != 0, bh != 0, has_next != 0, enabled != 0);
                        const bool base = (replay != 0) && (card != 0) && (bh != 0);
                        const bool want = has_next ? (base && supported && enabled != 0) : base;
                        CHECK(got == want);
                    }
                }
            }
        }
    }
}

void test_zero_copy_pass() {
    const bool supported = split_whole_step_backend_supported();
    CHECK(!split_step_zero_copy_pass(false, false));
    CHECK(!split_step_zero_copy_pass(false, true));
    CHECK(!split_step_zero_copy_pass(true, false));
    CHECK(split_step_zero_copy_pass(true, true) == supported);
}

}  // namespace

int main() {
    test_backend_support();
    test_env_parsing();
    test_override_semantics();
    test_step_picks_propagate();
    test_stage_whole_step_eligible();
    test_zero_copy_pass();
    if (failures != 0) {
        std::fprintf(stderr, "poly_split_step_graph_test: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("poly_split_step_graph_test: ok");
    return 0;
}
