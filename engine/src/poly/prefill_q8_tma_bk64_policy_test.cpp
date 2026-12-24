// src/poly/prefill_q8_tma_bk64_policy_test.cpp - Host-only unit tests for STRATA_POLY_Q8_TMA_BK64 env parsing.
// No GPU or model required.
#include "prefill_q8_gemm.hpp"

#include <cstdio>
#include <cstdlib>

namespace q8 = strata::poly::prefill_q8;

static_assert(q8::parse_q8_tma_bk64_env("1"));
static_assert(q8::parse_q8_tma_bk64_env("true"));
static_assert(q8::parse_q8_tma_bk64_env("TRUE"));
static_assert(q8::parse_q8_tma_bk64_env("on"));
static_assert(q8::parse_q8_tma_bk64_env("ON"));
static_assert(q8::parse_q8_tma_bk64_env("yes"));
static_assert(q8::parse_q8_tma_bk64_env("YES"));
static_assert(!q8::parse_q8_tma_bk64_env(nullptr));
static_assert(!q8::parse_q8_tma_bk64_env(""));
static_assert(!q8::parse_q8_tma_bk64_env("0"));
static_assert(!q8::parse_q8_tma_bk64_env("false"));
static_assert(!q8::parse_q8_tma_bk64_env("off"));
static_assert(!q8::parse_q8_tma_bk64_env("no"));
static_assert(!q8::parse_q8_tma_bk64_env(" 1"));
static_assert(!q8::parse_q8_tma_bk64_env("1 "));

int main() {
    int bad = 0;
    const auto check = [&](bool ok, const char* why) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", why);
            ++bad;
        }
    };

    // 1. Strict ASCII case-insensitive parser: accepted values.
    const char* truthy[] = {"1", "true", "TRUE", "True", "tRuE", "on", "ON", "On", "oN", "yes", "YES", "Yes", "yEs"};
    for (const char* s : truthy) {
        check(q8::parse_q8_tma_bk64_env(s), s);
    }

    // 2. Strict ASCII case-insensitive parser: rejected values.
    const char* falsy[] = {
        nullptr, "", "0", "false", "FALSE", "False", "off", "OFF", "no", "NO",
        "2", "-1", "01", "10", " 1", "1 ", "\t1", "1\n", " true", "true ",
        "true1", "on1", "yes!", "enable", "enabled", "y", "t"
    };
    for (const char* s : falsy) {
        check(!q8::parse_q8_tma_bk64_env(s), s ? s : "<null>");
    }

#if defined(STRATA_POLY_TEST_NON_CUDA_STUB)
    q8::q8_tma_bk64_override(-1);
    check(!q8::q8_tma_bk64_enabled(), "non-CUDA stub must be false when unset");
    q8::q8_tma_bk64_override(1);
    check(!q8::q8_tma_bk64_enabled(), "non-CUDA stub must stay false even with override(1)");
    q8::q8_tma_bk64_override(0);
    check(!q8::q8_tma_bk64_enabled(), "non-CUDA stub must stay false with override(0)");
    q8::q8_tma_bk64_override(-1);
#endif

    std::printf("poly_q8_tma_bk64_policy_test: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
