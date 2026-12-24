// src/poly/nvfp4_swiglu_fuse_policy_test.cpp - Host-only unit tests for nvfp4_swiglu_fuse_policy.hpp.
// No GPU or model required.
#include "nvfp4_swiglu_fuse_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace strata::poly;

namespace {

constexpr const char* kEnvVar = "STRATA_POLY_NVFP4_SWIGLU_FUSE";

void set_env_var(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

}  // namespace

// Compile-time checks for constexpr parser and eligibility helper.
static_assert(parse_nvfp4_swiglu_fuse_env("1"));
static_assert(parse_nvfp4_swiglu_fuse_env("true"));
static_assert(parse_nvfp4_swiglu_fuse_env("TRUE"));
static_assert(parse_nvfp4_swiglu_fuse_env("on"));
static_assert(parse_nvfp4_swiglu_fuse_env("YES"));
static_assert(!parse_nvfp4_swiglu_fuse_env(nullptr));
static_assert(!parse_nvfp4_swiglu_fuse_env(""));
static_assert(!parse_nvfp4_swiglu_fuse_env("0"));
static_assert(!parse_nvfp4_swiglu_fuse_env("false"));
static_assert(!parse_nvfp4_swiglu_fuse_env(" 1"));
static_assert(!parse_nvfp4_swiglu_fuse_env("1 "));
static_assert(nvfp4_swiglu_fuse_eligible(true, true, 512, 33, false, 0.0f));
static_assert(!nvfp4_swiglu_fuse_eligible(false, true, 512, 33, false, 0.0f));
static_assert(!nvfp4_swiglu_fuse_eligible(true, false, 512, 33, false, 0.0f));
static_assert(!nvfp4_swiglu_fuse_eligible(true, true, 512, 33, true, 0.0f));
static_assert(!nvfp4_swiglu_fuse_eligible(true, true, 512, 33, false, 1.0f));
static_assert(!nvfp4_swiglu_fuse_eligible(true, true, 96, 33, false, 0.0f));
static_assert(!nvfp4_swiglu_fuse_eligible(true, true, 512, 0, false, 0.0f));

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
        check(parse_nvfp4_swiglu_fuse_env(s), s);
    }

    // 2. Strict ASCII case-insensitive parser: rejected values.
    const char* falsy[] = {
        nullptr, "", "0", "false", "FALSE", "False", "off", "OFF", "no", "NO",
        "2", "-1", "01", "10", " 1", "1 ", "\t1", "1\n", " true", "true ",
        "true1", "on1", "yes!", "enable", "enabled", "y", "t"
    };
    for (const char* s : falsy) {
        check(!parse_nvfp4_swiglu_fuse_env(s), s ? s : "<null>");
    }

    // 3. Eligibility predicate: positive cases.
    check(nvfp4_swiglu_fuse_eligible(true, true, 64, 1, false, 0.0f), "n_ff=64 rows=1");
    check(nvfp4_swiglu_fuse_eligible(true, true, 256, 33, false, 0.0f), "n_ff=256 rows=33");
    check(nvfp4_swiglu_fuse_eligible(true, true, 512, 257, false, -0.0f), "n_ff=512 rows=257 situ=-0");
    check(nvfp4_swiglu_fuse_eligible(true, true, 1024, 128, false, -1.5f), "n_ff=1024 situ<0");
    check(nvfp4_swiglu_fuse_eligible(true, true, 2048, 4096, false, 0.0f), "n_ff=2048 rows=4096");

    // 4. Eligibility predicate: negative cases (each condition falsified individually).
    check(!nvfp4_swiglu_fuse_eligible(false, true, 512, 16, false, 0.0f), "disabled");
    check(!nvfp4_swiglu_fuse_eligible(true, false, 512, 16, false, 0.0f), "non-nvfp4 down");
    check(!nvfp4_swiglu_fuse_eligible(true, true, 0, 16, false, 0.0f), "n_ff=0");
    check(!nvfp4_swiglu_fuse_eligible(true, true, -64, 16, false, 0.0f), "n_ff<0");
    check(!nvfp4_swiglu_fuse_eligible(true, true, 32, 16, false, 0.0f), "n_ff=32 not %64");
    check(!nvfp4_swiglu_fuse_eligible(true, true, 96, 16, false, 0.0f), "n_ff=96 not %64");
    check(!nvfp4_swiglu_fuse_eligible(true, true, 513, 16, false, 0.0f), "n_ff=513 not %64");
    check(!nvfp4_swiglu_fuse_eligible(true, true, 512, 0, false, 0.0f), "rows=0");
    check(!nvfp4_swiglu_fuse_eligible(true, true, 512, -5, false, 0.0f), "rows<0");
    check(!nvfp4_swiglu_fuse_eligible(true, true, 512, 16, true, 0.0f), "gelu active");
    check(!nvfp4_swiglu_fuse_eligible(true, true, 512, 16, false, 0.001f), "situ_beta>0 small");
    check(!nvfp4_swiglu_fuse_eligible(true, true, 512, 16, false, 1.0f), "situ_beta=1");
    check(!nvfp4_swiglu_fuse_eligible(true, true, 512, 16, false, std::numeric_limits<float>::infinity()), "situ_beta=+inf");
    check(!nvfp4_swiglu_fuse_eligible(true, true, 512, 16, false, std::numeric_limits<float>::quiet_NaN()), "situ_beta=NaN");

    // 5. Backend guard & process-cached env lookup.
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(GGML_USE_HIP) || defined(__HIPCC__)
    set_env_var(kEnvVar, "1");
    check(!nvfp4_swiglu_fuse_enabled(), "must be false on Metal/SYCL/HIP even with env=1");
#else
    const bool expected = parse_nvfp4_swiglu_fuse_env(std::getenv(kEnvVar));
    const bool first = nvfp4_swiglu_fuse_enabled();
    check(first == expected, "enabled() matches initial STRATA_POLY_NVFP4_SWIGLU_FUSE env");
    set_env_var(kEnvVar, expected ? "0" : "1");
    const bool second = nvfp4_swiglu_fuse_enabled();
    check(second == first, "enabled() is process-cached across subsequent env mutations");
#endif

    std::printf("poly_nvfp4_swiglu_fuse_policy_test: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
