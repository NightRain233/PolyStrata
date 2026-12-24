// Host-only unit tests for STRATA_POLY_HC_FP8_GR_OPT policy (no GPU or model required).
#include "hc_fp8_gr_opt_policy.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

int g_failed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failed;
    }
}

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

constexpr bool kPlatformAllowsEnv =
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
    true;
#else
    false;
#endif

}  // namespace

int main(int argc, char** argv) {
    using namespace strata::poly;

    // 1. Strict ASCII case-insensitive parser tests.
    const char* truthy[] = {"1", "true", "TRUE", "True", "tRuE", "on", "ON", "On", "oN", "yes", "YES", "Yes", "yEs"};
    for (const char* s : truthy) {
        check(parse_hc_fp8_gr_opt_env(s), "truthy value should parse true");
    }

    const char* falsy[] = {
        nullptr, "",      "0",     "false", "FALSE", "off",   "OFF",   "no",    "NO",
        "2",     "-1",    "01",    "10",    " 1",    "1 ",    " true", "true ", "true1",
        "yes!",  "y",     "Y",     "t",     "T",     "on1",   "enable", "\t1",  "1\n",
    };
    for (const char* s : falsy) {
        check(!parse_hc_fp8_gr_opt_env(s), "non-truthy value should parse false");
    }

    // 2. hc_fp8_can_merge_down_inject eligibility matrix.
    const uint32_t eligible_types[] = {0u, 1u, 8u, 30u};  // F32, F16, Q8_0, BF16
    for (uint32_t dt : eligible_types) {
        for (uint32_t it : eligible_types) {
            check(hc_fp8_can_merge_down_inject(true, true, true, false, true, true, dt, it, 8192),
                  "all eligible (down_type, inject_type) combinations must be accepted");
        }
    }

    check(!hc_fp8_can_merge_down_inject(false, true, true, false, true, true, 8u, 30u, 8192),
          "opt_on=false must disable merge");
    check(!hc_fp8_can_merge_down_inject(true, false, true, false, true, true, 8u, 30u, 8192),
          "hc_fp8_on=false must disable merge");
    check(!hc_fp8_can_merge_down_inject(true, true, false, false, true, true, 8u, 30u, 8192),
          "need_inject=false must disable merge");
    check(!hc_fp8_can_merge_down_inject(true, true, true, true, true, true, 8u, 30u, 8192),
          "has_merged_tensor=true must disable merge");
    check(!hc_fp8_can_merge_down_inject(true, true, true, false, false, true, 8u, 30u, 8192),
          "has_down=false must disable merge");
    check(!hc_fp8_can_merge_down_inject(true, true, true, false, true, false, 8u, 30u, 8192),
          "has_inject=false must disable merge");

    const uint32_t ineligible_types[] = {2u, 6u, 12u, 13u, 14u, 17u, 40u, hc_fp8::kTypeHcFp8, 9999u};
    for (uint32_t bad_t : ineligible_types) {
        check(!hc_fp8_can_merge_down_inject(true, true, true, false, true, true, bad_t, 30u, 8192),
              "ineligible down_type must disable merge");
        check(!hc_fp8_can_merge_down_inject(true, true, true, false, true, true, 8u, bad_t, 8192),
              "ineligible inject_type must disable merge");
    }

    check(hc_fp8_can_merge_down_inject(true, true, true, false, true, true, 8u, 8u, 32), "n_in=32 accepted");
    check(hc_fp8_can_merge_down_inject(true, true, true, false, true, true, 8u, 8u, 96), "n_in=96 accepted");
    const int bad_n_in[] = {0, -32, -8192, 1, 16, 31, 33, 8190};
    for (int n_in : bad_n_in) {
        check(!hc_fp8_can_merge_down_inject(true, true, true, false, true, true, 8u, 8u, n_in),
              "invalid or non-32-aligned n_in must disable merge");
    }

    // 3. Process-cached hc_fp8_gr_opt_enabled() and non-CUDA macro gating.
    const char* kEnv = "STRATA_POLY_HC_FP8_GR_OPT";
    const bool test_on_mode = (argc >= 2 && std::strcmp(argv[1], "--expect-on") == 0);
    if (test_on_mode) {
        set_env_var(kEnv, "TRUE");
        const bool first = hc_fp8_gr_opt_enabled();
        check(first == kPlatformAllowsEnv, "--expect-on must be true on CUDA/host and false on Metal/SYCL/HIP");
        set_env_var(kEnv, "0");
        check(hc_fp8_gr_opt_enabled() == first, "hc_fp8_gr_opt_enabled must remain process-cached after env mutation");
    } else if (!kPlatformAllowsEnv) {
        // On Metal/SYCL/HIP, even setting the env var to "1" before first call must still return false.
        set_env_var(kEnv, "1");
        check(!hc_fp8_gr_opt_enabled(), "Metal/SYCL/HIP build must force hc_fp8_gr_opt_enabled() == false");
    } else {
        // Default OFF + process-cached behavior.
        set_env_var(kEnv, nullptr);
        check(!hc_fp8_gr_opt_enabled(), "default unset env must return false");
        set_env_var(kEnv, "1");
        check(!hc_fp8_gr_opt_enabled(), "cached false must not change after later setenv");
    }

    std::printf("poly_hc_fp8_gr_opt_policy_test: %s\n", g_failed ? "FAIL" : "PASS");
    return g_failed ? 1 : 0;
}
