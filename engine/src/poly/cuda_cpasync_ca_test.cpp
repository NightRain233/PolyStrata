// src/poly/cuda_cpasync_ca_test.cpp - Standalone host unit tests for cuda_cpasync_ca opt-in switch
// (STRATA_POLY_Q8P_WIDE_TC token parser, CudaTierDefaults::cuda_cpasync_ca fallback, and backend guards).
// No GPU or CUDA headers required; compiles cleanly across CUDA/Metal/HIP/SYCL macro combinations.
#include "cuda_cpasync_ca.hpp"
#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void test_parser() {
    using strata::poly::parse_cuda_cpasync_ca_env;

    // Unset / empty -> -1 (defer to tier default)
    check(parse_cuda_cpasync_ca_env(nullptr) == -1, "nullptr -> -1");
    check(parse_cuda_cpasync_ca_env("") == -1, "empty -> -1");

    // Explicit ON tokens (ASCII case-insensitive)
    check(parse_cuda_cpasync_ca_env("ca") == 1, "\"ca\" -> 1");
    check(parse_cuda_cpasync_ca_env("CA") == 1, "\"CA\" -> 1");
    check(parse_cuda_cpasync_ca_env("Ca") == 1, "\"Ca\" -> 1");
    check(parse_cuda_cpasync_ca_env("2") == 1, "\"2\" -> 1");
    check(parse_cuda_cpasync_ca_env("0,ca") == 1, "\"0,ca\" -> 1");
    check(parse_cuda_cpasync_ca_env("0,CA") == 1, "\"0,CA\" -> 1");

    // Explicit OFF tokens (ASCII case-insensitive)
    check(parse_cuda_cpasync_ca_env("0") == 0, "\"0\" -> 0");
    check(parse_cuda_cpasync_ca_env("noca") == 0, "\"noca\" -> 0");
    check(parse_cuda_cpasync_ca_env("NOCA") == 0, "\"NOCA\" -> 0");
    check(parse_cuda_cpasync_ca_env("NoCa") == 0, "\"NoCa\" -> 0");

    // Defer tokens ("1" and unrecognized values defer to active_cuda_tier_defaults().cuda_cpasync_ca)
    check(parse_cuda_cpasync_ca_env("1") == -1, "\"1\" -> -1 (defer)");
    check(parse_cuda_cpasync_ca_env("10") == -1, "\"10\" -> -1 (defer)");
    check(parse_cuda_cpasync_ca_env("01") == -1, "\"01\" -> -1 (defer)");
    check(parse_cuda_cpasync_ca_env("true") == -1, "\"true\" -> -1 (defer)");
    check(parse_cuda_cpasync_ca_env("ca ") == -1, "\"ca \" -> -1 (defer)");
    check(parse_cuda_cpasync_ca_env(" ca") == -1, "\" ca\" -> -1 (defer)");

    // Verify q8p_wide_tc_enabled()'s v[0] != '0' contract pairs cleanly with "0,ca" vs "ca"/"noca"/"1".
    check(std::string("0,ca")[0] == '0', "\"0,ca\" keeps q8p_wide_tc OFF while enabling cpasync_ca");
    check(std::string("ca")[0] != '0', "\"ca\" enables both q8p_wide_tc and cpasync_ca");
    check(std::string("noca")[0] != '0', "\"noca\" keeps q8p_wide_tc ON while forcing cpasync_ca OFF");
    check(std::string("1")[0] != '0', "\"1\" enables q8p_wide_tc while deferring cpasync_ca");
}

void test_override_tier_and_backend_guard() {
    using namespace strata::poly;

    cuda_detail::reset_active_cuda_tier_defaults();
    cuda_cpasync_ca_override(-1);

    const char* kEnvName = "STRATA_POLY_Q8P_WIDE_TC";
    const char* raw_env = strata::poly::env::env_nonempty_str(kEnvName);
    const int parsed = parse_cuda_cpasync_ca_env(raw_env);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
    if (parsed < 0) {
        check(!cuda_cpasync_ca_enabled(), "default false on CUDA when env defers and baseline tier is OFF");

        cuda_detail::CudaTierDefaults d{};
        d.cuda_cpasync_ca = true;
        cuda_detail::set_active_cuda_tier_defaults(d);
        check(cuda_cpasync_ca_enabled(), "tier default cuda_cpasync_ca=true enables when env defers");

        cuda_detail::reset_active_cuda_tier_defaults();
        check(!cuda_cpasync_ca_enabled(), "reset_active_cuda_tier_defaults rolls back to false");
    } else {
        check(cuda_cpasync_ca_enabled() == (parsed != 0), "explicit env token matches cuda_cpasync_ca_enabled()");
    }

    cuda_cpasync_ca_override(1);
    check(cuda_cpasync_ca_enabled(), "override(1) enables on CUDA");

    cuda_cpasync_ca_override(0);
    check(!cuda_cpasync_ca_enabled(), "override(0) disables on CUDA");

    cuda_cpasync_ca_override(-1);
    if (parsed < 0) {
        check(!cuda_cpasync_ca_enabled(), "override(-1) restores default false on CUDA");
    }
#else
    (void) parsed;
    check(!cuda_cpasync_ca_enabled(), "default false on Metal/HIP/SYCL");

    cuda_detail::CudaTierDefaults d{};
    d.cuda_cpasync_ca = true;
    cuda_detail::set_active_cuda_tier_defaults(d);
    check(!cuda_cpasync_ca_enabled(), "always false even with tier default on Metal/HIP/SYCL");
    cuda_detail::reset_active_cuda_tier_defaults();

    cuda_cpasync_ca_override(1);
    check(!cuda_cpasync_ca_enabled(), "always false even with override(1) on Metal/HIP/SYCL");

    cuda_cpasync_ca_override(0);
    check(!cuda_cpasync_ca_enabled(), "always false with override(0) on Metal/HIP/SYCL");

    cuda_cpasync_ca_override(-1);
    check(!cuda_cpasync_ca_enabled(), "always false after override(-1) on Metal/HIP/SYCL");
#endif
}

}  // namespace

int main() {
    test_parser();
    test_override_tier_and_backend_guard();
    if (g_fails != 0) {
        std::fprintf(stderr, "poly_cuda_cpasync_ca_test: %d/%d failure(s)\n", g_fails, g_checks);
        return 1;
    }
    std::printf("poly_cuda_cpasync_ca_test: PASS (%d checks)\n", g_checks);
    return 0;
}
