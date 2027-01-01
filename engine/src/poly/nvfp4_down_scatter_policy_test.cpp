// src/poly/nvfp4_down_scatter_policy_test.cpp - Host unit tests for nvfp4_down_scatter_policy.hpp.
#include "cuda_hw_topo.hpp"
#include "nvfp4_down_scatter_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

using strata::poly::nvfp4_down_scatter_eligible;
using strata::poly::nvfp4_down_scatter_enabled;
using strata::poly::nvfp4_gpu_group_eligible;
using strata::poly::nvfp4_gpu_group_enabled;
using strata::poly::nvfp4_gpu_group_set_override;
using strata::poly::nvfp4_moe_rows_scatter_eligible;
using strata::poly::nvfp4_scatter_strip_enabled;
using strata::poly::parse_nvfp4_down_scatter_env;
using strata::poly::parse_nvfp4_scatter_strip_env;

// Compile-time checks for strict ASCII case-insensitive env parser.
static_assert(!parse_nvfp4_down_scatter_env(nullptr));
static_assert(!parse_nvfp4_down_scatter_env(""));
static_assert(!parse_nvfp4_down_scatter_env("0"));
static_assert(!parse_nvfp4_down_scatter_env("false"));
static_assert(!parse_nvfp4_down_scatter_env("FALSE"));
static_assert(!parse_nvfp4_down_scatter_env("off"));
static_assert(!parse_nvfp4_down_scatter_env("OFF"));
static_assert(!parse_nvfp4_down_scatter_env("no"));
static_assert(!parse_nvfp4_down_scatter_env("NO"));
static_assert(!parse_nvfp4_down_scatter_env("2"));
static_assert(!parse_nvfp4_down_scatter_env("-1"));
static_assert(!parse_nvfp4_down_scatter_env("01"));
static_assert(!parse_nvfp4_down_scatter_env("10"));
static_assert(!parse_nvfp4_down_scatter_env(" 1"));
static_assert(!parse_nvfp4_down_scatter_env("1 "));
static_assert(!parse_nvfp4_down_scatter_env("true "));
static_assert(!parse_nvfp4_down_scatter_env(" true"));
static_assert(!parse_nvfp4_down_scatter_env("yes1"));
static_assert(!parse_nvfp4_down_scatter_env("on_off"));
static_assert(!parse_nvfp4_down_scatter_env("y"));
static_assert(!parse_nvfp4_down_scatter_env("t"));

static_assert(parse_nvfp4_down_scatter_env("1"));
static_assert(parse_nvfp4_down_scatter_env("true"));
static_assert(parse_nvfp4_down_scatter_env("TRUE"));
static_assert(parse_nvfp4_down_scatter_env("True"));
static_assert(parse_nvfp4_down_scatter_env("tRuE"));
static_assert(parse_nvfp4_down_scatter_env("on"));
static_assert(parse_nvfp4_down_scatter_env("ON"));
static_assert(parse_nvfp4_down_scatter_env("On"));
static_assert(parse_nvfp4_down_scatter_env("oN"));
static_assert(parse_nvfp4_down_scatter_env("yes"));
static_assert(parse_nvfp4_down_scatter_env("YES"));
static_assert(parse_nvfp4_down_scatter_env("Yes"));
static_assert(parse_nvfp4_down_scatter_env("yEs"));

// Compile-time checks for STRATA_POLY_NVFP4_SCATTER_STRIP parser.
static_assert(!parse_nvfp4_scatter_strip_env(nullptr));
static_assert(!parse_nvfp4_scatter_strip_env(""));
static_assert(!parse_nvfp4_scatter_strip_env("0"));
static_assert(!parse_nvfp4_scatter_strip_env("false"));
static_assert(!parse_nvfp4_scatter_strip_env("off"));
static_assert(!parse_nvfp4_scatter_strip_env("no"));
static_assert(!parse_nvfp4_scatter_strip_env("2"));
static_assert(!parse_nvfp4_scatter_strip_env(" 1"));
static_assert(!parse_nvfp4_scatter_strip_env("1 "));
static_assert(parse_nvfp4_scatter_strip_env("1"));
static_assert(parse_nvfp4_scatter_strip_env("true"));
static_assert(parse_nvfp4_scatter_strip_env("TRUE"));
static_assert(parse_nvfp4_scatter_strip_env("on"));
static_assert(parse_nvfp4_scatter_strip_env("ON"));
static_assert(parse_nvfp4_scatter_strip_env("yes"));
static_assert(parse_nvfp4_scatter_strip_env("YES"));

// Compile-time checks for eligibility predicate.
static_assert(nvfp4_down_scatter_eligible(true, true, 2048, 512, 1));
static_assert(nvfp4_down_scatter_eligible(true, true, 300, 128, 4096));
static_assert(nvfp4_down_scatter_eligible(true, true, 4096, 1152, 64));
static_assert(!nvfp4_down_scatter_eligible(false, true, 2048, 512, 1));
static_assert(!nvfp4_down_scatter_eligible(true, false, 2048, 512, 1));
static_assert(!nvfp4_down_scatter_eligible(true, true, 0, 512, 1));
static_assert(!nvfp4_down_scatter_eligible(true, true, -2048, 512, 1));
static_assert(!nvfp4_down_scatter_eligible(true, true, 2048, 0, 1));
static_assert(!nvfp4_down_scatter_eligible(true, true, 2048, -128, 1));
static_assert(!nvfp4_down_scatter_eligible(true, true, 2048, 64, 1));
static_assert(!nvfp4_down_scatter_eligible(true, true, 2048, 192, 1));
static_assert(!nvfp4_down_scatter_eligible(true, true, 2048, 500, 1));
static_assert(!nvfp4_down_scatter_eligible(true, true, 2048, 513, 1));
static_assert(!nvfp4_down_scatter_eligible(true, true, 2048, 512, 0));
static_assert(!nvfp4_down_scatter_eligible(true, true, 2048, 512, -4));

// Compile-time checks for Engine::moe_rows() fused NVFP4 scatter eligibility.
static_assert(nvfp4_moe_rows_scatter_eligible(true, true, false, 0, 0, 512, 512, false, false, true, true));
static_assert(!nvfp4_moe_rows_scatter_eligible(false, true, false, 0, 0, 512, 512, false, false, true, true));
static_assert(!nvfp4_moe_rows_scatter_eligible(true, false, false, 0, 0, 512, 512, false, false, true, true));
static_assert(!nvfp4_moe_rows_scatter_eligible(true, true, true, 0, 0, 512, 512, false, false, true, true));
static_assert(!nvfp4_moe_rows_scatter_eligible(true, true, false, 1, 0, 512, 512, false, false, true, true));
static_assert(!nvfp4_moe_rows_scatter_eligible(true, true, false, 0, 1, 512, 512, false, false, true, true));
static_assert(!nvfp4_moe_rows_scatter_eligible(true, true, false, 0, 0, 512, 256, false, false, true, true));
static_assert(!nvfp4_moe_rows_scatter_eligible(true, true, false, 0, 0, 0, 0, false, false, true, true));
static_assert(!nvfp4_moe_rows_scatter_eligible(true, true, false, 0, 0, 512, 512, true, false, true, true));
static_assert(!nvfp4_moe_rows_scatter_eligible(true, true, false, 0, 0, 512, 512, false, true, true, true));
static_assert(!nvfp4_moe_rows_scatter_eligible(true, true, false, 0, 0, 512, 512, false, false, false, true));
static_assert(!nvfp4_moe_rows_scatter_eligible(true, true, false, 0, 0, 512, 512, false, false, true, false));

// Compile-time checks for zero-sync all-cached GPU MoE grouper + flat-tile eligibility.
static_assert(nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.0f, false,
                                       false, false, false, false, 256, 4096, 8192, true, true, false, true, true, true,
                                       true));
static_assert(nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, -0.0f, false,
                                       false, false, false, false, 1, 1, 1, true, true, false, true, true, true, true));
static_assert(nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, -1.0f, false,
                                       false, false, false, false, 512, 8192, 8192, true, true, false, true, true, true,
                                       true));
static_assert(!nvfp4_gpu_group_eligible(false, true, true, true, true, true, false, false, false, false, 0.0f, false,
                                        false, false, false, false, 256, 4096, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, false, true, true, true, true, false, false, false, false, 0.0f, false,
                                        false, false, false, false, 256, 4096, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, false, true, true, true, false, false, false, false, 0.0f, false,
                                        false, false, false, false, 256, 4096, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, false, true, true, false, false, false, false, 0.0f, false,
                                        false, false, false, false, 256, 4096, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, false, true, false, false, false, false, 0.0f, false,
                                        false, false, false, false, 256, 4096, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, false, false, false, false, false, 0.0f, false,
                                        false, false, false, false, 256, 4096, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, true, false, false, false, 0.0f, false,
                                        false, false, false, false, 256, 4096, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, true, false, false, 0.0f, false,
                                        false, false, false, false, 256, 4096, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, true, false, 0.0f, false,
                                        false, false, false, false, 256, 4096, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, true, 0.0f, false,
                                        false, false, false, false, 256, 4096, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.1f, false,
                                        false, false, false, false, 256, 4096, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.0f, true,
                                        false, false, false, false, 256, 4096, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.0f, false,
                                        true, false, false, false, 256, 4096, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.0f, false,
                                        false, true, false, false, 256, 4096, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.0f, false,
                                        false, false, true, false, 256, 4096, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.0f, false,
                                        false, false, false, true, 256, 4096, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.0f, false,
                                        false, false, false, false, 0, 4096, 8192, true, true, false, true, true, true,
                                        true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.0f, false,
                                        false, false, false, false, 513, 4096, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.0f, false,
                                        false, false, false, false, 256, 0, 8192, true, true, false, true, true, true,
                                        true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.0f, false,
                                        false, false, false, false, 256, 8193, 8192, true, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.0f, false,
                                        false, false, false, false, 256, 4096, 8192, false, true, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.0f, false,
                                        false, false, false, false, 256, 4096, 8192, true, false, false, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.0f, false,
                                        false, false, false, false, 256, 4096, 8192, true, true, true, true, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.0f, false,
                                        false, false, false, false, 256, 4096, 8192, true, true, false, false, true,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.0f, false,
                                        false, false, false, false, 256, 4096, 8192, true, true, false, true, false,
                                        true, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.0f, false,
                                        false, false, false, false, 256, 4096, 8192, true, true, false, true, true,
                                        false, true));
static_assert(!nvfp4_gpu_group_eligible(true, true, true, true, true, true, false, false, false, false, 0.0f, false,
                                        false, false, false, false, 256, 4096, 8192, true, true, false, true, true,
                                        true, false));

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

// Construct env var name indirectly so tools/settings_register.py attributes only nvfp4_down_scatter_policy.hpp.
std::string env_key() {
    std::string k = "STRATA_POLY_";
    k += "NVFP4_DOWN_SCATTER";
    return k;
}

bool set_env(const std::string& key, const char* val) {
#ifdef _WIN32
    return _putenv_s(key.c_str(), val ? val : "") == 0;
#else
    return val ? (setenv(key.c_str(), val, 1) == 0) : (unsetenv(key.c_str()) == 0);
#endif
}

constexpr bool kIsCudaPolicyBuild =
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(GGML_USE_HIP) && !defined(__HIPCC__)
    true;
#else
    false;
#endif

}  // namespace

int main(int argc, char** argv) {
    bool force_env_on = false;
    bool force_env_off = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--env-on") == 0) force_env_on = true;
        if (std::strcmp(argv[i], "--env-off") == 0) force_env_off = true;
    }

    // Runtime checks for env parser.
    const char* truthy[] = {"1", "true", "TRUE", "True", "tRuE", "on", "ON", "On", "yes", "YES", "Yes"};
    for (const char* s : truthy) {
        check(parse_nvfp4_down_scatter_env(s), "truthy env value accepted");
        check(parse_nvfp4_scatter_strip_env(s), "truthy scatter strip env value accepted");
    }
    const char* falsy[] = {nullptr, "",    "0",    "false", "FALSE", "off",   "OFF", "no",    "NO",
                           "2",     "-1",  "01",   "10",    " 1",    "1 ",    "true ",
                           " true", "y",   "t",    "yes1",  "on1",   "enable"};
    for (const char* s : falsy) {
        check(!parse_nvfp4_down_scatter_env(s), "falsy env value rejected");
        check(!parse_nvfp4_scatter_strip_env(s), "falsy scatter strip env value rejected");
    }

    // Runtime checks for eligibility edge cases.
    check(nvfp4_down_scatter_eligible(true, true, 2048, 512, 1), "eligible 2048x512 sub_rows=1");
    check(nvfp4_down_scatter_eligible(true, true, 1, 128, 128), "eligible 1x128 sub_rows=128");
    check(!nvfp4_down_scatter_eligible(false, true, 2048, 512, 16), "disabled -> ineligible");
    check(!nvfp4_down_scatter_eligible(true, false, 2048, 512, 16), "non-nvfp4 -> ineligible");
    check(!nvfp4_down_scatter_eligible(true, true, 0, 512, 16), "zero n_embd -> ineligible");
    check(!nvfp4_down_scatter_eligible(true, true, -1, 512, 16), "negative n_embd -> ineligible");
    check(!nvfp4_down_scatter_eligible(true, true, 2048, 0, 16), "zero n_ff -> ineligible");
    check(!nvfp4_down_scatter_eligible(true, true, 2048, -128, 16), "negative n_ff -> ineligible");
    check(!nvfp4_down_scatter_eligible(true, true, 2048, 64, 16), "n_ff=64 not mod 128 -> ineligible");
    check(!nvfp4_down_scatter_eligible(true, true, 2048, 192, 16), "n_ff=192 not mod 128 -> ineligible");
    check(!nvfp4_down_scatter_eligible(true, true, 2048, 512, 0), "zero sub_rows -> ineligible");
    check(!nvfp4_down_scatter_eligible(true, true, 2048, 512, -8), "negative sub_rows -> ineligible");

    // Backend compile-to-false guard and process-cached env lookup.
    const std::string key = env_key();
    if (force_env_on) {
        check(set_env(key, "YES"), "set env ON before first read");
    } else if (force_env_off) {
        check(set_env(key, nullptr), "unset env before first read");
    }
    const char* initial_raw = std::getenv(key.c_str());
    const bool expected_initial = kIsCudaPolicyBuild && parse_nvfp4_down_scatter_env(initial_raw);

    const bool first = nvfp4_down_scatter_enabled();
    check(first == expected_initial, "first nvfp4_down_scatter_enabled() matches backend + env");
    if (!kIsCudaPolicyBuild) {
        check(!first, "non-CUDA backend compiles nvfp4_down_scatter_enabled() to false");
    }

    // Mutate environment after first call and confirm cached value does not change.
    check(set_env(key, expected_initial ? "0" : "1"), "flip env after first read");
    check(nvfp4_down_scatter_enabled() == first, "cached value persists after flipping env");
    check(set_env(key, nullptr), "unset env after first read");
    check(nvfp4_down_scatter_enabled() == first, "cached value persists after unsetting env");
    check(set_env(key, "true"), "set env to true after first read");
    check(nvfp4_down_scatter_enabled() == first, "cached value persists after setting env=true");

    // Runtime checks for nvfp4_gpu_group_enabled() override + tier defaults + non-CUDA compile-to-false.
    nvfp4_gpu_group_set_override(1);
    check(nvfp4_gpu_group_enabled() == kIsCudaPolicyBuild, "nvfp4_gpu_group override=1 follows backend");
    nvfp4_gpu_group_set_override(0);
    check(!nvfp4_gpu_group_enabled(), "nvfp4_gpu_group override=0 disables");
    nvfp4_gpu_group_set_override(-1);
    {
        strata::poly::cuda_detail::CudaTierDefaults d{};
        d.nvfp4_gpu_group = true;
        strata::poly::cuda_detail::set_active_cuda_tier_defaults(d);
        const std::string grp_key = std::string("STRATA_POLY_") + "NVFP4_GPU_GROUP";
        const char* grp_raw = std::getenv(grp_key.c_str());
        const int grp_parsed = strata::poly::cuda_detail::parse_optional_bool_str(grp_raw);
        const bool expected_grp = kIsCudaPolicyBuild && (grp_parsed >= 0 ? (grp_parsed != 0) : true);
        check(nvfp4_gpu_group_enabled() == expected_grp, "nvfp4_gpu_group_enabled follows tier default when unset");
        strata::poly::cuda_detail::reset_active_cuda_tier_defaults();
        const bool expected_base = kIsCudaPolicyBuild && (grp_parsed >= 0 ? (grp_parsed != 0) : false);
        check(nvfp4_gpu_group_enabled() == expected_base, "nvfp4_gpu_group_enabled resets to baseline");
    }

    // Runtime check for default-OFF process-cached nvfp4_scatter_strip_enabled().
    {
        const std::string strip_key = std::string("STRATA_POLY_") + "NVFP4_SCATTER_STRIP";
        const char* strip_raw = std::getenv(strip_key.c_str());
        const bool expected_strip = kIsCudaPolicyBuild && parse_nvfp4_scatter_strip_env(strip_raw);
        const bool strip_first = nvfp4_scatter_strip_enabled();
        check(strip_first == expected_strip, "nvfp4_scatter_strip_enabled matches backend + env (default OFF)");
        if (!kIsCudaPolicyBuild) {
            check(!strip_first, "non-CUDA backend compiles nvfp4_scatter_strip_enabled() to false");
        }
        check(set_env(strip_key, expected_strip ? "0" : "1"), "flip scatter strip env after first read");
        check(nvfp4_scatter_strip_enabled() == strip_first, "scatter strip cached value persists after flipping env");
    }

    std::printf("poly_nvfp4_down_scatter_policy_test (%s): %d/%d checks passed\n",
                kIsCudaPolicyBuild ? "cuda" : "non-cuda", g_checks - g_failed, g_checks);
    return g_failed == 0 ? 0 : 1;
}
