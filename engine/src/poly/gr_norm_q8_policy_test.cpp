// Host-only unit tests for STRATA_POLY_GR_NORM_Q8_FUSED policy and eligibility predicates.
#include "gr_norm_q8_policy.hpp"

#include <cstdio>
#include <cstdlib>

#if !defined(_WIN32)
#include <stdlib.h>
#endif

using namespace strata::poly;

namespace {

int set_test_env(const char* name, const char* value) {
#if defined(_WIN32)
    return _putenv_s(name, value ? value : "");
#else
    if (!value) return unsetenv(name);
    return setenv(name, value, 1);
#endif
}

}  // namespace

int main() {
    int bad = 0;
    const auto check = [&](bool ok, const char* why) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", why);
            ++bad;
        }
    };

    // 1. Strict ASCII case-insensitive env parser
    const char* truthy[] = {"1", "true", "TRUE", "True", "TrUe", "on", "ON", "On", "oN", "yes", "YES", "Yes", "yEs"};
    for (const char* s : truthy) check(parse_gr_norm_q8_fused_env(s), s);

    const char* falsy[] = {
        nullptr, "", "0", "false", "FALSE", "off", "OFF", "no", "NO", "2", "-1",
        " 1", "1 ", " true", "true ", "true1", "1true", "yes!", "y", "t", "on1", "01",
        "\x80", "tru\xc3\xa9",
    };
    for (const char* s : falsy) check(!parse_gr_norm_q8_fused_env(s), s ? s : "<null>");

    // 2. Backend gating on gr_norm_q8_fused_enabled()
    constexpr const char* kEnvName = "STRATA_POLY_GR_NORM_Q8_FUSED";
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(__HIPCC__)
    set_test_env(kEnvName, "1");
    check(!gr_norm_q8_fused_enabled(), "must be false on Metal/SYCL/HIP even when env=1");
#else
    const char* env_v = std::getenv(kEnvName);
    const bool expected = parse_gr_norm_q8_fused_env(env_v);
    check(gr_norm_q8_fused_enabled() == expected, "CUDA host cached env matches parser");
    set_test_env(kEnvName, expected ? "0" : "1");
    check(gr_norm_q8_fused_enabled() == expected, "CUDA host cached env ignores later env mutation");
#endif

    // 3. Eligibility: valid merged down_inject (n_out = 260) for Q8_0 and Q8Planes
    GrNormQ8Eligibility merged{};
    merged.opt_in = true;
    merged.gr_up_fusable = true;
    merged.q_first = false;
    merged.n = 32;
    merged.n_embd = 2048;
    merged.hc = 4;
    merged.merged_down_inject = true;
    merged.w_first_type = kGrNormQ8TypeQ8Planes;
    merged.w_first_scale = 1.0f;
    merged.w_first_n_in = 8192;
    merged.w_first_n_out = 260;
    check(gr_norm_q8_fused_eligible(merged), "merged Q8Planes 260 eligible");

    {
        auto e = merged;
        e.w_first_type = kGrNormQ8TypeQ8_0;
        e.n = 2048;
        check(gr_norm_q8_fused_eligible(e), "merged Q8_0 260 eligible");
    }

    // Merged path ignores inject fields
    {
        auto e = merged;
        e.has_inject = true;
        e.inject_type = 0;
        e.inject_scale = 0.0f;
        e.inject_n_in = 0;
        e.inject_n_out = 0;
        check(gr_norm_q8_fused_eligible(e), "merged path ignores separate inject fields");
    }

    // 4. Eligibility: unmerged down (n_out = 256) with and without inject (n_out = 4)
    GrNormQ8Eligibility unmerged = merged;
    unmerged.merged_down_inject = false;
    unmerged.w_first_n_out = 256;
    unmerged.has_inject = false;
    check(gr_norm_q8_fused_eligible(unmerged), "unmerged without inject eligible");

    unmerged.has_inject = true;
    unmerged.inject_type = kGrNormQ8TypeQ8_0;
    unmerged.inject_scale = 1.0f;
    unmerged.inject_n_in = 8192;
    unmerged.inject_n_out = 4;
    check(gr_norm_q8_fused_eligible(unmerged), "unmerged Q8Planes down + Q8_0 narrow inject(4) eligible");

    {
        auto e = unmerged;
        e.inject_type = kGrNormQ8TypeQ8Planes;
        e.inject_n_out = 32;
        check(gr_norm_q8_fused_eligible(e), "unmerged with Q8Planes inject(32) eligible");
    }
    {
        auto e = unmerged;
        e.inject_type = kGrNormQ8TypeQ8Planes;
        e.inject_n_out = 4;
        check(!gr_norm_q8_fused_eligible(e), "unmerged with Q8Planes narrow inject(4) rejected");
    }

    // 5. Negative boundary checks
    {
        auto e = merged;
        e.opt_in = false;
        check(!gr_norm_q8_fused_eligible(e), "opt_in=false rejected");
    }
    {
        auto e = merged;
        e.gr_up_fusable = false;
        check(!gr_norm_q8_fused_eligible(e), "gr_up_fusable=false rejected");
    }
    {
        auto e = merged;
        e.q_first = true;
        check(!gr_norm_q8_fused_eligible(e), "q_first=true rejected");
    }
    {
        auto e = merged;
        e.n = 31;
        check(!gr_norm_q8_fused_eligible(e), "n=31 rejected");
    }
    {
        auto e = merged;
        e.n_embd = 4096;
        check(!gr_norm_q8_fused_eligible(e), "n_embd!=2048 rejected");
    }
    {
        auto e = merged;
        e.hc = 2;
        check(!gr_norm_q8_fused_eligible(e), "hc!=4 rejected");
    }
    {
        auto e = merged;
        e.w_first_type = 14;  // Q6_K
        check(!gr_norm_q8_fused_eligible(e), "w_first Q6_K rejected");
    }
    {
        auto e = merged;
        e.w_first_type = 30;  // BF16
        check(!gr_norm_q8_fused_eligible(e), "w_first BF16 rejected");
    }
    {
        auto e = merged;
        e.w_first_scale = 0.5f;
        check(!gr_norm_q8_fused_eligible(e), "w_first scale!=1 rejected");
    }
    {
        auto e = merged;
        e.w_first_n_in = 4096;
        check(!gr_norm_q8_fused_eligible(e), "w_first n_in!=8192 rejected");
    }
    {
        auto e = merged;
        e.w_first_n_out = 31;
        check(!gr_norm_q8_fused_eligible(e), "w_first n_out<32 rejected");
    }
    {
        auto e = unmerged;
        e.inject_type = 14;
        check(!gr_norm_q8_fused_eligible(e), "inject Q6_K rejected");
    }
    {
        auto e = unmerged;
        e.inject_scale = 2.0f;
        check(!gr_norm_q8_fused_eligible(e), "inject scale!=1 rejected");
    }
    {
        auto e = unmerged;
        e.inject_n_in = 2048;
        check(!gr_norm_q8_fused_eligible(e), "inject n_in!=8192 rejected");
    }
    {
        auto e = unmerged;
        e.inject_n_out = 0;
        check(!gr_norm_q8_fused_eligible(e), "inject n_out<1 rejected");
    }

    std::printf("poly_gr_norm_q8_policy_test: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
