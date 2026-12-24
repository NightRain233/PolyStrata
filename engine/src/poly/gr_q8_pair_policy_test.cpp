// No GPU or model required: opt-in env parsing and eligibility checks for fused Q8_0 GR down+inject prefill GEMM.
#include "gr_q8_pair_policy.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::poly;

int main() {
    int bad = 0;
    const auto check = [&](bool ok, const char* why) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", why);
            ++bad;
        }
    };

    // Env parser: strict ASCII case-insensitive "1", "true", "on", "yes".
    const char* truthy[] = {"1", "true", "TRUE", "True", "tRuE", "on", "ON", "On", "yes", "YES", "Yes"};
    for (const char* s : truthy) {
        check(parse_gr_q8_down_inject_pair_env(s), s);
    }

    const char* falsy[] = {
        nullptr, "", "0", "false", "FALSE", "off", "OFF", "no", "NO",
        "2", "01", "10", " 1", "1 ", " true", "true ", "truee", "on1", "yes!", "y", "t", "yesno", "1\n"
    };
    for (const char* s : falsy) {
        check(!parse_gr_q8_down_inject_pair_env(s), s ? s : "(null)");
    }

    // Default toggle consistency with process environment (default OFF when unset; always OFF on non-CUDA).
    const char* env_name = "STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR";
    const char* env_raw = std::getenv(env_name);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    check(gr_q8_down_inject_pair_enabled() == parse_gr_q8_down_inject_pair_env(env_raw),
          "cached toggle matches env parser");
    if (!env_raw) {
        check(!gr_q8_down_inject_pair_enabled(), "default OFF when unset");
    }
#else
    (void) env_raw;
    check(!gr_q8_down_inject_pair_enabled(), "disabled on non-CUDA backends");
#endif

    // Eligibility: nominal Qwen4 unmerged down [8192->256] + inject [8192->4] Q8_0 shape.
    check(gr_q8_down_inject_pair_eligible(true, false, true, 32, 32, 8, 8192, 256, 8, 8192, 4, true),
          "nominal n=32 down=256 inject=4");
    check(gr_q8_down_inject_pair_eligible(true, false, true, 512, 32, 8, 8192, 256, 8, 8192, 4, true),
          "nominal n=512");
    check(gr_q8_down_inject_pair_eligible(true, false, true, 32, 32, 8, 64, 1, 8, 64, 1, true),
          "minimum valid k=64 down_out=1 inj_out=1");
    check(gr_q8_down_inject_pair_eligible(true, false, true, 64, 16, 8, 96, 256, 8, 96, 3, true),
          "odd inj_out=3 k=96 stage_rows=16");

    // Boundary checks on flags / context.
    check(!gr_q8_down_inject_pair_eligible(false, false, true, 64, 32, 8, 8192, 256, 8, 8192, 4, true),
          "disabled");
    check(!gr_q8_down_inject_pair_eligible(true, true, true, 64, 32, 8, 8192, 256, 8, 8192, 4, true),
          "recording rejects");
    check(!gr_q8_down_inject_pair_eligible(true, false, false, 64, 32, 8, 8192, 256, 8, 8192, 4, true),
          "no dense_tc rejects");
    check(!gr_q8_down_inject_pair_eligible(true, false, true, 64, 32, 8, 8192, 256, 8, 8192, 4, false),
          "no out_inj rejects");

    // Boundary checks on batch rows n vs stage_rows and 32.
    check(!gr_q8_down_inject_pair_eligible(true, false, true, 31, 32, 8, 8192, 256, 8, 8192, 4, true),
          "n=31 < 32 rejects");
    check(!gr_q8_down_inject_pair_eligible(true, false, true, 31, 16, 8, 8192, 256, 8, 8192, 4, true),
          "n=31 < 32 rejects even when stage_rows=16");
    check(!gr_q8_down_inject_pair_eligible(true, false, true, 63, 64, 8, 8192, 256, 8, 8192, 4, true),
          "n < stage_rows rejects");
    check(gr_q8_down_inject_pair_eligible(true, false, true, 64, 64, 8, 8192, 256, 8, 8192, 4, true),
          "n == stage_rows accepts");

    // Boundary checks on weight types.
    check(!gr_q8_down_inject_pair_eligible(true, false, true, 64, 32, 14, 8192, 256, 8, 8192, 4, true),
          "non-Q8_0 down_type rejects");
    check(!gr_q8_down_inject_pair_eligible(true, false, true, 64, 32, 8, 8192, 256, 14, 8192, 4, true),
          "non-Q8_0 inj_type rejects");
    check(!gr_q8_down_inject_pair_eligible(true, false, true, 64, 32, 1002, 8192, 256, 1002, 8192, 4, true),
          "q8_planes sentinel rejects raw Q8_0 pair");

    // Boundary checks on n_in.
    check(!gr_q8_down_inject_pair_eligible(true, false, true, 64, 32, 8, 8192, 256, 8, 4096, 4, true),
          "mismatched n_in rejects");
    check(!gr_q8_down_inject_pair_eligible(true, false, true, 64, 32, 8, 32, 256, 8, 32, 4, true),
          "n_in < 64 rejects");
    check(!gr_q8_down_inject_pair_eligible(true, false, true, 64, 32, 8, 0, 256, 8, 0, 4, true),
          "n_in == 0 rejects");
    check(!gr_q8_down_inject_pair_eligible(true, false, true, 64, 32, 8, -64, 256, 8, -64, 4, true),
          "negative n_in rejects");
    check(!gr_q8_down_inject_pair_eligible(true, false, true, 64, 32, 8, 80, 256, 8, 80, 4, true),
          "non-multiple-of-32 n_in rejects");

    // Boundary checks on n_out.
    check(!gr_q8_down_inject_pair_eligible(true, false, true, 64, 32, 8, 8192, 0, 8, 8192, 4, true),
          "down_out == 0 rejects");
    check(!gr_q8_down_inject_pair_eligible(true, false, true, 64, 32, 8, 8192, -1, 8, 8192, 4, true),
          "negative down_out rejects");
    check(!gr_q8_down_inject_pair_eligible(true, false, true, 64, 32, 8, 8192, 256, 8, 8192, 0, true),
          "inj_out == 0 rejects");
    check(!gr_q8_down_inject_pair_eligible(true, false, true, 64, 32, 8, 8192, 256, 8, 8192, -4, true),
          "negative inj_out rejects");

    std::printf("poly_gr_q8_pair_policy_test: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
