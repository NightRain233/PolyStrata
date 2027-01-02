// Host-only unit tests for STRATA_POLY_GR_NORM_Q8_FUSED policy and eligibility predicates.
#include "cuda_hw_topo.hpp"
#include "gr_norm_q8_policy.hpp"
#include "prefill_q8_fuse_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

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

    // 6. gr_up_bf16_dequant_ready() for kTypeQ8Planes (repacked by STRATA_POLY_CUDA_GR_PLANES_MMA=1)
    check(gr_up_bf16_dequant_ready(kGrNormQ8TypeQ8Planes, /*strata_dequant_supported=*/false, 8192, 256, true, true),
          "Q8Planes w.up accepted even when strata::kernels::dequant_bf16_supported is false");
    check(gr_up_bf16_dequant_ready(kGrNormQ8TypeQ8Planes, false, 64, 32, true, true),
          "Q8Planes w.up 64x32 accepted");
    check(!gr_up_bf16_dequant_ready(kGrNormQ8TypeQ8Planes, false, 0, 256, true, true),
          "Q8Planes w.up n_out<=0 rejected");
    check(!gr_up_bf16_dequant_ready(kGrNormQ8TypeQ8Planes, false, 8192, 0, true, true),
          "Q8Planes w.up n_in<=0 rejected");
    check(!gr_up_bf16_dequant_ready(kGrNormQ8TypeQ8Planes, false, 8192, 48, true, true),
          "Q8Planes w.up non-multiple-of-32 n_in rejected");
    check(!gr_up_bf16_dequant_ready(kGrNormQ8TypeQ8Planes, false, 8192, 256, false, true),
          "Q8Planes w.up unaligned weight rejected");
    check(!gr_up_bf16_dequant_ready(kGrNormQ8TypeQ8Planes, false, 8192, 256, true, false),
          "Q8Planes w.up unaligned gr_wup rejected");
    check(gr_up_bf16_dequant_ready(kGrNormQ8TypeQ8_0, true, 8192, 256, false, false),
          "non-Q8Planes delegates to strata_dequant_supported=true");
    check(!gr_up_bf16_dequant_ready(kGrNormQ8TypeQ8_0, false, 8192, 256, true, true),
          "non-Q8Planes delegates to strata_dequant_supported=false");

    // 6b. gr_up_bf16_dequant_ready() for native BF16 w.up (zero-copy direct read, no gr_wup_ scratch)
    check(gr_up_bf16_dequant_ready(kGrNormQ8TypeBF16, /*strata_dequant_supported=*/false, 8192, 256, true, true),
          "native BF16 w.up accepted even when strata::kernels::dequant_bf16_supported is false");
    check(gr_up_bf16_dequant_ready(kGrNormQ8TypeBF16, false, 8192, 256, true, false),
          "native BF16 w.up accepted without gr_wup_ scratch alignment (zero-copy)");
    check(!gr_up_bf16_dequant_ready(kGrNormQ8TypeBF16, false, 0, 256, true, true),
          "native BF16 w.up n_out<=0 rejected");
    check(!gr_up_bf16_dequant_ready(kGrNormQ8TypeBF16, false, 8192, 0, true, true),
          "native BF16 w.up n_in<=0 rejected");
    check(!gr_up_bf16_dequant_ready(kGrNormQ8TypeBF16, false, 8192, 48, true, true),
          "native BF16 w.up non-multiple-of-32 n_in rejected");
    check(!gr_up_bf16_dequant_ready(kGrNormQ8TypeBF16, false, 8192, 256, false, true),
          "native BF16 w.up unaligned weight rejected");

    // Integrated eligibility check: merged Q8_0 down_inject + native BF16 w.up
    {
        auto e = merged;
        e.n = 2048;
        e.w_first_type = kGrNormQ8TypeQ8_0;
        e.gr_up_fusable = gr_up_bf16_dequant_ready(kGrNormQ8TypeBF16, false, 8192, 256, true, false);
        check(gr_norm_q8_fused_eligible(e), "merged Q8_0 down_inject + native BF16 w.up eligible for prefill");
        e.gr_up_fusable = gr_up_bf16_dequant_ready(kGrNormQ8TypeBF16, false, 8192, 256, false, true);
        check(!gr_norm_q8_fused_eligible(e), "unaligned native BF16 w.up blocks gr_norm_q8_fused eligibility");
    }

    // Integrated eligibility check: merged Q8Planes down_inject + Q8Planes w.up (GR_PLANES_MMA + GR_NORM_Q8_FUSED)
    {
        auto e = merged;
        e.n = 128;
        e.gr_up_fusable = gr_up_bf16_dequant_ready(kGrNormQ8TypeQ8Planes, false, 8192, 256, true, true);
        check(gr_norm_q8_fused_eligible(e), "merged Q8Planes down_inject + Q8Planes w.up eligible for prefill");
        e.gr_up_fusable = gr_up_bf16_dequant_ready(kGrNormQ8TypeQ8Planes, false, 8192, 256, false, true);
        check(!gr_norm_q8_fused_eligible(e), "unaligned Q8Planes w.up blocks gr_norm_q8_fused eligibility");
    }

    // 7. Test override isolates cached STRATA_POLY_GR_NORM_Q8_FUSED env across modes 0/1/2/-1.
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    {
        set_gr_norm_q8_fused_override_for_test(0);
        check(!gr_norm_q8_fused_enabled(), "override=0 forces gr_norm_q8_fused off");
        set_gr_norm_q8_fused_override_for_test(1);
        check(gr_norm_q8_fused_enabled(), "override=1 forces gr_norm_q8_fused on");
        set_gr_norm_q8_fused_override_for_test(2);
        cuda_detail::reset_active_cuda_tier_defaults();
        check(!gr_norm_q8_fused_enabled(), "override=2 follows baseline tier default (false)");
        cuda_detail::CudaTierDefaults d{};
        d.gr_norm_q8_fused = true;
        cuda_detail::set_active_cuda_tier_defaults(d);
        check(gr_norm_q8_fused_enabled(), "override=2 follows active tier default (true)");
        cuda_detail::reset_active_cuda_tier_defaults();
        set_gr_norm_q8_fused_override_for_test(-1);
        check(gr_norm_q8_fused_enabled() == expected, "override=-1 restores cached env behavior");
    }

    // 8. Explicit STRATA_POLY_GR_NORM_Q8_FUSED=0 rollback and n=32..127 non-spill under PREFILL_BF16_ACT=1.
    {
        constexpr const char* kBf16ActEnv = "STRATA_POLY_CUDA_PREFILL_BF16_ACT";
        const char* prev_gr = std::getenv(kEnvName);
        const bool had_gr = (prev_gr != nullptr);
        const std::string saved_gr = had_gr ? std::string(prev_gr) : std::string();
        const char* prev_bf16 = std::getenv(kBf16ActEnv);
        const bool had_bf16 = (prev_bf16 != nullptr);
        const std::string saved_bf16 = had_bf16 ? std::string(prev_bf16) : std::string();

        // Case A: explicit STRATA_POLY_GR_NORM_Q8_FUSED=0 with FUSE_Q8P=1 & PREFILL_BF16_ACT=1
        // must report gr_norm_q8_fused_explicit_off() == true and disable BF16-implied GR-norm.
        cuda_detail::reset_active_cuda_tier_defaults();
        cuda_detail::set_cuda_autotune_override_for_test(1);
        set_gr_norm_q8_fused_override_for_test(-1);
        set_test_env(kEnvName, "0");
        reset_gr_norm_q8_fused_env_cache_for_test();
        prefill_q8_fuse_override(1);
        prefill_bf16_act_override(-1);
        set_test_env(kBf16ActEnv, "1");
        prefill_bf16_act_reset_env_cache_for_test();

        check(prefill_bf16_act_enabled(), "PREFILL_BF16_ACT=1 enabled with FUSE_Q8P=1 and autotune=1");
        check(!gr_norm_q8_fused_enabled(), "explicit GR_NORM_Q8_FUSED=0 keeps gr_norm_q8_fused_enabled() false");
        check(gr_norm_q8_fused_explicit_off(), "explicit GR_NORM_Q8_FUSED=0 sets gr_norm_q8_fused_explicit_off() true");
        check(!prefill_bf16_act_implies_gr_norm(prefill_bf16_act_enabled(), gr_norm_q8_fused_explicit_off()),
              "explicit GR_NORM_Q8_FUSED=0 disables BF16-implied GR-norm fusion");
        check(!effective_gr_norm_q8_opt_in(gr_norm_q8_fused_enabled(), prefill_bf16_act_enabled(),
                                           gr_norm_q8_fused_explicit_off(), 64),
              "explicit GR_NORM_Q8_FUSED=0 disables effective GR-norm for n=64");
        check(!effective_gr_norm_q8_opt_in(gr_norm_q8_fused_enabled(), prefill_bf16_act_enabled(),
                                           gr_norm_q8_fused_explicit_off(), 128),
              "explicit GR_NORM_Q8_FUSED=0 disables effective GR-norm for n=128");
        check(!effective_gr_norm_q8_opt_in(gr_norm_q8_fused_enabled(), prefill_bf16_act_enabled(),
                                           gr_norm_q8_fused_explicit_off(), 256),
              "explicit GR_NORM_Q8_FUSED=0 disables effective GR-norm for n=256");

        // Also check non-numeric falsy value ("false") and override(0)/override(1)/override(2).
        set_test_env(kEnvName, "false");
        reset_gr_norm_q8_fused_env_cache_for_test();
        check(gr_norm_q8_fused_explicit_off(), "GR_NORM_Q8_FUSED=false sets explicit_off true");
        set_gr_norm_q8_fused_override_for_test(1);
        check(!gr_norm_q8_fused_explicit_off(), "override=1 clears explicit_off");
        set_gr_norm_q8_fused_override_for_test(2);
        check(!gr_norm_q8_fused_explicit_off(), "override=2 clears explicit_off");
        set_gr_norm_q8_fused_override_for_test(0);
        check(gr_norm_q8_fused_explicit_off(), "override=0 sets explicit_off");
        set_gr_norm_q8_fused_override_for_test(-1);

        // Case B: STRATA_POLY_GR_NORM_Q8_FUSED unset on a default-OFF tier with PREFILL_BF16_ACT=1
        // keeps n = 32..127 unaffected and allows n >= 128.
        set_test_env(kEnvName, nullptr);
        reset_gr_norm_q8_fused_env_cache_for_test();
        cuda_detail::reset_active_cuda_tier_defaults();
        check(!gr_norm_q8_fused_enabled(), "unset GR_NORM_Q8_FUSED on default-OFF tier is false");
        check(!gr_norm_q8_fused_explicit_off(), "unset GR_NORM_Q8_FUSED is not explicit_off");
        check(prefill_bf16_act_implies_gr_norm(prefill_bf16_act_enabled(), gr_norm_q8_fused_explicit_off()),
              "unset GR_NORM_Q8_FUSED allows BF16-implied GR-norm enablement");
        for (int n_small : {32, 64, 96, 127}) {
            check(!effective_gr_norm_q8_opt_in(gr_norm_q8_fused_enabled(), prefill_bf16_act_enabled(),
                                               gr_norm_q8_fused_explicit_off(), n_small),
                  "PREFILL_BF16_ACT=1 must not spill GR-norm into n=32..127 on default-OFF tier");
        }
        for (int n_large : {128, 129, 256, 512}) {
            check(effective_gr_norm_q8_opt_in(gr_norm_q8_fused_enabled(), prefill_bf16_act_enabled(),
                                              gr_norm_q8_fused_explicit_off(), n_large),
                  "PREFILL_BF16_ACT=1 allows BF16-implied GR-norm for n>=128");
        }

        // Case C: explicit STRATA_POLY_GR_NORM_Q8_FUSED=1 still allows n=32..127 as usual.
        set_test_env(kEnvName, "1");
        reset_gr_norm_q8_fused_env_cache_for_test();
        check(gr_norm_q8_fused_enabled(), "explicit GR_NORM_Q8_FUSED=1 enables GR-norm");
        check(!gr_norm_q8_fused_explicit_off(), "explicit GR_NORM_Q8_FUSED=1 is not explicit_off");
        check(effective_gr_norm_q8_opt_in(gr_norm_q8_fused_enabled(), prefill_bf16_act_enabled(),
                                          gr_norm_q8_fused_explicit_off(), 32),
              "explicit GR_NORM_Q8_FUSED=1 preserves n=32..127 behavior");

        // Restore process environment & test overrides cleanly.
        set_test_env(kEnvName, had_gr ? saved_gr.c_str() : nullptr);
        reset_gr_norm_q8_fused_env_cache_for_test();
        set_test_env(kBf16ActEnv, had_bf16 ? saved_bf16.c_str() : nullptr);
        prefill_bf16_act_reset_env_cache_for_test();
        prefill_bf16_act_override(-1);
        prefill_q8_fuse_override(-1);
        cuda_detail::set_cuda_autotune_override_for_test(-1);

        // prefill_bf16_act_explicit_off(): false when unset/1, true when 0/false/off/no, override=0, or AUTOTUNE=0.
        using strata::poly::prefill_bf16_act_explicit_off;
        set_test_env(kBf16ActEnv, nullptr);
        prefill_bf16_act_reset_env_cache_for_test();
        cuda_detail::set_cuda_autotune_override_for_test(1);
        check(!prefill_bf16_act_explicit_off(), "prefill_bf16_act_explicit_off: unset + autotune=1 -> false");
        cuda_detail::set_cuda_autotune_override_for_test(0);
        check(prefill_bf16_act_explicit_off(), "prefill_bf16_act_explicit_off: autotune=0 -> true");
        cuda_detail::set_cuda_autotune_override_for_test(1);
        for (const char* off_v : {"0", "false", "off", "no"}) {
            set_test_env(kBf16ActEnv, off_v);
            prefill_bf16_act_reset_env_cache_for_test();
            check(prefill_bf16_act_explicit_off(), "prefill_bf16_act_explicit_off: explicit off env -> true");
        }
        for (const char* on_v : {"1", "true", "on", "yes"}) {
            set_test_env(kBf16ActEnv, on_v);
            prefill_bf16_act_reset_env_cache_for_test();
            check(!prefill_bf16_act_explicit_off(), "prefill_bf16_act_explicit_off: explicit on env -> false");
        }
        prefill_bf16_act_override(0);
        check(prefill_bf16_act_explicit_off(), "prefill_bf16_act_explicit_off: override(0) -> true");
        prefill_bf16_act_override(1);
        check(!prefill_bf16_act_explicit_off(), "prefill_bf16_act_explicit_off: override(1) -> false");
        set_test_env(kBf16ActEnv, had_bf16 ? saved_bf16.c_str() : nullptr);
        prefill_bf16_act_reset_env_cache_for_test();
        prefill_bf16_act_override(-1);
        cuda_detail::set_cuda_autotune_override_for_test(-1);
    }
#endif

    // Pure should_use_prefill_bf16_act() checks including layer_major_read=true (!in_co_read allowed; guards still block).
    {
        using strata::poly::should_use_prefill_bf16_act;
        check(should_use_prefill_bf16_act(true, true, false, false, false, false, false, false, false, false, true,
                                          false, 128, 4, 2048, 256, 8192),
              "should_use_prefill_bf16_act: layer_major_read=true & !in_co_read -> ON");
        check(!should_use_prefill_bf16_act(true, true, false, false, false, false, false, false, false, true, true,
                                           false, 128, 4, 2048, 256, 8192),
              "should_use_prefill_bf16_act: layer_major_read=true & in_co_read=true -> OFF");
        check(!should_use_prefill_bf16_act(true, true, false, true, false, false, false, false, false, false, true,
                                           false, 128, 4, 2048, 256, 8192),
              "should_use_prefill_bf16_act: layer_major_read=true & dump=true -> OFF");
        check(!should_use_prefill_bf16_act(true, true, true, false, false, false, false, false, false, false, true,
                                           false, 128, 4, 2048, 256, 8192),
              "should_use_prefill_bf16_act: layer_major_read=true & recording=true -> OFF");
        check(!should_use_prefill_bf16_act(true, true, false, false, true, false, false, false, false, false, true,
                                           false, 128, 4, 2048, 256, 8192),
              "should_use_prefill_bf16_act: layer_major_read=true & split=true -> OFF");
        check(!should_use_prefill_bf16_act(true, true, false, false, false, false, true, false, false, false, true,
                                           false, 128, 4, 2048, 256, 8192),
              "should_use_prefill_bf16_act: layer_major_read=true & has_cvec=true -> OFF");
    }

    // Deferred-scratch TTRACE contract: when gr_up_tc_ready(..., allow_deferred_scratch=true) treats
    // not-yet-mapped gr_wup_ as aligned, valid q8_planes w.up passes while misaligned/bad w.up still fails.
    {
        constexpr bool kAllowDeferredScratch = true;
        check(gr_up_bf16_dequant_ready(kGrNormQ8TypeQ8Planes, false, 8192, 256, /*w_up_aligned16=*/true,
                                       /*gr_wup_aligned16=*/kAllowDeferredScratch),
              "deferred-scratch TTRACE: valid q8_planes w.up passes without false gr_up_tc_ineligible");
        check(!gr_up_bf16_dequant_ready(kGrNormQ8TypeQ8Planes, false, 8192, 256, /*w_up_aligned16=*/false,
                                        /*gr_wup_aligned16=*/kAllowDeferredScratch),
              "deferred-scratch TTRACE: misaligned q8_planes w.up still reports gr_up_tc_ineligible");
        check(!gr_up_bf16_dequant_ready(kGrNormQ8TypeQ8Planes, false, 8192, 48, /*w_up_aligned16=*/true,
                                        /*gr_wup_aligned16=*/kAllowDeferredScratch),
              "deferred-scratch TTRACE: invalid q8_planes w.up shape still reports gr_up_tc_ineligible");
    }

    std::printf("poly_gr_norm_q8_policy_test: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
