// src/poly/cuda_moe_agg_test.cpp - Host unit tests for pure C++17 cuda_moe_agg.hpp helpers.
#include "cuda_hw_topo.hpp"
#include "cuda_moe_agg.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void test_flag_parser() {
    using strata::poly::cuda_moe_agg_flag_on;
    using strata::poly::parse_cuda_agg_ring_stage;
    using strata::poly::parse_cuda_agg_win_outer;

    check(!cuda_moe_agg_flag_on(nullptr), "flag nullptr -> false");
    check(!cuda_moe_agg_flag_on(""), "flag empty -> false");
    check(!cuda_moe_agg_flag_on("0"), "flag '0' -> false");
    check(cuda_moe_agg_flag_on("1"), "flag '1' -> true");
    check(!cuda_moe_agg_flag_on("2"), "flag '2' -> false");
    check(!cuda_moe_agg_flag_on("10"), "flag '10' -> false");
    check(!cuda_moe_agg_flag_on("true"), "flag 'true' -> false");
    check(!cuda_moe_agg_flag_on(" 1"), "flag ' 1' -> false");

    // STRATA_POLY_CUDA_AGG_WIN_OUTER parser: default cap 16384 (RING_STAGE=0) and ring cap 65536 (RING_STAGE>0)
    using strata::poly::kCudaAggWinOuterMax;
    using strata::poly::kCudaAggWinOuterRingMax;
    check(kCudaAggWinOuterMax == 16384 && kCudaAggWinOuterRingMax == 65536, "win_outer cap constants");
    check(parse_cuda_agg_win_outer(nullptr) == 0, "win_outer nullptr -> 0");
    check(parse_cuda_agg_win_outer("") == 0, "win_outer empty -> 0");
    check(parse_cuda_agg_win_outer("0") == 0, "win_outer '0' -> 0");
    check(parse_cuda_agg_win_outer("00") == 0, "win_outer '00' -> 0");
    check(parse_cuda_agg_win_outer("1") == 8192, "win_outer '1' -> 8192");
    check(parse_cuda_agg_win_outer("2048") == 2048, "win_outer '2048' -> 2048");
    check(parse_cuda_agg_win_outer("4096") == 4096, "win_outer '4096' -> 4096");
    check(parse_cuda_agg_win_outer("8192") == 8192, "win_outer '8192' -> 8192");
    check(parse_cuda_agg_win_outer("12288") == 12288, "win_outer '12288' -> 12288");
    check(parse_cuda_agg_win_outer("16384") == 16384, "win_outer '16384' -> 16384");
    check(parse_cuda_agg_win_outer("17408") == 16384, "win_outer default '17408' clamped -> 16384");
    check(parse_cuda_agg_win_outer("20480") == 16384, "win_outer default '20480' clamped -> 16384");
    check(parse_cuda_agg_win_outer("99999") == 16384, "win_outer default '99999' clamped -> 16384");
    check(parse_cuda_agg_win_outer("999999999999999999999999") == 16384,
          "win_outer default huge digits clamped -> 16384");
    check(parse_cuda_agg_win_outer("17408", kCudaAggWinOuterRingMax) == 17408, "win_outer ring '17408' -> 17408");
    check(parse_cuda_agg_win_outer("18432", kCudaAggWinOuterRingMax) == 18432, "win_outer ring '18432' -> 18432");
    check(parse_cuda_agg_win_outer("20480", kCudaAggWinOuterRingMax) == 20480, "win_outer ring '20480' -> 20480");
    check(parse_cuda_agg_win_outer("32768", kCudaAggWinOuterRingMax) == 32768, "win_outer ring '32768' -> 32768");
    check(parse_cuda_agg_win_outer("65536", kCudaAggWinOuterRingMax) == 65536, "win_outer ring '65536' -> 65536");
    check(parse_cuda_agg_win_outer("65537", kCudaAggWinOuterRingMax) == 65536,
          "win_outer ring '65537' clamped -> 65536");
    check(parse_cuda_agg_win_outer("99999", kCudaAggWinOuterRingMax) == 65536,
          "win_outer ring '99999' clamped -> 65536");
    check(parse_cuda_agg_win_outer("999999999999999999999999", kCudaAggWinOuterRingMax) == 65536,
          "win_outer ring huge digits clamped -> 65536");
    check(parse_cuda_agg_win_outer("512") == 2048, "win_outer '512' clamped -> 2048");
    check(parse_cuda_agg_win_outer("2") == 2048, "win_outer '2' clamped -> 2048");
    check(parse_cuda_agg_win_outer("999999999999999999999999abc") == 0, "win_outer huge digits + garbage -> 0");
    check(parse_cuda_agg_win_outer("abc") == 0, "win_outer 'abc' -> 0");
    check(parse_cuda_agg_win_outer("-1") == 0, "win_outer '-1' -> 0");
    check(parse_cuda_agg_win_outer("-4096") == 0, "win_outer '-4096' -> 0");
    check(parse_cuda_agg_win_outer("+4096") == 0, "win_outer '+4096' -> 0");
    check(parse_cuda_agg_win_outer("4096x") == 0, "win_outer trailing garbage -> 0");
    check(parse_cuda_agg_win_outer(" 4096") == 0, "win_outer leading space -> 0");
    check(parse_cuda_agg_win_outer("4096 ") == 0, "win_outer trailing space -> 0");

    // STRATA_POLY_CUDA_AGG_RING_STAGE parser (0/unset=off, 1->3, 2..4->2..4, >4->4)
    check(parse_cuda_agg_ring_stage(nullptr) == 0, "ring_stage nullptr -> 0");
    check(parse_cuda_agg_ring_stage("") == 0, "ring_stage empty -> 0");
    check(parse_cuda_agg_ring_stage("0") == 0, "ring_stage '0' -> 0");
    check(parse_cuda_agg_ring_stage("00") == 0, "ring_stage '00' -> 0");
    check(parse_cuda_agg_ring_stage("1") == 3, "ring_stage '1' -> 3");
    check(parse_cuda_agg_ring_stage("2") == 2, "ring_stage '2' -> 2");
    check(parse_cuda_agg_ring_stage("3") == 3, "ring_stage '3' -> 3");
    check(parse_cuda_agg_ring_stage("4") == 4, "ring_stage '4' -> 4");
    check(parse_cuda_agg_ring_stage("5") == 4, "ring_stage '5' clamped -> 4");
    check(parse_cuda_agg_ring_stage("999999999999999999999999") == 4, "ring_stage huge digits clamped -> 4");
    check(parse_cuda_agg_ring_stage("999999999999999999999999abc") == 0, "ring_stage huge digits + garbage -> 0");
    check(parse_cuda_agg_ring_stage("abc") == 0, "ring_stage 'abc' -> 0");
    check(parse_cuda_agg_ring_stage("-1") == 0, "ring_stage '-1' -> 0");
    check(parse_cuda_agg_ring_stage("+2") == 0, "ring_stage '+2' -> 0");
    check(parse_cuda_agg_ring_stage("2x") == 0, "ring_stage trailing garbage -> 0");
    check(parse_cuda_agg_ring_stage(" 3") == 0, "ring_stage leading space -> 0");
    check(parse_cuda_agg_ring_stage("3 ") == 0, "ring_stage trailing space -> 0");

    // STRATA_POLY_CUDA_AGG_EMBED_BCAST parser + runtime env helper
    using strata::poly::cuda_agg_embed_bcast_enabled;
    using strata::poly::parse_cuda_agg_embed_bcast_env;
    check(!parse_cuda_agg_embed_bcast_env(nullptr), "embed_bcast nullptr -> false");
    check(!parse_cuda_agg_embed_bcast_env(""), "embed_bcast empty -> false");
    check(!parse_cuda_agg_embed_bcast_env("0"), "embed_bcast '0' -> false");
    check(!parse_cuda_agg_embed_bcast_env("off"), "embed_bcast 'off' -> false");
    check(!parse_cuda_agg_embed_bcast_env("OFF"), "embed_bcast 'OFF' -> false");
    check(!parse_cuda_agg_embed_bcast_env("false"), "embed_bcast 'false' -> false");
    check(!parse_cuda_agg_embed_bcast_env("no"), "embed_bcast 'no' -> false");
    check(!parse_cuda_agg_embed_bcast_env("2"), "embed_bcast '2' -> false");
    check(!parse_cuda_agg_embed_bcast_env(" 1"), "embed_bcast ' 1' -> false");
    check(!parse_cuda_agg_embed_bcast_env("1 "), "embed_bcast '1 ' -> false");
    check(parse_cuda_agg_embed_bcast_env("1"), "embed_bcast '1' -> true");
    check(parse_cuda_agg_embed_bcast_env("true"), "embed_bcast 'true' -> true");
    check(parse_cuda_agg_embed_bcast_env("TRUE"), "embed_bcast 'TRUE' -> true");
    check(parse_cuda_agg_embed_bcast_env("True"), "embed_bcast 'True' -> true");
    check(parse_cuda_agg_embed_bcast_env("on"), "embed_bcast 'on' -> true");
    check(parse_cuda_agg_embed_bcast_env("yes"), "embed_bcast 'yes' -> true");

    // Construct env key indirectly so tools/settings_register.py attributes only cuda_moe_agg.hpp.
    const std::string bcast_key = std::string("STRATA_POLY_") + "CUDA_AGG_EMBED_BCAST";
    const auto set_env = [&](const char* v) -> bool {
#ifdef _WIN32
        return _putenv_s(bcast_key.c_str(), v ? v : "") == 0;
#else
        return v ? (setenv(bcast_key.c_str(), v, 1) == 0) : (unsetenv(bcast_key.c_str()) == 0);
#endif
    };
    const char* orig_raw = std::getenv(bcast_key.c_str());
    const bool had_orig = (orig_raw != nullptr);
    const std::string orig_val = had_orig ? std::string(orig_raw) : std::string();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    constexpr bool kExpectCudaHipBcast = true;
#else
    constexpr bool kExpectCudaHipBcast = false;
#endif
    check(set_env(nullptr) && !cuda_agg_embed_bcast_enabled(), "embed_bcast unset -> false");
    check(set_env("") && !cuda_agg_embed_bcast_enabled(), "embed_bcast '' -> false");
    check(set_env("0") && !cuda_agg_embed_bcast_enabled(), "embed_bcast '0' -> false");
    check(set_env("off") && !cuda_agg_embed_bcast_enabled(), "embed_bcast 'off' -> false");
    check(set_env("1") && (cuda_agg_embed_bcast_enabled() == kExpectCudaHipBcast),
          "embed_bcast '1' -> true on CUDA/HIP, false on Metal/SYCL");
    check(set_env("true") && (cuda_agg_embed_bcast_enabled() == kExpectCudaHipBcast),
          "embed_bcast 'true' -> true on CUDA/HIP, false on Metal/SYCL");
    check(set_env("0") && !cuda_agg_embed_bcast_enabled(), "embed_bcast reset '0' -> false");
    (void) set_env(had_orig ? orig_val.c_str() : nullptr);

    // STRATA_POLY_CUDA_AGG_ASYNC_RETURN strict ASCII case-insensitive parser (default OFF)
    using strata::poly::parse_cuda_agg_async_return_env;
    check(!parse_cuda_agg_async_return_env(nullptr), "async_return nullptr -> false");
    check(!parse_cuda_agg_async_return_env(""), "async_return empty -> false");
    check(!parse_cuda_agg_async_return_env("0"), "async_return '0' -> false");
    check(!parse_cuda_agg_async_return_env("off"), "async_return 'off' -> false");
    check(!parse_cuda_agg_async_return_env("OFF"), "async_return 'OFF' -> false");
    check(!parse_cuda_agg_async_return_env("false"), "async_return 'false' -> false");
    check(!parse_cuda_agg_async_return_env("no"), "async_return 'no' -> false");
    check(!parse_cuda_agg_async_return_env("2"), "async_return '2' -> false");
    check(!parse_cuda_agg_async_return_env("10"), "async_return '10' -> false");
    check(!parse_cuda_agg_async_return_env(" 1"), "async_return ' 1' -> false");
    check(!parse_cuda_agg_async_return_env("1 "), "async_return '1 ' -> false");
    check(parse_cuda_agg_async_return_env("1"), "async_return '1' -> true");
    check(parse_cuda_agg_async_return_env("true"), "async_return 'true' -> true");
    check(parse_cuda_agg_async_return_env("TRUE"), "async_return 'TRUE' -> true");
    check(parse_cuda_agg_async_return_env("True"), "async_return 'True' -> true");
    check(parse_cuda_agg_async_return_env("on"), "async_return 'on' -> true");
    check(parse_cuda_agg_async_return_env("ON"), "async_return 'ON' -> true");
    check(parse_cuda_agg_async_return_env("yes"), "async_return 'yes' -> true");
    check(parse_cuda_agg_async_return_env("YES"), "async_return 'YES' -> true");

    // STRATA_POLY_CUDA_AGG_ASYNC_STAGE strict ASCII case-insensitive parser (default OFF)
    using strata::poly::cuda_agg_ring_can_kick_async;
    using strata::poly::parse_cuda_agg_async_stage_env;
    check(!parse_cuda_agg_async_stage_env(nullptr), "async_stage nullptr -> false");
    check(!parse_cuda_agg_async_stage_env(""), "async_stage empty -> false");
    check(!parse_cuda_agg_async_stage_env("0"), "async_stage '0' -> false");
    check(!parse_cuda_agg_async_stage_env("false"), "async_stage 'false' -> false");
    check(!parse_cuda_agg_async_stage_env("off"), "async_stage 'off' -> false");
    check(!parse_cuda_agg_async_stage_env("no"), "async_stage 'no' -> false");
    check(!parse_cuda_agg_async_stage_env("2"), "async_stage '2' -> false");
    check(!parse_cuda_agg_async_stage_env(" 1"), "async_stage ' 1' -> false");
    check(parse_cuda_agg_async_stage_env("1"), "async_stage '1' -> true");
    check(parse_cuda_agg_async_stage_env("true"), "async_stage 'true' -> true");
    check(parse_cuda_agg_async_stage_env("TRUE"), "async_stage 'TRUE' -> true");
    check(parse_cuda_agg_async_stage_env("on"), "async_stage 'on' -> true");
    check(parse_cuda_agg_async_stage_env("Yes"), "async_stage 'Yes' -> true");
    check(parse_cuda_agg_async_stage_env("yes"), "async_stage 'yes' -> true");

    // STRATA_POLY_CUDA_AGG_BCO strict ASCII case-insensitive parser + tri-state resolver + runtime env helper
    using strata::poly::cuda_agg_bco_enabled;
    using strata::poly::parse_cuda_agg_bco_env;
    using strata::poly::resolve_cuda_agg_bco_env;
    static_assert(!parse_cuda_agg_bco_env(nullptr), "cuda_agg_bco nullptr constexpr false");
    static_assert(!parse_cuda_agg_bco_env("0"), "cuda_agg_bco '0' constexpr false");
    static_assert(parse_cuda_agg_bco_env("1"), "cuda_agg_bco '1' constexpr true");
    static_assert(!resolve_cuda_agg_bco_env(nullptr, false), "resolve_cuda_agg_bco nullptr/false -> false");
    static_assert(resolve_cuda_agg_bco_env(nullptr, true), "resolve_cuda_agg_bco nullptr/true -> true");
    static_assert(!resolve_cuda_agg_bco_env("", false), "resolve_cuda_agg_bco empty/false -> false");
    static_assert(resolve_cuda_agg_bco_env("", true), "resolve_cuda_agg_bco empty/true -> true");
    static_assert(!resolve_cuda_agg_bco_env("0", true), "resolve_cuda_agg_bco '0'/true -> false");
    static_assert(!resolve_cuda_agg_bco_env("off", true), "resolve_cuda_agg_bco 'off'/true -> false");
    static_assert(!resolve_cuda_agg_bco_env("false", true), "resolve_cuda_agg_bco 'false'/true -> false");
    static_assert(resolve_cuda_agg_bco_env("1", false), "resolve_cuda_agg_bco '1'/false -> true");
    static_assert(resolve_cuda_agg_bco_env("true", false), "resolve_cuda_agg_bco 'true'/false -> true");
    check(!parse_cuda_agg_bco_env(nullptr), "cuda_agg_bco nullptr -> false");
    check(!parse_cuda_agg_bco_env(""), "cuda_agg_bco empty -> false");
    check(!parse_cuda_agg_bco_env("0"), "cuda_agg_bco '0' -> false");
    check(!parse_cuda_agg_bco_env("false"), "cuda_agg_bco 'false' -> false");
    check(!parse_cuda_agg_bco_env("off"), "cuda_agg_bco 'off' -> false");
    check(!parse_cuda_agg_bco_env("no"), "cuda_agg_bco 'no' -> false");
    check(!parse_cuda_agg_bco_env("2"), "cuda_agg_bco '2' -> false");
    check(!parse_cuda_agg_bco_env(" 1"), "cuda_agg_bco ' 1' -> false");
    check(!parse_cuda_agg_bco_env("1 "), "cuda_agg_bco '1 ' -> false");
    check(parse_cuda_agg_bco_env("1"), "cuda_agg_bco '1' -> true");
    check(parse_cuda_agg_bco_env("true"), "cuda_agg_bco 'true' -> true");
    check(parse_cuda_agg_bco_env("TRUE"), "cuda_agg_bco 'TRUE' -> true");
    check(parse_cuda_agg_bco_env("on"), "cuda_agg_bco 'on' -> true");
    check(parse_cuda_agg_bco_env("ON"), "cuda_agg_bco 'ON' -> true");
    check(parse_cuda_agg_bco_env("yes"), "cuda_agg_bco 'yes' -> true");
    check(parse_cuda_agg_bco_env("Yes"), "cuda_agg_bco 'Yes' -> true");

    check(!resolve_cuda_agg_bco_env(nullptr, false), "resolve_cuda_agg_bco runtime nullptr/false");
    check(resolve_cuda_agg_bco_env(nullptr, true), "resolve_cuda_agg_bco runtime nullptr/true");
    check(!resolve_cuda_agg_bco_env("", false), "resolve_cuda_agg_bco runtime ''/false");
    check(resolve_cuda_agg_bco_env("", true), "resolve_cuda_agg_bco runtime ''/true");
    for (const char* f : {"0", "false", "FALSE", "off", "OFF", "no", "NO", "2", " 1", "1 "}) {
        check(!resolve_cuda_agg_bco_env(f, true), "resolve_cuda_agg_bco falsy overrides tier_default=true");
        check(!resolve_cuda_agg_bco_env(f, false), "resolve_cuda_agg_bco falsy stays false");
    }
    for (const char* t : {"1", "true", "TRUE", "True", "on", "ON", "yes", "Yes", "YES"}) {
        check(resolve_cuda_agg_bco_env(t, false), "resolve_cuda_agg_bco truthy overrides tier_default=false");
        check(resolve_cuda_agg_bco_env(t, true), "resolve_cuda_agg_bco truthy stays true");
    }

    // Construct env key indirectly so tools/settings_register.py attributes only cuda_moe_agg.hpp.
    const std::string bco_key = std::string("STRATA_POLY_") + "CUDA_AGG_BCO";
    const auto set_bco_env = [&](const char* v) -> bool {
#ifdef _WIN32
        return _putenv_s(bco_key.c_str(), v ? v : "") == 0;
#else
        return v ? (setenv(bco_key.c_str(), v, 1) == 0) : (unsetenv(bco_key.c_str()) == 0);
#endif
    };
    const char* orig_bco_raw = std::getenv(bco_key.c_str());
    const bool had_orig_bco = (orig_bco_raw != nullptr);
    const std::string orig_bco_val = had_orig_bco ? std::string(orig_bco_raw) : std::string();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    constexpr bool kExpectCudaOnlyTier = true;
#else
    constexpr bool kExpectCudaOnlyTier = false;
#endif
    strata::poly::cuda_detail::reset_active_cuda_tier_defaults();
    check(set_bco_env(nullptr) && !cuda_agg_bco_enabled(), "cuda_agg_bco unset -> false (baseline default OFF)");
    check(set_bco_env("") && !cuda_agg_bco_enabled(), "cuda_agg_bco '' -> false");
    check(set_bco_env("0") && !cuda_agg_bco_enabled(), "cuda_agg_bco '0' -> false");
    check(set_bco_env("off") && !cuda_agg_bco_enabled(), "cuda_agg_bco 'off' -> false");
    check(set_bco_env("1") && (cuda_agg_bco_enabled() == kExpectCudaHipBcast),
          "cuda_agg_bco '1' -> true on CUDA/HIP, false on Metal/SYCL");
    check(set_bco_env("TRUE") && (cuda_agg_bco_enabled() == kExpectCudaHipBcast),
          "cuda_agg_bco 'TRUE' -> true on CUDA/HIP, false on Metal/SYCL");
    check(set_bco_env("0") && !cuda_agg_bco_enabled(), "cuda_agg_bco reset '0' -> false");

    // Active tier snapshot override (e.g. sm120-8g-wddm-32g): CUDA inherits tier default when env is unset/empty,
    // explicit falsy env overrides ON->OFF, HIP stays explicit env-only, Metal/SYCL stays false.
    {
        strata::poly::cuda_detail::CudaTierDefaults tier_on{};
        tier_on.cuda_agg_bco = true;
        strata::poly::cuda_detail::set_active_cuda_tier_defaults(tier_on);
        check(set_bco_env(nullptr) && (cuda_agg_bco_enabled() == kExpectCudaOnlyTier),
              "cuda_agg_bco tier_on + unset -> true on CUDA, false on HIP/Metal/SYCL");
        check(set_bco_env("") && (cuda_agg_bco_enabled() == kExpectCudaOnlyTier),
              "cuda_agg_bco tier_on + '' -> true on CUDA, false on HIP/Metal/SYCL");
        check(set_bco_env("0") && !cuda_agg_bco_enabled(), "cuda_agg_bco tier_on + '0' -> false");
        check(set_bco_env("off") && !cuda_agg_bco_enabled(), "cuda_agg_bco tier_on + 'off' -> false");
        check(set_bco_env("false") && !cuda_agg_bco_enabled(), "cuda_agg_bco tier_on + 'false' -> false");
        check(set_bco_env("1") && (cuda_agg_bco_enabled() == kExpectCudaHipBcast),
              "cuda_agg_bco tier_on + '1' -> true on CUDA/HIP, false on Metal/SYCL");
        strata::poly::cuda_detail::reset_active_cuda_tier_defaults();
        check(set_bco_env(nullptr) && !cuda_agg_bco_enabled(),
              "cuda_agg_bco after tier reset + unset -> false");
    }
    (void) set_bco_env(had_orig_bco ? orig_bco_val.c_str() : nullptr);

    // RingStagePipe async lookahead gate: all 8 combinations of (eligible, pending, in_flight < cap)
    check(cuda_agg_ring_can_kick_async(true, false, 0, 2), "can_kick: eligible & idle & 0<2 -> true");
    check(cuda_agg_ring_can_kick_async(true, false, 1, 2), "can_kick: eligible & idle & 1<2 -> true");
    check(!cuda_agg_ring_can_kick_async(true, false, 2, 2), "can_kick: eligible & idle & 2==2 -> false");
    check(!cuda_agg_ring_can_kick_async(true, false, 3, 2), "can_kick: eligible & idle & 3>2 -> false");
    check(!cuda_agg_ring_can_kick_async(true, true, 0, 2), "can_kick: eligible & pending & 0<2 -> false");
    check(!cuda_agg_ring_can_kick_async(true, true, 2, 2), "can_kick: eligible & pending & 2==2 -> false");
    check(!cuda_agg_ring_can_kick_async(false, false, 0, 2), "can_kick: ineligible & idle & 0<2 -> false");
    check(!cuda_agg_ring_can_kick_async(false, false, 2, 2), "can_kick: ineligible & idle & 2==2 -> false");
    check(!cuda_agg_ring_can_kick_async(false, true, 0, 2), "can_kick: ineligible & pending & 0<2 -> false");
    check(!cuda_agg_ring_can_kick_async(false, true, 2, 2), "can_kick: ineligible & pending & 2==2 -> false");

    // STRATA_POLY_CUDA_AGG_RING_STAGE_CAP_MIB parser (0/unset=off, auto=192, [64, 1024] MiB clamped)
    using strata::poly::kCudaAggRingStageCapAutoMib;
    using strata::poly::kCudaAggRingStageCapMaxMib;
    using strata::poly::kCudaAggRingStageCapMinMib;
    using strata::poly::parse_cuda_agg_ring_stage_cap_mib;
    check(kCudaAggRingStageCapAutoMib == 192 && kCudaAggRingStageCapMinMib == 64 && kCudaAggRingStageCapMaxMib == 1024,
          "ring_stage_cap_mib constants");
    check(parse_cuda_agg_ring_stage_cap_mib(nullptr) == 0, "ring_stage_cap_mib nullptr -> 0");
    check(parse_cuda_agg_ring_stage_cap_mib("") == 0, "ring_stage_cap_mib empty -> 0");
    check(parse_cuda_agg_ring_stage_cap_mib("0") == 0, "ring_stage_cap_mib '0' -> 0");
    check(parse_cuda_agg_ring_stage_cap_mib("00") == 0, "ring_stage_cap_mib '00' -> 0");
    check(parse_cuda_agg_ring_stage_cap_mib("auto") == 192, "ring_stage_cap_mib 'auto' -> 192");
    check(parse_cuda_agg_ring_stage_cap_mib("AUTO") == 192, "ring_stage_cap_mib 'AUTO' -> 192");
    check(parse_cuda_agg_ring_stage_cap_mib("Auto") == 192, "ring_stage_cap_mib 'Auto' -> 192");
    check(parse_cuda_agg_ring_stage_cap_mib("1") == 64, "ring_stage_cap_mib '1' clamped -> 64");
    check(parse_cuda_agg_ring_stage_cap_mib("32") == 64, "ring_stage_cap_mib '32' clamped -> 64");
    check(parse_cuda_agg_ring_stage_cap_mib("63") == 64, "ring_stage_cap_mib '63' clamped -> 64");
    check(parse_cuda_agg_ring_stage_cap_mib("64") == 64, "ring_stage_cap_mib '64' -> 64");
    check(parse_cuda_agg_ring_stage_cap_mib("128") == 128, "ring_stage_cap_mib '128' -> 128");
    check(parse_cuda_agg_ring_stage_cap_mib("192") == 192, "ring_stage_cap_mib '192' -> 192");
    check(parse_cuda_agg_ring_stage_cap_mib("256") == 256, "ring_stage_cap_mib '256' -> 256");
    check(parse_cuda_agg_ring_stage_cap_mib("1024") == 1024, "ring_stage_cap_mib '1024' -> 1024");
    check(parse_cuda_agg_ring_stage_cap_mib("1025") == 1024, "ring_stage_cap_mib '1025' clamped -> 1024");
    check(parse_cuda_agg_ring_stage_cap_mib("4096") == 1024, "ring_stage_cap_mib '4096' clamped -> 1024");
    check(parse_cuda_agg_ring_stage_cap_mib("999999999999999999999999") == 1024,
          "ring_stage_cap_mib huge digits clamped -> 1024");
    check(parse_cuda_agg_ring_stage_cap_mib("999999999999999999999999abc") == 0,
          "ring_stage_cap_mib huge digits + garbage -> 0");
    check(parse_cuda_agg_ring_stage_cap_mib("off") == 0, "ring_stage_cap_mib 'off' -> 0");
    check(parse_cuda_agg_ring_stage_cap_mib("abc") == 0, "ring_stage_cap_mib 'abc' -> 0");
    check(parse_cuda_agg_ring_stage_cap_mib("-192") == 0, "ring_stage_cap_mib '-192' -> 0");
    check(parse_cuda_agg_ring_stage_cap_mib("+192") == 0, "ring_stage_cap_mib '+192' -> 0");
    check(parse_cuda_agg_ring_stage_cap_mib("192m") == 0, "ring_stage_cap_mib trailing garbage -> 0");
    check(parse_cuda_agg_ring_stage_cap_mib(" 192") == 0, "ring_stage_cap_mib leading space -> 0");
    check(parse_cuda_agg_ring_stage_cap_mib("192 ") == 0, "ring_stage_cap_mib trailing space -> 0");
    check(parse_cuda_agg_ring_stage_cap_mib(" auto") == 0, "ring_stage_cap_mib leading space auto -> 0");
    check(parse_cuda_agg_ring_stage_cap_mib("auto ") == 0, "ring_stage_cap_mib trailing space auto -> 0");
}

void test_window_partitioning() {
    using namespace strata::poly;

    // Empty / null
    check(partition_cuda_agg_windows(nullptr, 4).empty(), "null pack_m -> empty");
    int dummy = 1024;
    check(partition_cuda_agg_windows(&dummy, 0).empty(), "n_packs=0 -> empty");

    // 4K: 4 x 1024 -> 1 window
    {
        const int pm[4] = {1024, 1024, 1024, 1024};
        const auto wins = partition_cuda_agg_windows(pm, 4);
        check(wins.size() == 1, "4x1024 -> 1 window");
        check(wins[0].p0 == 0 && wins[0].p1 == 4 && wins[0].tokens == 4096, "4x1024 window bounds");
    }

    // HTTP 4K chat prompt with trailing 5-token turn_at mark: 5 packs -> single window (Case A!)
    {
        const int pm[5] = {1024, 1024, 1024, 916, 5};
        const auto wins = partition_cuda_agg_windows(pm, 5);
        check(wins.size() == 1, "HTTP 4K 5-pack chat prompt -> 1 window");
        check(wins[0].p0 == 0 && wins[0].p1 == 5 && wins[0].tokens == 3993, "HTTP 4K 5-pack bounds");
    }

    // 7-pack mark split: 7 x 512 -> 2 windows, each <= 6 packs & <= 4096 tokens
    {
        const int pm[7] = {512, 512, 512, 512, 512, 512, 512};
        const auto wins = partition_cuda_agg_windows(pm, 7);
        check(wins.size() == 2, "7x512 -> 2 windows");
        check(wins[0].p0 == 0 && wins[0].p1 == 6 && wins[0].tokens == 3072, "7x512 win0");
        check(wins[1].p0 == 6 && wins[1].p1 == 7 && wins[1].tokens == 512, "7x512 win1");
        for (const auto& w : wins) {
            check(w.p1 - w.p0 <= kCudaAggMaxPacksPerWin && w.tokens <= kCudaAggMaxWindow,
                  "7x512 respects pack & token caps");
        }
    }

    // 64K: 64 x 1024 -> 16 windows
    {
        std::vector<int> pm(64, 1024);
        const auto wins = partition_cuda_agg_windows(pm.data(), 64);
        check(wins.size() == 16, "64x1024 -> 16 windows");
        int covered = 0;
        for (size_t i = 0; i < wins.size(); ++i) {
            check(wins[i].p0 == static_cast<int>(i * 4) && wins[i].p1 == static_cast<int>((i + 1) * 4),
                  "64x1024 window range");
            check(wins[i].tokens == 4096, "64x1024 window tokens");
            covered += wins[i].tokens;
        }
        check(covered == 65536, "64x1024 total covered");
    }

    // Oversized single pack (> 4096) forms its own 1-pack window
    {
        const int pm[4] = {1024, 5000, 1024, 1024};
        const auto wins = partition_cuda_agg_windows(pm, 4);
        check(wins.size() == 3, "oversized pack -> 3 windows");
        check(wins[0].p0 == 0 && wins[0].p1 == 1 && wins[0].tokens == 1024, "oversized win0");
        check(wins[1].p0 == 1 && wins[1].p1 == 2 && wins[1].tokens == 5000, "oversized win1");
        check(wins[2].p0 == 2 && wins[2].p1 == 4 && wins[2].tokens == 2048, "oversized win2");
    }

    // Window-Outer multi-pack partitioning with 768-token packs at W=8192 and W=12288 (32K=43 packs, 64K=84 packs)
    const auto verify_win_outer_partition = [&](int n_packs, int pack_tokens, int tail_tokens, int W,
                                                int expected_full_packs) {
        std::vector<int> pm(static_cast<size_t>(n_packs), pack_tokens);
        if (tail_tokens > 0 && n_packs > 0) pm.back() = tail_tokens;
        int expected_total = 0;
        for (int m : pm) expected_total += m;
        const int max_packs = std::max(kCudaAggMaxPacksPerWin, (W + 255) / 256);
        const auto wins = partition_cuda_agg_windows(pm.data(), n_packs, W, max_packs);
        check(!wins.empty(), "win_outer partition non-empty");
        check(wins.front().p0 == 0 && wins.back().p1 == n_packs, "win_outer exact pack coverage [0, n_packs)");
        int covered_tokens = 0;
        int covered_packs = 0;
        for (size_t i = 0; i < wins.size(); ++i) {
            const auto& w = wins[i];
            if (i > 0) check(w.p0 == wins[i - 1].p1, "win_outer windows contiguous");
            const int wp = w.p1 - w.p0;
            check(wp >= 1 && wp <= max_packs, "win_outer pack count within [1, max_packs]");
            check(w.tokens > 0 && w.tokens <= W, "win_outer token count within (0, W]");
            int sum_w = 0;
            for (int p = w.p0; p < w.p1; ++p) sum_w += pm[static_cast<size_t>(p)];
            check(sum_w == w.tokens, "win_outer window token sum exact");
            if (i + 1 < wins.size()) {
                check(wp == expected_full_packs, "win_outer full window packs exact");
            }
            covered_tokens += w.tokens;
            covered_packs += wp;
        }
        check(covered_tokens == expected_total, "win_outer total tokens conserved");
        check(covered_packs == n_packs, "win_outer total packs conserved");
    };
    // 32K (43 packs of 768, last pack 512 -> 32768 tokens) at W=8192 (10 packs/win = 7680) and W=12288 (16 packs/win)
    verify_win_outer_partition(43, 768, 512, 8192, 10);
    verify_win_outer_partition(43, 768, 512, 12288, 16);
    // 64K (84 packs of 768 -> 64512 tokens) at W=8192 (10 packs/win) and W=12288 (16 packs/win)
    verify_win_outer_partition(84, 768, 768, 8192, 10);
    verify_win_outer_partition(84, 768, 768, 12288, 16);
}

void test_ring_stage_chunks() {
    using namespace strata::poly;

    // Edge cases: empty / invalid
    check(plan_cuda_agg_ring_chunks(0, 64).empty(), "ring chunks n_ahead=0 -> empty");
    check(plan_cuda_agg_ring_chunks(-5, 64).empty(), "ring chunks n_ahead<0 -> empty");
    check(plan_cuda_agg_ring_chunks(100, 0).empty(), "ring chunks per_slot=0 -> empty");
    check(plan_cuda_agg_ring_chunks(100, -1).empty(), "ring chunks per_slot<0 -> empty");

    // n_ahead = 1
    {
        const auto ch = plan_cuda_agg_ring_chunks(1, 1);
        check(ch.size() == 1 && ch[0].offset == 0 && ch[0].count == 1, "ring chunks (1, 1)");
        const auto ch2 = plan_cuda_agg_ring_chunks(1, 64);
        check(ch2.size() == 1 && ch2[0].offset == 0 && ch2[0].count == 1, "ring chunks (1, 64)");
    }

    // n_ahead = 199, per_slot = 56 -> 4 balanced chunks: 50, 50, 50, 49 (no tiny trailing crumb!)
    {
        const auto ch = plan_cuda_agg_ring_chunks(199, 56);
        check(ch.size() == 4, "ring chunks (199, 56) -> 4 chunks");
        check(ch[0].offset == 0 && ch[0].count == 50, "ring chunks (199, 56) c0");
        check(ch[1].offset == 50 && ch[1].count == 50, "ring chunks (199, 56) c1");
        check(ch[2].offset == 100 && ch[2].count == 50, "ring chunks (199, 56) c2");
        check(ch[3].offset == 150 && ch[3].count == 49, "ring chunks (199, 56) c3");
    }

    // n_ahead = 256, per_slot = 64 -> 4 exact chunks of 64
    {
        const auto ch = plan_cuda_agg_ring_chunks(256, 64);
        check(ch.size() == 4, "ring chunks (256, 64) -> 4 chunks");
        for (int i = 0; i < 4; ++i) {
            check(ch[static_cast<size_t>(i)].offset == i * 64 && ch[static_cast<size_t>(i)].count == 64,
                  "ring chunks (256, 64) exact");
        }
    }

    // Exhaustive sweep: balance (max - min <= 1), <= per_slot, contiguous [0, n_ahead), exact count
    bool sweep_ok = true;
    for (int n_ahead = 1; n_ahead <= 260; ++n_ahead) {
        for (int per_slot = 1; per_slot <= 70; ++per_slot) {
            const auto ch = plan_cuda_agg_ring_chunks(n_ahead, per_slot);
            const int expect_c = (n_ahead + per_slot - 1) / per_slot;
            if (static_cast<int>(ch.size()) != expect_c) {
                sweep_ok = false;
                break;
            }
            int off = 0;
            int mn = n_ahead + 1;
            int mx = 0;
            for (const auto& c : ch) {
                if (c.offset != off || c.count <= 0 || c.count > per_slot) {
                    sweep_ok = false;
                    break;
                }
                off += c.count;
                mn = std::min(mn, c.count);
                mx = std::max(mx, c.count);
            }
            if (off != n_ahead || (mx - mn) > 1) {
                sweep_ok = false;
                break;
            }
        }
        if (!sweep_ok) break;
    }
    check(sweep_ok, "ring chunks exhaustive sweep n_ahead=[1..260] x per_slot=[1..70] balanced & exact");

    // Slot stride & per_slot math: strictly inside [s * stride, (s + 1) * stride) and K * stride <= stage_bytes
    const size_t gu_step = 1179648u;  // 1024 * 1152 bytes (256B aligned)
    const size_t d_bytes = 589824u;   // 2048 * 288 bytes
    const size_t stage_bytes = size_t(338) << 20;
    check(cuda_agg_ring_slot_stride(stage_bytes, 1) == 0, "slot_stride k=1 -> 0");
    check(cuda_agg_ring_slot_stride(stage_bytes, 5) == 0, "slot_stride k=5 -> 0");
    check(cuda_agg_ring_per_slot(512, gu_step, d_bytes, 256) == 0, "per_slot tiny stride -> 0");
    for (int K = 2; K <= kCudaAggRingStageMax; ++K) {
        const size_t stride = cuda_agg_ring_slot_stride(stage_bytes, K);
        const int per = cuda_agg_ring_per_slot(stride, gu_step, d_bytes, 256);
        check(stride > 0 && (stride % 256u) == 0 && stride * static_cast<size_t>(K) <= stage_bytes,
              "ring slot_stride 256B aligned and K*stride <= stage_bytes");
        check(per >= 1, "ring per_slot >= 1 for 338 MiB stage");
        const size_t down_at = cuda_agg_align_up(static_cast<size_t>(per) * gu_step, 256u);
        const size_t end_bytes = down_at + static_cast<size_t>(per) * d_bytes + 256u;
        check(end_bytes <= stride, "ring per_slot write + down pad + kTail strictly fits in slot_stride");
    }

    // Exhaustive FIFO ring state-machine simulation for K in {2, 3, 4} across mixed chunk counts,
    // non-ring layers, and overflow layers: verify strict RAW/WAR & single-pending-event alternation.
    bool pipe_ok = true;
    for (int K = 2; K <= kCudaAggRingStageMax; ++K) {
        struct LayerSpec {
            int n_ahead;
            int per_slot;
            bool ring_ok;
            bool has_overflow;
        };
        const std::vector<LayerSpec> layers = {
            {0, 50, true, false},    // 0 cold experts, lookahead into L1
            {199, 56, true, false},  // 4 chunks
            {20, 56, true, false},   // 1 chunk (< K)
            {170, 56, true, true},   // 4 chunks + overflow
            {150, 56, true, false},  // post-overflow resume
            {100, 0, false, false},  // non-ring layer
            {256, 64, true, false},  // 4 chunks
            {300, 45, true, false},  // 7 chunks
            {0, 50, true, false},    // final layer 0 chunks
        };
        const int nL = static_cast<int>(layers.size());
        struct SlotEntry {
            int il = -1;
            int ci = -1;
            int slot = -1;
            int off = 0;
            int cnt = 0;
        };
        int next_slot = 0;
        int in_flight = 0;
        bool slot_used[kCudaAggRingStageMax] = {};
        bool slot_busy[kCudaAggRingStageMax] = {};
        bool ready_pending[kCudaAggRingStageMax] = {};
        bool free_recorded[kCudaAggRingStageMax] = {};
        std::vector<uint8_t> planned(static_cast<size_t>(nL), 0u);
        std::vector<std::vector<CudaAggRingChunk>> lchunks(static_cast<size_t>(nL));
        std::vector<int> enqueued(static_cast<size_t>(nL), 0);
        std::vector<std::vector<SlotEntry>> queued(static_cast<size_t>(nL));

        auto ensure_planned = [&](int il) {
            if (planned[static_cast<size_t>(il)]) return;
            lchunks[static_cast<size_t>(il)] =
                plan_cuda_agg_ring_chunks(layers[static_cast<size_t>(il)].n_ahead,
                                          layers[static_cast<size_t>(il)].per_slot);
            enqueued[static_cast<size_t>(il)] = 0;
            queued[static_cast<size_t>(il)].clear();
            planned[static_cast<size_t>(il)] = 1u;
        };
        auto can_enq = [&]() { return in_flight < K && !slot_busy[next_slot % K]; };
        auto enq_next = [&](int target_il) -> bool {
            if (target_il < 0 || target_il >= nL || !layers[static_cast<size_t>(target_il)].ring_ok) return false;
            ensure_planned(target_il);
            const int idx = enqueued[static_cast<size_t>(target_il)];
            const auto& ch = lchunks[static_cast<size_t>(target_il)];
            if (idx >= static_cast<int>(ch.size()) || !can_enq()) return false;
            const int s = next_slot % K;
            if (slot_busy[s] || ready_pending[s]) {
                pipe_ok = false;
                return false;
            }
            if (slot_used[s] && !free_recorded[s]) {
                pipe_ok = false;
                return false;
            }
            free_recorded[s] = false;  // consumed by up_ wait
            ready_pending[s] = true;   // recorded on up_
            slot_busy[s] = true;
            ++next_slot;
            ++in_flight;
            queued[static_cast<size_t>(target_il)].push_back(
                {target_il, idx, s, ch[static_cast<size_t>(idx)].offset, ch[static_cast<size_t>(idx)].count});
            ++enqueued[static_cast<size_t>(target_il)];
            return true;
        };
        auto fill_la = [&](int cur_il, int next_il) {
            while (in_flight < K && can_enq()) {
                if (enq_next(cur_il)) continue;
                if (next_il >= 0 && enq_next(next_il)) continue;
                break;
            }
        };
        auto reset_all = [&]() {
            in_flight = 0;
            next_slot = 0;
            for (int s = 0; s < kCudaAggRingStageMax; ++s) {
                slot_used[s] = false;
                slot_busy[s] = false;
                ready_pending[s] = false;
                free_recorded[s] = false;
            }
            for (int j = 0; j < nL; ++j) {
                queued[static_cast<size_t>(j)].clear();
                enqueued[static_cast<size_t>(j)] = 0;
                planned[static_cast<size_t>(j)] = 0u;
                lchunks[static_cast<size_t>(j)].clear();
            }
        };

        for (int il = 0; il < nL && pipe_ok; ++il) {
            if (!layers[static_cast<size_t>(il)].ring_ok) {
                if (in_flight != 0) pipe_ok = false;
                reset_all();
                continue;
            }
            ensure_planned(il);
            const int want_init = std::min(static_cast<int>(lchunks[static_cast<size_t>(il)].size()), K - 1);
            while (enqueued[static_cast<size_t>(il)] < want_init && can_enq()) enq_next(il);

            const int next_il =
                (il + 1 < nL && layers[static_cast<size_t>(il + 1)].ring_ok) ? (il + 1) : -1;
            const bool ov = layers[static_cast<size_t>(il)].has_overflow;
            fill_la(il, ov ? -1 : next_il);

            const int num_chunks = static_cast<int>(lchunks[static_cast<size_t>(il)].size());
            int covered = 0;
            for (int ci = 0; ci < num_chunks && pipe_ok; ++ci) {
                while (enqueued[static_cast<size_t>(il)] <= ci) {
                    if (!enq_next(il)) pipe_ok = false;
                }
                fill_la(il, ov ? -1 : next_il);
                const SlotEntry cur = queued[static_cast<size_t>(il)][static_cast<size_t>(ci)];
                if (cur.il != il || cur.ci != ci || cur.off != covered || !ready_pending[cur.slot] ||
                    !slot_busy[cur.slot]) {
                    pipe_ok = false;
                    break;
                }
                ready_pending[cur.slot] = false;
                free_recorded[cur.slot] = true;
                slot_busy[cur.slot] = false;
                slot_used[cur.slot] = true;
                --in_flight;
                covered += cur.cnt;
                fill_la(il, ov ? -1 : next_il);
            }
            if (covered != layers[static_cast<size_t>(il)].n_ahead) pipe_ok = false;
            if (ov) {
                if (in_flight != 0) pipe_ok = false;
                reset_all();
            }
            queued[static_cast<size_t>(il)].clear();
        }
        if (in_flight != 0) pipe_ok = false;
    }
    check(pipe_ok, "ring stage FIFO pipe state-machine invariants across K=2..4, 0-chunk, overflow, and non-ring layers");
}

void test_balanced_window_partitioning() {
    using namespace strata::poly;

    // Empty / null
    check(partition_cuda_agg_windows_balanced(nullptr, 4).empty(), "balanced null -> empty");
    int dummy = 1024;
    check(partition_cuda_agg_windows_balanced(&dummy, 0).empty(), "balanced n_packs=0 -> empty");

    auto verify_balanced = [&](const std::vector<int>& pm, int max_w, int max_p, const char* label) {
        const int n_packs = static_cast<int>(pm.size());
        const auto gr = partition_cuda_agg_windows(pm.data(), n_packs, max_w, max_p);
        const auto ba = partition_cuda_agg_windows_balanced(pm.data(), n_packs, max_w, max_p);
        check(ba.size() == gr.size(), label);
        if (ba.empty()) return ba;
        check(ba.front().p0 == 0 && ba.back().p1 == n_packs, "balanced covers [0, n_packs)");
        int64_t total_in = 0;
        for (int m : pm) total_in += (m > 0 ? m : 0);
        int64_t total_out = 0;
        int gr_max = 0;
        for (const auto& w : gr) gr_max = std::max(gr_max, w.tokens);
        int ba_max = 0;
        for (size_t i = 0; i < ba.size(); ++i) {
            const auto& w = ba[i];
            if (i > 0) check(w.p0 == ba[i - 1].p1, "balanced windows contiguous");
            const int wp = w.p1 - w.p0;
            check(wp >= 1 && wp <= max_p, "balanced pack count within [1, max_packs]");
            int sum = 0;
            for (int p = w.p0; p < w.p1; ++p) sum += (pm[static_cast<size_t>(p)] > 0 ? pm[static_cast<size_t>(p)] : 0);
            check(sum == w.tokens, "balanced window token sum exact");
            check(wp == 1 || w.tokens <= max_w, "balanced multi-pack window <= max_window");
            ba_max = std::max(ba_max, w.tokens);
            total_out += w.tokens;
        }
        check(total_out == total_in, "balanced total tokens conserved");
        check(ba_max <= gr_max, "balanced max window <= greedy max window");
        return ba;
    };

    // 32,957 tokens @ max_window=17408 (42x768 + 701 -> 2 balanced ~16.5K windows)
    {
        std::vector<int> pm(43, 768);
        pm.back() = 701;  // 42*768 + 701 = 32957
        const int max_p = std::max(kCudaAggMaxPacksPerWin, (17408 + 255) / 256);
        const auto wins = verify_balanced(pm, 17408, max_p, "32,957 (768p) @ 17408 -> 2 windows");
        check(wins.size() == 2, "32,957 (768p) @ 17408 exact 2 windows");
        check(wins[0].tokens == 16128 && wins[1].tokens == 16829, "32,957 (768p) @ 17408 balanced 16128 / 16829");
    }

    // 32,957 tokens @ max_window=17408 (32x1024 + 189 -> 2 balanced ~16.5K windows)
    {
        std::vector<int> pm(33, 1024);
        pm.back() = 189;  // 32*1024 + 189 = 32957
        const int max_p = std::max(kCudaAggMaxPacksPerWin, (17408 + 255) / 256);
        const auto wins = verify_balanced(pm, 17408, max_p, "32,957 (1024p) @ 17408 -> 2 windows");
        check(wins.size() == 2, "32,957 (1024p) @ 17408 exact 2 windows");
        check(wins[0].tokens == 16384 && wins[1].tokens == 16573, "32,957 (1024p) @ 17408 balanced 16384 / 16573");
    }

    // 64,261 tokens @ max_window=16384 (62x1024 + 773 -> 4 balanced ~16K windows)
    {
        std::vector<int> pm(63, 1024);
        pm.back() = 773;  // 62*1024 + 773 = 64261
        const int max_p = std::max(kCudaAggMaxPacksPerWin, (16384 + 255) / 256);
        const auto wins = verify_balanced(pm, 16384, max_p, "64,261 (1024p) @ 16384 -> 4 windows");
        check(wins.size() == 4, "64,261 (1024p) @ 16384 exact 4 windows");
        for (const auto& w : wins) {
            check(w.tokens >= 15360 && w.tokens <= 16384, "64,261 (1024p) @ 16384 every window ~16K");
        }
    }

    // 64,261 tokens @ max_window=16384 (83x768 + 517 -> 4 balanced ~16K windows)
    {
        std::vector<int> pm(84, 768);
        pm.back() = 517;  // 83*768 + 517 = 64261
        const int max_p = std::max(kCudaAggMaxPacksPerWin, (16384 + 255) / 256);
        const auto wins = verify_balanced(pm, 16384, max_p, "64,261 (768p) @ 16384 -> 4 windows");
        check(wins.size() == 4, "64,261 (768p) @ 16384 exact 4 windows");
        for (const auto& w : wins) {
            check(w.tokens >= 15360 && w.tokens <= 16384, "64,261 (768p) @ 16384 every window ~16K");
        }
    }

    // Multi-hop balance: 13 x 1000 @ max_window=4000 -> [3000, 3000, 3000, 4000] (no 1000-token tail crumb)
    {
        std::vector<int> pm(13, 1000);
        const auto wins = verify_balanced(pm, 4000, 6, "13x1000 @ 4000 -> 4 windows");
        check(wins.size() == 4, "13x1000 @ 4000 exact 4 windows");
        int mn = 4000;
        for (const auto& w : wins) mn = std::min(mn, w.tokens);
        check(mn == 3000, "13x1000 @ 4000 balanced min=3000 (no 1000 crumb)");
    }

    // Oversized single pack (> max_window)
    {
        const auto wins = verify_balanced({1024, 5000, 1024, 1024}, 4096, 6, "balanced oversized pack");
        check(wins.size() == 3 && wins[1].p0 == 1 && wins[1].p1 == 2 && wins[1].tokens == 5000,
              "balanced oversized pack stays solo 1-pack window");
    }

    // max_packs cap enforced cleanly
    {
        std::vector<int> pm(13, 512);
        const auto wins = verify_balanced(pm, 4096, 4, "balanced max_packs=4 cap");
        check(wins.size() == 4, "13x512 max_packs=4 -> 4 windows");
        int mn_p = 13, mx_p = 0;
        for (const auto& w : wins) {
            mn_p = std::min(mn_p, w.p1 - w.p0);
            mx_p = std::max(mx_p, w.p1 - w.p0);
        }
        check(mn_p == 3 && mx_p == 4, "13x512 max_packs=4 balanced 3..4 packs per window");
    }

    // Multi-sequence BCO locality cases @ max_window=17408:
    // - 2x8K (8 + 8 = 16 packs of 1024 -> 16384 <= 17408) shares 1 single window across both sequences.
    // - 2x32K Wave 1 (17 + 17 = 34 packs of 1024 -> 34816) splits cleanly at [0, 17) and [17, 34).
    // - 2x32K Wave 2 (16x1024+164 + 16x1024+263 = 33195) splits cleanly at [0, 17) and [17, 34).
    // - 2x10K (10 + 10 = 20 packs of 1024 -> 20480) splits cleanly at [0, 10) and [10, 20).
    {
        const int max_p = std::max(kCudaAggMaxPacksPerWin, (17408 + 255) / 256);
        {
            std::vector<int> pm(16, 1024);
            const auto wins = verify_balanced(pm, 17408, max_p, "BCO 2x8K @ 17408 -> 1 shared window");
            check(wins.size() == 1 && wins[0].p0 == 0 && wins[0].p1 == 16 && wins[0].tokens == 16384,
                  "BCO 2x8K @ 17408 fits in 1 shared window");
        }
        {
            std::vector<int> pm(34, 1024);
            const auto wins = verify_balanced(pm, 17408, max_p, "BCO 2x32K Wave 1 (17+17) @ 17408 -> 2 windows");
            check(wins.size() == 2 && wins[0].p0 == 0 && wins[0].p1 == 17 && wins[0].tokens == 17408 &&
                      wins[1].p0 == 17 && wins[1].p1 == 34 && wins[1].tokens == 17408,
                  "BCO 2x32K Wave 1 splits cleanly on exact seq boundary [0,17) and [17,34)");
        }
        {
            std::vector<int> pm;
            pm.insert(pm.end(), 16, 1024);
            pm.push_back(164);  // seq 0: 16548
            pm.insert(pm.end(), 16, 1024);
            pm.push_back(263);  // seq 1: 16647
            const auto wins = verify_balanced(pm, 17408, max_p, "BCO 2x32K Wave 2 @ 17408 -> 2 windows");
            check(wins.size() == 2 && wins[0].p0 == 0 && wins[0].p1 == 17 && wins[0].tokens == 16548 &&
                      wins[1].p0 == 17 && wins[1].p1 == 34 && wins[1].tokens == 16647,
                  "BCO 2x32K Wave 2 splits cleanly on exact seq boundary [0,17) and [17,34)");
        }
        {
            std::vector<int> pm(20, 1024);
            const auto wins = verify_balanced(pm, 17408, max_p, "BCO 2x10K (10+10) @ 17408 -> 2 windows");
            check(wins.size() == 2 && wins[0].p0 == 0 && wins[0].p1 == 10 && wins[0].tokens == 10240 &&
                      wins[1].p0 == 10 && wins[1].p1 == 20 && wins[1].tokens == 10240,
                  "BCO 2x10K splits cleanly on exact seq boundary [0,10) and [10,20)");
        }
    }

    // Zero-token packs edge cases
    verify_balanced({1000, 0, 1000}, 1000, 2, "balanced zero pack middle");
    verify_balanced({0, 5000, 0}, 4096, 6, "balanced zero packs around oversized");
    verify_balanced({0, 0, 0, 0}, 4096, 2, "balanced all-zero packs");
}

void test_coarse_subbatches() {
    using namespace strata::poly;

    // Empty / zero-count inputs
    check(plan_cuda_agg_subbatches({}, 8192).empty(), "empty entries -> empty subbatches");
    check(plan_cuda_agg_subbatches({{0, 0, 0}, {1, -5, 1}}, 8192).empty(), "zero/neg counts -> empty");
    check(plan_cuda_agg_subbatches({{0, 10, 0}}, 0).empty(), "rr_cap=0 -> empty");

    // Zipf skew + >128 2x ratio guard + <=128 greedy packing + huge expert > rr_cap slicing
    const int rr_cap = 256;
    std::vector<CudaAggExpertEntry> entries = {
        {10, 600, 100},  // > rr_cap: sliced into 256, 256, 88 (3 dedicated sub-batches)
        {3, 240, 30},    // >128: max_rows=240; next 150 exceeds rr_cap (390 > 256)
        {4, 150, 40},    // >128: max_rows=150; next 70 has 150 > 2*70 -> splits!
        {5, 70, 50},     // <=128: packs greedily with 60, 40, 20, 10, 10 (total=210 <= 256)
        {6, 60, 60},
        {8, 40, 80},
        {9, 20, 90},
        {2, 10, 20},
        {1, 10, 10},     // tie-break by expert_id: 1 before 2
    };
    const auto sbs = plan_cuda_agg_subbatches(entries, rr_cap);
    check(!sbs.empty(), "skewed entries produce subbatches");

    std::map<int32_t, std::vector<std::pair<int, int>>> seen;
    int total_rows_out = 0;
    for (const auto& sb : sbs) {
        check(sb.total_rows > 0 && sb.total_rows <= rr_cap, "subbatch total_rows within [1, rr_cap]");
        int sum = 0;
        int mx = 0;
        int mn = rr_cap + 1;
        for (const auto& sl : sb.slices) {
            check(sl.len > 0 && sl.len <= rr_cap, "slice len within [1, rr_cap]");
            sum += sl.len;
            mx = std::max(mx, sl.len);
            mn = std::min(mn, sl.len);
            seen[sl.expert_id].push_back({sl.row_offset, sl.len});
        }
        check(sum == sb.total_rows, "subbatch total_rows matches sum of slices");
        check(mx == sb.max_rows, "subbatch max_rows matches max slice");
        if (mx > 128) {
            check(mx <= 2 * mn, "coarse ratio invariant: max_rows <= 2 * min_rows when max_rows > 128");
        }
        total_rows_out += sum;
    }

    int total_rows_in = 0;
    for (const auto& e : entries) {
        total_rows_in += e.count;
        auto& vec = seen[e.expert_id];
        std::sort(vec.begin(), vec.end());
        int cursor = 0;
        for (const auto& [off, len] : vec) {
            check(off == cursor, "expert slices contiguous from 0");
            cursor += len;
        }
        check(cursor == e.count, "expert total rows 100% preserved");
    }
    check(total_rows_out == total_rows_in, "total rows preserved across all subbatches");

    // Verify huge expert 10 produced 3 dedicated 1-slice subbatches: 256, 256, 88
    check(sbs.size() >= 3 && sbs[0].slices.size() == 1 && sbs[0].slices[0].expert_id == 10 &&
              sbs[0].slices[0].row_offset == 0 && sbs[0].slices[0].len == 256,
          "huge expert chunk 0");
    check(sbs[1].slices.size() == 1 && sbs[1].slices[0].expert_id == 10 && sbs[1].slices[0].row_offset == 256 &&
              sbs[1].slices[0].len == 256,
          "huge expert chunk 1");
    check(sbs[2].slices.size() == 1 && sbs[2].slices[0].expert_id == 10 && sbs[2].slices[0].row_offset == 512 &&
              sbs[2].slices[0].len == 88,
          "huge expert chunk 2");

    // Verify <=128 entries packed into one compact sub-batch with tie-break (1 before 2)
    const auto& last_sb = sbs.back();
    check(last_sb.slices.size() == 6 && last_sb.total_rows == 210 &&
              last_sb.slices[4].expert_id == 1 && last_sb.slices[5].expert_id == 2,
          "<=128 experts packed into 1 sub-batch with expert_id tie-break");

    // Realistic 256-expert 4K window (32,768 total rows, Zipf-skewed, rr_cap=8192) -> compact <= 6 sub-batches!
    std::vector<CudaAggExpertEntry> win4k;
    win4k.reserve(256);
    int rem = 4096 * 8;
    for (int e = 0; e < 256; ++e) {
        const int c = (e < 16) ? 320 : (e < 64) ? 180 : (e < 160) ? 110 : 88;
        const int take = (e == 255) ? std::max(1, rem) : std::min(c, std::max(1, rem - (255 - e)));
        win4k.push_back({e, take, e});
        rem -= take;
    }
    const auto sbs_4k = plan_cuda_agg_subbatches(win4k, 8192);
    check(sbs_4k.size() <= 6, "256-expert 4K window packs into <= 6 sub-batches");
    int sum_4k = 0;
    for (const auto& sb : sbs_4k) {
        check(sb.total_rows <= 8192, "4K window subbatch <= rr_cap");
        int mn = 8192;
        for (const auto& sl : sb.slices) mn = std::min(mn, sl.len);
        if (sb.max_rows > 128) check(sb.max_rows <= 2 * mn, "4K window >128 ratio invariant");
        sum_4k += sb.total_rows;
    }
    check(sum_4k == 4096 * 8, "4K window 100% rows preserved");
}

void test_out_sync_helper() {
    using strata::poly::cuda_agg_needs_out_sync;

    // Non-final turns always need out-sync (D2H + ring slot release).
    check(cuda_agg_needs_out_sync(0, 2, 0, 5), "non-final turn needs out sync");
    check(cuda_agg_needs_out_sync(39, 41, 63, 64), "penultimate turn last pack needs out sync");

    // Final turn with n_packs <= 6: no ring slot is reused on the final turn.
    for (int p = 0; p < 6; ++p) {
        check(!cuda_agg_needs_out_sync(40, 41, p, 6), "final turn n_packs=6 never reuses slots");
    }

    // Final turn with n_packs = 7: pack 0 reuses slot for pack 6; packs 1..6 do not.
    check(cuda_agg_needs_out_sync(0, 1, 0, 7), "final turn n_packs=7 pack 0 needs out sync");
    for (int p = 1; p < 7; ++p) {
        check(!cuda_agg_needs_out_sync(0, 1, p, 7), "final turn n_packs=7 packs 1..6 need no out sync");
    }

    // Final turn with n_packs = 64: packs 0..57 need out sync; packs 58..63 do not.
    check(cuda_agg_needs_out_sync(40, 41, 57, 64), "final turn n_packs=64 pack 57 needs out sync");
    check(!cuda_agg_needs_out_sync(40, 41, 58, 64), "final turn n_packs=64 pack 58 needs no out sync");
}

void test_ring_disjointness_exhaustive() {
    using namespace strata::poly;

    auto verify_ring = [&](const std::vector<int>& pm, int turns, bool mix_non_moe) {
        const int n_packs = static_cast<int>(pm.size());
        const auto wins = partition_cuda_agg_windows(pm.data(), n_packs);
        if (wins.size() <= 1) return;

        const int64_t total_seq = static_cast<int64_t>(turns) * n_packs;
        int64_t next_fetch_seq = 0;
        int64_t d2h_queued_seq = 0;

        int64_t slot_owner[kCudaAggRingSlots];
        bool ev_out_synced[kCudaAggRingSlots];
        for (int s = 0; s < kCudaAggRingSlots; ++s) {
            slot_owner[s] = -1;
            ev_out_synced[s] = true;
        }

        auto kick_fetch = [&](int64_t limit_seq, int cur_turn, int cur_win_p0, bool phase_b) {
            const int64_t cap = std::min(limit_seq, total_seq);
            while (next_fetch_seq < cap) {
                const int fk = static_cast<int>(next_fetch_seq / n_packs);
                const int fp = static_cast<int>(next_fetch_seq % n_packs);
                if (next_fetch_seq >= d2h_queued_seq + kCudaAggRingSlots) break;
                if (phase_b && fk > cur_turn &&
                    !cuda_agg_can_prefetch_next_layer(fp, cur_win_p0, cur_turn, turns)) {
                    break;
                }
                const int s = cuda_agg_ring_slot(fk, n_packs, fp);
                if (!ev_out_synced[s]) {
                    check(false, "ring WAR hazard: rs_ H2D overwrote slot without ev_agg_out_[s] sync");
                    return;
                }
                if (slot_owner[s] >= 0 && slot_owner[s] >= d2h_queued_seq) {
                    check(false, "ring WAR violation: prefetch overwrote active slot");
                    return;
                }
                if (fk > 0) {
                    const int64_t prev_turn_seq = static_cast<int64_t>(fk - 1) * n_packs + fp;
                    if (prev_turn_seq >= d2h_queued_seq) {
                        check(false, "layer-boundary race: H2D(k+1, p) before D2H(k, p)");
                        return;
                    }
                }
                slot_owner[s] = next_fetch_seq;
                ++next_fetch_seq;
            }
        };

        kick_fetch(2, 0, 0, false);
        for (int k = 0; k < turns; ++k) {
            const bool is_non_moe = mix_non_moe && (k == 0 || k == turns - 1 || (k % 5) == 0);
            if (is_non_moe) {
                for (int p = 0; p < n_packs; ++p) {
                    const int64_t cur_seq = static_cast<int64_t>(k) * n_packs + p;
                    const int s = cuda_agg_ring_slot(k, n_packs, p);
                    if (slot_owner[s] != cur_seq) {
                        check(false, "non-MoE turn slot did not hold expected pack");
                        return;
                    }
                    ev_out_synced[s] = false;
                    kick_fetch(cur_seq + 3, k, p, true);
                    if (cuda_agg_needs_out_sync(k, turns, p, n_packs)) {
                        ev_out_synced[s] = true;
                    }
                    d2h_queued_seq = cur_seq + 1;
                    kick_fetch(cur_seq + 3, k, p + 1, false);
                }
                continue;
            }
            for (size_t wi = 0; wi < wins.size(); ++wi) {
                const auto& w = wins[wi];
                const int64_t win_seq0 = static_cast<int64_t>(k) * n_packs + w.p0;
                const int64_t win_seq1 = static_cast<int64_t>(k) * n_packs + w.p1;

                std::set<int> active_slots;
                for (int p = w.p0; p < w.p1; ++p) {
                    const int64_t cur_seq = static_cast<int64_t>(k) * n_packs + p;
                    const int s = cuda_agg_ring_slot(k, n_packs, p);
                    if (slot_owner[s] != cur_seq) {
                        check(false, "Phase A slot did not hold expected pack");
                        return;
                    }
                    ev_out_synced[s] = false;
                    active_slots.insert(s);
                    kick_fetch(std::min(win_seq1, cur_seq + 3), k, w.p0, false);
                }

                const int64_t before_b = next_fetch_seq;
                kick_fetch(std::min(win_seq1 + 2, win_seq0 + kCudaAggRingSlots), k, w.p0, true);
                for (int64_t seq = before_b; seq < next_fetch_seq; ++seq) {
                    const int fk = static_cast<int>(seq / n_packs);
                    const int fp = static_cast<int>(seq % n_packs);
                    const int ps = cuda_agg_ring_slot(fk, n_packs, fp);
                    if (active_slots.count(ps) != 0) {
                        check(false, "Phase B prefetch collided with active window slot");
                        return;
                    }
                }

                for (int p = w.p0; p < w.p1; ++p) {
                    const int64_t cur_seq = static_cast<int64_t>(k) * n_packs + p;
                    const int s = cuda_agg_ring_slot(k, n_packs, p);
                    if (slot_owner[s] != cur_seq) {
                        check(false, "Phase C active slot was clobbered");
                        return;
                    }
                    if (cuda_agg_needs_out_sync(k, turns, p, n_packs)) {
                        ev_out_synced[s] = true;
                    }
                }
                d2h_queued_seq = win_seq1;
                kick_fetch(win_seq1 + 2, k, w.p1, false);
            }
        }
        if (next_fetch_seq != total_seq || d2h_queued_seq != total_seq) {
            check(false, "ring simulation did not process all (turn, pack) pairs");
        }
    };

    // Explicit final-turn WAR verification for n_packs > 6 across turns = 1, 2, 41 (MoE & non-MoE final turns)
    for (int np : {7, 8, 12, 32, 64}) {
        const std::vector<int> pm(static_cast<size_t>(np), 1024);
        for (int t : {1, 2, 41}) {
            verify_ring(pm, t, /*mix_non_moe=*/false);
            verify_ring(pm, t, /*mix_non_moe=*/true);
        }
    }

    // Exhaustively test ALL n_packs in [2..65] and ALL turns in [1..42]
    for (int n_packs = 2; n_packs <= 65; ++n_packs) {
        const std::vector<int> pm(static_cast<size_t>(n_packs), n_packs <= 4 ? 3000 : 1024);
        for (int turns = 1; turns <= 42; ++turns) {
            verify_ring(pm, turns, /*mix_non_moe=*/(turns == 41 || turns == 7));
        }
    }
    // Uneven & full-6-pack window cases (max_packs = 6 with 6-slot ring)
    verify_ring({4096, 1024, 1024, 1024, 1024}, 41, true);
    verify_ring({1024, 4096, 1024, 1024, 1024, 512}, 41, true);
    verify_ring({2048, 2048, 2048}, 41, true);
    verify_ring({600, 600, 600, 600, 600, 600, 1024, 1024, 1024, 1024}, 41, false);
    verify_ring({600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600}, 41, true);
    check(true, "6-slot monotonic ring disjointness + final-turn ev_out_synced across n_packs=[2..65], turns=[1..42]");
}

void test_vram_layout_alignment() {
    using namespace strata::poly;

    const size_t part_floats = 4u * 1024u * 2048u;  // 32 MiB/slot
    const size_t xq_bytes = 4096u * 2048u * 2u + 4096u * 4u;

    // Single-window 4K (4 packs -> 2 extra r slots)
    const auto L4k = compute_cuda_agg_vram_layout(4096, 2048, 4, 8, 256, 8192, 128, xq_bytes,
                                                  /*single_window=*/true, /*n_packs=*/4, part_floats);
    check(L4k.extra_r_slots == 2, "4K single-window extra_r_slots == 2");
    check(L4k.bytes_r == 2u * part_floats * sizeof(float), "4K bytes_r exact");
    check((L4k.off_r % 256) == 0 && (L4k.off_xq % 256) == 0 && (L4k.off_fo % 256) == 0 &&
              (L4k.off_tail % 256) == 0 && (L4k.off_d_ids % 256) == 0 && (L4k.off_d_wts % 256) == 0 &&
              (L4k.off_d_tab % 256) == 0 && (L4k.total_bytes % 256) == 0,
          "4K layout all 256-byte aligned");
    check(L4k.off_r + L4k.bytes_r <= L4k.off_xq &&
              L4k.off_xq + L4k.bytes_xq <= L4k.off_fo &&
              L4k.off_fo + L4k.bytes_fo <= L4k.off_tail &&
              L4k.off_tail + L4k.bytes_tail <= L4k.off_d_ids &&
              L4k.off_d_ids + L4k.bytes_d_ids <= L4k.off_d_wts &&
              L4k.off_d_wts + L4k.bytes_d_wts <= L4k.off_d_tab &&
              L4k.off_d_tab + L4k.bytes_d_tab <= L4k.total_bytes,
          "4K layout sections non-overlapping and contained in total_bytes");
    check(L4k.tab_slot_bytes > 0 && (L4k.tab_slot_bytes % 256) == 0, "tab_slot_bytes > 0 and 256B aligned");
    check(L4k.bytes_d_tab == static_cast<size_t>(kCudaAggTabSlots) * L4k.tab_slot_bytes,
          "bytes_d_tab == kCudaAggTabSlots * tab_slot_bytes");

    // Single-window 2 packs -> 0 extra r slots
    const auto L2p = compute_cuda_agg_vram_layout(2048, 2048, 0, 8, 256, 8192, 128, xq_bytes / 2,
                                                  /*single_window=*/true, /*n_packs=*/2, part_floats);
    check(L2p.extra_r_slots == 0 && L2p.bytes_r == 0 && L2p.bytes_tail == 0,
          "2-pack single-window has 0 extra_r_slots and 0 tail bytes");

    // Multi-window 64K -> 4 extra r slots (kCudaAggRingSlots - 2), off_xn == 0, bytes_xn == 0
    const auto L64k = compute_cuda_agg_vram_layout(4096, 2048, 4, 8, 256, 8192, 128, xq_bytes,
                                                   /*single_window=*/false, /*n_packs=*/64, part_floats);
    check(L64k.extra_r_slots == 4, "multi-window extra_r_slots == 4");
    check(L64k.bytes_r == 4u * part_floats * sizeof(float), "multi-window bytes_r == 4 slots");
    check(L64k.off_xn == 0 && L64k.bytes_xn == 0, "legacy multi-window has off_xn == 0 && bytes_xn == 0");
    check(L64k.total_bytes > L4k.total_bytes, "multi-window total_bytes > 4K total_bytes");

    // Window-Outer with need_xn_buf=false (e.g. W=8192, 8 x 1024 packs, dx_cap=8192 -> reuses dx_)
    const size_t xq_bytes_8k = 8192u * 2048u * 2u + 8192u * 4u;
    const auto Lwo_no_xn = compute_cuda_agg_vram_layout(8192, 2048, 4, 8, 256, 8192, 128, xq_bytes_8k,
                                                        /*single_window=*/false, /*max_win_packs=*/8, part_floats,
                                                        /*win_outer=*/true, /*need_xn_buf=*/false);
    check(Lwo_no_xn.extra_r_slots == 6, "win_outer 8-pack extra_r_slots == max(0, 8 - 2) == 6");
    check(Lwo_no_xn.bytes_r == 6u * part_floats * sizeof(float), "win_outer 8-pack bytes_r exact");
    check(Lwo_no_xn.off_xn == 0 && Lwo_no_xn.bytes_xn == 0, "win_outer need_xn_buf=false -> off_xn==0, bytes_xn==0");
    check((Lwo_no_xn.off_r % 256) == 0 && (Lwo_no_xn.off_xq % 256) == 0 && (Lwo_no_xn.off_fo % 256) == 0 &&
              (Lwo_no_xn.off_tail % 256) == 0 && (Lwo_no_xn.off_d_ids % 256) == 0 &&
              (Lwo_no_xn.off_d_wts % 256) == 0 && (Lwo_no_xn.off_d_tab % 256) == 0 &&
              (Lwo_no_xn.total_bytes % 256) == 0,
          "win_outer need_xn_buf=false all 256-byte aligned");
    check(Lwo_no_xn.off_r + Lwo_no_xn.bytes_r <= Lwo_no_xn.off_xq &&
              Lwo_no_xn.off_xq + Lwo_no_xn.bytes_xq <= Lwo_no_xn.off_fo &&
              Lwo_no_xn.off_fo + Lwo_no_xn.bytes_fo <= Lwo_no_xn.off_tail &&
              Lwo_no_xn.off_tail + Lwo_no_xn.bytes_tail <= Lwo_no_xn.off_d_ids &&
              Lwo_no_xn.off_d_ids + Lwo_no_xn.bytes_d_ids <= Lwo_no_xn.off_d_wts &&
              Lwo_no_xn.off_d_wts + Lwo_no_xn.bytes_d_wts <= Lwo_no_xn.off_d_tab &&
              Lwo_no_xn.off_d_tab + Lwo_no_xn.bytes_d_tab <= Lwo_no_xn.total_bytes,
          "win_outer need_xn_buf=false sections non-overlapping");

    // Window-Outer with need_xn_buf=true (e.g. W=12288, 16 x 768 packs, dx_cap=6144 -> allocates off_xn/bytes_xn)
    const int max_win_12k = 12288;
    const int n_embd = 2048;
    const size_t xq_bytes_12k = static_cast<size_t>(max_win_12k) * static_cast<size_t>(n_embd) * 2u +
                                static_cast<size_t>(max_win_12k) * 4u;
    const auto Lwo_12k_no_xn = compute_cuda_agg_vram_layout(max_win_12k, n_embd, 4, 8, 256, 6144, 128, xq_bytes_12k,
                                                            /*single_window=*/false, /*max_win_packs=*/16, part_floats,
                                                            /*win_outer=*/true, /*need_xn_buf=*/false);
    const auto Lwo_xn = compute_cuda_agg_vram_layout(max_win_12k, n_embd, 4, 8, 256, 6144, 128, xq_bytes_12k,
                                                     /*single_window=*/false, /*max_win_packs=*/16, part_floats,
                                                     /*win_outer=*/true, /*need_xn_buf=*/true);
    const size_t expect_xn_bytes = static_cast<size_t>(max_win_12k) * static_cast<size_t>(n_embd) * sizeof(float);
    check(Lwo_xn.extra_r_slots == 14, "win_outer 16-pack extra_r_slots == max(0, 16 - 2) == 14");
    check(Lwo_xn.bytes_r == 14u * part_floats * sizeof(float), "win_outer 16-pack bytes_r exact");
    check(Lwo_xn.bytes_xn == expect_xn_bytes, "win_outer need_xn_buf=true bytes_xn == max_win*n_embd*4");
    check((Lwo_xn.off_xn % 256) == 0 && (Lwo_xn.total_bytes % 256) == 0, "win_outer off_xn & total_bytes 256B aligned");
    check(Lwo_xn.off_r + Lwo_xn.bytes_r <= Lwo_xn.off_xq &&
              Lwo_xn.off_xq + Lwo_xn.bytes_xq <= Lwo_xn.off_fo &&
              Lwo_xn.off_fo + Lwo_xn.bytes_fo <= Lwo_xn.off_tail &&
              Lwo_xn.off_tail + Lwo_xn.bytes_tail <= Lwo_xn.off_d_ids &&
              Lwo_xn.off_d_ids + Lwo_xn.bytes_d_ids <= Lwo_xn.off_d_wts &&
              Lwo_xn.off_d_wts + Lwo_xn.bytes_d_wts <= Lwo_xn.off_d_tab &&
              Lwo_xn.off_d_tab + Lwo_xn.bytes_d_tab <= Lwo_xn.off_xn &&
              Lwo_xn.off_xn + Lwo_xn.bytes_xn <= Lwo_xn.total_bytes,
          "win_outer need_xn_buf=true all sections non-overlapping and contained in total_bytes");
    check(Lwo_xn.total_bytes >= Lwo_12k_no_xn.total_bytes + expect_xn_bytes,
          "win_outer need_xn_buf=true grows total_bytes by at least bytes_xn");

    // Window-Outer with 2-pack window -> 0 extra_r_slots
    const auto Lwo_2p = compute_cuda_agg_vram_layout(2048, n_embd, 0, 8, 256, 8192, 128, xq_bytes / 2,
                                                     /*single_window=*/false, /*max_win_packs=*/2, part_floats,
                                                     /*win_outer=*/true, /*need_xn_buf=*/false);
    check(Lwo_2p.extra_r_slots == 0 && Lwo_2p.bytes_r == 0 && Lwo_2p.bytes_xn == 0,
          "win_outer 2-pack window has 0 extra_r_slots and 0 bytes_xn");

    // Direct-quant Window-Outer at W=17408 and W=20480: need_xn_buf=false -> bytes_xn==0, 256B aligned, saves W*n_embd*4
    for (int max_w : {17408, 20480}) {
        const int wp = (max_w + 1023) / 1024;
        const size_t xq_w = static_cast<size_t>(max_w) * static_cast<size_t>(n_embd) * 2u +
                            static_cast<size_t>(max_w) * 4u;
        const auto L_no = compute_cuda_agg_vram_layout(max_w, n_embd, 4, 8, 256, 8192, 128, xq_w,
                                                       /*single_window=*/false, wp, part_floats,
                                                       /*win_outer=*/true, /*need_xn_buf=*/false);
        const auto L_yes = compute_cuda_agg_vram_layout(max_w, n_embd, 4, 8, 256, 8192, 128, xq_w,
                                                        /*single_window=*/false, wp, part_floats,
                                                        /*win_outer=*/true, /*need_xn_buf=*/true);
        const size_t xn_saved = static_cast<size_t>(max_w) * static_cast<size_t>(n_embd) * sizeof(float);
        check(L_no.off_xn == 0 && L_no.bytes_xn == 0, "direct-quant win_outer need_xn_buf=false -> bytes_xn==0");
        check((L_no.off_r % 256) == 0 && (L_no.off_xq % 256) == 0 && (L_no.off_fo % 256) == 0 &&
                  (L_no.off_tail % 256) == 0 && (L_no.off_d_ids % 256) == 0 && (L_no.off_d_wts % 256) == 0 &&
                  (L_no.off_d_tab % 256) == 0 && (L_no.total_bytes % 256) == 0,
              "direct-quant win_outer layout all 256-byte aligned");
        check(L_no.off_d_tab + L_no.bytes_d_tab <= L_no.total_bytes,
              "direct-quant win_outer total_bytes covers all sections");
        check(L_yes.total_bytes - L_no.total_bytes >= xn_saved,
              "direct-quant win_outer saves at least max_win_rows * n_embd * 4 bytes");
    }

    // W=2048 Window-Outer reservation max(wo, lo) must never under-reserve below the 4096 Layer-Outer fallback
    {
        const int wo_cap = parse_cuda_agg_win_outer("2048");
        const int rows = 1024;
        const int max_win_rows = 2048;
        const int max_win_packs = 2;
        const int64_t dx_cap = static_cast<int64_t>(rows) * 8;
        const auto xq_for = [&](int w) -> size_t {
            return static_cast<size_t>(w) * static_cast<size_t>(n_embd) * 2u + static_cast<size_t>(w) * 4u;
        };
        const auto lay = compute_cuda_agg_vram_layout(max_win_rows, n_embd, 4, 8, 256, 8192, 128, xq_for(max_win_rows),
                                                      /*single_window=*/false, max_win_packs, part_floats,
                                                      /*win_outer=*/true, /*need_xn_buf=*/false);
        const int most_win_wo = std::max({max_win_rows, kCudaAggMaxWindow, wo_cap, rows});
        const int most_packs = std::max({max_win_packs, (wo_cap + 255) / 256, kCudaAggRingSlots});
        const bool most_need_xn = static_cast<int64_t>(most_win_wo) > dx_cap;
        const auto most_lay_wo = compute_cuda_agg_vram_layout(most_win_wo, n_embd, 4, 8, 256, 8192, 128,
                                                              xq_for(most_win_wo), /*single_window=*/false, most_packs,
                                                              part_floats, /*win_outer=*/true, most_need_xn);
        const int most_win_lo = std::max({max_win_rows, kCudaAggMaxWindow, rows});
        const auto most_lay_lo = compute_cuda_agg_vram_layout(most_win_lo, n_embd, 4, 8, 256, 8192, 128,
                                                              xq_for(most_win_lo), /*single_window=*/false,
                                                              kCudaAggRingSlots, part_floats, /*win_outer=*/false,
                                                              /*need_xn_buf=*/false);
        const size_t reserved_most = std::max({lay.total_bytes, most_lay_wo.total_bytes, most_lay_lo.total_bytes});
        const auto fallback_lo_4k = compute_cuda_agg_vram_layout(kCudaAggMaxWindow, n_embd, 4, 8, 256, 8192, 128,
                                                                 xq_for(kCudaAggMaxWindow), /*single_window=*/false,
                                                                 /*max_win_packs=*/4, part_floats, /*win_outer=*/false,
                                                                 /*need_xn_buf=*/false);
        check(lay.total_bytes < fallback_lo_4k.total_bytes, "W=2048 live layout < 4096 Layer-Outer fallback");
        check(reserved_most >= fallback_lo_4k.total_bytes,
              "W=2048 Window-Outer VA reservation max(wo, lo) >= 4096 Layer-Outer fallback");
    }
}

void test_ring_stage_cap_and_async_return_policy() {
    using namespace strata::poly;

    constexpr size_t kMiB = size_t(1) << 20;
    constexpr size_t kTail = 256u;
    const size_t narrow = 128u * kMiB;
    const size_t nvfp4_gu = 1179648u;   // ~1.125 MiB (256B aligned)
    const size_t nvfp4_dn = 589824u;    // ~0.5625 MiB
    const size_t nvfp4_exp = nvfp4_gu + nvfp4_dn;  // ~1.6875 MiB
    const size_t nvfp4_wide = 256u * nvfp4_exp;    // ~432 MiB full layer
    const size_t iq3s_gu = 851968u;
    const size_t iq3s_dn = 425984u;
    const size_t iq3s_exp = iq3s_gu + iq3s_dn;     // ~1.22 MiB
    const size_t iq3s_wide = 256u * iq3s_exp;      // ~312 MiB full layer

    // 1. cap = 0 (OFF) -> byte-identical wide unchanged
    check(cuda_agg_capped_stage_bytes(nvfp4_wide, narrow, 0, 3, nvfp4_exp, kTail) == nvfp4_wide,
          "capped_stage cap=0 (OFF) -> wide unchanged");
    check(cuda_agg_capped_stage_bytes(iq3s_wide, narrow, 0, 3, iq3s_exp, kTail) == iq3s_wide,
          "capped_stage IQ3_S cap=0 (OFF) -> wide unchanged");

    // 2. wide <= narrow -> wide unchanged
    check(cuda_agg_capped_stage_bytes(narrow, narrow, 192u * kMiB, 3, nvfp4_exp, kTail) == narrow,
          "capped_stage wide==narrow -> wide unchanged");
    check(cuda_agg_capped_stage_bytes(64u * kMiB, narrow, 192u * kMiB, 3, nvfp4_exp, kTail) == 64u * kMiB,
          "capped_stage wide<narrow -> wide unchanged");

    // 3. Normal 192 MiB ("auto") cap on NVFP4 & IQ3_S
    {
        const size_t cap = static_cast<size_t>(parse_cuda_agg_ring_stage_cap_mib("auto")) * kMiB;
        const size_t got_nv = cuda_agg_capped_stage_bytes(nvfp4_wide, narrow, cap, 3, nvfp4_exp, kTail);
        const size_t got_iq = cuda_agg_capped_stage_bytes(iq3s_wide, narrow, cap, 3, iq3s_exp, kTail);
        check(got_nv == 192u * kMiB, "capped_stage NVFP4 auto -> 192 MiB");
        check(got_iq == 192u * kMiB, "capped_stage IQ3_S auto -> 192 MiB");
        const size_t stride_nv = cuda_agg_ring_slot_stride(got_nv, 3);
        const size_t stride_iq = cuda_agg_ring_slot_stride(got_iq, 3);
        const int per_nv = cuda_agg_ring_per_slot(stride_nv, nvfp4_gu, nvfp4_dn, kTail);
        const int per_iq = cuda_agg_ring_per_slot(stride_iq, iq3s_gu, iq3s_dn, kTail);
        check(per_nv >= 30 && per_iq >= 45, "capped_stage 192 MiB yields healthy per_slot for NVFP4 & IQ3_S");

        // Uncapped plan_ahead contract: 199 cold NVFP4 experts fit in 192 MiB K=3 ring with ZERO overflow,
        // whereas legacy single-shot stage_bytes_ truncation would spill 199 - (192 MiB / exp) = 86 experts!
        const int legacy_capped_ahead = static_cast<int>(got_nv / nvfp4_exp);
        check(legacy_capped_ahead < 199, "192 MiB < 199 NVFP4 cold experts (proves uncapped plan_ahead is needed)");
        const auto chunks_uncapped = plan_cuda_agg_ring_chunks(199, per_nv);
        check(!chunks_uncapped.empty(), "uncapped 199 cold experts -> non-empty ring chunks");
        int covered = 0;
        for (const auto& ch : chunks_uncapped) {
            check(ch.count >= 1 && ch.count <= per_nv, "every uncapped ring chunk fits inside per_slot");
            covered += ch.count;
        }
        check(covered == 199, "uncapped plan_ahead covers all 199 cold experts with 0 overflow");
    }

    // 4. cap < narrow -> clamped up to narrow (widen_stage skips widening with 0 evictions)
    {
        const size_t got = cuda_agg_capped_stage_bytes(nvfp4_wide, narrow, 64u * kMiB, 3, nvfp4_exp, kTail);
        check(got == narrow, "capped_stage cap < narrow -> clamped up to narrow");
        const int per = cuda_agg_ring_per_slot(cuda_agg_ring_slot_stride(got, 3), nvfp4_gu, nvfp4_dn, kTail);
        check(per >= 1, "capped_stage narrow floor still guarantees per_slot >= 1");
    }

    // 5. cap < K * min_slot_stride floor -> clamped up to K * align256(max_exp + tail + 256)
    {
        const size_t big_gu = 6u * kMiB + 128u;
        const size_t big_dn = 4u * kMiB + 64u;
        const size_t big_exp = big_gu + big_dn;
        const size_t small_narrow = 16u * kMiB;
        const size_t small_cap = 24u * kMiB;
        const size_t big_wide = 512u * kMiB;
        for (int K = 2; K <= kCudaAggRingStageMax; ++K) {
            const size_t got = cuda_agg_capped_stage_bytes(big_wide, small_narrow, small_cap, K, big_exp, kTail);
            const size_t expected_slot = cuda_agg_align_up(big_exp + kTail + 256u, 256u);
            const size_t expected_floor = static_cast<size_t>(K) * expected_slot;
            const size_t expected = std::min(big_wide, std::max({small_cap, small_narrow, expected_floor}));
            check(got == expected, "capped_stage clamps up to exact K * align256(max_exp + tail + 256) floor");
            const size_t stride = cuda_agg_ring_slot_stride(got, K);
            const int per = cuda_agg_ring_per_slot(stride, big_gu, big_dn, kTail);
            check(per >= 1, "capped_stage K*1_expert floor guarantees per_slot >= 1 across K=2..4");
        }
    }

    // 6. K * min_slot_stride > wide -> never widens beyond natural wide
    {
        const size_t huge_exp = 40u * kMiB;
        const size_t tiny_wide = 64u * kMiB;
        const size_t tiny_narrow = 16u * kMiB;
        check(cuda_agg_capped_stage_bytes(tiny_wide, tiny_narrow, 32u * kMiB, 3, huge_exp, kTail) == tiny_wide,
              "capped_stage min_ring_bytes > wide -> capped at wide");
    }

    // 7. cap > wide -> never widens beyond natural wide
    check(cuda_agg_capped_stage_bytes(iq3s_wide, narrow, 1024u * kMiB, 3, iq3s_exp, kTail) == iq3s_wide,
          "capped_stage cap > wide -> capped at wide");

    // 8. Overflow guard on huge max_exp_bytes -> saturates safely to wide
    check(cuda_agg_capped_stage_bytes(nvfp4_wide, narrow, 192u * kMiB, 4, ~size_t(0) - 10u, kTail) == nvfp4_wide,
          "capped_stage huge max_exp_bytes overflow-safe -> wide");
    check(cuda_agg_capped_stage_bytes(nvfp4_wide, narrow, 192u * kMiB, 4, (~size_t(0)) / 2u, kTail) == nvfp4_wide,
          "capped_stage K*min_slot_stride overflow-safe -> wide");

    // 9. end_read() and Engine::run() settle_swaps(drain_loan) drain contract:
    //    - Default OFF (async_return_opt == false): ALWAYS drains synchronously (byte-identical baseline).
    //    - freeze_experts == true: ALWAYS drains synchronously (deterministic).
    //    - Prefill-sized Engine::run() (n >= moe_stage_min_rows): ALWAYS drains synchronously.
    //    - Opt-in STRATA_POLY_CUDA_AGG_ASYNC_RETURN=1 during Decode-sized Engine::run() (1 <= n < moe_stage_min_rows):
    //      skips synchronous drain so loan_ret_ streams on up_ while settle_swaps(false) only drains swap_st_.
    check(!cuda_agg_end_read_drains_loan_ret(/*reclaimed=*/false, false, false),
          "end_read drain: not reclaimed -> false");
    check(!cuda_agg_end_read_drains_loan_ret(/*reclaimed=*/false, /*opt=*/true, /*freeze=*/false,
                                             /*force_sync_drain=*/true),
          "end_read drain: not reclaimed with force_sync_drain -> false");
    check(cuda_agg_end_read_drains_loan_ret(/*reclaimed=*/true, /*opt=*/false, /*freeze=*/false),
          "end_read drain: default OFF -> true");
    check(cuda_agg_end_read_drains_loan_ret(/*reclaimed=*/true, /*opt=*/true, /*freeze=*/true),
          "end_read drain: freeze_experts overrides opt-in -> true");
    check(!cuda_agg_end_read_drains_loan_ret(/*reclaimed=*/true, /*opt=*/true, /*freeze=*/false),
          "end_read drain: opt-in & !freeze (default force_sync_drain=false) -> false");
    check(!cuda_agg_end_read_drains_loan_ret(/*reclaimed=*/true, /*opt=*/true, /*freeze=*/false,
                                             /*force_sync_drain=*/false),
          "end_read drain: single-window non-demoted opt-in keeps async return -> false");
    check(cuda_agg_end_read_drains_loan_ret(/*reclaimed=*/true, /*opt=*/true, /*freeze=*/false,
                                            /*force_sync_drain=*/true),
          "end_read drain: multi-window or already-demoted opt-in forces sync drain -> true");
    static_assert(!cuda_agg_end_read_drains_loan_ret(false, true, false, true),
                  "constexpr: unreclaimed never drains even with force_sync_drain");
    static_assert(!cuda_agg_end_read_drains_loan_ret(true, true, false, false),
                  "constexpr: single-window opt-in stays async");
    static_assert(cuda_agg_end_read_drains_loan_ret(true, true, false, true),
                  "constexpr: force_sync_drain forces synchronous drain");

    constexpr int kMinStageRows = 64;
    for (int n : {1, 2, 4, 8, 16, 63, 64, 128, 1024}) {
        check(cuda_agg_run_drains_loan_ret(/*opt=*/false, /*freeze=*/false, n, kMinStageRows),
              "run drain: default OFF always drains");
        check(cuda_agg_run_drains_loan_ret(/*opt=*/true, /*freeze=*/true, n, kMinStageRows),
              "run drain: freeze_experts always drains");
    }
    check(cuda_agg_run_drains_loan_ret(/*opt=*/true, /*freeze=*/false, 0, kMinStageRows),
          "run drain: n<=0 conservatively drains");
    check(!cuda_agg_run_drains_loan_ret(/*opt=*/true, /*freeze=*/false, 1, kMinStageRows),
          "run drain: opt-in decode n=1 skips loan_ret_ sync");
    check(!cuda_agg_run_drains_loan_ret(/*opt=*/true, /*freeze=*/false, 8, kMinStageRows),
          "run drain: opt-in MTP window n=8 skips loan_ret_ sync");
    check(!cuda_agg_run_drains_loan_ret(/*opt=*/true, /*freeze=*/false, 63, kMinStageRows),
          "run drain: opt-in n=63 (<64) skips loan_ret_ sync");
    check(cuda_agg_run_drains_loan_ret(/*opt=*/true, /*freeze=*/false, 64, kMinStageRows),
          "run drain: prefill-sized n=64 (>=64) always drains");
    check(cuda_agg_run_drains_loan_ret(/*opt=*/true, /*freeze=*/false, 1024, kMinStageRows),
          "run drain: prefill-sized n=1024 always drains");
}

void test_residency_policy() {
    using strata::poly::cuda_agg_should_use_for_residency;

    // Compile-time constexpr truth-table coverage across all 4 (enabled, all_cached) states
    static_assert(!cuda_agg_should_use_for_residency(false, false), "disabled + partial-cache -> false");
    static_assert(!cuda_agg_should_use_for_residency(false, true), "disabled + all_cached -> false");
    static_assert(cuda_agg_should_use_for_residency(true, false), "enabled + partial-cache -> true");
    static_assert(!cuda_agg_should_use_for_residency(true, true), "enabled + all_cached -> false");

    // Runtime truth-table checks
    check(!cuda_agg_should_use_for_residency(/*cuda_moe_agg_enabled=*/false, /*all_cached=*/false),
          "residency: disabled + partial-cache -> false");
    check(!cuda_agg_should_use_for_residency(/*cuda_moe_agg_enabled=*/false, /*all_cached=*/true),
          "residency: disabled + all_cached -> false");
    check(cuda_agg_should_use_for_residency(/*cuda_moe_agg_enabled=*/true, /*all_cached=*/false),
          "residency: enabled + partial-cache -> true");
    check(!cuda_agg_should_use_for_residency(/*cuda_moe_agg_enabled=*/true, /*all_cached=*/true),
          "residency: enabled + all_cached -> false");

    // Dynamic residency transitions across read() calls (e.g. full-resident at load -> elastic KV eviction -> reclaim)
    {
        const bool enabled = true;
        bool all_cached = true;
        check(!cuda_agg_should_use_for_residency(enabled, all_cached),
              "residency transition: initial all_cached=true -> bypass cuda_agg");
        all_cached = false;
        check(cuda_agg_should_use_for_residency(enabled, all_cached),
              "residency transition: true -> false -> activate cuda_agg");
        all_cached = true;
        check(!cuda_agg_should_use_for_residency(enabled, all_cached),
              "residency transition: false -> true -> bypass cuda_agg again");
    }
    {
        const bool enabled = false;
        for (bool all_cached : {true, false, true}) {
            check(!cuda_agg_should_use_for_residency(enabled, all_cached),
                  "residency transition: disabled stays false across all_cached changes");
        }
    }

    // Consistency with Engine::can_read_with_logits() and Engine::read() suppress_in_pass_for_cuda_agg semantics
    const auto can_read_with_logits_cuda = [](bool next, bool split, bool all_cached, bool enabled, bool vmm,
                                              bool supports_moe_agg) {
        return !next && !split && all_cached &&
               !cuda_agg_should_use_for_residency(enabled && vmm && supports_moe_agg, all_cached);
    };
    const auto suppress_in_pass_cuda = [](bool enabled, bool all_cached, bool supports_moe_agg, bool want_last_logits,
                                          int n, int rows) {
        return cuda_agg_should_use_for_residency(enabled, all_cached) && supports_moe_agg && !want_last_logits &&
               n > rows;
    };

    for (bool enabled : {false, true}) {
        for (bool vmm : {false, true}) {
            for (bool supports_moe_agg : {false, true}) {
                // Full-resident single-card path always preserves can_read_with_logits() fast path
                check(can_read_with_logits_cuda(/*next=*/false, /*split=*/false, /*all_cached=*/true, enabled, vmm,
                                                supports_moe_agg),
                      "can_read_with_logits: all_cached=true preserved even when cuda_moe_agg_enabled=true");
                // Partial-cache or multi-card never claims can_read_with_logits()
                check(!can_read_with_logits_cuda(/*next=*/false, /*split=*/false, /*all_cached=*/false, enabled, vmm,
                                                 supports_moe_agg),
                      "can_read_with_logits: all_cached=false -> false");
                check(!can_read_with_logits_cuda(/*next=*/true, /*split=*/false, /*all_cached=*/true, enabled, vmm,
                                                 supports_moe_agg),
                      "can_read_with_logits: next=true -> false");
                check(!can_read_with_logits_cuda(/*next=*/false, /*split=*/true, /*all_cached=*/true, enabled, vmm,
                                                 supports_moe_agg),
                      "can_read_with_logits: split=true -> false");
            }
        }

        for (bool supports_moe_agg : {false, true}) {
            for (bool want_last_logits : {false, true}) {
                for (int n : {512, 1024, 4096}) {
                    const bool sup_all =
                        suppress_in_pass_cuda(enabled, /*all_cached=*/true, supports_moe_agg, want_last_logits, n,
                                              /*rows=*/1024);
                    const bool allow_merge_all = !sup_all;
                    check(!sup_all && allow_merge_all,
                          "suppress_in_pass: all_cached=true never suppresses in-pass trailing mark merge");

                    const bool sup_part =
                        suppress_in_pass_cuda(enabled, /*all_cached=*/false, supports_moe_agg, want_last_logits, n,
                                              /*rows=*/1024);
                    const bool expect_sup_part = enabled && supports_moe_agg && !want_last_logits && n > 1024;
                    check(sup_part == expect_sup_part,
                          "suppress_in_pass: partial-cache matches enabled && supports_moe_agg && !logits && n > rows");
                }
            }
        }
    }

    // Post-cover() all_cached(): true -> false transition with a trailing mark:
    // evaluating after cover()/shrink_cache() suppresses in-pass merge and activates cuda_agg cleanly.
    {
        const bool enabled = true;
        const bool supports_moe_agg = true;
        const bool want_last_logits = false;
        const int n = 4096;
        const int rows = 1024;
        const bool post_cover_all_cached = false;  // flipped true -> false by KV-growth shrink_cache()
        const bool use_cuda_agg = cuda_agg_should_use_for_residency(enabled, post_cover_all_cached);
        const bool sup = suppress_in_pass_cuda(enabled, post_cover_all_cached, supports_moe_agg, want_last_logits, n,
                                               rows);
        const bool allow_in_pass_merge = post_cover_all_cached && !sup;
        check(use_cuda_agg && sup && !allow_in_pass_merge,
              "post-cover true->false transition with trailing mark: suppress_in_pass=true, allow_in_pass_merge=false, cuda_agg=true");
    }

    // Dynamic per-chunk fuse_last fallback when all_cached() flips true -> false mid-prompt
    {
        const bool fuse_last_eligible = true;
        const bool enabled = true;
        const bool vmm = true;
        const bool supports_moe_agg = true;

        // Chunk 1: starts all_cached=true -> fuse_last=true (bypasses cuda_agg on all_cached)
        const bool chunk1_all_cached = true;
        const bool chunk1_fuse_last =
            fuse_last_eligible &&
            can_read_with_logits_cuda(/*next=*/false, /*split=*/false, chunk1_all_cached, enabled, vmm,
                                      supports_moe_agg);
        check(chunk1_fuse_last, "per-chunk fuse_last: chunk 1 with all_cached=true -> fuse_last=true");
        check(!cuda_agg_should_use_for_residency(enabled, chunk1_all_cached),
              "per-chunk fuse_last: chunk 1 with all_cached=true -> cuda_agg bypassed");

        // Chunk 2 after chunk 1's cover() evicted experts (all_cached: true -> false):
        // fuse_last dynamically flips false so cuda_agg handles up to n - 1 and final token runs after finish_read().
        const bool chunk2_all_cached = false;
        const bool chunk2_fuse_last =
            fuse_last_eligible &&
            can_read_with_logits_cuda(/*next=*/false, /*split=*/false, chunk2_all_cached, enabled, vmm,
                                      supports_moe_agg);
        check(!chunk2_fuse_last, "per-chunk fuse_last: chunk 2 after all_cached true->false -> fuse_last=false");
        check(cuda_agg_should_use_for_residency(enabled, chunk2_all_cached),
              "per-chunk fuse_last: chunk 2 after all_cached true->false -> cuda_agg active");
    }
}

void test_ring_stage_unpinned_eligibility() {
    using strata::poly::cuda_agg_ring_cap_multi_window_eligible;
    using strata::poly::cuda_agg_ring_stage_eligible;

    // 1. Exhaustive 8-state 3D truth table for cuda_agg_ring_stage_eligible.
    static_assert(cuda_agg_ring_stage_eligible(true, false, false));
    static_assert(cuda_agg_ring_stage_eligible(false, true, true));
    static_assert(!cuda_agg_ring_stage_eligible(false, true, false));
    static_assert(!cuda_agg_ring_stage_eligible(false, false, true));
    for (int pin = 0; pin <= 1; ++pin) {
        for (int async_opt = 0; async_opt <= 1; ++async_opt) {
            for (int aside = 0; aside <= 1; ++aside) {
                const bool expected = (pin != 0) || ((async_opt != 0) && (aside != 0));
                check(cuda_agg_ring_stage_eligible(pin != 0, async_opt != 0, aside != 0) == expected,
                      "cuda_agg_ring_stage_eligible 3D truth table");
            }
        }
    }

    // 2. Exhaustive truth table for cuda_agg_ring_cap_multi_window_eligible across n_wins in {0, 1, 2, 4, 8},
    //    want_win_outer in {false, true}, and pinned_multi_win_cap in {false, true}:
    //    - Default pinned_multi_win_cap=false preserves exact original behavior (pinned multi-window = false).
    //    - pinned_multi_win_cap=true enables multi-window cap for pinned-mirror Window-Outer tiers only.
    static_assert(!cuda_agg_ring_cap_multi_window_eligible(false, true, 0, true));
    static_assert(cuda_agg_ring_cap_multi_window_eligible(true, false, 1, false));
    static_assert(cuda_agg_ring_cap_multi_window_eligible(true, false, 1, true));
    static_assert(!cuda_agg_ring_cap_multi_window_eligible(true, false, 4, true));
    static_assert(!cuda_agg_ring_cap_multi_window_eligible(true, false, 4, false));
    static_assert(!cuda_agg_ring_cap_multi_window_eligible(true, true, 4, true));
    static_assert(cuda_agg_ring_cap_multi_window_eligible(true, false, 4, true, true));
    static_assert(!cuda_agg_ring_cap_multi_window_eligible(true, false, 4, false, true));
    static_assert(cuda_agg_ring_cap_multi_window_eligible(true, true, 4, true, true));
    static_assert(!cuda_agg_ring_cap_multi_window_eligible(false, false, 4, true, true));
    static_assert(!cuda_agg_ring_cap_multi_window_eligible(false, false, 4, true));
    static_assert(!cuda_agg_ring_cap_multi_window_eligible(false, true, 4, false));
    static_assert(cuda_agg_ring_cap_multi_window_eligible(false, true, 4, true));
    for (int pin = 0; pin <= 1; ++pin) {
        for (int async_opt = 0; async_opt <= 1; ++async_opt) {
            for (int wo = 0; wo <= 1; ++wo) {
                for (int pmw = 0; pmw <= 1; ++pmw) {
                    for (size_t n_wins : {size_t(0), size_t(1), size_t(2), size_t(4), size_t(8)}) {
                        const bool expected =
                            (n_wins == 1) ||
                            (n_wins > 1 && wo != 0 &&
                             ((pin == 0 && async_opt != 0) || (pin != 0 && pmw != 0)));
                        check(cuda_agg_ring_cap_multi_window_eligible(pin != 0, async_opt != 0, n_wins, wo != 0,
                                                                      pmw != 0) == expected,
                              "cuda_agg_ring_cap_multi_window_eligible 5D truth table");
                    }
                }
            }
        }
    }
}

void test_adaptive_win_outer_dx_alias_and_idle_solo() {
    using namespace strata::poly;
    constexpr size_t kMiB = size_t(1) << 20;
    constexpr size_t kGiB = size_t(1) << 30;
    constexpr size_t kPerTok = 45140u;  // 4*2048*4 (r) + 2048*4 (fo) + 4*4 (tail) + 8*8 (ids/wts) + 4100 (xq)
    constexpr size_t kFixed = 32u * kMiB;

    check(cuda_agg_win_outer_per_tok_bytes(4, 2048, 4, 8, 4100u, true) == kPerTok,
          "win_outer_per_tok_bytes: direct_quant=true matches r+fo+tail+idw+xq");
    check(cuda_agg_win_outer_per_tok_bytes(4, 2048, 4, 8, 4100u, false) == kPerTok + 2048u * 4u,
          "win_outer_per_tok_bytes: direct_quant=false adds xn_");

    // 1. plan_cuda_agg_adaptive_win_outer()
    {
        CudaAggBorrowBudget b{};
        b.base_win_outer_cap = 0;
        const auto p0 = plan_cuda_agg_adaptive_win_outer(b);
        check(p0.win_outer_cap == 0 && !p0.use_bf16_r && p0.projected_borrow_bytes == 0,
              "adaptive win_outer: base<=0 -> {0, false, 0}");
    }
    // Solo 24 GiB partial-cache tier -> full 32768, use_bf16_r=false, fixed_overhead accounted
    {
        CudaAggBorrowBudget b{};
        b.prompt_tokens = 65536;
        b.base_win_outer_cap = 32768;
        b.max_rows = 1024;
        b.is_solo_no_active_decode = true;
        b.has_pinned_mirror = true;
        b.allow_bf16_r = false;
        b.free_vram_bytes = 256u * kMiB;
        b.resident_cache_bytes = 18u * kGiB;
        b.bulk_pin_lent_bytes = 2u * kGiB;
        b.max_borrow_ratio = 0.08;
        b.per_tok_bytes = kPerTok;
        b.fixed_overhead_bytes = kFixed;
        const auto p = plan_cuda_agg_adaptive_win_outer(b);
        check(p.win_outer_cap == 32768 && !p.use_bf16_r, "adaptive win_outer: solo 24G partial -> 32768, !use_bf16_r");
        check(p.projected_borrow_bytes == kFixed + 32768u * kPerTok - 256u * kMiB,
              "adaptive win_outer: solo 24G partial projected_borrow_bytes includes fixed_overhead");
    }
    // Concurrent decode (!is_solo_no_active_decode) -> strictly ZERO borrowing on ALL tiers (incl. <=20480)
    {
        CudaAggBorrowBudget b{};
        b.prompt_tokens = 65536;
        b.base_win_outer_cap = 32768;
        b.max_rows = 1024;
        b.is_solo_no_active_decode = false;
        b.has_pinned_mirror = true;
        b.free_vram_bytes = 4u * kGiB;
        b.resident_cache_bytes = 18u * kGiB;
        b.bulk_pin_lent_bytes = 12u * kGiB;
        b.per_tok_bytes = kPerTok;
        b.fixed_overhead_bytes = kFixed;
        const auto p = plan_cuda_agg_adaptive_win_outer(b);
        check(p.win_outer_cap == 20480 && !p.use_bf16_r && p.projected_borrow_bytes == 0,
              "adaptive win_outer: concurrent decode capped <= 20480 with 0 borrow when VRAM ample");

        // Concurrent decode with 0 free VRAM -> 0 borrowing (drops Window-Outer) even on <=20480 tier
        b.base_win_outer_cap = 18432;
        b.free_vram_bytes = 0;
        const auto p_zero = plan_cuda_agg_adaptive_win_outer(b);
        check(p_zero.win_outer_cap == 0 && p_zero.projected_borrow_bytes == 0,
              "adaptive win_outer: concurrent decode on <=20480 tier with 0 free VRAM -> 0 borrow");

        // Concurrent decode with partial free VRAM (512 MiB) -> fits strictly in free VRAM, 0 borrow
        b.free_vram_bytes = 512u * kMiB;
        const auto p_fit = plan_cuda_agg_adaptive_win_outer(b);
        check(p_fit.win_outer_cap == 10240 && p_fit.projected_borrow_bytes == 0,
              "adaptive win_outer: concurrent decode fits strictly within free VRAM (0 borrow)");

        b.base_win_outer_cap = 32768;
        b.per_tok_bytes = 0;
        const auto p_nobytes = plan_cuda_agg_adaptive_win_outer(b);
        check(p_nobytes.win_outer_cap == 20480 && p_nobytes.projected_borrow_bytes == 0,
              "adaptive win_outer: concurrent decode per_tok=0 still capped <= 20480");
    }
    // No pinned mirror OR bulk_pin_lent_bytes == 0 -> strictly ZERO borrowing (never falls back to hot_guard_cap)
    {
        CudaAggBorrowBudget b{};
        b.prompt_tokens = 65536;
        b.base_win_outer_cap = 32768;
        b.max_rows = 1024;
        b.is_solo_no_active_decode = true;
        b.has_pinned_mirror = false;
        b.free_vram_bytes = 0;
        b.resident_cache_bytes = 18u * kGiB;
        b.bulk_pin_lent_bytes = 4u * kGiB;
        b.per_tok_bytes = kPerTok;
        b.fixed_overhead_bytes = kFixed;
        const auto p_nopin = plan_cuda_agg_adaptive_win_outer(b);
        check(p_nopin.win_outer_cap == 0 && p_nopin.projected_borrow_bytes == 0,
              "adaptive win_outer: has_pinned_mirror=false forces 0 borrow");

        b.has_pinned_mirror = true;
        b.bulk_pin_lent_bytes = 0;
        const auto p_nolent = plan_cuda_agg_adaptive_win_outer(b);
        check(p_nolent.win_outer_cap == 0 && p_nolent.projected_borrow_bytes == 0,
              "adaptive win_outer: bulk_pin_lent_bytes=0 forces 0 borrow");

        b.free_vram_bytes = 2u * kGiB;
        const auto p_free = plan_cuda_agg_adaptive_win_outer(b);
        check(p_free.win_outer_cap == 32768 && p_free.projected_borrow_bytes == 0,
              "adaptive win_outer: bulk_pin_lent_bytes=0 with ample free VRAM uses free VRAM (0 borrow)");
    }
    // Tight free_vram_bytes + small resident_cache (WDDM streaming tier) -> graceful shrink to 8192 or 0
    {
        CudaAggBorrowBudget b{};
        b.prompt_tokens = 32768;
        b.base_win_outer_cap = 32768;
        b.max_rows = 1024;
        b.is_solo_no_active_decode = true;
        b.has_pinned_mirror = true;
        b.free_vram_bytes = 256u * kMiB;
        b.resident_cache_bytes = 2u * kGiB;  // 8% = 163.8 MiB; total = 419.8 MiB; tok_budget = 387.8 MiB -> 8192
        b.bulk_pin_lent_bytes = 512u * kMiB;
        b.max_borrow_ratio = 0.08;
        b.per_tok_bytes = kPerTok;
        b.fixed_overhead_bytes = kFixed;
        const auto p = plan_cuda_agg_adaptive_win_outer(b);
        check(p.win_outer_cap == kCudaAggWinOuterDefault && !p.use_bf16_r &&
                  p.projected_borrow_bytes <= (size_t) ((double) (2u * kGiB) * 0.08),
              "adaptive win_outer: tight WDDM streaming tier shrinks gracefully to 8192 within borrow cap");

        // Even tighter: below minimum 8192 footprint -> disables Window-Outer (0) with 0 borrow
        b.free_vram_bytes = 64u * kMiB;
        const auto p_tight = plan_cuda_agg_adaptive_win_outer(b);
        check(p_tight.win_outer_cap == 0 && p_tight.projected_borrow_bytes == 0,
              "adaptive win_outer: below-floor WDDM streaming tier disables Window-Outer without over-borrowing");
    }
    // Top-92% hot-expert guard (max_borrow_ratio=0.08) + bulk_pin_lent_bytes cap + ratio clamping
    {
        CudaAggBorrowBudget b{};
        b.prompt_tokens = 65536;
        b.base_win_outer_cap = 32768;
        b.max_rows = 1024;
        b.is_solo_no_active_decode = true;
        b.has_pinned_mirror = true;
        b.free_vram_bytes = 0;
        b.resident_cache_bytes = 10u * kGiB;  // 8% = 819.2 MiB; minus 32 MiB fixed = 787.2 MiB -> 17,408
        b.bulk_pin_lent_bytes = 10u * kGiB;
        b.max_borrow_ratio = 0.08;
        b.per_tok_bytes = kPerTok;
        b.fixed_overhead_bytes = kFixed;
        const auto p = plan_cuda_agg_adaptive_win_outer(b);
        check(p.win_outer_cap == 17408 && (p.win_outer_cap % 1024) == 0 && !p.use_bf16_r &&
                  p.projected_borrow_bytes <= (size_t) ((double) (10u * kGiB) * 0.08),
              "adaptive win_outer: 8% hot-expert guard shrinks 32768 -> 17408 within cap");

        // Tighter bulk_pin_lent_bytes caps further (512 MiB - 32 MiB fixed = 480 MiB -> 10,240)
        b.bulk_pin_lent_bytes = 512u * kMiB;
        const auto p_lent = plan_cuda_agg_adaptive_win_outer(b);
        check(p_lent.win_outer_cap == 10240 && p_lent.projected_borrow_bytes <= 512u * kMiB,
              "adaptive win_outer: bulk_pin_lent_bytes caps borrow to 10240");

        // Negative ratio clamps to 0 -> 0 borrow (Window-Outer off at 0 free VRAM)
        b.bulk_pin_lent_bytes = 10u * kGiB;
        b.max_borrow_ratio = -0.5;
        const auto p_neg = plan_cuda_agg_adaptive_win_outer(b);
        check(p_neg.win_outer_cap == 0 && p_neg.projected_borrow_bytes == 0,
              "adaptive win_outer: negative ratio clamps to 0 -> 0 borrow");
        b.max_borrow_ratio = 0.99;  // clamps to 0.15 -> 1.5 GiB -> >= 32768
        const auto p_hi = plan_cuda_agg_adaptive_win_outer(b);
        check(p_hi.win_outer_cap == 32768 &&
                  p_hi.projected_borrow_bytes <= (size_t) ((double) (10u * kGiB) * 0.15),
              "adaptive win_outer: >0.15 ratio clamped to 0.15");
    }

    // Track P1: Native BF16 cuda_agg_r_ per-token bytes, VRAM layout (4 slots in r0), and adaptive planning
    {
        const size_t kPerTokBf16 = cuda_agg_win_outer_per_tok_bytes(4, 2048, 4, 8, 2304, /*direct_quant=*/true,
                                                                    /*use_bf16_r=*/true);
        const size_t kPerTokFp32 = cuda_agg_win_outer_per_tok_bytes(4, 2048, 4, 8, 2304, /*direct_quant=*/true,
                                                                    /*use_bf16_r=*/false);
        check(kPerTokFp32 - kPerTokBf16 == 4u * 2048u * sizeof(uint16_t),
              "BF16 per_tok_bytes saves exactly streams * n_embd * 2 bytes/tok");
        check(kPerTokBf16 == 26960u, "BF16 Qwen4 direct-quant per_tok_bytes == 26960 B/tok");

        // VRAM layout: 4 BF16 slots fit inside r0 (64 MiB), extra_r_slots = max(0, max_win_packs - 4) * 16 MiB.
        const size_t part_f = 4u * 1024u * 2048u;  // 8,388,608 floats (32 MiB FP32 / 16 MiB BF16)
        const auto lay4 = compute_cuda_agg_vram_layout(4096, 2048, 4, 8, 512, 32768, 16, 4096u * 2304u,
                                                       /*single_window=*/false, 4, part_f,
                                                       /*win_outer=*/true, /*need_xn_buf=*/false, /*use_bf16_r=*/true);
        check(lay4.extra_r_slots == 0 && lay4.bytes_r == 0,
              "BF16 layout: max_win_packs <= 4 fits entirely in r0 (0 extra_r_slots)");

        const auto lay32_bf16 = compute_cuda_agg_vram_layout(32768, 2048, 4, 8, 512, 32768, 16, 32768u * 2304u,
                                                             /*single_window=*/false, 32, part_f,
                                                             /*win_outer=*/true, /*need_xn_buf=*/false,
                                                             /*use_bf16_r=*/true);
        const auto lay32_fp32 = compute_cuda_agg_vram_layout(32768, 2048, 4, 8, 512, 32768, 16, 32768u * 2304u,
                                                             /*single_window=*/false, 32, part_f,
                                                             /*win_outer=*/true, /*need_xn_buf=*/false,
                                                             /*use_bf16_r=*/false);
        check(lay32_bf16.extra_r_slots == 28 && lay32_bf16.bytes_r == 28u * part_f * sizeof(uint16_t),
              "BF16 layout: 32 packs -> 28 extra BF16 slots (448 MiB)");
        check(lay32_fp32.extra_r_slots == 30 && lay32_fp32.bytes_r == 30u * part_f * sizeof(float),
              "FP32 layout: 32 packs -> 30 extra FP32 slots (960 MiB)");
        check(lay32_fp32.bytes_r - lay32_bf16.bytes_r == 512u * kMiB,
              "BF16 32K layout saves 512 MiB of residual VRAM vs FP32");
        check((lay32_bf16.off_r & 255u) == 0 && (lay32_bf16.off_xq & 255u) == 0 && (lay32_bf16.total_bytes & 255u) == 0,
              "BF16 layout preserves 256-byte alignment");

        // Non-win_outer 6-slot ring ignores use_bf16_r and keeps exact 4 FP32 extra slots.
        const auto lay_ring = compute_cuda_agg_vram_layout(4096, 2048, 4, 8, 512, 8192, 16, 4096u * 2304u,
                                                           /*single_window=*/false, 6, part_f,
                                                           /*win_outer=*/false, /*need_xn_buf=*/false,
                                                           /*use_bf16_r=*/true);
        check(lay_ring.extra_r_slots == kCudaAggRingSlots - 2 &&
                  lay_ring.bytes_r == (size_t) (kCudaAggRingSlots - 2) * part_f * sizeof(float),
              "BF16 layout: 6-slot ring ignores use_bf16_r");

        // Adaptive planner: unbudgeted solo (!bulk_pin_cuda_agg_loan) with allow_bf16_r + fp32_fallback_cap=18432:
        // solo BF16 ON -> {32768, true, 0}; solo BF16 OFF (e.g. !all_wins_bf16_safe / BF16_ACT=0 / non-Qwen4) ->
        // {18432, false, 0}; concurrent decode -> {18432, false, 0}; explicit env override (fp32_fallback_cap=0) ->
        // preserves base_win_outer_cap on solo and <=20480 on concurrent.
        CudaAggBorrowBudget b_unb{};
        b_unb.base_win_outer_cap = 32768;
        b_unb.is_solo_no_active_decode = true;
        b_unb.allow_bf16_r = true;
        b_unb.fp32_fallback_cap = 18432;
        const auto p_unb_solo = plan_cuda_agg_adaptive_win_outer(b_unb);
        check(p_unb_solo.win_outer_cap == 32768 && p_unb_solo.use_bf16_r && p_unb_solo.projected_borrow_bytes == 0,
              "adaptive win_outer: unbudgeted solo allow_bf16_r -> {32768, true, 0}");
        b_unb.allow_bf16_r = false;
        const auto p_unb_fp32_fb = plan_cuda_agg_adaptive_win_outer(b_unb);
        check(p_unb_fp32_fb.win_outer_cap == 18432 && !p_unb_fp32_fb.use_bf16_r &&
                  p_unb_fp32_fb.projected_borrow_bytes == 0,
              "adaptive win_outer: unbudgeted solo BF16 fallback clamps to 18432 FP32");
        b_unb.allow_bf16_r = true;
        b_unb.is_solo_no_active_decode = false;
        const auto p_unb_conc_fb = plan_cuda_agg_adaptive_win_outer(b_unb);
        check(p_unb_conc_fb.win_outer_cap == 18432 && !p_unb_conc_fb.use_bf16_r &&
                  p_unb_conc_fb.projected_borrow_bytes == 0,
              "adaptive win_outer: unbudgeted concurrent with fp32_fallback_cap=18432 -> {18432, false, 0}");
        b_unb.fp32_fallback_cap = 0;
        const auto p_unb_conc = plan_cuda_agg_adaptive_win_outer(b_unb);
        check(p_unb_conc.win_outer_cap == 20480 && !p_unb_conc.use_bf16_r && p_unb_conc.projected_borrow_bytes == 0,
              "adaptive win_outer: unbudgeted concurrent without fallback clamp -> {20480, false, 0}");

        // Adaptive planner: budgeted solo with bf16_per_tok_bytes fits 32768 where FP32 shrinks to 17408.
        CudaAggBorrowBudget b_bf16{};
        b_bf16.prompt_tokens = 65536;
        b_bf16.base_win_outer_cap = 32768;
        b_bf16.max_rows = 1024;
        b_bf16.is_solo_no_active_decode = true;
        b_bf16.has_pinned_mirror = true;
        b_bf16.allow_bf16_r = true;
        b_bf16.free_vram_bytes = 128u * kMiB;
        b_bf16.resident_cache_bytes = 10u * kGiB;  // 8% = 819.2 MiB; total = 947.2 MiB; minus 32 MiB = 915.2 MiB
        b_bf16.bulk_pin_lent_bytes = 10u * kGiB;
        b_bf16.max_borrow_ratio = 0.08;
        b_bf16.per_tok_bytes = kPerTokFp32;
        b_bf16.bf16_per_tok_bytes = kPerTokBf16;
        b_bf16.fixed_overhead_bytes = kFixed;
        const auto p_bf16 = plan_cuda_agg_adaptive_win_outer(b_bf16);
        check(p_bf16.win_outer_cap == 32768 && p_bf16.use_bf16_r &&
                  p_bf16.projected_borrow_bytes == kFixed + 32768u * kPerTokBf16 - 128u * kMiB,
              "adaptive win_outer: budgeted solo BF16 fits full 32768 with exact BF16 borrow");
        b_bf16.is_solo_no_active_decode = false;
        b_bf16.free_vram_bytes = 2u * kGiB;
        const auto p_bf16_conc = plan_cuda_agg_adaptive_win_outer(b_bf16);
        check(p_bf16_conc.win_outer_cap == 20480 && !p_bf16_conc.use_bf16_r && p_bf16_conc.projected_borrow_bytes == 0,
              "adaptive win_outer: budgeted concurrent ignores allow_bf16_r -> {20480, false, 0}");
    }

    // Track P4: co-read pinned-mirror borrow (allow_coread_borrow)
    {
        // (a) Solo path stays byte-identical regardless of allow_coread_borrow / has_other_active_seq / coread_win_outer_cap.
        CudaAggBorrowBudget b_solo{};
        b_solo.prompt_tokens = 65536;
        b_solo.base_win_outer_cap = 32768;
        b_solo.max_rows = 1024;
        b_solo.is_solo_no_active_decode = true;
        b_solo.has_pinned_mirror = true;
        b_solo.allow_bf16_r = true;
        b_solo.free_vram_bytes = 128u * kMiB;
        b_solo.resident_cache_bytes = 10u * kGiB;
        b_solo.bulk_pin_lent_bytes = 10u * kGiB;
        b_solo.max_borrow_ratio = 0.08;
        b_solo.per_tok_bytes = kPerTok;
        b_solo.bf16_per_tok_bytes = cuda_agg_win_outer_per_tok_bytes(4, 2048, 4, 8, 2304, true, true);
        b_solo.fixed_overhead_bytes = kFixed;
        const auto p_solo_off = plan_cuda_agg_adaptive_win_outer(b_solo);
        b_solo.allow_coread_borrow = true;
        b_solo.has_other_active_seq = true;
        b_solo.coread_win_outer_cap = 8192;
        const auto p_solo_on = plan_cuda_agg_adaptive_win_outer(b_solo);
        check(p_solo_on.win_outer_cap == p_solo_off.win_outer_cap &&
                  p_solo_on.use_bf16_r == p_solo_off.use_bf16_r &&
                  p_solo_on.projected_borrow_bytes == p_solo_off.projected_borrow_bytes &&
                  !p_solo_on.used_coread_borrow && !p_solo_off.used_coread_borrow,
              "coread_borrow (a): solo path byte-identical regardless of coread fields");

        // (b) n_co > 0, !has_other_active_seq: keeps FP32, <= 16384, borrows within min(ratio*res, lent) (ratio <= 0.15).
        CudaAggBorrowBudget b_co{};
        b_co.prompt_tokens = 65536;
        b_co.base_win_outer_cap = 32768;
        b_co.max_rows = 1024;
        b_co.is_solo_no_active_decode = false;
        b_co.has_pinned_mirror = true;
        b_co.allow_bf16_r = true;
        b_co.allow_coread_borrow = true;
        b_co.has_other_active_seq = false;
        b_co.coread_win_outer_cap = 16384;
        b_co.free_vram_bytes = 64u * kMiB;
        b_co.resident_cache_bytes = 10u * kGiB;
        b_co.bulk_pin_lent_bytes = 2u * kGiB;
        b_co.max_borrow_ratio = 0.08;
        b_co.per_tok_bytes = kPerTok;
        b_co.bf16_per_tok_bytes = cuda_agg_win_outer_per_tok_bytes(4, 2048, 4, 8, 2304, true, true);
        b_co.fixed_overhead_bytes = kFixed;
        const auto p_co = plan_cuda_agg_adaptive_win_outer(b_co);
        check(p_co.win_outer_cap == 16384 && !p_co.use_bf16_r && p_co.used_coread_borrow &&
                  p_co.coread_borrow_active &&
                  p_co.max_borrow_bytes == (size_t) ((double) (10u * kGiB) * 0.08) &&
                  p_co.projected_borrow_bytes == kFixed + 16384u * kPerTok - 64u * kMiB &&
                  p_co.projected_borrow_bytes <= p_co.max_borrow_bytes,
              "coread_borrow (b): no active decode -> FP32 <= 16384 within min(0.08*res, lent)");

        // (i) Ample free VRAM: 0-borrow stays <= 20480 (no unnecessary clamp below 20480), used_coread_borrow=false.
        b_co.free_vram_bytes = 2u * kGiB;
        const auto p_co_free = plan_cuda_agg_adaptive_win_outer(b_co);
        check(p_co_free.win_outer_cap == 20480 && !p_co_free.use_bf16_r &&
                  p_co_free.projected_borrow_bytes == 0u && !p_co_free.used_coread_borrow &&
                  !p_co_free.coread_borrow_active && p_co_free.max_borrow_bytes == 0u,
              "coread_borrow (i): ample free VRAM -> 0 borrow up to 20480, used_coread_borrow=false");

        // Ample free VRAM even with has_other_active_seq=true keeps 0-borrow up to 20480 without eviction.
        b_co.has_other_active_seq = true;
        b_co.coread_win_outer_cap = 8192;
        const auto p_co_act_free = plan_cuda_agg_adaptive_win_outer(b_co);
        check(p_co_act_free.win_outer_cap == 20480 && !p_co_act_free.use_bf16_r &&
                  p_co_act_free.projected_borrow_bytes == 0u && !p_co_act_free.used_coread_borrow &&
                  !p_co_act_free.coread_borrow_active && p_co_act_free.max_borrow_bytes == 0u,
              "coread_borrow (i): active decode with ample free VRAM -> 0 borrow up to 20480");
        b_co.has_other_active_seq = false;
        b_co.coread_win_outer_cap = 16384;

        // Ratio > 0.15 clamps to 0.15; tighter lent caps borrow further.
        b_co.free_vram_bytes = 0;
        b_co.resident_cache_bytes = 5u * kGiB;  // 0.15 = 768 MiB; - 32 MiB = 736 MiB -> 16,384
        b_co.bulk_pin_lent_bytes = 10u * kGiB;
        b_co.max_borrow_ratio = 0.99;
        const auto p_co_cap15 = plan_cuda_agg_adaptive_win_outer(b_co);
        check(p_co_cap15.win_outer_cap == 16384 && p_co_cap15.used_coread_borrow &&
                  p_co_cap15.projected_borrow_bytes <= (size_t) ((double) (5u * kGiB) * 0.15),
              "coread_borrow (b): max_borrow_ratio > 0.15 clamped to 0.15");
        b_co.bulk_pin_lent_bytes = 400u * kMiB;  // 400 - 32 = 368 MiB -> 8192
        const auto p_co_lent = plan_cuda_agg_adaptive_win_outer(b_co);
        check(p_co_lent.win_outer_cap == 8192 && p_co_lent.used_coread_borrow &&
                  p_co_lent.projected_borrow_bytes <= 400u * kMiB,
              "coread_borrow (b): lent bytes cap borrow to 8192");

        // (c) n_co > 0, has_other_active_seq=true: clamps <= 8192 and <= min(0.05*res, lent).
        CudaAggBorrowBudget b_act = b_co;
        b_act.has_other_active_seq = true;
        b_act.coread_win_outer_cap = 16384;  // still hard-clamped <= 8192 when has_other_active_seq
        b_act.free_vram_bytes = 0;
        b_act.resident_cache_bytes = 6u * kGiB;  // 5% = 307.2 MiB; - 32 MiB = 275.2 MiB -> 6144
        b_act.bulk_pin_lent_bytes = 10u * kGiB;
        b_act.max_borrow_ratio = 0.15;
        const auto p_act = plan_cuda_agg_adaptive_win_outer(b_act);
        check(p_act.win_outer_cap == 6144 && !p_act.use_bf16_r && p_act.used_coread_borrow &&
                  p_act.projected_borrow_bytes <= (size_t) ((double) (6u * kGiB) * 0.05),
              "coread_borrow (c): active decode caps borrow at 5% of resident cache (6144)");

        b_act.resident_cache_bytes = 18u * kGiB;  // 5% = 921.6 MiB -> would fit >8192, clamped to 8192
        b_act.coread_win_outer_cap = 8192;
        const auto p_act_8k = plan_cuda_agg_adaptive_win_outer(b_act);
        check(p_act_8k.win_outer_cap == 8192 && !p_act_8k.use_bf16_r && p_act_8k.used_coread_borrow &&
                  p_act_8k.projected_borrow_bytes <= (size_t) ((double) (18u * kGiB) * 0.05),
              "coread_borrow (c): active decode clamps hard_cap <= 8192");

        b_act.bulk_pin_lent_bytes = 256u * kMiB;  // 256 - 32 = 224 MiB -> 5120
        const auto p_act_lent = plan_cuda_agg_adaptive_win_outer(b_act);
        check(p_act_lent.win_outer_cap == 5120 && p_act_lent.used_coread_borrow &&
                  p_act_lent.projected_borrow_bytes <= 256u * kMiB,
              "coread_borrow (c): active decode respects tighter bulk_pin_lent_bytes");

        // Negative max_borrow_ratio clamps to 0 even when has_other_active_seq=true.
        b_act.bulk_pin_lent_bytes = 10u * kGiB;
        b_act.max_borrow_ratio = -0.5;
        const auto p_act_neg = plan_cuda_agg_adaptive_win_outer(b_act);
        check(p_act_neg.win_outer_cap == 0 && p_act_neg.projected_borrow_bytes == 0u &&
                  !p_act_neg.used_coread_borrow,
              "coread_borrow (c): negative max_borrow_ratio clamps borrow to 0");

        // (d) allow_coread_borrow=false stays exact borrow_cap=0 and floor_cap=8192.
        CudaAggBorrowBudget b_off = b_co;
        b_off.allow_coread_borrow = false;
        b_off.free_vram_bytes = 256u * kMiB;  // 256 - 32 = 224 MiB -> 5120 (< 8192 floor -> 0)
        b_off.resident_cache_bytes = 18u * kGiB;
        b_off.bulk_pin_lent_bytes = 10u * kGiB;
        b_off.max_borrow_ratio = 0.08;
        const auto p_off = plan_cuda_agg_adaptive_win_outer(b_off);
        check(p_off.win_outer_cap == 0 && p_off.projected_borrow_bytes == 0u && !p_off.used_coread_borrow,
              "coread_borrow (d): allow_coread_borrow=false keeps borrow_cap=0 and floor=8192");

        // (e) Tight budget shrinks to 4096 instead of 0; below 4096 still returns 0.
        CudaAggBorrowBudget b_tight{};
        b_tight.prompt_tokens = 65536;
        b_tight.base_win_outer_cap = 32768;
        b_tight.max_rows = 1024;
        b_tight.is_solo_no_active_decode = false;
        b_tight.has_pinned_mirror = true;
        b_tight.allow_coread_borrow = true;
        b_tight.has_other_active_seq = true;
        b_tight.coread_win_outer_cap = 8192;
        b_tight.free_vram_bytes = 128u * kMiB;
        b_tight.resident_cache_bytes = 2u * kGiB;  // 5% = 102.4 MiB; total 230.4 - 32 = 198.4 MiB -> 4096
        b_tight.bulk_pin_lent_bytes = 1u * kGiB;
        b_tight.max_borrow_ratio = 0.08;
        b_tight.per_tok_bytes = kPerTok;
        b_tight.fixed_overhead_bytes = kFixed;
        const auto p_4k = plan_cuda_agg_adaptive_win_outer(b_tight);
        check(p_4k.win_outer_cap == 4096 && !p_4k.use_bf16_r && p_4k.used_coread_borrow &&
                  p_4k.projected_borrow_bytes <= (size_t) ((double) (2u * kGiB) * 0.05),
              "coread_borrow (e): tight budget shrinks to 4096 instead of 0");

        b_tight.free_vram_bytes = 64u * kMiB;  // 166.4 - 32 = 134.4 MiB -> 3072 (< 4096 -> 0)
        const auto p_below_4k = plan_cuda_agg_adaptive_win_outer(b_tight);
        check(p_below_4k.win_outer_cap == 0 && p_below_4k.projected_borrow_bytes == 0u &&
                  !p_below_4k.used_coread_borrow,
              "coread_borrow (e): below 4096 floor disables win_outer with 0 borrow");

        // (f) !has_pinned_mirror or bulk_pin_lent_bytes == 0 stays borrow_cap=0 and floor_cap=8192.
        CudaAggBorrowBudget b_nopin = b_tight;
        b_nopin.free_vram_bytes = 256u * kMiB;  // 5120 fits in free VRAM, must fail floor=8192 -> 0
        b_nopin.has_pinned_mirror = false;
        const auto p_nopin = plan_cuda_agg_adaptive_win_outer(b_nopin);
        check(p_nopin.win_outer_cap == 0 && p_nopin.projected_borrow_bytes == 0u && !p_nopin.used_coread_borrow,
              "coread_borrow (f): !has_pinned_mirror keeps borrow_cap=0 and floor=8192");

        b_nopin.has_pinned_mirror = true;
        b_nopin.bulk_pin_lent_bytes = 0;
        const auto p_nolent = plan_cuda_agg_adaptive_win_outer(b_nopin);
        check(p_nolent.win_outer_cap == 0 && p_nolent.projected_borrow_bytes == 0u && !p_nolent.used_coread_borrow,
              "coread_borrow (f): bulk_pin_lent_bytes==0 keeps borrow_cap=0 and floor=8192");

        b_nopin.free_vram_bytes = 2u * kGiB;
        const auto p_nolent_free = plan_cuda_agg_adaptive_win_outer(b_nopin);
        check(p_nolent_free.win_outer_cap == 20480 && p_nolent_free.projected_borrow_bytes == 0u &&
                  !p_nolent_free.used_coread_borrow && !p_nolent_free.coread_borrow_active &&
                  p_nolent_free.max_borrow_bytes == 0u,
              "coread_borrow (f): bulk_pin_lent_bytes==0 with ample VRAM stays byte-identical (<= 20480)");

        // (g) Exact bytes_r slot-rounding budget guard: unmerged 23-pack FP32 window (21 extra * 32 MiB = 672 MiB)
        //     exceeds free + max_borrow_bytes even when linear per-token estimate fit.
        static_assert(cuda_agg_coread_budget_ok(100u, 60u, 40u));
        static_assert(!cuda_agg_coread_budget_ok(101u, 60u, 40u));
        static_assert(cuda_agg_coread_budget_ok(~size_t(0), ~size_t(0) - 10u, 100u));
        const size_t part_32m_f = 4u * 1024u * 2048u;  // 32 MiB FP32 per pack slot
        const auto lay_23p = compute_cuda_agg_vram_layout(
            8192, 2048, 4, 8, 512, 32768, 16, 8192u * 2304u,
            /*single_window=*/false, 23, part_32m_f, /*win_outer=*/true, /*need_xn_buf=*/false,
            /*use_bf16_r=*/false);
        check(lay_23p.extra_r_slots == 21 && lay_23p.bytes_r == 21u * 32u * kMiB,
              "coread_borrow (g): 23-pack unmerged FP32 window allocates 672 MiB residual slots");
        check(!cuda_agg_coread_budget_ok(lay_23p.total_bytes, 64u * kMiB, 512u * kMiB),
              "coread_borrow (g): exact slot-rounded 23-pack layout rejects under-budgeted co-read");
        check(cuda_agg_coread_budget_ok(lay_23p.total_bytes, 64u * kMiB, lay_23p.total_bytes - 64u * kMiB),
              "coread_borrow (g): exact slot-rounded layout accepts at exact boundary");

        // (h) eff_per_tok == 0 && allow_coread_borrow fails closed (never returns hard_cap ignoring VRAM).
        CudaAggBorrowBudget b_zero_tok = b_co;
        b_zero_tok.per_tok_bytes = 0;
        b_zero_tok.bf16_per_tok_bytes = 0;
        const auto p_zero_tok = plan_cuda_agg_adaptive_win_outer(b_zero_tok);
        check(p_zero_tok.win_outer_cap == 0 && !p_zero_tok.use_bf16_r &&
                  p_zero_tok.projected_borrow_bytes == 0u && !p_zero_tok.used_coread_borrow &&
                  !p_zero_tok.coread_borrow_active && p_zero_tok.max_borrow_bytes == 0u,
              "coread_borrow (h): eff_per_tok==0 with allow_coread_borrow fails closed");

        // (j) Live lent subtraction clamps cleanly to 0 under excess or overflowing cuts.
        static_assert(cuda_agg_live_lent_bytes(1000u, 100u, 200u, 50u, 150u) == 500u);
        static_assert(cuda_agg_live_lent_bytes(1000u, 600u, 500u, 0u, 0u) == 0u);
        static_assert(cuda_agg_live_lent_bytes(1000u, ~size_t(0) - 10u, 50u, 0u, 0u) == 0u);
        static_assert(cuda_agg_live_lent_bytes(1000u, 0u, 0u, 0u, 0u) == 1000u);

        // (k) cuda_agg_pinned_multi_win_cap + cuda_agg_ring_cap_multi_window_eligible parity with force_pinned_cap.
        static_assert(!cuda_agg_pinned_multi_win_cap(16384, false));
        static_assert(cuda_agg_pinned_multi_win_cap(16384, true));
        static_assert(cuda_agg_pinned_multi_win_cap(8192, true));
        static_assert(cuda_agg_pinned_multi_win_cap(4096, true));
        static_assert(cuda_agg_pinned_multi_win_cap(32768, false));
        static_assert(!cuda_agg_ring_cap_multi_window_eligible(
            true, false, 4, true, cuda_agg_pinned_multi_win_cap(16384, false)));
        static_assert(cuda_agg_ring_cap_multi_window_eligible(
            true, false, 4, true, cuda_agg_pinned_multi_win_cap(16384, true)));
        static_assert(cuda_agg_ring_cap_multi_window_eligible(
            true, false, 4, true, cuda_agg_pinned_multi_win_cap(8192, true)));
        static_assert(cuda_agg_ring_cap_multi_window_eligible(
            true, false, 4, true, cuda_agg_pinned_multi_win_cap(4096, true)));
        static_assert(!cuda_agg_ring_cap_multi_window_eligible(
            true, false, 4, false, cuda_agg_pinned_multi_win_cap(8192, true)));
    }

    // 2. cuda_agg_idle_solo_piece_calls()
    static_assert(cuda_agg_idle_solo_piece_calls(8, false, false, false, false, false, 0, 0, 32768, 1024) == 32);
    static_assert(cuda_agg_idle_solo_piece_calls(8, false, false, false, false, false, 0, 0, 20480, 1024) == 8);
    static_assert(cuda_agg_idle_solo_piece_calls(8, false, false, false, false, false, 0, 0, 18432, 1024) == 8);
    static_assert(cuda_agg_idle_solo_piece_calls(8, false, false, false, false, false, 1, 0, 32768, 1024) == 8);
    static_assert(cuda_agg_idle_solo_piece_calls(8, false, false, false, false, false, 0, 1, 32768, 1024) == 8);
    static_assert(cuda_agg_idle_solo_piece_calls(8, false, false, false, false, true, 0, 0, 32768, 1024) == 8);
    static_assert(cuda_agg_idle_solo_piece_calls(8, true, false, false, false, false, 0, 0, 32768, 1024) == 8);
    static_assert(cuda_agg_idle_solo_piece_calls(8, false, true, false, false, false, 0, 0, 32768, 1024) == 8);
    static_assert(cuda_agg_idle_solo_piece_calls(8, false, false, true, false, false, 0, 0, 32768, 1024) == 8);
    static_assert(cuda_agg_idle_solo_piece_calls(8, false, false, false, true, false, 0, 0, 32768, 1024) == 8);
    check(cuda_agg_idle_solo_piece_calls(8, false, false, false, false, false, 0, 0, 32768, 1024) == 32,
          "idle_solo_piece_calls: idle solo + 32768/1024 -> 32");
    check(cuda_agg_idle_solo_piece_calls(8, false, false, false, false, false, 0, 0, 20480, 1024) == 8,
          "idle_solo_piece_calls: win_outer==20480 preserves base=8");
    check(cuda_agg_idle_solo_piece_calls(8, false, false, false, false, false, 0, 0, 18432, 1024) == 8,
          "idle_solo_piece_calls: <=20480 WDDM tier preserves base=8");
    check(cuda_agg_idle_solo_piece_calls(8, false, false, false, false, false, 1, 0, 32768, 1024) == 8,
          "idle_solo_piece_calls: active_decode_slots>0 preserves base=8");
    check(cuda_agg_idle_solo_piece_calls(8, false, false, false, false, false, 0, 1, 32768, 1024) == 8,
          "idle_solo_piece_calls: queued/BCO waiters>0 preserves base=8");
    check(cuda_agg_idle_solo_piece_calls(8, false, false, false, false, false, 0, 0, 0, 1024) == 8,
          "idle_solo_piece_calls: win_outer=0 preserves base=8");
    check(cuda_agg_idle_solo_piece_calls(8, false, false, false, false, false, 0, 0, 32768, 0) == 8,
          "idle_solo_piece_calls: max_rows=0 preserves base=8");

    // 3. dx_ alias / tab_rr_cap / tc_max_rr_cap / prepin_marks helpers
    static_assert(cuda_agg_tab_rr_cap(8192, true, true) == 32768);
    static_assert(cuda_agg_tab_rr_cap(8192, true, false) == 8192);
    static_assert(cuda_agg_tab_rr_cap(8192, false, true) == 8192);
    static_assert(cuda_agg_prepin_marks_target(0) == 0);
    static_assert(cuda_agg_prepin_marks_target(1) == 0);
    static_assert(cuda_agg_prepin_marks_target(2) == 1);
    static_assert(cuda_agg_prepin_marks_target(5) == 4);
    static_assert(cuda_agg_prepin_marks_target(12) == 4);
    check(cuda_agg_tc_max_rr_cap(256, 32u * kMiB, 12u) == 32768, "tc_max_rr_cap 32 MiB -> 32768");
    check(cuda_agg_tc_max_rr_cap(256, 256u * 12u, 12u) == 0, "tc_max_rr_cap tiny scratch -> 0");
    {
        const auto lay32k = compute_cuda_agg_vram_layout(32768, 2048, 4, 8, 256, 32768, 128u, 32768u * 2304u,
                                                         false, 32, 4u * 1024u * 2048u, true, false);
        check(cuda_agg_max_rr_cap_for_tab_slot(lay32k.tab_slot_bytes, 256, 32768, 128u) == 32768,
              "max_rr_cap_for_tab_slot exact round-trip at 32768");
        const auto lay8k = compute_cuda_agg_vram_layout(32768, 2048, 4, 8, 256, 8192, 128u, 32768u * 2304u,
                                                        false, 32, 4u * 1024u * 2048u, true, false);
        const int cap8k = cuda_agg_max_rr_cap_for_tab_slot(lay8k.tab_slot_bytes, 256, 32768, 128u);
        const auto lay_fit = compute_cuda_agg_vram_layout(32768, 2048, 4, 8, 256, cap8k, 128u, 32768u * 2304u,
                                                          false, 32, 4u * 1024u * 2048u, true, false);
        const auto lay_over = compute_cuda_agg_vram_layout(32768, 2048, 4, 8, 256, cap8k + 1, 128u, 32768u * 2304u,
                                                           false, 32, 4u * 1024u * 2048u, true, false);
        check(cap8k >= 8192 && cap8k <= 8192 + 16 && lay_fit.tab_slot_bytes <= lay8k.tab_slot_bytes &&
                  lay_over.tab_slot_bytes > lay8k.tab_slot_bytes,
              "max_rr_cap_for_tab_slot returns exact tight upper bound fitting tab_slot_bytes");
    }
    const auto ap_tc = resolve_cuda_agg_dx_alias_mode(8192, true, 32768, false, 0);
    check(ap_tc.mode == 1 && ap_tc.eff_rr_cap == 32768, "dx_alias mode 1 TC -> 32768");
    const auto ap_nv = resolve_cuda_agg_dx_alias_mode(8192, false, 0, true, 16384);
    check(ap_nv.mode == 2 && ap_nv.eff_rr_cap == 16384, "dx_alias mode 2 NVFP4 -> 16384");
    const auto ap_none = resolve_cuda_agg_dx_alias_mode(8192, true, 4096, true, 8192);
    check(ap_none.mode == 0 && ap_none.eff_rr_cap == 8192, "dx_alias no benefit -> mode 0 baseline");

    // 4. Ada NVFP4 Q64 flat tab_slot budgeting & alias_mode == 3 resolution
    {
        static_assert(cuda_agg_q64_tab_slot_needed_bytes(0, 1, 1, 128u, false) == 0u);
        static_assert(cuda_agg_q64_tab_slot_needed_bytes(1, 0, 1, 128u, false) == 0u);
        static_assert(cuda_agg_q64_tab_slot_needed_bytes(1, 1, 0, 128u, false) == 0u);
        const size_t no_ex = cuda_agg_q64_tab_slot_needed_bytes(16384, 256, 512, 128u, false);
        const size_t wi_ex = cuda_agg_q64_tab_slot_needed_bytes(16384, 256, 512, 128u, true);
        check(no_ex > 0u && wi_ex > no_ex, "q64 tab_slot needed bytes grows with need_ex");

        const auto lay32k = compute_cuda_agg_vram_layout(32768, 2048, 4, 8, 256, 32768, 128u, 32768u * 2304u,
                                                         false, 32, 4u * 1024u * 2048u, true, false);
        check(cuda_agg_max_rr_cap_for_tab_slot_q64(lay32k.tab_slot_bytes, 256, 128u, true) == 32768,
              "max_rr_cap_for_tab_slot_q64 fits full 32768 with need_ex=true");
        check(cuda_agg_max_rr_cap_for_tab_slot_q64(lay32k.tab_slot_bytes, 256, 128u, false) == 32768,
              "max_rr_cap_for_tab_slot_q64 fits full 32768 with need_ex=false");

        const auto lay8k = compute_cuda_agg_vram_layout(4096, 2048, 4, 8, 256, 8192, 128u, 4096u * 2304u,
                                                        false, 4, 4u * 1024u * 2048u, false, false);
        const int cap_q64 = cuda_agg_max_rr_cap_for_tab_slot_q64(lay8k.tab_slot_bytes, 256, 128u, true);
        check(cap_q64 >= 8192, "max_rr_cap_for_tab_slot_q64 >= 8192 even on 4K ring tab_slot");
        const int m_w = std::min(256, cap_q64);
        const int t_w = std::min(cap_q64, m_w + cap_q64 / 64);
        check(cuda_agg_q64_tab_slot_needed_bytes(cap_q64, m_w, t_w, 128u, true) <= lay8k.tab_slot_bytes,
              "max_rr_cap_for_tab_slot_q64 worst-case fits tab_slot_bytes");
        check(cuda_agg_max_rr_cap_for_tab_slot_q64(0u, 256, 128u, true) == 0,
              "max_rr_cap_for_tab_slot_q64 zero bytes -> 0");
        check(cuda_agg_max_rr_cap_for_tab_slot_q64(lay32k.tab_slot_bytes, 65536, 128u, true) == 0,
              "max_rr_cap_for_tab_slot_q64 >65535 experts -> 0");

        const auto ap_q64_hi = resolve_cuda_agg_dx_alias_mode(8192, false, 0, true, 16384, true, 32768);
        check(ap_q64_hi.mode == 3 && ap_q64_hi.eff_rr_cap == 32768,
              "dx_alias mode 3 Ada Q64 takes precedence over mode 2 NVFP4");
        const auto ap_q64_eq = resolve_cuda_agg_dx_alias_mode(8192, false, 0, false, 0, true, 8192);
        check(ap_q64_eq.mode == 3 && ap_q64_eq.eff_rr_cap == 8192,
              "dx_alias mode 3 Ada Q64 activates even when cap == base_rr_cap");
        const auto ap_q64_lt = resolve_cuda_agg_dx_alias_mode(8192, false, 0, true, 16384, true, 4096);
        check(ap_q64_lt.mode == 2 && ap_q64_lt.eff_rr_cap == 16384,
              "dx_alias falls back to mode 2 when Q64 cap < base_rr_cap");
        const auto ap_tc_over_q64 = resolve_cuda_agg_dx_alias_mode(8192, true, 32768, false, 0, true, 32768);
        check(ap_tc_over_q64.mode == 1 && ap_tc_over_q64.eff_rr_cap == 32768,
              "dx_alias mode 1 TC keeps precedence over mode 3");
    }
}

void test_wup_cache_layout_and_ring() {
    using namespace strata::poly;
    constexpr size_t kMiB = size_t(1) << 20;

    // 1. Pure sizing & rollback/deferred-scratch policy helpers (Qwen4 hc_dim=8192, hc_lr=256 -> 4 MiB/slot, 8 MiB total).
    static_assert(CudaAggWupCache::slot_stride_bytes(8192, 256) == (size_t(4) << 20));
    static_assert(CudaAggWupCache::total_needed_bytes(8192, 256) == (size_t(8) << 20));
    static_assert(CudaAggWupCache::slot_stride_bytes(0, 256) == 0u);
    static_assert(CudaAggWupCache::slot_stride_bytes(8192, -1) == 0u);
    static_assert(CudaAggWupCache::total_needed_bytes(0, 0) == 0u);
    check(CudaAggWupCache::slot_stride_bytes(100, 3) == 768u, "slot_stride_bytes rounds up to 256B");

    static_assert(CudaAggWupCache::planned_bytes(true, true, false, 4, 8192, 256, false) == (size_t(8) << 20));
    static_assert(CudaAggWupCache::planned_bytes(false, true, false, 4, 8192, 256, false) == 0u);
    static_assert(CudaAggWupCache::planned_bytes(true, false, false, 4, 8192, 256, false) == 0u);
    static_assert(CudaAggWupCache::planned_bytes(true, true, true, 4, 8192, 256, false) == 0u);
    static_assert(CudaAggWupCache::planned_bytes(true, true, false, 2, 8192, 256, false) == 0u);
    static_assert(CudaAggWupCache::planned_bytes(true, true, false, 4, 8192, 256, true) == 0u);
    static_assert(CudaAggWupCache::planned_bytes(true, true, false, 4, 0, 256, false) == 0u);
    check(CudaAggWupCache::planned_bytes(true, true, false, 4, 8192, 256, false) == (size_t(8) << 20),
          "planned_bytes nominal + deferred two_scratch_ (gr_up_latched=true) returns 8 MiB");
    check(CudaAggWupCache::planned_bytes(false, true, false, 4, 8192, 256, false) == 0u,
          "planned_bytes prefill_bf16_act_on=false (PREFILL_BF16_ACT=0 / AUTOTUNE=0 / 8G-16G) returns 0");
    check(CudaAggWupCache::planned_bytes(true, false, false, 4, 8192, 256, false) == 0u,
          "planned_bytes gr_up_latched=false returns 0");
    check(CudaAggWupCache::planned_bytes(true, true, true, 4, 8192, 256, false) == 0u,
          "planned_bytes dump=true returns 0");
    check(CudaAggWupCache::planned_bytes(true, true, false, 1, 8192, 256, false) == 0u,
          "planned_bytes hc!=4 returns 0");
    check(CudaAggWupCache::planned_bytes(true, true, false, 4, 8192, 256, true) == 0u,
          "planned_bytes hc_fp8=true returns 0");

    // 2. compute_cuda_agg_vram_layout: wup_cache_bytes is included ONLY when win_outer == true.
    constexpr size_t kWup8MiB = CudaAggWupCache::total_needed_bytes(8192, 256);
    const auto lay_wo_0 = compute_cuda_agg_vram_layout(
        32768, 2048, 4, 8, 256, 32768, 128u, 32768u * 2304u,
        /*single_window=*/false, 32, 4u * 1024u * 2048u, /*win_outer=*/true, /*need_xn_buf=*/false,
        /*use_bf16_r=*/true, /*wup_cache_bytes=*/0u);
    const auto lay_wo_8m = compute_cuda_agg_vram_layout(
        32768, 2048, 4, 8, 256, 32768, 128u, 32768u * 2304u,
        /*single_window=*/false, 32, 4u * 1024u * 2048u, /*win_outer=*/true, /*need_xn_buf=*/false,
        /*use_bf16_r=*/true, /*wup_cache_bytes=*/kWup8MiB);
    check(lay_wo_0.off_wup_cache == 0u && lay_wo_0.bytes_wup_cache == 0u, "wup_cache=0 leaves off/bytes zero");
    check(lay_wo_8m.bytes_wup_cache == kWup8MiB, "win_outer wup_cache=8 MiB records exact bytes");
    check((lay_wo_8m.off_wup_cache % 256u) == 0u, "win_outer wup_cache offset is 256B aligned");
    check(lay_wo_8m.off_wup_cache >= lay_wo_8m.off_d_tab + lay_wo_8m.bytes_d_tab,
          "win_outer wup_cache does not overlap d_tab");
    check(lay_wo_8m.total_bytes == lay_wo_0.total_bytes + kWup8MiB,
          "win_outer wup_cache=8 MiB adds exact 8 MiB to total_bytes");

    const auto lay_wo_unaligned = compute_cuda_agg_vram_layout(
        16384, 2048, 4, 8, 256, 16384, 128u, 16384u * 2304u,
        /*single_window=*/false, 16, 4u * 1024u * 2048u, /*win_outer=*/true, /*need_xn_buf=*/true,
        /*use_bf16_r=*/false, /*wup_cache_bytes=*/1000u);
    check((lay_wo_unaligned.off_wup_cache % 256u) == 0u && lay_wo_unaligned.bytes_wup_cache == 1024u,
          "win_outer wup_cache rounds up to 256B");
    check(lay_wo_unaligned.off_wup_cache >= lay_wo_unaligned.off_xn + lay_wo_unaligned.bytes_xn,
          "win_outer wup_cache sits cleanly after xn buffer");

    const auto lay_ring_0 = compute_cuda_agg_vram_layout(
        4096, 2048, 4, 8, 256, 8192, 128u, 4096u * 2304u,
        /*single_window=*/false, 6, 4u * 1024u * 2048u, /*win_outer=*/false, /*need_xn_buf=*/false,
        /*use_bf16_r=*/false, /*wup_cache_bytes=*/0u);
    const auto lay_ring_8m = compute_cuda_agg_vram_layout(
        4096, 2048, 4, 8, 256, 8192, 128u, 4096u * 2304u,
        /*single_window=*/false, 6, 4u * 1024u * 2048u, /*win_outer=*/false, /*need_xn_buf=*/false,
        /*use_bf16_r=*/false, /*wup_cache_bytes=*/kWup8MiB);
    check(lay_ring_8m.off_wup_cache == 0u && lay_ring_8m.bytes_wup_cache == 0u &&
              lay_ring_8m.total_bytes == lay_ring_0.total_bytes,
          "win_outer=false ignores wup_cache_bytes (0 B added)");

    // 3. CudaAggWupCache 2-slot state machine: bind, hit/miss, failed-dequant safety, eviction, base change, invalidate.
    alignas(256) uint8_t buf_a[4096] = {};
    alignas(256) uint8_t buf_b[4096] = {};
    constexpr size_t kSlot = 1024u;
    CudaAggWupCache cache{};

    // Validation rejections
    check(!cache.bind(nullptr, 2u * kSlot, kSlot), "bind rejects nullptr");
    check(!cache.bind(buf_a + 8, 2u * kSlot, kSlot), "bind rejects <16B aligned base");
    check(!cache.bind(buf_a, 2u * kSlot, 1000u), "bind rejects <16B aligned slot_bytes");
    check(!cache.bind(buf_a, 2u * kSlot - 1u, kSlot), "bind rejects insufficient bytes");
    check(!cache.bind(buf_a, 2u * kSlot, 0u), "bind rejects zero slot_bytes");
    check(cache.find(buf_a, 8u, 8192, 256) == nullptr, "unbound cache misses");

    // Normal 2-slot window lifecycle (hc_attn.up + hc_ffn.up across packs 0..31)
    check(cache.bind(buf_a, 2u * kSlot, kSlot), "bind accepts valid 2-slot buffer");
    const uint8_t w_l0_attn = 1, w_l0_ffn = 2, w_l1_attn = 3;
    check(cache.find(&w_l0_attn, 99u, 8192, 256) == nullptr, "cold miss l0_attn");
    uint16_t* const s0 = cache.prepare_miss();
    check(s0 == reinterpret_cast<uint16_t*>(buf_a), "miss 0 selects slot 0");
    check(cache.commit_miss(&w_l0_attn, 99u, 8192, 256) == s0, "commit 0 returns slot 0");

    check(cache.find(&w_l0_ffn, 99u, 8192, 256) == nullptr, "cold miss l0_ffn");
    uint16_t* const s1 = cache.prepare_miss();
    check(s1 == reinterpret_cast<uint16_t*>(buf_a + kSlot), "miss 1 selects slot 1");
    check(cache.commit_miss(&w_l0_ffn, 99u, 8192, 256) == s1, "commit 1 returns slot 1");

    for (int p = 1; p < 32; ++p) {
        check(cache.find(&w_l0_attn, 99u, 8192, 256) == s0, "steady-state hit l0_attn");
        check(cache.find(&w_l0_ffn, 99u, 8192, 256) == s1, "steady-state hit l0_ffn");
    }
    // Key mismatch on type / dims misses
    check(cache.find(&w_l0_attn, 8u, 8192, 256) == nullptr, "mismatched w_type misses");
    check(cache.find(&w_l0_attn, 99u, 4096, 256) == nullptr, "mismatched n_out misses");
    check(cache.find(&w_l0_attn, 99u, 8192, 128) == nullptr, "mismatched n_in misses");

    // Failed dequant on victim slot 0 invalidates victim without corrupting slot 1
    uint16_t* const victim0 = cache.prepare_miss();
    check(victim0 == s0, "ring wraps to slot 0");
    check(cache.find(&w_l0_attn, 99u, 8192, 256) == nullptr, "prepare_miss invalidates victim before commit");
    check(cache.find(&w_l0_ffn, 99u, 8192, 256) == s1, "failed dequant leaves peer slot 1 intact");

    // Retry succeeds and commits l1_attn into slot 0, evicting l0_attn while preserving l0_ffn
    check(cache.prepare_miss() == s0, "uncommitted miss keeps next_slot on slot 0");
    check(cache.commit_miss(&w_l1_attn, 99u, 8192, 256) == s0, "commit l1_attn into slot 0");
    check(cache.find(&w_l1_attn, 99u, 8192, 256) == s0, "hit l1_attn in slot 0");
    check(cache.find(&w_l0_ffn, 99u, 8192, 256) == s1, "l0_ffn still resident in slot 1");

    // Base pointer change auto-invalidates both slots
    check(cache.bind(buf_b, 2u * kSlot, kSlot), "rebind to buf_b succeeds");
    check(cache.find(&w_l1_attn, 99u, 8192, 256) == nullptr, "base change invalidates slot 0");
    check(cache.find(&w_l0_ffn, 99u, 8192, 256) == nullptr, "base change invalidates slot 1");
    check(cache.prepare_miss() == reinterpret_cast<uint16_t*>(buf_b), "rebound buffer starts at slot 0");
    check(cache.commit_miss(&w_l1_attn, 99u, 8192, 256) == reinterpret_cast<uint16_t*>(buf_b),
          "commit after rebind succeeds");

    // Explicit invalidate clears all state
    cache.invalidate();
    check(cache.find(&w_l1_attn, 99u, 8192, 256) == nullptr, "invalidate clears slot 0");
    check(cache.prepare_miss() == nullptr, "invalidated cache refuses prepare_miss until rebound");
    (void) kMiB;
}

void test_async_return_min_tokens_policy() {
    using strata::poly::CudaAggAsyncReturnPolicy;
    using strata::poly::CudaAggWindow;
    using strata::poly::cuda_agg_add_tokens_sat;
    using strata::poly::cuda_agg_decode_async_return_active;
    using strata::poly::cuda_agg_end_read_drains_loan_ret;
    using strata::poly::cuda_agg_run_drains_loan_ret;
    using strata::poly::cuda_agg_sum_window_tokens;
    using strata::poly::resolve_cuda_agg_async_return_policy;

    constexpr int kMax = std::numeric_limits<int>::max();

    // 1. Compile-time constexpr checks for cuda_agg_end_read_drains_loan_ret with min_async_tokens.
    static_assert(!cuda_agg_end_read_drains_loan_ret(true, true, false, false, 0, 0),
                  "min=0 preserves unconditional async return");
    static_assert(!cuda_agg_end_read_drains_loan_ret(true, true, false, false, 4096, -1),
                  "negative min_async_tokens behaves as unconditional");
    static_assert(cuda_agg_end_read_drains_loan_ret(true, true, false, false, 0, 32768),
                  "tokens=0 <= min=32768 forces sync drain");
    static_assert(cuda_agg_end_read_drains_loan_ret(true, true, false, false, -100, 32768),
                  "tokens<0 <= min=32768 forces sync drain");
    static_assert(cuda_agg_end_read_drains_loan_ret(true, true, false, false, 4096, 32768),
                  "4K <= 32K forces sync drain");
    static_assert(cuda_agg_end_read_drains_loan_ret(true, true, false, false, 32768, 32768),
                  "exact boundary tokens==min forces sync drain");
    static_assert(!cuda_agg_end_read_drains_loan_ret(true, true, false, false, 32769, 32768),
                  "tokens==min+1 allows async return");
    static_assert(!cuda_agg_end_read_drains_loan_ret(true, true, false, false, 65536, 32768),
                  "64K > 32K allows async return");
    static_assert(!cuda_agg_end_read_drains_loan_ret(false, true, false, false, 4096, 32768),
                  "unreclaimed never drains even when below min");
    static_assert(cuda_agg_end_read_drains_loan_ret(true, false, false, false, 65536, 32768),
                  "async_return_opt=false drains even above min");
    static_assert(cuda_agg_end_read_drains_loan_ret(true, true, true, false, 65536, 32768),
                  "freeze_experts drains even above min");
    static_assert(cuda_agg_end_read_drains_loan_ret(true, true, false, true, 65536, 32768),
                  "force_sync_drain drains even above min");

    // Runtime checks across boundary values.
    for (int tok : {-1, 0, 1, 4096, 16384, 32767, 32768}) {
        check(cuda_agg_end_read_drains_loan_ret(true, true, false, false, tok, 32768),
              "min_tokens=32768 forces sync drain for tokens <= 32768");
        check(!cuda_agg_end_read_drains_loan_ret(true, true, false, false, tok, 0),
              "min_tokens=0 keeps async return for all tokens");
        check(!cuda_agg_end_read_drains_loan_ret(true, true, false, false, tok, -16),
              "negative min_tokens keeps async return for all tokens");
        check(!cuda_agg_end_read_drains_loan_ret(false, true, false, false, tok, 32768),
              "reclaimed=false stays false regardless of min_tokens");
    }
    for (int tok : {32769, 49152, 65536, 131072, kMax}) {
        check(!cuda_agg_end_read_drains_loan_ret(true, true, false, false, tok, 32768),
              "min_tokens=32768 allows async return for tokens > 32768");
        check(cuda_agg_end_read_drains_loan_ret(true, false, false, false, tok, 32768),
              "async_return_opt=false drains for tokens > 32768");
        check(cuda_agg_end_read_drains_loan_ret(true, true, true, false, tok, 32768),
              "freeze_experts=true drains for tokens > 32768");
        check(cuda_agg_end_read_drains_loan_ret(true, true, false, true, tok, 32768),
              "force_sync_drain=true drains for tokens > 32768");
    }

    // 2. Policy resolver: explicit env overrides tier & resets min_tokens=0; unset/empty defers to tier.
    {
        constexpr CudaAggAsyncReturnPolicy p_env1 = resolve_cuda_agg_async_return_policy("1", false, 32768);
        static_assert(p_env1.enabled && p_env1.min_tokens == 0, "explicit env=1 -> unconditional async");
        constexpr CudaAggAsyncReturnPolicy p_env0 = resolve_cuda_agg_async_return_policy("0", true, 32768);
        static_assert(!p_env0.enabled && p_env0.min_tokens == 0, "explicit env=0 -> disabled rollback");
        constexpr CudaAggAsyncReturnPolicy p_tier = resolve_cuda_agg_async_return_policy(nullptr, true, 32768);
        static_assert(p_tier.enabled && p_tier.min_tokens == 32768, "unset env defers to tier");
        constexpr CudaAggAsyncReturnPolicy p_tier_off = resolve_cuda_agg_async_return_policy("", false, 32768);
        static_assert(!p_tier_off.enabled && p_tier_off.min_tokens == 0, "tier disabled clamps min_tokens to 0");
        constexpr CudaAggAsyncReturnPolicy p_tier_neg = resolve_cuda_agg_async_return_policy(nullptr, true, -100);
        static_assert(p_tier_neg.enabled && p_tier_neg.min_tokens == 0, "negative tier min_tokens clamps to 0");

        for (const char* on_v : {"1", "true", "TRUE", "on", "yes"}) {
            const auto p = resolve_cuda_agg_async_return_policy(on_v, true, 32768);
            check(p.enabled && p.min_tokens == 0, "explicit truthy env forces unconditional {true, 0}");
            const auto p2 = resolve_cuda_agg_async_return_policy(on_v, false, 0);
            check(p2.enabled && p2.min_tokens == 0, "explicit truthy env overrides tier=false -> {true, 0}");
        }
        for (const char* off_v : {"0", "false", "FALSE", "off", "no", "bogus"}) {
            const auto p = resolve_cuda_agg_async_return_policy(off_v, true, 32768);
            check(!p.enabled && p.min_tokens == 0, "explicit falsy/other env disables -> {false, 0}");
        }
        for (const char* unset_v : {static_cast<const char*>(nullptr), ""}) {
            const auto p_on = resolve_cuda_agg_async_return_policy(unset_v, true, 32768);
            check(p_on.enabled && p_on.min_tokens == 32768, "unset env inherits tier {true, 32768}");
            const auto p_uncond = resolve_cuda_agg_async_return_policy(unset_v, true, 0);
            check(p_uncond.enabled && p_uncond.min_tokens == 0, "unset env inherits unconditional {true, 0}");
            const auto p_neg = resolve_cuda_agg_async_return_policy(unset_v, true, -5);
            check(p_neg.enabled && p_neg.min_tokens == 0, "unset env clamps negative tier min_tokens to 0");
            const auto p_off = resolve_cuda_agg_async_return_policy(unset_v, false, 32768);
            check(!p_off.enabled && p_off.min_tokens == 0, "unset env with tier=false clamps min_tokens to 0");
        }
    }

    // 3. Saturating token accumulator & window sum helpers.
    static_assert(cuda_agg_add_tokens_sat(0, 0) == 0, "0 + 0 == 0");
    static_assert(cuda_agg_add_tokens_sat(4096, 8192) == 12288, "4096 + 8192 == 12288");
    static_assert(cuda_agg_add_tokens_sat(-5, 10) == 10, "negative cur clamped to 0");
    static_assert(cuda_agg_add_tokens_sat(100, -50) == 100, "negative add clamped to 0");
    static_assert(cuda_agg_add_tokens_sat(-5, -10) == 0, "both negative -> 0");
    static_assert(cuda_agg_add_tokens_sat(kMax, 1) == kMax, "INT_MAX + 1 saturates");
    static_assert(cuda_agg_add_tokens_sat(kMax - 10, 20) == kMax, "INT_MAX - 10 + 20 saturates");
    static_assert(cuda_agg_add_tokens_sat(kMax, kMax) == kMax, "INT_MAX + INT_MAX saturates");

    check(cuda_agg_sum_window_tokens({}) == 0, "sum_window_tokens empty -> 0");
    check(cuda_agg_sum_window_tokens({{0, 4, 4096}}) == 4096, "sum_window_tokens single window -> 4096");
    check(cuda_agg_sum_window_tokens({{0, 32, 32768}, {32, 64, 32768}}) == 65536,
          "sum_window_tokens multi-window -> 65536");
    check(cuda_agg_sum_window_tokens({{0, 1, -100}, {1, 2, 0}, {2, 6, 4096}}) == 4096,
          "sum_window_tokens ignores <=0 window tokens");
    check(cuda_agg_sum_window_tokens({{0, 1, kMax - 5}, {1, 2, 100}, {2, 3, kMax}}) == kMax,
          "sum_window_tokens saturates at INT_MAX");

    // 4. Decode-phase qualification latch: cuda_agg_decode_async_return_active() + Engine::run() drain interaction.
    // min_tokens <= 0 (legacy sm120-8g-wddm-16g or explicit env=1): identical to async_return_opt regardless of latch.
    static_assert(cuda_agg_decode_async_return_active(true, 0, false),
                  "min=0 preserves legacy async decode even when qualified_loan_active=false");
    static_assert(cuda_agg_decode_async_return_active(true, 0, true),
                  "min=0 allows async decode when qualified_loan_active=true");
    static_assert(!cuda_agg_decode_async_return_active(false, 0, true),
                  "async_return_opt=false stays false even if latch were true");
    static_assert(cuda_agg_decode_async_return_active(true, -1, false),
                  "negative min_tokens matches min=0 legacy behavior");
    // min_tokens > 0 (e.g. 32768): strictly requires qualified_loan_active == true.
    static_assert(!cuda_agg_decode_async_return_active(true, 32768, false),
                  "min=32768 blocks non-cuda_agg (e.g. 512-tok) loan from leaking into async decode / follow()");
    static_assert(cuda_agg_decode_async_return_active(true, 32768, true),
                  "min=32768 allows qualifying >32K cuda_agg loan during decode until finish_async_loan_return clears");
    static_assert(!cuda_agg_decode_async_return_active(false, 32768, true),
                  "min=32768 with async_return_opt=false always returns false");

    // Combined Engine::run() drain matrix (moe_stage_min_rows = 8):
    // - Short non-cuda_agg prompt (qualified=false) under min=32768 drains synchronously at n=1 Decode.
    static_assert(cuda_agg_run_drains_loan_ret(cuda_agg_decode_async_return_active(true, 32768, false), false, 1, 8),
                  "512-tok non-cuda_agg prompt drains synchronously in Engine::run(n=1) under min=32768");
    // - Qualifying 64K cuda_agg loan (qualified=true) under min=32768 defers drain in Engine::run(n=1).
    static_assert(!cuda_agg_run_drains_loan_ret(cuda_agg_decode_async_return_active(true, 32768, true), false, 1, 8),
                  "64K qualifying cuda_agg loan streams asynchronously in Engine::run(n=1) under min=32768");
    // - Freeze experts or prefill-sized run (n >= 8) always drains synchronously even when qualified=true.
    static_assert(cuda_agg_run_drains_loan_ret(cuda_agg_decode_async_return_active(true, 32768, true), true, 1, 8),
                  "freeze_experts drains synchronously even with qualified loan");
    static_assert(cuda_agg_run_drains_loan_ret(cuda_agg_decode_async_return_active(true, 32768, true), false, 8, 8),
                  "prefill-sized Engine::run(n=8) drains synchronously even with qualified loan");
    // - Legacy min=0 (sm120-8g-wddm-16g) stays byte-identical: defers drain at n=1 regardless of qualified latch.
    static_assert(!cuda_agg_run_drains_loan_ret(cuda_agg_decode_async_return_active(true, 0, false), false, 1, 8),
                  "min=0 preserves legacy sm120-8g-wddm-16g Engine::run(n=1) defer behavior");

    for (bool opt : {false, true}) {
        for (int min_tok : {-1, 0, 32768}) {
            for (bool qual : {false, true}) {
                const bool dec_active = cuda_agg_decode_async_return_active(opt, min_tok, qual);
                const bool exp_active = opt && (min_tok <= 0 || qual);
                check(dec_active == exp_active, "cuda_agg_decode_async_return_active truth table");
                // Decode n=1, !freeze: drains iff !dec_active.
                check(cuda_agg_run_drains_loan_ret(dec_active, false, 1, 8) == !exp_active,
                      "Engine::run(n=1) drain matches !cuda_agg_decode_async_return_active");
                // Decode n=1, freeze=true: always drains.
                check(cuda_agg_run_drains_loan_ret(dec_active, true, 1, 8),
                      "Engine::run(n=1, freeze) always drains");
                // Prefill n=8: always drains.
                check(cuda_agg_run_drains_loan_ret(dec_active, false, 8, 8),
                      "Engine::run(n=8) always drains");
            }
        }
    }
}

}  // namespace

int main() {
    test_flag_parser();
    test_window_partitioning();
    test_ring_stage_chunks();
    test_balanced_window_partitioning();
    test_coarse_subbatches();
    test_out_sync_helper();
    test_ring_disjointness_exhaustive();
    test_vram_layout_alignment();
    test_ring_stage_cap_and_async_return_policy();
    test_residency_policy();
    test_ring_stage_unpinned_eligibility();
    test_adaptive_win_outer_dx_alias_and_idle_solo();
    test_wup_cache_layout_and_ring();
    test_async_return_min_tokens_policy();
    std::printf("poly_cuda_moe_agg_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
