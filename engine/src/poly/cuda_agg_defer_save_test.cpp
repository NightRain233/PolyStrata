// src/poly/cuda_agg_defer_save_test.cpp - Host unit tests for pure C++17 cuda_agg_defer_save.hpp helpers.
#include "cuda_agg_defer_save.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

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

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

void unset_env_var(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

// Construct env var name indirectly so tools/settings_register.py only attributes reads to cuda_agg_defer_save.hpp.
std::string defer_save_env_name() {
    return std::string("STRATA") + "_POLY_CUDA_AGG_DEFER_SAVE";
}

void test_env_parser() {
    using strata::poly::parse_cuda_agg_defer_save_env;

    // Truthy values (strict ASCII case-insensitive: 1, true, on, yes)
    check(parse_cuda_agg_defer_save_env("1"), "parse '1' -> true");
    check(parse_cuda_agg_defer_save_env("true"), "parse 'true' -> true");
    check(parse_cuda_agg_defer_save_env("TRUE"), "parse 'TRUE' -> true");
    check(parse_cuda_agg_defer_save_env("True"), "parse 'True' -> true");
    check(parse_cuda_agg_defer_save_env("tRuE"), "parse 'tRuE' -> true");
    check(parse_cuda_agg_defer_save_env("on"), "parse 'on' -> true");
    check(parse_cuda_agg_defer_save_env("ON"), "parse 'ON' -> true");
    check(parse_cuda_agg_defer_save_env("On"), "parse 'On' -> true");
    check(parse_cuda_agg_defer_save_env("oN"), "parse 'oN' -> true");
    check(parse_cuda_agg_defer_save_env("yes"), "parse 'yes' -> true");
    check(parse_cuda_agg_defer_save_env("YES"), "parse 'YES' -> true");
    check(parse_cuda_agg_defer_save_env("Yes"), "parse 'Yes' -> true");
    check(parse_cuda_agg_defer_save_env("yEs"), "parse 'yEs' -> true");

    // Falsy values (nullptr, empty, 0, false, off, no, whitespace, trailing chars, non-ASCII)
    check(!parse_cuda_agg_defer_save_env(nullptr), "parse nullptr -> false");
    check(!parse_cuda_agg_defer_save_env(""), "parse empty -> false");
    check(!parse_cuda_agg_defer_save_env("0"), "parse '0' -> false");
    check(!parse_cuda_agg_defer_save_env("false"), "parse 'false' -> false");
    check(!parse_cuda_agg_defer_save_env("FALSE"), "parse 'FALSE' -> false");
    check(!parse_cuda_agg_defer_save_env("off"), "parse 'off' -> false");
    check(!parse_cuda_agg_defer_save_env("OFF"), "parse 'OFF' -> false");
    check(!parse_cuda_agg_defer_save_env("no"), "parse 'no' -> false");
    check(!parse_cuda_agg_defer_save_env("NO"), "parse 'NO' -> false");
    check(!parse_cuda_agg_defer_save_env("2"), "parse '2' -> false");
    check(!parse_cuda_agg_defer_save_env("10"), "parse '10' -> false");
    check(!parse_cuda_agg_defer_save_env("-1"), "parse '-1' -> false");
    check(!parse_cuda_agg_defer_save_env(" 1"), "parse ' 1' -> false");
    check(!parse_cuda_agg_defer_save_env("1 "), "parse '1 ' -> false");
    check(!parse_cuda_agg_defer_save_env(" true"), "parse ' true' -> false");
    check(!parse_cuda_agg_defer_save_env("true "), "parse 'true ' -> false");
    check(!parse_cuda_agg_defer_save_env("on "), "parse 'on ' -> false");
    check(!parse_cuda_agg_defer_save_env("yes "), "parse 'yes ' -> false");
    check(!parse_cuda_agg_defer_save_env("true1"), "parse 'true1' -> false");
    check(!parse_cuda_agg_defer_save_env("yes!"), "parse 'yes!' -> false");
    check(!parse_cuda_agg_defer_save_env("enabled"), "parse 'enabled' -> false");
    check(!parse_cuda_agg_defer_save_env("y"), "parse 'y' -> false");
    check(!parse_cuda_agg_defer_save_env("t"), "parse 't' -> false");
    check(!parse_cuda_agg_defer_save_env("\t1"), "parse '\\t1' -> false");
    check(!parse_cuda_agg_defer_save_env("1\n"), "parse '1\\n' -> false");
    check(!parse_cuda_agg_defer_save_env("\xC3\xA9"), "parse non-ASCII UTF-8 -> false");

    // Compile-time constexpr check
    static_assert(parse_cuda_agg_defer_save_env("1"));
    static_assert(parse_cuda_agg_defer_save_env("TrUe"));
    static_assert(parse_cuda_agg_defer_save_env("On"));
    static_assert(parse_cuda_agg_defer_save_env("YES"));
    static_assert(!parse_cuda_agg_defer_save_env(nullptr));
    static_assert(!parse_cuda_agg_defer_save_env("0"));
    static_assert(!parse_cuda_agg_defer_save_env("true "));
}

void test_default_and_backend_policy() {
    const std::string env = defer_save_env_name();
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP)
    // Non-CUDA builds must compile cuda_agg_defer_save_enabled() to false even when env=1.
    set_env_var(env.c_str(), "1");
    check(!strata::poly::cuda_agg_defer_save_enabled(),
          "non-CUDA backend compiles cuda_agg_defer_save_enabled() to false even with env=1");
    unset_env_var(env.c_str());
#else
    // CUDA default (unset) must be false and remain cached for the process.
    unset_env_var(env.c_str());
    check(!strata::poly::cuda_agg_defer_save_enabled(), "CUDA default (unset) -> false");
    set_env_var(env.c_str(), "1");
    check(!strata::poly::cuda_agg_defer_save_enabled(), "CUDA process-cached default remains false");
    unset_env_var(env.c_str());
#endif
}

void test_try_reserve() {
    using strata::poly::cuda_agg_defer_save_try_reserve;
    using strata::poly::kCudaAggSaveSnapAlign;
    using strata::poly::kCudaAggSaveSnapFallbackBytes;
    using strata::poly::kCudaAggSaveSnapFallbackSlots;
    using strata::poly::kCudaAggSaveSnapSlotBytes;
    using strata::poly::kCudaAggSaveSnapSlots;
    using strata::poly::kCudaAggSaveSnapTotalBytes;
    using strata::poly::PendingSaveD2h;

    static_assert(kCudaAggSaveSnapSlots == 4);
    static_assert(kCudaAggSaveSnapFallbackSlots == 2);
    static_assert(kCudaAggSaveSnapSlotBytes == 4u * 1024u * 1024u);
    static_assert(kCudaAggSaveSnapTotalBytes == 16u * 1024u * 1024u);
    static_assert(kCudaAggSaveSnapFallbackBytes == 8u * 1024u * 1024u);
    static_assert(kCudaAggSaveSnapAlign == 16u);

    // bytes == 0 -> false, off and out_off untouched
    {
        size_t off = 13u;
        size_t out = 999u;
        check(!cuda_agg_defer_save_try_reserve(off, 1024u, 0u, out), "bytes=0 -> false");
        check(off == 13u && out == 999u, "bytes=0 leaves off and out_off untouched");
    }

    // slot_bytes == 0 -> false
    {
        size_t off = 0u;
        size_t out = 777u;
        check(!cuda_agg_defer_save_try_reserve(off, 0u, 16u, out), "slot_bytes=0 -> false");
        check(off == 0u && out == 777u, "slot_bytes=0 leaves off and out_off untouched");
    }

    // 16-byte alignment progression across unaligned & aligned reservations
    {
        size_t off = 0u;
        size_t out = 0u;
        check(cuda_agg_defer_save_try_reserve(off, 64u, 5u, out), "reserve 5B at 0");
        check(out == 0u && off == 5u, "5B at 0 -> out=0, off=5");

        check(cuda_agg_defer_save_try_reserve(off, 64u, 11u, out), "reserve 11B after 5B");
        check(out == 16u && (out % 16u) == 0u && off == 27u, "11B after 5B -> out=16, off=27");

        check(cuda_agg_defer_save_try_reserve(off, 64u, 16u, out), "reserve 16B after 27B");
        check(out == 32u && (out % 16u) == 0u && off == 48u, "16B after 27B -> out=32, off=48");

        // Exact fit at end of slot (48 + 16 == 64)
        check(cuda_agg_defer_save_try_reserve(off, 64u, 16u, out), "exact fit 16B at 48/64");
        check(out == 48u && off == 64u, "exact fit -> out=48, off=64");

        // Exhausted: next 1B fails and leaves off/out untouched
        const size_t prev_out = out;
        check(!cuda_agg_defer_save_try_reserve(off, 64u, 1u, out), "1B after full slot -> false");
        check(off == 64u && out == prev_out, "exhausted leaves off and out_off untouched");
    }

    // Exact unaligned tail fit + subsequent alignment push past capacity
    {
        size_t off = 0u;
        size_t out = 0u;
        check(cuda_agg_defer_save_try_reserve(off, 20u, 20u, out), "exact unaligned 20B in 20B slot");
        check(out == 0u && off == 20u, "20B in 20B -> out=0, off=20");
        check(!cuda_agg_defer_save_try_reserve(off, 20u, 1u, out), "aligned 32 > 20 -> false");
        check(off == 20u && out == 0u, "failed align past slot leaves off untouched");
    }

    // Capacity exhaustion fallback allows a smaller subsequent reservation to succeed
    {
        size_t off = 0u;
        size_t out = 0u;
        const size_t gdn_bytes = 2306867u;  // ~2.20 MiB, intentionally unaligned
        check(cuda_agg_defer_save_try_reserve(off, kCudaAggSaveSnapSlotBytes, gdn_bytes, out),
              "reserve ~2.20 MiB GDN state in 4 MiB slot");
        check(out == 0u && off == gdn_bytes, "GDN state -> out=0");

        // Second 2.20 MiB exceeds 4 MiB -> fallback (returns false without mutating off)
        const size_t saved_off = off;
        size_t fail_out = 12345u;
        check(!cuda_agg_defer_save_try_reserve(off, kCudaAggSaveSnapSlotBytes, gdn_bytes, fail_out),
              "second ~2.20 MiB exceeds 4 MiB -> false");
        check(off == saved_off && fail_out == 12345u, "failed reserve keeps off and out_off intact");

        // Smaller tail copy still fits at next 16-byte aligned offset
        size_t tail_out = 0u;
        check(cuda_agg_defer_save_try_reserve(off, kCudaAggSaveSnapSlotBytes, 1024u, tail_out),
              "smaller 1024B copy after failed large copy fits");
        check((tail_out % 16u) == 0u && tail_out >= saved_off && tail_out < saved_off + 16u,
              "smaller copy starts at 16-byte aligned offset");
        check(off == tail_out + 1024u, "smaller copy advances off");
    }

    // Overflow safety: off near SIZE_MAX, bytes == SIZE_MAX, off > slot_bytes
    {
        constexpr size_t kMax = std::numeric_limits<size_t>::max();
        size_t off = kMax - 5u;
        size_t out = 42u;
        check(!cuda_agg_defer_save_try_reserve(off, kMax, 1u, out), "align overflow near SIZE_MAX -> false");
        check(off == kMax - 5u && out == 42u, "align overflow leaves off/out untouched");

        off = kMax;
        check(!cuda_agg_defer_save_try_reserve(off, kMax, 1u, out), "off=SIZE_MAX -> false");
        check(off == kMax && out == 42u, "off=SIZE_MAX leaves off/out untouched");

        off = 16u;
        check(!cuda_agg_defer_save_try_reserve(off, 4096u, kMax, out), "bytes=SIZE_MAX -> false");
        check(off == 16u && out == 42u, "bytes=SIZE_MAX leaves off/out untouched");

        off = 16u;
        check(!cuda_agg_defer_save_try_reserve(off, 4096u, kMax - 8u, out), "aligned+bytes wrap -> false");
        check(off == 16u && out == 42u, "aligned+bytes wrap leaves off/out untouched");

        off = 100u;
        check(!cuda_agg_defer_save_try_reserve(off, 64u, 1u, out), "off > slot_bytes -> false");
        check(off == 100u && out == 42u, "off > slot_bytes leaves off/out untouched");
    }

    // PendingSaveD2h aggregate initialization and default initialization
    {
        uint8_t buf[16] = {};
        PendingSaveD2h def{};
        check(def.host_dst == nullptr && def.snap_off == 0u && def.bytes == 0u, "PendingSaveD2h defaults");
        PendingSaveD2h item{buf, 32u, 16u};
        check(item.host_dst == buf && item.snap_off == 32u && item.bytes == 16u, "PendingSaveD2h aggregate init");
    }
}

}  // namespace

int main() {
    test_env_parser();
    test_default_and_backend_policy();
    test_try_reserve();
    std::printf("cuda_agg_defer_save_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
