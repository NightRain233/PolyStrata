#include "ple_global_prefetch.hpp"

#if defined(STRATA_PLE_TEST_WITH_QWEN4)
#include "gguf_types.hpp"
#include "qwen4.hpp"
#include "runtime.hpp"
#include "strata/ngram/ple_reader.hpp"
#else
#define STRATA_POLY_SHARDS_ONLY 1
#include "runtime.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace strata::poly;

static void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "ple_global_prefetch_test FAILED: %s\n", what);
        std::exit(1);
    }
}

template <class Fn>
static void require_throws_naming(Fn&& fn, const char* expected_substr, const char* what) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        if (std::strstr(e.what(), expected_substr) != nullptr) return;
        std::fprintf(stderr, "ple_global_prefetch_test FAILED (%s): unexpected error message: %s\n", what, e.what());
        std::exit(1);
    }
    std::fprintf(stderr, "ple_global_prefetch_test FAILED (%s): did not throw std::runtime_error\n", what);
    std::exit(1);
}

static void test_env_parsing() {
    // STRATA_PLE_GLOBAL_PREFETCH: unset / empty -> default OFF (false)
    require(!parse_ple_global_prefetch_env(nullptr), "unset STRATA_PLE_GLOBAL_PREFETCH must default OFF");
    require(!parse_ple_global_prefetch_env(""), "empty STRATA_PLE_GLOBAL_PREFETCH must default OFF");
    for (const char* v : {"0", "off", "OFF", "false", "False", "FALSE"}) {
        require(!parse_ple_global_prefetch_env(v), "falsy STRATA_PLE_GLOBAL_PREFETCH value failed");
    }
    for (const char* v : {"1", "on", "ON", "true", "True", "TRUE"}) {
        require(parse_ple_global_prefetch_env(v), "truthy STRATA_PLE_GLOBAL_PREFETCH value failed");
    }
    for (const char* bad : {"2", "-1", "yes", "no", "auto", " 1", "1 ", "enabled"}) {
        require_throws_naming([&] { (void) parse_ple_global_prefetch_env(bad); }, "STRATA_PLE_GLOBAL_PREFETCH",
                              "invalid STRATA_PLE_GLOBAL_PREFETCH must throw naming env var");
    }

    // STRATA_PLE_PROMPT_HOT_MIB: unset / empty -> default 32; valid 0..512; invalid throws naming env var
    require(parse_ple_prompt_hot_mib_env(nullptr) == 32, "unset STRATA_PLE_PROMPT_HOT_MIB must default to 32");
    require(parse_ple_prompt_hot_mib_env("") == 32, "empty STRATA_PLE_PROMPT_HOT_MIB must default to 32");
    require(parse_ple_prompt_hot_mib_env("0") == 0, "STRATA_PLE_PROMPT_HOT_MIB=0 must return 0");
    require(parse_ple_prompt_hot_mib_env("1") == 1, "STRATA_PLE_PROMPT_HOT_MIB=1 must return 1");
    require(parse_ple_prompt_hot_mib_env("32") == 32, "STRATA_PLE_PROMPT_HOT_MIB=32 must return 32");
    require(parse_ple_prompt_hot_mib_env("512") == 512, "STRATA_PLE_PROMPT_HOT_MIB=512 must return 512");
    for (const char* bad : {"-1", "513", "1024", "9999999999999999999999999", "32m", "abc", " 32", "+32", "32 "}) {
        require_throws_naming([&] { (void) parse_ple_prompt_hot_mib_env(bad); }, "STRATA_PLE_PROMPT_HOT_MIB",
                              "invalid STRATA_PLE_PROMPT_HOT_MIB must throw naming env var");
    }
    std::printf("  [PASS] test_env_parsing\n");
}

static void test_metal_18gib_tier_defaults() {
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    static_assert(kMetal16GbTierMaxBytes == 18ull * kGiB, "kMetal16GbTierMaxBytes must be 18 GiB");

    // 1. should_metal_auto_ple_direct(): ONLY <= 18 GiB Metal + qwen4exp + unset CLI/env
    require(should_metal_auto_ple_direct(true, true, 0, false, nullptr, 16 * kGiB),
            "16 GiB Metal qwen4exp must auto-enable --ple-direct");
    require(should_metal_auto_ple_direct(true, true, 0, false, "", 18 * kGiB),
            "18 GiB Metal qwen4exp must auto-enable --ple-direct");
    require(!should_metal_auto_ple_direct(true, true, 0, false, nullptr, 18 * kGiB + 1),
            "> 18 GiB Metal must NOT auto-enable --ple-direct");
    require(!should_metal_auto_ple_direct(true, true, 0, false, nullptr, 24 * kGiB),
            "24 GiB Metal must NOT auto-enable --ple-direct");
    require(!should_metal_auto_ple_direct(true, true, 0, false, nullptr, 64 * kGiB),
            "64 GiB Metal must NOT auto-enable --ple-direct");
    require(!should_metal_auto_ple_direct(true, true, 0, false, nullptr, 0),
            "unknown RAM (0) must NOT auto-enable --ple-direct");
    require(!should_metal_auto_ple_direct(false, true, 0, false, nullptr, 16 * kGiB),
            "non-Metal backends must NOT auto-enable --ple-direct");
    require(!should_metal_auto_ple_direct(true, false, 0, false, nullptr, 16 * kGiB),
            "non-qwen4exp models must NOT auto-enable --ple-direct");
    // Explicit rollbacks / overrides: --ple-mmap (ple_direct_explicit=true), STRATA_PLE_DIRECT=0/1/auto
    require(!should_metal_auto_ple_direct(true, true, 0, true, nullptr, 16 * kGiB),
            "explicit --ple-mmap rollback must keep ple_direct=0 on 16 GiB Metal");
    require(!should_metal_auto_ple_direct(true, true, 0, false, "0", 16 * kGiB),
            "STRATA_PLE_DIRECT=0 rollback must keep ple_direct=0 on 16 GiB Metal");
    require(!should_metal_auto_ple_direct(true, true, 1, true, nullptr, 16 * kGiB),
            "already ple_direct=1 returns false from auto-enabler");
    require(!should_metal_auto_ple_direct(true, true, -1, true, "auto", 16 * kGiB),
            "explicit STRATA_PLE_DIRECT=auto must not be overridden");

    // 2. resolve_ple_global_prefetch_env(): default ON strictly on <= 18 GiB Metal + ple_direct
    require(resolve_ple_global_prefetch_env(nullptr, true, true, 16 * kGiB),
            "16 GiB Metal direct PLE must default STRATA_PLE_GLOBAL_PREFETCH ON");
    require(resolve_ple_global_prefetch_env("", true, true, 18 * kGiB),
            "18 GiB Metal direct PLE must default STRATA_PLE_GLOBAL_PREFETCH ON");
    require(!resolve_ple_global_prefetch_env(nullptr, true, false, 16 * kGiB),
            "16 GiB Metal mmap PLE must default STRATA_PLE_GLOBAL_PREFETCH OFF");
    require(!resolve_ple_global_prefetch_env(nullptr, true, true, 24 * kGiB),
            "24 GiB Metal direct PLE must default STRATA_PLE_GLOBAL_PREFETCH OFF");
    require(!resolve_ple_global_prefetch_env(nullptr, true, true, 64 * kGiB),
            "64 GiB Metal direct PLE must default STRATA_PLE_GLOBAL_PREFETCH OFF");
    require(!resolve_ple_global_prefetch_env(nullptr, true, false, 64 * kGiB),
            "64 GiB Metal mmap PLE must default STRATA_PLE_GLOBAL_PREFETCH OFF");
    require(!resolve_ple_global_prefetch_env(nullptr, false, true, 16 * kGiB),
            "non-Metal direct PLE must default STRATA_PLE_GLOBAL_PREFETCH OFF");
    require(!resolve_ple_global_prefetch_env(nullptr, true, true, 0),
            "unknown RAM (0) must default STRATA_PLE_GLOBAL_PREFETCH OFF");

    // Explicit rollback & opt-in overrides
    require(!resolve_ple_global_prefetch_env("0", true, true, 16 * kGiB),
            "STRATA_PLE_GLOBAL_PREFETCH=0 must roll back on 16 GiB Metal direct PLE");
    require(!resolve_ple_global_prefetch_env("off", true, true, 16 * kGiB),
            "STRATA_PLE_GLOBAL_PREFETCH=off must roll back on 16 GiB Metal direct PLE");
    require(resolve_ple_global_prefetch_env("1", true, true, 64 * kGiB),
            "STRATA_PLE_GLOBAL_PREFETCH=1 must opt in on 64 GiB Metal direct PLE");
    require(resolve_ple_global_prefetch_env("1", true, false, 64 * kGiB),
            "STRATA_PLE_GLOBAL_PREFETCH=1 must opt in on mmap batch dedup");
    require(resolve_ple_global_prefetch_env("on", false, true, 16 * kGiB),
            "STRATA_PLE_GLOBAL_PREFETCH=on must opt in on non-Metal backends");
    require_throws_naming([&] { (void) resolve_ple_global_prefetch_env("bogus", true, true, 16 * kGiB); },
                          "STRATA_PLE_GLOBAL_PREFETCH", "invalid STRATA_PLE_GLOBAL_PREFETCH must throw");

    std::printf("  [PASS] test_metal_18gib_tier_defaults\n");
}

static void test_metal_verified_tier_ple_defaults() {
    constexpr uint64_t kGiB = uint64_t(1) << 30;

    // 1. should_metal_auto_ple_direct() on 24 GiB (> 18 GiB) Metal:
    require(!should_metal_auto_ple_direct(true, true, 0, false, nullptr, 24 * kGiB),
            "24 GiB Metal with default tier_auto_ple_direct=false must stay false");
    require(!should_metal_auto_ple_direct(true, true, 0, false, nullptr, 24 * kGiB, false),
            "24 GiB Metal with tier_auto_ple_direct=false must stay false");
    require(should_metal_auto_ple_direct(true, true, 0, false, nullptr, 24 * kGiB, true),
            "24 GiB Metal qwen4exp with tier_auto_ple_direct=true must auto-enable --ple-direct");
    require(should_metal_auto_ple_direct(true, true, 0, false, "", 24 * kGiB, true),
            "24 GiB Metal qwen4exp with empty env and tier_auto_ple_direct=true must auto-enable --ple-direct");

    // 2. Explicit rollback & gate precedence on 24 GiB Metal with tier_auto_ple_direct=true:
    require(!should_metal_auto_ple_direct(true, true, 0, true, nullptr, 24 * kGiB, true),
            "explicit --ple-mmap (ple_direct_explicit=true) must roll back 24 GiB tier auto --ple-direct");
    require(!should_metal_auto_ple_direct(true, true, 0, false, "0", 24 * kGiB, true),
            "STRATA_PLE_DIRECT=0 must roll back 24 GiB tier auto --ple-direct");
    require(!should_metal_auto_ple_direct(true, true, 0, false, "auto", 24 * kGiB, true),
            "STRATA_PLE_DIRECT=auto must not be overridden on 24 GiB tier");
    require(!should_metal_auto_ple_direct(true, true, 0, false, "1", 24 * kGiB, true),
            "STRATA_PLE_DIRECT=1 must not re-trigger auto-enabler on 24 GiB tier");
    require(!should_metal_auto_ple_direct(true, true, -1, false, nullptr, 24 * kGiB, true),
            "ple_direct_opt=-1 must not be overridden on 24 GiB tier");
    require(!should_metal_auto_ple_direct(true, true, 1, false, nullptr, 24 * kGiB, true),
            "ple_direct_opt=1 must return false from auto-enabler on 24 GiB tier");
    require(!should_metal_auto_ple_direct(true, false, 0, false, nullptr, 24 * kGiB, true),
            "non-qwen4exp models must stay false even with tier_auto_ple_direct=true");
    require(!should_metal_auto_ple_direct(false, true, 0, false, nullptr, 24 * kGiB, true),
            "non-Metal backends must stay false even with tier_auto_ple_direct=true");

    // 3. <= 18 GiB Metal stays byte-identical even when tier_auto_ple_direct / tier_default are false:
    require(should_metal_auto_ple_direct(true, true, 0, false, nullptr, 16 * kGiB, false),
            "16 GiB Metal must remain true even when tier_auto_ple_direct=false");
    require(should_metal_auto_ple_direct(true, true, 0, false, nullptr, 18 * kGiB, false),
            "18 GiB Metal must remain true even when tier_auto_ple_direct=false");
    require(resolve_ple_global_prefetch_env(nullptr, true, true, 16 * kGiB, false),
            "16 GiB Metal direct PLE must remain true even when tier_default=false");
    require(resolve_ple_global_prefetch_env(nullptr, true, true, 18 * kGiB, false),
            "18 GiB Metal direct PLE must remain true even when tier_default=false");

    // 4. resolve_ple_global_prefetch_env() on 24 GiB Metal with tier_default:
    require(resolve_ple_global_prefetch_env(nullptr, true, true, 24 * kGiB, true),
            "24 GiB Metal with tier_default=true and ple_direct=true must default ON when env unset");
    require(resolve_ple_global_prefetch_env("", true, true, 24 * kGiB, true),
            "24 GiB Metal with tier_default=true and ple_direct=true must default ON when env empty");
    require(!resolve_ple_global_prefetch_env(nullptr, true, false, 24 * kGiB, true),
            "24 GiB Metal with tier_default=true and ple_direct=false must default OFF");
    require(!resolve_ple_global_prefetch_env(nullptr, true, true, 24 * kGiB, false),
            "24 GiB Metal with tier_default=false and ple_direct=true must default OFF");
    require(!resolve_ple_global_prefetch_env(nullptr, true, false, 24 * kGiB, false),
            "24 GiB Metal with tier_default=false and ple_direct=false must default OFF");
    require(!resolve_ple_global_prefetch_env("0", true, true, 24 * kGiB, true),
            "STRATA_PLE_GLOBAL_PREFETCH=0 must override tier_default=true on 24 GiB Metal");
    require(!resolve_ple_global_prefetch_env("off", true, true, 24 * kGiB, true),
            "STRATA_PLE_GLOBAL_PREFETCH=off must override tier_default=true on 24 GiB Metal");
    require(resolve_ple_global_prefetch_env("1", true, false, 24 * kGiB, false),
            "STRATA_PLE_GLOBAL_PREFETCH=1 must override tier_default=false and ple_direct=false on 24 GiB Metal");
    require_throws_naming([&] { (void) resolve_ple_global_prefetch_env("bogus", true, true, 24 * kGiB, true); },
                          "STRATA_PLE_GLOBAL_PREFETCH",
                          "invalid STRATA_PLE_GLOBAL_PREFETCH must throw on 24 GiB Metal tier");

    // 5. Non-Metal (CUDA/HIP/SYCL) behavior remains unchanged:
    require(!resolve_ple_global_prefetch_env(nullptr, false, true, 16 * kGiB, false),
            "non-Metal with tier_default=false must remain OFF regardless of host_ram_bytes");
    require(resolve_ple_global_prefetch_env(nullptr, false, true, 24 * kGiB, true),
            "non-Metal with tier_default=true and ple_direct=true must remain ON");
    require(!resolve_ple_global_prefetch_env(nullptr, false, false, 24 * kGiB, true),
            "non-Metal with tier_default=true and ple_direct=false must remain OFF");

    std::printf("  [PASS] test_metal_verified_tier_ple_defaults\n");
}

static void test_cuda_auto_ple_direct() {
    // 1. Happy paths: whitelisted CUDA tier + qwen4exp + win_direct_mode != 0 + no CLI/env override.
    require(should_cuda_auto_ple_direct(true, 0, false, nullptr, -1, true),
            "CUDA tier auto_ple_direct with win_direct_mode=-1 (auto) must enable --ple-direct");
    require(should_cuda_auto_ple_direct(true, 0, false, "", 1, true),
            "CUDA tier auto_ple_direct with empty env and win_direct_mode=1 must enable --ple-direct");

    // 2. Non-target / gate-off paths.
    require(!should_cuda_auto_ple_direct(true, 0, false, nullptr, -1, false),
            "tier_auto_ple_direct=false (other tiers / AUTOTUNE=0) must stay false");
    require(!should_cuda_auto_ple_direct(false, 0, false, nullptr, -1, true),
            "non-qwen4 model must stay false");
    require(!should_cuda_auto_ple_direct(true, 0, false, nullptr, 0, true),
            "STRATA_POLY_WIN_DIRECT=0 (win_direct_mode=0) must keep --ple-direct off");

    // 3. Explicit CLI and env precedence / rollback cases.
    require(!should_cuda_auto_ple_direct(true, 0, true, nullptr, -1, true),
            "explicit --ple-mmap (ple_direct_explicit=true) must roll back auto --ple-direct");
    require(!should_cuda_auto_ple_direct(true, 1, true, nullptr, -1, true),
            "explicit --ple-direct already set must return false from auto-enabler");
    require(!should_cuda_auto_ple_direct(true, 1, false, nullptr, -1, true),
            "non-zero ple_direct_opt=1 must return false from auto-enabler");
    require(!should_cuda_auto_ple_direct(true, -1, false, nullptr, -1, true),
            "non-zero ple_direct_opt=-1 (auto) must return false from auto-enabler");
    require(!should_cuda_auto_ple_direct(true, 0, false, "0", -1, true),
            "STRATA_PLE_DIRECT=0 must roll back auto --ple-direct");
    require(!should_cuda_auto_ple_direct(true, 0, true, "0", -1, true),
            "STRATA_PLE_DIRECT=0 with explicit flag must roll back auto --ple-direct");
    require(!should_cuda_auto_ple_direct(true, 0, false, "1", -1, true),
            "STRATA_PLE_DIRECT=1 must not re-trigger auto-enabler");
    require(!should_cuda_auto_ple_direct(true, 1, true, "1", -1, true),
            "STRATA_PLE_DIRECT=1 with opt=1 must return false from auto-enabler");
    require(!should_cuda_auto_ple_direct(true, 0, false, "auto", -1, true),
            "STRATA_PLE_DIRECT=auto must not be overridden");
    require(!should_cuda_auto_ple_direct(true, -1, true, "auto", -1, true),
            "STRATA_PLE_DIRECT=auto with opt=-1 must not be overridden");

    // 4. Size-gated threshold (min_ple_bytes > 0 on sm120-8g-wddm-32g vs min_ple_bytes == 0 on sm89-16g-wddm-32g).
    constexpr uint64_t kMiB = uint64_t(1) << 20;
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    constexpr uint64_t kMin8G = uint64_t(8192) * kMiB;
    constexpr uint64_t kPle4_6G = uint64_t(4710) * kMiB;   // ~4.6 GiB small PLE table
    constexpr uint64_t kPle10_73G = uint64_t(10988) * kMiB;  // ~10.73 GiB large PLE table (e.g. IQ4_NL/Q8_0)

    // min_ple_bytes == 8 GiB: strictly gates on ple_bytes >= 8 GiB.
    require(!should_cuda_auto_ple_direct(true, 0, false, nullptr, -1, true, 0, kMin8G),
            "ple_bytes=0 with min_ple_bytes=8 GiB must stay false");
    require(!should_cuda_auto_ple_direct(true, 0, false, nullptr, -1, true, kPle4_6G, kMin8G),
            "4.6 GiB PLE (< 8 GiB) with min_ple_bytes=8 GiB must stay false");
    require(!should_cuda_auto_ple_direct(true, 0, false, nullptr, -1, true, kMin8G - 1, kMin8G),
            "8 GiB - 1 PLE with min_ple_bytes=8 GiB must stay false");
    require(should_cuda_auto_ple_direct(true, 0, false, nullptr, -1, true, kMin8G, kMin8G),
            "exact 8 GiB PLE with min_ple_bytes=8 GiB must auto-enable --ple-direct");
    require(should_cuda_auto_ple_direct(true, 0, false, "", 1, true, kPle10_73G, kMin8G),
            "10.73 GiB PLE (>= 8 GiB) with min_ple_bytes=8 GiB must auto-enable --ple-direct");

    // min_ple_bytes == 0 (sm89-16g-wddm-32g): unconditional regardless of ple_bytes.
    require(should_cuda_auto_ple_direct(true, 0, false, nullptr, -1, true, 0, 0),
            "min_ple_bytes=0 with ple_bytes=0 must remain unconditional true");
    require(should_cuda_auto_ple_direct(true, 0, false, nullptr, -1, true, kPle4_6G, 0),
            "min_ple_bytes=0 with 4.6 GiB PLE must remain unconditional true");
    require(should_cuda_auto_ple_direct(true, 0, false, nullptr, -1, true, kPle10_73G, 0),
            "min_ple_bytes=0 with 10.73 GiB PLE must remain unconditional true");

    // Explicit overrides, rollbacks, and non-target gates still win even when ple_bytes >= min_ple_bytes.
    require(!should_cuda_auto_ple_direct(true, 0, true, nullptr, -1, true, kPle10_73G, kMin8G),
            "--ple-mmap (ple_direct_explicit=true) must roll back large-PLE auto --ple-direct");
    require(!should_cuda_auto_ple_direct(true, 0, false, "0", -1, true, kPle10_73G, kMin8G),
            "STRATA_PLE_DIRECT=0 must roll back large-PLE auto --ple-direct");
    require(!should_cuda_auto_ple_direct(true, 0, false, "1", -1, true, kPle10_73G, kMin8G),
            "STRATA_PLE_DIRECT=1 must not re-trigger large-PLE auto-enabler");
    require(!should_cuda_auto_ple_direct(true, 0, false, "auto", -1, true, kPle10_73G, kMin8G),
            "STRATA_PLE_DIRECT=auto must not be overridden for large PLE");
    require(!should_cuda_auto_ple_direct(true, 0, false, nullptr, 0, true, kPle10_73G, kMin8G),
            "STRATA_POLY_WIN_DIRECT=0 (win_direct_mode=0) must block large-PLE auto --ple-direct");
    require(!should_cuda_auto_ple_direct(true, 0, false, nullptr, -1, false, kPle10_73G, kMin8G),
            "tier_auto_ple_direct=false (AUTOTUNE=0 / other tiers) must block large-PLE auto --ple-direct");
    require(!should_cuda_auto_ple_direct(false, 0, false, nullptr, -1, true, kPle10_73G, kMin8G),
            "non-qwen4 model must stay false even with large ple_bytes");
    require(!should_cuda_auto_ple_direct(true, 1, false, nullptr, -1, true, kPle10_73G, kMin8G),
            "already ple_direct_opt=1 must return false for large PLE");
    require(!should_cuda_auto_ple_direct(true, -1, false, nullptr, -1, true, kPle10_73G, kMin8G),
            "ple_direct_opt=-1 must return false for large PLE");
    (void) kGiB;

    // 5. resolve_ple_global_prefetch_env() CUDA tier_default + rollback precedence.
    require(resolve_ple_global_prefetch_env(nullptr, false, true, 0, true),
            "CUDA tier default + ple_direct=true must default STRATA_PLE_GLOBAL_PREFETCH ON");
    require(resolve_ple_global_prefetch_env("", false, true, 0, true),
            "CUDA tier default + empty env + ple_direct=true must default ON");
    require(!resolve_ple_global_prefetch_env(nullptr, false, false, 0, true),
            "CUDA tier default with ple_direct=false (mmap) must default OFF");
    require(!resolve_ple_global_prefetch_env(nullptr, false, true, 0, false),
            "CUDA tier default OFF with ple_direct=true must default OFF");
    require(!resolve_ple_global_prefetch_env("0", false, true, 0, true),
            "STRATA_PLE_GLOBAL_PREFETCH=0 must override CUDA tier default");
    require(resolve_ple_global_prefetch_env("1", false, false, 0, false),
            "STRATA_PLE_GLOBAL_PREFETCH=1 must override CUDA tier default OFF");

    std::printf("  [PASS] test_cuda_auto_ple_direct\n");
}

struct MinGgufTensorSpec {
    std::string name;
    std::vector<uint64_t> shape;  // F32 tensor shape
    uint8_t fill_seed = 1;
};

static uint64_t write_min_f32_gguf(const std::filesystem::path& path,
                                   const std::vector<std::pair<std::string, std::string>>& str_kvs,
                                   const std::vector<std::pair<std::string, uint32_t>>& u32_kvs,
                                   const std::vector<MinGgufTensorSpec>& tensors) {
    std::vector<uint8_t> buf;
    auto put = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    };
    auto put32 = [&](uint32_t v) { put(&v, sizeof(v)); };
    auto put64 = [&](uint64_t v) { put(&v, sizeof(v)); };
    auto puts = [&](const std::string& s) {
        put64((uint64_t) s.size());
        put(s.data(), s.size());
    };

    put32(0x46554747u);  // "GGUF"
    put32(3u);           // GGUF v3
    put64((uint64_t) tensors.size());
    put64((uint64_t) (str_kvs.size() + u32_kvs.size()));

    for (const auto& [k, v] : str_kvs) {
        puts(k);
        put32(8u);  // GGUF_TYPE_STRING
        puts(v);
    }
    for (const auto& [k, v] : u32_kvs) {
        puts(k);
        put32(4u);  // GGUF_TYPE_UINT32
        put32(v);
    }

    std::vector<uint64_t> offsets;
    std::vector<uint64_t> payload_bytes;
    uint64_t at = 0;
    for (const auto& t : tensors) {
        uint64_t elems = 1;
        for (uint64_t d : t.shape) elems *= d;
        const uint64_t nb = elems * sizeof(float);
        puts(t.name);
        put32((uint32_t) t.shape.size());
        for (uint64_t d : t.shape) put64(d);
        put32(0u);  // F32
        put64(at);
        offsets.push_back(at);
        payload_bytes.push_back(nb);
        at = (at + nb + 31u) & ~uint64_t(31u);
    }

    const uint64_t data_start = ((uint64_t) buf.size() + 31u) & ~uint64_t(31u);
    buf.resize((size_t) data_start, 0);
    for (size_t i = 0; i < tensors.size(); ++i) {
        buf.resize((size_t) (data_start + offsets[i]), 0);
        const size_t base = buf.size();
        buf.resize(base + (size_t) payload_bytes[i], 0);
        for (uint64_t b = 0; b < payload_bytes[i]; ++b) {
            buf[base + (size_t) b] = (uint8_t) ((tensors[i].fill_seed * 37u + b * 13u) & 0xFFu);
        }
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize) buf.size());
    require(out.good(), "failed to write synthetic GGUF shard");
    return (uint64_t) buf.size();
}

static void test_shards_release_single_tensor_shard() {
    namespace fs = std::filesystem;
    const auto stamp = (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path dir = fs::temp_directory_path() / ("polystrata_shards_release_test_" + std::to_string(stamp));
    struct Cleanup {
        fs::path d;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(d, ec);
        }
    } cleanup{dir};

    std::error_code ec;
    fs::create_directories(dir, ec);
    require(!ec, "failed to create temp directory for Shards test");

    // Case 1: 2-shard split model where shard 2 holds ONLY per_layer_token_embd.weight
    // (tested across both small <1 MiB and >2 MiB shard sizes so overlapping and disjoint 1 MiB head/tail match).
    for (uint64_t ple_rows : {uint64_t(8), uint64_t(36864)}) {  // 8*16*4B (<1 MiB) and 36864*16*4B (~2.25 MiB >2 MiB)
        const std::string tag = ple_rows > 1000 ? "q4big" : "q4";
        const fs::path s0 = dir / (tag + "-00001-of-00002.gguf");
        const fs::path s1 = dir / (tag + "-00002-of-00002.gguf");
        const uint64_t sz0 = write_min_f32_gguf(
            s0, {{"general.architecture", "qwen4exp"}}, {{"split.no", 0u}, {"split.count", 2u}},
            {{"token_embd.weight", {8, 4}, 3}, {"output.weight", {8, 4}, 5}});
        const uint64_t sz1 = write_min_f32_gguf(
            s1, {}, {{"split.no", 1u}, {"split.count", 2u}},
            {{"per_layer_token_embd.weight", {16, ple_rows}, 9}});

        Shards sh(s0.string());
        require(sh.paths().size() == 2, "2-shard model must report 2 paths");
        require(sh.bytes() == sz0 + sz1, "initial bytes() must equal sum of shard sizes");
        const auto v_before = sh.views();
        require(v_before.size() == 2 && v_before[0].first != nullptr && v_before[0].second == sz0 &&
                    v_before[1].first != nullptr && v_before[1].second == sz1,
                "both shard views must be mapped before release");

        // Snapshot exact identity_spans() BEFORE releasing shard 1 (copying head/tail bytes).
        const auto id_before = sh.identity_spans();
        require(id_before.size() == 2, "identity_spans() must have 2 entries before release");
        struct SavedId {
            uint64_t size = 0;
            size_t edge = 0;
            std::vector<uint8_t> head;
            std::vector<uint8_t> tail;
        };
        std::array<SavedId, 2> saved{};
        for (size_t i = 0; i < 2; ++i) {
            const size_t expected_sz = (i == 0) ? (size_t) sz0 : (size_t) sz1;
            const size_t expected_edge = std::min<size_t>(expected_sz, size_t(1) << 20);
            require(id_before[i].size == expected_sz && id_before[i].edge == expected_edge &&
                        id_before[i].head != nullptr && id_before[i].tail != nullptr,
                    "pre-release identity_spans() entry must match shard size and edge");
            saved[i].size = id_before[i].size;
            saved[i].edge = id_before[i].edge;
            saved[i].head.assign(id_before[i].head, id_before[i].head + id_before[i].edge);
            saved[i].tail.assign(id_before[i].tail, id_before[i].tail + id_before[i].edge);
        }
        if (ple_rows > 1000) {
            require(saved[1].edge == (size_t(1) << 20), ">2 MiB shard edge must clamp to 1 MiB");
            require(saved[1].head != saved[1].tail, ">2 MiB shard head and tail slices must be distinct");
        }

        const strata::TensorInfo* te_before = sh.find("token_embd.weight");
        const strata::TensorInfo* ple_before = sh.find("per_layer_token_embd.weight");
        require(te_before != nullptr && ple_before != nullptr, "expected tensors must be found before release");
        require(sh.place(sh.data(*ple_before)).first == 1, "PLE tensor must reside in shard 1");

        // Guardrails before releasing shard 1: unknown tensor and shard-0 tensor must not release.
        require(!sh.release_single_tensor_shard("does_not_exist.weight"),
                "unknown tensor name must return false");
        require(!sh.release_single_tensor_shard("token_embd.weight"),
                "shard 0 tensor must never be released");

        // Release dedicated PLE shard 1.
        require(sh.release_single_tensor_shard("per_layer_token_embd.weight"),
                "dedicated single-tensor shard 1 must be released");
        // Idempotent repeat call.
        require(!sh.release_single_tensor_shard("per_layer_token_embd.weight"),
                "repeated release_single_tensor_shard() must be idempotent false");

        // Post-release invariants: bytes(), paths(), identity_spans(), shard 0 metadata & tensors preserved;
        // shard 1 view is {nullptr, 0}.
        require(sh.find("per_layer_token_embd.weight") == nullptr,
                "released tensor must be removed from where_");
        require(sh.bytes() == sz0 + sz1,
                "bytes() must remain total opened file bytes after shard release");
        require(sh.paths().size() == 2 && sh.paths()[0] == s0.string() && sh.paths()[1] == s1.string(),
                "paths() order and count must stay intact after release");
        const auto v_after = sh.views();
        require(v_after.size() == 2 && v_after[0].first != nullptr && v_after[0].second == sz0 &&
                    v_after[1].first == nullptr && v_after[1].second == 0,
                "released shard view must be {nullptr, 0} while shard 0 view stays mapped");
        const auto id_after = sh.identity_spans();
        require(id_after.size() == 2, "identity_spans() must retain 2 entries after release");
        for (size_t i = 0; i < 2; ++i) {
            require(id_after[i].size == saved[i].size && id_after[i].edge == saved[i].edge &&
                        id_after[i].head != nullptr && id_after[i].tail != nullptr,
                    "post-release identity_spans() size/edge/pointers must match pre-release");
            require(std::memcmp(id_after[i].head, saved[i].head.data(), saved[i].edge) == 0,
                    "post-release identity_spans() head bytes must be byte-for-byte identical");
            require(std::memcmp(id_after[i].tail, saved[i].tail.data(), saved[i].edge) == 0,
                    "post-release identity_spans() tail bytes must be byte-for-byte identical");
        }
        const strata::MetaValue* arch = sh.get("general.architecture");
        require(arch != nullptr && arch->s == "qwen4exp", "shard 0 metadata must remain readable");
        const strata::TensorInfo* te_after = sh.find("token_embd.weight");
        require(te_after != nullptr && sh.place(sh.data(*te_after)).first == 0,
                "shard 0 tensors and place() must remain intact");
        require(sh.data(*te_after)[0] == (uint8_t) ((3u * 37u) & 0xFFu),
                "shard 0 tensor payload bytes must remain intact");
        size_t seen = 0;
        sh.each([&](const strata::TensorInfo& t) {
            require(t.name != "per_layer_token_embd.weight", "each() must not visit released tensor");
            ++seen;
        });
        require(seen == 2, "each() must visit exactly the 2 remaining shard-0 tensors");
    }

    // Case 2: Single-shard model containing exclusively per_layer_token_embd.weight (idx == 0) must NEVER release.
    {
        const fs::path solo = dir / "solo_ple.gguf";
        const uint64_t sz = write_min_f32_gguf(
            solo, {{"general.architecture", "qwen4exp"}}, {},
            {{"per_layer_token_embd.weight", {16, 4}, 11}});
        Shards sh(solo.string());
        require(!sh.release_single_tensor_shard("per_layer_token_embd.weight"),
                "shard 0 must NEVER be released even when it holds only 1 tensor");
        require(sh.find("per_layer_token_embd.weight") != nullptr, "shard 0 tensor must stay present");
        const auto v = sh.views();
        require(v.size() == 1 && v[0].first != nullptr && v[0].second == sz, "shard 0 view must stay mapped");
    }

    // Case 3: 2-shard model where shard 2 holds 2 tensors (PLE + extra) must NEVER release.
    {
        const fs::path s0 = dir / "multi-00001-of-00002.gguf";
        const fs::path s1 = dir / "multi-00002-of-00002.gguf";
        const uint64_t sz0 = write_min_f32_gguf(
            s0, {{"general.architecture", "qwen4exp"}}, {{"split.no", 0u}, {"split.count", 2u}},
            {{"token_embd.weight", {8, 4}, 2}});
        const uint64_t sz1 = write_min_f32_gguf(
            s1, {}, {{"split.no", 1u}, {"split.count", 2u}},
            {{"per_layer_token_embd.weight", {16, 4}, 7}, {"extra.weight", {8, 4}, 13}});

        Shards sh(s0.string());
        require(!sh.release_single_tensor_shard("per_layer_token_embd.weight"),
                "shard with >1 tensors must NEVER be released");
        require(sh.find("per_layer_token_embd.weight") != nullptr && sh.find("extra.weight") != nullptr,
                "multi-tensor shard tensors must stay present");
        const auto v = sh.views();
        require(v.size() == 2 && v[0].first != nullptr && v[0].second == sz0 &&
                    v[1].first != nullptr && v[1].second == sz1,
                "multi-tensor shard views must stay mapped");
    }

    std::printf("  [PASS] test_shards_release_single_tensor_shard\n");
}

struct SyntheticPleTable {
    static constexpr int kNgram = 3;
    static constexpr int kPerGram = 4;
    static constexpr int kNHeads = (kNgram - 1) * kPerGram;  // 8
    static constexpr int kHeadDim = 16;
    static constexpr size_t kRowBytes = (size_t) kHeadDim * sizeof(float);  // 64 bytes (F32)
    static constexpr uint64_t kRows = 2048;
    static constexpr int32_t kEos = 2;

    std::vector<uint64_t> mult = {1000003ull, 1000033ull, 1000037ull};
    std::vector<uint64_t> offsets;
    std::vector<uint64_t> vocab_sizes;
    std::vector<uint8_t> table;

    SyntheticPleTable() {
        offsets.resize(kNHeads);
        vocab_sizes.resize(kNHeads);
        for (int h = 0; h < kNHeads; ++h) {
            offsets[(size_t) h] = (uint64_t) h * 256ull;
            vocab_sizes[(size_t) h] = 256ull;
        }
        table.resize((size_t) kRows * kRowBytes);
        for (uint64_t r = 0; r < kRows; ++r) {
            float* dst = reinterpret_cast<float*>(table.data() + (size_t) r * kRowBytes);
            for (int d = 0; d < kHeadDim; ++d) {
                dst[d] = (float) ((int) ((r * 31ull + (uint64_t) d * 17ull + 5ull) % 4096ull) - 2048) * 0.0625f;
            }
        }
    }

    PleHashConfig config() const noexcept {
        PleHashConfig c;
        c.ngram = kNgram;
        c.per_gram = kPerGram;
        c.n_heads = kNHeads;
        c.eos = kEos;
        c.table_rows = kRows;
        c.row_bytes = kRowBytes;
        c.mult = mult.data();
        c.offsets = offsets.data();
        c.vocab_sizes = vocab_sizes.data();
        return c;
    }

    const uint8_t* direct_row(uint32_t r) const noexcept {
        return table.data() + (size_t) r * kRowBytes;
    }
};

static std::vector<int32_t> build_multiwindow_prompt(int win_stride, int n_full_wins, int tail_n) {
    const int total = win_stride * n_full_wins + tail_n;
    std::vector<int32_t> toks((size_t) total, 0);
    // Repeated phrase appearing in EVERY window (high-frequency heavy hitters, win_count == n_full_wins + 1)
    const int32_t all_win_phrase[] = {101, 202, 303, 404, 505, 606, 707, 808};
    // Phrase appearing only in windows 0 and 2 (win_count == 2)
    const int32_t two_win_phrase[] = {1111, 2222, 3333, 4444, 5555};
    // Unique-per-window tokens plus intra-window duplicates plus EOS cuts
    for (int i = 0; i < total; ++i) {
        const int w = i / win_stride;
        const int off = i % win_stride;
        if (off < 8) {
            toks[(size_t) i] = all_win_phrase[off];
        } else if (off >= 8 && off < 13 && (w == 0 || w == 2)) {
            toks[(size_t) i] = two_win_phrase[off - 8];
        } else if (off == 14) {
            toks[(size_t) i] = SyntheticPleTable::kEos;  // exercise EOS cut semantics
        } else if (off >= 16 && off < 24) {
            // Repeats within the same window only (distinct per window)
            toks[(size_t) i] = 10000 + w * 100 + (off % 4);
        } else {
            toks[(size_t) i] = 50000 + i * 7 + (w * 13);
        }
    }
    return toks;
}

static void test_planner_and_window_dedup() {
    SyntheticPleTable tbl;
    const PleHashConfig cfg = tbl.config();
    constexpr int kWinStride = 64;
    constexpr int kFullWins = 3;
    constexpr int kTail = 29;
    const std::vector<int32_t> prompt = build_multiwindow_prompt(kWinStride, kFullWins, kTail);
    const int64_t total_n = (int64_t) prompt.size();
    const int64_t pos0 = 17;  // non-zero resumed prompt start
    std::array<int32_t, 8> init_prev{};
    init_prev.fill(-1);
    init_prev[0] = 777;  // token at pos0 - 1
    init_prev[1] = 888;  // token at pos0 - 2

    auto get_prompt_prev_for_window = [&](int64_t wp0) -> std::array<int32_t, 8> {
        std::array<int32_t, 8> pc{};
        pc.fill(-1);
        for (int s = 1; s < cfg.ngram; ++s) {
            const int64_t pp = wp0 - s;
            if (pp < 0) pc[(size_t) (s - 1)] = -1;
            else if (pp >= pos0) pc[(size_t) (s - 1)] = prompt[(size_t) (pp - pos0)];
            else pc[(size_t) (s - 1)] = init_prev[(size_t) (pos0 - pp - 1)];
        }
        return pc;
    };

    // Reference direct row lookup for every (t, h)
    std::vector<uint32_t> expected_rows((size_t) total_n * (size_t) cfg.n_heads);
    std::unordered_map<uint32_t, std::unordered_set<int>> row_windows;
    for (int64_t t = 0; t < total_n; ++t) {
        const int w = (int) (t / kWinStride);
        const int64_t p = pos0 + t;
        uint32_t* dst = expected_rows.data() + (size_t) t * (size_t) cfg.n_heads;
        ple_hash_token_rows(
            cfg, prompt[(size_t) t],
            [&](int s) -> int32_t {
                const int64_t pp = p - s;
                if (pp < 0) return -1;
                if (pp >= pos0) return prompt[(size_t) (pp - pos0)];
                return init_prev[(size_t) (pos0 - pp - 1)];
            },
            dst);
        for (int h = 0; h < cfg.n_heads; ++h) row_windows[dst[h]].insert(w);
    }

    size_t true_repeated = 0;
    for (const auto& [r, ws] : row_windows) {
        if (ws.size() >= 2) ++true_repeated;
    }
    require(true_repeated > 20, "synthetic multi-window prompt should have >20 cross-window repeated rows");

    // Helper to simulate issuing/collecting all 4 windows and verifying bit-for-bit raw byte parity.
    auto run_scenario = [&](size_t max_hot_rows, bool expect_hot_hits) -> std::pair<size_t, size_t> {
        PlePromptHotCache hot;
        if (max_hot_rows > 0) {
            hot.plan_with_max_rows(cfg, prompt.data(), total_n, pos0, init_prev, kWinStride, max_hot_rows);
            require(hot.keys.size() == std::min(true_repeated, max_hot_rows),
                    "hot cache key count must equal min(repeated_count, max_hot_rows)");
            require(std::is_sorted(hot.keys.begin(), hot.keys.end()), "hot.keys must be sorted ascending");
            require(hot.raw.size() == hot.keys.size() * cfg.row_bytes, "hot.raw size mismatch");
            // Every selected key must appear in >= 2 distinct windows
            for (uint32_t k : hot.keys) {
                require(row_windows[k].size() >= 2, "hot cache included a single-window row");
            }
        }

        size_t issue_calls = 0;
        size_t total_unique_issued = 0;
        size_t total_hot_unique_hits = 0;

        for (int64_t off = 0; off < total_n; off += kWinStride) {
            const int wn = (int) std::min<int64_t>(kWinStride, total_n - off);
            const int64_t wp0 = pos0 + off;
            const auto prev_ctx = get_prompt_prev_for_window(wp0);
            auto win = build_ple_window_job(cfg, wp0, prompt.data() + off, wn, prev_ctx, /*seq=*/0, hot);
            require(win != nullptr, "build_ple_window_job returned null");

            // unique_rows must be strictly ascending (deduplicated + sorted)
            for (size_t i = 1; i < win->unique_rows.size(); ++i) {
                require(win->unique_rows[i - 1] < win->unique_rows[i], "win->unique_rows not strictly ascending");
            }

            // Simulate single PleReader::issue() + collect() for this window
            if (!win->unique_rows.empty()) {
                ++issue_calls;
                total_unique_issued += win->unique_rows.size();
                for (size_t u = 0; u < win->unique_rows.size(); ++u) {
                    const uint32_t row = win->unique_rows[u];
                    std::memcpy(win->raw.data() + u * cfg.row_bytes, tbl.direct_row(row), cfg.row_bytes);
                }
            }
            hot.apply_fills(*win);
            total_hot_unique_hits += (size_t) win->hot_hit_unique;

            // Verify bit-for-bit raw bytes for EVERY (t, h) in this window!
            for (int t = 0; t < wn; ++t) {
                for (int h = 0; h < cfg.n_heads; ++h) {
                    const uint8_t* got = ple_window_row_ptr(*win, hot, cfg.row_bytes, cfg.n_heads, 0, t, h);
                    const uint32_t exp_r = expected_rows[(size_t) (off + t) * (size_t) cfg.n_heads + (size_t) h];
                    const uint8_t* exp = tbl.direct_row(exp_r);
                    require(std::memcmp(got, exp, cfg.row_bytes) == 0,
                            "ple_window_row_ptr bytes mismatch vs direct row lookup");
                }
            }
        }

        require(issue_calls <= (size_t) (kFullWins + 1), "must issue at most once per window");
        if (expect_hot_hits) {
            require(total_hot_unique_hits > 0, "expected cross-window hot-cache hits");
        } else {
            require(total_hot_unique_hits == 0, "disabled hot cache must have 0 hot hits");
        }

        // Verify clear_and_release frees 100% of capacity
        hot.clear_and_release();
        require(hot.keys.capacity() == 0 && hot.ready.capacity() == 0 && hot.raw.capacity() == 0,
                "hot.clear_and_release() must drop capacity to 0");
        require(hot.raw_capacity_bytes() == 0, "hot.raw_capacity_bytes() must be 0 after release");
        return {issue_calls, total_unique_issued};
    };

    // Case A: Full hot cache (all cross-window repeated rows fit)
    const auto [issues_full, rows_full] = run_scenario(100000, /*expect_hot_hits=*/true);
    // Case B: Tight cap strictly smaller than true_repeated (e.g. cap = 8)
    const auto [issues_capped, rows_capped] = run_scenario(8, /*expect_hot_hits=*/true);
    // Case C: Disabled hot cache (max_hot_rows = 0)
    const auto [issues_off, rows_off] = run_scenario(0, /*expect_hot_hits=*/false);

    require(issues_full == 4 && issues_capped == 4 && issues_off == 4, "4 windows must issue once per window");
    require(rows_full < rows_capped && rows_capped < rows_off,
            "hot cache must strictly reduce total unique rows read across windows");

    // Case D: Repeated window whose rows are 100% in hot cache -> 0 issue() calls on second window!
    {
        std::vector<int32_t> twin((size_t) (2 * kWinStride));
        for (int i = 0; i < kWinStride; ++i) {
            twin[(size_t) i] = 300 + i;
            twin[(size_t) (kWinStride + i)] = 300 + i;
        }
        // Make the boundary context identical via EOS at end of window 0 and before window 0
        twin[(size_t) (kWinStride - 1)] = SyntheticPleTable::kEos;
        twin[(size_t) (2 * kWinStride - 1)] = SyntheticPleTable::kEos;
        std::array<int32_t, 8> eos_prev{};
        eos_prev.fill(SyntheticPleTable::kEos);

        PlePromptHotCache hot;
        hot.plan_with_max_rows(cfg, twin.data(), (int64_t) twin.size(), 0, eos_prev, kWinStride, 10000);
        auto w0 = build_ple_window_job(cfg, 0, twin.data(), kWinStride, eos_prev, 0, hot);
        require(w0 != nullptr && !w0->unique_rows.empty(), "w0 must fetch rows on first pass");
        for (size_t u = 0; u < w0->unique_rows.size(); ++u) {
            std::memcpy(w0->raw.data() + u * cfg.row_bytes, tbl.direct_row(w0->unique_rows[u]), cfg.row_bytes);
        }
        hot.apply_fills(*w0);

        std::array<int32_t, 8> w1_prev{};
        w1_prev.fill(-1);
        w1_prev[0] = twin[(size_t) (kWinStride - 1)];
        w1_prev[1] = twin[(size_t) (kWinStride - 2)];
        auto w1 = build_ple_window_job(cfg, kWinStride, twin.data() + kWinStride, kWinStride, w1_prev, 0, hot);
        require(w1 != nullptr && w1->unique_rows.empty(),
                "identical second window with full hot cache must need 0 disk rows (0 issue() calls)");
        for (int t = 0; t < kWinStride; ++t) {
            for (int h = 0; h < cfg.n_heads; ++h) {
                const uint8_t* got = ple_window_row_ptr(*w1, hot, cfg.row_bytes, cfg.n_heads, 0, t, h);
                const uint8_t* from_w0 = ple_window_row_ptr(*w0, hot, cfg.row_bytes, cfg.n_heads, 0, t, h);
                require(std::memcmp(got, from_w0, cfg.row_bytes) == 0, "100% hot-hit window parity mismatch");
            }
        }
    }

    std::printf("  [PASS] test_planner_and_window_dedup (rows_read: full=%zu < cap8=%zu < no_hot=%zu)\n", rows_full,
                rows_capped, rows_off);
}

static void test_mmap_dedup_sort() {
    SyntheticPleTable tbl;
    const size_t total = 512 * (size_t) SyntheticPleTable::kNHeads;
    std::vector<int64_t> ple_idx(total);
    for (size_t i = 0; i < total; ++i) {
        // Deliberately unsorted with heavy duplication + out-of-range / negative / >UINT32_MAX indices
        if (i == 77) ple_idx[i] = (int64_t) (SyntheticPleTable::kRows + 5);
        else if (i == 78) ple_idx[i] = -1;
        else if (i == 79) ple_idx[i] = std::numeric_limits<int64_t>::min();
        else if (i == 80) ple_idx[i] = (int64_t(1) << 32) + 5;  // would wrap to valid row 5 if narrowed to uint32_t!
        else if (i == 81) ple_idx[i] = std::numeric_limits<int64_t>::max();
        else ple_idx[i] = (int64_t) (((i * 997u) ^ (i * 13u)) % 300u);
    }

    std::vector<uint64_t> unique_rows;
    std::vector<uint32_t> slots;
    dedup_sort_ple_rows(ple_idx.data(), total, unique_rows, slots);
    require(unique_rows.size() < total, "mmap dedup must collapse duplicate rows");
    for (size_t u = 1; u < unique_rows.size(); ++u) {
        require(unique_rows[u - 1] < unique_rows[u], "mmap unique_rows must be strictly sorted ascending");
    }
    // Negative indices (-1 and INT64_MIN) must both map to UINT64_MAX sentinel, never wrapping to valid rows.
    require(unique_rows[slots[78]] == std::numeric_limits<uint64_t>::max(), "negative -1 must map to UINT64_MAX");
    require(unique_rows[slots[79]] == std::numeric_limits<uint64_t>::max(), "INT64_MIN must map to UINT64_MAX");
    require(slots[78] == slots[79], "negative indices should share the UINT64_MAX sentinel slot");
    require(unique_rows[slots[80]] == (uint64_t(1) << 32) + 5ull,
            ">UINT32_MAX row index must preserve full 64-bit value without wrapping to row 5");
    require(unique_rows[slots[81]] == (uint64_t) std::numeric_limits<int64_t>::max(),
            "INT64_MAX row index must preserve full 64-bit value");

    std::vector<uint8_t> scratch(unique_rows.size() * SyntheticPleTable::kRowBytes);
    for (size_t u = 0; u < unique_rows.size(); ++u) {
        uint8_t* dst = scratch.data() + u * SyntheticPleTable::kRowBytes;
        if (unique_rows[u] < SyntheticPleTable::kRows)
            std::memcpy(dst, tbl.direct_row((uint32_t) unique_rows[u]), SyntheticPleTable::kRowBytes);
        else
            std::memset(dst, 0, SyntheticPleTable::kRowBytes);
    }

    std::vector<uint8_t> zeros(SyntheticPleTable::kRowBytes, 0);
    for (size_t i = 0; i < total; ++i) {
        const uint8_t* got = scratch.data() + (size_t) slots[i] * SyntheticPleTable::kRowBytes;
        const bool in_range = ple_idx[i] >= 0 && (uint64_t) ple_idx[i] < SyntheticPleTable::kRows;
        const uint8_t* exp = in_range ? tbl.direct_row((uint32_t) ple_idx[i]) : zeros.data();
        require(std::memcmp(got, exp, SyntheticPleTable::kRowBytes) == 0, "mmap dedup parity mismatch");
    }
    std::printf("  [PASS] test_mmap_dedup_sort (%zu refs -> %zu unique sorted rows)\n", total, unique_rows.size());
}

static void test_ple_win_stride_alignment() {
    // 1. parse_ple_win_stride_env(): default OFF (0), "auto" (ASCII case-insensitive -> -1), positive ints, invalid -> 0
    require(parse_ple_win_stride_env(nullptr) == 0, "unset STRATA_POLY_PLE_WIN_STRIDE must return 0");
    require(parse_ple_win_stride_env("") == 0, "empty STRATA_POLY_PLE_WIN_STRIDE must return 0");
    require(parse_ple_win_stride_env("0") == 0, "0 STRATA_POLY_PLE_WIN_STRIDE must return 0");
    require(parse_ple_win_stride_env("000") == 0, "000 STRATA_POLY_PLE_WIN_STRIDE must return 0");
    for (const char* v : {"auto", "AUTO", "Auto", "aUtO"}) {
        require(parse_ple_win_stride_env(v) == -1, "ASCII case-insensitive 'auto' must return -1");
    }
    require(parse_ple_win_stride_env("1") == 1, "positive integer 1 must parse");
    require(parse_ple_win_stride_env("32") == 32, "positive integer 32 must parse");
    require(parse_ple_win_stride_env("12288") == 12288, "positive integer 12288 must parse");
    require(parse_ple_win_stride_env("16384") == 16384, "positive integer 16384 must parse");
    require(parse_ple_win_stride_env("32768") == 32768, "positive integer 32768 must parse");
    for (const char* bad : {"-1", "-12288", "+12288", " 12288", "12288 ", "12k", "auto1", "auto ", " auto",
                            "on", "off", "true", "999999999999999999999999"}) {
        require(parse_ple_win_stride_env(bad) == 0, "invalid STRATA_POLY_PLE_WIN_STRIDE must fail closed to 0");
    }

    // 2. parse_cuda_agg_win_outer_env(): 1 (incl. "01") -> 8192, clamped to [2048, 20480], invalid/0 -> 0
    require(parse_cuda_agg_win_outer_env(nullptr) == 0, "unset CUDA_AGG_WIN_OUTER must return 0");
    require(parse_cuda_agg_win_outer_env("") == 0, "empty CUDA_AGG_WIN_OUTER must return 0");
    require(parse_cuda_agg_win_outer_env("0") == 0, "0 CUDA_AGG_WIN_OUTER must return 0");
    require(parse_cuda_agg_win_outer_env("00") == 0, "00 CUDA_AGG_WIN_OUTER must return 0");
    require(parse_cuda_agg_win_outer_env("1") == 8192, "1 CUDA_AGG_WIN_OUTER must map to 8192");
    require(parse_cuda_agg_win_outer_env("01") == 8192, "01 CUDA_AGG_WIN_OUTER must map to 8192");
    require(parse_cuda_agg_win_outer_env("512") == 2048, "small CUDA_AGG_WIN_OUTER must clamp up to 2048");
    require(parse_cuda_agg_win_outer_env("2048") == 2048, "2048 CUDA_AGG_WIN_OUTER must pass through");
    require(parse_cuda_agg_win_outer_env("12288") == 12288, "12288 CUDA_AGG_WIN_OUTER must pass through");
    require(parse_cuda_agg_win_outer_env("17408") == 17408, "17408 CUDA_AGG_WIN_OUTER must pass through");
    require(parse_cuda_agg_win_outer_env("20480") == 20480, "20480 CUDA_AGG_WIN_OUTER must pass through");
    require(parse_cuda_agg_win_outer_env("32768") == 20480, "large CUDA_AGG_WIN_OUTER must clamp down to 20480");
    for (const char* bad : {"-8192", "auto", "16k", " 8192", "8192 ", "999999999999999999999999"}) {
        require(parse_cuda_agg_win_outer_env(bad) == 0, "invalid CUDA_AGG_WIN_OUTER must return 0");
    }

    // 3. resolve_ple_window_stride(): default OFF unchanged, explicit stride + clamping, "auto" with/without CUDA_MOE_AGG,
    //    and Metal path completely unchanged.
    constexpr int kBase = 32768;
    constexpr int kStage = 32;

    // Default OFF (env_stride == 0) on non-Metal stays byte-identical to base_stride
    require(resolve_ple_window_stride(kBase, kStage, /*metal_agg_win=*/0, /*env_stride=*/0,
                                      /*cuda_agg_win_outer=*/16384, /*cuda_moe_agg_on=*/true) == kBase,
            "default OFF must leave non-Metal stride unchanged even when CUDA agg is active");
    require(resolve_ple_window_stride(16, kStage, 0, 0, 0, false) == kStage,
            "resolve_ple_window_stride must floor at k_stage_rows");

    // Explicit positive stride on non-Metal clamps to [kStage, base_stride]
    require(resolve_ple_window_stride(kBase, kStage, 0, 12288, 0, false) == 12288,
            "explicit positive stride inside [kStage, base] must apply");
    require(resolve_ple_window_stride(kBase, kStage, 0, 16384, 8192, true) == 16384,
            "explicit positive stride must override cuda_agg_win_outer");
    require(resolve_ple_window_stride(kBase, kStage, 0, 8, 0, false) == kStage,
            "explicit stride below kStage must clamp up to kStage");
    require(resolve_ple_window_stride(kBase, kStage, 0, 65536, 0, false) == kBase,
            "explicit stride above base_stride must clamp down to base_stride");

    // "auto" (env_stride == -1) aligns to cuda_agg_win_outer ONLY when cuda_moe_agg_on is true
    require(resolve_ple_window_stride(kBase, kStage, 0, -1, 16384, true) == 16384,
            "auto with CUDA_MOE_AGG=1 must align to cuda_agg_win_outer");
    require(resolve_ple_window_stride(kBase, kStage, 0, -1, 16384, false) == kBase,
            "auto without CUDA_MOE_AGG=1 must leave base_stride unchanged");
    require(resolve_ple_window_stride(kBase, kStage, 0, -1, 0, true) == kBase,
            "auto with cuda_agg_win_outer=0 must leave base_stride unchanged");
    require(resolve_ple_window_stride(kBase, kStage, 0, -1, 16, true) == kBase,
            "auto with cuda_agg_win_outer < kStage must leave base_stride unchanged");
    require(resolve_ple_window_stride(8192, kStage, 0, -1, 16384, true) == 8192,
            "auto must clamp cuda_agg_win_outer to base_stride");

    // Metal path (metal_agg_win > 0) preserves exact existing behavior and ignores non-Metal env overrides
    require(resolve_ple_window_stride(kBase, kStage, /*metal_agg_win=*/8192, /*env_stride=*/0, 0, false) == 8192,
            "Metal agg_win < base_stride must clamp to metal_agg_win");
    require(resolve_ple_window_stride(kBase, kStage, /*metal_agg_win=*/8192, /*env_stride=*/16384, 12288, true) == 8192,
            "Metal path must remain unchanged regardless of non-Metal env args");
    require(resolve_ple_window_stride(kBase, kStage, /*metal_agg_win=*/65536, /*env_stride=*/12288, 12288, true) == kBase,
            "Metal agg_win >= base_stride must keep base_stride unchanged");
    require(resolve_ple_window_stride(kBase, kStage, /*metal_agg_win=*/16, /*env_stride=*/12288, 12288, true) == kBase,
            "Metal agg_win < kStage must keep base_stride unchanged");

    std::printf("  [PASS] test_ple_win_stride_alignment\n");
}

static void test_multiwindow_overlap_and_boundary_crossing() {
    SyntheticPleTable tbl;
    const PleHashConfig cfg = tbl.config();
    constexpr int kWinStride = 64;
    // Non-multiple prompt length with 4 windows: [0..64), [64..128), [128..192), [192..221)
    const std::vector<int32_t> prompt = build_multiwindow_prompt(kWinStride, 3, 29);
    const int64_t total_n = (int64_t) prompt.size();
    std::array<int32_t, 8> init_prev{};
    init_prev.fill(SyntheticPleTable::kEos);

    // Build ground-truth raw bytes for every token/head
    std::vector<uint8_t> ref_raw((size_t) total_n * (size_t) cfg.n_heads * cfg.row_bytes);
    std::vector<uint32_t> row_buf((size_t) cfg.n_heads);
    for (int64_t t = 0; t < total_n; ++t) {
        ple_hash_token_rows(
            cfg, prompt[(size_t) t],
            [&](int s) -> int32_t {
                const int64_t pp = t - s;
                return pp >= 0 ? prompt[(size_t) pp] : -1;
            },
            row_buf.data());
        for (int h = 0; h < cfg.n_heads; ++h) {
            std::memcpy(ref_raw.data() + ((size_t) t * (size_t) cfg.n_heads + (size_t) h) * cfg.row_bytes,
                        tbl.direct_row(row_buf[(size_t) h]), cfg.row_bytes);
        }
    }

    // Model Qwen4's exact state machine over arbitrary slice partitions (including non-dividing pack boundaries,
    // first-slice crossing before next_win was pre-issued, and >2-window spanning slices).
    auto run_partition = [&](const std::vector<int>& slices, bool verify_immediate_next_issue) {
        PleGlobalPrefetchState st;
        st.prompt_pos0 = 0;
        st.prompt_seq = 0;
        st.win_stride = kWinStride;
        st.prompt_tokens = prompt;
        st.prompt_prev_ctx = init_prev;
        st.hot.plan_with_max_rows(cfg, prompt.data(), total_n, 0, init_prev, kWinStride, 10000);
        st.stats.active = true;

        auto issue_prompt_win = [&](int64_t p0, int64_t p1) -> std::unique_ptr<PleWindowJob> {
            std::array<int32_t, 8> pc{};
            pc.fill(-1);
            for (int s = 1; s < cfg.ngram; ++s) {
                const int64_t pp = p0 - s;
                pc[(size_t) (s - 1)] = pp >= 0 ? st.prompt_tokens[(size_t) pp] : -1;
            }
            auto w = build_ple_window_job(cfg, p0, st.prompt_tokens.data() + (size_t) p0, (int) (p1 - p0), pc, 0,
                                          st.hot);
            require(w != nullptr, "build_ple_window_job failed in overlap simulation");
            ++st.stats.windows;
            st.stats.hot_hit_refs += w->hot_hit_refs;
            st.stats.hot_hit_unique += w->hot_hit_unique;
            if (w->unique_rows.empty()) {
                w->has_ticket = false;
                w->collected = true;
            } else {
                w->has_ticket = true;
                w->collected = false;
                ++st.stats.issue_calls;
                st.stats.unique_rows_read += (uint64_t) w->unique_rows.size();
            }
            return w;
        };

        auto collect_win = [&](PleWindowJob& w) {
            if (w.collected) return;
            for (size_t u = 0; u < w.unique_rows.size(); ++u) {
                std::memcpy(w.raw.data() + u * cfg.row_bytes, tbl.direct_row(w.unique_rows[u]), cfg.row_bytes);
            }
            w.has_ticket = false;
            w.collected = true;
            st.hot.apply_fills(w);
            w.hot_fills.clear();
        };

        auto maybe_issue_next = [&]() {
            if (st.next_win || !st.cur_win || st.prompt_tokens.empty() || st.win_stride <= 0) return;
            const int64_t np0 = st.cur_win->p1;
            if (np0 < 0 || np0 >= total_n) return;
            const int64_t np1 = std::min<int64_t>(total_n, np0 + (int64_t) st.win_stride);
            st.next_win = issue_prompt_win(np0, np1);
        };

        // prompt_begins() issues Window 0 immediately
        st.cur_win = issue_prompt_win(0, std::min<int64_t>(total_n, kWinStride));
        std::array<int32_t, 32> rg{};
        rg.fill(SyntheticPleTable::kEos);

        int64_t pos = 0;
        for (size_t si = 0; si < slices.size(); ++si) {
            const int n = slices[si];
            const int32_t* cur = prompt.data() + (size_t) pos;
            const PleSliceMatch m = classify_ple_global_slice(st, 0, pos, cur, n, rg, cfg.ngram);
            require(m != PleSliceMatch::kNone, "valid prompt slice must never drop global prefetch");

            if (m == PleSliceMatch::kNextSingle || m == PleSliceMatch::kNextMultiWindow) {
                st.cur_win = std::move(st.next_win);
            }

            if (m == PleSliceMatch::kCurSingle || m == PleSliceMatch::kNextSingle) {
                collect_win(*st.cur_win);
                maybe_issue_next();
                if (verify_immediate_next_issue && si == 0) {
                    // On Layer 1 of Window 0's very first pack, Window 1 MUST already be issued & in flight!
                    require(st.next_win != nullptr && st.next_win->p0 == kWinStride && st.next_win->has_ticket,
                            "Window 1 must be issued immediately when Window 0's first pack collects on Layer 1");
                }
                const size_t sub_off = (size_t) (pos - st.cur_win->p0);
                for (int t = 0; t < n; ++t) {
                    for (int h = 0; h < cfg.n_heads; ++h) {
                        const uint8_t* got =
                            ple_window_row_ptr(*st.cur_win, st.hot, cfg.row_bytes, cfg.n_heads, sub_off, t, h);
                        const uint8_t* exp =
                            ref_raw.data() + ((size_t) (pos + t) * (size_t) cfg.n_heads + (size_t) h) * cfg.row_bytes;
                        require(std::memcmp(got, exp, cfg.row_bytes) == 0, "single-win slice parity mismatch");
                    }
                }
            } else {
                int done = 0;
                while (done < n) {
                    PleWindowJob* w = st.cur_win.get();
                    require(w != nullptr && pos + done >= w->p0 && pos + done < w->p1,
                            "crossing window cursor out of bounds");
                    collect_win(*w);
                    maybe_issue_next();
                    const int seg_n = (int) std::min<int64_t>((int64_t) (n - done), w->p1 - (pos + done));
                    const size_t sub_off = (size_t) ((pos + done) - w->p0);
                    for (int t = 0; t < seg_n; ++t) {
                        for (int h = 0; h < cfg.n_heads; ++h) {
                            const uint8_t* got =
                                ple_window_row_ptr(*w, st.hot, cfg.row_bytes, cfg.n_heads, sub_off, t, h);
                            const uint8_t* exp =
                                ref_raw.data() +
                                ((size_t) (pos + done + t) * (size_t) cfg.n_heads + (size_t) h) * cfg.row_bytes;
                            require(std::memcmp(got, exp, cfg.row_bytes) == 0, "crossing-win slice parity mismatch");
                        }
                    }
                    done += seg_n;
                    if (done < n) {
                        require(st.next_win != nullptr, "next_win must be issued for remaining crossing tokens");
                        st.cur_win = std::move(st.next_win);
                    }
                }
            }

            for (int t = 0; t < n; ++t) rg[(size_t) ((pos + t) & 31)] = cur[t];
            pos += n;
        }
        require(pos == total_n, "partition slices must cover entire prompt");
        require(st.stats.windows == 4 && st.stats.issue_calls == 4,
                "4 prompt windows must produce exactly 4 windows and 4 issue calls (zero sync re-issues)");
        require(st.stats.hot_hit_refs > 0 && st.stats.hot_hit_unique > 0,
                "multi-window prompt must register cross-window hot-cache hits");
    };

    // Case A: Balanced outer windows that do NOT divide win_stride=64 (e.g. pack=24 -> 24,24,24 straddles 64,
    //         and 24s keep crossing 128 and 192; mirrors 16512-tok balanced window vs 12288/16384 stride).
    run_partition({24, 24, 24, 24, 24, 24, 24, 24, 29}, /*verify_immediate_next_issue=*/true);

    // Case B: Very first pack crosses win_stride=64 BEFORE next_win was pre-issued (e.g. slice 0 = 80 > 64),
    //         followed by a slice spanning >2 windows (100 tokens crossing 128 -> 192 -> 180).
    run_partition({80, 100, 41}, /*verify_immediate_next_issue=*/false);

    // Case C: Slice starts at next_win boundary and immediately crosses past next_win->p1 (kNextMultiWindow):
    //         slice 0 = 64 (leaves cur_win=[0..64), next_win=[64..128)), slice 1 = 80 ([64..144) crosses 128!).
    run_partition({64, 80, 77}, /*verify_immediate_next_issue=*/true);

    // Case D: Token mismatch inside the crossing tail must return kNone (never serve stale prefetched rows)
    {
        PleGlobalPrefetchState st;
        st.prompt_pos0 = 0;
        st.prompt_seq = 0;
        st.win_stride = kWinStride;
        st.prompt_tokens = prompt;
        st.prompt_prev_ctx = init_prev;
        st.cur_win = build_ple_window_job(cfg, 0, prompt.data(), kWinStride, init_prev, 0, st.hot);
        std::array<int32_t, 8> w1_pc{};
        w1_pc.fill(-1);
        w1_pc[0] = prompt[kWinStride - 1];
        w1_pc[1] = prompt[kWinStride - 2];
        st.next_win = build_ple_window_job(cfg, kWinStride, prompt.data() + kWinStride, kWinStride, w1_pc, 0, st.hot);
        std::array<int32_t, 32> rg{};
        rg.fill(SyntheticPleTable::kEos);
        for (int t = 0; t < 48; ++t) rg[(size_t) (t & 31)] = prompt[(size_t) t];

        std::vector<int32_t> bad(prompt.begin() + 48, prompt.begin() + 80);
        bad[20] ^= 0x1234;  // mutate inside right side (pos 68)
        require(classify_ple_global_slice(st, 0, 48, bad.data(), (int) bad.size(), rg, cfg.ngram) ==
                    PleSliceMatch::kNone,
                "token mismatch across window boundary must reject slice");
    }

    std::printf("  [PASS] test_multiwindow_overlap_and_boundary_crossing\n");
}

// Larger synthetic PLE table (8192 rows/head, 65536 total rows = 4 MiB) so 8192-token windows
// exercise BOTH cross-window hot-cache hits AND per-window fresh unique_rows fetches in every window.
struct VisionPleTable {
    static constexpr int kNgram = 3;
    static constexpr int kPerGram = 4;
    static constexpr int kNHeads = (kNgram - 1) * kPerGram;  // 8
    static constexpr int kHeadDim = 16;
    static constexpr size_t kRowBytes = (size_t) kHeadDim * sizeof(float);  // 64 bytes
    static constexpr uint64_t kPerHeadVocab = 8192;
    static constexpr uint64_t kRows = (uint64_t) kNHeads * kPerHeadVocab;  // 65536
    static constexpr int32_t kEos = 2;

    std::vector<uint64_t> mult = {1000003ull, 1000033ull, 1000037ull};
    std::vector<uint64_t> offsets;
    std::vector<uint64_t> vocab_sizes;
    std::vector<uint8_t> table;

    VisionPleTable() {
        offsets.resize(kNHeads);
        vocab_sizes.resize(kNHeads);
        for (int h = 0; h < kNHeads; ++h) {
            offsets[(size_t) h] = (uint64_t) h * kPerHeadVocab;
            vocab_sizes[(size_t) h] = kPerHeadVocab;
        }
        table.resize((size_t) kRows * kRowBytes);
        for (uint64_t r = 0; r < kRows; ++r) {
            float* dst = reinterpret_cast<float*>(table.data() + (size_t) r * kRowBytes);
            for (int d = 0; d < kHeadDim; ++d) {
                dst[d] = (float) ((int) ((r * 31ull + (uint64_t) d * 17ull + 5ull) % 4096ull) - 2048) * 0.0625f;
            }
        }
    }

    PleHashConfig config() const noexcept {
        PleHashConfig c;
        c.ngram = kNgram;
        c.per_gram = kPerGram;
        c.n_heads = kNHeads;
        c.eos = kEos;
        c.table_rows = kRows;
        c.row_bytes = kRowBytes;
        c.mult = mult.data();
        c.offsets = offsets.data();
        c.vocab_sizes = vocab_sizes.data();
        return c;
    }

    const uint8_t* direct_row(uint32_t r) const noexcept {
        return table.data() + (size_t) r * kRowBytes;
    }
};

static void test_mixed_vision_prompt_global_prefetch() {
    VisionPleTable tbl;
    const PleHashConfig cfg = tbl.config();
    constexpr int kWinStride = 8192;
    constexpr int32_t kPleImg = 151655;  // distinct from kEos (= 2) so n-grams carry ple_img_ across boundaries
    static_assert(kPleImg != VisionPleTable::kEos, "kPleImg must differ from kEos to exercise boundary context");

    struct ImageSpan {
        int64_t at;
        int64_t n;
    };
    struct PromptStep {
        bool is_read;
        int64_t len;
        int pack_n;  // used when is_read == true; eval() runs as a single slice of len
    };

    const auto image_at = [](const std::vector<ImageSpan>& spans, int64_t pos) noexcept -> bool {
        for (const ImageSpan& sp : spans) {
            if (pos >= sp.at && pos < sp.at + sp.n) return true;
        }
        return false;
    };

    const int32_t common_phrase[] = {4101, 4202, 4303, 4404, 4505, 4606, 4707, 4808};
    constexpr int kCommonPhraseLen = (int) (sizeof(common_phrase) / sizeof(common_phrase[0]));

    auto build_raw_vision_prompt = [&](int64_t full_n, const std::vector<ImageSpan>& spans) -> std::vector<int32_t> {
        std::vector<int32_t> raw((size_t) full_n, 0);
        for (int64_t p = 0; p < full_n; ++p) {
            if (image_at(spans, p)) {
                // Deliberately distinct raw placeholder IDs inside image spans so any missed normalization fails immediately.
                raw[(size_t) p] = 900000 + (int32_t) (p % 1024);
                continue;
            }
            const int64_t off = p % kWinStride;
            if (off >= 2048 && off < 2048 + kCommonPhraseLen) {
                raw[(size_t) p] = common_phrase[off - 2048];
            } else if (off == 2100) {
                raw[(size_t) p] = VisionPleTable::kEos;
            } else {
                uint32_t x = (uint32_t) p * 0x9E3779B9u + 0x85EBCA6Bu;
                x ^= x >> 16;
                x *= 0x7FEB352Du;
                x ^= x >> 15;
                raw[(size_t) p] = 20000 + (int32_t) (x % 120000u);
            }
        }
        return raw;
    };

    // Unbatched sequential ground-truth PLE row IDs from position 0 across [0, full_n).
    auto compute_sequential_rows = [&](const std::vector<int32_t>& raw,
                                       const std::vector<ImageSpan>& spans) -> std::vector<uint32_t> {
        const int64_t full_n = (int64_t) raw.size();
        std::vector<int32_t> norm((size_t) full_n);
        for (int64_t p = 0; p < full_n; ++p) norm[(size_t) p] = image_at(spans, p) ? kPleImg : raw[(size_t) p];

        std::vector<uint32_t> rows((size_t) full_n * (size_t) cfg.n_heads);
        for (int64_t p = 0; p < full_n; ++p) {
            ple_hash_token_rows(
                cfg, norm[(size_t) p],
                [&](int s) -> int32_t {
                    const int64_t pp = p - s;
                    return pp >= 0 ? norm[(size_t) pp] : -1;
                },
                rows.data() + (size_t) p * (size_t) cfg.n_heads);
        }
        return rows;
    };

    // Exact simulation of Qwen4::prompt_begins() -> eval() / read_begins() + prepare_ple() for mixed vision prompts.
    auto run_vision_flow = [&](const std::vector<int32_t>& raw, const std::vector<ImageSpan>& spans, int64_t pos0,
                               const std::vector<PromptStep>& steps,
                               const std::vector<std::pair<int64_t, PleSliceMatch>>& expected_matches,
                               bool verify_first_slice_next_issue, int hot_mib) -> PleGlobalPrefetchStats {
        const int64_t full_n = (int64_t) raw.size();
        const int64_t total_n = full_n - pos0;
        require(pos0 >= 0 && total_n > 0, "invalid vision flow pos0/total_n");

        const std::vector<uint32_t> ref_rows = compute_sequential_rows(raw, spans);

        // Seed 32-entry ple_ring_ with normalized prefix [0, pos0) exactly as prior eval()/read() turns leave it.
        std::array<int32_t, 32> rg{};
        rg.fill(VisionPleTable::kEos);
        for (int64_t p = std::max<int64_t>(0, pos0 - 32); p < pos0; ++p) {
            rg[(size_t) (p & 31)] = image_at(spans, p) ? kPleImg : raw[(size_t) p];
        }

        // Qwen4::prompt_begins() normalization + hot-cache plan + Window 0 issue
        PleGlobalPrefetchState st;
        st.prompt_pos0 = pos0;
        st.prompt_seq = 0;
        st.win_stride = kWinStride;
        st.prompt_tokens.resize((size_t) total_n);
        for (int64_t t = 0; t < total_n; ++t) {
            st.prompt_tokens[(size_t) t] = image_at(spans, pos0 + t) ? kPleImg : raw[(size_t) (pos0 + t)];
        }
        st.prompt_prev_ctx.fill(-1);
        for (int s = 1; s < cfg.ngram; ++s) {
            const int64_t pp = pos0 - s;
            st.prompt_prev_ctx[(size_t) (s - 1)] = pp >= 0 ? rg[(size_t) (pp & 31)] : -1;
        }
        if (total_n > kWinStride && hot_mib > 0) {
            st.hot.plan(cfg, st.prompt_tokens.data(), total_n, pos0, st.prompt_prev_ctx, kWinStride, hot_mib);
        }
        st.stats.active = true;

        auto issue_prompt_win = [&](int64_t wp0, int64_t wp1) -> std::unique_ptr<PleWindowJob> {
            std::array<int32_t, 8> pc{};
            pc.fill(-1);
            for (int s = 1; s < cfg.ngram; ++s) {
                const int64_t pp = wp0 - s;
                if (pp < 0) pc[(size_t) (s - 1)] = -1;
                else if (pp >= pos0) pc[(size_t) (s - 1)] = st.prompt_tokens[(size_t) (pp - pos0)];
                else pc[(size_t) (s - 1)] = st.prompt_prev_ctx[(size_t) (pos0 - pp - 1)];
            }
            auto w = build_ple_window_job(cfg, wp0, st.prompt_tokens.data() + (size_t) (wp0 - pos0),
                                          (int) (wp1 - wp0), pc, /*seq=*/0, st.hot);
            require(w != nullptr, "build_ple_window_job failed in vision flow");
            ++st.stats.windows;
            st.stats.hot_hit_refs += w->hot_hit_refs;
            st.stats.hot_hit_unique += w->hot_hit_unique;
            if (w->unique_rows.empty()) {
                w->has_ticket = false;
                w->collected = true;
            } else {
                w->has_ticket = true;
                w->collected = false;
                ++st.stats.issue_calls;
                st.stats.unique_rows_read += (uint64_t) w->unique_rows.size();
            }
            return w;
        };

        auto collect_win = [&](PleWindowJob& w) {
            if (w.collected) return;
            for (size_t u = 0; u < w.unique_rows.size(); ++u) {
                std::memcpy(w.raw.data() + u * cfg.row_bytes, tbl.direct_row(w.unique_rows[u]), cfg.row_bytes);
            }
            w.has_ticket = false;
            w.collected = true;
            st.hot.apply_fills(w);
            w.hot_fills.clear();
        };

        auto maybe_issue_next = [&]() {
            if (st.next_win || !st.cur_win || st.prompt_tokens.empty() || st.win_stride <= 0) return;
            const int64_t np0 = st.cur_win->p1;
            const int64_t prompt_end = pos0 + total_n;
            if (np0 < pos0 || np0 >= prompt_end) return;
            const int64_t np1 = std::min<int64_t>(prompt_end, np0 + (int64_t) st.win_stride);
            st.next_win = issue_prompt_win(np0, np1);
        };

        auto verify_segment = [&](const PleWindowJob& w, int64_t seg_pos, int seg_n) {
            const size_t sub_off = (size_t) (seg_pos - w.p0);
            for (int t = 0; t < seg_n; ++t) {
                for (int h = 0; h < cfg.n_heads; ++h) {
                    const uint32_t exp_row = ref_rows[(size_t) (seg_pos + t) * (size_t) cfg.n_heads + (size_t) h];
                    const uint32_t slot = w.tok_slots[(sub_off + (size_t) t) * (size_t) cfg.n_heads + (size_t) h];
                    const uint32_t got_row =
                        (slot & kPleHotSlotBit) ? st.hot.keys[(size_t) (slot & ~kPleHotSlotBit)] : w.unique_rows[slot];
                    require(got_row == exp_row, "vision flow resolved PLE row ID mismatch vs sequential n-gram hash");
                    const uint8_t* got_ptr =
                        ple_window_row_ptr(w, st.hot, cfg.row_bytes, cfg.n_heads, sub_off, t, h);
                    require(std::memcmp(got_ptr, tbl.direct_row(exp_row), cfg.row_bytes) == 0,
                            "vision flow raw PLE bytes mismatch vs sequential n-gram hash");
                }
            }
        };

        st.cur_win = issue_prompt_win(pos0, std::min<int64_t>(full_n, pos0 + (int64_t) kWinStride));

        int64_t pos = pos0;
        size_t slice_idx = 0;
        size_t matched_assertions = 0;
        for (const PromptStep& step : steps) {
            if (step.is_read) {
                // Mirror Qwen4::read_begins() prefix check across cur_win / next_win
                const int64_t r0 = pos;
                const int64_t r1 = pos + step.len;
                auto matches_prefix = [&](const PleWindowJob* w) -> bool {
                    if (!w || w->seq != 0 || r0 < w->p0 || r0 >= w->p1) return false;
                    if (!w->matches_prev_ctx(r0, rg, cfg.ngram)) return false;
                    const int64_t overlap_end = std::min(r1, w->p1);
                    const int overlap_n = (int) (overlap_end - r0);
                    const size_t off = (size_t) (r0 - w->p0);
                    for (int t = 0; t < overlap_n; ++t) {
                        const int32_t want = image_at(spans, r0 + t) ? kPleImg : raw[(size_t) (r0 + t)];
                        if (w->tokens[off + (size_t) t] != want) return false;
                    }
                    return true;
                };
                if (matches_prefix(st.cur_win.get())) {
                    // stays on cur_win
                } else if (matches_prefix(st.next_win.get())) {
                    st.cur_win = std::move(st.next_win);
                } else {
                    require(false, "read_begins() must preserve prompt-wide PLE window across eval()/read() boundary");
                }
            }

            int64_t rem = step.len;
            while (rem > 0) {
                const int n = step.is_read ? (int) std::min<int64_t>(rem, step.pack_n) : (int) rem;
                std::vector<int32_t> cur((size_t) n);
                for (int t = 0; t < n; ++t) {
                    cur[(size_t) t] = image_at(spans, pos + t) ? kPleImg : raw[(size_t) (pos + t)];
                }

                const PleSliceMatch m = classify_ple_global_slice(st, 0, pos, cur.data(), n, rg, cfg.ngram);
                require(m != PleSliceMatch::kNone, "valid mixed vision slice must never fall back to kNone");
                for (const auto& [exp_pos, exp_match] : expected_matches) {
                    if (pos == exp_pos) {
                        require(m == exp_match, "unexpected PleSliceMatch classification for vision slice");
                        ++matched_assertions;
                    }
                }

                if (m == PleSliceMatch::kNextSingle || m == PleSliceMatch::kNextMultiWindow) {
                    st.cur_win = std::move(st.next_win);
                }

                if (m == PleSliceMatch::kCurSingle || m == PleSliceMatch::kNextSingle) {
                    collect_win(*st.cur_win);
                    maybe_issue_next();
                    if (verify_first_slice_next_issue && slice_idx == 0 && total_n > kWinStride) {
                        require(st.next_win != nullptr && st.next_win->p0 == pos0 + kWinStride &&
                                    st.next_win->has_ticket,
                                "Window 1 must issue immediately during first short-text eval() slice");
                    }
                    verify_segment(*st.cur_win, pos, n);
                } else {
                    int done = 0;
                    while (done < n) {
                        PleWindowJob* w = st.cur_win.get();
                        require(w != nullptr && pos + done >= w->p0 && pos + done < w->p1,
                                "vision crossing window cursor out of bounds");
                        collect_win(*w);
                        maybe_issue_next();
                        const int seg_n = (int) std::min<int64_t>((int64_t) (n - done), w->p1 - (pos + done));
                        verify_segment(*w, pos + done, seg_n);
                        done += seg_n;
                        if (done < n) {
                            require(st.next_win != nullptr, "next_win must be issued during vision boundary crossing");
                            st.cur_win = std::move(st.next_win);
                        }
                    }
                }

                const int first_save = std::max(0, n - 32);
                for (int t = first_save; t < n; ++t) rg[(size_t) ((pos + t) & 31)] = cur[(size_t) t];
                pos += n;
                rem -= n;
                ++slice_idx;
            }
        }

        require(pos == full_n, "vision steps must cover entire prompt suffix");
        require(matched_assertions == expected_matches.size(), "not all expected PleSliceMatch positions were hit");
        const uint64_t expected_wins = (uint64_t) ((total_n + kWinStride - 1) / kWinStride);
        require(st.stats.windows == expected_wins && st.stats.issue_calls == expected_wins,
                "vision prompt must issue exactly once per win_stride window with zero sync re-issues");

        const PleGlobalPrefetchStats out_stats = st.stats;
        st.clear_prompt_state();
        require(st.hot.raw_capacity_bytes() == 0, "clear_prompt_state() must release vision hot cache");
        return out_stats;
    };

    // Case 1: Mixed prompt — short text [0, 14) + image [14, 1038) + long text [1038, 24576) across 3 windows (stride=8192)
    {
        const std::vector<ImageSpan> spans = {{14, 1024}};
        const std::vector<int32_t> raw = build_raw_vision_prompt(24576, spans);
        const std::vector<PromptStep> steps = {
            {/*is_read=*/false, 14, 0},          // short text eval() [0, 14)
            {/*is_read=*/false, 1024, 0},        // whole image eval() [14, 1038)
            {/*is_read=*/true, 23538, 1024},     // long text read() [1038, 24576) with 1024-tok packs crossing 8192 & 16384
        };
        const std::vector<std::pair<int64_t, PleSliceMatch>> expected = {
            {0, PleSliceMatch::kCurSingle},
            {14, PleSliceMatch::kCurSingle},
            {7182, PleSliceMatch::kCurMultiWindow},   // pack [7182, 8206) straddles 8192
            {15374, PleSliceMatch::kCurMultiWindow},  // pack [15374, 16398) straddles 16384
        };
        const PleGlobalPrefetchStats st =
            run_vision_flow(raw, spans, /*pos0=*/0, steps, expected, /*verify_first_slice_next_issue=*/true, 32);
        require(st.hot_hit_refs > 0 && st.hot_hit_unique > 0,
                "mixed vision+long-text prompt must register cross-window hot-cache hits");
    }

    // Case 2: Image straddling a win_stride=8192 boundary — image [8000, 9024) crosses 8192
    {
        const std::vector<ImageSpan> spans = {{14, 1024}, {8000, 1024}};
        const std::vector<int32_t> raw = build_raw_vision_prompt(24576, spans);
        const std::vector<PromptStep> steps = {
            {/*is_read=*/false, 14, 0},          // short text eval() [0, 14)
            {/*is_read=*/false, 1024, 0},        // image 0 eval() [14, 1038)
            {/*is_read=*/true, 6962, 1024},      // text read() [1038, 8000)
            {/*is_read=*/false, 1024, 0},        // image 1 eval() [8000, 9024) straddling 8192!
            {/*is_read=*/true, 15552, 1024},     // text read() [9024, 24576)
        };
        const std::vector<std::pair<int64_t, PleSliceMatch>> expected = {
            {0, PleSliceMatch::kCurSingle},
            {14, PleSliceMatch::kCurSingle},
            {8000, PleSliceMatch::kCurMultiWindow},   // image [8000, 9024) straddles win_stride=8192!
            {16192, PleSliceMatch::kCurMultiWindow},  // text pack [16192, 17216) straddles 16384
        };
        const PleGlobalPrefetchStats st =
            run_vision_flow(raw, spans, /*pos0=*/0, steps, expected, /*verify_first_slice_next_issue=*/true, 32);
        require(st.hot_hit_refs > 0 && st.hot_hit_unique > 0,
                "straddling-image multi-window prompt must register cross-window hot-cache hits");
    }

    // Case 3: Warm resume (pos0 > 0) where prev_ctx carries ple_img_ from an earlier image span before pos0
    {
        // 3a: Earlier image [14, 1024) ends right at pos0 = 1024 (prev_ctx = {kPleImg, kPleImg}).
        const std::vector<ImageSpan> spans_a = {{14, 1010}, {1040, 1024}};
        const std::vector<int32_t> raw_a = build_raw_vision_prompt(1024 + 17408, spans_a);
        const std::vector<PromptStep> steps_a = {
            {/*is_read=*/false, 16, 0},          // short text eval() [1024, 1040) right after cached image!
            {/*is_read=*/false, 1024, 0},        // resumed image eval() [1040, 2064)
            {/*is_read=*/true, 16368, 1024},     // long text read() [2064, 18432) crossing 9216 & 17408
        };
        const std::vector<std::pair<int64_t, PleSliceMatch>> expected_a = {
            {1024, PleSliceMatch::kCurSingle},
            {1040, PleSliceMatch::kCurSingle},
            {8208, PleSliceMatch::kCurMultiWindow},  // [8208, 9232) straddles pos0 + 8192 = 9216
        };
        (void) run_vision_flow(raw_a, spans_a, /*pos0=*/1024, steps_a, expected_a,
                               /*verify_first_slice_next_issue=*/true, 32);

        // 3b: Earlier image [14, 1024) + 1 text token [1024], warm resume at pos0 = 1025
        //     (prev_ctx = {text_1024, kPleImg}, exercising s=2 trigram dependency on earlier ple_img_).
        const std::vector<ImageSpan> spans_b = {{14, 1010}};
        const std::vector<int32_t> raw_b = build_raw_vision_prompt(1025 + 16896, spans_b);
        const std::vector<PromptStep> steps_b = {
            {/*is_read=*/true, 16896, 1024},     // [1025, 17921) across pos0 + 8192 = 9217 and pos0 + 16384 = 17409
        };
        const std::vector<std::pair<int64_t, PleSliceMatch>> expected_b = {
            {1025, PleSliceMatch::kCurSingle},
        };
        (void) run_vision_flow(raw_b, spans_b, /*pos0=*/1025, steps_b, expected_b,
                               /*verify_first_slice_next_issue=*/true, 32);

        // 3c: Negative prev_ctx guard — unnormalized placeholder token in rg before pos0 must be rejected (kNone).
        PleGlobalPrefetchState st;
        st.prompt_pos0 = 1024;
        st.prompt_seq = 0;
        st.win_stride = kWinStride;
        st.prompt_prev_ctx.fill(-1);
        st.prompt_prev_ctx[0] = kPleImg;
        st.prompt_prev_ctx[1] = kPleImg;
        st.prompt_tokens.assign(raw_a.begin() + 1024, raw_a.begin() + 1024 + 64);
        st.cur_win = build_ple_window_job(cfg, 1024, st.prompt_tokens.data(), 64, st.prompt_prev_ctx, 0, st.hot);
        std::array<int32_t, 32> stale_rg{};
        stale_rg.fill(VisionPleTable::kEos);
        stale_rg[(size_t) (1023 & 31)] = raw_a[1023];  // raw placeholder instead of kPleImg!
        stale_rg[(size_t) (1022 & 31)] = kPleImg;
        require(classify_ple_global_slice(st, 0, 1024, st.prompt_tokens.data(), 16, stale_rg, cfg.ngram) ==
                    PleSliceMatch::kNone,
                "warm resume with unnormalized placeholder in prev_ctx ring must return kNone");
    }

    // Case 4: PlePromptHotCache::plan() deduplication of repeated ple_img_ n-grams and common text n-grams
    {
        const std::vector<ImageSpan> spans = {{14, 1024}, {8500, 1024}, {17000, 1024}};
        const std::vector<int32_t> raw = build_raw_vision_prompt(24576, spans);
        const int64_t total_n = (int64_t) raw.size();
        const std::vector<uint32_t> ref_rows = compute_sequential_rows(raw, spans);

        std::vector<int32_t> norm((size_t) total_n);
        for (int64_t p = 0; p < total_n; ++p) norm[(size_t) p] = image_at(spans, p) ? kPleImg : raw[(size_t) p];

        std::array<int32_t, 8> init_prev{};
        init_prev.fill(-1);

        // Compute exact row IDs for the repeated interior image n-gram (kPleImg, kPleImg, kPleImg)
        // and the repeated common text n-gram (common_phrase[2], common_phrase[1], common_phrase[0]).
        std::vector<uint32_t> img_triple_rows((size_t) cfg.n_heads);
        ple_hash_token_rows(cfg, kPleImg, [&](int) -> int32_t { return kPleImg; }, img_triple_rows.data());
        std::vector<uint32_t> text_triple_rows((size_t) cfg.n_heads);
        ple_hash_token_rows(
            cfg, common_phrase[2],
            [&](int s) -> int32_t { return s == 1 ? common_phrase[1] : (s == 2 ? common_phrase[0] : -1); },
            text_triple_rows.data());

        PlePromptHotCache hot;
        hot.plan(cfg, norm.data(), total_n, /*pos0=*/0, init_prev, kWinStride, /*hot_mib=*/32);
        require(!hot.keys.empty() && std::is_sorted(hot.keys.begin(), hot.keys.end()),
                "PlePromptHotCache::plan() must populate sorted hot keys for multi-window vision prompt");
        for (int h = 0; h < cfg.n_heads; ++h) {
            require(std::binary_search(hot.keys.begin(), hot.keys.end(), img_triple_rows[(size_t) h]),
                    "repeated ple_img_ n-gram row must be selected by PlePromptHotCache::plan()");
            require(std::binary_search(hot.keys.begin(), hot.keys.end(), text_triple_rows[(size_t) h]),
                    "repeated common text n-gram row must be selected by PlePromptHotCache::plan()");
        }

        auto prev_for = [&](int64_t wp0) -> std::array<int32_t, 8> {
            std::array<int32_t, 8> pc{};
            pc.fill(-1);
            for (int s = 1; s < cfg.ngram; ++s) {
                const int64_t pp = wp0 - s;
                pc[(size_t) (s - 1)] = pp >= 0 ? norm[(size_t) pp] : -1;
            }
            return pc;
        };

        auto fill_and_verify_window = [&](PleWindowJob& w, bool expect_hot_dedup) {
            for (size_t i = 1; i < w.unique_rows.size(); ++i) {
                require(w.unique_rows[i - 1] < w.unique_rows[i], "vision window unique_rows must be strictly ascending");
            }
            if (expect_hot_dedup) {
                for (int h = 0; h < cfg.n_heads; ++h) {
                    require(!std::binary_search(w.unique_rows.begin(), w.unique_rows.end(),
                                                img_triple_rows[(size_t) h]),
                            "already-warm ple_img_ hot row must not be re-read in subsequent windows");
                    require(!std::binary_search(w.unique_rows.begin(), w.unique_rows.end(),
                                                text_triple_rows[(size_t) h]),
                            "already-warm common text hot row must not be re-read in subsequent windows");
                }
            }
            for (size_t u = 0; u < w.unique_rows.size(); ++u) {
                std::memcpy(w.raw.data() + u * cfg.row_bytes, tbl.direct_row(w.unique_rows[u]), cfg.row_bytes);
            }
            hot.apply_fills(w);

            const int wn = (int) (w.p1 - w.p0);
            for (int t = 0; t < wn; ++t) {
                for (int h = 0; h < cfg.n_heads; ++h) {
                    const uint32_t exp_row = ref_rows[(size_t) (w.p0 + t) * (size_t) cfg.n_heads + (size_t) h];
                    const uint32_t slot = w.tok_slots[(size_t) t * (size_t) cfg.n_heads + (size_t) h];
                    const uint32_t got_row =
                        (slot & kPleHotSlotBit) ? hot.keys[(size_t) (slot & ~kPleHotSlotBit)] : w.unique_rows[slot];
                    require(got_row == exp_row, "hot-cache dedup corrupted a token PLE row index");
                    const uint8_t* got_ptr = ple_window_row_ptr(w, hot, cfg.row_bytes, cfg.n_heads, 0, t, h);
                    require(std::memcmp(got_ptr, tbl.direct_row(exp_row), cfg.row_bytes) == 0,
                            "hot-cache dedup corrupted raw PLE row bytes");
                }
            }
        };

        auto w0 = build_ple_window_job(cfg, 0, norm.data(), kWinStride, prev_for(0), 0, hot);
        require(w0 != nullptr && w0->unique_rows.size() < (size_t) kWinStride * (size_t) cfg.n_heads,
                "Window 0 must deduplicate repeated ple_img_ and text rows intra-window");
        fill_and_verify_window(*w0, /*expect_hot_dedup=*/false);

        auto w1 = build_ple_window_job(cfg, kWinStride, norm.data() + kWinStride, kWinStride, prev_for(kWinStride), 0,
                                       hot);
        require(w1 != nullptr && w1->hot_hit_refs >= 1020ull * (uint64_t) cfg.n_heads,
                "Window 1 must serve repeated ple_img_ and text n-grams from hot cache");
        fill_and_verify_window(*w1, /*expect_hot_dedup=*/true);

        auto w2 = build_ple_window_job(cfg, 2 * kWinStride, norm.data() + 2 * kWinStride, kWinStride,
                                       prev_for(2 * kWinStride), 0, hot);
        require(w2 != nullptr && w2->hot_hit_refs >= 1020ull * (uint64_t) cfg.n_heads,
                "Window 2 must serve repeated ple_img_ and text n-grams from hot cache");
        fill_and_verify_window(*w2, /*expect_hot_dedup=*/true);
        require(w1->unique_rows.size() < w0->unique_rows.size() && w2->unique_rows.size() < w0->unique_rows.size(),
                "hot cache must strictly reduce unique rows fetched in subsequent vision windows");

        // Tight hot-cache cap (4 rows) must also preserve 100% bit-exact PLE row indices across all 3 windows.
        PlePromptHotCache capped_hot;
        capped_hot.plan_with_max_rows(cfg, norm.data(), total_n, 0, init_prev, kWinStride, /*max_hot_rows=*/4);
        require(capped_hot.keys.size() == 4, "tight cap must keep exactly 4 hot keys");
        for (int64_t wp0 = 0; wp0 < total_n; wp0 += kWinStride) {
            auto w = build_ple_window_job(cfg, wp0, norm.data() + wp0, kWinStride, prev_for(wp0), 0, capped_hot);
            require(w != nullptr, "capped vision build_ple_window_job failed");
            for (size_t u = 0; u < w->unique_rows.size(); ++u) {
                std::memcpy(w->raw.data() + u * cfg.row_bytes, tbl.direct_row(w->unique_rows[u]), cfg.row_bytes);
            }
            capped_hot.apply_fills(*w);
            for (int t = 0; t < kWinStride; ++t) {
                for (int h = 0; h < cfg.n_heads; ++h) {
                    const uint32_t exp_row = ref_rows[(size_t) (wp0 + t) * (size_t) cfg.n_heads + (size_t) h];
                    const uint32_t slot = w->tok_slots[(size_t) t * (size_t) cfg.n_heads + (size_t) h];
                    const uint32_t got_row =
                        (slot & kPleHotSlotBit) ? capped_hot.keys[(size_t) (slot & ~kPleHotSlotBit)]
                                                : w->unique_rows[slot];
                    require(got_row == exp_row, "capped hot-cache vision PLE row ID mismatch");
                    const uint8_t* got_ptr = ple_window_row_ptr(*w, capped_hot, cfg.row_bytes, cfg.n_heads, 0, t, h);
                    require(std::memcmp(got_ptr, tbl.direct_row(exp_row), cfg.row_bytes) == 0,
                            "capped hot-cache vision raw PLE bytes mismatch");
                }
            }
        }
        hot.clear_and_release();
        capped_hot.clear_and_release();
        require(hot.raw_capacity_bytes() == 0 && capped_hot.raw_capacity_bytes() == 0,
                "clear_and_release() must drop vision hot cache capacity to 0");
    }

    std::printf("  [PASS] test_mixed_vision_prompt_global_prefetch\n");
}

#if defined(STRATA_PLE_TEST_WITH_QWEN4)
namespace strata::poly {

struct PleGlobalPrefetchTestAccess {
    static void configure(Qwen4& q, const SyntheticPleTable& tbl, const std::string& file_path, bool direct,
                          bool global_prefetch, int hot_mib, int rows, int read_rows, uint64_t reader_cache_rows,
                          float* emb_buf, uint8_t* raw_buf) {
        q.has_ple_ = true;
        q.ple_layer_ = 1;
        q.lo_ = 0;
        q.hi_ = 2;
        q.n_layer_ = 2;
        q.ple_ngram_ = SyntheticPleTable::kNgram;
        q.ple_per_gram_ = SyntheticPleTable::kPerGram;
        q.ple_n_heads_ = SyntheticPleTable::kNHeads;
        q.ple_head_dim_ = SyntheticPleTable::kHeadDim;
        q.ple_dim_ = SyntheticPleTable::kNHeads * SyntheticPleTable::kHeadDim;
        q.ple_eos_ = SyntheticPleTable::kEos;
        q.ple_img_ = SyntheticPleTable::kEos;
        q.ple_mult_ = tbl.mult;
        q.ple_offsets_ = tbl.offsets;
        q.ple_vocab_sizes_ = tbl.vocab_sizes;
        q.ple_type_ = kTypeF32;
        q.ple_table_rows_ = SyntheticPleTable::kRows;
        q.ple_row_bytes_ = SyntheticPleTable::kRowBytes;
        q.ple_table_bytes_ = tbl.table.size();
        q.rows_ = rows;
        q.read_rows_ = read_rows;
        q.bound_ = 0;
        q.pos_ = 0;
        q.ple_ring_.assign(2, {});
        for (auto& rg : q.ple_ring_) rg.fill(q.ple_eos_);
        q.ple_idx_.assign((size_t) rows * (size_t) q.ple_n_heads_, 0);
        q.h_ple_emb_ = emb_buf;
        q.h_ple_raw_ = raw_buf;
        q.ple_global_prefetch_enabled_ = global_prefetch;
        q.ple_prompt_hot_mib_ = hot_mib;
        q.ple_ahead_mode_ = 1;
        q.ple_workers_ = std::make_unique<Workers>(4);

        if (direct) {
            q.ple_table_ = nullptr;
            q.ple_reader_ = std::make_unique<strata::ngram::PleReader>();
            std::string err;
            const bool ok = q.ple_reader_->open(file_path, 0, SyntheticPleTable::kRows, 64, reader_cache_rows, err,
                                                /*io_thread=*/true, (uint32_t) SyntheticPleTable::kRowBytes);
            require(ok, ("PleReader::open failed: " + err).c_str());
            q.ple_direct_ = true;
        } else {
            q.ple_reader_.reset();
            q.ple_direct_ = false;
            q.ple_table_ = tbl.table.data();
        }
    }

    static void set_pos(Qwen4& q, int64_t pos) { q.pos_ = pos; }
    static void set_bound(Qwen4& q, int b) { q.bound_ = b; }
    static void set_ple_img(Qwen4& q, int32_t tok) { q.ple_img_ = tok; }
    static void call_read_begins(Qwen4& q, const int32_t* toks, int n) { q.read_begins(toks, n); }
    static void call_prepare_ple(Qwen4& q, const int32_t* toks, int n) {
        q.prepare_ple(toks, n, /*async_stream=*/false, /*direct_metal=*/false, /*upload_gpu=*/false);
    }
    static void call_on_end_read(Qwen4& q) { q.on_end_read(); }
    static void call_on_reset(Qwen4& q) { q.on_reset(); }
    static void call_on_eval_abort(Qwen4& q) { q.on_eval_abort(); }
    static size_t call_host_extra_bytes(const Qwen4& q) { return q.host_extra_bytes(); }
    static const PleGlobalPrefetchStats& stats(const Qwen4& q) { return q.ple_global_.stats; }
    static const PleGlobalPrefetchState& state(const Qwen4& q) { return q.ple_global_; }
    static PleGlobalPrefetchState& state_mut(Qwen4& q) { return q.ple_global_; }
    static strata::ngram::PleReader* reader(Qwen4& q) { return q.ple_reader_.get(); }
    static const std::array<int32_t, 32>& ring0(const Qwen4& q) { return q.ple_ring_[0]; }
    static void seed_ring0(Qwen4& q, int64_t pos, int32_t tok) { q.ple_ring_[0][(size_t) (pos & 31)] = tok; }
    static void detach_test_buffers(Qwen4& q) {
        q.h_ple_emb_ = nullptr;
        q.h_ple_raw_ = nullptr;
    }
    static int call_ple_window_stride(const Qwen4& q) { return q.ple_window_stride(); }
    static void set_stride_policy_state(Qwen4& q, int rows, int read_rows, bool moe_agg, bool all_cached_flag,
                                        int agg_window) {
        q.rows_ = rows;
        q.read_rows_ = read_rows;
        q.opt_.moe_agg = moe_agg;
        q.n_moe_ = 1;
        q.n_expert_ = 8;
        q.cached_ = all_cached_flag ? 8 : 2;
#if defined(STRATA_GPU_METAL)
        q.metal_moe_agg_window_ = agg_window;
        q.metal_moe_agg_window_explicit_ = true;
#else
        (void) agg_window;
#endif
    }
    static void force_capped_hot_plan(Qwen4& q, const int32_t* toks, int64_t total_n, int64_t pos0,
                                      size_t max_hot_rows, int override_win_stride = 0) {
        q.ple_global_reset(/*emit_stats=*/false);
        q.ple_global_.prompt_pos0 = pos0;
        q.ple_global_.prompt_seq = q.bound_;
        q.ple_global_.win_stride = override_win_stride > 0 ? override_win_stride : q.ple_window_stride();
        q.ple_global_.prompt_tokens.assign(toks, toks + total_n);
        q.ple_global_.prompt_prev_ctx.fill(-1);
        for (int s = 1; s < q.ple_ngram_; ++s) {
            const int64_t pp = pos0 - s;
            q.ple_global_.prompt_prev_ctx[(size_t) (s - 1)] = pp >= 0 ? q.ple_ring_[0][(size_t) (pp & 31)] : -1;
        }
        q.ple_global_.hot.plan_with_max_rows(q.ple_hash_config(), q.ple_global_.prompt_tokens.data(), total_n, pos0,
                                             q.ple_global_.prompt_prev_ctx, q.ple_global_.win_stride, max_hot_rows);
        q.ple_global_.stats.active = true;
        const int64_t w0_end = std::min<int64_t>(pos0 + total_n, pos0 + (int64_t) q.ple_global_.win_stride);
        q.ple_global_.cur_win = q.build_and_issue_ple_prompt_window(pos0, w0_end);
    }
};

}  // namespace strata::poly

static void test_qwen4_e2e_direct_and_lifecycle() {
    namespace fs = std::filesystem;
    SyntheticPleTable tbl;
    const fs::path tmp = fs::temp_directory_path() / "polystrata_ple_global_prefetch_test.bin";
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code ec;
            fs::remove(p, ec);
        }
    } cleanup{tmp};

    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(tbl.table.data()), (std::streamsize) tbl.table.size());
        require(out.good(), "failed to write temp PLE table file");
    }

    constexpr int kRows = 64;
    constexpr int kReadRows = 128;
    constexpr int kTail = 29;
    const std::vector<int32_t> prompt = build_multiwindow_prompt(kReadRows, 3, kTail);  // 413 tokens (3x128 + 29)
    const int64_t total_n = (int64_t) prompt.size();
    const int ple_dim = SyntheticPleTable::kNHeads * SyntheticPleTable::kHeadDim;

    // 1. Baseline run (STRATA_PLE_GLOBAL_PREFETCH=0, direct)
    std::vector<float> ref_emb((size_t) total_n * (size_t) ple_dim, 0.f);
    std::array<int32_t, 32> ref_ring{};
    uint64_t base_requests = 0;
    {
        std::vector<float> emb_buf((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<uint8_t> raw_buf((size_t) kRows * (size_t) SyntheticPleTable::kNHeads * SyntheticPleTable::kRowBytes,
                                     0);
        Qwen4 q;
        PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/false,
                                               /*hot_mib=*/32, kRows, kReadRows, /*reader_cache_rows=*/0,
                                               emb_buf.data(), raw_buf.data());
        for (int64_t w = 0; w < total_n; w += kReadRows) {
            const int wn = (int) std::min<int64_t>(kReadRows, total_n - w);
            PleGlobalPrefetchTestAccess::set_pos(q, w);
            PleGlobalPrefetchTestAccess::call_read_begins(q, prompt.data() + w, wn);
            for (int off = 0; off < wn; off += kRows) {
                const int sub_n = std::min(kRows, wn - off);
                PleGlobalPrefetchTestAccess::set_pos(q, w + off);
                PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data() + w + off, sub_n);
                std::memcpy(ref_emb.data() + (size_t) (w + off) * (size_t) ple_dim, emb_buf.data(),
                            (size_t) sub_n * (size_t) ple_dim * sizeof(float));
            }
        }
        PleGlobalPrefetchTestAccess::call_on_end_read(q);
        ref_ring = PleGlobalPrefetchTestAccess::ring0(q);
        base_requests = PleGlobalPrefetchTestAccess::reader(q)->snapshot().requests;
        PleGlobalPrefetchTestAccess::detach_test_buffers(q);
    }

    // 2. Global prefetch run (STRATA_PLE_GLOBAL_PREFETCH=1, direct, full hot cache)
    {
        std::vector<float> emb_buf((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<uint8_t> raw_buf((size_t) kRows * (size_t) SyntheticPleTable::kNHeads * SyntheticPleTable::kRowBytes,
                                     0);
        Qwen4 q;
        PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/true,
                                               /*hot_mib=*/32, kRows, kReadRows, /*reader_cache_rows=*/0,
                                               emb_buf.data(), raw_buf.data());
        const size_t base_extra = PleGlobalPrefetchTestAccess::call_host_extra_bytes(q);
        require(base_extra == 0, "reader_cache_rows=0 should have 0 baseline host_extra_bytes");

        q.prompt_begins(prompt.data(), 0, total_n);
        const size_t active_extra = PleGlobalPrefetchTestAccess::call_host_extra_bytes(q);
        require(active_extra > 0 && active_extra == PleGlobalPrefetchTestAccess::state(q).hot.raw_capacity_bytes(),
                "host_extra_bytes() must account for hot.raw.capacity() while active");

        std::vector<float> got_emb((size_t) total_n * (size_t) ple_dim, -999.f);
        for (int64_t w = 0; w < total_n; w += kReadRows) {
            const int wn = (int) std::min<int64_t>(kReadRows, total_n - w);
            PleGlobalPrefetchTestAccess::set_pos(q, w);
            PleGlobalPrefetchTestAccess::call_read_begins(q, prompt.data() + w, wn);
            for (int off = 0; off < wn; off += kRows) {
                const int sub_n = std::min(kRows, wn - off);
                PleGlobalPrefetchTestAccess::set_pos(q, w + off);
                PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data() + w + off, sub_n);
                std::memcpy(got_emb.data() + (size_t) (w + off) * (size_t) ple_dim, emb_buf.data(),
                            (size_t) sub_n * (size_t) ple_dim * sizeof(float));
            }
        }

        require(std::memcmp(got_emb.data(), ref_emb.data(), ref_emb.size() * sizeof(float)) == 0,
                "STRATA_PLE_GLOBAL_PREFETCH=1 direct output must be bit-identical to baseline");
        require(PleGlobalPrefetchTestAccess::ring0(q) == ref_ring,
                "STRATA_PLE_GLOBAL_PREFETCH=1 must leave ple_ring_ identical to baseline");

        const PleGlobalPrefetchStats st = PleGlobalPrefetchTestAccess::stats(q);
        const auto rstats = PleGlobalPrefetchTestAccess::reader(q)->snapshot();
        require(st.windows == 4, "expected 4 windows (3x128 + 29)");
        require(st.issue_calls == 4, "expected exactly 1 PleReader::issue() per window");
        require(st.hot_hit_unique > 0 && st.hot_hit_refs > 0, "expected cross-window hot-cache hits");
        require(rstats.requests == st.unique_rows_read,
                "zero second PleReader::issue() calls: reader requests must equal unique_rows_read");
        require(rstats.requests < base_requests,
                "global dedup + hot cache must issue strictly fewer row requests than baseline");

        PleGlobalPrefetchTestAccess::call_on_end_read(q);
        require(PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) == base_extra,
                "on_end_read() must release hot_raw back to 0 bytes");
        require(PleGlobalPrefetchTestAccess::state(q).hot.raw.capacity() == 0,
                "on_end_read() must drop hot.raw.capacity() to 0");
        // Idempotent second on_end_read()
        PleGlobalPrefetchTestAccess::call_on_end_read(q);
        require(PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) == base_extra,
                "second on_end_read() must remain clean");

        PleGlobalPrefetchTestAccess::detach_test_buffers(q);
    }

    // 3. Tight hot-cache cap smaller than repeated count on real Qwen4 + PleReader
    {
        std::vector<float> emb_buf((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<uint8_t> raw_buf((size_t) kRows * (size_t) SyntheticPleTable::kNHeads * SyntheticPleTable::kRowBytes,
                                     0);
        Qwen4 q;
        PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/true,
                                               /*hot_mib=*/32, kRows, kReadRows, /*reader_cache_rows=*/0,
                                               emb_buf.data(), raw_buf.data());
        PleGlobalPrefetchTestAccess::force_capped_hot_plan(q, prompt.data(), total_n, 0, /*max_hot_rows=*/8);
        require(PleGlobalPrefetchTestAccess::state(q).hot.keys.size() == 8, "tight cap must keep exactly 8 hot rows");

        std::vector<float> got_emb((size_t) total_n * (size_t) ple_dim, -999.f);
        for (int64_t w = 0; w < total_n; w += kReadRows) {
            const int wn = (int) std::min<int64_t>(kReadRows, total_n - w);
            PleGlobalPrefetchTestAccess::set_pos(q, w);
            PleGlobalPrefetchTestAccess::call_read_begins(q, prompt.data() + w, wn);
            for (int off = 0; off < wn; off += kRows) {
                const int sub_n = std::min(kRows, wn - off);
                PleGlobalPrefetchTestAccess::set_pos(q, w + off);
                PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data() + w + off, sub_n);
                std::memcpy(got_emb.data() + (size_t) (w + off) * (size_t) ple_dim, emb_buf.data(),
                            (size_t) sub_n * (size_t) ple_dim * sizeof(float));
            }
        }
        require(std::memcmp(got_emb.data(), ref_emb.data(), ref_emb.size() * sizeof(float)) == 0,
                "capped hot cache direct output must be bit-identical to baseline");
        PleGlobalPrefetchTestAccess::call_on_end_read(q);
        PleGlobalPrefetchTestAccess::detach_test_buffers(q);
    }

    // 4. Contiguous window-boundary straddle (e.g. serve `between` chunk crossing win_stride boundary)
    {
        std::vector<float> emb_buf((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<uint8_t> raw_buf((size_t) kRows * (size_t) SyntheticPleTable::kNHeads * SyntheticPleTable::kRowBytes,
                                     0);
        Qwen4 q;
        PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/true,
                                               /*hot_mib=*/32, kRows, kReadRows, /*reader_cache_rows=*/0,
                                               emb_buf.data(), raw_buf.data());
        q.prompt_begins(prompt.data(), 0, total_n);
        const int slices[] = {64, 32, 64, 64, 64, 64, 61};  // 96..160 straddles 128!
        std::vector<float> got_emb((size_t) total_n * (size_t) ple_dim, -999.f);
        int64_t cur_pos = 0;
        for (int s : slices) {
            PleGlobalPrefetchTestAccess::set_pos(q, cur_pos);
            PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data() + cur_pos, s);
            std::memcpy(got_emb.data() + (size_t) cur_pos * (size_t) ple_dim, emb_buf.data(),
                        (size_t) s * (size_t) ple_dim * sizeof(float));
            cur_pos += s;
        }
        require(cur_pos == total_n, "straddle slices must sum to total_n");
        require(std::memcmp(got_emb.data(), ref_emb.data(), ref_emb.size() * sizeof(float)) == 0,
                "contiguous straddle output must be bit-identical to baseline");
        const PleGlobalPrefetchStats straddle_st = PleGlobalPrefetchTestAccess::stats(q);
        require(straddle_st.windows == 4 && straddle_st.issue_calls == 4,
                "contiguous straddle must stay on global prefetch with 4 windows / 4 issues");
        PleGlobalPrefetchTestAccess::call_on_end_read(q);
        PleGlobalPrefetchTestAccess::detach_test_buffers(q);
    }

    // 4b. Multi-window non-dividing boundary crossing (including kNextMultiWindow where slice starts at next_win
    //     and crosses into window 2) on real Qwen4 + PleReader
    {
        constexpr int kWideRows = 160;
        std::vector<float> emb_buf((size_t) kWideRows * (size_t) ple_dim, 0.f);
        std::vector<uint8_t> raw_buf(
            (size_t) kWideRows * (size_t) SyntheticPleTable::kNHeads * SyntheticPleTable::kRowBytes, 0);
        Qwen4 q;
        PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/true,
                                               /*hot_mib=*/32, kWideRows, kReadRows, /*reader_cache_rows=*/0,
                                               emb_buf.data(), raw_buf.data());
        // Explicitly pin win_stride = 128 (< kWideRows = 160) so total_n = 413 forms 4 windows:
        // [0..128), [128..256), [256..384), [384..413), and slice 1 ([128..288)) exercises kNextMultiWindow!
        PleGlobalPrefetchTestAccess::force_capped_hot_plan(q, prompt.data(), total_n, 0, /*max_hot_rows=*/10000,
                                                           /*override_win_stride=*/kReadRows);
        require(PleGlobalPrefetchTestAccess::state(q).win_stride == kReadRows,
                "Test 4b must arm win_stride=128 (4 windows over 413 tokens)");
        const int slices[] = {128, 160, 125};  // 0..128 (kCurSingle), 128..288 (kNextMultiWindow), 288..413 (kCurMultiWindow)
        std::vector<float> got_emb((size_t) total_n * (size_t) ple_dim, -999.f);
        int64_t cur_pos = 0;
        for (int s : slices) {
            if (cur_pos == kReadRows) {
                require(classify_ple_global_slice(PleGlobalPrefetchTestAccess::state(q), 0, cur_pos,
                                                  prompt.data() + cur_pos, s, PleGlobalPrefetchTestAccess::ring0(q),
                                                  SyntheticPleTable::kNgram) == PleSliceMatch::kNextMultiWindow,
                        "slice [128..288) must exercise kNextMultiWindow");
            }
            PleGlobalPrefetchTestAccess::set_pos(q, cur_pos);
            PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data() + cur_pos, s);
            std::memcpy(got_emb.data() + (size_t) cur_pos * (size_t) ple_dim, emb_buf.data(),
                        (size_t) s * (size_t) ple_dim * sizeof(float));
            cur_pos += s;
        }
        require(cur_pos == total_n, "wide crossing slices must sum to total_n");
        require(std::memcmp(got_emb.data(), ref_emb.data(), ref_emb.size() * sizeof(float)) == 0,
                "multi-window crossing output must be bit-identical to baseline");
        const PleGlobalPrefetchStats st = PleGlobalPrefetchTestAccess::stats(q);
        require(st.windows == 4 && st.issue_calls == 4,
                "multi-window crossing must never fall back or re-issue sync reads");
        PleGlobalPrefetchTestAccess::call_on_end_read(q);
        PleGlobalPrefetchTestAccess::detach_test_buffers(q);
    }

    // 5. Token mismatch fallback safety: mutated token drops stale window and produces exact output
    {
        std::vector<int32_t> mutated = prompt;
        mutated[135] = 99999;  // diverge inside Window 1
        std::vector<float> emb_mut_ref((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<float> emb_mut_got((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<uint8_t> raw_buf((size_t) kRows * (size_t) SyntheticPleTable::kNHeads * SyntheticPleTable::kRowBytes,
                                     0);

        // Baseline for mutated window 1 first 64 tokens
        {
            Qwen4 q;
            PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/false,
                                                   /*hot_mib=*/32, kRows, kReadRows, 0, emb_mut_ref.data(),
                                                   raw_buf.data());
            for (int64_t p = 0; p < kReadRows; p += kRows) {
                PleGlobalPrefetchTestAccess::set_pos(q, p);
                PleGlobalPrefetchTestAccess::call_prepare_ple(q, mutated.data() + p, kRows);
            }
            PleGlobalPrefetchTestAccess::set_pos(q, kReadRows);
            PleGlobalPrefetchTestAccess::call_prepare_ple(q, mutated.data() + kReadRows, kRows);
            PleGlobalPrefetchTestAccess::detach_test_buffers(q);
        }
        // Global prefetch armed with original `prompt`, then fed `mutated` at Window 1
        {
            Qwen4 q;
            PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/true,
                                                   /*hot_mib=*/32, kRows, kReadRows, 0, emb_mut_got.data(),
                                                   raw_buf.data());
            q.prompt_begins(prompt.data(), 0, total_n);
            for (int64_t p = 0; p < kReadRows; p += kRows) {
                PleGlobalPrefetchTestAccess::set_pos(q, p);
                PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data() + p, kRows);
            }
            // Window 1 (`next_win`) is in flight for original `prompt`; now feed `mutated`!
            PleGlobalPrefetchTestAccess::set_pos(q, kReadRows);
            PleGlobalPrefetchTestAccess::call_prepare_ple(q, mutated.data() + kReadRows, kRows);
            require(PleGlobalPrefetchTestAccess::state(q).cur_win == nullptr &&
                        PleGlobalPrefetchTestAccess::state(q).next_win == nullptr,
                    "token mismatch must safely drain and drop stale windows");
            require(std::memcmp(emb_mut_got.data(), emb_mut_ref.data(), emb_mut_ref.size() * sizeof(float)) == 0,
                    "token mismatch fallback output must match baseline bit-for-bit");
            PleGlobalPrefetchTestAccess::call_on_end_read(q);
            PleGlobalPrefetchTestAccess::detach_test_buffers(q);
        }
    }

    // 6. Lifecycle & cancellation UAF safety under real delayed worker-thread I/O:
    //    on_eval_abort(), on_reset(), and ~Qwen4() with tickets actively in flight!
    {
        std::vector<float> emb_buf((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<uint8_t> raw_buf((size_t) kRows * (size_t) SyntheticPleTable::kNHeads * SyntheticPleTable::kRowBytes,
                                     0);
        // 6a. on_eval_abort() and on_reset() while tickets are actively delayed in worker
        {
            Qwen4 q;
            PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/true,
                                                   /*hot_mib=*/32, kRows, kReadRows, 0, emb_buf.data(), raw_buf.data());
            PleGlobalPrefetchTestAccess::reader(q)->set_injected_delay_us(5000.0);

            q.prompt_begins(prompt.data(), 0, total_n);
            require(PleGlobalPrefetchTestAccess::state(q).cur_win != nullptr &&
                        PleGlobalPrefetchTestAccess::state(q).cur_win->has_ticket,
                    "Window 0 ticket must be in flight");
            PleGlobalPrefetchTestAccess::call_on_eval_abort(q);
            require(PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) == 0,
                    "on_eval_abort() must free hot_raw");
            require(PleGlobalPrefetchTestAccess::state(q).cur_win == nullptr &&
                        PleGlobalPrefetchTestAccess::state(q).next_win == nullptr,
                    "on_eval_abort() must drain and clear windows");

            // Re-arm, advance to trigger async next_win, then call on_reset() while next_win is delayed in flight
            PleGlobalPrefetchTestAccess::set_pos(q, 0);
            q.prompt_begins(prompt.data(), 0, total_n);
            PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data(), kRows);
            require(PleGlobalPrefetchTestAccess::state(q).next_win != nullptr &&
                        PleGlobalPrefetchTestAccess::state(q).next_win->has_ticket,
                    "Window 1 next_win ticket must be in flight");
            PleGlobalPrefetchTestAccess::call_on_reset(q);
            require(PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) == 0,
                    "on_reset() must free hot_raw");
            require(PleGlobalPrefetchTestAccess::state(q).cur_win == nullptr &&
                        PleGlobalPrefetchTestAccess::state(q).next_win == nullptr,
                    "on_reset() must drain and clear windows");

            // 6b. ~Qwen4() while next_win is actively delayed in flight!
            PleGlobalPrefetchTestAccess::set_pos(q, 0);
            q.prompt_begins(prompt.data(), 0, total_n);
            PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data(), kRows);
            require(PleGlobalPrefetchTestAccess::state(q).next_win != nullptr &&
                        PleGlobalPrefetchTestAccess::state(q).next_win->has_ticket,
                    "Window 1 ticket must be in flight before ~Qwen4()");
            PleGlobalPrefetchTestAccess::detach_test_buffers(q);
        }  // ~Qwen4() runs here with in-flight delayed ticket — must drain cleanly with 0 UAF!
    }

    // 7. Part B (--ple-mmap) batch dedup + offset-sort bit-exact parity on real Qwen4
    {
        std::vector<float> emb_base((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<float> emb_opt((size_t) kRows * (size_t) ple_dim, -1.f);
        {
            Qwen4 q;
            PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/false, /*global_prefetch=*/false,
                                                   /*hot_mib=*/32, kRows, kReadRows, 0, emb_base.data(), nullptr);
            PleGlobalPrefetchTestAccess::set_pos(q, 0);
            PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data(), kRows);
            PleGlobalPrefetchTestAccess::detach_test_buffers(q);
        }
        {
            Qwen4 q;
            PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/false, /*global_prefetch=*/true,
                                                   /*hot_mib=*/32, kRows, kReadRows, 0, emb_opt.data(), nullptr);
            PleGlobalPrefetchTestAccess::set_pos(q, 0);
            PleGlobalPrefetchTestAccess::call_prepare_ple(q, prompt.data(), kRows);
            require(std::memcmp(emb_opt.data(), emb_base.data(), emb_base.size() * sizeof(float)) == 0,
                    "--ple-mmap batch dedup + sort output must be bit-identical to baseline");
            const PleGlobalPrefetchStats st = PleGlobalPrefetchTestAccess::stats(q);
            require(st.mmap_batches == 1 && st.mmap_unique_rows < st.mmap_total_refs,
                    "--ple-mmap batch dedup must record deduplicated batch stats");
            PleGlobalPrefetchTestAccess::call_on_end_read(q);
            PleGlobalPrefetchTestAccess::detach_test_buffers(q);
        }
    }

    // 8. ple_window_stride() policy: only clamp to agg_max_window() when opt_.moe_agg && all_cached()
    {
        Qwen4 q;
        PleGlobalPrefetchTestAccess::set_stride_policy_state(q, /*rows=*/1024, /*read_rows=*/32768,
                                                             /*moe_agg=*/true, /*all_cached=*/false,
                                                             /*agg_window=*/8192);
        require(PleGlobalPrefetchTestAccess::call_ple_window_stride(q) == 32768,
                "ple_window_stride() must return read_rows_ when !all_cached() (layer-outer read)");

        PleGlobalPrefetchTestAccess::set_stride_policy_state(q, /*rows=*/1024, /*read_rows=*/32768,
                                                             /*moe_agg=*/true, /*all_cached=*/true,
                                                             /*agg_window=*/8192);
#if defined(STRATA_GPU_METAL)
        require(PleGlobalPrefetchTestAccess::call_ple_window_stride(q) == 8192,
                "ple_window_stride() on Metal must return agg_max_window() when opt_.moe_agg && all_cached()");
#else
        require(PleGlobalPrefetchTestAccess::call_ple_window_stride(q) == 32768,
                "ple_window_stride() on non-Metal must return read_rows_");
#endif

        PleGlobalPrefetchTestAccess::set_stride_policy_state(q, /*rows=*/1024, /*read_rows=*/32768,
                                                             /*moe_agg=*/false, /*all_cached=*/true,
                                                             /*agg_window=*/8192);
        require(PleGlobalPrefetchTestAccess::call_ple_window_stride(q) == 32768,
                "ple_window_stride() must return read_rows_ when !opt_.moe_agg");
    }

    // 9. prompt_begins() early-return stale-state cleanup (short / mismatched pos0 / null tokens)
    {
        std::vector<float> emb_buf((size_t) kRows * (size_t) ple_dim, 0.f);
        std::vector<uint8_t> raw_buf((size_t) kRows * (size_t) SyntheticPleTable::kNHeads * SyntheticPleTable::kRowBytes,
                                     0);
        Qwen4 q;
        PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/true,
                                               /*hot_mib=*/32, kRows, kReadRows, 0, emb_buf.data(), raw_buf.data());

        // Arm active cur_win + hot_raw, then call short prompt_begins (< kStageRows)
        q.prompt_begins(prompt.data(), 0, total_n);
        require(PleGlobalPrefetchTestAccess::state(q).cur_win != nullptr &&
                    PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) > 0,
                "valid prompt_begins() must arm cur_win and hot_raw");
        q.prompt_begins(prompt.data(), 0, kStageRows - 1);
        require(PleGlobalPrefetchTestAccess::state(q).cur_win == nullptr &&
                    PleGlobalPrefetchTestAccess::state(q).next_win == nullptr &&
                    PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) == 0,
                "short prompt_begins() early return must clear stale cur_win and hot_raw");

        // Re-arm, then call prompt_begins() with mismatched pos0 != pos_
        q.prompt_begins(prompt.data(), 0, total_n);
        require(PleGlobalPrefetchTestAccess::state(q).cur_win != nullptr &&
                    PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) > 0,
                "valid prompt_begins() must re-arm cur_win and hot_raw");
        q.prompt_begins(prompt.data(), 10, total_n);
        require(PleGlobalPrefetchTestAccess::state(q).cur_win == nullptr &&
                    PleGlobalPrefetchTestAccess::state(q).next_win == nullptr &&
                    PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) == 0,
                "mismatched-pos0 prompt_begins() early return must clear stale cur_win and hot_raw");

        // Re-arm, then call prompt_begins() with nullptr tokens
        q.prompt_begins(prompt.data(), 0, total_n);
        require(PleGlobalPrefetchTestAccess::state(q).cur_win != nullptr &&
                    PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) > 0,
                "valid prompt_begins() must re-arm before null-tokens check");
        q.prompt_begins(nullptr, 0, total_n);
        require(PleGlobalPrefetchTestAccess::state(q).cur_win == nullptr &&
                    PleGlobalPrefetchTestAccess::state(q).next_win == nullptr &&
                    PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) == 0,
                "null-tokens prompt_begins() early return must clear stale cur_win and hot_raw");

        PleGlobalPrefetchTestAccess::detach_test_buffers(q);
    }

    // 10. Real Qwen4 + Engine::images() mixed vision prompt (short text + image + straddling image + long text read)
    {
        constexpr int32_t kVisPleImg = 151655;  // distinct from SyntheticPleTable::kEos (= 2)
        static_assert(kVisPleImg != SyntheticPleTable::kEos, "kVisPleImg must differ from kEos");
        const Image imgs[2] = {
            {14, 48, 8, nullptr},   // [14, 62) inside Window 0 [0, 128)
            {112, 32, 8, nullptr},  // [112, 144) straddling win_stride = 128
        };
        std::vector<int32_t> vis_prompt = prompt;
        for (int p = 14; p < 62; ++p) vis_prompt[(size_t) p] = 900000 + p;
        for (int p = 112; p < 144; ++p) vis_prompt[(size_t) p] = 900000 + p;

        const int eval_slices[4][2] = {{0, 14}, {14, 48}, {62, 50}, {112, 32}};
        constexpr int64_t kReadStart = 144;
        const int read_len = (int) (total_n - kReadStart);

        // 10a. Baseline run (STRATA_PLE_GLOBAL_PREFETCH=0, direct, with q.images())
        std::vector<float> vis_ref_emb((size_t) total_n * (size_t) ple_dim, 0.f);
        std::array<int32_t, 32> vis_ref_ring{};
        uint64_t vis_base_requests = 0;
        {
            std::vector<float> emb_buf((size_t) kRows * (size_t) ple_dim, 0.f);
            std::vector<uint8_t> raw_buf(
                (size_t) kRows * (size_t) SyntheticPleTable::kNHeads * SyntheticPleTable::kRowBytes, 0);
            Qwen4 q;
            PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/false,
                                                   /*hot_mib=*/32, kRows, kReadRows, /*reader_cache_rows=*/0,
                                                   emb_buf.data(), raw_buf.data());
            PleGlobalPrefetchTestAccess::set_ple_img(q, kVisPleImg);
            q.images(imgs, 2);

            for (const auto& sl : eval_slices) {
                PleGlobalPrefetchTestAccess::set_pos(q, sl[0]);
                PleGlobalPrefetchTestAccess::call_prepare_ple(q, vis_prompt.data() + sl[0], sl[1]);
                std::memcpy(vis_ref_emb.data() + (size_t) sl[0] * (size_t) ple_dim, emb_buf.data(),
                            (size_t) sl[1] * (size_t) ple_dim * sizeof(float));
            }
            PleGlobalPrefetchTestAccess::set_pos(q, kReadStart);
            PleGlobalPrefetchTestAccess::call_read_begins(q, vis_prompt.data() + kReadStart, read_len);
            for (int off = 0; off < read_len; off += kRows) {
                const int sub_n = std::min(kRows, read_len - off);
                PleGlobalPrefetchTestAccess::set_pos(q, kReadStart + off);
                PleGlobalPrefetchTestAccess::call_prepare_ple(q, vis_prompt.data() + kReadStart + off, sub_n);
                std::memcpy(vis_ref_emb.data() + (size_t) (kReadStart + off) * (size_t) ple_dim, emb_buf.data(),
                            (size_t) sub_n * (size_t) ple_dim * sizeof(float));
            }
            PleGlobalPrefetchTestAccess::call_on_end_read(q);
            vis_ref_ring = PleGlobalPrefetchTestAccess::ring0(q);
            vis_base_requests = PleGlobalPrefetchTestAccess::reader(q)->snapshot().requests;
            PleGlobalPrefetchTestAccess::detach_test_buffers(q);
        }

        // 10b. Global prefetch run (STRATA_PLE_GLOBAL_PREFETCH=1, direct, with q.images() + q.prompt_begins())
        {
            std::vector<float> emb_buf((size_t) kRows * (size_t) ple_dim, 0.f);
            std::vector<uint8_t> raw_buf(
                (size_t) kRows * (size_t) SyntheticPleTable::kNHeads * SyntheticPleTable::kRowBytes, 0);
            Qwen4 q;
            PleGlobalPrefetchTestAccess::configure(q, tbl, tmp.string(), /*direct=*/true, /*global_prefetch=*/true,
                                                   /*hot_mib=*/32, kRows, kReadRows, /*reader_cache_rows=*/0,
                                                   emb_buf.data(), raw_buf.data());
            PleGlobalPrefetchTestAccess::set_ple_img(q, kVisPleImg);
            q.images(imgs, 2);

            q.prompt_begins(vis_prompt.data(), 0, total_n);
            const auto& armed = PleGlobalPrefetchTestAccess::state(q);
            require(armed.cur_win != nullptr && armed.prompt_tokens.size() == (size_t) total_n,
                    "Qwen4::prompt_begins() with images must arm cur_win and normalized prompt_tokens");
            require(armed.prompt_tokens[14] == kVisPleImg && armed.prompt_tokens[61] == kVisPleImg &&
                        armed.prompt_tokens[112] == kVisPleImg && armed.prompt_tokens[143] == kVisPleImg &&
                        armed.prompt_tokens[62] == vis_prompt[62] && armed.prompt_tokens[144] == vis_prompt[144],
                    "Qwen4::prompt_begins() must normalize image spans to ple_img_ and leave text tokens unchanged");

            std::vector<float> vis_got_emb((size_t) total_n * (size_t) ple_dim, -999.f);
            for (const auto& sl : eval_slices) {
                PleGlobalPrefetchTestAccess::set_pos(q, sl[0]);
                PleGlobalPrefetchTestAccess::call_prepare_ple(q, vis_prompt.data() + sl[0], sl[1]);
                std::memcpy(vis_got_emb.data() + (size_t) sl[0] * (size_t) ple_dim, emb_buf.data(),
                            (size_t) sl[1] * (size_t) ple_dim * sizeof(float));
                if (sl[0] == 0) {
                    require(PleGlobalPrefetchTestAccess::state(q).next_win != nullptr &&
                                PleGlobalPrefetchTestAccess::state(q).next_win->p0 == kReadRows,
                            "short-text eval() slice [0, 14) must immediately issue Window 1 next_win");
                }
            }
            // Straddling image [112, 144) must advance cur_win to [128, 256) and pre-issue Window 2 [256, 384)
            require(PleGlobalPrefetchTestAccess::state(q).cur_win != nullptr &&
                        PleGlobalPrefetchTestAccess::state(q).cur_win->p0 == kReadRows,
                    "straddling image [112, 144) must advance cur_win to Window 1 [128, 256)");

            PleGlobalPrefetchTestAccess::set_pos(q, kReadStart);
            PleGlobalPrefetchTestAccess::call_read_begins(q, vis_prompt.data() + kReadStart, read_len);
            require(PleGlobalPrefetchTestAccess::state(q).cur_win != nullptr &&
                        PleGlobalPrefetchTestAccess::state(q).cur_win->p0 == kReadRows,
                    "Qwen4::read_begins() after straddling image must preserve active global prefetch window");

            for (int off = 0; off < read_len; off += kRows) {
                const int sub_n = std::min(kRows, read_len - off);
                PleGlobalPrefetchTestAccess::set_pos(q, kReadStart + off);
                PleGlobalPrefetchTestAccess::call_prepare_ple(q, vis_prompt.data() + kReadStart + off, sub_n);
                std::memcpy(vis_got_emb.data() + (size_t) (kReadStart + off) * (size_t) ple_dim, emb_buf.data(),
                            (size_t) sub_n * (size_t) ple_dim * sizeof(float));
            }

            require(std::memcmp(vis_got_emb.data(), vis_ref_emb.data(), vis_ref_emb.size() * sizeof(float)) == 0,
                    "Qwen4 global prefetch with images() must be bit-identical to baseline");
            require(PleGlobalPrefetchTestAccess::ring0(q) == vis_ref_ring,
                    "Qwen4 global prefetch with images() must leave ple_ring_ identical to baseline");

            const PleGlobalPrefetchStats st = PleGlobalPrefetchTestAccess::stats(q);
            const auto rstats = PleGlobalPrefetchTestAccess::reader(q)->snapshot();
            require(st.windows == 4 && st.issue_calls == 4,
                    "mixed Qwen4 vision prompt must issue exactly 4 windows with zero sync fallbacks");
            require(st.hot_hit_unique > 0 && st.hot_hit_refs > 0,
                    "mixed Qwen4 vision prompt must register cross-window hot-cache hits");
            require(rstats.requests == st.unique_rows_read,
                    "mixed Qwen4 vision prompt must make zero second PleReader::issue() calls");
            require(rstats.requests < vis_base_requests,
                    "mixed Qwen4 vision global prefetch must read strictly fewer rows than baseline");

            PleGlobalPrefetchTestAccess::call_on_end_read(q);
            require(PleGlobalPrefetchTestAccess::call_host_extra_bytes(q) == 0 &&
                        PleGlobalPrefetchTestAccess::state(q).cur_win == nullptr &&
                        PleGlobalPrefetchTestAccess::state(q).next_win == nullptr &&
                        PleGlobalPrefetchTestAccess::state(q).hot.raw.capacity() == 0 &&
                        PleGlobalPrefetchTestAccess::state(q).prompt_tokens.empty(),
                    "Qwen4::on_end_read() after vision prompt must release all PLE global prefetch state");
            PleGlobalPrefetchTestAccess::detach_test_buffers(q);
        }
    }

    std::printf("  [PASS] test_qwen4_e2e_direct_and_lifecycle\n");
}
#endif

int main() {
    std::printf("ple_global_prefetch_test:\n");
    test_env_parsing();
    test_metal_18gib_tier_defaults();
    test_metal_verified_tier_ple_defaults();
    test_cuda_auto_ple_direct();
    test_shards_release_single_tensor_shard();
    test_planner_and_window_dedup();
    test_mmap_dedup_sort();
    test_ple_win_stride_alignment();
    test_multiwindow_overlap_and_boundary_crossing();
    test_mixed_vision_prompt_global_prefetch();
#if defined(STRATA_PLE_TEST_WITH_QWEN4)
    test_qwen4_e2e_direct_and_lifecycle();
#endif
    std::puts("ple_global_prefetch_test: ALL PASSED");
    return 0;
}
