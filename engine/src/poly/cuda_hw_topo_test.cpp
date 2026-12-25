// src/poly/cuda_hw_topo_test.cpp - Host-only unit tests for CudaHwTopo, strict hardware-tier
// whitelist predicates, CudaTierDefaults, lock-free active defaults storage, and STRATA_CUDA_AUTOTUNE.
#include "cuda_hw_topo.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace strata::poly::cuda_detail;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "cuda_hw_topo_test:%d: FAILED: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

constexpr uint64_t kGiB = uint64_t(1) << 30;

void set_test_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

struct ScopedEnv {
    std::string name;
    bool had = false;
    std::string prev;
    explicit ScopedEnv(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had = true;
            prev = v;
        }
    }
    ~ScopedEnv() {
        if (had) set_test_env(name.c_str(), prev.c_str());
        else set_test_env(name.c_str(), nullptr);
    }
};

bool defaults_equal(const CudaTierDefaults& a, const CudaTierDefaults& b) noexcept {
    return a.win_mirror_default == b.win_mirror_default &&
           a.win_read_ahead_default == b.win_read_ahead_default &&
           a.draft_cache_boost == b.draft_cache_boost &&
           a.bell_spin_backoff == b.bell_spin_backoff &&
           a.idx_pool_fp16 == b.idx_pool_fp16 &&
           a.idx_pool_fp16_tc == b.idx_pool_fp16_tc &&
           a.demote_reclaim == b.demote_reclaim &&
           a.vmm_big_pool == b.vmm_big_pool &&
           a.stage_rest_coalesce == b.stage_rest_coalesce &&
           a.nvfp4_swiglu_fuse == b.nvfp4_swiglu_fuse &&
           a.ple_global_prefetch == b.ple_global_prefetch &&
           a.qsa_pair_nvfp4 == b.qsa_pair_nvfp4 &&
           a.stage_lend_decode == b.stage_lend_decode &&
           a.q8_tma_bk64 == b.q8_tma_bk64 &&
           a.nvfp4_fast == b.nvfp4_fast &&
           a.fast_topp == b.fast_topp &&
           a.hc_up_fused == b.hc_up_fused &&
           a.bco_chunk == b.bco_chunk &&
           a.pinned_row_ring_mib == b.pinned_row_ring_mib &&
           a.cuda_gr_planes_mma == b.cuda_gr_planes_mma &&
           a.q8p_wide_tc == b.q8p_wide_tc &&
           a.cuda_bf16_wide_gemv == b.cuda_bf16_wide_gemv &&
           a.cuda_moe_tiled == b.cuda_moe_tiled &&
           a.cuda_indirect_graph == b.cuda_indirect_graph;
}

CudaHwTopo make_win8g_topo(uint64_t vram_bytes = 8 * kGiB, uint64_t host_ram_bytes = uint64_t(31.3 * double(kGiB))) {
    CudaHwTopo t{};
    t.sm_major = 12;
    t.sm_minor = 0;
    t.sm_count = 26;
    t.total_vram_bytes = vram_bytes;
    t.host_ram_bytes = host_ram_bytes;
    t.is_windows = true;
    t.is_wddm = true;
    t.cpu_has_avx512_vnni = true;
    t.cuda_runtime_ver = 13000;
    t.cuda_driver_ver = 13000;
    t.device_name = "NVIDIA GeForce RTX 5060 Laptop GPU";
    return t;
}

CudaHwTopo make_linux96g_topo(uint64_t vram_bytes = 96 * kGiB, uint64_t host_ram_bytes = 128 * kGiB) {
    CudaHwTopo t{};
    t.sm_major = 12;
    t.sm_minor = 0;
    t.sm_count = 188;
    t.total_vram_bytes = vram_bytes;
    t.host_ram_bytes = host_ram_bytes;
    t.is_windows = false;
    t.is_wddm = false;
    t.cpu_has_avx512_vnni = true;
    t.cuda_runtime_ver = 13000;
    t.cuda_driver_ver = 13000;
    t.device_name = "NVIDIA RTX PRO 6000 Blackwell";
    return t;
}

CudaHwTopo make_sm89_24g_linux_topo() {
    CudaHwTopo t{};
    t.sm_major = 8;
    t.sm_minor = 9;
    t.sm_count = 128;
    t.total_vram_bytes = 24 * kGiB;
    t.host_ram_bytes = 64 * kGiB;
    t.is_windows = false;
    t.is_wddm = false;
    t.cuda_runtime_ver = 12080;
    t.cuda_driver_ver = 12080;
    t.device_name = "NVIDIA GeForce RTX 4090";
    return t;
}

void test_parse_cuda_autotune_env() {
    // Phase 4a default_on = false when omitted or explicit false; true when default_on = true.
    CHECK(!parse_cuda_autotune_env(nullptr));
    CHECK(!parse_cuda_autotune_env(""));
    CHECK(!parse_cuda_autotune_env(nullptr, false));
    CHECK(!parse_cuda_autotune_env("", false));
    CHECK(parse_cuda_autotune_env(nullptr, true));
    CHECK(parse_cuda_autotune_env("", true));

    const char* truthy[] = {"1", "on", "ON", "On", "true", "TRUE", "True", "yes", "YES", "Yes", "auto", "AUTO", "Auto"};
    for (const char* v : truthy) {
        CHECK(parse_cuda_autotune_env(v, false));
        CHECK(parse_cuda_autotune_env(v, true));
    }

    const char* falsy[] = {"0", "off", "OFF", "Off", "false", "FALSE", "False", "no", "NO", "No"};
    for (const char* v : falsy) {
        CHECK(!parse_cuda_autotune_env(v, false));
        CHECK(!parse_cuda_autotune_env(v, true));
    }

    const char* invalid[] = {"2", "-1", "maybe", "refresh", " 1", "1 ", "on1", "true1", "y", "n"};
    for (const char* v : invalid) {
        bool threw = false;
        try {
            (void) parse_cuda_autotune_env(v, false);
        } catch (const std::runtime_error& e) {
            threw = std::strstr(e.what(), "STRATA_CUDA_AUTOTUNE") != nullptr;
        }
        CHECK(threw);
    }
}

void test_parse_optional_bool_str() {
    CHECK(parse_optional_bool_str(nullptr) == -1);
    CHECK(parse_optional_bool_str("") == -1);

    const char* truthy[] = {"1", "on", "ON", "On", "true", "TRUE", "True", "yes", "YES", "Yes"};
    for (const char* v : truthy) CHECK(parse_optional_bool_str(v) == 1);

    const char* falsy[] = {"0", "off", "OFF", "false", "FALSE", "no", "NO", "2", "auto", "invalid", " 1"};
    for (const char* v : falsy) CHECK(parse_optional_bool_str(v) == 0);
}

void test_tier_whitelist_matrix() {
    const CudaTierDefaults baseline{};

    // 1. Verified sm120-8g-wddm-32g (partial cache, non-split)
    {
        const CudaHwTopo topo = make_win8g_topo();
        CudaTierContext ctx{};
        ctx.all_cached = false;
        ctx.split = false;
        ctx.ple_direct = false;

        CHECK(is_cuda_sm120_8g_wddm_tier(topo, ctx));
        CHECK(!is_cuda_sm120_96g_linux_tier(topo, ctx));
        CHECK(is_cuda_sm120_8g_wddm_early(topo, false, true));
        CHECK(!is_cuda_sm120_8g_wddm_early(topo, false, false));
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, true), "sm120-8g-wddm-32g") == 0);

        const CudaTierDefaults d = cuda_tier_defaults(topo, ctx, true);
        CHECK(d.win_mirror_default == 0);
        CHECK(d.win_read_ahead_default == 0);
        CHECK(d.draft_cache_boost == 2.0f);
        CHECK(d.bell_spin_backoff);
        CHECK(d.idx_pool_fp16);
        CHECK(d.idx_pool_fp16_tc);  // ALWAYS coupled with idx_pool_fp16
        CHECK(d.demote_reclaim);
        CHECK(d.vmm_big_pool);
        CHECK(d.stage_rest_coalesce);
        CHECK(d.nvfp4_swiglu_fuse);
        CHECK(!d.ple_global_prefetch);  // Gated on ctx.ple_direct == true
        CHECK(d.qsa_pair_nvfp4);
        CHECK(d.stage_lend_decode);
        CHECK(d.q8_tma_bk64);
        CHECK(d.nvfp4_fast);
        CHECK(d.fast_topp);
        CHECK(!d.hc_up_fused);  // Explicit anti-trap invariant!

        // All 96G fields must remain strictly OFF on Win8G.
        CHECK(!d.bco_chunk);
        CHECK(d.pinned_row_ring_mib == 0);
        CHECK(!d.cuda_gr_planes_mma);
        CHECK(!d.q8p_wide_tc);
        CHECK(!d.cuda_bf16_wide_gemv);
        CHECK(!d.cuda_moe_tiled);
        CHECK(!d.cuda_indirect_graph);

        // ple_global_prefetch activates when ctx.ple_direct == true.
        ctx.ple_direct = true;
        const CudaTierDefaults d_ple = cuda_tier_defaults(topo, ctx, true);
        CHECK(d_ple.ple_global_prefetch);
        CHECK(!d_ple.hc_up_fused);

        // autotune = false forces "off" and exact baseline.
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, false), "off") == 0);
        CHECK(defaults_equal(cuda_tier_defaults(topo, ctx, false), baseline));

        // Early defaults on sm120-8g-wddm: active only when partial_cache_expected == true.
        const CudaTierDefaults de = cuda_tier_defaults_early(topo, false, true, true);
        CHECK(de.win_mirror_default == 0);
        CHECK(de.win_read_ahead_default == 0);
        CHECK(de.draft_cache_boost == 2.0f);
        CHECK(de.idx_pool_fp16 && de.idx_pool_fp16_tc);
        CHECK(de.vmm_big_pool);
        CHECK(de.demote_reclaim);
        CHECK(de.stage_lend_decode);
        CHECK(de.ple_global_prefetch);
        CHECK(!de.hc_up_fused);
        CHECK(!de.bco_chunk && !de.cuda_gr_planes_mma && !de.cuda_indirect_graph);
        CHECK(defaults_equal(cuda_tier_defaults_early(topo, false, true, false), baseline));
        // Zero leak onto small all_cached models (partial_cache_expected == false).
        CHECK(defaults_equal(cuda_tier_defaults_early(topo, false, false, true), baseline));
    }

    // 2. Rejected Win8G near-misses (ZERO extrapolation!)
    {
        CudaTierContext ctx{};
        ctx.all_cached = false;
        ctx.split = false;

        // sm120-8g-wddm-16g: host_ram_bytes = 16 GiB (< 28 GiB) -> REJECTED
        const CudaHwTopo ram16 = make_win8g_topo(8 * kGiB, 16 * kGiB);
        CHECK(!is_cuda_sm120_8g_wddm_tier(ram16, ctx));
        CHECK(!is_cuda_sm120_8g_wddm_early(ram16, false, true));
        CHECK(std::strcmp(cuda_tier_profile_name(ram16, ctx, true), "baseline") == 0);
        CHECK(defaults_equal(cuda_tier_defaults(ram16, ctx, true), baseline));

        // Exact boundary: 28 GiB - 1 rejected, 28 GiB accepted
        const CudaHwTopo ram_below = make_win8g_topo(8 * kGiB, 28 * kGiB - 1);
        const CudaHwTopo ram_exact = make_win8g_topo(8 * kGiB, 28 * kGiB);
        CHECK(!is_cuda_sm120_8g_wddm_tier(ram_below, ctx));
        CHECK(is_cuda_sm120_8g_wddm_tier(ram_exact, ctx));

        // sm120-8g-tcc: is_wddm = false -> REJECTED
        CudaHwTopo tcc = make_win8g_topo();
        tcc.is_wddm = false;
        CHECK(!is_cuda_sm120_8g_wddm_tier(tcc, ctx));
        CHECK(std::strcmp(cuda_tier_profile_name(tcc, ctx, true), "baseline") == 0);
        CHECK(defaults_equal(cuda_tier_defaults(tcc, ctx, true), baseline));

        // sm120-8g-wddm-split: split = true -> REJECTED
        const CudaHwTopo w8 = make_win8g_topo();
        CudaTierContext ctx_split = ctx;
        ctx_split.split = true;
        CHECK(!is_cuda_sm120_8g_wddm_tier(w8, ctx_split));
        CHECK(!is_cuda_sm120_8g_wddm_early(w8, true, true));
        CHECK(std::strcmp(cuda_tier_profile_name(w8, ctx_split, true), "baseline") == 0);
        CHECK(defaults_equal(cuda_tier_defaults(w8, ctx_split, true), baseline));
        CHECK(defaults_equal(cuda_tier_defaults_early(w8, true, true, true), baseline));

        // sm120-8g-wddm-allcached: all_cached = true -> REJECTED
        CudaTierContext ctx_all = ctx;
        ctx_all.all_cached = true;
        CHECK(!is_cuda_sm120_8g_wddm_tier(w8, ctx_all));
        CHECK(std::strcmp(cuda_tier_profile_name(w8, ctx_all, true), "baseline") == 0);
        CHECK(defaults_equal(cuda_tier_defaults(w8, ctx_all, true), baseline));

        // VRAM outside [7 GiB, 10 GiB] or sm_121 -> REJECTED
        CHECK(!is_cuda_sm120_8g_wddm_tier(make_win8g_topo(6 * kGiB), ctx));
        CHECK(!is_cuda_sm120_8g_wddm_tier(make_win8g_topo(12 * kGiB), ctx));
        CudaHwTopo sm121 = make_win8g_topo();
        sm121.sm_minor = 1;
        CHECK(!is_cuda_sm120_8g_wddm_tier(sm121, ctx));
    }

    // 3. Verified sm120-96g-linux (all_cached, non-split)
    {
        const CudaHwTopo topo = make_linux96g_topo();
        CudaTierContext ctx{};
        ctx.all_cached = true;
        ctx.split = false;
        ctx.ple_direct = true;  // must still stay false on 96G Linux

        CHECK(is_cuda_sm120_96g_linux_tier(topo, ctx));
        CHECK(!is_cuda_sm120_8g_wddm_tier(topo, ctx));
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, true), "sm120-96g-linux") == 0);

        const CudaTierDefaults d = cuda_tier_defaults(topo, ctx, true);
        CHECK(d.bco_chunk);
        CHECK(d.pinned_row_ring_mib == 64);
        CHECK(d.cuda_gr_planes_mma);
        CHECK(d.q8p_wide_tc);
        CHECK(d.cuda_bf16_wide_gemv);
        CHECK(d.cuda_moe_tiled);
        CHECK(d.cuda_indirect_graph);
        CHECK(d.fast_topp);

        // All Win8G fields must remain strictly baseline on 96G Linux.
        CHECK(d.win_mirror_default == -1);
        CHECK(d.win_read_ahead_default == -1);
        CHECK(d.draft_cache_boost == 0.0f);
        CHECK(!d.bell_spin_backoff);
        CHECK(!d.idx_pool_fp16);
        CHECK(!d.idx_pool_fp16_tc);
        CHECK(!d.demote_reclaim);
        CHECK(!d.vmm_big_pool);
        CHECK(!d.stage_rest_coalesce);
        CHECK(!d.nvfp4_swiglu_fuse);
        CHECK(!d.ple_global_prefetch);
        CHECK(!d.qsa_pair_nvfp4);
        CHECK(!d.stage_lend_decode);
        CHECK(!d.q8_tma_bk64);
        CHECK(!d.hc_up_fused);

        // autotune = false -> "off" + baseline
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, false), "off") == 0);
        CHECK(defaults_equal(cuda_tier_defaults(topo, ctx, false), baseline));

        // sm120-96g-linux-partial (all_cached = false) -> REJECTED
        CudaTierContext ctx_part = ctx;
        ctx_part.all_cached = false;
        CHECK(!is_cuda_sm120_96g_linux_tier(topo, ctx_part));
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx_part, true), "baseline") == 0);
        CHECK(defaults_equal(cuda_tier_defaults(topo, ctx_part, true), baseline));

        // sm120-96g-linux-split (split = true) -> REJECTED
        CudaTierContext ctx_split = ctx;
        ctx_split.split = true;
        CHECK(!is_cuda_sm120_96g_linux_tier(topo, ctx_split));
        CHECK(defaults_equal(cuda_tier_defaults(topo, ctx_split, true), baseline));

        // sm120-48g-linux (< 80 GiB) -> REJECTED
        CHECK(!is_cuda_sm120_96g_linux_tier(make_linux96g_topo(48 * kGiB), ctx));

        // Windows 96G -> REJECTED (unmeasured)
        CudaHwTopo win96 = make_linux96g_topo();
        win96.is_windows = true;
        CHECK(!is_cuda_sm120_96g_linux_tier(win96, ctx));
    }

    // 4. sm89-24g-linux -> REJECTED
    {
        const CudaHwTopo topo = make_sm89_24g_linux_topo();
        CudaTierContext ctx{};
        ctx.all_cached = true;
        CHECK(!is_cuda_sm120_8g_wddm_tier(topo, ctx));
        CHECK(!is_cuda_sm120_96g_linux_tier(topo, ctx));
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, true), "baseline") == 0);
        CHECK(defaults_equal(cuda_tier_defaults(topo, ctx, true), baseline));
        CHECK(std::strcmp(cuda_tier_profile_name(topo, ctx, false), "off") == 0);
        CHECK(defaults_equal(cuda_tier_defaults(topo, ctx, false), baseline));
    }
}

void test_active_defaults_roundtrip() {
    const CudaTierDefaults baseline{};
    // Initial snapshot must match exact baseline.
    CHECK(defaults_equal(active_cuda_tier_defaults(), baseline));

    // Round-trip Win8G tier defaults.
    {
        const CudaHwTopo topo = make_win8g_topo();
        CudaTierContext ctx{};
        ctx.ple_direct = true;
        const CudaTierDefaults w8 = cuda_tier_defaults(topo, ctx, true);
        set_active_cuda_tier_defaults(w8);
        CHECK(defaults_equal(active_cuda_tier_defaults(), w8));
    }

    // Round-trip 96G Linux tier defaults.
    {
        const CudaHwTopo topo = make_linux96g_topo();
        CudaTierContext ctx{};
        ctx.all_cached = true;
        const CudaTierDefaults l96 = cuda_tier_defaults(topo, ctx, true);
        set_active_cuda_tier_defaults(l96);
        CHECK(defaults_equal(active_cuda_tier_defaults(), l96));
    }

    // Round-trip arbitrary values (including fractional float and explicit nvfp4_fast = false).
    {
        CudaTierDefaults custom{};
        custom.win_mirror_default = 1;
        custom.win_read_ahead_default = 1;
        custom.draft_cache_boost = 1.75f;
        custom.pinned_row_ring_mib = 32;
        custom.nvfp4_fast = false;
        custom.hc_up_fused = true;
        set_active_cuda_tier_defaults(custom);
        CHECK(defaults_equal(active_cuda_tier_defaults(), custom));
    }

    // Reset restores exact baseline.
    reset_active_cuda_tier_defaults();
    CHECK(defaults_equal(active_cuda_tier_defaults(), baseline));
}

void test_overrides_and_probe_safety() {
    // Test autotune override (-1 = env, 0 = off, 1 = on).
    set_cuda_autotune_override_for_test(0);
    CHECK(!cuda_autotune_enabled());
    set_cuda_autotune_override_for_test(1);
    CHECK(cuda_autotune_enabled());
    set_cuda_autotune_override_for_test(-1);
    if (const char* raw = std::getenv("STRATA_CUDA_AUTOTUNE"); !raw || !*raw) {
        // Phase 4a default OFF when STRATA_CUDA_AUTOTUNE is unset.
        CHECK(!cuda_autotune_enabled());
    }

    // Test topology override and safe fallback to real probe / stub.
    const CudaHwTopo mock = make_win8g_topo();
    set_cuda_hw_topo_override_for_test(&mock);
    const CudaHwTopo& got0 = cuda_hw_topo(0);
    const CudaHwTopo& got1 = cuda_hw_topo(1);
    CHECK(got0.sm_major == 12 && got0.sm_minor == 0 && got0.is_wddm);
    CHECK(got1.device_name == mock.device_name);

    // Clear override and ensure probing (or stubbing on non-CUDA builds) does not throw.
    set_cuda_hw_topo_override_for_test(nullptr);
    const CudaHwTopo& real_topo = cuda_hw_topo(0);
    CHECK(real_topo.sm_major >= 0);

    // Exercise log_cuda_hw_topo() across mock tiers and real/stub hardware (must never throw/crash).
    {
        set_cuda_hw_topo_override_for_test(&mock);
        set_cuda_autotune_override_for_test(1);
        CudaTierContext ctx_w8{};
        ctx_w8.all_cached = false;
        log_cuda_hw_topo(0, ctx_w8);

        const CudaHwTopo mock96 = make_linux96g_topo();
        set_cuda_hw_topo_override_for_test(&mock96);
        CudaTierContext ctx_96{};
        ctx_96.all_cached = true;
        log_cuda_hw_topo(0, ctx_96);

        set_cuda_hw_topo_override_for_test(nullptr);
        set_cuda_autotune_override_for_test(-1);
        log_cuda_hw_topo(0, CudaTierContext{});
    }

    // Exercise cuda_autotune_validate_env() with valid and invalid STRATA_CUDA_AUTOTUNE values.
    {
        ScopedEnv guard("STRATA_CUDA_AUTOTUNE");
        set_test_env("STRATA_CUDA_AUTOTUNE", nullptr);
        cuda_autotune_validate_env();
        set_test_env("STRATA_CUDA_AUTOTUNE", "0");
        cuda_autotune_validate_env();
        set_test_env("STRATA_CUDA_AUTOTUNE", "1");
        cuda_autotune_validate_env();
        set_test_env("STRATA_CUDA_AUTOTUNE", "auto");
        cuda_autotune_validate_env();

        set_test_env("STRATA_CUDA_AUTOTUNE", "bogus_val");
        bool threw = false;
        try {
            cuda_autotune_validate_env();
        } catch (const std::runtime_error& e) {
            threw = std::strstr(e.what(), "STRATA_CUDA_AUTOTUNE") != nullptr;
        }
        CHECK(threw);
    }
}

void test_active_defaults_seqlock_stress() {
    CudaTierContext ctx_w8{};
    ctx_w8.all_cached = false;
    ctx_w8.ple_direct = true;
    const CudaTierDefaults w8 = cuda_tier_defaults(make_win8g_topo(), ctx_w8, true);

    CudaTierContext ctx_96{};
    ctx_96.all_cached = true;
    const CudaTierDefaults l96 = cuda_tier_defaults(make_linux96g_topo(), ctx_96, true);

    set_active_cuda_tier_defaults(w8);

    std::atomic<bool> done{false};
    std::atomic<uint64_t> torn_reads{0};
    std::atomic<uint64_t> total_reads{0};

    constexpr int kWriters = 2;
    constexpr int kReaders = 4;
    constexpr int kWriteIters = 25000;

    std::vector<std::thread> readers;
    readers.reserve(kReaders);
    for (int r = 0; r < kReaders; ++r) {
        readers.emplace_back([&]() {
            uint64_t local_reads = 0;
            while (!done.load(std::memory_order_acquire) || local_reads < 1000) {
                const CudaTierDefaults snap = active_cuda_tier_defaults();
                const bool ok = defaults_equal(snap, w8) || defaults_equal(snap, l96);
                if (!ok || (snap.bell_spin_backoff && snap.bco_chunk)) {
                    torn_reads.fetch_add(1, std::memory_order_relaxed);
                }
                ++local_reads;
            }
            total_reads.fetch_add(local_reads, std::memory_order_relaxed);
        });
    }

    std::vector<std::thread> writers;
    writers.reserve(kWriters);
    for (int w = 0; w < kWriters; ++w) {
        writers.emplace_back([&, w]() {
            for (int i = 0; i < kWriteIters; ++i) {
                set_active_cuda_tier_defaults(((i + w) & 1) == 0 ? w8 : l96);
            }
        });
    }

    for (auto& t : writers) t.join();
    done.store(true, std::memory_order_release);
    for (auto& t : readers) t.join();

    CHECK(torn_reads.load() == 0);
    CHECK(total_reads.load() >= uint64_t(kReaders) * 1000u);

    reset_active_cuda_tier_defaults();
    CHECK(defaults_equal(active_cuda_tier_defaults(), CudaTierDefaults{}));
}

}  // namespace

int main() {
    test_parse_cuda_autotune_env();
    test_parse_optional_bool_str();
    test_tier_whitelist_matrix();
    test_active_defaults_roundtrip();
    test_overrides_and_probe_safety();
    test_active_defaults_seqlock_stress();

    if (g_failures > 0) {
        std::fprintf(stderr, "poly_cuda_hw_topo_test: %d FAILED\n", g_failures);
        return 1;
    }
    std::printf("poly_cuda_hw_topo_test: PASS\n");
    return 0;
}
