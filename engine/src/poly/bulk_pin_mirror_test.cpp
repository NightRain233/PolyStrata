#include "bulk_pin_mirror.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using namespace strata::poly;

namespace {

int g_fail = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void set_env_var(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

struct ScopedEnv {
    std::string name;
    bool had = false;
    std::string old;
    ScopedEnv(const char* n, const char* v) : name(n) {
        if (const char* cur = std::getenv(n)) {
            had = true;
            old = cur;
        }
        set_env_var(n, v);
    }
    ~ScopedEnv() {
        if (had) set_env_var(name.c_str(), old.c_str());
        else set_env_var(name.c_str(), nullptr);
    }
};

void verify_plan_invariants(const BulkPinPlan& plan, size_t cap_bytes, int max_slabs, size_t align,
                            const char* label) {
    expect(plan.total_bytes <= cap_bytes, label);
    expect((int) plan.slabs.size() <= max_slabs, label);

    size_t slab_sum = 0;
    std::vector<std::vector<std::pair<size_t, size_t>>> slab_ranges(plan.slabs.size());
    for (size_t s = 0; s < plan.slabs.size(); ++s) {
        expect(plan.slabs[s].bytes > 0, label);
        expect(plan.slabs[s].bytes % align == 0, label);
        slab_sum += plan.slabs[s].bytes;
    }
    expect(slab_sum == plan.total_bytes, label);

    for (const BulkPinLayerPlan& lp : plan.layers) {
        expect(!lp.experts.empty(), label);
        for (size_t i = 1; i < lp.experts.size(); ++i) {
            expect(lp.experts[i] > lp.experts[i - 1], label);
        }
        expect(lp.gu_slab >= 0 && lp.gu_slab < (int) plan.slabs.size(), label);
        expect(lp.d_slab >= 0 && lp.d_slab < (int) plan.slabs.size(), label);
        expect(lp.gu_off % align == 0, label);
        expect(lp.d_off % align == 0, label);

        const size_t gu_sz = detail::bulk_pin_align_up(lp.experts.size() * lp.gu_step, align);
        const size_t d_sz = detail::bulk_pin_align_up(lp.experts.size() * lp.d_bytes, align);
        expect(lp.gu_off + gu_sz <= plan.slabs[(size_t) lp.gu_slab].bytes, label);
        expect(lp.d_off + d_sz <= plan.slabs[(size_t) lp.d_slab].bytes, label);

        slab_ranges[(size_t) lp.gu_slab].emplace_back(lp.gu_off, lp.gu_off + gu_sz);
        slab_ranges[(size_t) lp.d_slab].emplace_back(lp.d_off, lp.d_off + d_sz);
    }

    for (size_t s = 0; s < slab_ranges.size(); ++s) {
        auto& r = slab_ranges[s];
        std::sort(r.begin(), r.end());
        for (size_t i = 1; i < r.size(); ++i) {
            expect(r[i].first >= r[i - 1].second, label);
        }
    }
}

void test_plan_iq3s_full_cold_plus_lent() {
    // 40 layers x 163 cold experts (~8.2 GiB) + 700 lent experts (~0.9 GiB) under 10 GiB cap.
    constexpr int kLayers = 40;
    constexpr int kColdPerLayer = 163;
    constexpr size_t kGuStep = 890880;   // ~870 KiB (aligned)
    constexpr size_t kDBytes = 450560;   // ~440 KiB (~1.28 MiB/expert -> 6520 * 1.28 MiB ~= 8.15 GiB)
    constexpr size_t kCap = size_t(10) << 30;

    std::vector<BulkPinLayerInput> inputs;
    inputs.reserve(kLayers);
    size_t lent_left = 700;
    for (int il = 0; il < kLayers; ++il) {
        BulkPinLayerInput in{};
        in.il = il;
        in.gu_step = kGuStep;
        in.d_bytes = kDBytes;
        // Cold experts in descending order to verify ascending output sort.
        for (int e = 255; e >= 256 - kColdPerLayer; --e) in.cold_experts.push_back(e);
        const size_t n_lent = std::min<size_t>(lent_left, il < 20 ? 18 : 17);
        for (size_t j = 0; j < n_lent; ++j) in.lent_experts.push_back((int) j);
        lent_left -= n_lent;
        inputs.push_back(std::move(in));
    }

    const BulkPinPlan plan = plan_bulk_pin_mirror(inputs, kCap, 4, 4096);
    verify_plan_invariants(plan, kCap, 4, 4096, "IQ3_S plan invariants");
    expect(plan.n_cold_included == (size_t) (kLayers * kColdPerLayer), "IQ3_S: 100% cold included");
    expect(plan.n_lent_included == 700, "IQ3_S: all 700 lent included");
    expect(plan.layers.size() == kLayers, "IQ3_S: all 40 layers present");
    expect(plan.slabs.size() == 4, "IQ3_S: ~9 GiB packs into 4 slabs");

    size_t min_slab = plan.slabs[0].bytes, max_slab = plan.slabs[0].bytes;
    for (const auto& s : plan.slabs) {
        min_slab = std::min(min_slab, s.bytes);
        max_slab = std::max(max_slab, s.bytes);
    }
    expect(max_slab - min_slab < (size_t(512) << 20), "IQ3_S: slabs reasonably balanced");
}

void test_plan_nvfp4_proportional_cap() {
    // 40 layers x 170 cold experts (~12.5 GiB) under 10 GiB cap -> proportionally capped <= 10 GiB.
    constexpr int kLayers = 40;
    constexpr int kColdPerLayer = 170;
    constexpr size_t kGuStep = 1310720;   // 1.25 MiB
    constexpr size_t kDBytes = 655360;    // 0.625 MiB (total = 1.875 MiB/expert -> 6800 * 1.875 MiB = 12.45 GiB)
    constexpr size_t kCap = size_t(10) << 30;

    std::vector<BulkPinLayerInput> inputs;
    inputs.reserve(kLayers);
    for (int il = 0; il < kLayers; ++il) {
        BulkPinLayerInput in{};
        in.il = il;
        in.gu_step = kGuStep;
        in.d_bytes = kDBytes;
        for (int e = 0; e < kColdPerLayer; ++e) in.cold_experts.push_back(e);
        for (int e = 200; e < 210; ++e) in.lent_experts.push_back(e);
        inputs.push_back(std::move(in));
    }

    const BulkPinPlan plan = plan_bulk_pin_mirror(inputs, kCap, 4, 4096);
    verify_plan_invariants(plan, kCap, 4, 4096, "NVFP4 plan invariants");
    expect(plan.total_bytes <= kCap, "NVFP4: strictly <= 10 GiB cap");
    expect(plan.total_bytes > (kCap * 98) / 100, "NVFP4: high cap utilization");
    expect(plan.n_lent_included == 0, "NVFP4: no lent included when cold exceeds cap");
    expect(plan.layers.size() == kLayers, "NVFP4: all 40 layers receive proportional share");

    size_t min_cnt = plan.layers[0].experts.size();
    size_t max_cnt = plan.layers[0].experts.size();
    for (const auto& lp : plan.layers) {
        min_cnt = std::min(min_cnt, lp.experts.size());
        max_cnt = std::max(max_cnt, lp.experts.size());
    }
    expect(min_cnt >= 130 && max_cnt <= 140, "NVFP4: ~80% per-layer coverage");
    expect(max_cnt - min_cnt <= 1, "NVFP4: balanced per-layer counts");
}

void test_plan_dedup_and_edge_cases() {
    // Deduplicate lent overlapping cold, duplicate cold, and negative sentinel IDs.
    BulkPinLayerInput in{};
    in.il = 3;
    in.gu_step = 4096;
    in.d_bytes = 2048;
    in.cold_experts = {10, 5, 10, -1, 2};
    in.lent_experts = {5, 7, 2, 7, -3, 1};

    const BulkPinPlan plan = plan_bulk_pin_mirror({in}, size_t(1) << 20, 4, 4096);
    verify_plan_invariants(plan, size_t(1) << 20, 4, 4096, "dedup plan invariants");
    expect(plan.n_cold_included == 3, "dedup: 3 unique cold experts");
    expect(plan.n_lent_included == 2, "dedup: 2 unique non-overlapping lent experts");
    expect(plan.layers.size() == 1, "dedup: 1 layer");
    const std::vector<int> expected = {1, 2, 5, 7, 10};
    expect(plan.layers[0].experts == expected, "dedup: experts sorted ascending");

    // Tiny cap where 0 experts fit -> clean empty plan.
    const BulkPinPlan empty = plan_bulk_pin_mirror({in}, 4096, 4, 4096);   // 1 expert needs 4096 + 4096 = 8192B
    expect(empty.total_bytes == 0, "tiny cap: total_bytes == 0");
    expect(empty.slabs.empty(), "tiny cap: slabs empty");
    expect(empty.layers.empty(), "tiny cap: layers empty");
    expect(empty.n_cold_included == 0 && empty.n_lent_included == 0, "tiny cap: zero experts included");

    // Exact 1-expert cap fits 1 expert cleanly.
    const BulkPinPlan one = plan_bulk_pin_mirror({in}, 8192, 4, 4096);
    verify_plan_invariants(one, 8192, 4, 4096, "1-expert cap invariants");
    expect(one.n_cold_included == 1 && one.n_lent_included == 0, "1-expert cap: exactly 1 cold expert");
    expect(one.total_bytes == 8192, "1-expert cap: exact aligned size");
}

void test_coalesce_runs() {
    constexpr int kNExpert = 256;
    constexpr int kColdCount = 163;
    constexpr size_t kStride = 1024;
    std::vector<uint8_t> backing((size_t) kColdCount * kStride, 0);

    // Populate 163 cold experts (IDs 0..162) contiguously in backing.
    std::vector<const uint8_t*> ptrs(kNExpert, nullptr);
    std::vector<int32_t> all_cold;
    all_cold.reserve(kColdCount);
    for (int e = 0; e < kColdCount; ++e) {
        ptrs[(size_t) e] = backing.data() + (size_t) e * kStride;
        all_cold.push_back(e);
    }

    std::vector<BulkPinDmaRun> runs;
    std::vector<int> missing;

    // 1. All 163 cold experts in ascending order -> 1 single run, 0 missing.
    coalesce_bulk_pin_runs(all_cold.data(), (int) all_cold.size(), kStride, ptrs.data(), kNExpert, runs, &missing);
    expect(runs.size() == 1, "coalesce all 163: 1 run");
    expect(runs[0].j0 == 0 && runs[0].count == kColdCount && runs[0].src == backing.data(),
           "coalesce all 163: exact run span and src");
    expect(missing.empty(), "coalesce all 163: no missing");

    // 2a. 1 resident expert skipped from requested list mid-run (e.g. expert 80 promoted to VRAM) -> 2 runs.
    std::vector<int32_t> skip_one;
    for (int e = 0; e < kColdCount; ++e)
        if (e != 80) skip_one.push_back(e);
    coalesce_bulk_pin_runs(skip_one.data(), (int) skip_one.size(), kStride, ptrs.data(), kNExpert, runs, &missing);
    expect(runs.size() == 2, "coalesce skipped resident: 2 runs");
    expect(runs[0].j0 == 0 && runs[0].count == 80 && runs[0].src == backing.data(), "coalesce skipped: run 0");
    expect(runs[1].j0 == 80 && runs[1].count == kColdCount - 81 && runs[1].src == backing.data() + 81 * kStride,
           "coalesce skipped: run 1");
    expect(missing.empty(), "coalesce skipped: no missing");

    // 2b. 1 unpinned (newly evicted resident) expert inserted mid-list -> 2 runs + 1 missing.
    std::vector<int32_t> with_unpinned = all_cold;
    with_unpinned[80] = 200;   // expert 200 is not in bulk_pin_
    coalesce_bulk_pin_runs(with_unpinned.data(), (int) with_unpinned.size(), kStride, ptrs.data(), kNExpert, runs,
                           &missing);
    expect(runs.size() == 2, "coalesce mid unpinned: 2 runs");
    expect(runs[0].j0 == 0 && runs[0].count == 80 && runs[0].src == backing.data(), "coalesce mid unpinned: run 0");
    expect(runs[1].j0 == 81 && runs[1].count == kColdCount - 81 && runs[1].src == backing.data() + 81 * kStride,
           "coalesce mid unpinned: run 1");
    expect(missing.size() == 1 && missing[0] == 80, "coalesce mid unpinned: missing index 80");

    // 3. Mix of pinned, unpinned, non-contiguous, and out-of-range sentinel expert IDs.
    const int32_t mixed[] = {-1, 0, 1, 200, 10, 11, 256, 5, 100000, 12};
    coalesce_bulk_pin_runs(mixed, 10, kStride, ptrs.data(), kNExpert, runs, &missing);
    expect(runs.size() == 4, "coalesce mixed: 4 runs");
    expect(runs[0].j0 == 1 && runs[0].count == 2 && runs[0].src == backing.data() + 0 * kStride, "mixed run 0");
    expect(runs[1].j0 == 4 && runs[1].count == 2 && runs[1].src == backing.data() + 10 * kStride, "mixed run 1");
    expect(runs[2].j0 == 7 && runs[2].count == 1 && runs[2].src == backing.data() + 5 * kStride, "mixed run 2");
    expect(runs[3].j0 == 9 && runs[3].count == 1 && runs[3].src == backing.data() + 12 * kStride, "mixed run 3");
    const std::vector<int> exp_missing = {0, 3, 6, 8};
    expect(missing == exp_missing, "coalesce mixed: exact missing indices incl. OOB sentinels");

    // 4. missing_out == nullptr works safely.
    coalesce_bulk_pin_runs(mixed, 10, kStride, ptrs.data(), kNExpert, runs, nullptr);
    expect(runs.size() == 4, "coalesce nullptr missing_out: 4 runs");

    // 5. BulkPinMirror helper bounds checks.
    BulkPinMirror bm{};
    expect(bm.empty(), "empty mirror reports empty");
    expect(bm.gu(0, 0) == nullptr && bm.d(0, 0) == nullptr && !bm.has(0, 0), "empty mirror lookups return null/false");
    bm.n_layer = 2;
    bm.n_expert = 4;
    bm.slabs.push_back({backing.data(), backing.size(), false, false});
    bm.gu_of.assign(8, nullptr);
    bm.d_of.assign(8, nullptr);
    bm.gu_of[1 * 4 + 2] = backing.data();
    bm.d_of[1 * 4 + 2] = backing.data() + 64;
    expect(!bm.empty(), "populated mirror non-empty");
    expect(bm.has(1, 2) && bm.gu(1, 2) == backing.data() && bm.d(1, 2) == backing.data() + 64, "valid lookup");
    expect(!bm.has(-1, 2) && !bm.has(2, 0) && !bm.has(1, -1) && !bm.has(1, 4), "OOB lookups safe");
    expect(bm.gu_layer(-1) == nullptr && bm.gu_layer(2) == nullptr && bm.gu_layer(1) == bm.gu_of.data() + 4,
           "layer pointer lookup");
}

void test_cap_and_env() {
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    constexpr uint64_t kMiB = uint64_t(1) << 20;

    // 32 GiB Windows: 31% of 32 GiB ~= 9.92 GiB <= 10 GiB.
    const size_t win32 = bulk_pin_mirror_cap_bytes_for(32 * kGiB, 20 * kGiB, false, true, 0);
    expect(win32 <= 10 * kGiB, "Windows 32 GiB cap <= 10 GiB");
    expect(win32 >= 9 * kGiB, "Windows 32 GiB cap >= 9 GiB");

    // 64 GiB Windows: hard-capped at 10240 MiB (10 GiB WDDM cliff guard).
    const size_t win64 = bulk_pin_mirror_cap_bytes_for(64 * kGiB, 48 * kGiB, false, true, 0);
    expect(win64 == 10240 * kMiB, "Windows 64 GiB hard-capped at 10 GiB");

    // 9 GiB Windows: ple_direct=false reserves 6 GiB (headroom=3 GiB), 31% = 2.79 GiB -> 2.79 GiB.
    // 10 GiB Windows with ple_direct=false vs true:
    const size_t win8_5_no_ple = bulk_pin_mirror_cap_bytes_for(uint64_t(8500) * kMiB, 5 * kGiB, false, true, 0);
    const size_t win8_5_ple = bulk_pin_mirror_cap_bytes_for(uint64_t(8500) * kMiB, 5 * kGiB, true, true, 0);
    expect(win8_5_no_ple < win8_5_ple, "Windows ple_direct headroom relaxes reserve from 6 GiB to 4 GiB");

    // Linux 64 GiB total, 30 GiB avail -> min(15 GiB, 32 GiB) = 15 GiB.
    const size_t lin64 = bulk_pin_mirror_cap_bytes_for(64 * kGiB, 30 * kGiB, false, false, 0);
    expect(lin64 == 15 * kGiB, "Linux cap == min(avail/2, total*50/100)");

    // Explicit env override via STRATA_POLY_BULK_PIN_CAP_MIB.
    {
        ScopedEnv e("STRATA_POLY_BULK_PIN_CAP_MIB", "4096");
        expect(bulk_pin_mirror_cap_bytes(32 * kGiB, 20 * kGiB, false) == 4096 * kMiB,
               "STRATA_POLY_BULK_PIN_CAP_MIB=4096 overrides auto cap");
    }
    {
        ScopedEnv e("STRATA_POLY_BULK_PIN_CAP_MIB", "0");
        const size_t auto_cap = bulk_pin_mirror_cap_bytes(32 * kGiB, 20 * kGiB, false);
        expect(auto_cap > 0, "STRATA_POLY_BULK_PIN_CAP_MIB=0 uses auto cap");
    }
    {
        ScopedEnv e("STRATA_POLY_BULK_PIN_CAP_MIB", "-512");
        const size_t auto_cap = bulk_pin_mirror_cap_bytes(32 * kGiB, 20 * kGiB, false);
        expect(auto_cap > 0, "invalid negative cap falls back to auto");
    }

    // Default-OFF env switch STRATA_POLY_BULK_PIN_MIRROR.
    {
        ScopedEnv e("STRATA_POLY_BULK_PIN_MIRROR", nullptr);
        expect(!bulk_pin_mirror_enabled(), "STRATA_POLY_BULK_PIN_MIRROR unset -> false");
    }
    {
        ScopedEnv e("STRATA_POLY_BULK_PIN_MIRROR", "0");
        expect(!bulk_pin_mirror_enabled(), "STRATA_POLY_BULK_PIN_MIRROR=0 -> false");
    }
    {
        ScopedEnv e("STRATA_POLY_BULK_PIN_MIRROR", "10");
        expect(!bulk_pin_mirror_enabled(), "STRATA_POLY_BULK_PIN_MIRROR=10 -> false");
    }
    {
        ScopedEnv e("STRATA_POLY_BULK_PIN_MIRROR", "1");
        expect(bulk_pin_mirror_enabled(), "STRATA_POLY_BULK_PIN_MIRROR=1 -> true");
    }
}

}   // namespace

int main() {
    test_plan_iq3s_full_cold_plus_lent();
    test_plan_nvfp4_proportional_cap();
    test_plan_dedup_and_edge_cases();
    test_coalesce_runs();
    test_cap_and_env();
    if (g_fail != 0) {
        std::fprintf(stderr, "poly_bulk_pin_mirror_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("poly_bulk_pin_mirror_test: ALL PASSED\n");
    return 0;
}
