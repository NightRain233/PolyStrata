#include "bulk_pin_mirror.hpp"
#include "mirror_swap_policy.hpp"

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
        expect(lp.n_cold <= lp.experts.size(), label);
        // [0, n_cold): cold experts strictly ascending; [n_cold, size): lent experts strictly ascending.
        for (size_t i = 1; i < lp.n_cold; ++i) {
            expect(lp.experts[i] > lp.experts[i - 1], label);
        }
        for (size_t i = lp.n_cold + 1; i < lp.experts.size(); ++i) {
            expect(lp.experts[i] > lp.experts[i - 1], label);
        }
        // No duplicates across cold + lent.
        std::vector<int> all_sorted = lp.experts;
        std::sort(all_sorted.begin(), all_sorted.end());
        for (size_t i = 1; i < all_sorted.size(); ++i) {
            expect(all_sorted[i] > all_sorted[i - 1], label);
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
    expect(plan.layers[0].n_cold == 3, "dedup: n_cold == 3");
    const std::vector<int> expected = {2, 5, 10, 1, 7};
    expect(plan.layers[0].experts == expected, "dedup: cold ascending block followed by lent ascending block");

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

void test_cold_lent_non_interleaving_and_ptr_sort() {
    // Interleaved cold (163 experts) and lent (20 experts) across expert IDs 0..255.
    constexpr int kNExpert = 256;
    constexpr size_t kGuStep = 8192;
    constexpr size_t kDBytes = 4096;

    BulkPinLayerInput in{};
    in.il = 0;
    in.gu_step = kGuStep;
    in.d_bytes = kDBytes;
    std::vector<int32_t> cold_ids;
    std::vector<int32_t> lent_ids;
    for (int e = 0; e < kNExpert; ++e) {
        if ((e % 12) == 3 && lent_ids.size() < 20) {
            in.lent_experts.push_back(e);
            lent_ids.push_back(e);
        } else if (cold_ids.size() < 163) {
            in.cold_experts.push_back(e);
            cold_ids.push_back(e);
        }
    }
    expect(cold_ids.size() == 163 && lent_ids.size() == 20, "interleaved setup: 163 cold + 20 lent");

    // Reverse input order to verify separate ascending sorts.
    std::reverse(in.cold_experts.begin(), in.cold_experts.end());
    std::reverse(in.lent_experts.begin(), in.lent_experts.end());

    const BulkPinPlan plan = plan_bulk_pin_mirror({in}, size_t(16) << 20, 4, 4096);
    verify_plan_invariants(plan, size_t(16) << 20, 4, 4096, "non-interleaved cold+lent plan");
    expect(plan.layers.size() == 1 && plan.layers[0].n_cold == 163 && plan.layers[0].experts.size() == 183,
           "non-interleaved: 163 cold followed by 20 lent");

    // Materialize synthetic slab pointers matching build_mirror().
    const BulkPinLayerPlan& lp = plan.layers[0];
    std::vector<std::vector<uint8_t>> slab_mem(plan.slabs.size());
    for (size_t s = 0; s < plan.slabs.size(); ++s) slab_mem[s].resize(plan.slabs[s].bytes, 0);
    std::vector<const uint8_t*> gu_ptrs(kNExpert, nullptr);
    std::vector<const uint8_t*> d_ptrs(kNExpert, nullptr);
    for (size_t pos = 0; pos < lp.experts.size(); ++pos) {
        const size_t e = (size_t) lp.experts[pos];
        gu_ptrs[e] = slab_mem[(size_t) lp.gu_slab].data() + lp.gu_off + pos * lp.gu_step;
        d_ptrs[e] = slab_mem[(size_t) lp.d_slab].data() + lp.d_off + pos * lp.d_bytes;
    }

    // (a) Staging all 163 cold experts (with 20 resident lent experts interleaved in ID space) -> 1 SINGLE RUN!
    std::vector<BulkPinDmaRun> gu_runs, d_runs;
    std::vector<int> missing;
    coalesce_bulk_pin_runs(cold_ids.data(), (int) cold_ids.size(), kGuStep, gu_ptrs.data(), kNExpert, gu_runs,
                           &missing);
    coalesce_bulk_pin_runs(cold_ids.data(), (int) cold_ids.size(), kDBytes, d_ptrs.data(), kNExpert, d_runs, nullptr);
    expect(gu_runs.size() == 1 && gu_runs[0].count == 163 && missing.empty(),
           "non-interleaved cold-only [gu]: collapses to 1 single run");
    expect(d_runs.size() == 1 && d_runs[0].count == 163,
           "non-interleaved cold-only [d]: collapses to 1 single run");

    // (b) Mixed cold + contiguous evicted lent slice (lent[5..15)) + 2 unpinned experts, initially sorted by expert ID.
    std::vector<int32_t> mixed = cold_ids;
    for (size_t i = 5; i < 15; ++i) mixed.push_back(lent_ids[i]);
    // Pick 2 unpinned resident experts (not in cold or lent).
    int unpinned_added = 0;
    for (int e = 0; e < kNExpert && unpinned_added < 2; ++e) {
        if (gu_ptrs[(size_t) e] == nullptr) {
            mixed.push_back(e);
            ++unpinned_added;
        }
    }
    expect(unpinned_added == 2, "found 2 unpinned experts");
    std::sort(mixed.begin(), mixed.end());   // mixed expert-ID order (interleaves cold, lent, and unpinned)

    // Sorting by [gu] pointer puts cold block first (1 run), evicted lent slice second (1 run), unpinned last.
    sort_experts_by_bulk_pin_ptr(mixed.data(), mixed.data() + mixed.size(), gu_ptrs.data(), kNExpert);
    coalesce_bulk_pin_runs(mixed.data(), (int) mixed.size(), kGuStep, gu_ptrs.data(), kNExpert, gu_runs, &missing);
    coalesce_bulk_pin_runs(mixed.data(), (int) mixed.size(), kDBytes, d_ptrs.data(), kNExpert, d_runs, nullptr);
    expect(gu_runs.size() == 2, "ptr-sorted cold + evicted lent slice [gu]: <= 2 runs");
    expect(gu_runs[0].j0 == 0 && gu_runs[0].count == 163, "ptr-sorted [gu] run 0 is all 163 cold experts");
    expect(gu_runs[1].j0 == 163 && gu_runs[1].count == 10, "ptr-sorted [gu] run 1 is all 10 evicted lent experts");
    expect(d_runs.size() == 2 && d_runs[0].count == 163 && d_runs[1].count == 10,
           "ptr-sorted [d] matches [gu] with 2 contiguous runs");
    expect(missing.size() == 2 && missing[0] == 173 && missing[1] == 174,
           "ptr-sorted unpinned experts placed cleanly at tail without splitting pinned runs");

    // (c) All cold + all 20 lent evicted -> ptr sort merges into 1 SINGLE RUN across both blocks!
    std::vector<int32_t> all_both = cold_ids;
    all_both.insert(all_both.end(), lent_ids.begin(), lent_ids.end());
    std::sort(all_both.begin(), all_both.end());
    sort_experts_by_bulk_pin_ptr(all_both.data(), all_both.data() + all_both.size(), gu_ptrs.data(), kNExpert);
    coalesce_bulk_pin_runs(all_both.data(), (int) all_both.size(), kGuStep, gu_ptrs.data(), kNExpert, gu_runs,
                           &missing);
    expect(gu_runs.size() == 1 && gu_runs[0].count == 183 && missing.empty(),
           "ptr-sorted all cold + all lent: merges into 1 single run");
}

void test_cap_and_env() {
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    constexpr uint64_t kMiB = uint64_t(1) << 20;

    // 32 GiB Windows idle (24 GiB avail): min(8704 MiB, 27% of 32 GiB, avail - reserve) == 8704 MiB (8.5 GiB).
    const size_t win32_idle = bulk_pin_mirror_cap_bytes_for(32 * kGiB, 24 * kGiB, false, true, 0);
    expect(win32_idle == 8704 * kMiB, "Windows 32 GiB idle (24 GiB avail) auto cap == 8.5 GiB (8704 MiB)");
    const size_t win32_idle_ple = bulk_pin_mirror_cap_bytes_for(32 * kGiB, 24 * kGiB, true, true, 0);
    expect(win32_idle_ple == 8704 * kMiB, "Windows 32 GiB idle (24 GiB avail, ple_direct) auto cap == 8.5 GiB");

    // 32 GiB Windows busy (10 GiB avail): bounded by avail - (ple_direct ? 4 GiB : 6 GiB).
    const size_t win32_busy_no_ple = bulk_pin_mirror_cap_bytes_for(32 * kGiB, 10 * kGiB, false, true, 0);
    const size_t win32_busy_ple = bulk_pin_mirror_cap_bytes_for(32 * kGiB, 10 * kGiB, true, true, 0);
    expect(win32_busy_no_ple == 4 * kGiB, "Windows 32 GiB busy (10 GiB avail, !ple_direct) == 4 GiB");
    expect(win32_busy_ple == 6 * kGiB, "Windows 32 GiB busy (10 GiB avail, ple_direct) == 6 GiB");

    // 32 GiB Windows starved (3 GiB avail < reserve): cleanly caps to 0.
    const size_t win32_starved = bulk_pin_mirror_cap_bytes_for(32 * kGiB, 3 * kGiB, true, true, 0);
    expect(win32_starved == 0, "Windows 32 GiB starved (3 GiB avail) == 0");

    // 64 GiB Windows: hard-capped at 8704 MiB (8.5 GiB WDDM cliff guard).
    const size_t win64 = bulk_pin_mirror_cap_bytes_for(64 * kGiB, 48 * kGiB, false, true, 0);
    expect(win64 == 8704 * kMiB, "Windows 64 GiB hard-capped at 8.5 GiB");

    // 16 GiB Windows (12 GiB avail): 27% of 16 GiB (~4.32 GiB) < 6 GiB headroom and < 8.5 GiB.
    const size_t win16 = bulk_pin_mirror_cap_bytes_for(16 * kGiB, 12 * kGiB, false, true, 0);
    expect(win16 > 4 * kGiB && win16 < 5 * kGiB, "Windows 16 GiB auto cap == 27% (~4.32 GiB)");

    // 8300 MiB (> 8 GiB) Windows with unknown avail (0): fallback reserve check against total_ram_bytes.
    const size_t win8_3_no_ple = bulk_pin_mirror_cap_bytes_for(uint64_t(8300) * kMiB, 0, false, true, 0);
    const size_t win8_3_ple = bulk_pin_mirror_cap_bytes_for(uint64_t(8300) * kMiB, 0, true, true, 0);
    expect(win8_3_no_ple < win8_3_ple, "Windows fallback reserve relaxes from 6 GiB to 4 GiB when ple_direct");

    // Linux 64 GiB total, 30 GiB avail -> min(15 GiB, 32 GiB) = 15 GiB.
    const size_t lin64 = bulk_pin_mirror_cap_bytes_for(64 * kGiB, 30 * kGiB, false, false, 0);
    expect(lin64 == 15 * kGiB, "Linux cap == min(avail/2, total*50/100)");

    // Explicit env override via STRATA_POLY_BULK_PIN_CAP_MIB remains unrestricted (e.g. 4096 MiB and 10240 MiB).
    {
        ScopedEnv e("STRATA_POLY_BULK_PIN_CAP_MIB", "4096");
        expect(bulk_pin_mirror_cap_mib_env() == 4096, "STRATA_POLY_BULK_PIN_CAP_MIB=4096 parses to 4096");
        expect(bulk_pin_mirror_cap_bytes(32 * kGiB, 24 * kGiB, false) == 4096 * kMiB,
               "STRATA_POLY_BULK_PIN_CAP_MIB=4096 overrides auto cap");
    }
    {
        ScopedEnv e("STRATA_POLY_BULK_PIN_CAP_MIB", "10240");
        expect(bulk_pin_mirror_cap_bytes(32 * kGiB, 24 * kGiB, false) == 10240 * kMiB,
               "STRATA_POLY_BULK_PIN_CAP_MIB=10240 overrides above 8.5 GiB auto cap");
    }
    {
        ScopedEnv e("STRATA_POLY_BULK_PIN_CAP_MIB", "0");
        expect(bulk_pin_mirror_cap_mib_env() == 0, "STRATA_POLY_BULK_PIN_CAP_MIB=0 parses to 0 (auto)");
        const size_t auto_cap = bulk_pin_mirror_cap_bytes(32 * kGiB, 24 * kGiB, false);
        expect(auto_cap > 0, "STRATA_POLY_BULK_PIN_CAP_MIB=0 uses auto cap");
    }
    for (const char* bad : {"-512", " -512", "+512", " 4096", "4096abc", "99999999999999999999999999", ""}) {
        ScopedEnv e("STRATA_POLY_BULK_PIN_CAP_MIB", bad);
        expect(bulk_pin_mirror_cap_mib_env() == 0, "invalid/whitespace/sign/overflow CAP_MIB returns 0");
    }

    // 64 KiB OS page alignment (e.g. ARM64 Linux 64 KiB page kernel) stays aligned across slabs & planes.
    {
        BulkPinLayerInput in{};
        in.il = 0;
        in.gu_step = 12288;
        in.d_bytes = 6144;
        in.cold_experts = {0, 1, 2, 3, 4};
        const BulkPinPlan p64 = plan_bulk_pin_mirror({in}, size_t(1) << 20, 4, 65536);
        verify_plan_invariants(p64, size_t(1) << 20, 4, 65536, "64 KiB page alignment invariants");
        expect(p64.n_cold_included == 5 && p64.total_bytes == 2 * 65536, "64 KiB alignment packs gu + d cleanly");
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

void test_plan_max_slabs_8_and_keep_prefix() {
    constexpr size_t kMiB = size_t(1) << 20;
    constexpr size_t kGiB = size_t(1) << 30;
    constexpr int kLayers = 40;
    constexpr size_t kGuStep = 1310720;   // 1.25 MiB
    constexpr size_t kDBytes = 655360;    // 0.625 MiB (1.875 MiB/expert)

    // 1. 14200 MiB (~13.87 GiB) with max_slabs = 8 packs into 8 balanced ~1.73 GiB slabs (1.5 GiB target unit).
    std::vector<BulkPinLayerInput> inputs14;
    inputs14.reserve(kLayers);
    for (int il = 0; il < kLayers; ++il) {
        BulkPinLayerInput in{};
        in.il = il;
        in.gu_step = kGuStep;
        in.d_bytes = kDBytes;
        for (int e = 0; e < 200; ++e) in.cold_experts.push_back(e);
        inputs14.push_back(std::move(in));
    }
    const size_t cap14 = size_t(14200) * kMiB;
    const BulkPinPlan plan8 = plan_bulk_pin_mirror(inputs14, cap14, 8, 4096);
    verify_plan_invariants(plan8, cap14, 8, 4096, "max_slabs=8 14200 MiB invariants");
    expect(plan8.slabs.size() == 8, "max_slabs=8: 13.87 GiB packs into 8 slabs");
    size_t min_slab = plan8.slabs[0].bytes;
    size_t max_slab = plan8.slabs[0].bytes;
    for (const auto& s : plan8.slabs) {
        min_slab = std::min(min_slab, s.bytes);
        max_slab = std::max(max_slab, s.bytes);
    }
    expect(min_slab > size_t(1400) * kMiB && max_slab < 2 * kGiB,
           "max_slabs=8: each 13.87 GiB slab stays ~1.5-1.9 GiB");
    expect(max_slab - min_slab < size_t(512) * kMiB, "max_slabs=8: slabs reasonably balanced");

    // 2. 8.5 GiB packs into 6 slabs (~1.42 GiB each) with max_slabs = 8 vs 4 slabs (~2.13 GiB) with default max_slabs = 4.
    const size_t cap85 = size_t(8704) * kMiB;
    const BulkPinPlan plan8_85 = plan_bulk_pin_mirror(inputs14, cap85, 8, 4096);
    const BulkPinPlan plan4_85 = plan_bulk_pin_mirror(inputs14, cap85, 4, 4096);
    verify_plan_invariants(plan8_85, cap85, 8, 4096, "max_slabs=8 8.5 GiB invariants");
    verify_plan_invariants(plan4_85, cap85, 4, 4096, "max_slabs=4 8.5 GiB invariants");
    expect(plan8_85.slabs.size() == 6, "max_slabs=8: 8.5 GiB packs into 6 slabs (~1.5 GiB target)");
    expect(plan4_85.slabs.size() == 4, "max_slabs=4: 8.5 GiB retains 4-slab (~2.5 GiB target) packing");

    // 3. plan_bulk_pin_keep_prefix across every prefix of the 8-slab plan (including s=0, s=6/8, full, and s>slabs).
    size_t kept_cold = 999;
    size_t kept_lent = 999;
    size_t used_slabs = 999;
    expect(plan_bulk_pin_keep_prefix(plan8, 0, kept_cold, kept_lent, &used_slabs) == 0 && kept_cold == 0 &&
               kept_lent == 0 && used_slabs == 0,
           "keep_prefix(0): 0 bytes, 0 experts, and 0 used slabs");
    for (size_t s = 1; s <= plan8.slabs.size() + 2; ++s) {
        const size_t eff_s = std::min<size_t>(s, plan8.slabs.size());
        size_t exp_cold = 0;
        size_t exp_lent = 0;
        size_t exp_used_slabs = 0;
        for (const BulkPinLayerPlan& lp : plan8.layers) {
            const bool ok = lp.gu_slab >= 0 && (size_t) lp.gu_slab < eff_s && lp.d_slab >= 0 &&
                            (size_t) lp.d_slab < eff_s;
            expect(bulk_pin_layer_registered(lp, eff_s) == ok, "bulk_pin_layer_registered matches slab bounds");
            if (ok) {
                exp_cold += lp.n_cold;
                exp_lent += lp.experts.size() - lp.n_cold;
                const size_t hi = (size_t) std::max(lp.gu_slab, lp.d_slab) + 1;
                if (hi > exp_used_slabs) exp_used_slabs = hi;
            }
        }
        size_t exp_bytes = 0;
        for (size_t i = 0; i < exp_used_slabs; ++i) exp_bytes += plan8.slabs[i].bytes;
        const size_t got_bytes = plan_bulk_pin_keep_prefix(plan8, s, kept_cold, kept_lent, &used_slabs);
        expect(got_bytes == exp_bytes && kept_cold == exp_cold && kept_lent == exp_lent && used_slabs == exp_used_slabs,
               "keep_prefix: exact kept bytes, used_slabs, and cold/lent counts");
    }
    const size_t kept6_bytes = plan_bulk_pin_keep_prefix(plan8, 6, kept_cold, kept_lent, &used_slabs);
    expect(kept6_bytes > 9 * kGiB && kept6_bytes < 11 * kGiB && used_slabs == 6,
           "keep_prefix(6/8): retains ~10.4 GiB across 6 used slabs");
    expect(kept_cold * 100 >= plan8.n_cold_included * 68, "keep_prefix(6/8): retains ~70-75% of experts");

    // 4. Explicit straddling layers where gu_slab == s - 1 and d_slab == s are cleanly excluded.
    BulkPinPlan straddle{};
    straddle.slabs = {{1 * kMiB}, {2 * kMiB}, {4 * kMiB}};
    straddle.total_bytes = 7 * kMiB;
    auto make_layer = [](int il, size_t n_cold, size_t n_lent, int gu_slab, int d_slab) {
        BulkPinLayerPlan lp{};
        lp.il = il;
        lp.gu_step = 4096;
        lp.d_bytes = 4096;
        lp.n_cold = n_cold;
        for (size_t i = 0; i < n_cold + n_lent; ++i) lp.experts.push_back((int) i);
        lp.gu_slab = gu_slab;
        lp.d_slab = d_slab;
        return lp;
    };
    straddle.layers.push_back(make_layer(0, 5, 2, 0, 0));    // fully in slab 0
    straddle.layers.push_back(make_layer(1, 6, 1, 0, 1));    // straddles slab 0 -> 1
    straddle.layers.push_back(make_layer(2, 4, 3, 1, 1));    // fully in slab 1
    straddle.layers.push_back(make_layer(3, 7, 0, 1, 2));    // straddles slab 1 -> 2
    straddle.n_cold_included = 22;
    straddle.n_lent_included = 6;

    expect(bulk_pin_layer_registered(straddle.layers[0], 1), "straddle s=1: layer 0 registered");
    expect(!bulk_pin_layer_registered(straddle.layers[1], 1), "straddle s=1: gu=0/d=1 excluded");
    expect(!bulk_pin_layer_registered(straddle.layers[2], 1), "straddle s=1: layer 2 excluded");
    expect(plan_bulk_pin_keep_prefix(straddle, 1, kept_cold, kept_lent) == 1 * kMiB && kept_cold == 5 && kept_lent == 2,
           "straddle s=1: keeps only slab 0 and layer 0 (excludes gu=0/d=1 straddler)");

    expect(bulk_pin_layer_registered(straddle.layers[1], 2), "straddle s=2: gu=0/d=1 included");
    expect(bulk_pin_layer_registered(straddle.layers[2], 2), "straddle s=2: layer 2 included");
    expect(!bulk_pin_layer_registered(straddle.layers[3], 2), "straddle s=2: gu=1/d=2 excluded");
    expect(plan_bulk_pin_keep_prefix(straddle, 2, kept_cold, kept_lent) == 3 * kMiB && kept_cold == 15 &&
               kept_lent == 6,
           "straddle s=2: keeps slabs 0..1 and layers 0..2 (excludes gu=1/d=2 straddler)");

    expect(plan_bulk_pin_keep_prefix(straddle, 3, kept_cold, kept_lent) == 7 * kMiB && kept_cold == 22 &&
               kept_lent == 6,
           "straddle s=3: keeps all slabs and all layers");

    BulkPinLayerPlan invalid_neg = make_layer(9, 1, 0, -1, 0);
    expect(!bulk_pin_layer_registered(invalid_neg, 3), "negative gu_slab rejected");
    invalid_neg.gu_slab = 0;
    invalid_neg.d_slab = -1;
    expect(!bulk_pin_layer_registered(invalid_neg, 3), "negative d_slab rejected");

    // 5. 0-surviving-layers guard: 1 large layer whose [gu] lands on slab 0 and [d] lands on slab 1.
    BulkPinLayerInput single{};
    single.il = 0;
    single.gu_step = 20 * kMiB;
    single.d_bytes = 10 * kMiB;
    for (int e = 0; e < 100; ++e) single.cold_experts.push_back(e);   // gu=2000 MiB, d=1000 MiB -> 2 slabs at 1.5 GiB unit
    const BulkPinPlan single_plan = plan_bulk_pin_mirror({single}, 4 * kGiB, 8, 4096);
    verify_plan_invariants(single_plan, 4 * kGiB, 8, 4096, "single-layer straddle invariants");
    expect(single_plan.slabs.size() == 2 && single_plan.layers.size() == 1 && single_plan.layers[0].gu_slab == 0 &&
               single_plan.layers[0].d_slab == 1,
           "single-layer straddle: gu on slab 0, d on slab 1");
    expect(plan_bulk_pin_keep_prefix(single_plan, 1, kept_cold, kept_lent, &used_slabs) == 0 && kept_cold == 0 &&
               kept_lent == 0 && used_slabs == 0,
           "single-layer straddle s=1: 0 surviving layers returns 0 bytes, 0 experts, 0 used slabs");
    expect(plan_bulk_pin_keep_prefix(single_plan, 2, kept_cold, kept_lent, &used_slabs) == single_plan.total_bytes &&
               kept_cold == 100 && kept_lent == 0 && used_slabs == 2,
           "single-layer straddle s=2: full plan survives across 2 slabs");

    // 6. Unused trailing slab trimming when excluding a straddling layer leaves the last registered slab idle.
    {
        // Synthetic case: slab 0 holds layer 0, slab 1 holds only layer 1's [gu] (its [d] is on slab 2).
        BulkPinPlan trailing{};
        trailing.slabs = {{1 * kMiB}, {2 * kMiB}, {4 * kMiB}};
        trailing.total_bytes = 7 * kMiB;
        trailing.layers.push_back(make_layer(0, 8, 2, 0, 0));
        trailing.layers.push_back(make_layer(1, 9, 1, 1, 2));
        trailing.n_cold_included = 17;
        trailing.n_lent_included = 3;

        const size_t bytes_s2 = plan_bulk_pin_keep_prefix(trailing, 2, kept_cold, kept_lent, &used_slabs);
        expect(used_slabs == 1 && bytes_s2 == 1 * kMiB && kept_cold == 8 && kept_lent == 2,
               "trailing idle slab trimmed: s=2 drops unused slab 1 and keeps only slab 0 (1 MiB)");
        const size_t bytes_s3 = plan_bulk_pin_keep_prefix(trailing, 3, kept_cold, kept_lent, &used_slabs);
        expect(used_slabs == 3 && bytes_s3 == 7 * kMiB && kept_cold == 17 && kept_lent == 3,
               "trailing idle slab s=3: full plan uses all 3 slabs");
    }
    {
        // Real planner case: layer 0 fits wholly in slab 0 (1400 MiB); layer 1 straddles slab 1 (2000 MiB) -> slab 2 (1000 MiB).
        BulkPinLayerInput l0{};
        l0.il = 0;
        l0.gu_step = 7 * kMiB;
        l0.d_bytes = 7 * kMiB;
        for (int e = 0; e < 100; ++e) l0.cold_experts.push_back(e);   // 700 + 700 = 1400 MiB
        BulkPinLayerInput l1{};
        l1.il = 1;
        l1.gu_step = 20 * kMiB;
        l1.d_bytes = 10 * kMiB;
        for (int e = 0; e < 100; ++e) l1.cold_experts.push_back(e);   // 2000 + 1000 = 3000 MiB

        const BulkPinPlan tp = plan_bulk_pin_mirror({l0, l1}, 6 * kGiB, 8, 4096);
        verify_plan_invariants(tp, 6 * kGiB, 8, 4096, "real-planner trailing idle slab invariants");
        expect(tp.slabs.size() == 3 && tp.layers.size() == 2, "real-planner trailing: 3 slabs, 2 layers");
        expect(tp.layers[0].gu_slab == 0 && tp.layers[0].d_slab == 0, "real-planner trailing: layer 0 in slab 0");
        expect(tp.layers[1].gu_slab == 1 && tp.layers[1].d_slab == 2,
               "real-planner trailing: layer 1 straddles slab 1 -> 2");
        const size_t got_b = plan_bulk_pin_keep_prefix(tp, 2, kept_cold, kept_lent, &used_slabs);
        expect(used_slabs == 1 && got_b == tp.slabs[0].bytes && kept_cold == 100 && kept_lent == 0,
               "real-planner trailing s=2: excludes straddling layer 1 and trims unused slab 1");
    }
}

void test_cap_floor_and_partial_ws_reserve() {
    constexpr uint64_t kMiB = uint64_t(1) << 20;
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    constexpr uint64_t kWin31_3G = uint64_t(32051) * kMiB;   // 31.3 GiB Windows host
    constexpr uint64_t kAvail16_3G = uint64_t(16691) * kMiB; // ~16.3 GiB free after fill_expert_cache()
    constexpr uint64_t kOutsideIQ3S = uint64_t(8397) * kMiB; // ~8.2 GiB outside VRAM
    constexpr uint64_t kOutsideNVFP4 = uint64_t(14131) * kMiB; // ~13.8 GiB outside VRAM
    const uint64_t pct27_31_3 = (kWin31_3G / 100) * 27 + ((kWin31_3G % 100) * 27) / 100;

    // 1. Default trailing args (0, 0) stay byte-identical to prior behavior.
    expect(bulk_pin_mirror_cap_bytes_for(32 * kGiB, 24 * kGiB, false, true, 0, 0, 0) == 8704 * kMiB,
           "floor=0 outside=0 matches baseline Windows 32 GiB idle");
    expect(bulk_pin_mirror_cap_bytes_for(32 * kGiB, 10 * kGiB, false, true, 0, 0, 0) == 4 * kGiB,
           "floor=0 outside=0 matches baseline Windows 32 GiB busy");

    // 2. 31.3 GiB Win + IQ3_S (outside 8.2 GiB <= 8.45 GiB cap): full 27% cap -> 100% cold experts pinned.
    // At floor=3.0 GiB: reserve=6.5 GiB, avail_headroom=16.3-6.5=9.8 GiB -> cap = pct27 (~8.45 GiB) >= 8.2 GiB.
    const size_t iq3s_f3 = bulk_pin_mirror_cap_bytes_for(kWin31_3G, kAvail16_3G, false, true, 0, 3 * kGiB, kOutsideIQ3S);
    expect(iq3s_f3 == (size_t) pct27_31_3 && iq3s_f3 >= kOutsideIQ3S,
           "31.3 GiB Win + IQ3_S @3G floor: full ~8.45 GiB cap pins 100% cold experts without partial deduction");
    // At soft_floor=3.5 GiB: reserve=6.5 GiB, avail_headroom=16.3-6.5=9.8 GiB -> still full ~8.45 GiB cap.
    const size_t iq3s_f35 =
        bulk_pin_mirror_cap_bytes_for(kWin31_3G, kAvail16_3G, false, true, 0, uint64_t(3584) * kMiB, kOutsideIQ3S);
    expect(iq3s_f35 == (size_t) pct27_31_3 && iq3s_f35 >= kOutsideIQ3S,
           "31.3 GiB Win + IQ3_S @3.5G soft floor: still full ~8.45 GiB cap");

    // 3. 31.3 GiB Win + NVFP4 (outside 13.8 GiB > cap): partial pin deducts +2.0 GiB unpinned-WS reserve.
    // @3.0 GiB floor: reserve=6.5 GiB, partial_reserve=8.5 GiB -> 16.3 - 8.5 = 7.8 GiB (7987 MiB).
    const size_t nvfp4_f3 =
        bulk_pin_mirror_cap_bytes_for(kWin31_3G, kAvail16_3G, false, true, 0, 3 * kGiB, kOutsideNVFP4);
    expect(nvfp4_f3 == (size_t) (kAvail16_3G - (uint64_t(8704) * kMiB)),
           "31.3 GiB Win + NVFP4 @3G floor: partial cap == avail - (3.0 + 3.5 + 2.0) GiB (~7.8 GiB)");

    // @7.5 GiB (7680 MiB) floor (decoupled high-floor reserve: full=8.5 GiB, partial=9.5 GiB, zero double-taxation):
    // - At avail=16.3 GiB: 16.3 - 9.5 = 6.8 GiB (6963 MiB).
    const size_t nvfp4_f75 =
        bulk_pin_mirror_cap_bytes_for(kWin31_3G, kAvail16_3G, false, true, 0, uint64_t(7680) * kMiB, kOutsideNVFP4);
    expect(nvfp4_f75 == (size_t) (kAvail16_3G - (uint64_t(9728) * kMiB)),
           "31.3 GiB Win + NVFP4 @7.5G floor: partial cap == avail - (7.5 + 2.0) GiB (~6.8 GiB)");
    // - At avail=18.5 GiB: avail - 9.5 = 9.0 GiB >= pct27 (~8.45 GiB on 31.3 GiB, 8.50 GiB cap on 32 GiB).
    const size_t nvfp4_f75_185_313 =
        bulk_pin_mirror_cap_bytes_for(kWin31_3G, uint64_t(18944) * kMiB, false, true, 0, uint64_t(7680) * kMiB,
                                      kOutsideNVFP4);
    expect(nvfp4_f75_185_313 == (size_t) pct27_31_3,
           "31.3 GiB Win + NVFP4 @7.5G floor, avail=18.5G: reaches full pct27 (~8.45 GiB)");
    const size_t nvfp4_f75_185_32 =
        bulk_pin_mirror_cap_bytes_for(32 * kGiB, uint64_t(18944) * kMiB, false, true, 0, uint64_t(7680) * kMiB,
                                      kOutsideNVFP4);
    expect(nvfp4_f75_185_32 == uint64_t(8704) * kMiB,
           "32 GiB Win + NVFP4 @7.5G floor, avail=18.5G: reaches full 8.50 GiB WDDM cap");
    // - Full-fit (outside <= cap) @7.5G floor uses full reserve = floor + 1.0 GiB = 8.5 GiB:
    //   at avail=15.0 GiB and outside=6.0 GiB -> 15.0 - 8.5 = 6.5 GiB (>= 6.0 GiB, no partial penalty).
    const size_t full_f75_15 =
        bulk_pin_mirror_cap_bytes_for(32 * kGiB, 15 * kGiB, false, true, 0, uint64_t(7680) * kMiB, 6 * kGiB);
    expect(full_f75_15 == uint64_t(6656) * kMiB,
           "32 GiB Win full-fit @7.5G floor, avail=15G: cap == avail - (7.5 + 1.0) = 6.5 GiB");

    // 3b. Byte-identical low-floor (<= 3.0 GiB) preservation, 3.5 GiB transition, and monotonicity across 5.5/7.5/8.5 GiB.
    {
        const uint64_t avail16 = 16 * kGiB;
        // floor = 0 / 2.5G / 3.0G stay strictly byte-identical to baseline (full: 6.0 / 6.0 / 6.5 GiB; partial: 8.0 / 8.0 / 8.5 GiB).
        expect(bulk_pin_mirror_cap_bytes_for(32 * kGiB, avail16, false, true, 0, 0, 0) == 8704 * kMiB,
               "floor=0 full reserve=6.0G -> 16-6=10G clamped to 8.5G");
        expect(bulk_pin_mirror_cap_bytes_for(32 * kGiB, avail16, false, true, 0, 0, kOutsideNVFP4) == 8 * kGiB,
               "floor=0 partial reserve=8.0G -> 16-8=8.0G");
        expect(bulk_pin_mirror_cap_bytes_for(32 * kGiB, avail16, false, true, 0, uint64_t(2560) * kMiB, kOutsideNVFP4) ==
                   8 * kGiB,
               "floor=2.5G partial reserve=8.0G -> 16-8=8.0G");
        expect(bulk_pin_mirror_cap_bytes_for(32 * kGiB, avail16, false, true, 0, 3 * kGiB, kOutsideNVFP4) ==
                   uint64_t(7680) * kMiB,
               "floor=3.0G partial reserve=8.5G -> 16-8.5=7.5G");
        // At floor=3.5G, low_floor_reserve caps at 3.0 + 3.5 = 6.5G, high_floor_reserve = 4.5G -> still 6.5G full / 8.5G partial.
        expect(bulk_pin_mirror_cap_bytes_for(32 * kGiB, avail16, false, true, 0, uint64_t(3584) * kMiB, kOutsideNVFP4) ==
                   uint64_t(7680) * kMiB,
               "floor=3.5G smooth transition keeps partial reserve=8.5G -> 7.5G");
        // At floor=5.5G: full reserve = max(6.5, 5.5+1.0) = 6.5G; partial reserve = max(8.5, 5.5+2.0) = 8.5G.
        const size_t cap_p_f55 =
            bulk_pin_mirror_cap_bytes_for(32 * kGiB, avail16, false, true, 0, uint64_t(5632) * kMiB, kOutsideNVFP4);
        expect(cap_p_f55 == uint64_t(7680) * kMiB, "floor=5.5G partial reserve=8.5G (no double-taxation)");
        const size_t cap_p_f75 =
            bulk_pin_mirror_cap_bytes_for(32 * kGiB, avail16, false, true, 0, uint64_t(7680) * kMiB, kOutsideNVFP4);
        expect(cap_p_f75 == uint64_t(6656) * kMiB, "floor=7.5G partial reserve=9.5G -> 6.5G");
        const size_t cap_p_f85 =
            bulk_pin_mirror_cap_bytes_for(32 * kGiB, avail16, false, true, 0, uint64_t(8704) * kMiB, kOutsideNVFP4);
        expect(cap_p_f85 == uint64_t(5632) * kMiB, "floor=8.5G partial reserve=10.5G -> 5.5G");
        expect(cap_p_f55 >= cap_p_f75 && cap_p_f75 >= cap_p_f85, "high-floor partial caps are monotonically non-increasing");

        // Full-fit (outside=0) monotonicity across floor = 0, 2.5G, 3.0G, 3.5G, 5.5G, 7.5G, 8.5G, 12G at avail=12G.
        const uint64_t floors[] = {
            0, uint64_t(2560) * kMiB, 3 * kGiB, uint64_t(3584) * kMiB, uint64_t(5632) * kMiB,
            uint64_t(7680) * kMiB, uint64_t(8704) * kMiB, 12 * kGiB,
        };
        size_t prev_full = std::numeric_limits<size_t>::max();
        size_t prev_part = std::numeric_limits<size_t>::max();
        for (uint64_t fl : floors) {
            const size_t cf = bulk_pin_mirror_cap_bytes_for(32 * kGiB, 12 * kGiB, false, true, 0, fl, 0);
            const size_t cp = bulk_pin_mirror_cap_bytes_for(32 * kGiB, 12 * kGiB, false, true, 0, fl, kOutsideNVFP4);
            expect(cf <= prev_full && cp <= prev_part && cp <= cf,
                   "full & partial caps stay monotonic across floor sweep and partial <= full");
            prev_full = cf;
            prev_part = cp;
        }
        // Check exact full-fit reserve values at avail=12G for floor=5.5G (6.5G -> 5.5G), 7.5G (8.5G -> 3.5G), 8.5G (9.5G -> 2.5G).
        expect(bulk_pin_mirror_cap_bytes_for(32 * kGiB, 12 * kGiB, false, true, 0, uint64_t(5632) * kMiB, 0) ==
                   uint64_t(5632) * kMiB,
               "avail=12G floor=5.5G full cap == 5.5G");
        expect(bulk_pin_mirror_cap_bytes_for(32 * kGiB, 12 * kGiB, false, true, 0, uint64_t(7680) * kMiB, 0) ==
                   uint64_t(3584) * kMiB,
               "avail=12G floor=7.5G full cap == 3.5G");
        expect(bulk_pin_mirror_cap_bytes_for(32 * kGiB, 12 * kGiB, false, true, 0, uint64_t(8704) * kMiB, 0) ==
                   uint64_t(2560) * kMiB,
               "avail=12G floor=8.5G full cap == 2.5G");
        // ple_direct=true + win_tiered_cold_cache=true at high floor=7.5G also avoids double-taxation (full=8.5G, partial=9.5G).
        expect(bulk_pin_mirror_cap_bytes_for(32 * kGiB, 15 * kGiB, true, true, 0, uint64_t(7680) * kMiB, 6 * kGiB, true) ==
                   uint64_t(6656) * kMiB,
               "tiered ple_direct @7.5G floor full cap == 15 - 8.5 = 6.5G");
        expect(bulk_pin_mirror_cap_bytes_for(32 * kGiB, 15 * kGiB, true, true, 0, uint64_t(7680) * kMiB, kOutsideNVFP4, true) ==
                   uint64_t(5632) * kMiB,
               "tiered ple_direct @7.5G floor partial cap == 15 - 9.5 = 5.5G");
    }

    // 4. 16 GiB Win + NVFP4 (avail=9.0 GiB, floor=3.0 GiB, outside=13.8 GiB): 9.0 - 8.5 = 0.5 GiB (safe, zero OOM).
    const size_t win16_nvfp4 =
        bulk_pin_mirror_cap_bytes_for(16 * kGiB, 9 * kGiB, false, true, 0, 3 * kGiB, kOutsideNVFP4);
    expect(win16_nvfp4 == uint64_t(512) * kMiB,
           "16 GiB Win + NVFP4 (avail=9G, floor=3G): partial cap safely bounded to 0.5 GiB");

    // 5. Starvation & saturation: avail below reserve or huge floor never underflows or wraps.
    expect(bulk_pin_mirror_cap_bytes_for(kWin31_3G, 8 * kGiB, false, true, 0, 3 * kGiB, kOutsideNVFP4) == 0,
           "partial reserve exceeding avail clamps cleanly to 0");
    expect(bulk_pin_mirror_cap_bytes_for(kWin31_3G, kAvail16_3G, false, true, 0, UINT64_MAX, kOutsideNVFP4) == 0,
           "UINT64_MAX host_min_free_bytes saturates cleanly to 0");
    expect(bulk_pin_mirror_cap_bytes_for(kWin31_3G, kAvail16_3G, false, true, 0, UINT64_MAX - kGiB, kOutsideIQ3S) == 0,
           "near-UINT64_MAX host_min_free_bytes saturates cleanly to 0");
    expect(bulk_pin_mirror_cap_bytes_for(kWin31_3G, kAvail16_3G, false, true, 0, UINT64_MAX - (uint64_t(512) * kMiB),
                                         kOutsideNVFP4) == 0,
           "near-UINT64_MAX partial reserve saturates cleanly to 0");
    expect(bulk_pin_mirror_cap_bytes_for(kWin31_3G, 0, false, true, 0, UINT64_MAX, kOutsideNVFP4) == 0,
           "avail=0 UINT64_MAX host_min_free_bytes saturates cleanly to 0");

    // 6. avail_ram_bytes == 0 fallback applies floor + partial reserve against total_ram_bytes (> 8 GiB).
    const size_t fallback_nvfp4 =
        bulk_pin_mirror_cap_bytes_for(12 * kGiB, 0, false, true, 0, 3 * kGiB, kOutsideNVFP4);
    // pct27(12 GiB) ~= 3.24 GiB, reserve = 6.5 GiB, partial_reserve = 8.5 GiB, 12 - 8.5 = 3.5 GiB -> min(3.24, 3.5).
    const uint64_t pct27_12 = (12 * kGiB / 100) * 27 + ((12 * kGiB % 100) * 27) / 100;
    expect(fallback_nvfp4 == (size_t) pct27_12, "avail=0 fallback respects pct27 when total - partial_reserve > pct27");
    const size_t fallback_tight =
        bulk_pin_mirror_cap_bytes_for(10 * kGiB, 0, false, true, 0, 3 * kGiB, kOutsideNVFP4);
    // 10 - 8.5 = 1.5 GiB < pct27(10 GiB) (~2.7 GiB).
    expect(fallback_tight == uint64_t(1536) * kMiB, "avail=0 fallback applies partial_reserve against total_ram_bytes");

    // 6b. avail == 0 monotonicity across the 8.0 GiB boundary whenever host_min_free_bytes > 0.
    const size_t fb_80_no_part = bulk_pin_mirror_cap_bytes_for(8 * kGiB, 0, false, true, 0, 3 * kGiB, 0);
    const size_t fb_81_no_part =
        bulk_pin_mirror_cap_bytes_for(uint64_t(8294) * kMiB, 0, false, true, 0, 3 * kGiB, 0);
    // 8.0 GiB - 6.5 GiB = 1.5 GiB <= 8.1 GiB - 6.5 GiB (~1.6 GiB): strictly monotonic across 8.0 GiB!
    expect(fb_80_no_part == uint64_t(1536) * kMiB && fb_80_no_part <= fb_81_no_part,
           "avail=0 with floor > 0 is monotonic across 8.0 GiB boundary (no cliff)");
    const size_t fb_80_part = bulk_pin_mirror_cap_bytes_for(8 * kGiB, 0, false, true, 0, 3 * kGiB, kOutsideNVFP4);
    const size_t fb_81_part =
        bulk_pin_mirror_cap_bytes_for(uint64_t(8294) * kMiB, 0, false, true, 0, 3 * kGiB, kOutsideNVFP4);
    expect(fb_80_part == 0 && fb_81_part == 0,
           "avail=0 partial pin with floor=3G at <= 8.1 GiB safely clamps to 0");
    // Legacy avail == 0 && floor == 0 at 8.0 GiB keeps the > 8 GiB guard unchanged.
    const uint64_t pct27_8 = (8 * kGiB / 100) * 27 + ((8 * kGiB % 100) * 27) / 100;
    expect(bulk_pin_mirror_cap_bytes_for(8 * kGiB, 0, false, true, 0, 0, 0) == (size_t) pct27_8,
           "legacy avail=0 floor=0 at 8.0 GiB preserves > 8 GiB guard");

    // 7. Linux stays completely untouched regardless of host_min_free_bytes and outside_bytes.
    const size_t lin_unchanged =
        bulk_pin_mirror_cap_bytes_for(64 * kGiB, 30 * kGiB, false, false, 0, uint64_t(7680) * kMiB, kOutsideNVFP4);
    expect(lin_unchanged == 15 * kGiB, "Linux cap ignores Windows floor/partial reserves (remains min(avail/2, total/2))");

    // 8. Explicit STRATA_POLY_BULK_PIN_CAP_MIB still overrides floor/outside arguments.
    {
        ScopedEnv e("STRATA_POLY_BULK_PIN_CAP_MIB", "6144");
        expect(bulk_pin_mirror_cap_bytes(kWin31_3G, kAvail16_3G, false, uint64_t(7680) * kMiB, kOutsideNVFP4) ==
                   6144 * kMiB,
               "STRATA_POLY_BULK_PIN_CAP_MIB overrides floor-aware auto cap");
    }
}

void test_hot_rank_cold_experts_and_plan_truncation() {
    // 1. Precedence: recent > (prior + use) > ascending expert ID.
    {
        constexpr int kLayer = 1;
        constexpr int kNExpert = 8;
        std::vector<float> recent(2 * kNExpert, 0.0f);
        std::vector<int64_t> prior(2 * kNExpert, 0);
        std::vector<int64_t> use(2 * kNExpert, 0);
        const size_t base = (size_t) kLayer * (size_t) kNExpert;

        // Expert 5: highest recent (3.5), low prior+use -> #1
        recent[base + 5] = 3.5f;
        prior[base + 5] = 1;
        // Expert 2: recent 2.0, prior+use = 50 -> #2
        recent[base + 2] = 2.0f;
        prior[base + 2] = 30;
        use[base + 2] = 20;
        // Expert 7: recent 2.0, prior+use = 40 -> #3
        recent[base + 7] = 2.0f;
        prior[base + 7] = 40;
        // Expert 6: recent 0.0, prior+use = 100 -> #4 (beats expert 4 with 100? No, tie-break 4 < 6!)
        prior[base + 6] = 60;
        use[base + 6] = 40;
        // Expert 4: recent 0.0, prior+use = 100 -> #4 before expert 6 (ascending ID tie-break)
        prior[base + 4] = 90;
        use[base + 4] = 10;
        // Experts 0, 1, 3: all (0.0f, 0) -> ascending ID tie-break: 0, 1, 3
        std::vector<int> cold = {7, 3, 6, 1, 5, 4, 0, 2};
        sort_bulk_pin_cold_experts_by_hotness(cold, kLayer, kNExpert, recent, prior, use);
        const std::vector<int> expected = {5, 2, 7, 4, 6, 0, 1, 3};
        expect(cold == expected, "hot_rank: recent > prior+use > ascending expert ID tie-break");
    }

    // 2. Empty / short vectors, NaN recent, overflow-saturating prior+use, and invalid layer/n_expert guards.
    {
        std::vector<int> cold = {9, 2, 5, 0, 7};
        sort_bulk_pin_cold_experts_by_hotness(cold, 0, 16, {}, {}, {});
        expect((cold == std::vector<int>{0, 2, 5, 7, 9}), "hot_rank: empty vectors fall back to ascending ID");

        // Short vectors: only indices 0..3 present; indices >= 4 treated as (0.0f, 0).
        std::vector<float> short_recent = {0.0f, 0.0f, 1.5f};
        std::vector<int64_t> short_prior = {0, 0, 0, 0, 0, 50};
        std::vector<int64_t> short_use = {};
        cold = {9, 5, 2, 0, 7};
        sort_bulk_pin_cold_experts_by_hotness(cold, 0, 16, short_recent, short_prior, short_use);
        expect((cold == std::vector<int>{2, 5, 0, 7, 9}), "hot_rank: short vectors safely treat OOB as 0");

        // Invalid il < 0 or n_expert <= 0: never indexes vectors, sorts deterministically ascending.
        cold = {4, 1, 3, 2};
        sort_bulk_pin_cold_experts_by_hotness(cold, -1, 8, {99.f}, {99}, {99});
        expect((cold == std::vector<int>{1, 2, 3, 4}), "hot_rank: il < 0 safely falls back to ascending ID");
        cold = {4, 1, 3, 2};
        sort_bulk_pin_cold_experts_by_hotness(cold, 0, 0, {99.f}, {99}, {99});
        expect((cold == std::vector<int>{1, 2, 3, 4}), "hot_rank: n_expert <= 0 safely falls back to ascending ID");

        // NaN recent treated as 0.0f and int64 overflow saturates cleanly.
        std::vector<float> nan_recent = {std::numeric_limits<float>::quiet_NaN(), 1.0f, 0.0f};
        std::vector<int64_t> big_prior = {std::numeric_limits<int64_t>::max() - 5, 0, 10};
        std::vector<int64_t> big_use = {100, 0, 0};
        cold = {2, 0, 1};
        sort_bulk_pin_cold_experts_by_hotness(cold, 0, 3, nan_recent, big_prior, big_use);
        expect((cold == std::vector<int>{1, 0, 2}), "hot_rank: NaN recent treated as 0.0f and int64 prior+use saturates");

        // Single-element and empty vectors are safe no-ops.
        std::vector<int> one = {42};
        sort_bulk_pin_cold_experts_by_hotness(one, 0, 64, {}, {}, {});
        expect((one == std::vector<int>{42}), "hot_rank: single element unchanged");
        std::vector<int> none;
        sort_bulk_pin_cold_experts_by_hotness(none, 0, 64, {}, {}, {});
        expect(none.empty(), "hot_rank: empty cold_experts safe");
    }

    // 3. End-to-end with plan_bulk_pin_mirror cap truncation: keeps hottest cold experts, packed ascending for DMA.
    {
        constexpr int kNExpert = 16;
        constexpr size_t kGuStep = 8192;
        constexpr size_t kDBytes = 4096;   // 12 KiB/expert; 4 experts = 32 KiB [gu] + 16 KiB [d] = 48 KiB
        std::vector<float> recent(kNExpert, 0.0f);
        std::vector<int64_t> prior(kNExpert, 0);
        std::vector<int64_t> use(kNExpert, 0);
        // Make high-ID cold experts {14, 11, 9, 6} the hottest; low-ID experts {0..5} stay cold (score 0).
        recent[14] = 5.0f;
        prior[11] = 500;
        prior[9] = 300;
        use[6] = 200;

        BulkPinLayerInput in{};
        in.il = 0;
        in.gu_step = kGuStep;
        in.d_bytes = kDBytes;
        for (int e = 0; e < kNExpert; ++e) in.cold_experts.push_back(e);
        sort_bulk_pin_cold_experts_by_hotness(in.cold_experts, 0, kNExpert, recent, prior, use);

        // Cap of 48 KiB fits exactly 4 experts out of 16.
        const BulkPinPlan plan = plan_bulk_pin_mirror({in}, 48 * 1024, 4, 4096);
        verify_plan_invariants(plan, 48 * 1024, 4, 4096, "hot_rank truncated plan invariants");
        expect(plan.layers.size() == 1 && plan.n_cold_included == 4, "hot_rank truncated plan: 4 hottest cold experts fit");
        const std::vector<int> exp_selected = {6, 9, 11, 14};
        expect(plan.layers[0].experts == exp_selected,
               "hot_rank truncated plan: retains hottest {14,11,9,6} and sorts ascending {6,9,11,14} for DMA coalescing");
    }
}

void test_direct_bulk_swap_budget_and_unpinned_cap() {
    constexpr size_t kMiB = size_t(1) << 20;
    constexpr size_t kSlotIQ3S = size_t(1310720);    // 1.25 MiB -> 36 MiB / 1.25 MiB = 28
    constexpr size_t kSlotIQ3SAvg = size_t(1321205); // ~1.26 MiB avg (1x 1.69 MiB Q4_K + 37x 1.25 MiB IQ3_S) -> 28
    constexpr size_t kSlotUDQ4Avg = size_t(2055209); // ~1.96 MiB avg -> 18
    constexpr size_t kSlotUDQ4 = 2 * kMiB;           // 2.00 MiB -> 36 MiB / 2.00 MiB = 18

    // OFF returns base_swaps unchanged.
    expect(resolve_direct_bulk_swap_budget(17, kSlotIQ3S, false) == 17, "budget OFF: returns base_swaps");
    expect(resolve_direct_bulk_swap_budget(17, kSlotUDQ4, false) == 17, "budget OFF UD-Q4: returns base_swaps");

    // Non-positive base_swaps or avg_slot_bytes == 0 returns base_swaps unchanged.
    expect(resolve_direct_bulk_swap_budget(0, kSlotIQ3S, true) == 0, "budget base=0: returns 0");
    expect(resolve_direct_bulk_swap_budget(-1, kSlotIQ3S, true) == -1, "budget base=-1: returns -1");
    expect(resolve_direct_bulk_swap_budget(17, 0, true) == 17, "budget avg_slot_bytes=0: returns base_swaps");

    // Target 36 MiB draft-window byte budget using avg_slot_bytes (immune to Layer-0 Q4_K outlier).
    expect(resolve_direct_bulk_swap_budget(17, kSlotIQ3S, true) == 28, "budget 1.25 MiB IQ3_S: expands 17 -> 28");
    expect(resolve_direct_bulk_swap_budget(17, kSlotIQ3SAvg, true) == 28, "budget 1.26 MiB IQ3_S avg: expands 17 -> 28");
    expect(resolve_direct_bulk_swap_budget(17, kSlotUDQ4Avg, true) == 18, "budget 1.96 MiB UD-Q4 avg: expands 17 -> 18");
    expect(resolve_direct_bulk_swap_budget(17, kSlotUDQ4, true) == 18, "budget 2.0 MiB UD-Q4: expands 17 -> 18");
    expect(resolve_direct_bulk_swap_budget(17, 4 * kMiB, true) == 17, "budget 4.0 MiB: never shrinks below base_swaps");
    expect(resolve_direct_bulk_swap_budget(17, 256 * 1024, true) == 28, "budget tiny slot: caps at 28");

    // base_swaps > 28 preserved unchanged (e.g. high-BW PCIe or TRIM_STACK=0).
    expect(resolve_direct_bulk_swap_budget(64, kSlotIQ3S, true) == 64, "budget base=64 > 28: preserved");
    expect(resolve_direct_bulk_swap_budget(32, kSlotUDQ4, true) == 32, "budget base=32 > 28: preserved");

    // resolve_direct_bulk_unpinned_cap: normal vs expanded budget.
    expect(resolve_direct_bulk_unpinned_cap(17, 17) == 17, "unpinned_cap normal (17, 17) -> 17");
    expect(resolve_direct_bulk_unpinned_cap(17, 10) == 10, "unpinned_cap below base (17, 10) -> 10");
    expect(resolve_direct_bulk_unpinned_cap(0, 28) == 28, "unpinned_cap explicit/unset base (0, 28) -> 28");
    expect(resolve_direct_bulk_unpinned_cap(17, 28) == 8, "unpinned_cap expanded IQ3_S (17, 28) -> 8");
    expect(resolve_direct_bulk_unpinned_cap(17, 18) == 8, "unpinned_cap expanded UD-Q4 (17, 18) -> 8");
    expect(resolve_direct_bulk_unpinned_cap(4, 28) == 4, "unpinned_cap small base expanded (4, 28) -> 4");
    expect(resolve_direct_bulk_unpinned_cap(17, 0) == 0, "unpinned_cap eff=0 -> 0");
    expect(resolve_direct_bulk_unpinned_cap(17, -1) == 0, "unpinned_cap eff<0 -> 0");
}

void test_resolve_swap_rank_thresholds() {
    // 1. OFF or keep <= 0 / >= 1 / NaN returns exact legacy {base_swap_min, 1.0f}.
    {
        const SwapRankThresholds off = resolve_swap_rank_thresholds(2.0f, 0.95f, false);
        expect(off.swap_min == 2.0f && off.once_min == 1.0f, "thresholds OFF: legacy {2.0, 1.0}");

        const SwapRankThresholds k1 = resolve_swap_rank_thresholds(2.0f, 1.0f, true);
        expect(k1.swap_min == 2.0f && k1.once_min == 1.0f, "thresholds keep=1.0: legacy {2.0, 1.0}");

        const SwapRankThresholds kgt1 = resolve_swap_rank_thresholds(2.0f, 1.05f, true);
        expect(kgt1.swap_min == 2.0f && kgt1.once_min == 1.0f, "thresholds keep>1.0: legacy {2.0, 1.0}");

        const SwapRankThresholds k0 = resolve_swap_rank_thresholds(2.0f, 0.0f, true);
        expect(k0.swap_min == 2.0f && k0.once_min == 1.0f, "thresholds keep=0: legacy {2.0, 1.0}");

        const SwapRankThresholds kneg = resolve_swap_rank_thresholds(2.0f, -0.5f, true);
        expect(kneg.swap_min == 2.0f && kneg.once_min == 1.0f, "thresholds keep<0: legacy {2.0, 1.0}");

        const SwapRankThresholds knan =
            resolve_swap_rank_thresholds(2.0f, std::numeric_limits<float>::quiet_NaN(), true);
        expect(knan.swap_min == 2.0f && knan.once_min == 1.0f, "thresholds keep=NaN: legacy {2.0, 1.0}");
    }

    // 2. Active on decode steps written in {3, 4, 8} with swap_half = 64.
    for (int written : {3, 4, 8}) {
        const float keep = std::exp2(-(float) written / 64.0f);
        const SwapRankThresholds thr = resolve_swap_rank_thresholds(2.0f, keep, true);

        // 2-use miss in a single step -> decayed score is 2.0f * keep -> MUST enter Phase 1 (cand).
        const float two_use = 2.0f * keep;
        expect(two_use >= thr.swap_min, "thresholds: 2*keep enters Phase 1");
        // Even 1 ULP below 2.0f * keep survives kEps = 1 - 1e-5f rounding guard.
        expect(std::nextafter(two_use, 0.0f) >= thr.swap_min, "thresholds: 1-ULP below 2*keep enters Phase 1");
        // Clearly below 2*keep does not enter Phase 1.
        expect(1.999f * keep < thr.swap_min, "thresholds: 1.999*keep stays below Phase 1");

        // Cross-step 2-hit (e.g. 1.98*keep or (keep + 1.0f)*keep) -> enters Phase 2 (once).
        expect(1.98f * keep >= thr.once_min, "thresholds: 1.98*keep enters Phase 2");
        expect((keep + 1.0f) * keep >= thr.once_min, "thresholds: (keep+1)*keep enters Phase 2");
        expect(std::nextafter(1.5f * keep, 0.0f) >= thr.once_min, "thresholds: 1-ULP below 1.5*keep enters Phase 2");
        expect(1.499f * keep < thr.once_min, "thresholds: 1.499*keep stays below Phase 2");

        // 1-use noise miss -> decayed score is 1.0f * keep -> MUST stay strictly below Phase 2.
        expect(1.0f * keep < thr.once_min, "thresholds: 1*keep noise rejected from Phase 2");
    }
}

void test_cuda_agg_loan_bytes_and_mirror_plan() {
    constexpr size_t kMiB = size_t(1) << 20;
    constexpr size_t kGiB = size_t(1) << 30;
    constexpr int kWinOuter = 20480;
    constexpr int kMaxRows = 1024;
    constexpr int kNEmbd = 2048;
    constexpr int kTailFloats = 4;
    constexpr int kNUsed = 8;
    constexpr int kNExpert = 256;
    constexpr int kRrCap = kMaxRows * kNUsed;
    constexpr size_t kXqRowBytes = (kNEmbd / 32) * 36;   // Q8_1 block size = 36 B per 32 floats
    constexpr size_t kXqBytes20k = static_cast<size_t>(kWinOuter) * kXqRowBytes;
    constexpr size_t kPartFloats = static_cast<size_t>(4) * kMaxRows * kNEmbd;  // 4 streams * 1024 * 2048 (32 MiB)

    // 1. Disabled / all_cached / split / invalid dims return strictly 0 (zero behavior change).
    expect(bulk_pin_cuda_agg_loan_bytes(false, false, false, kWinOuter, kMaxRows, kNEmbd, kTailFloats, kNUsed,
                                        kNExpert, kRrCap, kXqBytes20k, kPartFloats, true) == 0,
           "agg_loan OFF -> 0");
    expect(bulk_pin_cuda_agg_loan_bytes(true, true, false, kWinOuter, kMaxRows, kNEmbd, kTailFloats, kNUsed,
                                        kNExpert, kRrCap, kXqBytes20k, kPartFloats, true) == 0,
           "agg_loan all_cached -> 0");
    expect(bulk_pin_cuda_agg_loan_bytes(true, false, true, kWinOuter, kMaxRows, kNEmbd, kTailFloats, kNUsed,
                                        kNExpert, kRrCap, kXqBytes20k, kPartFloats, true) == 0,
           "agg_loan split -> 0");
    expect(bulk_pin_cuda_agg_loan_bytes(true, false, false, kWinOuter, 0, kNEmbd, kTailFloats, kNUsed,
                                        kNExpert, kRrCap, kXqBytes20k, kPartFloats, true) == 0,
           "agg_loan max_rows=0 -> 0");
    expect(bulk_pin_cuda_agg_loan_bytes(true, false, false, kWinOuter, kMaxRows, 0, kTailFloats, kNUsed,
                                        kNExpert, kRrCap, kXqBytes20k, kPartFloats, true) == 0,
           "agg_loan n_embd=0 -> 0");
    expect(bulk_pin_cuda_agg_loan_bytes(true, false, false, kWinOuter, kMaxRows, kNEmbd, kTailFloats, 0,
                                        kNExpert, kRrCap, kXqBytes20k, kPartFloats, true) == 0,
           "agg_loan n_used=0 -> 0");
    expect(bulk_pin_cuda_agg_loan_bytes(true, false, false, kWinOuter, kMaxRows, kNEmbd, kTailFloats, kNUsed,
                                        0, kRrCap, kXqBytes20k, kPartFloats, true) == 0,
           "agg_loan n_expert=0 -> 0");
    expect(bulk_pin_cuda_agg_loan_bytes(true, false, false, kWinOuter, kMaxRows, kNEmbd, kTailFloats, kNUsed,
                                        kNExpert, 0, kXqBytes20k, kPartFloats, true) == 0,
           "agg_loan rr_cap=0 -> 0");

    // 2. Exact parity with compute_cuda_agg_vram_layout() (+ optional save_snap) on Qwen4 UD-Q4_K_XL geometry.
    const CudaAggVramLayout ref_wo_no_xn = compute_cuda_agg_vram_layout(
        kWinOuter, kNEmbd, kTailFloats, kNUsed, kNExpert, kRrCap, 128u, kXqBytes20k,
        /*single_window=*/false, /*max_win_packs=*/20, kPartFloats, /*win_outer=*/true, /*need_xn_buf=*/false);
    const size_t got_wo_no_snap = bulk_pin_cuda_agg_loan_bytes(
        true, false, false, kWinOuter, kMaxRows, kNEmbd, kTailFloats, kNUsed, kNExpert, kRrCap,
        kXqBytes20k, kPartFloats, /*defer_save=*/false);
    const size_t got_wo_snap = bulk_pin_cuda_agg_loan_bytes(
        true, false, false, kWinOuter, kMaxRows, kNEmbd, kTailFloats, kNUsed, kNExpert, kRrCap,
        kXqBytes20k, kPartFloats, /*defer_save=*/true);
    expect(got_wo_no_snap == ref_wo_no_xn.total_bytes,
           "agg_loan win_outer=20480 (!defer_save, !xn) matches compute_cuda_agg_vram_layout");
    expect(got_wo_snap == ref_wo_no_xn.total_bytes + kCudaAggSaveSnapTotalBytes,
           "agg_loan win_outer=20480 (defer_save) adds exact kCudaAggSaveSnapTotalBytes");
    expect(got_wo_snap > 750 * kMiB && got_wo_snap < 860 * kMiB,
           "agg_loan win_outer=20480 (!xn, defer_save) sits in ~750-860 MiB range");

    // With need_xn_buf=true (non-direct-quant K-quant models like UD-Q4_K_XL): adds +160 MiB xn buffer.
    const CudaAggVramLayout ref_wo_xn = compute_cuda_agg_vram_layout(
        kWinOuter, kNEmbd, kTailFloats, kNUsed, kNExpert, kRrCap, 128u, kXqBytes20k,
        /*single_window=*/false, /*max_win_packs=*/20, kPartFloats, /*win_outer=*/true, /*need_xn_buf=*/true);
    const size_t got_wo_xn_snap = bulk_pin_cuda_agg_loan_bytes(
        true, false, false, kWinOuter, kMaxRows, kNEmbd, kTailFloats, kNUsed, kNExpert, kRrCap,
        kXqBytes20k, kPartFloats, /*defer_save=*/true, 128u, /*need_xn_buf=*/true);
    expect(got_wo_xn_snap == ref_wo_xn.total_bytes + kCudaAggSaveSnapTotalBytes,
           "agg_loan win_outer=20480 (need_xn_buf=true, defer_save) matches compute_cuda_agg_vram_layout + snap");
    expect(got_wo_xn_snap - got_wo_snap == static_cast<size_t>(kWinOuter) * kNEmbd * sizeof(float),
           "agg_loan need_xn_buf adds exact win_outer * n_embd * 4 bytes");

    // Non-win_outer (win_outer_cap=0): falls back to 4096-token 6-slot ring layout.
    constexpr size_t kXqBytes4k = static_cast<size_t>(kCudaAggMaxWindow) * kXqRowBytes;
    const CudaAggVramLayout ref_ring = compute_cuda_agg_vram_layout(
        kCudaAggMaxWindow, kNEmbd, kTailFloats, kNUsed, kNExpert, kRrCap, 128u, kXqBytes4k,
        /*single_window=*/false, kCudaAggMaxPacksPerWin, kPartFloats, /*win_outer=*/false, /*need_xn_buf=*/false);
    const size_t got_ring = bulk_pin_cuda_agg_loan_bytes(
        true, false, false, /*win_outer_cap=*/0, kMaxRows, kNEmbd, kTailFloats, kNUsed, kNExpert, kRrCap,
        kXqBytes4k, kPartFloats, /*defer_save=*/false);
    expect(got_ring == ref_ring.total_bytes, "agg_loan win_outer_cap=0 matches 4096-token 6-slot ring layout");

    // Small win_outer_cap=2048 (2 packs -> 0 extra_r_slots).
    constexpr size_t kXqBytes2k = static_cast<size_t>(2048) * kXqRowBytes;
    const CudaAggVramLayout ref_2k = compute_cuda_agg_vram_layout(
        2048, kNEmbd, kTailFloats, kNUsed, kNExpert, kRrCap, 128u, kXqBytes2k,
        /*single_window=*/false, /*max_win_packs=*/2, kPartFloats, /*win_outer=*/true, /*need_xn_buf=*/false);
    expect(bulk_pin_cuda_agg_loan_bytes(true, false, false, 2048, kMaxRows, kNEmbd, kTailFloats, kNUsed,
                                        kNExpert, kRrCap, kXqBytes2k, kPartFloats, false) == ref_2k.total_bytes,
           "agg_loan win_outer_cap=2048 matches 2-pack layout (0 extra_r_slots)");

    // Transient 8 MiB wup_cache_bytes: included when win_outer=true, ignored when win_outer=false,
    // and saturates cleanly alongside defer_save=true.
    constexpr size_t kWup8MiB = CudaAggWupCache::total_needed_bytes(8192, 256);
    const size_t got_wo_wup = bulk_pin_cuda_agg_loan_bytes(
        true, false, false, kWinOuter, kMaxRows, kNEmbd, kTailFloats, kNUsed, kNExpert, kRrCap,
        kXqBytes20k, kPartFloats, /*defer_save=*/false, 128u, /*need_xn_buf=*/false, kWup8MiB);
    expect(got_wo_wup == got_wo_no_snap + kWup8MiB,
           "agg_loan win_outer=true adds exact 8 MiB wup_cache_bytes");
    const size_t got_wo_snap_wup = bulk_pin_cuda_agg_loan_bytes(
        true, false, false, kWinOuter, kMaxRows, kNEmbd, kTailFloats, kNUsed, kNExpert, kRrCap,
        kXqBytes20k, kPartFloats, /*defer_save=*/true, 128u, /*need_xn_buf=*/false, kWup8MiB);
    expect(got_wo_snap_wup == got_wo_snap + kWup8MiB,
           "agg_loan win_outer=true + defer_save=true adds exact 8 MiB wup_cache_bytes");
    const size_t got_ring_wup = bulk_pin_cuda_agg_loan_bytes(
        true, false, false, /*win_outer_cap=*/0, kMaxRows, kNEmbd, kTailFloats, kNUsed, kNExpert, kRrCap,
        kXqBytes4k, kPartFloats, /*defer_save=*/false, 128u, /*need_xn_buf=*/false, kWup8MiB);
    expect(got_ring_wup == got_ring,
           "agg_loan win_outer=false ignores wup_cache_bytes (0 B added)");

    // 3. Overflow safety: adversarial SIZE_MAX inputs saturate cleanly without wrapping.
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
    expect(bulk_pin_cuda_agg_loan_bytes(true, false, false, kWinOuter, kMaxRows, kNEmbd, kTailFloats, kNUsed,
                                        kNExpert, kRrCap, kMaxSz, kPartFloats, true) == kMaxSz,
           "agg_loan overflow xq_bytes=SIZE_MAX saturates cleanly");
    expect(bulk_pin_cuda_agg_loan_bytes(true, false, false, kWinOuter, kMaxRows, kNEmbd, kTailFloats, kNUsed,
                                        kNExpert, kRrCap, kXqBytes20k, kMaxSz, true) == kMaxSz,
           "agg_loan overflow part_floats=SIZE_MAX saturates cleanly");
    expect(bulk_pin_cuda_agg_loan_bytes(true, false, false, kWinOuter, kMaxRows, kNEmbd, kTailFloats, kNUsed,
                                        kNExpert, kRrCap, kXqBytes20k, kPartFloats, true, kMaxSz, true) == kMaxSz,
           "agg_loan overflow ids_tail=SIZE_MAX saturates cleanly");
    expect(bulk_pin_cuda_agg_loan_bytes(true, false, false, kWinOuter, kMaxRows, kNEmbd, kTailFloats, kNUsed,
                                        kNExpert, kRrCap, kXqBytes20k, kPartFloats, /*defer_save=*/true, 128u,
                                        /*need_xn_buf=*/false, kMaxSz - 512u) == kMaxSz,
           "agg_loan overflow defer_save + wup_cache_bytes saturates cleanly");

    // 4. Tight host RAM cap_bytes truncation: adding cuda_agg lent experts NEVER exceeds cap_bytes.
    {
        constexpr int kLayers = 40;
        constexpr size_t kGuStep = 1310720;   // 1.25 MiB
        constexpr size_t kDBytes = 655360;    // 0.625 MiB (1.875 MiB/expert)
        // Cold: 20/layer = 800 experts (~1.5 GiB). Lent (stage + agg loan): 20/layer = 800 experts (~1.5 GiB).
        std::vector<BulkPinLayerInput> inputs;
        inputs.reserve(kLayers);
        for (int il = 0; il < kLayers; ++il) {
            BulkPinLayerInput in{};
            in.il = il;
            in.gu_step = kGuStep;
            in.d_bytes = kDBytes;
            for (int e = 0; e < 20; ++e) in.cold_experts.push_back(e);
            for (int e = 20; e < 40; ++e) in.lent_experts.push_back(e);
            inputs.push_back(std::move(in));
        }
        // High-RAM Linux cap (8 GiB): includes 100% cold + 100% lent (incl. cuda_agg loan experts).
        const BulkPinPlan hi_plan = plan_bulk_pin_mirror(inputs, 8 * kGiB, 8, 4096);
        verify_plan_invariants(hi_plan, 8 * kGiB, 8, 4096, "agg_loan high-RAM plan invariants");
        expect(hi_plan.n_cold_included == 800 && hi_plan.n_lent_included == 800,
               "agg_loan high-RAM: includes all cold + all lent experts");

        // Tight-RAM cap (2 GiB): keeps 100% cold (~1.5 GiB) and safely truncates lent to remaining ~0.5 GiB.
        const BulkPinPlan tight_plan = plan_bulk_pin_mirror(inputs, 2 * kGiB, 8, 4096);
        verify_plan_invariants(tight_plan, 2 * kGiB, 8, 4096, "agg_loan tight-RAM plan invariants");
        expect(tight_plan.total_bytes <= 2 * kGiB, "agg_loan tight-RAM: strictly <= cap_bytes");
        expect(tight_plan.n_cold_included == 800, "agg_loan tight-RAM: 100% cold preserved before lent");
        expect(tight_plan.n_lent_included > 0 && tight_plan.n_lent_included < 800,
               "agg_loan tight-RAM: lent experts truncated safely within headroom");
    }
}

void test_win_tiered_cold_cache_cap_and_mapper_policy() {
    constexpr uint64_t kMiB = uint64_t(1) << 20;
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    constexpr uint64_t kWin31_3G = uint64_t(32051) * kMiB;    // 31.3 GiB Windows host (32 GiB class)
    constexpr uint64_t kAvail21G = uint64_t(21) * kGiB;       // plenty of headroom above 8.5 GiB partial reserve
    constexpr uint64_t kOutside10G = uint64_t(10) * kGiB;     // exact 10 GiB threshold (does NOT trigger)
    constexpr uint64_t kOutside10G1 = kOutside10G + 1;        // 10 GiB + 1 B (triggers 10.0 GiB cap)
    constexpr uint64_t kOutsideUDQ4 = uint64_t(17408) * kMiB; // ~17.0 GiB outside VRAM (UD-Q4_K_XL)
    const uint64_t pct27_31_3 = (kWin31_3G / 100) * 27 + ((kWin31_3G % 100) * 27) / 100;

    // 1. Exact 10 GiB boundary: outside_bytes == 10 GiB stays at baseline 27% (~8.45 GiB),
    //    while outside_bytes == 10 GiB + 1 lifts cap to 10.0 GiB (10240 MiB).
    const size_t at_10g = bulk_pin_mirror_cap_bytes_for(kWin31_3G, kAvail21G, false, true, 0, 3 * kGiB, kOutside10G,
                                                        /*win_tiered_cold_cache=*/true);
    expect(at_10g == (size_t) pct27_31_3, "tiered_cold: outside == 10 GiB stays at baseline 27% (~8.45 GiB)");
    const size_t over_10g = bulk_pin_mirror_cap_bytes_for(kWin31_3G, kAvail21G, false, true, 0, 3 * kGiB, kOutside10G1,
                                                          /*win_tiered_cold_cache=*/true);
    expect(over_10g == 10240 * kMiB, "tiered_cold: outside == 10 GiB + 1 lifts 31.3 GiB Win cap to 10.0 GiB");
    const size_t udq4_31_3 = bulk_pin_mirror_cap_bytes_for(kWin31_3G, kAvail21G, false, true, 0, 3 * kGiB, kOutsideUDQ4,
                                                           /*win_tiered_cold_cache=*/true);
    expect(udq4_31_3 == 10240 * kMiB, "tiered_cold: 31.3 GiB Win + UD-Q4_K_XL (17 GiB outside) -> 10.0 GiB");

    // 2. Host RAM threshold: 16 GiB (and 27.9 GiB) do NOT trigger; 28 GiB triggers 34% (9.52 GiB < 10 GiB).
    const uint64_t pct27_16g = (16 * kGiB / 100) * 27 + ((16 * kGiB % 100) * 27) / 100;
    const size_t win16_tiered = bulk_pin_mirror_cap_bytes_for(16 * kGiB, 14 * kGiB, false, true, 0, 3 * kGiB,
                                                              kOutsideUDQ4, /*win_tiered_cold_cache=*/true);
    expect(win16_tiered == (size_t) pct27_16g, "tiered_cold: 16 GiB Win does NOT trigger (stays at 27%)");
    const uint64_t ram_27_9 = (uint64_t(28) << 30) - 1;
    const uint64_t pct27_27_9 = (ram_27_9 / 100) * 27 + ((ram_27_9 % 100) * 27) / 100;
    const size_t win27_9 = bulk_pin_mirror_cap_bytes_for(ram_27_9, 22 * kGiB, false, true, 0, 3 * kGiB, kOutsideUDQ4,
                                                         /*win_tiered_cold_cache=*/true);
    expect(win27_9 == (size_t) pct27_27_9, "tiered_cold: < 28 GiB RAM does NOT trigger (stays at 27%)");
    const uint64_t pct34_28g = (28 * kGiB / 100) * 34 + ((28 * kGiB % 100) * 34) / 100;
    const size_t win28 = bulk_pin_mirror_cap_bytes_for(28 * kGiB, 22 * kGiB, false, true, 0, 3 * kGiB, kOutsideUDQ4,
                                                       /*win_tiered_cold_cache=*/true);
    expect(win28 == (size_t) pct34_28g && win28 > 8704 * kMiB && win28 < 10240 * kMiB,
           "tiered_cold: exact 28 GiB RAM triggers 34% (~9.52 GiB < 10.0 GiB hard cap)");

    // 3. ple_direct == true stays active under win_tiered_cold_cache (sm120-8g-wddm-32g) so oversize
    //    checkpoints retain the 10.0 GiB DirectIO bulk_pin cap, while win_tiered_cold_cache=false stays at 27%.
    const size_t ple_on = bulk_pin_mirror_cap_bytes_for(kWin31_3G, kAvail21G, /*ple_direct=*/true, true, 0, 3 * kGiB,
                                                        kOutsideUDQ4, /*win_tiered_cold_cache=*/true);
    expect(ple_on == 10240 * kMiB, "tiered_cold: ple_direct == true lifts 31.3 GiB Win oversize cap to 10.0 GiB");
    const size_t ple_on_off = bulk_pin_mirror_cap_bytes_for(kWin31_3G, kAvail21G, /*ple_direct=*/true, true, 0,
                                                            3 * kGiB, kOutsideUDQ4, /*win_tiered_cold_cache=*/false);
    expect(ple_on_off == (size_t) pct27_31_3,
           "tiered_cold=false + ple_direct=true stays byte-identical to baseline 27% (~8.45 GiB)");

    // 4. win_tiered_cold_cache == false (STRATA_CUDA_AUTOTUNE=0 / STRATA_POLY_WIN_DIRECT=0) rolls back cleanly.
    const size_t autotune_off = bulk_pin_mirror_cap_bytes_for(kWin31_3G, kAvail21G, false, true, 0, 3 * kGiB,
                                                              kOutsideUDQ4, /*win_tiered_cold_cache=*/false);
    expect(autotune_off == (size_t) pct27_31_3, "tiered_cold=false: strictly rolls back to baseline 27% (~8.45 GiB)");
    const size_t win32_off = bulk_pin_mirror_cap_bytes_for(32 * kGiB, 24 * kGiB, false, true, 0, 3 * kGiB,
                                                           kOutsideUDQ4, /*win_tiered_cold_cache=*/false);
    expect(win32_off == 8704 * kMiB, "tiered_cold=false on 32 GiB Win: strictly rolls back to 8.5 GiB");

    // 5. Tight avail_ram_bytes / Pole 4 clamping preserves reserve + partial_reserve safety.
    //    floor=3.0 GiB -> reserve=6.5 GiB, partial_reserve=8.5 GiB.
    const size_t tight_16_3 = bulk_pin_mirror_cap_bytes_for(kWin31_3G, uint64_t(16691) * kMiB, false, true, 0, 3 * kGiB,
                                                            kOutsideUDQ4, /*win_tiered_cold_cache=*/true);
    expect(tight_16_3 == (size_t) (uint64_t(16691) * kMiB - uint64_t(8704) * kMiB),
           "tiered_cold Pole 4 (16.3 GiB avail, 3G floor): clamps to avail - 8.5 GiB (~7.8 GiB)");
    const size_t tight_14 = bulk_pin_mirror_cap_bytes_for(kWin31_3G, 14 * kGiB, false, true, 0, 3 * kGiB,
                                                          kOutsideUDQ4, /*win_tiered_cold_cache=*/true);
    expect(tight_14 == (size_t) (14 * kGiB - uint64_t(8704) * kMiB),
           "tiered_cold tight (14 GiB avail, 3G floor): clamps to 5.5 GiB");
    const size_t tight_8 = bulk_pin_mirror_cap_bytes_for(kWin31_3G, 8 * kGiB, false, true, 0, 3 * kGiB,
                                                         kOutsideUDQ4, /*win_tiered_cold_cache=*/true);
    expect(tight_8 == 0, "tiered_cold starved (8 GiB avail <= 8.5 GiB partial reserve): clamps to 0");
    // avail_headroom clamp before partial_reserve (floor=0 -> reserve=6.0 GiB, partial_reserve=8.0 GiB).
    const size_t tight_no_floor = bulk_pin_mirror_cap_bytes_for(kWin31_3G, 16 * kGiB, false, true, 0, 0, kOutsideUDQ4,
                                                                /*win_tiered_cold_cache=*/true);
    expect(tight_no_floor == 8 * kGiB, "tiered_cold (16 GiB avail, floor=0): clamps to avail - 8.0 GiB = 8.0 GiB");

    // 6. Non-Windows (Linux) and explicit override_mib stay completely unaffected.
    const size_t linux_cap = bulk_pin_mirror_cap_bytes_for(64 * kGiB, 30 * kGiB, false, false, 0, 3 * kGiB,
                                                           kOutsideUDQ4, /*win_tiered_cold_cache=*/true);
    expect(linux_cap == 15 * kGiB, "tiered_cold: Linux cap ignores Windows tiered_cold flag");
    const size_t override_cap = bulk_pin_mirror_cap_bytes_for(kWin31_3G, kAvail21G, false, true, 6144, 3 * kGiB,
                                                              kOutsideUDQ4, /*win_tiered_cold_cache=*/true);
    expect(override_cap == 6144 * kMiB, "tiered_cold: explicit override_mib wins");

    // 7. is_win_tiered_oversize_bulk_pin: direct unit tests on single-source-of-truth predicate.
    expect(!is_win_tiered_oversize_bulk_pin(true, false, kOutside10G, kWin31_3G),
           "is_win_tiered_oversize_bulk_pin: outside == 10 GiB -> false");
    expect(is_win_tiered_oversize_bulk_pin(true, false, kOutside10G1, kWin31_3G),
           "is_win_tiered_oversize_bulk_pin: outside == 10 GiB + 1 -> true");
    expect(is_win_tiered_oversize_bulk_pin(true, false, kOutsideUDQ4, 28 * kGiB),
           "is_win_tiered_oversize_bulk_pin: total_ram == 28 GiB -> true");
    expect(!is_win_tiered_oversize_bulk_pin(true, false, kOutsideUDQ4, (uint64_t(28) << 30) - 1),
           "is_win_tiered_oversize_bulk_pin: total_ram < 28 GiB -> false");
    expect(!is_win_tiered_oversize_bulk_pin(true, false, kOutsideUDQ4, 16 * kGiB),
           "is_win_tiered_oversize_bulk_pin: total_ram == 16 GiB -> false");
    expect(is_win_tiered_oversize_bulk_pin(true, true, kOutsideUDQ4, kWin31_3G),
           "is_win_tiered_oversize_bulk_pin: ple_direct == true with win_tiered && outside > 10G && ram >= 28G -> true");
    expect(is_win_tiered_oversize_bulk_pin(true, true, kOutside10G1, 28 * kGiB),
           "is_win_tiered_oversize_bulk_pin: ple_direct == true at exact 10G+1 & 28G RAM -> true");
    expect(!is_win_tiered_oversize_bulk_pin(true, true, kOutside10G, kWin31_3G),
           "is_win_tiered_oversize_bulk_pin: ple_direct == true with outside == 10 GiB -> false");
    expect(!is_win_tiered_oversize_bulk_pin(true, true, kOutsideUDQ4, (uint64_t(28) << 30) - 1),
           "is_win_tiered_oversize_bulk_pin: ple_direct == true with total_ram < 28 GiB -> false");
    expect(!is_win_tiered_oversize_bulk_pin(true, true, kOutsideUDQ4, 16 * kGiB),
           "is_win_tiered_oversize_bulk_pin: ple_direct == true with total_ram == 16 GiB -> false");
    expect(!is_win_tiered_oversize_bulk_pin(false, true, kOutsideUDQ4, kWin31_3G),
           "is_win_tiered_oversize_bulk_pin: ple_direct == true with win_tiered_cold_cache == false -> false");
    expect(!is_win_tiered_oversize_bulk_pin(false, false, kOutsideUDQ4, kWin31_3G),
           "is_win_tiered_oversize_bulk_pin: win_tiered_cold_cache == false -> false");

    // 8. should_skip_bulk_pin_cold_mapper: all 4 boolean combinations.
    expect(!should_skip_bulk_pin_cold_mapper(false, false), "skip_cold_mapper(false, false) -> false");
    expect(!should_skip_bulk_pin_cold_mapper(false, true), "skip_cold_mapper(false, true) -> false");
    expect(should_skip_bulk_pin_cold_mapper(true, false), "skip_cold_mapper(true, false) -> true");
    expect(!should_skip_bulk_pin_cold_mapper(true, true), "skip_cold_mapper(true, true) -> false (--lock-experts preserved)");
}

void test_win_tiered_ple_direct_floor_reserve() {
    constexpr uint64_t kMiB = uint64_t(1) << 20;
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    constexpr uint64_t kWin31_3G = uint64_t(32051) * kMiB;
    constexpr uint64_t kFloor2_5G = uint64_t(2560) * kMiB;     // 2.5 GiB host_min_free_bytes
    constexpr uint64_t kFloor3_0G = uint64_t(3) * kGiB;        // 3.0 GiB soft floor (HostRamPressurePolicy(2560 MiB).soft_floor_bytes())
    constexpr uint64_t kOutside6_37G = uint64_t(6523) * kMiB;  // ~6.37 GiB outside VRAM (fits full cold + lent)
    constexpr uint64_t kOutside12_3G = uint64_t(12595) * kMiB; // ~12.3 GiB outside VRAM (partial pin)

    // 1. sm120-8g-wddm-32g (win_tiered_cold_cache=true, ple_direct=true, host_min_free=2.5 GiB):
    //    conv_vision_reserve = 1.5 GiB -> floor_reserve = 4.0 GiB == base_reserve (no double-shadow!).
    for (uint64_t total_ram : {32 * kGiB, kWin31_3G}) {
        // avail=12 GiB, outside=6.37 GiB -> avail - 4.0 GiB = 8.0 GiB (>= 6.37 GiB, 0 partial penalty).
        const size_t full_fit = bulk_pin_mirror_cap_bytes_for(
            total_ram, 12 * kGiB, /*ple_direct=*/true, /*is_windows=*/true, 0, kFloor2_5G, kOutside6_37G,
            /*win_tiered_cold_cache=*/true);
        expect(full_fit == 8 * kGiB && full_fit >= kOutside6_37G,
               "sm120-8g ple_direct (avail=12G, floor=2.5G, outside=6.37G): cap == 8.0 GiB with 0 partial penalty");

        // avail=12 GiB, outside=12.3 GiB -> partial_reserve = 4.0 + 2.0 = 6.0 GiB -> avail - 6.0 = 6.0 GiB.
        const size_t partial_12g = bulk_pin_mirror_cap_bytes_for(
            total_ram, 12 * kGiB, /*ple_direct=*/true, /*is_windows=*/true, 0, kFloor2_5G, kOutside12_3G,
            /*win_tiered_cold_cache=*/true);
        expect(partial_12g == 6 * kGiB,
               "sm120-8g ple_direct (avail=12G, floor=2.5G, outside=12.3G): cap == 6.0 GiB (avail - 6 GiB)");

        // Production 3.0 GiB soft floor (floor_reserve = 3.0 + 1.5 = 4.5 GiB > base_reserve 4.0 GiB):
        // uniquely pins kWinPleDirectConvVisionReserve == 1536 MiB.
        const size_t full_fit_f3 = bulk_pin_mirror_cap_bytes_for(
            total_ram, 12 * kGiB, /*ple_direct=*/true, /*is_windows=*/true, 0, kFloor3_0G, kOutside6_37G,
            /*win_tiered_cold_cache=*/true);
        expect(full_fit_f3 == 7680 * kMiB && full_fit_f3 >= kOutside6_37G,
               "sm120-8g ple_direct (avail=12G, floor=3.0G, outside=6.37G): cap == 7.5 GiB (12 - (3.0 + 1.5))");

        const size_t partial_f3 = bulk_pin_mirror_cap_bytes_for(
            total_ram, 12 * kGiB, /*ple_direct=*/true, /*is_windows=*/true, 0, kFloor3_0G, kOutside12_3G,
            /*win_tiered_cold_cache=*/true);
        expect(partial_f3 == 5632 * kMiB,
               "sm120-8g ple_direct (avail=12G, floor=3.0G, outside=12.3G): cap == 5.5 GiB (12 - (3.0 + 1.5 + 2.0))");

        // Low avail=8 GiB scales down cleanly to 2.0 GiB (8.0 - 6.0 GiB partial_reserve).
        const size_t low_avail_12_3 = bulk_pin_mirror_cap_bytes_for(
            total_ram, 8 * kGiB, /*ple_direct=*/true, /*is_windows=*/true, 0, kFloor2_5G, kOutside12_3G,
            /*win_tiered_cold_cache=*/true);
        expect(low_avail_12_3 == 2 * kGiB,
               "sm120-8g ple_direct (avail=8G, floor=2.5G, outside=12.3G): scales down to 2.0 GiB");
        const size_t low_avail_6_37 = bulk_pin_mirror_cap_bytes_for(
            total_ram, 8 * kGiB, /*ple_direct=*/true, /*is_windows=*/true, 0, kFloor2_5G, kOutside6_37G,
            /*win_tiered_cold_cache=*/true);
        expect(low_avail_6_37 == 2 * kGiB,
               "sm120-8g ple_direct (avail=8G, floor=2.5G, outside=6.37G): partial penalty scales down to 2.0 GiB");

        // Starvation & saturation safety.
        expect(bulk_pin_mirror_cap_bytes_for(total_ram, 5 * kGiB, true, true, 0, kFloor2_5G, kOutside12_3G, true) == 0,
               "sm120-8g ple_direct (avail=5G < 6G partial_reserve): clamps cleanly to 0");
        expect(bulk_pin_mirror_cap_bytes_for(total_ram, 12 * kGiB, true, true, 0, UINT64_MAX, kOutside6_37G, true) == 0,
               "sm120-8g ple_direct UINT64_MAX floor saturates cleanly to 0");
    }

    // 2. Strict byte-identical isolation for win_tiered_cold_cache=false (e.g. 4060 Ti / sm89-16g / 16G / AUTOTUNE=0)
    //    and for ple_direct=false (non-PLE models like MiniCPM-o 5.5 or mmap PLE):
    //    conv_vision_reserve stays 3.5 GiB -> floor_reserve = floor + 3.5 GiB, partial_reserve = reserve + 2.0 GiB.
    {
        const size_t non_tiered_6_37 = bulk_pin_mirror_cap_bytes_for(
            32 * kGiB, 12 * kGiB, /*ple_direct=*/true, /*is_windows=*/true, 0, kFloor2_5G, kOutside6_37G,
            /*win_tiered_cold_cache=*/false);
        expect(non_tiered_6_37 == 4 * kGiB,
               "win_tiered_cold_cache=false + ple_direct=true stays byte-identical (12 - 8 = 4.0 GiB)");

        const size_t non_tiered_12_3 = bulk_pin_mirror_cap_bytes_for(
            32 * kGiB, 12 * kGiB, /*ple_direct=*/true, /*is_windows=*/true, 0, kFloor2_5G, kOutside12_3G,
            /*win_tiered_cold_cache=*/false);
        expect(non_tiered_12_3 == 4 * kGiB,
               "win_tiered_cold_cache=false + ple_direct=true oversize stays byte-identical (12 - 8 = 4.0 GiB)");

        // Contrast at production 3.0 GiB soft floor (reserve = 3.0 + 3.5 = 6.5 GiB, partial_reserve = 8.5 GiB):
        // outside=0 (or <=5.5 GiB) -> 12 - 6.5 = 5.5 GiB; outside=6.37 GiB (>5.5 GiB) & 12.3 GiB -> 12 - 8.5 = 3.5 GiB.
        const size_t non_tiered_f3_fit = bulk_pin_mirror_cap_bytes_for(
            32 * kGiB, 12 * kGiB, /*ple_direct=*/true, /*is_windows=*/true, 0, kFloor3_0G, 0,
            /*win_tiered_cold_cache=*/false);
        expect(non_tiered_f3_fit == 5632 * kMiB,
               "win_tiered_cold_cache=false + ple_direct=true (avail=12G, floor=3.0G, outside=0): cap == 5.5 GiB (12 - 6.5)");
        const size_t non_tiered_f3_6_37 = bulk_pin_mirror_cap_bytes_for(
            32 * kGiB, 12 * kGiB, /*ple_direct=*/true, /*is_windows=*/true, 0, kFloor3_0G, kOutside6_37G,
            /*win_tiered_cold_cache=*/false);
        expect(non_tiered_f3_6_37 == 3584 * kMiB,
               "win_tiered_cold_cache=false + ple_direct=true (avail=12G, floor=3.0G, outside=6.37G > 5.5G): partial cap == 3.5 GiB (12 - 8.5)");
        const size_t non_tiered_f3_12_3 = bulk_pin_mirror_cap_bytes_for(
            32 * kGiB, 12 * kGiB, /*ple_direct=*/true, /*is_windows=*/true, 0, kFloor3_0G, kOutside12_3G,
            /*win_tiered_cold_cache=*/false);
        expect(non_tiered_f3_12_3 == 3584 * kMiB,
               "win_tiered_cold_cache=false + ple_direct=true (avail=12G, floor=3.0G, outside=12.3G): partial cap == 3.5 GiB (12 - 8.5)");

        const size_t mmap_6_37 = bulk_pin_mirror_cap_bytes_for(
            32 * kGiB, 12 * kGiB, /*ple_direct=*/false, /*is_windows=*/true, 0, kFloor2_5G, kOutside6_37G,
            /*win_tiered_cold_cache=*/true);
        expect(mmap_6_37 == 4 * kGiB,
               "ple_direct=false + win_tiered_cold_cache=true (non-PLE / mmap) stays byte-identical (12 - 8 = 4.0 GiB)");

        const size_t mmap_12_3 = bulk_pin_mirror_cap_bytes_for(
            32 * kGiB, 12 * kGiB, /*ple_direct=*/false, /*is_windows=*/true, 0, kFloor2_5G, kOutside12_3G,
            /*win_tiered_cold_cache=*/true);
        expect(mmap_12_3 == 4 * kGiB,
               "ple_direct=false + win_tiered_cold_cache=true oversize stays byte-identical (12 - 8 = 4.0 GiB)");
    }
}

void test_bulk_pin_kv_growth_margin_bytes() {
    constexpr size_t kMiB = size_t(1) << 20;
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    constexpr size_t kCap = 640 * kMiB;

    // Disabled / all_cached / split / RAM < 48 GiB / invalid dims -> 0.
    expect(bulk_pin_kv_growth_margin_bytes(false, true, false, false, 65536, 40 * kMiB, 64 * kGiB) == 0,
           "kv_margin: !bulk_pin_cuda_agg_loan -> 0");
    expect(bulk_pin_kv_growth_margin_bytes(true, false, false, false, 65536, 40 * kMiB, 64 * kGiB) == 0,
           "kv_margin: !cuda_moe_agg_on -> 0");
    expect(bulk_pin_kv_growth_margin_bytes(true, true, true, false, 65536, 40 * kMiB, 64 * kGiB) == 0,
           "kv_margin: all_cached -> 0");
    expect(bulk_pin_kv_growth_margin_bytes(true, true, false, true, 65536, 40 * kMiB, 64 * kGiB) == 0,
           "kv_margin: split -> 0");
    expect(bulk_pin_kv_growth_margin_bytes(true, true, false, false, 65536, 40 * kMiB, 48 * kGiB - 1) == 0,
           "kv_margin: RAM 48G-1 -> 0");
    expect(bulk_pin_kv_growth_margin_bytes(true, true, false, false, 65536, 40 * kMiB, 32 * kGiB) == 0,
           "kv_margin: RAM 32G -> 0");
    expect(bulk_pin_kv_growth_margin_bytes(true, true, false, false, 0, 40 * kMiB, 64 * kGiB) == 0,
           "kv_margin: max_context=0 -> 0");
    expect(bulk_pin_kv_growth_margin_bytes(true, true, false, false, 65536, 0, 64 * kGiB) == 0,
           "kv_margin: kv_step_b=0 -> 0");

    // Exact 48 GiB boundary and scaling up to min(max_context, 65536), capped at 640 MiB.
    expect(bulk_pin_kv_growth_margin_bytes(true, true, false, false, 16384, 40 * kMiB, 48 * kGiB) == 160 * kMiB,
           "kv_margin: 16K ctx @ 40 MiB/4K step -> 160 MiB");
    expect(bulk_pin_kv_growth_margin_bytes(true, true, false, false, 65536, 40 * kMiB, 48 * kGiB) == kCap,
           "kv_margin: 64K ctx @ 40 MiB/4K step -> 640 MiB cap");
    expect(bulk_pin_kv_growth_margin_bytes(true, true, false, false, 262144, 24 * kMiB, 64 * kGiB) == 384 * kMiB,
           "kv_margin: 256K ctx clamps token horizon to 65536 (16 * 24 = 384 MiB)");
    expect(bulk_pin_kv_growth_margin_bytes(true, true, false, false, 131072, 64 * kMiB, 64 * kGiB) == kCap,
           "kv_margin: 128K ctx @ 64 MiB/4K step capped at 640 MiB");
    expect(bulk_pin_kv_growth_margin_bytes(true, true, false, false, 65536, 20 * kMiB, 64 * kGiB, 1024) == kCap,
           "kv_margin: batch kv_grow=1024 capped at 640 MiB");
    expect(bulk_pin_kv_growth_margin_bytes(true, true, false, false, 65536, std::numeric_limits<size_t>::max(),
                                           64 * kGiB) == kCap,
           "kv_margin: SIZE_MAX kv_step_b saturates cleanly to 640 MiB");

    // Verify kept_lent_bytes_out tracks exact pinned lent-expert bytes (excluding cold bytes) and clears on reset.
    {
        BulkPinLayerInput l0{};
        l0.il = 0;
        l0.gu_step = 2 * kMiB;
        l0.d_bytes = 1 * kMiB;
        for (int e = 0; e < 5; ++e) l0.cold_experts.push_back(e);
        for (int e = 5; e < 9; ++e) l0.lent_experts.push_back(e);  // 4 lent * 3 MiB = 12 MiB
        const BulkPinPlan p = plan_bulk_pin_mirror({l0}, 1 * kGiB, 8, 4096);
        size_t kc = 0, kl = 0, us = 0, kl_bytes = 0;
        plan_bulk_pin_keep_prefix(p, p.slabs.size(), kc, kl, &us, &kl_bytes);
        expect(kc == 5 && kl == 4 && kl_bytes == 12 * kMiB,
               "keep_prefix kept_lent_bytes_out counts exact lent bytes (excluding cold bytes)");
        size_t kc0 = 0, kl0 = 0, us0 = 0, kl_bytes0 = 999;
        plan_bulk_pin_keep_prefix(p, 0, kc0, kl0, &us0, &kl_bytes0);
        expect(kl_bytes0 == 0, "keep_prefix with 0 slabs resets kept_lent_bytes_out to 0");

        BulkPinMirror m{};
        m.total_bytes = 27 * kMiB;
        m.lent_bytes = kl_bytes;
        m.clear_metadata();
        expect(m.total_bytes == 0 && m.lent_bytes == 0, "BulkPinMirror::clear_metadata resets lent_bytes");
    }
}

void test_no_ple_table_exemption_cap() {
    constexpr uint64_t kMiB = uint64_t(1) << 20;
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    constexpr uint64_t kWin32G = uint64_t(32) * kGiB;
    constexpr uint64_t kAvail15G = uint64_t(15) * kGiB;
    constexpr uint64_t kFloor2_5G = uint64_t(2560) * kMiB;
    constexpr uint64_t kOutside11_5G = uint64_t(11776) * kMiB;  // ~11.5 GiB outside VRAM (e.g. MiniCPM-o 5.5 on 8G GPU)

    auto cap_for_model = [&](bool ple_direct, bool has_ple_table) {
        const bool ple_unmapped = ple_direct || !has_ple_table;
        return bulk_pin_mirror_cap_bytes_for(kWin32G, kAvail15G, ple_unmapped, /*is_windows=*/true, 0,
                                             kFloor2_5G, kOutside11_5G, /*win_tiered_cold_cache=*/true);
    };

    // Mapped PLE (Qwen4 without --ple-direct): stays at conservative reserve (floor 2.5 + 3.5 + 2.0 = 8.0 GiB -> 7.0 GiB).
    const size_t qwen4_mapped = cap_for_model(/*ple_direct=*/false, /*has_ple_table=*/true);
    expect(qwen4_mapped == 7 * kGiB, "no-PLE exemption: mapped PLE (has_ple_table=true, ple_direct=false) unchanged at 7 GiB");

    // No PLE table (MiniCPM-o 5.5 / qwen35moe): 0 B PLE host RAM -> matches --ple-direct reserve (floor 2.5 + 1.5 + 2.0 = 6.0 GiB -> 9.0 GiB).
    const size_t no_ple = cap_for_model(/*ple_direct=*/false, /*has_ple_table=*/false);
    const size_t qwen4_direct = cap_for_model(/*ple_direct=*/true, /*has_ple_table=*/true);
    expect(no_ple == 9 * kGiB && no_ple == qwen4_direct,
           "no-PLE exemption: !has_ple_table matches ple_direct (9.0 GiB vs 7.0 GiB mapped PLE)");
}

void test_win_mirror_fallback_and_explicit_env_off() {
    // 1. bulk_pin_mirror_explicit_env_off(): unset / "" / "1" -> false; any other non-empty value -> true.
    {
        ScopedEnv e("STRATA_POLY_BULK_PIN_MIRROR", nullptr);
        expect(!bulk_pin_mirror_explicit_env_off(), "BULK_PIN_MIRROR unset -> explicit_env_off false");
    }
    {
        ScopedEnv e("STRATA_POLY_BULK_PIN_MIRROR", "");
        expect(!bulk_pin_mirror_explicit_env_off(), "BULK_PIN_MIRROR empty -> explicit_env_off false");
    }
    {
        ScopedEnv e("STRATA_POLY_BULK_PIN_MIRROR", "1");
        expect(!bulk_pin_mirror_explicit_env_off(), "BULK_PIN_MIRROR=1 -> explicit_env_off false");
    }
    for (const char* off_val : {"0", "off", "false", "no", "10"}) {
        ScopedEnv e("STRATA_POLY_BULK_PIN_MIRROR", off_val);
        expect(bulk_pin_mirror_explicit_env_off(), "BULK_PIN_MIRROR non-1 -> explicit_env_off true");
    }

    // 2. should_win_mirror_fallback_to_bulk_pin(): base valid Windows CUDA input.
    auto make_base = []() {
        WinMirrorFallbackInput in{};
        in.is_windows = true;
        in.is_sycl = false;
        in.mirror_off = false;
        in.unified = true;
        in.pool = false;
        in.bounded_pinned = false;
        in.moe_tiles = true;
        in.stage = true;
        in.all_cached = false;
        in.split = false;
        in.n_trade = 1;
        in.cold_lut_active = false;
        in.bulk_pin_env_off = false;
        in.mirror_explicit_on = false;
        in.lock_experts = false;
        in.win_direct = true;
        in.ram_experts_mib = -1;
        in.soft_mmap = false;
        in.ram_experts_cap_asked = false;
        in.avail = size_t(16) << 30;
        in.full_mirror_fit_failed = false;
        return in;
    };

    // Baseline with no Case A and no Case B -> false.
    expect(!should_win_mirror_fallback_to_bulk_pin(make_base()),
           "fallback: ram_experts_mib=-1 without full_mirror_fit_failed -> false");

    // Case A: auto soft_mmap_ budget (ram_experts_mib >= 0 && soft_mmap && !ram_experts_cap_asked).
    {
        WinMirrorFallbackInput in = make_base();
        in.ram_experts_mib = 8192;
        in.soft_mmap = true;
        in.ram_experts_cap_asked = false;
        in.avail = 0;  // Case A does not require avail pre-sampled
        expect(should_win_mirror_fallback_to_bulk_pin(in), "Case A: auto soft_mmap_ triggers fallback");

        in.ram_experts_mib = 0;
        expect(should_win_mirror_fallback_to_bulk_pin(in), "Case A: ram_experts_mib=0 auto soft_mmap_ triggers fallback");

        // Explicit --ram-experts-mib N rejected.
        in.ram_experts_mib = 8192;
        in.ram_experts_cap_asked = true;
        expect(!should_win_mirror_fallback_to_bulk_pin(in), "Case A: explicit --ram-experts-mib N rejected");

        // Non-soft_mmap rejected.
        in.ram_experts_cap_asked = false;
        in.soft_mmap = false;
        expect(!should_win_mirror_fallback_to_bulk_pin(in), "Case A: !soft_mmap rejected");
    }

    // Case B: full mirror fit failure (ram_experts_mib == -1 && avail > 0 && full_mirror_fit_failed).
    {
        WinMirrorFallbackInput in = make_base();
        in.full_mirror_fit_failed = true;
        expect(should_win_mirror_fallback_to_bulk_pin(in), "Case B: full mirror fit failure triggers fallback");

        // avail == 0 rejected.
        in.avail = 0;
        expect(!should_win_mirror_fallback_to_bulk_pin(in), "Case B: avail == 0 rejected");
    }

    // Trigger source gating: mirror_explicit_on || lock_experts || win_direct.
    {
        WinMirrorFallbackInput in = make_base();
        in.full_mirror_fit_failed = true;
        in.win_direct = false;
        expect(!should_win_mirror_fallback_to_bulk_pin(in), "STRATA_POLY_WIN_DIRECT=0 without mirror/lock rejected");

        in.mirror_explicit_on = true;
        expect(should_win_mirror_fallback_to_bulk_pin(in), "mirror_explicit_on allows fallback even when !win_direct");

        in.mirror_explicit_on = false;
        in.lock_experts = true;
        expect(should_win_mirror_fallback_to_bulk_pin(in), "lock_experts allows fallback even when !win_direct");
    }

    // Every single negative guard rejects BOTH Case A and Case B.
    for (int mode = 0; mode < 2; ++mode) {
        auto mk = [&]() {
            WinMirrorFallbackInput in = make_base();
            if (mode == 0) {
                in.ram_experts_mib = 8192;
                in.soft_mmap = true;
            } else {
                in.full_mirror_fit_failed = true;
            }
            return in;
        };
        expect(should_win_mirror_fallback_to_bulk_pin(mk()), "negative-guard baseline active");

        { auto in = mk(); in.is_windows = false; expect(!should_win_mirror_fallback_to_bulk_pin(in), "Linux rejected"); }
        { auto in = mk(); in.is_sycl = true; expect(!should_win_mirror_fallback_to_bulk_pin(in), "SYCL rejected"); }
        { auto in = mk(); in.mirror_off = true; expect(!should_win_mirror_fallback_to_bulk_pin(in), "mirror_off (MIRROR=0 or win_mirror_default=0) rejected"); }
        { auto in = mk(); in.unified = false; expect(!should_win_mirror_fallback_to_bulk_pin(in), "!unified rejected"); }
        { auto in = mk(); in.pool = true; expect(!should_win_mirror_fallback_to_bulk_pin(in), "pool active rejected"); }
        { auto in = mk(); in.bounded_pinned = true; expect(!should_win_mirror_fallback_to_bulk_pin(in), "bounded_pinned rejected"); }
        { auto in = mk(); in.moe_tiles = false; expect(!should_win_mirror_fallback_to_bulk_pin(in), "!moe_tiles rejected"); }
        { auto in = mk(); in.stage = false; expect(!should_win_mirror_fallback_to_bulk_pin(in), "!stage rejected"); }
        { auto in = mk(); in.all_cached = true; expect(!should_win_mirror_fallback_to_bulk_pin(in), "all_cached rejected"); }
        { auto in = mk(); in.split = true; expect(!should_win_mirror_fallback_to_bulk_pin(in), "split rejected"); }
        { auto in = mk(); in.n_trade = 0; expect(!should_win_mirror_fallback_to_bulk_pin(in), "n_trade == 0 rejected"); }
        { auto in = mk(); in.cold_lut_active = true; expect(!should_win_mirror_fallback_to_bulk_pin(in), "cold_lut_active rejected"); }
        { auto in = mk(); in.bulk_pin_env_off = true; expect(!should_win_mirror_fallback_to_bulk_pin(in), "STRATA_POLY_BULK_PIN_MIRROR=0 rejected"); }
        { auto in = mk(); in.win_direct = false; expect(!should_win_mirror_fallback_to_bulk_pin(in), "STRATA_POLY_WIN_DIRECT=0 rejected"); }
    }

    // 3. clamp_bulk_pin_cap_to_wddm(): WDDM pinned-RAM cliff guard with pre_pinned_bytes.
    {
        constexpr uint64_t kMiB = uint64_t(1) << 20;
        constexpr uint64_t kGiB = uint64_t(1) << 30;
        constexpr uint64_t kWin31_7G = uint64_t(32461) * kMiB;   // 31.7 GiB physical RAM on 32 GiB Windows host

        // 32 GiB standard (pre_pinned = 1 GiB): win_wddm_cap ~= 12.51 GiB > 10.0 GiB > 8.5 GiB -> unchanged.
        const size_t wddm_32_std = win_wddm_mirror_pinned_cap_bytes(
            32 * kGiB, 1 * kGiB, /*is_win_wddm=*/true, /*is_uma=*/false, /*auto_win_persist=*/false);
        expect(wddm_32_std > 10 * kGiB, "32 GiB standard pre_pinned=1G has WDDM cap > 10 GiB");
        expect(clamp_bulk_pin_cap_to_wddm(8704 * kMiB, wddm_32_std, 0) == 8704 * kMiB,
               "32 GiB standard 8.5 GiB cap unchanged by WDDM clamp");
        expect(clamp_bulk_pin_cap_to_wddm(10240 * kMiB, wddm_32_std, 0) == 10240 * kMiB,
               "32 GiB standard 10.0 GiB tiered cap unchanged by WDDM clamp");

        // 31.7 GiB with 8 GiB pre_pinned (e.g. BasinKV / large FP16 host-KV):
        // 43% of 31.7 GiB (~13.63 GiB) - (8.0 + 0.25 GiB) = ~5.38 GiB (< 8.5 GiB) -> clamped to ~5.38 GiB.
        const size_t wddm_317_hi = win_wddm_mirror_pinned_cap_bytes(
            kWin31_7G, 8 * kGiB, /*is_win_wddm=*/true, /*is_uma=*/false, /*auto_win_persist=*/false);
        expect(wddm_317_hi > uint64_t(5480) * kMiB && wddm_317_hi < uint64_t(5540) * kMiB,
               "31.7 GiB + 8 GiB pre_pinned -> WDDM cap ~5.38 GiB");
        expect(clamp_bulk_pin_cap_to_wddm(8704 * kMiB, wddm_317_hi, 0) == wddm_317_hi,
               "31.7 GiB + 8 GiB pre_pinned clamps 8.5 GiB cap to ~5.38 GiB");

        // 16 GiB with 3 GiB pre_pinned:
        // 43% of 16 GiB (6.88 GiB) - (3.0 + 0.25 GiB) = 3.63 GiB (< 27% = 4.32 GiB) -> clamped to ~3.63 GiB.
        const size_t wddm_16_3g = win_wddm_mirror_pinned_cap_bytes(
            16 * kGiB, 3 * kGiB, /*is_win_wddm=*/true, /*is_uma=*/false, /*auto_win_persist=*/false);
        const size_t cap_16_auto = bulk_pin_mirror_cap_bytes_for(16 * kGiB, 12 * kGiB, false, true, 0);
        expect(wddm_16_3g > uint64_t(3680) * kMiB && wddm_16_3g < uint64_t(3750) * kMiB,
               "16 GiB + 3 GiB pre_pinned -> WDDM cap ~3.63 GiB");
        expect(clamp_bulk_pin_cap_to_wddm(cap_16_auto, wddm_16_3g, 0) == wddm_16_3g,
               "16 GiB + 3 GiB pre_pinned clamps 4.32 GiB cap to ~3.63 GiB");

        // Explicit override_mib > 0 bypasses WDDM clamp.
        expect(clamp_bulk_pin_cap_to_wddm(10240 * kMiB, wddm_317_hi, 10240) == 10240 * kMiB,
               "explicit STRATA_POLY_BULK_PIN_CAP_MIB bypasses WDDM clamp");

        // Non-WDDM / UMA returns SIZE_MAX -> cap unchanged; exhausted WDDM cap (0) clamps cleanly to 0.
        const size_t uma_cap = win_wddm_mirror_pinned_cap_bytes(
            32 * kGiB, 8 * kGiB, /*is_win_wddm=*/false, /*is_uma=*/true, /*auto_win_persist=*/false);
        expect(clamp_bulk_pin_cap_to_wddm(8704 * kMiB, uma_cap, 0) == 8704 * kMiB,
               "non-WDDM / UMA leaves cap unchanged");
        expect(clamp_bulk_pin_cap_to_wddm(8704 * kMiB, 0, 0) == 0,
               "exhausted WDDM cap clamps cleanly to 0");
    }

    // 4. bulk_pin_mirror_min_useful_cap_bytes(): prevents sub-512 MiB slivers (and <80% non-whitelisted fallback).
    {
        constexpr size_t kMiB = size_t(1) << 20;
        constexpr size_t kGiB = size_t(1) << 30;
        expect(bulk_pin_mirror_min_useful_cap_bytes(0, 0) == 0, "min_useful_cap(0) == 0");
        expect(bulk_pin_mirror_min_useful_cap_bytes(0, 0, true) == 0, "min_useful_cap(0, fallback) == 0");
        expect(bulk_pin_mirror_min_useful_cap_bytes(200 * kMiB, 0) == 200 * kMiB,
               "min_useful_cap(200 MiB) == 200 MiB (small outside set)");
        expect(bulk_pin_mirror_min_useful_cap_bytes(200 * kMiB, 0, true) == 200 * kMiB,
               "min_useful_cap(200 MiB, fallback) == 200 MiB");
        expect(bulk_pin_mirror_min_useful_cap_bytes(512 * kMiB, 0) == 512 * kMiB,
               "min_useful_cap(512 MiB) == 512 MiB");
        expect(bulk_pin_mirror_min_useful_cap_bytes(16 * kGiB, 0) == 512 * kMiB,
               "min_useful_cap(16 GiB, whitelisted) == 512 MiB");
        expect(64 * kMiB < bulk_pin_mirror_min_useful_cap_bytes(16 * kGiB, 0),
               "64 MiB sliver rejected under 512 MiB minimum useful cap");
        expect(774 * kMiB >= bulk_pin_mirror_min_useful_cap_bytes(16 * kGiB, 0),
               "774 MiB partial mirror clears 512 MiB minimum useful cap");

        // Non-whitelisted partial fallback requires >= 80% coverage of outside_bytes.
        const size_t out_12_2g = size_t(12493) * kMiB;  // ~12.2 GiB
        const size_t min_12_2g_wl = bulk_pin_mirror_min_useful_cap_bytes(out_12_2g, 0, false);
        const size_t min_12_2g_fb = bulk_pin_mirror_min_useful_cap_bytes(out_12_2g, 0, true);
        expect(min_12_2g_wl == 512 * kMiB, "12.2 GiB outside whitelisted floor stays 512 MiB");
        expect(min_12_2g_fb > size_t(9990) * kMiB && min_12_2g_fb < size_t(10000) * kMiB,
               "12.2 GiB outside partial fallback floor is 80% (~9.76 GiB)");
        expect(size_t(7373) * kMiB < min_12_2g_fb, "7.2 GiB (59%) rejected on 12.2 GiB partial fallback");
        expect(size_t(10035) * kMiB >= min_12_2g_fb, "9.8 GiB (80.3%) passes on 12.2 GiB partial fallback");

        const size_t min_10g_fb = bulk_pin_mirror_min_useful_cap_bytes(10 * kGiB, 0, true);
        expect(min_10g_fb == 8 * kGiB, "10.0 GiB outside partial fallback floor == 8.0 GiB (80%)");
        expect(size_t(8704) * kMiB >= min_10g_fb, "8.5 GiB (85%) passes on 10.0 GiB partial fallback");

        // Explicit override_mib > 0 bypasses both whitelisted and fallback minimums.
        expect(bulk_pin_mirror_min_useful_cap_bytes(16 * kGiB, 64, false) == 0,
               "explicit override_mib > 0 bypasses whitelisted minimum useful cap");
        expect(bulk_pin_mirror_min_useful_cap_bytes(16 * kGiB, 64, true) == 0,
               "explicit override_mib > 0 bypasses partial fallback 80% minimum cap");
        expect(bulk_pin_mirror_min_useful_cap_bytes(200 * kMiB, 128, true) == 0,
               "explicit override_mib > 0 bypasses minimum useful cap for small outside set");

        // Overflow safety at SIZE_MAX.
        constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
        const size_t max_fb = bulk_pin_mirror_min_useful_cap_bytes(kMaxSz, 0, true);
        expect(max_fb == (kMaxSz / 5u) * 4u && max_fb < kMaxSz,
               "SIZE_MAX outside partial fallback 80% calculation is overflow-safe");
    }

    // 5. win_dual_ram_budget_bytes() & bulk_pin_mirror_cap_bytes_for() dual phys + commit headroom.
    {
        constexpr uint64_t kMiB = uint64_t(1) << 20;
        constexpr uint64_t kGiB = uint64_t(1) << 30;
        constexpr uint64_t kWin31_7G = uint64_t(32461) * kMiB;

        // phys_headroom <= 4 GiB: byte-identical to min(avail_phys, avail_commit) - phys_headroom.
        expect(win_dual_ram_budget_bytes(18 * kGiB, 11 * kGiB, 4 * kGiB) == 7 * kGiB,
               "dual budget floor=4G: byte-identical to min(phys, commit) - 4G");
        expect(win_dual_ram_budget_bytes(10 * kGiB, 15 * kGiB, 4 * kGiB) == 6 * kGiB,
               "dual budget floor=4G (phys-bound): phys - 4G");
        expect(win_dual_ram_budget_bytes(18 * kGiB, 5 * kGiB, 2 * kGiB) == 3 * kGiB,
               "dual budget floor=2G < 4G: eff_commit_headroom == 2G");

        // 32 GiB Windows 8 GB VRAM with floor=7.5 GiB: avail_phys=18.5G, avail_commit=10.9G -> 6.9 GiB (fits 6.1G full mirror).
        const uint64_t b_8g = win_dual_ram_budget_bytes(
            uint64_t(18944) * kMiB, uint64_t(11162) * kMiB, uint64_t(7680) * kMiB);
        expect(b_8g == uint64_t(11162 - 4096) * kMiB && b_8g > uint64_t(6246) * kMiB,
               "dual budget 32G/8G VRAM @7.5G floor: 6.9 GiB fits 6.1 GiB full mirror");

        // 32 GiB Windows 12 GB VRAM with floor=7.5 GiB: avail_phys=19.5G, avail_commit=12.5G -> 8.5 GiB (fits 7.5G full mirror).
        const uint64_t b_12g = win_dual_ram_budget_bytes(
            uint64_t(19968) * kMiB, uint64_t(12800) * kMiB, uint64_t(7680) * kMiB);
        expect(b_12g == uint64_t(8704) * kMiB && b_12g > uint64_t(7680) * kMiB,
               "dual budget 32G/12G VRAM @7.5G floor: 8.5 GiB fits 7.5 GiB full mirror");

        // Tight commit enforces 4 GiB commit floor; tight phys enforces 7.5 GiB phys floor.
        expect(win_dual_ram_budget_bytes(uint64_t(18944) * kMiB, 5 * kGiB, uint64_t(7680) * kMiB) == 1 * kGiB,
               "dual budget tight commit (5G): enforces 4 GiB commit floor -> 1 GiB");
        expect(win_dual_ram_budget_bytes(8 * kGiB, 15 * kGiB, uint64_t(7680) * kMiB) == uint64_t(512) * kMiB,
               "dual budget tight phys (8G): enforces 7.5 GiB phys floor -> 0.5 GiB");

        // Fail-closed / fallback / saturation edge cases.
        expect(win_dual_ram_budget_bytes(0, 15 * kGiB, 4 * kGiB) == 0, "dual budget avail_phys=0 fails closed");
        expect(win_dual_ram_budget_bytes(18 * kGiB, 0, uint64_t(7680) * kMiB) == uint64_t(10752) * kMiB,
               "dual budget avail_commit=0 uses phys_budget");
        expect(win_dual_ram_budget_bytes(18 * kGiB, 11 * kGiB, UINT64_MAX) == 0,
               "dual budget UINT64_MAX phys_headroom saturates to 0");
        expect(win_dual_ram_budget_bytes(18 * kGiB, 3 * kGiB, uint64_t(7680) * kMiB) == 0,
               "dual budget commit below 4G headroom clamps cleanly to 0");

        // bulk_pin_mirror_cap_bytes_for() with avail_commit_bytes > 0:
        // 1) Tiered oversize (avail_phys=18.5G, avail_commit=9.7G, floor=7.5G, ple_direct=true, outside=17.3G) -> 5.7 GiB.
        const size_t cap_oversize_dual = bulk_pin_mirror_cap_bytes_for(
            kWin31_7G, uint64_t(18944) * kMiB, /*ple_direct=*/true, /*is_windows=*/true, 0,
            uint64_t(7680) * kMiB, uint64_t(17715) * kMiB, /*win_tiered_cold_cache=*/true,
            uint64_t(9933) * kMiB);
        expect(cap_oversize_dual == uint64_t(9933 - 4096) * kMiB,
               "dual bulk_pin cap tiered oversize (phys=18.5G, commit=9.7G, floor=7.5G) -> 5.7 GiB");

        // 2) Full-fit (avail_phys=18.5G, avail_commit=10.9G, floor=7.5G, outside=6.0G) -> 6.9 GiB >= 6.0 GiB.
        const size_t cap_full_dual = bulk_pin_mirror_cap_bytes_for(
            kWin31_7G, uint64_t(18944) * kMiB, /*ple_direct=*/false, /*is_windows=*/true, 0,
            uint64_t(7680) * kMiB, 6 * kGiB, /*win_tiered_cold_cache=*/false,
            uint64_t(11162) * kMiB);
        expect(cap_full_dual == uint64_t(11162 - 4096) * kMiB && cap_full_dual >= 6 * kGiB,
               "dual bulk_pin cap full-fit (phys=18.5G, commit=10.9G, floor=7.5G, outside=6G) -> 6.9 GiB");

        // 3) Low avail_commit=5.0G triggers partial reserve on avail_phys while capping <= 1.0 GiB.
        const size_t cap_commit_partial = bulk_pin_mirror_cap_bytes_for(
            kWin31_7G, 10 * kGiB, /*ple_direct=*/false, /*is_windows=*/true, 0,
            uint64_t(7680) * kMiB, uint64_t(1229) * kMiB, /*win_tiered_cold_cache=*/false,
            5 * kGiB);
        // avail_phys - reserve (8.5G) = 1.5G >= 1.2G, but commit_headroom (1.0G) < 1.2G forces partial_reserve (9.5G)
        // on avail_phys -> min(1.0G, 10.0G - 9.5G) = 0.5 GiB!
        expect(cap_commit_partial == uint64_t(512) * kMiB,
               "commit-induced partial mode applies partial_reserve to avail_phys (0.5 GiB)");
        const size_t cap_commit_bound = bulk_pin_mirror_cap_bytes_for(
            kWin31_7G, 11 * kGiB, /*ple_direct=*/false, /*is_windows=*/true, 0,
            uint64_t(7680) * kMiB, 6 * kGiB, /*win_tiered_cold_cache=*/false,
            5 * kGiB);
        expect(cap_commit_bound == 1 * kGiB, "commit-bound partial mode stays <= avail_commit - 4G (1.0 GiB)");
        expect(bulk_pin_mirror_cap_bytes_for(kWin31_7G, 18 * kGiB, false, true, 0, uint64_t(7680) * kMiB, 6 * kGiB,
                                             false, uint64_t(3584) * kMiB) == 0,
               "avail_commit <= 4G clamps cleanly to 0");

        // 4) avail_commit_bytes == 0 remains 100% byte-identical to 8-arg call.
        const size_t cap_legacy = bulk_pin_mirror_cap_bytes_for(
            kWin31_7G, uint64_t(16691) * kMiB, false, true, 0, uint64_t(7680) * kMiB, uint64_t(14131) * kMiB, false);
        const size_t cap_zero_commit = bulk_pin_mirror_cap_bytes_for(
            kWin31_7G, uint64_t(16691) * kMiB, false, true, 0, uint64_t(7680) * kMiB, uint64_t(14131) * kMiB, false, 0);
        expect(cap_zero_commit == cap_legacy, "avail_commit_bytes=0 is byte-identical to legacy call");
    }
}

}   // namespace

int main() {
    test_plan_iq3s_full_cold_plus_lent();
    test_plan_nvfp4_proportional_cap();
    test_plan_dedup_and_edge_cases();
    test_coalesce_runs();
    test_cold_lent_non_interleaving_and_ptr_sort();
    test_cap_and_env();
    test_plan_max_slabs_8_and_keep_prefix();
    test_cap_floor_and_partial_ws_reserve();
    test_hot_rank_cold_experts_and_plan_truncation();
    test_direct_bulk_swap_budget_and_unpinned_cap();
    test_resolve_swap_rank_thresholds();
    test_cuda_agg_loan_bytes_and_mirror_plan();
    test_win_tiered_cold_cache_cap_and_mapper_policy();
    test_win_tiered_ple_direct_floor_reserve();
    test_bulk_pin_kv_growth_margin_bytes();
    test_no_ple_table_exemption_cap();
    test_win_mirror_fallback_and_explicit_env_off();
    if (g_fail != 0) {
        std::fprintf(stderr, "poly_bulk_pin_mirror_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("poly_bulk_pin_mirror_test: ALL PASSED\n");
    return 0;
}
