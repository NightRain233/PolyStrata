// src/poly/mirror_dma_coalesce_test.cpp - standalone CPU unit tests for mirror_of_ DMA run coalescing
// and mirror-pointer expert sorting (mirror_dma_coalesce.hpp).
#include "mirror_dma_coalesce.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace strata::poly;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
            ++g_fail;                                                                                 \
        }                                                                                             \
    } while (0)

void test_empty_and_null_inputs() {
    std::vector<MirrorDmaRun> runs = {{9, 9, nullptr}};
    std::vector<int> missing = {42};
    const uint8_t* ptrs[2] = {nullptr, nullptr};

    coalesce_mirror_dma_runs(nullptr, 4, 64, ptrs, 2, runs, &missing);
    CHECK(runs.empty());
    CHECK(missing.empty());

    const int32_t ex[2] = {0, 1};
    runs.push_back({1, 1, nullptr});
    missing.push_back(7);
    coalesce_mirror_dma_runs(ex, 0, 64, ptrs, 2, runs, &missing);
    CHECK(runs.empty());
    CHECK(missing.empty());

    coalesce_mirror_dma_runs(ex, -3, 64, ptrs, 2, runs, &missing);
    CHECK(runs.empty());
    CHECK(missing.empty());

    // layer_ptrs == nullptr marks all experts missing without crashing (and tolerates missing_out == nullptr).
    coalesce_mirror_dma_runs(ex, 2, 64, nullptr, 2, runs, &missing);
    CHECK(runs.empty());
    CHECK((missing == std::vector<int>{0, 1}));
    coalesce_mirror_dma_runs(ex, 2, 64, nullptr, 2, runs, nullptr);
    CHECK(runs.empty());
}

void test_single_and_full_contiguous_runs() {
    constexpr size_t kStride = 256;
    std::vector<uint8_t> slab(8 * kStride, 0);
    std::vector<const uint8_t*> ptrs(8, nullptr);
    for (int i = 0; i < 8; ++i) ptrs[(size_t) i] = slab.data() + (size_t) i * kStride;

    std::vector<MirrorDmaRun> runs;
    std::vector<int> missing;

    // Single mirrored expert
    const int32_t one_m[1] = {3};
    coalesce_mirror_dma_runs(one_m, 1, kStride, ptrs.data(), 8, runs, &missing);
    CHECK(missing.empty());
    CHECK(runs.size() == 1);
    CHECK(runs[0].j0 == 0 && runs[0].count == 1 && runs[0].src == ptrs[3]);

    // Single unmirrored expert
    ptrs[5] = nullptr;
    const int32_t one_u[1] = {5};
    coalesce_mirror_dma_runs(one_u, 1, kStride, ptrs.data(), 8, runs, &missing);
    CHECK(runs.empty());
    CHECK((missing == std::vector<int>{0}));

    // Full contiguous run across all 8 slots
    ptrs[5] = slab.data() + 5 * kStride;
    const int32_t all8[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    coalesce_mirror_dma_runs(all8, 8, kStride, ptrs.data(), 8, runs, &missing);
    CHECK(missing.empty());
    CHECK(runs.size() == 1);
    CHECK(runs[0].j0 == 0 && runs[0].count == 8 && runs[0].src == ptrs[0]);

    // mirror_stride == 0 disables coalescing -> 8 singleton runs
    coalesce_mirror_dma_runs(all8, 8, 0, ptrs.data(), 8, runs, &missing);
    CHECK(missing.empty());
    CHECK(runs.size() == 8);
    for (int j = 0; j < 8; ++j) {
        CHECK(runs[(size_t) j].j0 == j);
        CHECK(runs[(size_t) j].count == 1);
        CHECK(runs[(size_t) j].src == ptrs[(size_t) j]);
    }
}

void test_mixed_gaps_missing_stride_and_order() {
    constexpr size_t kStride = 128;
    std::vector<uint8_t> slab(20 * kStride, 0);
    std::vector<const uint8_t*> ptrs(12, nullptr);
    // Run A: experts 0,1,2 contiguous at slots 0,1,2
    ptrs[0] = slab.data() + 0 * kStride;
    ptrs[1] = slab.data() + 1 * kStride;
    ptrs[2] = slab.data() + 2 * kStride;
    // Expert 3: unmirrored (nullptr)
    ptrs[3] = nullptr;
    // Run B: experts 4,5 contiguous at slots 4,5 (gap after slot 2)
    ptrs[4] = slab.data() + 4 * kStride;
    ptrs[5] = slab.data() + 5 * kStride;
    // Expert 6: wrong stride (+1.5 * kStride from slot 5)
    ptrs[6] = slab.data() + 6 * kStride + 64;
    // Experts 7,8: reversed order (slot 12 then slot 11)
    ptrs[7] = slab.data() + 12 * kStride;
    ptrs[8] = slab.data() + 11 * kStride;
    // Experts 9,10: contiguous at slots 15,16
    ptrs[9] = slab.data() + 15 * kStride;
    ptrs[10] = slab.data() + 16 * kStride;
    // Expert 11: duplicate address of expert 10
    ptrs[11] = slab.data() + 16 * kStride;

    // Include out-of-range expert IDs (-1 and 12) and check j-contiguity break across missing experts.
    const int32_t experts[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, -1, 9, 10, 11, 12};
    const int m = static_cast<int>(sizeof(experts) / sizeof(experts[0]));

    std::vector<MirrorDmaRun> runs;
    std::vector<int> missing;
    coalesce_mirror_dma_runs(experts, m, kStride, ptrs.data(), 12, runs, &missing);

    CHECK((missing == std::vector<int>{3, 9, 13}));
    CHECK(runs.size() == 7);
    CHECK(runs[0].j0 == 0 && runs[0].count == 3 && runs[0].src == ptrs[0]);   // {0,1,2}
    CHECK(runs[1].j0 == 4 && runs[1].count == 2 && runs[1].src == ptrs[4]);   // {4,5}
    CHECK(runs[2].j0 == 6 && runs[2].count == 1 && runs[2].src == ptrs[6]);   // wrong stride
    CHECK(runs[3].j0 == 7 && runs[3].count == 1 && runs[3].src == ptrs[7]);   // slot 12
    CHECK(runs[4].j0 == 8 && runs[4].count == 1 && runs[4].src == ptrs[8]);   // reversed (slot 11 < 12)
    CHECK(runs[5].j0 == 10 && runs[5].count == 2 && runs[5].src == ptrs[9]);  // {9,10}
    CHECK(runs[6].j0 == 12 && runs[6].count == 1 && runs[6].src == ptrs[11]); // duplicate address does not merge

    // Even when pointers would match +2*stride across a missing expert at j=1, j-contiguity prevents merging.
    ptrs[0] = slab.data() + 0 * kStride;
    ptrs[1] = nullptr;
    ptrs[2] = slab.data() + 1 * kStride;
    const int32_t split_by_missing[] = {0, 1, 2};
    coalesce_mirror_dma_runs(split_by_missing, 3, kStride, ptrs.data(), 12, runs, &missing);
    CHECK((missing == std::vector<int>{1}));
    CHECK(runs.size() == 2);
    CHECK(runs[0].j0 == 0 && runs[0].count == 1 && runs[0].src == ptrs[0]);
    CHECK(runs[1].j0 == 2 && runs[1].count == 1 && runs[1].src == ptrs[2]);
}

void test_overflow_safety() {
    // Huge mirror_stride near SIZE_MAX must not wrap back.count * mirror_stride.
    constexpr size_t kHugeStride = (std::numeric_limits<size_t>::max() / 2u) + 64u;
    uint8_t dummy[8] = {};
    const uint8_t* ptrs[3] = {&dummy[0], &dummy[1], &dummy[2]};
    const int32_t ex[3] = {0, 1, 2};
    std::vector<MirrorDmaRun> runs;
    std::vector<int> missing;
    coalesce_mirror_dma_runs(ex, 3, kHugeStride, ptrs, 3, runs, &missing);
    CHECK(missing.empty());
    CHECK(runs.size() == 3);
    for (int j = 0; j < 3; ++j) {
        CHECK(runs[(size_t) j].j0 == j && runs[(size_t) j].count == 1 && runs[(size_t) j].src == ptrs[j]);
    }
}

void test_sort_experts_by_mirror_ptr_and_half_split() {
    constexpr size_t kStride = 64;
    std::vector<uint8_t> slab(16 * kStride, 0);
    std::vector<const uint8_t*> ptrs(10, nullptr);
    // Assign scrambled mirror slots and multiple nulls + equal-address tie-break
    ptrs[0] = nullptr;
    ptrs[1] = slab.data() + 7 * kStride;
    ptrs[2] = slab.data() + 2 * kStride;
    ptrs[3] = nullptr;
    ptrs[4] = slab.data() + 3 * kStride;
    ptrs[5] = slab.data() + 2 * kStride;  // same address as expert 2 (tie-break: 2 before 5)
    ptrs[6] = slab.data() + 0 * kStride;
    ptrs[7] = slab.data() + 1 * kStride;
    ptrs[8] = nullptr;
    ptrs[9] = slab.data() + 8 * kStride;

    // Full sort: mirrored ascending address (tie-break ascending ID), nulls last ascending ID
    std::vector<int32_t> full = {8, 9, 0, 5, 1, 3, 2, 4, 7, 6};
    sort_experts_by_mirror_ptr(full.data(), full.data() + full.size(), ptrs.data(), 10);
    const std::vector<int32_t> want_full = {6, 7, 2, 5, 4, 1, 9, 0, 3, 8};
    CHECK(full == want_full);

    // Out-of-range IDs sort with nulls (address 0), ascending ID order
    std::vector<int32_t> oor = {12, 6, -2, 0, 7};
    sort_experts_by_mirror_ptr(oor.data(), oor.data() + oor.size(), ptrs.data(), 10);
    const std::vector<int32_t> want_oor = {6, 7, -2, 0, 12};
    CHECK(oor == want_oor);

    // Empty / null-range no-ops
    sort_experts_by_mirror_ptr(nullptr, nullptr, ptrs.data(), 10);
    sort_experts_by_mirror_ptr(full.data(), full.data(), ptrs.data(), 10);

    // Half-0 / Half-1 priority split preservation: sorting each half independently preserves membership
    // of Half 0 vs Half 1 while coalescing contiguous mirror runs inside each half.
    std::vector<int32_t> ahead = {
        /* Half 0 (prioritized hot uncached): */ 4, 0, 7, 6,
        /* Half 1 (next hottest):             */ 9, 3, 1, 2,
    };
    const size_t half = 4;
    sort_experts_by_mirror_ptr(ahead.data(), ahead.data() + half, ptrs.data(), 10);
    sort_experts_by_mirror_ptr(ahead.data() + half, ahead.data() + ahead.size(), ptrs.data(), 10);
    const std::vector<int32_t> want_ahead = {
        /* Half 0 sorted by ptr: */ 6, 7, 4, 0,
        /* Half 1 sorted by ptr: */ 2, 1, 9, 3,
    };
    CHECK(ahead == want_ahead);

    // Verify Half 0 coalesces {6,7} into one 2-expert run and keeps {4} + missing {0}
    std::vector<MirrorDmaRun> runs;
    std::vector<int> missing;
    coalesce_mirror_dma_runs(ahead.data(), (int) half, kStride, ptrs.data(), 10, runs, &missing);
    CHECK(runs.size() == 2);
    CHECK(runs[0].j0 == 0 && runs[0].count == 2 && runs[0].src == ptrs[6]);
    CHECK(runs[1].j0 == 2 && runs[1].count == 1 && runs[1].src == ptrs[4]);
    CHECK((missing == std::vector<int>{3}));

    // Verify Half 1 coalesces {1,9} (slots 7,8) into one 2-expert run and keeps {2} + missing {3}
    coalesce_mirror_dma_runs(ahead.data() + half, (int) half, kStride, ptrs.data(), 10, runs, &missing);
    CHECK(runs.size() == 2);
    CHECK(runs[0].j0 == 0 && runs[0].count == 1 && runs[0].src == ptrs[2]);
    CHECK(runs[1].j0 == 1 && runs[1].count == 2 && runs[1].src == ptrs[1]);
    CHECK((missing == std::vector<int>{3}));
}

void test_adjacent_slab_boundary_split() {
    constexpr size_t kStride = 128;
    std::vector<uint8_t> buf(6 * kStride, 0);
    // Two separate registration slabs that happen to land at directly adjacent virtual addresses:
    // slab 0: [buf, buf + 2*S), slab 1: [buf + 2*S, buf + 4*S)
    const MirrorSlabRange slabs[2] = {
        {buf.data(), 2 * kStride},
        {buf.data() + 2 * kStride, 2 * kStride},
    };
    const uint8_t* ptrs[6] = {
        buf.data() + 0 * kStride,  // slab 0 slot 0
        buf.data() + 1 * kStride,  // slab 0 slot 1
        buf.data() + 2 * kStride,  // slab 1 slot 0 (virtually adjacent to slab 0!)
        buf.data() + 3 * kStride,  // slab 1 slot 1
        buf.data() + 4 * kStride,  // outside both slabs (unregistered)
        buf.data() + 5 * kStride,  // outside both slabs (unregistered)
    };
    const int32_t ex4[4] = {0, 1, 2, 3};
    std::vector<MirrorDmaRun> runs;
    std::vector<int> missing;

    // Without slab table, 4 contiguous slots merge into 1 run (default behavior preserved).
    coalesce_mirror_dma_runs(ex4, 4, kStride, ptrs, 6, runs, &missing);
    CHECK(missing.empty());
    CHECK(runs.size() == 1);
    CHECK(runs[0].j0 == 0 && runs[0].count == 4 && runs[0].src == ptrs[0]);

    // With slab table, the adjacent slab boundary splits cleanly into two count=2 runs.
    coalesce_mirror_dma_runs(ex4, 4, kStride, ptrs, 6, runs, &missing, slabs, 2);
    CHECK(missing.empty());
    CHECK(runs.size() == 2);
    CHECK(runs[0].j0 == 0 && runs[0].count == 2 && runs[0].src == ptrs[0]);
    CHECK(runs[1].j0 == 2 && runs[1].count == 2 && runs[1].src == ptrs[2]);

    // Pointers outside all registered slabs never coalesce together (even if contiguous).
    const int32_t ex6[6] = {0, 1, 2, 3, 4, 5};
    coalesce_mirror_dma_runs(ex6, 6, kStride, ptrs, 6, runs, &missing, slabs, 2);
    CHECK(missing.empty());
    CHECK(runs.size() == 4);
    CHECK(runs[0].j0 == 0 && runs[0].count == 2 && runs[0].src == ptrs[0]);
    CHECK(runs[1].j0 == 2 && runs[1].count == 2 && runs[1].src == ptrs[2]);
    CHECK(runs[2].j0 == 4 && runs[2].count == 1 && runs[2].src == ptrs[4]);
    CHECK(runs[3].j0 == 5 && runs[3].count == 1 && runs[3].src == ptrs[5]);
}

}  // namespace

int main() {
    test_empty_and_null_inputs();
    test_single_and_full_contiguous_runs();
    test_mixed_gaps_missing_stride_and_order();
    test_overflow_safety();
    test_sort_experts_by_mirror_ptr_and_half_split();
    test_adjacent_slab_boundary_split();
    if (g_fail != 0) {
        std::fprintf(stderr, "poly_mirror_dma_coalesce_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("poly_mirror_dma_coalesce_test: PASS\n");
    return 0;
}
