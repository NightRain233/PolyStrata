// src/poly/muse_co_df2_plan_test.cpp - Host-only unit tests for plan_co_df2_entries()
// in muse_batch_df2_cuda.hpp (Track P5-C fair-share co-read DFlash2 tap allocation).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)

#define STRATA_MUSE_BATCH_DF2_PLAN_ONLY 1
#include "muse_batch_df2_cuda.hpp"

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));        \
            return 1;                                                                     \
        }                                                                                 \
    } while (0)

namespace {

struct TestEntry {
    int seq = -1;
    int64_t start_pos = 0;
    int64_t end_pos = 0;
    int64_t keep_start = 0;
    int64_t keep_n = 0;
    size_t row_base = 999999u;
};

TestEntry make_entry(int seq, int64_t start_pos, int64_t len) {
    TestEntry e{};
    e.seq = seq;
    e.start_pos = start_pos;
    e.end_pos = start_pos + len;
    e.keep_start = start_pos;
    e.keep_n = len;
    return e;
}

int check_invariants(const std::vector<TestEntry>& orig, const std::vector<TestEntry>& planned,
                     const strata::poly::muse_batch_df2_cuda_detail::CoDf2PlanResult& res,
                     size_t max_rows) {
    CHECK(res.kept_count <= orig.size(), "kept_count <= orig.size()");
    CHECK(res.total_rows <= max_rows, "total_rows <= max_rows");
    size_t expect_base = 0;
    for (size_t i = 0; i < res.kept_count; ++i) {
        const auto& o = orig[i];
        const auto& e = planned[i];
        CHECK(e.seq == o.seq, "seq preserved");
        CHECK(e.keep_n >= 1 && e.keep_n <= o.keep_n, "1 <= keep_n <= orig keep_n");
        CHECK(e.keep_start == e.end_pos - e.keep_n, "keep_start == end_pos - keep_n");
        CHECK(e.keep_start >= o.start_pos && e.end_pos == o.end_pos, "tail bounds inside original range");
        CHECK(e.row_base == expect_base, "row_base strictly contiguous");
        expect_base += static_cast<size_t>(e.keep_n);
    }
    CHECK(expect_base == res.total_rows, "total_rows equals sum of kept keep_n");
    return 0;
}

}  // namespace

int main() {
    using strata::poly::muse_batch_df2_cuda_detail::plan_co_df2_entries;

    // 1. sum_keep <= max_rows: full keep, identical to greedy regardless of fair_share.
    {
        const std::vector<TestEntry> orig = {
            make_entry(0, 100, 300),
            make_entry(1, 0, 500),
            make_entry(2, 50, 200),
        };
        for (bool fs : {false, true}) {
            auto v = orig;
            const auto res = plan_co_df2_entries(v, 1000u, fs);
            if (check_invariants(orig, v, res, 1000u) != 0) return 1;
            CHECK(res.kept_count == 3u && res.total_rows == 1000u, "exact fit keeps all 3");
            CHECK(!res.fair_shared, "exact fit must not set fair_shared");
            CHECK(res.min_keep_rows == 200u && res.max_keep_rows == 500u, "exact fit min/max");
            CHECK(v[0].keep_n == 300 && v[1].keep_n == 500 && v[2].keep_n == 200, "full lengths preserved");
            CHECK(v[0].row_base == 0u && v[1].row_base == 300u && v[2].row_base == 800u, "exact fit row_base");
        }
    }

    // 2. fair_share=false: greedy first-fit preserved.
    {
        const std::vector<TestEntry> orig = {
            make_entry(0, 0, 100),
            make_entry(1, 0, 100),
            make_entry(2, 0, 100),
            make_entry(3, 0, 100),
        };
        auto v = orig;
        const auto res = plan_co_df2_entries(v, 250u, /*fair_share=*/false);
        if (check_invariants(orig, v, res, 250u) != 0) return 1;
        CHECK(res.kept_count == 2u && res.total_rows == 200u, "greedy keeps first 2");
        CHECK(!res.fair_shared, "greedy must not set fair_shared");
        CHECK(v[2].seq == 2 && v[3].seq == 3, "dropped entries stay at tail for invalidation");
    }

    // 3. fair_share=true, uniform 8 x 2048 under max_rows=2184 -> exact 8 x 273 tail rows.
    {
        std::vector<TestEntry> orig;
        for (int s = 0; s < 8; ++s) {
            orig.push_back(make_entry(s, 14336 + s * 10, 2048));
        }
        auto v = orig;
        const auto res = plan_co_df2_entries(v, 2184u, /*fair_share=*/true);
        if (check_invariants(orig, v, res, 2184u) != 0) return 1;
        CHECK(res.kept_count == 8u && res.total_rows == 2184u, "uniform 8x2048 keeps all 8");
        CHECK(res.fair_shared && res.min_keep_rows == 273u && res.max_keep_rows == 273u, "exact 273 each");
        for (int s = 0; s < 8; ++s) {
            CHECK(v[s].keep_n == 273, "uniform keep_n == 273");
            CHECK(v[s].keep_start == v[s].end_pos - 273, "uniform tail keep_start");
            CHECK(v[s].row_base == static_cast<size_t>(s * 273), "uniform row_base");
        }
    }

    // 4. fair_share=true, skewed {100, 100, 2048, 2048} (and unsorted order) under max_rows=1000 -> {100, 100, 400, 400}.
    {
        const std::vector<TestEntry> orig = {
            make_entry(0, 0, 100),
            make_entry(1, 50, 100),
            make_entry(2, 1000, 2048),
            make_entry(3, 2000, 2048),
        };
        auto v = orig;
        const auto res = plan_co_df2_entries(v, 1000u, /*fair_share=*/true);
        if (check_invariants(orig, v, res, 1000u) != 0) return 1;
        CHECK(res.kept_count == 4u && res.total_rows == 1000u && res.fair_shared, "skewed keeps all 4");
        CHECK(res.min_keep_rows == 100u && res.max_keep_rows == 400u, "skewed min/max");
        CHECK(v[0].keep_n == 100 && v[1].keep_n == 100 && v[2].keep_n == 400 && v[3].keep_n == 400,
              "water-filling exact {100,100,400,400}");
    }
    {
        const std::vector<TestEntry> orig = {
            make_entry(0, 1000, 2048),
            make_entry(1, 0, 100),
            make_entry(2, 2000, 2048),
            make_entry(3, 50, 100),
        };
        auto v = orig;
        const auto res = plan_co_df2_entries(v, 1001u, /*fair_share=*/true);
        if (check_invariants(orig, v, res, 1001u) != 0) return 1;
        CHECK(res.kept_count == 4u && res.total_rows == 1001u && res.fair_shared, "unsorted remainder keeps all 4");
        CHECK(v[0].keep_n == 401 && v[1].keep_n == 100 && v[2].keep_n == 400 && v[3].keep_n == 100,
              "unsorted remainder gives +1 to first remaining entry");
    }

    // 5. fair_share=true, max_rows < n_seqs (max_rows=3, n_seqs=8) -> first 3 get 1 tail row, 5 dropped.
    {
        std::vector<TestEntry> orig;
        for (int s = 0; s < 8; ++s) {
            orig.push_back(make_entry(s, 500 * s, 2048));
        }
        auto v = orig;
        const auto res = plan_co_df2_entries(v, 3u, /*fair_share=*/true);
        if (check_invariants(orig, v, res, 3u) != 0) return 1;
        CHECK(res.kept_count == 3u && res.total_rows == 3u && res.fair_shared, "max_rows<n keeps 3");
        CHECK(res.min_keep_rows == 1u && res.max_keep_rows == 1u, "1 tail row each");
        for (int s = 0; s < 3; ++s) {
            CHECK(v[s].keep_n == 1 && v[s].keep_start == v[s].end_pos - 1, "tail row preserved");
        }
        for (int s = 3; s < 8; ++s) {
            CHECK(v[s].seq == s, "dropped tail slot preserved for invalidation");
        }
    }

    // 6. fair_share=true, max_rows == 0 -> 0 kept.
    {
        const std::vector<TestEntry> orig = {
            make_entry(0, 0, 128),
            make_entry(1, 0, 128),
        };
        auto v = orig;
        const auto res = plan_co_df2_entries(v, 0u, /*fair_share=*/true);
        if (check_invariants(orig, v, res, 0u) != 0) return 1;
        CHECK(res.kept_count == 0u && res.total_rows == 0u && !res.fair_shared, "max_rows==0 keeps 0");
    }

    // 7. Overflow safety on huge keep_n.
    {
        std::vector<TestEntry> orig;
        TestEntry a = make_entry(0, 0, std::numeric_limits<int64_t>::max() / 2);
        TestEntry b = make_entry(1, 0, std::numeric_limits<int64_t>::max() / 2);
        orig.push_back(a);
        orig.push_back(b);
        auto v = orig;
        const auto res = plan_co_df2_entries(v, 10u, /*fair_share=*/true);
        if (check_invariants(orig, v, res, 10u) != 0) return 1;
        CHECK(res.kept_count == 2u && res.total_rows == 10u && v[0].keep_n == 5 && v[1].keep_n == 5,
              "overflow-safe huge keep_n");
    }

    // 8. Empty entries.
    {
        std::vector<TestEntry> empty;
        const auto res = plan_co_df2_entries(empty, 100u, /*fair_share=*/true);
        CHECK(res.kept_count == 0u && res.total_rows == 0u && !res.fair_shared, "empty entries");
    }

    // 9. max_rows < n with zero-length entries mixed with positive entries:
    //    positive entries must not be starved and dropped entries stay at [kept_count, orig_size).
    {
        auto v = std::vector<TestEntry>{
            make_entry(0, 0, 0),
            make_entry(1, 200, 100),
            make_entry(2, 400, 100),
        };
        const auto res = plan_co_df2_entries(v, 2u, /*fair_share=*/true);
        CHECK(res.kept_count == 2u && res.total_rows == 2u && res.fair_shared, "zero-entry must not starve positives");
        CHECK(res.min_keep_rows == 1u && res.max_keep_rows == 1u, "kept positive min/max == 1");
        CHECK(v[0].seq == 1 && v[0].keep_n == 1 && v[0].keep_start == 299 && v[0].row_base == 0u,
              "seq 1 kept with tail row");
        CHECK(v[1].seq == 2 && v[1].keep_n == 1 && v[1].keep_start == 499 && v[1].row_base == 1u,
              "seq 2 kept with tail row");
        CHECK(v[2].seq == 0, "zero-length seq 0 moved to tail for invalidation");
    }
    {
        auto v = std::vector<TestEntry>{
            make_entry(0, 0, 0),
            make_entry(1, 200, 100),
            make_entry(2, 400, 100),
            make_entry(3, 600, 100),
        };
        const auto res = plan_co_df2_entries(v, 2u, /*fair_share=*/true);
        CHECK(res.kept_count == 2u && res.total_rows == 2u && res.fair_shared, "mixed 4-entry keeps 2 positives");
        CHECK(res.min_keep_rows == 1u && res.max_keep_rows == 1u, "mixed 4-entry min/max == 1");
        CHECK(v[0].seq == 1 && v[1].seq == 2 && v[2].seq == 3 && v[3].seq == 0,
              "stable_partition preserves lead-first order and leaves dropped at tail");
        CHECK(v[0].keep_n == 1 && v[0].keep_start == 299 && v[0].row_base == 0u, "seq 1 tail row");
        CHECK(v[1].keep_n == 1 && v[1].keep_start == 499 && v[1].row_base == 1u, "seq 2 tail row");
    }

    // 10. Exact sum_keep == max_rows + 1 boundary.
    {
        const std::vector<TestEntry> orig = {
            make_entry(0, 10, 500),
            make_entry(1, 20, 500),
        };
        {
            auto vg = orig;
            const auto rg = plan_co_df2_entries(vg, 999u, /*fair_share=*/false);
            if (check_invariants(orig, vg, rg, 999u) != 0) return 1;
            CHECK(rg.kept_count == 1u && rg.total_rows == 500u && !rg.fair_shared,
                  "greedy at sum_keep == max_rows + 1 drops second seq");
            CHECK(vg[1].seq == 1, "greedy dropped seq 1 stays at tail");
        }
        {
            auto vf = orig;
            const auto rf = plan_co_df2_entries(vf, 999u, /*fair_share=*/true);
            if (check_invariants(orig, vf, rf, 999u) != 0) return 1;
            CHECK(rf.kept_count == 2u && rf.total_rows == 999u && rf.fair_shared,
                  "fair-share at sum_keep == max_rows + 1 keeps both");
            CHECK(rf.min_keep_rows == 499u && rf.max_keep_rows == 500u, "boundary min/max 499..500");
            CHECK(vf[0].keep_n == 500 && vf[0].keep_start == 10 && vf[0].row_base == 0u, "seq 0 gets +1 remainder");
            CHECK(vf[1].keep_n == 499 && vf[1].keep_start == 21 && vf[1].row_base == 500u, "seq 1 keeps last 499 rows");
        }
    }

    std::printf("PASS muse_co_df2_plan_test\n");
    return 0;
}

#else
int main() {
    std::printf("SKIP muse_co_df2_plan_test (non-CUDA backend)\n");
    return 0;
}
#endif
