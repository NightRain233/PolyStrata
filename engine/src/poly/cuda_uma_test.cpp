// src/poly/cuda_uma_test.cpp - Pure host unit tests for Linux CUDA integrated UMA span merging,
// protected-range exclusion (tok_embd_ protection), and inward page alignment.
#include "cuda_uma.hpp"

#include <cstddef>
#include <cstdio>
#include <limits>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void test_merge_raw_spans() {
    using namespace strata::poly;

    check(merge_raw_spans({}).empty(), "empty raw spans -> empty");
    check(merge_raw_spans({{100, 100}, {200, 150}}).empty(), "empty/inverted raw spans dropped");

    const auto m = merge_raw_spans({{50, 90}, {10, 30}, {30, 50}, {100, 120}, {110, 150}});
    check(m.size() == 2 && m[0].first == 10 && m[0].second == 90 && m[1].first == 100 && m[1].second == 150,
          "unsorted adjacent and overlapping raw spans merge cleanly");
}

void test_subtract_protected_spans() {
    using namespace strata::poly;

    const std::vector<std::pair<size_t, size_t>> base = {{0, 1000}, {2000, 3000}};

    // No protected intervals -> unchanged.
    check(subtract_protected_spans(base, {}) == base, "empty protected leaves spans unchanged");

    // Disjoint protected intervals -> unchanged.
    check(subtract_protected_spans(base, {{1100, 1900}, {3500, 4000}}) == base,
          "disjoint protected leaves spans unchanged");

    // Protected split in the middle + edge trims + unsorted overlapping protected spans.
    const auto res = subtract_protected_spans(
        base, {{200, 300}, {250, 400}, {1900, 2200}, {2800, 3100}});
    check(res.size() == 3 &&
              res[0].first == 0 && res[0].second == 200 &&
              res[1].first == 400 && res[1].second == 1000 &&
              res[2].first == 2200 && res[2].second == 2800,
          "protected spans split interior and trim boundaries accurately");

    // Protected covering all uploaded spans -> empty.
    check(subtract_protected_spans(base, {{0, 5000}}).empty(),
          "full-coverage protected range removes all spans");
}

void test_merge_and_page_align_inward() {
    using namespace strata::poly;

    // Empty / invalid inputs.
    check(merge_and_page_align_inward({}, 4096).empty(), "empty intervals -> empty");
    check(merge_and_page_align_inward({{0, 65536}}, 0).empty(), "page_size==0 -> empty");
    check(merge_and_page_align_inward({{8192, 8192}, {16384, 4096}}, 4096).empty(),
          "empty/inverted raw intervals skipped");

    // 64 KiB ARM64 page size: 3 contiguous cached experts [0, 40K), [40K, 80K), [80K, 128K).
    // Rounding BEFORE merge would lose all 128 KiB; merging BEFORE rounding evicts 100% ([0, 128K)).
    constexpr size_t kPage64K = 65536;
    constexpr size_t k40K = 40960;
    {
        const auto res = merge_and_page_align_inward({{k40K, 2 * k40K}, {0, k40K}, {2 * k40K, 2 * kPage64K}}, kPage64K);
        check(res.size() == 1 && res[0].first == 0 && res[0].second == 2 * kPage64K,
              "64 KiB pages: contiguous unsorted raw spans merge into full [0, 128 KiB)");
    }

    // 64 KiB page boundary protection: cached [0, 40K) and [80K, 192K) with uncached gap at [40K, 80K).
    // Page [0, 64K) and page [64K, 128K) overlap the uncached neighbor and MUST NOT be evicted;
    // only strictly interior [128K, 192K) may be evicted.
    {
        const auto res = merge_and_page_align_inward({{0, k40K}, {2 * k40K, 3 * kPage64K}}, kPage64K);
        check(res.size() == 1 && res[0].first == 2 * kPage64K && res[0].second == 3 * kPage64K,
              "64 KiB pages: uncached gap protects shared boundary pages");
    }

    // Protected tok_embd_ inside merged contiguous uploaded spans on 64 KiB pages:
    // Uploaded [0, 50K) + [50K, 192K) merge to [0, 192K), subtracting protected [40K, 80K) yields
    // [0, 40K) and [80K, 192K), and inward alignment protects BOTH boundary pages [0, 64K) and [64K, 128K),
    // leaving only strictly interior [128K, 192K).
    {
        const auto res = merge_and_page_align_inward({{0, 51200}, {51200, 3 * kPage64K}}, kPage64K, {{k40K, 2 * k40K}});
        check(res.size() == 1 && res[0].first == 2 * kPage64K && res[0].second == 3 * kPage64K,
              "64 KiB pages: protected tok_embd_ subtracted before inward align protects shared boundary pages");
    }

    // Protected tok_embd_ at file start [0, 40K) with uploaded [0, 128K) -> protects [0, 64K), evicts [64K, 128K).
    {
        const auto res = merge_and_page_align_inward({{0, 2 * kPage64K}}, kPage64K, {{0, k40K}});
        check(res.size() == 1 && res[0].first == kPage64K && res[0].second == 2 * kPage64K,
              "64 KiB pages: protected tok_embd_ at start protects first page");
    }

    // Protected tok_embd_ crossing a 64 KiB page boundary [60K, 68K) inside [0, 192K) ->
    // protects [0, 64K) and [64K, 128K), evicts only [128K, 192K).
    {
        const auto res = merge_and_page_align_inward({{0, 3 * kPage64K}}, kPage64K, {{61440, 69632}});
        check(res.size() == 1 && res[0].first == 2 * kPage64K && res[0].second == 3 * kPage64K,
              "64 KiB pages: page-straddling protected span protects both touched pages");
    }

    // Adjacent uploaded span touching protected tok_embd_ on 4 KiB pages:
    // Uploaded [0, 40960) + accidentally-included tok_embd_ [40960, 81920) with protected [40960, 81920) ->
    // subtracting protected prevents merging across tok_embd_, leaving [0, 40960) cleanly page-aligned.
    constexpr size_t kPage4K = 4096;
    {
        const auto res = merge_and_page_align_inward(
            {{0, 40960}, {40960, 81920}}, kPage4K, {{40960, 81920}});
        check(res.size() == 1 && res[0].first == 0 && res[0].second == 40960,
              "4 KiB pages: protected span prevents merging across tok_embd_");
    }

    // Unaligned tok_embd_ boundary on 4 KiB pages: uploaded [0, 10000) with protected [9000, 14000) ->
    // remaining [0, 9000) inward-aligns to [0, 8192), never touching page [8192, 12288) shared with tok_embd_.
    {
        const auto res = merge_and_page_align_inward({{0, 10000}}, kPage4K, {{9000, 14000}});
        check(res.size() == 1 && res[0].first == 0 && res[0].second == 8192,
              "4 KiB pages: unaligned boundary byte shared with tok_embd_ is never evicted");
    }

    // 4 KiB pages: overlapping + adjacent spans with unaligned head & tail preserve outer neighbor pages.
    {
        const auto res = merge_and_page_align_inward(
            {{6000, 14000}, {1000, 6000}, {3000, 9000}, {20480, 28000}}, kPage4K);
        check(res.size() == 2 && res[0].first == 4096 && res[0].second == 12288 &&
                  res[1].first == 20480 && res[1].second == 24576,
              "4 KiB pages: merges adjacent/overlapping raw spans and protects partial boundary pages");
    }

    // Overflow-safe start near SIZE_MAX must not wrap around.
    {
        constexpr size_t kMax = std::numeric_limits<size_t>::max();
        const auto res = merge_and_page_align_inward({{kMax - 100, kMax}}, kPage4K);
        check(res.empty(), "start near SIZE_MAX does not overflow on ceil alignment");
    }
}

}  // namespace

int main() {
    test_merge_raw_spans();
    test_subtract_protected_spans();
    test_merge_and_page_align_inward();

    if (g_fails != 0) {
        std::fprintf(stderr, "poly_cuda_uma_test: %d/%d failure(s)\n", g_fails, g_checks);
        return 1;
    }
    std::printf("poly_cuda_uma_test: PASS (%d checks)\n", g_checks);
    return 0;
}
