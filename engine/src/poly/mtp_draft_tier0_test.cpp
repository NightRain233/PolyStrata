// src/poly/mtp_draft_tier0_test.cpp - Host-only unit tests for mtp_draft_tier0.hpp policy helpers
// and hardware-tier / backend isolation of 2-tier curated MTP draft vocabulary.
#include "cuda_hw_topo.hpp"
#include "mtp_draft_tier0.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

using namespace strata::poly;
using namespace strata::poly::cuda_detail;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "mtp_draft_tier0_test:%d: FAILED: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

constexpr uint64_t kGiB = uint64_t(1) << 30;

CudaHwTopo make_win8g_topo(uint64_t host_ram_bytes = 32 * kGiB) {
    CudaHwTopo t{};
    t.sm_major = 12;
    t.sm_minor = 0;
    t.sm_count = 26;
    t.total_vram_bytes = 8 * kGiB;
    t.host_ram_bytes = host_ram_bytes;
    t.is_windows = true;
    t.is_wddm = true;
    t.cpu_has_avx512_vnni = true;
    return t;
}

CudaHwTopo make_linux96g_topo() {
    CudaHwTopo t{};
    t.sm_major = 12;
    t.sm_minor = 0;
    t.sm_count = 188;
    t.total_vram_bytes = 96 * kGiB;
    t.host_ram_bytes = 128 * kGiB;
    return t;
}

CudaHwTopo make_sm89_24g_topo() {
    CudaHwTopo t{};
    t.sm_major = 8;
    t.sm_minor = 9;
    t.sm_count = 128;
    t.total_vram_bytes = 24 * kGiB;
    t.host_ram_bytes = 64 * kGiB;
    return t;
}

// Build a strictly ascending 40,525-entry base matching draft_vocab_en.bin:
// 32,768 dense low-ID ASCII/code tokens [0..32767], followed by 7,437 sparse EN tokens (even IDs in
// [32768..47640] leaving odd IDs such as 33253, 32797, 41249 available for appended script blocks, plus
// skipping 32796 explicitly so Latin block tests can place 32796 in the appended tail), and 320 control
// tokens [248000..248319] at the end of the base prefix.
std::vector<int32_t> make_en_base_vocab() {
    std::vector<int32_t> base;
    base.reserve(40525);
    // Low dense ASCII/code range [0..32767]: 32,768 entries.
    for (int32_t id = 0; id < 32768; ++id) base.push_back(id);
    // Mid sparse EN range (7,437 entries): even IDs >= 32768, skipping 32796 so it can appear in appended tail.
    for (int32_t id = 32768; base.size() < 40525 - 320; id += 2) {
        if (id == 32796) continue;
        base.push_back(id);
    }
    // Control tokens [248000..248319]: 320 entries (e.g. <|im_start|>, <|im_end|>, <think>, </think>).
    for (int32_t id = 248000; id <= 248319; ++id) base.push_back(id);
    return base;
}

void test_draft_vocab_base_prefix_len() {
    CHECK(draft_vocab_base_prefix_len({}) == 0);
    CHECK(draft_vocab_base_prefix_len({0}) == 1);
    CHECK(draft_vocab_base_prefix_len({42}) == 1);
    CHECK(draft_vocab_base_prefix_len({0, 1, 2, 10, 106298}) == 5);
    CHECK(draft_vocab_base_prefix_len({5, 5}) == 1);
    CHECK(draft_vocab_base_prefix_len({0, 1, 1, 2}) == 2);
    CHECK(draft_vocab_base_prefix_len({0, 2, 1}) == 2);
    CHECK(draft_vocab_base_prefix_len({10, 5}) == 1);
    CHECK(draft_vocab_base_prefix_len({0, 1, 2, 10, 9}) == 4);

    // Real base + added pattern: strictly ascending base ending at 248319, followed by appended block at 33253.
    std::vector<int32_t> base_plus_added = {0, 1, 13, 39998, 248000, 248319, 33253, 33255, 95855};
    CHECK(draft_vocab_base_prefix_len(base_plus_added) == 6);
}

void test_resolve_real_draft_vocab_layouts() {
    constexpr int kTierDefault = 40960;
    const std::vector<int32_t> en_base = make_en_base_vocab();
    CHECK(static_cast<int>(en_base.size()) == 40525);
    CHECK(draft_vocab_base_prefix_len(en_base) == 40525);
    CHECK(en_base.back() == 248319);

    // 1. draft_vocab_en.bin (head_rows == base_prefix_len == 40,525) -> returns 0 (already full curated vocab).
    {
        const int pfx = draft_vocab_base_prefix_len(en_base);
        CHECK(pfx == 40525);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 40525, true, false, false, false, pfx, 0, en_base) == 0);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 40525, true, false, false, false, pfx, 248000, en_base) == 0);
    }

    // 2. draft_vocab.bin layout: 40,525 ascending EN+control base + appended CJK block starting at 33253 (total 106,299).
    {
        std::vector<int32_t> vocab = en_base;
        vocab.reserve(106299);
        // Appended CJK block: odd IDs starting at 33253 up to 47641, then contiguous IDs >= 50000 (incl. 95855).
        for (int32_t id = 33253; id <= 47641 && vocab.size() < 106299; id += 2) vocab.push_back(id);
        for (int32_t id = 50000; vocab.size() < 106299; ++id) vocab.push_back(id);
        CHECK(static_cast<int>(vocab.size()) == 106299);

        const int pfx = draft_vocab_base_prefix_len(vocab);
        CHECK(pfx == 40525);

        // English tokens AND high-ID control tokens in [0..40525) MUST return 40,525 (exact base prefix).
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, true, false, false, false, pfx, 0, vocab) == 40525);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, true, false, false, false, pfx, 13, vocab) == 40525);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, true, false, false, false, pfx, 39998, vocab) ==
              40525);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, true, false, false, false, pfx, 248000, vocab) ==
              40525);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, true, false, false, false, pfx, 248319, vocab) ==
              40525);

        // Appended CJK tokens (even those with ID < 40960 or < 95856!) MUST immediately bypass to full vocab (0).
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, true, false, false, false, pfx, 33253, vocab) == 0);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, true, false, false, false, pfx, 41249, vocab) == 0);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, true, false, false, false, pfx, 95855, vocab) == 0);

        // Unknown tokens outside vocab (gap / above max / negative) MUST bypass to full vocab (0).
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, true, false, false, false, pfx, 32796, vocab) == 0);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, true, false, false, false, pfx, 248320, vocab) == 0);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, true, false, false, false, pfx, -1, vocab) == 0);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, true, false, false, false, pfx,
                                           std::numeric_limits<int32_t>::min(), vocab) == 0);

        // Eligibility gates must still fail closed.
        CHECK(resolve_mtp_draft_tier0_rows(0, 106299, true, false, false, false, pfx, 13, vocab) == 0);
        CHECK(resolve_mtp_draft_tier0_rows(-1, 106299, true, false, false, false, pfx, 13, vocab) == 0);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 0, true, false, false, false, pfx, 13, vocab) == 0);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, -10, true, false, false, false, pfx, 13, vocab) == 0);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, false, false, false, false, pfx, 13, vocab) == 0);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, true, true, false, false, pfx, 13, vocab) == 0);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, true, false, true, false, pfx, 13, vocab) == 0);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, true, false, false, true, pfx, 13, vocab) == 0);

        // head_rows <= tier0 fails closed (0); tier_default_rows < kMtpDraftTier0MinRows fails closed (0).
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 40525, true, false, false, false, pfx, 13, vocab) == 0);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 40000, true, false, false, false, pfx, 13, vocab) == 0);
        CHECK(resolve_mtp_draft_tier0_rows(kMtpDraftTier0MinRows - 1, 106299, true, false, false, false, pfx, 13,
                                           vocab) == 0);
        CHECK(resolve_mtp_draft_tier0_rows(kMtpDraftTier0MinRows, 106299, true, false, false, false, pfx, 13, vocab) ==
              kMtpDraftTier0MinRows);

        // Oversized base_prefix_len > vocab_ids.size() clamps safely and fails closed when clamped >= head_rows.
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, true, false, false, false, 200000, 13, en_base) ==
              40525);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 40525, true, false, false, false, 200000, 13, en_base) == 0);
    }

    // 3. draft_vocab_latin.bin layout: 40,525 base + 4 non-monotonic appended blocks containing tokens < 41,250.
    {
        std::vector<int32_t> latin = en_base;
        // Block 1 (French, starts at 32796)
        latin.push_back(32796);
        latin.push_back(33253);
        latin.push_back(41249);
        latin.push_back(88000);
        // Block 2 (German, non-monotonic restart at 32797)
        latin.push_back(32797);
        latin.push_back(40111);
        latin.push_back(91000);
        // Block 3 (Spanish, non-monotonic restart at 32771)
        latin.push_back(32771);
        latin.push_back(39555);
        latin.push_back(95855);
        // Block 4 (Portuguese, non-monotonic restart at 33001)
        latin.push_back(33001);
        latin.push_back(41001);
        latin.push_back(99000);

        const int head_rows = static_cast<int>(latin.size());
        const int pfx = draft_vocab_base_prefix_len(latin);
        CHECK(pfx == 40525);

        // EN + control tokens -> 40,525.
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, head_rows, true, false, false, false, pfx, 0, latin) ==
              40525);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, head_rows, true, false, false, false, pfx, 39998, latin) ==
              40525);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, head_rows, true, false, false, false, pfx, 248000, latin) ==
              40525);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, head_rows, true, false, false, false, pfx, 248319, latin) ==
              40525);

        // Appended Latin tokens (including low IDs < 41,250) -> immediate bypass (0).
        for (int32_t tok : {32796, 33253, 41249, 32797, 40111, 32771, 39555, 95855, 33001, 41001}) {
            CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, head_rows, true, false, false, false, pfx, tok, latin) ==
                  0);
        }
    }

    // 4. Globally-sorted 100,000-row vocab clamps cleanly to tier_default_rows = 40,960.
    {
        std::vector<int32_t> sorted_100k(100000);
        for (int i = 0; i < 100000; ++i) sorted_100k[static_cast<size_t>(i)] = 2 * i + 1;
        const int pfx = draft_vocab_base_prefix_len(sorted_100k);
        CHECK(pfx == 100000);

        const int32_t last_in_tier0 = sorted_100k[40959];
        const int32_t first_in_tier1 = sorted_100k[40960];
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 100000, true, false, false, false, pfx, 1, sorted_100k) ==
              40960);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 100000, true, false, false, false, pfx, last_in_tier0,
                                           sorted_100k) == 40960);
        // Token in Tier-1 or absent from Tier-0 -> bypass (0).
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 100000, true, false, false, false, pfx, first_in_tier1,
                                           sorted_100k) == 0);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 100000, true, false, false, false, pfx, 2, sorted_100k) == 0);
    }

    // 5. Frequency-shuffled vocab (base_prefix_len < kMtpDraftTier0MinRows) -> fails closed (0).
    {
        std::vector<int32_t> shuffled;
        shuffled.reserve(50000);
        for (int i = 0; i < 500; ++i) shuffled.push_back(i);
        for (int i = 50000; i > 500; --i) shuffled.push_back(i);
        const int pfx = draft_vocab_base_prefix_len(shuffled);
        CHECK(pfx == 501);
        CHECK(pfx < kMtpDraftTier0MinRows);
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, static_cast<int>(shuffled.size()), true, false, false, false,
                                           pfx, 10, shuffled) == 0);
    }

    // 6. Empty vocab_ids defensive guard -> 0.
    {
        const std::vector<int32_t> empty_vocab;
        CHECK(resolve_mtp_draft_tier0_rows(kTierDefault, 106299, true, false, false, false, 40525, 1, empty_vocab) ==
              0);
    }
}

void test_mtp_draft_tier0_needs_fallback() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    CHECK(mtp_draft_tier0_needs_fallback(qnan));
    CHECK(mtp_draft_tier0_needs_fallback(-qnan));
    CHECK(mtp_draft_tier0_needs_fallback(-inf));
    CHECK(mtp_draft_tier0_needs_fallback(inf));
    CHECK(mtp_draft_tier0_needs_fallback(-0.5f));
    CHECK(mtp_draft_tier0_needs_fallback(0.0f));
    CHECK(mtp_draft_tier0_needs_fallback(0.349f));
    CHECK(mtp_draft_tier0_needs_fallback(std::nextafter(kMtpDraftTier0FallbackThresh, 0.0f)));

    CHECK(!mtp_draft_tier0_needs_fallback(0.35f));
    CHECK(!mtp_draft_tier0_needs_fallback(std::nextafter(kMtpDraftTier0FallbackThresh, 1.0f)));
    CHECK(!mtp_draft_tier0_needs_fallback(0.95f));
    CHECK(!mtp_draft_tier0_needs_fallback(1.0f));

    // Custom threshold parameter.
    CHECK(mtp_draft_tier0_needs_fallback(0.49f, 0.50f));
    CHECK(!mtp_draft_tier0_needs_fallback(0.50f, 0.50f));
    CHECK(mtp_draft_tier0_needs_fallback(qnan, 0.50f));
}

void test_tier_default_and_backend_isolation() {
    CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 20 * kGiB;

    const CudaTierDefaults d_w8_32g = cuda_tier_defaults(make_win8g_topo(32 * kGiB), ctx_part, true);
    const CudaTierDefaults d_w8_off = cuda_tier_defaults(make_win8g_topo(32 * kGiB), ctx_part, false);
    const CudaTierDefaults d_w8_16g = cuda_tier_defaults(make_win8g_topo(16 * kGiB), ctx_part, true, true);
    const CudaTierDefaults d_w8_early = cuda_tier_defaults_early(make_win8g_topo(32 * kGiB), false, true, true);
    const CudaTierDefaults d_l96 = cuda_tier_defaults(make_linux96g_topo(), ctx_res, true);
    const CudaTierDefaults d_89r = cuda_tier_defaults(make_sm89_24g_topo(), ctx_res, true);
    const CudaTierDefaults d_89p = cuda_tier_defaults(make_sm89_24g_topo(), ctx_part, true);
    CudaTierContext ctx_part_dump = ctx_part;
    ctx_part_dump.dump = true;
    const CudaTierDefaults d_89p_dump = cuda_tier_defaults(make_sm89_24g_topo(), ctx_part_dump, true);
    CudaTierContext ctx_part_muse = ctx_part;
    ctx_part_muse.is_muse_glimmer = true;
    const CudaTierDefaults d_89p_muse = cuda_tier_defaults(make_sm89_24g_topo(), ctx_part_muse, true);
    const CudaTierDefaults d_89p_off = cuda_tier_defaults(make_sm89_24g_topo(), ctx_part, false);
    const CudaTierDefaults d_89p_early = cuda_tier_defaults_early(make_sm89_24g_topo(), false, true, true);

    CHECK(d_w8_32g.mtp_draft_tier0_rows == 40960);
    CHECK(d_w8_off.mtp_draft_tier0_rows == 0);
    CHECK(d_w8_16g.mtp_draft_tier0_rows == 0);
    CHECK(d_w8_early.mtp_draft_tier0_rows == 0);
    CHECK(d_l96.mtp_draft_tier0_rows == 0);
    CHECK(d_89r.mtp_draft_tier0_rows == 0);
    CHECK(d_89p.mtp_draft_tier0_rows == 40960);
    CHECK(d_89p_dump.mtp_draft_tier0_rows == 0);
    CHECK(d_89p_muse.mtp_draft_tier0_rows == 0);
    CHECK(d_89p_off.mtp_draft_tier0_rows == 0);
    CHECK(d_89p_early.mtp_draft_tier0_rows == 0);

    reset_active_cuda_tier_defaults();
    CHECK(mtp_draft_tier0_default_rows() == 0);

    set_active_cuda_tier_defaults(d_w8_32g);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    CHECK(mtp_draft_tier0_default_rows() == 40960);
#else
    CHECK(mtp_draft_tier0_default_rows() == 0);
#endif

    set_active_cuda_tier_defaults(d_89p);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    CHECK(mtp_draft_tier0_default_rows() == 40960);
#else
    CHECK(mtp_draft_tier0_default_rows() == 0);
#endif

    set_active_cuda_tier_defaults(d_89p_dump);
    CHECK(mtp_draft_tier0_default_rows() == 0);
    set_active_cuda_tier_defaults(d_89p_muse);
    CHECK(mtp_draft_tier0_default_rows() == 0);
    set_active_cuda_tier_defaults(d_89p_off);
    CHECK(mtp_draft_tier0_default_rows() == 0);
    set_active_cuda_tier_defaults(d_w8_off);
    CHECK(mtp_draft_tier0_default_rows() == 0);
    set_active_cuda_tier_defaults(d_w8_16g);
    CHECK(mtp_draft_tier0_default_rows() == 0);
    set_active_cuda_tier_defaults(d_l96);
    CHECK(mtp_draft_tier0_default_rows() == 0);
    set_active_cuda_tier_defaults(d_89r);
    CHECK(mtp_draft_tier0_default_rows() == 0);

    reset_active_cuda_tier_defaults();
    CHECK(mtp_draft_tier0_default_rows() == 0);
}

}  // namespace

int main() {
    test_draft_vocab_base_prefix_len();
    test_resolve_real_draft_vocab_layouts();
    test_mtp_draft_tier0_needs_fallback();
    test_tier_default_and_backend_isolation();

    if (g_failures > 0) {
        std::fprintf(stderr, "poly_mtp_draft_tier0_test: %d FAILED\n", g_failures);
        return 1;
    }
    std::printf("poly_mtp_draft_tier0_test: PASS\n");
    return 0;
}
