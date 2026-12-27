// src/poly/demote_reclaim_test.cpp - host-only unit tests for STRATA_POLY_DEMOTE_RECLAIM helpers.
#include "demote_reclaim.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

int failed = 0;
#define CHECK(x)                                                              \
    do {                                                                      \
        if (!(x)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); \
            ++failed;                                                         \
        }                                                                     \
    } while (0)

using strata::poly::PendingLoanCuts;
using strata::poly::compute_post_demote_cut_grow;
using strata::poly::compute_uncredited_refill_growth;
using strata::poly::deduct_unlent_cuts;
using strata::poly::demote_kv_live_rows;
using strata::poly::demote_reclaim_flag_on;
using strata::poly::should_proactive_demote_on_resident_overflow;
using strata::poly::should_skip_demote_for_resident_fit;
using strata::poly::sum_all_cuts;
using strata::poly::sum_unlent_cuts;

// Matches Engine::kv_rows_for(end) while kv_staged_ && !kv_demoted_ (single kv_ahead).
constexpr int64_t kv_rows_for_whole(int64_t end, int64_t ahead, int64_t grow, int64_t max_ctx) noexcept {
    const int64_t rounded = (end + ahead + grow - 1) / grow * grow;
    return rounded < max_ctx ? rounded : max_ctx;
}

// Compile-time checks verifying constexpr behavior across key boundary conditions.
static_assert(!demote_reclaim_flag_on(nullptr));
static_assert(!demote_reclaim_flag_on(""));
static_assert(!demote_reclaim_flag_on("0"));
static_assert(demote_reclaim_flag_on("1"));
static_assert(!demote_reclaim_flag_on("2"));
static_assert(!demote_reclaim_flag_on("10"));
static_assert(!demote_reclaim_flag_on("true"));

static_assert(!should_skip_demote_for_resident_fit(false, false, 8192, 8192, 22528));
static_assert(!should_skip_demote_for_resident_fit(true, true, 8192, 8192, 22528));
static_assert(should_skip_demote_for_resident_fit(true, false, 22528, 22528, 22528));
static_assert(!should_skip_demote_for_resident_fit(true, false, 22529, 22528, 22528));
static_assert(!should_skip_demote_for_resident_fit(true, false, 8192, 32768, 22528));

static_assert(should_proactive_demote_on_resident_overflow(true, true, true, false, false, 20480, 24576, 22528));
static_assert(!should_proactive_demote_on_resident_overflow(false, true, true, false, false, 20480, 24576, 22528));
static_assert(!should_proactive_demote_on_resident_overflow(true, false, true, false, false, 20480, 24576, 22528));
static_assert(!should_proactive_demote_on_resident_overflow(true, true, true, false, false, 16384, 20480, 22528));

static_assert(compute_post_demote_cut_grow(0, 1024) == 0);
static_assert(compute_post_demote_cut_grow(512, 1024) == 512);
static_assert(compute_post_demote_cut_grow(2048, 1024) == 1024);
static_assert(compute_post_demote_cut_grow(2048, 0) == 0);
static_assert(compute_uncredited_refill_growth(100, 200, 200, 100) == 0);
static_assert(compute_uncredited_refill_growth(100, 220, 200, 200) == 120);
static_assert(demote_kv_live_rows(false, 6000, 19000) == 6000);
static_assert(demote_kv_live_rows(true, 6000, 19000) == 19000);
static_assert(demote_kv_live_rows(true, 19000, 0) == 19000);

void test_flag_parsing() {
    CHECK(!demote_reclaim_flag_on(nullptr));
    CHECK(!demote_reclaim_flag_on(""));
    CHECK(!demote_reclaim_flag_on("0"));
    CHECK(demote_reclaim_flag_on("1"));
    CHECK(!demote_reclaim_flag_on("2"));
    CHECK(!demote_reclaim_flag_on("10"));
    CHECK(!demote_reclaim_flag_on("true"));
    CHECK(!demote_reclaim_flag_on("on"));
    CHECK(!demote_reclaim_flag_on(" 1"));
    CHECK(!demote_reclaim_flag_on("1 "));
}

void test_skip_demote_for_resident_fit() {
    constexpr int kStageResident = 4096 + 4 * (4096 + 512);  // 22,528 rows
    constexpr int64_t kKvAhead = 1024;
    constexpr int64_t kKvGrow = 4096;
    constexpr int64_t kMaxCtx = 131072;

    // Flag off: always false regardless of force or row counts.
    CHECK(!should_skip_demote_for_resident_fit(false, false, 1, 1, kStageResident));
    CHECK(!should_skip_demote_for_resident_fit(false, false, kStageResident, kStageResident, kStageResident));
    CHECK(!should_skip_demote_for_resident_fit(false, true, 1, 1, kStageResident));

    // force=true: always false even when whole_rows_needed <= kv_stage_resident
    // (protects proactive/reactive demotion from Engine::cover()).
    CHECK(!should_skip_demote_for_resident_fit(true, true, 1, 1, kStageResident));
    CHECK(!should_skip_demote_for_resident_fit(true, true, 8192, 8192, kStageResident));
    CHECK(!should_skip_demote_for_resident_fit(true, true, kStageResident, kStageResident, kStageResident));

    // Non-positive resident or needed row counts: never skip.
    CHECK(!should_skip_demote_for_resident_fit(true, false, 8192, 8192, 0));
    CHECK(!should_skip_demote_for_resident_fit(true, false, 8192, 8192, -1));
    CHECK(!should_skip_demote_for_resident_fit(true, false, 0, 0, kStageResident));
    CHECK(!should_skip_demote_for_resident_fit(true, false, -100, 0, kStageResident));

    // Exact boundary at kv_stage_resident vs kv_stage_resident + 1 for both needed and mapped rows.
    CHECK(should_skip_demote_for_resident_fit(true, false, kStageResident, kStageResident, kStageResident));
    CHECK(!should_skip_demote_for_resident_fit(true, false, kStageResident + 1, kStageResident, kStageResident));
    CHECK(!should_skip_demote_for_resident_fit(true, false, kStageResident, kStageResident + 1, kStageResident));

    // Cross-turn guard: a prior long turn left kv_rows_ = 32,768 mapped; a subsequent 4K turn must NOT skip demote.
    const int64_t rows_4k = kv_rows_for_whole(3835, kKvAhead, kKvGrow, kMaxCtx);
    CHECK(rows_4k == 8192);
    CHECK(should_skip_demote_for_resident_fit(true, false, rows_4k, rows_4k, kStageResident));
    CHECK(!should_skip_demote_for_resident_fit(true, false, rows_4k, 32768, kStageResident));

    // Realistic 16K prompt (16,384 tokens -> kv_rows_for(16384) = 20,480 <= 22,528): skip demote.
    const int64_t rows_16k = kv_rows_for_whole(16384, kKvAhead, kKvGrow, kMaxCtx);
    CHECK(rows_16k == 20480);
    CHECK(should_skip_demote_for_resident_fit(true, false, rows_16k, rows_16k, kStageResident));

    // Single kv_ahead boundary: pos = 19,456 -> (19456 + 1024) = 20,480 <= 22,528 (skip);
    // pos = 19,457 -> (19457 + 1024 + 4095)/4096*4096 = 24,576 > 22,528 (demote).
    CHECK(kv_rows_for_whole(19456, kKvAhead, kKvGrow, kMaxCtx) == 20480);
    CHECK(should_skip_demote_for_resident_fit(true, false, 20480, 20480, kStageResident));
    CHECK(kv_rows_for_whole(19457, kKvAhead, kKvGrow, kMaxCtx) == 24576);
    CHECK(!should_skip_demote_for_resident_fit(true, false, 24576, 24576, kStageResident));

    // Realistic 32K prompt (32,044 tokens -> kv_rows_for(32044) = 36,864 > 22,528): must demote.
    const int64_t rows_32k = kv_rows_for_whole(32044, kKvAhead, kKvGrow, kMaxCtx);
    CHECK(rows_32k == 36864);
    CHECK(!should_skip_demote_for_resident_fit(true, false, 32044, 32044, kStageResident));
    CHECK(!should_skip_demote_for_resident_fit(true, false, rows_32k, rows_32k, kStageResident));

    // Large int64_t must not truncate when compared against int kv_stage_resident.
    CHECK(!should_skip_demote_for_resident_fit(true, false, std::numeric_limits<int64_t>::max(), 8192, kStageResident));
    CHECK(!should_skip_demote_for_resident_fit(true, false, 8192, std::numeric_limits<int64_t>::max(), kStageResident));
    CHECK(should_skip_demote_for_resident_fit(true, false, std::numeric_limits<int>::max(),
                                              std::numeric_limits<int>::max(), std::numeric_limits<int>::max()));
}

void test_proactive_demote_on_resident_overflow() {
    constexpr int kStageResident = 22528;

    // Fires when flag is ON, post-prefill demote was skipped, staged & not yet demoted/promoting,
    // and generation target exceeds kv_stage_resident.
    CHECK(should_proactive_demote_on_resident_overflow(true, true, true, false, false, 20480, 24576, kStageResident));
    CHECK(should_proactive_demote_on_resident_overflow(true, true, true, false, false, 20480, kStageResident + 1,
                                                       kStageResident));

    // Never fires when target still fits within kv_stage_resident.
    CHECK(!should_proactive_demote_on_resident_overflow(true, true, true, false, false, 16384, kStageResident,
                                                        kStageResident));
    CHECK(!should_proactive_demote_on_resident_overflow(true, true, true, false, false, 8192, 12288, kStageResident));

    // Never fires during full-VRAM prefill staging (`kv_demote_skipped == false`) or when flag is OFF.
    CHECK(!should_proactive_demote_on_resident_overflow(true, false, true, false, false, 24576, 28672, kStageResident));
    CHECK(!should_proactive_demote_on_resident_overflow(false, true, true, false, false, 20480, 24576, kStageResident));

    // Never fires if not staged, already demoted, currently promoting, pos <= 0, or resident <= 0.
    CHECK(!should_proactive_demote_on_resident_overflow(true, true, false, false, false, 20480, 24576, kStageResident));
    CHECK(!should_proactive_demote_on_resident_overflow(true, true, true, true, false, 20480, 24576, kStageResident));
    CHECK(!should_proactive_demote_on_resident_overflow(true, true, true, false, true, 20480, 24576, kStageResident));
    CHECK(!should_proactive_demote_on_resident_overflow(true, true, true, false, false, 0, 24576, kStageResident));
    CHECK(!should_proactive_demote_on_resident_overflow(true, true, true, false, false, 20480, 24576, 0));
}

void test_unlent_cuts_sum_and_deduction() {
    constexpr size_t kMiB = size_t(1) << 20;
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();

    // Mixed lent/un-lent flags: mid-prefill forced demote (stage & prompt still mapped) skips mapped cuts.
    {
        PendingLoanCuts c{};
        c.stage_cut = 100 * kMiB;
        c.prompt_cut = 80 * kMiB;
        c.carry_cut = 40 * kMiB;
        c.lend_cut = 20 * kMiB;
        c.stage_mapped = true;
        c.prompt_mapped = true;
        c.carry_mapped = false;
        c.lend_mapped = false;

        CHECK(sum_unlent_cuts(c) == 60 * kMiB);
        // Partial deduction of 50 MiB must touch carry_cut and lend_cut ONLY, leaving mapped cuts intact.
        const size_t deducted = deduct_unlent_cuts(c, 50 * kMiB);
        CHECK(deducted == 50 * kMiB);
        CHECK(c.stage_cut == 100 * kMiB);
        CHECK(c.prompt_cut == 80 * kMiB);
        CHECK(c.carry_cut == 0);
        CHECK(c.lend_cut == 10 * kMiB);
        CHECK(sum_unlent_cuts(c) == 10 * kMiB);
    }

    // All un-lent (post-end_read across CUDA/HIP/SYCL/split): deterministic order stage -> prompt -> carry -> lend.
    {
        PendingLoanCuts c{};
        c.stage_cut = 64 * kMiB;
        c.prompt_cut = 96 * kMiB;
        c.carry_cut = 32 * kMiB;
        c.lend_cut = 16 * kMiB;
        CHECK(sum_unlent_cuts(c) == 208 * kMiB);

        // Simulate partial WDDM rollback: requested 208 MiB, but actual_grow was only 96 MiB.
        const size_t d1 = deduct_unlent_cuts(c, 96 * kMiB);
        CHECK(d1 == 96 * kMiB);
        CHECK(c.stage_cut == 0);
        CHECK(c.prompt_cut == 64 * kMiB);
        CHECK(c.carry_cut == 32 * kMiB);
        CHECK(c.lend_cut == 16 * kMiB);
        CHECK(sum_unlent_cuts(c) == 112 * kMiB);

        // Zero actual growth (complete WDDM rollback) must leave every pending cut untouched.
        const size_t d0 = deduct_unlent_cuts(c, 0);
        CHECK(d0 == 0);
        CHECK(sum_unlent_cuts(c) == 112 * kMiB);

        // Over-growth (piece rounding up to 128 MiB > 112 MiB remaining) zeroes all un-lent cuts cleanly.
        const size_t d2 = deduct_unlent_cuts(c, 128 * kMiB);
        CHECK(d2 == 112 * kMiB);
        CHECK(c.stage_cut == 0 && c.prompt_cut == 0 && c.carry_cut == 0 && c.lend_cut == 0);
        CHECK(sum_unlent_cuts(c) == 0);
    }

    // Overflow-safe saturating sum.
    {
        PendingLoanCuts c{};
        c.stage_cut = kMaxSz - 16;
        c.prompt_cut = 64;
        CHECK(sum_unlent_cuts(c) == kMaxSz);
    }
}

void test_uncredited_refill_growth() {
    constexpr size_t kMiB = size_t(1) << 20;

    // mind_vram() grew 100 MiB and already called credit_loans(100 MiB) -> 0 uncredited (no double-deduction).
    CHECK(compute_uncredited_refill_growth(3000 * kMiB, 3100 * kMiB, 200 * kMiB, 100 * kMiB) == 0);

    // mind_vram() grew 0, grow_from_pool() grew 120 MiB (no credit_loans) -> 120 MiB uncredited.
    CHECK(compute_uncredited_refill_growth(3000 * kMiB, 3120 * kMiB, 200 * kMiB, 200 * kMiB) == 120 * kMiB);

    // mind_vram() grew 100 MiB, credited 60 MiB of stage_cut_ (not lend_cut_) -> 40 MiB uncredited for lend_cut_.
    CHECK(compute_uncredited_refill_growth(3000 * kMiB, 3100 * kMiB, 140 * kMiB, 80 * kMiB) == 40 * kMiB);

    // Mixed mapped + un-lent cuts: stage_cut_=100 MiB (mapped) + prompt_cut_=80 MiB (un-lent) = 180 MiB total.
    // mind_vram() grew 60 MiB and credit_loans() deducted 60 MiB from mapped stage_cut_ (180 -> 120 MiB total),
    // leaving un-lent prompt_cut_ unchanged; tracking all_cuts reports 0 uncredited (no double-deduction!).
    {
        PendingLoanCuts before{};
        before.stage_cut = 100 * kMiB;
        before.prompt_cut = 80 * kMiB;
        before.stage_mapped = true;
        before.prompt_mapped = false;
        PendingLoanCuts after = before;
        after.stage_cut = 40 * kMiB;
        CHECK(sum_all_cuts(before) == 180 * kMiB);
        CHECK(sum_all_cuts(after) == 120 * kMiB);
        CHECK(sum_unlent_cuts(before) == 80 * kMiB);
        CHECK(sum_unlent_cuts(after) == 80 * kMiB);
        CHECK(compute_uncredited_refill_growth(3000 * kMiB, 3060 * kMiB, sum_all_cuts(before), sum_all_cuts(after)) ==
              0);
    }

    // mind_vram() shrank the cache -> 0 uncredited.
    CHECK(compute_uncredited_refill_growth(3000 * kMiB, 2900 * kMiB, 200 * kMiB, 200 * kMiB) == 0);
}

void test_mid_prefill_proactive_demote_then_end_read() {
    constexpr size_t kMiB = size_t(1) << 20;

    // 1. Mid-prefill proactive demote_kv(): stage, prompt/work, carry, and lend buffers are all
    //    still mapped while mind_card_vram() grows the expert cache into freed KV VRAM.
    //    credit_loans() using deduct_unlent_cuts() must leave EVERY mapped cut untouched so
    //    end_read() later reclaims the full transient loan budget with zero permanent slot leak.
    PendingLoanCuts c{};
    c.stage_cut = 220 * kMiB;
    c.prompt_cut = 160 * kMiB;
    c.carry_cut = 90 * kMiB;
    c.lend_cut = 60 * kMiB;
    c.stage_mapped = true;
    c.prompt_mapped = true;
    c.carry_mapped = true;
    c.lend_mapped = true;

    CHECK(sum_unlent_cuts(c) == 0);
    CHECK(sum_all_cuts(c) == 530 * kMiB);
    const size_t credited_mid = deduct_unlent_cuts(c, 400 * kMiB);
    CHECK(credited_mid == 0);
    CHECK(c.stage_cut == 220 * kMiB);
    CHECK(c.prompt_cut == 160 * kMiB);
    CHECK(c.carry_cut == 90 * kMiB);
    CHECK(c.lend_cut == 60 * kMiB);

    // 2. Partial unmap mid-prefill (e.g., carry unmapped while stage/prompt/lend remain mapped):
    //    credit_loans() only deducts from un-lent carry_cut and preserves mapped cuts.
    c.carry_mapped = false;
    const size_t before_all_mid = sum_all_cuts(c);
    const size_t credited_partial = deduct_unlent_cuts(c, 200 * kMiB);
    CHECK(credited_partial == 90 * kMiB);
    CHECK(c.stage_cut == 220 * kMiB);
    CHECK(c.prompt_cut == 160 * kMiB);
    CHECK(c.carry_cut == 0);
    CHECK(c.lend_cut == 60 * kMiB);
    // Remaining uncredited growth (200 - 90 = 110 MiB) sees sum_unlent_cuts == 0, so no mapped cuts are touched.
    CHECK(compute_uncredited_refill_growth(3000 * kMiB, 3200 * kMiB, before_all_mid, sum_all_cuts(c)) == 110 * kMiB);
    CHECK(deduct_unlent_cuts(c, 110 * kMiB) == 0);
    CHECK(c.stage_cut == 220 * kMiB && c.prompt_cut == 160 * kMiB && c.lend_cut == 60 * kMiB);

    // 3. Post-end_read() unmap: all transient buffers are now unmapped, so subsequent mind_card_vram()
    //    / demote_kv() deducts the full preserved residual cuts cleanly without double-deduction.
    c.stage_mapped = false;
    c.prompt_mapped = false;
    c.lend_mapped = false;
    CHECK(sum_unlent_cuts(c) == 440 * kMiB);
    const size_t before_all_post = sum_all_cuts(c);
    const size_t credited_post = deduct_unlent_cuts(c, 300 * kMiB);
    CHECK(credited_post == 300 * kMiB);
    CHECK(c.stage_cut == 0);
    CHECK(c.prompt_cut == 80 * kMiB);
    CHECK(c.lend_cut == 60 * kMiB);
    CHECK(compute_uncredited_refill_growth(3200 * kMiB, 3500 * kMiB, before_all_post, sum_all_cuts(c)) == 0);

    const size_t credited_final = deduct_unlent_cuts(c, 140 * kMiB);
    CHECK(credited_final == 140 * kMiB);
    CHECK(sum_all_cuts(c) == 0);
    CHECK(sum_unlent_cuts(c) == 0);
}

void test_demote_kv_live_rows() {
    // Flag off: always returns pos (Default-OFF parity).
    CHECK(demote_kv_live_rows(false, 6000, 0) == 6000);
    CHECK(demote_kv_live_rows(false, 6000, 19000) == 6000);

    // Flag on: preserves prior multi-chunk load_rows() rows [0..load_rows_hi) when load_rows_hi > pos.
    CHECK(demote_kv_live_rows(true, 6000, 19000) == 19000);
    CHECK(demote_kv_live_rows(true, 0, 19000) == 19000);
    CHECK(demote_kv_live_rows(true, 25000, 19000) == 25000);
    CHECK(demote_kv_live_rows(true, 25000, 0) == 25000);
}

void test_post_demote_cut_grow() {
    constexpr size_t kMiB = size_t(1) << 20;
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();

    // Zero pending cut.
    CHECK(compute_post_demote_cut_grow(0, 0) == 0);
    CHECK(compute_post_demote_cut_grow(0, 256 * kMiB) == 0);

    // Pending cut fits within headroom.
    CHECK(compute_post_demote_cut_grow(128 * kMiB, 256 * kMiB) == 128 * kMiB);
    CHECK(compute_post_demote_cut_grow(128 * kMiB, 128 * kMiB) == 128 * kMiB);

    // Pending cut exceeds headroom: capped at headroom, remainder stays pending.
    const size_t pending = 192 * kMiB;
    const size_t headroom = 96 * kMiB;
    const size_t grow = compute_post_demote_cut_grow(pending, headroom);
    CHECK(grow == headroom);
    CHECK(pending - grow == 96 * kMiB);

    // Zero headroom: grows nothing, preserves full pending cut.
    CHECK(compute_post_demote_cut_grow(192 * kMiB, 0) == 0);

    // Extreme size_t bounds.
    CHECK(compute_post_demote_cut_grow(kMaxSz, 64 * kMiB) == 64 * kMiB);
    CHECK(compute_post_demote_cut_grow(64 * kMiB, kMaxSz) == 64 * kMiB);
    CHECK(compute_post_demote_cut_grow(kMaxSz, kMaxSz) == kMaxSz);
}

}  // namespace

int main() {
    test_flag_parsing();
    test_skip_demote_for_resident_fit();
    test_proactive_demote_on_resident_overflow();
    test_unlent_cuts_sum_and_deduction();
    test_uncredited_refill_growth();
    test_mid_prefill_proactive_demote_then_end_read();
    test_demote_kv_live_rows();
    test_post_demote_cut_grow();

    if (failed) {
        std::fprintf(stderr, "poly_demote_reclaim_test: %d checks failed\n", failed);
        return 1;
    }
    std::printf("poly_demote_reclaim_test: OK\n");
    return 0;
}
