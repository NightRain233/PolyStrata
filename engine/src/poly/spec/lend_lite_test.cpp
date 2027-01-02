// src/poly/spec/lend_lite_test.cpp - Unit tests for LEND-lite borrowed-KV far-context drafter.
#include "spec/lend_lite.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_dormant_on_short_context() {
    strata::poly::LendFarReader r;
    std::vector<int32_t> toks(512, 7);
    r.sync_to(toks.data(), static_cast<int>(toks.size()), 64, 2048);
    check(!r.indexed(), "stays dormant with 0 index allocation below threshold");
    int32_t out[16]{};
    int32_t blks[2] = {0, 1};
    int m = 0;
    const int k = r.propose_borrowed(blks, 2, 64, 512, 16, out, m, 2048);
    check(k == 0 && m == 0, "returns 0 on short context");
    std::printf("PASS test_dormant_on_short_context\n");
}

void test_borrowed_block_disambiguation() {
    // Construct a 16K context where the same 3-gram anchor [101, 102, 103] appears in 3 different far blocks
    // with DIFFERENT continuations. Only block 5 is selected by target QSA -> LEND-lite MUST pick block 5's
    // exact continuation and reject non-attended distractors (even more recent ones).
    strata::poly::LendFarReader r;
    std::vector<int32_t> toks(16384);
    for (int i = 0; i < 16384; ++i) toks[i] = 10000 + (i % 997);

    // Distractor 1 in block 2 (pos 140)
    toks[140] = 101; toks[141] = 102; toks[142] = 103;
    for (int j = 0; j < 12; ++j) toks[143 + j] = 2000 + j;

    // Target needle in block 5 (pos 330 -> block 330/64 = 5)
    toks[330] = 101; toks[331] = 102; toks[332] = 103;
    for (int j = 0; j < 12; ++j) toks[333 + j] = 5000 + j;

    // More recent distractor 2 in block 120 (pos 7700)
    toks[7700] = 101; toks[7701] = 102; toks[7702] = 103;
    for (int j = 0; j < 12; ++j) toks[7703 + j] = 9000 + j;

    // Decode suffix at end of 16K ends with [101, 102, 103]
    toks[16381] = 101; toks[16382] = 102; toks[16383] = 103;

    r.sync_to(toks.data(), static_cast<int>(toks.size()), 64, 2048);
    check(r.indexed(), "index built above 2K threshold");

    int32_t out[12]{};
    int match = 0;
    // Target QSA attends to block 5 (and unrelated blocks 10, 40)
    const int32_t qsa_blks[3] = {5, 10, 40};
    const int k = r.propose_borrowed(qsa_blks, 3, 64, 2048, 12, out, match, 2048);
    check(k == 12 && match == 3, "proposed 12 tokens from attended block 5 with 3-gram match");
    for (int j = 0; j < 12; ++j) {
        check(out[j] == 5000 + j, "exact continuation from QSA-attended block 5");
    }

    // If QSA attends ONLY to unrelated blocks {10, 40}, LEND-lite must NOT falsely pick distractors.
    const int32_t unatt_blks[2] = {10, 40};
    int m2 = 0;
    const int k2 = r.propose_borrowed(unatt_blks, 2, 64, 2048, 12, out, m2, 2048);
    check(k2 == 0 && m2 == 0, "rejects unattended distractors");

    // Incremental push continues tracking without rebuilding.
    r.push(5000, 64);
    const int k3 = r.propose_borrowed(qsa_blks, 3, 64, 2048, 11, out, match, 2048);
    check(k3 == 11 && match == 4 && out[0] == 5001, "incremental push extends exact match to 4");
    std::printf("PASS test_borrowed_block_disambiguation\n");
}

void test_local_window_exclusion_and_block_boundary() {
    strata::poly::LendFarReader r;
    std::vector<int32_t> toks(8192);
    for (int i = 0; i < 8192; ++i) toks[i] = 20000 + (i % 1009);

    // Put a match inside the local window [6144, 8192) -> MUST be excluded by far_limit.
    toks[7000] = 301; toks[7001] = 302; toks[7002] = 303; toks[7003] = 7777;
    // Put a match crossing boundary of block 10 (pos 639 = blk 9, 640 = blk 10)
    toks[639] = 301; toks[640] = 302; toks[641] = 303; toks[642] = 8888; toks[643] = 8889;

    toks[8189] = 301; toks[8190] = 302; toks[8191] = 303;
    r.sync_to(toks.data(), static_cast<int>(toks.size()), 64, 2048);

    int32_t out[8]{};
    int match = 0;
    // Selecting local block 109 (pos 7000/64) must NOT trigger far proposal.
    const int32_t local_blk[1] = {7000 / 64};
    check(r.propose_borrowed(local_blk, 1, 64, 2048, 8, out, match, 2048) == 0,
          "local window blocks excluded from far proposal");

    // Selecting block 9 includes boundary spillover into block 10 (pos 641).
    const int32_t boundary_blk[1] = {9};
    const int k = r.propose_borrowed(boundary_blk, 1, 64, 2048, 8, out, match, 2048);
    check(k >= 2 && match == 3 && out[0] == 8888 && out[1] == 8889,
          "cross-block boundary continuation retrieved cleanly");
    std::printf("PASS test_local_window_exclusion_and_block_boundary\n");
}

void test_adaptive_hysteresis_and_unique_bigram() {
    strata::poly::LendFarReader r;
    std::vector<int32_t> toks(4096);
    for (int i = 0; i < 4096; ++i) toks[i] = 30000 + (i % 1511);

    // Unique 2-gram [401, 402] in block 3 (pos 200)
    toks[200] = 401; toks[201] = 402; toks[202] = 6100; toks[203] = 6101;
    toks[4094] = 401; toks[4095] = 402;
    r.sync_to(toks.data(), static_cast<int>(toks.size()), 64, 2048);

    int32_t out[4]{};
    int match = 0;
    const int32_t blk[1] = {3};
    // Initially ema_acc_ == 0.50 (< 0.65): 2-gram fallback stays conservative (off).
    check(r.propose_borrowed(blk, 1, 64, 2048, 4, out, match, 2048) == 0,
          "2-gram fallback gated off until acceptance EMA >= 0.65");

    // After confirmed high acceptance hits, unique 2-gram inside attended block unlocks.
    r.observe_outcome(8, 8);
    r.observe_outcome(8, 8);
    const int k2 = r.propose_borrowed(blk, 1, 64, 2048, 4, out, match, 2048);
    check(k2 == 4 && match == 2 && out[0] == 6100 && out[1] == 6101,
          "unique 2-gram in attended block unlocks at high EMA");

    // Consecutive misses tighten threshold up to 5 to eliminate wasted verifies on prose.
    r.observe_outcome(4, 0);
    r.observe_outcome(4, 0);
    check(r.adaptive_min_match() == 4, "2 misses tighten min_match to 4");
    r.observe_outcome(4, 0);
    r.observe_outcome(4, 0);
    check(r.adaptive_min_match() == 5, "4 misses tighten min_match to 5");
    r.observe_outcome(4, 3);
    check(r.adaptive_min_match() == 3, "hit restores min_match to 3");
    std::printf("PASS test_adaptive_hysteresis_and_unique_bigram\n");
}

void test_env_override() {
    strata::poly::lend_lite_set_override(0);
    check(!strata::poly::lend_lite_enabled(), "override 0 disables");
    strata::poly::lend_lite_set_override(1);
    check(strata::poly::lend_lite_enabled(), "override 1 enables");
    strata::poly::lend_lite_set_override(-1);
    std::printf("PASS test_env_override\n");
}

void test_non_pow2_weight_saturation_and_negative_blocks() {
    // Non-power-of-2 block_size=48, duplicate far_blocks saturating uint8 weight at 255,
    // negative far_blocks (-1 must NOT spill into block 0!), and tie-breaking by consensus weight.
    strata::poly::LendFarReader r;
    std::vector<int32_t> toks(8192);
    for (int i = 0; i < 8192; ++i) toks[i] = 40000 + (i % 1301);

    // Block 0 (pos 10): distractor that must NOT be activated by far_blocks={-1}
    toks[10] = 501; toks[11] = 502; toks[12] = 503;
    for (int j = 0; j < 8; ++j) toks[13 + j] = 7000 + j;

    // Block 4 (pos 200 -> 200/48=4): gets higher consensus weight (3 = spillover from 3 + direct 4)
    toks[200] = 501; toks[201] = 502; toks[202] = 503;
    for (int j = 0; j < 8; ++j) toks[203 + j] = 8000 + j;

    // Block 10 (pos 490 -> 490/48=10): more recent pos, but direct-only weight (2)
    toks[490] = 501; toks[491] = 502; toks[492] = 503;
    for (int j = 0; j < 8; ++j) toks[493 + j] = 9000 + j;

    toks[8189] = 501; toks[8190] = 502; toks[8191] = 503;
    r.sync_to(toks.data(), static_cast<int>(toks.size()), 48, 2048);
    check(r.last_block_size() == 48, "last_block_size tracks non-pow2 48");

    int32_t out[8]{};
    int match = 0;
    const int32_t neg_blks[2] = {-1, 99999};
    check(r.propose_borrowed(neg_blks, 2, 48, 2048, 8, out, match, 2048) == 0,
          "negative/OOB far_blocks do not falsely activate block 0");

    // {3, 4, 10} gives block 4 weight 3 (1 spillover + 2 direct) vs block 10 weight 2 -> picks block 4.
    const int32_t tie_blks[3] = {3, 4, 10};
    const int k1 = r.propose_borrowed(tie_blks, 3, 48, 2048, 8, out, match, 2048);
    check(k1 == 8 && match == 3 && out[0] == 8000, "non-pow2 consensus weight tie-breaker picks higher weight");

    // Saturate both block 4 and block 10 to 255 with 200 duplicates -> equal weight 255 -> picks more recent pos (block 10).
    std::vector<int32_t> sat_blks;
    for (int i = 0; i < 200; ++i) {
        sat_blks.push_back(4);
        sat_blks.push_back(10);
    }
    const int k2 = r.propose_borrowed(sat_blks.data(), static_cast<int>(sat_blks.size()), 48, 2048, 8, out, match, 2048);
    check(k2 == 8 && match == 3 && out[0] == 9000, "uint8 weight saturation at 255 breaks tie by recency");

    // push(tok) with default block_size=0 preserves non-64 block_size=48.
    r.push(9000);
    check(r.last_block_size() == 48, "push(tok) preserves non-64 last_block_size_");
    const int k3 = r.propose_borrowed(sat_blks.data(), static_cast<int>(sat_blks.size()), 48, 2048, 7, out, match, 2048);
    check(k3 == 7 && match == 4 && out[0] == 9001, "non-pow2 incremental push extends match to 4");
    std::printf("PASS test_non_pow2_weight_saturation_and_negative_blocks\n");
}

void test_overflow_blocks_beyond_4096() {
    // Context > 4096 blocks (block_size=4, 20000 tokens -> 5000 blocks) exercises kFastMaxBlocks=4096
    // overflow list, blk=4095 -> blk+1=4096 spillover into overflow, and 64-entry overflow cap.
    strata::poly::LendFarReader r;
    std::vector<int32_t> toks(20000);
    for (int i = 0; i < 20000; ++i) toks[i] = 50000 + (i % 1999);

    // Put anchor in block 4096 (pos 4096*4 + 2 = 16386)
    toks[16384] = 601; toks[16385] = 602; toks[16386] = 603;
    for (int j = 0; j < 6; ++j) toks[16387 + j] = 1100 + j;

    // Put another anchor in block 4200 (pos 4200*4 + 2 = 16802)
    toks[16800] = 601; toks[16801] = 602; toks[16802] = 603;
    for (int j = 0; j < 6; ++j) toks[16803 + j] = 2200 + j;

    toks[19997] = 601; toks[19998] = 602; toks[19999] = 603;
    r.sync_to(toks.data(), static_cast<int>(toks.size()), 4, 2048);

    int32_t out[6]{};
    int match = 0;
    // Selecting 4095 spills +1 into overflow block 4096 (weight 2 in overflow path).
    const int32_t spill_4095[1] = {4095};
    const int k1 = r.propose_borrowed(spill_4095, 1, 4, 2048, 6, out, match, 2048);
    check(k1 == 6 && match == 3 && out[0] == 1100, "blk=4095 spills into overflow blk=4096");

    // Fill 64 overflow slots with 32 blocks (each adds blk and blk+1 -> 64 entries), then add 4200 -> 4200 capped out!
    std::vector<int32_t> capped;
    for (int b = 4100; b < 4100 + 32; ++b) capped.push_back(b);
    capped.push_back(4200);
    const int k2 = r.propose_borrowed(capped.data(), static_cast<int>(capped.size()), 4, 2048, 6, out, match, 2048);
    check(k2 == 0 && match == 0, "64-entry overflow cap matches baseline exactly");

    // Within 64-entry overflow cap, block 4200 hits cleanly.
    const int32_t direct_4200[1] = {4200};
    const int k3 = r.propose_borrowed(direct_4200, 1, 4, 2048, 6, out, match, 2048);
    check(k3 == 6 && match == 3 && out[0] == 2200, "direct overflow blk=4200 hits cleanly");
    std::printf("PASS test_overflow_blocks_beyond_4096\n");
}

void test_try_propose_decode_append_only_parity() {
    strata::poly::LendFarReader r_ref;
    strata::poly::LendFarReader r_fast;
    std::vector<int32_t> hist(8192);
    for (int i = 0; i < 8192; ++i) hist[i] = 60000 + (i % 1499);

    // Plant a 6-token far match in block 12 (pos 780..795)
    for (int j = 0; j < 20; ++j) hist[780 + j] = 700 + j;
    for (int j = 0; j < 6; ++j) hist[8186 + j] = 700 + j;

    const int32_t qsa[4] = {2, 12, 25, 40};
    for (int step = 0; step < 10; ++step) {
        int32_t out_ref[16]{}, out_fast[16]{};
        int m_ref = 0, m_fast = 0;
        const int k_ref = r_ref.try_propose_decode(
            hist.data(), static_cast<int>(hist.size()), qsa, 4, 64, true, 16, out_ref, m_ref);
        const int k_fast = r_fast.try_propose_decode_append_only(
            hist.data(), static_cast<int>(hist.size()), qsa, 4, 64, true, 16, out_fast, m_fast);
        check(k_ref == k_fast && m_ref == m_fast, "append_only matches try_propose_decode count & match");
        for (int j = 0; j < k_ref; ++j) {
            check(out_ref[j] == out_fast[j], "append_only draft tokens exact equal");
        }
        const int32_t next_tok = (step < 6) ? (706 + step) : (90000 + step);
        hist.push_back(next_tok);
        if (r_fast.indexed()) r_fast.push(next_tok);
    }

    // Also verify block_size change and history shrink safely trigger full resync in append_only.
    int32_t out_a[16]{}, out_b[16]{};
    int ma = 0, mb = 0;
    const int32_t qsa32[2] = {24, 25};
    const int ka = r_ref.try_propose_decode(hist.data(), static_cast<int>(hist.size()), qsa32, 2, 32, false, 16, out_a, ma);
    const int kb = r_fast.try_propose_decode_append_only(hist.data(), static_cast<int>(hist.size()), qsa32, 2, 32, false, 16, out_b, mb);
    check(ka == kb && ma == mb && r_fast.last_block_size() == 32, "append_only resyncs on block_size change");

    hist.resize(4096);
    const int ka2 = r_ref.try_propose_decode(hist.data(), static_cast<int>(hist.size()), qsa32, 2, 32, false, 16, out_a, ma);
    const int kb2 = r_fast.try_propose_decode_append_only(hist.data(), static_cast<int>(hist.size()), qsa32, 2, 32, false, 16, out_b, mb);
    check(ka2 == kb2 && ma == mb && r_fast.size() == 4096, "append_only resyncs on history shrink");
    std::printf("PASS test_try_propose_decode_append_only_parity\n");
}

}  // namespace

int main() {
    test_dormant_on_short_context();
    test_borrowed_block_disambiguation();
    test_local_window_exclusion_and_block_boundary();
    test_adaptive_hysteresis_and_unique_bigram();
    test_env_override();
    test_non_pow2_weight_saturation_and_negative_blocks();
    test_overflow_blocks_beyond_4096();
    test_try_propose_decode_append_only_parity();
    if (g_fail > 0) {
        std::fprintf(stderr, "lend_lite_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("lend_lite_test: ALL PASS\n");
    return 0;
}
