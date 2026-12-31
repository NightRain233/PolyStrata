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

}  // namespace

int main() {
    test_dormant_on_short_context();
    test_borrowed_block_disambiguation();
    test_local_window_exclusion_and_block_boundary();
    test_adaptive_hysteresis_and_unique_bigram();
    test_env_override();
    if (g_fail > 0) {
        std::fprintf(stderr, "lend_lite_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("lend_lite_test: ALL PASS\n");
    return 0;
}
