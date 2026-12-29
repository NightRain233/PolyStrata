// src/poly/shared_hn_scratch_test.cpp - unit tests for STRATA_POLY_SHARED_HN_SCRATCH sizing & routing.
#include "shared_hn_scratch.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

template <class Fn>
void check_throws_logic(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::logic_error&) {
        threw = true;
    } catch (...) {
        std::fprintf(stderr, "FAIL: %s (wrong exception type)\n", msg);
        ++g_fail;
        return;
    }
    check(threw, msg);
}

void test_per_seq_sizing() {
    using strata::poly::compute_per_seq_hn_rows;
    using strata::poly::kPerSeqHnMinRows;

    // Default OFF stays byte-identical to rows_.
    check(compute_per_seq_hn_rows(false, true, 4096, 8, 0) == 4096, "default off returns rows_");
    check(compute_per_seq_hn_rows(false, true, 4096, 8, 16) == 4096, "default off ignores tree16");
    check(compute_per_seq_hn_rows(false, false, 4096, 8, 0) == 4096, "default off !draft returns rows_");

    // Opt-in with !draft stays rows_.
    check(compute_per_seq_hn_rows(true, false, 4096, 8, 0) == 4096, "opt-in !draft returns rows_");

    // Opt-in with draft shrinks to min(rows, max(window, tree16, dmtp, batch_mtp, 16)).
    check(compute_per_seq_hn_rows(true, true, 4096, 8, 0) == kPerSeqHnMinRows,
          "opt-in standard window=8 tree16=0 -> 16");
    check(compute_per_seq_hn_rows(true, true, 4096, 8, 16) == 16, "opt-in tree16=16 -> 16");
    check(compute_per_seq_hn_rows(true, true, 4096, 24, 0) == 24, "opt-in window=24 -> 24");
    check(compute_per_seq_hn_rows(true, true, 4096, 8, 32) == 32, "opt-in tree16=32 -> 32");
    check(compute_per_seq_hn_rows(true, true, 4096, 8, 0, 20, 4) == 20, "opt-in dmtp_max_rows=20 -> 20");
    check(compute_per_seq_hn_rows(true, true, 4096, 8, 0, 8, 28) == 28, "opt-in batch_mtp_max_rows=28 -> 28");

    // Small rows_ (e.g. --dump-layers rows_=1 or tiny prompt_batch) clamps to rows_.
    check(compute_per_seq_hn_rows(true, true, 1, 8, 0) == 1, "opt-in rows=1 clamps to 1");
    check(compute_per_seq_hn_rows(true, true, 12, 8, 16) == 12, "opt-in rows=12 clamps to 12");
    check(compute_per_seq_hn_rows(true, true, 16, 8, 0) == 16, "opt-in rows=16 -> 16 (no shared buf needed)");
    check(compute_per_seq_hn_rows(true, true, 0, 8, 0) == 0, "opt-in rows=0 -> 0");
}

void test_default_off_routing() {
    using strata::poly::HnReadBase;
    using strata::poly::resolve_consume_hn_read_base;
    using strata::poly::resolve_hn_write_tail;

    constexpr size_t kDh = 64;
    std::vector<float> hn(5 * kDh, 0.0f);
    int shared_seq = -1;

    float* dst = resolve_hn_write_tail(hn.data(), nullptr, kDh, 4096, 4096, /*bound=*/3, shared_seq, 2048);
    check(dst == hn.data() + kDh, "default off write returns hn_ + dh");
    check(shared_seq == -1, "default off leaves shared_seq == -1");

    const HnReadBase rd = resolve_consume_hn_read_base(hn.data(), nullptr, 4096, /*bound=*/3, shared_seq,
                                                       /*draft_pos_ge_pos=*/true, /*has_block_layer=*/true, 0, 2048);
    check(rd.base == hn.data(), "default off consume returns hn_");
    check(!rd.copy_row0_to_shared, "default off never copies row 0");
    check(shared_seq == -1, "default off consume leaves shared_seq == -1");
}

void test_shared_routing_and_fail_closed() {
    using strata::poly::HnReadBase;
    using strata::poly::resolve_consume_hn_read_base;
    using strata::poly::resolve_hn_write_tail;

    constexpr size_t kDh = 64;
    constexpr int kRows = 4096;
    constexpr int kPerSeq = 16;
    std::vector<float> hn0((kPerSeq + 1) * kDh, 0.0f);
    std::vector<float> hn1((kPerSeq + 1) * kDh, 0.0f);
    std::vector<float> shared((kRows + 1) * kDh, 0.0f);
    int shared_seq = -1;

    // 1. Small write (n <= per_seq_hn_rows): stays in per-seq hn_ + dh.
    float* dst = resolve_hn_write_tail(hn0.data(), shared.data(), kDh, kRows, kPerSeq, 0, shared_seq, 16);
    check(dst == hn0.data() + kDh, "n == per_seq stays in hn_ + dh");
    check(shared_seq == -1, "n == per_seq keeps shared_seq == -1");
    HnReadBase rd = resolve_consume_hn_read_base(hn0.data(), shared.data(), kPerSeq, 0, shared_seq, true, true, 0, 16);
    check(rd.base == hn0.data() && !rd.copy_row0_to_shared, "consume n == per_seq uses hn_ without row0 copy");

    // 2. Large write (n > per_seq_hn_rows): routes to shared + dh and records bound_seq.
    dst = resolve_hn_write_tail(hn0.data(), shared.data(), kDh, kRows, kPerSeq, 0, shared_seq, 512);
    check(dst == shared.data() + kDh, "n=512 > per_seq routes to hn_read_buf + dh");
    check(shared_seq == 0, "n=512 marks shared_seq = 0");

    // 2a. Wrong sequence trying to consume n > per_seq_hn_rows MUST fail closed.
    check_throws_logic([&] {
        (void) resolve_consume_hn_read_base(hn1.data(), shared.data(), kPerSeq, /*bound=*/1, shared_seq, true, true, 0,
                                            512);
    }, "wrong bound_seq fails closed when n > per_seq_hn_rows");
    check(shared_seq == 0, "failed consume on seq 1 did not clobber seq 0 ownership");

    // 2b. Wrong sequence doing a small write/consume does NOT clobber seq 0's shared_seq.
    dst = resolve_hn_write_tail(hn1.data(), shared.data(), kDh, kRows, kPerSeq, 1, shared_seq, 8);
    check(dst == hn1.data() + kDh && shared_seq == 0, "small write on seq 1 preserves seq 0 shared_seq");
    rd = resolve_consume_hn_read_base(hn1.data(), shared.data(), kPerSeq, 1, shared_seq, true, true, 0, 8);
    check(rd.base == hn1.data() && !rd.copy_row0_to_shared && shared_seq == 0,
          "small consume on seq 1 preserves seq 0 shared_seq");

    // 2c. Correct sequence consumes shared buf with first == 0 -> copies row 0 and clears shared_seq.
    rd = resolve_consume_hn_read_base(hn0.data(), shared.data(), kPerSeq, 0, shared_seq, true, true, 0, 512);
    check(rd.base == shared.data(), "consume seq 0 returns hn_read_buf");
    check(rd.copy_row0_to_shared, "first=0 with draft_pos>=pos && block_layer copies row 0");
    check(shared_seq == -1, "consume clears shared_seq");

    // 2d. Double-consume with n > per_seq_hn_rows MUST fail closed.
    check_throws_logic([&] {
        (void) resolve_consume_hn_read_base(hn0.data(), shared.data(), kPerSeq, 0, shared_seq, true, true, 0, 512);
    }, "double consume fails closed once shared_seq is cleared");

    // 3. Row-0 copy conditions: skipped when first == 1, draft_pos < pos, !has_block_layer, or first == n.
    (void) resolve_hn_write_tail(hn1.data(), shared.data(), kDh, kRows, kPerSeq, 1, shared_seq, 128);
    rd = resolve_consume_hn_read_base(hn1.data(), shared.data(), kPerSeq, 1, shared_seq, true, true, /*first=*/1, 128);
    check(rd.base == shared.data() && !rd.copy_row0_to_shared && shared_seq == -1,
          "first=1 skips row 0 copy");

    (void) resolve_hn_write_tail(hn1.data(), shared.data(), kDh, kRows, kPerSeq, 1, shared_seq, 128);
    rd = resolve_consume_hn_read_base(hn1.data(), shared.data(), kPerSeq, 1, shared_seq, /*draft_pos_ge_pos=*/false,
                                      true, 0, 128);
    check(rd.base == shared.data() && !rd.copy_row0_to_shared && shared_seq == -1,
          "draft_pos < pos skips row 0 copy");

    (void) resolve_hn_write_tail(hn1.data(), shared.data(), kDh, kRows, kPerSeq, 1, shared_seq, 128);
    rd = resolve_consume_hn_read_base(hn1.data(), shared.data(), kPerSeq, 1, shared_seq, true,
                                      /*has_block_layer=*/false, 0, 128);
    check(rd.base == shared.data() && !rd.copy_row0_to_shared && shared_seq == -1,
          "!has_block_layer skips row 0 copy");

    // 4. burst_window(32) followed by:
    //    (a) no-rollback burst_keep(6 <= per_seq): shared_seq == bound still consumes shared buf!
    (void) resolve_hn_write_tail(hn0.data(), shared.data(), kDh, kRows, kPerSeq, 0, shared_seq, 32);
    rd = resolve_consume_hn_read_base(hn0.data(), shared.data(), kPerSeq, 0, shared_seq, true, true, 0, 6);
    check(rd.base == shared.data() && rd.copy_row0_to_shared && shared_seq == -1,
          "no-rollback burst_keep(6) after burst_window(32) consumes shared buf");

    //    (b) rollback burst_keep(6 <= per_seq): re-write tail(6) clears shared_seq and switches back to hn_.
    (void) resolve_hn_write_tail(hn0.data(), shared.data(), kDh, kRows, kPerSeq, 0, shared_seq, 32);
    check(shared_seq == 0, "burst_window(32) sets shared_seq = 0");
    dst = resolve_hn_write_tail(hn0.data(), shared.data(), kDh, kRows, kPerSeq, 0, shared_seq, 6);
    check(dst == hn0.data() + kDh && shared_seq == -1,
          "rollback burst_keep(6) clears shared_seq and writes hn_ + dh");
    rd = resolve_consume_hn_read_base(hn0.data(), shared.data(), kPerSeq, 0, shared_seq, true, true, 0, 6);
    check(rd.base == hn0.data() && !rd.copy_row0_to_shared, "rollback burst_keep(6) consumes hn_");

    // 5. Bounds checks: n > rows_ or n < 0 throws std::logic_error.
    check_throws_logic([&] {
        (void) resolve_hn_write_tail(hn0.data(), shared.data(), kDh, kRows, kPerSeq, 0, shared_seq, kRows + 1);
    }, "n > rows_ throws std::logic_error");
    check_throws_logic([&] {
        (void) resolve_hn_write_tail(hn0.data(), shared.data(), kDh, kRows, kPerSeq, 0, shared_seq, -1);
    }, "n < 0 throws std::logic_error");
}

}  // namespace

int main() {
    test_per_seq_sizing();
    test_default_off_routing();
    test_shared_routing_and_fail_closed();
    if (g_fail) {
        std::fprintf(stderr, "shared_hn_scratch_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("PASS shared_hn_scratch_test\n");
    return 0;
}
