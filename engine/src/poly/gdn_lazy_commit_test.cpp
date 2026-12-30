// src/poly/gdn_lazy_commit_test.cpp - Unit tests for pure C++17 GdnLazyCommitState
// (heterogeneous keep 0/1/2/3, partial unconsumed seq flush, pointer swap mismatch, ping-pong slot
// alternation 0->1->0, unlaunched in-flight recovery, abandon/take_all_pending flush, fail-closed
// validation, and ping-pong RO table layout/chunk packing).
#include "gdn_lazy_commit.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace strata::poly;

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const char* what, int line) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "gdn_lazy_commit_test:%d: FAILED: %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

struct FakeRoLayer {
    size_t past_off = 0;
    size_t state_off = 0;
    float* raw_qkv = nullptr;
    float* qkv = nullptr;
    float* alpha = nullptr;
    float* beta = nullptr;
};

struct FakeCommitSegs {
    static constexpr int kMax = 32;
    int n_segs = 0;
    int first[kMax] = {};
    int keep[kMax] = {};
    float* state_base[kMax] = {};
};

void test_heterogeneous_pingpong_and_unconsumed() {
    alignas(16) float st_buf[16][4] = {};
    float* sb0 = st_buf[0];
    float* sb1 = st_buf[1];
    float* sb2 = st_buf[2];
    float* sb3 = st_buf[3];
    float* sb4 = st_buf[4];

    GdnLazyCommitState lc;
    CHECK(!lc.has_pending());

    // Step 0 keep: seqs {0, 1, 2, 3} with heterogeneous keeps {0, 1, 2, 3} in slot 0.
    const int seqs0[4] = {0, 1, 2, 3};
    const int first0[4] = {0, 3, 6, 9};
    const int keep0[4] = {0, 1, 2, 3};
    float* const bases0[4] = {sb0, sb1, sb2, sb3};
    CHECK(GdnLazyCommitState::can_arm(seqs0, first0, keep0, bases0, 4));
    CHECK(lc.arm(/*slot=*/0, seqs0, first0, keep0, bases0, 4));
    CHECK(lc.has_pending());
    CHECK(lc.pending_slot() == 0);
    CHECK(lc.pending_count == 3);  // seq 0 had keep==0 -> skipped

    // Step 1 prepare: seqs {1, 2, 4} (seq 3 dropped -> unconsumed; seq 4 new -> prev_keep==0).
    const int step1_seqs[3] = {1, 2, 4};
    float* const step1_bases[3] = {sb1, sb2, sb4};
    uint16_t pf[3] = {};
    uint8_t pk[3] = {};
    uint8_t cur_slot = 99, prev_slot = 99;
    std::vector<GdnLazyCommitState::PendingSeq> unconsumed;
    int unconsumed_slot = -1;
    const bool any_lazy = lc.consume_for_step(step1_seqs, step1_bases, 3, pf, pk,
                                              cur_slot, prev_slot, unconsumed, unconsumed_slot);
    CHECK(any_lazy);
    CHECK(prev_slot == 0);
    CHECK(cur_slot == 1);
    CHECK(unconsumed_slot == 0);
    CHECK(pf[0] == 3 && pk[0] == 1);
    CHECK(pf[1] == 6 && pk[1] == 2);
    CHECK(pf[2] == 0 && pk[2] == 0);
    CHECK(unconsumed.size() == 1);
    CHECK(unconsumed[0].seq == 3 && unconsumed[0].first == 9 && unconsumed[0].keep == 3 &&
          unconsumed[0].state_base == sb3);

    // Before launch confirmation, `has_pending()` MUST remain true (in-flight!).
    CHECK(lc.has_pending());
    CHECK(lc.consumed_in_flight);
    CHECK(lc.pending_slot() == 0);

    // Confirm GPU launch -> clears in-flight cleanly.
    lc.commit_consumed();
    CHECK(!lc.has_pending());
    CHECK(!lc.consumed_in_flight);

    // Step 1 keep: arm slot 1 with seqs {1, 2, 4}, keeps {2, 3, 1}.
    const int first1[3] = {0, 3, 6};
    const int keep1[3] = {2, 3, 1};
    CHECK(lc.arm(/*slot=*/1, step1_seqs, first1, keep1, step1_bases, 3));
    CHECK(lc.pending_slot() == 1);

    // Step 2 prepare: seq 2's state pointer swapped (sb2 -> sb0) -> must NOT lazy-commit into wrong pointer;
    // old pending entry for seq 2 MUST be emitted in `unconsumed` for eager flush!
    float* const step2_bases[3] = {sb1, sb0, sb4};
    CHECK(lc.consume_for_step(step1_seqs, step2_bases, 3, pf, pk, cur_slot, prev_slot, unconsumed, unconsumed_slot));
    CHECK(prev_slot == 1);
    CHECK(cur_slot == 0);  // alternated back 1 -> 0
    CHECK(unconsumed_slot == 1);
    CHECK(pf[0] == 0 && pk[0] == 2);
    CHECK(pf[1] == 0 && pk[1] == 0);  // pointer mismatch -> skipped in lazy kernel
    CHECK(pf[2] == 6 && pk[2] == 1);
    CHECK(unconsumed.size() == 1);
    CHECK(unconsumed[0].seq == 2 && unconsumed[0].first == 3 && unconsumed[0].keep == 3 &&
          unconsumed[0].state_base == sb2);
    lc.commit_consumed();
    CHECK(!lc.has_pending());
}

void test_unlaunched_inflight_recovery_and_take_all() {
    alignas(16) float st_buf[4][4] = {};
    const int seqs[2] = {0, 1};
    const int first[2] = {0, 4};
    const int keep[2] = {2, 3};
    float* const bases[2] = {st_buf[0], st_buf[1]};

    GdnLazyCommitState lc;
    CHECK(lc.arm(/*slot=*/1, seqs, first, keep, bases, 2));

    // Prepare step WITHOUT calling commit_consumed() (simulating an aborted/failed launch).
    uint16_t pf[2] = {};
    uint8_t pk[2] = {};
    uint8_t cur_slot = 0, prev_slot = 0;
    std::vector<GdnLazyCommitState::PendingSeq> unconsumed;
    int unconsumed_slot = 0;
    CHECK(lc.consume_for_step(seqs, bases, 2, pf, pk, cur_slot, prev_slot, unconsumed, unconsumed_slot));
    CHECK(lc.consumed_in_flight && lc.has_pending());

    // Calling consume_for_step() again recovers in-flight entries instead of losing them!
    CHECK(lc.consume_for_step(seqs, bases, 2, pf, pk, cur_slot, prev_slot, unconsumed, unconsumed_slot));
    CHECK(prev_slot == 1 && cur_slot == 0);
    CHECK(pf[0] == 0 && pk[0] == 2 && pf[1] == 4 && pk[1] == 3);
    CHECK(unconsumed.empty());

    // Abandon / flush via take_all_pending() extracts in-flight entries with correct slot.
    std::vector<GdnLazyCommitState::PendingSeq> flushed;
    int flush_slot = -1;
    CHECK(lc.take_all_pending(flushed, flush_slot));
    CHECK(flush_slot == 1);
    CHECK(flushed.size() == 2);
    CHECK(!lc.has_pending());
    CHECK(!lc.take_all_pending(flushed, flush_slot));
    CHECK(flushed.empty());

    // Disjoint next batch: all pending go to unconsumed -> cur_slot/prev_slot reset to 0.
    CHECK(lc.arm(/*slot=*/1, seqs, first, keep, bases, 2));
    const int other_seqs[1] = {2};
    float* const other_bases[1] = {st_buf[2]};
    CHECK(!lc.consume_for_step(other_seqs, other_bases, 1, pf, pk, cur_slot, prev_slot, unconsumed, unconsumed_slot));
    CHECK(cur_slot == 0 && prev_slot == 0);
    CHECK(unconsumed_slot == 1 && unconsumed.size() == 2);
    CHECK(!lc.has_pending());
}

void test_fail_closed_validation() {
    alignas(16) float st_buf[4][4] = {};
    // All keeps == 0 -> returns false without arming.
    {
        const int seqs[2] = {0, 1};
        const int first[2] = {0, 3};
        const int keep[2] = {0, 0};
        float* const bases[2] = {st_buf[0], st_buf[1]};
        CHECK(!GdnLazyCommitState::can_arm(seqs, first, keep, bases, 2));
        GdnLazyCommitState lc;
        CHECK(!lc.arm(0, seqs, first, keep, bases, 2));
        CHECK(!lc.has_pending());
    }
    // Duplicate seq id -> fail closed.
    {
        const int seqs[2] = {1, 1};
        const int first[2] = {0, 3};
        const int keep[2] = {1, 2};
        float* const bases[2] = {st_buf[0], st_buf[1]};
        CHECK(!GdnLazyCommitState::can_arm(seqs, first, keep, bases, 2));
        GdnLazyCommitState lc;
        CHECK(!lc.arm(0, seqs, first, keep, bases, 2));
        CHECK(!lc.has_pending());
    }
    // Misaligned state_base -> rejected by can_arm.
    {
        const int seqs[1] = {0};
        const int first[1] = {0};
        const int keep[1] = {1};
        float* const bad_bases[1] = {st_buf[0] + 1};
        CHECK(!GdnLazyCommitState::can_arm(seqs, first, keep, bad_bases, 1));
    }
    // Out-of-range seq / keep / first -> rejected.
    {
        const int seqs_oob[1] = {GdnLazyCommitState::kMaxSeqs};
        const int first_ok[1] = {0};
        const int keep_ok[1] = {1};
        float* const bases[1] = {st_buf[0]};
        CHECK(!GdnLazyCommitState::can_arm(seqs_oob, first_ok, keep_ok, bases, 1));

        const int seqs_ok[1] = {0};
        const int keep_oob[1] = {256};
        CHECK(!GdnLazyCommitState::can_arm(seqs_ok, first_ok, keep_oob, bases, 1));
    }
}

void test_pingpong_layout_and_chunk_packing() {
    const auto lay = compute_gdn_ro_pingpong_layout(/*ro_max=*/256, /*conv_dim=*/8192, /*v_heads=*/32, /*n_layers=*/30);
    CHECK(lay.raw_f == 256u * 8192u);
    CHECK(lay.qkv_f == 256u * 8192u);
    CHECK(lay.ab_f == 256u * 32u);
    CHECK((lay.per_layer_f & 63u) == 0u);
    CHECK((lay.stride_f & 63u) == 0u);
    CHECK(lay.one_slot_bytes == lay.stride_f * sizeof(float));

    std::vector<FakeRoLayer> src(3);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i].past_off = i * 1024u;
        src[i].state_off = i * 1024u + 256u;
    }
    const auto lay3 = compute_gdn_ro_pingpong_layout(16, 128, 8, 3);
    std::vector<float> backing(2u * lay3.stride_f, 0.0f);
    std::vector<FakeRoLayer> s0, s1;
    build_gdn_ro_pingpong_tables(src, backing.data(), lay3, s0, s1);
    CHECK(s0.size() == 3 && s1.size() == 3);
    for (size_t i = 0; i < 3; ++i) {
        CHECK(s0[i].past_off == src[i].past_off && s0[i].state_off == src[i].state_off);
        CHECK(s1[i].past_off == src[i].past_off && s1[i].state_off == src[i].state_off);
        CHECK(static_cast<size_t>(s1[i].raw_qkv - s0[i].raw_qkv) == lay3.stride_f);
        CHECK(static_cast<size_t>(s1[i].qkv - s0[i].qkv) == lay3.stride_f);
        CHECK(static_cast<size_t>(s1[i].alpha - s0[i].alpha) == lay3.stride_f);
        CHECK(static_cast<size_t>(s1[i].beta - s0[i].beta) == lay3.stride_f);
    }

    // Chunk packing across >32 entries (40 entries -> 32 + 8).
    alignas(16) float dummy[4] = {};
    std::vector<GdnLazyCommitState::PendingSeq> entries;
    for (int i = 0; i < 40; ++i) {
        entries.push_back({i, static_cast<uint16_t>(i * 3), static_cast<uint8_t>((i % 3) + 1), dummy});
    }
    FakeCommitSegs c0{}, c1{};
    pack_gdn_lazy_commit_chunk(entries, 0, FakeCommitSegs::kMax, c0);
    pack_gdn_lazy_commit_chunk(entries, 32, FakeCommitSegs::kMax, c1);
    CHECK(c0.n_segs == 32 && c1.n_segs == 8);
    CHECK(c0.first[0] == 0 && c0.keep[0] == 1 && c0.first[31] == 93 && c0.keep[31] == 2);
    CHECK(c1.first[0] == 96 && c1.keep[0] == 3 && c1.first[7] == 117 && c1.keep[7] == 1);
}

}  // namespace

int main() {
    test_heterogeneous_pingpong_and_unconsumed();
    test_unlaunched_inflight_recovery_and_take_all();
    test_fail_closed_validation();
    test_pingpong_layout_and_chunk_packing();

    if (g_failed != 0) {
        std::fprintf(stderr, "poly_gdn_lazy_commit_test: %d/%d FAILED\n", g_failed, g_checks);
        return 1;
    }
    std::printf("poly_gdn_lazy_commit_test: %d/%d PASS\n", g_checks, g_checks);
    return 0;
}
