// Pure C++ unit tests for Metal Qwen4::on_keep_truncate() ring-restore policy and wrap-slack invariants.
#include "qwen4_metal_keep_truncate.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(expr)                                                                                 \
    do {                                                                                            \
        ++g_checks;                                                                                 \
        if (!(expr)) {                                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                    \
            ++g_failed;                                                                             \
        }                                                                                           \
    } while (0)

using namespace strata::poly;

MetalKeepTruncateSlot make_qsa_slot(int cold_layer, int idx_block = 4, int dense_limit = 2051,
                                    bool has_hk_ent = true) {
    return MetalKeepTruncateSlot{cold_layer, idx_block, has_hk_ent, dense_limit};
}

MetalKeepTruncateSlot make_dense_slot(int cold_layer) {
    return MetalKeepTruncateSlot{cold_layer, /*idx_block=*/0, /*has_hk_ent=*/false, /*qsa_dense_limit=*/0};
}

MetalKeepTruncateSlot make_gdn_slot() {
    return MetalKeepTruncateSlot{/*kv_cold_layer=*/-1, /*idx_block=*/0, /*has_hk_ent=*/false, /*qsa_dense_limit=*/0};
}

// 1. QSA hk_layer skips sync_st & restore when rewound < slack and new_pos > max(ring, qsa_dense_limit - 1),
//    and subsequent hk_attend steps [65536..65560] read clobbered logical rows [61440..61445) from cold store.
void test_qsa_skip_restore_and_reference_sim() {
    constexpr int kRing = 4096;
    constexpr int kSlack = 64;
    constexpr int64_t kNewPos = 65536;
    constexpr int kKept = 3;
    constexpr int kWin = 8;   // rewound = 5 < kSlack

    MetalKeepTruncateContext ctx{
        kNewPos, kKept, kWin, kRing, kSlack,
        /*hostkv_on=*/true, /*hk_format=*/true, /*has_hk_ids=*/true};

    std::vector<MetalKeepTruncateSlot> qsa_only;
    for (int i = 0; i < 10; ++i) qsa_only.push_back(make_qsa_slot(i));
    for (int i = 0; i < 30; ++i) qsa_only.push_back(make_gdn_slot());

    const MetalKeepTruncatePlan plan = plan_metal_keep_truncate(ctx, qsa_only.data(), (int) qsa_only.size());
    CHECK(plan.action == MetalKeepTruncateAction::kNone);
    CHECK(plan.restore_slots == 0);
    CHECK(plan.c_lo == 0 && plan.c_hi == 0);

    // Also check slack=16 parameterization (rewound=5 < 16 still skips).
    MetalKeepTruncateContext ctx16 = ctx;
    ctx16.slack = 16;
    const MetalKeepTruncatePlan plan16 = plan_metal_keep_truncate(ctx16, qsa_only.data(), (int) qsa_only.size());
    CHECK(plan16.action == MetalKeepTruncateAction::kNone);
    CHECK(plan16.restore_slots == 0);

    // End-to-end ring + cold-file + dirty-range + hk_attend simulation across [65536..65560]:
    // Row value encodes its logical row index (or 0xBAD00000 | row for rejected speculative writes).
    constexpr int64_t kMaxPos = 65580;
    std::vector<uint64_t> cold_file((size_t) kMaxPos, 0);
    std::vector<uint64_t> hot_ring((size_t) kRing, 0);
    int64_t dirty_lo = 0, dirty_hi = 0;

    auto flush_dirty = [&]() {
        for (int64_t r = dirty_lo; r < dirty_hi; ++r) {
            cold_file[(size_t) r] = hot_ring[(size_t) (r % kRing)];
        }
        dirty_lo = dirty_hi = 0;
    };
    auto store_ring = [&](int64_t r0, int step, bool rejected_tail, int kept_prefix) {
        if (dirty_lo < dirty_hi) {
            if (r0 < dirty_hi && r0 >= dirty_lo) dirty_hi = r0;
            else if (r0 != dirty_hi) flush_dirty();
            if (dirty_lo < dirty_hi && (r0 + step) - dirty_lo > kRing - kSlack) flush_dirty();
        }
        for (int i = 0; i < step; ++i) {
            const int64_t r = r0 + i;
            const uint64_t val = (rejected_tail && i >= kept_prefix)
                                     ? (0xBAD0000000000000ULL | (uint64_t) r)
                                     : (0xA5A5000000000000ULL | (uint64_t) r);
            hot_ring[(size_t) (r % kRing)] = val;
        }
        if (dirty_lo >= dirty_hi) {
            dirty_lo = r0;
            dirty_hi = r0 + step;
        } else {
            dirty_hi = r0 + step;
        }
        if (step >= 32 || (dirty_hi - dirty_lo) >= 128) flush_dirty();
    };

    // Prefill up to 65533 (leaving small dirty tail in ring)
    for (int64_t r = 0; r < 65533; r += 64) {
        const int step = (int) std::min<int64_t>(64, 65533 - r);
        store_ring(r, step, /*rejected_tail=*/false, step);
    }
    // Verify window win=8 at pos=65533: rows [65533..65536) kept, [65536..65541) rejected!
    // Rejected rows [65536..65541) overwrite physical ring slots [0..5), clobbering logical [61440..61445).
    store_ring(65533, kWin, /*rejected_tail=*/true, kKept);
    // Truncate dirty range (as on_keep_truncate always does), then skip ring restore per plan.
    if (dirty_lo >= kNewPos) dirty_lo = dirty_hi = 0;
    else if (dirty_hi > kNewPos) dirty_hi = kNewPos;

    // Confirm ring slots [0..5) truly hold the rejected garbage (NOT restored).
    for (int64_t r = 61440; r < 61445; ++r) {
        CHECK((hot_ring[(size_t) (r % kRing)] >> 52) == 0xBADu);
    }

    // Step forward from pos = 65536 through 65560 (including a second partial reject at 65545!).
    int sync_count = 0;
    int cold_miss_clobbered_reads = 0;
    for (int64_t p = kNewPos; p <= 65560; ++p) {
        if (p == 65545) {
            store_ring(p, 8, /*rejected_tail=*/true, 2);
            const int64_t np = p + 2;
            MetalKeepTruncateContext c2{np, 2, 8, kRing, kSlack, true, true, true};
            const auto p2 = plan_metal_keep_truncate(c2, qsa_only.data(), (int) qsa_only.size());
            CHECK(p2.action == MetalKeepTruncateAction::kNone);
            if (p2.action != MetalKeepTruncateAction::kNone) ++sync_count;
            if (dirty_lo >= np) dirty_lo = dirty_hi = 0;
            else if (dirty_hi > np) dirty_hi = np;
            p = np - 1;   // loop advances p to 65547
            continue;
        }
        store_ring(p, 1, /*rejected_tail=*/false, 1);
        const int64_t ring_lo = std::max<int64_t>(0, (p + 1) - kRing + kSlack);
        // Check EVERY logical row in [61440..61460) and [ring_lo - 4 .. p] via hk_attend routing:
        auto read_hk_cell = [&](int64_t cell) -> uint64_t {
            if (cell >= ring_lo) return hot_ring[(size_t) (cell % kRing)];
            // Flush overlapping dirty rows just as hk_attend() does before reading cold_file.
            if (dirty_lo < dirty_hi && ((cell >> 2) + 1) * 4 > dirty_lo) flush_dirty();
            if (cell >= 61440 && cell < 61445) ++cold_miss_clobbered_reads;
            return cold_file[(size_t) cell];
        };
        for (int64_t c = 61440; c < 61460; ++c) {
            CHECK(read_hk_cell(c) == (0xA5A5000000000000ULL | (uint64_t) c));
        }
        for (int64_t c = ring_lo - 4; c <= p; ++c) {
            CHECK(read_hk_cell(c) == (0xA5A5000000000000ULL | (uint64_t) c));
        }
    }
    CHECK(sync_count == 0);
    CHECK(cold_miss_clobbered_reads > 0);
}

// 2. Dense layer (idx_block == 0), new_pos + 1 <= qsa_dense_limit, new_pos <= ring,
//    or missing hostkv prerequisites MUST trigger sync_st + restore.
void test_dense_and_boundary_must_restore() {
    // 2a. Dense layer (blk.40, idx_block == 0)
    {
        MetalKeepTruncateContext ctx{65536, 3, 8, 4096, 64, true, true, true};
        const MetalKeepTruncateSlot dense = make_dense_slot(0);
        CHECK(metal_keep_truncate_slot_needs_restore(dense, ctx));
        const auto plan = plan_metal_keep_truncate(ctx, &dense, 1);
        CHECK(plan.action == MetalKeepTruncateAction::kRestoreSelected);
        CHECK(plan.restore_slots == 1);
        CHECK(plan.c_lo == 61440 && plan.c_hi == 61445);
    }
    // 2b. QSA layer still below qsa_dense_limit (ring=1024, dense_limit=2051):
    //     new_pos=1500 and exact boundary new_pos=2050 MUST restore; new_pos=2051 skips!
    {
        const MetalKeepTruncateSlot qsa = make_qsa_slot(0, 4, 2051, true);
        MetalKeepTruncateContext c_mid{1500, 1, 8, 1024, 64, true, true, true};
        CHECK(metal_keep_truncate_slot_needs_restore(qsa, c_mid));
        const auto p_mid = plan_metal_keep_truncate(c_mid, &qsa, 1);
        CHECK(p_mid.action == MetalKeepTruncateAction::kRestoreSelected);
        CHECK(p_mid.c_lo == 476 && p_mid.c_hi == 483);

        MetalKeepTruncateContext c_edge_lo{2050, 1, 8, 1024, 64, true, true, true};
        CHECK(metal_keep_truncate_slot_needs_restore(qsa, c_edge_lo));
        CHECK(plan_metal_keep_truncate(c_edge_lo, &qsa, 1).action == MetalKeepTruncateAction::kRestoreSelected);

        MetalKeepTruncateContext c_edge_hi{2051, 1, 8, 1024, 64, true, true, true};
        CHECK(!metal_keep_truncate_slot_needs_restore(qsa, c_edge_hi));
        CHECK(plan_metal_keep_truncate(c_edge_hi, &qsa, 1).action == MetalKeepTruncateAction::kNone);
    }
    // 2c. QSA layer straddling or exactly at ring boundary (new_pos <= ring):
    //     new_pos=4094 (next step hits attn_stream_qsa's `pos+n <= ring`) and
    //     new_pos=4096 (flat prefill `live_rows <= ring` assumes unwrapped ring) MUST restore;
    //     new_pos=4097 skips!
    {
        const MetalKeepTruncateSlot qsa = make_qsa_slot(0, 4, 2051, true);
        MetalKeepTruncateContext c_straddle{4094, 1, 8, 4096, 64, true, true, true};
        const auto p_str = plan_metal_keep_truncate(c_straddle, &qsa, 1);
        CHECK(p_str.action == MetalKeepTruncateAction::kRestoreSelected);
        CHECK(p_str.c_lo == 0 && p_str.c_hi == 5);

        MetalKeepTruncateContext c_exact{4096, 1, 8, 4096, 64, true, true, true};
        const auto p_ex = plan_metal_keep_truncate(c_exact, &qsa, 1);
        CHECK(p_ex.action == MetalKeepTruncateAction::kRestoreSelected);
        CHECK(p_ex.c_lo == 0 && p_ex.c_hi == 7);

        MetalKeepTruncateContext c_past{4097, 1, 8, 4096, 64, true, true, true};
        CHECK(plan_metal_keep_truncate(c_past, &qsa, 1).action == MetalKeepTruncateAction::kNone);
    }
    // 2d. Missing hk_ent, !hostkv_on, !hk_format, !has_hk_ids, or slack <= 0 MUST restore.
    {
        MetalKeepTruncateContext ctx{65536, 3, 8, 4096, 64, true, true, true};
        const MetalKeepTruncateSlot qsa_ok = make_qsa_slot(0, 4, 2051, true);
        const MetalKeepTruncateSlot qsa_no_ent = make_qsa_slot(0, 4, 2051, false);
        CHECK(metal_keep_truncate_slot_needs_restore(qsa_no_ent, ctx));

        MetalKeepTruncateContext c_no_hk = ctx; c_no_hk.hostkv_on = false;
        CHECK(metal_keep_truncate_slot_needs_restore(qsa_ok, c_no_hk));

        MetalKeepTruncateContext c_no_fmt = ctx; c_no_fmt.hk_format = false;
        CHECK(metal_keep_truncate_slot_needs_restore(qsa_ok, c_no_fmt));

        MetalKeepTruncateContext c_no_ids = ctx; c_no_ids.has_hk_ids = false;
        CHECK(metal_keep_truncate_slot_needs_restore(qsa_ok, c_no_ids));

        MetalKeepTruncateContext c_no_slack = ctx; c_no_slack.slack = 0;
        CHECK(metal_keep_truncate_slot_needs_restore(qsa_ok, c_no_slack));
    }
}

// 3. Large rewind (rewound >= min(ring, slack)) MUST trigger full sync_hot_ring + hk_cleared = true.
void test_large_rewind_triggers_full_sync() {
    const MetalKeepTruncateSlot qsa = make_qsa_slot(0);

    // Exact boundary with production kHkSlack = 64: rewound=63 skips QSA, rewound=64 triggers full sync!
    {
        MetalKeepTruncateContext c63{65536, 1, 64, 4096, 64, true, true, true};
        CHECK(plan_metal_keep_truncate(c63, &qsa, 1).action == MetalKeepTruncateAction::kNone);

        MetalKeepTruncateContext c64{65536, 0, 64, 4096, 64, true, true, true};
        CHECK(plan_metal_keep_truncate(c64, &qsa, 1).action == MetalKeepTruncateAction::kFullSyncHotRing);

        MetalKeepTruncateContext c80{65536, 4, 84, 4096, 64, true, true, true};
        CHECK(plan_metal_keep_truncate(c80, &qsa, 1).action == MetalKeepTruncateAction::kFullSyncHotRing);
    }
    // Parameterized slack=16: rewound=15 skips QSA, rewound=16 triggers full sync!
    {
        MetalKeepTruncateContext c15{65536, 1, 16, 4096, 16, true, true, true};
        CHECK(plan_metal_keep_truncate(c15, &qsa, 1).action == MetalKeepTruncateAction::kNone);

        MetalKeepTruncateContext c16{65536, 0, 16, 4096, 16, true, true, true};
        CHECK(plan_metal_keep_truncate(c16, &qsa, 1).action == MetalKeepTruncateAction::kFullSyncHotRing);
    }
    // Defensive case: ring < slack -> rewound >= ring still triggers full sync.
    {
        MetalKeepTruncateContext c_small_ring{200, 0, 32, 32, 64, true, true, true};
        CHECK(plan_metal_keep_truncate(c_small_ring, &qsa, 1).action == MetalKeepTruncateAction::kFullSyncHotRing);
    }
}

// 4. Mixed slots (10 QSA + 1 dense blk.40 + 30 GDN): sync_st once, restore ONLY dense slot!
void test_mixed_slots_restores_dense_only() {
    MetalKeepTruncateContext ctx{65536, 3, 8, 4096, 64, true, true, true};
    std::vector<MetalKeepTruncateSlot> slots;
    int cold_idx = 0;
    for (int il = 0; il < 40; ++il) {
        if ((il + 1) % 4 == 0) slots.push_back(make_qsa_slot(cold_idx++));
        else slots.push_back(make_gdn_slot());
    }
    slots.push_back(make_dense_slot(cold_idx++));   // blk.40 MTP draft layer

    const MetalKeepTruncatePlan plan = plan_metal_keep_truncate(ctx, slots.data(), (int) slots.size());
    CHECK(plan.action == MetalKeepTruncateAction::kRestoreSelected);
    CHECK(plan.restore_slots == 1);
    CHECK(plan.c_lo == 61440 && plan.c_hi == 61445);

    int syncs = 0;
    int restored_qsa = 0;
    int restored_dense = 0;
    int restored_gdn = 0;
    if (plan.action == MetalKeepTruncateAction::kRestoreSelected) {
        ++syncs;
        for (const MetalKeepTruncateSlot& s : slots) {
            if (!metal_keep_truncate_slot_needs_restore(s, ctx)) continue;
            if (s.kv_cold_layer < 0) ++restored_gdn;
            else if (s.idx_block > 0) ++restored_qsa;
            else ++restored_dense;
        }
    }
    CHECK(syncs == 1);
    CHECK(restored_dense == 1);
    CHECK(restored_qsa == 0);
    CHECK(restored_gdn == 0);
}

// 5. No-op / non-wrapping edge cases.
void test_noop_edges() {
    const MetalKeepTruncateSlot dense = make_dense_slot(0);
    // written_hi <= ring -> no wrap, kNone even for dense slot.
    CHECK(plan_metal_keep_truncate({2000, 3, 8, 4096, 64, true, true, true}, &dense, 1).action ==
          MetalKeepTruncateAction::kNone);
    // rewound == 0 -> kNone.
    CHECK(plan_metal_keep_truncate({65536, 8, 8, 4096, 64, true, true, true}, &dense, 1).action ==
          MetalKeepTruncateAction::kNone);
    // ring == 0 -> kNone.
    CHECK(plan_metal_keep_truncate({65536, 3, 8, 0, 64, true, true, true}, &dense, 1).action ==
          MetalKeepTruncateAction::kNone);
    // new_pos == 0 with rewound < slack -> c_hi == 0 <= c_lo == 0 -> kNone.
    CHECK(plan_metal_keep_truncate({0, 0, 8, 4, 64, true, true, true}, &dense, 1).action ==
          MetalKeepTruncateAction::kFullSyncHotRing);   // rewound(8) >= min(ring=4, slack=64)
    CHECK(plan_metal_keep_truncate({0, 0, 3, 4, 64, true, true, true}, &dense, 1).action ==
          MetalKeepTruncateAction::kNone);              // written_hi(3) <= ring(4)
}

}  // namespace

int main() {
    test_qsa_skip_restore_and_reference_sim();
    test_dense_and_boundary_must_restore();
    test_large_rewind_triggers_full_sync();
    test_mixed_slots_restores_dense_only();
    test_noop_edges();

    if (g_failed > 0) {
        std::fprintf(stderr, "poly_metal_keep_truncate_test: FAILED (%d / %d checks)\n", g_failed, g_checks);
        return 1;
    }
    std::printf("poly_metal_keep_truncate_test: PASSED (%d checks)\n", g_checks);
    return 0;
}
