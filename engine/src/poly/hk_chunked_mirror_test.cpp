// src/poly/hk_chunked_mirror_test.cpp - Host-runnable unit tests for HkChunkedMirror & HkEpochTable.
#include "hk_chunked_mirror.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <unordered_set>
#include <vector>

namespace {

int g_failed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failed;
    }
}

struct MockAllocator {
    size_t fail_after_allocs = SIZE_MAX;    // number of successful alloc_chunk calls before returning null
    size_t fail_after_uploads = SIZE_MAX;   // number of successful upload_table calls before throwing
    size_t alloc_calls = 0;
    size_t free_calls = 0;
    size_t table_allocs = 0;
    size_t table_frees = 0;
    size_t table_uploads = 0;
    size_t sync_calls = 0;
    std::map<uint8_t*, std::vector<uint8_t>> live_chunks;
    std::map<uint8_t**, std::vector<uint8_t*>> live_tables;

    strata::poly::HkChunkOps ops() {
        strata::poly::HkChunkOps o;
        o.alloc_chunk = [this](size_t bytes) -> strata::poly::HkChunkHandle {
            if (alloc_calls >= fail_after_allocs) return {nullptr, nullptr};
            auto buf = std::vector<uint8_t>(bytes, 0xA5);
            uint8_t* ptr = buf.data();
            live_chunks.emplace(ptr, std::move(buf));
            ++alloc_calls;
            // Distinct synthetic device alias (ptr + 0 for host test, verified non-null).
            return {ptr, ptr};
        };
        o.free_chunk = [this](strata::poly::HkChunkHandle h) {
            auto it = live_chunks.find(h.host);
            check(it != live_chunks.end(), "mock free_chunk: freeing unknown or already-freed chunk");
            if (it != live_chunks.end()) {
                live_chunks.erase(it);
                ++free_calls;
            }
        };
        o.alloc_table = [this](size_t max_chunks) -> uint8_t** {
            auto tbl = std::vector<uint8_t*>(max_chunks, nullptr);
            uint8_t** ptr = tbl.data();
            live_tables.emplace(ptr, std::move(tbl));
            ++table_allocs;
            return ptr;
        };
        o.free_table = [this](uint8_t** tbl) {
            auto it = live_tables.find(tbl);
            check(it != live_tables.end(), "mock free_table: freeing unknown or already-freed table");
            if (it != live_tables.end()) {
                live_tables.erase(it);
                ++table_frees;
            }
        };
        o.upload_table = [this](uint8_t** dst_table, uint8_t* const* src, size_t count) {
            if (table_uploads >= fail_after_uploads) throw std::runtime_error("mock upload_table failure");
            auto it = live_tables.find(dst_table);
            check(it != live_tables.end(), "mock upload_table: invalid table pointer");
            if (it != live_tables.end()) {
                check(count <= it->second.size(), "mock upload_table: count exceeds table capacity");
                for (size_t i = 0; i < count; ++i) it->second[i] = src[i];
                ++table_uploads;
            }
        };
        o.sync_tables = [this]() { ++sync_calls; };
        return o;
    }
};

void test_chunk_boundary_math() {
    using namespace strata::poly;
    check(kHkChunkRows == 8192, "kHkChunkRows == 8192");
    check((kHkChunkRows % 4) == 0, "kHkChunkRows is an exact multiple of 4");

    check(hk_chunk_index(0) == 0 && hk_chunk_offset(0) == 0, "row 0 -> chunk 0, off 0");
    check(hk_chunk_index(8191) == 0 && hk_chunk_offset(8191) == 8191, "row 8191 -> chunk 0, off 8191");
    check(hk_chunk_index(8192) == 1 && hk_chunk_offset(8192) == 0, "row 8192 -> chunk 1, off 0");
    check(hk_chunk_index(8193) == 1 && hk_chunk_offset(8193) == 1, "row 8193 -> chunk 1, off 1");
    check(hk_chunk_index(16384) == 2 && hk_chunk_offset(16384) == 0, "row 16384 -> chunk 2, off 0");

    // Verify no 4-cell QSA block ever crosses a chunk boundary.
    for (int64_t blk = 0; blk < 10000; ++blk) {
        const int64_t r0 = blk * 4;
        const int c0 = hk_chunk_index(r0);
        const int c3 = hk_chunk_index(r0 + 3);
        if (c0 != c3) {
            check(false, "4-cell block crossed chunk boundary");
            break;
        }
    }
}

void test_cross_chunk_rw_and_copy() {
    using namespace strata::poly;
    MockAllocator mock;
    {
        HkChunkedMirror m;
        // 3 sequences, 2 layers, 4 planes (two sizes, like Q8_0: 64 B codes, 16 B scales)
        m.init(/*n_seq=*/3, /*n_slots=*/2, /*plane_row_bytes=*/{64, 64, 16, 16}, /*max_context=*/24576, mock.ops());
        check(m.initialized(), "mirror initialized");
        check(m.max_chunks() == 3, "max_chunks == 3 for 24576 context");
        check(m.chunk_rows() == 8192, "chunk_rows == 8192");

        // Record fixed device table addresses before any chunks are allocated.
        uint8_t* const* tbl_s0_l1_p0 = m.device_chunk_table(0, 1, 0);
        uint8_t* const* tbl_s1_l1_p2 = m.device_chunk_table(1, 1, 2);

        m.ensure_rows(0, 1);
        check(m.allocated_chunks(0) == 1, "seq 0 has 1 chunk for row 1");
        check(m.allocated_chunks(1) == 0, "seq 1 remains lazy at 0 chunks");
        check(m.device_chunk_table(0, 1, 0) == tbl_s0_l1_p0, "device table address fixed after 1st chunk");

        m.ensure_rows(0, 8192);
        check(m.allocated_chunks(0) == 1, "row 8192 still fits in chunk 0");
        m.ensure_rows(0, 8193);
        check(m.allocated_chunks(0) == 2, "row 8193 allocates chunk 1");
        m.ensure_rows(0, 16385);
        check(m.allocated_chunks(0) == 3, "row 16385 allocates chunk 2");
        check(m.device_chunk_table(0, 1, 0) == tbl_s0_l1_p0, "device table address fixed across all 3 chunks");

        // Write a deterministic pattern spanning chunk 0 -> chunk 1 -> chunk 2: rows [8188, 16390)
        const int64_t first = 8188;
        const int64_t count = 16390 - first;   // 8202 rows, crossing BOTH 8192 and 16384!
        const size_t rb0 = 64, rb2 = 16;
        std::vector<uint8_t> src0((size_t) count * rb0), src2((size_t) count * rb2);
        for (int64_t i = 0; i < count; ++i) {
            const int64_t r = first + i;
            for (size_t b = 0; b < rb0; ++b) src0[(size_t) i * rb0 + b] = (uint8_t) ((r * 31 + b * 7) & 0xFF);
            for (size_t b = 0; b < rb2; ++b) src2[(size_t) i * rb2 + b] = (uint8_t) ((r * 13 + b * 5 + 3) & 0xFF);
        }
        m.copy_to_host_chunks(0, 1, 0, first, count, src0.data());
        m.copy_to_host_chunks(0, 1, 2, first, count, src2.data());

        // Read back across boundaries and verify exact match.
        std::vector<uint8_t> out0((size_t) count * rb0, 0), out2((size_t) count * rb2, 0);
        m.copy_from_host_chunks(0, 1, 0, first, count, out0.data());
        m.copy_from_host_chunks(0, 1, 2, first, count, out2.data());
        check(out0 == src0, "cross-chunk copy_to/copy_from exact match (plane 0)");
        check(out2 == src2, "cross-chunk copy_to/copy_from exact match (plane 2)");

        // Verify for_each_chunk_span visits exact 3 spans: [8188..8192), [8192..16384), [16384..16390)
        std::vector<std::pair<int64_t, int64_t>> spans;
        m.for_each_chunk_span(0, 1, 0, first, count, [&](const uint8_t*, int64_t r0, int64_t cnt) {
            spans.push_back({r0, cnt});
        });
        check(spans.size() == 3 && spans[0] == std::pair<int64_t, int64_t>(8188, 4) &&
                  spans[1] == std::pair<int64_t, int64_t>(8192, 8192) &&
                  spans[2] == std::pair<int64_t, int64_t>(16384, 6),
              "for_each_chunk_span splits [8188, 16390) into exact 3 chunk-aligned spans");

        // Cross-sequence copy_between_mirrors across all 3 chunks.
        m.ensure_rows(1, 16390);
        check(m.device_chunk_table(1, 1, 2) == tbl_s1_l1_p2, "seq 1 device table address fixed");
        m.copy_between_mirrors(0, 1, 1, 0, first, count);
        m.copy_between_mirrors(0, 1, 1, 2, first, count);
        std::vector<uint8_t> cpy0((size_t) count * rb0, 0), cpy2((size_t) count * rb2, 0);
        m.copy_from_host_chunks(1, 1, 0, first, count, cpy0.data());
        m.copy_from_host_chunks(1, 1, 2, first, count, cpy2.data());
        check(cpy0 == src0 && cpy2 == src2, "copy_between_mirrors exact match across 3 chunks");

        // Zero middle slice [8190, 8196) on seq 1, verify seq 0 untouched and seq 1 zeroed cleanly.
        m.zero_host_chunks(1, 1, 0, 8190, 6);
        std::vector<uint8_t> after_zero((size_t) count * rb0, 0);
        m.copy_from_host_chunks(1, 1, 0, first, count, after_zero.data());
        bool zero_ok = true;
        for (int64_t i = 0; i < count && zero_ok; ++i) {
            const int64_t r = first + i;
            for (size_t b = 0; b < rb0; ++b) {
                const uint8_t want = (r >= 8190 && r < 8196) ? 0u : src0[(size_t) i * rb0 + b];
                if (after_zero[(size_t) i * rb0 + b] != want) zero_ok = false;
            }
        }
        check(zero_ok, "zero_host_chunks zeroes exact cross-boundary range without touching neighbors");
        std::vector<uint8_t> s0_still((size_t) count * rb0, 0);
        m.copy_from_host_chunks(0, 1, 0, first, count, s0_still.data());
        check(s0_still == src0, "zero_host_chunks on seq 1 does not affect seq 0");
    }
    check(mock.live_chunks.empty(), "destructor frees all host chunks");
    check(mock.live_tables.empty(), "destructor frees all device tables");
}

void test_pool_capping_and_rollback() {
    using namespace strata::poly;
    MockAllocator mock;
    {
        HkChunkedMirror m;
        // 2 sequences, 3 layers, 2 planes with distinct sizes (32 B and 16 B) => 3 chunks per size per chunk-index
        m.init(/*n_seq=*/2, /*n_slots=*/3, /*plane_row_bytes=*/{32, 16}, /*max_context=*/32768, mock.ops(),
               /*max_pool_per_size=*/4);

        // Grow seq 0 to 4 chunks (32768 rows): 4 * 3 = 12 chunks of size A, 12 chunks of size B (24 live)
        m.ensure_rows(0, 32768);
        check(m.allocated_chunks(0) == 4 && m.live_chunks() == 24, "seq 0 grew to 4 chunks (24 live)");
        check(mock.live_chunks.size() == 24, "24 live allocations in mock");

        // Write sentinel in chunk 0 before releasing excess.
        std::vector<uint8_t> keep_data(32, 0x42);
        m.copy_to_host_chunks(0, 0, 0, 100, 1, keep_data.data());

        // Release excess keeping 1 chunk: 9 chunks of each size released -> pool caps at 4 per size (8 pooled), 10 freed!
        const size_t freed = m.release_excess(0, /*keep_chunks=*/1);
        check(freed > 0, "release_excess reports freed bytes");
        check(m.allocated_chunks(0) == 1, "seq 0 retains 1 chunk");
        check(m.live_chunks() == 6, "6 live chunks remain (3 slots x 2 planes x 1 chunk)");
        check(m.pooled_chunks_for_bytes(m.plane_chunk_bytes(0)) == 4, "pool capped at 4 for plane 0 size");
        check(m.pooled_chunks_for_bytes(m.plane_chunk_bytes(1)) == 4, "pool capped at 4 for plane 1 size");
        check(m.pooled_chunks() == 8, "total pooled chunks == 8");
        check(mock.live_chunks.size() == 14, "6 live + 8 pooled = 14 chunks retained; 10 freed back to OS");
        check(mock.free_calls == 10, "exact 10 excess chunks freed back to OS");

        // Verify chunk 0 data preserved after release_excess.
        std::vector<uint8_t> read_back(32, 0);
        m.copy_from_host_chunks(0, 0, 0, 100, 1, read_back.data());
        check(read_back == keep_data, "chunk 0 data intact after release_excess(1)");

        // Verify device table slots >= 1 were nulled on release_excess.
        const auto& dev_tbl = mock.live_tables[const_cast<uint8_t**>(m.device_chunk_table(0, 0, 0))];
        check(dev_tbl[0] != nullptr && dev_tbl[1] == nullptr && dev_tbl[2] == nullptr && dev_tbl[3] == nullptr,
              "device table slots >= keep_chunks nulled after release_excess");

        // Now test atomic rollback on allocation failure mid-way through growing seq 1 to 3 chunks
        // (needs 9 chunks of size A and 9 of size B = 18 total; 8 come from pool, 10 need fresh alloc; fail after 3 fresh!)
        const size_t allocs_before = mock.alloc_calls;
        const size_t frees_before = mock.free_calls;
        mock.fail_after_allocs = allocs_before + 3;
        bool threw_oom = false;
        try {
            m.ensure_rows(1, 20000);
        } catch (const HkMirrorOutOfMemory&) {
            threw_oom = true;
        }
        check(threw_oom, "ensure_rows throws HkMirrorOutOfMemory on allocation failure");
        check(m.allocated_chunks(1) == 0, "failed ensure_rows leaves seq 1 allocated_chunks unchanged (0)");
        check(m.live_chunks() == 6, "failed ensure_rows leaves live_chunks unchanged (6)");
        check(m.pooled_chunks() == 8, "failed ensure_rows restores all pooled chunks (8)");
        check(mock.live_chunks.size() == 14, "failed ensure_rows leaks zero chunks");
        check(mock.free_calls == frees_before + 3, "all 3 freshly allocated chunks freed during rollback");

        // Lift failure cap and verify seq 1 reuses the 8 pooled chunks cleanly!
        mock.fail_after_allocs = SIZE_MAX;
        const size_t allocs_pre_reuse = mock.alloc_calls;
        m.ensure_rows(1, 8192);   // needs 6 chunks (3 of each size) -> ALL 6 served from pool (0 OS allocs!)
        check(mock.alloc_calls == allocs_pre_reuse, "pool reuse served all 6 chunks with 0 fresh allocations");
        check(m.pooled_chunks() == 2, "2 pooled chunks remain after reusing 6 of 8");
        check(m.allocated_chunks(1) == 1 && m.live_chunks() == 12, "seq 1 has 1 chunk, 12 total live");
    }
    check(mock.live_chunks.empty() && mock.live_tables.empty(), "clean teardown after pool & rollback tests");
}

void test_small_context_sizing() {
    using namespace strata::poly;
    MockAllocator mock;
    {
        HkChunkedMirror m;
        m.init(/*n_seq=*/2, /*n_slots=*/1, /*plane_row_bytes=*/{288, 288}, /*max_context=*/2048, mock.ops());
        check(m.max_chunks() == 1, "max_chunks == 1 for max_context == 2048");
        check(m.chunk_rows() == 2048, "chunk_rows capped to 2048 for small max_context");
        m.ensure_rows(0, 2048);
        std::vector<uint8_t> row(288, 0x7E), out(288, 0);
        m.copy_to_host_chunks(0, 0, 0, 2047, 1, row.data());
        m.copy_from_host_chunks(0, 0, 0, 2047, 1, out.data());
        check(out == row, "small-context boundary row 2047 round-trips cleanly");
    }
    check(mock.live_chunks.empty() && mock.live_tables.empty(), "clean teardown for small context");
}

void test_tag_encoding_and_epoch_wraparound() {
    using namespace strata::poly;
    // Tag packing/unpacking across boundary epochs and block indices
    for (uint32_t ep : {1u, 2u, 17u, 2048u, kHkMaxEpoch}) {
        for (uint32_t blk : {0u, 1u, 4095u, 65535u, kHkBlkMask - 1u}) {
            const uint32_t tag = hk_pack_shared_tag(ep, blk);
            check(tag != 0u, "packed tag is never 0");
            check(hk_tag_epoch(tag) == ep, "hk_tag_epoch round-trip");
            check(hk_tag_blk(tag) == blk, "hk_tag_blk round-trip");
        }
    }
    // Distinct epochs with identical block id never collide
    check(hk_pack_shared_tag(1u, 0u) != hk_pack_shared_tag(2u, 0u), "distinct epochs have distinct tags for blk 0");
    check(hk_pack_shared_tag(1u, 100u) != hk_pack_shared_tag(4095u, 100u), "distinct epochs have distinct tags for blk 100");

    // Set mapping bijectivity for consecutive blocks of same epoch, and spread across epochs for blk 0
    for (int sets : {32, 64, 128, 33}) {
        std::unordered_set<int> seen;
        for (int b = 0; b < sets; ++b) seen.insert(hk_shared_set((uint32_t) b, 1u, sets));
        check((int) seen.size() == sets, "hk_shared_set is bijective across consecutive blocks");
        std::unordered_set<int> sink_sets;
        for (uint32_t ep = 1; ep <= 4; ++ep) sink_sets.insert(hk_shared_set(0u, ep, sets));
        check(sink_sets.size() == 4, "hk_shared_set spreads blk 0 of epochs 1..4 across distinct sets");
    }

    // Epoch table initialization and exact wraparound at 4095
    HkEpochTable tbl;
    tbl.init(3);
    check(tbl.size() == 3 && tbl.epoch(0) == 1 && tbl.epoch(1) == 2 && tbl.epoch(2) == 3,
          "HkEpochTable::init assigns epochs 1..n_seq");
    check(tbl.next_epoch() == 4, "next_epoch starts at n_seq + 1");

    // Bump until next_epoch reaches kHkMaxEpoch (4095) and is handed out -> no wrap yet
    uint32_t last_ep = 3;
    int bumps = 0;
    while (tbl.next_epoch() <= kHkMaxEpoch) {
        const auto res = tbl.bump(bumps % 3);
        check(!res.wrapped, "no premature wrap before 4095");
        check(res.new_epoch == last_ep + 1, "monotonic epoch increment");
        last_ep = res.new_epoch;
        ++bumps;
    }
    check(last_ep == kHkMaxEpoch, "reached exact max epoch 4095 before wrap");
    check(tbl.next_epoch() == kHkMaxEpoch + 1, "next_epoch is 4096 right before wrap");

    // Next bump MUST wrap, signal wrapped == true, and reassign fresh epochs 1, 2, 3!
    const auto w = tbl.bump(1);
    check(w.wrapped, "wraparound triggers when next_epoch > 4095");
    check(tbl.epoch(0) == 1 && tbl.epoch(1) == 2 && tbl.epoch(2) == 3, "wraparound reassigns 1..n_seq");
    check(w.new_epoch == 2 && tbl.next_epoch() == 4, "wraparound returns seq 1's fresh epoch and next_epoch == 4");

    // Subsequent bump after wrap continues monotonically from 4 without wrapping.
    const auto after = tbl.bump(0);
    check(!after.wrapped && after.new_epoch == 4 && tbl.epoch(0) == 4 && tbl.epoch(1) == 2 && tbl.epoch(2) == 3,
          "post-wrap bump updates only target seq");
}

void test_batched_sync_and_upload_rollback() {
    using namespace strata::poly;
    MockAllocator mock;
    {
        HkChunkedMirror m;
        // 2 seqs * 3 slots * 2 planes = 12 tables
        m.init(/*n_seq=*/2, /*n_slots=*/3, /*plane_row_bytes=*/{64, 32}, /*max_context=*/24576, mock.ops());
        check(mock.table_uploads == 12, "init uploaded all 12 tables");
        check(mock.sync_calls == 1, "init called sync_tables ONCE across all 12 tables");

        // Growing seq 0 to 2 chunks uploads 6 tables (3 slots * 2 planes) and syncs ONCE.
        m.ensure_rows(0, 16384);
        check(mock.table_uploads == 18, "ensure_rows uploaded 6 tables for seq 0");
        check(mock.sync_calls == 2, "ensure_rows called sync_tables ONCE");

        // Write sentinel into chunk 1 so we verify data survives failed release_excess.
        std::vector<uint8_t> sentinel(64, 0x5C);
        m.copy_to_host_chunks(0, 2, 0, 9000, 1, sentinel.data());
        uint8_t* const orig_c1_slot0 = m.host_chunk(0, 0, 0, 1);
        uint8_t* const orig_c1_slot2 = m.host_chunk(0, 2, 0, 1);
        const size_t live_before = m.live_chunks();
        const size_t frees_before = mock.free_calls;

        // Fail upload_table midway through release_excess (after 2 of 6 tables uploaded).
        mock.fail_after_uploads = mock.table_uploads + 2;
        bool threw_rel = false;
        try {
            (void) m.release_excess(0, /*keep_chunks=*/1);
        } catch (const std::runtime_error&) {
            threw_rel = true;
        }
        check(threw_rel, "release_excess propagates upload_table exception");
        check(m.allocated_chunks(0) == 2, "failed release_excess preserves allocated_chunks == 2");
        check(m.live_chunks() == live_before && mock.free_calls == frees_before,
              "failed release_excess frees or pools zero chunks");
        check(m.host_chunk(0, 0, 0, 1) == orig_c1_slot0 && m.host_chunk(0, 2, 0, 1) == orig_c1_slot2,
              "failed release_excess restores host chunk pointers");
        std::vector<uint8_t> readback(64, 0);
        m.copy_from_host_chunks(0, 2, 0, 9000, 1, readback.data());
        check(readback == sentinel, "failed release_excess preserves chunk 1 payload intact");

        // Now allow uploads again and verify release_excess succeeds with ONE sync_tables call.
        mock.fail_after_uploads = SIZE_MAX;
        const size_t syncs_before_rel = mock.sync_calls;
        const size_t uploads_before_rel = mock.table_uploads;
        const size_t freed = m.release_excess(0, /*keep_chunks=*/1);
        check(freed == (size_t) kHkChunkRows * (64 + 32) * 3, "successful release_excess returns exact freed bytes");
        check(m.allocated_chunks(0) == 1, "successful release_excess trims to 1 chunk");
        check(mock.table_uploads == uploads_before_rel + 6, "release_excess uploaded 6 tables");
        check(mock.sync_calls == syncs_before_rel + 1, "release_excess called sync_tables ONCE");
        const auto& dev_tbl0 = mock.live_tables.at(const_cast<uint8_t**>(m.device_chunk_table(0, 0, 0)));
        check(dev_tbl0[0] != nullptr && dev_tbl0[1] == nullptr, "device chunk table reflects trimmed tail");

        // Verify ensure_rows rolls back cleanly when upload_table throws mid-batch (re-nulling touched tables).
        const size_t live_before_grow = mock.live_chunks.size();
        const size_t pooled_before_grow = m.pooled_chunks();
        mock.fail_after_uploads = mock.table_uploads + 3;
        bool threw_grow = false;
        try {
            m.ensure_rows(0, 16384);
        } catch (const std::runtime_error&) {
            threw_grow = true;
        }
        check(threw_grow, "ensure_rows propagates upload_table exception");
        check(m.allocated_chunks(0) == 1, "failed ensure_rows upload preserves allocated_chunks == 1");
        check(m.host_chunk(0, 0, 0, 1) == nullptr, "failed ensure_rows upload clears host_chunk[1]");
        check(mock.live_chunks.size() == live_before_grow && m.pooled_chunks() == pooled_before_grow,
              "failed ensure_rows upload leaks zero chunks and restores pool");
        mock.fail_after_uploads = SIZE_MAX;
    }
    check(mock.live_chunks.empty() && mock.live_tables.empty(), "clean teardown after upload rollback tests");
}

void test_async_grow_skips_sync_but_syncs_shrink_and_rollback() {
    using namespace strata::poly;
    MockAllocator mock;
    {
        HkChunkedMirror m;
        HkChunkOps ops = mock.ops();
        ops.sync_on_grow = false;
        m.init(/*n_seq=*/2, /*n_slots=*/2, /*plane_row_bytes=*/{64, 64}, /*max_context=*/24576, std::move(ops));
        check(mock.sync_calls == 1, "sync_on_grow=false still calls sync_tables once in init()");

        // Monotonic grows: 0 -> 1 -> 2 -> 3 chunks MUST NOT call sync_tables().
        m.ensure_rows(0, 8192);
        check(mock.sync_calls == 1, "sync_on_grow=false skips sync_tables on chunk 0 grow");
        m.ensure_rows(0, 16384);
        check(mock.sync_calls == 1, "sync_on_grow=false skips sync_tables on chunk 1 grow");
        m.ensure_rows(0, 24576);
        check(mock.sync_calls == 1, "sync_on_grow=false skips sync_tables on chunk 2 grow");
        check(m.allocated_chunks(0) == 3, "seq 0 grew to 3 chunks without syncing");

        // release_excess() MUST STILL call sync_tables() before detaching chunks.
        const size_t freed = m.release_excess(0, /*keep_chunks=*/1);
        check(freed > 0, "release_excess freed chunks");
        check(mock.sync_calls == 2, "sync_on_grow=false still calls sync_tables on release_excess()");

        // ensure_rows() upload failure rollback MUST STILL call sync_tables() before releasing rolled-back chunks.
        mock.fail_after_uploads = mock.table_uploads + 2;
        bool threw = false;
        try {
            m.ensure_rows(0, 16384);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "ensure_rows throws on upload_table failure when sync_on_grow=false");
        check(mock.sync_calls == 3, "sync_on_grow=false still calls sync_tables on ensure_rows rollback");
        mock.fail_after_uploads = SIZE_MAX;
    }
    check(mock.live_chunks.empty() && mock.live_tables.empty(), "clean teardown after sync_on_grow=false test");
}

}  // namespace

int main() {
    test_chunk_boundary_math();
    test_cross_chunk_rw_and_copy();
    test_pool_capping_and_rollback();
    test_small_context_sizing();
    test_tag_encoding_and_epoch_wraparound();
    test_batched_sync_and_upload_rollback();
    test_async_grow_skips_sync_but_syncs_shrink_and_rollback();
    if (g_failed != 0) {
        std::fprintf(stderr, "hk_chunked_mirror_test: %d checks FAILED\n", g_failed);
        return 1;
    }
    std::printf("hk_chunked_mirror_test: ALL PASSED\n");
    return 0;
}
