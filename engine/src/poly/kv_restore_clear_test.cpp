// What a conversation restore must zero in a Qwen4 K/V cache, and where it may write
// (strata/core/kv_restore_clear.hpp).  The GPU side of the same clear runs in poly_regression_test.cpp.
#include "kv_restore_clear.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::core;

static int fails = 0;
static void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++fails;
        std::fprintf(stderr, "FAIL kv_restore_clear_test: %s\n", what.c_str());
    }
}

int main() {
    // --kv-resident cuts the attention caches; indexer pools keep all of max_context.
    expect(kv_restore_cap_rows(128, 0) == 128, "cap_rows without --kv-resident");
    expect(kv_restore_cap_rows(128, 24) == 24, "cap_rows with --kv-resident 24");
    expect(kv_restore_cap_rows(128, 128) == 128, "cap_rows with --kv-resident == max_context");
    expect(kv_restore_cap_rows(128, 4096) == 128, "cap_rows with --kv-resident > max_context");

    // The QSA index block holding row pos was not reloaded: blocks end at (b + 1) * idx_block - 1.
    expect(kv_restore_first_idx_block(0, 64) == 0, "first stale idx block at pos 0");
    expect(kv_restore_first_idx_block(1, 64) == 0, "first stale idx block at pos 1");
    expect(kv_restore_first_idx_block(63, 64) == 0, "first stale idx block at pos 63");
    expect(kv_restore_first_idx_block(64, 64) == 1, "first stale idx block at pos 64");
    expect(kv_restore_first_idx_block(70, 64) == 1, "first stale idx block at pos 70");
    expect(kv_restore_first_idx_block(128, 64) == 2, "first stale idx block at pos 128");
    expect(kv_restore_first_idx_block(128, 0) == 0, "first stale idx block without indexer");

    // Plain allocation (no VMM reservation): all rows up to the caller's cap are cleared.
    {
        std::vector<uint8_t> buf(8 * 16, 0);
        KvRestoreRange r = kv_restore_range(buf.data(), 16, 3, 8, nullptr);
        expect(r.stride == 16 && r.first_row == 3 && r.end_row == 8 && r.clear_end == 8 && r.skipped_rows == 0,
               "plain fp16 rows [3, 8)");
        expect(kv_restore_owner_of(buf.data(), nullptr, 0) == nullptr, "no owners");
    }

    // A VMM reservation maps only a prefix (rounded up to whole rows here): rows past mapped are skipped,
    // rows past the caller's cap (--kv-resident) are never in range, and the reservation's stride wins.
    {
        KvRestoreOwner owner;
        owner.base = (uintptr_t) 0x100000;
        owner.bytes = 32;
        owner.reserved = 10 * 32;  // 10 rows reserved
        owner.mapped = 5 * 32;     // 5 rows mapped so far
        const void* p = (const void*) owner.base;
        expect(kv_restore_owner_of(p, &owner, 1) == &owner, "owner found by base");
        // Caller asks for rows [2, 12) (row 12 is beyond what was reserved at all).
        KvRestoreRange r = kv_restore_range(p, 8, 2, 12, &owner);
        expect(r.stride == 32, "owner stride replaces the caller's row_bytes");
        expect(r.total_rows == 10, "owner clamps row1 to reserved rows");
        expect(r.mapped_rows == 5, "owner maps 5 rows");
        expect(r.first_row == 2 && r.end_row == 10 && r.clear_end == 5, "clear ends at the mapped prefix");
        expect(r.skipped_rows == 5, "rows [5, 10) skipped as unmapped");
        // pos past the mapped prefix: nothing is addressed (no sync fault, no clear).
        KvRestoreRange r2 = kv_restore_range(p, 8, 6, 10, &owner);
        expect(r2.first_row == 6 && r2.end_row == 10 && r2.clear_end == 6 && r2.skipped_rows == 4,
               "pos past mapped prefix clears nothing");
        // Stale row range at the very end of a reservation rounded up past the requested cap: row0 >= total.
        KvRestoreRange r3 = kv_restore_range(p, 8, 12, 16, &owner);
        expect(r3.end_row == 10 && r3.clear_end == 10 && r3.skipped_rows == 0, "row0 past the reservation clears nothing");
    }

    // Q8_0 shared slab: one kv_rs_ stride row spans every layer's K/V, so a slot slice must never be the base
    // (owner lookup is by base); a slot slice inside the reservation is not an owner.
    {
        KvRestoreOwner owners[2];
        owners[0].base = (uintptr_t) 0x200000;
        owners[0].bytes = 96;  // kv_rs_ = 3 layers * 2 * 16
        owners[0].reserved = 6 * 96;
        owners[0].mapped = 6 * 96;
        owners[1].base = (uintptr_t) 0x300000;
        owners[1].bytes = 6;   // scales slab: kv_rs_ / 32 * 2
        owners[1].reserved = 6 * 6;
        owners[1].mapped = 6 * 6;
        const void* codes_base = (const void*) owners[0].base;
        const void* codes_slice = (const void*) (owners[0].base + 32);  // layer 1's codes
        expect(kv_restore_owner_of(codes_base, owners, 2) == &owners[0], "slab base matches the slab owner");
        expect(kv_restore_owner_of(codes_slice, owners, 2) == nullptr, "a slot slice is not an owner");
        KvRestoreRange r = kv_restore_range(codes_base, 16, 2, 6, &owners[0]);
        expect(r.stride == 96 && r.first_row == 2 && r.clear_end == 6,
               "slab clear uses the slab stride for every layer");
        KvRestoreRange s = kv_restore_range((const void*) owners[1].base, 2, 2, 6, &owners[1]);
        expect(s.stride == 6 && s.clear_end == 6, "scales slab clear uses the scales slab stride");
    }

    // Ring cells: physical rows to zero are [pos, ring) while pos < ring; none once pos >= ring.
    {
        KvRestoreOwner owner;
        owner.base = (uintptr_t) 0x400000;
        owner.bytes = 64;
        owner.reserved = 24 * 64;  // ring of 24 cells
        owner.mapped = 24 * 64;
        KvRestoreRange r = kv_restore_range((const void*) owner.base, 64, 10, 24, &owner);
        expect(r.first_row == 10 && r.clear_end == 24 && r.skipped_rows == 0, "ring cells [10, 24) cleared");
        KvRestoreRange none = kv_restore_range((const void*) owner.base, 64, 24, 24, &owner);
        expect(none.clear_end == none.first_row && none.skipped_rows == 0, "pos >= ring clears no ring cell");
    }

    // Index pool: kv_alloc_lazy() or seq_alloc() rows are blocks, and an unmapped tail is skipped.
    {
        KvRestoreOwner lazy;
        lazy.base = (uintptr_t) 0x500000;
        lazy.bytes = 64 * 4;  // idx_dim_ * sizeof(float)
        lazy.reserved = 8 * lazy.bytes;
        lazy.mapped = 3 * lazy.bytes;
        KvRestoreRange r = kv_restore_range((const void*) lazy.base, lazy.bytes, 2, 8, &lazy);
        expect(r.first_row == 2 && r.clear_end == 3 && r.skipped_rows == 5,
               "pool blocks [2, 8) with only 3 mapped: clear block 2, skip the rest");
    }

    // Metal metal_balanced (R2-1): a plain kv_alloc() cache starts at kv_rows_for(1) = 4096 rows while
    // max_context is larger (32768 here).  The clear must stop at the allocation's recorded capacity instead of
    // addressing rows that belong to no buffer; once cover() grows it (8192 rows) the bound follows.
    {
        expect(kv_restore_capacity_rows(4096 * 288, 288) == 4096, "capacity rows = capacity / stride");
        expect(kv_restore_capacity_rows(0, 288) == -1, "no recorded capacity leaves the caller's bound");
        std::vector<uint8_t> buf(1, 0);
        KvRestoreRange r = kv_restore_range(buf.data(), 288, 23, 32768, nullptr, 4096);
        expect(r.stride == 288 && r.total_rows == 4096 && r.clear_end == 4096 && r.skipped_rows == 0,
               "plain capacity 4096 clamps max_context 32768");
        KvRestoreRange g = kv_restore_range(buf.data(), 288, 5000, 32768, nullptr, 8192);
        expect(g.first_row == 5000 && g.total_rows == 8192 && g.clear_end == 8192,
               "grown capacity 8192 is cleared from pos 5000");
        KvRestoreRange n = kv_restore_range(buf.data(), 288, 5000, 32768, nullptr, 4096);
        expect(n.first_row == 5000 && n.end_row == 4096 && n.clear_end == 4096 && n.skipped_rows == 0,
               "pos past the current capacity addresses no row");
    }

    // Host mirrors: rows [pos, max_context) of the pinned mirror are zeroed, rows below pos stay.
    {
        std::vector<uint8_t> host(8 * 16, 0xCD);
        kv_restore_zero_host_rows(host.data(), 16, 3, 8);
        bool below = true, above = true;
        for (size_t i = 0; i < 3 * 16; ++i) below = below && host[i] == 0xCD;
        for (size_t i = 3 * 16; i < host.size(); ++i) above = above && host[i] == 0;
        expect(below && above, "host mirror rows [3, 8) zeroed, [0, 3) kept");
        kv_restore_zero_host_rows(host.data(), 16, 8, 8);
        kv_restore_zero_host_rows(nullptr, 16, 0, 8);
        kv_restore_zero_host_rows(host.data(), 0, 0, 8);
    }

    // Chunking splits only very large spans, at whole rows, and never loses or repeats a row.
    {
        expect(kv_restore_chunk_rows(64, 10) == 10, "small span is one memset");
        const int64_t big = 2 * (int64_t)(kKvRestoreMemsetBytes / 64) + 5;
        expect(kv_restore_chunk_rows(64, big) < big, "1 GiB cap splits a large span");
        int64_t done = 0;
        while (done < big) done += kv_restore_chunk_rows(64, big - done);
        expect(done == big, "chunks cover the whole span exactly");
    }

    // Metal FP16 index pool (idx_pool_f16) and KV CoW suffix prefix shift (ring == 0, pfx_len > 0):
    // physical suffix rows start at logical pfx_len, and physical index blocks start at logical pfx_blks.
    {
        int64_t v0 = 0, v1 = 0;
        // Normal non-CoW (pfx_len == 0): direct [pos, cap_rows)
        kv_restore_device_row_span(300, 1024, /*ring=*/0, /*pfx_len=*/0, v0, v1);
        expect(v0 == 300 && v1 == 1024, "direct non-CoW span [300, 1024)");
        // Metal KV CoW (pfx_len == 256): logical [300, 1024) -> physical [44, 768)
        kv_restore_device_row_span(300, 1024, /*ring=*/0, /*pfx_len=*/256, v0, v1);
        expect(v0 == 44 && v1 == 768, "Metal KV CoW span shifts pos>=pfx_len to [44, 768)");
        // Metal KV CoW with pos < pfx_len: clamps v0 to 0 so all suffix rows [0, 768) are cleared
        kv_restore_device_row_span(120, 1024, /*ring=*/0, /*pfx_len=*/256, v0, v1);
        expect(v0 == 0 && v1 == 768, "Metal KV CoW span clamps pos<pfx_len to [0, 768)");
        // Ring mode ignores pfx_len
        kv_restore_device_row_span(10, 1024, /*ring=*/24, /*pfx_len=*/256, v0, v1);
        expect(v0 == 10 && v1 == 24, "ring mode keeps [10, 24) unshifted");

        int64_t b0 = 0, blocks_alloc = 0;
        // Index pool blocks: idx_block = 64, pfx_blks = 4 (256 rows)
        kv_restore_idx_block_span(300, 1024, 1024, /*ring=*/0, /*idx_block=*/64, /*pfx_blks=*/4, b0, blocks_alloc);
        expect(b0 == 0 && blocks_alloc == 12, "Metal KV CoW idx blocks [4, 16) shift to [0, 12)");
        kv_restore_idx_block_span(400, 1024, 1024, /*ring=*/0, /*idx_block=*/64, /*pfx_blks=*/4, b0, blocks_alloc);
        expect(b0 == 2 && blocks_alloc == 12, "Metal KV CoW idx blocks [6, 16) shift to [2, 12)");
        kv_restore_idx_block_span(100, 1024, 1024, /*ring=*/0, /*idx_block=*/64, /*pfx_blks=*/4, b0, blocks_alloc);
        expect(b0 == 0 && blocks_alloc == 12, "Metal KV CoW idx blocks clamp b0<pfx_blks to 0");

        // Metal FP16 idx_pool_f16 stride: idx_dim * sizeof(uint16_t) = 128 B (half of FP32 256 B)
        const size_t f16_blk_bytes = 64 * sizeof(uint16_t);
        std::vector<uint8_t> f16_buf(12 * f16_blk_bytes, 0);
        KvRestoreRange f16_r = kv_restore_range(f16_buf.data(), f16_blk_bytes, b0, blocks_alloc, nullptr, 12);
        expect(f16_r.stride == f16_blk_bytes && f16_r.first_row == 0 && f16_r.clear_end == 12,
               "Metal FP16 idx_pool_f16 range uses FP16 block width and shifted suffix capacity");
    }

    if (fails) {
        std::fprintf(stderr, "kv_restore_clear_test: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("kv_restore_clear_test: ok\n");
    return 0;
}
