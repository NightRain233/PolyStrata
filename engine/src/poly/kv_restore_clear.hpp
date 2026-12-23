// strata/core/kv_restore_clear.hpp - what a Qwen4 conversation restore must zero in the K/V caches.
//
// A cache from Engine::kv_alloc() / kv_alloc_lazy() is a VMM reservation of which only the prefix mapped
// so far may be touched: a row past `mapped` faults instead of reading as zero.  The plan here is plain
// arithmetic so the restore-clear tests can check it without a GPU; Engine::kv_zero_rows() issues one
// cudaMemsetAsync per span and checks every one.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::core {

/// One Engine::kv_alloc() reservation holding a buffer being cleared.
struct KvRestoreOwner {
    uintptr_t base = 0;
    size_t reserved = 0;   ///< bytes reserved
    size_t mapped = 0;     ///< bytes mapped from base; the rest is left alone (zero when VMM maps it later)
    size_t bytes = 0;      ///< the reservation's row stride
};

/// True when p is the base of one of owners; lookup returns which.  A buffer is only ever cleared from
/// its own base (a shared slab's base, never a slot slice inside it).
inline const KvRestoreOwner* kv_restore_owner_of(const void* p, const KvRestoreOwner* owners, size_t n) {
    if (!p) return nullptr;
    const uintptr_t a = (uintptr_t) p;
    for (size_t i = 0; i < n; ++i)
        if (owners[i].base == a && owners[i].bytes != 0) return &owners[i];
    return nullptr;
}

/// The rows [row0, row1) of a buffer, resolved against its owning reservation (owner may be null for a
/// plain allocation).  An owner sets the row stride and both the row count and the mapped row count;
/// rows a reservation does not map yet are reported in `skipped_rows` and never addressed.
struct KvRestoreRange {
    uintptr_t base = 0;
    size_t stride = 0;
    int64_t total_rows = 0;   ///< whole rows the buffer really has, bounded by row1
    int64_t mapped_rows = 0;  ///< whole rows inside the mapped prefix
    int64_t first_row = 0;    ///< max(row0, 0)
    int64_t end_row = 0;      ///< min(row1, total_rows)
    int64_t clear_end = 0;    ///< rows [first_row, clear_end) are cleared (clear_end <= mapped_rows)
    int64_t skipped_rows = 0; ///< whole rows in [first_row, end_row) that are not mapped
};

/// Rows a plain (non-VMM) kv_alloc() buffer really has when its allocator recorded the allocated bytes (Metal's
/// metal_balanced attention caches, which grow in kv_rows_for() steps): capacity / stride, or -1 when the
/// allocator keeps no separate capacity (the caller's bound is then the real one).
inline int64_t kv_restore_capacity_rows(size_t capacity, size_t stride) {
    return (capacity != 0 && stride != 0) ? (int64_t) (capacity / stride) : -1;
}

/// Resolves rows [row0, row1).  `owner` (VMM reservation) or `plain_capacity_rows` bounds a buffer that is
/// shorter than the logical context: rows past either are not part of the buffer and are never addressed.
inline KvRestoreRange kv_restore_range(const void* p, size_t row_bytes, int64_t row0, int64_t row1,
                                       const KvRestoreOwner* owner, int64_t plain_capacity_rows = -1) {
    KvRestoreRange r;
    if (!p || row_bytes == 0 || row1 <= row0) return r;
    r.base = (uintptr_t) p;
    if (owner && owner->bytes != 0) {
        r.stride = owner->bytes;
        r.total_rows = std::min<int64_t>(row1, (int64_t) (owner->reserved / owner->bytes));
        r.mapped_rows = std::min<int64_t>(r.total_rows, (int64_t) (owner->mapped / owner->bytes));
    } else {
        r.stride = row_bytes;
        r.total_rows = plain_capacity_rows >= 0 ? std::min<int64_t>(row1, plain_capacity_rows) : row1;
        r.mapped_rows = r.total_rows;
    }
    r.first_row = row0 < 0 ? 0 : row0;
    r.end_row = r.total_rows;
    r.clear_end = std::min(r.end_row, std::max(r.first_row, r.mapped_rows));
    r.skipped_rows = r.end_row > r.clear_end ? r.end_row - r.clear_end : 0;
    return r;
}

/// Rows a kv_alloc(bytes, 1) cache got: --kv-resident can cut every attention cache below max_context.
inline int64_t kv_restore_cap_rows(int64_t max_context, int64_t kv_resident) {
    return kv_resident > 0 && kv_resident < max_context ? kv_resident : max_context;
}

/// First QSA index block not reloaded by a restore at `pos`.  Block b ends at row (b + 1) * idx_block - 1,
/// so a restore reloads blocks b < pos / idx_block; the block holding row pos (and every later one) is stale.
inline int64_t kv_restore_first_idx_block(int64_t pos, int idx_block) {
    if (idx_block <= 0 || pos <= 0) return 0;
    return pos / idx_block;
}

/// Physical [v0, v1) row span to clear in a device K/V cache on restore at logical `pos`.
/// When `ring == 0` and a Metal KV CoW prefix of `pfx_len` rows is mounted, the suffix buffer starts at logical
/// row `pfx_len`, so logical [pos, cap_rows) shifts to physical [max(0, pos - pfx_len), max(0, cap_rows - pfx_len)).
inline void kv_restore_device_row_span(int64_t pos, int64_t cap_rows, int ring, int64_t pfx_len,
                                       int64_t& v0, int64_t& v1) {
    v0 = pos < 0 ? 0 : pos;
    v1 = ring > 0 ? std::min<int64_t>(ring, cap_rows) : cap_rows;
    if (ring == 0 && pfx_len > 0) {
        v0 = std::max<int64_t>(0, v0 - pfx_len);
        v1 = std::max<int64_t>(0, v1 - pfx_len);
    }
}

/// Physical [b0, blocks_alloc) index-block span to clear in a QSA index pool (FP32 or Metal FP16).
/// When `ring == 0` and a Metal KV CoW prefix of `pfx_blks` index blocks is mounted, both bounds shift by `pfx_blks`.
inline void kv_restore_idx_block_span(int64_t pos, int64_t cap_rows, int64_t max_context, int ring,
                                      int idx_block, int64_t pfx_blks,
                                      int64_t& b0, int64_t& blocks_alloc) {
    if (idx_block <= 0) {
        b0 = 0;
        blocks_alloc = 0;
        return;
    }
    b0 = kv_restore_first_idx_block(pos, idx_block);
    blocks_alloc = ring == 0
        ? (cap_rows + idx_block - 1) / idx_block
        : (max_context + idx_block - 1) / idx_block;
    if (ring == 0 && pfx_blks > 0) {
        b0 = std::max<int64_t>(0, b0 - pfx_blks);
        blocks_alloc = std::max<int64_t>(0, blocks_alloc - pfx_blks);
    }
}

/// Zeroes rows [row0, rows) of a host mirror of a cache; host mirrors always hold all max_context rows.
inline void kv_restore_zero_host_rows(void* p, size_t row_bytes, int64_t row0, int64_t rows) {
    if (!p || row_bytes == 0 || row0 >= rows) return;
    if (row0 < 0) row0 = 0;
    std::memset((uint8_t*) p + (size_t) row0 * row_bytes, 0, (size_t) (rows - row0) * row_bytes);
}

/// At most this many bytes go into one cudaMemsetAsync; a larger span is split at whole rows.
inline constexpr size_t kKvRestoreMemsetBytes = (size_t) 1 << 30;
inline int64_t kv_restore_chunk_rows(size_t stride, int64_t remaining) {
    if (stride == 0) return remaining;
    const int64_t per_call = (int64_t) std::max<size_t>(1, kKvRestoreMemsetBytes / stride);
    return std::min(remaining, per_call);
}

}  // namespace strata::core
