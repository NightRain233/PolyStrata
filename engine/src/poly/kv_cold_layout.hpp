// src/poly/kv_cold_layout.hpp - File-backed cold KV layout math (planar vs compact row-interleaved)
// and VM-page-aware miss-run coalescing planner.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace strata::poly {

struct KvColdLayout {
    static constexpr int kMaxPlanes = 4;
    static constexpr size_t kChunkRows = 512;

    bool interleaved = false;
    int n_planes = 0;                          ///< 2 for NVFP4/FP16 (K, V), 4 for Q8_0 (Kc, Vc, Ks, Vs)
    std::array<size_t, 4> row_bytes{};         ///< bytes per row for each plane
    std::array<size_t, 4> plane_in_row{};      ///< byte offset of plane p inside one interleaved row
    std::array<int64_t, 4> plane_off{};        ///< legacy plane-split byte offset within a layer
    size_t row_stride = 0;                     ///< sum(row_bytes[0..n_planes-1])
    int64_t layer_stride = 0;                  ///< 4096-byte aligned layer stride
    int64_t file_bytes = 0;                    ///< n_layers * layer_stride

    void reset() noexcept { *this = KvColdLayout{}; }

    void init(int n_layers, int64_t max_ctx, int planes, const size_t* rb, bool use_interleaved) noexcept {
        reset();
        if (n_layers <= 0 || max_ctx < 0 || planes <= 0 || planes > kMaxPlanes || !rb) return;
        interleaved = use_interleaved;
        n_planes = planes;
        size_t in_row = 0;
        int64_t planar_off = 0;
        for (int p = 0; p < planes; ++p) {
            const size_t b = rb[p];
            row_bytes[(size_t) p] = b;
            plane_in_row[(size_t) p] = in_row;
            in_row += b;
            plane_off[(size_t) p] = planar_off;
            const int64_t raw = max_ctx * (int64_t) b;
            planar_off += (raw + 4095) & ~int64_t(4095);
        }
        row_stride = in_row;
        if (interleaved) {
            const int64_t raw = max_ctx * (int64_t) row_stride;
            layer_stride = (raw + 4095) & ~int64_t(4095);
        } else {
            layer_stride = planar_off;
        }
        file_bytes = (int64_t) n_layers * layer_stride;
    }

    int64_t plane_offset(int cold_layer, int plane, int64_t row) const noexcept {
        return (int64_t) cold_layer * layer_stride +
               plane_off[(size_t) plane] +
               row * (int64_t) row_bytes[(size_t) plane];
    }

    int64_t row_offset(int cold_layer, int64_t row) const noexcept {
        return (int64_t) cold_layer * layer_stride + row * (int64_t) row_stride;
    }

    void pack_rows(const uint8_t* const* plane_src, size_t n_rows, uint8_t* dst) const noexcept {
        if (n_rows == 0 || n_planes <= 0 || row_stride == 0) return;
        for (size_t r = 0; r < n_rows; ++r) {
            uint8_t* row_dst = dst + r * row_stride;
            for (int p = 0; p < n_planes; ++p) {
                const size_t rb = row_bytes[(size_t) p];
                if (rb == 0) continue;
                std::memcpy(row_dst + plane_in_row[(size_t) p], plane_src[p] + r * rb, rb);
            }
        }
    }

    void unpack_rows(const uint8_t* src, size_t n_rows, uint8_t* const* plane_dst) const noexcept {
        if (n_rows == 0 || n_planes <= 0 || row_stride == 0) return;
        for (size_t r = 0; r < n_rows; ++r) {
            const uint8_t* row_src = src + r * row_stride;
            for (int p = 0; p < n_planes; ++p) {
                const size_t rb = row_bytes[(size_t) p];
                if (rb == 0 || !plane_dst[p]) continue;
                std::memcpy(plane_dst[p] + r * rb, row_src + plane_in_row[(size_t) p], rb);
            }
        }
    }
};

struct KvColdMissItem {
    int32_t blk;
    int32_t slot;
};

struct KvColdMissRun {
    int start;
    int len;
};

/// Read-only direct-mounted 4096-row interleaved cold-KV block backed by an open POSIX FD
/// (either an on-disk `.bcs` block file pinned via DiskMountedLease or a detached sparse temp FD).
struct MountedKvBlock {
    std::shared_ptr<const void> lease;  ///< keeps FD + DiskConversationStore reading_ refcount (or KvColdDetached) alive
    int fd = -1;
    int64_t base_offset = 0;            ///< byte offset of (cold_layer=0, local_row=0) inside fd
    int64_t layer_stride = 0;           ///< byte stride between cold_layer and cold_layer+1 inside fd
};

/// Ownership handle for a detached unlinked sparse cold-KV temp file moved out of Qwen4 on async disk park.
struct KvColdDetached {
    int fd = -1;
    KvColdLayout layout;
    int n_layers = 0;
    uint64_t approx_bytes = 0;          ///< approximate resident sparse bytes on disk for free-space floor accounting

    KvColdDetached() = default;
    ~KvColdDetached() noexcept {
#if !defined(_WIN32)
        if (fd >= 0) ::close(fd);
#endif
        fd = -1;
    }
    KvColdDetached(const KvColdDetached&) = delete;
    KvColdDetached& operator=(const KvColdDetached&) = delete;
};

/// Result of detaching live cold KV state on room-switch park (zero-copy FD move + snapshot of prior mounted blocks).
struct DiskKvColdDetach {
    std::shared_ptr<KvColdDetached> detached;
    std::vector<MountedKvBlock> prev_mounted;
};

inline void build_kv_cold_miss_runs(const KvColdMissItem* sorted_items, int n_miss, size_t block_bytes,
                                    bool allow_gap_coalesce, std::vector<KvColdMissRun>& runs_out,
                                    int32_t split_block_mod = 0) {
    runs_out.clear();
    if (!sorted_items || n_miss <= 0) return;

    constexpr int kMaxContigBlks = 32;
    constexpr int kMaxGapBlks = 5;
    constexpr size_t kMaxGapSpanBytes = 16384;

    const int64_t max_gap_span_blks = block_bytes > 0 ? (int64_t) (kMaxGapSpanBytes / block_bytes) : 0;
    runs_out.reserve((size_t) n_miss);

    for (int i = 0; i < n_miss; ) {
        const int64_t first_blk = sorted_items[i].blk;
        int64_t prev_blk = first_blk;
        bool has_gap = false;
        int len = 1;
        while (i + len < n_miss) {
            const int64_t next_blk = sorted_items[i + len].blk;
            if (split_block_mod > 0 && (next_blk / split_block_mod) != (first_blk / split_block_mod)) {
                break;
            }
            const int64_t step = next_blk - prev_blk;
            if (step == 0) {
                // Defensive: GPU mark-dedup prevents duplicate blocks, keep inside run without advancing span.
                ++len;
                continue;
            }
            const int64_t span_blks = next_blk - first_blk + 1;
            if (step == 1) {
                if (!has_gap) {
                    if (span_blks <= kMaxContigBlks) {
                        prev_blk = next_blk;
                        ++len;
                        continue;
                    }
                } else {
                    if (span_blks <= max_gap_span_blks) {
                        prev_blk = next_blk;
                        ++len;
                        continue;
                    }
                }
            } else if (allow_gap_coalesce && step >= 2 && step <= kMaxGapBlks) {
                if (span_blks <= max_gap_span_blks) {
                    has_gap = true;
                    prev_blk = next_blk;
                    ++len;
                    continue;
                }
            }
            break;
        }
        runs_out.push_back({i, len});
        i += len;
    }
}

}  // namespace strata::poly
