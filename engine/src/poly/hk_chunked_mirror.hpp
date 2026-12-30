// src/poly/hk_chunked_mirror.hpp - Lazy 8192-row chunked pinned host mirror and epoch tag table
// for multi-sequence host-resident attention K/V (--batch > 0 + --kv-block-cache).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::poly {

// Chunk and 64-bit tag constants shared between host management and qwen4_hostkv.cu.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_HK_HD __host__ __device__
#else
#define STRATA_HK_HD
#endif

inline constexpr int kHkChunkShift = 13;
inline constexpr int kHkChunkRows  = 1 << kHkChunkShift;   // 8192 (exact multiple of 4-cell QSA blocks)
inline constexpr int kHkChunkMask  = kHkChunkRows - 1;
inline constexpr int kHkEpochShift = 20;
inline constexpr uint32_t kHkBlkMask  = (1u << kHkEpochShift) - 1u;   // 1,048,575 -> up to 1,048,574 blocks (4.19M tok)
inline constexpr uint32_t kHkMaxEpoch = (1u << (32 - kHkEpochShift)) - 1u;   // 4095 (epochs 1..4095)

STRATA_HK_HD constexpr uint32_t hk_pack_shared_tag(uint32_t epoch, uint32_t blk) noexcept {
    return (epoch << kHkEpochShift) | ((blk + 1u) & kHkBlkMask);
}

STRATA_HK_HD constexpr uint32_t hk_tag_epoch(uint32_t tag) noexcept { return tag >> kHkEpochShift; }

STRATA_HK_HD constexpr uint32_t hk_tag_blk(uint32_t tag) noexcept { return (tag & kHkBlkMask) - 1u; }

STRATA_HK_HD constexpr int hk_chunk_index(int64_t row) noexcept { return (int) (row >> kHkChunkShift); }

STRATA_HK_HD constexpr int hk_chunk_offset(int64_t row) noexcept { return (int) (row & kHkChunkMask); }

// Deterministic set mapping that spreads identical block numbers (e.g. sink blocks 0..7)
// of different sequence epochs across distinct 32-way sets while keeping consecutive blocks
// of the same sequence bijective modulo `sets`.
STRATA_HK_HD constexpr int hk_shared_set(uint32_t blk, uint32_t epoch, int sets) noexcept {
    return (int) ((blk + epoch * 19u) % (uint32_t) sets);
}

#undef STRATA_HK_HD

struct HkEpochBumpResult {
    bool wrapped = false;     ///< true => caller must clear shared hk_ent and re-upload all sequence epochs
    uint32_t new_epoch = 0;   ///< updated epoch for target sequence
};

/// Monotonic per-sequence epoch allocator (1..4095) avoiding full-cache invalidation on single-seq resets.
class HkEpochTable {
public:
    void init(int n_seq) {
        if (n_seq <= 0 || (uint32_t) n_seq > kHkMaxEpoch)
            throw std::invalid_argument("HkEpochTable::init: sequence count out of range");
        epochs_.assign((size_t) n_seq, 0u);
        next_epoch_ = 1u;
        for (size_t s = 0; s < epochs_.size(); ++s) epochs_[s] = next_epoch_++;
    }

    void clear() noexcept {
        epochs_.clear();
        next_epoch_ = 1u;
    }

    int size() const noexcept { return (int) epochs_.size(); }
    uint32_t epoch(int seq) const { return epochs_.at((size_t) seq); }
    const std::vector<uint32_t>& all() const noexcept { return epochs_; }
    uint32_t next_epoch() const noexcept { return next_epoch_; }

    HkEpochBumpResult bump(int seq) {
        if (seq < 0 || seq >= (int) epochs_.size())
            throw std::out_of_range("HkEpochTable::bump: sequence out of range");
        if (next_epoch_ > kHkMaxEpoch) {
            next_epoch_ = 1u;
            for (size_t s = 0; s < epochs_.size(); ++s) epochs_[s] = next_epoch_++;
            return {true, epochs_[(size_t) seq]};
        }
        epochs_[(size_t) seq] = next_epoch_++;
        return {false, epochs_[(size_t) seq]};
    }

private:
    std::vector<uint32_t> epochs_;
    uint32_t next_epoch_ = 1u;
};

struct HkMirrorOutOfMemory : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct HkChunkHandle {
    uint8_t* host = nullptr;   ///< host-accessible pointer (CPU memcpy / save / load / DMA)
    uint8_t* dev = nullptr;    ///< device-accessible pointer (cudaHostGetDevicePointer)
};

struct HkChunkOps {
    /// Allocate `bytes` of mapped pinned host memory. Must return {nullptr, nullptr} on failure (no throw).
    std::function<HkChunkHandle(size_t bytes)> alloc_chunk;
    /// Free a chunk previously returned by `alloc_chunk`.
    std::function<void(HkChunkHandle)> free_chunk;
    /// Allocate a fixed-address device pointer table holding `max_chunks` entries (`uint8_t*`).
    std::function<uint8_t**(size_t max_chunks)> alloc_table;
    /// Free a device pointer table previously returned by `alloc_table`.
    std::function<void(uint8_t**)> free_table;
    /// Upload `count` device chunk pointers from `src` to `dst_table` (may be async; see `sync_tables`).
    std::function<void(uint8_t** dst_table, uint8_t* const* src, size_t count)> upload_table;
    /// Optional barrier called once after a batch of `upload_table` calls completes so the GPU sees all
    /// updated tables before host shadow tables are mutated or detached chunks are freed.
    std::function<void()> sync_tables;
    /// If true (default), `ensure_rows()` calls `sync_tables()` after uploading grown device tables.
    /// Set to false when `upload_table` stages modified slots into disjoint pinned host memory so monotonic
    /// chunk growth requires zero stream synchronization (`init()`, `release_excess()`, and rollback still sync).
    bool sync_on_grow = true;
};

/// Lazy 8192-row chunked pinned host mirror for (seq, slot, plane) with fixed device chunk tables
/// (CUDA Graph safe across lazy growth) and a bounded free pool (default 4 chunks per plane-size).
class HkChunkedMirror {
public:
    HkChunkedMirror() = default;
    ~HkChunkedMirror() { clear(); }

    HkChunkedMirror(const HkChunkedMirror&) = delete;
    HkChunkedMirror& operator=(const HkChunkedMirror&) = delete;

    void init(int n_seq, int n_slots, const std::vector<size_t>& plane_row_bytes, int64_t max_context,
              HkChunkOps ops, size_t max_pool_per_size = 4) {
        clear();
        if (n_seq <= 0 || n_slots <= 0 || plane_row_bytes.empty() || plane_row_bytes.size() > 4 || max_context <= 0)
            throw std::invalid_argument("HkChunkedMirror::init: invalid geometry");
        if (!ops.alloc_chunk || !ops.free_chunk || !ops.alloc_table || !ops.free_table || !ops.upload_table)
            throw std::invalid_argument("HkChunkedMirror::init: missing allocator callbacks");
        for (size_t rb : plane_row_bytes) {
            if (rb == 0) throw std::invalid_argument("HkChunkedMirror::init: zero plane row_bytes");
        }
        n_seq_ = n_seq;
        n_slots_ = n_slots;
        plane_row_bytes_ = plane_row_bytes;
        max_context_ = max_context;
        max_chunks_ = (int) ((max_context + kHkChunkRows - 1) / kHkChunkRows);
        // Round chunk_rows up to a multiple of 4 (never exceeding kHkChunkRows) so small-context
        // instances do not over-allocate a full 8192-row slab while preserving exact (r >> 13) addressing.
        const int64_t aligned_ctx = ((max_context + 3) / 4) * 4;
        chunk_rows_ = (int) std::min<int64_t>(kHkChunkRows, std::max<int64_t>(4, aligned_ctx));
        max_pool_per_size_ = max_pool_per_size;
        ops_ = std::move(ops);

        seq_chunks_.assign((size_t) n_seq_, 0);
        const size_t total_tables = (size_t) n_seq_ * (size_t) n_slots_ * plane_row_bytes_.size();
        tables_.resize(total_tables);
        try {
            for (PlaneTable& t : tables_) {
                t.h_chunks.assign((size_t) max_chunks_, nullptr);
                t.d_shadow.assign((size_t) max_chunks_, nullptr);
                t.d_table = ops_.alloc_table((size_t) max_chunks_);
                if (!t.d_table) throw HkMirrorOutOfMemory("HkChunkedMirror::init: device chunk table allocation failed");
                ops_.upload_table(t.d_table, t.d_shadow.data(), (size_t) max_chunks_);
            }
            if (ops_.sync_tables) ops_.sync_tables();
        } catch (...) {
            clear();
            throw;
        }
        initialized_ = true;
    }

    void clear() noexcept {
        if (ops_.free_chunk) {
            for (PlaneTable& t : tables_) {
                for (size_t c = 0; c < t.h_chunks.size(); ++c) {
                    if (t.h_chunks[c] || t.d_shadow[c]) {
                        ops_.free_chunk({t.h_chunks[c], t.d_shadow[c]});
                    }
                }
            }
            for (auto& kv : free_pool_) {
                for (HkChunkHandle h : kv.second) {
                    if (h.host || h.dev) ops_.free_chunk(h);
                }
            }
        }
        if (ops_.free_table) {
            for (PlaneTable& t : tables_) {
                if (t.d_table) ops_.free_table(t.d_table);
            }
        }
        tables_.clear();
        free_pool_.clear();
        seq_chunks_.clear();
        plane_row_bytes_.clear();
        n_seq_ = n_slots_ = max_chunks_ = chunk_rows_ = 0;
        max_context_ = 0;
        live_chunks_ = 0;
        live_bytes_ = 0;
        initialized_ = false;
        ops_ = HkChunkOps{};
    }

    bool initialized() const noexcept { return initialized_; }
    int n_seq() const noexcept { return n_seq_; }
    int n_slots() const noexcept { return n_slots_; }
    int n_planes() const noexcept { return (int) plane_row_bytes_.size(); }
    int max_chunks() const noexcept { return max_chunks_; }
    int chunk_rows() const noexcept { return chunk_rows_; }
    int64_t max_context() const noexcept { return max_context_; }
    size_t plane_row_bytes(int plane) const { return plane_row_bytes_.at((size_t) plane); }
    size_t plane_chunk_bytes(int plane) const { return (size_t) chunk_rows_ * plane_row_bytes_.at((size_t) plane); }
    int allocated_chunks(int seq) const { return seq_chunks_.at((size_t) seq); }
    size_t live_chunks() const noexcept { return live_chunks_; }
    size_t live_bytes() const noexcept { return live_bytes_; }

    size_t pooled_chunks() const noexcept {
        size_t total = 0;
        for (const auto& kv : free_pool_) total += kv.second.size();
        return total;
    }

    size_t pooled_chunks_for_bytes(size_t chunk_bytes) const noexcept {
        const auto it = free_pool_.find(chunk_bytes);
        return it == free_pool_.end() ? 0 : it->second.size();
    }

    /// Lazily ensures sequence `seq` has chunks allocated covering `[0, end_rows)`.
    /// Atomic on failure: rolls back newly allocated chunks and throws `HkMirrorOutOfMemory`.
    void ensure_rows(int seq, int64_t end_rows) {
        if (!initialized_) throw std::logic_error("HkChunkedMirror::ensure_rows: not initialized");
        if (seq < 0 || seq >= n_seq_) throw std::out_of_range("HkChunkedMirror::ensure_rows: seq out of range");
        if (end_rows <= 0) return;
        if (end_rows > max_context_)
            throw std::runtime_error("the context is full (" + std::to_string(max_context_) + " tokens)");
        const int need = (int) ((end_rows + kHkChunkRows - 1) / kHkChunkRows);
        const int have = seq_chunks_[(size_t) seq];
        if (need <= have) return;

        struct Staged {
            int slot;
            int plane;
            int chunk;
            size_t bytes;
            HkChunkHandle handle;
            bool from_pool;
        };
        const int np = n_planes();
        std::vector<Staged> staged;
        staged.reserve((size_t) n_slots_ * (size_t) np * (size_t) (need - have));

        auto rollback = [&]() noexcept {
            for (auto it = staged.rbegin(); it != staged.rend(); ++it) {
                if (it->from_pool) {
                    free_pool_[it->bytes].push_back(it->handle);
                } else {
                    ops_.free_chunk(it->handle);
                }
            }
            staged.clear();
        };

        for (int slot = 0; slot < n_slots_; ++slot) {
            for (int plane = 0; plane < np; ++plane) {
                const size_t bytes = (size_t) chunk_rows_ * plane_row_bytes_[(size_t) plane];
                for (int c = have; c < need; ++c) {
                    HkChunkHandle h{};
                    bool from_pool = false;
                    auto pit = free_pool_.find(bytes);
                    if (pit != free_pool_.end() && !pit->second.empty()) {
                        h = pit->second.back();
                        pit->second.pop_back();
                        from_pool = true;
                    } else {
                        h = ops_.alloc_chunk(bytes);
                    }
                    if (!h.host || !h.dev) {
                        if (h.host || h.dev) ops_.free_chunk(h);
                        rollback();
                        throw HkMirrorOutOfMemory(
                            "not enough pinned host RAM for host-KV mirror chunks (need " +
                            std::to_string(need) + " chunks for seq " + std::to_string(seq) +
                            "); existing rows are preserved");
                    }
                    staged.push_back({slot, plane, c, bytes, h, from_pool});
                }
            }
        }

        // Commit into host/shadow tables and batch-upload updated fixed-address device chunk tables
        // with one final sync_tables() barrier. On upload/sync failure, clear staged slots in host/shadow
        // tables, best-effort re-upload touched device tables to null out partial entries, and roll back chunks.
        std::vector<PlaneTable*> uploaded;
        uploaded.reserve((size_t) n_slots_ * (size_t) np);
        try {
            for (const Staged& st : staged) {
                PlaneTable& t = table(seq, st.slot, st.plane);
                t.h_chunks[(size_t) st.chunk] = st.handle.host;
                t.d_shadow[(size_t) st.chunk] = st.handle.dev;
            }
            for (int slot = 0; slot < n_slots_; ++slot) {
                for (int plane = 0; plane < np; ++plane) {
                    PlaneTable& t = table(seq, slot, plane);
                    ops_.upload_table(t.d_table, t.d_shadow.data(), (size_t) need);
                    uploaded.push_back(&t);
                }
            }
            if (ops_.sync_tables && ops_.sync_on_grow) ops_.sync_tables();
        } catch (...) {
            for (const Staged& st : staged) {
                PlaneTable& t = table(seq, st.slot, st.plane);
                t.h_chunks[(size_t) st.chunk] = nullptr;
                t.d_shadow[(size_t) st.chunk] = nullptr;
            }
            try {
                for (PlaneTable* t : uploaded) ops_.upload_table(t->d_table, t->d_shadow.data(), (size_t) need);
            } catch (...) {}
            try {
                if (!uploaded.empty() && ops_.sync_tables) ops_.sync_tables();
            } catch (...) {}
            rollback();
            throw;
        }

        for (const Staged& st : staged) {
            ++live_chunks_;
            live_bytes_ += st.bytes;
        }
        seq_chunks_[(size_t) seq] = need;
    }

    /// Releases chunks `[keep_chunks, allocated_chunks(seq))` of sequence `seq` back to the bounded
    /// free pool (or OS if full). Uploads all updated device tables and runs `sync_tables()` BEFORE
    /// releasing any detached chunk so GPU references are cleared and failures roll back atomically.
    size_t release_excess(int seq, int keep_chunks = 1) {
        if (!initialized_) return 0;
        if (seq < 0 || seq >= n_seq_) throw std::out_of_range("HkChunkedMirror::release_excess: seq out of range");
        keep_chunks = std::max(0, keep_chunks);
        const int have = seq_chunks_[(size_t) seq];
        if (have <= keep_chunks) return 0;

        struct Detached {
            int slot;
            int plane;
            int chunk;
            size_t bytes;
            HkChunkHandle handle;
        };
        const int np = n_planes();
        std::vector<Detached> detached;
        detached.reserve((size_t) n_slots_ * (size_t) np * (size_t) (have - keep_chunks));
        std::vector<PlaneTable*> uploaded;
        uploaded.reserve((size_t) n_slots_ * (size_t) np);

        for (int slot = 0; slot < n_slots_; ++slot) {
            for (int plane = 0; plane < np; ++plane) {
                const size_t bytes = (size_t) chunk_rows_ * plane_row_bytes_[(size_t) plane];
                PlaneTable& t = table(seq, slot, plane);
                for (int c = keep_chunks; c < have; ++c) {
                    HkChunkHandle h{t.h_chunks[(size_t) c], t.d_shadow[(size_t) c]};
                    t.h_chunks[(size_t) c] = nullptr;
                    t.d_shadow[(size_t) c] = nullptr;
                    if (h.host || h.dev) detached.push_back({slot, plane, c, bytes, h});
                }
            }
        }

        try {
            for (int slot = 0; slot < n_slots_; ++slot) {
                for (int plane = 0; plane < np; ++plane) {
                    PlaneTable& t = table(seq, slot, plane);
                    ops_.upload_table(t.d_table, t.d_shadow.data(), (size_t) max_chunks_);
                    uploaded.push_back(&t);
                }
            }
            if (ops_.sync_tables) ops_.sync_tables();
        } catch (...) {
            for (const Detached& d : detached) {
                PlaneTable& t = table(seq, d.slot, d.plane);
                t.h_chunks[(size_t) d.chunk] = d.handle.host;
                t.d_shadow[(size_t) d.chunk] = d.handle.dev;
            }
            try {
                for (PlaneTable* t : uploaded) ops_.upload_table(t->d_table, t->d_shadow.data(), (size_t) max_chunks_);
            } catch (...) {}
            try {
                if (!uploaded.empty() && ops_.sync_tables) ops_.sync_tables();
            } catch (...) {}
            throw;
        }

        seq_chunks_[(size_t) seq] = keep_chunks;
        size_t freed_bytes = 0;
        for (const Detached& d : detached) {
            --live_chunks_;
            live_bytes_ -= d.bytes;
            freed_bytes += d.bytes;
            auto& pool = free_pool_[d.bytes];
            if (pool.size() < max_pool_per_size_) {
                pool.push_back(d.handle);
            } else {
                ops_.free_chunk(d.handle);
            }
        }
        return freed_bytes;
    }

    uint8_t* const* device_chunk_table(int seq, int slot, int plane) const {
        return table(seq, slot, plane).d_table;
    }

    uint8_t* host_chunk(int seq, int slot, int plane, int chunk_idx) const {
        const PlaneTable& t = table(seq, slot, plane);
        if (chunk_idx < 0 || chunk_idx >= (int) t.h_chunks.size())
            throw std::out_of_range("HkChunkedMirror::host_chunk: chunk index out of range");
        return t.h_chunks[(size_t) chunk_idx];
    }

    /// Invokes `fn(uint8_t* host_ptr, int64_t row_start, int64_t count)` for each contiguous chunk slice
    /// covering `[first, first + n)`.
    template <class Fn>
    void for_each_chunk_span(int seq, int slot, int plane, int64_t first, int64_t n, Fn&& fn) const {
        if (n <= 0) return;
        if (first < 0 || first + n > max_context_)
            throw std::out_of_range("HkChunkedMirror::for_each_chunk_span: row range out of bounds");
        const size_t rb = plane_row_bytes_[(size_t) plane];
        const PlaneTable& t = table(seq, slot, plane);
        int64_t cur = first;
        int64_t rem = n;
        while (rem > 0) {
            const int c = hk_chunk_index(cur);
            const int off = hk_chunk_offset(cur);
            if (c < 0 || c >= seq_chunks_[(size_t) seq] || !t.h_chunks[(size_t) c])
                throw std::logic_error("HkChunkedMirror: accessed unallocated chunk " + std::to_string(c));
            const int64_t take = std::min<int64_t>(rem, (int64_t) (chunk_rows_ - off));
            fn(t.h_chunks[(size_t) c] + (size_t) off * rb, cur, take);
            cur += take;
            rem -= take;
        }
    }

    void copy_from_host_chunks(int seq, int slot, int plane, int64_t first, int64_t n, uint8_t* dst) const {
        if (n <= 0) return;
        const size_t rb = plane_row_bytes_[(size_t) plane];
        size_t dst_off = 0;
        for_each_chunk_span(seq, slot, plane, first, n, [&](const uint8_t* src, int64_t, int64_t count) {
            const size_t bytes = (size_t) count * rb;
            std::memcpy(dst + dst_off, src, bytes);
            dst_off += bytes;
        });
    }

    void copy_to_host_chunks(int seq, int slot, int plane, int64_t first, int64_t n, const uint8_t* src) {
        if (n <= 0) return;
        const size_t rb = plane_row_bytes_[(size_t) plane];
        size_t src_off = 0;
        for_each_chunk_span(seq, slot, plane, first, n, [&](uint8_t* dst, int64_t, int64_t count) {
            const size_t bytes = (size_t) count * rb;
            std::memcpy(dst, src + src_off, bytes);
            src_off += bytes;
        });
    }

    void zero_host_chunks(int seq, int slot, int plane, int64_t first, int64_t n) {
        if (n <= 0) return;
        const size_t rb = plane_row_bytes_[(size_t) plane];
        for_each_chunk_span(seq, slot, plane, first, n, [&](uint8_t* dst, int64_t, int64_t count) {
            std::memset(dst, 0, (size_t) count * rb);
        });
    }

    void copy_between_mirrors(int src_seq, int dst_seq, int slot, int plane, int64_t first, int64_t n) {
        if (n <= 0 || src_seq == dst_seq) return;
        if (first < 0 || first + n > max_context_)
            throw std::out_of_range("HkChunkedMirror::copy_between_mirrors: row range out of bounds");
        const size_t rb = plane_row_bytes_[(size_t) plane];
        const PlaneTable& ts = table(src_seq, slot, plane);
        PlaneTable& td = table(dst_seq, slot, plane);
        int64_t cur = first;
        int64_t rem = n;
        while (rem > 0) {
            const int c = hk_chunk_index(cur);
            const int off = hk_chunk_offset(cur);
            if (c >= seq_chunks_[(size_t) src_seq] || !ts.h_chunks[(size_t) c] ||
                c >= seq_chunks_[(size_t) dst_seq] || !td.h_chunks[(size_t) c]) {
                throw std::logic_error("HkChunkedMirror::copy_between_mirrors: unallocated chunk " + std::to_string(c));
            }
            const int64_t take = std::min<int64_t>(rem, (int64_t) (chunk_rows_ - off));
            std::memcpy(td.h_chunks[(size_t) c] + (size_t) off * rb,
                        ts.h_chunks[(size_t) c] + (size_t) off * rb,
                        (size_t) take * rb);
            cur += take;
            rem -= take;
        }
    }

private:
    struct PlaneTable {
        std::vector<uint8_t*> h_chunks;
        std::vector<uint8_t*> d_shadow;
        uint8_t** d_table = nullptr;
    };

    size_t table_idx(int seq, int slot, int plane) const {
        if (seq < 0 || seq >= n_seq_ || slot < 0 || slot >= n_slots_ || plane < 0 || plane >= n_planes())
            throw std::out_of_range("HkChunkedMirror: index out of range");
        return ((size_t) seq * (size_t) n_slots_ + (size_t) slot) * plane_row_bytes_.size() + (size_t) plane;
    }

    PlaneTable& table(int seq, int slot, int plane) { return tables_[table_idx(seq, slot, plane)]; }
    const PlaneTable& table(int seq, int slot, int plane) const { return tables_[table_idx(seq, slot, plane)]; }

    bool initialized_ = false;
    int n_seq_ = 0;
    int n_slots_ = 0;
    int max_chunks_ = 0;
    int chunk_rows_ = 0;
    int64_t max_context_ = 0;
    size_t max_pool_per_size_ = 4;
    size_t live_chunks_ = 0;
    size_t live_bytes_ = 0;
    std::vector<size_t> plane_row_bytes_;
    std::vector<int> seq_chunks_;
    std::vector<PlaneTable> tables_;
    std::unordered_map<size_t, std::vector<HkChunkHandle>> free_pool_;
    HkChunkOps ops_;
};

}  // namespace strata::poly
