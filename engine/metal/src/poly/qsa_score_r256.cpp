// metal/src/poly/qsa_score_r256.cpp - Opt-in Apple10 R <= 256 single-dispatch QSA non-attend
// batch pipeline (shared-prefix + suffix MPP score, general score, radix top-K, KV store,
// and indexer pool store) backed by a per-slot gpu::Event device descriptor ring.
#include "qsa_score_r256.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_qsa_score_r256";
constexpr const char* kMppLibName = "poly_qsa_score_r256_mpp";
constexpr int kIdxRawRing = 128;

constexpr const char* kBaseKernels[] = {
    "q4_qsa_score_seqs_r256_f32",
    "q4_qsa_score_seqs_r256_f16",
    "q4_qsa_topk_seqs_r256_small_4",
    "q4_qsa_topk_seqs_r256_small_8",
    "q4_qsa_topk_seqs_r256_small_16",
    "q4_kv_store_seqs_nvfp4_r256",
    "q4_kv_store_seqs_q8_f16_r256",
    "q4_idx_store_pool_seqs_r256_f32",
    "q4_idx_store_pool_seqs_r256_f16",
};

constexpr const char* kMppKernels[] = {
    "q4_qsa_score_shared_pfx_r256_16x64_f32",
    "q4_qsa_score_shared_pfx_r256_16x64_f16",
    "q4_qsa_score_shared_pfx_r256_16x64_f16_devk",
    "q4_qsa_score_shared_pfx_r256_32x64_f32",
    "q4_qsa_score_shared_pfx_r256_32x64_f16",
    "q4_qsa_score_shared_pfx_r256_32x64_f16_devk",
    "q4_qsa_score_sfx_r256_16x64_f32",
    "q4_qsa_score_sfx_r256_16x64_f16",
    "q4_qsa_score_sfx_r256_16x64_f16_devk",
};

std::atomic<int> g_override_qsa_score_r256{-1};
std::atomic<int> g_override_qsa_score_r256_grouped{-1};

// ---- Device descriptor structs (must match qsa_score_r256.metal byte-for-byte) ----

struct QsaScoreSeqsR256RowDesc {
    const void* pool = nullptr;
    const void* pfx_pool = nullptr;
    int32_t pfx_blocks = 0;
    int32_t max_blocks = -1;
};
static_assert(sizeof(QsaScoreSeqsR256RowDesc) == 24);

struct QsaScoreSeqsR256Args {
    const void* idx_q = nullptr;
    void* score = nullptr;
    const void* at = nullptr;
    const void* descs = nullptr;
    int32_t score_stride = 0;
    int32_t max_blocks = 0;
    int32_t idx_heads = 0;
    int32_t idx_dim = 0;
    int32_t idx_block = 0;
    int32_t rows = 0;
    int32_t bpw = 1;
    int32_t skip_pfx = 0;
};
static_assert(sizeof(QsaScoreSeqsR256Args) == 64);

struct QsaScoreR256SegDesc {
    const void* sfx_pool = nullptr;
    int32_t first = 0;
    int32_t rows = 0;
};
static_assert(sizeof(QsaScoreR256SegDesc) == 16);

struct QsaScoreSharedPfxR256Slot {
    int32_t row_max_blocks[kQsaScoreR256MaxRows]{};
    QsaScoreR256SegDesc segs[kQsaScoreR256MaxRows]{};
    uint16_t row_map[kQsaScoreR256MaxRows]{};
};
static_assert(sizeof(QsaScoreSharedPfxR256Slot) == 5632);

struct QsaScoreSharedPfxR256Args {
    const void* idx_q = nullptr;
    const void* pfx_idx_pool = nullptr;
    void* score = nullptr;
    const void* at = nullptr;
    const void* slot = nullptr;
    int32_t score_stride = 0;
    int32_t max_blocks = 0;
    int32_t pfx_blocks = 0;
    int32_t eff_pfx_blocks = 0;
    int32_t idx_heads = 0;
    int32_t idx_block = 0;
    int32_t n_segs = 0;
    int32_t total_rows = 0;
    int32_t has_row_map = 0;
    int32_t pad = 0;
};
static_assert(sizeof(QsaScoreSharedPfxR256Args) == 80);

struct QsaTopkR256Args {
    const void* score = nullptr;
    void* sel_ids = nullptr;
    void* sel_count = nullptr;
    const void* at = nullptr;
    int32_t score_stride = 0;
    int32_t sel_cap = 0;
    int32_t top_blocks = 0;
    int32_t idx_block = 0;
    int32_t rows = 0;
    int32_t pad = 0;
};
static_assert(sizeof(QsaTopkR256Args) == 56);

struct QsaKvStoreR256RowDesc {
    void* k_data = nullptr;
    void* k_scales = nullptr;
    void* v_data = nullptr;
    void* v_scales = nullptr;
    int32_t pfx_len = 0;
    int32_t pad = 0;
};
static_assert(sizeof(QsaKvStoreR256RowDesc) == 40);

struct QsaKvStoreR256Args {
    const void* k = nullptr;
    const void* v = nullptr;
    const void* at = nullptr;
    const void* descs = nullptr;
    int32_t n_rows = 0;
    int32_t kv_elems = 0;
    int32_t n_kv = 0;
    int32_t head_dim = 0;
    int32_t is_q8 = 0;
    int32_t pad = 0;
};
static_assert(sizeof(QsaKvStoreR256Args) == 56);

struct QsaIdxStoreR256RowDesc {
    void* raw_ring = nullptr;
    void* pool = nullptr;
    int32_t pfx_blocks = 0;
    int32_t seq_first = 0;
};
static_assert(sizeof(QsaIdxStoreR256RowDesc) == 24);

struct QsaIdxStoreR256Args {
    const void* idx_kraw = nullptr;
    const void* w_k_norm = nullptr;
    const void* at = nullptr;
    const void* descs = nullptr;
    int32_t idx_dim = 0;
    int32_t idx_block = 0;
    int32_t n_rot = 0;
    int32_t sections = 0;
    int32_t rows = 0;
    int32_t pad0 = 0;
    float theta_scale = 0.0f;
    float eps = 0.0f;
};
static_assert(sizeof(QsaIdxStoreR256Args) == 64);

// ---- Safe Per-Slot gpu::Event Device Descriptor Ring (0 B allocated until first active use) ----

class DescRing {
public:
    static constexpr int kSlots = 128;
    static constexpr size_t kSlotBytes = 12288u;  // 12 KiB/slot >= max(10,240 B KV, 6,144 B score/idx, 5,632 B pfx)
    static constexpr size_t kTotalBytes = size_t(kSlots) * kSlotBytes;  // 1.50 MiB total

    static_assert(kSlotBytes >= sizeof(QsaKvStoreR256RowDesc) * size_t(kQsaScoreR256MaxRows));
    static_assert(kSlotBytes >= sizeof(QsaScoreSeqsR256RowDesc) * size_t(kQsaScoreR256MaxRows));
    static_assert(kSlotBytes >= sizeof(QsaIdxStoreR256RowDesc) * size_t(kQsaScoreR256MaxRows));
    static_assert(kSlotBytes >= sizeof(QsaScoreSharedPfxR256Slot));
    static_assert((kSlotBytes & 15u) == 0u);

    struct SlotLease {
        DescRing* ring = nullptr;
        int slot = -1;
        void* dev_ptr = nullptr;
        void* host_ptr = nullptr;
        bool dispatched = false;
        void* stream = nullptr;

        SlotLease() = default;
        SlotLease(const SlotLease&) = delete;
        SlotLease& operator=(const SlotLease&) = delete;
        SlotLease(SlotLease&& o) noexcept
            : ring(o.ring), slot(o.slot), dev_ptr(o.dev_ptr), host_ptr(o.host_ptr),
              dispatched(o.dispatched), stream(o.stream) {
            o.ring = nullptr;
            o.slot = -1;
            o.dev_ptr = nullptr;
            o.host_ptr = nullptr;
            o.dispatched = false;
            o.stream = nullptr;
        }
        SlotLease& operator=(SlotLease&&) = delete;

        ~SlotLease() {
            if (ring && slot >= 0) {
                ring->release(slot, dispatched, stream);
            }
        }
        explicit operator bool() const noexcept { return dev_ptr != nullptr; }
        void mark_dispatched(void* st) noexcept {
            dispatched = true;
            stream = st;
        }
    };

    ~DescRing() {
        if (base_dev_) {
            (void) gpu::device_synchronize();
            (void) gpu::free_device(base_dev_);
            base_dev_ = nullptr;
            base_host_ = nullptr;
        }
        for (int i = 0; i < kSlots; ++i) {
            if (events_[i]) {
                (void) gpu::event_destroy(events_[i]);
                events_[i] = nullptr;
            }
        }
        alloc_bytes_.store(0, std::memory_order_relaxed);
    }

    SlotLease acquire(void* stream) {
        SlotLease lease;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            return lease;  // Fail-closed: host-written ring slots cannot bake into Metal ICB / graph capture.
        }
        gpu::Event sync_ev = nullptr;
        int s = -1;
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (!ensure_init_locked()) return lease;
            s = next_slot_;
            next_slot_ = (next_slot_ + 1) & (kSlots - 1);
            cv_.wait(lk, [&]() { return !busy_[s]; });
            busy_[s] = true;
            if (in_flight_[s]) {
                sync_ev = events_[s];
            }
        }
        if (sync_ev != nullptr) {
            const auto rc = gpu::event_synchronize(sync_ev);
            if (rc != gpu::kSuccess) {
                std::lock_guard<std::mutex> lk(mu_);
                busy_[s] = false;
                cv_.notify_all();
                return lease;
            }
            std::lock_guard<std::mutex> lk(mu_);
            in_flight_[s] = false;
        }
        const size_t off = size_t(s) * kSlotBytes;
        lease.ring = this;
        lease.slot = s;
        lease.dev_ptr = static_cast<uint8_t*>(base_dev_) + off;
        lease.host_ptr = static_cast<uint8_t*>(base_host_) + off;
        return lease;
    }

    size_t allocated_bytes() const noexcept {
        return alloc_bytes_.load(std::memory_order_acquire);
    }

private:
    bool ensure_init_locked() {
        if (base_dev_ != nullptr) return true;
        void* dev = nullptr;
        if (gpu::malloc_device_raw(&dev, kTotalBytes) != gpu::kSuccess) {
            (void) gpu::get_last_error();
            return false;
        }
        void* hv = gpu::host_view(dev);
        if (!hv) {
            (void) gpu::free_device(dev);
            return false;
        }
        for (int i = 0; i < kSlots; ++i) {
            if (gpu::event_create(&events_[i], gpu::kEventDisableTiming) != gpu::kSuccess) {
                for (int j = 0; j < i; ++j) {
                    (void) gpu::event_destroy(events_[j]);
                    events_[j] = nullptr;
                }
                (void) gpu::free_device(dev);
                return false;
            }
            in_flight_[i] = false;
            busy_[i] = false;
        }
        base_dev_ = dev;
        base_host_ = hv;
        alloc_bytes_.store(kTotalBytes, std::memory_order_release);
        return true;
    }

    void release(int s, bool dispatched, void* stream) noexcept {
        bool mark_flight = false;
        if (dispatched) {
            if (events_[s] != nullptr &&
                gpu::event_record(events_[s], static_cast<gpu::Stream>(stream)) == gpu::kSuccess) {
                mark_flight = true;
            } else {
                // Defensive fallback if event_record ever fails: synchronize stream before freeing slot.
                (void) gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
            }
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (mark_flight) in_flight_[s] = true;
            busy_[s] = false;
        }
        cv_.notify_all();
    }

    std::mutex mu_;
    std::condition_variable cv_;
    void* base_dev_ = nullptr;
    void* base_host_ = nullptr;
    gpu::Event events_[kSlots]{};
    bool in_flight_[kSlots]{};
    bool busy_[kSlots]{};
    int next_slot_ = 0;
    std::atomic<size_t> alloc_bytes_{0};
};

DescRing& desc_ring() {
    static DescRing ring;
    return ring;
}

// ---- Non-truncating O(1) Resource Deduplicator (zero heap allocations, handles > 64 unique buffers) ----

struct RefSet {
    static constexpr size_t kMaxRefs = 1040;  // 4 fixed + 4 * 256 worst-case distinct Q8 buffers
    static constexpr size_t kHashCap = 2048;  // power of 2 >= 2 * kMaxRefs
    const void* ptrs[kMaxRefs]{};
    gpu::metal::Access modes[kMaxRefs]{};
    size_t sizes[kMaxRefs]{};
    size_t count = 0;
    uint16_t htab[kHashCap]{};  // 1-based index into ptrs/modes/sizes (0 = empty)

    bool add(const void* ptr, gpu::metal::Access mode, size_t sz) noexcept {
        if (!ptr) return true;
        const uintptr_t key = reinterpret_cast<uintptr_t>(ptr);
        size_t idx = ((key >> 4) * 0x9e3779b97f4a7c15ULL) & (kHashCap - 1u);
        while (htab[idx] != 0u) {
            const size_t pos = size_t(htab[idx]) - 1u;
            if (ptrs[pos] == ptr) {
                if (mode == gpu::metal::Access::RW || modes[pos] != mode) {
                    modes[pos] = gpu::metal::Access::RW;
                }
                if (sizes[pos] == 0u || sz == 0u) {
                    sizes[pos] = 0u;
                } else if (sz > sizes[pos]) {
                    sizes[pos] = sz;
                }
                return true;
            }
            idx = (idx + 1u) & (kHashCap - 1u);
        }
        if (count >= kMaxRefs) return false;
        ptrs[count] = ptr;
        modes[count] = mode;
        sizes[count] = sz;
        htab[idx] = uint16_t(count + 1u);
        ++count;
        return true;
    }

    gpu::metal::Resources resources() const noexcept {
        return {ptrs, count, true, nullptr, modes, sizes};
    }
};

inline uint32_t grid_div(size_t n, uint32_t per) noexcept {
    return uint32_t((n + size_t(per) - 1u) / size_t(per));
}

bool launch_score_simt_sub(const float* idx_q, const void* const* pools,
                           const void* const* pfx_pools, const int32_t* pfx_blocks,
                           const int32_t* max_blocks_row, float* score, int score_stride,
                           int max_blocks, int idx_heads, int idx_dim, int idx_block,
                           const long long* at, int rows, bool f16_idx, void* stream,
                           bool skip_pfx) {
    if (rows <= 0 || max_blocks <= 0) return true;
    if (!metal_detail::qsa_score_r256_base_ready()) return false;

    int min_pfx = max_blocks;
    if (skip_pfx) {
        for (int r = 0; r < rows; ++r) {
            const int pb = pfx_blocks ? pfx_blocks[r] : 0;
            if (pb < min_pfx) min_pfx = pb;
        }
        if (min_pfx >= max_blocks) return true;
    } else {
        min_pfx = 0;
    }
    const int n_blks = max_blocks - min_pfx;
    const int bpw = (rows <= 8 && n_blks >= 512) ? 4 : 1;

    auto lease = desc_ring().acquire(stream);
    if (!lease) return false;

    auto* d_rows = static_cast<QsaScoreSeqsR256RowDesc*>(lease.host_ptr);
    const size_t iq_b = 4ULL * size_t(rows) * size_t(idx_heads) * size_t(idx_dim);
    const size_t sc_b = 4ULL * size_t(rows) * size_t(score_stride);
    const size_t desc_b = sizeof(QsaScoreSeqsR256RowDesc) * size_t(rows);

    RefSet refs;
    if (!refs.add(idx_q, gpu::metal::Access::R, iq_b) ||
        !refs.add(score, gpu::metal::Access::W, sc_b) ||
        !refs.add(at, gpu::metal::Access::R, 16ULL * size_t(rows)) ||
        !refs.add(lease.dev_ptr, gpu::metal::Access::R, desc_b)) {
        return false;
    }

    for (int r = 0; r < rows; ++r) {
        const int32_t pb = pfx_blocks ? pfx_blocks[r] : 0;
        const void* pp = (pb > 0 && pfx_pools) ? pfx_pools[r] : nullptr;
        d_rows[r].pool = pools[r];
        d_rows[r].pfx_pool = pp;
        d_rows[r].pfx_blocks = pb;
        d_rows[r].max_blocks = max_blocks_row ? max_blocks_row[r] : -1;
        if (!refs.add(pools[r], gpu::metal::Access::R, 0ULL)) return false;
        if (!skip_pfx && pp != nullptr) {
            if (!refs.add(pp, gpu::metal::Access::R, 0ULL)) return false;
        }
    }

    QsaScoreSeqsR256Args a{};
    a.idx_q = idx_q;
    a.score = score;
    a.at = at;
    a.descs = lease.dev_ptr;
    a.score_stride = score_stride;
    a.max_blocks = max_blocks;
    a.idx_heads = idx_heads;
    a.idx_dim = idx_dim;
    a.idx_block = idx_block;
    a.rows = rows;
    a.bpw = bpw;
    a.skip_pfx = skip_pfx ? 1 : 0;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        uint64_t tot_blks = 0ULL;
        for (int r = 0; r < rows; ++r) {
            int eff_b = max_blocks;
            if (max_blocks_row && max_blocks_row[r] >= 0 && max_blocks_row[r] < eff_b) {
                eff_b = max_blocks_row[r];
            }
            if (skip_pfx && pfx_blocks) {
                const int pb = pfx_blocks[r];
                eff_b -= std::min(std::max(pb, 0), eff_b);
            }
            tot_blks += uint64_t(eff_b);
        }
        const uint64_t pool_b = (f16_idx ? 2ULL : 4ULL) * tot_blks * uint64_t(idx_dim);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, iq_b + pool_b + sc_b,
                                    2ULL * tot_blks * uint64_t(idx_heads) * uint64_t(idx_dim)});
    }

    lease.mark_dispatched(stream);
    metal_detail::dispatch(kLibName, metal_detail::qsa_score_r256_source(),
                           f16_idx ? "q4_qsa_score_seqs_r256_f16" : "q4_qsa_score_seqs_r256_f32",
                           a, stream, {grid_div(size_t(n_blks), uint32_t(8 * bpw)), uint32_t(rows), 1u}, 256u,
                           refs.resources(), 0u, /*fast_math=*/false);
    return true;
}

bool launch_score_mpp_group(const float* idx_q, const void* shared_pfx, int32_t pfx_blocks,
                            const void* const* sfx_pools, const int32_t* max_blocks_row,
                            float* score, int score_stride, int max_blocks,
                            int idx_heads, int idx_block, const long long* at,
                            int rows, bool f16_idx, bool dev_k, bool run_pfx, bool run_sfx,
                            void* stream,
                            const uint16_t* row_map = nullptr, int orig_rows = 0) {
    if (rows <= 0 || max_blocks <= 0) return true;
    const bool has_row_map = (row_map != nullptr);
    if (has_row_map) {
        if (orig_rows < rows || orig_rows > kQsaScoreR256MaxRows) return false;
        for (int r = 0; r < rows; ++r) {
            if (int(row_map[r]) >= orig_rows) return false;
        }
    }
    if (!metal_detail::qsa_score_r256_mpp_ready()) return false;

    const int eff_pfx_blocks = run_pfx ? std::min<int>(pfx_blocks, max_blocks) : 0;
    const bool do_pfx = run_pfx && (eff_pfx_blocks > 0);
    const bool do_sfx = run_sfx && (max_blocks > pfx_blocks);
    if (!do_pfx && !do_sfx) return true;

    auto lease = desc_ring().acquire(stream);
    if (!lease) return false;

    auto* slot = static_cast<QsaScoreSharedPfxR256Slot*>(lease.host_ptr);
    for (int r = 0; r < rows; ++r) {
        const int src_r = has_row_map ? int(row_map[r]) : r;
        slot->row_max_blocks[r] = max_blocks_row ? max_blocks_row[src_r] : -1;
        if (has_row_map) slot->row_map[r] = row_map[r];
    }

    int n_segs = 0;
    if (do_sfx) {
        for (int r = 0; r < rows;) {
            const void* sp = sfx_pools[r];
            int sr = 1;
            while (r + sr < rows && sr < 16 && sfx_pools[r + sr] == sp) {
                ++sr;
            }
            slot->segs[n_segs].sfx_pool = sp;
            slot->segs[n_segs].first = r;
            slot->segs[n_segs].rows = sr;
            ++n_segs;
            r += sr;
        }
    }

    const int span_rows = has_row_map ? orig_rows : rows;
    const size_t q_b = 4ULL * size_t(span_rows) * size_t(idx_heads) * 128ULL;
    const size_t sc_b = 4ULL * size_t(span_rows) * size_t(score_stride);
    const size_t at_b = 16ULL * size_t(span_rows);
    const size_t prof_q_b = 4ULL * size_t(rows) * size_t(idx_heads) * 128ULL;
    const size_t prof_sc_b = 4ULL * size_t(rows) * size_t(score_stride);
    const size_t slot_b = sizeof(QsaScoreSharedPfxR256Slot);
    const uint64_t k_elem_b = f16_idx ? 2ULL : 4ULL;
    const bool use_dev_k = dev_k && f16_idx;

    QsaScoreSharedPfxR256Args a{};
    a.idx_q = idx_q;
    a.pfx_idx_pool = shared_pfx;
    a.score = score;
    a.at = at;
    a.slot = lease.dev_ptr;
    a.score_stride = score_stride;
    a.max_blocks = max_blocks;
    a.pfx_blocks = pfx_blocks;
    a.eff_pfx_blocks = eff_pfx_blocks;
    a.idx_heads = idx_heads;
    a.idx_block = idx_block;
    a.n_segs = n_segs;
    a.total_rows = rows;
    a.has_row_map = has_row_map ? 1 : 0;
    a.pad = 0;

    // Build both resource sets upfront so any overflow returns false BEFORE dispatching.
    RefSet pfx_refs;
    if (do_pfx) {
        if (!pfx_refs.add(idx_q, gpu::metal::Access::R, q_b) ||
            !pfx_refs.add(shared_pfx, gpu::metal::Access::R, 0ULL) ||
            !pfx_refs.add(score, gpu::metal::Access::W, sc_b) ||
            !pfx_refs.add(at, gpu::metal::Access::R, at_b) ||
            !pfx_refs.add(lease.dev_ptr, gpu::metal::Access::R, slot_b)) {
            return false;
        }
    }
    RefSet sfx_refs;
    if (do_sfx) {
        if (!sfx_refs.add(idx_q, gpu::metal::Access::R, q_b) ||
            !sfx_refs.add(score, gpu::metal::Access::W, sc_b) ||
            !sfx_refs.add(at, gpu::metal::Access::R, at_b) ||
            !sfx_refs.add(lease.dev_ptr, gpu::metal::Access::R, slot_b)) {
            return false;
        }
        for (int si = 0; si < n_segs; ++si) {
            if (!sfx_refs.add(slot->segs[si].sfx_pool, gpu::metal::Access::R, 0ULL)) {
                return false;
            }
        }
    }

    gpu::metal::ParallelScope par(static_cast<gpu::Stream>(stream), do_pfx && do_sfx);
    lease.mark_dispatched(stream);

    if (do_pfx) {
        const bool use_tm32 = (rows >= 32 && eff_pfx_blocks >= 256);
        const int tm = use_tm32 ? 32 : 16;
        const char* k_pfx = nullptr;
        if (use_tm32) {
            k_pfx = use_dev_k ? "q4_qsa_score_shared_pfx_r256_32x64_f16_devk"
                              : (f16_idx ? "q4_qsa_score_shared_pfx_r256_32x64_f16"
                                         : "q4_qsa_score_shared_pfx_r256_32x64_f32");
        } else {
            k_pfx = use_dev_k ? "q4_qsa_score_shared_pfx_r256_16x64_f16_devk"
                              : (f16_idx ? "q4_qsa_score_shared_pfx_r256_16x64_f16"
                                         : "q4_qsa_score_shared_pfx_r256_16x64_f32");
        }
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t kb = k_elem_b * uint64_t(eff_pfx_blocks) * 128ULL;
            const uint64_t fl = 2ULL * uint64_t(rows) * uint64_t(eff_pfx_blocks) * uint64_t(idx_heads) * 128ULL;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, prof_q_b + kb + prof_sc_b, fl});
        }
        metal_detail::dispatch(kMppLibName, metal_detail::qsa_score_r256_mpp_source(), k_pfx, a, stream,
                               {grid_div(size_t(eff_pfx_blocks), 64u), grid_div(size_t(rows), uint32_t(tm)), 1u}, 128u,
                               pfx_refs.resources(), 0u, /*fast_math=*/false);
    }

    if (do_sfx) {
        const int sfx_blocks = max_blocks - pfx_blocks;
        const char* k_sfx = use_dev_k ? "q4_qsa_score_sfx_r256_16x64_f16_devk"
                                      : (f16_idx ? "q4_qsa_score_sfx_r256_16x64_f16"
                                                 : "q4_qsa_score_sfx_r256_16x64_f32");
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t kb = k_elem_b * uint64_t(n_segs) * uint64_t(sfx_blocks) * 128ULL;
            const uint64_t fl = 2ULL * uint64_t(rows) * uint64_t(sfx_blocks) * uint64_t(idx_heads) * 128ULL;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, prof_q_b + kb + prof_sc_b, fl});
        }
        metal_detail::dispatch(kMppLibName, metal_detail::qsa_score_r256_mpp_source(), k_sfx, a, stream,
                               {grid_div(size_t(sfx_blocks), 64u), uint32_t(n_segs), 1u}, 128u,
                               sfx_refs.resources(), 0u, /*fast_math=*/false);
    }
    return true;
}

}  // namespace

namespace metal_detail {

const std::string& qsa_score_r256_source() {
    static const std::string src = read_source(STRATA_POLY_QSA_SCORE_R256_SOURCE);
    return src;
}

const std::string& qsa_score_r256_mpp_source() {
    static const std::string src =
        std::string("#define POLY_QSA_SCORE_R256_MPP 1\n"
                    "#include <metal_stdlib>\n"
                    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                    "using namespace metal;\n"
                    "using namespace mpp::tensor_ops;\n") +
        qsa_score_r256_source();
    return src;
}

bool qsa_score_r256_base_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = qsa_score_r256_source();
            std::string err;
            for (const char* k : kBaseKernels) {
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false);
                if (p == nullptr || gpu::metal::max_threads(p) < 256u) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool qsa_score_r256_mpp_ready() noexcept {
    if (metal_force_m3_enabled()) return false;
    static const bool ok = [] {
        try {
            const auto& src = qsa_score_r256_mpp_source();
            std::string err;
            for (const char* k : kMppKernels) {
                auto* p = strata::poly::metal_detail::pipeline(kMppLibName, src.c_str(), k, err, /*fast_math=*/false);
                if (p == nullptr || gpu::metal::max_threads(p) < 128u) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool qsa_score_r256_ready() noexcept {
    return qsa_score_r256_base_ready() && qsa_score_r256_mpp_ready();
}

size_t qsa_score_r256_ring_bytes() noexcept {
    return desc_ring().allocated_bytes();
}

bool qsa_kv_store_seqs_r256_raw(const float* k, const float* v, const QsaKvStoreR256Desc& seqs,
                                const long long* at, int kv_elems, void* stream, int head_dim) {
    if (seqs.n_rows < 1 || seqs.n_rows > kQsaScoreR256MaxRows || kv_elems <= 0) return false;
    if (!k || !v || !at) return false;
    if (seqs.is_q8 && seqs.is_nvfp4) return false;
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
    if (!qsa_score_r256_base_ready()) return false;

    const bool is_nv4 = (seqs.is_nvfp4 != 0);
    const bool is_q8 = (!is_nv4 && seqs.is_q8 != 0);
    int n_kv = 0;
    if (is_nv4) {
        if (head_dim <= 0 || head_dim > 1024 || (head_dim % kKvNvfp4Group) != 0 || (kv_elems % head_dim) != 0) {
            return false;
        }
        n_kv = kv_elems / head_dim;
    } else if (is_q8) {
        if ((kv_elems % 32) != 0) return false;
    }

    for (int r = 0; r < seqs.n_rows; ++r) {
        if (seqs.pfx_len[r] < 0) return false;
        const int32_t eff_pfx = (is_nv4 || is_q8) ? seqs.pfx_len[r] : 0;
        if (eff_pfx == 0) {
            if (!seqs.k_data[r] || !seqs.v_data[r]) return false;
            if (is_q8 && (!seqs.k_scales[r] || !seqs.v_scales[r])) return false;
        }
    }

    auto lease = desc_ring().acquire(stream);
    if (!lease) return false;

    auto* d_rows = static_cast<QsaKvStoreR256RowDesc*>(lease.host_ptr);
    const size_t in_b = 4ULL * size_t(seqs.n_rows) * size_t(kv_elems);
    const size_t desc_b = sizeof(QsaKvStoreR256RowDesc) * size_t(seqs.n_rows);

    RefSet refs;
    if (!refs.add(k, gpu::metal::Access::R, in_b) ||
        !refs.add(v, gpu::metal::Access::R, in_b) ||
        !refs.add(at, gpu::metal::Access::R, 16ULL * size_t(seqs.n_rows)) ||
        !refs.add(lease.dev_ptr, gpu::metal::Access::R, desc_b)) {
        return false;
    }

    for (int r = 0; r < seqs.n_rows; ++r) {
        d_rows[r].k_data = seqs.k_data[r];
        d_rows[r].k_scales = is_q8 ? seqs.k_scales[r] : nullptr;
        d_rows[r].v_data = seqs.v_data[r];
        d_rows[r].v_scales = is_q8 ? seqs.v_scales[r] : nullptr;
        d_rows[r].pfx_len = (is_nv4 || is_q8) ? seqs.pfx_len[r] : 0;
        d_rows[r].pad = 0;
        if (!refs.add(seqs.k_data[r], gpu::metal::Access::W, 0ULL) ||
            !refs.add(seqs.v_data[r], gpu::metal::Access::W, 0ULL)) {
            return false;
        }
        if (is_q8) {
            if (!refs.add(seqs.k_scales[r], gpu::metal::Access::W, 0ULL) ||
                !refs.add(seqs.v_scales[r], gpu::metal::Access::W, 0ULL)) {
                return false;
            }
        }
    }

    QsaKvStoreR256Args a{};
    a.k = k;
    a.v = v;
    a.at = at;
    a.descs = lease.dev_ptr;
    a.n_rows = seqs.n_rows;
    a.kv_elems = kv_elems;
    a.n_kv = n_kv;
    a.head_dim = head_dim;
    a.is_q8 = is_q8 ? 1 : 0;

    lease.mark_dispatched(stream);
    if (is_nv4) {
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t out_b = 2ULL * uint64_t(seqs.n_rows) * uint64_t(kv_nvfp4_bytes_per_row(n_kv, head_dim));
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::KvCopy, 2ULL * uint64_t(in_b) + out_b, 0ULL});
        }
        const uint32_t threads = (head_dim <= 256) ? uint32_t((head_dim + 31) & ~31) : 256u;
        const uint32_t blocks_per_head = grid_div(size_t(head_dim), threads);
        dispatch(kLibName, qsa_score_r256_source(), "q4_kv_store_seqs_nvfp4_r256", a, stream,
                 {blocks_per_head * uint32_t(n_kv), uint32_t(seqs.n_rows), 2u}, threads,
                 refs.resources(), 0u, /*fast_math=*/false);
    } else {
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t out_b = is_q8 ? (uint64_t(kv_elems / 32) * 34ULL * uint64_t(seqs.n_rows) * 2ULL)
                                         : (2ULL * uint64_t(kv_elems) * uint64_t(seqs.n_rows) * 2ULL);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::KvCopy, 2ULL * uint64_t(in_b) + out_b, 0ULL});
        }
        const uint32_t threads = (kv_elems >= 256) ? 256u : 32u;
        dispatch(kLibName, qsa_score_r256_source(), "q4_kv_store_seqs_q8_f16_r256", a, stream,
                 {grid_div(size_t(kv_elems), threads), uint32_t(seqs.n_rows), 2u}, threads,
                 refs.resources(), 0u, /*fast_math=*/false);
    }
    return true;
}

bool qsa_score_seqs_r256_impl(const float* idx_q, const void* const* pools,
                              const void* const* pfx_pools, const int32_t* pfx_blocks,
                              const int32_t* max_blocks_row, float* score, int score_stride,
                              int max_blocks, int idx_heads, int idx_dim, int idx_block,
                              const long long* at, int rows, bool f16_idx, void* stream,
                              bool allow_mpp, bool dev_k, bool skip_pfx_simt, bool allow_grouped) {
    if (rows < 1 || rows > kQsaScoreR256MaxRows || max_blocks <= 0 || score_stride < max_blocks) return false;
    if (idx_heads <= 0 || idx_dim <= 0 || idx_block <= 0) return false;
    if (!idx_q || !pools || !score || !at) return false;
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;

    for (int r = 0; r < rows; ++r) {
        const int32_t pb = pfx_blocks ? pfx_blocks[r] : 0;
        if (pb < 0) return false;
        if (pb > 0 && (!pfx_pools || !pfx_pools[r])) return false;
        if (pb == 0 && !pools[r]) return false;
    }

    if (skip_pfx_simt) {
        return launch_score_simt_sub(idx_q, pools, pfx_pools, pfx_blocks, max_blocks_row,
                                     score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                                     at, rows, f16_idx, stream, /*skip_pfx=*/true);
    }

    const bool mpp_geom_ok = allow_mpp && (idx_dim == 128) && (idx_heads >= 1 && idx_heads <= 16) &&
                             ((uintptr_t(idx_q) & 15u) == 0u) && ((uintptr_t(score) & 3u) == 0u) &&
                             ((uintptr_t(at) & 7u) == 0u) && metal_detail::qsa_score_r256_mpp_ready();
    if (!mpp_geom_ok) {
        return launch_score_simt_sub(idx_q, pools, pfx_pools, pfx_blocks, max_blocks_row,
                                     score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                                     at, rows, f16_idx, stream, /*skip_pfx=*/false);
    }

    const size_t iq = size_t(idx_heads) * size_t(idx_dim);
    auto range_aligned16 = [&](int g0, int g1, bool check_pfx) noexcept {
        for (int r = g0; r < g1; ++r) {
            if (pools[r] && (uintptr_t(pools[r]) & 15u) != 0u) return false;
            if (check_pfx && pfx_pools && pfx_pools[r] && (uintptr_t(pfx_pools[r]) & 15u) != 0u) return false;
        }
        return true;
    };

    if (allow_grouped) {
        // Non-contiguous multi-room grouping on stack (zero heap allocs).
        // Cap single-call leases at kSlots / 2 to avoid wrapping onto uncommitted slots within one
        // call (event_synchronize flushes the owner CB rather than deadlocking, so cross-layer wraps
        // over 10 QSA layers simply trigger a mid-CB flush instead of deadlock).
        constexpr int kMaxGroupedLeases = DescRing::kSlots / 2;
        struct GroupPlan {
            int off = 0;
            int count = 0;
            const void* shared_pfx = nullptr;
            int32_t pfx_blocks = 0;
            bool run_pfx = false;
            bool run_sfx = false;
        };
        bool assigned[kQsaScoreR256MaxRows]{};
        uint16_t packed_rows[kQsaScoreR256MaxRows]{};
        GroupPlan plans[kQsaScoreR256MaxRows / 2]{};
        int packed_off = 0;
        int n_plans = 0;

        for (int i = 0; i < rows; ++i) {
            if (assigned[i]) continue;
            const int32_t pb = pfx_blocks ? pfx_blocks[i] : 0;
            if (pb > 0) {
                const void* pp = pfx_pools[i];
                if ((uintptr_t(pp) & 15u) != 0u) continue;
                const bool need_sfx = (max_blocks > pb);
                int m = 0;
                for (int r = i; r < rows; ++r) {
                    if (assigned[r]) continue;
                    if ((pfx_blocks ? pfx_blocks[r] : 0) != pb || pfx_pools[r] != pp) continue;
                    if (need_sfx && pools[r] && (uintptr_t(pools[r]) & 15u) != 0u) continue;
                    packed_rows[packed_off + m] = uint16_t(r);
                    ++m;
                }
                if (m >= 2) {
                    for (int k = 0; k < m; ++k) assigned[packed_rows[packed_off + k]] = true;
                    plans[n_plans++] = {packed_off, m, pp, pb, /*run_pfx=*/true, need_sfx};
                    packed_off += m;
                }
            } else {
                const void* p0 = pools[i];
                if ((uintptr_t(p0) & 15u) != 0u) continue;
                int m = 0;
                for (int r = i; r < rows; ++r) {
                    if (assigned[r]) continue;
                    if ((pfx_blocks ? pfx_blocks[r] : 0) != 0 || pools[r] != p0) continue;
                    packed_rows[packed_off + m] = uint16_t(r);
                    ++m;
                }
                if (m >= 2) {
                    for (int k = 0; k < m; ++k) assigned[packed_rows[packed_off + k]] = true;
                    plans[n_plans++] = {packed_off, m, p0, max_blocks, /*run_pfx=*/true, /*run_sfx=*/false};
                    packed_off += m;
                }
            }
        }

        int n_simt_spans = 0;
        for (int r = 0; r < rows; ) {
            if (assigned[r]) {
                ++r;
                continue;
            }
            ++n_simt_spans;
            while (r < rows && !assigned[r]) ++r;
        }

        bool all_pb0 = true;
        bool all_contig = true;
        for (int pi = 0; pi < n_plans; ++pi) {
            const auto& pl = plans[pi];
            if (pl.run_sfx || (pfx_blocks && pfx_blocks[packed_rows[pl.off]] != 0)) {
                all_pb0 = false;
                break;
            }
            const int g0 = int(packed_rows[pl.off]);
            for (int k = 1; k < pl.count; ++k) {
                if (int(packed_rows[pl.off + k]) != g0 + k) {
                    all_contig = false;
                    break;
                }
            }
            if (!all_contig) break;
        }
        const bool prefer_contig_sfx = (all_pb0 && all_contig && n_plans >= 2 && range_aligned16(0, rows, false));

        if (n_plans > 0 && !prefer_contig_sfx) {
            if ((n_plans + n_simt_spans) > kMaxGroupedLeases) {
                // High room count: single SIMT lease avoids mid-call DescRing slot wraparound.
                return launch_score_simt_sub(idx_q, pools, pfx_pools, pfx_blocks, max_blocks_row,
                                             score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                                             at, rows, f16_idx, stream, /*skip_pfx=*/false);
            }
            gpu::metal::ParallelScope grp_par(static_cast<gpu::Stream>(stream), (n_plans + n_simt_spans) > 1);
            const void* packed_sfx[kQsaScoreR256MaxRows]{};
            for (int pi = 0; pi < n_plans; ++pi) {
                const auto& pl = plans[pi];
                const int g0 = int(packed_rows[pl.off]);
                bool is_contig = true;
                for (int k = 1; k < pl.count; ++k) {
                    if (int(packed_rows[pl.off + k]) != g0 + k) {
                        is_contig = false;
                        break;
                    }
                }
                if (is_contig) {
                    if (!launch_score_mpp_group(
                            idx_q + size_t(g0) * iq, pl.shared_pfx, pl.pfx_blocks,
                            pl.run_sfx ? (pools + g0) : nullptr,
                            max_blocks_row ? (max_blocks_row + g0) : nullptr,
                            score + size_t(g0) * size_t(score_stride), score_stride, max_blocks,
                            idx_heads, idx_block, at + 2 * g0, pl.count, f16_idx, dev_k,
                            pl.run_pfx, pl.run_sfx, stream)) {
                        return false;
                    }
                } else {
                    if (pl.run_sfx) {
                        for (int k = 0; k < pl.count; ++k) {
                            packed_sfx[k] = pools[packed_rows[pl.off + k]];
                        }
                    }
                    if (!launch_score_mpp_group(
                            idx_q, pl.shared_pfx, pl.pfx_blocks,
                            pl.run_sfx ? packed_sfx : nullptr, max_blocks_row,
                            score, score_stride, max_blocks,
                            idx_heads, idx_block, at, pl.count, f16_idx, dev_k,
                            pl.run_pfx, pl.run_sfx, stream,
                            packed_rows + pl.off, rows)) {
                        return false;
                    }
                }
            }
            for (int r = 0; r < rows; ) {
                if (assigned[r]) {
                    ++r;
                    continue;
                }
                const int s0 = r;
                while (r < rows && !assigned[r]) ++r;
                const int m = r - s0;
                if (!launch_score_simt_sub(
                        idx_q + size_t(s0) * iq,
                        pools + s0,
                        pfx_pools ? (pfx_pools + s0) : nullptr,
                        pfx_blocks ? (pfx_blocks + s0) : nullptr,
                        max_blocks_row ? (max_blocks_row + s0) : nullptr,
                        score + size_t(s0) * size_t(score_stride),
                        score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                        at + 2 * s0, m, f16_idx, stream, /*skip_pfx=*/false)) {
                    return false;
                }
            }
            return true;
        }
        // n_plans == 0: fall through to existing contiguous path (handles pb==0 sfx_r256 fallback).
    }

    // Partition [0, rows) into contiguous MPP-eligible groups and coalesced SIMT fallback spans.
    int g0 = 0;
    int simt_begin = -1;
    auto flush_simt = [&](int simt_end) -> bool {
        if (simt_begin < 0 || simt_end <= simt_begin) {
            simt_begin = -1;
            return true;
        }
        const int m = simt_end - simt_begin;
        const bool ok = launch_score_simt_sub(
            idx_q + size_t(simt_begin) * iq,
            pools + simt_begin,
            pfx_pools ? (pfx_pools + simt_begin) : nullptr,
            pfx_blocks ? (pfx_blocks + simt_begin) : nullptr,
            max_blocks_row ? (max_blocks_row + simt_begin) : nullptr,
            score + size_t(simt_begin) * size_t(score_stride),
            score_stride, max_blocks, idx_heads, idx_dim, idx_block,
            at + 2 * simt_begin, m, f16_idx, stream, /*skip_pfx=*/false);
        simt_begin = -1;
        return ok;
    };

    while (g0 < rows) {
        const int32_t pb0 = pfx_blocks ? pfx_blocks[g0] : 0;
        if (pb0 > 0) {
            const void* pp0 = pfx_pools[g0];
            int g1 = g0 + 1;
            while (g1 < rows && pfx_blocks[g1] == pb0 && pfx_pools[g1] == pp0) {
                ++g1;
            }
            const int m = g1 - g0;
            if (m >= 2 && ((uintptr_t(pp0) & 15u) == 0u) && range_aligned16(g0, g1, false)) {
                if (!flush_simt(g0)) return false;
                if (!launch_score_mpp_group(
                        idx_q + size_t(g0) * iq, pp0, pb0,
                        pools + g0, max_blocks_row ? (max_blocks_row + g0) : nullptr,
                        score + size_t(g0) * size_t(score_stride), score_stride, max_blocks,
                        idx_heads, idx_block, at + 2 * g0, m, f16_idx, dev_k,
                        /*run_pfx=*/true, /*run_sfx=*/(max_blocks > pb0), stream)) {
                    return false;
                }
            } else {
                if (simt_begin < 0) simt_begin = g0;
            }
            g0 = g1;
        } else {
            int g1 = g0 + 1;
            while (g1 < rows && (pfx_blocks ? pfx_blocks[g1] : 0) == 0) {
                ++g1;
            }
            const int m = g1 - g0;
            bool all_same_pool = (m >= 2);
            int max_seg_rows = 1;
            int cur_seg = 1;
            for (int r = g0 + 1; r < g1; ++r) {
                if (pools[r] != pools[g0]) all_same_pool = false;
                if (pools[r] == pools[r - 1]) {
                    ++cur_seg;
                    if (cur_seg > max_seg_rows) max_seg_rows = cur_seg;
                } else {
                    cur_seg = 1;
                }
            }
            if (all_same_pool && range_aligned16(g0, g1, false)) {
                if (!flush_simt(g0)) return false;
                if (!launch_score_mpp_group(
                        idx_q + size_t(g0) * iq, pools[g0], max_blocks,
                        pools + g0, max_blocks_row ? (max_blocks_row + g0) : nullptr,
                        score + size_t(g0) * size_t(score_stride), score_stride, max_blocks,
                        idx_heads, idx_block, at + 2 * g0, m, f16_idx, dev_k,
                        /*run_pfx=*/true, /*run_sfx=*/false, stream)) {
                    return false;
                }
            } else if (m >= 2 && max_seg_rows >= 2 && range_aligned16(g0, g1, false)) {
                if (!flush_simt(g0)) return false;
                if (!launch_score_mpp_group(
                        idx_q + size_t(g0) * iq, nullptr, 0,
                        pools + g0, max_blocks_row ? (max_blocks_row + g0) : nullptr,
                        score + size_t(g0) * size_t(score_stride), score_stride, max_blocks,
                        idx_heads, idx_block, at + 2 * g0, m, f16_idx, dev_k,
                        /*run_pfx=*/false, /*run_sfx=*/true, stream)) {
                    return false;
                }
            } else {
                if (simt_begin < 0) simt_begin = g0;
            }
            g0 = g1;
        }
    }
    return flush_simt(rows);
}

bool qsa_score_seqs_r256_raw(const float* idx_q, const void* const* pools,
                             const void* const* pfx_pools, const int32_t* pfx_blocks,
                             const int32_t* max_blocks_row, float* score, int score_stride,
                             int max_blocks, int idx_heads, int idx_dim, int idx_block,
                             const long long* at, int rows, bool f16_idx, void* stream,
                             bool allow_mpp, bool dev_k, bool skip_pfx_simt) {
    return qsa_score_seqs_r256_impl(idx_q, pools, pfx_pools, pfx_blocks, max_blocks_row,
                                    score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                                    at, rows, f16_idx, stream, allow_mpp, dev_k, skip_pfx_simt,
                                    /*allow_grouped=*/false);
}

bool qsa_score_seqs_r256_grouped_raw(const float* idx_q, const void* const* pools,
                                     const void* const* pfx_pools, const int32_t* pfx_blocks,
                                     const int32_t* max_blocks_row, float* score, int score_stride,
                                     int max_blocks, int idx_heads, int idx_dim, int idx_block,
                                     const long long* at, int rows, bool f16_idx, void* stream,
                                     bool allow_mpp, bool dev_k, bool skip_pfx_simt) {
    return qsa_score_seqs_r256_impl(idx_q, pools, pfx_pools, pfx_blocks, max_blocks_row,
                                    score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                                    at, rows, f16_idx, stream, allow_mpp, dev_k, skip_pfx_simt,
                                    /*allow_grouped=*/true);
}

bool qsa_topk_seqs_r256_raw(const float* score, int score_stride, int32_t* sel_ids, int sel_cap,
                            int32_t* sel_count, int top_blocks, int idx_block,
                            const long long* at, int rows, void* stream) {
    if (rows < 1 || rows > kQsaScoreR256MaxRows || score_stride <= 0 || sel_cap <= 0 ||
        top_blocks <= 0 || idx_block <= 0) {
        return false;
    }
    if (!score || !sel_ids || !sel_count || !at) return false;

    if (score_stride > 4096) {
        // q4_qsa_topk_seqs_metal natively supports arbitrary rows (grid.x = rows) using
        // q4_qsa_topk_large_2pass / q4_qsa_topk_kernel with zero descriptor overhead.
        q4_qsa_topk_seqs_metal(score, score_stride, sel_ids, sel_cap, sel_count,
                               top_blocks, idx_block, at, rows, stream);
        return true;
    }

    if (!qsa_score_r256_base_ready()) return false;

    QsaTopkR256Args a{};
    a.score = score;
    a.sel_ids = sel_ids;
    a.sel_count = sel_count;
    a.at = at;
    a.score_stride = score_stride;
    a.sel_cap = sel_cap;
    a.top_blocks = top_blocks;
    a.idx_block = idx_block;
    a.rows = rows;

    const void* refs[4] = {score, sel_ids, sel_count, at};
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::W,
        gpu::metal::Access::W, gpu::metal::Access::R,
    };
    const size_t sizes[4] = {
        4ULL * size_t(rows) * size_t(score_stride),
        4ULL * size_t(rows) * size_t(sel_cap),
        4ULL * size_t(rows),
        16ULL * size_t(rows),
    };
    const char* kname = (score_stride <= 1024) ? "q4_qsa_topk_seqs_r256_small_4"
                      : (score_stride <= 2048) ? "q4_qsa_topk_seqs_r256_small_8"
                                               : "q4_qsa_topk_seqs_r256_small_16";
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, sizes[0] + sizes[1] + sizes[2], 0ULL});
    }
    dispatch(kLibName, qsa_score_r256_source(), kname, a, stream,
             {uint32_t(rows), 1u, 1u}, 256u,
             {refs, 4u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
    return true;
}

bool qsa_idx_store_pool_seqs_r256_raw(const float* idx_kraw, const float* w_k_norm,
                                      float* const* raw_rings, void* const* pools,
                                      const int32_t* pfx_blocks, bool pool_f16,
                                      const long long* at, int idx_dim, int idx_block,
                                      int n_rot, float theta_scale, int sections,
                                      int rows, float eps, void* stream) {
    if (rows < 1 || rows > kQsaScoreR256MaxRows) return false;
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % 32) != 0) return false;
    if (idx_block < 1 || idx_block >= kIdxRawRing) return false;
    if (!idx_kraw || !w_k_norm || !raw_rings || !pools || !at) return false;
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
    if (!qsa_score_r256_base_ready()) return false;

    // Validate per-sequence contiguity, uniqueness, and intra-sequence ring wraparound safety:
    // a sequence run of length m is race-free iff m <= kIdxRawRing - idx_block and its raw_ring
    // does not appear in any other non-contiguous run.
    const float* closed_rings[kQsaScoreR256MaxRows]{};
    int n_closed = 0;
    int cur_first = 0;
    int run_len = 0;
    const int max_run = kIdxRawRing - idx_block;
    for (int r = 0; r < rows; ++r) {
        if (!raw_rings[r]) return false;
        const int32_t pb = pfx_blocks ? pfx_blocks[r] : 0;
        if (pb < 0) return false;
        if (pb == 0 && !pools[r]) return false;
        if (r == 0) {
            cur_first = 0;
            run_len = 1;
        } else if (raw_rings[r] == raw_rings[r - 1]) {
            const int32_t pb_first = pfx_blocks ? pfx_blocks[cur_first] : 0;
            if (pools[r] != pools[cur_first] || pb != pb_first) return false;
            ++run_len;
        } else {
            closed_rings[n_closed++] = raw_rings[cur_first];
            for (int c = 0; c < n_closed; ++c) {
                if (closed_rings[c] == raw_rings[r]) return false;
            }
            cur_first = r;
            run_len = 1;
        }
        if (run_len > max_run) return false;
    }

    auto lease = desc_ring().acquire(stream);
    if (!lease) return false;

    auto* d_rows = static_cast<QsaIdxStoreR256RowDesc*>(lease.host_ptr);
    const size_t kraw_b = 4ULL * size_t(rows) * size_t(idx_dim);
    const size_t ring_b = 4ULL * size_t(kIdxRawRing) * size_t(idx_dim);
    const size_t desc_b = sizeof(QsaIdxStoreR256RowDesc) * size_t(rows);

    RefSet refs;
    if (!refs.add(idx_kraw, gpu::metal::Access::R, kraw_b) ||
        !refs.add(w_k_norm, gpu::metal::Access::R, 4ULL * size_t(idx_dim)) ||
        !refs.add(at, gpu::metal::Access::R, 16ULL * size_t(rows)) ||
        !refs.add(lease.dev_ptr, gpu::metal::Access::R, desc_b)) {
        return false;
    }

    int seq_first = 0;
    for (int r = 0; r < rows; ++r) {
        if (r > 0 && raw_rings[r] != raw_rings[r - 1]) seq_first = r;
        const int32_t pb = pfx_blocks ? pfx_blocks[r] : 0;
        d_rows[r].raw_ring = raw_rings[r];
        d_rows[r].pool = pools[r];
        d_rows[r].pfx_blocks = pb;
        d_rows[r].seq_first = seq_first;
        if (r == seq_first) {
            if (!refs.add(raw_rings[r], gpu::metal::Access::RW, ring_b) ||
                !refs.add(pools[r], gpu::metal::Access::W, 0ULL)) {
                return false;
            }
        }
    }

    QsaIdxStoreR256Args a{};
    a.idx_kraw = idx_kraw;
    a.w_k_norm = w_k_norm;
    a.at = at;
    a.descs = lease.dev_ptr;
    a.idx_dim = idx_dim;
    a.idx_block = idx_block;
    a.n_rot = n_rot;
    a.sections = sections;
    a.rows = rows;
    a.theta_scale = theta_scale;
    a.eps = eps;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t pool_b = (pool_f16 ? 2ULL : 4ULL) * uint64_t(rows) * uint64_t(idx_dim);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, kraw_b + pool_b, 0ULL});
    }

    lease.mark_dispatched(stream);
    dispatch(kLibName, qsa_score_r256_source(),
             pool_f16 ? "q4_idx_store_pool_seqs_r256_f16" : "q4_idx_store_pool_seqs_r256_f32",
             a, stream, {uint32_t(rows), 1u, 1u}, uint32_t(idx_dim),
             refs.resources(), 0u, /*fast_math=*/false);
    return true;
}

bool qsa_score_r256_flag_on() noexcept {
    const int ov = g_override_qsa_score_r256.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = parse_optional_bool_env("STRATA_METAL_QSA_SCORE_R256");
    if (env >= 0) return env != 0;
    return metal_tier_defaults_now().qsa_score_r256;
}

bool qsa_score_r256_grouped_flag_on() noexcept {
    const int ov = g_override_qsa_score_r256_grouped.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = parse_optional_bool_env("STRATA_METAL_QSA_SCORE_R256_GROUPED");
    if (env >= 0) return env != 0;
    return metal_tier_defaults_now().qsa_score_r256_grouped;
}

}  // namespace metal_detail

void metal_qsa_score_r256_set_override(int v) noexcept {
    g_override_qsa_score_r256.store(v, std::memory_order_relaxed);
}

bool metal_qsa_score_r256_enabled() noexcept {
    if (!gpu::metal::optimize()) return false;
    if (!metal_detail::hw_topo().is_apple10) return false;
    if (metal_detail::metal_force_m3_enabled()) return false;
    if (!metal_detail::qsa_score_r256_flag_on()) return false;
    return metal_detail::qsa_score_r256_ready();
}

void metal_qsa_score_r256_grouped_set_override(int v) noexcept {
    g_override_qsa_score_r256_grouped.store(v, std::memory_order_relaxed);
}

bool metal_qsa_score_r256_grouped_enabled() noexcept {
    if (!metal_qsa_score_r256_enabled()) return false;
    return metal_detail::qsa_score_r256_grouped_flag_on();
}

void q4_qsa_score_r256_warm_pipelines() {
    if (!metal_qsa_score_r256_enabled()) return;
    (void) metal_detail::qsa_score_r256_ready();
}

bool q4_kv_store_seqs_r256(const float* k, const float* v, const QsaKvStoreR256Desc& seqs,
                           const long long* at, int kv_elems, void* stream, int head_dim) {
    if (!metal_qsa_score_r256_enabled()) return false;
    return metal_detail::qsa_kv_store_seqs_r256_raw(k, v, seqs, at, kv_elems, stream, head_dim);
}

bool q4_qsa_score_seqs_r256(const float* idx_q, const void* const* pools,
                            const void* const* pfx_pools, const int32_t* pfx_blocks,
                            const int32_t* max_blocks_row, float* score, int score_stride,
                            int max_blocks, int idx_heads, int idx_dim, int idx_block,
                            const long long* at, int rows, bool f16_idx, void* stream) {
    if (!metal_qsa_score_r256_enabled()) return false;
    return metal_detail::qsa_score_seqs_r256_raw(
        idx_q, pools, pfx_pools, pfx_blocks, max_blocks_row,
        score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
        at, rows, f16_idx, stream, /*allow_mpp=*/true, /*dev_k=*/f16_idx, /*skip_pfx_simt=*/false);
}

bool q4_qsa_score_seqs_r256_grouped(const float* idx_q, const void* const* pools,
                                    const void* const* pfx_pools, const int32_t* pfx_blocks,
                                    const int32_t* max_blocks_row, float* score, int score_stride,
                                    int max_blocks, int idx_heads, int idx_dim, int idx_block,
                                    const long long* at, int rows, bool f16_idx, void* stream) {
    if (!metal_qsa_score_r256_grouped_enabled()) return false;
    return metal_detail::qsa_score_seqs_r256_grouped_raw(
        idx_q, pools, pfx_pools, pfx_blocks, max_blocks_row,
        score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
        at, rows, f16_idx, stream, /*allow_mpp=*/true, /*dev_k=*/f16_idx, /*skip_pfx_simt=*/false);
}

bool q4_qsa_topk_seqs_r256(const float* score, int score_stride, int32_t* sel_ids, int sel_cap,
                           int32_t* sel_count, int top_blocks, int idx_block,
                           const long long* at, int rows, void* stream) {
    if (!metal_qsa_score_r256_enabled()) return false;
    return metal_detail::qsa_topk_seqs_r256_raw(
        score, score_stride, sel_ids, sel_cap, sel_count,
        top_blocks, idx_block, at, rows, stream);
}

bool q4_idx_store_pool_seqs_r256(const float* idx_kraw, const float* w_k_norm,
                                 float* const* raw_rings, void* const* pools,
                                 const int32_t* pfx_blocks, bool pool_f16,
                                 const long long* at, int idx_dim, int idx_block,
                                 int n_rot, float theta_scale, int sections,
                                 int rows, float eps, void* stream) {
    if (!metal_qsa_score_r256_enabled()) return false;
    return metal_detail::qsa_idx_store_pool_seqs_r256_raw(
        idx_kraw, w_k_norm, raw_rings, pools, pfx_blocks, pool_f16,
        at, idx_dim, idx_block, n_rot, theta_scale, sections, rows, eps, stream);
}

}  // namespace strata::poly
