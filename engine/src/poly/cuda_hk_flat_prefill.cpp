// src/poly/cuda_hk_flat_prefill.cpp - CUDA/HIP ephemeral shared flat-KV NVFP4 prefill store
// and slab-pooled race-free async chunk-table allocator for --batch > 0 --kv-block-cache.
#include "cuda_hk_flat_prefill.hpp"

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

#include "hip_hw_topo.hpp"
#include "hk_slab_pool.hpp"
#include "host_numa_slab.hpp"
#include "qwen4_kernels.hpp"
#include "vram_physical.hpp"

#include <cuda_runtime.h>
#if defined(STRATA_USE_HIP) && defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace strata::poly {
namespace {

inline cudaStream_t to_cuda_stream(void* s) noexcept {
    return reinterpret_cast<cudaStream_t>(s);
}

inline void ck_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("cuda_hk_flat_prefill: ") + what + ": " + cudaGetErrorString(e));
    }
}

class ScopedCard {
public:
    ScopedCard(int device, bool split) noexcept : switch_(split || device != 0) {
        if (!switch_) return;
        (void) cudaGetDevice(&was_);
        if (was_ != device) (void) cudaSetDevice(device);
        else switch_ = false;
    }
    ~ScopedCard() {
        if (switch_) (void) cudaSetDevice(was_);
    }
    ScopedCard(const ScopedCard&) = delete;
    ScopedCard& operator=(const ScopedCard&) = delete;

private:
    bool switch_ = false;
    int was_ = 0;
};

struct TableStageEntry {
    size_t slice_idx = 0;
    bool uploaded_once = false;
    uint64_t last_upload_gen = 0;
};

struct CudaHkTableStage {
    int device = 0;
    bool split = false;
    uint8_t** pinned_base = nullptr;
    size_t total_tables = 0;
    size_t max_chunks = 0;
    size_t next_slice = 0;
    uint64_t next_gen = 1;
    uint64_t synced_gen = 0;
    std::mutex mu;
    std::unordered_map<uint8_t**, TableStageEntry> entries;

    CudaHkTableStage(int dev, bool spl, size_t n_tables, size_t mc)
        : device(dev), split(spl), total_tables(n_tables), max_chunks(mc) {
        if (n_tables == 0 || mc == 0) return;
        constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
        if (n_tables > kMaxSz / mc) return;
        const size_t total_ptrs = n_tables * mc;
        if (total_ptrs > kMaxSz / sizeof(uint8_t*)) return;
        const size_t bytes = total_ptrs * sizeof(uint8_t*);
        ScopedCard here(device, split);
        void* p = nullptr;
#if defined(STRATA_USE_HIP)
        const cudaError_t e = hipHostMalloc(&p, bytes, hipHostMallocPortable);
#else
        const cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocPortable);
#endif
        if (e == cudaSuccess && p != nullptr) {
            std::memset(p, 0, bytes);
            pinned_base = static_cast<uint8_t**>(p);
        } else {
            (void) cudaGetLastError();
        }
    }

    ~CudaHkTableStage() {
        if (pinned_base) {
            ScopedCard here(device, split);
            (void) cudaFreeHost(pinned_base);
            pinned_base = nullptr;
        }
    }

    CudaHkTableStage(const CudaHkTableStage&) = delete;
    CudaHkTableStage& operator=(const CudaHkTableStage&) = delete;
};

struct RegPtrTracker {
    std::mutex mu;
    std::unordered_set<void*> ptrs;
};

std::atomic<size_t> g_regslab_alloc_total{0};
std::atomic<size_t> g_regslab_live_count{0};

}  // namespace

size_t cuda_hk_regslab_alloc_total_for_test() noexcept {
    return g_regslab_alloc_total.load(std::memory_order_acquire);
}

size_t cuda_hk_regslab_live_count_for_test() noexcept {
    return g_regslab_live_count.load(std::memory_order_acquire);
}

CudaHkFlatStore::~CudaHkFlatStore() {
    clear(device_, split_);
}

void CudaHkFlatStore::configure(int device, bool split, int n_qsa_layers, int64_t cap_rows,
                                size_t nvfp4_row_bytes, std::vector<int> slot_map) {
    if (allocated_) clear(device_, split_);
    device_ = device;
    split_ = split;
    n_qsa_layers_ = n_qsa_layers > 0 ? n_qsa_layers : 0;
    cap_rows_ = cap_rows > 0 ? cap_rows : 0;
    row_bytes_ = nvfp4_row_bytes;
    allocated_ = false;
    alloc_failed_ = false;
    mirror_slot_to_qsa_ = std::move(slot_map);
    state_.init(n_qsa_layers_, cap_rows_);
}

void CudaHkFlatStore::free_buffers_no_card() noexcept {
    const size_t prev_b = vram_bytes();
    for (uint8_t* p : d_k_) {
        if (p) (void) cudaFree(p);
    }
    for (uint8_t* p : d_v_) {
        if (p) (void) cudaFree(p);
    }
    d_k_.clear();
    d_v_.clear();
    allocated_ = false;
    state_.invalidate_all();
    if (prev_b > 0) {
        constexpr size_t kMaxI64 = static_cast<size_t>(std::numeric_limits<int64_t>::max());
        try {
            adjust_vram_cap_dev(device_, -static_cast<int64_t>(std::min<size_t>(prev_b, kMaxI64)));
        } catch (...) {}
    }
}

void CudaHkFlatStore::clear(int device, bool split) noexcept {
    if (!d_k_.empty() || !d_v_.empty()) {
        ScopedCard here(device, split);
        free_buffers_no_card();
    } else {
        allocated_ = false;
        state_.invalidate_all();
    }
}

bool CudaHkFlatStore::ensure_allocated() {
    if (allocated_) return true;
    if (alloc_failed_) return false;
    if (n_qsa_layers_ <= 0 || cap_rows_ <= 0 ||
        cap_rows_ > static_cast<int64_t>(std::numeric_limits<int>::max()) ||
        row_bytes_ == 0 || (row_bytes_ % 16u) != 0u) {
        alloc_failed_ = true;
        return false;
    }

    ScopedCard here(device_, split_);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        alloc_failed_ = true;
        return false;
    }
    free_b = cuda_detail::cuda_uma_clamp_free_current_device(free_b, total_b);
    free_b = vram_cap_free_bytes(free_b, device_);
    const CudaHkFlatHeadroomResult hr =
        cuda_hk_flat_check_headroom(n_qsa_layers_, cap_rows_, row_bytes_, free_b);
    if (!hr.ok) {
        alloc_failed_ = true;
        std::fprintf(stderr,
                     "strata-poly: batch host-KV flat prefill disabled: need %.1f MiB "
                     "(%.1f MiB flat + 1024.0 MiB margin), free %.1f MiB\n",
                     double(hr.required_bytes) / double(size_t(1) << 20),
                     double(hr.flat_bytes) / double(size_t(1) << 20),
                     double(free_b) / double(size_t(1) << 20));
        return false;
    }

    const size_t plane_bytes = static_cast<size_t>(cap_rows_) * row_bytes_;
    d_k_.assign(static_cast<size_t>(n_qsa_layers_), nullptr);
    d_v_.assign(static_cast<size_t>(n_qsa_layers_), nullptr);
    for (int i = 0; i < n_qsa_layers_; ++i) {
        void* pk = nullptr;
        void* pv = nullptr;
        const cudaError_t ek = cudaMalloc(&pk, plane_bytes);
        const cudaError_t ev = (ek == cudaSuccess) ? cudaMalloc(&pv, plane_bytes) : ek;
        if (ek != cudaSuccess || ev != cudaSuccess || !pk || !pv) {
            if (pk) (void) cudaFree(pk);
            if (pv) (void) cudaFree(pv);
            (void) cudaGetLastError();
            free_buffers_no_card();
            alloc_failed_ = true;
            std::fprintf(stderr,
                         "strata-poly: batch host-KV flat prefill allocation failed at layer %d/%d (%.1f MiB); "
                         "falling back to ring+block-cache\n",
                         i, n_qsa_layers_, double(hr.flat_bytes) / double(size_t(1) << 20));
            return false;
        }
        d_k_[static_cast<size_t>(i)] = static_cast<uint8_t*>(pk);
        d_v_[static_cast<size_t>(i)] = static_cast<uint8_t*>(pv);
    }

    state_.init(n_qsa_layers_, cap_rows_);
    allocated_ = true;
    const size_t flat_b = vram_bytes();
    if (flat_b > 0) {
        constexpr size_t kMaxI64 = static_cast<size_t>(std::numeric_limits<int64_t>::max());
        adjust_vram_cap_dev(device_, static_cast<int64_t>(std::min<size_t>(flat_b, kMaxI64)));
    }
    std::fprintf(stderr,
                 "strata-poly: batch host-KV flat prefill enabled: %d QSA layers x %lld rows NVFP4 (%.1f MiB)\n",
                 n_qsa_layers_, static_cast<long long>(cap_rows_),
                 double(hr.flat_bytes) / double(size_t(1) << 20));
    return true;
}

bool CudaHkFlatStore::store_nvfp4(bool is_qsa, bool nvfp4_kv, bool recording, bool has_at,
                                  int hk_mirror_slot, int seq, int64_t pos, int n,
                                  int ring, int n_kv, int head_dim,
                                  const float* k_f32, const float* v_f32,
                                  uint8_t* k_ring_dev, uint8_t* v_ring_dev,
                                  const HkChunkedMirror& hk_mirror, void* stream) {
    CudaHkFlatEligibilityInput el{};
    el.tier_enabled = cuda_hk_flat_prefill_enabled();
    el.batch_hostkv = true;
    el.nvfp4_kv = nvfp4_kv;
    el.recording = recording;
    el.has_at = has_at;
    el.is_qsa = is_qsa;
    el.hk_mirror_slot = hk_mirror_slot;
    el.mirror_initialized = hk_mirror.initialized();
    el.pos = pos;
    el.n = n;
    el.max_context = cap_rows_;
    if (!cuda_hk_flat_eligible(el)) return false;

    const int qsa_idx = qsa_index_for_slot(hk_mirror_slot);
    if (qsa_idx < 0 || ring <= 0 || n_kv <= 0 || head_dim <= 0 ||
        !k_f32 || !v_f32 || !k_ring_dev || !v_ring_dev) {
        return false;
    }
    if (!allocated_ && pos > 0 && !cuda_hk_flat_refill_worthwhile(pos, n)) return false;
    if (!ensure_allocated()) return false;

    const int alloc_chunks =
        (hk_mirror.initialized() && seq >= 0 && seq < hk_mirror.n_seq()) ? hk_mirror.allocated_chunks(seq) : 0;
    const int need_chunks_pos = (pos == 0) ? 0 : static_cast<int>((pos + kHkChunkRows - 1) / kHkChunkRows);
    const int need_chunks_end = static_cast<int>((pos + n + kHkChunkRows - 1) / kHkChunkRows);
    if (alloc_chunks < need_chunks_end) {
        state_.invalidate_all();
        return false;
    }
    const bool mirror_covers_pos = (pos == 0) || (alloc_chunks >= need_chunks_pos);

    const CudaHkFlatPrepareResult prep = state_.prepare_layer(qsa_idx, seq, pos, n, mirror_covers_pos);
    if (!prep.ok) return false;

    ScopedCard here(device_, split_);
    cudaStream_t st = to_cuda_stream(stream);
    uint8_t* const flat_k = d_k_[static_cast<size_t>(qsa_idx)];
    uint8_t* const flat_v = d_v_[static_cast<size_t>(qsa_idx)];
    const size_t rb = row_bytes_;

    // Refill [0, pos) from pinned host mirror before writing [pos, pos + n) when switching owners or resuming.
    if (prep.action == CudaHkFlatAction::kRefillPrefix) {
        hk_mirror.for_each_chunk_span(
            seq, hk_mirror_slot, 0, 0, pos,
            [&](const uint8_t* host_ptr, int64_t r_start, int64_t count) {
                ck_cuda(cudaMemcpyAsync(flat_k + static_cast<size_t>(r_start) * rb, host_ptr,
                                        static_cast<size_t>(count) * rb, cudaMemcpyHostToDevice, st),
                        "refill prefix K");
            });
        hk_mirror.for_each_chunk_span(
            seq, hk_mirror_slot, 1, 0, pos,
            [&](const uint8_t* host_ptr, int64_t r_start, int64_t count) {
                ck_cuda(cudaMemcpyAsync(flat_v + static_cast<size_t>(r_start) * rb, host_ptr,
                                        static_cast<size_t>(count) * rb, cudaMemcpyHostToDevice, st),
                        "refill prefix V");
            });
    }

    // 1. Single-launch NVFP4 quantize + store directly into flat_k / flat_v for all n rows.
    q4_kv_store_nvfp4(k_f32, v_f32, flat_k, flat_v, n_kv, head_dim, pos, n, stream, /*ring=*/0);

    // 2. Keep permanent per-sequence VRAM ring 100% coherent via at most 2 D2D spans per plane.
    const CudaHkRingTailPlan tail = cuda_hk_plan_ring_tail(pos, n, ring);
    const size_t ring_base = static_cast<size_t>(seq) * static_cast<size_t>(ring);
    for (int s = 0; s < tail.count; ++s) {
        const CudaHkRingTailSpan& sp = tail.spans[s];
        const size_t bytes = static_cast<size_t>(sp.n_rows) * rb;
        ck_cuda(cudaMemcpyAsync(k_ring_dev + (ring_base + static_cast<size_t>(sp.dst_row0)) * rb,
                                flat_k + static_cast<size_t>(sp.src_row0) * rb,
                                bytes, cudaMemcpyDeviceToDevice, st),
                "ring tail K");
        ck_cuda(cudaMemcpyAsync(v_ring_dev + (ring_base + static_cast<size_t>(sp.dst_row0)) * rb,
                                flat_v + static_cast<size_t>(sp.src_row0) * rb,
                                bytes, cudaMemcpyDeviceToDevice, st),
                "ring tail V");
    }

    // 3. Single-launch mirror of [pos, pos + n) from flat_k / flat_v into pinned chunked host mirror.
    // Because pos >= 0 and pos + n <= cap_rows_ <= INT_MAX, cell % cap_rows_ == cell without wrap.
    Q4HkSharedLayer L_flat{};
    L_flat.ent = nullptr;
    L_flat.n_planes = 2;
    L_flat.plane[0] = {flat_k, hk_mirror.device_chunk_table(seq, hk_mirror_slot, 0),
                       static_cast<int>(rb), static_cast<int>(rb), 0};
    L_flat.plane[1] = {flat_v, hk_mirror.device_chunk_table(seq, hk_mirror_slot, 1),
                       static_cast<int>(rb), static_cast<int>(rb), 0};
    q4_hk_mirror_chunked(L_flat, nullptr, pos, n, static_cast<int>(cap_rows_), /*ring_base=*/0, stream);

    state_.commit_layer(qsa_idx, seq, pos + n);
    return true;
}

bool CudaHkFlatStore::can_attend(int hk_mirror_slot, int seq, int64_t expected_end,
                                 int n, int buf_rows) const noexcept {
    if (!allocated_ || n < kCudaHkFlatMinRows || n > buf_rows) return false;
    const int qsa_idx = qsa_index_for_slot(hk_mirror_slot);
    return state_.layer_ready_for_attend(qsa_idx, seq, expected_end);
}

void CudaHkFlatStore::attend_nvfp4(int hk_mirror_slot, const float* q, float* out,
                                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                   float* score, size_t score_floats,
                                   int head_dim, int n_head, int n_kv, int n, float attn_scale,
                                   int kv_hint, void* stream,
                                   const float* qg, void* q8_out, bool* gated_done,
                                   void* q8p_act, int64_t q8p_total_rows, int q8p_row_off,
                                   bool qg_bf16, bool* q8p_done) const {
    if (gated_done) *gated_done = false;
    if (q8p_done) *q8p_done = false;
    const int qsa_idx = qsa_index_for_slot(hk_mirror_slot);
    if (!allocated_ || qsa_idx < 0 || qsa_idx >= static_cast<int>(d_k_.size())) {
        throw std::logic_error("CudaHkFlatStore::attend_nvfp4: called without allocated flat layer");
    }
    const uint8_t* const flat_k = d_k_[static_cast<size_t>(qsa_idx)];
    const uint8_t* const flat_v = d_v_[static_cast<size_t>(qsa_idx)];

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (q8p_act != nullptr && qg != nullptr && q8_out == nullptr) {
        if (q4_qsa_attend_v3(q, nullptr, nullptr, Kvq8{}, Kvq8{}, flat_k, flat_v,
                             sel_ids, sel_cap, sel_count, nullptr, score, score_floats,
                             head_dim, n_head, n_kv, n, attn_scale, /*ring=*/0, stream,
                             qg, nullptr, kv_hint
#if defined(STRATA_POLY_HAS_KV_COW)
                             , nullptr
#endif
                             , /*sel_sorted=*/true, q8p_act, q8p_total_rows, q8p_row_off, qg_bf16)) {
            if (q8p_done) *q8p_done = true;
            if (gated_done) *gated_done = true;
            return;
        }
    }
    const bool use_q8 = (qg != nullptr && q8_out != nullptr);
    float* const out_v3 = use_q8 ? nullptr : out;
    void* const q8_v3 = use_q8 ? q8_out : nullptr;
    if ((out_v3 != nullptr || q8_v3 != nullptr) &&
        q4_qsa_attend_v3(q, nullptr, nullptr, Kvq8{}, Kvq8{}, flat_k, flat_v,
                         sel_ids, sel_cap, sel_count, out_v3, score, score_floats,
                         head_dim, n_head, n_kv, n, attn_scale, /*ring=*/0, stream,
                         qg, q8_v3, kv_hint
#if defined(STRATA_POLY_HAS_KV_COW)
                         , nullptr
#endif
                         , /*sel_sorted=*/true, nullptr, 0, 0, qg_bf16)) {
        if (gated_done && qg != nullptr) *gated_done = true;
        return;
    }
#else
    (void) kv_hint;
    (void) qg;
    (void) q8_out;
    (void) q8p_act;
    (void) q8p_total_rows;
    (void) q8p_row_off;
    (void) qg_bf16;
#endif
    if (out == nullptr) {
        throw std::invalid_argument("CudaHkFlatStore::attend_nvfp4: out is null on fallback");
    }
    q4_qsa_attend_nvfp4(q, flat_k, flat_v, sel_ids, sel_cap, sel_count, out,
                        score, score_floats, head_dim, n_head, n_kv, n, attn_scale, /*ring=*/0, stream
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
#if defined(STRATA_POLY_HAS_KV_COW)
                        , nullptr
#endif
                        , /*sel_sorted=*/true
#endif
                        );
}

HkChunkOps make_cuda_hk_chunk_ops(int device, bool split, void* const* stream_ptr,
                                  std::function<void(const char*)> sync_fn,
                                  size_t total_tables, size_t max_chunks,
                                  size_t chunks_per_slab, size_t max_warm_empty_slabs) {
    const bool use_regslab = cuda_detail::cuda_hk_regslab_ple_mlock_enabled();
#if defined(__linux__) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    // Always construct the lightweight pointer tracker on Linux CUDA so live early->final tier transitions
    // (e.g., early=true downgrading to final=baseline) always pair cudaHostUnregister+free vs cudaFreeHost cleanly.
    auto reg_tracker = std::make_shared<RegPtrTracker>();
#else
    (void) use_regslab;
#endif

    auto raw_alloc = [device, split
#if defined(__linux__) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
                      , reg_tracker
#endif
                     ](size_t bytes) -> HkChunkHandle {
        ScopedCard here(device, split);
        void* hp = nullptr;
        size_t alloc_b = bytes > 256 ? bytes : 256;
#if defined(__linux__) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        if (reg_tracker && cuda_detail::cuda_hk_regslab_ple_mlock_enabled()) {
            static const size_t kPage = []() noexcept -> size_t {
                const long pg = ::sysconf(_SC_PAGESIZE);
                return (pg >= 4096 && (pg & (pg - 1)) == 0) ? static_cast<size_t>(pg) : size_t(4096);
            }();
            if (alloc_b <= std::numeric_limits<size_t>::max() - (kPage - 1u)) {
                alloc_b = (alloc_b + (kPage - 1u)) & ~(kPage - 1u);
            }
            const size_t align = (alloc_b >= (size_t(2) << 20) && kPage <= (size_t(2) << 20)) ? (size_t(2) << 20) : kPage;
            if (::posix_memalign(&hp, align, alloc_b) != 0 || !hp) {
                hp = nullptr;
                if (align != kPage && (::posix_memalign(&hp, kPage, alloc_b) != 0 || !hp)) {
                    hp = nullptr;
                }
            }
            if (hp != nullptr) {
                // Interleave across online NUMA nodes BEFORE cudaHostRegister faults pages in (no memset!).
                (void) host_numa_interleave_range(hp, alloc_b);
                if (cudaHostRegister(hp, alloc_b, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess) {
                    void* dp = nullptr;
                    if (cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess && dp != nullptr) {
                        try {
                            std::lock_guard<std::mutex> lk(reg_tracker->mu);
                            reg_tracker->ptrs.insert(hp);
                        } catch (...) {
                            (void) cudaHostUnregister(hp);
                            (void) cudaGetLastError();
                            std::free(hp);
                            return {nullptr, nullptr};
                        }
                        g_regslab_alloc_total.fetch_add(1u, std::memory_order_relaxed);
                        g_regslab_live_count.fetch_add(1u, std::memory_order_relaxed);
                        return {static_cast<uint8_t*>(hp), static_cast<uint8_t*>(dp)};
                    }
                    (void) cudaGetLastError();
                    (void) cudaHostUnregister(hp);
                    (void) cudaGetLastError();
                } else {
                    (void) cudaGetLastError();
                }
                std::free(hp);
                hp = nullptr;
            }
        }
#endif
#if defined(STRATA_USE_HIP)
        const cudaError_t e = hipHostMalloc(&hp, alloc_b,
                                            hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent);
#else
        const cudaError_t e = cudaHostAlloc(&hp, alloc_b, cudaHostAllocPortable | cudaHostAllocMapped);
#endif
        if (e != cudaSuccess || !hp) {
            (void) cudaGetLastError();
            return {nullptr, nullptr};
        }
#if defined(STRATA_USE_HIP) && defined(__linux__)
        // Prevent THP promotion/splits across 8192-row lazy host-KV chunks and pre-fault every 4 KiB
        // page before device access so AMDKFD userptr mappings never hit Page-not-present faults.
#if defined(MADV_NOHUGEPAGE)
        const long pg_l = ::sysconf(_SC_PAGESIZE);
        const size_t pg = (pg_l > 0) ? static_cast<size_t>(pg_l) : size_t(4096);
        if ((pg & (pg - 1u)) == 0u) {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(hp);
            const uintptr_t start = (addr + pg - 1u) & ~(pg - 1u);
            const uintptr_t end = (addr + alloc_b) & ~(pg - 1u);
            if (end > start) {
                (void) ::madvise(reinterpret_cast<void*>(start), static_cast<size_t>(end - start), MADV_NOHUGEPAGE);
            }
        }
#endif
        volatile uint8_t* vp = static_cast<volatile uint8_t*>(hp);
        for (size_t off = 0; off < alloc_b; off += 4096u) vp[off] = 0u;
        vp[alloc_b - 1u] = 0u;
#endif
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || !dp) {
            (void) cudaGetLastError();
            (void) cudaFreeHost(hp);
            return {nullptr, nullptr};
        }
#if defined(STRATA_USE_HIP) && defined(__linux__)
        // Flush Linux AMDKFD GPU UTCL2 via a >2 MiB device alloc+free probe bypassing ROCr SimpleHeap's
        // 2 MiB block cache so newly mapped lazy host-KV chunks are immediately visible to GPU kernels.
        bool flushed = false;
        for (const size_t probe_bytes :
             {hip_detail::kHipTlbFlushPrimaryBytes, hip_detail::kHipTlbFlushFallbackBytes}) {
            void* tp = nullptr;
            if (hipMalloc(&tp, probe_bytes) == hipSuccess && tp != nullptr) {
                if (hipFree(tp) != hipSuccess) (void) hipGetLastError();
                flushed = true;
                break;
            }
            (void) hipGetLastError();
        }
        if (!flushed) std::this_thread::sleep_for(std::chrono::milliseconds(20));
#endif
        return {static_cast<uint8_t*>(hp), static_cast<uint8_t*>(dp)};
    };
    auto raw_free = [device, split
#if defined(__linux__) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
                     , reg_tracker
#endif
                    ](HkChunkHandle h) {
        if (!h.host) return;
        ScopedCard here(device, split);
#if defined(__linux__) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        if (reg_tracker) {
            bool was_registered = false;
            {
                std::lock_guard<std::mutex> lk(reg_tracker->mu);
                was_registered = (reg_tracker->ptrs.erase(h.host) > 0);
            }
            if (was_registered) {
                (void) cudaHostUnregister(h.host);
                (void) cudaGetLastError();
                std::free(h.host);
                g_regslab_live_count.fetch_sub(1u, std::memory_order_relaxed);
                return;
            }
        }
#endif
        (void) cudaFreeHost(h.host);
    };

    // Non-whitelisted tiers, STRATA_CUDA_AUTOTUNE=0, and HIP keep the byte-identical baseline
    // single-chunk synchronous HkChunkOps (no HkSlabPool, no background thread, no async staging).
    const bool use_slab_async = cuda_hk_flat_prefill_enabled() || cuda_hk_slab_pool_enabled();
    if (!use_slab_async) {
        HkChunkOps ops;
        ops.alloc_chunk = std::move(raw_alloc);
        ops.free_chunk = std::move(raw_free);
        ops.alloc_table = [device, split](size_t mc) -> uint8_t** {
            ScopedCard here(device, split);
            void* p = nullptr;
            if (cudaMalloc(&p, mc * sizeof(uint8_t*)) != cudaSuccess || !p) {
                (void) cudaGetLastError();
                return nullptr;
            }
            return static_cast<uint8_t**>(p);
        };
        ops.free_table = [device, split](uint8_t** tbl) {
            if (!tbl) return;
            ScopedCard here(device, split);
            (void) cudaFree(tbl);
        };
        ops.upload_table = [device, split, stream_ptr](uint8_t** dst_table, uint8_t* const* src, size_t count) {
            if (count == 0) return;
            ScopedCard here(device, split);
            void* const st_raw = stream_ptr ? *stream_ptr : nullptr;
            if (st_raw) {
                ck_cuda(cudaMemcpyAsync(dst_table, src, count * sizeof(uint8_t*), cudaMemcpyHostToDevice,
                                        to_cuda_stream(st_raw)),
                        "host-KV chunk table");
            } else {
                ck_cuda(cudaMemcpy(dst_table, src, count * sizeof(uint8_t*), cudaMemcpyHostToDevice),
                        "host-KV chunk table");
            }
        };
        ops.sync_tables = [device, split, stream_ptr, sync_fn]() {
            ScopedCard here(device, split);
            if (sync_fn) {
                sync_fn("host-KV chunk table");
            } else if (stream_ptr && *stream_ptr) {
                ck_cuda(cudaStreamSynchronize(to_cuda_stream(*stream_ptr)), "host-KV chunk table");
            }
        };
        ops.sync_on_grow = true;
        return ops;
    }

    size_t eff_chunks_per_slab = chunks_per_slab;
    size_t eff_max_warm = max_warm_empty_slabs;
    size_t init_prewarm_slabs = 0;
    size_t max_prewarm_bytes = std::numeric_limits<size_t>::max();
    size_t prefetch_trigger_slots = std::numeric_limits<size_t>::max();
    std::function<bool()> regslab_active_fn;
#if defined(__linux__) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (use_regslab && chunks_per_slab == 32 && total_tables >= 256) {
        const size_t avail = host_linux_available_ram_bytes();
        if (avail >= (size_t(32) << 30)) {
            eff_chunks_per_slab = 768;
            eff_max_warm = 2;
            init_prewarm_slabs = 3;
            max_prewarm_bytes = avail / 4u;
            // Defer background 1.73 GiB slab registration until <=128 chunks (~47K tokens, ~1.8s runway)
            // remain in the active slab and keep at most 1 spare warm slab in steady state:
            // eliminates mid-prefill cudaHostRegister stalls on 0->256K C3 (0 extra slabs) while
            // staying fully overlapped on 16x256K+ waves and saving 1.73 GiB peak RAM.
            prefetch_trigger_slots = 128;
            regslab_active_fn = []() -> bool { return cuda_detail::cuda_hk_regslab_ple_mlock_enabled(); };
        }
    }
    if (!use_regslab) {
        // Bound non-regslab warm-empty slab retention (e.g. decoupled sm89-24g pool) to <= 1 32-chunk slab
        // (~144-512 MiB pinned RAM depending on KV format, 0 B extra VRAM).
        eff_max_warm = std::min<size_t>(eff_max_warm, 1u);
    }
#else
    eff_max_warm = std::min<size_t>(eff_max_warm, 1u);
#endif
    auto slab_pool = std::make_shared<HkSlabPool>(std::move(raw_alloc), std::move(raw_free),
                                                  eff_chunks_per_slab, eff_max_warm,
                                                  /*async_prefetch=*/true, init_prewarm_slabs,
                                                  max_prewarm_bytes, prefetch_trigger_slots,
                                                  std::move(regslab_active_fn), chunks_per_slab);
    auto stage = std::make_shared<CudaHkTableStage>(device, split, total_tables, max_chunks);

    auto do_sync = [device, split, stream_ptr, sync_fn, stage]() {
        uint64_t sync_target = 0;
        {
            std::lock_guard<std::mutex> lk(stage->mu);
            sync_target = (stage->next_gen > 1) ? (stage->next_gen - 1) : 0;
        }
        ScopedCard here(device, split);
        if (sync_fn) {
            sync_fn("host-KV chunk table");
        } else if (stream_ptr && *stream_ptr) {
            ck_cuda(cudaStreamSynchronize(to_cuda_stream(*stream_ptr)), "host-KV chunk table");
        }
        std::lock_guard<std::mutex> lk(stage->mu);
        if (sync_target > stage->synced_gen) stage->synced_gen = sync_target;
    };

    HkChunkOps ops;
    ops.alloc_chunk = [slab_pool](size_t bytes) -> HkChunkHandle {
        return slab_pool->alloc_chunk(bytes);
    };
    ops.free_chunk = [slab_pool](HkChunkHandle h) {
        slab_pool->free_chunk(h);
    };
    ops.alloc_table = [device, split, stage](size_t mc) -> uint8_t** {
        ScopedCard here(device, split);
        void* p = nullptr;
        if (cudaMalloc(&p, mc * sizeof(uint8_t*)) != cudaSuccess || !p) {
            (void) cudaGetLastError();
            return nullptr;
        }
        uint8_t** tbl = static_cast<uint8_t**>(p);
        if (stage->pinned_base && mc <= stage->max_chunks) {
            std::lock_guard<std::mutex> lk(stage->mu);
            if (stage->next_slice < stage->total_tables) {
                stage->entries.emplace(tbl, TableStageEntry{stage->next_slice++, false, 0});
            }
        }
        return tbl;
    };
    ops.free_table = [device, split, stage](uint8_t** tbl) {
        if (!tbl) return;
        {
            std::lock_guard<std::mutex> lk(stage->mu);
            stage->entries.erase(tbl);
        }
        ScopedCard here(device, split);
        (void) cudaFree(tbl);
    };
    ops.upload_table = [device, split, stream_ptr, sync_fn, stage](uint8_t** dst_table, uint8_t* const* src,
                                                                   size_t count) {
        if (count == 0) return;
        ScopedCard here(device, split);
        void* const st_raw = stream_ptr ? *stream_ptr : nullptr;

        if (stage->pinned_base && count <= stage->max_chunks) {
            std::unique_lock<std::mutex> lk(stage->mu);
            auto it = stage->entries.find(dst_table);
            if (it != stage->entries.end()) {
                auto compute_span = [&](const TableStageEntry& ent, const uint8_t* const* slice,
                                        size_t& first_diff, size_t& last_diff, bool& need_sync) {
                    first_diff = count;
                    last_diff = 0;
                    need_sync = false;
                    if (!ent.uploaded_once) {
                        first_diff = 0;
                        last_diff = count;
                        need_sync = (st_raw != nullptr && ent.last_upload_gen > stage->synced_gen);
                    } else {
                        bool overwrites_nonnull = false;
                        for (size_t i = 0; i < count; ++i) {
                            if (slice[i] != src[i]) {
                                if (slice[i] != nullptr) overwrites_nonnull = true;
                                if (first_diff == count) first_diff = i;
                                last_diff = i + 1;
                            }
                        }
                        need_sync = (overwrites_nonnull && st_raw != nullptr &&
                                     ent.last_upload_gen > stage->synced_gen);
                    }
                };

                uint8_t** slice = stage->pinned_base + it->second.slice_idx * stage->max_chunks;
                size_t first_diff = count;
                size_t last_diff = 0;
                bool need_sync = false;
                compute_span(it->second, slice, first_diff, last_diff, need_sync);
                if (first_diff == count) return;

                // Release stage->mu across stream sync so no other caller stalls behind GPU sync,
                // then re-lookup dst_table and re-evaluate the diff span.
                while (need_sync) {
                    const uint64_t sync_target = (stage->next_gen > 1) ? (stage->next_gen - 1) : 0;
                    lk.unlock();
                    if (sync_fn) {
                        sync_fn("host-KV chunk table");
                    } else {
                        ck_cuda(cudaStreamSynchronize(to_cuda_stream(st_raw)), "host-KV chunk table");
                    }
                    lk.lock();
                    if (sync_target > stage->synced_gen) stage->synced_gen = sync_target;
                    it = stage->entries.find(dst_table);
                    if (it == stage->entries.end()) return;
                    slice = stage->pinned_base + it->second.slice_idx * stage->max_chunks;
                    compute_span(it->second, slice, first_diff, last_diff, need_sync);
                    if (first_diff == count) return;
                }

                TableStageEntry& ent = it->second;
                for (size_t i = first_diff; i < last_diff; ++i) {
                    slice[i] = src[i];
                }
                const size_t n_copy = last_diff - first_diff;
                try {
                    if (st_raw) {
                        ck_cuda(cudaMemcpyAsync(dst_table + first_diff, slice + first_diff,
                                                n_copy * sizeof(uint8_t*), cudaMemcpyHostToDevice,
                                                to_cuda_stream(st_raw)),
                                "host-KV chunk table");
                        ent.last_upload_gen = stage->next_gen++;
                    } else {
                        ck_cuda(cudaMemcpy(dst_table + first_diff, slice + first_diff,
                                           n_copy * sizeof(uint8_t*), cudaMemcpyHostToDevice),
                                "host-KV chunk table");
                    }
                    ent.uploaded_once = true;
                } catch (...) {
                    ent.uploaded_once = false;
                    throw;
                }
                return;
            }
        }

        if (st_raw) {
            ck_cuda(cudaMemcpyAsync(dst_table, src, count * sizeof(uint8_t*), cudaMemcpyHostToDevice,
                                    to_cuda_stream(st_raw)),
                    "host-KV chunk table");
        } else {
            ck_cuda(cudaMemcpy(dst_table, src, count * sizeof(uint8_t*), cudaMemcpyHostToDevice),
                    "host-KV chunk table");
        }
    };
    ops.sync_tables = std::move(do_sync);
    ops.sync_on_grow = (stage->pinned_base == nullptr);
    return ops;
}

}  // namespace strata::poly

#endif  // !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
