// src/poly/dense_vmm_elastic.cpp - Universal CUDA VMM dynamic elastic VRAM backing and
// tiered shed planner for dense strata-poly models.
#include "dense_vmm_elastic.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#if !defined(STRATA_DENSE_VMM_HOST_ONLY) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_NO_GPU) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
#define STRATA_DENSE_VMM_CUDA 1
#include <cuda.h>
#include <cuda_runtime.h>
#else
#define STRATA_DENSE_VMM_CUDA 0
#endif

namespace strata::poly {
namespace {

constexpr size_t kPingPongSliceBytes = size_t(32) << 20;
constexpr size_t kPageStrideBytes = 4096u;
constexpr int kRestoreBackoffMs[5] = {50, 100, 200, 400, 800};

inline size_t align_up_checked(size_t v, size_t align) noexcept {
    if (align <= 1u) return v;
    const size_t rem = v % align;
    if (rem == 0u) return v;
    const size_t add = align - rem;
    if (v > std::numeric_limits<size_t>::max() - add) return 0u;
    return v + add;
}

inline size_t align_up_sat(size_t v, size_t align) noexcept {
    if (align <= 1u) return v;
    const size_t rem = v % align;
    if (rem == 0u) return v;
    const size_t add = align - rem;
    if (v > std::numeric_limits<size_t>::max() - add) return std::numeric_limits<size_t>::max();
    return v + add;
}

inline size_t sat_add_size(size_t a, size_t b) noexcept {
    if (a > std::numeric_limits<size_t>::max() - b) return std::numeric_limits<size_t>::max();
    return a + b;
}

// Pre-fault newly malloc'd backup pages in parallel across up to 4 threads (NO MADV_HUGEPAGE:
// Gate 0 measured MADV_HUGEPAGE causing a 9x THP compaction stall on fragmented Linux RAM).
// Exception-safe: if thread creation or vector growth fails, joins all already-started threads
// and serially touches any remaining buffers so std::terminate() can never be invoked.
void prefault_backup_buffers(uint8_t* const* bufs, const size_t* sizes, size_t count) noexcept {
    if (!bufs || !sizes || count == 0) return;
    auto touch_range = [&](size_t lo, size_t hi) noexcept {
        for (size_t i = lo; i < hi; ++i) {
            volatile uint8_t* p = bufs[i];
            const size_t n = sizes[i];
            if (!p || n == 0) continue;
            for (size_t off = 0; off < n; off += kPageStrideBytes) {
                p[off] = 0u;
            }
            p[n - 1u] = 0u;
        }
    };
    const size_t n_threads = std::min<size_t>(4u, count);
    if (n_threads <= 1u) {
        touch_range(0, count);
        return;
    }
    const size_t main_hi = count / n_threads;
    size_t dispatched_end = main_hi;
    std::vector<std::thread> workers;
    try {
        workers.reserve(n_threads - 1u);
        for (size_t t = 1; t < n_threads; ++t) {
            const size_t lo = (t * count) / n_threads;
            const size_t hi = ((t + 1u) * count) / n_threads;
            if (lo < hi) {
                workers.emplace_back([&, lo, hi]() noexcept { touch_range(lo, hi); });
                dispatched_end = hi;
            }
        }
    } catch (...) {
        for (std::thread& w : workers) {
            if (w.joinable()) w.join();
        }
        workers.clear();
        touch_range(0, main_hi);
        if (dispatched_end < count) {
            touch_range(dispatched_end, count);
        }
        return;
    }
    touch_range(0, main_hi);
    for (std::thread& w : workers) {
        if (w.joinable()) w.join();
    }
}

#if STRATA_DENSE_VMM_CUDA

struct PinnedPingPong {
    uint8_t* pin[2] = {nullptr, nullptr};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    size_t slice_bytes = 0;
    bool ready = false;

    explicit PinnedPingPong(size_t max_bytes) noexcept {
        if (max_bytes == 0) return;
        const size_t sb = std::min(kPingPongSliceBytes, max_bytes);
        if (cudaMallocHost(reinterpret_cast<void**>(&pin[0]), sb) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void**>(&pin[1]), sb) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            destroy();
            return;
        }
        slice_bytes = sb;
        ready = true;
    }

    ~PinnedPingPong() noexcept { destroy(); }

    PinnedPingPong(const PinnedPingPong&) = delete;
    PinnedPingPong& operator=(const PinnedPingPong&) = delete;

    void destroy() noexcept {
        for (int i = 0; i < 2; ++i) {
            if (ev[i]) {
                (void) cudaEventDestroy(ev[i]);
                ev[i] = nullptr;
            }
            if (pin[i]) {
                (void) cudaFreeHost(pin[i]);
                pin[i] = nullptr;
            }
        }
        slice_bytes = 0;
        ready = false;
    }

    // Pipeline D2H copies for multiple (host_dst, dev_src, bytes) spans across the 2 pinned bounce buffers.
    bool copy_d2h_batch(uint8_t* const* host_dsts, const uint8_t* const* dev_srcs, const size_t* lens, size_t count,
                        cudaStream_t st) noexcept {
        if (count == 0) return true;
        if (!ready) {
            if (cudaStreamSynchronize(st) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            for (size_t i = 0; i < count; ++i) {
                if (lens[i] == 0) continue;
                if (cudaMemcpy(host_dsts[i], dev_srcs[i], lens[i], cudaMemcpyDeviceToHost) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
            }
            return true;
        }

        struct Pending {
            uint8_t* dst = nullptr;
            size_t len = 0;
            bool active = false;
        } pend[2];
        bool submitted = false;
        auto fail_sync = [&]() noexcept -> bool {
            if (submitted) (void) cudaStreamSynchronize(st);
            (void) cudaGetLastError();
            return false;
        };
        int slot = 0;
        for (size_t i = 0; i < count; ++i) {
            uint8_t* const h_base = host_dsts[i];
            const uint8_t* const d_base = dev_srcs[i];
            const size_t total = lens[i];
            for (size_t off = 0; off < total; off += slice_bytes) {
                const size_t len = std::min(slice_bytes, total - off);
                if (pend[slot].active) {
                    if (cudaEventSynchronize(ev[slot]) != cudaSuccess) {
                        return fail_sync();
                    }
                    std::memcpy(pend[slot].dst, pin[slot], pend[slot].len);
                    pend[slot].active = false;
                }
                if (cudaMemcpyAsync(pin[slot], d_base + off, len, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                    return fail_sync();
                }
                submitted = true;
                if (cudaEventRecord(ev[slot], st) != cudaSuccess) {
                    return fail_sync();
                }
                pend[slot] = {h_base + off, len, true};
                slot ^= 1;
            }
        }
        for (int k = 0; k < 2; ++k) {
            const int s = (slot + k) & 1;
            if (pend[s].active) {
                if (cudaEventSynchronize(ev[s]) != cudaSuccess) {
                    return fail_sync();
                }
                std::memcpy(pend[s].dst, pin[s], pend[s].len);
                pend[s].active = false;
            }
        }
        if (cudaStreamSynchronize(st) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }

    // Pipeline H2D copy for one span and synchronize `st` before returning so caller may safely free `host_src`.
    bool copy_h2d(uint8_t* dev_dst, const uint8_t* host_src, size_t bytes, cudaStream_t st) noexcept {
        if (bytes == 0) return true;
        if (!ready) {
            if (cudaMemcpyAsync(dev_dst, host_src, bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (cudaStreamSynchronize(st) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            return true;
        }
        bool in_flight[2] = {false, false};
        bool submitted = false;
        auto fail_sync = [&]() noexcept -> bool {
            if (submitted) (void) cudaStreamSynchronize(st);
            (void) cudaGetLastError();
            return false;
        };
        int slot = 0;
        for (size_t off = 0; off < bytes; off += slice_bytes) {
            const size_t len = std::min(slice_bytes, bytes - off);
            if (in_flight[slot]) {
                if (cudaEventSynchronize(ev[slot]) != cudaSuccess) {
                    return fail_sync();
                }
                in_flight[slot] = false;
            }
            std::memcpy(pin[slot], host_src + off, len);
            if (cudaMemcpyAsync(dev_dst + off, pin[slot], len, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                return fail_sync();
            }
            submitted = true;
            if (cudaEventRecord(ev[slot], st) != cudaSuccess) {
                return fail_sync();
            }
            in_flight[slot] = true;
            slot ^= 1;
        }
        if (cudaStreamSynchronize(st) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }
};

bool cuda_get_granularity(int device, size_t* gran_out) noexcept {
    if (!gran_out) return false;
    if (cudaSetDevice(device) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    CUdevice dev = 0;
    int vmm = 0;
    if (cuDeviceGet(&dev, device) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS ||
        !vmm) {
        return false;
    }
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    size_t gran = 0;
    if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0) {
        return false;
    }
    *gran_out = gran;
    return true;
}

bool cuda_va_reserve(size_t total_bytes, size_t align, void** base_out) noexcept {
    CUdeviceptr ptr = 0;
    if (cuMemAddressReserve(&ptr, total_bytes, align, 0, 0) != CUDA_SUCCESS || ptr == 0) {
        return false;
    }
    *base_out = reinterpret_cast<void*>(static_cast<uintptr_t>(ptr));
    return true;
}

void cuda_va_free(void* base, size_t total_bytes) noexcept {
    if (!base || total_bytes == 0) return;
    (void) cuMemAddressFree(static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(base)), total_bytes);
}

int cuda_mem_create(int device, size_t size, unsigned long long* handle_out) noexcept {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    CUmemGenericAllocationHandle h = 0;
    const CUresult r = cuMemCreate(&h, size, &prop, 0);
    if (r == CUDA_SUCCESS) {
        *handle_out = static_cast<unsigned long long>(h);
        return DenseVmmOps::kMemCreateOk;
    }
    if (r == CUDA_ERROR_OUT_OF_MEMORY) return DenseVmmOps::kMemCreateOom;
    return DenseVmmOps::kMemCreateFatal;
}

bool cuda_mem_map_and_access(int device, void* ptr, size_t size, unsigned long long handle) noexcept {
    const CUdeviceptr dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(ptr));
    const CUmemGenericAllocationHandle h = static_cast<CUmemGenericAllocationHandle>(handle);
    if (cuMemMap(dptr, size, 0, h, 0) != CUDA_SUCCESS) {
        return false;
    }
    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (cuMemSetAccess(dptr, size, &access, 1) != CUDA_SUCCESS) {
        (void) cuMemUnmap(dptr, size);
        return false;
    }
    return true;
}

void cuda_mem_unmap(void* ptr, size_t size) noexcept {
    if (!ptr || size == 0) return;
    (void) cuMemUnmap(static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(ptr)), size);
}

void cuda_mem_release(unsigned long long handle) noexcept {
    if (handle == 0) return;
    (void) cuMemRelease(static_cast<CUmemGenericAllocationHandle>(handle));
}

bool cuda_zero_dev(void* dst_dev, size_t bytes, void* stream) noexcept {
    if (bytes == 0) return true;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (cudaMemsetAsync(dst_dev, 0, bytes, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

#endif  // STRATA_DENSE_VMM_CUDA

}  // namespace

DenseElasticPlan compute_dense_shed_plan(uint64_t free_b,
                                         uint64_t target_reserve_b,
                                         size_t tier1a_est,
                                         size_t tier1b_est,
                                         size_t dense_avail_b,
                                         size_t nvfp4_avail_b,
                                         size_t chunk_b) noexcept {
    DenseElasticPlan plan{};
    if (target_reserve_b <= free_b) {
        plan.tier = DenseShedTier::None;
        return plan;
    }

    const uint64_t shortfall = target_reserve_b - free_b;
    plan.shortfall_b = shortfall;

    if (static_cast<uint64_t>(tier1a_est) >= shortfall) {
        plan.tier = DenseShedTier::Tier1a;
        return plan;
    }

    const uint64_t after_1a = shortfall - static_cast<uint64_t>(tier1a_est);
    if (static_cast<uint64_t>(tier1b_est) >= after_1a) {
        plan.tier = DenseShedTier::Tier1b;
        return plan;
    }

    plan.tier = DenseShedTier::Tier2;
    const uint64_t need_tier2_u64 = after_1a - static_cast<uint64_t>(tier1b_est);
    const size_t eff_chunk = (chunk_b > 0u) ? chunk_b : DenseVmmBacking::kDefaultChunkBytes;
    const size_t need_tier2 =
        (need_tier2_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
            ? std::numeric_limits<size_t>::max()
            : static_cast<size_t>(need_tier2_u64);

    // Shortfall + 1 chunk headroom, aligned up to eff_chunk.
    const size_t with_headroom = sat_add_size(need_tier2, eff_chunk);
    const size_t aligned_target = align_up_sat(with_headroom, eff_chunk);

    plan.shed_dense_bytes = std::min(aligned_target, dense_avail_b);
    const size_t rem_after_dense =
        (aligned_target > plan.shed_dense_bytes) ? (aligned_target - plan.shed_dense_bytes) : 0u;
    if (rem_after_dense > 0u && nvfp4_avail_b > 0u) {
        const size_t nvfp4_need = align_up_sat(rem_after_dense, eff_chunk);
        plan.shed_nvfp4_bytes = std::min(nvfp4_need, nvfp4_avail_b);
    }

    auto ceil_chunks = [&](size_t bytes) noexcept -> size_t {
        if (bytes == 0u) return 0u;
        return (bytes / eff_chunk) + ((bytes % eff_chunk) != 0u ? 1u : 0u);
    };
    plan.shed_dense_chunks = ceil_chunks(plan.shed_dense_bytes);
    plan.shed_nvfp4_chunks = ceil_chunks(plan.shed_nvfp4_bytes);
    return plan;
}

DenseVmmBacking::~DenseVmmBacking() noexcept { reset(); }

DenseVmmBacking::DenseVmmBacking(DenseVmmBacking&& other) noexcept
    : ops_(other.ops_),
      device_(other.device_),
      base_(std::exchange(other.base_, nullptr)),
      reserved_bytes_(std::exchange(other.reserved_bytes_, 0u)),
      mapped_bytes_(std::exchange(other.mapped_bytes_, 0u)),
      shed_bytes_(std::exchange(other.shed_bytes_, 0u)),
      gran_bytes_(std::exchange(other.gran_bytes_, 0u)),
      active_(std::exchange(other.active_, false)),
      reconstruct_from_host_(std::exchange(other.reconstruct_from_host_, false)),
      chunks_(std::move(other.chunks_)) {
    other.chunks_.clear();
}

DenseVmmBacking& DenseVmmBacking::operator=(DenseVmmBacking&& other) noexcept {
    if (this == &other) return *this;
    reset();
    ops_ = other.ops_;
    device_ = other.device_;
    base_ = std::exchange(other.base_, nullptr);
    reserved_bytes_ = std::exchange(other.reserved_bytes_, 0u);
    mapped_bytes_ = std::exchange(other.mapped_bytes_, 0u);
    shed_bytes_ = std::exchange(other.shed_bytes_, 0u);
    gran_bytes_ = std::exchange(other.gran_bytes_, 0u);
    active_ = std::exchange(other.active_, false);
    reconstruct_from_host_ = std::exchange(other.reconstruct_from_host_, false);
    chunks_ = std::move(other.chunks_);
    other.chunks_.clear();
    return *this;
}

void* DenseVmmBacking::alloc_host_buf(size_t bytes) const noexcept {
    if (ops_ && ops_->host_malloc) return ops_->host_malloc(bytes, ops_->ctx);
    return std::malloc(bytes);
}

void DenseVmmBacking::free_host_buf(void* ptr) const noexcept {
    if (!ptr) return;
    if (ops_ && ops_->host_free) {
        ops_->host_free(ptr, ops_->ctx);
        return;
    }
    std::free(ptr);
}

void DenseVmmBacking::sleep_backoff_ms(int ms) const noexcept {
    if (ms <= 0) return;
    if (ops_ && ops_->sleep_ms) {
        ops_->sleep_ms(ms, ops_->ctx);
        return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

void DenseVmmBacking::unmap_and_release_chunk(Chunk& c) noexcept {
    if (!base_ || c.size == 0) return;
    uint8_t* const ptr = static_cast<uint8_t*>(base_) + c.off;
    if (ops_) {
        if (c.mapped && ops_->mem_unmap) ops_->mem_unmap(ptr, c.size, ops_->ctx);
        if (c.handle != 0 && ops_->mem_release) ops_->mem_release(c.handle, ops_->ctx);
    } else {
#if STRATA_DENSE_VMM_CUDA
        (void) cudaSetDevice(device_);
        if (c.mapped) cuda_mem_unmap(ptr, c.size);
        if (c.handle != 0) cuda_mem_release(c.handle);
#endif
    }
    c.handle = 0;
    c.mapped = false;
}

size_t DenseVmmBacking::backup_count_for_test() const noexcept {
    size_t n = 0;
    for (const Chunk& c : chunks_) {
        if (c.backup != nullptr) ++n;
    }
    return n;
}

bool DenseVmmBacking::reserve_and_map(int device,
                                      size_t total_bytes,
                                      bool reconstruct_from_host,
                                      size_t chunk_bytes) noexcept {
    reset();
    if (total_bytes == 0) return false;

    size_t gran = 0;
    if (ops_) {
        if (!ops_->get_granularity || !ops_->va_reserve || !ops_->va_free ||
            !ops_->mem_create || !ops_->mem_map_and_access || !ops_->mem_unmap || !ops_->mem_release) {
            return false;
        }
        if (!ops_->get_granularity(device, &gran, ops_->ctx) || gran == 0) return false;
    } else {
#if STRATA_DENSE_VMM_CUDA
        if (!cuda_get_granularity(device, &gran) || gran == 0) return false;
#else
        (void) device;
        (void) reconstruct_from_host;
        (void) chunk_bytes;
        return false;
#endif
    }

    const size_t eff_chunk = align_up_checked(std::max(chunk_bytes, gran), gran);
    const size_t reserved = align_up_checked(total_bytes, gran);
    if (eff_chunk == 0 || reserved == 0) return false;

    void* base = nullptr;
    if (ops_) {
        if (!ops_->va_reserve(reserved, gran, &base, ops_->ctx) || !base) return false;
    } else {
#if STRATA_DENSE_VMM_CUDA
        if (!cuda_va_reserve(reserved, gran, &base) || !base) return false;
#else
        return false;
#endif
    }

    device_ = device;
    base_ = base;
    reserved_bytes_ = reserved;
    gran_bytes_ = gran;
    reconstruct_from_host_ = reconstruct_from_host;

    try {
        const size_t n_chunks = (reserved + eff_chunk - 1u) / eff_chunk;
        chunks_.reserve(n_chunks);
        for (size_t off = 0; off < reserved; ) {
            const size_t sz = std::min(eff_chunk, reserved - off);
            Chunk c{};
            c.off = off;
            c.size = sz;
            unsigned long long h = 0;
            int rc = DenseVmmOps::kMemCreateFatal;
            if (ops_) {
                rc = ops_->mem_create(device_, sz, &h, ops_->ctx);
            } else {
#if STRATA_DENSE_VMM_CUDA
                rc = cuda_mem_create(device_, sz, &h);
#endif
            }
            if (rc != DenseVmmOps::kMemCreateOk || h == 0) {
                reset();
                return false;
            }
            uint8_t* const ptr = static_cast<uint8_t*>(base_) + off;
            bool mapped_ok = false;
            if (ops_) {
                mapped_ok = ops_->mem_map_and_access(device_, ptr, sz, h, ops_->ctx);
            } else {
#if STRATA_DENSE_VMM_CUDA
                mapped_ok = cuda_mem_map_and_access(device_, ptr, sz, h);
#endif
            }
            if (!mapped_ok) {
                if (ops_) {
                    ops_->mem_release(h, ops_->ctx);
                } else {
#if STRATA_DENSE_VMM_CUDA
                    cuda_mem_release(h);
#endif
                }
                reset();
                return false;
            }
            c.handle = h;
            c.mapped = true;
            chunks_.push_back(c);
            mapped_bytes_ += sz;
            off += sz;
        }
    } catch (...) {
        reset();
        return false;
    }

    shed_bytes_ = 0;
    active_ = true;
    return true;
}

size_t DenseVmmBacking::shed_tail_bytes(size_t target_bytes,
                                        void* stream,
                                        const std::function<void()>& before_unmap_cb) {
    if (!active_ || target_bytes == 0 || mapped_bytes_ == 0) return 0;

    std::vector<size_t> selected;
    size_t selected_bytes = 0;
    for (size_t i = chunks_.size(); i > 0; --i) {
        const size_t idx = i - 1u;
        if (!chunks_[idx].mapped) continue;
        selected.push_back(idx);
        selected_bytes += chunks_[idx].size;
        if (selected_bytes >= target_bytes) break;
    }
    if (selected.empty()) return 0;

    std::vector<uint8_t*> new_bufs;
    std::vector<const uint8_t*> dev_srcs;
    std::vector<size_t> lens;
    auto free_new_bufs = [&]() noexcept {
        for (uint8_t* p : new_bufs) free_host_buf(p);
        new_bufs.clear();
    };

    if (!reconstruct_from_host_) {
        new_bufs.reserve(selected.size());
        dev_srcs.reserve(selected.size());
        lens.reserve(selected.size());

        // Phase 1: Atomic host allocation BEFORE touching GPU state (0 chunks unmapped on failure).
        for (size_t idx : selected) {
            const size_t sz = chunks_[idx].size;
            uint8_t* p = static_cast<uint8_t*>(alloc_host_buf(sz));
            if (!p) {
                free_new_bufs();
                throw std::bad_alloc();
            }
            new_bufs.push_back(p);
            dev_srcs.push_back(static_cast<const uint8_t*>(base_) + chunks_[idx].off);
            lens.push_back(sz);
        }

        // Phase 2: Parallel page pre-fault (stride=4096, <= 4 threads, NO MADV_HUGEPAGE).
        prefault_backup_buffers(new_bufs.data(), lens.data(), new_bufs.size());

        // Phase 3: D2H copy into backup buffers (32 MiB double-buffered pinned ping-pong on CUDA).
        bool copy_ok = false;
        if (ops_) {
            copy_ok = true;
            if (!ops_->copy_d2h) {
                copy_ok = false;
            } else {
                for (size_t k = 0; k < selected.size(); ++k) {
                    if (!ops_->copy_d2h(new_bufs[k], dev_srcs[k], lens[k], stream, ops_->ctx)) {
                        copy_ok = false;
                        break;
                    }
                }
            }
        } else {
#if STRATA_DENSE_VMM_CUDA
            if (cudaSetDevice(device_) == cudaSuccess) {
                size_t max_len = 0;
                for (size_t n : lens) max_len = std::max(max_len, n);
                PinnedPingPong pp(max_len);
                copy_ok = pp.copy_d2h_batch(
                    new_bufs.data(), dev_srcs.data(), lens.data(), new_bufs.size(), static_cast<cudaStream_t>(stream));
            } else {
                (void) cudaGetLastError();
                copy_ok = false;
            }
#else
            copy_ok = false;
#endif
        }
        if (!copy_ok) {
            free_new_bufs();
            throw std::runtime_error("dense_vmm_elastic: D2H backup failed during VRAM shed");
        }
    }

    // Phase 4: Invoke before_unmap_cb ONCE strictly before the first cuMemUnmap.
    if (before_unmap_cb) {
        try {
            before_unmap_cb();
        } catch (...) {
            free_new_bufs();
            throw;
        }
    }

    // Phase 5: Commit backups and unmap + release physical VRAM handles immediately to OS.
    size_t newly_shed = 0;
    for (size_t k = 0; k < selected.size(); ++k) {
        Chunk& c = chunks_[selected[k]];
        if (!reconstruct_from_host_) {
            if (c.backup) free_host_buf(c.backup);
            c.backup = new_bufs[k];
            new_bufs[k] = nullptr;
        }
        unmap_and_release_chunk(c);
        mapped_bytes_ -= c.size;
        shed_bytes_ += c.size;
        newly_shed += c.size;
    }
    return newly_shed;
}

bool DenseVmmBacking::restore_all(void* stream,
                                  const uint8_t* host_src,
                                  size_t host_src_bytes,
                                  std::string* err_out) noexcept {
    if (!active_ || shed_bytes_ == 0) return true;

    if (reconstruct_from_host_ && host_src_bytes > 0 && !host_src) {
        if (err_out) *err_out = "missing host source buffer for reconstruct_from_host restore";
        return false;
    }

#if STRATA_DENSE_VMM_CUDA
    if (!ops_) {
        if (cudaSetDevice(device_) != cudaSuccess) {
            (void) cudaGetLastError();
            if (err_out) *err_out = "cudaSetDevice failed during dense VMM restore";
            return false;
        }
    }
#endif

    size_t max_chunk = 0;
    for (const Chunk& c : chunks_) {
        if (!c.mapped) max_chunk = std::max(max_chunk, c.size);
    }

    bool freed_any_backup = false;
    struct TrimGuard {
        bool& freed_any;
        bool is_real_cuda;
        ~TrimGuard() noexcept {
#if defined(__GLIBC__)
            if (freed_any && is_real_cuda) {
                (void) malloc_trim(0);
            }
#else
            (void) freed_any;
            (void) is_real_cuda;
#endif
        }
    } trim_guard{freed_any_backup, ops_ == nullptr};

#if STRATA_DENSE_VMM_CUDA
    std::unique_ptr<PinnedPingPong> pp;
    if (!ops_ && max_chunk > 0) {
        try {
            pp = std::make_unique<PinnedPingPong>(max_chunk);
        } catch (...) {
            pp.reset();
        }
    }
#else
    (void) max_chunk;
#endif

    for (Chunk& c : chunks_) {
        if (c.mapped) continue;

        if (!reconstruct_from_host_ && !c.backup) {
            if (err_out) *err_out = "missing host backup for shed dense VMM chunk";
            return false;
        }

        // Retry cuMemCreate up to 5 times on OOM (50, 100, 200, 400, 800 ms).
        unsigned long long h = 0;
        int rc = DenseVmmOps::kMemCreateFatal;
        for (int attempt = 0; attempt <= 5; ++attempt) {
            if (ops_) {
                rc = ops_->mem_create(device_, c.size, &h, ops_->ctx);
            } else {
#if STRATA_DENSE_VMM_CUDA
                rc = cuda_mem_create(device_, c.size, &h);
#endif
            }
            if (rc == DenseVmmOps::kMemCreateOk && h != 0) break;
            if (rc == DenseVmmOps::kMemCreateOom && attempt < 5) {
                sleep_backoff_ms(kRestoreBackoffMs[attempt]);
                continue;
            }
            break;
        }
        if (rc != DenseVmmOps::kMemCreateOk || h == 0) {
            if (err_out) {
                *err_out = (rc == DenseVmmOps::kMemCreateOom)
                               ? "out of memory while allocating physical VRAM chunk (exhausted 5 retries)"
                               : "VMM handle creation failed during dense restore";
            }
            return false;
        }

        uint8_t* const dev_ptr = static_cast<uint8_t*>(base_) + c.off;
        bool map_ok = false;
        if (ops_) {
            map_ok = ops_->mem_map_and_access(device_, dev_ptr, c.size, h, ops_->ctx);
        } else {
#if STRATA_DENSE_VMM_CUDA
            map_ok = cuda_mem_map_and_access(device_, dev_ptr, c.size, h);
#endif
        }
        if (!map_ok) {
            if (ops_) {
                ops_->mem_release(h, ops_->ctx);
            } else {
#if STRATA_DENSE_VMM_CUDA
                cuda_mem_release(h);
#endif
            }
            if (err_out) *err_out = "cuMemMap/cuMemSetAccess failed during dense restore";
            return false;
        }

        // Restore chunk payload BEFORE marking mapped=true so a failed H2D never exposes zeroed garbage.
        bool h2d_ok = false;
        const uint8_t* src_ptr = nullptr;
        size_t copy_len = 0;
        if (!reconstruct_from_host_) {
            src_ptr = c.backup;
            copy_len = c.size;
        } else {
            if (c.off < host_src_bytes) {
                src_ptr = host_src + c.off;
                copy_len = std::min(c.size, host_src_bytes - c.off);
            } else {
                copy_len = 0;
            }
        }

        if (ops_) {
            h2d_ok = true;
            if (copy_len > 0) {
                h2d_ok = ops_->copy_h2d && ops_->copy_h2d(dev_ptr, src_ptr, copy_len, stream, ops_->ctx);
            }
            if (h2d_ok && copy_len < c.size) {
                h2d_ok = ops_->zero_dev && ops_->zero_dev(dev_ptr + copy_len, c.size - copy_len, stream, ops_->ctx);
            }
        } else {
#if STRATA_DENSE_VMM_CUDA
            const cudaStream_t st = static_cast<cudaStream_t>(stream);
            h2d_ok = true;
            if (copy_len > 0) {
                if (pp) {
                    h2d_ok = pp->copy_h2d(dev_ptr, src_ptr, copy_len, st);
                } else {
                    h2d_ok = (cudaMemcpyAsync(dev_ptr, src_ptr, copy_len, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                              cudaStreamSynchronize(st) == cudaSuccess);
                    if (!h2d_ok) (void) cudaGetLastError();
                }
            }
            if (h2d_ok && copy_len < c.size) {
                h2d_ok = cuda_zero_dev(dev_ptr + copy_len, c.size - copy_len, stream);
            }
#endif
        }

        if (!h2d_ok) {
            if (ops_) {
                if (ops_->mem_unmap) ops_->mem_unmap(dev_ptr, c.size, ops_->ctx);
                if (ops_->mem_release) ops_->mem_release(h, ops_->ctx);
            } else {
#if STRATA_DENSE_VMM_CUDA
                cuda_mem_unmap(dev_ptr, c.size);
                cuda_mem_release(h);
#endif
            }
            if (err_out) *err_out = "H2D data restore failed for dense VMM chunk";
            return false;
        }

        c.handle = h;
        c.mapped = true;
        mapped_bytes_ += c.size;
        shed_bytes_ -= c.size;

        if (c.backup) {
            free_host_buf(c.backup);
            c.backup = nullptr;
            freed_any_backup = true;
        }
    }

    return shed_bytes_ == 0;
}

void DenseVmmBacking::reset() noexcept {
    for (Chunk& c : chunks_) {
        if (c.backup) {
            free_host_buf(c.backup);
            c.backup = nullptr;
        }
        if (c.mapped || c.handle != 0) {
            unmap_and_release_chunk(c);
        }
    }
    chunks_.clear();
    if (base_ && reserved_bytes_ > 0) {
        if (ops_) {
            if (ops_->va_free) ops_->va_free(base_, reserved_bytes_, ops_->ctx);
        } else {
#if STRATA_DENSE_VMM_CUDA
            (void) cudaSetDevice(device_);
            cuda_va_free(base_, reserved_bytes_);
#endif
        }
    }
    base_ = nullptr;
    reserved_bytes_ = 0;
    mapped_bytes_ = 0;
    shed_bytes_ = 0;
    gran_bytes_ = 0;
    active_ = false;
    reconstruct_from_host_ = false;
}

}  // namespace strata::poly
