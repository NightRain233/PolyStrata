// src/poly/hk_slab_pool.hpp - Thread-safe pinned host-KV slab sub-allocator with OOM halving,
// 256-byte stride alignment, O(log S) free lookup, bounded warm-empty slab retention, and
// optional lazy non-blocking background slab prefetcher.
// Pure C++17 header with zero CUDA/HIP/Metal/SYCL or heavy STL headers (<chrono>/<filesystem>/<iostream>).
#pragma once

#include "hk_chunked_mirror.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace strata::poly {

/// Sub-allocates fixed-size mapped pinned chunks from larger slabs (default 32 chunks/slab) to reduce
/// `cudaHostAlloc` / `hipHostMalloc` syscall churn by ~32x under multi-sequence host-KV workloads.
/// On raw allocation OOM, progressively halves the slab chunk count down to 1 before returning null.
/// When `async_prefetch == true`, lazily spawns a single background thread after the first qualifying
/// `alloc_chunk(chunk_bytes >= 65536)` to pre-pin up to `min(2, max_warm_empty_slabs)` warm empty slabs
/// outside the mutex, eliminating cold page-pinning stalls during multi-sequence prefill.
class HkSlabPool {
public:
    static constexpr size_t kAlign = 256;
    static constexpr size_t kPrefetchMinChunkBytes = 65536;

    using RawAllocFn = std::function<HkChunkHandle(size_t bytes)>;
    using RawFreeFn = std::function<void(HkChunkHandle)>;

    HkSlabPool(RawAllocFn raw_alloc, RawFreeFn raw_free,
               size_t chunks_per_slab = 32, size_t max_warm_empty_slabs = 4,
               bool async_prefetch = false)
        : raw_alloc_(std::move(raw_alloc)),
          raw_free_(std::move(raw_free)),
          chunks_per_slab_(chunks_per_slab > 0 ? chunks_per_slab : 1),
          max_warm_empty_slabs_(max_warm_empty_slabs),
          async_prefetch_(async_prefetch) {}

    ~HkSlabPool() { clear(); }

    HkSlabPool(const HkSlabPool&) = delete;
    HkSlabPool& operator=(const HkSlabPool&) = delete;

    static constexpr size_t align_up(size_t bytes) noexcept {
        if (bytes == 0) return kAlign;
        constexpr size_t kMax = std::numeric_limits<size_t>::max();
        if (bytes > kMax - (kAlign - 1)) return 0;
        return (bytes + (kAlign - 1)) & ~(kAlign - 1);
    }

    HkChunkHandle alloc_chunk(size_t chunk_bytes) {
        if (!raw_alloc_ || !raw_free_) return {nullptr, nullptr};
        const size_t stride = align_up(chunk_bytes);
        if (stride == 0) return {nullptr, nullptr};
        const bool can_prefetch = async_prefetch_ && chunk_bytes >= kPrefetchMinChunkBytes && target_warm() > 0;

        {
            std::lock_guard<std::mutex> lk(mu_);
            SizeBucket& bucket = buckets_[stride];
            if (!bucket.avail.empty()) {
                Slab* s = bucket.avail.back();
                const uint32_t idx = s->free_slots.back();
                s->free_slots.pop_back();
                s->allocated[idx] = 1u;
                ++s->in_use;
                ++live_chunks_;
                const size_t rem_slots = s->free_slots.size();
                if (rem_slots == 0) {
                    bucket.avail.pop_back();
                    s->in_avail = false;
                }
                const size_t half = chunks_per_slab_ / 2;
                if (can_prefetch && !bucket.prefetch_failed &&
                    (rem_slots < half || rem_slots == 0) &&
                    bucket.warm_empty.size() < target_warm()) {
                    request_prefetch_locked(bucket);
                }
                const size_t off = static_cast<size_t>(idx) * stride;
                return {s->base.host + off, s->base.dev + off};
            }
            if (!bucket.warm_empty.empty()) {
                Slab* s = bucket.warm_empty.back();
                bucket.warm_empty.pop_back();
                s->in_warm = false;
                const uint32_t idx = s->free_slots.back();
                s->free_slots.pop_back();
                s->allocated[idx] = 1u;
                ++s->in_use;
                ++live_chunks_;
                if (!s->free_slots.empty()) {
                    bucket.avail.push_back(s);
                    s->in_avail = true;
                }
                if (can_prefetch && !bucket.prefetch_failed && bucket.warm_empty.size() < target_warm()) {
                    request_prefetch_locked(bucket);
                }
                const size_t off = static_cast<size_t>(idx) * stride;
                return {s->base.host + off, s->base.dev + off};
            }
        }

        // Allocate a fresh slab outside the mutex, progressively halving on OOM down to 1 chunk.
        size_t alloc_n = 0;
        HkChunkHandle base = alloc_slab_raw(stride, alloc_n);
        if (!base.host || !base.dev) return {nullptr, nullptr};

        auto slab = make_slab(base, stride, alloc_n, /*take_first=*/true);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (slabs_by_host_.find(base.host) != slabs_by_host_.end()) {
                // Defensive guard against duplicate host pointer from a misbehaving allocator.
                base = slab->base;
                slab.reset();
            } else {
                Slab* raw_ptr = slab.get();
                slabs_by_host_.emplace(base.host, std::move(slab));
                ++raw_alloc_count_;
                ++live_chunks_;
                SizeBucket& bucket = buckets_[stride];
                if (!raw_ptr->free_slots.empty()) {
                    bucket.avail.push_back(raw_ptr);
                    raw_ptr->in_avail = true;
                }
                if (can_prefetch && !bucket.prefetch_failed && bucket.warm_empty.size() < target_warm()) {
                    request_prefetch_locked(bucket);
                }
                return base;
            }
        }
        raw_free_(base);
        return {nullptr, nullptr};
    }

    void free_chunk(HkChunkHandle h) {
        if (!h.host) return;
        HkChunkHandle to_free{nullptr, nullptr};
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = slabs_by_host_.upper_bound(h.host);
            if (it == slabs_by_host_.begin()) return;
            --it;
            Slab* s = it->second.get();
            const uintptr_t ptr_u = reinterpret_cast<uintptr_t>(h.host);
            const uintptr_t base_u = reinterpret_cast<uintptr_t>(s->base.host);
            const size_t slab_bytes = s->total_chunks * s->stride;
            if (ptr_u < base_u) return;
            const size_t off = static_cast<size_t>(ptr_u - base_u);
            if (off >= slab_bytes || (off % s->stride) != 0) return;
            if (h.dev != nullptr &&
                reinterpret_cast<uintptr_t>(h.dev) != reinterpret_cast<uintptr_t>(s->base.dev) + off) {
                return;
            }
            const uint32_t idx = static_cast<uint32_t>(off / s->stride);
            if (!s->allocated[idx]) return;

            s->allocated[idx] = 0u;
            s->free_slots.push_back(idx);
            --s->in_use;
            --live_chunks_;

            SizeBucket& bucket = buckets_[s->stride];
            if (s->in_use == 0) {
                if (s->in_avail) {
                    auto ait = std::find(bucket.avail.begin(), bucket.avail.end(), s);
                    if (ait != bucket.avail.end()) bucket.avail.erase(ait);
                    s->in_avail = false;
                }
                if (bucket.warm_empty.size() < max_warm_empty_slabs_) {
                    bucket.warm_empty.push_back(s);
                    s->in_warm = true;
                } else {
                    to_free = s->base;
                    slabs_by_host_.erase(it);
                    ++raw_free_count_;
                }
            } else if (!s->in_avail) {
                bucket.avail.push_back(s);
                s->in_avail = true;
            }
        }
        if ((to_free.host || to_free.dev) && raw_free_) raw_free_(to_free);
    }

    void clear() noexcept {
        // Strictly stop and join background prefetch thread BEFORE calling raw_free_ on any slab.
        stop_prefetch_thread();

        std::vector<HkChunkHandle> to_free;
        {
            std::lock_guard<std::mutex> lk(mu_);
            to_free.reserve(slabs_by_host_.size());
            for (const auto& kv : slabs_by_host_) {
                to_free.push_back(kv.second->base);
            }
            raw_free_count_ += to_free.size();
            slabs_by_host_.clear();
            buckets_.clear();
            live_chunks_ = 0;
            stopping_ = false;
        }
        if (raw_free_) {
            for (HkChunkHandle h : to_free) {
                try {
                    if (h.host || h.dev) raw_free_(h);
                } catch (...) {
                }
            }
        }
    }

    size_t raw_alloc_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return raw_alloc_count_;
    }

    size_t raw_free_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return raw_free_count_;
    }

    size_t prefetch_alloc_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return prefetch_alloc_count_;
    }

    bool prefetch_thread_started() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return worker_started_;
    }

    bool prefetch_failed_for(size_t chunk_bytes) const noexcept {
        const size_t stride = align_up(chunk_bytes);
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = buckets_.find(stride);
        return it != buckets_.end() && it->second.prefetch_failed;
    }

    void wait_prefetch_idle_for_test() const {
        std::unique_lock<std::mutex> lk(mu_);
        idle_cv_.wait(lk, [&]() {
            return !worker_started_ || stopping_ || (prefetch_inflight_ == 0 && find_prefetch_stride_locked() == 0);
        });
    }

    size_t live_slabs() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return slabs_by_host_.size();
    }

    size_t warm_empty_slabs(size_t chunk_bytes) const noexcept {
        const size_t stride = align_up(chunk_bytes);
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = buckets_.find(stride);
        return it == buckets_.end() ? 0 : it->second.warm_empty.size();
    }

    size_t live_chunks() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return live_chunks_;
    }

private:
    struct Slab {
        HkChunkHandle base{};
        size_t stride = 0;
        size_t total_chunks = 0;
        size_t in_use = 0;
        bool in_avail = false;
        bool in_warm = false;
        std::vector<uint32_t> free_slots;
        std::vector<uint8_t> allocated;
    };

    struct SizeBucket {
        std::vector<Slab*> avail;
        std::vector<Slab*> warm_empty;
        bool prefetch_requested = false;
        bool prefetch_failed = false;
    };

    size_t target_warm() const noexcept {
        return std::min<size_t>(size_t(2), max_warm_empty_slabs_);
    }

    static std::unique_ptr<Slab> make_slab(HkChunkHandle base, size_t stride, size_t alloc_n, bool take_first) {
        auto slab = std::make_unique<Slab>();
        slab->base = base;
        slab->stride = stride;
        slab->total_chunks = alloc_n;
        slab->in_use = take_first ? 1 : 0;
        slab->allocated.assign(alloc_n, 0u);
        if (take_first) slab->allocated[0] = 1u;
        const size_t first_free = take_first ? 1 : 0;
        slab->free_slots.reserve(alloc_n > first_free ? (alloc_n - first_free) : 0);
        for (size_t i = alloc_n; i > first_free; --i) {
            slab->free_slots.push_back(static_cast<uint32_t>(i - 1));
        }
        return slab;
    }

    HkChunkHandle alloc_slab_raw(size_t stride, size_t& alloc_n_out) noexcept {
        constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
        size_t alloc_n = chunks_per_slab_;
        while (alloc_n > 1 && stride > kMaxSz / alloc_n) alloc_n /= 2;
        if (stride > kMaxSz / alloc_n) {
            alloc_n_out = 0;
            return {nullptr, nullptr};
        }

        HkChunkHandle base{nullptr, nullptr};
        for (;;) {
            if (stride <= kMaxSz / alloc_n) {
                try {
                    base = raw_alloc_(alloc_n * stride);
                } catch (...) {
                    base = {nullptr, nullptr};
                }
                if (base.host && base.dev) break;
                if (base.host || base.dev) {
                    try {
                        raw_free_(base);
                    } catch (...) {
                    }
                    base = {nullptr, nullptr};
                }
            }
            if (alloc_n <= 1) break;
            alloc_n /= 2;
        }
        alloc_n_out = (base.host && base.dev) ? alloc_n : 0;
        return base;
    }

    size_t find_prefetch_stride_locked() const noexcept {
        const size_t tw = target_warm();
        if (tw == 0) return 0;
        for (const auto& kv : buckets_) {
            const SizeBucket& b = kv.second;
            if (b.prefetch_requested && !b.prefetch_failed && b.warm_empty.size() < tw) {
                return kv.first;
            }
        }
        return 0;
    }

    void request_prefetch_locked(SizeBucket& bucket) noexcept {
        if (stopping_) return;
        bucket.prefetch_requested = true;
        if (!worker_started_) {
            try {
                prefetch_thread_ = std::thread(&HkSlabPool::prefetch_loop, this);
                worker_started_ = true;
            } catch (...) {
                bucket.prefetch_failed = true;
                return;
            }
        }
        cv_.notify_one();
    }

    void stop_prefetch_thread() noexcept {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopping_ = true;
            cv_.notify_all();
            if (worker_started_ && prefetch_thread_.joinable()) {
                to_join = std::move(prefetch_thread_);
                worker_started_ = false;
            }
        }
        if (to_join.joinable()) {
            try {
                to_join.join();
            } catch (...) {
            }
        }
        idle_cv_.notify_all();
    }

    void prefetch_loop() {
        for (;;) {
            size_t stride = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stopping_ || find_prefetch_stride_locked() != 0; });
                if (stopping_) {
                    idle_cv_.notify_all();
                    return;
                }
                stride = find_prefetch_stride_locked();
                if (stride == 0) continue;
                ++prefetch_inflight_;
            }

            // Strictly outside mu_: allocate a fresh slab with progressive OOM halving.
            size_t alloc_n = 0;
            HkChunkHandle base = alloc_slab_raw(stride, alloc_n);

            HkChunkHandle to_free{nullptr, nullptr};
            bool now_idle = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                --prefetch_inflight_;
                if (stopping_) {
                    to_free = base;
                } else if (!base.host || !base.dev) {
                    auto bit = buckets_.find(stride);
                    if (bit != buckets_.end()) bit->second.prefetch_failed = true;
                } else if (slabs_by_host_.find(base.host) != slabs_by_host_.end()) {
                    to_free = base;
                } else {
                    SizeBucket& bucket = buckets_[stride];
                    if (bucket.warm_empty.size() < max_warm_empty_slabs_) {
                        try {
                            auto slab = make_slab(base, stride, alloc_n, /*take_first=*/false);
                            Slab* raw_ptr = slab.get();
                            bucket.warm_empty.reserve(bucket.warm_empty.size() + 1);
                            slabs_by_host_.emplace(base.host, std::move(slab));
                            ++raw_alloc_count_;
                            ++prefetch_alloc_count_;
                            bucket.warm_empty.push_back(raw_ptr);
                            raw_ptr->in_warm = true;
                        } catch (...) {
                            to_free = base;
                            bucket.prefetch_failed = true;
                        }
                    } else {
                        to_free = base;
                    }
                }
                now_idle = stopping_ || (prefetch_inflight_ == 0 && find_prefetch_stride_locked() == 0);
            }
            if ((to_free.host || to_free.dev) && raw_free_) {
                try {
                    raw_free_(to_free);
                } catch (...) {
                }
            }
            if (now_idle) idle_cv_.notify_all();
        }
    }

    RawAllocFn raw_alloc_;
    RawFreeFn raw_free_;
    size_t chunks_per_slab_ = 32;
    size_t max_warm_empty_slabs_ = 4;
    bool async_prefetch_ = false;

    mutable std::mutex mu_;
    mutable std::condition_variable cv_;
    mutable std::condition_variable idle_cv_;
    std::thread prefetch_thread_;
    bool worker_started_ = false;
    bool stopping_ = false;
    size_t prefetch_inflight_ = 0;

    std::map<uint8_t*, std::unique_ptr<Slab>> slabs_by_host_;
    std::unordered_map<size_t, SizeBucket> buckets_;
    size_t raw_alloc_count_ = 0;
    size_t raw_free_count_ = 0;
    size_t prefetch_alloc_count_ = 0;
    size_t live_chunks_ = 0;
};

}  // namespace strata::poly
