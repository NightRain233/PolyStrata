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
               bool async_prefetch = false, size_t init_prewarm_slabs = 0,
               size_t max_prewarm_bytes = std::numeric_limits<size_t>::max(),
               size_t prefetch_trigger_slots = std::numeric_limits<size_t>::max(),
               std::function<bool()> regslab_active_fn = {},
               size_t baseline_chunks_per_slab = 0)
        : raw_alloc_(std::move(raw_alloc)),
          raw_free_(std::move(raw_free)),
          chunks_per_slab_(chunks_per_slab > 0 ? chunks_per_slab : 1),
          baseline_chunks_per_slab_(baseline_chunks_per_slab > 0 ? baseline_chunks_per_slab
                                                                 : (chunks_per_slab > 0 ? chunks_per_slab : 1)),
          max_warm_empty_slabs_(max_warm_empty_slabs),
          async_prefetch_(async_prefetch),
          init_prewarm_slabs_(init_prewarm_slabs),
          max_prewarm_bytes_(max_prewarm_bytes),
          prefetch_trigger_slots_(prefetch_trigger_slots),
          regslab_active_fn_(std::move(regslab_active_fn)) {}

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

        const bool reg_active = is_regslab_active();
        const size_t eff_target_warm = effective_target_warm(reg_active);
        const size_t eff_chunks_per_slab = active_chunks_per_slab(reg_active);
        const bool can_prefetch = reg_active && async_prefetch_ && chunk_bytes >= kPrefetchMinChunkBytes &&
                                  eff_target_warm > 0;

        std::vector<HkChunkHandle> drained_warm;
        HkChunkHandle fast_result{nullptr, nullptr};
        bool got_fast = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!reg_active) {
                drain_all_warm_empty_locked(drained_warm);
            }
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
                const bool low_slots = use_low_water_prefetch()
                                           ? (rem_slots <= prefetch_trigger_slots_)
                                           : (rem_slots < half || rem_slots == 0);
                if (can_prefetch && !bucket.prefetch_failed && low_slots &&
                    (bucket.warm_empty.size() + bucket.inflight) < eff_target_warm) {
                    request_prefetch_locked(bucket);
                }
                const size_t off = static_cast<size_t>(idx) * stride;
                fast_result = {s->base.host + off, s->base.dev + off};
                got_fast = true;
            } else if (!bucket.warm_empty.empty()) {
                Slab* s = bucket.warm_empty.back();
                bucket.warm_empty.pop_back();
                s->in_warm = false;
                const uint32_t idx = s->free_slots.back();
                s->free_slots.pop_back();
                s->allocated[idx] = 1u;
                ++s->in_use;
                ++live_chunks_;
                const size_t rem_slots = s->free_slots.size();
                if (rem_slots > 0) {
                    bucket.avail.push_back(s);
                    s->in_avail = true;
                }
                const bool trigger_on_pop = !use_low_water_prefetch() || (rem_slots <= prefetch_trigger_slots_);
                if (can_prefetch && !bucket.prefetch_failed && trigger_on_pop &&
                    (bucket.warm_empty.size() + bucket.inflight) < eff_target_warm) {
                    request_prefetch_locked(bucket);
                }
                const size_t off = static_cast<size_t>(idx) * stride;
                fast_result = {s->base.host + off, s->base.dev + off};
                got_fast = true;
            }
        }
        free_handles_unlocked(drained_warm);
        if (got_fast) return fast_result;

        // Allocate a fresh slab outside the mutex, progressively halving on OOM down to 1 chunk.
        size_t alloc_n = 0;
        HkChunkHandle base = alloc_slab_raw(stride, eff_chunks_per_slab, alloc_n);
        if (!base.host || !base.dev) return {nullptr, nullptr};

        auto slab = make_slab(base, stride, alloc_n, /*take_first=*/true);
        bool do_prewarm = false;
        size_t prewarm_extra = 0;
        bool duplicate_host = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (slabs_by_host_.find(base.host) != slabs_by_host_.end()) {
                // Defensive guard against duplicate host pointer from a misbehaving allocator.
                base = slab->base;
                slab.reset();
                duplicate_host = true;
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
                if (reg_active && init_prewarm_slabs_ > 1 && chunk_bytes >= kPrefetchMinChunkBytes &&
                    alloc_n == chunks_per_slab_ && !bucket.prewarm_done && !stopping_) {
                    bucket.prewarm_done = true;
                    const size_t slab0_bytes = alloc_n * stride;
                    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
                    prewarm_bytes_used_ = (prewarm_bytes_used_ <= kMaxSz - slab0_bytes)
                                              ? (prewarm_bytes_used_ + slab0_bytes)
                                              : kMaxSz;
                    const size_t cap = std::min(init_prewarm_slabs_ - 1, max_warm_empty_slabs_);
                    if (cap > bucket.warm_empty.size() && prewarm_bytes_used_ < max_prewarm_bytes_) {
                        prewarm_extra = cap - bucket.warm_empty.size();
                        do_prewarm = (prewarm_extra > 0);
                    }
                }
                const bool trigger_on_fresh =
                    !use_low_water_prefetch() || (raw_ptr->free_slots.size() <= prefetch_trigger_slots_);
                if (!do_prewarm && can_prefetch && !bucket.prefetch_failed && trigger_on_fresh &&
                    (bucket.warm_empty.size() + bucket.inflight) < eff_target_warm) {
                    request_prefetch_locked(bucket);
                }
            }
        }
        if (duplicate_host) {
            raw_free_(base);
            return {nullptr, nullptr};
        }
        if (do_prewarm) {
            (void) prewarm_empty_slabs(stride, prewarm_extra);
            if (can_prefetch && !use_low_water_prefetch() && is_regslab_active()) {
                std::lock_guard<std::mutex> lk(mu_);
                auto bit = buckets_.find(stride);
                if (!stopping_ && bit != buckets_.end() && !bit->second.prefetch_failed &&
                    (bit->second.warm_empty.size() + bit->second.inflight) < eff_target_warm) {
                    request_prefetch_locked(bit->second);
                }
            }
        }
        return base;
    }

    /// Idempotent one-shot synchronous pre-warmer for a chunk size bucket.
    /// Pre-allocates up to `min(target_slabs, max_warm_empty_slabs)` warm empty slabs outside `mu_`,
    /// bounded by the pool-wide `max_prewarm_bytes_` cap.
    /// Stops immediately on OOM or slab halving without throwing or poisoning normal allocation.
    size_t prewarm_once(size_t chunk_bytes, size_t target_slabs) noexcept {
        try {
            if (!raw_alloc_ || !raw_free_ || target_slabs == 0) return 0;
            if (!is_regslab_active()) return 0;
            const size_t stride = align_up(chunk_bytes);
            if (stride == 0) return 0;

            size_t need = 0;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (stopping_) return 0;
                SizeBucket& bucket = buckets_[stride];
                if (bucket.prewarm_done) return 0;
                bucket.prewarm_done = true;
                const size_t cap = std::min(target_slabs, max_warm_empty_slabs_);
                if (cap <= bucket.warm_empty.size()) return 0;
                need = cap - bucket.warm_empty.size();
            }
            return prewarm_empty_slabs(stride, need);
        } catch (...) {
            return 0;
        }
    }

    void free_chunk(HkChunkHandle h) {
        if (!h.host) return;
        const bool reg_active = is_regslab_active();
        std::vector<HkChunkHandle> to_free;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!reg_active) {
                drain_all_warm_empty_locked(to_free);
            }
            auto it = slabs_by_host_.upper_bound(h.host);
            if (it != slabs_by_host_.begin()) {
                --it;
                Slab* s = it->second.get();
                const uintptr_t ptr_u = reinterpret_cast<uintptr_t>(h.host);
                const uintptr_t base_u = reinterpret_cast<uintptr_t>(s->base.host);
                const size_t slab_bytes = s->total_chunks * s->stride;
                if (ptr_u >= base_u) {
                    const size_t off = static_cast<size_t>(ptr_u - base_u);
                    if (off < slab_bytes && (off % s->stride) == 0 &&
                        (h.dev == nullptr ||
                         reinterpret_cast<uintptr_t>(h.dev) == reinterpret_cast<uintptr_t>(s->base.dev) + off)) {
                        const uint32_t idx = static_cast<uint32_t>(off / s->stride);
                        if (s->allocated[idx]) {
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
                                if (reg_active && bucket.warm_empty.size() < max_warm_empty_slabs_) {
                                    bucket.warm_empty.push_back(s);
                                    s->in_warm = true;
                                } else {
                                    to_free.push_back(s->base);
                                    slabs_by_host_.erase(it);
                                    ++raw_free_count_;
                                }
                            } else if (!s->in_avail) {
                                bucket.avail.push_back(s);
                                s->in_avail = true;
                            }
                        }
                    }
                }
            }
        }
        free_handles_unlocked(to_free);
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
            prewarm_bytes_used_ = 0;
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

    size_t chunks_per_slab() const noexcept { return chunks_per_slab_; }
    size_t max_warm_empty_slabs() const noexcept { return max_warm_empty_slabs_; }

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
        size_t inflight = 0;
        bool prefetch_requested = false;
        bool prefetch_failed = false;
        bool prewarm_done = false;
    };

    bool is_regslab_active() const noexcept {
        if (!regslab_active_fn_) return true;
        try {
            return regslab_active_fn_();
        } catch (...) {
            return false;
        }
    }

    size_t active_chunks_per_slab(bool reg_active) const noexcept {
        return reg_active ? chunks_per_slab_ : baseline_chunks_per_slab_;
    }

    size_t effective_target_warm(bool reg_active) const noexcept {
        return reg_active ? target_warm() : 0u;
    }

    void free_handles_unlocked(const std::vector<HkChunkHandle>& handles) noexcept {
        if (!raw_free_) return;
        for (HkChunkHandle h : handles) {
            if (h.host || h.dev) {
                try {
                    raw_free_(h);
                } catch (...) {
                }
            }
        }
    }

    void drain_all_warm_empty_locked(std::vector<HkChunkHandle>& out_to_free) {
        for (auto& kv : buckets_) {
            SizeBucket& b = kv.second;
            b.prefetch_requested = false;
            for (Slab* s : b.warm_empty) {
                if (!s) continue;
                s->in_warm = false;
                auto sit = slabs_by_host_.find(s->base.host);
                if (sit != slabs_by_host_.end()) {
                    out_to_free.push_back(s->base);
                    slabs_by_host_.erase(sit);
                    ++raw_free_count_;
                }
            }
            b.warm_empty.clear();
        }
    }

    size_t prewarm_empty_slabs(size_t stride, size_t count) noexcept {
        constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
        const size_t full_slab_bytes =
            (stride <= kMaxSz / chunks_per_slab_) ? (chunks_per_slab_ * stride) : kMaxSz;
        size_t added = 0;
        for (size_t i = 0; i < count; ++i) {
            if (!is_regslab_active()) break;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (stopping_ || full_slab_bytes > max_prewarm_bytes_ ||
                    prewarm_bytes_used_ > max_prewarm_bytes_ - full_slab_bytes) {
                    break;
                }
                prewarm_bytes_used_ += full_slab_bytes;
            }
            size_t alloc_n = 0;
            HkChunkHandle base = alloc_slab_raw(stride, chunks_per_slab_, alloc_n);
            if (!base.host || !base.dev) {
                std::lock_guard<std::mutex> lk(mu_);
                prewarm_bytes_used_ =
                    (prewarm_bytes_used_ > full_slab_bytes) ? (prewarm_bytes_used_ - full_slab_bytes) : 0u;
                break;
            }

            HkChunkHandle to_free{nullptr, nullptr};
            bool stop_after = (alloc_n < chunks_per_slab_);
            const bool still_active = is_regslab_active();
            {
                std::lock_guard<std::mutex> lk(mu_);
                auto bit = buckets_.find(stride);
                if (stopping_ || !still_active || bit == buckets_.end() ||
                    slabs_by_host_.find(base.host) != slabs_by_host_.end() ||
                    bit->second.warm_empty.size() >= max_warm_empty_slabs_) {
                    to_free = base;
                    prewarm_bytes_used_ =
                        (prewarm_bytes_used_ > full_slab_bytes) ? (prewarm_bytes_used_ - full_slab_bytes) : 0u;
                    stop_after = true;
                } else {
                    try {
                        auto slab = make_slab(base, stride, alloc_n, /*take_first=*/false);
                        Slab* raw_ptr = slab.get();
                        bit->second.warm_empty.reserve(bit->second.warm_empty.size() + 1);
                        slabs_by_host_.emplace(base.host, std::move(slab));
                        ++raw_alloc_count_;
                        bit->second.warm_empty.push_back(raw_ptr);
                        raw_ptr->in_warm = true;
                        ++added;
                        const size_t actual_bytes = alloc_n * stride;
                        if (full_slab_bytes > actual_bytes) {
                            const size_t refund = full_slab_bytes - actual_bytes;
                            prewarm_bytes_used_ =
                                (prewarm_bytes_used_ > refund) ? (prewarm_bytes_used_ - refund) : 0u;
                        }
                    } catch (...) {
                        to_free = base;
                        prewarm_bytes_used_ =
                            (prewarm_bytes_used_ > full_slab_bytes) ? (prewarm_bytes_used_ - full_slab_bytes) : 0u;
                        stop_after = true;
                    }
                }
            }
            if ((to_free.host || to_free.dev) && raw_free_) {
                try {
                    raw_free_(to_free);
                } catch (...) {
                }
            }
            if (stop_after) break;
        }
        return added;
    }

    bool use_low_water_prefetch() const noexcept {
        return prefetch_trigger_slots_ < chunks_per_slab_;
    }

    size_t target_warm() const noexcept {
        const size_t cap = use_low_water_prefetch() ? size_t(1) : size_t(2);
        return std::min<size_t>(cap, max_warm_empty_slabs_);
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

    HkChunkHandle alloc_slab_raw(size_t stride, size_t max_chunks, size_t& alloc_n_out) noexcept {
        constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
        size_t alloc_n = max_chunks > 0 ? max_chunks : 1u;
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
        const size_t tw = effective_target_warm(is_regslab_active());
        if (tw == 0) return 0;
        for (const auto& kv : buckets_) {
            const SizeBucket& b = kv.second;
            if (b.prefetch_requested && !b.prefetch_failed && (b.warm_empty.size() + b.inflight) < tw) {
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
                SizeBucket& req_bucket = buckets_[stride];
                if (use_low_water_prefetch()) {
                    req_bucket.prefetch_requested = false;
                }
                ++req_bucket.inflight;
                ++prefetch_inflight_;
            }

            // Strictly outside mu_: allocate a fresh slab with progressive OOM halving.
            size_t alloc_n = 0;
            HkChunkHandle base = alloc_slab_raw(stride, chunks_per_slab_, alloc_n);

            std::vector<HkChunkHandle> to_free;
            bool now_idle = false;
            const bool reg_active = is_regslab_active();
            {
                std::lock_guard<std::mutex> lk(mu_);
                --prefetch_inflight_;
                auto bit = buckets_.find(stride);
                if (bit != buckets_.end() && bit->second.inflight > 0) {
                    --bit->second.inflight;
                }
                if (stopping_ || !reg_active) {
                    if (base.host || base.dev) to_free.push_back(base);
                    if (!reg_active) drain_all_warm_empty_locked(to_free);
                } else if (!base.host || !base.dev) {
                    if (bit != buckets_.end()) bit->second.prefetch_failed = true;
                } else if (slabs_by_host_.find(base.host) != slabs_by_host_.end()) {
                    to_free.push_back(base);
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
                            to_free.push_back(base);
                            bucket.prefetch_failed = true;
                        }
                    } else {
                        to_free.push_back(base);
                    }
                    if (use_low_water_prefetch() && bucket.warm_empty.size() >= effective_target_warm(reg_active)) {
                        bucket.prefetch_requested = false;
                    }
                }
                now_idle = stopping_ || (prefetch_inflight_ == 0 && find_prefetch_stride_locked() == 0);
            }
            free_handles_unlocked(to_free);
            if (now_idle) idle_cv_.notify_all();
        }
    }

    RawAllocFn raw_alloc_;
    RawFreeFn raw_free_;
    size_t chunks_per_slab_ = 32;
    size_t baseline_chunks_per_slab_ = 32;
    size_t max_warm_empty_slabs_ = 4;
    bool async_prefetch_ = false;
    size_t init_prewarm_slabs_ = 0;
    size_t max_prewarm_bytes_ = std::numeric_limits<size_t>::max();
    size_t prefetch_trigger_slots_ = std::numeric_limits<size_t>::max();
    std::function<bool()> regslab_active_fn_;

    mutable std::mutex mu_;
    mutable std::condition_variable cv_;
    mutable std::condition_variable idle_cv_;
    std::thread prefetch_thread_;
    bool worker_started_ = false;
    bool stopping_ = false;
    size_t prefetch_inflight_ = 0;
    size_t prewarm_bytes_used_ = 0;

    std::map<uint8_t*, std::unique_ptr<Slab>> slabs_by_host_;
    std::unordered_map<size_t, SizeBucket> buckets_;
    size_t raw_alloc_count_ = 0;
    size_t raw_free_count_ = 0;
    size_t prefetch_alloc_count_ = 0;
    size_t live_chunks_ = 0;
};

}  // namespace strata::poly
