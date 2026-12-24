// src/poly/kv_cold_io_pool.hpp - Condvar-parked I/O worker pool and env parsers for cold-KV offload preads.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace strata::poly {

inline constexpr int kKvColdIoMaxThreads = 64;

/// Parses STRATA_METAL_KV_COLD_IO_THREADS:
/// - nullptr, empty, non-numeric, trailing junk, or <= 0 => 0 (default OFF, legacy workers_ path)
/// - positive integer => clamped to [1, kKvColdIoMaxThreads]
inline int parse_kv_cold_io_threads_env(const char* raw) noexcept {
    if (!raw || !*raw) return 0;
    int val = 0;
    for (const char* p = raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return 0;
        const int digit = *p - '0';
        if (val <= kKvColdIoMaxThreads) {
            val = val * 10 + digit;
            if (val > kKvColdIoMaxThreads) val = kKvColdIoMaxThreads + 1;
        }
    }
    if (val <= 0) return 0;
    return val > kKvColdIoMaxThreads ? kKvColdIoMaxThreads : val;
}

/// Parses STRATA_METAL_QSA_HK_QKV_OVERLAP: strictly "1" enables; unset/"0"/invalid => false (default OFF).
inline bool parse_qsa_hk_qkv_overlap_env(const char* raw) noexcept {
    return raw != nullptr && std::strcmp(raw, "1") == 0;
}

/// Condvar-parked persistent worker pool for high-QD cold-KV preads.
/// Workers sleep on a condition variable when idle (0% idle CPU so they do not contend with MoE workers).
class KvColdIoPool {
public:
    explicit KvColdIoPool(int n_threads)
        : n_threads_(std::clamp(n_threads, 1, kKvColdIoMaxThreads)) {
        if (n_threads_ <= 1) return;
        workers_.reserve(static_cast<std::size_t>(n_threads_));
        try {
            for (int i = 0; i < n_threads_; ++i) {
                workers_.emplace_back([this] { worker_loop(); });
            }
        } catch (...) {
            stop_and_join();
            throw;
        }
    }

    ~KvColdIoPool() { stop_and_join(); }

    KvColdIoPool(const KvColdIoPool&) = delete;
    KvColdIoPool& operator=(const KvColdIoPool&) = delete;
    KvColdIoPool(KvColdIoPool&&) = delete;
    KvColdIoPool& operator=(KvColdIoPool&&) = delete;

    int threads() const noexcept { return std::max(1, n_threads_); }

    /// Runs `fn(i)` for every `i` in `[0, count)`.
    /// Concurrent callers are serialized. If any invocation throws, remaining workers exit early and
    /// the first captured exception is rethrown after all workers complete the epoch.
    void run(int count, const std::function<void(int)>& fn) {
        if (count <= 0) return;
        std::lock_guard<std::mutex> run_lk(run_mu_);
        if (count == 1 || workers_.empty()) {
            for (int i = 0; i < count; ++i) fn(i);
            return;
        }
        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> lk(mu_);
            fn_ = &fn;
            count_ = count;
            next_.store(0, std::memory_order_relaxed);
            failed_.store(false, std::memory_order_relaxed);
            first_err_ = nullptr;
            remaining_ = static_cast<int>(workers_.size());
            ++epoch_;
            cv_work_.notify_all();
            cv_done_.wait(lk, [this] { return remaining_ == 0; });
            fn_ = nullptr;
            count_ = 0;
            err = std::move(first_err_);
            first_err_ = nullptr;
        }
        if (err) std::rethrow_exception(err);
    }

private:
    void stop_and_join() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (std::thread& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    void worker_loop() {
        uint64_t seen_epoch = 0;
        for (;;) {
            const std::function<void(int)>* fn = nullptr;
            int count = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [this, seen_epoch] { return stop_ || epoch_ != seen_epoch; });
                if (stop_) return;
                seen_epoch = epoch_;
                fn = fn_;
                count = count_;
            }
            for (;;) {
                if (failed_.load(std::memory_order_acquire)) break;
                const int64_t idx = next_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= static_cast<int64_t>(count)) break;
                try {
                    (*fn)(static_cast<int>(idx));
                } catch (...) {
                    {
                        std::lock_guard<std::mutex> elk(err_mu_);
                        if (!first_err_) first_err_ = std::current_exception();
                    }
                    failed_.store(true, std::memory_order_release);
                    break;
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--remaining_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    int n_threads_ = 1;
    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::atomic<int64_t> next_{0};
    std::atomic<bool> failed_{false};
    std::mutex err_mu_;
    std::exception_ptr first_err_;
    const std::function<void(int)>* fn_ = nullptr;
    int count_ = 0;
    int remaining_ = 0;
    uint64_t epoch_ = 0;
    bool stop_ = false;
    std::vector<std::thread> workers_;
};

}  // namespace strata::poly
