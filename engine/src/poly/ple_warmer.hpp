#pragma once

#include "strata/poly/cold_budget.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::poly {

// Interior whole-page subrange [begin, end) strictly inside [p, p + n).
// Partial head and tail pages that may share bytes with neighboring tensors are never included.
struct PlePageRange {
    uintptr_t begin = 0;
    uintptr_t end = 0;

    size_t bytes() const noexcept { return end > begin ? static_cast<size_t>(end - begin) : 0; }
    bool empty() const noexcept { return end <= begin; }
};

inline PlePageRange ple_interior_pages(const uint8_t* p, size_t n, size_t pg) noexcept {
    if (!p || n == 0 || pg == 0) return {};
    const uintptr_t raw = reinterpret_cast<uintptr_t>(p);
    if (std::numeric_limits<uintptr_t>::max() - raw < n) return {};
    const uintptr_t hi = raw + n;
    const uintptr_t rem = raw % pg;
    const uintptr_t skip = rem == 0 ? 0 : (pg - rem);
    if (n <= skip) return {};
    const uintptr_t a = raw + skip;
    const uintptr_t b = hi - (hi % pg);
    if (b <= a) return {};
    return {a, b};
}

// Optional single-shot OS range preparation/release hooks invoked at PleWarmer::start() and
// on PleWarmer teardown/drop/re-entry (non-release mode only). Keeps ple_warmer.hpp free of OS headers.
using PleRangePrepareFn = void (*)(const uint8_t* base, size_t total) noexcept;
using PleRangeReleaseFn = void (*)(const uint8_t* base, size_t total) noexcept;

inline std::atomic<PleRangePrepareFn>& ple_range_prepare_hook() noexcept {
    static std::atomic<PleRangePrepareFn> hook{nullptr};
    return hook;
}

inline std::atomic<PleRangeReleaseFn>& ple_range_release_hook() noexcept {
    static std::atomic<PleRangeReleaseFn> hook{nullptr};
    return hook;
}

// Manages the background PLE mmap warming thread and page-release lifecycle.
// Header-only and free of OS headers so engine headers can embed it without polluting include order;
// OS page advisories are supplied by the caller (see ple_warmer_os.hpp).
class PleWarmer {
public:
    PleWarmer() = default;
    ~PleWarmer() {
        stop();
        std::lock_guard<std::mutex> lk(mu_);
        release_prepared_range_locked();
    }

    PleWarmer(const PleWarmer&) = delete;
    PleWarmer& operator=(const PleWarmer&) = delete;
    PleWarmer(PleWarmer&&) = delete;
    PleWarmer& operator=(PleWarmer&&) = delete;

    bool active() const noexcept { return running_.load(std::memory_order_acquire); }
    bool completed() const noexcept { return completed_.load(std::memory_order_acquire); }
    size_t touched_bytes() const noexcept { return touched_bytes_.load(std::memory_order_acquire); }
    bool paused() const noexcept { return pause_depth_.load(std::memory_order_acquire) > 0; }
    uint32_t pause_depth() const noexcept { return pause_depth_.load(std::memory_order_acquire); }

    // Ref-counted, lock-free hot-path pause/resume for foreground decode steps.
    // While pause_depth_ > 0, the warmer blocks between chunks and every kStopCheckPages pages
    // without holding any mutex on the foreground thread when already paused or when idle.
    void pause() noexcept { pause_depth_.fetch_add(1, std::memory_order_acq_rel); }

    void resume() noexcept {
        uint32_t cur = pause_depth_.load(std::memory_order_acquire);
        while (cur > 0) {
            if (pause_depth_.compare_exchange_weak(cur, cur - 1, std::memory_order_seq_cst,
                                                   std::memory_order_acquire)) {
                if (cur == 1 && running_.load(std::memory_order_seq_cst)) {
                    {
                        std::lock_guard<std::mutex> plk(pause_mu_);
                    }
                    pause_cv_.notify_all();
                }
                return;
            }
        }
    }

    // Non-copyable, non-movable RAII guard around foreground decode passes.
    class PauseGuard {
    public:
        explicit PauseGuard(PleWarmer& warmer) noexcept : warmer_(&warmer) { warmer_->pause(); }
        explicit PauseGuard(PleWarmer* warmer) noexcept : warmer_(warmer) {
            if (warmer_) warmer_->pause();
        }
        ~PauseGuard() {
            if (warmer_) warmer_->resume();
        }

        PauseGuard(const PauseGuard&) = delete;
        PauseGuard& operator=(const PauseGuard&) = delete;
        PauseGuard(PauseGuard&&) = delete;
        PauseGuard& operator=(PauseGuard&&) = delete;

    private:
        PleWarmer* warmer_ = nullptr;
    };

    // Records an upper bound of PLE bytes faulted into the working set / page tables since the last
    // drop_pages() call, saturated at cap. Lock-free for the per-step prepare_ple() hot path.
    void note_touched(size_t bytes, size_t cap) noexcept {
        if (bytes == 0 || cap == 0) return;
        size_t cur = touched_bytes_.load(std::memory_order_relaxed);
        while (cur < cap) {
            const size_t next = std::min(cap, saturating_add_sz(cur, bytes));
            if (touched_bytes_.compare_exchange_weak(cur, next, std::memory_order_release,
                                                     std::memory_order_relaxed))
                break;
        }
    }

    // Starts background sequential warming over [base, base + total) in chunk_bytes increments.
    // When release_chunk_fn is provided (Windows), each warmed chunk's interior pages are released
    // immediately from the active Working Set to the Standby List so peak active WS stays bounded to
    // one chunk while warmed pages remain hot in Standby RAM.
    // Optional thread_scope_fn runs once on the warmer thread at entry; if it returns an RAII guard
    // object, that guard stays alive for the lifetime of the warmer thread.
    // Optional n_threads > 1 (non-release high-RAM mode only) splits [base, base + total) across
    // up to 16 disjoint page-aligned slices warmed concurrently so PTE population finishes in milliseconds.
    template <class WillNeedFn, class ReleaseChunkFn, class ThreadScopeFn = std::nullptr_t>
    bool start(const uint8_t* base, size_t total, size_t page_bytes, size_t chunk_bytes,
               WillNeedFn willneed_fn, ReleaseChunkFn release_chunk_fn,
               ThreadScopeFn thread_scope_fn = nullptr, int n_threads = 1) {
        if (!base || total == 0 || page_bytes == 0 || chunk_bytes == 0) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (thread_.joinable()) {
            if (running_.load(std::memory_order_acquire)) return false;
            thread_.join();
        }
        stop_.store(false, std::memory_order_release);
        completed_.store(false, std::memory_order_release);
        running_.store(true, std::memory_order_seq_cst);
        const bool release_chunks = has_span_fn(release_chunk_fn);
        const bool want_prepare = !release_chunks && has_span_fn(willneed_fn);
        if (prepared_base_ != nullptr && (!want_prepare || prepared_base_ != base || prepared_total_ != total)) {
            release_prepared_range_locked();
        }
        bool prepared_here = false;
        if (want_prepare) {
            if (PleRangePrepareFn fn = ple_range_prepare_hook().load(std::memory_order_acquire)) {
                fn(base, total);
                prepared_base_ = base;
                prepared_total_ = total;
                prepared_here = true;
            }
        }
        const int clamped_threads = (!release_chunks && n_threads > 1 && total >= page_bytes * 64u)
                                        ? std::min<int>({n_threads, 16, static_cast<int>(std::min<size_t>(16u, total / page_bytes))})
                                        : 1;
        try {
            thread_ = std::thread([this, base, total, page_bytes, chunk_bytes, release_chunks, clamped_threads,
                                   willneed = std::move(willneed_fn),
                                   release = std::move(release_chunk_fn),
                                   thread_scope = std::move(thread_scope_fn)]() mutable {
                struct RunningGuard {
                    std::atomic<bool>& flag;
                    ~RunningGuard() { flag.store(false, std::memory_order_release); }
                } guard{running_};

                struct NoopScope {};
                auto enter_thread_scope = [&]() {
                    if constexpr (std::is_same_v<std::decay_t<ThreadScopeFn>, std::nullptr_t>) {
                        (void) thread_scope;
                        return NoopScope{};
                    } else if constexpr (std::is_void_v<decltype(thread_scope())>) {
                        thread_scope();
                        return NoopScope{};
                    } else {
                        return thread_scope();
                    }
                };
                auto bg_scope = enter_thread_scope();
                (void) bg_scope;

                auto wait_if_paused = [&]() {
                    if (pause_depth_.load(std::memory_order_seq_cst) == 0 ||
                        stop_.load(std::memory_order_acquire)) {
                        return;
                    }
                    std::unique_lock<std::mutex> plk(pause_mu_);
                    pause_cv_.wait(plk, [&]() {
                        return stop_.load(std::memory_order_acquire) ||
                               pause_depth_.load(std::memory_order_acquire) == 0;
                    });
                };

                constexpr size_t kStopCheckPages = 64;
                if (clamped_threads > 1) {
                    const size_t total_pages = (total + page_bytes - 1u) / page_bytes;
                    const auto slice_off = [&](int idx) noexcept -> size_t {
                        if (idx <= 0) return 0u;
                        if (idx >= clamped_threads) return total;
                        const size_t pg_idx = (static_cast<size_t>(idx) * total_pages) / static_cast<size_t>(clamped_threads);
                        return std::min(total, saturating_mul_sz(pg_idx, page_bytes));
                    };
                    std::atomic<bool> any_stopped{false};
                    auto warm_slice = [&](size_t s_begin, size_t s_end) {
                        const volatile uint8_t* vbase = base;
                        uint8_t acc = 0;
                        bool stopped_early = false;
                        for (size_t off = s_begin; off < s_end; off += chunk_bytes) {
                            wait_if_paused();
                            if (stop_.load(std::memory_order_acquire)) {
                                stopped_early = true;
                                break;
                            }
                            const size_t len = std::min(chunk_bytes, s_end - off);
                            invoke_span_fn(willneed, base + off, len);

                            size_t touched_in_chunk = 0;
                            size_t page_idx = 0;
                            bool stopped = false;
                            for (size_t i = 0; i < len; i += page_bytes, ++page_idx) {
                                if ((page_idx & (kStopCheckPages - 1)) == 0) {
                                    wait_if_paused();
                                    if (stop_.load(std::memory_order_acquire)) {
                                        stopped = true;
                                        break;
                                    }
                                }
                                acc ^= vbase[off + i];
                                touched_in_chunk = (len - i > page_bytes) ? (i + page_bytes) : len;
                            }
                            if (!stopped && len > 0) {
                                acc ^= vbase[off + len - 1];
                                touched_in_chunk = len;
                            }
                            if (touched_in_chunk > 0) {
                                note_touched(touched_in_chunk, total);
                            }
                            if (stopped || stop_.load(std::memory_order_acquire)) {
                                stopped_early = true;
                                break;
                            }
                        }
                        if (stopped_early) any_stopped.store(true, std::memory_order_release);
                        volatile uint8_t sink = acc;
                        (void) sink;
                    };

                    std::vector<std::thread> helpers;
                    helpers.reserve(static_cast<size_t>(clamped_threads - 1));
                    struct HelperJoinGuard {
                        std::vector<std::thread>& ts;
                        ~HelperJoinGuard() {
                            for (std::thread& th : ts) {
                                if (th.joinable()) th.join();
                            }
                        }
                    } join_helpers{helpers};

                    size_t fallback_begin = total;
                    for (int t = 1; t < clamped_threads; ++t) {
                        const size_t sb = slice_off(t);
                        const size_t se = slice_off(t + 1);
                        if (sb >= se) continue;
                        try {
                            helpers.emplace_back([&, sb, se]() { warm_slice(sb, se); });
                        } catch (...) {
                            fallback_begin = sb;
                            break;
                        }
                    }
                    warm_slice(slice_off(0), slice_off(1));
                    if (fallback_begin < total) warm_slice(fallback_begin, total);
                    for (std::thread& th : helpers) {
                        if (th.joinable()) th.join();
                    }
                    helpers.clear();
                    if (!any_stopped.load(std::memory_order_acquire) && !stop_.load(std::memory_order_acquire)) {
                        completed_.store(true, std::memory_order_release);
                    }
                    return;
                }

                const PlePageRange table_pages = ple_interior_pages(base, total, page_bytes);
                uintptr_t released_end = table_pages.begin;
                uintptr_t last_touched_hi = reinterpret_cast<uintptr_t>(base);
                const volatile uint8_t* vbase = base;
                uint8_t acc = 0;

                bool stopped_early = false;
                for (size_t off = 0; off < total; off += chunk_bytes) {
                    wait_if_paused();
                    if (stop_.load(std::memory_order_acquire)) {
                        stopped_early = true;
                        break;
                    }
                    const size_t len = std::min(chunk_bytes, total - off);
                    invoke_span_fn(willneed, base + off, len);

                    size_t touched_in_chunk = 0;
                    size_t page_idx = 0;
                    bool stopped = false;
                    for (size_t i = 0; i < len; i += page_bytes, ++page_idx) {
                        if ((page_idx & (kStopCheckPages - 1)) == 0) {
                            wait_if_paused();
                            if (stop_.load(std::memory_order_acquire)) {
                                stopped = true;
                                break;
                            }
                        }
                        acc ^= vbase[off + i];
                        touched_in_chunk = (len - i > page_bytes) ? (i + page_bytes) : len;
                    }
                    if (!stopped && len > 0) {
                        acc ^= vbase[off + len - 1];
                        touched_in_chunk = len;
                    }
                    if (touched_in_chunk > 0) {
                        const uintptr_t touched_hi = reinterpret_cast<uintptr_t>(base + off) + touched_in_chunk;
                        if (touched_hi > last_touched_hi) last_touched_hi = touched_hi;
                        if (release_chunks && !table_pages.empty()) {
                            if (!stopped) wait_if_paused();
                            const uintptr_t chunk_end =
                                std::min(table_pages.end, touched_hi - (touched_hi % page_bytes));
                            if (chunk_end > released_end) {
                                invoke_span_fn(release, reinterpret_cast<const uint8_t*>(released_end),
                                               static_cast<size_t>(chunk_end - released_end));
                                released_end = chunk_end;
                            }
                        } else if (!release_chunks) {
                            note_touched(touched_in_chunk, total);
                        }
                    }
                    if (stopped || stop_.load(std::memory_order_acquire)) {
                        stopped_early = true;
                        break;
                    }
                }
                if (release_chunks && !table_pages.empty() && last_touched_hi > released_end) {
                    const uintptr_t fin_end = std::min(table_pages.end, round_up_uintptr(last_touched_hi, page_bytes));
                    if (fin_end > released_end) {
                        invoke_span_fn(release, reinterpret_cast<const uint8_t*>(released_end),
                                       static_cast<size_t>(fin_end - released_end));
                        released_end = fin_end;
                    }
                }
                if (!stopped_early && !stop_.load(std::memory_order_acquire)) {
                    completed_.store(true, std::memory_order_release);
                }
                volatile uint8_t sink = acc;
                (void) sink;
            });
        } catch (...) {
            running_.store(false, std::memory_order_release);
            if (prepared_here) release_prepared_range_locked();
            throw;
        }
        return true;
    }

    // Signals any running warmer thread to exit and joins it. Idempotent, thread-safe,
    // and deadlock-free even when called while one or more PauseGuards are held.
    void stop() {
        signal_stop();
        std::lock_guard<std::mutex> lk(mu_);
        signal_stop();
        if (thread_.joinable()) thread_.join();
        running_.store(false, std::memory_order_release);
    }

    // Joins any finished or running warmer thread without signalling early stop (primarily for tests).
    void wait() {
        std::lock_guard<std::mutex> lk(mu_);
        if (thread_.joinable()) thread_.join();
        running_.store(false, std::memory_order_release);
    }

    // Stops and joins any running warmer thread, then invokes drop_fn(base, total) if pages were
    // touched/warmed since the last drop or if force is true (emergency shrink).
    // Returns bytes newly advised toward shrink_host_ram()'s target without double-counting idle drops.
    template <class DropFn>
    size_t drop_pages(const uint8_t* base, size_t total, bool force, DropFn&& drop_fn) {
        signal_stop();
        std::lock_guard<std::mutex> lk(mu_);
        signal_stop();
        const bool had_thread = running_.load(std::memory_order_acquire) || thread_.joinable();
        if (thread_.joinable()) thread_.join();
        running_.store(false, std::memory_order_release);
        completed_.store(false, std::memory_order_release);

        const size_t touched = touched_bytes_.exchange(0, std::memory_order_acq_rel);
        release_prepared_range_locked();
        if (!base || total == 0) return 0;
        if (touched == 0 && !had_thread && !force) return 0;

        const size_t advised = drop_fn(base, total);
        return std::min(advised, touched);
    }

private:
    void release_prepared_range_locked() noexcept {
        if (prepared_base_ != nullptr && prepared_total_ > 0) {
            const uint8_t* const b = prepared_base_;
            const size_t t = prepared_total_;
            prepared_base_ = nullptr;
            prepared_total_ = 0;
            if (PleRangeReleaseFn fn = ple_range_release_hook().load(std::memory_order_acquire)) {
                fn(b, t);
            }
        }
    }
    void signal_stop() noexcept {
        {
            std::lock_guard<std::mutex> plk(pause_mu_);
            stop_.store(true, std::memory_order_release);
        }
        pause_cv_.notify_all();
    }

    template <class Fn>
    static bool has_span_fn(const Fn& fn) noexcept {
        if constexpr (std::is_same_v<std::decay_t<Fn>, std::nullptr_t>) {
            return false;
        } else if constexpr (std::is_convertible_v<Fn, bool>) {
            return static_cast<bool>(fn);
        } else {
            return true;
        }
    }

    template <class Fn>
    static void invoke_span_fn(Fn& fn, const uint8_t* p, size_t n) {
        if constexpr (!std::is_same_v<std::decay_t<Fn>, std::nullptr_t>) {
            if constexpr (std::is_convertible_v<Fn, bool>) {
                if (fn) fn(p, n);
            } else {
                fn(p, n);
            }
        }
    }

    static uintptr_t round_up_uintptr(uintptr_t v, size_t pg) noexcept {
        if (pg <= 1) return v;
        const uintptr_t rem = v % pg;
        if (rem == 0) return v;
        const uintptr_t add = static_cast<uintptr_t>(pg) - rem;
        return std::numeric_limits<uintptr_t>::max() - v < add ? std::numeric_limits<uintptr_t>::max() : v + add;
    }

    std::mutex mu_;
    std::mutex pause_mu_;
    std::condition_variable pause_cv_;
    std::atomic<uint32_t> pause_depth_{0};
    std::atomic<bool> stop_{false};
    std::atomic<bool> running_{false};
    std::atomic<bool> completed_{false};
    std::atomic<size_t> touched_bytes_{0};
    const uint8_t* prepared_base_ = nullptr;
    size_t prepared_total_ = 0;
    std::thread thread_;
};

}  // namespace strata::poly
