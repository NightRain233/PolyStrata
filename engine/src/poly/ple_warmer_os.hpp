#pragma once

#include "cuda_hw_topo.hpp"
#include "host_numa_slab.hpp"
#include "ple_warmer.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__) || defined(__linux__)
#include <errno.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#endif

namespace strata::poly {

inline size_t ple_os_page_bytes() noexcept {
    static const size_t pg = []() -> size_t {
#if defined(_WIN32)
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        return si.dwPageSize >= 4096 ? static_cast<size_t>(si.dwPageSize) : size_t(4096);
#elif defined(__APPLE__)
        return static_cast<size_t>(std::max<long>(getpagesize(), 4096));
#elif defined(__linux__)
        return static_cast<size_t>(std::max<long>(sysconf(_SC_PAGESIZE), 4096));
#else
        return 4096;
#endif
    }();
    return pg;
}

namespace detail {
struct PleLockedSpan {
    uintptr_t begin = 0;
    size_t bytes = 0;
};

struct PleMlockState {
    std::mutex mu;
    std::vector<PleLockedSpan> spans;
    std::atomic<size_t> total_locked_bytes{0};
    std::atomic<bool> failed{false};
    std::atomic<int> active_override{-1};  // -1 = tier default, 0 = off, 1 = on (tests)
};

inline PleMlockState& ple_mlock_state() noexcept {
    static PleMlockState st{};
    return st;
}
}  // namespace detail

inline size_t ple_mlocked_bytes() noexcept {
    return detail::ple_mlock_state().total_locked_bytes.load(std::memory_order_acquire);
}

inline bool ple_mlock_failed() noexcept {
    return detail::ple_mlock_state().failed.load(std::memory_order_acquire);
}

inline void reset_ple_mlock_state_for_test() noexcept {
    auto& st = detail::ple_mlock_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.spans.clear();
    st.total_locked_bytes.store(0u, std::memory_order_release);
    st.failed.store(false, std::memory_order_release);
    st.active_override.store(-1, std::memory_order_release);
}

inline void set_ple_mlock_active_override_for_test(int mode) noexcept {
    detail::ple_mlock_state().active_override.store(mode, std::memory_order_release);
}

inline bool cuda_ple_mlock_active() noexcept {
#if defined(__linux__)
    const int ov = detail::ple_mlock_state().active_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    return cuda_detail::cuda_hk_regslab_ple_mlock_enabled();
#else
    return false;
#endif
}

// Locks whole interior pages of [p, p + n) into host RAM on Linux up to `budget_bytes`,
// tracking each exact locked span under `PleMlockState::mu` so concurrent callers, reloads,
// multi-engine coexistence, and prefix-clamped spans never double-count or leak accounting.
// When `onfault` is true, uses `mlock2(..., MLOCK_ONFAULT)` (single non-blocking VMA flag update
// taking microseconds, zero mmap_write_lock page-fault stalls, prefix-clamped to remaining budget),
// falling back to `mlock()` only if `SYS_mlock2` returns `ENOSYS`.
// Returns the number of newly locked bytes (0 if disabled, non-Linux, already tracked, over budget, or mlock failed).
inline size_t ple_try_mlock_pages(const uint8_t* p, size_t n, size_t budget_bytes,
                                  bool onfault = false) noexcept {
#if defined(__linux__)
    if (budget_bytes == 0) return 0;
    const size_t pg = ple_os_page_bytes();
    const PlePageRange r = ple_interior_pages(p, n, pg);
    if (r.empty()) return 0;
    const size_t full_bytes = r.bytes();

    auto& st = detail::ple_mlock_state();
    size_t lock_bytes = 0;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        for (const auto& sp : st.spans) {
            const uintptr_t sp_end = sp.begin + sp.bytes;
            if (sp.begin < r.end && r.begin < sp_end) {
                return 0;  // Already tracked/overlapping: idempotent no-op.
            }
        }
        const size_t cur = st.total_locked_bytes.load(std::memory_order_relaxed);
        if (cur >= budget_bytes) return 0;
        const size_t rem = budget_bytes - cur;
        if (onfault) {
            lock_bytes = std::min(full_bytes, rem & ~(pg - 1u));
            if (lock_bytes == 0) return 0;
        } else {
            if (full_bytes > rem) return 0;
            lock_bytes = full_bytes;
        }
        try {
            st.spans.push_back({r.begin, lock_bytes});
        } catch (...) {
            return 0;
        }
        st.total_locked_bytes.store(cur + lock_bytes, std::memory_order_release);
    }

    int rc = -1;
#if defined(SYS_mlock2)
    if (onfault) {
        rc = static_cast<int>(::syscall(SYS_mlock2, reinterpret_cast<const void*>(r.begin), lock_bytes, 1U));
        if (rc != 0 && errno == ENOSYS) {
            rc = ::mlock(reinterpret_cast<const void*>(r.begin), lock_bytes);
        }
    } else {
        rc = ::mlock(reinterpret_cast<const void*>(r.begin), lock_bytes);
    }
#else
    (void) onfault;
    rc = ::mlock(reinterpret_cast<const void*>(r.begin), lock_bytes);
#endif
    if (rc == 0) {
        st.failed.store(false, std::memory_order_release);
        return lock_bytes;
    }

    {
        std::lock_guard<std::mutex> lk(st.mu);
        for (auto it = st.spans.begin(); it != st.spans.end(); ++it) {
            if (it->begin == r.begin && it->bytes == lock_bytes) {
                st.spans.erase(it);
                const size_t cur = st.total_locked_bytes.load(std::memory_order_relaxed);
                st.total_locked_bytes.store(cur > lock_bytes ? (cur - lock_bytes) : 0u,
                                            std::memory_order_release);
                break;
            }
        }
    }
    st.failed.store(true, std::memory_order_release);
    return 0;
#else
    (void) p;
    (void) n;
    (void) budget_bytes;
    (void) onfault;
    return 0;
#endif
}

// Unlocks only tracked spans overlapping [p, p + n) and deducts their exact locked byte counts.
// Strictly no-op on untracked ranges (e.g. another engine instance or --ple-direct) or duplicate calls.
inline void ple_release_range_mlock(const uint8_t* p, size_t n) noexcept {
#if defined(__linux__)
    auto& st = detail::ple_mlock_state();
    if (st.total_locked_bytes.load(std::memory_order_acquire) == 0) {
        st.failed.store(false, std::memory_order_release);
        return;
    }
    const PlePageRange r = ple_interior_pages(p, n, ple_os_page_bytes());
    if (r.empty()) return;

    for (;;) {
        detail::PleLockedSpan batch[16];
        size_t n_batch = 0;
        {
            std::lock_guard<std::mutex> lk(st.mu);
            size_t i = 0;
            while (i < st.spans.size() && n_batch < 16) {
                const detail::PleLockedSpan sp = st.spans[i];
                const uintptr_t sp_end = sp.begin + sp.bytes;
                if (sp.begin < r.end && r.begin < sp_end) {
                    batch[n_batch++] = sp;
                    st.spans[i] = st.spans.back();
                    st.spans.pop_back();
                    const size_t cur = st.total_locked_bytes.load(std::memory_order_relaxed);
                    st.total_locked_bytes.store(cur > sp.bytes ? (cur - sp.bytes) : 0u,
                                                std::memory_order_release);
                } else {
                    ++i;
                }
            }
            if (n_batch > 0) {
                st.failed.store(false, std::memory_order_release);
            }
        }
        if (n_batch == 0) break;
        for (size_t k = 0; k < n_batch; ++k) {
            (void) ::munlock(reinterpret_cast<const void*>(batch[k].begin), batch[k].bytes);
        }
    }
#else
    (void) p;
    (void) n;
#endif
}

// Single-shot whole-table MLOCK_ONFAULT preparation invoked once at PleWarmer::start().
// Marks the entire PLE interior range VM_LOCKED|VM_LOCKONFAULT in a single syscall before
// background warming threads run, avoiding per-4MiB mmap_write_lock contention during prefill
// and eliminating chunk-boundary unlock gaps.
inline void ple_prepare_range_mlock(const uint8_t* base, size_t total) noexcept {
#if defined(__linux__)
    if (!base || total == 0) return;
    if (!cuda_ple_mlock_active()) return;
    if (host_linux_available_ram_bytes() < (size_t(24) << 30)) return;
    const size_t budget = host_linux_mlock_budget_bytes(/*reserve_bytes=*/size_t(8) << 30,
                                                        /*hard_cap_bytes=*/size_t(16) << 30);
    if (budget > 0) (void) ple_try_mlock_pages(base, total, budget, /*onfault=*/true);
#else
    (void) base;
    (void) total;
#endif
}

#if defined(__linux__)
namespace detail {
struct PleRangePrepareRegistrar {
    PleRangePrepareRegistrar() noexcept {
        ple_range_prepare_hook().store(&ple_prepare_range_mlock, std::memory_order_release);
        ple_range_release_hook().store(&ple_release_range_mlock, std::memory_order_release);
    }
};
inline PleRangePrepareRegistrar g_ple_range_prepare_registrar{};
}  // namespace detail
#endif

inline void ple_advise_willneed(const uint8_t* p, size_t n) noexcept {
#if defined(__linux__)
    (void) &detail::g_ple_range_prepare_registrar;
#endif
#if defined(__linux__) || defined(__APPLE__)
    if (!p || n == 0) return;
    const size_t pg = ple_os_page_bytes();
    const uintptr_t raw = reinterpret_cast<uintptr_t>(p);
    const uintptr_t a = raw - (raw % pg);
    const uintptr_t b = raw + n;
    if (b > a) (void) madvise(reinterpret_cast<void*>(a), static_cast<size_t>(b - a), MADV_WILLNEED);
#else
    (void) p;
    (void) n;
#endif
}

// Releases whole interior mapped pages of [p, p + n) from the process working set / page tables.
// On Windows, VirtualUnlock on unlocked file-backed mapped pages removes them from the active
// Working Set and moves them to the Standby List (returning FALSE / ERROR_NOT_LOCKED on success),
// keeping them warm in Standby RAM while counting them as available in GlobalMemoryStatusEx().
inline size_t drop_ple_mmap_pages(const uint8_t* p, size_t n) noexcept {
    const PlePageRange r = ple_interior_pages(p, n, ple_os_page_bytes());
    if (r.empty()) return 0;
#if defined(_WIN32)
    (void) VirtualUnlock(reinterpret_cast<LPVOID>(r.begin), static_cast<SIZE_T>(r.bytes()));
    return r.bytes();
#elif defined(__APPLE__)
    (void) msync(reinterpret_cast<void*>(r.begin), r.bytes(), MS_INVALIDATE);
    (void) madvise(reinterpret_cast<void*>(r.begin), r.bytes(), MADV_DONTNEED);
    return r.bytes();
#elif defined(__linux__)
    ple_release_range_mlock(p, n);
    (void) madvise(reinterpret_cast<void*>(r.begin), r.bytes(), MADV_DONTNEED);
    return r.bytes();
#else
    return 0;
#endif
}

// RAII guard lowering the current thread's CPU and I/O priority while background PLE warming runs.
// On Windows, THREAD_MODE_BACKGROUND_BEGIN drops CPU scheduling and disk I/O to VeryLow priority
// so background page-in does not contend with foreground decode; falls back to THREAD_PRIORITY_IDLE
// when background mode is unavailable. Strict no-op on non-Windows platforms.
class PleWarmerBackgroundGuard {
public:
    PleWarmerBackgroundGuard() noexcept {
#if defined(_WIN32)
        if (SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN)) {
            bg_mode_ = true;
        } else {
            (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_IDLE);
        }
#endif
    }

    ~PleWarmerBackgroundGuard() {
#if defined(_WIN32)
        if (bg_mode_) {
            (void) SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_END);
        }
#endif
    }

    PleWarmerBackgroundGuard(const PleWarmerBackgroundGuard&) = delete;
    PleWarmerBackgroundGuard& operator=(const PleWarmerBackgroundGuard&) = delete;
    PleWarmerBackgroundGuard(PleWarmerBackgroundGuard&&) = delete;
    PleWarmerBackgroundGuard& operator=(PleWarmerBackgroundGuard&&) = delete;

private:
#if defined(_WIN32)
    bool bg_mode_ = false;
#endif
};

inline PleWarmerBackgroundGuard ple_warmer_enter_background() noexcept {
    return PleWarmerBackgroundGuard{};
}

}  // namespace strata::poly
