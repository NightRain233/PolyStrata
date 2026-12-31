// src/poly/prefetch_expert_async.cpp - Cross-platform async coalesced & cross-layer predictive
// cold-expert prefetcher implementation.
#include "prefetch_expert_async.hpp"
#include "poly_env.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <climits>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>

#if defined(__APPLE__) || defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::poly {
namespace {

std::atomic<int> g_override{-1};

#if defined(_WIN32)
struct WinMemRangeEntry {
    void* VirtualAddress;
    size_t NumberOfBytes;
};
using PrefetchVirtualMemoryFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, WinMemRangeEntry*, ULONG);

PrefetchVirtualMemoryFn resolve_win_prefetch_fn() noexcept {
    static const PrefetchVirtualMemoryFn fn = []() -> PrefetchVirtualMemoryFn {
        HMODULE k32 = ::GetModuleHandleW(L"kernel32.dll");
        if (!k32) return nullptr;
        return reinterpret_cast<PrefetchVirtualMemoryFn>(::GetProcAddress(k32, "PrefetchVirtualMemory"));
    }();
    return fn;
}
#endif

}  // namespace

bool async_expert_prefetch_enabled() noexcept {
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const int env_v = env::env_tri("STRATA_IO_PREFETCH");
    if (env_v >= 0) return env_v != 0;
#if defined(__APPLE__)
    return true;
#else
    return false;
#endif
}

void async_expert_prefetch_set_override(int v) noexcept {
    g_override.store(v, std::memory_order_relaxed);
}

size_t compute_uma_prefetch_budget(uint64_t avail_phys_bytes,
                                   uint64_t reserve_floor_bytes,
                                   size_t max_layer_bytes) noexcept {
    if (max_layer_bytes == 0 || avail_phys_bytes <= reserve_floor_bytes) return 0u;
    const uint64_t headroom = avail_phys_bytes - reserve_floor_bytes;
    // Cap per-layer prefetch to 1/16th of free headroom (and max_layer_bytes) so 16G UMA stays jitter-free.
    const uint64_t dynamic_cap = headroom >> 4;
    if (dynamic_cap < (512ULL << 10)) return 0u;
    return static_cast<size_t>(std::min<uint64_t>(dynamic_cap, static_cast<uint64_t>(max_layer_bytes)));
}

std::vector<PrefetchSpan> coalesce_prefetch_spans(std::vector<PrefetchSpan> raw,
                                                  size_t max_gap,
                                                  size_t max_span,
                                                  size_t byte_budget) {
    std::vector<PrefetchSpan> out;
    if (raw.empty()) return out;

    raw.erase(std::remove_if(raw.begin(), raw.end(), [](const PrefetchSpan& s) {
                  return s.file_idx < 0 || s.length == 0;
              }),
              raw.end());
    if (raw.empty()) return out;

    std::sort(raw.begin(), raw.end(), [](const PrefetchSpan& a, const PrefetchSpan& b) {
        if (a.file_idx != b.file_idx) return a.file_idx < b.file_idx;
        return a.offset < b.offset;
    });

    out.reserve(raw.size());
    size_t used_bytes = 0;
    for (const PrefetchSpan& s : raw) {
        if (static_cast<uint64_t>(s.length) > UINT64_MAX - s.offset) continue;
        PrefetchSpan cand = s;
        if (!out.empty()) {
            PrefetchSpan& cur = out.back();
            if (cur.file_idx == cand.file_idx) {
                const uint64_t cur_end = cur.offset + static_cast<uint64_t>(cur.length);
                const uint64_t s_end = cand.offset + static_cast<uint64_t>(cand.length);
                if (s_end <= cur_end) {
                    continue;  // completely covered by current span
                }
                const uint64_t gap = (cand.offset > cur_end) ? (cand.offset - cur_end) : 0ULL;
                const uint64_t merged_len = s_end - cur.offset;
                if (gap <= static_cast<uint64_t>(max_gap) &&
                    (max_span == 0 || merged_len <= static_cast<uint64_t>(max_span))) {
                    const size_t delta = static_cast<size_t>(merged_len) - cur.length;
                    if (byte_budget == 0 || used_bytes + delta <= byte_budget) {
                        cur.length = static_cast<size_t>(merged_len);
                        used_bytes += delta;
                        continue;
                    }
                }
                // Trim partial overlap so unmerged continuation never double-advises or double-counts budget.
                if (cand.offset < cur_end) {
                    const uint64_t skip = cur_end - cand.offset;
                    cand.offset = cur_end;
                    cand.length -= static_cast<size_t>(skip);
                    if (cand.addr) cand.addr += skip;
                    if (cand.length == 0) continue;
                }
            }
        }
        size_t take_len = cand.length;
        if (max_span > 0 && take_len > max_span) take_len = max_span;
        if (byte_budget > 0) {
            if (used_bytes >= byte_budget) break;
            if (used_bytes + take_len > byte_budget) {
                take_len = byte_budget - used_bytes;
                if (take_len < 4096u) break;
            }
        }
        PrefetchSpan next = cand;
        next.length = take_len;
        out.push_back(next);
        used_bytes += take_len;
    }
    return out;
}

// ============================================================================
// Online Cross-Layer Expert Co-Activation Predictor
// ============================================================================

void CrossLayerCoActTable::reset(int n_layers, int n_experts) {
    n_layers_ = std::max(0, n_layers);
    n_experts_ = std::max(0, n_experts);
    if (n_layers_ > 1 && n_experts_ > 0 && n_experts_ <= 65534) {
        entries_.assign(static_cast<size_t>(n_layers_ - 1) * static_cast<size_t>(n_experts_) * kTopK, Slot{});
    } else {
        entries_.clear();
    }
}

void CrossLayerCoActTable::observe_transition(int prev_il,
                                              const int32_t* prev_ids, int prev_n,
                                              const int32_t* next_ids, int next_n) {
    if (!ready() || !prev_ids || !next_ids || prev_n <= 0 || next_n <= 0) return;
    if (prev_il < 0 || prev_il >= n_layers_ - 1) return;

    // Deduplicate tiny active sets on stack (typically <= 16 unique experts per layer step).
    int32_t u_prev[32];
    int32_t u_next[32];
    int np = 0, nn = 0;
    for (int i = 0; i < prev_n && np < 32; ++i) {
        const int32_t e = prev_ids[i];
        if (e < 0 || e >= n_experts_) continue;
        bool dup = false;
        for (int j = 0; j < np; ++j) if (u_prev[j] == e) { dup = true; break; }
        if (!dup) u_prev[np++] = e;
    }
    for (int i = 0; i < next_n && nn < 32; ++i) {
        const int32_t e = next_ids[i];
        if (e < 0 || e >= n_experts_) continue;
        bool dup = false;
        for (int j = 0; j < nn; ++j) if (u_next[j] == e) { dup = true; break; }
        if (!dup) u_next[nn++] = e;
    }
    if (np == 0 || nn == 0) return;

    const size_t layer_off = static_cast<size_t>(prev_il) * static_cast<size_t>(n_experts_) * kTopK;
    for (int ip = 0; ip < np; ++ip) {
        Slot* row = entries_.data() + layer_off + static_cast<size_t>(u_prev[ip]) * kTopK;
        for (int in = 0; in < nn; ++in) {
            const uint16_t ne = static_cast<uint16_t>(u_next[in]);
            int hit = -1;
            int min_idx = 0;
            uint16_t min_sc = row[0].score;
            for (int k = 0; k < kTopK; ++k) {
                if (row[k].expert == ne) { hit = k; break; }
                if (row[k].expert == 0xFFFFu) { min_idx = k; min_sc = 0; break; }
                if (row[k].score < min_sc) { min_sc = row[k].score; min_idx = k; }
            }
            if (hit >= 0) {
                if (row[hit].score >= 30000u) {
                    for (int k = 0; k < kTopK; ++k) row[k].score >>= 1u;
                }
                row[hit].score = static_cast<uint16_t>(row[hit].score + 2u);
            } else if (row[min_idx].expert == 0xFFFFu) {
                row[min_idx].expert = ne;
                row[min_idx].score = 2u;
            } else {
                // Space-Saving replacement: decrement weakest slot or replace when decayed to 0.
                if (row[min_idx].score <= 1u) {
                    row[min_idx].expert = ne;
                    row[min_idx].score = 2u;
                } else {
                    row[min_idx].score = static_cast<uint16_t>(row[min_idx].score - 1u);
                }
            }
        }
    }
}

void CrossLayerCoActTable::predict_next_cold(int cur_il,
                                             const int32_t* cur_ids, int cur_n,
                                             const int64_t* next_prior, int n_experts,
                                             const uint8_t* next_is_resident,
                                             int cap,
                                             std::vector<int32_t>& out) const {
    out.clear();
    if (cap <= 0 || n_experts <= 0) return;

    uint32_t stack_votes[512];
    std::vector<uint32_t> heap_votes;
    uint32_t* votes = stack_votes;
    if (n_experts <= 512) {
        std::fill_n(stack_votes, n_experts, 0u);
    } else {
        heap_votes.assign(static_cast<size_t>(n_experts), 0u);
        votes = heap_votes.data();
    }

    if (ready() && cur_il >= 0 && cur_il < n_layers_ - 1 && cur_ids && cur_n > 0) {
        const size_t layer_off = static_cast<size_t>(cur_il) * static_cast<size_t>(n_experts_) * kTopK;
        const int lim = std::min(n_experts, n_experts_);
        for (int i = 0; i < cur_n; ++i) {
            const int32_t e = cur_ids[i];
            if (e < 0 || e >= lim) continue;
            const Slot* row = entries_.data() + layer_off + static_cast<size_t>(e) * kTopK;
            for (int k = 0; k < kTopK; ++k) {
                const uint16_t ne = row[k].expert;
                if (ne < static_cast<uint16_t>(lim) && row[k].score > 0u) {
                    votes[ne] += row[k].score;
                }
            }
        }
    }

    struct Cand {
        int32_t e;
        uint32_t coact;
        int64_t prior;
    };
    Cand stack_cands[512];
    std::vector<Cand> heap_cands;
    Cand* cands = stack_cands;
    size_t n_cands = 0;
    if (n_experts > 512) {
        heap_cands.reserve(static_cast<size_t>(n_experts));
    }
    for (int e = 0; e < n_experts; ++e) {
        if (next_is_resident && next_is_resident[e] != 0u) continue;
        const uint32_t v = votes[e];
        const int64_t pr = next_prior ? next_prior[e] : 0;
        if (v > 0u || pr > 0) {
            if (n_experts <= 512) {
                stack_cands[n_cands++] = {e, v, pr};
            } else {
                heap_cands.push_back({e, v, pr});
            }
        }
    }
    if (n_experts > 512) {
        cands = heap_cands.data();
        n_cands = heap_cands.size();
    }
    if (n_cands == 0) return;

    const size_t take = std::min<size_t>(static_cast<size_t>(cap), n_cands);
    std::partial_sort(cands, cands + static_cast<ptrdiff_t>(take), cands + static_cast<ptrdiff_t>(n_cands),
                      [](const Cand& a, const Cand& b) {
                          if (a.coact != b.coact) return a.coact > b.coact;
                          if (a.prior != b.prior) return a.prior > b.prior;
                          return a.e < b.e;
                      });
    out.reserve(take);
    for (size_t i = 0; i < take; ++i) out.push_back(cands[i].e);
}

// ============================================================================
// Dedicated Background Async Prefetch Worker
// ============================================================================

struct AsyncExpertPrefetcher::Impl {
    static constexpr size_t kMaxQueueDepth = 4u;

    struct Batch {
        int tag_layer = -1;
        std::vector<PrefetchSpan> spans;
    };

    std::vector<PrefetchFileView> views;
    std::mutex mu;
    std::condition_variable cv;
    std::condition_variable cv_done;
    std::deque<Batch> queue;
    bool stopping = false;
    bool busy = false;
    std::atomic<bool> started{false};
    std::thread worker;

    std::atomic<uint64_t> stat_enqueued{0};
    std::atomic<uint64_t> stat_completed{0};
    std::atomic<uint64_t> stat_dropped{0};
    std::atomic<uint64_t> stat_spans{0};
    std::atomic<uint64_t> stat_bytes{0};

#if defined(__APPLE__) || defined(__linux__)
    std::vector<int> fds;

    void close_fds() {
        for (int& fd : fds) {
            if (fd >= 0) {
                ::close(fd);
                fd = -1;
            }
        }
        fds.clear();
    }

    int ensure_fd(size_t idx) {
        if (idx >= views.size()) return -1;
        if (fds.size() != views.size()) fds.assign(views.size(), -1);
        if (fds[idx] >= 0) return fds[idx];
        if (views[idx].path.empty()) return -1;
        const int fd = ::open(views[idx].path.c_str(), O_RDONLY | O_CLOEXEC);
        fds[idx] = fd;
        return fd;
    }
#endif

    void issue_spans(const std::vector<PrefetchSpan>& spans) {
        if (spans.empty()) return;
#if defined(__APPLE__)
        for (const PrefetchSpan& s : spans) {
            const int fd = ensure_fd(static_cast<size_t>(s.file_idx));
            if (fd < 0) continue;
            uint64_t off = s.offset;
            size_t rem = s.length;
            while (rem > 0) {
                const int chunk = static_cast<int>(std::min<size_t>(rem, static_cast<size_t>(INT_MAX)));
                struct radvisory ra;
                ra.ra_offset = static_cast<off_t>(off);
                ra.ra_count = chunk;
                (void) ::fcntl(fd, F_RDADVISE, &ra);
                off += static_cast<uint64_t>(chunk);
                rem -= static_cast<size_t>(chunk);
            }
            stat_spans.fetch_add(1u, std::memory_order_relaxed);
            stat_bytes.fetch_add(s.length, std::memory_order_relaxed);
        }
#elif defined(__linux__)
        const size_t pg = static_cast<size_t>(std::max<long>(::sysconf(_SC_PAGESIZE), 4096));
        for (const PrefetchSpan& s : spans) {
            const int fd = ensure_fd(static_cast<size_t>(s.file_idx));
            if (fd >= 0) {
                (void) ::posix_fadvise(fd, static_cast<off_t>(s.offset), static_cast<off_t>(s.length),
                                       POSIX_FADV_WILLNEED);
            } else if (s.addr) {
                const uintptr_t a = reinterpret_cast<uintptr_t>(s.addr) & ~(uintptr_t(pg - 1));
                const uintptr_t b = (reinterpret_cast<uintptr_t>(s.addr) + s.length + pg - 1) & ~(uintptr_t(pg - 1));
                if (b > a) (void) ::madvise(reinterpret_cast<void*>(a), b - a, MADV_WILLNEED);
            }
            stat_spans.fetch_add(1u, std::memory_order_relaxed);
            stat_bytes.fetch_add(s.length, std::memory_order_relaxed);
        }
#elif defined(_WIN32)
        const auto fn = resolve_win_prefetch_fn();
        if (fn) {
            std::vector<WinMemRangeEntry> entries;
            entries.reserve(spans.size());
            size_t total_b = 0;
            for (const PrefetchSpan& s : spans) {
                if (s.addr && s.length > 0) {
                    entries.push_back({const_cast<uint8_t*>(s.addr), s.length});
                    total_b += s.length;
                }
            }
            if (!entries.empty()) {
                (void) fn(::GetCurrentProcess(), static_cast<ULONG_PTR>(entries.size()), entries.data(), 0u);
                stat_spans.fetch_add(entries.size(), std::memory_order_relaxed);
                stat_bytes.fetch_add(total_b, std::memory_order_relaxed);
            }
        }
#endif
    }

    void run_loop() {
        for (;;) {
            Batch job;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stopping || !queue.empty(); });
                if (stopping && queue.empty()) break;
                job = std::move(queue.front());
                queue.pop_front();
                busy = true;
            }
            issue_spans(job.spans);
            stat_completed.fetch_add(1u, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(mu);
                busy = false;
                if (queue.empty()) cv_done.notify_all();
            }
        }
#if defined(__APPLE__) || defined(__linux__)
        close_fds();
#endif
    }

    void ensure_started_locked() {
        if (started.load(std::memory_order_relaxed) || stopping) return;
        started.store(true, std::memory_order_release);
        worker = std::thread([this] { run_loop(); });
    }

    void stop_worker() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stopping = true;
            queue.clear();
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
        {
            std::lock_guard<std::mutex> lk(mu);
            stopping = false;
            started.store(false, std::memory_order_release);
        }
    }
};

AsyncExpertPrefetcher::AsyncExpertPrefetcher() : impl_(std::make_unique<Impl>()) {}

AsyncExpertPrefetcher::~AsyncExpertPrefetcher() {
    stop();
}

void AsyncExpertPrefetcher::configure(std::vector<PrefetchFileView> views) {
    stop();
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->views = std::move(views);
}

bool AsyncExpertPrefetcher::resolve_slice(const uint8_t* ptr, size_t len, PrefetchSpan& out) const noexcept {
    if (!ptr || len == 0 || !impl_) return false;
    const auto& views = impl_->views;
    for (size_t i = 0; i < views.size(); ++i) {
        const PrefetchFileView& v = views[i];
        if (v.base && ptr >= v.base && len <= v.bytes &&
            static_cast<size_t>(ptr - v.base) <= v.bytes - len) {
            out.file_idx = static_cast<int>(i);
            out.offset = static_cast<uint64_t>(ptr - v.base);
            out.length = len;
            out.addr = ptr;
            return true;
        }
    }
    return false;
}

bool AsyncExpertPrefetcher::enqueue_spans(int tag_layer, std::vector<PrefetchSpan> spans) {
    if (!impl_ || spans.empty()) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->views.empty() || impl_->stopping) return false;
    impl_->ensure_started_locked();
    while (impl_->queue.size() >= Impl::kMaxQueueDepth) {
        impl_->queue.pop_front();
        impl_->stat_dropped.fetch_add(1u, std::memory_order_relaxed);
    }
    impl_->queue.push_back({tag_layer, std::move(spans)});
    impl_->stat_enqueued.fetch_add(1u, std::memory_order_relaxed);
    impl_->cv.notify_one();
    return true;
}

void AsyncExpertPrefetcher::drain() {
    if (!impl_ || !impl_->started.load(std::memory_order_acquire)) return;
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv_done.wait(lk, [&] { return impl_->queue.empty() && !impl_->busy; });
}

void AsyncExpertPrefetcher::stop() {
    if (impl_) impl_->stop_worker();
}

uint64_t AsyncExpertPrefetcher::enqueued_batches() const noexcept {
    return impl_ ? impl_->stat_enqueued.load(std::memory_order_relaxed) : 0u;
}
uint64_t AsyncExpertPrefetcher::completed_batches() const noexcept {
    return impl_ ? impl_->stat_completed.load(std::memory_order_acquire) : 0u;
}
uint64_t AsyncExpertPrefetcher::dropped_batches() const noexcept {
    return impl_ ? impl_->stat_dropped.load(std::memory_order_relaxed) : 0u;
}
uint64_t AsyncExpertPrefetcher::advised_spans() const noexcept {
    return impl_ ? impl_->stat_spans.load(std::memory_order_relaxed) : 0u;
}
uint64_t AsyncExpertPrefetcher::advised_bytes() const noexcept {
    return impl_ ? impl_->stat_bytes.load(std::memory_order_relaxed) : 0u;
}
bool AsyncExpertPrefetcher::worker_started() const noexcept {
    return impl_ && impl_->started.load(std::memory_order_acquire);
}

}  // namespace strata::poly
