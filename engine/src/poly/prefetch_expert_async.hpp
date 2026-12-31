// src/poly/prefetch_expert_async.hpp - Cross-platform async coalesced & cross-layer predictive
// cold-expert prefetcher (macOS F_RDADVISE, Linux posix_fadvise/madvise, Windows PrefetchVirtualMemory).
//
// Improvements over synchronous opt-in prefetch_expert_pages():
//   1. Coalesces fragmented per-expert (gate, up, down) slices into sequential NVMe read-ahead spans.
//   2. Offloads OS read-ahead syscalls to a single low-priority latest-wins background worker (< 2 us
//      main-thread enqueue, zero GPU launch stall, zero thread spawned when all experts fit in VRAM).
//   3. Online CrossLayerCoActTable learns (layer il, expert e) -> layer il+1 cold-expert transitions
//      in O(n_used) time to hide next-layer SSD faults during decode and short-prompt prefill.
//   4. UMA headroom byte budget prevents page-cache pressure and swap jitter on 16-24 GiB Macs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::poly {

/// Tri-state env gate (STRATA_POLY_ASYNC_PREFETCH; default ON on macOS, OFF on Linux/Windows).
bool async_expert_prefetch_enabled() noexcept;

/// Test-only runtime override (-1 = env default, 0 = off, 1 = on).
void async_expert_prefetch_set_override(int v) noexcept;

/// Compute per-layer UMA-safe advisory byte budget from available physical RAM and reserve floor.
/// Returns 0 when available RAM is at or below reserve_floor (throttling prefetch to avoid swap).
size_t compute_uma_prefetch_budget(uint64_t avail_phys_bytes,
                                   uint64_t reserve_floor_bytes,
                                   size_t max_layer_bytes = 32ULL << 20) noexcept;

struct PrefetchFileView {
    const uint8_t* base = nullptr;
    size_t bytes = 0;
    std::string path;
};

struct PrefetchSpan {
    int file_idx = -1;
    uint64_t offset = 0;
    size_t length = 0;
    const uint8_t* addr = nullptr;
};

/// Sort raw spans by (file_idx, offset), merge gaps <= max_gap up to max_span, and stop once
/// cumulative advised bytes would exceed byte_budget (0 = unlimited).
std::vector<PrefetchSpan> coalesce_prefetch_spans(std::vector<PrefetchSpan> raw,
                                                  size_t max_gap = 131072u,
                                                  size_t max_span = 16777216u,
                                                  size_t byte_budget = 0u);

/// Lightweight online cross-layer expert co-activation lookahead table (~160 KiB for 40L x 256E).
/// Learns layer il -> layer il+1 expert transitions on the fly and ranks next-layer cold experts.
class CrossLayerCoActTable {
public:
    static constexpr int kTopK = 4;

    CrossLayerCoActTable() = default;
    void reset(int n_layers, int n_experts);
    bool ready() const noexcept { return n_layers_ > 1 && n_experts_ > 0 && !entries_.empty(); }

    /// Record co-activation between experts active at layer prev_il and experts active at prev_il + 1.
    void observe_transition(int prev_il,
                            const int32_t* prev_ids, int prev_n,
                            const int32_t* next_ids, int next_n);

    /// Rank up to `cap` cold experts for layer (cur_il + 1), combining live co-activation votes with
    /// static/historical prior counts. Experts with next_is_resident[e] != 0 are excluded.
    void predict_next_cold(int cur_il,
                           const int32_t* cur_ids, int cur_n,
                           const int64_t* next_prior, int n_experts,
                           const uint8_t* next_is_resident,
                           int cap,
                           std::vector<int32_t>& out) const;

private:
    struct Slot {
        uint16_t expert = 0xFFFFu;
        uint16_t score = 0u;
    };
    int n_layers_ = 0;
    int n_experts_ = 0;
    std::vector<Slot> entries_;
};

/// Single-thread latest-wins asynchronous OS page-cache prefetcher (pImpl hides OS/thread headers).
class AsyncExpertPrefetcher {
public:
    AsyncExpertPrefetcher();
    ~AsyncExpertPrefetcher();

    AsyncExpertPrefetcher(const AsyncExpertPrefetcher&) = delete;
    AsyncExpertPrefetcher& operator=(const AsyncExpertPrefetcher&) = delete;

    /// Snapshot mapped file views (call after GGUF views are fixed; spawns 0 threads until enqueue).
    void configure(std::vector<PrefetchFileView> views);

    /// Map a host pointer range [ptr, ptr + len) to its PrefetchFileView index and file offset.
    bool resolve_slice(const uint8_t* ptr, size_t len, PrefetchSpan& out) const noexcept;

    /// Non-blocking enqueue of coalesced spans. Drops oldest queued batch if queue depth exceeds cap.
    bool enqueue_spans(int tag_layer, std::vector<PrefetchSpan> spans);

    /// Wait until all queued batches complete (intended for deterministic unit tests).
    void drain();

    /// Explicit clean shutdown (also invoked by destructor).
    void stop();

    uint64_t enqueued_batches() const noexcept;
    uint64_t completed_batches() const noexcept;
    uint64_t dropped_batches() const noexcept;
    uint64_t advised_spans() const noexcept;
    uint64_t advised_bytes() const noexcept;
    bool worker_started() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::poly
