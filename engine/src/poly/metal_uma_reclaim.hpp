#pragma once

#include "metal_balanced_budget.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <vector>

namespace strata::poly {

// Pure high-RAM Apple Silicon Metal UMA active KV reclaim policy shared by Engine, main.cpp, and host unit tests.
constexpr size_t kMetalUmaHighRamMinReserveBytes = size_t(16) << 30;          // 16 GiB floor on >= 96 GiB UMA
constexpr uint64_t kMetalUmaHighRamReservePct = 8;                            // 8% of RAM (20.48 GiB on 256 GiB)
constexpr size_t kMetalUmaPostFinishHeadroomMarginBytes = size_t(8) << 30;    // +8 GiB floor above reserve
constexpr uint64_t kMetalUmaPostFinishHeadroomPct = 6;                        // 6% of RAM (15.36 GiB on 256 GiB)
constexpr size_t kMetalUmaPressureMinReclaimBytes = size_t(4) << 30;          // >= 4 GiB (~2x 256K slots) on pressure
constexpr size_t kMetalUmaPostFinishMinReclaimBytes = size_t(2) << 30;        // >= 2 GiB (~1x 256K slot) post-finish
constexpr uint64_t kMetalUmaSwapDeltaTriggerBytes = uint64_t(4) << 20;        // > 4 MiB swapout/swap_used growth
constexpr uint64_t kMetalUmaCompDeltaTriggerBytes = uint64_t(512) << 20;      // > 512 MiB compressor jump
constexpr uint64_t kMetalUmaCompFloorPct = 20;                                // only if compressor > 20% of RAM
constexpr uint64_t kMetalUmaCompHeadroomMarginBytes = uint64_t(16) << 30;     // comp trigger requires avail < reserve + 16 GiB
constexpr uint64_t kMetalUmaPendingFreeTtlMs = 2500;                          // XNU counter lag window (0.5-2 s)

struct MetalUmaPendingFree {
    MetalPendingFreeSnapshot snap{};
    uint64_t recorded_ms = 0;

    bool has_pending() const noexcept { return snap.has_pending(); }
    void clear() noexcept {
        snap = {};
        recorded_ms = 0;
    }
};

inline bool metal_uma_pending_is_expired(const MetalUmaPendingFree& p, uint64_t now_ms) noexcept {
    return !p.snap.has_pending() || now_ms < p.recorded_ms ||
           (now_ms - p.recorded_ms) >= kMetalUmaPendingFreeTtlMs;
}

// Resolve effective available host RAM while XNU counters lag after UMA KV frees.
// Automatically clears `p` on TTL expiry (>= 2500 ms) or once XNU has accounted for all freed bytes.
inline std::optional<uint64_t> metal_uma_pending_resolve_avail(
    std::optional<uint64_t> raw_avail,
    uint64_t total_ram_bytes,
    uint64_t memory_limit_bytes,
    const MetalVmSample& vm,
    MetalUmaPendingFree& p,
    uint64_t now_ms) noexcept {
    if (metal_uma_pending_is_expired(p, now_ms)) {
        p.clear();
        return raw_avail;
    }
    if (metal_unreclaimed_free_bytes_calc(p.snap, raw_avail, vm) == 0) {
        p.clear();
        return raw_avail;
    }
    const uint64_t cap_ram = memory_limit_bytes > 0 ? memory_limit_bytes : total_ram_bytes;
    return metal_avail_with_pending_free_calc(
        raw_avail, total_ram_bytes, cap_ram, vm, /*use_small_ram_vm=*/false, p.snap);
}

// Record newly freed wired UMA KV bytes with a fresh `(pre_avail, pre_vm, now_ms)` anchor.
// Preserves only the non-expired, still-unreclaimed remainder from `p` before re-anchoring so
// concurrent allocations on a shared host cannot ratchet stale phantom credits.
inline void metal_uma_pending_record(MetalUmaPendingFree& p,
                                     uint64_t now_ms,
                                     size_t freed_bytes,
                                     std::optional<uint64_t> pre_avail,
                                     const MetalVmSample& pre_vm) noexcept {
    size_t rem = 0;
    if (!metal_uma_pending_is_expired(p, now_ms)) {
        const uint64_t unrec = metal_unreclaimed_free_bytes_calc(p.snap, pre_avail, pre_vm);
        rem = std::min<size_t>(p.snap.freed_bytes, metal_clamp_u64_to_sz(unrec));
    }
    const size_t total = metal_sat_add_sz(rem, freed_bytes);
    if (total == 0) {
        p.clear();
        return;
    }
    p.snap = MetalPendingFreeSnapshot{total, pre_avail, pre_vm, /*pageable_freed_bytes=*/0,
                                      /*external_wired_freed_bytes=*/0};
    p.recorded_ms = now_ms;
}

// Saturatingly deduct `alloc_bytes` of newly pinned UMA allocations from `p` (clearing on TTL expiry or 0).
inline void metal_uma_pending_consume(MetalUmaPendingFree& p,
                                      uint64_t now_ms,
                                      size_t alloc_bytes) noexcept {
    if (metal_uma_pending_is_expired(p, now_ms)) {
        p.clear();
        return;
    }
    if (alloc_bytes == 0) return;
    p.snap.freed_bytes = metal_sat_sub_sz(p.snap.freed_bytes, alloc_bytes);
    if (!p.snap.has_pending()) p.clear();
}

// Compose a scoped MetalPendingFreeSnapshot when a KV-admission reclaim frees `kv_freed` bytes.
// When no outer scoped snapshot is active and persistent UMA pending-free holds non-expired credit,
// folds the still-unreclaimed remainder (`rem + kv_freed`) freshly anchored at `(pre_avail, pre_vm)`
// so `metal_host_avail_for_budget()` never loses prior post-finish credit when the scoped guard activates.
inline MetalPendingFreeSnapshot metal_uma_compose_scoped_kv_free_pending(
    const MetalPendingFreeSnapshot& scoped_base,
    const MetalUmaPendingFree& uma_pending,
    bool active_reclaim_on,
    uint64_t now_ms,
    size_t kv_freed,
    std::optional<uint64_t> pre_avail,
    const MetalVmSample& pre_vm) noexcept {
    if (!scoped_base.has_pending() && active_reclaim_on && uma_pending.has_pending()) {
        MetalUmaPendingFree tmp = uma_pending;
        metal_uma_pending_record(tmp, now_ms, kv_freed, pre_avail, pre_vm);
        return tmp.snap;
    }
    return metal_compose_pending_free_snapshot(scoped_base, kv_freed, /*pageable_freed_bytes=*/0, pre_avail, pre_vm);
}

struct MetalUmaReclaimInput {
    uint64_t total_ram_bytes = 0;
    std::optional<uint64_t> avail_bytes;
    size_t host_reserve_bytes = 0;
    size_t peak_alloc_bytes = 0;
    uint64_t swap_used_bytes = 0;
    uint64_t prev_swap_used_bytes = UINT64_MAX;
    uint64_t swapout_bytes = 0;
    uint64_t prev_swapout_bytes = UINT64_MAX;
    uint64_t compressor_bytes = 0;
    uint64_t prev_compressor_bytes = UINT64_MAX;
    uint32_t pressure_level = 0;
    bool vm_valid = true;
    bool active_reclaim_on = false;
};

struct MetalUmaReclaimBaseline {
    uint64_t swap_used_bytes = UINT64_MAX;
    uint64_t swapout_bytes = UINT64_MAX;
    uint64_t compressor_bytes = UINT64_MAX;
};

inline void metal_uma_baseline_observe(MetalUmaReclaimBaseline& base, const MetalVmSample& vm) noexcept {
    if (!vm.valid) return;
    if (base.swap_used_bytes == UINT64_MAX || vm.swap_used_bytes < base.swap_used_bytes) {
        base.swap_used_bytes = vm.swap_used_bytes;
    }
    if (base.swapout_bytes == UINT64_MAX || vm.swapout_bytes < base.swapout_bytes) {
        base.swapout_bytes = vm.swapout_bytes;
    }
    if (base.compressor_bytes == UINT64_MAX || vm.compressor_bytes < base.compressor_bytes) {
        base.compressor_bytes = vm.compressor_bytes;
    }
}

inline void metal_uma_baseline_reset(MetalUmaReclaimBaseline& base, const MetalVmSample& vm) noexcept {
    if (!vm.valid) return;
    base.swap_used_bytes = vm.swap_used_bytes;
    base.swapout_bytes = vm.swapout_bytes;
    base.compressor_bytes = vm.compressor_bytes;
}

inline MetalUmaReclaimInput make_metal_uma_reclaim_input(
    uint64_t total_ram_bytes,
    std::optional<uint64_t> avail_bytes,
    size_t host_reserve_bytes,
    size_t peak_alloc_bytes,
    const MetalVmSample& vm,
    const MetalUmaReclaimBaseline& base,
    bool active_reclaim_on) noexcept {
    MetalUmaReclaimInput in{};
    in.total_ram_bytes = total_ram_bytes;
    in.avail_bytes = avail_bytes;
    in.host_reserve_bytes = host_reserve_bytes;
    in.peak_alloc_bytes = peak_alloc_bytes;
    in.swap_used_bytes = vm.swap_used_bytes;
    in.prev_swap_used_bytes = base.swap_used_bytes;
    in.swapout_bytes = vm.swapout_bytes;
    in.prev_swapout_bytes = base.swapout_bytes;
    in.compressor_bytes = vm.compressor_bytes;
    in.prev_compressor_bytes = base.compressor_bytes;
    in.pressure_level = vm.pressure_level;
    in.vm_valid = vm.valid;
    in.active_reclaim_on = active_reclaim_on;
    return in;
}

// High-RAM UMA host reserve for KV admission: byte-identical to metal_host_reserve_for_ram_calc()
// unless active_reclaim_on is explicitly enabled on a whitelisted >= 96 GiB tier.
inline size_t metal_uma_highram_host_reserve_bytes(uint64_t total_ram_bytes,
                                                   bool active_reclaim_on) noexcept {
    if (!active_reclaim_on) return metal_host_reserve_for_ram_calc(total_ram_bytes);
    const size_t pct_reserve =
        metal_clamp_u64_to_sz(metal_pct_u64(total_ram_bytes, kMetalUmaHighRamReservePct));
    return std::max<size_t>(kMetalUmaHighRamMinReserveBytes, pct_reserve);
}

// Early-warning detector for active XNU memory pressure or positive swap/compressor growth.
// Static historical swap (zero positive delta) never triggers.
inline bool metal_uma_pressure_early_warning(const MetalUmaReclaimInput& in) noexcept {
    if (!in.active_reclaim_on) return false;
    if (in.pressure_level >= kMetalVmPressureWarn) return true;
    if (!in.vm_valid) return false;
    if (in.prev_swapout_bytes != UINT64_MAX && in.swapout_bytes > in.prev_swapout_bytes &&
        (in.swapout_bytes - in.prev_swapout_bytes) > kMetalUmaSwapDeltaTriggerBytes) {
        return true;
    }
    if (in.prev_swap_used_bytes != UINT64_MAX && in.swap_used_bytes > in.prev_swap_used_bytes &&
        (in.swap_used_bytes - in.prev_swap_used_bytes) > kMetalUmaSwapDeltaTriggerBytes) {
        return true;
    }
    const bool avail_low_for_comp =
        !in.avail_bytes ||
        *in.avail_bytes < metal_sat_add_u64(uint64_t(in.host_reserve_bytes), kMetalUmaCompHeadroomMarginBytes);
    if (avail_low_for_comp && in.prev_compressor_bytes != UINT64_MAX &&
        in.compressor_bytes > in.prev_compressor_bytes &&
        (in.compressor_bytes - in.prev_compressor_bytes) > kMetalUmaCompDeltaTriggerBytes &&
        in.total_ram_bytes > 0 &&
        in.compressor_bytes > metal_pct_u64(in.total_ram_bytes, kMetalUmaCompFloorPct)) {
        return true;
    }
    return false;
}

// Required KV bytes to reclaim before growing Metal KV buffers in metal_cover().
inline size_t metal_uma_pressure_reclaim_need_bytes(const MetalUmaReclaimInput& in) noexcept {
    if (!in.active_reclaim_on) return 0;
    size_t deficit = 0;
    if (in.avail_bytes) {
        const uint64_t want =
            metal_sat_add_u64(uint64_t(in.host_reserve_bytes), uint64_t(in.peak_alloc_bytes));
        if (*in.avail_bytes < want) {
            deficit = metal_clamp_u64_to_sz(want - *in.avail_bytes);
        }
    }
    if (metal_uma_pressure_early_warning(in)) {
        const size_t floor = std::max<size_t>(in.peak_alloc_bytes, kMetalUmaPressureMinReclaimBytes);
        return std::max<size_t>(deficit, floor);
    }
    return deficit;
}

// Post-finish high-watermark headroom margin above host_reserve: max(8 GiB, 6% of RAM).
// Keeps 8 GiB on 96-128 GiB UMA and scales to 11.52 GiB on 192 GiB and 15.36 GiB on 256 GiB.
inline size_t metal_uma_post_finish_headroom_margin_bytes(uint64_t total_ram_bytes) noexcept {
    const size_t pct_margin =
        metal_clamp_u64_to_sz(metal_pct_u64(total_ram_bytes, kMetalUmaPostFinishHeadroomPct));
    return std::max<size_t>(kMetalUmaPostFinishHeadroomMarginBytes, pct_margin);
}

// Required KV bytes to reclaim after a batch slot finishes (or when all slots go idle).
// Returns 0 whenever available RAM is above host_reserve + max(8 GiB, 6% RAM) and no pressure/swapout early
// warning is active, preserving warm multi-turn prefix caches at zero TTFT cost.
inline size_t metal_uma_post_finish_reclaim_need_bytes(const MetalUmaReclaimInput& in) noexcept {
    if (!in.active_reclaim_on) return 0;
    const uint64_t high_watermark = metal_sat_add_u64(
        uint64_t(in.host_reserve_bytes),
        uint64_t(metal_uma_post_finish_headroom_margin_bytes(in.total_ram_bytes)));
    size_t deficit = 0;
    if (in.avail_bytes && *in.avail_bytes < high_watermark) {
        deficit = metal_clamp_u64_to_sz(high_watermark - *in.avail_bytes);
    }
    if (deficit == 0 && !metal_uma_pressure_early_warning(in)) return 0;
    return std::max<size_t>(deficit, kMetalUmaPostFinishMinReclaimBytes);
}

namespace detail {
template <typename S>
inline auto slot_ul_wave_staged(const S& s, int) noexcept -> decltype(static_cast<bool>(s.ul_wave_staged)) {
    return static_cast<bool>(s.ul_wave_staged);
}
template <typename S>
inline bool slot_ul_wave_staged(const S&, long) noexcept { return false; }
}  // namespace detail

// Shared post-finish / idle UMA reclaim orchestration used by main.cpp and host unit tests.
// Defers active-seq collection until reclaim is actually needed (zero allocations on the warm-RAM fast path).
template <typename EngineT, typename ConvsT, typename SlotsT, typename OnErrorFn>
inline size_t metal_uma_try_post_finish_reclaim(EngineT& engine,
                                                ConvsT& kept,
                                                int protect_seq,
                                                const SlotsT& slots,
                                                OnErrorFn&& on_error) {
    if (!kept.multi_gpu_enabled() || !engine.metal_uma_active_kv_reclaim_on()) return 0;
    bool early_warn = false;
    const size_t need = engine.metal_uma_post_finish_reclaim_need(&early_warn);
    if (need == 0) return 0;
    std::vector<int> active_seqs;
    active_seqs.reserve(slots.size());
    for (const auto& s : slots) {
        if (s.seq >= 0 && (s.active || s.bco_lock_gen != 0 || detail::slot_ul_wave_staged(s, 0))) {
            active_seqs.push_back(s.seq);
        }
    }
    size_t freed = 0;
    try {
        freed = kept.evict_idle_gpu_for_vram(need, protect_seq, /*release_kv=*/true,
                                             /*allow_park_to_ram=*/false, active_seqs.data(),
                                             (int) active_seqs.size());
    } catch (const std::exception& e) {
        on_error(e);
    }
    if (freed > 0 || early_warn) engine.metal_uma_note_reclaim(freed, freed > 0);
    return freed;
}

}  // namespace strata::poly
