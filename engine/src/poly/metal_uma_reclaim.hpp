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
constexpr size_t kMetalUmaPostFinishHeadroomMarginBytes = size_t(8) << 30;    // +8 GiB high watermark above reserve
constexpr size_t kMetalUmaPressureMinReclaimBytes = size_t(4) << 30;          // >= 4 GiB (~2x 256K slots) on pressure
constexpr size_t kMetalUmaPostFinishMinReclaimBytes = size_t(2) << 30;        // >= 2 GiB (~1x 256K slot) post-finish
constexpr uint64_t kMetalUmaSwapDeltaTriggerBytes = uint64_t(16) << 20;       // > 16 MiB swapout/swap_used growth
constexpr uint64_t kMetalUmaCompDeltaTriggerBytes = uint64_t(512) << 20;      // > 512 MiB compressor jump
constexpr uint64_t kMetalUmaCompFloorPct = 20;                                // only if compressor > 20% of RAM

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
    if (in.prev_compressor_bytes != UINT64_MAX && in.compressor_bytes > in.prev_compressor_bytes &&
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

// Required KV bytes to reclaim after a batch slot finishes (or when all slots go idle).
// Returns 0 whenever available RAM is above host_reserve + 8 GiB and no pressure/swapout early warning is active,
// preserving warm multi-turn prefix caches at zero TTFT cost.
inline size_t metal_uma_post_finish_reclaim_need_bytes(const MetalUmaReclaimInput& in) noexcept {
    if (!in.active_reclaim_on) return 0;
    const uint64_t high_watermark =
        metal_sat_add_u64(uint64_t(in.host_reserve_bytes), uint64_t(kMetalUmaPostFinishHeadroomMarginBytes));
    size_t deficit = 0;
    if (in.avail_bytes && *in.avail_bytes < high_watermark) {
        deficit = metal_clamp_u64_to_sz(high_watermark - *in.avail_bytes);
    }
    if (deficit == 0 && !metal_uma_pressure_early_warning(in)) return 0;
    return std::max<size_t>(deficit, kMetalUmaPostFinishMinReclaimBytes);
}

// Resolve effective available host RAM for post-finish UMA reclaim while XNU counters lag,
// automatically clearing `pending` once all freed bytes have been accounted for by XNU.
inline std::optional<uint64_t> metal_uma_resolve_post_finish_avail(
    std::optional<uint64_t> raw_avail,
    uint64_t total_ram_bytes,
    uint64_t memory_limit_bytes,
    const MetalVmSample& vm,
    MetalPendingFreeSnapshot& pending) noexcept {
    if (!pending.has_pending()) return raw_avail;
    if (metal_unreclaimed_free_bytes_calc(pending, raw_avail, vm) == 0) {
        pending = {};
        return raw_avail;
    }
    const uint64_t cap_ram = memory_limit_bytes > 0 ? memory_limit_bytes : total_ram_bytes;
    return metal_avail_with_pending_free_calc(
        raw_avail, total_ram_bytes, cap_ram, vm, /*use_small_ram_vm=*/false, pending);
}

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
        if (s.seq >= 0 && (s.active || s.bco_lock_gen != 0)) active_seqs.push_back(s.seq);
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
