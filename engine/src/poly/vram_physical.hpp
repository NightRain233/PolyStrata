#pragma once
// src/poly/vram_physical.hpp - --vram-physical (#579): the card's own free VRAM, for sizing.
//
// Under Windows (WDDM) cudaMemGetInfo's free figure is what is left of the OS's budget for this process, not what the
// card has: on an RTX 4060 Laptop 8 GB with the display on the iGPU, DXGI usage + cudaMemGetInfo free added up to the
// 7,188 MiB budget in every reading, while nvidia-smi read 8,188 MiB total (#579).  NVML counts the whole card.  With
// --vram-physical the engine (engine.cpp, the only file that talks to NVML) installs a reader here at load, and every
// place that sizes VRAM from a free figure passes cudaMemGetInfo's through sizing_free_bytes().  Without the flag no
// reader is installed and sizing_free_bytes() returns its argument: the default path decides exactly as before.
//
// No platform headers: strata-poly's .cpp and .cu files and every build that compiles them (CUDA, HIP, Metal, SYCL)
// include it as it is.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

namespace strata::poly {

// The card's free VRAM for the current device; false when it cannot be read (the caller keeps CUDA's figure).
using VramFreeReader = bool (*)(size_t& free_b);

inline std::atomic<VramFreeReader>& vram_physical_reader() {
    static std::atomic<VramFreeReader> reader{nullptr};
    return reader;
}

inline bool vram_physical_on() { return vram_physical_reader().load(std::memory_order_relaxed) != nullptr; }

// Which free figure sizes the VRAM: the card's when --vram-physical is on and it was read, else CUDA's.
inline size_t pick_sizing_free(bool physical, bool read_ok, size_t card_free, size_t cuda_free) {
    return physical && read_ok ? card_free : cuda_free;
}

// `cuda_free` is cudaMemGetInfo's free figure for the current device, read by the caller.  Returned as it is unless
// --vram-physical installed a reader.
inline size_t sizing_free_bytes(size_t cuda_free) {
    const VramFreeReader read = vram_physical_reader().load(std::memory_order_relaxed);
    if (read == nullptr) return cuda_free;
    size_t card_free = 0;
    const bool ok = read(card_free);
    return pick_sizing_free(true, ok, card_free, cuda_free);
}

// Clamp a queried free VRAM figure to a per-engine `--max-vram-mib` budget minus active committed usage.
// Returns `free_b` untouched when `max_vram_bytes == 0`.
inline size_t clamp_free_bytes_to_cap(size_t free_b, uint64_t max_vram_bytes, uint64_t used_bytes,
                                      uint64_t vpool_bytes = 0) noexcept {
    if (max_vram_bytes == 0) return free_b;
    const uint64_t active_used = used_bytes > vpool_bytes ? used_bytes - vpool_bytes : 0;
    const uint64_t cap_free = max_vram_bytes > active_used ? max_vram_bytes - active_used : 0;
    const size_t cap_sz =
        static_cast<size_t>(std::min<uint64_t>(cap_free, static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
    return std::min<size_t>(free_b, cap_sz);
}

// Conservative CUDA context/driver/cuBLAS overhead not captured in engine_ledger_vram_bytes() when enforcing
// `--max-vram-mib` on real CUDA hardware. Zero on non-CUDA backends, when disabled, or below 12 GiB so small
// caps/tests are not starved.
inline constexpr uint64_t max_vram_cuda_overhead_bytes(uint64_t max_vram_bytes, bool is_cuda) noexcept {
    if (!is_cuda || max_vram_bytes == 0) return 0;
    if (max_vram_bytes >= (uint64_t(24) << 30)) return uint64_t(768) << 20;
    if (max_vram_bytes >= (uint64_t(12) << 30)) return uint64_t(512) << 20;
    return 0;
}

// Effective ledger ceiling for `--max-vram-mib` after reserving CUDA runtime overhead and `reserve_bytes`.
// Returns 0 when `raw_max_vram_bytes == 0` (disabled) or when overhead + reserve exceeds the raw cap; callers
// must check `raw_max_vram_bytes > 0` so a hostile tiny cap never silently disables clamping.
inline constexpr uint64_t effective_max_vram_budget_bytes(uint64_t raw_max_vram_bytes, uint64_t reserve_bytes,
                                                          bool is_cuda) noexcept {
    if (raw_max_vram_bytes == 0) return 0;
    const uint64_t overhead = max_vram_cuda_overhead_bytes(raw_max_vram_bytes, is_cuda);
    const uint64_t after_overhead = raw_max_vram_bytes > overhead ? raw_max_vram_bytes - overhead : 0;
    return after_overhead > reserve_bytes ? after_overhead - reserve_bytes : 0;
}

// Owner-scoped `--max-vram-mib` pure-value snapshot registry so standalone CUDA helpers (DenseTc,
// GrPrefillSm120Cache, DFlash2, prefill_nvfp4_gemm, attn_flash128_v2, Qwen4/Muse optional caches) honor the active
// engine cap without callbacks, virtual dispatch, cross-locks, or mutex traffic on `--max-vram-mib 0`.
struct VramCapEntry {
    const void* owner = nullptr;
    int dev = -1;
    uint64_t eff_cap_bytes = 0;  // 0 on a registered entry means a hostile tiny cap (always clamp free to 0).
    uint64_t ledger_bytes = 0;
};

inline std::atomic<int>& vram_cap_count() noexcept {
    static std::atomic<int> count{0};
    return count;
}

inline std::mutex& vram_cap_mutex() {
    static std::mutex mu;
    return mu;
}

inline std::vector<VramCapEntry>& vram_cap_entries() {
    static std::vector<VramCapEntry> entries;
    return entries;
}

inline bool vram_cap_active() noexcept {
    return vram_cap_count().load(std::memory_order_acquire) > 0;
}

inline void update_vram_cap(const void* owner, int dev, uint64_t eff_cap_bytes, uint64_t ledger_bytes) {
    if (!owner) return;
    std::lock_guard<std::mutex> lk(vram_cap_mutex());
    auto& entries = vram_cap_entries();
    for (VramCapEntry& e : entries) {
        if (e.owner == owner) {
            e.dev = dev;
            e.eff_cap_bytes = eff_cap_bytes;
            e.ledger_bytes = ledger_bytes;
            return;
        }
    }
    entries.push_back({owner, dev, eff_cap_bytes, ledger_bytes});
    vram_cap_count().store(static_cast<int>(entries.size()), std::memory_order_release);
}

inline void adjust_vram_cap_dev(int dev, int64_t delta_bytes) {
    if (delta_bytes == 0 || !vram_cap_active()) return;
    std::lock_guard<std::mutex> lk(vram_cap_mutex());
    for (VramCapEntry& e : vram_cap_entries()) {
        if (dev >= 0 && e.dev != dev) continue;
        if (delta_bytes > 0) {
            const uint64_t inc = static_cast<uint64_t>(delta_bytes);
            e.ledger_bytes = std::numeric_limits<uint64_t>::max() - e.ledger_bytes < inc
                                 ? std::numeric_limits<uint64_t>::max()
                                 : e.ledger_bytes + inc;
        } else {
            const uint64_t dec = delta_bytes == std::numeric_limits<int64_t>::min()
                                     ? (uint64_t(1) << 63)
                                     : static_cast<uint64_t>(-delta_bytes);
            e.ledger_bytes = e.ledger_bytes > dec ? e.ledger_bytes - dec : 0;
        }
    }
}

inline void unregister_vram_cap(const void* owner) {
    if (!owner || !vram_cap_active()) return;
    std::lock_guard<std::mutex> lk(vram_cap_mutex());
    auto& entries = vram_cap_entries();
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->owner == owner) {
            entries.erase(it);
            vram_cap_count().store(static_cast<int>(entries.size()), std::memory_order_release);
            return;
        }
    }
}

inline size_t vram_cap_free_bytes(size_t free_b, int dev = -1) {
    if (!vram_cap_active()) return free_b;
    std::lock_guard<std::mutex> lk(vram_cap_mutex());
    for (const VramCapEntry& e : vram_cap_entries()) {
        if (dev >= 0 && e.dev != dev) continue;
        if (e.eff_cap_bytes == 0) return 0;
        free_b = clamp_free_bytes_to_cap(free_b, e.eff_cap_bytes, e.ledger_bytes, 0);
    }
    return free_b;
}

}  // namespace strata::poly
