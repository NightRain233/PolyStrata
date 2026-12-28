#pragma once
// src/poly/win_read_ahead.hpp - Adaptive Windows prefill cold-expert read-ahead policy (#866).
//
// Pure C++ header with no Windows or CUDA headers so CUDA/HIP/Metal/SYCL builds and standalone host
// unit tests (poly_cold_budget_test) share the exact same eligibility logic.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace strata::poly {

enum class WinReadAheadMode {
    Off,      ///< STRATA_READ_AHEAD=0/off/false: disable load-time and prefill-time read-ahead
    Auto,     ///< unset or STRATA_READ_AHEAD=auto: load-time ON; prefill-time adaptive by host RAM
    ForceOn,  ///< STRATA_READ_AHEAD=1/on/true: force both load-time and prefill-time read-ahead
};

inline WinReadAheadMode parse_win_read_ahead_mode(const char* env_val) noexcept {
    if (!env_val || !env_val[0]) return WinReadAheadMode::Auto;
    if (std::strcmp(env_val, "0") == 0 || std::strcmp(env_val, "off") == 0 || std::strcmp(env_val, "OFF") == 0 ||
        std::strcmp(env_val, "false") == 0 || std::strcmp(env_val, "FALSE") == 0) {
        return WinReadAheadMode::Off;
    }
    if (std::strcmp(env_val, "1") == 0 || std::strcmp(env_val, "on") == 0 || std::strcmp(env_val, "ON") == 0 ||
        std::strcmp(env_val, "true") == 0 || std::strcmp(env_val, "TRUE") == 0) {
        return WinReadAheadMode::ForceOn;
    }
    return WinReadAheadMode::Auto;
}

inline bool should_win_load_read_ahead(WinReadAheadMode mode) noexcept { return mode != WinReadAheadMode::Off; }

struct WinPrefillReadAheadInput {
    WinReadAheadMode mode = WinReadAheadMode::Auto;
    bool all_cached = false;            ///< every routed expert is in VRAM
    bool pool_uncached = false;         ///< O_DIRECT / uncached pool active
    bool stage_uncached = false;        ///< uncached cold-expert staging active
    bool mapper_done = true;            ///< background load-time mapper has finished warming mmap pages
    bool host_pages_dropped = false;    ///< OS host RAM pressure forced trim/drop_pages
    bool soft_mmap = false;             ///< Windows hot-expert budget active (unkept tail not mapped by mapper_)
    bool cold_pass_warmed = false;      ///< at least one full prefill pass warmed all cold layers into Standby
    uint64_t avail_phys_bytes = 0;      ///< GlobalMemoryStatusEx().ullAvailPhys (Free + Zeroed + Standby)
    uint64_t mapped_ws_bytes = 0;       ///< conservative file-backed process WS (WorkingSetSize - PrivateUsage)
    uint64_t total_outside_bytes = 0;   ///< combined cold-expert bytes across ALL --layer-split stages
    uint64_t headroom_bytes = uint64_t(4) << 30;
};

// Decides whether per-prefill Windows sequential ReadFile() layer-ahead should run for Engine::read() / Engine::run().
//
// On memory-constrained Windows hosts (e.g. 16-24 GB RAM with a 20-30 GB model), cold experts are evicted from
// Windows Standby RAM between requests and random 32 KiB mmap faults read NVMe at ~100-350 MB/s, so sequential
// 8 MiB ReadFile() layer-ahead provides a large speedup.
//
// On RAM-sufficient Windows hosts (e.g. 48 GB RAM with ~26 GiB cold experts), all cold experts stay resident in
// the process Working Set + Windows Standby List; running ReadFile() per prefill copies ~14.5 GiB out of the OS
// file cache into throwaway 8 MiB buffers and triggers millions of extra page faults (#866).
inline bool should_win_prefill_read_ahead(const WinPrefillReadAheadInput& in) noexcept {
    if (in.all_cached || in.pool_uncached || in.stage_uncached) return false;
    if (in.mode == WinReadAheadMode::Off) return false;
    if (in.mode == WinReadAheadMode::ForceOn) return true;

    // Auto mode:
    // 1. Cold startup window before background mapper_ has warmed the mapped files.
    if (!in.mapper_done) return true;
    // 2. Host RAM pressure already forced page drops.
    if (in.host_pages_dropped) return true;
    // 3. No cold experts outside VRAM to warm.
    if (in.total_outside_bytes == 0) return false;
    // 4. If OS physical memory stats are unavailable, fall back conservatively to soft_mmap_.
    if (in.avail_phys_bytes == 0) return in.soft_mmap;

    const auto sat_add = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        return (std::numeric_limits<uint64_t>::max() - a < b) ? std::numeric_limits<uint64_t>::max() : (a + b);
    };
    const uint64_t resident_capacity = sat_add(in.avail_phys_bytes, in.mapped_ws_bytes);
    const uint64_t need = sat_add(in.total_outside_bytes, in.headroom_bytes);
    if (resident_capacity < need) return true;

    // 5. Under explicit --ram-experts-mib N on a RAM-sufficient host, soft_mmap_ is true and mapper_ only warmed
    //    the hot subset (not the unkept cold tail). Allow one sequential pass to warm the cold tail into Windows
    //    Standby RAM, then skip redundant ReadFile() on subsequent prefills while Standby fits in RAM.
    if (in.soft_mmap && !in.cold_pass_warmed) return true;

    return false;
}

inline bool win_pvm_ascii_ieq(const char* a, const char* b) noexcept {
    if (!a || !b) return false;
    while (*a && *b) {
        char ca = *a++;
        char cb = *b++;
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return *a == '\0' && *b == '\0';
}

// Opt-in Windows PrefetchVirtualMemory read-ahead bitmask (STRATA_POLY_WIN_PVM_STAGE, default OFF = 0):
//   0: off (nullptr, "", "0", "off", "false", or invalid)
//   1: batched PrefetchVirtualMemory in stage_rest() only
//   2: cross-layer non-blocking PrefetchVirtualMemory on win_cold_expert_spans(next_il) only
//   3: both ("3", "on", "true", "auto")
inline int parse_win_pvm_stage_mode(const char* env_val) noexcept {
    if (!env_val || !env_val[0]) return 0;
    if (std::strcmp(env_val, "0") == 0 || win_pvm_ascii_ieq(env_val, "off") ||
        win_pvm_ascii_ieq(env_val, "false")) {
        return 0;
    }
    if (std::strcmp(env_val, "1") == 0) return 1;
    if (std::strcmp(env_val, "2") == 0) return 2;
    if (std::strcmp(env_val, "3") == 0 || win_pvm_ascii_ieq(env_val, "on") ||
        win_pvm_ascii_ieq(env_val, "true") || win_pvm_ascii_ieq(env_val, "auto")) {
        return 3;
    }
    return 0;
}

inline bool should_win_pvm_cross_layer(int mode, bool all_cached, bool pool_uncached, bool stage_uncached,
                                       uint64_t avail_phys_bytes, uint64_t keep_floor_bytes) noexcept {
    if ((mode & 2) == 0 || all_cached || pool_uncached || stage_uncached) return false;
    if (avail_phys_bytes == 0) return false;
    constexpr uint64_t kMinFloorBytes = uint64_t(4) << 30;
    const uint64_t keep_floor = keep_floor_bytes > kMinFloorBytes ? keep_floor_bytes : kMinFloorBytes;
    return avail_phys_bytes >= keep_floor;
}

// Filter out null/zero spans, sort by ascending virtual address (tie-break by length), and coalesce
// overlapping or contiguous spans so PrefetchVirtualMemory receives minimal sequential I/O ranges.
inline void coalesce_virtual_ranges(std::vector<std::pair<const uint8_t*, size_t>>& ranges) {
    size_t keep = 0;
    for (size_t i = 0; i < ranges.size(); ++i) {
        if (ranges[i].first != nullptr && ranges[i].second > 0) {
            ranges[keep++] = ranges[i];
        }
    }
    ranges.resize(keep);
    if (ranges.size() <= 1) return;
    std::sort(ranges.begin(), ranges.end(),
              [](const std::pair<const uint8_t*, size_t>& a, const std::pair<const uint8_t*, size_t>& b) noexcept {
                  const uintptr_t pa = reinterpret_cast<uintptr_t>(a.first);
                  const uintptr_t pb = reinterpret_cast<uintptr_t>(b.first);
                  return pa != pb ? pa < pb : a.second < b.second;
              });
    size_t out = 0;
    constexpr uintptr_t kMaxAddr = std::numeric_limits<uintptr_t>::max();
    for (size_t i = 1; i < ranges.size(); ++i) {
        const uintptr_t cur_beg = reinterpret_cast<uintptr_t>(ranges[out].first);
        const size_t cur_len = ranges[out].second;
        const uintptr_t cur_end =
            (kMaxAddr - cur_beg < cur_len) ? kMaxAddr : (cur_beg + static_cast<uintptr_t>(cur_len));
        const uintptr_t nxt_beg = reinterpret_cast<uintptr_t>(ranges[i].first);
        const size_t nxt_len = ranges[i].second;
        const uintptr_t nxt_end =
            (kMaxAddr - nxt_beg < nxt_len) ? kMaxAddr : (nxt_beg + static_cast<uintptr_t>(nxt_len));
        if (nxt_beg <= cur_end) {
            if (nxt_end > cur_end) {
                ranges[out].second = static_cast<size_t>(nxt_end - cur_beg);
            }
        } else {
            ranges[++out] = ranges[i];
        }
    }
    ranges.resize(out + 1);
}

}  // namespace strata::poly
