#pragma once
// src/poly/win_read_ahead.hpp - Adaptive Windows prefill cold-expert read-ahead policy (#866).
//
// Pure C++ header with no Windows or CUDA headers so CUDA/HIP/Metal/SYCL builds and standalone host
// unit tests (poly_cold_budget_test) share the exact same eligibility logic.

#include <cstdint>
#include <cstring>
#include <limits>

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

}  // namespace strata::poly
