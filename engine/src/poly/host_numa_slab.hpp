// src/poly/host_numa_slab.hpp - Lightweight Linux NUMA interleave (raw SYS_mbind, zero libnuma),
// /proc/meminfo MemAvailable query, and RLIMIT_MEMLOCK budget calculation.
// Pure C++17 header: zero heavy STL headers (<chrono>/<regex>/<filesystem>/<iostream>) and zero GPU headers.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace strata::poly {

struct HostNumaNodeMask {
    static constexpr size_t kWords = 16;
    static constexpr size_t kBitsPerWord = sizeof(unsigned long) * 8u;
    // Linux mbind(2) decrements maxnode by 1 internally, so highest node index must leave room for +2.
    static constexpr size_t kMaxSupportedNode = kWords * kBitsPerWord - 2u;

    unsigned long bits[kWords]{};
    size_t node_count = 0;
    unsigned long maxnode = 0;

    bool has_node(size_t id) const noexcept {
        if (id > kMaxSupportedNode) return false;
        return (bits[id / kBitsPerWord] & (1UL << (id % kBitsPerWord))) != 0UL;
    }
};

/// Parses a Linux sysfs node-list string such as `"0"`, `"0-1"`, `"0,2-3"`, `"0-3,5,7-8\n"`.
/// Returns an empty mask (`node_count == 0`) on null, empty, or malformed input.
inline HostNumaNodeMask parse_linux_numa_node_list(const char* text) noexcept {
    HostNumaNodeMask out{};
    if (!text) return out;

    auto is_ws = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    auto parse_u64 = [](const char*& p, uint64_t& val) noexcept -> bool {
        if (*p < '0' || *p > '9') return false;
        uint64_t acc = 0;
        while (*p >= '0' && *p <= '9') {
            const uint64_t d = static_cast<uint64_t>(*p - '0');
            if (acc > (UINT64_MAX - d) / 10u) return false;
            acc = acc * 10u + d;
            ++p;
        }
        val = acc;
        return true;
    };

    const char* p = text;
    while (*p && is_ws(*p)) ++p;
    if (!*p) return out;

    size_t highest = 0;
    bool have_any = false;
    for (;;) {
        while (*p && is_ws(*p)) ++p;
        uint64_t lo = 0;
        if (!parse_u64(p, lo)) return HostNumaNodeMask{};
        uint64_t hi = lo;
        while (*p && is_ws(*p)) ++p;
        if (*p == '-') {
            ++p;
            while (*p && is_ws(*p)) ++p;
            if (!parse_u64(p, hi) || hi < lo) return HostNumaNodeMask{};
            while (*p && is_ws(*p)) ++p;
        }
        if (lo <= HostNumaNodeMask::kMaxSupportedNode) {
            const size_t clamped_hi = static_cast<size_t>(
                std::min<uint64_t>(hi, static_cast<uint64_t>(HostNumaNodeMask::kMaxSupportedNode)));
            for (size_t id = static_cast<size_t>(lo); id <= clamped_hi; ++id) {
                const size_t w = id / HostNumaNodeMask::kBitsPerWord;
                const unsigned long bit = 1UL << (id % HostNumaNodeMask::kBitsPerWord);
                if ((out.bits[w] & bit) == 0UL) {
                    out.bits[w] |= bit;
                    ++out.node_count;
                }
                if (!have_any || id > highest) {
                    highest = id;
                    have_any = true;
                }
            }
        }
        if (*p == ',') {
            ++p;
            continue;
        }
        if (*p == '\0') break;
        return HostNumaNodeMask{};
    }

    if (out.node_count > 0) {
        out.maxnode = static_cast<unsigned long>(highest + 2u);
    }
    return out;
}

/// Process-cached online NUMA node bitmask parsed from `/sys/devices/system/node/online`.
inline const HostNumaNodeMask& host_online_numa_nodes() noexcept {
    static const HostNumaNodeMask cached = []() noexcept {
        HostNumaNodeMask mask{};
#if defined(__linux__)
        if (std::FILE* f = std::fopen("/sys/devices/system/node/online", "r")) {
            char buf[512]{};
            if (std::fgets(buf, sizeof(buf), f) != nullptr) {
                mask = parse_linux_numa_node_list(buf);
            }
            std::fclose(f);
        }
#endif
        return mask;
    }();
    return cached;
}

/// Best-effort NUMA interleaving over `[ptr, ptr + bytes)` via raw `SYS_mbind(MPOL_INTERLEAVE)`.
/// No-op returning false on non-Linux or single-node hosts; never fails allocation on EPERM/ENOSYS/EINVAL.
inline bool host_numa_interleave_range(void* ptr, size_t bytes) noexcept {
#if defined(__linux__) && defined(SYS_mbind)
    if (!ptr || bytes == 0) return false;
    const HostNumaNodeMask& mask = host_online_numa_nodes();
    if (mask.node_count < 2 || mask.maxnode < 3) return false;
    constexpr int kMpolInterleave = 3;
    const long rc = ::syscall(SYS_mbind, ptr, bytes, kMpolInterleave, mask.bits, mask.maxnode, 0UL);
    return rc == 0;
#else
    (void) ptr;
    (void) bytes;
    return false;
#endif
}

/// Pure parser for Linux `/proc/meminfo` text extracting `MemAvailable:` in bytes (0 if absent/malformed).
inline size_t parse_linux_meminfo_available_bytes(const char* text) noexcept {
    if (!text) return 0;
    constexpr const char* kKey = "MemAvailable:";
    constexpr size_t kKeyLen = 13;
    const char* p = text;
    while (*p) {
        if (std::strncmp(p, kKey, kKeyLen) == 0) {
            const char* q = p + kKeyLen;
            while (*q == ' ' || *q == '\t') ++q;
            if (*q < '0' || *q > '9') return 0;
            uint64_t kib = 0;
            while (*q >= '0' && *q <= '9') {
                const uint64_t d = static_cast<uint64_t>(*q - '0');
                if (kib > (UINT64_MAX - d) / 10u) return 0;
                kib = kib * 10u + d;
                ++q;
            }
            if (kib > static_cast<uint64_t>(~size_t(0)) / 1024u) return ~size_t(0);
            return static_cast<size_t>(kib * 1024u);
        }
        while (*p && *p != '\n') ++p;
        if (*p == '\n') ++p;
    }
    return 0;
}

/// Parses an unsigned 64-bit integer from a Linux cgroup value file (trimming ASCII whitespace).
/// Returns false on `"max"`, null, empty, negative, overflow, or trailing garbage.
inline bool parse_linux_cgroup_u64(const char* text, uint64_t& out) noexcept {
    if (!text) return false;
    const char* p = text;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p < '0' || *p > '9') return false;
    uint64_t val = 0;
    while (*p >= '0' && *p <= '9') {
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (val > (UINT64_MAX - d) / 10u) return false;
        val = val * 10u + d;
        ++p;
    }
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p != '\0') return false;
    out = val;
    return true;
}

/// Parses a `<key> <uint64>` line from a Linux cgroup `memory.stat` text buffer (returns 0 if absent/malformed).
inline uint64_t parse_linux_cgroup_stat_key(const char* text, const char* key) noexcept {
    if (!text || !key || !*key) return 0;
    const size_t klen = std::strlen(key);
    const char* p = text;
    while (*p) {
        if (std::strncmp(p, key, klen) == 0 && (p[klen] == ' ' || p[klen] == '\t')) {
            const char* q = p + klen;
            while (*q == ' ' || *q == '\t') ++q;
            if (*q < '0' || *q > '9') return 0;
            uint64_t val = 0;
            while (*q >= '0' && *q <= '9') {
                const uint64_t d = static_cast<uint64_t>(*q - '0');
                if (val > (UINT64_MAX - d) / 10u) return 0;
                val = val * 10u + d;
                ++q;
            }
            if (*q == '\0' || *q == '\n' || *q == '\r' || *q == ' ' || *q == '\t') return val;
            return 0;
        }
        while (*p && *p != '\n') ++p;
        if (*p == '\n') ++p;
    }
    return 0;
}

/// Extracts the unified cgroup v2 relative path from `/proc/self/cgroup` (`0::<path>`).
/// Returns false if absent, non-absolute, truncated, or containing `..` traversal components.
inline bool parse_linux_cgroup_v2_path(const char* proc_self_cgroup, char* out, size_t out_cap) noexcept {
    if (!proc_self_cgroup || !out || out_cap < 2) return false;
    const char* p = proc_self_cgroup;
    while (*p) {
        const char* line_end = p;
        while (*line_end && *line_end != '\n') ++line_end;
        if (static_cast<size_t>(line_end - p) >= 4u && std::strncmp(p, "0::", 3) == 0) {
            const char* s = p + 3;
            const char* e = line_end;
            while (e > s && (e[-1] == '\r' || e[-1] == ' ' || e[-1] == '\t')) --e;
            const size_t len = static_cast<size_t>(e - s);
            if (len == 0 || s[0] != '/' || len >= out_cap) return false;
            // Reject any `..` path component defensively.
            for (size_t i = 0; i < len; ++i) {
                if (s[i] == '.' && i + 1 < len && s[i + 1] == '.' &&
                    (i == 0 || s[i - 1] == '/') && (i + 2 == len || s[i + 2] == '/')) {
                    return false;
                }
            }
            std::memcpy(out, s, len);
            out[len] = '\0';
            return true;
        }
        p = *line_end ? (line_end + 1) : line_end;
    }
    return false;
}

/// Extracts the cgroup v1 `memory` controller relative path from `/proc/self/cgroup` (`<id>:...memory...:<path>`).
inline bool parse_linux_cgroup_v1_memory_path(const char* proc_self_cgroup, char* out, size_t out_cap) noexcept {
    if (!proc_self_cgroup || !out || out_cap < 2) return false;
    const char* p = proc_self_cgroup;
    while (*p) {
        const char* line_end = p;
        while (*line_end && *line_end != '\n') ++line_end;
        const char* c1 = static_cast<const char*>(std::memchr(p, ':', static_cast<size_t>(line_end - p)));
        if (c1 && c1 + 1 < line_end) {
            const char* c2 = static_cast<const char*>(
                std::memchr(c1 + 1, ':', static_cast<size_t>(line_end - (c1 + 1))));
            if (c2 && c2 > c1 + 1) {
                bool has_mem = false;
                const char* tok = c1 + 1;
                while (tok < c2) {
                    const char* comma = static_cast<const char*>(
                        std::memchr(tok, ',', static_cast<size_t>(c2 - tok)));
                    const char* tok_end = comma ? comma : c2;
                    if (static_cast<size_t>(tok_end - tok) == 6u && std::strncmp(tok, "memory", 6) == 0) {
                        has_mem = true;
                        break;
                    }
                    tok = comma ? (comma + 1) : c2;
                }
                if (has_mem) {
                    const char* s = c2 + 1;
                    const char* e = line_end;
                    while (e > s && (e[-1] == '\r' || e[-1] == ' ' || e[-1] == '\t')) --e;
                    const size_t len = static_cast<size_t>(e - s);
                    if (len == 0 || s[0] != '/' || len >= out_cap) return false;
                    for (size_t i = 0; i < len; ++i) {
                        if (s[i] == '.' && i + 1 < len && s[i + 1] == '.' &&
                            (i == 0 || s[i - 1] == '/') && (i + 2 == len || s[i + 2] == '/')) {
                            return false;
                        }
                    }
                    std::memcpy(out, s, len);
                    out[len] = '\0';
                    return true;
                }
            }
        }
        p = *line_end ? (line_end + 1) : line_end;
    }
    return false;
}

/// Computes remaining cgroup memory headroom in bytes given limit, current usage, and reclaimable file cache.
/// Returns `~size_t(0)` when unlimited (including cgroup v1 sentinel values >= 2^60).
inline constexpr size_t compute_linux_cgroup_room_bytes(bool limited, uint64_t limit_bytes,
                                                        uint64_t current_bytes,
                                                        uint64_t reclaimable_file_bytes) noexcept {
    constexpr size_t kUnlimited = ~size_t(0);
    if (!limited || limit_bytes >= (uint64_t(1) << 60)) return kUnlimited;
    const uint64_t held = (current_bytes > reclaimable_file_bytes) ? (current_bytes - reclaimable_file_bytes) : 0u;
    if (limit_bytes <= held) return 0u;
    const uint64_t diff = limit_bytes - held;
    return diff >= static_cast<uint64_t>(kUnlimited) ? kUnlimited : static_cast<size_t>(diff);
}

/// Queries the tightest Linux cgroup v2 or v1 memory headroom on the hierarchy to root.
/// Returns `~size_t(0)` when unlimited, unreadable, or non-Linux.
inline size_t host_linux_cgroup_available_ram_bytes() noexcept {
    constexpr size_t kUnlimited = ~size_t(0);
#if defined(__linux__)
    auto read_u64_file = [](const char* path, uint64_t& val) noexcept -> bool {
        std::FILE* f = std::fopen(path, "r");
        if (!f) return false;
        char buf[64]{};
        const bool ok = (std::fgets(buf, sizeof(buf), f) != nullptr) && parse_linux_cgroup_u64(buf, val);
        std::fclose(f);
        return ok;
    };
    auto read_stat_key_file = [](const char* path, const char* key) noexcept -> uint64_t {
        std::FILE* f = std::fopen(path, "r");
        if (!f) return 0;
        const size_t klen = std::strlen(key);
        char line[128]{};
        uint64_t val = 0;
        while (std::fgets(line, sizeof(line), f) != nullptr) {
            if (std::strncmp(line, key, klen) == 0 && (line[klen] == ' ' || line[klen] == '\t')) {
                val = parse_linux_cgroup_stat_key(line, key);
                break;
            }
        }
        std::fclose(f);
        return val;
    };

    char proc_cg[4096]{};
    if (std::FILE* f = std::fopen("/proc/self/cgroup", "r")) {
        const size_t nr = std::fread(proc_cg, 1, sizeof(proc_cg) - 1u, f);
        proc_cg[nr] = '\0';
        std::fclose(f);
    }

    size_t room = kUnlimited;
    char rel[512]{};

    // 1. Unified cgroup v2 hierarchy walk (/sys/fs/cgroup<rel> -> /sys/fs/cgroup).
    if (parse_linux_cgroup_v2_path(proc_cg, rel, sizeof(rel))) {
        for (;;) {
            const char* suffix = (std::strcmp(rel, "/") == 0) ? "" : rel;
            char fpath[768]{};
            uint64_t lim = 0;
            if (std::snprintf(fpath, sizeof(fpath), "/sys/fs/cgroup%s/memory.max", suffix) <
                    static_cast<int>(sizeof(fpath)) &&
                read_u64_file(fpath, lim)) {
                uint64_t cur = 0;
                if (std::snprintf(fpath, sizeof(fpath), "/sys/fs/cgroup%s/memory.current", suffix) <
                    static_cast<int>(sizeof(fpath))) {
                    (void) read_u64_file(fpath, cur);
                }
                uint64_t file_b = 0;
                if (std::snprintf(fpath, sizeof(fpath), "/sys/fs/cgroup%s/memory.stat", suffix) <
                    static_cast<int>(sizeof(fpath))) {
                    file_b = read_stat_key_file(fpath, "file");
                }
                room = std::min(room, compute_linux_cgroup_room_bytes(true, lim, cur, file_b));
            }
            if (std::strcmp(rel, "/") == 0) break;
            char* slash = std::strrchr(rel, '/');
            if (!slash || slash == rel) {
                rel[0] = '/';
                rel[1] = '\0';
            } else {
                *slash = '\0';
            }
        }
        if (room != kUnlimited) return room;
    }

    // 2. Legacy cgroup v1 memory hierarchy walk (/sys/fs/cgroup/memory<rel> -> /sys/fs/cgroup/memory).
    if (!parse_linux_cgroup_v1_memory_path(proc_cg, rel, sizeof(rel))) {
        rel[0] = '/';
        rel[1] = '\0';
    }
    for (;;) {
        const char* suffix = (std::strcmp(rel, "/") == 0) ? "" : rel;
        char fpath[768]{};
        uint64_t lim = 0;
        if (std::snprintf(fpath, sizeof(fpath), "/sys/fs/cgroup/memory%s/memory.limit_in_bytes", suffix) <
                static_cast<int>(sizeof(fpath)) &&
            read_u64_file(fpath, lim)) {
            uint64_t cur = 0;
            if (std::snprintf(fpath, sizeof(fpath), "/sys/fs/cgroup/memory%s/memory.usage_in_bytes", suffix) <
                static_cast<int>(sizeof(fpath))) {
                (void) read_u64_file(fpath, cur);
            }
            uint64_t cache_b = 0;
            if (std::snprintf(fpath, sizeof(fpath), "/sys/fs/cgroup/memory%s/memory.stat", suffix) <
                static_cast<int>(sizeof(fpath))) {
                cache_b = read_stat_key_file(fpath, "total_cache");
                if (cache_b == 0) cache_b = read_stat_key_file(fpath, "cache");
            }
            room = std::min(room, compute_linux_cgroup_room_bytes(true, lim, cur, cache_b));
        }
        if (std::strcmp(rel, "/") == 0) break;
        char* slash = std::strrchr(rel, '/');
        if (!slash || slash == rel) {
            rel[0] = '/';
            rel[1] = '\0';
        } else {
            *slash = '\0';
        }
    }
    return room;
#else
    return kUnlimited;
#endif
}

/// Reads Linux `MemAvailable:` from `/proc/meminfo` clamped by cgroup v2/v1 memory limits (0 if unreadable or non-Linux).
inline size_t host_linux_available_ram_bytes() noexcept {
#if defined(__linux__)
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256]{};
    size_t avail = 0;
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            avail = parse_linux_meminfo_available_bytes(line);
            break;
        }
    }
    std::fclose(f);
    if (avail == 0) return 0;
    const size_t cg_avail = host_linux_cgroup_available_ram_bytes();
    return std::min(avail, cg_avail);
#else
    return 0;
#endif
}

/// Pure mlock budget calculation enforcing reserve headroom, `<= 75%` of finite `RLIMIT_MEMLOCK`,
/// and `hard_cap_bytes`.
inline constexpr size_t compute_mlock_budget_bytes(bool unlimited, uint64_t rlim_cur,
                                                   size_t reserve_bytes = size_t(8) << 30,
                                                   size_t hard_cap_bytes = size_t(16) << 30) noexcept {
    if (hard_cap_bytes == 0) return 0;
    if (unlimited) return hard_cap_bytes;
    if (rlim_cur <= static_cast<uint64_t>(reserve_bytes)) return 0;
    const uint64_t after_reserve = rlim_cur - static_cast<uint64_t>(reserve_bytes);
    const uint64_t pct75 = (rlim_cur / 4u) * 3u;
    const uint64_t bounded = after_reserve < pct75 ? after_reserve : pct75;
    const uint64_t cap = static_cast<uint64_t>(hard_cap_bytes);
    return static_cast<size_t>(bounded < cap ? bounded : cap);
}

/// Queries Linux `getrlimit(RLIMIT_MEMLOCK)` and returns the safe mlock byte budget (0 on non-Linux or tight limits).
inline size_t host_linux_mlock_budget_bytes(size_t reserve_bytes = size_t(8) << 30,
                                            size_t hard_cap_bytes = size_t(16) << 30) noexcept {
#if defined(__linux__)
    struct rlimit rl{};
    if (::getrlimit(RLIMIT_MEMLOCK, &rl) != 0) return 0;
    return compute_mlock_budget_bytes(rl.rlim_cur == RLIM_INFINITY,
                                      static_cast<uint64_t>(rl.rlim_cur),
                                      reserve_bytes, hard_cap_bytes);
#else
    (void) reserve_bytes;
    (void) hard_cap_bytes;
    return 0;
#endif
}

}  // namespace strata::poly
