#pragma once
// src/poly/ttrace.hpp - Pure C++17 helpers for opt-in structured TTRACE v2 telemetry:
// JSON escaping, STRATA_TRACE_SLOW_STEP_MS parsing, req_id validation, per-window step timing
// aggregation (p95 / max / phase breakdown / host_gap_ms), process RSS + swap sampling, and
// startup dispatch_summary formatting.

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif
#ifdef _MSC_VER
#pragma comment(lib, "psapi.lib")
#endif
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace strata::poly {

/// Escapes an arbitrary byte string for safe embedding inside a JSON string literal.
inline std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (const unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

/// Parses STRATA_TRACE_SLOW_STEP_MS: returns positive threshold in milliseconds, or 0.0 (disabled)
/// for null, empty, whitespace-only, non-numeric, hex, trailing junk, NaN/Inf, or <= 0.
inline double parse_trace_slow_step_ms(const char* raw) noexcept {
    if (!raw || !*raw) return 0.0;
    const char* p = raw;
    while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (*p == '\0') return 0.0;
    // Accept strictly finite positive decimal numbers (reject hex floats, signs like '-', inf, nan).
    const char* first = p;
    if (*first == '+') ++first;
    if (!(std::isdigit(static_cast<unsigned char>(*first)) || *first == '.')) return 0.0;
    if (first[0] == '0' && (first[1] == 'x' || first[1] == 'X')) return 0.0;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(p, &end);
    if (end == p || errno == ERANGE || !std::isfinite(v) || v <= 0.0) return 0.0;
    while (*end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (*end != '\0') return 0.0;
    return v;
}

/// Strict wire-protocol req_id validator: 1..64 chars from [A-Za-z0-9._:-].
inline bool is_valid_ttrace_req_id(std::string_view raw) noexcept {
    if (raw.empty() || raw.size() > 64u) return false;
    for (const char ch : raw) {
        const unsigned char c = static_cast<unsigned char>(ch);
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                        c == '.' || c == '_' || c == ':' || c == '-';
        if (!ok) return false;
    }
    return true;
}

/// Returns a copy of `raw` if it passes is_valid_ttrace_req_id(), otherwise an empty string.
inline std::string sanitize_ttrace_req_id(std::string_view raw) {
    return is_valid_ttrace_req_id(raw) ? std::string(raw) : std::string{};
}

/// Process resident memory and system swap usage in MiB (-1.0 when unavailable).
struct ProcessMemoryMib {
    double rss_mib = -1.0;
    double swap_used_mib = -1.0;
};

/// Lightweight OS memory sample intended ONLY for decode_window flush boundaries (never per-step).
inline ProcessMemoryMib sample_process_memory_mib() noexcept {
    ProcessMemoryMib out{};
#if defined(__APPLE__)
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        out.rss_mib = static_cast<double>(info.resident_size) / 1048576.0;
    }
    struct xsw_usage xsu{};
    size_t xsu_len = sizeof(xsu);
    if (sysctlbyname("vm.swapusage", &xsu, &xsu_len, nullptr, 0) == 0) {
        out.swap_used_mib = static_cast<double>(xsu.xsu_used) / 1048576.0;
    }
#elif defined(__linux__)
    if (FILE* f = std::fopen("/proc/self/statm", "r")) {
        unsigned long size_p = 0;
        unsigned long rss_p = 0;
        if (std::fscanf(f, "%lu %lu", &size_p, &rss_p) == 2) {
            const long pg = sysconf(_SC_PAGESIZE);
            if (pg > 0) {
                out.rss_mib = (static_cast<double>(rss_p) * static_cast<double>(pg)) / 1048576.0;
            }
        }
        std::fclose(f);
    }
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        unsigned long long swap_total_kib = 0;
        unsigned long long swap_free_kib = 0;
        bool has_total = false;
        bool has_free = false;
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            if (!has_total && std::strncmp(line, "SwapTotal:", 10) == 0) {
                if (std::sscanf(line + 10, "%llu", &swap_total_kib) == 1) has_total = true;
            } else if (!has_free && std::strncmp(line, "SwapFree:", 9) == 0) {
                if (std::sscanf(line + 9, "%llu", &swap_free_kib) == 1) has_free = true;
            }
            if (has_total && has_free) break;
        }
        std::fclose(f);
        if (has_total && has_free) {
            const unsigned long long used_kib =
                swap_total_kib >= swap_free_kib ? (swap_total_kib - swap_free_kib) : 0ull;
            out.swap_used_mib = static_cast<double>(used_kib) / 1024.0;
        }
    }
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        out.rss_mib = static_cast<double>(pmc.WorkingSetSize) / 1048576.0;
    }
    MEMORYSTATUSEX mst{};
    mst.dwLength = sizeof(mst);
    if (GlobalMemoryStatusEx(&mst)) {
        const unsigned long long commit_used =
            mst.ullTotalPageFile >= mst.ullAvailPageFile ? (mst.ullTotalPageFile - mst.ullAvailPageFile) : 0ull;
        const unsigned long long phys_used =
            mst.ullTotalPhys >= mst.ullAvailPhys ? (mst.ullTotalPhys - mst.ullAvailPhys) : 0ull;
        const unsigned long long swap_spill = commit_used > phys_used ? (commit_used - phys_used) : 0ull;
        out.swap_used_mib = static_cast<double>(swap_spill) / 1048576.0;
    }
#endif
    return out;
}

/// Request-level TTRACE metadata passed from serve() into Session::generate().
struct TraceReqMeta {
    std::string req_id;
    double queue_wait_ms = 0.0;
    double copy_seq_ms = 0.0;
};

/// Single decode step timing breakdown.
struct TtraceStepSample {
    double total_ms = 0.0;   ///< wall time from previous step end (or decode open) to current step end
    double exec_ms = 0.0;    ///< wall time spent inside this step itself
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double commit_ms = 0.0;

    double host_gap_ms() const noexcept {
        const double work = std::max(0.0, draft_ms) + std::max(0.0, verify_ms) + std::max(0.0, commit_ms);
        return std::max(0.0, std::max(0.0, total_ms) - work);
    }
};

/// Per-window decode step accumulator; allocates nothing until the first observe() call.
struct TtraceDecodeWindow {
    static constexpr size_t kMaxReqIds = 64u;

    std::vector<double> step_ms;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double commit_ms = 0.0;
    int64_t steps = 0;
    std::vector<std::string> req_ids;

    void observe(const TtraceStepSample& s) {
        if (step_ms.capacity() == 0) step_ms.reserve(64u);
        step_ms.push_back(std::max(0.0, s.total_ms));
        draft_ms += std::max(0.0, s.draft_ms);
        verify_ms += std::max(0.0, s.verify_ms);
        commit_ms += std::max(0.0, s.commit_ms);
        ++steps;
    }

    void add_req_id(const std::string& id) {
        if (id.empty() || req_ids.size() >= kMaxReqIds) return;
        for (const std::string& existing : req_ids) {
            if (existing == id) return;
        }
        req_ids.push_back(id);
    }

    double step_ms_max() const noexcept {
        if (step_ms.empty()) return 0.0;
        double mx = step_ms[0];
        for (size_t i = 1; i < step_ms.size(); ++i) {
            if (step_ms[i] > mx) mx = step_ms[i];
        }
        return mx;
    }

    double step_ms_p95() const {
        const size_t n = step_ms.size();
        if (n == 0) return 0.0;
        std::vector<double> sorted = step_ms;
        std::sort(sorted.begin(), sorted.end());
        const size_t rank = static_cast<size_t>(std::ceil(0.95 * static_cast<double>(n)));
        const size_t idx = (rank > 0) ? std::min(n - 1, rank - 1) : 0u;
        return sorted[idx];
    }

    double window_host_gap_ms(double window_dur_ms) const noexcept {
        return std::max(0.0, std::max(0.0, window_dur_ms) - (draft_ms + verify_ms + commit_ms));
    }

    void reset() noexcept {
        step_ms.clear();
        draft_ms = 0.0;
        verify_ms = 0.0;
        commit_ms = 0.0;
        steps = 0;
        req_ids.clear();
    }
};

/// State of one acceleration / execution dispatch path at engine startup.
struct DispatchPathState {
    std::string name;
    bool active = false;
    std::string reason;
    std::string detail;
    bool is_downgrade = false;
};

/// Engine-wide startup dispatch summary emitted once under --trace-events / STRATA_TRACE_EVENTS=1.
struct DispatchSummary {
    std::string backend;
    std::string device;
    bool all_cached = false;
    int cached_experts = 0;
    int total_experts = 0;
    int batch_slots = 0;
    bool autotune_enabled = false;
    std::string autotune_tier;
    int gpu_cores = 0;
    int gpu_gen = 0;
    std::vector<DispatchPathState> paths;
};

/// Formats a compact single-line JSON payload for a TTRACE dispatch_summary event.
inline std::string format_dispatch_summary_json(const DispatchSummary& ds, int64_t ts_ms) {
    std::string out;
    out.reserve(1024u);
    char num[128];
    out += "{\"kind\":\"dispatch_summary\",\"ts_ms\":";
    std::snprintf(num, sizeof(num), "%lld", static_cast<long long>(ts_ms));
    out += num;
    out += ",\"backend\":\"";
    out += json_escape(ds.backend);
    out += "\",\"device\":\"";
    out += json_escape(ds.device);
    out += "\",\"all_cached\":";
    out += ds.all_cached ? "true" : "false";
    std::snprintf(num, sizeof(num),
                  ",\"cached_experts\":%d,\"total_experts\":%d,\"batch_slots\":%d",
                  ds.cached_experts, ds.total_experts, ds.batch_slots);
    out += num;
    out += ",\"autotune\":{\"enabled\":";
    out += ds.autotune_enabled ? "true" : "false";
    out += ",\"tier\":\"";
    out += json_escape(ds.autotune_tier);
    std::snprintf(num, sizeof(num), "\",\"gpu_cores\":%d,\"gpu_gen\":%d},\"paths\":{",
                  ds.gpu_cores, ds.gpu_gen);
    out += num;
    for (size_t i = 0; i < ds.paths.size(); ++i) {
        const DispatchPathState& p = ds.paths[i];
        if (i > 0) out.push_back(',');
        out.push_back('"');
        out += json_escape(p.name);
        out += "\":{\"active\":";
        out += p.active ? "true" : "false";
        out += ",\"reason\":\"";
        out += json_escape(p.reason);
        out.push_back('"');
        if (!p.detail.empty()) {
            out += ",\"detail\":\"";
            out += json_escape(p.detail);
            out.push_back('"');
        }
        out.push_back('}');
    }
    out += "},\"downgrades\":[";
    bool first_dg = true;
    for (const DispatchPathState& p : ds.paths) {
        if (!p.is_downgrade) continue;
        if (!first_dg) out.push_back(',');
        first_dg = false;
        out += "{\"path\":\"";
        out += json_escape(p.name);
        out += "\",\"reason\":\"";
        out += json_escape(p.reason);
        out.push_back('"');
        if (!p.detail.empty()) {
            out += ",\"detail\":\"";
            out += json_escape(p.detail);
            out.push_back('"');
        }
        out.push_back('}');
    }
    out += "]}";
    return out;
}

/// Formats optional JSON key/value fragments for `req_id` and `req_ids` (no leading/trailing comma).
/// When `req_id` is empty and `req_ids` contains exactly one ID, also emits `"req_id"` for single-slot convenience.
inline std::string format_req_id_fields(const std::string& req_id,
                                        const std::vector<std::string>& req_ids = {}) {
    std::string out;
    const std::string& effective_single =
        !req_id.empty() ? req_id : (req_ids.size() == 1u ? req_ids[0] : req_id);
    if (!effective_single.empty()) {
        out += "\"req_id\":\"";
        out += json_escape(effective_single);
        out.push_back('"');
    }
    if (!req_ids.empty()) {
        if (!out.empty()) out.push_back(',');
        out += "\"req_ids\":[";
        for (size_t i = 0; i < req_ids.size(); ++i) {
            if (i > 0) out.push_back(',');
            out.push_back('"');
            out += json_escape(req_ids[i]);
            out.push_back('"');
        }
        out.push_back(']');
    }
    return out;
}

}  // namespace strata::poly
