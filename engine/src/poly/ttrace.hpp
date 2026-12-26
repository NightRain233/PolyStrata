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

/// Converts Windows pagefile in-use page count and OS page size (bytes) into MiB.
inline double compute_pagefile_used_mib(uint64_t total_in_use_pages, uint64_t page_size_bytes) noexcept {
    if (total_in_use_pages == 0 || page_size_bytes == 0) return 0.0;
    return (static_cast<double>(total_in_use_pages) * static_cast<double>(page_size_bytes)) / 1048576.0;
}

/// Resolves Windows pagefile telemetry from K32EnumPageFilesW() status, count, total pages, and OS page size.
/// Returns -1.0 on API failure (or invalid page size when pagefiles exist), and 0.0 only when enum_ok && count == 0.
inline double resolve_pagefile_used_mib(bool enum_ok, uint64_t pagefile_count,
                                        uint64_t total_in_use_pages, uint64_t page_size_bytes) noexcept {
    if (!enum_ok) return -1.0;
    if (pagefile_count == 0) return 0.0;
    if (page_size_bytes == 0) return -1.0;
    return compute_pagefile_used_mib(total_in_use_pages, page_size_bytes);
}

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
    struct PageFileEnumState {
        uint64_t total_in_use_pages = 0;
        uint64_t count = 0;
        static BOOL CALLBACK cb(LPVOID ctx, PENUM_PAGE_FILE_INFORMATION pfi, LPCWSTR) noexcept {
            if (ctx && pfi) {
                auto* st = static_cast<PageFileEnumState*>(ctx);
                const uint64_t in_use = static_cast<uint64_t>(pfi->TotalInUse);
                st->total_in_use_pages =
                    (UINT64_MAX - st->total_in_use_pages < in_use) ? UINT64_MAX : (st->total_in_use_pages + in_use);
                ++st->count;
            }
            return TRUE;
        }
    };
    PageFileEnumState pf{};
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const bool ok = K32EnumPageFilesW(&PageFileEnumState::cb, &pf) != FALSE;
    out.swap_used_mib =
        resolve_pagefile_used_mib(ok, pf.count, pf.total_in_use_pages, static_cast<uint64_t>(si.dwPageSize));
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

/// Strict ASCII case-insensitive boolean env parser: accepts "1", "true", "yes", "on" only.
inline constexpr bool parse_ttrace_bool_env(const char* raw) noexcept {
    if (!raw || !*raw) return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a != '\0' && *b != '\0') {
            const char la = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a - 'A' + 'a') : *a;
            if (la != *b) return false;
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(raw, "1") || eq_ci(raw, "true") || eq_ci(raw, "yes") || eq_ci(raw, "on");
}

/// State of one acceleration / execution dispatch path at engine startup.
struct DispatchPathState {
    std::string name;
    bool active = false;
    std::string reason;
    std::string detail;
    bool is_downgrade = false;
};

/// Pure inputs for startup BCO (Batch Coalesce) dispatch path classification.
struct BcoDispatchInputs {
    bool has_batch = false;
    bool co_reads_ok = false;
    bool split_gpu = false;
    bool reads_by_layer_ok = true;
    bool warm_resume_req = false;
    bool warm_resume_active = false;
    bool chunk_req = false;
    bool chunk_active = false;
    bool chunk_blocked_by_batch_df2 = false;
    bool chunk_blocked_by_basinkv_paged = false;
    bool fuse_first_step_req = false;
    bool fuse_first_step_active = false;
};

/// Pure classification of startup BCO dispatch state and downgrades.
inline DispatchPathState evaluate_bco_dispatch(const BcoDispatchInputs& in) {
    auto join_detail = [](std::string& dst, const char* part) {
        if (!part || !*part) return;
        if (!dst.empty()) dst.push_back(',');
        dst += part;
    };
    DispatchPathState st{};
    st.name = "bco";
    const bool any_explicit_req = in.warm_resume_req || in.chunk_req || in.fuse_first_step_req;
    if (!in.has_batch) {
        st.active = false;
        st.reason = "no_batch";
        if (in.warm_resume_req) join_detail(st.detail, "warm_resume");
        if (in.chunk_req) join_detail(st.detail, "chunk");
        if (in.fuse_first_step_req) join_detail(st.detail, "fuse_first_step");
        st.is_downgrade = any_explicit_req;
        return st;
    }
    if (!in.co_reads_ok) {
        st.active = false;
        st.reason = "unsupported_topology";
        if (in.split_gpu) {
            join_detail(st.detail, "split_gpu");
        } else if (!in.reads_by_layer_ok) {
            join_detail(st.detail, "no_reads_by_layer");
        } else {
            join_detail(st.detail, "read_rows_cap");
        }
        st.is_downgrade = any_explicit_req;
        return st;
    }
    const bool chunk_eligible = !in.chunk_blocked_by_batch_df2 && !in.chunk_blocked_by_basinkv_paged;
    const bool eff_chunk_active = in.chunk_active && chunk_eligible;
    st.active = true;
    if (in.warm_resume_active || in.warm_resume_req) join_detail(st.detail, "warm_resume");
    if (eff_chunk_active) join_detail(st.detail, "chunk");
    if (in.fuse_first_step_active) join_detail(st.detail, "fuse_first_step");
    if (in.chunk_req && !chunk_eligible) {
        st.reason = in.chunk_blocked_by_batch_df2 ? "chunk_excluded_by_batch_df2"
                                                  : "chunk_excluded_by_basinkv_paged";
        st.is_downgrade = true;
    } else {
        st.reason = "ok";
    }
    return st;
}

/// Pure inputs for Metal KV CoW QSA fast-path startup classification.
struct QsaCowFastDispatchInputs {
    bool is_metal = false;
    bool kv_cow_active = false;
    bool is_apple10 = false;
    bool metal_optimize = false;
    bool a10_cow_env_req = false;
    bool a10_cow_tier_default = false;
    bool a10_cow_active = false;
    bool a10_solo_cow_active = false;
    bool a10_fast_active = false;
};

/// Pure classification of Metal KV CoW QSA fast-path tier and downgrades.
inline DispatchPathState evaluate_qsa_cow_fast_dispatch(const QsaCowFastDispatchInputs& in) {
    DispatchPathState st{};
    st.name = "qsa_cow_fast";
    if (!in.is_metal) {
        st.reason = "unsupported_backend";
        return st;
    }
    if (!in.kv_cow_active) {
        st.reason = "kv_cow_inactive";
        if (in.a10_cow_env_req) {
            st.is_downgrade = true;
            st.detail = in.is_apple10 ? "qsa_a10_cow_requested" : "not_apple10";
        }
        return st;
    }
    if (in.a10_cow_active) {
        st.active = true;
        st.reason = "ok";
        st.detail = in.a10_solo_cow_active ? "qsa_a10_cow,solo_cow" : "qsa_a10_cow";
        return st;
    }
    // Metal KV CoW is active without a dedicated fast QSA CoW kernel; using generic CoW path.
    st.active = false;
    st.detail = "generic_cow";
    const bool a10_cow_wanted = in.a10_cow_env_req || in.a10_cow_tier_default;
    if (!in.is_apple10) {
        st.reason = "not_apple10";
        st.is_downgrade = in.a10_cow_env_req;
    } else if (a10_cow_wanted) {
        if (!in.metal_optimize) {
            st.reason = "disabled_by_option";
        } else if (!in.a10_fast_active) {
            st.reason = "qsa_a10_fast_disabled";
        } else {
            st.reason = "pipeline_unavailable";
        }
        st.is_downgrade = true;
    } else {
        st.reason = "disabled_by_env";
    }
    return st;
}

/// Pure inputs for CUDA Qwen4 fused GR norm -> q8_planes startup classification.
struct GrNormQ8DispatchInputs {
    bool is_cuda = false;
    bool enabled_by_env = false;
    bool is_qwen4 = false;
    bool excluded_by_hc_fp8 = false;
    bool has_dense_tc = false;
    bool q8_tc_disabled = false;
    bool shape_ok = false;
    bool gr_scratch_ok = false;
    bool gr_scratch_deferred = false;
    int checked_gr_layers = 0;
    bool gr_up_tc_ineligible = false;
    int bad_w_up_type = 0;
    bool q_first_active = false;
    bool has_mmq = true;
    bool gr_down_ineligible = false;
    int bad_w_down_type = 0;
};

/// Pure classification of CUDA Qwen4 gr_norm_q8_fused dispatch state and downgrades.
inline DispatchPathState evaluate_gr_norm_q8_dispatch(const GrNormQ8DispatchInputs& in) {
    DispatchPathState st{};
    st.name = "gr_norm_q8_fused";
    if (!in.is_cuda) {
        st.reason = "unsupported_backend";
        return st;
    }
    if (!in.enabled_by_env) {
        st.reason = "disabled_by_env";
        return st;
    }
    if (!in.is_qwen4) {
        st.reason = "ineligible";
        st.detail = "unsupported_arch";
        st.is_downgrade = true;
        return st;
    }
    if (in.excluded_by_hc_fp8) {
        st.reason = "excluded_by_hc_fp8";
        st.is_downgrade = true;
        return st;
    }
    if (in.q8_tc_disabled) {
        st.reason = "q8_tc_disabled";
        st.is_downgrade = true;
        return st;
    }
    if (!in.has_dense_tc) {
        st.reason = "no_dense_tc";
        st.is_downgrade = true;
        return st;
    }
    if (!in.shape_ok) {
        st.reason = "ineligible";
        st.detail = "shape";
        st.is_downgrade = true;
        return st;
    }
    if (!in.gr_scratch_ok) {
        st.reason = "gr_up_tc_ineligible";
        st.detail = "no_gr_scratch";
        st.is_downgrade = true;
        return st;
    }
    if (in.gr_up_tc_ineligible) {
        st.reason = "gr_up_tc_ineligible";
        st.detail = "w_up_type=" + std::to_string(in.bad_w_up_type);
        if (in.bad_w_up_type == 1002) st.detail += ",q8_planes";
        st.is_downgrade = true;
        return st;
    }
    if (in.q_first_active) {
        st.reason = "q_first_active";
        if (!in.has_mmq) st.detail = "no_mmq";
        st.is_downgrade = true;
        return st;
    }
    if (in.gr_down_ineligible) {
        st.reason = "ineligible";
        st.detail = "w_down_type=" + std::to_string(in.bad_w_down_type);
        st.is_downgrade = true;
        return st;
    }
    if (in.checked_gr_layers <= 0) {
        st.reason = "ineligible";
        st.detail = "no_gr_layers";
        st.is_downgrade = true;
        return st;
    }
    if (in.gr_scratch_deferred) {
        st.active = false;
        st.reason = "deferred_until_prefill";
        st.detail = "buf_rows<kStageRows";
        st.is_downgrade = false;
        return st;
    }
    st.active = true;
    st.reason = "ok";
    return st;
}

/// Pure inputs for Metal startup moe_agg dispatch classification.
struct MetalMoeAggDispatchInputs {
    int total_experts = 0;
    bool supports_moe_agg = false;
    bool opt_moe_agg = false;
    bool explicit_req = false;
    bool opt_dump = false;
    bool split_gpu = false;
    bool reads_by_layer = true;
    bool mm_rows_ok = true;
    bool has_mmq = true;
    bool read_rows_gt_rows = true;
    bool all_cached = false;
};

/// Pure classification of Metal moe_agg dispatch state and downgrades.
/// Whole-layer token-aggregated streaming MoE runs on both all-cached and partial-cache Metal Macs
/// whenever the static Engine::read() admission gates hold.
inline DispatchPathState evaluate_metal_moe_agg_dispatch(const MetalMoeAggDispatchInputs& in) {
    DispatchPathState st{};
    st.name = "moe_agg";
    const bool eligible = (in.total_experts > 0 && in.supports_moe_agg);
    if (!eligible) {
        st.reason = "ineligible";
        st.is_downgrade = in.explicit_req;
    } else if (!in.opt_moe_agg) {
        st.reason = "disabled_by_option";
    } else if (in.opt_dump) {
        st.reason = "disabled_by_option";
        st.detail = "dump";
        st.is_downgrade = true;
    } else if (in.split_gpu) {
        st.reason = "split_gpu";
        st.is_downgrade = true;
    } else if (!in.reads_by_layer) {
        st.reason = "ineligible";
        st.detail = "reads_by_layer";
        st.is_downgrade = in.explicit_req;
    } else if (!in.mm_rows_ok) {
        st.reason = "ineligible";
        st.detail = "mm_rows_off";
        st.is_downgrade = in.explicit_req;
    } else if (!in.has_mmq) {
        st.reason = "ineligible";
        st.detail = "no_mmq";
        st.is_downgrade = in.explicit_req;
    } else if (!in.read_rows_gt_rows) {
        st.reason = "ineligible";
        st.detail = "read_rows_cap";
        st.is_downgrade = in.explicit_req;
    } else {
        st.active = true;
        st.reason = "ok";
        if (!in.all_cached) st.detail = "partial_cache";
    }
    return st;
}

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

/// Payload fields for a TTRACE `pin_restore` event.
/// `dur_ms` preserves pre-trim resume wall time for backward compatibility with TTRACE v1 consumers;
/// `total_dur_ms` records full restore latency including `kv_trim_ms` and pre-`copy_seq_ms`.
struct PinRestoreTrace {
    double dur_ms = 0.0;
    double total_dur_ms = 0.0;
    int64_t reused = 0;
    int64_t prompt_tokens = 0;
    double branch_ms = 0.0;
    double cut_ms = 0.0;
    bool kv_cow_hit = false;
    double queue_wait_ms = 0.0;
    double gdn_restore_ms = 0.0;
    double copy_seq_ms = 0.0;
    double kv_trim_ms = 0.0;
    std::string req_id;
};

/// Formats a compact single-line JSON payload for a TTRACE `pin_restore` event.
inline std::string format_pin_restore_json(const PinRestoreTrace& ev, int64_t ts_ms) {
    auto clean_ms = [](double v) noexcept { return (std::isfinite(v) && v > 0.0) ? v : 0.0; };
    const double dur = clean_ms(ev.dur_ms);
    const double total = clean_ms(ev.total_dur_ms);
    const double branch = clean_ms(ev.branch_ms);
    const double cut = clean_ms(ev.cut_ms);
    const double qwait = clean_ms(ev.queue_wait_ms);
    const double gdn = clean_ms(ev.gdn_restore_ms);
    const double copy_seq = clean_ms(ev.copy_seq_ms);
    const double kv_trim = clean_ms(ev.kv_trim_ms);
    constexpr const char* kFmt =
        "{\"kind\":\"pin_restore\",\"ts_ms\":%lld,\"dur_ms\":%.2f,\"total_dur_ms\":%.2f,"
        "\"reused\":%lld,\"prompt_tokens\":%lld,"
        "\"branch_ms\":%.2f,\"cut_ms\":%.2f,\"kv_cow_hit\":%d,"
        "\"queue_wait_ms\":%.2f,\"gdn_restore_ms\":%.2f,"
        "\"copy_seq_ms\":%.2f,\"kv_trim_ms\":%.2f";
    constexpr const char* kFallback =
        "{\"kind\":\"pin_restore\",\"ts_ms\":0,\"dur_ms\":0.00,\"total_dur_ms\":0.00,"
        "\"reused\":0,\"prompt_tokens\":0,"
        "\"branch_ms\":0.00,\"cut_ms\":0.00,\"kv_cow_hit\":0,"
        "\"queue_wait_ms\":0.00,\"gdn_restore_ms\":0.00,"
        "\"copy_seq_ms\":0.00,\"kv_trim_ms\":0.00";
    char buf[512];
    const int n = std::snprintf(
        buf, sizeof(buf), kFmt,
        static_cast<long long>(ts_ms), dur, total,
        static_cast<long long>(ev.reused), static_cast<long long>(ev.prompt_tokens),
        branch, cut, ev.kv_cow_hit ? 1 : 0,
        qwait, gdn, copy_seq, kv_trim);
    std::string out;
    if (n < 0) {
        out = kFallback;
    } else if (static_cast<size_t>(n) < sizeof(buf)) {
        out.assign(buf, static_cast<size_t>(n));
    } else {
        out.resize(static_cast<size_t>(n) + 1u);
        const int n2 = std::snprintf(
            &out[0], out.size(), kFmt,
            static_cast<long long>(ts_ms), dur, total,
            static_cast<long long>(ev.reused), static_cast<long long>(ev.prompt_tokens),
            branch, cut, ev.kv_cow_hit ? 1 : 0,
            qwait, gdn, copy_seq, kv_trim);
        if (n2 > 0 && static_cast<size_t>(n2) < out.size()) {
            out.resize(static_cast<size_t>(n2));
        } else {
            out = kFallback;
        }
    }
    const std::string rid = format_req_id_fields(ev.req_id);
    if (!rid.empty()) {
        out.push_back(',');
        out += rid;
    }
    out.push_back('}');
    return out;
}

}  // namespace strata::poly
