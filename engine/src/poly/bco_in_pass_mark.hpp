// src/poly/bco_in_pass_mark.hpp - opt-in lossless BCO in-pass mark single-pack merging policy.
#pragma once

#include "poly_env.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace strata::poly {

// Protects large BCO batches (e.g. 64x4K, all=1911) where Gate 0 measured single-pack regression,
// while covering 4x4K, 4x128K, and 16x32K steady-state decode-adjacent co-reads.
inline constexpr int kBcoInPassMarkMaxAllRows = 512;

namespace detail {

constexpr bool bco_in_pass_is_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

constexpr char bco_in_pass_ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

constexpr bool bco_in_pass_ieq_span(const char* beg, const char* end, const char* lower_lit) noexcept {
    const char* p = beg;
    const char* q = lower_lit;
    while (p < end && *q != '\0') {
        if (bco_in_pass_ascii_lower(*p) != *q) return false;
        ++p;
        ++q;
    }
    return p == end && *q == '\0';
}

}  // namespace detail

/// Tri-state opt-in parser for BCO in-pass mark merging via STRATA_POLY_IN_PASS_MARK:
/// - nullptr / "" / whitespace-only -> -1 (unset; follow backend tier default).
/// - trimmed ASCII case-insensitive "2" or "bco" -> 1 (explicitly enabled).
/// - any other non-empty value ("0", "1", "false", "off", etc.) -> 0 (explicitly disabled).
constexpr int parse_bco_in_pass_mark_tri_env(const char* v) noexcept {
    if (v == nullptr || *v == '\0') return -1;
    const char* beg = v;
    while (*beg != '\0' && detail::bco_in_pass_is_space(*beg)) ++beg;
    if (*beg == '\0') return -1;
    const char* end = beg;
    while (*end != '\0') ++end;
    while (end > beg && detail::bco_in_pass_is_space(*(end - 1))) --end;
    return (detail::bco_in_pass_ieq_span(beg, end, "2") || detail::bco_in_pass_ieq_span(beg, end, "bco")) ? 1 : 0;
}

/// Opt-in parser for BCO in-pass mark merging via STRATA_POLY_IN_PASS_MARK:
/// - unset / "" / "0" / "1" / "false" / "off" / "no" / "true" / "on" / "yes" / other -> false (default OFF).
/// - trimmed ASCII case-insensitive "2" or "bco" -> true (enables both single-seq v[0] != '0' and BCO in-pass mark).
constexpr bool parse_bco_in_pass_mark_env(const char* v) noexcept {
    return parse_bco_in_pass_mark_tri_env(v) == 1;
}

inline int bco_in_pass_mark_tri_env() noexcept {
    return parse_bco_in_pass_mark_tri_env(env::env_nonempty_str("STRATA_POLY_IN_PASS_MARK"));
}

inline bool bco_in_pass_mark_enabled() noexcept {
    return bco_in_pass_mark_tri_env() == 1;
}

/// Effective BCO in-pass mark switch: explicit STRATA_POLY_IN_PASS_MARK > Metal verified tier default.
bool bco_in_pass_mark_active() noexcept;

struct BcoInPassMarkInputs {
    bool enabled = false;
    int n_co = 0;
    int n_marks = 0;
    int all_rows = 0;
    int call_max_rows = 0;
    bool has_next = false;
    bool all_cached = false;
    bool suppress_in_pass_for_agg = false;
    bool cuda_agg_bco = false;
    bool metal_agg_bco = false;
    bool dump = false;
    bool split = false;
    bool pass = false;
    bool block_pass = false;
    bool read_groups = false;
};

constexpr bool bco_in_pass_mark_eligible(const BcoInPassMarkInputs& in) noexcept {
    return in.enabled && in.n_co > 0 && in.n_marks == 1 && in.all_rows > 0 &&
           in.all_rows <= kBcoInPassMarkMaxAllRows && in.call_max_rows > 0 &&
           in.all_rows <= in.call_max_rows && !in.has_next && in.all_cached &&
           !in.suppress_in_pass_for_agg && !in.cuda_agg_bco && !in.metal_agg_bco &&
           !in.dump && !in.split && !in.pass && !in.block_pass && !in.read_groups;
}

struct BcoPlanCall {
    int at = 0, m = 0, mark = -1, in_pass_mark = -1, in_pass_row = 0;
};

struct BcoPlanPack {
    int first = 0, n = 0, at = 0, m = 0;
};

struct BcoPlanResult {
    std::vector<BcoPlanCall> calls;
    std::vector<BcoPlanPack> packs;
};

/// Pure reference call/pack planner mirroring Engine::read()'s BCO pack-merging logic.
/// Keep in sync with the calls_/packs_ construction loops in engine/src/poly/engine.cpp.
inline BcoPlanResult plan_bco_read_packs(int lead_n, const std::vector<int>& mark_ats,
                                         const std::vector<int>& co_ns, int call_max_rows,
                                         bool allow_bco_merge, bool agg_bco_single_pack,
                                         bool lead_supports_in_pass) {
    BcoPlanResult out;
    if (call_max_rows <= 0) return out;
    const int n_marks = static_cast<int>(mark_ats.size());
    for (int at = 0, k = 0; at < lead_n;) {
        const int limit = k < n_marks ? mark_ats[static_cast<size_t>(k)] : lead_n;
        const int m = std::min(call_max_rows, limit - at);
        if (m <= 0) break;
        const bool ends = k < n_marks && at + m == mark_ats[static_cast<size_t>(k)];
        if (ends && allow_bco_merge && k + 1 == n_marks && (lead_n - at) <= call_max_rows &&
            lead_supports_in_pass) {
            out.calls.push_back({at, lead_n - at, -1, k, m});
            at = lead_n;
            ++k;
        } else {
            out.calls.push_back({at, m, ends ? k : -1, -1, 0});
            at += m;
            k += ends ? 1 : 0;
        }
    }
    int row = lead_n;
    for (int cn : co_ns) {
        for (int at = 0; at < cn;) {
            const int m = std::min(call_max_rows, cn - at);
            out.calls.push_back({row + at, m, -1, -1, 0});
            at += m;
        }
        row += cn;
    }
    const bool has_co = !co_ns.empty();
    for (size_t i = 0; i < out.calls.size(); ++i) {
        const BcoPlanCall& call = out.calls[i];
        BcoPlanPack* p = out.packs.empty() ? nullptr : &out.packs.back();
        if (has_co && !agg_bco_single_pack && p && p->m + call.m <= call_max_rows &&
            out.calls[static_cast<size_t>(p->first + p->n - 1)].mark < 0) {
            ++p->n;
            p->m += call.m;
        } else {
            out.packs.push_back({static_cast<int>(i), 1, call.at, call.m});
        }
    }
    return out;
}

}  // namespace strata::poly
