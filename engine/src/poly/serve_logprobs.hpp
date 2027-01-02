// src/poly/serve_logprobs.hpp - Exact FP64 logprobs wire parsing and formatting for `strata-poly --serve`.
//
// Wire contract (matching upstream `engine/src/program/generate.cpp:emit_lp_line` and `serve/server_parts/openai_api.py`):
//   GEN / BGEN keys: `logprobs=K` (0..20, clamped) and optional `allowed=id0,id1,...` (deduplicated, order-preserving).
//   Output line immediately after each `T <id>` (only when `logprobs=K` is requested):
//     LP <token_lp> [id0:<lp0> id1:<lp1> ...]
//   Zero overhead on the default path when `req.enabled() == false`.
#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace strata::poly {

inline constexpr int kMaxServeTopLogprobs = 20;

struct ServeLogprobsReq {
    int top_k = -1;
    std::vector<int32_t> allowed;

    bool enabled() const noexcept { return top_k >= 0; }
    void clear() noexcept {
        top_k = -1;
        allowed.clear();
    }
};

inline bool parse_logprobs_k(const char* v, int& out_k) noexcept {
    if (!v || !std::isdigit(static_cast<unsigned char>(*v))) return false;
    errno = 0;
    char* end = nullptr;
    const long long val = std::strtoll(v, &end, 10);
    if (errno == ERANGE || end == v || *end != '\0' || val < 0 || val > INT_MAX) return false;
    out_k = static_cast<int>((std::min)(val, static_cast<long long>(kMaxServeTopLogprobs)));
    return true;
}

inline bool parse_allowed_ids(const char* v, std::vector<int32_t>& out) {
    out.clear();
    if (!v || *v == '\0') return false;
    std::vector<int32_t> raw;
    const char* p = v;
    while (true) {
        if (!std::isdigit(static_cast<unsigned char>(*p))) return false;
        errno = 0;
        char* end = nullptr;
        const long long val = std::strtoll(p, &end, 10);
        if (errno == ERANGE || end == p || val < 0 || val > (std::numeric_limits<int32_t>::max)()) return false;
        raw.push_back(static_cast<int32_t>(val));
        if (*end == '\0') break;
        if (*end != ',') return false;
        p = end + 1;
        if (*p == '\0') return false;
    }
    if (raw.empty()) return false;
    if (raw.size() <= 64u) {
        out.reserve(raw.size());
        for (const int32_t id : raw) {
            if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
        }
        return true;
    }
    // Large allowed list: O(M log M) index sort deduplicating while preserving exact first-seen order.
    std::vector<size_t> order(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&raw](size_t a, size_t b) {
        return raw[a] != raw[b] ? raw[a] < raw[b] : a < b;
    });
    std::vector<uint8_t> keep(raw.size(), 0);
    size_t uniq = 0;
    for (size_t k = 0; k < order.size(); ++k) {
        if (k == 0 || raw[order[k]] != raw[order[k - 1]]) {
            keep[order[k]] = 1;
            ++uniq;
        }
    }
    out.reserve(uniq);
    for (size_t i = 0; i < raw.size(); ++i) {
        if (keep[i]) out.push_back(raw[i]);
    }
    return true;
}

inline std::string format_lp_line(const float* logits, int n_vocab, int32_t token, const ServeLogprobsReq& req) {
    if (!req.enabled()) return {};
    if (!logits || n_vocab <= 0 || token < 0 || token >= n_vocab) return "LP nan\n";

    // Pass 1: FP64 max + finiteness validation (-inf is valid for masked slots; NaN or +inf invalidates the row).
    double mx = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) return "LP nan\n";
        const double dv = static_cast<double>(v);
        if (dv > mx) mx = dv;
    }
    if (!std::isfinite(mx) || !std::isfinite(logits[token])) return "LP nan\n";

    // Pass 2: exact FP64 log-sum-exp over finite logits.
    double se = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (std::isfinite(v)) se += std::exp(static_cast<double>(v) - mx);
    }
    if (!(se > 0.0) || !std::isfinite(se)) return "LP nan\n";
    const double lse = mx + std::log(se);

    const auto norm_lp = [lse](float v) noexcept -> double {
        double lp = static_cast<double>(v) - lse;
        if (lp > 0.0) lp = 0.0;
        if (lp == 0.0) lp = 0.0;   // canonicalize -0.0 to +0.0
        return lp;
    };

    const size_t tail_hint = req.allowed.empty()
                                 ? static_cast<size_t>(std::clamp(req.top_k, 0, kMaxServeTopLogprobs))
                                 : (std::min)(req.allowed.size(), static_cast<size_t>(n_vocab));
    std::string out;
    out.reserve(32u + tail_hint * 20u);

    char buf[128];
    int n = std::snprintf(buf, sizeof(buf), "LP %.6f", norm_lp(logits[token]));
    if (n <= 0) return "LP nan\n";
    out.append(buf, (std::min)(static_cast<size_t>(n), sizeof(buf) - 1u));

    if (!req.allowed.empty()) {
        std::vector<uint8_t> seen;
        if (req.allowed.size() > 64u) seen.assign(static_cast<size_t>(n_vocab), 0);
        for (size_t idx = 0; idx < req.allowed.size(); ++idx) {
            const int32_t id = req.allowed[idx];
            if (id == token || id < 0 || id >= n_vocab || !std::isfinite(logits[id])) continue;
            if (!seen.empty()) {
                if (seen[static_cast<size_t>(id)]) continue;
                seen[static_cast<size_t>(id)] = 1;
            } else {
                bool dup = false;
                for (size_t prev = 0; prev < idx; ++prev) {
                    if (req.allowed[prev] == id) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
            }
            n = std::snprintf(buf, sizeof(buf), " %d:%.6f", static_cast<int>(id), norm_lp(logits[id]));
            if (n > 0) out.append(buf, (std::min)(static_cast<size_t>(n), sizeof(buf) - 1u));
        }
    } else if (req.top_k > 0) {
        const int kk = (std::min)(std::clamp(req.top_k, 0, kMaxServeTopLogprobs), n_vocab);
        struct TopEntry {
            float logit;
            int32_t id;
        };
        TopEntry top[kMaxServeTopLogprobs];
        int cnt = 0;
        for (int i = 0; i < n_vocab; ++i) {
            const float v = logits[i];
            if (!std::isfinite(v)) continue;
            // Scanning i in strictly increasing order ensures smaller id wins on exact float ties.
            if (cnt == kk && !(v > top[cnt - 1].logit)) continue;
            int pos = (cnt < kk) ? cnt++ : (cnt - 1);
            while (pos > 0 && v > top[pos - 1].logit) {
                top[pos] = top[pos - 1];
                --pos;
            }
            top[pos] = TopEntry{v, static_cast<int32_t>(i)};
        }
        for (int j = 0; j < cnt; ++j) {
            n = std::snprintf(buf, sizeof(buf), " %d:%.6f", static_cast<int>(top[j].id), norm_lp(top[j].logit));
            if (n > 0) out.append(buf, (std::min)(static_cast<size_t>(n), sizeof(buf) - 1u));
        }
    }

    out.push_back('\n');
    return out;
}

inline void emit_lp_line(const float* logits, int n_vocab, int32_t token, const ServeLogprobsReq& req) {
    if (!req.enabled()) return;
    const std::string line = format_lp_line(logits, n_vocab, token, req);
    if (!line.empty()) std::fputs(line.c_str(), stdout);
}

}  // namespace strata::poly
