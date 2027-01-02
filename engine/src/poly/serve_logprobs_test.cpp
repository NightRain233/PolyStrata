// src/poly/serve_logprobs_test.cpp - Host-only unit tests for strata-poly --serve LP logprobs parsing & formatting.

#include "serve_logprobs.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using strata::poly::ServeLogprobsReq;
using strata::poly::format_lp_line;
using strata::poly::kMaxServeTopLogprobs;
using strata::poly::parse_allowed_ids;
using strata::poly::parse_logprobs_k;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "serve_logprobs_test:%d: FAILED: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct ParsedLpLine {
    bool ok = false;
    bool is_nan = false;
    double token_lp = 0.0;
    std::vector<std::pair<int32_t, double>> alts;
};

ParsedLpLine parse_lp_wire(const std::string& line) {
    ParsedLpLine res{};
    if (line.empty() || line.back() != '\n') return res;
    if (line == "LP nan\n") {
        res.ok = true;
        res.is_nan = true;
        return res;
    }
    std::istringstream iss(line.substr(0, line.size() - 1));
    std::string head;
    if (!(iss >> head) || head != "LP") return res;
    std::string tok_lp_s;
    if (!(iss >> tok_lp_s)) return res;
    char* end = nullptr;
    res.token_lp = std::strtod(tok_lp_s.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(res.token_lp)) return res;
    std::string item;
    while (iss >> item) {
        const size_t col = item.find(':');
        if (col == std::string::npos || col == 0 || col + 1 >= item.size()) return res;
        char* id_end = nullptr;
        const long long id_val = std::strtoll(item.substr(0, col).c_str(), &id_end, 10);
        if (!id_end || *id_end != '\0') return res;
        char* lp_end = nullptr;
        const double lp_val = std::strtod(item.substr(col + 1).c_str(), &lp_end);
        if (!lp_end || *lp_end != '\0' || !std::isfinite(lp_val)) return res;
        res.alts.emplace_back(static_cast<int32_t>(id_val), lp_val);
    }
    res.ok = true;
    return res;
}

std::vector<double> ref_log_softmax(const std::vector<float>& logits) {
    long double mx = -std::numeric_limits<long double>::infinity();
    for (float v : logits) {
        if (std::isfinite(v) && static_cast<long double>(v) > mx) mx = static_cast<long double>(v);
    }
    long double se = 0.0L;
    for (float v : logits) {
        if (std::isfinite(v)) se += std::exp(static_cast<long double>(v) - mx);
    }
    const long double lse = mx + std::log(se);
    std::vector<double> out(logits.size(), -std::numeric_limits<double>::infinity());
    for (size_t i = 0; i < logits.size(); ++i) {
        if (std::isfinite(logits[i])) {
            long double lp = static_cast<long double>(logits[i]) - lse;
            if (lp > 0.0L) lp = 0.0L;
            out[i] = static_cast<double>(lp);
        }
    }
    return out;
}

void test_parse_logprobs_k() {
    int k = -7;
    CHECK(parse_logprobs_k("0", k) && k == 0);
    CHECK(parse_logprobs_k("1", k) && k == 1);
    CHECK(parse_logprobs_k("5", k) && k == 5);
    CHECK(parse_logprobs_k("20", k) && k == 20);
    CHECK(parse_logprobs_k("21", k) && k == kMaxServeTopLogprobs);
    CHECK(parse_logprobs_k("100", k) && k == kMaxServeTopLogprobs);
    CHECK(parse_logprobs_k("2147483647", k) && k == kMaxServeTopLogprobs);

    const char* bad[] = {
        nullptr, "", "-1", "+1", " 5", "5 ", "abc", "1.5", "5abc", "2147483648", "999999999999999999999",
    };
    for (const char* s : bad) {
        int sentinel = 13;
        CHECK(!parse_logprobs_k(s, sentinel));
        CHECK(sentinel == 13);
    }
}

void test_parse_allowed_ids() {
    std::vector<int32_t> ids;
    CHECK(parse_allowed_ids("0", ids) && ids == std::vector<int32_t>({0}));
    CHECK(parse_allowed_ids("42", ids) && ids == std::vector<int32_t>({42}));
    CHECK(parse_allowed_ids("65,72,65,72,88", ids) && ids == std::vector<int32_t>({65, 72, 88}));
    CHECK(parse_allowed_ids("2147483647,0,2147483647", ids) && ids == std::vector<int32_t>({2147483647, 0}));

    const char* bad[] = {
        nullptr, "", ",", "1,", ",1", "1,,2", "-1", "+1", "1,-2", "1,+2",
        "1, 2", "1,abc", "2147483648", "1,999999999999999999999",
    };
    for (const char* s : bad) {
        ids = {7, 8, 9};
        CHECK(!parse_allowed_ids(s, ids));
        CHECK(ids.empty());
    }
}

void test_disabled_and_top0() {
    const std::vector<float> logits = {1.0f, 3.0f, 2.0f};
    {
        ServeLogprobsReq req;
        CHECK(!req.enabled());
        CHECK(format_lp_line(logits.data(), 3, 1, req).empty());
    }
    {
        ServeLogprobsReq req;
        req.top_k = 0;
        const std::string line = format_lp_line(logits.data(), 3, 1, req);
        const ParsedLpLine p = parse_lp_wire(line);
        const auto ref = ref_log_softmax(logits);
        CHECK(p.ok && !p.is_nan);
        CHECK(p.alts.empty());
        CHECK(std::fabs(p.token_lp - ref[1]) <= 1e-6);
    }
}

void test_exact_topk_ties_and_non_top1() {
    // Mix of ties and distinct logits across 64 tokens.
    std::mt19937 rng(20270102u);
    std::uniform_int_distribution<int> bucket(-8, 8);
    for (int trial = 0; trial < 8; ++trial) {
        std::vector<float> logits(64);
        for (float& x : logits) x = static_cast<float>(bucket(rng)) * 0.5f;
        const auto ref = ref_log_softmax(logits);
        std::vector<int32_t> order(logits.size());
        for (size_t i = 0; i < logits.size(); ++i) order[i] = static_cast<int32_t>(i);
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return logits[static_cast<size_t>(a)] != logits[static_cast<size_t>(b)]
                       ? logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)]
                       : a < b;
        });

        for (int k : {5, 20}) {
            // Test both top-1 chosen token and low-ranked (rank 50) sampled token.
            for (int32_t chosen : {order[0], order[50]}) {
                ServeLogprobsReq req;
                req.top_k = k;
                const std::string line = format_lp_line(logits.data(), static_cast<int>(logits.size()), chosen, req);
                const ParsedLpLine p = parse_lp_wire(line);
                CHECK(p.ok && !p.is_nan);
                CHECK(static_cast<int>(p.alts.size()) == k);
                CHECK(std::fabs(p.token_lp - ref[static_cast<size_t>(chosen)]) <= 1e-6);
                for (int j = 0; j < k; ++j) {
                    const int32_t exp_id = order[static_cast<size_t>(j)];
                    CHECK(p.alts[static_cast<size_t>(j)].first == exp_id);
                    CHECK(std::fabs(p.alts[static_cast<size_t>(j)].second - ref[static_cast<size_t>(exp_id)]) <= 1e-6);
                    if (j > 0) CHECK(p.alts[static_cast<size_t>(j - 1)].second >= p.alts[static_cast<size_t>(j)].second);
                }
            }
        }
    }

    // Manually constructed top_k > kMaxServeTopLogprobs must clamp cleanly to 20 without overrun.
    {
        std::vector<float> logits(40);
        for (int i = 0; i < 40; ++i) logits[static_cast<size_t>(i)] = static_cast<float>(i) * 0.1f;
        ServeLogprobsReq req;
        req.top_k = 99;
        const ParsedLpLine p = parse_lp_wire(format_lp_line(logits.data(), 40, 39, req));
        CHECK(p.ok && !p.is_nan);
        CHECK(static_cast<int>(p.alts.size()) == kMaxServeTopLogprobs);
        CHECK(p.alts[0].first == 39);
        CHECK(p.alts[19].first == 20);
    }
}

void test_shift_invariance_and_special_values() {
    const std::vector<float> base = {-2.5f, 0.25f, 4.0f, 1.5f, -0.75f, 4.0f};
    std::vector<float> plus = base;
    std::vector<float> minus = base;
    for (float& x : plus) x += 10000.0f;
    for (float& x : minus) x -= 10000.0f;

    ServeLogprobsReq req;
    req.top_k = 5;
    const std::string l_base = format_lp_line(base.data(), static_cast<int>(base.size()), 2, req);
    const std::string l_plus = format_lp_line(plus.data(), static_cast<int>(plus.size()), 2, req);
    const std::string l_minus = format_lp_line(minus.data(), static_cast<int>(minus.size()), 2, req);
    CHECK(l_base == l_plus);
    CHECK(l_base == l_minus);

    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();

    // -INF masked slots are valid; finite tokens remain exact.
    {
        const std::vector<float> masked = {-inf, 2.0f, -inf, 1.0f, -inf};
        const auto ref = ref_log_softmax(masked);
        const ParsedLpLine p = parse_lp_wire(format_lp_line(masked.data(), 5, 1, req));
        CHECK(p.ok && !p.is_nan);
        CHECK(p.alts.size() == 2u);
        CHECK(p.alts[0].first == 1 && std::fabs(p.alts[0].second - ref[1]) <= 1e-6);
        CHECK(p.alts[1].first == 3 && std::fabs(p.alts[1].second - ref[3]) <= 1e-6);
        CHECK(std::fabs(p.token_lp - ref[1]) <= 1e-6);

        // Chosen token at -INF -> LP nan.
        CHECK(format_lp_line(masked.data(), 5, 0, req) == "LP nan\n");
    }

    // Singleton finite token -> canonical +0.000000 (never -0.000000).
    {
        const std::vector<float> single = {-inf, 3.5f, -inf};
        CHECK(format_lp_line(single.data(), 3, 1, req) == "LP 0.000000 1:0.000000\n");
    }

    // All -INF -> LP nan.
    {
        const std::vector<float> all_ninf = {-inf, -inf, -inf};
        CHECK(format_lp_line(all_ninf.data(), 3, 0, req) == "LP nan\n");
    }

    // NaN or +INF anywhere -> LP nan.
    {
        const std::vector<float> with_nan = {1.0f, nan, 2.0f};
        CHECK(format_lp_line(with_nan.data(), 3, 0, req) == "LP nan\n");
        const std::vector<float> with_pinf = {1.0f, inf, 2.0f};
        CHECK(format_lp_line(with_pinf.data(), 3, 0, req) == "LP nan\n");
    }

    // Invalid pointer / dimensions / token range -> LP nan.
    CHECK(format_lp_line(nullptr, 5, 0, req) == "LP nan\n");
    CHECK(format_lp_line(base.data(), 0, 0, req) == "LP nan\n");
    CHECK(format_lp_line(base.data(), -3, 0, req) == "LP nan\n");
    CHECK(format_lp_line(base.data(), static_cast<int>(base.size()), -1, req) == "LP nan\n");
    CHECK(format_lp_line(base.data(), static_cast<int>(base.size()), static_cast<int>(base.size()), req) == "LP nan\n");
}

void test_allowed_and_small_vocab() {
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> logits = {1.0f, 4.0f, 2.5f, -inf, 3.0f};
    const auto ref = ref_log_softmax(logits);

    // Allowed mode: omits chosen token (1), skips out-of-range (-1, 99), skips -inf (3), deduplicates (4, 4).
    {
        ServeLogprobsReq req;
        req.top_k = 5;
        req.allowed = {4, 1, -1, 3, 99, 2, 4, 0, 2};
        const ParsedLpLine p = parse_lp_wire(format_lp_line(logits.data(), 5, 1, req));
        CHECK(p.ok && !p.is_nan);
        CHECK(std::fabs(p.token_lp - ref[1]) <= 1e-6);
        CHECK(p.alts.size() == 3u);
        CHECK(p.alts[0].first == 4 && std::fabs(p.alts[0].second - ref[4]) <= 1e-6);
        CHECK(p.alts[1].first == 2 && std::fabs(p.alts[1].second - ref[2]) <= 1e-6);
        CHECK(p.alts[2].first == 0 && std::fabs(p.alts[2].second - ref[0]) <= 1e-6);
    }

    // Allowed containing only chosen token -> no tail pairs, chosen logprob on head.
    {
        ServeLogprobsReq req;
        req.top_k = 0;
        req.allowed = {1};
        const ParsedLpLine p = parse_lp_wire(format_lp_line(logits.data(), 5, 1, req));
        CHECK(p.ok && !p.is_nan);
        CHECK(p.alts.empty());
        CHECK(std::fabs(p.token_lp - ref[1]) <= 1e-6);
    }

    // n_vocab < top_k -> emits all finite tokens cleanly.
    {
        const std::vector<float> tiny = {0.5f, 2.0f, 1.0f};
        ServeLogprobsReq req;
        req.top_k = 20;
        const ParsedLpLine p = parse_lp_wire(format_lp_line(tiny.data(), 3, 1, req));
        CHECK(p.ok && !p.is_nan);
        CHECK(p.alts.size() == 3u);
        CHECK(p.alts[0].first == 1);
        CHECK(p.alts[1].first == 2);
        CHECK(p.alts[2].first == 0);
    }
}

void test_large_allowed_dedup() {
    // M = 2000 allowed IDs with reverse-order segments and heavy duplicates (> 64 threshold) in both
    // parse_allowed_ids (O(M log M) index sort) and format_lp_line (O(M) seen-table).
    constexpr int kVocab = 1024;
    std::vector<float> logits(static_cast<size_t>(kVocab));
    for (int i = 0; i < kVocab; ++i) {
        logits[static_cast<size_t>(i)] = -4.0f + static_cast<float>(i % 73) * 0.1f;
    }
    const auto ref = ref_log_softmax(logits);

    std::vector<int32_t> raw;
    raw.reserve(2000);
    // Segment 1: reverse 500..251 (250 unique)
    for (int32_t id = 500; id >= 251; --id) raw.push_back(id);
    // Segment 2: duplicate every other element from Segment 1 in forward order (125 dups)
    for (int32_t id = 252; id <= 500; id += 2) raw.push_back(id);
    // Segment 3: 0..249 (250 unique)
    for (int32_t id = 0; id < 250; ++id) raw.push_back(id);
    // Segment 4: heavy duplicates + reverse tail 999..800 + out-of-range markers in format_lp_line later
    for (int32_t id = 999; id >= 800; --id) raw.push_back(id);
    while (raw.size() < 2000u) {
        raw.push_back(raw[raw.size() % 500u]);
    }
    CHECK(raw.size() == 2000u);

    // Build expected first-seen-order deduplicated list via independent reference.
    std::vector<int32_t> expected;
    std::vector<uint8_t> seen(static_cast<size_t>(kVocab), 0);
    for (int32_t id : raw) {
        if (!seen[static_cast<size_t>(id)]) {
            seen[static_cast<size_t>(id)] = 1;
            expected.push_back(id);
        }
    }
    CHECK(expected.size() == 700u);

    std::string wire_allowed;
    wire_allowed.reserve(raw.size() * 5u);
    for (size_t i = 0; i < raw.size(); ++i) {
        if (i > 0) wire_allowed.push_back(',');
        wire_allowed += std::to_string(raw[i]);
    }
    std::vector<int32_t> parsed;
    CHECK(parse_allowed_ids(wire_allowed.c_str(), parsed));
    CHECK(parsed == expected);

    // Also test format_lp_line directly with un-deduplicated 2000+ entries including chosen token & OOB ids.
    const int32_t chosen = 400;
    ServeLogprobsReq req;
    req.top_k = 0;
    req.allowed = raw;
    req.allowed.push_back(-5);
    req.allowed.push_back(kVocab + 7);
    const ParsedLpLine p = parse_lp_wire(format_lp_line(logits.data(), kVocab, chosen, req));
    CHECK(p.ok && !p.is_nan);
    CHECK(std::fabs(p.token_lp - ref[static_cast<size_t>(chosen)]) <= 1e-6);
    CHECK(p.alts.size() == expected.size() - 1u);   // chosen (400) omitted from tail
    size_t out_idx = 0;
    for (int32_t exp_id : expected) {
        if (exp_id == chosen) continue;
        CHECK(p.alts[out_idx].first == exp_id);
        CHECK(std::fabs(p.alts[out_idx].second - ref[static_cast<size_t>(exp_id)]) <= 1e-6);
        ++out_idx;
    }
    CHECK(out_idx == p.alts.size());
}

void test_large_realistic_vocab() {
    constexpr int kVocab = 248320;
    std::vector<float> logits(static_cast<size_t>(kVocab));
    for (int i = 0; i < kVocab; ++i) {
        // Deterministic pseudo-random spread in [-12, 6] plus clear top peaks.
        const uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ 0x9e3779b9u;
        logits[static_cast<size_t>(i)] = -12.0f + static_cast<float>(h & 0xFFFFu) * (18.0f / 65535.0f);
    }
    // Inject 25 prominent top values including an exact tie.
    const int32_t peaks[25] = {
        17, 1024, 99999, 248319, 42, 50000, 123456, 7, 200000, 150000,
        8888, 199999, 31415, 27182, 16180, 77777, 111111, 222222, 55555, 66666,
        12, 34, 56, 78, 90,
    };
    for (int r = 0; r < 25; ++r) {
        logits[static_cast<size_t>(peaks[r])] = 15.0f - static_cast<float>(r) * 0.25f;
    }
    // Exact tie between peak[2] (99999) and peak[3] (248319): smaller id (99999) must precede 248319.
    logits[248319] = logits[99999];

    const auto ref = ref_log_softmax(logits);
    std::vector<int32_t> order(static_cast<size_t>(kVocab));
    for (int i = 0; i < kVocab; ++i) order[static_cast<size_t>(i)] = i;
    std::partial_sort(order.begin(), order.begin() + 20, order.end(), [&](int32_t a, int32_t b) {
        return logits[static_cast<size_t>(a)] != logits[static_cast<size_t>(b)]
                   ? logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)]
                   : a < b;
    });

    ServeLogprobsReq req;
    req.top_k = 20;
    const int32_t chosen = 123456;
    const ParsedLpLine p = parse_lp_wire(format_lp_line(logits.data(), kVocab, chosen, req));
    CHECK(p.ok && !p.is_nan);
    CHECK(p.alts.size() == 20u);
    CHECK(std::fabs(p.token_lp - ref[static_cast<size_t>(chosen)]) <= 1e-6);
    for (int j = 0; j < 20; ++j) {
        const int32_t exp_id = order[static_cast<size_t>(j)];
        CHECK(p.alts[static_cast<size_t>(j)].first == exp_id);
        CHECK(std::fabs(p.alts[static_cast<size_t>(j)].second - ref[static_cast<size_t>(exp_id)]) <= 1e-6);
    }
}

}  // namespace

int main() {
    test_parse_logprobs_k();
    test_parse_allowed_ids();
    test_disabled_and_top0();
    test_exact_topk_ties_and_non_top1();
    test_shift_invariance_and_special_values();
    test_allowed_and_small_vocab();
    test_large_allowed_dedup();
    test_large_realistic_vocab();
    if (g_failures != 0) {
        std::fprintf(stderr, "serve_logprobs_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("serve_logprobs_test: PASS\n");
    return 0;
}
