// src/poly/sampler_pen_from_test.cpp - Gate 8A-2: Standalone CPU unit tests for Sampling::penalty_from,
// penalty_last_n=-1, parse_pen_from(), and bit-for-bit full-vocab vs top-k parity across all 5 sampling/verify paths:
//   1. Sampler::pick()
//   2. Sampler::try_pick_from_topk()
//   3. Sampler::verify_leviathan() + try_verify_leviathan_from_topk()
//   4. Sampler::verify_leviathan_siblings() + try_verify_leviathan_siblings_from_topk() (both overloads)
//   5. run_solo_residual_tree16_verify() (solo_tree16_leviathan.hpp)
#define STRATA_POLY_SAMPLER_STANDALONE 1
#define STRATA_POLY_SOLO_TREE16_STANDALONE 1

#include "sampler.hpp"
#include "solo_tree16_leviathan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace strata::poly {

int most_likely(const float* logits, int n) {
    int best = 0;
    float bv = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n; ++i) {
        if (std::isfinite(logits[i]) && logits[i] > bv) {
            bv = logits[i];
            best = i;
        }
    }
    return best;
}

}  // namespace strata::poly

namespace {

using namespace strata::poly;

int g_fail = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "sampler_pen_from_test:%d: FAIL: %s\n", line, msg);
        ++g_fail;
    }
}

#define CHECK(cond) check((cond), #cond, __LINE__)

constexpr int kVocab = 512;
constexpr int kPromptLen = 100;
constexpr int kGenLen = 200;
// Disjoint token-ID ranges:
// - prompt-only tokens: [10 .. 109] (100 distinct tokens)
// - generated tokens:   [200 .. 399] (200 distinct tokens, index 100 has id=200 at distance 200 > 64)
// - unseen tokens:      [400 .. 511]
constexpr int32_t kPromptTokBase = 10;
constexpr int32_t kGenTokBase = 200;
constexpr int32_t kUnseenBase = 400;

std::vector<int32_t> make_disjoint_history() {
    std::vector<int32_t> hist;
    hist.reserve(kPromptLen + kGenLen);
    for (int i = 0; i < kPromptLen; ++i) hist.push_back(kPromptTokBase + i);
    for (int i = 0; i < kGenLen; ++i) hist.push_back(kGenTokBase + i);
    return hist;
}

/// Build an exact GPU-style TopKRow (kCap = 64) matching the top `cap` logits of `logits`.
TopKRow make_topk_row(const std::vector<float>& logits, int cap = TopKRow::kCap) {
    std::vector<std::pair<float, int32_t>> pairs;
    pairs.reserve(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) pairs.emplace_back(logits[i], static_cast<int32_t>(i));
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    TopKRow row{};
    row.count = std::min(cap, static_cast<int>(pairs.size()));
    row.flags = 0u;
    for (int i = 0; i < row.count; ++i) {
        row.ids[i] = pairs[static_cast<size_t>(i)].second;
        row.vals[i] = pairs[static_cast<size_t>(i)].first;
    }
    return row;
}

void test_penalty_window_range() {
    using Range = std::pair<size_t, size_t>;
    Sampling s{};
    s.penalty_from = 100;
    s.penalty_last_n = -1;
    CHECK(Sampler::penalty_window_range(s, 300) == Range(100, 300));
    CHECK(Sampler::penalty_window_range(s, 100) == Range(100, 100));
    // Boundary: penalty_from > history.size() must not underflow
    CHECK(Sampler::penalty_window_range(s, 50) == Range(50, 50));

    // Positive penalty_last_n = 64: caps window to last 64 tokens within [penalty_from, hist_len)
    s.penalty_last_n = 64;
    CHECK(Sampler::penalty_window_range(s, 300) == Range(236, 300));
    // When avail (20) < penalty_last_n (64), must clamp at penalty_from (never cross into prompt!)
    CHECK(Sampler::penalty_window_range(s, 120) == Range(100, 120));

    // penalty_last_n = 0 disables penalty window completely
    s.penalty_last_n = 0;
    CHECK(Sampler::penalty_window_range(s, 300) == Range(300, 300));
}

void test_parse_pen_from() {
    int64_t val = -1;
    CHECK(parse_pen_from("0", val) && val == 0);
    CHECK(parse_pen_from("100", val) && val == 100);
    CHECK(parse_pen_from("999999999", val) && val == 999999999);

    const char* bad_inputs[] = {
        nullptr, "", "-1", "-5", "+10", " 10", "10 ", "abc", "100abc",
        "12.3", "99999999999999999999999999",
    };
    for (const char* bad : bad_inputs) {
        int64_t out = 777;
        CHECK(!parse_pen_from(bad, out));
        CHECK(out == 777);
    }
}

void test_exact_present_penalty_pick_and_topk() {
    const std::vector<int32_t> hist = make_disjoint_history();
    CHECK(hist.size() == static_cast<size_t>(kPromptLen + kGenLen));

    Sampler sp_full;
    Sampler sp_topk;

    Sampling s{};
    s.temperature = 0.0f;  // greedy argmax after penalties lets us bracket exact penalty values
    s.top_k = 20;
    s.penalty_from = kPromptLen;
    s.penalty_last_n = -1;
    s.penalty_present = 1.5f;

    const float base = 10.0f;
    const float eps = 1e-4f;
    const int32_t unseen = kUnseenBase;

    // 1. Prompt-only tokens (index 0, index 50, index 99 right before boundary) MUST receive exact 0.0 penalty.
    for (int idx : {0, 50, kPromptLen - 1}) {
        const int32_t ptok = hist[static_cast<size_t>(idx)];
        std::vector<float> logits(kVocab, -20.0f);
        logits[static_cast<size_t>(unseen)] = base;
        logits[static_cast<size_t>(ptok)] = base + eps;
        const TopKRow tk = make_topk_row(logits);

        std::mt19937_64 r1(1), r2(1);
        const int got_full = sp_full.pick(logits.data(), kVocab, s, hist, r1);
        int32_t got_topk = -1;
        CHECK(sp_topk.try_pick_from_topk(tk, kVocab, s, hist, r2, got_topk));
        CHECK(got_full == ptok);
        CHECK(got_topk == ptok);

        // And with base - eps, unseen wins (confirming zero positive boost too)
        logits[static_cast<size_t>(ptok)] = base - eps;
        const TopKRow tk2 = make_topk_row(logits);
        CHECK(sp_full.pick(logits.data(), kVocab, s, hist, r1) == unseen);
        CHECK(sp_topk.try_pick_from_topk(tk2, kVocab, s, hist, r2, got_topk));
        CHECK(got_topk == unseen);
    }

    // 2. ALL 200 generated tokens (including index 100 at distance 200 > 64 and index 299 at distance 1)
    //    MUST receive exact -1.5 penalty on BOTH full-vocab and topk fast path.
    for (int g = 0; g < kGenLen; ++g) {
        const int32_t gtok = hist[static_cast<size_t>(kPromptLen + g)];
        std::vector<float> logits(kVocab, -20.0f);
        logits[static_cast<size_t>(unseen)] = base;
        // Below threshold: (base + 1.5 - eps) - 1.5 = base - eps < base -> unseen must win
        logits[static_cast<size_t>(gtok)] = base + 1.5f - eps;
        TopKRow tk = make_topk_row(logits);
        std::mt19937_64 r1(10 + static_cast<uint64_t>(g)), r2(10 + static_cast<uint64_t>(g));
        const int below_full = sp_full.pick(logits.data(), kVocab, s, hist, r1);
        int32_t below_topk = -1;
        CHECK(sp_topk.try_pick_from_topk(tk, kVocab, s, hist, r2, below_topk));
        CHECK(below_full == unseen);
        CHECK(below_topk == unseen);

        // Above threshold: (base + 1.5 + eps) - 1.5 = base + eps > base -> gtok must win
        logits[static_cast<size_t>(gtok)] = base + 1.5f + eps;
        tk = make_topk_row(logits);
        const int above_full = sp_full.pick(logits.data(), kVocab, s, hist, r1);
        int32_t above_topk = -1;
        CHECK(sp_topk.try_pick_from_topk(tk, kVocab, s, hist, r2, above_topk));
        CHECK(above_full == gtok);
        CHECK(above_topk == gtok);
    }

    // 3. Stochastic T > 0 bit-for-bit parity between pick() and try_pick_from_topk(),
    //    AND verify identical draws against a synthetic reference where prompt tokens are omitted from history.
    Sampling stoch = s;
    stoch.temperature = 0.8f;
    stoch.top_p = 0.95f;
    stoch.top_k = 20;

    std::vector<float> logits(kVocab, -10.0f);
    // Put top-20 contenders across prompt tokens, distant gen token (idx 100), recent gen token (idx 299), and unseen.
    for (int i = 0; i < 6; ++i) logits[static_cast<size_t>(kPromptTokBase + i)] = 6.0f - 0.1f * i;
    for (int i = 0; i < 6; ++i) logits[static_cast<size_t>(kGenTokBase + i)] = 6.2f - 0.1f * i;       // dist 200..195
    for (int i = 0; i < 6; ++i) logits[static_cast<size_t>(kGenTokBase + 194 + i)] = 6.1f - 0.1f * i; // dist 6..1
    for (int i = 0; i < 6; ++i) logits[static_cast<size_t>(kUnseenBase + i)] = 5.5f - 0.1f * i;
    const TopKRow tk = make_topk_row(logits);

    // Reference history containing ONLY generated tokens with penalty_from = 0
    std::vector<int32_t> gen_only(hist.begin() + kPromptLen, hist.end());
    Sampling ref_s = stoch;
    ref_s.penalty_from = 0;

    std::mt19937_64 r_full(4242), r_topk(4242), r_ref(4242);
    Sampler sp_ref;
    for (int step = 0; step < 64; ++step) {
        const int t_full = sp_full.pick(logits.data(), kVocab, stoch, hist, r_full);
        int32_t t_topk = -1;
        CHECK(sp_topk.try_pick_from_topk(tk, kVocab, stoch, hist, r_topk, t_topk));
        const int t_ref = sp_ref.pick(logits.data(), kVocab, ref_s, gen_only, r_ref);
        CHECK(t_full == t_topk);
        CHECK(t_full == t_ref);
        CHECK(r_full == r_topk);
        CHECK(r_full == r_ref);
    }
}

void test_repeat_freq_and_window_boundaries() {
    // History: prompt [10, 10, 10, 10] (4 repeats of token 10), then generated [200, 200, 201, ..., 263] (65 tokens).
    std::vector<int32_t> hist = {10, 10, 10, 10};
    hist.push_back(200);
    hist.push_back(200);
    for (int i = 1; i <= 63; ++i) hist.push_back(200 + i);
    // hist.size() == 69; prompt_len = 4; gen = [4..68] (65 generated tokens).
    // Token 200 appears at indices 4 and 5 (distance 65 and 64 from end).
    const size_t prompt_len = 4;
    const int32_t unseen = 450;
    const float eps = 1e-4f;

    Sampler sp_full, sp_topk;

    // A. penalty_freq + penalty_repeat + penalty_present with penalty_last_n = -1:
    //    - prompt token 10 (appeared 4x in prompt) receives 0.0 penalty.
    //    - generated token 200 (appeared 2x in gen) with positive logit L=8.0:
    //        after repeat=2.0 -> 8.0 / 2.0 = 4.0; after freq=0.5*2 + present=1.0 -> 4.0 - 2.0 = 2.0.
    //    - generated token 201 (appeared 1x in gen) with negative logit L=-2.0:
    //        after repeat=2.0 -> -2.0 * 2.0 = -4.0; after freq=0.5*1 + present=1.0 -> -4.0 - 1.5 = -5.5.
    {
        Sampling s{};
        s.temperature = 0.0f;
        s.top_k = 20;
        s.penalty_from = prompt_len;
        s.penalty_last_n = -1;
        s.penalty_repeat = 2.0f;
        s.penalty_freq = 0.5f;
        s.penalty_present = 1.0f;

        // Prompt token 10 must be unpenalized
        std::vector<float> logits(kVocab, -20.0f);
        logits[static_cast<size_t>(unseen)] = 8.0f;
        logits[10] = 8.0f + eps;
        TopKRow tk = make_topk_row(logits);
        std::mt19937_64 r1(1), r2(1);
        int32_t t_topk = -1;
        CHECK(sp_full.pick(logits.data(), kVocab, s, hist, r1) == 10);
        CHECK(sp_topk.try_pick_from_topk(tk, kVocab, s, hist, r2, t_topk) && t_topk == 10);

        // Positive logit gen token 200 (2 occurrences): penalized logit = 2.0
        std::fill(logits.begin(), logits.end(), -20.0f);
        logits[200] = 8.0f;
        logits[static_cast<size_t>(unseen)] = 2.0f + eps;
        tk = make_topk_row(logits);
        CHECK(sp_full.pick(logits.data(), kVocab, s, hist, r1) == unseen);
        CHECK(sp_topk.try_pick_from_topk(tk, kVocab, s, hist, r2, t_topk) && t_topk == unseen);

        logits[static_cast<size_t>(unseen)] = 2.0f - eps;
        tk = make_topk_row(logits);
        CHECK(sp_full.pick(logits.data(), kVocab, s, hist, r1) == 200);
        CHECK(sp_topk.try_pick_from_topk(tk, kVocab, s, hist, r2, t_topk) && t_topk == 200);

        // Negative logit gen token 201 (1 occurrence): penalized logit = -5.5
        std::fill(logits.begin(), logits.end(), -20.0f);
        logits[201] = -2.0f;
        logits[static_cast<size_t>(unseen)] = -5.5f + eps;
        tk = make_topk_row(logits);
        CHECK(sp_full.pick(logits.data(), kVocab, s, hist, r1) == unseen);
        CHECK(sp_topk.try_pick_from_topk(tk, kVocab, s, hist, r2, t_topk) && t_topk == unseen);

        logits[static_cast<size_t>(unseen)] = -5.5f - eps;
        tk = make_topk_row(logits);
        CHECK(sp_full.pick(logits.data(), kVocab, s, hist, r1) == 201);
        CHECK(sp_topk.try_pick_from_topk(tk, kVocab, s, hist, r2, t_topk) && t_topk == 201);
    }

    // B. Positive penalty_last_n = 64:
    //    - index 4 (distance 65) falls OUTSIDE last-64 window, index 5 (distance 64) falls INSIDE!
    //    - So token 200 has count=1 (not 2!), penalized logit with freq=0.5, present=1.0: 8.0 - 1.5 = 6.5.
    {
        Sampling s{};
        s.temperature = 0.0f;
        s.top_k = 20;
        s.penalty_from = prompt_len;
        s.penalty_last_n = 64;
        s.penalty_freq = 0.5f;
        s.penalty_present = 1.0f;

        std::vector<float> logits(kVocab, -20.0f);
        logits[200] = 8.0f;
        logits[static_cast<size_t>(unseen)] = 6.5f + eps;
        TopKRow tk = make_topk_row(logits);
        std::mt19937_64 r1(2), r2(2);
        int32_t t_topk = -1;
        CHECK(sp_full.pick(logits.data(), kVocab, s, hist, r1) == unseen);
        CHECK(sp_topk.try_pick_from_topk(tk, kVocab, s, hist, r2, t_topk) && t_topk == unseen);

        logits[static_cast<size_t>(unseen)] = 6.5f - eps;
        tk = make_topk_row(logits);
        CHECK(sp_full.pick(logits.data(), kVocab, s, hist, r1) == 200);
        CHECK(sp_topk.try_pick_from_topk(tk, kVocab, s, hist, r2, t_topk) && t_topk == 200);
    }

    // C. penalty_last_n = 0 disables penalties completely (even generated tokens unpenalized)
    {
        Sampling s{};
        s.temperature = 0.0f;
        s.top_k = 20;
        s.penalty_from = prompt_len;
        s.penalty_last_n = 0;
        s.penalty_present = 5.0f;

        std::vector<float> logits(kVocab, -20.0f);
        logits[200] = 8.0f + eps;
        logits[static_cast<size_t>(unseen)] = 8.0f;
        TopKRow tk = make_topk_row(logits);
        std::mt19937_64 r1(3), r2(3);
        int32_t t_topk = -1;
        CHECK(sp_full.pick(logits.data(), kVocab, s, hist, r1) == 200);
        CHECK(sp_topk.try_pick_from_topk(tk, kVocab, s, hist, r2, t_topk) && t_topk == 200);
    }

    // D. penalty_from > history.size(): zero tokens penalized, no underflow
    {
        Sampling s{};
        s.temperature = 0.0f;
        s.top_k = 20;
        s.penalty_from = 9999;
        s.penalty_last_n = -1;
        s.penalty_present = 5.0f;

        std::vector<float> logits(kVocab, -20.0f);
        logits[200] = 8.0f + eps;
        logits[static_cast<size_t>(unseen)] = 8.0f;
        TopKRow tk = make_topk_row(logits);
        std::mt19937_64 r1(4), r2(4);
        int32_t t_topk = -1;
        CHECK(sp_full.pick(logits.data(), kVocab, s, hist, r1) == 200);
        CHECK(sp_topk.try_pick_from_topk(tk, kVocab, s, hist, r2, t_topk) && t_topk == 200);
    }
}

void test_verify_leviathan_and_siblings_paths() {
    const std::vector<int32_t> hist = make_disjoint_history();
    const std::vector<int32_t> gen_only(hist.begin() + kPromptLen, hist.end());

    Sampling s{};
    s.temperature = 0.85f;
    s.top_p = 0.95f;
    s.top_k = 20;
    s.penalty_from = kPromptLen;
    s.penalty_last_n = -1;
    s.penalty_present = 1.5f;

    Sampling ref_s = s;
    ref_s.penalty_from = 0;

    // Build logits containing prompt tokens, distant gen token (id 200, distance 200), recent gen token (id 399), unseen.
    std::vector<float> logits(kVocab, -12.0f);
    const int32_t p_tok = kPromptTokBase + 99;  // last prompt token (index 99)
    const int32_t g_old = kGenTokBase;          // first generated token (index 100, dist 200 > 64)
    const int32_t g_new = kGenTokBase + 199;    // last generated token (index 299)
    const int32_t u_tok = kUnseenBase + 1;
    logits[static_cast<size_t>(p_tok)] = 7.0f;
    logits[static_cast<size_t>(g_old)] = 7.5f;  // penalized by -1.5 -> 6.0
    logits[static_cast<size_t>(g_new)] = 7.2f;  // penalized by -1.5 -> 5.7
    logits[static_cast<size_t>(u_tok)] = 6.8f;
    for (int i = 0; i < 16; ++i) logits[static_cast<size_t>(kUnseenBase + 10 + i)] = 5.0f - 0.1f * i;
    const TopKRow tk = make_topk_row(logits);

    Sampler sp_full, sp_topk, sp_ref;

    // Path 3: verify_leviathan() + try_verify_leviathan_from_topk()
    {
        const int32_t q_ids[4] = {p_tok, g_old, g_new, u_tok};
        const float q_p[4] = {0.35f, 0.30f, 0.20f, 0.15f};
        std::mt19937_64 r_full(777), r_topk(777), r_ref(777);
        for (int step = 0; step < 64; ++step) {
            const int32_t draft = q_ids[step & 3];
            int32_t t_full = -1, t_topk = -1, t_ref = -1;
            bool acc_topk = false;
            const bool acc_full =
                sp_full.verify_leviathan(logits.data(), kVocab, s, hist, r_full, draft, q_ids, q_p, 4, t_full);
            CHECK(sp_topk.try_verify_leviathan_from_topk(tk, kVocab, s, hist, r_topk, draft, q_ids, q_p, 4, t_topk,
                                                         acc_topk));
            const bool acc_ref =
                sp_ref.verify_leviathan(logits.data(), kVocab, ref_s, gen_only, r_ref, draft, q_ids, q_p, 4, t_ref);
            CHECK(acc_full == acc_topk);
            CHECK(acc_full == acc_ref);
            CHECK(t_full == t_topk);
            CHECK(t_full == t_ref);
            CHECK(r_full == r_topk);
            CHECK(r_full == r_ref);
        }
    }

    // Path 4a: verify_leviathan_siblings() (TreeNodeProposal overload) + try_verify_leviathan_siblings_from_topk()
    {
        const int32_t sib_toks[3] = {g_old, p_tok, u_tok};
        TreeNodeProposal props[3]{};
        for (int j = 0; j < 3; ++j) {
            props[j].q_n = 4;
            props[j].q_ids[0] = p_tok;
            props[j].q_ids[1] = g_old;
            props[j].q_ids[2] = g_new;
            props[j].q_ids[3] = u_tok;
            props[j].q_p[0] = 0.25f;
            props[j].q_p[1] = 0.35f;
            props[j].q_p[2] = 0.20f;
            props[j].q_p[3] = 0.20f;
        }
        std::mt19937_64 r_full(888), r_topk(888), r_ref(888);
        for (int step = 0; step < 64; ++step) {
            const ResidualVerifyResult res_full =
                sp_full.verify_leviathan_siblings(logits.data(), kVocab, s, hist, r_full, sib_toks, props, 3);
            ResidualVerifyResult res_topk{};
            CHECK(sp_topk.try_verify_leviathan_siblings_from_topk(tk, kVocab, s, hist, r_topk, sib_toks, props, 3,
                                                                  res_topk));
            const ResidualVerifyResult res_ref =
                sp_ref.verify_leviathan_siblings(logits.data(), kVocab, ref_s, gen_only, r_ref, sib_toks, props, 3);
            CHECK(res_full.accepted == res_topk.accepted && res_full.accepted == res_ref.accepted);
            CHECK(res_full.accepted_child_idx == res_topk.accepted_child_idx);
            CHECK(res_full.accepted_child_idx == res_ref.accepted_child_idx);
            CHECK(res_full.token == res_topk.token);
            CHECK(res_full.token == res_ref.token);
            CHECK(r_full == r_topk);
            CHECK(r_full == r_ref);
        }
    }

    // Path 4b: verify_leviathan_siblings() (pointer-array overload used by SoloTree16) + topk fast path
    {
        const int32_t child_toks[3] = {g_old, p_tok, u_tok};
        const int32_t q0_ids[3] = {g_old, p_tok, u_tok};
        const float q0_p[3] = {0.5f, 0.3f, 0.2f};
        const int32_t q1_ids[2] = {p_tok, u_tok};
        const float q1_p[2] = {0.6f, 0.4f};
        const int32_t q2_ids[2] = {u_tok, g_new};
        const float q2_p[2] = {0.7f, 0.3f};
        const int32_t* cq_ids[3] = {q0_ids, q1_ids, q2_ids};
        const float* cq_p[3] = {q0_p, q1_p, q2_p};
        const int cq_n[3] = {3, 2, 2};

        std::mt19937_64 r_full(999), r_topk(999), r_ref(999);
        for (int step = 0; step < 64; ++step) {
            int32_t t_full = -1, t_topk = -1, t_ref = -1;
            int idx_full = -2, idx_topk = -2, idx_ref = -2;
            bool acc_topk = false;
            const bool acc_full = sp_full.verify_leviathan_siblings(logits.data(), kVocab, s, hist, r_full, child_toks,
                                                                    cq_ids, cq_p, cq_n, 3, t_full, idx_full);
            CHECK(sp_topk.try_verify_leviathan_siblings_from_topk(tk, kVocab, s, hist, r_topk, child_toks, cq_ids, cq_p,
                                                                  cq_n, 3, t_topk, acc_topk, idx_topk));
            const bool acc_ref = sp_ref.verify_leviathan_siblings(logits.data(), kVocab, ref_s, gen_only, r_ref,
                                                                  child_toks, cq_ids, cq_p, cq_n, 3, t_ref, idx_ref);
            CHECK(acc_full == acc_topk && acc_full == acc_ref);
            CHECK(idx_full == idx_topk && idx_full == idx_ref);
            CHECK(t_full == t_topk && t_full == t_ref);
            CHECK(r_full == r_topk && r_full == r_ref);
        }
    }
}

void test_solo_residual_tree16_verify_path() {
    const std::vector<int32_t> hist0 = make_disjoint_history();
    const std::vector<int32_t> gen_only0(hist0.begin() + kPromptLen, hist0.end());

    // Build a 4-node Tree16: root 0 -> children 1 (g_old, dist 200) and 2 (p_tok, prompt-only), child 1 -> child 3.
    const int32_t p_tok = kPromptTokBase + 42;
    const int32_t g_old = kGenTokBase;        // index 100 (distance 200 > 64)
    const int32_t g_mid = kGenTokBase + 100;  // index 200 (distance 100 > 64)
    const int32_t u_tok = kUnseenBase + 5;

    SoloResidualTree16Result tree{};
    tree.valid = true;
    tree.tree.n = 4;
    tree.tree.is_linear = false;
    tree.tree.parent[0] = -1;
    tree.tree.parent[1] = 0;
    tree.tree.parent[2] = 0;
    tree.tree.parent[3] = 1;
    const int32_t w[4] = {u_tok, g_old, p_tok, g_mid};
    for (int i = 0; i < 4; ++i) tree.tokens[i] = w[i];

    // Child proposals
    tree.prop[1].q_n = 3;
    tree.prop[1].q_ids[0] = g_old; tree.prop[1].q_p[0] = 0.45f;
    tree.prop[1].q_ids[1] = p_tok; tree.prop[1].q_p[1] = 0.35f;
    tree.prop[1].q_ids[2] = u_tok; tree.prop[1].q_p[2] = 0.20f;

    tree.prop[2].q_n = 2;
    tree.prop[2].q_ids[0] = p_tok; tree.prop[2].q_p[0] = 0.65f;
    tree.prop[2].q_ids[1] = u_tok; tree.prop[2].q_p[1] = 0.35f;

    tree.prop[3].q_n = 2;
    tree.prop[3].q_ids[0] = g_mid; tree.prop[3].q_p[0] = 0.50f;
    tree.prop[3].q_ids[1] = u_tok; tree.prop[3].q_p[1] = 0.50f;

    // Row logits for each of the 4 nodes
    std::vector<std::vector<float>> row_logits(4, std::vector<float>(kVocab, -12.0f));
    std::vector<TopKRow> row_tk(4);
    for (int r = 0; r < 4; ++r) {
        row_logits[static_cast<size_t>(r)][static_cast<size_t>(p_tok)] = 7.0f + 0.1f * r;
        row_logits[static_cast<size_t>(r)][static_cast<size_t>(g_old)] = 7.8f - 0.1f * r;  // -1.5 -> 6.3 - 0.1*r
        row_logits[static_cast<size_t>(r)][static_cast<size_t>(g_mid)] = 7.6f;             // -1.5 -> 6.1
        row_logits[static_cast<size_t>(r)][static_cast<size_t>(u_tok)] = 6.9f;
        for (int i = 0; i < 16; ++i)
            row_logits[static_cast<size_t>(r)][static_cast<size_t>(kUnseenBase + 20 + i)] = 4.5f - 0.1f * i;
        row_tk[static_cast<size_t>(r)] = make_topk_row(row_logits[static_cast<size_t>(r)]);
    }

    Sampling s{};
    s.temperature = 0.8f;
    s.top_p = 0.95f;
    s.top_k = 20;
    s.penalty_from = kPromptLen;
    s.penalty_last_n = -1;
    s.penalty_present = 1.5f;

    Sampling ref_s = s;
    ref_s.penalty_from = 0;

    Sampler sp_full, sp_topk, sp_ref;
    for (uint64_t seed = 100; seed < 140; ++seed) {
        std::vector<int32_t> h_full = hist0, h_topk = hist0, h_ref = gen_only0;
        std::mt19937_64 r_full(seed), r_topk(seed), r_ref(seed);

        auto run_one = [&](int mode, std::vector<int32_t>& h, std::mt19937_64& rng, const Sampling& cfg,
                           Sampler& sp) {
            return run_solo_residual_tree16_verify(
                tree, w, 4, /*emit_on_reject=*/true,
                [](int32_t&) { return false; },
                [&](int row, const int32_t* ctoks, const int32_t* const* cq_ids, const float* const* cq_p,
                    const int* cq_n, int nc, int32_t& tok_out, int& acc_idx) -> bool {
                    if (mode == 1) {
                        bool acc = false;
                        const bool ok = sp.try_verify_leviathan_siblings_from_topk(
                            row_tk[static_cast<size_t>(row)], kVocab, cfg, h, rng, ctoks, cq_ids, cq_p, cq_n, nc,
                            tok_out, acc, acc_idx);
                        CHECK(ok);
                        return acc;
                    }
                    return sp.verify_leviathan_siblings(row_logits[static_cast<size_t>(row)].data(), kVocab, cfg, h,
                                                        rng, ctoks, cq_ids, cq_p, cq_n, nc, tok_out, acc_idx);
                },
                [](int32_t) {},
                [](int32_t) { return true; },
                [&](int32_t tok_out) { h.push_back(tok_out); });
        };

        const auto res_full = run_one(0, h_full, r_full, s, sp_full);
        const auto res_topk = run_one(1, h_topk, r_topk, s, sp_topk);
        const auto res_ref = run_one(0, h_ref, r_ref, ref_s, sp_ref);

        CHECK(res_full.kept_n == res_topk.kept_n && res_full.kept_n == res_ref.kept_n);
        CHECK(res_full.right == res_topk.right && res_full.right == res_ref.right);
        CHECK(res_full.next_token == res_topk.next_token && res_full.next_token == res_ref.next_token);
        for (int k = 0; k < res_full.kept_n; ++k) {
            CHECK(res_full.acc_toks[k] == res_topk.acc_toks[k]);
            CHECK(res_full.acc_toks[k] == res_ref.acc_toks[k]);
        }
        CHECK(r_full == r_topk && r_full == r_ref);
    }

    // Confirm GPU presubmit refuses to arm when penalties are active (so CPU path enforces penalty_from)
    struct StubPresubmitEngine {
        bool can_arm_solo_tree16_presubmit() const { return true; }
        int draft_block_cap() const { return 8; }
        bool arm_solo_tree16_presubmit(const SoloTree16PresubmitInput&) { return true; }
    } stub_eng;
    std::mt19937_64 dummy_rng(1);
    std::vector<int32_t> eos;
    CHECK(!try_arm_solo_tree16_presubmit(stub_eng, &tree.tree, &tree, true, w, 4, 1, s, 64, 128, eos, &dummy_rng));
}

}  // namespace

int main() {
    test_penalty_window_range();
    test_parse_pen_from();
    test_exact_present_penalty_pick_and_topk();
    test_repeat_freq_and_window_boundaries();
    test_verify_leviathan_and_siblings_paths();
    test_solo_residual_tree16_verify_path();

    if (g_fail != 0) {
        std::fprintf(stderr, "sampler_pen_from_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("sampler_pen_from_test: all checks passed\n");
    return 0;
}
