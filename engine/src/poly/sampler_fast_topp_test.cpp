// src/poly/sampler_fast_topp_test.cpp - Standalone CPU parity tests and microbenchmark for STRATA_POLY_FAST_TOPP.
#define STRATA_POLY_SAMPLER_STANDALONE 1
#include "sampler.hpp"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using namespace strata::poly;

constexpr int kBenchVocab = 248320;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void check_eq_i(int got, int expected, const char* msg) {
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s (got=%d expected=%d)\n", msg, got, expected);
        ++g_fail;
    }
}

void check_pick_parity(Sampler& sp_off, Sampler& sp_on, const float* logits, int n_vocab, const Sampling& s,
                       const std::vector<int32_t>& history, uint64_t seed, const char* label,
                       const int32_t* grammar_mask = nullptr) {
    sp_off.reset_nonfinite_stats();
    sp_on.reset_nonfinite_stats();
    std::mt19937_64 r_off(seed);
    std::mt19937_64 r_on(seed);
    const int tok_off = sp_off.pick(logits, n_vocab, s, history, r_off, grammar_mask);
    const int tok_on = sp_on.pick(logits, n_vocab, s, history, r_on, grammar_mask);
    if (tok_off != tok_on) {
        std::fprintf(stderr, "FAIL: %s token mismatch (off=%d on=%d seed=%llu)\n", label, tok_off, tok_on,
                     (unsigned long long) seed);
        ++g_fail;
    }
    if (r_off != r_on) {
        std::fprintf(stderr, "FAIL: %s RNG state mismatch (seed=%llu)\n", label, (unsigned long long) seed);
        ++g_fail;
    }
    const auto st_off = sp_off.nonfinite_stats();
    const auto st_on = sp_on.nonfinite_stats();
    if (st_off.sanitized_rows != st_on.sanitized_rows || st_off.sanitized_values != st_on.sanitized_values ||
        st_off.collapse_aborts != st_on.collapse_aborts) {
        std::fprintf(stderr, "FAIL: %s nonfinite stats mismatch\n", label);
        ++g_fail;
    }
}

void fill_peaked_logits(std::vector<float>& logits, std::mt19937_64& gen) {
    std::uniform_real_distribution<float> bg(-22.0f, -10.0f);
    std::uniform_int_distribution<int> pos_dist(0, static_cast<int>(logits.size()) - 1);
    for (float& x : logits) x = bg(gen);
    const int head = std::min(24, static_cast<int>(logits.size()));
    std::uniform_real_distribution<float> jitter(-0.5f, 0.5f);
    for (int i = 0; i < head; ++i) {
        const int id = pos_dist(gen);
        logits[static_cast<size_t>(id)] = 15.0f - 0.6f * static_cast<float>(i) + jitter(gen);
    }
}

void fill_medium_entropy_logits(std::vector<float>& logits, std::mt19937_64& gen) {
    std::uniform_real_distribution<float> bg(-24.0f, -12.0f);
    std::uniform_int_distribution<int> pos_dist(0, static_cast<int>(logits.size()) - 1);
    for (float& x : logits) x = bg(gen);
    const int head = std::min(400, static_cast<int>(logits.size()));
    std::uniform_real_distribution<float> jitter(-0.15f, 0.15f);
    for (int i = 0; i < head; ++i) {
        const int id = pos_dist(gen);
        logits[static_cast<size_t>(id)] = 12.0f - 0.03f * static_cast<float>(i) + jitter(gen);
    }
}

// Mirrors real heavy-tail high-entropy logits: m=22.5, ~50 in [m-8,m], ~450 in [m-12,m-8),
// ~4000 in [m-16,m-12), ~35000 in [m-20,m-16), rest in [m-30,m-20).
void fill_heavy_tail_logits(std::vector<float>& logits, std::mt19937_64& gen) {
    const float m = 22.5f;
    const int n = static_cast<int>(logits.size());
    std::uniform_real_distribution<float> d_bg(m - 30.0f, m - 20.0f);
    for (float& x : logits) x = d_bg(gen);

    std::vector<int> perm(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) perm[static_cast<size_t>(i)] = i;
    std::shuffle(perm.begin(), perm.begin() + std::min(n, 40000), gen);
    // Deterministic pseudo-random spread across the full vocab without shuffling all 248K every call.
    std::mt19937_64 pick_rng(gen());
    std::uniform_int_distribution<int> any_pos(0, n - 1);
    for (int i = 0; i < std::min(n, 40000); ++i) {
        std::swap(perm[static_cast<size_t>(i)], perm[static_cast<size_t>(any_pos(pick_rng))]);
    }

    int off = 0;
    auto paint = [&](int count, float lo, float hi) {
        std::uniform_real_distribution<float> dist(lo, hi);
        for (int i = 0; i < count && off < n; ++i, ++off) {
            logits[static_cast<size_t>(perm[static_cast<size_t>(off)])] = dist(gen);
        }
    };
    if (n > 0) {
        logits[static_cast<size_t>(perm[static_cast<size_t>(off++)])] = m;
    }
    paint(49, m - 8.0f, m);
    paint(450, m - 12.0f, m - 8.0f);
    paint(4000, m - 16.0f, m - 12.0f);
    paint(35000, m - 20.0f, m - 16.0f);
}

void test_default_off_and_500_rows(Sampler& sp_off, Sampler& sp_on) {
    check(!Sampler::fast_topp_enabled(), "STRATA_POLY_FAST_TOPP defaults to OFF when unset");
    constexpr float kTopPs[] = {0.5f, 0.9f, 0.95f, 0.99f};
    constexpr float kTemps[] = {0.1f, 0.7f, 1.0f, 2.0f};
    constexpr float kMinPs[] = {0.0f, 0.05f};

    std::vector<float> logits(static_cast<size_t>(kBenchVocab));
    std::mt19937_64 gen(20261224ull);
    const std::vector<int32_t> history;

    for (int row = 0; row < 500; ++row) {
        if ((row & 1) == 0) {
            fill_peaked_logits(logits, gen);
        } else {
            fill_medium_entropy_logits(logits, gen);
        }
        Sampling s;
        s.top_k = 0;
        s.top_p = kTopPs[row % 4];
        s.temperature = kTemps[(row / 4) % 4];
        s.min_p = kMinPs[(row / 16) % 2];
        check_pick_parity(sp_off, sp_on, logits.data(), kBenchVocab, s, history,
                          100000ull + static_cast<uint64_t>(row), "500_rows");
    }

    // Small vocab (<= 128) guard path check.
    std::vector<float> small(128, -2.0f);
    small[7] = 5.0f;
    small[42] = 4.5f;
    Sampling s;
    s.top_k = 0;
    s.top_p = 0.9f;
    s.temperature = 0.8f;
    check_pick_parity(sp_off, sp_on, small.data(), static_cast<int>(small.size()), s, history, 777ull, "small_vocab");

    std::printf("[PASS] test_default_off_and_500_rows\n");
}

void test_tie_breaking(Sampler& sp_off, Sampler& sp_on) {
    const std::vector<int32_t> history;
    std::vector<float> logits(static_cast<size_t>(kBenchVocab), -50.0f);

    // Exact duplicate logits at max (including -0.0f vs +0.0f) and at the top_p boundary.
    logits[100] = 0.0f;
    logits[200] = -0.0f;
    logits[300] = 0.0f;
    // Boundary tie group: 4 tokens slightly below max so top_p=0.9 cuts right inside the tie group.
    const float b = static_cast<float>(std::log(0.2));
    logits[50] = b;
    logits[150] = b;
    logits[250] = b;
    logits[350] = b;

    Sampling s;
    s.top_k = 0;
    s.temperature = 1.0f;
    s.top_p = 0.9f;
    for (int trial = 0; trial < 32; ++trial) {
        check_pick_parity(sp_off, sp_on, logits.data(), kBenchVocab, s, history,
                          2000ull + static_cast<uint64_t>(trial), "tie_breaking");
    }

    // All-max tie at top_p <= 0 must pick lowest id (100).
    s.top_p = 0.0f;
    std::mt19937_64 r1(99), r2(99);
    const int tok_off = sp_off.pick(logits.data(), kBenchVocab, s, history, r1);
    const int tok_on = sp_on.pick(logits.data(), kBenchVocab, s, history, r2);
    check_eq_i(tok_off, 100, "tie_breaking top_p=0 legacy lowest id");
    check_eq_i(tok_on, 100, "tie_breaking top_p=0 fast lowest id");
    check(r1 == r2, "tie_breaking top_p=0 RNG state");

    std::printf("[PASS] test_tie_breaking\n");
}

void test_boundary_ambiguity_fallback(Sampler& sp_off, Sampler& sp_on) {
    const std::vector<int32_t> history;
    // Two equal max tokens give exact cum_w / Z == 0.5 at i=0 and 1.0 at i=1 with zero tail.
    // With top_p = 0.5, fast path must certify ambiguity or exactness and match legacy bit-for-bit.
    std::vector<float> logits(512, -INFINITY);
    logits[11] = 0.0f;
    logits[22] = 0.0f;
    logits[33] = 0.0f;
    logits[44] = 0.0f;

    Sampling s;
    s.top_k = 0;
    s.temperature = 1.0f;
    s.top_p = 0.5f;  // prev_cum_w sits exactly on 0.5 * Z (at i=1, cum=0.5)
    for (int trial = 0; trial < 32; ++trial) {
        check_pick_parity(sp_off, sp_on, logits.data(), static_cast<int>(logits.size()), s, history,
                          3000ull + static_cast<uint64_t>(trial), "boundary_exact_half");
    }

    // Engineered near-boundary with 200,000 tiny tail tokens sitting right around top_p * Z.
    std::vector<float> near(static_cast<size_t>(kBenchVocab), -25.0f);
    near[5] = 0.0f;
    near[6] = 0.0f;
    near[7] = 0.0f;
    near[8] = 0.0f;
    s.top_p = 0.75f;
    for (int trial = 0; trial < 16; ++trial) {
        check_pick_parity(sp_off, sp_on, near.data(), kBenchVocab, s, history,
                          3100ull + static_cast<uint64_t>(trial), "boundary_near_tail");
    }

    // Near-1.0 top_p (std::nextafter(1.0f, 0.0f)).
    s.top_p = std::nextafter(1.0f, 0.0f);
    check_pick_parity(sp_off, sp_on, near.data(), kBenchVocab, s, history, 3200ull, "boundary_nextafter_one");

    std::printf("[PASS] test_boundary_ambiguity_fallback\n");
}

void test_high_entropy_overflow_fallback(Sampler& sp_off, Sampler& sp_on) {
    const std::vector<int32_t> history;
    std::vector<float> logits(static_cast<size_t>(kBenchVocab));
    std::mt19937_64 gen(404040ull);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& x : logits) x = dist(gen);

    Sampling s;
    s.top_k = 0;
    s.temperature = 1.0f;
    for (float tp : {0.5f, 0.9f, 0.95f, 0.99f}) {
        s.top_p = tp;
        check_pick_parity(sp_off, sp_on, logits.data(), kBenchVocab, s, history,
                          4000ull + static_cast<uint64_t>(tp * 1000.f), "high_entropy_uniform");
    }

    std::printf("[PASS] test_high_entropy_overflow_fallback\n");
}

void test_heavy_tail_high_entropy(Sampler& sp_off, Sampler& sp_on) {
    const std::vector<int32_t> history;
    std::vector<float> logits(static_cast<size_t>(kBenchVocab));
    std::mt19937_64 gen(424242ull);

    for (int row = 0; row < 20; ++row) {
        fill_heavy_tail_logits(logits, gen);
        for (float tp : {0.5f, 0.9f, 0.95f, 0.99f}) {
            Sampling s;
            s.top_k = 0;
            s.top_p = tp;
            s.temperature = (row & 1) == 0 ? 1.0f : 0.7f;
            check_pick_parity(sp_off, sp_on, logits.data(), kBenchVocab, s, history,
                              42000ull + static_cast<uint64_t>(row * 16 + static_cast<int>(tp * 100.f)),
                              "heavy_tail_high_entropy");
        }
    }

    std::printf("[PASS] test_heavy_tail_high_entropy\n");
}

void test_special_floats_and_params(Sampler& sp_off, Sampler& sp_on) {
    set_nonfinite_logit_warnings(false);
    const std::vector<int32_t> history;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    // Mixed finite + NaN + +Inf + -Inf across head and tail.
    std::vector<float> logits(static_cast<size_t>(kBenchVocab), -30.0f);
    logits[0] = qnan;
    logits[1] = pinf;
    logits[2] = ninf;
    logits[100] = 10.0f;
    logits[101] = 9.0f;
    logits[102] = 8.0f;
    logits[50000] = qnan;
    logits[100000] = pinf;
    logits[kBenchVocab - 1] = qnan;

    Sampling s;
    s.top_k = 0;
    s.temperature = 0.8f;
    s.top_p = 0.95f;
    check_pick_parity(sp_off, sp_on, logits.data(), kBenchVocab, s, history, 5001ull, "mixed_special_floats");
    check(sp_on.nonfinite_stats().sanitized_rows == 1 && sp_on.nonfinite_stats().sanitized_values == 5,
          "mixed_special_floats exact sanitized_values");

    // top_p = 0.0f, -0.0f, and -0.5f with non-finite logits.
    for (float tp : {0.0f, -0.0f, -0.5f}) {
        s.top_p = tp;
        check_pick_parity(sp_off, sp_on, logits.data(), kBenchVocab, s, history,
                          5002ull + static_cast<uint64_t>(tp < 0.f ? 10 : 0), "top_p_nonpos_nonfinite");
        check(sp_on.nonfinite_stats().sanitized_rows == 1 && sp_on.nonfinite_stats().sanitized_values == 5,
              "top_p_nonpos_nonfinite exact sanitized_values");
    }

    // top_p = 1.0f, top_p = NaN, top_k = 20 (unchanged paths).
    s.top_p = 1.0f;
    check_pick_parity(sp_off, sp_on, logits.data(), kBenchVocab, s, history, 5003ull, "top_p_one");
    s.top_p = qnan;
    check_pick_parity(sp_off, sp_on, logits.data(), kBenchVocab, s, history, 5004ull, "top_p_nan");
    s.top_p = 0.95f;
    s.top_k = 20;
    check_pick_parity(sp_off, sp_on, logits.data(), kBenchVocab, s, history, 5005ull, "top_k_20");
    s.top_k = 0;

    // All -Inf: legal fallback to token 0 without throwing.
    std::vector<float> all_ninf(512, ninf);
    check_pick_parity(sp_off, sp_on, all_ninf.data(), static_cast<int>(all_ninf.size()), s, history, 5006ull,
                      "all_ninf");

    // All NaN/+Inf: both throw NonFiniteLogitsError identically and increment collapse_aborts identically.
    std::vector<float> all_bad(512, qnan);
    all_bad[10] = pinf;
    all_bad[20] = ninf;
    bool threw_off = false, threw_on = false;
    sp_off.reset_nonfinite_stats();
    sp_on.reset_nonfinite_stats();
    std::mt19937_64 r_off(5007ull), r_on(5007ull);
    try {
        (void) sp_off.pick(all_bad.data(), static_cast<int>(all_bad.size()), s, history, r_off);
    } catch (const NonFiniteLogitsError&) {
        threw_off = true;
    }
    try {
        (void) sp_on.pick(all_bad.data(), static_cast<int>(all_bad.size()), s, history, r_on);
    } catch (const NonFiniteLogitsError&) {
        threw_on = true;
    }
    check(threw_off && threw_on, "all_nonfinite throws identically");
    check(sp_off.nonfinite_stats().collapse_aborts == 1 && sp_on.nonfinite_stats().collapse_aborts == 1,
          "all_nonfinite collapse_aborts parity");

    // Huge max (m = 1e9f): cut == m in FP32 -> clean fallback.
    std::vector<float> huge(static_cast<size_t>(kBenchVocab), 1e9f - 100.0f);
    huge[77] = 1e9f;
    huge[88] = 1e9f;
    check_pick_parity(sp_off, sp_on, huge.data(), kBenchVocab, s, history, 5008ull, "huge_max_cut_eq_m");

    // Histogram precision boundary (eps_cut == 0.0625f) and non-histogram fallback (m = 2e6f).
    std::vector<float> hist_edge(static_cast<size_t>(kBenchVocab), 1e6f - 25.0f);
    hist_edge[15] = 1e6f;
    hist_edge[16] = 1e6f - 1.0f;
    hist_edge[17] = 1e6f - 2.0f;
    check_pick_parity(sp_off, sp_on, hist_edge.data(), kBenchVocab, s, history, 5009ull, "hist_eps_boundary");

    std::vector<float> no_hist(static_cast<size_t>(kBenchVocab), 2e6f - 25.0f);
    no_hist[15] = 2e6f;
    no_hist[16] = 2e6f - 1.0f;
    no_hist[17] = 2e6f - 2.0f;
    check_pick_parity(sp_off, sp_on, no_hist.data(), kBenchVocab, s, history, 5010ull, "hist_disabled_large_m");

    // m near +-FLT_MAX.
    const float fmax = std::numeric_limits<float>::max();
    std::vector<float> pos_max(512, fmax * 0.5f);
    pos_max[10] = fmax;
    pos_max[20] = fmax;
    check_pick_parity(sp_off, sp_on, pos_max.data(), static_cast<int>(pos_max.size()), s, history, 5011ull,
                      "near_pos_flt_max");

    std::vector<float> neg_max(512, -fmax);
    neg_max[12] = -fmax + 1.0f;
    neg_max[24] = -fmax;
    check_pick_parity(sp_off, sp_on, neg_max.data(), static_cast<int>(neg_max.size()), s, history, 5012ull,
                      "near_neg_flt_max");

    std::printf("[PASS] test_special_floats_and_params\n");
}

void test_env_var_activation() {
#if !defined(_WIN32)
    std::vector<float> logits(static_cast<size_t>(kBenchVocab));
    std::mt19937_64 gen(123456ull);
    fill_heavy_tail_logits(logits, gen);
    const std::vector<int32_t> history;
    Sampling s;
    s.top_k = 0;
    s.top_p = 0.95f;
    s.temperature = 1.0f;

    Sampler sp_ref;
    sp_ref.set_fast_topp(false);
    std::mt19937_64 r_ref(98765ull);
    const int ref_tok = sp_ref.pick(logits.data(), kBenchVocab, s, history, r_ref);

    std::fflush(stdout);
    const pid_t pid = ::fork();
    check(pid >= 0, "fork succeeded for env var test");
    if (pid == 0) {
        setenv("STRATA_POLY_FAST_TOPP", "1", 1);
        const bool enabled = Sampler::fast_topp_enabled();
        Sampler sp_env;  // default mode -1 -> reads STRATA_POLY_FAST_TOPP
        std::mt19937_64 r_env(98765ull);
        const int env_tok = sp_env.pick(logits.data(), kBenchVocab, s, history, r_env);
        ::_exit((enabled && env_tok == ref_tok && r_env == r_ref) ? 0 : 1);
    }
    int status = 0;
    const pid_t w = ::waitpid(pid, &status, 0);
    check(w == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "STRATA_POLY_FAST_TOPP=1 env var activates fast_topp with exact parity");
    std::printf("[PASS] test_env_var_activation\n");
#else
    std::printf("[SKIP] test_env_var_activation (POSIX fork unavailable)\n");
#endif
}

void test_penalties_bias_and_grammar(Sampler& sp_off, Sampler& sp_on) {
    std::vector<float> logits(static_cast<size_t>(kBenchVocab));
    std::mt19937_64 gen(606060ull);
    fill_peaked_logits(logits, gen);
    logits[10] = 16.0f;
    logits[20] = 15.5f;
    logits[30] = 15.0f;
    logits[40] = 14.5f;
    const std::vector<int32_t> history = {10, 20, 20, 30, 5, 6, 7};

    Sampling s;
    s.top_k = 0;
    s.top_p = 0.95f;
    s.temperature = 0.9f;
    s.penalty_last_n = 64;
    s.penalty_present = 0.2f;
    s.penalty_repeat = 1.1f;
    s.penalty_freq = 0.1f;
    s.logit_bias = {{10, -100.f}, {40, 2.5f}, {999, 1.0f}};

    for (int trial = 0; trial < 20; ++trial) {
        check_pick_parity(sp_off, sp_on, logits.data(), kBenchVocab, s, history,
                          6000ull + static_cast<uint64_t>(trial), "penalties_and_bias");
    }

    // Grammar mask != nullptr (untouched path, must stay bit-exact).
    const int n_words = (kBenchVocab + 31) >> 5;
    std::vector<int32_t> mask(static_cast<size_t>(n_words), 0);
    for (int id : {20, 30, 40, 999, 12345}) {
        mask[static_cast<size_t>(id >> 5)] |= static_cast<int32_t>(1u << (id & 31));
    }
    for (int trial = 0; trial < 20; ++trial) {
        check_pick_parity(sp_off, sp_on, logits.data(), kBenchVocab, s, history,
                          6100ull + static_cast<uint64_t>(trial), "grammar_mask", mask.data());
    }

    std::printf("[PASS] test_penalties_bias_and_grammar\n");
}

void test_verify_leviathan(Sampler& sp_off, Sampler& sp_on) {
    std::vector<float> logits(static_cast<size_t>(kBenchVocab));
    std::mt19937_64 gen(707070ull);
    const std::vector<int32_t> history = {10, 20, 30};

    for (int row = 0; row < 40; ++row) {
        if ((row & 1) == 0) fill_peaked_logits(logits, gen);
        else fill_medium_entropy_logits(logits, gen);

        // Pin deterministic candidate ids so q overlaps the target head realistically.
        int32_t q_ids[16];
        float q_p[16];
        for (int j = 0; j < 16; ++j) {
            q_ids[j] = 100 + j * 17;
            logits[static_cast<size_t>(q_ids[j])] = 14.0f - 0.12f * static_cast<float>(j);
            q_p[j] = 1.0f / (1.0f + static_cast<float>(j));
        }

        Sampling s;
        s.top_k = 0;
        s.top_p = (row % 3 == 0) ? 0.9f : 0.95f;
        s.temperature = (row % 2 == 0) ? 0.8f : 1.0f;
        s.min_p = (row % 4 == 0) ? 0.05f : 0.0f;
        const int32_t draft = q_ids[row % 16];

        // One-hot q = nullptr (MTP / lookup path)
        {
            std::mt19937_64 r_off(7000ull + static_cast<uint64_t>(row));
            std::mt19937_64 r_on(7000ull + static_cast<uint64_t>(row));
            int32_t out_off = -1, out_on = -1;
            const bool a_off = sp_off.verify_leviathan(logits.data(), kBenchVocab, s, history, r_off, draft, nullptr,
                                                       nullptr, 0, out_off);
            const bool a_on = sp_on.verify_leviathan(logits.data(), kBenchVocab, s, history, r_on, draft, nullptr,
                                                     nullptr, 0, out_on);
            check(a_off == a_on && out_off == out_on && r_off == r_on, "verify_leviathan one-hot parity");
        }

        // Multi-candidate q_n = 16 (DFlash2 path)
        {
            std::mt19937_64 r_off(7500ull + static_cast<uint64_t>(row));
            std::mt19937_64 r_on(7500ull + static_cast<uint64_t>(row));
            int32_t out_off = -1, out_on = -1;
            const bool a_off = sp_off.verify_leviathan(logits.data(), kBenchVocab, s, history, r_off, draft, q_ids,
                                                       q_p, 16, out_off);
            const bool a_on = sp_on.verify_leviathan(logits.data(), kBenchVocab, s, history, r_on, draft, q_ids, q_p,
                                                     16, out_on);
            check(a_off == a_on && out_off == out_on && r_off == r_on, "verify_leviathan q_n=16 parity");
        }
    }

    std::printf("[PASS] test_verify_leviathan\n");
}

TopKRow make_exact_topk_row_cpu(const float* row, int n_vocab, bool with_exp_sum = true, float exp_noise = 0.0f) {
    TopKRow out{};
    out.count = 0;
    out.flags = 0u;
    out.total_exp_sum = 0.0f;
    out.pad = 0u;
    std::vector<std::pair<float, int32_t>> finite;
    finite.reserve(static_cast<size_t>(std::min(n_vocab, 4096)));
    for (int i = 0; i < n_vocab; ++i) {
        const float v = row[i];
        if (std::isfinite(v)) {
            finite.emplace_back(v, static_cast<int32_t>(i));
        } else if (v != -INFINITY) {
            out.flags |= kTopKNonFinite;
        }
    }
    if ((out.flags & kTopKNonFinite) != 0u) return out;
    if (finite.empty()) {
        out.flags |= kTopKOverflow;
        return out;
    }
    auto by_better = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };
    const size_t k = std::min<size_t>(finite.size(), static_cast<size_t>(TopKRow::kCap));
    std::partial_sort(finite.begin(), finite.begin() + static_cast<ptrdiff_t>(k), finite.end(), by_better);
    out.count = static_cast<int32_t>(k);
    for (size_t i = 0; i < k; ++i) {
        out.vals[i] = finite[i].first;
        out.ids[i] = finite[i].second;
    }
    if (with_exp_sum) {
        double sum = 0.0;
        const float row_max = out.vals[0];
        for (const auto& kv : finite) {
            sum += std::exp(static_cast<double>(kv.first - row_max));
        }
        const float fsum = static_cast<float>(sum * (1.0 + static_cast<double>(exp_noise)));
        if (std::isfinite(fsum) && fsum > 0.0f) {
            out.total_exp_sum = fsum;
            out.flags |= kTopKHasExpSum;
        }
    }
    return out;
}

void test_sampler_topk0_lossless_cert() {
    static_assert(sizeof(TopKRow) == 528, "TopKRow must be 528 bytes");
    Sampler sp_fast, sp_ref;
    sp_ref.set_fast_topp(false);

    int total_cases = 0;
    int total_certified = 0;

    auto verify_case = [&](const std::vector<float>& logits, const TopKRow& tk, const Sampling& s,
                           const std::vector<int32_t>& history, uint64_t seed, const char* label,
                           bool check_siblings = true, bool check_lev = true) -> bool {
        const int n_vocab = static_cast<int>(logits.size());
        ++total_cases;

        // 1. try_pick_from_topk vs pick
        std::mt19937_64 r_fast(seed);
        std::mt19937_64 r_before = r_fast;
        int32_t tok_fast = -777;
        const bool ok_pick = sp_fast.try_pick_from_topk(tk, n_vocab, s, history, r_fast, tok_fast);
        if (ok_pick) {
            ++total_certified;
            std::mt19937_64 r_ref(seed);
            const int32_t tok_ref = static_cast<int32_t>(sp_ref.pick(logits.data(), n_vocab, s, history, r_ref));
            if (tok_fast != tok_ref || r_fast != r_ref) {
                std::fprintf(stderr, "FAIL [%s]: try_pick_from_topk mismatch (fast=%d ref=%d rng=%d seed=%llu)\n",
                             label, tok_fast, tok_ref, r_fast == r_ref ? 1 : 0, (unsigned long long) seed);
                ++g_fail;
            }
        } else {
            if (r_fast != r_before) {
                std::fprintf(stderr, "FAIL [%s]: try_pick_from_topk touched RNG on fallback\n", label);
                ++g_fail;
            }
        }

        // 2. try_verify_leviathan_from_topk vs verify_leviathan (multi-candidate q and one-hot)
        const int q_n = std::min(16, tk.count);
        int32_t q_ids[16];
        float q_p[16];
        for (int j = 0; j < q_n; ++j) {
            q_ids[j] = tk.ids[j];
            q_p[j] = 1.0f / static_cast<float>(j + 2);
        }
        const int32_t draft_tok = (q_n > 0) ? q_ids[static_cast<int>(seed % static_cast<uint64_t>(q_n))] : 0;
        const bool multi_q = (seed & 1u) != 0u && q_n > 0;
        if (check_lev) {
            std::mt19937_64 rl_fast(seed ^ 0xA5A5A5A5ull);
            std::mt19937_64 rl_before = rl_fast;
            int32_t ltok_fast = -1;
            bool lacc_fast = false;
            const bool ok_lev = sp_fast.try_verify_leviathan_from_topk(
                tk, n_vocab, s, history, rl_fast, draft_tok,
                multi_q ? q_ids : nullptr, multi_q ? q_p : nullptr, multi_q ? q_n : 0,
                ltok_fast, lacc_fast);
            if (ok_lev != ok_pick) {
                std::fprintf(stderr, "FAIL [%s]: ok_lev (%d) != ok_pick (%d)\n", label, ok_lev ? 1 : 0,
                             ok_pick ? 1 : 0);
                ++g_fail;
            }
            if (ok_lev) {
                std::mt19937_64 rl_ref(seed ^ 0xA5A5A5A5ull);
                int32_t ltok_ref = -2;
                const bool lacc_ref = sp_ref.verify_leviathan(
                    logits.data(), n_vocab, s, history, rl_ref, draft_tok,
                    multi_q ? q_ids : nullptr, multi_q ? q_p : nullptr, multi_q ? q_n : 0,
                    ltok_ref);
                if (lacc_fast != lacc_ref || ltok_fast != ltok_ref || rl_fast != rl_ref) {
                    std::fprintf(stderr, "FAIL [%s]: try_verify_leviathan_from_topk mismatch\n", label);
                    ++g_fail;
                }
            } else if (rl_fast != rl_before) {
                std::fprintf(stderr, "FAIL [%s]: try_verify_leviathan_from_topk touched RNG on fallback\n", label);
                ++g_fail;
            }
        }

        // 3. try_verify_leviathan_siblings_from_topk vs verify_leviathan_siblings (both overloads)
        if (check_siblings && q_n >= 3) {
            const int n_sib = 3;
            int32_t sib_toks[3] = {q_ids[0], q_ids[1], q_ids[2]};
            TreeNodeProposal props[3]{};
            const int32_t* q_id_ptrs[3];
            const float* q_p_ptrs[3];
            int q_ns[3];
            for (int c = 0; c < n_sib; ++c) {
                props[c].q_n = std::min(4, q_n);
                for (int j = 0; j < props[c].q_n; ++j) {
                    props[c].q_ids[j] = q_ids[(c + j) % q_n];
                    props[c].q_p[j] = 1.0f / static_cast<float>(j + 2);
                }
                q_id_ptrs[c] = props[c].q_ids;
                q_p_ptrs[c] = props[c].q_p;
                q_ns[c] = props[c].q_n;
            }

            // Overload A (TreeNodeProposal)
            {
                std::mt19937_64 rs_fast(seed ^ 0x5A5A5A5Aull);
                std::mt19937_64 rs_before = rs_fast;
                ResidualVerifyResult res_fast{};
                const bool ok_sib = sp_fast.try_verify_leviathan_siblings_from_topk(
                    tk, n_vocab, s, history, rs_fast, sib_toks, props, n_sib, res_fast);
                check(ok_sib == ok_pick, "siblings(A) cert parity with pick");
                if (ok_sib) {
                    std::mt19937_64 rs_ref(seed ^ 0x5A5A5A5Aull);
                    const ResidualVerifyResult res_ref = sp_ref.verify_leviathan_siblings(
                        logits.data(), n_vocab, s, history, rs_ref, sib_toks, props, n_sib);
                    if (res_fast.accepted != res_ref.accepted ||
                        res_fast.accepted_child_idx != res_ref.accepted_child_idx ||
                        res_fast.token != res_ref.token || rs_fast != rs_ref) {
                        std::fprintf(stderr, "FAIL [%s]: try_verify_leviathan_siblings_from_topk(A) mismatch\n", label);
                        ++g_fail;
                    }
                } else if (rs_fast != rs_before) {
                    std::fprintf(stderr, "FAIL [%s]: siblings(A) touched RNG on fallback\n", label);
                    ++g_fail;
                }
            }

            // Overload B (raw pointers)
            {
                std::mt19937_64 rs_fast(seed ^ 0x3C3C3C3Cull);
                std::mt19937_64 rs_before = rs_fast;
                int32_t stok_fast = -1;
                bool sacc_fast = false;
                int sidx_fast = -99;
                const bool ok_sib = sp_fast.try_verify_leviathan_siblings_from_topk(
                    tk, n_vocab, s, history, rs_fast, sib_toks, q_id_ptrs, q_p_ptrs, q_ns, n_sib,
                    stok_fast, sacc_fast, sidx_fast);
                check(ok_sib == ok_pick, "siblings(B) cert parity with pick");
                if (ok_sib) {
                    std::mt19937_64 rs_ref(seed ^ 0x3C3C3C3Cull);
                    int32_t stok_ref = -2;
                    int sidx_ref = -88;
                    const bool sacc_ref = sp_ref.verify_leviathan_siblings(
                        logits.data(), n_vocab, s, history, rs_ref, sib_toks, q_id_ptrs, q_p_ptrs, q_ns, n_sib,
                        stok_ref, sidx_ref);
                    if (sacc_fast != sacc_ref || stok_fast != stok_ref || sidx_fast != sidx_ref || rs_fast != rs_ref) {
                        std::fprintf(stderr, "FAIL [%s]: try_verify_leviathan_siblings_from_topk(B) mismatch\n", label);
                        ++g_fail;
                    }
                } else if (rs_fast != rs_before) {
                    std::fprintf(stderr, "FAIL [%s]: siblings(B) touched RNG on fallback\n", label);
                    ++g_fail;
                }
            }
        }
        return ok_pick;
    };

    const std::vector<int32_t> empty_hist;
    std::mt19937_64 gen(20270102ull);

    // 1. Peaked LLM distributions (n_vocab=248320): top_k=0, top_p={0.0,0.5,0.9,0.95,0.99}, T={0.6,1.0,1.5}
    //    Assert >90% certification rate and 0 mismatches.
    {
        const float top_ps[] = {0.0f, 0.5f, 0.9f, 0.95f, 0.99f};
        const float temps[] = {0.6f, 1.0f, 1.5f};
        std::vector<float> logits(static_cast<size_t>(kBenchVocab));
        int peaked_total = 0;
        int peaked_cert = 0;
        for (int row = 0; row < 10; ++row) {
            fill_peaked_logits(logits, gen);
            const TopKRow tk = make_exact_topk_row_cpu(logits.data(), kBenchVocab, true, (row & 1) ? 1.5e-5f : -1.5e-5f);
            for (float tp : top_ps) {
                for (float temp : temps) {
                    Sampling s{};
                    s.top_k = 0;
                    s.top_p = tp;
                    s.temperature = temp;
                    ++peaked_total;
                    if (verify_case(logits, tk, s, empty_hist, 10000ull + static_cast<uint64_t>(peaked_total),
                                    "peaked_248k", (peaked_total % 5) == 0, (peaked_total % 3) == 0)) {
                        ++peaked_cert;
                    }
                }
            }
        }
        const double rate = static_cast<double>(peaked_cert) / static_cast<double>(peaked_total);
        check(rate > 0.90, "peaked 248k top_k=0 certification rate > 90%");
    }

    // 2. Medium-entropy & heavy-tail distributions (both with and without kTopKHasExpSum)
    {
        std::vector<float> logits(static_cast<size_t>(kBenchVocab));
        for (int row = 0; row < 6; ++row) {
            if ((row & 1) == 0) fill_medium_entropy_logits(logits, gen);
            else fill_heavy_tail_logits(logits, gen);
            const TopKRow tk_with = make_exact_topk_row_cpu(logits.data(), kBenchVocab, true);
            const TopKRow tk_without = make_exact_topk_row_cpu(logits.data(), kBenchVocab, false);
            for (float tp : {0.5f, 0.9f, 0.95f, 0.99f}) {
                Sampling s{};
                s.top_k = 0;
                s.top_p = tp;
                s.temperature = (row % 3 == 0) ? 0.7f : 1.0f;
                const uint64_t k = static_cast<uint64_t>(row * 16 + int(tp * 100));
                (void) verify_case(logits, tk_with, s, empty_hist, 20000ull + k, "med_heavy_with_exp",
                                   (row % 3) == 0, (row & 1) == 0);
                (void) verify_case(logits, tk_without, s, empty_hist, 21000ull + k, "med_heavy_no_exp",
                                   false, (row & 1) == 1);
            }
        }
    }

    // 3. Flat-tail / uniform high-entropy distributions -> cleanly falls back, 0 mismatches
    {
        std::vector<float> flat(static_cast<size_t>(kBenchVocab));
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        for (float& x : flat) x = ud(gen);
        const TopKRow tk = make_exact_topk_row_cpu(flat.data(), kBenchVocab, true);
        Sampling s{};
        s.top_k = 0;
        s.top_p = 0.95f;
        s.temperature = 1.0f;
        check(!verify_case(flat, tk, s, empty_hist, 30001ull, "flat_248k_fallback"),
              "flat 248k top_k=0 top_p=0.95 falls back cleanly");
    }

    // 4. Case B (top_p=1.0, min_p={0.005, 0.05, 1.0, 2.0}) - certified AND fallback (including m_post <= l_cut)
    {
        const int nv = 4096;
        std::vector<float> peaked(static_cast<size_t>(nv), -15.0f);
        for (int i = 0; i < 16; ++i) peaked[static_cast<size_t>(i * 7 + 3)] = 10.0f - 0.5f * static_cast<float>(i);
        const TopKRow tk_p = make_exact_topk_row_cpu(peaked.data(), nv, true);
        for (float mp : {0.005f, 0.05f, 1.0f, 2.0f}) {
            Sampling s{};
            s.top_k = 0;
            s.top_p = 1.0f;
            s.min_p = mp;
            s.temperature = 0.8f;
            const bool cert = verify_case(peaked, tk_p, s, empty_hist, 40000ull + static_cast<uint64_t>(mp * 1000.f),
                                          "case_b_peaked");
            check(cert, "Case B peaked distribution certifies");
        }
        // Tail-crossing fallback: l_cut >= nextafter(floor, -INF)
        std::vector<float> tail_cross(static_cast<size_t>(nv), 8.0f);
        tail_cross[0] = 10.0f;
        for (int i = 1; i < 64; ++i) tail_cross[static_cast<size_t>(i)] = 8.0f + 0.01f * static_cast<float>(64 - i);
        const TopKRow tk_tc = make_exact_topk_row_cpu(tail_cross.data(), nv, true);
        Sampling s_tc{};
        s_tc.top_k = 0;
        s_tc.top_p = 1.0f;
        s_tc.min_p = 0.05f;  // floor = 10 + log(0.05) = 7.004 < l_cut=8.01 -> must fall back
        s_tc.temperature = 1.0f;
        check(!verify_case(tail_cross, tk_tc, s_tc, empty_hist, 40100ull, "case_b_tail_cross"),
              "Case B tail-crossing min_p falls back");

        // Adversarial m_post <= l_cut with min_p=2.0 (rank-0 penalized below l_cut -> tail token is true argmax!)
        std::vector<float> pen_drop(static_cast<size_t>(nv), 5.0f);
        pen_drop[0] = 6.0f;
        for (int i = 1; i < 64; ++i) pen_drop[static_cast<size_t>(i)] = 5.0f;
        const TopKRow tk_pd = make_exact_topk_row_cpu(pen_drop.data(), nv, true);
        Sampling s_pd{};
        s_pd.top_k = 0;
        s_pd.top_p = 1.0f;
        s_pd.min_p = 2.0f;
        s_pd.temperature = 1.0f;
        s_pd.penalty_last_n = -1;
        s_pd.penalty_present = 2.0f;  // drops token 0 from 6.0 to 4.0 < l_cut=5.0
        std::vector<int32_t> h_pd{0};
        check(!verify_case(pen_drop, tk_pd, s_pd, h_pd, 40200ull, "case_b_mpost_le_lcut_minp2"),
              "Case B m_post <= l_cut with min_p=2.0 falls back");
    }

    // 5. Case C (top_p=1.0, min_p=0.0 on n_vocab > 64) -> must fall back and leave RNG untouched
    {
        const int nv = 4096;
        std::vector<float> peaked(static_cast<size_t>(nv), -20.0f);
        peaked[0] = 15.0f;
        const TopKRow tk = make_exact_topk_row_cpu(peaked.data(), nv, true);
        for (int tk_val : {0, 65, 200}) {
            Sampling s{};
            s.top_k = tk_val;
            s.top_p = 1.0f;
            s.min_p = 0.0f;
            s.temperature = 1.0f;
            check(!verify_case(peaked, tk, s, empty_hist, 50000ull + static_cast<uint64_t>(tk_val), "case_c_fallback"),
                  "Case C top_p=1.0 min_p=0.0 falls back on n_vocab > 64");
        }
    }

    // 6. Combined top_p < 1.0 && min_p > 0.0
    {
        const int nv = 4096;
        std::vector<float> logits(static_cast<size_t>(nv), -12.0f);
        for (int i = 0; i < 30; ++i) logits[static_cast<size_t>(i * 19 + 5)] = 12.0f - 0.35f * static_cast<float>(i);
        const TopKRow tk = make_exact_topk_row_cpu(logits.data(), nv, true);
        for (float tp : {0.5f, 0.9f, 0.95f}) {
            for (float mp : {0.005f, 0.05f, 0.5f, 1.0f}) {
                Sampling s{};
                s.top_k = 0;
                s.top_p = tp;
                s.min_p = mp;
                s.temperature = 0.8f;
                (void) verify_case(logits, tk, s, empty_hist, 60000ull + static_cast<uint64_t>(tp * 100 + mp * 1000),
                                   "combined_topp_minp");
            }
        }
    }

    // 7. s.top_k > 64 (top_k={65, 100, 1000}), including adversarial test where tokens 1..63 get -100 bias
    //    while 64 tail tokens sit at l_cut.
    {
        const int nv = 4096;
        std::vector<float> logits(static_cast<size_t>(nv), -20.0f);
        for (int i = 0; i < 20; ++i) logits[static_cast<size_t>(i * 11)] = 14.0f - 0.4f * static_cast<float>(i);
        const TopKRow tk = make_exact_topk_row_cpu(logits.data(), nv, true);
        for (int k : {65, 100, 1000}) {
            Sampling s{};
            s.top_k = k;
            s.top_p = 0.95f;
            s.temperature = 0.8f;
            check(verify_case(logits, tk, s, empty_hist, 70000ull + static_cast<uint64_t>(k), "topk_gt64_peaked"),
                  "top_k > 64 peaked certifies");
        }

        // Adversarial: token 0 at 7.0, tokens 1..63 at 5.0 (all biased -100 -> -INF!), 64 tail tokens at 5.0 (= l_cut).
        // With top_k = 65: true top-65 is token 0 + 64 tail tokens (64 * exp(-2) = 8.66 >> 1.0 -> p(0) = 0.103 << 0.95!).
        // Naive (k_eff - m) = 1 would falsely certify token 0; n_above_cut = 1 gives max_tail_in_k = 64 -> safe fallback!
        std::vector<float> adv(static_cast<size_t>(nv), -30.0f);
        adv[0] = 7.0f;
        for (int i = 1; i < 64; ++i) adv[static_cast<size_t>(i)] = 5.0f;
        for (int i = 64; i < 128; ++i) adv[static_cast<size_t>(i)] = 5.0f;
        const TopKRow tk_adv = make_exact_topk_row_cpu(adv.data(), nv, true);
        Sampling s_adv{};
        s_adv.top_k = 65;
        s_adv.top_p = 0.95f;
        s_adv.temperature = 1.0f;
        for (int i = 1; i < 64; ++i) s_adv.logit_bias.emplace_back(i, -100.0f);
        check(!verify_case(adv, tk_adv, s_adv, empty_hist, 70500ull, "topk65_adv_excluded_cand"),
              "top_k=65 adversarial -100 bias on 1..63 safely falls back");
        // Also test without kTopKHasExpSum (pure ub_topk check)
        const TopKRow tk_adv_noexp = make_exact_topk_row_cpu(adv.data(), nv, false);
        check(!verify_case(adv, tk_adv_noexp, s_adv, empty_hist, 70501ull, "topk65_adv_excluded_cand_noexp"),
              "top_k=65 adversarial -100 bias without exp_sum safely falls back");
    }

    // 8. Penalties (repeat/freq/present + m_raw - m_post = 900 underflow adversary)
    {
        const int nv = 4096;
        std::vector<float> logits(static_cast<size_t>(nv), -15.0f);
        for (int i = 0; i < 24; ++i) logits[static_cast<size_t>(i * 13 + 1)] = 15.0f - 0.4f * static_cast<float>(i);
        const TopKRow tk = make_exact_topk_row_cpu(logits.data(), nv, true);
        std::vector<int32_t> hist = {tk.ids[0], tk.ids[1], tk.ids[1], tk.ids[2], 3999, 3998};  // both head & tail tokens
        for (float rep : {1.1f, 1.5f}) {
            for (float freq : {0.1f, 0.5f}) {
                for (float pres : {0.2f, 1.5f, 50.0f}) {
                    Sampling s{};
                    s.top_k = 0;
                    s.top_p = 0.95f;
                    s.temperature = 0.9f;
                    s.penalty_last_n = -1;
                    s.penalty_repeat = rep;
                    s.penalty_freq = freq;
                    s.penalty_present = pres;
                    (void) verify_case(logits, tk, s, hist,
                                       80000ull + static_cast<uint64_t>(rep * 100 + freq * 10 + pres * 1000),
                                       "penalties_sweep");
                }
            }
        }

        // m_raw - m_post = 899 underflow adversary: m_raw=1000, l_cut=100, m_post=101 (via present=899 on id 0).
        // GPU total_exp_sum = 1.0f because expf(100 - 1000) == 0.0f! Must NOT trust GPU sum; must fall back!
        std::vector<float> uflow(static_cast<size_t>(nv), 100.0f);
        uflow[0] = 1000.0f;
        const TopKRow tk_uf = make_exact_topk_row_cpu(uflow.data(), nv, true);
        Sampling s_uf{};
        s_uf.top_k = 0;
        s_uf.top_p = 0.95f;
        s_uf.temperature = 1.0f;
        s_uf.penalty_last_n = -1;
        s_uf.penalty_present = 899.0f;
        std::vector<int32_t> h_uf{0};
        check(!verify_case(uflow, tk_uf, s_uf, h_uf, 80900ull, "penalty_shift_900_adversary"),
              "m_raw-m_post=899 underflow adversary safely falls back");
    }

    // 9. logit_bias (pos/neg/-100 inside top-64, neg outside, pos outside -> fallback, huge +1000 inside top-64)
    {
        const int nv = 4096;
        std::vector<float> logits(static_cast<size_t>(nv), -15.0f);
        for (int i = 0; i < 20; ++i) logits[static_cast<size_t>(i)] = 10.0f - 0.5f * static_cast<float>(i);
        const TopKRow tk = make_exact_topk_row_cpu(logits.data(), nv, true);

        Sampling s_in{};
        s_in.top_k = 0;
        s_in.top_p = 0.95f;
        s_in.temperature = 0.8f;
        s_in.logit_bias = {{0, -100.0f}, {1, +2.0f}, {2, -1.5f}, {3000, -5.0f}};
        check(verify_case(logits, tk, s_in, empty_hist, 90001ull, "bias_in_and_neg_tail"),
              "logit_bias in top-64 + negative tail certifies");

        Sampling s_pos_tail = s_in;
        s_pos_tail.logit_bias.emplace_back(3001, +0.01f);
        check(!verify_case(logits, tk, s_pos_tail, empty_hist, 90002ull, "bias_pos_tail_fallback"),
              "positive logit_bias outside top-64 falls back");

        Sampling s_huge{};
        s_huge.top_k = 0;
        s_huge.top_p = 0.95f;
        s_huge.temperature = 1.0f;
        s_huge.logit_bias = {{5, +1000.0f}};
        check(verify_case(logits, tk, s_huge, empty_hist, 90003ull, "bias_huge_plus1000"),
              "huge +1000 logit_bias inside top-64 certifies");
    }

    // 10. Knife-edge target_lo / target_hi boundaries
    {
        const int nv = 4096;
        std::vector<float> ke(static_cast<size_t>(nv), -25.0f);
        ke[0] = 10.0f;
        ke[1] = 10.0f;
        const TopKRow tk_with = make_exact_topk_row_cpu(ke.data(), nv, true);
        const TopKRow tk_no = make_exact_topk_row_cpu(ke.data(), nv, false);
        for (float tp : {0.5f, std::nextafter(0.5f, 0.0f), std::nextafter(0.5f, 1.0f),
                         0.5f + 1e-6f, 0.5f - 1e-6f, 0.5f + 1e-3f, 0.5f - 1e-3f}) {
            Sampling s{};
            s.top_k = 0;
            s.top_p = tp;
            s.temperature = 1.0f;
            (void) verify_case(ke, tk_with, s, empty_hist, 100000ull + static_cast<uint64_t>(tp * 1e7), "knife_edge_with");
            (void) verify_case(ke, tk_no, s, empty_hist, 100100ull + static_cast<uint64_t>(tp * 1e7), "knife_edge_no");
        }
    }

    // 11. Extreme logits (+/-FLT_MAX, +/-1e6f, sparse -INF, nextafter(1,0), NaN/Inf params, corrupted total_exp_sum)
    {
        const int nv = 1024;
        // +/-FLT_MAX
        std::vector<float> ext(static_cast<size_t>(nv), -FLT_MAX);
        ext[10] = FLT_MAX;
        ext[20] = FLT_MAX;
        const TopKRow tk_ext = make_exact_topk_row_cpu(ext.data(), nv, true);
        Sampling s{};
        s.top_k = 0;
        s.top_p = 0.95f;
        s.temperature = 1.0f;
        (void) verify_case(ext, tk_ext, s, empty_hist, 110001ull, "extreme_flt_max");

        // +/-1e6f
        std::vector<float> e6(static_cast<size_t>(nv), -1e6f);
        e6[5] = 1e6f;
        e6[6] = 1e6f - 1.0f;
        const TopKRow tk_e6 = make_exact_topk_row_cpu(e6.data(), nv, true);
        (void) verify_case(e6, tk_e6, s, empty_hist, 110002ull, "extreme_1e6");

        // Sparse -INFINITY (only 10 finite logits)
        std::vector<float> sp_inf(static_cast<size_t>(nv), -INFINITY);
        for (int i = 0; i < 10; ++i) sp_inf[static_cast<size_t>(i * 97 + 1)] = 8.0f - 0.5f * static_cast<float>(i);
        const TopKRow tk_spi = make_exact_topk_row_cpu(sp_inf.data(), nv, true);
        (void) verify_case(sp_inf, tk_spi, s, empty_hist, 110003ull, "sparse_neg_inf");

        // nextafter(1.0f, 0.0f)
        s.top_p = std::nextafter(1.0f, 0.0f);
        (void) verify_case(sp_inf, tk_spi, s, empty_hist, 110004ull, "nextafter_topp_1");

        // NaN / Inf sampling params -> fallback, RNG untouched
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (int bad = 0; bad < 6; ++bad) {
            Sampling sb{};
            sb.top_k = 0;
            sb.temperature = (bad == 0) ? INFINITY : 1.0f;
            sb.top_p = (bad == 1) ? qnan : ((bad == 2) ? INFINITY : 0.95f);
            sb.min_p = (bad == 3) ? qnan : ((bad == 4) ? INFINITY : ((bad == 5) ? -INFINITY : 0.0f));
            std::mt19937_64 r0(110010ull + static_cast<uint64_t>(bad));
            std::mt19937_64 r1 = r0;
            int32_t tok = -1;
            check(!sp_fast.try_pick_from_topk(tk_e6, nv, sb, empty_hist, r1, tok), "non-finite sampling param falls back");
            check(r1 == r0, "non-finite sampling param left RNG untouched");
        }

        // Unsorted tk.vals -> fallback
        TopKRow tk_unsorted = tk_e6;
        std::swap(tk_unsorted.vals[0], tk_unsorted.vals[1]);
        std::swap(tk_unsorted.ids[0], tk_unsorted.ids[1]);
        s.top_p = 0.95f;
        check(!verify_case(e6, tk_unsorted, s, empty_hist, 110020ull, "unsorted_tk_fallback"),
              "unsorted tk.vals falls back");

        // Corrupted total_exp_sum -> fail closed (too large 1e9f, too small 0.1f, NaN, 0.0f, -1.0f)
        for (float bad_sum : {1e9f, 0.1f, qnan, 0.0f, -1.0f, INFINITY}) {
            TopKRow tk_corrupt = tk_e6;
            tk_corrupt.flags |= kTopKHasExpSum;
            tk_corrupt.total_exp_sum = bad_sum;
            check(!verify_case(e6, tk_corrupt, s, empty_hist, 110030ull, "corrupted_exp_sum_fallback"),
                  "corrupted total_exp_sum fails closed");
        }

        // Corrupted duplicate IDs when !use_stamp must fail closed and leave RNG untouched:
        // (a) biased (logit_bias.size() == 1, !use_stamp, m < n_vocab, unbounded_k)
        {
            TopKRow tk_dup_b = tk_e6;
            tk_dup_b.ids[1] = tk_dup_b.ids[0];
            Sampling s_dup_b{};
            s_dup_b.top_k = 0;
            s_dup_b.top_p = 0.95f;
            s_dup_b.temperature = 1.0f;
            s_dup_b.logit_bias.emplace_back(tk_dup_b.ids[0], -1.0f);
            check(!verify_case(e6, tk_dup_b, s_dup_b, empty_hist, 110040ull, "dup_id_biased_fallback"),
                  "duplicate ID under biased !use_stamp fails closed");
        }
        // (b) m == n_vocab shortcut (!use_stamp, no penalties/bias)
        {
            const int sv = 32;
            std::vector<float> sl(static_cast<size_t>(sv));
            for (int i = 0; i < sv; ++i) sl[static_cast<size_t>(i)] = 3.0f - 0.1f * static_cast<float>(i);
            TopKRow tk_dup_v = make_exact_topk_row_cpu(sl.data(), sv, true);
            tk_dup_v.ids[7] = tk_dup_v.ids[2];
            Sampling s_dup_v{};
            s_dup_v.top_k = 0;
            s_dup_v.top_p = 0.95f;
            s_dup_v.temperature = 1.0f;
            check(!verify_case(sl, tk_dup_v, s_dup_v, empty_hist, 110041ull, "dup_id_fullvocab_fallback"),
                  "duplicate ID under m==n_vocab !use_stamp fails closed");
        }
    }

    // 12. Small vocab (m == n_vocab for n_vocab=32 and 64), including top_p=1.0, min_p=0.0, heavy penalties, -100 bias
    for (int sv : {32, 64}) {
        std::vector<float> sl(static_cast<size_t>(sv));
        for (int i = 0; i < sv; ++i) sl[static_cast<size_t>(i)] = 3.0f - 0.1f * static_cast<float>(i);
        const TopKRow tk = make_exact_topk_row_cpu(sl.data(), sv, true);
        std::vector<int32_t> sh(static_cast<size_t>(sv));
        std::iota(sh.begin(), sh.end(), 0);
        for (int k : {0, 100}) {
            for (float tp : {0.9f, 1.0f}) {
                Sampling s{};
                s.top_k = k;
                s.top_p = tp;
                s.min_p = 0.0f;
                s.temperature = 0.8f;
                s.penalty_last_n = -1;
                s.penalty_present = 10.0f;
                s.logit_bias = {{0, -100.0f}, {sv - 1, -100.0f}};
                check(verify_case(sl, tk, s, sh, 120000ull + static_cast<uint64_t>(sv * 10 + k + int(tp * 10)),
                                  "small_vocab_exact"),
                      "small vocab m==n_vocab certifies");
            }
        }
    }

    // 13. 1,000+ randomized distributions across shapes, vocabs, params, penalties, biases, and GPU sum noise
    {
        const int vocabs[] = {64, 256, 1024, 4096};
        const int top_ks[] = {0, 0, 0, 65, 100, 1000};
        const float top_ps[] = {0.0f, 0.5f, 0.9f, 0.95f, 0.99f, 1.0f};
        const float min_ps[] = {0.0f, 0.0f, 0.005f, 0.05f, 0.5f};
        const float temps[] = {0.3f, 0.7f, 1.0f, 1.8f};

        for (int iter = 0; iter < 1000; ++iter) {
            const int nv = vocabs[iter % 4];
            std::vector<float> logits(static_cast<size_t>(nv));
            const int shape = iter % 5;
            if (shape == 0) {
                fill_peaked_logits(logits, gen);
            } else if (shape == 1) {
                fill_medium_entropy_logits(logits, gen);
            } else if (shape == 2) {
                // Power-law / Zipf-like tail
                std::uniform_real_distribution<float> jit(-0.2f, 0.2f);
                for (int i = 0; i < nv; ++i) {
                    logits[static_cast<size_t>(i)] = 10.0f - 2.5f * std::log(1.0f + static_cast<float>(i)) + jit(gen);
                }
                std::shuffle(logits.begin(), logits.end(), gen);
            } else if (shape == 3) {
                // Flat / uniform high-entropy
                std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
                for (float& x : logits) x = ud(gen);
            } else {
                // Sparse finite + ties + -INFINITY
                std::fill(logits.begin(), logits.end(), -INFINITY);
                const int n_fin = std::min(nv, 12 + (iter % 120));
                std::uniform_int_distribution<int> id_dist(0, nv - 1);
                std::uniform_int_distribution<int> val_bucket(-10, 15);
                for (int i = 0; i < n_fin; ++i) {
                    logits[static_cast<size_t>(id_dist(gen))] = static_cast<float>(val_bucket(gen)) * 0.5f;
                }
            }

            const bool with_exp = (iter % 3) != 0;
            const float noise = ((iter % 7) - 3) * 5e-6f;
            const TopKRow tk = make_exact_topk_row_cpu(logits.data(), nv, with_exp, noise);

            Sampling s{};
            s.top_k = top_ks[iter % 6];
            s.top_p = top_ps[(iter / 6) % 6];
            s.min_p = min_ps[(iter / 36) % 5];
            s.temperature = temps[(iter / 180) % 4];

            std::vector<int32_t> hist;
            if ((iter % 4) == 0 && tk.count >= 4) {
                s.penalty_last_n = (iter % 8 == 0) ? -1 : 16;
                s.penalty_repeat = (iter % 16 == 0) ? 1.2f : 1.0f;
                s.penalty_freq = (iter % 12 == 0) ? 0.15f : 0.0f;
                s.penalty_present = 0.5f;
                hist = {tk.ids[0], tk.ids[2], tk.ids[2], (tk.ids[0] + 77) % nv};
            }
            if ((iter % 5) == 0 && tk.count >= 4) {
                s.logit_bias.emplace_back(tk.ids[1], -0.8f);
                if ((iter % 10) == 0) s.logit_bias.emplace_back(tk.ids[3], +1.2f);
                if ((iter % 15) == 0) s.logit_bias.emplace_back(tk.ids[2], -100.0f);
            }

            (void) verify_case(logits, tk, s, hist, 200000ull + static_cast<uint64_t>(iter), "rand_1000",
                               (iter % 5) == 0);
        }
    }

    check(total_cases >= 1200, "exercised >= 1200 top_k=0/unbounded certification cases");
    std::printf("[PASS] test_sampler_topk0_lossless_cert (cases=%d, certified=%d)\n", total_cases, total_certified);
}

double percentile(std::vector<double>& v, double p) {
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1, static_cast<size_t>(std::floor(p * static_cast<double>(v.size() - 1))));
    return v[idx];
}

void run_bench_case(Sampler& sp_off, Sampler& sp_on, const char* name, int mode) {
    constexpr int kWarmup = 20;
    constexpr int kIters = 200;
    std::vector<std::vector<float>> rows(16, std::vector<float>(static_cast<size_t>(kBenchVocab)));
    std::mt19937_64 gen(mode == 2 ? 717171ull : (mode == 1 ? 919191ull : 818181ull));
    for (auto& r : rows) {
        if (mode == 2) fill_heavy_tail_logits(r, gen);
        else if (mode == 1) fill_medium_entropy_logits(r, gen);
        else fill_peaked_logits(r, gen);
    }
    const std::vector<int32_t> history;
    Sampling s;
    s.top_k = 0;
    s.top_p = 0.95f;
    s.temperature = 1.0f;

    std::mt19937_64 rng(42);
    volatile int sink = 0;
    for (int i = 0; i < kWarmup; ++i) {
        sink = sp_off.pick(rows[static_cast<size_t>(i) % rows.size()].data(), kBenchVocab, s, history, rng);
        sink = sp_on.pick(rows[static_cast<size_t>(i) % rows.size()].data(), kBenchVocab, s, history, rng);
    }

    std::vector<double> t_off, t_on;
    t_off.reserve(kIters);
    t_on.reserve(kIters);
    using Clock = std::chrono::steady_clock;

    for (int i = 0; i < kIters; ++i) {
        const float* data = rows[static_cast<size_t>(i) % rows.size()].data();
        const auto t0 = Clock::now();
        sink = sp_off.pick(data, kBenchVocab, s, history, rng);
        const auto t1 = Clock::now();
        t_off.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

        const auto t2 = Clock::now();
        sink = sp_on.pick(data, kBenchVocab, s, history, rng);
        const auto t3 = Clock::now();
        t_on.push_back(std::chrono::duration<double, std::micro>(t3 - t2).count());
    }
    (void) sink;

    const double off_p50 = percentile(t_off, 0.50);
    const double off_p95 = percentile(t_off, 0.95);
    const double off_p99 = percentile(t_off, 0.99);
    const double on_p50 = percentile(t_on, 0.50);
    const double on_p95 = percentile(t_on, 0.95);
    const double on_p99 = percentile(t_on, 0.99);
    std::printf("[BENCH] %s (V=%d, iters=%d, top_k=0, top_p=0.95, T=1.0):\n"
                "  legacy    p50=%.1f us  p95=%.1f us  p99=%.1f us\n"
                "  fast_topp p50=%.1f us  p95=%.1f us  p99=%.1f us\n"
                "  speedup   p50=%.2fx\n",
                name, kBenchVocab, kIters, off_p50, off_p95, off_p99, on_p50, on_p95, on_p99,
                on_p50 > 0.0 ? off_p50 / on_p50 : 0.0);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    // Run env-var fork test before anything in the parent caches fast_topp_enabled().
    test_env_var_activation();

    Sampler sp_off;
    Sampler sp_on;
    sp_off.set_fast_topp(false);
    sp_on.set_fast_topp(true);

    test_default_off_and_500_rows(sp_off, sp_on);
    test_tie_breaking(sp_off, sp_on);
    test_boundary_ambiguity_fallback(sp_off, sp_on);
    test_high_entropy_overflow_fallback(sp_off, sp_on);
    test_heavy_tail_high_entropy(sp_off, sp_on);
    test_special_floats_and_params(sp_off, sp_on);
    test_penalties_bias_and_grammar(sp_off, sp_on);
    test_verify_leviathan(sp_off, sp_on);
    test_sampler_topk0_lossless_cert();

    if (do_bench) {
        run_bench_case(sp_off, sp_on, "peaked", 0);
        run_bench_case(sp_off, sp_on, "medium_entropy", 1);
        run_bench_case(sp_off, sp_on, "heavy_tail", 2);
    }

    if (g_fail != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}
