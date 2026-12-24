// src/poly/sampler_fast_topp_test.cpp - Standalone CPU parity tests and microbenchmark for STRATA_POLY_FAST_TOPP.
#define STRATA_POLY_SAMPLER_STANDALONE 1
#include "sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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
