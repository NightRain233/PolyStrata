// src/poly/gpu_topk_test.cu - Verification suite for opt-in CUDA GPU exact top-64
// logits selection (STRATA_POLY_GPU_TOPK=1):
//   1. Bit-exact top-64 equality vs CPU full sort across n_vocab={16, 64, 1000, 106496, 248320}
//      and rows={1, 4, 8, 16, 32}, plus invalid-arg & override checks.
//   2. Exact tie-breaking (duplicate floats -> lowest token ID wins), including cross-slice & +/-0.0f ties.
//   3. Legal -INFINITY handling (sparse finite and all--INFINITY -> kTopKOverflow) vs NaN / +Inf
//      detection (kTopKNonFinite) with per-row isolation.
//   4. Massive tie overflow detection (kTopKOverflow) in both Stage 1 (single slice) and Stage 2 (cross-slice).
//   5. CUDA Graph capture & replay parity across mutating device logits buffers.
//   6. Sampler::try_pick_from_topk() & try_verify_leviathan_from_topk() bit-identical token AND
//      mt19937_64 post-state vs Sampler::pick() / verify_leviathan(), plus strict fallback triggers.
#define STRATA_POLY_SAMPLER_STANDALONE 1

#include "gpu_topk.hpp"
#include "sampler.hpp"

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace {

using namespace strata::poly;

static_assert(sizeof(TopKRow) == 528, "TopKRow size must be 528 bytes");

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

TopKRow cpu_exact_topk(const float* row, int n_vocab) {
    TopKRow out{};
    out.count = 0;
    out.flags = 0u;
    out.total_exp_sum = 0.0f;
    out.pad = 0u;
    std::vector<std::pair<float, int32_t>> finite;
    finite.reserve((size_t) std::min(n_vocab, 4096));
    for (int i = 0; i < n_vocab; ++i) {
        const float v = row[i];
        if (std::isfinite(v)) {
            finite.emplace_back(v, (int32_t) i);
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
    const size_t k = std::min<size_t>(finite.size(), (size_t) TopKRow::kCap);
    std::partial_sort(finite.begin(), finite.begin() + (ptrdiff_t) k, finite.end(), by_better);
    out.count = (int32_t) k;
    for (size_t i = 0; i < k; ++i) {
        out.vals[i] = finite[i].first;
        out.ids[i] = finite[i].second;
    }
    double sum = 0.0;
    const float row_max = out.vals[0];
    for (const auto& kv : finite) {
        sum += std::exp((double) (kv.first - row_max));
    }
    out.total_exp_sum = (float) sum;
    out.flags |= kTopKHasExpSum;
    return out;
}

// Test 6 (CPU-only + GPU-fed): Sampler::try_pick_from_topk & try_verify_leviathan_from_topk bit-exactness & fallbacks.
void test_sampler_topk_parity_and_fallbacks(const std::vector<float>* gpu_logits_opt,
                                            const TopKRow* gpu_tk_opt, int gpu_n_vocab) {
    Sampler sp_fast, sp_ref;

    const int n_vocab = gpu_logits_opt ? gpu_n_vocab : 248320;
    std::vector<float> logits;
    TopKRow tk{};
    if (gpu_logits_opt && gpu_tk_opt) {
        logits = *gpu_logits_opt;
        tk = *gpu_tk_opt;
    } else {
        logits.resize((size_t) n_vocab);
        std::mt19937_64 gen(20261223ull);
        std::normal_distribution<float> nd(0.0f, 3.0f);
        for (int i = 0; i < n_vocab; ++i) logits[(size_t) i] = nd(gen);
        // Peak top-30 tokens realistically (typical LLM peaked distribution with >99.8% mass in top-30)
        for (int r = 0; r < 30; ++r) logits[(size_t) (1000 + r * 37)] = 22.0f - 0.25f * (float) r;
        tk = cpu_exact_topk(logits.data(), n_vocab);
    }
    check((tk.flags & (kTopKOverflow | kTopKNonFinite)) == 0u &&
              (tk.flags & kTopKHasExpSum) != 0u && tk.count == TopKRow::kCap,
          "sampler test base TopKRow valid");

    // Realistic history with repeated top candidates and non-candidates
    std::vector<int32_t> history;
    history.reserve(256);
    for (int i = 0; i < 64; ++i) history.push_back(tk.ids[i % 12]);
    for (int i = 0; i < 64; ++i) history.push_back((i * 997) % n_vocab);
    history.push_back(tk.ids[0]);
    history.push_back(tk.ids[0]);
    history.push_back(tk.ids[3]);

    // 6a. Full sampling chain (T=0.6, top_k=20, top_p=0.95, min_p=0.05, repeat=1.1, freq=0.1, present=0.2,
    //     negative + positive + -100 exclusion logit_bias on in-top-64 tokens)
    {
        Sampling s{};
        s.temperature = 0.6f;
        s.top_k = 20;
        s.top_p = 0.95f;
        s.min_p = 0.05f;
        s.penalty_last_n = 128;
        s.penalty_repeat = 1.1f;
        s.penalty_freq = 0.1f;
        s.penalty_present = 0.2f;
        s.logit_bias.emplace_back(tk.ids[1], -0.75f);
        s.logit_bias.emplace_back(tk.ids[2], -100.0f);   // hard exclusion -> -INFINITY
        s.logit_bias.emplace_back(tk.ids[5], +1.25f);    // positive bias on included token
        s.logit_bias.emplace_back(tk.ids[63] == 0 ? 1 : 0, -2.0f);  // negative bias on arbitrary token

        for (uint64_t seed = 1; seed <= 64; ++seed) {
            std::mt19937_64 rng_fast(seed * 0x9E3779B97F4A7C15ull);
            std::mt19937_64 rng_ref = rng_fast;
            int32_t tok_fast = -1;
            const bool ok = sp_fast.try_pick_from_topk(tk, n_vocab, s, history, rng_fast, tok_fast);
            const int32_t tok_ref = (int32_t) sp_ref.pick(logits.data(), n_vocab, s, history, rng_ref);
            check(ok, "6a try_pick_from_topk succeeded");
            check(tok_fast == tok_ref, "6a try_pick_from_topk bit-identical token");
            check(rng_fast == rng_ref, "6a try_pick_from_topk identical mt19937_64 state");
        }
    }

    // 6b. Greedy (T=0) WITH penalties + logit_bias (including negative logits under repeat_penalty)
    {
        Sampling s{};
        s.temperature = 0.0f;
        s.top_k = 20;
        s.penalty_last_n = -1;
        s.penalty_repeat = 1.25f;
        s.penalty_freq = 0.15f;
        s.penalty_present = 0.3f;
        s.logit_bias.emplace_back(tk.ids[0], -100.0f);
        s.logit_bias.emplace_back(tk.ids[4], +0.5f);

        std::mt19937_64 rng_fast(777ull);
        std::mt19937_64 rng_ref = rng_fast;
        int32_t tok_fast = -1;
        const bool ok = sp_fast.try_pick_from_topk(tk, n_vocab, s, history, rng_fast, tok_fast);
        const int32_t tok_ref = (int32_t) sp_ref.pick(logits.data(), n_vocab, s, history, rng_ref);
        check(ok, "6b greedy+penalty+bias try_pick_from_topk succeeded");
        check(tok_fast == tok_ref, "6b greedy+penalty+bias exact token match");
        check(rng_fast == rng_ref, "6b greedy+penalty+bias rng untouched");
    }

    // 6c. Leviathan speculative verification (both multi-candidate q_n=16 and one-hot q_ids=nullptr)
    {
        Sampling s{};
        s.temperature = 0.6f;
        s.top_k = 20;
        s.top_p = 0.95f;
        s.min_p = 0.05f;
        s.penalty_last_n = 128;
        s.penalty_repeat = 1.1f;
        s.penalty_freq = 0.1f;
        s.penalty_present = 0.2f;
        s.logit_bias.emplace_back(tk.ids[3], -0.4f);

        int32_t q_ids[16];
        float q_p[16];
        for (int j = 0; j < 16; ++j) {
            q_ids[j] = tk.ids[j];
            q_p[j] = 1.0f / (float) (j + 2);
        }

        int n_acc = 0, n_rej = 0;
        for (uint64_t seed = 1; seed <= 64; ++seed) {
            const int32_t draft_tok = (seed & 1u) ? tk.ids[0] : tk.ids[4];
            const bool multi_q = (seed % 3u) != 0u;
            std::mt19937_64 rng_fast(seed * 1315423911ull + 7ull);
            std::mt19937_64 rng_ref = rng_fast;
            int32_t tok_fast = -1, tok_ref = -2;
            bool acc_fast = false;
            const bool ok = sp_fast.try_verify_leviathan_from_topk(
                tk, n_vocab, s, history, rng_fast, draft_tok,
                multi_q ? q_ids : nullptr, multi_q ? q_p : nullptr, multi_q ? 16 : 0,
                tok_fast, acc_fast);
            const bool acc_ref = sp_ref.verify_leviathan(
                logits.data(), n_vocab, s, history, rng_ref, draft_tok,
                multi_q ? q_ids : nullptr, multi_q ? q_p : nullptr, multi_q ? 16 : 0,
                tok_ref);
            check(ok, "6c try_verify_leviathan_from_topk succeeded");
            check(acc_fast == acc_ref, "6c Leviathan accept parity");
            check(tok_fast == tok_ref, "6c Leviathan token parity");
            check(rng_fast == rng_ref, "6c Leviathan mt19937_64 state parity");
            if (acc_ref) ++n_acc;
            else ++n_rej;
        }
        check(n_acc > 0 && n_rej > 0, "6c Leviathan exercised both accept and reject branches");
    }

    // 6d. Exact fallback triggers (must return false AND leave rng 100% untouched!)
    {
        Sampling base{};
        base.temperature = 0.6f;
        base.top_k = 20;
        base.top_p = 0.95f;
        base.penalty_last_n = 128;
        base.penalty_present = 0.2f;

        auto expect_fallback = [&](const TopKRow& row_in, const Sampling& s_in,
                                   const int32_t* gmask, const char* why) {
            std::mt19937_64 rng_before(99991ull);
            std::mt19937_64 rng_test = rng_before;
            int32_t tok = -777;
            bool acc = false;
            const bool ok_pick = sp_fast.try_pick_from_topk(row_in, n_vocab, s_in, history, rng_test, tok, gmask);
            check(!ok_pick, why);
            check(rng_test == rng_before, "fallback pick left rng untouched");
            const bool ok_lev = sp_fast.try_verify_leviathan_from_topk(
                row_in, n_vocab, s_in, history, rng_test, row_in.ids[0], nullptr, nullptr, 0, tok, acc, gmask);
            check(!ok_lev, why);
            check(rng_test == rng_before, "fallback leviathan left rng untouched");
        };

        // Grammar mask active
        std::vector<int32_t> dummy_mask((size_t) ((n_vocab + 31) >> 5), -1);
        expect_fallback(tk, base, dummy_mask.data(), "fallback: grammar_mask != nullptr");

        // Overflow flag / NonFinite flag / count == 0
        TopKRow bad_ovf = tk;
        bad_ovf.flags = kTopKOverflow;
        expect_fallback(bad_ovf, base, nullptr, "fallback: kTopKOverflow flag");

        TopKRow bad_nf = tk;
        bad_nf.flags = kTopKNonFinite;
        expect_fallback(bad_nf, base, nullptr, "fallback: kTopKNonFinite flag");

        TopKRow bad_zero = tk;
        bad_zero.count = 0;
        expect_fallback(bad_zero, base, nullptr, "fallback: count == 0");

        // top_k == 0 and top_k == 65 with top_p=0.95 now CERTIFY on live GPU-produced (and CPU) peaked TopKRow!
        for (int tk_val : {0, 65}) {
            Sampling s_cert = base;
            s_cert.top_k = tk_val;
            s_cert.top_p = 0.95f;
            std::mt19937_64 r_fast(77001ull + (uint64_t) tk_val);
            std::mt19937_64 r_ref = r_fast;
            int32_t tok_fast = -1;
            const bool ok_p = sp_fast.try_pick_from_topk(tk, n_vocab, s_cert, history, r_fast, tok_fast);
            const int32_t tok_ref = (int32_t) sp_ref.pick(logits.data(), n_vocab, s_cert, history, r_ref);
            check(ok_p, "6d live peaked top_k=0/65 with top_p=0.95 certifies");
            check(tok_fast == tok_ref, "6d live peaked top_k=0/65 bit-identical token");
            check(r_fast == r_ref, "6d live peaked top_k=0/65 identical rng state");

            std::mt19937_64 rl_fast(78001ull + (uint64_t) tk_val);
            std::mt19937_64 rl_ref = rl_fast;
            int32_t ltok_fast = -1, ltok_ref = -2;
            bool lacc_fast = false;
            const bool ok_l = sp_fast.try_verify_leviathan_from_topk(
                tk, n_vocab, s_cert, history, rl_fast, tk.ids[0], nullptr, nullptr, 0,
                ltok_fast, lacc_fast);
            const bool lacc_ref = sp_ref.verify_leviathan(
                logits.data(), n_vocab, s_cert, history, rl_ref, tk.ids[0], nullptr, nullptr, 0,
                ltok_ref);
            check(ok_l && lacc_fast == lacc_ref && ltok_fast == ltok_ref && rl_fast == rl_ref,
                  "6d live peaked top_k=0/65 Leviathan bit-exact parity");
        }

        // Case C fallbacks: top_k=0 / top_k=65 with top_p=1.0, min_p=0.0
        Sampling s_case_c0 = base;
        s_case_c0.top_k = 0;
        s_case_c0.top_p = 1.0f;
        s_case_c0.min_p = 0.0f;
        expect_fallback(tk, s_case_c0, nullptr, "fallback: Case C top_k=0 top_p=1.0 min_p=0.0");

        Sampling s_case_c65 = s_case_c0;
        s_case_c65.top_k = 65;
        expect_fallback(tk, s_case_c65, nullptr, "fallback: Case C top_k=65 top_p=1.0 min_p=0.0");

        // Flat/high-entropy top_k=0, top_p=0.95 fallback
        {
            std::vector<float> flat_l((size_t) n_vocab, 0.0f);
            for (int i = 0; i < 64; ++i) flat_l[(size_t) i] = 0.001f * (float) (64 - i);
            const TopKRow flat_tk = cpu_exact_topk(flat_l.data(), n_vocab);
            Sampling s_flat = base;
            s_flat.top_k = 0;
            s_flat.top_p = 0.95f;
            s_flat.min_p = 0.0f;
            expect_fallback(flat_tk, s_flat, nullptr, "fallback: flat high-entropy top_k=0 top_p=0.95");
        }

        // Knife-edge top_k=0 fallback (prev_cum right at top_p * Z)
        {
            std::vector<float> ke_l((size_t) n_vocab, -25.0f);
            ke_l[0] = 10.0f;
            ke_l[1] = 10.0f;
            const TopKRow ke_tk = cpu_exact_topk(ke_l.data(), n_vocab);
            Sampling s_ke{};
            s_ke.temperature = 1.0f;
            s_ke.top_k = 0;
            s_ke.top_p = 0.5f;
            expect_fallback(ke_tk, s_ke, nullptr, "fallback: knife-edge top_k=0 top_p=0.5");
        }

        // min_p tail-crossing fallback (l_cut >= nextafter(floor, -INF))
        {
            std::vector<float> mp_l((size_t) n_vocab, 8.0f);
            mp_l[0] = 10.0f;
            for (int i = 1; i < 64; ++i) mp_l[(size_t) i] = 8.0f + 0.01f * (float) (64 - i);
            const TopKRow mp_tk = cpu_exact_topk(mp_l.data(), n_vocab);
            Sampling s_mp{};
            s_mp.temperature = 1.0f;
            s_mp.top_k = 0;
            s_mp.top_p = 1.0f;
            s_mp.min_p = 0.05f;
            expect_fallback(mp_tk, s_mp, nullptr, "fallback: min_p tail-crossing l_cut >= nextafter(floor, -INF)");
        }

        // Corrupted total_exp_sum fails closed
        {
            std::vector<float> p_l((size_t) n_vocab, -20.0f);
            p_l[0] = 10.0f;
            p_l[1] = 9.0f;
            TopKRow c_tk = cpu_exact_topk(p_l.data(), n_vocab);
            Sampling s_c{};
            s_c.temperature = 1.0f;
            s_c.top_k = 0;
            s_c.top_p = 0.95f;
            c_tk.total_exp_sum = 1e9f;
            expect_fallback(c_tk, s_c, nullptr, "fallback: corrupted total_exp_sum=1e9f");
            c_tk.total_exp_sum = 0.1f;
            expect_fallback(c_tk, s_c, nullptr, "fallback: corrupted total_exp_sum=0.1f");
            c_tk.total_exp_sum = std::numeric_limits<float>::quiet_NaN();
            expect_fallback(c_tk, s_c, nullptr, "fallback: corrupted total_exp_sum=NaN");
        }

        // Non-monotone penalties
        Sampling s_rep_lt1 = base;
        s_rep_lt1.penalty_repeat = 0.9f;
        expect_fallback(tk, s_rep_lt1, nullptr, "fallback: penalty_repeat < 1");

        Sampling s_freq_neg = base;
        s_freq_neg.penalty_freq = -0.1f;
        expect_fallback(tk, s_freq_neg, nullptr, "fallback: penalty_freq < 0");

        Sampling s_pres_neg = base;
        s_pres_neg.penalty_present = -0.1f;
        expect_fallback(tk, s_pres_neg, nullptr, "fallback: penalty_present < 0");

        Sampling s_rep_inf = base;
        s_rep_inf.penalty_repeat = INFINITY;
        expect_fallback(tk, s_rep_inf, nullptr, "fallback: penalty_repeat == +INFINITY");

        Sampling s_freq_inf = base;
        s_freq_inf.penalty_freq = INFINITY;
        expect_fallback(tk, s_freq_inf, nullptr, "fallback: penalty_freq == +INFINITY");

        Sampling s_pres_inf = base;
        s_pres_inf.penalty_present = INFINITY;
        expect_fallback(tk, s_pres_inf, nullptr, "fallback: penalty_present == +INFINITY");

        // Positive logit_bias on an excluded token
        int32_t excluded_id = -1;
        for (int id = 0; id < n_vocab; ++id) {
            bool in_tk = false;
            for (int j = 0; j < tk.count; ++j)
                if (tk.ids[j] == id) in_tk = true;
            if (!in_tk) {
                excluded_id = id;
                break;
            }
        }
        check(excluded_id >= 0, "found excluded token id");
        Sampling s_pos_excl = base;
        s_pos_excl.logit_bias.emplace_back(excluded_id, +0.01f);
        expect_fallback(tk, s_pos_excl, nullptr, "fallback: positive logit_bias on excluded token");

        // Boundary certificate failure: penalize enough top-64 entries so rank 20 drops <= tk.vals[63]
        Sampling s_bdry = base;
        s_bdry.penalty_last_n = -1;
        s_bdry.penalty_present = 50.0f;
        std::vector<int32_t> all_top_hist(tk.ids, tk.ids + tk.count);
        {
            std::mt19937_64 rng_before(55555ull);
            std::mt19937_64 rng_test = rng_before;
            int32_t tok = -1;
            const bool ok = sp_fast.try_pick_from_topk(tk, n_vocab, s_bdry, all_top_hist, rng_test, tok);
            check(!ok, "fallback: boundary certificate violated by heavy penalty");
            check(rng_test == rng_before, "fallback: boundary violation left rng untouched");
        }
    }

    // 6e. Small vocab where tk.count == n_vocab (all tokens present -> boundary check relaxed)
    {
        const int sv = 32;
        std::vector<float> sl((size_t) sv);
        for (int i = 0; i < sv; ++i) sl[(size_t) i] = -1.0f + 0.1f * (float) i;
        TopKRow stk = cpu_exact_topk(sl.data(), sv);
        Sampling s{};
        s.temperature = 0.7f;
        s.top_k = 16;
        s.top_p = 0.9f;
        s.penalty_last_n = 32;
        s.penalty_present = 5.0f;   // pushes ALL top tokens below stk.vals[31], still exact because m == n_vocab!
        std::vector<int32_t> sh(sv);
        std::iota(sh.begin(), sh.end(), 0);
        std::mt19937_64 rng_fast(4242ull);
        std::mt19937_64 rng_ref = rng_fast;
        int32_t tok_fast = -1;
        const bool ok = sp_fast.try_pick_from_topk(stk, sv, s, sh, rng_fast, tok_fast);
        const int32_t tok_ref = (int32_t) sp_ref.pick(sl.data(), sv, s, sh, rng_ref);
        check(ok, "6e small vocab m==n_vocab succeeded despite heavy penalty");
        check(tok_fast == tok_ref, "6e small vocab bit-identical token");
        check(rng_fast == rng_ref, "6e small vocab identical rng state");
    }

    std::printf("[PASS] test_sampler_topk_parity_and_fallbacks (n_vocab=%d)\n", n_vocab);
}

void test_sampler_topk0_lossless_cert() {
    Sampler sp_fast, sp_ref;
    sp_ref.set_fast_topp(false);

    int total_cases = 0;
    int total_certified = 0;

    auto make_tk = [](const float* row, int n_vocab, bool with_exp, float noise) {
        TopKRow tk = cpu_exact_topk(row, n_vocab);
        if (!with_exp) {
            tk.flags &= ~kTopKHasExpSum;
            tk.total_exp_sum = 0.0f;
        } else if ((tk.flags & kTopKHasExpSum) != 0u && noise != 0.0f) {
            tk.total_exp_sum = (float) ((double) tk.total_exp_sum * (1.0 + (double) noise));
        }
        return tk;
    };

    auto verify_case = [&](const std::vector<float>& logits, const TopKRow& tk, const Sampling& s,
                           const std::vector<int32_t>& history, uint64_t seed, const char* label,
                           bool check_siblings = true, bool check_lev = true) -> bool {
        const int n_vocab = (int) logits.size();
        ++total_cases;

        std::mt19937_64 r_fast(seed);
        std::mt19937_64 r_before = r_fast;
        int32_t tok_fast = -777;
        const bool ok_pick = sp_fast.try_pick_from_topk(tk, n_vocab, s, history, r_fast, tok_fast);
        if (ok_pick) {
            ++total_certified;
            std::mt19937_64 r_ref(seed);
            const int32_t tok_ref = (int32_t) sp_ref.pick(logits.data(), n_vocab, s, history, r_ref);
            if (tok_fast != tok_ref || r_fast != r_ref) {
                std::fprintf(stderr, "FAIL [%s]: try_pick_from_topk mismatch (fast=%d ref=%d seed=%llu)\n",
                             label, tok_fast, tok_ref, (unsigned long long) seed);
                ++g_fail;
            }
        } else if (r_fast != r_before) {
            std::fprintf(stderr, "FAIL [%s]: try_pick_from_topk touched RNG on fallback\n", label);
            ++g_fail;
        }

        const int q_n = std::min(16, tk.count);
        int32_t q_ids[16];
        float q_p[16];
        for (int j = 0; j < q_n; ++j) {
            q_ids[j] = tk.ids[j];
            q_p[j] = 1.0f / (float) (j + 2);
        }
        const int32_t draft_tok = (q_n > 0) ? q_ids[(int) (seed % (uint64_t) q_n)] : 0;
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
            check(ok_lev == ok_pick, "topk0 cert: ok_lev == ok_pick");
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

        if (check_siblings && q_n >= 3) {
            const int n_sib = 3;
            int32_t sib_toks[3] = {q_ids[0], q_ids[1], q_ids[2]};
            TreeNodeProposal props[3]{};
            for (int c = 0; c < n_sib; ++c) {
                props[c].q_n = std::min(4, q_n);
                for (int j = 0; j < props[c].q_n; ++j) {
                    props[c].q_ids[j] = q_ids[(c + j) % q_n];
                    props[c].q_p[j] = 1.0f / (float) (j + 2);
                }
            }
            std::mt19937_64 rs_fast(seed ^ 0x5A5A5A5Aull);
            std::mt19937_64 rs_before = rs_fast;
            ResidualVerifyResult res_fast{};
            const bool ok_sib = sp_fast.try_verify_leviathan_siblings_from_topk(
                tk, n_vocab, s, history, rs_fast, sib_toks, props, n_sib, res_fast);
            check(ok_sib == ok_pick, "topk0 cert: ok_sib == ok_pick");
            if (ok_sib) {
                std::mt19937_64 rs_ref(seed ^ 0x5A5A5A5Aull);
                const ResidualVerifyResult res_ref = sp_ref.verify_leviathan_siblings(
                    logits.data(), n_vocab, s, history, rs_ref, sib_toks, props, n_sib);
                if (res_fast.accepted != res_ref.accepted ||
                    res_fast.accepted_child_idx != res_ref.accepted_child_idx ||
                    res_fast.token != res_ref.token || rs_fast != rs_ref) {
                    std::fprintf(stderr, "FAIL [%s]: try_verify_leviathan_siblings_from_topk mismatch\n", label);
                    ++g_fail;
                }
            } else if (rs_fast != rs_before) {
                std::fprintf(stderr, "FAIL [%s]: try_verify_leviathan_siblings_from_topk touched RNG on fallback\n", label);
                ++g_fail;
            }
        }
        return ok_pick;
    };

    const std::vector<int32_t> empty_hist;
    std::mt19937_64 gen(20270102ull);

    // 1. Peaked LLM distributions (n_vocab=248320): top_k=0, top_p={0,0.5,0.9,0.95,0.99}, T={0.6,1.0,1.5}
    {
        const int nv = 248320;
        std::vector<float> logits((size_t) nv);
        std::uniform_real_distribution<float> bg(-22.0f, -10.0f);
        std::uniform_real_distribution<float> jit(-0.5f, 0.5f);
        std::uniform_int_distribution<int> pos_d(0, nv - 1);
        int p_tot = 0, p_cert = 0;
        for (int row = 0; row < 10; ++row) {
            for (float& x : logits) x = bg(gen);
            for (int i = 0; i < 24; ++i) logits[(size_t) pos_d(gen)] = 15.0f - 0.6f * (float) i + jit(gen);
            const TopKRow tk = make_tk(logits.data(), nv, true, (row & 1) ? 1.5e-5f : -1.5e-5f);
            for (float tp : {0.0f, 0.5f, 0.9f, 0.95f, 0.99f}) {
                for (float temp : {0.6f, 1.0f, 1.5f}) {
                    Sampling s{};
                    s.top_k = 0;
                    s.top_p = tp;
                    s.temperature = temp;
                    ++p_tot;
                    if (verify_case(logits, tk, s, empty_hist, 10000ull + (uint64_t) p_tot, "peaked_248k",
                                    (p_tot % 5) == 0, (p_tot % 3) == 0))
                        ++p_cert;
                }
            }
        }
        check((double) p_cert / (double) p_tot > 0.90, "peaked 248k top_k=0 certification rate > 90%");
    }

    // 2. Medium-entropy & heavy-tail (with and without kTopKHasExpSum) + flat fallback at n_vocab=248320
    {
        const int nv = 248320;
        std::vector<float> logits((size_t) nv);
        for (int row = 0; row < 6; ++row) {
            std::uniform_real_distribution<float> bg(-24.0f, -12.0f);
            for (float& x : logits) x = bg(gen);
            const int head = (row & 1) ? 400 : 120;
            for (int i = 0; i < head; ++i) logits[(size_t) ((i * 577 + row * 19) % nv)] = 12.0f - 0.03f * (float) i;
            const TopKRow tk_w = make_tk(logits.data(), nv, true, 0.0f);
            const TopKRow tk_n = make_tk(logits.data(), nv, false, 0.0f);
            for (float tp : {0.5f, 0.9f, 0.95f, 0.99f}) {
                Sampling s{};
                s.top_k = 0;
                s.top_p = tp;
                s.temperature = 1.0f;
                const uint64_t k = (uint64_t) (row * 16 + (int) (tp * 100));
                (void) verify_case(logits, tk_w, s, empty_hist, 20000ull + k, "med_with", (row % 3) == 0, (row & 1) == 0);
                (void) verify_case(logits, tk_n, s, empty_hist, 21000ull + k, "med_no", false, (row & 1) == 1);
            }
        }
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        for (float& x : logits) x = ud(gen);
        const TopKRow tk_f = make_tk(logits.data(), nv, true, 0.0f);
        Sampling sf{};
        sf.top_k = 0;
        sf.top_p = 0.95f;
        sf.temperature = 1.0f;
        check(!verify_case(logits, tk_f, sf, empty_hist, 22000ull, "flat_248k"), "flat 248k falls back");
    }

    // 3. Adversarial suite: Case B (min_p + m_post<=l_cut), Case C, combined top_p+min_p, top_k>64 -100 bias,
    //    m_raw-m_post=899 underflow, logit_bias (+1000, neg/pos tail), extreme floats, small vocab m==n_vocab.
    {
        const int nv = 4096;
        // Case B certified + m_post<=l_cut with min_p=2.0 fallback
        std::vector<float> peaked((size_t) nv, -15.0f);
        for (int i = 0; i < 16; ++i) peaked[(size_t) (i * 7 + 3)] = 10.0f - 0.5f * (float) i;
        const TopKRow tk_p = make_tk(peaked.data(), nv, true, 0.0f);
        for (float mp : {0.005f, 0.05f, 1.0f, 2.0f}) {
            Sampling s{};
            s.top_k = 0;
            s.top_p = 1.0f;
            s.min_p = mp;
            s.temperature = 0.8f;
            check(verify_case(peaked, tk_p, s, empty_hist, 30000ull + (uint64_t) (mp * 1000.f), "case_b_cert"),
                  "Case B peaked certifies");
        }
        std::vector<float> pdrop((size_t) nv, 5.0f);
        pdrop[0] = 6.0f;
        const TopKRow tk_pd = make_tk(pdrop.data(), nv, true, 0.0f);
        Sampling s_pd{};
        s_pd.top_k = 0;
        s_pd.top_p = 1.0f;
        s_pd.min_p = 2.0f;
        s_pd.temperature = 1.0f;
        s_pd.penalty_last_n = -1;
        s_pd.penalty_present = 2.0f;
        check(!verify_case(pdrop, tk_pd, s_pd, {0}, 30100ull, "case_b_mpost_le_lcut"), "Case B m_post<=l_cut falls back");

        // Adversarial top_k=65 with tokens 1..63 biased -100 while 64 tail tokens sit at l_cut
        std::vector<float> adv((size_t) nv, -30.0f);
        adv[0] = 7.0f;
        for (int i = 1; i < 128; ++i) adv[(size_t) i] = 5.0f;
        const TopKRow tk_adv = make_tk(adv.data(), nv, true, 0.0f);
        Sampling s_adv{};
        s_adv.top_k = 65;
        s_adv.top_p = 0.95f;
        s_adv.temperature = 1.0f;
        for (int i = 1; i < 64; ++i) s_adv.logit_bias.emplace_back(i, -100.0f);
        check(!verify_case(adv, tk_adv, s_adv, empty_hist, 30200ull, "topk65_adv_bias"), "top_k=65 adv -100 falls back");

        // m_raw - m_post = 899 underflow adversary
        std::vector<float> uflow((size_t) nv, 100.0f);
        uflow[0] = 1000.0f;
        const TopKRow tk_uf = make_tk(uflow.data(), nv, true, 0.0f);
        Sampling s_uf{};
        s_uf.top_k = 0;
        s_uf.top_p = 0.95f;
        s_uf.temperature = 1.0f;
        s_uf.penalty_last_n = -1;
        s_uf.penalty_present = 899.0f;
        check(!verify_case(uflow, tk_uf, s_uf, {0}, 30300ull, "shift_899_adv"), "shift_diff=899 adversary falls back");

        // Huge +1000 logit_bias inside top-64 & negative tail bias
        Sampling s_bias{};
        s_bias.top_k = 0;
        s_bias.top_p = 0.95f;
        s_bias.temperature = 1.0f;
        s_bias.logit_bias = {{tk_p.ids[2], +1000.0f}, {3999, -5.0f}};
        check(verify_case(peaked, tk_p, s_bias, empty_hist, 30400ull, "bias_plus1000"), "huge +1000 bias certifies");

        // Extreme logits (+/-FLT_MAX, +/-1e6f, sparse -INF, nextafter(1,0))
        std::vector<float> ext(1024, -FLT_MAX);
        ext[10] = FLT_MAX;
        ext[20] = FLT_MAX;
        Sampling s_ext{};
        s_ext.top_k = 0;
        s_ext.top_p = 0.95f;
        s_ext.temperature = 1.0f;
        (void) verify_case(ext, make_tk(ext.data(), 1024, true, 0.0f), s_ext, empty_hist, 30500ull, "ext_fltmax");

        std::vector<float> spi(1024, -INFINITY);
        for (int i = 0; i < 10; ++i) spi[(size_t) (i * 97 + 1)] = 8.0f - 0.5f * (float) i;
        s_ext.top_p = std::nextafter(1.0f, 0.0f);
        (void) verify_case(spi, make_tk(spi.data(), 1024, true, 0.0f), s_ext, empty_hist, 30501ull, "sparse_nextafter1");

        // Small vocab m == n_vocab (32 and 64)
        for (int sv : {32, 64}) {
            std::vector<float> sl((size_t) sv);
            for (int i = 0; i < sv; ++i) sl[(size_t) i] = 3.0f - 0.1f * (float) i;
            const TopKRow stk = make_tk(sl.data(), sv, true, 0.0f);
            std::vector<int32_t> sh((size_t) sv);
            std::iota(sh.begin(), sh.end(), 0);
            Sampling ss{};
            ss.top_k = 0;
            ss.top_p = 1.0f;
            ss.min_p = 0.0f;
            ss.temperature = 0.8f;
            ss.penalty_last_n = -1;
            ss.penalty_present = 10.0f;
            ss.logit_bias = {{0, -100.0f}};
            check(verify_case(sl, stk, ss, sh, 30600ull + (uint64_t) sv, "small_vocab_full"), "m==n_vocab certifies");
        }
    }

    // 4. 1,000 randomized distributions across shapes, vocabs, top_k/top_p/min_p/T, penalties, biases, GPU noise
    {
        const int vocabs[] = {64, 256, 1024, 4096};
        const int top_ks[] = {0, 0, 0, 65, 100, 1000};
        const float top_ps[] = {0.0f, 0.5f, 0.9f, 0.95f, 0.99f, 1.0f};
        const float min_ps[] = {0.0f, 0.0f, 0.005f, 0.05f, 0.5f};
        const float temps[] = {0.3f, 0.7f, 1.0f, 1.8f};
        for (int iter = 0; iter < 1000; ++iter) {
            const int nv = vocabs[iter % 4];
            std::vector<float> logits((size_t) nv);
            const int shape = iter % 5;
            if (shape == 0) {
                std::uniform_real_distribution<float> bg(-20.0f, -10.0f);
                for (float& x : logits) x = bg(gen);
                for (int i = 0; i < std::min(nv, 20); ++i) logits[(size_t) ((i * 37 + iter) % nv)] = 15.0f - 0.6f * (float) i;
            } else if (shape == 1) {
                std::uniform_real_distribution<float> bg(-22.0f, -12.0f);
                for (float& x : logits) x = bg(gen);
                for (int i = 0; i < std::min(nv, 120); ++i) logits[(size_t) ((i * 29 + iter) % nv)] = 10.0f - 0.08f * (float) i;
            } else if (shape == 2) {
                for (int i = 0; i < nv; ++i) logits[(size_t) i] = 10.0f - 2.5f * std::log(1.0f + (float) i);
                std::shuffle(logits.begin(), logits.end(), gen);
            } else if (shape == 3) {
                std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
                for (float& x : logits) x = ud(gen);
            } else {
                std::fill(logits.begin(), logits.end(), -INFINITY);
                const int n_fin = std::min(nv, 12 + (iter % 100));
                std::uniform_int_distribution<int> id_d(0, nv - 1);
                std::uniform_int_distribution<int> vb(-10, 15);
                for (int i = 0; i < n_fin; ++i) logits[(size_t) id_d(gen)] = (float) vb(gen) * 0.5f;
            }

            const bool with_exp = (iter % 3) != 0;
            const float noise = ((iter % 7) - 3) * 5e-6f;
            const TopKRow tk = make_tk(logits.data(), nv, with_exp, noise);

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
            (void) verify_case(logits, tk, s, hist, 100000ull + (uint64_t) iter, "rand_1000", (iter % 5) == 0);
        }
    }

    check(total_cases >= 1200, "exercised >= 1200 top_k=0/unbounded certification cases");
    std::printf("[PASS] test_sampler_topk0_lossless_cert (cases=%d, certified=%d)\n", total_cases, total_certified);
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)

bool compare_topk_exact(const TopKRow& got, const TopKRow& ref, const char* label, int row) {
    if (got.flags != ref.flags) {
        std::fprintf(stderr, "FAIL [%s row=%d]: flags got=0x%x expected=0x%x\n", label, row, got.flags, ref.flags);
        ++g_fail;
        return false;
    }
    if (got.count != ref.count) {
        std::fprintf(stderr, "FAIL [%s row=%d]: count got=%d expected=%d\n", label, row, got.count, ref.count);
        ++g_fail;
        return false;
    }
    for (int i = 0; i < ref.count; ++i) {
        uint32_t gb = 0, rb = 0;
        std::memcpy(&gb, &got.vals[i], sizeof(gb));
        std::memcpy(&rb, &ref.vals[i], sizeof(rb));
        if (got.ids[i] != ref.ids[i] || got.vals[i] != ref.vals[i] ||
            (got.vals[i] != 0.0f && gb != rb)) {
            std::fprintf(stderr,
                         "FAIL [%s row=%d rank=%d]: got=(id=%d, val=%.9g/0x%08x) ref=(id=%d, val=%.9g/0x%08x)\n",
                         label, row, i, got.ids[i], got.vals[i], gb, ref.ids[i], ref.vals[i], rb);
            ++g_fail;
            return false;
        }
    }
    if ((ref.flags & kTopKHasExpSum) != 0u) {
        const double gsum = (double) got.total_exp_sum;
        const double rsum = (double) ref.total_exp_sum;
        const double tol = 1e-4 * rsum + 1e-6;
        if (!std::isfinite(got.total_exp_sum) || !(got.total_exp_sum > 0.0f) || std::fabs(gsum - rsum) > tol) {
            std::fprintf(stderr, "FAIL [%s row=%d]: total_exp_sum got=%.9g ref=%.9g (tol=%.3g)\n",
                         label, row, gsum, rsum, tol);
            ++g_fail;
            return false;
        }
    } else if (got.total_exp_sum != 0.0f) {
        std::fprintf(stderr, "FAIL [%s row=%d]: error row total_exp_sum got=%.9g expected=0\n",
                     label, row, (double) got.total_exp_sum);
        ++g_fail;
        return false;
    }
    return true;
}

void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

void run_gpu_topk_and_verify(const std::vector<float>& h_logits, int n_vocab, int rows,
                             const char* label, std::vector<TopKRow>* out_rows = nullptr) {
    float* d_logits = nullptr;
    void* d_part = nullptr;
    TopKRow* d_out = nullptr;
    TopKRow* h_out = nullptr;

    const size_t logits_bytes = (size_t) rows * (size_t) n_vocab * sizeof(float);
    const size_t part_bytes = gpu_topk_part_bytes(rows);
    check(part_bytes > 0, "gpu_topk_part_bytes > 0");

    ck(cudaMalloc(&d_logits, logits_bytes), "malloc logits");
    ck(cudaMalloc(&d_part, part_bytes), "malloc part");
    ck(cudaMalloc(&d_out, (size_t) rows * sizeof(TopKRow)), "malloc out");
    ck(cudaMallocHost(&h_out, (size_t) rows * sizeof(TopKRow)), "mallocHost out");

    ck(cudaMemcpy(d_logits, h_logits.data(), logits_bytes, cudaMemcpyHostToDevice), "h2d logits");
    const bool launched = gpu_topk_rows(d_logits, n_vocab, rows, d_part, d_out, nullptr);
    check(launched, "gpu_topk_rows launched");
    ck(cudaMemcpy(h_out, d_out, (size_t) rows * sizeof(TopKRow), cudaMemcpyDeviceToHost), "d2h out");
    ck(cudaDeviceSynchronize(), "sync");

    for (int r = 0; r < rows; ++r) {
        const TopKRow ref = cpu_exact_topk(h_logits.data() + (size_t) r * (size_t) n_vocab, n_vocab);
        compare_topk_exact(h_out[r], ref, label, r);
    }
    if (out_rows) out_rows->assign(h_out, h_out + rows);

    ck(cudaFreeHost(h_out), "freeHost out");
    ck(cudaFree(d_out), "free out");
    ck(cudaFree(d_part), "free part");
    ck(cudaFree(d_logits), "free logits");
}

void test_gpu_exact_shapes() {
    // Invalid argument checks + override checks
    check(gpu_topk_part_bytes(0) == 0, "part_bytes(0) == 0");
    check(gpu_topk_part_bytes(-5) == 0, "part_bytes(-5) == 0");
    float dummy = 0.0f;
    TopKRow dummy_out{};
    check(!gpu_topk_rows(nullptr, 64, 1, &dummy, &dummy_out, nullptr), "null logits returns false");
    check(!gpu_topk_rows(&dummy, 0, 1, &dummy, &dummy_out, nullptr), "n_vocab<=0 returns false");
    check(!gpu_topk_rows(&dummy, 64, 0, &dummy, &dummy_out, nullptr), "rows<=0 returns false");
    check(!gpu_topk_rows(&dummy, 64, 1, nullptr, &dummy_out, nullptr), "null scratch returns false");
    check(!gpu_topk_rows(&dummy, 64, 1, &dummy, nullptr, nullptr), "null out returns false");

    gpu_topk_set_override(0);
    check(!gpu_topk_enabled(), "override(0) disables gpu_topk");
    gpu_topk_set_override(1);
    check(gpu_topk_enabled(), "override(1) enables gpu_topk");
    gpu_topk_set_override(-1);

    const int vocabs[] = {16, 64, 1000, 106496, 248320};
    const int row_counts[] = {1, 4, 8, 16, 32};

    std::mt19937_64 gen(123456789ull);
    std::normal_distribution<float> nd(0.0f, 4.0f);

    for (int v : vocabs) {
        for (int rows : row_counts) {
            if (v >= 106496 && rows == 32) {
                // Still run rows=32 x 248320 (31.8 MB) to verify full grid!
            }
            std::vector<float> h((size_t) rows * (size_t) v);
            for (float& x : h) x = nd(gen);
            // Inject distinct peaks at varied locations (start, middle, end of slices).
            // Row 3 of exact_v248320_r8 gets realistic LLM peak separation (>99.99% mass in top-32) so
            // live CUDA-kernel TopKRow certifies top_k=0/65 with top_p=0.95 directly.
            for (int r = 0; r < rows; ++r) {
                float* row = h.data() + (size_t) r * (size_t) v;
                const int peaks = std::min(v, 32);
                const float peak_base = (v == 248320 && rows == 8 && r == 3) ? 24.0f : 15.0f;
                for (int p = 0; p < peaks; ++p) {
                    const int idx = (int) (((uint64_t) (r + 1) * 7919ull + (uint64_t) p * 3571ull) % (uint64_t) v);
                    row[idx] = peak_base + 0.125f * (float) p;
                }
            }
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "exact_v%d_r%d", v, rows);
            std::vector<TopKRow> gpu_out;
            run_gpu_topk_and_verify(h, v, rows, lbl, (v == 248320 && rows == 8) ? &gpu_out : nullptr);
            if (v == 248320 && rows == 8) {
                std::vector<float> row3(h.begin() + 3 * (ptrdiff_t) v, h.begin() + 4 * (ptrdiff_t) v);
                test_sampler_topk_parity_and_fallbacks(&row3, &gpu_out[3], v);
            }
        }
    }
    std::printf("[PASS] test_gpu_exact_shapes (vocabs={16,64,1000,106496,248320}, rows={1,4,8,16,32})\n");
}

void test_gpu_tie_breaking() {
    const int n_vocab = 248320;
    const int rows = 4;
    std::vector<float> h((size_t) rows * (size_t) n_vocab);
    for (int r = 0; r < rows; ++r) {
        float* row = h.data() + (size_t) r * (size_t) n_vocab;
        for (int i = 0; i < n_vocab; ++i) {
            row[i] = -20.0f - 1e-4f * (float) i;
        }
    }

    // Row 0: 100 identical max floats (42.0f) across all 32 slices -> lowest 64 IDs must win in ascending ID order.
    {
        float* r0 = h.data();
        for (int i = 0; i < 100; ++i) {
            const int idx = (i * 2477 + 13) % n_vocab;
            r0[idx] = 42.0f;
        }
    }
    // Row 1: 80 identical floats within slice 0 (all <= 512 buffer cap) -> lowest 64 IDs in slice 0 must win.
    {
        float* r1 = h.data() + (size_t) n_vocab;
        for (int i = 0; i < 80; ++i) r1[5 + i * 7] = 7.5f;
    }
    // Row 2: +0.0f and -0.0f ties among top values, mixed with distinct negative finite logits.
    {
        float* r2 = h.data() + 2 * (size_t) n_vocab;
        for (int i = 0; i < 90; ++i) {
            const int idx = i * 2500 + 17;
            r2[idx] = (i & 1) ? -0.0f : +0.0f;
        }
    }
    // Row 3: exact ties at rank 63/64 boundary (10 ties at top + 60 ties at value 5.0f).
    {
        float* r3 = h.data() + 3 * (size_t) n_vocab;
        for (int i = 0; i < 10; ++i) r3[100 + i * 10000] = 20.0f;
        for (int i = 0; i < 60; ++i) r3[50 + i * 4000] = 5.0f;
    }

    run_gpu_topk_and_verify(h, n_vocab, rows, "tie_breaking");
    std::printf("[PASS] test_gpu_tie_breaking\n");
}

void test_gpu_neg_inf_and_nonfinite() {
    const int n_vocab = 106496;
    const int rows = 9;
    std::vector<float> h((size_t) rows * (size_t) n_vocab, -INFINITY);

    // Row 0: only 12 finite elements scattered across vocab, rest legal -INFINITY -> count == 12, kTopKHasExpSum.
    for (int i = 0; i < 12; ++i) h[(size_t) (i * 8000 + 3)] = -3.0f + 0.5f * (float) i;

    // Row 1: 120 finite elements, rest -INFINITY -> count == 64, kTopKHasExpSum.
    {
        float* r1 = h.data() + (size_t) n_vocab;
        for (int i = 0; i < 120; ++i) r1[i * 811 + 5] = (float) (i % 37) - 10.0f;
    }

    // Row 2: ALL -INFINITY -> count == 0, flags == kTopKOverflow.
    // (already initialized to -INFINITY)

    // Row 3: normal finite logits + ONE quiet NaN -> count == 0, flags == kTopKNonFinite.
    {
        float* r3 = h.data() + 3 * (size_t) n_vocab;
        for (int i = 0; i < n_vocab; ++i) r3[i] = -10.0f + 1e-4f * (float) i;
        r3[54321] = std::numeric_limits<float>::quiet_NaN();
    }

    // Row 4: normal finite logits + ONE +INFINITY -> count == 0, flags == kTopKNonFinite.
    {
        float* r4 = h.data() + 4 * (size_t) n_vocab;
        for (int i = 0; i < n_vocab; ++i) r4[i] = 1.0f - 1e-5f * (float) i;
        r4[n_vocab - 1] = INFINITY;
    }

    // Row 5: clean finite row after bad rows (verifies strict per-row isolation!).
    {
        float* r5 = h.data() + 5 * (size_t) n_vocab;
        for (int i = 0; i < n_vocab; ++i) r5[i] = -100.0f + 1e-4f * (float) i;
        r5[777] = 99.0f;
    }

    // Row 6: extreme normal finite values (-FLT_MAX, +FLT_MAX, +/-FLT_MIN) mixed with -INFINITY.
    {
        float* r6 = h.data() + 6 * (size_t) n_vocab;
        r6[10] = -FLT_MAX;
        r6[20] = -FLT_MIN;
        r6[30] = FLT_MIN;
        r6[40] = FLT_MAX;
        r6[50] = -FLT_MAX;
    }

    // Row 7: Stage-2 cross-slice deep subnormal/underflow rescaling (block 0 peak +10.0f,
    //        blocks 1..31 distinct finite values around -78..-90 so s_part_max - row_max in [-100, -88]).
    {
        float* r7 = h.data() + 7 * (size_t) n_vocab;
        for (int i = 0; i < n_vocab; ++i) r7[i] = -80.0f - 1e-4f * (float) i;
        r7[0] = 10.0f;
        r7[3328] = -78.0f;  // slice 1 max -> diff == -88.0f (FP32 subnormal expf boundary)
        r7[6656] = -80.0f;  // slice 2 max -> diff == -90.0f (deep underflow)
    }

    // Row 8: all-finite-equals--FLT_MAX across two distinct slices, rest -INFINITY -> count=2, total_exp_sum=2.0f.
    {
        float* r8 = h.data() + 8 * (size_t) n_vocab;
        r8[100] = -FLT_MAX;
        r8[50000] = -FLT_MAX;
    }

    std::vector<TopKRow> got;
    run_gpu_topk_and_verify(h, n_vocab, rows, "neg_inf_nonfinite", &got);
    auto valid_flags = [](uint32_t f) {
        return (f & (kTopKOverflow | kTopKNonFinite)) == 0u && (f & kTopKHasExpSum) != 0u;
    };
    check(got[0].count == 12 && valid_flags(got[0].flags), "row 0 sparse -INFINITY exact count=12");
    check(got[1].count == 64 && valid_flags(got[1].flags), "row 1 120-finite -INFINITY exact count=64");
    check(got[2].count == 0 && (got[2].flags & kTopKOverflow) != 0u, "row 2 all -INFINITY sets kTopKOverflow");
    check(got[3].count == 0 && (got[3].flags & kTopKNonFinite) != 0u, "row 3 NaN sets kTopKNonFinite");
    check(got[4].count == 0 && (got[4].flags & kTopKNonFinite) != 0u, "row 4 +Inf sets kTopKNonFinite");
    check(got[5].count == 64 && valid_flags(got[5].flags) && got[5].ids[0] == 777, "row 5 isolated from row 3/4 errors");
    check(got[6].count == 5 && valid_flags(got[6].flags) && got[6].ids[0] == 40 && got[6].total_exp_sum == 1.0f,
          "row 6 +/-FLT_MAX exact total_exp_sum == 1.0f with kTopKHasExpSum");
    check(got[7].count == 64 && valid_flags(got[7].flags) && got[7].ids[0] == 0 &&
              std::fabs(got[7].total_exp_sum - 1.0f) <= 1e-5f,
          "row 7 Stage-2 deep subnormal/underflow rescaling exact");
    check(got[8].count == 2 && valid_flags(got[8].flags) && got[8].ids[0] == 100 && got[8].ids[1] == 50000 &&
              got[8].total_exp_sum == 2.0f,
          "row 8 all-finite -FLT_MAX exact count=2 total_exp_sum == 2.0f");
    std::printf("[PASS] test_gpu_neg_inf_and_nonfinite\n");
}

void test_gpu_overflow_detection() {
    const int n_vocab = 248320;
    const int rows = 3;
    std::vector<float> h((size_t) rows * (size_t) n_vocab, -5.0f);

    // Row 0: 1,000 identical max floats inside slice 0 over distinct background -> Stage 1 overflow (> 512 buffer cap).
    {
        float* r0 = h.data();
        for (int i = 0; i < n_vocab; ++i) r0[i] = -100.0f + 1e-4f * (float) i;
        for (int i = 0; i < 1000; ++i) r0[i] = 10.0f;
    }

    // Row 1: 1,024 identical max floats spread evenly across all 32 slices (32 per slice over distinct background ->
    // passes Stage 1, overflows Stage 2's 512 buffer cap!).
    {
        float* r1 = h.data() + (size_t) n_vocab;
        for (int i = 0; i < n_vocab; ++i) r1[i] = -100.0f + 1e-4f * (float) i;
        const int chunk = (((n_vocab + 31) / 32) + 31) & ~31;
        for (int b = 0; b < 32; ++b) {
            const int base = b * chunk;
            for (int j = 0; j < 32 && base + j < n_vocab; ++j) {
                r1[base + j] = 12.0f;
            }
        }
    }

    // Row 2: clean finite row alongside overflowed rows.
    {
        float* r2 = h.data() + 2 * (size_t) n_vocab;
        for (int i = 0; i < n_vocab; ++i) r2[i] = -100.0f + 1e-4f * (float) i;
    }

    float* d_logits = nullptr;
    void* d_part = nullptr;
    TopKRow* d_out = nullptr;
    TopKRow* h_out = nullptr;
    const size_t logits_bytes = h.size() * sizeof(float);
    ck(cudaMalloc(&d_logits, logits_bytes), "malloc ovf logits");
    ck(cudaMalloc(&d_part, gpu_topk_part_bytes(rows)), "malloc ovf part");
    ck(cudaMalloc(&d_out, (size_t) rows * sizeof(TopKRow)), "malloc ovf out");
    ck(cudaMallocHost(&h_out, (size_t) rows * sizeof(TopKRow)), "mallocHost ovf out");

    ck(cudaMemcpy(d_logits, h.data(), logits_bytes, cudaMemcpyHostToDevice), "h2d ovf");
    check(gpu_topk_rows(d_logits, n_vocab, rows, d_part, d_out, nullptr), "ovf launch ok");
    ck(cudaMemcpy(h_out, d_out, (size_t) rows * sizeof(TopKRow), cudaMemcpyDeviceToHost), "d2h ovf");
    ck(cudaDeviceSynchronize(), "sync ovf");

    check(h_out[0].count == 0 && (h_out[0].flags & kTopKOverflow) != 0u &&
              (h_out[0].flags & kTopKHasExpSum) == 0u && h_out[0].total_exp_sum == 0.0f,
          "Stage 1 massive tie overflow flagged");
    check(h_out[1].count == 0 && (h_out[1].flags & kTopKOverflow) != 0u &&
              (h_out[1].flags & kTopKHasExpSum) == 0u && h_out[1].total_exp_sum == 0.0f,
          "Stage 2 cross-slice massive tie overflow flagged");
    const TopKRow ref2 = cpu_exact_topk(h.data() + 2 * (size_t) n_vocab, n_vocab);
    compare_topk_exact(h_out[2], ref2, "overflow_row2_isolated", 2);

    ck(cudaFreeHost(h_out), "freeHost ovf");
    ck(cudaFree(d_out), "free ovf out");
    ck(cudaFree(d_part), "free ovf part");
    ck(cudaFree(d_logits), "free ovf logits");
    std::printf("[PASS] test_gpu_overflow_detection (Stage 1 + Stage 2)\n");
}

void test_gpu_cuda_graph_parity() {
    const int n_vocab = 248320;
    const int rows = 8;
    const size_t logits_bytes = (size_t) rows * (size_t) n_vocab * sizeof(float);

    float* d_logits = nullptr;
    void* d_part = nullptr;
    TopKRow* d_out = nullptr;
    TopKRow* h_out = nullptr;
    cudaStream_t st = nullptr;

    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream create");
    ck(cudaMalloc(&d_logits, logits_bytes), "malloc graph logits");
    ck(cudaMalloc(&d_part, gpu_topk_part_bytes(rows)), "malloc graph part");
    ck(cudaMalloc(&d_out, (size_t) rows * sizeof(TopKRow)), "malloc graph out");
    ck(cudaMallocHost(&h_out, (size_t) rows * sizeof(TopKRow)), "mallocHost graph out");

    // Capture gpu_topk_rows + compact TopKRow D2H into a CUDA Graph.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
    check(gpu_topk_rows(d_logits, n_vocab, rows, d_part, d_out, st), "captured gpu_topk_rows");
    ck(cudaMemcpyAsync(h_out, d_out, (size_t) rows * sizeof(TopKRow), cudaMemcpyDeviceToHost, st), "captured d2h");
    ck(cudaStreamEndCapture(st, &graph), "end capture");
    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate graph");

    // Replay 3 times with completely different logit distributions (random, ties, NaN row).
    std::mt19937_64 gen(7777777ull);
    std::normal_distribution<float> nd(0.0f, 5.0f);
    std::vector<float> h_in((size_t) rows * (size_t) n_vocab);

    for (int iter = 0; iter < 3; ++iter) {
        for (float& x : h_in) x = nd(gen);
        if (iter == 1) {
            // Inject exact ties in row 2
            float* r2 = h_in.data() + 2 * (size_t) n_vocab;
            for (int k = 0; k < 80; ++k) r2[k * 3001 + 11] = 30.0f;
        } else if (iter == 2) {
            // Inject +Inf in row 5
            h_in[5 * (size_t) n_vocab + 12345] = INFINITY;
        }
        ck(cudaMemcpyAsync(d_logits, h_in.data(), logits_bytes, cudaMemcpyHostToDevice, st), "h2d graph replay");
        ck(cudaGraphLaunch(exec, st), "graph launch");
        ck(cudaStreamSynchronize(st), "graph sync");

        for (int r = 0; r < rows; ++r) {
            const TopKRow ref = cpu_exact_topk(h_in.data() + (size_t) r * (size_t) n_vocab, n_vocab);
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "cuda_graph_iter%d", iter);
            compare_topk_exact(h_out[r], ref, lbl, r);
        }
    }

    ck(cudaGraphExecDestroy(exec), "destroy graphExec");
    ck(cudaGraphDestroy(graph), "destroy graph");
    ck(cudaFreeHost(h_out), "freeHost graph");
    ck(cudaFree(d_out), "free graph out");
    ck(cudaFree(d_part), "free graph part");
    ck(cudaFree(d_logits), "free graph logits");
    ck(cudaStreamDestroy(st), "destroy stream");
    std::printf("[PASS] test_gpu_cuda_graph_parity (3 replays x %d rows x %d vocab)\n", rows, n_vocab);
}

#endif  // !__HIP_PLATFORM_AMD__ && !STRATA_USE_HIP

}  // namespace

int main() {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    check(!gpu_topk_enabled(), "HIP stub gpu_topk_enabled() returns false");
    check(gpu_topk_part_bytes(8) == 0, "HIP stub gpu_topk_part_bytes() returns 0");
    check(!gpu_topk_rows(nullptr, 64, 1, nullptr, nullptr, nullptr), "HIP stub gpu_topk_rows() returns false");
    test_sampler_topk_parity_and_fallbacks(nullptr, nullptr, 0);
    test_sampler_topk0_lossless_cert();
    if (g_fail != 0) {
        std::fprintf(stderr, "poly_gpu_topk_test: %d failure(s) on HIP stub/CPU suite\n", g_fail);
        return 1;
    }
    std::printf("poly_gpu_topk_test: HIP stub + CPU Sampler tests PASSED (skipping CUDA GPU tests, rc=77)\n");
    return 77;
#else
    int n_dev = 0;
    const cudaError_t dev_err = cudaGetDeviceCount(&n_dev);
    if (dev_err != cudaSuccess || n_dev <= 0) {
        (void) cudaGetLastError();
        test_sampler_topk_parity_and_fallbacks(nullptr, nullptr, 0);
        test_sampler_topk0_lossless_cert();
        if (g_fail != 0) {
            std::fprintf(stderr, "poly_gpu_topk_test: %d failure(s) on CPU Sampler suite\n", g_fail);
            return 1;
        }
        std::printf("poly_gpu_topk_test: no CUDA GPU available; CPU Sampler suite PASSED (rc=77)\n");
        return 77;
    }

    test_gpu_exact_shapes();
    test_gpu_tie_breaking();
    test_gpu_neg_inf_and_nonfinite();
    test_gpu_overflow_detection();
    test_gpu_cuda_graph_parity();
    test_sampler_topk0_lossless_cert();

    if (g_fail != 0) {
        std::fprintf(stderr, "poly_gpu_topk_test: %d FAILURE(S)\n", g_fail);
        return 1;
    }
    std::printf("poly_gpu_topk_test: ALL TESTS PASSED\n");
    return 0;
#endif
}
