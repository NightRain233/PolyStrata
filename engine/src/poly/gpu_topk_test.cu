// src/poly/gpu_topk_test.cu - Verification & micro-benchmark suite for opt-in CUDA GPU exact top-64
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
//   7. --bench mode timing rows={1, 4, 8, 16, 32} x 248,320 on GPU (kernel + compact D2H vs full D2H).
#define STRATA_POLY_SAMPLER_STANDALONE 1

#include "gpu_topk.hpp"
#include "sampler.hpp"

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace strata::poly;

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
        // Peak top-30 tokens realistically (typical LLM peaked distribution)
        for (int r = 0; r < 30; ++r) logits[(size_t) (1000 + r * 37)] = 18.0f - 0.25f * (float) r;
        tk = cpu_exact_topk(logits.data(), n_vocab);
    }
    check(tk.flags == 0u && tk.count == TopKRow::kCap, "sampler test base TopKRow valid");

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

        // top_k == 0 or top_k > tk.count
        Sampling s_tk0 = base;
        s_tk0.top_k = 0;
        expect_fallback(tk, s_tk0, nullptr, "fallback: top_k == 0");

        Sampling s_tk65 = base;
        s_tk65.top_k = 65;
        expect_fallback(tk, s_tk65, nullptr, "fallback: top_k > 64");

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
            // Inject distinct peaks at varied locations (start, middle, end of slices)
            for (int r = 0; r < rows; ++r) {
                float* row = h.data() + (size_t) r * (size_t) v;
                const int peaks = std::min(v, 32);
                for (int p = 0; p < peaks; ++p) {
                    const int idx = (int) (((uint64_t) (r + 1) * 7919ull + (uint64_t) p * 3571ull) % (uint64_t) v);
                    row[idx] = 15.0f + 0.125f * (float) p;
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
    const int rows = 6;
    std::vector<float> h((size_t) rows * (size_t) n_vocab, -INFINITY);

    // Row 0: only 12 finite elements scattered across vocab, rest legal -INFINITY -> count == 12, flags == 0.
    for (int i = 0; i < 12; ++i) h[(size_t) (i * 8000 + 3)] = -3.0f + 0.5f * (float) i;

    // Row 1: 120 finite elements, rest -INFINITY -> count == 64, flags == 0.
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

    std::vector<TopKRow> got;
    run_gpu_topk_and_verify(h, n_vocab, rows, "neg_inf_nonfinite", &got);
    check(got[0].count == 12 && got[0].flags == 0u, "row 0 sparse -INFINITY exact count=12");
    check(got[1].count == 64 && got[1].flags == 0u, "row 1 120-finite -INFINITY exact count=64");
    check(got[2].count == 0 && (got[2].flags & kTopKOverflow) != 0u, "row 2 all -INFINITY sets kTopKOverflow");
    check(got[3].count == 0 && (got[3].flags & kTopKNonFinite) != 0u, "row 3 NaN sets kTopKNonFinite");
    check(got[4].count == 0 && (got[4].flags & kTopKNonFinite) != 0u, "row 4 +Inf sets kTopKNonFinite");
    check(got[5].count == 64 && got[5].flags == 0u && got[5].ids[0] == 777, "row 5 isolated from row 3/4 errors");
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

    check(h_out[0].count == 0 && (h_out[0].flags & kTopKOverflow) != 0u, "Stage 1 massive tie overflow flagged");
    check(h_out[1].count == 0 && (h_out[1].flags & kTopKOverflow) != 0u, "Stage 2 cross-slice massive tie overflow flagged");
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

void run_bench() {
    const int n_vocab = 248320;
    const int row_counts[] = {1, 4, 8, 16, 32};
    const int max_rows = 32;
    const size_t max_bytes = (size_t) max_rows * (size_t) n_vocab * sizeof(float);

    float* d_logits = nullptr;
    float* h_full = nullptr;
    void* d_part = nullptr;
    TopKRow* d_out = nullptr;
    TopKRow* h_out = nullptr;
    cudaStream_t st = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;

    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "bench stream");
    ck(cudaEventCreate(&ev0), "bench ev0");
    ck(cudaEventCreate(&ev1), "bench ev1");
    ck(cudaMalloc(&d_logits, max_bytes), "bench d_logits");
    ck(cudaMallocHost(&h_full, max_bytes), "bench h_full");
    ck(cudaMalloc(&d_part, gpu_topk_part_bytes(max_rows)), "bench d_part");
    ck(cudaMalloc(&d_out, (size_t) max_rows * sizeof(TopKRow)), "bench d_out");
    ck(cudaMallocHost(&h_out, (size_t) max_rows * sizeof(TopKRow)), "bench h_out");

    std::mt19937_64 gen(42ull);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for (size_t i = 0; i < (size_t) max_rows * (size_t) n_vocab; ++i) h_full[i] = nd(gen);
    ck(cudaMemcpy(d_logits, h_full, max_bytes, cudaMemcpyHostToDevice), "bench h2d");

    std::printf("\n=== GPU Top-64 Benchmark (n_vocab=%d, 200 iters after 20 warmup) ===\n", n_vocab);
    std::printf("%6s | %12s | %15s | %15s | %10s\n",
                "rows", "kernel (us)", "kern+topkD2H", "full FP32 D2H", "speedup");
    std::printf("-------+--------------+-----------------+-----------------+-----------\n");

    constexpr int kWarmup = 20;
    constexpr int kIters = 200;

    for (int rows : row_counts) {
        const size_t full_bytes = (size_t) rows * (size_t) n_vocab * sizeof(float);
        const size_t topk_bytes = (size_t) rows * sizeof(TopKRow);

        // 1. Kernel only (CUDA Graph)
        cudaGraph_t g_k = nullptr, g_kd = nullptr, g_full = nullptr;
        cudaGraphExec_t e_k = nullptr, e_kd = nullptr, e_full = nullptr;

        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "cap k");
        gpu_topk_rows(d_logits, n_vocab, rows, d_part, d_out, st);
        ck(cudaStreamEndCapture(st, &g_k), "end k");
        ck(cudaGraphInstantiate(&e_k, g_k, nullptr, nullptr, 0), "inst k");

        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "cap kd");
        gpu_topk_rows(d_logits, n_vocab, rows, d_part, d_out, st);
        ck(cudaMemcpyAsync(h_out, d_out, topk_bytes, cudaMemcpyDeviceToHost, st), "d2h topk");
        ck(cudaStreamEndCapture(st, &g_kd), "end kd");
        ck(cudaGraphInstantiate(&e_kd, g_kd, nullptr, nullptr, 0), "inst kd");

        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "cap full");
        ck(cudaMemcpyAsync(h_full, d_logits, full_bytes, cudaMemcpyDeviceToHost, st), "d2h full");
        ck(cudaStreamEndCapture(st, &g_full), "end full");
        ck(cudaGraphInstantiate(&e_full, g_full, nullptr, nullptr, 0), "inst full");

        auto time_exec = [&](cudaGraphExec_t e) -> float {
            for (int i = 0; i < kWarmup; ++i) ck(cudaGraphLaunch(e, st), "warm");
            ck(cudaStreamSynchronize(st), "warm sync");
            ck(cudaEventRecord(ev0, st), "ev0");
            for (int i = 0; i < kIters; ++i) ck(cudaGraphLaunch(e, st), "iter");
            ck(cudaEventRecord(ev1, st), "ev1");
            ck(cudaEventSynchronize(ev1), "ev1 sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            return (ms * 1000.0f) / (float) kIters;
        };

        const float us_k = time_exec(e_k);
        const float us_kd = time_exec(e_kd);
        const float us_full = time_exec(e_full);
        std::printf("%6d | %9.2f us | %12.2f us | %12.2f us | %8.2fx\n",
                    rows, us_k, us_kd, us_full, us_full / std::max(0.01f, us_kd));

        ck(cudaGraphExecDestroy(e_k), "de k");
        ck(cudaGraphDestroy(g_k), "dg k");
        ck(cudaGraphExecDestroy(e_kd), "de kd");
        ck(cudaGraphDestroy(g_kd), "dg kd");
        ck(cudaGraphExecDestroy(e_full), "de full");
        ck(cudaGraphDestroy(g_full), "dg full");
    }

    // CPU sampling timing comparison (single-thread 1 row x 248,320, T=0.6, top_k=20, top_p=0.95, presence_penalty=0.2)
    {
        Sampler sp_fast, sp_ref;
        Sampling s{};
        s.temperature = 0.6f;
        s.top_k = 20;
        s.top_p = 0.95f;
        s.penalty_last_n = 2048;
        s.penalty_present = 0.2f;
        std::vector<int32_t> hist(2048);
        for (int i = 0; i < 2048; ++i) hist[(size_t) i] = (i * 131) % n_vocab;

        // Populate h_out[0] for row 0
        gpu_topk_rows(d_logits, n_vocab, 1, d_part, d_out, st);
        ck(cudaMemcpyAsync(h_out, d_out, sizeof(TopKRow), cudaMemcpyDeviceToHost, st), "bench topk0");
        ck(cudaStreamSynchronize(st), "bench sync0");
        const TopKRow tk0 = h_out[0];

        std::mt19937_64 rng1(12345ull), rng2(12345ull);
        int32_t sink = 0;
        for (int i = 0; i < 10; ++i) {
            sp_fast.try_pick_from_topk(tk0, n_vocab, s, hist, rng1, sink);
            sink ^= sp_ref.pick(h_full, n_vocab, s, hist, rng2);
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 200; ++i) {
            int32_t tok = 0;
            sp_fast.try_pick_from_topk(tk0, n_vocab, s, hist, rng1, tok);
            sink ^= tok;
        }
        const auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < 200; ++i) {
            sink ^= sp_ref.pick(h_full, n_vocab, s, hist, rng2);
        }
        const auto t2 = std::chrono::steady_clock::now();
        const double fast_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 200.0;
        const double ref_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / 200.0;
        std::printf("\nCPU Sampler (1 row, n_vocab=%d, hist=2048, presence_penalty=0.2): "
                    "try_pick_from_topk=%.2f us vs full pick=%.2f us (%.1fx faster; sink=%d)\n",
                    n_vocab, fast_us, ref_us, ref_us / std::max(0.01, fast_us), sink);
    }

    ck(cudaEventDestroy(ev0), "ev0");
    ck(cudaEventDestroy(ev1), "ev1");
    ck(cudaFreeHost(h_out), "h_out");
    ck(cudaFree(d_out), "d_out");
    ck(cudaFree(d_part), "d_part");
    ck(cudaFreeHost(h_full), "h_full");
    ck(cudaFree(d_logits), "d_logits");
    ck(cudaStreamDestroy(st), "st");
}

#endif  // !__HIP_PLATFORM_AMD__ && !STRATA_USE_HIP

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    }

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    (void) bench;
    check(!gpu_topk_enabled(), "HIP stub gpu_topk_enabled() returns false");
    check(gpu_topk_part_bytes(8) == 0, "HIP stub gpu_topk_part_bytes() returns 0");
    check(!gpu_topk_rows(nullptr, 64, 1, nullptr, nullptr, nullptr), "HIP stub gpu_topk_rows() returns false");
    test_sampler_topk_parity_and_fallbacks(nullptr, nullptr, 0);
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
    if (bench && g_fail == 0) run_bench();

    if (g_fail != 0) {
        std::fprintf(stderr, "poly_gpu_topk_test: %d FAILURE(S)\n", g_fail);
        return 1;
    }
    std::printf("poly_gpu_topk_test: ALL TESTS PASSED\n");
    return 0;
#endif
}
