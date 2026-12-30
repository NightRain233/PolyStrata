// metal/poly_tests/gpu_topk_metal_test.cpp - Verification & Gate 0 micro-benchmark suite for
// Metal GPU exact top-64 logits selection (STRATA_POLY_GPU_TOPK; default ON on apple10-ultra-96g+, OFF elsewhere):
//   1. Bit-exact top-64 equality vs CPU full sort across n_vocab={1, 17, 64, 1024, 248320}
//      and rows={1, 5, 64, 256}, sub-slice offset (r0 > 0) parity, invalid-arg & override checks.
//   2. Exact tie-breaking (duplicate floats -> lowest token ID wins), including cross-slice,
//      single-slice, +/-0.0f ties, and rank 63/64 boundary ties.
//   3. Legal -INFINITY handling (sparse finite and all--INFINITY -> kTopKOverflow), extreme finite
//      values (+/-FLT_MAX, +/-FLT_MIN), and NaN / +Inf detection (kTopKNonFinite) with per-row isolation.
//   4. Massive tie overflow detection (kTopKOverflow) in both Stage 1 (single slice) and Stage 2 (cross-slice).
//   5. Metal Graph (ICB) capture & replay parity across mutating device logits buffers.
//   6. Sampler::try_pick_from_topk() & try_verify_leviathan_from_topk() bit-identical token AND
//      mt19937_64 post-state vs Sampler::pick() / verify_leviathan() across T=0.6, top_k=20/40/64,
//      top_p=0.95, min_p=0.05, one-hot & 16-candidate q, plus strict fallback triggers.
//   7. Gate 0 micro-benchmark timing readout at rows=5 and rows=246, n_vocab=248320 (ms/call).
#define STRATA_POLY_SAMPLER_STANDALONE 1

#include "gpu_topk.hpp"
#include "../src/poly/hw_topo.hpp"
#include "sampler.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"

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
#include <string>
#include <utility>
#include <vector>

namespace {

namespace g = strata::gpu;
using namespace strata::poly;

static_assert(sizeof(TopKRow) == 520, "TopKRow size must be 520 bytes");

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void ck(g::Error err, const char* what) {
    if (err != g::kSuccess) {
        std::fprintf(stderr, "METAL RUNTIME ERROR (%s): %s\n", what, g::error_string(err));
        std::exit(1);
    }
}

TopKRow cpu_exact_topk(const float* row, int n_vocab) {
    TopKRow out{};
    out.count = 0;
    out.flags = 0u;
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
    return out;
}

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

void run_gpu_topk_and_verify(const std::vector<float>& h_logits, int n_vocab, int rows,
                             const char* label, std::vector<TopKRow>* out_rows = nullptr) {
    float* d_logits = nullptr;
    void* d_part = nullptr;
    TopKRow* d_out = nullptr;
    TopKRow* h_out = nullptr;

    const size_t logits_bytes = static_cast<size_t>(rows) * static_cast<size_t>(n_vocab) * sizeof(float);
    const size_t part_bytes = gpu_topk_part_bytes(rows);
    const size_t out_bytes = static_cast<size_t>(rows) * sizeof(TopKRow);
    check(part_bytes > 0, "gpu_topk_part_bytes > 0");

    ck(g::malloc_device(&d_logits, logits_bytes), "malloc logits");
    ck(g::malloc_device_raw(&d_part, part_bytes), "malloc part");
    ck(g::malloc_device(&d_out, out_bytes), "malloc out");
    ck(g::malloc_host(&h_out, out_bytes), "mallocHost out");

    ck(g::memcpy_sync(d_logits, h_logits.data(), logits_bytes, g::kHostToDevice), "h2d logits");
    const bool launched = gpu_topk_rows(d_logits, n_vocab, rows, d_part, d_out, nullptr);
    check(launched, "gpu_topk_rows launched");
    ck(g::memcpy_sync(h_out, d_out, out_bytes, g::kDeviceToHost), "d2h out");
    ck(g::device_synchronize(), "sync");

    for (int r = 0; r < rows; ++r) {
        const TopKRow ref = cpu_exact_topk(h_logits.data() + static_cast<size_t>(r) * static_cast<size_t>(n_vocab),
                                           n_vocab);
        compare_topk_exact(h_out[r], ref, label, r);
    }
    if (out_rows) out_rows->assign(h_out, h_out + rows);

    ck(g::free_host(h_out), "freeHost out");
    ck(g::free_device(d_out), "free out");
    ck(g::free_device(d_part), "free part");
    ck(g::free_device(d_logits), "free logits");
}

// Test 6: Sampler::try_pick_from_topk & try_verify_leviathan_from_topk bit-exactness & fallbacks.
void test_sampler_topk_parity_and_fallbacks(const std::vector<float>& logits, const TopKRow& tk, int n_vocab) {
    Sampler sp_fast, sp_ref;
    check(tk.flags == 0u && tk.count == TopKRow::kCap, "sampler test base TopKRow valid");

    // Realistic history with repeated top candidates and non-candidates.
    std::vector<int32_t> history;
    history.reserve(256);
    for (int i = 0; i < 64; ++i) history.push_back(tk.ids[i % 12]);
    for (int i = 0; i < 64; ++i) history.push_back((i * 997) % n_vocab);
    history.push_back(tk.ids[0]);
    history.push_back(tk.ids[0]);
    history.push_back(tk.ids[3]);

    // 6a. Sampling chain across top_k={20, 40} with T=0.6, top_p=0.95, min_p=0.05, penalties, and logit_bias.
    for (int top_k : {20, 40}) {
        Sampling s{};
        s.temperature = 0.6f;
        s.top_k = top_k;
        s.top_p = 0.95f;
        s.min_p = 0.05f;
        s.penalty_last_n = 128;
        s.penalty_repeat = 1.1f;
        s.penalty_freq = 0.1f;
        s.penalty_present = 0.2f;
        s.logit_bias.emplace_back(tk.ids[1], -0.75f);
        s.logit_bias.emplace_back(tk.ids[2], -100.0f);   // hard exclusion -> -INFINITY
        s.logit_bias.emplace_back(tk.ids[5], +1.25f);    // positive bias on included token
        s.logit_bias.emplace_back(tk.ids[63] == 0 ? 1 : 0, -2.0f);

        for (uint64_t seed = 1; seed <= 32; ++seed) {
            std::mt19937_64 rng_fast(seed * 0x9E3779B97F4A7C15ull + static_cast<uint64_t>(top_k));
            std::mt19937_64 rng_ref = rng_fast;
            int32_t tok_fast = -1;
            const bool ok = sp_fast.try_pick_from_topk(tk, n_vocab, s, history, rng_fast, tok_fast);
            const int32_t tok_ref = static_cast<int32_t>(sp_ref.pick(logits.data(), n_vocab, s, history, rng_ref));
            check(ok, "6a try_pick_from_topk succeeded");
            check(tok_fast == tok_ref, "6a try_pick_from_topk bit-identical token");
            check(rng_fast == rng_ref, "6a try_pick_from_topk identical mt19937_64 state");
        }
    }

    // 6a-64. top_k=64:
    //   - On n_vocab > 64 without boundary lift, kth_logit == tk.vals[63] triggers strict boundary fallback
    //     leaving rng untouched (because an excluded 65th token could tie with tk.vals[63]).
    //   - On n_vocab == 64 (m == n_vocab), top_k=64 succeeds with bit-identical token and rng state.
    {
        Sampling s64{};
        s64.temperature = 0.6f;
        s64.top_k = 64;
        s64.top_p = 0.95f;
        s64.min_p = 0.05f;
        std::mt19937_64 rng_before(64001ull);
        std::mt19937_64 rng_test = rng_before;
        int32_t tok = -1;
        const bool ok_large = sp_fast.try_pick_from_topk(tk, n_vocab, s64, history, rng_test, tok);
        check(!ok_large, "6a-64 top_k=64 on large vocab triggers exact boundary fallback");
        check(rng_test == rng_before, "6a-64 boundary fallback left rng untouched");

        const int v64 = 64;
        std::vector<float> l64(static_cast<size_t>(v64));
        for (int i = 0; i < v64; ++i) l64[static_cast<size_t>(i)] = 10.0f - 0.15f * static_cast<float>(i);
        std::vector<TopKRow> gpu64;
        run_gpu_topk_and_verify(l64, v64, 1, "sampler_v64", &gpu64);
        std::vector<int32_t> h64{0, 1, 2, 3};
        for (uint64_t seed = 1; seed <= 16; ++seed) {
            std::mt19937_64 rng_fast(seed * 999983ull);
            std::mt19937_64 rng_ref = rng_fast;
            int32_t tok_fast = -1;
            const bool ok = sp_fast.try_pick_from_topk(gpu64[0], v64, s64, h64, rng_fast, tok_fast);
            const int32_t tok_ref = static_cast<int32_t>(sp_ref.pick(l64.data(), v64, s64, h64, rng_ref));
            check(ok, "6a-64 top_k=64 on v=64 succeeded");
            check(tok_fast == tok_ref, "6a-64 top_k=64 on v=64 bit-identical token");
            check(rng_fast == rng_ref, "6a-64 top_k=64 on v=64 identical mt19937_64 state");
        }
    }

    // 6b. Greedy (T=0) WITH penalties + logit_bias.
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
        const int32_t tok_ref = static_cast<int32_t>(sp_ref.pick(logits.data(), n_vocab, s, history, rng_ref));
        check(ok, "6b greedy+penalty+bias try_pick_from_topk succeeded");
        check(tok_fast == tok_ref, "6b greedy+penalty+bias exact token match");
        check(rng_fast == rng_ref, "6b greedy+penalty+bias rng untouched");
    }

    // 6c. Leviathan speculative verification (both 16-candidate q_n=16 and one-hot q_ids=nullptr).
    for (int top_k : {20, 40}) {
        Sampling s{};
        s.temperature = 0.6f;
        s.top_k = top_k;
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
            q_p[j] = 1.0f / static_cast<float>(j + 2);
        }

        int n_acc = 0, n_rej = 0;
        const int32_t draft_choices[3] = {tk.ids[12], tk.ids[13], tk.ids[0]};
        for (uint64_t seed = 1; seed <= 64; ++seed) {
            const int32_t draft_tok = draft_choices[seed % 3u];
            const bool multi_q = (seed & 1u) != 0u;
            std::mt19937_64 rng_fast(seed * 1315423911ull + 7ull + static_cast<uint64_t>(top_k));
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

    // 6d. Exact fallback triggers (must return false AND leave rng 100% untouched).
    {
        Sampling base{};
        base.temperature = 0.6f;
        base.top_k = 20;
        base.top_p = 0.95f;
        base.min_p = 0.05f;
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

        std::vector<int32_t> dummy_mask(static_cast<size_t>((n_vocab + 31) >> 5), -1);
        expect_fallback(tk, base, dummy_mask.data(), "fallback: grammar_mask != nullptr");

        TopKRow bad_ovf = tk;
        bad_ovf.flags = kTopKOverflow;
        expect_fallback(bad_ovf, base, nullptr, "fallback: kTopKOverflow flag");

        TopKRow bad_nf = tk;
        bad_nf.flags = kTopKNonFinite;
        expect_fallback(bad_nf, base, nullptr, "fallback: kTopKNonFinite flag");

        TopKRow bad_zero = tk;
        bad_zero.count = 0;
        expect_fallback(bad_zero, base, nullptr, "fallback: count == 0");

        Sampling s_tk0 = base;
        s_tk0.top_k = 0;
        expect_fallback(tk, s_tk0, nullptr, "fallback: top_k == 0");

        Sampling s_tk65 = base;
        s_tk65.top_k = 65;
        expect_fallback(tk, s_tk65, nullptr, "fallback: top_k > 64");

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

    // 6e. Small vocab where tk.count == n_vocab (all tokens present -> boundary check relaxed).
    {
        const int sv = 32;
        std::vector<float> sl(static_cast<size_t>(sv));
        for (int i = 0; i < sv; ++i) sl[static_cast<size_t>(i)] = -1.0f + 0.1f * static_cast<float>(i);
        TopKRow stk = cpu_exact_topk(sl.data(), sv);
        Sampling s{};
        s.temperature = 0.7f;
        s.top_k = 16;
        s.top_p = 0.9f;
        s.penalty_last_n = 32;
        s.penalty_present = 5.0f;
        std::vector<int32_t> sh(static_cast<size_t>(sv));
        std::iota(sh.begin(), sh.end(), 0);
        std::mt19937_64 rng_fast(4242ull);
        std::mt19937_64 rng_ref = rng_fast;
        int32_t tok_fast = -1;
        const bool ok = sp_fast.try_pick_from_topk(stk, sv, s, sh, rng_fast, tok_fast);
        const int32_t tok_ref = static_cast<int32_t>(sp_ref.pick(sl.data(), sv, s, sh, rng_ref));
        check(ok, "6e small vocab m==n_vocab succeeded despite heavy penalty");
        check(tok_fast == tok_ref, "6e small vocab bit-identical token");
        check(rng_fast == rng_ref, "6e small vocab identical rng state");
    }

    std::printf("[PASS] test_sampler_topk_parity_and_fallbacks (n_vocab=%d)\n", n_vocab);
}

void test_gpu_exact_shapes() {
    check(gpu_topk_part_bytes(0) == 0, "part_bytes(0) == 0");
    check(gpu_topk_part_bytes(-5) == 0, "part_bytes(-5) == 0");
    check(gpu_topk_part_bytes(1) == 32u * sizeof(TopKRow), "part_bytes(1) == 32 * sizeof(TopKRow)");
    float dummy = 0.0f;
    TopKRow dummy_out{};
    check(!gpu_topk_rows(nullptr, 64, 1, &dummy, &dummy_out, nullptr), "null logits returns false");
    check(!gpu_topk_rows(&dummy, 0, 1, &dummy, &dummy_out, nullptr), "n_vocab<=0 returns false");
    check(!gpu_topk_rows(&dummy, 64, 0, &dummy, &dummy_out, nullptr), "rows<=0 returns false");
    check(!gpu_topk_rows(&dummy, 64, 65536, &dummy, &dummy_out, nullptr), "rows>65535 returns false");
    check(!gpu_topk_rows(&dummy, 64, 1, nullptr, &dummy_out, nullptr), "null scratch returns false");
    check(!gpu_topk_rows(&dummy, 64, 1, &dummy, nullptr, nullptr), "null out returns false");

    // Synthetic topology-pinned policy checks (never depend on live host GPU/RAM).
    {
        namespace md = strata::poly::metal_detail;
        constexpr uint64_t kGiB = uint64_t(1) << 30;
        auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t{};
            t.is_apple10 = a10;
            t.is_apple11 = a11;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib * kGiB;
            return t;
        };
        const md::MetalHwTopo a9_m4_16g      = make_topo(false, false, 16, 10,  16);
        const md::MetalHwTopo a9_m3_24g      = make_topo(false, false, 15, 10,  24);
        const md::MetalHwTopo a10_m5_16g     = make_topo(true,  false, 17,  8,  16);
        const md::MetalHwTopo a10_pro_64g    = make_topo(true,  false, 17, 20,  64);
        const md::MetalHwTopo a10_max_128g   = make_topo(true,  false, 17, 40, 128);
        const md::MetalHwTopo a10_ultra_96g  = make_topo(true,  false, 17, 48,  96);
        const md::MetalHwTopo a10_ultra_256g = make_topo(true,  false, 17, 64, 256);
        const md::MetalHwTopo a11_256g       = make_topo(true,  true,  18, 64, 256);

        if (md::parse_optional_bool_env("STRATA_POLY_GPU_TOPK") < 0) {
            gpu_topk_set_override(-1);
            md::set_metal_autotune_override_for_test(1);
            for (const md::MetalHwTopo& t : {a9_m4_16g, a9_m3_24g, a10_m5_16g, a10_max_128g, a11_256g}) {
                md::set_hw_topo_override_for_test(&t);
                check(!gpu_topk_enabled(), "unverified tier default OFF when STRATA_POLY_GPU_TOPK is unset");
            }
            for (const md::MetalHwTopo& t : {a10_pro_64g, a10_ultra_96g, a10_ultra_256g}) {
                md::set_hw_topo_override_for_test(&t);
                check(gpu_topk_enabled(), "verified apple10-64g+/ultra-96g+ default ON under autotune=1 when env is unset");
                md::set_metal_autotune_override_for_test(0);
                check(!gpu_topk_enabled(), "verified apple10-64g+/ultra-96g+ rolls back OFF under STRATA_METAL_AUTOTUNE=0");
                md::set_metal_autotune_override_for_test(1);
            }
        }
        md::set_hw_topo_override_for_test(&a10_ultra_256g);
        md::set_metal_autotune_override_for_test(1);
        gpu_topk_set_override(0);
        check(!gpu_topk_enabled(), "override(0) disables gpu_topk even on apple10-ultra-96g+");
        gpu_topk_set_override(1);
        check(gpu_topk_enabled(), "override(1) enables gpu_topk");
        md::set_hw_topo_override_for_test(&a9_m4_16g);
        md::set_metal_autotune_override_for_test(0);
        check(gpu_topk_enabled(), "override(1) enables gpu_topk on non-Ultra / autotune=0");
        gpu_topk_set_override(0);
        check(!gpu_topk_enabled(), "override(0) disables gpu_topk on non-Ultra");
        gpu_topk_set_override(-1);
        md::set_metal_autotune_override_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
    }

    const int vocabs[] = {1, 17, 64, 1024, 248320};
    const int row_counts[] = {1, 5, 64, 256};

    std::mt19937_64 gen(123456789ull);
    std::normal_distribution<float> nd(0.0f, 3.5f);

    for (int v : vocabs) {
        for (int rows : row_counts) {
            std::vector<float> h(static_cast<size_t>(rows) * static_cast<size_t>(v));
            for (float& x : h) x = nd(gen);
            // Inject distinct peaked logits across slices (typical LLM distribution + strict separation for top-50).
            for (int r = 0; r < rows; ++r) {
                float* row = h.data() + static_cast<size_t>(r) * static_cast<size_t>(v);
                const int peaks = std::min(v, 50);
                for (int p = 0; p < peaks; ++p) {
                    const int idx = static_cast<int>(
                        (static_cast<uint64_t>(r + 1) * 7919ull + static_cast<uint64_t>(p) * 3571ull) %
                        static_cast<uint64_t>(v));
                    row[idx] = 20.0f + 0.125f * static_cast<float>(p);
                }
            }
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "exact_v%d_r%d", v, rows);
            std::vector<TopKRow> gpu_out;
            run_gpu_topk_and_verify(h, v, rows, lbl, (v == 248320 && rows == 5) ? &gpu_out : nullptr);
            if (v == 248320 && rows == 5) {
                std::vector<float> row3(h.begin() + 3 * static_cast<ptrdiff_t>(v),
                                        h.begin() + 4 * static_cast<ptrdiff_t>(v));
                test_sampler_topk_parity_and_fallbacks(row3, gpu_out[3], v);
            }
        }
    }

    // Sub-slice offset parity (mirrors Engine::step's logits_rows(r0, m) with d_logits + r0*V, d_out + r0).
    {
        const int v = 248320;
        const int rows = 8;
        std::vector<float> h(static_cast<size_t>(rows) * static_cast<size_t>(v));
        for (float& x : h) x = nd(gen);

        float* d_logits = nullptr;
        void* d_part = nullptr;
        TopKRow* d_out = nullptr;
        TopKRow* h_out = nullptr;
        const size_t logits_bytes = h.size() * sizeof(float);
        const size_t out_bytes = static_cast<size_t>(rows) * sizeof(TopKRow);
        ck(g::malloc_device(&d_logits, logits_bytes), "subslice malloc logits");
        ck(g::malloc_device_raw(&d_part, gpu_topk_part_bytes(rows)), "subslice malloc part");
        ck(g::malloc_device(&d_out, out_bytes), "subslice malloc out");
        ck(g::malloc_host(&h_out, out_bytes), "subslice mallocHost out");

        ck(g::memcpy_sync(d_logits, h.data(), logits_bytes, g::kHostToDevice), "subslice h2d");
        check(gpu_topk_rows(d_logits, v, 3, d_part, d_out, nullptr), "subslice [0,3) launch");
        check(gpu_topk_rows(d_logits + 3 * static_cast<size_t>(v), v, 5, d_part, d_out + 3, nullptr),
              "subslice [3,8) launch");
        ck(g::memcpy_sync(h_out, d_out, out_bytes, g::kDeviceToHost), "subslice d2h");
        ck(g::device_synchronize(), "subslice sync");

        for (int r = 0; r < rows; ++r) {
            const TopKRow ref = cpu_exact_topk(h.data() + static_cast<size_t>(r) * static_cast<size_t>(v), v);
            compare_topk_exact(h_out[r], ref, "subslice_offset", r);
        }

        ck(g::free_host(h_out), "subslice freeHost");
        ck(g::free_device(d_out), "subslice free out");
        ck(g::free_device(d_part), "subslice free part");
        ck(g::free_device(d_logits), "subslice free logits");
    }

    std::printf("[PASS] test_gpu_exact_shapes (vocabs={1,17,64,1024,248320}, rows={1,5,64,256}, +subslice)\n");
}

void test_gpu_tie_breaking() {
    const int n_vocab = 248320;
    const int rows = 4;
    std::vector<float> h(static_cast<size_t>(rows) * static_cast<size_t>(n_vocab));
    for (int r = 0; r < rows; ++r) {
        float* row = h.data() + static_cast<size_t>(r) * static_cast<size_t>(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            row[i] = -20.0f - 1e-4f * static_cast<float>(i);
        }
    }

    // Row 0: 100 identical max floats (42.0f) across all 32 slices -> lowest 64 IDs win in ascending order.
    {
        float* r0 = h.data();
        for (int i = 0; i < 100; ++i) {
            const int idx = (i * 2477 + 13) % n_vocab;
            r0[idx] = 42.0f;
        }
    }
    // Row 1: 80 identical floats within slice 0 -> lowest 64 IDs win.
    {
        float* r1 = h.data() + static_cast<size_t>(n_vocab);
        for (int i = 0; i < 80; ++i) r1[5 + i * 7] = 7.5f;
    }
    // Row 2: +0.0f and -0.0f ties among top values.
    {
        float* r2 = h.data() + 2 * static_cast<size_t>(n_vocab);
        for (int i = 0; i < 90; ++i) {
            const int idx = i * 2500 + 17;
            r2[idx] = (i & 1) ? -0.0f : +0.0f;
        }
    }
    // Row 3: exact ties at rank 63/64 boundary (10 ties at 20.0f + 60 ties at 5.0f).
    {
        float* r3 = h.data() + 3 * static_cast<size_t>(n_vocab);
        for (int i = 0; i < 10; ++i) r3[100 + i * 10000] = 20.0f;
        for (int i = 0; i < 60; ++i) r3[50 + i * 4000] = 5.0f;
    }

    run_gpu_topk_and_verify(h, n_vocab, rows, "tie_breaking");
    std::printf("[PASS] test_gpu_tie_breaking\n");
}

void test_gpu_neg_inf_and_nonfinite() {
    const int n_vocab = 106496;
    const int rows = 7;
    std::vector<float> h(static_cast<size_t>(rows) * static_cast<size_t>(n_vocab), -INFINITY);

    // Row 0: 12 finite elements scattered across vocab, rest legal -INFINITY -> count == 12, flags == 0.
    for (int i = 0; i < 12; ++i) h[static_cast<size_t>(i * 8000 + 3)] = -3.0f + 0.5f * static_cast<float>(i);

    // Row 1: 120 finite elements, rest -INFINITY -> count == 64, flags == 0.
    {
        float* r1 = h.data() + static_cast<size_t>(n_vocab);
        for (int i = 0; i < 120; ++i) r1[i * 811 + 5] = static_cast<float>(i % 37) - 10.0f;
    }

    // Row 2: ALL -INFINITY -> count == 0, flags == kTopKOverflow.

    // Row 3: normal finite logits + ONE quiet NaN -> count == 0, flags == kTopKNonFinite.
    {
        float* r3 = h.data() + 3 * static_cast<size_t>(n_vocab);
        for (int i = 0; i < n_vocab; ++i) r3[i] = -10.0f + 1e-4f * static_cast<float>(i);
        r3[54321] = std::numeric_limits<float>::quiet_NaN();
    }

    // Row 4: normal finite logits + ONE +INFINITY -> count == 0, flags == kTopKNonFinite.
    {
        float* r4 = h.data() + 4 * static_cast<size_t>(n_vocab);
        for (int i = 0; i < n_vocab; ++i) r4[i] = 1.0f - 1e-5f * static_cast<float>(i);
        r4[n_vocab - 1] = INFINITY;
    }

    // Row 5: clean finite row after bad rows (verifies strict per-row isolation).
    {
        float* r5 = h.data() + 5 * static_cast<size_t>(n_vocab);
        for (int i = 0; i < n_vocab; ++i) r5[i] = -100.0f + 1e-4f * static_cast<float>(i);
        r5[777] = 99.0f;
    }

    // Row 6: extreme normal finite values (-FLT_MAX, +FLT_MAX, +/-FLT_MIN) mixed with -INFINITY.
    {
        float* r6 = h.data() + 6 * static_cast<size_t>(n_vocab);
        r6[10] = -FLT_MAX;
        r6[20] = -FLT_MIN;
        r6[30] = FLT_MIN;
        r6[40] = FLT_MAX;
        r6[50] = -FLT_MAX;
    }

    std::vector<TopKRow> got;
    run_gpu_topk_and_verify(h, n_vocab, rows, "neg_inf_nonfinite", &got);
    check(got[0].count == 12 && got[0].flags == 0u, "row 0 sparse -INFINITY exact count=12");
    check(got[1].count == 64 && got[1].flags == 0u, "row 1 120-finite -INFINITY exact count=64");
    check(got[2].count == 0 && (got[2].flags & kTopKOverflow) != 0u, "row 2 all -INFINITY sets kTopKOverflow");
    check(got[3].count == 0 && (got[3].flags & kTopKNonFinite) != 0u, "row 3 NaN sets kTopKNonFinite");
    check(got[4].count == 0 && (got[4].flags & kTopKNonFinite) != 0u, "row 4 +Inf sets kTopKNonFinite");
    check(got[5].count == 64 && got[5].flags == 0u && got[5].ids[0] == 777, "row 5 isolated from row 3/4 errors");
    check(got[6].count == 5 && got[6].flags == 0u && got[6].ids[0] == 40, "row 6 extreme finite values exact");
    std::printf("[PASS] test_gpu_neg_inf_and_nonfinite\n");
}

void test_gpu_overflow_detection() {
    const int n_vocab = 248320;
    const int rows = 3;
    std::vector<float> h(static_cast<size_t>(rows) * static_cast<size_t>(n_vocab), -5.0f);

    // Row 0: 1,000 identical max floats inside slice 0 -> Stage 1 overflow (> 512 buffer cap).
    {
        float* r0 = h.data();
        for (int i = 0; i < n_vocab; ++i) r0[i] = -100.0f + 1e-4f * static_cast<float>(i);
        for (int i = 0; i < 1000; ++i) r0[i] = 10.0f;
    }

    // Row 1: 1,024 identical max floats spread evenly across all 32 slices (32 per slice ->
    // passes Stage 1, overflows Stage 2's 512 buffer cap).
    {
        float* r1 = h.data() + static_cast<size_t>(n_vocab);
        for (int i = 0; i < n_vocab; ++i) r1[i] = -100.0f + 1e-4f * static_cast<float>(i);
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
        float* r2 = h.data() + 2 * static_cast<size_t>(n_vocab);
        for (int i = 0; i < n_vocab; ++i) r2[i] = -100.0f + 1e-4f * static_cast<float>(i);
    }

    float* d_logits = nullptr;
    void* d_part = nullptr;
    TopKRow* d_out = nullptr;
    TopKRow* h_out = nullptr;
    const size_t logits_bytes = h.size() * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(rows) * sizeof(TopKRow);
    ck(g::malloc_device(&d_logits, logits_bytes), "malloc ovf logits");
    ck(g::malloc_device_raw(&d_part, gpu_topk_part_bytes(rows)), "malloc ovf part");
    ck(g::malloc_device(&d_out, out_bytes), "malloc ovf out");
    ck(g::malloc_host(&h_out, out_bytes), "mallocHost ovf out");

    ck(g::memcpy_sync(d_logits, h.data(), logits_bytes, g::kHostToDevice), "h2d ovf");
    check(gpu_topk_rows(d_logits, n_vocab, rows, d_part, d_out, nullptr), "ovf launch ok");
    ck(g::memcpy_sync(h_out, d_out, out_bytes, g::kDeviceToHost), "d2h ovf");
    ck(g::device_synchronize(), "sync ovf");

    check(h_out[0].count == 0 && (h_out[0].flags & kTopKOverflow) != 0u, "Stage 1 massive tie overflow flagged");
    check(h_out[1].count == 0 && (h_out[1].flags & kTopKOverflow) != 0u, "Stage 2 cross-slice massive tie overflow flagged");
    const TopKRow ref2 = cpu_exact_topk(h.data() + 2 * static_cast<size_t>(n_vocab), n_vocab);
    compare_topk_exact(h_out[2], ref2, "overflow_row2_isolated", 2);

    ck(g::free_host(h_out), "freeHost ovf");
    ck(g::free_device(d_out), "free ovf out");
    ck(g::free_device(d_part), "free ovf part");
    ck(g::free_device(d_logits), "free ovf logits");
    std::printf("[PASS] test_gpu_overflow_detection (Stage 1 + Stage 2)\n");
}

void test_gpu_metal_graph_parity() {
    const int n_vocab = 248320;
    const int rows = 8;
    const size_t logits_bytes = static_cast<size_t>(rows) * static_cast<size_t>(n_vocab) * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(rows) * sizeof(TopKRow);

    float* d_logits = nullptr;
    void* d_part = nullptr;
    TopKRow* d_out = nullptr;
    TopKRow* h_out = nullptr;
    g::Stream st = nullptr;

    ck(g::stream_create(&st), "stream create");
    ck(g::malloc_device(&d_logits, logits_bytes), "malloc graph logits");
    ck(g::malloc_device_raw(&d_part, gpu_topk_part_bytes(rows)), "malloc graph part");
    ck(g::malloc_device(&d_out, out_bytes), "malloc graph out");
    ck(g::malloc_host(&h_out, out_bytes), "mallocHost graph out");

    // Capture two back-to-back gpu_topk_rows calls ([0, 3) + [3, 8) reusing d_part) + compact TopKRow D2H:
    // 4 contiguous compute dispatches (>= Metal ICB threshold) exercising executeCommandsInBuffer and the
    // intra-ICB WAR barrier on d_part between calls.
    g::Graph graph = nullptr;
    g::GraphExec exec = nullptr;
    ck(g::begin_capture(st), "begin capture");
    check(gpu_topk_rows(d_logits, n_vocab, 3, d_part, d_out, st), "captured gpu_topk_rows [0,3)");
    check(gpu_topk_rows(d_logits + 3 * static_cast<size_t>(n_vocab), n_vocab, 5, d_part, d_out + 3, st),
          "captured gpu_topk_rows [3,8)");
    ck(g::memcpy_async(h_out, d_out, out_bytes, g::kDeviceToHost, st), "captured d2h");
    ck(g::end_capture(st, &graph), "end capture");
    ck(g::graph_instantiate(&exec, graph), "instantiate graph");

    std::mt19937_64 gen(7777777ull);
    std::normal_distribution<float> nd(0.0f, 5.0f);
    std::vector<float> h_in(static_cast<size_t>(rows) * static_cast<size_t>(n_vocab));

    for (int iter = 0; iter < 3; ++iter) {
        for (float& x : h_in) x = nd(gen);
        if (iter == 1) {
            float* r2 = h_in.data() + 2 * static_cast<size_t>(n_vocab);
            for (int k = 0; k < 80; ++k) r2[k * 3001 + 11] = 30.0f;
        } else if (iter == 2) {
            h_in[5 * static_cast<size_t>(n_vocab) + 12345] = INFINITY;
        }
        ck(g::memcpy_async(d_logits, h_in.data(), logits_bytes, g::kHostToDevice, st), "h2d graph replay");
        ck(g::graph_launch(exec, st), "graph launch");
        ck(g::stream_synchronize(st), "graph sync");

        for (int r = 0; r < rows; ++r) {
            const TopKRow ref = cpu_exact_topk(h_in.data() + static_cast<size_t>(r) * static_cast<size_t>(n_vocab),
                                               n_vocab);
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "metal_graph_iter%d", iter);
            compare_topk_exact(h_out[r], ref, lbl, r);
        }
    }

    ck(g::graph_exec_destroy(exec), "destroy graphExec");
    ck(g::graph_destroy(graph), "destroy graph");
    ck(g::free_host(h_out), "freeHost graph");
    ck(g::free_device(d_out), "free graph out");
    ck(g::free_device(d_part), "free graph part");
    ck(g::free_device(d_logits), "free graph logits");
    ck(g::stream_destroy(st), "destroy stream");
    std::printf("[PASS] test_gpu_metal_graph_parity (3 replays x %d rows x %d vocab)\n", rows, n_vocab);
}

void run_bench() {
    const int n_vocab = 248320;
    const int row_counts[] = {5, 246};
    const int max_rows = 246;
    const size_t max_bytes = static_cast<size_t>(max_rows) * static_cast<size_t>(n_vocab) * sizeof(float);

    float* d_logits = nullptr;
    void* d_part = nullptr;
    TopKRow* d_out = nullptr;
    TopKRow* h_out = nullptr;
    g::Stream st = nullptr;

    ck(g::stream_create(&st), "bench stream");
    ck(g::malloc_device(&d_logits, max_bytes), "bench d_logits");
    ck(g::malloc_device_raw(&d_part, gpu_topk_part_bytes(max_rows)), "bench d_part");
    ck(g::malloc_device(&d_out, static_cast<size_t>(max_rows) * sizeof(TopKRow)), "bench d_out");
    ck(g::malloc_host(&h_out, static_cast<size_t>(max_rows) * sizeof(TopKRow)), "bench h_out");

    std::vector<float> h_logits(static_cast<size_t>(max_rows) * static_cast<size_t>(n_vocab));
    std::mt19937_64 gen(42ull);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for (float& x : h_logits) x = nd(gen);
    ck(g::memcpy_sync(d_logits, h_logits.data(), max_bytes, g::kHostToDevice), "bench h2d");

    g::DeviceProp prop{};
    (void) g::get_device_properties(&prop, 0);
    std::printf("\n=== Metal GPU Top-64 Gate 0 Micro-Benchmark (%s, n_vocab=%d) ===\n", prop.name, n_vocab);
    std::printf("%6s | %15s | %15s | %15s | %14s\n",
                "rows", "graph kern", "graph kern+d2h", "direct kern", "CPU pick (1t)");
    std::printf("-------+-----------------+-----------------+-----------------+---------------\n");

    constexpr int kWarmup = 10;
    constexpr int kIters = 50;

    Sampler sp_ref;
    Sampling s_ref{};
    s_ref.temperature = 0.6f;
    s_ref.top_k = 20;
    s_ref.top_p = 0.95f;
    s_ref.min_p = 0.05f;
    s_ref.penalty_last_n = 256;
    s_ref.penalty_present = 0.2f;
    std::vector<int32_t> hist(256);
    for (int i = 0; i < 256; ++i) hist[static_cast<size_t>(i)] = (i * 131) % n_vocab;

    for (int rows : row_counts) {
        const size_t topk_bytes = static_cast<size_t>(rows) * sizeof(TopKRow);

        g::Graph g_k = nullptr, g_kd = nullptr;
        g::GraphExec e_k = nullptr, e_kd = nullptr;

        ck(g::begin_capture(st), "cap k");
        check(gpu_topk_rows(d_logits, n_vocab, rows, d_part, d_out, st), "bench cap k");
        ck(g::end_capture(st, &g_k), "end k");
        ck(g::graph_instantiate(&e_k, g_k), "inst k");

        ck(g::begin_capture(st), "cap kd");
        check(gpu_topk_rows(d_logits, n_vocab, rows, d_part, d_out, st), "bench cap kd");
        ck(g::memcpy_async(h_out, d_out, topk_bytes, g::kDeviceToHost, st), "bench d2h");
        ck(g::end_capture(st, &g_kd), "end kd");
        ck(g::graph_instantiate(&e_kd, g_kd), "inst kd");

        auto time_graph = [&](g::GraphExec ex) -> double {
            for (int i = 0; i < kWarmup; ++i) ck(g::graph_launch(ex, st), "warm");
            ck(g::stream_synchronize(st), "warm sync");
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i) ck(g::graph_launch(ex, st), "iter");
            ck(g::stream_synchronize(st), "iter sync");
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kIters);
        };

        const double ms_k = time_graph(e_k);
        const double ms_kd = time_graph(e_kd);

        for (int i = 0; i < kWarmup; ++i) {
            check(gpu_topk_rows(d_logits, n_vocab, rows, d_part, d_out, st), "direct warm");
        }
        ck(g::stream_synchronize(st), "direct warm sync");
        const auto td0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) {
            check(gpu_topk_rows(d_logits, n_vocab, rows, d_part, d_out, st), "direct iter");
        }
        ck(g::stream_synchronize(st), "direct sync");
        const auto td1 = std::chrono::steady_clock::now();
        const double ms_dir = std::chrono::duration<double, std::milli>(td1 - td0).count() / static_cast<double>(kIters);

        // Single-threaded CPU full-vocab Sampler::pick baseline across `rows` rows.
        const int cpu_iters = (rows > 32) ? 3 : 20;
        std::mt19937_64 rng_cpu(12345ull);
        int32_t sink = 0;
        const auto tc0 = std::chrono::steady_clock::now();
        for (int it = 0; it < cpu_iters; ++it) {
            for (int r = 0; r < rows; ++r) {
                sink ^= sp_ref.pick(h_logits.data() + static_cast<size_t>(r) * static_cast<size_t>(n_vocab),
                                    n_vocab, s_ref, hist, rng_cpu);
            }
        }
        const auto tc1 = std::chrono::steady_clock::now();
        const double ms_cpu =
            std::chrono::duration<double, std::milli>(tc1 - tc0).count() / static_cast<double>(cpu_iters);

        std::printf("%6d | %9.4f ms/call | %9.4f ms/call | %9.4f ms/call | %8.3f ms/call (sink=%d)\n",
                    rows, ms_k, ms_kd, ms_dir, ms_cpu, sink & 1);

        ck(g::graph_exec_destroy(e_k), "de k");
        ck(g::graph_destroy(g_k), "dg k");
        ck(g::graph_exec_destroy(e_kd), "de kd");
        ck(g::graph_destroy(g_kd), "dg kd");
    }

    ck(g::free_host(h_out), "bench freeHost");
    ck(g::free_device(d_out), "bench free out");
    ck(g::free_device(d_part), "bench free part");
    ck(g::free_device(d_logits), "bench free logits");
    ck(g::stream_destroy(st), "bench destroy stream");
}

}  // namespace

int main() {
    test_gpu_exact_shapes();
    test_gpu_tie_breaking();
    test_gpu_neg_inf_and_nonfinite();
    test_gpu_overflow_detection();
    test_gpu_metal_graph_parity();
    if (g_fail == 0) run_bench();

    if (g_fail != 0) {
        std::fprintf(stderr, "poly_gpu_topk_metal_test: %d FAILURE(S)\n", g_fail);
        return 1;
    }
    std::printf("poly_gpu_topk_metal_test: ALL TESTS PASSED\n");
    return 0;
}
