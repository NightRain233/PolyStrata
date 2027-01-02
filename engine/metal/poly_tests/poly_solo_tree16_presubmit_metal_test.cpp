// metal/poly_tests/poly_solo_tree16_presubmit_metal_test.cpp - L1 Metal parity, zero-mutation
// fallback, and hardware-tier policy test suite for solo Tree16 pure public Metal 4 cross-queue
// pre-submit (Greedy T<=0 and Residual Tree16 Leviathan T>0).
#include "test_utils.hpp"
#include "dflash2_poly.hpp"
#include "gdn_a10.hpp"
#include "gpu_topk.hpp"
#include "guesses.hpp"
#include "hw_topo.hpp"
#include "mtl4_backend.hpp"
#include "poly_tree.hpp"
#include "qwen4_kernels.hpp"
#include "sampler.hpp"
#include "solo_tree16_leviathan.hpp"
#include "solo_tree16_presubmit.hpp"
#include "strata/gpu/metal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <utility>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

inline uint16_t f32_to_bf16(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline p::SoloTree16CommitPlan make_plan(int kept_n, const int8_t* idx, bool certified = true) noexcept {
    p::SoloTree16CommitPlan pl{};
    if (!certified || kept_n <= 0) return pl;
    pl.kept_n = kept_n;
    bool need_compact = false;
    uint32_t lo = 0, hi = 0;
    for (int i = 0; i < kept_n; ++i) {
        const int v = int(idx[i]);
        if (v != i) need_compact = true;
        const uint32_t nib = static_cast<uint32_t>(v & 0xF);
        if (i < 8) lo |= (nib << uint32_t(i * 4));
        else hi |= (nib << uint32_t((i - 8) * 4));
    }
    pl.flags = 1u | (need_compact ? 2u : 0u);
    pl.path_lo = lo;
    pl.path_hi = hi;
    return pl;
}

inline p::Q4CommitPath make_q4_path(int kept_n, const int8_t* idx) noexcept {
    p::Q4CommitPath cp{};
    for (int i = 0; i < kept_n; ++i) cp.idx[i] = idx[i];
    return cp;
}

inline void fill_uniforms(p::SoloTree16VerifyReq& req, std::mt19937_64 rng_snap) {
    for (int i = 0; i < 32; ++i) {
        const double u = std::generate_canonical<double, 53>(rng_snap);
        const float hi = static_cast<float>(u);
        const float lo = static_cast<float>(u - static_cast<double>(hi));
        req.u_hi[i] = hi;
        req.u_lo[i] = lo;
    }
}

inline std::vector<int8_t> build_random_tree_parents(int t, int topo_kind, std::mt19937_64& rng) {
    std::vector<int8_t> raw(size_t(t), -1);
    if (topo_kind == 0) {
        for (int i = 1; i < t; ++i) raw[size_t(i)] = int8_t(i - 1);
    } else if (topo_kind == 1) {
        for (int i = 1; i < t; ++i) raw[size_t(i)] = int8_t((i - 1) / 2);
    } else if (topo_kind == 2) {
        const int fan = std::min(t - 1, 4);
        for (int i = 1; i <= fan; ++i) raw[size_t(i)] = 0;
        for (int i = fan + 1; i < t; ++i) raw[size_t(i)] = int8_t(1 + ((i - fan - 1) % fan));
    } else {
        for (int i = 1; i < t; ++i) {
            raw[size_t(i)] = int8_t(rng() % uint64_t(i));
        }
    }
    return raw;
}

void verify_meta_layout(const std::vector<int32_t>& meta, const p::SoloTree16VerifyReq& req,
                        bool certified, int kept_n, int32_t next_token, const char* ctx) {
    const int mh = req.meta_half;
    for (int i = 0; i < mh; ++i) {
        const int32_t want = (certified && i < kept_n) ? int32_t(req.pos0 + i) : -1;
        check(meta[size_t(i)] == want, ctx);
    }
    const int32_t s_exp = certified ? int32_t(req.pos0 + kept_n) : int32_t(req.pos0);
    for (int i = 0; i < mh; ++i) {
        check(meta[size_t(req.meta_blk_off + i)] == s_exp + i, ctx);
    }
    const int32_t anc_exp = certified ? next_token : req.win_tok[0];
    check(meta[size_t(req.meta_anc_off + 0)] == anc_exp, ctx);
    check(meta[size_t(req.meta_anc_off + 1)] == s_exp, ctx);
    check(meta[size_t(req.meta_anc_off + 2)] == req.epoch, ctx);
    for (int k = 3; k < 8; ++k) {
        check(meta[size_t(req.meta_anc_off + k)] == 0, ctx);
    }
    check(meta[size_t(req.meta_tok_off + 0)] == anc_exp, ctx);
    for (int i = 1; i < mh; ++i) {
        check(meta[size_t(req.meta_tok_off + i)] == req.mask_tok, ctx);
    }
}

// ---------------------------------------------------------------------------
// Test 1: 1,050+ Residual Tree16 (T > 0) GPU-vs-CPU Bit-Exact Parity & Fallbacks
// ---------------------------------------------------------------------------
void test_residual_tree16_parity(g::Stream stream) {
    constexpr int kVocab = 4096;
    constexpr int kMetaHalf = 8;
    constexpr int kMetaTotal = 32;
    constexpr int32_t kMaskTok = 999;

    Buffer d_req_buf(sizeof(p::SoloTree16VerifyReq));
    Buffer d_topk_buf(16u * sizeof(p::TopKRow));
    Buffer d_out_buf(sizeof(p::SoloTree16GpuVerOut));
    Buffer d_meta_buf(kMetaTotal * sizeof(int32_t));

    std::mt19937_64 gen(0xA10501016ULL);
    p::Sampler sampler;
    const std::vector<int32_t> empty_hist;

    const int t_choices[4] = {4, 8, 12, 16};
    const float temp_choices[3] = {0.3f, 0.6f, 1.0f};
    const int topk_choices[4] = {10, 20, 40, 64};
    const float topp_choices[3] = {0.8f, 0.95f, 1.0f};
    const float minp_choices[2] = {0.0f, 0.05f};

    int total_cases = 0;
    int certified_cases = 0;
    int leaf_bonus_cases = 0;
    int multi_accept_cases = 0;

    for (int tc = 0; tc < 1050; ++tc) {
        const int t = t_choices[tc % 4];
        const int topo = (tc / 4) % 4;
        const float temp = temp_choices[(tc / 16) % 3];
        const int top_k = topk_choices[(tc / 48) % 4];
        const float top_p = topp_choices[(tc / 192) % 3];
        const float min_p = minp_choices[(tc / 576) % 2];
        const bool peaked = (tc % 3 != 0);

        const auto raw_par = build_random_tree_parents(t, topo, gen);
        p::PolyTreeSpec16 ts{};
        p::rebuild_poly_tree16_dfs(raw_par.data(), t, &ts);

        // Build per-node TopKRow (64 distinct ids, descending logits, strictly separated tail).
        std::vector<p::TopKRow> topks(static_cast<size_t>(t));
        std::uniform_real_distribution<float> u_base(-4.0f, 4.0f);
        std::uniform_real_distribution<float> u_gap(0.05f, 0.45f);
        for (int r = 0; r < t; ++r) {
            p::TopKRow& row = topks[size_t(r)];
            row = p::TopKRow{};
            row.count = (top_k == 64) ? 64 : std::min(64, std::max(top_k + 2, 64));
            row.flags = 0u;
            const int base_id = int(gen() % uint64_t(kVocab - 128));
            float cur_l = u_base(gen) + (peaked ? 6.0f : 1.0f);
            for (int k = 0; k < row.count; ++k) {
                row.ids[k] = base_id + k;
                row.vals[k] = cur_l;
                cur_l -= peaked ? (k == 0 ? 1.8f : u_gap(gen) * 0.5f) : (u_gap(gen) * 0.15f);
            }
            // Exercise both legacy flags=0 and live GPU kTopKHasExpSum rows across 528-byte TopKRow layout.
            if ((tc & 1) != 0) {
                double esum = 0.0;
                for (int k = 0; k < row.count; ++k) {
                    esum += std::exp(double(row.vals[k] - row.vals[0]));
                }
                row.total_exp_sum = float(esum);
                row.flags = p::kTopKHasExpSum;
                row.pad = 0u;
            }
            // Ensure strict kth > last boundary when m < n_vocab unless top_k == 64.
            if (top_k == 64) {
                row.count = 64;
                // Keep n_vocab = 64 for top_k == 64 cases so kth > last does not auto-reject.
            }
        }
        const int eff_vocab = (top_k == 64) ? 64 : kVocab;
        if (eff_vocab == 64) {
            for (int r = 0; r < t; ++r) {
                for (int k = 0; k < 64; ++k) topks[size_t(r)].ids[k] = k;
            }
        }

        // Build SoloResidualTree16Result with realistic overlapping proposals from parent's top-k.
        p::SoloResidualTree16Result res_tree{};
        res_tree.valid = true;
        res_tree.tree = ts;
        res_tree.tokens[0] = topks[0].ids[0];
        res_tree.probs[0] = 1.0f;
        for (int b = 1; b < t; ++b) {
            const int par = int(ts.parent[b]);
            const p::TopKRow& ptk = topks[size_t(par)];
            const int qn = 1 + int(gen() % 8u);
            res_tree.prop[b].q_n = qn;
            float qsum = 0.0f;
            for (int qi = 0; qi < qn; ++qi) {
                const int pick_slot = (qi == 0 && (gen() % 3u != 0u)) ? int(gen() % 3u) : int(gen() % 16u);
                res_tree.prop[b].q_ids[qi] = ptk.ids[std::min(pick_slot, ptk.count - 1)];
                res_tree.prop[b].q_p[qi] = (qi == 0 ? 0.55f : 0.1f) + 0.05f * float(gen() % 5u);
                qsum += res_tree.prop[b].q_p[qi];
            }
            for (int qi = 0; qi < qn; ++qi) res_tree.prop[b].q_p[qi] /= qsum;
            res_tree.tokens[b] = res_tree.prop[b].q_ids[0];
            res_tree.probs[b] = res_tree.prop[b].q_p[0];
        }

        p::Sampling s{};
        s.temperature = temp;
        s.top_k = top_k;
        s.top_p = top_p;
        s.min_p = min_p;

        std::mt19937_64 rng_cpu(0xBEEF0000ULL + uint64_t(tc) * 1315423911ULL);
        std::mt19937_64 rng_gpu = rng_cpu;

        p::SoloTree16VerifyReq req{};
        req.pos0 = 128 + tc;
        req.t = t;
        req.mode = 1;
        req.n_vocab = eff_vocab;
        req.top_k = top_k;
        req.temperature = temp;
        req.top_p = top_p;
        req.min_p = min_p;
        req.max_emit = kMetaHalf;
        req.epoch = 7;
        req.mask_tok = kMaskTok;
        req.meta_half = kMetaHalf;
        req.meta_blk_off = kMetaHalf;
        req.meta_anc_off = 2 * kMetaHalf;
        req.meta_tok_off = 2 * kMetaHalf + 8;
        req.meta_total_ints = kMetaTotal;
        req.n_stops = 1;
        req.stop_toks[0] = eff_vocab - 1;
        for (int i = 0; i < t; ++i) {
            req.win_tok[i] = res_tree.tokens[i];
            req.parent[i] = ts.parent[i];
            req.q_n[i] = res_tree.prop[i].q_n;
            for (int qi = 0; qi < res_tree.prop[i].q_n; ++qi) {
                req.q_ids[i][qi] = res_tree.prop[i].q_ids[qi];
                req.q_p[i][qi] = res_tree.prop[i].q_p[qi];
            }
        }
        fill_uniforms(req, rng_gpu);

        d_req_buf.put(&req, sizeof(req));
        d_topk_buf.put(topks.data(), size_t(t) * sizeof(p::TopKRow));
        p::poly_a10_solo_tree16_verify_and_stage(
            d_req_buf.as<p::SoloTree16VerifyReq>(), nullptr, d_topk_buf.as<p::TopKRow>(),
            d_out_buf.as<p::SoloTree16GpuVerOut>(), d_meta_buf.as<int32_t>(), kMetaTotal, t, stream);
        ck(g::stream_synchronize(stream));

        const auto gout_vec = d_out_buf.read<p::SoloTree16GpuVerOut>(1);
        const p::SoloTree16GpuVerOut& gout = gout_vec[0];
        const auto meta = d_meta_buf.read<int32_t>(kMetaTotal);
        ++total_cases;

        if ((gout.plan.flags & 1u) != 0u) {
            ++certified_cases;
            const auto cpu = p::run_solo_residual_tree16_verify(
                res_tree, res_tree.tokens, t, /*emit_on_reject=*/false,
                [](int32_t&) { return false; },
                [&](int row, const int32_t* child_toks, const int32_t* const* q_ids,
                    const float* const* q_p, const int* q_n, int nc, int32_t& tok_out, int& acc_idx) -> bool {
                    bool acc = false;
                    const bool ok = sampler.try_verify_leviathan_siblings_from_topk(
                        topks[size_t(row)], eff_vocab, s, empty_hist, rng_cpu,
                        child_toks, q_ids, q_p, q_n, nc, tok_out, acc, acc_idx);
                    check(ok, "CPU topk verify must succeed whenever GPU certified");
                    return acc;
                },
                [](int32_t) {}, [](int32_t) { return true; }, [](int32_t) {});

            check(gout.plan.kept_n == cpu.kept_n, "residual parity: kept_n");
            check(gout.right == cpu.right, "residual parity: right");
            check(gout.next_token == cpu.next_token, "residual parity: next_token");
            for (int i = 0; i < cpu.kept_n; ++i) {
                check(gout.cpath_idx[i] == cpu.cpath.idx[i], "residual parity: cpath_idx");
                check(gout.acc_toks[i] == cpu.acc_toks[i], "residual parity: acc_toks");
            }
            for (int d = 0; d < gout.rng_draws; ++d) {
                (void) std::generate_canonical<double, 53>(rng_gpu);
            }
            check(rng_gpu() == rng_cpu(), "residual parity: post-step RNG state bit-exact");
            verify_meta_layout(meta, req, true, gout.plan.kept_n, gout.next_token, "residual certified d_meta");
            if (gout.plan.kept_n > 1) ++multi_accept_cases;
            // Check whether path ended at a leaf (nc == 0).
            const int end_node = int(gout.cpath_idx[gout.plan.kept_n - 1]);
            bool has_child = false;
            for (int b = end_node + 1; b < t; ++b) {
                if (int(ts.parent[b]) == end_node) has_child = true;
            }
            if (!has_child) ++leaf_bonus_cases;
        } else {
            check(gout.plan.kept_n == 0, "residual fallback: plan.kept_n == 0");
            check(gout.plan.flags == 0u, "residual fallback: plan.flags == 0");
            check(gout.fallback_reason != 0, "residual fallback: non-zero reason");
            verify_meta_layout(meta, req, false, 0, 0, "residual fallback d_meta");
        }
    }

    std::printf("Test 1 (Residual Tree16 parity): %d/%d certified, %d multi-accept, %d leaf-bonus\n",
                certified_cases, total_cases, multi_accept_cases, leaf_bonus_cases);
    check(certified_cases >= 900, "residual certification rate >= 900/1050");
    check(multi_accept_cases >= 100, "residual covered multi-accept paths");
    check(leaf_bonus_cases >= 20, "residual covered leaf bonus draws");

    // Explicit adversarial fallback tests (reasons 1..7).
    auto run_single = [&](const p::SoloTree16VerifyReq& req, const std::vector<p::TopKRow>& topks) {
        d_req_buf.put(&req, sizeof(req));
        d_topk_buf.put(topks.data(), size_t(req.t) * sizeof(p::TopKRow));
        p::poly_a10_solo_tree16_verify_and_stage(
            d_req_buf.as<p::SoloTree16VerifyReq>(), nullptr, d_topk_buf.as<p::TopKRow>(),
            d_out_buf.as<p::SoloTree16GpuVerOut>(), d_meta_buf.as<int32_t>(), kMetaTotal, req.t, stream);
        ck(g::stream_synchronize(stream));
        return std::make_pair(d_out_buf.read<p::SoloTree16GpuVerOut>(1)[0], d_meta_buf.read<int32_t>(kMetaTotal));
    };

    auto make_base_req = [&]() {
        p::SoloTree16VerifyReq req{};
        req.pos0 = 400;
        req.t = 4;
        req.mode = 1;
        req.n_vocab = 256;
        req.top_k = 4;
        req.temperature = 1.0f;
        req.top_p = 1.0f;
        req.min_p = 0.0f;
        req.max_emit = 8;
        req.epoch = 3;
        req.mask_tok = kMaskTok;
        req.meta_half = kMetaHalf;
        req.meta_blk_off = kMetaHalf;
        req.meta_anc_off = 2 * kMetaHalf;
        req.meta_tok_off = 2 * kMetaHalf + 8;
        req.meta_total_ints = kMetaTotal;
        req.n_stops = 1;
        req.stop_toks[0] = 250;
        for (int i = 0; i < 4; ++i) {
            req.win_tok[i] = i;
            req.parent[i] = int8_t(i - 1);
            req.q_n[i] = 1;
            req.q_ids[i][0] = i;
            req.q_p[i][0] = 1.0f;
        }
        for (int i = 0; i < 32; ++i) { req.u_hi[i] = 0.5f; req.u_lo[i] = 0.0f; }
        return req;
    };

    auto make_base_topks = [&]() {
        std::vector<p::TopKRow> v(4);
        for (int r = 0; r < 4; ++r) {
            v[size_t(r)].count = 8;
            v[size_t(r)].flags = 0u;
            for (int k = 0; k < 8; ++k) {
                v[size_t(r)].ids[k] = k;
                v[size_t(r)].vals[k] = 5.0f - float(k);
            }
        }
        return v;
    };

    // Regression: kTopKHasExpSum bit set on valid TopKRow must NOT trigger fallback reason 1 (certifies cleanly).
    {
        auto req = make_base_req();
        auto tks = make_base_topks();
        for (int r = 0; r < 4; ++r) {
            double esum = 0.0;
            for (int k = 0; k < tks[size_t(r)].count; ++k) {
                esum += std::exp(double(tks[size_t(r)].vals[k] - tks[size_t(r)].vals[0]));
            }
            tks[size_t(r)].total_exp_sum = float(esum);
            tks[size_t(r)].flags = p::kTopKHasExpSum;
            tks[size_t(r)].pad = 0u;
        }
        auto [o_ok, m_ok] = run_single(req, tks);
        check((o_ok.plan.flags & 1u) != 0u && o_ok.fallback_reason == 0 && o_ok.plan.kept_n >= 1,
              "kTopKHasExpSum flag on valid TopKRow certifies without fallback");
        verify_meta_layout(m_ok, req, true, o_ok.plan.kept_n, o_ok.next_token, "kTopKHasExpSum d_meta");
    }

    // Reason 1: kTopKOverflow & kTopKNonFinite
    {
        auto req = make_base_req();
        auto tks = make_base_topks();
        tks[0].flags = p::kTopKOverflow;
        auto [o1, m1] = run_single(req, tks);
        check(o1.plan.kept_n == 0 && o1.fallback_reason == 1, "fallback reason 1: overflow");
        verify_meta_layout(m1, req, false, 0, 0, "fallback overflow d_meta");

        tks[0].flags = p::kTopKNonFinite;
        auto [o2, m2] = run_single(req, tks);
        check(o2.plan.kept_n == 0 && o2.fallback_reason == 1, "fallback reason 1: nonfinite");
        verify_meta_layout(m2, req, false, 0, 0, "fallback nonfinite d_meta");
    }
    // Regression: child Step-A fallback after accepted root (exercises inter-iteration continue barrier)
    {
        for (int rep = 0; rep < 16; ++rep) {
            auto req = make_base_req();
            auto tks = make_base_topks();
            tks[0].vals[0] = 10.0f; tks[0].ids[0] = 1;
            tks[0].vals[1] = 0.0f;  tks[0].ids[1] = 0;
            req.u_hi[0] = 0.1f;

            tks[1].flags = p::kTopKOverflow;
            auto [o1, m1] = run_single(req, tks);
            check(o1.plan.kept_n == 0 && o1.plan.flags == 0u && o1.fallback_reason == 1,
                  "child Step-A fallback after accepted root: overflow");
            verify_meta_layout(m1, req, false, 0, 0, "child overflow d_meta");

            tks[1].flags = p::kTopKNonFinite;
            auto [o2, m2] = run_single(req, tks);
            check(o2.plan.kept_n == 0 && o2.plan.flags == 0u && o2.fallback_reason == 1,
                  "child Step-A fallback after accepted root: nonfinite");
            verify_meta_layout(m2, req, false, 0, 0, "child nonfinite d_meta");
        }
    }
    // Regression: duplicate ID within simdgroup & across simdgroups (exercises separate s_bad_load / s_bad_dup)
    {
        for (int rep = 0; rep < 16; ++rep) {
            auto req = make_base_req();
            auto tks = make_base_topks();
            tks[0].ids[0] = 7;
            tks[0].ids[1] = 7;
            auto [o1, m1] = run_single(req, tks);
            check(o1.plan.kept_n == 0 && o1.plan.flags == 0u && o1.fallback_reason == 1,
                  "duplicate ID same simdgroup: fallback reason 1");
            verify_meta_layout(m1, req, false, 0, 0, "dup same-sg d_meta");

            auto tks2 = make_base_topks();
            tks2[0].count = 40;
            tks2[0].flags = 0u;
            for (int k = 0; k < 40; ++k) {
                tks2[0].ids[k] = k;
                tks2[0].vals[k] = 10.0f - 0.1f * float(k);
            }
            tks2[0].ids[35] = tks2[0].ids[0];
            auto [o2, m2] = run_single(req, tks2);
            check(o2.plan.kept_n == 0 && o2.plan.flags == 0u && o2.fallback_reason == 1,
                  "duplicate ID cross simdgroup (0 vs 35): fallback reason 1");
            verify_meta_layout(m2, req, false, 0, 0, "dup cross-sg d_meta");
        }
    }
    // Equivalence: pre-sorted fast path (s_unsorted == 0) vs shuffled + tied-logit ID-order (s_unsorted == 1)
    {
        auto req = make_base_req();
        req.top_k = 16;
        req.top_p = 0.95f;
        req.min_p = 0.02f;
        req.temperature = 0.6f;
        req.u_hi[0] = 0.12f;
        req.u_hi[1] = 0.67f;
        req.u_hi[2] = 0.34f;
        auto tks_sorted = make_base_topks();
        for (int r = 0; r < 4; ++r) {
            tks_sorted[size_t(r)].count = 40;
            tks_sorted[size_t(r)].flags = 0u;
            for (int k = 0; k < 40; ++k) {
                tks_sorted[size_t(r)].ids[k] = 1 + k;
                // Include tied logits at k=2,3 and k=33,34 (cross-simdgroup) in ascending ID order.
                const int bucket = (k == 3) ? 2 : ((k == 34) ? 33 : k);
                tks_sorted[size_t(r)].vals[k] = 8.0f - 0.15f * float(bucket);
            }
        }
        auto tks_shuf = tks_sorted;
        // Keep raw last element vals[count-1] strictly smallest so kth_logit > raw_last_val stays identical,
        // and permute [0..38] including reversing tied-logit pairs (2<->3 and 33<->34) across simdgroups.
        for (int r = 0; r < 4; ++r) {
            std::swap(tks_shuf[size_t(r)].ids[0], tks_shuf[size_t(r)].ids[35]);
            std::swap(tks_shuf[size_t(r)].vals[0], tks_shuf[size_t(r)].vals[35]);
            std::swap(tks_shuf[size_t(r)].ids[2], tks_shuf[size_t(r)].ids[3]);
            std::swap(tks_shuf[size_t(r)].vals[2], tks_shuf[size_t(r)].vals[3]);
            std::swap(tks_shuf[size_t(r)].ids[33], tks_shuf[size_t(r)].ids[34]);
            std::swap(tks_shuf[size_t(r)].vals[33], tks_shuf[size_t(r)].vals[34]);
            std::swap(tks_shuf[size_t(r)].ids[5], tks_shuf[size_t(r)].ids[18]);
            std::swap(tks_shuf[size_t(r)].vals[5], tks_shuf[size_t(r)].vals[18]);
        }
        auto [o_sorted, m_sorted] = run_single(req, tks_sorted);
        auto [o_shuf, m_shuf] = run_single(req, tks_shuf);
        check((o_sorted.plan.flags & 1u) != 0u && o_sorted.plan.kept_n >= 1,
              "sorted fast-path equivalence: certified hit");
        check(std::memcmp(&o_sorted, &o_shuf, sizeof(o_sorted)) == 0,
              "sorted fast-path vs shuffled bitonic sort: SoloTree16GpuVerOut memcmp == 0");
        check(m_sorted == m_shuf, "sorted fast-path vs shuffled bitonic sort: d_meta identical");
    }
    // Reason 2: tight min_p & tight top_p boundaries
    {
        auto req = make_base_req();
        req.min_p = std::exp(-1.0f);
        auto tks = make_base_topks();
        tks[0].vals[0] = 5.0f;
        tks[0].vals[1] = 4.0f + 1e-6f; // within 1e-4 of floor == 4.0
        auto [o, m] = run_single(req, tks);
        check(o.plan.kept_n == 0 && o.fallback_reason == 2, "fallback reason 2: tight min_p");
        verify_meta_layout(m, req, false, 0, 0, "fallback min_p d_meta");
    }
    {
        auto req = make_base_req();
        req.top_p = 0.5f;
        auto tks = make_base_topks();
        for (int k = 0; k < 4; ++k) tks[0].vals[k] = 5.0f; // cum[1] == 0.5 == top_p
        auto [o, m] = run_single(req, tks);
        check(o.plan.kept_n == 0 && o.fallback_reason == 2, "fallback reason 2: tight top_p");
        verify_meta_layout(m, req, false, 0, 0, "fallback top_p d_meta");
    }
    // Reason 3: tight acceptance boundary (u * q_d == p_d)
    {
        auto req = make_base_req();
        auto tks = make_base_topks();
        for (int k = 0; k < 4; ++k) tks[0].vals[k] = 5.0f; // p_d = 0.25, q_d = 1.0 -> u = 0.25 on boundary
        req.u_hi[0] = 0.25f;
        req.u_lo[0] = 0.0f;
        auto [o, m] = run_single(req, tks);
        check(o.plan.kept_n == 0 && o.fallback_reason == 3, "fallback reason 3: tight accept boundary");
        verify_meta_layout(m, req, false, 0, 0, "fallback acc d_meta");
    }
    // Reason 4: tight residual draw boundary
    {
        auto req = make_base_req();
        req.top_k = 2;
        auto tks = make_base_topks();
        tks[0].vals[0] = 5.0f;
        tks[0].vals[1] = 5.0f; // p=[0.5, 0.5]
        req.win_tok[1] = 99;   // absent -> rejected, res=[0.5, 0.5], res_sum=1.0
        req.q_n[1] = 1;
        req.q_ids[1][0] = 99;
        req.q_p[1][0] = 1.0f;
        req.u_hi[0] = 0.5f;
        req.u_hi[1] = 0.5f; // target == 0.5 == cum[0] -> exact residual boundary
        auto [o, m] = run_single(req, tks);
        check(o.plan.kept_n == 0 && o.fallback_reason == 4, "fallback reason 4: tight residual boundary");
        verify_meta_layout(m, req, false, 0, 0, "fallback res d_meta");
    }
    // Reason 5: degenerate res_sum == 0
    {
        auto req = make_base_req();
        req.top_k = 2;
        auto tks = make_base_topks();
        tks[0].vals[0] = 5.0f;
        tks[0].vals[1] = 5.0f; // p[0]=0.5, p[1]=0.5
        req.win_tok[1] = 99;   // absent from cand -> rejected, q=[0.5 on 0, 0.5 on 1] -> res_sum == 0
        req.q_n[1] = 2;
        req.q_ids[1][0] = 0; req.q_p[1][0] = 0.5f;
        req.q_ids[1][1] = 1; req.q_p[1][1] = 0.5f;
        auto [o, m] = run_single(req, tks);
        check(o.plan.kept_n == 0 && o.fallback_reason == 5, "fallback reason 5: degenerate res_sum == 0");
        verify_meta_layout(m, req, false, 0, 0, "fallback degen d_meta");
    }
    // Reason 6: stop token hit
    {
        auto req = make_base_req();
        auto tks = make_base_topks();
        req.stop_toks[0] = 1; // child 1 is accepted (p_d > 0.99 if peaked)
        tks[0].vals[0] = 10.0f; tks[0].ids[0] = 1;
        tks[0].vals[1] = 0.0f;  tks[0].ids[1] = 0;
        req.u_hi[0] = 0.1f;
        auto [o, m] = run_single(req, tks);
        check(o.plan.kept_n == 0 && o.fallback_reason == 6, "fallback reason 6: stop token");
        verify_meta_layout(m, req, false, 0, 0, "fallback stop d_meta");
    }
    // Reason 7: max_emit budget cap
    {
        auto req = make_base_req();
        req.max_emit = 1;
        auto tks = make_base_topks();
        tks[0].vals[0] = 10.0f; tks[0].ids[0] = 1;
        tks[0].vals[1] = 0.0f;  tks[0].ids[1] = 0;
        req.u_hi[0] = 0.1f;
        auto [o, m] = run_single(req, tks);
        check(o.plan.kept_n == 0 && o.fallback_reason == 7, "fallback reason 7: max_emit budget");
        verify_meta_layout(m, req, false, 0, 0, "fallback budget d_meta");
    }
}

// ---------------------------------------------------------------------------
// Test 2: 220+ Greedy Tree16 (T <= 0) Parity + Stop/Budget Fallback
// ---------------------------------------------------------------------------
void test_greedy_tree16_parity(g::Stream stream) {
    constexpr int kVocab = 2048;
    constexpr int kMetaHalf = 8;
    constexpr int kMetaTotal = 32;
    constexpr int32_t kMaskTok = 777;

    Buffer d_req_buf(sizeof(p::SoloTree16VerifyReq));
    Buffer d_picks_buf(16u * sizeof(p::Likeliest));
    Buffer d_out_buf(sizeof(p::SoloTree16GpuVerOut));
    Buffer d_meta_buf(kMetaTotal * sizeof(int32_t));

    std::mt19937_64 gen(0x63EE0116ULL);
    const int t_choices[4] = {4, 8, 12, 16};
    int certified = 0;

    for (int tc = 0; tc < 220; ++tc) {
        const int t = t_choices[tc % 4];
        const auto raw_par = build_random_tree_parents(t, (tc / 4) % 4, gen);
        p::PolyTreeSpec16 ts{};
        p::rebuild_poly_tree16_dfs(raw_par.data(), t, &ts);

        int32_t win_tok[16] = {};
        for (int i = 0; i < t; ++i) win_tok[i] = 10 + int32_t(gen() % 500u);

        std::vector<p::Likeliest> picks(static_cast<size_t>(t));
        for (int i = 0; i < t; ++i) {
            // Bias picks to match one of i's children 70% of the time so deep non-identity branches are exercised!
            std::vector<int> ch;
            for (int b = i + 1; b < t; ++b) {
                if (int(ts.parent[b]) == i) ch.push_back(b);
            }
            if (!ch.empty() && (gen() % 10u) < 7u) {
                picks[size_t(i)].token = win_tok[ch[gen() % ch.size()]];
            } else {
                picks[size_t(i)].token = 600 + int32_t(gen() % 500u);
            }
            picks[size_t(i)].prob = 0.9f;
        }
        const bool force_stop = (tc % 25 == 0);
        if (force_stop) picks[0].token = 2000;

        p::SoloTree16VerifyReq req{};
        req.pos0 = 64 + tc;
        req.t = t;
        req.mode = 0;
        req.n_vocab = kVocab;
        req.max_emit = kMetaHalf;
        req.epoch = 5;
        req.mask_tok = kMaskTok;
        req.meta_half = kMetaHalf;
        req.meta_blk_off = kMetaHalf;
        req.meta_anc_off = 2 * kMetaHalf;
        req.meta_tok_off = 2 * kMetaHalf + 8;
        req.meta_total_ints = kMetaTotal;
        req.n_stops = 1;
        req.stop_toks[0] = 2000;
        for (int i = 0; i < t; ++i) {
            req.win_tok[i] = win_tok[i];
            req.parent[i] = ts.parent[i];
        }

        d_req_buf.put(&req, sizeof(req));
        d_picks_buf.put(picks.data(), size_t(t) * sizeof(p::Likeliest));
        p::poly_a10_solo_tree16_verify_and_stage(
            d_req_buf.as<p::SoloTree16VerifyReq>(), d_picks_buf.as<p::Likeliest>(), nullptr,
            d_out_buf.as<p::SoloTree16GpuVerOut>(), d_meta_buf.as<int32_t>(), kMetaTotal, t, stream);
        ck(g::stream_synchronize(stream));

        const p::SoloTree16GpuVerOut gout = d_out_buf.read<p::SoloTree16GpuVerOut>(1)[0];
        const auto meta = d_meta_buf.read<int32_t>(kMetaTotal);

        if (force_stop) {
            check(gout.plan.kept_n == 0 && gout.fallback_reason == 6, "greedy stop fallback reason 6");
            verify_meta_layout(meta, req, false, 0, 0, "greedy stop d_meta");
            continue;
        }

        const auto cpu = p::run_solo_greedy_tree16_verify(
            ts.parent, win_tok, t, /*emit_on_reject=*/false,
            [&](int row, bool&) { return picks[size_t(row)].token; },
            [](int32_t) { return true; }, [](int32_t) {});

        if (cpu.kept_n > kMetaHalf) {
            check(gout.plan.kept_n == 0 && gout.fallback_reason == 7, "greedy budget fallback reason 7");
            verify_meta_layout(meta, req, false, 0, 0, "greedy budget d_meta");
        } else {
            ++certified;
            check((gout.plan.flags & 1u) != 0u, "greedy certified flag");
            check(gout.plan.kept_n == cpu.kept_n, "greedy parity: kept_n");
            check(gout.right == cpu.right, "greedy parity: right");
            check(gout.next_token == cpu.next_token, "greedy parity: next_token");
            check(gout.rng_draws == 0, "greedy parity: rng_draws == 0");
            for (int i = 0; i < cpu.kept_n; ++i) {
                check(gout.cpath_idx[i] == cpu.cpath.idx[i], "greedy parity: cpath_idx");
                check(gout.acc_toks[i] == cpu.acc_toks[i], "greedy parity: acc_toks");
            }
            verify_meta_layout(meta, req, true, gout.plan.kept_n, gout.next_token, "greedy certified d_meta");
        }
    }
    std::printf("Test 2 (Greedy Tree16 parity): %d certified / 220 cases\n", certified);
    check(certified >= 180, "greedy certified count >= 180");

    // Mode 0 non-positive / non-finite prob fallback tests (must fall back with reason 1 and zero KV writes).
    const float bad_probs[4] = {
        0.0f,
        -1.0f,
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
    };
    for (int depth_node = 0; depth_node < 2; ++depth_node) {
        for (int bi = 0; bi < 4; ++bi) {
            constexpr int t = 4;
            int32_t win_tok[16] = {10, 20, 30, 40};
            int8_t parent[16] = {-1, 0, 1, 2};
            std::vector<p::Likeliest> picks(static_cast<size_t>(t));
            picks[0] = {20, 0.9f};
            picks[1] = {30, 0.9f};
            picks[2] = {99, 0.9f};
            picks[3] = {99, 0.9f};
            picks[static_cast<size_t>(depth_node)].prob = bad_probs[bi];

            p::SoloTree16VerifyReq req{};
            req.pos0 = 32;
            req.t = t;
            req.mode = 0;
            req.n_vocab = kVocab;
            req.max_emit = kMetaHalf;
            req.epoch = 5;
            req.mask_tok = kMaskTok;
            req.meta_half = kMetaHalf;
            req.meta_blk_off = kMetaHalf;
            req.meta_anc_off = 2 * kMetaHalf;
            req.meta_tok_off = 2 * kMetaHalf + 8;
            req.meta_total_ints = kMetaTotal;
            for (int i = 0; i < t; ++i) {
                req.win_tok[i] = win_tok[i];
                req.parent[i] = parent[i];
            }

            d_req_buf.put(&req, sizeof(req));
            d_picks_buf.put(picks.data(), size_t(t) * sizeof(p::Likeliest));
            p::poly_a10_solo_tree16_verify_and_stage(
                d_req_buf.as<p::SoloTree16VerifyReq>(), d_picks_buf.as<p::Likeliest>(), nullptr,
                d_out_buf.as<p::SoloTree16GpuVerOut>(), d_meta_buf.as<int32_t>(), kMetaTotal, t, stream);
            ck(g::stream_synchronize(stream));

            const p::SoloTree16GpuVerOut gout = d_out_buf.read<p::SoloTree16GpuVerOut>(1)[0];
            const auto meta = d_meta_buf.read<int32_t>(kMetaTotal);
            check((gout.plan.flags & 1u) == 0u && gout.plan.kept_n == 0 && gout.fallback_reason == 1,
                  "greedy bad prob triggers fallback reason 1");
            verify_meta_layout(meta, req, false, 0, 0, "greedy bad prob safe d_meta");
        }
    }
}

// ---------------------------------------------------------------------------
// Test 3: All 5 Device-Indirect Solo Commit Kernels Parity + Zero-Mutation Fallback
// ---------------------------------------------------------------------------
void test_commit_kernels_parity_and_zero_mutation(g::Stream stream) {
    std::mt19937 rng(0xC0441716u);
    auto rand_f = [&](size_t n, float lo, float hi) {
        std::uniform_real_distribution<float> d(lo, hi);
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = d(rng);
        return v;
    };
    auto rand_u8 = [&](size_t n) {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = uint8_t(rng() & 0xFFu);
        return v;
    };

    // Non-identity commit path (kept_n = 5): [0, 2, 5, 9, 13]
    const int8_t path_idx[16] = {0, 2, 5, 9, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const int kKeep = 5;
    const p::SoloTree16CommitPlan plan_hit = make_plan(kKeep, path_idx, true);
    const p::SoloTree16CommitPlan plan_fb = make_plan(0, path_idx, false);
    const int8_t id_idx[16] = {0, 1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const p::SoloTree16CommitPlan plan_ident = make_plan(kKeep, id_idx, true);
    const p::Q4CommitPath q4p = make_q4_path(kKeep, path_idx);

    Buffer d_plan_hit(sizeof(p::SoloTree16CommitPlan)); d_plan_hit.put(&plan_hit, sizeof(plan_hit));
    Buffer d_plan_fb(sizeof(p::SoloTree16CommitPlan));  d_plan_fb.put(&plan_fb, sizeof(plan_fb));
    Buffer d_plan_id(sizeof(p::SoloTree16CommitPlan));  d_plan_id.put(&plan_ident, sizeof(plan_ident));

    // (3a) compact_rows_f32
    {
        constexpr size_t kRowFloats = 1024;
        const auto init = rand_f(16u * kRowFloats, -1.0f, 1.0f);
        Buffer b_ref(init), b_got(init), b_fb(init), b_id(init);
        p::q4_compact_rows_f32(b_ref.as<float>(), kRowFloats, kKeep, q4p, stream);
        p::poly_a10_solo_t16_compact_rows_f32(b_got.as<float>(), kRowFloats, d_plan_hit.as<p::SoloTree16CommitPlan>(), stream);
        p::poly_a10_solo_t16_compact_rows_f32(b_fb.as<float>(), kRowFloats, d_plan_fb.as<p::SoloTree16CommitPlan>(), stream);
        p::poly_a10_solo_t16_compact_rows_f32(b_id.as<float>(), kRowFloats, d_plan_id.as<p::SoloTree16CommitPlan>(), stream);
        ck(g::stream_synchronize(stream));
        check(b_got.read<float>(init.size()) == b_ref.read<float>(init.size()), "compact_rows_f32 bit-exact parity");
        check(b_fb.read<float>(init.size()) == init, "compact_rows_f32 fallback zero-mutation");
        check(b_id.read<float>(init.size()) == init, "compact_rows_f32 identity-path zero-mutation");
    }

    // (3b) gdn_commit_all_layers (F32 & BF16)
    for (int bf16_mode = 0; bf16_mode < 2; ++bf16_mode) {
        const bool bf16 = (bf16_mode == 1);
        constexpr int kLayers = 2, kDim = 128, kVHeads = 4, kKHeads = 2, kRows = 16;
        constexpr int kConvDim = (2 * kKHeads + kVHeads) * kDim;
        const size_t st_elems = size_t(kVHeads) * kDim * kDim;
        const size_t st_bytes = st_elems * (bf16 ? 2u : 4u);

        std::vector<std::vector<float>> past_init(kLayers);
        std::vector<std::vector<uint8_t>> st_init(kLayers);
        std::vector<std::unique_ptr<Buffer>> past_ref, past_got, past_fb;
        std::vector<std::unique_ptr<Buffer>> st_ref, st_got, st_fb;
        std::vector<std::unique_ptr<Buffer>> raw_qkv, qkv, alpha, beta;

        std::vector<p::Q4GdnRoLayer> h_ref(kLayers), h_got(kLayers), h_fb(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            past_init[size_t(l)] = rand_f(size_t(kConvDim) * 3, -0.5f, 0.5f);
            const auto sf = rand_f(st_elems, -0.3f, 0.3f);
            st_init[size_t(l)].resize(st_bytes);
            if (bf16) {
                for (size_t i = 0; i < st_elems; ++i) {
                    const uint16_t b = f32_to_bf16(sf[i]);
                    std::memcpy(st_init[size_t(l)].data() + i * 2u, &b, 2);
                }
            } else {
                std::memcpy(st_init[size_t(l)].data(), sf.data(), st_bytes);
            }
            past_ref.emplace_back(std::make_unique<Buffer>(past_init[size_t(l)]));
            past_got.emplace_back(std::make_unique<Buffer>(past_init[size_t(l)]));
            past_fb.emplace_back(std::make_unique<Buffer>(past_init[size_t(l)]));
            st_ref.emplace_back(std::make_unique<Buffer>(st_bytes)); st_ref.back()->put(st_init[size_t(l)].data(), st_bytes);
            st_got.emplace_back(std::make_unique<Buffer>(st_bytes)); st_got.back()->put(st_init[size_t(l)].data(), st_bytes);
            st_fb.emplace_back(std::make_unique<Buffer>(st_bytes));  st_fb.back()->put(st_init[size_t(l)].data(), st_bytes);

            raw_qkv.emplace_back(std::make_unique<Buffer>(rand_f(size_t(kRows) * kConvDim, -0.5f, 0.5f)));
            qkv.emplace_back(std::make_unique<Buffer>(rand_f(size_t(kRows) * kConvDim, -0.25f, 0.25f)));
            alpha.emplace_back(std::make_unique<Buffer>(rand_f(size_t(kRows) * kVHeads, 0.8f, 0.99f)));
            beta.emplace_back(std::make_unique<Buffer>(rand_f(size_t(kRows) * kVHeads, 0.05f, 0.5f)));

            h_ref[size_t(l)] = {past_ref.back()->as<float>(), st_ref.back()->as<float>(),
                                raw_qkv.back()->as<float>(), qkv.back()->as<float>(),
                                alpha.back()->as<float>(), beta.back()->as<float>()};
            h_got[size_t(l)] = {past_got.back()->as<float>(), st_got.back()->as<float>(),
                                raw_qkv.back()->as<float>(), qkv.back()->as<float>(),
                                alpha.back()->as<float>(), beta.back()->as<float>()};
            h_fb[size_t(l)]  = {past_fb.back()->as<float>(), st_fb.back()->as<float>(),
                                raw_qkv.back()->as<float>(), qkv.back()->as<float>(),
                                alpha.back()->as<float>(), beta.back()->as<float>()};
        }
        Buffer d_lref(size_t(kLayers) * sizeof(p::Q4GdnRoLayer)); d_lref.put(h_ref.data(), size_t(kLayers) * sizeof(p::Q4GdnRoLayer));
        Buffer d_lgot(size_t(kLayers) * sizeof(p::Q4GdnRoLayer)); d_lgot.put(h_got.data(), size_t(kLayers) * sizeof(p::Q4GdnRoLayer));
        Buffer d_lfb(size_t(kLayers) * sizeof(p::Q4GdnRoLayer));  d_lfb.put(h_fb.data(), size_t(kLayers) * sizeof(p::Q4GdnRoLayer));

        p::q4_gdn_commit_all_layers(d_lref.as<p::Q4GdnRoLayer>(), kLayers, kDim, kVHeads, kKHeads, kKeep, &q4p, stream, bf16);
        p::poly_a10_solo_t16_gdn_commit_all_layers(d_lgot.as<p::Q4GdnRoLayer>(), kLayers, kDim, kVHeads, kKHeads,
                                                   d_plan_hit.as<p::SoloTree16CommitPlan>(), stream, bf16);
        p::poly_a10_solo_t16_gdn_commit_all_layers(d_lfb.as<p::Q4GdnRoLayer>(), kLayers, kDim, kVHeads, kKHeads,
                                                   d_plan_fb.as<p::SoloTree16CommitPlan>(), stream, bf16);
        ck(g::stream_synchronize(stream));

        for (int l = 0; l < kLayers; ++l) {
            check(past_got[size_t(l)]->read<float>(past_init[size_t(l)].size()) ==
                  past_ref[size_t(l)]->read<float>(past_init[size_t(l)].size()),
                  bf16 ? "gdn_commit_bf16 past parity" : "gdn_commit_f32 past parity");
            check(st_got[size_t(l)]->read<uint8_t>(st_bytes) == st_ref[size_t(l)]->read<uint8_t>(st_bytes),
                  bf16 ? "gdn_commit_bf16 state parity" : "gdn_commit_f32 state parity");
            check(past_fb[size_t(l)]->read<float>(past_init[size_t(l)].size()) == past_init[size_t(l)],
                  bf16 ? "gdn_commit_bf16 past zero-mutation" : "gdn_commit_f32 past zero-mutation");
            check(st_fb[size_t(l)]->read<uint8_t>(st_bytes) == st_init[size_t(l)],
                  bf16 ? "gdn_commit_bf16 state zero-mutation" : "gdn_commit_f32 state zero-mutation");
        }
    }

    // (3c) ple_hist_commit
    {
        constexpr int kChannels = 512, kConvK = 4, kDil = 3, kHlen = 9;
        const auto ro_in = rand_f(16u * kChannels, -1.0f, 1.0f);
        const auto hist_init = rand_f(size_t(kChannels) * kHlen, -1.0f, 1.0f);
        Buffer b_ro(ro_in), h_ref(hist_init), h_got(hist_init), h_fb(hist_init);
        p::q4_ple_hist_commit(b_ro.as<float>(), h_ref.as<float>(), kChannels, kConvK, kDil, kKeep, &q4p, stream);
        p::poly_a10_solo_t16_ple_hist_commit(b_ro.as<float>(), h_got.as<float>(), kChannels, kConvK, kDil,
                                             d_plan_hit.as<p::SoloTree16CommitPlan>(), stream);
        p::poly_a10_solo_t16_ple_hist_commit(b_ro.as<float>(), h_fb.as<float>(), kChannels, kConvK, kDil,
                                             d_plan_fb.as<p::SoloTree16CommitPlan>(), stream);
        ck(g::stream_synchronize(stream));
        check(h_got.read<float>(hist_init.size()) == h_ref.read<float>(hist_init.size()), "ple_hist_commit parity");
        check(h_fb.read<float>(hist_init.size()) == hist_init, "ple_hist_commit fallback zero-mutation");
    }

    // (3d) kv_compact_all_layers across all 4 kv_mode values (0=FP16, 1=Q8_0, 2=NVFP4, 3=Q4_0)
    for (int kv_mode = 0; kv_mode <= 3; ++kv_mode) {
        constexpr int kNKv = 2, kHd = 256, kMaxPos = 32;
        constexpr int64_t kPos0 = 10, kPfxLen = 4;
        const size_t stride = size_t(kNKv) * kHd;
        const size_t nb = stride / 32u;
        const size_t row_p = (kv_mode == 0) ? stride * 2u
                           : (kv_mode == 2) ? (size_t(kNKv) * (kHd / 2u + kHd / 16u))
                                            : stride;
        const size_t row_a = (kv_mode == 1 || kv_mode == 3) ? (nb * 2u) : 16u;
        const size_t row_q = (kv_mode == 3) ? (nb * 18u) : 16u;

        const auto kp_i = rand_u8(kMaxPos * row_p), vp_i = rand_u8(kMaxPos * row_p);
        const auto ka_i = rand_u8(kMaxPos * row_a), va_i = rand_u8(kMaxPos * row_a);
        const auto kq_i = rand_u8(kMaxPos * row_q), vq_i = rand_u8(kMaxPos * row_q);

        auto mk_b = [](const std::vector<uint8_t>& v) {
            auto b = std::make_unique<Buffer>(v.size());
            b->put(v.data(), v.size());
            return b;
        };
        auto kp_r = mk_b(kp_i), vp_r = mk_b(vp_i), ka_r = mk_b(ka_i), va_r = mk_b(va_i), kq_r = mk_b(kq_i), vq_r = mk_b(vq_i);
        auto kp_g = mk_b(kp_i), vp_g = mk_b(vp_i), ka_g = mk_b(ka_i), va_g = mk_b(va_i), kq_g = mk_b(kq_i), vq_g = mk_b(vq_i);
        auto kp_f = mk_b(kp_i), vp_f = mk_b(vp_i), ka_f = mk_b(ka_i), va_f = mk_b(va_i), kq_f = mk_b(kq_i), vq_f = mk_b(vq_i);

        p::Q4KvCompactLayer lr{kp_r->ptr, vp_r->ptr, (kv_mode == 1 || kv_mode == 3) ? ka_r->ptr : nullptr,
                               (kv_mode == 1 || kv_mode == 3) ? va_r->ptr : nullptr,
                               kv_mode == 3 ? kq_r->ptr : nullptr, kv_mode == 3 ? vq_r->ptr : nullptr};
        p::Q4KvCompactLayer lg{kp_g->ptr, vp_g->ptr, (kv_mode == 1 || kv_mode == 3) ? ka_g->ptr : nullptr,
                               (kv_mode == 1 || kv_mode == 3) ? va_g->ptr : nullptr,
                               kv_mode == 3 ? kq_g->ptr : nullptr, kv_mode == 3 ? vq_g->ptr : nullptr};
        p::Q4KvCompactLayer lf{kp_f->ptr, vp_f->ptr, (kv_mode == 1 || kv_mode == 3) ? ka_f->ptr : nullptr,
                               (kv_mode == 1 || kv_mode == 3) ? va_f->ptr : nullptr,
                               kv_mode == 3 ? kq_f->ptr : nullptr, kv_mode == 3 ? vq_f->ptr : nullptr};

        Buffer d_lr(sizeof(lr)); d_lr.put(&lr, sizeof(lr));
        Buffer d_lg(sizeof(lg)); d_lg.put(&lg, sizeof(lg));
        Buffer d_lf(sizeof(lf)); d_lf.put(&lf, sizeof(lf));

        p::q4_kv_compact_all_layers(d_lr.as<p::Q4KvCompactLayer>(), 1, kv_mode, kNKv, kHd, stride, kPos0, kKeep, q4p, stream, kPfxLen);
        p::poly_a10_solo_t16_kv_compact_all_layers(d_lg.as<p::Q4KvCompactLayer>(), 1, kv_mode, kNKv, kHd, stride, kPos0,
                                                   d_plan_hit.as<p::SoloTree16CommitPlan>(), stream, kPfxLen);
        p::poly_a10_solo_t16_kv_compact_all_layers(d_lf.as<p::Q4KvCompactLayer>(), 1, kv_mode, kNKv, kHd, stride, kPos0,
                                                   d_plan_fb.as<p::SoloTree16CommitPlan>(), stream, kPfxLen);
        ck(g::stream_synchronize(stream));

        check(kp_g->read<uint8_t>(kp_i.size()) == kp_r->read<uint8_t>(kp_i.size()), "kv_compact k_primary parity");
        check(vp_g->read<uint8_t>(vp_i.size()) == vp_r->read<uint8_t>(vp_i.size()), "kv_compact v_primary parity");
        check(ka_g->read<uint8_t>(ka_i.size()) == ka_r->read<uint8_t>(ka_i.size()), "kv_compact k_aux parity");
        check(va_g->read<uint8_t>(va_i.size()) == va_r->read<uint8_t>(va_i.size()), "kv_compact v_aux parity");
        check(kq_g->read<uint8_t>(kq_i.size()) == kq_r->read<uint8_t>(kq_i.size()), "kv_compact k_q4 parity");
        check(vq_g->read<uint8_t>(vq_i.size()) == vq_r->read<uint8_t>(vq_i.size()), "kv_compact v_q4 parity");
        check(kp_f->read<uint8_t>(kp_i.size()) == kp_i && vp_f->read<uint8_t>(vp_i.size()) == vp_i &&
              ka_f->read<uint8_t>(ka_i.size()) == ka_i && va_f->read<uint8_t>(va_i.size()) == va_i &&
              kq_f->read<uint8_t>(kq_i.size()) == kq_i && vq_f->read<uint8_t>(vq_i.size()) == vq_i,
              "kv_compact fallback zero-mutation");
    }

    // (3e) idx_commit (F32 & F16 pool)
    for (int f16_mode = 0; f16_mode < 2; ++f16_mode) {
        const bool pool_f16 = (f16_mode == 1);
        constexpr int kIdxDim = 128, kIdxBlock = 16, kNRot = 64, kPoolBlocks = 8;
        constexpr int64_t kPos0 = 29, kTurn0 = 29;
        constexpr int32_t kPfxBlocks = 1;
        const size_t pool_bytes = size_t(kPoolBlocks) * kIdxDim * (pool_f16 ? 2u : 4u);

        const auto kraw = rand_f(16u * kIdxDim, -0.8f, 0.8f);
        const auto w_norm = rand_f(kIdxDim, 0.5f, 1.5f);
        const auto ring_i = rand_f(128u * kIdxDim, -0.8f, 0.8f);
        const auto pool_i = rand_u8(pool_bytes);

        Buffer b_kraw(kraw), b_wn(w_norm);
        Buffer r_ref(ring_i), r_got(ring_i), r_fb(ring_i);
        Buffer p_ref(pool_bytes), p_got(pool_bytes), p_fb(pool_bytes);
        p_ref.put(pool_i.data(), pool_bytes);
        p_got.put(pool_i.data(), pool_bytes);
        p_fb.put(pool_i.data(), pool_bytes);

        const float theta_scale = std::pow(1000000.0f, -2.0f / float(kNRot));
        p::q4_tree16_idx_commit(b_kraw.as<float>(), b_wn.as<float>(), r_ref.as<float>(), p_ref.ptr, pool_f16,
                                kIdxDim, kIdxBlock, kNRot, theta_scale, 1e-6f, kPos0, kTurn0, kKeep, q4p, stream,
                                kPfxBlocks);
        p::poly_a10_solo_t16_idx_commit(b_kraw.as<float>(), b_wn.as<float>(), r_got.as<float>(), p_got.ptr, pool_f16,
                                        kIdxDim, kIdxBlock, kNRot, theta_scale, 1e-6f, kPos0, kTurn0,
                                        d_plan_hit.as<p::SoloTree16CommitPlan>(), stream, kPfxBlocks);
        p::poly_a10_solo_t16_idx_commit(b_kraw.as<float>(), b_wn.as<float>(), r_fb.as<float>(), p_fb.ptr, pool_f16,
                                        kIdxDim, kIdxBlock, kNRot, theta_scale, 1e-6f, kPos0, kTurn0,
                                        d_plan_fb.as<p::SoloTree16CommitPlan>(), stream, kPfxBlocks);
        ck(g::stream_synchronize(stream));

        const auto rg = r_got.read<float>(ring_i.size());
        const auto rr = r_ref.read<float>(ring_i.size());
        const auto rf = r_fb.read<float>(ring_i.size());
        const auto pg = p_got.read<uint8_t>(pool_bytes);
        const auto pr = p_ref.read<uint8_t>(pool_bytes);
        const auto pf = p_fb.read<uint8_t>(pool_bytes);
        check(std::memcmp(rg.data(), rr.data(), ring_i.size() * sizeof(float)) == 0,
              pool_f16 ? "idx_commit_f16 ring memcmp == 0" : "idx_commit_f32 ring memcmp == 0");
        check(std::memcmp(pg.data(), pr.data(), pool_bytes) == 0,
              pool_f16 ? "idx_commit_f16 pool memcmp == 0" : "idx_commit_f32 pool memcmp == 0");
        check(std::memcmp(rf.data(), ring_i.data(), ring_i.size() * sizeof(float)) == 0 &&
                  std::memcmp(pf.data(), pool_i.data(), pool_bytes) == 0,
              pool_f16 ? "idx_commit_f16 fallback zero-mutation" : "idx_commit_f32 fallback zero-mutation");
    }

    // (3f) gdn_commit_all_layers_v2 (F32 & BF16, float4 fast_math=true): bit-identical memcmp == 0 vs v2_raw
    //      plus kept_n == 0 fallback zero-mutation proof.
    {
        struct RestoreGdnV2 {
            ~RestoreGdnV2() { p::metal_gdn_commit_v2_set_override(-1); }
        } restore_v2;
        p::metal_gdn_commit_v2_set_override(1);
        const bool v2_active = p::metal_gdn_commit_v2_enabled();
        if (v2_active) {
            check(p::solo_tree16_presubmit_ready(false), "solo_tree16_presubmit_ready(false) with gdn_v2=1");
            check(p::solo_tree16_presubmit_ready(true), "solo_tree16_presubmit_ready(true) with gdn_v2=1");
            for (int bf16_mode = 0; bf16_mode < 2; ++bf16_mode) {
                const bool bf16 = (bf16_mode == 1);
                constexpr int kLayers = 2, kDim = 128, kVHeads = 8, kKHeads = 4, kRows = 16;
                constexpr int kConvDim = (2 * kKHeads + kVHeads) * kDim;
                const size_t st_elems = size_t(kVHeads) * kDim * kDim;
                const size_t st_bytes = st_elems * (bf16 ? 2u : 4u);

                std::vector<std::vector<float>> past_init(kLayers);
                std::vector<std::vector<uint8_t>> st_init(kLayers);
                std::vector<std::unique_ptr<Buffer>> past_ref, past_got, past_fb;
                std::vector<std::unique_ptr<Buffer>> st_ref, st_got, st_fb;
                std::vector<std::unique_ptr<Buffer>> raw_qkv, qkv, alpha, beta;

                std::vector<p::Q4GdnRoLayer> h_ref(kLayers), h_got(kLayers), h_fb(kLayers);
                for (int l = 0; l < kLayers; ++l) {
                    past_init[size_t(l)] = rand_f(size_t(kConvDim) * 3, -0.5f, 0.5f);
                    const auto sf = rand_f(st_elems, -0.3f, 0.3f);
                    st_init[size_t(l)].resize(st_bytes);
                    if (bf16) {
                        for (size_t i = 0; i < st_elems; ++i) {
                            const uint16_t b = f32_to_bf16(sf[i]);
                            std::memcpy(st_init[size_t(l)].data() + i * 2u, &b, 2);
                        }
                    } else {
                        std::memcpy(st_init[size_t(l)].data(), sf.data(), st_bytes);
                    }
                    past_ref.emplace_back(std::make_unique<Buffer>(past_init[size_t(l)]));
                    past_got.emplace_back(std::make_unique<Buffer>(past_init[size_t(l)]));
                    past_fb.emplace_back(std::make_unique<Buffer>(past_init[size_t(l)]));
                    st_ref.emplace_back(std::make_unique<Buffer>(st_bytes));
                    st_ref.back()->put(st_init[size_t(l)].data(), st_bytes);
                    st_got.emplace_back(std::make_unique<Buffer>(st_bytes));
                    st_got.back()->put(st_init[size_t(l)].data(), st_bytes);
                    st_fb.emplace_back(std::make_unique<Buffer>(st_bytes));
                    st_fb.back()->put(st_init[size_t(l)].data(), st_bytes);

                    raw_qkv.emplace_back(std::make_unique<Buffer>(rand_f(size_t(kRows) * kConvDim, -0.5f, 0.5f)));
                    qkv.emplace_back(std::make_unique<Buffer>(rand_f(size_t(kRows) * kConvDim, -0.25f, 0.25f)));
                    alpha.emplace_back(std::make_unique<Buffer>(rand_f(size_t(kRows) * kVHeads, 0.8f, 0.99f)));
                    beta.emplace_back(std::make_unique<Buffer>(rand_f(size_t(kRows) * kVHeads, 0.05f, 0.5f)));

                    h_ref[size_t(l)] = {past_ref.back()->as<float>(), st_ref.back()->as<float>(),
                                        raw_qkv.back()->as<float>(), qkv.back()->as<float>(),
                                        alpha.back()->as<float>(), beta.back()->as<float>()};
                    h_got[size_t(l)] = {past_got.back()->as<float>(), st_got.back()->as<float>(),
                                        raw_qkv.back()->as<float>(), qkv.back()->as<float>(),
                                        alpha.back()->as<float>(), beta.back()->as<float>()};
                    h_fb[size_t(l)]  = {past_fb.back()->as<float>(), st_fb.back()->as<float>(),
                                        raw_qkv.back()->as<float>(), qkv.back()->as<float>(),
                                        alpha.back()->as<float>(), beta.back()->as<float>()};
                }
                Buffer d_lref(size_t(kLayers) * sizeof(p::Q4GdnRoLayer));
                d_lref.put(h_ref.data(), size_t(kLayers) * sizeof(p::Q4GdnRoLayer));
                Buffer d_lgot(size_t(kLayers) * sizeof(p::Q4GdnRoLayer));
                d_lgot.put(h_got.data(), size_t(kLayers) * sizeof(p::Q4GdnRoLayer));
                Buffer d_lfb(size_t(kLayers) * sizeof(p::Q4GdnRoLayer));
                d_lfb.put(h_fb.data(), size_t(kLayers) * sizeof(p::Q4GdnRoLayer));

                md::q4_gdn_commit_all_layers_v2_raw(d_lref.as<p::Q4GdnRoLayer>(), kLayers, kDim, kVHeads, kKHeads,
                                                    kKeep, &q4p, stream, bf16);
                p::poly_a10_solo_t16_gdn_commit_all_layers(d_lgot.as<p::Q4GdnRoLayer>(), kLayers, kDim, kVHeads,
                                                           kKHeads, d_plan_hit.as<p::SoloTree16CommitPlan>(), stream,
                                                           bf16);
                p::poly_a10_solo_t16_gdn_commit_all_layers(d_lfb.as<p::Q4GdnRoLayer>(), kLayers, kDim, kVHeads,
                                                           kKHeads, d_plan_fb.as<p::SoloTree16CommitPlan>(), stream,
                                                           bf16);
                ck(g::stream_synchronize(stream));

                for (int l = 0; l < kLayers; ++l) {
                    const auto pg = past_got[size_t(l)]->read<float>(past_init[size_t(l)].size());
                    const auto pr = past_ref[size_t(l)]->read<float>(past_init[size_t(l)].size());
                    const auto pf = past_fb[size_t(l)]->read<float>(past_init[size_t(l)].size());
                    const auto sg = st_got[size_t(l)]->read<uint8_t>(st_bytes);
                    const auto sr = st_ref[size_t(l)]->read<uint8_t>(st_bytes);
                    const auto sf = st_fb[size_t(l)]->read<uint8_t>(st_bytes);
                    check(std::memcmp(pg.data(), pr.data(), pg.size() * sizeof(float)) == 0,
                          bf16 ? "gdn_commit_v2_bf16 past memcmp == 0" : "gdn_commit_v2_f32 past memcmp == 0");
                    check(std::memcmp(sg.data(), sr.data(), st_bytes) == 0,
                          bf16 ? "gdn_commit_v2_bf16 state memcmp == 0" : "gdn_commit_v2_f32 state memcmp == 0");
                    check(std::memcmp(pf.data(), past_init[size_t(l)].data(), pf.size() * sizeof(float)) == 0,
                          bf16 ? "gdn_commit_v2_bf16 past zero-mutation" : "gdn_commit_v2_f32 past zero-mutation");
                    check(std::memcmp(sf.data(), st_init[size_t(l)].data(), st_bytes) == 0,
                          bf16 ? "gdn_commit_v2_bf16 state zero-mutation" : "gdn_commit_v2_f32 state zero-mutation");
                }
            }
        }
        std::printf("Test 3f (gdn_commit_v2 float4/bf16 memcmp==0 parity): completed (v2_active=%d)\n",
                    v2_active ? 1 : 0);
    }
    std::printf("Test 3 (5 device-indirect commit kernels + zero-mutation): completed\n");
}

// ---------------------------------------------------------------------------
// Test 4: Whitelist & 3 Atomic Rollbacks Policy Test
// ---------------------------------------------------------------------------
void test_policy_whitelist_and_rollbacks() {
    const bool orig_mtl4 = g::metal::mtl4_active();
    struct Restore {
        bool orig_mtl4;
        ~Restore() {
            p::metal_solo_tree16_presubmit_set_override_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
            md::set_metal_autotune_override_for_test(-1);
            md::set_metal_force_m3_override_for_test(-1);
            if (g::metal::mtl4_active() != orig_mtl4) (void) g::metal::enable_mtl4(orig_mtl4);
        }
    } guard{orig_mtl4};

    p::metal_solo_tree16_presubmit_set_override_for_test(-1);
    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(0);

    md::MetalHwTopo ultra{};
    ultra.is_apple10 = true;
    ultra.is_apple11 = false;
    ultra.gpu_gen = 17;
    ultra.gpu_cores = 60;
    ultra.host_ram_bytes = uint64_t(256) << 30;
    md::set_hw_topo_override_for_test(&ultra);

    // Must be disabled whenever MTL4 is inactive (rollback #3: STRATA_METAL_MTL4=0).
    (void) g::metal::enable_mtl4(false);
    check(!p::metal_solo_tree16_presubmit_enabled(), "policy: disabled when MTL4 inactive");

    // Verify all predicate terms unconditionally (even if the test host cannot activate MTL4).
    check(md::is_apple10_ultra_96g_tier(ultra), "policy: ultra topology matches whitelist");
    md::MetalHwTopo pro = ultra;
    pro.gpu_cores = 20;
    pro.host_ram_bytes = uint64_t(64) << 30;
    check(!md::is_apple10_ultra_96g_tier(pro), "policy: pro-64g excluded from whitelist");
    md::MetalHwTopo base16 = ultra;
    base16.gpu_cores = 8;
    base16.host_ram_bytes = uint64_t(16) << 30;
    check(!md::is_apple10_ultra_96g_tier(base16), "policy: base-16g excluded from whitelist");
    md::MetalHwTopo gen16 = ultra;
    gen16.is_apple10 = false;
    gen16.gpu_gen = 16;
    gen16.gpu_cores = 10;
    gen16.host_ram_bytes = uint64_t(16) << 30;
    check(!md::is_apple10_ultra_96g_tier(gen16), "policy: apple9-16g excluded from whitelist");

    md::set_metal_autotune_override_for_test(0);
    check(!md::metal_autotune_enabled() && !p::metal_solo_tree16_presubmit_enabled(),
          "policy: autotune=0 disables presubmit");
    md::set_metal_autotune_override_for_test(1);
    check(md::metal_autotune_enabled(), "policy: autotune=1 restores enabled");

    md::set_metal_force_m3_override_for_test(1);
    check(md::metal_force_m3_enabled() && !p::metal_solo_tree16_presubmit_enabled(),
          "policy: force_m3=1 disables presubmit");
    md::set_metal_force_m3_override_for_test(0);
    check(!md::metal_force_m3_enabled(), "policy: force_m3=0 restores enabled");

    const bool mtl4_ok = g::metal::enable_mtl4(true);
    if (mtl4_ok) {
        md::set_hw_topo_override_for_test(&ultra);
        check(p::metal_solo_tree16_presubmit_enabled(), "policy: enabled on apple10-ultra-96g+ with MTL4 active");

        // Rollback #1: STRATA_METAL_AUTOTUNE=0
        md::set_metal_autotune_override_for_test(0);
        check(!p::metal_solo_tree16_presubmit_enabled(), "policy: disabled when autotune=0 (MTL4 on)");
        md::set_metal_autotune_override_for_test(1);

        // Rollback #2: STRATA_METAL_FORCE_M3=1
        md::set_metal_force_m3_override_for_test(1);
        check(!p::metal_solo_tree16_presubmit_enabled(), "policy: disabled when force_m3=1 (MTL4 on)");
        md::set_metal_force_m3_override_for_test(0);

        // Non-Ultra tiers must stay OFF (zero extrapolation).
        md::set_hw_topo_override_for_test(&pro);
        check(!p::metal_solo_tree16_presubmit_enabled(), "policy: disabled on apple10-pro-64g (MTL4 on)");

        md::set_hw_topo_override_for_test(&base16);
        check(!p::metal_solo_tree16_presubmit_enabled(), "policy: disabled on apple10-16g (MTL4 on)");

        md::set_hw_topo_override_for_test(&gen16);
        check(!p::metal_solo_tree16_presubmit_enabled(), "policy: disabled on apple9-16g (MTL4 on)");
    }

    // Explicit C++ test override takes precedence.
    p::metal_solo_tree16_presubmit_set_override_for_test(1);
    check(p::metal_solo_tree16_presubmit_enabled(), "policy: test override=1 forces on");
    p::metal_solo_tree16_presubmit_set_override_for_test(0);
    check(!p::metal_solo_tree16_presubmit_enabled(), "policy: test override=0 forces off");
    std::printf("Test 4 (Policy whitelist & 3 atomic rollbacks): completed (mtl4_supported=%d)\n", mtl4_ok ? 1 : 0);
}

// ---------------------------------------------------------------------------
// Test 5: Host Consume Helper (emit_on_reject + Mid-Step Cancel) & DFlash2 CoW Discard
// ---------------------------------------------------------------------------
void test_consume_step_and_cow_high_pos() {
    struct FakeEngine {
        bool can_arm = false;
        int arm_calls = 0;
        bool consume_hit = true;
        p::SoloTree16PresubmitResult preset{};
        int finalize_calls = 0;
        int finalized_kept_n = 0;
        bool finalized_ending = false;

        int draft_block_cap() const { return 8; }
        bool can_arm_solo_tree16_presubmit() const { return can_arm; }
        bool arm_solo_tree16_presubmit(const p::SoloTree16PresubmitInput&) {
            ++arm_calls;
            return true;
        }
        bool consume_solo_tree16_presubmit(p::SoloTree16PresubmitResult& out) {
            if (!consume_hit) return false;
            out = preset;
            return true;
        }
        void finalize_solo_tree16_presubmit_keep(int kept_n, const p::PolyCommitPath&, bool ending_request) {
            ++finalize_calls;
            finalized_kept_n = kept_n;
            finalized_ending = ending_request;
        }
    };

    // (5a) Fast-path zero-work guard when can_arm_solo_tree16_presubmit() is false.
    {
        FakeEngine eng{};
        eng.can_arm = false;
        p::PolyTreeSpec16 ts{};
        ts.n = 4;
        ts.parent[0] = -1; ts.parent[1] = 0; ts.parent[2] = 1; ts.parent[3] = 2;
        int32_t w[4] = {10, 20, 30, 40};
        p::Sampling s{};
        s.temperature = 0.0f;
        std::vector<int32_t> eos = {2};
        std::mt19937_64 rng(42);
        const bool armed = p::try_arm_solo_tree16_presubmit(eng, &ts, nullptr, false, w, 4, 0, s, 32, 64, eos, &rng);
        check(!armed && eng.arm_calls == 0, "try_arm short-circuits when can_arm_solo_tree16_presubmit() is false");
    }

    auto make_preset = []() {
        p::SoloTree16PresubmitResult r{};
        r.kept_n = 4;
        r.right = 3;
        r.next_token = 500;
        r.rng_draws = 3;
        r.cpath.idx[0] = 0; r.cpath.idx[1] = 1; r.cpath.idx[2] = 2; r.cpath.idx[3] = 3;
        r.acc_toks[0] = 100; r.acc_toks[1] = 200; r.acc_toks[2] = 300; r.acc_toks[3] = 400;
        return r;
    };

    // (5b) Normal serve() (emit_on_reject=false) & serve_batch() (emit_on_reject=true).
    for (int emit_rej = 0; emit_rej < 2; ++emit_rej) {
        FakeEngine eng{};
        eng.preset = make_preset();
        std::mt19937_64 rng_got(99), rng_ref(99);
        for (int i = 0; i < 3; ++i) (void) std::generate_canonical<double, 53>(rng_ref);
        std::vector<int32_t> emitted, held;
        p::SoloTree16PresubmitResult out{};
        bool more = false;
        const bool ok = p::consume_solo_tree16_presubmit_step(
            eng, emit_rej != 0, rng_got,
            [&](int32_t tok) { emitted.push_back(tok); return true; },
            [&](int32_t tok) { held.push_back(tok); }, out, more);
        check(ok && more && !out.cancelled_mid_step && out.emitted_right == 3,
              "consume normal: flags and emitted_right");
        check(rng_got() == rng_ref(), "consume normal: exact rng advance");
        check(eng.finalize_calls == 1 && eng.finalized_kept_n == 4 && !eng.finalized_ending,
              "consume normal: finalize args");
        check(held == std::vector<int32_t>({200, 300, 400}), "consume normal: held tokens");
        if (emit_rej == 0) {
            check(emitted == std::vector<int32_t>({200, 300, 400}), "consume serve: emitted tokens");
        } else {
            check(emitted == std::vector<int32_t>({200, 300, 400, 500}), "consume batch: emitted tokens");
        }
    }

    // (5c) Mid-step async cancel at i=1 and i=2 for both emit_on_reject=false and true.
    for (int emit_rej = 0; emit_rej < 2; ++emit_rej) {
        for (int stop_on = 1; stop_on <= 2; ++stop_on) {
            FakeEngine eng{};
            eng.preset = make_preset();
            std::mt19937_64 rng(77);
            int calls = 0;
            std::vector<int32_t> held;
            p::SoloTree16PresubmitResult out{};
            bool more = true;
            const bool ok = p::consume_solo_tree16_presubmit_step(
                eng, emit_rej != 0, rng,
                [&](int32_t) { ++calls; return calls < stop_on; },
                [&](int32_t tok) { held.push_back(tok); }, out, more);
            check(ok && !more && out.cancelled_mid_step, "consume cancel: cancelled_mid_step set");
            check(out.emitted_right == stop_on - 1, "consume cancel: exact emitted_right");
            check(int(held.size()) == stop_on - 1, "consume cancel: partial held stopped");
            check(eng.finalize_calls == 1 && eng.finalized_kept_n == 4 && eng.finalized_ending,
                  "consume cancel: finalize called with ending_request=true");
        }
    }

    // (5d) serve_batch cancel on final next_token: all kept_n rows held, so cancelled_mid_step must stay false.
    {
        FakeEngine eng{};
        eng.preset = make_preset();
        std::mt19937_64 rng(55);
        int calls = 0;
        std::vector<int32_t> held;
        p::SoloTree16PresubmitResult out{};
        bool more = true;
        const bool ok = p::consume_solo_tree16_presubmit_step(
            eng, /*emit_on_reject=*/true, rng,
            [&](int32_t) { ++calls; return calls < 4; },
            [&](int32_t tok) { held.push_back(tok); }, out, more);
        check(ok && !more && !out.cancelled_mid_step && out.emitted_right == 3 && held.size() == 3u,
              "consume cancel on next_token: held matches kept_n, cancelled_mid_step=false");
        check(eng.finalize_calls == 1 && eng.finalized_ending, "consume cancel on next_token: ending_request=true");
    }

    // (5e) DFlash2Drafter mark_solo_presubmit_committed + discard_solo_presubmit updates slot 0 CoW high_pos.
    {
        p::DFlash2Drafter df2;
        check(df2.solo_slot0_high_pos_for_test() == 0, "df2 cow: initial high_pos == 0");
        df2.discard_solo_presubmit();
        check(df2.solo_slot0_high_pos_for_test() == 0, "df2 cow: uncommitted discard leaves high_pos == 0");
        df2.mark_solo_presubmit_committed(40, 5);
        df2.discard_solo_presubmit();
        check(df2.solo_slot0_high_pos_for_test() == 45, "df2 cow: committed discard advances high_pos to 45");
        df2.discard_solo_presubmit();
        check(df2.solo_slot0_high_pos_for_test() == 45, "df2 cow: second discard is idempotent");
        df2.mark_solo_presubmit_committed(45, 3);
        df2.discard_solo_presubmit();
        check(df2.solo_slot0_high_pos_for_test() == 48, "df2 cow: monotonic high_pos update to 48");
    }
    std::printf("Test 5 (Consume helper + mid-step cancel + DFlash2 CoW discard): completed\n");
}

// ---------------------------------------------------------------------------
// Test 9: consume_solo_tree16_presubmit_draft Guesses::Gate Accounting
//         (use_dcut == false [T>0 Leviathan / STRATA_DCUT=0] & use_dcut == true)
// ---------------------------------------------------------------------------
void test_presubmit_draft_guesses_gate_accounting() {
    struct FakeDraftEngine {
        int n = 7;
        int32_t toks[16] = {101, 102, 103, 104, 105, 106, 107};
        float probs[16] = {0.92f, 0.88f, 0.84f, 0.78f, 0.72f, 0.65f, 0.58f};
        int block_drafts() const { return n; }
        int32_t block_token(int i) const { return toks[i]; }
        float block_prob(int i) const { return probs[i]; }
    };

    // (9a) use_dcut == false over 40 rounds: Gate must record speculated rounds in seen[1] (never poison seen[0]),
    //      preserve ask_ms / has_ask_ms(), keep gate.pays == true, and keep guesses.begin(true, ...) == true.
    {
        FakeDraftEngine eng{};
        p::Guesses guesses;
        strata::spec::DraftPolicy policy(8);
        policy.set_all_cached(true);
        // Seed AR 1-token cost (~11 ms) vs 8-token verify (~13 ms total including ~1.45 ms ask_ms).
        const double seed_ms[8] = {11.0, 11.4, 11.7, 12.0, 12.3, 12.6, 12.8, 13.0};
        policy.seed_costs(seed_ms, 8, 8.0, 0);

        constexpr double kAskMs = 1.45;
        int ask_true_cnt = 0;
        for (int r = 0; r < 40; ++r) {
            const bool ask = guesses.begin(/*blocks=*/true, policy, /*at_once=*/true);
            check(ask, "test9(dcut=0): guesses.begin stays true across 40 rounds (no AR bucket poisoning)");
            if (ask) ++ask_true_cnt;

            int32_t d[16] = {};
            float dp[16] = {};
            int dcut_sent = 0;
            bool did_draft = false;
            const int n_d = p::consume_solo_tree16_presubmit_draft(
                eng, guesses, 7, kAskMs, /*use_dcut=*/false, /*df2_conf_cut=*/0.0f, d, dp, dcut_sent, did_draft);
            check(did_draft && n_d >= 1, "test9(dcut=0): did_draft=true and n_d >= 1");
            check(dcut_sent == 0, "test9(dcut=0): dcut_sent untouched");
            check(std::fabs(guesses.round_ask_ms() - kAskMs) < 1e-6, "test9(dcut=0): round_ask_ms == ask_ms");
            check(guesses.has_ask_ms(), "test9(dcut=0): has_ask_ms() == true");
            for (int i = 0; i < n_d; ++i) {
                check(d[i] == eng.toks[i] && dp[i] == eng.probs[i], "test9(dcut=0): drafted tokens/probs copied");
            }
            const double seen_ms = guesses.end(8, 3, 13.0, /*recorded=*/false, /*fused=*/false, /*warmup=*/false);
            policy.observe(false, 8, 2, 0, seen_ms);
            if (r < 24) {
                check(guesses.gate.seen[0] == 0, "test9(dcut=0): AR bucket seen[0] stays 0 before auto-seed");
                check(guesses.gate.seen[1] == r + 1, "test9(dcut=0): speculated bucket seen[1] increments every round");
            }
        }
        check(ask_true_cnt == 40, "test9(dcut=0): all 40 rounds keep speculation active");
        check(guesses.gate.pays, "test9(dcut=0): gate.pays remains true");
        check(guesses.gate.seen[1] == 40, "test9(dcut=0): gate.seen[1] == 40");
        // Verify AR baseline was auto-seeded from one_ (~11 ms/tok) rather than poisoned by 3-tok/13ms rounds.
        check(guesses.gate.seen[0] == 2 && guesses.gate.tokens[0] == 2.0 && guesses.gate.ms[0] >= 20.0,
              "test9(dcut=0): gate AR baseline cleanly auto-seeded from one_");
    }

    // (9b) use_dcut == false with df2_conf_cut truncation: takes(2) accepts, then chain < 0.75 caps n_d == 2
    //      while still recording ask_ms and has_ask_ms().
    {
        FakeDraftEngine eng{};
        eng.probs[0] = 0.95f;  // chain = 0.950 >= 0.75 -> kept
        eng.probs[1] = 0.90f;  // chain = 0.855 >= 0.75 -> kept
        eng.probs[2] = 0.85f;  // takes(2) true, chain = 0.72675 < 0.75 -> stops before ++n_d
        eng.probs[3] = 0.95f;
        p::Guesses guesses;
        strata::spec::DraftPolicy policy(8);
        policy.set_all_cached(true);
        const double seed_ms[8] = {11.0, 11.4, 11.7, 12.0, 12.3, 12.6, 12.8, 13.0};
        policy.seed_costs(seed_ms, 8, 8.0, 0);

        check(guesses.begin(true, policy, true), "test9(conf_cut): begin == true");
        int32_t d[16] = {};
        float dp[16] = {};
        int dcut_sent = 0;
        bool did_draft = false;
        const int n_d = p::consume_solo_tree16_presubmit_draft(
            eng, guesses, 7, 1.25, /*use_dcut=*/false, /*df2_conf_cut=*/0.75f, d, dp, dcut_sent, did_draft);
        check(did_draft && n_d == 2, "test9(conf_cut): did_draft=true and df2_conf_cut caps n_d == 2");
        check(std::fabs(guesses.round_ask_ms() - 1.25) < 1e-6, "test9(conf_cut): round_ask_ms == 1.25");
        check(guesses.has_ask_ms(), "test9(conf_cut): has_ask_ms() == true");
    }

    // (9c) use_dcut == true over 40 rounds: choose_block runs, sets dcut_sent == n_d and round_ask_ms == ask_ms.
    {
        FakeDraftEngine eng{};
        p::Guesses guesses;
        strata::spec::DraftPolicy policy(8);
        policy.set_all_cached(true);
        const double seed_ms[8] = {11.0, 11.4, 11.7, 12.0, 12.3, 12.6, 12.8, 13.0};
        policy.seed_costs(seed_ms, 8, 8.0, 0);

        constexpr double kAskMs = 1.40;
        for (int r = 0; r < 40; ++r) {
            check(guesses.begin(true, policy, true), "test9(dcut=1): begin == true across 40 rounds");
            int32_t d[16] = {};
            float dp[16] = {};
            int dcut_sent = -1;
            bool did_draft = false;
            const int n_d = p::consume_solo_tree16_presubmit_draft(
                eng, guesses, 7, kAskMs, /*use_dcut=*/true, /*df2_conf_cut=*/0.0f, d, dp, dcut_sent, did_draft);
            check(did_draft && n_d >= 1 && dcut_sent == n_d, "test9(dcut=1): choose_block sets did_draft & dcut_sent");
            check(std::fabs(guesses.round_ask_ms() - kAskMs) < 1e-6, "test9(dcut=1): round_ask_ms == ask_ms");
            check(guesses.has_ask_ms(), "test9(dcut=1): has_ask_ms() == true");
            const double seen_ms = guesses.end(1 + n_d, 3, 13.0, false, false, false);
            policy.observe(false, 1 + n_d, 2, 0, seen_ms);
        }
        check(guesses.gate.pays && guesses.gate.seen[1] == 40, "test9(dcut=1): gate.pays & seen[1] == 40");
    }
    std::printf("Test 9 (consume_solo_tree16_presubmit_draft Guesses::Gate accounting): completed\n");
}

// ---------------------------------------------------------------------------
// Helpers for T2 Stage Kernel L1 Parity Tests
// ---------------------------------------------------------------------------
inline uint16_t f32_to_f16_positive(float x) noexcept {
    if (!(x > 0.0f) || !std::isfinite(x)) return 0u;
    uint32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    const int exp = int((bits >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) return 0u;
    if (exp >= 31) return 0x7BFFu;
    const uint32_t half_mant = (mant + 0x1000u) >> 13;
    if (half_mant >= 1024u) {
        return (exp + 1 >= 31) ? 0x7BFFu : static_cast<uint16_t>((exp + 1) << 10);
    }
    return static_cast<uint16_t>((exp << 10) | half_mant);
}

inline void pack_q4_0_row(const float* src, int rank, uint8_t* dst) noexcept {
    const int n_blks = rank >> 5;
    for (int b = 0; b < n_blks; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
        const float d = amax / 7.0f;
        const uint16_t d16 = f32_to_f16_positive(d);
        uint8_t* blk = dst + b * 18;
        blk[0] = static_cast<uint8_t>(d16 & 0xFFu);
        blk[1] = static_cast<uint8_t>((d16 >> 8) & 0xFFu);
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int q0 = std::clamp(int(std::lround(x[j] * id)) + 8, 0, 15);
            const int q1 = std::clamp(int(std::lround(x[16 + j] * id)) + 8, 0, 15);
            blk[2 + j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

inline uint64_t ref_philox_u53(uint64_t seed, uint64_t counter, uint32_t step) noexcept {
    uint32_t c0 = static_cast<uint32_t>(counter & 0xFFFFFFFFULL);
    uint32_t c1 = static_cast<uint32_t>(counter >> 32);
    uint32_t c2 = 0x54523136u;
    uint32_t c3 = step;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(c0) * 0xD2511F53ULL;
        const uint64_t p1 = static_cast<uint64_t>(c2) * 0xCD9E8D57ULL;
        c0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0;
        c1 = static_cast<uint32_t>(p1);
        c2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1;
        c3 = static_cast<uint32_t>(p0);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return ((static_cast<uint64_t>(c0) << 32) | static_cast<uint64_t>(c1)) >> 11;
}

inline void cpu_prepare_ple_row(int ple_ngram, int32_t ple_eos, const int32_t ple_hist_tail[16],
                                const p::PolyTreeSpec16& ts, const int32_t* toks, int b, int32_t* out_row) noexcept {
    out_row[0] = toks[b];
    const int dep = int(ts.depth[b]);
    bool cut = false;
    for (int s = 1; s < ple_ngram; ++s) {
        int32_t pt = -1;
        if (!cut) {
            if (s <= dep) {
                pt = toks[int(ts.anc[b][dep - s])];
            } else {
                const int hk = s - dep - 1;
                pt = (hk >= 0 && hk < 16) ? ple_hist_tail[hk] : -1;
            }
        }
        cut = cut || pt < 0 || pt == ple_eos;
        out_row[s] = cut ? ple_eos : pt;
    }
}

void verify_tree16_spec_invariants(const p::PolyTreeSpec16& got, int t_expected, const char* ctx) {
    check(int(got.n) == t_expected, ctx);
    check(got.parent[0] == -1 && got.depth[0] == 0, ctx);
    for (int b = 1; b < t_expected; ++b) {
        check(got.parent[b] >= 0 && got.parent[b] < b, ctx);
    }
    p::PolyTreeSpec16 ref{};
    int old_to_new[16] = {};
    p::rebuild_poly_tree16_dfs(got.parent, t_expected, &ref, old_to_new);
    for (int b = 0; b < t_expected; ++b) {
        check(old_to_new[b] == b, ctx);
    }
    check(std::memcmp(&got, &ref, sizeof(p::PolyTreeSpec16)) == 0, ctx);
}

// ---------------------------------------------------------------------------
// Test 10 (P2-3): #1817 x #1829 DFlash2 Head Slice Tier Lifecycle Under Pre-Submit
// ---------------------------------------------------------------------------
void test_df2_head_slice_presubmit_lifecycle() {
    constexpr int32_t kEnTok = 1234;          // [0, 95744): EN/Code
    constexpr int32_t kThinkTok = 248068;     // [247776, 248320): tail control token (<think>)
    constexpr int32_t kHanTok = 100000;       // [95744, 148479]: Han band
    constexpr int32_t kMultiTok = 180000;     // [148480, 247775]: Multi-band

    p::DFlash2Drafter df2;
    // 1. Initial tier == kTierEnCode (0).
    check(df2.slot_slice_tier_for_test(0) == 0u, "P2-3: initial slot 0 slice tier == kTierEnCode (0)");

    // 2. EN/Code + tail control tokens stay Tier 0; peek reports no escalation and does not mutate.
    check(!df2.peek_anchor_escalates_slice_tier(0, kEnTok), "P2-3: peek EN stays Tier 0");
    check(!df2.peek_anchor_escalates_slice_tier(0, kThinkTok), "P2-3: peek tail control stays Tier 0");
    df2.observe_anchor_token(0, kEnTok);
    df2.observe_anchor_token(0, kThinkTok);
    check(df2.slot_slice_tier_for_test(0) == 0u, "P2-3: observe EN/control keeps Tier 0");

    // 3. Han token: side-effect-free peek returns true without mutating tier; observe monotonically
    //    escalates to Tier 1 and subsequent EN / <think> tokens never downgrade.
    check(df2.peek_anchor_escalates_slice_tier(0, kHanTok), "P2-3: peek Han predicts Tier 0->1 escalation");
    check(df2.peek_anchor_escalates_slice_tier(0, kHanTok), "P2-3: repeated peek Han still true");
    check(df2.slot_slice_tier_for_test(0) == 0u, "P2-3: peek Han had zero side effect on tier");
    df2.observe_anchor_token(0, kHanTok);
    check(df2.slot_slice_tier_for_test(0) == 1u, "P2-3: observe Han escalates to Tier 1");
    for (int i = 0; i < 40; ++i) {
        df2.observe_anchor_token(0, (i & 1) ? kThinkTok : kEnTok);
    }
    check(df2.slot_slice_tier_for_test(0) == 1u, "P2-3: subsequent EN/<think> never downgrade Tier 1");

    // 4. Multi-band token: 1st does not escalate to Tier 2; repeated peek does not mutate mask/tier;
    //    2nd within 32-step sliding window escalates immediately to Tier 2.
    check(!df2.peek_anchor_escalates_slice_tier(0, kMultiTok), "P2-3: peek 1st multi-band does not escalate");
    check(!df2.peek_anchor_escalates_slice_tier(0, kMultiTok), "P2-3: repeated peek 1st multi-band does not mutate mask");
    df2.observe_anchor_token(0, kMultiTok);
    check(df2.slot_slice_tier_for_test(0) == 1u, "P2-3: 1st multi-band keeps Tier 1");
    check(df2.peek_anchor_escalates_slice_tier(0, kMultiTok), "P2-3: peek 2nd multi-band predicts Tier 1->2 escalation");
    check(df2.peek_anchor_escalates_slice_tier(0, kMultiTok), "P2-3: repeated peek 2nd multi-band still true");
    check(df2.slot_slice_tier_for_test(0) == 1u, "P2-3: peek 2nd multi-band had zero side effect on tier");
    for (int i = 0; i < 5; ++i) df2.observe_anchor_token(0, kEnTok);
    check(df2.peek_anchor_escalates_slice_tier(0, kMultiTok), "P2-3: 2nd multi-band still escalates within 32-step window");
    df2.observe_anchor_token(0, kMultiTok);
    check(df2.slot_slice_tier_for_test(0) == 2u, "P2-3: 2nd multi-band within 32-step window escalates to Tier 2");

    // 5. Simulated pre-submit discard (P2-1): discard does NOT observe anchor prematurely, so fallback
    //    regular draft observing a single multi-band anchor ONCE cannot falsely escalate to Tier 2.
    df2.reset_slice_tier(0);
    check(df2.slot_slice_tier_for_test(0) == 0u, "P2-3: reset_slice_tier(0) returns to Tier 0");
    df2.observe_anchor_token(0, kHanTok);
    check(df2.slot_slice_tier_for_test(0) == 1u, "P2-3: post-reset Han escalates to Tier 1");
    df2.discard_solo_presubmit();
    df2.observe_anchor_token(0, kMultiTok);  // observed strictly once on fallback draft()
    check(df2.slot_slice_tier_for_test(0) == 1u, "P2-3: single multi-band after discard stays Tier 1 (no double-count)");

    // 6. Clean reset_slice_tier(0) clears both tier and multi_win_mask.
    df2.reset_slice_tier(0);
    check(df2.slot_slice_tier_for_test(0) == 0u, "P2-3: final reset_slice_tier(0) -> Tier 0");
    check(!df2.peek_anchor_escalates_slice_tier(0, kMultiTok), "P2-3: reset cleared multi_win_mask (peek false)");
    df2.observe_anchor_token(0, kMultiTok);
    check(df2.slot_slice_tier_for_test(0) == 0u, "P2-3: single multi-band post-reset stays Tier 0");
    std::printf("Test 10 (P2-3 DFlash2 head slice tier pre-submit lifecycle): completed\n");
}

// ---------------------------------------------------------------------------
// Test 11: Kernel 7 (poly_a10_solo_t16_stage_next_greedy) Parity + Fail-Closed
// ---------------------------------------------------------------------------
void test_stage_next_greedy_parity(g::Stream stream) {
    constexpr int kVocab = 250000;
    constexpr int32_t kPleEos = 248044;
    constexpr int kMetaHalf = 8;
    constexpr int kMetaTotal = 32;

    Buffer d_sreq(sizeof(p::SoloTree16StageReq));
    Buffer d_df2_tree(sizeof(p::PolyTreeSpec16));
    Buffer d_df2_tok(16u * sizeof(int32_t));
    Buffer d_df2_prob(16u * sizeof(float));
    Buffer d_q4_tree(sizeof(p::PolyTreeSpec16));
    Buffer d_q4_tok(16u * sizeof(int32_t));
    Buffer d_q4_at(32u * sizeof(long long));
    Buffer d_q4_ple(16u * 16u * sizeof(int32_t));
    Buffer d_next_req(sizeof(p::SoloTree16VerifyReq));
    Buffer d_sout(sizeof(p::SoloTree16StageOut));
    Buffer d_picks(16u * sizeof(p::Likeliest));
    Buffer d_ver_out(sizeof(p::SoloTree16GpuVerOut));
    Buffer d_meta(kMetaTotal * sizeof(int32_t));

    auto init_verify_req = [&](int64_t pos0, int t) {
        p::SoloTree16VerifyReq vr{};
        vr.pos0 = pos0;
        vr.t = t;
        vr.mode = 0;
        vr.n_vocab = kVocab;
        vr.max_emit = kMetaHalf;
        vr.epoch = 9;
        vr.mask_tok = 248077;
        vr.meta_half = kMetaHalf;
        vr.meta_blk_off = kMetaHalf;
        vr.meta_anc_off = 2 * kMetaHalf;
        vr.meta_tok_off = 2 * kMetaHalf + 8;
        vr.meta_total_ints = kMetaTotal;
        return vr;
    };

    // Valid cases: (a) t=8, ple_ngram=4, pos0=2 (<3 boundary), (b) t=12, ple_ngram=4, pos0=100 + ple_eos in tree & hist,
    //              (c) t=8, ple_ngram=0 (null q4_ple_ctx).
    struct CaseCfg {
        int t;
        int64_t pos0;
        int64_t turn0;
        int ple_ngram;
        bool inject_eos;
    };
    const CaseCfg cases[3] = {
        {8, 2, 2, 4, false},
        {12, 100, 104, 4, true},
        {8, 40, 40, 0, false},
    };
    for (int ci = 0; ci < 3; ++ci) {
        const CaseCfg& c = cases[ci];
        std::vector<int8_t> raw_par(size_t(c.t), -1);
        for (int b = 1; b < c.t; ++b) raw_par[size_t(b)] = int8_t((b - 1) / 2);
        p::PolyTreeSpec16 ts{};
        p::rebuild_poly_tree16_dfs(raw_par.data(), c.t, &ts);
        check(!ts.is_linear && int(ts.n) == c.t, "greedy stage setup: branching tree");

        int32_t out_tok[16] = {};
        float out_prob[16] = {};
        for (int i = 0; i < c.t - 1; ++i) {
            out_tok[i] = 1000 + ci * 100 + i;
            out_prob[i] = 0.90f - 0.04f * float(i);
        }
        if (c.inject_eos) out_tok[0] = kPleEos;  // tree node 1 == ple_eos -> truncates all descendants

        p::SoloTree16StageReq sreq{};
        sreq.pos0 = c.pos0;
        sreq.turn0 = c.turn0;
        sreq.anchor = 777 + ci;
        sreq.t_expected = c.t;
        sreq.n_vocab = kVocab;
        sreq.ple_ngram = c.ple_ngram;
        sreq.ple_eos = kPleEos;
        for (int k = 0; k < 16; ++k) {
            if (c.pos0 - 1 - k < 0) sreq.ple_hist_tail[k] = -1;
            else if (c.inject_eos && k == 1) sreq.ple_hist_tail[k] = kPleEos;
            else sreq.ple_hist_tail[k] = 5000 + k;
        }

        const auto nreq_init = init_verify_req(c.pos0, c.t);
        d_sreq.put(&sreq, sizeof(sreq));
        d_df2_tree.put(&ts, sizeof(ts));
        d_df2_tok.put(out_tok, sizeof(out_tok));
        d_df2_prob.put(out_prob, sizeof(out_prob));
        d_next_req.put(&nreq_init, sizeof(nreq_init));

        p::poly_a10_solo_t16_stage_next_greedy(
            d_sreq.as<p::SoloTree16StageReq>(), d_df2_tree.ptr, d_df2_tok.as<int32_t>(), d_df2_prob.as<float>(),
            d_q4_tree.as<p::PolyTreeSpec16>(), d_q4_tok.as<int32_t>(), d_q4_at.as<long long>(),
            c.ple_ngram > 0 ? d_q4_ple.as<int32_t>() : nullptr,
            d_next_req.as<p::SoloTree16VerifyReq>(), d_sout.as<p::SoloTree16StageOut>(),
            c.t, c.ple_ngram, stream);
        ck(g::stream_synchronize(stream));

        const auto got_tree = d_q4_tree.read<p::PolyTreeSpec16>(1)[0];
        const auto got_toks = d_q4_tok.read<int32_t>(size_t(c.t));
        const auto got_at = d_q4_at.read<long long>(size_t(2 * c.t));
        const auto got_nreq = d_next_req.read<p::SoloTree16VerifyReq>(1)[0];
        const auto got_sout = d_sout.read<p::SoloTree16StageOut>(1)[0];

        check(got_sout.valid == 1 && got_sout.t_built == c.t, "greedy stage valid: stage_out");
        check(got_nreq.t == c.t, "greedy stage valid: next_req->t");
        check(std::memcmp(&got_tree, &ts, sizeof(ts)) == 0, "greedy stage valid: q4_tree16 bit-exact");
        check(got_toks[0] == sreq.anchor && got_nreq.win_tok[0] == sreq.anchor && got_sout.probs[0] == 1.0f,
              "greedy stage valid: root token/prob");
        for (int b = 0; b < c.t; ++b) {
            const int32_t exp_tok = (b == 0) ? sreq.anchor : out_tok[b - 1];
            const float exp_prob = (b == 0) ? 1.0f : out_prob[b - 1];
            check(got_toks[size_t(b)] == exp_tok && got_nreq.win_tok[b] == exp_tok, "greedy stage valid: tok");
            check(got_nreq.parent[b] == ts.parent[b], "greedy stage valid: parent");
            check(got_sout.probs[b] == exp_prob, "greedy stage valid: prob");
            check(got_at[size_t(2 * b)] == c.pos0 + b, "greedy stage valid: at pos");
            check(got_at[size_t(2 * b + 1)] == c.turn0 + static_cast<long long>(ts.depth[b]),
                  "greedy stage valid: at turn");
        }
        if (c.ple_ngram > 0) {
            const auto got_ple = d_q4_ple.read<int32_t>(size_t(c.t * c.ple_ngram));
            for (int b = 0; b < c.t; ++b) {
                int32_t ref_row[16] = {};
                cpu_prepare_ple_row(c.ple_ngram, kPleEos, sreq.ple_hist_tail, ts, got_toks.data(), b, ref_row);
                for (int s = 0; s < c.ple_ngram; ++s) {
                    check(got_ple[size_t(b * c.ple_ngram + s)] == ref_row[s], "greedy stage valid: ple_ctx bit-exact");
                }
            }
        }
    }

    // Valid linear Tree16 case (is_linear == 1u): must pass through with stage_out->valid == 1,
    // next_req->t == 8, q4_tree16->is_linear == 1u, and bit-exact verify_and_stage parity.
    {
        constexpr int kT = 8;
        std::vector<int8_t> lin_par(kT, -1);
        for (int b = 1; b < kT; ++b) lin_par[size_t(b)] = int8_t(b - 1);
        p::PolyTreeSpec16 ts{};
        p::rebuild_poly_tree16_dfs(lin_par.data(), kT, &ts);
        check(ts.is_linear == 1u && int(ts.n) == kT, "greedy stage linear setup: is_linear == 1");

        int32_t out_tok[16] = {201, 202, 203, 204, 205, 206, 207};
        float out_prob[16] = {0.95f, 0.91f, 0.87f, 0.82f, 0.77f, 0.72f, 0.68f};

        p::SoloTree16StageReq sreq{};
        sreq.pos0 = 60;
        sreq.turn0 = 62;
        sreq.anchor = 200;
        sreq.t_expected = kT;
        sreq.n_vocab = kVocab;
        sreq.ple_ngram = 4;
        sreq.ple_eos = kPleEos;
        for (int k = 0; k < 16; ++k) sreq.ple_hist_tail[k] = 400 + k;

        const auto nreq_init = init_verify_req(60, kT);
        std::vector<p::Likeliest> picks(kT);
        // Accept 3 draft tokens (201, 202, 203), reject at row 3 with next_token 999.
        picks[0] = {201, 0.9f};
        picks[1] = {202, 0.9f};
        picks[2] = {203, 0.9f};
        picks[3] = {999, 0.9f};
        for (int i = 4; i < kT; ++i) picks[size_t(i)] = {888, 0.9f};

        d_sreq.put(&sreq, sizeof(sreq));
        d_df2_tree.put(&ts, sizeof(ts));
        d_df2_tok.put(out_tok, sizeof(out_tok));
        d_df2_prob.put(out_prob, sizeof(out_prob));
        d_next_req.put(&nreq_init, sizeof(nreq_init));
        d_picks.put(picks.data(), picks.size() * sizeof(p::Likeliest));

        p::poly_a10_solo_t16_stage_next_greedy(
            d_sreq.as<p::SoloTree16StageReq>(), d_df2_tree.ptr, d_df2_tok.as<int32_t>(), d_df2_prob.as<float>(),
            d_q4_tree.as<p::PolyTreeSpec16>(), d_q4_tok.as<int32_t>(), d_q4_at.as<long long>(),
            d_q4_ple.as<int32_t>(), d_next_req.as<p::SoloTree16VerifyReq>(), d_sout.as<p::SoloTree16StageOut>(),
            kT, 4, stream);
        p::poly_a10_solo_tree16_verify_and_stage(
            d_next_req.as<p::SoloTree16VerifyReq>(), d_picks.as<p::Likeliest>(), nullptr,
            d_ver_out.as<p::SoloTree16GpuVerOut>(), d_meta.as<int32_t>(), kMetaTotal, kT, stream);
        ck(g::stream_synchronize(stream));

        const auto got_tree = d_q4_tree.read<p::PolyTreeSpec16>(1)[0];
        const auto got_toks = d_q4_tok.read<int32_t>(kT);
        const auto got_at = d_q4_at.read<long long>(2 * kT);
        const auto got_ple = d_q4_ple.read<int32_t>(kT * 4);
        const auto got_nreq = d_next_req.read<p::SoloTree16VerifyReq>(1)[0];
        const auto got_sout = d_sout.read<p::SoloTree16StageOut>(1)[0];
        const auto got_vout = d_ver_out.read<p::SoloTree16GpuVerOut>(1)[0];
        const auto got_meta = d_meta.read<int32_t>(kMetaTotal);

        check(got_sout.valid == 1 && got_sout.t_built == kT && got_nreq.t == kT,
              "greedy stage linear: valid=1 & next_req->t == t");
        check(got_tree.is_linear == 1u && std::memcmp(&got_tree, &ts, sizeof(ts)) == 0,
              "greedy stage linear: q4_tree16 bit-exact with is_linear==1");
        for (int b = 0; b < kT; ++b) {
            check(got_at[size_t(2 * b)] == 60 + b && got_at[size_t(2 * b + 1)] == 62 + b,
                  "greedy stage linear: at[] exact");
            int32_t ref_row[16] = {};
            cpu_prepare_ple_row(4, kPleEos, sreq.ple_hist_tail, ts, got_toks.data(), b, ref_row);
            for (int s = 0; s < 4; ++s) {
                check(got_ple[size_t(b * 4 + s)] == ref_row[s], "greedy stage linear: ple_ctx bit-exact");
            }
        }
        const auto cpu = p::run_solo_greedy_tree16_verify(
            ts.parent, got_nreq.win_tok, kT, /*emit_on_reject=*/false,
            [&](int row, bool&) { return picks[size_t(row)].token; },
            [](int32_t) { return true; }, [](int32_t) {});
        check((got_vout.plan.flags & 1u) != 0u && got_vout.plan.kept_n == cpu.kept_n &&
                  got_vout.right == cpu.right && got_vout.next_token == cpu.next_token,
              "greedy stage linear->verify: bit-exact parity with CPU");
        for (int i = 0; i < cpu.kept_n; ++i) {
            check(got_vout.cpath_idx[i] == cpu.cpath.idx[i] && got_vout.acc_toks[i] == cpu.acc_toks[i],
                  "greedy stage linear->verify: cpath/acc_toks bit-exact");
        }
        verify_meta_layout(got_meta, got_nreq, true, got_vout.plan.kept_n, got_vout.next_token,
                           "greedy stage linear->verify: d_meta exact");
    }

    // Degenerate cases: (0) n != t_expected, (1) invalid parent (>= b), (2) OOB token, (3) invalid is_linear == 2.
    for (int dc = 0; dc < 4; ++dc) {
        constexpr int kT = 8;
        std::vector<int8_t> raw_par(kT, -1);
        for (int b = 1; b < kT; ++b) raw_par[size_t(b)] = int8_t((b - 1) / 2);
        p::PolyTreeSpec16 ts{};
        p::rebuild_poly_tree16_dfs(raw_par.data(), (dc == 0) ? 6 : kT, &ts);
        if (dc == 1) ts.parent[3] = 5;
        if (dc == 3) ts.is_linear = 2u;

        int32_t out_tok[16] = {10, 20, 30, 40, 50, 60, 70};
        if (dc == 2) out_tok[2] = kVocab;
        float out_prob[16] = {0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f};

        p::SoloTree16StageReq sreq{};
        sreq.pos0 = 24;
        sreq.turn0 = 24;
        sreq.anchor = 42;
        sreq.t_expected = kT;
        sreq.n_vocab = kVocab;
        sreq.ple_ngram = 4;
        sreq.ple_eos = kPleEos;
        for (int k = 0; k < 16; ++k) sreq.ple_hist_tail[k] = 300 + k;

        const auto nreq_init = init_verify_req(24, kT);
        std::vector<p::Likeliest> picks(kT, {42, 0.9f});
        d_sreq.put(&sreq, sizeof(sreq));
        d_df2_tree.put(&ts, sizeof(ts));
        d_df2_tok.put(out_tok, sizeof(out_tok));
        d_df2_prob.put(out_prob, sizeof(out_prob));
        d_next_req.put(&nreq_init, sizeof(nreq_init));
        d_picks.put(picks.data(), picks.size() * sizeof(p::Likeliest));

        p::poly_a10_solo_t16_stage_next_greedy(
            d_sreq.as<p::SoloTree16StageReq>(), d_df2_tree.ptr, d_df2_tok.as<int32_t>(), d_df2_prob.as<float>(),
            d_q4_tree.as<p::PolyTreeSpec16>(), d_q4_tok.as<int32_t>(), d_q4_at.as<long long>(),
            d_q4_ple.as<int32_t>(), d_next_req.as<p::SoloTree16VerifyReq>(), d_sout.as<p::SoloTree16StageOut>(),
            kT, 4, stream);
        p::poly_a10_solo_tree16_verify_and_stage(
            d_next_req.as<p::SoloTree16VerifyReq>(), d_picks.as<p::Likeliest>(), nullptr,
            d_ver_out.as<p::SoloTree16GpuVerOut>(), d_meta.as<int32_t>(), kMetaTotal, kT, stream);
        ck(g::stream_synchronize(stream));

        const auto got_tree = d_q4_tree.read<p::PolyTreeSpec16>(1)[0];
        const auto got_toks = d_q4_tok.read<int32_t>(kT);
        const auto got_at = d_q4_at.read<long long>(2 * kT);
        const auto got_nreq = d_next_req.read<p::SoloTree16VerifyReq>(1)[0];
        const auto got_sout = d_sout.read<p::SoloTree16StageOut>(1)[0];
        const auto got_vout = d_ver_out.read<p::SoloTree16GpuVerOut>(1)[0];
        const auto got_meta = d_meta.read<int32_t>(kMetaTotal);

        check(got_sout.valid == 0 && got_sout.t_built == 0 && got_nreq.t == 0,
              "greedy stage degen: fail-closed valid=0 & next_req->t=0");
        verify_tree16_spec_invariants(got_tree, kT, "greedy stage degen: safe linear tree invariants");
        check(got_tree.is_linear == 1, "greedy stage degen: safe dummy is linear");
        for (int b = 0; b < kT; ++b) {
            check(got_toks[size_t(b)] == 42, "greedy stage degen: safe tok_ids == anchor");
            check(got_at[size_t(2 * b)] == 24 + b && got_at[size_t(2 * b + 1)] == 24 + b,
                  "greedy stage degen: safe at[]");
        }
        check(got_vout.plan.kept_n == 0 && got_vout.plan.flags == 0u && got_vout.fallback_reason == 8,
              "greedy stage degen: chained verify_and_stage fails closed (reason 8, kept_n=0)");
        for (int i = 0; i < kMetaHalf; ++i) check(got_meta[size_t(i)] == -1, "greedy stage degen: d_meta[-1]");
    }
    std::printf("Test 11 (Kernel 7 greedy stage parity + fail-closed): completed\n");
}

// ---------------------------------------------------------------------------
// Test 12: Kernel 8 (poly_a10_solo_t16_stage_next_residual_{bf16,q4}) Parity,
//          Chronological Sibling Order, Verify Chaining, Fail-Closed, &
//          16-Step Dual-Queue Ping-Pong (MTL4 + M3)
// ---------------------------------------------------------------------------
void test_stage_next_residual_parity(g::Stream stream) {
    constexpr int kVocab = 512;
    constexpr int kRank = 256;
    constexpr int kNDraft = 7;
    constexpr int32_t kPleEos = 500;
    constexpr int kMetaHalf = 8;
    constexpr int kMetaTotal = 32;

    std::mt19937_64 gen(0x57A6E816ULL);
    std::uniform_real_distribution<float> u_small(-0.18f, 0.18f);

    // Synthetic BF16 and Q4_0 pred/succ codebooks for kVocab x kRank.
    std::vector<uint16_t> pred_bf16(size_t(kVocab) * kRank);
    std::vector<uint16_t> succ_bf16(size_t(kVocab) * kRank);
    std::vector<uint8_t> pred_q4(size_t(kVocab) * size_t(kRank >> 5) * 18u);
    std::vector<uint8_t> succ_q4(size_t(kVocab) * size_t(kRank >> 5) * 18u);
    std::vector<float> tmp_row(kRank);
    for (int v = 0; v < kVocab; ++v) {
        for (int k = 0; k < kRank; ++k) tmp_row[size_t(k)] = u_small(gen);
        for (int k = 0; k < kRank; ++k) pred_bf16[size_t(v) * kRank + size_t(k)] = f32_to_bf16(tmp_row[size_t(k)]);
        pack_q4_0_row(tmp_row.data(), kRank, pred_q4.data() + size_t(v) * size_t(kRank >> 5) * 18u);

        for (int k = 0; k < kRank; ++k) tmp_row[size_t(k)] = u_small(gen);
        for (int k = 0; k < kRank; ++k) succ_bf16[size_t(v) * kRank + size_t(k)] = f32_to_bf16(tmp_row[size_t(k)]);
        pack_q4_0_row(tmp_row.data(), kRank, succ_q4.data() + size_t(v) * size_t(kRank >> 5) * 18u);
    }

    Buffer d_pred_bf16(pred_bf16.size() * sizeof(uint16_t));
    d_pred_bf16.put(pred_bf16.data(), pred_bf16.size() * sizeof(uint16_t));
    Buffer d_succ_bf16(succ_bf16.size() * sizeof(uint16_t));
    d_succ_bf16.put(succ_bf16.data(), succ_bf16.size() * sizeof(uint16_t));
    Buffer d_pred_q4(pred_q4.size());
    d_pred_q4.put(pred_q4.data(), pred_q4.size());
    Buffer d_succ_q4(succ_q4.size());
    d_succ_q4.put(succ_q4.data(), succ_q4.size());

    std::vector<float> h_hsel(size_t(kNDraft) * kRank);
    std::vector<float> h_topval(size_t(kNDraft) * 16u);
    std::vector<int32_t> h_toptok(size_t(kNDraft) * 16u);
    for (size_t i = 0; i < h_hsel.size(); ++i) h_hsel[i] = u_small(gen);
    for (int r = 0; r < kNDraft; ++r) {
        for (int j = 0; j < 16; ++j) {
            h_toptok[size_t(r * 16 + j)] = 16 + r * 32 + j;
            h_topval[size_t(r * 16 + j)] = 2.8f - 0.22f * float(j);
        }
    }
    Buffer d_hsel(h_hsel);
    Buffer d_topval(h_topval);
    Buffer d_toptok(h_toptok.size() * sizeof(int32_t));
    d_toptok.put(h_toptok.data(), h_toptok.size() * sizeof(int32_t));

    Buffer d_sreq(sizeof(p::SoloTree16StageReq));
    Buffer d_q4_tree(sizeof(p::PolyTreeSpec16));
    Buffer d_q4_tok(16u * sizeof(int32_t));
    Buffer d_q4_at(32u * sizeof(long long));
    Buffer d_q4_ple(16u * 16u * sizeof(int32_t));
    Buffer d_next_req(sizeof(p::SoloTree16VerifyReq));
    Buffer d_sout(sizeof(p::SoloTree16StageOut));
    Buffer d_topk(16u * sizeof(p::TopKRow));
    Buffer d_vout(sizeof(p::SoloTree16GpuVerOut));
    Buffer d_meta(kMetaTotal * sizeof(int32_t));

    p::Sampler sampler;
    const std::vector<int32_t> empty_hist;
    const int t_list[3] = {8, 12, 16};
    const float temp_list[2] = {0.6f, 1.0f};
    const float cap_list[2] = {0.0f, 30.0f};

    int chained_certified = 0;
    int total_cfg = 0;

    for (int q4_mode = 0; q4_mode < 2; ++q4_mode) {
        const bool cb_q4 = (q4_mode == 1);
        for (int ti = 0; ti < 3; ++ti) {
            const int t_exp = t_list[ti];
            for (int dti = 0; dti < 2; ++dti) {
                ++total_cfg;
                const float draw_temp = temp_list[dti];
                const float softcap = cap_list[(ti + dti) & 1];
                const int ple_ng = (ti == 2) ? 0 : 4;
                const int64_t pos0 = (ti == 0) ? 2 : 64 + total_cfg;
                const int64_t turn0 = pos0 + 3;

                p::SoloTree16StageReq sreq{};
                sreq.pos0 = pos0;
                sreq.turn0 = turn0;
                sreq.seed = 0x12345678ULL + uint64_t(total_cfg) * 997ULL;
                sreq.counter = uint64_t(pos0 << 4) + uint64_t(total_cfg << 3);
                sreq.anchor = 5 + total_cfg;
                sreq.t_expected = t_exp;
                sreq.n_vocab = kVocab;
                sreq.df2_rank = kRank;
                sreq.df2_ndraft = kNDraft;
                sreq.max_width = 4;
                sreq.ple_ngram = ple_ng;
                sreq.ple_eos = kPleEos;
                sreq.depth_decay = 0.96f;
                sreq.draw_temp = draw_temp;
                sreq.df2_out_mult = 1.0f;
                sreq.df2_softcap = softcap;
                for (int k = 0; k < 16; ++k) {
                    sreq.ple_hist_tail[k] = (pos0 - 1 - k < 0) ? -1 : ((k == 2) ? kPleEos : (200 + k));
                }

                p::SoloTree16VerifyReq vreq{};
                vreq.pos0 = pos0;
                vreq.t = t_exp;
                vreq.mode = 1;
                vreq.n_vocab = kVocab;
                vreq.top_k = 20;
                vreq.temperature = 0.6f;
                vreq.top_p = 0.95f;
                vreq.min_p = 0.02f;
                vreq.max_emit = kMetaHalf;
                vreq.epoch = 11;
                vreq.mask_tok = 505;
                vreq.meta_half = kMetaHalf;
                vreq.meta_blk_off = kMetaHalf;
                vreq.meta_anc_off = 2 * kMetaHalf;
                vreq.meta_tok_off = 2 * kMetaHalf + 8;
                vreq.meta_total_ints = kMetaTotal;
                vreq.n_stops = 1;
                vreq.stop_toks[0] = 511;
                std::mt19937_64 rng_cpu(0xCAFE0000ULL + uint64_t(total_cfg) * 7919ULL);
                std::mt19937_64 rng_gpu = rng_cpu;
                fill_uniforms(vreq, rng_gpu);

                d_sreq.put(&sreq, sizeof(sreq));
                d_next_req.put(&vreq, sizeof(vreq));

                p::poly_a10_solo_t16_stage_next_residual(
                    d_sreq.as<p::SoloTree16StageReq>(), d_hsel.as<float>(), d_topval.as<float>(),
                    d_toptok.as<int32_t>(), cb_q4 ? d_pred_q4.ptr : d_pred_bf16.ptr,
                    cb_q4 ? d_succ_q4.ptr : d_succ_bf16.ptr, cb_q4, kVocab, kRank, kNDraft,
                    d_q4_tree.as<p::PolyTreeSpec16>(), d_q4_tok.as<int32_t>(), d_q4_at.as<long long>(),
                    ple_ng > 0 ? d_q4_ple.as<int32_t>() : nullptr,
                    d_next_req.as<p::SoloTree16VerifyReq>(), d_sout.as<p::SoloTree16StageOut>(),
                    t_exp, ple_ng, stream);
                ck(g::stream_synchronize(stream));

                const auto got_tree = d_q4_tree.read<p::PolyTreeSpec16>(1)[0];
                const auto got_toks = d_q4_tok.read<int32_t>(size_t(t_exp));
                const auto got_at = d_q4_at.read<long long>(size_t(2 * t_exp));
                const auto got_nreq = d_next_req.read<p::SoloTree16VerifyReq>(1)[0];
                const auto got_sout = d_sout.read<p::SoloTree16StageOut>(1)[0];

                check(got_sout.valid == 1 && got_sout.t_built == t_exp && got_nreq.t == t_exp,
                      "residual stage: valid tree built");
                verify_tree16_spec_invariants(got_tree, t_exp, "residual stage: PolyTreeSpec16 invariants");
                check(got_toks[0] == sreq.anchor && got_nreq.win_tok[0] == sreq.anchor && got_sout.probs[0] == 1.0f,
                      "residual stage: root anchor/prob");

                // Check q_p normalization, non-negativity, membership, and no duplicate siblings under same parent.
                for (int b = 0; b < t_exp; ++b) {
                    check(got_at[size_t(2 * b)] == pos0 + b, "residual stage: at pos");
                    check(got_at[size_t(2 * b + 1)] == turn0 + static_cast<long long>(got_tree.depth[b]),
                          "residual stage: at turn");
                    check(got_toks[size_t(b)] == got_nreq.win_tok[b] && got_nreq.parent[b] == got_tree.parent[b],
                          "residual stage: tok/parent match");
                    if (b == 0) continue;
                    const int qn = got_nreq.q_n[b];
                    check(qn >= 1 && qn <= 16, "residual stage: q_n in [1..16]");
                    double qsum = 0.0;
                    bool found_tok = false;
                    for (int k = 0; k < qn; ++k) {
                        const float qp = got_nreq.q_p[b][k];
                        check(std::isfinite(qp) && qp > 0.0f, "residual stage: q_p positive & finite");
                        qsum += double(qp);
                        if (got_nreq.q_ids[b][k] == got_nreq.win_tok[b]) found_tok = true;
                    }
                    check(std::fabs(qsum - 1.0) <= 1e-5, "residual stage: q_p sums to 1.0 +- 1e-5");
                    check(found_tok, "residual stage: win_tok present in q_ids");
                    for (int b2 = b + 1; b2 < t_exp; ++b2) {
                        if (got_tree.parent[b2] == got_tree.parent[b]) {
                            check(got_nreq.win_tok[b2] != got_nreq.win_tok[b],
                                  "residual stage: distinct siblings under same parent");
                        }
                    }
                }
                if (ple_ng > 0) {
                    const auto got_ple = d_q4_ple.read<int32_t>(size_t(t_exp * ple_ng));
                    for (int b = 0; b < t_exp; ++b) {
                        int32_t ref_row[16] = {};
                        cpu_prepare_ple_row(ple_ng, kPleEos, sreq.ple_hist_tail, got_tree, got_toks.data(), b, ref_row);
                        for (int s = 0; s < ple_ng; ++s) {
                            check(got_ple[size_t(b * ple_ng + s)] == ref_row[s], "residual stage: ple_ctx bit-exact");
                        }
                    }
                }

                // Chain GPU-staged tree + next_req directly into verify_and_stage and verify bit-exact parity vs CPU!
                p::SoloResidualTree16Result res_tree{};
                res_tree.valid = true;
                res_tree.tree = got_tree;
                for (int b = 0; b < t_exp; ++b) {
                    res_tree.tokens[b] = got_nreq.win_tok[b];
                    res_tree.probs[b] = got_sout.probs[b];
                    res_tree.prop[b].q_n = got_nreq.q_n[b];
                    for (int k = 0; k < got_nreq.q_n[b]; ++k) {
                        res_tree.prop[b].q_ids[k] = got_nreq.q_ids[b][k];
                        res_tree.prop[b].q_p[k] = got_nreq.q_p[b][k];
                    }
                }

                std::vector<p::TopKRow> topks(static_cast<size_t>(t_exp));
                for (int r = 0; r < t_exp; ++r) {
                    topks[size_t(r)] = p::TopKRow{};
                    topks[size_t(r)].count = 40;
                    topks[size_t(r)].flags = 0u;
                    // Place children of r at top of row r's target distribution to exercise deep accept + residual draws.
                    std::vector<int32_t> ch_toks;
                    for (int b = r + 1; b < t_exp; ++b) {
                        if (int(got_tree.parent[b]) == r) ch_toks.push_back(got_nreq.win_tok[b]);
                    }
                    int filled = 0;
                    for (int32_t ct : ch_toks) {
                        if (filled < 40) {
                            topks[size_t(r)].ids[filled] = ct;
                            topks[size_t(r)].vals[filled] = 6.0f - 0.55f * float(filled);
                            ++filled;
                        }
                    }
                    for (int id = 0; filled < 40 && id < kVocab - 2; ++id) {
                        bool dup = false;
                        for (int k = 0; k < filled; ++k) {
                            if (topks[size_t(r)].ids[k] == id) { dup = true; break; }
                        }
                        if (dup) continue;
                        topks[size_t(r)].ids[filled] = id;
                        topks[size_t(r)].vals[filled] = 3.5f - 0.12f * float(filled);
                        ++filled;
                    }
                }
                d_topk.put(topks.data(), topks.size() * sizeof(p::TopKRow));
                p::poly_a10_solo_tree16_verify_and_stage(
                    d_next_req.as<p::SoloTree16VerifyReq>(), nullptr, d_topk.as<p::TopKRow>(),
                    d_vout.as<p::SoloTree16GpuVerOut>(), d_meta.as<int32_t>(), kMetaTotal, t_exp, stream);
                ck(g::stream_synchronize(stream));

                const auto vout = d_vout.read<p::SoloTree16GpuVerOut>(1)[0];
                const auto meta = d_meta.read<int32_t>(kMetaTotal);
                if ((vout.plan.flags & 1u) != 0u) {
                    ++chained_certified;
                    p::Sampling samp{};
                    samp.temperature = vreq.temperature;
                    samp.top_k = vreq.top_k;
                    samp.top_p = vreq.top_p;
                    samp.min_p = vreq.min_p;
                    const auto cpu = p::run_solo_residual_tree16_verify(
                        res_tree, res_tree.tokens, t_exp, /*emit_on_reject=*/false,
                        [](int32_t&) { return false; },
                        [&](int row, const int32_t* child_toks, const int32_t* const* q_ids,
                            const float* const* q_p, const int* q_n, int nc, int32_t& tok_out, int& acc_idx) -> bool {
                            bool acc = false;
                            const bool ok = sampler.try_verify_leviathan_siblings_from_topk(
                                topks[size_t(row)], kVocab, samp, empty_hist, rng_cpu,
                                child_toks, q_ids, q_p, q_n, nc, tok_out, acc, acc_idx);
                            check(ok, "residual stage->verify: CPU topk verify succeeds");
                            return acc;
                        },
                        [](int32_t) {}, [](int32_t) { return true; }, [](int32_t) {});
                    check(vout.plan.kept_n == cpu.kept_n && vout.right == cpu.right &&
                              vout.next_token == cpu.next_token,
                          "residual stage->verify: GPU vs CPU bit-exact kept_n/right/next_token");
                    for (int i = 0; i < cpu.kept_n; ++i) {
                        check(vout.cpath_idx[i] == cpu.cpath.idx[i] && vout.acc_toks[i] == cpu.acc_toks[i],
                              "residual stage->verify: GPU vs CPU cpath_idx/acc_toks");
                    }
                    for (int dr = 0; dr < vout.rng_draws; ++dr) (void) std::generate_canonical<double, 53>(rng_gpu);
                    check(rng_gpu() == rng_cpu(), "residual stage->verify: post-step RNG bit-exact");
                    verify_meta_layout(meta, got_nreq, true, vout.plan.kept_n, vout.next_token,
                                       "residual stage->verify: d_meta exact");
                }
            }
        }
    }
    check(chained_certified >= 8, "residual stage->verify: majority of BF16/Q4 configs certified");

    // Chronological sibling-order proof: force root to draw a lower-prob token FIRST and higher-prob SECOND,
    // and assert DFS keeps the lower-prob sibling BEFORE the higher-prob sibling (zero prob sorting!).
    {
        std::vector<float> zero_hsel(size_t(kNDraft) * kRank, 0.0f);
        std::vector<float> ord_topval(size_t(kNDraft) * 16u, -10.0f);
        std::vector<int32_t> ord_toptok(size_t(kNDraft) * 16u, -1);
        // Depth 0: 4 candidates with distinct probs [0.22, 0.56, 0.14, 0.08] -> tokens [100, 101, 102, 103].
        const float p0[4] = {0.22f, 0.56f, 0.14f, 0.08f};
        for (int j = 0; j < 4; ++j) {
            ord_toptok[size_t(j)] = 100 + j;
            ord_topval[size_t(j)] = std::log(p0[j]);
        }
        for (int r = 1; r < kNDraft; ++r) {
            // Flat 16-way distribution at depth >= 1 (coll_p=1/16) + depth_decay=0.50 guarantees
            // root's 2nd child (gain ~0.337) beats depth-1 expansion (gain ~0.167) at draw_step == 1.
            for (int j = 0; j < 16; ++j) {
                ord_toptok[size_t(r * 16 + j)] = 120 + r * 16 + j;
                ord_topval[size_t(r * 16 + j)] = 0.0f;
            }
        }
        // Pick a seed where step 0 draws index 0 (tok 100, p=0.22 < 0.56) and step 1 draws index 1 (tok 101, p=0.56).
        uint64_t picked_seed = 0;
        for (uint64_t sd = 1; sd <= 4096; ++sd) {
            const double u0 = double(ref_philox_u53(sd, 0x100ULL, 0u)) * (1.0 / 9007199254740992.0);
            const double u1 = double(ref_philox_u53(sd, 0x100ULL, 1u)) * (1.0 / 9007199254740992.0);
            if (u0 < 0.20 && u1 < (0.56 / 0.78 - 0.05)) {
                picked_seed = sd;
                break;
            }
        }
        check(picked_seed != 0, "residual chronological order: found deterministic Philox seed");

        Buffer b_hs(zero_hsel), b_tv(ord_topval);
        Buffer b_tt(ord_toptok.size() * sizeof(int32_t));
        b_tt.put(ord_toptok.data(), ord_toptok.size() * sizeof(int32_t));
        p::SoloTree16StageReq sreq{};
        sreq.pos0 = 16; sreq.turn0 = 16; sreq.seed = picked_seed; sreq.counter = 0x100ULL;
        sreq.anchor = 7; sreq.t_expected = 8; sreq.n_vocab = kVocab;
        sreq.df2_rank = kRank; sreq.df2_ndraft = kNDraft; sreq.max_width = 4;
        sreq.depth_decay = 0.50f; sreq.draw_temp = 1.0f; sreq.df2_out_mult = 1.0f;
        d_sreq.put(&sreq, sizeof(sreq));
        p::poly_a10_solo_t16_stage_next_residual(
            d_sreq.as<p::SoloTree16StageReq>(), b_hs.as<float>(), b_tv.as<float>(), b_tt.as<int32_t>(),
            d_pred_bf16.ptr, d_succ_bf16.ptr, false, kVocab, kRank, kNDraft,
            d_q4_tree.as<p::PolyTreeSpec16>(), d_q4_tok.as<int32_t>(), d_q4_at.as<long long>(), nullptr,
            d_next_req.as<p::SoloTree16VerifyReq>(), d_sout.as<p::SoloTree16StageOut>(), 8, 0, stream);
        ck(g::stream_synchronize(stream));
        const auto gt = d_q4_tree.read<p::PolyTreeSpec16>(1)[0];
        const auto gn = d_next_req.read<p::SoloTree16VerifyReq>(1)[0];
        const auto gs = d_sout.read<p::SoloTree16StageOut>(1)[0];
        check(gs.valid == 1 && gs.t_built == 8, "residual chronological order: valid tree");
        int idx_lo = -1, idx_hi = -1;
        for (int b = 1; b < 8; ++b) {
            if (gt.parent[b] == 0 && gn.win_tok[b] == 100) idx_lo = b;
            if (gt.parent[b] == 0 && gn.win_tok[b] == 101) idx_hi = b;
        }
        check(idx_lo == 1 && idx_hi > idx_lo,
              "residual chronological order: lower-prob 1st-drawn child stays BEFORE higher-prob 2nd child");
        check(gs.probs[idx_lo] < gs.probs[idx_hi],
              "residual chronological order: confirmed prob(child1) < prob(child2) without re-sorting");
    }

    // Degenerate fail-closed tests: (a) anchor = -1, (b) ndraft=1 with only 1 valid token while t_expected=8.
    for (int dc = 0; dc < 2; ++dc) {
        std::vector<int32_t> bad_tt(size_t(kNDraft) * 16u, -1);
        bad_tt[0] = 33;
        Buffer b_bad_tt(bad_tt.size() * sizeof(int32_t));
        b_bad_tt.put(bad_tt.data(), bad_tt.size() * sizeof(int32_t));

        p::SoloTree16StageReq sreq{};
        sreq.pos0 = 32; sreq.turn0 = 32; sreq.seed = 9; sreq.counter = 1;
        sreq.anchor = (dc == 0) ? -1 : 12;
        sreq.t_expected = 8; sreq.n_vocab = kVocab;
        sreq.df2_rank = kRank; sreq.df2_ndraft = (dc == 0) ? kNDraft : 1;
        sreq.max_width = 4; sreq.ple_ngram = 4; sreq.ple_eos = kPleEos;
        sreq.depth_decay = 0.96f; sreq.draw_temp = 0.6f; sreq.df2_out_mult = 1.0f;
        for (int k = 0; k < 16; ++k) sreq.ple_hist_tail[k] = 10 + k;

        p::SoloTree16VerifyReq vreq{};
        vreq.pos0 = 32; vreq.t = 8; vreq.mode = 1; vreq.n_vocab = kVocab;
        vreq.max_emit = kMetaHalf; vreq.epoch = 4; vreq.mask_tok = 505;
        vreq.meta_half = kMetaHalf; vreq.meta_blk_off = kMetaHalf;
        vreq.meta_anc_off = 2 * kMetaHalf; vreq.meta_tok_off = 2 * kMetaHalf + 8; vreq.meta_total_ints = kMetaTotal;

        d_sreq.put(&sreq, sizeof(sreq));
        d_next_req.put(&vreq, sizeof(vreq));
        p::poly_a10_solo_t16_stage_next_residual(
            d_sreq.as<p::SoloTree16StageReq>(), d_hsel.as<float>(), d_topval.as<float>(),
            (dc == 0) ? d_toptok.as<int32_t>() : b_bad_tt.as<int32_t>(),
            d_pred_q4.ptr, d_succ_q4.ptr, true, kVocab, kRank, sreq.df2_ndraft,
            d_q4_tree.as<p::PolyTreeSpec16>(), d_q4_tok.as<int32_t>(), d_q4_at.as<long long>(),
            d_q4_ple.as<int32_t>(), d_next_req.as<p::SoloTree16VerifyReq>(), d_sout.as<p::SoloTree16StageOut>(),
            8, 4, stream);
        p::poly_a10_solo_tree16_verify_and_stage(
            d_next_req.as<p::SoloTree16VerifyReq>(), nullptr, d_topk.as<p::TopKRow>(),
            d_vout.as<p::SoloTree16GpuVerOut>(), d_meta.as<int32_t>(), kMetaTotal, 8, stream);
        ck(g::stream_synchronize(stream));

        const auto gs = d_sout.read<p::SoloTree16StageOut>(1)[0];
        const auto gn = d_next_req.read<p::SoloTree16VerifyReq>(1)[0];
        const auto gt = d_q4_tree.read<p::PolyTreeSpec16>(1)[0];
        const auto gv = d_vout.read<p::SoloTree16GpuVerOut>(1)[0];
        const auto gm = d_meta.read<int32_t>(kMetaTotal);
        check(gs.valid == 0 && gs.t_built == 0 && gn.t == 0, "residual stage degen: valid=0 & next_req->t=0");
        verify_tree16_spec_invariants(gt, 8, "residual stage degen: safe linear dummy tree");
        check(gt.is_linear == 1, "residual stage degen: dummy is linear");
        check(gv.plan.kept_n == 0 && gv.plan.flags == 0u && gv.fallback_reason == 8,
              "residual stage degen: chained verify_and_stage fails closed (reason 8)");
        for (int i = 0; i < kMetaHalf; ++i) check(gm[size_t(i)] == -1, "residual stage degen: d_meta[-1]");
    }

    // 16-step dual-queue cross-event ping-pong (stream_a: stage_next + ev_dv + submit -> stream_b: wait(ev_dv) +
    // verify_and_stage + ev_vd + submit) under both MTL4 (if supported) and M3.
    const bool orig_mtl4 = g::metal::mtl4_active();
    struct RestoreMtl4 {
        bool orig;
        ~RestoreMtl4() {
            if (g::metal::mtl4_active() != orig) (void) g::metal::enable_mtl4(orig);
        }
    } mtl4_guard{orig_mtl4};

    for (int mode_mtl4 = 0; mode_mtl4 < 2; ++mode_mtl4) {
        const bool want_mtl4 = (mode_mtl4 == 1);
        const bool mode_ok = g::metal::enable_mtl4(want_mtl4);
        if (want_mtl4 && !mode_ok) continue;

        g::Stream stream_a = nullptr, stream_b = nullptr;
        g::Event ev_dv[2] = {nullptr, nullptr};
        g::Event ev_vd[2] = {nullptr, nullptr};
        g::Event ev_keep_done[2] = {nullptr, nullptr};
        bool keep_inflight[2] = {false, false};
        ck(g::stream_create(&stream_a));
        ck(g::stream_create(&stream_b));
        for (int s = 0; s < 2; ++s) {
            ck(g::event_create(&ev_dv[s]));
            ck(g::event_create(&ev_vd[s]));
            ck(g::event_create(&ev_keep_done[s]));
        }

        Buffer sr_buf0(sizeof(p::SoloTree16StageReq)), sr_buf1(sizeof(p::SoloTree16StageReq));
        Buffer so_buf0(sizeof(p::SoloTree16StageOut)), so_buf1(sizeof(p::SoloTree16StageOut));
        Buffer vr_buf0(sizeof(p::SoloTree16VerifyReq)), vr_buf1(sizeof(p::SoloTree16VerifyReq));
        Buffer vo_buf0(sizeof(p::SoloTree16GpuVerOut)), vo_buf1(sizeof(p::SoloTree16GpuVerOut));
        Buffer* sr_buf[2] = {&sr_buf0, &sr_buf1};
        Buffer* so_buf[2] = {&so_buf0, &so_buf1};
        Buffer* vr_buf[2] = {&vr_buf0, &vr_buf1};
        Buffer* vo_buf[2] = {&vo_buf0, &vo_buf1};

        // Real concurrent Keep(k) state on stream_b (PLE conv history commit driven directly by vo_buf[sl]->plan,
        // overlapping Stage(k+1) on stream_a across double-buffered slots without ever syncing ev_keep_done[prev]).
        constexpr int kPpCh = 512, kPpConvK = 4, kPpDil = 3, kPpHlen = 9;
        std::vector<float> pp_ple_ro_h(16u * kPpCh);
        std::vector<float> pp_ple_hist_init(size_t(kPpCh) * kPpHlen);
        for (size_t i = 0; i < pp_ple_ro_h.size(); ++i) pp_ple_ro_h[i] = std::sin(float(i) * 0.13f + 0.07f);
        for (size_t i = 0; i < pp_ple_hist_init.size(); ++i) pp_ple_hist_init[i] = std::cos(float(i) * 0.19f - 0.11f);
        Buffer pp_ple_ro(pp_ple_ro_h);
        Buffer pp_ple_hist_gpu(pp_ple_hist_init);
        Buffer pp_ple_hist_ref(pp_ple_hist_init);

        // Fixed well-conditioned TopKRow table (shared read-only across 16 steps).
        std::vector<p::TopKRow> pp_topks(8);
        for (int r = 0; r < 8; ++r) {
            pp_topks[size_t(r)] = p::TopKRow{};
            pp_topks[size_t(r)].count = 40;
            for (int k = 0; k < 40; ++k) {
                pp_topks[size_t(r)].ids[k] = 16 + ((r * 17 + k) % (kVocab - 32));
                pp_topks[size_t(r)].vals[k] = 6.0f - 0.14f * float(k);
            }
        }
        Buffer pp_topk_buf(8u * sizeof(p::TopKRow));
        pp_topk_buf.put(pp_topks.data(), 8u * sizeof(p::TopKRow));

        for (int step = 0; step < 16; ++step) {
            const int sl = step & 1;
            const int prev = sl ^ 1;
            // Sync ONLY ev_keep_done[sl] (Step k-1, already complete) before reusing slot sl buffers;
            // NEVER sync ev_keep_done[prev] so Keep(k) on stream_b overlaps Stage(k+1) on stream_a.
            if (keep_inflight[sl]) {
                ck(g::event_synchronize(ev_keep_done[sl]));
                keep_inflight[sl] = false;
            }
            p::SoloTree16StageReq sreq{};
            sreq.pos0 = 128 + step * 3;
            sreq.turn0 = sreq.pos0;
            sreq.seed = 0x99887766ULL + uint64_t(step);
            sreq.counter = uint64_t(step) * 16ULL;
            sreq.anchor = 20 + step;
            sreq.t_expected = 8;
            sreq.n_vocab = kVocab;
            sreq.df2_rank = kRank;
            sreq.df2_ndraft = kNDraft;
            sreq.max_width = 4;
            sreq.ple_ngram = 4;
            sreq.ple_eos = kPleEos;
            sreq.depth_decay = 0.96f;
            sreq.draw_temp = 0.6f;
            sreq.df2_out_mult = 1.0f;
            for (int k = 0; k < 16; ++k) sreq.ple_hist_tail[k] = 40 + k;

            p::SoloTree16VerifyReq vreq{};
            vreq.pos0 = sreq.pos0;
            vreq.t = 8;
            vreq.mode = 1;
            vreq.n_vocab = kVocab;
            vreq.top_k = 20;
            vreq.temperature = 0.6f;
            vreq.top_p = 0.95f;
            vreq.min_p = 0.02f;
            vreq.max_emit = kMetaHalf;
            vreq.epoch = 17;
            vreq.mask_tok = 505;
            vreq.meta_half = kMetaHalf;
            vreq.meta_blk_off = kMetaHalf;
            vreq.meta_anc_off = 2 * kMetaHalf;
            vreq.meta_tok_off = 2 * kMetaHalf + 8;
            vreq.meta_total_ints = kMetaTotal;
            vreq.n_stops = 1;
            vreq.stop_toks[0] = 511;
            std::mt19937_64 rng_step(0xF00D0000ULL + uint64_t(step) * 1337ULL);
            fill_uniforms(vreq, rng_step);

            sr_buf[sl]->put(&sreq, sizeof(sreq));
            vr_buf[sl]->put(&vreq, sizeof(vreq));

            if (step > 0) ck(g::stream_wait_event(stream_a, ev_vd[prev]));
            p::poly_a10_solo_t16_stage_next_residual(
                sr_buf[sl]->as<p::SoloTree16StageReq>(), d_hsel.as<float>(), d_topval.as<float>(),
                d_toptok.as<int32_t>(), d_pred_q4.ptr, d_succ_q4.ptr, true, kVocab, kRank, kNDraft,
                d_q4_tree.as<p::PolyTreeSpec16>(), d_q4_tok.as<int32_t>(), d_q4_at.as<long long>(),
                d_q4_ple.as<int32_t>(), vr_buf[sl]->as<p::SoloTree16VerifyReq>(),
                so_buf[sl]->as<p::SoloTree16StageOut>(), 8, 4, stream_a);
            ck(g::event_record(ev_dv[sl], stream_a));
            ck(g::metal::submit(stream_a));

            // CB #1 on stream_b: wait ev_dv[sl] -> verify_and_stage -> ev_vd[sl] -> submit.
            ck(g::stream_wait_event(stream_b, ev_dv[sl]));
            p::poly_a10_solo_tree16_verify_and_stage(
                vr_buf[sl]->as<p::SoloTree16VerifyReq>(), nullptr, pp_topk_buf.as<p::TopKRow>(),
                vo_buf[sl]->as<p::SoloTree16GpuVerOut>(), d_meta.as<int32_t>(), kMetaTotal, 8, stream_b);
            ck(g::event_record(ev_vd[sl], stream_b));
            ck(g::metal::submit(stream_b));

            // CB #2 on stream_b: Keep(step) device-indirect commit + ev_keep_done[sl] -> submit
            // (overlaps with next step's Stage on stream_a).
            p::poly_a10_solo_t16_ple_hist_commit(
                pp_ple_ro.as<float>(), pp_ple_hist_gpu.as<float>(), kPpCh, kPpConvK, kPpDil,
                &vo_buf[sl]->as<p::SoloTree16GpuVerOut>()->plan, stream_b);
            ck(g::event_record(ev_keep_done[sl], stream_b));
            ck(g::metal::submit(stream_b));

            // Host waits ONLY ev_vd[sl]; Verify(step) completion implies prior Keep(step-1) on stream_b finished.
            ck(g::event_synchronize(ev_vd[sl]));
            keep_inflight[prev] = false;
            keep_inflight[sl] = true;

            const auto gs = so_buf[sl]->read<p::SoloTree16StageOut>(1)[0];
            const auto gv = vo_buf[sl]->read<p::SoloTree16GpuVerOut>(1)[0];
            const auto gn = vr_buf[sl]->read<p::SoloTree16VerifyReq>(1)[0];
            const auto gt = d_q4_tree.read<p::PolyTreeSpec16>(1)[0];
            check(gs.valid == 1 && gs.t_built == 8, "dual-queue ping-pong: stage valid");
            verify_tree16_spec_invariants(gt, 8, "dual-queue ping-pong: tree invariants");
            if ((gv.plan.flags & 1u) != 0u) {
                p::SoloResidualTree16Result rt{};
                rt.valid = true;
                rt.tree = gt;
                for (int b = 0; b < 8; ++b) {
                    rt.tokens[b] = gn.win_tok[b];
                    rt.probs[b] = gs.probs[b];
                    rt.prop[b].q_n = gn.q_n[b];
                    for (int k = 0; k < gn.q_n[b]; ++k) {
                        rt.prop[b].q_ids[k] = gn.q_ids[b][k];
                        rt.prop[b].q_p[k] = gn.q_p[b][k];
                    }
                }
                p::Sampling samp{};
                samp.temperature = vreq.temperature;
                samp.top_k = vreq.top_k;
                samp.top_p = vreq.top_p;
                samp.min_p = vreq.min_p;
                const auto cpu = p::run_solo_residual_tree16_verify(
                    rt, rt.tokens, 8, /*emit_on_reject=*/false, [](int32_t&) { return false; },
                    [&](int row, const int32_t* child_toks, const int32_t* const* q_ids,
                        const float* const* q_p, const int* q_n, int nc, int32_t& tok_out, int& acc_idx) -> bool {
                        bool acc = false;
                        const bool ok = sampler.try_verify_leviathan_siblings_from_topk(
                            pp_topks[size_t(row)], kVocab, samp, empty_hist, rng_step,
                            child_toks, q_ids, q_p, q_n, nc, tok_out, acc, acc_idx);
                        check(ok, "dual-queue ping-pong: CPU topk verify succeeds");
                        return acc;
                    },
                    [](int32_t) {}, [](int32_t) { return true; }, [](int32_t) {});
                check(gv.plan.kept_n == cpu.kept_n && gv.next_token == cpu.next_token && gv.right == cpu.right,
                      "dual-queue ping-pong: GPU vs CPU bit-exact");
                const p::Q4CommitPath ref_cp = make_q4_path(cpu.kept_n, cpu.cpath.idx);
                p::q4_ple_hist_commit(pp_ple_ro.as<float>(), pp_ple_hist_ref.as<float>(), kPpCh, kPpConvK, kPpDil,
                                      cpu.kept_n, &ref_cp, stream);
            }
        }
        ck(g::stream_synchronize(stream));
        ck(g::stream_synchronize(stream_a));
        ck(g::stream_synchronize(stream_b));
        const auto got_hist = pp_ple_hist_gpu.read<float>(pp_ple_hist_init.size());
        const auto ref_hist = pp_ple_hist_ref.read<float>(pp_ple_hist_init.size());
        check(std::memcmp(got_hist.data(), ref_hist.data(), pp_ple_hist_init.size() * sizeof(float)) == 0,
              "dual-queue ping-pong: 16-step concurrent Keep(k) PLE hist memcmp == 0");
        for (int s = 0; s < 2; ++s) {
            ck(g::event_destroy(ev_dv[s]));
            ck(g::event_destroy(ev_vd[s]));
            ck(g::event_destroy(ev_keep_done[s]));
        }
        ck(g::stream_destroy(stream_a));
        ck(g::stream_destroy(stream_b));
    }
    std::printf("Test 12 (Kernel 8 residual stage BF16/Q4 parity + chronological order + 16-step dual-queue ping-pong): "
                "%d/%d certified\n",
                chained_certified, total_cfg);
}

// ---------------------------------------------------------------------------
// Test 13: T2 Pipeline Guesses::Gate Accounting (round 0 ask_ms=1.2, rounds 1..39 ask_ms=0.0)
// ---------------------------------------------------------------------------
void test_t2_guesses_gate_accounting() {
    const float probs[7] = {0.91f, 0.85f, 0.79f, 0.73f, 0.67f, 0.61f, 0.54f};
    for (int dcut_mode = 0; dcut_mode < 2; ++dcut_mode) {
        const bool use_dcut = (dcut_mode == 1);
        p::Guesses guesses;
        strata::spec::DraftPolicy policy(8);
        policy.set_all_cached(true);
        const double seed_ms[8] = {10.5, 10.9, 11.2, 11.5, 11.7, 11.8, 11.9, 12.0};
        policy.seed_costs(seed_ms, 8, 8.0, 0);

        for (int r = 0; r < 40; ++r) {
            const bool ask = guesses.begin(/*blocks=*/true, policy, /*at_once=*/true);
            check(ask, "T2 gate accounting: guesses.begin stays true across 40 rounds (asked_at_ fresh)");
            int dcut_sent = 0;
            const double ask_ms = (r == 0) ? 1.2 : 0.0;
            const int n_d = p::consume_solo_tree16_presubmit_draft_probs(
                guesses, probs, 7, ask_ms, use_dcut, /*df2_conf_cut=*/0.0f, dcut_sent);
            check(n_d >= 1, "T2 gate accounting: consume_solo_tree16_presubmit_draft_probs accepts >= 1");
            check(guesses.has_ask_ms(), "T2 gate accounting: has_ask_ms() stays true under ask_ms=0.0");
            const double seen_ms = guesses.end(8, 3, 12.0, /*recorded=*/false, /*fused=*/false, /*warmup=*/false);
            policy.observe(false, 8, 2, 0, seen_ms);
            check(guesses.gate.pays, "T2 gate accounting: gate.pays remains true");
            if (r < 24) {
                check(guesses.gate.seen[0] == 0,
                      "T2 gate accounting: AR bucket seen[0] stays 0 (3-tok/12ms never poisons AR)");
                check(guesses.gate.seen[1] == r + 1, "T2 gate accounting: speculated bucket seen[1] tracks round");
            }
        }
        check(guesses.gate.pays && guesses.gate.seen[1] == 40,
              "T2 gate accounting: 40 rounds complete with pays=true & seen[1]=40");
        check(guesses.gate.seen[0] == 2 && guesses.gate.tokens[0] == 2.0 && guesses.gate.ms[0] >= 20.0,
              "T2 gate accounting: AR baseline cleanly auto-seeded from one_");
    }

    // Bug A regression: Round 0 captures full graph (recorded=true -> rolls back ask_ms_=0, asked_at_=0),
    // followed by 39 consecutive T2 rounds passing ask_ms=0.0 (both use_dcut=0 and use_dcut=1).
    // Seed fallback (0.05 ms on first !has_ask_ms() round) must keep has_ask_ms()=true, gate.seen[0]==2,
    // and every round's guesses.begin() (i.e. gate.ask()) == true with zero forced r=1 AR probes.
    for (int dcut_mode = 0; dcut_mode < 2; ++dcut_mode) {
        const bool use_dcut = (dcut_mode == 1);
        p::Guesses guesses;
        strata::spec::DraftPolicy policy(8);
        policy.set_all_cached(true);
        const double seed_ms[8] = {10.5, 10.9, 11.2, 11.5, 11.7, 11.8, 11.9, 12.0};
        policy.seed_costs(seed_ms, 8, 8.0, 0);

        // Round 0: graph capture (recorded=true) rolls back ask_ms_ and asked_at_ to 0.
        {
            const bool ask0 = guesses.begin(/*blocks=*/true, policy, /*at_once=*/true);
            check(ask0, "T2 Bug A regression: round 0 begin == true");
            int dcut_sent = 0;
            (void) p::consume_solo_tree16_presubmit_draft_probs(guesses, probs, 7, 1.2, use_dcut, 0.0f, dcut_sent);
            const double s0 = guesses.end(8, 3, 25.0, /*recorded=*/true, /*fused=*/false, /*warmup=*/false);
            policy.observe(false, 8, 2, 0, s0);
            check(!guesses.has_ask_ms(), "T2 Bug A regression: recorded=true rolled back ask_ms_ to 0");
        }
        // Rounds 1..39: steady-state T2 with ask_ms=0.0.
        for (int r = 1; r < 40; ++r) {
            const bool ask = guesses.begin(/*blocks=*/true, policy, /*at_once=*/true);
            check(ask, "T2 Bug A regression: guesses.begin() / gate.ask() stays true every round");
            int dcut_sent = 0;
            const int n_d = p::consume_solo_tree16_presubmit_draft_probs(
                guesses, probs, 7, /*ask_ms=*/0.0, use_dcut, /*df2_conf_cut=*/0.0f, dcut_sent);
            check(n_d >= 1, "T2 Bug A regression: n_d >= 1");
            check(guesses.has_ask_ms(), "T2 Bug A regression: has_ask_ms() == true after 0.05ms seed");
            const double seen_ms = guesses.end(8, 3, 12.0, /*recorded=*/false, /*fused=*/false, /*warmup=*/false);
            policy.observe(false, 8, 2, 0, seen_ms);
            check(guesses.gate.pays, "T2 Bug A regression: gate.pays stays true");
        }
        check(guesses.gate.seen[0] == 2 && guesses.gate.tokens[0] == 2.0 && guesses.gate.ms[0] >= 20.0,
              "T2 Bug A regression: gate.seen[0] == 2 (auto-seeded cleanly, zero r=1 AR probe)");
        check(guesses.gate.seen[1] == 39, "T2 Bug A regression: all 39 non-recorded T2 rounds counted in seen[1]");
    }
    std::printf("Test 13 (T2 Guesses::Gate accounting with 39x ask_ms=0.0 + recorded=true regression): completed\n");
}

}  // namespace

int main() {
    g::Stream stream = nullptr;
    ck(g::stream_create(&stream));

    check(p::solo_tree16_presubmit_ready(false), "solo_tree16_presubmit_ready(false)");
    check(p::solo_tree16_presubmit_ready(true), "solo_tree16_presubmit_ready(true)");

    test_residual_tree16_parity(stream);
    test_greedy_tree16_parity(stream);
    test_commit_kernels_parity_and_zero_mutation(stream);
    test_policy_whitelist_and_rollbacks();
    test_consume_step_and_cow_high_pos();
    test_presubmit_draft_guesses_gate_accounting();
    test_df2_head_slice_presubmit_lifecycle();
    test_stage_next_greedy_parity(stream);
    test_stage_next_residual_parity(stream);
    test_t2_guesses_gate_accounting();

    ck(g::stream_destroy(stream));
    if (g_fail != 0) {
        std::fprintf(stderr, "poly_solo_tree16_presubmit_metal_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("poly_solo_tree16_presubmit_metal_test: ALL PASS\n");
    return 0;
}
