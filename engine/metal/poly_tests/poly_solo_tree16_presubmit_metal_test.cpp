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

    ck(g::stream_destroy(stream));
    if (g_fail != 0) {
        std::fprintf(stderr, "poly_solo_tree16_presubmit_metal_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("poly_solo_tree16_presubmit_metal_test: ALL PASS\n");
    return 0;
}
