// metal/poly_tests/df2_draw_context_parity.cpp - CPU-reference parity & lifecycle tests for
// Metal DFlash2Drafter Leviathan stochastic draw context (`dflash2_draw_context()`).
//
// Verifies:
//   1. `df2_select_{bf16,q4}`, `df2_select_tree_{bf16,q4}`, `df2_select_tree16_{bf16,q4}` at
//      draw_temp == 0.0f (and draw_meta == nullptr): 100% bit-exact greedy parity & untouched q buffers.
//   2. Same 6 kernels at draw_temp > 0.0f (0.4f, 1.0f): exact match against CPU reference
//      implementing CUDA `df2_philox_uniform(seed, counter + i)` + softmax + CDF draw + chained prev,
//      linear tree fallback, sum(q_p) ~= 1.0, exact q_ids, bounds safety, determinism, seed diversity,
//      and all -INFINITY (zt == 0) one-hot fallback.
//   3. Full `DFlash2Drafter` lifecycle with Metal ICB capture: T=0 -> T>0 -> T=0 toggle with zero
//      re-capture, graph ON vs OFF bit-exact parity, tree/tree16 fallback, cross-request stale meta
//      isolation across `draft_chain()`, `draft_slot()`, and `draft_fused_after_window()`.
#include "test_utils.hpp"
#include "dflash2_poly.hpp"
#include "dflash2_a10_test.hpp"
#include "df2_batch_a10.hpp"
#include "batch_tree16_a10.hpp"
#include "dense_a10.hpp"
#include "poly_tree.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/fp16.hpp"

#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace g = strata::gpu;

namespace {

inline float bf16_to_f32(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 64u);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float cpu_q4row_at(const uint8_t* row, int i) {
    const int b = i >> 5;
    const int k = i & 31;
    const uint8_t* blk = row + size_t(b) * 18u;
    uint16_t dh = 0;
    std::memcpy(&dh, blk, 2);
    const float d = strata::quant::fp16_to_fp32(dh);
    const uint8_t q = blk[2 + (k & 15)];
    const int idx = (k < 16) ? int(q & 0x0Fu) : int(q >> 4);
    return float(idx - 8) * d;
}

// Exact mirror of CUDA `df2_philox_uniform` (`engine/src/poly/dflash2_poly.cu:3010`).
inline float cpu_df2_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = uint32_t(counter & 0xffffffffull);
    uint32_t c1 = uint32_t(counter >> 32);
    uint32_t c2 = 0x44463251u;  // "DF2Q" stream tag
    uint32_t c3 = 0u;
    uint32_t k0 = uint32_t(seed & 0xffffffffull);
    uint32_t k1 = uint32_t(seed >> 32);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = uint64_t(c0) * 0xD2511F53ull;
        const uint64_t p1 = uint64_t(c2) * 0xCD9E8D57ull;
        const uint32_t lo0 = uint32_t(p0);
        const uint32_t hi0 = uint32_t(p0 >> 32);
        const uint32_t lo1 = uint32_t(p1);
        const uint32_t hi1 = uint32_t(p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return float(c0 >> 8u) * (1.0f / 16777216.0f);
}

void pack_draw_meta(int32_t out[5], float draw_temp, uint64_t seed, uint64_t counter) {
    int32_t dt_bits = 0;
    std::memcpy(&dt_bits, &draw_temp, sizeof(dt_bits));
    out[0] = dt_bits;
    out[1] = int32_t(uint32_t(seed & 0xffffffffull));
    out[2] = int32_t(uint32_t(seed >> 32));
    out[3] = int32_t(uint32_t(counter & 0xffffffffull));
    out[4] = int32_t(uint32_t(counter >> 32));
}

struct CpuSelectOut {
    std::vector<int32_t> tok;
    std::vector<float> prob;
    std::vector<int32_t> q_ids;
    std::vector<float> q_p;
};

CpuSelectOut cpu_df2_select_linear(bool q4, const std::vector<float>& hp, const std::vector<float>& unary,
                                   const std::vector<int32_t>& tok, const std::vector<uint16_t>& pred_bf16,
                                   const std::vector<uint16_t>& succ_bf16, const std::vector<uint8_t>& pred_q4,
                                   const std::vector<uint8_t>& succ_q4, int32_t anchor, int64_t vocab_size,
                                   int rank, int rows, float out_mult, float softcap,
                                   float draw_temp, uint64_t seed, uint64_t counter) {
    constexpr int kTopK = p::DFlash2Drafter::kTopK;
    constexpr int kMaxDrafts = p::DFlash2Drafter::kMaxDrafts;
    CpuSelectOut out;
    out.tok.assign(size_t(rows), 0);
    out.prob.assign(size_t(rows), 0.0f);
    out.q_ids.assign(size_t(kMaxDrafts * kTopK), 0);
    out.q_p.assign(size_t(kMaxDrafts * kTopK), 0.0f);

    int32_t prev = (anchor >= 0 && int64_t(anchor) < vocab_size) ? anchor : 0;
    for (int i = 0; i < rows; ++i) {
        std::vector<float> vp(static_cast<size_t>(rank));
        for (int k = 0; k < rank; ++k) {
            const float pr = q4 ? cpu_q4row_at(pred_q4.data() + size_t(prev) * size_t((rank >> 5) * 18), k)
                                : bf16_to_f32(pred_bf16[size_t(prev) * size_t(rank) + size_t(k)]);
            vp[size_t(k)] = pr * hp[size_t(i) * size_t(rank) + size_t(k)];
        }
        float sc[kTopK];
        for (int j = 0; j < kTopK; ++j) {
            const int32_t t = tok[size_t(i) * kTopK + size_t(j)];
            const bool valid = t >= 0 && int64_t(t) < vocab_size;
            if (!valid) {
                sc[j] = -std::numeric_limits<float>::infinity();
                continue;
            }
            float acc = 0.0f;
            for (int k = 0; k < rank; ++k) {
                const float sr = q4 ? cpu_q4row_at(succ_q4.data() + size_t(t) * size_t((rank >> 5) * 18), k)
                                    : bf16_to_f32(succ_bf16[size_t(t) * size_t(rank) + size_t(k)]);
                acc += sr * vp[size_t(k)];
            }
            float s = unary[size_t(i) * kTopK + size_t(j)] * out_mult + acc;
            if (softcap > 0.0f) s = softcap * std::tanh(s / softcap);
            sc[j] = s;
        }
        int bj = 0;
        float bv = sc[0];
        for (int j = 1; j < kTopK; ++j) {
            if (sc[j] > bv || (sc[j] == bv && tok[size_t(i) * kTopK + size_t(j)] < tok[size_t(i) * kTopK + size_t(bj)])) {
                bv = sc[j];
                bj = j;
            }
        }
        float z = 0.0f;
        for (int j = 0; j < kTopK; ++j) {
            z += (sc[j] == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(sc[j] - bv);
        }
        int pick = bj;
        if (draw_temp > 0.0f) {
            const float inv_t = 1.0f / draw_temp;
            float qw[kTopK];
            float zt = 0.0f;
            for (int j = 0; j < kTopK; ++j) {
                const float e = (sc[j] == -std::numeric_limits<float>::infinity())
                                    ? 0.0f
                                    : ((sc[j] == bv) ? 1.0f : std::exp((sc[j] - bv) * inv_t));
                qw[j] = e;
                zt += e;
            }
            if (zt > 0.0f) {
                const float inv_zt = 1.0f / zt;
                const float u = cpu_df2_philox_uniform(seed, counter + uint64_t(i));
                float cum = 0.0f;
                int chosen = -1;
                int last_pos = bj;
                for (int j = 0; j < kTopK; ++j) {
                    const float pj = qw[j] * inv_zt;
                    out.q_ids[size_t(i) * kTopK + size_t(j)] = tok[size_t(i) * kTopK + size_t(j)];
                    out.q_p[size_t(i) * kTopK + size_t(j)] = pj;
                    if (pj > 0.0f) {
                        last_pos = j;
                        cum += pj;
                        if (chosen < 0 && u < cum) chosen = j;
                    }
                }
                pick = (chosen >= 0) ? chosen : last_pos;
            } else {
                for (int j = 0; j < kTopK; ++j) {
                    out.q_ids[size_t(i) * kTopK + size_t(j)] = tok[size_t(i) * kTopK + size_t(j)];
                    out.q_p[size_t(i) * kTopK + size_t(j)] = (j == bj) ? 1.0f : 0.0f;
                }
            }
        }
        const int32_t tk = tok[size_t(i) * kTopK + size_t(pick)];
        out.tok[size_t(i)] = tk;
        out.prob[size_t(i)] = z > 0.0f ? (1.0f / z) : 0.0f;
        prev = (tk >= 0 && int64_t(tk) < vocab_size) ? tk : 0;
    }
    return out;
}

int test_select_kernels_parity(g::Stream s) {
    int bad = 0;
    constexpr int kRank = 256;
    constexpr int kTopK = p::DFlash2Drafter::kTopK;
    constexpr int kMaxDrafts = p::DFlash2Drafter::kMaxDrafts;
    constexpr int kQTotal = kMaxDrafts * kTopK;
    constexpr int kGuard = 16;
    constexpr int64_t kVocab = 128;

    std::mt19937 rng(202607);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    std::vector<float> hp(size_t(kMaxDrafts) * kRank);
    std::vector<float> unary(size_t(kMaxDrafts) * kTopK);
    std::vector<int32_t> tok(size_t(kMaxDrafts) * kTopK);
    for (float& x : hp) x = dist(rng);
    for (int r = 0; r < kMaxDrafts; ++r) {
        for (int j = 0; j < kTopK; ++j) {
            unary[size_t(r) * kTopK + size_t(j)] = 1.4f - 0.14f * float(j) + 0.07f * dist(rng);
            tok[size_t(r) * kTopK + size_t(j)] = int32_t((r * 19 + j * 7 + 5) % int(kVocab));
        }
    }

    std::vector<uint16_t> pred_bf16(size_t(kVocab) * kRank);
    std::vector<uint16_t> succ_bf16(size_t(kVocab) * kRank);
    for (auto& h : pred_bf16) h = f32_to_bf16(dist(rng) * 0.45f);
    for (auto& h : succ_bf16) h = f32_to_bf16(dist(rng) * 0.45f);

    const size_t q4_row_b = size_t(kRank >> 5) * 18u;
    std::vector<uint8_t> pred_q4(size_t(kVocab) * q4_row_b);
    std::vector<uint8_t> succ_q4(size_t(kVocab) * q4_row_b);
    auto fill_q4 = [&](std::vector<uint8_t>& buf, int salt) {
        for (int64_t v = 0; v < kVocab; ++v) {
            for (int b = 0; b < (kRank >> 5); ++b) {
                uint8_t* blk = buf.data() + size_t(v) * q4_row_b + size_t(b) * 18u;
                uint16_t dh = strata::quant::fp32_to_fp16(0.004f + 0.001f * float((v + b + salt) % 5));
                std::memcpy(blk, &dh, 2);
                for (int k = 0; k < 16; ++k) {
                    const uint8_t lo = uint8_t((v * 3 + b * 5 + k * 7 + salt) & 15);
                    const uint8_t hi = uint8_t((v * 5 + b * 3 + k * 11 + 1 + salt) & 15);
                    blk[2 + k] = uint8_t(lo | (hi << 4));
                }
            }
        }
    };
    fill_q4(pred_q4, 0);
    fill_q4(succ_q4, 3);

    Buffer d_hp(hp), d_unary(unary), d_tok(tok.size() * sizeof(int32_t));
    d_tok.put(tok.data(), tok.size() * sizeof(int32_t));
    Buffer d_pbf(pred_bf16.size() * 2u), d_sbf(succ_bf16.size() * 2u);
    d_pbf.put(pred_bf16.data(), pred_bf16.size() * 2u);
    d_sbf.put(succ_bf16.data(), succ_bf16.size() * 2u);
    Buffer d_pq4(pred_q4.size()), d_sq4(succ_q4.size());
    d_pq4.put(pred_q4.data(), pred_q4.size());
    d_sq4.put(succ_q4.data(), succ_q4.size());
    int32_t anchor = 23;
    Buffer d_anc(sizeof(int32_t));
    d_anc.put(&anchor, sizeof(int32_t));
    Buffer d_out_tok(16u * sizeof(int32_t)), d_out_prob(16u * sizeof(float));
    Buffer d_out_tree(sizeof(p::PolyTreeSpec)), d_out_tree16(sizeof(p::PolyTreeSpec16));
    Buffer d_draw_meta(5u * sizeof(int32_t));
    // Allocate extra guard tail after out_q_ids / out_q_p to catch any overflow past kMaxDrafts * kTopK.
    Buffer d_q_ids(size_t(kQTotal + kGuard) * sizeof(int32_t));
    Buffer d_q_p(size_t(kQTotal + kGuard) * sizeof(float));

    const int32_t kCanaryId = 0x5a5a1234;
    const float kCanaryP = -77.25f;
    auto reset_outputs = [&]() {
        std::vector<int32_t> zt(16, 0x11111111);
        std::vector<float> zp(16, -9.0f);
        std::vector<int32_t> ci(size_t(kQTotal + kGuard), kCanaryId);
        std::vector<float> cp(size_t(kQTotal + kGuard), kCanaryP);
        d_out_tok.put(zt.data(), zt.size() * sizeof(int32_t));
        d_out_prob.put(zp.data(), zp.size() * sizeof(float));
        d_q_ids.put(ci.data(), ci.size() * sizeof(int32_t));
        d_q_p.put(cp.data(), cp.size() * sizeof(float));
    };

    const float out_mult = 1.0f;
    const float softcap = 30.0f;

    for (int cb_q4 = 0; cb_q4 <= 1; ++cb_q4) {
        const void* pred_p = cb_q4 ? d_pq4.ptr : d_pbf.ptr;
        const void* succ_p = cb_q4 ? d_sq4.ptr : d_sbf.ptr;
        const char* cb_lbl = cb_q4 ? "q4" : "bf16";

        // ---- Case 1: T == 0.0f (draw_meta == nullptr vs draw_meta[0] == 0.0f) ----
        {
            const auto ref_greedy = cpu_df2_select_linear(
                cb_q4 != 0, hp, unary, tok, pred_bf16, succ_bf16, pred_q4, succ_q4,
                anchor, kVocab, kRank, kMaxDrafts, out_mult, softcap, 0.0f, 0, 0);

            int32_t dm0[5];
            pack_draw_meta(dm0, 0.0f, 0xdeadbeefcafebabeull, 999ull);
            d_draw_meta.put(dm0, sizeof(dm0));

            // 1a) df2_select: nullptr vs draw_temp=0 vs CPU greedy
            reset_outputs();
            p::metal_detail::dispatch_df2_select_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                kVocab, kRank, kMaxDrafts, out_mult, softcap, s, nullptr, nullptr, nullptr);
            ck(g::stream_synchronize(s));
            auto null_tok = d_out_tok.read<int32_t>(kMaxDrafts);
            auto null_prob = d_out_prob.read<float>(kMaxDrafts);

            reset_outputs();
            p::metal_detail::dispatch_df2_select_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                kVocab, kRank, kMaxDrafts, out_mult, softcap, s,
                d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
            ck(g::stream_synchronize(s));
            auto t0_tok = d_out_tok.read<int32_t>(kMaxDrafts);
            auto t0_prob = d_out_prob.read<float>(kMaxDrafts);
            auto t0_qids = d_q_ids.read<int32_t>(kQTotal + kGuard);
            auto t0_qp = d_q_p.read<float>(kQTotal + kGuard);

            if (null_tok != ref_greedy.tok || t0_tok != null_tok ||
                std::memcmp(t0_prob.data(), null_prob.data(), size_t(kMaxDrafts) * sizeof(float)) != 0) {
                std::printf("FAIL select_%s T=0 bit-exact mismatch\n", cb_lbl);
                ++bad;
            }
            bad += compare(t0_prob, ref_greedy.prob, cb_q4 ? "select_q4 T=0 prob" : "select_bf16 T=0 prob", 1e-5f);
            for (int k = 0; k < kQTotal + kGuard; ++k) {
                if (t0_qids[size_t(k)] != kCanaryId || t0_qp[size_t(k)] != kCanaryP) {
                    std::printf("FAIL select_%s T=0 unexpectedly wrote q buffer at %d\n", cb_lbl, k);
                    ++bad;
                    break;
                }
            }

            // 1b) df2_select_tree: nullptr vs draw_temp=0 (branching tree untouched bit-for-bit!)
            reset_outputs();
            p::metal_detail::dispatch_df2_select_tree_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                d_out_tree.as<p::PolyTreeSpec>(), kVocab, kRank, kMaxDrafts, 4,
                out_mult, softcap, 1.0f, 0.96f, s, nullptr, nullptr, nullptr);
            ck(g::stream_synchronize(s));
            auto tr_null_tok = d_out_tok.read<int32_t>(kMaxDrafts);
            auto tr_null_prob = d_out_prob.read<float>(kMaxDrafts);
            auto tr_null_spec = d_out_tree.read<p::PolyTreeSpec>(1)[0];

            reset_outputs();
            p::metal_detail::dispatch_df2_select_tree_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                d_out_tree.as<p::PolyTreeSpec>(), kVocab, kRank, kMaxDrafts, 4,
                out_mult, softcap, 1.0f, 0.96f, s,
                d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
            ck(g::stream_synchronize(s));
            auto tr_t0_tok = d_out_tok.read<int32_t>(kMaxDrafts);
            auto tr_t0_prob = d_out_prob.read<float>(kMaxDrafts);
            auto tr_t0_spec = d_out_tree.read<p::PolyTreeSpec>(1)[0];
            if (tr_t0_tok != tr_null_tok ||
                std::memcmp(tr_t0_prob.data(), tr_null_prob.data(), size_t(kMaxDrafts) * sizeof(float)) != 0 ||
                std::memcmp(&tr_t0_spec, &tr_null_spec, sizeof(p::PolyTreeSpec)) != 0) {
                std::printf("FAIL select_tree_%s T=0 bit-exact mismatch\n", cb_lbl);
                ++bad;
            }

            // 1c) df2_select_tree16: nullptr vs draw_temp=0 (branching tree16 untouched bit-for-bit!)
            reset_outputs();
            p::metal_detail::dispatch_df2_select_tree16_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                d_out_tree16.as<p::PolyTreeSpec16>(), kVocab, kRank, kMaxDrafts, 3, 12,
                out_mult, softcap, 1.0f, 0.96f, s, nullptr, nullptr, nullptr);
            ck(g::stream_synchronize(s));
            auto t16_null_tok = d_out_tok.read<int32_t>(16);
            auto t16_null_prob = d_out_prob.read<float>(16);
            auto t16_null_spec = d_out_tree16.read<p::PolyTreeSpec16>(1)[0];

            reset_outputs();
            p::metal_detail::dispatch_df2_select_tree16_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                d_out_tree16.as<p::PolyTreeSpec16>(), kVocab, kRank, kMaxDrafts, 3, 12,
                out_mult, softcap, 1.0f, 0.96f, s,
                d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
            ck(g::stream_synchronize(s));
            auto t16_t0_tok = d_out_tok.read<int32_t>(16);
            auto t16_t0_prob = d_out_prob.read<float>(16);
            auto t16_t0_spec = d_out_tree16.read<p::PolyTreeSpec16>(1)[0];
            if (t16_t0_tok != t16_null_tok ||
                std::memcmp(t16_t0_prob.data(), t16_null_prob.data(), 16u * sizeof(float)) != 0 ||
                std::memcmp(&t16_t0_spec, &t16_null_spec, sizeof(p::PolyTreeSpec16)) != 0) {
                std::printf("FAIL select_tree16_%s T=0 bit-exact mismatch\n", cb_lbl);
                ++bad;
            }

            // 1d) df2_select_tree16_fast: nullptr vs draw_temp=0 (branching tree16 untouched bit-for-bit!)
            reset_outputs();
            p::metal_detail::dispatch_df2_select_tree16_fast_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                d_out_tree16.as<p::PolyTreeSpec16>(), kVocab, kRank, kMaxDrafts, 3, 12,
                out_mult, softcap, 1.0f, 0.96f, s, nullptr, nullptr, nullptr);
            ck(g::stream_synchronize(s));
            auto t16f_null_tok = d_out_tok.read<int32_t>(16);
            auto t16f_null_prob = d_out_prob.read<float>(16);
            auto t16f_null_spec = d_out_tree16.read<p::PolyTreeSpec16>(1)[0];

            reset_outputs();
            p::metal_detail::dispatch_df2_select_tree16_fast_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                d_out_tree16.as<p::PolyTreeSpec16>(), kVocab, kRank, kMaxDrafts, 3, 12,
                out_mult, softcap, 1.0f, 0.96f, s,
                d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
            ck(g::stream_synchronize(s));
            auto t16f_t0_tok = d_out_tok.read<int32_t>(16);
            auto t16f_t0_prob = d_out_prob.read<float>(16);
            auto t16f_t0_spec = d_out_tree16.read<p::PolyTreeSpec16>(1)[0];
            auto t16f_t0_qids = d_q_ids.read<int32_t>(kQTotal + kGuard);
            auto t16f_t0_qp = d_q_p.read<float>(kQTotal + kGuard);
            if (t16f_t0_tok != t16f_null_tok ||
                std::memcmp(t16f_t0_prob.data(), t16f_null_prob.data(), 16u * sizeof(float)) != 0 ||
                std::memcmp(&t16f_t0_spec, &t16f_null_spec, sizeof(p::PolyTreeSpec16)) != 0) {
                std::printf("FAIL select_tree16_fast_%s T=0 bit-exact mismatch\n", cb_lbl);
                ++bad;
            }
            for (int k = 0; k < kQTotal + kGuard; ++k) {
                if (t16f_t0_qids[size_t(k)] != kCanaryId || t16f_t0_qp[size_t(k)] != kCanaryP) {
                    std::printf("FAIL select_tree16_fast_%s T=0 unexpectedly wrote q buffer at %d\n", cb_lbl, k);
                    ++bad;
                    break;
                }
            }
        }

        // ---- Case 2: T > 0 (0.4f, 1.0f) across select, select_tree, select_tree16 ----
        const float temps[2] = {0.4f, 1.0f};
        const uint64_t seeds[2] = {0x9e3779b97f4a7c15ull, 0x0123456789abcdefull};
        const uint64_t ctrs[2] = {0x100000005ull, 77ull};

        for (int ti = 0; ti < 2; ++ti) {
            const float draw_temp = temps[ti];
            const uint64_t seed = seeds[ti];
            const uint64_t ctr = ctrs[ti];
            int32_t dm[5];
            pack_draw_meta(dm, draw_temp, seed, ctr);
            d_draw_meta.put(dm, sizeof(dm));

            const auto ref = cpu_df2_select_linear(
                cb_q4 != 0, hp, unary, tok, pred_bf16, succ_bf16, pred_q4, succ_q4,
                anchor, kVocab, kRank, kMaxDrafts, out_mult, softcap, draw_temp, seed, ctr);

            auto check_linear_q = [&](const char* kname, int expect_rows,
                                      const std::vector<int32_t>& got_tok,
                                      const std::vector<float>& got_prob,
                                      const std::vector<int32_t>& got_qids,
                                      const std::vector<float>& got_qp) {
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "%s_%s T=%.1f", kname, cb_lbl, draw_temp);
                for (int r = 0; r < expect_rows; ++r) {
                    if (got_tok[size_t(r)] != ref.tok[size_t(r)]) {
                        std::printf("FAIL %s row %d: tok=%d expect=%d\n", lbl, r,
                                    got_tok[size_t(r)], ref.tok[size_t(r)]);
                        ++bad;
                    }
                    if (std::fabs(got_prob[size_t(r)] - ref.prob[size_t(r)]) > 1e-5f) {
                        std::printf("FAIL %s row %d: prob=%.7f expect=%.7f\n", lbl, r,
                                    got_prob[size_t(r)], ref.prob[size_t(r)]);
                        ++bad;
                    }
                    float sum_p = 0.0f;
                    for (int j = 0; j < kTopK; ++j) {
                        const size_t idx = size_t(r) * kTopK + size_t(j);
                        if (got_qids[idx] != ref.q_ids[idx]) {
                            std::printf("FAIL %s row %d j %d: q_id=%d expect=%d\n", lbl, r, j,
                                        got_qids[idx], ref.q_ids[idx]);
                            ++bad;
                        }
                        if (std::fabs(got_qp[idx] - ref.q_p[idx]) > 1e-5f || !std::isfinite(got_qp[idx])) {
                            std::printf("FAIL %s row %d j %d: q_p=%.7f expect=%.7f\n", lbl, r, j,
                                        got_qp[idx], ref.q_p[idx]);
                            ++bad;
                        }
                        sum_p += got_qp[idx];
                    }
                    if (std::fabs(sum_p - 1.0f) > 1e-5f) {
                        std::printf("FAIL %s row %d: sum(q_p)=%.7f != 1.0\n", lbl, r, sum_p);
                        ++bad;
                    }
                }
                // Guard tail past expect_rows * kTopK must remain untouched!
                for (int k = expect_rows * kTopK; k < kQTotal + kGuard; ++k) {
                    if (got_qids[size_t(k)] != kCanaryId || got_qp[size_t(k)] != kCanaryP) {
                        std::printf("FAIL %s: wrote past expect_rows=%d at idx=%d\n", lbl, expect_rows, k);
                        ++bad;
                        break;
                    }
                }
            };

            // 2a) df2_select
            reset_outputs();
            p::metal_detail::dispatch_df2_select_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                kVocab, kRank, kMaxDrafts, out_mult, softcap, s,
                d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
            ck(g::stream_synchronize(s));
            check_linear_q("select", kMaxDrafts,
                           d_out_tok.read<int32_t>(kMaxDrafts), d_out_prob.read<float>(kMaxDrafts),
                           d_q_ids.read<int32_t>(kQTotal + kGuard), d_q_p.read<float>(kQTotal + kGuard));

            // 2b) df2_select_tree (must fall back to linear PolyTreeSpec + identical stochastic draw)
            reset_outputs();
            p::metal_detail::dispatch_df2_select_tree_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                d_out_tree.as<p::PolyTreeSpec>(), kVocab, kRank, kMaxDrafts, 4,
                out_mult, softcap, 1.0f, 0.96f, s,
                d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
            ck(g::stream_synchronize(s));
            check_linear_q("select_tree", kMaxDrafts,
                           d_out_tok.read<int32_t>(kMaxDrafts), d_out_prob.read<float>(kMaxDrafts),
                           d_q_ids.read<int32_t>(kQTotal + kGuard), d_q_p.read<float>(kQTotal + kGuard));
            {
                p::PolyTreeSpec got_tree = d_out_tree.read<p::PolyTreeSpec>(1)[0];
                p::PolyTreeSpec ref_tree{};
                p::fill_linear_poly_tree(ref_tree, kMaxDrafts + 1);
                if (std::memcmp(&got_tree, &ref_tree, sizeof(p::PolyTreeSpec)) != 0) {
                    std::printf("FAIL select_tree_%s T=%.1f did not emit linear PolyTreeSpec\n", cb_lbl, draw_temp);
                    ++bad;
                }
            }

            // 2c) df2_select_tree16 with target_nodes = 16 (lin_rows capped at 7, zero overflow past 7*16!)
            reset_outputs();
            p::metal_detail::dispatch_df2_select_tree16_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                d_out_tree16.as<p::PolyTreeSpec16>(), kVocab, kRank, kMaxDrafts, 3, 16,
                out_mult, softcap, 1.0f, 0.96f, s,
                d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
            ck(g::stream_synchronize(s));
            auto got16_tok = d_out_tok.read<int32_t>(16);
            auto got16_prob = d_out_prob.read<float>(16);
            check_linear_q("select_tree16_n16", kMaxDrafts, got16_tok, got16_prob,
                           d_q_ids.read<int32_t>(kQTotal + kGuard), d_q_p.read<float>(kQTotal + kGuard));
            for (int r = kMaxDrafts; r < 16; ++r) {
                if (got16_tok[size_t(r)] != 0 || got16_prob[size_t(r)] != 0.0f) {
                    std::printf("FAIL select_tree16_%s T=%.1f tail[%d] not zeroed\n", cb_lbl, draw_temp, r);
                    ++bad;
                }
            }
            {
                p::PolyTreeSpec16 got_tree16 = d_out_tree16.read<p::PolyTreeSpec16>(1)[0];
                p::PolyTreeSpec16 ref_tree16{};
                p::fill_linear_poly_tree16(&ref_tree16, kMaxDrafts + 1);
                if (std::memcmp(&got_tree16, &ref_tree16, sizeof(p::PolyTreeSpec16)) != 0) {
                    std::printf("FAIL select_tree16_%s T=%.1f did not emit linear PolyTreeSpec16\n", cb_lbl, draw_temp);
                    ++bad;
                }
            }

            // 2d) df2_select_tree16 with target_nodes = 5 (lin_rows = 4 < rows = 7)
            reset_outputs();
            p::metal_detail::dispatch_df2_select_tree16_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                d_out_tree16.as<p::PolyTreeSpec16>(), kVocab, kRank, kMaxDrafts, 3, 5,
                out_mult, softcap, 1.0f, 0.96f, s,
                d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
            ck(g::stream_synchronize(s));
            check_linear_q("select_tree16_n5", 4,
                           d_out_tok.read<int32_t>(16), d_out_prob.read<float>(16),
                           d_q_ids.read<int32_t>(kQTotal + kGuard), d_q_p.read<float>(kQTotal + kGuard));
            {
                p::PolyTreeSpec16 got_tree16 = d_out_tree16.read<p::PolyTreeSpec16>(1)[0];
                p::PolyTreeSpec16 ref_tree16{};
                p::fill_linear_poly_tree16(&ref_tree16, 5);
                if (std::memcmp(&got_tree16, &ref_tree16, sizeof(p::PolyTreeSpec16)) != 0) {
                    std::printf("FAIL select_tree16_%s n=5 T=%.1f linear tree16 mismatch\n", cb_lbl, draw_temp);
                    ++bad;
                }
            }

            // 2e) df2_select_tree16_fast with target_nodes = 16 (lin_rows capped at 7, zero overflow)
            reset_outputs();
            p::metal_detail::dispatch_df2_select_tree16_fast_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                d_out_tree16.as<p::PolyTreeSpec16>(), kVocab, kRank, kMaxDrafts, 3, 16,
                out_mult, softcap, 1.0f, 0.96f, s,
                d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
            ck(g::stream_synchronize(s));
            auto got16f_tok = d_out_tok.read<int32_t>(16);
            auto got16f_prob = d_out_prob.read<float>(16);
            check_linear_q("select_tree16_fast_n16", kMaxDrafts, got16f_tok, got16f_prob,
                           d_q_ids.read<int32_t>(kQTotal + kGuard), d_q_p.read<float>(kQTotal + kGuard));
            for (int r = kMaxDrafts; r < 16; ++r) {
                if (got16f_tok[size_t(r)] != 0 || got16f_prob[size_t(r)] != 0.0f) {
                    std::printf("FAIL select_tree16_fast_%s T=%.1f tail[%d] not zeroed\n", cb_lbl, draw_temp, r);
                    ++bad;
                }
            }
            {
                p::PolyTreeSpec16 got_tree16 = d_out_tree16.read<p::PolyTreeSpec16>(1)[0];
                p::PolyTreeSpec16 ref_tree16{};
                p::fill_linear_poly_tree16(&ref_tree16, kMaxDrafts + 1);
                if (std::memcmp(&got_tree16, &ref_tree16, sizeof(p::PolyTreeSpec16)) != 0) {
                    std::printf("FAIL select_tree16_fast_%s T=%.1f did not emit linear PolyTreeSpec16\n", cb_lbl, draw_temp);
                    ++bad;
                }
            }

            // 2f) df2_select_tree16_fast with target_nodes = 5 (lin_rows = 4 < rows = 7)
            reset_outputs();
            p::metal_detail::dispatch_df2_select_tree16_fast_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                d_out_tree16.as<p::PolyTreeSpec16>(), kVocab, kRank, kMaxDrafts, 3, 5,
                out_mult, softcap, 1.0f, 0.96f, s,
                d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
            ck(g::stream_synchronize(s));
            check_linear_q("select_tree16_fast_n5", 4,
                           d_out_tok.read<int32_t>(16), d_out_prob.read<float>(16),
                           d_q_ids.read<int32_t>(kQTotal + kGuard), d_q_p.read<float>(kQTotal + kGuard));
            {
                p::PolyTreeSpec16 got_tree16 = d_out_tree16.read<p::PolyTreeSpec16>(1)[0];
                p::PolyTreeSpec16 ref_tree16{};
                p::fill_linear_poly_tree16(&ref_tree16, 5);
                if (std::memcmp(&got_tree16, &ref_tree16, sizeof(p::PolyTreeSpec16)) != 0) {
                    std::printf("FAIL select_tree16_fast_%s n=5 T=%.1f linear tree16 mismatch\n", cb_lbl, draw_temp);
                    ++bad;
                }
            }
        }

        // ---- Case 3: Determinism (same seed) & Diversity (across 16 seeds) ----
        {
            std::vector<std::vector<int32_t>> unique_seqs;
            for (uint64_t si = 0; si < 16; ++si) {
                const uint64_t seed = 0xfeedface00000001ull + si * 0x100000003ull;
                const uint64_t ctr = 17ull + si * 8ull;
                int32_t dm[5];
                pack_draw_meta(dm, 1.0f, seed, ctr);
                d_draw_meta.put(dm, sizeof(dm));

                p::metal_detail::dispatch_df2_select_test(
                    cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                    d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                    kVocab, kRank, kMaxDrafts, out_mult, softcap, s,
                    d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
                ck(g::stream_synchronize(s));
                auto run1 = d_out_tok.read<int32_t>(kMaxDrafts);

                // Re-run identical seed/counter -> must be bit-identical
                p::metal_detail::dispatch_df2_select_test(
                    cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                    d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                    kVocab, kRank, kMaxDrafts, out_mult, softcap, s,
                    d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
                ck(g::stream_synchronize(s));
                auto run2 = d_out_tok.read<int32_t>(kMaxDrafts);
                const auto ref_s = cpu_df2_select_linear(
                    cb_q4 != 0, hp, unary, tok, pred_bf16, succ_bf16, pred_q4, succ_q4,
                    anchor, kVocab, kRank, kMaxDrafts, out_mult, softcap, 1.0f, seed, ctr);

                if (run1 != run2 || run1 != ref_s.tok) {
                    std::printf("FAIL select_%s seed %llu determinism/CPU mismatch\n",
                                cb_lbl, (unsigned long long) si);
                    ++bad;
                }
                if (std::find(unique_seqs.begin(), unique_seqs.end(), run1) == unique_seqs.end()) {
                    unique_seqs.push_back(run1);
                }
            }
            if (unique_seqs.size() < 4) {
                std::printf("FAIL select_%s insufficient seed diversity: %zu unique sequences\n",
                            cb_lbl, unique_seqs.size());
                ++bad;
            }
        }

        // ---- Case 4: All -INF (zt == 0.0f) one-hot fallback ----
        {
            std::vector<int32_t> bad_tok(size_t(kMaxDrafts) * kTopK);
            for (int r = 0; r < kMaxDrafts; ++r) {
                for (int j = 0; j < kTopK; ++j) {
                    // All out-of-range; put smallest id at j == (r + 3) % 16 so tie-break picks non-zero bj!
                    bad_tok[size_t(r) * kTopK + size_t(j)] = (j == ((r + 3) % kTopK)) ? -50 : -1;
                }
            }
            Buffer d_bad_tok(bad_tok.size() * sizeof(int32_t));
            d_bad_tok.put(bad_tok.data(), bad_tok.size() * sizeof(int32_t));

            int32_t dm[5];
            pack_draw_meta(dm, 0.8f, 42ull, 100ull);
            d_draw_meta.put(dm, sizeof(dm));

            const auto ref_inf = cpu_df2_select_linear(
                cb_q4 != 0, hp, unary, bad_tok, pred_bf16, succ_bf16, pred_q4, succ_q4,
                anchor, kVocab, kRank, kMaxDrafts, out_mult, softcap, 0.8f, 42ull, 100ull);

            auto check_inf = [&](const char* kname) {
                auto gt = d_out_tok.read<int32_t>(kMaxDrafts);
                auto gp = d_out_prob.read<float>(kMaxDrafts);
                auto gqi = d_q_ids.read<int32_t>(kQTotal);
                auto gqp = d_q_p.read<float>(kQTotal);
                for (int r = 0; r < kMaxDrafts; ++r) {
                    const int expect_bj = (r + 3) % kTopK;
                    if (gt[size_t(r)] != ref_inf.tok[size_t(r)] || gp[size_t(r)] != 0.0f) {
                        std::printf("FAIL %s_%s all-inf row %d: tok=%d prob=%f\n",
                                    kname, cb_lbl, r, gt[size_t(r)], gp[size_t(r)]);
                        ++bad;
                    }
                    for (int j = 0; j < kTopK; ++j) {
                        const size_t idx = size_t(r) * kTopK + size_t(j);
                        const float ep = (j == expect_bj) ? 1.0f : 0.0f;
                        if (gqi[idx] != bad_tok[idx] || gqp[idx] != ep) {
                            std::printf("FAIL %s_%s all-inf row %d j %d: q=(%d, %f) expect=(%d, %f)\n",
                                        kname, cb_lbl, r, j, gqi[idx], gqp[idx], bad_tok[idx], ep);
                            ++bad;
                        }
                    }
                }
            };

            reset_outputs();
            p::metal_detail::dispatch_df2_select_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_bad_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                kVocab, kRank, kMaxDrafts, out_mult, softcap, s,
                d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
            ck(g::stream_synchronize(s));
            check_inf("select");

            reset_outputs();
            p::metal_detail::dispatch_df2_select_tree_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_bad_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                d_out_tree.as<p::PolyTreeSpec>(), kVocab, kRank, kMaxDrafts, 4,
                out_mult, softcap, 1.0f, 0.96f, s,
                d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
            ck(g::stream_synchronize(s));
            check_inf("select_tree");

            reset_outputs();
            p::metal_detail::dispatch_df2_select_tree16_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_bad_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                d_out_tree16.as<p::PolyTreeSpec16>(), kVocab, kRank, kMaxDrafts, 3, 12,
                out_mult, softcap, 1.0f, 0.96f, s,
                d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
            ck(g::stream_synchronize(s));
            check_inf("select_tree16");

            reset_outputs();
            p::metal_detail::dispatch_df2_select_tree16_fast_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_bad_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                d_out_tree16.as<p::PolyTreeSpec16>(), kVocab, kRank, kMaxDrafts, 3, 12,
                out_mult, softcap, 1.0f, 0.96f, s,
                d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
            ck(g::stream_synchronize(s));
            check_inf("select_tree16_fast");
        }
    }

    if (!bad) {
        std::printf("df2_draw_context_parity: kernel parity (bf16/q4 x select/tree/tree16/tree16_fast x T=0/0.4/1.0/all-inf) OK\n");
    }
    return bad;
}

void write_tiny_df2_model(const std::string& dir) {
    namespace fs = std::filesystem;
    fs::create_directories(dir);
    constexpr int N = 512, L = 1, NH = 4, NKV = 1, HD = 128, I = 512, V = 64, B = 8;
    constexpr int KS = 2, GRP = 16, RANK = 256;
    const std::vector<int> taps{0, 1};
    const int TAP_N = int(taps.size()) * N;
    const int HQ = NH * HD;
    const int KV = NKV * HD;
    const int DYN_R = 2 * KS * (N / GRP);

    struct StTensor {
        std::string name;
        std::vector<int64_t> shape;
        std::vector<uint16_t> bf16;
    };
    std::mt19937 rng(7771);
    auto make_t = [&](const std::string& name, const std::vector<int64_t>& shape, float scale, float bias) {
        int64_t nel = 1;
        for (int64_t d : shape) nel *= d;
        std::uniform_real_distribution<float> dist(-scale, scale);
        StTensor t;
        t.name = name;
        t.shape = shape;
        t.bf16.resize(size_t(nel));
        for (int64_t i = 0; i < nel; ++i) t.bf16[size_t(i)] = f32_to_bf16(bias + dist(rng));
        return t;
    };

    std::vector<StTensor> tensors;
    tensors.push_back(make_t("fc.weight", {N, TAP_N}, 0.05f, 0.0f));
    tensors.push_back(make_t("hidden_norm.weight", {N}, 0.1f, 1.0f));
    tensors.push_back(make_t("norm.weight", {N}, 0.1f, 1.0f));
    tensors.push_back(make_t("candidate_selector.hidden_projection.weight", {RANK, N}, 0.05f, 0.0f));
    tensors.push_back(make_t("candidate_selector.predecessor_codebook", {V, RANK}, 0.1f, 0.0f));
    tensors.push_back(make_t("candidate_selector.successor_codebook", {V, RANK}, 0.1f, 0.0f));
    for (int l = 0; l < L; ++l) {
        const std::string pf = "layers." + std::to_string(l) + ".";
        tensors.push_back(make_t(pf + "input_layernorm.weight", {N}, 0.1f, 1.0f));
        tensors.push_back(make_t(pf + "post_attention_layernorm.weight", {N}, 0.1f, 1.0f));
        tensors.push_back(make_t(pf + "self_attn.q_norm.weight", {HD}, 0.1f, 1.0f));
        tensors.push_back(make_t(pf + "self_attn.k_norm.weight", {HD}, 0.1f, 1.0f));
        tensors.push_back(make_t(pf + "attention_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f));
        tensors.push_back(make_t(pf + "mlp_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f));
        tensors.push_back(make_t(pf + "attention_conv.kernel_projection.weight", {DYN_R, N}, 0.05f, 0.0f));
        tensors.push_back(make_t(pf + "mlp_conv.kernel_projection.weight", {DYN_R, N}, 0.05f, 0.0f));
        tensors.push_back(make_t(pf + "self_attn.q_proj.weight", {HQ, N}, 0.05f, 0.0f));
        tensors.push_back(make_t(pf + "self_attn.k_proj.weight", {KV, N}, 0.05f, 0.0f));
        tensors.push_back(make_t(pf + "self_attn.v_proj.weight", {KV, N}, 0.05f, 0.0f));
        tensors.push_back(make_t(pf + "self_attn.o_proj.weight", {N, HQ}, 0.05f, 0.0f));
        tensors.push_back(make_t(pf + "mlp.gate_proj.weight", {I, N}, 0.05f, 0.0f));
        tensors.push_back(make_t(pf + "mlp.up_proj.weight", {I, N}, 0.05f, 0.0f));
        tensors.push_back(make_t(pf + "mlp.down_proj.weight", {N, I}, 0.05f, 0.0f));
    }

    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const uint64_t bytes = uint64_t(t.bf16.size()) * 2u;
        if (i) hdr << ",";
        hdr << "\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) hdr << (d ? "," : "") << t.shape[d];
        hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
        off += bytes;
    }
    hdr << "}";
    std::string hs = hdr.str();
    while ((8 + hs.size()) % 8 != 0) hs.push_back(' ');
    const uint64_t hlen = uint64_t(hs.size());
    {
        std::ofstream f(dir + "/model.safetensors", std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hs.data(), std::streamsize(hs.size()));
        for (const auto& t : tensors) {
            f.write(reinterpret_cast<const char*>(t.bf16.data()), std::streamsize(t.bf16.size() * 2u));
        }
    }

    std::ostringstream cfg;
    cfg << "{\n"
        << "  \"hidden_size\": " << N << ",\n"
        << "  \"vocab_size\": " << V << ",\n"
        << "  \"draft_vocab_size\": " << V << ",\n"
        << "  \"num_hidden_layers\": " << L << ",\n"
        << "  \"intermediate_size\": " << I << ",\n"
        << "  \"rms_norm_eps\": 1e-6,\n"
        << "  \"num_attention_heads\": " << NH << ",\n"
        << "  \"num_key_value_heads\": " << NKV << ",\n"
        << "  \"head_dim\": " << HD << ",\n"
        << "  \"is_causal\": true,\n"
        << "  \"sliding_window\": 2048,\n"
        << "  \"use_sliding_window\": true,\n"
        << "  \"rope_theta\": 10000000.0,\n"
        << "  \"block_size\": " << B << ",\n"
        << "  \"dflash_config\": {\n"
        << "    \"block_size\": " << B << ",\n"
        << "    \"target_layer_ids\": [0, 1],\n"
        << "    \"mask_token_id\": " << (V - 1) << ",\n"
        << "    \"conv_kernel_size\": " << KS << ",\n"
        << "    \"conv_group_size\": " << GRP << ",\n"
        << "    \"selector_rank\": " << RANK << ",\n"
        << "    \"selector_top_k\": 16,\n"
        << "    \"output_multiplier\": 1.0,\n"
        << "    \"final_logit_softcapping\": null\n"
        << "  }\n"
        << "}\n";
    std::ofstream cf(dir + "/config.json");
    cf << cfg.str();
}

int test_drafter_icb_and_lifecycle() {
    int bad = 0;
    struct DrawCtxReset {
        ~DrawCtxReset() { p::dflash2_draw_context().clear(); }
    } dctx_reset;

    namespace fs = std::filesystem;
    const std::string dir = (fs::temp_directory_path() /
                             ("strata_df2_draw_ctx_test_" + std::to_string(int(getpid())))).string();
    struct DirCleanup {
        std::string p;
        ~DirCleanup() {
            std::error_code ec;
            fs::remove_all(p, ec);
        }
    } cleanup{dir};
    write_tiny_df2_model(dir);

    constexpr int N = 512, V = 64, B = 8, nd = B - 1, TAP_N = 2 * N;
    constexpr int kTopK = p::DFlash2Drafter::kTopK;

    std::mt19937 rng(8881);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    std::vector<float> emb_h(size_t(V) * N), head_h(size_t(V) * N), taps_h(size_t(4) * TAP_N);
    for (float& x : emb_h) x = dist(rng);
    for (float& x : head_h) x = dist(rng);
    for (float& x : taps_h) x = dist(rng);

    Buffer d_emb(emb_h), d_head(head_h), d_taps(taps_h);

    p::DFlash2Drafter df2;
    p::DFlash2Drafter::LoadOptions opts;
    opts.quant = p::DFlash2Drafter::WeightQuant::kQ8_0;
    std::string err;
    if (!df2.load(dir, 0, err, opts) ||
        !df2.bind_device_embed(d_emb.ptr, 0u, V, err) ||
        !df2.bind_head(d_head.ptr, 0u, V, {}, err) ||
        !df2.context(d_taps.as(), 4, 0, err)) {
        std::printf("FAIL drafter setup: %s\n", err.c_str());
        return 1;
    }

    const int64_t pos0 = 4;
    const int32_t anchor = 11;
    std::vector<int32_t> greedy_tok(nd), stoch_graph_tok(nd), stoch_eager_tok(nd), back_t0_tok(nd);
    std::vector<float> greedy_prob(nd), stoch_graph_prob(nd), stoch_eager_prob(nd), back_t0_prob(nd);

    // 1) T=0 with graphs ON (captures ICB graph exec[0])
    df2.set_graphs_enabled(true);
    p::dflash2_draw_context().clear();
    if (!df2.draft(nullptr, 0, pos0, anchor, greedy_tok.data(), greedy_prob.data(), err)) {
        std::printf("FAIL draft T=0: %s\n", err.c_str());
        return 1;
    }
    const double cap_after_t0 = df2.ms_capture;
    if (p::dflash2_draw_context().valid) {
        std::printf("FAIL T=0 set dctx.valid=true\n");
        ++bad;
    }

    // 2) T=0.8 on SAME captured ICB graph -> zero re-capture, populates valid dctx
    {
        auto& dctx = p::dflash2_draw_context();
        dctx.clear();
        dctx.temperature = 0.8f;
        dctx.seed = 0x123456789abcdef0ull;
        dctx.counter = 64ull;
        if (!df2.draft(nullptr, 0, pos0, anchor, stoch_graph_tok.data(), stoch_graph_prob.data(), err)) {
            std::printf("FAIL draft T=0.8 (graph): %s\n", err.c_str());
            return 1;
        }
        if (df2.ms_capture != cap_after_t0) {
            std::printf("FAIL T=0.8 triggered graph re-capture (%.3f -> %.3f)\n", cap_after_t0, df2.ms_capture);
            ++bad;
        }
        if (!dctx.valid || dctx.pos != pos0 || dctx.anchor != anchor || dctx.n_drafts != nd || dctx.top_k != kTopK) {
            std::printf("FAIL T=0.8 bad dctx hdr: valid=%d pos=%lld anchor=%d nd=%d topk=%d\n",
                        int(dctx.valid), (long long) dctx.pos, dctx.anchor, dctx.n_drafts, dctx.top_k);
            ++bad;
        }
        for (int i = 0; i < nd; ++i) {
            float sum_p = 0.0f;
            bool found = false;
            for (int j = 0; j < kTopK; ++j) {
                const int32_t id = dctx.q_ids[i * kTopK + j];
                const float pr = dctx.q_p[i * kTopK + j];
                sum_p += pr;
                if (id == stoch_graph_tok[size_t(i)] && pr > 0.0f) found = true;
            }
            if (std::fabs(sum_p - 1.0f) > 1e-4f || !found) {
                std::printf("FAIL T=0.8 row %d: sum_p=%.6f found=%d\n", i, sum_p, int(found));
                ++bad;
            }
        }
    }
    const p::DFlash2DrawContext graph_dctx = p::dflash2_draw_context();

    // 3) Toggle back to T=0 on SAME captured ICB graph -> zero re-capture, bit-exact greedy!
    p::dflash2_draw_context().clear();
    if (!df2.draft(nullptr, 0, pos0, anchor, back_t0_tok.data(), back_t0_prob.data(), err)) {
        std::printf("FAIL draft back T=0: %s\n", err.c_str());
        return 1;
    }
    if (df2.ms_capture != cap_after_t0) {
        std::printf("FAIL back T=0 triggered graph re-capture\n");
        ++bad;
    }
    if (p::dflash2_draw_context().valid || back_t0_tok != greedy_tok ||
        std::memcmp(back_t0_prob.data(), greedy_prob.data(), size_t(nd) * sizeof(float)) != 0) {
        std::printf("FAIL back T=0 did not match initial greedy bit-exact\n");
        ++bad;
    }

    // 4) Eager (graphs OFF) at T=0.8 -> must match captured ICB graph bit-for-bit!
    df2.set_graphs_enabled(false);
    {
        auto& dctx = p::dflash2_draw_context();
        dctx.clear();
        dctx.temperature = 0.8f;
        dctx.seed = 0x123456789abcdef0ull;
        dctx.counter = 64ull;
        if (!df2.draft(nullptr, 0, pos0, anchor, stoch_eager_tok.data(), stoch_eager_prob.data(), err)) {
            std::printf("FAIL draft T=0.8 (eager): %s\n", err.c_str());
            return 1;
        }
        if (stoch_eager_tok != stoch_graph_tok ||
            std::memcmp(stoch_eager_prob.data(), stoch_graph_prob.data(), size_t(nd) * sizeof(float)) != 0 ||
            std::memcmp(dctx.q_ids, graph_dctx.q_ids, size_t(nd * kTopK) * sizeof(int32_t)) != 0 ||
            std::memcmp(dctx.q_p, graph_dctx.q_p, size_t(nd * kTopK) * sizeof(float)) != 0) {
            std::printf("FAIL graph ON vs eager OFF T=0.8 mismatch\n");
            ++bad;
        }
    }

    // 5) draft_chain() after T=0.8 must zero h_meta[19..23] and stay greedy!
    df2.set_graphs_enabled(true);
    {
        std::vector<int32_t> blk1_t(nd), chain_ref(nd), chain_after_t(nd);
        std::vector<float> blk1_p(nd), chain_ref_p(nd), chain_after_tp(nd);
        p::dflash2_draw_context().clear();
        if (!df2.draft(nullptr, 0, pos0, anchor, blk1_t.data(), blk1_p.data(), err) ||
            !df2.draft_chain(pos0 + nd, blk1_t[nd - 1], chain_ref.data(), chain_ref_p.data(), err)) {
            std::printf("FAIL draft_chain ref: %s\n", err.c_str());
            return 1;
        }
        auto& dctx = p::dflash2_draw_context();
        dctx.temperature = 0.9f;
        dctx.seed = 999ull;
        dctx.counter = 777ull;
        // Run Block 1 at T=0.9 (writes non-zero h_meta[19..23]), then draft_chain() with SAME Block 2 anchor
        std::vector<int32_t> blk1_s(nd);
        if (!df2.draft(nullptr, 0, pos0, anchor, blk1_s.data(), nullptr, err) ||
            !df2.draft_chain(pos0 + nd, blk1_t[nd - 1], chain_after_t.data(), chain_after_tp.data(), err)) {
            std::printf("FAIL draft_chain after T>0: %s\n", err.c_str());
            return 1;
        }
        if (chain_after_t != chain_ref) {
            std::printf("FAIL draft_chain inherited stale draw_meta from prior T>0 draft!\n");
            ++bad;
        }
    }

    // 6) draft_slot(slot != 0): Metal ICB graph capture/replay, Leviathan draw_context, tree16, CoW, and LRU eviction
    {
        auto& dctx = p::dflash2_draw_context();
        df2.set_graphs_enabled(true);
        if (!df2.copy_slot(0, 1, err)) {
            std::printf("FAIL 6: copy_slot(0, 1): %s\n", err.c_str());
            return 1;
        }

        // 6a) T=0.0f after slot=0 T=0.9f (without dctx.clear()) and NaN temperature:
        //     clears dctx.valid=false, matches slot=0 greedy bit-exact, captures ICB once, hits cache on 2nd call.
        {
            dctx.temperature = 0.9f;
            dctx.seed = 12345ull;
            dctx.counter = 67890ull;
            std::vector<int32_t> tmp(nd);
            if (!df2.draft(nullptr, 0, pos0, anchor, tmp.data(), nullptr, err) || !dctx.valid) {
                std::printf("FAIL 6a: slot 0 T=0.9 setup before draft_slot(1): %s\n", err.c_str());
                return 1;
            }
            // Switch only temperature to 0.0f without dctx.clear() (leaving valid=true, non-zero seed/counter)
            dctx.temperature = 0.0f;
            const double cap_before_s1 = df2.ms_capture;
            std::vector<int32_t> s1_t0_1(nd), s1_t0_2(nd), s1_nan(nd);
            std::vector<float> s1_p0_1(nd), s1_p0_2(nd), s1_pnan(nd);
            if (!df2.draft_slot(1, nullptr, 0, pos0, anchor, s1_t0_1.data(), s1_p0_1.data(), err)) {
                std::printf("FAIL 6a: draft_slot(1) T=0 after T=0.9: %s\n", err.c_str());
                return 1;
            }
            const double cap_after_s1 = df2.ms_capture;
            if (cap_after_s1 <= cap_before_s1) {
                std::printf("FAIL 6a: draft_slot(1) 1st call did not capture slot ICB (%.3f -> %.3f)\n",
                            cap_before_s1, cap_after_s1);
                ++bad;
            }
            if (dctx.valid || s1_t0_1 != greedy_tok ||
                std::memcmp(s1_p0_1.data(), greedy_prob.data(), size_t(nd) * sizeof(float)) != 0) {
                std::printf("FAIL 6a: draft_slot(1) T=0 diverged from slot=0 greedy or leaked dctx.valid=%d\n",
                            int(dctx.valid));
                ++bad;
            }
            // 2nd call (pass non-null dummy taps_dev with n_new=0 to verify taps key normalization) -> cache hit!
            if (!df2.draft_slot(1, d_taps.as(), 0, pos0, anchor, s1_t0_2.data(), s1_p0_2.data(), err)) {
                std::printf("FAIL 6a: draft_slot(1) 2nd call: %s\n", err.c_str());
                return 1;
            }
            if (df2.ms_capture != cap_after_s1 || dctx.valid || s1_t0_2 != greedy_tok ||
                std::memcmp(s1_p0_2.data(), greedy_prob.data(), size_t(nd) * sizeof(float)) != 0) {
                std::printf("FAIL 6a: draft_slot(1) 2nd call missed ICB cache or diverged (cap %.3f -> %.3f)\n",
                            cap_after_s1, df2.ms_capture);
                ++bad;
            }
            // NaN temperature must sanitize to 0, clear dctx.valid, stay greedy, and hit the same ICB cache!
            dctx.temperature = std::numeric_limits<float>::quiet_NaN();
            dctx.seed = 0x55555555ull;
            dctx.counter = 77ull;
            dctx.valid = true;
            if (!df2.draft_slot(1, nullptr, 0, pos0, anchor, s1_nan.data(), s1_pnan.data(), err)) {
                std::printf("FAIL 6a: draft_slot(1) NaN temperature: %s\n", err.c_str());
                return 1;
            }
            if (df2.ms_capture != cap_after_s1 || dctx.valid || s1_nan != greedy_tok ||
                std::memcmp(s1_pnan.data(), greedy_prob.data(), size_t(nd) * sizeof(float)) != 0) {
                std::printf("FAIL 6a: draft_slot(1) NaN diverged, leaked dctx.valid=%d, or re-captured\n",
                            int(dctx.valid));
                ++bad;
            }
            // +INFINITY temperature must also sanitize to 0, clear dctx.valid, stay greedy, and hit the same ICB cache!
            std::vector<int32_t> s1_inf(nd);
            std::vector<float> s1_pinf(nd);
            dctx.temperature = std::numeric_limits<float>::infinity();
            dctx.seed = 0x66666666ull;
            dctx.counter = 88ull;
            dctx.valid = true;
            if (!df2.draft_slot(1, nullptr, 0, pos0, anchor, s1_inf.data(), s1_pinf.data(), err)) {
                std::printf("FAIL 6a: draft_slot(1) +Inf temperature: %s\n", err.c_str());
                return 1;
            }
            if (df2.ms_capture != cap_after_s1 || dctx.valid || s1_inf != greedy_tok ||
                std::memcmp(s1_pinf.data(), greedy_prob.data(), size_t(nd) * sizeof(float)) != 0) {
                std::printf("FAIL 6a: draft_slot(1) +Inf diverged, leaked dctx.valid=%d, or re-captured\n",
                            int(dctx.valid));
                ++bad;
            }

            // 6b) T=0.8f on draft_slot(1): populates valid dctx matching slot=0 bit-exact, zero re-capture
            //     across T=0 -> T=0.8 -> T=0, and bit-exact parity between graphs_on=true vs graphs_on=false.
            dctx.clear();
            dctx.temperature = 0.8f;
            dctx.seed = 0x123456789abcdef0ull;
            dctx.counter = 64ull;
            std::vector<int32_t> s1_st_tok(nd), s1_back_tok(nd), s1_eager_tok(nd);
            std::vector<float> s1_st_prob(nd), s1_back_prob(nd), s1_eager_prob(nd);
            if (!df2.draft_slot(1, nullptr, 0, pos0, anchor, s1_st_tok.data(), s1_st_prob.data(), err)) {
                std::printf("FAIL 6b: draft_slot(1) T=0.8 (graph): %s\n", err.c_str());
                return 1;
            }
            if (df2.ms_capture != cap_after_s1) {
                std::printf("FAIL 6b: draft_slot(1) T=0.8 triggered ICB re-capture (%.3f -> %.3f)\n",
                            cap_after_s1, df2.ms_capture);
                ++bad;
            }
            if (!dctx.valid || dctx.pos != pos0 || dctx.anchor != anchor ||
                dctx.n_drafts != nd || dctx.top_k != kTopK ||
                s1_st_tok != stoch_graph_tok ||
                std::memcmp(s1_st_prob.data(), stoch_graph_prob.data(), size_t(nd) * sizeof(float)) != 0 ||
                std::memcmp(dctx.q_ids, graph_dctx.q_ids, size_t(nd * kTopK) * sizeof(int32_t)) != 0 ||
                std::memcmp(dctx.q_p, graph_dctx.q_p, size_t(nd * kTopK) * sizeof(float)) != 0) {
                std::printf("FAIL 6b: draft_slot(1) T=0.8 dctx/draft mismatch vs slot=0 (valid=%d)\n",
                            int(dctx.valid));
                ++bad;
            }
            // Toggle back to T=0 on same cached ICB -> zero re-capture, bit-exact greedy!
            dctx.temperature = 0.0f;
            if (!df2.draft_slot(1, nullptr, 0, pos0, anchor, s1_back_tok.data(), s1_back_prob.data(), err)) {
                std::printf("FAIL 6b: draft_slot(1) back T=0: %s\n", err.c_str());
                return 1;
            }
            if (df2.ms_capture != cap_after_s1 || dctx.valid || s1_back_tok != greedy_tok ||
                std::memcmp(s1_back_prob.data(), greedy_prob.data(), size_t(nd) * sizeof(float)) != 0) {
                std::printf("FAIL 6b: draft_slot(1) back T=0 re-captured or diverged from greedy\n");
                ++bad;
            }
            // Eager (graphs_on=false) at T=0.8f -> bit-exact parity vs graph!
            df2.set_graphs_enabled(false);
            dctx.clear();
            dctx.temperature = 0.8f;
            dctx.seed = 0x123456789abcdef0ull;
            dctx.counter = 64ull;
            if (!df2.draft_slot(1, nullptr, 0, pos0, anchor, s1_eager_tok.data(), s1_eager_prob.data(), err)) {
                std::printf("FAIL 6b: draft_slot(1) T=0.8 (eager): %s\n", err.c_str());
                return 1;
            }
            if (!dctx.valid || dctx.pos != pos0 || dctx.anchor != anchor ||
                dctx.n_drafts != nd || dctx.top_k != kTopK ||
                s1_eager_tok != s1_st_tok ||
                std::memcmp(s1_eager_prob.data(), s1_st_prob.data(), size_t(nd) * sizeof(float)) != 0 ||
                std::memcmp(dctx.q_ids, graph_dctx.q_ids, size_t(nd * kTopK) * sizeof(int32_t)) != 0 ||
                std::memcmp(dctx.q_p, graph_dctx.q_p, size_t(nd * kTopK) * sizeof(float)) != 0) {
                std::printf("FAIL 6b: draft_slot(1) T=0.8 graph vs eager mismatch\n");
                ++bad;
            }
            df2.set_graphs_enabled(true);
        }

        // 6c) tree16_mode=true on draft_slot(1): T=0 branching tree matches slot=0 bit-exact + valid
        //     solo_selector_view(); T=0.8 falls back to linear with valid dctx matching slot=0 & zero re-capture.
        {
            df2.set_tree16_mode(true, 12, 2.0f, 0.96f, 3);
            dctx.clear();
            std::vector<int32_t> s0_t16_tok(15), s0_t16_st_tok(15), s1_t16_tok(15), s1_t16_st_tok(15), s1_t16_back_tok(15);
            std::vector<float> s0_t16_prob(15), s0_t16_st_prob(15), s1_t16_prob(15), s1_t16_st_prob(15), s1_t16_back_prob(15);
            if (!df2.draft(nullptr, 0, pos0, anchor, s0_t16_tok.data(), s0_t16_prob.data(), err) || !df2.last_tree16()) {
                std::printf("FAIL 6c: slot=0 tree16 T=0 ref: %s\n", err.c_str());
                return 1;
            }
            const p::PolyTreeSpec16 s0_t16_spec = *df2.last_tree16();
            if (s0_t16_spec.is_linear) {
                std::printf("FAIL 6c: slot=0 tree16 T=0 ref unexpectedly linear\n");
                ++bad;
            }
            dctx.clear();
            dctx.temperature = 0.8f;
            dctx.seed = 0x123456789abcdef0ull;
            dctx.counter = 64ull;
            if (!df2.draft(nullptr, 0, pos0, anchor, s0_t16_st_tok.data(), s0_t16_st_prob.data(), err) ||
                !df2.last_tree16()) {
                std::printf("FAIL 6c: slot=0 tree16 T=0.8 ref: %s\n", err.c_str());
                return 1;
            }
            const p::DFlash2DrawContext s0_t16_st_dctx = dctx;
            dctx.clear();
            const double cap_before_s1_t16 = df2.ms_capture;
            if (!df2.draft_slot(1, nullptr, 0, pos0, anchor, s1_t16_tok.data(), s1_t16_prob.data(), err) ||
                !df2.last_tree16()) {
                std::printf("FAIL 6c: draft_slot(1) tree16 T=0: %s\n", err.c_str());
                return 1;
            }
            const double cap_s1_t16 = df2.ms_capture;
            if (cap_s1_t16 <= cap_before_s1_t16) {
                std::printf("FAIL 6c: draft_slot(1) tree16 T=0 did not capture slot ICB (%.3f -> %.3f)\n",
                            cap_before_s1_t16, cap_s1_t16);
                ++bad;
            }
            const auto sv = df2.solo_selector_view();
            if (dctx.valid || df2.last_tree16()->is_linear ||
                s1_t16_tok != s0_t16_tok ||
                std::memcmp(s1_t16_prob.data(), s0_t16_prob.data(), 15u * sizeof(float)) != 0 ||
                std::memcmp(df2.last_tree16(), &s0_t16_spec, sizeof(p::PolyTreeSpec16)) != 0 ||
                sv.hsel == nullptr || sv.topval == nullptr || sv.toptok == nullptr || sv.ndraft != nd) {
                std::printf("FAIL 6c: draft_slot(1) tree16 T=0 mismatch or invalid solo_selector_view (hsel=%p)\n",
                            static_cast<const void*>(sv.hsel));
                ++bad;
            }
            dctx.clear();
            dctx.temperature = 0.8f;
            dctx.seed = 0x123456789abcdef0ull;
            dctx.counter = 64ull;
            if (!df2.draft_slot(1, nullptr, 0, pos0, anchor, s1_t16_st_tok.data(), s1_t16_st_prob.data(), err) ||
                !df2.last_tree16()) {
                std::printf("FAIL 6c: draft_slot(1) tree16 T=0.8: %s\n", err.c_str());
                return 1;
            }
            std::vector<int32_t> s1_t16_st_head(s1_t16_st_tok.begin(), s1_t16_st_tok.begin() + nd);
            if (df2.ms_capture != cap_s1_t16 || !df2.last_tree16()->is_linear ||
                df2.last_tree16()->n != uint8_t(nd + 1) || !dctx.valid ||
                dctx.pos != pos0 || dctx.anchor != anchor || dctx.n_drafts != nd || dctx.top_k != kTopK ||
                s1_t16_st_tok != s0_t16_st_tok || s1_t16_st_head != stoch_graph_tok ||
                std::memcmp(s1_t16_st_prob.data(), s0_t16_st_prob.data(), 15u * sizeof(float)) != 0 ||
                std::memcmp(dctx.q_ids, s0_t16_st_dctx.q_ids, size_t(nd * kTopK) * sizeof(int32_t)) != 0 ||
                std::memcmp(dctx.q_p, s0_t16_st_dctx.q_p, size_t(nd * kTopK) * sizeof(float)) != 0 ||
                std::memcmp(dctx.q_ids, graph_dctx.q_ids, size_t(nd * kTopK) * sizeof(int32_t)) != 0 ||
                std::memcmp(dctx.q_p, graph_dctx.q_p, size_t(nd * kTopK) * sizeof(float)) != 0) {
                std::printf("FAIL 6c: draft_slot(1) tree16 T=0.8 mismatch or re-captured (%.3f -> %.3f)\n",
                            cap_s1_t16, df2.ms_capture);
                ++bad;
            }
            dctx.temperature = 0.0f;
            if (!df2.draft_slot(1, nullptr, 0, pos0, anchor, s1_t16_back_tok.data(), s1_t16_back_prob.data(), err) ||
                !df2.last_tree16()) {
                std::printf("FAIL 6c: draft_slot(1) tree16 back T=0: %s\n", err.c_str());
                return 1;
            }
            if (df2.ms_capture != cap_s1_t16 || dctx.valid || s1_t16_back_tok != s0_t16_tok ||
                std::memcmp(s1_t16_back_prob.data(), s0_t16_prob.data(), 15u * sizeof(float)) != 0 ||
                std::memcmp(df2.last_tree16(), &s0_t16_spec, sizeof(p::PolyTreeSpec16)) != 0) {
                std::printf("FAIL 6c: draft_slot(1) tree16 back T=0 diverged or re-captured\n");
                ++bad;
            }
            df2.set_tree16_mode(false);

            // 6c-tree) Legacy tree_mode=true on draft_slot(1): T=0 branching tree matches slot=0 bit-exact;
            //          T=0.8 falls back to linear with valid dctx matching slot=0 & zero re-capture.
            df2.set_tree_mode(true, 2.0f, 0.96f, 4);
            dctx.clear();
            std::vector<int32_t> s0_tr_tok(nd), s0_tr_st_tok(nd), s1_tr_tok(nd), s1_tr_st_tok(nd), s1_tr_back_tok(nd);
            std::vector<float> s0_tr_prob(nd), s0_tr_st_prob(nd), s1_tr_prob(nd), s1_tr_st_prob(nd), s1_tr_back_prob(nd);
            if (!df2.draft(nullptr, 0, pos0, anchor, s0_tr_tok.data(), s0_tr_prob.data(), err) || !df2.last_tree()) {
                std::printf("FAIL 6c-tree: slot=0 tree T=0 ref: %s\n", err.c_str());
                return 1;
            }
            const p::PolyTreeSpec s0_tr_spec = *df2.last_tree();
            if (s0_tr_spec.is_linear) {
                std::printf("FAIL 6c-tree: slot=0 tree T=0 ref unexpectedly linear\n");
                ++bad;
            }
            dctx.clear();
            dctx.temperature = 0.8f;
            dctx.seed = 0x123456789abcdef0ull;
            dctx.counter = 64ull;
            if (!df2.draft(nullptr, 0, pos0, anchor, s0_tr_st_tok.data(), s0_tr_st_prob.data(), err) ||
                !df2.last_tree()) {
                std::printf("FAIL 6c-tree: slot=0 tree T=0.8 ref: %s\n", err.c_str());
                return 1;
            }
            const p::DFlash2DrawContext s0_tr_st_dctx = dctx;
            dctx.clear();
            const double cap_before_s1_tr = df2.ms_capture;
            if (!df2.draft_slot(1, nullptr, 0, pos0, anchor, s1_tr_tok.data(), s1_tr_prob.data(), err) ||
                !df2.last_tree()) {
                std::printf("FAIL 6c-tree: draft_slot(1) tree T=0: %s\n", err.c_str());
                return 1;
            }
            const double cap_s1_tr = df2.ms_capture;
            const auto sv_tr = df2.solo_selector_view();
            if (cap_s1_tr <= cap_before_s1_tr || dctx.valid || df2.last_tree()->is_linear ||
                s1_tr_tok != s0_tr_tok ||
                std::memcmp(s1_tr_prob.data(), s0_tr_prob.data(), size_t(nd) * sizeof(float)) != 0 ||
                std::memcmp(df2.last_tree(), &s0_tr_spec, sizeof(p::PolyTreeSpec)) != 0 ||
                sv_tr.hsel == nullptr || sv_tr.topval == nullptr || sv_tr.toptok == nullptr || sv_tr.ndraft != nd) {
                std::printf("FAIL 6c-tree: draft_slot(1) tree T=0 mismatch, missed capture, or bad view (%.3f -> %.3f)\n",
                            cap_before_s1_tr, cap_s1_tr);
                ++bad;
            }
            dctx.clear();
            dctx.temperature = 0.8f;
            dctx.seed = 0x123456789abcdef0ull;
            dctx.counter = 64ull;
            if (!df2.draft_slot(1, nullptr, 0, pos0, anchor, s1_tr_st_tok.data(), s1_tr_st_prob.data(), err) ||
                !df2.last_tree()) {
                std::printf("FAIL 6c-tree: draft_slot(1) tree T=0.8: %s\n", err.c_str());
                return 1;
            }
            if (df2.ms_capture != cap_s1_tr || !df2.last_tree()->is_linear || !dctx.valid ||
                dctx.pos != pos0 || dctx.anchor != anchor || dctx.n_drafts != nd || dctx.top_k != kTopK ||
                s1_tr_st_tok != s0_tr_st_tok || s1_tr_st_tok != stoch_graph_tok ||
                std::memcmp(s1_tr_st_prob.data(), s0_tr_st_prob.data(), size_t(nd) * sizeof(float)) != 0 ||
                std::memcmp(dctx.q_ids, s0_tr_st_dctx.q_ids, size_t(nd * kTopK) * sizeof(int32_t)) != 0 ||
                std::memcmp(dctx.q_p, s0_tr_st_dctx.q_p, size_t(nd * kTopK) * sizeof(float)) != 0 ||
                std::memcmp(dctx.q_ids, graph_dctx.q_ids, size_t(nd * kTopK) * sizeof(int32_t)) != 0 ||
                std::memcmp(dctx.q_p, graph_dctx.q_p, size_t(nd * kTopK) * sizeof(float)) != 0) {
                std::printf("FAIL 6c-tree: draft_slot(1) tree T=0.8 mismatch or re-captured (%.3f -> %.3f)\n",
                            cap_s1_tr, df2.ms_capture);
                ++bad;
            }
            dctx.temperature = 0.0f;
            if (!df2.draft_slot(1, nullptr, 0, pos0, anchor, s1_tr_back_tok.data(), s1_tr_back_prob.data(), err) ||
                !df2.last_tree()) {
                std::printf("FAIL 6c-tree: draft_slot(1) tree back T=0: %s\n", err.c_str());
                return 1;
            }
            if (df2.ms_capture != cap_s1_tr || dctx.valid || s1_tr_back_tok != s0_tr_tok ||
                std::memcmp(s1_tr_back_prob.data(), s0_tr_prob.data(), size_t(nd) * sizeof(float)) != 0 ||
                std::memcmp(df2.last_tree(), &s0_tr_spec, sizeof(p::PolyTreeSpec)) != 0) {
                std::printf("FAIL 6c-tree: draft_slot(1) tree back T=0 diverged or re-captured\n");
                ++bad;
            }
            df2.set_tree_mode(false);
        }

        // 6d) CoW-forked slot: copy_slot(0, 2) -> draft_slot(2, ...) materializes & matches slot=0 at T=0 & T=0.8
        {
            struct CowOverrideGuard {
                CowOverrideGuard() { p::metal_df2_ring_cow_set_override(1); }
                ~CowOverrideGuard() { p::metal_df2_ring_cow_set_override(-1); }
            } cow_guard;

            if (!df2.copy_slot(0, 2, err)) {
                std::printf("FAIL 6d: copy_slot(0, 2): %s\n", err.c_str());
                return 1;
            }
            if (p::metal_df2_ring_cow_enabled() && p::metal_detail::df2_kv_fp16_enabled()) {
                if (df2.debug_slot_cow_use_count(2) < 2 || df2.debug_slot_has_private_ring(2)) {
                    std::printf("FAIL 6d: expected CoW fork on slot 2 (use_count=%d has_priv=%d)\n",
                                df2.debug_slot_cow_use_count(2), int(df2.debug_slot_has_private_ring(2)));
                    ++bad;
                }
            }
            dctx.clear();
            std::vector<int32_t> s2_t0_tok(nd), s2_st_tok(nd);
            std::vector<float> s2_t0_prob(nd), s2_st_prob(nd);
            if (!df2.draft_slot(2, nullptr, 0, pos0, anchor, s2_t0_tok.data(), s2_t0_prob.data(), err)) {
                std::printf("FAIL 6d: draft_slot(2) T=0: %s\n", err.c_str());
                return 1;
            }
            const double cap_s2 = df2.ms_capture;
            if (df2.debug_slot_cow_use_count(2) != 0 || !df2.debug_slot_has_private_ring(2) ||
                dctx.valid || s2_t0_tok != greedy_tok ||
                std::memcmp(s2_t0_prob.data(), greedy_prob.data(), size_t(nd) * sizeof(float)) != 0) {
                std::printf("FAIL 6d: draft_slot(2) T=0 did not materialize CoW or diverged vs slot=0\n");
                ++bad;
            }
            dctx.clear();
            dctx.temperature = 0.8f;
            dctx.seed = 0x123456789abcdef0ull;
            dctx.counter = 64ull;
            if (!df2.draft_slot(2, nullptr, 0, pos0, anchor, s2_st_tok.data(), s2_st_prob.data(), err)) {
                std::printf("FAIL 6d: draft_slot(2) T=0.8: %s\n", err.c_str());
                return 1;
            }
            if (df2.ms_capture != cap_s2 || !dctx.valid ||
                dctx.pos != pos0 || dctx.anchor != anchor || dctx.n_drafts != nd || dctx.top_k != kTopK ||
                s2_st_tok != stoch_graph_tok ||
                std::memcmp(s2_st_prob.data(), stoch_graph_prob.data(), size_t(nd) * sizeof(float)) != 0 ||
                std::memcmp(dctx.q_ids, graph_dctx.q_ids, size_t(nd * kTopK) * sizeof(int32_t)) != 0 ||
                std::memcmp(dctx.q_p, graph_dctx.q_p, size_t(nd * kTopK) * sizeof(float)) != 0) {
                std::printf("FAIL 6d: draft_slot(2) T=0.8 diverged vs slot=0 or re-captured (%.3f -> %.3f)\n",
                            cap_s2, df2.ms_capture);
                ++bad;
            }
            // 2nd copy_slot(0, 2) CoW re-fork + epoch bump on already-owned slot 2 -> must re-materialize
            // cleanly and reuse the warm slot_graphs[] entry (bit-exact parity, ms_capture unchanged).
            if (!df2.copy_slot(0, 2, err)) {
                std::printf("FAIL 6d: 2nd copy_slot(0, 2): %s\n", err.c_str());
                return 1;
            }
            if (p::metal_df2_ring_cow_enabled() && p::metal_detail::df2_kv_fp16_enabled()) {
                if (df2.debug_slot_cow_use_count(2) < 2 || !df2.debug_slot_has_private_ring(2)) {
                    std::printf("FAIL 6d: expected CoW re-fork on owned slot 2 (use_count=%d has_priv=%d)\n",
                                df2.debug_slot_cow_use_count(2), int(df2.debug_slot_has_private_ring(2)));
                    ++bad;
                }
            }
            dctx.clear();
            std::vector<int32_t> s2_refork_t0(nd), s2_refork_st(nd);
            std::vector<float> s2_refork_p0(nd), s2_refork_pst(nd);
            if (!df2.draft_slot(2, nullptr, 0, pos0, anchor, s2_refork_t0.data(), s2_refork_p0.data(), err)) {
                std::printf("FAIL 6d: 2nd draft_slot(2) T=0 after re-fork: %s\n", err.c_str());
                return 1;
            }
            if (df2.ms_capture != cap_s2 || df2.debug_slot_cow_use_count(2) != 0 ||
                !df2.debug_slot_has_private_ring(2) || dctx.valid || s2_refork_t0 != greedy_tok ||
                std::memcmp(s2_refork_p0.data(), greedy_prob.data(), size_t(nd) * sizeof(float)) != 0) {
                std::printf("FAIL 6d: 2nd draft_slot(2) T=0 re-captured (%.3f -> %.3f) or diverged\n",
                            cap_s2, df2.ms_capture);
                ++bad;
            }
            dctx.clear();
            dctx.temperature = 0.8f;
            dctx.seed = 0x123456789abcdef0ull;
            dctx.counter = 64ull;
            if (!df2.draft_slot(2, nullptr, 0, pos0, anchor, s2_refork_st.data(), s2_refork_pst.data(), err)) {
                std::printf("FAIL 6d: 2nd draft_slot(2) T=0.8 after re-fork: %s\n", err.c_str());
                return 1;
            }
            if (df2.ms_capture != cap_s2 || !dctx.valid ||
                dctx.pos != pos0 || dctx.anchor != anchor || dctx.n_drafts != nd || dctx.top_k != kTopK ||
                s2_refork_st != stoch_graph_tok ||
                std::memcmp(s2_refork_pst.data(), stoch_graph_prob.data(), size_t(nd) * sizeof(float)) != 0 ||
                std::memcmp(dctx.q_ids, graph_dctx.q_ids, size_t(nd * kTopK) * sizeof(int32_t)) != 0 ||
                std::memcmp(dctx.q_p, graph_dctx.q_p, size_t(nd * kTopK) * sizeof(float)) != 0) {
                std::printf("FAIL 6d: 2nd draft_slot(2) T=0.8 re-captured (%.3f -> %.3f) or diverged\n",
                            cap_s2, df2.ms_capture);
                ++bad;
            }
        }

        // 6e) LRU eviction stress (> 32 distinct (slot, n_new, taps_dev) entries across slots 1..6 and n_new=0..5):
        //     verify zero errors, cache hit on hot entry, clean re-capture on evicted entry, and bit-exact parity vs eager.
        {
            df2.reset();
            if (!df2.context(d_taps.as(), 4, 0, err)) {
                std::printf("FAIL 6e: reset+context slot 0: %s\n", err.c_str());
                return 1;
            }
            std::vector<float> lru_taps_h(size_t(8) * TAP_N);
            for (float& x : lru_taps_h) x = dist(rng);
            Buffer d_lru_taps(lru_taps_h);

            struct LruStep {
                int slot;
                int n_new;
                int tap_row_off;
                int32_t anc;
                float temp;
                uint64_t seed;
                uint64_t ctr;
            };
            std::vector<LruStep> steps;
            steps.reserve(40);
            uint64_t step_idx = 0;
            for (int sl = 1; sl <= 6; ++sl) {
                for (int nn = 0; nn <= 5; ++nn) {
                    const bool stoch = ((step_idx & 1ull) != 0ull);
                    steps.push_back(LruStep{
                        sl, nn, (sl + nn) & 1,
                        int32_t((anchor + sl * 3 + nn * 5) % V),
                        stoch ? 0.8f : 0.0f,
                        0x1000000000000001ull + step_idx * 0x1000003ull,
                        100ull + step_idx * 7ull,
                    });
                    ++step_idx;
                }
            }
            // Two additional distinct taps_dev pointers for (slot=6, n_new=1) -> 38 distinct keys (> 32)
            steps.push_back(LruStep{6, 1, 2, 19, 0.8f, 0xaaaa0001ull, 501ull});
            steps.push_back(LruStep{6, 1, 3, 21, 0.0f, 0xaaaa0002ull, 502ull});
            // Re-hit a hot recent entry (slot=6, n_new=5) -> must NOT re-capture
            const size_t hot_idx = steps.size();
            steps.push_back(steps[35]);
            // Re-hit the evicted oldest entry (slot=1, n_new=0) -> must re-capture cleanly and match eager
            const size_t evicted_idx = steps.size();
            steps.push_back(steps[0]);

            struct LruResult {
                std::vector<int32_t> tok;
                std::vector<float> prob;
                bool valid = false;
                int64_t pos = -1;
                int32_t anchor = -1;
                int n_drafts = 0;
                std::vector<int32_t> q_ids;
                std::vector<float> q_p;
            };
            auto run_lru_pass = [&](bool graphs_on, std::vector<LruResult>& out) -> bool {
                out.clear();
                out.resize(steps.size());
                df2.set_graphs_enabled(graphs_on);
                for (size_t i = 0; i < steps.size(); ++i) {
                    const auto& st = steps[i];
                    if (!df2.copy_slot(0, st.slot, err)) {
                        std::printf("FAIL 6e (graphs=%d) step %zu copy_slot(0, %d): %s\n",
                                    int(graphs_on), i, st.slot, err.c_str());
                        return false;
                    }
                    dctx.clear();
                    dctx.temperature = st.temp;
                    dctx.seed = st.seed;
                    dctx.counter = st.ctr;
                    const float* tptr = (st.n_new > 0) ? (d_lru_taps.as() + size_t(st.tap_row_off) * TAP_N) : nullptr;
                    auto& r = out[i];
                    r.tok.assign(size_t(nd), 0);
                    r.prob.assign(size_t(nd), 0.0f);
                    const double cap_before = df2.ms_capture;
                    if (!df2.draft_slot(st.slot, tptr, st.n_new, pos0, st.anc, r.tok.data(), r.prob.data(), err)) {
                        std::printf("FAIL 6e (graphs=%d) step %zu draft_slot(%d, n_new=%d): %s\n",
                                    int(graphs_on), i, st.slot, st.n_new, err.c_str());
                        return false;
                    }
                    if (graphs_on && i == hot_idx && df2.ms_capture != cap_before) {
                        std::printf("FAIL 6e: hot key (slot=6, n_new=5) unexpectedly re-captured (%.3f -> %.3f)\n",
                                    cap_before, df2.ms_capture);
                        ++bad;
                    }
                    if (graphs_on && i == evicted_idx && df2.ms_capture <= cap_before) {
                        std::printf("FAIL 6e: evicted oldest key (slot=1, n_new=0) did not trigger re-capture\n");
                        ++bad;
                    }
                    r.valid = dctx.valid;
                    r.pos = dctx.pos;
                    r.anchor = dctx.anchor;
                    r.n_drafts = dctx.n_drafts;
                    if (r.valid) {
                        r.q_ids.assign(dctx.q_ids, dctx.q_ids + size_t(nd * kTopK));
                        r.q_p.assign(dctx.q_p, dctx.q_p + size_t(nd * kTopK));
                    }
                }
                return true;
            };

            std::vector<LruResult> res_graph, res_eager;
            // Start LRU eviction pass from an empty slot_graphs cache so eviction order is deterministic.
            df2.set_graphs_enabled(false);
            if (!run_lru_pass(true, res_graph) || !run_lru_pass(false, res_eager)) return 1;
            for (size_t i = 0; i < steps.size(); ++i) {
                const auto& g = res_graph[i];
                const auto& e = res_eager[i];
                const bool expect_valid = (steps[i].temp > 0.0f);
                if (g.valid != expect_valid || e.valid != expect_valid ||
                    g.tok != e.tok ||
                    std::memcmp(g.prob.data(), e.prob.data(), size_t(nd) * sizeof(float)) != 0 ||
                    (expect_valid &&
                     (g.pos != pos0 + steps[i].n_new || g.anchor != steps[i].anc || g.n_drafts != nd ||
                      g.pos != e.pos || g.anchor != e.anchor || g.n_drafts != e.n_drafts ||
                      g.q_ids != e.q_ids ||
                      std::memcmp(g.q_p.data(), e.q_p.data(), size_t(nd * kTopK) * sizeof(float)) != 0))) {
                    std::printf("FAIL 6e step %zu (slot=%d n_new=%d T=%.1f) graph vs eager mismatch\n",
                                i, steps[i].slot, steps[i].n_new, steps[i].temp);
                    ++bad;
                    break;
                }
            }
            df2.set_graphs_enabled(true);
            df2.reset();
            if (!df2.context(d_taps.as(), 4, 0, err)) {
                std::printf("FAIL 6e: restore slot 0 before section 6f: %s\n", err.c_str());
                return 1;
            }
        }

        // 6f) batch_landing() growth/reallocation invalidates cached slot ICBs (drop_slot_graphs()) cleanly
        //     without retaining stale batch_landing_buf pointers.
        {
            struct LandingGrowthGuard {
                LandingGrowthGuard() {
                    p::metal_step_r64_set_override(0);
                    p::metal_step_r256_set_override(0);
                    p::metal_batch_mini_tree_set_override(0);
                }
                ~LandingGrowthGuard() {
                    p::metal_batch_mini_tree_set_override(-1);
                    p::metal_step_r256_set_override(-1);
                    p::metal_step_r64_set_override(-1);
                }
            } landing_guard;

            if (df2.batch_landing_rows() != 32) {
                std::printf("FAIL 6f: expected initial batch_landing_rows()==32, got %d\n", df2.batch_landing_rows());
                ++bad;
            }
            float* bl0 = df2.batch_landing(err);
            if (!bl0) {
                std::printf("FAIL 6f: initial batch_landing(32): %s\n", err.c_str());
                return 1;
            }
            cudaMemcpy(bl0, d_taps.ptr, size_t(2 * TAP_N) * sizeof(float), cudaMemcpyDeviceToDevice);
            if (!df2.copy_slot(0, 1, err)) {
                std::printf("FAIL 6f: copy_slot(0, 1) before bl0: %s\n", err.c_str());
                return 1;
            }
            dctx.clear();
            std::vector<int32_t> bl0_tok(nd), bl1_tok(nd), bl1_tok2(nd), bl1_st_tok(nd);
            std::vector<float> bl0_prob(nd), bl1_prob(nd), bl1_prob2(nd), bl1_st_prob(nd);
            const double cap_before_bl0 = df2.ms_capture;
            if (!df2.draft_slot(1, bl0, 2, pos0, anchor, bl0_tok.data(), bl0_prob.data(), err)) {
                std::printf("FAIL 6f: draft_slot(1, bl0, 2): %s\n", err.c_str());
                return 1;
            }
            if (df2.ms_capture <= cap_before_bl0 || dctx.valid) {
                std::printf("FAIL 6f: draft_slot(1, bl0, 2) did not capture ICB or set dctx.valid=%d\n", int(dctx.valid));
                ++bad;
            }

            // Trigger batch_landing() reallocation (32 -> 64 rows), which must invoke drop_slot_graphs()
            // before freeing bl0 so no cached slot ICB retains a dangling batch_landing_buf pointer.
            p::metal_batch_mini_tree_set_override(2);
            if (df2.batch_landing_rows() != 64) {
                std::printf("FAIL 6f: expected grown batch_landing_rows()==64, got %d\n", df2.batch_landing_rows());
                ++bad;
            }
            float* bl1 = df2.batch_landing(err);
            if (!bl1) {
                std::printf("FAIL 6f: grown batch_landing(64): %s\n", err.c_str());
                return 1;
            }
            cudaMemcpy(bl1, d_taps.ptr, size_t(2 * TAP_N) * sizeof(float), cudaMemcpyDeviceToDevice);
            if (!df2.copy_slot(0, 1, err)) {
                std::printf("FAIL 6f: copy_slot(0, 1) before bl1: %s\n", err.c_str());
                return 1;
            }
            dctx.clear();
            const double cap_before_bl1 = df2.ms_capture;
            if (!df2.draft_slot(1, bl1, 2, pos0, anchor, bl1_tok.data(), bl1_prob.data(), err)) {
                std::printf("FAIL 6f: draft_slot(1, bl1, 2): %s\n", err.c_str());
                return 1;
            }
            const double cap_after_bl1 = df2.ms_capture;
            if (cap_after_bl1 <= cap_before_bl1 || dctx.valid || bl1_tok != bl0_tok ||
                std::memcmp(bl1_prob.data(), bl0_prob.data(), size_t(nd) * sizeof(float)) != 0) {
                std::printf("FAIL 6f: post-realloc draft_slot(1, bl1, 2) did not re-capture (%.3f -> %.3f) or diverged\n",
                            cap_before_bl1, cap_after_bl1);
                ++bad;
            }
            // 2nd call on bl1 -> warm cache hit, bit-exact
            if (!df2.copy_slot(0, 1, err)) {
                std::printf("FAIL 6f: copy_slot(0, 1) before bl1 hit: %s\n", err.c_str());
                return 1;
            }
            if (!df2.draft_slot(1, bl1, 2, pos0, anchor, bl1_tok2.data(), bl1_prob2.data(), err)) {
                std::printf("FAIL 6f: 2nd draft_slot(1, bl1, 2): %s\n", err.c_str());
                return 1;
            }
            if (df2.ms_capture != cap_after_bl1 || dctx.valid || bl1_tok2 != bl0_tok ||
                std::memcmp(bl1_prob2.data(), bl0_prob.data(), size_t(nd) * sizeof(float)) != 0) {
                std::printf("FAIL 6f: 2nd draft_slot(1, bl1, 2) missed cache or diverged\n");
                ++bad;
            }
            // Stochastic T=0.8 on bl1 -> zero re-capture, valid dctx at pos0 + 2
            if (!df2.copy_slot(0, 1, err)) {
                std::printf("FAIL 6f: copy_slot(0, 1) before bl1 T=0.8: %s\n", err.c_str());
                return 1;
            }
            dctx.clear();
            dctx.temperature = 0.8f;
            dctx.seed = 0x123456789abcdef0ull;
            dctx.counter = 64ull;
            if (!df2.draft_slot(1, bl1, 2, pos0, anchor, bl1_st_tok.data(), bl1_st_prob.data(), err)) {
                std::printf("FAIL 6f: draft_slot(1, bl1, 2) T=0.8: %s\n", err.c_str());
                return 1;
            }
            if (df2.ms_capture != cap_after_bl1 || !dctx.valid ||
                dctx.pos != pos0 + 2 || dctx.anchor != anchor || dctx.n_drafts != nd || dctx.top_k != kTopK) {
                std::printf("FAIL 6f: draft_slot(1, bl1, 2) T=0.8 re-captured or bad dctx (valid=%d pos=%lld)\n",
                            int(dctx.valid), (long long) dctx.pos);
                ++bad;
            }
            dctx.clear();
        }
    }

    // 7) draft_fused_after_window() after T>0 must zero d_meta[19..23] and stay greedy!
    {
        // Window of length t=2 at pos0=4, where picks[0] mismatches win_tok[1] -> right=0, next_s=5, anchor=7
        const int t = 2;
        const std::vector<int32_t> wtok = {11, 22};
        const std::vector<p::Likeliest> picks = {{7, 0.9f}, {33, 0.8f}};
        Buffer d_wtok(wtok.size() * sizeof(int32_t));
        d_wtok.put(wtok.data(), wtok.size() * sizeof(int32_t));
        Buffer d_picks(picks.size() * sizeof(p::Likeliest));
        d_picks.put(picks.data(), picks.size() * sizeof(p::Likeliest));
        // Copy 2 tap rows into df2.landing()
        cudaMemcpy(df2.landing(), d_taps.ptr, size_t(t * TAP_N) * sizeof(float), cudaMemcpyDeviceToDevice);

        g::Stream tst = nullptr;
        ck(g::stream_create(&tst));

        // First get greedy reference at (n_new=1, pos0=4, anchor=7) on a clean ring copy via reset+context
        p::dflash2_draw_context().clear();
        std::vector<int32_t> fused_ref(nd), fused_after_t(nd);
        if (!df2.draft_fused_after_window(df2.landing(), t, d_picks.ptr, d_wtok.as<int32_t>(), pos0, tst, err)) {
            std::printf("FAIL fused ref: %s\n", err.c_str());
            g::stream_destroy(tst);
            return 1;
        }
        ck(g::stream_synchronize(tst));
        int right0 = -1;
        int32_t anc0 = -1;
        df2.read_fused_draft(fused_ref.data(), nullptr, &right0, &anc0);

        // Reset ring and re-ingest 4 rows, then poison d_meta[19..23] via T=0.95 draft()
        df2.reset();
        if (!df2.context(d_taps.as(), 4, 0, err)) {
            std::printf("FAIL reset+context before fused: %s\n", err.c_str());
            g::stream_destroy(tst);
            return 1;
        }
        auto& dctx = p::dflash2_draw_context();
        dctx.temperature = 0.95f;
        dctx.seed = 0xabcdef1234567890ull;
        dctx.counter = 42ull;
        std::vector<int32_t> tmp(nd);
        if (!df2.draft(nullptr, 0, pos0, anchor, tmp.data(), nullptr, err)) {
            std::printf("FAIL T=0.95 before fused: %s\n", err.c_str());
            g::stream_destroy(tst);
            return 1;
        }
        dctx.clear();
        if (!df2.draft_fused_after_window(df2.landing(), t, d_picks.ptr, d_wtok.as<int32_t>(), pos0, tst, err)) {
            std::printf("FAIL fused after T>0: %s\n", err.c_str());
            g::stream_destroy(tst);
            return 1;
        }
        ck(g::stream_synchronize(tst));
        int right1 = -1;
        int32_t anc1 = -1;
        df2.read_fused_draft(fused_after_t.data(), nullptr, &right1, &anc1);
        ck(g::stream_destroy(tst));

        if (right0 != 0 || anc0 != 7 || right1 != 0 || anc1 != 7 || fused_after_t != fused_ref) {
            std::printf("FAIL draft_fused_after_window after T>0 diverged from greedy ref!\n");
            ++bad;
        }
    }

    // 8) tree_mode & tree16_mode lifecycle with T>0 -> linear fallback + valid dctx matching select
    {
        df2.reset();
        if (!df2.context(d_taps.as(), 4, 0, err)) {
            std::printf("FAIL reset+context before tree lifecycle: %s\n", err.c_str());
            return 1;
        }
        auto& dctx = p::dflash2_draw_context();
        dctx.clear();
        dctx.temperature = 0.8f;
        dctx.seed = 0x123456789abcdef0ull;
        dctx.counter = 64ull;

        df2.set_tree_mode(true, 1.0f, 0.96f, 4);
        std::vector<int32_t> tree_tok(nd);
        if (!df2.draft(nullptr, 0, pos0, anchor, tree_tok.data(), nullptr, err)) {
            std::printf("FAIL tree_mode T=0.8: %s\n", err.c_str());
            return 1;
        }
        if (!df2.last_tree() || !df2.last_tree()->is_linear || !dctx.valid ||
            tree_tok != stoch_graph_tok ||
            std::memcmp(dctx.q_ids, graph_dctx.q_ids, size_t(nd * kTopK) * sizeof(int32_t)) != 0 ||
            std::memcmp(dctx.q_p, graph_dctx.q_p, size_t(nd * kTopK) * sizeof(float)) != 0) {
            std::printf("FAIL tree_mode T=0.8 mismatch vs select\n");
            ++bad;
        }
        df2.set_tree_mode(false);

        dctx.clear();
        dctx.temperature = 0.8f;
        dctx.seed = 0x123456789abcdef0ull;
        dctx.counter = 64ull;
        df2.set_tree16_mode(true, 12, 1.0f, 0.96f, 3);
        std::vector<int32_t> tree16_tok(15);
        if (!df2.draft(nullptr, 0, pos0, anchor, tree16_tok.data(), nullptr, err)) {
            std::printf("FAIL tree16_mode T=0.8: %s\n", err.c_str());
            return 1;
        }
        std::vector<int32_t> tree16_head(tree16_tok.begin(), tree16_tok.begin() + nd);
        if (!df2.last_tree16() || !df2.last_tree16()->is_linear || df2.last_tree16()->n != uint8_t(nd + 1) ||
            !dctx.valid || dctx.n_drafts != nd || tree16_head != stoch_graph_tok ||
            std::memcmp(dctx.q_ids, graph_dctx.q_ids, size_t(nd * kTopK) * sizeof(int32_t)) != 0 ||
            std::memcmp(dctx.q_p, graph_dctx.q_p, size_t(nd * kTopK) * sizeof(float)) != 0) {
            std::printf("FAIL tree16_mode T=0.8 mismatch vs select\n");
            ++bad;
        }
        df2.set_tree16_mode(false);
    }

    // 9) T=0.8 -> T=0.0 WITHOUT calling dctx.clear() must invalidate dctx.valid and stay greedy
    {
        auto& dctx = p::dflash2_draw_context();
        dctx.clear();
        dctx.temperature = 0.8f;
        dctx.seed = 0x123456789abcdef0ull;
        dctx.counter = 64ull;
        std::vector<int32_t> tmp(nd), noclear_tok(nd);
        std::vector<float> noclear_prob(nd);
        if (!df2.draft(nullptr, 0, pos0, anchor, tmp.data(), nullptr, err) || !dctx.valid) {
            std::printf("FAIL T=0.8 setup before no-clear T=0: %s\n", err.c_str());
            return 1;
        }
        // Switch only temperature to 0.0f without dctx.clear() (leaving valid=true, non-zero seed/counter)
        dctx.temperature = 0.0f;
        if (!df2.draft(nullptr, 0, pos0, anchor, noclear_tok.data(), noclear_prob.data(), err)) {
            std::printf("FAIL no-clear T=0 draft: %s\n", err.c_str());
            return 1;
        }
        if (dctx.valid || noclear_tok != greedy_tok ||
            std::memcmp(noclear_prob.data(), greedy_prob.data(), size_t(nd) * sizeof(float)) != 0) {
            std::printf("FAIL T=0.8 -> T=0.0 without clear() kept stale dctx.valid=%d or diverged from greedy\n",
                        int(dctx.valid));
            ++bad;
        }
    }

    // 10) NaN temperature with tree_mode & tree16_mode must sanitize to 0, stay greedy, and preserve branching tree
    {
        auto& dctx = p::dflash2_draw_context();
        df2.set_tree_mode(true, 2.0f, 0.96f, 4);
        dctx.clear();
        std::vector<int32_t> tr_ref_tok(nd), tr_nan_tok(nd);
        if (!df2.draft(nullptr, 0, pos0, anchor, tr_ref_tok.data(), nullptr, err) || !df2.last_tree()) {
            std::printf("FAIL tree_mode T=0 ref before NaN: %s\n", err.c_str());
            return 1;
        }
        const p::PolyTreeSpec tr_ref = *df2.last_tree();
        if (tr_ref.is_linear) {
            std::printf("FAIL tree_mode T=0 ref unexpectedly linear (cannot test branching preservation)\n");
            ++bad;
        }
        dctx.temperature = std::numeric_limits<float>::quiet_NaN();
        dctx.seed = 0x55555555ull;
        dctx.counter = 77ull;
        dctx.valid = true;
        if (!df2.draft(nullptr, 0, pos0, anchor, tr_nan_tok.data(), nullptr, err) || !df2.last_tree()) {
            std::printf("FAIL tree_mode NaN draft: %s\n", err.c_str());
            return 1;
        }
        if (dctx.valid || tr_nan_tok != tr_ref_tok || df2.last_tree()->is_linear ||
            std::memcmp(df2.last_tree(), &tr_ref, sizeof(p::PolyTreeSpec)) != 0) {
            std::printf("FAIL tree_mode NaN collapsed tree or leaked dctx.valid=%d\n", int(dctx.valid));
            ++bad;
        }
        df2.set_tree_mode(false);

        df2.set_tree16_mode(true, 12, 2.0f, 0.96f, 3);
        dctx.clear();
        std::vector<int32_t> t16_ref_tok(15), t16_nan_tok(15);
        if (!df2.draft(nullptr, 0, pos0, anchor, t16_ref_tok.data(), nullptr, err) || !df2.last_tree16()) {
            std::printf("FAIL tree16_mode T=0 ref before NaN: %s\n", err.c_str());
            return 1;
        }
        const p::PolyTreeSpec16 t16_ref = *df2.last_tree16();
        if (t16_ref.is_linear) {
            std::printf("FAIL tree16_mode T=0 ref unexpectedly linear (cannot test branching preservation)\n");
            ++bad;
        }
        dctx.temperature = std::numeric_limits<float>::quiet_NaN();
        dctx.seed = 0x66666666ull;
        dctx.counter = 88ull;
        dctx.valid = true;
        if (!df2.draft(nullptr, 0, pos0, anchor, t16_nan_tok.data(), nullptr, err) || !df2.last_tree16()) {
            std::printf("FAIL tree16_mode NaN draft: %s\n", err.c_str());
            return 1;
        }
        if (dctx.valid || t16_nan_tok != t16_ref_tok || df2.last_tree16()->is_linear ||
            std::memcmp(df2.last_tree16(), &t16_ref, sizeof(p::PolyTreeSpec16)) != 0) {
            std::printf("FAIL tree16_mode NaN collapsed tree16 or leaked dctx.valid=%d\n", int(dctx.valid));
            ++bad;
        }
        df2.set_tree16_mode(false);

        // 10b) df2_select_fast=1 ICB toggle: T=0 (branching) -> T=0.8 (linear + dctx) -> T=0 (branching) -> NaN (branching)
        struct FastSelGuard {
            FastSelGuard() { p::metal_detail::df2_select_fast_set_override(1); }
            ~FastSelGuard() { p::metal_detail::df2_select_fast_set_override(-1); }
        } fast_sel_guard;

        df2.set_tree16_mode(true, 12, 2.0f, 0.96f, 3);
        dctx.clear();
        std::vector<int32_t> t16f_t0_tok(15), t16f_st_tok(15), t16f_back_tok(15), t16f_nan_tok(15);
        if (!df2.draft(nullptr, 0, pos0, anchor, t16f_t0_tok.data(), nullptr, err) || !df2.last_tree16()) {
            std::printf("FAIL tree16_fast T=0 draft: %s\n", err.c_str());
            return 1;
        }
        const double cap_t16f = df2.ms_capture;
        const p::PolyTreeSpec16 t16f_ref = *df2.last_tree16();
        if (t16f_ref.is_linear || dctx.valid) {
            std::printf("FAIL tree16_fast T=0 unexpectedly linear or set dctx.valid=%d\n", int(dctx.valid));
            ++bad;
        }

        dctx.clear();
        dctx.temperature = 0.8f;
        dctx.seed = 0x123456789abcdef0ull;
        dctx.counter = 64ull;
        if (!df2.draft(nullptr, 0, pos0, anchor, t16f_st_tok.data(), nullptr, err) || !df2.last_tree16()) {
            std::printf("FAIL tree16_fast T=0.8 draft: %s\n", err.c_str());
            return 1;
        }
        std::vector<int32_t> t16f_st_head(t16f_st_tok.begin(), t16f_st_tok.begin() + nd);
        if (df2.ms_capture != cap_t16f || !df2.last_tree16()->is_linear ||
            df2.last_tree16()->n != uint8_t(nd + 1) || !dctx.valid || dctx.n_drafts != nd ||
            t16f_st_head != stoch_graph_tok ||
            std::memcmp(dctx.q_ids, graph_dctx.q_ids, size_t(nd * kTopK) * sizeof(int32_t)) != 0 ||
            std::memcmp(dctx.q_p, graph_dctx.q_p, size_t(nd * kTopK) * sizeof(float)) != 0) {
            std::printf("FAIL tree16_fast T=0.8 mismatch or re-captured graph\n");
            ++bad;
        }

        dctx.temperature = 0.0f;
        if (!df2.draft(nullptr, 0, pos0, anchor, t16f_back_tok.data(), nullptr, err) || !df2.last_tree16()) {
            std::printf("FAIL tree16_fast back T=0 draft: %s\n", err.c_str());
            return 1;
        }
        if (df2.ms_capture != cap_t16f || dctx.valid || t16f_back_tok != t16f_t0_tok ||
            std::memcmp(df2.last_tree16(), &t16f_ref, sizeof(p::PolyTreeSpec16)) != 0) {
            std::printf("FAIL tree16_fast back T=0 diverged from T=0 branching ref\n");
            ++bad;
        }

        dctx.temperature = std::numeric_limits<float>::quiet_NaN();
        dctx.seed = 0x77777777ull;
        dctx.counter = 99ull;
        dctx.valid = true;
        if (!df2.draft(nullptr, 0, pos0, anchor, t16f_nan_tok.data(), nullptr, err) || !df2.last_tree16()) {
            std::printf("FAIL tree16_fast NaN draft: %s\n", err.c_str());
            return 1;
        }
        if (dctx.valid || t16f_nan_tok != t16f_t0_tok || df2.last_tree16()->is_linear ||
            std::memcmp(df2.last_tree16(), &t16f_ref, sizeof(p::PolyTreeSpec16)) != 0) {
            std::printf("FAIL tree16_fast NaN collapsed tree16 or leaked dctx.valid=%d\n", int(dctx.valid));
            ++bad;
        }
        df2.set_tree16_mode(false);
    }

    // 11) Aborted async draft_launch() (T=0.8) drained by reset(), reset_slot() (extra + n_rings>1), and fused draft
    {
        auto& dctx = p::dflash2_draw_context();
        std::vector<int32_t> tmp(nd), chain_out(nd);
        std::string ferr;

        // 11a) reset()
        dctx.clear();
        dctx.temperature = 0.8f;
        dctx.seed = 101ull;
        dctx.counter = 1ull;
        if (!df2.draft_launch(nullptr, 0, pos0, anchor, err)) {
            std::printf("FAIL aborted draft_launch before reset(): %s\n", err.c_str());
            return 1;
        }
        df2.reset();
        if (df2.draft_finish(tmp.data(), nullptr, ferr) || dctx.valid) {
            std::printf("FAIL reset() did not drain launched/last_draw_active (valid=%d)\n", int(dctx.valid));
            ++bad;
        }
        if (!df2.draft_chain(pos0 + nd, anchor, chain_out.data(), nullptr, err)) {
            std::printf("FAIL draft_chain() after reset() drained launch: %s\n", err.c_str());
            ++bad;
        }
        if (!df2.context(d_taps.as(), 4, 0, err)) {
            std::printf("FAIL re-context after 11a: %s\n", err.c_str());
            return 1;
        }

        // 11b) reset_slot(1) (lazy extra_slots path)
        if (!df2.copy_slot(0, 1, err)) {
            std::printf("FAIL copy_slot(0, 1) before 11b: %s\n", err.c_str());
            return 1;
        }
        dctx.clear();
        dctx.temperature = 0.8f;
        dctx.seed = 102ull;
        dctx.counter = 2ull;
        if (!df2.draft_launch(nullptr, 0, pos0, anchor, err)) {
            std::printf("FAIL aborted draft_launch before reset_slot(1): %s\n", err.c_str());
            return 1;
        }
        df2.reset_slot(1);
        if (df2.draft_finish(tmp.data(), nullptr, ferr) || dctx.valid) {
            std::printf("FAIL reset_slot(1) did not drain launched/last_draw_active (valid=%d)\n", int(dctx.valid));
            ++bad;
        }
        if (!df2.draft_chain(pos0 + nd, anchor, chain_out.data(), nullptr, err)) {
            std::printf("FAIL draft_chain() after reset_slot(1): %s\n", err.c_str());
            ++bad;
        }

        // 11c) draft_fused_after_window() drains aborted draft_launch() and matches greedy ref
        {
            const int t = 2;
            const std::vector<int32_t> wtok = {11, 22};
            const std::vector<p::Likeliest> picks = {{7, 0.9f}, {33, 0.8f}};
            Buffer d_wtok(wtok.size() * sizeof(int32_t));
            d_wtok.put(wtok.data(), wtok.size() * sizeof(int32_t));
            Buffer d_picks(picks.size() * sizeof(p::Likeliest));
            d_picks.put(picks.data(), picks.size() * sizeof(p::Likeliest));
            cudaMemcpy(df2.landing(), d_taps.ptr, size_t(t * TAP_N) * sizeof(float), cudaMemcpyDeviceToDevice);

            g::Stream tst = nullptr;
            ck(g::stream_create(&tst));

            df2.reset();
            if (!df2.context(d_taps.as(), 4, 0, err)) {
                std::printf("FAIL context before 11c ref: %s\n", err.c_str());
                g::stream_destroy(tst);
                return 1;
            }
            dctx.clear();
            std::vector<int32_t> fused_ref(nd), fused_got(nd);
            if (!df2.draft_fused_after_window(df2.landing(), t, d_picks.ptr, d_wtok.as<int32_t>(), pos0, tst, err)) {
                std::printf("FAIL 11c fused ref: %s\n", err.c_str());
                g::stream_destroy(tst);
                return 1;
            }
            ck(g::stream_synchronize(tst));
            df2.read_fused_draft(fused_ref.data(), nullptr, nullptr, nullptr);

            df2.reset();
            if (!df2.context(d_taps.as(), 4, 0, err)) {
                std::printf("FAIL context before 11c abort: %s\n", err.c_str());
                g::stream_destroy(tst);
                return 1;
            }
            dctx.clear();
            dctx.temperature = 0.8f;
            dctx.seed = 103ull;
            dctx.counter = 3ull;
            if (!df2.draft_launch(nullptr, 0, pos0, anchor, err)) {
                std::printf("FAIL aborted draft_launch before fused: %s\n", err.c_str());
                g::stream_destroy(tst);
                return 1;
            }
            dctx.temperature = 0.0f;
            if (!df2.draft_fused_after_window(df2.landing(), t, d_picks.ptr, d_wtok.as<int32_t>(), pos0, tst, err)) {
                std::printf("FAIL 11c fused after aborted launch: %s\n", err.c_str());
                g::stream_destroy(tst);
                return 1;
            }
            ck(g::stream_synchronize(tst));
            df2.read_fused_draft(fused_got.data(), nullptr, nullptr, nullptr);
            ck(g::stream_destroy(tst));

            if (fused_got != fused_ref || df2.draft_finish(tmp.data(), nullptr, ferr) || dctx.valid) {
                std::printf("FAIL draft_fused_after_window() did not cleanly drain aborted launch\n");
                ++bad;
            }
            if (!df2.draft_chain(pos0 + 1 + nd, 7, chain_out.data(), nullptr, err)) {
                std::printf("FAIL draft_chain() after fused drained launch: %s\n", err.c_str());
                ++bad;
            }
        }

        // 11d) reset_slot(1) on contiguous multi-slot (n_rings > 1) path
        {
            p::DFlash2Drafter df2_ms;
            if (!df2_ms.load(dir, 0, err, opts) ||
                !df2_ms.bind_device_embed(d_emb.ptr, 0u, V, err) ||
                !df2_ms.bind_head(d_head.ptr, 0u, V, {}, err) ||
                !df2_ms.init_slot_rings(2, err) ||
                !df2_ms.context(d_taps.as(), 4, 0, err)) {
                std::printf("FAIL 11d multi-slot setup: %s\n", err.c_str());
                return 1;
            }
            dctx.clear();
            dctx.temperature = 0.8f;
            dctx.seed = 104ull;
            dctx.counter = 4ull;
            if (!df2_ms.draft_launch(nullptr, 0, pos0, anchor, err)) {
                std::printf("FAIL 11d aborted draft_launch before reset_slot(1): %s\n", err.c_str());
                return 1;
            }
            df2_ms.reset_slot(1);
            if (df2_ms.draft_finish(tmp.data(), nullptr, ferr) || dctx.valid) {
                std::printf("FAIL 11d reset_slot(1) [n_rings>1] did not drain launched/last_draw_active (valid=%d)\n",
                            int(dctx.valid));
                ++bad;
            }
            if (!df2_ms.draft_chain(pos0 + nd, anchor, chain_out.data(), nullptr, err)) {
                std::printf("FAIL 11d draft_chain() after reset_slot(1) [n_rings>1]: %s\n", err.c_str());
                ++bad;
            }
        }
    }

    if (!bad) {
        std::printf("df2_draw_context_parity: DFlash2Drafter ICB toggle, chain/slot/fused/reset isolation, NaN/no-clear, tree/tree16 lifecycle OK\n");
    }
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    int bad = 0;
    bad += test_select_kernels_parity(s);
    ck(g::stream_destroy(s));
    bad += test_drafter_icb_and_lifecycle();
    if (bad) {
        std::printf("FAILED: %d total errors\n", bad);
        return 1;
    }
    std::printf("ALL df2_draw_context_parity TESTS PASSED\n");
    return 0;
}
