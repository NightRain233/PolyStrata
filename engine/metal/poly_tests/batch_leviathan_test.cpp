// metal/poly_tests/batch_leviathan_test.cpp - Parity, mixed-batch, and statistical exactness tests
// for Metal Batch DFlash2 Leviathan stochastic drafting (`df2_select_batch_{bf16,q4}`).
//
// Verifies:
//   1. Greedy byte-identity: `has_draw_meta=0` (7-resource path) vs `has_draw_meta=1` with
//      `draw_temp=0.0f` for both BF16 and Q4 codebooks, plus untouched `q_ids` / `q_p` canary buffers.
//   2. Mixed batch (`n_reqs=4`: req 0 & 2 greedy, req 1 & 3 stochastic with distinct seeds):
//      greedy slots match greedy argmax bit-for-bit with untouched `q` slices; stochastic slots
//      satisfy `sum(q_p) == 1.0 +- 1e-5`, `out_tok` present in `q_ids` with `q_p > 0`, `q_p` and
//      `out_prob` match CPU reference, deterministic replay, distinct seeds yield distinct draws,
//      and zero buffer overrun into guard tails.
//   3. Statistical exactness (`N = 10,000` independent draws through `df2_select_batch_bf16` +
//      `Sampler::verify_leviathan` against known non-uniform 16-token target distributions):
//      (a) single-step `kNd=1` (`chi2 < 45.0`, `df = 15`), and
//      (b) multi-step autoregressive `kNd=3` verifying `i=0`, `i=1` (marginal and `acc0`-conditioned),
//          autoregressive `prev` dependence, and `i=2` normalization (`chi2 < 45.0`, `df = 15`).
//   4. `BatchDFlash2DrawContext` / `BatchDFlash2DrawGuard` RAII cleanup, cross-thread pointer capture,
//      and causal `BatchBudgetAllocator` invariance under `kBatchLeviathanCausalProbs`.
#define STRATA_POLY_SAMPLER_STANDALONE 1
#include "test_utils.hpp"
#include "batch_budget.hpp"
#include "batch_leviathan_ctx.hpp"
#include "dflash2_poly.hpp"
#include "sampler.hpp"
#include "strata/quant/fp16.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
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

void pack_batch_draw_meta(int32_t out[8], float draw_temp, uint64_t seed, uint64_t counter) {
    int32_t dt_bits = 0;
    std::memcpy(&dt_bits, &draw_temp, sizeof(dt_bits));
    out[0] = dt_bits;
    out[1] = int32_t(uint32_t(seed & 0xffffffffull));
    out[2] = int32_t(uint32_t(seed >> 32));
    out[3] = int32_t(uint32_t(counter & 0xffffffffull));
    out[4] = int32_t(uint32_t(counter >> 32));
    out[5] = 0;
    out[6] = 0;
    out[7] = 0;
}

struct CpuReqOut {
    std::vector<int32_t> tok;
    std::vector<float> prob;
    std::vector<int32_t> q_ids;
    std::vector<float> q_p;
};

CpuReqOut cpu_df2_select_req(bool q4, const float* hp, const float* unary, const int32_t* tok,
                             const std::vector<uint16_t>& pred_bf16, const std::vector<uint16_t>& succ_bf16,
                             const std::vector<uint8_t>& pred_q4, const std::vector<uint8_t>& succ_q4,
                             int32_t anchor, int64_t vocab_size, int rank, int rows, float out_mult,
                             float softcap, float draw_temp, uint64_t seed, uint64_t counter) {
    constexpr int kTopK = p::DFlash2Drafter::kTopK;
    CpuReqOut out;
    out.tok.assign(size_t(rows), 0);
    out.prob.assign(size_t(rows), 0.0f);
    out.q_ids.assign(size_t(rows) * kTopK, 0);
    out.q_p.assign(size_t(rows) * kTopK, 0.0f);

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

void fill_q4_codebook(std::vector<uint8_t>& buf, int64_t vocab, int rank, int salt) {
    const size_t q4_row_b = size_t(rank >> 5) * 18u;
    buf.resize(size_t(vocab) * q4_row_b);
    for (int64_t v = 0; v < vocab; ++v) {
        for (int b = 0; b < (rank >> 5); ++b) {
            uint8_t* blk = buf.data() + size_t(v) * q4_row_b + size_t(b) * 18u;
            const uint16_t dh = strata::quant::fp32_to_fp16(0.004f + 0.001f * float((v + b + salt) % 5));
            std::memcpy(blk, &dh, 2);
            for (int k = 0; k < 16; ++k) {
                const uint8_t lo = uint8_t((v * 3 + b * 5 + k * 7 + salt) & 15);
                const uint8_t hi = uint8_t((v * 5 + b * 3 + k * 11 + 1 + salt) & 15);
                blk[2 + k] = uint8_t(lo | (hi << 4));
            }
        }
    }
}

// ============================================================================
// Test 1 & Test 2: Greedy byte-identity + Mixed batch (BF16 & Q4)
// ============================================================================
int test_greedy_and_mixed_batch(g::Stream s) {
    int bad = 0;
    constexpr int kReqs = 4;
    constexpr int kNd = 7;
    constexpr int kRank = 256;
    constexpr int kTopK = p::DFlash2Drafter::kTopK;
    constexpr int kQTotal = kReqs * kNd * kTopK;
    constexpr int kGuard = 32;
    constexpr int64_t kVocab = 128;
    constexpr float kOutMult = 1.0f;
    constexpr float kSoftcap = 30.0f;

    std::mt19937 rng(20261228u);
    std::uniform_real_distribution<float> dist(-0.55f, 0.55f);

    std::vector<float> hp(size_t(kReqs) * kNd * kRank);
    std::vector<float> unary(size_t(kReqs) * kNd * kTopK);
    std::vector<int32_t> tok(size_t(kReqs) * kNd * kTopK);
    std::vector<int32_t> anchor_meta(size_t(kReqs) * 4, 0);

    for (int r = 0; r < kReqs; ++r) {
        anchor_meta[size_t(r) * 4] = int32_t((11 + r * 23) % int(kVocab));
        for (int i = 0; i < kNd; ++i) {
            for (int k = 0; k < kRank; ++k) {
                hp[(size_t(r) * kNd + size_t(i)) * kRank + size_t(k)] = dist(rng);
            }
            for (int j = 0; j < kTopK; ++j) {
                // Competitive top-16 unary scores so draw_temp=0.6 has clear non-degenerate entropy.
                unary[(size_t(r) * kNd + size_t(i)) * kTopK + size_t(j)] =
                    1.1f - 0.12f * float(j) + 0.08f * dist(rng);
                tok[(size_t(r) * kNd + size_t(i)) * kTopK + size_t(j)] =
                    int32_t((r * 31 + i * 19 + j * 7 + 3) % int(kVocab));
            }
        }
    }
    // Make req 3 share req 1's inputs so Test 2 directly proves distinct seeds produce distinct draws.
    std::copy_n(hp.data() + size_t(1) * kNd * kRank, size_t(kNd) * kRank,
                hp.data() + size_t(3) * kNd * kRank);
    std::copy_n(unary.data() + size_t(1) * kNd * kTopK, size_t(kNd) * kTopK,
                unary.data() + size_t(3) * kNd * kTopK);
    std::copy_n(tok.data() + size_t(1) * kNd * kTopK, size_t(kNd) * kTopK,
                tok.data() + size_t(3) * kNd * kTopK);
    anchor_meta[size_t(3) * 4] = anchor_meta[size_t(1) * 4];

    std::vector<uint16_t> pred_bf16(size_t(kVocab) * kRank);
    std::vector<uint16_t> succ_bf16(size_t(kVocab) * kRank);
    for (auto& h : pred_bf16) h = f32_to_bf16(dist(rng) * 0.40f);
    for (auto& h : succ_bf16) h = f32_to_bf16(dist(rng) * 0.40f);

    std::vector<uint8_t> pred_q4, succ_q4;
    fill_q4_codebook(pred_q4, kVocab, kRank, 0);
    fill_q4_codebook(succ_q4, kVocab, kRank, 5);

    Buffer d_hp(hp), d_unary(unary), d_tok(tok.size() * sizeof(int32_t));
    d_tok.put(tok.data(), tok.size() * sizeof(int32_t));
    Buffer d_anc(anchor_meta.size() * sizeof(int32_t));
    d_anc.put(anchor_meta.data(), anchor_meta.size() * sizeof(int32_t));
    Buffer d_pbf(pred_bf16.size() * 2u), d_sbf(succ_bf16.size() * 2u);
    d_pbf.put(pred_bf16.data(), pred_bf16.size() * 2u);
    d_sbf.put(succ_bf16.data(), succ_bf16.size() * 2u);
    Buffer d_pq4(pred_q4.size()), d_sq4(succ_q4.size());
    d_pq4.put(pred_q4.data(), pred_q4.size());
    d_sq4.put(succ_q4.data(), succ_q4.size());

    Buffer d_out(size_t(kReqs) * 32u * sizeof(int32_t));
    Buffer d_draw_meta(size_t(kReqs) * 8u * sizeof(int32_t));
    Buffer d_q_ids(size_t(kQTotal + kGuard) * sizeof(int32_t));
    Buffer d_q_p(size_t(kQTotal + kGuard) * sizeof(float));

    constexpr int32_t kCanaryId = 0x5a5a2468;
    constexpr float kCanaryP = -91.5f;
    auto reset_outputs = [&]() {
        std::vector<int32_t> zout(size_t(kReqs) * 32u, 0x11111111);
        std::vector<int32_t> ci(size_t(kQTotal + kGuard), kCanaryId);
        std::vector<float> cp(size_t(kQTotal + kGuard), kCanaryP);
        d_out.put(zout.data(), zout.size() * sizeof(int32_t));
        d_q_ids.put(ci.data(), ci.size() * sizeof(int32_t));
        d_q_p.put(cp.data(), cp.size() * sizeof(float));
    };

    for (int cb_q4 = 0; cb_q4 <= 1; ++cb_q4) {
        const void* pred_p = cb_q4 ? d_pq4.ptr : d_pbf.ptr;
        const void* succ_p = cb_q4 ? d_sq4.ptr : d_sbf.ptr;
        const char* cb_lbl = cb_q4 ? "q4" : "bf16";

        // ---- Test 1: Greedy byte-identity (has_draw_meta=0 vs has_draw_meta=1 with draw_temp=0.0f) ----
        reset_outputs();
        p::metal_detail::dispatch_df2_select_batch_test(
            cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
            d_anc.as<int32_t>(), d_out.as<int32_t>(), kReqs, kVocab, kRank, kNd,
            kOutMult, kSoftcap, s, nullptr, nullptr, nullptr);
        ck(g::stream_synchronize(s));
        const auto greedy_null_out = d_out.read<int32_t>(size_t(kReqs) * 32u);

        std::vector<int32_t> dm_zero(size_t(kReqs) * 8u, 0);
        for (int r = 0; r < kReqs; ++r) {
            // Non-zero seed/counter with draw_temp=0.0f MUST still stay bit-exact greedy.
            pack_batch_draw_meta(&dm_zero[size_t(r) * 8u], 0.0f, 0xdeadbeef00000001ull + uint64_t(r),
                                 777ull + uint64_t(r));
        }
        d_draw_meta.put(dm_zero.data(), dm_zero.size() * sizeof(int32_t));
        reset_outputs();
        p::metal_detail::dispatch_df2_select_batch_test(
            cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
            d_anc.as<int32_t>(), d_out.as<int32_t>(), kReqs, kVocab, kRank, kNd,
            kOutMult, kSoftcap, s, d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
        ck(g::stream_synchronize(s));
        const auto greedy_t0_out = d_out.read<int32_t>(size_t(kReqs) * 32u);
        const auto greedy_q_ids = d_q_ids.read<int32_t>(size_t(kQTotal + kGuard));
        const auto greedy_q_p = d_q_p.read<float>(size_t(kQTotal + kGuard));

        if (greedy_null_out != greedy_t0_out) {
            std::printf("FAIL Test 1 (%s): has_draw_meta=0 vs draw_temp=0.0f mismatch\n", cb_lbl);
            ++bad;
        }
        for (int r = 0; r < kReqs; ++r) {
            const auto ref = cpu_df2_select_req(
                cb_q4 != 0, hp.data() + size_t(r) * kNd * kRank, unary.data() + size_t(r) * kNd * kTopK,
                tok.data() + size_t(r) * kNd * kTopK, pred_bf16, succ_bf16, pred_q4, succ_q4,
                anchor_meta[size_t(r) * 4], kVocab, kRank, kNd, kOutMult, kSoftcap, 0.0f, 0, 0);
            for (int i = 0; i < kNd; ++i) {
                const int32_t gt = greedy_null_out[size_t(r) * 32u + size_t(i)];
                float gp = 0.0f;
                std::memcpy(&gp, &greedy_null_out[size_t(r) * 32u + 16u + size_t(i)], sizeof(float));
                if (gt != ref.tok[size_t(i)] || std::abs(gp - ref.prob[size_t(i)]) > 1e-5f) {
                    std::printf("FAIL Test 1 (%s) req %d row %d: got (%d, %g) ref (%d, %g)\n",
                                cb_lbl, r, i, gt, gp, ref.tok[size_t(i)], ref.prob[size_t(i)]);
                    ++bad;
                    break;
                }
            }
        }
        for (int k = 0; k < kQTotal + kGuard; ++k) {
            if (greedy_q_ids[size_t(k)] != kCanaryId || greedy_q_p[size_t(k)] != kCanaryP) {
                std::printf("FAIL Test 1 (%s): draw_temp=0.0f touched q buffer at %d\n", cb_lbl, k);
                ++bad;
                break;
            }
        }

        // ---- Test 2: Mixed batch (req 0 & 2 greedy, req 1 & 3 stochastic with distinct seeds) ----
        {
            std::vector<int32_t> dm_mix(size_t(kReqs) * 8u, 0);
            const float req_temps[kReqs] = {0.0f, 0.6f, 0.0f, 0.6f};
            const uint64_t req_seeds[kReqs] = {
                0x1111111111111111ull, 0x123456789abcdef0ull, 0x2222222222222222ull, 0xfedcba9876543210ull};
            const uint64_t req_ctrs[kReqs] = {0ull, 17ull, 0ull, 17ull};
            for (int r = 0; r < kReqs; ++r) {
                pack_batch_draw_meta(&dm_mix[size_t(r) * 8u], req_temps[r], req_seeds[r], req_ctrs[r]);
            }
            d_draw_meta.put(dm_mix.data(), dm_mix.size() * sizeof(int32_t));

            reset_outputs();
            p::metal_detail::dispatch_df2_select_batch_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out.as<int32_t>(), kReqs, kVocab, kRank, kNd,
                kOutMult, kSoftcap, s, d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
            ck(g::stream_synchronize(s));
            const auto mix_out = d_out.read<int32_t>(size_t(kReqs) * 32u);
            const auto mix_q_ids = d_q_ids.read<int32_t>(size_t(kQTotal + kGuard));
            const auto mix_q_p = d_q_p.read<float>(size_t(kQTotal + kGuard));

            // Second identical launch must be bit-identical (determinism).
            reset_outputs();
            p::metal_detail::dispatch_df2_select_batch_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), pred_p, succ_p,
                d_anc.as<int32_t>(), d_out.as<int32_t>(), kReqs, kVocab, kRank, kNd,
                kOutMult, kSoftcap, s, d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
            ck(g::stream_synchronize(s));
            if (d_out.read<int32_t>(size_t(kReqs) * 32u) != mix_out ||
                d_q_ids.read<int32_t>(size_t(kQTotal + kGuard)) != mix_q_ids ||
                d_q_p.read<float>(size_t(kQTotal + kGuard)) != mix_q_p) {
                std::printf("FAIL Test 2 (%s): non-deterministic replay\n", cb_lbl);
                ++bad;
            }

            // Guard tail must remain untouched.
            for (int k = kQTotal; k < kQTotal + kGuard; ++k) {
                if (mix_q_ids[size_t(k)] != kCanaryId || mix_q_p[size_t(k)] != kCanaryP) {
                    std::printf("FAIL Test 2 (%s): guard tail overwritten at %d\n", cb_lbl, k);
                    ++bad;
                    break;
                }
            }

            for (int r = 0; r < kReqs; ++r) {
                const size_t q_req_base = size_t(r) * kNd * kTopK;
                if (req_temps[r] <= 0.0f) {
                    // Greedy slot in mixed batch: bit-exact match with has_draw_meta=0 and untouched q slice.
                    if (std::memcmp(&mix_out[size_t(r) * 32u], &greedy_null_out[size_t(r) * 32u],
                                    32u * sizeof(int32_t)) != 0) {
                        std::printf("FAIL Test 2 (%s): greedy req %d drifted in mixed batch\n", cb_lbl, r);
                        ++bad;
                    }
                    for (size_t k = 0; k < size_t(kNd) * kTopK; ++k) {
                        if (mix_q_ids[q_req_base + k] != kCanaryId || mix_q_p[q_req_base + k] != kCanaryP) {
                            std::printf("FAIL Test 2 (%s): greedy req %d q slice touched at %zu\n", cb_lbl, r, k);
                            ++bad;
                            break;
                        }
                    }
                } else {
                    const auto ref = cpu_df2_select_req(
                        cb_q4 != 0, hp.data() + size_t(r) * kNd * kRank, unary.data() + size_t(r) * kNd * kTopK,
                        tok.data() + size_t(r) * kNd * kTopK, pred_bf16, succ_bf16, pred_q4, succ_q4,
                        anchor_meta[size_t(r) * 4], kVocab, kRank, kNd, kOutMult, kSoftcap,
                        req_temps[r], req_seeds[r], req_ctrs[r]);
                    for (int i = 0; i < kNd; ++i) {
                        const int32_t out_tk = mix_out[size_t(r) * 32u + size_t(i)];
                        float out_pr = 0.0f;
                        std::memcpy(&out_pr, &mix_out[size_t(r) * 32u + 16u + size_t(i)], sizeof(float));
                        double q_sum = 0.0;
                        bool found = false;
                        for (int j = 0; j < kTopK; ++j) {
                            const size_t idx = q_req_base + size_t(i) * kTopK + size_t(j);
                            const int32_t qid = mix_q_ids[idx];
                            const float qp = mix_q_p[idx];
                            const int32_t exp_id = tok[(size_t(r) * kNd + size_t(i)) * kTopK + size_t(j)];
                            if (qid != exp_id) {
                                std::printf("FAIL Test 2 (%s) req %d row %d j %d: q_id %d != %d\n",
                                            cb_lbl, r, i, j, qid, exp_id);
                                ++bad;
                                break;
                            }
                            if (!std::isfinite(qp) || qp < 0.0f) {
                                std::printf("FAIL Test 2 (%s) req %d row %d j %d: bad q_p %g\n",
                                            cb_lbl, r, i, j, qp);
                                ++bad;
                                break;
                            }
                            if (i == 0 && (qid != ref.q_ids[size_t(j)] ||
                                           std::abs(qp - ref.q_p[size_t(j)]) > 1e-5f)) {
                                std::printf("FAIL Test 2 (%s) req %d row 0 j %d: q=(%d, %g) ref=(%d, %g)\n",
                                            cb_lbl, r, j, qid, qp, ref.q_ids[size_t(j)], ref.q_p[size_t(j)]);
                                ++bad;
                                break;
                            }
                            q_sum += double(qp);
                            if (qid == out_tk && qp > 0.0f) found = true;
                        }
                        if (std::abs(q_sum - 1.0) > 1e-5) {
                            std::printf("FAIL Test 2 (%s) req %d row %d: sum(q_p)=%.8f\n", cb_lbl, r, i, q_sum);
                            ++bad;
                        }
                        if (!found) {
                            std::printf("FAIL Test 2 (%s) req %d row %d: out_tok %d not in q_ids with q_p>0\n",
                                        cb_lbl, r, i, out_tk);
                            ++bad;
                        }
                        if (i == 0 && std::abs(out_pr - ref.prob[0]) > 1e-5f) {
                            std::printf("FAIL Test 2 (%s) req %d row 0: out_prob %g != ref %g\n",
                                        cb_lbl, r, out_pr, ref.prob[0]);
                            ++bad;
                        }
                    }
                }
            }

            // Req 1 and req 3 have identical inputs but distinct seeds -> must produce distinct draft sequences.
            bool differs = false;
            for (int i = 0; i < kNd; ++i) {
                if (mix_out[size_t(1) * 32u + size_t(i)] != mix_out[size_t(3) * 32u + size_t(i)]) {
                    differs = true;
                    break;
                }
            }
            if (!differs) {
                std::printf("FAIL Test 2 (%s): distinct seeds produced identical draws\n", cb_lbl);
                ++bad;
            }
        }
    }

    if (!bad) {
        std::printf("PASS Test 1 & Test 2: greedy byte-identity (BF16/Q4) + mixed batch + seed diversity OK\n");
    }
    return bad;
}

// ============================================================================
// Test 3: Statistical exactness (N = 10,000 draws through df2_select_batch_bf16 + Sampler::verify_leviathan)
// ============================================================================
int test_statistical_exactness(g::Stream s) {
    constexpr int kVocab = 16;
    constexpr int kRank = 256;
    constexpr int kTopK = p::DFlash2Drafter::kTopK;
    constexpr int kNd = 1;
    constexpr int kBatch = 64;
    constexpr int kTotalDraws = 10000;

    // Non-uniform target logits over 16 tokens (~12x ratio between max and min p, all E_i >= 180).
    const std::vector<float> target_logits = {
        2.0f, 1.6f, 1.3f, 1.1f, 0.9f, 0.7f, 0.5f, 0.3f,
        0.2f, 0.1f, 0.0f, -0.1f, -0.2f, -0.3f, -0.4f, -0.5f};

    double p_exact[kVocab]{};
    {
        double m = target_logits[0];
        for (int t = 1; t < kVocab; ++t) m = std::max(m, double(target_logits[size_t(t)]));
        double z = 0.0;
        for (int t = 0; t < kVocab; ++t) {
            p_exact[t] = std::exp(double(target_logits[size_t(t)]) - m);
            z += p_exact[t];
        }
        for (int t = 0; t < kVocab; ++t) p_exact[t] /= z;
    }

    // Deliberately mismatched proposal scores (exercises both acceptance and rejection+residual paths).
    const float prop_unary[kTopK] = {
        -0.3f, -0.1f, 0.2f, 0.9f, 1.4f, 1.7f, 1.5f, 1.2f,
        0.8f, 0.5f, 0.2f, 0.0f, -0.2f, -0.4f, -0.5f, -0.6f};

    std::mt19937 init_rng(987654321u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<float> hp_one(kRank);
    for (float& x : hp_one) x = dist(init_rng);
    std::vector<uint16_t> pred_bf16(size_t(kVocab) * kRank);
    std::vector<uint16_t> succ_bf16(size_t(kVocab) * kRank);
    for (auto& h : pred_bf16) h = f32_to_bf16(dist(init_rng));
    for (auto& h : succ_bf16) h = f32_to_bf16(dist(init_rng));

    // Replicate identical inputs across kBatch slots; each slot gets a distinct (seed, counter).
    std::vector<float> hp(size_t(kBatch) * kRank);
    std::vector<float> unary(size_t(kBatch) * kTopK);
    std::vector<int32_t> tok(size_t(kBatch) * kTopK);
    std::vector<int32_t> anchor_meta(size_t(kBatch) * 4, 0);
    for (int r = 0; r < kBatch; ++r) {
        std::copy(hp_one.begin(), hp_one.end(), hp.data() + size_t(r) * kRank);
        std::copy(prop_unary, prop_unary + kTopK, unary.data() + size_t(r) * kTopK);
        for (int j = 0; j < kTopK; ++j) tok[size_t(r) * kTopK + size_t(j)] = j;
        anchor_meta[size_t(r) * 4] = 3;
    }

    Buffer d_hp(hp), d_unary(unary), d_tok(tok.size() * sizeof(int32_t));
    d_tok.put(tok.data(), tok.size() * sizeof(int32_t));
    Buffer d_anc(anchor_meta.size() * sizeof(int32_t));
    d_anc.put(anchor_meta.data(), anchor_meta.size() * sizeof(int32_t));
    Buffer d_pbf(pred_bf16.size() * 2u), d_sbf(succ_bf16.size() * 2u);
    d_pbf.put(pred_bf16.data(), pred_bf16.size() * 2u);
    d_sbf.put(succ_bf16.data(), succ_bf16.size() * 2u);
    Buffer d_out(size_t(kBatch) * 32u * sizeof(int32_t));
    Buffer d_draw_meta(size_t(kBatch) * 8u * sizeof(int32_t));
    Buffer d_q_ids(size_t(kBatch) * kTopK * sizeof(int32_t));
    Buffer d_q_p(size_t(kBatch) * kTopK * sizeof(float));

    p::Sampler sampler;
    p::Sampling sampling{};
    sampling.temperature = 1.0f;
    sampling.top_k = 0;
    sampling.top_p = 1.0f;
    sampling.min_p = 0.0f;
    sampling.penalty_last_n = 0;
    const std::vector<int32_t> empty_hist;
    std::mt19937_64 verify_rng(0x55aa33cc77ee1122ull);

    std::vector<int32_t> dm(size_t(kBatch) * 8u, 0);
    int counts[kVocab]{};
    int n_accepted = 0;
    int n_rejected = 0;
    int bad = 0;

    for (int base = 0; base < kTotalDraws; base += kBatch) {
        const int cur = std::min(kBatch, kTotalDraws - base);
        for (int r = 0; r < cur; ++r) {
            const uint64_t idx = uint64_t(base + r);
            pack_batch_draw_meta(&dm[size_t(r) * 8u], 0.7f, 0x9e3779b97f4a7c15ull ^ (idx * 0xbf58476d1ce4e5b9ull),
                                 idx);
        }
        d_draw_meta.put(dm.data(), size_t(cur) * 8u * sizeof(int32_t));
        p::metal_detail::dispatch_df2_select_batch_test(
            false, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), d_pbf.ptr, d_sbf.ptr,
            d_anc.as<int32_t>(), d_out.as<int32_t>(), cur, kVocab, kRank, kNd,
            1.0f, 0.0f, s, d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
        ck(g::stream_synchronize(s));

        const auto h_out = d_out.read<int32_t>(size_t(cur) * 32u);
        const auto h_q_ids = d_q_ids.read<int32_t>(size_t(cur) * kTopK);
        const auto h_q_p = d_q_p.read<float>(size_t(cur) * kTopK);

        for (int r = 0; r < cur; ++r) {
            const int32_t dtok = h_out[size_t(r) * 32u];
            int32_t final_tok = -1;
            const bool acc = sampler.verify_leviathan(
                target_logits.data(), kVocab, sampling, empty_hist, verify_rng, dtok,
                &h_q_ids[size_t(r) * kTopK], &h_q_p[size_t(r) * kTopK], kTopK, final_tok);
            if (acc) ++n_accepted;
            else ++n_rejected;
            if (final_tok < 0 || final_tok >= kVocab) {
                std::printf("FAIL Test 3: out-of-range final_tok %d\n", final_tok);
                ++bad;
            } else {
                ++counts[final_tok];
            }
        }
    }

    double chi2 = 0.0;
    for (int t = 0; t < kVocab; ++t) {
        const double exp_c = double(kTotalDraws) * p_exact[t];
        const double diff = double(counts[t]) - exp_c;
        chi2 += (diff * diff) / exp_c;
    }
    std::printf("Test 3 (N=%d, df=%d): chi2=%.3f, accepted=%d (%.1f%%), rejected=%d (%.1f%%)\n",
                kTotalDraws, kVocab - 1, chi2, n_accepted, 100.0 * n_accepted / kTotalDraws,
                n_rejected, 100.0 * n_rejected / kTotalDraws);

    if (n_accepted < 1000 || n_rejected < 1000) {
        std::printf("FAIL Test 3: insufficient accept/reject coverage (%d / %d)\n", n_accepted, n_rejected);
        ++bad;
    }
    if (!(chi2 < 45.0)) {
        std::printf("FAIL Test 3: Pearson chi2=%.3f >= 45.0 (df=15)\n", chi2);
        ++bad;
    }
    if (!bad) {
        std::printf("PASS Test 3: lossless Leviathan statistical exactness verified (chi2=%.3f < 45.0)\n", chi2);
    }
    return bad;
}

// ============================================================================
// Test 3b: Multi-step autoregressive kNd=3 statistical exactness (N = 10,000)
// ============================================================================
int test_multistep_statistical_exactness(g::Stream s) {
    constexpr int kVocab = 16;
    constexpr int kRank = 256;
    constexpr int kTopK = p::DFlash2Drafter::kTopK;
    constexpr int kNd = 3;
    constexpr int kBatch = 64;
    constexpr int kTotalDraws = 10000;

    const std::vector<float> target_logits_0 = {
        2.0f, 1.6f, 1.3f, 1.1f, 0.9f, 0.7f, 0.5f, 0.3f,
        0.2f, 0.1f, 0.0f, -0.1f, -0.2f, -0.3f, -0.4f, -0.5f};
    const std::vector<float> target_logits_1 = {
        -0.4f, -0.2f, 0.0f, 0.2f, 0.5f, 0.8f, 1.2f, 1.7f,
        1.9f, 1.4f, 1.0f, 0.6f, 0.3f, 0.1f, -0.1f, -0.3f};

    auto compute_softmax = [](const std::vector<float>& logits, double out[kVocab]) {
        double m = double(logits[0]);
        for (int t = 1; t < kVocab; ++t) m = std::max(m, double(logits[size_t(t)]));
        double z = 0.0;
        for (int t = 0; t < kVocab; ++t) {
            out[t] = std::exp(double(logits[size_t(t)]) - m);
            z += out[t];
        }
        for (int t = 0; t < kVocab; ++t) out[t] /= z;
    };
    double p0_exact[kVocab]{};
    double p1_exact[kVocab]{};
    compute_softmax(target_logits_0, p0_exact);
    compute_softmax(target_logits_1, p1_exact);

    const float prop_unary[kNd][kTopK] = {
        {-0.2f, 0.0f, 0.3f, 0.9f, 1.4f, 1.6f, 1.4f, 1.1f, 0.7f, 0.4f, 0.2f, 0.0f, -0.2f, -0.3f, -0.4f, -0.5f},
        {0.5f, 0.7f, 0.9f, 1.1f, 1.2f, 0.9f, 0.6f, 0.3f, 0.1f, -0.1f, -0.2f, 0.2f, 0.4f, 0.6f, 0.3f, 0.0f},
        {0.1f, 0.2f, 0.4f, 0.6f, 0.8f, 1.0f, 0.8f, 0.6f, 0.4f, 0.2f, 0.0f, -0.1f, -0.2f, -0.3f, -0.4f, -0.5f},
    };

    std::mt19937 init_rng(135792468u);
    std::uniform_real_distribution<float> dist(-0.45f, 0.45f);

    std::vector<float> hp_one(size_t(kNd) * kRank);
    for (float& x : hp_one) x = dist(init_rng);
    std::vector<uint16_t> pred_bf16(size_t(kVocab) * kRank);
    std::vector<uint16_t> succ_bf16(size_t(kVocab) * kRank);
    for (auto& h : pred_bf16) h = f32_to_bf16(dist(init_rng));
    for (auto& h : succ_bf16) h = f32_to_bf16(dist(init_rng));

    std::vector<float> hp(size_t(kBatch) * kNd * kRank);
    std::vector<float> unary(size_t(kBatch) * kNd * kTopK);
    std::vector<int32_t> tok(size_t(kBatch) * kNd * kTopK);
    std::vector<int32_t> anchor_meta(size_t(kBatch) * 4, 0);
    for (int r = 0; r < kBatch; ++r) {
        std::copy(hp_one.begin(), hp_one.end(), hp.data() + size_t(r) * kNd * kRank);
        for (int i = 0; i < kNd; ++i) {
            std::copy(prop_unary[i], prop_unary[i] + kTopK,
                      unary.data() + (size_t(r) * kNd + size_t(i)) * kTopK);
            for (int j = 0; j < kTopK; ++j) {
                tok[(size_t(r) * kNd + size_t(i)) * kTopK + size_t(j)] = j;
            }
        }
        anchor_meta[size_t(r) * 4] = 5;
    }

    Buffer d_hp(hp), d_unary(unary), d_tok(tok.size() * sizeof(int32_t));
    d_tok.put(tok.data(), tok.size() * sizeof(int32_t));
    Buffer d_anc(anchor_meta.size() * sizeof(int32_t));
    d_anc.put(anchor_meta.data(), anchor_meta.size() * sizeof(int32_t));
    Buffer d_pbf(pred_bf16.size() * 2u), d_sbf(succ_bf16.size() * 2u);
    d_pbf.put(pred_bf16.data(), pred_bf16.size() * 2u);
    d_sbf.put(succ_bf16.data(), succ_bf16.size() * 2u);
    Buffer d_out(size_t(kBatch) * 32u * sizeof(int32_t));
    Buffer d_draw_meta(size_t(kBatch) * 8u * sizeof(int32_t));
    Buffer d_q_ids(size_t(kBatch) * kNd * kTopK * sizeof(int32_t));
    Buffer d_q_p(size_t(kBatch) * kNd * kTopK * sizeof(float));

    p::Sampler sampler;
    p::Sampling sampling{};
    sampling.temperature = 1.0f;
    sampling.top_k = 0;
    sampling.top_p = 1.0f;
    sampling.min_p = 0.0f;
    sampling.penalty_last_n = 0;
    const std::vector<int32_t> empty_hist;
    std::mt19937_64 verify_rng(0xa5a55a5a12345678ull);

    std::vector<int32_t> dm(size_t(kBatch) * 8u, 0);
    int counts0[kVocab]{};
    int counts1[kVocab]{};
    int counts1_cond[kVocab]{};
    int n_acc0 = 0, n_rej0 = 0;
    int n_acc1 = 0, n_rej1 = 0;
    int n_cond1 = 0;
    float q1_p0_min = 2.0f, q1_p0_max = -1.0f;
    int bad = 0;

    for (int base = 0; base < kTotalDraws; base += kBatch) {
        const int cur = std::min(kBatch, kTotalDraws - base);
        for (int r = 0; r < cur; ++r) {
            const uint64_t idx = uint64_t(base + r);
            pack_batch_draw_meta(&dm[size_t(r) * 8u], 0.75f,
                                 0x632be59bd9b4e019ull ^ (idx * 0x94d049bb133111ebull), idx * 4ull);
        }
        d_draw_meta.put(dm.data(), size_t(cur) * 8u * sizeof(int32_t));
        p::metal_detail::dispatch_df2_select_batch_test(
            false, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), d_pbf.ptr, d_sbf.ptr,
            d_anc.as<int32_t>(), d_out.as<int32_t>(), cur, kVocab, kRank, kNd,
            1.0f, 0.0f, s, d_draw_meta.as<int32_t>(), d_q_ids.as<int32_t>(), d_q_p.as<float>());
        ck(g::stream_synchronize(s));

        const auto h_out = d_out.read<int32_t>(size_t(cur) * 32u);
        const auto h_q_ids = d_q_ids.read<int32_t>(size_t(cur) * kNd * kTopK);
        const auto h_q_p = d_q_p.read<float>(size_t(cur) * kNd * kTopK);

        for (int r = 0; r < cur; ++r) {
            const size_t q0_off = (size_t(r) * kNd + 0u) * kTopK;
            const size_t q1_off = (size_t(r) * kNd + 1u) * kTopK;
            const size_t q2_off = (size_t(r) * kNd + 2u) * kTopK;
            const int32_t d0 = h_out[size_t(r) * 32u + 0u];
            const int32_t d1 = h_out[size_t(r) * 32u + 1u];
            const int32_t d2 = h_out[size_t(r) * 32u + 2u];

            int32_t tok0 = -1;
            const bool acc0 = sampler.verify_leviathan(
                target_logits_0.data(), kVocab, sampling, empty_hist, verify_rng, d0,
                &h_q_ids[q0_off], &h_q_p[q0_off], kTopK, tok0);
            if (acc0) ++n_acc0;
            else ++n_rej0;
            if (tok0 < 0 || tok0 >= kVocab) ++bad;
            else ++counts0[tok0];

            q1_p0_min = std::min(q1_p0_min, h_q_p[q1_off]);
            q1_p0_max = std::max(q1_p0_max, h_q_p[q1_off]);

            int32_t tok1 = -1;
            const bool acc1 = sampler.verify_leviathan(
                target_logits_1.data(), kVocab, sampling, empty_hist, verify_rng, d1,
                &h_q_ids[q1_off], &h_q_p[q1_off], kTopK, tok1);
            if (acc1) ++n_acc1;
            else ++n_rej1;
            if (tok1 < 0 || tok1 >= kVocab) {
                ++bad;
            } else {
                ++counts1[tok1];
                if (acc0) {
                    ++counts1_cond[tok1];
                    ++n_cond1;
                }
            }

            // Sanity-check step i=2 normalization and draw membership.
            double q2_sum = 0.0;
            bool d2_ok = false;
            for (int j = 0; j < kTopK; ++j) {
                q2_sum += double(h_q_p[q2_off + size_t(j)]);
                if (h_q_ids[q2_off + size_t(j)] == d2 && h_q_p[q2_off + size_t(j)] > 0.0f) d2_ok = true;
            }
            if (std::abs(q2_sum - 1.0) > 1e-5 || !d2_ok) ++bad;
        }
    }

    auto calc_chi2 = [](const int counts[kVocab], const double p_exp[kVocab], int n) -> double {
        double c2 = 0.0;
        for (int t = 0; t < kVocab; ++t) {
            const double e = double(n) * p_exp[t];
            const double d = double(counts[t]) - e;
            c2 += (d * d) / e;
        }
        return c2;
    };
    const double chi2_0 = calc_chi2(counts0, p0_exact, kTotalDraws);
    const double chi2_1 = calc_chi2(counts1, p1_exact, kTotalDraws);
    const double chi2_1_cond = (n_cond1 > 0) ? calc_chi2(counts1_cond, p1_exact, n_cond1) : 1e9;
    std::printf("Test 3b (kNd=%d, N=%d): chi2_0=%.3f (acc=%.1f%%), chi2_1=%.3f (acc=%.1f%%), "
                "chi2_1|acc0=%.3f (n=%d), q1_p0_span=%.4f\n",
                kNd, kTotalDraws, chi2_0, 100.0 * n_acc0 / kTotalDraws,
                chi2_1, 100.0 * n_acc1 / kTotalDraws, chi2_1_cond, n_cond1, q1_p0_max - q1_p0_min);

    if (n_acc0 < 1000 || n_rej0 < 1000 || n_acc1 < 1000 || n_rej1 < 1000 || n_cond1 < 1000) {
        std::printf("FAIL Test 3b: insufficient accept/reject coverage\n");
        ++bad;
    }
    if (!((q1_p0_max - q1_p0_min) > 0.01f)) {
        std::printf("FAIL Test 3b: q_1 did not vary with autoregressive prev=d_0 (span=%g)\n",
                    q1_p0_max - q1_p0_min);
        ++bad;
    }
    if (!(chi2_0 < 45.0) || !(chi2_1 < 45.0) || !(chi2_1_cond < 45.0)) {
        std::printf("FAIL Test 3b: chi2 exceeded 45.0 (chi2_0=%.3f, chi2_1=%.3f, chi2_1|acc0=%.3f)\n",
                    chi2_0, chi2_1, chi2_1_cond);
        ++bad;
    }
    if (!bad) {
        std::printf("PASS Test 3b: multi-step autoregressive kNd=3 statistical exactness verified\n");
    }
    return bad;
}

// ============================================================================
// Test 4: BatchDFlash2DrawContext RAII guard, TLS capture & causal budget invariance
// ============================================================================
int test_causal_budget_invariance() {
    int bad = 0;
    constexpr int kLanes = 4;
    constexpr int kAvail = 7;

    p::ConcaveStepCostModel cost(256, 8, 64);
    cost.observe_step(4, 10.0, 2.0);
    cost.observe_step(16, 15.0, 2.0);
    cost.observe_step(32, 24.0, 2.0);

    p::MultiLaneDepthCalibrator cal;
    for (int s = 0; s < 8; ++s) {
        cal.observe_lane(p::kBatchLeviathanCausalProbs, 5, 3, 5);
    }

    const float probs_hi[kAvail] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
    const float probs_lo[kAvail] = {0.15f, 0.15f, 0.15f, 0.15f, 0.15f, 0.15f, 0.15f};

    p::LaneDraftInput direct_a[kLanes]{};
    p::LaneDraftInput direct_b[kLanes]{};
    p::LaneDraftInput causal_a[kLanes]{};
    p::LaneDraftInput causal_b[kLanes]{};
    for (int i = 0; i < kLanes; ++i) {
        direct_a[i] = p::LaneDraftInput{(i < 2) ? probs_hi : probs_lo, kAvail, 128, 1024, 8, false};
        direct_b[i] = p::LaneDraftInput{(i < 2) ? probs_lo : probs_hi, kAvail, 128, 1024, 8, false};
        causal_a[i] = p::LaneDraftInput{p::kBatchLeviathanCausalProbs, kAvail, 128, 1024, 8, false};
        causal_b[i] = p::LaneDraftInput{p::kBatchLeviathanCausalProbs, kAvail, 128, 1024, 8, false};
    }

    p::BatchBudgetAllocator alloc;
    const auto p_dir_a = alloc.allocate(direct_a, kLanes, 16, cost, cal, false, 2.0, false);
    const auto p_dir_b = alloc.allocate(direct_b, kLanes, 16, cost, cal, false, 2.0, false);
    if (p_dir_a.win_counts == p_dir_b.win_counts) {
        std::printf("FAIL Test 4b: allocator unexpectedly insensitive to direct out_prob\n");
        ++bad;
    }

    for (bool snap : {false, true}) {
        const auto p_cau_a = alloc.allocate(causal_a, kLanes, 16, cost, cal, false, 2.0, snap);
        const auto p_cau_b = alloc.allocate(causal_b, kLanes, 16, cost, cal, false, 2.0, snap);
        if (p_cau_a.win_counts != p_cau_b.win_counts || p_cau_a.total_rows != p_cau_b.total_rows ||
            p_cau_a.total_rows <= kLanes) {
            std::printf("FAIL Test 4b (snap=%d): causal budget allocation failed (rows=%d vs %d)\n",
                        int(snap), p_cau_a.total_rows, p_cau_b.total_rows);
            ++bad;
        }
    }
    if (!bad) {
        std::printf("PASS Test 4b: causal kBatchLeviathanCausalProbs budget allocation invariance OK\n");
    }
    return bad;
}
int test_draw_ctx_lifecycle() {
    int bad = 0;
    auto& ctx = p::batch_dflash2_draw_context();
    ctx.clear();

    // RAII clear on normal scope exit + cross-thread read of captured main-thread pointer.
    {
        p::BatchDFlash2DrawGuard guard;
        ctx.active = true;
        ctx.n_reqs = 2;
        ctx.chunk_off = 1;
        ctx.draw_temp[0] = 0.4f;
        ctx.draw_temp[1] = 0.0f;
        ctx.seed[0] = 42ull;
        ctx.counter[0] = 99ull;
        ctx.stride_d = 7;
        ctx.valid = true;
        ctx.q_ids[0] = 77;
        ctx.q_p[0] = 0.5f;

        const p::BatchDFlash2DrawContext* main_ptr = &ctx;
        bool worker_ok = false;
        std::thread worker([main_ptr, &worker_ok]() {
            const auto& tls = p::batch_dflash2_draw_context();
            worker_ok = (!tls.active && !tls.valid && main_ptr->active && main_ptr->valid &&
                         main_ptr->n_reqs == 2 && main_ptr->q_ids[0] == 77 && main_ptr->q_p[0] == 0.5f);
        });
        worker.join();
        if (!worker_ok) {
            std::printf("FAIL Test 4: cross-thread pointer capture / TLS isolation failed\n");
            ++bad;
        }
    }
    if (ctx.active || ctx.valid || ctx.n_reqs != 0 || ctx.chunk_off != 0 ||
        ctx.draw_temp[0] != 0.0f || ctx.seed[0] != 0 || ctx.counter[0] != 0) {
        std::printf("FAIL Test 4: BatchDFlash2DrawGuard did not clear context on scope exit\n");
        ++bad;
    }

    // RAII clear on thrown exception.
    try {
        p::BatchDFlash2DrawGuard guard;
        ctx.active = true;
        ctx.n_reqs = 1;
        ctx.draw_temp[0] = 0.8f;
        ctx.valid = true;
        throw std::runtime_error("simulated error");
    } catch (const std::runtime_error&) {
    }
    if (ctx.active || ctx.valid || ctx.n_reqs != 0 || ctx.draw_temp[0] != 0.0f) {
        std::printf("FAIL Test 4: BatchDFlash2DrawGuard did not clear context on exception\n");
        ++bad;
    }
    if (!bad) {
        std::printf("PASS Test 4: BatchDFlash2DrawContext RAII & cross-thread pointer capture OK\n");
    }
    return bad;
}

}  // namespace

int main() {
    int bad = 0;
    bad += test_draw_ctx_lifecycle();
    bad += test_causal_budget_invariance();
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    bad += test_greedy_and_mixed_batch(s);
    bad += test_statistical_exactness(s);
    bad += test_multistep_statistical_exactness(s);
    ck(g::stream_destroy(s));
    if (bad) {
        std::printf("FAILED: %d total errors\n", bad);
        return 1;
    }
    std::printf("ALL poly_batch_leviathan_test TESTS PASSED\n");
    return 0;
}
