// src/poly/tree_leviathan_simd_test.cpp - Exhaustive parity & edge-case tests for SIMD-accelerated
// score_df2_bilinear_row (BF16 arbitrary/odd/heap ranks, Q4_0 block-of-32 + subnormal/zero/negative
// FP16 scales, top_k prefetch boundary cases, out_mult/softcap, and greedy tie-breaking).
#include "tree_leviathan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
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

inline uint16_t f32_to_bf16(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_to_f32_ref(uint16_t h) noexcept {
    const uint32_t u = static_cast<uint32_t>(h) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float fp16_to_f32_ref(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp = (h >> 10u) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    if (exp == 0u) {
        if (frac == 0u) {
            float f = 0.0f;
            std::memcpy(&f, &sign, sizeof(f));
            return f;
        }
        const float v = static_cast<float>(frac) * (1.0f / 16777216.0f);
        return sign ? -v : v;
    }
    const uint32_t bits = (exp == 31u) ? (sign | 0x7F800000u | (frac << 13u))
                                       : (sign | ((exp + 112u) << 23u) | (frac << 13u));
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

void dequant_q4_0_ref(const uint8_t* row, int rank, std::vector<float>& out) {
    out.resize(static_cast<size_t>(rank));
    const int nb = rank >> 5;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * 18u;
        const uint16_t d16 = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8u);
        const float d = fp16_to_f32_ref(d16);
        const int base = b << 5;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = blk[2 + j];
            out[static_cast<size_t>(base + j)] = static_cast<float>(static_cast<int>(byte & 15u) - 8) * d;
            out[static_cast<size_t>(base + 16 + j)] = static_cast<float>(static_cast<int>(byte >> 4u) - 8) * d;
        }
    }
}

void verify_bf16_rank(int rank, int top_k, float out_mult, float softcap, float draw_temp, std::mt19937& rng) {
    constexpr int kVocab = 24;
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> hsel(static_cast<size_t>(rank));
    for (float& x : hsel) x = dist(rng);
    std::vector<float> topval(static_cast<size_t>(top_k));
    std::vector<int32_t> toptok(static_cast<size_t>(top_k));
    for (int j = 0; j < top_k; ++j) {
        topval[static_cast<size_t>(j)] = dist(rng) * 2.0f;
        toptok[static_cast<size_t>(j)] = (top_k >= 4 && j == top_k - 1) ? -1 : ((j * 5 + 1) % kVocab);
    }

    std::vector<uint16_t> pred(static_cast<size_t>(kVocab) * static_cast<size_t>(rank));
    std::vector<uint16_t> succ(static_cast<size_t>(kVocab) * static_cast<size_t>(rank));
    for (uint16_t& w : pred) w = f32_to_bf16(dist(rng));
    for (uint16_t& w : succ) w = f32_to_bf16(dist(rng));

    Df2BatchSelectorView view{};
    view.hsel = hsel.data();
    view.topval = topval.data();
    view.toptok = toptok.data();
    view.pred_cb = pred.data();
    view.succ_cb = succ.data();
    view.cb_q4 = false;
    view.n_reqs = 1;
    view.stride_d = 1;
    view.rank = rank;
    view.top_k = top_k;
    view.vocab_size = kVocab;
    view.out_mult = out_mult;
    view.softcap = softcap;

    const int prev = 3;
    TreeNodeProposal got{};
    check(score_df2_bilinear_row(view, 0, 0, prev, draw_temp, got), "bf16 score_df2_bilinear_row");
    check(got.q_n == top_k, "bf16 q_n == top_k");

    double sc[16];
    double bv = -1e300;
    int bj = -1;
    for (int j = 0; j < top_k; ++j) {
        const int t = toptok[static_cast<size_t>(j)];
        if (t < 0 || t >= kVocab) {
            sc[j] = -std::numeric_limits<double>::infinity();
            continue;
        }
        double dot = 0.0;
        for (int d = 0; d < rank; ++d) {
            const double pv = static_cast<double>(bf16_to_f32_ref(pred[static_cast<size_t>(prev * rank + d)])) *
                              static_cast<double>(hsel[static_cast<size_t>(d)]);
            dot += static_cast<double>(bf16_to_f32_ref(succ[static_cast<size_t>(t * rank + d)])) * pv;
        }
        double s = static_cast<double>(topval[static_cast<size_t>(j)]) * static_cast<double>(out_mult) + dot;
        if (softcap > 0.0f) s = static_cast<double>(softcap) * std::tanh(s / static_cast<double>(softcap));
        sc[j] = s;
        if (bj < 0 || s > bv || (s == bv && t < toptok[static_cast<size_t>(bj)])) {
            bv = s;
            bj = j;
        }
    }

    double ref_p[16]{};
    if (draw_temp > 0.0f) {
        double z = 0.0;
        for (int j = 0; j < top_k; ++j) {
            if (std::isfinite(sc[j])) {
                ref_p[j] = std::exp((sc[j] - bv) / static_cast<double>(draw_temp));
                z += ref_p[j];
            }
        }
        for (int j = 0; j < top_k; ++j) ref_p[j] /= z;
    } else {
        ref_p[bj] = 1.0;
    }

    double max_err = 0.0;
    for (int j = 0; j < top_k; ++j) {
        check(got.q_ids[j] == toptok[static_cast<size_t>(j)], "bf16 id match");
        max_err = std::max(max_err, std::fabs(static_cast<double>(got.q_p[j]) - ref_p[j]));
    }
    check(max_err < 1e-5, "bf16 max_err < 1e-5");
}

void verify_q4_rank_and_special_scales(int rank, int top_k, float out_mult, float softcap, float draw_temp,
                                       std::mt19937& rng) {
    constexpr int kVocab = 24;
    const int nb = rank >> 5;
    const size_t rb = static_cast<size_t>(nb) * 18u;
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    // Mix normal, negative, zero, negative-zero, and subnormal binary16 scales.
    const uint16_t special_scales[] = {
        0x0000u,  // +0.0
        0x8000u,  // -0.0
        0x0001u,  // smallest positive subnormal
        0x03FFu,  // largest positive subnormal
        0x8001u,  // smallest negative subnormal
        0x3400u,  // 0.25
        0xB400u,  // -0.25
        0x3C00u,  // 1.0
        0xBC00u,  // -1.0
        0x2E66u,  // ~0.1
    };
    constexpr int kNumScales = static_cast<int>(sizeof(special_scales) / sizeof(special_scales[0]));

    std::vector<float> hsel(static_cast<size_t>(rank));
    for (float& x : hsel) x = dist(rng);
    std::vector<float> topval(static_cast<size_t>(top_k));
    std::vector<int32_t> toptok(static_cast<size_t>(top_k));
    for (int j = 0; j < top_k; ++j) {
        topval[static_cast<size_t>(j)] = dist(rng) * 2.0f;
        if (top_k >= 5 && j == top_k - 2) toptok[static_cast<size_t>(j)] = kVocab;  // OOB positive
        else if (top_k >= 4 && j == top_k - 1) toptok[static_cast<size_t>(j)] = -1; // OOB negative
        else toptok[static_cast<size_t>(j)] = (j * 7 + 2) % kVocab;
    }

    std::vector<uint8_t> pred(static_cast<size_t>(kVocab) * rb);
    std::vector<uint8_t> succ(static_cast<size_t>(kVocab) * rb);
    for (int v = 0; v < kVocab; ++v) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* pblk = pred.data() + static_cast<size_t>(v) * rb + static_cast<size_t>(b) * 18u;
            uint8_t* sblk = succ.data() + static_cast<size_t>(v) * rb + static_cast<size_t>(b) * 18u;
            const uint16_t pd = special_scales[(v + b) % kNumScales];
            const uint16_t sd = special_scales[(v * 3 + b + 1) % kNumScales];
            pblk[0] = static_cast<uint8_t>(pd & 0xFFu);
            pblk[1] = static_cast<uint8_t>(pd >> 8u);
            sblk[0] = static_cast<uint8_t>(sd & 0xFFu);
            sblk[1] = static_cast<uint8_t>(sd >> 8u);
            for (int j = 0; j < 16; ++j) {
                pblk[2 + j] = static_cast<uint8_t>(byte_dist(rng));
                sblk[2 + j] = static_cast<uint8_t>(byte_dist(rng));
            }
        }
    }

    Df2BatchSelectorView view{};
    view.hsel = hsel.data();
    view.topval = topval.data();
    view.toptok = toptok.data();
    view.pred_cb = pred.data();
    view.succ_cb = succ.data();
    view.cb_q4 = true;
    view.n_reqs = 1;
    view.stride_d = 1;
    view.rank = rank;
    view.top_k = top_k;
    view.vocab_size = kVocab;
    view.out_mult = out_mult;
    view.softcap = softcap;

    const int prev = 5;
    TreeNodeProposal got{};
    check(score_df2_bilinear_row(view, 0, 0, prev, draw_temp, got), "q4 score_df2_bilinear_row");
    check(got.q_n == top_k, "q4 q_n == top_k");

    std::vector<float> pref, sref;
    dequant_q4_0_ref(pred.data() + static_cast<size_t>(prev) * rb, rank, pref);

    double sc[16];
    double bv = -1e300;
    int bj = -1;
    for (int j = 0; j < top_k; ++j) {
        const int t = toptok[static_cast<size_t>(j)];
        if (t < 0 || t >= kVocab) {
            sc[j] = -std::numeric_limits<double>::infinity();
            continue;
        }
        dequant_q4_0_ref(succ.data() + static_cast<size_t>(t) * rb, rank, sref);
        double dot = 0.0;
        for (int d = 0; d < rank; ++d) {
            dot += static_cast<double>(sref[static_cast<size_t>(d)]) *
                   (static_cast<double>(pref[static_cast<size_t>(d)]) * static_cast<double>(hsel[static_cast<size_t>(d)]));
        }
        double s = static_cast<double>(topval[static_cast<size_t>(j)]) * static_cast<double>(out_mult) + dot;
        if (softcap > 0.0f) s = static_cast<double>(softcap) * std::tanh(s / static_cast<double>(softcap));
        sc[j] = s;
        if (bj < 0 || s > bv || (s == bv && t < toptok[static_cast<size_t>(bj)])) {
            bv = s;
            bj = j;
        }
    }

    double ref_p[16]{};
    if (draw_temp > 0.0f) {
        double z = 0.0;
        for (int j = 0; j < top_k; ++j) {
            if (std::isfinite(sc[j])) {
                ref_p[j] = std::exp((sc[j] - bv) / static_cast<double>(draw_temp));
                z += ref_p[j];
            }
        }
        for (int j = 0; j < top_k; ++j) ref_p[j] /= z;
    } else {
        ref_p[bj] = 1.0;
    }

    double max_err = 0.0;
    for (int j = 0; j < top_k; ++j) {
        check(got.q_ids[j] == toptok[static_cast<size_t>(j)], "q4 id match");
        max_err = std::max(max_err, std::fabs(static_cast<double>(got.q_p[j]) - ref_p[j]));
    }
    check(max_err < 1e-5, "q4 max_err < 1e-5");
}

void verify_greedy_tie_break() {
    // Identical zero rows -> identical score -> smaller token id must win deterministically.
    constexpr int kRank = 64;
    constexpr int kVocab = 8;
    std::vector<float> hsel(kRank, 1.0f);
    std::vector<float> topval = {2.5f, 2.5f, 2.5f};
    std::vector<int32_t> toptok = {6, 2, 4};
    std::vector<uint8_t> zeros_q4(static_cast<size_t>(kVocab) * 2u * 18u, 0u);
    std::vector<uint16_t> zeros_bf16(static_cast<size_t>(kVocab) * kRank, 0u);

    for (bool q4 : {false, true}) {
        Df2BatchSelectorView view{};
        view.hsel = hsel.data();
        view.topval = topval.data();
        view.toptok = toptok.data();
        view.pred_cb = q4 ? static_cast<const void*>(zeros_q4.data()) : static_cast<const void*>(zeros_bf16.data());
        view.succ_cb = q4 ? static_cast<const void*>(zeros_q4.data()) : static_cast<const void*>(zeros_bf16.data());
        view.cb_q4 = q4;
        view.n_reqs = 1;
        view.stride_d = 1;
        view.rank = kRank;
        view.top_k = 3;
        view.vocab_size = kVocab;
        view.out_mult = 1.0f;
        view.softcap = 0.0f;
        TreeNodeProposal got{};
        check(score_df2_bilinear_row(view, 0, 0, 0, 0.0f, got), "greedy tie score");
        check(got.q_p[0] == 0.0f && got.q_p[1] == 1.0f && got.q_p[2] == 0.0f, "smallest tok id wins tie");
    }
}

}  // namespace

int main() {
    std::mt19937 rng(20270102);

    const int bf16_ranks[] = {1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 127, 256, 512, 513, 1024};
    for (int r : bf16_ranks) {
        verify_bf16_rank(r, 16, 1.0f, 0.0f, 0.6f, rng);
        verify_bf16_rank(r, 7, 1.25f, 25.0f, 0.7f, rng);
    }
    for (int tk : {1, 2, 3, 5, 16}) {
        verify_bf16_rank(65, tk, 1.0f, 0.0f, 0.0f, rng);
    }

    const int q4_ranks[] = {32, 64, 96, 128, 256, 512, 1024};
    for (int r : q4_ranks) {
        verify_q4_rank_and_special_scales(r, 16, 1.0f, 0.0f, 0.6f, rng);
        verify_q4_rank_and_special_scales(r, 9, 0.9f, 20.0f, 0.8f, rng);
    }
    for (int tk : {1, 2, 3, 5, 16}) {
        verify_q4_rank_and_special_scales(256, tk, 1.0f, 0.0f, 0.0f, rng);
    }

    verify_greedy_tie_break();

    if (g_fail != 0) {
        std::fprintf(stderr, "tree_leviathan_simd_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("tree_leviathan_simd_test: ALL PASSED\n");
    return 0;
}
