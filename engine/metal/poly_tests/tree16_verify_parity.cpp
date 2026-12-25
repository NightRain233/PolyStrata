// metal/poly_tests/tree16_verify_parity.cpp - CPU reference parity tests for Metal solo PolyTreeSpec16 verify kernels.
#include "test_utils.hpp"
#include "dflash2_poly.hpp"
#include "guesses.hpp"
#include "poly_tree.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/quant/fp16.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <random>
#include <vector>

namespace p = strata::poly;
namespace g = strata::gpu;

namespace {

inline float sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }

inline float bf16_to_f32(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline uint16_t cpu_encode_qsa_score_u16(float sc, bool masked) {
    if (masked || !(sc > 0.0f)) {
        return (masked || !(sc == sc) || sc < 0.0f) ? uint16_t(0u) : uint16_t(1u);
    }
    const float clamped = std::min(sc, 65504.0f);
    return uint16_t(1u + uint32_t(strata::quant::fp32_to_fp16(clamped)));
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

void cpu_df2_select_tree16(bool q4, const std::vector<float>& hp, const std::vector<float>& unary,
                           const std::vector<int32_t>& tok, const std::vector<uint16_t>& pred_bf16,
                           const std::vector<uint16_t>& succ_bf16, const std::vector<uint8_t>& pred_q4,
                           const std::vector<uint8_t>& succ_q4, int32_t anchor, int64_t vocab_size,
                           int rank, int rows, int max_width, int target_nodes,
                           float out_mult, float softcap, float tree_temp, float depth_decay,
                           std::vector<int32_t>& out_tok, std::vector<float>& out_prob, p::PolyTreeSpec16& out_tree,
                           int raw_w0 = 0, int raw_w1 = 0, int raw_w2 = 0, int raw_off_pm = 0) {
    constexpr int kTopK = 16;
    out_tok.assign(16, 0);
    out_prob.assign(16, 0.0f);
    std::memset(&out_tree, 0, sizeof(out_tree));

    auto score_row = [&](int s, int prev, float sc_out[kTopK]) {
        std::vector<float> vp(static_cast<size_t>(rank));
        for (int i = 0; i < rank; ++i) {
            const float pr = q4 ? cpu_q4row_at(pred_q4.data() + size_t(prev) * size_t((rank >> 5) * 18), i)
                                : bf16_to_f32(pred_bf16[size_t(prev) * size_t(rank) + size_t(i)]);
            vp[size_t(i)] = pr * hp[size_t(s) * size_t(rank) + size_t(i)];
        }
        for (int j = 0; j < kTopK; ++j) {
            const int32_t t = tok[size_t(s) * kTopK + size_t(j)];
            const bool valid = t >= 0 && int64_t(t) < vocab_size;
            if (!valid) {
                sc_out[j] = -std::numeric_limits<float>::infinity();
                continue;
            }
            float acc = 0.0f;
            for (int i = 0; i < rank; ++i) {
                const float sr = q4 ? cpu_q4row_at(succ_q4.data() + size_t(t) * size_t((rank >> 5) * 18), i)
                                    : bf16_to_f32(succ_bf16[size_t(t) * size_t(rank) + size_t(i)]);
                acc += sr * vp[size_t(i)];
            }
            float val = unary[size_t(s) * kTopK + size_t(j)] * out_mult + acc;
            if (softcap > 0.0f) val = softcap * std::tanh(val / softcap);
            sc_out[j] = val;
        }
    };

    const bool use_tree = (rows >= 2 && rows <= 7 && target_nodes >= 2 && tree_temp > 0.0f &&
                           (max_width >= 2 || raw_w0 >= 2));
    int32_t anc = (anchor >= 0 && int64_t(anchor) < vocab_size) ? anchor : 0;

    if (!use_tree) {
        const int lin_rows = std::clamp(std::min(rows, std::max(0, target_nodes - 1)), 0, 7);
        p::fill_linear_poly_tree16(&out_tree, lin_rows + 1);
        int32_t prev = anc;
        for (int i = 0; i < lin_rows; ++i) {
            float sc[kTopK];
            score_row(i, prev, sc);
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kTopK; ++j) {
                if (sc[j] > bv || (sc[j] == bv && tok[size_t(i) * kTopK + size_t(j)] < tok[size_t(i) * kTopK + size_t(bj)])) {
                    bv = sc[j];
                    bj = j;
                }
            }
            float z = 0.0f;
            for (int j = 0; j < kTopK; ++j) z += std::isinf(sc[j]) ? 0.0f : std::exp(sc[j] - bv);
            const int32_t tk = tok[size_t(i) * kTopK + size_t(bj)];
            out_tok[size_t(i)] = tk;
            out_prob[size_t(i)] = z > 0.0f ? (1.0f / z) : 0.0f;
            prev = (tk >= 0 && int64_t(tk) < vocab_size) ? tk : 0;
        }
        return;
    }

    const int clamped_target = std::clamp(target_nodes, 2, 16);
    const int max_drafts_to_add = clamped_target - 1;
    const int width_cap = std::clamp(max_width, 2, 4);
    const bool depth_adapt = (raw_w0 > 0);
    const int width_d0 = depth_adapt ? std::clamp(raw_w0, 2, 8) : width_cap;
    const int width_d1 = (depth_adapt && raw_w1 > 0) ? std::clamp(raw_w1, 1, 6) : width_cap;
    const int width_d2 = (depth_adapt && raw_w2 > 0) ? std::clamp(raw_w2, 1, 4) : width_cap;
    const float off_spine = (raw_off_pm > 0) ? (float(std::clamp(raw_off_pm, 200, 1000)) * 0.001f) : 1.0f;

    float cand_prob[16][kTopK] = {};
    uint8_t cand_used[16][kTopK] = {};
    int32_t raw_tok[16] = {};
    int8_t raw_par[16] = {};
    uint8_t raw_dep[16] = {};
    uint8_t raw_nch[16] = {};
    uint8_t raw_on_spine[16] = {};
    uint8_t raw_top_cand[16] = {};
    float raw_prob[16] = {};

    raw_tok[0] = anc;
    raw_par[0] = -1;
    raw_dep[0] = 0;
    raw_nch[0] = 0;
    raw_on_spine[0] = 1;
    raw_top_cand[0] = 0;
    raw_prob[0] = 1.0f;
    int expand_u = 0;
    int n_actual = 1;
    const float inv_tree_t = 1.0f / tree_temp;

    for (int step = 0; step < max_drafts_to_add; ++step) {
        if (expand_u >= 0) {
            const int u = expand_u;
            const int s = int(raw_dep[u]);
            float sc[kTopK];
            score_row(s, raw_tok[u], sc);
            int best_j = 0;
            float bv = sc[0];
            for (int j = 1; j < kTopK; ++j) {
                if (sc[j] > bv) {
                    bv = sc[j];
                    best_j = j;
                }
            }
            raw_top_cand[u] = uint8_t(best_j);
            float sum_e = 0.0f;
            float ex[kTopK];
            for (int j = 0; j < kTopK; ++j) {
                const float e = std::isinf(sc[j]) ? 0.0f : std::exp((sc[j] - bv) * inv_tree_t);
                ex[j] = e;
                sum_e += e;
            }
            const float scale_p = (sum_e > 0.0f) ? ((raw_prob[u] * depth_decay) / sum_e) : 0.0f;
            const bool u_spine = (raw_on_spine[u] != 0u);
            for (int j = 0; j < kTopK; ++j) {
                if (std::isinf(sc[j])) {
                    cand_prob[u][j] = -1.0f;
                } else {
                    float cp = ex[j] * scale_p;
                    if (off_spine < 1.0f && (!u_spine || j != best_j)) cp *= off_spine;
                    cand_prob[u][j] = cp;
                }
                cand_used[u][j] = 0;
            }
        }
        int best_u = -1, best_c = -1;
        float best_p = -0.5f;
        for (int ui = 0; ui < n_actual; ++ui) {
            const int dep_u = int(raw_dep[ui]);
            const int cap_u = depth_adapt ? ((dep_u == 0) ? width_d0 : ((dep_u == 1) ? width_d1 : width_d2))
                                          : width_cap;
            if (dep_u >= rows || int(raw_nch[ui]) >= cap_u) continue;
            for (int j = 0; j < kTopK; ++j) {
                if (cand_used[ui][j]) continue;
                const float cp = cand_prob[ui][j];
                if (cp >= 0.0f && cp > best_p) {
                    best_p = cp;
                    best_u = ui;
                    best_c = j;
                }
            }
        }
        if (best_u < 0) break;
        const int v = n_actual;
        const int s_par = int(raw_dep[best_u]);
        cand_used[best_u][best_c] = 1;
        raw_nch[best_u]++;
        int32_t tk = tok[size_t(s_par) * kTopK + size_t(best_c)];
        if (tk < 0 || int64_t(tk) >= vocab_size) tk = 0;
        raw_tok[v] = tk;
        raw_par[v] = int8_t(best_u);
        raw_dep[v] = uint8_t(s_par + 1);
        raw_nch[v] = 0;
        raw_on_spine[v] = (raw_on_spine[best_u] != 0u && best_c == int(raw_top_cand[best_u])) ? uint8_t(1) : uint8_t(0);
        raw_top_cand[v] = 0;
        raw_prob[v] = best_p > 0.0f ? best_p : 0.0f;
        n_actual = v + 1;
        expand_u = (int(raw_dep[v]) < rows && step + 1 < max_drafts_to_add) ? v : -1;
    }

    int ch[16][16] = {};
    int ch_cnt[16] = {};
    for (int r = 1; r < n_actual; ++r) {
        const int par = int(raw_par[r]);
        ch[par][ch_cnt[par]++] = r;
    }
    for (int par = 0; par < n_actual; ++par) {
        for (int i = 1; i < ch_cnt[par]; ++i) {
            const int key = ch[par][i];
            const float kp = raw_prob[key];
            int j = i - 1;
            while (j >= 0 && raw_prob[ch[par][j]] < kp) {
                ch[par][j + 1] = ch[par][j];
                --j;
            }
            ch[par][j + 1] = key;
        }
    }
    int stk[16] = {};
    int dfs_to_raw[16] = {};
    int raw_to_dfs[16] = {};
    int top = 0, n_dfs = 0;
    stk[top++] = 0;
    while (top > 0) {
        const int r = stk[--top];
        raw_to_dfs[r] = n_dfs;
        dfs_to_raw[n_dfs] = r;
        ++n_dfs;
        for (int i = ch_cnt[r] - 1; i >= 0; --i) stk[top++] = ch[r][i];
    }

    out_tree.n = uint8_t(n_dfs);
    int next_bslot = 0;
    int is_lin = 1;
    for (int b = 0; b < 16; ++b) {
        if (b >= n_dfs) {
            out_tree.parent[b] = -1;
            out_tree.depth[b] = 0;
            out_tree.branch_slot[b] = -1;
            out_tree.mask[b] = 0u;
            for (int d = 0; d < 16; ++d) out_tree.anc[b][d] = 0;
            for (int k = 0; k < 3; ++k) out_tree.gdn_anc[b][k] = -1;
            for (int k = 0; k < 3; ++k) out_tree.ple_anc[b][k] = -1;
            continue;
        }
        const int r = dfs_to_raw[b];
        if (b > 0) {
            out_tok[size_t(b - 1)] = raw_tok[r];
            out_prob[size_t(b - 1)] = raw_prob[r];
        }
        const int8_t par = (b == 0) ? int8_t(-1) : int8_t(raw_to_dfs[int(raw_par[r])]);
        const int dep = (b == 0) ? 0 : (int(out_tree.depth[int(par)]) + 1);
        out_tree.parent[b] = par;
        out_tree.depth[b] = uint8_t(dep);
        if (b > 0 && int(par) != b - 1) is_lin = 0;
        out_tree.branch_slot[b] = (ch_cnt[r] >= 2) ? int8_t(next_bslot++) : int8_t(-1);
        if (b == 0) {
            out_tree.mask[0] = 1u;
            out_tree.anc[0][0] = 0;
        } else {
            out_tree.mask[b] = uint16_t(out_tree.mask[int(par)] | (1u << b));
            for (int d = 0; d < dep; ++d) out_tree.anc[b][d] = out_tree.anc[int(par)][d];
            out_tree.anc[b][dep] = uint8_t(b);
        }
        out_tree.gdn_anc[b][0] = (dep >= 3) ? int8_t(out_tree.anc[b][dep - 3]) : int8_t(dep - 3);
        out_tree.gdn_anc[b][1] = (dep >= 2) ? int8_t(out_tree.anc[b][dep - 2]) : int8_t(dep - 2);
        out_tree.gdn_anc[b][2] = (dep >= 1) ? int8_t(out_tree.anc[b][dep - 1]) : int8_t(dep - 1);
        out_tree.ple_anc[b][0] = (dep >= 9) ? int8_t(out_tree.anc[b][dep - 9]) : int8_t(dep - 9);
        out_tree.ple_anc[b][1] = (dep >= 6) ? int8_t(out_tree.anc[b][dep - 6]) : int8_t(dep - 6);
        out_tree.ple_anc[b][2] = (dep >= 3) ? int8_t(out_tree.anc[b][dep - 3]) : int8_t(dep - 3);
    }
    out_tree.is_linear = uint8_t(is_lin);
    out_tree.max_branch_slot = uint8_t(next_bslot);
}

int compare_tree16(const p::PolyTreeSpec16& got, const p::PolyTreeSpec16& ref, const char* lbl) {
    if (std::memcmp(&got, &ref, sizeof(p::PolyTreeSpec16)) == 0) return 0;
    std::printf("FAIL %s: PolyTreeSpec16 mismatch (got.n=%u ref.n=%u, got.lin=%u ref.lin=%u, got.bslot=%u ref.bslot=%u)\n",
                lbl, got.n, ref.n, got.is_linear, ref.is_linear, got.max_branch_slot, ref.max_branch_slot);
    for (int b = 0; b < 16; ++b) {
        if (got.parent[b] != ref.parent[b] || got.depth[b] != ref.depth[b] ||
            got.branch_slot[b] != ref.branch_slot[b] || got.mask[b] != ref.mask[b]) {
            std::printf("  node %d: par(%d vs %d) dep(%u vs %u) bslot(%d vs %d) mask(0x%x vs 0x%x)\n",
                        b, got.parent[b], ref.parent[b], got.depth[b], ref.depth[b],
                        got.branch_slot[b], ref.branch_slot[b], got.mask[b], ref.mask[b]);
        }
    }
    return 1;
}

int test_df2_select_tree16(g::Stream s) {
    int bad = 0;
    constexpr int kRank = 256;
    constexpr int kTopK = 16;
    constexpr int64_t kVocab = 128;
    constexpr int kMaxRows = 7;

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::vector<float> hp(kMaxRows * kRank);
    std::vector<float> unary(kMaxRows * kTopK);
    std::vector<int32_t> tok(kMaxRows * kTopK);
    for (float& x : hp) x = dist(rng);
    for (int r = 0; r < kMaxRows; ++r) {
        for (int j = 0; j < kTopK; ++j) {
            // Sharply varied logits to ensure rich branching without ambiguous exact ties.
            unary[size_t(r) * kTopK + size_t(j)] = 2.0f - 0.17f * float(j) + 0.05f * dist(rng);
            tok[size_t(r) * kTopK + size_t(j)] = int32_t((r * 17 + j * 7 + 3) % int(kVocab));
        }
    }

    std::vector<uint16_t> pred_bf16(size_t(kVocab) * kRank);
    std::vector<uint16_t> succ_bf16(size_t(kVocab) * kRank);
    for (auto& h : pred_bf16) h = f32_to_bf16(dist(rng) * 0.5f);
    for (auto& h : succ_bf16) h = f32_to_bf16(dist(rng) * 0.5f);

    const size_t q4_row_b = size_t(kRank >> 5) * 18u;
    std::vector<uint8_t> pred_q4(size_t(kVocab) * q4_row_b);
    std::vector<uint8_t> succ_q4(size_t(kVocab) * q4_row_b);
    auto fill_q4 = [&](std::vector<uint8_t>& buf) {
        for (int64_t v = 0; v < kVocab; ++v) {
            for (int b = 0; b < (kRank >> 5); ++b) {
                uint8_t* blk = buf.data() + size_t(v) * q4_row_b + size_t(b) * 18u;
                uint16_t dh = strata::quant::fp32_to_fp16(0.004f + 0.001f * float((v + b) % 5));
                std::memcpy(blk, &dh, 2);
                for (int k = 0; k < 16; ++k) {
                    const uint8_t lo = uint8_t((v * 3 + b * 5 + k * 7) & 15);
                    const uint8_t hi = uint8_t((v * 5 + b * 3 + k * 11 + 1) & 15);
                    blk[2 + k] = uint8_t(lo | (hi << 4));
                }
            }
        }
    };
    fill_q4(pred_q4);
    fill_q4(succ_q4);

    Buffer d_hp(hp), d_unary(unary), d_tok(tok.size() * sizeof(int32_t));
    d_tok.put(tok.data(), tok.size() * sizeof(int32_t));
    Buffer d_pbf(pred_bf16.size() * 2), d_sbf(succ_bf16.size() * 2);
    d_pbf.put(pred_bf16.data(), pred_bf16.size() * 2);
    d_sbf.put(succ_bf16.data(), succ_bf16.size() * 2);
    Buffer d_pq4(pred_q4.size()), d_sq4(succ_q4.size());
    d_pq4.put(pred_q4.data(), pred_q4.size());
    d_sq4.put(succ_q4.data(), succ_q4.size());
    int32_t anchor = 19;
    Buffer d_anc(sizeof(int32_t));
    d_anc.put(&anchor, sizeof(int32_t));
    Buffer d_out_tok(16 * sizeof(int32_t)), d_out_prob(16 * sizeof(float));
    Buffer d_out_tree(sizeof(p::PolyTreeSpec16));

    for (int cb_q4 = 0; cb_q4 <= 1; ++cb_q4) {
        for (int target_n : {8, 12, 16}) {
            for (int width : {2, 3, 4}) {
                p::metal_detail::dispatch_df2_select_tree16_test(
                    cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(),
                    cb_q4 ? d_pq4.ptr : d_pbf.ptr, cb_q4 ? d_sq4.ptr : d_sbf.ptr,
                    d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                    d_out_tree.as<p::PolyTreeSpec16>(), kVocab, kRank, kMaxRows, width, target_n,
                    1.0f, 30.0f, 1.0f, 0.96f, s);
                ck(g::stream_synchronize(s));

                std::vector<int32_t> ref_tok;
                std::vector<float> ref_prob;
                p::PolyTreeSpec16 ref_tree{};
                cpu_df2_select_tree16(cb_q4 != 0, hp, unary, tok, pred_bf16, succ_bf16, pred_q4, succ_q4,
                                      anchor, kVocab, kRank, kMaxRows, width, target_n, 1.0f, 30.0f, 1.0f, 0.96f,
                                      ref_tok, ref_prob, ref_tree);

                auto got_tok = d_out_tok.read<int32_t>(16);
                auto got_prob = d_out_prob.read(16);
                p::PolyTreeSpec16 got_tree = d_out_tree.read<p::PolyTreeSpec16>(1)[0];

                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "df2_select_tree16_%s N=%d W=%d", cb_q4 ? "q4" : "bf16", target_n, width);
                int cbad = compare_tree16(got_tree, ref_tree, lbl);
                if (got_tok != ref_tok) {
                    std::printf("FAIL %s: out_tok mismatch\n", lbl);
                    ++cbad;
                }
                cbad += compare(got_prob, ref_prob, lbl, 1e-4f);
                if (got_tree.n != uint8_t(target_n)) {
                    std::printf("FAIL %s: expected n=%d got %u\n", lbl, target_n, got_tree.n);
                    ++cbad;
                }
                bad += cbad;
            }
        }
    }

    // Degenerate cases: (1) rows=1 linear fallback, (2) max_width=1 linear fallback,
    // (3) candidate exhaustion (only 2 valid tokens/row with rows=2, target=16),
    // (4) all-invalid tokens -> valid 1-node tree without OOB.
    {
        // (1) rows=1 linear fallback
        p::metal_detail::dispatch_df2_select_tree16_test(
            false, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), d_pbf.ptr, d_sbf.ptr,
            d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
            d_out_tree.as<p::PolyTreeSpec16>(), kVocab, kRank, 1, 3, 16,
            1.0f, 0.0f, 1.0f, 0.96f, s);
        ck(g::stream_synchronize(s));
        std::vector<int32_t> ref_tok;
        std::vector<float> ref_prob;
        p::PolyTreeSpec16 ref_tree{};
        cpu_df2_select_tree16(false, hp, unary, tok, pred_bf16, succ_bf16, pred_q4, succ_q4,
                              anchor, kVocab, kRank, 1, 3, 16, 1.0f, 0.0f, 1.0f, 0.96f,
                              ref_tok, ref_prob, ref_tree);
        p::PolyTreeSpec16 got_tree = d_out_tree.read<p::PolyTreeSpec16>(1)[0];
        bad += compare_tree16(got_tree, ref_tree, "df2_tree16_degen_rows1");
        if (d_out_tok.read<int32_t>(16) != ref_tok) { std::printf("FAIL degen_rows1 tok\n"); ++bad; }
    }
    {
        // (2) max_width=1 linear fallback
        p::metal_detail::dispatch_df2_select_tree16_test(
            false, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), d_pbf.ptr, d_sbf.ptr,
            d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
            d_out_tree.as<p::PolyTreeSpec16>(), kVocab, kRank, 5, 1, 12,
            1.0f, 0.0f, 1.0f, 0.96f, s);
        ck(g::stream_synchronize(s));
        std::vector<int32_t> ref_tok;
        std::vector<float> ref_prob;
        p::PolyTreeSpec16 ref_tree{};
        cpu_df2_select_tree16(false, hp, unary, tok, pred_bf16, succ_bf16, pred_q4, succ_q4,
                              anchor, kVocab, kRank, 5, 1, 12, 1.0f, 0.0f, 1.0f, 0.96f,
                              ref_tok, ref_prob, ref_tree);
        p::PolyTreeSpec16 got_tree = d_out_tree.read<p::PolyTreeSpec16>(1)[0];
        bad += compare_tree16(got_tree, ref_tree, "df2_tree16_degen_w1");
        if (d_out_tok.read<int32_t>(16) != ref_tok) { std::printf("FAIL degen_w1 tok\n"); ++bad; }
    }
    {
        // (3) candidate exhaustion: only 2 valid tokens per row at rows=2, width=3, target=16 -> max 1 + 2 + 4 = 7 nodes
        std::vector<int32_t> sparse_tok(kMaxRows * kTopK, -1);
        for (int r = 0; r < 2; ++r) {
            sparse_tok[size_t(r) * kTopK + 0] = 5 + r * 2;
            sparse_tok[size_t(r) * kTopK + 1] = 6 + r * 2;
        }
        Buffer d_stok(sparse_tok.size() * sizeof(int32_t));
        d_stok.put(sparse_tok.data(), sparse_tok.size() * sizeof(int32_t));
        p::metal_detail::dispatch_df2_select_tree16_test(
            false, d_hp.as(), d_unary.as(), d_stok.as<int32_t>(), d_pbf.ptr, d_sbf.ptr,
            d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
            d_out_tree.as<p::PolyTreeSpec16>(), kVocab, kRank, 2, 3, 16,
            1.0f, 0.0f, 1.0f, 0.96f, s);
        ck(g::stream_synchronize(s));
        std::vector<int32_t> ref_tok;
        std::vector<float> ref_prob;
        p::PolyTreeSpec16 ref_tree{};
        cpu_df2_select_tree16(false, hp, unary, sparse_tok, pred_bf16, succ_bf16, pred_q4, succ_q4,
                              anchor, kVocab, kRank, 2, 3, 16, 1.0f, 0.0f, 1.0f, 0.96f,
                              ref_tok, ref_prob, ref_tree);
        p::PolyTreeSpec16 got_tree = d_out_tree.read<p::PolyTreeSpec16>(1)[0];
        bad += compare_tree16(got_tree, ref_tree, "df2_tree16_degen_exhaust");
        if (got_tree.n != 7) { std::printf("FAIL degen_exhaust expected n=7 got %u\n", got_tree.n); ++bad; }
        if (d_out_tok.read<int32_t>(16) != ref_tok) { std::printf("FAIL degen_exhaust tok\n"); ++bad; }
    }
    {
        // (4) all-invalid tokens -> valid 1-node tree without OOB
        std::vector<int32_t> empty_tok(kMaxRows * kTopK, -1);
        Buffer d_etok(empty_tok.size() * sizeof(int32_t));
        d_etok.put(empty_tok.data(), empty_tok.size() * sizeof(int32_t));
        p::metal_detail::dispatch_df2_select_tree16_test(
            false, d_hp.as(), d_unary.as(), d_etok.as<int32_t>(), d_pbf.ptr, d_sbf.ptr,
            d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
            d_out_tree.as<p::PolyTreeSpec16>(), kVocab, kRank, 4, 3, 16,
            1.0f, 0.0f, 1.0f, 0.96f, s);
        ck(g::stream_synchronize(s));
        p::PolyTreeSpec16 got_tree = d_out_tree.read<p::PolyTreeSpec16>(1)[0];
        if (got_tree.n != 1 || got_tree.is_linear != 1) {
            std::printf("FAIL degen_all_invalid: n=%u is_lin=%u\n", got_tree.n, got_tree.is_linear);
            ++bad;
        }
    }
    std::printf("test_df2_select_tree16: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad;
}

int test_ple_conv_and_commit_tree16(g::Stream s) {
    int bad = 0;
    // Deep multi-branch 16-node tree reaching depth 11 (tests ple_anc lags 9, 6, 3 both <0 and >=0!).
    const int8_t raw_par[16] = {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 12, 3, 14};
    p::PolyTreeSpec16 tree{};
    p::rebuild_poly_tree16_dfs(raw_par, 16, &tree);

    const int channels = 384;
    const int conv_k = 4, dil = 3;
    const int hlen = (conv_k - 1) * dil;  // 9
    const int rows = 16;

    auto conv_in = values(size_t(rows) * channels, 0.7f);
    auto gated = values(size_t(rows) * channels, 0.5f);
    auto w_conv = values(size_t(channels) * conv_k, 0.4f);
    auto hist = values(size_t(channels) * hlen, 0.6f);
    auto hidden = values(size_t(rows) * channels, 0.3f);

    Buffer d_in(conv_in), d_gated(gated), d_wc(w_conv), d_hist(hist), d_ro(conv_in.size() * 4), d_hid(hidden);
    Buffer d_tree(sizeof(p::PolyTreeSpec16));
    d_tree.put(&tree, sizeof(tree));

    p::q4_ple_conv_res_ro_tree16(d_in.as(), d_gated.as(), d_wc.as(), d_hist.as(),
                                 d_ro.as(), d_hid.as(), d_tree.as<p::PolyTreeSpec16>(),
                                 channels, conv_k, dil, rows, s);
    ck(g::stream_synchronize(s));

    std::vector<float> ref_hid = hidden;
    for (int c = 0; c < channels; ++c) {
        for (int t = 0; t < rows; ++t) {
            const int dep = int(tree.depth[t]);
            float sum = 0.0f;
            for (int k = 0; k < conv_k - 1; ++k) {
                const int lag = (conv_k - 1 - k) * dil;
                const float tap = (dep >= lag)
                                      ? conv_in[size_t(tree.anc[t][dep - lag]) * channels + c]
                                      : hist[size_t(c) * hlen + size_t(hlen + dep - lag)];
                sum += tap * w_conv[size_t(c) * conv_k + k];
            }
            sum += conv_in[size_t(t) * channels + c] * w_conv[size_t(c) * conv_k + (conv_k - 1)];
            const size_t idx = size_t(t) * channels + c;
            ref_hid[idx] += gated[idx] + sum * sig(sum);
        }
    }
    bad += compare(d_ro.read(conv_in.size()), conv_in, "q4_ple_conv_res_ro_tree16 ro_in");
    bad += compare(d_hid.read(ref_hid.size()), ref_hid, "q4_ple_conv_res_ro_tree16 hidden");

    // Verify q4_ple_hist_commit with n_keep = 12 (tests 16-entry packed path beyond 8!)
    p::Q4CommitPath path{};
    const int n_keep = 12;
    // Root 0 -> DFS nodes along the depth-11 spine
    int spine_node = -1;
    for (int b = 0; b < 16; ++b) {
        if (tree.depth[b] == 11) { spine_node = b; break; }
    }
    for (int d = 0; d < n_keep; ++d) path.idx[d] = int8_t(tree.anc[spine_node][d]);

    p::q4_ple_hist_commit(d_ro.as(), d_hist.as(), channels, conv_k, dil, n_keep, &path, s);
    ck(g::stream_synchronize(s));

    std::vector<float> ref_hist = hist;
    for (int c = 0; c < channels; ++c) {
        for (int step = 0; step < n_keep; ++step) {
            const int row = int(path.idx[step]);
            for (int r = 0; r < hlen - 1; ++r) ref_hist[size_t(c) * hlen + r] = ref_hist[size_t(c) * hlen + r + 1];
            ref_hist[size_t(c) * hlen + (hlen - 1)] = conv_in[size_t(row) * channels + c];
        }
    }
    bad += compare(d_hist.read(ref_hist.size()), ref_hist, "q4_ple_hist_commit n_keep=12");
    std::printf("test_ple_conv_and_commit_tree16: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad;
}

int test_dense_sel_tree16(g::Stream s) {
    int bad = 0;
    const int8_t raw_par[16] = {-1, 0, 1, 2, 0, 4, 5, 1, 7, 2, 9, 4, 11, 5, 13, 14};
    p::PolyTreeSpec16 tree{};
    p::rebuild_poly_tree16_dfs(raw_par, 16, &tree);

    const int64_t pos = 513;
    const int rows = 16;
    const int sel_cap = 1024;
    Buffer d_tree(sizeof(p::PolyTreeSpec16));
    d_tree.put(&tree, sizeof(tree));
    Buffer d_ids(size_t(rows) * sel_cap * sizeof(int32_t));
    Buffer d_cnt(size_t(rows) * sizeof(int32_t));
    std::vector<long long> at_h(size_t(rows) * 2, 0);
    for (int u = 0; u < rows; ++u) {
        at_h[size_t(2 * u)] = pos + u;
        at_h[size_t(2 * u + 1)] = pos + int(tree.depth[u]);
    }
    Buffer d_at(at_h.size() * sizeof(long long));
    d_at.put(at_h.data(), at_h.size() * sizeof(long long));

    p::q4_tree16_build_dense_sel(d_tree.as<p::PolyTreeSpec16>(), d_ids.as<int32_t>(), sel_cap,
                                 d_cnt.as<int32_t>(), pos, rows, s, d_at.as<long long>());
    ck(g::stream_synchronize(s));

    auto got_ids = d_ids.read<int32_t>(size_t(rows) * sel_cap);
    auto got_cnt = d_cnt.read<int32_t>(size_t(rows));
    for (int u = 0; u < rows; ++u) {
        const int dep = int(tree.depth[u]);
        const int exp_cnt = int(pos) + dep + 1;
        if (got_cnt[size_t(u)] != exp_cnt) {
            std::printf("FAIL dense_sel_tree16 row %d cnt=%d exp=%d\n", u, got_cnt[size_t(u)], exp_cnt);
            ++bad;
            continue;
        }
        for (int k = 0; k < int(pos); ++k) {
            if (got_ids[size_t(u) * sel_cap + k] != k) {
                std::printf("FAIL dense_sel_tree16 row %d committed[%d]=%d\n", u, k, got_ids[size_t(u) * sel_cap + k]);
                ++bad;
                break;
            }
        }
        for (int d = 0; d <= dep; ++d) {
            const int exp_id = int(pos) + int(tree.anc[u][d]);
            if (got_ids[size_t(u) * sel_cap + int(pos) + d] != exp_id) {
                std::printf("FAIL dense_sel_tree16 row %d anc[%d]=%d exp=%d\n",
                            u, d, got_ids[size_t(u) * sel_cap + int(pos) + d], exp_id);
                ++bad;
            }
        }
    }
    std::printf("test_dense_sel_tree16: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad;
}

void cpu_pool_and_rope(const std::vector<float>& vec_sum, const std::vector<float>& w_k_norm,
                       int idx_dim, int idx_block, int n_rot, float theta_scale, int64_t turn_first,
                       float eps, float* dst) {
    std::vector<float> normed(static_cast<size_t>(idx_dim));
    double ss = 0.0;
    const float inv_b = 1.0f / float(idx_block);
    for (int d = 0; d < idx_dim; ++d) {
        const float m = vec_sum[size_t(d)] * inv_b;
        ss += double(m) * double(m);
    }
    const float inv = 1.0f / std::sqrt(float(ss / double(idx_dim)) + eps);
    for (int d = 0; d < idx_dim; ++d) {
        normed[size_t(d)] = (vec_sum[size_t(d)] * inv_b) * inv * w_k_norm[size_t(d)];
    }
    const int half_rot = n_rot / 2;
    for (int d = 0; d < half_rot; ++d) {
        const float theta = float(turn_first) * std::pow(theta_scale, float(d));
        const float c = std::cos(theta);
        const float sn = std::sin(theta);
        const float x0 = normed[size_t(d)];
        const float x1 = normed[size_t(d + half_rot)];
        dst[d] = x0 * c - x1 * sn;
        dst[d + half_rot] = x0 * sn + x1 * c;
    }
    for (int d = n_rot; d < idx_dim; ++d) dst[d] = normed[size_t(d)];
}

int test_sparse_qsa_tree16_trio_and_commit(g::Stream s) {
    int bad = 0;
    // Rich multi-branch 16-node tree with depth up to 6 and 5 branch nodes.
    const int8_t raw_par[16] = {-1, 0, 1, 2, 3, 4, 5, 0, 7, 8, 9, 1, 11, 2, 7, 14};
    p::PolyTreeSpec16 tree{};
    p::rebuild_poly_tree16_dfs(raw_par, 16, &tree);

    const int rows = 16;
    const int idx_heads = 4;
    const int idx_dim = 128;
    const int idx_block = 4;
    const int n_rot = 64;
    const float theta_scale = std::pow(1000000.0f, -2.0f / float(n_rot));
    const float eps = 1e-6f;

    auto idx_kraw = values(size_t(rows) * idx_dim, 0.7f);
    auto w_k_norm = values(size_t(idx_dim), 0.3f);
    for (float& x : w_k_norm) x += 1.0f;
    auto ring_init = values(32u * idx_dim, 0.6f);
    auto idx_q = values(size_t(rows) * idx_heads * idx_dim, 0.8f);

    Buffer d_tree(sizeof(p::PolyTreeSpec16));
    d_tree.put(&tree, sizeof(tree));
    Buffer d_kraw(idx_kraw), d_wn(w_k_norm), d_q(idx_q);

    // Test at both 4K-unaligned (pos=4098) and 64K-scale unaligned (pos=65538, score_stride=16392)
    for (int64_t pos : {int64_t(4098), int64_t(65538)}) {
        const int64_t turn0 = pos + 7;
        const int64_t n_comm = pos / idx_block;
        const int max_blocks = int((pos + rows) / idx_block) + 1;
        const int score_stride = (max_blocks + 7) & ~7;

        Buffer d_ring(ring_init);
        Buffer d_ro_kraw(size_t(rows) * idx_dim * 4);
        Buffer d_spec_pool(size_t(rows) * idx_dim * 4);
        std::vector<float> zero_sp(size_t(rows) * idx_dim, 0.0f);
        d_spec_pool.put(zero_sp.data(), zero_sp.size() * 4);
        Buffer d_tree_at(size_t(rows) * 2 * sizeof(long long));

        std::vector<long long> at_h(size_t(rows) * 2, 0);
        for (int u = 0; u < rows; ++u) {
            at_h[size_t(2 * u)] = pos + u;
            at_h[size_t(2 * u + 1)] = turn0 + int(tree.depth[u]);
        }
        Buffer d_at(at_h.size() * sizeof(long long));
        d_at.put(at_h.data(), at_h.size() * sizeof(long long));

        // 1. q4_tree16_idx_stash_pool
        p::q4_tree16_idx_stash_pool(d_kraw.as(), d_wn.as(), d_ring.as(), d_ro_kraw.as(), d_spec_pool.as(),
                                    d_tree.as<p::PolyTreeSpec16>(), d_tree_at.as<long long>(),
                                    idx_dim, idx_block, n_rot, theta_scale, pos, turn0, rows, eps, s,
                                    d_at.as<long long>());
        ck(g::stream_synchronize(s));

        // Verify ring was NOT mutated, ro_kraw matches idx_kraw, tree_at matches (pos+dep, turn0+dep),
        // and spec_pool matches CPU reference for every node completing a block!
        bad += compare(d_ring.read(ring_init.size()), ring_init, "stash_pool ring_unmutated");
        bad += compare(d_ro_kraw.read(idx_kraw.size()), idx_kraw, "stash_pool ro_kraw");

        auto got_tat = d_tree_at.read<long long>(size_t(rows) * 2);
        for (int u = 0; u < rows; ++u) {
            if (got_tat[size_t(2 * u)] != pos + int(tree.depth[u]) ||
                got_tat[size_t(2 * u + 1)] != turn0 + int(tree.depth[u])) {
                std::printf("FAIL stash_pool tree_at[%d] = (%lld,%lld)\n", u, got_tat[size_t(2 * u)], got_tat[size_t(2 * u + 1)]);
                ++bad;
            }
        }

        std::vector<float> ref_spec(size_t(rows) * idx_dim, 0.0f);
        for (int u = 0; u < rows; ++u) {
            const int dep = int(tree.depth[u]);
            const int64_t p_u = pos + dep;
            if (p_u >= idx_block - 1 && (p_u % idx_block) == idx_block - 1) {
                std::vector<float> vsum(size_t(idx_dim), 0.0f);
                for (int k = 0; k < idx_block; ++k) {
                    const int64_t pk = p_u - (idx_block - 1 - k);
                    const float* src = (pk >= pos)
                                           ? (idx_kraw.data() + size_t(tree.anc[u][pk - pos]) * idx_dim)
                                           : (ring_init.data() + size_t(pk & 31) * idx_dim);
                    for (int d = 0; d < idx_dim; ++d) vsum[size_t(d)] += src[d];
                }
                cpu_pool_and_rope(vsum, w_k_norm, idx_dim, idx_block, n_rot, theta_scale,
                                  turn0 + dep - (idx_block - 1), eps, ref_spec.data() + size_t(u) * idx_dim);
            }
        }
        const float rope_tol = (pos > 8192) ? 6e-3f : 1e-3f;
        bad += compare(d_spec_pool.read(ref_spec.size()), ref_spec, "stash_pool spec_pool", rope_tol);

        // 2. q4_tree16_qsa_score_spec (BOTH f32 and u16!)
        const float inv_sqrt_d = 1.0f / std::sqrt(float(idx_dim));
        std::vector<float> init_f32(size_t(rows) * score_stride, 0.123f);
        // Seed committed blocks [0..n_comm-1] with distinct sentinel values, and speculative slots with garbage 99.0f
        // to prove committed blocks stay untouched and future non-ancestor speculative blocks are explicitly masked!
        for (int u = 0; u < rows; ++u) {
            for (int b = 0; b < score_stride; ++b) {
                init_f32[size_t(u) * score_stride + b] = (b < n_comm) ? (0.05f + float((b * 13 + u * 7) % 97) * 0.01f) : 99.0f;
            }
        }
        std::vector<uint16_t> init_u16(size_t(rows) * score_stride);
        for (size_t i = 0; i < init_f32.size(); ++i) {
            init_u16[i] = cpu_encode_qsa_score_u16(init_f32[i], false);
        }

        Buffer d_sc_f32(init_f32);
        Buffer d_sc_u16(init_u16.size() * 2);
        d_sc_u16.put(init_u16.data(), init_u16.size() * 2);

        p::q4_tree16_qsa_score_spec(d_q.as(), d_spec_pool.as(), d_sc_f32.ptr, d_tree.as<p::PolyTreeSpec16>(),
                                    score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows,
                                    /*score_is_u16=*/false, s, d_at.as<long long>());
        p::q4_tree16_qsa_score_spec(d_q.as(), d_spec_pool.as(), d_sc_u16.ptr, d_tree.as<p::PolyTreeSpec16>(),
                                    score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows,
                                    /*score_is_u16=*/true, s, d_at.as<long long>());
        ck(g::stream_synchronize(s));

        auto got_f32 = d_sc_f32.read(init_f32.size());
        auto got_u16 = d_sc_u16.read<uint16_t>(init_u16.size());
        const int64_t nv_cap = std::min<int64_t>(max_blocks, (pos + rows) / idx_block);
        int sc_bad = 0;
        for (int u = 0; u < rows; ++u) {
            const int dep = int(tree.depth[u]);
            const int64_t nv_u = (pos + dep + 1) / idx_block;
            // Spot-check committed prefix untouched
            for (int b : {0, int(n_comm / 2), int(n_comm - 1)}) {
                const size_t idx = size_t(u) * score_stride + b;
                if (got_f32[idx] != init_f32[idx] || got_u16[idx] != init_u16[idx]) {
                    std::printf("FAIL score_spec pos=%lld corrupted committed[%d,%d]\n", (long long) pos, u, b);
                    ++sc_bad;
                }
            }
            // Check EVERY speculative block in [n_comm, nv_cap)
            for (int64_t blk = n_comm; blk < nv_cap; ++blk) {
                const size_t idx = size_t(u) * score_stride + size_t(blk);
                const int d_end = int((blk + 1) * idx_block - 1 - pos);
                if (blk >= nv_u || d_end < 0 || d_end > dep) {
                    if (!(std::isinf(got_f32[idx]) && got_f32[idx] < 0.0f)) {
                        std::printf("FAIL score_spec f32 mask pos=%lld u=%d blk=%lld got=%g\n",
                                    (long long) pos, u, (long long) blk, got_f32[idx]);
                        ++sc_bad;
                    }
                    if (got_u16[idx] != 0u) {
                        std::printf("FAIL score_spec u16 mask pos=%lld u=%d blk=%lld got=%u\n",
                                    (long long) pos, u, (long long) blk, got_u16[idx]);
                        ++sc_bad;
                    }
                } else {
                    const int v = int(tree.anc[u][d_end]);
                    const float* kb = ref_spec.data() + size_t(v) * idx_dim;
                    const float* qt = idx_q.data() + size_t(u) * idx_heads * idx_dim;
                    float total = 0.0f;
                    for (int h = 0; h < idx_heads; ++h) {
                        float dot = 0.0f;
                        for (int d = 0; d < idx_dim; ++d) dot += kb[d] * qt[size_t(h) * idx_dim + d];
                        if (dot > 0.0f) total += dot;
                    }
                    const float exp_f32 = total * inv_sqrt_d;
                    const uint16_t exp_u16 = cpu_encode_qsa_score_u16(exp_f32, false);
                    if (std::fabs(got_f32[idx] - exp_f32) > 2e-3f) {
                        std::printf("FAIL score_spec f32 pos=%lld u=%d blk=%lld got=%g exp=%g\n",
                                    (long long) pos, u, (long long) blk, got_f32[idx], exp_f32);
                        ++sc_bad;
                    }
                    if (std::abs(int(got_u16[idx]) - int(exp_u16)) > 2) {
                        std::printf("FAIL score_spec u16 pos=%lld u=%d blk=%lld got=%u exp=%u\n",
                                    (long long) pos, u, (long long) blk, got_u16[idx], exp_u16);
                        ++sc_bad;
                    }
                }
            }
        }
        bad += sc_bad;

        // 3. End-to-end topk_seqs_metal(d_tree_at) + q4_tree16_remap_sel_ids
        const int top_blocks = 64;
        const int sel_cap = top_blocks * idx_block + idx_block;
        // Boost speculative blocks slightly so top-k actually selects them!
        for (int u = 0; u < rows; ++u) {
            const int dep = int(tree.depth[u]);
            const int64_t nv_u = (pos + dep + 1) / idx_block;
            for (int64_t blk = n_comm; blk < nv_u; ++blk) {
                got_f32[size_t(u) * score_stride + size_t(blk)] += 10.0f;
            }
        }
        d_sc_f32.put(got_f32.data(), got_f32.size() * 4);
        Buffer d_sel_ids(size_t(rows) * sel_cap * sizeof(int32_t));
        Buffer d_sel_cnt(size_t(rows) * sizeof(int32_t));

        p::q4_qsa_topk_seqs_metal(d_sc_f32.as(), score_stride, d_sel_ids.as<int32_t>(), sel_cap,
                                  d_sel_cnt.as<int32_t>(), top_blocks, idx_block,
                                  d_tree_at.as<long long>(), rows, s);
        p::q4_tree16_remap_sel_ids(d_sel_ids.as<int32_t>(), d_sel_cnt.as<int32_t>(),
                                   d_tree.as<p::PolyTreeSpec16>(), sel_cap, pos, rows, s, d_at.as<long long>());
        ck(g::stream_synchronize(s));

        auto remapped = d_sel_ids.read<int32_t>(size_t(rows) * sel_cap);
        auto rcnt = d_sel_cnt.read<int32_t>(size_t(rows));
        for (int u = 0; u < rows; ++u) {
            const int dep = int(tree.depth[u]);
            const int cnt = rcnt[size_t(u)];
            if (cnt <= 0 || cnt > sel_cap) {
                std::printf("FAIL remap_sel_ids pos=%lld u=%d bad cnt=%d\n", (long long) pos, u, cnt);
                ++bad;
                continue;
            }
            for (int j = 0; j < cnt; ++j) {
                const int id = remapped[size_t(u) * sel_cap + j];
                if (j > 0 && id <= remapped[size_t(u) * sel_cap + j - 1]) {
                    std::printf("FAIL remap_sel_ids pos=%lld u=%d unsorted at j=%d (%d <= %d)\n",
                                (long long) pos, u, j, id, remapped[size_t(u) * sel_cap + j - 1]);
                    ++bad;
                    break;
                }
                if (id >= pos) {
                    const int slot = id - int(pos);
                    if (slot < 0 || slot >= rows || ((tree.mask[u] >> slot) & 1u) == 0u) {
                        std::printf("FAIL remap_sel_ids pos=%lld u=%d non-ancestor slot=%d (mask=0x%x)\n",
                                    (long long) pos, u, slot, tree.mask[u]);
                        ++bad;
                        break;
                    }
                }
            }
            // Verify node u itself is the last selected token!
            if (remapped[size_t(u) * sel_cap + cnt - 1] != int(pos) + u) {
                std::printf("FAIL remap_sel_ids pos=%lld u=%d last=%d exp=%d\n",
                            (long long) pos, u, remapped[size_t(u) * sel_cap + cnt - 1], int(pos) + u);
                ++bad;
            }
        }
    }

    // 4. Defensive remap compaction test: inject out-of-depth speculative slots -> must be dropped & sel_count updated!
    {
        const int64_t pos = 4096;
        const int sel_cap = 32;
        std::vector<int32_t> ids(size_t(rows) * sel_cap, 0);
        std::vector<int32_t> cnt(size_t(rows), 0);
        for (int u = 0; u < rows; ++u) {
            const int dep = int(tree.depth[u]);
            int k = 0;
            ids[size_t(u) * sel_cap + k++] = 100;
            ids[size_t(u) * sel_cap + k++] = 4095;
            for (int d = 0; d <= dep; ++d) ids[size_t(u) * sel_cap + k++] = int(pos) + d;
            ids[size_t(u) * sel_cap + k++] = int(pos) + dep + 1;  // invalid out-of-depth!
            ids[size_t(u) * sel_cap + k++] = int(pos) + dep + 3;  // invalid out-of-depth!
            cnt[size_t(u)] = k;
        }
        Buffer d_ids(ids.size() * 4), d_cnt(cnt.size() * 4);
        d_ids.put(ids.data(), ids.size() * 4);
        d_cnt.put(cnt.data(), cnt.size() * 4);
        p::q4_tree16_remap_sel_ids(d_ids.as<int32_t>(), d_cnt.as<int32_t>(),
                                   d_tree.as<p::PolyTreeSpec16>(), sel_cap, pos, rows, s, nullptr);
        ck(g::stream_synchronize(s));
        auto got_ids = d_ids.read<int32_t>(ids.size());
        auto got_cnt = d_cnt.read<int32_t>(cnt.size());
        for (int u = 0; u < rows; ++u) {
            const int dep = int(tree.depth[u]);
            if (got_cnt[size_t(u)] != 2 + dep + 1) {
                std::printf("FAIL remap_compact u=%d cnt=%d exp=%d\n", u, got_cnt[size_t(u)], 2 + dep + 1);
                ++bad;
            }
            for (int d = 0; d <= dep; ++d) {
                if (got_ids[size_t(u) * sel_cap + 2 + d] != int(pos) + int(tree.anc[u][d])) {
                    std::printf("FAIL remap_compact u=%d d=%d got=%d exp=%d\n",
                                u, d, got_ids[size_t(u) * sel_cap + 2 + d], int(pos) + int(tree.anc[u][d]));
                    ++bad;
                }
            }
        }
    }

    // 5. q4_tree16_idx_commit parity (BOTH FP32 and FP16 pool!) across multiple block completions and non-linear path!
    {
        const int64_t pos0 = 65538;  // block 16384 ends at 65539, block 16385 ends at 65543, block 16386 ends at 65547
        const int64_t turn0 = pos0 + 11;
        const int32_t pfx_blocks = 16380;
        const int n_pool_blks = 16;  // suffix blocks [16380..16395]
        // Non-linear path of length 11 (exercises idx[8..10] in high 64 bits too!)
        p::Q4CommitPath path{};
        const int n_keep = 11;
        const int8_t p_idx[11] = {0, 1, 2, 4, 6, 7, 9, 10, 12, 13, 15};
        for (int i = 0; i < n_keep; ++i) path.idx[i] = p_idx[i];

        Buffer d_ring_f32(ring_init), d_ring_f16(ring_init);
        std::vector<float> pool_f32_init(size_t(n_pool_blks) * idx_dim, -7.0f);
        std::vector<uint16_t> pool_f16_init(size_t(n_pool_blks) * idx_dim, strata::quant::fp32_to_fp16(-7.0f));
        Buffer d_pool_f32(pool_f32_init);
        Buffer d_pool_f16(pool_f16_init.size() * 2);
        d_pool_f16.put(pool_f16_init.data(), pool_f16_init.size() * 2);

        p::q4_tree16_idx_commit(d_kraw.as(), d_wn.as(), d_ring_f32.as(), d_pool_f32.ptr, /*pool_f16=*/false,
                                idx_dim, idx_block, n_rot, theta_scale, eps, pos0, turn0, n_keep, path, s, pfx_blocks);
        p::q4_tree16_idx_commit(d_kraw.as(), d_wn.as(), d_ring_f16.as(), d_pool_f16.ptr, /*pool_f16=*/true,
                                idx_dim, idx_block, n_rot, theta_scale, eps, pos0, turn0, n_keep, path, s, pfx_blocks);
        ck(g::stream_synchronize(s));

        // Exact CPU reference
        std::vector<float> ref_ring = ring_init;
        std::vector<float> ref_pool_f32 = pool_f32_init;
        std::vector<float> ref_pool_f16_as_f32(pool_f32_init.size(), -7.0f);
        for (int step = 0; step < n_keep; ++step) {
            const int64_t p_cur = pos0 + step;
            if (p_cur >= idx_block - 1 && (p_cur % idx_block) == idx_block - 1) {
                const int64_t blk = p_cur / idx_block;
                std::vector<float> vsum(size_t(idx_dim), 0.0f);
                for (int k = 0; k < idx_block; ++k) {
                    const int64_t pk = p_cur - (idx_block - 1 - k);
                    const float* src = (pk >= pos0)
                                           ? (idx_kraw.data() + size_t(path.idx[pk - pos0]) * idx_dim)
                                           : (ref_ring.data() + size_t(pk & 31) * idx_dim);
                    for (int d = 0; d < idx_dim; ++d) vsum[size_t(d)] += src[d];
                }
                float* dst = ref_pool_f32.data() + size_t(blk - pfx_blocks) * idx_dim;
                cpu_pool_and_rope(vsum, w_k_norm, idx_dim, idx_block, n_rot, theta_scale,
                                  turn0 + step - (idx_block - 1), eps, dst);
                for (int d = 0; d < idx_dim; ++d) {
                    const float c = std::clamp(dst[d], -65504.0f, 65504.0f);
                    ref_pool_f16_as_f32[size_t(blk - pfx_blocks) * idx_dim + d] =
                        strata::quant::fp16_to_fp32(strata::quant::fp32_to_fp16(c));
                }
            }
            const int cur_row = int(path.idx[step]);
            for (int d = 0; d < idx_dim; ++d) {
                ref_ring[size_t(p_cur & 31) * idx_dim + d] = idx_kraw[size_t(cur_row) * idx_dim + d];
            }
        }

        bad += compare(d_ring_f32.read(ref_ring.size()), ref_ring, "idx_commit_f32 ring");
        bad += compare(d_ring_f16.read(ref_ring.size()), ref_ring, "idx_commit_f16 ring");
        bad += compare(d_pool_f32.read(ref_pool_f32.size()), ref_pool_f32, "idx_commit_f32 pool", 6e-3f);
        auto got_f16_raw = d_pool_f16.read<uint16_t>(pool_f16_init.size());
        std::vector<float> got_f16_f32(got_f16_raw.size());
        for (size_t i = 0; i < got_f16_raw.size(); ++i) got_f16_f32[i] = strata::quant::fp16_to_fp32(got_f16_raw[i]);
        bad += compare(got_f16_f32, ref_pool_f16_as_f32, "idx_commit_f16 pool", 6e-3f);

        // Also verify BIT-EXACT match against existing Metal q4_idx_store_pool on compacted accepted rows at 64K!
        std::vector<float> compact_kraw(size_t(n_keep) * idx_dim);
        for (int step = 0; step < n_keep; ++step) {
            std::memcpy(compact_kraw.data() + size_t(step) * idx_dim,
                        idx_kraw.data() + size_t(path.idx[step]) * idx_dim,
                        size_t(idx_dim) * sizeof(float));
        }
        Buffer d_ckraw(compact_kraw), d_ring_ref(ring_init), d_pool_ref(pool_f32_init);
        p::q4_idx_store_pool(d_ckraw.as(), d_wn.as(), d_ring_ref.as(), d_pool_ref.as(),
                             idx_dim, idx_block, n_rot, theta_scale, 1, pos0, turn0, n_keep, eps, s,
                             nullptr, nullptr, pfx_blocks);
        ck(g::stream_synchronize(s));
        bad += compare(d_pool_f32.read(pool_f32_init.size()), d_pool_ref.read(pool_f32_init.size()),
                       "idx_commit_f32 vs q4_idx_store_pool (64K bit-exact)", 1e-6f);
        bad += compare(d_ring_f32.read(ring_init.size()), d_ring_ref.read(ring_init.size()),
                       "idx_commit_f32 ring vs q4_idx_store_pool", 1e-6f);
    }

    std::printf("test_sparse_qsa_tree16_trio_and_commit: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad;
}

int test_gdn_commit_host_bound_seq(g::Stream s) {
    int bad = 0;
    const int n_layers = 2;
    const int s_dim = 128;
    const int k_heads = 4;
    const int v_heads = 8;
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int rows = 16;
    const int n_keep = 11;
    p::Q4CommitPath path{};
    const int8_t p_idx[11] = {0, 1, 2, 4, 6, 7, 9, 10, 12, 13, 15};
    for (int i = 0; i < n_keep; ++i) path.idx[i] = p_idx[i];

    auto rand_f32 = [](std::mt19937& g, size_t n, float scale) {
        std::uniform_real_distribution<float> dist(-scale, scale);
        std::vector<float> out(n);
        for (float& v : out) v = dist(g);
        return out;
    };

    for (bool state_bf16 : {false, true}) {
        std::mt19937 rng(state_bf16 ? 7002u : 7001u);
        const size_t past_n = size_t(conv_dim) * 3u;
        const size_t st_elems = size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
        const size_t st_bytes = st_elems * (state_bf16 ? 2u : 4u);

        std::deque<Buffer> seq0_past, seq0_st, seq1_past, seq1_st;
        std::deque<Buffer> raw_buf, qkv_buf, a_buf, b_buf;
        std::vector<std::vector<float>> ref_s0_past(n_layers), ref_s1_past(n_layers), ref_s1_st(n_layers);
        std::vector<std::vector<uint8_t>> ref_s0_st_bytes(n_layers);
        std::vector<p::Q4GdnRoLayer> h_seq0(n_layers), h_seq1(n_layers);

        for (int il = 0; il < n_layers; ++il) {
            auto p0 = rand_f32(rng, past_n, 0.4f);
            auto p1 = rand_f32(rng, past_n, 0.4f);
            auto st0_f = rand_f32(rng, st_elems, 0.2f);
            auto st1_f = rand_f32(rng, st_elems, 0.2f);
            auto raw_v = rand_f32(rng, size_t(rows) * conv_dim, 0.5f);
            auto qkv_v = rand_f32(rng, size_t(rows) * conv_dim, 0.25f);
            auto alp_v = rand_f32(rng, size_t(rows) * v_heads, 0.1f);
            auto bet_v = rand_f32(rng, size_t(rows) * v_heads, 0.1f);
            for (float& a : alp_v) a = 0.85f + 0.1f * a;
            for (float& b : bet_v) b = 0.2f + 0.1f * b;

            seq0_past.emplace_back(p0);
            seq1_past.emplace_back(p1);
            raw_buf.emplace_back(raw_v);
            qkv_buf.emplace_back(qkv_v);
            a_buf.emplace_back(alp_v);
            b_buf.emplace_back(bet_v);

            if (state_bf16) {
                std::vector<uint16_t> b0(st_elems), b1(st_elems);
                for (size_t i = 0; i < st_elems; ++i) {
                    b0[i] = f32_to_bf16(st0_f[i]);
                    b1[i] = f32_to_bf16(st1_f[i]);
                    st1_f[i] = bf16_to_f32(b1[i]);
                }
                seq0_st.emplace_back(st_bytes);
                seq0_st.back().put(b0.data(), st_bytes);
                seq1_st.emplace_back(st_bytes);
                seq1_st.back().put(b1.data(), st_bytes);
            } else {
                seq0_st.emplace_back(st0_f);
                seq1_st.emplace_back(st1_f);
            }

            h_seq0[il] = p::Q4GdnRoLayer{seq0_past.back().as(), seq0_st.back().as(),
                                         raw_buf.back().as(), qkv_buf.back().as(),
                                         a_buf.back().as(), b_buf.back().as()};
            h_seq1[il] = p::Q4GdnRoLayer{seq1_past.back().as(), seq1_st.back().as(),
                                         raw_buf.back().as(), qkv_buf.back().as(),
                                         a_buf.back().as(), b_buf.back().as()};

            // CPU reference for seq1 commit along non-linear path (n_keep = 11)
            ref_s1_past[il] = p1;
            for (int c = 0; c < conv_dim; ++c) {
                float s0 = ref_s1_past[il][size_t(c) * 3u + 0u];
                float s1 = ref_s1_past[il][size_t(c) * 3u + 1u];
                float s2 = ref_s1_past[il][size_t(c) * 3u + 2u];
                for (int step = 0; step < n_keep; ++step) {
                    const int row = int(path.idx[step]);
                    s0 = s1;
                    s1 = s2;
                    s2 = raw_v[size_t(row) * conv_dim + c];
                }
                ref_s1_past[il][size_t(c) * 3u + 0u] = s0;
                ref_s1_past[il][size_t(c) * 3u + 1u] = s1;
                ref_s1_past[il][size_t(c) * 3u + 2u] = s2;
            }
            ref_s1_st[il] = st1_f;
            const size_t keys = size_t(s_dim) * k_heads;
            const size_t row_n = 2u * keys + size_t(s_dim) * v_heads;
            for (int h = 0; h < v_heads; ++h) {
                const int hk = h % k_heads;
                for (int j = 0; j < s_dim; ++j) {
                    float* crow = ref_s1_st[il].data() + (size_t(h) * s_dim + j) * s_dim;
                    for (int step = 0; step < n_keep; ++step) {
                        const int row = int(path.idx[step]);
                        const float* x = qkv_v.data() + size_t(row) * row_n;
                        const float* kv = x + keys + size_t(hk) * s_dim;
                        const float va = x[2u * keys + size_t(h) * s_dim + j];
                        const float da = alp_v[size_t(row) * v_heads + h];
                        const float sa = bet_v[size_t(row) * v_heads + h];
                        float sk = 0.0f;
                        for (int k = 0; k < s_dim; ++k) sk += (da * crow[k]) * kv[k];
                        const float delta = (va - sk) * sa;
                        for (int k = 0; k < s_dim; ++k) crow[k] = da * crow[k] + kv[k] * delta;
                    }
                    if (state_bf16) {
                        for (int k = 0; k < s_dim; ++k) crow[k] = bf16_to_f32(f32_to_bf16(crow[k]));
                    }
                }
            }
        }

        // First commit seq0 via device table (primes MappedLayerTableCache for seq0), snapshot seq0,
        // then commit seq1 via q4_gdn_commit_all_layers_host (bound_ != 0 server path).
        Buffer d_tbl_seq0(size_t(n_layers) * sizeof(p::Q4GdnRoLayer));
        d_tbl_seq0.put(h_seq0.data(), size_t(n_layers) * sizeof(p::Q4GdnRoLayer));
        p::q4_gdn_commit_all_layers(d_tbl_seq0.as<p::Q4GdnRoLayer>(), n_layers, s_dim, v_heads, k_heads,
                                    2, &path, s, state_bf16);
        ck(g::stream_synchronize(s));
        for (int il = 0; il < n_layers; ++il) {
            ref_s0_past[il] = seq0_past[il].read(past_n);
            ref_s0_st_bytes[il] = seq0_st[il].read<uint8_t>(st_bytes);
        }

        // Commit seq1 twice back-to-back (1st misses cache & syncs, 2nd hits cache? Use 1st call for exact math)
        p::q4_gdn_commit_all_layers_host(h_seq1.data(), n_layers, s_dim, v_heads, k_heads,
                                         n_keep, &path, s, state_bf16);
        ck(g::stream_synchronize(s));

        const char* tag = state_bf16 ? "bf16" : "f32";
        const float st_tol = state_bf16 ? 2e-2f : 1e-4f;
        for (int il = 0; il < n_layers; ++il) {
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "gdn_commit_host(%s) L%d seq0_past_untouched", tag, il);
            bad += compare(seq0_past[il].read(past_n), ref_s0_past[il], lbl, 0.0f);
            auto got_s0_st = seq0_st[il].read<uint8_t>(st_bytes);
            if (got_s0_st != ref_s0_st_bytes[il]) {
                std::printf("FAIL gdn_commit_host(%s) L%d seq0_state corrupted!\n", tag, il);
                ++bad;
            }
            std::snprintf(lbl, sizeof(lbl), "gdn_commit_host(%s) L%d seq1_past", tag, il);
            bad += compare(seq1_past[il].read(past_n), ref_s1_past[il], lbl, 0.0f);
            std::snprintf(lbl, sizeof(lbl), "gdn_commit_host(%s) L%d seq1_state", tag, il);
            if (state_bf16) {
                auto got_b = seq1_st[il].read<uint16_t>(st_elems);
                std::vector<float> got_f(st_elems);
                for (size_t i = 0; i < st_elems; ++i) got_f[i] = bf16_to_f32(got_b[i]);
                bad += compare(got_f, ref_s1_st[il], lbl, st_tol);
            } else {
                bad += compare(seq1_st[il].read(st_elems), ref_s1_st[il], lbl, st_tol);
            }
        }
    }
    std::printf("test_gdn_commit_host_bound_seq: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad;
}

int test_df2_select_tree16_depth_adaptive(g::Stream s) {
    int bad = 0;
    constexpr int kRank = 256;
    constexpr int kTopK = 16;
    constexpr int64_t kVocab = 128;
    constexpr int kMaxRows = 7;

    std::mt19937 rng(9001);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    std::vector<float> hp(kMaxRows * kRank);
    std::vector<float> unary(kMaxRows * kTopK);
    std::vector<int32_t> tok(kMaxRows * kTopK);
    for (float& x : hp) x = dist(rng);
    for (int r = 0; r < kMaxRows; ++r) {
        for (int j = 0; j < kTopK; ++j) {
            // Row 0 (root): 6 close competitive candidates so depth-0 width=6 triggers;
            // Deeper rows: moderate spread so depth-1 cap=3 and depth>=2 cap=2 are exercised.
            const float step_u = (r == 0 && j < 6) ? (2.2f - 0.05f * float(j))
                                                   : (1.6f - 0.22f * float(j));
            unary[size_t(r) * kTopK + size_t(j)] = step_u + 0.02f * dist(rng);
            tok[size_t(r) * kTopK + size_t(j)] = int32_t((r * 19 + j * 5 + 1) % int(kVocab));
        }
    }

    std::vector<uint16_t> pred_bf16(size_t(kVocab) * kRank);
    std::vector<uint16_t> succ_bf16(size_t(kVocab) * kRank);
    for (auto& h : pred_bf16) h = f32_to_bf16(dist(rng) * 0.25f);
    for (auto& h : succ_bf16) h = f32_to_bf16(dist(rng) * 0.25f);

    const size_t q4_row_b = size_t(kRank >> 5) * 18u;
    std::vector<uint8_t> pred_q4(size_t(kVocab) * q4_row_b);
    std::vector<uint8_t> succ_q4(size_t(kVocab) * q4_row_b);
    auto fill_q4 = [&](std::vector<uint8_t>& buf) {
        for (int64_t v = 0; v < kVocab; ++v) {
            for (int b = 0; b < (kRank >> 5); ++b) {
                uint8_t* blk = buf.data() + size_t(v) * q4_row_b + size_t(b) * 18u;
                uint16_t dh = strata::quant::fp32_to_fp16(0.002f + 0.0005f * float((v + b) % 5));
                std::memcpy(blk, &dh, 2);
                for (int k = 0; k < 16; ++k) {
                    const uint8_t lo = uint8_t((v * 5 + b * 3 + k * 7) & 15);
                    const uint8_t hi = uint8_t((v * 3 + b * 7 + k * 5 + 2) & 15);
                    blk[2 + k] = uint8_t(lo | (hi << 4));
                }
            }
        }
    };
    fill_q4(pred_q4);
    fill_q4(succ_q4);

    Buffer d_hp(hp), d_unary(unary), d_tok(tok.size() * sizeof(int32_t));
    d_tok.put(tok.data(), tok.size() * sizeof(int32_t));
    Buffer d_pbf(pred_bf16.size() * 2), d_sbf(succ_bf16.size() * 2);
    d_pbf.put(pred_bf16.data(), pred_bf16.size() * 2);
    d_sbf.put(succ_bf16.data(), succ_bf16.size() * 2);
    Buffer d_pq4(pred_q4.size()), d_sq4(succ_q4.size());
    d_pq4.put(pred_q4.data(), pred_q4.size());
    d_sq4.put(succ_q4.data(), succ_q4.size());
    int32_t anchor = 11;
    Buffer d_anc(sizeof(int32_t));
    d_anc.put(&anchor, sizeof(int32_t));
    Buffer d_out_tok(16 * sizeof(int32_t)), d_out_prob(16 * sizeof(float));
    Buffer d_out_tree(sizeof(p::PolyTreeSpec16));

    // (1) Verify n[4]==0 produces bit-exact legacy output for bf16 & q4.
    for (int cb_q4 = 0; cb_q4 <= 1; ++cb_q4) {
        p::metal_detail::dispatch_df2_select_tree16_test(
            cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(),
            cb_q4 ? d_pq4.ptr : d_pbf.ptr, cb_q4 ? d_sq4.ptr : d_sbf.ptr,
            d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
            d_out_tree.as<p::PolyTreeSpec16>(), kVocab, kRank, kMaxRows, 3, 12,
            1.0f, 30.0f, 1.0f, 0.96f, s, 0, 0, 0, 0);
        ck(g::stream_synchronize(s));
        std::vector<int32_t> ref_tok;
        std::vector<float> ref_prob;
        p::PolyTreeSpec16 ref_tree{};
        cpu_df2_select_tree16(cb_q4 != 0, hp, unary, tok, pred_bf16, succ_bf16, pred_q4, succ_q4,
                              anchor, kVocab, kRank, kMaxRows, 3, 12, 1.0f, 30.0f, 1.0f, 0.96f,
                              ref_tok, ref_prob, ref_tree, 0, 0, 0, 0);
        auto got_tok = d_out_tok.read<int32_t>(16);
        auto got_prob = d_out_prob.read(16);
        p::PolyTreeSpec16 got_tree = d_out_tree.read<p::PolyTreeSpec16>(1)[0];
        bad += compare_tree16(got_tree, ref_tree, cb_q4 ? "df2_tree16_legacy_q4" : "df2_tree16_legacy_bf16");
        if (got_tok != ref_tok) { std::printf("FAIL df2_tree16_legacy tok mismatch\n"); ++bad; }
        bad += compare(got_prob, ref_prob, cb_q4 ? "df2_tree16_legacy_q4_prob" : "df2_tree16_legacy_bf16_prob", 1e-4f);
    }

    // (2) Verify depth-adaptive (w0=6, w1=3, w2=2, off_spine=750) GPU vs CPU parity + width caps + DFS/mask invariants.
    for (int cb_q4 = 0; cb_q4 <= 1; ++cb_q4) {
        for (int target_n : {8, 12}) {
            p::metal_detail::dispatch_df2_select_tree16_test(
                cb_q4 != 0, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(),
                cb_q4 ? d_pq4.ptr : d_pbf.ptr, cb_q4 ? d_sq4.ptr : d_sbf.ptr,
                d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
                d_out_tree.as<p::PolyTreeSpec16>(), kVocab, kRank, kMaxRows, 3, target_n,
                1.0f, 30.0f, 1.0f, 0.90f, s, 6, 3, 2, 750);
            ck(g::stream_synchronize(s));

            std::vector<int32_t> ref_tok;
            std::vector<float> ref_prob;
            p::PolyTreeSpec16 ref_tree{};
            cpu_df2_select_tree16(cb_q4 != 0, hp, unary, tok, pred_bf16, succ_bf16, pred_q4, succ_q4,
                                  anchor, kVocab, kRank, kMaxRows, 3, target_n, 1.0f, 30.0f, 1.0f, 0.90f,
                                  ref_tok, ref_prob, ref_tree, 6, 3, 2, 750);
            auto got_tok = d_out_tok.read<int32_t>(16);
            auto got_prob = d_out_prob.read(16);
            p::PolyTreeSpec16 got_tree = d_out_tree.read<p::PolyTreeSpec16>(1)[0];

            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "df2_tree16_adapt_%s_N%d", cb_q4 ? "q4" : "bf16", target_n);
            bad += compare_tree16(got_tree, ref_tree, lbl);
            if (got_tok != ref_tok) { std::printf("FAIL %s: out_tok mismatch\n", lbl); ++bad; }
            bad += compare(got_prob, ref_prob, lbl, 1e-4f);

            // Check per-depth child caps and DFS/mask invariants.
            int nch[16] = {};
            for (int b = 1; b < int(got_tree.n); ++b) {
                const int par = int(got_tree.parent[b]);
                if (par < 0 || par >= b) {
                    std::printf("FAIL %s: invalid DFS parent[%d]=%d\n", lbl, b, par);
                    ++bad;
                    continue;
                }
                ++nch[par];
                if (int(got_tree.depth[b]) != int(got_tree.depth[par]) + 1) {
                    std::printf("FAIL %s: depth mismatch at %d\n", lbl, b);
                    ++bad;
                }
                const uint16_t exp_mask = uint16_t(got_tree.mask[par] | (1u << b));
                if (got_tree.mask[b] != exp_mask) {
                    std::printf("FAIL %s: mask mismatch at %d\n", lbl, b);
                    ++bad;
                }
            }
            if (target_n == 12 && nch[0] <= 3) {
                std::printf("FAIL %s: expected root children > 3 under w0=6, got %d\n", lbl, nch[0]);
                ++bad;
            }
            for (int b = 0; b < int(got_tree.n); ++b) {
                const int dep = int(got_tree.depth[b]);
                const int cap = (dep == 0) ? 6 : ((dep == 1) ? 3 : 2);
                if (nch[b] > cap) {
                    std::printf("FAIL %s: node %d (dep=%d) has %d children > cap %d\n", lbl, b, dep, nch[b], cap);
                    ++bad;
                }
            }
        }
    }

    // (3) Verify off_spine=750 penalizes off-spine probability relative to off_spine=1000 while keeping spine intact.
    {
        p::metal_detail::dispatch_df2_select_tree16_test(
            false, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), d_pbf.ptr, d_sbf.ptr,
            d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
            d_out_tree.as<p::PolyTreeSpec16>(), kVocab, kRank, kMaxRows, 3, 12,
            1.0f, 30.0f, 1.0f, 0.90f, s, 6, 3, 2, 1000);
        ck(g::stream_synchronize(s));
        auto p_no_pen = d_out_prob.read(16);
        auto t_no_pen = d_out_tree.read<p::PolyTreeSpec16>(1)[0];

        p::metal_detail::dispatch_df2_select_tree16_test(
            false, d_hp.as(), d_unary.as(), d_tok.as<int32_t>(), d_pbf.ptr, d_sbf.ptr,
            d_anc.as<int32_t>(), d_out_tok.as<int32_t>(), d_out_prob.as(),
            d_out_tree.as<p::PolyTreeSpec16>(), kVocab, kRank, kMaxRows, 3, 12,
            1.0f, 30.0f, 1.0f, 0.90f, s, 6, 3, 2, 750);
        ck(g::stream_synchronize(s));
        auto p_pen = d_out_prob.read(16);
        auto t_pen = d_out_tree.read<p::PolyTreeSpec16>(1)[0];

        // Node 1 (top spine child of root) has identical probability under both; 2nd child of root is scaled by 0.75.
        if (std::fabs(p_pen[0] - p_no_pen[0]) > 1e-5f) {
            std::printf("FAIL df2_tree16_off_spine: spine child prob changed (%g vs %g)\n", p_pen[0], p_no_pen[0]);
            ++bad;
        }
        int second_root_child_pen = -1, second_root_child_nopen = -1;
        for (int b = 2; b < int(t_pen.n); ++b) {
            if (t_pen.parent[b] == 0) { second_root_child_pen = b; break; }
        }
        for (int b = 2; b < int(t_no_pen.n); ++b) {
            if (t_no_pen.parent[b] == 0) { second_root_child_nopen = b; break; }
        }
        if (second_root_child_pen < 0 || second_root_child_nopen < 0) {
            std::printf("FAIL df2_tree16_off_spine: missing 2nd root child\n");
            ++bad;
        } else {
            const float ratio = p_pen[size_t(second_root_child_pen - 1)] /
                                std::max(1e-7f, p_no_pen[size_t(second_root_child_nopen - 1)]);
            if (std::fabs(ratio - 0.75f) > 1e-3f) {
                std::printf("FAIL df2_tree16_off_spine: expected 0.75 ratio, got %.5f\n", ratio);
                ++bad;
            }
        }
    }

    std::printf("test_df2_select_tree16_depth_adaptive: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad;
}

int test_tree16_3bucket_pruning() {
    struct AdaptModeGuard {
        AdaptModeGuard() { p::Guesses::set_tree16_adapt_override_for_test(1); }
        ~AdaptModeGuard() { p::Guesses::set_tree16_adapt_override_for_test(-1); }
    } adapt_guard;

    int bad = 0;

    // Build a 12-node branching tree in DFS order:
    // 0 -> 1 -> 2 -> 3 -> 4 (spine)
    //   -> 5 -> 6
    //   -> 7 -> 8
    //   -> 9
    //   1 -> 10
    //   2 -> 11
    const int8_t raw_par12[12] = {-1, 0, 1, 2, 3, 0, 5, 0, 7, 0, 1, 2};
    p::PolyTreeSpec16 t12{};
    p::rebuild_poly_tree16_dfs(raw_par12, 12, &t12);
    int32_t tok12[12];
    for (int i = 0; i < 12; ++i) tok12[i] = 100 + i;

    auto verify_tree16_invariants = [&](const p::PolyTreeSpec16& ts, const char* lbl) {
        if (ts.n < 2 || ts.n > 16 || ts.parent[0] != -1 || ts.depth[0] != 0 || ts.mask[0] != 1u) {
            std::printf("FAIL %s: root invariant failed (n=%u)\n", lbl, ts.n);
            ++bad;
            return;
        }
        int nch[16] = {};
        for (int b = 1; b < int(ts.n); ++b) {
            const int par = int(ts.parent[b]);
            if (par < 0 || par >= b) {
                std::printf("FAIL %s: non-DFS parent[%d]=%d\n", lbl, b, par);
                ++bad;
                continue;
            }
            ++nch[par];
            if (int(ts.depth[b]) != int(ts.depth[par]) + 1) {
                std::printf("FAIL %s: bad depth at %d\n", lbl, b);
                ++bad;
            }
            if (ts.mask[b] != uint16_t(ts.mask[par] | (1u << b))) {
                std::printf("FAIL %s: bad mask at %d\n", lbl, b);
                ++bad;
            }
        }
        int expected_bslots = 0;
        for (int b = 0; b < int(ts.n); ++b) {
            if (nch[b] >= 2) ++expected_bslots;
        }
        if (int(ts.max_branch_slot) != expected_bslots) {
            std::printf("FAIL %s: max_branch_slot=%u expected %d\n", lbl, ts.max_branch_slot, expected_bslots);
            ++bad;
        }
    };

    // (1) Never emit unbucketed dynamic sizes across max_allowed in 4..16 and tn in {8, 12, 16}.
    p::Guesses g_base;
    float p_sweep[16];
    p_sweep[0] = 1.0f;
    for (int i = 1; i < 16; ++i) p_sweep[i] = 0.45f - 0.02f * float(i);
    for (int tn : {8, 12, 16}) {
        int8_t rp[16] = {};
        rp[0] = -1;
        for (int i = 1; i < tn; ++i) rp[i] = int8_t((i - 1) / 2);
        p::PolyTreeSpec16 ts{};
        p::rebuild_poly_tree16_dfs(rp, tn, &ts);
        for (int max_a = 4; max_a <= 16; ++max_a) {
            int sel[16] = {};
            const int B = p::choose_tree16_bucket(ts, p_sweep, max_a, g_base, sel);
            if (B != 4 && B != 8 && B != 12) {
                std::printf("FAIL choose_tree16_bucket emitted unbucketed B=%d (tn=%d max_a=%d)\n", B, tn, max_a);
                ++bad;
            }
            if (B > tn || B > max_a) {
                std::printf("FAIL choose_tree16_bucket B=%d exceeds min(tn=%d, max_a=%d)\n", B, tn, max_a);
                ++bad;
            }
        }
    }

    // (2) Cold-start anchor on B=8 (seen(8)==0) followed by post-warmup B=4 transition + DFS linear collapse safety.
    {
        float p_low[12] = {1.0f, 0.35f, 0.12f, 0.05f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
        p::PolyTreeSpec16 pruned{};
        int32_t out_d[16] = {};
        float out_dp[16] = {};
        int out_t = 0;
        // Cold start (seen(8) == 0): must anchor on B=8 instead of immediately burning a B=4 capture.
        p::Guesses g_cold;
        const p::PolyTreeSpec16* sel_cold =
            p::select_and_prune_tree16_bucket(t12, tok12, p_low, 12, g_cold, pruned, out_d, out_dp, out_t);
        if (!sel_cold || out_t != 8 || g_cold.tree16_bucket_seen(8) != 0) {
            std::printf("FAIL cold-start expected B=8 anchor, got out_t=%d\n", out_t);
            ++bad;
        }
        // After B=8 has been seen once, low-confidence tree with >5% edge transitions cleanly to B=4.
        g_cold.observe_tree16_bucket(8, 15.0, /*recorded=*/false, /*warmup=*/false);
        if (g_cold.tree16_bucket_seen(8) != 1 || g_cold.tree16_bucket_measured(8)) {
            std::printf("FAIL expected seen(8)==1 and measured(8)==false after first obs\n");
            ++bad;
        }
        const p::PolyTreeSpec16* sel =
            p::select_and_prune_tree16_bucket(t12, tok12, p_low, 12, g_cold, pruned, out_d, out_dp, out_t);
        if (!sel || out_t != 4 || sel != &pruned) {
            std::printf("FAIL post-warmup low-confidence expected B=4 pruned, got out_t=%d\n", out_t);
            ++bad;
        } else {
            verify_tree16_invariants(*sel, "pruned_B4_low");
            // Top 3 nodes form straight spine 0->1->2->3 (is_linear == 1) with exact tokens {101, 102, 103}.
            if (sel->is_linear != 1 || out_d[0] != 101 || out_d[1] != 102 || out_d[2] != 103) {
                std::printf("FAIL low-confidence B=4 unexpected linear=%u toks=%d,%d,%d\n",
                            sel->is_linear, out_d[0], out_d[1], out_d[2]);
                ++bad;
            }
        }
        // Verify unmeasured B=4 hysteresis (1.05) vs measured B=4 hysteresis (1.01):
        // With exp_at[4]=2.00 (r4=0.14493) and exp_at[8]=2.12 (r8=0.14133), r4/r8 = 1.0254 (between 1.01 and 1.05).
        float p_hyst4[12] = {1.0f, 0.50f, 0.30f, 0.20f, 0.03f, 0.03f, 0.03f, 0.03f, 0.01f, 0.01f, 0.01f, 0.01f};
        const int b_unmeas4 = p::choose_tree16_bucket(t12, p_hyst4, 12, g_cold);
        if (b_unmeas4 != 8) {
            std::printf("FAIL B=4 unmeasured hysteresis expected 8, got %d\n", b_unmeas4);
            ++bad;
        }
        g_cold.observe_tree16_bucket(4, 13.8, false, false);
        g_cold.observe_tree16_bucket(4, 13.8, false, false);
        g_cold.observe_tree16_bucket(8, 15.0, false, false);
        if (!g_cold.tree16_bucket_measured(4) || !g_cold.tree16_bucket_measured(8)) {
            std::printf("FAIL expected B=4 and B=8 measured\n");
            ++bad;
        }
        const int b_meas4 = p::choose_tree16_bucket(t12, p_hyst4, 12, g_cold);
        if (b_meas4 != 4) {
            std::printf("FAIL B=4 measured hysteresis expected 4, got %d\n", b_meas4);
            ++bad;
        }
    }

    // (3) Medium-confidence tree -> chooses B=8; verify branching pruned DFS repack preserves exact parent->child tokens.
    {
        // Nodes at DFS indices 1..7 have strong probs; indices 8..11 are tiny.
        float p_med[12] = {1.0f, 0.80f, 0.65f, 0.45f, 0.30f, 0.25f, 0.22f, 0.20f, 0.01f, 0.01f, 0.01f, 0.01f};
        p::PolyTreeSpec16 pruned{};
        int32_t out_d[16] = {};
        float out_dp[16] = {};
        int out_t = 0;
        const p::PolyTreeSpec16* sel =
            p::select_and_prune_tree16_bucket(t12, tok12, p_med, 12, g_base, pruned, out_d, out_dp, out_t);
        if (!sel || out_t != 8 || sel != &pruned) {
            std::printf("FAIL medium-confidence expected B=8 pruned, got out_t=%d\n", out_t);
            ++bad;
        } else {
            verify_tree16_invariants(*sel, "pruned_B8_med");
            // Verify every edge (parent_tok -> child_tok) in pruned exists in original t12.
            for (int b = 1; b < out_t; ++b) {
                const int32_t ctok = out_d[b - 1];
                const int par = int(sel->parent[b]);
                const int32_t ptok = (par == 0) ? tok12[0] : out_d[par - 1];
                const int orig_c = ctok - 100;
                const int orig_p = (orig_c >= 1 && orig_c < 12) ? int(t12.parent[orig_c]) : -2;
                if (orig_p < 0 || tok12[orig_p] != ptok || std::fabs(out_dp[b - 1] - p_med[orig_c]) > 1e-6f) {
                    std::printf("FAIL pruned_B8_med edge mismatch at b=%d (tok=%d par_tok=%d)\n", b, ctok, ptok);
                    ++bad;
                }
            }
        }
    }

    // (4) High-confidence bushy tree -> chooses B=12 (direct &t12) + B=12 unmeasured 1.03 hysteresis vs measured 1.00.
    {
        float p_hi[12] = {1.0f, 0.70f, 0.55f, 0.45f, 0.35f, 0.30f, 0.28f, 0.25f, 0.24f, 0.22f, 0.22f, 0.20f};
        p::PolyTreeSpec16 pruned{};
        int32_t out_d[16] = {};
        float out_dp[16] = {};
        int out_t = 0;
        const p::PolyTreeSpec16* sel =
            p::select_and_prune_tree16_bucket(t12, tok12, p_hi, 12, g_base, pruned, out_d, out_dp, out_t);
        if (sel != &t12 || out_t != 12) {
            std::printf("FAIL high-confidence expected B=12 direct (&t12), got out_t=%d\n", out_t);
            ++bad;
        }
        // Marginal B=12 tree: exp_at[8]=3.50 (r8=0.23333), exp_at[12]=3.86 (r12=0.23681), r12/r8 = 1.0149 (in (1.00, 1.03)).
        p::Guesses g_h12;
        float p_marg12[12] = {1.0f, 0.60f, 0.50f, 0.40f, 0.30f, 0.25f, 0.25f, 0.20f, 0.09f, 0.09f, 0.09f, 0.09f};
        const int b_unmeas12 = p::choose_tree16_bucket(t12, p_marg12, 12, g_h12);
        if (b_unmeas12 != 8) {
            std::printf("FAIL B=12 unmeasured hysteresis expected 8, got %d\n", b_unmeas12);
            ++bad;
        }
        g_h12.observe_tree16_bucket(12, 16.3, false, false);
        g_h12.observe_tree16_bucket(12, 16.3, false, false);
        g_h12.observe_tree16_bucket(8, 15.0, false, false);
        g_h12.observe_tree16_bucket(8, 15.0, false, false);
        const int b_meas12 = p::choose_tree16_bucket(t12, p_marg12, 12, g_h12);
        if (b_meas12 != 12) {
            std::printf("FAIL B=12 measured expected 12, got %d\n", b_meas12);
            ++bad;
        }
    }

    // (5) Online bucket EMA calibration: ignores recorded/warmup, skips first observation & spikes, scales unmeasured buckets.
    {
        p::Guesses g;
        const double p4_0 = g.tree16_bucket_ms(4);
        const double p8_0 = g.tree16_bucket_ms(8);
        const double p12_0 = g.tree16_bucket_ms(12);
        // Recorded and warmup rounds must be completely ignored.
        g.observe_tree16_bucket(8, 95.0, /*recorded=*/true, /*warmup=*/false);
        g.observe_tree16_bucket(8, 85.0, /*recorded=*/false, /*warmup=*/true);
        // Very first non-recorded observation per bucket (seen == 0) must be skipped (cold capture protection).
        g.observe_tree16_bucket(8, 72.0, /*recorded=*/false, /*warmup=*/false);
        if (std::fabs(g.tree16_bucket_ms(8) - p8_0) > 1e-9 || std::fabs(g.tree16_bucket_ms(4) - p4_0) > 1e-9 ||
            std::fabs(g.tree16_bucket_ms(12) - p12_0) > 1e-9) {
            std::printf("FAIL observe_tree16_bucket polluted by recorded/warmup/first-obs\n");
            ++bad;
        }
        // Transient >2x spike before measurement must also be skipped.
        g.observe_tree16_bucket(8, 60.0, false, false);
        if (std::fabs(g.tree16_bucket_ms(8) - p8_0) > 1e-9) {
            std::printf("FAIL observe_tree16_bucket polluted by >2x spike\n");
            ++bad;
        }
        // First steady observation initializes b=8 and scales unmeasured b=4 & b=12 via 1.00 : 1.09 : 1.18.
        g.observe_tree16_bucket(8, 10.9, false, false);
        if (std::fabs(g.tree16_bucket_ms(8) - 10.9) > 1e-6 ||
            std::fabs(g.tree16_bucket_ms(4) - 10.0) > 1e-5 ||
            std::fabs(g.tree16_bucket_ms(12) - 11.8) > 1e-5) {
            std::printf("FAIL observe_tree16_bucket scaling mismatch: b4=%.4f b8=%.4f b12=%.4f\n",
                        g.tree16_bucket_ms(4), g.tree16_bucket_ms(8), g.tree16_bucket_ms(12));
            ++bad;
        }
        // Subsequent steady observation moves EMA by alpha=0.15; one-shot outlier >2x is ignored.
        g.observe_tree16_bucket(8, 11.9, false, false);
        const double exp_ema = 10.9 + 0.15 * (11.9 - 10.9);
        if (std::fabs(g.tree16_bucket_ms(8) - exp_ema) > 1e-6) {
            std::printf("FAIL observe_tree16_bucket EMA mismatch: got %.6f exp %.6f\n",
                        g.tree16_bucket_ms(8), exp_ema);
            ++bad;
        }
        g.observe_tree16_bucket(8, 80.0, false, false);
        if (std::fabs(g.tree16_bucket_ms(8) - exp_ema) > 1e-6) {
            std::printf("FAIL observe_tree16_bucket post-measure outlier polluted EMA\n");
            ++bad;
        }
    }

    // (6) Online per-depth acceptance calibration + test override toggle.
    {
        p::Guesses g;
        float p_cal[12] = {1.0f, 0.50f, 0.40f, 0.30f, 0.25f, 0.20f, 0.15f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f};
        const double d0_init = g.depth_cal(0);
        const double d2_init = g.depth_cal(2);
        // Repeatedly accept depth 1 only (miss depth 2, 3, ...): depth 0 rises, depth 2 falls.
        for (int r = 0; r < 20; ++r) {
            g.observe_tree16_depths(t12.depth, p_cal, 12, /*accepted_depth=*/1, /*stopped_early=*/false);
        }
        if (!(g.depth_cal(0) > d0_init) || !(g.depth_cal(2) < d2_init)) {
            std::printf("FAIL observe_tree16_depths cal did not move as expected (d0: %.4f->%.4f, d2: %.4f->%.4f)\n",
                        d0_init, g.depth_cal(0), d2_init, g.depth_cal(2));
            ++bad;
        }
        // Early stop at depth 1 must NOT penalize depth 2.
        const double d2_before = g.depth_cal(2);
        g.observe_tree16_depths(t12.depth, p_cal, 12, /*accepted_depth=*/1, /*stopped_early=*/true);
        if (std::fabs(g.depth_cal(2) - d2_before) > 1e-9) {
            std::printf("FAIL observe_tree16_depths stopped_early penalized untested depth 2\n");
            ++bad;
        }
        p::Guesses::set_tree16_adapt_override_for_test(1);
        if (!p::Guesses::tree16_adapt_enabled()) { std::printf("FAIL adapt override=1\n"); ++bad; }
        p::Guesses::set_tree16_adapt_override_for_test(0);
        if (p::Guesses::tree16_adapt_enabled()) { std::printf("FAIL adapt override=0\n"); ++bad; }
        p::Guesses::set_tree16_adapt_override_for_test(-1);
    }

    std::printf("test_tree16_3bucket_pruning: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    int bad = 0;
    bad += test_df2_select_tree16(s);
    bad += test_df2_select_tree16_depth_adaptive(s);
    bad += test_tree16_3bucket_pruning();
    bad += test_ple_conv_and_commit_tree16(s);
    bad += test_dense_sel_tree16(s);
    bad += test_sparse_qsa_tree16_trio_and_commit(s);
    bad += test_gdn_commit_host_bound_seq(s);
    ck(g::stream_destroy(s));
    if (bad == 0) {
        std::printf("ALL poly_tree16_verify_parity tests PASSED\n");
        return 0;
    }
    std::printf("FAILED poly_tree16_verify_parity (%d failures)\n", bad);
    return 1;
}
