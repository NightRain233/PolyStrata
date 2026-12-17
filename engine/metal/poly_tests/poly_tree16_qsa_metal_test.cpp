// metal/poly_tests/poly_tree16_qsa_metal_test.cpp - Parity & edge-case tests for 16-node tree verify & QSA:
//   1) 16-node PolyTreeSpec (448 B) with all 7 branching slots and deep paths (n_keep > 8)
//   2) 16-node q4_gdn_decode_fused_ro_tree + q4_gdn_commit_all_layers vs sequential reference
//   3) 16-node q4_ple_conv_res_ro_tree + q4_ple_hist_commit vs sequential reference
//   4) 16-node q4_kv_compact_all_layers (FP16 & Q8_0) for branching paths with step >= 8
//   5) 16-node Full-Context Tree-Aware QSA (q4_qsa_score_tree + q4_qsa_topk_tree) across
//      pos=4094, 16382, 16384, 16383, adversarial all-equal scores, at!=nullptr, and chunked row_off
//   6) q4_router_plus_shgate parity at rows=12 and rows=16 (F32 & BF16)
#include "poly_tree.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_ple_mtp.hpp"
#include "strata/gpu/metal.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace p = strata::poly;

namespace {

std::vector<float> rand_f32(size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + (0x7FFFu + ((u >> 16) & 1u))) >> 16);
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Tree A: 16 nodes using ALL 7 branch slots (0..6):
//   0 -> {1, 2}, 1 -> {3, 4}, 2 -> {5, 6}, 3 -> {7, 8}, 4 -> {9, 10}, 5 -> {11, 12}, 6 -> {13, 14}, 14 -> {15}
p::PolyTreeSpec make_tree_7branch() {
    const int8_t raw_par[16] = {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 14};
    int32_t raw_tok[16], out_tok[15];
    float raw_prob[16], out_prob[15];
    for (int i = 0; i < 16; ++i) {
        raw_tok[i] = 100 + i;
        raw_prob[i] = 0.9f - 0.03f * float(i);
    }
    p::PolyTreeSpec ts{};
    p::rebuild_poly_tree_dfs(16, raw_par, raw_tok, raw_prob, ts, out_tok, out_prob);
    return ts;
}

// Tree B: 16 nodes with deep branching chain (depth up to 10 -> path length 11 > 8, testing 128-bit commit path
// and PLE anc lags -9/-6/-3, plus 5 branching nodes and non-identity DFS indices at step >= 8).
p::PolyTreeSpec make_tree_deep16() {
    // Put a side branch BEFORE the deep chain at root so the deep chain's DFS indices are shifted > step!
    // 0 -> 1 (leaf), 0 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 8 -> 9 -> 10 -> 11 -> 12 (depth 11, length 12)
    // Plus branches at 2 -> 13, 5 -> 14, 9 -> 15.
    const int8_t raw_par[16] = {-1, 0, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 2, 5, 9};
    int32_t raw_tok[16], out_tok[15];
    float raw_prob[16], out_prob[15];
    for (int i = 0; i < 16; ++i) {
        raw_tok[i] = 200 + i;
        raw_prob[i] = 0.95f - 0.02f * float(i);
    }
    p::PolyTreeSpec ts{};
    p::rebuild_poly_tree_dfs(16, raw_par, raw_tok, raw_prob, ts, out_tok, out_prob);
    return ts;
}

std::vector<int> collect_leaves(const p::PolyTreeSpec& ts) {
    bool has_child[16] = {};
    for (int b = 1; b < int(ts.n); ++b) {
        if (ts.parent[b] >= 0) has_child[int(ts.parent[b])] = true;
    }
    std::vector<int> leaves;
    for (int b = 0; b < int(ts.n); ++b) {
        if (!has_child[b]) leaves.push_back(b);
    }
    return leaves;
}

int test_poly_tree_spec() {
    int bad = 0;
    static_assert(sizeof(p::PolyTreeSpec) == 448, "PolyTreeSpec must be 448 B");
    static_assert(p::PolyTreeSpec::kMaxNodes == 16);
    static_assert(p::PolyTreeSpec::kMaxBranchSlots == 7);

    const p::PolyTreeSpec ta = make_tree_7branch();
    if (ta.n != 16 || ta.is_linear != 0) {
        std::printf("FAIL test_poly_tree_spec: ta n=%d is_linear=%d\n", int(ta.n), int(ta.is_linear));
        return 1;
    }
    int max_bs = -1;
    int cnt_bs = 0;
    for (int b = 0; b < 16; ++b) {
        if (ta.branch_slot[b] >= 0) {
            max_bs = std::max(max_bs, int(ta.branch_slot[b]));
            ++cnt_bs;
        }
    }
    if (cnt_bs != 7 || max_bs != 6) {
        std::printf("FAIL test_poly_tree_spec: expected 7 branch slots (max 6), got cnt=%d max=%d\n", cnt_bs, max_bs);
        ++bad;
    }

    const p::PolyTreeSpec tb = make_tree_deep16();
    int max_dep = 0;
    for (int b = 0; b < 16; ++b) max_dep = std::max(max_dep, int(tb.depth[b]));
    if (tb.n != 16 || max_dep != 11) {
        std::printf("FAIL test_poly_tree_spec: tb n=%d max_dep=%d (expected 11)\n", int(tb.n), max_dep);
        ++bad;
    }
    // Verify PLE anc lag -9 for depth >= 9 node
    bool checked_dep9 = false;
    for (int b = 0; b < 16; ++b) {
        if (tb.depth[b] >= 9) {
            checked_dep9 = true;
            if (tb.ple_anc[b][0] != tb.anc[b][tb.depth[b] - 9] ||
                tb.ple_anc[b][1] != tb.anc[b][tb.depth[b] - 6] ||
                tb.ple_anc[b][2] != tb.anc[b][tb.depth[b] - 3]) {
                std::printf("FAIL test_poly_tree_spec: bad ple_anc at node %d (dep=%d)\n", b, int(tb.depth[b]));
                ++bad;
            }
        }
    }
    if (!checked_dep9) {
        std::printf("FAIL test_poly_tree_spec: no depth>=9 node in tb\n");
        ++bad;
    }
    if (!bad) std::printf("[PASS] PolyTreeSpec 16-node (448 B, 7 branch slots, depth 11)\n");
    return bad;
}

int test_gdn_tree16(g::Stream s, const p::PolyTreeSpec& ts, const char* tag) {
    int bad = 0;
    const int s_dim = 128, k_heads = 2, v_heads = 4, rows = int(ts.n);
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int d_inner = v_heads * s_dim;
    const int qg_cols = conv_dim + d_inner;
    const float eps = 1e-6f;

    auto h_qg = rand_f32(size_t(rows) * qg_cols, 101u, 0.5f);
    auto h_ba = rand_f32(size_t(rows) * 2 * v_heads, 102u, 0.5f);
    auto h_cw = rand_f32(size_t(conv_dim) * 4, 103u, 0.4f);
    auto h_past0 = rand_f32(size_t(conv_dim) * 3, 104u, 0.5f);
    auto h_dt = rand_f32(size_t(v_heads), 105u, 0.2f);
    auto h_a = rand_f32(size_t(v_heads), 106u, 0.2f);
    for (float& x : h_a) x = -std::fabs(x) - 0.05f;
    auto h_state0 = rand_f32(size_t(v_heads) * s_dim * s_dim, 107u, 0.2f);
    auto h_onorm = rand_f32(size_t(s_dim), 108u, 0.5f);

    Buffer d_qg(h_qg), d_ba(h_ba), d_cw(h_cw), d_dt(h_dt), d_a(h_a), d_onorm(h_onorm);
    Buffer d_past(h_past0), d_state(h_state0);
    Buffer d_ro_raw(size_t(rows) * conv_dim * 4), d_ro_qkv(size_t(rows) * conv_dim * 4);
    Buffer d_ro_alpha(size_t(rows) * v_heads * 4), d_ro_beta(size_t(rows) * v_heads * 4);
    Buffer d_out(size_t(rows) * d_inner * 4);
    Buffer d_tree(sizeof(p::PolyTreeSpec));
    d_tree.put(&ts, sizeof(ts));

    p::q4_gdn_decode_fused_ro_tree(d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_ro_raw.as(), d_ro_qkv.as(),
                                   d_ro_alpha.as(), d_ro_beta.as(), d_dt.as(), d_a.as(), d_state.as(), d_onorm.as(),
                                   d_out.as(), nullptr, d_tree.as<p::PolyTreeSpec>(), s_dim, v_heads, k_heads, rows,
                                   eps, s);
    ck(g::stream_synchronize(s));

    // Verify RO property: past and state untouched bit-for-bit.
    auto past_after_ro = d_past.read<float>(h_past0.size());
    auto state_after_ro = d_state.read<float>(h_state0.size());
    if (std::memcmp(past_after_ro.data(), h_past0.data(), h_past0.size() * 4) != 0 ||
        std::memcmp(state_after_ro.data(), h_state0.data(), h_state0.size() * 4) != 0) {
        std::printf("FAIL gdn_tree16(%s): RO tree mutated live past or state!\n", tag);
        return 1;
    }

    auto tree_out = d_out.read<float>(size_t(rows) * d_inner);
    auto leaves = collect_leaves(ts);

    // Scratch for sequential reference and 2-layer commit check
    Buffer ref_past(h_past0.size() * 4), ref_state(h_state0.size() * 4);
    Buffer ref_qkv(size_t(rows) * conv_dim * 4), ref_alpha(size_t(rows) * v_heads * 4);
    Buffer ref_beta(size_t(rows) * v_heads * 4), ref_out(size_t(rows) * d_inner * 4);
    Buffer c_past0(h_past0.size() * 4), c_state0(h_state0.size() * 4);
    Buffer c_past1(h_past0.size() * 4), c_state1(h_state0.size() * 4);
    Buffer d_layers(2 * sizeof(p::Q4GdnRoLayer));

    float max_out_err = 0.0f, max_past_err = 0.0f, max_state_err = 0.0f;
    for (int leaf : leaves) {
        const int len = int(ts.depth[leaf]) + 1;
        p::Q4CommitPath path{};
        std::vector<float> seq_qg(size_t(len) * qg_cols);
        std::vector<float> seq_ba(size_t(len) * 2 * v_heads);
        for (int step = 0; step < len; ++step) {
            const int node = int(ts.anc[leaf][step]);
            path.idx[step] = int8_t(node);
            std::memcpy(seq_qg.data() + size_t(step) * qg_cols, h_qg.data() + size_t(node) * qg_cols,
                        size_t(qg_cols) * 4);
            std::memcpy(seq_ba.data() + size_t(step) * 2 * v_heads, h_ba.data() + size_t(node) * 2 * v_heads,
                        size_t(2 * v_heads) * 4);
        }
        Buffer d_seq_qg(seq_qg), d_seq_ba(seq_ba);
        ref_past.put(h_past0.data(), h_past0.size() * 4);
        ref_state.put(h_state0.data(), h_state0.size() * 4);
        p::q4_gdn_decode_fused(d_seq_qg.as(), d_seq_ba.as(), d_cw.as(), ref_past.as(), ref_qkv.as(), ref_alpha.as(),
                               ref_beta.as(), d_dt.as(), d_a.as(), ref_state.as(), d_onorm.as(), ref_out.as(),
                               nullptr, s_dim, v_heads, k_heads, len, eps, s);
        ck(g::stream_synchronize(s));
        auto r_out = ref_out.read<float>(size_t(len) * d_inner);
        auto r_past = ref_past.read<float>(h_past0.size());
        auto r_state = ref_state.read<float>(h_state0.size());

        for (int step = 0; step < len; ++step) {
            const int node = int(ts.anc[leaf][step]);
            for (int j = 0; j < d_inner; ++j) {
                const float g_v = tree_out[size_t(node) * d_inner + j];
                const float r_v = r_out[size_t(step) * d_inner + j];
                const float err = std::fabs(g_v - r_v);
                max_out_err = std::max(max_out_err, err);
                if (!std::isfinite(g_v) || err > 1e-4f) ++bad;
            }
        }

        // Test 2-layer q4_gdn_commit_all_layers with 128-bit commit path
        c_past0.put(h_past0.data(), h_past0.size() * 4);
        c_state0.put(h_state0.data(), h_state0.size() * 4);
        c_past1.put(h_past0.data(), h_past0.size() * 4);
        c_state1.put(h_state0.data(), h_state0.size() * 4);
        p::Q4GdnRoLayer layers[2]{};
        layers[0] = {c_past0.as(), c_state0.as(), d_ro_raw.as(), d_ro_qkv.as(), d_ro_alpha.as(), d_ro_beta.as()};
        layers[1] = {c_past1.as(), c_state1.as(), d_ro_raw.as(), d_ro_qkv.as(), d_ro_alpha.as(), d_ro_beta.as()};
        d_layers.put(layers, sizeof(layers));
        p::q4_gdn_commit_all_layers(d_layers.as<p::Q4GdnRoLayer>(), 2, s_dim, v_heads, k_heads, len, &path, s);
        ck(g::stream_synchronize(s));

        for (int l = 0; l < 2; ++l) {
            auto cp = (l == 0 ? c_past0 : c_past1).read<float>(h_past0.size());
            auto cs = (l == 0 ? c_state0 : c_state1).read<float>(h_state0.size());
            for (size_t i = 0; i < r_past.size(); ++i) {
                const float e = std::fabs(cp[i] - r_past[i]);
                max_past_err = std::max(max_past_err, e);
                if (!std::isfinite(cp[i]) || e > 1e-4f) ++bad;
            }
            for (size_t i = 0; i < r_state.size(); ++i) {
                const float e = std::fabs(cs[i] - r_state[i]);
                max_state_err = std::max(max_state_err, e);
                if (!std::isfinite(cs[i]) || e > 1e-4f) ++bad;
            }
        }
    }
    std::printf("[%s] GDN 16-node RO tree + commit (%s, %zu leaves): out=%.2e past=%.2e state=%.2e bad=%d\n",
                bad ? "FAIL" : "PASS", tag, leaves.size(), max_out_err, max_past_err, max_state_err, bad);
    return bad;
}

int test_ple_tree16(g::Stream s, const p::PolyTreeSpec& ts, const char* tag) {
    int bad = 0;
    const int channels = 512, conv_k = 4, dil = 3, hlen = (conv_k - 1) * dil, rows = int(ts.n);
    auto h_cin = rand_f32(size_t(rows) * channels, 201u, 0.6f);
    auto h_gat = rand_f32(size_t(rows) * channels, 202u, 0.6f);
    auto h_wc = rand_f32(size_t(channels) * conv_k, 203u, 0.4f);
    auto h_hist0 = rand_f32(size_t(channels) * hlen, 204u, 0.5f);
    auto h_hid0 = rand_f32(size_t(rows) * channels, 205u, 0.5f);

    Buffer d_cin(h_cin), d_gat(h_gat), d_wc(h_wc), d_hist(h_hist0), d_hid(h_hid0);
    Buffer d_ro_in(size_t(rows) * channels * 4);
    Buffer d_tree(sizeof(p::PolyTreeSpec));
    d_tree.put(&ts, sizeof(ts));

    p::q4_ple_conv_res_ro_tree(d_cin.as(), d_gat.as(), d_wc.as(), d_hist.as(), d_ro_in.as(), d_hid.as(),
                               d_tree.as<p::PolyTreeSpec>(), channels, conv_k, dil, rows, s);
    ck(g::stream_synchronize(s));

    auto hist_ro = d_hist.read<float>(h_hist0.size());
    if (std::memcmp(hist_ro.data(), h_hist0.data(), h_hist0.size() * 4) != 0) {
        std::printf("FAIL ple_tree16(%s): RO tree mutated live hist!\n", tag);
        return 1;
    }
    auto tree_hid = d_hid.read<float>(h_hid0.size());
    auto leaves = collect_leaves(ts);

    Buffer ref_hist(h_hist0.size() * 4), c_hist(h_hist0.size() * 4);
    float max_hid_err = 0.0f, max_hist_err = 0.0f;
    for (int leaf : leaves) {
        const int len = int(ts.depth[leaf]) + 1;
        p::Q4CommitPath path{};
        std::vector<float> s_cin(size_t(len) * channels), s_gat(size_t(len) * channels), s_hid(size_t(len) * channels);
        for (int step = 0; step < len; ++step) {
            const int node = int(ts.anc[leaf][step]);
            path.idx[step] = int8_t(node);
            std::memcpy(s_cin.data() + size_t(step) * channels, h_cin.data() + size_t(node) * channels,
                        size_t(channels) * 4);
            std::memcpy(s_gat.data() + size_t(step) * channels, h_gat.data() + size_t(node) * channels,
                        size_t(channels) * 4);
            std::memcpy(s_hid.data() + size_t(step) * channels, h_hid0.data() + size_t(node) * channels,
                        size_t(channels) * 4);
        }
        Buffer d_scin(s_cin), d_sgat(s_gat), d_shid(s_hid);
        ref_hist.put(h_hist0.data(), h_hist0.size() * 4);
        p::q4_ple_conv_res(d_scin.as(), d_sgat.as(), d_wc.as(), ref_hist.as(), d_shid.as(),
                           channels, conv_k, dil, len, s);
        c_hist.put(h_hist0.data(), h_hist0.size() * 4);
        p::q4_ple_hist_commit(d_ro_in.as(), c_hist.as(), channels, conv_k, dil, len, &path, s);
        ck(g::stream_synchronize(s));

        auto r_hid = d_shid.read<float>(s_hid.size());
        auto r_hist = ref_hist.read<float>(h_hist0.size());
        auto g_hist = c_hist.read<float>(h_hist0.size());
        for (int step = 0; step < len; ++step) {
            const int node = int(ts.anc[leaf][step]);
            for (int c = 0; c < channels; ++c) {
                const float e = std::fabs(tree_hid[size_t(node) * channels + c] - r_hid[size_t(step) * channels + c]);
                max_hid_err = std::max(max_hid_err, e);
                if (e > 1e-5f) ++bad;
            }
        }
        for (size_t i = 0; i < r_hist.size(); ++i) {
            const float e = std::fabs(g_hist[i] - r_hist[i]);
            max_hist_err = std::max(max_hist_err, e);
            if (e > 1e-6f) ++bad;
        }
    }
    std::printf("[%s] PLE 16-node RO tree + commit (%s, %zu leaves): hid=%.2e hist=%.2e bad=%d\n",
                bad ? "FAIL" : "PASS", tag, leaves.size(), max_hid_err, max_hist_err, bad);
    return bad;
}

int test_kv_compact16(g::Stream s) {
    int bad = 0;
    const p::PolyTreeSpec tb = make_tree_deep16();
    // Pick the deepest leaf (depth 11 -> n_keep = 12, exercises step 8..11 with path.idx[step] > step)
    int deep_leaf = 0;
    for (int b = 0; b < 16; ++b) {
        if (tb.depth[b] > tb.depth[deep_leaf]) deep_leaf = b;
    }
    const int n_keep = int(tb.depth[deep_leaf]) + 1;
    p::Q4CommitPath path{};
    for (int step = 0; step < n_keep; ++step) path.idx[step] = tb.anc[deep_leaf][step];

    const int n_kv = 2, head_dim = 256, stride = n_kv * head_dim, nb = stride / 32;
    const int64_t pos0 = 37;
    const int total_rows = int(pos0) + 16;

    // 1) FP16 (kv_mode = 0), 2 layers
    {
        std::vector<uint16_t> k0(size_t(total_rows) * stride), v0(size_t(total_rows) * stride);
        std::vector<uint16_t> k1(size_t(total_rows) * stride), v1(size_t(total_rows) * stride);
        for (int r = 0; r < total_rows; ++r) {
            for (int c = 0; c < stride; ++c) {
                k0[size_t(r) * stride + c] = uint16_t((r * 131 + c * 7 + 1) & 0xFFFFu);
                v0[size_t(r) * stride + c] = uint16_t((r * 137 + c * 11 + 2) & 0xFFFFu);
                k1[size_t(r) * stride + c] = uint16_t((r * 149 + c * 13 + 3) & 0xFFFFu);
                v1[size_t(r) * stride + c] = uint16_t((r * 151 + c * 17 + 4) & 0xFFFFu);
            }
        }
        Buffer dk0(k0.size() * 2), dv0(v0.size() * 2), dk1(k1.size() * 2), dv1(v1.size() * 2);
        dk0.put(k0.data(), k0.size() * 2); dv0.put(v0.data(), v0.size() * 2);
        dk1.put(k1.data(), k1.size() * 2); dv1.put(v1.data(), v1.size() * 2);
        p::Q4KvCompactLayer layers[2]{};
        layers[0] = {dk0.ptr, dv0.ptr, nullptr, nullptr, nullptr, nullptr};
        layers[1] = {dk1.ptr, dv1.ptr, nullptr, nullptr, nullptr, nullptr};
        Buffer d_layers(sizeof(layers));
        d_layers.put(layers, sizeof(layers));
        p::q4_kv_compact_all_layers(d_layers.as<p::Q4KvCompactLayer>(), 2, 0, n_kv, head_dim, 0, pos0, n_keep, path, s);
        ck(g::stream_synchronize(s));

        auto gk0 = dk0.read<uint16_t>(k0.size()), gv0 = dv0.read<uint16_t>(v0.size());
        auto gk1 = dk1.read<uint16_t>(k1.size()), gv1 = dv1.read<uint16_t>(v1.size());
        for (int step = 0; step < n_keep; ++step) {
            const int src = int(path.idx[step]);
            for (int c = 0; c < stride; ++c) {
                const size_t dst_i = size_t(pos0 + step) * stride + c;
                const size_t src_i = size_t(pos0 + src) * stride + c;
                if (gk0[dst_i] != k0[src_i] || gv0[dst_i] != v0[src_i] ||
                    gk1[dst_i] != k1[src_i] || gv1[dst_i] != v1[src_i]) {
                    ++bad;
                }
            }
        }
    }

    // 2) Q8_0 (kv_mode = 1), 2 layers
    {
        const size_t q8_rs = size_t(stride);
        std::vector<int8_t> kc0(size_t(total_rows) * q8_rs), vc0(size_t(total_rows) * q8_rs);
        std::vector<uint16_t> ks0(size_t(total_rows) * nb), vs0(size_t(total_rows) * nb);
        std::vector<int8_t> kc1(size_t(total_rows) * q8_rs), vc1(size_t(total_rows) * q8_rs);
        std::vector<uint16_t> ks1(size_t(total_rows) * nb), vs1(size_t(total_rows) * nb);
        for (int r = 0; r < total_rows; ++r) {
            for (int c = 0; c < stride; ++c) {
                kc0[size_t(r) * q8_rs + c] = int8_t((r * 19 + c * 3 + 1) & 0x7F);
                vc0[size_t(r) * q8_rs + c] = int8_t((r * 23 + c * 5 + 2) & 0x7F);
                kc1[size_t(r) * q8_rs + c] = int8_t((r * 29 + c * 7 + 3) & 0x7F);
                vc1[size_t(r) * q8_rs + c] = int8_t((r * 31 + c * 11 + 4) & 0x7F);
            }
            for (int b = 0; b < nb; ++b) {
                ks0[size_t(r) * nb + b] = uint16_t((r * 41 + b * 3 + 5) & 0xFFFFu);
                vs0[size_t(r) * nb + b] = uint16_t((r * 43 + b * 5 + 6) & 0xFFFFu);
                ks1[size_t(r) * nb + b] = uint16_t((r * 47 + b * 7 + 7) & 0xFFFFu);
                vs1[size_t(r) * nb + b] = uint16_t((r * 53 + b * 11 + 8) & 0xFFFFu);
            }
        }
        Buffer dkc0(kc0.size()), dvc0(vc0.size()), dks0(ks0.size() * 2), dvs0(vs0.size() * 2);
        Buffer dkc1(kc1.size()), dvc1(vc1.size()), dks1(ks1.size() * 2), dvs1(vs1.size() * 2);
        dkc0.put(kc0.data(), kc0.size()); dvc0.put(vc0.data(), vc0.size());
        dks0.put(ks0.data(), ks0.size() * 2); dvs0.put(vs0.data(), vs0.size() * 2);
        dkc1.put(kc1.data(), kc1.size()); dvc1.put(vc1.data(), vc1.size());
        dks1.put(ks1.data(), ks1.size() * 2); dvs1.put(vs1.data(), vs1.size() * 2);

        p::Q4KvCompactLayer layers[2]{};
        layers[0] = {dkc0.ptr, dvc0.ptr, dks0.ptr, dvs0.ptr, nullptr, nullptr};
        layers[1] = {dkc1.ptr, dvc1.ptr, dks1.ptr, dvs1.ptr, nullptr, nullptr};
        Buffer d_layers(sizeof(layers));
        d_layers.put(layers, sizeof(layers));
        p::q4_kv_compact_all_layers(d_layers.as<p::Q4KvCompactLayer>(), 2, 1, n_kv, head_dim, q8_rs, pos0, n_keep,
                                    path, s);
        ck(g::stream_synchronize(s));

        auto gkc0 = dkc0.read<int8_t>(kc0.size()), gvc0 = dvc0.read<int8_t>(vc0.size());
        auto gks0 = dks0.read<uint16_t>(ks0.size()), gvs0 = dvs0.read<uint16_t>(vs0.size());
        auto gkc1 = dkc1.read<int8_t>(kc1.size()), gvc1 = dvc1.read<int8_t>(vc1.size());
        auto gks1 = dks1.read<uint16_t>(ks1.size()), gvs1 = dvs1.read<uint16_t>(vs1.size());
        for (int step = 0; step < n_keep; ++step) {
            const int src = int(path.idx[step]);
            for (int c = 0; c < stride; ++c) {
                const size_t di = size_t(pos0 + step) * q8_rs + c;
                const size_t si = size_t(pos0 + src) * q8_rs + c;
                if (gkc0[di] != kc0[si] || gvc0[di] != vc0[si] ||
                    gkc1[di] != kc1[si] || gvc1[di] != vc1[si]) {
                    ++bad;
                }
            }
            for (int b = 0; b < nb; ++b) {
                const size_t di = size_t(pos0 + step) * nb + b;
                const size_t si = size_t(pos0 + src) * nb + b;
                if (gks0[di] != ks0[si] || gvs0[di] != vs0[si] ||
                    gks1[di] != ks1[si] || gvs1[di] != vs1[si]) {
                    ++bad;
                }
            }
        }
    }
    std::printf("[%s] KV compact 16-node FP16 & Q8_0 (n_keep=%d > 8): bad=%d\n", bad ? "FAIL" : "PASS", n_keep, bad);
    return bad;
}

int run_qsa_tree_case(g::Stream s, const p::PolyTreeSpec& ts, int64_t pos, int64_t turn0,
                      bool adversarial_equal, bool use_at, bool chunked, const char* label) {
    int bad = 0;
    const int rows = int(ts.n);
    const int idx_heads = 4, idx_dim = 128, idx_block = 4, n_rot = 64, sections = 16;
    const float theta_scale = std::pow(1000000.0f, -2.0f / float(n_rot));
    const float eps = 1e-6f;
    const int top_blocks = 512;
    const int sel_cap = top_blocks * idx_block + idx_block - 1;
    const int max_blocks = int((pos + rows) / idx_block);
    const int nv_root = int(pos / idx_block);

    auto h_idx_q = rand_f32(size_t(rows) * idx_heads * idx_dim, uint32_t(300 + pos), 0.7f);
    auto h_idx_kraw = rand_f32(size_t(rows) * idx_dim, uint32_t(400 + pos), 0.7f);
    auto h_ring0 = rand_f32(32u * idx_dim, uint32_t(500 + pos), 0.7f);
    auto h_wk = rand_f32(size_t(idx_dim), 601u, 0.5f);
    for (float& x : h_wk) x = std::fabs(x) + 0.5f;

    // Populate prefix pool [0 .. nv_root - 1] and poison [nv_root .. max_blocks - 1] with NaN to prove Pass A
    // NEVER reads idx_pool for b >= nv_root!
    auto h_pool0 = rand_f32(size_t(max_blocks) * idx_dim, uint32_t(700 + pos), 0.7f);
    for (int b = nv_root; b < max_blocks; ++b) {
        for (int d = 0; d < idx_dim; ++d) {
            h_pool0[size_t(b) * idx_dim + d] = std::numeric_limits<float>::quiet_NaN();
        }
    }

    Buffer d_idx_q(h_idx_q), d_idx_kraw(h_idx_kraw), d_ring(h_ring0), d_wk(h_wk), d_pool(h_pool0);
    Buffer d_tree(sizeof(p::PolyTreeSpec));
    d_tree.put(&ts, sizeof(ts));
    Buffer d_score(size_t(rows) * max_blocks * 4);
    Buffer d_sel_ids(size_t(rows) * sel_cap * 4);
    Buffer d_sel_cnt(size_t(rows) * 4);
    Buffer d_at(2 * sizeof(long long));
    long long h_at[2] = {pos, turn0};
    d_at.put(h_at, sizeof(h_at));
    const long long* at_ptr = use_at ? d_at.as<long long>() : nullptr;

    if (adversarial_equal) {
        // Test Top-K mode == 2 adversarial all-equal scores directly with tree remap.
        std::vector<float> eq_sc(size_t(rows) * max_blocks, -std::numeric_limits<float>::infinity());
        for (int b = 0; b < rows; ++b) {
            const int nv_b = int((pos + int64_t(ts.depth[b]) + 1) / idx_block);
            for (int blk = 0; blk < nv_b; ++blk) eq_sc[size_t(b) * max_blocks + blk] = 1.25f;
        }
        d_score.put(eq_sc.data(), eq_sc.size() * 4);
        if (chunked) {
            p::q4_qsa_topk_tree(d_score.as(), max_blocks, d_sel_ids.as<int32_t>(), sel_cap, d_sel_cnt.as<int32_t>(),
                                d_tree.as<p::PolyTreeSpec>(), top_blocks, idx_block, pos, 0, 8, s, at_ptr);
            p::q4_qsa_topk_tree(d_score.as() + 8 * size_t(max_blocks), max_blocks,
                                d_sel_ids.as<int32_t>() + 8 * size_t(sel_cap), sel_cap, d_sel_cnt.as<int32_t>() + 8,
                                d_tree.as<p::PolyTreeSpec>(), top_blocks, idx_block, pos, 8, rows - 8, s, at_ptr);
        } else {
            p::q4_qsa_topk_tree(d_score.as(), max_blocks, d_sel_ids.as<int32_t>(), sel_cap, d_sel_cnt.as<int32_t>(),
                                d_tree.as<p::PolyTreeSpec>(), top_blocks, idx_block, pos, 0, rows, s, at_ptr);
        }
        ck(g::stream_synchronize(s));
        auto got_cnt = d_sel_cnt.read<int32_t>(rows);
        auto got_ids = d_sel_ids.read<int32_t>(size_t(rows) * sel_cap);

        for (int b = 0; b < rows; ++b) {
            const int64_t p_b = pos + int64_t(ts.depth[b]);
            const int n_kv = int(p_b + 1);
            const int nv = n_kv / idx_block;
            const int n_tail = n_kv - nv * idx_block;
            const int expect_cnt = (nv <= top_blocks) ? n_kv : (top_blocks * idx_block + n_tail);
            if (got_cnt[b] != expect_cnt) {
                std::printf("FAIL %s node %d: sel_count=%d expected %d\n", label, b, got_cnt[b], expect_cnt);
                ++bad;
                continue;
            }
            std::vector<int32_t> exp_ids;
            exp_ids.reserve(expect_cnt);
            if (nv <= top_blocks) {
                for (int j = 0; j < n_kv; ++j) {
                    exp_ids.push_back(j >= pos ? int32_t(pos + ts.anc[b][j - pos]) : j);
                }
            } else {
                // Lowest block indices win ties: blocks 0..top_blocks-1, plus tail nv*idx_block .. n_kv-1
                for (int blk = 0; blk < top_blocks; ++blk) {
                    for (int c = 0; c < idx_block; ++c) {
                        const int t = blk * idx_block + c;
                        exp_ids.push_back(t >= pos ? int32_t(pos + ts.anc[b][t - pos]) : t);
                    }
                }
                for (int t = 0; t < n_tail; ++t) {
                    const int pos_t = nv * idx_block + t;
                    exp_ids.push_back(pos_t >= pos ? int32_t(pos + ts.anc[b][pos_t - pos]) : pos_t);
                }
            }
            for (int j = 0; j < expect_cnt; ++j) {
                if (got_ids[size_t(b) * sel_cap + j] != exp_ids[j]) {
                    std::printf("FAIL %s node %d idx %d: got %d exp %d\n", label, b, j,
                                got_ids[size_t(b) * sel_cap + j], exp_ids[j]);
                    ++bad;
                    break;
                }
            }
        }
        std::printf("[%s] QSA Tree16 %s: bad=%d\n", bad ? "FAIL" : "PASS", label, bad);
        return bad;
    }

    // Normal full score + topk test
    if (chunked) {
        const size_t iq = size_t(idx_heads) * idx_dim;
        p::q4_qsa_score_tree(d_idx_q.as(), d_pool.as(), d_idx_kraw.as(), d_ring.as(), d_wk.as(),
                             d_tree.as<p::PolyTreeSpec>(), d_score.as(), max_blocks, max_blocks,
                             idx_heads, idx_dim, idx_block, n_rot, theta_scale, sections, eps,
                             pos, turn0, 0, 8, s, at_ptr);
        p::q4_qsa_topk_tree(d_score.as(), max_blocks, d_sel_ids.as<int32_t>(), sel_cap, d_sel_cnt.as<int32_t>(),
                            d_tree.as<p::PolyTreeSpec>(), top_blocks, idx_block, pos, 0, 8, s, at_ptr);
        p::q4_qsa_score_tree(d_idx_q.as() + 8 * iq, d_pool.as(), d_idx_kraw.as(), d_ring.as(), d_wk.as(),
                             d_tree.as<p::PolyTreeSpec>(), d_score.as() + 8 * size_t(max_blocks), max_blocks, max_blocks,
                             idx_heads, idx_dim, idx_block, n_rot, theta_scale, sections, eps,
                             pos, turn0, 8, rows - 8, s, at_ptr);
        p::q4_qsa_topk_tree(d_score.as() + 8 * size_t(max_blocks), max_blocks,
                            d_sel_ids.as<int32_t>() + 8 * size_t(sel_cap), sel_cap, d_sel_cnt.as<int32_t>() + 8,
                            d_tree.as<p::PolyTreeSpec>(), top_blocks, idx_block, pos, 8, rows - 8, s, at_ptr);
    } else {
        p::q4_qsa_score_tree(d_idx_q.as(), d_pool.as(), d_idx_kraw.as(), d_ring.as(), d_wk.as(),
                             d_tree.as<p::PolyTreeSpec>(), d_score.as(), max_blocks, max_blocks,
                             idx_heads, idx_dim, idx_block, n_rot, theta_scale, sections, eps,
                             pos, turn0, 0, rows, s, at_ptr);
        p::q4_qsa_topk_tree(d_score.as(), max_blocks, d_sel_ids.as<int32_t>(), sel_cap, d_sel_cnt.as<int32_t>(),
                            d_tree.as<p::PolyTreeSpec>(), top_blocks, idx_block, pos, 0, rows, s, at_ptr);
    }
    ck(g::stream_synchronize(s));

    // Verify ring and pool were NOT modified (0 writes to live indexer state!)
    auto ring_after = d_ring.read<float>(h_ring0.size());
    auto pool_after = d_pool.read<float>(h_pool0.size());
    if (std::memcmp(ring_after.data(), h_ring0.data(), h_ring0.size() * 4) != 0 ||
        std::memcmp(pool_after.data(), h_pool0.data(), h_pool0.size() * 4) != 0) {
        std::printf("FAIL %s: q4_qsa_score_tree mutated live idx_raw_ring or idx_pool!\n", label);
        return 1;
    }

    auto got_sc = d_score.read<float>(size_t(rows) * max_blocks);
    auto got_cnt = d_sel_cnt.read<int32_t>(rows);
    auto got_ids = d_sel_ids.read<int32_t>(size_t(rows) * sel_cap);

    // Reference: for each node b, run stock sequential q4_idx_store_pool + q4_qsa_score + q4_qsa_topk
    Buffer ref_ring(h_ring0.size() * 4), ref_pool(h_pool0.size() * 4);
    Buffer ref_sc(size_t(max_blocks) * 4), ref_ids(size_t(sel_cap) * 4), ref_cnt(4);
    float max_sc_diff = 0.0f;

    for (int b = 0; b < rows; ++b) {
        const int dep = int(ts.depth[b]);
        const int len = dep + 1;
        std::vector<float> chain_kraw(size_t(len) * idx_dim);
        for (int step = 0; step < len; ++step) {
            const int anc = int(ts.anc[b][step]);
            std::memcpy(chain_kraw.data() + size_t(step) * idx_dim, h_idx_kraw.data() + size_t(anc) * idx_dim,
                        size_t(idx_dim) * 4);
        }
        Buffer d_ckraw(chain_kraw);
        ref_ring.put(h_ring0.data(), h_ring0.size() * 4);
        ref_pool.put(h_pool0.data(), h_pool0.size() * 4);
        p::q4_idx_store_pool(d_ckraw.as(), d_wk.as(), ref_ring.as(), ref_pool.as(),
                             idx_dim, idx_block, n_rot, theta_scale, sections, pos, turn0, len, eps, s);
        const float* qb = d_idx_q.as() + size_t(b) * size_t(idx_heads) * idx_dim;
        p::q4_qsa_score(qb, ref_pool.as(), ref_sc.as(), max_blocks, max_blocks,
                        idx_heads, idx_dim, idx_block, pos + dep, 1, s);
        p::q4_qsa_topk(ref_sc.as(), max_blocks, ref_ids.as<int32_t>(), sel_cap, ref_cnt.as<int32_t>(),
                       top_blocks, idx_block, pos + dep, 1, s);
        ck(g::stream_synchronize(s));

        auto r_sc = ref_sc.read<float>(max_blocks);
        auto r_cnt = ref_cnt.read<int32_t>(1);
        auto r_ids = ref_ids.read<int32_t>(sel_cap);

        for (int blk = 0; blk < max_blocks; ++blk) {
            const float gv = got_sc[size_t(b) * max_blocks + blk];
            const float rv = r_sc[blk];
            if (std::isinf(rv) && rv < 0.0f) {
                if (!(std::isinf(gv) && gv < 0.0f)) {
                    std::printf("FAIL %s node %d blk %d: got %g expected -INF\n", label, b, blk, gv);
                    ++bad;
                    break;
                }
            } else {
                const float d = std::fabs(gv - rv);
                max_sc_diff = std::max(max_sc_diff, d);
                if (!std::isfinite(gv) || d > 1e-5f) {
                    std::printf("FAIL %s node %d blk %d: got %g ref %g diff %g\n", label, b, blk, gv, rv, d);
                    ++bad;
                    break;
                }
            }
        }
        if (got_cnt[b] != r_cnt[0]) {
            std::printf("FAIL %s node %d: sel_count=%d ref=%d\n", label, b, got_cnt[b], r_cnt[0]);
            ++bad;
            continue;
        }
        for (int j = 0; j < r_cnt[0]; ++j) {
            const int32_t raw_id = r_ids[j];
            const int32_t exp_id = (raw_id >= pos) ? int32_t(pos + ts.anc[b][raw_id - pos]) : raw_id;
            if (got_ids[size_t(b) * sel_cap + j] != exp_id) {
                std::printf("FAIL %s node %d sel_id[%d]: got %d exp %d (raw %d)\n",
                            label, b, j, got_ids[size_t(b) * sel_cap + j], exp_id, raw_id);
                ++bad;
                break;
            }
        }
    }

    std::printf("[%s] QSA Tree16 %s: max_score_diff=%.2e bad=%d\n", bad ? "FAIL" : "PASS", label, max_sc_diff, bad);
    return bad;
}

int test_router_plus_shgate_mr16(g::Stream s) {
    int bad = 0;
    const int n_embd = 2048, n_expert = 128;
    auto h_wg_f32 = rand_f32(size_t(n_expert) * n_embd, 801u, 0.25f);
    std::vector<uint16_t> h_wg_bf16(h_wg_f32.size());
    for (size_t i = 0; i < h_wg_f32.size(); ++i) h_wg_bf16[i] = f32_to_bf16(h_wg_f32[i]);
    auto h_wsh = rand_f32(size_t(n_embd), 802u, 0.25f);
    auto h_xn = rand_f32(16u * n_embd, 803u, 0.5f);

    Buffer d_wg_f32(h_wg_f32), d_wg_bf16(h_wg_bf16.size() * 2), d_wsh(h_wsh), d_xn(h_xn);
    d_wg_bf16.put(h_wg_bf16.data(), h_wg_bf16.size() * 2);

    for (int rows : {12, 16}) {
        for (int is_bf16 : {0, 1}) {
            Buffer d_rl(size_t(rows) * n_expert * 4), d_sg(size_t(rows) * 4);
            p::q4_router_plus_shgate(is_bf16 ? d_wg_bf16.ptr : d_wg_f32.ptr, is_bf16 != 0,
                                     d_wsh.as(), d_xn.as(), d_rl.as(), d_sg.as(),
                                     n_embd, n_expert, rows, s);
            ck(g::stream_synchronize(s));
            auto got_rl = d_rl.read<float>(size_t(rows) * n_expert);
            auto got_sg = d_sg.read<float>(size_t(rows));

            float max_rl = 0.0f, max_sg = 0.0f;
            for (int r = 0; r < rows; ++r) {
                double sg_ref = 0.0;
                for (int c = 0; c < n_embd; ++c) sg_ref += double(h_wsh[c]) * double(h_xn[size_t(r) * n_embd + c]);
                const float esg = std::fabs(got_sg[r] - float(sg_ref));
                max_sg = std::max(max_sg, esg);
                if (!std::isfinite(got_sg[r]) || esg > 1e-3f) ++bad;
                for (int e = 0; e < n_expert; ++e) {
                    double acc = 0.0;
                    for (int c = 0; c < n_embd; ++c) {
                        const float w = is_bf16 ? bf16_to_f32(h_wg_bf16[size_t(e) * n_embd + c])
                                                : h_wg_f32[size_t(e) * n_embd + c];
                        acc += double(w) * double(h_xn[size_t(r) * n_embd + c]);
                    }
                    const float erl = std::fabs(got_rl[size_t(r) * n_expert + e] - float(acc));
                    max_rl = std::max(max_rl, erl);
                    if (!std::isfinite(got_rl[size_t(r) * n_expert + e]) || erl > 1e-3f) ++bad;
                }
            }
            std::printf("[%s] router_plus_shgate rows=%d %s: max_rl=%.2e max_sg=%.2e bad=%d\n",
                        bad ? "FAIL" : "PASS", rows, is_bf16 ? "BF16" : "F32", max_rl, max_sg, bad);
        }
    }
    return bad;
}

int test_df2_eval_accept_tree(g::Stream s) {
    int bad = 0;
    // Build a 16-node tree with depth up to 7 AND multiple forks (including sibling tie-break):
    //   0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7   (depth 7 chain)
    //   0 -> 8 -> 9 -> 10 -> 11                (depth 4 fork off root)
    //   8 -> 12 -> 13                          (depth 3 sub-fork off 8)
    //   0 -> 14                                (third child of root for sibling tie-break with node 8)
    //   1 -> 15                                (fork off node 1)
    const int8_t raw_par[16] = {-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 10, 8, 12, 0, 1};
    const int32_t raw_tok[16] = {100, 101, 102, 103, 104, 105, 106, 107,
                                 208, 209, 210, 211, 212, 213, 208, 115};
    p::PolyTreeSpec ts{};
    int32_t dfs_tok[15] = {};
    p::rebuild_poly_tree_dfs(16, raw_par, raw_tok, nullptr, ts, dfs_tok, nullptr);
    int32_t win_tok[16] = {};
    win_tok[0] = raw_tok[0];
    for (int i = 1; i < 16; ++i) win_tok[i] = dfs_tok[i - 1];

    // Map raw node id -> DFS index via parent/token inspection (raw_prob == nullptr preserves child order):
    auto find_child = [&](int cur, int32_t tok) -> int {
        for (int b = cur + 1; b < 16; ++b) {
            if (int(ts.parent[b]) == cur && win_tok[b] == tok) return b;
        }
        return -1;
    };

    const int n1 = find_child(0, 101);
    const int n2 = find_child(n1, 102);
    const int n3 = find_child(n2, 103);
    const int n4 = find_child(n3, 104);
    const int n5 = find_child(n4, 105);
    const int n6 = find_child(n5, 106);
    const int n7 = find_child(n6, 107);
    const int n8 = find_child(0, 208);   // lowest-index child of 0 with token 208 (sibling 14 also has 208!)
    const int n9 = find_child(n8, 209);
    const int n10 = find_child(n9, 210);
    const int n11 = find_child(n10, 211);
    if (n7 < 0 || n11 < 0 || n8 < 0) {
        std::printf("FAIL test_df2_eval_accept_tree: failed to locate expected DFS nodes\n");
        return 1;
    }
    // Verify sibling tie-break duplicate exists at higher DFS index under root 0:
    int dup_sib = -1;
    for (int b = n8 + 1; b < 16; ++b) {
        if (int(ts.parent[b]) == 0 && win_tok[b] == 208) {
            dup_sib = b;
            break;
        }
    }
    if (dup_sib < 0) {
        std::printf("FAIL test_df2_eval_accept_tree: missing duplicate sibling under root\n");
        return 1;
    }

    Buffer d_tree(sizeof(ts));
    d_tree.put(&ts, sizeof(ts));
    Buffer d_win(16 * sizeof(int32_t));
    d_win.put(win_tok, sizeof(win_tok));
    Buffer d_picks(16 * sizeof(p::Likeliest));
    Buffer d_meta(32 * sizeof(int32_t));
    Buffer d_acc(2 * sizeof(int32_t));
    Buffer d_cpath(8 * sizeof(int32_t));

    auto run_case = [&](const char* label, const std::vector<int>& path, int32_t final_anchor,
                        int64_t pos0, int32_t epoch, int32_t mask_tok) {
        std::vector<p::Likeliest> picks(16);
        for (int i = 0; i < 16; ++i) picks[i] = {9000 + i, 0.5f};
        for (size_t k = 0; k + 1 < path.size(); ++k) {
            picks[size_t(path[k])] = {win_tok[path[k + 1]], 0.9f};
        }
        picks[size_t(path.back())] = {final_anchor, 0.8f};
        // Give duplicate sibling a distinct pick so if tie-break wrongly picked dup_sib, anchor/path would fail!
        if (path.size() >= 2 && path[1] == n8) {
            picks[size_t(dup_sib)] = {77777, 0.99f};
        }
        d_picks.put(picks.data(), picks.size() * sizeof(p::Likeliest));
        std::vector<int32_t> sentinel(32, -777);
        d_meta.put(sentinel.data(), sentinel.size() * 4);
        int32_t s_acc[2] = {-777, -777};
        d_acc.put(s_acc, sizeof(s_acc));
        int32_t s_cp[8] = {-7, -7, -7, -7, -7, -7, -7, -7};
        d_cpath.put(s_cp, sizeof(s_cp));

        p::q4_df2_eval_accept_tree(d_picks.as<p::Likeliest>(), d_win.as<int32_t>(), d_tree.as<p::PolyTreeSpec>(),
                                   d_meta.as<int32_t>(), d_acc.as<int32_t>(), d_cpath.as<int32_t>(),
                                   16, pos0, epoch, mask_tok, s);
        ck(g::stream_synchronize(s));

        auto meta = d_meta.read<int32_t>(32);
        auto acc = d_acc.read<int32_t>(2);
        auto cp = d_cpath.read<int32_t>(8);

        const int n_acc = int(path.size());
        const int exp_right = n_acc - 1;
        const int exp_next_s = int(pos0) + n_acc;
        int cbad = 0;
        if (acc[0] != exp_right || acc[1] != final_anchor) {
            std::printf("FAIL df2_eval_accept_tree %s: acc={%d,%d} exp={%d,%d}\n",
                        label, acc[0], acc[1], exp_right, final_anchor);
            ++cbad;
        }
        for (int i = 0; i < 8; ++i) {
            const int exp_m0 = (i < n_acc) ? (int(pos0) + i) : -1;
            const int exp_m8 = exp_next_s + i;
            const int exp_m24 = (i == 0) ? final_anchor : mask_tok;
            const int exp_cp = (i < n_acc) ? path[size_t(i)] : 0;
            if (meta[i] != exp_m0) { std::printf("FAIL %s meta[%d]=%d exp %d\n", label, i, meta[i], exp_m0); ++cbad; }
            if (meta[8 + i] != exp_m8) { std::printf("FAIL %s meta[%d]=%d exp %d\n", label, 8 + i, meta[8 + i], exp_m8); ++cbad; }
            if (meta[24 + i] != exp_m24) { std::printf("FAIL %s meta[%d]=%d exp %d\n", label, 24 + i, meta[24 + i], exp_m24); ++cbad; }
            if (cp[i] != exp_cp) { std::printf("FAIL %s cpath[%d]=%d exp %d\n", label, i, cp[i], exp_cp); ++cbad; }
        }
        if (meta[16] != final_anchor || meta[17] != exp_next_s || meta[18] != epoch) {
            std::printf("FAIL %s meta[16..18]={%d,%d,%d} exp={%d,%d,%d}\n",
                        label, meta[16], meta[17], meta[18], final_anchor, exp_next_s, epoch);
            ++cbad;
        }
        std::printf("[%s] q4_df2_eval_accept_tree %s (n_acc=%d): bad=%d\n",
                    cbad ? "FAIL" : "PASS", label, n_acc, cbad);
        bad += cbad;
    };

    run_case("root_only_n1", {0}, 555, 100, 3, 255);
    run_case("forked_tiebreak_n5", {0, n8, n9, n10, n11}, 666, 2048, 7, 255);
    run_case("max_depth_n8", {0, n1, n2, n3, n4, n5, n6, n7}, 777, 16380, 11, 255);
    return bad;
}

}  // namespace

int main() {
    g::metal::set_optimize(true);
    g::Stream s = nullptr;
    ck(g::stream_create(&s));

    int bad = 0;
    bad += test_poly_tree_spec();

    const p::PolyTreeSpec tree_a = make_tree_7branch();
    const p::PolyTreeSpec tree_b = make_tree_deep16();
    bad += test_gdn_tree16(s, tree_a, "7branch");
    bad += test_gdn_tree16(s, tree_b, "deep16");
    bad += test_ple_tree16(s, tree_a, "7branch");
    bad += test_ple_tree16(s, tree_b, "deep16");
    bad += test_kv_compact16(s);

    // Full-context Tree-Aware QSA across small & large score_stride, boundary positions,
    // captured at!=nullptr, chunked row_off, and adversarial all-equal scores.
    bad += run_qsa_tree_case(s, tree_a, 4094,  4094, false, false, false, "pos4094_7br");
    bad += run_qsa_tree_case(s, tree_b, 4094,  4094, false, true,  false, "pos4094_deep_at");
    bad += run_qsa_tree_case(s, tree_a, 16382, 16382, false, false, false, "pos16382_7br");
    bad += run_qsa_tree_case(s, tree_b, 16382, 16382, false, true,  true,  "pos16382_deep_at_chunk");
    bad += run_qsa_tree_case(s, tree_b, 16382, 16382, false, false, false, "pos16382_deep");
    bad += run_qsa_tree_case(s, tree_a, 16384, 16384, false, false, false, "pos16384_tail0");
    bad += run_qsa_tree_case(s, tree_b, 16383, 16383, false, true,  false, "pos16383_root_blk_at");
    bad += run_qsa_tree_case(s, tree_b, 16382, 16382, true,  false, false, "pos16382_adv_equal");
    bad += run_qsa_tree_case(s, tree_a, 16382, 16382, true,  true,  true,  "pos16382_adv_equal_at_chunk");

    bad += test_router_plus_shgate_mr16(s);
    bad += test_df2_eval_accept_tree(s);

    ck(g::stream_destroy(s));
    if (bad) {
        std::printf("FAILED: %d total errors\n", bad);
        return 1;
    }
    std::printf("ALL poly_tree16_qsa_metal_test CHECKS PASSED!\n");
    return 0;
}
