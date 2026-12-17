// metal/poly_tests/poly_batch_df2_metal_test.cpp - Parity & isolation unit tests for concurrent batch DFlash2:
//   1) Multi-seq Copy-on-Commit RO-GDN (q4_gdn_decode_fused_ro_seqs + q4_gdn_commit_all_layers_seqs)
//      across 4 sequences with mixed windows (6, 8, 5, 7) and mixed accepted counts (1, 8, 3, 5)
//      + Q8_1 out_xq parity + n_keep=0 skip check + bit-exact read-only past/state guarantee
//   2) Multi-seq Copy-on-Commit RO-PLE (q4_ple_conv_res_ro_seqs + q4_ple_hist_commit_seqs)
//      across 4 sequences with mixed windows (6, 8, 5, 7) and mixed accepted counts (1, 8, 3, 5)
//      + bit-exact read-only hist guarantee
//   3) Multi-slot DFlash2Drafter (copy_slot, reset_slot, context_slot, draft_slot, batch_landing,
//      draft_batch) across Q4_0 and Q8_0 (device embed & host embed), verifying exact token parity
//      and < 1e-4 probability parity against 4 independent single-slot DFlash2Drafter instances
//      with shared-prefix copy_slot(0 -> 1..3), mixed n_new = (1, 5, 3, 7) & (4, 0, 6, 2),
//      non-contiguous row_off, and isolated reset_slot(2).
#include "dflash2_poly.hpp"
#include "ggml.h"
#include "gguf_types.hpp"
#include "hw_topo.hpp"
#include "qwen4_kernels.hpp"
#include "runtime.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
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
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 64u);
    return uint16_t((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

// ============================================================================
// 1. Multi-Seq Copy-on-Commit RO-GDN + Commit Test
// ============================================================================

int test_gdn_ro_seqs(g::Stream s, bool with_xq) {
    int bad = 0;
    constexpr int n_seqs = 4;
    constexpr int n_layers = 2;
    const int seq_rows[n_seqs] = {6, 8, 5, 7};
    const int seq_keep[n_seqs] = {1, 8, 3, 5};
    const int seq_off[n_seqs] = {0, 6, 14, 19};
    constexpr int total_rows = 26;

    const int s_dim = 128;
    const int v_heads = 4;
    const int k_heads = 2;
    const int d_inner = v_heads * s_dim;
    const int qk_dim = k_heads * s_dim;
    const int conv_dim = 2 * qk_dim + d_inner;
    const int qg_cols = conv_dim + d_inner;
    const float eps = 1e-6f;
    // Q8_1 block: 36 bytes per 32 floats
    const size_t xq_row_bytes = size_t(d_inner / 32) * 36u;

    struct LayerData {
        std::vector<float> qg, ba, cw, dt, a, onorm;
        std::vector<float> past0[n_seqs], state0[n_seqs];
        std::unique_ptr<Buffer> d_qg, d_ba, d_cw, d_dt, d_a, d_onorm;
        std::unique_ptr<Buffer> d_past[n_seqs], d_state[n_seqs];
        std::unique_ptr<Buffer> d_ro_raw, d_ro_qkv, d_ro_alpha, d_ro_beta;
        std::unique_ptr<Buffer> d_out, d_out_xq;
    };

    LayerData L[n_layers];
    for (int l = 0; l < n_layers; ++l) {
        const uint32_t base_seed = 1000u + uint32_t(l) * 100u;
        L[l].qg = rand_f32(size_t(total_rows) * qg_cols, base_seed + 1u, 0.5f);
        L[l].ba = rand_f32(size_t(total_rows) * 2 * v_heads, base_seed + 2u, 0.5f);
        L[l].cw = rand_f32(size_t(conv_dim) * 4, base_seed + 3u, 0.4f);
        L[l].dt = rand_f32(size_t(v_heads), base_seed + 4u, 0.2f);
        L[l].a = rand_f32(size_t(v_heads), base_seed + 5u, 0.2f);
        for (float& x : L[l].a) x = -std::fabs(x) - 0.05f;
        L[l].onorm = rand_f32(size_t(s_dim), base_seed + 6u, 0.5f);

        L[l].d_qg = std::make_unique<Buffer>(L[l].qg);
        L[l].d_ba = std::make_unique<Buffer>(L[l].ba);
        L[l].d_cw = std::make_unique<Buffer>(L[l].cw);
        L[l].d_dt = std::make_unique<Buffer>(L[l].dt);
        L[l].d_a = std::make_unique<Buffer>(L[l].a);
        L[l].d_onorm = std::make_unique<Buffer>(L[l].onorm);
        L[l].d_ro_raw = std::make_unique<Buffer>(size_t(total_rows) * conv_dim * 4u);
        L[l].d_ro_qkv = std::make_unique<Buffer>(size_t(total_rows) * conv_dim * 4u);
        L[l].d_ro_alpha = std::make_unique<Buffer>(size_t(total_rows) * v_heads * 4u);
        L[l].d_ro_beta = std::make_unique<Buffer>(size_t(total_rows) * v_heads * 4u);
        L[l].d_out = std::make_unique<Buffer>(size_t(total_rows) * d_inner * 4u);
        if (with_xq) L[l].d_out_xq = std::make_unique<Buffer>(size_t(total_rows) * xq_row_bytes);

        p::Q4GdnRoSeqs segs{};
        segs.n = n_seqs;
        for (int i = 0; i < n_seqs; ++i) {
            L[l].past0[i] = rand_f32(size_t(conv_dim) * 3, base_seed + 20u + uint32_t(i) * 2u, 0.5f);
            L[l].state0[i] = rand_f32(size_t(v_heads) * s_dim * s_dim, base_seed + 21u + uint32_t(i) * 2u, 0.2f);
            L[l].d_past[i] = std::make_unique<Buffer>(L[l].past0[i]);
            L[l].d_state[i] = std::make_unique<Buffer>(L[l].state0[i]);
            segs.first[i] = seq_off[i];
            segs.rows[i] = seq_rows[i];
            segs.past[i] = L[l].d_past[i]->as();
            segs.state[i] = L[l].d_state[i]->as();
        }

        p::q4_gdn_decode_fused_ro_seqs(
            L[l].d_qg->as(), L[l].d_ba->as(), L[l].d_cw->as(), segs,
            L[l].d_ro_raw->as(), L[l].d_ro_qkv->as(), L[l].d_ro_alpha->as(), L[l].d_ro_beta->as(),
            L[l].d_dt->as(), L[l].d_a->as(), L[l].d_onorm->as(),
            L[l].d_out->as(), with_xq ? L[l].d_out_xq->ptr : nullptr,
            s_dim, v_heads, k_heads, total_rows, eps, s);
    }
    ck(g::stream_synchronize(s));

    // Verify READ-ONLY guarantee: live past & state untouched bit-for-bit before commit.
    for (int l = 0; l < n_layers; ++l) {
        for (int i = 0; i < n_seqs; ++i) {
            auto p_ro = L[l].d_past[i]->read<float>(L[l].past0[i].size());
            auto s_ro = L[l].d_state[i]->read<float>(L[l].state0[i].size());
            if (std::memcmp(p_ro.data(), L[l].past0[i].data(), L[l].past0[i].size() * 4u) != 0 ||
                std::memcmp(s_ro.data(), L[l].state0[i].data(), L[l].state0[i].size() * 4u) != 0) {
                std::printf("FAIL test_gdn_ro_seqs(xq=%d): layer %d seq %d mutated live past/state!\n",
                            int(with_xq), l, i);
                return 1;
            }
        }
    }

    // Also include a sentinel n_keep = 0 item to verify it is skipped without touching its buffers.
    std::vector<float> zero_past0 = rand_f32(size_t(conv_dim) * 3, 9991u, 0.5f);
    std::vector<float> zero_state0 = rand_f32(size_t(v_heads) * s_dim * s_dim, 9992u, 0.2f);
    Buffer d_zero_past(zero_past0), d_zero_state(zero_state0);

    // Single commit call across all layers x seqs + n_keep=0 sentinel.
    std::vector<p::Q4GdnRoCommitItem> items;
    items.reserve(size_t(n_layers * n_seqs + 1));
    for (int l = 0; l < n_layers; ++l) {
        for (int i = 0; i < n_seqs; ++i) {
            items.push_back(p::Q4GdnRoCommitItem{
                L[l].d_past[i]->as(),
                L[l].d_state[i]->as(),
                L[l].d_ro_raw->as() + size_t(seq_off[i]) * conv_dim,
                L[l].d_ro_qkv->as() + size_t(seq_off[i]) * conv_dim,
                L[l].d_ro_alpha->as() + size_t(seq_off[i]) * v_heads,
                L[l].d_ro_beta->as() + size_t(seq_off[i]) * v_heads,
                seq_keep[i],
                0,
            });
        }
    }
    items.push_back(p::Q4GdnRoCommitItem{
        d_zero_past.as(), d_zero_state.as(),
        L[0].d_ro_raw->as(), L[0].d_ro_qkv->as(), L[0].d_ro_alpha->as(), L[0].d_ro_beta->as(),
        0, 0,
    });
    p::q4_gdn_commit_all_layers_seqs(items.data(), int(items.size()), s_dim, v_heads, k_heads, s);
    ck(g::stream_synchronize(s));

    // Verify n_keep = 0 sentinel remained untouched bit-for-bit.
    {
        auto zp = d_zero_past.read<float>(zero_past0.size());
        auto zs = d_zero_state.read<float>(zero_state0.size());
        if (std::memcmp(zp.data(), zero_past0.data(), zero_past0.size() * 4u) != 0 ||
            std::memcmp(zs.data(), zero_state0.data(), zero_state0.size() * 4u) != 0) {
            std::printf("FAIL test_gdn_ro_seqs(xq=%d): n_keep=0 item mutated past/state!\n", int(with_xq));
            return 1;
        }
    }

    // Compare outputs (full seq_rows[i]) and committed states (only seq_keep[i]) against independent reference.
    float max_out_err = 0.0f, max_past_err = 0.0f, max_state_err = 0.0f;
    int xq_byte_diffs = 0;

    Buffer ref_qkv(size_t(8) * conv_dim * 4u), ref_alpha(size_t(8) * v_heads * 4u);
    Buffer ref_beta(size_t(8) * v_heads * 4u), ref_out(size_t(8) * d_inner * 4u);
    Buffer ref_out_xq(size_t(8) * xq_row_bytes);

    for (int l = 0; l < n_layers; ++l) {
        auto got_out = L[l].d_out->read<float>(size_t(total_rows) * d_inner);
        std::vector<uint8_t> got_xq;
        if (with_xq) got_xq = L[l].d_out_xq->read<uint8_t>(size_t(total_rows) * xq_row_bytes);

        for (int i = 0; i < n_seqs; ++i) {
            const int rows = seq_rows[i];
            const int keep = seq_keep[i];
            const int off = seq_off[i];

            std::vector<float> sqg(L[l].qg.begin() + ptrdiff_t(off) * qg_cols,
                                   L[l].qg.begin() + ptrdiff_t(off + rows) * qg_cols);
            std::vector<float> sba(L[l].ba.begin() + ptrdiff_t(off) * 2 * v_heads,
                                   L[l].ba.begin() + ptrdiff_t(off + rows) * 2 * v_heads);
            Buffer d_sqg(sqg), d_sba(sba);

            // Reference 1: full `rows` for output parity.
            Buffer ref_past_full(L[l].past0[i]), ref_state_full(L[l].state0[i]);
            p::q4_gdn_decode_fused(
                d_sqg.as(), d_sba.as(), L[l].d_cw->as(), ref_past_full.as(),
                ref_qkv.as(), ref_alpha.as(), ref_beta.as(),
                L[l].d_dt->as(), L[l].d_a->as(), ref_state_full.as(), L[l].d_onorm->as(),
                ref_out.as(), with_xq ? ref_out_xq.ptr : nullptr,
                s_dim, v_heads, k_heads, rows, eps, s);

            // Reference 2: ONLY `keep` rows for committed past/state parity (proves rejected rows never mutate state).
            Buffer ref_past_keep(L[l].past0[i]), ref_state_keep(L[l].state0[i]);
            p::q4_gdn_decode_fused(
                d_sqg.as(), d_sba.as(), L[l].d_cw->as(), ref_past_keep.as(),
                ref_qkv.as(), ref_alpha.as(), ref_beta.as(),
                L[l].d_dt->as(), L[l].d_a->as(), ref_state_keep.as(), L[l].d_onorm->as(),
                ref_out.as(), nullptr,
                s_dim, v_heads, k_heads, keep, eps, s);
            // Re-run full into ref_out after keep overwrote ref_out? Wait: read ref_out BEFORE ref_keep!
            ck(g::stream_synchronize(s));
            // Let's re-run full into ref_out cleanly so ref_out holds the full `rows` outputs.
            ref_past_full.put(L[l].past0[i].data(), L[l].past0[i].size() * 4u);
            ref_state_full.put(L[l].state0[i].data(), L[l].state0[i].size() * 4u);
            p::q4_gdn_decode_fused(
                d_sqg.as(), d_sba.as(), L[l].d_cw->as(), ref_past_full.as(),
                ref_qkv.as(), ref_alpha.as(), ref_beta.as(),
                L[l].d_dt->as(), L[l].d_a->as(), ref_state_full.as(), L[l].d_onorm->as(),
                ref_out.as(), with_xq ? ref_out_xq.ptr : nullptr,
                s_dim, v_heads, k_heads, rows, eps, s);
            ck(g::stream_synchronize(s));

            auto r_out = ref_out.read<float>(size_t(rows) * d_inner);
            for (int t = 0; t < rows; ++t) {
                for (int j = 0; j < d_inner; ++j) {
                    const float gv = got_out[size_t(off + t) * d_inner + j];
                    const float rv = r_out[size_t(t) * d_inner + j];
                    const float e = std::fabs(gv - rv);
                    max_out_err = std::max(max_out_err, e);
                    if (!std::isfinite(gv) || e > 1e-5f) ++bad;
                }
            }
            if (with_xq) {
                auto r_xq = ref_out_xq.read<uint8_t>(size_t(rows) * xq_row_bytes);
                for (size_t b = 0; b < r_xq.size(); ++b) {
                    if (got_xq[size_t(off) * xq_row_bytes + b] != r_xq[b]) ++xq_byte_diffs;
                }
            }

            auto gp = L[l].d_past[i]->read<float>(L[l].past0[i].size());
            auto gs = L[l].d_state[i]->read<float>(L[l].state0[i].size());
            auto rp = ref_past_keep.read<float>(L[l].past0[i].size());
            auto rs = ref_state_keep.read<float>(L[l].state0[i].size());
            for (size_t k = 0; k < rp.size(); ++k) {
                const float e = std::fabs(gp[k] - rp[k]);
                max_past_err = std::max(max_past_err, e);
                if (!std::isfinite(gp[k]) || e > 1e-5f) ++bad;
            }
            for (size_t k = 0; k < rs.size(); ++k) {
                const float e = std::fabs(gs[k] - rs[k]);
                max_state_err = std::max(max_state_err, e);
                if (!std::isfinite(gs[k]) || e > 1e-5f) ++bad;
            }
        }
    }
    if (with_xq && xq_byte_diffs > 0) bad += xq_byte_diffs;

    std::printf("[%s] Multi-seq RO-GDN + commit (4 seqs, rows=6,8,5,7 keep=1,8,3,5, xq=%d): "
                "out=%.2e past=%.2e state=%.2e xq_diffs=%d bad=%d\n",
                bad ? "FAIL" : "PASS", int(with_xq), max_out_err, max_past_err, max_state_err, xq_byte_diffs, bad);
    return bad;
}

// ============================================================================
// 2. Multi-Seq Copy-on-Commit RO-PLE + Commit Test
// ============================================================================

int test_ple_ro_seqs(g::Stream s) {
    int bad = 0;
    constexpr int n_seqs = 4;
    const int seq_rows[n_seqs] = {6, 8, 5, 7};
    const int seq_keep[n_seqs] = {1, 8, 3, 5};
    const int seq_off[n_seqs] = {0, 6, 14, 19};
    constexpr int total_rows = 26;

    const int channels = 512, conv_k = 4, dil = 3, hlen = (conv_k - 1) * dil;
    auto h_cin = rand_f32(size_t(total_rows) * channels, 2001u, 0.6f);
    auto h_gat = rand_f32(size_t(total_rows) * channels, 2002u, 0.6f);
    auto h_wc = rand_f32(size_t(channels) * conv_k, 2003u, 0.4f);
    auto h_hid0 = rand_f32(size_t(total_rows) * channels, 2004u, 0.5f);

    Buffer d_cin(h_cin), d_gat(h_gat), d_wc(h_wc), d_hid(h_hid0);
    Buffer d_ro_in(size_t(total_rows) * channels * 4u);

    std::vector<float> hist0[n_seqs];
    std::unique_ptr<Buffer> d_hist[n_seqs];
    p::Q4PleRoSeqs segs{};
    segs.n = n_seqs;
    for (int i = 0; i < n_seqs; ++i) {
        hist0[i] = rand_f32(size_t(channels) * hlen, 2100u + uint32_t(i), 0.5f);
        d_hist[i] = std::make_unique<Buffer>(hist0[i]);
        segs.first[i] = seq_off[i];
        segs.rows[i] = seq_rows[i];
        segs.hist[i] = d_hist[i]->as();
    }

    p::q4_ple_conv_res_ro_seqs(d_cin.as(), d_gat.as(), d_wc.as(), segs, d_ro_in.as(), d_hid.as(),
                               channels, conv_k, dil, total_rows, s);
    ck(g::stream_synchronize(s));

    // Verify READ-ONLY guarantee: live hist untouched bit-for-bit before commit.
    for (int i = 0; i < n_seqs; ++i) {
        auto h_ro = d_hist[i]->read<float>(hist0[i].size());
        if (std::memcmp(h_ro.data(), hist0[i].data(), hist0[i].size() * 4u) != 0) {
            std::printf("FAIL test_ple_ro_seqs: seq %d mutated live hist!\n", i);
            return 1;
        }
    }

    auto got_hid = d_hid.read<float>(h_hid0.size());

    // Single commit call across all 4 sequences + n_keep=0 sentinel.
    std::vector<float> zero_hist0 = rand_f32(size_t(channels) * hlen, 2999u, 0.5f);
    Buffer d_zero_hist(zero_hist0);
    p::Q4PleCommitItem items[n_seqs + 1]{};
    for (int i = 0; i < n_seqs; ++i) {
        items[i] = {d_hist[i]->as(), d_ro_in.as() + size_t(seq_off[i]) * channels, seq_keep[i], 0};
    }
    items[n_seqs] = {d_zero_hist.as(), d_ro_in.as(), 0, 0};
    p::q4_ple_hist_commit_seqs(items, n_seqs + 1, channels, conv_k, dil, s);
    ck(g::stream_synchronize(s));

    {
        auto zh = d_zero_hist.read<float>(zero_hist0.size());
        if (std::memcmp(zh.data(), zero_hist0.data(), zero_hist0.size() * 4u) != 0) {
            std::printf("FAIL test_ple_ro_seqs: n_keep=0 item mutated hist!\n");
            return 1;
        }
    }

    float max_hid_err = 0.0f, max_hist_err = 0.0f;
    for (int i = 0; i < n_seqs; ++i) {
        const int rows = seq_rows[i];
        const int keep = seq_keep[i];
        const int off = seq_off[i];

        std::vector<float> scin(h_cin.begin() + ptrdiff_t(off) * channels,
                                h_cin.begin() + ptrdiff_t(off + rows) * channels);
        std::vector<float> sgat(h_gat.begin() + ptrdiff_t(off) * channels,
                                h_gat.begin() + ptrdiff_t(off + rows) * channels);
        std::vector<float> shid_full(h_hid0.begin() + ptrdiff_t(off) * channels,
                                     h_hid0.begin() + ptrdiff_t(off + rows) * channels);
        std::vector<float> shid_keep(h_hid0.begin() + ptrdiff_t(off) * channels,
                                     h_hid0.begin() + ptrdiff_t(off + keep) * channels);

        Buffer d_scin(scin), d_sgat(sgat), d_shid_full(shid_full), d_shid_keep(shid_keep);
        Buffer ref_hist_full(hist0[i]), ref_hist_keep(hist0[i]);

        p::q4_ple_conv_res(d_scin.as(), d_sgat.as(), d_wc.as(), ref_hist_full.as(), d_shid_full.as(),
                           channels, conv_k, dil, rows, s);
        p::q4_ple_conv_res(d_scin.as(), d_sgat.as(), d_wc.as(), ref_hist_keep.as(), d_shid_keep.as(),
                           channels, conv_k, dil, keep, s);
        ck(g::stream_synchronize(s));

        auto r_hid = d_shid_full.read<float>(shid_full.size());
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < channels; ++c) {
                const float e = std::fabs(got_hid[size_t(off + t) * channels + c] - r_hid[size_t(t) * channels + c]);
                max_hid_err = std::max(max_hid_err, e);
                if (!std::isfinite(got_hid[size_t(off + t) * channels + c]) || e > 1e-5f) ++bad;
            }
        }

        auto g_hist = d_hist[i]->read<float>(hist0[i].size());
        auto r_hist = ref_hist_keep.read<float>(hist0[i].size());
        for (size_t k = 0; k < r_hist.size(); ++k) {
            const float e = std::fabs(g_hist[k] - r_hist[k]);
            max_hist_err = std::max(max_hist_err, e);
            if (!std::isfinite(g_hist[k]) || e > 1e-6f) ++bad;
        }
    }

    std::printf("[%s] Multi-seq RO-PLE + commit (4 seqs, rows=6,8,5,7 keep=1,8,3,5): "
                "hid=%.2e hist=%.2e bad=%d\n",
                bad ? "FAIL" : "PASS", max_hid_err, max_hist_err, bad);
    return bad;
}

// ============================================================================
// 3. Multi-Slot DFlash2Drafter (copy_slot, reset_slot, context_slot, draft_batch)
// ============================================================================

struct StTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<uint16_t> bf16;
};

void write_synth_dflash2_dir(const std::string& dir, int N, int L, int NH, int NKV, int I, int V, int B,
                             const std::vector<int>& taps) {
    std::filesystem::create_directories(dir);
    std::mt19937 rng(314159u);
    auto make_t = [&](const std::string& name, std::vector<int64_t> shape, float scale, float bias) {
        size_t count = 1;
        for (int64_t d : shape) count *= size_t(d);
        std::uniform_real_distribution<float> dist(-scale, scale);
        StTensor t;
        t.name = name;
        t.shape = std::move(shape);
        t.bf16.resize(count);
        for (size_t i = 0; i < count; ++i) t.bf16[i] = f32_to_bf16(bias + dist(rng));
        return t;
    };

    const int HD = 128;
    const int KS = 2;
    const int GRP = 16;
    const int RANK = 256;
    const int TAP_N = int(taps.size()) * N;
    const int HQ = NH * HD;
    const int KV = NKV * HD;
    const int DYN_R = 2 * KS * (N / GRP);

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
        << "    \"target_layer_ids\": [";
    for (size_t i = 0; i < taps.size(); ++i) cfg << (i ? ", " : "") << taps[i];
    cfg << "],\n"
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

int test_dflash2_batch_slots(const std::string& model_dir, p::DFlash2Drafter::WeightQuant quant,
                             bool use_device_embed, const char* tag) {
    using p::DFlash2Drafter;
    int bad = 0;
    const int N = 512, V = 256, B = 8, nd = B - 1, TAP_N = 2 * N;
    constexpr int n_slots = 4;

    auto h_embed = rand_f32(size_t(V) * N, 4001u, 0.4f);
    auto h_head = rand_f32(size_t(V) * N, 4002u, 0.3f);
    Buffer d_embed(h_embed), d_head(h_head);

    auto bind_one = [&](DFlash2Drafter& d) -> bool {
        DFlash2Drafter::LoadOptions opts;
        opts.quant = quant;
        std::string err;
        if (!d.load(model_dir, 0, err, opts)) {
            std::printf("FAIL %s: load: %s\n", tag, err.c_str());
            return false;
        }
        if (use_device_embed) {
            if (!d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err)) {
                std::printf("FAIL %s: bind_device_embed: %s\n", tag, err.c_str());
                return false;
            }
        } else {
            const float* ep = h_embed.data();
            if (!d.bind_host_embed(
                    [ep, N, V](int32_t tok, float* out) {
                        if (tok < 0 || tok >= V) std::memset(out, 0, size_t(N) * 4u);
                        else std::memcpy(out, ep + size_t(tok) * N, size_t(N) * 4u);
                    },
                    err)) {
                std::printf("FAIL %s: bind_host_embed: %s\n", tag, err.c_str());
                return false;
            }
        }
        if (!d.bind_head(d_head.ptr, p::kTypeF32, V, {}, err)) {
            std::printf("FAIL %s: bind_head: %s\n", tag, err.c_str());
            return false;
        }
        return true;
    };

    DFlash2Drafter batched;
    DFlash2Drafter refs[n_slots];
    if (!bind_one(batched)) return 1;
    for (int i = 0; i < n_slots; ++i) {
        if (!bind_one(refs[i])) return 1;
    }

    const size_t vram_before_slots = batched.vram_bytes();
    // 1) Shared prefix prefill into slot 0, then copy_slot(0 -> 1..3)
    const int pref_len = 12;
    auto h_pref = rand_f32(size_t(pref_len) * TAP_N, 4100u, 0.5f);
    Buffer d_pref(h_pref);
    std::string err;
    if (!batched.context_slot(0, d_pref.as(), pref_len, 0, err)) {
        std::printf("FAIL %s: context_slot(0): %s\n", tag, err.c_str());
        return 1;
    }
    for (int i = 0; i < n_slots; ++i) {
        if (!refs[i].context(d_pref.as(), pref_len, 0, err)) {
            std::printf("FAIL %s: ref[%d].context: %s\n", tag, i, err.c_str());
            return 1;
        }
    }
    for (int i = 1; i < n_slots; ++i) {
        if (!batched.copy_slot(0, i, err)) {
            std::printf("FAIL %s: copy_slot(0 -> %d): %s\n", tag, i, err.c_str());
            return 1;
        }
    }
    const size_t vram_after_slots = batched.vram_bytes();
    if (vram_after_slots <= vram_before_slots) {
        std::printf("FAIL %s: expected lazy slot VRAM growth (%zu -> %zu)\n", tag, vram_before_slots, vram_after_slots);
        ++bad;
    }

    float* landing = batched.batch_landing(err);
    if (!landing || batched.batch_landing_rows() != 32) {
        std::printf("FAIL %s: batch_landing: %s\n", tag, err.c_str());
        return 1;
    }

    float max_prob_err = 0.0f;
    int tok_mismatches = 0;

    // Helper: run one round of draft_batch vs 4 independent ref[i].draft()
    auto run_round = [&](const char* rname, const int n_new[n_slots], const int row_off[n_slots],
                         const int64_t pos0[n_slots], const int32_t anchors[n_slots], uint32_t seed) {
        std::vector<float> h_land(size_t(32) * TAP_N, 0.0f);
        std::vector<float> per_slot_taps[n_slots];
        for (int i = 0; i < n_slots; ++i) {
            if (n_new[i] > 0) {
                per_slot_taps[i] = rand_f32(size_t(n_new[i]) * TAP_N, seed + uint32_t(i) * 17u, 0.5f);
                std::memcpy(h_land.data() + size_t(row_off[i]) * TAP_N, per_slot_taps[i].data(),
                            per_slot_taps[i].size() * 4u);
            }
        }
        ck(g::memcpy_sync(landing, h_land.data(), h_land.size() * 4u, g::kHostToDevice));

        DFlash2Drafter::BatchSlotReq reqs[n_slots]{};
        for (int i = 0; i < n_slots; ++i) {
            reqs[i].slot = i;
            reqs[i].row_off = row_off[i];
            reqs[i].n_new = n_new[i];
            reqs[i].pos0 = pos0[i];
            reqs[i].anchor = anchors[i];
        }
        int32_t b_toks[n_slots * nd]{};
        float b_probs[n_slots * nd]{};
        if (!batched.draft_batch(landing, reqs, n_slots, b_toks, b_probs, nd, err)) {
            std::printf("FAIL %s (%s): draft_batch: %s\n", tag, rname, err.c_str());
            ++bad;
            return;
        }

        for (int i = 0; i < n_slots; ++i) {
            std::unique_ptr<Buffer> d_st;
            if (n_new[i] > 0) d_st = std::make_unique<Buffer>(per_slot_taps[i]);
            int32_t r_toks[nd]{};
            float r_probs[nd]{};
            if (!refs[i].draft(d_st ? d_st->as() : nullptr, n_new[i], pos0[i], anchors[i], r_toks, r_probs, err)) {
                std::printf("FAIL %s (%s): ref[%d].draft: %s\n", tag, rname, i, err.c_str());
                ++bad;
                return;
            }
            for (int j = 0; j < nd; ++j) {
                const int32_t gt = b_toks[i * nd + j];
                const int32_t rt = r_toks[j];
                const float pe = std::fabs(b_probs[i * nd + j] - r_probs[j]);
                max_prob_err = std::max(max_prob_err, pe);
                if (gt != rt) {
                    ++tok_mismatches;
                    ++bad;
                    if (tok_mismatches <= 8) {
                        std::printf("  MISMATCH %s (%s) slot=%d j=%d got=%d (p=%.6f) ref=%d (p=%.6f)\n",
                                    tag, rname, i, j, gt, b_probs[i * nd + j], rt, r_probs[j]);
                    }
                }
                if (!std::isfinite(b_probs[i * nd + j]) || pe > 1e-4f) ++bad;
            }
        }
    };

    // Round 1: mixed n_new = (1, 5, 3, 7) with non-monotonic row_off to verify gather indexing.
    {
        const int n_new[n_slots] = {1, 5, 3, 7};
        const int row_off[n_slots] = {10, 0, 12, 16};
        const int64_t pos0[n_slots] = {12, 12, 12, 12};
        const int32_t anchors[n_slots] = {17, 42, 99, 203};
        run_round("r1_mixed_1_5_3_7", n_new, row_off, pos0, anchors, 4200u);
    }

    // Round 2: mixed n_new = (4, 0, 6, 2) including n_new=0 slot!
    {
        const int n_new[n_slots] = {4, 0, 6, 2};
        const int row_off[n_slots] = {0, 0, 4, 10};
        const int64_t pos0[n_slots] = {13, 17, 15, 19};
        const int32_t anchors[n_slots] = {55, 81, 134, 22};
        run_round("r2_mixed_4_0_6_2", n_new, row_off, pos0, anchors, 4300u);
    }

    // Round 3: reset_slot(2) only -> re-seed slot 2 from pos 0; slots 0, 1, 3 MUST stay untouched!
    {
        batched.reset_slot(2);
        refs[2].reset();
        auto fresh2 = rand_f32(size_t(5) * TAP_N, 4400u, 0.5f);
        Buffer d_fresh2(fresh2);
        if (!batched.context_slot(2, d_fresh2.as(), 5, 0, err) || !refs[2].context(d_fresh2.as(), 5, 0, err)) {
            std::printf("FAIL %s: slot 2 reset+reseed: %s\n", tag, err.c_str());
            return 1;
        }
        const int n_new[n_slots] = {2, 3, 1, 2};
        const int row_off[n_slots] = {0, 2, 5, 6};
        const int64_t pos0[n_slots] = {17, 17, 5, 21};
        const int32_t anchors[n_slots] = {11, 77, 188, 240};
        run_round("r3_after_reset_slot2", n_new, row_off, pos0, anchors, 4500u);
    }

    // Round 4: solo draft_slot(1) after batch rounds matches ref[1].draft()
    {
        auto solo_taps = rand_f32(size_t(3) * TAP_N, 4600u, 0.5f);
        Buffer d_solo(solo_taps);
        int32_t gt[nd]{}, rt[nd]{};
        float gp[nd]{}, rp[nd]{};
        if (!batched.draft_slot(1, d_solo.as(), 3, 20, 63, gt, gp, err) ||
            !refs[1].draft(d_solo.as(), 3, 20, 63, rt, rp, err)) {
            std::printf("FAIL %s: draft_slot(1): %s\n", tag, err.c_str());
            return 1;
        }
        for (int j = 0; j < nd; ++j) {
            const float pe = std::fabs(gp[j] - rp[j]);
            max_prob_err = std::max(max_prob_err, pe);
            if (gt[j] != rt[j]) { ++tok_mismatches; ++bad; }
            if (!std::isfinite(gp[j]) || pe > 1e-4f) ++bad;
        }
    }

    std::printf("[%s] DFlash2 multi-slot %s: tok_mismatches=%d max_prob_err=%.2e bad=%d\n",
                bad ? "FAIL" : "PASS", tag, tok_mismatches, max_prob_err, bad);
    return bad;
}

// ============================================================================
// 4. draft_batch() Metal Graph Capture ON vs OFF Parity + LRU + Reset/Copy
// ============================================================================

int test_dflash2_batch_graphs(const std::string& model_dir, bool use_device_embed, const char* tag) {
    using p::DFlash2Drafter;
    int bad = 0;
    const int N = 512, V = 256, B = 8, nd = B - 1, TAP_N = 2 * N;

    auto h_embed = rand_f32(size_t(V) * N, 5001u, 0.4f);
    auto h_head_f32 = rand_f32(size_t(V) * N, 5002u, 0.3f);
    // Quantize LM head to Q6_K (type 14) so draft_batch exercises native_mmvq_max_rows + Q6_K dispatch!
    const size_t q6_bytes = strata::kernels::native_mmvq_weight_bytes(14, N, V);
    std::vector<uint8_t> h_head_q6(q6_bytes);
    ggml_quantize_init(GGML_TYPE_Q6_K);
    std::vector<float> imatrix(size_t(N), 1.0f);
    ggml_quantize_chunk(GGML_TYPE_Q6_K, h_head_f32.data(), h_head_q6.data(), 0, V, N, imatrix.data());

    Buffer d_embed(h_embed);
    Buffer d_head_q6(q6_bytes);
    d_head_q6.put(h_head_q6.data(), q6_bytes);

    auto bind_one = [&](DFlash2Drafter& d, bool graphs_on) -> bool {
        DFlash2Drafter::LoadOptions opts;
        opts.quant = DFlash2Drafter::WeightQuant::kQ4_0;
        std::string err;
        if (!d.load(model_dir, 0, err, opts)) {
            std::printf("FAIL %s: load: %s\n", tag, err.c_str());
            return false;
        }
        d.set_graphs_enabled(graphs_on);
        if (use_device_embed) {
            if (!d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err)) {
                std::printf("FAIL %s: bind_device_embed: %s\n", tag, err.c_str());
                return false;
            }
        } else {
            const float* ep = h_embed.data();
            if (!d.bind_host_embed(
                    [ep, N, V](int32_t tok, float* out) {
                        if (tok < 0 || tok >= V) std::memset(out, 0, size_t(N) * 4u);
                        else std::memcpy(out, ep + size_t(tok) * N, size_t(N) * 4u);
                    },
                    err)) {
                std::printf("FAIL %s: bind_host_embed: %s\n", tag, err.c_str());
                return false;
            }
        }
        if (!d.bind_head(d_head_q6.ptr, 14u, V, {}, err)) {
            std::printf("FAIL %s: bind_head Q6_K: %s\n", tag, err.c_str());
            return false;
        }
        return true;
    };

    DFlash2Drafter g_on, g_off;
    if (!bind_one(g_on, true) || !bind_one(g_off, false)) return 1;

    std::string err;
    const int pref_len = 10;
    auto h_pref = rand_f32(size_t(pref_len) * TAP_N, 5100u, 0.5f);
    Buffer d_pref(h_pref);
    if (!g_on.context_slot(0, d_pref.as(), pref_len, 0, err) ||
        !g_off.context_slot(0, d_pref.as(), pref_len, 0, err)) {
        std::printf("FAIL %s: context_slot(0): %s\n", tag, err.c_str());
        return 1;
    }
    for (int s = 1; s <= 4; ++s) {
        if (!g_on.copy_slot(0, s, err) || !g_off.copy_slot(0, s, err)) {
            std::printf("FAIL %s: copy_slot(0 -> %d): %s\n", tag, s, err.c_str());
            return 1;
        }
    }

    float* land_on = g_on.batch_landing(err);
    float* land_off = g_off.batch_landing(err);
    if (!land_on || !land_off) {
        std::printf("FAIL %s: batch_landing: %s\n", tag, err.c_str());
        return 1;
    }

    int64_t slot_pos[5] = {pref_len, pref_len, pref_len, pref_len, pref_len};
    float max_prob_err = 0.0f;
    int tok_mismatches = 0;

    auto compare_call = [&](const char* rname, const std::vector<int>& slots, const std::vector<int>& n_news,
                            const std::vector<int32_t>& anchors, uint32_t seed) {
        const int nr = int(slots.size());
        std::vector<float> h_land(size_t(32) * TAP_N, 0.0f);
        std::vector<DFlash2Drafter::BatchSlotReq> reqs(static_cast<size_t>(nr));
        int off = 0;
        for (int i = 0; i < nr; ++i) {
            reqs[size_t(i)].slot = slots[size_t(i)];
            reqs[size_t(i)].row_off = off;
            reqs[size_t(i)].n_new = n_news[size_t(i)];
            reqs[size_t(i)].pos0 = slot_pos[slots[size_t(i)]];
            reqs[size_t(i)].anchor = anchors[size_t(i)];
            if (n_news[size_t(i)] > 0) {
                auto t = rand_f32(size_t(n_news[size_t(i)]) * TAP_N, seed + uint32_t(i) * 31u, 0.5f);
                std::memcpy(h_land.data() + size_t(off) * TAP_N, t.data(), t.size() * 4u);
                off += n_news[size_t(i)];
            }
            slot_pos[slots[size_t(i)]] += n_news[size_t(i)];
        }
        ck(g::memcpy_sync(land_on, h_land.data(), h_land.size() * 4u, g::kHostToDevice));
        ck(g::memcpy_sync(land_off, h_land.data(), h_land.size() * 4u, g::kHostToDevice));

        std::vector<int32_t> ton(size_t(nr * nd), 0), toff(size_t(nr * nd), 0);
        std::vector<float> pon(size_t(nr * nd), 0.0f), poff(size_t(nr * nd), 0.0f);
        if (!g_on.draft_batch(land_on, reqs.data(), nr, ton.data(), pon.data(), nd, err)) {
            std::printf("FAIL %s (%s) graph-on: %s\n", tag, rname, err.c_str());
            ++bad;
            return;
        }
        if (!g_off.draft_batch(land_off, reqs.data(), nr, toff.data(), poff.data(), nd, err)) {
            std::printf("FAIL %s (%s) graph-off: %s\n", tag, rname, err.c_str());
            ++bad;
            return;
        }
        for (int i = 0; i < nr * nd; ++i) {
            const float pe = std::fabs(pon[size_t(i)] - poff[size_t(i)]);
            max_prob_err = std::max(max_prob_err, pe);
            if (ton[size_t(i)] != toff[size_t(i)]) {
                ++tok_mismatches;
                ++bad;
                if (tok_mismatches <= 8) {
                    std::printf("  MISMATCH %s (%s) idx=%d on=%d (%.6f) off=%d (%.6f)\n",
                                tag, rname, i, ton[size_t(i)], pon[size_t(i)], toff[size_t(i)], poff[size_t(i)]);
                }
            }
            if (!std::isfinite(pon[size_t(i)]) || pe > 1e-6f) ++bad;
        }
    };

    // (a) Repeated calls on the same slot tuple (1, 2, 3, 4): 1st captures, 2nd & 3rd hit cache!
    const double cap_before = g_on.ms_capture;
    compare_call("tuple1234_capture", {1, 2, 3, 4}, {2, 5, 1, 4}, {11, 22, 33, 44}, 5200u);
    const double cap_after1 = g_on.ms_capture;
    compare_call("tuple1234_replay1", {1, 2, 3, 4}, {0, 3, 6, 2}, {55, 66, 77, 88}, 5300u);
    compare_call("tuple1234_replay2", {1, 2, 3, 4}, {4, 1, 0, 3}, {99, 101, 102, 103}, 5400u);
    const double cap_after3 = g_on.ms_capture;
    if (cap_after1 <= cap_before || cap_after3 != cap_after1 || g_off.ms_capture != 0.0) {
        std::printf("FAIL %s: expected capture once then cache hits (on: %.3f -> %.3f -> %.3f, off: %.3f)\n",
                    tag, cap_before, cap_after1, cap_after3, g_off.ms_capture);
        ++bad;
    }

    // (b) Changing slot subsets + LRU eviction (> 8 unique keys)
    compare_call("sub_1_2", {1, 2}, {3, 1}, {15, 25}, 5500u);
    compare_call("sub_1_2_3_4_hit", {1, 2, 3, 4}, {1, 2, 3, 1}, {35, 45, 55, 65}, 5510u);
    compare_call("sub_2_4", {2, 4}, {2, 4}, {75, 85}, 5520u);
    compare_call("sub_1_3", {1, 3}, {1, 2}, {95, 105}, 5530u);
    compare_call("sub_3_4", {3, 4}, {0, 3}, {115, 125}, 5540u);
    compare_call("sub_1_2_3", {1, 2, 3}, {2, 1, 2}, {135, 145, 155}, 5550u);
    compare_call("sub_2_3_4", {2, 3, 4}, {1, 0, 2}, {165, 175, 185}, 5560u);
    compare_call("sub_1_2_4", {1, 2, 4}, {3, 2, 1}, {195, 205, 215}, 5570u);
    compare_call("sub_1_3_4", {1, 3, 4}, {1, 1, 1}, {225, 235, 245}, 5580u);
    // Revisit evicted + resident subsets cleanly
    compare_call("sub_1_2_again", {1, 2}, {2, 0}, {14, 24}, 5590u);
    compare_call("sub_1_2_3_4_again", {1, 2, 3, 4}, {1, 1, 1, 1}, {34, 44, 54, 64}, 5600u);

    // (c) reset_slot(2) AND copy_slot(0, 2) between cached graph replays on (1, 2, 3, 4)
    g_on.reset_slot(2);
    g_off.reset_slot(2);
    slot_pos[2] = 0;
    {
        auto fresh2 = rand_f32(size_t(4) * TAP_N, 5700u, 0.5f);
        Buffer d_fresh2(fresh2);
        if (!g_on.context_slot(2, d_fresh2.as(), 4, 0, err) ||
            !g_off.context_slot(2, d_fresh2.as(), 4, 0, err)) {
            std::printf("FAIL %s: post-reset context_slot(2): %s\n", tag, err.c_str());
            return 1;
        }
        slot_pos[2] = 4;
    }
    compare_call("after_reset_slot2", {1, 2, 3, 4}, {2, 1, 3, 0}, {19, 29, 39, 49}, 5710u);

    if (!g_on.copy_slot(0, 2, err) || !g_off.copy_slot(0, 2, err)) {
        std::printf("FAIL %s: copy_slot(0, 2): %s\n", tag, err.c_str());
        return 1;
    }
    slot_pos[2] = slot_pos[0];
    compare_call("after_copy_slot0_to_2", {1, 2, 3, 4}, {1, 3, 0, 2}, {59, 69, 79, 89}, 5720u);

    // (d) Stream-sync on bind_* rebind + Step-A-launched / Step-B-failed recovery check
    if (use_device_embed) {
        // Trigger async context on slot 0, then immediately rebind embed callback & head to verify stream sync.
        if (!g_on.context_async(d_pref.as(), 2, slot_pos[0], err)) {
            std::printf("FAIL %s: context_async before rebind: %s\n", tag, err.c_str());
            ++bad;
        }
        if (!g_on.bind_embed_fn(
                [](const int32_t*, int, float*, void*) { throw std::runtime_error("injected embed fail"); }, err)) {
            std::printf("FAIL %s: bind_embed_fn: %s\n", tag, err.c_str());
            ++bad;
        }
        // Step A launches GPU context ingest (n_new > 0), then Step B throws -> must fail cleanly & sync stream.
        DFlash2Drafter::BatchSlotReq fail_reqs[2]{};
        fail_reqs[0] = {1, 0, 2, slot_pos[1], 17};
        fail_reqs[1] = {2, 2, 2, slot_pos[2], 27};
        std::vector<int32_t> ftoks(size_t(2 * nd), 0);
        std::vector<float> fprobs(size_t(2 * nd), 0.0f);
        std::string ferr;
        const bool ok_fail = g_on.draft_batch(land_on, fail_reqs, 2, ftoks.data(), fprobs.data(), nd, ferr);
        if (ok_fail || ferr.find("injected embed fail") == std::string::npos) {
            std::printf("FAIL %s: expected injected Step-B failure, got ok=%d err='%s'\n", tag, int(ok_fail),
                        ferr.c_str());
            ++bad;
        }
        // Rebind device embed & head (frees BatchWork & drops graphs after syncing streams), restore slots 1..2
        // from slot 0, and verify bit-exact recovery against g_off!
        if (!g_on.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) ||
            !g_on.bind_head(d_head_q6.ptr, 14u, V, {}, err)) {
            std::printf("FAIL %s: rebind after error: %s\n", tag, err.c_str());
            ++bad;
        }
        // Restore slot 0 on both to identical clean state and copy to slots 1..4
        g_on.reset_slot(0);
        g_off.reset_slot(0);
        if (!g_on.context_slot(0, d_pref.as(), pref_len, 0, err) ||
            !g_off.context_slot(0, d_pref.as(), pref_len, 0, err)) {
            std::printf("FAIL %s: post-rebind context_slot(0): %s\n", tag, err.c_str());
            ++bad;
        }
        for (int s = 1; s <= 4; ++s) {
            if (!g_on.copy_slot(0, s, err) || !g_off.copy_slot(0, s, err)) {
                std::printf("FAIL %s: post-rebind copy_slot(0 -> %d): %s\n", tag, s, err.c_str());
                ++bad;
            }
            slot_pos[s] = pref_len;
        }
        slot_pos[0] = pref_len;
        compare_call("after_rebind_and_error_recovery", {1, 2, 3, 4}, {2, 1, 3, 1}, {61, 71, 81, 91}, 5800u);
    }

    std::printf("[%s] DFlash2 batch graphs ON vs OFF (%s, Q6_K head): tok_mismatches=%d max_prob_err=%.2e bad=%d\n",
                bad ? "FAIL" : "PASS", tag, tok_mismatches, max_prob_err, bad);
    return bad;
}

// ============================================================================
// 5. Q6_K native_mmvq_max_rows / mulr16_plan Threshold Gate Test
// ============================================================================

int test_q6k_mulr16_thresholds() {
    int bad = 0;
    g::metal::set_optimize(true);
    g::DeviceProp prop{};
    const bool a10 = (g::get_device_properties(&prop, 0) == g::kSuccess && std::string(prop.gcnArchName) == "apple10");
    const char* env = std::getenv("STRATA_METAL_MULR16");
    const int mode = [&] {
        if (!a10) return 0;
        if (!env || !*env) return p::metal_detail::metal_autotune_enabled() ? 1 : 0;
        std::string s(env);
        for (char& ch : s) ch = char(std::tolower(static_cast<unsigned char>(ch)));
        if (s == "0" || s == "off" || s == "false" || s == "no") return 0;
        if (s == "1" || s == "on" || s == "true" || s == "yes") return 1;
        if (s == "all" || s == "2") return 2;
        return 0;
    }();

    struct Case {
        const char* name;
        int ni;
        int no;
        bool expect_m1;
    };
    const Case cases[] = {
        {"Q6_K_2048x12288_dense",     2048,  12288, false},
        {"Q6_K_4096x49152_157MiB",    4096,  49152, false},  // < 160 MiB & no < 65536: must stay off in mode 1
        {"Q6_K_2048x106299_df2vocab", 2048, 106299, true},   // 170.3 MiB & no >= 65536: unlocked for draft_vocab.bin
        {"Q6_K_2048x131072_210MiB",   2048, 131072, true},
        {"Q6_K_2048x248320_fullhead", 2048, 248320, true},
    };
    for (const auto& c : cases) {
        const int got = strata::kernels::native_mmvq_max_rows(14, c.ni, c.no);
        const int expect = (mode == 2) ? 16 : ((mode == 1 && c.expect_m1) ? 16 : 8);
        if (got != expect) {
            std::printf("FAIL %s: native_mmvq_max_rows(14, %d, %d) = %d, expected %d (a10=%d mode=%d)\n",
                        c.name, c.ni, c.no, got, expect, int(a10), mode);
            ++bad;
        }
    }
    std::printf("[%s] Q6_K native_mmvq_max_rows thresholds (a10=%d mode=%d): bad=%d\n",
                bad ? "FAIL" : "PASS", int(a10), mode, bad);
    return bad;
}

// ============================================================================
// 6. draft_batch() Step C Head Fusion Parity: head_indexed=true (curated draft_vocab)
//    AND head_indexed=false (full vocab) across Q8_0 and Q6_K LM heads, graph ON vs OFF
//    vs independent single-slot draft().
// ============================================================================

int test_dflash2_batch_head_indexed(const std::string& model_dir) {
    using p::DFlash2Drafter;
    int bad = 0;
    const int N = 512, V = 256, B = 8, nd = B - 1, TAP_N = 2 * N;

    auto h_embed = rand_f32(size_t(V) * N, 6001u, 0.4f);
    auto h_head_f32 = rand_f32(size_t(V) * N, 6002u, 0.35f);
    Buffer d_embed(h_embed);

    // Build curated draft_vocab subset (96 non-contiguous token IDs out of V=256)
    std::vector<int32_t> curated_vocab;
    curated_vocab.reserve(96);
    for (int i = 0; i < 96; ++i) curated_vocab.push_back((i * 5 + 3) % V);
    std::sort(curated_vocab.begin(), curated_vocab.end());
    curated_vocab.erase(std::unique(curated_vocab.begin(), curated_vocab.end()), curated_vocab.end());

    struct HeadCase {
        const char* name;
        ggml_type gtype;
        uint32_t ptype;
        bool indexed;
    };
    const HeadCase cases[] = {
        {"q8_0_head_indexed_true",  GGML_TYPE_Q8_0,  8u, true},
        {"q8_0_head_indexed_false", GGML_TYPE_Q8_0,  8u, false},
        {"q6_k_head_indexed_true",  GGML_TYPE_Q6_K, 14u, true},
        {"q6_k_head_indexed_false", GGML_TYPE_Q6_K, 14u, false},
    };

    for (const auto& hc : cases) {
        const size_t w_bytes = strata::kernels::native_mmvq_weight_bytes(int(hc.ptype), N, V);
        std::vector<uint8_t> h_w(w_bytes);
        ggml_quantize_init(hc.gtype);
        std::vector<float> imat(size_t(N), 1.0f);
        ggml_quantize_chunk(hc.gtype, h_head_f32.data(), h_w.data(), 0, V, N, imat.data());
        Buffer d_w(w_bytes);
        d_w.put(h_w.data(), w_bytes);

        const std::vector<int32_t> dvocab = hc.indexed ? curated_vocab : std::vector<int32_t>{};
        auto setup_one = [&](DFlash2Drafter& d, bool graphs_on) -> bool {
            DFlash2Drafter::LoadOptions opts;
            opts.quant = DFlash2Drafter::WeightQuant::kQ4_0;
            std::string err;
            if (!d.load(model_dir, 0, err, opts)) {
                std::printf("FAIL %s: load: %s\n", hc.name, err.c_str());
                return false;
            }
            d.set_graphs_enabled(graphs_on);
            if (!d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err)) {
                std::printf("FAIL %s: bind_device_embed: %s\n", hc.name, err.c_str());
                return false;
            }
            if (!d.bind_head(d_w.ptr, hc.ptype, V, dvocab, err)) {
                std::printf("FAIL %s: bind_head: %s\n", hc.name, err.c_str());
                return false;
            }
            return true;
        };

        // Test 3 active slots (3 * 7 = 21 logit rows > 8, forcing multi-chunk Step C in both indexed & full modes!)
        DFlash2Drafter b_on, b_off;
        std::vector<DFlash2Drafter> refs(3);
        if (!setup_one(b_on, true) || !setup_one(b_off, false)) {
            ++bad;
            continue;
        }
        bool ok_refs = true;
        for (int i = 0; i < 3; ++i) ok_refs = ok_refs && setup_one(refs[size_t(i)], false);
        if (!ok_refs) {
            ++bad;
            continue;
        }

        std::string err;
        const int pref_len = 8;
        auto h_pref = rand_f32(size_t(pref_len) * TAP_N, 6100u, 0.5f);
        Buffer d_pref(h_pref);
        if (!b_on.context_slot(0, d_pref.as(), pref_len, 0, err) ||
            !b_off.context_slot(0, d_pref.as(), pref_len, 0, err)) {
            std::printf("FAIL %s: context_slot(0): %s\n", hc.name, err.c_str());
            ++bad;
            continue;
        }
        for (int i = 0; i < 3; ++i) {
            const int slot = i + 1;
            if (!b_on.copy_slot(0, slot, err) || !b_off.copy_slot(0, slot, err) ||
                !refs[size_t(i)].context(d_pref.as(), pref_len, 0, err)) {
                std::printf("FAIL %s: copy/context slot %d: %s\n", hc.name, slot, err.c_str());
                ++bad;
                ok_refs = false;
                break;
            }
        }
        if (!ok_refs) continue;

        float* land_on = b_on.batch_landing(err);
        float* land_off = b_off.batch_landing(err);
        if (!land_on || !land_off) {
            std::printf("FAIL %s: batch_landing: %s\n", hc.name, err.c_str());
            ++bad;
            continue;
        }

        int64_t pos[3] = {pref_len, pref_len, pref_len};
        int tok_mismatch = 0;
        float max_perr = 0.0f;
        const int rounds_nnew[2][3] = {{2, 4, 1}, {3, 0, 2}};
        const int32_t rounds_anc[2][3] = {{13, 37, 73}, {19, 43, 89}};
        for (int rd = 0; rd < 2; ++rd) {
            std::vector<float> h_land(size_t(32) * TAP_N, 0.0f);
            DFlash2Drafter::BatchSlotReq reqs[3]{};
            int off = 0;
            std::vector<std::vector<float>> ref_taps(3);
            for (int i = 0; i < 3; ++i) {
                const int nn = rounds_nnew[rd][i];
                reqs[i] = {i + 1, off, nn, pos[i], rounds_anc[rd][i]};
                if (nn > 0) {
                    ref_taps[size_t(i)] = rand_f32(size_t(nn) * TAP_N, 6200u + uint32_t(rd * 100 + i * 17), 0.5f);
                    std::memcpy(h_land.data() + size_t(off) * TAP_N, ref_taps[size_t(i)].data(),
                                ref_taps[size_t(i)].size() * 4u);
                    off += nn;
                }
            }
            ck(g::memcpy_sync(land_on, h_land.data(), h_land.size() * 4u, g::kHostToDevice));
            ck(g::memcpy_sync(land_off, h_land.data(), h_land.size() * 4u, g::kHostToDevice));

            std::vector<int32_t> ton(size_t(3 * nd), 0), toff(size_t(3 * nd), 0);
            std::vector<float> pon(size_t(3 * nd), 0.0f), poff(size_t(3 * nd), 0.0f);
            if (!b_on.draft_batch(land_on, reqs, 3, ton.data(), pon.data(), nd, err) ||
                !b_off.draft_batch(land_off, reqs, 3, toff.data(), poff.data(), nd, err)) {
                std::printf("FAIL %s rd=%d draft_batch: %s\n", hc.name, rd, err.c_str());
                ++bad;
                break;
            }
            for (int i = 0; i < 3; ++i) {
                std::vector<int32_t> rt(size_t(nd), 0);
                std::vector<float> rp(size_t(nd), 0.0f);
                Buffer dtap(std::max<size_t>(ref_taps[size_t(i)].size(), 1u) * 4u);
                if (!ref_taps[size_t(i)].empty())
                    dtap.put(ref_taps[size_t(i)].data(), ref_taps[size_t(i)].size() * 4u);
                if (!refs[size_t(i)].draft(ref_taps[size_t(i)].empty() ? nullptr : dtap.as(),
                                           rounds_nnew[rd][i], pos[i], rounds_anc[rd][i],
                                           rt.data(), rp.data(), err)) {
                    std::printf("FAIL %s rd=%d ref[%d] draft: %s\n", hc.name, rd, i, err.c_str());
                    ++bad;
                    break;
                }
                pos[i] += rounds_nnew[rd][i];
                for (int j = 0; j < nd; ++j) {
                    const size_t idx = size_t(i * nd + j);
                    const float pe_g = std::fabs(pon[idx] - poff[idx]);
                    const float pe_r = std::fabs(pon[idx] - rp[size_t(j)]);
                    max_perr = std::max({max_perr, pe_g, pe_r});
                    if (ton[idx] != toff[idx] || ton[idx] != rt[size_t(j)]) {
                        ++tok_mismatch;
                        ++bad;
                        if (tok_mismatch <= 6) {
                            std::printf("  MISMATCH %s rd=%d s=%d j=%d on=%d off=%d ref=%d\n",
                                        hc.name, rd, i + 1, j, ton[idx], toff[idx], rt[size_t(j)]);
                        }
                    }
                    if (!std::isfinite(pon[idx]) || pe_g > 1e-6f || pe_r > 1e-4f) ++bad;
                    if (hc.indexed && !std::binary_search(curated_vocab.begin(), curated_vocab.end(), ton[idx])) {
                        std::printf("  OUT-OF-VOCAB %s tok=%d not in curated draft_vocab\n", hc.name, ton[idx]);
                        ++bad;
                    }
                }
            }
        }
        std::printf("[%s] DFlash2 batch Step C %s: tok_mismatch=%d max_perr=%.2e\n",
                    (tok_mismatch == 0 && max_perr <= 1e-4f) ? "PASS" : "FAIL", hc.name, tok_mismatch, max_perr);
    }
    return bad;
}

}  // namespace

int main() {
    int ndev = 0;
    if (g::device_count(&ndev) != g::kSuccess || ndev <= 0) {
        std::printf("SKIP poly_batch_df2_metal_test: no Metal device\n");
        return 77;
    }
    ck(g::set_device(0));
    g::Stream s = nullptr;
    ck(g::stream_create(&s));

    int bad = 0;
    bad += test_gdn_ro_seqs(s, false);
    bad += test_gdn_ro_seqs(s, true);
    bad += test_ple_ro_seqs(s);

    const std::string tmp_dir =
        (std::filesystem::temp_directory_path() / "poly_batch_df2_metal_test_model").string();
    write_synth_dflash2_dir(tmp_dir, /*N=*/512, /*L=*/2, /*NH=*/4, /*NKV=*/1, /*I=*/512, /*V=*/256, /*B=*/8, {0, 1});

    bad += test_dflash2_batch_slots(tmp_dir, p::DFlash2Drafter::WeightQuant::kQ4_0, true, "q4_0_dev_embed");
    bad += test_dflash2_batch_slots(tmp_dir, p::DFlash2Drafter::WeightQuant::kQ8_0, true, "q8_0_dev_embed");
    bad += test_dflash2_batch_slots(tmp_dir, p::DFlash2Drafter::WeightQuant::kQ4_0, false, "q4_0_host_embed");
    bad += test_dflash2_batch_graphs(tmp_dir, true, "dev_embed");
    bad += test_dflash2_batch_graphs(tmp_dir, false, "host_embed");
    bad += test_q6k_mulr16_thresholds();
    bad += test_dflash2_batch_head_indexed(tmp_dir);

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    ck(g::stream_destroy(s));

    if (bad) {
        std::printf("poly_batch_df2_metal_test: FAILED (%d errors)\n", bad);
        return 1;
    }
    std::printf("poly_batch_df2_metal_test: ALL PASSED\n");
    return 0;
}
