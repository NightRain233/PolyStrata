// metal/poly_tests/poly_batch_df2_metal_test.cpp - Parity & isolation unit tests for concurrent batch DFlash2:
//   1) Multi-seq Copy-on-Commit RO-GDN (q4_gdn_decode_fused_ro_seqs + q4_gdn_commit_all_layers_seqs)
//      across 4 sequences with mixed windows (6, 8, 5, 7) and mixed accepted counts (1, 8, 3, 5)
//      + Q8_1 out_xq parity + n_keep=0 skip check + bit-exact read-only past/state guarantee
//   2) Multi-seq Copy-on-Commit RO-PLE (q4_ple_conv_res_ro_seqs + q4_ple_hist_commit_seqs)
//      across 4 sequences with mixed windows (6, 8, 5, 7) and mixed accepted counts (1, 8, 3, 5)
//      + bit-exact read-only hist guarantee
//   3) Multi-slot DFlash2Drafter (copy_slot, reset_slot, context_slot, draft_slot, batch_landing,
//      draft_batch) across BF16, Q8_0, and Q4_0 (device embed & host embed), verifying exact token parity
//      and < 1e-4 probability parity against 4 independent single-slot DFlash2Drafter instances
//   4) draft_batch() Metal graph capture ON vs OFF parity + LRU eviction + reset/copy + rebind/error recovery
//   5) draft_batch() Step C head fusion parity (head_indexed=true curated draft_vocab & full vocab, Q8_0 & Q6_K)
//   6) STRATA_POLY_DF2_KV_FP16=1 vs =0 VRAM accounting + solo & batched parity
//   7) df2_attn_part_batch_f16 + df2_attn_merge_batch_f16 parity vs legacy per-slot FP16 attention
//   8) context_slot_async() + flush_async() parity across epochs & lengths 1..128
//   9) Zero-thrash dynamic max_drafts_override (nd=3,4,7)
//  10) BatchDraftCapTracker state machine
//  11) commit_batch_after() Layer-36 early batch commit + df2_kv_ring_batch_f16 parity (partial accepts, wrap, abort)
//  12) draft_batch_mini_tree() parity vs graph-OFF + BatchGraphKey isolation (mini_tree, tree_m, df2_attn_batch)
//  13) Q6_K compact head (N=2048, non-multiple-of-8 draft_vocab=4099): compact raw Q6_K + DF2_A10/Q8_V2 +
//      dense_a10=0 fallback + TileQ6K_N8 (head_pad_rows=4104) parity for draft_batch() & draft_batch_mini_tree() vs solo draft()
//  14) Opt-in step-verify GDN adjoint (STRATA_METAL_GDN_STEP_ADJOINT): env/override/eligibility policy checks,
//      non-Apple10 fail-closed 0-alloc check, and live Metal GPU parity (linear & branching mini-tree, FP32 & BF16,
//      including commit staging outputs and subsequent q4_gdn_commit_all_layers_seqs[_path] parity)
#include "batch_budget.hpp"
#include "batch_leviathan_ctx.hpp"
#include "batch_tree16_a10.hpp"
#include "dense_a10.hpp"
#include "df2_attn_cow_pack2.hpp"
#include "dflash2_a10_test.hpp"
#include "dflash2_poly.hpp"
#include "draft_head_screen.hpp"
#include "gdn_a10.hpp"
#include "gdn_a10_fused.hpp"
#include "gdn_state_bf16.hpp"
#include "gdn_step_adjoint.hpp"
#include "ggml.h"
#include "gguf_types.hpp"
#include "hw_topo.hpp"
#include "poly_tree.hpp"
#include "qwen4_kernels.hpp"
#include "repack.hpp"
#include "runtime.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/types.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace p = strata::poly;

namespace strata::poly::metal_detail {
void df2_test_attn_legacy_f16(const float* q, const void* kring, const void* vring,
                              const float* kblk, const float* vblk,
                              const int32_t* s_dev, const int64_t* tag, const int32_t* ep_dev,
                              float* part, float* ao_out, void* xq_out, float* xd_out, void* xh_out,
                              int ring_slots, int window, int n_heads, int n_kv, int n_blk, int is_causal,
                              void* stream);
bool df2_test_attn_batch_f16(const float* q, const void* const* krings, const void* const* vrings,
                             const float* kblk, const float* vblk,
                             const int32_t* meta, int meta_stride, int s_off, int ep_off, size_t meta_bytes,
                             const int64_t* const* tags,
                             float* part, float* ao_out, void* xq_out, float* xd_out, void* xh_out,
                             int n_reqs, int ring_slots, int window, int n_heads, int n_kv, int n_blk, int is_causal,
                             void* stream);
}  // namespace strata::poly::metal_detail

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

struct ScopedEnv {
    std::string key;
    bool had = false;
    std::string old;
    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had = true;
            old = cur;
        }
        if (v) setenv(k, v, 1);
        else unsetenv(k);
    }
    ~ScopedEnv() {
        if (had) setenv(key.c_str(), old.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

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

    // Sentinel n_keep = 0 item must be skipped without touching its buffers.
    std::vector<float> zero_past0 = rand_f32(size_t(conv_dim) * 3, 9991u, 0.5f);
    std::vector<float> zero_state0 = rand_f32(size_t(v_heads) * s_dim * s_dim, 9992u, 0.2f);
    Buffer d_zero_past(zero_past0), d_zero_state(zero_state0);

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

    {
        auto zp = d_zero_past.read<float>(zero_past0.size());
        auto zs = d_zero_state.read<float>(zero_state0.size());
        if (std::memcmp(zp.data(), zero_past0.data(), zero_past0.size() * 4u) != 0 ||
            std::memcmp(zs.data(), zero_state0.data(), zero_state0.size() * 4u) != 0) {
            std::printf("FAIL test_gdn_ro_seqs(xq=%d): n_keep=0 item mutated past/state!\n", int(with_xq));
            return 1;
        }
    }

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

            // Reference 1: ONLY `keep` rows for committed past/state parity.
            Buffer ref_past_keep(L[l].past0[i]), ref_state_keep(L[l].state0[i]);
            p::q4_gdn_decode_fused(
                d_sqg.as(), d_sba.as(), L[l].d_cw->as(), ref_past_keep.as(),
                ref_qkv.as(), ref_alpha.as(), ref_beta.as(),
                L[l].d_dt->as(), L[l].d_a->as(), ref_state_keep.as(), L[l].d_onorm->as(),
                ref_out.as(), nullptr,
                s_dim, v_heads, k_heads, keep, eps, s);

            // Reference 2: full `rows` for output parity.
            Buffer ref_past_full(L[l].past0[i]), ref_state_full(L[l].state0[i]);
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

    for (int i = 0; i < n_seqs; ++i) {
        auto h_ro = d_hist[i]->read<float>(hist0[i].size());
        if (std::memcmp(h_ro.data(), hist0[i].data(), hist0[i].size() * 4u) != 0) {
            std::printf("FAIL test_ple_ro_seqs: seq %d mutated live hist!\n", i);
            return 1;
        }
    }

    auto got_hid = d_hid.read<float>(h_hid0.size());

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
    const int want_landing = p::metal_step_r256_enabled() ? 256 : (p::metal_step_r64_enabled() ? 64 : 32);
    if (!landing || batched.batch_landing_rows() != want_landing) {
        std::printf("FAIL %s: batch_landing (got=%d want=%d): %s\n",
                    tag, batched.batch_landing_rows(), want_landing, err.c_str());
        return 1;
    }

    float max_prob_err = 0.0f;
    int tok_mismatches = 0;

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

    {
        const int n_new[n_slots] = {1, 5, 3, 7};
        const int row_off[n_slots] = {10, 0, 12, 16};
        const int64_t pos0[n_slots] = {12, 12, 12, 12};
        const int32_t anchors[n_slots] = {17, 42, 99, 203};
        run_round("r1_mixed_1_5_3_7", n_new, row_off, pos0, anchors, 4200u);
    }
    {
        const int n_new[n_slots] = {4, 0, 6, 2};
        const int row_off[n_slots] = {0, 0, 4, 10};
        const int64_t pos0[n_slots] = {13, 17, 15, 19};
        const int32_t anchors[n_slots] = {55, 81, 134, 22};
        run_round("r2_mixed_4_0_6_2", n_new, row_off, pos0, anchors, 4300u);
    }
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

    compare_call("sub_1_2", {1, 2}, {3, 1}, {15, 25}, 5500u);
    compare_call("sub_1_2_3_4_hit", {1, 2, 3, 4}, {1, 2, 3, 1}, {35, 45, 55, 65}, 5510u);
    compare_call("sub_2_4", {2, 4}, {2, 4}, {75, 85}, 5520u);
    compare_call("sub_1_3", {1, 3}, {1, 2}, {95, 105}, 5530u);
    compare_call("sub_3_4", {3, 4}, {0, 3}, {115, 125}, 5540u);
    compare_call("sub_1_2_3", {1, 2, 3}, {2, 1, 2}, {135, 145, 155}, 5550u);
    compare_call("sub_2_3_4", {2, 3, 4}, {1, 0, 2}, {165, 175, 185}, 5560u);
    compare_call("sub_1_2_4", {1, 2, 4}, {3, 2, 1}, {195, 205, 215}, 5570u);
    compare_call("sub_1_3_4", {1, 3, 4}, {1, 1, 1}, {225, 235, 245}, 5580u);
    compare_call("sub_1_2_again", {1, 2}, {2, 0}, {14, 24}, 5590u);
    compare_call("sub_1_2_3_4_again", {1, 2, 3, 4}, {1, 1, 1, 1}, {34, 44, 54, 64}, 5600u);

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

    if (use_device_embed) {
        if (!g_on.context_async(d_pref.as(), 2, slot_pos[0], err)) {
            std::printf("FAIL %s: context_async before rebind: %s\n", tag, err.c_str());
            ++bad;
        }
        if (!g_on.bind_embed_fn(
                [](const int32_t*, int, float*, void*) { throw std::runtime_error("injected embed fail"); }, err)) {
            std::printf("FAIL %s: bind_embed_fn: %s\n", tag, err.c_str());
            ++bad;
        }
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
        if (!g_on.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) ||
            !g_on.bind_head(d_head_q6.ptr, 14u, V, {}, err)) {
            std::printf("FAIL %s: rebind after error: %s\n", tag, err.c_str());
            ++bad;
        }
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
// 5. draft_batch() Step C Head Fusion Parity: head_indexed=true (curated draft_vocab)
//    AND head_indexed=false (full vocab) across Q8_0 and Q6_K LM heads
// ============================================================================

int test_dflash2_batch_head_indexed(const std::string& model_dir) {
    using p::DFlash2Drafter;
    int bad = 0;
    const int N = 512, V = 256, B = 8, nd = B - 1, TAP_N = 2 * N;

    auto h_embed = rand_f32(size_t(V) * N, 6001u, 0.4f);
    auto h_head_f32 = rand_f32(size_t(V) * N, 6002u, 0.35f);
    Buffer d_embed(h_embed);

    std::vector<int32_t> curated_vocab;
    curated_vocab.reserve(96);
    for (int i = 0; i < 96; ++i) curated_vocab.push_back((i * 5 + 3) % V);
    std::sort(curated_vocab.begin(), curated_vocab.end());
    curated_vocab.erase(std::unique(curated_vocab.begin(), curated_vocab.end()), curated_vocab.end());

    struct HeadCase {
        const char* name;
        ggml_type gtype;
        uint32_t ptype;
        bool use_dvocab;
    };
    const HeadCase cases[] = {
        {"q8_0_indexed",    GGML_TYPE_Q8_0,  8u, true},
        {"q8_0_full_vocab", GGML_TYPE_Q8_0,  8u, false},
        {"q6_k_indexed",    GGML_TYPE_Q6_K, 14u, true},
        {"q6_k_full_vocab", GGML_TYPE_Q6_K, 14u, false},
    };

    for (const auto& hc : cases) {
        const size_t w_bytes = strata::kernels::native_mmvq_weight_bytes(int(hc.ptype), N, V);
        std::vector<uint8_t> h_w(w_bytes);
        ggml_quantize_init(hc.gtype);
        std::vector<float> imat(size_t(N), 1.0f);
        ggml_quantize_chunk(hc.gtype, h_head_f32.data(), h_w.data(), 0, V, N, imat.data());
        Buffer d_w(w_bytes);
        d_w.put(h_w.data(), w_bytes);

        const std::vector<int32_t> dvocab = hc.use_dvocab ? curated_vocab : std::vector<int32_t>{};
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
                    if (hc.use_dvocab && !std::binary_search(curated_vocab.begin(), curated_vocab.end(), ton[idx])) {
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

// ============================================================================
// 6. STRATA_POLY_DF2_KV_FP16=1 vs =0 VRAM & Parity
// ============================================================================

int test_dflash2_kv_fp16_parity(const std::string& model_dir) {
    using p::DFlash2Drafter;
    int bad = 0;
    const int N = 512, V = 256, TAP_N = 2 * N;
    auto h_embed = rand_f32(size_t(V) * N, 7001u, 0.4f);
    auto h_head = rand_f32(size_t(V) * N, 7002u, 0.3f);
    Buffer d_embed(h_embed), d_head(h_head);

    auto setup = [&](DFlash2Drafter& d, const char* kv_fp16_val) -> bool {
        ScopedEnv e("STRATA_POLY_DF2_KV_FP16", kv_fp16_val);
        DFlash2Drafter::LoadOptions opts;
        opts.quant = DFlash2Drafter::WeightQuant::kBF16;
        std::string err;
        if (!d.load(model_dir, 0, err, opts)) {
            std::printf("FAIL kv_fp16=%s load: %s\n", kv_fp16_val, err.c_str());
            return false;
        }
        d.set_graphs_enabled(true);
        if (!d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) ||
            !d.bind_head(d_head.ptr, p::kTypeF32, V, {}, err) ||
            !d.prepare(nullptr, err)) {
            std::printf("FAIL kv_fp16=%s bind/prepare: %s\n", kv_fp16_val, err.c_str());
            return false;
        }
        return true;
    };

    DFlash2Drafter d_f16, d_f32;
    if (!setup(d_f16, "1") || !setup(d_f32, "0")) return 1;

    const uint64_t vram0_f16 = d_f16.vram_bytes();
    const uint64_t vram0_f32 = d_f32.vram_bytes();
    if (vram0_f16 >= vram0_f32) {
        std::printf("FAIL kv_fp16 vram(slot0): f16=%llu >= f32=%llu\n",
                    (unsigned long long) vram0_f16, (unsigned long long) vram0_f32);
        ++bad;
    }

    std::string err;
    const int pref_len = 24;
    auto h_pref = rand_f32(size_t(pref_len) * TAP_N, 7100u, 0.5f);
    Buffer d_pref(h_pref);
    if (!d_f16.context_slot(0, d_pref.as(), pref_len, 0, err) ||
        !d_f32.context_slot(0, d_pref.as(), pref_len, 0, err)) {
        std::printf("FAIL kv_fp16 context_slot: %s\n", err.c_str());
        return bad + 1;
    }
    for (int slot = 1; slot <= 3; ++slot) {
        if (!d_f16.copy_slot(0, slot, err) || !d_f32.copy_slot(0, slot, err)) {
            std::printf("FAIL kv_fp16 copy_slot(%d): %s\n", slot, err.c_str());
            return bad + 1;
        }
    }
    const uint64_t vram4_f16 = d_f16.vram_bytes();
    const uint64_t vram4_f32 = d_f32.vram_bytes();
    const uint64_t saved_bytes = vram4_f32 > vram4_f16 ? (vram4_f32 - vram4_f16) : 0;
    const uint64_t expect_saved = 4ULL * 2ULL * 2ULL * uint64_t(DFlash2Drafter::kRing) * 1ULL * 128ULL * 2ULL;
    if (saved_bytes != expect_saved) {
        std::printf("FAIL kv_fp16 vram(4 slots): saved=%llu expected=%llu (f16=%llu f32=%llu)\n",
                    (unsigned long long) saved_bytes, (unsigned long long) expect_saved,
                    (unsigned long long) vram4_f16, (unsigned long long) vram4_f32);
        ++bad;
    }

    const int nd = d_f16.block_size() - 1;
    int tok_mismatch = 0;
    float max_perr = 0.0f;
    {
        auto h_t = rand_f32(size_t(4) * TAP_N, 7200u, 0.5f);
        Buffer d_t(h_t);
        std::vector<int32_t> t16(size_t(nd), 0), t32(size_t(nd), 0);
        std::vector<float> p16(size_t(nd), 0.0f), p32(size_t(nd), 0.0f);
        if (!d_f16.draft(d_t.as(), 4, pref_len, 42, t16.data(), p16.data(), err) ||
            !d_f32.draft(d_t.as(), 4, pref_len, 42, t32.data(), p32.data(), err)) {
            std::printf("FAIL kv_fp16 solo draft: %s\n", err.c_str());
            return bad + 1;
        }
        for (int j = 0; j < nd; ++j) {
            const float pe = std::fabs(p16[size_t(j)] - p32[size_t(j)]);
            max_perr = std::max(max_perr, pe);
            if (t16[size_t(j)] != t32[size_t(j)] || pe > 1e-3f) {
                std::printf("  [solo j=%d] t16=%d p16=%.6f vs t32=%d p32=%.6f (diff=%.2e)\n",
                            j, t16[size_t(j)], p16[size_t(j)], t32[size_t(j)], p32[size_t(j)], pe);
            }
            if (t16[size_t(j)] != t32[size_t(j)]) ++tok_mismatch;
        }
    }
    {
        float* land16 = d_f16.batch_landing(err);
        float* land32 = d_f32.batch_landing(err);
        if (!land16 || !land32) {
            std::printf("FAIL kv_fp16 batch_landing: %s\n", err.c_str());
            return bad + 1;
        }
        int64_t pos[3] = {pref_len, pref_len, pref_len};
        const int rounds_nnew[2][3] = {{3, 1, 5}, {2, 4, 0}};
        const int32_t rounds_anc[2][3] = {{11, 29, 61}, {17, 31, 79}};
        for (int rd = 0; rd < 2; ++rd) {
            std::vector<float> h_land(size_t(32) * TAP_N, 0.0f);
            DFlash2Drafter::BatchSlotReq reqs[3]{};
            int off = 0;
            for (int i = 0; i < 3; ++i) {
                const int nn = rounds_nnew[rd][i];
                reqs[i] = {i + 1, off, nn, pos[i], rounds_anc[rd][i]};
                if (nn > 0) {
                    auto ht = rand_f32(size_t(nn) * TAP_N, 7300u + uint32_t(rd * 100 + i * 19), 0.5f);
                    std::memcpy(h_land.data() + size_t(off) * TAP_N, ht.data(), ht.size() * 4u);
                    off += nn;
                }
                pos[i] += nn;
            }
            ck(g::memcpy_sync(land16, h_land.data(), h_land.size() * 4u, g::kHostToDevice));
            ck(g::memcpy_sync(land32, h_land.data(), h_land.size() * 4u, g::kHostToDevice));
            std::vector<int32_t> t16(size_t(3 * nd), 0), t32(size_t(3 * nd), 0);
            std::vector<float> p16(size_t(3 * nd), 0.0f), p32(size_t(3 * nd), 0.0f);
            if (!d_f16.draft_batch(land16, reqs, 3, t16.data(), p16.data(), nd, err) ||
                !d_f32.draft_batch(land32, reqs, 3, t32.data(), p32.data(), nd, err)) {
                std::printf("FAIL kv_fp16 rd=%d draft_batch: %s\n", rd, err.c_str());
                return bad + 1;
            }
            for (size_t idx = 0; idx < t16.size(); ++idx) {
                const float pe = std::fabs(p16[idx] - p32[idx]);
                max_perr = std::max(max_perr, pe);
                if (!std::isfinite(p16[idx]) || pe > 1e-3f) {
                    if (bad < 8) {
                        std::printf("  [batch rd=%d idx=%zu] t16=%d p16=%.6f vs t32=%d p32=%.6f (diff=%.2e)\n",
                                    rd, idx, t16[idx], p16[idx], t32[idx], p32[idx], pe);
                    }
                    ++bad;
                }
                if (t16[idx] != t32[idx]) ++tok_mismatch;
            }
        }
    }
    if (tok_mismatch > 0) ++bad;
    std::printf("[%s] DFlash2 KV FP16 vs FP32 parity: tok_mismatch=%d max_perr=%.2e vram_saved=%llu B\n",
                bad == 0 ? "PASS" : "FAIL", tok_mismatch, max_perr, (unsigned long long) saved_bytes);
    return bad;
}

int test_dflash2_kv_ring_batch_f16_parity(const std::string& model_dir) {
    using p::DFlash2Drafter;
    int bad = 0;
    const int N = 512, V = 256, TAP_N = 2 * N;
    constexpr int kSlots = 8;  // exercises cap_reqs 4 -> 8 and 31/32 resource table when STRATA_METAL_STEP_R64=0

    ScopedEnv ec0("STRATA_METAL_DF2_BATCH_EARLY_COMMIT", "0");
    ScopedEnv ab0("STRATA_METAL_DF2_ATTN_BATCH", "0");
    auto h_embed = rand_f32(size_t(V) * N, 7501u, 0.4f);
    auto h_head = rand_f32(size_t(V) * N, 7502u, 0.3f);
    Buffer d_embed(h_embed), d_head(h_head);

    auto setup = [&](DFlash2Drafter& d, const char* kv_fp16_val) -> bool {
        ScopedEnv e("STRATA_POLY_DF2_KV_FP16", kv_fp16_val);
        DFlash2Drafter::LoadOptions opts;
        opts.quant = DFlash2Drafter::WeightQuant::kBF16;
        std::string err;
        if (!d.load(model_dir, 0, err, opts)) {
            std::printf("FAIL kv_ring_batch_f16(%s) load: %s\n", kv_fp16_val, err.c_str());
            return false;
        }
        d.set_graphs_enabled(true);
        return d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) &&
               d.bind_head(d_head.ptr, p::kTypeF32, V, {}, err) &&
               d.prepare(nullptr, err);
    };

    DFlash2Drafter d_f16, d_f32;
    DFlash2Drafter refs_f16[kSlots];
    if (!setup(d_f16, "1") || !setup(d_f32, "0")) return 1;
    for (int i = 0; i < kSlots; ++i) {
        if (!setup(refs_f16[i], "1")) return 1;
    }

    std::string err;
    float* land16 = d_f16.batch_landing(err);
    float* land32 = d_f32.batch_landing(err);
    if (!land16 || !land32) {
        std::printf("FAIL kv_ring_batch_f16 batch_landing: %s\n", err.c_str());
        return 1;
    }

    const int nd = d_f16.block_size() - 1;
    const int num_layers = d_f16.config().num_layers;
    int64_t pos[kSlots] = {};
    int tok_mm_f16 = 0;
    int tok_mm_f32 = 0;
    float max_perr_f16 = 0.0f;
    float max_perr_f32 = 0.0f;
    int disp_checks = 0;

    auto seed_all = [&](int64_t base_pos, int len, uint32_t seed) -> bool {
        for (int i = 0; i < kSlots; ++i) {
            d_f16.reset_slot(i);
            d_f32.reset_slot(i);
            refs_f16[i].reset();
            auto h_seed = rand_f32(size_t(len) * TAP_N, seed + uint32_t(i * 37), 0.5f);
            Buffer d_seed(h_seed);
            if (!d_f16.context_slot(i, d_seed.as(), len, base_pos, err) ||
                !d_f32.context_slot(i, d_seed.as(), len, base_pos, err) ||
                !refs_f16[i].context(d_seed.as(), len, base_pos, err)) {
                std::printf("FAIL kv_ring_batch_f16 seed slot=%d pos=%lld: %s\n",
                            i, (long long) base_pos, err.c_str());
                return false;
            }
            pos[i] = base_pos + len;
        }
        return true;
    };

    auto run_round = [&](const char* rname, const std::vector<int>& slots, const std::vector<int>& n_new,
                         uint32_t seed, bool check_dispatch_delta = false) {
        const int n_reqs = int(slots.size());
        std::vector<float> h_land(size_t(d_f16.batch_landing_rows()) * TAP_N, 0.0f);
        std::vector<std::vector<float>> slot_taps(static_cast<size_t>(n_reqs));
        DFlash2Drafter::BatchSlotReq reqs[kSlots]{};
        int off = 0;
        int n_ctx_slots = 0;
        for (int i = 0; i < n_reqs; ++i) {
            const int sl = slots[size_t(i)];
            const int nn = n_new[size_t(i)];
            const int32_t anc = 13 + int((seed + uint32_t(i * 29)) % 200u);
            reqs[i] = {sl, off, nn, pos[sl], anc};
            if (nn > 0) {
                ++n_ctx_slots;
                slot_taps[size_t(i)] = rand_f32(size_t(nn) * TAP_N, seed + uint32_t(i * 53), 0.5f);
                std::memcpy(h_land.data() + size_t(off) * TAP_N, slot_taps[size_t(i)].data(),
                            slot_taps[size_t(i)].size() * sizeof(float));
                off += nn;
            }
        }
        ck(g::memcpy_sync(land16, h_land.data(), h_land.size() * sizeof(float), g::kHostToDevice));
        ck(g::memcpy_sync(land32, h_land.data(), h_land.size() * sizeof(float), g::kHostToDevice));

        std::vector<int32_t> t16(size_t(n_reqs * nd), -1), t32(size_t(n_reqs * nd), -1);
        std::vector<float> p16(size_t(n_reqs * nd), -1.0f), p32(size_t(n_reqs * nd), -1.0f);
        const uint64_t d0_f16 = g::metal::stats().dispatches;
        const bool ok16 = d_f16.draft_batch(land16, reqs, n_reqs, t16.data(), p16.data(), nd, err);
        const uint64_t disp_f16 = g::metal::stats().dispatches - d0_f16;
        const uint64_t d0_f32 = g::metal::stats().dispatches;
        const bool ok32 = ok16 && d_f32.draft_batch(land32, reqs, n_reqs, t32.data(), p32.data(), nd, err);
        const uint64_t disp_f32 = g::metal::stats().dispatches - d0_f32;
        if (!ok16 || !ok32) {
            std::printf("FAIL kv_ring_batch_f16(%s) draft_batch: %s\n", rname, err.c_str());
            ++bad;
            return;
        }
        if (check_dispatch_delta) {
            const uint64_t expect_saved =
                (n_ctx_slots > 1) ? uint64_t(n_ctx_slots - 1) * uint64_t(num_layers) : 0u;
            const uint64_t got_saved = (disp_f32 >= disp_f16) ? (disp_f32 - disp_f16) : 0u;
            ++disp_checks;
            if (disp_f32 < disp_f16 || got_saved != expect_saved) {
                std::printf("FAIL kv_ring_batch_f16(%s) dispatch delta: disp_f16=%llu disp_f32=%llu "
                            "saved=%llu expected=%llu (n_ctx_slots=%d layers=%d)\n",
                            rname, (unsigned long long) disp_f16, (unsigned long long) disp_f32,
                            (unsigned long long) got_saved, (unsigned long long) expect_saved,
                            n_ctx_slots, num_layers);
                ++bad;
            }
        }

        for (int i = 0; i < n_reqs; ++i) {
            const int sl = slots[size_t(i)];
            const int nn = n_new[size_t(i)];
            std::vector<int32_t> rt(size_t(nd), -1);
            std::vector<float> rp(size_t(nd), -1.0f);
            bool ok_ref = false;
            if (nn > 0) {
                Buffer d_slot(slot_taps[size_t(i)]);
                ok_ref = refs_f16[sl].draft(d_slot.as(), nn, pos[sl], reqs[i].anchor, rt.data(), rp.data(), err);
            } else {
                ok_ref = refs_f16[sl].draft(nullptr, 0, pos[sl], reqs[i].anchor, rt.data(), rp.data(), err);
            }
            if (!ok_ref) {
                std::printf("FAIL kv_ring_batch_f16(%s) ref_f16[%d]: %s\n", rname, sl, err.c_str());
                ++bad;
                return;
            }
            pos[sl] += nn;

            for (int j = 0; j < nd; ++j) {
                const size_t idx = size_t(i * nd + j);
                const float pe_f16 = std::fabs(p16[idx] - rp[size_t(j)]);
                const float pe_f32 = std::fabs(p16[idx] - p32[idx]);
                max_perr_f16 = std::max(max_perr_f16, pe_f16);
                max_perr_f32 = std::max(max_perr_f32, pe_f32);
                if (t16[idx] != rt[size_t(j)]) {
                    ++tok_mm_f16;
                    if (tok_mm_f16 <= 6) {
                        std::printf("  MISMATCH kv_ring_batch_f16(%s vs scalar_f16) req=%d(slot=%d) j=%d "
                                    "got=%d(%.6f) ref=%d(%.6f)\n",
                                    rname, i, sl, j, t16[idx], p16[idx], rt[size_t(j)], rp[size_t(j)]);
                    }
                }
                if (t16[idx] != t32[idx]) {
                    ++tok_mm_f32;
                    if (tok_mm_f32 <= 6) {
                        std::printf("  MISMATCH kv_ring_batch_f16(%s vs fp32) req=%d(slot=%d) j=%d "
                                    "got=%d(%.6f) fp32=%d(%.6f)\n",
                                    rname, i, sl, j, t16[idx], p16[idx], t32[idx], p32[idx]);
                    }
                }
                if (!std::isfinite(p16[idx]) || !std::isfinite(p32[idx]) || pe_f16 > 1e-6f || pe_f32 > 2e-3f) ++bad;
            }
        }
    };

    if (!seed_all(/*base_pos=*/0, /*len=*/20, 7600u)) return 1;
    run_round("n1_ctx3",          {0},          {3},          7610u);
    run_round("n1_ctx0",          {0},          {0},          7620u);
    run_round("n2_mixed_0_2",     {1, 0},       {0, 2},       7630u);
    run_round("n2_mixed_4_0",     {1, 0},       {4, 0},       7640u);
    run_round("n3_mixed_3_0_2",   {2, 0, 1},    {3, 0, 2},    7650u);
    run_round("n3_mixed_0_1_0",   {2, 0, 1},    {0, 1, 0},    7660u);
    run_round("n4_mixed_4_0_2_1", {3, 1, 0, 2}, {4, 0, 2, 1}, 7670u);
    run_round("n4_warm_all4",     {3, 1, 0, 2}, {2, 3, 1, 4}, 7675u, /*check_dispatch_delta=*/true);
    run_round("n4_mixed_0_3_0_2", {3, 1, 0, 2}, {0, 3, 0, 2}, 7680u, /*check_dispatch_delta=*/true);
    run_round("n4_all_zero",      {3, 1, 0, 2}, {0, 0, 0, 0}, 7690u, /*check_dispatch_delta=*/true);

    // Grow cap_reqs 4 -> 8 (kMaxBatchReqs) on the same drafter instances to exercise BatchWork
    // h_ctx_req reallocation and all 8 kring/vring/tag slots (31/32 Metal resource table entries).
    const std::vector<int> slots8 = {7, 5, 3, 1, 6, 4, 2, 0};
    run_round("n8_grow_warm",     slots8, {2, 0, 3, 1, 2, 0, 4, 1}, 7692u);
    run_round("n8_warm_mixed6",   slots8, {1, 2, 0, 3, 1, 2, 0, 2}, 7695u, /*check_dispatch_delta=*/true);
    run_round("n8_all_zero",      slots8, {0, 0, 0, 0, 0, 0, 0, 0}, 7698u, /*check_dispatch_delta=*/true);

    // Ring wrap-around crossing kRing (2064) with n_reqs=1..4 & 8 and mixed n_new=0 / n_new>0.
    if (!seed_all(/*base_pos=*/2046, /*len=*/16, 7700u)) return 1;
    run_round("wrap_n1_cross",    {0},          {4},          7710u);
    run_round("wrap_n2_mixed",    {0, 1},       {0, 5},       7720u);
    run_round("wrap_n3_mixed",    {2, 0, 1},    {4, 2, 0},    7730u);
    run_round("wrap_n4_cross",    {3, 2, 1, 0}, {5, 0, 3, 2}, 7740u);
    run_round("wrap_n4_past",     {3, 2, 1, 0}, {0, 2, 0, 3}, 7750u, /*check_dispatch_delta=*/true);
    run_round("wrap_n4_zero",     {3, 2, 1, 0}, {0, 0, 0, 0}, 7760u, /*check_dispatch_delta=*/true);
    run_round("wrap_n8_cross",    {7, 6, 5, 4, 3, 2, 1, 0}, {4, 0, 3, 5, 2, 0, 1, 3}, 7770u);

    if (tok_mm_f16 > 0 || tok_mm_f32 > 0) ++bad;
    std::printf("[%s] DFlash2 batched FP16 KV-ring default (EARLY_COMMIT=0, n_reqs=1..4&8, mixed n_new=0, wrap, "
                "disp_checks=%d): mm_f16=%d (perr=%.2e) mm_f32=%d (perr=%.2e) bad=%d\n",
                bad == 0 ? "PASS" : "FAIL", disp_checks, tok_mm_f16, max_perr_f16, tok_mm_f32, max_perr_f32, bad);
    return bad;
}

// ============================================================================
// 7. Batched Block-Tiled FP16 Attention (df2_attn_part_batch_f16 + merge_batch)
// ============================================================================

int test_df2_attn_batch_f16_parity(g::Stream s) {
    namespace md = strata::poly::metal_detail;
    int bad = 0;
    constexpr int kHd = 128;
    constexpr int kRing = p::DFlash2Drafter::kRing;
    constexpr int kMaxAttnChunks = 33;
    constexpr int kWin = 2048;

    const int s_positions[] = {0, 1, 7, 63, 64, 65, 2047, 2048, 2063, 2064, 2065, 4096, 32768};
    constexpr int n_spos = int(std::size(s_positions));

    struct GeomCase {
        const char* name;
        int n_heads;
        int n_kv;
        int n_blk;
    };
    const GeomCase geoms[] = {
        {"gqa4_B8", 4, 1, 8},
        {"gqa8_qwen4_B8", 32, 4, 8},
        {"gqa4_B4", 4, 1, 4},
    };

    float worst_ao_err = 0.0f;
    float worst_xh_err = 0.0f;
    int worst_xq_diffs = 0;
    int total_checks = 0;

    {
        const void* dummy_ptrs[1] = {nullptr};
        if (md::df2_test_attn_batch_f16(nullptr, dummy_ptrs, dummy_ptrs, nullptr, nullptr,
                                        nullptr, 4, 1, 2, 0, nullptr,
                                        nullptr, nullptr, nullptr, nullptr, nullptr,
                                        0, kRing, kWin, 4, 1, 8, 1, s) ||
            md::df2_test_attn_batch_f16(nullptr, dummy_ptrs, dummy_ptrs, nullptr, nullptr,
                                        nullptr, 4, 1, 2, 0, nullptr,
                                        nullptr, nullptr, nullptr, nullptr, nullptr,
                                        9, kRing, kWin, 4, 1, 8, 1, s)) {
            std::printf("FAIL attn_batch bounds guard: expected false for n_reqs=0 and n_reqs=9\n");
            ++bad;
        }
    }

    for (const auto& gm : geoms) {
        const int NH = gm.n_heads;
        const int NKV = gm.n_kv;
        const int B = gm.n_blk;
        const int HQ = NH * kHd;
        const int KV = NKV * kHd;
        const int n_tiles = NKV * ((NH / NKV) / 4);
        const size_t part_per_req = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;
        const size_t ring_elems = size_t(NKV) * size_t(kRing) * size_t(kHd);

        std::unique_ptr<Buffer> d_kring[8], d_vring[8], d_tag[8];
        for (int r = 0; r < 8; ++r) {
            auto kf = rand_f32(ring_elems, 12000u + uint32_t(r * 13 + NH), 0.7f);
            auto vf = rand_f32(ring_elems, 12100u + uint32_t(r * 17 + NH), 0.7f);
            std::vector<uint16_t> kh(ring_elems), vh(ring_elems);
            for (size_t i = 0; i < ring_elems; ++i) {
                kh[i] = ggml_fp32_to_fp16(kf[i]);
                vh[i] = ggml_fp32_to_fp16(vf[i]);
            }
            d_kring[r] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_vring[r] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_kring[r]->put(kh.data(), kh.size() * sizeof(uint16_t));
            d_vring[r]->put(vh.data(), vh.size() * sizeof(uint16_t));
            d_tag[r] = std::make_unique<Buffer>(size_t(kRing) * sizeof(int64_t));
        }

        auto run_sweep = [&](int win_val, int causal, int n_reqs, const int* s_list, int s_cnt, int base_sp) {
            int s_vals[8]{};
            int ep_vals[8]{};
            for (int r = 0; r < n_reqs; ++r) {
                s_vals[r] = s_list[(base_sp + r) % s_cnt];
                ep_vals[r] = 3 + r;
                std::vector<int64_t> htag(size_t(kRing), -1);
                const int s_pos = s_vals[r];
                const int lo = (win_val > 0 && s_pos - (win_val - 1) > 0) ? (s_pos - (win_val - 1)) : 0;
                const int fill_lo = (win_val > 0) ? std::max(0, s_pos - 2056) : 0;
                for (int p = fill_lo; p < s_pos; ++p) {
                    htag[size_t(p % kRing)] = (int64_t(ep_vals[r]) << 32) | int64_t(p);
                }
                if (s_pos - lo >= 5) {
                    const int h0 = lo + 2;
                    htag[size_t(h0 % kRing)] = (int64_t(ep_vals[r] - 1) << 32) | int64_t(h0);
                }
                if (s_pos - lo >= 70) {
                    const int h1 = lo + 64;
                    htag[size_t(h1 % kRing)] = (int64_t(ep_vals[r]) << 32) | int64_t(std::max(0, h1 - kRing));
                }
                if (s_pos - lo >= 12) {
                    const int h2 = s_pos - 4;
                    htag[size_t(h2 % kRing)] = -1;
                }
                d_tag[r]->put(htag.data(), htag.size() * sizeof(int64_t));
            }

            const uint32_t seed = 13000u + uint32_t(base_sp * 97 + n_reqs * 13 + causal * 7 + win_val + NH);
            auto h_q = rand_f32(size_t(n_reqs * B) * size_t(HQ), seed + 1u, 0.8f);
            auto h_kblk = rand_f32(size_t(n_reqs * B) * size_t(KV), seed + 2u, 0.8f);
            auto h_vblk = rand_f32(size_t(n_reqs * B) * size_t(KV), seed + 3u, 0.8f);
            Buffer d_q(h_q), d_kblk(h_kblk), d_vblk(h_vblk);

            std::vector<int32_t> h_meta(size_t(n_reqs) * 4u, 0);
            for (int r = 0; r < n_reqs; ++r) {
                h_meta[size_t(r * 4 + 1)] = s_vals[r];
                h_meta[size_t(r * 4 + 2)] = ep_vals[r];
            }
            Buffer d_meta(h_meta.size() * sizeof(int32_t));
            d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));

            Buffer d_part_batch(size_t(n_reqs) * part_per_req * sizeof(float));
            Buffer d_ao_batch(size_t(n_reqs * B) * size_t(HQ) * sizeof(float));
            Buffer d_xq_batch(size_t(n_reqs * B) * size_t(HQ));
            Buffer d_xd_batch(size_t(n_reqs * B) * size_t(HQ >> 5) * sizeof(float));
            Buffer d_xh_batch(size_t(n_reqs * B) * size_t(HQ) * sizeof(uint16_t));

            Buffer d_part_leg(part_per_req * sizeof(float));
            Buffer d_ao_leg(size_t(n_reqs * B) * size_t(HQ) * sizeof(float));
            Buffer d_xq_leg(size_t(n_reqs * B) * size_t(HQ));
            Buffer d_xd_leg(size_t(n_reqs * B) * size_t(HQ >> 5) * sizeof(float));
            Buffer d_xh_leg(size_t(n_reqs * B) * size_t(HQ) * sizeof(uint16_t));

            const void* krings[8]{};
            const void* vrings[8]{};
            const int64_t* tags[8]{};
            for (int r = 0; r < n_reqs; ++r) {
                krings[r] = d_kring[r]->ptr;
                vrings[r] = d_vring[r]->ptr;
                tags[r] = static_cast<const int64_t*>(d_tag[r]->ptr);
            }

            if (!md::df2_test_attn_batch_f16(
                    d_q.as(), krings, vrings, d_kblk.as(), d_vblk.as(),
                    static_cast<const int32_t*>(d_meta.ptr), 4, 1, 2, h_meta.size() * sizeof(int32_t), tags,
                    d_part_batch.as(), d_ao_batch.as(), d_xq_batch.ptr, d_xd_batch.as(), d_xh_batch.ptr,
                    n_reqs, kRing, win_val, NH, NKV, B, causal, s)) {
                std::printf("  FAIL attn_batch %s win=%d causal=%d n_reqs=%d returned false\n",
                            gm.name, win_val, causal, n_reqs);
                ++bad;
                return;
            }

            for (int r = 0; r < n_reqs; ++r) {
                md::df2_test_attn_legacy_f16(
                    d_q.as() + size_t(r * B) * size_t(HQ),
                    krings[r], vrings[r],
                    d_kblk.as() + size_t(r * B) * size_t(KV),
                    d_vblk.as() + size_t(r * B) * size_t(KV),
                    static_cast<const int32_t*>(d_meta.ptr) + r * 4 + 1,
                    tags[r],
                    static_cast<const int32_t*>(d_meta.ptr) + r * 4 + 2,
                    d_part_leg.as(),
                    d_ao_leg.as() + size_t(r * B) * size_t(HQ),
                    static_cast<uint8_t*>(d_xq_leg.ptr) + size_t(r * B) * size_t(HQ),
                    d_xd_leg.as() + size_t(r * B) * size_t(HQ >> 5),
                    static_cast<uint16_t*>(d_xh_leg.ptr) + size_t(r * B) * size_t(HQ),
                    kRing, win_val, NH, NKV, B, causal, s);
            }
            ck(g::stream_synchronize(s));

            auto got_ao = d_ao_batch.read<float>(size_t(n_reqs * B) * size_t(HQ));
            auto ref_ao = d_ao_leg.read<float>(size_t(n_reqs * B) * size_t(HQ));
            auto got_xh = d_xh_batch.read<uint16_t>(size_t(n_reqs * B) * size_t(HQ));
            auto ref_xh = d_xh_leg.read<uint16_t>(size_t(n_reqs * B) * size_t(HQ));
            auto got_xq = d_xq_batch.read<int8_t>(size_t(n_reqs * B) * size_t(HQ));
            auto ref_xq = d_xq_leg.read<int8_t>(size_t(n_reqs * B) * size_t(HQ));
            auto got_xd = d_xd_batch.read<float>(size_t(n_reqs * B) * size_t(HQ >> 5));
            auto ref_xd = d_xd_leg.read<float>(size_t(n_reqs * B) * size_t(HQ >> 5));

            float case_ao_err = 0.0f;
            float case_xh_err = 0.0f;
            int case_xq_diffs = 0;
            for (size_t i = 0; i < ref_ao.size(); ++i) {
                const float e = std::fabs(got_ao[i] - ref_ao[i]);
                case_ao_err = std::max(case_ao_err, e);
                if (!std::isfinite(got_ao[i]) || e > 1e-3f) ++bad;
                const float eh = std::fabs(ggml_fp16_to_fp32(got_xh[i]) - ggml_fp16_to_fp32(ggml_fp32_to_fp16(ref_ao[i])));
                case_xh_err = std::max(case_xh_err, eh);
                if (eh > 2e-3f) ++bad;
                if (std::abs(int(got_xq[i]) - int(ref_xq[i])) > 1) ++case_xq_diffs;
            }
            for (size_t i = 0; i < ref_xd.size(); ++i) {
                if (!std::isfinite(got_xd[i]) || std::fabs(got_xd[i] - ref_xd[i]) > 1e-3f) ++bad;
            }
            if (case_xq_diffs > 0) bad += case_xq_diffs;
            worst_ao_err = std::max(worst_ao_err, case_ao_err);
            worst_xh_err = std::max(worst_xh_err, case_xh_err);
            worst_xq_diffs = std::max(worst_xq_diffs, case_xq_diffs);
            ++total_checks;
            if (case_ao_err > 1e-3f || case_xq_diffs > 0) {
                std::printf("  FAIL attn_batch %s win=%d causal=%d n_reqs=%d s0=%d: ao=%.2e xh=%.2e xq_diffs=%d\n",
                            gm.name, win_val, causal, n_reqs, s_vals[0], case_ao_err, case_xh_err, case_xq_diffs);
            }
        };

        const int req_counts[] = {1, 2, 4, 8};
        for (int causal : {0, 1}) {
            for (int n_reqs : req_counts) {
                const int stride_sp = (n_reqs == 1) ? 1 : n_reqs;
                for (int base_sp = 0; base_sp < n_spos; base_sp += stride_sp) {
                    run_sweep(kWin, causal, n_reqs, s_positions, n_spos, base_sp);
                }
            }
            const int no_win_spos[] = {0, 7, 64, 129, 2056};
            run_sweep(0, causal, 4, no_win_spos, int(std::size(no_win_spos)), 0);
            run_sweep(0, causal, 8, no_win_spos, int(std::size(no_win_spos)), 1);
        }
    }

    std::printf("[%s] df2_attn_part_batch_f16 + merge_batch parity (%d sweeps, n_reqs=1/2/4/8, win=2048 & 0, "
                "13 s_pos up to 32768, ring wrap + window eviction + tag holes + causal 0/1): ao=%.2e xh=%.2e xq_diffs=%d bad=%d\n",
                bad == 0 ? "PASS" : "FAIL", total_checks, worst_ao_err, worst_xh_err, worst_xq_diffs, bad);
    return bad;
}

// ============================================================================
// 8. context_slot_async + flush_async Parity
// ============================================================================

int test_dflash2_context_slot_async_parity(const std::string& model_dir) {
    using p::DFlash2Drafter;
    int bad = 0;
    const int N = 512, V = 256, B = 8, nd = B - 1;
    const int TAP_N = 2 * N;

    auto h_embed = rand_f32(size_t(V) * N, 16101u, 0.35f);
    auto h_head = rand_f32(size_t(V) * N, 16102u, 0.35f);
    Buffer d_embed(h_embed), d_head(h_head);

    auto run_one_quant = [&](DFlash2Drafter::WeightQuant wq, const char* tag) -> int {
        int qbad = 0;
        std::string err;
        DFlash2Drafter d_sync, d_async;
        DFlash2Drafter::LoadOptions opts;
        opts.quant = wq;
        if (!d_sync.load(model_dir, 0, err, opts) || !d_async.load(model_dir, 0, err, opts) ||
            !d_sync.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) ||
            !d_async.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) ||
            !d_sync.bind_head(d_head.ptr, p::kTypeF32, V, {}, err) ||
            !d_async.bind_head(d_head.ptr, p::kTypeF32, V, {}, err)) {
            std::printf("FAIL context_slot_async(%s) setup: %s\n", tag, err.c_str());
            return 1;
        }
        d_sync.set_graphs_enabled(true);
        d_async.set_graphs_enabled(true);

        auto h_stale = rand_f32(size_t(16) * TAP_N, 16200u, 1.5f);
        Buffer d_stale(h_stale);
        for (int s = 0; s < 4; ++s) {
            if (!d_sync.context_slot(s, d_stale.as(), 16, 0, err) ||
                !d_async.context_slot(s, d_stale.as(), 16, 0, err)) {
                std::printf("FAIL context_slot_async(%s) seed s=%d: %s\n", tag, s, err.c_str());
                return 1;
            }
        }
        const int resets[4] = {1, 2, 3, 0};
        for (int s = 0; s < 4; ++s) {
            for (int r = 0; r < resets[s]; ++r) {
                d_sync.reset_slot(s);
                d_async.reset_slot(s);
            }
        }

        float* l_sync = d_sync.batch_landing(err);
        float* l_async = d_async.batch_landing(err);
        if (!l_sync || !l_async) {
            std::printf("FAIL context_slot_async(%s) batch_landing: %s\n", tag, err.c_str());
            return 1;
        }

        int tok_mm = 0;
        float max_perr = 0.0f;

        {
            const int lens[4] = {1, 8, 32, 64};
            const int64_t pos0[4] = {0, 0, 0, 16};
            size_t total_rows = 0;
            size_t row_off[4] = {};
            for (int s = 0; s < 4; ++s) {
                row_off[s] = total_rows;
                total_rows += size_t(lens[s]);
            }
            auto h_wave = rand_f32(total_rows * TAP_N, 16300u, 0.5f);
            Buffer d_wave(h_wave);

            for (int s = 0; s < 4; ++s) {
                const float* src = d_wave.as() + row_off[s] * size_t(TAP_N);
                if (!d_sync.context_slot(s, src, lens[s], pos0[s], err)) {
                    std::printf("FAIL context_slot_async(%s) w1 sync s=%d: %s\n", tag, s, err.c_str());
                    return 1;
                }
            }
            for (int s = 0; s < 4; ++s) {
                const float* src = d_wave.as() + row_off[s] * size_t(TAP_N);
                if (!d_async.context_slot_async(s, src, lens[s], pos0[s], err)) {
                    std::printf("FAIL context_slot_async(%s) w1 async s=%d: %s\n", tag, s, err.c_str());
                    return 1;
                }
            }
            d_async.flush_async();

            auto h_step = rand_f32(size_t(4) * TAP_N, 16350u, 0.5f);
            ck(g::memcpy_sync(l_sync, h_step.data(), h_step.size() * sizeof(float), g::kHostToDevice));
            ck(g::memcpy_sync(l_async, h_step.data(), h_step.size() * sizeof(float), g::kHostToDevice));
            DFlash2Drafter::BatchSlotReq reqs[4]{};
            for (int s = 0; s < 4; ++s) {
                reqs[s] = {s, s, 1, pos0[s] + lens[s], 13 + s * 37};
            }
            std::vector<int32_t> t_sync(static_cast<size_t>(4 * nd), 0), t_async(static_cast<size_t>(4 * nd), 0);
            std::vector<float> p_sync(static_cast<size_t>(4 * nd), 0.0f), p_async(static_cast<size_t>(4 * nd), 0.0f);
            if (!d_sync.draft_batch(l_sync, reqs, 4, t_sync.data(), p_sync.data(), nd, err) ||
                !d_async.draft_batch(l_async, reqs, 4, t_async.data(), p_async.data(), nd, err)) {
                std::printf("FAIL context_slot_async(%s) w1 draft_batch: %s\n", tag, err.c_str());
                return 1;
            }
            for (size_t k = 0; k < t_sync.size(); ++k) {
                const float pe = std::fabs(p_async[k] - p_sync[k]);
                max_perr = std::max(max_perr, pe);
                if (t_async[k] != t_sync[k] || !std::isfinite(p_async[k]) || pe != 0.0f) {
                    if (t_async[k] != t_sync[k]) ++tok_mm;
                    ++qbad;
                }
            }
        }

        {
            if (!d_sync.copy_slot(0, 2, err) || !d_async.copy_slot(0, 2, err)) {
                std::printf("FAIL context_slot_async(%s) w2 copy_slot: %s\n", tag, err.c_str());
                return 1;
            }
            d_sync.reset_slot(1);
            d_async.reset_slot(1);
            const int lens[4] = {4, 16, 64, 128};
            const int64_t pos0[4] = {2, 0, 2, 81};
            size_t total_rows = 0;
            size_t row_off[4] = {};
            for (int s = 0; s < 4; ++s) {
                row_off[s] = total_rows;
                total_rows += size_t(lens[s]);
            }
            auto h_wave = rand_f32(total_rows * TAP_N, 16400u, 0.5f);
            Buffer d_wave(h_wave);

            for (int s = 0; s < 4; ++s) {
                const float* src = d_wave.as() + row_off[s] * size_t(TAP_N);
                if (!d_sync.context_slot(s, src, lens[s], pos0[s], err)) {
                    std::printf("FAIL context_slot_async(%s) w2 sync s=%d: %s\n", tag, s, err.c_str());
                    return 1;
                }
            }
            for (int s = 0; s < 4; ++s) {
                const float* src = d_wave.as() + row_off[s] * size_t(TAP_N);
                if (!d_async.context_slot_async(s, src, lens[s], pos0[s], err)) {
                    std::printf("FAIL context_slot_async(%s) w2 async s=%d: %s\n", tag, s, err.c_str());
                    return 1;
                }
            }
            d_async.flush_async();

            const int nnew[4] = {2, 0, 3, 1};
            auto h_step = rand_f32(size_t(6) * TAP_N, 16450u, 0.5f);
            ck(g::memcpy_sync(l_sync, h_step.data(), h_step.size() * sizeof(float), g::kHostToDevice));
            ck(g::memcpy_sync(l_async, h_step.data(), h_step.size() * sizeof(float), g::kHostToDevice));
            DFlash2Drafter::BatchSlotReq reqs[4]{};
            int off = 0;
            for (int s = 0; s < 4; ++s) {
                reqs[s] = {s, off, nnew[s], pos0[s] + lens[s], 29 + s * 41};
                off += nnew[s];
            }
            std::vector<int32_t> t_sync(static_cast<size_t>(4 * nd), 0), t_async(static_cast<size_t>(4 * nd), 0);
            std::vector<float> p_sync(static_cast<size_t>(4 * nd), 0.0f), p_async(static_cast<size_t>(4 * nd), 0.0f);
            if (!d_sync.draft_batch(l_sync, reqs, 4, t_sync.data(), p_sync.data(), nd, err) ||
                !d_async.draft_batch(l_async, reqs, 4, t_async.data(), p_async.data(), nd, err)) {
                std::printf("FAIL context_slot_async(%s) w2 draft_batch: %s\n", tag, err.c_str());
                return 1;
            }
            for (size_t k = 0; k < t_sync.size(); ++k) {
                const float pe = std::fabs(p_async[k] - p_sync[k]);
                max_perr = std::max(max_perr, pe);
                if (t_async[k] != t_sync[k] || !std::isfinite(p_async[k]) || pe != 0.0f) {
                    if (t_async[k] != t_sync[k]) ++tok_mm;
                    ++qbad;
                }
            }
        }

        std::printf("[%s] DFlash2 context_slot_async + d_slot_epochs parity (%s, 4 slots, epochs 0..3, n=1..128): "
                    "tok_mm=%d max_perr=%.2e bad=%d\n",
                    qbad == 0 ? "PASS" : "FAIL", tag, tok_mm, max_perr, qbad);
        return qbad;
    };

    bad += run_one_quant(DFlash2Drafter::WeightQuant::kQ8_0, "q8_0");
    bad += run_one_quant(DFlash2Drafter::WeightQuant::kQ4_0, "q4_0");
    return bad;
}

// ============================================================================
// 9. Zero-Thrash Dynamic max_drafts_override (nd=3,4,7)
// ============================================================================

int test_dflash2_dynamic_nd_override_no_thrash(const std::string& model_dir) {
    using p::DFlash2Drafter;
    struct TrimGuard {
        TrimGuard() { p::metal_df2_causal_trim_blk_set_override(0); }
        ~TrimGuard() { p::metal_df2_causal_trim_blk_set_override(-1); }
    } trim_guard;
    int bad = 0;
    const int N = 512, V = 256, B = 8, max_d = B - 1, TAP_N = 2 * N;
    constexpr int n_slots = 4;

    auto h_embed = rand_f32(size_t(V) * N, 17101u, 0.4f);
    auto h_head = rand_f32(size_t(V) * N, 17102u, 0.3f);
    Buffer d_embed(h_embed), d_head(h_head);

    auto run_quant = [&](DFlash2Drafter::WeightQuant wq, bool use_opt, const char* qtag) -> int {
        const bool prev_opt = g::metal::optimize();
        g::metal::set_optimize(use_opt);
        struct OptRestore {
            bool prev;
            ~OptRestore() { g::metal::set_optimize(prev); }
        } opt_restore{prev_opt};

        int qbad = 0;
        auto bind_one = [&](DFlash2Drafter& d) -> bool {
            DFlash2Drafter::LoadOptions opts;
            opts.quant = wq;
            std::string err;
            if (!d.load(model_dir, 0, err, opts)) return false;
            d.set_graphs_enabled(true);
            return d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) &&
                   d.bind_head(d_head.ptr, p::kTypeF32, V, {}, err);
        };

        DFlash2Drafter batched, ref_batched;
        DFlash2Drafter refs[n_slots];
        if (!bind_one(batched) || !bind_one(ref_batched)) return 1;
        for (int i = 0; i < n_slots; ++i) {
            if (!bind_one(refs[i])) return 1;
        }

        std::string err;
        const int pref_len = 16;
        auto h_pref = rand_f32(size_t(pref_len) * TAP_N, 17110u, 0.5f);
        Buffer d_pref(h_pref);
        if (!batched.context_slot(0, d_pref.as(), pref_len, 0, err) ||
            !ref_batched.context_slot(0, d_pref.as(), pref_len, 0, err)) {
            return 1;
        }
        for (int i = 0; i < n_slots; ++i) {
            if (!refs[i].context(d_pref.as(), pref_len, 0, err)) return 1;
            if (i > 0 && (!batched.copy_slot(0, i, err) || !ref_batched.copy_slot(0, i, err))) return 1;
        }

        float* landing = batched.batch_landing(err);
        float* ref_landing = ref_batched.batch_landing(err);
        if (!landing || !ref_landing) return 1;

        const int nd_seq[6] = {3, 4, 7, 3, 4, 7};
        int64_t pos[n_slots] = {pref_len, pref_len, pref_len, pref_len};
        int tok_mm = 0;
        float max_perr = 0.0f;
        double cap_after_first_cycle = 0.0;

        for (int rd = 0; rd < 6; ++rd) {
            const int nd_ov = nd_seq[rd];
            const int n_new[n_slots] = {1 + (rd % 2), 2, 1, 2 - (rd % 2)};
            std::vector<float> h_land(size_t(32) * TAP_N, 0.0f);
            std::vector<float> slot_taps[n_slots];
            DFlash2Drafter::BatchSlotReq reqs[n_slots]{};
            int off = 0;
            for (int i = 0; i < n_slots; ++i) {
                slot_taps[i] = rand_f32(size_t(n_new[i]) * TAP_N, 17200u + uint32_t(rd * 31 + i * 7), 0.5f);
                std::memcpy(h_land.data() + size_t(off) * TAP_N, slot_taps[i].data(), slot_taps[i].size() * 4u);
                reqs[i] = {i, off, n_new[i], pos[i], 19 + rd * 13 + i * 29};
                off += n_new[i];
            }
            ck(g::memcpy_sync(landing, h_land.data(), h_land.size() * 4u, g::kHostToDevice));
            ck(g::memcpy_sync(ref_landing, h_land.data(), h_land.size() * 4u, g::kHostToDevice));

            std::vector<int32_t> b_toks(size_t(n_slots * max_d), -1), rb_toks(size_t(n_slots * max_d), -1);
            std::vector<float> b_probs(size_t(n_slots * max_d), -1.0f), rb_probs(size_t(n_slots * max_d), -1.0f);
            const double cap_before = batched.ms_capture;
            if (!batched.draft_batch(landing, reqs, n_slots, b_toks.data(), b_probs.data(), max_d, err, nd_ov) ||
                !ref_batched.draft_batch(ref_landing, reqs, n_slots, rb_toks.data(), rb_probs.data(), max_d, err)) {
                std::printf("FAIL dynamic_nd(%s) rd=%d nd=%d: %s\n", qtag, rd, nd_ov, err.c_str());
                return qbad + 1;
            }
            if (rd < 3) {
                if (batched.ms_capture <= cap_before) {
                    std::printf("FAIL dynamic_nd(%s) rd=%d nd=%d: expected initial capture\n", qtag, rd, nd_ov);
                    ++qbad;
                }
                if (rd == 2) cap_after_first_cycle = batched.ms_capture;
            } else if (batched.ms_capture != cap_after_first_cycle) {
                std::printf("FAIL dynamic_nd(%s) rd=%d nd=%d: unexpected recapture (%.3f -> %.3f)\n",
                            qtag, rd, nd_ov, cap_after_first_cycle, batched.ms_capture);
                ++qbad;
            }

            const bool check_solo_refs = !(wq == DFlash2Drafter::WeightQuant::kQ8_0 && use_opt);
            for (int i = 0; i < n_slots; ++i) {
                for (int j = 0; j < nd_ov; ++j) {
                    const int32_t gt = b_toks[size_t(i * max_d + j)];
                    const float gp = b_probs[size_t(i * max_d + j)];
                    const float pe_b = std::fabs(gp - rb_probs[size_t(i * max_d + j)]);
                    max_perr = std::max(max_perr, pe_b);
                    if (gt != rb_toks[size_t(i * max_d + j)]) { ++tok_mm; ++qbad; }
                    if (!std::isfinite(gp) || pe_b > 1e-4f) ++qbad;
                }
                if (check_solo_refs) {
                    Buffer d_st(slot_taps[i]);
                    int32_t r_toks[max_d]{};
                    float r_probs[max_d]{};
                    if (!refs[i].draft(d_st.as(), n_new[i], pos[i], reqs[i].anchor, r_toks, r_probs, err)) {
                        std::printf("FAIL dynamic_nd(%s) rd=%d ref[%d]: %s\n", qtag, rd, i, err.c_str());
                        return qbad + 1;
                    }
                    for (int j = 0; j < nd_ov; ++j) {
                        const int32_t gt = b_toks[size_t(i * max_d + j)];
                        const float gp = b_probs[size_t(i * max_d + j)];
                        const float pe = std::fabs(gp - r_probs[j]);
                        max_perr = std::max(max_perr, pe);
                        if (gt != r_toks[j]) { ++tok_mm; ++qbad; }
                        if (!std::isfinite(gp) || pe > 1e-4f) ++qbad;
                    }
                }
                pos[i] += n_new[i];
            }
        }

        std::printf("[%s] dynamic max_drafts_override (%s, nd=3,4,7 x2 cycles, 0 recaptures): "
                    "tok_mm=%d max_perr=%.2e bad=%d\n",
                    qbad == 0 ? "PASS" : "FAIL", qtag, tok_mm, max_perr, qbad);
        return qbad;
    };

    bad += run_quant(DFlash2Drafter::WeightQuant::kQ8_0, /*use_opt=*/true, "q8_0_opt1");
    bad += run_quant(DFlash2Drafter::WeightQuant::kBF16, /*use_opt=*/true, "bf16_opt1_vs_solo");
    bad += run_quant(DFlash2Drafter::WeightQuant::kQ8_0, /*use_opt=*/false, "q8_0_opt0_vs_solo");
    return bad;
}

// ============================================================================
// 10. BatchDraftCapTracker State Machine Unit Tests
// ============================================================================

int test_batch_draft_cap_tracker_state_machine() {
    using p::BatchDraftCapTracker;
    using p::LaneDraftInput;
    using p::MultiLaneDepthCalibrator;
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL BatchDraftCapTracker: %s\n", msg);
            ++bad;
        }
    };

    BatchDraftCapTracker tr;
    MultiLaneDepthCalibrator cal;
    const float mid_probs[7] = {0.75f, 0.65f, 0.55f, 0.45f, 0.35f, 0.25f, 0.15f};
    const float high_probs[7] = {0.98f, 0.96f, 0.94f, 0.92f, 0.90f, 0.88f, 0.86f};
    LaneDraftInput lanes[4]{};
    for (int i = 0; i < 4; ++i) {
        lanes[i] = {mid_probs, 7, 100, 1000, 8, false};
    }

    expect(tr.next_cap(4, 4, 7, /*fitted=*/false, false, false) == 7, "unfitted must return max_d");
    const int w_4x4[4] = {4, 4, 4, 4};
    tr.observe_plan(lanes, 4, w_4x4, 16, 7, 7, /*fitted=*/false, false, false, cal);
    expect(tr.settled_steps() == 0 && tr.active_cap() == 0, "unfitted observe must not settle");

    expect(tr.next_cap(4, 4, 7, true, false, false) == 7, "step 1 before settle -> 7");
    tr.observe_plan(lanes, 4, w_4x4, 16, 7, 7, true, false, false, cal);
    expect(tr.settled_steps() == 1 && tr.next_cap(4, 4, 7, true, false, false) == 7, "1 settled step -> still 7");
    tr.observe_plan(lanes, 4, w_4x4, 16, 7, 7, true, false, false, cal);
    expect(tr.settled_steps() == 2 && tr.active_cap() == 3, "2 settled steps -> active_cap=3");
    expect(tr.next_cap(4, 4, 7, true, false, false) == 3, "settled nd=3 -> returns 3");

    expect(tr.next_cap(4, 4, 7, true, false, /*alt_probe=*/true) == 7, "alt_probe_active -> 7");
    expect(tr.next_cap(4, 1, 7, true, false, false) == 7, "n_elig<=1 -> 7");

    for (int step = 0; step < BatchDraftCapTracker::kReprobeInterval; ++step) {
        const int c = tr.next_cap(4, 4, 7, true, false, false);
        expect(c == 3, "capped step before reprobe interval must return 3");
        tr.observe_plan(lanes, 4, w_4x4, 16, c, 7, true, false, false, cal);
    }
    expect(tr.capped_steps_since_probe() == BatchDraftCapTracker::kReprobeInterval, "counter at reprobe interval=32");
    expect(tr.next_cap(4, 4, 7, true, false, false) == 7, "reprobe step at interval=32 must return 7");
    expect(tr.next_cap(4, 4, 7, true, false, false) == 7, "retry_step const next_cap must stay 7 at interval=32");
    expect(tr.capped_steps_since_probe() == BatchDraftCapTracker::kReprobeInterval,
           "next_cap must not consume reprobe counter before observe_plan");
    const int w_waterfill[4] = {5, 5, 3, 3};
    tr.observe_plan(lanes, 4, w_waterfill, 16, 7, 7, true, false, false, cal);
    expect(tr.capped_steps_since_probe() == 0, "uncapped observe_plan consumes reprobe counter");
    expect(tr.next_cap(4, 4, 7, true, false, false) == 4, "waterfill max_drafts=4 -> cap=4 (D=16)");

    LaneDraftInput asym_maj[4] = {
        {high_probs, 4, 100, 1000, 8, false},
        {high_probs, 4, 100, 1000, 8, false},
        {high_probs, 4, 100, 1000, 8, false},
        {mid_probs,  4, 100, 1000, 8, false},
    };
    const int w_asym_maj[4] = {5, 5, 5, 2};
    tr.observe_plan(asym_maj, 4, w_asym_maj, 17, 4, 7, true, false, false, cal);
    expect(tr.force_next_probe(), "3/4 saturated high-prob lanes must arm escape probe despite 1 hard lane");
    expect(tr.next_cap(4, 4, 7, true, false, false) == 7, "escape probe must return 7 (call 1)");
    expect(tr.next_cap(4, 4, 7, true, false, false) == 7, "escape probe must stay 7 on KvFull retry (call 2)");
    expect(tr.force_next_probe(), "const next_cap must not clear force_next_probe before observe_plan");
    tr.observe_plan(lanes, 4, w_4x4, 16, 7, 7, true, false, false, cal);
    expect(!tr.force_next_probe(), "uncapped observe_plan must consume force_next_probe");
    expect(tr.next_cap(4, 4, 7, true, false, false) == 3, "re-settled to 3 after escape probe saw 4x4");

    LaneDraftInput asym_spare[4] = {
        {high_probs, 3, 100, 1000, 8, false},
        {mid_probs,  3, 100, 1000, 8, false},
        {mid_probs,  3, 100, 1000, 8, false},
        {mid_probs,  3, 100, 1000, 8, false},
    };
    const int w_asym_spare[4] = {4, 2, 2, 2};
    tr.observe_plan(asym_spare, 4, w_asym_spare, 10, 3, 7, true, false, false, cal);
    expect(tr.force_next_probe(), "1 saturated high-prob lane with spare tile room (10+1<=16) must arm escape probe");
    expect(tr.next_cap(4, 4, 7, true, false, false) == 7, "spare-room escape probe must return 7");
    tr.observe_plan(lanes, 4, w_waterfill, 16, 7, 7, true, false, false, cal);
    expect(!tr.force_next_probe() && tr.next_cap(4, 4, 7, true, false, false) == 4, "settled to cap=4 after spare-room escape");

    LaneDraftInput asym_full[4] = {
        {high_probs, 4, 100, 1000, 8, false},
        {mid_probs,  4, 100, 1000, 8, false},
        {mid_probs,  4, 100, 1000, 8, false},
        {mid_probs,  4, 100, 1000, 8, false},
    };
    const int w_asym_full[4] = {5, 4, 4, 3};
    tr.observe_plan(asym_full, 4, w_asym_full, 16, 4, 7, true, false, false, cal);
    expect(!tr.force_next_probe() && tr.next_cap(4, 4, 7, true, false, false) == 4,
           "1/4 saturated at full 16-row tile must stay capped at 4");

    expect(tr.next_cap(4, 2, 7, true, false, false) == 7, "n_elig 4->2 with n_act=4 must immediately return 7");
    LaneDraftInput two_elig[4] = {
        {mid_probs, 7, 100, 1000, 8, false},
        {mid_probs, 7, 100, 1000, 8, false},
        {mid_probs, 0, 1,   1000, 8, true},
        {mid_probs, 0, 1,   1000, 8, true},
    };
    const int w_two_elig[4] = {6, 6, 1, 1};
    tr.observe_plan(two_elig, 4, w_two_elig, 14, 7, 7, true, false, false, cal);
    expect(tr.settled_steps() == 1 && tr.active_cap() == 0, "n_elig change resets & starts settling for (4, 2)");
    tr.observe_plan(two_elig, 4, w_two_elig, 14, 7, 7, true, false, false, cal);
    expect(tr.settled_steps() == 2 && tr.active_cap() == 5, "n_elig=2 settles to max_elig_drafts=5 (not stuck at 3/4)");
    expect(tr.next_cap(4, 2, 7, true, false, false) == 5, "n_elig=2 returns cap=5");

    expect(tr.next_cap(3, 3, 7, true, false, false) == 7, "4->3 straggler must immediately restore 7");
    tr.observe_plan(lanes, 3, w_4x4, 12, 7, 7, true, false, false, cal);
    expect(tr.settled_steps() == 1 && tr.active_cap() == 0, "4->3 observe_plan resets & counts step 1 for 3 lanes");
    tr.observe_plan(lanes, 3, w_4x4, 12, 7, 7, true, false, false, cal);
    expect(tr.next_cap(3, 3, 7, true, false, false) == 3, "3 lanes settled to 3");

    expect(tr.next_cap(3, 3, 7, true, /*dcut_force_max=*/true, false) == 7, "dcut_force_max -> 7");
    expect(tr.active_cap() == 3, "const next_cap must not mutate active_cap on dcut_force_max");
    tr.observe_plan(lanes, 3, w_4x4, 12, 7, 7, true, /*dcut_force_max=*/true, false, cal);
    expect(tr.active_cap() == 0 && tr.settled_steps() == 0, "dcut_force_max observe_plan clears settled state");

    std::printf("[%s] BatchDraftCapTracker state machine (settle/waterfill/reprobe/asym-escape/retry/n_elig/straggler/force_max): bad=%d\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// ============================================================================
// 11. Layer-36 Early Batch Commit (commit_batch_after + df2_kv_ring_batch_f16)
// ============================================================================

int test_dflash2_batch_early_commit_parity(g::Stream s, const std::string& model_dir) {
    using p::DFlash2Drafter;
    namespace md = strata::poly::metal_detail;
    int bad = 0;
    const int N = 512, V = 256, B = 8, nd = B - 1, TAP_N = 2 * N;
    constexpr int n_slots = 4;

    auto h_embed = rand_f32(size_t(V) * N, 18101u, 0.4f);
    auto h_head = rand_f32(size_t(V) * N, 18102u, 0.3f);
    Buffer d_embed(h_embed), d_head(h_head);

    auto run_early_suite = [&](DFlash2Drafter::WeightQuant wq, bool use_opt, bool kv_f16, const char* qtag) -> int {
        ScopedEnv kv_env("STRATA_POLY_DF2_KV_FP16", kv_f16 ? "1" : "0");
        const bool prev_opt = g::metal::optimize();
        g::metal::set_optimize(use_opt);
        struct OptRestore {
            bool prev;
            ~OptRestore() { g::metal::set_optimize(prev); }
        } opt_restore{prev_opt};

        int qbad = 0;
        auto bind_one = [&](DFlash2Drafter& d) -> bool {
            DFlash2Drafter::LoadOptions opts;
            opts.quant = wq;
            std::string err;
            if (!d.load(model_dir, 0, err, opts)) return false;
            d.set_graphs_enabled(true);
            return d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) &&
                   d.bind_head(d_head.ptr, p::kTypeF32, V, {}, err);
        };

        DFlash2Drafter d_early, d_ref_batch;
        DFlash2Drafter refs[n_slots];
        if (!bind_one(d_early) || !bind_one(d_ref_batch)) return 1;
        for (int i = 0; i < n_slots; ++i) {
            if (!bind_one(refs[i])) return 1;
        }

        const bool is_a10 = md::hw_topo().is_apple10;
        if (!is_a10 && d_early.vram_bytes() != d_ref_batch.vram_bytes()) {
            std::printf("FAIL early_commit(%s) init VRAM mismatch: %llu vs %llu\n",
                        qtag, (unsigned long long) d_early.vram_bytes(), (unsigned long long) d_ref_batch.vram_bytes());
            ++qbad;
        }

        std::string err;
        const int pref_len = 16;
        auto h_pref = rand_f32(size_t(pref_len) * TAP_N, 18110u, 0.5f);
        Buffer d_pref(h_pref);
        if (!d_early.context_slot(0, d_pref.as(), pref_len, 0, err) ||
            !d_ref_batch.context_slot(0, d_pref.as(), pref_len, 0, err)) {
            return 1;
        }
        for (int i = 0; i < n_slots; ++i) {
            if (!refs[i].context(d_pref.as(), pref_len, 0, err)) return 1;
            if (i > 0 && (!d_early.copy_slot(0, i, err) || !d_ref_batch.copy_slot(0, i, err))) return 1;
        }

        float* landing = d_early.batch_landing(err);
        float* ref_landing = d_ref_batch.batch_landing(err);
        if (!landing || !ref_landing) return 1;

        g::Event ev_tap = nullptr;
        ck(g::event_create(&ev_tap));

        int tok_mm = 0;
        float max_perr = 0.0f;
        const bool check_solo_refs = !(wq == DFlash2Drafter::WeightQuant::kQ8_0 && use_opt);

        auto run_spec_round = [&](const char* rname, int64_t pos[n_slots], const int counts[n_slots],
                                  const int kept[n_slots], uint32_t seed) {
            int total_ctx = 0;
            for (int i = 0; i < n_slots; ++i) total_ctx += counts[i];
            std::vector<float> h_spec(size_t(total_ctx) * TAP_N);
            std::vector<float> slot_spec[n_slots];
            DFlash2Drafter::BatchSlotReq spec_reqs[n_slots]{};
            int off = 0;
            for (int i = 0; i < n_slots; ++i) {
                slot_spec[i] = rand_f32(size_t(counts[i]) * TAP_N, seed + uint32_t(i * 19), 0.5f);
                std::memcpy(h_spec.data() + size_t(off) * TAP_N, slot_spec[i].data(), slot_spec[i].size() * 4u);
                spec_reqs[i] = {i, off, counts[i], pos[i], 0};
                off += counts[i];
            }
            Buffer d_src(h_spec);
            ck(g::memcpy_async(landing, d_src.ptr, h_spec.size() * sizeof(float), g::kDeviceToDevice, s));
            ck(g::metal::submit(s));
            ck(g::event_record(ev_tap, s));

            if (!d_early.commit_batch_after(ev_tap, landing, spec_reqs, n_slots, err)) {
                std::printf("FAIL early_commit(%s/%s): commit_batch_after: %s\n", qtag, rname, err.c_str());
                ++qbad;
                return;
            }
            ck(g::stream_synchronize(s));

            DFlash2Drafter::BatchSlotReq draft_reqs[n_slots]{};
            DFlash2Drafter::BatchSlotReq ref_b_reqs[n_slots]{};
            std::vector<float> h_kept_batch(size_t(32) * TAP_N, 0.0f);
            int koff = 0;
            for (int i = 0; i < n_slots; ++i) {
                const int32_t anc = 23 + int(seed % 50) + i * 31;
                draft_reqs[i] = {i, 0, 0, pos[i] + kept[i], anc};
                std::memcpy(h_kept_batch.data() + size_t(koff) * TAP_N, slot_spec[i].data(),
                            size_t(kept[i]) * size_t(TAP_N) * sizeof(float));
                ref_b_reqs[i] = {i, koff, kept[i], pos[i], anc};
                koff += kept[i];
            }
            ck(g::memcpy_sync(ref_landing, h_kept_batch.data(), h_kept_batch.size() * sizeof(float), g::kHostToDevice));

            std::vector<int32_t> b_toks(size_t(n_slots * nd), -1), rb_toks(size_t(n_slots * nd), -1);
            std::vector<float> b_probs(size_t(n_slots * nd), -1.0f), rb_probs(size_t(n_slots * nd), -1.0f);
            if (!d_early.draft_batch(landing, draft_reqs, n_slots, b_toks.data(), b_probs.data(), nd, err) ||
                !d_ref_batch.draft_batch(ref_landing, ref_b_reqs, n_slots, rb_toks.data(), rb_probs.data(), nd, err)) {
                std::printf("FAIL early_commit(%s/%s): draft_batch: %s\n", qtag, rname, err.c_str());
                ++qbad;
                return;
            }

            for (int i = 0; i < n_slots; ++i) {
                for (int j = 0; j < nd; ++j) {
                    const float pe_b = std::fabs(b_probs[size_t(i * nd + j)] - rb_probs[size_t(i * nd + j)]);
                    max_perr = std::max(max_perr, pe_b);
                    if (b_toks[size_t(i * nd + j)] != rb_toks[size_t(i * nd + j)]) {
                        ++tok_mm;
                        ++qbad;
                        if (tok_mm <= 6) {
                            std::printf("  MISMATCH early_commit(%s/%s vs batch_ref) slot=%d j=%d got=%d (%.6f) ref=%d (%.6f)\n",
                                        qtag, rname, i, j, b_toks[size_t(i * nd + j)], b_probs[size_t(i * nd + j)],
                                        rb_toks[size_t(i * nd + j)], rb_probs[size_t(i * nd + j)]);
                        }
                    }
                    if (!std::isfinite(b_probs[size_t(i * nd + j)]) || pe_b > 1e-4f) ++qbad;
                }
                if (check_solo_refs) {
                    std::vector<float> kept_taps(slot_spec[i].begin(), slot_spec[i].begin() + ptrdiff_t(kept[i]) * TAP_N);
                    Buffer d_kept(kept_taps);
                    int32_t r_toks[nd]{};
                    float r_probs[nd]{};
                    if (!refs[i].draft(d_kept.as(), kept[i], pos[i], draft_reqs[i].anchor, r_toks, r_probs, err)) {
                        std::printf("FAIL early_commit(%s/%s): ref[%d].draft: %s\n", qtag, rname, i, err.c_str());
                        ++qbad;
                        return;
                    }
                    const float solo_tol = (use_opt && md::df2_attn_mpp_enabled()) ? 5e-4f : 1e-4f;
                    for (int j = 0; j < nd; ++j) {
                        const float pe = std::fabs(b_probs[size_t(i * nd + j)] - r_probs[j]);
                        max_perr = std::max(max_perr, pe);
                        if (b_toks[size_t(i * nd + j)] != r_toks[j]) {
                            ++tok_mm;
                            ++qbad;
                        }
                        if (!std::isfinite(b_probs[size_t(i * nd + j)]) || pe > solo_tol) ++qbad;
                    }
                }
                pos[i] += kept[i];
            }
        };

        int64_t pos[n_slots] = {pref_len, pref_len, pref_len, pref_len};
        const int c4[n_slots] = {4, 4, 4, 4};
        const int k1[n_slots] = {1, 2, 3, 4};
        const int k2[n_slots] = {3, 1, 2, 4};
        run_spec_round("partial_1_2_3_4", pos, c4, k1, 18200u);
        const double cap_after_r1 = d_early.ms_capture;
        run_spec_round("overwrite_3_1_2_4", pos, c4, k2, 18300u);
        if (d_early.ms_capture != cap_after_r1) {
            std::printf("FAIL early_commit(%s): unexpected commit/draft graph recapture on identical shape (%.3f -> %.3f)\n",
                        qtag, cap_after_r1, d_early.ms_capture);
            ++qbad;
        }
        if (!is_a10 && d_early.vram_bytes() != d_ref_batch.vram_bytes()) {
            std::printf("FAIL early_commit(%s) post-commit VRAM mismatch: %llu vs %llu\n",
                        qtag, (unsigned long long) d_early.vram_bytes(), (unsigned long long) d_ref_batch.vram_bytes());
            ++qbad;
        }

        // Ring wrap stress near pos = 2048..2070 (kRing = 2064, sliding_window = 2048).
        {
            for (int i = 0; i < n_slots; ++i) {
                d_early.reset_slot(i);
                d_ref_batch.reset_slot(i);
                refs[i].reset();
            }
            const int64_t wrap_base = 2044;
            const int seed_len = 16;
            auto h_wrap_seed = rand_f32(size_t(seed_len) * TAP_N, 18400u, 0.5f);
            Buffer d_wrap_seed(h_wrap_seed);
            for (int i = 0; i < n_slots; ++i) {
                if (!d_early.context_slot(i, d_wrap_seed.as(), seed_len, wrap_base, err) ||
                    !d_ref_batch.context_slot(i, d_wrap_seed.as(), seed_len, wrap_base, err) ||
                    !refs[i].context(d_wrap_seed.as(), seed_len, wrap_base, err)) {
                    std::printf("FAIL early_commit(%s) wrap seed slot=%d: %s\n", qtag, i, err.c_str());
                    ++qbad;
                }
                pos[i] = wrap_base + seed_len;
            }
            const int kw1[n_slots] = {1, 2, 3, 4};
            const int kw2[n_slots] = {4, 3, 2, 1};
            const int kw3[n_slots] = {2, 4, 1, 3};
            run_spec_round("wrap_r1_2060", pos, c4, kw1, 18500u);
            run_spec_round("wrap_r2_cross_2064", pos, c4, kw2, 18600u);
            run_spec_round("wrap_r3_past_2064", pos, c4, kw3, 18700u);
        }

        // Abort / reset_slot invalidation while commit_batch_after is inflight.
        {
            std::vector<float> h_spec(size_t(16) * TAP_N);
            DFlash2Drafter::BatchSlotReq spec_reqs[n_slots]{};
            for (int i = 0; i < n_slots; ++i) {
                auto st = rand_f32(size_t(4) * TAP_N, 18800u + uint32_t(i * 13), 0.5f);
                std::memcpy(h_spec.data() + size_t(i * 4) * TAP_N, st.data(), st.size() * 4u);
                spec_reqs[i] = {i, i * 4, 4, pos[i], 0};
            }
            Buffer d_src(h_spec);
            ck(g::memcpy_async(landing, d_src.ptr, h_spec.size() * sizeof(float), g::kDeviceToDevice, s));
            ck(g::metal::submit(s));
            ck(g::event_record(ev_tap, s));
            if (!d_early.commit_batch_after(ev_tap, landing, spec_reqs, n_slots, err)) {
                std::printf("FAIL early_commit(%s) abort setup: %s\n", qtag, err.c_str());
                ++qbad;
            }
            ck(g::stream_synchronize(s));

            d_early.reset_slot(2);
            d_ref_batch.reset_slot(2);
            refs[2].reset();
            auto h_fresh2 = rand_f32(size_t(6) * TAP_N, 18900u, 0.5f);
            Buffer d_fresh2(h_fresh2);
            if (!d_early.context_slot(2, d_fresh2.as(), 6, 0, err) ||
                !d_ref_batch.context_slot(2, d_fresh2.as(), 6, 0, err) ||
                !refs[2].context(d_fresh2.as(), 6, 0, err)) {
                std::printf("FAIL early_commit(%s) reset_slot(2) reseed: %s\n", qtag, err.c_str());
                ++qbad;
            }
            pos[2] = 6;
            DFlash2Drafter::BatchSlotReq check_reqs[n_slots]{};
            for (int i = 0; i < n_slots; ++i) check_reqs[i] = {i, 0, 0, pos[i], 37 + i * 23};
            std::vector<int32_t> b_toks(size_t(n_slots * nd), -1), rb_toks(size_t(n_slots * nd), -1);
            std::vector<float> b_probs(size_t(n_slots * nd), -1.0f), rb_probs(size_t(n_slots * nd), -1.0f);
            if (!d_early.draft_batch(landing, check_reqs, n_slots, b_toks.data(), b_probs.data(), nd, err) ||
                !d_ref_batch.draft_batch(ref_landing, check_reqs, n_slots, rb_toks.data(), rb_probs.data(), nd, err)) {
                std::printf("FAIL early_commit(%s) post-reset draft_batch: %s\n", qtag, err.c_str());
                ++qbad;
            }
            for (int i = 0; i < n_slots; ++i) {
                for (int j = 0; j < nd; ++j) {
                    const float pe_b = std::fabs(b_probs[size_t(i * nd + j)] - rb_probs[size_t(i * nd + j)]);
                    max_perr = std::max(max_perr, pe_b);
                    if (b_toks[size_t(i * nd + j)] != rb_toks[size_t(i * nd + j)]) { ++tok_mm; ++qbad; }
                    if (!std::isfinite(b_probs[size_t(i * nd + j)]) || pe_b > 1e-4f) ++qbad;
                }
                if (check_solo_refs) {
                    int32_t r_toks[nd]{};
                    float r_probs[nd]{};
                    if (!refs[i].draft(nullptr, 0, pos[i], check_reqs[i].anchor, r_toks, r_probs, err)) {
                        std::printf("FAIL early_commit(%s) post-reset ref[%d]: %s\n", qtag, i, err.c_str());
                        ++qbad;
                    }
                    const float solo_tol = (use_opt && md::df2_attn_mpp_enabled()) ? 5e-4f : 1e-4f;
                    for (int j = 0; j < nd; ++j) {
                        const float pe = std::fabs(b_probs[size_t(i * nd + j)] - r_probs[j]);
                        max_perr = std::max(max_perr, pe);
                        if (b_toks[size_t(i * nd + j)] != r_toks[j]) { ++tok_mm; ++qbad; }
                        if (!std::isfinite(b_probs[size_t(i * nd + j)]) || pe > solo_tol) ++qbad;
                    }
                }
            }
        }

        // Verify direct draft_batch() Step A stays bit-exact regardless of STRATA_METAL_DF2_BATCH_EARLY_COMMIT=1 vs =0
        // (batched FP16 KV-ring scatter is always active whenever kv_fp16 is enabled).
        {
            const int c_direct[n_slots] = {2, 3, 1, 4};
            int tot = 0;
            for (int i = 0; i < n_slots; ++i) tot += c_direct[i];
            std::vector<float> h_dir(size_t(tot) * TAP_N);
            DFlash2Drafter::BatchSlotReq dir_reqs[n_slots]{};
            int doff = 0;
            for (int i = 0; i < n_slots; ++i) {
                auto st = rand_f32(size_t(c_direct[i]) * TAP_N, 19100u + uint32_t(i * 29), 0.5f);
                std::memcpy(h_dir.data() + size_t(doff) * TAP_N, st.data(), st.size() * sizeof(float));
                dir_reqs[i] = {i, doff, c_direct[i], pos[i], 51 + i * 19};
                doff += c_direct[i];
            }
            ck(g::memcpy_sync(landing, h_dir.data(), h_dir.size() * sizeof(float), g::kHostToDevice));
            ck(g::memcpy_sync(ref_landing, h_dir.data(), h_dir.size() * sizeof(float), g::kHostToDevice));
            std::vector<int32_t> e1_toks(size_t(n_slots * nd), -1), e0_toks(size_t(n_slots * nd), -1);
            std::vector<float> e1_probs(size_t(n_slots * nd), -1.0f), e0_probs(size_t(n_slots * nd), -1.0f);
            {
                ScopedEnv ec1("STRATA_METAL_DF2_BATCH_EARLY_COMMIT", "1");
                if (!d_early.draft_batch(landing, dir_reqs, n_slots, e1_toks.data(), e1_probs.data(), nd, err)) {
                    std::printf("FAIL early_commit(%s) direct EARLY_COMMIT=1 draft_batch: %s\n", qtag, err.c_str());
                    ++qbad;
                }
            }
            {
                ScopedEnv ec0("STRATA_METAL_DF2_BATCH_EARLY_COMMIT", "0");
                if (!d_ref_batch.draft_batch(ref_landing, dir_reqs, n_slots, e0_toks.data(), e0_probs.data(), nd, err)) {
                    std::printf("FAIL early_commit(%s) direct EARLY_COMMIT=0 draft_batch: %s\n", qtag, err.c_str());
                    ++qbad;
                }
            }
            for (size_t k = 0; k < e1_toks.size(); ++k) {
                const float pe = std::fabs(e1_probs[k] - e0_probs[k]);
                max_perr = std::max(max_perr, pe);
                if (e1_toks[k] != e0_toks[k]) { ++tok_mm; ++qbad; }
                if (!std::isfinite(e1_probs[k]) || pe > 1e-4f) ++qbad;
            }
        }

        ck(g::event_destroy(ev_tap));
        std::printf("[%s] commit_batch_after parity (%s, partial accepts, wrap 2048..2070, reset/abort): "
                    "tok_mm=%d max_perr=%.2e bad=%d\n",
                    qbad == 0 ? "PASS" : "FAIL", qtag, tok_mm, max_perr, qbad);
        return qbad;
    };

    bad += run_early_suite(DFlash2Drafter::WeightQuant::kQ8_0, /*use_opt=*/true, /*kv_f16=*/false, "q8_0_opt1_f32kv");
    bad += run_early_suite(DFlash2Drafter::WeightQuant::kQ8_0, /*use_opt=*/true, /*kv_f16=*/true,  "q8_0_opt1_f16kv");
    bad += run_early_suite(DFlash2Drafter::WeightQuant::kBF16, /*use_opt=*/true, /*kv_f16=*/true,  "bf16_opt1_f16kv_vs_solo");
    bad += run_early_suite(DFlash2Drafter::WeightQuant::kQ8_0, /*use_opt=*/false, /*kv_f16=*/false, "q8_0_opt0_f32kv_vs_solo");
    return bad;
}

// ============================================================================
// 12. draft_batch_mini_tree() Parity vs Graph-OFF + BatchGraphKey Isolation
//     (df2_mini_tree, tree_m, df2_attn_batch)
// ============================================================================

int test_df2_mini_tree_and_graph_key_isolation(const std::string& model_dir) {
    using p::DFlash2Drafter;
    int bad = 0;
    const int N = 512, V = 256, B = 8, nd = B - 1, TAP_N = 2 * N;
    auto h_embed = rand_f32(size_t(V) * N, 24001u, 0.4f);
    auto h_head = rand_f32(size_t(V) * N, 24002u, 0.3f);
    Buffer d_embed(h_embed), d_head(h_head);

    ScopedEnv kv_env("STRATA_POLY_DF2_KV_FP16", "1");
    ScopedEnv ab_env("STRATA_METAL_DF2_ATTN_BATCH", "0");

    DFlash2Drafter d_on, d_off;
    DFlash2Drafter::LoadOptions opts;
    opts.quant = DFlash2Drafter::WeightQuant::kQ8_0;
    std::string err;
    if (!d_on.load(model_dir, 0, err, opts) || !d_off.load(model_dir, 0, err, opts) ||
        !d_on.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) ||
        !d_off.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) ||
        !d_on.bind_head(d_head.ptr, p::kTypeF32, V, {}, err) ||
        !d_off.bind_head(d_head.ptr, p::kTypeF32, V, {}, err)) {
        std::printf("FAIL mini_tree_graph_key setup: %s\n", err.c_str());
        return 1;
    }
    d_on.set_graphs_enabled(true);
    d_off.set_graphs_enabled(false);

    auto h_pref = rand_f32(size_t(12) * TAP_N, 24010u, 0.5f);
    Buffer d_pref(h_pref);
    if (!d_on.context_slot(0, d_pref.as(), 12, 0, err) || !d_off.context_slot(0, d_pref.as(), 12, 0, err)) return 1;
    for (int sl = 1; sl < 4; ++sl) {
        if (!d_on.copy_slot(0, sl, err) || !d_off.copy_slot(0, sl, err)) return 1;
    }
    DFlash2Drafter::BatchSlotReq reqs[4] = {
        {0, 0, 0, 12, 17}, {1, 0, 0, 12, 43}, {2, 0, 0, 12, 91}, {3, 0, 0, 12, 155}};

    const size_t out_n = size_t(4 * nd);
    std::vector<int32_t> t_lin(out_n), t_m5(out_n), t_m5_hit(out_n), t_m5_off(out_n),
        t_m6(out_n), t_m6_off(out_n), t_m5_ab1(out_n), t_m5_ab1_hit(out_n);
    std::vector<float> p_lin(out_n), p_m5(out_n), p_m5_hit(out_n), p_m5_off(out_n),
        p_m6(out_n), p_m6_off(out_n), p_m5_ab1(out_n), p_m5_ab1_hit(out_n);
    int c_m5[4]{}, c_m5_hit[4]{}, c_m5_off[4]{}, c_m6[4]{}, c_m6_off[4]{}, c_m5_ab1[4]{}, c_m5_ab1_hit[4]{};
    p::PolyTreeSpec tr_m5[4]{}, tr_m5_hit[4]{}, tr_m5_off[4]{}, tr_m6[4]{}, tr_m6_off[4]{},
        tr_m5_ab1[4]{}, tr_m5_ab1_hit[4]{};

    auto check_trees = [&](const char* label, const p::PolyTreeSpec* trs, const int* cnts,
                           const std::vector<float>& probs, int max_m) {
        for (int i = 0; i < 4; ++i) {
            if (trs[i].n < 1 || trs[i].n > max_m || cnts[i] != int(trs[i].n) ||
                trs[i].parent[0] != -1 || trs[i].depth[0] != 0) {
                std::printf("FAIL mini_tree_graph_key(%s): invalid tree req=%d n=%d cnt=%d\n",
                            label, i, int(trs[i].n), cnts[i]);
                ++bad;
            }
            for (int j = 0; j < trs[i].n - 1; ++j) {
                const float pv = probs[size_t(i * nd + j)];
                if (!std::isfinite(pv) || pv < 0.0f) {
                    std::printf("FAIL mini_tree_graph_key(%s): bad prob req=%d j=%d p=%g\n", label, i, j, pv);
                    ++bad;
                }
            }
        }
    };

    // 1) Baseline linear draft_batch -> capture 0
    if (!d_on.draft_batch(nullptr, reqs, 4, t_lin.data(), p_lin.data(), nd, err)) {
        std::printf("FAIL mini_tree_graph_key linear: %s\n", err.c_str());
        return 1;
    }
    const double cap0 = d_on.ms_capture;

    // 2) mini_tree tree_m=5, ATTN_BATCH=0 -> recapture (df2_mini_tree isolation)
    if (!d_on.draft_batch_mini_tree(nullptr, reqs, 4, 5, 2, 1.0f, 0.9f, t_m5.data(), p_m5.data(),
                                    nd, c_m5, tr_m5, err) ||
        !d_off.draft_batch_mini_tree(nullptr, reqs, 4, 5, 2, 1.0f, 0.9f, t_m5_off.data(), p_m5_off.data(),
                                     nd, c_m5_off, tr_m5_off, err)) {
        std::printf("FAIL mini_tree_graph_key m5: %s\n", err.c_str());
        return 1;
    }
    const double cap1 = d_on.ms_capture;
    check_trees("m5", tr_m5, c_m5, p_m5, 5);

    // 3) Replay mini_tree tree_m=5, ATTN_BATCH=0 -> cache hit
    if (!d_on.draft_batch_mini_tree(nullptr, reqs, 4, 5, 2, 1.0f, 0.9f, t_m5_hit.data(), p_m5_hit.data(),
                                    nd, c_m5_hit, tr_m5_hit, err)) {
        std::printf("FAIL mini_tree_graph_key m5_hit: %s\n", err.c_str());
        return 1;
    }
    const double cap2 = d_on.ms_capture;

    // 4) mini_tree tree_m=6 -> recapture (tree_m isolation)
    if (!d_on.draft_batch_mini_tree(nullptr, reqs, 4, 6, 2, 1.0f, 0.9f, t_m6.data(), p_m6.data(),
                                    nd, c_m6, tr_m6, err) ||
        !d_off.draft_batch_mini_tree(nullptr, reqs, 4, 6, 2, 1.0f, 0.9f, t_m6_off.data(), p_m6_off.data(),
                                     nd, c_m6_off, tr_m6_off, err)) {
        std::printf("FAIL mini_tree_graph_key m6: %s\n", err.c_str());
        return 1;
    }
    const double cap3 = d_on.ms_capture;
    check_trees("m6", tr_m6, c_m6, p_m6, 6);

    // 5) Enable STRATA_METAL_DF2_ATTN_BATCH=1 -> recapture (df2_attn_batch isolation) + replay hit
    {
        ScopedEnv ab1("STRATA_METAL_DF2_ATTN_BATCH", "1");
        if (!d_on.draft_batch_mini_tree(nullptr, reqs, 4, 5, 2, 1.0f, 0.9f, t_m5_ab1.data(), p_m5_ab1.data(),
                                        nd, c_m5_ab1, tr_m5_ab1, err)) {
            std::printf("FAIL mini_tree_graph_key m5_ab1: %s\n", err.c_str());
            return 1;
        }
        const double cap4 = d_on.ms_capture;
        if (!d_on.draft_batch_mini_tree(nullptr, reqs, 4, 5, 2, 1.0f, 0.9f, t_m5_ab1_hit.data(), p_m5_ab1_hit.data(),
                                        nd, c_m5_ab1_hit, tr_m5_ab1_hit, err)) {
            std::printf("FAIL mini_tree_graph_key m5_ab1_hit: %s\n", err.c_str());
            return 1;
        }
        const double cap5 = d_on.ms_capture;
        if (!(cap1 > cap0) || !(cap3 > cap2) || !(cap4 > cap3)) {
            std::printf("FAIL mini_tree_graph_key: expected recaptures (cap=%.3f %.3f %.3f %.3f %.3f %.3f)\n",
                        cap0, cap1, cap2, cap3, cap4, cap5);
            ++bad;
        }
        if (cap2 != cap1 || cap5 != cap4) {
            std::printf("FAIL mini_tree_graph_key: expected cache hits (cap1=%.3f cap2=%.3f cap4=%.3f cap5=%.3f)\n",
                        cap1, cap2, cap4, cap5);
            ++bad;
        }
    }

    float max_perr = 0.0f;
    for (int i = 0; i < 4; ++i) {
        if (std::memcmp(&tr_m5[i], &tr_m5_off[i], sizeof(p::PolyTreeSpec)) != 0 ||
            std::memcmp(&tr_m5[i], &tr_m5_hit[i], sizeof(p::PolyTreeSpec)) != 0 ||
            std::memcmp(&tr_m6[i], &tr_m6_off[i], sizeof(p::PolyTreeSpec)) != 0 ||
            std::memcmp(&tr_m5_ab1[i], &tr_m5_ab1_hit[i], sizeof(p::PolyTreeSpec)) != 0 ||
            std::memcmp(&tr_m5_ab1[i], &tr_m5_off[i], sizeof(p::PolyTreeSpec)) != 0) {
            std::printf("FAIL mini_tree_graph_key: tree mismatch req=%d\n", i);
            ++bad;
        }
    }
    for (size_t k = 0; k < out_n; ++k) {
        max_perr = std::max(max_perr, std::fabs(p_m5[k] - p_m5_off[k]));
        max_perr = std::max(max_perr, std::fabs(p_m5_ab1[k] - p_m5_off[k]));
        max_perr = std::max(max_perr, std::fabs(p_m6[k] - p_m6_off[k]));
        if (t_m5[k] != t_m5_off[k] || t_m5_hit[k] != t_m5[k] || p_m5_hit[k] != p_m5[k] ||
            t_m6[k] != t_m6_off[k] || t_m5_ab1[k] != t_m5_off[k] ||
            t_m5_ab1_hit[k] != t_m5_ab1[k] || p_m5_ab1_hit[k] != p_m5_ab1[k] ||
            std::fabs(p_m5[k] - p_m5_off[k]) > 1e-5f ||
            std::fabs(p_m5_ab1[k] - p_m5_off[k]) > 2e-3f ||
            std::fabs(p_m6[k] - p_m6_off[k]) > 1e-5f) {
            std::printf("FAIL mini_tree_graph_key: parity mismatch k=%zu\n", k);
            ++bad;
        }
    }

    std::printf("[%s] draft_batch_mini_tree parity + BatchGraphKey isolation (mini_tree/tree_m/df2_attn_batch, max_perr=%.2e): bad=%d\n",
                bad == 0 ? "PASS" : "FAIL", max_perr, bad);
    return bad;
}

// ============================================================================
// 13. Q6_K Compact Head (N=2048, draft_vocab=4099) Batch Parity:
//     Case 1: STRATA_METAL_DENSE_A10=1 (compact raw Q6_K head) + DF2_A10=1 + DF2_Q8_V2=1
//             (n_reqs=4, nd=4 + D=2 + dense_a10=0 fallback + mini-tree)
//     Case 2: STRATA_METAL_DF2_HEAD_TILE_Q6K_N8=1 (head_tile_q6k_n8=true, head_pad_rows=4104)
//             (non-multiple-of-8 padding, df2_topk_part stride, draft_batch + mini-tree)
// ============================================================================

int test_dflash2_batch_q6k_compact_head_a10() {
    using p::DFlash2Drafter;
    namespace md = p::metal_detail;

    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);
    struct RestoreGuard {
        bool prev_opt;
        ~RestoreGuard() {
            p::metal_df2_causal_trim_blk_set_override(-1);
            p::metal_df2_planar_q8_k8_set_override(-1);
            p::metal_dense_a10_set_override(-1);
            md::df2_a10_set_override(-1);
            md::df2_q8_v2_set_override(-1);
            g::metal::set_optimize(prev_opt);
        }
    } restore_guard{prev_opt};

    p::metal_dense_a10_set_override(1);
    const bool has_dense_a10 = p::metal_dense_a10_enabled();
    p::metal_dense_a10_set_override(-1);
    const bool has_tile_q6k_n8 =
        p::metal_planar_pack_a10_available() ||
        (g::metal::optimize() && md::hw_topo().gpu_gen >= 16 && p::metal_planar_q6_n8_msl_ready());
    if (!has_dense_a10 && !has_tile_q6k_n8) {
        std::printf("[SKIP] Q6_K compact head batch parity (dense_a10=0, tile_q6k_n8=0 on this GPU)\n");
        return 0;
    }

    // Isolate compact raw Q6_K head & dense_a10=0 native_mmvq fallback from default-ON draft_screen on apple10-64g+.
    struct DraftScreenOffGuard {
        DraftScreenOffGuard() { p::set_draft_head_screen_for_test(0); }
        ~DraftScreenOffGuard() { p::set_draft_head_screen_for_test(-1); }
    } draft_screen_off_guard;

    int bad = 0;
    const int N = 2048, L = 1, NH = 16, NKV = 4, I = 2048, V = 4200, B = 8, TAP_N = 2 * N;
    const int n_dvocab = 4099;  // non-multiple of 8 -> head_pad_rows == 4104 under TileQ6K_N8

    const std::string tmp_dir =
        (std::filesystem::temp_directory_path() / "poly_batch_df2_q6k_compact_model").string();
    struct DirGuard {
        std::string dir;
        ~DirGuard() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } dir_guard{tmp_dir};
    write_synth_dflash2_dir(tmp_dir, N, L, NH, NKV, I, V, B, {0, 1});

    std::vector<int32_t> curated_vocab;
    curated_vocab.reserve(size_t(n_dvocab));
    for (int i = 0; i < V; ++i) {
        if ((i % 41) == 7 && int(curated_vocab.size()) + (V - i) > n_dvocab) continue;
        if (int(curated_vocab.size()) < n_dvocab) curated_vocab.push_back(i);
    }
    if (int(curated_vocab.size()) != n_dvocab) {
        std::printf("FAIL q6k_compact_head: curated_vocab size=%zu != %d\n", curated_vocab.size(), n_dvocab);
        return 1;
    }

    auto h_embed = rand_f32(size_t(V) * N, 9001u, 0.35f);
    // Realistic Zipf-like LM head scale: 16 spaced rows spanning curated_vocab[0..4098] (including the
    // non-multiple-of-8 tail row 4098) have moderate ~1.4-2.6x norm boost over the 0.25-0.60x background so
    // argmax has a clean margin over ~1e-3 FP16 accumulation delta while keeping non-trivial top-2 probs for mini-tree.
    auto h_head_f32 = rand_f32(size_t(V) * N, 9002u, 0.05f);
    std::vector<float> row_scales(size_t(V), 0.25f);
    for (int r = 0; r < V; ++r) {
        row_scales[size_t(r)] = 0.25f + 0.35f * float((r * 131 + 17) % 1000) / 1000.0f;
    }
    for (int k = 0; k < 16; ++k) {
        const int dv_idx = (k * (n_dvocab - 1)) / 15;
        const int r = curated_vocab[size_t(dv_idx)];
        row_scales[size_t(r)] = 1.40f + 0.08f * float(k);
    }
    for (int r = 0; r < V; ++r) {
        const float rs = row_scales[size_t(r)];
        float* row = h_head_f32.data() + size_t(r) * size_t(N);
        for (int c = 0; c < N; ++c) row[c] *= rs;
    }
    const size_t q6_bytes = strata::kernels::native_mmvq_weight_bytes(14, N, V);
    std::vector<uint8_t> h_head_q6(q6_bytes);
    ggml_quantize_init(GGML_TYPE_Q6_K);
    std::vector<float> imat(size_t(N), 1.0f);
    ggml_quantize_chunk(GGML_TYPE_Q6_K, h_head_f32.data(), h_head_q6.data(), 0, V, N, imat.data());

    Buffer d_embed(h_embed);
    Buffer d_head_q6(q6_bytes);
    d_head_q6.put(h_head_q6.data(), q6_bytes);

    const int pref_len = 8;
    auto h_pref = rand_f32(size_t(pref_len) * TAP_N, 9100u, 0.4f);
    Buffer d_pref(h_pref);

    auto setup_drafter = [&](DFlash2Drafter& d, DFlash2Drafter::WeightQuant wq, bool graphs_on, const char* tag) -> bool {
        DFlash2Drafter::LoadOptions opts;
        opts.quant = wq;
        std::string err;
        if (!d.load(tmp_dir, 0, err, opts)) {
            std::printf("FAIL %s: load: %s\n", tag, err.c_str());
            return false;
        }
        d.set_graphs_enabled(graphs_on);
        if (!d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err)) {
            std::printf("FAIL %s: bind_device_embed: %s\n", tag, err.c_str());
            return false;
        }
        if (!d.bind_head(d_head_q6.ptr, 14u, V, curated_vocab, err)) {
            std::printf("FAIL %s: bind_head Q6_K(4099): %s\n", tag, err.c_str());
            return false;
        }
        return true;
    };

    auto verify_batch_vs_solo = [&](const char* cname, DFlash2Drafter::WeightQuant wq,
                                    bool enable_dense_a10, bool enable_df2_a10,
                                    bool enable_tile_q6k_n8, bool test_dense_fallback) -> int {
        int cbad = 0;
        ScopedEnv e_tile("STRATA_METAL_DF2_HEAD_TILE_Q6K_N8", enable_tile_q6k_n8 ? "1" : "0");
        ScopedEnv e_kv16("STRATA_POLY_DF2_KV_FP16", "1");
        ScopedEnv e_ab("STRATA_METAL_DF2_ATTN_BATCH", "1");
        p::metal_df2_causal_trim_blk_set_override(0);
        p::metal_df2_planar_q8_k8_set_override(0);
        p::metal_dense_a10_set_override(enable_dense_a10 ? 1 : 0);
        md::df2_a10_set_override(enable_df2_a10 ? 1 : 0);
        md::df2_q8_v2_set_override(enable_df2_a10 ? 1 : 0);

        DFlash2Drafter b_on, b_off;
        std::vector<DFlash2Drafter> refs(4);
        if (!setup_drafter(b_on, wq, true, cname) || !setup_drafter(b_off, wq, false, cname)) return 1;
        for (int i = 0; i < 4; ++i) {
            if (!setup_drafter(refs[size_t(i)], wq, false, cname)) return 1;
        }

        std::string err;
        if (!b_on.context_slot(0, d_pref.as(), pref_len, 0, err) ||
            !b_off.context_slot(0, d_pref.as(), pref_len, 0, err)) {
            std::printf("FAIL %s: context_slot(0): %s\n", cname, err.c_str());
            return 1;
        }
        for (int i = 0; i < 4; ++i) {
            if (!b_on.copy_slot(0, i + 1, err) || !b_off.copy_slot(0, i + 1, err) ||
                !refs[size_t(i)].context(d_pref.as(), pref_len, 0, err)) {
                std::printf("FAIL %s: copy/context slot %d: %s\n", cname, i + 1, err.c_str());
                return 1;
            }
        }
        float* land_on = b_on.batch_landing(err);
        float* land_off = b_off.batch_landing(err);
        if (!land_on || !land_off) {
            std::printf("FAIL %s: batch_landing: %s\n", cname, err.c_str());
            return 1;
        }

        const int nd4 = 4;
        const int nd_solo = B - 1;
        int64_t pos[4] = {pref_len, pref_len, pref_len, pref_len};
        int tok_mismatch = 0;
        float max_perr = 0.0f;

        // Two rounds of n_reqs=4, nd=4 (D=16: capture + graph replay).
        // Every non-zero n_new >= 4 so solo refs[i] and draft_batch both take the same FP16 a10_fc/a10_kv path.
        const int r_nnew[2][4] = {{4, 4, 4, 4}, {4, 0, 4, 4}};
        const int32_t r_anc[2][4] = {{17, 513, 2041, 3999}, {23, 701, 1888, 3511}};
        for (int rd = 0; rd < 2; ++rd) {
            std::vector<float> h_land(size_t(32) * TAP_N, 0.0f);
            DFlash2Drafter::BatchSlotReq reqs[4]{};
            int off = 0;
            std::vector<std::vector<float>> ref_taps(4);
            for (int i = 0; i < 4; ++i) {
                const int nn = r_nnew[rd][i];
                reqs[i] = {i + 1, off, nn, pos[i], r_anc[rd][i]};
                if (nn > 0) {
                    ref_taps[size_t(i)] = rand_f32(size_t(nn) * TAP_N, 9200u + uint32_t(rd * 100 + i * 19), 0.4f);
                    std::memcpy(h_land.data() + size_t(off) * TAP_N, ref_taps[size_t(i)].data(),
                                ref_taps[size_t(i)].size() * 4u);
                    off += nn;
                }
            }
            ck(g::memcpy_sync(land_on, h_land.data(), h_land.size() * 4u, g::kHostToDevice));
            ck(g::memcpy_sync(land_off, h_land.data(), h_land.size() * 4u, g::kHostToDevice));

            std::vector<int32_t> ton(size_t(4 * nd4), 0), toff(size_t(4 * nd4), 0);
            std::vector<float> pon(size_t(4 * nd4), 0.0f), poff(size_t(4 * nd4), 0.0f);
            if (!b_on.draft_batch(land_on, reqs, 4, ton.data(), pon.data(), nd4, err, nd4) ||
                !b_off.draft_batch(land_off, reqs, 4, toff.data(), poff.data(), nd4, err, nd4)) {
                std::printf("FAIL %s rd=%d draft_batch(4x4): %s\n", cname, rd, err.c_str());
                return cbad + 1;
            }
            for (int i = 0; i < 4; ++i) {
                std::vector<int32_t> rt(size_t(nd_solo), 0);
                std::vector<float> rp(size_t(nd_solo), 0.0f);
                Buffer dtap(std::max<size_t>(ref_taps[size_t(i)].size(), 1u) * 4u);
                if (!ref_taps[size_t(i)].empty())
                    dtap.put(ref_taps[size_t(i)].data(), ref_taps[size_t(i)].size() * 4u);
                if (!refs[size_t(i)].draft(ref_taps[size_t(i)].empty() ? nullptr : dtap.as(),
                                           r_nnew[rd][i], pos[i], r_anc[rd][i],
                                           rt.data(), rp.data(), err)) {
                    std::printf("FAIL %s rd=%d ref[%d].draft: %s\n", cname, rd, i, err.c_str());
                    return cbad + 1;
                }
                pos[i] += r_nnew[rd][i];
                for (int j = 0; j < nd4; ++j) {
                    const size_t idx = size_t(i * nd4 + j);
                    const float pe_g = std::fabs(pon[idx] - poff[idx]);
                    const float pe_r = std::fabs(pon[idx] - rp[size_t(j)]);
                    max_perr = std::max({max_perr, pe_g, pe_r});
                    if (ton[idx] != toff[idx] || ton[idx] != rt[size_t(j)]) {
                        ++tok_mismatch;
                        ++cbad;
                        if (tok_mismatch <= 8) {
                            std::printf("  MISMATCH %s rd=%d req=%d j=%d on=%d off=%d ref=%d (p=%.5f/%.5f/%.5f)\n",
                                        cname, rd, i, j, ton[idx], toff[idx], rt[size_t(j)],
                                        pon[idx], poff[idx], rp[size_t(j)]);
                        }
                    }
                    if (!std::isfinite(pon[idx]) || pe_g > 1e-5f || pe_r > 2e-3f) ++cbad;
                    if (!std::binary_search(curated_vocab.begin(), curated_vocab.end(), ton[idx])) {
                        std::printf("  OOV %s rd=%d tok=%d\n", cname, rd, ton[idx]);
                        ++cbad;
                    }
                }
            }
        }

        // Mini-tree parity (4 reqs, tree_m=5, max_width=2, graph ON vs OFF)
        {
            DFlash2Drafter::BatchSlotReq mt_reqs[4]{};
            for (int i = 0; i < 4; ++i) mt_reqs[i] = {i + 1, 0, 0, pos[i], r_anc[1][i]};
            std::vector<int32_t> mt_on(size_t(4 * nd4), 0), mt_off(size_t(4 * nd4), 0);
            std::vector<float> mp_on(size_t(4 * nd4), 0.0f), mp_off(size_t(4 * nd4), 0.0f);
            int cnt_on[4]{}, cnt_off[4]{};
            p::PolyTreeSpec tr_on[4]{}, tr_off[4]{};
            if (!b_on.draft_batch_mini_tree(nullptr, mt_reqs, 4, 5, 2, 1.0f, 0.9f,
                                            mt_on.data(), mp_on.data(), nd4, cnt_on, tr_on, err, nd4) ||
                !b_off.draft_batch_mini_tree(nullptr, mt_reqs, 4, 5, 2, 1.0f, 0.9f,
                                             mt_off.data(), mp_off.data(), nd4, cnt_off, tr_off, err, nd4)) {
                std::printf("FAIL %s draft_batch_mini_tree: %s\n", cname, err.c_str());
                ++cbad;
            } else {
                for (int i = 0; i < 4; ++i) {
                    if (cnt_on[i] != cnt_off[i] || tr_on[i].n < 2 || tr_on[i].n > 5 ||
                        std::memcmp(&tr_on[i], &tr_off[i], sizeof(p::PolyTreeSpec)) != 0) {
                        std::printf("FAIL %s mini_tree spec mismatch req=%d\n", cname, i);
                        ++cbad;
                    }
                    for (int j = 0; j < tr_on[i].n - 1; ++j) {
                        const size_t idx = size_t(i * nd4 + j);
                        const float pe = std::fabs(mp_on[idx] - mp_off[idx]);
                        max_perr = std::max(max_perr, pe);
                        if (mt_on[idx] != mt_off[idx] || !std::isfinite(mp_on[idx]) || pe > 1e-5f ||
                            !std::binary_search(curated_vocab.begin(), curated_vocab.end(), mt_on[idx])) {
                            std::printf("FAIL %s mini_tree tok/prob mismatch req=%d j=%d\n", cname, i, j);
                            ++cbad;
                        }
                    }
                }
            }
        }

        // Small-D check (n_reqs=1, nd=2 -> D=2 < 4) + dense_a10=0 fallback on compact raw Q6_K head
        {
            DFlash2Drafter::BatchSlotReq r1{1, 0, 0, pos[0], 311};
            std::vector<int32_t> t1_on(2, 0), t1_off(2, 0), rt_solo(size_t(nd_solo), 0);
            std::vector<float> p1_on(2, 0.0f), p1_off(2, 0.0f), rp_solo(size_t(nd_solo), 0.0f);
            // When compact raw Q6_K head does not fit D=2 (requires rows >= 4), b_on/b_off intentionally fall
            // back to native_mmvq (Q8_1 activations), whereas solo refs[0].draft() runs nd_solo=7 >= 4 and
            // would take FP16 dense_a10 head. Match refs[0]'s head path to native_mmvq (leaving df2_a10 FFN
            // untouched) so the parity comparison is apples-to-apples.
            const bool match_mmvq_head =
                !enable_tile_q6k_n8 && enable_dense_a10 && !p::metal_dense_a10_head_fits(14, N, n_dvocab, 2);
            const bool batch_ok =
                b_on.draft_batch(nullptr, &r1, 1, t1_on.data(), p1_on.data(), 2, err, 2) &&
                b_off.draft_batch(nullptr, &r1, 1, t1_off.data(), p1_off.data(), 2, err, 2);
            bool solo_ok = false;
            if (batch_ok) {
                if (match_mmvq_head) p::metal_dense_a10_set_override(0);
                solo_ok = refs[0].draft(nullptr, 0, pos[0], 311, rt_solo.data(), rp_solo.data(), err);
                if (match_mmvq_head) p::metal_dense_a10_set_override(enable_dense_a10 ? 1 : 0);
            }
            if (!batch_ok || !solo_ok) {
                std::printf("FAIL %s small-D(1x2): %s\n", cname, err.c_str());
                ++cbad;
            } else {
                for (int j = 0; j < 2; ++j) {
                    const float pe_g = std::fabs(p1_on[size_t(j)] - p1_off[size_t(j)]);
                    const float pe_r = std::fabs(p1_on[size_t(j)] - rp_solo[size_t(j)]);
                    max_perr = std::max({max_perr, pe_g, pe_r});
                    if (t1_on[size_t(j)] != t1_off[size_t(j)] || t1_on[size_t(j)] != rt_solo[size_t(j)] ||
                        !std::isfinite(p1_on[size_t(j)]) || pe_g > 1e-5f || pe_r > 5e-3f) {
                        std::printf("  FAIL %s small-D(1x2) j=%d on=%d(%.5f) off=%d(%.5f) ref=%d(%.5f) pe_g=%.3e pe_r=%.3e\n",
                                    cname, j, t1_on[size_t(j)], p1_on[size_t(j)],
                                    t1_off[size_t(j)], p1_off[size_t(j)],
                                    rt_solo[size_t(j)], rp_solo[size_t(j)], pe_g, pe_r);
                        if (t1_on[size_t(j)] != t1_off[size_t(j)] || t1_on[size_t(j)] != rt_solo[size_t(j)]) {
                            ++tok_mismatch;
                        }
                        ++cbad;
                    }
                }
            }

            if (test_dense_fallback) {
                // Disable dense_a10 AFTER bind_head(compact raw Q6_K): forces !a10_head fallback onto native_mmvq
                // and verifies BatchGraphKey::dense_a10 recapture!
                p::metal_dense_a10_set_override(0);
                DFlash2Drafter ref_fb;
                if (!setup_drafter(ref_fb, wq, false, "q6k_compact_fallback_ref") ||
                    !ref_fb.context(d_pref.as(), pref_len, 0, err)) {
                    ++cbad;
                } else {
                    // Sync ref_fb slot to slot 1's exact context via fresh reset on slot 1 + pref_len
                    b_on.reset_slot(1);
                    if (!b_on.copy_slot(0, 1, err)) {
                        ++cbad;
                    } else {
                        DFlash2Drafter::BatchSlotReq rfb{1, 0, 0, pref_len, 409};
                        const double cap_before = b_on.ms_capture;
                        std::vector<int32_t> tfb(2, 0), rtf(size_t(nd_solo), 0);
                        std::vector<float> pfb(2, 0.0f), rpf(size_t(nd_solo), 0.0f);
                        if (!b_on.draft_batch(nullptr, &rfb, 1, tfb.data(), pfb.data(), 2, err, 2) ||
                            !ref_fb.draft(nullptr, 0, pref_len, 409, rtf.data(), rpf.data(), err)) {
                            std::printf("FAIL %s dense_a10=0 fallback: %s\n", cname, err.c_str());
                            ++cbad;
                        } else {
                            if (b_on.ms_capture <= cap_before) {
                                std::printf("FAIL %s expected BatchGraphKey::dense_a10 recapture\n", cname);
                                ++cbad;
                            }
                            for (int j = 0; j < 2; ++j) {
                                const float pe = std::fabs(pfb[size_t(j)] - rpf[size_t(j)]);
                                max_perr = std::max(max_perr, pe);
                                if (tfb[size_t(j)] != rtf[size_t(j)] || !std::isfinite(pfb[size_t(j)]) || pe > 5e-3f) {
                                    std::printf("FAIL %s dense_a10=0 fallback j=%d got=%d(%.5f) ref=%d(%.5f)\n",
                                                cname, j, tfb[size_t(j)], pfb[size_t(j)], rtf[size_t(j)], rpf[size_t(j)]);
                                    ++cbad;
                                }
                            }
                        }
                    }
                }
                p::metal_dense_a10_set_override(enable_dense_a10 ? 1 : 0);
            }
        }

        std::printf("[%s] Q6_K compact head (N=%d, dvocab=%d) %s: tok_mismatch=%d max_perr=%.2e bad=%d\n",
                    cbad == 0 ? "PASS" : "FAIL", N, n_dvocab, cname, tok_mismatch, max_perr, cbad);
        return cbad;
    };

    if (has_dense_a10) {
        bad += verify_batch_vs_solo("compact_q6k_head_only", DFlash2Drafter::WeightQuant::kBF16,
                                    /*dense_a10=*/true, /*df2_a10=*/false,
                                    /*tile_q6k_n8=*/false, /*test_dense_fallback=*/false);
        bad += verify_batch_vs_solo("compact_q6k_a10_v2", DFlash2Drafter::WeightQuant::kQ8_0,
                                    /*dense_a10=*/true, /*df2_a10=*/true,
                                    /*tile_q6k_n8=*/false, /*test_dense_fallback=*/true);
    } else {
        std::printf("[SKIP] Q6_K compact head Case 1 (compact raw Q6_K requires Apple10 dense_a10)\n");
    }
    if (has_tile_q6k_n8) {
        bad += verify_batch_vs_solo("tile_q6k_n8_head_only", DFlash2Drafter::WeightQuant::kBF16,
                                    /*dense_a10=*/has_dense_a10, /*df2_a10=*/false,
                                    /*tile_q6k_n8=*/true, /*test_dense_fallback=*/false);
        bad += verify_batch_vs_solo("tile_q6k_n8_pad4104", DFlash2Drafter::WeightQuant::kQ8_0,
                                    /*dense_a10=*/has_dense_a10, /*df2_a10=*/has_dense_a10,
                                    /*tile_q6k_n8=*/true, /*test_dense_fallback=*/false);
    } else {
        std::printf("[SKIP] Q6_K compact head Case 2 (tile_q6k_n8_pad4104 requires Apple9+ TileQ6K_N8)\n");
    }

    return bad;
}

int test_dflash2_step_r64_batch16(const std::string& model_dir) {
    using p::DFlash2Drafter;
    if (!p::metal_planar_pack_a10_available() ||
        p::metal_detail::hw_topo().host_ram_bytes < (uint64_t(96) << 30)) {
        std::printf("SKIP dflash2_step_r64_batch16 (requires Apple10 and >= 96 GiB RAM)\n");
        return 0;
    }

    struct OverrideGuard {
        OverrideGuard() {
            p::metal_step_r64_set_override(0);
            p::metal_step_r256_set_override(0);
            p::metal_batch_mini_tree_set_override(0);
        }
        ~OverrideGuard() {
            p::metal_batch_mini_tree_set_override(-1);
            p::metal_step_r256_set_override(-1);
            p::metal_step_r64_set_override(-1);
        }
    } r64_guard;

    ScopedEnv ec0("STRATA_METAL_DF2_BATCH_EARLY_COMMIT", "0");
    ScopedEnv ab1("STRATA_METAL_DF2_ATTN_BATCH", "1");
    ScopedEnv kv1("STRATA_POLY_DF2_KV_FP16", "1");

    int bad = 0;
    constexpr int N = 512, V = 256, TAP_N = 2 * N;
    constexpr int kSlots = 16;
    auto h_embed = rand_f32(size_t(V) * N, 8801u, 0.4f);
    auto h_head = rand_f32(size_t(V) * N, 8802u, 0.3f);
    Buffer d_embed(h_embed), d_head(h_head);

    auto setup = [&](DFlash2Drafter& d) -> bool {
        DFlash2Drafter::LoadOptions opts;
        opts.quant = DFlash2Drafter::WeightQuant::kBF16;
        std::string err;
        if (!d.load(model_dir, 0, err, opts)) {
            std::printf("FAIL step_r64_batch16 load: %s\n", err.c_str());
            return false;
        }
        d.set_graphs_enabled(true);
        return d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) &&
               d.bind_head(d_head.ptr, p::kTypeF32, V, {}, err) &&
               d.prepare(nullptr, err);
    };

    DFlash2Drafter d, d_ref;
    if (!setup(d) || !setup(d_ref)) return 1;

    std::string err;
    const int nd = d.block_size() - 1;
    int64_t pos[kSlots] = {};
    auto h_seed = rand_f32(size_t(12) * TAP_N, 8810u, 0.5f);
    Buffer d_seed(h_seed);
    if (!d.context_slot(0, d_seed.as(), 12, 0, err) ||
        !d_ref.context_slot(0, d_seed.as(), 12, 0, err)) {
        std::printf("FAIL step_r64_batch16 seed 0: %s\n", err.c_str());
        return 1;
    }
    pos[0] = 12;
    for (int i = 1; i < kSlots; ++i) {
        if (!d.copy_slot(0, i, err) || !d_ref.copy_slot(0, i, err)) {
            std::printf("FAIL step_r64_batch16 copy_slot %d: %s\n", i, err.c_str());
            return 1;
        }
        pos[i] = 12;
    }

    // 1) Start with override(0): landing=32, cap_reqs=8; confirm n_reqs=9 is rejected.
    if (d.batch_landing_rows() != 32) {
        std::printf("FAIL step_r64_batch16 expected landing_rows=32 when off, got %d\n", d.batch_landing_rows());
        ++bad;
    }
    float* land32 = d.batch_landing(err);
    if (!land32) {
        std::printf("FAIL step_r64_batch16 batch_landing(32): %s\n", err.c_str());
        return 1;
    }
    const uint64_t vram_off = d.vram_bytes();
    float max_perr = 0.0f;
    int tok_mm = 0;

    auto run_round = [&](const char* rname, const std::vector<int>& slots, const std::vector<int>& n_new,
                         float* land_dev, uint32_t seed) -> bool {
        const int n_reqs = int(slots.size());
        const int land_rows = d.batch_landing_rows();
        std::vector<float> h_land(size_t(land_rows) * TAP_N, 0.0f);
        std::vector<std::vector<float>> slot_taps(static_cast<size_t>(n_reqs));
        DFlash2Drafter::BatchSlotReq reqs[kSlots]{};
        int off = 0;
        for (int i = 0; i < n_reqs; ++i) {
            const int sl = slots[size_t(i)];
            const int nn = n_new[size_t(i)];
            const int32_t anc = 11 + int((seed + uint32_t(i * 31)) % 200u);
            reqs[i] = {sl, off, nn, pos[sl], anc};
            if (nn > 0) {
                slot_taps[size_t(i)] = rand_f32(size_t(nn) * TAP_N, seed + uint32_t(i * 47), 0.5f);
                std::memcpy(h_land.data() + size_t(off) * TAP_N, slot_taps[size_t(i)].data(),
                            slot_taps[size_t(i)].size() * sizeof(float));
                off += nn;
            }
        }
        ck(g::memcpy_sync(land_dev, h_land.data(), h_land.size() * sizeof(float), g::kHostToDevice));

        std::vector<int32_t> got_t(size_t(n_reqs * nd), -1);
        std::vector<float> got_p(size_t(n_reqs * nd), -1.0f);
        if (!d.draft_batch(land_dev, reqs, n_reqs, got_t.data(), got_p.data(), nd, err)) {
            std::printf("FAIL step_r64_batch16(%s) draft_batch: %s\n", rname, err.c_str());
            return false;
        }
        for (int i = 0; i < n_reqs; ++i) {
            const int sl = slots[size_t(i)];
            const int nn = n_new[size_t(i)];
            std::vector<int32_t> ref_t(static_cast<size_t>(nd), -1);
            std::vector<float> ref_p(static_cast<size_t>(nd), -1.0f);
            std::unique_ptr<Buffer> d_tp;
            if (nn > 0) d_tp = std::make_unique<Buffer>(slot_taps[size_t(i)]);
            if (!d_ref.draft_slot(sl, d_tp ? d_tp->as() : nullptr, nn, pos[sl], reqs[i].anchor,
                                  ref_t.data(), ref_p.data(), err)) {
                std::printf("FAIL step_r64_batch16(%s) ref draft_slot(%d): %s\n", rname, sl, err.c_str());
                return false;
            }
            pos[sl] += nn;
            for (int j = 0; j < nd; ++j) {
                const int32_t gt = got_t[size_t(i * nd + j)];
                const int32_t rt = ref_t[size_t(j)];
                const float gp = got_p[size_t(i * nd + j)];
                const float rp = ref_p[size_t(j)];
                if (gt != rt) ++tok_mm;
                max_perr = std::max(max_perr, std::fabs(gp - rp));
            }
        }
        return true;
    };

    const std::vector<int> slots8 = {0, 1, 2, 3, 4, 5, 6, 7};
    if (!run_round("off_n8_ctx16", slots8, {2, 2, 2, 2, 2, 2, 2, 2}, land32, 8820u)) return 1;
    {
        DFlash2Drafter::BatchSlotReq bad_reqs[9]{};
        for (int i = 0; i < 9; ++i) bad_reqs[i] = {i, 0, 0, pos[i], 15};
        std::vector<int32_t> bt(size_t(9 * nd), -1);
        std::vector<float> bp(size_t(9 * nd), -1.0f);
        if (d.draft_batch(land32, bad_reqs, 9, bt.data(), bp.data(), nd, err)) {
            std::printf("FAIL step_r64_batch16 override(0) accepted n_reqs=9\n");
            ++bad;
        }
    }

    // 2) Flip override(1): landing upgrades 32 -> 64, BatchWork grows 8 -> 16 & 32 -> 64,
    //    and BatchGraphKey::step_r64 isolates the n_reqs=8 graph key cleanly.
    p::metal_step_r64_set_override(1);
    if (d.batch_landing_rows() != 64) {
        std::printf("FAIL step_r64_batch16 expected landing_rows=64 when on, got %d\n", d.batch_landing_rows());
        ++bad;
    }
    float* land64 = d.batch_landing(err);
    if (!land64 || d.vram_bytes() <= vram_off) {
        std::printf("FAIL step_r64_batch16 landing upgrade (%llu -> %llu): %s\n",
                    (unsigned long long) vram_off, (unsigned long long) d.vram_bytes(), err.c_str());
        return 1;
    }

    const std::vector<int> slots9 = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<int> slots16 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    if (!run_round("on_n8_key_toggle", slots8, {2, 2, 2, 2, 2, 2, 2, 2}, land64, 8830u)) return 1;
    if (!run_round("on_n9_ctx33", slots9, {4, 4, 4, 4, 4, 4, 3, 3, 3}, land64, 8840u)) return 1;
    if (!run_round("on_n16_ctx64", slots16, std::vector<int>(16, 4), land64, 8850u)) return 1;
    if (!run_round("on_n16_ctx0", slots16, std::vector<int>(16, 0), land64, 8860u)) return 1;

    if (tok_mm > 0 || max_perr > 1e-4f) ++bad;
    std::printf("[%s] DFlash2 STRATA_METAL_STEP_R64=1 batch16 (n=8 toggle, n=9/ctx=33, n=16/ctx=64, ctx=0): "
                "tok_mm=%d max_perr=%.2e bad=%d\n",
                bad == 0 ? "PASS" : "FAIL", tok_mm, max_perr, bad);
    return bad;
}

int test_dflash2_step_r256_batch64(g::Stream s, const std::string& model_dir) {
    using p::DFlash2Drafter;
    if (!p::metal_planar_pack_a10_available() ||
        p::metal_detail::hw_topo().host_ram_bytes < (uint64_t(96) << 30)) {
        std::printf("SKIP dflash2_step_r256_batch64 (requires Apple10 and >= 96 GiB RAM)\n");
        return 0;
    }

    struct OverrideGuard {
        OverrideGuard() {
            p::metal_step_r64_set_override(0);
            p::metal_step_r256_set_override(0);
            p::metal_batch_mini_tree_set_override(0);
            p::metal_df2_causal_trim_blk_set_override(0);
        }
        ~OverrideGuard() {
            p::metal_df2_causal_trim_blk_set_override(-1);
            p::metal_batch_mini_tree_set_override(-1);
            p::metal_step_r256_set_override(-1);
            p::metal_step_r64_set_override(-1);
        }
    } r256_guard;

    ScopedEnv ec0("STRATA_METAL_DF2_BATCH_EARLY_COMMIT", "0");
    ScopedEnv ab1("STRATA_METAL_DF2_ATTN_BATCH", "1");
    ScopedEnv kv1("STRATA_POLY_DF2_KV_FP16", "1");

    int bad = 0;
    constexpr int N = 512, V = 256, TAP_N = 2 * N;
    constexpr int kSlots = 64;
    constexpr int kTestNd = 3;
    auto h_embed = rand_f32(size_t(V) * N, 9901u, 0.4f);
    auto h_head = rand_f32(size_t(V) * N, 9902u, 0.3f);
    Buffer d_embed(h_embed), d_head(h_head);

    auto setup = [&](DFlash2Drafter& d) -> bool {
        DFlash2Drafter::LoadOptions opts;
        opts.quant = DFlash2Drafter::WeightQuant::kBF16;
        std::string err;
        if (!d.load(model_dir, 0, err, opts)) {
            std::printf("FAIL step_r256_batch64 load: %s\n", err.c_str());
            return false;
        }
        d.set_graphs_enabled(true);
        return d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) &&
               d.bind_head(d_head.ptr, p::kTypeF32, V, {}, err) &&
               d.prepare(nullptr, err);
    };

    DFlash2Drafter d, d_ref;
    if (!setup(d) || !setup(d_ref)) return 1;

    std::string err;
    const int nd_ref = d.block_size() - 1;
    if (nd_ref < kTestNd) {
        std::printf("FAIL step_r256_batch64 block_size()-1=%d < %d\n", nd_ref, kTestNd);
        return 1;
    }
    int64_t pos[kSlots] = {};
    auto h_seed = rand_f32(size_t(12) * TAP_N, 9910u, 0.5f);
    Buffer d_seed(h_seed);
    if (!d.context_slot(0, d_seed.as(), 12, 0, err) ||
        !d_ref.context_slot(0, d_seed.as(), 12, 0, err)) {
        std::printf("FAIL step_r256_batch64 seed 0: %s\n", err.c_str());
        return 1;
    }
    pos[0] = 12;
    for (int i = 1; i < kSlots; ++i) {
        if (!d.copy_slot(0, i, err) || !d_ref.copy_slot(0, i, err)) {
            std::printf("FAIL step_r256_batch64 copy_slot %d: %s\n", i, err.c_str());
            return 1;
        }
        pos[i] = 12;
    }

    // 1) Start with both overrides at 0: landing=32, cap_reqs=8; confirm n_reqs=9 is rejected.
    if (d.batch_landing_rows() != 32) {
        std::printf("FAIL step_r256_batch64 expected landing_rows=32 when off, got %d\n", d.batch_landing_rows());
        ++bad;
    }
    float* land32 = d.batch_landing(err);
    if (!land32) {
        std::printf("FAIL step_r256_batch64 batch_landing(32): %s\n", err.c_str());
        return 1;
    }
    const uint64_t vram_off = d.vram_bytes();
    float max_perr = 0.0f;
    int tok_mm = 0;

    auto run_round = [&](const char* rname, const std::vector<int>& slots, const std::vector<int>& n_new,
                         float* land_dev, uint32_t seed, int nd_use = kTestNd) -> bool {
        const int n_reqs = int(slots.size());
        const int land_rows = d.batch_landing_rows();
        std::vector<float> h_land(size_t(land_rows) * TAP_N, 0.0f);
        std::vector<std::vector<float>> slot_taps(static_cast<size_t>(n_reqs));
        DFlash2Drafter::BatchSlotReq reqs[kSlots]{};
        int off = 0;
        for (int i = 0; i < n_reqs; ++i) {
            const int sl = slots[size_t(i)];
            const int nn = n_new[size_t(i)];
            const int32_t anc = 11 + int((seed + uint32_t(i * 31)) % 200u);
            reqs[i] = {sl, off, nn, pos[sl], anc};
            if (nn > 0) {
                slot_taps[size_t(i)] = rand_f32(size_t(nn) * TAP_N, seed + uint32_t(i * 47), 0.5f);
                std::memcpy(h_land.data() + size_t(off) * TAP_N, slot_taps[size_t(i)].data(),
                            slot_taps[size_t(i)].size() * sizeof(float));
                off += nn;
            }
        }
        ck(g::memcpy_sync(land_dev, h_land.data(), h_land.size() * sizeof(float), g::kHostToDevice));

        std::vector<int32_t> got_t(size_t(n_reqs * nd_use), -1);
        std::vector<float> got_p(size_t(n_reqs * nd_use), -1.0f);
        if (!d.draft_batch(land_dev, reqs, n_reqs, got_t.data(), got_p.data(), nd_use, err, nd_use)) {
            std::printf("FAIL step_r256_batch64(%s) draft_batch: %s\n", rname, err.c_str());
            return false;
        }
        for (int i = 0; i < n_reqs; ++i) {
            const int sl = slots[size_t(i)];
            const int nn = n_new[size_t(i)];
            std::vector<int32_t> ref_t(static_cast<size_t>(nd_ref), -1);
            std::vector<float> ref_p(static_cast<size_t>(nd_ref), -1.0f);
            std::unique_ptr<Buffer> d_tp;
            if (nn > 0) d_tp = std::make_unique<Buffer>(slot_taps[size_t(i)]);
            if (!d_ref.draft_slot(sl, d_tp ? d_tp->as() : nullptr, nn, pos[sl], reqs[i].anchor,
                                  ref_t.data(), ref_p.data(), err)) {
                std::printf("FAIL step_r256_batch64(%s) ref draft_slot(%d): %s\n", rname, sl, err.c_str());
                return false;
            }
            pos[sl] += nn;
            for (int j = 0; j < nd_use; ++j) {
                const int32_t gt = got_t[size_t(i * nd_use + j)];
                const int32_t rt = ref_t[size_t(j)];
                const float gp = got_p[size_t(i * nd_use + j)];
                const float rp = ref_p[size_t(j)];
                if (gt != rt) ++tok_mm;
                max_perr = std::max(max_perr, std::fabs(gp - rp));
            }
        }
        return true;
    };

    const std::vector<int> slots8 = {0, 1, 2, 3, 4, 5, 6, 7};
    if (!run_round("off_n8_ctx16", slots8, {2, 2, 2, 2, 2, 2, 2, 2}, land32, 9920u)) return 1;
    {
        DFlash2Drafter::BatchSlotReq bad_reqs[9]{};
        for (int i = 0; i < 9; ++i) bad_reqs[i] = {i, 0, 0, pos[i], 15};
        std::vector<int32_t> bt(size_t(9 * kTestNd), -1);
        std::vector<float> bp(size_t(9 * kTestNd), -1.0f);
        if (d.draft_batch(land32, bad_reqs, 9, bt.data(), bp.data(), kTestNd, err, kTestNd)) {
            std::printf("FAIL step_r256_batch64 override(0,0) accepted n_reqs=9\n");
            ++bad;
        }
    }

    // 2) Flip r256 override(1) while keeping r64 override(0): landing upgrades 32 -> 256,
    //    BatchWork grows 8 -> 64 & 32 -> 256, and BatchGraphKey::step_r256 isolates the n_reqs=8 graph key.
    p::metal_step_r256_set_override(1);
    if (d.batch_landing_rows() != 256) {
        std::printf("FAIL step_r256_batch64 expected landing_rows=256 when on, got %d\n", d.batch_landing_rows());
        ++bad;
    }
    float* land256 = d.batch_landing(err);
    if (!land256 || d.vram_bytes() <= vram_off) {
        std::printf("FAIL step_r256_batch64 landing upgrade (%llu -> %llu): %s\n",
                    (unsigned long long) vram_off, (unsigned long long) d.vram_bytes(), err.c_str());
        return 1;
    }

    std::vector<int> slots17(17), slots32(32), slots64(64);
    for (int i = 0; i < 17; ++i) slots17[size_t(i)] = i;
    for (int i = 0; i < 32; ++i) slots32[size_t(i)] = i;
    for (int i = 0; i < 64; ++i) slots64[size_t(i)] = i;
    if (!run_round("on_n8_key_toggle", slots8, {2, 2, 2, 2, 2, 2, 2, 2}, land256, 9930u)) return 1;
    if (!run_round("on_n17_ctx68", slots17, std::vector<int>(17, 4), land256, 9940u)) return 1;
    if (!run_round("on_n32_ctx128", slots32, std::vector<int>(32, 4), land256, 9950u)) return 1;
    if (!run_round("on_n64_ctx256", slots64, std::vector<int>(64, 4), land256, 9960u)) return 1;
    if (!run_round("on_n64_ctx0", slots64, std::vector<int>(64, 0), land256, 9970u)) return 1;
    // D = 64 * 7 = 448 > 256 exercises the 2-iteration head_tile_step=256 loop.
    if (!run_round("on_n64_ctx0_nd7", slots64, std::vector<int>(64, 0), land256, 9980u, nd_ref)) return 1;
    // Async commit_batch_after at n_reqs=64, total_ctx=256 (early_commit path).
    {
        g::Event ev_tap = nullptr;
        ck(g::event_create(&ev_tap));
        struct EventGuard {
            g::Event ev;
            ~EventGuard() {
                if (ev) (void) g::event_destroy(ev);
            }
        } ev_guard{ev_tap};

        std::vector<float> h_spec(size_t(256) * TAP_N, 0.0f);
        std::vector<std::vector<float>> slot_spec(kSlots);
        DFlash2Drafter::BatchSlotReq spec_reqs[kSlots]{};
        DFlash2Drafter::BatchSlotReq draft_reqs[kSlots]{};
        for (int i = 0; i < kSlots; ++i) {
            slot_spec[size_t(i)] = rand_f32(size_t(4) * TAP_N, 9990u + uint32_t(i * 19), 0.5f);
            std::memcpy(h_spec.data() + size_t(i * 4) * TAP_N, slot_spec[size_t(i)].data(),
                        slot_spec[size_t(i)].size() * sizeof(float));
            spec_reqs[i] = {i, i * 4, 4, pos[i], 0};
            const int32_t anc = 29 + int((9990u + uint32_t(i * 31)) % 200u);
            draft_reqs[i] = {i, 0, 0, pos[i] + 4, anc};
        }
        Buffer d_src(h_spec);
        ck(g::memcpy_async(land256, d_src.ptr, h_spec.size() * sizeof(float), g::kDeviceToDevice, s));
        ck(g::metal::submit(s));
        ck(g::event_record(ev_tap, s));

        if (!d.commit_batch_after(ev_tap, land256, spec_reqs, kSlots, err)) {
            std::printf("FAIL step_r256_batch64(early_commit_n64_ctx256) commit_batch_after: %s\n", err.c_str());
            return 1;
        }
        ck(g::stream_synchronize(s));

        std::vector<int32_t> got_t(size_t(kSlots * kTestNd), -1);
        std::vector<float> got_p(size_t(kSlots * kTestNd), -1.0f);
        if (!d.draft_batch(land256, draft_reqs, kSlots, got_t.data(), got_p.data(), kTestNd, err, kTestNd)) {
            std::printf("FAIL step_r256_batch64(early_commit_n64_ctx256) draft_batch: %s\n", err.c_str());
            return 1;
        }
        for (int i = 0; i < kSlots; ++i) {
            std::vector<int32_t> ref_t(static_cast<size_t>(nd_ref), -1);
            std::vector<float> ref_p(static_cast<size_t>(nd_ref), -1.0f);
            Buffer d_tp(slot_spec[size_t(i)]);
            if (!d_ref.draft_slot(i, d_tp.as(), 4, pos[i], draft_reqs[i].anchor,
                                  ref_t.data(), ref_p.data(), err)) {
                std::printf("FAIL step_r256_batch64(early_commit_n64_ctx256) ref draft_slot(%d): %s\n", i, err.c_str());
                return 1;
            }
            pos[i] += 4;
            for (int j = 0; j < kTestNd; ++j) {
                const int32_t gt = got_t[size_t(i * kTestNd + j)];
                const int32_t rt = ref_t[size_t(j)];
                const float gp = got_p[size_t(i * kTestNd + j)];
                const float rp = ref_p[size_t(j)];
                if (gt != rt) ++tok_mm;
                max_perr = std::max(max_perr, std::fabs(gp - rp));
            }
        }
    }
    {
        DFlash2Drafter::BatchSlotReq bad_reqs[65]{};
        for (int i = 0; i < 65; ++i) bad_reqs[i] = {i, 0, 0, 12, 15};
        std::vector<int32_t> bt(size_t(65 * kTestNd), -1);
        std::vector<float> bp(size_t(65 * kTestNd), -1.0f);
        if (d.draft_batch(land256, bad_reqs, 65, bt.data(), bp.data(), kTestNd, err, kTestNd)) {
            std::printf("FAIL step_r256_batch64 override(0,1) accepted n_reqs=65\n");
            ++bad;
        }
    }

    if (tok_mm > 0 || max_perr > 1e-4f) ++bad;
    std::printf("[%s] DFlash2 STRATA_METAL_STEP_R256=1 batch64 (n=8 toggle, n=17/ctx=68, n=32/ctx=128, n=64/ctx=256, ctx=0, nd=7, early_commit=1): "
                "tok_mm=%d max_perr=%.2e bad=%d\n",
                bad == 0 ? "PASS" : "FAIL", tok_mm, max_perr, bad);
    return bad;
}

// ============================================================================
// 14. Step-Verify GDN Adjoint (STRATA_METAL_GDN_STEP_ADJOINT):
//     Policy / eligibility guard truth table + non-Apple10 fail-closed 0-alloc
//     + live Metal GPU parity for linear (B=16, B=28) and branching mini-tree
//     (M={4,4,4,4}, M={7,8,6,7}, 2 branch nodes, depth up to 6) in FP32 & BF16,
//     plus commit staging and q4_gdn_commit_all_layers_seqs[_path] round-trip.
// ============================================================================

int test_gdn_step_adjoint_policy_and_parity(g::Stream s) {
    namespace md = p::metal_detail;
    int bad = 0;
    auto check = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("  FAIL gdn_step_adjoint: %s\n", msg);
            ++bad;
        }
    };

    const md::MetalHwTopo orig_topo = md::hw_topo();
    const bool prev_opt = g::metal::optimize();
    struct RestoreGuard {
        bool prev_opt;
        ~RestoreGuard() {
            p::set_gdn_step_adjoint_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
            p::metal_dense_a10_set_override(-1);
            p::metal_gdn_a10_set_override(-1);
            p::metal_gdn_a10_set_seqs_adjoint_override(-1);
            g::metal::set_optimize(prev_opt);
        }
    } guard{prev_opt};

    // --- 14a. Env parser, default OFF, and test override rollback ---
    check(!p::parse_gdn_step_adjoint_env(nullptr), "parse(nullptr) must be false");
    check(!p::parse_gdn_step_adjoint_env(""), "parse(\"\") must be false");
    for (const char* neg : {"0", "false", "FALSE", "off", "OFF", "no", "yes", "YES", "2", "auto", " 1", "1 ", "true1", "onx"}) {
        if (p::parse_gdn_step_adjoint_env(neg)) {
            std::printf("  FAIL gdn_step_adjoint: parse(\"%s\") expected false\n", neg);
            ++bad;
        }
    }
    for (const char* pos : {"1", "true", "TRUE", "True", "TrUe", "on", "ON", "On", "oN"}) {
        if (!p::parse_gdn_step_adjoint_env(pos)) {
            std::printf("  FAIL gdn_step_adjoint: parse(\"%s\") expected true\n", pos);
            ++bad;
        }
    }

    const int env_tri = md::parse_optional_bool_env("STRATA_METAL_GDN_STEP_ADJOINT");
    const bool expect_active = (env_tri >= 0) ? (env_tri != 0) : md::metal_tier_defaults_now().gdn_step_adjoint;
    check(p::gdn_step_adjoint_enabled() == expect_active,
          "initial gdn_step_adjoint_enabled() must match explicit env or tier default");
    if (env_tri < 0) {
        md::set_metal_autotune_override_for_test(0);
        check(!p::gdn_step_adjoint_enabled(), "autotune=0 must roll gdn_step_adjoint_enabled() back to OFF");
        md::set_metal_autotune_override_for_test(-1);
    }
    p::set_gdn_step_adjoint_for_test(1);
    check(p::gdn_step_adjoint_enabled(), "override(1) must enable gdn_step_adjoint_enabled()");
    p::set_gdn_step_adjoint_for_test(0);
    check(!p::gdn_step_adjoint_enabled(), "override(0) must disable gdn_step_adjoint_enabled()");
    p::set_gdn_step_adjoint_for_test(-1);
    check(p::gdn_step_adjoint_enabled() == expect_active, "override(-1) must roll back to env/tier default");

    // --- 14b. Eligibility predicate truth table ---
    check(p::gdn_step_adjoint_wo_eligible(true, true, false, false, true, 1.0f, 4096, 2048, 4096, 2048, true, true),
          "wo_eligible baseline must be true");
    check(!p::gdn_step_adjoint_wo_eligible(false, true, false, false, true, 1.0f, 4096, 2048, 4096, 2048, true, true),
          "metal_optimize=false must reject");
    check(!p::gdn_step_adjoint_wo_eligible(true, false, false, false, true, 1.0f, 4096, 2048, 4096, 2048, true, true),
          "rows_lt_stage=false must reject");
    check(!p::gdn_step_adjoint_wo_eligible(true, true, true, false, true, 1.0f, 4096, 2048, 4096, 2048, true, true),
          "q_wo=true must reject");
    check(!p::gdn_step_adjoint_wo_eligible(true, true, false, true, true, 1.0f, 4096, 2048, 4096, 2048, true, true),
          "dump=true must reject");
    check(!p::gdn_step_adjoint_wo_eligible(true, true, false, false, false, 1.0f, 4096, 2048, 4096, 2048, true, true),
          "wo_valid=false must reject");
    check(!p::gdn_step_adjoint_wo_eligible(true, true, false, false, true, 0.5f, 4096, 2048, 4096, 2048, true, true),
          "wo_scale!=1 must reject");
    check(!p::gdn_step_adjoint_wo_eligible(true, true, false, false, true, 1.0f, 2048, 2048, 4096, 2048, true, true),
          "wo_n_in!=d_inner must reject");
    check(!p::gdn_step_adjoint_wo_eligible(true, true, false, false, true, 1.0f, 4096, 1024, 4096, 2048, true, true),
          "wo_n_out!=n_embd must reject");
    check(!p::gdn_step_adjoint_wo_eligible(true, true, false, false, true, 1.0f, 4096, 2048, 4096, 2048, false, true),
          "dense_fits=false must reject");
    check(!p::gdn_step_adjoint_wo_eligible(true, true, false, false, true, 1.0f, 4096, 2048, 4096, 2048, true, false),
          "seqs_adjoint_enabled=false must reject");

    // --- 14c. Non-Apple10 fail-closed & 0-scratch-alloc check ---
    constexpr int s_dim = 128;
    constexpr int v_heads = 8;
    constexpr int k_heads = 4;
    constexpr int d_inner = v_heads * s_dim;
    constexpr int qk_dim = k_heads * s_dim;
    constexpr int conv_dim = 2 * qk_dim + d_inner;
    constexpr int qg_cols = conv_dim + d_inner;
    constexpr float eps = 1e-6f;

    auto verify_non_a10_blocked = [&](const char* stage, bool require_zero_scratch) {
        g::metal::set_optimize(true);
        p::metal_dense_a10_set_override(1);
        p::metal_gdn_a10_set_override(1);
        p::metal_gdn_a10_set_seqs_adjoint_override(1);
        const size_t gdn_sc_before = md::gdn_a10_scratch_allocated_bytes();
        const size_t dense_sc_before = md::dense_a10_scratch_allocated_bytes();
        if (require_zero_scratch) {
            if (gdn_sc_before != 0 || dense_sc_before != 0) {
                std::printf("  FAIL gdn_step_adjoint (%s): non-Apple10 scratch before=%zu/%zu != 0\n",
                            stage, gdn_sc_before, dense_sc_before);
                ++bad;
            }
        }
        check(!p::metal_gdn_a10_seqs_adjoint_enabled(false), "non-Apple10: seqs_adjoint(FP32) must be false");
        check(!p::metal_gdn_a10_seqs_adjoint_enabled(true), "non-Apple10: seqs_adjoint(BF16) must be false");
        p::Q4GdnRoSeqs dummy_segs{};
        dummy_segs.n = 1;
        dummy_segs.first[0] = 0;
        dummy_segs.rows[0] = 4;
        if (p::metal_gdn_a10_decode_ro_seqs_adjoint(
                nullptr, nullptr, nullptr, dummy_segs, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                s_dim, v_heads, k_heads, 4, eps, s, false) != nullptr) {
            std::printf("  FAIL gdn_step_adjoint (%s): non-Apple10 decode_ro_seqs_adjoint must return nullptr\n", stage);
            ++bad;
        }
        if (md::gdn_a10_scratch_allocated_bytes() != gdn_sc_before ||
            md::dense_a10_scratch_allocated_bytes() != dense_sc_before) {
            std::printf("  FAIL gdn_step_adjoint (%s): non-Apple10 scratch grew (%zu->%zu, %zu->%zu)\n",
                        stage, gdn_sc_before, md::gdn_a10_scratch_allocated_bytes(),
                        dense_sc_before, md::dense_a10_scratch_allocated_bytes());
            ++bad;
        }
    };

    if (!orig_topo.is_apple10) {
        verify_non_a10_blocked("before_override", /*require_zero_scratch=*/true);
    }

    // --- 14d. Live Metal GPU parity (high-level on Apple10; raw poly_a10_gdn_adjoint_seqs_s2 on non-Apple10 M4) ---
    md::MetalHwTopo a10_topo = orig_topo;
    a10_topo.is_apple10 = true;
    a10_topo.gpu_gen = std::max(a10_topo.gpu_gen, 17);
    md::set_hw_topo_override_for_test(&a10_topo);
    g::metal::set_optimize(true);
    p::metal_dense_a10_set_override(1);
    p::metal_gdn_a10_set_override(1);
    p::metal_gdn_a10_set_seqs_adjoint_override(1);

    // On real Apple10, metal_gdn_a10_seqs_adjoint_enabled() is true and exercises metal_gdn_a10_decode_ro_seqs_adjoint
    // directly (including DenseA10Scratch::xh_main & GdnA10Scratch). On non-Apple10 (e.g. Apple9 M4), coop_k4()
    // stays false so metal_dense_a10_enabled() fails closed, and we execute the identical live Metal GPU kernels
    // via metal_detail::gdn_a10_adjoint_seqs_raw into caller-supplied FP16 out_xh & head_done buffers.
    const bool use_high_level = p::metal_gdn_a10_seqs_adjoint_enabled(false) &&
                                p::metal_gdn_a10_seqs_adjoint_enabled(true);
    if (orig_topo.is_apple10) {
        check(use_high_level, "Apple10: metal_gdn_a10_seqs_adjoint_enabled(FP32 & BF16) must be true");
    }

    auto pack_bf16 = [](const std::vector<float>& f) {
        std::vector<uint16_t> b(f.size());
        for (size_t i = 0; i < f.size(); ++i) b[i] = p::gdn_f32_to_bf16_rtne(f[i]);
        return b;
    };
    auto unpack_bf16 = [](const std::vector<uint16_t>& b) {
        std::vector<float> f(b.size());
        for (size_t i = 0; i < b.size(); ++i) {
            const uint32_t u = p::gdn_bf16_to_f32_bits(b[i]);
            std::memcpy(&f[i], &u, 4);
        }
        return f;
    };
    auto pack_path8 = [](const std::vector<int>& path) {
        uint64_t packed = 0;
        for (size_t i = 0; i < path.size() && i < 8; ++i) {
            packed |= (uint64_t(uint8_t(path[i])) << (8u * i));
        }
        return packed;
    };
    auto check_vec = [](const std::vector<float>& got, const std::vector<float>& ref,
                        double rel_l2_tol, double rel_max_tol, double* out_l2 = nullptr,
                        double* out_max = nullptr) -> bool {
        if (got.size() != ref.size()) return false;
        double diff2 = 0.0, ref2 = 0.0, max_abs = 0.0, max_ref = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return false;
            const double d = double(got[i]) - double(ref[i]);
            max_abs = std::max(max_abs, std::fabs(d));
            max_ref = std::max(max_ref, std::fabs(double(ref[i])));
            diff2 += d * d;
            ref2 += double(ref[i]) * double(ref[i]);
        }
        const double rel_l2 = std::sqrt(diff2) / (1e-8 + std::sqrt(ref2));
        const double rel_max = max_abs / (1e-6 + max_ref);
        if (out_l2) *out_l2 = rel_l2;
        if (out_max) *out_max = rel_max;
        return rel_l2 <= rel_l2_tol && rel_max <= rel_max_tol;
    };

    auto run_case = [&](const char* label, const std::vector<int>& seq_rows, bool is_tree, bool state_bf16,
                        int p_tiles, const std::vector<std::vector<int8_t>>& raw_pars,
                        const std::vector<int>& tree_slot_ids,
                        const std::vector<std::vector<int>>& commit_paths, uint32_t seed) -> int {
        int cbad = 0;
        const int n_seqs = int(seq_rows.size());
        int total_rows = 0;
        std::vector<int> firsts(size_t(n_seqs), 0);
        for (int si = 0; si < n_seqs; ++si) {
            firsts[size_t(si)] = total_rows;
            total_rows += seq_rows[size_t(si)];
        }

        const auto qg = rand_f32(size_t(total_rows) * qg_cols, seed + 1u, 0.4f);
        const auto ba = rand_f32(size_t(total_rows) * 2 * v_heads, seed + 2u, 0.5f);
        const auto cw = rand_f32(size_t(conv_dim) * 4, seed + 3u, 0.25f);
        const auto dt = rand_f32(size_t(v_heads), seed + 4u, 0.3f);
        auto a_vec = rand_f32(size_t(v_heads), seed + 5u, 0.4f);
        for (float& x : a_vec) x = -std::fabs(x) - 0.1f;
        auto onorm = rand_f32(size_t(s_dim), seed + 6u, 0.3f);
        for (float& x : onorm) x += 1.0f;

        Buffer d_qg(qg), d_ba(ba), d_cw(cw), d_dt(dt), d_a(a_vec), d_onorm(onorm);

        const size_t n_seqs_u = static_cast<size_t>(n_seqs);
        std::vector<std::vector<float>> past0(n_seqs_u), state0_f(n_seqs_u);
        std::vector<std::vector<uint16_t>> state0_b(n_seqs_u);
        std::vector<std::unique_ptr<Buffer>> d_past_ref, d_state_ref, d_past_adj, d_state_adj;
        p::Q4GdnRoSeqs segs_ref{}, segs_adj{};
        segs_ref.n = segs_adj.n = n_seqs;

        for (int si = 0; si < n_seqs; ++si) {
            past0[size_t(si)] = rand_f32(size_t(conv_dim) * 3, seed + 20u + uint32_t(si) * 2u, 0.25f);
            state0_f[size_t(si)] = rand_f32(size_t(v_heads) * s_dim * s_dim, seed + 21u + uint32_t(si) * 2u, 0.08f);
            d_past_ref.push_back(std::make_unique<Buffer>(past0[size_t(si)]));
            d_past_adj.push_back(std::make_unique<Buffer>(past0[size_t(si)]));
            if (state_bf16) {
                state0_b[size_t(si)] = pack_bf16(state0_f[size_t(si)]);
                d_state_ref.push_back(std::make_unique<Buffer>(state0_b[size_t(si)].size() * 2u));
                d_state_ref.back()->put(state0_b[size_t(si)].data(), state0_b[size_t(si)].size() * 2u);
                d_state_adj.push_back(std::make_unique<Buffer>(state0_b[size_t(si)].size() * 2u));
                d_state_adj.back()->put(state0_b[size_t(si)].data(), state0_b[size_t(si)].size() * 2u);
            } else {
                d_state_ref.push_back(std::make_unique<Buffer>(state0_f[size_t(si)]));
                d_state_adj.push_back(std::make_unique<Buffer>(state0_f[size_t(si)]));
            }
            segs_ref.first[si] = segs_adj.first[si] = firsts[size_t(si)];
            segs_ref.rows[si] = segs_adj.rows[si] = seq_rows[size_t(si)];
            segs_ref.past[si] = d_past_ref.back()->as();
            segs_ref.state[si] = d_state_ref.back()->as();
            segs_adj.past[si] = d_past_adj.back()->as();
            segs_adj.state[si] = d_state_adj.back()->as();
        }

        // Build optional non-identity tree table when is_tree == true.
        constexpr int kTreeSlots = 6;
        std::vector<p::PolyTreeSpec> h_trees(kTreeSlots);
        for (int k = 0; k < kTreeSlots; ++k) p::fill_linear_poly_tree(h_trees[size_t(k)], 1);
        std::unique_ptr<Buffer> d_trees;
        int seq_ids[p::Q4GdnRoSeqs::kMaxSeqs]{};
        if (is_tree) {
            for (int si = 0; si < n_seqs; ++si) {
                const int slot = tree_slot_ids[size_t(si)];
                seq_ids[si] = slot;
                p::rebuild_poly_tree_dfs(int(raw_pars[size_t(si)].size()), raw_pars[size_t(si)].data(),
                                         nullptr, nullptr, h_trees[size_t(slot)], nullptr);
            }
            d_trees = std::make_unique<Buffer>(size_t(kTreeSlots) * sizeof(p::PolyTreeSpec));
            d_trees->put(h_trees.data(), size_t(kTreeSlots) * sizeof(p::PolyTreeSpec));
        }

        const size_t qkv_elems = size_t(total_rows) * conv_dim;
        const size_t ab_elems = size_t(total_rows) * v_heads;
        const size_t out_elems = size_t(total_rows) * d_inner;

        Buffer ref_raw(qkv_elems * 4u), ref_qkv(qkv_elems * 4u);
        Buffer ref_al(ab_elems * 4u), ref_be(ab_elems * 4u), ref_out(out_elems * 4u);
        Buffer adj_raw(qkv_elems * 4u), adj_qkv(qkv_elems * 4u);
        Buffer adj_al(ab_elems * 4u), adj_be(ab_elems * 4u), adj_out(out_elems * 4u);
        Buffer raw_xh(out_elems * 2u), raw_hd(size_t(n_seqs) * size_t(v_heads) * 4u);
        ck(g::memset_async(adj_raw.ptr, 0x7F, qkv_elems * 4u, s));
        ck(g::memset_async(adj_qkv.ptr, 0x7F, qkv_elems * 4u, s));
        ck(g::memset_async(adj_al.ptr, 0x7F, ab_elems * 4u, s));
        ck(g::memset_async(adj_be.ptr, 0x7F, ab_elems * 4u, s));
        ck(g::memset_async(adj_out.ptr, 0x7F, out_elems * 4u, s));
        ck(g::memset_async(raw_xh.ptr, 0x7F, out_elems * 2u, s));
        ck(g::memset_async(raw_hd.ptr, 0, size_t(n_seqs) * size_t(v_heads) * 4u, s));

        if (is_tree) {
            p::Q4GdnRoSeqsTree tsegs{};
            tsegs.base = segs_ref;
            tsegs.d_trees = d_trees->as<p::PolyTreeSpec>();
            for (int si = 0; si < n_seqs; ++si) tsegs.tree_idx[si] = seq_ids[si];
            p::q4_gdn_decode_fused_ro_seqs_tree(
                d_qg.as(), d_ba.as(), d_cw.as(), tsegs,
                ref_raw.as(), ref_qkv.as(), ref_al.as(), ref_be.as(),
                d_dt.as(), d_a.as(), d_onorm.as(), ref_out.as(), nullptr,
                s_dim, v_heads, k_heads, total_rows, eps, s, state_bf16);
        } else {
            p::q4_gdn_decode_fused_ro_seqs(
                d_qg.as(), d_ba.as(), d_cw.as(), segs_ref,
                ref_raw.as(), ref_qkv.as(), ref_al.as(), ref_be.as(),
                d_dt.as(), d_a.as(), d_onorm.as(), ref_out.as(), nullptr,
                s_dim, v_heads, k_heads, total_rows, eps, s, state_bf16);
        }

        const uint64_t cnt_before = md::gdn_a10_adjoint_seqs_dispatch_count_for_test();
        void* wo_xh = nullptr;
        if (use_high_level) {
            p::metal_gdn_a10_set_override(p_tiles == 8 ? 1 : 16);
            wo_xh = p::metal_gdn_a10_decode_ro_seqs_adjoint(
                d_qg.as(), d_ba.as(), d_cw.as(), segs_adj,
                adj_raw.as(), adj_qkv.as(), adj_al.as(), adj_be.as(),
                d_dt.as(), d_a.as(), d_onorm.as(), adj_out.as(),
                is_tree ? d_trees->as<p::PolyTreeSpec>() : nullptr,
                is_tree ? seq_ids : nullptr,
                s_dim, v_heads, k_heads, total_rows, eps, s, state_bf16);
        } else {
            if (md::gdn_a10_adjoint_seqs_raw(
                    p_tiles, state_bf16,
                    d_qg.as(), d_ba.as(), d_cw.as(), segs_adj,
                    adj_raw.as(), adj_qkv.as(), adj_al.as(), adj_be.as(),
                    d_dt.as(), d_a.as(), d_onorm.as(), adj_out.as(),
                    raw_xh.ptr, raw_hd.as<uint32_t>(),
                    is_tree ? d_trees->as<p::PolyTreeSpec>() : nullptr,
                    is_tree ? seq_ids : nullptr,
                    s_dim, v_heads, k_heads, total_rows, eps, s)) {
                wo_xh = raw_xh.ptr;
            }
        }
        ck(g::stream_synchronize(s));
        const uint64_t cnt_after = md::gdn_a10_adjoint_seqs_dispatch_count_for_test();

        if (!wo_xh || cnt_after != cnt_before + 1u) {
            std::printf("  FAIL %s: adjoint_seqs(%s) wo_xh=%p cnt=%llu->%llu\n",
                        label, use_high_level ? "high-level" : "raw",
                        wo_xh, (unsigned long long) cnt_before, (unsigned long long) cnt_after);
            return 1;
        }

        // Verify strict read-only guarantee on live past/state before commit.
        for (int si = 0; si < n_seqs; ++si) {
            const auto gp = d_past_adj[size_t(si)]->read<float>(past0[size_t(si)].size());
            if (std::memcmp(gp.data(), past0[size_t(si)].data(), past0[size_t(si)].size() * 4u) != 0) {
                std::printf("  FAIL %s: seq %d mutated live past before commit\n", label, si);
                ++cbad;
            }
            if (state_bf16) {
                const auto gs = d_state_adj[size_t(si)]->read<uint16_t>(state0_b[size_t(si)].size());
                if (std::memcmp(gs.data(), state0_b[size_t(si)].data(), state0_b[size_t(si)].size() * 2u) != 0) {
                    std::printf("  FAIL %s: seq %d mutated live BF16 state before commit\n", label, si);
                    ++cbad;
                }
            } else {
                const auto gs = d_state_adj[size_t(si)]->read<float>(state0_f[size_t(si)].size());
                if (std::memcmp(gs.data(), state0_f[size_t(si)].data(), state0_f[size_t(si)].size() * 4u) != 0) {
                    std::printf("  FAIL %s: seq %d mutated live FP32 state before commit\n", label, si);
                    ++cbad;
                }
            }
        }

        // Decode FP16 wo_xh.
        std::vector<uint16_t> h_xh(out_elems);
        ck(g::memcpy_sync(h_xh.data(), wo_xh, out_elems * 2u, g::kDeviceToHost));
        std::vector<float> got_xh(out_elems);
        for (size_t i = 0; i < out_elems; ++i) got_xh[i] = ggml_fp16_to_fp32(h_xh[i]);

        const auto g_out = adj_out.read<float>(out_elems);
        const auto r_out = ref_out.read<float>(out_elems);
        const auto g_raw = adj_raw.read<float>(qkv_elems);
        const auto r_raw = ref_raw.read<float>(qkv_elems);
        const auto g_qkv = adj_qkv.read<float>(qkv_elems);
        const auto r_qkv = ref_qkv.read<float>(qkv_elems);
        const auto g_al = adj_al.read<float>(ab_elems);
        const auto r_al = ref_al.read<float>(ab_elems);
        const auto g_be = adj_be.read<float>(ab_elems);
        const auto r_be = ref_be.read<float>(ab_elems);

        // When high-level decode selects single-dispatch fused P=1 (e.g., Apple10 Pro >= 64 GiB),
        // gated_io is never written (zero gated_io DRAM traffic); verify the poison pattern stays intact.
        const bool hl_used_p1 = use_high_level && md::gdn_a10_fused_policy_enabled() &&
                                (md::gdn_a10_fused_seqs_select_p(n_seqs, md::hw_topo()) == 1);
        double l2_out = 0, l2_xh = 0, l2_raw = 0, l2_qkv = 0, l2_al = 0, l2_be = 0;
        bool ok_out = true;
        if (hl_used_p1) {
            const auto g_out_u32 = adj_out.read<uint32_t>(out_elems);
            for (uint32_t w : g_out_u32) {
                if (w != 0x7F7F7F7Fu) { ok_out = false; break; }
            }
        } else {
            // poly_a10_gdn_adjoint_seqs_s2 (P>1) stores pre-RMSNorm o[t,h,j] in gated_io (read by the fused vec4 epilogue
            // to emit final gated FP16 directly into out_xh). Apply RMSNorm(o) * o_norm * sigmoid(z) to verify gated_io
            // FP32 values directly against ref_out, in addition to verifying FP16 out_xh directly against ref_out.
            std::vector<float> gated_from_o(out_elems, 0.0f);
            for (int t = 0; t < total_rows; ++t) {
                const float* z_row = qg.data() + size_t(t) * qg_cols + conv_dim;
                for (int h = 0; h < v_heads; ++h) {
                    const size_t base = size_t(t) * d_inner + size_t(h) * s_dim;
                    double ss = 0.0;
                    for (int j = 0; j < s_dim; ++j) {
                        const double ov = double(g_out[base + size_t(j)]);
                        ss += ov * ov;
                    }
                    const float inv_rms = 1.0f / std::sqrt(float(ss / double(s_dim)) + eps);
                    for (int j = 0; j < s_dim; ++j) {
                        const float zv = z_row[size_t(h) * s_dim + size_t(j)];
                        const float sig = 1.0f / (1.0f + std::exp(-zv));
                        gated_from_o[base + size_t(j)] = g_out[base + size_t(j)] * inv_rms * onorm[size_t(j)] * sig;
                    }
                }
            }
            ok_out = check_vec(gated_from_o, r_out, 5e-4, 2e-3, &l2_out);
        }

        const bool ok_raw = check_vec(g_raw, r_raw, 1e-6, 1e-6, &l2_raw);
        const bool ok_qkv = check_vec(g_qkv, r_qkv, 2e-4, 5e-4, &l2_qkv);
        const bool ok_al = check_vec(g_al, r_al, 2e-4, 5e-4, &l2_al);
        const bool ok_be = check_vec(g_be, r_be, 2e-4, 5e-4, &l2_be);
        const bool ok_xh = check_vec(got_xh, r_out, 1e-3, 3e-3, &l2_xh);
        if (!ok_raw || !ok_qkv || !ok_al || !ok_be || !ok_out || !ok_xh) {
            std::printf("  FAIL %s decode parity: raw=%.2e(%d) qkv=%.2e(%d) al=%.2e(%d) be=%.2e(%d) "
                        "gated_io=%.2e(%d) xh=%.2e(%d)\n",
                        label, l2_raw, int(ok_raw), l2_qkv, int(ok_qkv), l2_al, int(ok_al),
                        l2_be, int(ok_be), l2_out, int(ok_out), l2_xh, int(ok_xh));
            ++cbad;
        }

        // Subsequent commit round-trip: verify ref and adjoint staging produce identical committed past & state.
        if (is_tree) {
            std::vector<p::Q4GdnRoCommitPathItem> ref_items(n_seqs_u), adj_items(n_seqs_u);
            for (int si = 0; si < n_seqs; ++si) {
                const int f = firsts[size_t(si)];
                const uint64_t pp = pack_path8(commit_paths[size_t(si)]);
                const int32_t nk = int32_t(commit_paths[size_t(si)].size());
                ref_items[size_t(si)] = {
                    d_past_ref[size_t(si)]->as(), d_state_ref[size_t(si)]->as(),
                    ref_raw.as() + size_t(f) * conv_dim, ref_qkv.as() + size_t(f) * conv_dim,
                    ref_al.as() + size_t(f) * v_heads, ref_be.as() + size_t(f) * v_heads,
                    pp, nk, 0,
                };
                adj_items[size_t(si)] = {
                    d_past_adj[size_t(si)]->as(), d_state_adj[size_t(si)]->as(),
                    adj_raw.as() + size_t(f) * conv_dim, adj_qkv.as() + size_t(f) * conv_dim,
                    adj_al.as() + size_t(f) * v_heads, adj_be.as() + size_t(f) * v_heads,
                    pp, nk, 0,
                };
            }
            p::q4_gdn_commit_all_layers_seqs_path(ref_items.data(), n_seqs, s_dim, v_heads, k_heads, s, state_bf16);
            p::q4_gdn_commit_all_layers_seqs_path(adj_items.data(), n_seqs, s_dim, v_heads, k_heads, s, state_bf16);
        } else {
            std::vector<p::Q4GdnRoCommitItem> ref_items(n_seqs_u), adj_items(n_seqs_u);
            for (int si = 0; si < n_seqs; ++si) {
                const int f = firsts[size_t(si)];
                const int32_t nk = int32_t(commit_paths[size_t(si)].size());
                ref_items[size_t(si)] = {
                    d_past_ref[size_t(si)]->as(), d_state_ref[size_t(si)]->as(),
                    ref_raw.as() + size_t(f) * conv_dim, ref_qkv.as() + size_t(f) * conv_dim,
                    ref_al.as() + size_t(f) * v_heads, ref_be.as() + size_t(f) * v_heads,
                    nk, 0,
                };
                adj_items[size_t(si)] = {
                    d_past_adj[size_t(si)]->as(), d_state_adj[size_t(si)]->as(),
                    adj_raw.as() + size_t(f) * conv_dim, adj_qkv.as() + size_t(f) * conv_dim,
                    adj_al.as() + size_t(f) * v_heads, adj_be.as() + size_t(f) * v_heads,
                    nk, 0,
                };
            }
            p::q4_gdn_commit_all_layers_seqs(ref_items.data(), n_seqs, s_dim, v_heads, k_heads, s, state_bf16);
            p::q4_gdn_commit_all_layers_seqs(adj_items.data(), n_seqs, s_dim, v_heads, k_heads, s, state_bf16);
        }
        ck(g::stream_synchronize(s));

        double worst_past = 0.0, worst_state = 0.0;
        for (int si = 0; si < n_seqs; ++si) {
            double lp = 0.0, ls = 0.0;
            const auto gp = d_past_adj[size_t(si)]->read<float>(past0[size_t(si)].size());
            const auto rp = d_past_ref[size_t(si)]->read<float>(past0[size_t(si)].size());
            const bool ok_p = check_vec(gp, rp, 1e-6, 1e-6, &lp);
            worst_past = std::max(worst_past, lp);
            bool ok_s = false;
            if (state_bf16) {
                const auto gs = unpack_bf16(d_state_adj[size_t(si)]->read<uint16_t>(state0_b[size_t(si)].size()));
                const auto rs = unpack_bf16(d_state_ref[size_t(si)]->read<uint16_t>(state0_b[size_t(si)].size()));
                ok_s = check_vec(gs, rs, 2e-3, 1e-2, &ls);
            } else {
                const auto gs = d_state_adj[size_t(si)]->read<float>(state0_f[size_t(si)].size());
                const auto rs = d_state_ref[size_t(si)]->read<float>(state0_f[size_t(si)].size());
                ok_s = check_vec(gs, rs, 5e-4, 1e-3, &ls);
            }
            worst_state = std::max(worst_state, ls);
            if (!ok_p || !ok_s) {
                std::printf("  FAIL %s commit parity seq=%d: past=%.2e(%d) state=%.2e(%d)\n",
                            label, si, lp, int(ok_p), ls, int(ok_s));
                ++cbad;
            }
        }
        std::printf("  [%s] %-32s (%s,P=%2d) gated=%.2e xh=%.2e qkv=%.2e commit_p=%.2e commit_s=%.2e\n",
                    cbad == 0 ? "PASS" : "FAIL", label, use_high_level ? "hl" : "raw", p_tiles,
                    l2_out, l2_xh, l2_qkv, worst_past, worst_state);
        return cbad;
    };

    // 1. Linear 4-seq M=4 (B=16) and M=7 (B=28), FP32 & BF16, P=8 & P=16
    const std::vector<std::vector<int>> lin4_keep = {{0}, {0, 1, 2, 3}, {0, 1}, {0, 1, 2}};
    const std::vector<std::vector<int>> lin7_keep = {{0, 1}, {0, 1, 2, 3, 4, 5, 6}, {0, 1, 2, 3, 4}, {0}};
    for (int pt : {8, 16}) {
        for (bool bf16 : {false, true}) {
            bad += run_case(bf16 ? "lin_4x4_B16_BF16" : "lin_4x4_B16_FP32",
                            {4, 4, 4, 4}, /*is_tree=*/false, bf16, pt, {}, {}, lin4_keep,
                            (bf16 ? 7100u : 7000u) + uint32_t(pt));
            bad += run_case(bf16 ? "lin_4x7_B28_BF16" : "lin_4x7_B28_FP32",
                            {7, 7, 7, 7}, /*is_tree=*/false, bf16, pt, {}, {}, lin7_keep,
                            (bf16 ? 7300u : 7200u) + uint32_t(pt));
        }
    }

    // 2. Branching mini-tree 4-seq M={4,4,4,4} (B=16) with non-identity seq_ids
    const std::vector<std::vector<int8_t>> tree16_pars = {
        {-1, 0, 1, 0},  // branch at root 0
        {-1, 0, 0, 0},  // 3-way branch at root 0
        {-1, 0, 1, 1},  // branch at node 1
        {-1, 0, 1, 2},  // linear chain inside tree path
    };
    const std::vector<int> tree16_slots = {3, 1, 5, 2};
    const std::vector<std::vector<int>> tree16_paths = {{0, 3}, {0, 2}, {0, 1, 3}, {0, 1, 2, 3}};

    // 3. Heterogeneous branching mini-tree 4-seq M={7,8,6,7} (B=28):
    //    2 branch nodes per tree (seqs 0, 2, 3) and depth up to 6 (seq 1: 0->1->2->3->4->5->6 + branch 2->7).
    const std::vector<std::vector<int8_t>> tree28_pars = {
        {-1, 0, 1, 2, 3, 2, 0},        // M=7, 2 branch nodes (0, 2), depth 4
        {-1, 0, 1, 2, 3, 4, 5, 2},     // M=8, branch at 2, depth 6 (7 nodes on root..leaf path)
        {-1, 0, 1, 2, 1, 0},           // M=6, 2 branch nodes (0, 1), depth 3
        {-1, 0, 1, 2, 3, 3, 1},        // M=7, 2 branch nodes (1, 3), depth 4
    };
    const std::vector<int> tree28_slots = {4, 2, 0, 5};
    const std::vector<std::vector<int>> tree28_paths = {
        {0, 1, 2, 5},              // alternate branch at node 2
        {0, 1, 2, 3, 4, 5, 6},     // full depth-6 path
        {0, 1, 4},                 // alternate branch at node 1
        {0, 1, 2, 3, 5},           // alternate branch at node 3
    };

    for (int pt : {8, 16}) {
        for (bool bf16 : {false, true}) {
            bad += run_case(bf16 ? "tree_4x4_B16_BF16" : "tree_4x4_B16_FP32",
                            {4, 4, 4, 4}, /*is_tree=*/true, bf16, pt, tree16_pars, tree16_slots, tree16_paths,
                            (bf16 ? 7500u : 7400u) + uint32_t(pt));
            bad += run_case(bf16 ? "tree_7867_B28_BF16" : "tree_7867_B28_FP32",
                            {7, 8, 6, 7}, /*is_tree=*/true, bf16, pt, tree28_pars, tree28_slots, tree28_paths,
                            (bf16 ? 7700u : 7600u) + uint32_t(pt));
        }
    }

    // --- 14e. Clear hw_topo override (or force non-Apple10 on Apple10) and verify nullptr & 0 scratch growth ---
    if (!orig_topo.is_apple10) {
        md::set_hw_topo_override_for_test(nullptr);
        verify_non_a10_blocked("after_clear", /*require_zero_scratch=*/true);
    } else {
        md::MetalHwTopo fake_a9 = orig_topo;
        fake_a9.is_apple10 = false;
        fake_a9.gpu_gen = 16;
        md::set_hw_topo_override_for_test(&fake_a9);
        verify_non_a10_blocked("fake_a9_override", /*require_zero_scratch=*/false);
        md::set_hw_topo_override_for_test(nullptr);
    }

    std::printf("[%s] Step-verify GDN adjoint policy + live GPU parity (linear & mini-tree, FP32 & BF16, %s): bad=%d\n",
                bad == 0 ? "PASS" : "FAIL", use_high_level ? "high-level" : "raw-live", bad);
    return bad;
}

int test_dflash2_ring_snapshot_and_policy(const std::string& model_dir) {
    using p::DFlash2Drafter;
    namespace md = strata::poly::metal_detail;

    int bad = 0;
    auto check = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL test_dflash2_ring_snapshot_and_policy: %s\n", msg);
            ++bad;
        }
    };

    // 1) Policy tests: tier-aware default (apple10-64g+ non-Muse & apple10-ultra-96g+ ON, Pro Muse / baseline OFF),
    //    autotune=0 & FORCE_M3=1 rollback, fail-closed < 64 GiB RAM (0 B allocated),
    //    explicit env=1 / override=1 opt-in on >= 64 GiB.
    {
        struct PolicyGuard {
            ~PolicyGuard() {
                md::set_metal_df2_ring_cache_for_test(-1);
                md::set_metal_autotune_override_for_test(-1);
                md::set_metal_force_m3_override_for_test(-1);
                md::set_metal_muse_glimmer_override_for_test(-1);
                md::set_hw_topo_override_for_test(nullptr);
            }
        } guard;

        md::MetalHwTopo topo_16g{};
        topo_16g.host_ram_bytes = uint64_t(16) << 30;
        md::MetalHwTopo topo_63g{};
        topo_63g.host_ram_bytes = (uint64_t(64) << 30) - 1u;
        md::MetalHwTopo topo_64g{};
        topo_64g.host_ram_bytes = uint64_t(64) << 30;
        md::MetalHwTopo topo_pro{};
        topo_pro.is_apple10 = true;
        topo_pro.gpu_gen = 17;
        topo_pro.gpu_cores = 20;
        topo_pro.host_ram_bytes = uint64_t(64) << 30;
        md::MetalHwTopo topo_ultra{};
        topo_ultra.is_apple10 = true;
        topo_ultra.gpu_gen = 17;
        topo_ultra.gpu_cores = 64;
        topo_ultra.host_ram_bytes = uint64_t(256) << 30;

        md::set_hw_topo_override_for_test(&topo_64g);
        {
            ScopedEnv unset_env("STRATA_METAL_DF2_RING_CACHE", nullptr);
            md::set_metal_df2_ring_cache_for_test(-1);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            md::set_metal_muse_glimmer_override_for_test(0);
            check(!md::metal_df2_ring_cache_enabled(), "default-OFF when env unset on baseline 64 GiB");
        }
        md::set_hw_topo_override_for_test(&topo_pro);
        {
            ScopedEnv unset_env("STRATA_METAL_DF2_RING_CACHE", nullptr);
            md::set_metal_df2_ring_cache_for_test(-1);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            md::set_metal_muse_glimmer_override_for_test(0);
            check(md::metal_df2_ring_cache_enabled(), "default-ON when env unset on apple10-64g+ non-Muse");
            md::set_metal_muse_glimmer_override_for_test(1);
            check(md::metal_df2_ring_cache_enabled(), "default-ON when env unset on apple10-64g+ Muse");
            md::set_metal_force_m3_override_for_test(1);
            check(!md::metal_df2_ring_cache_enabled(), "FORCE_M3=1 rolls DF2_RING_CACHE back to OFF on apple10-64g+ Muse");
            md::set_metal_force_m3_override_for_test(0);
            md::set_metal_autotune_override_for_test(0);
            check(!md::metal_df2_ring_cache_enabled(), "autotune=0 rolls DF2_RING_CACHE back to OFF on apple10-64g+ Muse");
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_muse_glimmer_override_for_test(0);
            md::set_metal_force_m3_override_for_test(1);
            check(!md::metal_df2_ring_cache_enabled(), "FORCE_M3=1 rolls DF2_RING_CACHE back to OFF on apple10-64g+");
            md::set_metal_force_m3_override_for_test(0);
            md::set_metal_autotune_override_for_test(0);
            check(!md::metal_df2_ring_cache_enabled(), "autotune=0 rolls DF2_RING_CACHE back to OFF on apple10-64g+");
            md::set_metal_autotune_override_for_test(-1);
        }
        md::set_hw_topo_override_for_test(&topo_ultra);
        {
            ScopedEnv unset_env("STRATA_METAL_DF2_RING_CACHE", nullptr);
            md::set_metal_df2_ring_cache_for_test(-1);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            md::set_metal_muse_glimmer_override_for_test(0);
            check(md::metal_df2_ring_cache_enabled(), "default-ON when env unset on apple10-ultra-96g+");
            md::set_metal_force_m3_override_for_test(1);
            check(!md::metal_df2_ring_cache_enabled(), "FORCE_M3=1 rolls DF2_RING_CACHE back to OFF on apple10-ultra-96g+");
            md::set_metal_force_m3_override_for_test(0);
            md::set_metal_autotune_override_for_test(0);
            check(!md::metal_df2_ring_cache_enabled(), "autotune=0 rolls DF2_RING_CACHE back to OFF on apple10-ultra-96g+");
            md::set_metal_autotune_override_for_test(-1);
        }
        md::set_hw_topo_override_for_test(&topo_64g);
        {
            ScopedEnv off_env("STRATA_METAL_DF2_RING_CACHE", "0");
            md::set_metal_df2_ring_cache_for_test(-1);
            check(!md::metal_df2_ring_cache_enabled(), "env=0 disables on >= 64 GiB");
        }
        {
            ScopedEnv on_env("STRATA_METAL_DF2_RING_CACHE", "1");
            md::set_metal_df2_ring_cache_for_test(-1);
            check(md::metal_df2_ring_cache_enabled(), "env=1 enables on >= 64 GiB");
            md::set_metal_force_m3_override_for_test(1);
            check(md::metal_df2_ring_cache_enabled(), "explicit env=1 enables under FORCE_M3=1 on >= 64 GiB");
            md::set_metal_df2_ring_cache_for_test(0);
            check(!md::metal_df2_ring_cache_enabled(), "override=0 disables even when env=1");
            md::set_metal_force_m3_override_for_test(0);
        }
        {
            ScopedEnv on_env("STRATA_METAL_DF2_RING_CACHE", "1");
            md::set_metal_df2_ring_cache_for_test(-1);
            md::set_hw_topo_override_for_test(&topo_16g);
            check(!md::metal_df2_ring_cache_enabled(), "env=1 fails closed on 16 GiB");
            md::set_metal_df2_ring_cache_for_test(1);
            check(!md::metal_df2_ring_cache_enabled(), "override=1 fails closed on 16 GiB");
            md::set_hw_topo_override_for_test(&topo_63g);
            check(!md::metal_df2_ring_cache_enabled(), "override=1 fails closed on < 64 GiB");
            md::set_hw_topo_override_for_test(&topo_64g);
            check(md::metal_df2_ring_cache_enabled(), "override=1 enables on 64 GiB");
            md::set_metal_force_m3_override_for_test(1);
            check(md::metal_df2_ring_cache_enabled(), "explicit override=1 enables under FORCE_M3=1 on >= 64 GiB");
        }
    }

    // 2) Unloaded drafter returns 0 bytes and rejects save/load.
    {
        DFlash2Drafter unloaded;
        std::string err;
        int32_t ep = 0;
        uint8_t dummy[8] = {};
        check(unloaded.slot_ring_bytes() == 0, "unloaded slot_ring_bytes == 0");
        check(!unloaded.save_slot_ring_host(0, dummy, ep, err), "unloaded save rejected");
        check(!unloaded.load_slot_ring_host(0, dummy, 1, err), "unloaded load rejected");
    }

    // 3) Round-trip save/load across slot 0 and lazy extra slot 3 (plus fresh slot 5) for both FP16 & FP32 KV.
    constexpr int N = 512, V = 256, TAP_N = 2 * N;
    auto h_embed = rand_f32(size_t(V) * N, 8801u, 0.4f);
    auto h_head = rand_f32(size_t(V) * N, 8802u, 0.3f);
    Buffer d_embed(h_embed), d_head(h_head);

    float max_perr = 0.0f;
    int tok_mm = 0;

    for (int kv_fp16 : {1, 0}) {
        ScopedEnv kv_env("STRATA_POLY_DF2_KV_FP16", kv_fp16 ? "1" : "0");
        ScopedEnv ab_env("STRATA_METAL_DF2_ATTN_BATCH", kv_fp16 ? "1" : "0");

        DFlash2Drafter d;
        DFlash2Drafter::LoadOptions opts;
        opts.quant = DFlash2Drafter::WeightQuant::kBF16;
        std::string err;
        if (!d.load(model_dir, 0, err, opts) ||
            !d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) ||
            !d.bind_head(d_head.ptr, p::kTypeF32, V, {}, err) ||
            !d.prepare(nullptr, err)) {
            std::printf("FAIL ring_snapshot(fp16=%d) setup: %s\n", kv_fp16, err.c_str());
            return 1;
        }
        d.set_graphs_enabled(true);

        const size_t elem_b = kv_fp16 ? sizeof(uint16_t) : sizeof(float);
        const size_t expect_bytes = size_t(d.config().num_layers) * 2u * size_t(DFlash2Drafter::kRing) *
                                        size_t(d.config().num_kv_heads) * 128u * elem_b +
                                    size_t(DFlash2Drafter::kRing) * sizeof(int64_t);
        const size_t rbytes = d.slot_ring_bytes();
        check(rbytes == expect_bytes && rbytes > 0, "slot_ring_bytes matches expected formula");

        std::vector<uint8_t> buf0(rbytes, 0), buf3(rbytes, 0);
        int32_t ep0 = -1, ep3 = -1;

        // Invalid args and unallocated extra slot checks.
        check(!d.save_slot_ring_host(0, nullptr, ep0, err), "save null dst rejected");
        check(!d.save_slot_ring_host(-1, buf0.data(), ep0, err), "save negative slot rejected");
        check(!d.save_slot_ring_host(DFlash2Drafter::kMaxBatchSlots, buf0.data(), ep0, err), "save oob slot rejected");
        check(!d.save_slot_ring_host(3, buf3.data(), ep3, err), "save unallocated extra slot 3 rejected");
        check(!d.load_slot_ring_host(0, nullptr, 1, err), "load null src rejected");
        check(!d.load_slot_ring_host(-1, buf0.data(), 1, err), "load negative slot rejected");
        check(!d.load_slot_ring_host(DFlash2Drafter::kMaxBatchSlots, buf0.data(), 1, err), "load oob slot rejected");
        check(!d.load_slot_ring_host(0, buf0.data(), -1, err), "load negative epoch_in rejected");
        check(!d.load_slot_ring_host(0, buf0.data(), INT32_MIN, err), "load INT32_MIN epoch_in rejected");
        check(!d.load_slot_ring_host(0, buf0.data(), INT32_MAX - 1, err), "load INT32_MAX-1 epoch_in rejected");
        check(!d.load_slot_ring_host(0, buf0.data(), INT32_MAX, err), "load INT32_MAX epoch_in rejected");

        // Ingest 48 distinct context tokens into slot 0 and slot 3.
        constexpr int n_ctx = 48;
        Buffer d_taps0(rand_f32(size_t(n_ctx) * TAP_N, 8810u + uint32_t(kv_fp16), 0.5f));
        Buffer d_taps3(rand_f32(size_t(n_ctx) * TAP_N, 8820u + uint32_t(kv_fp16), 0.5f));
        if (!d.context_slot(0, d_taps0.as(), n_ctx, 0, err) ||
            !d.context_slot(3, d_taps3.as(), n_ctx, 0, err)) {
            std::printf("FAIL ring_snapshot(fp16=%d) context_slot: %s\n", kv_fp16, err.c_str());
            return 1;
        }

        const int nd = d.block_size() - 1;
        std::vector<int32_t> ref_t0(nd, -1), ref_t3(nd, -1);
        std::vector<float> ref_p0(nd, -1.0f), ref_p3(nd, -1.0f);
        if (!d.draft_slot(0, nullptr, 0, n_ctx, 17, ref_t0.data(), ref_p0.data(), err) ||
            !d.draft_slot(3, nullptr, 0, n_ctx, 29, ref_t3.data(), ref_p3.data(), err)) {
            std::printf("FAIL ring_snapshot(fp16=%d) ref draft_slot: %s\n", kv_fp16, err.c_str());
            return 1;
        }

        // Save both rings to host snapshots.
        if (!d.save_slot_ring_host(0, buf0.data(), ep0, err) ||
            !d.save_slot_ring_host(3, buf3.data(), ep3, err)) {
            std::printf("FAIL ring_snapshot(fp16=%d) save_slot_ring_host: %s\n", kv_fp16, err.c_str());
            return 1;
        }

        // Reset both slots multiple times (advancing epochs) and overwrite with different context so rings are dirty.
        for (int r = 0; r < 3; ++r) {
            d.reset_slot(0);
            d.reset_slot(3);
        }
        Buffer d_noise(rand_f32(size_t(n_ctx) * TAP_N, 8899u + uint32_t(kv_fp16), 0.7f));
        if (!d.context_slot(0, d_noise.as(), n_ctx, 0, err) ||
            !d.context_slot(3, d_noise.as(), n_ctx, 0, err)) {
            std::printf("FAIL ring_snapshot(fp16=%d) noise context_slot: %s\n", kv_fp16, err.c_str());
            return 1;
        }

        // Reload slot 0, slot 3, AND fresh lazy slot 5 (with buf0) from host snapshots.
        if (!d.load_slot_ring_host(0, buf0.data(), ep0, err) ||
            !d.load_slot_ring_host(3, buf3.data(), ep3, err) ||
            !d.load_slot_ring_host(5, buf0.data(), ep0, err)) {
            std::printf("FAIL ring_snapshot(fp16=%d) load_slot_ring_host: %s\n", kv_fp16, err.c_str());
            return 1;
        }

        // Verify exact draft_slot() parity (max_perr == 0.0f) on slot 0, slot 3, and fresh slot 5.
        std::vector<int32_t> got_t0(nd, -1), got_t3(nd, -1), got_t5(nd, -1);
        std::vector<float> got_p0(nd, -1.0f), got_p3(nd, -1.0f), got_p5(nd, -1.0f);
        if (!d.draft_slot(0, nullptr, 0, n_ctx, 17, got_t0.data(), got_p0.data(), err) ||
            !d.draft_slot(3, nullptr, 0, n_ctx, 29, got_t3.data(), got_p3.data(), err) ||
            !d.draft_slot(5, nullptr, 0, n_ctx, 17, got_t5.data(), got_p5.data(), err)) {
            std::printf("FAIL ring_snapshot(fp16=%d) restored draft_slot: %s\n", kv_fp16, err.c_str());
            return 1;
        }
        for (int j = 0; j < nd; ++j) {
            if (got_t0[j] != ref_t0[j]) ++tok_mm;
            if (got_t3[j] != ref_t3[j]) ++tok_mm;
            if (got_t5[j] != ref_t0[j]) ++tok_mm;
            max_perr = std::max(max_perr, std::fabs(got_p0[j] - ref_p0[j]));
            max_perr = std::max(max_perr, std::fabs(got_p3[j] - ref_p3[j]));
            max_perr = std::max(max_perr, std::fabs(got_p5[j] - ref_p0[j]));
        }

        // Verify draft_batch() on restored slots (exercises d_slot_epochs & batched attention).
        float* land = d.batch_landing(err);
        if (!land) {
            std::printf("FAIL ring_snapshot(fp16=%d) batch_landing: %s\n", kv_fp16, err.c_str());
            return 1;
        }
        DFlash2Drafter::BatchSlotReq breqs[3] = {
            {0, 0, 0, n_ctx, 17},
            {3, 0, 0, n_ctx, 29},
            {5, 0, 0, n_ctx, 17},
        };
        std::vector<int32_t> bt(3 * nd, -1);
        std::vector<float> bp(3 * nd, -1.0f);
        if (!d.draft_batch(land, breqs, 3, bt.data(), bp.data(), nd, err)) {
            std::printf("FAIL ring_snapshot(fp16=%d) restored draft_batch: %s\n", kv_fp16, err.c_str());
            return 1;
        }
        for (int j = 0; j < nd; ++j) {
            if (bt[0 * nd + j] != ref_t0[j]) ++tok_mm;
            if (bt[1 * nd + j] != ref_t3[j]) ++tok_mm;
            if (bt[2 * nd + j] != ref_t0[j]) ++tok_mm;
            max_perr = std::max(max_perr, std::fabs(bp[0 * nd + j] - ref_p0[j]));
            max_perr = std::max(max_perr, std::fabs(bp[1 * nd + j] - ref_p3[j]));
            max_perr = std::max(max_perr, std::fabs(bp[2 * nd + j] - ref_p0[j]));
        }

        // Verify reset() after reload still invalidates cleanly (epoch monotonicity preserved).
        d.reset();
        std::vector<int32_t> cold_t(nd, -1), post_t(nd, -1);
        std::vector<float> cold_p(nd, -1.0f), post_p(nd, -1.0f);
        if (!d.draft_slot(0, nullptr, 0, n_ctx, 17, post_t.data(), post_p.data(), err)) {
            std::printf("FAIL ring_snapshot(fp16=%d) post-reset draft_slot: %s\n", kv_fp16, err.c_str());
            return 1;
        }
        DFlash2Drafter d_cold;
        if (!d_cold.load(model_dir, 0, err, opts) ||
            !d_cold.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) ||
            !d_cold.bind_head(d_head.ptr, p::kTypeF32, V, {}, err) ||
            !d_cold.draft_slot(0, nullptr, 0, n_ctx, 17, cold_t.data(), cold_p.data(), err)) {
            std::printf("FAIL ring_snapshot(fp16=%d) cold ref: %s\n", kv_fp16, err.c_str());
            return 1;
        }
        for (int j = 0; j < nd; ++j) {
            if (post_t[j] != cold_t[j]) ++tok_mm;
            max_perr = std::max(max_perr, std::fabs(post_p[j] - cold_p[j]));
        }

        // Verify mid-read snapshot tail-tag invalidation: snapshot at synced=48 with tags [36..48)
        // invalidated to -1 must draft bit-identically (max_perr == 0.0) to a clean ring at pos=36.
        {
            constexpr int n_full = 48;
            constexpr int n_mark = 36;
            auto h_full = rand_f32(size_t(n_full) * TAP_N, 8870u + uint32_t(kv_fp16), 0.5f);
            Buffer d_full(h_full);
            Buffer d_pfx(std::vector<float>(h_full.begin(), h_full.begin() + ptrdiff_t(size_t(n_mark) * TAP_N)));

            d.reset_slot(0);
            if (!d.context_slot(0, d_pfx.as(), n_mark, 0, err)) {
                std::printf("FAIL ring_snapshot(fp16=%d) tail-trim ref ctx: %s\n", kv_fp16, err.c_str());
                return 1;
            }
            std::vector<int32_t> mark_ref_t(nd, -1), mark_got_t(nd, -1);
            std::vector<float> mark_ref_p(nd, -1.0f), mark_got_p(nd, -1.0f);
            if (!d.draft_slot(0, nullptr, 0, n_mark, 41, mark_ref_t.data(), mark_ref_p.data(), err)) {
                std::printf("FAIL ring_snapshot(fp16=%d) tail-trim ref draft: %s\n", kv_fp16, err.c_str());
                return 1;
            }

            d.reset_slot(0);
            if (!d.context_slot(0, d_full.as(), n_full, 0, err)) {
                std::printf("FAIL ring_snapshot(fp16=%d) tail-trim full ctx: %s\n", kv_fp16, err.c_str());
                return 1;
            }
            std::vector<uint8_t> buf_trim(rbytes, 0);
            int32_t ep_trim = -1;
            if (!d.save_slot_ring_host(0, buf_trim.data(), ep_trim, err)) {
                std::printf("FAIL ring_snapshot(fp16=%d) tail-trim save: %s\n", kv_fp16, err.c_str());
                return 1;
            }
            const size_t tag_bytes = size_t(DFlash2Drafter::kRing) * sizeof(int64_t);
            auto* tag_host = reinterpret_cast<int64_t*>(buf_trim.data() + (rbytes - tag_bytes));
            const int64_t actual_warm = p::sanitize_df2_ring_tags_at_pos(tag_host, n_mark, n_full, 2048, ep_trim);
            check(actual_warm == n_mark, "sanitize_df2_ring_tags_at_pos exact warm count on tail trim");
            d.reset_slot(0);
            if (!d.load_slot_ring_host(0, buf_trim.data(), ep_trim, err) ||
                !d.draft_slot(0, nullptr, 0, n_mark, 41, mark_got_t.data(), mark_got_p.data(), err)) {
                std::printf("FAIL ring_snapshot(fp16=%d) tail-trim load/draft: %s\n", kv_fp16, err.c_str());
                return 1;
            }
            for (int j = 0; j < nd; ++j) {
                if (mark_got_t[j] != mark_ref_t[j]) ++tok_mm;
                max_perr = std::max(max_perr, std::fabs(mark_got_p[j] - mark_ref_p[j]));
            }
        }
    }

    // 3b) Direct unit tests for sanitize_df2_ring_tags_at_pos (empty, under-filled, Swiss-cheese gap, kRing wrap, wrong epoch/slot).
    {
        constexpr int64_t kRing = DFlash2Drafter::kRing;
        auto mk_tag = [](int32_t ep, int64_t pos) -> int64_t {
            return static_cast<int64_t>((uint64_t(uint32_t(ep)) << 32) | (uint64_t(pos) & 0xFFFFFFFFULL));
        };

        // Invalid arguments fail closed to 0.
        std::vector<int64_t> tags(size_t(kRing), -1);
        check(p::sanitize_df2_ring_tags_at_pos(nullptr, 100, 100, 2048, 1) == 0, "sanitize null tag_host");
        check(p::sanitize_df2_ring_tags_at_pos(tags.data(), 0, 10, 2048, 1) == 0, "sanitize pos<=0");
        check(p::sanitize_df2_ring_tags_at_pos(tags.data(), 100, 99, 2048, 1) == 0, "sanitize synced<pos");
        check(p::sanitize_df2_ring_tags_at_pos(tags.data(), 100, 100, 0, 1) == 0, "sanitize keep<=0");
        check(p::sanitize_df2_ring_tags_at_pos(tags.data(), 100, 100, 2048, -1) == 0, "sanitize epoch<0");

        // Empty ring -> 0.
        check(p::sanitize_df2_ring_tags_at_pos(tags.data(), 500, 500, 2048, 3) == 0, "sanitize empty ring == 0");

        // Under-filled ring: 8 valid tokens, then 31 valid tokens (< 32 threshold).
        for (int64_t fill : {int64_t(8), int64_t(31)}) {
            std::fill(tags.begin(), tags.end(), int64_t(-1));
            for (int64_t p = 100 - fill; p < 100; ++p) tags[size_t(p % kRing)] = mk_tag(4, p);
            const int64_t got = p::sanitize_df2_ring_tags_at_pos(tags.data(), 100, 100, 2048, 4);
            check(got == fill, "sanitize under-filled ring exact warm count");
            for (int64_t s = 0; s < kRing; ++s) {
                const bool want = (s >= 100 - fill && s < 100);
                check(want ? (tags[size_t(s)] == mk_tag(4, s)) : (tags[size_t(s)] == -1),
                      "sanitize under-filled ring slot state");
            }
        }

        // Swiss-cheese gapped ring: [0, 100) + hole [100, 553) + [553, 1000) -> returns 447 & wipes [0, 100) to -1.
        {
            std::fill(tags.begin(), tags.end(), int64_t(-1));
            for (int64_t p = 0; p < 100; ++p) tags[size_t(p % kRing)] = mk_tag(7, p);
            for (int64_t p = 553; p < 1000; ++p) tags[size_t(p % kRing)] = mk_tag(7, p);
            // Also inject a wrong-epoch tag and a wrong-slot tag outside the valid suffix.
            tags[1200] = mk_tag(6, 1200);
            tags[1300] = mk_tag(7, 800);
            const int64_t got = p::sanitize_df2_ring_tags_at_pos(tags.data(), 1000, 1000, 2048, 7);
            check(got == 447, "sanitize swiss-cheese returns 447");
            for (int64_t s = 0; s < kRing; ++s) {
                if (s >= 553 && s < 1000) {
                    check(tags[size_t(s)] == mk_tag(7, s), "sanitize swiss-cheese preserves contiguous suffix");
                } else {
                    check(tags[size_t(s)] == -1, "sanitize swiss-cheese wipes pre-hole/wrong-epoch/wrong-slot tags");
                }
            }
        }

        // kRing wraparound: pos=2050, synced=2080 across kRing=2064 with [32, 2080) populated.
        // Must return 2018 (= 2050 - 32), preserve [32, 2050), and wipe [2050, 2080) (slots 2050..2063 & 0..15).
        {
            std::fill(tags.begin(), tags.end(), int64_t(-1));
            for (int64_t p = 32; p < 2080; ++p) tags[size_t(p % kRing)] = mk_tag(5, p);
            const int64_t got = p::sanitize_df2_ring_tags_at_pos(tags.data(), 2050, 2080, 2048, 5);
            check(got == 2018, "sanitize kRing wraparound returns 2018");
            for (int64_t s = 0; s < kRing; ++s) {
                if (s >= 32 && s < 2050) {
                    check(tags[size_t(s)] == mk_tag(5, s), "sanitize wraparound preserves [32, 2050)");
                } else {
                    check(tags[size_t(s)] == -1, "sanitize wraparound wipes [2050, 2080) and [16, 32)");
                }
            }
        }
    }

    // 4) Legacy contiguous multi-slot (`init_slot_rings`) round-trip on slot 0 and slot 2.
    {
        ScopedEnv kv_env("STRATA_POLY_DF2_KV_FP16", "1");
        DFlash2Drafter d_ms;
        DFlash2Drafter::LoadOptions opts;
        opts.quant = DFlash2Drafter::WeightQuant::kBF16;
        std::string err;
        if (!d_ms.load(model_dir, 0, err, opts) ||
            !d_ms.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) ||
            !d_ms.bind_head(d_head.ptr, p::kTypeF32, V, {}, err) ||
            !d_ms.init_slot_rings(4, err)) {
            std::printf("FAIL ring_snapshot(ms) setup: %s\n", err.c_str());
            return 1;
        }
        const size_t rbytes = d_ms.slot_ring_bytes();
        std::vector<uint8_t> buf2(rbytes, 0);
        int32_t ep2 = -1;
        check(!d_ms.save_slot_ring_host(4, buf2.data(), ep2, err), "ms save oob rejected");
        check(!d_ms.load_slot_ring_host(4, buf2.data(), 1, err), "ms load oob rejected");

        constexpr int n_ctx = 32;
        const int nd = d_ms.block_size() - 1;
        Buffer d_taps2(rand_f32(size_t(n_ctx) * TAP_N, 8855u, 0.5f));
        if (!d_ms.context_slot(2, d_taps2.as(), n_ctx, 0, err)) {
            std::printf("FAIL ring_snapshot(ms) context_slot(2): %s\n", err.c_str());
            return 1;
        }
        std::vector<int32_t> ref_t2(nd, -1), got_t2(nd, -1);
        std::vector<float> ref_p2(nd, -1.0f), got_p2(nd, -1.0f);
        DFlash2Drafter::SlotDraftItem item{2, nullptr, 0, n_ctx, 23, ref_t2.data(), ref_p2.data()};
        if (!d_ms.draft_slots(&item, 1, nd, err) ||
            !d_ms.save_slot_ring_host(2, buf2.data(), ep2, err)) {
            std::printf("FAIL ring_snapshot(ms) ref/save: %s\n", err.c_str());
            return 1;
        }
        d_ms.reset_slot(2);
        if (!d_ms.load_slot_ring_host(2, buf2.data(), ep2, err)) {
            std::printf("FAIL ring_snapshot(ms) load: %s\n", err.c_str());
            return 1;
        }
        item.drafts = got_t2.data();
        item.probs = got_p2.data();
        if (!d_ms.draft_slots(&item, 1, nd, err)) {
            std::printf("FAIL ring_snapshot(ms) restored draft_slots: %s\n", err.c_str());
            return 1;
        }
        for (int j = 0; j < nd; ++j) {
            if (got_t2[j] != ref_t2[j]) ++tok_mm;
            max_perr = std::max(max_perr, std::fabs(got_p2[j] - ref_p2[j]));
        }
    }

    if (tok_mm > 0 || max_perr > 0.0f) ++bad;
    std::printf("[%s] DFlash2 Metal ring snapshot round-trip + STRATA_METAL_DF2_RING_CACHE policy: "
                "tok_mm=%d max_perr=%.2e bad=%d\n",
                bad == 0 ? "PASS" : "FAIL", tok_mm, max_perr, bad);
    return bad;
}

int test_dflash2_copy_slot_many_parity(const std::string& model_dir) {
    using p::DFlash2Drafter;
    ScopedEnv batch_env("STRATA_METAL_COPY_SEQ_DF2_BATCH", "1");
    ScopedEnv kv1("STRATA_POLY_DF2_KV_FP16", "1");
    ScopedEnv ab1("STRATA_METAL_DF2_ATTN_BATCH", "1");

    constexpr int N = 512, V = 256, TAP_N = 2 * N;
    constexpr int kSlots = 8;
    auto h_embed = rand_f32(size_t(V) * N, 9101u, 0.4f);
    auto h_head = rand_f32(size_t(V) * N, 9102u, 0.3f);
    Buffer d_embed(h_embed), d_head(h_head);

    auto setup = [&](DFlash2Drafter& d) -> bool {
        DFlash2Drafter::LoadOptions opts;
        opts.quant = DFlash2Drafter::WeightQuant::kBF16;
        std::string err;
        if (!d.load(model_dir, 0, err, opts)) {
            std::printf("FAIL copy_slot_many load: %s\n", err.c_str());
            return false;
        }
        return d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) &&
               d.bind_head(d_head.ptr, p::kTypeF32, V, {}, err) &&
               d.prepare(nullptr, err);
    };

    int bad = 0;
    std::string err;

    // 1) Warm copy_slot_many(0, {1..7}, src_empty=false) vs per-slot copy_slot(0, i)
    {
        DFlash2Drafter d_many, d_ref;
        if (!setup(d_many) || !setup(d_ref)) return 1;
        const int nd = d_many.block_size() - 1;
        auto h_seed = rand_f32(size_t(12) * TAP_N, 9110u, 0.5f);
        Buffer d_seed(h_seed);
        if (!d_many.context_slot(0, d_seed.as(), 12, 0, err) ||
            !d_ref.context_slot(0, d_seed.as(), 12, 0, err)) {
            std::printf("FAIL copy_slot_many(warm) seed0: %s\n", err.c_str());
            return 1;
        }
        std::vector<int> dsts = {1, 2, 3, 4, 5, 6, 7};
        if (!d_many.copy_slot_many(0, dsts, /*src_empty=*/false, err)) {
            std::printf("FAIL copy_slot_many(warm): %s\n", err.c_str());
            return 1;
        }
        for (int to : dsts) {
            if (!d_ref.copy_slot(0, to, err)) {
                std::printf("FAIL copy_slot_many(warm) ref copy_slot(%d): %s\n", to, err.c_str());
                return 1;
            }
        }
        float* land_m = d_many.batch_landing(err);
        float* land_r = d_ref.batch_landing(err);
        if (!land_m || !land_r) return 1;
        auto h_new = rand_f32(size_t(kSlots * 3) * TAP_N, 9120u, 0.45f);
        ck(g::memcpy_sync(land_m, h_new.data(), h_new.size() * sizeof(float), g::kHostToDevice));
        ck(g::memcpy_sync(land_r, h_new.data(), h_new.size() * sizeof(float), g::kHostToDevice));
        DFlash2Drafter::BatchSlotReq reqs[kSlots]{};
        for (int i = 0; i < kSlots; ++i) {
            reqs[i] = {i, i * 3, 3, 12, 17 + i * 19};
        }
        std::vector<int32_t> tm(size_t(kSlots * nd), -1), tr(size_t(kSlots * nd), -1);
        std::vector<float> pm(size_t(kSlots * nd), -1.0f), pr(size_t(kSlots * nd), -1.0f);
        if (!d_many.draft_batch(land_m, reqs, kSlots, tm.data(), pm.data(), nd, err) ||
            !d_ref.draft_batch(land_r, reqs, kSlots, tr.data(), pr.data(), nd, err)) {
            std::printf("FAIL copy_slot_many(warm) draft_batch: %s\n", err.c_str());
            return 1;
        }
        int tok_mm = 0;
        float max_perr = 0.0f;
        for (size_t i = 0; i < tm.size(); ++i) {
            if (tm[i] != tr[i]) ++tok_mm;
            max_perr = std::max(max_perr, std::fabs(pm[i] - pr[i]));
        }
        if (tok_mm > 0 || max_perr > 1e-5f) ++bad;
        std::printf("[%s] DFlash2 copy_slot_many(warm, 7 dsts): tok_mm=%d max_perr=%.2e\n",
                    (tok_mm == 0 && max_perr <= 1e-5f) ? "PASS" : "FAIL", tok_mm, max_perr);
    }

    // 2) Empty copy_slot_many(0, {1..6}, src_empty=true): invalidates owned slots 1..3, skips alloc for unowned 4..6
    {
        DFlash2Drafter d_many, d_ref;
        if (!setup(d_many) || !setup(d_ref)) return 1;
        const int nd = d_many.block_size() - 1;
        // Pre-populate stale context into slots 1..3 ONLY (leaving 4..6 unowned!)
        auto h_stale = rand_f32(size_t(16) * TAP_N, 9130u, 0.9f);
        Buffer d_stale(h_stale);
        for (int s_id : {1, 2, 3}) {
            if (!d_many.context_slot(s_id, d_stale.as(), 16, 0, err) ||
                !d_ref.context_slot(s_id, d_stale.as(), 16, 0, err)) {
                std::printf("FAIL copy_slot_many(empty) stale slot %d: %s\n", s_id, err.c_str());
                return 1;
            }
        }
        const uint64_t vram_before_empty = d_many.vram_bytes();
        std::vector<int> dsts = {1, 2, 3, 4, 5, 6};
        if (!d_many.copy_slot_many(0, dsts, /*src_empty=*/true, err)) {
            std::printf("FAIL copy_slot_many(empty): %s\n", err.c_str());
            return 1;
        }
        const uint64_t vram_after_empty = d_many.vram_bytes();
        if (vram_after_empty != vram_before_empty) {
            std::printf("FAIL copy_slot_many(empty) allocated VRAM (%llu -> %llu) for unowned slots!\n",
                        (unsigned long long) vram_before_empty, (unsigned long long) vram_after_empty);
            ++bad;
        }
        for (int to : dsts) d_ref.reset_slot(to);

        // Ingest fresh context at pos0=12 into slots 1..6 via context_slot_async:
        // d_many runs with STRATA_METAL_COPY_SEQ_DF2_BATCH=1 (fast ensure_slot), d_ref with =0 (legacy ensure_slot).
        std::vector<std::unique_ptr<Buffer>> d_fresh;
        for (int idx = 0; idx < 6; ++idx) {
            const int s_id = idx + 1;
            auto h_fr = rand_f32(size_t(6) * TAP_N, 9140u + uint32_t(idx), 0.35f);
            d_fresh.push_back(std::make_unique<Buffer>(h_fr));
            setenv("STRATA_METAL_COPY_SEQ_DF2_BATCH", "1", 1);
            const bool ok_m = d_many.context_slot_async(s_id, d_fresh.back()->as(), 6, 12, err);
            setenv("STRATA_METAL_COPY_SEQ_DF2_BATCH", "0", 1);
            const bool ok_r = d_ref.context_slot_async(s_id, d_fresh.back()->as(), 6, 12, err);
            setenv("STRATA_METAL_COPY_SEQ_DF2_BATCH", "1", 1);
            if (!ok_m || !ok_r) {
                std::printf("FAIL copy_slot_many(empty) context_slot_async(%d): %s\n", s_id, err.c_str());
                return 1;
            }
        }
        d_many.flush_async();
        d_ref.flush_async();

        float* land_m = d_many.batch_landing(err);
        float* land_r = d_ref.batch_landing(err);
        if (!land_m || !land_r) return 1;
        DFlash2Drafter::BatchSlotReq reqs[6]{};
        for (int idx = 0; idx < 6; ++idx) {
            reqs[idx] = {idx + 1, 0, 0, 18, 23 + idx * 17};
        }
        std::vector<int32_t> tm(size_t(6 * nd), -1), tr(size_t(6 * nd), -1);
        std::vector<float> pm(size_t(6 * nd), -1.0f), pr(size_t(6 * nd), -1.0f);
        if (!d_many.draft_batch(land_m, reqs, 6, tm.data(), pm.data(), nd, err) ||
            !d_ref.draft_batch(land_r, reqs, 6, tr.data(), pr.data(), nd, err)) {
            std::printf("FAIL copy_slot_many(empty) draft_batch: %s\n", err.c_str());
            return 1;
        }
        int tok_mm = 0;
        float max_perr = 0.0f;
        for (size_t i = 0; i < tm.size(); ++i) {
            if (tm[i] != tr[i]) ++tok_mm;
            max_perr = std::max(max_perr, std::fabs(pm[i] - pr[i]));
        }
        if (tok_mm > 0 || max_perr > 1e-5f) ++bad;
        std::printf("[%s] DFlash2 copy_slot_many(empty, 3 owned + 3 unowned + fast ensure_slot): "
                    "tok_mm=%d max_perr=%.2e vram_delta=%lld\n",
                    (tok_mm == 0 && max_perr <= 1e-5f && vram_after_empty == vram_before_empty) ? "PASS" : "FAIL",
                    tok_mm, max_perr, (long long) (vram_after_empty - vram_before_empty));
    }

    // 3) Regression test (Finding #1): from > 0 with bumped epoch copied to to == 0, then invalidated via src_empty=true / reset_slot(0)
    {
        DFlash2Drafter d_many, d_single, d_ref;
        if (!setup(d_many) || !setup(d_single) || !setup(d_ref)) return 1;
        const int nd = d_many.block_size() - 1;
        auto h_init = rand_f32(size_t(2) * TAP_N, 9150u, 0.25f);
        auto h_stale = rand_f32(size_t(12) * TAP_N, 9151u, 1.2f);
        auto h_fresh = rand_f32(size_t(6) * TAP_N, 9152u, 0.4f);
        Buffer d_init(h_init), d_stale(h_stale), d_fresh(h_fresh);

        // Allocate slot 1 and bump its epoch twice (0 -> 1 -> 2 > initial max_epoch=1), then stamp stale KV into slot 1.
        for (DFlash2Drafter* dp : {&d_many, &d_single}) {
            if (!dp->context_slot(1, d_init.as(), 2, 0, err)) {
                std::printf("FAIL copy_slot_many(to==0 epoch) init slot 1: %s\n", err.c_str());
                return 1;
            }
            dp->reset_slot(1);
            dp->reset_slot(1);
            if (!dp->context_slot(1, d_stale.as(), 12, 0, err)) {
                std::printf("FAIL copy_slot_many(to==0 epoch) stale slot 1: %s\n", err.c_str());
                return 1;
            }
        }
        if (!d_many.copy_slot_many(1, {0}, /*src_empty=*/false, err) ||
            !d_many.copy_slot_many(2, {0}, /*src_empty=*/true, err)) {
            std::printf("FAIL copy_slot_many(to==0 epoch) d_many: %s\n", err.c_str());
            return 1;
        }
        if (!d_single.copy_slot(1, 0, err)) {
            std::printf("FAIL copy_slot_many(to==0 epoch) d_single copy_slot: %s\n", err.c_str());
            return 1;
        }
        d_single.reset_slot(0);
        d_ref.reset_slot(0);

        // Ingest fresh context at pos0=12 into slot 0 on all three; if slot 0 collided with stale epoch 2,
        // attention will read stale pos 0..11 KV and diverge sharply from clean d_ref.
        if (!d_many.context_slot(0, d_fresh.as(), 6, 12, err) ||
            !d_single.context_slot(0, d_fresh.as(), 6, 12, err) ||
            !d_ref.context_slot(0, d_fresh.as(), 6, 12, err)) {
            std::printf("FAIL copy_slot_many(to==0 epoch) fresh slot 0: %s\n", err.c_str());
            return 1;
        }
        std::vector<int32_t> tm(size_t(nd), -1), ts(size_t(nd), -1), tr(size_t(nd), -1);
        std::vector<float> pm(size_t(nd), -1.0f), ps(size_t(nd), -1.0f), pr(size_t(nd), -1.0f);
        if (!d_many.draft_slot(0, nullptr, 0, 18, 41, tm.data(), pm.data(), err) ||
            !d_single.draft_slot(0, nullptr, 0, 18, 41, ts.data(), ps.data(), err) ||
            !d_ref.draft_slot(0, nullptr, 0, 18, 41, tr.data(), pr.data(), err)) {
            std::printf("FAIL copy_slot_many(to==0 epoch) draft_slot(0): %s\n", err.c_str());
            return 1;
        }
        int tok_mm = 0;
        float max_perr = 0.0f;
        for (int i = 0; i < nd; ++i) {
            if (tm[size_t(i)] != tr[size_t(i)] || ts[size_t(i)] != tr[size_t(i)]) ++tok_mm;
            max_perr = std::max(max_perr, std::fabs(pm[size_t(i)] - pr[size_t(i)]));
            max_perr = std::max(max_perr, std::fabs(ps[size_t(i)] - pr[size_t(i)]));
        }
        if (tok_mm > 0 || max_perr > 1e-5f) ++bad;
        std::printf("[%s] DFlash2 copy_slot/copy_slot_many(to==0 bumped epoch collision check): "
                    "tok_mm=%d max_perr=%.2e\n",
                    (tok_mm == 0 && max_perr <= 1e-5f) ? "PASS" : "FAIL", tok_mm, max_perr);
    }

    // 4) Regression test (Finding #2): multi-slot rings (init_slot_rings(4), n_rings > 1) copy_slot_many(1, {0, 2})
    {
        DFlash2Drafter d_many, d_ref;
        if (!setup(d_many) || !setup(d_ref)) return 1;
        if (!d_many.init_slot_rings(4, err) || !d_ref.init_slot_rings(4, err)) {
            std::printf("FAIL copy_slot_many(n_rings=4) init_slot_rings: %s\n", err.c_str());
            return 1;
        }
        const int nd = d_many.block_size() - 1;
        auto h_seed = rand_f32(size_t(12) * TAP_N, 9160u, 0.5f);
        auto h_step = rand_f32(size_t(3 * 2) * TAP_N, 9161u, 0.4f);
        Buffer d_seed(h_seed), d_step(h_step);

        if (!d_many.context_slot(1, d_seed.as(), 12, 0, err) ||
            !d_ref.context_slot(1, d_seed.as(), 12, 0, err)) {
            std::printf("FAIL copy_slot_many(n_rings=4) seed slot 1: %s\n", err.c_str());
            return 1;
        }
        if (!d_many.copy_slot_many(1, {0, 2}, /*src_empty=*/false, err)) {
            std::printf("FAIL copy_slot_many(n_rings=4) warm: %s\n", err.c_str());
            return 1;
        }
        if (!d_ref.copy_slot(1, 0, err) || !d_ref.copy_slot(1, 2, err)) {
            std::printf("FAIL copy_slot_many(n_rings=4) ref copy_slot: %s\n", err.c_str());
            return 1;
        }
        std::vector<int32_t> dm(size_t(3 * nd), -1), dr(size_t(3 * nd), -1);
        std::vector<float> pm(size_t(3 * nd), -1.0f), pr(size_t(3 * nd), -1.0f);
        DFlash2Drafter::SlotDraftItem im[3]{}, ir[3]{};
        for (int s_id = 0; s_id < 3; ++s_id) {
            const float* tp = d_step.as() + size_t(s_id * 2) * size_t(TAP_N);
            im[s_id] = {s_id, tp, 2, 12, 31 + s_id * 13, dm.data() + size_t(s_id * nd), pm.data() + size_t(s_id * nd)};
            ir[s_id] = {s_id, tp, 2, 12, 31 + s_id * 13, dr.data() + size_t(s_id * nd), pr.data() + size_t(s_id * nd)};
        }
        if (!d_many.draft_slots(im, 3, nd, err) || !d_ref.draft_slots(ir, 3, nd, err)) {
            std::printf("FAIL copy_slot_many(n_rings=4) draft_slots warm: %s\n", err.c_str());
            return 1;
        }
        int tok_mm = 0;
        float max_perr = 0.0f;
        for (size_t i = 0; i < dm.size(); ++i) {
            if (dm[i] != dr[i]) ++tok_mm;
            max_perr = std::max(max_perr, std::fabs(pm[i] - pr[i]));
        }

        // Also check slot 0 via single-slot draft_slot(0) (validates d_slot_epochs[0] / impl_->epoch sync)
        std::vector<int32_t> d0m(size_t(nd), -1), d0r(size_t(nd), -1);
        std::vector<float> p0m(size_t(nd), -1.0f), p0r(size_t(nd), -1.0f);
        if (!d_many.draft_slot(0, nullptr, 0, 14, 57, d0m.data(), p0m.data(), err) ||
            !d_ref.draft_slot(0, nullptr, 0, 14, 57, d0r.data(), p0r.data(), err)) {
            std::printf("FAIL copy_slot_many(n_rings=4) draft_slot(0): %s\n", err.c_str());
            return 1;
        }
        for (int i = 0; i < nd; ++i) {
            if (d0m[size_t(i)] != d0r[size_t(i)]) ++tok_mm;
            max_perr = std::max(max_perr, std::fabs(p0m[size_t(i)] - p0r[size_t(i)]));
        }

        // And validate empty invalidation on n_rings > 1
        if (!d_many.copy_slot_many(3, {0, 2}, /*src_empty=*/true, err)) {
            std::printf("FAIL copy_slot_many(n_rings=4) empty: %s\n", err.c_str());
            return 1;
        }
        d_ref.reset_slot(0);
        d_ref.reset_slot(2);
        auto h_fr = rand_f32(size_t(2 * 3) * TAP_N, 9162u, 0.35f);
        Buffer d_fr(h_fr);
        DFlash2Drafter::SlotDraftItem em[2]{}, er[2]{};
        const int eslots[2] = {0, 2};
        for (int k = 0; k < 2; ++k) {
            const float* tp = d_fr.as() + size_t(k * 3) * size_t(TAP_N);
            em[k] = {eslots[k], tp, 3, 14, 67 + k * 11, dm.data() + size_t(k * nd), pm.data() + size_t(k * nd)};
            er[k] = {eslots[k], tp, 3, 14, 67 + k * 11, dr.data() + size_t(k * nd), pr.data() + size_t(k * nd)};
        }
        if (!d_many.draft_slots(em, 2, nd, err) || !d_ref.draft_slots(er, 2, nd, err)) {
            std::printf("FAIL copy_slot_many(n_rings=4) draft_slots empty: %s\n", err.c_str());
            return 1;
        }
        for (int i = 0; i < 2 * nd; ++i) {
            if (dm[size_t(i)] != dr[size_t(i)]) ++tok_mm;
            max_perr = std::max(max_perr, std::fabs(pm[size_t(i)] - pr[size_t(i)]));
        }
        if (tok_mm > 0 || max_perr > 1e-5f) ++bad;
        std::printf("[%s] DFlash2 copy_slot_many(n_rings=4, warm {0,2} + slot0 + empty {0,2}): "
                    "tok_mm=%d max_perr=%.2e\n",
                    (tok_mm == 0 && max_perr <= 1e-5f) ? "PASS" : "FAIL", tok_mm, max_perr);
    }

    return bad;
}

// ============================================================================
// 15. block_size=16 Batch Leviathan (nd=8..15 > kMaxDrafts=7), Dynamic Realloc
//     + Graph Invalidation, and Multi-Chunk bctx.chunk_off Non-Overlap
// ============================================================================

int test_dflash2_b16_batch_leviathan() {
    using p::DFlash2Drafter;
    constexpr int kN = 512;
    constexpr int kL = 2;
    constexpr int kNH = 4;
    constexpr int kNKV = 1;
    constexpr int kI = 512;
    constexpr int kV = 256;
    constexpr int kB = 16;
    constexpr int kMaxD = kB - 1;  // 15 (> legacy kMaxDrafts == 7)
    constexpr int kTopK = DFlash2Drafter::kTopK;
    constexpr int kTapN = 2 * kN;
    constexpr int kPrefLen = 16;
    constexpr int kNumSlots = 6;
    constexpr int32_t kCanaryId = -999999;
    constexpr float kCanaryP = -77.0f;

    const std::string tmp_dir_b16 =
        (std::filesystem::temp_directory_path() / "poly_batch_df2_metal_test_model_b16_lev").string();
    struct DirCleanup {
        std::string path;
        ~DirCleanup() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    } dir_cleanup{tmp_dir_b16};

    write_synth_dflash2_dir(tmp_dir_b16, kN, kL, kNH, kNKV, kI, kV, kB, {0, 1});

    auto h_embed = rand_f32(size_t(kV) * kN, 9701u, 0.4f);
    auto h_head = rand_f32(size_t(kV) * kN, 9702u, 0.35f);
    Buffer d_embed(h_embed), d_head(h_head);

    std::vector<std::unique_ptr<Buffer>> slot_pref_taps;
    slot_pref_taps.reserve(kNumSlots);
    for (int s_id = 0; s_id < kNumSlots; ++s_id) {
        auto h_t = rand_f32(size_t(kPrefLen) * kTapN, 9710u + uint32_t(s_id) * 17u, 0.45f);
        slot_pref_taps.push_back(std::make_unique<Buffer>(h_t));
    }

    auto bind_and_seed = [&](DFlash2Drafter& d, bool graphs_on, bool codebook_q4, const char* lbl) -> bool {
        DFlash2Drafter::LoadOptions opts;
        opts.quant = DFlash2Drafter::WeightQuant::kQ8_0;
        opts.codebook_q4 = codebook_q4;
        std::string err;
        if (!d.load(tmp_dir_b16, 0, err, opts)) {
            std::printf("FAIL b16_batch_lev (%s): load: %s\n", lbl, err.c_str());
            return false;
        }
        d.set_graphs_enabled(graphs_on);
        if (!d.bind_device_embed(d_embed.ptr, p::kTypeF32, kV, err)) {
            std::printf("FAIL b16_batch_lev (%s): bind_device_embed: %s\n", lbl, err.c_str());
            return false;
        }
        if (!d.bind_head(d_head.ptr, p::kTypeF32, kV, {}, err)) {
            std::printf("FAIL b16_batch_lev (%s): bind_head: %s\n", lbl, err.c_str());
            return false;
        }
        for (int s_id = 0; s_id < kNumSlots; ++s_id) {
            if (!d.context_slot(s_id, slot_pref_taps[size_t(s_id)]->as(), kPrefLen, 0, err)) {
                std::printf("FAIL b16_batch_lev (%s): context_slot(%d): %s\n", lbl, s_id, err.c_str());
                return false;
            }
        }
        return true;
    };

    auto fill_canaries = [&](p::BatchDFlash2DrawContext& bctx, int n_guard_slots, int stride) {
        const size_t total = size_t(n_guard_slots) * size_t(stride) * size_t(kTopK);
        for (size_t i = 0; i < total; ++i) {
            bctx.q_ids[i] = kCanaryId;
            bctx.q_p[i] = kCanaryP;
        }
    };

    auto verify_canary_slot = [&](const p::BatchDFlash2DrawContext& bctx, int dst_req, int stride,
                                  const char* lbl) -> int {
        const size_t base = size_t(dst_req) * size_t(stride) * size_t(kTopK);
        const size_t count = size_t(stride) * size_t(kTopK);
        for (size_t k = 0; k < count; ++k) {
            if (bctx.q_ids[base + k] != kCanaryId || bctx.q_p[base + k] != kCanaryP) {
                std::printf("FAIL b16_batch_lev (%s): canary corrupted at slot %d elem %zu (id=%d, p=%g)\n",
                            lbl, dst_req, k, bctx.q_ids[base + k], bctx.q_p[base + k]);
                return 1;
            }
        }
        return 0;
    };

    auto verify_stochastic_slot = [&](const p::BatchDFlash2DrawContext& bctx, int dst_req, int req_i,
                                      int nd, int stride, float draw_temp,
                                      const std::vector<int32_t>& drafts, const std::vector<float>& probs,
                                      const char* lbl) -> int {
        int errs = 0;
        const size_t req_q_base = size_t(dst_req) * size_t(stride) * size_t(kTopK);
        for (int j = 0; j < nd; ++j) {
            const int32_t dtok = drafts[size_t(req_i) * size_t(stride) + size_t(j)];
            const float dprob = probs[size_t(req_i) * size_t(stride) + size_t(j)];
            if (dtok < 0 || dtok >= kV) {
                std::printf("FAIL b16_batch_lev (%s): slot %d pos %d invalid draft token %d\n",
                            lbl, dst_req, j, dtok);
                return 1;
            }
            if (!std::isfinite(dprob) || dprob <= 0.0f || dprob > 1.0001f) {
                std::printf("FAIL b16_batch_lev (%s): slot %d pos %d invalid draft prob %g\n",
                            lbl, dst_req, j, dprob);
                return 1;
            }
            double q_sum = 0.0;
            float max_qp = 0.0f;
            bool found = false;
            const size_t row_off = req_q_base + size_t(j) * size_t(kTopK);
            for (int k = 0; k < kTopK; ++k) {
                const int32_t qid = bctx.q_ids[row_off + size_t(k)];
                const float qp = bctx.q_p[row_off + size_t(k)];
                if (qid < 0 || qid >= kV) {
                    std::printf("FAIL b16_batch_lev (%s): slot %d pos %d k %d invalid q_id %d\n",
                                lbl, dst_req, j, k, qid);
                    return 1;
                }
                if (!std::isfinite(qp) || qp < 0.0f || qp > 1.0001f) {
                    std::printf("FAIL b16_batch_lev (%s): slot %d pos %d k %d invalid q_p %g\n",
                                lbl, dst_req, j, k, qp);
                    return 1;
                }
                q_sum += double(qp);
                if (qp > max_qp) max_qp = qp;
                if (qid == dtok && qp > 0.0f) found = true;
            }
            if (std::fabs(q_sum - 1.0) > 1e-4) {
                std::printf("FAIL b16_batch_lev (%s): slot %d pos %d sum(q_p)=%.6f\n",
                            lbl, dst_req, j, q_sum);
                ++errs;
                break;
            }
            if (!found) {
                std::printf("FAIL b16_batch_lev (%s): slot %d pos %d drafted tok %d missing or zero prob in q_ids\n",
                            lbl, dst_req, j, dtok);
                ++errs;
                break;
            }
            // At draw_temp == 1.0f, df2_select_batch writes out_prob = 1/z == max_k q_p[k].
            if (std::fabs(draw_temp - 1.0f) < 1e-6f && std::fabs(max_qp - dprob) > 1e-4f) {
                std::printf("FAIL b16_batch_lev (%s): slot %d pos %d T=1 max(q_p)=%g != out_prob=%g\n",
                            lbl, dst_req, j, max_qp, dprob);
                ++errs;
                break;
            }
        }
        for (int j = nd; j < stride; ++j) {
            if (drafts[size_t(req_i) * size_t(stride) + size_t(j)] != 0 ||
                probs[size_t(req_i) * size_t(stride) + size_t(j)] != 0.0f) {
                std::printf("FAIL b16_batch_lev (%s): slot %d tail pos %d draft/prob not zeroed\n",
                            lbl, dst_req, j);
                return 1;
            }
            const size_t row_off = req_q_base + size_t(j) * size_t(kTopK);
            for (int k = 0; k < kTopK; ++k) {
                if (bctx.q_ids[row_off + size_t(k)] != 0 || bctx.q_p[row_off + size_t(k)] != 0.0f) {
                    std::printf("FAIL b16_batch_lev (%s): slot %d tail pos %d k %d q not zeroed\n",
                                lbl, dst_req, j, k);
                    return 1;
                }
            }
        }
        return errs;
    };

    int bad = 0;

    // Part 1: Full DFlash2Drafter::draft_batch() with B=16, nd > 7 (C=2 nd=15, C=3 nd=10, C=3 nd=15 mixed)
    // across BF16 and Q4 codebooks, plus graph ON vs OFF parity and deterministic graph replay.
    for (int cb_q4 = 0; cb_q4 <= 1; ++cb_q4) {
        const char* cb_lbl = cb_q4 ? "cb_q4" : "cb_bf16";
        DFlash2Drafter d_on, d_off;
        if (!bind_and_seed(d_on, /*graphs_on=*/true, cb_q4 != 0, cb_lbl) ||
            !bind_and_seed(d_off, /*graphs_on=*/false, cb_q4 != 0, cb_lbl)) {
            return 1;
        }
        std::string err;
        const float* land_on = d_on.batch_landing(err);
        const float* land_off = d_off.batch_landing(err);
        if (!land_on || !land_off) {
            std::printf("FAIL b16_batch_lev (%s): batch_landing: %s\n", cb_lbl, err.c_str());
            return 1;
        }

        // Case 1a: C=2, nd=15, stride=15, graphs ON capture + replay + graphs OFF parity.
        {
            DFlash2Drafter::BatchSlotReq reqs[2]{};
            for (int i = 0; i < 2; ++i) {
                reqs[i].slot = i;
                reqs[i].row_off = 0;
                reqs[i].n_new = 0;
                reqs[i].pos0 = kPrefLen;
                reqs[i].anchor = 13 + i * 29;
            }
            const float temps[2] = {1.0f, 0.7f};
            const uint64_t seeds[2] = {0x1122334455667788ull, 0x99aabbccddeeff01ull};
            const uint64_t ctrs[2] = {101ull, 202ull};

            std::vector<int32_t> d_cap(2 * kMaxD, -1), d_rep(2 * kMaxD, -1), d_nog(2 * kMaxD, -1);
            std::vector<float> p_cap(2 * kMaxD, -1.0f), p_rep(2 * kMaxD, -1.0f), p_nog(2 * kMaxD, -1.0f);
            std::vector<int32_t> qid_cap(size_t(2 * kMaxD * kTopK));
            std::vector<float> qp_cap(size_t(2 * kMaxD * kTopK));

            auto run_c2_nd15 = [&](DFlash2Drafter& drv, const float* land,
                                   std::vector<int32_t>& out_d, std::vector<float>& out_p,
                                   std::vector<int32_t>* save_qid, std::vector<float>* save_qp,
                                   const char* sub_lbl) -> int {
                int lb = 0;
                p::BatchDFlash2DrawGuard guard;
                auto& bctx = p::batch_dflash2_draw_context();
                bctx.active = true;
                bctx.n_reqs = 2;
                bctx.chunk_off = 0;
                for (int i = 0; i < 2; ++i) {
                    bctx.draw_temp[i] = temps[i];
                    bctx.seed[i] = seeds[i];
                    bctx.counter[i] = ctrs[i];
                }
                fill_canaries(bctx, kNumSlots, kMaxD);
                if (!drv.draft_batch(land, reqs, 2, out_d.data(), out_p.data(), kMaxD, err, kMaxD)) {
                    std::printf("FAIL b16_batch_lev (%s/%s): draft_batch failed: %s\n", cb_lbl, sub_lbl, err.c_str());
                    return 1;
                }
                if (!bctx.valid || bctx.stride_d != kMaxD || bctx.top_k != kTopK) {
                    std::printf("FAIL b16_batch_lev (%s/%s): bad bctx meta (valid=%d stride=%d top_k=%d)\n",
                                cb_lbl, sub_lbl, int(bctx.valid), bctx.stride_d, bctx.top_k);
                    return 1;
                }
                for (int i = 0; i < 2; ++i) {
                    lb += verify_stochastic_slot(bctx, i, i, kMaxD, kMaxD, temps[i], out_d, out_p, sub_lbl);
                }
                for (int s_id = 2; s_id < kNumSlots; ++s_id) {
                    lb += verify_canary_slot(bctx, s_id, kMaxD, sub_lbl);
                }
                if (save_qid) std::memcpy(save_qid->data(), bctx.q_ids, save_qid->size() * sizeof(int32_t));
                if (save_qp) std::memcpy(save_qp->data(), bctx.q_p, save_qp->size() * sizeof(float));
                return lb;
            };

            bad += run_c2_nd15(d_on, land_on, d_cap, p_cap, &qid_cap, &qp_cap, "c2_nd15_cap");
            std::vector<int32_t> qid_rep(qid_cap.size()), qid_nog(qid_cap.size());
            std::vector<float> qp_rep(qp_cap.size()), qp_nog(qp_cap.size());
            bad += run_c2_nd15(d_on, land_on, d_rep, p_rep, &qid_rep, &qp_rep, "c2_nd15_replay");
            bad += run_c2_nd15(d_off, land_off, d_nog, p_nog, &qid_nog, &qp_nog, "c2_nd15_nograph");

            if (d_cap != d_rep || p_cap != p_rep || qid_cap != qid_rep || qp_cap != qp_rep) {
                std::printf("FAIL b16_batch_lev (%s): C=2 nd=15 graph replay drifted\n", cb_lbl);
                ++bad;
            }
            if (d_cap != d_nog || p_cap != p_nog || qid_cap != qid_nog || qp_cap != qp_nog) {
                std::printf("FAIL b16_batch_lev (%s): C=2 nd=15 graphs ON vs OFF drifted\n", cb_lbl);
                ++bad;
            }
        }

        // Case 1b: C=3, nd=10 (> 7, < stride=15 -> verifies tail zeroing too).
        {
            constexpr int kC3 = 3;
            constexpr int kNd10 = 10;
            DFlash2Drafter::BatchSlotReq reqs[kC3]{};
            for (int i = 0; i < kC3; ++i) {
                reqs[i].slot = i;
                reqs[i].row_off = 0;
                reqs[i].n_new = 0;
                reqs[i].pos0 = kPrefLen;
                reqs[i].anchor = 19 + i * 23;
            }
            const float temps[kC3] = {0.9f, 1.0f, 0.6f};
            std::vector<int32_t> drafts(size_t(kC3 * kMaxD), -1);
            std::vector<float> probs(size_t(kC3 * kMaxD), -1.0f);

            p::BatchDFlash2DrawGuard guard;
            auto& bctx = p::batch_dflash2_draw_context();
            bctx.active = true;
            bctx.n_reqs = kC3;
            bctx.chunk_off = 0;
            for (int i = 0; i < kC3; ++i) {
                bctx.draw_temp[i] = temps[i];
                bctx.seed[i] = 0x5500ull + uint64_t(i);
                bctx.counter[i] = 300ull + uint64_t(i * 16);
            }
            fill_canaries(bctx, kNumSlots, kMaxD);
            if (!d_on.draft_batch(land_on, reqs, kC3, drafts.data(), probs.data(), kMaxD, err, kNd10)) {
                std::printf("FAIL b16_batch_lev (%s/c3_nd10): draft_batch failed: %s\n", cb_lbl, err.c_str());
                ++bad;
            } else if (!bctx.valid || bctx.stride_d != kMaxD || bctx.top_k != kTopK) {
                std::printf("FAIL b16_batch_lev (%s/c3_nd10): bad bctx meta\n", cb_lbl);
                ++bad;
            } else {
                for (int i = 0; i < kC3; ++i) {
                    bad += verify_stochastic_slot(bctx, i, i, kNd10, kMaxD, temps[i], drafts, probs, "c3_nd10");
                }
                for (int s_id = kC3; s_id < kNumSlots; ++s_id) {
                    bad += verify_canary_slot(bctx, s_id, kMaxD, "c3_nd10");
                }
            }
        }

        // Case 1c: C=3, nd=15, mixed batch (slot 1 greedy temp=0, slots 0 & 2 stochastic).
        {
            constexpr int kC3 = 3;
            DFlash2Drafter::BatchSlotReq reqs[kC3]{};
            for (int i = 0; i < kC3; ++i) {
                reqs[i].slot = i;
                reqs[i].row_off = 0;
                reqs[i].n_new = 0;
                reqs[i].pos0 = kPrefLen;
                reqs[i].anchor = 7 + i * 31;
            }
            const float temps[kC3] = {0.8f, 0.0f, 1.0f};
            std::vector<int32_t> drafts(size_t(kC3 * kMaxD), -1);
            std::vector<float> probs(size_t(kC3 * kMaxD), -1.0f);

            p::BatchDFlash2DrawGuard guard;
            auto& bctx = p::batch_dflash2_draw_context();
            bctx.active = true;
            bctx.n_reqs = kC3;
            bctx.chunk_off = 0;
            for (int i = 0; i < kC3; ++i) {
                bctx.draw_temp[i] = temps[i];
                bctx.seed[i] = 0x7700ull + uint64_t(i);
                bctx.counter[i] = 500ull + uint64_t(i * 16);
            }
            fill_canaries(bctx, kNumSlots, kMaxD);
            if (!d_on.draft_batch(land_on, reqs, kC3, drafts.data(), probs.data(), kMaxD, err, kMaxD)) {
                std::printf("FAIL b16_batch_lev (%s/c3_nd15_mixed): draft_batch failed: %s\n", cb_lbl, err.c_str());
                ++bad;
            } else if (!bctx.valid || bctx.stride_d != kMaxD || bctx.top_k != kTopK) {
                std::printf("FAIL b16_batch_lev (%s/c3_nd15_mixed): bad bctx meta\n", cb_lbl);
                ++bad;
            } else {
                bad += verify_stochastic_slot(bctx, 0, 0, kMaxD, kMaxD, temps[0], drafts, probs, "c3_nd15_mixed");
                bad += verify_canary_slot(bctx, 1, kMaxD, "c3_nd15_mixed_greedy");
                bad += verify_stochastic_slot(bctx, 2, 2, kMaxD, kMaxD, temps[2], drafts, probs, "c3_nd15_mixed");
                for (int s_id = kC3; s_id < kNumSlots; ++s_id) {
                    bad += verify_canary_slot(bctx, s_id, kMaxD, "c3_nd15_mixed");
                }
            }
        }
    }

    // Part 2: Dynamic nd (4 -> 15) and n_reqs expansion past initial BatchWork cap (2 -> 4 -> 5 -> 2)
    // with Metal graphs ON (exercises BatchWork growth + leviathan reallocation across cap_reqs expansion
    // and graph invalidation/rebuild).
    DFlash2Drafter d_grow;
    if (!bind_and_seed(d_grow, /*graphs_on=*/true, /*codebook_q4=*/false, "grow")) return 1;
    std::string err;
    const float* land_grow = d_grow.batch_landing(err);
    if (!land_grow) {
        std::printf("FAIL b16_batch_lev (grow): batch_landing: %s\n", err.c_str());
        return 1;
    }
    {
        auto run_grow_step = [&](int c, int nd, const char* step_lbl,
                                 std::vector<int32_t>* out_d_save = nullptr,
                                 std::vector<int32_t>* out_qid_save = nullptr,
                                 std::vector<float>* out_qp_save = nullptr) -> int {
            int lb = 0;
            std::vector<DFlash2Drafter::BatchSlotReq> reqs(static_cast<size_t>(c));
            for (int i = 0; i < c; ++i) {
                reqs[size_t(i)].slot = i;
                reqs[size_t(i)].row_off = 0;
                reqs[size_t(i)].n_new = 0;
                reqs[size_t(i)].pos0 = kPrefLen;
                reqs[size_t(i)].anchor = 21 + i * 19;
            }
            std::vector<int32_t> drafts(size_t(c * kMaxD), -1);
            std::vector<float> probs(size_t(c * kMaxD), -1.0f);

            p::BatchDFlash2DrawGuard guard;
            auto& bctx = p::batch_dflash2_draw_context();
            bctx.active = true;
            bctx.n_reqs = c;
            bctx.chunk_off = 0;
            for (int i = 0; i < c; ++i) {
                bctx.draw_temp[i] = (i % 2 == 0) ? 1.0f : 0.75f;
                bctx.seed[i] = 0xabcd0000ull + uint64_t(i);
                bctx.counter[i] = 700ull + uint64_t(i * 32);
            }
            fill_canaries(bctx, kNumSlots, kMaxD);
            if (!d_grow.draft_batch(land_grow, reqs.data(), c, drafts.data(), probs.data(), kMaxD, err, nd)) {
                std::printf("FAIL b16_batch_lev (%s): draft_batch failed: %s\n", step_lbl, err.c_str());
                return 1;
            }
            if (!bctx.valid || bctx.stride_d != kMaxD || bctx.top_k != kTopK) {
                std::printf("FAIL b16_batch_lev (%s): bad bctx meta\n", step_lbl);
                return 1;
            }
            for (int i = 0; i < c; ++i) {
                lb += verify_stochastic_slot(bctx, i, i, nd, kMaxD, bctx.draw_temp[i], drafts, probs, step_lbl);
            }
            for (int s_id = c; s_id < kNumSlots; ++s_id) {
                lb += verify_canary_slot(bctx, s_id, kMaxD, step_lbl);
            }
            if (out_d_save) *out_d_save = drafts;
            if (out_qid_save) {
                out_qid_save->assign(bctx.q_ids, bctx.q_ids + size_t(c * kMaxD * kTopK));
            }
            if (out_qp_save) {
                out_qp_save->assign(bctx.q_p, bctx.q_p + size_t(c * kMaxD * kTopK));
            }
            return lb;
        };

        bad += run_grow_step(2, 4, "grow_c2_nd4");
        bad += run_grow_step(2, 15, "grow_c2_nd15");
        bad += run_grow_step(4, 15, "grow_c4_nd15");
        std::vector<int32_t> d5_a, d5_b, qid5_a, qid5_b;
        std::vector<float> qp5_a, qp5_b;
        bad += run_grow_step(5, 15, "grow_c5_nd15_realloc", &d5_a, &qid5_a, &qp5_a);
        bad += run_grow_step(5, 15, "grow_c5_nd15_replay", &d5_b, &qid5_b, &qp5_b);
        if (d5_a != d5_b || qid5_a != qid5_b || qp5_a != qp5_b) {
            std::printf("FAIL b16_batch_lev (grow_c5_nd15): post-realloc graph replay drifted\n");
            ++bad;
        }
        // Re-run C=2 nd=15 after C=5 realloc to confirm old C=2 graph was invalidated (no stale pointers).
        bad += run_grow_step(2, 15, "grow_c2_nd15_post_realloc");
    }

    // Part 3: Multi-chunk bctx.chunk_off non-overlap + bit-for-bit parity vs unchunked 1x4 (including
    // capture_unary = true) + RAII cleanup + LevFailGuard invalidation & signed-overflow guard tests.
    {
        constexpr int kTotalReqs = 4;
        constexpr int kChunk = 2;
        constexpr int kNd12 = 12;
        const float temps[kTotalReqs] = {1.0f, 0.75f, 0.85f, 1.0f};
        DFlash2Drafter::BatchSlotReq reqs[kTotalReqs]{};
        for (int i = 0; i < kTotalReqs; ++i) {
            reqs[i].slot = i;
            reqs[i].row_off = 0;
            reqs[i].n_new = 0;
            reqs[i].pos0 = kPrefLen;
            reqs[i].anchor = 33 + i * 17;
        }

        // Dedicated BF16 + FP32-KV drafter guarantees row-independent GEMM and fixed per-slot attention
        // across n=2 vs n=4 so 2x2 chunked vs 1x4 unchunked must be bit-for-bit identical on all Macs.
        DFlash2Drafter d_chunk;
        {
            ScopedEnv kv0("STRATA_POLY_DF2_KV_FP16", "0");
            DFlash2Drafter::LoadOptions opts;
            opts.quant = DFlash2Drafter::WeightQuant::kBF16;
            opts.codebook_q4 = false;
            if (!d_chunk.load(tmp_dir_b16, 0, err, opts) ||
                !d_chunk.bind_device_embed(d_embed.ptr, p::kTypeF32, kV, err) ||
                !d_chunk.bind_head(d_head.ptr, p::kTypeF32, kV, {}, err)) {
                std::printf("FAIL b16_batch_lev (chunk_bf16): load/bind: %s\n", err.c_str());
                return 1;
            }
            d_chunk.set_graphs_enabled(true);
            for (int s_id = 0; s_id < kNumSlots; ++s_id) {
                if (!d_chunk.context_slot(s_id, slot_pref_taps[size_t(s_id)]->as(), kPrefLen, 0, err)) {
                    std::printf("FAIL b16_batch_lev (chunk_bf16): context_slot(%d): %s\n", s_id, err.c_str());
                    return 1;
                }
            }
        }
        const float* land_chunk = d_chunk.batch_landing(err);
        if (!land_chunk) {
            std::printf("FAIL b16_batch_lev (chunk_bf16): batch_landing: %s\n", err.c_str());
            return 1;
        }

        // Reference: single 1x4 unchunked call with capture_unary = true.
        const size_t total_q_elems = static_cast<size_t>(kTotalReqs) * static_cast<size_t>(kMaxD) *
                                     static_cast<size_t>(kTopK);
        const size_t total_u_elems = static_cast<size_t>(kTotalReqs) * static_cast<size_t>(kMaxD);
        std::vector<int32_t> ref_drafts(static_cast<size_t>(kTotalReqs * kMaxD), -1);
        std::vector<float> ref_probs(static_cast<size_t>(kTotalReqs * kMaxD), -1.0f);
        std::vector<int32_t> ref_q_ids(total_q_elems, 0);
        std::vector<float> ref_q_p(total_q_elems, 0.0f);
        std::vector<float> ref_unary(total_u_elems, 0.0f);
        {
            p::BatchDFlash2DrawGuard guard;
            auto& bctx = p::batch_dflash2_draw_context();
            bctx.active = true;
            bctx.capture_unary = true;
            bctx.n_reqs = kTotalReqs;
            bctx.chunk_off = 0;
            for (int i = 0; i < kTotalReqs; ++i) {
                bctx.draw_temp[i] = temps[i];
                bctx.seed[i] = 0xfeed0000ull + uint64_t(i);
                bctx.counter[i] = 900ull + uint64_t(i * 16);
            }
            fill_canaries(bctx, kNumSlots, kMaxD);
            for (size_t k = 0; k < static_cast<size_t>(kNumSlots * kMaxD); ++k) bctx.unary_max[k] = kCanaryP;
            if (!d_chunk.draft_batch(land_chunk, reqs, kTotalReqs, ref_drafts.data(), ref_probs.data(),
                                     kMaxD, err, kNd12)) {
                std::printf("FAIL b16_batch_lev (ref_1x4): draft_batch failed: %s\n", err.c_str());
                ++bad;
            } else {
                if (!bctx.valid || !bctx.unary_valid || bctx.unary_failed ||
                    bctx.stride_d != kMaxD || bctx.top_k != kTopK) {
                    std::printf("FAIL b16_batch_lev (ref_1x4): bad bctx meta (valid=%d uvalid=%d ufail=%d)\n",
                                int(bctx.valid), int(bctx.unary_valid), int(bctx.unary_failed));
                    ++bad;
                }
                for (int i = 0; i < kTotalReqs; ++i) {
                    bad += verify_stochastic_slot(bctx, i, i, kNd12, kMaxD, temps[i], ref_drafts, ref_probs, "ref_1x4");
                    const size_t u_base = static_cast<size_t>(i) * static_cast<size_t>(kMaxD);
                    for (int j = 0; j < kNd12; ++j) {
                        const float um = bctx.unary_max[u_base + static_cast<size_t>(j)];
                        if (!std::isfinite(um) || um <= 0.0f || um > 1.0001f) {
                            std::printf("FAIL b16_batch_lev (ref_1x4): bad unary_max[%d,%d]=%g\n", i, j, um);
                            ++bad;
                            break;
                        }
                    }
                    for (int j = kNd12; j < kMaxD; ++j) {
                        if (bctx.unary_max[u_base + static_cast<size_t>(j)] != 0.0f) {
                            std::printf("FAIL b16_batch_lev (ref_1x4): tail unary_max[%d,%d] not zeroed\n", i, j);
                            ++bad;
                            break;
                        }
                    }
                }
                std::memcpy(ref_q_ids.data(), bctx.q_ids, total_q_elems * sizeof(int32_t));
                std::memcpy(ref_q_p.data(), bctx.q_p, total_q_elems * sizeof(float));
                std::memcpy(ref_unary.data(), bctx.unary_max, total_u_elems * sizeof(float));
            }
        }

        // Split 2x2 chunked run with capture_unary = true: verify non-overlap snapshot + bit-exact parity vs 1x4.
        std::vector<int32_t> chunk_drafts(static_cast<size_t>(kTotalReqs * kMaxD), -1);
        std::vector<float> chunk_probs(static_cast<size_t>(kTotalReqs * kMaxD), -1.0f);
        {
            p::BatchDFlash2DrawGuard guard;
            auto& bctx = p::batch_dflash2_draw_context();
            bctx.active = true;
            bctx.capture_unary = true;
            bctx.n_reqs = kTotalReqs;
            for (int i = 0; i < kTotalReqs; ++i) {
                bctx.draw_temp[i] = temps[i];
                bctx.seed[i] = 0xfeed0000ull + uint64_t(i);
                bctx.counter[i] = 900ull + uint64_t(i * 16);
            }
            fill_canaries(bctx, kNumSlots, kMaxD);
            for (size_t k = 0; k < static_cast<size_t>(kNumSlots * kMaxD); ++k) bctx.unary_max[k] = kCanaryP;

            // Chunk 1: slots 0, 1
            bctx.chunk_off = 0;
            if (!d_chunk.draft_batch(land_chunk, reqs, kChunk, chunk_drafts.data(), chunk_probs.data(),
                                     kMaxD, err, kNd12)) {
                std::printf("FAIL b16_batch_lev (chunk1): draft_batch failed: %s\n", err.c_str());
                ++bad;
            } else {
                if (!bctx.valid || !bctx.unary_valid || bctx.unary_failed ||
                    bctx.stride_d != kMaxD || bctx.top_k != kTopK) {
                    std::printf("FAIL b16_batch_lev (chunk1): bad bctx meta\n");
                    ++bad;
                }
                for (int s_id = kChunk; s_id < kNumSlots; ++s_id) {
                    bad += verify_canary_slot(bctx, s_id, kMaxD, "chunk1_untouched");
                }

                // Snapshot slots 0..1 before chunk 2 runs.
                const size_t snap_q_elems = static_cast<size_t>(kChunk) * static_cast<size_t>(kMaxD) *
                                            static_cast<size_t>(kTopK);
                const size_t snap_u_elems = static_cast<size_t>(kChunk) * static_cast<size_t>(kMaxD);
                std::vector<int32_t> snap_ids(bctx.q_ids, bctx.q_ids + snap_q_elems);
                std::vector<float> snap_p(bctx.q_p, bctx.q_p + snap_q_elems);
                std::vector<float> snap_u(bctx.unary_max, bctx.unary_max + snap_u_elems);

                // Chunk 2: slots 2, 3
                bctx.chunk_off = kChunk;
                if (!d_chunk.draft_batch(land_chunk, reqs + kChunk, kChunk,
                                         chunk_drafts.data() + static_cast<size_t>(kChunk * kMaxD),
                                         chunk_probs.data() + static_cast<size_t>(kChunk * kMaxD),
                                         kMaxD, err, kNd12)) {
                    std::printf("FAIL b16_batch_lev (chunk2): draft_batch failed: %s\n", err.c_str());
                    ++bad;
                } else {
                    if (!bctx.valid || !bctx.unary_valid || bctx.unary_failed ||
                        bctx.stride_d != kMaxD || bctx.top_k != kTopK) {
                        std::printf("FAIL b16_batch_lev (chunk2): bad bctx meta\n");
                        ++bad;
                    }
                    if (std::memcmp(bctx.q_ids, snap_ids.data(), snap_q_elems * sizeof(int32_t)) != 0 ||
                        std::memcmp(bctx.q_p, snap_p.data(), snap_q_elems * sizeof(float)) != 0 ||
                        std::memcmp(bctx.unary_max, snap_u.data(), snap_u_elems * sizeof(float)) != 0) {
                        std::printf("FAIL b16_batch_lev (chunk2): overwritten slots 0..1 in bctx!\n");
                        ++bad;
                    }
                    if (chunk_drafts != ref_drafts || chunk_probs != ref_probs ||
                        std::memcmp(bctx.q_ids, ref_q_ids.data(), total_q_elems * sizeof(int32_t)) != 0 ||
                        std::memcmp(bctx.q_p, ref_q_p.data(), total_q_elems * sizeof(float)) != 0 ||
                        std::memcmp(bctx.unary_max, ref_unary.data(), total_u_elems * sizeof(float)) != 0) {
                        std::printf("FAIL b16_batch_lev (chunk2_vs_1x4): 2x2 chunked diverged from 1x4 ref!\n");
                        ++bad;
                    }
                    for (int s_id = kTotalReqs; s_id < kNumSlots; ++s_id) {
                        bad += verify_canary_slot(bctx, s_id, kMaxD, "chunk2_tail_canary");
                        const size_t u_base = static_cast<size_t>(s_id) * static_cast<size_t>(kMaxD);
                        for (int j = 0; j < kMaxD; ++j) {
                            if (bctx.unary_max[u_base + static_cast<size_t>(j)] != kCanaryP) {
                                std::printf("FAIL b16_batch_lev (chunk2_tail_unary): corrupted slot %d pos %d\n",
                                            s_id, j);
                                ++bad;
                                break;
                            }
                        }
                    }
                }
            }
        }
        const auto& bctx_after = p::batch_dflash2_draw_context();
        if (bctx_after.active || bctx_after.valid || bctx_after.unary_valid ||
            bctx_after.n_reqs != 0 || bctx_after.chunk_off != 0) {
            std::printf("FAIL b16_batch_lev (cleanup): bctx not cleared after BatchDFlash2DrawGuard exit\n");
            ++bad;
        }

        // LevFailGuard negative test (a): chunk 1 succeeds (valid=true, unary_valid=true), then chunk 2 hits
        // out-of-range chunk_off (including INT_MAX overflow-safety check) -> use_batch_lev=false returns true,
        // and LevFailGuard MUST clear valid=false, unary_valid=false, unary_failed=true!
        for (int bad_off : {2, std::numeric_limits<int>::max()}) {
            p::BatchDFlash2DrawGuard guard;
            auto& bctx = p::batch_dflash2_draw_context();
            bctx.active = true;
            bctx.capture_unary = true;
            bctx.n_reqs = 3;
            for (int i = 0; i < 4; ++i) {
                bctx.draw_temp[i] = 1.0f;
                bctx.seed[i] = 0x1234ull + uint64_t(i);
                bctx.counter[i] = 1000ull + uint64_t(i);
            }
            fill_canaries(bctx, kNumSlots, kMaxD);
            bctx.chunk_off = 0;
            std::vector<int32_t> tmp_d(static_cast<size_t>(kChunk * kMaxD), -1);
            std::vector<float> tmp_p(static_cast<size_t>(kChunk * kMaxD), -1.0f);
            if (!d_chunk.draft_batch(land_chunk, reqs, kChunk, tmp_d.data(), tmp_p.data(), kMaxD, err, kNd12) ||
                !bctx.valid || !bctx.unary_valid || bctx.unary_failed) {
                std::printf("FAIL b16_batch_lev (lev_fail_guard_oob): chunk 1 setup failed\n");
                ++bad;
            } else {
                // Chunk 2 with bad_off: bad_off + 2 > 3 (or INT_MAX + 2 overflow-safe check).
                bctx.chunk_off = bad_off;
                if (!d_chunk.draft_batch(land_chunk, reqs, kChunk, tmp_d.data(), tmp_p.data(), kMaxD, err, kNd12)) {
                    std::printf("FAIL b16_batch_lev (lev_fail_guard_oob): chunk 2 failed unexpectedly: %s\n",
                                err.c_str());
                    ++bad;
                } else {
                    if (bctx.valid || bctx.unary_valid || !bctx.unary_failed) {
                        std::printf("FAIL b16_batch_lev (lev_fail_guard_oob off=%d): LevFailGuard did not invalidate "
                                    "(valid=%d uvalid=%d ufail=%d)\n",
                                    bad_off, int(bctx.valid), int(bctx.unary_valid), int(bctx.unary_failed));
                        ++bad;
                    }
                    for (int s_id = kChunk; s_id < kNumSlots; ++s_id) {
                        bad += verify_canary_slot(bctx, s_id, kMaxD, "lev_fail_guard_oob");
                    }
                }
            }
        }

        // LevFailGuard negative test (b): chunk 1 succeeds (valid=true, unary_valid=true), then chunk 2 fails
        // with an early return false (invalid stride_drafts=0) -> LevFailGuard MUST clear valid/unary_valid!
        {
            p::BatchDFlash2DrawGuard guard;
            auto& bctx = p::batch_dflash2_draw_context();
            bctx.active = true;
            bctx.capture_unary = true;
            bctx.n_reqs = kTotalReqs;
            for (int i = 0; i < kTotalReqs; ++i) {
                bctx.draw_temp[i] = 1.0f;
                bctx.seed[i] = 0x5678ull + uint64_t(i);
                bctx.counter[i] = 1200ull + uint64_t(i);
            }
            bctx.chunk_off = 0;
            std::vector<int32_t> tmp_d(static_cast<size_t>(kChunk * kMaxD), -1);
            std::vector<float> tmp_p(static_cast<size_t>(kChunk * kMaxD), -1.0f);
            if (!d_chunk.draft_batch(land_chunk, reqs, kChunk, tmp_d.data(), tmp_p.data(), kMaxD, err, kNd12) ||
                !bctx.valid || !bctx.unary_valid || bctx.unary_failed) {
                std::printf("FAIL b16_batch_lev (lev_fail_guard_retfalse): chunk 1 setup failed\n");
                ++bad;
            } else {
                bctx.chunk_off = kChunk;
                if (d_chunk.draft_batch(land_chunk, reqs + kChunk, kChunk, tmp_d.data(), tmp_p.data(), 0, err, kNd12)) {
                    std::printf("FAIL b16_batch_lev (lev_fail_guard_retfalse): stride=0 unexpectedly succeeded\n");
                    ++bad;
                } else if (bctx.valid || bctx.unary_valid || !bctx.unary_failed) {
                    std::printf("FAIL b16_batch_lev (lev_fail_guard_retfalse): LevFailGuard did not invalidate "
                                "(valid=%d uvalid=%d ufail=%d)\n",
                                int(bctx.valid), int(bctx.unary_valid), int(bctx.unary_failed));
                    ++bad;
                }
            }
        }
    }

    // Part 4: C = 18, nd = 15 cross-page regression test (18 * 15 * 16 * 4 B = 17,280 B > 16 KiB Apple Silicon page;
    // unfixed kMaxDrafts=7 only allocated 18 * 7 * 16 * 4 = 8,064 B <= 16 KiB, guaranteeing cross-page OOB!).
    {
        struct R256EnableGuard {
            p::metal_detail::MetalHwTopo fake_topo{};
            bool topo_overridden = false;
            R256EnableGuard() {
                fake_topo = p::metal_detail::hw_topo();
                if (fake_topo.host_ram_bytes < (uint64_t(96) << 30)) {
                    fake_topo.host_ram_bytes = uint64_t(128) << 30;
                    p::metal_detail::set_hw_topo_override_for_test(&fake_topo);
                    topo_overridden = true;
                }
                p::metal_step_r256_set_override(1);
            }
            ~R256EnableGuard() {
                p::metal_step_r256_set_override(-1);
                if (topo_overridden) p::metal_detail::set_hw_topo_override_for_test(nullptr);
            }
        } r256_guard;

        constexpr int kC18 = 18;
        constexpr int kC18Guard = 20;
        DFlash2Drafter d_c18;
        if (!bind_and_seed(d_c18, /*graphs_on=*/true, /*codebook_q4=*/false, "c18_nd15")) return 1;
        std::vector<int> extra_c18_slots;
        extra_c18_slots.reserve(static_cast<size_t>(kC18 - kNumSlots));
        for (int s_id = kNumSlots; s_id < kC18; ++s_id) extra_c18_slots.push_back(s_id);
        if (!d_c18.copy_slot_many(0, extra_c18_slots, /*src_empty=*/false, err)) {
            std::printf("FAIL b16_batch_lev (c18_nd15): copy_slot_many: %s\n", err.c_str());
            return 1;
        }
        const float* land_c18 = d_c18.batch_landing(err);
        if (!land_c18) {
            std::printf("FAIL b16_batch_lev (c18_nd15): batch_landing: %s\n", err.c_str());
            return 1;
        }

        std::vector<DFlash2Drafter::BatchSlotReq> reqs18(static_cast<size_t>(kC18));
        for (int i = 0; i < kC18; ++i) {
            reqs18[static_cast<size_t>(i)].slot = i;
            reqs18[static_cast<size_t>(i)].row_off = 0;
            reqs18[static_cast<size_t>(i)].n_new = 0;
            reqs18[static_cast<size_t>(i)].pos0 = kPrefLen;
            reqs18[static_cast<size_t>(i)].anchor = (11 + i * 13) % (kV - 1);
        }

        const size_t q18_elems = static_cast<size_t>(kC18) * static_cast<size_t>(kMaxD) * static_cast<size_t>(kTopK);
        const size_t u18_elems = static_cast<size_t>(kC18) * static_cast<size_t>(kMaxD);
        std::vector<int32_t> d18_a(static_cast<size_t>(kC18 * kMaxD), -1), d18_b(static_cast<size_t>(kC18 * kMaxD), -1);
        std::vector<float> p18_a(static_cast<size_t>(kC18 * kMaxD), -1.0f), p18_b(static_cast<size_t>(kC18 * kMaxD), -1.0f);
        std::vector<int32_t> qid18_a(q18_elems), qid18_b(q18_elems);
        std::vector<float> qp18_a(q18_elems), qp18_b(q18_elems);
        std::vector<float> u18_a(u18_elems), u18_b(u18_elems);

        auto run_c18 = [&](std::vector<int32_t>& out_d, std::vector<float>& out_p,
                           std::vector<int32_t>& out_qid, std::vector<float>& out_qp,
                           std::vector<float>& out_u, const char* lbl) -> int {
            int lb = 0;
            p::BatchDFlash2DrawGuard guard;
            auto& bctx = p::batch_dflash2_draw_context();
            bctx.active = true;
            bctx.capture_unary = true;
            bctx.n_reqs = kC18;
            bctx.chunk_off = 0;
            for (int i = 0; i < kC18; ++i) {
                bctx.draw_temp[i] = (i == 9) ? 0.0f : ((i % 2 == 0) ? 1.0f : 0.8f);
                bctx.seed[i] = 0xc1800000ull + static_cast<uint64_t>(i) * 31ull;
                bctx.counter[i] = 1500ull + static_cast<uint64_t>(i) * 16ull;
            }
            fill_canaries(bctx, kC18Guard, kMaxD);
            for (size_t k = 0; k < static_cast<size_t>(kC18Guard * kMaxD); ++k) bctx.unary_max[k] = kCanaryP;

            if (!d_c18.draft_batch(land_c18, reqs18.data(), kC18, out_d.data(), out_p.data(), kMaxD, err, kMaxD)) {
                std::printf("FAIL b16_batch_lev (%s): draft_batch failed: %s\n", lbl, err.c_str());
                return 1;
            }
            if (!bctx.valid || !bctx.unary_valid || bctx.unary_failed ||
                bctx.stride_d != kMaxD || bctx.top_k != kTopK) {
                std::printf("FAIL b16_batch_lev (%s): bad bctx meta (valid=%d uvalid=%d ufail=%d)\n",
                            lbl, int(bctx.valid), int(bctx.unary_valid), int(bctx.unary_failed));
                return 1;
            }
            for (int i = 0; i < kC18; ++i) {
                if (i == 9) {
                    lb += verify_canary_slot(bctx, i, kMaxD, "c18_greedy_slot9");
                    const size_t u_base = static_cast<size_t>(i) * static_cast<size_t>(kMaxD);
                    for (int j = 0; j < kMaxD; ++j) {
                        if (bctx.unary_max[u_base + static_cast<size_t>(j)] != 0.0f) {
                            std::printf("FAIL b16_batch_lev (%s): greedy slot 9 unary_max[%d] != 0\n", lbl, j);
                            ++lb;
                            break;
                        }
                    }
                } else {
                    lb += verify_stochastic_slot(bctx, i, i, kMaxD, kMaxD, bctx.draw_temp[i], out_d, out_p, lbl);
                    const size_t u_base = static_cast<size_t>(i) * static_cast<size_t>(kMaxD);
                    for (int j = 0; j < kMaxD; ++j) {
                        const float um = bctx.unary_max[u_base + static_cast<size_t>(j)];
                        if (!std::isfinite(um) || um <= 0.0f || um > 1.0001f) {
                            std::printf("FAIL b16_batch_lev (%s): slot %d pos %d bad unary_max %g\n", lbl, i, j, um);
                            ++lb;
                            break;
                        }
                    }
                }
            }
            for (int s_id = kC18; s_id < kC18Guard; ++s_id) {
                lb += verify_canary_slot(bctx, s_id, kMaxD, "c18_tail_canary");
            }
            std::memcpy(out_qid.data(), bctx.q_ids, q18_elems * sizeof(int32_t));
            std::memcpy(out_qp.data(), bctx.q_p, q18_elems * sizeof(float));
            std::memcpy(out_u.data(), bctx.unary_max, u18_elems * sizeof(float));
            return lb;
        };

        bad += run_c18(d18_a, p18_a, qid18_a, qp18_a, u18_a, "c18_nd15_cap");
        bad += run_c18(d18_b, p18_b, qid18_b, qp18_b, u18_b, "c18_nd15_replay");
        if (d18_a != d18_b || p18_a != p18_b || qid18_a != qid18_b || qp18_a != qp18_b || u18_a != u18_b) {
            std::printf("FAIL b16_batch_lev (c18_nd15): graph replay drifted\n");
            ++bad;
        }
    }

    std::printf("[%s] DFlash2 block_size=16 Batch Leviathan (nd=15, C=18 cross-page, realloc+graph, chunk_off parity, LevFailGuard): "
                "errors=%d\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// ============================================================================
// 22. Tree Step-A1 Early-Commit (commit_batch_tree_step_a1_after + Step A2) Parity
// ============================================================================

int test_dflash2_batch_tree_step_a1_parity(g::Stream s, const std::string& model_dir) {
    using p::DFlash2Drafter;
    int bad = 0;
    const int N = 512, V = 256, B = 8, nd = 4, TAP_N = 2 * N;
    constexpr int n_slots = 4;

    auto h_embed = rand_f32(size_t(V) * N, 22001u, 0.4f);
    auto h_head = rand_f32(size_t(V) * N, 22002u, 0.3f);
    Buffer d_embed(h_embed), d_head(h_head);

    const DFlash2Drafter::WeightQuant quants[2] = {
        DFlash2Drafter::WeightQuant::kQ8_0,
        DFlash2Drafter::WeightQuant::kBF16,
    };
    const char* qnames[2] = {"q8_0", "bf16"};

    for (int qi = 0; qi < 2; ++qi) {
        int qbad = 0;
        const auto wq = quants[qi];
        const char* qtag = qnames[qi];

        auto bind_one = [&](DFlash2Drafter& d) -> bool {
            DFlash2Drafter::LoadOptions opts;
            opts.quant = wq;
            std::string err;
            if (!d.load(model_dir, 0, err, opts)) return false;
            d.set_graphs_enabled(true);
            return d.bind_device_embed(d_embed.ptr, p::kTypeF32, V, err) &&
                   d.bind_head(d_head.ptr, p::kTypeF32, V, {}, err);
        };

        DFlash2Drafter d_tree, d_ref;
        if (!bind_one(d_tree) || !bind_one(d_ref)) {
            std::printf("FAIL tree_step_a1(%s): load/bind failed\n", qtag);
            return 1;
        }

        std::string err;
        const int pref_len = 16;
        auto h_pref = rand_f32(size_t(pref_len) * TAP_N, 22100u + uint32_t(qi), 0.5f);
        Buffer d_pref(h_pref);
        if (!d_tree.context_slot(0, d_pref.as(), pref_len, 0, err) ||
            !d_ref.context_slot(0, d_pref.as(), pref_len, 0, err)) {
            return 1;
        }
        for (int i = 1; i < n_slots; ++i) {
            if (!d_tree.copy_slot(0, i, err) || !d_ref.copy_slot(0, i, err)) return 1;
        }

        float* landing = d_tree.batch_landing(err);
        float* ref_landing = d_ref.batch_landing(err);
        if (!landing || !ref_landing) return 1;

        // Bounds rejection checks (including negative local tree_idx with non-zero row_off)
        if (d_tree.commit_batch_tree_step_a1_after(nullptr, nullptr, 16, err) ||
            d_tree.commit_batch_tree_step_a1_after(nullptr, landing, 0, err) ||
            d_tree.commit_batch_tree_step_a1_after(nullptr, landing, 65, err)) {
            std::printf("FAIL tree_step_a1(%s): invalid args accepted\n", qtag);
            ++qbad;
        }
        {
            DFlash2Drafter::BatchSlotReq bad_neg{};
            bad_neg.slot = 0;
            bad_neg.row_off = 4;
            bad_neg.n_new = 1;
            bad_neg.pos0 = pref_len;
            bad_neg.anchor = 11;
            bad_neg.tree_early = 1;
            bad_neg.tree_idx[0] = -1;
            std::vector<int32_t> bt(size_t(nd), 0);
            std::vector<float> bp(size_t(nd), 0.0f);
            if (d_tree.draft_batch(landing, &bad_neg, 1, bt.data(), bp.data(), nd, err, nd)) {
                std::printf("FAIL tree_step_a1(%s): negative tree_idx accepted\n", qtag);
                ++qbad;
            }
        }

        g::Event ev_tap = nullptr;
        ck(g::event_create(&ev_tap));

        int64_t pos[n_slots] = {pref_len, pref_len, pref_len, pref_len};
        int tok_mm = 0;
        float max_perr = 0.0f;

        struct TreeRound {
            const char* name;
            int counts[n_slots];
            int kept[n_slots];
            int8_t idx[n_slots][8];
            uint32_t seed;
        };
        const TreeRound rounds[] = {
            // Non-trivial off-spine paths across [4, 3, 4, 5] (total_ctx = 16)
            {"r1_offspine_4_3_4_5", {4, 3, 4, 5}, {3, 2, 2, 4},
             {{0, 2, 3}, {0, 1}, {0, 3}, {0, 1, 2, 4}}, 22200u},
            // Second round same total_ctx=16 -> reuses captured tree_commit_graphs entry!
            {"r2_offspine_5_3_5_3", {5, 3, 5, 3}, {4, 2, 3, 1},
             {{0, 1, 3, 4}, {0, 2}, {0, 2, 4}, {0}}, 22300u},
        };

        double cap_after_r1 = 0.0;
        for (int ri = 0; ri < 2; ++ri) {
            const auto& rd = rounds[ri];
            int total_ctx = 0;
            int off[n_slots]{};
            for (int i = 0; i < n_slots; ++i) {
                off[i] = total_ctx;
                total_ctx += rd.counts[i];
            }
            auto h_spec = rand_f32(size_t(total_ctx) * TAP_N, rd.seed + uint32_t(qi * 100), 0.5f);
            Buffer d_src(h_spec);
            ck(g::memcpy_async(landing, d_src.ptr, h_spec.size() * sizeof(float), g::kDeviceToDevice, s));
            ck(g::metal::submit(s));
            ck(g::event_record(ev_tap, s));

            if (!d_tree.commit_batch_tree_step_a1_after(ev_tap, landing, total_ctx, err)) {
                std::printf("FAIL tree_step_a1(%s/%s): commit_batch_tree_step_a1_after: %s\n",
                            qtag, rd.name, err.c_str());
                ++qbad;
                break;
            }
            if (!d_tree.has_tree_step_a1_ready(landing) || d_tree.has_tree_step_a1_ready(ref_landing)) {
                std::printf("FAIL tree_step_a1(%s/%s): has_tree_step_a1_ready wrong\n", qtag, rd.name);
                ++qbad;
            }
            ck(g::stream_synchronize(s));

            // Build Step-A2 requests (tree_early=1, uncompacted off-spine tree_idx) AND reference gathered taps
            DFlash2Drafter::BatchSlotReq a2_reqs[n_slots]{};
            DFlash2Drafter::BatchSlotReq ref_reqs[n_slots]{};
            std::vector<float> h_ref_taps(size_t(total_ctx) * TAP_N, 0.0f);
            int roff = 0;
            for (int i = 0; i < n_slots; ++i) {
                const int32_t anc = 19 + ri * 17 + i * 29;
                a2_reqs[i].slot = i;
                a2_reqs[i].row_off = off[i];
                a2_reqs[i].n_new = rd.kept[i];
                a2_reqs[i].pos0 = pos[i];
                a2_reqs[i].anchor = anc;
                a2_reqs[i].tree_early = 1;
                for (int k = 0; k < rd.kept[i]; ++k) {
                    a2_reqs[i].tree_idx[k] = rd.idx[i][k];
                    const int src_row = off[i] + int(rd.idx[i][k]);
                    std::memcpy(h_ref_taps.data() + size_t(roff + k) * TAP_N,
                                h_spec.data() + size_t(src_row) * TAP_N,
                                size_t(TAP_N) * sizeof(float));
                }
                ref_reqs[i].slot = i;
                ref_reqs[i].row_off = roff;
                ref_reqs[i].n_new = rd.kept[i];
                ref_reqs[i].pos0 = pos[i];
                ref_reqs[i].anchor = anc;
                roff += rd.kept[i];
            }
            ck(g::memcpy_sync(ref_landing, h_ref_taps.data(), h_ref_taps.size() * sizeof(float), g::kHostToDevice));

            std::vector<int32_t> gt(size_t(n_slots * nd), -1), rt(size_t(n_slots * nd), -1);
            std::vector<float> gp(size_t(n_slots * nd), -1.0f), rp(size_t(n_slots * nd), -1.0f);
            if (!d_tree.draft_batch(landing, a2_reqs, n_slots, gt.data(), gp.data(), nd, err, nd) ||
                !d_ref.draft_batch(ref_landing, ref_reqs, n_slots, rt.data(), rp.data(), nd, err, nd)) {
                std::printf("FAIL tree_step_a1(%s/%s): draft_batch: %s\n", qtag, rd.name, err.c_str());
                ++qbad;
                break;
            }
            if (d_tree.has_tree_step_a1_ready(landing)) {
                std::printf("FAIL tree_step_a1(%s/%s): tree_step_a1 still marked ready after consume\n", qtag, rd.name);
                ++qbad;
            }
            if (ri == 0) cap_after_r1 = d_tree.ms_capture;
            else if (d_tree.ms_capture != cap_after_r1) {
                std::printf("FAIL tree_step_a1(%s): unexpected recapture on identical total_ctx=16 (%.3f -> %.3f)\n",
                            qtag, cap_after_r1, d_tree.ms_capture);
                ++qbad;
            }
            for (int i = 0; i < n_slots; ++i) {
                for (int j = 0; j < nd; ++j) {
                    const float pe = std::fabs(gp[size_t(i * nd + j)] - rp[size_t(i * nd + j)]);
                    max_perr = std::max(max_perr, pe);
                    if (gt[size_t(i * nd + j)] != rt[size_t(i * nd + j)]) {
                        ++tok_mm;
                        ++qbad;
                    }
                    if (!std::isfinite(gp[size_t(i * nd + j)]) || pe > 1e-5f) ++qbad;
                }
                pos[i] += rd.kept[i];
            }
        }

        // Abandon / zero KV-ring mutation check: launch Step A1, then abandon via early_commit_sync() and
        // verify KV rings are completely untouched (draft with n_new=0 matches d_ref!).
        {
            auto h_ab = rand_f32(size_t(16) * TAP_N, 22400u + uint32_t(qi), 0.5f);
            ck(g::memcpy_sync(landing, h_ab.data(), h_ab.size() * sizeof(float), g::kHostToDevice));
            if (!d_tree.commit_batch_tree_step_a1_after(nullptr, landing, 16, err)) {
                std::printf("FAIL tree_step_a1(%s) abandon setup: %s\n", qtag, err.c_str());
                ++qbad;
            }
            if (!d_tree.early_commit_sync(err)) {
                std::printf("FAIL tree_step_a1(%s) abandon sync: %s\n", qtag, err.c_str());
                ++qbad;
            }
            if (d_tree.has_tree_step_a1_ready(landing)) {
                std::printf("FAIL tree_step_a1(%s) abandon did not clear ready flag\n", qtag);
                ++qbad;
            }
            DFlash2Drafter::BatchSlotReq ro_reqs[n_slots]{};
            for (int i = 0; i < n_slots; ++i) ro_reqs[i] = {i, 0, 0, pos[i], 41 + i * 17};
            std::vector<int32_t> gt(size_t(n_slots * nd), -1), rt(size_t(n_slots * nd), -1);
            std::vector<float> gp(size_t(n_slots * nd), -1.0f), rp(size_t(n_slots * nd), -1.0f);
            if (!d_tree.draft_batch(landing, ro_reqs, n_slots, gt.data(), gp.data(), nd, err, nd) ||
                !d_ref.draft_batch(ref_landing, ro_reqs, n_slots, rt.data(), rp.data(), nd, err, nd)) {
                std::printf("FAIL tree_step_a1(%s) abandon verify: %s\n", qtag, err.c_str());
                ++qbad;
            }
            for (size_t k = 0; k < gt.size(); ++k) {
                const float pe = std::fabs(gp[k] - rp[k]);
                max_perr = std::max(max_perr, pe);
                if (gt[k] != rt[k] || !std::isfinite(gp[k]) || pe > 1e-5f) ++qbad;
            }
        }

        // Mismatch fallback check: Step A1 pending, but reqs mix tree_early=1 and tree_early=0 ->
        // must cleanly fall back to full Step A using tree_idx[] for tree_early=1 slots and match reference!
        {
            auto h_mix = rand_f32(size_t(16) * TAP_N, 22500u + uint32_t(qi), 0.5f);
            ck(g::memcpy_sync(landing, h_mix.data(), h_mix.size() * sizeof(float), g::kHostToDevice));
            if (!d_tree.commit_batch_tree_step_a1_after(nullptr, landing, 16, err)) {
                std::printf("FAIL tree_step_a1(%s) mix setup: %s\n", qtag, err.c_str());
                ++qbad;
            }
            DFlash2Drafter::BatchSlotReq mix_reqs[n_slots]{};
            DFlash2Drafter::BatchSlotReq ref_reqs[n_slots]{};
            std::vector<float> h_ref_mix(size_t(16) * TAP_N, 0.0f);
            const int8_t p0_idx[2] = {0, 3};
            int roff = 0;
            for (int i = 0; i < n_slots; ++i) {
                const int32_t anc = 73 + i * 11;
                mix_reqs[i].slot = i;
                mix_reqs[i].row_off = i * 4;
                mix_reqs[i].n_new = 2;
                mix_reqs[i].pos0 = pos[i];
                mix_reqs[i].anchor = anc;
                if (i == 0) {
                    mix_reqs[i].tree_early = 1;
                    mix_reqs[i].tree_idx[0] = p0_idx[0];
                    mix_reqs[i].tree_idx[1] = p0_idx[1];
                } else {
                    mix_reqs[i].tree_early = 0;
                }
                ref_reqs[i] = {i, roff, 2, pos[i], anc};
                for (int k = 0; k < 2; ++k) {
                    const int src_row = i * 4 + ((i == 0) ? int(p0_idx[k]) : k);
                    std::memcpy(h_ref_mix.data() + size_t(roff + k) * TAP_N,
                                h_mix.data() + size_t(src_row) * TAP_N,
                                size_t(TAP_N) * sizeof(float));
                }
                roff += 2;
            }
            ck(g::memcpy_sync(ref_landing, h_ref_mix.data(), h_ref_mix.size() * sizeof(float), g::kHostToDevice));
            std::vector<int32_t> gt(size_t(n_slots * nd), -1), rt(size_t(n_slots * nd), -1);
            std::vector<float> gp(size_t(n_slots * nd), -1.0f), rp(size_t(n_slots * nd), -1.0f);
            if (!d_tree.draft_batch(landing, mix_reqs, n_slots, gt.data(), gp.data(), nd, err, nd) ||
                !d_ref.draft_batch(ref_landing, ref_reqs, n_slots, rt.data(), rp.data(), nd, err, nd)) {
                std::printf("FAIL tree_step_a1(%s) mix fallback: %s\n", qtag, err.c_str());
                ++qbad;
            }
            for (size_t k = 0; k < gt.size(); ++k) {
                const float pe = std::fabs(gp[k] - rp[k]);
                max_perr = std::max(max_perr, pe);
                if (gt[k] != rt[k] || !std::isfinite(gp[k]) || pe > 1e-5f) ++qbad;
            }
            for (int i = 0; i < n_slots; ++i) pos[i] += 2;
        }

        // Mid-batch reset_slot invalidation fallback check: after Step A1 is launched, resetting another
        // owned slot (e.g., a newly joined sequence reusing slot 4) clears has_tree_step_a1_ready(), and
        // a subsequent draft_batch with tree_early=1 + non-contiguous tree_idx falls back cleanly to
        // non-early Step A with bit-exact parity.
        {
            const int extra_slot = n_slots;
            if (!d_tree.copy_slot(0, extra_slot, err)) {
                std::printf("FAIL tree_step_a1(%s) reset_slot seed: %s\n", qtag, err.c_str());
                ++qbad;
            }
            auto h_rst = rand_f32(size_t(16) * TAP_N, 22600u + uint32_t(qi), 0.5f);
            ck(g::memcpy_sync(landing, h_rst.data(), h_rst.size() * sizeof(float), g::kHostToDevice));
            if (!d_tree.commit_batch_tree_step_a1_after(nullptr, landing, 16, err)) {
                std::printf("FAIL tree_step_a1(%s) reset_slot setup: %s\n", qtag, err.c_str());
                ++qbad;
            }
            if (!d_tree.has_tree_step_a1_ready(landing)) {
                std::printf("FAIL tree_step_a1(%s) reset_slot expected ready before reset\n", qtag);
                ++qbad;
            }
            d_tree.reset_slot(extra_slot);
            if (d_tree.has_tree_step_a1_ready(landing)) {
                std::printf("FAIL tree_step_a1(%s) reset_slot did not clear has_tree_step_a1_ready\n", qtag);
                ++qbad;
            }
            const int rst_counts[n_slots] = {4, 3, 4, 5};
            const int rst_kept[n_slots] = {3, 2, 2, 3};
            const int8_t rst_idx[n_slots][4] = {{0, 2, 3}, {0, 1}, {0, 3}, {0, 2, 4}};
            DFlash2Drafter::BatchSlotReq fb_reqs[n_slots]{};
            DFlash2Drafter::BatchSlotReq ref_reqs[n_slots]{};
            std::vector<float> h_ref_rst(size_t(16) * TAP_N, 0.0f);
            int off = 0, roff = 0;
            for (int i = 0; i < n_slots; ++i) {
                const int32_t anc = 97 + i * 13;
                fb_reqs[i].slot = i;
                fb_reqs[i].row_off = off;
                fb_reqs[i].n_new = rst_kept[i];
                fb_reqs[i].pos0 = pos[i];
                fb_reqs[i].anchor = anc;
                fb_reqs[i].tree_early = 1;
                for (int k = 0; k < rst_kept[i]; ++k) {
                    fb_reqs[i].tree_idx[k] = rst_idx[i][k];
                    const int src_row = off + int(rst_idx[i][k]);
                    std::memcpy(h_ref_rst.data() + size_t(roff + k) * TAP_N,
                                h_rst.data() + size_t(src_row) * TAP_N,
                                size_t(TAP_N) * sizeof(float));
                }
                ref_reqs[i] = {i, roff, rst_kept[i], pos[i], anc};
                off += rst_counts[i];
                roff += rst_kept[i];
            }
            ck(g::memcpy_sync(ref_landing, h_ref_rst.data(), h_ref_rst.size() * sizeof(float), g::kHostToDevice));
            std::vector<int32_t> gt(size_t(n_slots * nd), -1), rt(size_t(n_slots * nd), -1);
            std::vector<float> gp(size_t(n_slots * nd), -1.0f), rp(size_t(n_slots * nd), -1.0f);
            if (!d_tree.draft_batch(landing, fb_reqs, n_slots, gt.data(), gp.data(), nd, err, nd) ||
                !d_ref.draft_batch(ref_landing, ref_reqs, n_slots, rt.data(), rp.data(), nd, err, nd)) {
                std::printf("FAIL tree_step_a1(%s) reset_slot fallback draft_batch: %s\n", qtag, err.c_str());
                ++qbad;
            }
            for (size_t k = 0; k < gt.size(); ++k) {
                const float pe = std::fabs(gp[k] - rp[k]);
                max_perr = std::max(max_perr, pe);
                if (gt[k] != rt[k]) {
                    ++tok_mm;
                    ++qbad;
                }
                if (!std::isfinite(gp[k]) || pe != 0.0f) ++qbad;
            }
            for (int i = 0; i < n_slots; ++i) pos[i] += rst_kept[i];
        }

        ck(g::event_destroy(ev_tap));
        std::printf("[%s] DFlash2 Tree Step-A1 Early-Commit + Step A2 (%s): tok_mm=%d max_perr=%.2e bad=%d\n",
                    qbad ? "FAIL" : "PASS", qtag, tok_mm, max_perr, qbad);
        bad += qbad;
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

    bad += test_dflash2_batch_slots(tmp_dir, p::DFlash2Drafter::WeightQuant::kBF16, true, "bf16_dev_embed");
    bad += test_dflash2_batch_slots(tmp_dir, p::DFlash2Drafter::WeightQuant::kQ4_0, true, "q4_0_dev_embed");
    bad += test_dflash2_batch_slots(tmp_dir, p::DFlash2Drafter::WeightQuant::kQ8_0, true, "q8_0_dev_embed");
    bad += test_dflash2_batch_slots(tmp_dir, p::DFlash2Drafter::WeightQuant::kQ4_0, false, "q4_0_host_embed");
    bad += test_dflash2_batch_graphs(tmp_dir, true, "dev_embed");
    bad += test_dflash2_batch_graphs(tmp_dir, false, "host_embed");
    bad += test_dflash2_batch_head_indexed(tmp_dir);
    bad += test_dflash2_kv_fp16_parity(tmp_dir);
    bad += test_dflash2_kv_ring_batch_f16_parity(tmp_dir);
    bad += test_df2_attn_batch_f16_parity(s);
    bad += test_dflash2_context_slot_async_parity(tmp_dir);
    bad += test_dflash2_dynamic_nd_override_no_thrash(tmp_dir);
    bad += test_batch_draft_cap_tracker_state_machine();
    bad += test_dflash2_batch_early_commit_parity(s, tmp_dir);
    bad += test_df2_mini_tree_and_graph_key_isolation(tmp_dir);
    bad += test_dflash2_batch_q6k_compact_head_a10();
    bad += test_dflash2_step_r64_batch16(tmp_dir);
    bad += test_dflash2_step_r256_batch64(s, tmp_dir);
    bad += test_gdn_step_adjoint_policy_and_parity(s);
    bad += test_dflash2_ring_snapshot_and_policy(tmp_dir);
    bad += test_dflash2_copy_slot_many_parity(tmp_dir);
    bad += test_dflash2_b16_batch_leviathan();
    bad += test_dflash2_batch_tree_step_a1_parity(s, tmp_dir);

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
