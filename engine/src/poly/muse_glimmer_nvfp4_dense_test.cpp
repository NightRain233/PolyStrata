// src/poly/muse_glimmer_nvfp4_dense_test.cpp - Wave 2 Track 3 (native ModelOpt QAT NVFP4 dense engine,
// NVFP4 DFlash-2 drafter, sm120-96g C-adaptive gearbox & solo dcut) and Track 4 (Engine::step() DF2 tap
// preservation + co_df2 partial-cap & oversized flush/abort trim).
//
// Exit 0: all checks passed; 77: no GPU device available.
#include "muse_glimmer_test_common.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
#include "batch_leviathan_ctx.hpp"
#include "canon_wkey.hpp"
#include "cuda_hw_topo.hpp"
#include "draft_head_screen.hpp"
#include "mmq_nvfp4_ada.hpp"
#include "muse_kernels.hpp"
#include "muse_nvfp4_d128.hpp"
#include "muse_nvfp4_dense.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "solo_df2_leviathan.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace strata::poly;
using namespace strata::poly::muse_test;

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
float ue4m3_to_f32(uint8_t x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const uint32_t e = (x >> 3) & 0x0Fu;
    const uint32_t m = x & 0x07u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    uint32_t bits = ((e + 120u) << 23) | (m << 20);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint8_t f32_to_ue4m3(float v) {
    if (!(v > 0.0f)) return 0u;
    // Exact nearest UE4M3 in 0x01..0x7E (positive only, no sign bit, no NaN 0x7F).
    uint8_t best = 1u;
    float best_err = std::fabs(v - ue4m3_to_f32(1u));
    for (uint32_t c = 2u; c <= 0x7Eu; ++c) {
        const float d = std::fabs(v - ue4m3_to_f32((uint8_t) c));
        if (d < best_err) {
            best_err = d;
            best = (uint8_t) c;
        }
    }
    return best;
}

uint8_t f32_to_e2m1(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = std::fabs(v);
    static constexpr float kPos[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint8_t best = 0u;
    float best_err = std::fabs(a - kPos[0]);
    for (uint8_t i = 1u; i < 8u; ++i) {
        const float d = std::fabs(a - kPos[i]);
        if (d < best_err) {
            best_err = d;
            best = i;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

// Pack FP32 [n_out, n_in] -> ggml kTypeNVFP4 (40) split-half blocks + ModelOpt adjacent-nibble bytes + exact dequant.
void pack_nvfp4(const std::vector<float>& vals, int n_out, int n_in, float w_scale,
                std::vector<uint8_t>& ggml_out, std::vector<uint8_t>& mo_fp4_out,
                std::vector<uint8_t>& mo_sf_out, std::vector<float>& deq_out) {
    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    CHECK((n_in & 63) == 0, "pack_nvfp4: n_in must be a multiple of 64");
    const int bpr = n_in / 64;
    ggml_out.assign((size_t) n_out * (size_t) bpr * 36u, 0u);
    mo_fp4_out.assign((size_t) n_out * (size_t) (n_in / 2), 0u);
    mo_sf_out.assign((size_t) n_out * (size_t) (n_in / 16), 0u);
    deq_out.assign((size_t) n_out * (size_t) n_in, 0.0f);

    for (int r = 0; r < n_out; ++r) {
        for (int g = 0; g < bpr; ++g) {
            uint8_t* blk = ggml_out.data() + ((size_t) r * bpr + g) * 36u;
            for (int sb = 0; sb < 4; ++sb) {
                const float* src = vals.data() + (size_t) r * n_in + (size_t) g * 64u + (size_t) sb * 16u;
                float amax = 0.0f;
                for (int k = 0; k < 16; ++k) amax = std::max(amax, std::fabs(src[k]));
                const float raw_sc = (w_scale > 0.0f) ? (amax / (6.0f * w_scale)) : 0.0f;
                const uint8_t sc_byte = f32_to_ue4m3(raw_sc);
                const float sc_val = ue4m3_to_f32(sc_byte);
                const float denom = sc_val * w_scale;
                const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                blk[sb] = sc_byte;
                mo_sf_out[(size_t) r * (n_in / 16) + g * 4 + sb] = sc_byte;

                uint8_t nib[16];
                for (int k = 0; k < 16; ++k) {
                    nib[k] = f32_to_e2m1(src[k] * inv);
                    deq_out[(size_t) r * n_in + (size_t) g * 64u + (size_t) sb * 16u + k] =
                        kE2M1[nib[k]] * sc_val * w_scale;
                }
                // ggml split-half: out[j] = lo(elem j) | hi(elem 8+j)
                for (int j = 0; j < 8; ++j) {
                    blk[4 + sb * 8 + j] = (uint8_t) ((nib[j] & 0x0Fu) | ((nib[8 + j] & 0x0Fu) << 4));
                }
                // ModelOpt adjacent: out[j] = lo(elem 2j) | hi(elem 2j+1)
                uint8_t* mo_p = mo_fp4_out.data() + (size_t) r * (n_in / 2) + (size_t) g * 32u + (size_t) sb * 8u;
                for (int j = 0; j < 8; ++j) {
                    mo_p[j] = (uint8_t) ((nib[2 * j] & 0x0Fu) | ((nib[2 * j + 1] & 0x0Fu) << 4));
                }
            }
        }
    }
}

double cos_and_stats(const std::vector<float>& a, const std::vector<float>& b,
                     float& out_max, double& out_rel_rmse) {
    CHECK(a.size() == b.size() && !a.empty(), "cos_and_stats size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0, sse = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite value in NVFP4 comparison");
        dot += (double) a[i] * (double) b[i];
        na += (double) a[i] * (double) a[i];
        nb += (double) b[i] * (double) b[i];
        const double d = (double) a[i] - (double) b[i];
        sse += d * d;
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    out_max = mx;
    out_rel_rmse = (nb > 0.0) ? std::sqrt(sse / nb) : std::sqrt(sse);
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

void write_synthetic_nvfp4_muse_gguf(const std::string& path, const MuseSpec& sp, const MuseWeights& w,
                                     float tok_sc, float out_sc, bool with_ffn_in_scale = true,
                                     MuseWeights* out_deq_w = nullptr) {
    if (out_deq_w != nullptr) {
        *out_deq_w = w;
        out_deq_w->sp.q4_k_weights = false;
        out_deq_w->sp.q8_weights = false;
    }
    const std::string pre = sp.arch + ".";
    MiniGguf g;
    g.add_str("general.architecture", sp.arch);
    g.add_u32(pre + "block_count", (uint32_t) sp.n_layer);
    g.add_u32(pre + "context_length", 512u);
    g.add_u32(pre + "embedding_length", (uint32_t) sp.n_embd);
    g.add_u32(pre + "feed_forward_length", (uint32_t) sp.n_ff);
    g.add_u32(pre + "vocab_size", (uint32_t) sp.n_vocab);
    g.add_u32(pre + "attention.head_count", (uint32_t) sp.n_head);
    g.add_u32(pre + "attention.head_count_kv", (uint32_t) sp.n_kv);
    g.add_u32(pre + "attention.key_length", (uint32_t) sp.head_dim);
    g.add_u32(pre + "attention.value_length", (uint32_t) sp.head_dim);
    g.add_f32(pre + "attention.layer_norm_rms_epsilon", sp.rms_eps);
    g.add_u32(pre + "attention.sliding_window", (uint32_t) sp.window);
    g.add_bool_arr(pre + "attention.sliding_window_pattern", sp.swa_pattern);
    g.add_u32(pre + "rope.dimension_count", (uint32_t) sp.n_rot);
    g.add_f32(pre + "rope.freq_base", sp.freq_base);
    g.add_f32(pre + "logit_scale", sp.logit_scale);
    g.add_f32(pre + "final_logit_softcapping", sp.softcap);

    auto add_nv4_gguf = [&](const std::string& base, int n_in, int n_out, const std::vector<float>& vals,
                            float ws, float in_sc = 0.0f, std::vector<float>* deq_dst = nullptr) {
        std::vector<uint8_t> raw, tf, ts;
        std::vector<float> dq;
        pack_nvfp4(vals, n_out, n_in, ws, raw, tf, ts, dq);
        g.add_raw_tensor(base + ".weight", {(uint64_t) n_in, (uint64_t) n_out}, 40u, std::move(raw));
        g.add_f32_tensor(base + ".scale", {1u}, {ws});
        if (in_sc > 0.0f) g.add_f32_tensor(base + ".in_scale", {1u}, {in_sc});
        if (deq_dst != nullptr) *deq_dst = std::move(dq);
    };

    add_nv4_gguf("token_embd", sp.n_embd, sp.n_vocab, w.tok_embd, tok_sc, 0.0f,
                 out_deq_w ? &out_deq_w->tok_embd : nullptr);
    g.add_f32_tensor("output_norm.weight", {(uint64_t) sp.n_embd}, w.out_norm);
    add_nv4_gguf("output", sp.n_embd, sp.n_vocab, w.output, out_sc, 0.0f,
                 out_deq_w ? &out_deq_w->output : nullptr);

    const int q_dim = sp.n_head * sp.head_dim;
    const int kv_dim = sp.n_kv * sp.head_dim;
    const float ffn_isc = with_ffn_in_scale ? 0.0020f : 0.0f;
    for (int il = 0; il < sp.n_layer; ++il) {
        const auto& L = w.layers[(size_t) il];
        auto* DL = out_deq_w ? &out_deq_w->layers[(size_t) il] : nullptr;
        const std::string p = "blk." + std::to_string(il) + ".";
        g.add_f32_tensor(p + "attn_norm.weight", {(uint64_t) sp.n_embd}, L.attn_norm);
        g.add_f32_tensor(p + "post_attention_norm.weight", {(uint64_t) sp.n_embd}, L.post_attn);
        g.add_f32_tensor(p + "ffn_norm.weight", {(uint64_t) sp.n_embd}, L.ffn_norm);
        g.add_f32_tensor(p + "post_ffw_norm.weight", {(uint64_t) sp.n_embd}, L.post_ffn);
        g.add_f32_tensor(p + "attn_q_norm.weight", {(uint64_t) sp.head_dim}, L.q_norm);
        g.add_f32_tensor(p + "attn_k_norm.weight", {(uint64_t) sp.head_dim}, L.k_norm);
        const float ws_qkvg = 0.00121f + 0.0001f * (float) il;
        const float ws_gu = 0.00151f + 0.0001f * (float) il;
        if (sp.fused_qkv) {
            std::vector<float> qkv;
            qkv.reserve(L.wq.size() + L.wk.size() + L.wv.size());
            qkv.insert(qkv.end(), L.wq.begin(), L.wq.end());
            qkv.insert(qkv.end(), L.wk.begin(), L.wk.end());
            qkv.insert(qkv.end(), L.wv.begin(), L.wv.end());
            std::vector<float> dq_qkv;
            add_nv4_gguf(p + "attn_qkv", sp.n_embd, q_dim + 2 * kv_dim, qkv, ws_qkvg, 0.0f,
                         DL ? &dq_qkv : nullptr);
            if (DL != nullptr) {
                const size_t qn = L.wq.size();
                const size_t kvn = L.wk.size();
                DL->wq.assign(dq_qkv.begin(), dq_qkv.begin() + (ptrdiff_t) qn);
                DL->wk.assign(dq_qkv.begin() + (ptrdiff_t) qn, dq_qkv.begin() + (ptrdiff_t) (qn + kvn));
                DL->wv.assign(dq_qkv.begin() + (ptrdiff_t) (qn + kvn), dq_qkv.end());
            }
        } else {
            add_nv4_gguf(p + "attn_q", sp.n_embd, q_dim, L.wq, ws_qkvg, 0.0f, DL ? &DL->wq : nullptr);
            add_nv4_gguf(p + "attn_k", sp.n_embd, kv_dim, L.wk, ws_qkvg, 0.0f, DL ? &DL->wk : nullptr);
            add_nv4_gguf(p + "attn_v", sp.n_embd, kv_dim, L.wv, ws_qkvg, 0.0f, DL ? &DL->wv : nullptr);
        }
        add_nv4_gguf(p + "attn_gate", sp.n_embd, q_dim, L.wgate, ws_qkvg, 0.0f, DL ? &DL->wgate : nullptr);
        add_nv4_gguf(p + "attn_output", q_dim, sp.n_embd, L.wo, 0.00131f, 0.0f, DL ? &DL->wo : nullptr);
        add_nv4_gguf(p + "ffn_gate", sp.n_embd, sp.n_ff, L.ffn_gate, ws_gu, ffn_isc, DL ? &DL->ffn_gate : nullptr);
        add_nv4_gguf(p + "ffn_up", sp.n_embd, sp.n_ff, L.ffn_up, ws_gu, ffn_isc, DL ? &DL->ffn_up : nullptr);
        add_nv4_gguf(p + "ffn_down", sp.n_ff, sp.n_embd, L.ffn_down, 0.00141f, ffn_isc, DL ? &DL->ffn_down : nullptr);
    }
    g.write(path);
}

void test_wave2_track3_native_nvfp4(const std::string& tmp) {
    std::printf("[Wave 2 Track 3] Native ModelOpt QAT NVFP4 dense + embed_gather + NVFP4 DFlash-2 + caps...\n");

    // ---- Track3-2: kTypeNVFP4 (40) GPU embed_gather (cuda_embed_gather in muse_kernels_norm.cu) with scale != 1 ----
    // Note: q4_embed_gather lives in qwen4.cu (held at 0-byte diff vs origin/main); Engine routes tok_type == 40u to
    // cuda_embed_gather while keeping all non-NVFP4 models on q4_embed_gather.
    {
        constexpr int kV = 32;
        constexpr int kE = 256;
        constexpr int kN = 9;
        constexpr float kScale = 0.001069568f;
        CHECK(cuda_embed_gather_type_supported(40u, kE), "Track3-2 cuda_embed_gather_type_supported(40, 256) must be true");
        CHECK(cuda_embed_gather_type_supported(40u, 192), "Track3-2 cuda_embed_gather_type_supported(40, 192) must be true");
        CHECK(!cuda_embed_gather_type_supported(40u, 96), "Track3-2 cuda_embed_gather_type_supported(40, 96) must be false");

        const auto h_w = make_weights((size_t) kV * kE, 30021u, 0.35f);
        std::vector<uint8_t> ggml_w, mo_fp4, mo_sf;
        std::vector<float> deq_w;
        pack_nvfp4(h_w, kV, kE, kScale, ggml_w, mo_fp4, mo_sf, deq_w);
        const size_t row_bytes = (size_t) (kE / 64) * 36u;

        const std::vector<int32_t> h_ids = {0, 7, 31, 13, 0, 22, 5, 19, 31};
        std::vector<float> ref((size_t) kN * kE, 0.0f);
        std::vector<float> cpu_row(kE, 0.0f);
        for (int i = 0; i < kN; ++i) {
            type_to_floats(40u, ggml_w.data() + (size_t) h_ids[i] * row_bytes, cpu_row.data(), kE);
            for (int c = 0; c < kE; ++c) {
                ref[(size_t) i * kE + c] = cpu_row[c] * kScale;
                CHECK(std::fabs(ref[(size_t) i * kE + c] - deq_w[(size_t) h_ids[i] * kE + c]) < 1e-6f,
                      "Track3-2 pack_nvfp4 vs type_to_floats mismatch");
            }
        }

        void* d_tbl = nullptr;
        int32_t* d_ids = nullptr;
        float* d_out = nullptr;
        cudaStream_t st = nullptr;
        CHECK(cudaStreamCreate(&st) == cudaSuccess, "Track3-2 stream");
        CHECK(cudaMalloc(&d_tbl, ggml_w.size()) == cudaSuccess &&
                  cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)) == cudaSuccess &&
                  cudaMalloc(&d_out, ref.size() * sizeof(float)) == cudaSuccess,
              "Track3-2 cudaMalloc");
        CHECK(cudaMemcpy(d_tbl, ggml_w.data(), ggml_w.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) ==
                      cudaSuccess,
              "Track3-2 H2D");

        cuda_embed_gather(d_tbl, 40u, row_bytes, (uint64_t) kV, d_ids, d_out, kE, 1, kN, kScale, st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track3-2 sync");

        std::vector<float> got(ref.size());
        CHECK(cudaMemcpy(got.data(), d_out, ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
              "Track3-2 D2H");
        const float diff = max_abs_diff_f32(got, ref);
        CHECK(diff < 1e-6f, "Track3-2 cuda_embed_gather(40) max_abs exceeded 1e-6");
        std::printf("  [Track3-2 kTypeNVFP4(40) cuda_embed_gather scale=%.6f] cuda_diff=%.3e PASS\n",
                    kScale, diff);

        cudaFree(d_tbl);
        cudaFree(d_ids);
        cudaFree(d_out);
        cudaStreamDestroy(st);
    }

    // ---- Track3-1: Nvfp4LinearCtx repack + cuBLASLt (M=1..1024 + strip4096) + gemv_256t_m1 + swiglu_down + split + Graph ----
    if (muse_nvfp4_dense::device_supported(0)) {
        using namespace muse_nvfp4_dense;
        cudaStream_t st = nullptr;
        CHECK(cudaStreamCreate(&st) == cudaSuccess, "Track3-1 stream");

        constexpr int K = 256;
        constexpr int N1 = 256;
        constexpr int N_non128 = 320;
        constexpr int N_wide = 8704;  // > 8192 -> triggers strip4096 at M=1024!
        constexpr int N_ff = 512;

        const auto hw_dyn = make_weights((size_t) N1 * K, 31001u, 0.25f);
        const auto hw_stat = make_weights((size_t) N1 * K, 31002u, 0.25f);
        const auto hw_n128 = make_weights((size_t) N_non128 * K, 31003u, 0.25f);
        const auto hw_wide = make_weights((size_t) N_wide * K, 31004u, 0.18f);
        const auto hw_dn_stat = make_weights((size_t) N1 * N_ff, 31005u, 0.20f);
        const auto hw_dn_dyn = make_weights((size_t) N1 * N_ff, 31006u, 0.20f);

        std::vector<uint8_t> g_dyn, g_stat, g_n128, g_wide, g_dn_stat, g_dn_dyn, tmp_f, tmp_s;
        std::vector<float> dq_dyn, dq_stat, dq_n128, dq_wide, dq_dn_stat, dq_dn_dyn;
        const float ws_dyn = 0.00137f, ws_stat = 0.00211f, ws_n128 = 0.00153f, ws_wide = 0.00119f;
        const float ws_dn_s = 0.00171f, ws_dn_d = 0.00193f;
        const float in_sc_stat = 0.00050f;
        const float in_sc_dn = 0.00040f;

        pack_nvfp4(hw_dyn, N1, K, ws_dyn, g_dyn, tmp_f, tmp_s, dq_dyn);
        pack_nvfp4(hw_stat, N1, K, ws_stat, g_stat, tmp_f, tmp_s, dq_stat);
        pack_nvfp4(hw_n128, N_non128, K, ws_n128, g_n128, tmp_f, tmp_s, dq_n128);
        pack_nvfp4(hw_wide, N_wide, K, ws_wide, g_wide, tmp_f, tmp_s, dq_wide);
        pack_nvfp4(hw_dn_stat, N1, N_ff, ws_dn_s, g_dn_stat, tmp_f, tmp_s, dq_dn_stat);
        pack_nvfp4(hw_dn_dyn, N1, N_ff, ws_dn_d, g_dn_dyn, tmp_f, tmp_s, dq_dn_dyn);

        Nvfp4LinearCtx ctx;
        Nvfp4Matrix m_dyn, m_stat, m_n128, m_wide, m_dn_stat, m_dn_dyn;
        for (int pass = 0; pass < 2; ++pass) {
            ctx.begin_pass(pass, 0);
            m_dyn = ctx.reserve_or_upload_ggml(pass, g_dyn.data(), N1, K, ws_dyn, 0.0f, false, st);
            m_stat = ctx.reserve_or_upload_ggml(pass, g_stat.data(), N1, K, ws_stat, in_sc_stat, true, st);
            m_n128 = ctx.reserve_or_upload_ggml(pass, g_n128.data(), N_non128, K, ws_n128, 0.0f, false, st);
            m_wide = ctx.reserve_or_upload_ggml(pass, g_wide.data(), N_wide, K, ws_wide, 0.0f, false, st);
            m_dn_stat = ctx.reserve_or_upload_ggml(pass, g_dn_stat.data(), N1, N_ff, ws_dn_s, in_sc_dn, true, st);
            m_dn_dyn = ctx.reserve_or_upload_ggml(pass, g_dn_dyn.data(), N1, N_ff, ws_dn_d, 0.0f, false, st);
        }
        ctx.end_upload(st);
        CHECK(ctx.arena_bytes() > 0, "Track3-1 arena_bytes must be > 0");

        const int nk_pairs[] = {N1, K, N_non128, K, N_wide, K, N1, N_ff};
        const int m_buckets[] = {16, 32, 64, 128, 256, 512, 1024};
        ctx.prewarm(1024, N_ff, N_wide, nk_pairs, 4, m_buckets, 7, st, false, 1);

        auto cpu_gemm = [](const std::vector<float>& X, const std::vector<float>& W, int M, int N, int Kin) {
            std::vector<float> Y((size_t) M * N, 0.0f);
            for (int r = 0; r < M; ++r) {
                for (int o = 0; o < N; ++o) {
                    double s = 0.0;
                    const float* xr = X.data() + (size_t) r * Kin;
                    const float* wr = W.data() + (size_t) o * Kin;
                    for (int k = 0; k < Kin; ++k) s += (double) xr[k] * (double) wr[k];
                    Y[(size_t) r * N + o] = (float) s;
                }
            }
            return Y;
        };

        float* d_x = nullptr;
        float* d_y = nullptr;
        CHECK(cudaMalloc(&d_x, (size_t) 1024 * N_ff * 2u * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&d_y, (size_t) 1024 * N_wide * sizeof(float)) == cudaSuccess,
              "Track3-1 alloc IO");

        // Verify M = 1, 4, 16, 64, 128, 256, 512, 1024.
        const int test_ms[] = {1, 4, 16, 64, 128, 256, 512, 1024};
        for (int M : test_ms) {
            const auto h_x = make_weights((size_t) M * K, 31100u + (uint32_t) M, 0.7f);
            CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "Track3-1 cp X");

            // Dynamic scale matmul
            ctx.matmul(m_dyn, d_x, d_y, M, st, 0, false);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track3-1 sync dyn");
            std::vector<float> got((size_t) M * N1);
            CHECK(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "Track3-1 D2H dyn");
            const auto ref = cpu_gemm(h_x, dq_dyn, M, N1, K);
            float mx = 0.0f;
            double rr = 0.0;
            const double c = cos_and_stats(got, ref, mx, rr);
            if (M == 1) {
                if (ctx.sm120_plan_active()) {
                    CHECK(c > 0.990 && rr < 0.14, "Track3-1 sm120 cuBLASLt M=1 dynamic NVFP4 parity diverged");
                    // Also verify explicit force_gemv_m1=true stays bit-exact W4A32 at M=1 (HEAD_F32 path).
                    ctx.matmul(m_dyn, d_x, d_y, 1, st, 0, /*force_gemv_m1=*/true);
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track3-1 sync force_gemv M=1");
                    std::vector<float> got_m1_f32((size_t) N1);
                    CHECK(cudaMemcpy(got_m1_f32.data(), d_y, got_m1_f32.size() * sizeof(float),
                                     cudaMemcpyDeviceToHost) == cudaSuccess,
                          "Track3-1 D2H force_gemv M=1");
                    CHECK(max_abs_diff_f32(got_m1_f32, ref) < 1e-4f,
                          "Track3-1 force_gemv_m1 M=1 W4A32 parity exceeded 1e-4");
                } else {
                    CHECK(mx < 1e-4f, "Track3-1 gemv_256t_m1 M=1 parity exceeded 1e-4");
                }
            } else {
                CHECK(c > 0.990 && rr < 0.14, "Track3-1 cuBLASLt dynamic NVFP4 parity diverged");
            }

            // Static input_scale matmul + non-128 N matmul
            if (M == 4 || M == 16 || M == 128 || M == 512) {
                ctx.matmul(m_stat, d_x, d_y, M, st, 0, false);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track3-1 sync stat");
                CHECK(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "Track3-1 D2H stat");
                const auto ref_s = cpu_gemm(h_x, dq_stat, M, N1, K);
                float mxs = 0.0f;
                double rrs = 0.0;
                const double cs = cos_and_stats(got, ref_s, mxs, rrs);
                CHECK(cs > 0.990 && rrs < 0.14, "Track3-1 cuBLASLt static input_scale parity diverged");

                ctx.matmul(m_n128, d_x, d_y, M, st, 0, false);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track3-1 sync n128");
                std::vector<float> got_n128((size_t) M * N_non128);
                CHECK(cudaMemcpy(got_n128.data(), d_y, got_n128.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess,
                      "Track3-1 D2H n128");
                const auto ref_n128 = cpu_gemm(h_x, dq_n128, M, N_non128, K);
                float mxn = 0.0f;
                double rrn = 0.0;
                const double cn = cos_and_stats(got_n128, ref_n128, mxn, rrn);
                CHECK(cn > 0.990 && rrn < 0.14, "Track3-1 non-128 N parity diverged");
            }

            // W4A32 forced GEMV for M == 4 (HEAD_F32 path)
            if (M == 4) {
                ctx.matmul(m_n128, d_x, d_y, M, st, 0, /*force_gemv_m1=*/true);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track3-1 sync force_gemv");
                std::vector<float> got_f32((size_t) M * N_non128);
                CHECK(cudaMemcpy(got_f32.data(), d_y, got_f32.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess,
                      "Track3-1 D2H force_gemv");
                const auto ref_f32 = cpu_gemm(h_x, dq_n128, M, N_non128, K);
                const float df = max_abs_diff_f32(got_f32, ref_f32);
                CHECK(df < 1e-4f, "Track3-1 force_gemv_m1 M=4 parity exceeded 1e-4");
            }

            // strip4096 path: N=8704 > 8192 at M=1024!
            if (M == 1024) {
                ctx.matmul(m_wide, d_x, d_y, M, st, 0, false);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track3-1 sync strip4096");
                std::vector<float> got_w((size_t) M * N_wide);
                CHECK(cudaMemcpy(got_w.data(), d_y, got_w.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "Track3-1 D2H strip4096");
                // Spot-check first 4 rows and last 4 rows across all 8704 cols (covers all 3 strips: 0..4095, 4096..8191, 8192..8703).
                std::vector<float> sub_got, sub_ref;
                for (int r : {0, 1, 511, 1023}) {
                    for (int o = 0; o < N_wide; ++o) {
                        double s = 0.0;
                        const float* xr = h_x.data() + (size_t) r * K;
                        const float* wr = dq_wide.data() + (size_t) o * K;
                        for (int k = 0; k < K; ++k) s += (double) xr[k] * (double) wr[k];
                        sub_got.push_back(got_w[(size_t) r * N_wide + o]);
                        sub_ref.push_back((float) s);
                    }
                }
                float mxw = 0.0f;
                double rrw = 0.0;
                const double cw = cos_and_stats(sub_got, sub_ref, mxw, rrw);
                CHECK(cw > 0.990 && rrw < 0.14, "Track3-1 strip4096 M=1024 N=8704 parity diverged");
            }
        }

        // Verify swiglu_down (M=1 W4A32 + M=16 static & dynamic).
        for (int M : {1, 16}) {
            const auto h_gu = make_weights((size_t) M * (2 * N_ff), 31200u + (uint32_t) M, 0.8f);
            std::vector<float> h_sw((size_t) M * N_ff);
            for (int r = 0; r < M; ++r) {
                for (int i = 0; i < N_ff; ++i) {
                    const float g = h_gu[(size_t) r * (2 * N_ff) + i];
                    const float u = h_gu[(size_t) r * (2 * N_ff) + N_ff + i];
                    h_sw[(size_t) r * N_ff + i] = (g / (1.0f + std::exp(-g))) * u;
                }
            }
            CHECK(cudaMemcpy(d_x, h_gu.data(), h_gu.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "Track3-1 cp gu");
            ctx.swiglu_down(m_dn_stat, d_x, d_y, nullptr, M, N_ff, st, 0);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track3-1 sync swiglu stat");
            std::vector<float> got_s((size_t) M * N1);
            CHECK(cudaMemcpy(got_s.data(), d_y, got_s.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "Track3-1 D2H swiglu stat");
            const auto ref_s = cpu_gemm(h_sw, dq_dn_stat, M, N1, N_ff);
            float mxs = 0.0f;
            double rrs = 0.0;
            const double cs = cos_and_stats(got_s, ref_s, mxs, rrs);
            if (M == 1 && !ctx.sm120_plan_active()) CHECK(mxs < 1e-4f, "Track3-1 swiglu_down M=1 parity exceeded 1e-4");
            else CHECK(cs > 0.990 && rrs < 0.14, "Track3-1 swiglu_down static parity diverged");

            ctx.swiglu_down(m_dn_dyn, d_x, d_y, nullptr, M, N_ff, st, 0);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track3-1 sync swiglu dyn");
            std::vector<float> got_d((size_t) M * N1);
            CHECK(cudaMemcpy(got_d.data(), d_y, got_d.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "Track3-1 D2H swiglu dyn");
            const auto ref_d = cpu_gemm(h_sw, dq_dn_dyn, M, N1, N_ff);
            float mxd = 0.0f;
            double rrd = 0.0;
            const double cd = cos_and_stats(got_d, ref_d, mxd, rrd);
            if (M == 1 && !ctx.sm120_plan_active()) CHECK(mxd < 1e-4f, "Track3-1 swiglu_down dyn M=1 parity exceeded 1e-4");
            else CHECK(cd > 0.990 && rrd < 0.14, "Track3-1 swiglu_down dyn parity diverged");
        }

        // Verify split_qkv_gate bit-exactness (M=17, q_dim=128, kv_dim=64).
        {
            constexpr int Msp = 17, Qd = 128, KVd = 64;
            const int tot = Qd + 2 * KVd + Qd;
            const auto h_src = make_weights((size_t) Msp * tot, 31300u, 1.5f);
            float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dg = nullptr;
            CHECK(cudaMalloc(&dq, (size_t) Msp * Qd * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dk, (size_t) Msp * KVd * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dv, (size_t) Msp * KVd * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dg, (size_t) Msp * Qd * sizeof(float)) == cudaSuccess,
                  "Track3-1 split alloc");
            CHECK(cudaMemcpy(d_x, h_src.data(), h_src.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "Track3-1 split H2D");
            split_qkv_gate(d_x, dq, dk, dv, dg, Msp, Qd, KVd, st);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track3-1 split sync");
            std::vector<float> gq((size_t) Msp * Qd), gk((size_t) Msp * KVd), gv((size_t) Msp * KVd), gg((size_t) Msp * Qd);
            CHECK(cudaMemcpy(gq.data(), dq, gq.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(gk.data(), dk, gk.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(gv.data(), dv, gv.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(gg.data(), dg, gg.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "Track3-1 split D2H");
            for (int r = 0; r < Msp; ++r) {
                const float* row = h_src.data() + (size_t) r * tot;
                for (int i = 0; i < Qd; ++i) {
                    CHECK(gq[(size_t) r * Qd + i] == row[i], "Track3-1 split Q mismatch");
                    CHECK(gg[(size_t) r * Qd + i] == row[Qd + 2 * KVd + i], "Track3-1 split gate mismatch");
                }
                for (int i = 0; i < KVd; ++i) {
                    CHECK(gk[(size_t) r * KVd + i] == row[Qd + i], "Track3-1 split K mismatch");
                    CHECK(gv[(size_t) r * KVd + i] == row[Qd + KVd + i], "Track3-1 split V mismatch");
                }
            }
            cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg);
        }

        // Verify bit-exact CUDA Graph capture & multi-replay across dynamic, static, M=1, and swiglu_down!
        {
            constexpr int Mg = 16;
            float *d_x16 = nullptr, *d_gu16 = nullptr, *d_y1 = nullptr, *d_y2 = nullptr, *d_y3 = nullptr, *d_y4 = nullptr;
            CHECK(cudaMalloc(&d_x16, (size_t) Mg * K * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&d_gu16, (size_t) Mg * (2 * N_ff) * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&d_y1, (size_t) Mg * N1 * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&d_y2, (size_t) Mg * N1 * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&d_y3, (size_t) N1 * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&d_y4, (size_t) Mg * N1 * sizeof(float)) == cudaSuccess,
                  "Track3-1 graph alloc");

            auto run_ops = [&]() {
                ctx.matmul(m_dyn, d_x16, d_y1, Mg, st, 0, false);
                ctx.matmul(m_stat, d_x16, d_y2, Mg, st, 0, false);
                ctx.matmul(m_dyn, d_x16, d_y3, 1, st, 0, false);
                ctx.swiglu_down(m_dn_dyn, d_gu16, d_y4, nullptr, Mg, N_ff, st, 0);
            };
            auto read_all = [&]() {
                std::vector<float> out((size_t) (3 * Mg + 1) * N1);
                CHECK(cudaMemcpy(out.data(), d_y1, (size_t) Mg * N1 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(out.data() + (size_t) Mg * N1, d_y2, (size_t) Mg * N1 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(out.data() + (size_t) 2 * Mg * N1, d_y3, (size_t) N1 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(out.data() + (size_t) (2 * Mg + 1) * N1, d_y4, (size_t) Mg * N1 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "Track3-1 graph D2H");
                return out;
            };

            const auto x_a = make_weights((size_t) Mg * K, 31401u, 0.6f);
            const auto gu_a = make_weights((size_t) Mg * (2 * N_ff), 31402u, 0.7f);
            CHECK(cudaMemcpy(d_x16, x_a.data(), x_a.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_gu16, gu_a.data(), gu_a.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "Track3-1 graph H2D A");
            run_ops();
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track3-1 eager A");
            const auto eager_a = read_all();

            cudaGraph_t gr = nullptr;
            cudaGraphExec_t gx = nullptr;
            CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "Track3-1 begin capture");
            run_ops();
            CHECK(cudaStreamEndCapture(st, &gr) == cudaSuccess &&
                      cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0) == cudaSuccess,
                  "Track3-1 end/instantiate capture");
            cudaGraphDestroy(gr);

            CHECK(cudaGraphLaunch(gx, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess, "Track3-1 replay A");
            const auto graph_a = read_all();
            CHECK(max_abs_diff_f32(graph_a, eager_a) == 0.0f, "Track3-1 CUDA Graph replay A must be bit-exact vs eager");

            // Replay B with completely different inputs (exercises auto-resetting amax & device alpha inside graph!).
            const auto x_b = make_weights((size_t) Mg * K, 31501u, 1.1f);
            const auto gu_b = make_weights((size_t) Mg * (2 * N_ff), 31502u, 1.3f);
            CHECK(cudaMemcpy(d_x16, x_b.data(), x_b.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(d_gu16, gu_b.data(), gu_b.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "Track3-1 graph H2D B");
            CHECK(cudaGraphLaunch(gx, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess, "Track3-1 replay B");
            const auto graph_b = read_all();
            run_ops();
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track3-1 eager B");
            const auto eager_b = read_all();
            CHECK(max_abs_diff_f32(graph_b, eager_b) == 0.0f, "Track3-1 CUDA Graph replay B must be bit-exact vs eager");

            cudaGraphExecDestroy(gx);
            cudaFree(d_x16); cudaFree(d_gu16); cudaFree(d_y1); cudaFree(d_y2); cudaFree(d_y3); cudaFree(d_y4);
        }

        // Verify shared for_each_m_slice prewarm + CUDA Graph capture/replay for M=528 (512+16) & M=533 (512+16+5)
        // AND n_slots=2 slot=1 execution on a fresh context prewarmed with ONLY {528, 533}!
        {
            Nvfp4LinearCtx ctx2;
            Nvfp4Matrix m2_dyn, m2_dn;
            for (int pass = 0; pass < 2; ++pass) {
                ctx2.begin_pass(pass, 0);
                m2_dyn = ctx2.reserve_or_upload_ggml(pass, g_dyn.data(), N1, K, ws_dyn, 0.0f, false, st);
                m2_dn = ctx2.reserve_or_upload_ggml(pass, g_dn_dyn.data(), N1, N_ff, ws_dn_d, 0.0f, false, st);
            }
            ctx2.end_upload(st);
            const int nk2[] = {N1, K, N1, N_ff};
            const int mb2[] = {528, 533};
            ctx2.prewarm(533, N_ff, N1, nk2, 2, mb2, 2, st, /*with_bf16=*/false, /*n_slots=*/2);

            float *dx533 = nullptr, *dgu533 = nullptr, *dy528 = nullptr, *dy533 = nullptr, *dysw533 = nullptr;
            CHECK(cudaMalloc(&dx533, (size_t) 533 * K * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dgu533, (size_t) 533 * (2 * N_ff) * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dy528, (size_t) 528 * N1 * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dy533, (size_t) 533 * N1 * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dysw533, (size_t) 533 * N1 * sizeof(float)) == cudaSuccess,
                  "Track3-1 sub-slice graph alloc");

            auto run_sub_ops = [&]() {
                ctx2.matmul(m2_dyn, dx533, dy528, 528, st, /*slot=*/0, false);
                ctx2.matmul(m2_dyn, dx533, dy533, 533, st, /*slot=*/1, false);
                ctx2.swiglu_down(m2_dn, dgu533, dysw533, nullptr, 533, N_ff, st, /*slot=*/1);
            };
            auto read_sub_all = [&]() {
                std::vector<float> out((size_t) (528 + 533 + 533) * N1);
                CHECK(cudaMemcpy(out.data(), dy528, (size_t) 528 * N1 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(out.data() + (size_t) 528 * N1, dy533, (size_t) 533 * N1 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(out.data() + (size_t) (528 + 533) * N1, dysw533, (size_t) 533 * N1 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "Track3-1 sub-slice D2H");
                return out;
            };

            // Capture FIRST before any eager call so missing sub-slice plans (512, 16) would fail immediately!
            cudaGraph_t gr2 = nullptr;
            cudaGraphExec_t gx2 = nullptr;
            CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "Track3-1 sub begin capture");
            run_sub_ops();
            CHECK(cudaStreamEndCapture(st, &gr2) == cudaSuccess &&
                      cudaGraphInstantiate(&gx2, gr2, nullptr, nullptr, 0) == cudaSuccess,
                  "Track3-1 sub end/instantiate capture");
            cudaGraphDestroy(gr2);

            for (int rep = 0; rep < 2; ++rep) {
                const auto hx = make_weights((size_t) 533 * K, 31600u + (uint32_t) rep * 17u, 0.65f + 0.25f * rep);
                const auto hgu = make_weights((size_t) 533 * (2 * N_ff), 31700u + (uint32_t) rep * 17u, 0.75f);
                CHECK(cudaMemcpy(dx533, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(dgu533, hgu.data(), hgu.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                      "Track3-1 sub H2D");
                CHECK(cudaGraphLaunch(gx2, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess,
                      "Track3-1 sub graph launch");
                const auto got_g = read_sub_all();
                run_sub_ops();
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track3-1 sub eager");
                const auto got_e = read_sub_all();
                CHECK(max_abs_diff_f32(got_g, got_e) == 0.0f,
                      "Track3-1 M=528/533 slot=0/1 graph replay must be bit-exact vs eager");

                // Spot-check tail rows (511, 512, 527, 528, 532) against CPU FP32 reference.
                std::vector<float> sub_g, sub_r;
                for (int r : {0, 511, 512, 527, 528, 532}) {
                    for (int o = 0; o < N1; ++o) {
                        double s = 0.0;
                        const float* xr = hx.data() + (size_t) r * K;
                        const float* wr = dq_dyn.data() + (size_t) o * K;
                        for (int k = 0; k < K; ++k) s += (double) xr[k] * (double) wr[k];
                        sub_g.push_back(got_g[(size_t) (528 + r) * N1 + o]);
                        sub_r.push_back((float) s);
                    }
                }
                float mxs = 0.0f;
                double rrs = 0.0;
                const double cs = cos_and_stats(sub_g, sub_r, mxs, rrs);
                CHECK(cs > 0.990 && rrs < 0.14, "Track3-1 M=533 slot=1 tail-row parity diverged");
            }
            cudaGraphExecDestroy(gx2);
            cudaFree(dx533); cudaFree(dgu533); cudaFree(dy528); cudaFree(dy533); cudaFree(dysw533);
        }

        // Odd groups64_per_row (K_odd=192 -> 3 groups/row) + odd M (5, 7) proves half-warp hmask shuffle safety
        // (odd M * odd groups64_per_row puts an active half-warp and an early-returning half-warp in the same warp),
        // plus fail-closed check when prewarm() was omitted.
        {
            constexpr int K_odd = 192;  // 3 * 64 -> odd groups64_per_row
            constexpr int N_odd = 128;
            const auto w_od = make_weights((size_t) N_odd * K_odd, 31801u, 0.25f);
            const auto w_os = make_weights((size_t) N_odd * K_odd, 31802u, 0.25f);
            const float ws_od = 0.00161f, ws_os = 0.00187f;
            std::vector<uint8_t> g_od, g_os;
            std::vector<float> dq_od, dq_os;
            pack_nvfp4(w_od, N_odd, K_odd, ws_od, g_od, tmp_f, tmp_s, dq_od);
            pack_nvfp4(w_os, N_odd, K_odd, ws_os, g_os, tmp_f, tmp_s, dq_os);
            const float in_sc_odd = 0.00050f;

            Nvfp4LinearCtx ctx_odd;
            Nvfp4Matrix m_od{}, m_os{};
            for (int pass = 0; pass < 2; ++pass) {
                ctx_odd.begin_pass(pass, 0);
                m_od = ctx_odd.reserve_or_upload_ggml(pass, g_od.data(), N_odd, K_odd, ws_od, 0.0f, false, st);
                m_os = ctx_odd.reserve_or_upload_ggml(pass, g_os.data(), N_odd, K_odd, ws_os, in_sc_odd, true, st);
            }
            ctx_odd.end_upload(st);

            float *dx_odd = nullptr, *dgu_odd = nullptr, *dy_odd = nullptr;
            CHECK(cudaMalloc(&dx_odd, (size_t) 7 * K_odd * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dgu_odd, (size_t) 7 * (2 * K_odd) * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dy_odd, (size_t) 7 * N_odd * sizeof(float)) == cudaSuccess,
                  "Track3-1 odd alloc");

            // Fail-closed before prewarm(): must throw std::runtime_error instead of launching on null scratch.
            bool threw_unprewarmed = false;
            try {
                ctx_odd.matmul(m_od, dx_odd, dy_odd, 5, st, 0, false);
            } catch (const std::runtime_error&) {
                threw_unprewarmed = true;
            }
            CHECK(threw_unprewarmed, "Track3-1 unprewarmed matmul(M=5) must fail closed");

            const int nk_odd[] = {N_odd, K_odd};
            const int mb_odd[] = {5, 7};
            ctx_odd.prewarm(7, K_odd, N_odd, nk_odd, 1, mb_odd, 2, st, /*with_bf16=*/false, /*n_slots=*/1);

            for (int M : {5, 7}) {
                const auto hx = make_weights((size_t) M * K_odd, 31810u + (uint32_t) M, 0.7f);
                const auto hgu = make_weights((size_t) M * (2 * K_odd), 31820u + (uint32_t) M, 0.7f);
                CHECK(cudaMemcpy(dx_odd, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(dgu_odd, hgu.data(), hgu.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                      "Track3-1 odd H2D");

                auto check_odd = [&](const std::vector<float>& got, const std::vector<float>& ref, const char* msg) {
                    float mx = 0.0f;
                    double rr = 0.0;
                    const double c = cos_and_stats(got, ref, mx, rr);
                    CHECK(c > 0.990 && rr < 0.14, msg);
                };

                // Dynamic + static matmul
                const auto ref_d = cpu_gemm(hx, dq_od, M, N_odd, K_odd);
                const auto ref_s = cpu_gemm(hx, dq_os, M, N_odd, K_odd);

                std::vector<float> got((size_t) M * N_odd);
                ctx_odd.matmul(m_od, dx_odd, dy_odd, M, st, 0, false);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                          cudaMemcpy(got.data(), dy_odd, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "Track3-1 odd dyn matmul");
                check_odd(got, ref_d, "Track3-1 odd K=192 dyn matmul parity diverged");

                ctx_odd.matmul(m_os, dx_odd, dy_odd, M, st, 0, false);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                          cudaMemcpy(got.data(), dy_odd, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "Track3-1 odd stat matmul");
                check_odd(got, ref_s, "Track3-1 odd K=192 stat matmul parity diverged");

                // Dynamic + static swiglu_down
                std::vector<float> h_swi((size_t) M * K_odd);
                for (int r = 0; r < M; ++r) {
                    for (int k = 0; k < K_odd; ++k) {
                        const float g = hgu[(size_t) r * (2 * K_odd) + k];
                        const float u = hgu[(size_t) r * (2 * K_odd) + K_odd + k];
                        h_swi[(size_t) r * K_odd + k] = (g / (1.0f + std::exp(-g))) * u;
                    }
                }
                const auto ref_sw_d = cpu_gemm(h_swi, dq_od, M, N_odd, K_odd);
                const auto ref_sw_s = cpu_gemm(h_swi, dq_os, M, N_odd, K_odd);

                ctx_odd.swiglu_down(m_od, dgu_odd, dy_odd, nullptr, M, K_odd, st, 0);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                          cudaMemcpy(got.data(), dy_odd, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "Track3-1 odd dyn swiglu_down");
                check_odd(got, ref_sw_d, "Track3-1 odd K=192 dyn swiglu_down parity diverged");

                ctx_odd.swiglu_down(m_os, dgu_odd, dy_odd, nullptr, M, K_odd, st, 0);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                          cudaMemcpy(got.data(), dy_odd, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "Track3-1 odd stat swiglu_down");
                check_odd(got, ref_sw_s, "Track3-1 odd K=192 stat swiglu_down parity diverged");

                // Graph capture + bit-exact replay on odd M & odd groups64_per_row
                cudaGraph_t gr_o = nullptr;
                cudaGraphExec_t gx_o = nullptr;
                CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
                      "Track3-1 odd begin capture");
                ctx_odd.swiglu_down(m_od, dgu_odd, dy_odd, nullptr, M, K_odd, st, 0);
                CHECK(cudaStreamEndCapture(st, &gr_o) == cudaSuccess &&
                          cudaGraphInstantiate(&gx_o, gr_o, nullptr, nullptr, 0) == cudaSuccess,
                      "Track3-1 odd end/inst capture");
                cudaGraphDestroy(gr_o);
                std::vector<float> got_g((size_t) M * N_odd), got_e((size_t) M * N_odd);
                CHECK(cudaGraphLaunch(gx_o, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess &&
                          cudaMemcpy(got_g.data(), dy_odd, got_g.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "Track3-1 odd graph launch");
                ctx_odd.swiglu_down(m_od, dgu_odd, dy_odd, nullptr, M, K_odd, st, 0);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                          cudaMemcpy(got_e.data(), dy_odd, got_e.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "Track3-1 odd eager");
                CHECK(max_abs_diff_f32(got_g, got_e) == 0.0f, "Track3-1 odd K=192 graph replay must be bit-exact");
                cudaGraphExecDestroy(gx_o);
            }
            cudaFree(dx_odd); cudaFree(dgu_odd); cudaFree(dy_odd);
        }

        // Wide N > 16384 (20992 = 5 * 4096 + 512) at M = 1024 exercises sm_120 strip4096 (both full 4096
        // strips and non-zero remainder strip) AND verifies repeated prewarm() on already-warmed shapes is
        // a zero-sync, CUDA Graph capture-safe fast-path no-op.
        {
            constexpr int M_s = 1024;
            constexpr int N_s = 20992;  // > 16384: 5 * 4096 + 512 remainder strip
            constexpr int K_s = 256;
            const auto w_s = make_weights((size_t) N_s * K_s, 31901u, 0.20f);
            const float ws_s = 0.00143f;
            std::vector<uint8_t> g_s;
            std::vector<float> dq_s;
            pack_nvfp4(w_s, N_s, K_s, ws_s, g_s, tmp_f, tmp_s, dq_s);

            Nvfp4LinearCtx ctx_s;
            Nvfp4Matrix m_s{};
            for (int pass = 0; pass < 2; ++pass) {
                ctx_s.begin_pass(pass, 0);
                m_s = ctx_s.reserve_or_upload_ggml(pass, g_s.data(), N_s, K_s, ws_s, 0.0f, false, st);
            }
            ctx_s.end_upload(st);

            const int nk_s[] = {N_s, K_s};
            const int mb_s[] = {16, M_s};
            ctx_s.prewarm(M_s, K_s, N_s, nk_s, 1, mb_s, 2, st, /*with_bf16=*/false, /*n_slots=*/1);

            // Second prewarm() on identical warmed shapes must hit 100% cache with zero stream/sync overhead.
            const auto t_pw_hit0 = std::chrono::steady_clock::now();
            ctx_s.prewarm(M_s, K_s, N_s, nk_s, 1, mb_s, 2, st, /*with_bf16=*/false, /*n_slots=*/1);
            const double pw_hit_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pw_hit0).count();
            CHECK(pw_hit_ms < 2.0, "Track3-1 repeated prewarm() on already-warmed shapes must be zero-sync fast path");

            float *dx_s = nullptr, *dy_s = nullptr;
            CHECK(cudaMalloc(&dx_s, (size_t) M_s * K_s * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dy_s, (size_t) M_s * N_s * sizeof(float)) == cudaSuccess,
                  "Track3-1 strip20k alloc");
            const auto hx_s = make_weights((size_t) M_s * K_s, 31902u, 0.7f);
            CHECK(cudaMemcpy(dx_s, hx_s.data(), hx_s.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "Track3-1 strip20k H2D");

            ctx_s.matmul(m_s, dx_s, dy_s, M_s, st, 0, false);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "Track3-1 strip20k sync");
            std::vector<float> got_s((size_t) M_s * N_s);
            CHECK(cudaMemcpy(got_s.data(), dy_s, got_s.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "Track3-1 strip20k D2H");
            std::vector<float> sub_got, sub_ref;
            for (int r : {0, 1, 511, 1023}) {
                for (int o = 0; o < N_s; ++o) {
                    double acc = 0.0;
                    const float* xr = hx_s.data() + (size_t) r * K_s;
                    const float* wr = dq_s.data() + (size_t) o * K_s;
                    for (int k = 0; k < K_s; ++k) acc += (double) xr[k] * (double) wr[k];
                    sub_got.push_back(got_s[(size_t) r * N_s + o]);
                    sub_ref.push_back((float) acc);
                }
            }
            float mxs20 = 0.0f;
            double rrs20 = 0.0;
            const double cs20 = cos_and_stats(sub_got, sub_ref, mxs20, rrs20);
            CHECK(cs20 > 0.990 && rrs20 < 0.14, "Track3-1 strip4096 M=1024 N=20992 (>16384) parity diverged");

            // Calling prewarm() on warmed shapes inside CUDA Graph capture must succeed cleanly with bit-exact replay.
            cudaGraph_t gr_pw = nullptr;
            cudaGraphExec_t gx_pw = nullptr;
            CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
                  "Track3-1 warmed prewarm begin capture");
            ctx_s.prewarm(M_s, K_s, N_s, nk_s, 1, mb_s, 2, st, /*with_bf16=*/false, /*n_slots=*/1);
            ctx_s.matmul(m_s, dx_s, dy_s, 16, st, 0, false);
            CHECK(cudaStreamEndCapture(st, &gr_pw) == cudaSuccess &&
                      cudaGraphInstantiate(&gx_pw, gr_pw, nullptr, nullptr, 0) == cudaSuccess,
                  "Track3-1 warmed prewarm end/inst capture");
            cudaGraphDestroy(gr_pw);
            std::vector<float> got_pw_g((size_t) 16 * N_s), got_pw_e((size_t) 16 * N_s);
            CHECK(cudaGraphLaunch(gx_pw, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess &&
                      cudaMemcpy(got_pw_g.data(), dy_s, got_pw_g.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "Track3-1 warmed prewarm graph launch");
            ctx_s.matmul(m_s, dx_s, dy_s, 16, st, 0, false);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                      cudaMemcpy(got_pw_e.data(), dy_s, got_pw_e.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "Track3-1 warmed prewarm eager");
            CHECK(max_abs_diff_f32(got_pw_g, got_pw_e) == 0.0f,
                  "Track3-1 warmed prewarm graph replay must be bit-exact vs eager");
            cudaGraphExecDestroy(gx_pw);

            cudaFree(dx_s);
            cudaFree(dy_s);
        }

        // P1-C2: for_each_m_slice / matmul + swiglu_down parity across full M matrix
        // {1, 7, 16, 17, 25, 33, 45, 63, 64, 65, 225, 513, 3297}, including wide N=4608 (>kStripN)
        // d_y_pad strip staging (zero d_y_pad too small) + CUDA Graph capture/replay on unaligned M<=64.
        {
            constexpr int K_m = 256;
            constexpr int N_w = 4608;  // > kStripN=4096 -> exercises need_ypad_strip at M=3297 (3072+225 -> mg=240)
            constexpr int N_n = 256;
            const auto w_wide = make_weights((size_t) N_w * K_m, 32001u, 0.22f);
            const auto w_dn = make_weights((size_t) N_n * K_m, 32002u, 0.25f);
            const float ws_w = 0.00147f, ws_d = 0.00159f;
            std::vector<uint8_t> g_wide, g_dn;
            std::vector<float> dq_wide, dq_dn;
            pack_nvfp4(w_wide, N_w, K_m, ws_w, g_wide, tmp_f, tmp_s, dq_wide);
            pack_nvfp4(w_dn, N_n, K_m, ws_d, g_dn, tmp_f, tmp_s, dq_dn);

            Nvfp4LinearCtx ctx_m;
            Nvfp4Matrix mat_w{}, mat_d{};
            for (int pass = 0; pass < 2; ++pass) {
                ctx_m.begin_pass(pass, 0);
                mat_w = ctx_m.reserve_or_upload_ggml(pass, g_wide.data(), N_w, K_m, ws_w, 0.0f, false, st);
                mat_d = ctx_m.reserve_or_upload_ggml(pass, g_dn.data(), N_n, K_m, ws_d, 0.0f, false, st);
            }
            ctx_m.end_upload(st);

            const int nk_m[] = {N_w, K_m, N_n, K_m};
            std::vector<int> mb_m = {15};
            for (int m = 16; m <= 512; m += 16) mb_m.push_back(m);
            for (int m = 1024; m <= 4096; m += 512) mb_m.push_back(m);
            ctx_m.prewarm(4096, K_m, N_w, nk_m, 2, mb_m.data(), (int) mb_m.size(), st,
                          /*with_bf16=*/false, /*n_slots=*/1);

            const int test_ms[] = {1, 7, 16, 17, 25, 33, 45, 63, 64, 65, 225, 513, 3297};
            constexpr int kMaxTestM = 3297;
            const auto hx_all = make_weights((size_t) kMaxTestM * K_m, 32010u, 0.65f);
            const auto hgu_all = make_weights((size_t) kMaxTestM * (2 * K_m), 32011u, 0.70f);
            float *dx_m = nullptr, *dgu_m = nullptr, *dy_w = nullptr, *dy_d = nullptr;
            CHECK(cudaMalloc(&dx_m, hx_all.size() * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dgu_m, hgu_all.size() * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dy_w, (size_t) kMaxTestM * N_w * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&dy_d, (size_t) kMaxTestM * N_n * sizeof(float)) == cudaSuccess &&
                      cudaMemcpy(dx_m, hx_all.data(), hx_all.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                          cudaSuccess &&
                      cudaMemcpy(dgu_m, hgu_all.data(), hgu_all.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                          cudaSuccess,
                  "P1-C2 M-slice alloc/H2D");

            for (int M : test_ms) {
                ctx_m.matmul(mat_w, dx_m, dy_w, M, st, 0, false);
                ctx_m.swiglu_down(mat_d, dgu_m, dy_d, nullptr, M, K_m, st, 0);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "P1-C2 M-slice sync");

                std::vector<int> check_rows = {0, M - 1};
                if (M > 16) check_rows.push_back(16);
                if (M > 64) check_rows.push_back(64);
                if (M > 512) check_rows.push_back(512);
                if (M > 3072) {
                    check_rows.push_back(3071);
                    check_rows.push_back(3072);
                    check_rows.push_back(3295);
                }
                std::sort(check_rows.begin(), check_rows.end());
                check_rows.erase(std::unique(check_rows.begin(), check_rows.end()), check_rows.end());

                std::vector<float> got_w(N_w), got_d(N_n), sub_gw, sub_rw, sub_gd, sub_rd;
                for (int r : check_rows) {
                    CHECK(cudaMemcpy(got_w.data(), dy_w + (size_t) r * N_w, N_w * sizeof(float),
                                     cudaMemcpyDeviceToHost) == cudaSuccess &&
                              cudaMemcpy(got_d.data(), dy_d + (size_t) r * N_n, N_n * sizeof(float),
                                         cudaMemcpyDeviceToHost) == cudaSuccess,
                          "P1-C2 M-slice D2H");
                    const float* xr = hx_all.data() + (size_t) r * K_m;
                    for (int o = 0; o < N_w; o += 17) {
                        double acc = 0.0;
                        const float* wr = dq_wide.data() + (size_t) o * K_m;
                        for (int k = 0; k < K_m; ++k) acc += (double) xr[k] * (double) wr[k];
                        sub_gw.push_back(got_w[(size_t) o]);
                        sub_rw.push_back((float) acc);
                    }
                    std::vector<float> sw_row(K_m);
                    for (int k = 0; k < K_m; ++k) {
                        const float gv = hgu_all[(size_t) r * (2 * K_m) + k];
                        const float uv = hgu_all[(size_t) r * (2 * K_m) + K_m + k];
                        sw_row[(size_t) k] = (gv / (1.0f + std::exp(-gv))) * uv;
                    }
                    for (int o = 0; o < N_n; ++o) {
                        double acc = 0.0;
                        const float* wr = dq_dn.data() + (size_t) o * K_m;
                        for (int k = 0; k < K_m; ++k) acc += (double) sw_row[(size_t) k] * (double) wr[k];
                        sub_gd.push_back(got_d[(size_t) o]);
                        sub_rd.push_back((float) acc);
                    }
                }
                float mxw = 0.0f, mxd = 0.0f;
                double rrw = 0.0, rrd = 0.0;
                const double cw = cos_and_stats(sub_gw, sub_rw, mxw, rrw);
                const double cd = cos_and_stats(sub_gd, sub_rd, mxd, rrd);
                CHECK(cw > 0.990 && rrw < 0.14, "P1-C2 matmul M-slice parity diverged");
                CHECK(cd > 0.990 && rrd < 0.14, "P1-C2 swiglu_down M-slice parity diverged");
            }

            // Capture + bit-exact replay on unaligned M in {25, 45, 63} (single-pass mg in {32, 48, 64}).
            for (int M_g : {25, 45, 63}) {
                cudaGraph_t gr_u = nullptr;
                cudaGraphExec_t gx_u = nullptr;
                CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
                      "P1-C2 unaligned begin capture");
                ctx_m.matmul(mat_w, dx_m, dy_w, M_g, st, 0, false);
                ctx_m.swiglu_down(mat_d, dgu_m, dy_d, nullptr, M_g, K_m, st, 0);
                CHECK(cudaStreamEndCapture(st, &gr_u) == cudaSuccess &&
                          cudaGraphInstantiate(&gx_u, gr_u, nullptr, nullptr, 0) == cudaSuccess,
                      "P1-C2 unaligned end/inst capture");
                cudaGraphDestroy(gr_u);
                std::vector<float> gw_g((size_t) M_g * N_w), gw_e((size_t) M_g * N_w);
                std::vector<float> gd_g((size_t) M_g * N_n), gd_e((size_t) M_g * N_n);
                CHECK(cudaGraphLaunch(gx_u, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess &&
                          cudaMemcpy(gw_g.data(), dy_w, gw_g.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess &&
                          cudaMemcpy(gd_g.data(), dy_d, gd_g.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess,
                      "P1-C2 unaligned graph launch");
                ctx_m.matmul(mat_w, dx_m, dy_w, M_g, st, 0, false);
                ctx_m.swiglu_down(mat_d, dgu_m, dy_d, nullptr, M_g, K_m, st, 0);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                          cudaMemcpy(gw_e.data(), dy_w, gw_e.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess &&
                          cudaMemcpy(gd_e.data(), dy_d, gd_e.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess,
                      "P1-C2 unaligned eager");
                CHECK(max_abs_diff_f32(gw_g, gw_e) == 0.0f && max_abs_diff_f32(gd_g, gd_e) == 0.0f,
                      "P1-C2 unaligned M<=64 graph replay must be bit-exact");
                cudaGraphExecDestroy(gx_u);
            }
            // P1-C2 rollback check: under STRATA_CUDA_AUTOTUNE=0 (sm120_plan==false), base d_y_pad stays
            // strictly 16-row (0 extra VRAM vs origin/main) and M=25 splits 16+9 (0 mg=32 plan created).
            {
                ScopedCudaAutotuneOverride at_off(0);
                Nvfp4LinearCtx ctx_off;
                Nvfp4Matrix mat_w_off{};
                for (int pass = 0; pass < 2; ++pass) {
                    ctx_off.begin_pass(pass, 0);
                    mat_w_off = ctx_off.reserve_or_upload_ggml(pass, g_wide.data(), N_w, K_m, ws_w, 0.0f, false, st);
                }
                ctx_off.end_upload(st);
                CHECK(!ctx_off.sm120_plan_active(), "P1-C2 rollback: AUTOTUNE=0 must disable sm120_plan");
                const int nk_off[] = {N_w, K_m};
                const int mb_off[] = {16};
                ctx_off.prewarm(64, K_m, N_w, nk_off, 1, mb_off, 1, st, false, 1, false);
                const size_t expect_16_cap = ((static_cast<size_t>(16) * static_cast<size_t>(N_w) * sizeof(float) + 255u) &
                                              ~static_cast<size_t>(255));
                CHECK(ctx_off.y_pad_cap_for_test(0) == expect_16_cap,
                      "P1-C2 rollback: !sm120_plan y_pad_cap must stay strictly 16-row (0 extra VRAM)");
                const size_t plans_before = ctx_off.nv4_plan_count_for_test();
                ctx_off.matmul(mat_w_off, dx_m, dy_w, 25, st, 0, false);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "P1-C2 rollback M=25 sync");
                CHECK(ctx_off.nv4_plan_count_for_test() == plans_before,
                      "P1-C2 rollback: M=25 under !sm120_plan must split 16+9 without creating mg=32 plan");
                std::vector<float> got_r((size_t) 25 * N_w);
                CHECK(cudaMemcpy(got_r.data(), dy_w, got_r.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "P1-C2 rollback M=25 D2H");
                std::vector<float> sub_g, sub_r;
                for (int r : {0, 15, 16, 24}) {
                    const float* xr = hx_all.data() + (size_t) r * K_m;
                    for (int o = 0; o < N_w; o += 31) {
                        double acc = 0.0;
                        const float* wr = dq_wide.data() + (size_t) o * K_m;
                        for (int k = 0; k < K_m; ++k) acc += (double) xr[k] * (double) wr[k];
                        sub_g.push_back(got_r[(size_t) r * N_w + o]);
                        sub_r.push_back((float) acc);
                    }
                }
                float mxr = 0.0f;
                double rrr = 0.0;
                CHECK(cos_and_stats(sub_g, sub_r, mxr, rrr) > 0.990 && rrr < 0.14,
                      "P1-C2 rollback M=25 parity diverged");
            }

            // P1-2 fixpoint check: a second prewarm() with smaller max_n_pad128 inherits existing y_pad_cap
            // so full-width plans for unaligned M fitting in existing y_pad_cap are pre-cached (0 Graph miss).
            if (ctx_m.sm120_plan_active()) {
                Nvfp4LinearCtx ctx_fix;
                Nvfp4Matrix mat_w_fix{};
                for (int pass = 0; pass < 2; ++pass) {
                    ctx_fix.begin_pass(pass, 0);
                    mat_w_fix = ctx_fix.reserve_or_upload_ggml(pass, g_wide.data(), N_w, K_m, ws_w, 0.0f, false, st);
                }
                ctx_fix.end_upload(st);
                const int nk_fix[] = {N_w, K_m};
                const int mb_big[] = {512};
                // First prewarm allocates y_pad_cap >= 512 * 4096 * 4 = 8 MiB (which > 240 * 4608 * 4 = 4.42 MiB).
                ctx_fix.prewarm(512, K_m, N_w, nk_fix, 1, mb_big, 1, st, false, 1, false);
                // Second prewarm passes smaller max_m=64, max_n=256 (base_ypad would be 64 KiB < 4.42 MiB)
                // together with m_bucket=737 (512 + 225 -> mg=240). Inheriting y_pad_cap must prewarm full-width
                // (not strip!) so runtime matmul(M=737) adds 0 new plans.
                const int mb_tail[] = {737};
                ctx_fix.prewarm(64, K_m, 256, nk_fix, 1, mb_tail, 1, st, false, 1, false);
                const size_t plans_pre = ctx_fix.nv4_plan_count_for_test();
                ctx_fix.matmul(mat_w_fix, dx_m, dy_w, 737, st, 0, false);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "P1-2 fixpoint sync");
                CHECK(ctx_fix.nv4_plan_count_for_test() == plans_pre,
                      "P1-2 prewarm() failed to inherit y_pad_cap, causing runtime full-width plan cache miss");
            }

            cudaFree(dx_m);
            cudaFree(dgu_m);
            cudaFree(dy_w);
            cudaFree(dy_d);
            std::printf(
                "  [P1-C2 for_each_m_slice M={1..3297} N=4608 strip-ypad + M={25,45,63} Graph + AUTOTUNE=0 rollback + prewarm y_pad inherit] PASS\n");
        }

        // P1-C4: BF16 cuBLASLt Split-K + allow_bench=true/false parity & Graph safety on skinny DFlash2 shapes
        // (K=4096, N=256/512, M in {15, 16, 64}).
        {
            auto f32_to_bf16 = [](float f) -> uint16_t {
                uint32_t u = 0;
                std::memcpy(&u, &f, 4);
                if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 64u);
                return static_cast<uint16_t>((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
            };
            auto bf16_to_f32 = [](uint16_t b) -> float {
                uint32_t u = static_cast<uint32_t>(b) << 16;
                float f = 0.0f;
                std::memcpy(&f, &u, 4);
                return f;
            };

            constexpr int K_bf = 4096;
            constexpr int N_max = 512;
            constexpr int M_max = 64;
            Nvfp4LinearCtx ctx_bf;
            ctx_bf.begin_pass(0, 0);
            ctx_bf.begin_pass(1, 0);
            ctx_bf.end_upload(st);
            const int nk_dummy[] = {256, 256};
            const int mb_dummy[] = {16};
            ctx_bf.prewarm(M_max, K_bf, N_max, nk_dummy, 1, mb_dummy, 1, st,
                           /*with_bf16=*/true, /*n_slots=*/2, /*allow_bench=*/true);

            const auto w_f32 = make_weights((size_t) N_max * K_bf, 32101u, 0.08f);
            const auto x_f32 = make_weights((size_t) M_max * K_bf, 32102u, 0.25f);
            std::vector<uint16_t> w_bf16(w_f32.size());
            std::vector<float> w_ref(w_f32.size());
            for (size_t i = 0; i < w_f32.size(); ++i) {
                w_bf16[i] = f32_to_bf16(w_f32[i]);
                w_ref[i] = bf16_to_f32(w_bf16[i]);
            }
            uint16_t* d_wbf = nullptr;
            float *d_xbf = nullptr, *d_ybf = nullptr;
            CHECK(cudaMalloc(&d_wbf, w_bf16.size() * sizeof(uint16_t)) == cudaSuccess &&
                      cudaMalloc(&d_xbf, x_f32.size() * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&d_ybf, (size_t) M_max * N_max * sizeof(float)) == cudaSuccess &&
                      cudaMemcpy(d_wbf, w_bf16.data(), w_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                          cudaSuccess &&
                      cudaMemcpy(d_xbf, x_f32.data(), x_f32.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                          cudaSuccess,
                  "P1-C4 bf16 alloc/H2D");

            struct BfShape { int M; int N; };
            const BfShape shapes[] = {{15, 256}, {16, 512}, {64, 256}, {64, 512}};
            float worst_bf = 0.0f;
            int tried_15_256 = 0;
            size_t ws_15_256 = 0;
            for (const auto& sh : shapes) {
                ctx_bf.ensure_bf16_plan(sh.M, sh.N, K_bf, st, /*allow_bench=*/true);
                if (sh.M == 15 && sh.N == 256) {
                    tried_15_256 = ctx_bf.bf16_last_bench_tried_for_test();
                    ws_15_256 = ctx_bf.bf16_plan_ws_bytes_for_test(sh.M, sh.N, K_bf);
                    if (ctx_bf.sm120_plan_active()) {
                        CHECK(tried_15_256 > 1,
                              "P1-C4 sm120_plan ensure_bf16_plan(15,256,4096, allow_bench=true) must benchmark Split-K pool");
                    }
                }
                const auto ref_y = cpu_gemm(x_f32, w_ref, sh.M, sh.N, K_bf);
                for (int sl = 0; sl < 2; ++sl) {
                    CHECK(ctx_bf.bf16_matmul_f32(d_wbf, d_xbf, d_ybf, sh.M, sh.N, K_bf, st, sl),
                          "P1-C4 bf16_matmul_f32 failed");
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "P1-C4 bf16 sync");
                    std::vector<float> got_y((size_t) sh.M * sh.N);
                    CHECK(cudaMemcpy(got_y.data(), d_ybf, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess,
                          "P1-C4 bf16 D2H");
                    const float diff = max_abs_diff_f32(got_y, ref_y);
                    worst_bf = std::max(worst_bf, diff);
                    CHECK(diff < 1e-2f, "P1-C4 bf16_matmul_f32 Split-K parity exceeded 1e-2");
                }
            }
            // P2 guard: ensure_bf16_plan(allow_bench=true) before with_bf16=true (d_x_bf16==nullptr) must skip
            // Bf16BenchScope cleanly (0 benchmark tries, no crash).
            {
                Nvfp4LinearCtx ctx_nobf;
                ctx_nobf.begin_pass(0, 0);
                ctx_nobf.begin_pass(1, 0);
                ctx_nobf.end_upload(st);
                ctx_nobf.ensure_bf16_plan(15, 256, K_bf, st, /*allow_bench=*/true);
                CHECK(ctx_nobf.bf16_last_bench_tried_for_test() == 0,
                      "P1-C4 ensure_bf16_plan must skip Bf16BenchScope when d_x_bf16 == nullptr");
            }
            // CUDA Graph capture + replay for Split-K BF16 matmul
            {
                cudaGraph_t gr_b = nullptr;
                cudaGraphExec_t gx_b = nullptr;
                CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
                      "P1-C4 bf16 begin capture");
                CHECK(ctx_bf.bf16_matmul_f32(d_wbf, d_xbf, d_ybf, 15, 256, K_bf, st, 0),
                      "P1-C4 bf16 capture launch");
                CHECK(cudaStreamEndCapture(st, &gr_b) == cudaSuccess &&
                          cudaGraphInstantiate(&gx_b, gr_b, nullptr, nullptr, 0) == cudaSuccess,
                      "P1-C4 bf16 end/inst capture");
                cudaGraphDestroy(gr_b);
                std::vector<float> g_y(15 * 256), e_y(15 * 256);
                CHECK(cudaGraphLaunch(gx_b, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess &&
                          cudaMemcpy(g_y.data(), d_ybf, g_y.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess,
                      "P1-C4 bf16 graph launch");
                CHECK(ctx_bf.bf16_matmul_f32(d_wbf, d_xbf, d_ybf, 15, 256, K_bf, st, 0) &&
                          cudaStreamSynchronize(st) == cudaSuccess &&
                          cudaMemcpy(e_y.data(), d_ybf, e_y.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess,
                      "P1-C4 bf16 eager");
                CHECK(max_abs_diff_f32(g_y, e_y) == 0.0f, "P1-C4 bf16 Split-K graph replay must be bit-exact");
                cudaGraphExecDestroy(gx_b);
            }
            // Hot-path allow_bench=false must build valid heuristic plans without BenchScope sync.
            {
                Nvfp4LinearCtx ctx_nb;
                ctx_nb.begin_pass(0, 0);
                ctx_nb.begin_pass(1, 0);
                ctx_nb.end_upload(st);
                ctx_nb.prewarm(M_max, K_bf, N_max, nk_dummy, 1, mb_dummy, 1, st,
                               /*with_bf16=*/true, /*n_slots=*/1, /*allow_bench=*/false);
                ctx_nb.ensure_bf16_plan(32, 256, K_bf, st, /*allow_bench=*/false);
                CHECK(ctx_nb.bf16_matmul_f32(d_wbf, d_xbf, d_ybf, 32, 256, K_bf, st, 0) &&
                          cudaStreamSynchronize(st) == cudaSuccess,
                      "P1-C4 allow_bench=false bf16_matmul_f32 failed");
                std::vector<float> got_nb(32 * 256);
                CHECK(cudaMemcpy(got_nb.data(), d_ybf, got_nb.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess,
                      "P1-C4 allow_bench=false D2H");
                const auto ref_nb = cpu_gemm(x_f32, w_ref, 32, 256, K_bf);
                CHECK(max_abs_diff_f32(got_nb, ref_nb) < 1e-2f, "P1-C4 allow_bench=false parity exceeded 1e-2");
            }
            cudaFree(d_wbf);
            cudaFree(d_xbf);
            cudaFree(d_ybf);
            std::printf("  [P1-C4 bf16_matmul_f32 Split-K (15x256x4096 tried=%d ws=%zu B) + Graph + allow_bench=false] max_abs=%.3e PASS\n",
                        tried_15_256, ws_15_256, worst_bf);
        }

        cudaFree(d_x);
        cudaFree(d_y);
        cudaStreamDestroy(st);
        std::printf("  [Track3-1 Nvfp4LinearCtx M=1..1024 + strip4096(8K+20K) + prewarm-hit-nosync + swiglu_down + split + M=528/533 slot0/1 + odd K=192 M=5/7 Graph bit-exact] PASS\n");
    } else {
        std::printf("  [Track3-1 Nvfp4LinearCtx] skipped (non-SM120 device)\n");
    }

    // Helper: write a synthetic ModelOpt NVFP4 DFlash-2 checkpoint directory.
    struct MoStTensor {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    auto write_safetensors_mixed = [](const std::string& path, const std::vector<MoStTensor>& ts) {
        std::ostringstream hdr;
        hdr << "{";
        uint64_t off = 0;
        for (size_t i = 0; i < ts.size(); ++i) {
            const auto& t = ts[i];
            if (i) hdr << ",";
            hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
            for (size_t j = 0; j < t.shape.size(); ++j) hdr << (j ? "," : "") << t.shape[j];
            hdr << "],\"data_offsets\":[" << off << "," << (off + t.bytes.size()) << "]}";
            off += t.bytes.size();
        }
        hdr << "}";
        std::string h = hdr.str();
        while (h.size() % 8 != 0) h.push_back(' ');
        const uint64_t hlen = (uint64_t) h.size();
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        CHECK((bool) out, "Track3 cannot open mixed safetensors");
        out.write(reinterpret_cast<const char*>(&hlen), 8);
        out.write(h.data(), (std::streamsize) h.size());
        for (const auto& t : ts) {
            if (!t.bytes.empty())
                out.write(reinterpret_cast<const char*>(t.bytes.data()), (std::streamsize) t.bytes.size());
        }
        out.flush();
        CHECK((bool) out, "Track3 failed writing mixed safetensors");
    };

    auto build_synthetic_nvfp4_df2_dir = [&](const std::string& dir, int n_embd, int n_vocab, int block_size,
                                             const std::vector<int>& taps, uint32_t seed,
                                             uint8_t bad_sf_byte = 0u) {
        ensure_dir(dir);
        const int L = 2;
        const int NH = 4;
        const int NKV = 2;
        const int HD = 128;
        const int I = 512;
        const int ks = 2;
        const int grp = 32;
        const int rank = 256;
        const int topk = 16;
        const int HQ = NH * HD;
        const int KV = NKV * HD;
        const int TAP_N = (int) taps.size() * n_embd;
        const int DYN_R = 2 * ks * (n_embd / grp);

        std::vector<MoStTensor> ts;
        uint32_t s = seed;
        auto add_bf16 = [&](const std::string& name, std::vector<int64_t> shape, float sc, float bias = 0.0f) {
            int64_t nel = 1;
            for (int64_t d : shape) nel *= d;
            const auto vals = make_weights((size_t) nel, s++, sc, bias);
            std::vector<uint8_t> raw((size_t) nel * 2u);
            for (int64_t i = 0; i < nel; ++i) {
                const uint16_t b = bf16_of(vals[(size_t) i]);
                std::memcpy(raw.data() + (size_t) i * 2u, &b, 2);
            }
            ts.push_back({name, "BF16", std::move(shape), std::move(raw)});
        };
        auto add_nv4 = [&](const std::string& prefix, int n_out, int n_in, float w_scale, bool poison_sf = false) {
            const auto vals = make_weights((size_t) n_out * n_in, s++, 0.04f);
            std::vector<uint8_t> g_tmp, mo_fp4, mo_sf;
            std::vector<float> dq_tmp;
            pack_nvfp4(vals, n_out, n_in, w_scale, g_tmp, mo_fp4, mo_sf, dq_tmp);
            if (poison_sf && !mo_sf.empty()) mo_sf[0] = bad_sf_byte;
            ts.push_back({prefix + ".weight", "U8", {n_out, n_in / 2}, std::move(mo_fp4)});
            ts.push_back({prefix + ".weight_scale", "F8_E4M3", {n_out, n_in / 16}, std::move(mo_sf)});
            std::vector<uint8_t> ws_b(4);
            std::memcpy(ws_b.data(), &w_scale, 4);
            ts.push_back({prefix + ".weight_scale_2", "F32", {}, std::move(ws_b)});
        };

        add_nv4("fc", n_embd, TAP_N, 0.0014f, bad_sf_byte != 0u);
        add_bf16("hidden_norm.weight", {n_embd}, 0.1f, 1.0f);
        add_bf16("norm.weight", {n_embd}, 0.1f, 1.0f);
        add_bf16("candidate_selector.hidden_projection.weight", {rank, n_embd}, 0.04f);
        add_bf16("candidate_selector.predecessor_codebook", {n_vocab, rank}, 0.1f);
        add_bf16("candidate_selector.successor_codebook", {n_vocab, rank}, 0.1f);

        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            add_bf16(p + "input_layernorm.weight", {n_embd}, 0.1f, 1.0f);
            add_bf16(p + "post_attention_layernorm.weight", {n_embd}, 0.1f, 1.0f);
            add_bf16(p + "self_attn.q_norm.weight", {HD}, 0.1f, 1.0f);
            add_bf16(p + "self_attn.k_norm.weight", {HD}, 0.1f, 1.0f);
            add_bf16(p + "attention_conv.base_kernel", {4, n_embd}, 0.15f);
            add_bf16(p + "mlp_conv.base_kernel", {4, n_embd}, 0.15f);
            add_bf16(p + "attention_conv.kernel_projection.weight", {DYN_R, n_embd}, 0.03f);
            add_bf16(p + "mlp_conv.kernel_projection.weight", {DYN_R, n_embd}, 0.03f);
            // Shared weight_scale_2 across (q, k, v) and (gate, up) matching real Muse assistant.
            const float ws_qkv = 0.00125f + 0.0001f * (float) l;
            const float ws_gu = 0.00155f + 0.0001f * (float) l;
            add_nv4(p + "self_attn.q_proj", HQ, n_embd, ws_qkv);
            add_nv4(p + "self_attn.k_proj", KV, n_embd, ws_qkv);
            add_nv4(p + "self_attn.v_proj", KV, n_embd, ws_qkv);
            add_nv4(p + "self_attn.o_proj", n_embd, HQ, 0.00135f);
            add_nv4(p + "mlp.gate_proj", I, n_embd, ws_gu);
            add_nv4(p + "mlp.up_proj", I, n_embd, ws_gu);
            add_nv4(p + "mlp.down_proj", n_embd, I, 0.00145f);
        }
        write_safetensors_mixed(join_path(dir, "model.safetensors"), ts);

        std::ostringstream cfg;
        cfg << "{\n"
            << "  \"architectures\": [\"DFlash2DraftModel\"],\n"
            << "  \"model_type\": \"qwen3\",\n"
            << "  \"hidden_size\": " << n_embd << ",\n"
            << "  \"num_hidden_layers\": " << L << ",\n"
            << "  \"num_attention_heads\": " << NH << ",\n"
            << "  \"num_key_value_heads\": " << NKV << ",\n"
            << "  \"head_dim\": " << HD << ",\n"
            << "  \"intermediate_size\": " << I << ",\n"
            << "  \"vocab_size\": " << n_vocab << ",\n"
            << "  \"block_size\": " << block_size << ",\n"
            << "  \"use_sliding_window\": true,\n"
            << "  \"sliding_window\": 128,\n"
            << "  \"is_causal\": false,\n"
            << "  \"rope_theta\": 500000,\n"
            << "  \"rms_norm_eps\": 1e-5,\n"
            << "  \"dflash_config\": {\n"
            << "    \"block_size\": " << block_size << ",\n"
            << "    \"mask_token_id\": 0,\n"
            << "    \"conv_kernel_size\": " << ks << ",\n"
            << "    \"conv_group_size\": " << grp << ",\n"
            << "    \"selector_rank\": " << rank << ",\n"
            << "    \"selector_top_k\": " << topk << ",\n"
            << "    \"target_layer_ids\": [";
        for (size_t i = 0; i < taps.size(); ++i) cfg << (i ? ", " : "") << taps[i];
        cfg << "]\n"
            << "  }\n"
            << "}\n";
        std::ofstream cf(join_path(dir, "config.json"), std::ios::binary | std::ios::trunc);
        cf << cfg.str();
        cf.flush();
        CHECK((bool) cf, "Track3 failed writing nvfp4 df2 config.json");
    };

    // ---- Track3-3: Synthetic ModelOpt NVFP4 DFlash-2 + bind_nvfp4_head + C=16(nd=15) & C=32(nd=7) Graph replay ----
    const std::string df2_nv4_dir = join_path(tmp, "wave2_track3_df2_nvfp4");
    if (muse_nvfp4_dense::device_supported(0)) {
        constexpr int H = 512;
        constexpr int V = 256;
        constexpr int B = 16;
        const std::vector<int> taps = {0, 1};
        const int tap_n = (int) taps.size() * H;
        build_synthetic_nvfp4_df2_dir(df2_nv4_dir, H, V, B, taps, 33001u);

        // Fail-closed check: sign bit (0x80) and NaN (0x7F) in UE4M3 weight_scale must reject cleanly.
        for (uint8_t bad_b : {uint8_t(0x80u), uint8_t(0x7Fu)}) {
            const std::string bad_dir = join_path(tmp, "wave2_track3_bad_sf_" + std::to_string((int) bad_b));
            build_synthetic_nvfp4_df2_dir(bad_dir, H, V, B, taps, 33009u, bad_b);
            DFlash2Drafter bad_df;
            DFlash2Drafter::LoadOptions bopt;
            bopt.target_n_layer = 2;
            bopt.target_n_embd = H;
            bopt.target_n_vocab = V;
            std::string berr;
            CHECK(!bad_df.load(bad_dir, 0, berr, bopt),
                  "Track3-3 malformed NVFP4 weight_scale (sign/NaN) must fail closed");
        }

        // Build persistent NVFP4 token_embd (ggml) and lm_head (Nvfp4LinearCtx).
        const float tok_sc = 0.00107f;
        const float head_sc = 0.00131f;
        const auto h_emb = make_weights((size_t) V * H, 33101u, 0.30f);
        const auto h_hd = make_weights((size_t) V * H, 33102u, 0.25f);
        std::vector<uint8_t> g_emb, g_hd, tf, ts;
        std::vector<float> dq_emb, dq_hd;
        pack_nvfp4(h_emb, V, H, tok_sc, g_emb, tf, ts, dq_emb);
        pack_nvfp4(h_hd, V, H, head_sc, g_hd, tf, ts, dq_hd);

        void* d_emb = nullptr;
        CHECK(cudaMalloc(&d_emb, g_emb.size()) == cudaSuccess && h2d_sync(d_emb, g_emb.data(), g_emb.size()),
              "Track3-3 alloc/cp NVFP4 tok_embd");
        const size_t emb_row_b = (size_t) (H / 64) * 36u;

        cudaStream_t st = nullptr;
        CHECK(cudaStreamCreate(&st) == cudaSuccess, "Track3-3 stream");
        muse_nvfp4_dense::Nvfp4LinearCtx head_ctx;
        muse_nvfp4_dense::Nvfp4Matrix head_mat;
        for (int pass = 0; pass < 2; ++pass) {
            head_ctx.begin_pass(pass, 0);
            head_mat = head_ctx.reserve_or_upload_ggml(pass, g_hd.data(), V, H, head_sc, 0.0f, false, st);
        }
        head_ctx.end_upload(st);

        DFlash2Drafter df;
        DFlash2Drafter::LoadOptions lopt;
        lopt.quant = DFlash2Drafter::WeightQuant::kAuto;
        lopt.head_screen = true;  // Must be bypassed by bind_nvfp4_head!
        lopt.target_n_layer = 2;
        lopt.target_n_embd = H;
        lopt.target_n_vocab = V;
        std::string err;
        CHECK(df.load(df2_nv4_dir, 0, err, lopt), ("Track3-3 load failed: " + err).c_str());
        CHECK(df.weight_quant() == DFlash2Drafter::WeightQuant::kNVFP4, "Track3-3 expected WeightQuant::kNVFP4");
        CHECK(std::strcmp(df.weight_quant_name(), "NVFP4") == 0, "Track3-3 expected weight_quant_name == NVFP4");
        CHECK(df.bind_embed_fn(
                  [d_emb, emb_row_b, tok_sc](const int32_t* tok_dev, int n, float* out_dev, void* stream) {
                      cuda_embed_gather(d_emb, 40u, emb_row_b, (uint64_t) V, tok_dev, out_dev, H, 1, n, tok_sc, stream);
                  },
                  err),
              ("Track3-3 bind_embed_fn failed: " + err).c_str());
        CHECK(df.uses_device_embed(), "Track3-3 uses_device_embed() must be true for kCallback");
        CHECK(df.bind_nvfp4_head(head_mat, err), ("Track3-3 bind_nvfp4_head failed: " + err).c_str());
        CHECK(!df.head_screen(), "Track3-3 bind_nvfp4_head must bypass 2-bit DraftHeadScreen");
        // Verify warm_commit() prewarms NVFP4 before prepare() is ever called.
        CHECK(df.warm_commit(err), ("Track3-3 warm_commit before prepare failed: " + err).c_str());
        CHECK(df.prepare(df.landing(), err), ("Track3-3 prepare failed: " + err).c_str());

        // Solo capture + deterministic replay check.
        const auto h_pfx = make_weights((size_t) 20 * tap_n, 33201u, 0.2f);
        const auto h_new = make_weights((size_t) 4 * tap_n, 33202u, 0.2f);
        float* d_ctx = nullptr;
        CHECK(cudaMalloc(&d_ctx, h_pfx.size() * sizeof(float)) == cudaSuccess &&
                  h2d_sync(d_ctx, h_pfx.data(), h_pfx.size() * sizeof(float)),
              "Track3-3 cp solo pfx");
        CHECK(df.context(d_ctx, 20, 0, err), ("Track3-3 solo context failed: " + err).c_str());
        CHECK(h2d_sync(df.landing(), h_new.data(), h_new.size() * sizeof(float)), "Track3-3 cp landing");
        int32_t s_tok1[15] = {}, s_tok2[15] = {};
        float s_pr1[15] = {}, s_pr2[15] = {};
        CHECK(df.draft(df.landing(), 4, 20, 17, s_tok1, s_pr1, err), ("Track3-3 solo draft1 failed: " + err).c_str());
        // Re-run identically from clean ring -> exact bit-for-bit match!
        df.reset();
        CHECK(df.context(d_ctx, 20, 0, err), "Track3-3 solo context2");
        CHECK(h2d_sync(df.landing(), h_new.data(), h_new.size() * sizeof(float)), "Track3-3 cp landing2");
        CHECK(df.draft(df.landing(), 4, 20, 17, s_tok2, s_pr2, err), ("Track3-3 solo draft2 failed: " + err).c_str());
        for (int j = 0; j < 15; ++j) {
            CHECK(s_tok1[j] >= 0 && s_tok1[j] < V && std::isfinite(s_pr1[j]) && s_pr1[j] >= 0.0f && s_pr1[j] <= 1.0001f,
                  "Track3-3 solo invalid token/prob");
            CHECK(s_tok1[j] == s_tok2[j] && s_pr1[j] == s_pr2[j], "Track3-3 solo replay must be deterministic");
        }
        // Near-max_context set_max_drafts(14) & (8) without re-calling prepare(): proves prewarm_nv4_for_solo()
        // pre-caches all m in 8..block_size-1 BF16 selector plans so CUDA Graph re-capture never hits heuristic miss.
        for (int nd_sub : {14, 8}) {
            df.set_max_drafts(nd_sub);
            df.reset();
            CHECK(df.context(d_ctx, 20, 0, err), "Track3-3 set_max_drafts context");
            CHECK(h2d_sync(df.landing(), h_new.data(), h_new.size() * sizeof(float)), "Track3-3 set_max_drafts landing");
            int32_t sub_tok1[15] = {}, sub_tok2[15] = {};
            float sub_pr1[15] = {}, sub_pr2[15] = {};
            CHECK(df.draft(df.landing(), 4, 20, 17, sub_tok1, sub_pr1, err),
                  ("Track3-3 set_max_drafts(" + std::to_string(nd_sub) + ") draft1 failed: " + err).c_str());
            df.reset();
            CHECK(df.context(d_ctx, 20, 0, err), "Track3-3 set_max_drafts context2");
            CHECK(h2d_sync(df.landing(), h_new.data(), h_new.size() * sizeof(float)), "Track3-3 set_max_drafts landing2");
            CHECK(df.draft(df.landing(), 4, 20, 17, sub_tok2, sub_pr2, err),
                  ("Track3-3 set_max_drafts(" + std::to_string(nd_sub) + ") draft2 failed: " + err).c_str());
            for (int j = 0; j < nd_sub; ++j) {
                CHECK(sub_tok1[j] >= 0 && sub_tok1[j] < V && std::isfinite(sub_pr1[j]) &&
                          sub_pr1[j] >= 0.0f && sub_pr1[j] <= 1.0001f,
                      "Track3-3 set_max_drafts invalid token/prob");
                CHECK(sub_tok1[j] == sub_tok2[j] && sub_pr1[j] == sub_pr2[j],
                      "Track3-3 set_max_drafts graph replay must be deterministic");
            }
        }
        df.set_max_drafts(15);
        cudaFree(d_ctx);

        // Batched NVFP4 DF2 at C=16 (B_eff=16, nd=15) and C=32 (B_eff=16, nd=7): capture + replay + solo parity!
        struct Nv4BatchCase {
            int C;
            int nd;
            const char* label;
        };
        const Nv4BatchCase cases[] = {
            {16, 15, "C16_B16_nd15"},
            {32, 7, "C32_B16_nd7"},
        };
        for (const auto& bc : cases) {
            std::vector<int> pfx_lens(bc.C), n1_lens(bc.C), n2_lens(bc.C);
            std::vector<int> n1_off(bc.C), n2_off(bc.C);
            std::vector<int32_t> anc1(bc.C), anc2(bc.C);
            int tot_n1 = 0, tot_n2 = 0;
            for (int s = 0; s < bc.C; ++s) {
                pfx_lens[s] = 10 + (s % 5);
                n1_lens[s] = 1 + (s % 4);
                n2_lens[s] = 1 + ((s + 2) % 4);
                n1_off[s] = tot_n1;
                tot_n1 += n1_lens[s];
                n2_off[s] = tot_n2;
                tot_n2 += n2_lens[s];
                anc1[s] = (int32_t) ((s * 13 + 7) % (V - 1) + 1);
                anc2[s] = (int32_t) ((s * 17 + 11) % (V - 1) + 1);
            }
            const auto h_n1 = make_weights((size_t) tot_n1 * tap_n, 33300u + (uint32_t) bc.C, 0.2f);
            const auto h_n2 = make_weights((size_t) tot_n2 * tap_n, 33400u + (uint32_t) bc.C, 0.2f);
            std::vector<std::vector<float>> h_pfxs(bc.C);
            for (int s = 0; s < bc.C; ++s) {
                h_pfxs[s] = make_weights((size_t) pfx_lens[s] * tap_n, 33500u + (uint32_t) (bc.C * 64 + s), 0.2f);
            }

            // Build per-slot solo references for both rounds.
            std::vector<int32_t> ref1_tok((size_t) bc.C * 15), ref2_tok((size_t) bc.C * 15);
            std::vector<float> ref1_pr((size_t) bc.C * 15), ref2_pr((size_t) bc.C * 15);
            float* d_tmp = nullptr;
            CHECK(cudaMalloc(&d_tmp, (size_t) 32 * tap_n * sizeof(float)) == cudaSuccess, "Track3-3 d_tmp");
            for (int s = 0; s < bc.C; ++s) {
                df.reset();
                CHECK(h2d_sync(d_tmp, h_pfxs[s].data(), h_pfxs[s].size() * sizeof(float)), "Track3-3 ref pfx H2D");
                CHECK(df.context(d_tmp, pfx_lens[s], 0, err), "Track3-3 ref ctx");
                CHECK(h2d_sync(df.landing(), h_n1.data() + (size_t) n1_off[s] * tap_n,
                               (size_t) n1_lens[s] * tap_n * sizeof(float)),
                      "Track3-3 ref n1 H2D");
                CHECK(df.draft(df.landing(), n1_lens[s], pfx_lens[s], anc1[s],
                               ref1_tok.data() + (size_t) s * 15, ref1_pr.data() + (size_t) s * 15, err),
                      "Track3-3 ref draft1");
                CHECK(h2d_sync(df.landing(), h_n2.data() + (size_t) n2_off[s] * tap_n,
                               (size_t) n2_lens[s] * tap_n * sizeof(float)),
                      "Track3-3 ref n2 H2D");
                CHECK(df.draft(df.landing(), n2_lens[s], pfx_lens[s] + n1_lens[s], anc2[s],
                               ref2_tok.data() + (size_t) s * 15, ref2_pr.data() + (size_t) s * 15, err),
                      "Track3-3 ref draft2");
            }

            // Seed per-slot KV rings for batched execution.
            for (int s = 0; s < bc.C; ++s) {
                df.reset_slot(s);
                CHECK(h2d_sync(d_tmp, h_pfxs[s].data(), h_pfxs[s].size() * sizeof(float)), "Track3-3 slot pfx H2D");
                CHECK(df.context_slot(s, d_tmp, pfx_lens[s], 0, err), "Track3-3 context_slot");
            }
            cudaFree(d_tmp);

            float* d_bl = df.batch_landing(err);
            CHECK(d_bl != nullptr, "Track3-3 batch_landing null");
            std::vector<DFlash2Drafter::BatchSlotReq> reqs((size_t) bc.C);
            for (int s = 0; s < bc.C; ++s) {
                reqs[s] = {s, n1_off[s], n1_lens[s], pfx_lens[s], anc1[s]};
            }
            CHECK(h2d_sync(d_bl, h_n1.data(), h_n1.size() * sizeof(float)), "Track3-3 bl n1");
            std::vector<int32_t> got_tok((size_t) bc.C * 15, -1);
            std::vector<float> got_pr((size_t) bc.C * 15, 0.0f);
            CHECK(df.draft_batch(d_bl, reqs.data(), bc.C, got_tok.data(), got_pr.data(), 15, err, bc.nd),
                  ("Track3-3 round1 draft_batch failed: " + err).c_str());
            const size_t g_after1 = df.debug_batch_slot_graph_count();
            CHECK(g_after1 >= 1, "Track3-3 round1 must capture batch CUDA Graph");

            int tok_match1 = 0;
            double sum_pr1 = 0.0;
            for (int s = 0; s < bc.C; ++s) {
                for (int j = 0; j < bc.nd; ++j) {
                    const int32_t gt = got_tok[(size_t) s * 15 + j];
                    const float gp = got_pr[(size_t) s * 15 + j];
                    CHECK(gt >= 0 && gt < V && std::isfinite(gp) && gp >= 0.0f && gp <= 1.0001f,
                          "Track3-3 round1 invalid output");
                    if (gt == ref1_tok[(size_t) s * 15 + j]) ++tok_match1;
                    sum_pr1 += std::fabs((double) gp - (double) ref1_pr[(size_t) s * 15 + j]);
                }
            }
            const double mean_pr1 = sum_pr1 / (double) (bc.C * bc.nd);
            // Dynamic per-batch NVFP4 amax shares g_x across all C*16 rows vs solo's 16 rows:
            // verify strong >50% exact argmax token agreement (chance = 0.4%) and low mean prob delta.
            CHECK(tok_match1 * 2 >= bc.C * bc.nd && mean_pr1 < 0.10,
                  "Track3-3 round1 batched NVFP4 diverged from solo reference");

            // Round 2: CUDA Graph replay (must NOT recapture) + compare against fresh eager round-2!
            for (int s = 0; s < bc.C; ++s) {
                reqs[s] = {s, n2_off[s], n2_lens[s], pfx_lens[s] + n1_lens[s], anc2[s]};
            }
            CHECK(h2d_sync(d_bl, h_n2.data(), h_n2.size() * sizeof(float)), "Track3-3 bl n2");
            std::vector<int32_t> got_tok2((size_t) bc.C * 15, -1);
            std::vector<float> got_pr2((size_t) bc.C * 15, 0.0f);
            CHECK(df.draft_batch(d_bl, reqs.data(), bc.C, got_tok2.data(), got_pr2.data(), 15, err, bc.nd),
                  ("Track3-3 round2 draft_batch failed: " + err).c_str());
            CHECK(df.debug_batch_slot_graph_count() == g_after1, "Track3-3 round2 must replay cached batch CUDA Graph");

            int tok_match2 = 0;
            double sum_pr2 = 0.0;
            for (int s = 0; s < bc.C; ++s) {
                for (int j = 0; j < bc.nd; ++j) {
                    const int32_t gt = got_tok2[(size_t) s * 15 + j];
                    const float gp = got_pr2[(size_t) s * 15 + j];
                    CHECK(gt >= 0 && gt < V && std::isfinite(gp) && gp >= 0.0f && gp <= 1.0001f,
                          "Track3-3 round2 invalid output");
                    if (gt == ref2_tok[(size_t) s * 15 + j]) ++tok_match2;
                    sum_pr2 += std::fabs((double) gp - (double) ref2_pr[(size_t) s * 15 + j]);
                }
            }
            const double mean_pr2 = sum_pr2 / (double) (bc.C * bc.nd);
            if (!(tok_match2 * 2 >= bc.C * bc.nd && mean_pr2 < 0.10)) {
                std::fprintf(stderr, "Track3-3 diag %s r1=(%d/%d, mean=%.4f) r2=(%d/%d, mean=%.4f) s0: [%d/%.4f vs %d/%.4f] [%d/%.4f vs %d/%.4f]\n",
                             bc.label, tok_match1, bc.C * bc.nd, mean_pr1, tok_match2, bc.C * bc.nd, mean_pr2,
                             got_tok2[0], got_pr2[0], ref2_tok[0], ref2_pr[0],
                             got_tok2[1], got_pr2[1], ref2_tok[1], ref2_pr[1]);
            }
            CHECK(tok_match2 * 2 >= bc.C * bc.nd && mean_pr2 < 0.10,
                  "Track3-3 round2 graph replay diverged from solo reference");

            // Re-seed slots and replay round 1 + round 2 with the exact same cached graph -> MUST be 0-ULP bit-exact!
            CHECK(cudaMalloc(&d_tmp, (size_t) 32 * tap_n * sizeof(float)) == cudaSuccess, "Track3-3 d_tmp2");
            for (int s = 0; s < bc.C; ++s) {
                df.reset_slot(s);
                CHECK(h2d_sync(d_tmp, h_pfxs[s].data(), h_pfxs[s].size() * sizeof(float)), "Track3-3 slot2 pfx H2D");
                CHECK(df.context_slot(s, d_tmp, pfx_lens[s], 0, err), "Track3-3 context_slot2");
            }
            cudaFree(d_tmp);
            for (int s = 0; s < bc.C; ++s) reqs[s] = {s, n1_off[s], n1_lens[s], pfx_lens[s], anc1[s]};
            CHECK(h2d_sync(d_bl, h_n1.data(), h_n1.size() * sizeof(float)), "Track3-3 bl n1 rep");
            std::vector<int32_t> rep_tok1((size_t) bc.C * 15, -1), rep_tok2((size_t) bc.C * 15, -1);
            std::vector<float> rep_pr1((size_t) bc.C * 15, 0.0f), rep_pr2((size_t) bc.C * 15, 0.0f);
            CHECK(df.draft_batch(d_bl, reqs.data(), bc.C, rep_tok1.data(), rep_pr1.data(), 15, err, bc.nd),
                  "Track3-3 replay1");
            for (int s = 0; s < bc.C; ++s) reqs[s] = {s, n2_off[s], n2_lens[s], pfx_lens[s] + n1_lens[s], anc2[s]};
            CHECK(h2d_sync(d_bl, h_n2.data(), h_n2.size() * sizeof(float)), "Track3-3 bl n2 rep");
            CHECK(df.draft_batch(d_bl, reqs.data(), bc.C, rep_tok2.data(), rep_pr2.data(), 15, err, bc.nd),
                  "Track3-3 replay2");
            CHECK(df.debug_batch_slot_graph_count() == g_after1, "Track3-3 repeat must keep exact cached graph");
            float rep_max = 0.0f;
            for (int s = 0; s < bc.C; ++s) {
                for (int j = 0; j < bc.nd; ++j) {
                    const size_t idx = (size_t) s * 15 + j;
                    CHECK(rep_tok1[idx] == got_tok[idx] && rep_tok2[idx] == got_tok2[idx],
                          "Track3-3 graph replay token non-deterministic");
                    rep_max = std::max(rep_max, std::fabs(rep_pr1[idx] - got_pr[idx]));
                    rep_max = std::max(rep_max, std::fabs(rep_pr2[idx] - got_pr2[idx]));
                }
            }
            CHECK(rep_max == 0.0f, "Track3-3 graph replay probs must be bit-exact (0.0)");
            std::printf("  [Track3-3 NVFP4 DF2 %s] r1_match=%d/%d(mean=%.3e) r2_match=%d/%d(mean=%.3e) graph_rep=%.1e PASS\n",
                        bc.label, tok_match1, bc.C * bc.nd, mean_pr1, tok_match2, bc.C * bc.nd, mean_pr2, rep_max);
        }

        // P1-C4 NVFP4 total_ctx 16-bucket gate: ON under sm120_plan or sm121_l2_prefill
        // (total_ctx=5 -> 7 hits same 16-bucket graph with 0 idle slot 2 pollution & exact ring tags),
        // OFF under AUTOTUNE=0 or when both sm120_plan and sm121_l2_prefill are disabled.
        {
            const size_t tap_n = taps.size() * (size_t) H;
            std::vector<float> h_ctx_ext(16u * tap_n);
            {
                const auto v = make_weights(h_ctx_ext.size(), 34901u, 0.25f);
                h_ctx_ext = v;
            }
            float* d_ctx_ext = nullptr;
            CHECK(cudaMalloc(&d_ctx_ext, h_ctx_ext.size() * sizeof(float)) == cudaSuccess &&
                      h2d_sync(d_ctx_ext, h_ctx_ext.data(), h_ctx_ext.size() * sizeof(float)),
                  "P1-C4 NVFP4 ctx16 alloc");

            auto run_nv4_ctx16_mode = [&](bool autotune_on, int sm120_ov = -1, int sm121_ov = -1) {
                struct Ctx16OvGuard {
                    ~Ctx16OvGuard() {
                        muse_nvfp4_dense::set_sm120_plan_for_test(-1);
                        muse_nvfp4_dense::set_sm121_l2_prefill_for_test(-1);
                    }
                } ov_g;
                ScopedCudaAutotuneOverride at_g(autotune_on ? 1 : 0);
                muse_nvfp4_dense::set_sm120_plan_for_test(sm120_ov);
                muse_nvfp4_dense::set_sm121_l2_prefill_for_test(sm121_ov);
                DFlash2Drafter df_p, df_s;
                DFlash2Drafter::LoadOptions lo;
                lo.quant = DFlash2Drafter::WeightQuant::kNVFP4;
                lo.target_n_layer = 2;
                lo.target_n_embd = H;
                lo.target_n_vocab = V;
                std::string cerr;
                auto bind_emb = [d_emb, emb_row_b, tok_sc, V, H](const int32_t* tok_dev, int n, float* out_dev,
                                                                 void* stream) {
                    cuda_embed_gather(d_emb, 40u, emb_row_b, (uint64_t) V, tok_dev, out_dev, H, 1, n, tok_sc, stream);
                };
                CHECK(df_p.load(df2_nv4_dir, 0, cerr, lo) && df_p.bind_embed_fn(bind_emb, cerr) &&
                          df_p.bind_nvfp4_head(head_mat, cerr) && df_p.ensure_slot_rings(3, cerr) &&
                          df_s.load(df2_nv4_dir, 0, cerr, lo) && df_s.bind_embed_fn(bind_emb, cerr) &&
                          df_s.bind_nvfp4_head(head_mat, cerr) && df_s.ensure_slot_rings(3, cerr),
                      "P1-C4 NVFP4 ctx16 load/bind");

                const int pre3[3] = {10, 12, 14};
                for (int s = 0; s < 3; ++s) {
                    const auto hp = make_weights((size_t) pre3[s] * tap_n, 34910u + (uint32_t) s, 0.25f);
                    float* dp = nullptr;
                    CHECK(cudaMalloc(&dp, hp.size() * sizeof(float)) == cudaSuccess &&
                              h2d_sync(dp, hp.data(), hp.size() * sizeof(float)),
                          "P1-C4 NVFP4 ctx16 seed H2D");
                    CHECK(df_p.context_slot(s, dp, pre3[s], 0, cerr) &&
                              df_s.context_slot(s, dp, pre3[s], 0, cerr),
                          "P1-C4 NVFP4 ctx16 seed");
                    cudaFree(dp);
                }

                const size_t rbytes = df_p.slot_ring_bytes();
                std::vector<uint8_t> idle0(rbytes), idle1(rbytes), sp_p(rbytes), sp_s(rbytes);
                int32_t iep0 = 0, iep1 = 0, ep_p = 0, ep_s = 0;
                CHECK(df_p.save_slot_ring_host(2, idle0.data(), iep0, cerr), "P1-C4 NVFP4 ctx16 idle0");

                auto step_pair = [&](int n0, int n1, int p0, int p1, int32_t a0, int32_t a1,
                                     int64_t& caps, int64_t& hits) {
                    constexpr int kNd = 4;
                    int32_t bt[2][DFlash2Drafter::kMaxBlockDrafts] = {};
                    float bp[2][DFlash2Drafter::kMaxBlockDrafts] = {};
                    DFlash2Drafter::BatchSlotItem items[2]{};
                    items[0] = {0, d_ctx_ext, n0, p0, a0, bt[0], bp[0], false};
                    items[1] = {1, d_ctx_ext + (size_t) n0 * tap_n, n1, p1, a1, bt[1], bp[1], false};
                    CHECK(df_p.draft_slots(items, 2, kNd, cerr), ("P1-C4 NVFP4 ctx16 draft_slots: " + cerr).c_str());
                    caps = df_p.batch_slot_graph_captures;
                    hits = df_p.batch_slot_graph_hits;

                    df_s.set_max_drafts(kNd);
                    int32_t rt[2][DFlash2Drafter::kMaxBlockDrafts] = {};
                    float rp[2][DFlash2Drafter::kMaxBlockDrafts] = {};
                    CHECK(df_s.draft_slot(0, d_ctx_ext, n0, p0, a0, rt[0], rp[0], cerr) &&
                              df_s.draft_slot(1, d_ctx_ext + (size_t) n0 * tap_n, n1, p1, a1, rt[1], rp[1], cerr),
                          "P1-C4 NVFP4 ctx16 serial ref");
                    const size_t tag_b = (size_t) DFlash2Drafter::kRing * sizeof(int64_t);
                    for (int s = 0; s < 2; ++s) {
                        CHECK(df_p.save_slot_ring_host(s, sp_p.data(), ep_p, cerr) &&
                                  df_s.save_slot_ring_host(s, sp_s.data(), ep_s, cerr) && ep_p == ep_s &&
                                  std::memcmp(sp_p.data() + (rbytes - tag_b), sp_s.data() + (rbytes - tag_b), tag_b) ==
                                      0,
                              "P1-C4 NVFP4 ctx16 ring tag mismatch");
                    }
                    CHECK(df_p.save_slot_ring_host(2, idle1.data(), iep1, cerr) && iep1 == iep0 && idle1 == idle0,
                          "P1-C4 NVFP4 ctx16 idle slot 2 ring polluted by 0xFF padding");
                };

                int64_t cap_a = 0, hit_a = 0, cap_b = 0, hit_b = 0;
                step_pair(2, 3, pre3[0], pre3[1], 7, 23, cap_a, hit_a);
                step_pair(3, 4, pre3[0] + 2, pre3[1] + 3, 11, 29, cap_b, hit_b);
                if (cap_a > 0) {
                    const bool expect_bucket =
                        head_ctx.sm120_plan_active() || head_ctx.sm121_pad16_active();
                    if (expect_bucket) {
                        CHECK(cap_b == cap_a && hit_b == hit_a + 1,
                              "P1-C4 NVFP4 sm120_plan/sm121_pad16 must hit 16-bucket graph on total_ctx 5->7");
                    } else {
                        CHECK(cap_b == cap_a + 1 && hit_b == hit_a,
                              "P1-C4 NVFP4 AUTOTUNE=0 / disabled bucket must NOT 16-bucket total_ctx 5->7");
                    }
                }
            };
            run_nv4_ctx16_mode(true, -1, -1);
            run_nv4_ctx16_mode(false, -1, -1);
            run_nv4_ctx16_mode(true, 0, 1);
            run_nv4_ctx16_mode(true, 0, 0);
            cudaFree(d_ctx_ext);
            std::printf("  [P1-C4 NVFP4 ctx16_bucket: sm120_plan + sm121_l2_prefill=1 HIT(5->7) + 0xFF idle clean, AUTOTUNE=0 OFF] PASS\n");
        }

        cudaFree(d_emb);
        cudaStreamDestroy(st);
    } else {
        std::printf("  [Track3-3 NVFP4 DFlash-2] skipped (non-SM120 device)\n");
    }

    // ---- Track3-5: Cap lift strictly for NVFP4+NVFP4-DF2 (Q4_K stays 8/64/7) + E2E NVFP4 MuseGlimmer ON vs OFF ----
    {
        struct Track3Guard {
            ~Track3Guard() {
                muse_nvfp4_dense::set_enabled_for_test(-1);
                muse_nvfp4_dense::set_head_f32_for_test(-1);
                MuseGlimmer::set_cuda_batch_df2_for_test(-1);
                MuseGlimmer::set_cuda_batch_df2_caps_for_test(-1, -1, -1);
            }
        } guard;

        MuseGlimmer::set_cuda_batch_df2_caps_for_test(-1, -1, -1);
        {
            // Q4_K defaults MUST remain byte-identical (8 / 64 / 7)!
            CHECK(MuseGlimmer::cuda_batch_df2_max_c_for_test(/*nvfp4_wide=*/false) == 8,
                  "Track3-5 Q4_K default MAX_C must remain 8");
            CHECK(MuseGlimmer::cuda_batch_df2_max_r_for_test(/*nvfp4_wide=*/false) == 64,
                  "Track3-5 Q4_K default MAX_R must remain 64");
            CHECK(MuseGlimmer::cuda_batch_df2_auto_w_for_test(8, 64) == 7,
                  "Track3-5 Q4_K default MAX_W must remain 7");

            // Native NVFP4 + NVFP4-DF2 defaults lift to 32 / 256 / up to 15!
            CHECK(MuseGlimmer::cuda_batch_df2_max_c_for_test(/*nvfp4_wide=*/true) == 32,
                  "Track3-5 NVFP4 default MAX_C must lift to 32");
            CHECK(MuseGlimmer::cuda_batch_df2_max_r_for_test(/*nvfp4_wide=*/true) == 256,
                  "Track3-5 NVFP4 default MAX_R must lift to 256");
            CHECK(MuseGlimmer::cuda_batch_df2_auto_w_for_test(16, 256) == 15,
                  "Track3-5 NVFP4 auto_w(16, 256) must be 15");
            CHECK(MuseGlimmer::cuda_batch_df2_auto_w_for_test(32, 256) == 7,
                  "Track3-5 NVFP4 auto_w(32, 256) must be 7");
        }

        // Build a synthetic NVFP4 MuseGlimmer GGUF (2 layers, H=512, n_ff=512, 4Q/2KV D=128, V=256).
        MuseSpec sp;
        sp.n_layer = 2;
        sp.n_embd = 512;
        sp.n_ff = 512;
        sp.n_head = 4;
        sp.n_kv = 2;
        sp.head_dim = 128;
        sp.n_rot = 128;
        sp.n_vocab = 256;
        sp.window = 16;
        sp.swa_pattern = {1, 0};
        const MuseWeights w = generate_muse_weights(sp, 35001u);

        const float tok_sc = 0.00109f;
        const float out_sc = 0.00137f;
        const std::string gguf_nv4 = join_path(tmp, "muse_wave2_track3_nvfp4.gguf");
        write_synthetic_nvfp4_muse_gguf(gguf_nv4, sp, w, tok_sc, out_sc, /*with_ffn_in_scale=*/true);

        if (muse_nvfp4_dense::device_supported(0)) {
            MuseGlimmer::set_cuda_batch_df2_for_test(1);
            MuseGlimmer::set_cuda_batch_df2_caps_for_test(-1, -1, -1);

            const std::vector<int32_t> prompt = {1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69, 73, 77};
            const int32_t dec_tok = 81;
            const int32_t win8[8] = {81, 85, 89, 93, 97, 101, 105, 109};

            auto run_e2e = [&](bool nv4_on, int& out_max_c, int& out_max_r,
                               int& out_tier_c, int& out_tier_r, bool& out_sm120_plan,
                               std::vector<float>& out_pure_m1, std::vector<float>& out_m1, std::vector<float>& out_w8) {
                muse_nvfp4_dense::set_enabled_for_test(nv4_on ? 1 : 0);
                Options opt;
                opt.model = gguf_nv4;
                opt.max_context = 512;
                opt.prompt_batch = 256;
                opt.batch = 32;
                opt.kv_format = KvFmt::kQ8_0;
                opt.draft = true;
                opt.window = 16;
                opt.draft_model = df2_nv4_dir;
                opt.graphs = true;
                auto eng = Engine::open(opt);
                auto* mg = dynamic_cast<MuseGlimmer*>(eng.get());
                CHECK(mg != nullptr, "Track3-5 expected MuseGlimmer");
                CHECK(mg->nvfp4_dense_active() == nv4_on, "Track3-5 nvfp4_dense_active mismatch");
                CHECK(mg->nvfp4_wide_batch_df2_active() == nv4_on, "Track3-5 nvfp4_wide_batch_df2_active mismatch");
                CHECK(std::fabs(SaveExtraOnlyTestAccess::embed_scale(*mg) - tok_sc) < 1e-7f,
                      "Track3-5 embed_scale() mismatch");
                CHECK(mg->dflash2_drafter() != nullptr &&
                          mg->dflash2_drafter()->weight_quant() == DFlash2Drafter::WeightQuant::kNVFP4,
                      "Track3-5 expected NVFP4 DFlash-2 drafter");
                if (nv4_on) {
                    CHECK(!mg->dflash2_drafter()->head_screen(), "Track3-5 NVFP4 DF2 must bypass 2-bit screen");
                }
                const auto td = cuda_detail::active_cuda_tier_defaults();
                out_tier_c = td.cuda_muse_batch_df2_max_c;
                out_tier_r = td.cuda_muse_batch_df2_max_r;
                out_sm120_plan = mg->nvfp4_sm120_plan_active();
                out_max_c = eng->batch_df2_max_active_seqs();
                out_max_r = eng->step_windows_max_rows();

                // Pure M=1 step-by-step decode (cuBLASLt m_gemm=16 on sm120_plan, W4A32 gemv_256t_m1 otherwise)
                eng->bind(0);
                eng->reset();
                for (int k = 0; k < 4; ++k) eng->eval(&prompt[k], 1, k == 3);
                out_pure_m1 = read_logits(*eng);

                // Solo prefill + M=1 decode + window(8)
                eng->bind(0);
                eng->reset();
                CHECK(eng->read(prompt.data(), (int) prompt.size()), "Track3-5 read");
                eng->end_read();
                eng->eval(&dec_tok, 1, true);
                out_m1 = read_logits(*eng);

                eng->bind(0);
                eng->reset();
                CHECK(eng->read(prompt.data(), (int) prompt.size()), "Track3-5 read2");
                eng->end_read();
                eng->window(win8, 8);
                out_w8.clear();
                for (int i = 0; i < 8; ++i) {
                    const auto li = read_logits_of(*eng, i);
                    out_w8.insert(out_w8.end(), li.begin(), li.end());
                }
                eng->keep(4);

                // Verify batch step_windows + draft_batch_blocks(auto_w(4, out_max_r)) when nv4_on.
                if (nv4_on) {
                    eng->bind(0);
                    eng->reset();
                    CHECK(eng->read(prompt.data(), (int) prompt.size()), "Track3-5 batch read");
                    eng->end_read();
                    eng->copy_seq_many(0, {1, 2, 3});
                    int seqs4[4] = {0, 1, 2, 3};
                    int cnts4[4] = {4, 4, 4, 4};
                    int kept4[4] = {2, 3, 2, 4};
                    int32_t toks16[16];
                    for (int i = 0; i < 16; ++i) toks16[i] = (int32_t) (11 + i * 7);
                    eng->step_windows(seqs4, toks16, cnts4, 4, nullptr);
                    eng->keep_step(kept4);
                    int32_t anc4[4] = {21, 31, 41, 51};
                    std::vector<int32_t> dr4(4 * 15, -1);
                    std::vector<float> pr4(4 * 15, 0.0f);
                    int dc4[4] = {};
                    CHECK(eng->draft_batch_blocks(seqs4, anc4, 4, dr4.data(), pr4.data(), 15, dc4),
                          "Track3-5 draft_batch_blocks failed");
                    const int expect_w4 = MuseGlimmer::cuda_batch_df2_auto_w_for_test(4, out_max_r);
                    for (int i = 0; i < 4; ++i) {
                        CHECK(dc4[i] == expect_w4, "Track3-5 unexpected W drafts for C=4 under active MAX_R");
                    }
                }
            };

            int off_c = 0, off_r = 0, on_c = 0, on_r = 0;
            int off_tc = 0, off_tr = 0, on_tc = 0, on_tr = 0;
            bool off_sm120 = false, on_sm120 = false;
            std::vector<float> off_pm1, off_m1, off_w8, on_pm1, on_m1, on_w8;
            run_e2e(false, off_c, off_r, off_tc, off_tr, off_sm120, off_pm1, off_m1, off_w8);
            run_e2e(true, on_c, on_r, on_tc, on_tr, on_sm120, on_pm1, on_m1, on_w8);

            {
                const int expect_off_c = off_tc > 0 ? off_tc : 8;
                const int expect_off_r = off_tr > 0 ? off_tr : 64;
                const int expect_on_c = on_tc > 0 ? on_tc : 32;
                const int expect_on_r = on_tr > 0 ? on_tr : 256;
                CHECK(off_c == expect_off_c && off_r == expect_off_r,
                      "Track3-5 rollback MAX_C/MAX_R mismatch vs active tier defaults");
                CHECK(on_c == expect_on_c && on_r == expect_on_r,
                      "Track3-5 NVFP4+NVFP4-DF2 MAX_C/MAX_R mismatch vs active tier defaults");
            }
            float mx_pm1 = 0.0f, mx_m1 = 0.0f, mx_w8 = 0.0f;
            double rr_pm1 = 0.0, rr_m1 = 0.0, rr_w8 = 0.0;
            const double cos_pm1 = cos_and_stats(on_pm1, off_pm1, mx_pm1, rr_pm1);
            const double cos_m1 = cos_and_stats(on_m1, off_m1, mx_m1, rr_m1);
            const double cos_w8 = cos_and_stats(on_w8, off_w8, mx_w8, rr_w8);
            // When sm120_plan routes M==1 to cuBLASLt NVFP4 (W4A4 across all layers + LM head),
            // M=1 sits in the same W4A4 quantization band as W=8 (cos > 0.960, rr < 0.28);
            // non-sm120 / GB10 keeps W4A32 gemv_256t_m1 at M=1 (cos > 0.999 / 0.985).
            const double pm1_cos_min = on_sm120 ? 0.960 : 0.999;
            const double pm1_rr_max = on_sm120 ? 0.28 : 0.04;
            const double m1_cos_min = on_sm120 ? 0.960 : 0.985;
            const double m1_rr_max = on_sm120 ? 0.28 : 0.18;
            if (!(cos_pm1 > pm1_cos_min && rr_pm1 < pm1_rr_max)) {
                std::fprintf(stderr, "Track3-5 diag pureM1 cos=%.6f rr=%.4f mx=%.4f sm120=%d\n",
                             cos_pm1, rr_pm1, mx_pm1, (int) on_sm120);
            }
            if (!(cos_m1 > m1_cos_min && rr_m1 < m1_rr_max)) {
                std::fprintf(stderr, "Track3-5 diag M=1 cos=%.6f rr=%.4f mx=%.4f sm120=%d\n",
                             cos_m1, rr_m1, mx_m1, (int) on_sm120);
            }
            if (!(cos_w8 > 0.960 && rr_w8 < 0.28)) {
                std::fprintf(stderr, "Track3-5 diag W=8 cos=%.6f rr=%.4f mx=%.4f\n", cos_w8, rr_w8, mx_w8);
            }
            CHECK(cos_pm1 > pm1_cos_min && rr_pm1 < pm1_rr_max,
                  "Track3-5 E2E pure M=1 NVFP4 dense vs stock rollback diverged");
            CHECK(cos_m1 > m1_cos_min && rr_m1 < m1_rr_max,
                  "Track3-5 E2E prefill+M=1 NVFP4 dense vs stock rollback diverged");
            CHECK(cos_w8 > 0.960 && rr_w8 < 0.28, "Track3-5 E2E window(8) NVFP4 dense vs stock rollback diverged");
            if (on_sm120) {
                // Verify M=1 cuBLASLt path matches W=8 row 0 (same dec_tok=81 at pos=20, differing only in
                // 1-row vs 8-row dynamic amax on layers without static in_scale).
                std::vector<float> on_w8_r0(on_w8.begin(), on_w8.begin() + (ptrdiff_t) on_m1.size());
                float mx_m1_w8 = 0.0f;
                double rr_m1_w8 = 0.0;
                const double cos_m1_w8 = cos_and_stats(on_m1, on_w8_r0, mx_m1_w8, rr_m1_w8);
                if (!(cos_m1_w8 > 0.960 && rr_m1_w8 < 0.28)) {
                    std::fprintf(stderr, "Track3-5 diag M1_vs_W8r0 cos=%.6f rr=%.4f mx=%.4f\n",
                                 cos_m1_w8, rr_m1_w8, mx_m1_w8);
                }
                CHECK(cos_m1_w8 > 0.960 && rr_m1_w8 < 0.28,
                      "Track3-5 sm120 M=1 cuBLASLt diverged from W=8 row 0 on same token");
                std::printf("  [Track3-5 sm120 M=1 vs W=8 row0 cos=%.6f rr=%.4f] PASS\n", cos_m1_w8, rr_m1_w8);
            }
            std::printf("  [Track3-5 E2E NVFP4 Muse+DF2 caps %d/%d -> %d/%d (sm120_plan=%d), pureM1 cos=%.6f mx=%.3e, M=1 cos=%.6f, W=8 cos=%.6f] PASS\n",
                        off_c, off_r, on_c, on_r, (int) on_sm120, cos_pm1, mx_pm1, cos_m1, cos_w8);

            // Verify Stage 2 Track P3 sm120-96g-linux gearbox under 0-env:
            // (a) NVFP4 model activates nvfp4_dense + supports_batch_df2 with bounded MAX_C=8, MAX_R=64.
            // (b) Disabling nvfp4_dense (simulating Q4_K) keeps supports_batch_df2() OFF via nvfp4_only guard.
            // (c) STRATA_CUDA_AUTOTUNE=0 rolls back both nvfp4_dense and supports_batch_df2() atomically.
            if (!std::getenv("STRATA_CUDA_MUSE_BATCH_DF2") && !std::getenv("STRATA_CUDA_MUSE_NVFP4_DENSE")) {
                cuda_detail::CudaHwTopo topo96{};
                topo96.sm_major = 12;
                topo96.sm_minor = 0;
                topo96.sm_count = 188;
                topo96.total_vram_bytes = uint64_t(96) << 30;
                topo96.host_ram_bytes = uint64_t(256) << 30;
                topo96.is_windows = false;
                topo96.is_wddm = false;
                topo96.cpu_has_avx512_vnni = true;
                topo96.device_name = "NVIDIA RTX PRO 6000 Blackwell";

                ScopedCudaTopoOverride topo_g(&topo96);
                MuseGlimmer::set_cuda_batch_df2_for_test(-1);
                MuseGlimmer::set_cuda_batch_df2_caps_for_test(-1, -1, -1);

                Options opt_gb;
                opt_gb.model = gguf_nv4;
                opt_gb.max_context = 512;
                opt_gb.prompt_batch = 256;
                opt_gb.batch = 16;
                opt_gb.kv_format = KvFmt::kQ8_0;
                opt_gb.draft = true;
                opt_gb.window = 16;
                opt_gb.draft_model = df2_nv4_dir;
                opt_gb.graphs = false;

                {
                    ScopedCudaAutotuneOverride at_on(1);
                    muse_nvfp4_dense::set_enabled_for_test(-1);
                    auto eng_nv4 = Engine::open(opt_gb);
                    auto* mg_nv4 = dynamic_cast<MuseGlimmer*>(eng_nv4.get());
                    CHECK(mg_nv4 != nullptr && mg_nv4->nvfp4_dense_active(),
                          "Track3-5 sm120-96g gearbox must auto-enable nvfp4_dense on NVFP4 model");
                    CHECK(eng_nv4->supports_batch_df2(),
                          "Track3-5 sm120-96g gearbox must auto-enable supports_batch_df2() on NVFP4 model");
                    CHECK(eng_nv4->batch_df2_max_active_seqs() == 8 && eng_nv4->step_windows_max_rows() == 64,
                          "Track3-5 sm120-96g gearbox must bound NVFP4 BDF2 to MAX_C=8, MAX_R=64");
                    CHECK(!eng_nv4->default_full_draft_window(),
                          "Track3-5 sm120-96g NVFP4 must keep default_full_draft_window() == false");
                    if (mg_nv4->nvfp4_sm120_plan_active()) {
                        CHECK(std::fabs(eng_nv4->default_dcut_min_slope() - 0.002) < 1e-9,
                              "Track3-5 sm120-96g NVFP4 must lower default_dcut_min_slope() to 0.002");
                        CHECK(!eng_nv4->default_solo_leviathan_dcut(),
                              "Track3-5 sm120-96g NVFP4 must disable default_solo_leviathan_dcut() (m_gemm=pad16)");
                        {
                            ScopedEnvVar ev_unset("STRATA_POLY_LEVIATHAN_DCUT", nullptr);
                            leviathan_dcut_reset_env_cache_for_test();
                            CHECK(!leviathan_dcut_enabled(eng_nv4->default_solo_leviathan_dcut()),
                                  "Track3-5 sm120-96g NVFP4 leviathan_dcut_enabled() must evaluate false");
                        }
                        {
                            ScopedEnvVar ev_on("STRATA_POLY_LEVIATHAN_DCUT", "1");
                            leviathan_dcut_reset_env_cache_for_test();
                            CHECK(leviathan_dcut_enabled(eng_nv4->default_solo_leviathan_dcut()),
                                  "Track3-5 explicit STRATA_POLY_LEVIATHAN_DCUT=1 must still override");
                        }
                        leviathan_dcut_reset_env_cache_for_test();
                    } else {
                        CHECK(std::fabs(eng_nv4->default_dcut_min_slope() - 0.02) < 1e-9,
                              "Track3-5 non-sm120_plan must keep default_dcut_min_slope() == 0.02");
                        CHECK(!eng_nv4->default_solo_leviathan_dcut(),
                              "Track3-5 non-sm120_plan must keep default_solo_leviathan_dcut() == false");
                    }

                    muse_nvfp4_dense::set_enabled_for_test(0);
                    auto eng_non_nv4 = Engine::open(opt_gb);
                    auto* mg_non_nv4 = dynamic_cast<MuseGlimmer*>(eng_non_nv4.get());
                    CHECK(mg_non_nv4 != nullptr && !mg_non_nv4->nvfp4_dense_active(),
                          "Track3-5 nvfp4_dense=0 override must disable nvfp4_dense");
                    CHECK(!eng_non_nv4->supports_batch_df2(),
                          "Track3-5 sm120-96g nvfp4_only guard must disable supports_batch_df2() when !nvfp4_dense");
                    CHECK(!eng_non_nv4->default_full_draft_window(),
                          "Track3-5 sm120-96g non-NVFP4 must keep default_full_draft_window() == false");
                    CHECK(std::fabs(eng_non_nv4->default_dcut_min_slope() - 0.02) < 1e-9,
                          "Track3-5 sm120-96g non-NVFP4 must keep default_dcut_min_slope() == 0.02");
                    CHECK(!eng_non_nv4->default_solo_leviathan_dcut(),
                          "Track3-5 sm120-96g non-NVFP4 (Q4_K) must keep default_solo_leviathan_dcut() == false");
                    {
                        ScopedEnvVar ev_unset("STRATA_POLY_LEVIATHAN_DCUT", nullptr);
                        leviathan_dcut_reset_env_cache_for_test();
                        CHECK(!leviathan_dcut_enabled(eng_non_nv4->default_solo_leviathan_dcut()),
                              "Track3-5 sm120-96g non-NVFP4 leviathan_dcut_enabled() must default false");
                    }
                    {
                        ScopedEnvVar ev_on("STRATA_POLY_LEVIATHAN_DCUT", "1");
                        leviathan_dcut_reset_env_cache_for_test();
                        CHECK(leviathan_dcut_enabled(eng_non_nv4->default_solo_leviathan_dcut()),
                              "Track3-5 sm120-96g non-NVFP4 explicit STRATA_POLY_LEVIATHAN_DCUT=1 must override");
                    }
                    leviathan_dcut_reset_env_cache_for_test();
                }
                {
                    ScopedCudaAutotuneOverride at_off(0);
                    muse_nvfp4_dense::set_enabled_for_test(-1);
                    auto eng_rb = Engine::open(opt_gb);
                    auto* mg_rb = dynamic_cast<MuseGlimmer*>(eng_rb.get());
                    CHECK(mg_rb != nullptr && !mg_rb->nvfp4_dense_active() && !eng_rb->supports_batch_df2(),
                          "Track3-5 STRATA_CUDA_AUTOTUNE=0 must roll back both nvfp4_dense and batch_df2 atomically");
                    CHECK(std::fabs(eng_rb->default_dcut_min_slope() - 0.16) < 1e-9,
                          "Track3-5 STRATA_CUDA_AUTOTUNE=0 must roll back default_dcut_min_slope() to 0.16");
                    CHECK(!eng_rb->default_solo_leviathan_dcut(),
                          "Track3-5 STRATA_CUDA_AUTOTUNE=0 must roll back default_solo_leviathan_dcut() to false");
                    CHECK(!leviathan_dcut_enabled(eng_rb->default_solo_leviathan_dcut()),
                          "Track3-5 STRATA_CUDA_AUTOTUNE=0 must roll back leviathan_dcut_enabled() to false");
                    CHECK(!eng_rb->default_full_draft_window(),
                          "Track3-5 STRATA_CUDA_AUTOTUNE=0 must roll back default_full_draft_window() to false");
                }
                std::printf("  [Track3-5 sm120-96g C-adaptive gearbox + solo dcut (default OFF + env=1 override, AUTOTUNE=0 rollback)] PASS\n");

                // Verify sm121-gb10-128g-uma NVFP4 default_full_draft_window() policy:
                // true on GB10 NVFP4 + AUTOTUNE=1, false on non-NVFP4 and AUTOTUNE=0.
                {
                    struct Gb10FullWinGuard {
                        ~Gb10FullWinGuard() {
                            muse_nvfp4_dense::set_sm120_plan_for_test(-1);
                            muse_nvfp4_dense::set_enabled_for_test(-1);
                        }
                    } fw_g;
                    cuda_detail::CudaHwTopo topo_gb10{};
                    topo_gb10.sm_major = 12;
                    topo_gb10.sm_minor = 1;
                    topo_gb10.sm_count = 48;
                    topo_gb10.total_vram_bytes = uint64_t(128) << 30;
                    topo_gb10.host_ram_bytes = uint64_t(128) << 30;
                    topo_gb10.is_windows = false;
                    topo_gb10.is_wddm = false;
                    topo_gb10.is_integrated = true;
                    ScopedCudaTopoOverride topo121_g(&topo_gb10);
                    muse_nvfp4_dense::set_sm120_plan_for_test(0);

                    {
                        ScopedCudaAutotuneOverride at_on(1);
                        muse_nvfp4_dense::set_enabled_for_test(-1);
                        auto eng_gb_nv4 = Engine::open(opt_gb);
                        auto* mg_gb_nv4 = dynamic_cast<MuseGlimmer*>(eng_gb_nv4.get());
                        CHECK(mg_gb_nv4 != nullptr && mg_gb_nv4->nvfp4_dense_active(),
                              "P2 sm121-gb10 must auto-enable nvfp4_dense on NVFP4 model");
                        CHECK(eng_gb_nv4->default_full_draft_window(),
                              "P2 sm121-gb10 NVFP4 + AUTOTUNE=1 must enable default_full_draft_window()");

                        muse_nvfp4_dense::set_enabled_for_test(0);
                        auto eng_gb_non = Engine::open(opt_gb);
                        auto* mg_gb_non = dynamic_cast<MuseGlimmer*>(eng_gb_non.get());
                        CHECK(mg_gb_non != nullptr && !mg_gb_non->nvfp4_dense_active(),
                              "P2 sm121-gb10 non-NVFP4 override must disable nvfp4_dense");
                        CHECK(!eng_gb_non->default_full_draft_window(),
                              "P2 sm121-gb10 non-NVFP4 must keep default_full_draft_window() == false");

                        Options opt_gb_dump = opt_gb;
                        opt_gb_dump.dump = true;
                        muse_nvfp4_dense::set_enabled_for_test(-1);
                        auto eng_gb_dump = Engine::open(opt_gb_dump);
                        auto* mg_gb_dump = dynamic_cast<MuseGlimmer*>(eng_gb_dump.get());
                        CHECK(mg_gb_dump != nullptr && !mg_gb_dump->nvfp4_dense_active(),
                              "P2 sm121-gb10 dump=true must disable nvfp4_dense");
                        CHECK(!eng_gb_dump->default_full_draft_window(),
                              "P2 sm121-gb10 dump=true must keep default_full_draft_window() == false");
                    }
                    {
                        ScopedCudaAutotuneOverride at_off(0);
                        muse_nvfp4_dense::set_enabled_for_test(-1);
                        auto eng_gb_rb = Engine::open(opt_gb);
                        auto* mg_gb_rb = dynamic_cast<MuseGlimmer*>(eng_gb_rb.get());
                        CHECK(mg_gb_rb != nullptr && !mg_gb_rb->nvfp4_dense_active(),
                              "P2 sm121-gb10 AUTOTUNE=0 must disable nvfp4_dense");
                        CHECK(!eng_gb_rb->default_full_draft_window(),
                              "P2 sm121-gb10 AUTOTUNE=0 must roll back default_full_draft_window() to false");
                    }
                    std::printf("  [P2 sm121-gb10 default_full_draft_window(): NVFP4+AT=1 ON, non-NVFP4/dump/sm120-96g/AT=0 OFF] PASS\n");
                }
            }
        } else {
            std::printf("  [Track3-5 cap policy] PASS (E2E SM120 NVFP4 skipped on non-SM120 device)\n");
        }
    }
}

void test_wave2_track4_step_df2_taps(const std::string& tmp) {
    std::printf("[Wave 2 Track 4] MuseGlimmer Engine::step() DF2 tap preservation (co_read -> step -> draft_batch_blocks + graph replay + cap fallback)...\n");

    struct Track4Guards {
        ~Track4Guards() {
            MuseGlimmer::set_cuda_batch_df2_for_test(-1);
            MuseGlimmer::set_cuda_batch_df2_caps_for_test(-1, -1, -1);
            MuseGlimmer::set_co_df2_max_bytes_for_test(0);
            MuseGlimmer::set_co_df2_soft_keep_bytes_for_test(0);
            MuseGlimmer::set_pack_prefill_for_test(-1);
        }
    } guards;
    MuseGlimmer::set_cuda_batch_df2_for_test(1);
    MuseGlimmer::set_cuda_batch_df2_caps_for_test(8, 64, 7);
    MuseGlimmer::set_pack_prefill_for_test(0);  // keep F32 lin() < kStageRows=64 (off TF32) for tight <=1e-4 parity

    constexpr int H = 512;
    constexpr int V = 512;
    constexpr int B = 16;
    const std::vector<int> taps = {0, 1};  // Layer 0 = SWA, Layer 1 = Global
    const std::string df_dir = join_path(tmp, "wave2_track4_df2_b16");
    build_synthetic_df2_dir(df_dir, H, V, B, taps, 9601u, nullptr, /*num_heads=*/4, /*num_kv_heads=*/2,
                            /*inter=*/512, /*grp=*/32, /*sliding_window=*/128);

    MuseSpec sp;
    sp.n_layer = 2;
    sp.n_embd = H;
    sp.n_ff = 1024;
    sp.n_head = 4;
    sp.n_kv = 2;
    sp.head_dim = 128;
    sp.n_rot = 128;
    sp.n_vocab = V;
    sp.window = 16;
    sp.swa_pattern = {1, 0};  // 1 SWA + 1 Global
    sp.q8_weights = false;
    const MuseWeights w_f32 = generate_muse_weights(sp, 9611u);
    const std::string gguf_f32 = join_path(tmp, "muse_wave2_track4_f32.gguf");
    write_muse_gguf(gguf_f32, w_f32);

    Options o_batch;
    o_batch.model = gguf_f32;
    o_batch.max_context = 512;
    o_batch.prompt_batch = 64;
    o_batch.batch = 8;
    o_batch.kv_format = KvFmt::kFp16;
    o_batch.draft = true;
    o_batch.window = 16;
    o_batch.draft_model = df_dir;
    o_batch.graphs = true;  // exercises CUDA Graph capture & replay with step_captures_taps()

    auto e_batch = Engine::open(o_batch);
    CHECK(e_batch->supports_batch_df2(), "Track4 supports_batch_df2() must be true");
    CHECK(e_batch->co_reads(), "Track4 co_reads() must be true");
    auto* mg = dynamic_cast<MuseGlimmer*>(e_batch.get());
    CHECK(mg != nullptr, "Track4 expected MuseGlimmer engine");

    Options o_ref = o_batch;
    o_ref.batch = 0;
    o_ref.graphs = false;
    auto e_ref = Engine::open(o_ref);

    // 48-token shared prefix + 16-token suffixes (seq 1 matches seq 0 identically; seqs 2, 3 distinct).
    std::vector<int32_t> pfx(48);
    for (int i = 0; i < 48; ++i) pfx[(size_t) i] = (int32_t) ((i * 19 + 5) % (V - 2) + 1);
    std::vector<std::vector<int32_t>> sfx(4, std::vector<int32_t>(16));
    for (int i = 0; i < 16; ++i) {
        sfx[0][(size_t) i] = (int32_t) ((i * 13 + 41) % (V - 2) + 1);
        sfx[1][(size_t) i] = sfx[0][(size_t) i];  // identical to seq 0!
        sfx[2][(size_t) i] = (int32_t) ((i * 23 + 97) % (V - 2) + 1);
        sfx[3][(size_t) i] = (int32_t) ((i * 29 + 151) % (V - 2) + 1);
    }
    const int32_t last_tok[4] = {101, 101, 203, 307};  // seq 1 final token == seq 0 final token

    // 1) Read 48-token shared prefix on seq 0 -> copy_seq_many(0, {1, 2, 3}) -> co_read 16-tok suffixes (pos 48..64).
    e_batch->bind(0);
    e_batch->reset();
    CHECK(e_batch->read(pfx.data(), 48), "Track4 prefix read failed");
    e_batch->end_read();
    e_batch->copy_seq_many(0, {1, 2, 3});
    for (int s : {0, 1, 2, 3}) {
        CHECK(e_batch->batch_df2_slot_ready(s), "Track4 post-copy prefix slot must be ready");
    }

    const Engine::CoRead co3[3] = {
        {1, sfx[1].data(), 16, 48},
        {2, sfx[2].data(), 16, 48},
        {3, sfx[3].data(), 16, 48},
    };
    e_batch->bind(0);
    CHECK(e_batch->read(sfx[0].data(), 16, nullptr, 0, nullptr, co3, 3), "Track4 co_read failed");
    e_batch->end_read();

    // 2) Advance seq 0 via eval(1) and followers {1, 2, 3} via step(3) — exact BCO follower flow (pos 64 -> 65)!
    e_batch->bind(0);
    e_batch->eval(&last_tok[0], 1, true);
    const int f_seqs[3] = {1, 2, 3};
    const int32_t f_toks[3] = {last_tok[1], last_tok[2], last_tok[3]};
    e_batch->step(f_seqs, f_toks, 3);
    CHECK(!SaveExtraOnlyTestAccess::step_captures_taps(*mg),
          "Track4 df2_step_capture_ must reset to false after step()");

    // Assert (1): ALL 4 slots remain warm & synced right after step()!
    for (int s : {0, 1, 2, 3}) {
        e_batch->bind(s);
        CHECK(e_batch->pos() == 65, "Track4 expected pos=65 after final prompt token");
        CHECK(e_batch->batch_df2_slot_ready(s),
              "Track4 batch_df2_slot_ready() must stay true for co-read followers after Engine::step()");
    }

    // Assert (2): draft_batch_blocks({0, 1, 2, 3}) matches bit-exact between seq 0 (eval) and seq 1 (step)!
    const int all4[4] = {0, 1, 2, 3};
    const int32_t anc4[4] = {77, 77, 88, 99};
    int32_t d4[4 * 7] = {};
    float p4[4 * 7] = {};
    int c4[4] = {};
    CHECK(e_batch->draft_batch_blocks(all4, anc4, 4, d4, p4, 7, c4), "Track4 draft_batch_blocks(4) failed");
    for (int i = 0; i < 4; ++i) CHECK(c4[i] == 7, "Track4 expected 7 drafts per slot");
    float max_seq01_prob_diff = 0.0f;
    for (int j = 0; j < 7; ++j) {
        const float dp = std::fabs(p4[1 * 7 + j] - p4[0 * 7 + j]);
        max_seq01_prob_diff = std::max(max_seq01_prob_diff, dp);
        CHECK(d4[1 * 7 + j] == d4[0 * 7 + j],
              "Track4 follower seq 1 (step) draft token diverged from identical lead seq 0 (eval)");
        CHECK(dp == 0.0f, "Track4 follower seq 1 (step) draft prob must be bit-exact vs lead seq 0 (eval)");
    }

    // Assert (3): Two consecutive step(n=2) calls on {1, 2} exercise CUDA Graph capture + replay of step_captures_taps()
    // and match a clean solo reference engine that evaluated every token via read() + eval()!
    const int s12[2] = {1, 2};
    const int32_t t12_a[2] = {121, 222};
    const int32_t t12_b[2] = {131, 232};
    e_batch->step(s12, t12_a, 2);  // captures step(n=2, taps=true) CUDA Graph
    CHECK(e_batch->batch_df2_slot_ready(1) && e_batch->batch_df2_slot_ready(2),
          "Track4 slots 1,2 must stay ready after first step(n=2)");
    e_batch->step(s12, t12_b, 2);  // replays cached step(n=2, taps=true) CUDA Graph!
    CHECK(!e_batch->last_step_recorded(), "Track4 second step(n=2) must replay cached CUDA Graph");
    CHECK(e_batch->batch_df2_slot_ready(1) && e_batch->batch_df2_slot_ready(2),
          "Track4 slots 1,2 must stay ready after replayed step(n=2)");

    const int32_t anc12[2] = {55, 66};
    int32_t d12[2 * 7] = {};
    float p12[2 * 7] = {};
    int c12[2] = {};
    CHECK(e_batch->draft_batch_blocks(s12, anc12, 2, d12, p12, 7, c12), "Track4 draft_batch_blocks(2) failed");
    CHECK(c12[0] == 7 && c12[1] == 7, "Track4 expected 7 drafts after step(n=2) replay");

    float worst_replay_diff = 0.0f;
    for (int idx = 0; idx < 2; ++idx) {
        const int s = s12[idx];
        e_ref->bind(0);
        e_ref->reset();
        CHECK(e_ref->read(pfx.data(), 48), "Track4 ref pfx read failed");
        e_ref->end_read();
        CHECK(e_ref->read(sfx[(size_t) s].data(), 16), "Track4 ref sfx read failed");
        e_ref->end_read();
        e_ref->eval(&last_tok[s], 1, true);
        e_ref->eval(&t12_a[idx], 1, true);
        e_ref->eval(&t12_b[idx], 1, true);
        float rp0 = 0.0f;
        const int32_t rd0 = e_ref->draft(anc12[idx], 0, &rp0);
        int32_t rtok[7] = {rd0};
        float rpr[7] = {rp0};
        for (int j = 1; j < 7; ++j) {
            rtok[j] = e_ref->block_token(j);
            rpr[j] = e_ref->block_prob(j);
        }
        for (int j = 0; j < 7; ++j) {
            const float dp = std::fabs(p12[idx * 7 + j] - rpr[j]);
            worst_replay_diff = std::max(worst_replay_diff, dp);
            CHECK(d12[idx * 7 + j] == rtok[j] && dp <= 1e-4f,
                  "Track4 step(n=2) CUDA Graph replay DF2 diverged from clean solo eval() reference");
        }
    }

    // Assert (4): Fallback when n > batch_df2_max_active_seqs() cleanly invalidates stepped slots without crashing
    // and leaves unstepped slot 0 intact + step_captures_taps() == false.
    CHECK(SaveExtraOnlyTestAccess::co_df2_dev_buf(*mg) != nullptr &&
              SaveExtraOnlyTestAccess::co_df2_dev_cap_rows(*mg) == 64u,
          "Track4 normal co_read (<= 256 MiB) must retain co_df2_dev_buf with 64-row capacity");
    MuseGlimmer::set_cuda_batch_df2_caps_for_test(2, -1, -1);
    const int32_t f_toks_fb[3] = {141, 242, 343};
    e_batch->step(f_seqs, f_toks_fb, 3);  // n=3 > max_c=2 -> must NOT capture taps, must invalidate slots 1,2,3
    CHECK(!SaveExtraOnlyTestAccess::step_captures_taps(*mg),
          "Track4 fallback step(n>max_c) must keep step_captures_taps()==false");
    CHECK(e_batch->batch_df2_slot_ready(0), "Track4 unstepped slot 0 must stay ready after fallback step");
    for (int s : {1, 2, 3}) {
        CHECK(!e_batch->batch_df2_slot_ready(s),
              "Track4 fallback step(n>max_c) must cleanly invalidate stepped slots");
    }

    // Assert (5): Co-read partial-keep cap truncation (fit 2 of 4 sequences, invalidate tail 2 cleanly without
    // corrupting the 2 kept slots; plus kept_count==0 safe cold fallback).
    MuseGlimmer::set_cuda_batch_df2_caps_for_test(8, 64, 7);
    const size_t tap_bytes = (size_t) mg->dflash2_drafter()->n_taps() * (size_t) H * sizeof(float);
    e_batch->bind(0);
    e_batch->reset();
    CHECK(e_batch->read(pfx.data(), 48), "Track4-5 prefix read failed");
    e_batch->end_read();
    e_batch->copy_seq_many(0, {1, 2, 3});
    for (int s : {0, 1, 2, 3}) {
        CHECK(e_batch->batch_df2_slot_ready(s), "Track4-5 post-copy slot must be ready");
    }

    MuseGlimmer::set_co_df2_max_bytes_for_test(2u * 16u * tap_bytes);  // fits lead (0) + follower (1) = 32 rows
    e_batch->bind(0);
    CHECK(e_batch->read(sfx[0].data(), 16, nullptr, 0, nullptr, co3, 3), "Track4-5 partial-cap co_read failed");
    e_batch->end_read();
    CHECK(e_batch->batch_df2_slot_ready(0) && e_batch->batch_df2_slot_ready(1),
          "Track4-5 partial-cap must keep fitting slots 0,1 ready");
    CHECK(!e_batch->batch_df2_slot_ready(2) && !e_batch->batch_df2_slot_ready(3),
          "Track4-5 partial-cap must invalidate truncated tail slots 2,3");

    // Advance kept pair (seq 0 via eval, seq 1 via step) and verify bit-exact uncorrupted drafts.
    e_batch->bind(0);
    e_batch->eval(&last_tok[0], 1, true);
    const int s1_only[1] = {1};
    const int32_t t1_only[1] = {last_tok[1]};
    e_batch->step(s1_only, t1_only, 1);
    CHECK(e_batch->batch_df2_slot_ready(0) && e_batch->batch_df2_slot_ready(1),
          "Track4-5 kept slots 0,1 must stay ready after final prompt token");
    const int s01[2] = {0, 1};
    const int32_t anc01[2] = {77, 77};
    int32_t d01[2 * 7] = {};
    float p01[2 * 7] = {};
    int c01[2] = {};
    CHECK(e_batch->draft_batch_blocks(s01, anc01, 2, d01, p01, 7, c01), "Track4-5 draft_batch_blocks(0,1) failed");
    float max_partial_prob_diff = 0.0f;
    for (int j = 0; j < 7; ++j) {
        const float dp = std::fabs(p01[1 * 7 + j] - p01[0 * 7 + j]);
        max_partial_prob_diff = std::max(max_partial_prob_diff, dp);
        CHECK(d01[1 * 7 + j] == d01[0 * 7 + j] && dp == 0.0f,
              "Track4-5 partial-cap kept slot 1 diverged from identical lead slot 0");
    }

    // Also verify kept_count == 0 (cap < 1 row) cleanly invalidates all 4 slots without crashing.
    e_batch->bind(0);
    e_batch->reset();
    CHECK(e_batch->read(pfx.data(), 48), "Track4-5b prefix read failed");
    e_batch->end_read();
    e_batch->copy_seq_many(0, {1, 2, 3});
    MuseGlimmer::set_co_df2_max_bytes_for_test(1u);
    e_batch->bind(0);
    CHECK(e_batch->read(sfx[0].data(), 16, nullptr, 0, nullptr, co3, 3), "Track4-5b zero-fit co_read failed");
    e_batch->end_read();
    for (int s : {0, 1, 2, 3}) {
        CHECK(!e_batch->batch_df2_slot_ready(s),
              "Track4-5b zero-fit co_read must invalidate all 4 slots cleanly");
    }
    MuseGlimmer::set_co_df2_max_bytes_for_test(0);

    // Assert (6): Oversized co_df2 buffer post-flush trim (flush_co_read_deferred) AND abort trim (on_co_read_abort).
    MuseGlimmer::set_co_df2_soft_keep_bytes_for_test(1u);
    e_batch->bind(0);
    e_batch->reset();
    CHECK(e_batch->read(pfx.data(), 48), "Track4-6 prefix read failed");
    e_batch->end_read();
    e_batch->copy_seq_many(0, {1, 2, 3});
    e_batch->bind(0);
    CHECK(e_batch->read(sfx[0].data(), 16, nullptr, 0, nullptr, co3, 3), "Track4-6 co_read failed");
    CHECK(SaveExtraOnlyTestAccess::co_df2_dev_buf(*mg) != nullptr &&
              SaveExtraOnlyTestAccess::co_df2_dev_cap_rows(*mg) >= 64u,
          "Track4-6 co_df2_dev_buf must be allocated before deferred flush");
    e_batch->end_read();  // triggers flush_co_read_deferred() -> uploads all 4 slots then trims oversized buffer
    for (int s : {0, 1, 2, 3}) {
        CHECK(e_batch->batch_df2_slot_ready(s), "Track4-6 all 4 slots must stay warm after oversized flush");
    }
    CHECK(SaveExtraOnlyTestAccess::co_df2_dev_buf(*mg) == nullptr &&
              SaveExtraOnlyTestAccess::co_df2_dev_cap_rows(*mg) == 0u,
          "Track4-6 flush_co_read_deferred() must free co_df2_dev_buf when > soft_keep_bytes");

    // 6b: Verify on_co_read_abort() frees an oversized buffer without throwing and invalidates aborted slots.
    SaveExtraOnlyTestAccess::call_on_co_read_begin(*mg, 0, 64, 16, co3, 3);
    CHECK(SaveExtraOnlyTestAccess::co_df2_dev_buf(*mg) != nullptr &&
              SaveExtraOnlyTestAccess::co_df2_dev_cap_rows(*mg) == 64u,
          "Track4-6b on_co_read_begin must allocate 64-row co_df2_dev_buf");
    SaveExtraOnlyTestAccess::call_on_co_read_abort(*mg);
    CHECK(SaveExtraOnlyTestAccess::co_df2_dev_buf(*mg) == nullptr &&
              SaveExtraOnlyTestAccess::co_df2_dev_cap_rows(*mg) == 0u,
          "Track4-6b on_co_read_abort() must free oversized co_df2_dev_buf");
    for (int s : {0, 1, 2, 3}) {
        CHECK(!e_batch->batch_df2_slot_ready(s),
              "Track4-6b on_co_read_abort() must invalidate all aborted slots");
    }
    MuseGlimmer::set_co_df2_soft_keep_bytes_for_test(0);

    std::printf("  [Track4 step() DF2 tap preservation + co_df2 partial-cap + oversized flush/abort trim] seq0_vs_seq1_prob=%.3e replay2_prob=%.3e partial_keep_prob=%.3e fallback_ok PASS\n",
                max_seq01_prob_diff, worst_replay_diff, max_partial_prob_diff);
}

void test_ada_sm89_nvfp4_dense(const std::string& tmp) {
    std::printf("[Ada sm_89 NVFP4 dense] Policy rollback + exact FP32 ref + mixed-quant + fused-QKV + pack + DF2...\n");

    struct AdaGuard {
        ~AdaGuard() {
            nvfp4_ada::set_override(-1);
            muse_nvfp4_dense::set_enabled_for_test(-1);
            MuseGlimmer::set_cuda_batch_df2_for_test(-1);
            MuseGlimmer::set_cuda_batch_df2_caps_for_test(-1, -1, -1);
            MuseGlimmer::set_pack_prefill_for_test(-1);
        }
    } guard;

    // 1. Policy rollback checks via nvfp4_ada::resolve_active() (pure; runs on every GPU).
    {
        cuda_detail::CudaTierDefaults d_on{};
        d_on.nvfp4_gpu_group = true;
        d_on.nvfp4_fast = true;
        cuda_detail::CudaTierDefaults d_off{};
        d_off.nvfp4_gpu_group = false;
        d_off.nvfp4_fast = false;

        CHECK(!nvfp4_ada::resolve_active(-1, "w4a16", "0", true, true, false, d_on),
              "Ada resolve_active: fast_env=0 must roll back even with prefill_env=w4a16");
        CHECK(!nvfp4_ada::resolve_active(-1, "", "0", true, true, false, d_on),
              "Ada resolve_active: fast_env=0 must roll back with blank prefill_env");
        CHECK(!nvfp4_ada::resolve_active(-1, "", "", false, true, false, d_on),
              "Ada resolve_active: autotune_on=false with blank prefill_env must return false");
        CHECK(!nvfp4_ada::resolve_active(-1, nullptr, nullptr, false, true, false, d_on),
              "Ada resolve_active: autotune_on=false with null prefill_env must return false");
        CHECK(nvfp4_ada::resolve_active(-1, "w4a16", nullptr, false, true, false, d_off),
              "Ada resolve_active: prefill_env=w4a16 must return true when device_ok && !x2_built");
        CHECK(!nvfp4_ada::resolve_active(-1, "w4a16", nullptr, true, false, false, d_on),
              "Ada resolve_active: must fail closed when !device_ok");
        CHECK(!nvfp4_ada::resolve_active(-1, "w4a16", nullptr, true, true, true, d_on),
              "Ada resolve_active: must fail closed when x2_built");
        CHECK(!nvfp4_ada::resolve_active(-1, "off", nullptr, true, true, false, d_on),
              "Ada resolve_active: non-w4a16 prefill_env must return false");
        CHECK(nvfp4_ada::resolve_active(1, nullptr, "0", false, true, false, d_off),
              "Ada resolve_active: override=1 must activate on supported Ada");
        CHECK(!nvfp4_ada::resolve_active(0, "w4a16", nullptr, true, true, false, d_on),
              "Ada resolve_active: override=0 must force off");
        CHECK(!nvfp4_ada::resolve_active(1, nullptr, nullptr, true, false, false, d_on),
              "Ada resolve_active: override=1 must fail closed when !device_ok");
    }

    // Build synthetic all-kTypeNVFP4 MuseGlimmer GGUF (n_layer=2 SWA+Global, n_embd=256, n_head=2, n_kv=1,
    // head_dim=128, n_ff=512, n_vocab=256, non-trivial w_scale != 1.0f on ALL weights including output & token_embd)
    // alongside an exact-dequantized FP32 reference GGUF.
    MuseSpec sp;
    sp.n_layer = 2;
    sp.n_embd = 256;
    sp.n_ff = 512;
    sp.n_head = 2;
    sp.n_kv = 1;
    sp.head_dim = 128;
    sp.n_rot = 128;
    sp.n_vocab = 256;
    sp.window = 16;
    sp.swa_pattern = {1, 0};
    const MuseWeights w = generate_muse_weights(sp, 41001u);
    MuseWeights deq_w;
    const std::string gguf_nv4 = join_path(tmp, "muse_ada_sm89_nvfp4.gguf");
    const std::string gguf_fp32_ref = join_path(tmp, "muse_ada_sm89_fp32_ref.gguf");
    write_synthetic_nvfp4_muse_gguf(gguf_nv4, sp, w, /*tok_sc=*/0.00113f, /*out_sc=*/0.00137f,
                                    /*with_ffn_in_scale=*/false, &deq_w);
    write_muse_gguf(gguf_fp32_ref, deq_w);

    if (!nvfp4_ada::device_supported(0)) {
        std::printf("[Ada sm_89 NVFP4 dense] SKIP (not sm_89)\n");
        nvfp4_ada::set_override(1);
        muse_nvfp4_dense::set_enabled_for_test(0);
        Options opt;
        opt.model = gguf_nv4;
        opt.max_context = 256;
        opt.prompt_batch = 64;
        opt.batch = 0;
        opt.kv_format = KvFmt::kFp16;
        opt.graphs = false;
        auto eng = Engine::open(opt);
        auto* mg = dynamic_cast<MuseGlimmer*>(eng.get());
        CHECK(mg != nullptr, "Ada skip check: expected MuseGlimmer");
        CHECK(!mg->nvfp4_ada_dense_active(),
              "Ada fail-closed: non-sm_89 GPU must report !nvfp4_ada_dense_active()");
        return;
    }

    // 2. Live default-OFF, --dump-layers, and cross-engine latch isolation checks on sm_89.
    {
        Options opt_gate;
        opt_gate.model = gguf_nv4;
        opt_gate.max_context = 256;
        opt_gate.prompt_batch = 64;
        opt_gate.batch = 0;
        opt_gate.kv_format = KvFmt::kFp16;
        opt_gate.graphs = false;

        const char* pf_env = std::getenv("STRATA_PREFILL_NVFP4");
        if (!pf_env || std::strcmp(pf_env, "w4a16") != 0) {
            nvfp4_ada::set_override(-1);
            auto eng_def = Engine::open(opt_gate);
            auto* mg_def = dynamic_cast<MuseGlimmer*>(eng_def.get());
            CHECK(mg_def != nullptr && !mg_def->nvfp4_ada_dense_active(),
                  "Ada live default-OFF: unset/non-w4a16 must keep nvfp4_ada_dense_active() == false");
        }

        nvfp4_ada::set_override(1);
        Options opt_dump = opt_gate;
        opt_dump.dump = true;
        auto eng_dump = Engine::open(opt_dump);
        auto* mg_dump = dynamic_cast<MuseGlimmer*>(eng_dump.get());
        CHECK(mg_dump != nullptr && !mg_dump->nvfp4_ada_dense_active(),
              "Ada --dump-layers: opt.dump=true must keep nvfp4_ada_dense_active() == false");

        auto eng_latch = Engine::open(opt_gate);
        auto* mg_latch = dynamic_cast<MuseGlimmer*>(eng_latch.get());
        CHECK(mg_latch != nullptr && mg_latch->nvfp4_ada_dense_active(),
              "Ada latch: override(1) engine must open with nvfp4_ada_dense_active() == true");
        nvfp4_ada::set_override(0);
        CHECK(mg_latch->nvfp4_ada_dense_active(),
              "Ada latch: post-open override(0) mutation must not flip latched nvfp4_ada_dense_active()");
        std::printf("  [Ada sm_89 default-OFF + --dump-layers + cross-engine latch] PASS\n");
    }

    auto check_logits = [](const std::vector<float>& got, const std::vector<float>& ref,
                           int n_rows, int n_vocab, double min_cos, double max_rel_rmse, float max_abs_lim,
                           const char* tag, bool require_top1 = true) {
        CHECK(got.size() == (size_t) n_rows * (size_t) n_vocab && ref.size() == got.size(),
              "Ada check_logits size mismatch");
        float worst_max = 0.0f;
        double worst_cos = 1.0;
        double worst_rr = 0.0;
        int top1_ok = 0;
        for (int r = 0; r < n_rows; ++r) {
            const size_t off = (size_t) r * (size_t) n_vocab;
            std::vector<float> gr(got.begin() + (ptrdiff_t) off, got.begin() + (ptrdiff_t) (off + (size_t) n_vocab));
            std::vector<float> rr(ref.begin() + (ptrdiff_t) off, ref.begin() + (ptrdiff_t) (off + (size_t) n_vocab));
            float mx = 0.0f;
            double rel_rmse = 0.0;
            const double c = cos_and_stats(gr, rr, mx, rel_rmse);
            worst_max = std::max(worst_max, mx);
            worst_cos = std::min(worst_cos, c);
            worst_rr = std::max(worst_rr, rel_rmse);
            const int32_t gt = argmax_of(gr);
            const int32_t rt = argmax_of(rr);
            if (gt == rt) ++top1_ok;
            if (!(c > min_cos && rel_rmse < max_rel_rmse && mx < max_abs_lim && (!require_top1 || gt == rt))) {
                std::fprintf(stderr,
                             "Ada sm_89 parity FAIL [%s row=%d]: cos=%.7f (min=%.5f) rel_rmse=%.5f (max=%.4f) "
                             "max_abs=%.6e (lim=%.3e) top1=%d vs %d\n",
                             tag, r, c, min_cos, rel_rmse, max_rel_rmse, mx, max_abs_lim, (int) gt, (int) rt);
            }
            CHECK(c > min_cos, "Ada sm_89 logit cosine below threshold");
            CHECK(rel_rmse < max_rel_rmse, "Ada sm_89 logit rel_rmse exceeded threshold");
            CHECK(mx < max_abs_lim, "Ada sm_89 logit max_abs exceeded threshold");
            if (require_top1) CHECK(gt == rt, "Ada sm_89 top-1 token mismatch");
        }
        std::printf("  [Ada %s] rows=%d cos=%.7f rel_rmse=%.4e max_abs=%.3e top1=%d/%d PASS\n",
                    tag, n_rows, worst_cos, worst_rr, worst_max, top1_ok, n_rows);
    };

    std::vector<int32_t> prompt64(64), prompt128(128), prompt20(20);
    for (int i = 0; i < 64; ++i) prompt64[(size_t) i] = (int32_t) ((i * 17 + 3) % (sp.n_vocab - 2) + 1);
    for (int i = 0; i < 128; ++i) prompt128[(size_t) i] = (int32_t) ((i * 19 + 5) % (sp.n_vocab - 2) + 1);
    for (int i = 0; i < 20; ++i) prompt20[(size_t) i] = (int32_t) ((i * 13 + 7) % (sp.n_vocab - 2) + 1);
    const int32_t dec_t1 = 41, dec_t2 = 73, dec_t3 = 109;
    int32_t win16_a[16], win16_b[16];
    for (int i = 0; i < 16; ++i) {
        win16_a[i] = (int32_t) ((i * 11 + 29) % (sp.n_vocab - 2) + 1);
        win16_b[i] = (int32_t) ((i * 23 + 61) % (sp.n_vocab - 2) + 1);
    }
    const int seqs2[2] = {0, 1};
    const int seqs4[4] = {0, 1, 2, 3};
    const int32_t st2_a[2] = {15, 57};
    const int32_t st2_b[2] = {89, 131};
    const int32_t st4_a[4] = {21, 63, 105, 147};
    const int32_t st4_b[4] = {33, 75, 117, 159};

    struct MuseAdaRun {
        std::vector<float> m1_eager, m1_det_eager, m1_det_g1;
        std::vector<float> m1_g1, m1_g2, m1_g3;
        std::vector<float> prefill128;
        std::vector<float> w4_r1, w4_r2, w8_r1, w8_r2, w16_r1, w16_r2;
        std::vector<float> step2_a, step2_b, step4_a, step4_b;
        int64_t graph_hits_m1 = 0;
        int64_t graph_hits_win = 0;
    };

    auto run_muse = [&](const std::string& model_path, bool expect_ada, int ov, MuseAdaRun& out) {
        nvfp4_ada::set_override(ov);

        Options opt;
        opt.model = model_path;
        opt.max_context = 512;
        opt.prompt_batch = 128;
        opt.batch = 4;
        opt.kv_format = KvFmt::kFp16;
        opt.window = 16;
        opt.draft = false;
        opt.graphs = true;

        auto eng = Engine::open(opt);
        auto* mg = dynamic_cast<MuseGlimmer*>(eng.get());
        CHECK(mg != nullptr, "Ada MuseGlimmer open failed");
        CHECK(mg->nvfp4_ada_dense_active() == expect_ada, "Ada nvfp4_ada_dense_active() state mismatch");

        // Prefill M=64 (read) + Decode M=1 CUDA Graph capture & replay
        eng->bind(0);
        eng->reset();
        CHECK(eng->read(prompt64.data(), 64), "Ada read(64) failed");
        eng->end_read();
        eng->eval(&dec_t1, 1, true);
        out.m1_g1 = read_logits(*eng);
        eng->eval(&dec_t2, 1, true);
        out.m1_g2 = read_logits(*eng);
        eng->eval(&dec_t3, 1, true);
        out.m1_g3 = read_logits(*eng);
        out.graph_hits_m1 = eng->stats().graph_hits;

        // Prefill M=128 (read, triggers 128x64 Ada TC tile)
        eng->bind(0);
        eng->reset();
        CHECK(eng->read(prompt128.data(), 128), "Ada read(128) failed");
        eng->end_read();
        eng->eval(&dec_t1, 1, true);
        out.prefill128 = read_logits(*eng);

        // Window verify M=4 (GEMV boundary), M=8 & M=16 (64x16 TC tile), capture + replay
        auto run_win = [&](int t, std::vector<float>& r1, std::vector<float>& r2) {
            eng->bind(0);
            eng->reset();
            CHECK(eng->read(prompt20.data(), 20), "Ada win read(20) failed");
            eng->end_read();
            eng->window(win16_a, t);
            r1.clear();
            for (int i = 0; i < t; ++i) {
                const auto li = read_logits_of(*eng, i);
                r1.insert(r1.end(), li.begin(), li.end());
            }
            eng->keep(2);
            eng->window(win16_b, t);
            r2.clear();
            for (int i = 0; i < t; ++i) {
                const auto li = read_logits_of(*eng, i);
                r2.insert(r2.end(), li.begin(), li.end());
            }
            eng->keep(1);
        };
        run_win(4, out.w4_r1, out.w4_r2);
        run_win(8, out.w8_r1, out.w8_r2);
        run_win(16, out.w16_r1, out.w16_r2);
        out.graph_hits_win = eng->stats().graph_hits;

        // Batch step() across 2 sequences (M=2) and 4 sequences (M=4), capture + replay
        eng->bind(0);
        eng->reset();
        CHECK(eng->read(prompt20.data(), 20), "Ada step read(20) failed");
        eng->end_read();
        eng->copy_seq_many(0, {1, 2, 3});
        auto collect_step = [&](const int* sq, const int32_t* tk, int m, std::vector<float>& dst) {
            eng->step(sq, tk, m);
            dst.clear();
            for (int i = 0; i < m; ++i) {
                const auto li = read_logits_of(*eng, i);
                dst.insert(dst.end(), li.begin(), li.end());
            }
        };
        collect_step(seqs2, st2_a, 2, out.step2_a);
        collect_step(seqs2, st2_b, 2, out.step2_b);
        collect_step(seqs4, st4_a, 4, out.step4_a);
        collect_step(seqs4, st4_b, 4, out.step4_b);

        // Deterministic M=4 prefill (zero split-K atomicAdd) -> M=1 CUDA Graph vs eager must be 0-ULP (<1e-6).
        eng->bind(0);
        eng->reset();
        CHECK(eng->read(prompt64.data(), 4), "Ada det read(4) failed");
        eng->end_read();
        eng->eval(&dec_t1, 1, true);
        out.m1_det_g1 = read_logits(*eng);

        // Eager M=1 decode (opt.graphs = false)
        Options opt_e = opt;
        opt_e.graphs = false;
        opt_e.batch = 0;
        auto eng_e = Engine::open(opt_e);
        auto* mg_e = dynamic_cast<MuseGlimmer*>(eng_e.get());
        CHECK(mg_e != nullptr && mg_e->nvfp4_ada_dense_active() == expect_ada,
              "Ada eager MuseGlimmer state mismatch");
        eng_e->bind(0);
        eng_e->reset();
        CHECK(eng_e->read(prompt64.data(), 64), "Ada eager read(64) failed");
        eng_e->end_read();
        eng_e->eval(&dec_t1, 1, true);
        out.m1_eager = read_logits(*eng_e);
        eng_e->bind(0);
        eng_e->reset();
        CHECK(eng_e->read(prompt64.data(), 4), "Ada det eager read(4) failed");
        eng_e->end_read();
        eng_e->eval(&dec_t1, 1, true);
        out.m1_det_eager = read_logits(*eng_e);
    };

    // 3. Three-way parity: Exact FP32 ref vs NVFP4 override(0) (Q8_1) vs NVFP4 override(1) (Ada W4A16 TC).
    MuseAdaRun ref_run, base_run, ada_run;
    run_muse(gguf_fp32_ref, /*expect_ada=*/false, /*ov=*/0, ref_run);
    run_muse(gguf_nv4, /*expect_ada=*/false, /*ov=*/0, base_run);
    run_muse(gguf_nv4, /*expect_ada=*/true, /*ov=*/1, ada_run);

    CHECK(ada_run.graph_hits_m1 > 0, "Ada M=1 decode must hit captured CUDA Graph (graph_hits > 0)");
    CHECK(ada_run.graph_hits_win > ada_run.graph_hits_m1,
          "Ada window verify must hit captured CUDA Graph");
    const float d_ada_det_ge = max_abs_diff_f32(ada_run.m1_det_eager, ada_run.m1_det_g1);
    const float d_ada_ge = max_abs_diff_f32(ada_run.m1_eager, ada_run.m1_g1);
    CHECK(d_ada_det_ge < 1e-6f, "Ada M=1 CUDA Graph must match Ada M=1 eager bit-tight after deterministic read(4)");
    // read(64) uses split-K FP32 atomicAdd before FP16 KV store (up to 1 FP16 KV ULP tie flip).
    CHECK(d_ada_ge < 2e-3f, "Ada M=1 CUDA Graph after split-K read(64) diverged from eager");
    std::printf("  [Ada M=1 Graph vs eager] det_read4_diff=%.3e splitk_read64_diff=%.3e PASS\n",
                d_ada_det_ge, d_ada_ge);

    auto check_pair = [&](const std::vector<float>& got, const std::vector<float>& ref_fp32,
                          const std::vector<float>& base_q8, int rows, const char* name) {
        const std::string tag_fp32 = std::string(name) + " vs FP32_ref";
        const std::string tag_q8 = std::string(name) + " vs Q8_1_base";
        check_logits(got, ref_fp32, rows, sp.n_vocab, 0.99995, 0.015, 5e-3f, tag_fp32.c_str(), /*require_top1=*/true);
        check_logits(got, base_q8, rows, sp.n_vocab, 0.999, 0.025, 5e-2f, tag_q8.c_str(), /*require_top1=*/false);
    };
    check_pair(ada_run.m1_eager, ref_run.m1_eager, base_run.m1_eager, 1, "prefill64+M1_eager");
    check_pair(ada_run.m1_g1, ref_run.m1_g1, base_run.m1_g1, 1, "prefill64+M1_graph1");
    check_pair(ada_run.m1_g2, ref_run.m1_g2, base_run.m1_g2, 1, "prefill64+M1_graph2");
    check_pair(ada_run.m1_g3, ref_run.m1_g3, base_run.m1_g3, 1, "prefill64+M1_graph3");
    check_pair(ada_run.prefill128, ref_run.prefill128, base_run.prefill128, 1, "prefill128_tc128x64");
    check_pair(ada_run.w4_r1, ref_run.w4_r1, base_run.w4_r1, 4, "window_M4_r1");
    check_pair(ada_run.w4_r2, ref_run.w4_r2, base_run.w4_r2, 4, "window_M4_r2_graph");
    check_pair(ada_run.w8_r1, ref_run.w8_r1, base_run.w8_r1, 8, "window_M8_r1");
    check_pair(ada_run.w8_r2, ref_run.w8_r2, base_run.w8_r2, 8, "window_M8_r2_graph");
    check_pair(ada_run.w16_r1, ref_run.w16_r1, base_run.w16_r1, 16, "window_M16_r1");
    check_pair(ada_run.w16_r2, ref_run.w16_r2, base_run.w16_r2, 16, "window_M16_r2_graph");
    check_pair(ada_run.step2_a, ref_run.step2_a, base_run.step2_a, 2, "step_M2_r1");
    check_pair(ada_run.step2_b, ref_run.step2_b, base_run.step2_b, 2, "step_M2_r2_graph");
    check_pair(ada_run.step4_a, ref_run.step4_a, base_run.step4_a, 4, "step_M4_r1");
    check_pair(ada_run.step4_b, ref_run.step4_b, base_run.step4_b, 4, "step_M4_r2_graph");

    // 4. DFlash2 bind_head(type=40) + non-tautological bind_head_gemm_fn (solo + batch_slots CUDA Graph,
    //    hit-count checks, false-return fallback bit-exactness, rebind clearing, and E2E MuseGlimmer::on_loaded).
    {
        constexpr int H = 512;
        constexpr int V = 256;
        constexpr int B = 16;
        constexpr int ND = B - 1;
        const std::vector<int> taps = {0, 1};
        const int tap_n = (int) taps.size() * H;
        const std::string df2_dir = join_path(tmp, "ada_sm89_df2_bf16");
        build_synthetic_df2_dir(df2_dir, H, V, B, taps, 44001u, nullptr,
                                /*num_heads=*/4, /*num_kv_heads=*/2, /*inter=*/512, /*grp=*/32,
                                /*sliding_window=*/128);

        const float tok_sc = 0.00111f;
        const float head_sc = 0.00137f;
        const auto h_emb = make_weights((size_t) V * H, 44101u, 0.30f);
        const auto h_hd = make_weights((size_t) V * H, 44102u, 0.12f);
        std::vector<uint8_t> g_emb, g_hd, tf, ts;
        std::vector<float> dq_emb, dq_hd;
        pack_nvfp4(h_emb, V, H, tok_sc, g_emb, tf, ts, dq_emb);
        pack_nvfp4(h_hd, V, H, head_sc, g_hd, tf, ts, dq_hd);

        void *d_emb = nullptr, *d_head = nullptr, *d_head_f32 = nullptr;
        float *d_pfx = nullptr, *d_s0 = nullptr, *d_s1 = nullptr;
        const auto h_pfx = make_weights((size_t) 16 * tap_n, 44201u, 0.2f);
        const auto h_n1 = make_weights((size_t) 4 * tap_n, 44202u, 0.2f);
        const auto h_n2 = make_weights((size_t) 2 * tap_n, 44203u, 0.2f);
        const auto h_s0 = make_weights((size_t) 4 * tap_n, 44204u, 0.2f);
        const auto h_s1 = make_weights((size_t) 4 * tap_n, 44205u, 0.2f);
        const size_t emb_row_b = (size_t) (H / 64) * 36u;

        CHECK(cudaMalloc(&d_emb, g_emb.size()) == cudaSuccess &&
                  cudaMalloc(&d_head, g_hd.size()) == cudaSuccess &&
                  cudaMalloc(&d_head_f32, dq_hd.size() * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&d_pfx, h_pfx.size() * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&d_s0, h_s0.size() * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&d_s1, h_s1.size() * sizeof(float)) == cudaSuccess,
              "Ada DF2 cudaMalloc");
        CHECK(h2d_sync(d_emb, g_emb.data(), g_emb.size()) &&
                  h2d_sync(d_head, g_hd.data(), g_hd.size()) &&
                  h2d_sync(d_head_f32, dq_hd.data(), dq_hd.size() * sizeof(float)) &&
                  h2d_sync(d_pfx, h_pfx.data(), h_pfx.size() * sizeof(float)) &&
                  h2d_sync(d_s0, h_s0.data(), h_s0.size() * sizeof(float)) &&
                  h2d_sync(d_s1, h_s1.data(), h_s1.size() * sizeof(float)),
              "Ada DF2 H2D");

        struct Df2AdaRun {
            int32_t solo_tok1[ND] = {}, solo_tok2[ND] = {};
            float solo_pr1[ND] = {}, solo_pr2[ND] = {};
            std::vector<int32_t> top_tok1;
            std::vector<float> top_val1;
            int32_t batch_tok1[2][ND] = {}, batch_tok2[2][ND] = {};
            float batch_pr1[2][ND] = {}, batch_pr2[2][ND] = {};
            size_t batch_graphs_r1 = 0;
            size_t batch_graphs_r2 = 0;
            int64_t batch_hits = 0;
            int solo_cb_calls = 0;
            int solo_cb_hits = 0;
            int batch_cb_calls = 0;
            int batch_cb_hits = 0;
        };

        enum class Df2Mode { kFp32Ref, kNv4NoCb, kNv4AdaCb, kNv4FalseCb };
        auto run_df2 = [&](Df2Mode mode, Df2AdaRun& out, bool test_rebind_clear = false) {
            nvfp4_ada::set_override(mode == Df2Mode::kNv4AdaCb ? 1 : 0);
            DFlash2Drafter df;
            DFlash2Drafter::LoadOptions lopt;
            lopt.quant = DFlash2Drafter::WeightQuant::kBF16;
            lopt.target_n_layer = 2;
            lopt.target_n_embd = H;
            lopt.target_n_vocab = V;
            std::string err;
            CHECK(df.load(df2_dir, 0, err, lopt), ("Ada DF2 load failed: " + err).c_str());
            CHECK(df.bind_embed_fn(
                      [d_emb, emb_row_b, tok_sc, V, H](const int32_t* tok_dev, int n, float* out_dev, void* stream) {
                          cuda_embed_gather(d_emb, 40u, emb_row_b, (uint64_t) V, tok_dev, out_dev, H, 1, n, tok_sc,
                                            stream);
                      },
                      err),
                  ("Ada DF2 bind_embed_fn failed: " + err).c_str());
            if (mode == Df2Mode::kFp32Ref) {
                CHECK(df.bind_head(d_head_f32, 0u, V, {}, err, 1.0f),
                      ("Ada DF2 bind_head(F32) failed: " + err).c_str());
            } else {
                CHECK(df.bind_head(d_head, 40u, V, {}, err, head_sc),
                      ("Ada DF2 bind_head(40) failed: " + err).c_str());
            }

            int calls = 0;
            int hits = 0;
            if (mode == Df2Mode::kNv4AdaCb) {
                df.bind_head_gemm_fn([&calls, &hits](const void* hw, float hs, const float* x, float* y,
                                                     int M, int N, int K, void* st, void* scratch,
                                                     size_t scratch_bytes) -> bool {
                    ++calls;
                    const bool ok = nvfp4_ada::dense_gemm_f32(hw, hs, x, y, M, N, K, st, scratch, scratch_bytes);
                    if (ok) ++hits;
                    return ok;
                });
            } else if (mode == Df2Mode::kNv4FalseCb) {
                df.bind_head_gemm_fn([&calls](const void*, float, const float*, float*,
                                              int, int, int, void*, void*, size_t) -> bool {
                    ++calls;
                    return false;
                });
            }

            // Solo CUDA Graph capture & replay
            calls = 0;
            hits = 0;
            CHECK(df.prepare(df.landing(), err), ("Ada DF2 prepare failed: " + err).c_str());
            out.solo_cb_calls = calls;
            out.solo_cb_hits = hits;

            CHECK(df.context(d_pfx, 16, 0, err), ("Ada DF2 solo context failed: " + err).c_str());
            CHECK(h2d_sync(df.landing(), h_n1.data(), h_n1.size() * sizeof(float)), "Ada DF2 landing1");
            CHECK(df.draft(df.landing(), 4, 16, 17, out.solo_tok1, out.solo_pr1, err),
                  ("Ada DF2 solo draft1 failed: " + err).c_str());
            CHECK(df.debug_topk(out.top_tok1, out.top_val1, err), ("Ada DF2 debug_topk failed: " + err).c_str());
            CHECK(h2d_sync(df.landing(), h_n2.data(), h_n2.size() * sizeof(float)), "Ada DF2 landing2");
            CHECK(df.draft(df.landing(), 2, 20, 23, out.solo_tok2, out.solo_pr2, err),
                  ("Ada DF2 solo draft2 failed: " + err).c_str());

            // Batch draft_slots() CUDA Graph capture + replay (same total_ctx=4 across both rounds)
            calls = 0;
            hits = 0;
            df.reset_slot(0);
            df.reset_slot(1);
            CHECK(df.context_slot(0, d_pfx, 16, 0, err) && df.context_slot(1, d_pfx, 16, 0, err),
                  "Ada DF2 batch context_slot");
            DFlash2Drafter::BatchSlotItem items[2];
            items[0] = {0, d_s0, 2, 16, 31, out.batch_tok1[0], out.batch_pr1[0], false};
            items[1] = {1, d_s1, 2, 16, 47, out.batch_tok1[1], out.batch_pr1[1], false};
            CHECK(df.draft_slots(items, 2, ND, err), ("Ada DF2 draft_slots r1 failed: " + err).c_str());
            out.batch_cb_calls = calls;
            out.batch_cb_hits = hits;
            out.batch_graphs_r1 = df.debug_batch_slot_graph_count();

            items[0] = {0, d_s0 + (size_t) 2 * tap_n, 2, 18, 53, out.batch_tok2[0], out.batch_pr2[0], false};
            items[1] = {1, d_s1 + (size_t) 2 * tap_n, 2, 18, 67, out.batch_tok2[1], out.batch_pr2[1], false};
            CHECK(df.draft_slots(items, 2, ND, err), ("Ada DF2 draft_slots r2 failed: " + err).c_str());
            out.batch_graphs_r2 = df.debug_batch_slot_graph_count();
            out.batch_hits = df.batch_slot_graph_hits;

            // Verify subsequent bind_head() clears head_gemm_fn cleanly.
            if (test_rebind_clear) {
                CHECK(df.bind_head(d_head, 40u, V, {}, err, head_sc),
                      ("Ada DF2 rebind bind_head(40) failed: " + err).c_str());
                const int calls_before = calls;
                CHECK(df.prepare(df.landing(), err), "Ada DF2 rebind prepare failed");
                df.reset();
                CHECK(df.context(d_pfx, 16, 0, err), "Ada DF2 rebind context failed");
                CHECK(h2d_sync(df.landing(), h_n1.data(), h_n1.size() * sizeof(float)), "Ada DF2 rebind landing");
                int32_t tmp_tok[ND] = {};
                float tmp_pr[ND] = {};
                CHECK(df.draft(df.landing(), 4, 16, 17, tmp_tok, tmp_pr, err), "Ada DF2 rebind draft failed");
                df.reset_slot(0);
                df.reset_slot(1);
                CHECK(df.context_slot(0, d_pfx, 16, 0, err) && df.context_slot(1, d_pfx, 16, 0, err),
                      "Ada DF2 rebind context_slot");
                int32_t bt[2][ND] = {};
                float bp[2][ND] = {};
                items[0] = {0, d_s0, 2, 16, 31, bt[0], bp[0], false};
                items[1] = {1, d_s1, 2, 16, 47, bt[1], bp[1], false};
                CHECK(df.draft_slots(items, 2, ND, err), "Ada DF2 rebind draft_slots failed");
                CHECK(calls == calls_before,
                      "Ada DF2 subsequent bind_head() must clear head_gemm_fn so old callback is never called");
            }
        };

        Df2AdaRun ref_df2, base_df2, ada_df2, fb_df2;
        run_df2(Df2Mode::kFp32Ref, ref_df2);
        run_df2(Df2Mode::kNv4NoCb, base_df2);
        run_df2(Df2Mode::kNv4AdaCb, ada_df2);
        run_df2(Df2Mode::kNv4FalseCb, fb_df2, /*test_rebind_clear=*/true);

        CHECK(ada_df2.solo_cb_hits >= 1 && ada_df2.batch_cb_hits >= 1,
              "Ada DF2 head_gemm_fn must report hits >= 1 for both solo and batch graph captures");
        CHECK(ada_df2.batch_graphs_r1 >= 1 && ada_df2.batch_graphs_r2 == ada_df2.batch_graphs_r1 &&
                  ada_df2.batch_hits >= 1,
              "Ada DF2 draft_slots() must capture and replay cached CUDA Graph");
        CHECK(fb_df2.solo_cb_calls >= 1 && fb_df2.batch_cb_calls >= 1,
              "Ada DF2 false-returning head_gemm_fn must be invoked during solo and batch captures");

        // False-returning callback must match no-callback baseline bit-for-bit (head_scale applied once).
        float fb_max = max_abs_diff_f32(fb_df2.top_val1, base_df2.top_val1);
        CHECK(fb_df2.top_tok1 == base_df2.top_tok1, "Ada DF2 fallback top_tok mismatch vs no-callback baseline");
        for (int j = 0; j < ND; ++j) {
            CHECK(fb_df2.solo_tok1[j] == base_df2.solo_tok1[j] && fb_df2.solo_tok2[j] == base_df2.solo_tok2[j],
                  "Ada DF2 fallback solo draft token mismatch vs no-callback baseline");
            fb_max = std::max(fb_max, std::fabs(fb_df2.solo_pr1[j] - base_df2.solo_pr1[j]));
            fb_max = std::max(fb_max, std::fabs(fb_df2.solo_pr2[j] - base_df2.solo_pr2[j]));
            for (int s = 0; s < 2; ++s) {
                CHECK(fb_df2.batch_tok1[s][j] == base_df2.batch_tok1[s][j] &&
                          fb_df2.batch_tok2[s][j] == base_df2.batch_tok2[s][j],
                      "Ada DF2 fallback batch draft token mismatch vs no-callback baseline");
                fb_max = std::max(fb_max, std::fabs(fb_df2.batch_pr1[s][j] - base_df2.batch_pr1[s][j]));
                fb_max = std::max(fb_max, std::fabs(fb_df2.batch_pr2[s][j] - base_df2.batch_pr2[s][j]));
            }
        }
        CHECK(fb_max == 0.0f, "Ada DF2 false-returning head_gemm_fn must match no-callback baseline bit-exact (0.0)");

        // Compare Ada DF2 vs exact FP32 head ref AND vs Q8_1 no-callback baseline.
        std::vector<float> ada_top1_v(ND), ref_top1_v(ND), base_top1_v(ND);
        float max_pr_ref = 0.0f, max_pr_base = 0.0f;
        for (int j = 0; j < ND; ++j) {
            CHECK(ada_df2.solo_tok1[j] == ref_df2.solo_tok1[j] && ada_df2.solo_tok2[j] == ref_df2.solo_tok2[j],
                  "Ada DF2 solo draft token mismatch vs FP32 head ref");
            CHECK(ada_df2.solo_tok1[j] == base_df2.solo_tok1[j] && ada_df2.solo_tok2[j] == base_df2.solo_tok2[j],
                  "Ada DF2 solo draft token mismatch vs Q8_1 base");
            CHECK(ada_df2.top_tok1[(size_t) j * DFlash2Drafter::kTopK] ==
                      ref_df2.top_tok1[(size_t) j * DFlash2Drafter::kTopK],
                  "Ada DF2 solo top-1 head token mismatch vs FP32 head ref");
            ada_top1_v[(size_t) j] = ada_df2.top_val1[(size_t) j * DFlash2Drafter::kTopK];
            ref_top1_v[(size_t) j] = ref_df2.top_val1[(size_t) j * DFlash2Drafter::kTopK];
            base_top1_v[(size_t) j] = base_df2.top_val1[(size_t) j * DFlash2Drafter::kTopK];
            max_pr_ref = std::max(max_pr_ref, std::fabs(ada_df2.solo_pr1[j] - ref_df2.solo_pr1[j]));
            max_pr_ref = std::max(max_pr_ref, std::fabs(ada_df2.solo_pr2[j] - ref_df2.solo_pr2[j]));
            max_pr_base = std::max(max_pr_base, std::fabs(ada_df2.solo_pr1[j] - base_df2.solo_pr1[j]));
            max_pr_base = std::max(max_pr_base, std::fabs(ada_df2.solo_pr2[j] - base_df2.solo_pr2[j]));
            for (int s = 0; s < 2; ++s) {
                CHECK(ada_df2.batch_tok1[s][j] == ref_df2.batch_tok1[s][j] &&
                          ada_df2.batch_tok2[s][j] == ref_df2.batch_tok2[s][j],
                      "Ada DF2 batch draft token mismatch vs FP32 head ref");
                CHECK(ada_df2.batch_tok1[s][j] == base_df2.batch_tok1[s][j] &&
                          ada_df2.batch_tok2[s][j] == base_df2.batch_tok2[s][j],
                      "Ada DF2 batch draft token mismatch vs Q8_1 base");
                max_pr_ref = std::max(max_pr_ref, std::fabs(ada_df2.batch_pr1[s][j] - ref_df2.batch_pr1[s][j]));
                max_pr_ref = std::max(max_pr_ref, std::fabs(ada_df2.batch_pr2[s][j] - ref_df2.batch_pr2[s][j]));
                max_pr_base = std::max(max_pr_base, std::fabs(ada_df2.batch_pr1[s][j] - base_df2.batch_pr1[s][j]));
                max_pr_base = std::max(max_pr_base, std::fabs(ada_df2.batch_pr2[s][j] - base_df2.batch_pr2[s][j]));
            }
        }
        float top1_mx_ref = 0.0f, top1_mx_base = 0.0f;
        double top1_rr_ref = 0.0, top1_rr_base = 0.0;
        const double top1_cos_ref = cos_and_stats(ada_top1_v, ref_top1_v, top1_mx_ref, top1_rr_ref);
        const double top1_cos_base = cos_and_stats(ada_top1_v, base_top1_v, top1_mx_base, top1_rr_base);
        CHECK(top1_cos_ref > 0.99995 && top1_mx_ref < 5e-3f && max_pr_ref < 5e-3f,
              "Ada DF2 solo/batch parity vs exact FP32 head ref diverged");
        CHECK(top1_cos_base > 0.999 && top1_mx_base < 5e-2f && max_pr_base < 5e-2f,
              "Ada DF2 solo/batch parity vs Q8_1 head base diverged");
        std::printf("  [Ada DF2 head_gemm_fn solo+batch Graph + fallback+rebind] cb_hits=(%d,%d) "
                    "vs_fp32=(cos=%.7f mx=%.3e pr=%.3e) vs_q8=(cos=%.6f mx=%.3e) fb_diff=%.1e PASS\n",
                    ada_df2.solo_cb_hits, ada_df2.batch_cb_hits, top1_cos_ref, top1_mx_ref, max_pr_ref,
                    top1_cos_base, top1_mx_base, fb_max);

        cudaFree(d_emb);
        cudaFree(d_head);
        cudaFree(d_head_f32);
        cudaFree(d_pfx);
        cudaFree(d_s0);
        cudaFree(d_s1);

        // End-to-end MuseGlimmer::on_loaded() Ada NVFP4 DFlash2 wiring with H=512 NVFP4 GGUF + FP32 ref.
        MuseSpec sp512;
        sp512.n_layer = 2;
        sp512.n_embd = H;
        sp512.n_ff = 512;
        sp512.n_head = 4;
        sp512.n_kv = 2;
        sp512.head_dim = 128;
        sp512.n_rot = 128;
        sp512.n_vocab = V;
        sp512.window = 16;
        sp512.swa_pattern = {1, 0};
        const MuseWeights w512 = generate_muse_weights(sp512, 44501u);
        MuseWeights deq_w512;
        const std::string gguf512 = join_path(tmp, "muse_ada_sm89_h512_nvfp4.gguf");
        const std::string gguf512_ref = join_path(tmp, "muse_ada_sm89_h512_fp32_ref.gguf");
        write_synthetic_nvfp4_muse_gguf(gguf512, sp512, w512, tok_sc, head_sc, /*with_ffn_in_scale=*/false, &deq_w512);
        write_muse_gguf(gguf512_ref, deq_w512);

        auto run_e2e_df2 = [&](const std::string& path, bool expect_ada, int ov,
                               std::vector<int32_t>& out_toks, std::vector<float>& out_probs,
                               bool mutate_override_after_open = false) {
            nvfp4_ada::set_override(ov);
            Options o;
            o.model = path;
            o.max_context = 512;
            o.prompt_batch = 128;
            o.batch = 0;
            o.kv_format = KvFmt::kFp16;
            o.draft = true;
            o.window = 16;
            o.draft_model = df2_dir;
            o.graphs = true;
            auto e = Engine::open(o);
            auto* mg = dynamic_cast<MuseGlimmer*>(e.get());
            CHECK(mg != nullptr && mg->nvfp4_ada_dense_active() == expect_ada && mg->dflash2_drafter() != nullptr,
                  "Ada E2E Muse+DF2 open mismatch");
            if (mutate_override_after_open) {
                nvfp4_ada::set_override(0);
                CHECK(mg->nvfp4_ada_dense_active(),
                      "Ada E2E Muse+DF2 must stay latched after post-open override(0)");
            }
            e->bind(0);
            e->reset();
            CHECK(e->read(prompt20.data(), 20), "Ada E2E Muse+DF2 read failed");
            e->end_read();
            e->eval(&dec_t1, 1, true);
            float p0 = 0.0f;
            const int32_t d0 = e->draft(dec_t2, 0, &p0);
            const int nb = e->block_drafts();
            CHECK(nb >= 1, "Ada E2E Muse+DF2 produced no drafts");
            out_toks.resize((size_t) nb);
            out_probs.resize((size_t) nb);
            out_toks[0] = d0;
            out_probs[0] = p0;
            for (int j = 1; j < nb; ++j) {
                out_toks[(size_t) j] = e->block_token(j);
                out_probs[(size_t) j] = e->block_prob(j);
            }
        };
        std::vector<int32_t> e2e_ref_t, e2e_base_t, e2e_ada_t;
        std::vector<float> e2e_ref_p, e2e_base_p, e2e_ada_p;
        // Disable 2-bit shortlist head screen on the FP32 (type=0) exact ref so all 3 arms compute exact full-vocab top-16.
        struct ScreenGuard {
            ScreenGuard() { set_draft_head_screen_for_test(0); }
            ~ScreenGuard() { set_draft_head_screen_for_test(-1); }
        } screen_guard;
        run_e2e_df2(gguf512_ref, /*expect_ada=*/false, /*ov=*/0, e2e_ref_t, e2e_ref_p);
        run_e2e_df2(gguf512, /*expect_ada=*/false, /*ov=*/0, e2e_base_t, e2e_base_p);
        run_e2e_df2(gguf512, /*expect_ada=*/true, /*ov=*/1, e2e_ada_t, e2e_ada_p, /*mutate_override_after_open=*/true);
        const float pr_vs_fp32 = max_abs_diff_f32(e2e_ada_p, e2e_ref_p);
        const float pr_vs_q8 = max_abs_diff_f32(e2e_ada_p, e2e_base_p);
        std::printf("  [Ada E2E MuseGlimmer + DFlash2 on_loaded latched] drafts=%zu pr_vs_fp32=%.3e pr_vs_q8=%.3e\n",
                    e2e_ada_t.size(), pr_vs_fp32, pr_vs_q8);
        CHECK(e2e_ada_t == e2e_ref_t, "Ada E2E Muse+DF2 draft token mismatch vs exact FP32 ref");
        // DFlash2 itself runs Q4_0 weights + INT8 activation quantization on the tapped hidden states.
        CHECK(pr_vs_fp32 < 2.5e-2f, "Ada E2E Muse+DF2 draft prob diverged vs exact FP32 ref");
        CHECK(pr_vs_q8 < 5e-2f, "Ada E2E Muse+DF2 draft prob diverged vs Q8_1 base");
    }

    // 5a. Mixed-quant FFN + Attn regression test (P0: guards against try_dense_ffn_fused_muse stale h_ corruption).
    //     Layer 0: Q4_K (wq, wk, ffn_gate, ffn_up) + NVFP4 (wv, wgate, wo, ffn_down with w_scale != 1).
    //     Layer 1: NVFP4 (wq, wk, wv, wgate, wo, ffn_gate) + Q4_K (ffn_up, ffn_down).
    {
        const std::string gguf_mixed = join_path(tmp, "muse_ada_sm89_mixed_q4k_nvfp4.gguf");
        const MuseWeights wm = generate_muse_weights(sp, 46001u);
        {
            const std::string pre = sp.arch + ".";
            MiniGguf g;
            g.add_str("general.architecture", sp.arch);
            g.add_u32(pre + "block_count", (uint32_t) sp.n_layer);
            g.add_u32(pre + "context_length", 512u);
            g.add_u32(pre + "embedding_length", (uint32_t) sp.n_embd);
            g.add_u32(pre + "feed_forward_length", (uint32_t) sp.n_ff);
            g.add_u32(pre + "vocab_size", (uint32_t) sp.n_vocab);
            g.add_u32(pre + "attention.head_count", (uint32_t) sp.n_head);
            g.add_u32(pre + "attention.head_count_kv", (uint32_t) sp.n_kv);
            g.add_u32(pre + "attention.key_length", (uint32_t) sp.head_dim);
            g.add_u32(pre + "attention.value_length", (uint32_t) sp.head_dim);
            g.add_f32(pre + "attention.layer_norm_rms_epsilon", sp.rms_eps);
            g.add_u32(pre + "attention.sliding_window", (uint32_t) sp.window);
            g.add_bool_arr(pre + "attention.sliding_window_pattern", sp.swa_pattern);
            g.add_u32(pre + "rope.dimension_count", (uint32_t) sp.n_rot);
            g.add_f32(pre + "rope.freq_base", sp.freq_base);
            g.add_f32(pre + "logit_scale", sp.logit_scale);
            g.add_f32(pre + "final_logit_softcapping", sp.softcap);

            auto add_nv4 = [&](const std::string& base, int n_in, int n_out, const std::vector<float>& vals,
                               float ws) {
                std::vector<uint8_t> raw, tf, ts;
                std::vector<float> dq;
                pack_nvfp4(vals, n_out, n_in, ws, raw, tf, ts, dq);
                g.add_raw_tensor(base + ".weight", {(uint64_t) n_in, (uint64_t) n_out}, 40u, std::move(raw));
                g.add_f32_tensor(base + ".scale", {1u}, {ws});
            };
            auto add_q4k = [&](const std::string& base, int n_in, int n_out, const std::vector<float>& vals) {
                g.add_q4_k_tensor(base + ".weight", {(uint64_t) n_in, (uint64_t) n_out}, vals);
            };

            g.add_f32_tensor("token_embd.weight", {(uint64_t) sp.n_embd, (uint64_t) sp.n_vocab}, wm.tok_embd);
            g.add_f32_tensor("output_norm.weight", {(uint64_t) sp.n_embd}, wm.out_norm);
            add_nv4("output", sp.n_embd, sp.n_vocab, wm.output, 0.00137f);

            const int q_dim = sp.n_head * sp.head_dim;
            const int kv_dim = sp.n_kv * sp.head_dim;
            for (int il = 0; il < sp.n_layer; ++il) {
                const auto& L = wm.layers[(size_t) il];
                const std::string p = "blk." + std::to_string(il) + ".";
                g.add_f32_tensor(p + "attn_norm.weight", {(uint64_t) sp.n_embd}, L.attn_norm);
                g.add_f32_tensor(p + "post_attention_norm.weight", {(uint64_t) sp.n_embd}, L.post_attn);
                g.add_f32_tensor(p + "ffn_norm.weight", {(uint64_t) sp.n_embd}, L.ffn_norm);
                g.add_f32_tensor(p + "post_ffw_norm.weight", {(uint64_t) sp.n_embd}, L.post_ffn);
                g.add_f32_tensor(p + "attn_q_norm.weight", {(uint64_t) sp.head_dim}, L.q_norm);
                g.add_f32_tensor(p + "attn_k_norm.weight", {(uint64_t) sp.head_dim}, L.k_norm);
                if (il == 0) {
                    add_q4k(p + "attn_q", sp.n_embd, q_dim, L.wq);
                    add_q4k(p + "attn_k", sp.n_embd, kv_dim, L.wk);
                    add_nv4(p + "attn_v", sp.n_embd, kv_dim, L.wv, 0.00127f);
                    add_nv4(p + "attn_gate", sp.n_embd, q_dim, L.wgate, 0.00129f);
                    add_nv4(p + "attn_output", q_dim, sp.n_embd, L.wo, 0.00133f);
                    add_q4k(p + "ffn_gate", sp.n_embd, sp.n_ff, L.ffn_gate);
                    add_q4k(p + "ffn_up", sp.n_embd, sp.n_ff, L.ffn_up);
                    add_nv4(p + "ffn_down", sp.n_ff, sp.n_embd, L.ffn_down, 0.00143f);
                } else {
                    add_nv4(p + "attn_q", sp.n_embd, q_dim, L.wq, 0.00123f);
                    add_nv4(p + "attn_k", sp.n_embd, kv_dim, L.wk, 0.00125f);
                    add_nv4(p + "attn_v", sp.n_embd, kv_dim, L.wv, 0.00127f);
                    add_nv4(p + "attn_gate", sp.n_embd, q_dim, L.wgate, 0.00129f);
                    add_nv4(p + "attn_output", q_dim, sp.n_embd, L.wo, 0.00131f);
                    add_nv4(p + "ffn_gate", sp.n_embd, sp.n_ff, L.ffn_gate, 0.00157f);
                    add_q4k(p + "ffn_up", sp.n_embd, sp.n_ff, L.ffn_up);
                    add_q4k(p + "ffn_down", sp.n_ff, sp.n_embd, L.ffn_down);
                }
            }
            g.write(gguf_mixed);
        }

        auto run_mixed = [&](bool ada_on, std::vector<float>& out_m1, std::vector<float>& out_m1_b,
                             std::vector<float>& out_w8, std::vector<float>& out_p64) {
            nvfp4_ada::set_override(ada_on ? 1 : 0);
            Options o;
            o.model = gguf_mixed;
            o.max_context = 512;
            o.prompt_batch = 128;
            o.batch = 0;
            o.kv_format = KvFmt::kFp16;
            o.window = 16;
            o.draft = false;
            o.graphs = true;
            auto e = Engine::open(o);
            auto* mg = dynamic_cast<MuseGlimmer*>(e.get());
            CHECK(mg != nullptr && mg->nvfp4_ada_dense_active() == ada_on,
                  "Ada mixed-quant nvfp4_ada_dense_active mismatch");

            // n=1 decode (triggers try_dense_ffn_fused_muse path + graph replay)
            e->bind(0);
            e->reset();
            CHECK(e->read(prompt20.data(), 20), "Ada mixed read(20)");
            e->end_read();
            e->eval(&dec_t1, 1, true);
            out_m1 = read_logits(*e);
            e->eval(&dec_t2, 1, true);
            out_m1_b = read_logits(*e);

            // n=8 window
            e->bind(0);
            e->reset();
            CHECK(e->read(prompt20.data(), 20), "Ada mixed win read(20)");
            e->end_read();
            e->window(win16_a, 8);
            out_w8.clear();
            for (int i = 0; i < 8; ++i) {
                const auto li = read_logits_of(*e, i);
                out_w8.insert(out_w8.end(), li.begin(), li.end());
            }
            e->keep(1);

            // n=64 prefill
            e->bind(0);
            e->reset();
            CHECK(e->read(prompt64.data(), 64), "Ada mixed read(64)");
            e->end_read();
            e->eval(&dec_t1, 1, true);
            out_p64 = read_logits(*e);
        };

        std::vector<float> mb_m1, mb_m1b, mb_w8, mb_p64;
        std::vector<float> ma_m1, ma_m1b, ma_w8, ma_p64;
        run_mixed(/*ada_on=*/false, mb_m1, mb_m1b, mb_w8, mb_p64);
        run_mixed(/*ada_on=*/true, ma_m1, ma_m1b, ma_w8, ma_p64);
        // Mixed-quant baseline uses Q8_1 activations (~0.02 logit noise); require_top1=false avoids Q8_1 near-tie flakes.
        check_logits(ma_m1, mb_m1, 1, sp.n_vocab, 0.999, 0.03, 5e-2f, "mixed_q4k_nvfp4_M1_r1", /*require_top1=*/false);
        check_logits(ma_m1b, mb_m1b, 1, sp.n_vocab, 0.999, 0.03, 5e-2f, "mixed_q4k_nvfp4_M1_r2", /*require_top1=*/false);
        check_logits(ma_w8, mb_w8, 8, sp.n_vocab, 0.999, 0.03, 5e-2f, "mixed_q4k_nvfp4_M8", /*require_top1=*/false);
        check_logits(ma_p64, mb_p64, 1, sp.n_vocab, 0.999, 0.03, 5e-2f, "mixed_q4k_nvfp4_prefill64", /*require_top1=*/false);
    }

    // 5b. Fused attn_qkv.weight all-NVFP4 test (n=1 pointer slice + n=8 & n=64 cudaMemcpy2DAsync split) vs FP32 ref.
    {
        MuseSpec sp_fq = sp;
        sp_fq.fused_qkv = true;
        const MuseWeights w_fq = generate_muse_weights(sp_fq, 47001u);
        MuseWeights deq_fq;
        const std::string gguf_fq = join_path(tmp, "muse_ada_sm89_fused_qkv_nvfp4.gguf");
        const std::string gguf_fq_ref = join_path(tmp, "muse_ada_sm89_fused_qkv_fp32_ref.gguf");
        write_synthetic_nvfp4_muse_gguf(gguf_fq, sp_fq, w_fq, /*tok_sc=*/0.00117f, /*out_sc=*/0.00139f,
                                        /*with_ffn_in_scale=*/false, &deq_fq);
        write_muse_gguf(gguf_fq_ref, deq_fq);

        auto run_fq = [&](const std::string& path, bool expect_ada, int ov,
                          std::vector<float>& out_m1, std::vector<float>& out_w8, std::vector<float>& out_p64) {
            nvfp4_ada::set_override(ov);
            Options o;
            o.model = path;
            o.max_context = 512;
            o.prompt_batch = 128;
            o.batch = 0;
            o.kv_format = KvFmt::kFp16;
            o.window = 16;
            o.draft = false;
            o.graphs = true;
            auto e = Engine::open(o);
            auto* mg = dynamic_cast<MuseGlimmer*>(e.get());
            CHECK(mg != nullptr && mg->nvfp4_ada_dense_active() == expect_ada,
                  "Ada fused-QKV nvfp4_ada_dense_active mismatch");

            // n=1 (qkv_ pointer slice) + n=64 prefill (cudaMemcpy2DAsync split)
            e->bind(0);
            e->reset();
            CHECK(e->read(prompt64.data(), 64), "Ada fused-QKV read(64)");
            e->end_read();
            e->eval(&dec_t1, 1, true);
            out_p64 = read_logits(*e);
            e->eval(&dec_t2, 1, true);
            out_m1 = read_logits(*e);

            // n=8 window (cudaMemcpy2DAsync split + graph)
            e->bind(0);
            e->reset();
            CHECK(e->read(prompt20.data(), 20), "Ada fused-QKV win read(20)");
            e->end_read();
            e->window(win16_a, 8);
            out_w8.clear();
            for (int i = 0; i < 8; ++i) {
                const auto li = read_logits_of(*e, i);
                out_w8.insert(out_w8.end(), li.begin(), li.end());
            }
            e->keep(1);
        };

        std::vector<float> fqr_m1, fqr_w8, fqr_p64, fqa_m1, fqa_w8, fqa_p64;
        run_fq(gguf_fq_ref, /*expect_ada=*/false, /*ov=*/0, fqr_m1, fqr_w8, fqr_p64);
        run_fq(gguf_fq, /*expect_ada=*/true, /*ov=*/1, fqa_m1, fqa_w8, fqa_p64);
        check_logits(fqa_m1, fqr_m1, 1, sp.n_vocab, 0.9999, 0.015, 5e-3f, "fused_qkv_M1_vs_FP32");
        check_logits(fqa_w8, fqr_w8, 8, sp.n_vocab, 0.9999, 0.015, 5e-3f, "fused_qkv_M8_vs_FP32");
        check_logits(fqa_p64, fqr_p64, 1, sp.n_vocab, 0.9999, 0.015, 5e-3f, "fused_qkv_prefill64_vs_FP32");
    }

    // 5c. layer_head_pack() test: packed co-read (read_groups) across 2 sequences vs serial read().
    {
        nvfp4_ada::set_override(1);
        std::vector<int32_t> sfx0(32), sfx1(32);
        for (int i = 0; i < 32; ++i) {
            sfx0[(size_t) i] = (int32_t) ((i * 7 + 19) % (sp.n_vocab - 2) + 1);
            sfx1[(size_t) i] = (int32_t) ((i * 13 + 83) % (sp.n_vocab - 2) + 1);
        }
        const int32_t probe0 = 43, probe1 = 97;

        Options o_pk;
        o_pk.model = gguf_nv4;
        o_pk.max_context = 512;
        o_pk.prompt_batch = 128;
        o_pk.batch = 2;
        o_pk.kv_format = KvFmt::kFp16;
        o_pk.graphs = false;

        // Serial reference (pack_prefill OFF)
        MuseGlimmer::set_pack_prefill_for_test(0);
        auto e_ser = Engine::open(o_pk);
        auto* mg_ser = dynamic_cast<MuseGlimmer*>(e_ser.get());
        CHECK(mg_ser != nullptr && mg_ser->nvfp4_ada_dense_active(), "Ada serial pack ref open mismatch");
        e_ser->bind(0);
        e_ser->reset();
        CHECK(e_ser->read(prompt20.data(), 20), "Ada serial pfx0");
        e_ser->end_read();
        CHECK(e_ser->read(sfx0.data(), 32), "Ada serial sfx0");
        e_ser->end_read();
        e_ser->eval(&probe0, 1, true);
        const std::vector<float> ser_s0 = read_logits(*e_ser);

        e_ser->bind(1);
        e_ser->reset();
        CHECK(e_ser->read(prompt20.data(), 20), "Ada serial pfx1");
        e_ser->end_read();
        CHECK(e_ser->read(sfx1.data(), 32), "Ada serial sfx1");
        e_ser->end_read();
        e_ser->eval(&probe1, 1, true);
        const std::vector<float> ser_s1 = read_logits(*e_ser);

        // Packed co-read (pack_prefill ON -> read_groups() -> layer_head_pack() with pk.n=2, pk.m=64)
        MuseGlimmer::set_pack_prefill_for_test(1);
        auto e_pk = Engine::open(o_pk);
        auto* mg_pk = dynamic_cast<MuseGlimmer*>(e_pk.get());
        CHECK(mg_pk != nullptr && mg_pk->nvfp4_ada_dense_active(), "Ada packed open mismatch");
        e_pk->bind(0);
        e_pk->reset();
        CHECK(e_pk->read(prompt20.data(), 20), "Ada pack pfx");
        e_pk->end_read();
        e_pk->copy_seq_many(0, {1});
        const Engine::CoRead co1[1] = {{1, sfx1.data(), 32, 20}};
        e_pk->bind(0);
        CHECK(e_pk->read(sfx0.data(), 32, nullptr, 0, nullptr, co1, 1), "Ada packed co_read failed");
        e_pk->end_read();
        e_pk->bind(0);
        e_pk->eval(&probe0, 1, true);
        const std::vector<float> pk_s0 = read_logits(*e_pk);
        e_pk->bind(1);
        e_pk->eval(&probe1, 1, true);
        const std::vector<float> pk_s1 = read_logits(*e_pk);
        MuseGlimmer::set_pack_prefill_for_test(-1);

        check_logits(pk_s0, ser_s0, 1, sp.n_vocab, 0.9999, 0.015, 5e-3f, "layer_head_pack_seq0");
        check_logits(pk_s1, ser_s1, 1, sp.n_vocab, 0.9999, 0.015, 5e-3f, "layer_head_pack_seq1");
    }

    // 6. Non-NVFP4 safety: Q4_K Muse GGUF with override(1) must report !nvfp4_ada_dense_active().
    {
        nvfp4_ada::set_override(1);
        MuseSpec sp_q4k = sp;
        sp_q4k.q4_k_weights = true;
        const MuseWeights w_q4k = generate_muse_weights(sp_q4k, 45001u);
        const std::string gguf_q4k = join_path(tmp, "muse_ada_sm89_q4k.gguf");
        write_muse_gguf(gguf_q4k, w_q4k);

        Options opt_q4k;
        opt_q4k.model = gguf_q4k;
        opt_q4k.max_context = 256;
        opt_q4k.prompt_batch = 64;
        opt_q4k.batch = 0;
        opt_q4k.kv_format = KvFmt::kFp16;
        opt_q4k.graphs = false;
        auto eng_q4k = Engine::open(opt_q4k);
        auto* mg_q4k = dynamic_cast<MuseGlimmer*>(eng_q4k.get());
        CHECK(mg_q4k != nullptr, "Ada Q4_K safety: expected MuseGlimmer");
        CHECK(!mg_q4k->nvfp4_ada_dense_active(),
              "Ada non-NVFP4 safety: Q4_K Muse GGUF must report !nvfp4_ada_dense_active() even with override(1)");
        std::printf("  [Ada non-NVFP4 Q4_K safety] !nvfp4_ada_dense_active() PASS\n");
    }
}

void test_p3b_sm120_narrow_tc() {
    std::printf("[Track P3-B] Native sm_120a NVFP4 narrow-M (M <= 16) TC GEMM parity, Graph, & fallback guards...\n");
    using namespace muse_nvfp4_dense;

    struct Sm120PlanGuard {
        ~Sm120PlanGuard() { set_sm120_plan_for_test(-1); }
    } plan_guard;

    // Host-level tier whitelist check (zero extrapolation to unmeasured 48-SM GB10 tier).
    if (!std::getenv("STRATA_CUDA_MUSE_NVFP4_SM120_PLAN")) {
        set_sm120_plan_for_test(-1);
        ScopedCudaAutotuneOverride at_on(1);
        CHECK(!sm120_plan_enabled(48), "P3-B 48-SM tier must keep sm120_plan_enabled() == false");
        CHECK(sm120_plan_enabled(188), "P3-B 188-SM tier must enable sm120_plan_enabled() when autotune=1");
        ScopedCudaAutotuneOverride at_off(0);
        CHECK(!sm120_plan_enabled(188), "P3-B STRATA_CUDA_AUTOTUNE=0 must disable sm120_plan_enabled(188)");
    }

    int cc_major = 0;
    const bool has_sm120 = device_supported(0) &&
                           cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess &&
                           cc_major == 12;
    if (!has_sm120) {
        std::printf("  [P3-B sm_120a narrow-M TC] SKIP GPU kernels (non-SM120 device)\n");
        return;
    }

    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreate(&st) == cudaSuccess, "P3-B stream");

    // Fast deterministic generator for valid ggml kTypeNVFP4 (36 B / 64 elems) matrices.
    auto make_ggml_nvfp4 = [](int n_out, int n_in, uint32_t seed) {
        CHECK((n_in & 63) == 0, "P3-B make_ggml_nvfp4 n_in multiple of 64");
        static constexpr uint8_t kScLut[4] = {0x28u, 0x30u, 0x38u, 0x40u};  // 0.25, 0.5, 1.0, 2.0 in UE4M3
        const int bpr = n_in / 64;
        const size_t n_blk = static_cast<size_t>(n_out) * static_cast<size_t>(bpr);
        std::vector<uint8_t> out(n_blk * 36u);
        uint32_t s = seed ? seed : 1u;
        auto next_u32 = [&]() noexcept {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            return s;
        };
        for (size_t b = 0; b < n_blk; ++b) {
            uint8_t* p = out.data() + b * 36u;
            const uint32_t sc_r = next_u32();
            p[0] = kScLut[sc_r & 3u];
            p[1] = kScLut[(sc_r >> 2) & 3u];
            p[2] = kScLut[(sc_r >> 4) & 3u];
            p[3] = kScLut[(sc_r >> 6) & 3u];
            uint32_t* w32 = reinterpret_cast<uint32_t*>(p + 4);
            for (int j = 0; j < 8; ++j) w32[j] = next_u32();
        }
        return out;
    };

    // (a) Bit-exact / <= 1e-4 parity vs cuBLASLt across M in {1, 2, 5, 8, 9, 13, 15, 16}
    //     and shapes covering all 4 kernel instantiations (<1,1,8>, <1,1,16>, <2,1,8>, <2,2,8>),
    //     including odd-16-tile N=65552 (BN=32 non-multiple), static & dynamic scales,
    //     matmul & swiglu_down, and strided y_ldc > N.
    struct ShapeCfg {
        const char* name;
        int N;
        int K;
        bool has_static;
        bool test_swiglu;
    };
    const ShapeCfg shapes[] = {
        {"small_dyn",   512,   128,   false, true},
        {"small_stat",  512,   128,   true,  true},
        {"wo_dyn",      4096,  4096,  false, false},
        {"wo_stat",     4096,  4096,  true,  false},
        {"qkvg_dyn",    8704,  4096,  false, false},
        {"down_dyn",    4096,  19968, false, true},
        {"down_stat",   4096,  19968, true,  true},
        {"gu_wide_k16", 39936, 128,   false, false},  // hits <1,1,16> for M <= 8
        {"lm_bn32_odd", 65552, 128,   false, false},  // hits <2,2,8> for 9 <= M <= 16 with N % 32 == 16
    };
    constexpr int kNumShapes = static_cast<int>(sizeof(shapes) / sizeof(shapes[0]));

    std::vector<std::vector<uint8_t>> host_mats(kNumShapes);
    for (int i = 0; i < kNumShapes; ++i) {
        host_mats[i] = make_ggml_nvfp4(shapes[i].N, shapes[i].K, 51001u + static_cast<uint32_t>(i) * 97u);
    }

    // Fallback shapes: N not multiple of 16 (136) and K = 64 (< 128).
    constexpr int kNNon16 = 136;
    constexpr int kK128 = 128;
    constexpr int kN128 = 128;
    constexpr int kK64 = 64;
    std::vector<uint8_t> g_non16, g_k64, tmp_f, tmp_s;
    std::vector<float> dq_non16, dq_k64;
    const auto hw_non16 = make_weights(static_cast<size_t>(kNNon16) * kK128, 52001u, 0.25f);
    const auto hw_k64 = make_weights(static_cast<size_t>(kN128) * kK64, 52002u, 0.25f);
    pack_nvfp4(hw_non16, kNNon16, kK128, 0.00163f, g_non16, tmp_f, tmp_s, dq_non16);
    pack_nvfp4(hw_k64, kN128, kK64, 0.00179f, g_k64, tmp_f, tmp_s, dq_k64);

    Nvfp4LinearCtx ctx;
    std::vector<Nvfp4Matrix> mats(kNumShapes);
    Nvfp4Matrix m_non16{}, m_k64{};
    for (int pass = 0; pass < 2; ++pass) {
        ctx.begin_pass(pass, 0);
        for (int i = 0; i < kNumShapes; ++i) {
            const float ws = 0.00131f + 0.00011f * static_cast<float>(i);
            const float isc = shapes[i].has_static ? 0.00047f : 0.0f;
            mats[i] = ctx.reserve_or_upload_ggml(pass, host_mats[i].data(), shapes[i].N, shapes[i].K,
                                                 ws, isc, shapes[i].has_static, st);
        }
        m_non16 = ctx.reserve_or_upload_ggml(pass, g_non16.data(), kNNon16, kK128, 0.00163f, 0.0f, false, st);
        m_k64 = ctx.reserve_or_upload_ggml(pass, g_k64.data(), kN128, kK64, 0.00179f, 0.0f, false, st);
    }
    ctx.end_upload(st);

    std::vector<int> nk_pairs;
    int max_k = 0;
    int max_n_pad128 = 0;
    for (int i = 0; i < kNumShapes; ++i) {
        nk_pairs.push_back(shapes[i].N);
        nk_pairs.push_back(shapes[i].K);
        max_k = std::max(max_k, shapes[i].K);
        max_n_pad128 = std::max(max_n_pad128, (shapes[i].N + 127) & ~127);
    }
    nk_pairs.push_back(kNNon16);
    nk_pairs.push_back(kK128);
    nk_pairs.push_back(kN128);
    nk_pairs.push_back(kK64);
    const int m_buckets[] = {16, 32, 64};
    set_sm120_plan_for_test(1);
    ctx.prewarm(64, max_k, max_n_pad128, nk_pairs.data(), static_cast<int>(nk_pairs.size() / 2),
                m_buckets, 3, st, false, 1);

    constexpr int kMaxTestM = 32;
    constexpr int kExtraLdc = 133;  // deliberately non-multiple of 16
    const size_t max_x_elems = static_cast<size_t>(kMaxTestM) * static_cast<size_t>(2 * max_k);
    const size_t max_y_elems = static_cast<size_t>(kMaxTestM) * static_cast<size_t>(max_n_pad128 + kExtraLdc);
    float *d_x = nullptr, *d_y_tc = nullptr, *d_y_lt = nullptr, *d_y_str = nullptr;
    CHECK(cudaMalloc(&d_x, max_x_elems * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_y_tc, max_y_elems * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_y_lt, max_y_elems * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_y_str, max_y_elems * sizeof(float)) == cudaSuccess,
          "P3-B cudaMalloc IO");

    const int narrow_ms[] = {1, 2, 5, 8, 9, 13, 15, 16};
    float worst_abs_mm = 0.0f;
    float worst_abs_sw = 0.0f;

    for (int si = 0; si < kNumShapes; ++si) {
        const auto& sc = shapes[si];
        const auto& mat = mats[si];
        const auto h_x16 = make_weights(static_cast<size_t>(16) * static_cast<size_t>(sc.K),
                                        53000u + static_cast<uint32_t>(si) * 31u, 0.75f);
        std::vector<float> h_gu16;
        if (sc.test_swiglu) {
            h_gu16 = make_weights(static_cast<size_t>(16) * static_cast<size_t>(2 * sc.K),
                                  54000u + static_cast<uint32_t>(si) * 31u, 0.75f);
        }

        for (int M : narrow_ms) {
            // Prepare input: for M == 1, duplicate row 0 into row 1 so cuBLASLt at M == 2 quantizes
            // row 0 with the exact same static/dynamic amax and g_x as M == 1.
            if (M == 1) {
                std::vector<float> h_x2(static_cast<size_t>(2) * sc.K);
                std::memcpy(h_x2.data(), h_x16.data(), static_cast<size_t>(sc.K) * sizeof(float));
                std::memcpy(h_x2.data() + sc.K, h_x16.data(), static_cast<size_t>(sc.K) * sizeof(float));
                CHECK(cudaMemcpy(d_x, h_x2.data(), h_x2.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                      "P3-B H2D x2");
            } else {
                CHECK(cudaMemcpy(d_x, h_x16.data(), static_cast<size_t>(M) * sc.K * sizeof(float),
                                 cudaMemcpyHostToDevice) == cudaSuccess,
                      "P3-B H2D x");
            }

            // Reference: cuBLASLt (sm120_plan OFF).
            set_sm120_plan_for_test(0);
            const uint64_t before_lt = ctx.narrow_tc_launches_for_test();
            ctx.matmul(mat, d_x, d_y_lt, (M == 1) ? 2 : M, st, 0, false);
            CHECK(ctx.narrow_tc_launches_for_test() == before_lt,
                  "P3-B cuBLASLt reference must not launch narrow_tc when sm120_plan=0");

            // Subject: native sm_120a narrow-M TC (sm120_plan ON).
            set_sm120_plan_for_test(1);
            const uint64_t before_tc = ctx.narrow_tc_launches_for_test();
            ctx.matmul(mat, d_x, d_y_tc, M, st, 0, false);
            CHECK(ctx.narrow_tc_launches_for_test() == before_tc + 1,
                  "P3-B matmul(M<=16) on sm_120 must launch narrow_tc");

            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "P3-B sync matmul");
            std::vector<float> got_tc(static_cast<size_t>(M) * sc.N);
            std::vector<float> got_lt(static_cast<size_t>(M) * sc.N);
            CHECK(cudaMemcpy(got_tc.data(), d_y_tc, got_tc.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(got_lt.data(), d_y_lt, got_lt.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "P3-B D2H matmul");
            const float diff = max_abs_diff_f32(got_tc, got_lt);
            worst_abs_mm = std::max(worst_abs_mm, diff);
            if (!(diff <= 1e-4f)) {
                std::fprintf(stderr, "P3-B matmul mismatch shape=%s M=%d N=%d K=%d max_abs=%.3e\n",
                             sc.name, M, sc.N, sc.K, diff);
            }
            CHECK(diff <= 1e-4f, "P3-B narrow_tc matmul vs cuBLASLt exceeded 1e-4");

            // Strided y_ldc > N check (verify exact values in [0, N) and untouched canary in [N, y_ldc)).
            if ((si == 0 || si == 2 || si == 8) && (M == 1 || M == 5 || M == 8 || M == 13 || M == 16)) {
                const int y_ldc = sc.N + kExtraLdc;
                constexpr float kCanary = -9876.25f;
                std::vector<float> init_str(static_cast<size_t>(M) * y_ldc, kCanary);
                CHECK(cudaMemcpy(d_y_str, init_str.data(), init_str.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                          cudaSuccess,
                      "P3-B strided H2D canary");
                CHECK(ctx.replay_narrow_tc_strided_for_test(mat, d_y_str, M, y_ldc, st, 0),
                      "P3-B replay_narrow_tc_strided_for_test must succeed for valid y_ldc > N");
                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "P3-B strided sync");
                std::vector<float> got_str(init_str.size());
                CHECK(cudaMemcpy(got_str.data(), d_y_str, got_str.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess,
                      "P3-B strided D2H");
                for (int r = 0; r < M; ++r) {
                    for (int c = 0; c < sc.N; ++c) {
                        CHECK(got_str[static_cast<size_t>(r) * y_ldc + c] ==
                                  got_tc[static_cast<size_t>(r) * sc.N + c],
                              "P3-B strided narrow_tc must be bit-exact vs tight output");
                    }
                    for (int c = sc.N; c < y_ldc; ++c) {
                        CHECK(got_str[static_cast<size_t>(r) * y_ldc + c] == kCanary,
                              "P3-B strided narrow_tc overwrote canary columns [N, y_ldc)");
                    }
                }
            }

            // swiglu_down parity vs cuBLASLt.
            if (sc.test_swiglu) {
                const size_t row_gu = static_cast<size_t>(2 * sc.K);
                if (M == 1) {
                    std::vector<float> h_gu2(2u * row_gu);
                    std::memcpy(h_gu2.data(), h_gu16.data(), row_gu * sizeof(float));
                    std::memcpy(h_gu2.data() + row_gu, h_gu16.data(), row_gu * sizeof(float));
                    CHECK(cudaMemcpy(d_x, h_gu2.data(), h_gu2.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                              cudaSuccess,
                          "P3-B H2D gu2");
                } else {
                    CHECK(cudaMemcpy(d_x, h_gu16.data(), static_cast<size_t>(M) * row_gu * sizeof(float),
                                     cudaMemcpyHostToDevice) == cudaSuccess,
                          "P3-B H2D gu");
                }
                set_sm120_plan_for_test(0);
                const uint64_t sw_lt0 = ctx.narrow_tc_launches_for_test();
                ctx.swiglu_down(mat, d_x, d_y_lt, nullptr, (M == 1) ? 2 : M, sc.K, st, 0);
                CHECK(ctx.narrow_tc_launches_for_test() == sw_lt0,
                      "P3-B swiglu_down cuBLASLt reference must not launch narrow_tc");

                set_sm120_plan_for_test(1);
                const uint64_t sw_tc0 = ctx.narrow_tc_launches_for_test();
                ctx.swiglu_down(mat, d_x, d_y_tc, nullptr, M, sc.K, st, 0);
                CHECK(ctx.narrow_tc_launches_for_test() == sw_tc0 + 1,
                      "P3-B swiglu_down(M<=16) on sm_120 must launch narrow_tc");

                CHECK(cudaStreamSynchronize(st) == cudaSuccess, "P3-B sync swiglu");
                CHECK(cudaMemcpy(got_tc.data(), d_y_tc, got_tc.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess &&
                          cudaMemcpy(got_lt.data(), d_y_lt, got_lt.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                              cudaSuccess,
                      "P3-B D2H swiglu");
                const float sw_diff = max_abs_diff_f32(got_tc, got_lt);
                worst_abs_sw = std::max(worst_abs_sw, sw_diff);
                if (!(sw_diff <= 1e-4f)) {
                    std::fprintf(stderr, "P3-B swiglu_down mismatch shape=%s M=%d N=%d K=%d max_abs=%.3e\n",
                                 sc.name, M, sc.N, sc.K, sw_diff);
                }
                CHECK(sw_diff <= 1e-4f, "P3-B narrow_tc swiglu_down vs cuBLASLt exceeded 1e-4");
            }
        }
    }
    std::printf("  [P3-B parity vs cuBLASLt: 9 shapes x 8 Ms, static+dyn, strided y_ldc] max_abs_mm=%.3e max_abs_sw=%.3e PASS\n",
                worst_abs_mm, worst_abs_sw);

    // (b) CUDA Graph capture + 3-round input-mutating replay across all 4 kernel variants & swiglu_down.
    {
        set_sm120_plan_for_test(1);
        float *dx_128 = nullptr, *dx_4k = nullptr, *dgu_128 = nullptr;
        float *dy_m1 = nullptr, *dy_m5 = nullptr, *dy_m8w = nullptr, *dy_m13 = nullptr, *dy_m16w = nullptr, *dy_sw7 = nullptr;
        CHECK(cudaMalloc(&dx_128, static_cast<size_t>(16) * 128u * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&dx_4k, static_cast<size_t>(16) * 4096u * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&dgu_128, static_cast<size_t>(7) * 256u * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&dy_m1, static_cast<size_t>(1) * 4096u * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&dy_m5, static_cast<size_t>(5) * 4096u * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&dy_m8w, static_cast<size_t>(8) * 39936u * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&dy_m13, static_cast<size_t>(13) * 8704u * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&dy_m16w, static_cast<size_t>(16) * 65552u * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&dy_sw7, static_cast<size_t>(7) * 512u * sizeof(float)) == cudaSuccess,
              "P3-B graph alloc");

        auto run_graph_ops = [&]() {
            ctx.matmul(mats[2], dx_4k, dy_m1, 1, st, 0, false);        // <1,1,8> M=1 dyn
            ctx.matmul(mats[3], dx_4k, dy_m5, 5, st, 0, false);        // <1,1,8> M=5 stat
            ctx.matmul(mats[7], dx_128, dy_m8w, 8, st, 0, false);      // <1,1,16> M=8 wide dyn
            ctx.matmul(mats[4], dx_4k, dy_m13, 13, st, 0, false);      // <2,1,8> M=13 dyn
            ctx.matmul(mats[8], dx_128, dy_m16w, 16, st, 0, false);    // <2,2,8> M=16 odd-32 wide dyn
            ctx.swiglu_down(mats[0], dgu_128, dy_sw7, nullptr, 7, 128, st, 0);  // <1,1,8> M=7 swiglu dyn
        };
        const size_t n1 = 4096u, n2 = 5u * 4096u, n3 = 8u * 39936u, n4 = 13u * 8704u, n5 = 16u * 65552u, n6 = 7u * 512u;
        auto read_graph_out = [&]() {
            std::vector<float> out(n1 + n2 + n3 + n4 + n5 + n6);
            size_t off = 0;
            CHECK(cudaMemcpy(out.data() + off, dy_m1, n1 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "g1");
            off += n1;
            CHECK(cudaMemcpy(out.data() + off, dy_m5, n2 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "g2");
            off += n2;
            CHECK(cudaMemcpy(out.data() + off, dy_m8w, n3 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "g3");
            off += n3;
            CHECK(cudaMemcpy(out.data() + off, dy_m13, n4 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "g4");
            off += n4;
            CHECK(cudaMemcpy(out.data() + off, dy_m16w, n5 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "g5");
            off += n5;
            CHECK(cudaMemcpy(out.data() + off, dy_sw7, n6 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "g6");
            return out;
        };

        cudaGraph_t gr = nullptr;
        cudaGraphExec_t gx = nullptr;
        const uint64_t cap_before = ctx.narrow_tc_launches_for_test();
        CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "P3-B begin capture");
        run_graph_ops();
        CHECK(cudaStreamEndCapture(st, &gr) == cudaSuccess &&
                  cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0) == cudaSuccess,
              "P3-B end/instantiate capture");
        cudaGraphDestroy(gr);
        CHECK(ctx.narrow_tc_launches_for_test() == cap_before + 6,
              "P3-B CUDA Graph capture must record all 6 narrow_tc launches");

        for (int round = 0; round < 3; ++round) {
            const float amp = 0.45f + 0.55f * static_cast<float>(round);
            const auto hx128 = make_weights(16u * 128u, 55000u + static_cast<uint32_t>(round) * 41u, amp);
            const auto hx4k = make_weights(16u * 4096u, 55100u + static_cast<uint32_t>(round) * 41u, amp);
            const auto hgu = make_weights(7u * 256u, 55200u + static_cast<uint32_t>(round) * 41u, amp);
            CHECK(cudaMemcpy(dx_128, hx128.data(), hx128.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(dx_4k, hx4k.data(), hx4k.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(dgu_128, hgu.data(), hgu.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "P3-B graph round H2D");
            CHECK(cudaGraphLaunch(gx, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess,
                  "P3-B graph replay");
            const auto got_graph = read_graph_out();
            run_graph_ops();
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "P3-B graph eager");
            const auto got_eager = read_graph_out();
            CHECK(max_abs_diff_f32(got_graph, got_eager) == 0.0f,
                  "P3-B CUDA Graph replay must be bit-exact vs eager across all 3 rounds");
        }
        cudaGraphExecDestroy(gx);
        cudaFree(dx_128); cudaFree(dx_4k); cudaFree(dgu_128);
        cudaFree(dy_m1); cudaFree(dy_m5); cudaFree(dy_m8w); cudaFree(dy_m13); cudaFree(dy_m16w); cudaFree(dy_sw7);
        std::printf("  [P3-B CUDA Graph capture + 3-round replay (all 4 kernel variants + swiglu_down)] max_abs=0.0 PASS\n");
    }

    // (c) Fallback & boundary guards: M=17 / M=32 / N%16!=0 / K=64 / y_ldc<N / SM120_PLAN=0 / AUTOTUNE=0.
    {
        auto cpu_gemm_ref = [](const std::vector<float>& X, const std::vector<float>& W, int M, int N, int Kin) {
            std::vector<float> Y(static_cast<size_t>(M) * N, 0.0f);
            for (int r = 0; r < M; ++r) {
                for (int o = 0; o < N; ++o) {
                    double s = 0.0;
                    for (int k = 0; k < Kin; ++k) {
                        s += static_cast<double>(X[static_cast<size_t>(r) * Kin + k]) *
                             static_cast<double>(W[static_cast<size_t>(o) * Kin + k]);
                    }
                    Y[static_cast<size_t>(r) * N + o] = static_cast<float>(s);
                }
            }
            return Y;
        };

        set_sm120_plan_for_test(1);

        // Direct guard rejection on out-of-contract arguments (M=0, M=17, y_ldc < N, N%16!=0, K=64).
        CHECK(!ctx.replay_narrow_tc_strided_for_test(mats[0], d_y_str, 0, shapes[0].N, st, 0),
              "P3-B must reject M=0");
        CHECK(!ctx.replay_narrow_tc_strided_for_test(mats[0], d_y_str, 17, shapes[0].N, st, 0),
              "P3-B must reject M=17");
        CHECK(!ctx.replay_narrow_tc_strided_for_test(mats[0], d_y_str, 8, shapes[0].N - 1, st, 0),
              "P3-B must reject y_ldc < N");
        CHECK(!ctx.replay_narrow_tc_strided_for_test(m_non16, d_y_str, 8, kNNon16, st, 0),
              "P3-B must reject N not multiple of 16");
        CHECK(!ctx.replay_narrow_tc_strided_for_test(m_k64, d_y_str, 8, kN128, st, 0),
              "P3-B must reject K=64 (< 128)");

        // M=17 single-pass (sm120_plan mc <= 64 -> 0 narrow_tc launches; static-scale parity vs 16+1 cuBLASLt),
        // M=32 clean cuBLASLt fallback (0 narrow_tc launches), and
        // M=65 (for_each_m_slice -> 64 + 1 on both paths -> +1 narrow_tc launch on tail slice 1 + dynamic parity).
        {
            const auto hx65 = make_weights(65u * 128u, 56001u, 0.7f);
            CHECK(cudaMemcpy(d_x, hx65.data(), hx65.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "P3-B H2D M65");

            // M=17 on static-scale mats[1]: sm120_plan executes single-pass mg=32 via cuBLASLt (0 narrow_tc launches).
            set_sm120_plan_for_test(0);
            ctx.matmul(mats[1], d_x, d_y_lt, 17, st, 0, false);
            set_sm120_plan_for_test(1);
            const uint64_t l_m17 = ctx.narrow_tc_launches_for_test();
            ctx.matmul(mats[1], d_x, d_y_tc, 17, st, 0, false);
            CHECK(ctx.narrow_tc_launches_for_test() == l_m17,
                  "P3-B M=17 under sm120_plan executes single-pass (mc<=64) via cuBLASLt with 0 narrow_tc launches");
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "P3-B sync M17");
            std::vector<float> y17_tc(17u * 512u), y17_lt(17u * 512u);
            CHECK(cudaMemcpy(y17_tc.data(), d_y_tc, y17_tc.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(y17_lt.data(), d_y_lt, y17_lt.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "P3-B D2H M17");
            CHECK(max_abs_diff_f32(y17_tc, y17_lt) <= 1e-4f,
                  "P3-B M=17 single-pass static-scale output vs cuBLASLt exceeded 1e-4");

            const uint64_t l_m32 = ctx.narrow_tc_launches_for_test();
            ctx.matmul(mats[0], d_x, d_y_tc, 32, st, 0, false);
            CHECK(ctx.narrow_tc_launches_for_test() == l_m32,
                  "P3-B M=32 must fall back to cuBLASLt with 0 narrow_tc launches");
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "P3-B sync M32");

            // M=65 on dynamic-scale mats[0]: pin sm121_l2_prefill=0 on the sm120_plan=0 reference so both
            // paths slice into (64, 1) regardless of host topology (sm_120 vs sm_121);
            // sm120_plan=1 uses cuBLASLt for slice 64 and narrow_tc for tail slice 1 (+1 narrow_tc launch).
            {
                struct Sm121OffGuard {
                    ~Sm121OffGuard() { set_sm121_l2_prefill_for_test(-1); }
                } sm121_off_g;
                set_sm121_l2_prefill_for_test(0);
                set_sm120_plan_for_test(0);
                ctx.matmul(mats[0], d_x, d_y_lt, 65, st, 0, false);
            }
            set_sm120_plan_for_test(1);
            const uint64_t l_m65 = ctx.narrow_tc_launches_for_test();
            ctx.matmul(mats[0], d_x, d_y_tc, 65, st, 0, false);
            CHECK(ctx.narrow_tc_launches_for_test() == l_m65 + 1,
                  "P3-B M=65 slices into (64, 1) and uses narrow_tc for tail slice 1");
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "P3-B sync M65");
            std::vector<float> y65_tc(65u * 512u), y65_lt(65u * 512u);
            CHECK(cudaMemcpy(y65_tc.data(), d_y_tc, y65_tc.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(y65_lt.data(), d_y_lt, y65_lt.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "P3-B D2H M65");
            CHECK(max_abs_diff_f32(y65_tc, y65_lt) <= 1e-4f, "P3-B M=65 sliced output vs cuBLASLt exceeded 1e-4");
        }

        // N=136 (non-16) and K=64 (< 128) must fall back to cuBLASLt cleanly and match CPU ref.
        for (int M : {8, 16}) {
            const auto hx_n16 = make_weights(static_cast<size_t>(M) * kK128, 56100u + static_cast<uint32_t>(M), 0.7f);
            CHECK(cudaMemcpy(d_x, hx_n16.data(), hx_n16.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "P3-B H2D non16");
            const uint64_t l0 = ctx.narrow_tc_launches_for_test();
            ctx.matmul(m_non16, d_x, d_y_tc, M, st, 0, false);
            CHECK(ctx.narrow_tc_launches_for_test() == l0,
                  "P3-B N=136 must fall back to cuBLASLt with 0 narrow_tc launches");
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "P3-B sync non16");
            std::vector<float> got(static_cast<size_t>(M) * kNNon16);
            CHECK(cudaMemcpy(got.data(), d_y_tc, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "P3-B D2H non16");
            float mx = 0.0f;
            double rr = 0.0;
            CHECK(cos_and_stats(got, cpu_gemm_ref(hx_n16, dq_non16, M, kNNon16, kK128), mx, rr) > 0.990 && rr < 0.14,
                  "P3-B N=136 cuBLASLt fallback parity diverged");

            const auto hx_k64 = make_weights(static_cast<size_t>(M) * kK64, 56200u + static_cast<uint32_t>(M), 0.7f);
            CHECK(cudaMemcpy(d_x, hx_k64.data(), hx_k64.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "P3-B H2D k64");
            const uint64_t l1 = ctx.narrow_tc_launches_for_test();
            ctx.matmul(m_k64, d_x, d_y_tc, M, st, 0, false);
            CHECK(ctx.narrow_tc_launches_for_test() == l1,
                  "P3-B K=64 must fall back to cuBLASLt with 0 narrow_tc launches");
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "P3-B sync k64");
            std::vector<float> got64(static_cast<size_t>(M) * kN128);
            CHECK(cudaMemcpy(got64.data(), d_y_tc, got64.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "P3-B D2H k64");
            CHECK(cos_and_stats(got64, cpu_gemm_ref(hx_k64, dq_k64, M, kN128, kK64), mx, rr) > 0.990 && rr < 0.14,
                  "P3-B K=64 cuBLASLt fallback parity diverged");
        }

        // STRATA_CUDA_MUSE_NVFP4_SM120_PLAN=0 (override=0) & STRATA_CUDA_AUTOTUNE=0 rollback to cuBLASLt.
        {
            const auto hx8 = make_weights(8u * 128u, 56301u, 0.7f);
            CHECK(cudaMemcpy(d_x, hx8.data(), hx8.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "P3-B H2D rb");

            set_sm120_plan_for_test(0);
            const uint64_t l_p0 = ctx.narrow_tc_launches_for_test();
            ctx.matmul(mats[0], d_x, d_y_tc, 8, st, 0, false);
            CHECK(ctx.narrow_tc_launches_for_test() == l_p0,
                  "P3-B SM120_PLAN=0 must roll back to cuBLASLt");

            if (!std::getenv("STRATA_CUDA_MUSE_NVFP4_SM120_PLAN")) {
                set_sm120_plan_for_test(-1);
                ScopedCudaAutotuneOverride at_off(0);
                const uint64_t l_at0 = ctx.narrow_tc_launches_for_test();
                ctx.matmul(mats[0], d_x, d_y_tc, 8, st, 0, false);
                CHECK(ctx.narrow_tc_launches_for_test() == l_at0,
                      "P3-B STRATA_CUDA_AUTOTUNE=0 must roll back to cuBLASLt");
            }
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "P3-B sync rb");
        }
        std::printf("  [P3-B fallback & boundary guards: M=17/32/65, N=136, K=64, y_ldc<N, SM120_PLAN=0, AUTOTUNE=0] PASS\n");
    }

    cudaFree(d_x);
    cudaFree(d_y_tc);
    cudaFree(d_y_lt);
    cudaFree(d_y_str);
    cudaStreamDestroy(st);
}

void test_p1_step_wkey_max_room(const std::string& tmp) {
    if (!muse_sm80_supported(0)) {
        std::printf("[P1-C3 step_wkey_uses_max_room] SKIP (requires SM80+)\n");
        return;
    }
    std::printf("[P1-C3] MuseGlimmer::step_wkey_uses_max_room() cross-room_key CUDA Graph replay parity (NVFP4 + Q8_0 KV)...\n");

    struct WkeyGuards {
        ~WkeyGuards() {
            MuseGlimmer::set_cuda_batch_df2_for_test(-1);
            MuseGlimmer::set_cuda_batch_df2_caps_for_test(-1, -1, -1);
            set_muse_cascade_attn_for_test(-1);
            muse_nvfp4_d128::set_enabled_for_test(-1);
        }
    } guards;

    cuda_detail::CudaHwTopo topo96{};
    topo96.sm_major = 12;
    topo96.sm_minor = 0;
    topo96.sm_count = 188;
    topo96.total_vram_bytes = uint64_t(96) << 30;
    topo96.host_ram_bytes = uint64_t(256) << 30;
    topo96.is_windows = false;
    topo96.is_wddm = false;
    topo96.cpu_has_avx512_vnni = true;
    topo96.device_name = "NVIDIA RTX PRO 6000 Blackwell";

    ScopedCudaTopoOverride topo_g(&topo96);
    ScopedCudaAutotuneOverride at_on(1);
    MuseGlimmer::set_cuda_batch_df2_for_test(1);
    MuseGlimmer::set_cuda_batch_df2_caps_for_test(4, 32, 7);
    set_muse_cascade_attn_for_test(1);
    muse_nvfp4_d128::set_enabled_for_test(1);

    constexpr int H = 512;
    constexpr int V = 256;
    constexpr int B = 16;
    const std::vector<int> taps = {0, 1};
    const std::string df_dir = join_path(tmp, "p1_c3_wkey_df2_b16");
    build_synthetic_df2_dir(df_dir, H, V, B, taps, 9801u, nullptr, /*num_heads=*/4, /*num_kv_heads=*/2,
                            /*inter=*/512, /*grp=*/32, /*sliding_window=*/128);

    MuseSpec sp;
    sp.n_layer = 2;
    sp.n_embd = H;
    sp.n_ff = 512;
    sp.n_head = 16;
    sp.n_kv = 1;  // GQA 16:1, head_dim = 128 (matches MuseGlimmer G16 dynamic-at[0] kernels)
    sp.head_dim = 128;
    sp.n_rot = 128;
    sp.n_vocab = V;
    sp.window = 16;
    sp.swa_pattern = {1, 0};  // Layer 0 SWA, Layer 1 Global
    sp.q8_weights = false;
    const MuseWeights w_f32 = generate_muse_weights(sp, 9811u);
    const std::string gguf_f32 = join_path(tmp, "muse_p1_c3_wkey_f32.gguf");
    write_muse_gguf(gguf_f32, w_f32);

    // Deterministic token sequences (> 1400 tokens so slot 0 starts in room_key=1 [2048] while
    // slot 1 starts in room_key=0 [1024] and then crosses 1024 into room_key=1 [2048]).
    std::vector<int32_t> s0_toks(1400), s1_pre(950), s1_mid(150);
    for (size_t i = 0; i < s0_toks.size(); ++i) s0_toks[i] = (int32_t) ((i * 17 + 3) % (V - 2) + 1);
    for (size_t i = 0; i < s1_pre.size(); ++i) s1_pre[i] = (int32_t) ((i * 29 + 11) % (V - 2) + 1);
    for (size_t i = 0; i < s1_mid.size(); ++i) s1_mid[i] = (int32_t) ((i * 41 + 23) % (V - 2) + 1);
    std::vector<int32_t> dummy1300(1300, 7);

    const int seqs2[2] = {0, 1};
    const int cnts2[2] = {4, 4};
    const int kept2[2] = {4, 4};
    const int32_t wtoks_a[8] = {11, 22, 33, 44, 55, 66, 77, 88};
    const int32_t wtoks_b[8] = {19, 29, 39, 49, 59, 69, 79, 89};

    for (KvFmt kv_fmt : {KvFmt::kNvfp4, KvFmt::kQ8_0}) {
        const char* tag = (kv_fmt == KvFmt::kNvfp4) ? "nvfp4_kv" : "q8_0_kv";
        Options o_g;
        o_g.model = gguf_f32;
        o_g.max_context = 4096;
        o_g.prompt_batch = 512;
        o_g.batch = 4;
        o_g.kv_format = kv_fmt;
        o_g.draft = true;
        o_g.window = 16;
        o_g.draft_model = df_dir;
        o_g.graphs = true;

        Options o_r = o_g;
        o_r.graphs = false;

        auto eng_g = Engine::open(o_g);
        auto eng_r = Engine::open(o_r);
        auto* mg_g = dynamic_cast<MuseGlimmer*>(eng_g.get());
        CHECK(mg_g != nullptr && eng_g->supports_batch_df2(), "P1-C3 expected MuseGlimmer with batch_df2");
        CHECK(mg_g->step_wkey_uses_max_room(8), "P1-C3 step_wkey_uses_max_room(8) must be true under sm120-96g");

        // Verify tier whitelist: GB10, sm_89, and AUTOTUNE=0 MUST all disable step_wkey_uses_max_room().
        {
            cuda_detail::CudaHwTopo topo_gb10{};
            topo_gb10.sm_major = 12;
            topo_gb10.sm_minor = 1;
            topo_gb10.sm_count = 48;
            topo_gb10.total_vram_bytes = uint64_t(128) << 30;
            topo_gb10.host_ram_bytes = uint64_t(128) << 30;
            topo_gb10.is_integrated = true;
            topo_gb10.device_name = "NVIDIA GB10";
            ScopedCudaTopoOverride gb_g(&topo_gb10);
            Options o_gb = o_g;
            o_gb.graphs = false;
            auto eng_gb = Engine::open(o_gb);
            auto* mg_gb = dynamic_cast<MuseGlimmer*>(eng_gb.get());
            CHECK(mg_gb != nullptr && !mg_gb->step_wkey_uses_max_room(8),
                  "P1-C3 GB10 tier must NOT enable step_wkey_uses_max_room() by default");
        }
        {
            cuda_detail::CudaHwTopo topo_89{};
            topo_89.sm_major = 8;
            topo_89.sm_minor = 9;
            topo_89.sm_count = 128;
            topo_89.total_vram_bytes = uint64_t(24) << 30;
            topo_89.host_ram_bytes = uint64_t(64) << 30;
            topo_89.device_name = "NVIDIA GeForce RTX 4090";
            ScopedCudaTopoOverride s89_g(&topo_89);
            Options o_89 = o_g;
            o_89.graphs = false;
            auto eng_89 = Engine::open(o_89);
            auto* mg_89 = dynamic_cast<MuseGlimmer*>(eng_89.get());
            CHECK(mg_89 != nullptr && !mg_89->step_wkey_uses_max_room(8),
                  "P1-C3 sm_89 tier must NOT enable step_wkey_uses_max_room() by default");
        }
        {
            ScopedCudaAutotuneOverride at_off(0);
            Options o_off = o_g;
            o_off.graphs = false;
            auto eng_off = Engine::open(o_off);
            auto* mg_off = dynamic_cast<MuseGlimmer*>(eng_off.get());
            CHECK(mg_off != nullptr && !mg_off->step_wkey_uses_max_room(8),
                  "P1-C3 STRATA_CUDA_AUTOTUNE=0 must disable step_wkey_uses_max_room()");
        }
        CHECK(cuda_detail::cuda_hw_topo(0).sm_major == 12 && cuda_detail::cuda_hw_topo(0).sm_minor == 0 &&
                  cuda_detail::cuda_hw_topo(0).total_vram_bytes == (uint64_t(96) << 30) &&
                  cuda_detail::cuda_autotune_enabled(),
              "P1-C3 nested topo/autotune guards must restore outer sm120-96g override");

        // Pre-cover slot 1's KV pool to >= 1300 rows so crossing pos=1024 does NOT reallocate/drop graphs,
        // then reset slot 1 to pos=0 and fill exact 950 tokens (room_key=0, room=1024).
        auto seed_engine = [&](Engine& e) {
            e.bind(1);
            e.reset();
            CHECK(e.read(dummy1300.data(), (int) dummy1300.size()), "P1-C3 pre-cover slot 1");
            e.end_read();
            e.reset();
            CHECK(e.read(s1_pre.data(), (int) s1_pre.size()), "P1-C3 seed slot 1 (950)");
            e.end_read();

            e.bind(0);
            e.reset();
            CHECK(e.read(s0_toks.data(), (int) s0_toks.size()), "P1-C3 seed slot 0 (1400)");
            e.end_read();
        };
        seed_engine(*eng_g);
        seed_engine(*eng_r);

        // Step A: Slot 0 @ pos=1400 (room_key=1, room=2048), Slot 1 @ pos=950 (room_key=0, room=1024).
        // Captures graph with max_rk=1.
        eng_g->step_windows(seqs2, wtoks_a, cnts2, 2, nullptr);
        eng_r->step_windows(seqs2, wtoks_a, cnts2, 2, nullptr);
        CHECK(eng_g->last_step_recorded(), "P1-C3 Step A should record initial step_windows graph");
        float max_diff_a = 0.0f;
        for (int r = 0; r < 8; ++r) {
            const auto lg_g = read_logits_of(*eng_g, r);
            const auto lg_r = read_logits_of(*eng_r, r);
            max_diff_a = std::max(max_diff_a, max_abs_diff_f32(lg_g, lg_r));
        }
        CHECK(max_diff_a < 1e-3f, "P1-C3 Step A graph vs eager logits diverged");
        eng_g->keep_step(kept2);
        eng_r->keep_step(kept2);

        // Advance Slot 1 across its room_key boundary (954 -> 1104 > 1024!) while Slot 0 stays at 1404 (room_key=1).
        // Batch-wide max_rk stays 1, so Step B MUST replay the exact graph captured when Slot 1 had room=1024!
        auto advance_s1 = [&](Engine& e) {
            e.bind(1);
            CHECK(e.read(s1_mid.data(), (int) s1_mid.size()), "P1-C3 advance slot 1 past 1024");
            e.end_read();
        };
        advance_s1(*eng_g);
        advance_s1(*eng_r);

        // Step B: Slot 0 @ 1404, Slot 1 @ 1104 (> capture-time room=1024!).
        eng_g->step_windows(seqs2, wtoks_b, cnts2, 2, nullptr);
        eng_r->step_windows(seqs2, wtoks_b, cnts2, 2, nullptr);
        CHECK(!eng_g->last_step_recorded(),
              "P1-C3 Step B MUST replay cached max_rk=1 graph when slot 1 crosses room_key 0->1!");
        float max_diff_b = 0.0f;
        for (int r = 0; r < 8; ++r) {
            const auto lg_g = read_logits_of(*eng_g, r);
            const auto lg_r = read_logits_of(*eng_r, r);
            max_diff_b = std::max(max_diff_b, max_abs_diff_f32(lg_g, lg_r));
        }
        CHECK(max_diff_b < 1e-3f,
              "P1-C3 Step B cross-room_key replayed graph diverged from eager (truncation bug!)");
        eng_g->keep_step(kept2);
        eng_r->keep_step(kept2);

        std::printf("  [P1-C3 %s] slot1 950->1104 (>1024) replayed max_rk=1 graph: diff_a=%.3e diff_b=%.3e PASS\n",
                    tag, max_diff_a, max_diff_b);

        // CoW + Cascade (pfx_len=512 >= 256) cross-room_key replay: shared prefix copied 0->1,
        // slot 0 @ pos=1412 (rk=1), slot 1 @ pos=942 (rk=0) -> crosses 1024 to 1096 (rk=1) replaying max_rk=1 graph!
        {
            std::vector<int32_t> pfx512(512), s0_sfx(900), s1_sfx(430);
            for (size_t i = 0; i < pfx512.size(); ++i) pfx512[i] = (int32_t) ((i * 13 + 5) % (V - 2) + 1);
            for (size_t i = 0; i < s0_sfx.size(); ++i) s0_sfx[i] = (int32_t) ((i * 19 + 7) % (V - 2) + 1);
            for (size_t i = 0; i < s1_sfx.size(); ++i) s1_sfx[i] = (int32_t) ((i * 31 + 9) % (V - 2) + 1);
            auto seed_cow = [&](Engine& e) {
                e.bind(1);
                e.reset();
                CHECK(e.read(dummy1300.data(), (int) dummy1300.size()), "P1-C3 CoW pre-cover slot 1");
                e.end_read();
                e.reset();

                e.bind(0);
                e.reset();
                CHECK(e.read(pfx512.data(), (int) pfx512.size()), "P1-C3 CoW shared pfx 512");
                e.end_read();
                e.copy_seq(0, 1);

                e.bind(0);
                CHECK(e.read(s0_sfx.data(), (int) s0_sfx.size()), "P1-C3 CoW s0 sfx 900");
                e.end_read();
                e.bind(1);
                CHECK(e.read(s1_sfx.data(), (int) s1_sfx.size()), "P1-C3 CoW s1 sfx 430");
                e.end_read();
            };
            seed_cow(*eng_g);
            seed_cow(*eng_r);
            eng_g->step_windows(seqs2, wtoks_a, cnts2, 2, nullptr);
            eng_r->step_windows(seqs2, wtoks_a, cnts2, 2, nullptr);
            eng_g->keep_step(kept2);
            eng_r->keep_step(kept2);

            advance_s1(*eng_g);
            advance_s1(*eng_r);
            eng_g->step_windows(seqs2, wtoks_b, cnts2, 2, nullptr);
            eng_r->step_windows(seqs2, wtoks_b, cnts2, 2, nullptr);
            CHECK(!eng_g->last_step_recorded(),
                  "P1-C3 CoW+Cascade Step B MUST replay cached max_rk=1 graph across room_key 0->1!");
            float max_diff_cow = 0.0f;
            for (int r = 0; r < 8; ++r) {
                const auto lg_g = read_logits_of(*eng_g, r);
                const auto lg_r = read_logits_of(*eng_r, r);
                max_diff_cow = std::max(max_diff_cow, max_abs_diff_f32(lg_g, lg_r));
            }
            CHECK(max_diff_cow < 1e-3f,
                  "P1-C3 CoW+Cascade cross-room_key replayed graph diverged from eager!");
            eng_g->keep_step(kept2);
            eng_r->keep_step(kept2);
            std::printf("  [P1-C3 %s CoW+Cascade pfx=512] slot1 942->1096 replayed max_rk=1 graph: diff=%.3e PASS\n",
                        tag, max_diff_cow);
        }

        // step() (step_impl) multi-seq AR replay parity across room_key 0->1 (draft=false so df2_step_capture_=false).
        {
            Options o_arg = o_g;
            o_arg.draft = false;
            o_arg.draft_model.clear();
            Options o_arr = o_arg;
            o_arr.graphs = false;
            auto ear_g = Engine::open(o_arg);
            auto ear_r = Engine::open(o_arr);
            auto* mg_ar = dynamic_cast<MuseGlimmer*>(ear_g.get());
            CHECK(mg_ar != nullptr && mg_ar->step_wkey_uses_max_room(2),
                  "P1-C3 AR step_wkey_uses_max_room(2) must be true");
            seed_engine(*ear_g);
            seed_engine(*ear_r);
            const int32_t ar_a[2] = {15, 25};
            const int32_t ar_b[2] = {35, 45};
            const int64_t rb0 = ear_g->stats().graph_rebuilds;
            const int64_t gh0 = ear_g->stats().graph_hits;
            ear_g->step(seqs2, ar_a, 2);
            ear_r->step(seqs2, ar_a, 2);
            CHECK(ear_g->stats().graph_rebuilds == rb0 + 1 && ear_g->stats().graph_hits == gh0 + 1,
                  "P1-C3 AR Step A should record and launch initial step() graph");
            advance_s1(*ear_g);
            advance_s1(*ear_r);
            ear_g->step(seqs2, ar_b, 2);
            ear_r->step(seqs2, ar_b, 2);
            CHECK(ear_g->stats().graph_rebuilds == rb0 + 1 && ear_g->stats().graph_hits == gh0 + 2,
                  "P1-C3 AR Step B MUST replay cached max_rk=1 step() graph across room_key 0->1!");
            float max_diff_ar = 0.0f;
            for (int r = 0; r < 2; ++r) {
                const auto lg_g = read_logits_of(*ear_g, r);
                const auto lg_r = read_logits_of(*ear_r, r);
                max_diff_ar = std::max(max_diff_ar, max_abs_diff_f32(lg_g, lg_r));
            }
            CHECK(max_diff_ar < 1e-3f, "P1-C3 AR step() cross-room_key replayed graph diverged from eager!");
            std::printf("  [P1-C3 %s AR step_impl] slot1 951->1101 replayed max_rk=1 graph: diff=%.3e PASS\n",
                        tag, max_diff_ar);
        }
    }

    // P1-C1 MuseGlimmer::draft_batch_blocks() bridge + chunk_off>0 test:
    //   (a) MuseGlimmer::draft_batch_blocks() with B=16 drafter, stale entry chunk_off=3 reset to 0,
    //       capture_unary=true defensive guard (unary_valid=false, unary_failed=true), and valid q_ids/q_p;
    //   (b) bctx.n_reqs != n mismatch invalidation (clears active=false, valid=false, falls back to greedy);
    //   (c) Direct 2-chunk DFlash2Drafter::draft_batch (chunk_off=0 then chunk_off=2) bit-exact vs 1-chunk n=4.
    {
        Options o_br;
        o_br.model = gguf_f32;
        o_br.max_context = 512;
        o_br.prompt_batch = 256;
        o_br.batch = 4;
        o_br.kv_format = KvFmt::kQ8_0;
        o_br.draft = true;
        o_br.window = 16;
        o_br.draft_model = df_dir;
        o_br.graphs = true;
        auto eng_br = Engine::open(o_br);
        CHECK(eng_br != nullptr && eng_br->supports_batch_df2(), "P1-C1 bridge expected batch_df2");

        const int seqs4[4] = {0, 1, 2, 3};
        const int32_t ancs4[4] = {9, 17, 25, 33};
        for (int s = 0; s < 4; ++s) {
            std::vector<int32_t> p(12);
            for (int i = 0; i < 12; ++i) p[(size_t) i] = (int32_t) ((s * 31 + i * 7 + 3) % (V - 2) + 1);
            eng_br->bind(s);
            eng_br->reset();
            CHECK(eng_br->read(p.data(), (int) p.size()), "P1-C1 bridge read");
            eng_br->end_read();
            eng_br->eval(&ancs4[s], 1, true);
        }

        constexpr int kStride = 7;
        int32_t drafts[4 * kStride] = {};
        float probs[4 * kStride] = {};
        int counts[4] = {};

        BatchDFlash2DrawGuard bguard;
        auto& bctx = batch_dflash2_draw_context();
        // (a): n=4 through MuseGlimmer::draft_batch_blocks() with capture_unary=true and stale chunk_off=3
        bctx.clear();
        bctx.active = true;
        bctx.n_reqs = 4;
        bctx.chunk_off = 3;  // stale entry value; draft_batch_blocks() must set off=0 and ChunkOffGuard restores 0
        bctx.capture_unary = true;
        for (int i = 0; i < 4; ++i) {
            bctx.draw_temp[i] = 1.5f;
            bctx.seed[i] = 0x1000000000000001ull + (uint64_t) i * 0x101ull;
            bctx.counter[i] = 40u + (uint64_t) i * 11u;
        }
        CHECK(eng_br->draft_batch_blocks(seqs4, ancs4, 4, drafts, probs, kStride, counts, /*max_drafts_cap=*/5),
              "P1-C1 bridge draft_batch_blocks failed");
        CHECK(bctx.chunk_off == 0, "P1-C1 bridge ChunkOffGuard must restore chunk_off == 0");
        CHECK(bctx.valid && bctx.stride_d == kStride && bctx.top_k == DFlash2Drafter::kTopK,
              "P1-C1 bridge bctx meta invalid");
        CHECK(!bctx.unary_valid && bctx.unary_failed,
              "P1-C1 bridge capture_unary=true must set unary_valid=false and unary_failed=true");
        for (int i = 0; i < 4; ++i) {
            CHECK(counts[i] == 5, "P1-C1 bridge counts_out mismatch");
            for (int d = 0; d < 5; ++d) {
                const size_t base = ((size_t) i * kStride + (size_t) d) * DFlash2Drafter::kTopK;
                float sp_sum = 0.0f;
                bool found = false;
                const int32_t pk = drafts[i * kStride + d];
                for (int k = 0; k < DFlash2Drafter::kTopK; ++k) {
                    sp_sum += bctx.q_p[base + k];
                    if (bctx.q_ids[base + k] == pk && bctx.q_p[base + k] > 0.0f) found = true;
                }
                CHECK(std::fabs(sp_sum - 1.0f) < 1e-4f && found,
                      "P1-C1 bridge slot missing normalized q_p or sampled token in q_ids");
            }
        }

        // (b): bctx.n_reqs != n mismatch must clear active=false and valid=false and succeed cleanly (greedy)
        bctx.clear();
        bctx.active = true;
        bctx.n_reqs = 2;  // mismatch vs n=4!
        bctx.valid = true;
        CHECK(eng_br->draft_batch_blocks(seqs4, ancs4, 4, drafts, probs, kStride, counts, 5),
              "P1-C1 bridge mismatch draft_batch_blocks failed");
        CHECK(!bctx.active && !bctx.valid && bctx.chunk_off == 0,
              "P1-C1 bridge bctx.n_reqs!=n must clear active=false, valid=false, chunk_off=0");

        // (c): Direct multi-chunk bctx.chunk_off > 0 test via DFlash2Drafter::draft_batch (2x2 chunks vs 1x4).
        {
            DFlash2Drafter df_ch;
            DFlash2Drafter::LoadOptions lo;
            lo.quant = DFlash2Drafter::WeightQuant::kBF16;
            lo.target_n_layer = 2;
            lo.target_n_embd = H;
            lo.target_n_vocab = V;
            std::string cerr;
            const auto emb_h = make_weights((size_t) V * H, 9871u, 0.25f);
            const auto hd_h = make_weights((size_t) V * H, 9872u, 0.25f);
            float *d_em = nullptr, *d_hd = nullptr;
            CHECK(cudaMalloc(&d_em, emb_h.size() * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&d_hd, hd_h.size() * sizeof(float)) == cudaSuccess &&
                      cudaMemcpy(d_em, emb_h.data(), emb_h.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                          cudaSuccess &&
                      cudaMemcpy(d_hd, hd_h.data(), hd_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "P1-C1 chunk_off alloc");
            CHECK(df_ch.load(df_dir, 0, cerr, lo) && df_ch.bind_device_embed(d_em, 0u, V, cerr) &&
                      df_ch.bind_head(d_hd, 0u, V, {}, cerr) && df_ch.ensure_slot_rings(4, cerr),
                  "P1-C1 chunk_off df load/bind");
            const size_t tap_n = taps.size() * (size_t) H;
            for (int s = 0; s < 4; ++s) {
                const auto hp = make_weights(8u * tap_n, 9880u + (uint32_t) s, 0.25f);
                float* dp = nullptr;
                CHECK(cudaMalloc(&dp, hp.size() * sizeof(float)) == cudaSuccess &&
                          cudaMemcpy(dp, hp.data(), hp.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                      "P1-C1 chunk_off seed H2D");
                CHECK(df_ch.context_slot(s, dp, 8, 0, cerr), "P1-C1 chunk_off seed");
                cudaFree(dp);
            }
            DFlash2Drafter::BatchSlotReq reqs4[4]{};
            for (int s = 0; s < 4; ++s) reqs4[s] = {s, 0, 0, 8, ancs4[s]};

            // Reference: single 4-req call at chunk_off = 0
            bctx.clear();
            bctx.active = true;
            bctx.n_reqs = 4;
            bctx.chunk_off = 0;
            for (int i = 0; i < 4; ++i) {
                bctx.draw_temp[i] = (i == 1) ? 0.0f : 1.5f;  // mix greedy & stochastic across both chunks
                bctx.seed[i] = 0x2000000000000001ull + (uint64_t) i * 0x333ull;
                bctx.counter[i] = 60u + (uint64_t) i * 7u;
            }
            int32_t ref_t[4 * kStride] = {}, ch_t[4 * kStride] = {};
            float ref_p[4 * kStride] = {}, ch_p[4 * kStride] = {};
            CHECK(df_ch.draft_batch(nullptr, reqs4, 4, ref_t, ref_p, kStride, cerr, 5) && bctx.valid,
                  "P1-C1 chunk_off 1x4 ref failed");
            std::vector<int32_t> ref_qids(4 * kStride * DFlash2Drafter::kTopK);
            std::vector<float> ref_qp(4 * kStride * DFlash2Drafter::kTopK);
            std::memcpy(ref_qids.data(), bctx.q_ids, ref_qids.size() * sizeof(int32_t));
            std::memcpy(ref_qp.data(), bctx.q_p, ref_qp.size() * sizeof(float));

            // Split into 2 chunks: chunk_off = 0 (n=2) and chunk_off = 2 (n=2)
            bctx.valid = false;
            std::memset(bctx.q_ids, 0, ref_qids.size() * sizeof(int32_t));
            std::memset(bctx.q_p, 0, ref_qp.size() * sizeof(float));
            bctx.chunk_off = 0;
            CHECK(df_ch.draft_batch(nullptr, reqs4, 2, ch_t, ch_p, kStride, cerr, 5) && bctx.valid,
                  "P1-C1 chunk_off=0 failed");
            bctx.chunk_off = 2;
            CHECK(df_ch.draft_batch(nullptr, reqs4 + 2, 2, ch_t + 2 * kStride, ch_p + 2 * kStride, kStride, cerr, 5) &&
                      bctx.valid,
                  "P1-C1 chunk_off=2 failed");
            bctx.chunk_off = 0;
            for (int i = 0; i < 4; ++i) {
                for (int d = 0; d < 5; ++d) {
                    CHECK(ch_t[i * kStride + d] == ref_t[i * kStride + d],
                          "P1-C1 chunk_off>0 sampled token diverged from 1x4 ref");
                    if (bctx.draw_temp[i] > 0.0f) {
                        const size_t base = ((size_t) i * kStride + (size_t) d) * DFlash2Drafter::kTopK;
                        for (int k = 0; k < DFlash2Drafter::kTopK; ++k) {
                            CHECK(bctx.q_ids[base + k] == ref_qids[base + k] &&
                                      std::fabs(bctx.q_p[base + k] - ref_qp[base + k]) < 1e-4f,
                                  "P1-C1 chunk_off>0 q_ids/q_p diverged from 1x4 ref");
                        }
                    }
                }
            }
            cudaFree(d_em);
            cudaFree(d_hd);
        }
        std::printf("  [P1-C1 MuseGlimmer::draft_batch_blocks() bridge + chunk_off>0 + capture_unary + n_reqs mismatch] PASS\n");
    }
}

void test_async_paired_upload_parity() {
    if (!muse_nvfp4_dense::device_supported(0)) {
        std::printf("  [D25 Async Paired/Fused/ModelOpt Upload Bit-Exact Parity] skipped (non-SM120 device)\n");
        return;
    }
    using namespace muse_nvfp4_dense;
    struct Sm121UploadGuard {
        ~Sm121UploadGuard() { set_sm121_l2_prefill_for_test(-1); }
    } sm121_guard;
    // Exercise the sm121-gb10-128g-uma pinned ping-pong path explicitly across Cases 1..4
    // (even on discrete sm120-96g-linux where default upload staging is non-pinned).
    set_sm121_l2_prefill_for_test(1);

    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreate(&st) == cudaSuccess, "D25 stream create");

    auto sf_swizzle_ref = [](int r, int k_blk, int ksp) -> size_t {
        const size_t tile_r = static_cast<size_t>(r) >> 7;
        const size_t tile_k = static_cast<size_t>(k_blk) >> 2;
        const size_t r_mod = static_cast<size_t>(r) & 31u;
        const size_t r_grp = (static_cast<size_t>(r) >> 5) & 3u;
        const size_t k_in = static_cast<size_t>(k_blk) & 3u;
        const size_t tiles_per_row = static_cast<size_t>(ksp) >> 2;
        return (tile_r * tiles_per_row + tile_k) * 512u + r_mod * 16u + r_grp * 4u + k_in;
    };

    auto fill_pattern = [](std::vector<uint8_t>& buf, uint64_t seed) {
        uint64_t x = seed ^ 0x9e3779b97f4a7c15ull;
        const size_t n64 = buf.size() / 8u;
        for (size_t i = 0; i < n64; ++i) {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            const uint64_t v = x * 0x2545f4914f6cdd1dull;
            std::memcpy(buf.data() + i * 8u, &v, sizeof(v));
        }
        for (size_t i = n64 * 8u; i < buf.size(); ++i) {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            buf[i] = static_cast<uint8_t>((x * 0x2545f4914f6cdd1dull) >> 56);
        }
    };

    auto cpu_repack_ggml_row = [&](const uint8_t* src_row, int dst_row, int n_in, int ksp,
                                   std::vector<uint8_t>& out_fp4, std::vector<uint8_t>& out_sf) {
        const int bpr = n_in / 64;
        uint8_t* fp4_row = out_fp4.data() + static_cast<size_t>(dst_row) * static_cast<size_t>(n_in / 2);
        for (int g64 = 0; g64 < bpr; ++g64) {
            const uint8_t* blk = src_row + static_cast<size_t>(g64) * 36u;
            for (int sb = 0; sb < 4; ++sb) {
                out_sf[sf_swizzle_ref(dst_row, g64 * 4 + sb, ksp)] = blk[sb];
                const uint8_t* in = blk + 4u + static_cast<size_t>(sb) * 8u;
                uint8_t* out = fp4_row + static_cast<size_t>(g64) * 32u + static_cast<size_t>(sb) * 8u;
                for (int j = 0; j < 4; ++j) {
                    out[j] = static_cast<uint8_t>((in[2 * j] & 0x0Fu) | ((in[2 * j + 1] & 0x0Fu) << 4));
                    out[4 + j] = static_cast<uint8_t>((in[2 * j] >> 4) | (in[2 * j + 1] & 0xF0u));
                }
            }
        }
    };

    auto cpu_repack_paired_ref = [&](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b,
                                     int n_half, int pair_n, int n_in,
                                     std::vector<uint8_t>& ref_fp4, std::vector<uint8_t>& ref_sf) {
        const int n_out = 2 * n_half;
        const int n_pad = (n_out + 127) & ~127;
        const int ksp = (((n_in / 16) + 3) / 4) * 4;
        const size_t row_b = static_cast<size_t>(n_in / 64) * 36u;
        ref_fp4.assign(static_cast<size_t>(n_pad) * static_cast<size_t>(n_in / 2), 0u);
        ref_sf.assign(static_cast<size_t>(n_pad) * static_cast<size_t>(ksp), 0u);
        int dst_row = 0;
        for (int col0 = 0; col0 < n_half; col0 += pair_n) {
            const int ns_p = std::min(pair_n, n_half - col0);
            for (int k = 0; k < ns_p; ++k) {
                cpu_repack_ggml_row(a.data() + static_cast<size_t>(col0 + k) * row_b, dst_row++, n_in, ksp, ref_fp4,
                                    ref_sf);
            }
            for (int k = 0; k < ns_p; ++k) {
                cpu_repack_ggml_row(b.data() + static_cast<size_t>(col0 + k) * row_b, dst_row++, n_in, ksp, ref_fp4,
                                    ref_sf);
            }
        }
    };

    auto verify_matrix_bytes = [&](const Nvfp4Matrix& m, const std::vector<uint8_t>& ref_fp4,
                                   const std::vector<uint8_t>& ref_sf, const char* label) {
        CHECK(m.valid(), label);
        const size_t fp4_b = static_cast<size_t>(m.n_out_pad128) * static_cast<size_t>(m.n_in / 2);
        const size_t sf_b = static_cast<size_t>(m.n_out_pad128) * static_cast<size_t>(m.k_sc_pad16);
        CHECK(fp4_b == ref_fp4.size() && sf_b == ref_sf.size(), label);
        std::vector<uint8_t> got_fp4(fp4_b, 0xAAu);
        std::vector<uint8_t> got_sf(sf_b, 0x55u);
        CHECK(cudaMemcpy(got_fp4.data(), m.d_fp4, fp4_b, cudaMemcpyDeviceToHost) == cudaSuccess, label);
        CHECK(cudaMemcpy(got_sf.data(), m.d_sf, sf_b, cudaMemcpyDeviceToHost) == cudaSuccess, label);
        if (std::memcmp(got_fp4.data(), ref_fp4.data(), fp4_b) != 0) {
            size_t bad = 0;
            while (bad < fp4_b && got_fp4[bad] == ref_fp4[bad]) ++bad;
            std::fprintf(stderr, "D25 %s d_fp4 mismatch at byte %zu: got=0x%02x ref=0x%02x\n",
                         label, bad, got_fp4[bad], ref_fp4[bad]);
            CHECK(false, label);
        }
        if (std::memcmp(got_sf.data(), ref_sf.data(), sf_b) != 0) {
            size_t bad = 0;
            while (bad < sf_b && got_sf[bad] == ref_sf[bad]) ++bad;
            std::fprintf(stderr, "D25 %s d_sf mismatch at byte %zu: got=0x%02x ref=0x%02x\n",
                         label, bad, got_sf[bad], ref_sf[bad]);
            CHECK(false, label);
        }
    };

    auto verify_static_alpha = [](const Nvfp4Matrix& m, float expected, bool expect_present, const char* label) {
        if (!expect_present) {
            CHECK(!m.has_in_scale && m.d_static_alpha == nullptr, label);
            return;
        }
        CHECK(m.has_in_scale && m.d_static_alpha != nullptr, label);
        float got = -1.0f;
        CHECK(cudaMemcpy(&got, m.d_static_alpha, sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, label);
        CHECK(got == expected, label);
    };

    // Case 1 & 2: exact divisible + non-divisible partial tails + fused (non-128 tail) + modelopt (non-128 tail)
    //             + multi-chunk (>64 MiB per half -> 3 chunks/half, 6 chunks total, crossing pair_n mid-chunk!).
    constexpr int kDivHalf = 1536, kDivPair = 768, kDivIn = 256;
    constexpr int kTail1Half = 1024, kTail1Pair = 768, kTail1In = 256;
    constexpr int kTail2Half = 384, kTail2Pair = 256, kTail2In = 128;
    constexpr int kBigHalf = 30208, kBigPair = 768, kBigIn = 4096;  // 66.37 MiB/half -> 3 slots/half + 256-row tail

    std::vector<uint8_t> a_div((size_t) kDivHalf * (kDivIn / 64) * 36u);
    std::vector<uint8_t> b_div(a_div.size());
    std::vector<uint8_t> a_t1((size_t) kTail1Half * (kTail1In / 64) * 36u);
    std::vector<uint8_t> b_t1(a_t1.size());
    std::vector<uint8_t> a_t2((size_t) kTail2Half * (kTail2In / 64) * 36u);
    std::vector<uint8_t> b_t2(a_t2.size());
    std::vector<uint8_t> a_big((size_t) kBigHalf * (kBigIn / 64) * 36u);
    std::vector<uint8_t> b_big(a_big.size());
    fill_pattern(a_div, 0xD2501ull);
    fill_pattern(b_div, 0xD2502ull);
    fill_pattern(a_t1, 0xD2503ull);
    fill_pattern(b_t1, 0xD2504ull);
    fill_pattern(a_t2, 0xD2505ull);
    fill_pattern(b_t2, 0xD2506ull);
    fill_pattern(a_big, 0xD2507ull);
    fill_pattern(b_big, 0xD2508ull);

    // 3-part fused non-128-aligned (100 + 80 + 70 = 250 -> padded to 256)
    constexpr int kFusedIn = 256;
    const int fused_rows[3] = {100, 80, 70};
    std::vector<uint8_t> f_p0((size_t) fused_rows[0] * (kFusedIn / 64) * 36u);
    std::vector<uint8_t> f_p1((size_t) fused_rows[1] * (kFusedIn / 64) * 36u);
    std::vector<uint8_t> f_p2((size_t) fused_rows[2] * (kFusedIn / 64) * 36u);
    fill_pattern(f_p0, 0xD2509ull);
    fill_pattern(f_p1, 0xD250Aull);
    fill_pattern(f_p2, 0xD250Bull);
    const void* fused_ptrs[3] = {f_p0.data(), f_p1.data(), f_p2.data()};

    // 2-part ModelOpt non-128-aligned (130 + 60 = 190 -> padded to 256)
    constexpr int kMoIn = 256;
    const int mo_rows[2] = {130, 60};
    std::vector<uint8_t> mo_w0((size_t) mo_rows[0] * (kMoIn / 2));
    std::vector<uint8_t> mo_w1((size_t) mo_rows[1] * (kMoIn / 2));
    std::vector<uint8_t> mo_s0((size_t) mo_rows[0] * (kMoIn / 16));
    std::vector<uint8_t> mo_s1((size_t) mo_rows[1] * (kMoIn / 16));
    fill_pattern(mo_w0, 0xD250Cull);
    fill_pattern(mo_w1, 0xD250Dull);
    fill_pattern(mo_s0, 0xD250Eull);
    fill_pattern(mo_s1, 0xD250Full);
    const void* mo_fp4_ptrs[2] = {mo_w0.data(), mo_w1.data()};
    const void* mo_sf_ptrs[2] = {mo_s0.data(), mo_s1.data()};

    const float ws_div = 0.00173f, is_div = 0.00061f;
    const float ws_t1 = 0.00219f, is_t1 = 0.00047f;
    const float ws_big = 0.00131f, is_big = 0.00083f;
    const float ws_f = 0.00197f, is_f = 0.00053f;

    Nvfp4LinearCtx ctx;
    Nvfp4Matrix m_div, m_t1, m_t2, m_big, m_fused, m_mo;
    for (int pass = 0; pass < 2; ++pass) {
        ctx.begin_pass(pass, 0);
        m_div = ctx.reserve_or_upload_ggml_paired(pass, a_div.data(), b_div.data(), kDivHalf, kDivPair, kDivIn,
                                                  ws_div, is_div, true, st);
        m_t1 = ctx.reserve_or_upload_ggml_paired(pass, a_t1.data(), b_t1.data(), kTail1Half, kTail1Pair, kTail1In,
                                                 ws_t1, is_t1, true, st);
        m_t2 = ctx.reserve_or_upload_ggml_paired(pass, a_t2.data(), b_t2.data(), kTail2Half, kTail2Pair, kTail2In,
                                                 0.0015f, 0.0f, false, st);
        m_big = ctx.reserve_or_upload_ggml_paired(pass, a_big.data(), b_big.data(), kBigHalf, kBigPair, kBigIn,
                                                  ws_big, is_big, true, st);
        m_fused = ctx.reserve_or_upload_ggml_fused(pass, fused_ptrs, fused_rows, 3, kFusedIn, ws_f, is_f, true, st);
        m_mo = ctx.reserve_or_upload_modelopt(pass, mo_fp4_ptrs, mo_sf_ptrs, mo_rows, 2, kMoIn, 0.0025f, st);
    }
    // Call end_upload twice to verify idempotency (matches MuseGlimmer load_output_custom + post-load calls).
    ctx.end_upload(st);
    ctx.end_upload(st);
    CHECK(ctx.sm121_l2_prefill_active(), "D25 Case 1 expected sm121 pinned staging active");

    std::vector<uint8_t> ref_fp4, ref_sf;
    cpu_repack_paired_ref(a_div, b_div, kDivHalf, kDivPair, kDivIn, ref_fp4, ref_sf);
    verify_matrix_bytes(m_div, ref_fp4, ref_sf, "D25 paired exact-divisible (1536, 768, 256)");
    verify_static_alpha(m_div, is_div * ws_div, true, "D25 alpha paired exact-divisible");

    cpu_repack_paired_ref(a_t1, b_t1, kTail1Half, kTail1Pair, kTail1In, ref_fp4, ref_sf);
    verify_matrix_bytes(m_t1, ref_fp4, ref_sf, "D25 paired partial-tail (1024, 768, 256)");
    verify_static_alpha(m_t1, is_t1 * ws_t1, true, "D25 alpha paired partial-tail 1024");

    cpu_repack_paired_ref(a_t2, b_t2, kTail2Half, kTail2Pair, kTail2In, ref_fp4, ref_sf);
    verify_matrix_bytes(m_t2, ref_fp4, ref_sf, "D25 paired partial-tail (384, 256, 128)");
    verify_static_alpha(m_t2, 0.0f, false, "D25 alpha paired no-in-scale 384");

    cpu_repack_paired_ref(a_big, b_big, kBigHalf, kBigPair, kBigIn, ref_fp4, ref_sf);
    verify_matrix_bytes(m_big, ref_fp4, ref_sf, "D25 paired multi-chunk ping-pong (30208, 768, 4096)");
    verify_static_alpha(m_big, is_big * ws_big, true, "D25 alpha paired multi-chunk");

    // Verify 3-part fused + tail zeroing
    std::vector<uint8_t> ref_fused_fp4, ref_fused_sf;
    {
        const int n_out = fused_rows[0] + fused_rows[1] + fused_rows[2];
        const int n_pad = (n_out + 127) & ~127;
        const int ksp = (((kFusedIn / 16) + 3) / 4) * 4;
        const size_t row_b = static_cast<size_t>(kFusedIn / 64) * 36u;
        ref_fused_fp4.assign(static_cast<size_t>(n_pad) * static_cast<size_t>(kFusedIn / 2), 0u);
        ref_fused_sf.assign(static_cast<size_t>(n_pad) * static_cast<size_t>(ksp), 0u);
        const std::vector<uint8_t>* fvecs[3] = {&f_p0, &f_p1, &f_p2};
        int dr = 0;
        for (int p = 0; p < 3; ++p) {
            for (int r = 0; r < fused_rows[p]; ++r) {
                cpu_repack_ggml_row(fvecs[p]->data() + static_cast<size_t>(r) * row_b, dr++, kFusedIn, ksp,
                                    ref_fused_fp4, ref_fused_sf);
            }
        }
        verify_matrix_bytes(m_fused, ref_fused_fp4, ref_fused_sf, "D25 fused 3-part + tail zeroing");
        verify_static_alpha(m_fused, is_f * ws_f, true, "D25 alpha fused");
    }

    // Verify 2-part ModelOpt + tail zeroing
    std::vector<uint8_t> ref_mo_fp4, ref_mo_sf;
    {
        const int n_out = mo_rows[0] + mo_rows[1];
        const int n_pad = (n_out + 127) & ~127;
        const int ksp = (((kMoIn / 16) + 3) / 4) * 4;
        ref_mo_fp4.assign(static_cast<size_t>(n_pad) * static_cast<size_t>(kMoIn / 2), 0u);
        ref_mo_sf.assign(static_cast<size_t>(n_pad) * static_cast<size_t>(ksp), 0u);
        std::memcpy(ref_mo_fp4.data(), mo_w0.data(), mo_w0.size());
        std::memcpy(ref_mo_fp4.data() + mo_w0.size(), mo_w1.data(), mo_w1.size());
        const std::vector<uint8_t>* svecs[2] = {&mo_s0, &mo_s1};
        int dr = 0;
        for (int p = 0; p < 2; ++p) {
            for (int r = 0; r < mo_rows[p]; ++r) {
                const uint8_t* sr = svecs[p]->data() + static_cast<size_t>(r) * static_cast<size_t>(kMoIn / 16);
                for (int k = 0; k < kMoIn / 16; ++k) {
                    ref_mo_sf[sf_swizzle_ref(dr, k, ksp)] = sr[k];
                }
                ++dr;
            }
        }
        verify_matrix_bytes(m_mo, ref_mo_fp4, ref_mo_sf, "D25 modelopt 2-part + tail zeroing");
        verify_static_alpha(m_mo, 0.0f, false, "D25 alpha modelopt");
    }

    // Case 3: Repeated begin_pass -> upload -> end_upload reload idempotency on the SAME ctx with new weights & alphas
    fill_pattern(a_t1, 0xD2599ull);
    fill_pattern(b_t1, 0xD259Aull);
    const float ws_r2 = 0.00337f, is_r2 = 0.00091f;
    Nvfp4Matrix m_r2;
    for (int pass = 0; pass < 2; ++pass) {
        ctx.begin_pass(pass, 0);
        m_r2 = ctx.reserve_or_upload_ggml_paired(pass, a_t1.data(), b_t1.data(), kTail1Half, kTail1Pair, kTail1In,
                                                 ws_r2, is_r2, true, st);
    }
    ctx.end_upload(st);
    cpu_repack_paired_ref(a_t1, b_t1, kTail1Half, kTail1Pair, kTail1In, ref_fp4, ref_sf);
    verify_matrix_bytes(m_r2, ref_fp4, ref_sf, "D25 reload idempotency (1024, 768, 256)");
    verify_static_alpha(m_r2, is_r2 * ws_r2, true, "D25 reload static_alpha");

    // Case 4: prewarm*() and GEMM entrypoints before end_upload() must fail closed (std::logic_error)
    // for both has_in_scale==true and all-dynamic/ModelOpt (has_in_scale==false) uploads, and early
    // reset() mid-pass-1 without end_upload() must cleanly drain armed events & free pinned buffers.
    auto expect_logic_error = [](auto&& fn, const char* msg) {
        bool threw = false;
        try {
            fn();
        } catch (const std::logic_error&) {
            threw = true;
        }
        CHECK(threw, msg);
    };
    {
        const int nk_chk[2] = {2 * kDivHalf, kDivIn};
        const int mb_chk[1] = {16};

        // 4a. has_in_scale == true (both h_static_alphas and d_stage pending) + early reset drain.
        ctx.begin_pass(0, 0);
        (void) ctx.reserve_or_upload_ggml_paired(0, a_div.data(), b_div.data(), kDivHalf, kDivPair, kDivIn,
                                                 ws_div, is_div, true, st);
        ctx.begin_pass(1, 0);
        const Nvfp4Matrix m_pend = ctx.reserve_or_upload_ggml_paired(
            1, a_div.data(), b_div.data(), kDivHalf, kDivPair, kDivIn, ws_div, is_div, true, st);
        expect_logic_error(
            [&]() { ctx.prewarm(16, kDivIn, 2 * kDivHalf, nk_chk, 1, mb_chk, 1, st, false, 1, false); },
            "D25 prewarm() before end_upload() (static) must throw std::logic_error");
        expect_logic_error(
            [&]() {
                ctx.prewarm_sm121_prefill(16, kDivIn, kDivIn, 2 * kDivIn, kDivHalf, kDivPair, mb_chk, 1, st, false);
            },
            "D25 prewarm_sm121_prefill() before end_upload() (static) must throw std::logic_error");
        expect_logic_error(
            [&]() { ctx.matmul(m_pend, nullptr, nullptr, 16, st, 0, false); },
            "D25 matmul() before end_upload() (static) must throw std::logic_error");
        expect_logic_error(
            [&]() { ctx.swiglu_down(m_pend, nullptr, nullptr, nullptr, 16, kDivIn, st, 0); },
            "D25 swiglu_down() before end_upload() (static) must throw std::logic_error");
        expect_logic_error(
            [&]() { ctx.matmul_from_bf16(m_pend, nullptr, false, nullptr, false, 16, st, 0); },
            "D25 matmul_from_bf16() before end_upload() (static) must throw std::logic_error");
        expect_logic_error(
            [&]() {
                ctx.ffn_paired_l2_prefill(m_pend, m_pend, nullptr, false, nullptr, 1e-5f, nullptr, nullptr, 1e-5f,
                                          nullptr, false, 16, kDivHalf, st, 0);
            },
            "D25 ffn_paired_l2_prefill() before end_upload() (static) must throw std::logic_error");
        expect_logic_error(
            [&]() { ctx.ffn_paired_decode(m_pend, m_pend, nullptr, nullptr, nullptr, nullptr, 16, kDivHalf, st, 0); },
            "D25 ffn_paired_decode() before end_upload() (static) must throw std::logic_error");
        ctx.reset();
        CHECK(cudaGetLastError() == cudaSuccess, "D25 early reset mid-upload must leave zero CUDA errors");

        // 4b. has_in_scale == false (all-dynamic / ModelOpt: h_static_alphas empty, d_stage still pending),
        //     then end_upload(st) clears upload_pending() so prewarm() succeeds cleanly.
        ctx.begin_pass(0, 0);
        (void) ctx.reserve_or_upload_modelopt(0, mo_fp4_ptrs, mo_sf_ptrs, mo_rows, 2, kMoIn, 0.0025f, st);
        ctx.begin_pass(1, 0);
        const Nvfp4Matrix m_dyn_pend =
            ctx.reserve_or_upload_modelopt(1, mo_fp4_ptrs, mo_sf_ptrs, mo_rows, 2, kMoIn, 0.0025f, st);
        const int nk_mo[2] = {m_dyn_pend.n_out, kMoIn};
        expect_logic_error(
            [&]() { ctx.prewarm(16, kMoIn, m_dyn_pend.n_out_pad128, nk_mo, 1, mb_chk, 1, st, false, 1, false); },
            "D25 prewarm() before end_upload() (all-dynamic/ModelOpt) must throw std::logic_error");
        expect_logic_error(
            [&]() { ctx.matmul(m_dyn_pend, nullptr, nullptr, 16, st, 0, false); },
            "D25 matmul() before end_upload() (all-dynamic/ModelOpt) must throw std::logic_error");
        ctx.end_upload(st);
        ctx.prewarm(16, kMoIn, m_dyn_pend.n_out_pad128, nk_mo, 1, mb_chk, 1, st, false, 1, false);
        verify_matrix_bytes(m_dyn_pend, ref_mo_fp4, ref_mo_sf, "D25 ModelOpt post-end_upload parity");
        ctx.reset();
        CHECK(cudaGetLastError() == cudaSuccess, "D25 ModelOpt post-end_upload reset must leave zero CUDA errors");
    }

    // Case 5: Non-pinned fallback path (sm120-96g-linux / AUTOTUNE=0 / unmeasured tiers):
    // skips cudaHostAlloc/madvise while keeping GPU paired repack, batched d_static_alphas, and bit-exact parity.
    set_sm121_l2_prefill_for_test(0);
    {
        const float ws_np1 = 0.00241f, is_np1 = 0.00073f;
        Nvfp4Matrix np_t1, np_t2, np_big, np_fused, np_mo;
        for (int pass = 0; pass < 2; ++pass) {
            ctx.begin_pass(pass, 0);
            np_t1 = ctx.reserve_or_upload_ggml_paired(pass, a_t1.data(), b_t1.data(), kTail1Half, kTail1Pair, kTail1In,
                                                      ws_np1, is_np1, true, st);
            np_t2 = ctx.reserve_or_upload_ggml_paired(pass, a_t2.data(), b_t2.data(), kTail2Half, kTail2Pair, kTail2In,
                                                      0.0015f, 0.0f, false, st);
            np_big = ctx.reserve_or_upload_ggml_paired(pass, a_big.data(), b_big.data(), kBigHalf, kBigPair, kBigIn,
                                                       ws_big, is_big, true, st);
            np_fused =
                ctx.reserve_or_upload_ggml_fused(pass, fused_ptrs, fused_rows, 3, kFusedIn, ws_f, is_f, true, st);
            np_mo = ctx.reserve_or_upload_modelopt(pass, mo_fp4_ptrs, mo_sf_ptrs, mo_rows, 2, kMoIn, 0.0025f, st);
        }
        ctx.end_upload(st);
        ctx.end_upload(st);
        CHECK(!ctx.sm121_l2_prefill_active(), "D25 Case 5 expected non-pinned fallback mode");

        cpu_repack_paired_ref(a_t1, b_t1, kTail1Half, kTail1Pair, kTail1In, ref_fp4, ref_sf);
        verify_matrix_bytes(np_t1, ref_fp4, ref_sf, "D25 non-pinned paired partial-tail (1024, 768, 256)");
        verify_static_alpha(np_t1, is_np1 * ws_np1, true, "D25 non-pinned alpha paired partial-tail");

        cpu_repack_paired_ref(a_t2, b_t2, kTail2Half, kTail2Pair, kTail2In, ref_fp4, ref_sf);
        verify_matrix_bytes(np_t2, ref_fp4, ref_sf, "D25 non-pinned paired partial-tail (384, 256, 128)");
        verify_static_alpha(np_t2, 0.0f, false, "D25 non-pinned alpha paired no-in-scale");

        cpu_repack_paired_ref(a_big, b_big, kBigHalf, kBigPair, kBigIn, ref_fp4, ref_sf);
        verify_matrix_bytes(np_big, ref_fp4, ref_sf, "D25 non-pinned paired multi-chunk (30208, 768, 4096)");
        verify_static_alpha(np_big, is_big * ws_big, true, "D25 non-pinned alpha paired multi-chunk");

        verify_matrix_bytes(np_fused, ref_fused_fp4, ref_fused_sf, "D25 non-pinned fused 3-part + tail zeroing");
        verify_static_alpha(np_fused, is_f * ws_f, true, "D25 non-pinned alpha fused");

        verify_matrix_bytes(np_mo, ref_mo_fp4, ref_mo_sf, "D25 non-pinned modelopt 2-part + tail zeroing");
        verify_static_alpha(np_mo, 0.0f, false, "D25 non-pinned alpha modelopt");

        // Reload idempotency on the non-pinned path with updated weights & alpha.
        fill_pattern(a_t1, 0xD25A1ull);
        fill_pattern(b_t1, 0xD25A2ull);
        const float ws_np2 = 0.00293f, is_np2 = 0.00067f;
        Nvfp4Matrix np_r2;
        for (int pass = 0; pass < 2; ++pass) {
            ctx.begin_pass(pass, 0);
            np_r2 = ctx.reserve_or_upload_ggml_paired(pass, a_t1.data(), b_t1.data(), kTail1Half, kTail1Pair, kTail1In,
                                                      ws_np2, is_np2, true, st);
        }
        ctx.end_upload(st);
        cpu_repack_paired_ref(a_t1, b_t1, kTail1Half, kTail1Pair, kTail1In, ref_fp4, ref_sf);
        verify_matrix_bytes(np_r2, ref_fp4, ref_sf, "D25 non-pinned reload idempotency (1024, 768, 256)");
        verify_static_alpha(np_r2, is_np2 * ws_np2, true, "D25 non-pinned reload static_alpha");
        ctx.reset();
        CHECK(cudaGetLastError() == cudaSuccess, "D25 non-pinned reset must leave zero CUDA errors");
    }

    cudaStreamDestroy(st);
    std::printf(
        "  [D25 Async Paired/Fused/ModelOpt Upload Bit-Exact Parity (1536/768 + 1024/768 + 384/256 + 30208/768 6-chunk + reload + prewarm-guard + early-reset + non-pinned-fallback)] PASS\n");
}

void test_sm121_pad16_single_pass() {
    using namespace muse_nvfp4_dense;
    if (!device_supported(0)) {
        std::printf("  [P1 sm121_pad16 single-pass] skipped (non-SM120 device)\n");
        return;
    }

    struct Pad16TestGuard {
        ~Pad16TestGuard() {
            set_sm120_plan_for_test(-1);
            set_sm121_l2_prefill_for_test(-1);
            cuda_detail::set_cuda_autotune_override_for_test(-1);
            cuda_detail::set_cuda_hw_topo_override_for_test(nullptr);
        }
    } guard;

    // 1. Tier gating of sm121_pad16_active(): true only on sm121-gb10-128g-uma with AUTOTUNE=1 and !sm120_plan.
    {
        set_sm120_plan_for_test(-1);
        set_sm121_l2_prefill_for_test(-1);

        cuda_detail::CudaHwTopo topo_gb10{};
        topo_gb10.sm_major = 12;
        topo_gb10.sm_minor = 1;
        topo_gb10.sm_count = 48;
        topo_gb10.total_vram_bytes = uint64_t(128) << 30;
        topo_gb10.host_ram_bytes = uint64_t(128) << 30;
        topo_gb10.is_integrated = true;

        cuda_detail::CudaHwTopo topo_96g{};
        topo_96g.sm_major = 12;
        topo_96g.sm_minor = 0;
        topo_96g.sm_count = 188;
        topo_96g.total_vram_bytes = uint64_t(96) << 30;
        topo_96g.host_ram_bytes = uint64_t(256) << 30;

        cuda_detail::CudaHwTopo topo_89{};
        topo_89.sm_major = 8;
        topo_89.sm_minor = 9;
        topo_89.sm_count = 128;
        topo_89.total_vram_bytes = uint64_t(24) << 30;
        topo_89.host_ram_bytes = uint64_t(64) << 30;

        Nvfp4LinearCtx ctx_gate;
        {
            ScopedCudaTopoOverride tg(&topo_gb10);
            ScopedCudaAutotuneOverride at_on(1);
            CHECK(ctx_gate.sm121_pad16_active(), "P1 sm121_pad16_active() must be true on sm121 UMA with AUTOTUNE=1");
            set_sm120_plan_for_test(1);
            CHECK(!ctx_gate.sm121_pad16_active(), "P1 sm121_pad16_active() must be false when sm120_plan=1");
            set_sm120_plan_for_test(-1);
        }
        {
            ScopedCudaTopoOverride tg(&topo_gb10);
            ScopedCudaAutotuneOverride at_off(0);
            CHECK(!ctx_gate.sm121_pad16_active(), "P1 sm121_pad16_active() must be false under AUTOTUNE=0");
        }
        {
            ScopedCudaTopoOverride tg(&topo_96g);
            ScopedCudaAutotuneOverride at_on(1);
            CHECK(!ctx_gate.sm121_pad16_active(), "P1 sm121_pad16_active() must be false on sm120-96g");
        }
        {
            ScopedCudaTopoOverride tg(&topo_89);
            ScopedCudaAutotuneOverride at_on(1);
            CHECK(!ctx_gate.sm121_pad16_active(), "P1 sm121_pad16_active() must be false on sm_89");
        }
    }

    // 2. Single-pass pad16(mc) for M in {17, 53, 117, 242, 255}, split boundary M=257,
    //    256-row d_y_pad capacity, FP32 matmul/swiglu_down + BF16 ffn_paired_decode parity,
    //    zero lazy plan builds, and CUDA Graph capture + 3-round replay (max_abs == 0.0f) for M=53, 117.
    cudaStream_t st = nullptr;
    CHECK(cudaSetDevice(0) == cudaSuccess && cudaStreamCreate(&st) == cudaSuccess, "P1 sm121_pad16 stream");

    set_sm120_plan_for_test(0);
    set_sm121_l2_prefill_for_test(1);
    cuda_detail::set_cuda_autotune_override_for_test(1);

    constexpr int K_m = 256;
    constexpr int N_w = 512;
    constexpr int N_ff = 256;
    constexpr int PairN = 128;
    constexpr int kMaxTestM = 257;

    const auto w_fp = make_weights((size_t) N_w * K_m, 41001u, 0.22f);
    const auto w_dn = make_weights((size_t) K_m * N_ff, 41002u, 0.24f);
    const auto w_gate = make_weights((size_t) N_ff * K_m, 41003u, 0.21f);
    const auto w_up = make_weights((size_t) N_ff * K_m, 41004u, 0.23f);
    const auto hx = make_weights((size_t) kMaxTestM * K_m, 41010u, 0.65f);
    const auto hgu = make_weights((size_t) kMaxTestM * (2 * N_ff), 41011u, 0.70f);

    const float ws_w = 0.00147f, ws_dn = 0.00153f, ws_gu = 0.00141f;
    std::vector<uint8_t> g_w, g_dn, g_gate, g_up, tmp_f, tmp_s;
    std::vector<float> dq_w, dq_dn, dq_gate, dq_up;
    pack_nvfp4(w_fp, N_w, K_m, ws_w, g_w, tmp_f, tmp_s, dq_w);
    pack_nvfp4(w_dn, K_m, N_ff, ws_dn, g_dn, tmp_f, tmp_s, dq_dn);
    pack_nvfp4(w_gate, N_ff, K_m, ws_gu, g_gate, tmp_f, tmp_s, dq_gate);
    pack_nvfp4(w_up, N_ff, K_m, ws_gu, g_up, tmp_f, tmp_s, dq_up);

    // Calibrate static input scales directly from CPU-reference activation max_abs / (6 * 448).
    float amax_x = 0.0f;
    for (float v : hx) amax_x = std::max(amax_x, std::fabs(v));
    float amax_sw = 0.0f;
    for (int r = 0; r < kMaxTestM; ++r) {
        const float* xr = hx.data() + (size_t) r * K_m;
        for (int k = 0; k < N_ff; ++k) {
            double ag = 0.0, au = 0.0;
            const float* wgr = dq_gate.data() + (size_t) k * K_m;
            const float* wur = dq_up.data() + (size_t) k * K_m;
            for (int j = 0; j < K_m; ++j) {
                ag += (double) xr[j] * (double) wgr[j];
                au += (double) xr[j] * (double) wur[j];
            }
            const float gpf = (float) ag;
            const float sw = (gpf / (1.0f + std::exp(-gpf))) * (float) au;
            amax_sw = std::max(amax_sw, std::fabs(sw));
        }
    }
    const float is_gu = std::max(amax_x / (6.0f * 448.0f), 1e-6f);
    const float is_dn = std::max((1.05f * amax_sw) / (6.0f * 448.0f), 1e-6f);

    Nvfp4LinearCtx ctx;
    Nvfp4Matrix mat_w{}, mat_w_stat{}, mat_dn{}, mat_gu_pair{}, mat_dn_pair{};
    for (int pass = 0; pass < 2; ++pass) {
        ctx.begin_pass(pass, 0);
        mat_w = ctx.reserve_or_upload_ggml(pass, g_w.data(), N_w, K_m, ws_w, 0.0f, false, st);
        mat_w_stat = ctx.reserve_or_upload_ggml(pass, g_w.data(), N_w, K_m, ws_w, is_gu, true, st);
        mat_dn = ctx.reserve_or_upload_ggml(pass, g_dn.data(), K_m, N_ff, ws_dn, 0.0f, false, st);
        mat_gu_pair = ctx.reserve_or_upload_ggml_paired(pass, g_gate.data(), g_up.data(), N_ff, PairN, K_m,
                                                        ws_gu, is_gu, true, st);
        mat_dn_pair = ctx.reserve_or_upload_ggml(pass, g_dn.data(), K_m, N_ff, ws_dn, is_dn, true, st);
    }
    ctx.end_upload(st);
    CHECK(ctx.sm121_pad16_active(), "P1 sm121_pad16_active() must be true during single-pass test");

    // Sparse m_buckets={16} proves prewarm() and prewarm_sm121_prefill() sweep all mg=16..256 upfront.
    const int nk[] = {N_w, K_m, K_m, N_ff, 2 * N_ff, K_m};
    const int mb_sparse[] = {16};
    ctx.prewarm(512, K_m, N_w, nk, 3, mb_sparse, 1, st, /*with_bf16=*/false, /*n_slots=*/1, /*allow_bench=*/false);
    ctx.prewarm_sm121_prefill(512, K_m, /*q_dim=*/0, /*qkvg_n=*/0, N_ff, PairN, mb_sparse, 1, st,
                              /*need_dyn_gu_bf16=*/false);

    const size_t expect_256_ypad = ((static_cast<size_t>(256) * static_cast<size_t>(N_w) * sizeof(float) + 255u) &
                                    ~static_cast<size_t>(255));
    CHECK(ctx.y_pad_cap_for_test(0) >= expect_256_ypad,
          "P1 sm121_pad16 d_y_pad capacity must cover 256 rows");

    float *d_x = nullptr, *d_gu = nullptr, *d_gu_tmp = nullptr, *d_yw = nullptr, *d_yd = nullptr, *d_yp = nullptr;
    float *d_yw_stat = nullptr, *d_yw_split = nullptr, *d_yp_split = nullptr;
    CHECK(cudaMalloc(&d_x, hx.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_gu, hgu.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_gu_tmp, (size_t) kMaxTestM * (2 * N_ff) * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_yw, (size_t) kMaxTestM * N_w * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_yd, (size_t) kMaxTestM * K_m * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_yp, (size_t) kMaxTestM * K_m * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_yw_stat, (size_t) kMaxTestM * N_w * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_yw_split, (size_t) kMaxTestM * N_w * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_yp_split, (size_t) kMaxTestM * K_m * sizeof(float)) == cudaSuccess &&
              h2d_sync(d_x, hx.data(), hx.size() * sizeof(float)) &&
              h2d_sync(d_gu, hgu.data(), hgu.size() * sizeof(float)),
          "P1 sm121_pad16 device alloc/H2D");

    const size_t plans_prewarmed = ctx.nv4_plan_count_for_test();
    const int test_ms[] = {17, 53, 117, 242, 255, 257};
    for (int M : test_ms) {
        ctx.matmul(mat_w, d_x, d_yw, M, st, 0, false);
        ctx.swiglu_down(mat_dn, d_gu, d_yd, nullptr, M, N_ff, st, 0);
        ctx.ffn_paired_decode(mat_gu_pair, mat_dn_pair, d_x, d_gu_tmp, d_yp, nullptr, M, N_ff, st, 0);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "P1 sm121_pad16 sync");
        CHECK(ctx.nv4_plan_count_for_test() == plans_prewarmed,
              "P1 sm121_pad16 must incur zero lazy cuBLASLt plan builds for M<=257");

        // Direct single-pass (sm121_l2_prefill=1) vs legacy-split (sm121_l2_prefill=0) parity check on
        // static-scale matmul and ffn_paired_decode (proves zero precision loss from eliminating 2x split).
        if (M < 256) {
            ctx.matmul(mat_w_stat, d_x, d_yw_stat, M, st, 0, false);
            {
                struct SplitRefGuard {
                    ~SplitRefGuard() { set_sm121_l2_prefill_for_test(1); }
                } srg;
                set_sm121_l2_prefill_for_test(0);
                ctx.matmul(mat_w_stat, d_x, d_yw_split, M, st, 0, false);
                ctx.ffn_paired_decode(mat_gu_pair, mat_dn_pair, d_x, d_gu_tmp, d_yp_split, nullptr, M, N_ff, st, 0);
            }
            std::vector<float> h_w_sp((size_t) M * N_w), h_w_lg((size_t) M * N_w);
            std::vector<float> h_p_sp((size_t) M * K_m), h_p_lg((size_t) M * K_m);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                      cudaMemcpy(h_w_sp.data(), d_yw_stat, h_w_sp.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess &&
                      cudaMemcpy(h_w_lg.data(), d_yw_split, h_w_lg.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess &&
                      cudaMemcpy(h_p_sp.data(), d_yp, h_p_sp.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess &&
                      cudaMemcpy(h_p_lg.data(), d_yp_split, h_p_lg.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess,
                  "P1 sm121_pad16 single-pass vs split D2H");
            CHECK(max_abs_diff_f32(h_w_sp, h_w_lg) <= 1e-4f,
                  "P1 sm121_pad16 single-pass vs legacy-split static matmul exceeded 1e-4");
            CHECK(max_abs_diff_f32(h_p_sp, h_p_lg) <= 1e-4f,
                  "P1 sm121_pad16 single-pass vs legacy-split static ffn_paired_decode exceeded 1e-4");
        }

        std::vector<int> check_rows = {0, 15, 16, M / 2, M - 1};
        if (M == 257) {
            check_rows.push_back(255);
            check_rows.push_back(256);
        }
        std::sort(check_rows.begin(), check_rows.end());
        check_rows.erase(std::unique(check_rows.begin(), check_rows.end()), check_rows.end());

        std::vector<float> got_w(N_w), got_d(K_m), got_p(K_m);
        std::vector<float> sub_gw, sub_rw, sub_gd, sub_rd, sub_gp, sub_rp;
        for (int r : check_rows) {
            CHECK(cudaMemcpy(got_w.data(), d_yw + (size_t) r * N_w, N_w * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess &&
                      cudaMemcpy(got_d.data(), d_yd + (size_t) r * K_m, K_m * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess &&
                      cudaMemcpy(got_p.data(), d_yp + (size_t) r * K_m, K_m * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess,
                  "P1 sm121_pad16 D2H");
            const float* xr = hx.data() + (size_t) r * K_m;
            for (int o = 0; o < N_w; o += 4) {
                double acc = 0.0;
                const float* wr = dq_w.data() + (size_t) o * K_m;
                for (int k = 0; k < K_m; ++k) acc += (double) xr[k] * (double) wr[k];
                sub_gw.push_back(got_w[(size_t) o]);
                sub_rw.push_back((float) acc);
            }
            std::vector<float> sw_row(N_ff), sw_pair(N_ff);
            for (int k = 0; k < N_ff; ++k) {
                const float gv = hgu[(size_t) r * (2 * N_ff) + k];
                const float uv = hgu[(size_t) r * (2 * N_ff) + N_ff + k];
                sw_row[(size_t) k] = (gv / (1.0f + std::exp(-gv))) * uv;
                double ag = 0.0, au = 0.0;
                const float* wgr = dq_gate.data() + (size_t) k * K_m;
                const float* wur = dq_up.data() + (size_t) k * K_m;
                for (int j = 0; j < K_m; ++j) {
                    ag += (double) xr[j] * (double) wgr[j];
                    au += (double) xr[j] * (double) wur[j];
                }
                const float gpf = (float) ag;
                sw_pair[(size_t) k] = (gpf / (1.0f + std::exp(-gpf))) * (float) au;
            }
            for (int o = 0; o < K_m; ++o) {
                double acc_d = 0.0, acc_p = 0.0;
                const float* wr = dq_dn.data() + (size_t) o * N_ff;
                for (int k = 0; k < N_ff; ++k) {
                    acc_d += (double) sw_row[(size_t) k] * (double) wr[k];
                    acc_p += (double) sw_pair[(size_t) k] * (double) wr[k];
                }
                sub_gd.push_back(got_d[(size_t) o]);
                sub_rd.push_back((float) acc_d);
                sub_gp.push_back(got_p[(size_t) o]);
                sub_rp.push_back((float) acc_p);
            }
        }
        float mxw = 0.0f, mxd = 0.0f, mxp = 0.0f;
        double rrw = 0.0, rrd = 0.0, rrp = 0.0;
        const double cw = cos_and_stats(sub_gw, sub_rw, mxw, rrw);
        const double cd = cos_and_stats(sub_gd, sub_rd, mxd, rrd);
        const double cp = cos_and_stats(sub_gp, sub_rp, mxp, rrp);
        CHECK(cw > 0.990 && rrw < 0.14, "P1 sm121_pad16 matmul parity diverged");
        CHECK(cd > 0.990 && rrd < 0.14, "P1 sm121_pad16 swiglu_down parity diverged");
        // Two cascaded 4-bit NVFP4 quantizations (gate*up -> silu -> down) have ~0.18 rel-RMSE vs FP32;
        // exact single-pass vs legacy-split parity is already enforced at <= 1e-4 above.
        CHECK(cp > 0.975 && rrp < 0.22, "P1 sm121_pad16 ffn_paired_decode parity diverged");
    }

    // CUDA Graph capture + 3-round bit-exact replay (max_abs == 0.0f) for non-mod16 M in {53, 117}.
    for (int M_g : {53, 117}) {
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t gx = nullptr;
        CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
              "P1 sm121_pad16 begin capture");
        ctx.matmul(mat_w, d_x, d_yw, M_g, st, 0, false);
        ctx.swiglu_down(mat_dn, d_gu, d_yd, nullptr, M_g, N_ff, st, 0);
        ctx.ffn_paired_decode(mat_gu_pair, mat_dn_pair, d_x, d_gu_tmp, d_yp, nullptr, M_g, N_ff, st, 0);
        CHECK(cudaStreamEndCapture(st, &gr) == cudaSuccess &&
                  cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0) == cudaSuccess,
              "P1 sm121_pad16 end/inst capture");
        cudaGraphDestroy(gr);

        // Eager reference.
        ctx.matmul(mat_w, d_x, d_yw, M_g, st, 0, false);
        ctx.swiglu_down(mat_dn, d_gu, d_yd, nullptr, M_g, N_ff, st, 0);
        ctx.ffn_paired_decode(mat_gu_pair, mat_dn_pair, d_x, d_gu_tmp, d_yp, nullptr, M_g, N_ff, st, 0);
        std::vector<float> ew((size_t) M_g * N_w), ed((size_t) M_g * K_m), ep((size_t) M_g * K_m);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                  cudaMemcpy(ew.data(), d_yw, ew.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy(ed.data(), d_yd, ed.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy(ep.data(), d_yp, ep.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
              "P1 sm121_pad16 eager ref D2H");

        std::vector<float> gw((size_t) M_g * N_w), gd((size_t) M_g * K_m), gp((size_t) M_g * K_m);
        for (int rep = 0; rep < 3; ++rep) {
            CHECK(cudaMemsetAsync(d_yw, 0, ew.size() * sizeof(float), st) == cudaSuccess &&
                      cudaMemsetAsync(d_yd, 0, ed.size() * sizeof(float), st) == cudaSuccess &&
                      cudaMemsetAsync(d_yp, 0, ep.size() * sizeof(float), st) == cudaSuccess &&
                      cudaGraphLaunch(gx, st) == cudaSuccess &&
                      cudaStreamSynchronize(st) == cudaSuccess &&
                      cudaMemcpy(gw.data(), d_yw, gw.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(gd.data(), d_yd, gd.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(gp.data(), d_yp, gp.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "P1 sm121_pad16 graph replay");
            CHECK(max_abs_diff_f32(gw, ew) == 0.0f && max_abs_diff_f32(gd, ed) == 0.0f &&
                      max_abs_diff_f32(gp, ep) == 0.0f,
                  "P1 sm121_pad16 3-round graph replay must be bit-exact (max_abs == 0.0f)");
        }
        cudaGraphExecDestroy(gx);
    }

    // Exercise need_ypad_strip under sm121_l2_prefill=1: N_strip = 4608 (> kStripN = 4096) prewarmed with
    // max_n_pad128 = 512 so y_pad_cap grows to 64 * 4096 * 4 B (< 64 * 4608 * 4 B), forcing strip execution
    // at M = 53 without throwing, with 0 lazy plan builds, bit-exact Graph replay, and split-parity <= 1e-4.
    {
        constexpr int N_strip = 4608;
        constexpr int M_strip = 53;
        const auto w_strip_fp = make_weights((size_t) N_strip * K_m, 41099u, 0.22f);
        std::vector<uint8_t> g_strip, strip_f, strip_s;
        std::vector<float> dq_strip;
        pack_nvfp4(w_strip_fp, N_strip, K_m, ws_w, g_strip, strip_f, strip_s, dq_strip);

        Nvfp4LinearCtx ctx_strip;
        Nvfp4Matrix mat_strip{};
        for (int pass = 0; pass < 2; ++pass) {
            ctx_strip.begin_pass(pass, 0);
            mat_strip = ctx_strip.reserve_or_upload_ggml(pass, g_strip.data(), N_strip, K_m, ws_w, is_gu, true, st);
        }
        ctx_strip.end_upload(st);

        const int nk_strip[] = {N_strip, K_m};
        ctx_strip.prewarm(/*max_m=*/64, K_m, /*max_n_pad128=*/512, nk_strip, 1, mb_sparse, 1, st,
                          /*with_bf16=*/false, /*n_slots=*/1, /*allow_bench=*/false);
        const size_t strip_cap = ctx_strip.y_pad_cap_for_test(0);
        CHECK(strip_cap >= 64ULL * 4096ULL * sizeof(float) && strip_cap < 64ULL * (size_t) N_strip * sizeof(float),
              "P1 sm121_pad16 need_ypad_strip test expects y_pad_cap in [64*4096*4, 64*4608*4)");

        float *d_ys = nullptr, *d_ys_split = nullptr;
        CHECK(cudaMalloc(&d_ys, (size_t) M_strip * N_strip * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&d_ys_split, (size_t) M_strip * N_strip * sizeof(float)) == cudaSuccess,
              "P1 sm121_pad16 strip alloc");

        const size_t plans_before = ctx_strip.nv4_plan_count_for_test();
        ctx_strip.matmul(mat_strip, d_x, d_ys, M_strip, st, 0, false);
        CHECK(ctx_strip.nv4_plan_count_for_test() == plans_before,
              "P1 sm121_pad16 need_ypad_strip M=53 must hit prewarmed strip plans (0 lazy builds)");

        // Graph capture + bit-exact replay of the stripped single-pass path.
        cudaGraph_t sgr = nullptr;
        cudaGraphExec_t sgx = nullptr;
        CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
              "P1 sm121_pad16 strip begin capture");
        ctx_strip.matmul(mat_strip, d_x, d_ys, M_strip, st, 0, false);
        CHECK(cudaStreamEndCapture(st, &sgr) == cudaSuccess &&
                  cudaGraphInstantiate(&sgx, sgr, nullptr, nullptr, 0) == cudaSuccess,
              "P1 sm121_pad16 strip end/inst capture");
        cudaGraphDestroy(sgr);

        std::vector<float> ys_eager((size_t) M_strip * N_strip), ys_graph((size_t) M_strip * N_strip),
            ys_split((size_t) M_strip * N_strip);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                  cudaMemcpy(ys_eager.data(), d_ys, ys_eager.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                      cudaSuccess,
              "P1 sm121_pad16 strip eager D2H");
        CHECK(cudaMemsetAsync(d_ys, 0, ys_eager.size() * sizeof(float), st) == cudaSuccess &&
                  cudaGraphLaunch(sgx, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess &&
                  cudaMemcpy(ys_graph.data(), d_ys, ys_graph.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                      cudaSuccess,
              "P1 sm121_pad16 strip graph replay");
        CHECK(max_abs_diff_f32(ys_graph, ys_eager) == 0.0f,
              "P1 sm121_pad16 need_ypad_strip graph replay must be bit-exact");
        cudaGraphExecDestroy(sgx);

        // Legacy-split reference (sm121_l2_prefill=0 -> 48 + 5, both unstripped) must match <= 1e-4.
        set_sm121_l2_prefill_for_test(0);
        ctx_strip.matmul(mat_strip, d_x, d_ys_split, M_strip, st, 0, false);
        set_sm121_l2_prefill_for_test(1);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                  cudaMemcpy(ys_split.data(), d_ys_split, ys_split.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                      cudaSuccess,
              "P1 sm121_pad16 strip split D2H");
        CHECK(max_abs_diff_f32(ys_eager, ys_split) <= 1e-4f,
              "P1 sm121_pad16 need_ypad_strip single-pass vs legacy-split parity diverged");

        // CPU FP32 reference across first, strip-boundary, and last rows/cols (covers both [0..4096) and [4096..4608)).
        std::vector<float> sub_gs, sub_rs;
        for (int r : {0, M_strip / 2, M_strip - 1}) {
            const float* xr = hx.data() + (size_t) r * K_m;
            for (int o = 0; o < N_strip; o += 32) {
                double acc = 0.0;
                const float* wr = dq_strip.data() + (size_t) o * K_m;
                for (int k = 0; k < K_m; ++k) acc += (double) xr[k] * (double) wr[k];
                sub_gs.push_back(ys_eager[(size_t) r * N_strip + (size_t) o]);
                sub_rs.push_back((float) acc);
            }
        }
        float mxs = 0.0f;
        double rrs = 0.0;
        const double cs = cos_and_stats(sub_gs, sub_rs, mxs, rrs);
        CHECK(cs > 0.990 && rrs < 0.14, "P1 sm121_pad16 need_ypad_strip CPU FP32 parity diverged");

        cudaFree(d_ys);
        cudaFree(d_ys_split);
        ctx_strip.reset();
    }

    cudaFree(d_x);
    cudaFree(d_gu);
    cudaFree(d_gu_tmp);
    cudaFree(d_yw);
    cudaFree(d_yd);
    cudaFree(d_yp);
    cudaFree(d_yw_stat);
    cudaFree(d_yw_split);
    cudaFree(d_yp_split);
    ctx.reset();
    cudaStreamDestroy(st);
    std::printf(
        "  [P1 sm121_pad16 single-pass: gate(GB10/AT=0/96g/89) + 256-row y_pad + M={17,53,117,242,255,257} + split-parity<=1e-4 + need_ypad_strip + 3x Graph(53,117)] PASS\n");
}
#endif

void run_all([[maybe_unused]] const std::string& tmp) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    test_async_paired_upload_parity();
    test_sm121_pad16_single_pass();
    test_wave2_track3_native_nvfp4(tmp);
    test_wave2_track4_step_df2_taps(tmp);
    test_ada_sm89_nvfp4_dense(tmp);
    test_p3b_sm120_narrow_tc();
    test_p1_step_wkey_max_room(tmp);
#else
    std::printf("[Wave 2 T3/T4 + Ada sm_89] SKIP (non-CUDA build)\n");
#endif
}

}  // namespace

int main() {
    return strata::poly::muse_test::run_muse_test_main("poly_muse_glimmer_nvfp4_dense_test", run_all);
}
