// metal/poly_tests/poly_batch_tree16_metal_test.cpp - Apple10 Metal L1 parity test for all 6
// PolyTreeSpec16 multi-sequence verification kernel groups on asymmetric C=4, n_i={8, 12, 16, 12} (R=48):
//   Test 1: 1-dispatch fused RO GDN Tree16 (P=8 & P=16, FP32 & BF16) + 2-dispatch generic fallback
//           (FP32 & BF16) vs independent per-path FP64 CPU reference + strict read-only state/past check
//   Test 2: PLE RO multi-seq Tree16 (conv_k=4, dil=3, hlen=9) vs per-path FP64 CPU reference + RO hist check
//   Test 3: QSA 4 kernels (idx_stash_pool, qsa_score_spec, build_dense_sel, remap_sel_ids) vs CPU golden
//   Test 4: 2-stage Adjoint RO GDN Tree16 (linear, max_branch_slot=2/4/7; 4x12=48, 4x16=64, 16x4=64,
//           non-mult-4 srows=6/10 + truncated n_valid < srows; P=1/P=8/P=16; FP32 & BF16;
//           P=1 poison check + synthetic hw_topo/autotune negative & positive checks) vs fallback & FP64 CPU golden
//   Test 5: metal_gdn_a10_decode_ro_seqs_adjoint unlocked to total_rows=48 (8x6) and 64 (16x4)
//           (P=1/P=16, linear & mini-tree, FP32 & BF16, P=1 poison + synthetic hw_topo/autotune checks) vs FP64 CPU golden
#include "test_utils.hpp"
#include "batch_tree16_a10.hpp"
#include "dense_a10.hpp"
#include "gdn_a10.hpp"
#include "gdn_a10_fused.hpp"
#include "hw_topo.hpp"
#include "mtl4_backend.hpp"
#include "poly_tree.hpp"
#include "qsa_a10.hpp"
#include "qsa_a10_nvfp4_mpp.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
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
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t h) noexcept {
    uint32_t u = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t s = uint32_t(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float f = std::ldexp(float(m), -24);
            return s ? -f : f;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline double sig_d(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }

inline std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

inline p::PolyTreeSpec16 make_tree16(const std::vector<int8_t>& raw_par) {
    p::PolyTreeSpec16 ts{};
    p::rebuild_poly_tree16_dfs(raw_par.data(), int(raw_par.size()), &ts);
    return ts;
}

// Asymmetric C=4, n_i = {8, 12, 16, 12}, total R = 48, max_branch_slot <= 2:
//   seq 0 (n=8):  linear spine 0->1->2->3->4->5->6->7
//   seq 1 (n=12): 8-node spine + root sib #2 chain (3 nodes) + depth-1 sib #2 leaf (1 node)
//   seq 2 (n=16): 8-node spine + root sib #2 (3) + depth-1 sib #2 (2) + root sib #3 (2) + depth-1 sib #3 (1)
//   seq 3 (n=12): 8-node spine + root sib #2 (2) + root sib #3 (1) + depth-1 sib #2 (1)
std::vector<p::PolyTreeSpec16> make_asymmetric_4seq_trees16() {
    std::vector<p::PolyTreeSpec16> v = {
        make_tree16({-1, 0, 1, 2, 3, 4, 5, 6}),
        make_tree16({-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 1}),
        make_tree16({-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 1, 11, 0, 13, 1}),
        make_tree16({-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 0, 1}),
    };
    const int exp_n[4] = {8, 12, 16, 12};
    for (int i = 0; i < 4; ++i) {
        check(v[(size_t) i].n == exp_n[i], "tree16 expected node count");
        check(v[(size_t) i].max_branch_slot <= 2, "tree16 max_branch_slot <= 2");
    }
    return v;
}

// ---------------------------------------------------------------------------
// Test 1: GDN RO Multi-Seq Tree16 Parity (1-dispatch P=8/P=16 + 2-dispatch fallback, FP32 & BF16)
// ---------------------------------------------------------------------------
void test_gdn_tree16_parity(g::Stream stream) {
    constexpr int kSeqs = 4;
    constexpr int kDim = 128;
    constexpr int kVHeads = 8;
    constexpr int kKHeads = 4;
    constexpr int kConvDim = (2 * kKHeads + kVHeads) * kDim;
    constexpr int kDInner = kVHeads * kDim;
    constexpr int kQgStride = kConvDim + kDInner;
    constexpr float kEps = 1e-6f;

    const auto trees = make_asymmetric_4seq_trees16();
    int first[kSeqs]{}, rows[kSeqs]{};
    int total_rows = 0;
    for (int s = 0; s < kSeqs; ++s) {
        first[s] = total_rows;
        rows[s] = trees[(size_t) s].n;
        total_rows += rows[s];
    }
    check(total_rows == 48, "GDN total_rows == 48");

    std::mt19937 rng(0x16012026u);
    const auto qkv_gate = rand_vec(size_t(total_rows) * kQgStride, rng, -0.6f, 0.6f);
    const auto beta_alpha = rand_vec(size_t(total_rows) * 2 * kVHeads, rng, -0.5f, 0.5f);
    const auto conv_w = rand_vec(size_t(kConvDim) * 4, rng, -0.4f, 0.4f);
    const auto dt = rand_vec(kVHeads, rng, -0.3f, 0.3f);
    const auto a_vec = rand_vec(kVHeads, rng, -0.5f, -0.05f);
    const auto o_norm = rand_vec(kDim, rng, 0.5f, 1.5f);

    std::vector<std::vector<float>> past_init(kSeqs);
    std::vector<std::vector<float>> state_f32_init(kSeqs);
    std::vector<std::vector<uint16_t>> state_bf16_init(kSeqs);
    std::vector<std::vector<float>> state_bf16_deq(kSeqs);
    for (int s = 0; s < kSeqs; ++s) {
        past_init[(size_t) s] = rand_vec(size_t(kConvDim) * 3, rng, -0.4f, 0.4f);
        state_f32_init[(size_t) s] = rand_vec(size_t(kVHeads) * kDim * kDim, rng, -0.25f, 0.25f);
        state_bf16_init[(size_t) s].resize(state_f32_init[(size_t) s].size());
        state_bf16_deq[(size_t) s].resize(state_f32_init[(size_t) s].size());
        for (size_t i = 0; i < state_f32_init[(size_t) s].size(); ++i) {
            state_bf16_init[(size_t) s][i] = f32_to_bf16(state_f32_init[(size_t) s][i]);
            state_bf16_deq[(size_t) s][i] = bf16_to_f32(state_bf16_init[(size_t) s][i]);
        }
    }

    // Independent per-path FP64 CPU golden reference (traces each node's root-to-node path independently!)
    auto run_cpu_golden = [&](bool state_bf16,
                              std::vector<float>& ref_out,
                              std::vector<float>& ref_ro_qkv,
                              std::vector<float>& ref_ro_alpha,
                              std::vector<float>& ref_ro_beta) {
        ref_out.assign(size_t(total_rows) * kDInner, 0.0f);
        ref_ro_qkv.assign(size_t(total_rows) * kConvDim, 0.0f);
        ref_ro_alpha.assign(size_t(total_rows) * kVHeads, 0.0f);
        ref_ro_beta.assign(size_t(total_rows) * kVHeads, 0.0f);

        const double q_scale = 1.0 / std::sqrt(double(kDim));
        for (int si = 0; si < kSeqs; ++si) {
            const auto& ts = trees[(size_t) si];
            const auto& s_init = state_bf16 ? state_bf16_deq[(size_t) si] : state_f32_init[(size_t) si];
            for (int u = 0; u < ts.n; ++u) {
                const int dep = ts.depth[u];
                // Independent per-path state & conv history
                std::vector<double> past_cur(past_init[(size_t) si].begin(), past_init[(size_t) si].end());
                std::vector<double> st_cur(s_init.begin(), s_init.end());

                std::vector<double> qy(size_t(kKHeads) * kDim, 0.0);
                std::vector<double> ky(size_t(kKHeads) * kDim, 0.0);
                std::vector<double> vy(size_t(kVHeads) * kDim, 0.0);
                std::vector<double> o_raw(size_t(kDInner), 0.0);

                for (int step = 0; step <= dep; ++step) {
                    const int node = ts.anc[u][step];
                    const int row = first[si] + node;
                    const float* qg = qkv_gate.data() + size_t(row) * kQgStride;
                    // Conv + SiLU on all conv_dim channels
                    std::vector<double> conv_y(kConvDim, 0.0);
                    for (int c = 0; c < kConvDim; ++c) {
                        const double xr = double(qg[c]);
                        const float* wc = conv_w.data() + size_t(c) * 4;
                        double* ps = past_cur.data() + size_t(c) * 3;
                        const double sum = ps[0] * double(wc[0]) + ps[1] * double(wc[1]) +
                                           ps[2] * double(wc[2]) + xr * double(wc[3]);
                        ps[0] = ps[1];
                        ps[1] = ps[2];
                        ps[2] = xr;
                        conv_y[(size_t) c] = sum * sig_d(sum);
                    }
                    // L2 norm Q and K per k_head
                    for (int hk = 0; hk < kKHeads; ++hk) {
                        double qss = 0.0, kss = 0.0;
                        for (int d = 0; d < kDim; ++d) {
                            const double qv = conv_y[size_t(hk * kDim + d)];
                            const double kv = conv_y[size_t((kKHeads + hk) * kDim + d)];
                            qss += qv * qv;
                            kss += kv * kv;
                        }
                        const double qinv = (1.0 / std::sqrt(qss + double(kEps))) * q_scale;
                        const double kinv = 1.0 / std::sqrt(kss + double(kEps));
                        for (int d = 0; d < kDim; ++d) {
                            qy[size_t(hk * kDim + d)] = conv_y[size_t(hk * kDim + d)] * qinv;
                            ky[size_t(hk * kDim + d)] = conv_y[size_t((kKHeads + hk) * kDim + d)] * kinv;
                        }
                    }
                    for (int h = 0; h < kVHeads; ++h) {
                        for (int d = 0; d < kDim; ++d) {
                            vy[size_t(h * kDim + d)] = conv_y[size_t((2 * kKHeads + h) * kDim + d)];
                        }
                    }
                    // Delta rule update
                    const float* ba = beta_alpha.data() + size_t(row) * (2 * kVHeads);
                    for (int h = 0; h < kVHeads; ++h) {
                        const int hk = h % kKHeads;
                        const double g = double(ba[kVHeads + h]) + double(dt[(size_t) h]);
                        const double sp = (g > 20.0) ? g : std::log(1.0 + std::exp(g));
                        const double dc = std::exp(sp * double(a_vec[(size_t) h]));
                        const double sh = sig_d(double(ba[h]));
                        if (step == dep) {
                            ref_ro_alpha[size_t(row * kVHeads + h)] = float(dc);
                            ref_ro_beta[size_t(row * kVHeads + h)] = float(sh);
                        }
                        for (int j = 0; j < kDim; ++j) {
                            double* srow = st_cur.data() + size_t(h * kDim + j) * kDim;
                            double sk = 0.0;
                            for (int k = 0; k < kDim; ++k) sk += dc * srow[k] * ky[size_t(hk * kDim + k)];
                            const double delta = (vy[size_t(h * kDim + j)] - sk) * sh;
                            double o = 0.0;
                            for (int k = 0; k < kDim; ++k) {
                                srow[k] = dc * srow[k] + ky[size_t(hk * kDim + k)] * delta;
                                o += srow[k] * qy[size_t(hk * kDim + k)];
                            }
                            o_raw[size_t(h * kDim + j)] = o;
                        }
                    }
                    if (step == dep) {
                        for (int hk = 0; hk < kKHeads; ++hk) {
                            for (int d = 0; d < kDim; ++d) {
                                ref_ro_qkv[size_t(row * kConvDim + hk * kDim + d)] = float(qy[size_t(hk * kDim + d)]);
                                ref_ro_qkv[size_t(row * kConvDim + (kKHeads + hk) * kDim + d)] =
                                    float(ky[size_t(hk * kDim + d)]);
                            }
                        }
                        for (int h = 0; h < kVHeads; ++h) {
                            for (int d = 0; d < kDim; ++d) {
                                ref_ro_qkv[size_t(row * kConvDim + (2 * kKHeads + h) * kDim + d)] =
                                    float(vy[size_t(h * kDim + d)]);
                            }
                        }
                        // RMSNorm + o_norm * sigmoid(z)
                        for (int h = 0; h < kVHeads; ++h) {
                            double os = 0.0;
                            for (int d = 0; d < kDim; ++d) {
                                const double o = o_raw[size_t(h * kDim + d)];
                                os += o * o;
                            }
                            const double rinv = 1.0 / std::sqrt(os / double(kDim) + double(kEps));
                            for (int d = 0; d < kDim; ++d) {
                                const double z = double(qg[kConvDim + h * kDim + d]);
                                const double y = o_raw[size_t(h * kDim + d)] * rinv * double(o_norm[(size_t) d]) * sig_d(z);
                                ref_out[size_t(row * kDInner + h * kDim + d)] = float(y);
                            }
                        }
                    }
                }
            }
        }
    };

    Buffer d_qg(qkv_gate), d_ba(beta_alpha), d_cw(conv_w), d_dt(dt), d_av(a_vec), d_on(o_norm);
    Buffer d_trees(sizeof(p::PolyTreeSpec16) * kSeqs);
    d_trees.put(trees.data(), sizeof(p::PolyTreeSpec16) * kSeqs);

    std::vector<std::unique_ptr<Buffer>> d_past(kSeqs), d_st_f32(kSeqs), d_st_bf16(kSeqs);
    for (int s = 0; s < kSeqs; ++s) {
        d_past[(size_t) s] = std::make_unique<Buffer>(past_init[(size_t) s]);
        d_st_f32[(size_t) s] = std::make_unique<Buffer>(state_f32_init[(size_t) s]);
        d_st_bf16[(size_t) s] = std::make_unique<Buffer>(state_bf16_init[(size_t) s].size() * 2u);
        d_st_bf16[(size_t) s]->put(state_bf16_init[(size_t) s].data(), state_bf16_init[(size_t) s].size() * 2u);
    }

    Buffer d_ro_raw(size_t(total_rows) * kConvDim * 4u);
    Buffer d_ro_qkv(size_t(total_rows) * kConvDim * 4u);
    Buffer d_ro_alpha(size_t(total_rows) * kVHeads * 4u);
    Buffer d_ro_beta(size_t(total_rows) * kVHeads * 4u);
    Buffer d_gated(size_t(total_rows) * kDInner * 4u);
    Buffer d_out_xh(size_t(total_rows) * kDInner * 2u);
    Buffer d_head_done(size_t(kSeqs) * kVHeads * 32u * 4u);
    const std::vector<uint32_t> zeros_hd(size_t(kSeqs) * kVHeads * 32u, 0u);

    auto check_ro_untouched = [&](bool state_bf16, const char* tag) {
        for (int s = 0; s < kSeqs; ++s) {
            const auto got_p = d_past[(size_t) s]->read<float>(past_init[(size_t) s].size());
            check(std::memcmp(got_p.data(), past_init[(size_t) s].data(), got_p.size() * 4u) == 0, tag);
            if (state_bf16) {
                const auto got_s = d_st_bf16[(size_t) s]->read<uint16_t>(state_bf16_init[(size_t) s].size());
                check(std::memcmp(got_s.data(), state_bf16_init[(size_t) s].data(), got_s.size() * 2u) == 0, tag);
            } else {
                const auto got_s = d_st_f32[(size_t) s]->read<float>(state_f32_init[(size_t) s].size());
                check(std::memcmp(got_s.data(), state_f32_init[(size_t) s].data(), got_s.size() * 4u) == 0, tag);
            }
        }
    };

    for (bool state_bf16 : {false, true}) {
        std::vector<float> ref_out, ref_ro_qkv, ref_ro_alpha, ref_ro_beta;
        run_cpu_golden(state_bf16, ref_out, ref_ro_qkv, ref_ro_alpha, ref_ro_beta);

        p::Q4GdnRoSeqs segs{};
        segs.n = kSeqs;
        int tree_idx[kSeqs] = {0, 1, 2, 3};
        for (int s = 0; s < kSeqs; ++s) {
            segs.first[s] = first[s];
            segs.rows[s] = rows[s];
            segs.past[s] = d_past[(size_t) s]->as<float>();
            segs.state[s] = state_bf16 ? d_st_bf16[(size_t) s]->as<float>() : d_st_f32[(size_t) s]->as<float>();
        }

        // 1-dispatch fused P=8 and P=16
        for (int p_tiles : {8, 16}) {
            d_head_done.put(zeros_hd.data(), zeros_hd.size() * 4u);
            const bool ok = md::batch_tree16_gdn_fused_ro_seqs_raw(
                p_tiles, state_bf16,
                d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), segs,
                d_ro_raw.as<float>(), d_ro_qkv.as<float>(), d_ro_alpha.as<float>(), d_ro_beta.as<float>(),
                d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(),
                d_gated.as<float>(), d_out_xh.as<void>(), d_head_done.as<uint32_t>(),
                d_trees.as<p::PolyTreeSpec16>(), tree_idx,
                kDim, kVHeads, kKHeads, total_rows, kEps, stream);
            ck(g::stream_synchronize(stream));
            check(ok, "1-dispatch fused GDN tree16 launched");

            const auto got_xh = d_out_xh.read<uint16_t>(ref_out.size());
            float max_xh = 0.0f;
            for (size_t i = 0; i < ref_out.size(); ++i) {
                max_xh = std::max(max_xh, std::fabs(fp16_to_f32(got_xh[i]) - ref_out[i]));
            }
            const auto got_qkv = d_ro_qkv.read<float>(ref_ro_qkv.size());
            float max_qkv = 0.0f;
            for (size_t i = 0; i < ref_ro_qkv.size(); ++i) {
                max_qkv = std::max(max_qkv, std::fabs(got_qkv[i] - ref_ro_qkv[i]));
            }
            const auto got_hd = d_head_done.read<uint32_t>(zeros_hd.size());
            bool hd_zero = true;
            for (uint32_t v : got_hd) if (v != 0u) hd_zero = false;
            std::printf("[INFO] GDN 1-disp P=%d bf16=%d: max_xh=%.5f max_qkv=%.6f hd_zero=%d\n",
                        p_tiles, int(state_bf16), max_xh, max_qkv, int(hd_zero));
            check(max_xh < 1e-2f, "GDN 1-disp out_xh max err < 1e-2");
            check(max_qkv < 1e-3f, "GDN 1-disp ro_qkv max err < 1e-3");
            check(hd_zero, "GDN 1-disp head_done cleanly reset to 0");
            check_ro_untouched(state_bf16, "GDN 1-disp state/past strictly RO");
        }

        // 2-dispatch generic fallback
        {
            p::Q4GdnRoSeqsTree16 tsegs{};
            tsegs.base = segs;
            tsegs.d_trees = d_trees.as<p::PolyTreeSpec16>();
            for (int s = 0; s < kSeqs; ++s) tsegs.tree_idx[s] = s;
            p::q4_gdn_decode_fused_ro_seqs_tree16(
                d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), tsegs,
                d_ro_raw.as<float>(), d_ro_qkv.as<float>(), d_ro_alpha.as<float>(), d_ro_beta.as<float>(),
                d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(),
                d_gated.as<float>(), nullptr,
                kDim, kVHeads, kKHeads, total_rows, kEps, stream, state_bf16);
            ck(g::stream_synchronize(stream));
            const auto got_out = d_gated.read<float>(ref_out.size());
            float max_out = 0.0f;
            for (size_t i = 0; i < ref_out.size(); ++i) {
                max_out = std::max(max_out, std::fabs(got_out[i] - ref_out[i]));
            }
            std::printf("[INFO] GDN 2-disp fallback bf16=%d: max_out=%.6f\n", int(state_bf16), max_out);
            check(max_out < 1e-3f, "GDN 2-disp fallback FP32 out max err < 1e-3");
            check_ro_untouched(state_bf16, "GDN 2-disp state/past strictly RO");
        }
    }
}

// ---------------------------------------------------------------------------
// Test 2: PLE RO Multi-Seq Tree16 Parity
// ---------------------------------------------------------------------------
void test_ple_tree16_parity(g::Stream stream) {
    constexpr int kSeqs = 4;
    constexpr int kChannels = 256;
    constexpr int kConvK = 4;
    constexpr int kDil = 3;
    constexpr int kHlen = (kConvK - 1) * kDil;  // 9

    const auto trees = make_asymmetric_4seq_trees16();
    int first[kSeqs]{}, rows[kSeqs]{};
    int total_rows = 0;
    for (int s = 0; s < kSeqs; ++s) {
        first[s] = total_rows;
        rows[s] = trees[(size_t) s].n;
        total_rows += rows[s];
    }

    std::mt19937 rng(0x26022026u);
    const auto conv_in = rand_vec(size_t(total_rows) * kChannels, rng, -0.7f, 0.7f);
    const auto gated = rand_vec(size_t(total_rows) * kChannels, rng, -0.5f, 0.5f);
    const auto w_conv = rand_vec(size_t(kChannels) * kConvK, rng, -0.4f, 0.4f);
    const auto hidden_init = rand_vec(size_t(total_rows) * kChannels, rng, -0.5f, 0.5f);
    std::vector<std::vector<float>> hist_init(kSeqs);
    for (int s = 0; s < kSeqs; ++s) hist_init[(size_t) s] = rand_vec(size_t(kChannels) * kHlen, rng, -0.5f, 0.5f);

    // CPU golden reference (per-path)
    std::vector<float> ref_hidden = hidden_init;
    for (int si = 0; si < kSeqs; ++si) {
        const auto& ts = trees[(size_t) si];
        for (int c = 0; c < kChannels; ++c) {
            for (int u = 0; u < ts.n; ++u) {
                const int dep = ts.depth[u];
                double sum = 0.0;
                for (int k = 0; k < kConvK - 1; ++k) {
                    const int lag = (kConvK - 1 - k) * kDil;
                    const double tap = (dep >= lag)
                                           ? double(conv_in[size_t(first[si] + ts.anc[u][dep - lag]) * kChannels + size_t(c)])
                                           : double(hist_init[(size_t) si][size_t(c * kHlen + kHlen + dep - lag)]);
                    sum += tap * double(w_conv[size_t(c * kConvK + k)]);
                }
                const size_t idx = size_t(first[si] + u) * kChannels + size_t(c);
                sum += double(conv_in[idx]) * double(w_conv[size_t(c * kConvK + (kConvK - 1))]);
                ref_hidden[idx] = float(double(hidden_init[idx]) + double(gated[idx]) + sum * sig_d(sum));
            }
        }
    }

    Buffer d_in(conv_in), d_gated(gated), d_wc(w_conv), d_ro_in(conv_in.size() * 4u), d_hidden(hidden_init);
    Buffer d_trees(sizeof(p::PolyTreeSpec16) * kSeqs);
    d_trees.put(trees.data(), sizeof(p::PolyTreeSpec16) * kSeqs);
    std::vector<std::unique_ptr<Buffer>> d_hist(kSeqs);
    p::Q4PleRoSeqsTree16 segs{};
    segs.base.n = kSeqs;
    segs.d_trees = d_trees.as<p::PolyTreeSpec16>();
    for (int s = 0; s < kSeqs; ++s) {
        d_hist[(size_t) s] = std::make_unique<Buffer>(hist_init[(size_t) s]);
        segs.base.first[s] = first[s];
        segs.base.rows[s] = rows[s];
        segs.base.hist[s] = d_hist[(size_t) s]->as<float>();
        segs.tree_idx[s] = s;
    }

    p::q4_ple_ro_seqs_tree16(d_in.as<float>(), d_gated.as<float>(), d_wc.as<float>(), segs,
                             d_ro_in.as<float>(), d_hidden.as<float>(),
                             kChannels, kConvK, kDil, total_rows, stream);
    ck(g::stream_synchronize(stream));

    const auto got_h = d_hidden.read<float>(ref_hidden.size());
    const auto got_ro = d_ro_in.read<float>(conv_in.size());
    float max_h = 0.0f;
    for (size_t i = 0; i < ref_hidden.size(); ++i) max_h = std::max(max_h, std::fabs(got_h[i] - ref_hidden[i]));
    check(max_h < 1e-4f, "PLE tree16 hidden max err < 1e-4");
    check(std::memcmp(got_ro.data(), conv_in.data(), conv_in.size() * 4u) == 0, "PLE tree16 ro_in bit-exact");
    for (int s = 0; s < kSeqs; ++s) {
        const auto gh = d_hist[(size_t) s]->read<float>(hist_init[(size_t) s].size());
        check(std::memcmp(gh.data(), hist_init[(size_t) s].data(), gh.size() * 4u) == 0, "PLE hist strictly RO");
    }
    std::printf("[PASS] PLE Tree16 parity (R=48, max_err=%.6f, hist RO)\n", max_h);
}

// ---------------------------------------------------------------------------
// Test 3: QSA 4 Kernels Tree16 Parity (stash_pool, score_spec, dense_sel, remap_sel_ids)
// ---------------------------------------------------------------------------
void test_qsa_tree16_parity(g::Stream stream) {
    constexpr int kSeqs = 4;
    constexpr int kIdxDim = 128;
    constexpr int kIdxBlock = 4;
    constexpr int kIdxHeads = 4;
    constexpr int kNRot = 64;
    constexpr int kRawRing = 128;
    constexpr float kThetaScale = 0.72f;
    constexpr float kEps = 1e-6f;
    constexpr int kSelCap = 256;
    constexpr int kMaxBlocks = 64;
    constexpr int kScoreStride = 64;

    const auto trees = make_asymmetric_4seq_trees16();
    // Choose p0 across sequences to hit every mod-4 phase (0, 1, 2, 3) and wrap across the 128-row idx_raw_ring boundary!
    const int64_t p0_seq[kSeqs] = {12, 125, 126, 127};
    const int64_t t0_seq[kSeqs] = {100, 200, 300, 400};

    int first[kSeqs]{}, rows[kSeqs]{};
    int total_rows = 0;
    std::vector<long long> at_host;
    for (int s = 0; s < kSeqs; ++s) {
        first[s] = total_rows;
        rows[s] = trees[(size_t) s].n;
        total_rows += rows[s];
        for (int u = 0; u < trees[(size_t) s].n; ++u) {
            const int dep = trees[(size_t) s].depth[u];
            at_host.push_back(p0_seq[s] + dep);
            at_host.push_back(t0_seq[s] + dep);
        }
    }

    std::mt19937 rng(0x36032026u);
    const auto idx_kraw = rand_vec(size_t(total_rows) * kIdxDim, rng, -0.6f, 0.6f);
    const auto w_k_norm = rand_vec(kIdxDim, rng, 0.5f, 1.5f);
    const auto idx_q = rand_vec(size_t(total_rows) * kIdxHeads * kIdxDim, rng, -0.5f, 0.5f);
    std::vector<std::vector<float>> raw_rings(kSeqs);
    for (int s = 0; s < kSeqs; ++s) raw_rings[(size_t) s] = rand_vec(size_t(kRawRing) * kIdxDim, rng, -0.6f, 0.6f);

    Buffer d_trees(sizeof(p::PolyTreeSpec16) * kSeqs);
    d_trees.put(trees.data(), sizeof(p::PolyTreeSpec16) * kSeqs);
    Buffer d_at(at_host.size() * sizeof(long long));
    d_at.put(at_host.data(), at_host.size() * sizeof(long long));
    Buffer d_kraw(idx_kraw), d_wkn(w_k_norm), d_idxq(idx_q);
    Buffer d_ro_kraw(idx_kraw.size() * 4u);
    Buffer d_spec_pool(size_t(total_rows) * kIdxDim * 4u);
    const std::vector<float> zero_pool(size_t(total_rows) * kIdxDim, 0.0f);
    d_spec_pool.put(zero_pool.data(), zero_pool.size() * 4u);

    std::vector<std::unique_ptr<Buffer>> d_rings(kSeqs);
    const float* ring_ptrs[kSeqs]{};
    p::Q4Tree16SeqsDesc desc{};
    desc.n_seqs = kSeqs;
    desc.at = d_at.as<long long>();
    desc.d_trees = d_trees.as<p::PolyTreeSpec16>();
    for (int s = 0; s < kSeqs; ++s) {
        d_rings[(size_t) s] = std::make_unique<Buffer>(raw_rings[(size_t) s]);
        ring_ptrs[s] = d_rings[(size_t) s]->as<float>();
        desc.first[s] = first[s];
        desc.rows[s] = rows[s];
        desc.tree_idx[s] = s;
    }

    // 3A: idx_stash_pool_seqs
    p::q4_tree16_idx_stash_pool_seqs(d_kraw.as<float>(), d_wkn.as<float>(), ring_ptrs,
                                     d_ro_kraw.as<float>(), d_spec_pool.as<float>(), desc,
                                     kIdxDim, kIdxBlock, kNRot, kThetaScale, 0, total_rows, kEps, stream);
    ck(g::stream_synchronize(stream));

    const auto got_ro_kraw = d_ro_kraw.read<float>(idx_kraw.size());
    check(std::memcmp(got_ro_kraw.data(), idx_kraw.data(), idx_kraw.size() * 4u) == 0, "QSA ro_kraw bit-exact");

    std::vector<float> ref_pool(size_t(total_rows) * kIdxDim, 0.0f);
    for (int si = 0; si < kSeqs; ++si) {
        const auto& ts = trees[(size_t) si];
        const int64_t p0 = p0_seq[si];
        const int64_t t0 = t0_seq[si];
        for (int u = 0; u < ts.n; ++u) {
            const int dep = ts.depth[u];
            const int64_t pu = p0 + dep;
            if (pu < kIdxBlock - 1 || (pu % kIdxBlock) != kIdxBlock - 1) continue;
            std::vector<double> mean(kIdxDim, 0.0);
            for (int k = 0; k < kIdxBlock; ++k) {
                const int64_t pk = pu - (kIdxBlock - 1 - k);
                const float* src = (pk >= p0)
                                       ? (idx_kraw.data() + size_t(first[si] + ts.anc[u][pk - p0]) * kIdxDim)
                                       : (raw_rings[(size_t) si].data() + size_t(pk & (kRawRing - 1)) * kIdxDim);
                for (int d = 0; d < kIdxDim; ++d) mean[(size_t) d] += double(src[d]);
            }
            double ss = 0.0;
            for (int d = 0; d < kIdxDim; ++d) {
                mean[(size_t) d] /= double(kIdxBlock);
                ss += mean[(size_t) d] * mean[(size_t) d];
            }
            const double inv = 1.0 / std::sqrt(ss / double(kIdxDim) + double(kEps));
            std::vector<double> vec(kIdxDim);
            for (int d = 0; d < kIdxDim; ++d) vec[(size_t) d] = mean[(size_t) d] * inv * double(w_k_norm[(size_t) d]);
            const int64_t turn_first = t0 + dep - (kIdxBlock - 1);
            const int half_rot = kNRot / 2;
            float* dst = ref_pool.data() + size_t(first[si] + u) * kIdxDim;
            for (int d = 0; d < half_rot; ++d) {
                const double theta = double(turn_first) * std::pow(double(kThetaScale), double(d));
                const double c = std::cos(theta);
                const double s = std::sin(theta);
                dst[d] = float(vec[(size_t) d] * c - vec[(size_t) (d + half_rot)] * s);
                dst[d + half_rot] = float(vec[(size_t) d] * s + vec[(size_t) (d + half_rot)] * c);
            }
            for (int d = kNRot; d < kIdxDim; ++d) dst[d] = float(vec[(size_t) d]);
        }
    }
    const auto got_pool = d_spec_pool.read<float>(ref_pool.size());
    float max_pool = 0.0f;
    for (size_t i = 0; i < ref_pool.size(); ++i) max_pool = std::max(max_pool, std::fabs(got_pool[i] - ref_pool[i]));
    check(max_pool < 1e-4f, "QSA idx_stash_pool spec_pool max err < 1e-4");

    // 3B: qsa_score_spec_seqs
    std::vector<float> score_init(size_t(total_rows) * kScoreStride, -7.25f);
    Buffer d_score(score_init);
    p::q4_tree16_qsa_score_spec_seqs(d_idxq.as<float>(), d_spec_pool.as<float>(), d_score.as<float>(),
                                     desc, kScoreStride, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock, total_rows, stream);
    ck(g::stream_synchronize(stream));

    std::vector<float> ref_score = score_init;
    const double inv_sqrt_d = 1.0 / std::sqrt(double(kIdxDim));
    for (int si = 0; si < kSeqs; ++si) {
        const auto& ts = trees[(size_t) si];
        const int64_t p0 = p0_seq[si];
        const int64_t n_comm = p0 / kIdxBlock;
        for (int u = 0; u < ts.n; ++u) {
            const int r = first[si] + u;
            const int dep = ts.depth[u];
            const int64_t nv = (p0 + dep + 1) / kIdxBlock;
            for (int64_t blk = n_comm; blk < nv && blk < kMaxBlocks; ++blk) {
                const int d_end = int((blk + 1) * kIdxBlock - 1 - p0);
                const int v = ts.anc[u][d_end];
                const float* kb = ref_pool.data() + size_t(first[si] + v) * kIdxDim;
                double total = 0.0;
                for (int h = 0; h < kIdxHeads; ++h) {
                    const float* qh = idx_q.data() + size_t(r * kIdxHeads + h) * kIdxDim;
                    double dot = 0.0;
                    for (int d = 0; d < kIdxDim; ++d) dot += double(kb[d]) * double(qh[d]);
                    if (dot > 0.0) total += dot;
                }
                ref_score[size_t(r * kScoreStride + blk)] = float(total * inv_sqrt_d);
            }
        }
    }
    const auto got_score = d_score.read<float>(ref_score.size());
    float max_sc = 0.0f;
    for (size_t i = 0; i < ref_score.size(); ++i) max_sc = std::max(max_sc, std::fabs(got_score[i] - ref_score[i]));
    check(max_sc < 1e-4f, "QSA score_spec_seqs max err < 1e-4");

    // 3C: build_dense_sel_seqs (100% exact)
    Buffer d_sel_ids(size_t(total_rows) * kSelCap * 4u);
    Buffer d_sel_cnt(size_t(total_rows) * 4u);
    p::q4_tree16_build_dense_sel_seqs(desc, d_sel_ids.as<int32_t>(), kSelCap, d_sel_cnt.as<int32_t>(),
                                      total_rows, stream);
    ck(g::stream_synchronize(stream));
    const auto got_dense_ids = d_sel_ids.read<int32_t>(size_t(total_rows) * kSelCap);
    const auto got_dense_cnt = d_sel_cnt.read<int32_t>(size_t(total_rows));
    for (int si = 0; si < kSeqs; ++si) {
        const auto& ts = trees[(size_t) si];
        const int p0 = int(p0_seq[si]);
        for (int u = 0; u < ts.n; ++u) {
            const int r = first[si] + u;
            const int dep = ts.depth[u];
            const int exp_cnt = p0 + dep + 1;
            check(got_dense_cnt[(size_t) r] == exp_cnt, "QSA dense sel_count exact");
            for (int k = 0; k < p0; ++k) {
                check(got_dense_ids[size_t(r * kSelCap + k)] == k, "QSA dense committed slot exact");
            }
            for (int k = 0; k <= dep; ++k) {
                check(got_dense_ids[size_t(r * kSelCap + p0 + k)] == p0 + ts.anc[u][k],
                      "QSA dense tree ancestor slot exact");
            }
        }
    }

    // 3D: remap_sel_ids_seqs (committed + valid spec + out-of-range spec compaction -> 100% exact)
    std::vector<int32_t> remap_in_ids(size_t(total_rows) * kSelCap, -1);
    std::vector<int32_t> remap_in_cnt(size_t(total_rows), 0);
    std::vector<std::vector<int32_t>> remap_exp(static_cast<size_t>(total_rows));
    for (int si = 0; si < kSeqs; ++si) {
        const auto& ts = trees[(size_t) si];
        const int p0 = int(p0_seq[si]);
        for (int u = 0; u < ts.n; ++u) {
            const int r = first[si] + u;
            const int dep = ts.depth[u];
            std::vector<int32_t> raw;
            // Committed slots + all speculative slots [p0 .. p0 + dep + 2] (last 2 invalid!)
            for (int c = 0; c < p0; c += 3) raw.push_back(c);
            for (int d = 0; d <= dep + 2; ++d) raw.push_back(p0 + d);
            remap_in_cnt[(size_t) r] = int32_t(raw.size());
            for (size_t j = 0; j < raw.size(); ++j) {
                remap_in_ids[size_t(r * kSelCap) + j] = raw[j];
                if (raw[j] < p0) remap_exp[(size_t) r].push_back(raw[j]);
                else if (raw[j] <= p0 + dep) remap_exp[(size_t) r].push_back(p0 + ts.anc[u][raw[j] - p0]);
            }
        }
    }
    d_sel_ids.put(remap_in_ids.data(), remap_in_ids.size() * 4u);
    d_sel_cnt.put(remap_in_cnt.data(), remap_in_cnt.size() * 4u);
    p::q4_tree16_remap_sel_ids_seqs(d_sel_ids.as<int32_t>(), d_sel_cnt.as<int32_t>(), desc,
                                    kSelCap, total_rows, stream);
    ck(g::stream_synchronize(stream));
    const auto got_rm_ids = d_sel_ids.read<int32_t>(remap_in_ids.size());
    const auto got_rm_cnt = d_sel_cnt.read<int32_t>(size_t(total_rows));
    for (int r = 0; r < total_rows; ++r) {
        const auto& exp = remap_exp[(size_t) r];
        check(got_rm_cnt[(size_t) r] == int32_t(exp.size()), "QSA remap sel_count exact after invalid compaction");
        for (size_t j = 0; j < exp.size(); ++j) {
            check(got_rm_ids[size_t(r * kSelCap) + j] == exp[j], "QSA remap physical slot exact");
        }
    }
    std::printf("[PASS] QSA 4 Tree16 kernels parity (R=48, pool_err=%.6f, score_err=%.6f, dense+remap 100%% exact)\n",
                max_pool, max_sc);
}

// ---------------------------------------------------------------------------
// Test 4: 2-Stage Adjoint RO GDN Tree16 Parity (linear, max_branch_slot=2/4/7;
//         4x12=48, 4x16=64, 16x4=64; P=8 & P=16; FP32 & BF16)
// ---------------------------------------------------------------------------
struct ScopedAdjointOverrides {
    ScopedAdjointOverrides() {
        p::metal_dense_a10_set_override(1);
        p::metal_gdn_a10_set_override(2);
        p::metal_gdn_a10_set_seqs_adjoint_override(1);
    }
    ~ScopedAdjointOverrides() {
        p::metal_gdn_a10_set_seqs_adjoint_override(-1);
        p::metal_gdn_a10_set_override(-1);
        p::metal_dense_a10_set_override(-1);
    }
    ScopedAdjointOverrides(const ScopedAdjointOverrides&) = delete;
    ScopedAdjointOverrides& operator=(const ScopedAdjointOverrides&) = delete;
};

struct ScopedHwTopoAutotune {
    ScopedHwTopoAutotune(const md::MetalHwTopo* topo, int autotune_mode) {
        md::set_hw_topo_override_for_test(topo);
        md::set_metal_autotune_override_for_test(autotune_mode);
    }
    ~ScopedHwTopoAutotune() {
        md::set_metal_autotune_override_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
    }
    ScopedHwTopoAutotune(const ScopedHwTopoAutotune&) = delete;
    ScopedHwTopoAutotune& operator=(const ScopedHwTopoAutotune&) = delete;
};

inline md::MetalHwTopo make_synth_apple10_topo(int gpu_cores, uint64_t ram_gib) {
    md::MetalHwTopo t{};
    t.is_apple10 = true;
    t.is_apple11 = false;
    t.gpu_gen = 17;
    t.gpu_cores = gpu_cores;
    t.host_ram_bytes = ram_gib << 30;
    t.working_set_bytes = (ram_gib * 3ULL / 4ULL) << 30;
    t.from_iokit = true;
    return t;
}

void run_gdn_tree16_adjoint_case(g::Stream stream, const char* label,
                                 const std::vector<p::PolyTreeSpec16>& trees, uint32_t seed,
                                 int v_heads = 8,
                                 const std::vector<int>* seg_rows_override = nullptr) {
    constexpr int kDim = 128;
    const int kVHeads = v_heads;
    constexpr int kKHeads = 4;
    const int kConvDim = (2 * kKHeads + kVHeads) * kDim;
    const int kDInner = kVHeads * kDim;
    const int kQgStride = kConvDim + kDInner;
    constexpr float kEps = 1e-6f;

    const int n_seqs = int(trees.size());
    std::vector<int> first((size_t) n_seqs, 0), rows((size_t) n_seqs, 0);
    int total_rows = 0;
    bool has_truncated = false;
    for (int s = 0; s < n_seqs; ++s) {
        first[(size_t) s] = total_rows;
        rows[(size_t) s] = seg_rows_override ? (*seg_rows_override)[(size_t) s] : int(trees[(size_t) s].n);
        check(trees[(size_t) s].n >= 1 && int(trees[(size_t) s].n) <= rows[(size_t) s] && rows[(size_t) s] <= 16,
              "Tree16 Adjoint valid tree n <= srows <= 16");
        if (int(trees[(size_t) s].n) < rows[(size_t) s]) has_truncated = true;
        total_rows += rows[(size_t) s];
    }

    std::mt19937 rng(seed);
    const auto qkv_gate = rand_vec(size_t(total_rows) * kQgStride, rng, -0.6f, 0.6f);
    const auto beta_alpha = rand_vec(size_t(total_rows) * 2 * kVHeads, rng, -0.5f, 0.5f);
    const auto conv_w = rand_vec(size_t(kConvDim) * 4, rng, -0.4f, 0.4f);
    const auto dt = rand_vec(kVHeads, rng, -0.3f, 0.3f);
    const auto a_vec = rand_vec(kVHeads, rng, -0.5f, -0.05f);
    const auto o_norm = rand_vec(kDim, rng, 0.5f, 1.5f);

    std::vector<std::vector<float>> past_init((size_t) n_seqs);
    std::vector<std::vector<float>> state_f32_init((size_t) n_seqs);
    std::vector<std::vector<uint16_t>> state_bf16_init((size_t) n_seqs);
    std::vector<std::vector<float>> state_bf16_deq((size_t) n_seqs);
    for (int s = 0; s < n_seqs; ++s) {
        past_init[(size_t) s] = rand_vec(size_t(kConvDim) * 3, rng, -0.4f, 0.4f);
        state_f32_init[(size_t) s] = rand_vec(size_t(kVHeads) * kDim * kDim, rng, -0.25f, 0.25f);
        state_bf16_init[(size_t) s].resize(state_f32_init[(size_t) s].size());
        state_bf16_deq[(size_t) s].resize(state_f32_init[(size_t) s].size());
        for (size_t i = 0; i < state_f32_init[(size_t) s].size(); ++i) {
            state_bf16_init[(size_t) s][i] = f32_to_bf16(state_f32_init[(size_t) s][i]);
            state_bf16_deq[(size_t) s][i] = bf16_to_f32(state_bf16_init[(size_t) s][i]);
        }
    }

    auto run_cpu_golden = [&](bool state_bf16,
                              std::vector<float>& ref_out,
                              std::vector<float>& ref_ro_qkv,
                              std::vector<float>& ref_ro_alpha,
                              std::vector<float>& ref_ro_beta) {
        ref_out.assign(size_t(total_rows) * kDInner, 0.0f);
        ref_ro_qkv.assign(size_t(total_rows) * kConvDim, 0.0f);
        ref_ro_alpha.assign(size_t(total_rows) * kVHeads, 0.0f);
        ref_ro_beta.assign(size_t(total_rows) * kVHeads, 0.0f);

        const double q_scale = 1.0 / std::sqrt(double(kDim));
        for (int si = 0; si < n_seqs; ++si) {
            const auto& ts = trees[(size_t) si];
            const auto& s_init = state_bf16 ? state_bf16_deq[(size_t) si] : state_f32_init[(size_t) si];
            for (int u = 0; u < ts.n; ++u) {
                const int dep = ts.depth[u];
                std::vector<double> past_cur(past_init[(size_t) si].begin(), past_init[(size_t) si].end());
                std::vector<double> st_cur(s_init.begin(), s_init.end());

                std::vector<double> qy(size_t(kKHeads) * kDim, 0.0);
                std::vector<double> ky(size_t(kKHeads) * kDim, 0.0);
                std::vector<double> vy(size_t(kVHeads) * kDim, 0.0);
                std::vector<double> o_raw(size_t(kDInner), 0.0);

                for (int step = 0; step <= dep; ++step) {
                    const int node = ts.anc[u][step];
                    const int row = first[(size_t) si] + node;
                    const float* qg = qkv_gate.data() + size_t(row) * kQgStride;
                    std::vector<double> conv_y(kConvDim, 0.0);
                    for (int c = 0; c < kConvDim; ++c) {
                        const double xr = double(qg[c]);
                        const float* wc = conv_w.data() + size_t(c) * 4;
                        double* ps = past_cur.data() + size_t(c) * 3;
                        const double sum = ps[0] * double(wc[0]) + ps[1] * double(wc[1]) +
                                           ps[2] * double(wc[2]) + xr * double(wc[3]);
                        ps[0] = ps[1];
                        ps[1] = ps[2];
                        ps[2] = xr;
                        conv_y[(size_t) c] = sum * sig_d(sum);
                    }
                    for (int hk = 0; hk < kKHeads; ++hk) {
                        double qss = 0.0, kss = 0.0;
                        for (int d = 0; d < kDim; ++d) {
                            const double qv = conv_y[size_t(hk * kDim + d)];
                            const double kv = conv_y[size_t((kKHeads + hk) * kDim + d)];
                            qss += qv * qv;
                            kss += kv * kv;
                        }
                        const double qinv = (1.0 / std::sqrt(qss + double(kEps))) * q_scale;
                        const double kinv = 1.0 / std::sqrt(kss + double(kEps));
                        for (int d = 0; d < kDim; ++d) {
                            qy[size_t(hk * kDim + d)] = conv_y[size_t(hk * kDim + d)] * qinv;
                            ky[size_t(hk * kDim + d)] = conv_y[size_t((kKHeads + hk) * kDim + d)] * kinv;
                        }
                    }
                    for (int h = 0; h < kVHeads; ++h) {
                        for (int d = 0; d < kDim; ++d) {
                            vy[size_t(h * kDim + d)] = conv_y[size_t((2 * kKHeads + h) * kDim + d)];
                        }
                    }
                    const float* ba = beta_alpha.data() + size_t(row) * (2 * kVHeads);
                    for (int h = 0; h < kVHeads; ++h) {
                        const int hk = h % kKHeads;
                        const double g = double(ba[kVHeads + h]) + double(dt[(size_t) h]);
                        const double sp = (g > 20.0) ? g : std::log(1.0 + std::exp(g));
                        const double dc = std::exp(sp * double(a_vec[(size_t) h]));
                        const double sh = sig_d(double(ba[h]));
                        if (step == dep) {
                            ref_ro_alpha[size_t(row * kVHeads + h)] = float(dc);
                            ref_ro_beta[size_t(row * kVHeads + h)] = float(sh);
                        }
                        for (int j = 0; j < kDim; ++j) {
                            double* srow = st_cur.data() + size_t(h * kDim + j) * kDim;
                            double sk = 0.0;
                            for (int k = 0; k < kDim; ++k) sk += dc * srow[k] * ky[size_t(hk * kDim + k)];
                            const double delta = (vy[size_t(h * kDim + j)] - sk) * sh;
                            double o = 0.0;
                            for (int k = 0; k < kDim; ++k) {
                                srow[k] = dc * srow[k] + ky[size_t(hk * kDim + k)] * delta;
                                o += srow[k] * qy[size_t(hk * kDim + k)];
                            }
                            o_raw[size_t(h * kDim + j)] = o;
                        }
                    }
                    if (step == dep) {
                        for (int hk = 0; hk < kKHeads; ++hk) {
                            for (int d = 0; d < kDim; ++d) {
                                ref_ro_qkv[size_t(row * kConvDim + hk * kDim + d)] = float(qy[size_t(hk * kDim + d)]);
                                ref_ro_qkv[size_t(row * kConvDim + (kKHeads + hk) * kDim + d)] =
                                    float(ky[size_t(hk * kDim + d)]);
                            }
                        }
                        for (int h = 0; h < kVHeads; ++h) {
                            for (int d = 0; d < kDim; ++d) {
                                ref_ro_qkv[size_t(row * kConvDim + (2 * kKHeads + h) * kDim + d)] =
                                    float(vy[size_t(h * kDim + d)]);
                            }
                        }
                        for (int h = 0; h < kVHeads; ++h) {
                            double os = 0.0;
                            for (int d = 0; d < kDim; ++d) {
                                const double o = o_raw[size_t(h * kDim + d)];
                                os += o * o;
                            }
                            const double rinv = 1.0 / std::sqrt(os / double(kDim) + double(kEps));
                            for (int d = 0; d < kDim; ++d) {
                                const double z = double(qg[kConvDim + h * kDim + d]);
                                const double y =
                                    o_raw[size_t(h * kDim + d)] * rinv * double(o_norm[(size_t) d]) * sig_d(z);
                                ref_out[size_t(row * kDInner + h * kDim + d)] = float(y);
                            }
                        }
                    }
                }
            }
        }
    };

    Buffer d_qg(qkv_gate), d_ba(beta_alpha), d_cw(conv_w), d_dt(dt), d_av(a_vec), d_on(o_norm);
    Buffer d_trees(sizeof(p::PolyTreeSpec16) * size_t(n_seqs));
    d_trees.put(trees.data(), sizeof(p::PolyTreeSpec16) * size_t(n_seqs));

    std::vector<std::unique_ptr<Buffer>> d_past((size_t) n_seqs), d_st_f32((size_t) n_seqs), d_st_bf16((size_t) n_seqs);
    for (int s = 0; s < n_seqs; ++s) {
        d_past[(size_t) s] = std::make_unique<Buffer>(past_init[(size_t) s]);
        d_st_f32[(size_t) s] = std::make_unique<Buffer>(state_f32_init[(size_t) s]);
        d_st_bf16[(size_t) s] = std::make_unique<Buffer>(state_bf16_init[(size_t) s].size() * 2u);
        d_st_bf16[(size_t) s]->put(state_bf16_init[(size_t) s].data(), state_bf16_init[(size_t) s].size() * 2u);
    }

    Buffer d_ro_raw(size_t(total_rows) * kConvDim * 4u);
    Buffer d_ro_qkv(size_t(total_rows) * kConvDim * 4u);
    Buffer d_ro_alpha(size_t(total_rows) * kVHeads * 4u);
    Buffer d_ro_beta(size_t(total_rows) * kVHeads * 4u);
    Buffer d_gated(size_t(total_rows) * kDInner * 4u);
    Buffer d_out_xh(size_t(total_rows) * kDInner * 2u);
    Buffer d_head_done(size_t(n_seqs) * kVHeads * 32u * 4u);
    const std::vector<uint32_t> zeros_hd(size_t(n_seqs) * kVHeads * 32u, 0u);

    auto check_ro_untouched = [&](bool state_bf16, const char* tag) {
        for (int s = 0; s < n_seqs; ++s) {
            const auto got_p = d_past[(size_t) s]->read<float>(past_init[(size_t) s].size());
            check(std::memcmp(got_p.data(), past_init[(size_t) s].data(), got_p.size() * 4u) == 0, tag);
            if (state_bf16) {
                const auto got_s = d_st_bf16[(size_t) s]->read<uint16_t>(state_bf16_init[(size_t) s].size());
                check(std::memcmp(got_s.data(), state_bf16_init[(size_t) s].data(), got_s.size() * 2u) == 0, tag);
            } else {
                const auto got_s = d_st_f32[(size_t) s]->read<float>(state_f32_init[(size_t) s].size());
                check(std::memcmp(got_s.data(), state_f32_init[(size_t) s].data(), got_s.size() * 4u) == 0, tag);
            }
        }
    };

    for (bool state_bf16 : {false, true}) {
        std::vector<float> ref_out, ref_ro_qkv, ref_ro_alpha, ref_ro_beta;
        run_cpu_golden(state_bf16, ref_out, ref_ro_qkv, ref_ro_alpha, ref_ro_beta);

        p::Q4GdnRoSeqs segs{};
        segs.n = n_seqs;
        int tree_idx[p::Q4GdnRoSeqs::kMaxSeqs]{};
        for (int s = 0; s < n_seqs; ++s) {
            segs.first[s] = first[(size_t) s];
            segs.rows[s] = rows[(size_t) s];
            segs.past[s] = d_past[(size_t) s]->as<float>();
            segs.state[s] = state_bf16 ? d_st_bf16[(size_t) s]->as<float>() : d_st_f32[(size_t) s]->as<float>();
            tree_idx[s] = s;
        }

        // GPU generic fallback reference (supports max_branch_slot <= 7)
        p::Q4GdnRoSeqsTree16 tsegs{};
        tsegs.base = segs;
        tsegs.d_trees = d_trees.as<p::PolyTreeSpec16>();
        for (int s = 0; s < n_seqs; ++s) tsegs.tree_idx[s] = s;
        p::q4_gdn_decode_fused_ro_seqs_tree16(
            d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), tsegs,
            d_ro_raw.as<float>(), d_ro_qkv.as<float>(), d_ro_alpha.as<float>(), d_ro_beta.as<float>(),
            d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(),
            d_gated.as<float>(), nullptr,
            kDim, kVHeads, kKHeads, total_rows, kEps, stream, state_bf16);
        ck(g::stream_synchronize(stream));
        const auto gpu_ref_out = d_gated.read<float>(ref_out.size());
        float max_ref_vs_cpu = 0.0f;
        for (size_t i = 0; i < ref_out.size(); ++i) {
            max_ref_vs_cpu = std::max(max_ref_vs_cpu, std::fabs(gpu_ref_out[i] - ref_out[i]));
        }
        check(max_ref_vs_cpu < 1e-3f, "Tree16 fallback GPU ref vs CPU golden < 1e-3");

        const std::vector<uint32_t> poison_gated(ref_out.size(), 0xA5A55A5Au);
        const std::vector<uint32_t> poison_hd(zeros_hd.size(), 0xDEADBEEFu);
        const std::vector<uint16_t> fill_xh(ref_out.size(), 0x3C00u);  // +1.0h sentinel
        const std::vector<float> fill_qkv(ref_ro_qkv.size(), 3.25f);
        const std::vector<float> fill_ab(ref_ro_alpha.size(), 2.5f);
        const std::vector<float> fill_gated(ref_out.size(), 4.5f);

        auto verify_padded_rows_zero = [&](const std::vector<uint16_t>& got_xh,
                                           const std::vector<float>* got_ro_raw,
                                           const std::vector<float>* got_qkv,
                                           const std::vector<float>* got_al,
                                           const std::vector<float>* got_be,
                                           const std::vector<float>* got_gated,
                                           const char* tag) {
            if (!has_truncated) return;
            bool ok_pad = true;
            for (int s = 0; s < n_seqs; ++s) {
                for (int u = int(trees[(size_t) s].n); u < rows[(size_t) s]; ++u) {
                    const int r = first[(size_t) s] + u;
                    for (int d = 0; d < kDInner; ++d) {
                        const size_t idx = size_t(r) * kDInner + size_t(d);
                        if (got_xh[idx] != 0u) ok_pad = false;
                        if (got_gated && (*got_gated)[idx] != 0.0f) ok_pad = false;
                    }
                    if (got_ro_raw && got_qkv) {
                        for (int c = 0; c < kConvDim; ++c) {
                            const size_t idx = size_t(r) * kConvDim + size_t(c);
                            if ((*got_ro_raw)[idx] != 0.0f || (*got_qkv)[idx] != 0.0f) ok_pad = false;
                        }
                    }
                    if (got_al && got_be) {
                        for (int h = 0; h < kVHeads; ++h) {
                            const size_t idx = size_t(r) * kVHeads + size_t(h);
                            if ((*got_al)[idx] != 0.0f || (*got_be)[idx] != 0.0f) ok_pad = false;
                        }
                    }
                }
            }
            check(ok_pad, tag);
        };

        for (int p_tiles : {1, 8, 16}) {
            d_out_xh.put(fill_xh.data(), fill_xh.size() * 2u);
            d_ro_raw.put(fill_qkv.data(), fill_qkv.size() * 4u);
            d_ro_qkv.put(fill_qkv.data(), fill_qkv.size() * 4u);
            d_ro_alpha.put(fill_ab.data(), fill_ab.size() * 4u);
            d_ro_beta.put(fill_ab.data(), fill_ab.size() * 4u);
            if (p_tiles == 1) {
                d_gated.put(poison_gated.data(), poison_gated.size() * 4u);
                d_head_done.put(poison_hd.data(), poison_hd.size() * 4u);
            } else {
                d_gated.put(fill_gated.data(), fill_gated.size() * 4u);
                d_head_done.put(zeros_hd.data(), zeros_hd.size() * 4u);
            }
            const bool ok = md::batch_tree16_gdn_adjoint_ro_seqs_raw(
                p_tiles, state_bf16,
                d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), segs,
                d_ro_raw.as<float>(), d_ro_qkv.as<float>(), d_ro_alpha.as<float>(), d_ro_beta.as<float>(),
                d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(),
                d_gated.as<float>(), d_out_xh.as<void>(), d_head_done.as<uint32_t>(),
                d_trees.as<p::PolyTreeSpec16>(), tree_idx,
                kDim, kVHeads, kKHeads, total_rows, kEps, stream);
            ck(g::stream_synchronize(stream));
            check(ok, "2-stage adjoint GDN tree16 raw launched");

            const auto got_xh = d_out_xh.read<uint16_t>(ref_out.size());
            float max_xh_cpu = 0.0f, max_xh_gpu = 0.0f;
            for (size_t i = 0; i < ref_out.size(); ++i) {
                const float v = fp16_to_f32(got_xh[i]);
                max_xh_cpu = std::max(max_xh_cpu, std::fabs(v - ref_out[i]));
                max_xh_gpu = std::max(max_xh_gpu, std::fabs(v - gpu_ref_out[i]));
            }
            const auto got_ro_raw = d_ro_raw.read<float>(ref_ro_qkv.size());
            const auto got_qkv = d_ro_qkv.read<float>(ref_ro_qkv.size());
            float max_qkv = 0.0f;
            for (size_t i = 0; i < ref_ro_qkv.size(); ++i) {
                max_qkv = std::max(max_qkv, std::fabs(got_qkv[i] - ref_ro_qkv[i]));
            }
            const auto got_al = d_ro_alpha.read<float>(ref_ro_alpha.size());
            const auto got_be = d_ro_beta.read<float>(ref_ro_beta.size());
            float max_ab = 0.0f;
            for (size_t i = 0; i < ref_ro_alpha.size(); ++i) {
                max_ab = std::max(max_ab, std::fabs(got_al[i] - ref_ro_alpha[i]));
                max_ab = std::max(max_ab, std::fabs(got_be[i] - ref_ro_beta[i]));
            }
            const auto got_hd = d_head_done.read<uint32_t>(zeros_hd.size());
            bool hd_ok = true;
            if (p_tiles == 1) {
                const auto got_gated_u32 = d_gated.read<uint32_t>(poison_gated.size());
                check(std::memcmp(got_gated_u32.data(), poison_gated.data(), poison_gated.size() * 4u) == 0,
                      "Tree16 Adjoint P=1 must leave gated_io poison untouched");
                hd_ok = (std::memcmp(got_hd.data(), poison_hd.data(), poison_hd.size() * 4u) == 0);
                check(hd_ok, "Tree16 Adjoint P=1 must leave head_done poison untouched");
                verify_padded_rows_zero(got_xh, &got_ro_raw, &got_qkv, &got_al, &got_be, nullptr,
                                        "Tree16 Adjoint P=1 padded rows [n_valid..srows) must be strictly zero");
            } else {
                for (uint32_t v : got_hd) if (v != 0u) hd_ok = false;
                check(hd_ok, "Tree16 Adjoint head_done reset to 0");
                const auto got_gated_f = d_gated.read<float>(ref_out.size());
                verify_padded_rows_zero(got_xh, &got_ro_raw, &got_qkv, &got_al, &got_be, &got_gated_f,
                                        "Tree16 Adjoint P=8/16 padded rows [n_valid..srows) must be strictly zero");
            }
            std::printf("[INFO] Tree16 Adjoint %s P=%d bf16=%d: max_xh_cpu=%.5f max_xh_gpu=%.5f max_qkv=%.6f max_ab=%.6f hd_ok=%d\n",
                        label, p_tiles, int(state_bf16), max_xh_cpu, max_xh_gpu, max_qkv, max_ab, int(hd_ok));
            check(max_xh_cpu < 1e-2f, "Tree16 Adjoint out_xh vs CPU golden < 1e-2");
            check(max_xh_gpu < 1e-2f, "Tree16 Adjoint out_xh vs Tree16 GPU fallback < 1e-2");
            check(max_qkv < 1e-3f, "Tree16 Adjoint ro_qkv < 1e-3");
            check(max_ab < 1e-4f, "Tree16 Adjoint ro_alpha/ro_beta < 1e-4");
            check_ro_untouched(state_bf16, "Tree16 Adjoint raw state/past strictly RO");
        }

        // High-level metal_batch_tree16_gdn_adjoint_ro_seqs API test (auto p_tiles=0 plus explicit 1/8/16)
        {
            ScopedAdjointOverrides ov;
            if (p::metal_gdn_a10_seqs_adjoint_enabled(state_bf16)) {
                p::warm_batch_tree16_scratch(size_t(total_rows) * size_t(kDInner) * 2u, stream);
                p::warm_batch_tree16_adjoint_pipelines(state_bf16);
                int max_srows = 0;
                for (int s = 0; s < n_seqs; ++s) max_srows = std::max(max_srows, segs.rows[s]);
                const bool host_fused_on = (max_srows <= 8) && md::gdn_a10_fused_policy_enabled();
                const bool host_auto_p1 = host_fused_on
                                              ? (md::gdn_a10_fused_seqs_select_p(n_seqs, md::hw_topo()) == 1)
                                              : ((n_seqs * kVHeads >= 256) && md::metal_autotune_enabled() &&
                                                 md::is_apple10_ultra_96g_tier(md::hw_topo()));
                for (int p_tiles : {0, 1, 8, 16}) {
                    const bool expect_p1 = (p_tiles == 1) || (p_tiles == 0 && host_auto_p1);
                    d_gated.put(poison_gated.data(), poison_gated.size() * 4u);
                    void* xh_ptr = p::metal_batch_tree16_gdn_adjoint_ro_seqs(
                        d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), segs,
                        d_ro_raw.as<float>(), d_ro_qkv.as<float>(), d_ro_alpha.as<float>(), d_ro_beta.as<float>(),
                        d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(), d_gated.as<float>(),
                        d_trees.as<p::PolyTreeSpec16>(), tree_idx,
                        kDim, kVHeads, kKHeads, total_rows, kEps, stream, state_bf16, p_tiles);
                    ck(g::stream_synchronize(stream));
                    check(xh_ptr != nullptr, "Apple10 high-level metal_batch_tree16_gdn_adjoint_ro_seqs non-null");
                    if (xh_ptr) {
                        check((reinterpret_cast<uintptr_t>(xh_ptr) & 15ULL) == 0ULL,
                              "Apple10 high-level Tree16 Adjoint out_xh 16B aligned");
                        std::vector<uint16_t> got_xh(ref_out.size());
                        ck(g::memcpy_sync(got_xh.data(), xh_ptr, got_xh.size() * 2u, g::kDeviceToHost));
                        float max_err = 0.0f;
                        for (size_t i = 0; i < ref_out.size(); ++i) {
                            max_err = std::max(max_err, std::fabs(fp16_to_f32(got_xh[i]) - ref_out[i]));
                        }
                        check(max_err < 1e-2f, "Apple10 high-level Tree16 Adjoint out_xh vs CPU golden < 1e-2");
                        verify_padded_rows_zero(got_xh, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                "Apple10 high-level Tree16 Adjoint padded rows must be strictly zero");
                    }
                    const auto got_gated_u32 = d_gated.read<uint32_t>(poison_gated.size());
                    const bool gated_untouched =
                        (std::memcmp(got_gated_u32.data(), poison_gated.data(), poison_gated.size() * 4u) == 0);
                    if (expect_p1) {
                        check(gated_untouched,
                              "Apple10 high-level Tree16 Adjoint P=1/auto(Ultra+autotune+>=256) must leave gated_io poison untouched");
                    } else {
                        check(!gated_untouched,
                              "Apple10 high-level Tree16 Adjoint P=8/16/non-Ultra-auto must write gated_io");
                    }
                    check_ro_untouched(state_bf16, "Apple10 high-level Tree16 Adjoint state/past RO");
                }

                // Synthetic hw_topo/autotune whitelist checks for auto-P=1 when segs.n * v_heads >= 256
                if (n_seqs * kVHeads >= 256) {
                    const md::MetalHwTopo pro20_64g = make_synth_apple10_topo(/*gpu_cores=*/20, /*ram_gib=*/64);
                    const md::MetalHwTopo ultra64_128g = make_synth_apple10_topo(/*gpu_cores=*/64, /*ram_gib=*/128);
                    const bool fused_can_run = (max_srows <= 8) && !md::metal_force_m3_enabled();
                    const bool ultra_fused_p1 = fused_can_run ? (n_seqs > 8) : true;
                    struct TopoCheck {
                        const md::MetalHwTopo* topo;
                        int autotune;
                        int fused_ov;
                        bool expect_p1;
                        const char* tag;
                    };
                    const TopoCheck checks[] = {
                        {&pro20_64g,    1, -1, fused_can_run, "Tree16 auto synthetic 20c Pro 64GiB (autotune=1) selects fused P=1 when srows<=8"},
                        {&pro20_64g,    1,  0, false,         "Tree16 auto-P=1 synthetic 20c Pro 64GiB (fused=0) must stay on P=8/16"},
                        {&ultra64_128g, 0, -1, false,         "Tree16 auto-P=1 synthetic 64c Ultra 128GiB (autotune=0) must stay on P=8/16"},
                        {&ultra64_128g, 1,  0, true,          "Tree16 auto-P=1 synthetic 64c Ultra 128GiB (autotune=1, fused=0) must select P=1"},
                        {&ultra64_128g, 1, -1, ultra_fused_p1, "Tree16 auto synthetic 64c Ultra 128GiB (autotune=1, fused) selects P=4 (C<=8) / P=1 (C>8)"},
                    };
                    for (const TopoCheck& tc : checks) {
                        ScopedHwTopoAutotune guard(tc.topo, tc.autotune);
                        p::metal_gdn_a10_fused_set_override(tc.fused_ov);
                        d_gated.put(poison_gated.data(), poison_gated.size() * 4u);
                        void* xh_ptr = p::metal_batch_tree16_gdn_adjoint_ro_seqs(
                            d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), segs,
                            d_ro_raw.as<float>(), d_ro_qkv.as<float>(), d_ro_alpha.as<float>(), d_ro_beta.as<float>(),
                            d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(), d_gated.as<float>(),
                            d_trees.as<p::PolyTreeSpec16>(), tree_idx,
                            kDim, kVHeads, kKHeads, total_rows, kEps, stream, state_bf16, /*p_tiles=*/0);
                        p::metal_gdn_a10_fused_set_override(-1);
                        ck(g::stream_synchronize(stream));
                        check(xh_ptr != nullptr, tc.tag);
                        if (xh_ptr) {
                            std::vector<uint16_t> got_xh(ref_out.size());
                            ck(g::memcpy_sync(got_xh.data(), xh_ptr, got_xh.size() * 2u, g::kDeviceToHost));
                            float max_err = 0.0f;
                            for (size_t i = 0; i < ref_out.size(); ++i) {
                                max_err = std::max(max_err, std::fabs(fp16_to_f32(got_xh[i]) - ref_out[i]));
                            }
                            check(max_err < 1e-2f, tc.tag);
                        }
                        const auto got_gated_u32 = d_gated.read<uint32_t>(poison_gated.size());
                        const bool gated_untouched =
                            (std::memcmp(got_gated_u32.data(), poison_gated.data(), poison_gated.size() * 4u) == 0);
                        check(gated_untouched == tc.expect_p1, tc.tag);
                    }
                }
            } else {
                void* xh_ptr = p::metal_batch_tree16_gdn_adjoint_ro_seqs(
                    d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), segs,
                    d_ro_raw.as<float>(), d_ro_qkv.as<float>(), d_ro_alpha.as<float>(), d_ro_beta.as<float>(),
                    d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(), d_gated.as<float>(),
                    d_trees.as<p::PolyTreeSpec16>(), tree_idx,
                    kDim, kVHeads, kKHeads, total_rows, kEps, stream, state_bf16, 16);
                check(xh_ptr == nullptr, "non-Apple10 metal_batch_tree16_gdn_adjoint_ro_seqs must fail closed");
            }
        }
    }

    // Negative guards on raw launcher (0 GPU side effects)
    {
        p::Q4GdnRoSeqs bad_segs{};
        bad_segs.n = 2;
        bad_segs.first[0] = 0; bad_segs.rows[0] = 4; bad_segs.past[0] = d_past[0]->as<float>(); bad_segs.state[0] = d_st_f32[0]->as<float>();
        bad_segs.first[1] = 2; bad_segs.rows[1] = 4; bad_segs.past[1] = d_past[0]->as<float>(); bad_segs.state[1] = d_st_f32[0]->as<float>();
        int tidx2[2] = {0, 0};
        check(!md::batch_tree16_gdn_adjoint_ro_seqs_raw(
                  16, false, d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), bad_segs,
                  d_ro_raw.as<float>(), d_ro_qkv.as<float>(), d_ro_alpha.as<float>(), d_ro_beta.as<float>(),
                  d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(), d_gated.as<float>(),
                  d_out_xh.as<void>(), d_head_done.as<uint32_t>(),
                  d_trees.as<p::PolyTreeSpec16>(), tidx2, kDim, kVHeads, kKHeads, total_rows, kEps, stream),
              "Tree16 Adjoint must reject overlapping segments");
        bad_segs.n = 1;
        bad_segs.first[0] = 0; bad_segs.rows[0] = 17;
        check(!md::batch_tree16_gdn_adjoint_ro_seqs_raw(
                  16, false, d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), bad_segs,
                  d_ro_raw.as<float>(), d_ro_qkv.as<float>(), d_ro_alpha.as<float>(), d_ro_beta.as<float>(),
                  d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(), d_gated.as<float>(),
                  d_out_xh.as<void>(), d_head_done.as<uint32_t>(),
                  d_trees.as<p::PolyTreeSpec16>(), tidx2, kDim, kVHeads, kKHeads, total_rows, kEps, stream),
              "Tree16 Adjoint must reject srows > 16");
        bad_segs.rows[0] = 4;
        void* misaligned_xh = static_cast<uint8_t*>(d_out_xh.as<void>()) + 2;
        check(!md::batch_tree16_gdn_adjoint_ro_seqs_raw(
                  16, false, d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), bad_segs,
                  d_ro_raw.as<float>(), d_ro_qkv.as<float>(), d_ro_alpha.as<float>(), d_ro_beta.as<float>(),
                  d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(), d_gated.as<float>(),
                  misaligned_xh, d_head_done.as<uint32_t>(),
                  d_trees.as<p::PolyTreeSpec16>(), tidx2, kDim, kVHeads, kKHeads, total_rows, kEps, stream),
              "Tree16 Adjoint must reject misaligned out_xh");
    }
}

void test_gdn_tree16_adjoint_parity(g::Stream stream) {
    // Case 1: 4 seqs x 12 rows = 48 (linear, max_branch_slot=2, max_branch_slot=4, max_branch_slot=5)
    {
        std::vector<p::PolyTreeSpec16> t4x12 = {
            make_tree16({-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}),
            make_tree16({-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 1}),
            make_tree16({-1, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 7}),
            make_tree16({-1, 0, 1, 2, 3, 0, 5, 1, 2, 3, 5, 8}),
        };
        check(t4x12[0].n == 12 && t4x12[0].is_linear == 1 && t4x12[0].max_branch_slot == 0, "4x12 seq0 linear");
        check(t4x12[1].n == 12 && t4x12[1].max_branch_slot == 2, "4x12 seq1 max_branch_slot == 2");
        check(t4x12[2].n == 12 && t4x12[2].max_branch_slot == 4, "4x12 seq2 max_branch_slot == 4");
        check(t4x12[3].n == 12 && t4x12[3].max_branch_slot == 5, "4x12 seq3 max_branch_slot == 5");
        run_gdn_tree16_adjoint_case(stream, "4x12_r48", t4x12, 0x41204801u);
    }

    // Case 2: 4 seqs x 16 rows = 64 (linear, max_branch_slot=2, max_branch_slot=4, max_branch_slot=7)
    {
        std::vector<p::PolyTreeSpec16> t4x16 = {
            make_tree16({-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}),
            make_tree16({-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 1, 11, 0, 13, 1}),
            make_tree16({-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 1, 10, 2, 12, 3, 14}),
            make_tree16({-1, 0, 1, 2, 3, 4, 0, 6, 1, 8, 2, 3, 4, 6, 8, 10}),
        };
        check(t4x16[0].n == 16 && t4x16[0].is_linear == 1 && t4x16[0].max_branch_slot == 0, "4x16 seq0 linear");
        check(t4x16[1].n == 16 && t4x16[1].max_branch_slot == 2, "4x16 seq1 max_branch_slot == 2");
        check(t4x16[2].n == 16 && t4x16[2].max_branch_slot == 4, "4x16 seq2 max_branch_slot == 4");
        check(t4x16[3].n == 16 && t4x16[3].max_branch_slot == 7, "4x16 seq3 max_branch_slot == 7");
        run_gdn_tree16_adjoint_case(stream, "4x16_r64", t4x16, 0x41606402u);
    }

    // Case 3: 16 seqs x 4 rows = 64 with v_heads=16 (16*16 = 256 >= 256 -> exercises auto-P=1 threshold!)
    {
        std::vector<p::PolyTreeSpec16> t16x4;
        t16x4.reserve(16);
        for (int s = 0; s < 16; ++s) {
            if ((s % 3) == 0) t16x4.push_back(make_tree16({-1, 0, 1, 2}));
            else if ((s % 3) == 1) t16x4.push_back(make_tree16({-1, 0, 1, 0}));
            else t16x4.push_back(make_tree16({-1, 0, 0, 1}));
            check(t16x4.back().n == 4, "16x4 expected node count 4");
        }
        run_gdn_tree16_adjoint_case(stream, "16x4_r64_vh16", t16x4, 0x16046403u, /*v_heads=*/16);
    }

    // Case 4: Non-multiple-of-4 srows={6, 10, 6, 10, 6} (total_rows=38) + truncated n_valid < srows
    //         Exercises P=1/P=8/P=16 tail loops (n_valid = 3 < 4, 5, 6, 7, 10) and active zero-padding
    //         of [n_valid..srows) in out_xh, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, and gated_io.
    {
        std::vector<p::PolyTreeSpec16> t_tail = {
            make_tree16({-1, 0, 1, 2, 0, 1}),                 // n=6 == srows=6  (6%4==2)
            make_tree16({-1, 0, 1, 2, 0, 4, 1}),              // n=7 <  srows=10 (7%4==3, padded [7..9])
            make_tree16({-1, 0, 0}),                          // n=3 <  srows=6  (3<4,    padded [3..5])
            make_tree16({-1, 0, 1, 2, 3, 0, 5, 1, 2, 7}),     // n=10== srows=10 (10%4==2, max_branch_slot=3)
            make_tree16({-1, 0, 1, 0, 1}),                    // n=5 <  srows=6  (5%4==1, padded [5])
        };
        const std::vector<int> srows_tail = {6, 10, 6, 10, 6};
        check(t_tail[0].n == 6 && t_tail[0].max_branch_slot == 2, "tail seq0 n=6");
        check(t_tail[1].n == 7 && t_tail[1].max_branch_slot == 2, "tail seq1 n=7 < srows=10");
        check(t_tail[2].n == 3 && t_tail[2].max_branch_slot == 1, "tail seq2 n=3 < srows=6");
        check(t_tail[3].n == 10 && t_tail[3].max_branch_slot == 3, "tail seq3 n=10");
        check(t_tail[4].n == 5 && t_tail[4].max_branch_slot == 2, "tail seq4 n=5 < srows=6");
        run_gdn_tree16_adjoint_case(stream, "tail_trunc_r38", t_tail, 0x7A110038u, /*v_heads=*/8, &srows_tail);
    }
    std::printf("[PASS] Tree16 2-Stage Adjoint GDN parity (4x12=48, 4x16=64, 16x4=64, tail_trunc_r38; max_branch_slot=0/1/2/3/4/5/7; P=1/8/16; FP32/BF16)\n");
}

// ---------------------------------------------------------------------------
// Test 5: metal_gdn_a10_decode_ro_seqs_adjoint unlocked to total_rows = 48 (8x6) & 64 (16x4)
// ---------------------------------------------------------------------------
void test_gdn_seqs_adjoint_r48_r64_parity(g::Stream stream) {
    constexpr int kDim = 128;
    constexpr int kKHeads = 4;
    constexpr float kEps = 1e-6f;

    auto make_tree8 = [](const std::vector<int8_t>& raw_par) {
        p::PolyTreeSpec ts{};
        std::vector<int32_t> dummy_in(raw_par.size(), 0);
        std::vector<int32_t> dummy_out(raw_par.size(), 0);
        p::rebuild_poly_tree_dfs(int(raw_par.size()), raw_par.data(), dummy_in.data(), nullptr, ts, dummy_out.data());
        return ts;
    };

    struct SeqCase {
        const char* label;
        int n_seqs;
        int srows;
        int v_heads;
        bool use_trees;
        uint32_t seed;
    };
    const SeqCase cases[] = {
        {"8x6_r48_linear",       8, 6,  8, false, 0x80604801u},  // 8*8 = 64 < 256 -> auto P=8/16
        {"8x6_r48_tree",         8, 6,  8, true,  0x80604802u},  // 8*8 = 64 < 256 -> auto P=8/16
        {"16x4_r64_linear_vh16", 16, 4, 16, false, 0x16046411u}, // 16*16 = 256 >= 256 -> auto P=1
        {"16x4_r64_tree_vh16",   16, 4, 16, true,  0x16046412u}, // 16*16 = 256 >= 256 -> auto P=1
    };

    for (const SeqCase& tc : cases) {
        const int n_seqs = tc.n_seqs;
        const int kVHeads = tc.v_heads;
        const int kConvDim = (2 * kKHeads + kVHeads) * kDim;
        const int kDInner = kVHeads * kDim;
        const int kQgStride = kConvDim + kDInner;
        const int total_rows = n_seqs * tc.srows;
        std::vector<p::PolyTreeSpec> trees((size_t) n_seqs);
        for (int s = 0; s < n_seqs; ++s) {
            if (!tc.use_trees) {
                p::fill_linear_poly_tree(trees[(size_t) s], tc.srows);
            } else if (tc.srows == 6) {
                trees[(size_t) s] = ((s & 1) == 0)
                                        ? make_tree8({-1, 0, 1, 2, 0, 1})
                                        : make_tree8({-1, 0, 1, 0, 3, 1});
            } else {
                trees[(size_t) s] = ((s & 1) == 0)
                                        ? make_tree8({-1, 0, 1, 0})
                                        : make_tree8({-1, 0, 0, 1});
            }
            check(trees[(size_t) s].n == tc.srows, "seqs adjoint tree8 expected node count");
        }

        std::mt19937 rng(tc.seed);
        const auto qkv_gate = rand_vec(size_t(total_rows) * kQgStride, rng, -0.6f, 0.6f);
        const auto beta_alpha = rand_vec(size_t(total_rows) * 2 * kVHeads, rng, -0.5f, 0.5f);
        const auto conv_w = rand_vec(size_t(kConvDim) * 4, rng, -0.4f, 0.4f);
        const auto dt = rand_vec(kVHeads, rng, -0.3f, 0.3f);
        const auto a_vec = rand_vec(kVHeads, rng, -0.5f, -0.05f);
        const auto o_norm = rand_vec(kDim, rng, 0.5f, 1.5f);

        std::vector<std::vector<float>> past_init((size_t) n_seqs), state_f32_init((size_t) n_seqs),
            state_bf16_deq((size_t) n_seqs);
        std::vector<std::vector<uint16_t>> state_bf16_init((size_t) n_seqs);
        for (int s = 0; s < n_seqs; ++s) {
            past_init[(size_t) s] = rand_vec(size_t(kConvDim) * 3, rng, -0.4f, 0.4f);
            state_f32_init[(size_t) s] = rand_vec(size_t(kVHeads) * kDim * kDim, rng, -0.25f, 0.25f);
            state_bf16_init[(size_t) s].resize(state_f32_init[(size_t) s].size());
            state_bf16_deq[(size_t) s].resize(state_f32_init[(size_t) s].size());
            for (size_t i = 0; i < state_f32_init[(size_t) s].size(); ++i) {
                state_bf16_init[(size_t) s][i] = f32_to_bf16(state_f32_init[(size_t) s][i]);
                state_bf16_deq[(size_t) s][i] = bf16_to_f32(state_bf16_init[(size_t) s][i]);
            }
        }

        Buffer d_qg(qkv_gate), d_ba(beta_alpha), d_cw(conv_w), d_dt(dt), d_av(a_vec), d_on(o_norm);
        Buffer d_trees(sizeof(p::PolyTreeSpec) * size_t(n_seqs));
        d_trees.put(trees.data(), sizeof(p::PolyTreeSpec) * size_t(n_seqs));

        std::vector<std::unique_ptr<Buffer>> d_past((size_t) n_seqs), d_st_f32((size_t) n_seqs),
            d_st_bf16((size_t) n_seqs);
        for (int s = 0; s < n_seqs; ++s) {
            d_past[(size_t) s] = std::make_unique<Buffer>(past_init[(size_t) s]);
            d_st_f32[(size_t) s] = std::make_unique<Buffer>(state_f32_init[(size_t) s]);
            d_st_bf16[(size_t) s] = std::make_unique<Buffer>(state_bf16_init[(size_t) s].size() * 2u);
            d_st_bf16[(size_t) s]->put(state_bf16_init[(size_t) s].data(), state_bf16_init[(size_t) s].size() * 2u);
        }

        Buffer d_ro_raw(size_t(total_rows) * kConvDim * 4u);
        Buffer d_ro_qkv(size_t(total_rows) * kConvDim * 4u);
        Buffer d_ro_alpha(size_t(total_rows) * kVHeads * 4u);
        Buffer d_ro_beta(size_t(total_rows) * kVHeads * 4u);
        Buffer d_gated(size_t(total_rows) * kDInner * 4u);
        Buffer d_out_xh(size_t(total_rows) * kDInner * 2u);
        Buffer d_head_done(size_t(n_seqs) * kVHeads * 4u);
        const std::vector<uint32_t> zeros_hd(size_t(n_seqs) * kVHeads, 0u);

        for (bool state_bf16 : {false, true}) {
            // Independent per-path FP64 CPU golden
            std::vector<float> ref_out(size_t(total_rows) * kDInner, 0.0f);
            std::vector<float> ref_ro_qkv(size_t(total_rows) * kConvDim, 0.0f);
            const double q_scale = 1.0 / std::sqrt(double(kDim));
            for (int si = 0; si < n_seqs; ++si) {
                const auto& ts = trees[(size_t) si];
                const auto& s_init = state_bf16 ? state_bf16_deq[(size_t) si] : state_f32_init[(size_t) si];
                for (int u = 0; u < ts.n; ++u) {
                    const int dep = ts.depth[u];
                    std::vector<double> past_cur(past_init[(size_t) si].begin(), past_init[(size_t) si].end());
                    std::vector<double> st_cur(s_init.begin(), s_init.end());
                    std::vector<double> qy(size_t(kKHeads) * kDim, 0.0), ky(size_t(kKHeads) * kDim, 0.0),
                        vy(size_t(kVHeads) * kDim, 0.0), o_raw(size_t(kDInner), 0.0);
                    for (int step = 0; step <= dep; ++step) {
                        const int node = ts.anc[u][step];
                        const int row = si * tc.srows + node;
                        const float* qg = qkv_gate.data() + size_t(row) * kQgStride;
                        std::vector<double> conv_y(kConvDim, 0.0);
                        for (int c = 0; c < kConvDim; ++c) {
                            const double xr = double(qg[c]);
                            const float* wc = conv_w.data() + size_t(c) * 4;
                            double* ps = past_cur.data() + size_t(c) * 3;
                            const double sum = ps[0] * double(wc[0]) + ps[1] * double(wc[1]) +
                                               ps[2] * double(wc[2]) + xr * double(wc[3]);
                            ps[0] = ps[1]; ps[1] = ps[2]; ps[2] = xr;
                            conv_y[(size_t) c] = sum * sig_d(sum);
                        }
                        for (int hk = 0; hk < kKHeads; ++hk) {
                            double qss = 0.0, kss = 0.0;
                            for (int d = 0; d < kDim; ++d) {
                                const double qv = conv_y[size_t(hk * kDim + d)];
                                const double kv = conv_y[size_t((kKHeads + hk) * kDim + d)];
                                qss += qv * qv; kss += kv * kv;
                            }
                            const double qinv = (1.0 / std::sqrt(qss + double(kEps))) * q_scale;
                            const double kinv = 1.0 / std::sqrt(kss + double(kEps));
                            for (int d = 0; d < kDim; ++d) {
                                qy[size_t(hk * kDim + d)] = conv_y[size_t(hk * kDim + d)] * qinv;
                                ky[size_t(hk * kDim + d)] = conv_y[size_t((kKHeads + hk) * kDim + d)] * kinv;
                            }
                        }
                        for (int h = 0; h < kVHeads; ++h)
                            for (int d = 0; d < kDim; ++d)
                                vy[size_t(h * kDim + d)] = conv_y[size_t((2 * kKHeads + h) * kDim + d)];
                        const float* ba = beta_alpha.data() + size_t(row) * (2 * kVHeads);
                        for (int h = 0; h < kVHeads; ++h) {
                            const int hk = h % kKHeads;
                            const double g = double(ba[kVHeads + h]) + double(dt[(size_t) h]);
                            const double sp = (g > 20.0) ? g : std::log(1.0 + std::exp(g));
                            const double dc = std::exp(sp * double(a_vec[(size_t) h]));
                            const double sh = sig_d(double(ba[h]));
                            for (int j = 0; j < kDim; ++j) {
                                double* srow = st_cur.data() + size_t(h * kDim + j) * kDim;
                                double sk = 0.0;
                                for (int k = 0; k < kDim; ++k) sk += dc * srow[k] * ky[size_t(hk * kDim + k)];
                                const double delta = (vy[size_t(h * kDim + j)] - sk) * sh;
                                double o = 0.0;
                                for (int k = 0; k < kDim; ++k) {
                                    srow[k] = dc * srow[k] + ky[size_t(hk * kDim + k)] * delta;
                                    o += srow[k] * qy[size_t(hk * kDim + k)];
                                }
                                o_raw[size_t(h * kDim + j)] = o;
                            }
                        }
                        if (step == dep) {
                            for (int hk = 0; hk < kKHeads; ++hk) {
                                for (int d = 0; d < kDim; ++d) {
                                    ref_ro_qkv[size_t(row * kConvDim + hk * kDim + d)] = float(qy[size_t(hk * kDim + d)]);
                                    ref_ro_qkv[size_t(row * kConvDim + (kKHeads + hk) * kDim + d)] =
                                        float(ky[size_t(hk * kDim + d)]);
                                }
                            }
                            for (int h = 0; h < kVHeads; ++h)
                                for (int d = 0; d < kDim; ++d)
                                    ref_ro_qkv[size_t(row * kConvDim + (2 * kKHeads + h) * kDim + d)] =
                                        float(vy[size_t(h * kDim + d)]);
                            for (int h = 0; h < kVHeads; ++h) {
                                double os = 0.0;
                                for (int d = 0; d < kDim; ++d) os += o_raw[size_t(h * kDim + d)] * o_raw[size_t(h * kDim + d)];
                                const double rinv = 1.0 / std::sqrt(os / double(kDim) + double(kEps));
                                for (int d = 0; d < kDim; ++d) {
                                    const double z = double(qg[kConvDim + h * kDim + d]);
                                    ref_out[size_t(row * kDInner + h * kDim + d)] =
                                        float(o_raw[size_t(h * kDim + d)] * rinv * double(o_norm[(size_t) d]) * sig_d(z));
                                }
                            }
                        }
                    }
                }
            }

            p::Q4GdnRoSeqs segs{};
            segs.n = n_seqs;
            int seq_ids[p::Q4GdnRoSeqs::kMaxSeqs]{};
            for (int s = 0; s < n_seqs; ++s) {
                segs.first[s] = s * tc.srows;
                segs.rows[s] = tc.srows;
                segs.past[s] = d_past[(size_t) s]->as<float>();
                segs.state[s] = state_bf16 ? d_st_bf16[(size_t) s]->as<float>() : d_st_f32[(size_t) s]->as<float>();
                seq_ids[s] = s;
            }

            ScopedAdjointOverrides ov;
            const p::PolyTreeSpec* tptr = tc.use_trees ? d_trees.as<p::PolyTreeSpec>() : nullptr;
            const int* sids = tc.use_trees ? seq_ids : nullptr;
            const std::vector<uint32_t> poison_gated(ref_out.size(), 0xA5A55A5Au);
            const std::vector<uint32_t> poison_hd(zeros_hd.size(), 0xDEADBEEFu);

            // Direct raw P=1 test on ALL Apple Silicon Macs: verify accuracy + gated_io & head_done poison untouched!
            {
                d_gated.put(poison_gated.data(), poison_gated.size() * 4u);
                d_head_done.put(poison_hd.data(), poison_hd.size() * 4u);
                const bool ok_p1 = md::gdn_a10_adjoint_seqs_raw(
                    1, state_bf16, d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), segs,
                    d_ro_raw.as<float>(), d_ro_qkv.as<float>(), d_ro_alpha.as<float>(), d_ro_beta.as<float>(),
                    d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(), d_gated.as<float>(),
                    d_out_xh.as<void>(), d_head_done.as<uint32_t>(), tptr, sids,
                    kDim, kVHeads, kKHeads, total_rows, kEps, stream);
                ck(g::stream_synchronize(stream));
                check(ok_p1, "raw gdn_a10_adjoint_seqs_raw P=1 R=48/64 launched");
                const auto got_xh = d_out_xh.read<uint16_t>(ref_out.size());
                float max_xh = 0.0f;
                for (size_t i = 0; i < ref_out.size(); ++i) {
                    max_xh = std::max(max_xh, std::fabs(fp16_to_f32(got_xh[i]) - ref_out[i]));
                }
                const auto got_qkv = d_ro_qkv.read<float>(ref_ro_qkv.size());
                float max_qkv = 0.0f;
                for (size_t i = 0; i < ref_ro_qkv.size(); ++i) {
                    max_qkv = std::max(max_qkv, std::fabs(got_qkv[i] - ref_ro_qkv[i]));
                }
                const auto got_gated_u32 = d_gated.read<uint32_t>(poison_gated.size());
                const auto got_hd = d_head_done.read<uint32_t>(poison_hd.size());
                check(std::memcmp(got_gated_u32.data(), poison_gated.data(), poison_gated.size() * 4u) == 0,
                      "raw seqs adjoint P=1 must leave gated_io poison untouched");
                check(std::memcmp(got_hd.data(), poison_hd.data(), poison_hd.size() * 4u) == 0,
                      "raw seqs adjoint P=1 must leave head_done poison untouched");
                std::printf("[INFO] Seqs Adjoint raw P=1 %s bf16=%d: max_xh=%.5f max_qkv=%.6f\n",
                            tc.label, int(state_bf16), max_xh, max_qkv);
                check(max_xh < 1e-2f, "raw seqs adjoint P=1 R=48/64 out_xh < 1e-2");
                check(max_qkv < 1e-3f, "raw seqs adjoint P=1 R=48/64 ro_qkv < 1e-3");
            }

            if (p::metal_gdn_a10_seqs_adjoint_enabled(state_bf16)) {
                p::warm_gdn_a10_seqs_tree_pipelines(state_bf16);
                check(md::gdn_serial_xh_scratch_allocated_bytes() > 0,
                      "warm_gdn_a10_seqs_tree_pipelines must pre-allocate GdnSerialXhScratch");
                const bool host_fused_on = md::gdn_a10_fused_policy_enabled();
                const bool expect_p1 = host_fused_on
                                           ? (md::gdn_a10_fused_seqs_select_p(n_seqs, md::hw_topo()) == 1)
                                           : ((n_seqs * kVHeads >= 256) && md::metal_autotune_enabled() &&
                                              md::is_apple10_ultra_96g_tier(md::hw_topo()));
                d_gated.put(poison_gated.data(), poison_gated.size() * 4u);
                void* xh_ptr = p::metal_gdn_a10_decode_ro_seqs_adjoint(
                    d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), segs,
                    d_ro_raw.as<float>(), d_ro_qkv.as<float>(), d_ro_alpha.as<float>(), d_ro_beta.as<float>(),
                    d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(), d_gated.as<float>(),
                    tptr, sids, kDim, kVHeads, kKHeads, total_rows, kEps, stream, state_bf16);
                ck(g::stream_synchronize(stream));
                check(xh_ptr != nullptr, "Apple10 metal_gdn_a10_decode_ro_seqs_adjoint R=48/64 must succeed");
                if (xh_ptr) {
                    check((reinterpret_cast<uintptr_t>(xh_ptr) & 15ULL) == 0ULL,
                          "Apple10 seqs adjoint R=48/64 out_xh 16B aligned");
                    std::vector<uint16_t> got_xh(ref_out.size());
                    ck(g::memcpy_sync(got_xh.data(), xh_ptr, got_xh.size() * 2u, g::kDeviceToHost));
                    float max_xh = 0.0f;
                    for (size_t i = 0; i < ref_out.size(); ++i) {
                        max_xh = std::max(max_xh, std::fabs(fp16_to_f32(got_xh[i]) - ref_out[i]));
                    }
                    const auto got_qkv = d_ro_qkv.read<float>(ref_ro_qkv.size());
                    float max_qkv = 0.0f;
                    for (size_t i = 0; i < ref_ro_qkv.size(); ++i) {
                        max_qkv = std::max(max_qkv, std::fabs(got_qkv[i] - ref_ro_qkv[i]));
                    }
                    std::printf("[INFO] Seqs Adjoint high-level %s bf16=%d expect_p1=%d: max_xh=%.5f max_qkv=%.6f\n",
                                tc.label, int(state_bf16), int(expect_p1), max_xh, max_qkv);
                    check(max_xh < 1e-2f, "Apple10 seqs adjoint R=48/64 out_xh < 1e-2");
                    check(max_qkv < 1e-3f, "Apple10 seqs adjoint R=48/64 ro_qkv < 1e-3");
                }
                const auto got_gated_u32 = d_gated.read<uint32_t>(poison_gated.size());
                const bool gated_untouched =
                    (std::memcmp(got_gated_u32.data(), poison_gated.data(), poison_gated.size() * 4u) == 0);
                if (expect_p1) {
                    check(gated_untouched,
                          "Apple10 high-level seqs adjoint auto P=1 (Ultra+autotune+>=256) must leave gated_io poison untouched");
                } else {
                    check(!gated_untouched,
                          "Apple10 high-level seqs adjoint auto P=8/16 (non-Ultra or <256) must write gated_io");
                }

                // Synthetic hw_topo/autotune whitelist checks for auto-P=1 when segs.n * v_heads >= 256
                if (n_seqs * kVHeads >= 256) {
                    const md::MetalHwTopo pro20_64g = make_synth_apple10_topo(/*gpu_cores=*/20, /*ram_gib=*/64);
                    const md::MetalHwTopo ultra64_128g = make_synth_apple10_topo(/*gpu_cores=*/64, /*ram_gib=*/128);
                    const bool fused_can_run = !md::metal_force_m3_enabled();
                    const bool ultra_fused_p1 = fused_can_run ? (n_seqs > 8) : true;
                    struct TopoCheck {
                        const md::MetalHwTopo* topo;
                        int autotune;
                        int fused_ov;
                        bool expect_p1;
                        const char* tag;
                    };
                    const TopoCheck tchecks[] = {
                        {&pro20_64g,    1, -1, fused_can_run, "Seqs adjoint synthetic 20c Pro 64GiB (autotune=1) selects fused P=1"},
                        {&pro20_64g,    1,  0, false,         "Seqs adjoint auto-P=1 synthetic 20c Pro 64GiB (fused=0) must stay on P=8/16"},
                        {&ultra64_128g, 0, -1, false,         "Seqs adjoint auto-P=1 synthetic 64c Ultra 128GiB (autotune=0) must stay on P=8/16"},
                        {&ultra64_128g, 1,  0, true,          "Seqs adjoint auto-P=1 synthetic 64c Ultra 128GiB (autotune=1, fused=0) must select P=1"},
                        {&ultra64_128g, 1, -1, ultra_fused_p1, "Seqs adjoint synthetic 64c Ultra 128GiB (autotune=1, fused) selects P=4 (C<=8) / P=1 (C>8)"},
                    };
                    for (const TopoCheck& tchk : tchecks) {
                        ScopedHwTopoAutotune guard(tchk.topo, tchk.autotune);
                        p::metal_gdn_a10_fused_set_override(tchk.fused_ov);
                        d_gated.put(poison_gated.data(), poison_gated.size() * 4u);
                        void* xh_synth = p::metal_gdn_a10_decode_ro_seqs_adjoint(
                            d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), segs,
                            d_ro_raw.as<float>(), d_ro_qkv.as<float>(), d_ro_alpha.as<float>(), d_ro_beta.as<float>(),
                            d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(), d_gated.as<float>(),
                            tptr, sids, kDim, kVHeads, kKHeads, total_rows, kEps, stream, state_bf16);
                        p::metal_gdn_a10_fused_set_override(-1);
                        ck(g::stream_synchronize(stream));
                        check(xh_synth != nullptr, tchk.tag);
                        if (xh_synth) {
                            std::vector<uint16_t> got_xh(ref_out.size());
                            ck(g::memcpy_sync(got_xh.data(), xh_synth, got_xh.size() * 2u, g::kDeviceToHost));
                            float max_xh = 0.0f;
                            for (size_t i = 0; i < ref_out.size(); ++i) {
                                max_xh = std::max(max_xh, std::fabs(fp16_to_f32(got_xh[i]) - ref_out[i]));
                            }
                            check(max_xh < 1e-2f, tchk.tag);
                        }
                        const auto got_g = d_gated.read<uint32_t>(poison_gated.size());
                        const bool g_untouched =
                            (std::memcmp(got_g.data(), poison_gated.data(), poison_gated.size() * 4u) == 0);
                        check(g_untouched == tchk.expect_p1, tchk.tag);
                    }
                }

                // Reject total_rows > 64 cleanly
                void* over64 = p::metal_gdn_a10_decode_ro_seqs_adjoint(
                    d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), segs,
                    d_ro_raw.as<float>(), d_ro_qkv.as<float>(), d_ro_alpha.as<float>(), d_ro_beta.as<float>(),
                    d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(), d_gated.as<float>(),
                    tptr, sids, kDim, kVHeads, kKHeads, 65, kEps, stream, state_bf16);
                check(over64 == nullptr, "metal_gdn_a10_decode_ro_seqs_adjoint must reject total_rows > 64");
            } else {
                // Non-Apple10: verify high-level fails closed and still validate live Metal raw P=16 at R=48/64.
                check(p::metal_gdn_a10_decode_ro_seqs_adjoint(
                          d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), segs,
                          d_ro_raw.as<float>(), d_ro_qkv.as<float>(), d_ro_alpha.as<float>(), d_ro_beta.as<float>(),
                          d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(), d_gated.as<float>(),
                          tptr, sids, kDim, kVHeads, kKHeads, total_rows, kEps, stream, state_bf16) == nullptr,
                      "non-Apple10 metal_gdn_a10_decode_ro_seqs_adjoint must fail closed");
                d_head_done.put(zeros_hd.data(), zeros_hd.size() * 4u);
                const bool ok = md::gdn_a10_adjoint_seqs_raw(
                    16, state_bf16, d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), segs,
                    d_ro_raw.as<float>(), d_ro_qkv.as<float>(), d_ro_alpha.as<float>(), d_ro_beta.as<float>(),
                    d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(), d_gated.as<float>(),
                    d_out_xh.as<void>(), d_head_done.as<uint32_t>(), tptr, sids,
                    kDim, kVHeads, kKHeads, total_rows, kEps, stream);
                ck(g::stream_synchronize(stream));
                check(ok, "raw gdn_a10_adjoint_seqs_raw P=16 R=48/64 launched");
                const auto got_xh = d_out_xh.read<uint16_t>(ref_out.size());
                float max_xh = 0.0f;
                for (size_t i = 0; i < ref_out.size(); ++i) {
                    max_xh = std::max(max_xh, std::fabs(fp16_to_f32(got_xh[i]) - ref_out[i]));
                }
                const auto got_hd = d_head_done.read<uint32_t>(zeros_hd.size());
                bool hd_zero = true;
                for (uint32_t v : got_hd) if (v != 0u) hd_zero = false;
                std::printf("[INFO] Seqs Adjoint raw P=16 %s bf16=%d: max_xh=%.5f hd_zero=%d\n",
                            tc.label, int(state_bf16), max_xh, int(hd_zero));
                check(max_xh < 1e-2f, "raw seqs adjoint P=16 R=48/64 out_xh < 1e-2");
                check(hd_zero, "raw seqs adjoint P=16 R=48/64 head_done reset to 0");
            }
        }
    }
    std::printf("[PASS] Seqs Adjoint GDN R=48 (8x6) & R=64 (16x4) parity (P=1/16, linear & mini-tree, FP32 & BF16)\n");
}

// ---------------------------------------------------------------------------
// Test 6: Single-Graph Waterfill Replay Parity (d_segs + d_groups_override)
//         Replays ONE single captured Metal 4 (or M3 fallback) graph across 4
//         changing partitions: (4,4,4,4) -> (5,4,4,3) -> (5,5,3,3) -> (7,3,3,3)
//         with non-identity seqs={1,3,0,2} and a max_branch_slot==3 > 2 tree.
// ---------------------------------------------------------------------------
struct WaterfillStep {
    const char* label;
    int counts[4];
    p::PolyTreeSpec16 trees[4];  // indexed by si (0..3), stored into slot seqs[si]
};

static inline uint16_t f32_to_fp16(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = int32_t((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        const uint32_t shift = uint32_t(14 - exp);
        return uint16_t(sign | (mant >> shift));
    }
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}

static void fill_seg_meta(p::MetalStepTree16SegMeta& m, const int* seqs, const int* counts,
                          const int64_t* pos0, int n_seqs, int total_rows) {
    m = p::MetalStepTree16SegMeta{};
    m.n_seqs = n_seqs;
    m.total_rows = total_rows;
    int cur = 0;
    for (int si = 0; si < n_seqs; ++si) {
        m.first[si] = cur;
        m.rows[si] = counts[si];
        m.tree_idx[si] = seqs[si];
        m.seg_pos[si] = pos0[si];
        for (int off = 0; off < counts[si]; ++off) {
            m.row_seg[cur + off] = si;
            m.row_off[cur + off] = off;
        }
        cur += counts[si];
    }
    check(cur == total_rows, "fill_seg_meta sum(counts) == total_rows");
}

void test_metal_tree16_indirect_step_graph_replay(g::Stream stream) {
    constexpr int kSeqs = 4;
    constexpr int kR = 16;
    constexpr int kSeqIds[kSeqs] = {1, 3, 0, 2};  // non-identity tree_idx[si] != si
    constexpr int64_t kPos0[kSeqs] = {385, 514, 448, 323};

    const bool had_mtl4 = g::metal::mtl4_active();
    const bool want_mtl4 = g::metal::mtl4_sdk_supported() && g::metal::mtl4_device_supported() &&
                           md::metal_mtl4_enabled();
    if (want_mtl4 && !had_mtl4) (void) g::metal::enable_mtl4(true);
    struct RestoreMtl4 {
        bool prev;
        ~RestoreMtl4() {
            if (g::metal::mtl4_active() != prev) (void) g::metal::enable_mtl4(prev);
        }
    } restore_mtl4{had_mtl4};

    const WaterfillStep steps[4] = {
        {"(4,4,4,4)", {4, 4, 4, 4}, {
            make_tree16({-1, 0, 1, 2}),
            make_tree16({-1, 0, 0, 1}),
            make_tree16({-1, 0, 0, 0}),
            make_tree16({-1, 0, 1, 2}),
        }},
        {"(5,4,4,3)", {5, 4, 4, 3}, {
            make_tree16({-1, 0, 0, 1, 1}),
            make_tree16({-1, 0, 1, 0}),
            make_tree16({-1, 0, 1, 2}),
            make_tree16({-1, 0, 0}),
        }},
        {"(5,5,3,3)", {5, 5, 3, 3}, {
            make_tree16({-1, 0, 1, 2, 0}),
            make_tree16({-1, 0, 0, 1, 2}),
            make_tree16({-1, 0, 1}),
            make_tree16({-1, 0, 0}),
        }},
        {"(7,3,3,3)_wide3", {7, 3, 3, 3}, {
            make_tree16({-1, 0, 0, 1, 1, 2, 2}),  // 3 branching nodes -> max_branch_slot == 3 > 2
            make_tree16({-1, 0, 0}),
            make_tree16({-1, 0, 1}),
            make_tree16({-1, 0, 0}),
        }},
    };
    check(steps[3].trees[0].max_branch_slot == 3, "wide-branch test tree must have max_branch_slot == 3 > 2");

    std::mt19937 rng(0x20270216u);
    Buffer d_segs(sizeof(p::MetalStepTree16SegMeta));
    Buffer d_trees(sizeof(p::PolyTreeSpec16) * kSeqs);
    auto upload_step_trees = [&](const WaterfillStep& st) {
        p::PolyTreeSpec16 slot_trees[kSeqs]{};
        for (int si = 0; si < kSeqs; ++si) slot_trees[kSeqIds[si]] = st.trees[si];
        d_trees.put(slot_trees, sizeof(slot_trees));
        p::MetalStepTree16SegMeta meta{};
        fill_seg_meta(meta, kSeqIds, st.counts, kPos0, kSeqs, kR);
        d_segs.put(&meta, sizeof(meta));
    };

    // 6.1 PLE RO multi-seq Tree16: 1 captured graph vs eager direct across all 4 partitions.
    {
        constexpr int kCh = 256;
        constexpr int kConvK = 4;
        constexpr int kDil = 3;
        constexpr int kHLen = (kConvK - 1) * kDil;
        const auto conv_in = rand_vec(size_t(kR) * kCh, rng, -0.5f, 0.5f);
        const auto gated = rand_vec(size_t(kR) * kCh, rng, -0.5f, 0.5f);
        const auto w_conv = rand_vec(size_t(kCh) * kConvK, rng, -0.4f, 0.4f);
        const auto hid_init = rand_vec(size_t(kR) * kCh, rng, -1.0f, 1.0f);
        Buffer d_cin(conv_in), d_gat(gated), d_wc(w_conv);
        Buffer d_ro_g(size_t(kR) * kCh * 4u), d_hid_g(hid_init);
        Buffer d_ro_r(size_t(kR) * kCh * 4u), d_hid_r(hid_init);
        std::vector<std::unique_ptr<Buffer>> d_hist(kSeqs);
        for (int si = 0; si < kSeqs; ++si) {
            d_hist[(size_t) si] = std::make_unique<Buffer>(rand_vec(size_t(kCh) * kHLen, rng, -0.4f, 0.4f));
        }

        upload_step_trees(steps[0]);
        p::Q4PleRoSeqsTree16 seg0{};
        seg0.d_trees = d_trees.as<p::PolyTreeSpec16>();
        seg0.base.n = kSeqs;
        for (int si = 0, cur = 0; si < kSeqs; ++si) {
            seg0.base.first[si] = cur;
            seg0.base.rows[si] = steps[0].counts[si];
            seg0.base.hist[si] = d_hist[(size_t) si]->as<float>();
            seg0.tree_idx[si] = kSeqIds[si];
            cur += steps[0].counts[si];
        }
        g::Graph gr = nullptr;
        g::GraphExec ex = nullptr;
        ck(g::begin_capture(stream));
        p::q4_ple_ro_seqs_tree16(d_cin.as<float>(), d_gat.as<float>(), d_wc.as<float>(), seg0,
                                 d_ro_g.as<float>(), d_hid_g.as<float>(), kCh, kConvK, kDil, kR, stream,
                                 d_segs.as<p::MetalStepTree16SegMeta>());
        ck(g::end_capture(stream, &gr));
        ck(g::graph_instantiate(&ex, gr));

        for (const WaterfillStep& st : steps) {
            upload_step_trees(st);
            d_hid_g.put(hid_init.data(), hid_init.size() * 4u);
            ck(g::graph_launch(ex, stream));
            ck(g::stream_synchronize(stream));

            p::Q4PleRoSeqsTree16 seg_ref{};
            seg_ref.d_trees = d_trees.as<p::PolyTreeSpec16>();
            seg_ref.base.n = kSeqs;
            for (int si = 0, cur = 0; si < kSeqs; ++si) {
                seg_ref.base.first[si] = cur;
                seg_ref.base.rows[si] = st.counts[si];
                seg_ref.base.hist[si] = d_hist[(size_t) si]->as<float>();
                seg_ref.tree_idx[si] = kSeqIds[si];
                cur += st.counts[si];
            }
            d_hid_r.put(hid_init.data(), hid_init.size() * 4u);
            p::q4_ple_ro_seqs_tree16(d_cin.as<float>(), d_gat.as<float>(), d_wc.as<float>(), seg_ref,
                                     d_ro_r.as<float>(), d_hid_r.as<float>(), kCh, kConvK, kDil, kR, stream, nullptr);
            ck(g::stream_synchronize(stream));

            const auto ro_g = d_ro_g.read<float>(size_t(kR) * kCh);
            const auto ro_r = d_ro_r.read<float>(size_t(kR) * kCh);
            const auto hid_g = d_hid_g.read<float>(size_t(kR) * kCh);
            const auto hid_r = d_hid_r.read<float>(size_t(kR) * kCh);
            check(std::memcmp(ro_g.data(), ro_r.data(), ro_g.size() * 4u) == 0,
                  "6.1 PLE indirect graph replay ro_in bit-exact");
            check(std::memcmp(hid_g.data(), hid_r.data(), hid_g.size() * 4u) == 0,
                  "6.1 PLE indirect graph replay hidden bit-exact");
        }
        ck(g::graph_exec_destroy(ex));
        ck(g::graph_destroy(gr));
        std::printf("[PASS] 6.1 PLE d_segs single-graph replay bit-exact across 4 partitions (mtl4=%d)\n",
                    int(g::metal::mtl4_active()));
    }

    // 6.2 GDN Fused (P=4 & P=1, tree_is_spec16=true, FP32 & BF16) + 2-stage Adjoint (P=1 & P=8):
    //     1 captured graph replayed across all 4 partitions (including max_branch_slot==3 > 2).
    {
        constexpr int kDim = 128;
        constexpr int kVHeads = 8;
        constexpr int kKHeads = 4;
        constexpr int kConvDim = (2 * kKHeads + kVHeads) * kDim;
        constexpr int kDInner = kVHeads * kDim;
        constexpr int kQgStride = kConvDim + kDInner;
        constexpr float kEps = 1e-6f;

        Buffer d_qg(rand_vec(size_t(kR) * kQgStride, rng, -0.5f, 0.5f));
        Buffer d_ba(rand_vec(size_t(kR) * 2 * kVHeads, rng, -0.4f, 0.4f));
        Buffer d_cw(rand_vec(size_t(kConvDim) * 4, rng, -0.3f, 0.3f));
        Buffer d_dt(rand_vec(kVHeads, rng, -0.3f, 0.3f));
        Buffer d_av(rand_vec(kVHeads, rng, -0.5f, -0.05f));
        Buffer d_on(rand_vec(kDim, rng, 0.5f, 1.5f));
        std::vector<std::unique_ptr<Buffer>> d_past(kSeqs), d_st_f32(kSeqs), d_st_bf16(kSeqs);
        for (int si = 0; si < kSeqs; ++si) {
            d_past[(size_t) si] = std::make_unique<Buffer>(rand_vec(size_t(kConvDim) * 3, rng, -0.4f, 0.4f));
            const auto sf = rand_vec(size_t(kVHeads) * kDim * kDim, rng, -0.25f, 0.25f);
            d_st_f32[(size_t) si] = std::make_unique<Buffer>(sf);
            std::vector<uint16_t> sb(sf.size());
            for (size_t i = 0; i < sf.size(); ++i) sb[i] = f32_to_bf16(sf[i]);
            d_st_bf16[(size_t) si] = std::make_unique<Buffer>(sb.size() * 2u);
            d_st_bf16[(size_t) si]->put(sb.data(), sb.size() * 2u);
        }

        Buffer d_raw_g(size_t(kR) * kConvDim * 4u), d_qkv_g(size_t(kR) * kConvDim * 4u);
        Buffer d_a_g(size_t(kR) * kVHeads * 4u), d_b_g(size_t(kR) * kVHeads * 4u);
        Buffer d_gat_g(size_t(kR) * kDInner * 4u), d_xh_g(size_t(kR) * kDInner * 2u);
        Buffer d_raw_r(size_t(kR) * kConvDim * 4u), d_qkv_r(size_t(kR) * kConvDim * 4u);
        Buffer d_a_r(size_t(kR) * kVHeads * 4u), d_b_r(size_t(kR) * kVHeads * 4u);
        Buffer d_gat_r(size_t(kR) * kDInner * 4u), d_xh_r(size_t(kR) * kDInner * 2u);
        Buffer d_hd(size_t(kSeqs) * kVHeads * 32u * 4u);
        const std::vector<uint32_t> zeros_hd(size_t(kSeqs) * kVHeads * 32u, 0u);
        d_hd.put(zeros_hd.data(), zeros_hd.size() * 4u);

        auto make_gdn_segs = [&](const WaterfillStep& st, bool bf16) {
            p::Q4GdnRoSeqs s{};
            s.n = kSeqs;
            for (int si = 0, cur = 0; si < kSeqs; ++si) {
                s.first[si] = cur;
                s.rows[si] = st.counts[si];
                s.past[si] = d_past[(size_t) si]->as<float>();
                s.state[si] = bf16 ? d_st_bf16[(size_t) si]->as<float>() : d_st_f32[(size_t) si]->as<float>();
                cur += st.counts[si];
            }
            return s;
        };

        for (bool bf16 : {false, true}) {
            for (int pt : {4, 1}) {
                upload_step_trees(steps[0]);
                const p::Q4GdnRoSeqs seg0 = make_gdn_segs(steps[0], bf16);
                g::Graph gr = nullptr;
                g::GraphExec ex = nullptr;
                ck(g::begin_capture(stream));
                const bool cap_ok = md::gdn_a10_fused_seqs_raw(
                    pt, bf16, d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), seg0,
                    d_raw_g.as<float>(), d_qkv_g.as<float>(), d_a_g.as<float>(), d_b_g.as<float>(),
                    d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(),
                    pt == 1 ? nullptr : d_gat_g.as<float>(), d_xh_g.as<void>(),
                    pt == 1 ? nullptr : d_hd.as<uint32_t>(), 32u,
                    d_trees.as<p::PolyTreeSpec16>(), /*tree_is_spec16=*/true, kSeqIds,
                    kDim, kVHeads, kKHeads, kR, kEps, stream,
                    d_segs.as<p::MetalStepTree16SegMeta>());
                ck(g::end_capture(stream, &gr));
                check(cap_ok, "6.2 GDN fused d_segs capture ok");
                ck(g::graph_instantiate(&ex, gr));

                for (const WaterfillStep& st : steps) {
                    upload_step_trees(st);
                    ck(g::graph_launch(ex, stream));
                    ck(g::stream_synchronize(stream));

                    const p::Q4GdnRoSeqs seg_r = make_gdn_segs(st, bf16);
                    const bool ref_ok = md::gdn_a10_fused_seqs_raw(
                        pt, bf16, d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), seg_r,
                        d_raw_r.as<float>(), d_qkv_r.as<float>(), d_a_r.as<float>(), d_b_r.as<float>(),
                        d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(),
                        pt == 1 ? nullptr : d_gat_r.as<float>(), d_xh_r.as<void>(),
                        pt == 1 ? nullptr : d_hd.as<uint32_t>(), 32u,
                        d_trees.as<p::PolyTreeSpec16>(), /*tree_is_spec16=*/true, kSeqIds,
                        kDim, kVHeads, kKHeads, kR, kEps, stream, nullptr);
                    ck(g::stream_synchronize(stream));
                    check(ref_ok, "6.2 GDN fused eager ref ok");

                    const auto xh_g = d_xh_g.read<uint16_t>(size_t(kR) * kDInner);
                    const auto xh_r = d_xh_r.read<uint16_t>(size_t(kR) * kDInner);
                    const auto qkv_g = d_qkv_g.read<float>(size_t(kR) * kConvDim);
                    const auto qkv_r = d_qkv_r.read<float>(size_t(kR) * kConvDim);
                    const auto a_g = d_a_g.read<float>(size_t(kR) * kVHeads);
                    const auto a_r = d_a_r.read<float>(size_t(kR) * kVHeads);
                    const auto b_g = d_b_g.read<float>(size_t(kR) * kVHeads);
                    const auto b_r = d_b_r.read<float>(size_t(kR) * kVHeads);
                    check(std::memcmp(xh_g.data(), xh_r.data(), xh_g.size() * 2u) == 0,
                          "6.2 GDN fused d_segs graph replay out_xh bit-exact");
                    check(std::memcmp(qkv_g.data(), qkv_r.data(), qkv_g.size() * 4u) == 0,
                          "6.2 GDN fused d_segs graph replay ro_qkv bit-exact");
                    check(std::memcmp(a_g.data(), a_r.data(), a_g.size() * 4u) == 0,
                          "6.2 GDN fused d_segs graph replay ro_alpha bit-exact");
                    check(std::memcmp(b_g.data(), b_r.data(), b_g.size() * 4u) == 0,
                          "6.2 GDN fused d_segs graph replay ro_beta bit-exact");
                }
                ck(g::graph_exec_destroy(ex));
                ck(g::graph_destroy(gr));
            }
        }
        // Also verify 2-stage batch_tree16_gdn_adjoint_ro_seqs_raw (P=1 & P=8, FP32) with d_segs.
        for (int pt : {1, 8}) {
            upload_step_trees(steps[0]);
            const p::Q4GdnRoSeqs seg0 = make_gdn_segs(steps[0], false);
            g::Graph gr = nullptr;
            g::GraphExec ex = nullptr;
            ck(g::begin_capture(stream));
            const bool cap_ok = md::batch_tree16_gdn_adjoint_ro_seqs_raw(
                pt, false, d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), seg0,
                d_raw_g.as<float>(), d_qkv_g.as<float>(), d_a_g.as<float>(), d_b_g.as<float>(),
                d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(),
                d_gat_g.as<float>(), d_xh_g.as<void>(), d_hd.as<uint32_t>(),
                d_trees.as<p::PolyTreeSpec16>(), kSeqIds,
                kDim, kVHeads, kKHeads, kR, kEps, stream,
                d_segs.as<p::MetalStepTree16SegMeta>());
            ck(g::end_capture(stream, &gr));
            check(cap_ok, "6.2 GDN 2-stage adjoint d_segs capture ok");
            ck(g::graph_instantiate(&ex, gr));
            for (const WaterfillStep& st : steps) {
                upload_step_trees(st);
                ck(g::graph_launch(ex, stream));
                ck(g::stream_synchronize(stream));
                const p::Q4GdnRoSeqs seg_r = make_gdn_segs(st, false);
                const bool ref_ok = md::batch_tree16_gdn_adjoint_ro_seqs_raw(
                    pt, false, d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), seg_r,
                    d_raw_r.as<float>(), d_qkv_r.as<float>(), d_a_r.as<float>(), d_b_r.as<float>(),
                    d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(),
                    d_gat_r.as<float>(), d_xh_r.as<void>(), d_hd.as<uint32_t>(),
                    d_trees.as<p::PolyTreeSpec16>(), kSeqIds,
                    kDim, kVHeads, kKHeads, kR, kEps, stream, nullptr);
                ck(g::stream_synchronize(stream));
                check(ref_ok, "6.2 GDN 2-stage adjoint eager ref ok");
                const auto xh_g = d_xh_g.read<uint16_t>(size_t(kR) * kDInner);
                const auto xh_r = d_xh_r.read<uint16_t>(size_t(kR) * kDInner);
                check(std::memcmp(xh_g.data(), xh_r.data(), xh_g.size() * 2u) == 0,
                      "6.2 GDN 2-stage adjoint d_segs graph replay out_xh bit-exact");
            }
            ck(g::graph_exec_destroy(ex));
            ck(g::graph_destroy(gr));
        }
        std::printf("[PASS] 6.2 GDN fused (P=4/P=1, FP32/BF16) + 2-stage adjoint (P=1/P=8) d_segs single-graph replay bit-exact\n");
    }

    // 6.3 QSA Tree16 4 helpers (idx_stash_pool + qsa_score_spec + remap_sel_ids + build_dense_sel):
    //     1 captured graph replayed across all 4 partitions vs eager direct.
    {
        constexpr int kIdxDim = 128;
        constexpr int kIdxHeads = 4;
        constexpr int kIdxBlock = 4;
        constexpr int kMaxBlocks = 144;
        constexpr int kScoreStride = 160;
        constexpr int kSelCap = 640;
        constexpr int kRing = 128;
        constexpr int kNRot = 64;
        constexpr int kSections = 32;
        constexpr float kTheta = 1.0f;
        constexpr float kEps = 1e-6f;

        Buffer d_kraw(rand_vec(size_t(kR) * kIdxDim, rng, -0.5f, 0.5f));
        Buffer d_knorm(rand_vec(kIdxDim, rng, 0.5f, 1.5f));
        Buffer d_iq(rand_vec(size_t(kR) * kIdxHeads * kIdxDim, rng, -0.5f, 0.5f));
        std::vector<std::unique_ptr<Buffer>> d_rings(kSeqs);
        const float* ring_ptrs[kSeqs]{};
        for (int si = 0; si < kSeqs; ++si) {
            d_rings[(size_t) si] = std::make_unique<Buffer>(rand_vec(size_t(kRing) * kIdxDim, rng, -0.4f, 0.4f));
            ring_ptrs[si] = d_rings[(size_t) si]->as<float>();
        }
        Buffer d_at(size_t(kR) * 2u * sizeof(long long));
        Buffer d_ro_g(size_t(kR) * kIdxDim * 4u), d_pool_g(size_t(kR) * kIdxDim * 4u);
        Buffer d_ro_r(size_t(kR) * kIdxDim * 4u), d_pool_r(size_t(kR) * kIdxDim * 4u);
        const std::vector<float> sc_init(size_t(kR) * kScoreStride, -123.0f);
        Buffer d_sc_g(sc_init), d_sc_r(sc_init);
        Buffer d_ids_g(size_t(kR) * kSelCap * 4u), d_cnt_g(size_t(kR) * 4u);
        Buffer d_ids_r(size_t(kR) * kSelCap * 4u), d_cnt_r(size_t(kR) * 4u);
        Buffer d_dids_g(size_t(kR) * kSelCap * 4u), d_dcnt_g(size_t(kR) * 4u);
        Buffer d_dids_r(size_t(kR) * kSelCap * 4u), d_dcnt_r(size_t(kR) * 4u);

        auto build_desc = [&](const WaterfillStep& st, bool with_dsegs) {
            p::Q4Tree16SeqsDesc d{};
            d.d_trees = d_trees.as<p::PolyTreeSpec16>();
            d.at = d_at.as<long long>();
            d.d_segs = with_dsegs ? d_segs.as<p::MetalStepTree16SegMeta>() : nullptr;
            d.n_seqs = kSeqs;
            for (int si = 0, cur = 0; si < kSeqs; ++si) {
                d.first[si] = cur;
                d.rows[si] = st.counts[si];
                d.tree_idx[si] = kSeqIds[si];
                cur += st.counts[si];
            }
            return d;
        };
        auto upload_at_and_remap = [&](const WaterfillStep& st, std::vector<int32_t>& raw_ids,
                                       std::vector<int32_t>& raw_cnt) {
            long long at_h[kR * 2]{};
            raw_ids.assign(size_t(kR) * kSelCap, -1);
            raw_cnt.assign(size_t(kR), 0);
            for (int si = 0, cur = 0; si < kSeqs; ++si) {
                const int p0 = int(kPos0[si]);
                for (int u = 0; u < st.counts[si]; ++u) {
                    const int r = cur + u;
                    const int dep = st.trees[si].depth[u];
                    at_h[2 * r] = kPos0[si] + dep;
                    at_h[2 * r + 1] = kPos0[si] + dep;
                    int cnt = 0;
                    for (int c = 0; c < p0; c += 17) raw_ids[size_t(r * kSelCap + cnt++)] = c;
                    for (int d = 0; d <= dep + 2; ++d) raw_ids[size_t(r * kSelCap + cnt++)] = p0 + d;
                    raw_cnt[(size_t) r] = cnt;
                }
                cur += st.counts[si];
            }
            d_at.put(at_h, sizeof(at_h));
        };

        upload_step_trees(steps[0]);
        std::vector<int32_t> tmp_ids, tmp_cnt;
        upload_at_and_remap(steps[0], tmp_ids, tmp_cnt);
        const p::Q4Tree16SeqsDesc desc0 = build_desc(steps[0], true);
        g::Graph gr = nullptr;
        g::GraphExec ex = nullptr;
        ck(g::begin_capture(stream));
        p::q4_tree16_idx_stash_pool_seqs(d_kraw.as<float>(), d_knorm.as<float>(), ring_ptrs,
                                         d_ro_g.as<float>(), d_pool_g.as<float>(), desc0,
                                         kIdxDim, kIdxBlock, kNRot, kTheta, kSections, kR, kEps, stream);
        p::q4_tree16_qsa_score_spec_seqs(d_iq.as<float>(), d_pool_g.as<float>(), d_sc_g.as<float>(), desc0,
                                         kScoreStride, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock, kR, stream);
        p::q4_tree16_remap_sel_ids_seqs(d_ids_g.as<int32_t>(), d_cnt_g.as<int32_t>(), desc0, kSelCap, kR, stream);
        p::q4_tree16_build_dense_sel_seqs(desc0, d_dids_g.as<int32_t>(), kSelCap, d_dcnt_g.as<int32_t>(), kR, stream);
        ck(g::end_capture(stream, &gr));
        ck(g::graph_instantiate(&ex, gr));

        for (const WaterfillStep& st : steps) {
            upload_step_trees(st);
            std::vector<int32_t> raw_ids, raw_cnt;
            upload_at_and_remap(st, raw_ids, raw_cnt);
            d_sc_g.put(sc_init.data(), sc_init.size() * 4u);
            d_ids_g.put(raw_ids.data(), raw_ids.size() * 4u);
            d_cnt_g.put(raw_cnt.data(), raw_cnt.size() * 4u);
            ck(g::graph_launch(ex, stream));
            ck(g::stream_synchronize(stream));

            const p::Q4Tree16SeqsDesc desc_r = build_desc(st, false);
            d_sc_r.put(sc_init.data(), sc_init.size() * 4u);
            d_ids_r.put(raw_ids.data(), raw_ids.size() * 4u);
            d_cnt_r.put(raw_cnt.data(), raw_cnt.size() * 4u);
            p::q4_tree16_idx_stash_pool_seqs(d_kraw.as<float>(), d_knorm.as<float>(), ring_ptrs,
                                             d_ro_r.as<float>(), d_pool_r.as<float>(), desc_r,
                                             kIdxDim, kIdxBlock, kNRot, kTheta, kSections, kR, kEps, stream);
            p::q4_tree16_qsa_score_spec_seqs(d_iq.as<float>(), d_pool_r.as<float>(), d_sc_r.as<float>(), desc_r,
                                             kScoreStride, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock, kR, stream);
            p::q4_tree16_remap_sel_ids_seqs(d_ids_r.as<int32_t>(), d_cnt_r.as<int32_t>(), desc_r, kSelCap, kR, stream);
            p::q4_tree16_build_dense_sel_seqs(desc_r, d_dids_r.as<int32_t>(), kSelCap, d_dcnt_r.as<int32_t>(), kR, stream);
            ck(g::stream_synchronize(stream));

            check(d_ro_g.read<float>(size_t(kR) * kIdxDim) == d_ro_r.read<float>(size_t(kR) * kIdxDim),
                  "6.3 idx_stash_pool ro_kraw bit-exact");
            check(d_pool_g.read<float>(size_t(kR) * kIdxDim) == d_pool_r.read<float>(size_t(kR) * kIdxDim),
                  "6.3 idx_stash_pool spec_pool bit-exact");
            const auto scg = d_sc_g.read<float>(sc_init.size());
            const auto scr = d_sc_r.read<float>(sc_init.size());
            check(std::memcmp(scg.data(), scr.data(), scg.size() * 4u) == 0,
                  "6.3 qsa_score_spec bit-exact");
            check(d_cnt_g.read<int32_t>(kR) == d_cnt_r.read<int32_t>(kR), "6.3 remap sel_count bit-exact");
            check(d_ids_g.read<int32_t>(size_t(kR) * kSelCap) == d_ids_r.read<int32_t>(size_t(kR) * kSelCap),
                  "6.3 remap sel_ids bit-exact");
            check(d_dcnt_g.read<int32_t>(kR) == d_dcnt_r.read<int32_t>(kR), "6.3 dense sel_count bit-exact");
            check(d_dids_g.read<int32_t>(size_t(kR) * kSelCap) == d_dids_r.read<int32_t>(size_t(kR) * kSelCap),
                  "6.3 dense sel_ids bit-exact");
        }
        ck(g::graph_exec_destroy(ex));
        ck(g::graph_destroy(gr));
        std::printf("[PASS] 6.3 QSA 4 Tree16 helpers d_segs single-graph replay bit-exact across 4 partitions\n");
    }

    // 6.4 KV Store NVFP4 (both pfx_len==0 and pfx_len>0): 1 captured graph vs eager direct.
    {
        constexpr int kNKv = 4;
        constexpr int kHeadDim = 256;
        constexpr int kKvElems = kNKv * kHeadDim;
        constexpr int kCapTok = 600;
        constexpr size_t kRowBytes = size_t(kNKv) * 144u;
        constexpr size_t kBufBytes = size_t(kCapTok) * kRowBytes;

        Buffer d_k(rand_vec(size_t(kR) * kKvElems, rng, -2.0f, 2.0f));
        Buffer d_v(rand_vec(size_t(kR) * kKvElems, rng, -2.0f, 2.0f));
        Buffer d_kv_at(size_t(kR) * 2u * sizeof(long long));
        const std::vector<uint8_t> zeros_kv(kBufBytes, 0u);

        for (bool with_pfx : {false, true}) {
            const int32_t pfx_lens[kSeqs] = {
                with_pfx ? 64 : 0, with_pfx ? 96 : 0, with_pfx ? 128 : 0, with_pfx ? 64 : 0
            };
            std::vector<std::unique_ptr<Buffer>> dk_g(kSeqs), dv_g(kSeqs), dk_r(kSeqs), dv_r(kSeqs);
            for (int si = 0; si < kSeqs; ++si) {
                dk_g[(size_t) si] = std::make_unique<Buffer>(kBufBytes);
                dv_g[(size_t) si] = std::make_unique<Buffer>(kBufBytes);
                dk_r[(size_t) si] = std::make_unique<Buffer>(kBufBytes);
                dv_r[(size_t) si] = std::make_unique<Buffer>(kBufBytes);
            }

            p::Q4MetalKvSeqs seg_kv{};
            seg_kv.n_rows = kR;
            seg_kv.is_nvfp4 = 1;
            for (int si = 0; si < kSeqs; ++si) {
                seg_kv.k_data[si] = dk_g[(size_t) si]->as<void>();
                seg_kv.v_data[si] = dv_g[(size_t) si]->as<void>();
                seg_kv.pfx_len[si] = pfx_lens[si];
            }
            upload_step_trees(steps[0]);
            g::Graph gr = nullptr;
            g::GraphExec ex = nullptr;
            ck(g::begin_capture(stream));
            p::q4_kv_store_seqs_metal(d_k.as<float>(), d_v.as<float>(), seg_kv, d_kv_at.as<long long>(),
                                      kKvElems, stream, kHeadDim, d_segs.as<p::MetalStepTree16SegMeta>(), kSeqs);
            ck(g::end_capture(stream, &gr));
            ck(g::graph_instantiate(&ex, gr));

            for (const WaterfillStep& st : steps) {
                upload_step_trees(st);
                long long kv_at_h[kR * 2]{};
                p::Q4MetalKvSeqs row_kv{};
                row_kv.n_rows = kR;
                row_kv.is_nvfp4 = 1;
                for (int si = 0, cur = 0; si < kSeqs; ++si) {
                    dk_g[(size_t) si]->put(zeros_kv.data(), kBufBytes);
                    dv_g[(size_t) si]->put(zeros_kv.data(), kBufBytes);
                    dk_r[(size_t) si]->put(zeros_kv.data(), kBufBytes);
                    dv_r[(size_t) si]->put(zeros_kv.data(), kBufBytes);
                    for (int u = 0; u < st.counts[si]; ++u) {
                        const int r = cur + u;
                        kv_at_h[2 * r] = kPos0[si] + u;
                        kv_at_h[2 * r + 1] = 0;
                        row_kv.k_data[r] = dk_r[(size_t) si]->as<void>();
                        row_kv.v_data[r] = dv_r[(size_t) si]->as<void>();
                        row_kv.pfx_len[r] = pfx_lens[si];
                    }
                    cur += st.counts[si];
                }
                d_kv_at.put(kv_at_h, sizeof(kv_at_h));
                ck(g::graph_launch(ex, stream));
                ck(g::stream_synchronize(stream));

                p::q4_kv_store_seqs_metal(d_k.as<float>(), d_v.as<float>(), row_kv, d_kv_at.as<long long>(),
                                          kKvElems, stream, kHeadDim, nullptr, 0);
                ck(g::stream_synchronize(stream));

                for (int si = 0; si < kSeqs; ++si) {
                    const auto kg = dk_g[(size_t) si]->read<uint8_t>(kBufBytes);
                    const auto kr = dk_r[(size_t) si]->read<uint8_t>(kBufBytes);
                    const auto vg = dv_g[(size_t) si]->read<uint8_t>(kBufBytes);
                    const auto vr = dv_r[(size_t) si]->read<uint8_t>(kBufBytes);
                    check(kg == kr, "6.4 NVFP4 KV store d_segs K bit-exact");
                    check(vg == vr, "6.4 NVFP4 KV store d_segs V bit-exact");
                }
            }
            ck(g::graph_exec_destroy(ex));
            ck(g::graph_destroy(gr));
        }
        std::printf("[PASS] 6.4 NVFP4 KV store (pfx==0 & pfx>0) d_segs single-graph replay bit-exact\n");
    }

    // 6.5 QSA Score (Mode 1 CoW shared prefix + Mode 0 independent prompts pfx_blocks==0):
    //     1 captured graph replayed across all 4 partitions.
    if (md::qsa_a10_shared_pfx_ready()) {
        constexpr int kIdxDim = 128;
        constexpr int kIdxHeads = 4;
        constexpr int kIdxBlock = 4;
        constexpr int kMaxBlocks = 160;
        constexpr int kPfxBlocks = 80;
        constexpr int kScoreStride = 160;

        const auto iq_f = rand_vec(size_t(kR) * kIdxHeads * kIdxDim, rng, -0.5f, 0.5f);
        Buffer d_iq(iq_f);
        auto make_f16_pool = [&](int n_blks) {
            const auto fv = rand_vec(size_t(n_blks) * kIdxDim, rng, -0.5f, 0.5f);
            std::vector<uint16_t> hv(fv.size());
            for (size_t i = 0; i < fv.size(); ++i) hv[i] = f32_to_fp16(fv[i]);
            auto b = std::make_unique<Buffer>(hv.size() * 2u);
            b->put(hv.data(), hv.size() * 2u);
            return b;
        };
        auto d_pfx_pool = make_f16_pool(kPfxBlocks);
        std::vector<std::unique_ptr<Buffer>> d_sfx_cow(kSeqs), d_full_ind(kSeqs);
        for (int si = 0; si < kSeqs; ++si) {
            d_sfx_cow[(size_t) si] = make_f16_pool(kMaxBlocks - kPfxBlocks);
            d_full_ind[(size_t) si] = make_f16_pool(kMaxBlocks);
        }
        Buffer d_at(size_t(kR) * 2u * sizeof(long long));
        Buffer d_sc_g(size_t(kR) * kScoreStride * 4u), d_sc_r(size_t(kR) * kScoreStride * 4u);
        auto upload_at_for_step = [&](const WaterfillStep& st) {
            long long at_h[kR * 2]{};
            for (int si = 0, cur = 0; si < kSeqs; ++si) {
                for (int u = 0; u < st.counts[si]; ++u) {
                    const int r = cur + u;
                    at_h[2 * r] = kPos0[si] + st.trees[si].depth[u];
                    at_h[2 * r + 1] = at_h[2 * r];
                }
                cur += st.counts[si];
            }
            d_at.put(at_h, sizeof(at_h));
        };

        // 6.5a Mode 1: Shared CoW prefix (pfx_blocks == 80) -> bit-exact vs eager shared_pfx_raw
        {
            p::QsaA10SharedPfxScoreDesc desc0{};
            desc0.pfx_idx_pool = d_pfx_pool->as<void>();
            desc0.pfx_blocks = kPfxBlocks;
            desc0.n_segs = kSeqs;
            desc0.total_rows = kR;
            desc0.uniform_committed = 1;
            for (int si = 0; si < kSeqs; ++si) desc0.sfx_idx_pool[si] = d_sfx_cow[(size_t) si]->as<void>();

            upload_step_trees(steps[0]);
            upload_at_for_step(steps[0]);
            g::Graph gr = nullptr;
            g::GraphExec ex = nullptr;
            ck(g::begin_capture(stream));
            const bool cap_ok = md::qsa_a10_score_shared_pfx_raw(
                d_iq.as<float>(), desc0, d_sc_g.as<float>(), kScoreStride, kMaxBlocks,
                kIdxHeads, kIdxDim, kIdxBlock, /*f16_idx=*/true, stream, /*dev_k=*/true,
                d_segs.as<p::MetalStepTree16SegMeta>(), d_at.as<long long>());
            ck(g::end_capture(stream, &gr));
            check(cap_ok, "6.5a QSA score Mode 1 d_segs capture ok");
            ck(g::graph_instantiate(&ex, gr));

            for (const WaterfillStep& st : steps) {
                upload_step_trees(st);
                upload_at_for_step(st);
                ck(g::graph_launch(ex, stream));
                ck(g::stream_synchronize(stream));

                p::QsaA10SharedPfxScoreDesc desc_r{};
                desc_r.pfx_idx_pool = d_pfx_pool->as<void>();
                desc_r.pfx_blocks = kPfxBlocks;
                desc_r.n_segs = kSeqs;
                desc_r.total_rows = kR;
                desc_r.uniform_committed = 1;
                for (int si = 0, cur = 0; si < kSeqs; ++si) {
                    desc_r.seg_first[si] = cur;
                    desc_r.seg_rows[si] = st.counts[si];
                    desc_r.seg_at[si] = d_at.as<long long>() + 2 * cur;
                    desc_r.seg_pos[si] = kPos0[si];
                    desc_r.sfx_idx_pool[si] = d_sfx_cow[(size_t) si]->as<void>();
                    cur += st.counts[si];
                }
                const bool ref_ok = md::qsa_a10_score_shared_pfx_raw(
                    d_iq.as<float>(), desc_r, d_sc_r.as<float>(), kScoreStride, kMaxBlocks,
                    kIdxHeads, kIdxDim, kIdxBlock, /*f16_idx=*/true, stream, /*dev_k=*/true, nullptr, nullptr);
                ck(g::stream_synchronize(stream));
                check(ref_ok, "6.5a QSA score Mode 1 eager ref ok");

                const auto scg = d_sc_g.read<float>(size_t(kR) * kScoreStride);
                const auto scr = d_sc_r.read<float>(size_t(kR) * kScoreStride);
                check(std::memcmp(scg.data(), scr.data(), scg.size() * 4u) == 0,
                      "6.5a QSA score Mode 1 d_segs graph replay bit-exact");
            }
            ck(g::graph_exec_destroy(ex));
            ck(g::graph_destroy(gr));
        }

        // 6.5b Mode 0: Independent non-CoW prompts (pfx_blocks == 0) -> verified vs q4_qsa_score_f16 baseline!
        {
            p::QsaA10SharedPfxScoreDesc desc0{};
            desc0.pfx_idx_pool = nullptr;
            desc0.pfx_blocks = 0;
            desc0.n_segs = kSeqs;
            desc0.total_rows = kR;
            desc0.uniform_committed = 1;
            for (int si = 0; si < kSeqs; ++si) desc0.sfx_idx_pool[si] = d_full_ind[(size_t) si]->as<void>();

            upload_step_trees(steps[0]);
            upload_at_for_step(steps[0]);
            g::Graph gr = nullptr;
            g::GraphExec ex = nullptr;
            ck(g::begin_capture(stream));
            const bool cap_ok = md::qsa_a10_score_shared_pfx_raw(
                d_iq.as<float>(), desc0, d_sc_g.as<float>(), kScoreStride, kMaxBlocks,
                kIdxHeads, kIdxDim, kIdxBlock, /*f16_idx=*/true, stream, /*dev_k=*/true,
                d_segs.as<p::MetalStepTree16SegMeta>(), d_at.as<long long>());
            ck(g::end_capture(stream, &gr));
            check(cap_ok, "6.5b QSA score Mode 0 (pfx_blocks==0) d_segs capture ok");
            ck(g::graph_instantiate(&ex, gr));

            float max_err = 0.0f;
            for (const WaterfillStep& st : steps) {
                upload_step_trees(st);
                upload_at_for_step(st);
                ck(g::graph_launch(ex, stream));
                ck(g::stream_synchronize(stream));

                // Reference: per-sequence q4_qsa_score_f16(..., uniform_committed=true)
                for (int si = 0, cur = 0; si < kSeqs; ++si) {
                    p::q4_qsa_score_f16(
                        d_iq.as<float>() + size_t(cur) * kIdxHeads * kIdxDim,
                        d_full_ind[(size_t) si]->as<uint16_t>(),
                        d_sc_r.as<float>() + size_t(cur) * kScoreStride,
                        kScoreStride, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock,
                        kPos0[si], st.counts[si], stream,
                        d_at.as<long long>() + 2 * cur, nullptr, /*uniform_committed=*/true);
                    cur += st.counts[si];
                }
                ck(g::stream_synchronize(stream));

                const auto scg = d_sc_g.read<float>(size_t(kR) * kScoreStride);
                const auto scr = d_sc_r.read<float>(size_t(kR) * kScoreStride);
                for (size_t i = 0; i < scg.size(); ++i) {
                    if (std::isinf(scr[i])) {
                        check(std::isinf(scg[i]) && scg[i] < 0.0f, "6.5b Mode 0 -INFINITY mask exact");
                    } else {
                        max_err = std::max(max_err, std::fabs(scg[i] - scr[i]));
                    }
                }
            }
            check(max_err < 2e-2f, "6.5b QSA score Mode 0 (pfx_blocks==0) matches q4_qsa_score_f16");
            ck(g::graph_exec_destroy(ex));
            ck(g::graph_destroy(gr));
            std::printf("[PASS] 6.5 QSA score Mode 1 (bit-exact) & Mode 0 pfx==0 (max_err=%.5f) single-graph replay\n",
                        max_err);
        }
    }

    // 6.6 QSA NVFP4 MPP Attend with d_groups_override + trailing {row0=-1, qt=0} padding:
    //     n_groups_cap=10 hosting 8, 9, 10, 10 live groups across 4 partitions inside ONE captured graph.
    if (p::metal_qsa_a10_nvfp4_mpp_enabled()) {
        constexpr int kDim = 256;
        constexpr int kNHead = 16;
        constexpr int kNKv = 4;
        constexpr int kSelCap = 256;
        constexpr int kPfxLen = 128;
        constexpr int kSfxCap = 320;
        constexpr int kNGroupsCap = (kR + kSeqs) / 2;  // 10
        constexpr float kScale = 1.0f / 16.0f;
        constexpr size_t kRowBytes = size_t(kNKv) * 144u;

        p::q4_qsa_a10_nvfp4_mpp_warm_stream(stream, 64, kNKv, 0);
        check(p::q4_qsa_a10_nvfp4_mpp_stream_ready(stream, kR, kNKv),
              "6.6 NVFP4 MPP stream ready after warm_stream");
        struct ReleaseMppStream {
            g::Stream s;
            ~ReleaseMppStream() { p::q4_qsa_a10_nvfp4_mpp_release_stream(s); }
        } release_mpp{stream};

        // Populate NVFP4 KV caches cleanly using q4_kv_store_seqs_metal (guarantees valid NVFP4 encoding).
        auto make_nvfp4_buf = [&](int n_tok) {
            auto b = std::make_unique<Buffer>(size_t(n_tok) * kRowBytes);
            std::vector<uint8_t> raw(size_t(n_tok) * kRowBytes);
            std::uniform_int_distribution<int> byte_dist(0, 255);
            for (int t = 0; t < n_tok; ++t) {
                for (int h = 0; h < kNKv; ++h) {
                    uint8_t* p_h = raw.data() + size_t(t) * kRowBytes + size_t(h) * 144u;
                    for (int i = 0; i < 128; ++i) p_h[i] = uint8_t(byte_dist(rng));
                    for (int s = 0; s < 16; ++s) p_h[128 + s] = uint8_t(0x30 + (byte_dist(rng) & 0x0F));
                }
            }
            b->put(raw.data(), raw.size());
            return b;
        };
        auto d_pfx_k = make_nvfp4_buf(kPfxLen);
        auto d_pfx_v = make_nvfp4_buf(kPfxLen);
        std::vector<std::unique_ptr<Buffer>> d_ks(kSeqs), d_vs(kSeqs);
        for (int si = 0; si < kSeqs; ++si) {
            d_ks[(size_t) si] = make_nvfp4_buf(kSfxCap);
            d_vs[(size_t) si] = make_nvfp4_buf(kSfxCap);
        }

        Buffer d_q(rand_vec(size_t(kR) * kNHead * kDim, rng, -0.5f, 0.5f));
        Buffer d_qg(rand_vec(size_t(kR) * kNHead * 2 * kDim, rng, -0.5f, 0.5f));
        Buffer d_sel_ids(size_t(kR) * kSelCap * 4u);
        Buffer d_sel_cnt(size_t(kR) * 4u);
        Buffer d_part(size_t(kR) * kNHead * 32u * (kDim + 2) * 4u);
        Buffer d_xh_g(size_t(kR) * kNHead * kDim * 2u), d_xh_r(size_t(kR) * kNHead * kDim * 2u);
        Buffer d_groups(size_t(kNGroupsCap) * sizeof(md::QsaA10SeqsGroupDesc));

        auto map_dev = [](const void* ptr) -> const void* {
            if (!ptr) return nullptr;
            if (void* mp = g::metal_host_ptr(const_cast<void*>(ptr), 1)) return mp;
            return ptr;
        };

        for (bool use_cow : {false, true}) {
            auto prep_step = [&](const WaterfillStep& st, md::QsaA10SeqsDevDesc* h_descs) {
                std::vector<int32_t> sids(size_t(kR) * kSelCap, -1);
                std::vector<int32_t> scnt(size_t(kR), 0);
                md::QsaA10SeqsGroupDesc grps[kNGroupsCap]{};
                int ng = 0;
                const int max_tok = use_cow ? (kPfxLen + kSfxCap - 4) : (kSfxCap - 4);
                for (int si = 0, cur = 0; si < kSeqs; ++si) {
                    const void* ks = d_ks[(size_t) si]->as<void>();
                    const void* vs = d_vs[(size_t) si]->as<void>();
                    const void* pk = use_cow ? d_pfx_k->as<void>() : nullptr;
                    const void* pv = use_cow ? d_pfx_v->as<void>() : nullptr;
                    const int pl = use_cow ? kPfxLen : 0;
                    for (int u = 0; u < st.counts[si]; ++u) {
                        const int r = cur + u;
                        h_descs[r] = {ks, vs, pk, pv, pl, 0};
                        const int n_sel = 64 + ((si * 13 + u * 7) & 63);
                        scnt[(size_t) r] = n_sel;
                        for (int j = 0; j < n_sel; ++j) {
                            sids[size_t(r * kSelCap + j)] = (j * 2 + (si & 1)) % max_tok;
                        }
                        std::sort(sids.begin() + r * kSelCap, sids.begin() + r * kSelCap + n_sel);
                        auto it_u = std::unique(sids.begin() + r * kSelCap, sids.begin() + r * kSelCap + n_sel);
                        scnt[(size_t) r] = int32_t(it_u - (sids.begin() + r * kSelCap));
                    }
                    for (int off = 0; off < st.counts[si]; off += 2) {
                        auto& gd = grps[ng++];
                        gd.k_data = map_dev(ks);
                        gd.v_data = map_dev(vs);
                        gd.pfx_k_data = map_dev(pk);
                        gd.pfx_v_data = map_dev(pv);
                        gd.pfx_len = pl;
                        gd.row0 = cur + off;
                        gd.qt = std::min(2, st.counts[si] - off);
                        gd.pad = 0;
                    }
                    cur += st.counts[si];
                }
                check(ng <= kNGroupsCap, "6.6 live groups <= n_groups_cap");
                for (int gi = ng; gi < kNGroupsCap; ++gi) {
                    grps[gi] = {nullptr, nullptr, nullptr, nullptr, 0, -1, 0, 0};
                }
                d_groups.put(grps, sizeof(grps));
                d_sel_ids.put(sids.data(), sids.size() * 4u);
                d_sel_cnt.put(scnt.data(), scnt.size() * 4u);
            };

            md::QsaA10SeqsDevDesc h_descs0[kR]{};
            prep_step(steps[0], h_descs0);
            g::Graph gr = nullptr;
            g::GraphExec ex = nullptr;
            ck(g::begin_capture(stream));
            const bool cap_ok = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                d_q.as<float>(), h_descs0, kR, use_cow,
                d_sel_ids.as<int32_t>(), kSelCap, d_sel_cnt.as<int32_t>(),
                d_qg.as<float>(), d_xh_g.as<void>(), nullptr, nullptr,
                d_part.as<float>(), size_t(kR) * kNHead * 32u * (kDim + 2),
                kDim, kNHead, kNKv, kScale, stream,
                d_groups.as<md::QsaA10SeqsGroupDesc>(), kNGroupsCap);
            ck(g::end_capture(stream, &gr));
            check(cap_ok, "6.6 NVFP4 MPP d_groups_override capture ok");
            ck(g::graph_instantiate(&ex, gr));

            float max_err = 0.0f;
            for (const WaterfillStep& st : steps) {
                md::QsaA10SeqsDevDesc h_descs[kR]{};
                prep_step(st, h_descs);
                ck(g::graph_launch(ex, stream));
                ck(g::stream_synchronize(stream));

                const bool ref_ok = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                    d_q.as<float>(), h_descs, kR, use_cow,
                    d_sel_ids.as<int32_t>(), kSelCap, d_sel_cnt.as<int32_t>(),
                    d_qg.as<float>(), d_xh_r.as<void>(), nullptr, nullptr,
                    d_part.as<float>(), size_t(kR) * kNHead * 32u * (kDim + 2),
                    kDim, kNHead, kNKv, kScale, stream, nullptr, 0);
                ck(g::stream_synchronize(stream));
                check(ref_ok, "6.6 NVFP4 MPP eager ref ok");

                const auto xhg = d_xh_g.read<uint16_t>(size_t(kR) * kNHead * kDim);
                const auto xhr = d_xh_r.read<uint16_t>(size_t(kR) * kNHead * kDim);
                for (size_t i = 0; i < xhg.size(); ++i) {
                    max_err = std::max(max_err, std::fabs(fp16_to_f32(xhg[i]) - fp16_to_f32(xhr[i])));
                }
            }
            check(max_err < 2e-3f, "6.6 NVFP4 MPP d_groups_override single-graph replay matches eager inline");
            ck(g::graph_exec_destroy(ex));
            ck(g::graph_destroy(gr));
            std::printf("[PASS] 6.6 NVFP4 MPP d_groups_override (use_cow=%d, n_groups_cap=%d, 8->9->10 live) max_err=%.6f\n",
                        int(use_cow), kNGroupsCap, max_err);
        }

        // 6.6b Homogeneous <=4K shared-prefix FP16 pre-dequant path (use_pfx_f16 == true, n_groups_cap >= 16):
        //      R=32, n=8, n_groups_cap=20 hosting 16 -> 18 -> 20 live groups (+ trailing {row0=-1, qt=0} padding)
        //      inside ONE captured graph vs eager direct calls.
        if (p::metal_qsa_a10_nvfp4_pfx_f16_enabled()) {
            constexpr int kR32 = 32;
            constexpr int kSeqs8 = 8;
            constexpr int kNGroupsCap20 = (kR32 + kSeqs8) / 2;  // 20 >= kQsaNvfp4PfxF16MinGroups (16)
            const int parts32[3][kSeqs8] = {
                {4, 4, 4, 4, 4, 4, 4, 4},  // 16 live + 4 padded
                {5, 4, 4, 4, 4, 4, 4, 3},  // 18 live + 2 padded
                {5, 5, 5, 5, 3, 3, 3, 3},  // 20 live + 0 padded
            };
            p::q4_qsa_a10_nvfp4_mpp_warm_stream(stream, 64, kNKv, kPfxLen);
            check(p::q4_qsa_a10_nvfp4_mpp_stream_ready(stream, kR32, kNKv),
                  "6.6b NVFP4 MPP stream ready after pfx_f16 warm_stream");

            std::vector<std::unique_ptr<Buffer>> d_ks8(kSeqs8), d_vs8(kSeqs8);
            for (int si = 0; si < kSeqs8; ++si) {
                d_ks8[(size_t) si] = make_nvfp4_buf(kSfxCap);
                d_vs8[(size_t) si] = make_nvfp4_buf(kSfxCap);
            }
            Buffer d_q32(rand_vec(size_t(kR32) * kNHead * kDim, rng, -0.5f, 0.5f));
            Buffer d_qg32(rand_vec(size_t(kR32) * kNHead * 2 * kDim, rng, -0.5f, 0.5f));
            Buffer d_sel_ids32(size_t(kR32) * kSelCap * 4u);
            Buffer d_sel_cnt32(size_t(kR32) * 4u);
            Buffer d_part32(size_t(kR32) * kNHead * 32u * (kDim + 2) * 4u);
            Buffer d_xh32_g(size_t(kR32) * kNHead * kDim * 2u), d_xh32_r(size_t(kR32) * kNHead * kDim * 2u);
            Buffer d_groups32(size_t(kNGroupsCap20) * sizeof(md::QsaA10SeqsGroupDesc));

            auto prep_step32 = [&](const int* cnts, md::QsaA10SeqsDevDesc* h_descs) {
                std::vector<int32_t> sids(size_t(kR32) * kSelCap, -1);
                std::vector<int32_t> scnt(size_t(kR32), 0);
                md::QsaA10SeqsGroupDesc grps[kNGroupsCap20]{};
                int ng = 0;
                const int max_tok = kPfxLen + kSfxCap - 4;
                for (int si = 0, cur = 0; si < kSeqs8; ++si) {
                    const void* ks = d_ks8[(size_t) si]->as<void>();
                    const void* vs = d_vs8[(size_t) si]->as<void>();
                    const void* pk = d_pfx_k->as<void>();
                    const void* pv = d_pfx_v->as<void>();
                    for (int u = 0; u < cnts[si]; ++u) {
                        const int r = cur + u;
                        h_descs[r] = {ks, vs, pk, pv, kPfxLen, 0};
                        const int n_sel = 64 + ((si * 11 + u * 7) & 63);
                        for (int j = 0; j < n_sel; ++j) {
                            sids[size_t(r * kSelCap + j)] = (j * 2 + (si & 1)) % max_tok;
                        }
                        std::sort(sids.begin() + r * kSelCap, sids.begin() + r * kSelCap + n_sel);
                        auto it_u = std::unique(sids.begin() + r * kSelCap, sids.begin() + r * kSelCap + n_sel);
                        scnt[(size_t) r] = int32_t(it_u - (sids.begin() + r * kSelCap));
                    }
                    for (int off = 0; off < cnts[si]; off += 2) {
                        auto& gd = grps[ng++];
                        gd.k_data = map_dev(ks);
                        gd.v_data = map_dev(vs);
                        gd.pfx_k_data = map_dev(pk);
                        gd.pfx_v_data = map_dev(pv);
                        gd.pfx_len = kPfxLen;
                        gd.row0 = cur + off;
                        gd.qt = std::min(2, cnts[si] - off);
                        gd.pad = 0;
                    }
                    cur += cnts[si];
                }
                check(ng <= kNGroupsCap20, "6.6b live groups <= n_groups_cap=20");
                for (int gi = ng; gi < kNGroupsCap20; ++gi) {
                    grps[gi] = {nullptr, nullptr, nullptr, nullptr, 0, -1, 0, 0};
                }
                d_groups32.put(grps, sizeof(grps));
                d_sel_ids32.put(sids.data(), sids.size() * 4u);
                d_sel_cnt32.put(scnt.data(), scnt.size() * 4u);
            };

            md::QsaA10SeqsDevDesc h_descs0[kR32]{};
            prep_step32(parts32[0], h_descs0);
            g::Graph gr = nullptr;
            g::GraphExec ex = nullptr;
            ck(g::begin_capture(stream));
            const bool cap_ok = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                d_q32.as<float>(), h_descs0, kR32, /*use_cow=*/true,
                d_sel_ids32.as<int32_t>(), kSelCap, d_sel_cnt32.as<int32_t>(),
                d_qg32.as<float>(), d_xh32_g.as<void>(), nullptr, nullptr,
                d_part32.as<float>(), size_t(kR32) * kNHead * 32u * (kDim + 2),
                kDim, kNHead, kNKv, kScale, stream,
                d_groups32.as<md::QsaA10SeqsGroupDesc>(), kNGroupsCap20);
            ck(g::end_capture(stream, &gr));
            check(cap_ok, "6.6b NVFP4 MPP pfx_f16 d_groups_override capture ok");
            ck(g::graph_instantiate(&ex, gr));

            float max_err32 = 0.0f;
            for (int pi = 0; pi < 3; ++pi) {
                md::QsaA10SeqsDevDesc h_descs[kR32]{};
                prep_step32(parts32[pi], h_descs);
                ck(g::graph_launch(ex, stream));
                ck(g::stream_synchronize(stream));

                const bool ref_ok = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                    d_q32.as<float>(), h_descs, kR32, /*use_cow=*/true,
                    d_sel_ids32.as<int32_t>(), kSelCap, d_sel_cnt32.as<int32_t>(),
                    d_qg32.as<float>(), d_xh32_r.as<void>(), nullptr, nullptr,
                    d_part32.as<float>(), size_t(kR32) * kNHead * 32u * (kDim + 2),
                    kDim, kNHead, kNKv, kScale, stream, nullptr, 0);
                ck(g::stream_synchronize(stream));
                check(ref_ok, "6.6b NVFP4 MPP pfx_f16 eager ref ok");

                const auto xhg = d_xh32_g.read<uint16_t>(size_t(kR32) * kNHead * kDim);
                const auto xhr = d_xh32_r.read<uint16_t>(size_t(kR32) * kNHead * kDim);
                for (size_t i = 0; i < xhg.size(); ++i) {
                    max_err32 = std::max(max_err32, std::fabs(fp16_to_f32(xhg[i]) - fp16_to_f32(xhr[i])));
                }
            }
            check(max_err32 < 2e-3f, "6.6b NVFP4 MPP pfx_f16 d_groups_override single-graph replay matches eager");
            ck(g::graph_exec_destroy(ex));
            ck(g::graph_destroy(gr));
            std::printf("[PASS] 6.6b NVFP4 MPP pfx_f16 d_groups_override (R=32, n=8, n_groups_cap=20, 16->18->20 live) max_err=%.6f\n",
                        max_err32);
        }
    }
}

// ---------------------------------------------------------------------------
// Test 7: Policy & Atomic Rollback Gating for metal_tree16_indirect_step_enabled()
// ---------------------------------------------------------------------------
void test_metal_tree16_indirect_step_policy() {
    const bool had_mtl4 = g::metal::mtl4_active();
    struct PolicyCleanup {
        bool prev_mtl4;
        ~PolicyCleanup() {
            p::metal_tree16_indirect_step_set_override_for_test(-1);
            md::set_metal_force_m3_override_for_test(-1);
            md::set_metal_autotune_override_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
            if (g::metal::mtl4_active() != prev_mtl4) (void) g::metal::enable_mtl4(prev_mtl4);
        }
    } cleanup{had_mtl4};

    // 7.1 Explicit C++ test override
    p::metal_tree16_indirect_step_set_override_for_test(0);
    check(!p::metal_tree16_indirect_step_enabled(), "7.1 override=0 forces disabled");
    p::metal_tree16_indirect_step_set_override_for_test(1);
    check(p::metal_tree16_indirect_step_enabled(), "7.1 override=1 forces enabled");
    p::metal_tree16_indirect_step_set_override_for_test(-1);

    // 7.2 Hardware tier whitelist (strict apple10-ultra-96g+ only)
    const md::MetalHwTopo m4_16g = []() {
        md::MetalHwTopo t{};
        t.is_apple10 = false;
        t.gpu_gen = 16;
        t.gpu_cores = 10;
        t.host_ram_bytes = 16ULL << 30;
        t.from_iokit = true;
        return t;
    }();
    const md::MetalHwTopo pro_64g = make_synth_apple10_topo(20, 64);
    const md::MetalHwTopo max_64g = make_synth_apple10_topo(40, 64);
    const md::MetalHwTopo ultra_128g = make_synth_apple10_topo(64, 128);
    const md::MetalHwTopo apple11_128g = []() {
        md::MetalHwTopo t = make_synth_apple10_topo(64, 128);
        t.is_apple11 = true;
        t.gpu_gen = 18;
        return t;
    }();

    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(0);

    const bool can_mtl4 = g::metal::mtl4_sdk_supported() && g::metal::mtl4_device_supported();
    if (can_mtl4) {
        (void) g::metal::enable_mtl4(true);
    }
    const bool mtl4_now = g::metal::mtl4_active();

    md::set_hw_topo_override_for_test(&m4_16g);
    check(!p::metal_tree16_indirect_step_enabled(), "7.2 M4 16G stays disabled");
    md::set_hw_topo_override_for_test(&pro_64g);
    check(!p::metal_tree16_indirect_step_enabled(), "7.2 Apple10 Pro 64G stays disabled");
    md::set_hw_topo_override_for_test(&max_64g);
    check(!p::metal_tree16_indirect_step_enabled(), "7.2 Apple10 Max 64G stays disabled");
    md::set_hw_topo_override_for_test(&apple11_128g);
    check(!p::metal_tree16_indirect_step_enabled(), "7.2 Apple11 128G stays disabled");

    // 7.3 Apple10 Ultra 96G+ + all 3 atomic rollbacks (AUTOTUNE=0, FORCE_M3=1, MTL4=0)
    md::set_hw_topo_override_for_test(&ultra_128g);
    check(p::metal_tree16_indirect_step_enabled() == mtl4_now,
          "7.3 Apple10 Ultra 128G enabled iff mtl4_active()");

    md::set_metal_autotune_override_for_test(0);
    check(!p::metal_tree16_indirect_step_enabled(), "7.3 AUTOTUNE=0 rollback disables indirect step");
    md::set_metal_autotune_override_for_test(1);

    md::set_metal_force_m3_override_for_test(1);
    check(!p::metal_tree16_indirect_step_enabled(), "7.3 FORCE_M3=1 rollback disables indirect step");
    md::set_metal_force_m3_override_for_test(0);

    if (mtl4_now) {
        (void) g::metal::enable_mtl4(false);
        check(!g::metal::mtl4_active(), "7.3 enable_mtl4(false) deactivated MTL4");
        check(!p::metal_tree16_indirect_step_enabled(), "7.3 MTL4=0 rollback disables indirect step");
    }
    std::printf("[PASS] 7 Policy & rollback gates for metal_tree16_indirect_step_enabled() (mtl4_capable=%d)\n",
                int(mtl4_now));
}

// ---------------------------------------------------------------------------
// Test 8: Linear Waterfill PolyTreeSpec16 (is_linear==1) + Mixed Linear/Nonlinear
//         Single-Graph Replay Parity (including counts[i]==1 e.g. (5,4,3,1))
// ---------------------------------------------------------------------------
void test_metal_tree16_indirect_linear_waterfill_parity(g::Stream stream) {
    const bool had_mtl4 = g::metal::mtl4_active();
    const bool want_mtl4 = g::metal::mtl4_sdk_supported() && g::metal::mtl4_device_supported() &&
                           md::metal_mtl4_enabled();
    if (want_mtl4 && !had_mtl4) (void) g::metal::enable_mtl4(true);
    struct RestoreMtl4 {
        bool prev;
        ~RestoreMtl4() {
            if (g::metal::mtl4_active() != prev) (void) g::metal::enable_mtl4(prev);
        }
    } restore_mtl4{had_mtl4};

    auto make_linear_t16 = [](int c) {
        p::PolyTreeSpec16 ts{};
        p::fill_linear_poly_tree16(&ts, c);
        check(ts.n == c && ts.is_linear == 1 && ts.max_branch_slot == 0,
              "8 fill_linear_poly_tree16 invariants");
        return ts;
    };

    auto run_case = [&](const char* case_label, int kR, const std::vector<WaterfillStep>& steps) {
        constexpr int kSeqs = 4;
        constexpr int kSeqIds[kSeqs] = {2, 0, 3, 1};
        constexpr int64_t kPos0[kSeqs] = {385, 514, 448, 323};
        const int kNGroupsCap = (kR + kSeqs) / 2;

        std::mt19937 rng(0x20270319u ^ uint32_t(kR));
        Buffer d_segs(sizeof(p::MetalStepTree16SegMeta));
        Buffer d_trees(sizeof(p::PolyTreeSpec16) * kSeqs);
        auto upload_step = [&](const WaterfillStep& st) {
            p::PolyTreeSpec16 slot_trees[kSeqs]{};
            int sum_c = 0;
            int live_groups = 0;
            for (int si = 0; si < kSeqs; ++si) {
                slot_trees[kSeqIds[si]] = st.trees[si];
                sum_c += st.counts[si];
                live_groups += (st.counts[si] + 1) / 2;
            }
            check(sum_c == kR, "8 sum(counts) == R");
            check(live_groups <= kNGroupsCap, "8 live_groups <= (R + n) / 2");
            d_trees.put(slot_trees, sizeof(slot_trees));
            p::MetalStepTree16SegMeta meta{};
            fill_seg_meta(meta, kSeqIds, st.counts, kPos0, kSeqs, kR);
            d_segs.put(&meta, sizeof(meta));
        };

        // 8.1 GDN adjoint (metal_batch_tree16_gdn_adjoint_ro_seqs if supported, plus gdn_a10_fused_seqs_raw)
        {
            constexpr int kDim = 128;
            constexpr int kVHeads = 8;
            constexpr int kKHeads = 4;
            constexpr int kConvDim = (2 * kKHeads + kVHeads) * kDim;
            constexpr int kDInner = kVHeads * kDim;
            constexpr int kQgStride = kConvDim + kDInner;
            constexpr float kEps = 1e-6f;

            Buffer d_qg(rand_vec(size_t(kR) * kQgStride, rng, -0.5f, 0.5f));
            Buffer d_ba(rand_vec(size_t(kR) * 2 * kVHeads, rng, -0.4f, 0.4f));
            Buffer d_cw(rand_vec(size_t(kConvDim) * 4, rng, -0.3f, 0.3f));
            Buffer d_dt(rand_vec(kVHeads, rng, -0.3f, 0.3f));
            Buffer d_av(rand_vec(kVHeads, rng, -0.5f, -0.05f));
            Buffer d_on(rand_vec(kDim, rng, 0.5f, 1.5f));
            std::vector<std::unique_ptr<Buffer>> d_past(kSeqs), d_st(kSeqs);
            for (int si = 0; si < kSeqs; ++si) {
                d_past[(size_t) si] = std::make_unique<Buffer>(rand_vec(size_t(kConvDim) * 3, rng, -0.4f, 0.4f));
                d_st[(size_t) si] = std::make_unique<Buffer>(rand_vec(size_t(kVHeads) * kDim * kDim, rng, -0.25f, 0.25f));
            }
            Buffer d_raw_g(size_t(kR) * kConvDim * 4u), d_qkv_g(size_t(kR) * kConvDim * 4u);
            Buffer d_a_g(size_t(kR) * kVHeads * 4u), d_b_g(size_t(kR) * kVHeads * 4u);
            Buffer d_gat_g(size_t(kR) * kDInner * 4u), d_xh_g(size_t(kR) * kDInner * 2u);
            Buffer d_raw_r(size_t(kR) * kConvDim * 4u), d_qkv_r(size_t(kR) * kConvDim * 4u);
            Buffer d_a_r(size_t(kR) * kVHeads * 4u), d_b_r(size_t(kR) * kVHeads * 4u);
            Buffer d_gat_r(size_t(kR) * kDInner * 4u), d_xh_r(size_t(kR) * kDInner * 2u);
            Buffer d_hd(size_t(kSeqs) * kVHeads * 32u * 4u);
            const std::vector<uint32_t> zeros_hd(size_t(kSeqs) * kVHeads * 32u, 0u);
            d_hd.put(zeros_hd.data(), zeros_hd.size() * 4u);

            auto make_segs = [&](const WaterfillStep& st) {
                p::Q4GdnRoSeqs s{};
                s.n = kSeqs;
                for (int si = 0, cur = 0; si < kSeqs; ++si) {
                    s.first[si] = cur;
                    s.rows[si] = st.counts[si];
                    s.past[si] = d_past[(size_t) si]->as<float>();
                    s.state[si] = d_st[(size_t) si]->as<float>();
                    cur += st.counts[si];
                }
                return s;
            };

            const size_t xh_bytes = 2ULL * size_t(kR) * size_t(kDInner);
            const bool use_high_level = p::batch_tree16_indirect_ready(xh_bytes, false, stream);

            upload_step(steps[0]);
            const p::Q4GdnRoSeqs seg0 = make_segs(steps[0]);
            void* hl_xh_g = nullptr;
            g::Graph gr = nullptr;
            g::GraphExec ex = nullptr;
            ck(g::begin_capture(stream));
            if (use_high_level) {
                hl_xh_g = p::metal_batch_tree16_gdn_adjoint_ro_seqs(
                    d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), seg0,
                    d_raw_g.as<float>(), d_qkv_g.as<float>(), d_a_g.as<float>(), d_b_g.as<float>(),
                    d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(), d_gat_g.as<float>(),
                    d_trees.as<p::PolyTreeSpec16>(), kSeqIds,
                    kDim, kVHeads, kKHeads, kR, kEps, stream, /*state_bf16=*/false,
                    /*p_tiles=*/0, d_segs.as<p::MetalStepTree16SegMeta>());
                check(hl_xh_g != nullptr, "8.1 metal_batch_tree16_gdn_adjoint_ro_seqs d_segs capture ok");
            } else {
                const bool cap_ok = md::gdn_a10_fused_seqs_raw(
                    4, false, d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), seg0,
                    d_raw_g.as<float>(), d_qkv_g.as<float>(), d_a_g.as<float>(), d_b_g.as<float>(),
                    d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(),
                    d_gat_g.as<float>(), d_xh_g.as<void>(), d_hd.as<uint32_t>(), 32u,
                    d_trees.as<p::PolyTreeSpec16>(), /*tree_is_spec16=*/true, kSeqIds,
                    kDim, kVHeads, kKHeads, kR, kEps, stream,
                    d_segs.as<p::MetalStepTree16SegMeta>());
                check(cap_ok, "8.1 gdn_a10_fused_seqs_raw d_segs capture ok");
            }
            ck(g::end_capture(stream, &gr));
            ck(g::graph_instantiate(&ex, gr));

            for (const WaterfillStep& st : steps) {
                upload_step(st);
                ck(g::graph_launch(ex, stream));
                ck(g::stream_synchronize(stream));

                std::vector<uint16_t> xh_g(size_t(kR) * kDInner);
                if (use_high_level) {
                    ck(g::memcpy_sync(xh_g.data(), hl_xh_g, xh_g.size() * 2u, g::kDeviceToHost));
                } else {
                    xh_g = d_xh_g.read<uint16_t>(xh_g.size());
                }

                const p::Q4GdnRoSeqs seg_r = make_segs(st);
                std::vector<uint16_t> xh_r(size_t(kR) * kDInner);
                if (use_high_level) {
                    void* hl_xh_r = p::metal_batch_tree16_gdn_adjoint_ro_seqs(
                        d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), seg_r,
                        d_raw_r.as<float>(), d_qkv_r.as<float>(), d_a_r.as<float>(), d_b_r.as<float>(),
                        d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(), d_gat_r.as<float>(),
                        d_trees.as<p::PolyTreeSpec16>(), kSeqIds,
                        kDim, kVHeads, kKHeads, kR, kEps, stream, /*state_bf16=*/false,
                        /*p_tiles=*/0, nullptr);
                    ck(g::stream_synchronize(stream));
                    check(hl_xh_r != nullptr, "8.1 metal_batch_tree16_gdn_adjoint_ro_seqs eager ref ok");
                    ck(g::memcpy_sync(xh_r.data(), hl_xh_r, xh_r.size() * 2u, g::kDeviceToHost));
                } else {
                    const bool ref_ok = md::gdn_a10_fused_seqs_raw(
                        4, false, d_qg.as<float>(), d_ba.as<float>(), d_cw.as<float>(), seg_r,
                        d_raw_r.as<float>(), d_qkv_r.as<float>(), d_a_r.as<float>(), d_b_r.as<float>(),
                        d_dt.as<float>(), d_av.as<float>(), d_on.as<float>(),
                        d_gat_r.as<float>(), d_xh_r.as<void>(), d_hd.as<uint32_t>(), 32u,
                        d_trees.as<p::PolyTreeSpec16>(), /*tree_is_spec16=*/true, kSeqIds,
                        kDim, kVHeads, kKHeads, kR, kEps, stream, nullptr);
                    ck(g::stream_synchronize(stream));
                    check(ref_ok, "8.1 gdn_a10_fused_seqs_raw eager ref ok");
                    xh_r = d_xh_r.read<uint16_t>(xh_r.size());
                }

                check(std::memcmp(xh_g.data(), xh_r.data(), xh_g.size() * 2u) == 0,
                      "8.1 linear waterfill GDN out_xh bit-exact");
                const auto raw_g = d_raw_g.read<float>(size_t(kR) * kConvDim);
                const auto raw_r = d_raw_r.read<float>(size_t(kR) * kConvDim);
                const auto qkv_g = d_qkv_g.read<float>(size_t(kR) * kConvDim);
                const auto qkv_r = d_qkv_r.read<float>(size_t(kR) * kConvDim);
                const auto a_g = d_a_g.read<float>(size_t(kR) * kVHeads);
                const auto a_r = d_a_r.read<float>(size_t(kR) * kVHeads);
                const auto b_g = d_b_g.read<float>(size_t(kR) * kVHeads);
                const auto b_r = d_b_r.read<float>(size_t(kR) * kVHeads);
                check(std::memcmp(raw_g.data(), raw_r.data(), raw_g.size() * 4u) == 0,
                      "8.1 linear waterfill GDN ro_raw_qkv bit-exact");
                check(std::memcmp(qkv_g.data(), qkv_r.data(), qkv_g.size() * 4u) == 0,
                      "8.1 linear waterfill GDN ro_qkv bit-exact");
                check(std::memcmp(a_g.data(), a_r.data(), a_g.size() * 4u) == 0,
                      "8.1 linear waterfill GDN ro_alpha bit-exact");
                check(std::memcmp(b_g.data(), b_r.data(), b_g.size() * 4u) == 0,
                      "8.1 linear waterfill GDN ro_beta bit-exact");
            }
            ck(g::graph_exec_destroy(ex));
            ck(g::graph_destroy(gr));
        }

        // 8.2 QSA Score Mode 0 (pfx_blocks==0 -> q4_qsa_a10_score_sfx_seqs_16x64_f16idx_devk) + Mode 1 CoW
        if (md::qsa_a10_shared_pfx_ready()) {
            constexpr int kIdxDim = 128;
            constexpr int kIdxHeads = 4;
            constexpr int kIdxBlock = 4;
            constexpr int kMaxBlocks = 160;
            constexpr int kPfxBlocks = 80;
            constexpr int kScoreStride = 160;

            Buffer d_iq(rand_vec(size_t(kR) * kIdxHeads * kIdxDim, rng, -0.5f, 0.5f));
            auto make_f16_pool = [&](int n_blks) {
                const auto fv = rand_vec(size_t(n_blks) * kIdxDim, rng, -0.5f, 0.5f);
                std::vector<uint16_t> hv(fv.size());
                for (size_t i = 0; i < fv.size(); ++i) hv[i] = f32_to_fp16(fv[i]);
                auto b = std::make_unique<Buffer>(hv.size() * 2u);
                b->put(hv.data(), hv.size() * 2u);
                return b;
            };
            auto d_pfx_pool = make_f16_pool(kPfxBlocks);
            std::vector<std::unique_ptr<Buffer>> d_full_ind(kSeqs), d_sfx_cow(kSeqs);
            for (int si = 0; si < kSeqs; ++si) {
                d_full_ind[(size_t) si] = make_f16_pool(kMaxBlocks);
                d_sfx_cow[(size_t) si] = make_f16_pool(kMaxBlocks - kPfxBlocks);
            }
            Buffer d_at(size_t(kR) * 2u * sizeof(long long));
            Buffer d_sc_g(size_t(kR) * kScoreStride * 4u), d_sc_r(size_t(kR) * kScoreStride * 4u);
            auto upload_at = [&](const WaterfillStep& st) {
                std::vector<long long> at_h(size_t(kR) * 2u, 0);
                for (int si = 0, cur = 0; si < kSeqs; ++si) {
                    for (int u = 0; u < st.counts[si]; ++u) {
                        const int r = cur + u;
                        at_h[size_t(2 * r)] = kPos0[si] + st.trees[si].depth[u];
                        at_h[size_t(2 * r + 1)] = at_h[size_t(2 * r)];
                    }
                    cur += st.counts[si];
                }
                d_at.put(at_h.data(), at_h.size() * sizeof(long long));
            };

            // Mode 0 (pfx_blocks == 0, dev_k == true): bit-exact vs non-indirect eager call & parity vs q4_qsa_score_f16
            {
                p::QsaA10SharedPfxScoreDesc desc0{};
                desc0.pfx_idx_pool = nullptr;
                desc0.pfx_blocks = 0;
                desc0.n_segs = kSeqs;
                desc0.total_rows = kR;
                desc0.uniform_committed = 1;
                for (int si = 0; si < kSeqs; ++si) desc0.sfx_idx_pool[si] = d_full_ind[(size_t) si]->as<void>();

                upload_step(steps[0]);
                upload_at(steps[0]);
                g::Graph gr = nullptr;
                g::GraphExec ex = nullptr;
                ck(g::begin_capture(stream));
                const bool cap_ok = md::qsa_a10_score_shared_pfx_raw(
                    d_iq.as<float>(), desc0, d_sc_g.as<float>(), kScoreStride, kMaxBlocks,
                    kIdxHeads, kIdxDim, kIdxBlock, /*f16_idx=*/true, stream, /*dev_k=*/true,
                    d_segs.as<p::MetalStepTree16SegMeta>(), d_at.as<long long>());
                ck(g::end_capture(stream, &gr));
                check(cap_ok, "8.2 QSA score Mode 0 linear waterfill capture ok");
                ck(g::graph_instantiate(&ex, gr));

                float max_err = 0.0f;
                for (const WaterfillStep& st : steps) {
                    upload_step(st);
                    upload_at(st);
                    ck(g::graph_launch(ex, stream));
                    ck(g::stream_synchronize(stream));

                    for (int si = 0, cur = 0; si < kSeqs; ++si) {
                        p::q4_qsa_score_f16(
                            d_iq.as<float>() + size_t(cur) * kIdxHeads * kIdxDim,
                            d_full_ind[(size_t) si]->as<uint16_t>(),
                            d_sc_r.as<float>() + size_t(cur) * kScoreStride,
                            kScoreStride, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock,
                            kPos0[si], st.counts[si], stream,
                            d_at.as<long long>() + 2 * cur, nullptr, /*uniform_committed=*/true);
                        cur += st.counts[si];
                    }
                    ck(g::stream_synchronize(stream));

                    const auto scg = d_sc_g.read<float>(size_t(kR) * kScoreStride);
                    const auto scr = d_sc_r.read<float>(size_t(kR) * kScoreStride);
                    for (size_t i = 0; i < scg.size(); ++i) {
                        if (std::isinf(scr[i])) {
                            check(std::isinf(scg[i]) && scg[i] < 0.0f, "8.2 Mode 0 -INFINITY mask exact");
                        } else {
                            max_err = std::max(max_err, std::fabs(scg[i] - scr[i]));
                        }
                    }
                }
                check(max_err < 2e-2f, "8.2 Mode 0 linear waterfill matches q4_qsa_score_f16");
                ck(g::graph_exec_destroy(ex));
                ck(g::graph_destroy(gr));
            }

            // Mode 1 (CoW pfx_blocks == 80): bit-exact vs non-indirect eager shared_pfx_raw
            {
                p::QsaA10SharedPfxScoreDesc desc0{};
                desc0.pfx_idx_pool = d_pfx_pool->as<void>();
                desc0.pfx_blocks = kPfxBlocks;
                desc0.n_segs = kSeqs;
                desc0.total_rows = kR;
                desc0.uniform_committed = 1;
                for (int si = 0; si < kSeqs; ++si) desc0.sfx_idx_pool[si] = d_sfx_cow[(size_t) si]->as<void>();

                upload_step(steps[0]);
                upload_at(steps[0]);
                g::Graph gr = nullptr;
                g::GraphExec ex = nullptr;
                ck(g::begin_capture(stream));
                const bool cap_ok = md::qsa_a10_score_shared_pfx_raw(
                    d_iq.as<float>(), desc0, d_sc_g.as<float>(), kScoreStride, kMaxBlocks,
                    kIdxHeads, kIdxDim, kIdxBlock, /*f16_idx=*/true, stream, /*dev_k=*/true,
                    d_segs.as<p::MetalStepTree16SegMeta>(), d_at.as<long long>());
                ck(g::end_capture(stream, &gr));
                check(cap_ok, "8.2 QSA score Mode 1 linear waterfill capture ok");
                ck(g::graph_instantiate(&ex, gr));

                for (const WaterfillStep& st : steps) {
                    upload_step(st);
                    upload_at(st);
                    ck(g::graph_launch(ex, stream));
                    ck(g::stream_synchronize(stream));

                    p::QsaA10SharedPfxScoreDesc desc_r{};
                    desc_r.pfx_idx_pool = d_pfx_pool->as<void>();
                    desc_r.pfx_blocks = kPfxBlocks;
                    desc_r.n_segs = kSeqs;
                    desc_r.total_rows = kR;
                    desc_r.uniform_committed = 1;
                    for (int si = 0, cur = 0; si < kSeqs; ++si) {
                        desc_r.seg_first[si] = cur;
                        desc_r.seg_rows[si] = st.counts[si];
                        desc_r.seg_at[si] = d_at.as<long long>() + 2 * cur;
                        desc_r.seg_pos[si] = kPos0[si];
                        desc_r.sfx_idx_pool[si] = d_sfx_cow[(size_t) si]->as<void>();
                        cur += st.counts[si];
                    }
                    const bool ref_ok = md::qsa_a10_score_shared_pfx_raw(
                        d_iq.as<float>(), desc_r, d_sc_r.as<float>(), kScoreStride, kMaxBlocks,
                        kIdxHeads, kIdxDim, kIdxBlock, /*f16_idx=*/true, stream, /*dev_k=*/true, nullptr, nullptr);
                    ck(g::stream_synchronize(stream));
                    check(ref_ok, "8.2 QSA score Mode 1 eager ref ok");

                    const auto scg = d_sc_g.read<float>(size_t(kR) * kScoreStride);
                    const auto scr = d_sc_r.read<float>(size_t(kR) * kScoreStride);
                    check(std::memcmp(scg.data(), scr.data(), scg.size() * 4u) == 0,
                          "8.2 Mode 1 linear waterfill QSA score bit-exact");
                }
                ck(g::graph_exec_destroy(ex));
                ck(g::graph_destroy(gr));
            }
        }

        // 8.3 QSA NVFP4 MPP Attend (d_groups_override, shared n_groups_cap across linear + nonlinear + counts==1)
        if (p::metal_qsa_a10_nvfp4_mpp_enabled()) {
            constexpr int kDim = 256;
            constexpr int kNHead = 16;
            constexpr int kNKv = 4;
            constexpr int kSelCap = 256;
            constexpr int kPfxLen = 128;
            constexpr int kSfxCap = 320;
            constexpr float kScale = 1.0f / 16.0f;
            constexpr size_t kRowBytes = size_t(kNKv) * 144u;

            p::q4_qsa_a10_nvfp4_mpp_warm_stream(stream, 64, kNKv, 0);
            check(p::q4_qsa_a10_nvfp4_mpp_stream_ready(stream, kR, kNKv),
                  "8.3 NVFP4 MPP stream ready");
            struct ReleaseMppStream {
                g::Stream s;
                ~ReleaseMppStream() { p::q4_qsa_a10_nvfp4_mpp_release_stream(s); }
            } release_mpp{stream};

            auto make_nvfp4_buf = [&](int n_tok) {
                auto b = std::make_unique<Buffer>(size_t(n_tok) * kRowBytes);
                std::vector<uint8_t> raw(size_t(n_tok) * kRowBytes);
                std::uniform_int_distribution<int> byte_dist(0, 255);
                for (int t = 0; t < n_tok; ++t) {
                    for (int h = 0; h < kNKv; ++h) {
                        uint8_t* p_h = raw.data() + size_t(t) * kRowBytes + size_t(h) * 144u;
                        for (int i = 0; i < 128; ++i) p_h[i] = uint8_t(byte_dist(rng));
                        for (int s = 0; s < 16; ++s) p_h[128 + s] = uint8_t(0x30 + (byte_dist(rng) & 0x0F));
                    }
                }
                b->put(raw.data(), raw.size());
                return b;
            };
            auto d_pfx_k = make_nvfp4_buf(kPfxLen);
            auto d_pfx_v = make_nvfp4_buf(kPfxLen);
            std::vector<std::unique_ptr<Buffer>> d_ks(kSeqs), d_vs(kSeqs);
            for (int si = 0; si < kSeqs; ++si) {
                d_ks[(size_t) si] = make_nvfp4_buf(kSfxCap);
                d_vs[(size_t) si] = make_nvfp4_buf(kSfxCap);
            }
            Buffer d_q(rand_vec(size_t(kR) * kNHead * kDim, rng, -0.5f, 0.5f));
            Buffer d_qg(rand_vec(size_t(kR) * kNHead * 2 * kDim, rng, -0.5f, 0.5f));
            Buffer d_sel_ids(size_t(kR) * kSelCap * 4u);
            Buffer d_sel_cnt(size_t(kR) * 4u);
            Buffer d_part(size_t(kR) * kNHead * 32u * (kDim + 2) * 4u);
            Buffer d_xh_g(size_t(kR) * kNHead * kDim * 2u), d_xh_r(size_t(kR) * kNHead * kDim * 2u);
            Buffer d_groups(size_t(kNGroupsCap) * sizeof(md::QsaA10SeqsGroupDesc));

            auto map_dev = [](const void* ptr) -> const void* {
                if (!ptr) return nullptr;
                if (void* mp = g::metal_host_ptr(const_cast<void*>(ptr), 1)) return mp;
                return ptr;
            };

            for (bool use_cow : {false, true}) {
                auto prep_step = [&](const WaterfillStep& st, std::vector<md::QsaA10SeqsDevDesc>& h_descs) {
                    h_descs.resize(size_t(kR));
                    std::vector<int32_t> sids(size_t(kR) * kSelCap, -1);
                    std::vector<int32_t> scnt(size_t(kR), 0);
                    std::vector<md::QsaA10SeqsGroupDesc> grps(static_cast<size_t>(kNGroupsCap));
                    int ng = 0;
                    const int max_tok = use_cow ? (kPfxLen + kSfxCap - 4) : (kSfxCap - 4);
                    for (int si = 0, cur = 0; si < kSeqs; ++si) {
                        const void* ks = d_ks[(size_t) si]->as<void>();
                        const void* vs = d_vs[(size_t) si]->as<void>();
                        const void* pk = use_cow ? d_pfx_k->as<void>() : nullptr;
                        const void* pv = use_cow ? d_pfx_v->as<void>() : nullptr;
                        const int pl = use_cow ? kPfxLen : 0;
                        for (int u = 0; u < st.counts[si]; ++u) {
                            const int r = cur + u;
                            h_descs[size_t(r)] = {ks, vs, pk, pv, pl, 0};
                            const int n_sel = 64 + ((si * 13 + u * 7) & 63);
                            for (int j = 0; j < n_sel; ++j) {
                                sids[size_t(r * kSelCap + j)] = (j * 2 + (si & 1)) % max_tok;
                            }
                            std::sort(sids.begin() + r * kSelCap, sids.begin() + r * kSelCap + n_sel);
                            auto it_u = std::unique(sids.begin() + r * kSelCap, sids.begin() + r * kSelCap + n_sel);
                            scnt[size_t(r)] = int32_t(it_u - (sids.begin() + r * kSelCap));
                        }
                        for (int off = 0; off < st.counts[si]; off += 2) {
                            auto& gd = grps[size_t(ng++)];
                            gd.k_data = map_dev(ks);
                            gd.v_data = map_dev(vs);
                            gd.pfx_k_data = map_dev(pk);
                            gd.pfx_v_data = map_dev(pv);
                            gd.pfx_len = pl;
                            gd.row0 = cur + off;
                            gd.qt = std::min(2, st.counts[si] - off);
                            gd.pad = 0;
                        }
                        cur += st.counts[si];
                    }
                    check(ng <= kNGroupsCap, "8.3 live groups <= n_groups_cap");
                    for (int gi = ng; gi < kNGroupsCap; ++gi) {
                        grps[size_t(gi)] = {nullptr, nullptr, nullptr, nullptr, 0, -1, 0, 0};
                    }
                    d_groups.put(grps.data(), grps.size() * sizeof(md::QsaA10SeqsGroupDesc));
                    d_sel_ids.put(sids.data(), sids.size() * 4u);
                    d_sel_cnt.put(scnt.data(), scnt.size() * 4u);
                };

                std::vector<md::QsaA10SeqsDevDesc> h_descs0;
                prep_step(steps[0], h_descs0);
                g::Graph gr = nullptr;
                g::GraphExec ex = nullptr;
                ck(g::begin_capture(stream));
                const bool cap_ok = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                    d_q.as<float>(), h_descs0.data(), kR, use_cow,
                    d_sel_ids.as<int32_t>(), kSelCap, d_sel_cnt.as<int32_t>(),
                    d_qg.as<float>(), d_xh_g.as<void>(), nullptr, nullptr,
                    d_part.as<float>(), size_t(kR) * kNHead * 32u * (kDim + 2),
                    kDim, kNHead, kNKv, kScale, stream,
                    d_groups.as<md::QsaA10SeqsGroupDesc>(), kNGroupsCap);
                ck(g::end_capture(stream, &gr));
                check(cap_ok, "8.3 NVFP4 MPP d_groups_override capture ok");
                ck(g::graph_instantiate(&ex, gr));

                float max_err = 0.0f;
                for (const WaterfillStep& st : steps) {
                    std::vector<md::QsaA10SeqsDevDesc> h_descs;
                    prep_step(st, h_descs);
                    ck(g::graph_launch(ex, stream));
                    ck(g::stream_synchronize(stream));

                    const bool ref_ok = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                        d_q.as<float>(), h_descs.data(), kR, use_cow,
                        d_sel_ids.as<int32_t>(), kSelCap, d_sel_cnt.as<int32_t>(),
                        d_qg.as<float>(), d_xh_r.as<void>(), nullptr, nullptr,
                        d_part.as<float>(), size_t(kR) * kNHead * 32u * (kDim + 2),
                        kDim, kNHead, kNKv, kScale, stream, nullptr, 0);
                    ck(g::stream_synchronize(stream));
                    check(ref_ok, "8.3 NVFP4 MPP eager ref ok");

                    const auto xhg = d_xh_g.read<uint16_t>(size_t(kR) * kNHead * kDim);
                    const auto xhr = d_xh_r.read<uint16_t>(size_t(kR) * kNHead * kDim);
                    for (size_t i = 0; i < xhg.size(); ++i) {
                        max_err = std::max(max_err, std::fabs(fp16_to_f32(xhg[i]) - fp16_to_f32(xhr[i])));
                    }
                }
                check(max_err < 2e-3f, "8.3 NVFP4 MPP linear waterfill matches non-indirect ref");
                ck(g::graph_exec_destroy(ex));
                ck(g::graph_destroy(gr));
            }
        }
        std::printf("[PASS] 8 Linear waterfill %s (R=%d, n_groups_cap=%d, %zu partitions, mtl4=%d)\n",
                    case_label, kR, kNGroupsCap, steps.size(), int(g::metal::mtl4_active()));
    };

    // Case A: R=16, n=4 (n_groups_cap=10 shared across all-linear + counts==1 + nonlinear!)
    const std::vector<WaterfillStep> r16_steps = {
        {"lin(4,4,4,4)", {4, 4, 4, 4}, {
            make_linear_t16(4), make_linear_t16(4), make_linear_t16(4), make_linear_t16(4)}},
        {"lin(5,4,4,3)", {5, 4, 4, 3}, {
            make_linear_t16(5), make_linear_t16(4), make_linear_t16(4), make_linear_t16(3)}},
        {"lin(7,4,4,1)", {7, 4, 4, 1}, {
            make_linear_t16(7), make_linear_t16(4), make_linear_t16(4), make_linear_t16(1)}},
        {"lin(5,5,5,1)", {5, 5, 5, 1}, {
            make_linear_t16(5), make_linear_t16(5), make_linear_t16(5), make_linear_t16(1)}},
        {"nl(5,4,4,3)", {5, 4, 4, 3}, {
            make_tree16({-1, 0, 0, 1, 1}), make_tree16({-1, 0, 1, 0}),
            make_linear_t16(4), make_tree16({-1, 0, 0})}},
    };
    run_case("R16_mixed_lin_nl", 16, r16_steps);

    // Case B: R=13, n=4 (n_groups_cap=8, explicit counts[3]==1 e.g. (5,4,3,1))
    const std::vector<WaterfillStep> r13_steps = {
        {"lin(5,4,3,1)", {5, 4, 3, 1}, {
            make_linear_t16(5), make_linear_t16(4), make_linear_t16(3), make_linear_t16(1)}},
        {"lin(4,4,4,1)", {4, 4, 4, 1}, {
            make_linear_t16(4), make_linear_t16(4), make_linear_t16(4), make_linear_t16(1)}},
        {"lin(6,3,3,1)", {6, 3, 3, 1}, {
            make_linear_t16(6), make_linear_t16(3), make_linear_t16(3), make_linear_t16(1)}},
    };
    run_case("R13_lin_c1", 13, r13_steps);
}

}  // namespace

int main() {
    g::Stream stream = nullptr;
    ck(g::stream_create(&stream));
    g::metal::set_optimize(true);
    try {
        test_gdn_tree16_parity(stream);
        test_ple_tree16_parity(stream);
        test_qsa_tree16_parity(stream);
        test_gdn_tree16_adjoint_parity(stream);
        test_gdn_seqs_adjoint_r48_r64_parity(stream);
        test_metal_tree16_indirect_step_graph_replay(stream);
        test_metal_tree16_indirect_step_policy();
        test_metal_tree16_indirect_linear_waterfill_parity(stream);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        ++g_fail;
    }
    g::metal::set_optimize(false);
    g::stream_destroy(stream);
    if (g_fail != 0) {
        std::fprintf(stderr, "poly_batch_tree16_metal_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("poly_batch_tree16_metal_test: ALL PASSED\n");
    return 0;
}
