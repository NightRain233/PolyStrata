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
#include "poly_tree.hpp"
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
