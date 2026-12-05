// metal/poly_tests/qwen4_parity.cpp - CPU reference parity tests for all Metal Qwen4 kernels + gdn_step_sigmoid.
#include "test_utils.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace p = strata::poly;
namespace k = strata::kernels;

namespace {

inline float sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }

int compare_q8_bytes(const Buffer& got_q, const Buffer& ref_q, size_t nbytes, const char* label) {
    auto gv = got_q.read<uint8_t>(nbytes);
    auto rv = ref_q.read<uint8_t>(nbytes);
    int bad = 0;
    for (size_t i = 0; i < nbytes; ++i) {
        if (gv[i] != rv[i]) {
            // Allow 1-LSB rounding difference in int8 code (bytes 4..35 of each 36-byte block) or half sum (bytes 2..3)
            const size_t off = i % 36;
            if (off >= 4 && std::abs(int(int8_t(gv[i])) - int(int8_t(rv[i]))) <= 1) continue;
            ++bad;
        }
    }
    std::printf("%s: %d byte mismatches out of %zu\n", label, bad, nbytes);
    return bad;
}

int test_gr(g::Stream s) {
    int bad = 0;
    const int n_embd = 256, hc = 4, hc_lr = 128, rows = 3;
    const float eps = 1e-6f;
    auto r = values(rows * hc * n_embd, 0.9f);
    auto bo = values(rows * n_embd, 0.5f);
    auto inj = values(rows * hc, 0.7f);
    auto wn = values(hc * n_embd, 0.2f);
    for (auto& v : wn) v += 1.0f;

    // 1) q4_gr_norm_quant
    {
        Buffer dr(r), dwn(wn), dxn(r.size() * 4);
        const size_t qb = k::native_q8_1_bytes(n_embd, rows * hc);
        Buffer dxq(qb), dxq_ref(qb);
        p::q4_gr_norm_quant(dr.as(), dwn.as(), dxn.as(), dxq.ptr, n_embd, hc, rows, eps, s);
        k::native_quantize_q8_1(dxn.as(), dxq_ref.ptr, n_embd * hc, rows, s);
        ck(g::stream_synchronize(s));

        std::vector<float> ref_xn(r.size());
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < hc; ++c) {
                double ss = 0;
                const size_t off = size_t(t * hc + c) * n_embd;
                for (int i = 0; i < n_embd; ++i) ss += double(r[off + i]) * r[off + i];
                const float inv = 1.0f / std::sqrt(float(ss / n_embd) + eps);
                for (int i = 0; i < n_embd; ++i) ref_xn[off + i] = r[off + i] * inv * wn[size_t(c) * n_embd + i];
            }
        }
        bad += compare(dxn.read(ref_xn.size()), ref_xn, "q4_gr_norm_quant xn");
        bad += compare_q8_bytes(dxq, dxq_ref, qb, "q4_gr_norm_quant xq");
    }

    // 2) q4_gr_write + q4_gr_write_norm_quant
    {
        Buffer dr1(r), dr2(r), dbo(bo), dinj(inj), dwn(wn), dxn(r.size() * 4);
        const size_t qb = k::native_q8_1_bytes(n_embd, rows * hc);
        Buffer dxq(qb), dxq_ref(qb);
        p::q4_gr_write(dr1.as(), dbo.as(), dinj.as(), n_embd, hc, rows, s);
        p::q4_gr_write_norm_quant(dr2.as(), dbo.as(), dinj.as(), dwn.as(), dxn.as(), dxq.ptr, n_embd, hc, rows, eps, s);
        k::native_quantize_q8_1(dxn.as(), dxq_ref.ptr, n_embd * hc, rows, s);
        ck(g::stream_synchronize(s));

        std::vector<float> ref_r = r, ref_xn(r.size());
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < hc; ++c) {
                const float gw = 2.0f * sig(inj[t * hc + c] / float(hc));
                const size_t off = size_t(t * hc + c) * n_embd;
                double ss = 0;
                for (int i = 0; i < n_embd; ++i) {
                    ref_r[off + i] += bo[size_t(t) * n_embd + i] * gw;
                    ss += double(ref_r[off + i]) * ref_r[off + i];
                }
                const float inv = 1.0f / std::sqrt(float(ss / n_embd) + eps);
                for (int i = 0; i < n_embd; ++i) ref_xn[off + i] = ref_r[off + i] * inv * wn[size_t(c) * n_embd + i];
            }
        }
        bad += compare(dr1.read(ref_r.size()), ref_r, "q4_gr_write r");
        bad += compare(dr2.read(ref_r.size()), ref_r, "q4_gr_write_norm_quant r");
        bad += compare(dxn.read(ref_xn.size()), ref_xn, "q4_gr_write_norm_quant xn");
        bad += compare_q8_bytes(dxq, dxq_ref, qb, "q4_gr_write_norm_quant xq");
    }

    // 3) q4_gr_split_silu_quant + q4_gr_silu_quant
    {
        auto lo_inj = values(rows * (hc_lr + hc), 1.3f);
        Buffer dli(lo_inj), dlo(rows * hc_lr * 4), dinj_out(rows * hc * 4);
        const size_t qb = k::native_q8_1_bytes(hc_lr, rows);
        Buffer dq(qb), dq_ref(qb);
        p::q4_gr_split_silu_quant(dli.as(), dlo.as(), dq.ptr, dinj_out.as(), hc_lr, hc, rows, s);
        k::native_quantize_q8_1(dlo.as(), dq_ref.ptr, hc_lr, rows, s);
        ck(g::stream_synchronize(s));

        std::vector<float> ref_lo(rows * hc_lr), ref_inj(rows * hc);
        for (int t = 0; t < rows; ++t) {
            for (int k0 = 0; k0 < hc_lr; ++k0) {
                const float v = lo_inj[t * (hc_lr + hc) + k0] / float(hc);
                ref_lo[t * hc_lr + k0] = v * sig(v);
            }
            for (int c = 0; c < hc; ++c) ref_inj[t * hc + c] = lo_inj[t * (hc_lr + hc) + hc_lr + c];
        }
        bad += compare(dlo.read(ref_lo.size()), ref_lo, "q4_gr_split_silu_quant lo");
        bad += compare(dinj_out.read(ref_inj.size()), ref_inj, "q4_gr_split_silu_quant inj");
        bad += compare_q8_bytes(dq, dq_ref, qb, "q4_gr_split_silu_quant xq");

        // In-place q4_gr_silu_quant
        auto lo_in = values(rows * hc_lr, 1.1f);
        Buffer dlo2(lo_in), dq2(qb), dq2_ref(qb);
        p::q4_gr_silu_quant(dlo2.as(), dq2.ptr, hc_lr, hc, rows, s);
        k::native_quantize_q8_1(dlo2.as(), dq2_ref.ptr, hc_lr, rows, s);
        ck(g::stream_synchronize(s));
        std::vector<float> ref_lo2(rows * hc_lr);
        for (size_t i = 0; i < lo_in.size(); ++i) {
            const float v = lo_in[i] / float(hc);
            ref_lo2[i] = v * sig(v);
        }
        bad += compare(dlo2.read(ref_lo2.size()), ref_lo2, "q4_gr_silu_quant lo");
        bad += compare_q8_bytes(dq2, dq2_ref, qb, "q4_gr_silu_quant xq");
    }

    // 4) q4_gr_gate_mean_quant (hc=4 and hc=3; rows=1, 4, 64; n_embd=256, 2048; quant=true/false + scalar fallback)
    for (int hcv : {4, 3}) {
        for (int rcnt : {1, 4, 64}) {
            const int ne = (rcnt == 64 && hcv == 4) ? 2048 : n_embd;
            auto xn = values(size_t(rcnt) * hcv * ne, 0.8f);
            auto gate = values(size_t(rcnt) * hcv * ne, 1.2f);
            const size_t qb = k::native_q8_1_bytes(ne, rcnt);
            Buffer dxn(xn), dgate(gate), dmix(size_t(rcnt) * ne * 4), dmix_noq(size_t(rcnt) * ne * 4);
            Buffer dq(qb), dq_ref(qb);
            p::q4_gr_gate_mean_quant(dxn.as(), dgate.as(), dmix.as(), dq.ptr, ne, hcv, rcnt, s);
            p::q4_gr_gate_mean_quant(dxn.as(), dgate.as(), dmix_noq.as(), nullptr, ne, hcv, rcnt, s);
            k::native_quantize_q8_1(dmix.as(), dq_ref.ptr, ne, rcnt, s);
            ck(g::stream_synchronize(s));
            std::vector<float> ref_mix(size_t(rcnt) * ne, 0.0f);
            for (int t = 0; t < rcnt; ++t) {
                for (int d = 0; d < ne; ++d) {
                    float acc = 0;
                    for (int c = 0; c < hcv; ++c) {
                        const size_t idx = (size_t(t) * hcv + c) * ne + d;
                        acc += xn[idx] * sig(gate[idx]);
                    }
                    ref_mix[size_t(t) * ne + d] = acc / float(hcv);
                }
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "q4_gr_gate_mean hc=%d r=%d ne=%d", hcv, rcnt, ne);
            bad += compare(dmix.read(ref_mix.size()), ref_mix, lbl);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_gate_mean noq hc=%d r=%d ne=%d", hcv, rcnt, ne);
            bad += compare(dmix_noq.read(ref_mix.size()), ref_mix, lbl);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_gate_mean xq hc=%d r=%d ne=%d", hcv, rcnt, ne);
            bad += compare_q8_bytes(dq, dq_ref, qb, lbl);
        }
    }
    // Non-multiple-of-4 scalar fallback for q4_gr_gate_mean_quant (quant=false)
    {
        const int ne = 66, hcv = 4, rcnt = 4;
        auto xn = values(size_t(rcnt) * hcv * ne, 0.8f);
        auto gate = values(size_t(rcnt) * hcv * ne, 1.2f);
        Buffer dxn(xn), dgate(gate), dmix(size_t(rcnt) * ne * 4);
        p::q4_gr_gate_mean_quant(dxn.as(), dgate.as(), dmix.as(), nullptr, ne, hcv, rcnt, s);
        ck(g::stream_synchronize(s));
        std::vector<float> ref_mix(size_t(rcnt) * ne, 0.0f);
        for (int t = 0; t < rcnt; ++t) {
            for (int d = 0; d < ne; ++d) {
                float acc = 0;
                for (int c = 0; c < hcv; ++c) {
                    const size_t idx = (size_t(t) * hcv + c) * ne + d;
                    acc += xn[idx] * sig(gate[idx]);
                }
                ref_mix[size_t(t) * ne + d] = acc / float(hcv);
            }
        }
        bad += compare(dmix.read(ref_mix.size()), ref_mix, "q4_gr_gate_mean scalar fallback ne=66");
    }
    // Prefill microbenchmark for vectorized q4_gr_gate_mean_quant (512 x 2048 x hc=4 + Q8_1)
    {
        const int ne = 2048, hcv = 4, rcnt = 512;
        auto xn = values(size_t(rcnt) * hcv * ne, 0.8f);
        auto gate = values(size_t(rcnt) * hcv * ne, 1.2f);
        const size_t qb = k::native_q8_1_bytes(ne, rcnt);
        Buffer dxn(xn), dgate(gate), dmix(size_t(rcnt) * ne * 4), dq(qb);
        for (int it = 0; it < 3; ++it)
            p::q4_gr_gate_mean_quant(dxn.as(), dgate.as(), dmix.as(), dq.ptr, ne, hcv, rcnt, s);
        ck(g::stream_synchronize(s));
        const int iters = 20;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it)
            p::q4_gr_gate_mean_quant(dxn.as(), dgate.as(), dmix.as(), dq.ptr, ne, hcv, rcnt, s);
        ck(g::stream_synchronize(s));
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        const double bytes = double(size_t(rcnt) * (2 * hcv + 1) * ne * 4 + qb);
        std::printf("  bench q4_gr_gate_mean_vec4 r=512 ne=2048 hc=4 q8: %.3f ms/call (%.1f GB/s)\n",
                    ms, bytes / (ms * 1e6));
    }

    // 5) q4_shexp_gate_mul (rows=1, 4, 8)
    for (int sr : {1, 4, 8}) {
        auto wg = values(n_embd, 0.7f);
        auto x = values(sr * n_embd, 0.6f);
        auto fo = values(sr * n_embd, 0.9f);
        Buffer dwg(wg), dx(x), dfo(fo);
        p::q4_shexp_gate_mul(dwg.as(), dx.as(), dfo.as(), n_embd, sr, s);
        ck(g::stream_synchronize(s));
        std::vector<float> ref(sr * n_embd);
        for (int t = 0; t < sr; ++t) {
            double dot = 0.0;
            for (int d = 0; d < n_embd; ++d) dot += double(wg[d]) * double(x[size_t(t) * n_embd + d]);
            const float gval = sig(float(dot));
            for (int d = 0; d < n_embd; ++d) ref[size_t(t) * n_embd + d] = fo[size_t(t) * n_embd + d] * gval;
        }
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "q4_shexp_gate_mul rows=%d", sr);
        bad += compare(dfo.read(ref.size()), ref, lbl, 1e-5f);
    }

    // 6) q4_gr_up_gate_mean_quant (Q6_K, Q8_0, Q4_K; rows=1, 4, 8; quant=true/false)
    for (int wt : {int(GGML_TYPE_Q6_K), int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q4_K)}) {
        const auto gt = ggml_type(wt);
        ggml_quantize_init(gt);
        const int ne = 256, hcv = 4, lr = 256;
        auto wf = values(hcv * ne * lr, 0.6f);
        std::vector<float> imp(lr, 1.0f);
        const size_t wb = k::native_mmvq_weight_bytes(wt, lr, hcv * ne);
        std::vector<uint8_t> packed(wb);
        ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, hcv * ne, lr, imp.data());
        Buffer dw(wb);
        dw.put(packed.data(), wb);

        for (int rcnt : {1, 4, 8}) {
            auto lo = values(rcnt * lr, 0.8f);
            auto xn = values(rcnt * hcv * ne, 0.7f);
            const size_t lo_qb = k::native_q8_1_bytes(lr, rcnt);
            const size_t out_qb = k::native_q8_1_bytes(ne, rcnt);
            Buffer dlo(lo), dloq(lo_qb), dxn(xn);
            Buffer dgate(rcnt * hcv * ne * 4), dout_ref(rcnt * ne * 4), dq_ref(out_qb);
            Buffer dout_got(rcnt * ne * 4), dq_got(out_qb);

            k::native_quantize_q8_1(dlo.as(), dloq.ptr, lr, rcnt, s);
            k::native_mmvq(wt, dw.ptr, dloq.ptr, dgate.as(), lr, hcv * ne, rcnt, s);
            p::q4_gr_gate_mean_quant(dxn.as(), dgate.as(), dout_ref.as(), dq_ref.ptr, ne, hcv, rcnt, s);
            const bool ok = p::q4_gr_up_gate_mean_quant(dw.ptr, wt, dloq.ptr, dxn.as(), dout_got.as(), dq_got.ptr,
                                                        ne, hcv, lr, rcnt, s);
            ck(g::stream_synchronize(s));
            if (!ok) {
                std::printf("q4_gr_up_gate_mean_quant returned false for type=%s rows=%d\n", ggml_type_name(gt), rcnt);
                ++bad;
                continue;
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up_gate_mean %s r=%d out", ggml_type_name(gt), rcnt);
            bad += compare(dout_got.read(rcnt * ne), dout_ref.read(rcnt * ne), lbl, 1e-4f);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up_gate_mean %s r=%d xq", ggml_type_name(gt), rcnt);
            bad += compare_q8_bytes(dq_got, dq_ref, out_qb, lbl);
        }
    }

    // 7) swiglu_rows_quantize_q8_1 parity against swiglu_clamp_rows(INFINITY) + native_quantize_q8_1
    {
        const int nf = 512, sr = 16;
        auto gu = values(sr * 2 * nf, 1.5f);
        const size_t qb = k::native_q8_1_bytes(nf, sr);
        Buffer dgu(gu), dh(sr * nf * 4), dq_ref(qb), dq_got(qb);
        p::swiglu_clamp_rows(dgu.as(), dh.as(), nf, sr, INFINITY, s);
        k::native_quantize_q8_1(dh.as(), dq_ref.ptr, nf * sr, 1, s);
        p::swiglu_rows_quantize_q8_1(dgu.as(), dq_got.ptr, nf, sr, s);
        ck(g::stream_synchronize(s));
        bad += compare_q8_bytes(dq_got, dq_ref, qb, "swiglu_rows_quantize_q8_1");
    }

    // 8) q4_gr_down_silu_quant (Q8_0, Q4_K, Q6_K; has_inject=true/false; rows=1,2,4,8; quant=true/false)
    {
        Buffer dcnt(16 * sizeof(uint32_t));
        ck(g::memset_async(dcnt.ptr, 0, 16 * sizeof(uint32_t), s));
        for (int wt : {int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q6_K)}) {
            const auto gt = ggml_type(wt);
            ggml_quantize_init(gt);
            const int hc_dim = 1024, lr = 128, hcv = 4;
            std::vector<float> imp(hc_dim, 1.0f);
            for (bool has_inj : {true, false}) {
                const int n_out = has_inj ? (lr + hcv) : lr;
                auto wf = values(n_out * hc_dim, 0.5f);
                const size_t wb = k::native_mmvq_weight_bytes(wt, hc_dim, n_out);
                std::vector<uint8_t> packed(wb);
                ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, n_out, hc_dim, imp.data());
                std::vector<float> dwf(wf.size());
                ggml_get_type_traits(gt)->to_float(packed.data(), dwf.data(), dwf.size());
                Buffer dw(wb);
                dw.put(packed.data(), wb);

                for (int rcnt : {1, 2, 4, 8}) {
                    auto xn = values(rcnt * hc_dim, 0.6f);
                    const size_t xn_qb = k::native_q8_1_bytes(hc_dim, rcnt);
                    const size_t lo_qb = k::native_q8_1_bytes(lr, rcnt);
                    Buffer dxn(xn), dxnq(xn_qb);
                    k::native_quantize_q8_1(dxn.as(), dxnq.ptr, hc_dim, rcnt, s);
                    ck(g::stream_synchronize(s));

                    // Reconstruct exact dequantized Q8_1 input for CPU reference
                    auto xqb = dxnq.read<uint8_t>(xn_qb);
                    std::vector<float> xq_f(xn.size());
                    for (size_t i = 0; i < xn.size(); ++i) {
                        uint16_t dh;
                        std::memcpy(&dh, xqb.data() + (i / 32) * 36, 2);
                        xq_f[i] = ggml_fp16_to_fp32(dh) * float(reinterpret_cast<const int8_t*>(xqb.data())[(i / 32) * 36 + 4 + (i % 32)]);
                    }
                    std::vector<float> ref_lo(rcnt * lr), ref_inj(rcnt * hcv, 0.0f);
                    for (int t = 0; t < rcnt; ++t) {
                        for (int o = 0; o < n_out; ++o) {
                            double acc = 0.0;
                            for (int i = 0; i < hc_dim; ++i)
                                acc += double(dwf[size_t(o) * hc_dim + i]) * double(xq_f[size_t(t) * hc_dim + i]);
                            if (o < lr) {
                                const float v = float(acc) / float(hcv);
                                ref_lo[size_t(t) * lr + o] = v * sig(v);
                            } else {
                                ref_inj[size_t(t) * hcv + (o - lr)] = float(acc);
                            }
                        }
                    }

                    // Verify aliasing & null-counter guards return false
                    if (has_inj && rcnt == 1) {
                        Buffer dlo_tmp(rcnt * lr * 4), dinj_tmp(rcnt * hcv * 4), dq_tmp(lo_qb);
                        if (p::q4_gr_down_silu_quant(wt, dw.ptr, dxnq.ptr, nullptr, dlo_tmp.as(), dxnq.ptr,
                                                     dinj_tmp.as(), dcnt.as<unsigned>(), hc_dim, lr, hcv, true, 1, s)) {
                            std::printf("FAIL: q4_gr_down_silu_quant allowed lo_xq == xn_xq\n");
                            ++bad;
                        }
                        if (p::q4_gr_down_silu_quant(wt, dw.ptr, dxnq.ptr, nullptr, dlo_tmp.as(), dq_tmp.ptr,
                                                     dinj_tmp.as(), nullptr, hc_dim, lr, hcv, true, 1, s)) {
                            std::printf("FAIL: q4_gr_down_silu_quant allowed lo_xq != nullptr with null q8_cnt\n");
                            ++bad;
                        }
                    }

                    for (bool do_q : {true, false}) {
                        Buffer dlo_got(rcnt * lr * 4), dinj_got(rcnt * hcv * 4), dq_got(lo_qb), dq_ref(lo_qb);
                        ck(g::memset_async(dinj_got.ptr, 0, rcnt * hcv * 4, s));
                        const bool ok = p::q4_gr_down_silu_quant(
                            wt, dw.ptr, dxnq.ptr, nullptr, dlo_got.as(), do_q ? dq_got.ptr : nullptr,
                            has_inj ? dinj_got.as() : nullptr, do_q ? dcnt.as<unsigned>() : nullptr,
                            hc_dim, lr, hcv, has_inj, rcnt, s);
                        if (do_q) k::native_quantize_q8_1(dlo_got.as(), dq_ref.ptr, lr, rcnt, s);
                        ck(g::stream_synchronize(s));
                        if (!ok) {
                            std::printf("FAIL: q4_gr_down_silu_quant returned false (type=%s inj=%d r=%d q=%d)\n",
                                        ggml_type_name(gt), int(has_inj), rcnt, int(do_q));
                            ++bad;
                            continue;
                        }
                        char lbl[128];
                        std::snprintf(lbl, sizeof(lbl), "q4_gr_down %s inj=%d r=%d q=%d lo",
                                      ggml_type_name(gt), int(has_inj), rcnt, int(do_q));
                        bad += compare(dlo_got.read(ref_lo.size()), ref_lo, lbl, 1e-3f);
                        if (has_inj) {
                            std::snprintf(lbl, sizeof(lbl), "q4_gr_down %s inj=1 r=%d q=%d inj",
                                          ggml_type_name(gt), rcnt, int(do_q));
                            bad += compare(dinj_got.read(ref_inj.size()), ref_inj, lbl, 1e-3f);
                        }
                        if (do_q) {
                            std::snprintf(lbl, sizeof(lbl), "q4_gr_down %s inj=%d r=%d xq",
                                          ggml_type_name(gt), int(has_inj), rcnt);
                            bad += compare_q8_bytes(dq_got, dq_ref, lo_qb, lbl);
                        }
                    }
                }
            }
        }

        // 8b) 50-iteration back-to-back wait-free coherence & self-reset stress test (260 TGs, alternating inputs)
        const int s_hc_dim = 2048, s_lr = 256, s_hc = 4, s_nout = s_lr + s_hc, s_iters = 50;
        std::vector<float> s_imp(s_hc_dim, 1.0f);
        for (int wt : {int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q6_K)}) {
            const auto gt = ggml_type(wt);
            ggml_quantize_init(gt);
            auto wf = values(s_nout * s_hc_dim, 0.5f);
            const size_t wb = k::native_mmvq_weight_bytes(wt, s_hc_dim, s_nout);
            std::vector<uint8_t> packed(wb);
            ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, s_nout, s_hc_dim, s_imp.data());
            Buffer dw(wb);
            dw.put(packed.data(), wb);

            for (int rcnt : {1, 4, 8}) {
                auto xn_a = values(rcnt * s_hc_dim, 0.6f);
                auto xn_b = values(rcnt * s_hc_dim, 0.9f);
                for (size_t i = 0; i < xn_b.size(); ++i) xn_b[i] = -xn_b[i] * 0.7f + 0.15f;
                const size_t xn_qb = k::native_q8_1_bytes(s_hc_dim, rcnt);
                const size_t lo_qb = k::native_q8_1_bytes(s_lr, rcnt);
                Buffer dxna(xn_a), dxnb(xn_b), dxnqa(xn_qb), dxnqb(xn_qb);
                k::native_quantize_q8_1(dxna.as(), dxnqa.ptr, s_hc_dim, rcnt, s);
                k::native_quantize_q8_1(dxnb.as(), dxnqb.ptr, s_hc_dim, rcnt, s);

                // Compute exact reference Q8_1 for input A and input B via unfused native_mmvq + q4_gr_split_silu_quant
                Buffer dli_a(rcnt * s_nout * 4), dli_b(rcnt * s_nout * 4);
                Buffer dlo_ra(rcnt * s_lr * 4), dlo_rb(rcnt * s_lr * 4);
                Buffer dinj_ra(rcnt * s_hc * 4), dinj_rb(rcnt * s_hc * 4);
                Buffer dq_ra(lo_qb), dq_rb(lo_qb);
                k::native_mmvq(wt, dw.ptr, dxnqa.ptr, dli_a.as(), s_hc_dim, s_nout, rcnt, s);
                p::q4_gr_split_silu_quant(dli_a.as(), dlo_ra.as(), dq_ra.ptr, dinj_ra.as(), s_lr, s_hc, rcnt, s);
                k::native_mmvq(wt, dw.ptr, dxnqb.ptr, dli_b.as(), s_hc_dim, s_nout, rcnt, s);
                p::q4_gr_split_silu_quant(dli_b.as(), dlo_rb.as(), dq_rb.ptr, dinj_rb.as(), s_lr, s_hc, rcnt, s);

                // Launch 50 back-to-back fused dispatches with NO sync and NO counter re-zeroing in between!
                Buffer dlo_work(rcnt * s_lr * 4), dinj_work(rcnt * s_hc * 4);
                Buffer dq_all(size_t(s_iters) * lo_qb);
                ck(g::memset_async(dq_all.ptr, 0x5A, size_t(s_iters) * lo_qb, s));
                for (int it = 0; it < s_iters; ++it) {
                    const void* xq_in = (it & 1) ? dxnqb.ptr : dxnqa.ptr;
                    uint8_t* dst_q = static_cast<uint8_t*>(dq_all.ptr) + size_t(it) * lo_qb;
                    const bool ok = p::q4_gr_down_silu_quant(
                        wt, dw.ptr, xq_in, nullptr, dlo_work.as(), dst_q, dinj_work.as(),
                        dcnt.as<unsigned>(), s_hc_dim, s_lr, s_hc, true, rcnt, s);
                    if (!ok) ++bad;
                }
                ck(g::stream_synchronize(s));

                auto got_all = dq_all.read<uint8_t>(size_t(s_iters) * lo_qb);
                auto ref_a = dq_ra.read<uint8_t>(lo_qb);
                auto ref_b = dq_rb.read<uint8_t>(lo_qb);
                int stress_bad = 0;
                const size_t nblk = lo_qb / 36;
                for (int it = 0; it < s_iters; ++it) {
                    const uint8_t* gp = got_all.data() + size_t(it) * lo_qb;
                    const uint8_t* rp = (it & 1) ? ref_b.data() : ref_a.data();
                    for (size_t b = 0; b < nblk; ++b) {
                        uint16_t gd_h, gs_h, rd_h, rs_h;
                        std::memcpy(&gd_h, gp + b * 36, 2); std::memcpy(&gs_h, gp + b * 36 + 2, 2);
                        std::memcpy(&rd_h, rp + b * 36, 2); std::memcpy(&rs_h, rp + b * 36 + 2, 2);
                        const float gd = ggml_fp16_to_fp32(gd_h), gs = ggml_fp16_to_fp32(gs_h);
                        const float rd = ggml_fp16_to_fp32(rd_h), rs = ggml_fp16_to_fp32(rs_h);
                        if (std::abs(gd - rd) > 1e-4f + 2e-3f * std::abs(rd)) ++stress_bad;
                        if (std::abs(gs - rs) > 1e-3f + 2e-3f * std::abs(rs)) ++stress_bad;
                        for (int j = 0; j < 32; ++j) {
                            if (std::abs(int(int8_t(gp[b * 36 + 4 + j])) - int(int8_t(rp[b * 36 + 4 + j]))) > 1)
                                ++stress_bad;
                        }
                    }
                }
                auto cnt_vals = dcnt.read<uint32_t>(16);
                for (uint32_t v : cnt_vals) if (v != 0u) ++stress_bad;
                std::printf("q4_gr_down stress 50x %s r=%d: %d mismatches\n", ggml_type_name(gt), rcnt, stress_bad);
                bad += stress_bad;
            }
        }
    }

    // 9) q4_mul_sigmoid_q8_1 (rows = 1, 4, 8) against exact CPU reference and unfused mul_sigmoid + native_quantize_q8_1
    for (int rcnt : {1, 4, 8}) {
        const int head_dim = 256, n_head = 16;
        const int d_inner = n_head * head_dim;
        auto att = values(rcnt * d_inner, 0.8f);
        auto qg = values(rcnt * 2 * d_inner, 1.4f);
        const size_t qb = k::native_q8_1_bytes(d_inner, rcnt);
        Buffer datt_f(att), datt_u(att), dqg(qg), dq_fus(qb), dq_unf(qb), dq_cpu(qb);

        p::q4_mul_sigmoid_q8_1(datt_f.as(), dqg.as(), dq_fus.ptr, head_dim, n_head, rcnt, s);
        p::mul_sigmoid(datt_u.as(), dqg.as() + head_dim, head_dim, rcnt * n_head, 2 * head_dim, false, s);
        k::native_quantize_q8_1(datt_u.as(), dq_unf.ptr, d_inner, rcnt, s);

        std::vector<float> ref_y(rcnt * d_inner);
        for (int t = 0; t < rcnt; ++t) {
            for (int h = 0; h < n_head; ++h) {
                for (int d = 0; d < head_dim; ++d) {
                    const size_t ai = (size_t(t) * n_head + h) * head_dim + d;
                    const size_t gi = (size_t(t) * n_head + h) * (2 * head_dim) + head_dim + d;
                    ref_y[ai] = att[ai] * sig(qg[gi]);
                }
            }
        }
        Buffer dref_y(ref_y);
        k::native_quantize_q8_1(dref_y.as(), dq_cpu.ptr, d_inner, rcnt, s);
        ck(g::stream_synchronize(s));

        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "q4_mul_sigmoid_q8_1 r=%d vs unfused", rcnt);
        bad += compare_q8_bytes(dq_fus, dq_unf, qb, lbl);
        // Also verify against CPU FP32 reference (dequantized Q8_1 values + block scales/sums)
        auto gv = dq_fus.read<uint8_t>(qb);
        auto cv = dq_cpu.read<uint8_t>(qb);
        int cpu_bad = 0;
        const size_t nblk = qb / 36;
        for (size_t b = 0; b < nblk; ++b) {
            uint16_t gd_h, gs_h, cd_h, cs_h;
            std::memcpy(&gd_h, gv.data() + b * 36, 2);
            std::memcpy(&gs_h, gv.data() + b * 36 + 2, 2);
            std::memcpy(&cd_h, cv.data() + b * 36, 2);
            std::memcpy(&cs_h, cv.data() + b * 36 + 2, 2);
            const float gd = ggml_fp16_to_fp32(gd_h), gs = ggml_fp16_to_fp32(gs_h);
            const float cd = ggml_fp16_to_fp32(cd_h), cs = ggml_fp16_to_fp32(cs_h);
            if (std::abs(gd - cd) > 1e-4f + 2e-3f * std::abs(cd)) ++cpu_bad;
            if (std::abs(gs - cs) > 1e-3f + 2e-3f * std::abs(cs)) ++cpu_bad;
            for (int j = 0; j < 32; ++j) {
                if (std::abs(int(int8_t(gv[b * 36 + 4 + j])) - int(int8_t(cv[b * 36 + 4 + j]))) > 1) ++cpu_bad;
            }
        }
        std::printf("q4_mul_sigmoid_q8_1 r=%d vs cpu: %d mismatches across %zu blocks\n", rcnt, cpu_bad, nblk);
        bad += cpu_bad;
    }
    return bad;
}

int test_ple(g::Stream s) {
    int bad = 0;
    const int n_embd = 128, hc = 4, channels = n_embd * hc, conv_k = 4, dil = 3, hlen = (conv_k - 1) * dil;
    const float eps = 1e-6f;
    // 1) q4_ple_gate_norm
    {
        const int rows = 5;
        auto pk = values(rows * channels, 0.7f);
        auto pv = values(rows * n_embd, 0.6f);
        auto hid = values(rows * channels, 0.5f);
        auto wnk = values(channels, 0.2f), wnq = values(channels, 0.3f), wnc = values(channels, 0.1f);
        for (int i = 0; i < channels; ++i) { wnk[i] += 1.0f; wnq[i] += 1.0f; wnc[i] += 1.0f; }
        Buffer dpk(pk), dpv(pv), dhid(hid), dwnk(wnk), dwnq(wnq), dwnc(wnc), dgated(rows * channels * 4), dcin(rows * channels * 4);
        p::q4_ple_gate_norm(dpk.as(), dpv.as(), dhid.as(), dwnk.as(), dwnq.as(), dwnc.as(),
                            dgated.as(), dcin.as(), n_embd, hc, rows, eps, s);
        ck(g::stream_synchronize(s));
        std::vector<float> ref_g(rows * channels), ref_c(rows * channels);
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < hc; ++c) {
                const size_t off = size_t(t * hc + c) * n_embd;
                const size_t woff = size_t(c) * n_embd;
                double ssk = 0, ssq = 0;
                for (int d = 0; d < n_embd; ++d) {
                    ssk += double(pk[off + d]) * pk[off + d];
                    ssq += double(hid[off + d]) * hid[off + d];
                }
                const float ik = 1.0f / std::sqrt(float(ssk / n_embd) + eps);
                const float iq = 1.0f / std::sqrt(float(ssq / n_embd) + eps);
                double dot = 0;
                for (int d = 0; d < n_embd; ++d)
                    dot += double(pk[off + d] * ik * wnk[woff + d]) * double(hid[off + d] * iq * wnq[woff + d]);
                const float sv = float(dot) / std::sqrt(float(n_embd));
                const float mag = std::sqrt(std::max(std::abs(sv), 1e-6f));
                const float sgn = sv > 0 ? 1.0f : (sv < 0 ? -1.0f : 0.0f);
                const float gval = sig(sgn * mag);
                double ssg = 0;
                for (int d = 0; d < n_embd; ++d) {
                    const float gv = pv[size_t(t) * n_embd + d] * gval;
                    ref_g[off + d] = gv;
                    ssg += double(gv) * gv;
                }
                const float ig = 1.0f / std::sqrt(float(ssg / n_embd) + eps);
                for (int d = 0; d < n_embd; ++d) ref_c[off + d] = ref_g[off + d] * ig * wnc[woff + d];
            }
        }
        bad += compare(dgated.read(ref_g.size()), ref_g, "q4_ple_gate_norm gated");
        bad += compare(dcin.read(ref_c.size()), ref_c, "q4_ple_gate_norm conv_in");
    }

    // 2) q4_ple_conv_res (small with snaps AND batch >= 32)
    for (int rows : {6, 40}) {
        auto cin = values(rows * channels, 0.7f);
        auto gated = values(rows * channels, 0.4f);
        auto w = values(channels * conv_k, 0.3f);
        auto hist = values(channels * hlen, 0.2f);
        auto hid = values(rows * channels, 0.5f);
        const unsigned snaps = (rows == 6) ? 0x15u : 0u;
        const size_t stride = size_t(channels * hlen + 13);
        Buffer dcin(cin), dg(gated), dw(w), dhist(hist), dhid(hid), dsnap(stride * 3 * 4);
        ck(g::memset_async(dsnap.ptr, 0, stride * 3 * 4, s));

        std::vector<float> ref_hist = hist, ref_hid = hid, ref_snap(stride * 3, 0.0f);
        int saved = 0;
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < channels; ++c) {
                float* hc_p = ref_hist.data() + size_t(c) * hlen;
                const float* wc = w.data() + size_t(c) * conv_k;
                const float x_cur = cin[size_t(t) * channels + c];
                float sum = 0;
                for (int k0 = 0; k0 < conv_k - 1; ++k0) sum += hc_p[k0 * dil] * wc[k0];
                sum += x_cur * wc[conv_k - 1];
                ref_hid[size_t(t) * channels + c] += gated[size_t(t) * channels + c] + sum * sig(sum);
                for (int r = 0; r < hlen - 1; ++r) hc_p[r] = hc_p[r + 1];
                hc_p[hlen - 1] = x_cur;
            }
            if (snaps && t < 32 && ((snaps >> t) & 1u)) {
                std::copy(ref_hist.begin(), ref_hist.end(), ref_snap.begin() + size_t(saved++) * stride);
            }
        }
        p::q4_ple_conv_res(dcin.as(), dg.as(), dw.as(), dhist.as(), dhid.as(), channels, conv_k, dil, rows, s,
                           snaps ? dsnap.as() : nullptr, stride, snaps);
        ck(g::stream_synchronize(s));
        bad += compare(dhid.read(ref_hid.size()), ref_hid, rows == 6 ? "q4_ple_conv_res small hid" : "q4_ple_conv_res batch hid");
        bad += compare(dhist.read(ref_hist.size()), ref_hist, rows == 6 ? "q4_ple_conv_res small hist" : "q4_ple_conv_res batch hist");
        if (snaps) bad += compare(dsnap.read(ref_snap.size()), ref_snap, "q4_ple_conv_res snaps");
    }
    return bad;
}

int test_qsa(g::Stream s) {
    int bad = 0;
    const int idx_dim = 128, idx_block = 4, n_rot = 64, sections = 24, idx_heads = 4;
    const float theta_scale = std::pow(10000000.0f, -2.0f / float(n_rot));
    const float eps = 1e-6f;

    // 1) q4_idx_store_pool: large batch (41 tokens -> 10 blocks + 1 tail) then small batch (5 tokens -> block 10,11 + 2 tail)
    {
        const int total_rows = 46;
        auto kraw = values(total_rows * idx_dim, 0.6f);
        auto wn = values(idx_dim, 0.2f);
        for (auto& v : wn) v += 1.0f;
        const int max_b = total_rows / idx_block;
        Buffer dkraw(kraw), dwn(wn), dring(32 * idx_dim * 4), dpool(max_b * idx_dim * 4);
        ck(g::memset_async(dring.ptr, 0, 32 * idx_dim * 4, s));
        ck(g::memset_async(dpool.ptr, 0, max_b * idx_dim * 4, s));

        p::q4_idx_store_pool(dkraw.as(), dwn.as(), dring.as(), dpool.as(),
                             idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 41, eps, s);
        p::q4_idx_store_pool(dkraw.as() + 41 * idx_dim, dwn.as(), dring.as(), dpool.as(),
                             idx_dim, idx_block, n_rot, theta_scale, sections, 41, 41, 5, eps, s);
        ck(g::stream_synchronize(s));

        std::vector<float> ref_pool(max_b * idx_dim, 0.0f);
        for (int b = 0; b < max_b; ++b) {
            std::vector<float> avg(idx_dim, 0.0f);
            for (int k0 = 0; k0 < idx_block; ++k0)
                for (int d = 0; d < idx_dim; ++d) avg[d] += kraw[size_t(b * idx_block + k0) * idx_dim + d];
            double ss = 0;
            for (int d = 0; d < idx_dim; ++d) { avg[d] /= float(idx_block); ss += double(avg[d]) * avg[d]; }
            const float inv = 1.0f / std::sqrt(float(ss / idx_dim) + eps);
            for (int d = 0; d < idx_dim; ++d) avg[d] *= inv * wn[d];
            const int half = n_rot / 2;
            const float rp = float(b * idx_block);
            for (int d = 0; d < half; ++d) {
                const float th = rp * std::pow(theta_scale, float(d));
                const float c = std::cos(th), sn = std::sin(th);
                ref_pool[size_t(b) * idx_dim + d] = avg[d] * c - avg[d + half] * sn;
                ref_pool[size_t(b) * idx_dim + d + half] = avg[d] * sn + avg[d + half] * c;
            }
            for (int d = n_rot; d < idx_dim; ++d) ref_pool[size_t(b) * idx_dim + d] = avg[d];
        }
        bad += compare(dpool.read(ref_pool.size()), ref_pool, "q4_idx_store_pool (large+small)");
    }

    // 2) q4_qsa_score + q4_qsa_topk (including ties!)
    {
        const int rows = 3, nv_max = 700, top_blocks = 512, sel_cap = top_blocks * idx_block + idx_block - 1;
        const int64_t pos = nv_max * idx_block - 2; // pos=2798 -> rows 2798,2799,2800 (nv=699,700,700, tail=3,0,1)
        auto iq = values(rows * idx_heads * idx_dim, 0.5f);
        auto pool = values(nv_max * idx_dim, 0.5f);
        // Force exact ties between several blocks
        for (int d = 0; d < idx_dim; ++d) {
            pool[17 * idx_dim + d] = pool[5 * idx_dim + d];
            pool[303 * idx_dim + d] = pool[5 * idx_dim + d];
        }
        Buffer diq(iq), dpool(pool), dscore(rows * nv_max * 4);
        Buffer dsel(rows * sel_cap * 4), dcnt(rows * 4);
        p::q4_qsa_score(diq.as(), dpool.as(), dscore.as(), nv_max, nv_max, idx_heads, idx_dim, idx_block, pos, rows, s);
        p::q4_qsa_topk(dscore.as(), nv_max, dsel.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), top_blocks, idx_block, pos, rows, s);
        ck(g::stream_synchronize(s));

        auto got_score = dscore.read(rows * nv_max);
        auto got_ids = dsel.read<int32_t>(rows * sel_cap);
        auto got_cnt = dcnt.read<int32_t>(rows);

        std::vector<float> ref_score(rows * nv_max, -INFINITY);
        int topk_bad = 0;
        for (int t = 0; t < rows; ++t) {
            const int n_kv = int(pos + t + 1);
            const int nv = n_kv / idx_block;
            const int n_tail = n_kv - nv * idx_block;
            for (int b = 0; b < nv; ++b) {
                float tot = 0;
                for (int h = 0; h < idx_heads; ++h) {
                    float d = 0;
                    for (int i = 0; i < idx_dim; ++i)
                        d += iq[(size_t(t) * idx_heads + h) * idx_dim + i] * pool[size_t(b) * idx_dim + i];
                    if (d > 0) tot += d;
                }
                ref_score[size_t(t) * nv_max + b] = tot / std::sqrt(float(idx_dim));
            }
            // Reference top-k on exact GPU scores so we test topk tie-breaking independently of 1-ulp score diffs
            std::vector<int> idx(nv);
            std::iota(idx.begin(), idx.end(), 0);
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
                return got_score[size_t(t) * nv_max + a] > got_score[size_t(t) * nv_max + b];
            });
            idx.resize(top_blocks);
            std::sort(idx.begin(), idx.end());
            const int want_cnt = top_blocks * idx_block + n_tail;
            if (got_cnt[t] != want_cnt) ++topk_bad;
            for (int k0 = 0; k0 < top_blocks; ++k0) {
                for (int c = 0; c < idx_block; ++c) {
                    if (got_ids[size_t(t) * sel_cap + k0 * idx_block + c] != idx[k0] * idx_block + c) ++topk_bad;
                }
            }
            for (int c = 0; c < n_tail; ++c) {
                if (got_ids[size_t(t) * sel_cap + top_blocks * idx_block + c] != nv * idx_block + c) ++topk_bad;
            }
        }
        // Mask -inf positions before compare
        for (size_t i = 0; i < ref_score.size(); ++i) {
            if (!std::isfinite(ref_score[i]) && got_score[i] == ref_score[i]) ref_score[i] = got_score[i] = 0.0f;
        }
        bad += compare(got_score, ref_score, "q4_qsa_score");
        std::printf("q4_qsa_topk: %d mismatches\n", topk_bad);
        bad += topk_bad;
    }

    // 2b) q4_qsa_score_batch_mma vs CPU reference across n={1,4,17,64}, max_blocks={16,100,1027}, pos={0,512,4096}
    //     + NaN-poisoned future pool slots, non-packed score_stride, top-K match, scalar fallback, and timing bench
    {
        const bool prev_opt = g::metal::optimize();
        struct ScoreCase {
            const char* name;
            int rows;
            int max_blocks;
            int score_stride;
            int64_t pos;
            int idx_heads;
            int idx_block;
        };
        const ScoreCase cases[] = {
            {"r1_b16_p0",      1,   16,   16,    0, 4, 4},
            {"r4_b16_p0",      4,   16,   16,    0, 4, 4},
            {"r4_b16_p0_zero", 4,   16,   16,    0, 4, 8},   // nv_max == 0: full-tile causal early-out
            {"r4_b100_p512",   4,  100,  113,  512, 4, 4},   // strided score buffer
            {"r17_b16_p0",    17,   16,   16,    0, 4, 4},
            {"r17_b100_p512", 17,  100,  100,  512, 4, 4},
            {"r17_b1027_p4k", 17, 1027, 1040, 4096, 4, 4},
            {"r64_b100_p0",   64,  100,  100,    0, 4, 4},   // partial causal triangle inside 64x100
            {"r64_b1027_p512",64, 1027, 1027,  512, 4, 4},
            {"r64_b1027_p4k", 64, 1027, 1027, 4096, 4, 4},
            {"r17_b100_h1",   17,  100,  100,  512, 1, 4},
            {"r17_b100_h8",   17,  100,  100,  512, 8, 4},
        };
        for (bool opt_mode : {true, false}) {
            g::metal::set_optimize(opt_mode);
            for (const auto& tc : cases) {
                auto iq = values(size_t(tc.rows) * tc.idx_heads * idx_dim, 0.5f);
                auto pool = values(size_t(tc.max_blocks) * idx_dim, 0.5f);
                // Poison future causal blocks (b >= nv_max) with NaN to ensure MMA never reads/leaks them
                const int64_t nv_max_all = (tc.pos + tc.rows) / tc.idx_block;
                for (int b = int(std::max<int64_t>(0, nv_max_all)); b < tc.max_blocks; ++b) {
                    for (int d = 0; d < idx_dim; ++d)
                        pool[size_t(b) * idx_dim + d] = std::numeric_limits<float>::quiet_NaN();
                }

                Buffer diq(iq), dpool(pool), dscore(size_t(tc.rows) * tc.score_stride * 4);
                // Poison score buffer with +1234.0f to verify every valid (t, b) is written and padding is untouched
                std::vector<float> init_sc(size_t(tc.rows) * tc.score_stride, 1234.0f);
                dscore.put(init_sc.data(), init_sc.size() * 4);

                p::q4_qsa_score(diq.as(), dpool.as(), dscore.as(), tc.score_stride, tc.max_blocks,
                                tc.idx_heads, idx_dim, tc.idx_block, tc.pos, tc.rows, s, nullptr);
                ck(g::stream_synchronize(s));
                auto got = dscore.read(size_t(tc.rows) * tc.score_stride);

                int case_bad = 0;
                float max_abs_err = 0.0f;
                const float tol = opt_mode ? 2e-2f : 1e-4f;
                const float inv_sqrt_d = 1.0f / std::sqrt(float(idx_dim));

                for (int t = 0; t < tc.rows; ++t) {
                    const int64_t nv = (tc.pos + t + 1) / tc.idx_block;
                    for (int b = 0; b < tc.max_blocks; ++b) {
                        const float gv = got[size_t(t) * tc.score_stride + b];
                        if (int64_t(b) >= nv) {
                            if (!(std::isinf(gv) && gv < 0.0f)) ++case_bad;
                        } else {
                            double tot = 0.0;
                            for (int h = 0; h < tc.idx_heads; ++h) {
                                double dot = 0.0;
                                for (int d = 0; d < idx_dim; ++d)
                                    dot += double(iq[(size_t(t) * tc.idx_heads + h) * idx_dim + d]) *
                                           double(pool[size_t(b) * idx_dim + d]);
                                if (dot > 0.0) tot += dot;
                            }
                            const float ref = float(tot) * inv_sqrt_d;
                            const float err = std::abs(gv - ref);
                            max_abs_err = std::max(max_abs_err, err);
                            if (!std::isfinite(gv) || err > tol) ++case_bad;
                        }
                    }
                    // Verify stride padding columns [max_blocks .. score_stride) were not overwritten
                    for (int b = tc.max_blocks; b < tc.score_stride; ++b) {
                        if (got[size_t(t) * tc.score_stride + b] != 1234.0f) ++case_bad;
                    }
                }
                std::printf("q4_qsa_score_%s %s: %d mismatches, max_abs_err=%g\n",
                            opt_mode ? "mma" : "scalar", tc.name, case_bad, max_abs_err);
                bad += case_bad;
            }
        }

        // Top-K exact index match test (distinct score gaps > 0.25 so FP16 MMA selects exact same top-K blocks as CPU)
        {
            g::metal::set_optimize(true);
            const int rows = 32, max_blocks = 256, top_blocks = 64, sel_cap = top_blocks * idx_block + idx_block - 1;
            const int64_t pos = max_blocks * idx_block - rows; // (pos + rows) / idx_block == max_blocks (causal boundary!)
            std::vector<float> iq(size_t(rows) * idx_heads * idx_dim, 0.0f);
            std::vector<float> pool(size_t(max_blocks) * idx_dim, 0.0f);
            for (int t = 0; t < rows; ++t) {
                for (int h = 0; h < idx_heads; ++h) {
                    iq[(size_t(t) * idx_heads + h) * idx_dim + (t % 32)] = 1.0f;
                    iq[(size_t(t) * idx_heads + h) * idx_dim + 64] = 1.0f;
                }
            }
            for (int b = 0; b < max_blocks; ++b) {
                // Distinct well-separated rank per block modulated by permutation
                const int rank = (b * 73 + 19) % max_blocks;
                pool[size_t(b) * idx_dim + 64] = float(rank) * 0.5f;
                pool[size_t(b) * idx_dim + (b % 32)] = 0.05f * float(b & 7);
            }
            Buffer diq(iq), dpool(pool), dscore(size_t(rows) * max_blocks * 4);
            Buffer dsel(size_t(rows) * sel_cap * 4), dcnt(size_t(rows) * 4);
            p::q4_qsa_score(diq.as(), dpool.as(), dscore.as(), max_blocks, max_blocks,
                            idx_heads, idx_dim, idx_block, pos, rows, s, nullptr);
            p::q4_qsa_topk(dscore.as(), max_blocks, dsel.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                           top_blocks, idx_block, pos, rows, s, nullptr);
            ck(g::stream_synchronize(s));
            auto got_ids = dsel.read<int32_t>(size_t(rows) * sel_cap);
            auto got_cnt = dcnt.read<int32_t>(rows);

            int topk_mma_bad = 0;
            const float inv_sqrt_d = 1.0f / std::sqrt(float(idx_dim));
            for (int t = 0; t < rows; ++t) {
                const int n_kv = int(pos + t + 1);
                const int nv = n_kv / idx_block;
                const int n_tail = n_kv - nv * idx_block;
                std::vector<float> ref_s(nv, 0.0f);
                for (int b = 0; b < nv; ++b) {
                    double tot = 0.0;
                    for (int h = 0; h < idx_heads; ++h) {
                        double dot = 0.0;
                        for (int d = 0; d < idx_dim; ++d)
                            dot += double(iq[(size_t(t) * idx_heads + h) * idx_dim + d]) *
                                   double(pool[size_t(b) * idx_dim + d]);
                        if (dot > 0.0) tot += dot;
                    }
                    ref_s[b] = float(tot) * inv_sqrt_d;
                }
                std::vector<int> idx(nv);
                std::iota(idx.begin(), idx.end(), 0);
                std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return ref_s[a] > ref_s[b]; });
                idx.resize(top_blocks);
                std::sort(idx.begin(), idx.end());
                if (got_cnt[t] != top_blocks * idx_block + n_tail) ++topk_mma_bad;
                for (int k0 = 0; k0 < top_blocks; ++k0) {
                    for (int c = 0; c < idx_block; ++c) {
                        if (got_ids[size_t(t) * sel_cap + k0 * idx_block + c] != idx[k0] * idx_block + c) ++topk_mma_bad;
                    }
                }
                for (int c = 0; c < n_tail; ++c) {
                    if (got_ids[size_t(t) * sel_cap + top_blocks * idx_block + c] != nv * idx_block + c) ++topk_mma_bad;
                }
            }
            std::printf("q4_qsa_score_batch_mma top-K exact match: %d mismatches\n", topk_mma_bad);
            bad += topk_mma_bad;
        }

        // Microbenchmark: 4K prefill tile (rows=512, max_blocks=1024, pos=3584, idx_heads=4, idx_dim=128)
        {
            const int rows = 512, max_blocks = 1024;
            const int64_t pos = 3584;
            auto iq = values(size_t(rows) * idx_heads * idx_dim, 0.5f);
            auto pool = values(size_t(max_blocks) * idx_dim, 0.5f);
            Buffer diq(iq), dpool(pool), dscore(size_t(rows) * max_blocks * 4);
            for (bool opt_mode : {false, true}) {
                g::metal::set_optimize(opt_mode);
                for (int it = 0; it < 3; ++it)
                    p::q4_qsa_score(diq.as(), dpool.as(), dscore.as(), max_blocks, max_blocks,
                                    idx_heads, idx_dim, idx_block, pos, rows, s, nullptr);
                ck(g::stream_synchronize(s));
                const int iters = 10;
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it)
                    p::q4_qsa_score(diq.as(), dpool.as(), dscore.as(), max_blocks, max_blocks,
                                    idx_heads, idx_dim, idx_block, pos, rows, s, nullptr);
                ck(g::stream_synchronize(s));
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
                const double flops = 2.0 * double(rows) * double(max_blocks) * double(idx_heads) * double(idx_dim);
                std::printf("  bench q4_qsa_score %s r=512 b=1024: %.3f ms/call (%.3f TFLOP/s)\n",
                            opt_mode ? "mma   " : "scalar", ms, (flops / (ms * 1e-3)) / 1e12);
            }
        }
        g::metal::set_optimize(prev_opt);
    }

    // 3) q4_qsa_attend (FP16 & Q8_0, split-K & batch)
    for (int use_q8 : {0, 1}) {
        for (int rows : {2, 20}) {
            const int dim = 256, n_head = 16, n_kv = 2, n_cache = 200, sel_cap = 150;
            const float scale = 1.0f / std::sqrt(float(dim));
            auto q = values(rows * n_head * dim, 0.4f);
            auto kf = values(n_cache * n_kv * dim, 0.5f);
            auto vf = values(n_cache * n_kv * dim, 0.5f);

            std::vector<int32_t> h_ids(rows * sel_cap, 0), h_cnt(rows, 0);
            for (int r = 0; r < rows; ++r) {
                h_cnt[r] = 70 + (r * 3) % 75;
                for (int j = 0; j < h_cnt[r]; ++j) h_ids[r * sel_cap + j] = (j * 7 + r * 5) % n_cache;
            }

            Buffer dq(q), dkf(kf), dvf(vf), dids(rows * sel_cap * 4), dcnt(rows * 4), dout(rows * n_head * dim * 4);
            dids.put(h_ids.data(), h_ids.size() * 4);
            dcnt.put(h_cnt.data(), h_cnt.size() * 4);

            Buffer dk16(n_cache * n_kv * dim * 2), dv16(n_cache * n_kv * dim * 2);
            Buffer dkc(n_cache * n_kv * dim), dks(n_cache * n_kv * (dim / 32) * 2);
            Buffer dvc(n_cache * n_kv * dim), dvs(n_cache * n_kv * (dim / 32) * 2);
            if (use_q8) {
                p::store_q8(dkf.as(), dkc.as<int8_t>(), dks.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
                p::store_q8(dvf.as(), dvc.as<int8_t>(), dvs.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
            } else {
                p::store_f16(dkf.as(), dk16.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
                p::store_f16(dvf.as(), dv16.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
            }

            const size_t part_floats = size_t(16) * n_head * ((sel_cap + 63) / 64) * (dim + 2);
            Buffer dpart(part_floats * 4);
            p::Kvq8 kq = use_q8 ? p::Kvq8{dkc.as<int8_t>(), dks.as<uint16_t>()} : p::Kvq8{};
            p::Kvq8 vq = use_q8 ? p::Kvq8{dvc.as<int8_t>(), dvs.as<uint16_t>()} : p::Kvq8{};
            p::q4_qsa_attend(dq.as(), use_q8 ? nullptr : dk16.as<uint16_t>(), use_q8 ? nullptr : dv16.as<uint16_t>(),
                             kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), dout.as(),
                             dpart.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, s);
            ck(g::stream_synchronize(s));

            // Reconstruct exact dequantized K/V on CPU for reference
            std::vector<float> kd(kf.size()), vd(vf.size());
            if (use_q8) {
                auto kc = dkc.read<int8_t>(kf.size());
                auto ks = dks.read<uint16_t>(kf.size() / 32);
                auto vc = dvc.read<int8_t>(vf.size());
                auto vs = dvs.read<uint16_t>(vf.size() / 32);
                for (size_t i = 0; i < kf.size(); ++i) {
                    kd[i] = float(kc[i]) * ggml_fp16_to_fp32(ks[i / 32]);
                    vd[i] = float(vc[i]) * ggml_fp16_to_fp32(vs[i / 32]);
                }
            } else {
                auto k16 = dk16.read<uint16_t>(kf.size());
                auto v16 = dv16.read<uint16_t>(vf.size());
                for (size_t i = 0; i < kf.size(); ++i) {
                    kd[i] = ggml_fp16_to_fp32(k16[i]);
                    vd[i] = ggml_fp16_to_fp32(v16[i]);
                }
            }

            std::vector<float> ref(rows * n_head * dim, 0.0f);
            const int G = n_head / n_kv;
            for (int r = 0; r < rows; ++r) {
                for (int h = 0; h < n_head; ++h) {
                    const int kvh = h / G;
                    const int cnt = h_cnt[r];
                    std::vector<double> sc(cnt);
                    double mx = -1e300;
                    for (int j = 0; j < cnt; ++j) {
                        const int cell = h_ids[r * sel_cap + j];
                        double dot = 0;
                        for (int d = 0; d < dim; ++d)
                            dot += double(q[(size_t(r) * n_head + h) * dim + d]) *
                                   double(kd[(size_t(cell) * n_kv + kvh) * dim + d]);
                        sc[j] = dot * scale;
                        if (sc[j] > mx) mx = sc[j];
                    }
                    double sum = 0;
                    for (int j = 0; j < cnt; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                    for (int d = 0; d < dim; ++d) {
                        double acc = 0;
                        for (int j = 0; j < cnt; ++j) {
                            const int cell = h_ids[r * sel_cap + j];
                            acc += sc[j] * double(vd[(size_t(cell) * n_kv + kvh) * dim + d]);
                        }
                        ref[(size_t(r) * n_head + h) * dim + d] = float(acc / sum);
                    }
                }
            }
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "q4_qsa_attend %s %s", use_q8 ? "q8" : "f16", rows <= 16 ? "split" : "batch");
            bad += compare(dout.read(ref.size()), ref, lbl, 1e-4f);
        }
    }

    // 4) q4_qsa_attend batch MMA parity matrix (rows=1,64,512; G=4,8; dim=256; n_ids=0,17,64,512,2048; ring=0 & >0; Q8_0 & FP16) + timing
    {
        struct BatchCase {
            const char* name;
            int rows;
            int G;
            int n_kv;
            int dim;
            int n_cache;
            int sel_cap;
            int n_ids;      // fixed n_ids, or -1 for mixed {0, 17, 64, 512}
            int ring;       // 0 or > 0
            bool strided;   // test non-default Q8 row stride
            bool bench;     // run timing microbenchmark
        };
        const BatchCase cases[] = {
            {"r1_G8_n0",        1,   8, 2, 256, 128,  64,    0,   0, false, false},
            {"r1_G4_n17",       1,   4, 2, 256, 128,  64,   17,   0, false, false},
            {"r1_G8_n64",       1,   8, 2, 256, 128,  64,   64,   0, false, false},
            {"r64_G4_n512_rng", 64,  4, 2, 256, 257, 512,   -1, 257, false, false},
            {"r64_G8_n2048",    64,  8, 2, 256, 2200, 2048, 2048, 0, false, false},
            {"r512_G8_n2048",   512, 8, 2, 256, 2200, 2048, 2048, 0, false, true},
            {"r20_G8_d128_fb",  20,  8, 2, 128, 160, 128,   80,   0, false, false},
            {"r20_G8_strided",  20,  8, 2, 256, 160, 128,   97,   0, true,  false},
        };
        for (const auto& tc : cases) {
            for (int use_q8 : {0, 1}) {
                if (tc.strided && !use_q8) continue;
                const int rows = tc.rows;
                const int n_kv = tc.n_kv;
                const int n_head = tc.G * n_kv;
                const int dim = tc.dim;
                const int n_cache = tc.n_cache;
                const int sel_cap = tc.sel_cap;
                const float scale = 1.0f / std::sqrt(float(dim));

                auto q = values(size_t(rows) * n_head * dim, 0.4f);
                auto kf = values(size_t(n_cache) * n_kv * dim, 0.5f);
                auto vf = values(size_t(n_cache) * n_kv * dim, 0.5f);

                std::vector<int32_t> h_ids(size_t(rows) * sel_cap, 0), h_cnt(rows, 0);
                const int mix_counts[4] = {0, 17, 64, 512};
                for (int r = 0; r < rows; ++r) {
                    const int cnt = (tc.n_ids >= 0) ? tc.n_ids : mix_counts[r & 3];
                    h_cnt[r] = cnt;
                    for (int j = 0; j < cnt; ++j) {
                        // When ring > 0, emit un-wrapped logical indices > ring to exercise modulo wrap
                        const int raw = (tc.ring > 0) ? (j * 7 + r * 13 + tc.ring) : ((j * 7 + r * 5) % n_cache);
                        h_ids[size_t(r) * sel_cap + j] = raw;
                    }
                }

                Buffer dq(q), dids(size_t(rows) * sel_cap * 4), dcnt(size_t(rows) * 4);
                Buffer dout(size_t(rows) * n_head * dim * 4);
                dids.put(h_ids.data(), h_ids.size() * 4);
                dcnt.put(h_cnt.data(), h_cnt.size() * 4);
                // Poison output buffer to prove n_ids == 0 explicitly zeroes out
                ck(g::memset_async(dout.ptr, 0x3f, size_t(rows) * n_head * dim * 4, s));

                const size_t kv_cols = size_t(n_kv) * dim;
                const size_t k_rs = tc.strided ? (kv_cols + 64) : kv_cols;
                const size_t v_rs = tc.strided ? (kv_cols + 96) : kv_cols;

                Buffer dk16(use_q8 ? 4 : size_t(n_cache) * kv_cols * 2);
                Buffer dv16(use_q8 ? 4 : size_t(n_cache) * kv_cols * 2);
                Buffer dkc(use_q8 ? size_t(n_cache) * k_rs : 4);
                Buffer dks(use_q8 ? size_t(n_cache) * (k_rs / 32) * 2 : 4);
                Buffer dvc(use_q8 ? size_t(n_cache) * v_rs : 4);
                Buffer dvs(use_q8 ? size_t(n_cache) * (v_rs / 32) * 2 : 4);

                if (use_q8) {
                    if (tc.strided) {
                        Buffer dkf(kf), dvf(vf);
                        Buffer tkc(size_t(n_cache) * kv_cols), tks(size_t(n_cache) * (kv_cols / 32) * 2);
                        Buffer tvc(size_t(n_cache) * kv_cols), tvs(size_t(n_cache) * (kv_cols / 32) * 2);
                        p::store_q8(dkf.as(), tkc.as<int8_t>(), tks.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                        p::store_q8(dvf.as(), tvc.as<int8_t>(), tvs.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                        ck(g::stream_synchronize(s));
                        auto hkc = tkc.read<int8_t>(size_t(n_cache) * kv_cols);
                        auto hks = tks.read<uint16_t>(size_t(n_cache) * (kv_cols / 32));
                        auto hvc = tvc.read<int8_t>(size_t(n_cache) * kv_cols);
                        auto hvs = tvs.read<uint16_t>(size_t(n_cache) * (kv_cols / 32));
                        std::vector<int8_t> pkc(size_t(n_cache) * k_rs, 0), pvc(size_t(n_cache) * v_rs, 0);
                        std::vector<uint16_t> pks(size_t(n_cache) * (k_rs / 32), 0), pvs(size_t(n_cache) * (v_rs / 32), 0);
                        for (int r = 0; r < n_cache; ++r) {
                            std::memcpy(pkc.data() + size_t(r) * k_rs, hkc.data() + size_t(r) * kv_cols, kv_cols);
                            std::memcpy(pks.data() + size_t(r) * (k_rs / 32), hks.data() + size_t(r) * (kv_cols / 32), (kv_cols / 32) * 2);
                            std::memcpy(pvc.data() + size_t(r) * v_rs, hvc.data() + size_t(r) * kv_cols, kv_cols);
                            std::memcpy(pvs.data() + size_t(r) * (v_rs / 32), hvs.data() + size_t(r) * (kv_cols / 32), (kv_cols / 32) * 2);
                        }
                        dkc.put(pkc.data(), pkc.size());
                        dks.put(pks.data(), pks.size() * 2);
                        dvc.put(pvc.data(), pvc.size());
                        dvs.put(pvs.data(), pvs.size() * 2);
                    } else {
                        Buffer dkf(kf), dvf(vf);
                        p::store_q8(dkf.as(), dkc.as<int8_t>(), dks.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                        p::store_q8(dvf.as(), dvc.as<int8_t>(), dvs.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                    }
                } else {
                    Buffer dkf(kf), dvf(vf);
                    p::store_f16(dkf.as(), dk16.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                    p::store_f16(dvf.as(), dv16.as<uint16_t>(), int(kv_cols), 0, n_cache, s);
                }

                p::Kvq8 kq = use_q8 ? p::Kvq8{dkc.as<int8_t>(), dks.as<uint16_t>(), tc.strided ? k_rs : 0} : p::Kvq8{};
                p::Kvq8 vq = use_q8 ? p::Kvq8{dvc.as<int8_t>(), dvs.as<uint16_t>(), tc.strided ? v_rs : 0} : p::Kvq8{};

                // Pass part_buf = nullptr so even rows == 1 routes through the batch kernel.
                p::q4_qsa_attend(dq.as(), use_q8 ? nullptr : dk16.as<uint16_t>(), use_q8 ? nullptr : dv16.as<uint16_t>(),
                                 kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), dout.as(),
                                 nullptr, 0, dim, n_head, n_kv, rows, scale, tc.ring, s);
                ck(g::stream_synchronize(s));

                // Reconstruct exact dequantized K/V on CPU
                std::vector<float> kd(size_t(n_cache) * kv_cols), vd(size_t(n_cache) * kv_cols);
                if (use_q8) {
                    auto kc = dkc.read<int8_t>(size_t(n_cache) * k_rs);
                    auto ks = dks.read<uint16_t>(size_t(n_cache) * (k_rs / 32));
                    auto vc = dvc.read<int8_t>(size_t(n_cache) * v_rs);
                    auto vs = dvs.read<uint16_t>(size_t(n_cache) * (v_rs / 32));
                    for (int r = 0; r < n_cache; ++r) {
                        for (size_t c = 0; c < kv_cols; ++c) {
                            kd[size_t(r) * kv_cols + c] = float(kc[size_t(r) * k_rs + c]) * ggml_fp16_to_fp32(ks[size_t(r) * (k_rs / 32) + c / 32]);
                            vd[size_t(r) * kv_cols + c] = float(vc[size_t(r) * v_rs + c]) * ggml_fp16_to_fp32(vs[size_t(r) * (v_rs / 32) + c / 32]);
                        }
                    }
                } else {
                    auto k16 = dk16.read<uint16_t>(size_t(n_cache) * kv_cols);
                    auto v16 = dv16.read<uint16_t>(size_t(n_cache) * kv_cols);
                    for (size_t i = 0; i < kd.size(); ++i) {
                        kd[i] = ggml_fp16_to_fp32(k16[i]);
                        vd[i] = ggml_fp16_to_fp32(v16[i]);
                    }
                }

                // Sample rows for large n_ids cases to keep CPU reference fast while covering boundaries
                std::vector<int> check_rows;
                if (rows <= 64 && sel_cap <= 512) {
                    check_rows.resize(rows);
                    std::iota(check_rows.begin(), check_rows.end(), 0);
                } else {
                    for (int r : {0, 1, 7, 17, 31, 63, 128, 255, 384, rows - 1}) {
                        if (r >= 0 && r < rows && (check_rows.empty() || check_rows.back() != r))
                            check_rows.push_back(r);
                    }
                }

                auto got_all = dout.read(size_t(rows) * n_head * dim);
                std::vector<float> got_sub(check_rows.size() * n_head * dim, 0.0f);
                std::vector<float> ref_sub(check_rows.size() * n_head * dim, 0.0f);
                for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                    const int r = check_rows[ri];
                    std::memcpy(got_sub.data() + ri * n_head * dim,
                                got_all.data() + size_t(r) * n_head * dim,
                                size_t(n_head) * dim * 4);
                    const int cnt = h_cnt[r];
                    if (cnt <= 0) continue;
                    std::vector<double> sc(cnt);
                    for (int h = 0; h < n_head; ++h) {
                        const int kvh = h / tc.G;
                        double mx = -1e300;
                        for (int j = 0; j < cnt; ++j) {
                            int cell = h_ids[size_t(r) * sel_cap + j];
                            if (tc.ring > 0) cell %= tc.ring;
                            double dot = 0.0;
                            for (int d = 0; d < dim; ++d)
                                dot += double(q[(size_t(r) * n_head + h) * dim + d]) *
                                       double(kd[(size_t(cell) * n_kv + kvh) * dim + d]);
                            sc[j] = dot * scale;
                            if (sc[j] > mx) mx = sc[j];
                        }
                        double sum = 0.0;
                        for (int j = 0; j < cnt; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                        for (int d = 0; d < dim; ++d) {
                            double acc = 0.0;
                            for (int j = 0; j < cnt; ++j) {
                                int cell = h_ids[size_t(r) * sel_cap + j];
                                if (tc.ring > 0) cell %= tc.ring;
                                acc += sc[j] * double(vd[(size_t(cell) * n_kv + kvh) * dim + d]);
                            }
                            ref_sub[(ri * n_head + h) * dim + d] = float(acc / sum);
                        }
                    }
                }

                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "q4_qsa_attend_batch %s %s", use_q8 ? "q8" : "f16", tc.name);
                const float tol = (dim == 256 && tc.G <= 8) ? 2e-4f : 1e-4f;
                bad += compare(got_sub, ref_sub, lbl, tol);

                if (tc.bench) {
                    const int warmup = 3, iters = 10;
                    for (int it = 0; it < warmup; ++it) {
                        p::q4_qsa_attend(dq.as(), use_q8 ? nullptr : dk16.as<uint16_t>(), use_q8 ? nullptr : dv16.as<uint16_t>(),
                                         kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), dout.as(),
                                         nullptr, 0, dim, n_head, n_kv, rows, scale, tc.ring, s);
                    }
                    ck(g::stream_synchronize(s));
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < iters; ++it) {
                        p::q4_qsa_attend(dq.as(), use_q8 ? nullptr : dk16.as<uint16_t>(), use_q8 ? nullptr : dv16.as<uint16_t>(),
                                         kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), dout.as(),
                                         nullptr, 0, dim, n_head, n_kv, rows, scale, tc.ring, s);
                    }
                    ck(g::stream_synchronize(s));
                    const auto t1 = std::chrono::steady_clock::now();
                    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
                    const double flops = 4.0 * double(rows) * double(n_head) * double(tc.n_ids) * double(dim);
                    const double tflops = (flops / (ms * 1e-3)) / 1e12;
                    std::printf("  bench %s: %.3f ms/call (%.2f TFLOP/s)\n", lbl, ms, tflops);
                }
            }
        }
    }
    return bad;
}

int test_mtp_split_and_gdn(g::Stream s) {
    int bad = 0;
    // 1) q4_mtp_eh_concat
    {
        const int n_embd = 256, hc = 4, rows = 3;
        const float eps = 1e-6f;
        auto e = values(rows * n_embd, 0.9f);
        auto h = values(rows * hc * n_embd, 0.7f);
        auto we = values(n_embd, 0.2f), wh = values(hc * n_embd, 0.2f);
        for (auto& v : we) v += 1.0f;
        for (auto& v : wh) v += 1.0f;
        Buffer de(e), dh(h), dwe(we), dwh(wh), dout(rows * hc * 2 * n_embd * 4);
        p::q4_mtp_eh_concat(de.as(), dh.as(), dwe.as(), dwh.as(), dout.as(), n_embd, hc, rows, eps, s);
        ck(g::stream_synchronize(s));
        std::vector<float> ref(rows * hc * 2 * n_embd);
        for (int t = 0; t < rows; ++t) {
            double sse = 0;
            for (int d = 0; d < n_embd; ++d) sse += double(e[size_t(t) * n_embd + d]) * e[size_t(t) * n_embd + d];
            const float ie = 1.0f / std::sqrt(float(sse / n_embd) + eps);
            for (int c = 0; c < hc; ++c) {
                double ssh = 0;
                const size_t hoff = (size_t(t) * hc + c) * n_embd;
                for (int d = 0; d < n_embd; ++d) ssh += double(h[hoff + d]) * h[hoff + d];
                const float ih = 1.0f / std::sqrt(float(ssh / n_embd) + eps);
                const size_t doff = (size_t(t) * hc + c) * 2 * n_embd;
                for (int d = 0; d < n_embd; ++d) {
                    ref[doff + d] = e[size_t(t) * n_embd + d] * ie * we[d];
                    ref[doff + n_embd + d] = h[hoff + d] * ih * wh[size_t(c) * n_embd + d];
                }
            }
        }
        bad += compare(dout.read(ref.size()), ref, "q4_mtp_eh_concat");
    }

    // 2) q4_split_2d (scalar non-multiple-of-4 fallback + vec4 bit-exact parity + prefill microbench)
    {
        struct SplitCase {
            const char* name;
            int na;
            int nb;
            int rows;
        };
        const SplitCase cases[] = {
            {"scalar_97_61_r5",       97,   61,    5},
            {"scalar_128_61_r7",     128,   61,    7},
            {"scalar_61_128_r7",      61,  128,    7},
            {"vec4_32_32_r1",         32,   32,    1},
            {"vec4_2048_2048_r4",   2048, 2048,    4},
            {"vec4_8192_4096_r17",  8192, 4096,   17},
            {"vec4_2048_2048_r1024",2048, 2048, 1024},
        };
        for (const auto& tc : cases) {
            const size_t width = size_t(tc.na) + size_t(tc.nb);
            auto in = values(size_t(tc.rows) * width, 1.0f);
            Buffer din(in), da(size_t(tc.rows) * tc.na * 4), db(size_t(tc.rows) * tc.nb * 4);
            p::q4_split_2d(din.as(), da.as(), db.as(), tc.na, tc.nb, tc.rows, s);
            ck(g::stream_synchronize(s));
            auto ga = da.read(size_t(tc.rows) * tc.na);
            auto gb = db.read(size_t(tc.rows) * tc.nb);
            std::vector<float> ra(size_t(tc.rows) * tc.na), rb(size_t(tc.rows) * tc.nb);
            for (int r = 0; r < tc.rows; ++r) {
                std::memcpy(ra.data() + size_t(r) * tc.na, in.data() + size_t(r) * width, size_t(tc.na) * 4);
                std::memcpy(rb.data() + size_t(r) * tc.nb, in.data() + size_t(r) * width + tc.na, size_t(tc.nb) * 4);
            }
            const int eq_a = (std::memcmp(ga.data(), ra.data(), ra.size() * 4) == 0) ? 0 : 1;
            const int eq_b = (std::memcmp(gb.data(), rb.data(), rb.size() * 4) == 0) ? 0 : 1;
            std::printf("q4_split_2d %s: bit-exact A=%s B=%s\n", tc.name, eq_a ? "FAIL" : "OK", eq_b ? "FAIL" : "OK");
            bad += eq_a + eq_b;
        }
        // Microbenchmark: 512 x (8192 + 4096) GDN qkv_gate split
        {
            const int na = 8192, nb = 4096, rows = 512;
            auto in = values(size_t(rows) * (na + nb), 1.0f);
            Buffer din(in), da(size_t(rows) * na * 4), db(size_t(rows) * nb * 4);
            for (int it = 0; it < 3; ++it) p::q4_split_2d(din.as(), da.as(), db.as(), na, nb, rows, s);
            ck(g::stream_synchronize(s));
            const int iters = 20;
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) p::q4_split_2d(din.as(), da.as(), db.as(), na, nb, rows, s);
            ck(g::stream_synchronize(s));
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            const double bytes = 2.0 * 4.0 * double(rows) * double(na + nb);
            std::printf("  bench q4_split_2d_vec4 r=512 na=8192 nb=4096: %.3f ms/call (%.1f GB/s)\n",
                        ms, bytes / (ms * 1e6));
        }
    }

    // 3) gdn_step_sigmoid (rows=5 and rows=40) + q4_gdn_decode_fused parity against conv4_silu + gdn_step_sigmoid
    {
        const int s_dim = 128, v_heads = 8, k_heads = 4, rows = 4;
        const int conv_dim = (2 * k_heads + v_heads) * s_dim;
        const int d_inner = v_heads * s_dim;
        const size_t past_n = size_t(3) * conv_dim, state_n = size_t(v_heads) * s_dim * s_dim;
        const size_t stride = past_n + state_n + 19;
        const unsigned snaps = 0x5u;

        auto qg = values(rows * (conv_dim + d_inner), 0.5f);
        auto ba = values(rows * 2 * v_heads, 0.3f);
        auto cw = values(conv_dim * 4, 0.25f);
        auto past0 = values(past_n, 0.1f);
        auto dt = values(v_heads, 0.1f);
        auto a_vec = values(v_heads, 0.1f);
        for (auto& v : a_vec) v = -0.4f - std::abs(v);
        auto state0 = values(state_n, 0.02f);
        auto onorm = values(s_dim, 0.1f);
        for (auto& v : onorm) v += 1.0f;

        // Reference via split + conv4_silu + gdn_step_sigmoid + native_quantize_q8_1
        Buffer dqg(qg), dba(ba), dcw(cw), ddt(dt), da_vec(a_vec), donorm(onorm);
        Buffer dproj(rows * conv_dim * 4), dz(rows * d_inner * 4);
        Buffer dbeta(rows * v_heads * 4), dalpha(rows * v_heads * 4);
        Buffer dpast_r(past0), dqkv_r(rows * conv_dim * 4), dstate_r(state0), dout_r(rows * d_inner * 4);
        Buffer dsnap_r(stride * 2 * 4);
        const size_t qb = k::native_q8_1_bytes(d_inner, rows);
        Buffer dxq_r(qb);
        ck(g::memset_async(dsnap_r.ptr, 0, stride * 2 * 4, s));

        p::q4_split_2d(dqg.as(), dproj.as(), dz.as(), conv_dim, d_inner, rows, s);
        p::q4_split_2d(dba.as(), dbeta.as(), dalpha.as(), v_heads, v_heads, rows, s);
        p::conv4_silu(dproj.as(), dpast_r.as(), dcw.as(), dqkv_r.as(), conv_dim, rows, s, dsnap_r.as(), stride, snaps);
        p::gdn_step_sigmoid(dqkv_r.as(), dalpha.as(), dbeta.as(), ddt.as(), da_vec.as(), dstate_r.as(),
                            dz.as(), donorm.as(), dout_r.as(), s_dim, v_heads, k_heads, rows, 1e-6f, s,
                            dsnap_r.as() + past_n, stride, snaps);
        k::native_quantize_q8_1(dout_r.as(), dxq_r.ptr, d_inner, rows, s);

        // Fused path
        Buffer dpast_f(past0), dqkv_f(rows * conv_dim * 4), dalpha_f(rows * v_heads * 4), dbeta_f(rows * v_heads * 4);
        Buffer dstate_f(state0), dout_f(rows * d_inner * 4), dxq_f(qb), dsnap_f(stride * 2 * 4);
        ck(g::memset_async(dsnap_f.ptr, 0, stride * 2 * 4, s));
        p::q4_gdn_decode_fused(dqg.as(), dba.as(), dcw.as(), dpast_f.as(), dqkv_f.as(), dalpha_f.as(), dbeta_f.as(),
                               ddt.as(), da_vec.as(), dstate_f.as(), donorm.as(), dout_f.as(), dxq_f.ptr,
                               s_dim, v_heads, k_heads, rows, 1e-6f, s, dsnap_f.as(), dsnap_f.as() + past_n,
                               stride, snaps);
        ck(g::stream_synchronize(s));

        bad += compare(dout_f.read(rows * d_inner), dout_r.read(rows * d_inner), "q4_gdn_decode_fused out", 1e-4f);
        bad += compare(dpast_f.read(past_n), dpast_r.read(past_n), "q4_gdn_decode_fused past", 1e-5f);
        bad += compare(dstate_f.read(state_n), dstate_r.read(state_n), "q4_gdn_decode_fused state", 1e-4f);
        bad += compare(dsnap_f.read(stride * 2), dsnap_r.read(stride * 2), "q4_gdn_decode_fused snaps", 1e-4f);
        bad += compare_q8_bytes(dxq_f, dxq_r, qb, "q4_gdn_decode_fused out_xq");
    }
    return bad;
}

int test_lin_mixed_paths(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);

    // 1) Same-type 3-way Q6_K fusion (attn_q + attn_k + attn_v) for rows=1 and rows=4
    {
        const int wt = int(GGML_TYPE_Q6_K);
        const auto gt = ggml_type(wt);
        ggml_quantize_init(gt);
        const int ni = 512, n0 = 1024, n1 = 256, n2 = 256;
        std::vector<float> imp(ni, 1.0f);
        auto make_w = [&](int no, float sc) {
            auto wf = values(size_t(no) * ni, sc);
            const size_t wb = k::native_mmvq_weight_bytes(wt, ni, no);
            std::vector<uint8_t> packed(wb);
            ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, no, ni, imp.data());
            return packed;
        };
        auto p0 = make_w(n0, 0.5f), p1 = make_w(n1, 0.6f), p2 = make_w(n2, 0.7f);
        Buffer dw0(p0.size()), dw1(p1.size()), dw2(p2.size());
        dw0.put(p0.data(), p0.size());
        dw1.put(p1.data(), p1.size());
        dw2.put(p2.data(), p2.size());

        for (int rows : {1, 4}) {
            auto x = values(size_t(rows) * ni, 0.8f);
            Buffer dx(x), dxq(k::native_q8_1_bytes(ni, rows));
            Buffer r0(size_t(rows) * n0 * 4), r1(size_t(rows) * n1 * 4), r2(size_t(rows) * n2 * 4);
            Buffer g0(size_t(rows) * n0 * 4), g1(size_t(rows) * n1 * 4), g2(size_t(rows) * n2 * 4);
            k::native_quantize_q8_1(dx.as(), dxq.ptr, ni, rows, s);
            k::native_mmvq(wt, dw0.ptr, dxq.ptr, r0.as(), ni, n0, rows, s);
            k::native_mmvq(wt, dw1.ptr, dxq.ptr, r1.as(), ni, n1, rows, s);
            k::native_mmvq(wt, dw2.ptr, dxq.ptr, r2.as(), ni, n2, rows, s);

            k::NativeMmvqMany m{};
            m.w[0] = dw0.ptr; m.x_q8_1[0] = dxq.ptr; m.y[0] = g0.as(); m.n_out[0] = n0;
            m.w[1] = dw1.ptr; m.x_q8_1[1] = dxq.ptr; m.y[1] = g1.as(); m.n_out[1] = n1;
            m.w[2] = dw2.ptr; m.x_q8_1[2] = dxq.ptr; m.y[2] = g2.as(); m.n_out[2] = n2;
            m.count = 3;
            if (rows == 1) {
                if (!k::native_mmvq_many_fits(wt, m, ni)) { ++bad; continue; }
                k::native_mmvq_many(wt, m, ni, s);
            } else {
                if (!k::native_mmvq_many_rows_fits(wt, m, ni, rows)) { ++bad; continue; }
                k::native_mmvq_many_rows(wt, m, ni, rows, s);
            }
            ck(g::stream_synchronize(s));
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "lin_mixed 3-way Q6_K r=%d y0", rows);
            bad += compare(g0.read(size_t(rows) * n0), r0.read(size_t(rows) * n0), lbl, 1e-6f);
            std::snprintf(lbl, sizeof(lbl), "lin_mixed 3-way Q6_K r=%d y1", rows);
            bad += compare(g1.read(size_t(rows) * n1), r1.read(size_t(rows) * n1), lbl, 1e-6f);
            std::snprintf(lbl, sizeof(lbl), "lin_mixed 3-way Q6_K r=%d y2", rows);
            bad += compare(g2.read(size_t(rows) * n2), r2.read(size_t(rows) * n2), lbl, 1e-6f);
        }
    }

    // 2) Mixed-type ParallelScope (Q5_K + Q8_0 like GDN attn_qkv_gate + ssm_beta_alpha), direct AND graph-captured
    {
        const int wt0 = int(GGML_TYPE_Q5_K), wt1 = int(GGML_TYPE_Q8_0);
        ggml_quantize_init(ggml_type(wt0));
        ggml_quantize_init(ggml_type(wt1));
        const int ni = 512, n0 = 768, n1 = 64;
        std::vector<float> imp(ni, 1.0f);
        auto wf0 = values(size_t(n0) * ni, 0.5f), wf1 = values(size_t(n1) * ni, 0.6f);
        std::vector<uint8_t> pk0(k::native_mmvq_weight_bytes(wt0, ni, n0));
        std::vector<uint8_t> pk1(k::native_mmvq_weight_bytes(wt1, ni, n1));
        ggml_quantize_chunk(ggml_type(wt0), wf0.data(), pk0.data(), 0, n0, ni, imp.data());
        ggml_quantize_chunk(ggml_type(wt1), wf1.data(), pk1.data(), 0, n1, ni, imp.data());
        Buffer dw0(pk0.size()), dw1(pk1.size());
        dw0.put(pk0.data(), pk0.size());
        dw1.put(pk1.data(), pk1.size());

        for (int rows : {1, 4}) {
            auto x = values(size_t(rows) * ni, 0.9f);
            Buffer dx(x), dxq(k::native_q8_1_bytes(ni, rows));
            Buffer r0(size_t(rows) * n0 * 4), r1(size_t(rows) * n1 * 4);
            Buffer d0(size_t(rows) * n0 * 4), d1(size_t(rows) * n1 * 4);
            Buffer g0(size_t(rows) * n0 * 4), g1(size_t(rows) * n1 * 4);

            // Sequential reference
            k::native_quantize_q8_1(dx.as(), dxq.ptr, ni, rows, s);
            k::native_mmvq(wt0, dw0.ptr, dxq.ptr, r0.as(), ni, n0, rows, s);
            k::native_mmvq(wt1, dw1.ptr, dxq.ptr, r1.as(), ni, n1, rows, s);

            // Direct ParallelScope
            k::native_quantize_q8_1(dx.as(), dxq.ptr, ni, rows, s);
            {
                g::metal::ParallelScope par(s, true);
                k::native_mmvq(wt0, dw0.ptr, dxq.ptr, d0.as(), ni, n0, rows, s);
                k::native_mmvq(wt1, dw1.ptr, dxq.ptr, d1.as(), ni, n1, rows, s);
            }
            ck(g::stream_synchronize(s));

            // Captured Metal Graph + ICB replay with ParallelScope
            g::Graph gr = nullptr;
            g::GraphExec gx = nullptr;
            ck(g::begin_capture(s));
            k::native_quantize_q8_1(dx.as(), dxq.ptr, ni, rows, s);
            {
                g::metal::ParallelScope par(s, true);
                k::native_mmvq(wt0, dw0.ptr, dxq.ptr, g0.as(), ni, n0, rows, s);
                k::native_mmvq(wt1, dw1.ptr, dxq.ptr, g1.as(), ni, n1, rows, s);
            }
            ck(g::end_capture(s, &gr));
            ck(g::graph_instantiate(&gx, gr));
            ck(g::graph_launch(gx, s));
            ck(g::stream_synchronize(s));
            ck(g::graph_exec_destroy(gx));
            ck(g::graph_destroy(gr));

            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "lin_mixed ParallelScope direct Q5_K+Q8_0 r=%d y0", rows);
            bad += compare(d0.read(size_t(rows) * n0), r0.read(size_t(rows) * n0), lbl, 0.0f);
            std::snprintf(lbl, sizeof(lbl), "lin_mixed ParallelScope direct Q5_K+Q8_0 r=%d y1", rows);
            bad += compare(d1.read(size_t(rows) * n1), r1.read(size_t(rows) * n1), lbl, 0.0f);
            std::snprintf(lbl, sizeof(lbl), "lin_mixed ParallelScope graph Q5_K+Q8_0 r=%d y0", rows);
            bad += compare(g0.read(size_t(rows) * n0), r0.read(size_t(rows) * n0), lbl, 0.0f);
            std::snprintf(lbl, sizeof(lbl), "lin_mixed ParallelScope graph Q5_K+Q8_0 r=%d y1", rows);
            bad += compare(g1.read(size_t(rows) * n1), r1.read(size_t(rows) * n1), lbl, 0.0f);
        }
    }

    g::metal::set_optimize(prev_opt);
    return bad;
}

}  // namespace

int main() {
    g::Stream s;
    ck(g::stream_create(&s));
    int bad = 0;
    bad += test_gr(s);
    bad += test_ple(s);
    bad += test_qsa(s);
    bad += test_mtp_split_and_gdn(s);
    bad += test_lin_mixed_paths(s);
    ck(g::stream_destroy(s));
    if (bad) std::printf("FAIL: %d total mismatches\n", bad);
    else std::printf("PASS: all Qwen4 Metal parity checks\n");
    return bad ? 1 : 0;
}
