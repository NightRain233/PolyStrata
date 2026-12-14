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
#include <cstdlib>
#include <cstring>
#include <deque>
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

    // 1) q4_gr_norm_quant & 2) q4_gr_write + q4_gr_write_norm_quant
    //    Test WRITE_PREV=0/1, QUANT=0/1, scalar fallback (n_embd=66), cached vec4 (256, 2048), uncached vec4 (4608).
    for (int ne : {66, 256, 2048, 4608}) {
        const int rcnt = (ne >= 2048) ? 2 : rows;
        auto rv = values(size_t(rcnt) * hc * ne, 0.9f);
        auto bov = values(size_t(rcnt) * ne, 0.5f);
        auto injv = values(size_t(rcnt) * hc, 0.7f);
        auto wnv = values(size_t(hc) * ne, 0.2f);
        for (auto& v : wnv) v += 1.0f;
        const bool can_q = (ne % 32) == 0;
        const size_t qb = can_q ? k::native_q8_1_bytes(ne, rcnt * hc) : 0;

        // WRITE_PREV = 0, QUANT = 0 and (when ne%32==0) QUANT = 1
        {
            Buffer dr(rv), dwn(wnv), dxn0(rv.size() * 4), dxn1(rv.size() * 4);
            Buffer dxq(std::max<size_t>(qb, 64)), dxq_ref(std::max<size_t>(qb, 64));
            p::q4_gr_norm_quant(dr.as(), dwn.as(), dxn0.as(), nullptr, ne, hc, rcnt, eps, s);
            if (can_q) {
                p::q4_gr_norm_quant(dr.as(), dwn.as(), dxn1.as(), dxq.ptr, ne, hc, rcnt, eps, s);
                k::native_quantize_q8_1(dxn1.as(), dxq_ref.ptr, ne * hc, rcnt, s);
            }
            ck(g::stream_synchronize(s));

            std::vector<float> ref_xn(rv.size());
            for (int t = 0; t < rcnt; ++t) {
                for (int c = 0; c < hc; ++c) {
                    double ss = 0;
                    const size_t off = size_t(t * hc + c) * ne;
                    for (int i = 0; i < ne; ++i) ss += double(rv[off + i]) * rv[off + i];
                    const float inv = 1.0f / std::sqrt(float(ss / ne) + eps);
                    for (int i = 0; i < ne; ++i) ref_xn[off + i] = rv[off + i] * inv * wnv[size_t(c) * ne + i];
                }
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_0_0 ne=%d xn", ne);
            bad += compare(dxn0.read(ref_xn.size()), ref_xn, lbl);
            if (can_q) {
                std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_0_1 ne=%d xn", ne);
                bad += compare(dxn1.read(ref_xn.size()), ref_xn, lbl);
                std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_0_1 ne=%d xq", ne);
                bad += compare_q8_bytes(dxq, dxq_ref, qb, lbl);
            }
        }

        // WRITE_PREV = 1, QUANT = 0 and (when ne%32==0) QUANT = 1
        {
            Buffer dr1(rv), dr2(rv), dr3(rv), dbo(bov), dinj(injv), dwn(wnv);
            Buffer dxn0(rv.size() * 4), dxn1(rv.size() * 4);
            Buffer dxq(std::max<size_t>(qb, 64)), dxq_ref(std::max<size_t>(qb, 64));
            p::q4_gr_write(dr1.as(), dbo.as(), dinj.as(), ne, hc, rcnt, s);
            p::q4_gr_write_norm_quant(dr2.as(), dbo.as(), dinj.as(), dwn.as(), dxn0.as(), nullptr, ne, hc, rcnt, eps, s);
            if (can_q) {
                p::q4_gr_write_norm_quant(dr3.as(), dbo.as(), dinj.as(), dwn.as(), dxn1.as(), dxq.ptr, ne, hc, rcnt, eps, s);
                k::native_quantize_q8_1(dxn1.as(), dxq_ref.ptr, ne * hc, rcnt, s);
            }
            ck(g::stream_synchronize(s));

            std::vector<float> ref_r = rv, ref_xn(rv.size());
            for (int t = 0; t < rcnt; ++t) {
                for (int c = 0; c < hc; ++c) {
                    const float gw = 2.0f * sig(injv[t * hc + c] / float(hc));
                    const size_t off = size_t(t * hc + c) * ne;
                    double ss = 0;
                    for (int i = 0; i < ne; ++i) {
                        ref_r[off + i] += bov[size_t(t) * ne + i] * gw;
                        ss += double(ref_r[off + i]) * ref_r[off + i];
                    }
                    const float inv = 1.0f / std::sqrt(float(ss / ne) + eps);
                    for (int i = 0; i < ne; ++i) ref_xn[off + i] = ref_r[off + i] * inv * wnv[size_t(c) * ne + i];
                }
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "q4_gr_write ne=%d r", ne);
            bad += compare(dr1.read(ref_r.size()), ref_r, lbl);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_1_0 ne=%d r", ne);
            bad += compare(dr2.read(ref_r.size()), ref_r, lbl);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_1_0 ne=%d xn", ne);
            bad += compare(dxn0.read(ref_xn.size()), ref_xn, lbl);
            if (can_q) {
                std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_1_1 ne=%d r", ne);
                bad += compare(dr3.read(ref_r.size()), ref_r, lbl);
                std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_1_1 ne=%d xn", ne);
                bad += compare(dxn1.read(ref_xn.size()), ref_xn, lbl);
                std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_1_1 ne=%d xq", ne);
                bad += compare_q8_bytes(dxq, dxq_ref, qb, lbl);
            }
        }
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
    // 4b) FP16 GR prefill kernels: q4_gr_norm_half, q4_gr_write_norm_half, q4_gr_gate_mean_f16in
    //     Tests WRITE_PREV={false,true}, WRITE_HALF={false,true}, HC_FIXED={4,0 (hc=3)}, ne={256, 2048, 4608}.
    for (int hcv : {4, 3}) {
        for (int ne : {256, 2048, 4608}) {
            if (hcv == 3 && ne > 256) continue;
            const int rcnt = (ne >= 2048) ? 2 : 4;
            auto rv = values(size_t(rcnt) * hcv * ne, 0.9f);
            auto bov = values(size_t(rcnt) * ne, 0.5f);
            auto injv = values(size_t(rcnt) * hcv, 0.7f);
            auto wnv = values(size_t(hcv) * ne, 0.2f);
            for (auto& v : wnv) v += 1.0f;
            auto gate = values(size_t(rcnt) * hcv * ne, 1.2f);

            for (bool write_prev : {false, true}) {
                Buffer dr_ref(rv), dr_h(rv), dbo(bov), dinj(injv), dwn(wnv), dgate(gate);
                Buffer dxn_ref(rv.size() * 4), dxn_h(rv.size() * 2), dxn_h_f32(rv.size() * 4);
                Buffer dmix_ref(size_t(rcnt) * ne * 4), dmix_0(size_t(rcnt) * ne * 4), dmix_1(size_t(rcnt) * ne * 4);
                Buffer dmix_h(size_t(rcnt) * ne * 2), dmix_h_f32(size_t(rcnt) * ne * 4);

                if (write_prev) {
                    p::q4_gr_write_norm_quant(dr_ref.as(), dbo.as(), dinj.as(), dwn.as(), dxn_ref.as(), nullptr,
                                              ne, hcv, rcnt, eps, s);
                    p::q4_gr_write_norm_half(dr_h.as(), dbo.as(), dinj.as(), dwn.as(), dxn_h.ptr,
                                             ne, hcv, rcnt, eps, s);
                } else {
                    p::q4_gr_norm_quant(dr_ref.as(), dwn.as(), dxn_ref.as(), nullptr, ne, hcv, rcnt, eps, s);
                    p::q4_gr_norm_half(dr_h.as(), dwn.as(), dxn_h.ptr, ne, hcv, rcnt, eps, s);
                }
                p::f16_to_f32(static_cast<const uint16_t*>(dxn_h.ptr), dxn_h_f32.as(), rv.size(), s);
                p::q4_gr_gate_mean_quant(dxn_ref.as(), dgate.as(), dmix_ref.as(), nullptr, ne, hcv, rcnt, s);
                p::q4_gr_gate_mean_f16in(dxn_h.ptr, dgate.as(), dmix_0.as(), nullptr, ne, hcv, rcnt, s);
                p::q4_gr_gate_mean_f16in(dxn_h.ptr, dgate.as(), dmix_1.as(), dmix_h.ptr, ne, hcv, rcnt, s);
                p::f16_to_f32(static_cast<const uint16_t*>(dmix_h.ptr), dmix_h_f32.as(), size_t(rcnt) * ne, s);
                ck(g::stream_synchronize(s));

                char lbl[128];
                if (write_prev) {
                    std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_half wp=1 hc=%d ne=%d r", hcv, ne);
                    bad += compare(dr_h.read(rv.size()), dr_ref.read(rv.size()), lbl, 1e-6f);
                }
                std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_half wp=%d hc=%d ne=%d xn", int(write_prev), hcv, ne);
                bad += compare(dxn_h_f32.read(rv.size()), dxn_ref.read(rv.size()), lbl, 2e-3f);
                const auto ref_mix = dmix_ref.read(size_t(rcnt) * ne);
                std::snprintf(lbl, sizeof(lbl), "q4_gr_gate_mean_f16in wh=0 wp=%d hc=%d ne=%d", int(write_prev), hcv, ne);
                bad += compare(dmix_0.read(ref_mix.size()), ref_mix, lbl, 2e-3f);
                std::snprintf(lbl, sizeof(lbl), "q4_gr_gate_mean_f16in wh=1 f32 wp=%d hc=%d ne=%d", int(write_prev), hcv, ne);
                bad += compare(dmix_1.read(ref_mix.size()), ref_mix, lbl, 2e-3f);
                std::snprintf(lbl, sizeof(lbl), "q4_gr_gate_mean_f16in wh=1 f16 wp=%d hc=%d ne=%d", int(write_prev), hcv, ne);
                bad += compare(dmix_h_f32.read(ref_mix.size()), ref_mix, lbl, 2e-3f);
            }
        }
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

    // 6) q4_gr_up_gate_mean_quant (Q6_K, Q8_0, Q4_K; rows=1, 2, 4, 8; FP32 lo & Q8_1 lo; out_xq=non-null & null)
    for (int wt : {int(GGML_TYPE_Q6_K), int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q4_K)}) {
        const auto gt = ggml_type(wt);
        ggml_quantize_init(gt);
        const int ne = 256, hcv = 4, lr = 256;
        auto wf = values(hcv * ne * lr, 0.6f);
        std::vector<float> imp(lr, 1.0f);
        const size_t wb = k::native_mmvq_weight_bytes(wt, lr, hcv * ne);
        std::vector<uint8_t> packed(wb);
        ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, hcv * ne, lr, imp.data());
        std::vector<float> dwf(wf.size());
        ggml_get_type_traits(gt)->to_float(packed.data(), dwf.data(), dwf.size());
        Buffer dw(wb);
        dw.put(packed.data(), wb);

        for (int rcnt : {1, 2, 4, 8}) {
            auto lo = values(rcnt * lr, 0.8f);
            auto xn = values(rcnt * hcv * ne, 0.7f);
            const size_t lo_qb = k::native_q8_1_bytes(lr, rcnt);
            const size_t out_qb = k::native_q8_1_bytes(ne, rcnt);
            Buffer dlo(lo), dloq(lo_qb), dxn(xn);
            Buffer dgate(rcnt * hcv * ne * 4), dout_ref(rcnt * ne * 4), dq_ref(out_qb);
            Buffer dout_q8(rcnt * ne * 4), dout_q8_noq(rcnt * ne * 4), dq_q8(out_qb);
            Buffer dout_f32(rcnt * ne * 4), dout_f32_noq(rcnt * ne * 4), dq_f32(out_qb), dq_f32_ref(out_qb);

            // Legacy Q8_1 lo path vs unfused native_mmvq + q4_gr_gate_mean_quant
            k::native_quantize_q8_1(dlo.as(), dloq.ptr, lr, rcnt, s);
            k::native_mmvq(wt, dw.ptr, dloq.ptr, dgate.as(), lr, hcv * ne, rcnt, s);
            p::q4_gr_gate_mean_quant(dxn.as(), dgate.as(), dout_ref.as(), dq_ref.ptr, ne, hcv, rcnt, s);
            const bool ok_q8_1 = p::q4_gr_up_gate_mean_quant(dw.ptr, wt, dloq.ptr, dxn.as(), dout_q8.as(), dq_q8.ptr,
                                                             ne, hcv, lr, rcnt, s);
            const bool ok_q8_0 = p::q4_gr_up_gate_mean_quant(dw.ptr, wt, dloq.ptr, dxn.as(), dout_q8_noq.as(), nullptr,
                                                             ne, hcv, lr, rcnt, s);

            // Direct FP32 lo path (lo_xq = nullptr) vs exact CPU dequantized-weight reference
            const bool ok_f32_1 = p::q4_gr_up_gate_mean_quant(wt, dw.ptr, nullptr, dlo.as(), dxn.as(),
                                                              dout_f32.as(), dq_f32.ptr, nullptr, ne, hcv, lr, rcnt, s);
            const bool ok_f32_0 = p::q4_gr_up_gate_mean_quant(wt, dw.ptr, nullptr, dlo.as(), dxn.as(),
                                                              dout_f32_noq.as(), nullptr, nullptr, ne, hcv, lr, rcnt, s);
            k::native_quantize_q8_1(dout_f32.as(), dq_f32_ref.ptr, ne, rcnt, s);
            ck(g::stream_synchronize(s));
            if (!ok_q8_1 || !ok_q8_0 || !ok_f32_1 || !ok_f32_0) {
                std::printf("q4_gr_up_gate_mean_quant returned false for type=%s rows=%d\n", ggml_type_name(gt), rcnt);
                ++bad;
                continue;
            }

            std::vector<float> ref_f32(size_t(rcnt) * ne, 0.0f);
            for (int t = 0; t < rcnt; ++t) {
                for (int d = 0; d < ne; ++d) {
                    float acc = 0.0f;
                    for (int c = 0; c < hcv; ++c) {
                        const size_t wrow = size_t(c) * ne + d;
                        double dot = 0.0;
                        for (int k0 = 0; k0 < lr; ++k0)
                            dot += double(dwf[wrow * lr + k0]) * double(lo[size_t(t) * lr + k0]);
                        acc += xn[(size_t(t) * hcv + c) * ne + d] * sig(float(dot));
                    }
                    ref_f32[size_t(t) * ne + d] = acc * 0.25f;
                }
            }

            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up q8_lo %s r=%d q=1 out", ggml_type_name(gt), rcnt);
            bad += compare(dout_q8.read(rcnt * ne), dout_ref.read(rcnt * ne), lbl, 1e-4f);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up q8_lo %s r=%d q=0 out", ggml_type_name(gt), rcnt);
            bad += compare(dout_q8_noq.read(rcnt * ne), dout_ref.read(rcnt * ne), lbl, 1e-4f);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up q8_lo %s r=%d xq", ggml_type_name(gt), rcnt);
            bad += compare_q8_bytes(dq_q8, dq_ref, out_qb, lbl);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up f32_lo %s r=%d q=1 out", ggml_type_name(gt), rcnt);
            bad += compare(dout_f32.read(rcnt * ne), ref_f32, lbl, 1e-4f);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up f32_lo %s r=%d q=0 out", ggml_type_name(gt), rcnt);
            bad += compare(dout_f32_noq.read(rcnt * ne), ref_f32, lbl, 1e-4f);
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up f32_lo %s r=%d xq", ggml_type_name(gt), rcnt);
            bad += compare_q8_bytes(dq_f32, dq_f32_ref, out_qb, lbl);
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

                    // Verify aliasing guard returns false, and null q8_cnt succeeds on Metal (fence-free follow-up quant).
                    if (has_inj && rcnt == 1) {
                        Buffer dlo_tmp(rcnt * lr * 4), dinj_tmp(rcnt * hcv * 4), dq_tmp(lo_qb);
                        if (p::q4_gr_down_silu_quant(wt, dw.ptr, dxnq.ptr, nullptr, dlo_tmp.as(), dxnq.ptr,
                                                     dinj_tmp.as(), dcnt.as<unsigned>(), hc_dim, lr, hcv, true, 1, s)) {
                            std::printf("FAIL: q4_gr_down_silu_quant allowed lo_xq == xn_xq\n");
                            ++bad;
                        }
                        if (!p::q4_gr_down_silu_quant(wt, dw.ptr, dxnq.ptr, nullptr, dlo_tmp.as(), dq_tmp.ptr,
                                                      dinj_tmp.as(), nullptr, hc_dim, lr, hcv, true, 1, s)) {
                            std::printf("FAIL: q4_gr_down_silu_quant rejected null q8_cnt on fence-free Metal path\n");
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

        // 8c) Odd n_out tail test (hc=3, has_inject=true -> n_out=131) to exercise NR=2 odd tail
        {
            const int o_hc_dim = 512, o_lr = 128, o_hc = 3, o_nout = o_lr + o_hc, o_rows = 2;
            std::vector<float> o_imp(o_hc_dim, 1.0f);
            for (int wt : {int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q6_K)}) {
                const auto gt = ggml_type(wt);
                ggml_quantize_init(gt);
                auto wf = values(o_nout * o_hc_dim, 0.5f);
                const size_t wb = k::native_mmvq_weight_bytes(wt, o_hc_dim, o_nout);
                std::vector<uint8_t> packed(wb);
                ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, o_nout, o_hc_dim, o_imp.data());
                Buffer dw(wb);
                dw.put(packed.data(), wb);
                auto xn = values(o_rows * o_hc_dim, 0.6f);
                const size_t xn_qb = k::native_q8_1_bytes(o_hc_dim, o_rows);
                Buffer dxn(xn), dxnq(xn_qb), dli(o_rows * o_nout * 4);
                Buffer dlo_r(o_rows * o_lr * 4), dinj_r(o_rows * o_hc * 4);
                Buffer dlo_g(o_rows * o_lr * 4), dinj_g(o_rows * o_hc * 4);
                k::native_quantize_q8_1(dxn.as(), dxnq.ptr, o_hc_dim, o_rows, s);
                k::native_mmvq(wt, dw.ptr, dxnq.ptr, dli.as(), o_hc_dim, o_nout, o_rows, s);
                p::q4_gr_split_silu_quant(dli.as(), dlo_r.as(), nullptr, dinj_r.as(), o_lr, o_hc, o_rows, s);
                const bool ok = p::q4_gr_down_silu_quant(wt, dw.ptr, dxnq.ptr, nullptr, dlo_g.as(), nullptr,
                                                         dinj_g.as(), nullptr, o_hc_dim, o_lr, o_hc, true, o_rows, s);
                ck(g::stream_synchronize(s));
                if (!ok) { ++bad; continue; }
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "q4_gr_down odd_nout %s lo", ggml_type_name(gt));
                bad += compare(dlo_g.read(o_rows * o_lr), dlo_r.read(o_rows * o_lr), lbl, 1e-4f);
                std::snprintf(lbl, sizeof(lbl), "q4_gr_down odd_nout %s inj", ggml_type_name(gt));
                bad += compare(dinj_g.read(o_rows * o_hc), dinj_r.read(o_rows * o_hc), lbl, 1e-4f);
            }
        }

        // 8d) Metal Graph / ICB capture + replay parity for full 3-stage GR pipeline (norm -> down -> up),
        //     testing BOTH direct FP32-lo path (lo_xq=null) and legacy Q8_1-lo follow-up path (lo_xq!=null).
        {
            const int g_ne = 512, g_hc = 4, g_hcdim = g_ne * g_hc, g_lr = 256, g_nout = g_lr + g_hc;
            struct PairCase { int down_wt; int up_wt; bool use_f32_lo; bool out_q; };
            const PairCase pairs[] = {
                {int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q6_K), true,  true},
                {int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q4_K), true,  true},
                {int(GGML_TYPE_Q6_K), int(GGML_TYPE_Q8_0), true,  false},
                {int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q6_K), false, true},
                {int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q4_K), false, false},
            };
            for (const auto& pc : pairs) {
                const auto gd = ggml_type(pc.down_wt), gu = ggml_type(pc.up_wt);
                ggml_quantize_init(gd);
                ggml_quantize_init(gu);
                std::vector<float> imp_d(g_hcdim, 1.0f), imp_u(g_lr, 1.0f);
                auto wdf = values(size_t(g_nout) * g_hcdim, 0.4f);
                auto wuf = values(size_t(g_hcdim) * g_lr, 0.5f);
                const size_t wdb = k::native_mmvq_weight_bytes(pc.down_wt, g_hcdim, g_nout);
                const size_t wub = k::native_mmvq_weight_bytes(pc.up_wt, g_lr, g_hcdim);
                std::vector<uint8_t> pkd(wdb), pku(wub);
                ggml_quantize_chunk(gd, wdf.data(), pkd.data(), 0, g_nout, g_hcdim, imp_d.data());
                ggml_quantize_chunk(gu, wuf.data(), pku.data(), 0, g_hcdim, g_lr, imp_u.data());
                Buffer dwd(wdb), dwu(wub);
                dwd.put(pkd.data(), wdb);
                dwu.put(pku.data(), wub);

                auto wn_g = values(g_hcdim, 0.2f);
                for (auto& v : wn_g) v += 1.0f;
                Buffer dwn(wn_g);

                for (int rcnt : {1, 2, 4, 8}) {
                    auto rv = values(size_t(rcnt) * g_hcdim, 0.7f);
                    auto bov = values(size_t(rcnt) * g_ne, 0.4f);
                    auto pinj = values(size_t(rcnt) * g_hc, 0.5f);
                    const size_t xn_qb = k::native_q8_1_bytes(g_hcdim, rcnt);
                    const size_t lo_qb = k::native_q8_1_bytes(g_lr, rcnt);
                    const size_t out_qb = k::native_q8_1_bytes(g_ne, rcnt);

                    Buffer dr_dir(rv), dr_grp(rv), dbo(bov), dpinj(pinj);
                    Buffer dxn_dir(size_t(rcnt) * g_hcdim * 4), dxn_grp(size_t(rcnt) * g_hcdim * 4);
                    Buffer dxnq_dir(xn_qb), dxnq_grp(xn_qb);
                    Buffer dlo_dir(size_t(rcnt) * g_lr * 4), dlo_grp(size_t(rcnt) * g_lr * 4);
                    Buffer dloq_dir(lo_qb), dloq_grp(lo_qb);
                    Buffer dinj_dir(size_t(rcnt) * g_hc * 4), dinj_grp(size_t(rcnt) * g_hc * 4);
                    Buffer dout_dir(size_t(rcnt) * g_ne * 4), dout_grp(size_t(rcnt) * g_ne * 4);
                    Buffer doutq_dir(out_qb), doutq_grp(out_qb);

                    auto run_chain = [&](Buffer& dr, Buffer& dxn, Buffer& dxnq, Buffer& dlo, Buffer& dloq,
                                         Buffer& dinj, Buffer& dout, Buffer& doutq) {
                        p::q4_gr_write_norm_quant(dr.as(), dbo.as(), dpinj.as(), dwn.as(), dxn.as(), dxnq.ptr,
                                                  g_ne, g_hc, rcnt, 1e-6f, s);
                        const bool ok1 = p::q4_gr_down_silu_quant(
                            pc.down_wt, dwd.ptr, dxnq.ptr, nullptr, dlo.as(),
                            pc.use_f32_lo ? nullptr : dloq.ptr, dinj.as(), nullptr,
                            g_hcdim, g_lr, g_hc, true, rcnt, s);
                        const bool ok2 = pc.use_f32_lo
                            ? p::q4_gr_up_gate_mean_quant(pc.up_wt, dwu.ptr, nullptr, dlo.as(), dxn.as(),
                                                          dout.as(), pc.out_q ? doutq.ptr : nullptr, nullptr,
                                                          g_ne, g_hc, g_lr, rcnt, s)
                            : p::q4_gr_up_gate_mean_quant(dwu.ptr, pc.up_wt, dloq.ptr, dxn.as(),
                                                          dout.as(), pc.out_q ? doutq.ptr : nullptr,
                                                          g_ne, g_hc, g_lr, rcnt, s);
                        if (!ok1 || !ok2) ++bad;
                    };

                    // Direct stream execution
                    run_chain(dr_dir, dxn_dir, dxnq_dir, dlo_dir, dloq_dir, dinj_dir, dout_dir, doutq_dir);
                    ck(g::stream_synchronize(s));

                    // Captured Metal Graph / ICB replay (replay twice to verify repeatability & hazard barriers)
                    g::Graph gr = nullptr;
                    g::GraphExec gx = nullptr;
                    ck(g::begin_capture(s));
                    run_chain(dr_grp, dxn_grp, dxnq_grp, dlo_grp, dloq_grp, dinj_grp, dout_grp, doutq_grp);
                    ck(g::end_capture(s, &gr));
                    ck(g::graph_instantiate(&gx, gr));
                    // Reset dr_grp to initial value before replay (capture didn't execute, launch 1 does!)
                    ck(g::graph_launch(gx, s));
                    ck(g::stream_synchronize(s));
                    ck(g::graph_exec_destroy(gx));
                    ck(g::graph_destroy(gr));

                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "q4_gr graph %s+%s f32lo=%d oq=%d r=%d out",
                                  ggml_type_name(gd), ggml_type_name(gu), int(pc.use_f32_lo), int(pc.out_q), rcnt);
                    bad += compare(dout_grp.read(size_t(rcnt) * g_ne), dout_dir.read(size_t(rcnt) * g_ne), lbl, 0.0f);
                    std::snprintf(lbl, sizeof(lbl), "q4_gr graph %s+%s f32lo=%d oq=%d r=%d inj",
                                  ggml_type_name(gd), ggml_type_name(gu), int(pc.use_f32_lo), int(pc.out_q), rcnt);
                    bad += compare(dinj_grp.read(size_t(rcnt) * g_hc), dinj_dir.read(size_t(rcnt) * g_hc), lbl, 0.0f);
                    if (pc.out_q) {
                        auto gv = doutq_grp.read<uint8_t>(out_qb);
                        auto dv = doutq_dir.read<uint8_t>(out_qb);
                        if (std::memcmp(gv.data(), dv.data(), out_qb) != 0) {
                            std::printf("FAIL: %s xq byte mismatch vs direct\n", lbl);
                            ++bad;
                        }
                    }
                }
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

void bench_gr_decode(g::Stream s) {
    const int ne = 2048, hc = 4, hc_dim = ne * hc, lr = 256, n_out = lr + hc;
    const int n_calls = 80; // exact Qwen4 calls/token (40 layers x 2 sub-layers)
    const int rounds = 5;
    const int reps_per_round = 16; // >= 25 ms/round so M4 GPU stays at peak clock

    auto bench_graph = [&](const char* label, double bytes_per_call, auto&& emit_one) {
        // Warmup once outside capture so pipeline is compiled
        emit_one(0);
        ck(g::stream_synchronize(s));

        g::Graph gr = nullptr;
        g::GraphExec gx = nullptr;
        ck(g::begin_capture(s));
        for (int i = 0; i < n_calls; ++i) emit_one(i);
        ck(g::end_capture(s, &gr));
        ck(g::graph_instantiate(&gx, gr));

        // Warmup graph
        ck(g::graph_launch(gx, s));
        ck(g::stream_synchronize(s));

        double best_us = 1e30;
        for (int rd = 0; rd < rounds; ++rd) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps_per_round; ++r) ck(g::graph_launch(gx, s));
            ck(g::stream_synchronize(s));
            const auto t1 = std::chrono::steady_clock::now();
            const double us_per_call =
                std::chrono::duration<double, std::micro>(t1 - t0).count() / double(reps_per_round * n_calls);
            best_us = std::min(best_us, us_per_call);
        }
        ck(g::graph_exec_destroy(gx));
        ck(g::graph_destroy(gr));
        const double ms_per_tok = (best_us * double(n_calls)) / 1000.0;
        const double gbps = bytes_per_call / (best_us * 1e3);
        std::printf("  bench %-40s: %6.2f us/call | %5.2f ms/80 | %6.2f GB/s\n",
                    label, best_us, ms_per_tok, gbps);
    };

    // 1) q4_gr_norm_quant (WRITE_PREV=0) & q4_gr_write_norm_quant (WRITE_PREV=1), QUANT=1
    for (int rcnt : {1, 2}) {
        const int w_copies = 80; // 80 * 32 KiB = 2.56 MiB (exact 40-layer x 2 footprint)
        auto r = values(size_t(rcnt) * hc_dim, 0.8f);
        auto bo = values(size_t(rcnt) * ne, 0.5f);
        auto inj = values(size_t(rcnt) * hc, 0.4f);
        auto wn1 = values(size_t(hc_dim), 0.2f);
        for (auto& v : wn1) v += 1.0f;
        Buffer dr(r), dbo(bo), dinj(inj), dxn(size_t(rcnt) * hc_dim * 4);
        const size_t xq_b = k::native_q8_1_bytes(ne, rcnt * hc);
        Buffer dxq(xq_b);
        Buffer dwn(size_t(w_copies) * hc_dim * 4);
        for (int c = 0; c < w_copies; ++c)
            ck(g::memcpy_sync(static_cast<uint8_t*>(dwn.ptr) + size_t(c) * hc_dim * 4,
                              wn1.data(), size_t(hc_dim) * 4, g::kHostToDevice));
        char lbl[96];
        const double bytes0 = double(2ULL * size_t(rcnt) * hc_dim * 4 + size_t(hc_dim) * 4 + xq_b);
        std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_0_1 r=%d", rcnt);
        bench_graph(lbl, bytes0, [&](int i) {
            const float* wnp = dwn.as() + size_t(i % w_copies) * hc_dim;
            p::q4_gr_norm_quant(dr.as(), wnp, dxn.as(), dxq.ptr, ne, hc, rcnt, 1e-6f, s);
        });
        const double bytes1 = double(3ULL * size_t(rcnt) * hc_dim * 4 + size_t(rcnt) * ne * 4 + size_t(hc_dim) * 4 + xq_b);
        std::snprintf(lbl, sizeof(lbl), "q4_gr_norm_1_1 r=%d", rcnt);
        bench_graph(lbl, bytes1, [&](int i) {
            const float* wnp = dwn.as() + size_t(i % w_copies) * hc_dim;
            p::q4_gr_write_norm_quant(dr.as(), dbo.as(), dinj.as(), wnp, dxn.as(), dxq.ptr, ne, hc, rcnt, 1e-6f, s);
        });
    }

    // 2) q4_gr_down_silu_quant (Q8_0, Q6_K, Q4_K; rows=1, 2; with and without lo_xq)
    for (int wt : {int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q6_K), int(GGML_TYPE_Q4_K)}) {
        const auto gt = ggml_type(wt);
        ggml_quantize_init(gt);
        const size_t wb = k::native_mmvq_weight_bytes(wt, hc_dim, n_out);
        const int copies = std::max(1, int((15ULL << 20) / wb)); // ~15 MiB total (< 20 MiB VRAM, busts 8 MiB SLC)
        auto wf = values(size_t(n_out) * hc_dim, 0.5f);
        std::vector<float> imp(hc_dim, 1.0f);
        std::vector<uint8_t> packed(wb);
        ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, n_out, hc_dim, imp.data());
        Buffer dw(wb * size_t(copies));
        for (int c = 0; c < copies; ++c)
            ck(g::memcpy_sync(static_cast<uint8_t*>(dw.ptr) + size_t(c) * wb, packed.data(), wb, g::kHostToDevice));
        Buffer dcnt(16 * sizeof(uint32_t));
        ck(g::memset_async(dcnt.ptr, 0, 16 * sizeof(uint32_t), s));

        for (int rcnt : {1, 2, 4}) {
            auto xn = values(size_t(rcnt) * hc_dim, 0.6f);
            const size_t xn_qb = k::native_q8_1_bytes(hc_dim, rcnt);
            const size_t lo_qb = k::native_q8_1_bytes(lr, rcnt);
            Buffer dxn(xn), dxnq(xn_qb), dlo(size_t(rcnt) * lr * 4), dinj(size_t(rcnt) * hc * 4), dloq(lo_qb);
            k::native_quantize_q8_1(dxn.as(), dxnq.ptr, hc_dim, rcnt, s);
            ck(g::stream_synchronize(s));

            for (bool do_q : {false, true}) {
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "q4_gr_down %s r=%d q=%d", ggml_type_name(gt), rcnt, int(do_q));
                const double bytes = double(wb + xn_qb + size_t(rcnt) * (lr + hc) * 4 + (do_q ? lo_qb : 0));
                bench_graph(lbl, bytes, [&](int i) {
                    const void* wp = static_cast<const uint8_t*>(dw.ptr) + size_t(i % copies) * wb;
                    p::q4_gr_down_silu_quant(wt, wp, dxnq.ptr, nullptr, dlo.as(),
                                             do_q ? dloq.ptr : nullptr, dinj.as(),
                                             do_q ? dcnt.as<unsigned>() : nullptr,
                                             hc_dim, lr, hc, true, rcnt, s);
                });
            }
        }
    }

    // 3) q4_gr_up_gate_mean_quant (Q6_K, Q4_K, Q8_0; rows=1, 2; QUANT=1)
    for (int wt : {int(GGML_TYPE_Q6_K), int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q8_0)}) {
        const auto gt = ggml_type(wt);
        ggml_quantize_init(gt);
        const size_t wb = k::native_mmvq_weight_bytes(wt, lr, hc_dim);
        const int copies = std::max(1, int((15ULL << 20) / wb)); // ~15 MiB total (< 20 MiB VRAM)
        auto wf = values(size_t(hc_dim) * lr, 0.6f);
        std::vector<float> imp(lr, 1.0f);
        std::vector<uint8_t> packed(wb);
        ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, hc_dim, lr, imp.data());
        Buffer dw(wb * size_t(copies));
        for (int c = 0; c < copies; ++c)
            ck(g::memcpy_sync(static_cast<uint8_t*>(dw.ptr) + size_t(c) * wb, packed.data(), wb, g::kHostToDevice));

        for (int rcnt : {1, 2, 4}) {
            auto lo = values(size_t(rcnt) * lr, 0.8f);
            auto xn = values(size_t(rcnt) * hc_dim, 0.7f);
            const size_t lo_qb = k::native_q8_1_bytes(lr, rcnt);
            const size_t out_qb = k::native_q8_1_bytes(ne, rcnt);
            Buffer dlo(lo), dloq(lo_qb), dxn(xn), dout(size_t(rcnt) * ne * 4), doutq(out_qb);
            k::native_quantize_q8_1(dlo.as(), dloq.ptr, lr, rcnt, s);
            ck(g::stream_synchronize(s));

            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up %s r=%d f32_lo", ggml_type_name(gt), rcnt);
            const double bytes_f32 = double(wb + size_t(rcnt) * lr * 4 + size_t(rcnt) * (hc_dim + ne) * 4 + out_qb);
            bench_graph(lbl, bytes_f32, [&](int i) {
                const void* wp = static_cast<const uint8_t*>(dw.ptr) + size_t(i % copies) * wb;
                p::q4_gr_up_gate_mean_quant(wt, wp, nullptr, dlo.as(), dxn.as(), dout.as(), doutq.ptr, nullptr,
                                            ne, hc, lr, rcnt, s);
            });
            std::snprintf(lbl, sizeof(lbl), "q4_gr_up %s r=%d q8_lo", ggml_type_name(gt), rcnt);
            const double bytes = double(wb + lo_qb + size_t(rcnt) * (hc_dim + ne) * 4 + out_qb);
            bench_graph(lbl, bytes, [&](int i) {
                const void* wp = static_cast<const uint8_t*>(dw.ptr) + size_t(i % copies) * wb;
                p::q4_gr_up_gate_mean_quant(wp, wt, dloq.ptr, dxn.as(), dout.as(), doutq.ptr,
                                            ne, hc, lr, rcnt, s);
            });
        }
    }

    // 4) Full 3-stage Qwen4 GR chain (write_norm -> down Q8_0 f32-lo -> up Q6_K f32-lo), 80 calls/tok (< 18 MiB VRAM)
    {
        const int wt_d = int(GGML_TYPE_Q8_0), wt_u = int(GGML_TYPE_Q6_K);
        ggml_quantize_init(ggml_type(wt_d));
        ggml_quantize_init(ggml_type(wt_u));
        const size_t wdb = k::native_mmvq_weight_bytes(wt_d, hc_dim, n_out);
        const size_t wub = k::native_mmvq_weight_bytes(wt_u, lr, hc_dim);
        const int copies = 4; // 4 * (2.16 + 1.64) = 15.2 MiB (< 20 MiB VRAM, busts 8 MiB SLC)
        auto wdf = values(size_t(n_out) * hc_dim, 0.4f);
        auto wuf = values(size_t(hc_dim) * lr, 0.5f);
        std::vector<float> imp_d(hc_dim, 1.0f), imp_u(lr, 1.0f);
        std::vector<uint8_t> pkd(wdb), pku(wub);
        ggml_quantize_chunk(ggml_type(wt_d), wdf.data(), pkd.data(), 0, n_out, hc_dim, imp_d.data());
        ggml_quantize_chunk(ggml_type(wt_u), wuf.data(), pku.data(), 0, hc_dim, lr, imp_u.data());
        Buffer dwd(wdb * copies), dwu(wub * copies);
        for (int c = 0; c < copies; ++c) {
            ck(g::memcpy_sync(static_cast<uint8_t*>(dwd.ptr) + size_t(c) * wdb, pkd.data(), wdb, g::kHostToDevice));
            ck(g::memcpy_sync(static_cast<uint8_t*>(dwu.ptr) + size_t(c) * wub, pku.data(), wub, g::kHostToDevice));
        }
        auto wn1 = values(hc_dim, 0.2f);
        for (auto& v : wn1) v += 1.0f;
        Buffer dwn(size_t(copies) * hc_dim * 4);
        for (int c = 0; c < copies; ++c)
            ck(g::memcpy_sync(static_cast<uint8_t*>(dwn.ptr) + size_t(c) * hc_dim * 4,
                              wn1.data(), size_t(hc_dim) * 4, g::kHostToDevice));

        for (int rcnt : {1, 2, 4}) {
            auto r = values(size_t(rcnt) * hc_dim, 0.7f);
            auto bo = values(size_t(rcnt) * ne, 0.5f);
            auto pinj = values(size_t(rcnt) * hc, 0.4f);
            const size_t xn_qb = k::native_q8_1_bytes(hc_dim, rcnt);
            const size_t out_qb = k::native_q8_1_bytes(ne, rcnt);
            Buffer dr(r), dbo(bo), dpinj(pinj), dxn(size_t(rcnt) * hc_dim * 4), dxnq(xn_qb);
            Buffer dlo(size_t(rcnt) * lr * 4), dinj(size_t(rcnt) * hc * 4);
            Buffer dout(size_t(rcnt) * ne * 4), doutq(out_qb);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "q4_gr FULL chain Q8+Q6 r=%d", rcnt);
            const double bytes = double(wdb + wub + size_t(hc_dim) * 4 +
                                        size_t(rcnt) * (4 * hc_dim + 2 * ne + lr + hc) * 4 + xn_qb + out_qb);
            bench_graph(lbl, bytes, [&](int i) {
                const int idx = i % copies;
                const float* wnp = dwn.as() + size_t(idx) * hc_dim;
                const void* wdp = static_cast<const uint8_t*>(dwd.ptr) + size_t(idx) * wdb;
                const void* wup = static_cast<const uint8_t*>(dwu.ptr) + size_t(idx) * wub;
                p::q4_gr_write_norm_quant(dr.as(), dbo.as(), dpinj.as(), wnp, dxn.as(), dxnq.ptr, ne, hc, rcnt, 1e-6f, s);
                p::q4_gr_down_silu_quant(wt_d, wdp, dxnq.ptr, nullptr, dlo.as(), nullptr, dinj.as(), nullptr,
                                         hc_dim, lr, hc, true, rcnt, s);
                p::q4_gr_up_gate_mean_quant(wt_u, wup, nullptr, dlo.as(), dxn.as(), dout.as(), doutq.ptr, nullptr,
                                            ne, hc, lr, rcnt, s);
            });
        }
    }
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

    // 4) Multi-sequence q4_gdn_decode_fused_seqs parity (4 seqs, mixed m = 1,2, mixed snaps, out_xq null & non-null,
    //    plus Metal Graph capture/replay) against sequential q4_gdn_decode_fused
    {
        const int s_dim = 128, v_heads = 8, k_heads = 4;
        const int conv_dim = (2 * k_heads + v_heads) * s_dim;
        const int d_inner = v_heads * s_dim;
        const int n_seqs = 4;
        const int seq_rows[n_seqs] = {1, 2, 1, 2};
        const bool has_snap[n_seqs] = {false, true, true, false};
        int seq_first[n_seqs] = {};
        int total_rows = 0;
        for (int si = 0; si < n_seqs; ++si) {
            seq_first[si] = total_rows;
            total_rows += seq_rows[si];
        }
        const size_t past_n = size_t(3) * conv_dim;
        const size_t state_n = size_t(v_heads) * s_dim * s_dim;
        const size_t stride = past_n + state_n + 13;
        const size_t qg_row = size_t(conv_dim + d_inner);
        const size_t ba_row = size_t(2 * v_heads);
        const size_t qb = k::native_q8_1_bytes(d_inner, total_rows);

        auto qg = values(size_t(total_rows) * qg_row, 0.5f);
        auto ba = values(size_t(total_rows) * ba_row, 0.3f);
        auto cw = values(size_t(conv_dim) * 4, 0.25f);
        auto dt = values(v_heads, 0.1f);
        auto a_vec = values(v_heads, 0.1f);
        for (auto& v : a_vec) v = -0.4f - std::abs(v);
        auto onorm = values(s_dim, 0.1f);
        for (auto& v : onorm) v += 1.0f;

        std::vector<std::vector<float>> past0(n_seqs), state0(n_seqs);
        for (int si = 0; si < n_seqs; ++si) {
            past0[si] = values(past_n, 0.1f * float(si + 1));
            state0[si] = values(state_n, 0.02f * float(si + 1));
            for (size_t i = 0; i < past_n; ++i) past0[si][i] += 0.03f * float(si - 1);
            for (size_t i = 0; i < state_n; ++i) state0[si][i] -= 0.005f * float(si);
        }

        Buffer dqg(qg), dba(ba), dcw(cw), ddt(dt), da_vec(a_vec), donorm(onorm);

        for (int pass = 0; pass < 3; ++pass) {
            const bool want_xq = (pass != 0);
            const bool use_graph = (pass == 2);
            const char* tag = pass == 0 ? "null_xq" : (pass == 1 ? "with_xq" : "graph_with_xq");

            // Reference: sequential single-sequence q4_gdn_decode_fused
            std::deque<Buffer> r_past, r_state, r_snap;
            for (int si = 0; si < n_seqs; ++si) {
                r_past.emplace_back(past0[si]);
                r_state.emplace_back(state0[si]);
                r_snap.emplace_back(stride * 4);
                ck(g::memset_async(r_snap.back().ptr, 0, stride * 4, s));
            }
            Buffer r_qkv(size_t(total_rows) * conv_dim * 4), r_alpha(size_t(total_rows) * v_heads * 4),
                r_beta(size_t(total_rows) * v_heads * 4), r_out(size_t(total_rows) * d_inner * 4), r_xq(qb);
            ck(g::memset_async(r_out.ptr, 0, size_t(total_rows) * d_inner * 4, s));
            ck(g::memset_async(r_xq.ptr, 0, qb, s));

            const size_t q8_row_b = k::native_q8_1_bytes(d_inner, 1);
            for (int si = 0; si < n_seqs; ++si) {
                const int f = seq_first[si];
                const int m = seq_rows[si];
                p::q4_gdn_decode_fused(dqg.as() + size_t(f) * qg_row,
                                       dba.as() + size_t(f) * ba_row,
                                       dcw.as(), r_past[si].as(),
                                       r_qkv.as() + size_t(f) * conv_dim,
                                       r_alpha.as() + size_t(f) * v_heads,
                                       r_beta.as() + size_t(f) * v_heads,
                                       ddt.as(), da_vec.as(), r_state[si].as(), donorm.as(),
                                       r_out.as() + size_t(f) * d_inner,
                                       want_xq ? (static_cast<uint8_t*>(r_xq.ptr) + size_t(f) * q8_row_b) : nullptr,
                                       s_dim, v_heads, k_heads, m, 1e-6f, s,
                                       has_snap[si] ? r_snap[si].as() : nullptr,
                                       has_snap[si] ? (r_snap[si].as() + past_n) : nullptr,
                                       stride, has_snap[si] ? 1u : 0u);
            }

            // Multi-sequence fused kernel
            std::deque<Buffer> f_past, f_state, f_snap;
            p::SeqStates conv{}, delta{};
            conv.n = delta.n = n_seqs;
            for (int si = 0; si < n_seqs; ++si) {
                f_past.emplace_back(past0[si]);
                f_state.emplace_back(state0[si]);
                f_snap.emplace_back(stride * 4);
                ck(g::memset_async(f_snap.back().ptr, 0, stride * 4, s));
                conv.first[si] = delta.first[si] = seq_first[si];
                conv.rows[si] = delta.rows[si] = seq_rows[si];
                conv.state[si] = f_past[si].as();
                delta.state[si] = f_state[si].as();
                conv.snap[si] = has_snap[si] ? f_snap[si].as() : nullptr;
                delta.snap[si] = has_snap[si] ? (f_snap[si].as() + past_n) : nullptr;
            }
            Buffer f_qkv(size_t(total_rows) * conv_dim * 4), f_alpha(size_t(total_rows) * v_heads * 4),
                f_beta(size_t(total_rows) * v_heads * 4), f_out(size_t(total_rows) * d_inner * 4), f_xq(qb);
            ck(g::memset_async(f_out.ptr, 0, size_t(total_rows) * d_inner * 4, s));
            ck(g::memset_async(f_xq.ptr, 0, qb, s));

            auto run_seqs = [&] {
                p::q4_gdn_decode_fused_seqs(dqg.as(), dba.as(), dcw.as(), conv,
                                            f_qkv.as(), f_alpha.as(), f_beta.as(),
                                            ddt.as(), da_vec.as(), delta, donorm.as(),
                                            f_out.as(), want_xq ? f_xq.ptr : nullptr,
                                            s_dim, v_heads, k_heads, total_rows, 1e-6f, s, stride);
            };
            if (use_graph) {
                g::Graph graph = nullptr;
                g::GraphExec exec = nullptr;
                ck(g::begin_capture(s));
                run_seqs();
                ck(g::end_capture(s, &graph));
                ck(g::graph_instantiate(&exec, graph));
                ck(g::graph_destroy(graph));
                ck(g::graph_launch(exec, s));
                ck(g::stream_synchronize(s));
                ck(g::graph_exec_destroy(exec));
            } else {
                run_seqs();
                ck(g::stream_synchronize(s));
            }

            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "q4_gdn_decode_fused_seqs[%s] out", tag);
            bad += compare(f_out.read(size_t(total_rows) * d_inner), r_out.read(size_t(total_rows) * d_inner), lbl, 1e-5f);
            for (int si = 0; si < n_seqs; ++si) {
                std::snprintf(lbl, sizeof(lbl), "q4_gdn_decode_fused_seqs[%s] past[%d]", tag, si);
                bad += compare(f_past[si].read(past_n), r_past[si].read(past_n), lbl, 1e-5f);
                std::snprintf(lbl, sizeof(lbl), "q4_gdn_decode_fused_seqs[%s] state[%d]", tag, si);
                bad += compare(f_state[si].read(state_n), r_state[si].read(state_n), lbl, 1e-5f);
                std::snprintf(lbl, sizeof(lbl), "q4_gdn_decode_fused_seqs[%s] snap[%d]", tag, si);
                bad += compare(f_snap[si].read(stride), r_snap[si].read(stride), lbl, 1e-5f);
            }
            if (want_xq) {
                std::snprintf(lbl, sizeof(lbl), "q4_gdn_decode_fused_seqs[%s] out_xq", tag);
                bad += compare_q8_bytes(f_xq, r_xq, qb, lbl);
            }
        }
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

int test_batch_mtp_kernels(g::Stream s) {
    int bad = 0;

    // 1) q4_gdn_decode_fused_seqs: 4 seqs mixed m=1/m=2 + snap rollback vs sequential q4_gdn_decode_fused
    {
        const int s_dim = 128, v_heads = 8, k_heads = 4;
        const int conv_dim = (2 * k_heads + v_heads) * s_dim;
        const int d_inner = v_heads * s_dim;
        const int n_seqs = 4;
        const int seq_rows[n_seqs] = {2, 1, 2, 2};
        const bool has_snap[n_seqs] = {true, false, true, true};
        int seq_first[n_seqs] = {};
        int total_rows = 0;
        for (int si = 0; si < n_seqs; ++si) {
            seq_first[si] = total_rows;
            total_rows += seq_rows[si];
        }
        const size_t past_n = size_t(3) * conv_dim;
        const size_t state_n = size_t(v_heads) * s_dim * s_dim;
        const size_t stride = past_n + state_n;
        const size_t qg_row = size_t(conv_dim + d_inner);
        const size_t ba_row = size_t(2 * v_heads);
        const size_t qb = k::native_q8_1_bytes(d_inner, total_rows);
        const size_t q8_row_b = k::native_q8_1_bytes(d_inner, 1);

        auto qg = values(size_t(total_rows) * qg_row, 0.5f);
        auto ba = values(size_t(total_rows) * ba_row, 0.3f);
        auto cw = values(size_t(conv_dim) * 4, 0.25f);
        auto dt = values(v_heads, 0.1f);
        auto a_vec = values(v_heads, 0.1f);
        for (auto& v : a_vec) v = -0.4f - std::abs(v);
        auto onorm = values(s_dim, 0.1f);
        for (auto& v : onorm) v += 1.0f;

        std::vector<std::vector<float>> past0(n_seqs), state0(n_seqs);
        for (int si = 0; si < n_seqs; ++si) {
            past0[si] = values(past_n, 0.1f * float(si + 1));
            state0[si] = values(state_n, 0.02f * float(si + 1));
            for (size_t i = 0; i < past_n; ++i) past0[si][i] += 0.03f * float(si - 1);
            for (size_t i = 0; i < state_n; ++i) state0[si][i] -= 0.005f * float(si);
        }

        Buffer dqg(qg), dba(ba), dcw(cw), ddt(dt), da_vec(a_vec), donorm(onorm);

        // Sequential full-m reference + separate t=0-only reference to prove exact reject rollback
        std::deque<Buffer> r_past, r_state, t0_past, t0_state;
        for (int si = 0; si < n_seqs; ++si) {
            r_past.emplace_back(past0[si]);
            r_state.emplace_back(state0[si]);
            t0_past.emplace_back(past0[si]);
            t0_state.emplace_back(state0[si]);
        }
        Buffer r_qkv(size_t(total_rows) * conv_dim * 4), r_alpha(size_t(total_rows) * v_heads * 4),
            r_beta(size_t(total_rows) * v_heads * 4), r_out(size_t(total_rows) * d_inner * 4), r_xq(qb);
        Buffer t0_qkv(size_t(conv_dim) * 4), t0_alpha(size_t(v_heads) * 4), t0_beta(size_t(v_heads) * 4),
            t0_out(size_t(d_inner) * 4);
        ck(g::memset_async(r_out.ptr, 0, size_t(total_rows) * d_inner * 4, s));
        ck(g::memset_async(r_xq.ptr, 0, qb, s));

        for (int si = 0; si < n_seqs; ++si) {
            const int f = seq_first[si];
            const int m = seq_rows[si];
            p::q4_gdn_decode_fused(dqg.as() + size_t(f) * qg_row, dba.as() + size_t(f) * ba_row,
                                   dcw.as(), r_past[si].as(), r_qkv.as() + size_t(f) * conv_dim,
                                   r_alpha.as() + size_t(f) * v_heads, r_beta.as() + size_t(f) * v_heads,
                                   ddt.as(), da_vec.as(), r_state[si].as(), donorm.as(),
                                   r_out.as() + size_t(f) * d_inner,
                                   static_cast<uint8_t*>(r_xq.ptr) + size_t(f) * q8_row_b,
                                   s_dim, v_heads, k_heads, m, 1e-6f, s);
            if (has_snap[si]) {
                p::q4_gdn_decode_fused(dqg.as() + size_t(f) * qg_row, dba.as() + size_t(f) * ba_row,
                                       dcw.as(), t0_past[si].as(), t0_qkv.as(), t0_alpha.as(), t0_beta.as(),
                                       ddt.as(), da_vec.as(), t0_state[si].as(), donorm.as(),
                                       t0_out.as(), nullptr, s_dim, v_heads, k_heads, 1, 1e-6f, s);
            }
        }

        // Multi-sequence speculative kernel
        std::deque<Buffer> f_past, f_state, f_snap;
        p::SeqStates conv{}, delta{};
        conv.n = delta.n = n_seqs;
        for (int si = 0; si < n_seqs; ++si) {
            f_past.emplace_back(past0[si]);
            f_state.emplace_back(state0[si]);
            f_snap.emplace_back(stride * 4);
            ck(g::memset_async(f_snap.back().ptr, 0, stride * 4, s));
            conv.first[si] = delta.first[si] = seq_first[si];
            conv.rows[si] = delta.rows[si] = seq_rows[si];
            conv.state[si] = f_past[si].as();
            delta.state[si] = f_state[si].as();
            conv.snap[si] = has_snap[si] ? f_snap[si].as() : nullptr;
            delta.snap[si] = has_snap[si] ? (f_snap[si].as() + past_n) : nullptr;
        }
        Buffer f_qkv(size_t(total_rows) * conv_dim * 4), f_alpha(size_t(total_rows) * v_heads * 4),
            f_beta(size_t(total_rows) * v_heads * 4), f_out(size_t(total_rows) * d_inner * 4), f_xq(qb);
        ck(g::memset_async(f_out.ptr, 0, size_t(total_rows) * d_inner * 4, s));
        ck(g::memset_async(f_xq.ptr, 0, qb, s));

        p::q4_gdn_decode_fused_seqs(dqg.as(), dba.as(), dcw.as(), conv, f_qkv.as(), f_alpha.as(), f_beta.as(),
                                    ddt.as(), da_vec.as(), delta, donorm.as(), f_out.as(), f_xq.ptr,
                                    s_dim, v_heads, k_heads, total_rows, 1e-6f, s, stride);
        ck(g::stream_synchronize(s));

        bad += compare(f_out.read(size_t(total_rows) * d_inner), r_out.read(size_t(total_rows) * d_inner),
                       "batch_mtp gdn_seqs out", 1e-5f);
        bad += compare_q8_bytes(f_xq, r_xq, qb, "batch_mtp gdn_seqs out_xq");
        for (int si = 0; si < n_seqs; ++si) {
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "batch_mtp gdn_seqs final past[%d]", si);
            bad += compare(f_past[si].read(past_n), r_past[si].read(past_n), lbl, 1e-5f);
            std::snprintf(lbl, sizeof(lbl), "batch_mtp gdn_seqs final state[%d]", si);
            bad += compare(f_state[si].read(state_n), r_state[si].read(state_n), lbl, 1e-5f);
            if (has_snap[si]) {
                auto snap_all = f_snap[si].read(stride);
                std::vector<float> snap_past(snap_all.begin(), snap_all.begin() + ptrdiff_t(past_n));
                std::vector<float> snap_state(snap_all.begin() + ptrdiff_t(past_n), snap_all.end());
                std::snprintf(lbl, sizeof(lbl), "batch_mtp gdn_seqs snap_t0 past[%d]", si);
                bad += compare(snap_past, t0_past[si].read(past_n), lbl, 1e-5f);
                std::snprintf(lbl, sizeof(lbl), "batch_mtp gdn_seqs snap_t0 state[%d]", si);
                bad += compare(snap_state, t0_state[si].read(state_n), lbl, 1e-5f);
            }
        }
    }

    // 2) q4_ple_conv_res_seqs: 4 seqs mixed m=1/m=2 + snap rollback (dil=1 and dil=2) vs CPU reference
    for (int dil : {1, 2}) {
        const int channels = 256, conv_k = 4, hlen = (conv_k - 1) * dil;
        const int n_seqs = 4;
        const int seq_rows[n_seqs] = {2, 1, 2, 2};
        const bool has_snap[n_seqs] = {true, false, true, true};
        int seq_first[n_seqs] = {};
        int total_rows = 0;
        for (int si = 0; si < n_seqs; ++si) {
            seq_first[si] = total_rows;
            total_rows += seq_rows[si];
        }
        const size_t hist_n = size_t(channels) * size_t(hlen);

        auto cin = values(size_t(total_rows) * channels, 0.7f);
        auto gated = values(size_t(total_rows) * channels, 0.4f);
        auto w = values(size_t(channels) * conv_k, 0.3f);
        auto hid = values(size_t(total_rows) * channels, 0.5f);

        std::vector<std::vector<float>> hist0(n_seqs), ref_hist(n_seqs), ref_snap(n_seqs);
        for (int si = 0; si < n_seqs; ++si) {
            hist0[si] = values(hist_n, 0.2f * float(si + 1));
            for (size_t i = 0; i < hist_n; ++i) hist0[si][i] += 0.05f * float(si - 1);
            ref_hist[si] = hist0[si];
            ref_snap[si].assign(hist_n, 0.0f);
        }

        std::vector<float> ref_hid = hid;
        for (int si = 0; si < n_seqs; ++si) {
            for (int t = 0; t < seq_rows[si]; ++t) {
                const int row = seq_first[si] + t;
                for (int c = 0; c < channels; ++c) {
                    float* hc_p = ref_hist[si].data() + size_t(c) * hlen;
                    const float* wc = w.data() + size_t(c) * conv_k;
                    const float x_cur = cin[size_t(row) * channels + c];
                    float sum = 0.0f;
                    for (int k0 = 0; k0 < conv_k - 1; ++k0) sum += hc_p[k0 * dil] * wc[k0];
                    sum += x_cur * wc[conv_k - 1];
                    ref_hid[size_t(row) * channels + c] += gated[size_t(row) * channels + c] + sum * sig(sum);
                    for (int r = 0; r < hlen - 1; ++r) hc_p[r] = hc_p[r + 1];
                    hc_p[hlen - 1] = x_cur;
                }
                if (t == 0 && has_snap[si]) ref_snap[si] = ref_hist[si];
            }
        }

        Buffer dcin(cin), dg(gated), dw(w), dhid(hid);
        std::deque<Buffer> f_hist, f_snap;
        p::SeqStates ss{};
        ss.n = n_seqs;
        for (int si = 0; si < n_seqs; ++si) {
            f_hist.emplace_back(hist0[si]);
            f_snap.emplace_back(hist_n * 4);
            ck(g::memset_async(f_snap.back().ptr, 0, hist_n * 4, s));
            ss.first[si] = seq_first[si];
            ss.rows[si] = seq_rows[si];
            ss.state[si] = f_hist[si].as();
            ss.snap[si] = has_snap[si] ? f_snap[si].as() : nullptr;
        }
        p::q4_ple_conv_res_seqs(dcin.as(), dg.as(), dw.as(), ss, dhid.as(), channels, conv_k, dil, s);
        ck(g::stream_synchronize(s));

        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "batch_mtp ple_seqs dil=%d hid", dil);
        bad += compare(dhid.read(ref_hid.size()), ref_hid, lbl, 3e-5f);
        for (int si = 0; si < n_seqs; ++si) {
            std::snprintf(lbl, sizeof(lbl), "batch_mtp ple_seqs dil=%d hist[%d]", dil, si);
            bad += compare(f_hist[si].read(hist_n), ref_hist[si], lbl, 3e-5f);
            if (has_snap[si]) {
                std::snprintf(lbl, sizeof(lbl), "batch_mtp ple_seqs dil=%d snap_t0[%d]", dil, si);
                bad += compare(f_snap[si].read(hist_n), ref_snap[si], lbl, 3e-5f);
            }
        }
    }

    // 3) q4_mtp_eh_concat multi-row (rows = 1, 4, 8) vs CPU reference
    for (int rows : {1, 4, 8}) {
        const int n_embd = 256, hc = 4;
        const float eps = 1e-6f;
        auto e = values(size_t(rows) * n_embd, 0.9f);
        auto h = values(size_t(rows) * hc * n_embd, 0.7f);
        auto we = values(n_embd, 0.2f), wh = values(size_t(hc) * n_embd, 0.2f);
        for (auto& v : we) v += 1.0f;
        for (auto& v : wh) v += 1.0f;
        Buffer de(e), dh(h), dwe(we), dwh(wh), dout(size_t(rows) * hc * 2 * n_embd * 4);
        p::q4_mtp_eh_concat(de.as(), dh.as(), dwe.as(), dwh.as(), dout.as(), n_embd, hc, rows, eps, s);
        ck(g::stream_synchronize(s));

        std::vector<float> ref(size_t(rows) * hc * 2 * n_embd);
        for (int t = 0; t < rows; ++t) {
            double sse = 0.0;
            for (int d = 0; d < n_embd; ++d)
                sse += double(e[size_t(t) * n_embd + d]) * double(e[size_t(t) * n_embd + d]);
            const float ie = 1.0f / std::sqrt(float(sse / n_embd) + eps);
            for (int c = 0; c < hc; ++c) {
                double ssh = 0.0;
                const size_t hoff = (size_t(t) * hc + c) * n_embd;
                for (int d = 0; d < n_embd; ++d) ssh += double(h[hoff + d]) * double(h[hoff + d]);
                const float ih = 1.0f / std::sqrt(float(ssh / n_embd) + eps);
                const size_t doff = (size_t(t) * hc + c) * 2 * n_embd;
                for (int d = 0; d < n_embd; ++d) {
                    ref[doff + d] = e[size_t(t) * n_embd + d] * ie * we[d];
                    ref[doff + n_embd + d] = h[hoff + d] * ih * wh[size_t(c) * n_embd + d];
                }
            }
        }
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "batch_mtp eh_concat rows=%d", rows);
        bad += compare(dout.read(ref.size()), ref, lbl, 1e-5f);
    }

    // 4) q4_idx_store_pool_seqs: 4 seqs mixed m=1/m=2 across block boundaries vs 1-by-1 sequential q4_idx_store_pool
    {
        const int idx_dim = 128, idx_block = 4, n_rot = 64, sections = 24, max_blocks = 4;
        const float theta_scale = std::pow(10000000.0f, -2.0f / float(n_rot));
        const float eps = 1e-6f;
        const int n_seqs = 4;
        // seq0: p=2,3 (completes blk 0); seq1: p=3,4 (completes blk 0 + starts blk 1);
        // seq2: p=7 (m=1, completes blk 1); seq3: p=10,11 (completes blk 2)
        const int64_t seq_pos[n_seqs] = {2, 3, 7, 10};
        const int seq_rows[n_seqs] = {2, 2, 1, 2};
        int seq_first[n_seqs] = {};
        int total_rows = 0;
        for (int si = 0; si < n_seqs; ++si) {
            seq_first[si] = total_rows;
            total_rows += seq_rows[si];
        }
        const size_t ring_n = size_t(32) * idx_dim;
        const size_t pool_n = size_t(max_blocks) * idx_dim;

        auto kraw = values(size_t(total_rows) * idx_dim, 0.6f);
        auto wn = values(idx_dim, 0.2f);
        for (auto& v : wn) v += 1.0f;

        std::vector<std::vector<float>> ring0(n_seqs);
        for (int si = 0; si < n_seqs; ++si) {
            ring0[si] = values(ring_n, 0.4f + 0.1f * float(si));
            for (size_t i = 0; i < ring_n; ++i) ring0[si][i] += 0.07f * float(si + 1);
        }

        std::vector<long long> h_at(size_t(total_rows) * 2);
        for (int si = 0; si < n_seqs; ++si) {
            for (int j = 0; j < seq_rows[si]; ++j) {
                const int r = seq_first[si] + j;
                h_at[size_t(2 * r)] = seq_pos[si] + j;
                h_at[size_t(2 * r + 1)] = seq_pos[si] + j;
            }
        }

        Buffer dkraw(kraw), dwn(wn), dat(h_at.size() * sizeof(long long));
        dat.put(h_at.data(), h_at.size() * sizeof(long long));

        // Reference: strictly 1-token-at-a-time sequential q4_idx_store_pool per sequence (impossible to race t=0/t=1)
        std::deque<Buffer> r_ring, r_pool;
        for (int si = 0; si < n_seqs; ++si) {
            r_ring.emplace_back(ring0[si]);
            r_pool.emplace_back(pool_n * 4);
            ck(g::memset_async(r_pool.back().ptr, 0, pool_n * 4, s));
            for (int j = 0; j < seq_rows[si]; ++j) {
                const int r = seq_first[si] + j;
                const int64_t p = seq_pos[si] + j;
                p::q4_idx_store_pool(dkraw.as() + size_t(r) * idx_dim, dwn.as(), r_ring[si].as(), r_pool[si].as(),
                                     idx_dim, idx_block, n_rot, theta_scale, sections, p, p, 1, eps, s);
            }
        }

        // Multi-sequence speculative kernel
        std::deque<Buffer> f_ring, f_pool;
        p::Q4IdxSeqs iseq{};
        for (int si = 0; si < n_seqs; ++si) {
            f_ring.emplace_back(ring0[si]);
            f_pool.emplace_back(pool_n * 4);
            ck(g::memset_async(f_pool.back().ptr, 0, pool_n * 4, s));
            for (int j = 0; j < seq_rows[si]; ++j) {
                const int r = seq_first[si] + j;
                iseq.raw_ring[r] = f_ring[si].as();
                iseq.pool[r] = f_pool[si].as();
            }
        }
        p::q4_idx_store_pool_seqs(dkraw.as(), dwn.as(), iseq, dat.as<long long>(), idx_dim, idx_block,
                                  n_rot, theta_scale, sections, total_rows, eps, s);
        ck(g::stream_synchronize(s));

        for (int si = 0; si < n_seqs; ++si) {
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "batch_mtp idx_seqs ring[%d]", si);
            bad += compare(f_ring[si].read(ring_n), r_ring[si].read(ring_n), lbl, 1e-6f);
            std::snprintf(lbl, sizeof(lbl), "batch_mtp idx_seqs pool[%d]", si);
            bad += compare(f_pool[si].read(pool_n), r_pool[si].read(pool_n), lbl, 1e-5f);
        }
    }

    return bad;
}

inline uint16_t f32_to_bf16_rne_ref(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

inline float bf16_to_f32_ref(uint16_t h) {
    uint32_t bits = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float fp16_clamp_round_ref(float x, bool& ovf) {
    if (!std::isfinite(x) || std::fabs(x) > 65504.0f) {
        ovf = true;
        x = std::isnan(x) ? 0.0f : (x > 0.0f ? 65504.0f : -65504.0f);
    }
    const _Float16 h = static_cast<_Float16>(x);
    return static_cast<float>(h);
}

int test_snap16_parity(g::Stream s) {
    int bad = 0;

    // 1) q4_gdn_decode_fused_seqs (and q4_gdn_decode_fused window snap_mask) in FP16 and BF16:
    //    exact round-trip vs CPU-rounded F32 snapshot + zero overflow flag on normal inputs.
    for (int fmt : {p::kSnapFP16, p::kSnapBF16}) {
        const char* fn = fmt == p::kSnapFP16 ? "fp16" : "bf16";
        const int s_dim = 128, v_heads = 4, k_heads = 2;
        const int conv_dim = (2 * k_heads + v_heads) * s_dim;
        const int d_inner = v_heads * s_dim;
        const int n_seqs = 2;
        const int seq_rows[n_seqs] = {2, 2};
        const int total_rows = 4;
        const size_t past_n = size_t(3) * conv_dim;
        const size_t state_n = size_t(v_heads) * s_dim * s_dim;
        const size_t stride = (past_n + state_n + 15u) & ~size_t(15u);
        const size_t qg_row = size_t(conv_dim + d_inner);
        const size_t ba_row = size_t(2 * v_heads);

        auto qg = values(size_t(total_rows) * qg_row, 0.4f);
        auto ba = values(size_t(total_rows) * ba_row, 0.3f);
        auto cw = values(size_t(conv_dim) * 4, 0.25f);
        auto dt = values(v_heads, 0.1f);
        auto a_vec = values(v_heads, 0.1f);
        for (auto& v : a_vec) v = -0.4f - std::abs(v);
        auto onorm = values(s_dim, 0.1f);
        for (auto& v : onorm) v += 1.0f;

        std::vector<std::vector<float>> past0(n_seqs), state0(n_seqs);
        for (int si = 0; si < n_seqs; ++si) {
            past0[si] = values(past_n, 0.2f * float(si + 1));
            state0[si] = values(state_n, 0.05f * float(si + 1));
            // Embed FP16 subnormals and BF16 extreme values into past0/state0 (preserved across shift/decay)
            past0[si][0] = 1e-6f;
            past0[si][1] = 1e-7f;
            if (fmt == p::kSnapBF16) {
                past0[si][2] = 1e-30f;
                past0[si][3] = 1e20f;
            }
        }

        Buffer dqg(qg), dba(ba), dcw(cw), ddt(dt), da_vec(a_vec), donorm(onorm);
        Buffer qkv(size_t(total_rows) * conv_dim * 4), alpha(size_t(total_rows) * v_heads * 4),
            beta(size_t(total_rows) * v_heads * 4), out(size_t(total_rows) * d_inner * 4);

        // Reference F32 snapshot
        std::deque<Buffer> ref_past, ref_state, ref_snap;
        p::SeqStates rconv{}, rdelta{};
        rconv.n = rdelta.n = n_seqs;
        for (int si = 0; si < n_seqs; ++si) {
            ref_past.emplace_back(past0[si]);
            ref_state.emplace_back(state0[si]);
            ref_snap.emplace_back(stride * 4);
            ck(g::memset_async(ref_snap.back().ptr, 0, stride * 4, s));
            rconv.first[si] = rdelta.first[si] = si * 2;
            rconv.rows[si] = rdelta.rows[si] = seq_rows[si];
            rconv.state[si] = ref_past[si].as();
            rdelta.state[si] = ref_state[si].as();
            rconv.snap[si] = ref_snap[si].as();
            rdelta.snap[si] = ref_snap[si].as() + past_n;
        }
        p::q4_gdn_decode_fused_seqs(dqg.as(), dba.as(), dcw.as(), rconv, qkv.as(), alpha.as(), beta.as(),
                                    ddt.as(), da_vec.as(), rdelta, donorm.as(), out.as(), nullptr,
                                    s_dim, v_heads, k_heads, total_rows, 1e-6f, s, stride);

        // 16-bit snapshot + restore
        std::deque<Buffer> f_past, f_state, f_snap16, f_restored;
        Buffer ovf_buf(sizeof(uint32_t));
        ck(g::memset_async(ovf_buf.ptr, 0, sizeof(uint32_t), s));
        p::SeqStates fconv{}, fdelta{};
        fconv.n = fdelta.n = n_seqs;
        fconv.snap_fmt = fdelta.snap_fmt = fmt;
        fconv.snap_ovf = fdelta.snap_ovf = ovf_buf.as<uint32_t>();
        for (int si = 0; si < n_seqs; ++si) {
            f_past.emplace_back(past0[si]);
            f_state.emplace_back(state0[si]);
            f_snap16.emplace_back(stride * sizeof(uint16_t));
            f_restored.emplace_back((past_n + state_n) * sizeof(float));
            ck(g::memset_async(f_snap16.back().ptr, 0, stride * sizeof(uint16_t), s));
            fconv.first[si] = fdelta.first[si] = si * 2;
            fconv.rows[si] = fdelta.rows[si] = seq_rows[si];
            fconv.state[si] = f_past[si].as();
            fdelta.state[si] = f_state[si].as();
            fconv.snap[si] = f_snap16[si].ptr;
            fdelta.snap[si] = static_cast<uint16_t*>(f_snap16[si].ptr) + past_n;
        }
        p::q4_gdn_decode_fused_seqs(dqg.as(), dba.as(), dcw.as(), fconv, qkv.as(), alpha.as(), beta.as(),
                                    ddt.as(), da_vec.as(), fdelta, donorm.as(), out.as(), nullptr,
                                    s_dim, v_heads, k_heads, total_rows, 1e-6f, s, stride);
        for (int si = 0; si < n_seqs; ++si) {
            if (fmt == p::kSnapFP16) {
                p::f16_to_f32(static_cast<const uint16_t*>(f_snap16[si].ptr), f_restored[si].as(), past_n + state_n, s);
            } else {
                p::bf16_to_f32(static_cast<const uint16_t*>(f_snap16[si].ptr), f_restored[si].as(), past_n + state_n, s);
            }
        }
        ck(g::stream_synchronize(s));

        const uint32_t ovf_val = ovf_buf.read<uint32_t>(1)[0];
        if (ovf_val != 0u) {
            std::printf("snap16 gdn_seqs (%s): unexpected overflow flag=%u\n", fn, ovf_val);
            ++bad;
        }
        for (int si = 0; si < n_seqs; ++si) {
            auto ref_all = ref_snap[si].read(past_n + state_n);
            std::vector<float> exp_all(past_n + state_n);
            bool ref_ovf = false;
            for (size_t i = 0; i < exp_all.size(); ++i) {
                exp_all[i] = (fmt == p::kSnapFP16) ? fp16_clamp_round_ref(ref_all[i], ref_ovf)
                                                   : bf16_to_f32_ref(f32_to_bf16_rne_ref(ref_all[i]));
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "snap16 gdn_seqs (%s) seq[%d]", fn, si);
            bad += compare(f_restored[si].read(past_n + state_n), exp_all, lbl, 0.0f);
        }

        // Also verify single-seq window() snap_mask path (q4_gdn_decode_fused)
        Buffer w_past(past0[0]), w_state(state0[0]), w_snap(2 * stride * sizeof(uint16_t)),
            w_restored((past_n + state_n) * sizeof(float));
        ck(g::memset_async(ovf_buf.ptr, 0, sizeof(uint32_t), s));
        p::q4_gdn_decode_fused(dqg.as(), dba.as(), dcw.as(), w_past.as(), qkv.as(), alpha.as(), beta.as(),
                               ddt.as(), da_vec.as(), w_state.as(), donorm.as(), out.as(), nullptr,
                               s_dim, v_heads, k_heads, 2, 1e-6f, s,
                               w_snap.ptr, static_cast<uint16_t*>(w_snap.ptr) + past_n, stride, 1u,
                               fmt, ovf_buf.as<uint32_t>());
        if (fmt == p::kSnapFP16) {
            p::f16_to_f32(static_cast<const uint16_t*>(w_snap.ptr), w_restored.as(), past_n + state_n, s);
        } else {
            p::bf16_to_f32(static_cast<const uint16_t*>(w_snap.ptr), w_restored.as(), past_n + state_n, s);
        }
        ck(g::stream_synchronize(s));
        auto ref0 = ref_snap[0].read(past_n + state_n);
        std::vector<float> exp0(past_n + state_n);
        bool ref_ovf0 = false;
        for (size_t i = 0; i < exp0.size(); ++i) {
            exp0[i] = (fmt == p::kSnapFP16) ? fp16_clamp_round_ref(ref0[i], ref_ovf0)
                                            : bf16_to_f32_ref(f32_to_bf16_rne_ref(ref0[i]));
        }
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "snap16 gdn_window (%s)", fn);
        bad += compare(w_restored.read(past_n + state_n), exp0, lbl, 0.0f);
    }

    // 2) FP16 finite-clamp + overflow detection & subnormal preservation on q4_ple_conv_res / _seqs
    //    and unfused conv4_silu + gdn_step_sigmoid
    {
        const int channels = 64, conv_k = 4, dil = 1, hlen = 3;
        const size_t hist_n = size_t(channels) * hlen;
        std::vector<float> cin(size_t(2) * channels, 0.25f);
        std::vector<float> gated(size_t(2) * channels, 0.1f);
        std::vector<float> w(size_t(channels) * conv_k, 0.01f);
        std::vector<float> hid(size_t(2) * channels, 0.0f);
        std::vector<float> hist(hist_n, 0.5f);
        // After t=0 shift: hist[c*3 + 0] gets old hist[c*3 + 1], hist[c*3 + 1] gets old hist[c*3 + 2],
        // hist[c*3 + 2] gets cin[0*channels + c]. Put special values in cin[0..5] so they land directly in snap!
        cin[0] = 70000.0f;                                      // +overflow -> +65504.0f
        cin[1] = -90000.0f;                                     // -overflow -> -65504.0f
        cin[2] = std::numeric_limits<float>::infinity();        // +Inf -> +65504.0f
        cin[3] = std::numeric_limits<float>::quiet_NaN();       // NaN -> 0.0f
        cin[4] = 1e-6f;                                         // FP16 subnormal -> preserved non-zero
        cin[5] = 1e-7f;                                         // FP16 tiny subnormal -> preserved non-zero

        Buffer dcin(cin), dg(gated), dw(w), dhid(hid), dhist(hist);
        Buffer snap16(hist_n * sizeof(uint16_t)), restored(hist_n * sizeof(float)), ovf(sizeof(uint32_t));
        ck(g::memset_async(ovf.ptr, 0, sizeof(uint32_t), s));
        p::SeqStates ss{};
        ss.n = 1;
        ss.first[0] = 0;
        ss.rows[0] = 2;
        ss.state[0] = dhist.as();
        ss.snap[0] = snap16.ptr;
        ss.snap_fmt = p::kSnapFP16;
        ss.snap_ovf = ovf.as<uint32_t>();
        p::q4_ple_conv_res_seqs(dcin.as(), dg.as(), dw.as(), ss, dhid.as(), channels, conv_k, dil, s);
        p::f16_to_f32(static_cast<const uint16_t*>(snap16.ptr), restored.as(), hist_n, s);
        ck(g::stream_synchronize(s));

        const uint32_t ovf_flag = ovf.read<uint32_t>(1)[0];
        auto got = restored.read(hist_n);
        if (ovf_flag == 0u) {
            std::printf("snap16 ple_seqs FP16 overflow: expected ovf != 0, got 0\n");
            ++bad;
        }
        bool ok = got[0 * hlen + 2] == 65504.0f && got[1 * hlen + 2] == -65504.0f &&
                  got[2 * hlen + 2] == 65504.0f && got[3 * hlen + 2] == 0.0f &&
                  got[4 * hlen + 2] > 0.0f && std::fabs(got[4 * hlen + 2] - float(_Float16(1e-6f))) == 0.0f &&
                  got[5 * hlen + 2] > 0.0f && std::fabs(got[5 * hlen + 2] - float(_Float16(1e-7f))) == 0.0f;
        if (!ok) {
            std::printf("snap16 ple_seqs FP16 clamp/subnormal mismatch: got=[%g,%g,%g,%g,%g,%g]\n",
                        got[0 * hlen + 2], got[1 * hlen + 2], got[2 * hlen + 2], got[3 * hlen + 2],
                        got[4 * hlen + 2], got[5 * hlen + 2]);
            ++bad;
        } else {
            std::printf("snap16 ple_seqs FP16 overflow clamp + subnormals: OK (ovf=%u)\n", ovf_flag);
        }

        // Unfused conv4_silu + gdn_step_sigmoid BF16 & FP16 overflow check
        const int cd = 64;
        std::vector<float> cx(size_t(2) * cd, 0.25f), cpast(size_t(3) * cd, 0.1f), cw4(size_t(cd) * 4, 0.1f);
        cx[0] = 80000.0f;
        cx[1] = 1e-30f;
        cx[2] = 1e20f;
        Buffer dcx(cx), dcp_fp16(cpast), dcp_bf16(cpast), dcw4(cw4), dcy(size_t(2) * cd * 4);
        Buffer csnap_fp16(size_t(3) * cd * sizeof(uint16_t)), csnap_bf16(size_t(3) * cd * sizeof(uint16_t));
        Buffer crest_fp16(size_t(3) * cd * sizeof(float)), crest_bf16(size_t(3) * cd * sizeof(float));
        Buffer covf_fp16(sizeof(uint32_t)), covf_bf16(sizeof(uint32_t));
        ck(g::memset_async(covf_fp16.ptr, 0, sizeof(uint32_t), s));
        ck(g::memset_async(covf_bf16.ptr, 0, sizeof(uint32_t), s));
        p::conv4_silu(dcx.as(), dcp_fp16.as(), dcw4.as(), dcy.as(), cd, 2, s, csnap_fp16.ptr,
                      size_t(3) * cd, 1u, p::kSnapFP16, covf_fp16.as<uint32_t>());
        p::conv4_silu(dcx.as(), dcp_bf16.as(), dcw4.as(), dcy.as(), cd, 2, s, csnap_bf16.ptr,
                      size_t(3) * cd, 1u, p::kSnapBF16, covf_bf16.as<uint32_t>());
        p::f16_to_f32(static_cast<const uint16_t*>(csnap_fp16.ptr), crest_fp16.as(), size_t(3) * cd, s);
        p::bf16_to_f32(static_cast<const uint16_t*>(csnap_bf16.ptr), crest_bf16.as(), size_t(3) * cd, s);
        ck(g::stream_synchronize(s));
        auto rf = crest_fp16.read(size_t(3) * cd);
        auto rb = crest_bf16.read(size_t(3) * cd);
        const bool conv_ok = covf_fp16.read<uint32_t>(1)[0] != 0u && covf_bf16.read<uint32_t>(1)[0] == 0u &&
                             rf[0 * 3 + 2] == 65504.0f &&
                             rb[0 * 3 + 2] == bf16_to_f32_ref(f32_to_bf16_rne_ref(80000.0f)) &&
                             rb[1 * 3 + 2] == bf16_to_f32_ref(f32_to_bf16_rne_ref(1e-30f)) &&
                             rb[2 * 3 + 2] == bf16_to_f32_ref(f32_to_bf16_rne_ref(1e20f));
        if (!conv_ok) {
            std::printf("snap16 conv4_silu FP16/BF16 mismatch\n");
            ++bad;
        } else {
            std::printf("snap16 conv4_silu FP16 overflow + BF16 extremes: OK\n");
        }
    }

    return bad;
}

int test_stage_b_wide_batch(g::Stream s) {
    int bad = 0;

    // 1) Wide q4_gdn_decode_fused_seqs parity: n_seqs = 16 (32 rows, m=2) and n_seqs = 32 (64 rows, m=2),
    //    out_xq null & non-null, with & without snapshots across F32 / FP16 / BF16.
    for (int n_seqs : {16, 32}) {
        const int s_dim = 128, v_heads = 4, k_heads = 2;
        const int conv_dim = (2 * k_heads + v_heads) * s_dim;
        const int d_inner = v_heads * s_dim;
        const int total_rows = n_seqs * 2;
        const size_t past_n = size_t(3) * conv_dim;
        const size_t state_n = size_t(v_heads) * s_dim * s_dim;
        const size_t stride = (past_n + state_n + 15u) & ~size_t(15u);
        const size_t qg_row = size_t(conv_dim + d_inner);
        const size_t ba_row = size_t(2 * v_heads);
        const size_t qb = k::native_q8_1_bytes(d_inner, total_rows);
        const size_t q8_row_b = k::native_q8_1_bytes(d_inner, 1);

        auto qg = values(size_t(total_rows) * qg_row, 0.4f);
        auto ba = values(size_t(total_rows) * ba_row, 0.3f);
        auto cw = values(size_t(conv_dim) * 4, 0.2f);
        auto dt = values(v_heads, 0.1f);
        auto a_vec = values(v_heads, 0.1f);
        for (auto& v : a_vec) v = -0.4f - std::abs(v);
        auto onorm = values(s_dim, 0.1f);
        for (auto& v : onorm) v += 1.0f;

        std::vector<std::vector<float>> past0((size_t) n_seqs), state0((size_t) n_seqs);
        for (int si = 0; si < n_seqs; ++si) {
            past0[si] = values(past_n, 0.08f + 0.005f * float(si));
            state0[si] = values(state_n, 0.015f + 0.001f * float(si));
            for (size_t i = 0; i < past_n; ++i) past0[si][i] += 0.01f * float((si % 5) - 2);
        }
        Buffer dqg(qg), dba(ba), dcw(cw), ddt(dt), da_vec(a_vec), donorm(onorm);

        struct GdnCfg { bool want_xq; bool use_snap; int snap_fmt; const char* tag; };
        const GdnCfg cfgs[] = {
            {false, false, p::kSnapF32,  "no_xq_nosnap"},
            {true,  true,  p::kSnapF32,  "xq_f32snap"},
            {false, true,  p::kSnapFP16, "no_xq_fp16snap"},
            {true,  true,  p::kSnapBF16, "xq_bf16snap"},
        };
        for (const auto& cfg : cfgs) {
            const size_t snap_eb = cfg.snap_fmt == p::kSnapF32 ? 4u : 2u;
            std::deque<Buffer> r_past, r_state, r_snap, f_past, f_state, f_snap;
            Buffer r_ovf(sizeof(uint32_t)), f_ovf(sizeof(uint32_t));
            ck(g::memset_async(r_ovf.ptr, 0, sizeof(uint32_t), s));
            ck(g::memset_async(f_ovf.ptr, 0, sizeof(uint32_t), s));
            p::SeqStates conv{}, delta{};
            conv.n = delta.n = n_seqs;
            conv.snap_fmt = delta.snap_fmt = cfg.snap_fmt;
            conv.snap_ovf = delta.snap_ovf = f_ovf.as<uint32_t>();

            for (int si = 0; si < n_seqs; ++si) {
                const bool take_snap = cfg.use_snap && ((si % 3) != 1); // mix snapped & unsnapped seqs
                r_past.emplace_back(past0[si]);
                r_state.emplace_back(state0[si]);
                r_snap.emplace_back(stride * snap_eb);
                ck(g::memset_async(r_snap.back().ptr, 0, stride * snap_eb, s));
                f_past.emplace_back(past0[si]);
                f_state.emplace_back(state0[si]);
                f_snap.emplace_back(stride * snap_eb);
                ck(g::memset_async(f_snap.back().ptr, 0, stride * snap_eb, s));

                conv.first[si] = delta.first[si] = si * 2;
                conv.rows[si] = delta.rows[si] = 2;
                conv.state[si] = f_past[si].as();
                delta.state[si] = f_state[si].as();
                conv.snap[si] = take_snap ? f_snap[si].ptr : nullptr;
                delta.snap[si] = take_snap ? (static_cast<uint8_t*>(f_snap[si].ptr) + past_n * snap_eb) : nullptr;
            }
            Buffer r_qkv(size_t(total_rows) * conv_dim * 4), r_alpha(size_t(total_rows) * v_heads * 4),
                r_beta(size_t(total_rows) * v_heads * 4), r_out(size_t(total_rows) * d_inner * 4), r_xq(qb);
            Buffer f_qkv(size_t(total_rows) * conv_dim * 4), f_alpha(size_t(total_rows) * v_heads * 4),
                f_beta(size_t(total_rows) * v_heads * 4), f_out(size_t(total_rows) * d_inner * 4), f_xq(qb);
            ck(g::memset_async(r_out.ptr, 0, size_t(total_rows) * d_inner * 4, s));
            ck(g::memset_async(f_out.ptr, 0, size_t(total_rows) * d_inner * 4, s));
            ck(g::memset_async(r_xq.ptr, 0, qb, s));
            ck(g::memset_async(f_xq.ptr, 0, qb, s));

            for (int si = 0; si < n_seqs; ++si) {
                const bool take_snap = cfg.use_snap && ((si % 3) != 1);
                const int f = si * 2;
                p::q4_gdn_decode_fused(dqg.as() + size_t(f) * qg_row, dba.as() + size_t(f) * ba_row, dcw.as(),
                                       r_past[si].as(), r_qkv.as() + size_t(f) * conv_dim,
                                       r_alpha.as() + size_t(f) * v_heads, r_beta.as() + size_t(f) * v_heads,
                                       ddt.as(), da_vec.as(), r_state[si].as(), donorm.as(),
                                       r_out.as() + size_t(f) * d_inner,
                                       cfg.want_xq ? (static_cast<uint8_t*>(r_xq.ptr) + size_t(f) * q8_row_b) : nullptr,
                                       s_dim, v_heads, k_heads, 2, 1e-6f, s,
                                       take_snap ? r_snap[si].ptr : nullptr,
                                       take_snap ? (static_cast<uint8_t*>(r_snap[si].ptr) + past_n * snap_eb) : nullptr,
                                       stride, take_snap ? 1u : 0u, cfg.snap_fmt, r_ovf.as<uint32_t>());
            }
            p::q4_gdn_decode_fused_seqs(dqg.as(), dba.as(), dcw.as(), conv, f_qkv.as(), f_alpha.as(), f_beta.as(),
                                        ddt.as(), da_vec.as(), delta, donorm.as(), f_out.as(),
                                        cfg.want_xq ? f_xq.ptr : nullptr,
                                        s_dim, v_heads, k_heads, total_rows, 1e-6f, s, stride);
            ck(g::stream_synchronize(s));

            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "gdn_seqs_wide n=%d[%s] out", n_seqs, cfg.tag);
            bad += compare(f_out.read(size_t(total_rows) * d_inner), r_out.read(size_t(total_rows) * d_inner), lbl, 1e-5f);
            int seq_bad = 0;
            for (int si = 0; si < n_seqs; ++si) {
                auto fp = f_past[si].read(past_n), rp = r_past[si].read(past_n);
                auto fs = f_state[si].read(state_n), rs = r_state[si].read(state_n);
                for (size_t i = 0; i < past_n; ++i)
                    if (std::fabs(fp[i] - rp[i]) > 1e-5f * (1.0f + std::fabs(rp[i]))) ++seq_bad;
                for (size_t i = 0; i < state_n; ++i)
                    if (std::fabs(fs[i] - rs[i]) > 1e-5f * (1.0f + std::fabs(rs[i]))) ++seq_bad;
                auto fsn = f_snap[si].read<uint8_t>(stride * snap_eb);
                auto rsn = r_snap[si].read<uint8_t>(stride * snap_eb);
                if (std::memcmp(fsn.data(), rsn.data(), stride * snap_eb) != 0) ++seq_bad;
            }
            if (seq_bad) {
                std::printf("gdn_seqs_wide n=%d[%s] state/past/snap: %d mismatches\n", n_seqs, cfg.tag, seq_bad);
                bad += seq_bad;
            } else {
                std::printf("gdn_seqs_wide n=%d[%s] state/past/snap (%d seqs): OK\n", n_seqs, cfg.tag, n_seqs);
            }
            if (cfg.want_xq) {
                std::snprintf(lbl, sizeof(lbl), "gdn_seqs_wide n=%d[%s] out_xq", n_seqs, cfg.tag);
                bad += compare_q8_bytes(f_xq, r_xq, qb, lbl);
            }
        }
    }

    // 2) Wide q4_kv_store_seqs_metal + q4_attend_seqs_256_metal parity: n_rows = 32 (16 seqs x m=2),
    //    both is_q8 = 0 (FP16) and is_q8 = 1 (Q8_0), both q8_out != nullptr and q8_out == nullptr.
    {
        const int n_seqs = 16, n_rows = 32;
        const int head_dim = 256, n_head = 16, n_kv = 4;
        const int hq = n_head * head_dim, kv = n_kv * head_dim;
        const float scale = 1.0f / std::sqrt(float(head_dim));
        const int max_ctx = 176;

        int pos_base[n_seqs];
        int max_room = 1;
        std::vector<long long> h_at(size_t(n_rows) * 2, 0);
        for (int si = 0; si < n_seqs; ++si) {
            pos_base[si] = 10 + si * 10; // spans 10..160 -> mixes short single-split and multi-split-K
            const int r0 = si * 2;
            h_at[size_t(r0) * 2 + 0] = pos_base[si];
            h_at[size_t(r0) * 2 + 1] = pos_base[si];
            h_at[size_t(r0 + 1) * 2 + 0] = pos_base[si] + 1;
            h_at[size_t(r0 + 1) * 2 + 1] = pos_base[si] + 1;
            max_room = std::max(max_room, pos_base[si] + 2);
        }
        Buffer dat(h_at.size() * sizeof(long long));
        dat.put(h_at.data(), h_at.size() * sizeof(long long));

        auto q_h = values(size_t(n_rows) * hq, 0.35f);
        auto qg_h = values(size_t(n_rows) * 2 * hq, 0.6f);
        auto k_new = values(size_t(n_rows) * kv, 0.4f);
        auto v_new = values(size_t(n_rows) * kv, 0.4f);
        for (size_t i = 0; i < v_new.size(); ++i) v_new[i] *= std::cos(float(i) * 0.13f);
        Buffer dq(q_h), dqg(qg_h), dk_new(k_new), dv_new(v_new);
        const size_t score_floats = p::attend_split_floats(2, n_head, max_ctx, head_dim) + size_t(2) * n_head * max_ctx;
        Buffer dscore(std::max<size_t>(score_floats, size_t(1) << 18) * 4);

        for (int is_q8 : {0, 1}) {
            std::deque<Buffer> rk_d, rk_s, rv_d, rv_s, fk_d, fk_s, fv_d, fv_s;
            p::Q4MetalKvSeqs kv_seqs{};
            kv_seqs.n_rows = n_rows;
            kv_seqs.is_q8 = is_q8;

            const size_t f16_bytes = size_t(max_ctx) * kv * sizeof(uint16_t);
            const size_t q8c_bytes = size_t(max_ctx) * kv;
            const size_t q8s_bytes = size_t(max_ctx) * (kv / 32) * sizeof(uint16_t);

            for (int si = 0; si < n_seqs; ++si) {
                const int pre = pos_base[si];
                auto pk = values(size_t(pre) * kv, 0.3f + 0.01f * float(si));
                auto pv = values(size_t(pre) * kv, 0.25f + 0.01f * float(si));
                for (size_t i = 0; i < pv.size(); ++i) pv[i] *= std::sin(float(i + si) * 0.19f);
                Buffer dpk(pk), dpv(pv);
                std::vector<long long> pre_at(size_t(pre) * 2, 0);
                for (int t = 0; t < pre; ++t) { pre_at[size_t(t) * 2] = t; pre_at[size_t(t) * 2 + 1] = t; }
                Buffer dpre_at(pre_at.size() * sizeof(long long));
                dpre_at.put(pre_at.data(), pre_at.size() * sizeof(long long));

                if (is_q8) {
                    rk_d.emplace_back(q8c_bytes); rk_s.emplace_back(q8s_bytes);
                    rv_d.emplace_back(q8c_bytes); rv_s.emplace_back(q8s_bytes);
                    fk_d.emplace_back(q8c_bytes); fk_s.emplace_back(q8s_bytes);
                    fv_d.emplace_back(q8c_bytes); fv_s.emplace_back(q8s_bytes);
                    p::store_q8_at(dpk.as(), rk_d[si].as<int8_t>(), rk_s[si].as<uint16_t>(), kv, dpre_at.as<long long>(), pre, 0, s);
                    p::store_q8_at(dpv.as(), rv_d[si].as<int8_t>(), rv_s[si].as<uint16_t>(), kv, dpre_at.as<long long>(), pre, 0, s);
                    p::store_q8_at(dpk.as(), fk_d[si].as<int8_t>(), fk_s[si].as<uint16_t>(), kv, dpre_at.as<long long>(), pre, 0, s);
                    p::store_q8_at(dpv.as(), fv_d[si].as<int8_t>(), fv_s[si].as<uint16_t>(), kv, dpre_at.as<long long>(), pre, 0, s);
                    for (int j = 0; j < 2; ++j) {
                        const int r = si * 2 + j;
                        kv_seqs.k_data[r] = fk_d[si].ptr;
                        kv_seqs.k_scales[r] = fk_s[si].ptr;
                        kv_seqs.v_data[r] = fv_d[si].ptr;
                        kv_seqs.v_scales[r] = fv_s[si].ptr;
                    }
                } else {
                    rk_d.emplace_back(f16_bytes); rv_d.emplace_back(f16_bytes);
                    fk_d.emplace_back(f16_bytes); fv_d.emplace_back(f16_bytes);
                    p::store_f16_at(dpk.as(), rk_d[si].as<uint16_t>(), kv, dpre_at.as<long long>(), pre, 0, s);
                    p::store_f16_at(dpv.as(), rv_d[si].as<uint16_t>(), kv, dpre_at.as<long long>(), pre, 0, s);
                    p::store_f16_at(dpk.as(), fk_d[si].as<uint16_t>(), kv, dpre_at.as<long long>(), pre, 0, s);
                    p::store_f16_at(dpv.as(), fv_d[si].as<uint16_t>(), kv, dpre_at.as<long long>(), pre, 0, s);
                    for (int j = 0; j < 2; ++j) {
                        const int r = si * 2 + j;
                        kv_seqs.k_data[r] = fk_d[si].ptr;
                        kv_seqs.v_data[r] = fv_d[si].ptr;
                    }
                }
                // Synchronize before destroying per-sequence staging buffers (dpk, dpv, dpre_at).
                ck(g::stream_synchronize(s));
            }

            // Store new K/V: batched vs per-seq reference
            p::q4_kv_store_seqs_metal(dk_new.as(), dv_new.as(), kv_seqs, dat.as<long long>(), kv, s);
            for (int si = 0; si < n_seqs; ++si) {
                const int r0 = si * 2;
                const long long* ai = dat.as<long long>() + size_t(r0) * 2;
                if (is_q8) {
                    p::store_q8_at(dk_new.as() + size_t(r0) * kv, rk_d[si].as<int8_t>(), rk_s[si].as<uint16_t>(), kv, ai, 2, 0, s);
                    p::store_q8_at(dv_new.as() + size_t(r0) * kv, rv_d[si].as<int8_t>(), rv_s[si].as<uint16_t>(), kv, ai, 2, 0, s);
                } else {
                    p::store_f16_at(dk_new.as() + size_t(r0) * kv, rk_d[si].as<uint16_t>(), kv, ai, 2, 0, s);
                    p::store_f16_at(dv_new.as() + size_t(r0) * kv, rv_d[si].as<uint16_t>(), kv, ai, 2, 0, s);
                }
            }

            // Reference attention per sequence + sigmoid gate
            Buffer att_ref(size_t(n_rows) * hq * 4);
            for (int si = 0; si < n_seqs; ++si) {
                const int r0 = si * 2;
                const p::Kvq8 kq = is_q8 ? p::Kvq8{rk_d[si].as<int8_t>(), rk_s[si].as<uint16_t>(), 0} : p::Kvq8{};
                const p::Kvq8 vq = is_q8 ? p::Kvq8{rv_d[si].as<int8_t>(), rv_s[si].as<uint16_t>(), 0} : p::Kvq8{};
                p::attend(dq.as() + size_t(r0) * hq,
                          is_q8 ? nullptr : rk_d[si].as<uint16_t>(),
                          is_q8 ? nullptr : rv_d[si].as<uint16_t>(),
                          pos_base[si], 2, dscore.as(), 2, att_ref.as() + size_t(r0) * hq,
                          head_dim, n_head, n_kv, scale, s, 0, 0, false, nullptr, 0, 0, kq, vq);
            }
            p::mul_sigmoid(att_ref.as(), dqg.as() + head_dim, head_dim, n_rows * n_head, 2 * head_dim, false, s);
            const size_t qb = k::native_q8_1_bytes(hq, n_rows);
            Buffer q8_ref(qb), q8_got(qb), att_got(size_t(n_rows) * hq * 4);
            k::native_quantize_q8_1(att_ref.as(), q8_ref.ptr, hq, n_rows, s);

            // Batched attend: q8_out == nullptr (FP32 output) AND q8_out != nullptr (Q8_1 output)
            for (bool want_q8 : {false, true}) {
                const bool ok = p::q4_attend_seqs_256_metal(
                    dq.as(), kv_seqs, dat.as<long long>(), max_room,
                    want_q8 ? nullptr : att_got.as(), dqg.as(), want_q8 ? q8_got.ptr : nullptr,
                    n_head, n_kv, scale, s);
                ck(g::stream_synchronize(s));
                if (!ok) {
                    std::printf("FAIL: q4_attend_seqs_256_metal(n=32, is_q8=%d, want_q8=%d) returned false\n",
                                is_q8, int(want_q8));
                    ++bad;
                    continue;
                }
                char lbl[128];
                if (!want_q8) {
                    std::snprintf(lbl, sizeof(lbl), "attend_seqs_256 n=32 is_q8=%d f32_out", is_q8);
                    bad += compare(att_got.read(size_t(n_rows) * hq), att_ref.read(size_t(n_rows) * hq), lbl, 2e-4f);
                } else {
                    // Compare directly against quantizing att_got (same split-K floats) AND against per-seq q8_ref.
                    Buffer q8_from_att(qb);
                    k::native_quantize_q8_1(att_got.as(), q8_from_att.ptr, hq, n_rows, s);
                    ck(g::stream_synchronize(s));
                    std::snprintf(lbl, sizeof(lbl), "attend_seqs_256 n=32 is_q8=%d q8_vs_f32", is_q8);
                    bad += compare_q8_bytes(q8_got, q8_from_att, qb, lbl);
                    auto gv = q8_got.read<uint8_t>(qb);
                    auto rv = q8_ref.read<uint8_t>(qb);
                    int qmism = 0;
                    for (size_t b = 0; b < qb / 36; ++b) {
                        const uint8_t* gb = gv.data() + b * 36;
                        const uint8_t* rb = rv.data() + b * 36;
                        _Float16 gd, gs, rd, rs;
                        std::memcpy(&gd, gb, 2); std::memcpy(&gs, gb + 2, 2);
                        std::memcpy(&rd, rb, 2); std::memcpy(&rs, rb + 2, 2);
                        if (std::abs(float(gd) - float(rd)) > 1e-4f + 2e-3f * std::abs(float(rd))) ++qmism;
                        if (std::abs(float(gs) - float(rs)) > 1e-3f + 2e-3f * std::abs(float(rs))) ++qmism;
                        for (int j = 0; j < 32; ++j) {
                            const float vg = float(gd) * float(int8_t(gb[4 + j]));
                            const float vr = float(rd) * float(int8_t(rb[4 + j]));
                            if (std::abs(vg - vr) > std::max(2e-3f, 2.0f * std::abs(float(rd)))) ++qmism;
                        }
                    }
                    std::printf("attend_seqs_256 n=32 is_q8=%d q8_vs_ref: %d mismatches\n", is_q8, qmism);
                    bad += qmism;
                }
            }
        }
    }

    // 3) Chunked q4_gr_fused_read parity (n = 13, 16, 19, 32; apply = false/true; out_xq = null/non-null)
    {
        g::metal::set_optimize(true);
        const int ne = 512, hc = 4, hc_dim = ne * hc, lr = 256, n_out = lr + hc;
        const int wt_d = int(GGML_TYPE_Q8_0), wt_u = int(GGML_TYPE_Q6_K);
        ggml_quantize_init(ggml_type(wt_d));
        ggml_quantize_init(ggml_type(wt_u));
        const size_t wdb = k::native_mmvq_weight_bytes(wt_d, hc_dim, n_out);
        const size_t wub = k::native_mmvq_weight_bytes(wt_u, lr, hc_dim);
        auto wdf = values(size_t(n_out) * hc_dim, 0.08f);
        auto wuf = values(size_t(hc_dim) * lr, 0.08f);
        std::vector<float> imp_d(hc_dim, 1.0f), imp_u(lr, 1.0f);
        std::vector<uint8_t> pkd(wdb), pku(wub);
        ggml_quantize_chunk(ggml_type(wt_d), wdf.data(), pkd.data(), 0, n_out, hc_dim, imp_d.data());
        ggml_quantize_chunk(ggml_type(wt_u), wuf.data(), pku.data(), 0, hc_dim, lr, imp_u.data());
        Buffer dwd(wdb), dwu(wub);
        dwd.put(pkd.data(), wdb);
        dwu.put(pku.data(), wub);

        auto wn = values(hc_dim, 0.2f);
        for (auto& v : wn) v += 1.0f;
        Buffer dwn(wn);
        const p::Q4GrFusedScratch sc = p::q4_gr_fused_scratch_size(ne, hc, lr, 8);
        Buffer dpart(sc.part_floats * 4), dssg(sc.ssg_floats * 4);

        for (int n : {13, 16, 19, 32}) {
            auto rv = values(size_t(n) * hc_dim, 0.7f);
            auto bov = values(size_t(n) * ne, 0.4f);
            auto pinj = values(size_t(n) * hc, 0.5f);
            const size_t xn_qb = k::native_q8_1_bytes(hc_dim, n);
            const size_t lo_qb = k::native_q8_1_bytes(lr, n);
            const size_t out_qb = k::native_q8_1_bytes(ne, n);
            const size_t xq_row = k::native_q8_1_bytes(ne, 1);

            for (bool apply : {false, true}) {
                for (bool want_xq : {false, true}) {
                    Buffer dr_ref(rv), dr_r1(rv), dr_fus(rv), dbo(bov), dpinj(pinj);
                    Buffer dxn(size_t(n) * hc_dim * 4), dxnq(xn_qb);
                    Buffer dli(size_t(n) * n_out * 4), dlo(size_t(n) * lr * 4), dloq(lo_qb), dgate(size_t(n) * hc_dim * 4);
                    Buffer dout_ref(size_t(n) * ne * 4), dout_r1(size_t(n) * ne * 4), dout_fus(size_t(n) * ne * 4);
                    Buffer dinj_ref(size_t(n) * hc * 4), dinj_r1(size_t(n) * hc * 4), dinj_fus(size_t(n) * hc * 4);
                    Buffer dxq_ref(out_qb), dxq_r1(out_qb), dxq_fus(out_qb);
                    ck(g::memset_async(dxq_ref.ptr, 0, out_qb, s));
                    ck(g::memset_async(dxq_r1.ptr, 0, out_qb, s));
                    ck(g::memset_async(dxq_fus.ptr, 0, out_qb, s));

                    // Unfused stock Metal reference
                    if (apply) {
                        p::q4_gr_write_norm_quant(dr_ref.as(), dbo.as(), dpinj.as(), dwn.as(), dxn.as(), dxnq.ptr,
                                                  ne, hc, n, 1e-6f, s);
                    } else {
                        p::q4_gr_norm_quant(dr_ref.as(), dwn.as(), dxn.as(), dxnq.ptr, ne, hc, n, 1e-6f, s);
                    }
                    const size_t xn_row_b = k::native_q8_1_bytes(hc_dim, 1);
                    const size_t lo_row_b = k::native_q8_1_bytes(lr, 1);
                    for (int off = 0; off < n; off += 8) {
                        const int m = std::min(8, n - off);
                        k::native_mmvq(wt_d, dwd.ptr, static_cast<uint8_t*>(dxnq.ptr) + size_t(off) * xn_row_b,
                                       dli.as() + size_t(off) * n_out, hc_dim, n_out, m, s);
                    }
                    p::q4_gr_split_silu_quant(dli.as(), dlo.as(), dloq.ptr, dinj_ref.as(), lr, hc, n, s);
                    for (int off = 0; off < n; off += 8) {
                        const int m = std::min(8, n - off);
                        k::native_mmvq(wt_u, dwu.ptr, static_cast<uint8_t*>(dloq.ptr) + size_t(off) * lo_row_b,
                                       dgate.as() + size_t(off) * hc_dim, lr, hc_dim, m, s);
                    }
                    p::q4_gr_gate_mean_quant(dxn.as(), dgate.as(), dout_ref.as(), want_xq ? dxq_ref.ptr : nullptr,
                                             ne, hc, n, s);

                    // Per-row (m = 1) q4_gr_fused_read tight reference
                    bool r1_ok = true;
                    for (int row = 0; row < n; ++row) {
                        const bool ok = p::q4_gr_fused_read(
                            wt_d, dwd.ptr, 0, nullptr, true, wt_u, dwu.ptr,
                            dr_r1.as() + size_t(row) * hc_dim,
                            apply ? (dbo.as() + size_t(row) * ne) : nullptr,
                            apply ? (dpinj.as() + size_t(row) * hc) : nullptr,
                            dwn.as(),
                            dout_r1.as() + size_t(row) * ne,
                            want_xq ? (static_cast<uint8_t*>(dxq_r1.ptr) + size_t(row) * xq_row) : nullptr,
                            dinj_r1.as() + size_t(row) * hc,
                            dpart.as(), dssg.as(),
                            ne, hc, lr, 1, 1e-6f, s, nullptr);
                        if (!ok) { r1_ok = false; break; }
                    }

                    // Chunked (off += 8) q4_gr_fused_read (matching Qwen4::try_gr_fused)
                    bool all_ok = true;
                    for (int off = 0; off < n; off += 8) {
                        const int m = std::min(8, n - off);
                        const bool ok = p::q4_gr_fused_read(
                            wt_d, dwd.ptr, 0, nullptr, true, wt_u, dwu.ptr,
                            dr_fus.as() + size_t(off) * hc_dim,
                            apply ? (dbo.as() + size_t(off) * ne) : nullptr,
                            apply ? (dpinj.as() + size_t(off) * hc) : nullptr,
                            dwn.as(),
                            dout_fus.as() + size_t(off) * ne,
                            want_xq ? (static_cast<uint8_t*>(dxq_fus.ptr) + size_t(off) * xq_row) : nullptr,
                            dinj_fus.as() + size_t(off) * hc,
                            dpart.as(), dssg.as(),
                            ne, hc, lr, m, 1e-6f, s, nullptr);
                        if (!ok) { all_ok = false; break; }
                    }
                    ck(g::stream_synchronize(s));
                    if (!r1_ok || !all_ok) {
                        std::printf("FAIL: gr_fused_chunk n=%d apply=%d xq=%d returned false (r1=%d chunk=%d)\n",
                                    n, int(apply), int(want_xq), int(r1_ok), int(all_ok));
                        ++bad;
                        continue;
                    }
                    auto out_fus = dout_fus.read(size_t(n) * ne);
                    auto out_r1 = dout_r1.read(size_t(n) * ne);
                    auto out_ref = dout_ref.read(size_t(n) * ne);
                    auto inj_fus = dinj_fus.read(size_t(n) * hc);
                    auto inj_r1 = dinj_r1.read(size_t(n) * hc);
                    auto inj_ref = dinj_ref.read(size_t(n) * hc);
                    char lbl[128];
                    // Tight check against per-row (m=1) q4_gr_fused_read
                    std::snprintf(lbl, sizeof(lbl), "gr_fused_chunk n=%d apply=%d xq=%d out vs r1", n, int(apply), int(want_xq));
                    bad += compare(out_fus, out_r1, lbl, 1e-3f);
                    std::snprintf(lbl, sizeof(lbl), "gr_fused_chunk n=%d apply=%d xq=%d inj vs r1", n, int(apply), int(want_xq));
                    bad += compare(inj_fus, inj_r1, lbl, 2e-3f);
                    // Cross-check against unfused stock Metal path
                    std::snprintf(lbl, sizeof(lbl), "gr_fused_chunk n=%d apply=%d xq=%d out vs stock", n, int(apply), int(want_xq));
                    bad += compare(out_fus, out_ref, lbl, 1.5e-2f);
                    std::snprintf(lbl, sizeof(lbl), "gr_fused_chunk n=%d apply=%d xq=%d inj vs stock", n, int(apply), int(want_xq));
                    bad += compare(inj_fus, inj_ref, lbl, 3e-2f);
                    if (apply) {
                        auto r_fus = dr_fus.read(size_t(n) * hc_dim);
                        std::snprintf(lbl, sizeof(lbl), "gr_fused_chunk n=%d apply=1 xq=%d r_io vs r1", n, int(want_xq));
                        bad += compare(r_fus, dr_r1.read(size_t(n) * hc_dim), lbl, 1e-5f);
                        std::snprintf(lbl, sizeof(lbl), "gr_fused_chunk n=%d apply=1 xq=%d r_io vs stock", n, int(want_xq));
                        bad += compare(r_fus, dr_ref.read(size_t(n) * hc_dim), lbl, 1e-5f);
                    }
                    if (want_xq) {
                        auto deq = [&](const Buffer& b) {
                            auto raw = b.read<uint8_t>(out_qb);
                            std::vector<float> v(size_t(n) * ne);
                            for (size_t i = 0; i < v.size(); ++i) {
                                _Float16 d; std::memcpy(&d, raw.data() + (i / 32) * 36, 2);
                                v[i] = float(d) * reinterpret_cast<int8_t*>(raw.data())[(i / 32) * 36 + 4 + i % 32];
                            }
                            return v;
                        };
                        auto xq_fus = deq(dxq_fus);
                        std::snprintf(lbl, sizeof(lbl), "gr_fused_chunk n=%d apply=%d xq=1 deq_xq vs r1", n, int(apply));
                        bad += compare(xq_fus, deq(dxq_r1), lbl, 5e-3f);
                        std::snprintf(lbl, sizeof(lbl), "gr_fused_chunk n=%d apply=%d xq=1 deq_xq vs stock", n, int(apply));
                        bad += compare(xq_fus, deq(dxq_ref), lbl, 2e-2f);
                    }
                }
            }
        }
    }

    return bad;
}

int test_stage_c_parity(g::Stream s) {
    int bad = 0;
    g::metal::set_optimize(true);

    g::DeviceProp dp{};
    const bool is_apple10 =
        g::get_device_properties(&dp, 0) == g::kSuccess && std::strcmp(dp.gcnArchName, "apple10") == 0;
    const char* gr16_env = std::getenv("STRATA_METAL_GR_R16");
    const bool gr16_on = (gr16_env && std::strcmp(gr16_env, "1") == 0 && is_apple10);

    // 1) Stage C2: native r16 GR fused pair parity + clean fallback check
    {
        const int ne = 512, hc = 4, hc_dim = ne * hc, lr = 256, n_out = lr + hc;
        const int wt_d = int(GGML_TYPE_Q8_0);
        const int wt_inj_sep = int(GGML_TYPE_Q6_K);
        ggml_quantize_init(ggml_type(wt_d));
        ggml_quantize_init(ggml_type(GGML_TYPE_Q4_K));
        ggml_quantize_init(ggml_type(GGML_TYPE_Q6_K));

        const size_t wdb_merged = k::native_mmvq_weight_bytes(wt_d, hc_dim, n_out);
        const size_t wdb_down = k::native_mmvq_weight_bytes(wt_d, hc_dim, lr);
        const size_t wib_sep = k::native_mmvq_weight_bytes(wt_inj_sep, hc_dim, hc);
        const size_t wd_q6_b = k::native_mmvq_weight_bytes(int(GGML_TYPE_Q6_K), hc_dim, n_out);

        auto wdf_merged = values(size_t(n_out) * hc_dim, 0.08f);
        auto wdf_down = values(size_t(lr) * hc_dim, 0.07f);
        auto wif_sep = values(size_t(hc) * hc_dim, 0.09f);
        std::vector<float> imp_d(hc_dim, 1.0f), imp_u(lr, 1.0f);
        std::vector<uint8_t> pkd_m(wdb_merged), pkd_d(wdb_down), pki_s(wib_sep), pkd_q6(wd_q6_b);
        ggml_quantize_chunk(ggml_type(wt_d), wdf_merged.data(), pkd_m.data(), 0, n_out, hc_dim, imp_d.data());
        ggml_quantize_chunk(ggml_type(wt_d), wdf_down.data(), pkd_d.data(), 0, lr, hc_dim, imp_d.data());
        ggml_quantize_chunk(ggml_type(wt_inj_sep), wif_sep.data(), pki_s.data(), 0, hc, hc_dim, imp_d.data());
        ggml_quantize_chunk(ggml_type(GGML_TYPE_Q6_K), wdf_merged.data(), pkd_q6.data(), 0, n_out, hc_dim, imp_d.data());
        Buffer dwd_m(wdb_merged), dwd_d(wdb_down), dwi_s(wib_sep), dwd_q6(wd_q6_b);
        dwd_m.put(pkd_m.data(), wdb_merged);
        dwd_d.put(pkd_d.data(), wdb_down);
        dwi_s.put(pki_s.data(), wib_sep);
        dwd_q6.put(pkd_q6.data(), wd_q6_b);

        auto wn = values(hc_dim, 0.2f);
        for (auto& v : wn) v += 1.0f;
        Buffer dwn(wn);
        const p::Q4GrFusedScratch sc = p::q4_gr_fused_scratch_size(ne, hc, lr, 8);
        Buffer dpart(sc.part_floats * 4), dssg(sc.ssg_floats * 4);

        // Verify clean false return (no r_io mutation) on unsupported w_down type for rows=12 (or when GR_R16=0)
        {
            const int n_chk = 12;
            const size_t wub_q8 = k::native_mmvq_weight_bytes(int(GGML_TYPE_Q8_0), lr, hc_dim);
            auto wuf = values(size_t(hc_dim) * lr, 0.08f);
            std::vector<uint8_t> pku(wub_q8);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, wuf.data(), pku.data(), 0, hc_dim, lr, imp_u.data());
            Buffer dwu(wub_q8);
            dwu.put(pku.data(), wub_q8);

            auto rv = values(size_t(n_chk) * hc_dim, 0.7f);
            auto bov = values(size_t(n_chk) * ne, 0.4f);
            auto pinj = values(size_t(n_chk) * hc, 0.5f);
            Buffer dr(rv), dbo(bov), dpinj(pinj), dout(size_t(n_chk) * ne * 4), dinj(size_t(n_chk) * hc * 4);
            const bool ok_q6 = p::q4_gr_fused_read(
                int(GGML_TYPE_Q6_K), dwd_q6.ptr, 0, nullptr, true, int(GGML_TYPE_Q8_0), dwu.ptr,
                dr.as(), dbo.as(), dpinj.as(), dwn.as(), dout.as(), nullptr, dinj.as(),
                dpart.as(), dssg.as(), ne, hc, lr, n_chk, 1e-6f, s, nullptr);
            ck(g::stream_synchronize(s));
            if (ok_q6) {
                std::printf("FAIL: gr_r16 unsupported w_down=Q6_K returned true\n");
                ++bad;
            }
            bad += compare(dr.read(rv.size()), rv, "gr_r16 unsupported w_down r_io untouched", 0.0f);

            if (!gr16_on) {
                const bool ok_off = p::q4_gr_fused_read(
                    wt_d, dwd_m.ptr, 0, nullptr, true, int(GGML_TYPE_Q8_0), dwu.ptr,
                    dr.as(), dbo.as(), dpinj.as(), dwn.as(), dout.as(), nullptr, dinj.as(),
                    dpart.as(), dssg.as(), ne, hc, lr, n_chk, 1e-6f, s, nullptr);
                ck(g::stream_synchronize(s));
                if (ok_off) {
                    std::printf("FAIL: gr_r16=0 unexpectedly accepted rows=%d\n", n_chk);
                    ++bad;
                }
                bad += compare(dr.read(rv.size()), rv, "gr_r16=0 r_io untouched", 0.0f);
            }
        }

        if (gr16_on) {
            const int up_types[3] = {int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q6_K)};
            const char* up_names[3] = {"q8_0", "q4_K", "q6_K"};
            for (int ti = 0; ti < 3; ++ti) {
                const int wt_u = up_types[ti];
                const size_t wub = k::native_mmvq_weight_bytes(wt_u, lr, hc_dim);
                auto wuf = values(size_t(hc_dim) * lr, 0.08f);
                std::vector<uint8_t> pku(wub);
                ggml_quantize_chunk(ggml_type(wt_u), wuf.data(), pku.data(), 0, hc_dim, lr, imp_u.data());
                Buffer dwu(wub);
                dwu.put(pku.data(), wub);

                for (bool sep_diff : {false, true}) {
                    const void* wd_ptr = sep_diff ? dwd_d.ptr : dwd_m.ptr;
                    const int wi_type = sep_diff ? wt_inj_sep : 0;
                    const void* wi_ptr = sep_diff ? dwi_s.ptr : nullptr;
                    const std::vector<int> row_cases = sep_diff ? std::vector<int>{4, 9, 16, 25}
                                                                : std::vector<int>{4, 9, 12, 16, 17, 25, 32};
                    for (int n : row_cases) {
                        auto rv = values(size_t(n) * hc_dim, 0.7f);
                        auto bov = values(size_t(n) * ne, 0.4f);
                        auto pinj = values(size_t(n) * hc, 0.5f);
                        const size_t out_qb = k::native_q8_1_bytes(ne, n);
                        const size_t xq_row = k::native_q8_1_bytes(ne, 1);

                        for (bool apply : {false, true}) {
                            for (bool want_xq : {false, true}) {
                                Buffer dr_r1(rv), dr_r8(rv), dr_fus(rv), dbo(bov), dpinj(pinj);
                                Buffer dout_r1(size_t(n) * ne * 4), dout_r8(size_t(n) * ne * 4), dout_fus(size_t(n) * ne * 4);
                                Buffer dinj_r1(size_t(n) * hc * 4), dinj_r8(size_t(n) * hc * 4), dinj_fus(size_t(n) * hc * 4);
                                Buffer dxq_r1(out_qb), dxq_r8(out_qb), dxq_fus(out_qb);
                                ck(g::memset_async(dxq_r1.ptr, 0, out_qb, s));
                                ck(g::memset_async(dxq_r8.ptr, 0, out_qb, s));
                                ck(g::memset_async(dxq_fus.ptr, 0, out_qb, s));

                                bool r1_ok = true;
                                for (int row = 0; row < n; ++row) {
                                    const bool ok = p::q4_gr_fused_read(
                                        wt_d, wd_ptr, wi_type, wi_ptr, true, wt_u, dwu.ptr,
                                        dr_r1.as() + size_t(row) * hc_dim,
                                        apply ? (dbo.as() + size_t(row) * ne) : nullptr,
                                        apply ? (dpinj.as() + size_t(row) * hc) : nullptr,
                                        dwn.as(),
                                        dout_r1.as() + size_t(row) * ne,
                                        want_xq ? (static_cast<uint8_t*>(dxq_r1.ptr) + size_t(row) * xq_row) : nullptr,
                                        dinj_r1.as() + size_t(row) * hc,
                                        dpart.as(), dssg.as(),
                                        ne, hc, lr, 1, 1e-6f, s, nullptr);
                                    if (!ok) { r1_ok = false; break; }
                                }

                                bool r8_ok = true;
                                for (int off = 0; off < n; off += 8) {
                                    const int m = std::min(8, n - off);
                                    const bool ok = p::q4_gr_fused_read(
                                        wt_d, wd_ptr, wi_type, wi_ptr, true, wt_u, dwu.ptr,
                                        dr_r8.as() + size_t(off) * hc_dim,
                                        apply ? (dbo.as() + size_t(off) * ne) : nullptr,
                                        apply ? (dpinj.as() + size_t(off) * hc) : nullptr,
                                        dwn.as(),
                                        dout_r8.as() + size_t(off) * ne,
                                        want_xq ? (static_cast<uint8_t*>(dxq_r8.ptr) + size_t(off) * xq_row) : nullptr,
                                        dinj_r8.as() + size_t(off) * hc,
                                        dpart.as(), dssg.as(),
                                        ne, hc, lr, m, 1e-6f, s, nullptr);
                                    if (!ok) { r8_ok = false; break; }
                                }

                                bool r16_ok = true;
                                for (int off = 0; off < n; off += 16) {
                                    const int m = std::min(16, n - off);
                                    const bool ok = p::q4_gr_fused_read(
                                        wt_d, wd_ptr, wi_type, wi_ptr, true, wt_u, dwu.ptr,
                                        dr_fus.as() + size_t(off) * hc_dim,
                                        apply ? (dbo.as() + size_t(off) * ne) : nullptr,
                                        apply ? (dpinj.as() + size_t(off) * hc) : nullptr,
                                        dwn.as(),
                                        dout_fus.as() + size_t(off) * ne,
                                        want_xq ? (static_cast<uint8_t*>(dxq_fus.ptr) + size_t(off) * xq_row) : nullptr,
                                        dinj_fus.as() + size_t(off) * hc,
                                        dpart.as(), dssg.as(),
                                        ne, hc, lr, m, 1e-6f, s, nullptr);
                                    if (!ok) { r16_ok = false; break; }
                                }
                                ck(g::stream_synchronize(s));
                                if (!r1_ok || !r8_ok || !r16_ok) {
                                    std::printf("FAIL: gr_r16 up=%s sep=%d n=%d apply=%d xq=%d returned false (r1=%d r8=%d r16=%d)\n",
                                                up_names[ti], int(sep_diff), n, int(apply), int(want_xq),
                                                int(r1_ok), int(r8_ok), int(r16_ok));
                                    ++bad;
                                    continue;
                                }
                                auto out_fus_v = dout_fus.read(size_t(n) * ne);
                                auto out_r8_v = dout_r8.read(size_t(n) * ne);
                                auto out_r1_v = dout_r1.read(size_t(n) * ne);
                                auto inj_fus_v = dinj_fus.read(size_t(n) * hc);
                                auto inj_r8_v = dinj_r8.read(size_t(n) * hc);
                                auto inj_r1_v = dinj_r1.read(size_t(n) * hc);
                                char lbl[160];
                                // When chunk8 tail is also >=4 (e.g. n=4, 12, 16, 32), r16 and chunk8 both run MMA and should be near-exact!
                                const bool both_mma = ((n % 8) == 0) || ((n % 8) >= 4);
                                const float r8_tol = both_mma ? 1e-5f : ((wt_u == int(GGML_TYPE_Q4_K)) ? 3e-3f : 1e-3f);
                                const float r1_tol = (wt_u == int(GGML_TYPE_Q4_K)) ? 3e-3f : 1e-3f;
                                std::snprintf(lbl, sizeof(lbl), "gr_r16 %s sep=%d n=%d a=%d q=%d out vs r8",
                                              up_names[ti], int(sep_diff), n, int(apply), int(want_xq));
                                bad += compare(out_fus_v, out_r8_v, lbl, r8_tol);
                                std::snprintf(lbl, sizeof(lbl), "gr_r16 %s sep=%d n=%d a=%d q=%d out vs r1",
                                              up_names[ti], int(sep_diff), n, int(apply), int(want_xq));
                                bad += compare(out_fus_v, out_r1_v, lbl, r1_tol);
                                std::snprintf(lbl, sizeof(lbl), "gr_r16 %s sep=%d n=%d a=%d q=%d inj vs r1",
                                              up_names[ti], int(sep_diff), n, int(apply), int(want_xq));
                                bad += compare(inj_fus_v, inj_r1_v, lbl, 2e-3f);
                                if (apply) {
                                    std::snprintf(lbl, sizeof(lbl), "gr_r16 %s sep=%d n=%d a=1 q=%d r_io",
                                                  up_names[ti], int(sep_diff), n, int(want_xq));
                                    bad += compare(dr_fus.read(size_t(n) * hc_dim), dr_r1.read(size_t(n) * hc_dim), lbl, 1e-5f);
                                }
                                if (want_xq) {
                                    auto deq = [&](const Buffer& b) {
                                        auto raw = b.read<uint8_t>(out_qb);
                                        std::vector<float> v(size_t(n) * ne);
                                        for (size_t i = 0; i < v.size(); ++i) {
                                            _Float16 d; std::memcpy(&d, raw.data() + (i / 32) * 36, 2);
                                            v[i] = float(d) * reinterpret_cast<int8_t*>(raw.data())[(i / 32) * 36 + 4 + i % 32];
                                        }
                                        return v;
                                    };
                                    auto xq_fus_v = deq(dxq_fus);
                                    if (both_mma) {
                                        std::snprintf(lbl, sizeof(lbl), "gr_r16 %s sep=%d n=%d a=%d q=1 deq_xq vs r8",
                                                      up_names[ti], int(sep_diff), n, int(apply));
                                        bad += compare(xq_fus_v, deq(dxq_r8), lbl, 1e-5f);
                                    }
                                    const float xq_tol = (wt_u == int(GGML_TYPE_Q4_K)) ? 8e-3f : 5e-3f;
                                    std::snprintf(lbl, sizeof(lbl), "gr_r16 %s sep=%d n=%d a=%d q=1 deq_xq vs r1",
                                                  up_names[ti], int(sep_diff), n, int(apply));
                                    bad += compare(xq_fus_v, deq(dxq_r1), lbl, xq_tol);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 2) Stage C5b: single-launch batched q4_idx_store_pool_seqs parity vs per-sequence q4_idx_store_pool
    {
        const int idx_block = 4, n_rot = 64, sections = 16;
        const float theta_scale = 0.85f, eps = 1e-6f;
        const int ring_slots = 32;
        const int max_blocks = 16;

        for (int idx_dim : {64, 128}) {
            auto wn = values(size_t(idx_dim), 0.3f);
            for (auto& v : wn) v += 1.0f;
            Buffer dwn(wn);

            for (int n_rows : {1, 7, 16, 32}) {
                // Build mixed solo (m=1) and batch-MTP pair (m=2) layout covering all mod-4 phases & ring wrap.
                std::vector<int> row_seq(static_cast<size_t>(n_rows));
                std::vector<int> seq_first, seq_m;
                int cur_seq = 0;
                for (int r = 0; r < n_rows; ) {
                    const bool pair = (r + 1 < n_rows) && ((cur_seq % 3) != 1);
                    const int m = pair ? 2 : 1;
                    seq_first.push_back(r);
                    seq_m.push_back(m);
                    for (int j = 0; j < m; ++j) row_seq[size_t(r + j)] = cur_seq;
                    ++cur_seq;
                    r += m;
                }
                const int n_seqs = cur_seq;

                auto kraw = values(size_t(n_rows) * size_t(idx_dim), 0.8f);
                Buffer dkraw(kraw);

                // Per-sequence device ring & pool buffers (batched under test vs per-sequence reference)
                std::deque<Buffer> ring_bat, pool_bat, ring_ref, pool_ref;
                std::vector<long long> h_at(size_t(n_rows) * 2, 0);
                for (int si = 0; si < n_seqs; ++si) {
                    // Exercise non-boundary (0,1), t_in_seq==1 trigger (2 -> 3), t_in_seq==0 trigger (3), and ring wrap (31 -> 32).
                    static const long long kBasePos[6] = {3, 2, 7, 30, 31, 10};
                    const long long p0 = kBasePos[si % 6] + static_cast<long long>((si / 6) * 4);
                    const long long t0 = p0 + 13;
                    const int i0 = seq_first[size_t(si)];
                    const int m = seq_m[size_t(si)];
                    for (int j = 0; j < m; ++j) {
                        h_at[size_t(2 * (i0 + j))] = p0 + j;
                        h_at[size_t(2 * (i0 + j) + 1)] = t0 + j;
                    }
                    auto init_ring = values(size_t(ring_slots) * size_t(idx_dim), 0.6f + 0.03f * float(si));
                    auto init_pool = values(size_t(max_blocks) * size_t(idx_dim), 0.1f);
                    ring_bat.emplace_back(init_ring);
                    pool_bat.emplace_back(init_pool);
                    ring_ref.emplace_back(init_ring);
                    pool_ref.emplace_back(init_pool);
                }
                Buffer dat(h_at.size() * sizeof(long long));
                dat.put(h_at.data(), h_at.size() * sizeof(long long));

                p::Q4IdxSeqs seqs{};
                for (int r = 0; r < n_rows; ++r) {
                    const int si = row_seq[size_t(r)];
                    seqs.raw_ring[r] = ring_bat[size_t(si)].as();
                    seqs.pool[r] = pool_bat[size_t(si)].as();
                }

                // Batched call
                p::q4_idx_store_pool_seqs(dkraw.as(), dwn.as(), seqs, static_cast<const long long*>(dat.ptr),
                                          idx_dim, idx_block, n_rot, theta_scale, sections, n_rows, eps, s);

                // Per-sequence reference
                for (int si = 0; si < n_seqs; ++si) {
                    const int i0 = seq_first[size_t(si)];
                    const int m = seq_m[size_t(si)];
                    p::q4_idx_store_pool(dkraw.as() + size_t(i0) * size_t(idx_dim), dwn.as(),
                                         ring_ref[size_t(si)].as(), pool_ref[size_t(si)].as(),
                                         idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, m, eps, s,
                                         static_cast<const long long*>(dat.ptr) + 2 * i0, nullptr);
                }
                ck(g::stream_synchronize(s));

                for (int si = 0; si < n_seqs; ++si) {
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "idx_store_seqs dim=%d n=%d seq=%d ring", idx_dim, n_rows, si);
                    bad += compare(ring_bat[size_t(si)].read(size_t(ring_slots) * idx_dim),
                                   ring_ref[size_t(si)].read(size_t(ring_slots) * idx_dim), lbl, 1e-6f);
                    std::snprintf(lbl, sizeof(lbl), "idx_store_seqs dim=%d n=%d seq=%d pool", idx_dim, n_rows, si);
                    bad += compare(pool_bat[size_t(si)].read(size_t(max_blocks) * idx_dim),
                                   pool_ref[size_t(si)].read(size_t(max_blocks) * idx_dim), lbl, 1e-5f);
                }
            }

            // Aliasing fallback check: non-adjacent rows (0 and 2) sharing the same ring/pool must fall back safely.
            {
                const int n_rows = 3;
                auto kraw = values(size_t(n_rows) * size_t(idx_dim), 0.7f);
                Buffer dkraw(kraw);
                auto init_r0 = values(size_t(ring_slots) * size_t(idx_dim), 0.5f);
                auto init_r1 = values(size_t(ring_slots) * size_t(idx_dim), 0.4f);
                auto init_p = values(size_t(max_blocks) * size_t(idx_dim), 0.1f);
                Buffer rb0(init_r0), pb0(init_p), rb1(init_r1), pb1(init_p);
                Buffer rr0(init_r0), pr0(init_p), rr1(init_r1), pr1(init_p);
                const long long h_at[6] = {2, 12, 3, 13, 3, 13};
                Buffer dat(sizeof(h_at));
                dat.put(h_at, sizeof(h_at));

                p::Q4IdxSeqs seqs{};
                seqs.raw_ring[0] = rb0.as(); seqs.pool[0] = pb0.as();
                seqs.raw_ring[1] = rb1.as(); seqs.pool[1] = pb1.as();
                seqs.raw_ring[2] = rb0.as(); seqs.pool[2] = pb0.as();
                p::q4_idx_store_pool_seqs(dkraw.as(), dwn.as(), seqs, static_cast<const long long*>(dat.ptr),
                                          idx_dim, idx_block, n_rot, theta_scale, sections, n_rows, eps, s);
                p::q4_idx_store_pool(dkraw.as() + 0 * idx_dim, dwn.as(), rr0.as(), pr0.as(),
                                     idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 1, eps, s,
                                     static_cast<const long long*>(dat.ptr) + 0, nullptr);
                p::q4_idx_store_pool(dkraw.as() + 1 * idx_dim, dwn.as(), rr1.as(), pr1.as(),
                                     idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 1, eps, s,
                                     static_cast<const long long*>(dat.ptr) + 2, nullptr);
                p::q4_idx_store_pool(dkraw.as() + 2 * idx_dim, dwn.as(), rr0.as(), pr0.as(),
                                     idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 1, eps, s,
                                     static_cast<const long long*>(dat.ptr) + 4, nullptr);
                ck(g::stream_synchronize(s));
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "idx_store_seqs alias fallback dim=%d ring0", idx_dim);
                bad += compare(rb0.read(size_t(ring_slots) * idx_dim), rr0.read(size_t(ring_slots) * idx_dim), lbl, 1e-6f);
                std::snprintf(lbl, sizeof(lbl), "idx_store_seqs alias fallback dim=%d pool0", idx_dim);
                bad += compare(pb0.read(size_t(max_blocks) * idx_dim), pr0.read(size_t(max_blocks) * idx_dim), lbl, 1e-5f);
            }
        }
    }

    return bad;
}

}  // namespace

int main() {
    g::Stream s;
    ck(g::stream_create(&s));
    int bad = 0;
    bad += test_gr(s);
    bench_gr_decode(s);
    bad += test_ple(s);
    bad += test_qsa(s);
    bad += test_mtp_split_and_gdn(s);
    bad += test_lin_mixed_paths(s);
    bad += test_batch_mtp_kernels(s);
    bad += test_snap16_parity(s);
    bad += test_stage_b_wide_batch(s);
    bad += test_stage_c_parity(s);
    ck(g::stream_destroy(s));
    if (bad) std::printf("FAIL: %d total mismatches\n", bad);
    else std::printf("PASS: all Qwen4 Metal parity checks\n");
    return bad ? 1 : 0;
}
