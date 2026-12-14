// metal/poly_tests/qwen4_gr_fused_metal_test.cpp - Comprehensive Metal parity, guard, and graph capture tests
// for opt-in fused 2-kernel HC/GR read (q4_gr_fused_read, STRATA_METAL_GR_FUSED=1).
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
#include <random>
#include <vector>

namespace p = strata::poly;
namespace k = strata::kernels;

namespace {

inline double sig64(double x) { return 1.0 / (1.0 + std::exp(-x)); }

struct WeightMat {
    int type = 0;
    std::vector<uint8_t> raw;
    std::vector<float> fp32;  // exact dequantized [n_out, n_in]
};

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

WeightMat make_weight(int w_type, int n_in, int n_out, std::mt19937& rng, float scale = 0.08f) {
    WeightMat w;
    w.type = w_type;
    const size_t total = size_t(n_out) * size_t(n_in);
    auto src = rand_vec(total, rng, scale);
    w.fp32.resize(total);

    if (w_type == int(GGML_TYPE_BF16)) {
        w.raw.resize(total * 2);
        uint16_t* dst = reinterpret_cast<uint16_t*>(w.raw.data());
        for (size_t i = 0; i < total; ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &src[i], 4);
            // round-to-nearest-even to bf16
            u += 0x7FFFu + ((u >> 16) & 1u);
            dst[i] = uint16_t(u >> 16);
            uint32_t back = uint32_t(dst[i]) << 16;
            std::memcpy(&w.fp32[i], &back, 4);
        }
        return w;
    }
    if (w_type == int(GGML_TYPE_F16)) {
        w.raw.resize(total * 2);
        uint16_t* dst = reinterpret_cast<uint16_t*>(w.raw.data());
        for (size_t i = 0; i < total; ++i) {
            dst[i] = ggml_fp32_to_fp16(src[i]);
            w.fp32[i] = ggml_fp16_to_fp32(dst[i]);
        }
        return w;
    }

    const auto gt = ggml_type(w_type);
    ggml_quantize_init(gt);
    const size_t wb = k::native_mmvq_weight_bytes(w_type, n_in, n_out);
    w.raw.resize(wb);
    std::vector<float> imp(size_t(n_in), 1.0f);
    ggml_quantize_chunk(gt, src.data(), w.raw.data(), 0, n_out, n_in, imp.data());
    ggml_get_type_traits(gt)->to_float(w.raw.data(), w.fp32.data(), total);
    return w;
}

const char* wt_name(int w_type) {
    if (w_type == int(GGML_TYPE_Q4_K)) return "Q4_K";
    if (w_type == int(GGML_TYPE_Q8_0)) return "Q8_0";
    if (w_type == int(GGML_TYPE_Q6_K)) return "Q6_K";
    if (w_type == int(GGML_TYPE_BF16)) return "BF16";
    if (w_type == int(GGML_TYPE_F16)) return "F16";
    return "UNKNOWN";
}

// Independent FP64 CPU reference for the full Gated Residual read (+ optional deferred residual write).
void run_fp64_ref(const std::vector<float>& r0, const std::vector<float>& bo, const std::vector<float>& prev_inj,
                  const std::vector<float>& wnorm, const std::vector<float>& w_down, const std::vector<float>& w_inj,
                  const std::vector<float>& w_up, bool apply, bool has_inject, bool separate_inj,
                  int n_embd, int hc, int hc_lr, int rows, float eps,
                  std::vector<float>& r_ref, std::vector<float>& inj_ref, std::vector<float>& mix_ref) {
    const int hc_dim = hc * n_embd;
    r_ref = r0;
    inj_ref.assign(size_t(rows) * size_t(hc), 0.0f);
    mix_ref.assign(size_t(rows) * size_t(n_embd), 0.0f);

    std::vector<double> xn(static_cast<size_t>(hc_dim));
    std::vector<double> lo(static_cast<size_t>(hc_lr));

    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < hc; ++c) {
            const double gw = apply ? (2.0 * sig64(double(prev_inj[size_t(t) * hc + c]) / double(hc))) : 0.0;
            const size_t off = (size_t(t) * hc + c) * size_t(n_embd);
            double ss = 0.0;
            for (int d = 0; d < n_embd; ++d) {
                double rv = double(r0[off + d]);
                if (apply) {
                    rv = std::fma(double(bo[size_t(t) * n_embd + d]), gw, rv);
                    r_ref[off + d] = float(rv);
                }
                ss += rv * rv;
            }
            const double rs = 1.0 / std::sqrt(ss / double(n_embd) + double(eps));
            for (int d = 0; d < n_embd; ++d) {
                const double rv = apply ? double(r_ref[off + d]) : double(r0[off + d]);
                xn[size_t(c) * n_embd + d] = rv * rs * double(wnorm[size_t(c) * n_embd + d]);
            }
        }

        for (int r = 0; r < hc_lr; ++r) {
            double dot = 0.0;
            const float* wr = w_down.data() + size_t(r) * size_t(hc_dim);
            for (int i = 0; i < hc_dim; ++i) dot += double(wr[i]) * xn[size_t(i)];
            const double v = dot / double(hc);
            lo[size_t(r)] = v * sig64(v);
        }

        if (has_inject) {
            for (int j = 0; j < hc; ++j) {
                double dot = 0.0;
                const float* wr = separate_inj
                                      ? (w_inj.data() + size_t(j) * size_t(hc_dim))
                                      : (w_down.data() + size_t(hc_lr + j) * size_t(hc_dim));
                for (int i = 0; i < hc_dim; ++i) dot += double(wr[i]) * xn[size_t(i)];
                inj_ref[size_t(t) * hc + j] = float(dot);
            }
        }

        for (int d = 0; d < n_embd; ++d) {
            double acc = 0.0;
            for (int c = 0; c < hc; ++c) {
                const float* wu = w_up.data() + (size_t(c) * size_t(n_embd) + size_t(d)) * size_t(hc_lr);
                double g = 0.0;
                for (int r = 0; r < hc_lr; ++r) g += double(wu[r]) * lo[size_t(r)];
                acc += xn[size_t(c) * n_embd + d] * sig64(g);
            }
            mix_ref[size_t(t) * n_embd + d] = float(acc / double(hc));
        }
    }
}

// Verify dequantized Q8_1 blocks of out_xq against both out_mixed (GPU) and ref_mixed (FP64 CPU),
// and byte-compare against native_quantize_q8_1(out_mixed).
int check_out_xq(const Buffer& d_xq, const Buffer& d_xq_ref, const std::vector<float>& got_mixed,
                 const std::vector<float>& ref_mixed, int n_embd, int rows, const char* label,
                 float cpu_rel_tol = 5e-4f) {
    const size_t qb = k::native_q8_1_bytes(n_embd, rows);
    auto gv = d_xq.read<uint8_t>(qb);
    auto rv = d_xq_ref.read<uint8_t>(qb);
    int bad = 0;
    const size_t nblk = qb / 36;
    float max_deq_err = 0.0f;
    for (size_t b = 0; b < nblk; ++b) {
        const uint8_t* gp = gv.data() + b * 36;
        const uint8_t* rp = rv.data() + b * 36;
        uint16_t gd_h, gs_h, rd_h, rs_h;
        std::memcpy(&gd_h, gp, 2);
        std::memcpy(&gs_h, gp + 2, 2);
        std::memcpy(&rd_h, rp, 2);
        std::memcpy(&rs_h, rp + 2, 2);
        const float gd = ggml_fp16_to_fp32(gd_h), gs = ggml_fp16_to_fp32(gs_h);
        const float rd = ggml_fp16_to_fp32(rd_h), rs = ggml_fp16_to_fp32(rs_h);
        if (!std::isfinite(gd) || !std::isfinite(gs)) ++bad;
        if (std::abs(gd - rd) > 1e-4f + 2e-3f * std::abs(rd)) ++bad;
        if (std::abs(gs - rs) > 1e-3f + 2e-3f * std::abs(rs)) ++bad;
        double blk_sum = 0.0;
        for (int j = 0; j < 32; ++j) {
            const int gq = int(int8_t(gp[4 + j]));
            const int rq = int(int8_t(rp[4 + j]));
            if (std::abs(gq - rq) > 1) ++bad;
            const size_t idx = b * 32 + size_t(j);
            const float deq = gd * float(gq);
            blk_sum += double(got_mixed[idx]);
            const float err_gpu = std::abs(deq - got_mixed[idx]);
            const float err_cpu = std::abs(deq - ref_mixed[idx]);
            max_deq_err = std::max(max_deq_err, err_cpu);
            const float tol_gpu = 0.6f * std::abs(gd) + 5e-4f * (1.0f + std::abs(got_mixed[idx]));
            const float tol_cpu = 0.6f * std::abs(gd) + cpu_rel_tol * (1.0f + std::abs(ref_mixed[idx]));
            if (err_gpu > tol_gpu || err_cpu > tol_cpu) ++bad;
        }
        if (std::abs(gs - float(blk_sum)) > 2e-3f * (1.0f + std::abs(float(blk_sum)))) ++bad;
    }
    if (bad) {
        std::printf("FAIL %s xq: %d issues across %zu blocks (max deq err=%g)\n", label, bad, nblk, max_deq_err);
    }
    return bad;
}

struct CaseSpec {
    int down_wt;
    int inj_wt;  // ignored if !separate_inj
    int up_wt;
    bool separate_inj;
    bool has_inject;
    bool out_inj_nonnull;
    bool apply;
    bool quant_out;
    int n_embd;
    int rows;
};

int run_case(const CaseSpec& cs, std::mt19937& rng, g::Stream s, bool check_stock) {
    const int hc = 4, hc_lr = 256;
    const int hc_dim = hc * cs.n_embd;
    const float eps = 1e-6f;
    const int down_rows = (cs.has_inject && !cs.separate_inj) ? (hc_lr + hc) : hc_lr;

    auto wd = make_weight(cs.down_wt, hc_dim, down_rows, rng);
    WeightMat wi;
    if (cs.has_inject && cs.separate_inj) {
        wi = make_weight(cs.inj_wt, hc_dim, hc, rng);
    }
    auto wu = make_weight(cs.up_wt, hc_lr, hc_dim, rng);

    auto r0 = rand_vec(size_t(cs.rows) * hc_dim, rng, 0.8f);
    auto bo = rand_vec(size_t(cs.rows) * cs.n_embd, rng, 0.5f);
    auto prev_inj = rand_vec(size_t(cs.rows) * hc, rng, 1.2f);
    auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
    for (float& v : wn) v += 1.0f;

    std::vector<float> r_ref, inj_ref, mix_ref;
    run_fp64_ref(r0, bo, prev_inj, wn, wd.fp32, wi.fp32, wu.fp32,
                 cs.apply, cs.has_inject, cs.separate_inj,
                 cs.n_embd, hc, hc_lr, cs.rows, eps, r_ref, inj_ref, mix_ref);

    const auto sc = p::q4_gr_fused_scratch_size(cs.n_embd, hc, hc_lr, std::max(cs.rows, 4));
    Buffer dwd(wd.raw.size()), dwu(wu.raw.size());
    dwd.put(wd.raw.data(), wd.raw.size());
    dwu.put(wu.raw.data(), wu.raw.size());
    Buffer dwi(std::max<size_t>(wi.raw.size(), 64));
    if (!wi.raw.empty()) dwi.put(wi.raw.data(), wi.raw.size());

    Buffer dr(r0), dbo(bo), dpinj(prev_inj), dwn(wn);
    Buffer dmix(size_t(cs.rows) * cs.n_embd * 4);
    Buffer dinj(size_t(cs.rows) * hc * 4);
    const size_t xq_b = k::native_q8_1_bytes(cs.n_embd, cs.rows);
    Buffer dxq(xq_b), dxq_ref(xq_b);
    Buffer dpart(sc.part_floats * 4), dssg(sc.ssg_floats * 4);

    // Poison scratch & outputs to ensure zero stale reads or uninitialized lanes
    ck(g::memset_async(dmix.ptr, 0xA5, size_t(cs.rows) * cs.n_embd * 4, s));
    ck(g::memset_async(dinj.ptr, 0x5A, size_t(cs.rows) * hc * 4, s));
    ck(g::memset_async(dxq.ptr, 0x3C, xq_b, s));
    ck(g::memset_async(dpart.ptr, 0x7F, sc.part_floats * 4, s));
    ck(g::memset_async(dssg.ptr, 0x7F, sc.ssg_floats * 4, s));

    const bool ok = p::q4_gr_fused_read(
        cs.down_wt, dwd.ptr,
        (cs.has_inject && cs.separate_inj) ? cs.inj_wt : 0,
        (cs.has_inject && cs.separate_inj) ? dwi.ptr : nullptr,
        cs.has_inject,
        cs.up_wt, dwu.ptr,
        dr.as(),
        cs.apply ? dbo.as() : nullptr,
        cs.apply ? dpinj.as() : nullptr,
        dwn.as(),
        dmix.as(),
        cs.quant_out ? dxq.ptr : nullptr,
        (cs.has_inject && cs.out_inj_nonnull) ? dinj.as() : nullptr,
        dpart.as(),
        dssg.as(),
        cs.n_embd, hc, hc_lr, cs.rows, eps, s);
    if (cs.quant_out && ok) {
        k::native_quantize_q8_1(dmix.as(), dxq_ref.ptr, cs.n_embd, cs.rows, s);
    }
    ck(g::stream_synchronize(s));

    char lbl[192];
    std::snprintf(lbl, sizeof(lbl), "fused d=%s%s%s u=%s ne=%d r=%d a=%d q=%d inj=%d/%d",
                  wt_name(cs.down_wt),
                  cs.separate_inj ? "+" : "",
                  cs.separate_inj ? wt_name(cs.inj_wt) : "",
                  wt_name(cs.up_wt), cs.n_embd, cs.rows, int(cs.apply), int(cs.quant_out),
                  int(cs.has_inject), int(cs.out_inj_nonnull));

    int bad = 0;
    if (!ok) {
        std::printf("FAIL %s: q4_gr_fused_read returned false unexpectedly\n", lbl);
        return 1;
    }

    auto got_r = dr.read(r_ref.size());
    auto got_mix = dmix.read(mix_ref.size());
    bad += compare(got_r, r_ref, (std::string(lbl) + " [r_io vs fp64]").c_str(), 1e-5f);
    bad += compare(got_mix, mix_ref, (std::string(lbl) + " [mixed vs fp64]").c_str(), 2e-4f);
    if (cs.has_inject && cs.out_inj_nonnull) {
        auto got_inj = dinj.read(inj_ref.size());
        bad += compare(got_inj, inj_ref, (std::string(lbl) + " [inj vs fp64]").c_str(), 2e-3f);
    }
    if (cs.quant_out) {
        bad += check_out_xq(dxq, dxq_ref, got_mix, mix_ref, cs.n_embd, cs.rows, lbl);
    }

    // Also cross-check against stock Metal pipeline when weights are quantized (Q4_K/Q8_0/Q6_K) & merged or !has_inject
    const bool stock_q_down = (cs.down_wt == int(GGML_TYPE_Q4_K) || cs.down_wt == int(GGML_TYPE_Q8_0) ||
                               cs.down_wt == int(GGML_TYPE_Q6_K));
    const bool stock_q_up = (cs.up_wt == int(GGML_TYPE_Q4_K) || cs.up_wt == int(GGML_TYPE_Q8_0) ||
                             cs.up_wt == int(GGML_TYPE_Q6_K));
    if (check_stock && stock_q_down && stock_q_up && !cs.separate_inj && (!cs.has_inject || cs.out_inj_nonnull)) {
        Buffer dr_st(r0), dxn_st(size_t(cs.rows) * hc_dim * 4);
        Buffer dxnq_st(k::native_q8_1_bytes(hc_dim, cs.rows));
        Buffer dlo_st(size_t(cs.rows) * hc_lr * 4);
        Buffer dinj_st(size_t(cs.rows) * hc * 4);
        Buffer dmix_st(size_t(cs.rows) * cs.n_embd * 4);
        Buffer dxq_st(xq_b);
        if (cs.apply) {
            p::q4_gr_write_norm_quant(dr_st.as(), dbo.as(), dpinj.as(), dwn.as(), dxn_st.as(), dxnq_st.ptr,
                                      cs.n_embd, hc, cs.rows, eps, s);
        } else {
            p::q4_gr_norm_quant(dr_st.as(), dwn.as(), dxn_st.as(), dxnq_st.ptr,
                                cs.n_embd, hc, cs.rows, eps, s);
        }
        const bool ok_d = p::q4_gr_down_silu_quant(
            cs.down_wt, dwd.ptr, dxnq_st.ptr, nullptr, dlo_st.as(), nullptr,
            cs.has_inject ? dinj_st.as() : nullptr, nullptr, hc_dim, hc_lr, hc, cs.has_inject, cs.rows, s);
        const bool ok_u = p::q4_gr_up_gate_mean_quant(
            cs.up_wt, dwu.ptr, nullptr, dlo_st.as(), dxn_st.as(), dmix_st.as(),
            cs.quant_out ? dxq_st.ptr : nullptr, nullptr, cs.n_embd, hc, hc_lr, cs.rows, s);
        ck(g::stream_synchronize(s));
        if (!ok_d || !ok_u) {
            std::printf("FAIL %s: stock Metal path returned false\n", lbl);
            ++bad;
        } else {
            // r_io must match stock tightly; mixed/inj differ only by stock's Q8_1 quantization of xn (~1e-2)
            bad += compare(got_r, dr_st.read(r_ref.size()), (std::string(lbl) + " [r_io vs stock]").c_str(), 1e-5f);
            bad += compare(got_mix, dmix_st.read(mix_ref.size()), (std::string(lbl) + " [mixed vs stock]").c_str(), 1.5e-2f);
            if (cs.has_inject) {
                const float inj_tol = 3e-2f * std::max(1.0f, std::sqrt(float(cs.n_embd) / 512.0f));
                bad += compare(dinj.read(inj_ref.size()), dinj_st.read(inj_ref.size()),
                               (std::string(lbl) + " [inj vs stock]").c_str(), inj_tol);
            }
        }
    }

    return bad;
}

int test_guards(g::Stream s) {
    int bad = 0;
    const int n_embd = 256, hc = 4, hc_lr = 256;
    const auto sc = p::q4_gr_fused_scratch_size(n_embd, hc, hc_lr, 4);
    const auto sc8 = p::q4_gr_fused_scratch_size(n_embd, hc, hc_lr, 8);
    if (sc.part_floats != 4u * 260u * 4u || sc.ssg_floats != 16u ||
        sc8.part_floats != 4u * 260u * 4u || sc8.ssg_floats != 16u) {
        std::printf("FAIL scratch_size: got part=%zu ssg=%zu (r8: %zu %zu)\n",
                    sc.part_floats, sc.ssg_floats, sc8.part_floats, sc8.ssg_floats);
        ++bad;
    }
    if (p::q4_gr_fused_scratch_size(256, 4, 256, 9).part_floats != 0 ||
        p::q4_gr_fused_scratch_size(256, 2, 256, 4).part_floats != 0 ||
        p::q4_gr_fused_scratch_size(256, 4, 128, 4).part_floats != 0 ||
        p::q4_gr_fused_scratch_size(30, 4, 256, 4).part_floats != 0) {
        std::printf("FAIL scratch_size invalid-shape guard\n");
        ++bad;
    }

    Buffer wd(65536), wi(4096), wu(65536), r(65536), bo(16384), pinj(256), wn(16384);
    Buffer mix(16384), xq(4096), oinj(256), part(sc.part_floats * 4), ssg(sc.ssg_floats * 4);

    auto expect_false = [&](const char* what, bool res) {
        if (res) {
            std::printf("FAIL guard '%s': expected false, got true\n", what);
            ++bad;
        }
    };

    // Row bounds
    expect_false("rows=0", p::q4_gr_fused_read(12, wd.ptr, 0, nullptr, true, 12, wu.ptr,
                                               r.as(), nullptr, nullptr, wn.as(), mix.as(), nullptr, oinj.as(),
                                               part.as(), ssg.as(), 256, 4, 256, 0, 1e-6f, s));
    expect_false("rows=9", p::q4_gr_fused_read(12, wd.ptr, 0, nullptr, true, 12, wu.ptr,
                                               r.as(), nullptr, nullptr, wn.as(), mix.as(), nullptr, oinj.as(),
                                               part.as(), ssg.as(), 256, 4, 256, 9, 1e-6f, s));
    // Geometry bounds
    expect_false("hc=2", p::q4_gr_fused_read(8, wd.ptr, 0, nullptr, true, 8, wu.ptr,
                                             r.as(), nullptr, nullptr, wn.as(), mix.as(), nullptr, oinj.as(),
                                             part.as(), ssg.as(), 256, 2, 256, 1, 1e-6f, s));
    expect_false("hc_lr=128", p::q4_gr_fused_read(8, wd.ptr, 0, nullptr, true, 8, wu.ptr,
                                                  r.as(), nullptr, nullptr, wn.as(), mix.as(), nullptr, oinj.as(),
                                                  part.as(), ssg.as(), 256, 4, 128, 1, 1e-6f, s));
    expect_false("n_embd=30", p::q4_gr_fused_read(8, wd.ptr, 0, nullptr, true, 8, wu.ptr,
                                                  r.as(), nullptr, nullptr, wn.as(), mix.as(), nullptr, oinj.as(),
                                                  part.as(), ssg.as(), 30, 4, 256, 1, 1e-6f, s));
    // Q4_K / Q6_K require n_embd % 256 == 0
    expect_false("Q4_K ne=288", p::q4_gr_fused_read(12, wd.ptr, 0, nullptr, true, 12, wu.ptr,
                                                    r.as(), nullptr, nullptr, wn.as(), mix.as(), nullptr, oinj.as(),
                                                    part.as(), ssg.as(), 288, 4, 256, 1, 1e-6f, s));
    expect_false("Q6_K ne=288", p::q4_gr_fused_read(14, wd.ptr, 0, nullptr, true, 14, wu.ptr,
                                                    r.as(), nullptr, nullptr, wn.as(), mix.as(), nullptr, oinj.as(),
                                                    part.as(), ssg.as(), 288, 4, 256, 1, 1e-6f, s));
    expect_false("sep Q4_K inj ne=288", p::q4_gr_fused_read(8, wd.ptr, 12, wi.ptr, true, 8, wu.ptr,
                                                            r.as(), nullptr, nullptr, wn.as(), mix.as(), nullptr, oinj.as(),
                                                            part.as(), ssg.as(), 288, 4, 256, 1, 1e-6f, s));
    // Unsupported types
    expect_false("down F32", p::q4_gr_fused_read(0, wd.ptr, 0, nullptr, true, 12, wu.ptr,
                                                 r.as(), nullptr, nullptr, wn.as(), mix.as(), nullptr, oinj.as(),
                                                 part.as(), ssg.as(), 256, 4, 256, 1, 1e-6f, s));
    expect_false("up Q4_0", p::q4_gr_fused_read(12, wd.ptr, 0, nullptr, true, 2, wu.ptr,
                                                r.as(), nullptr, nullptr, wn.as(), mix.as(), nullptr, oinj.as(),
                                                part.as(), ssg.as(), 256, 4, 256, 1, 1e-6f, s));
    expect_false("sep inj F32", p::q4_gr_fused_read(12, wd.ptr, 0, wi.ptr, true, 12, wu.ptr,
                                                    r.as(), nullptr, nullptr, wn.as(), mix.as(), nullptr, oinj.as(),
                                                    part.as(), ssg.as(), 256, 4, 256, 1, 1e-6f, s));
    // Partial apply args
    expect_false("bo!=null pinj==null", p::q4_gr_fused_read(12, wd.ptr, 0, nullptr, true, 12, wu.ptr,
                                                            r.as(), bo.as(), nullptr, wn.as(), mix.as(), nullptr, oinj.as(),
                                                            part.as(), ssg.as(), 256, 4, 256, 1, 1e-6f, s));
    // Aliasing guards
    expect_false("out_inj == prev_inject", p::q4_gr_fused_read(12, wd.ptr, 0, nullptr, true, 12, wu.ptr,
                                                               r.as(), bo.as(), pinj.as(), wn.as(), mix.as(), nullptr, pinj.as(),
                                                               part.as(), ssg.as(), 256, 4, 256, 1, 1e-6f, s));
    expect_false("part == ssg", p::q4_gr_fused_read(12, wd.ptr, 0, nullptr, true, 12, wu.ptr,
                                                    r.as(), nullptr, nullptr, wn.as(), mix.as(), nullptr, oinj.as(),
                                                    part.as(), part.as(), 256, 4, 256, 1, 1e-6f, s));
    expect_false("out_mixed == r_io", p::q4_gr_fused_read(12, wd.ptr, 0, nullptr, true, 12, wu.ptr,
                                                          r.as(), nullptr, nullptr, wn.as(), r.as(), nullptr, oinj.as(),
                                                          part.as(), ssg.as(), 256, 4, 256, 1, 1e-6f, s));
    // Threadgroup memory limit guard (1 * 16384 * 2 + 64 > 32768; ne=4096 now dynamically chunks at max_chunk=3)
    expect_false("tg_bytes > 32KiB (ne=16384 r=1)", p::q4_gr_fused_read(12, wd.ptr, 0, nullptr, true, 12, wu.ptr,
                                                                        r.as(), nullptr, nullptr, wn.as(), mix.as(), nullptr, oinj.as(),
                                                                        part.as(), ssg.as(), 16384, 4, 256, 1, 1e-6f, s));

    std::printf("guards: %d failures\n", bad);
    return bad;
}

// Capture a multi-step alternating gr_read + gr_read_after_write chain (mirroring Qwen4 layer_head / layer_tail)
// into a Metal Graph / ICB and verify 0.0f bit-exact replay vs direct stream execution.
int test_graph_capture(std::mt19937& rng, g::Stream s) {
    int bad = 0;
    const int n_embd = 512, hc = 4, hc_lr = 256, hc_dim = hc * n_embd, n_out = hc_lr + hc;
    const float eps = 1e-6f;
    const auto sc = p::q4_gr_fused_scratch_size(n_embd, hc, hc_lr, 4);

    struct Pair { int d_wt; int u_wt; bool q; };
    const Pair pairs[] = {
        {int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q4_K), true},
        {int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q6_K), true},
        {int(GGML_TYPE_BF16), int(GGML_TYPE_F16),  false},
    };

    for (const auto& pr : pairs) {
        auto wd0 = make_weight(pr.d_wt, hc_dim, n_out, rng);
        auto wu0 = make_weight(pr.u_wt, hc_lr, hc_dim, rng);
        auto wd1 = make_weight(pr.d_wt, hc_dim, n_out, rng);
        auto wu1 = make_weight(pr.u_wt, hc_lr, hc_dim, rng);
        auto wn0 = rand_vec(hc_dim, rng, 0.2f);
        auto wn1 = rand_vec(hc_dim, rng, 0.2f);
        for (float& v : wn0) v += 1.0f;
        for (float& v : wn1) v += 1.0f;

        Buffer dwd0(wd0.raw.size()), dwu0(wu0.raw.size()), dwd1(wd1.raw.size()), dwu1(wu1.raw.size());
        dwd0.put(wd0.raw.data(), wd0.raw.size());
        dwu0.put(wu0.raw.data(), wu0.raw.size());
        dwd1.put(wd1.raw.data(), wd1.raw.size());
        dwu1.put(wu1.raw.data(), wu1.raw.size());
        Buffer dwn0(wn0), dwn1(wn1);

        for (int rows : {1, 2, 4, 5, 8}) {
            auto r0 = rand_vec(size_t(rows) * hc_dim, rng, 0.7f);
            auto ao = rand_vec(size_t(rows) * n_embd, rng, 0.4f);
            auto fo = rand_vec(size_t(rows) * n_embd, rng, 0.4f);
            const size_t xq_b = k::native_q8_1_bytes(n_embd, rows);

            Buffer dr_dir(r0), dr_grp(r0), dao(ao), dfo(fo);
            Buffer dmix_dir(size_t(rows) * n_embd * 4), dmix_grp(size_t(rows) * n_embd * 4);
            Buffer dxq_dir(xq_b), dxq_grp(xq_b);
            Buffer dinj_a_dir(size_t(rows) * hc * 4), dinj_f_dir(size_t(rows) * hc * 4);
            Buffer dinj_a_grp(size_t(rows) * hc * 4), dinj_f_grp(size_t(rows) * hc * 4);
            Buffer dpart(sc.part_floats * 4), dssg(sc.ssg_floats * 4);

            auto run_chain = [&](Buffer& dr, Buffer& dmix, Buffer& dxq, Buffer& dinj_a, Buffer& dinj_f) {
                // Step 1: layer 0 hc_attn (gr_read, apply=false -> writes dinj_a)
                bool ok1 = p::q4_gr_fused_read(pr.d_wt, dwd0.ptr, 0, nullptr, true, pr.u_wt, dwu0.ptr,
                                               dr.as(), nullptr, nullptr, dwn0.as(),
                                               dmix.as(), pr.q ? dxq.ptr : nullptr, dinj_a.as(),
                                               dpart.as(), dssg.as(), n_embd, hc, hc_lr, rows, eps, s);
                // Step 2: layer 0 hc_ffn (gr_read_after_write, apply=true with dao & dinj_a -> updates dr, writes dinj_f)
                bool ok2 = p::q4_gr_fused_read(pr.d_wt, dwd1.ptr, 0, nullptr, true, pr.u_wt, dwu1.ptr,
                                               dr.as(), dao.as(), dinj_a.as(), dwn1.as(),
                                               dmix.as(), pr.q ? dxq.ptr : nullptr, dinj_f.as(),
                                               dpart.as(), dssg.as(), n_embd, hc, hc_lr, rows, eps, s);
                // Step 3: layer 1 hc_attn (deferred write with dfo & dinj_f -> updates dr, writes dinj_a)
                bool ok3 = p::q4_gr_fused_read(pr.d_wt, dwd0.ptr, 0, nullptr, true, pr.u_wt, dwu0.ptr,
                                               dr.as(), dfo.as(), dinj_f.as(), dwn0.as(),
                                               dmix.as(), pr.q ? dxq.ptr : nullptr, dinj_a.as(),
                                               dpart.as(), dssg.as(), n_embd, hc, hc_lr, rows, eps, s);
                if (!ok1 || !ok2 || !ok3) ++bad;
            };

            // Direct execution
            run_chain(dr_dir, dmix_dir, dxq_dir, dinj_a_dir, dinj_f_dir);
            ck(g::stream_synchronize(s));

            // Captured Metal Graph / ICB replay (replay twice from clean state)
            g::Graph gr = nullptr;
            g::GraphExec gx = nullptr;
            ck(g::begin_capture(s));
            run_chain(dr_grp, dmix_grp, dxq_grp, dinj_a_grp, dinj_f_grp);
            ck(g::end_capture(s, &gr));
            ck(g::graph_instantiate(&gx, gr));

            for (int rep = 0; rep < 2; ++rep) {
                dr_grp.put(r0.data(), r0.size() * 4);
                ck(g::graph_launch(gx, s));
                ck(g::stream_synchronize(s));

                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "graph %s+%s q=%d r=%d rep=%d",
                              wt_name(pr.d_wt), wt_name(pr.u_wt), int(pr.q), rows, rep);
                bad += compare(dr_grp.read(r0.size()), dr_dir.read(r0.size()), (std::string(lbl) + " r_io").c_str(), 0.0f);
                bad += compare(dmix_grp.read(size_t(rows) * n_embd), dmix_dir.read(size_t(rows) * n_embd),
                               (std::string(lbl) + " mixed").c_str(), 0.0f);
                bad += compare(dinj_a_grp.read(size_t(rows) * hc), dinj_a_dir.read(size_t(rows) * hc),
                               (std::string(lbl) + " inj_a").c_str(), 0.0f);
                bad += compare(dinj_f_grp.read(size_t(rows) * hc), dinj_f_dir.read(size_t(rows) * hc),
                               (std::string(lbl) + " inj_f").c_str(), 0.0f);
                if (pr.q) {
                    auto gv = dxq_grp.read<uint8_t>(xq_b);
                    auto dv = dxq_dir.read<uint8_t>(xq_b);
                    if (std::memcmp(gv.data(), dv.data(), xq_b) != 0) {
                        std::printf("FAIL %s xq byte mismatch vs direct\n", lbl);
                        ++bad;
                    }
                }
            }
            ck(g::graph_exec_destroy(gx));
            ck(g::graph_destroy(gr));
        }
    }

    // Separate w_down + w_inj with DIFFERENT weight types (exercises Launch 1a + Launch 1b + Kernel 2 under Metal Graph)
    struct SepPair { int d_wt; int i_wt; int u_wt; bool q; };
    const SepPair sep_pairs[] = {
        {int(GGML_TYPE_Q4_K), int(GGML_TYPE_F16),  int(GGML_TYPE_Q4_K), true},
        {int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q6_K), int(GGML_TYPE_Q6_K), true},
    };
    for (const auto& sp : sep_pairs) {
        auto wd0 = make_weight(sp.d_wt, hc_dim, hc_lr, rng);
        auto wi0 = make_weight(sp.i_wt, hc_dim, hc, rng);
        auto wu0 = make_weight(sp.u_wt, hc_lr, hc_dim, rng);
        auto wd1 = make_weight(sp.d_wt, hc_dim, hc_lr, rng);
        auto wi1 = make_weight(sp.i_wt, hc_dim, hc, rng);
        auto wu1 = make_weight(sp.u_wt, hc_lr, hc_dim, rng);
        auto wn0 = rand_vec(hc_dim, rng, 0.2f);
        auto wn1 = rand_vec(hc_dim, rng, 0.2f);
        for (float& v : wn0) v += 1.0f;
        for (float& v : wn1) v += 1.0f;

        Buffer dwd0(wd0.raw.size()), dwi0(wi0.raw.size()), dwu0(wu0.raw.size());
        Buffer dwd1(wd1.raw.size()), dwi1(wi1.raw.size()), dwu1(wu1.raw.size());
        dwd0.put(wd0.raw.data(), wd0.raw.size());
        dwi0.put(wi0.raw.data(), wi0.raw.size());
        dwu0.put(wu0.raw.data(), wu0.raw.size());
        dwd1.put(wd1.raw.data(), wd1.raw.size());
        dwi1.put(wi1.raw.data(), wi1.raw.size());
        dwu1.put(wu1.raw.data(), wu1.raw.size());
        Buffer dwn0(wn0), dwn1(wn1);

        for (int rows : {1, 2, 4, 5, 8}) {
            auto r0 = rand_vec(size_t(rows) * hc_dim, rng, 0.7f);
            auto ao = rand_vec(size_t(rows) * n_embd, rng, 0.4f);
            auto fo = rand_vec(size_t(rows) * n_embd, rng, 0.4f);
            const size_t xq_b = k::native_q8_1_bytes(n_embd, rows);

            Buffer dr_dir(r0), dr_grp(r0), dao(ao), dfo(fo);
            Buffer dmix_dir(size_t(rows) * n_embd * 4), dmix_grp(size_t(rows) * n_embd * 4);
            Buffer dxq_dir(xq_b), dxq_grp(xq_b);
            Buffer dinj_a_dir(size_t(rows) * hc * 4), dinj_f_dir(size_t(rows) * hc * 4);
            Buffer dinj_a_grp(size_t(rows) * hc * 4), dinj_f_grp(size_t(rows) * hc * 4);
            Buffer dpart(sc.part_floats * 4), dssg(sc.ssg_floats * 4);

            auto run_sep_chain = [&](Buffer& dr, Buffer& dmix, Buffer& dxq, Buffer& dinj_a, Buffer& dinj_f) {
                bool ok1 = p::q4_gr_fused_read(sp.d_wt, dwd0.ptr, sp.i_wt, dwi0.ptr, true, sp.u_wt, dwu0.ptr,
                                               dr.as(), nullptr, nullptr, dwn0.as(),
                                               dmix.as(), sp.q ? dxq.ptr : nullptr, dinj_a.as(),
                                               dpart.as(), dssg.as(), n_embd, hc, hc_lr, rows, eps, s);
                bool ok2 = p::q4_gr_fused_read(sp.d_wt, dwd1.ptr, sp.i_wt, dwi1.ptr, true, sp.u_wt, dwu1.ptr,
                                               dr.as(), dao.as(), dinj_a.as(), dwn1.as(),
                                               dmix.as(), sp.q ? dxq.ptr : nullptr, dinj_f.as(),
                                               dpart.as(), dssg.as(), n_embd, hc, hc_lr, rows, eps, s);
                bool ok3 = p::q4_gr_fused_read(sp.d_wt, dwd0.ptr, sp.i_wt, dwi0.ptr, true, sp.u_wt, dwu0.ptr,
                                               dr.as(), dfo.as(), dinj_f.as(), dwn0.as(),
                                               dmix.as(), sp.q ? dxq.ptr : nullptr, dinj_a.as(),
                                               dpart.as(), dssg.as(), n_embd, hc, hc_lr, rows, eps, s);
                if (!ok1 || !ok2 || !ok3) ++bad;
            };

            run_sep_chain(dr_dir, dmix_dir, dxq_dir, dinj_a_dir, dinj_f_dir);
            ck(g::stream_synchronize(s));

            g::Graph gr = nullptr;
            g::GraphExec gx = nullptr;
            ck(g::begin_capture(s));
            run_sep_chain(dr_grp, dmix_grp, dxq_grp, dinj_a_grp, dinj_f_grp);
            ck(g::end_capture(s, &gr));
            ck(g::graph_instantiate(&gx, gr));

            for (int rep = 0; rep < 2; ++rep) {
                dr_grp.put(r0.data(), r0.size() * 4);
                ck(g::graph_launch(gx, s));
                ck(g::stream_synchronize(s));

                char lbl[160];
                std::snprintf(lbl, sizeof(lbl), "graph sep_diff %s+%s/%s q=%d r=%d rep=%d",
                              wt_name(sp.d_wt), wt_name(sp.i_wt), wt_name(sp.u_wt), int(sp.q), rows, rep);
                bad += compare(dr_grp.read(r0.size()), dr_dir.read(r0.size()), (std::string(lbl) + " r_io").c_str(), 0.0f);
                bad += compare(dmix_grp.read(size_t(rows) * n_embd), dmix_dir.read(size_t(rows) * n_embd),
                               (std::string(lbl) + " mixed").c_str(), 0.0f);
                bad += compare(dinj_a_grp.read(size_t(rows) * hc), dinj_a_dir.read(size_t(rows) * hc),
                               (std::string(lbl) + " inj_a").c_str(), 0.0f);
                bad += compare(dinj_f_grp.read(size_t(rows) * hc), dinj_f_dir.read(size_t(rows) * hc),
                               (std::string(lbl) + " inj_f").c_str(), 0.0f);
                if (sp.q) {
                    auto gv = dxq_grp.read<uint8_t>(xq_b);
                    auto dv = dxq_dir.read<uint8_t>(xq_b);
                    if (std::memcmp(gv.data(), dv.data(), xq_b) != 0) {
                        std::printf("FAIL %s xq byte mismatch vs direct\n", lbl);
                        ++bad;
                    }
                }
            }
            ck(g::graph_exec_destroy(gx));
            ck(g::graph_destroy(gr));
        }
    }
    return bad;
}

// High-dynamic-range outlier activation parity tests (|xn| ~ 600..2500) for Q6_K and F16,
// plus extreme |xn| > 70000 clamp finiteness tests (verifying zero NaN/Inf).
int test_outliers(std::mt19937& /*rng*/, g::Stream s) {
    // Use a dedicated seed so adding/reordering earlier test cases does not perturb outlier draws.
    std::mt19937 rng(42u);
    int bad = 0;
    const int n_embd = 512, hc = 4, hc_lr = 256, hc_dim = hc * n_embd, n_out = hc_lr + hc, rows = 2;
    const float eps = 1e-6f;
    const auto sc = p::q4_gr_fused_scratch_size(n_embd, hc, hc_lr, 4);

    // 1) High-dynamic-range outliers (|xn| ~ 600..2500) for Q6_K and F16 across apply={false,true}.
    for (int wt : {int(GGML_TYPE_Q6_K), int(GGML_TYPE_F16)}) {
        // For F16, use larger valid FP16 down weight scale so 4 * |w| * |xn| > 65504 (catches FP16 dot overflow),
        // and correspondingly smaller up weight scale so gate = w_up @ lo stays in the active sigmoid range.
        const float wd_scale = (wt == int(GGML_TYPE_F16)) ? 10.0f : 0.08f;
        const float wu_scale = (wt == int(GGML_TYPE_F16)) ? 0.0008f : 0.08f;
        auto wd = make_weight(wt, hc_dim, n_out, rng, wd_scale);
        auto wu = make_weight(wt, hc_lr, hc_dim, rng, wu_scale);

        auto r0 = rand_vec(size_t(rows) * hc_dim, rng, 0.5f);
        auto bo = rand_vec(size_t(rows) * n_embd, rng, 0.3f);
        auto prev_inj = rand_vec(size_t(rows) * hc, rng, 1.0f);
        auto wn = rand_vec(hc_dim, rng, 0.2f);
        for (float& v : wn) v += 1.0f;

        // Inject realistic LLM outlier channels so |xn| reaches ~600..2500
        const int spike_d[] = {0, 64, 128, 256};
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < hc; ++c) {
                for (int si = 0; si < 4; ++si) {
                    const int d = spike_d[si];
                    const float sign = ((t + si) & 1) ? -1.0f : 1.0f;
                    r0[(size_t(t) * hc + c) * n_embd + d] = sign * (18.0f + 4.0f * float(si));
                }
            }
        }
        for (int c = 0; c < hc; ++c) {
            wn[size_t(c) * n_embd + 0] = 140.0f;
            wn[size_t(c) * n_embd + 64] = 200.0f;
            wn[size_t(c) * n_embd + 128] = 160.0f;
            wn[size_t(c) * n_embd + 256] = 220.0f;
        }

        Buffer dwd(wd.raw.size()), dwu(wu.raw.size());
        dwd.put(wd.raw.data(), wd.raw.size());
        dwu.put(wu.raw.data(), wu.raw.size());
        Buffer dbo(bo), dpinj(prev_inj), dwn(wn);
        const size_t xq_b = k::native_q8_1_bytes(n_embd, rows);

        for (bool apply : {false, true}) {
            std::vector<float> r_ref, inj_ref, mix_ref;
            run_fp64_ref(r0, bo, prev_inj, wn, wd.fp32, {}, wu.fp32,
                         apply, true, false, n_embd, hc, hc_lr, rows, eps, r_ref, inj_ref, mix_ref);

            Buffer dr(r0), dmix(size_t(rows) * n_embd * 4), dinj(size_t(rows) * hc * 4);
            Buffer dxq(xq_b), dxq_ref(xq_b);
            Buffer dpart(sc.part_floats * 4), dssg(sc.ssg_floats * 4);

            const bool ok = p::q4_gr_fused_read(wt, dwd.ptr, 0, nullptr, true, wt, dwu.ptr,
                                                dr.as(), apply ? dbo.as() : nullptr, apply ? dpinj.as() : nullptr,
                                                dwn.as(), dmix.as(), dxq.ptr, dinj.as(),
                                                dpart.as(), dssg.as(), n_embd, hc, hc_lr, rows, eps, s);
            if (ok) k::native_quantize_q8_1(dmix.as(), dxq_ref.ptr, n_embd, rows, s);
            ck(g::stream_synchronize(s));

            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "outlier %s a=%d", wt_name(wt), int(apply));
            if (!ok) {
                std::printf("FAIL %s: returned false\n", lbl);
                ++bad;
                continue;
            }
            auto got_r = dr.read(r_ref.size());
            auto got_mix = dmix.read(mix_ref.size());
            auto got_inj = dinj.read(inj_ref.size());
            bad += compare(got_r, r_ref, (std::string(lbl) + " [r_io vs fp64]").c_str(), 1e-5f);
            bad += compare(got_mix, mix_ref, (std::string(lbl) + " [mixed vs fp64]").c_str(), 1e-2f);
            bad += compare(got_inj, inj_ref, (std::string(lbl) + " [inj vs fp64]").c_str(), 3e-3f);
            bad += check_out_xq(dxq, dxq_ref, got_mix, mix_ref, n_embd, rows, lbl, 1e-2f);

            // Also compare directly against stock Metal path (Q6_K via q4_gr_down/up, F16 via f16_to_f32 + gemv_f32)
            Buffer dr_st(r0), dxn_st(size_t(rows) * hc_dim * 4);
            Buffer dlo_st(size_t(rows) * hc_lr * 4), dinj_st(size_t(rows) * hc * 4);
            Buffer dmix_st(size_t(rows) * n_embd * 4);
            if (wt == int(GGML_TYPE_Q6_K)) {
                Buffer dxnq_st(k::native_q8_1_bytes(hc_dim, rows));
                if (apply) {
                    p::q4_gr_write_norm_quant(dr_st.as(), dbo.as(), dpinj.as(), dwn.as(), dxn_st.as(), dxnq_st.ptr,
                                              n_embd, hc, rows, eps, s);
                } else {
                    p::q4_gr_norm_quant(dr_st.as(), dwn.as(), dxn_st.as(), dxnq_st.ptr, n_embd, hc, rows, eps, s);
                }
                const bool ok_d = p::q4_gr_down_silu_quant(wt, dwd.ptr, dxnq_st.ptr, nullptr, dlo_st.as(), nullptr,
                                                           dinj_st.as(), nullptr, hc_dim, hc_lr, hc, true, rows, s);
                const bool ok_u = p::q4_gr_up_gate_mean_quant(wt, dwu.ptr, nullptr, dlo_st.as(), dxn_st.as(),
                                                              dmix_st.as(), nullptr, nullptr, n_embd, hc, hc_lr, rows, s);
                ck(g::stream_synchronize(s));
                if (!ok_d || !ok_u) ++bad;
                else {
                    bad += compare(got_r, dr_st.read(r_ref.size()), (std::string(lbl) + " [r_io vs stock]").c_str(), 1e-5f);
                    bad += compare(got_mix, dmix_st.read(mix_ref.size()), (std::string(lbl) + " [mixed vs stock]").c_str(), 2e-2f);
                    bad += compare(got_inj, dinj_st.read(inj_ref.size()), (std::string(lbl) + " [inj vs stock]").c_str(), 4e-2f);
                }
            } else {
                // F16 stock reference on Metal: norm -> f16_to_f32 + gemv_f32 -> split_silu -> f16_to_f32 + gemv_f32 -> gate_mean
                Buffer dwd_f32(size_t(n_out) * hc_dim * 4), dwu_f32(size_t(hc_dim) * hc_lr * 4);
                Buffer dlo_inj_st(size_t(rows) * n_out * 4), dgate_st(size_t(rows) * hc_dim * 4);
                if (apply) {
                    p::q4_gr_write_norm_quant(dr_st.as(), dbo.as(), dpinj.as(), dwn.as(), dxn_st.as(), nullptr,
                                              n_embd, hc, rows, eps, s);
                } else {
                    p::q4_gr_norm_quant(dr_st.as(), dwn.as(), dxn_st.as(), nullptr, n_embd, hc, rows, eps, s);
                }
                p::f16_to_f32(dwd.as<uint16_t>(), dwd_f32.as(), size_t(n_out) * hc_dim, s);
                p::gemv_f32(dwd_f32.as(), dxn_st.as(), dlo_inj_st.as(), hc_dim, n_out, n_out, rows, s);
                p::q4_gr_split_silu_quant(dlo_inj_st.as(), dlo_st.as(), nullptr, dinj_st.as(), hc_lr, hc, rows, s);
                p::f16_to_f32(dwu.as<uint16_t>(), dwu_f32.as(), size_t(hc_dim) * hc_lr, s);
                p::gemv_f32(dwu_f32.as(), dlo_st.as(), dgate_st.as(), hc_lr, hc_dim, hc_dim, rows, s);
                p::q4_gr_gate_mean_quant(dxn_st.as(), dgate_st.as(), dmix_st.as(), nullptr, n_embd, hc, rows, s);
                ck(g::stream_synchronize(s));
                bad += compare(got_r, dr_st.read(r_ref.size()), (std::string(lbl) + " [r_io vs stock]").c_str(), 1e-5f);
                bad += compare(got_mix, dmix_st.read(mix_ref.size()), (std::string(lbl) + " [mixed vs stock]").c_str(), 1e-2f);
                bad += compare(got_inj, dinj_st.read(inj_ref.size()), (std::string(lbl) + " [inj vs stock]").c_str(), 3e-3f);
            }
        }
    }

    // 2) Extreme outlier clamp finiteness check (|xn| > 70000, exceeding kHalfMax = 65504, with zero weights present)
    for (int wt : {int(GGML_TYPE_Q6_K), int(GGML_TYPE_F16)}) {
        auto wd = make_weight(wt, hc_dim, n_out, rng, 0.08f);
        auto wu = make_weight(wt, hc_lr, hc_dim, rng, 0.08f);
        // Zero out first row of wd so any +/-inf in s_xn4 would immediately turn into NaN via 0 * inf
        if (wt == int(GGML_TYPE_F16)) {
            std::memset(wd.raw.data(), 0, size_t(hc_dim) * 2);
        } else {
            std::memset(wd.raw.data(), 0, size_t(hc_dim / 256) * 210);
        }

        auto r0 = rand_vec(size_t(rows) * hc_dim, rng, 0.5f);
        auto bo = rand_vec(size_t(rows) * n_embd, rng, 0.3f);
        auto prev_inj = rand_vec(size_t(rows) * hc, rng, 1.0f);
        auto wn = rand_vec(hc_dim, rng, 0.2f);
        for (float& v : wn) v += 1.0f;
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < hc; ++c) {
                r0[(size_t(t) * hc + c) * n_embd + 0] = 25.0f;
                r0[(size_t(t) * hc + c) * n_embd + 64] = -25.0f;
            }
        }
        for (int c = 0; c < hc; ++c) {
            wn[size_t(c) * n_embd + 0] = 10000.0f;   // |xn| ~ 110,000 > 70,000
            wn[size_t(c) * n_embd + 64] = 10000.0f;
        }

        Buffer dwd(wd.raw.size()), dwu(wu.raw.size());
        dwd.put(wd.raw.data(), wd.raw.size());
        dwu.put(wu.raw.data(), wu.raw.size());
        Buffer dr(r0), dbo(bo), dpinj(prev_inj), dwn(wn);
        Buffer dmix(size_t(rows) * n_embd * 4), dinj(size_t(rows) * hc * 4);
        const size_t xq_b = k::native_q8_1_bytes(n_embd, rows);
        Buffer dxq(xq_b);
        Buffer dpart(sc.part_floats * 4), dssg(sc.ssg_floats * 4);

        const bool ok = p::q4_gr_fused_read(wt, dwd.ptr, 0, nullptr, true, wt, dwu.ptr,
                                            dr.as(), dbo.as(), dpinj.as(), dwn.as(),
                                            dmix.as(), dxq.ptr, dinj.as(),
                                            dpart.as(), dssg.as(), n_embd, hc, hc_lr, rows, eps, s);
        ck(g::stream_synchronize(s));
        int non_finite = ok ? 0 : 1;
        for (float v : dr.read(r0.size())) non_finite += !std::isfinite(v);
        for (float v : dmix.read(size_t(rows) * n_embd)) non_finite += !std::isfinite(v);
        for (float v : dinj.read(size_t(rows) * hc)) non_finite += !std::isfinite(v);
        auto xqb = dxq.read<uint8_t>(xq_b);
        for (size_t b = 0; b < xq_b / 36; ++b) {
            uint16_t dh, sh;
            std::memcpy(&dh, xqb.data() + b * 36, 2);
            std::memcpy(&sh, xqb.data() + b * 36 + 2, 2);
            non_finite += !std::isfinite(ggml_fp16_to_fp32(dh));
            non_finite += !std::isfinite(ggml_fp16_to_fp32(sh));
        }
        std::printf("extreme_outlier %s (|xn|>70000): %d non-finite values\n", wt_name(wt), non_finite);
        bad += non_finite;
    }

    return bad;
}

void bench_gr_fused_vs_stock(std::mt19937& rng, g::Stream s) {
    const int ne = 2048, hc = 4, hc_dim = ne * hc, lr = 256, n_out = lr + hc;
    const int n_calls = 80;
    const int rounds = 5;
    const int reps = 8;
    const auto sc = p::q4_gr_fused_scratch_size(ne, hc, lr, 4);

    auto bench_graph = [&](const char* label, double bytes_per_call, auto&& emit_one) {
        emit_one(0);
        ck(g::stream_synchronize(s));
        g::Graph gr = nullptr;
        g::GraphExec gx = nullptr;
        ck(g::begin_capture(s));
        for (int i = 0; i < n_calls; ++i) emit_one(i);
        ck(g::end_capture(s, &gr));
        ck(g::graph_instantiate(&gx, gr));
        ck(g::graph_launch(gx, s));
        ck(g::stream_synchronize(s));

        double best_us = 1e30;
        for (int rd = 0; rd < rounds; ++rd) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) ck(g::graph_launch(gx, s));
            ck(g::stream_synchronize(s));
            const auto t1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(reps * n_calls);
            best_us = std::min(best_us, us);
        }
        ck(g::graph_exec_destroy(gx));
        ck(g::graph_destroy(gr));
        std::printf("  %-34s: %6.2f us/call | %5.2f ms/80 | %6.1f GB/s\n",
                    label, best_us, best_us * n_calls / 1000.0, bytes_per_call / (best_us * 1e3));
        return best_us;
    };

    struct Cfg { int d_wt; int u_wt; };
    const Cfg cfgs[] = {
        {int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q4_K)},
        {int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q6_K)},
        {int(GGML_TYPE_Q6_K), int(GGML_TYPE_Q6_K)},
    };
    for (const auto& c : cfgs) {
        auto wd = make_weight(c.d_wt, hc_dim, n_out, rng);
        auto wu = make_weight(c.u_wt, lr, hc_dim, rng);
        const size_t wdb = wd.raw.size(), wub = wu.raw.size();
        const int copies = std::max(1, int((20ULL << 20) / (wdb + wub)));
        Buffer dwd(wdb * size_t(copies)), dwu(wub * size_t(copies));
        for (int i = 0; i < copies; ++i) {
            ck(g::memcpy_sync(static_cast<uint8_t*>(dwd.ptr) + size_t(i) * wdb, wd.raw.data(), wdb, g::kHostToDevice));
            ck(g::memcpy_sync(static_cast<uint8_t*>(dwu.ptr) + size_t(i) * wub, wu.raw.data(), wub, g::kHostToDevice));
        }
        auto wn = rand_vec(hc_dim, rng, 0.2f);
        for (float& v : wn) v += 1.0f;
        Buffer dwn(wn);

        for (int rows : {1, 2, 4, 8}) {
            auto r0 = rand_vec(size_t(rows) * hc_dim, rng, 0.7f);
            auto bo = rand_vec(size_t(rows) * ne, rng, 0.4f);
            auto pi = rand_vec(size_t(rows) * hc, rng, 0.5f);
            const size_t xq_b = k::native_q8_1_bytes(ne, rows);
            const size_t xn_qb = k::native_q8_1_bytes(hc_dim, rows);
            Buffer dr(r0), dbo(bo), dpinj(pi), dinj(size_t(rows) * hc * 4);
            Buffer dmix(size_t(rows) * ne * 4), dxq(xq_b);
            Buffer dxn(size_t(rows) * hc_dim * 4), dxnq(xn_qb), dlo(size_t(rows) * lr * 4);
            Buffer dpart(sc.part_floats * 4), dssg(sc.ssg_floats * 4);

            const double w_bytes = double(wdb + wub);
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "stock %s+%s r=%d a=1 q=1", wt_name(c.d_wt), wt_name(c.u_wt), rows);
            const double us_stock = bench_graph(lbl, w_bytes, [&](int i) {
                const void* wdp = static_cast<const uint8_t*>(dwd.ptr) + size_t(i % copies) * wdb;
                const void* wup = static_cast<const uint8_t*>(dwu.ptr) + size_t(i % copies) * wub;
                p::q4_gr_write_norm_quant(dr.as(), dbo.as(), dpinj.as(), dwn.as(), dxn.as(), dxnq.ptr,
                                          ne, hc, rows, 1e-6f, s);
                p::q4_gr_down_silu_quant(c.d_wt, wdp, dxnq.ptr, nullptr, dlo.as(), nullptr, dinj.as(), nullptr,
                                         hc_dim, lr, hc, true, rows, s);
                p::q4_gr_up_gate_mean_quant(c.u_wt, wup, nullptr, dlo.as(), dxn.as(), dmix.as(), dxq.ptr, nullptr,
                                            ne, hc, lr, rows, s);
            });
            std::snprintf(lbl, sizeof(lbl), "fused %s+%s r=%d a=1 q=1", wt_name(c.d_wt), wt_name(c.u_wt), rows);
            const double us_fused = bench_graph(lbl, w_bytes, [&](int i) {
                const void* wdp = static_cast<const uint8_t*>(dwd.ptr) + size_t(i % copies) * wdb;
                const void* wup = static_cast<const uint8_t*>(dwu.ptr) + size_t(i % copies) * wub;
                p::q4_gr_fused_read(c.d_wt, wdp, 0, nullptr, true, c.u_wt, wup,
                                    dr.as(), dbo.as(), dpinj.as(), dwn.as(),
                                    dmix.as(), dxq.ptr, dinj.as(), dpart.as(), dssg.as(),
                                    ne, hc, lr, rows, 1e-6f, s);
            });
            std::printf("  ==> speedup %s+%s r=%d: %.2fx (%.2f -> %.2f ms/80)\n",
                        wt_name(c.d_wt), wt_name(c.u_wt), rows, us_stock / us_fused,
                        us_stock * n_calls / 1000.0, us_fused * n_calls / 1000.0);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    std::mt19937 rng(42);
    int bad = 0;

    // 0) Verify env helper matches process environment (Apple10 defaults ON when unset)
    const char* env = std::getenv("STRATA_METAL_GR_FUSED");
    g::DeviceProp prop{};
    const bool is_apple10 =
        (g::get_device_properties(&prop, 0) == g::kSuccess && std::string_view(prop.gcnArchName) == "apple10");
    const bool expect_en = (env != nullptr && *env) ? (std::strcmp(env, "1") == 0) : is_apple10;
    if (p::q4_metal_gr_fused_enabled() != expect_en) {
        std::printf("FAIL q4_metal_gr_fused_enabled()=%d expected %d\n",
                    int(p::q4_metal_gr_fused_enabled()), int(expect_en));
        ++bad;
    }

    // 1) Guard / fallback checks
    bad += test_guards(s);

    // 2) Full weight-type matrix: Q4_K, Q8_0, Q6_K, BF16, F16 x apply={false,true} x rows={1,2,3,4,5,8} x quant={true,false}
    const int all_wt[] = {
        int(GGML_TYPE_Q4_K),
        int(GGML_TYPE_Q8_0),
        int(GGML_TYPE_Q6_K),
        int(GGML_TYPE_BF16),
        int(GGML_TYPE_F16),
    };
    for (int wt : all_wt) {
        for (bool apply : {false, true}) {
            for (int rows : {1, 2, 3, 4, 5, 8}) {
                for (bool quant : {true, false}) {
                    bad += run_case({wt, 0, wt, false, true, true, apply, quant, 512, rows}, rng, s, true);
                }
            }
        }
    }

    // 3) Mixed down/up weight types + separate same-type & mixed-type w_down + w_inj + has_inject=false + out_inj=null
    const CaseSpec extra_cases[] = {
        // Cross-type down/up (real Qwen4 mixes e.g. Q8_0 down + Q6_K up, Q4_K down + Q4_K up at n_embd=2048 & 2560)
        {int(GGML_TYPE_Q8_0), 0, int(GGML_TYPE_Q6_K), false, true, true, true,  true,  2048, 1},
        {int(GGML_TYPE_Q4_K), 0, int(GGML_TYPE_Q4_K), false, true, true, true,  true,  2048, 2},
        {int(GGML_TYPE_Q4_K), 0, int(GGML_TYPE_Q4_K), false, true, true, false, true,  2048, 4},
        {int(GGML_TYPE_Q6_K), 0, int(GGML_TYPE_Q8_0), false, true, true, true,  false, 2560, 3},
        {int(GGML_TYPE_BF16), 0, int(GGML_TYPE_Q4_K), false, true, true, false, true,  2048, 2},
        {int(GGML_TYPE_F16),  0, int(GGML_TYPE_Q8_0), false, true, true, true,  true,  2048, 1},
        // Separate w_down + w_inj (same type for all 5 types)
        {int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q4_K), int(GGML_TYPE_Q4_K), true, true, true, true,  true,  512, 2},
        {int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q8_0), true, true, true, false, true,  512, 4},
        {int(GGML_TYPE_Q6_K), int(GGML_TYPE_Q6_K), int(GGML_TYPE_Q6_K), true, true, true, true,  false, 512, 1},
        {int(GGML_TYPE_BF16), int(GGML_TYPE_BF16), int(GGML_TYPE_BF16), true, true, true, false, true,  512, 2},
        {int(GGML_TYPE_F16),  int(GGML_TYPE_F16),  int(GGML_TYPE_F16),  true, true, true, true,  true,  512, 4},
        // Separate w_down + w_inj (different types: e.g. --dense-requant q4_k down + F16/BF16/Q8_0 inject)
        {int(GGML_TYPE_Q4_K), int(GGML_TYPE_F16),  int(GGML_TYPE_Q4_K), true, true, true, true,  true,  512, 2},
        {int(GGML_TYPE_Q4_K), int(GGML_TYPE_BF16), int(GGML_TYPE_Q6_K), true, true, true, false, true,  512, 4},
        {int(GGML_TYPE_Q6_K), int(GGML_TYPE_Q8_0), int(GGML_TYPE_Q8_0), true, true, true, true,  false, 512, 1},
        // has_inject = false (output_hc / d_hc_head_)
        {int(GGML_TYPE_Q4_K), 0, int(GGML_TYPE_Q4_K), false, false, false, false, true,  512, 1},
        {int(GGML_TYPE_Q8_0), 0, int(GGML_TYPE_Q6_K), false, false, false, false, false, 2048, 2},
        {int(GGML_TYPE_BF16), 0, int(GGML_TYPE_F16),  false, false, false, true,  true,  512, 4},
        // has_inject = true with out_inj = nullptr
        {int(GGML_TYPE_Q4_K), 0, int(GGML_TYPE_Q4_K), false, true, false, false, true,  512, 2},
        // Non-256-multiple n_embd = 288 (valid for Q8_0 / BF16 / F16)
        {int(GGML_TYPE_Q8_0), 0, int(GGML_TYPE_Q8_0), false, true, true, true,  true,  288, 2},
        {int(GGML_TYPE_BF16), 0, int(GGML_TYPE_BF16), false, true, true, false, true,  288, 4},
        {int(GGML_TYPE_F16),  0, int(GGML_TYPE_F16),  false, true, true, true,  false, 288, 1},
        // Large n_embd = 4096 (r=2, r=4, r=5, uncached n4 > 512 Phase 1) and 4608 (r=1)
        {int(GGML_TYPE_Q4_K), 0, int(GGML_TYPE_Q4_K), false, true, true, true,  true,  4096, 2},
        {int(GGML_TYPE_Q4_K), 0, int(GGML_TYPE_Q4_K), false, true, true, true,  true,  4096, 4},
        {int(GGML_TYPE_Q8_0), 0, int(GGML_TYPE_Q6_K), false, true, true, true,  true,  4608, 1},
        // Multi-chunk rows = 5..8 at real Qwen4 dimensions (n_embd = 2048 & 4096, mixed types, separate inj, !has_inject)
        {int(GGML_TYPE_Q8_0), 0, int(GGML_TYPE_Q6_K), false, true, true, true,  true,  2048, 5},
        {int(GGML_TYPE_Q4_K), 0, int(GGML_TYPE_Q4_K), false, true, true, false, true,  2048, 8},
        {int(GGML_TYPE_Q4_K), int(GGML_TYPE_F16),  int(GGML_TYPE_Q4_K), true, true, true, true,  true, 2048, 6},
        {int(GGML_TYPE_Q8_0), 0, int(GGML_TYPE_Q6_K), false, false, false, true, false, 2048, 8},
        {int(GGML_TYPE_Q4_K), 0, int(GGML_TYPE_Q4_K), false, true, true, true,  true,  4096, 5},
    };
    for (const auto& cs : extra_cases) {
        bad += run_case(cs, rng, s, true);
    }

    // 4) Metal Graph / ICB capture + multi-replay test (including sep_diff_type)
    bad += test_graph_capture(rng, s);

    // 5) High-dynamic-range outlier activation parity & extreme |xn| > 70000 finiteness tests
    bad += test_outliers(rng, s);

    if (do_bench && bad == 0) {
        std::printf("\n--- Layer 1 Synthetic GR Microbench (80 calls, ne=2048, hc=4, lr=256) ---\n");
        bench_gr_fused_vs_stock(rng, s);
    }

    ck(g::stream_destroy(s));
    if (bad == 0) {
        std::printf("PASS: qwen4_gr_fused_metal_test (0 failures)\n");
        return 0;
    }
    std::printf("FAIL: qwen4_gr_fused_metal_test (%d failures)\n", bad);
    return 1;
}
