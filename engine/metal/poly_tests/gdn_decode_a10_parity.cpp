// metal/poly_tests/gdn_decode_a10_parity.cpp - L1 parity, HW-tier gating, rollback,
// alignment guard, multi-seq P=8/P=1, Q8_1 emission, and Metal graph capture tests for
// Apple10 2-dispatch coalesced float4 fused GDN+Conv decode (gdn_decode_a10).
#include "test_utils.hpp"
#include "gdn_decode_a10.hpp"
#include "hw_topo.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace k = strata::kernels;
namespace md = strata::poly::metal_detail;

namespace {

constexpr int kDim = 128;
int g_fail = 0;

void check_cond(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

md::MetalHwTopo make_topo(bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
    md::MetalHwTopo t{};
    t.is_apple10 = a10;
    t.is_apple11 = a11;
    t.gpu_gen = gen;
    t.gpu_cores = cores;
    t.host_ram_bytes = ram_gib * (uint64_t(1) << 30);
    return t;
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

double max_abs_diff(const std::vector<float>& got, const std::vector<float>& ref) {
    if (got.size() != ref.size()) return INFINITY;
    double m = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return INFINITY;
        m = std::max(m, std::fabs(double(got[i]) - double(ref[i])));
    }
    return m;
}

void check_max_abs(const std::vector<float>& got, const std::vector<float>& ref,
                   double tol, const char* label) {
    const double e = max_abs_diff(got, ref);
    const bool ok = std::isfinite(e) && e <= tol;
    if (!ok) {
        std::printf("FAIL [%s]: max_abs=%g > tol=%g\n", label, e, tol);
        ++g_fail;
    }
}

// Dequantize Q8_1 blocks ([rows, d_inner / 32 * 36]) into FP32 values and per-block header sums.
void dequant_q8_1(const std::vector<uint8_t>& raw, int d_inner, int rows,
                  std::vector<float>& vals, std::vector<float>& sums) {
    const int n_blk_row = d_inner / 32;
    const size_t total_blks = size_t(rows) * size_t(n_blk_row);
    vals.resize(size_t(rows) * size_t(d_inner));
    sums.resize(total_blks);
    for (size_t b = 0; b < total_blks; ++b) {
        const uint8_t* bp = raw.data() + b * 36u;
        uint16_t d_u16 = 0, s_u16 = 0;
        std::memcpy(&d_u16, bp + 0, 2);
        std::memcpy(&s_u16, bp + 2, 2);
        const float d = ggml_fp16_to_fp32(d_u16);
        sums[b] = ggml_fp16_to_fp32(s_u16);
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 4);
        for (int j = 0; j < 32; ++j) {
            vals[b * 32u + size_t(j)] = d * float(qs[j]);
        }
    }
}

// Exact FP32 CPU reference supporting arbitrary map_repeat (modulo vs interleave),
// sigmoid_gate (SiLU vs sigmoid), multi-sequence rows, and multi-bit snap_bits.
void cpu_gdn_decode_ref(
    const std::vector<float>& proj, const std::vector<float>& conv_w,
    const std::vector<float>& alpha_in, const std::vector<float>& beta_in,
    const std::vector<float>& dt, const std::vector<float>& a_vec,
    const std::vector<float>& z, const std::vector<float>& o_norm,
    const std::vector<int>& firsts, const std::vector<int>& srows,
    const std::vector<uint32_t>& sbits, size_t snap_stride,
    int vh, int kh, int total_rows, float eps, bool map_repeat, bool sigmoid_gate,
    std::vector<std::vector<float>>& pasts,
    std::vector<std::vector<float>>& snap_pasts,
    std::vector<std::vector<float>>& states,
    std::vector<std::vector<float>>& snap_states,
    std::vector<float>& qkv_out,
    std::vector<float>& alpha_out,
    std::vector<float>& beta_out,
    std::vector<float>& gated_out) {
    const int conv_dim = (2 * kh + vh) * kDim;
    const int d_inner = vh * kDim;
    const int n_seqs = int(firsts.size());
    qkv_out.assign(size_t(total_rows) * size_t(conv_dim), 0.0f);
    alpha_out = alpha_in;
    beta_out = beta_in;
    gated_out.assign(size_t(total_rows) * size_t(d_inner), 0.0f);

    for (int si = 0; si < n_seqs; ++si) {
        const int f = firsts[si];
        const int m = srows[si];
        const uint32_t sb = sbits[si];
        auto& past = pasts[si];
        auto& state = states[si];

        // 1) Conv4+SiLU + past update/snap + Q/K L2-norm + gates.
        for (int r = 0; r < m; ++r) {
            const int row = f + r;
            const bool save_r = (r < 32) && (((sb >> uint32_t(r)) & 1u) != 0u);
            const size_t slot = save_r ? size_t(__builtin_popcount(sb & ((1u << uint32_t(r)) - 1u))) : 0u;
            for (int c = 0; c < conv_dim; ++c) {
                const float w0 = conv_w[size_t(c) * 4 + 0];
                const float w1 = conv_w[size_t(c) * 4 + 1];
                const float w2 = conv_w[size_t(c) * 4 + 2];
                const float w3 = conv_w[size_t(c) * 4 + 3];
                const float s0 = past[size_t(c) * 3 + 0];
                const float s1 = past[size_t(c) * 3 + 1];
                const float s2 = past[size_t(c) * 3 + 2];
                const float v = proj[size_t(row) * size_t(conv_dim) + size_t(c)];
                float y = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
                y = y / (1.0f + std::exp(-y));
                past[size_t(c) * 3 + 0] = s1;
                past[size_t(c) * 3 + 1] = s2;
                past[size_t(c) * 3 + 2] = v;
                if (save_r && !snap_pasts[si].empty()) {
                    const size_t off = slot * snap_stride + size_t(c) * 3u;
                    snap_pasts[si][off + 0] = s1;
                    snap_pasts[si][off + 1] = s2;
                    snap_pasts[si][off + 2] = v;
                }
                qkv_out[size_t(row) * size_t(conv_dim) + size_t(c)] = y;
            }
            for (int hb = 0; hb < 2 * kh; ++hb) {
                double ss = 0.0;
                const size_t base = size_t(row) * size_t(conv_dim) + size_t(hb) * kDim;
                for (int i = 0; i < kDim; ++i) {
                    const float y = qkv_out[base + size_t(i)];
                    ss += double(y) * double(y);
                }
                float inv = 1.0f / std::sqrt(float(ss) + eps);
                if (hb < kh) inv *= 1.0f / std::sqrt(float(kDim));
                for (int i = 0; i < kDim; ++i) qkv_out[base + size_t(i)] *= inv;
            }
            for (int h = 0; h < vh; ++h) {
                const size_t off = size_t(row) * size_t(vh) + size_t(h);
                const float g = alpha_out[off] + dt[size_t(h)];
                alpha_out[off] = std::exp((g > 20.0f ? g : std::log(1.0f + std::exp(g))) * a_vec[size_t(h)]);
                beta_out[off] = 1.0f / (1.0f + std::exp(-beta_out[off]));
            }
        }

        // 2) State recurrence + RMSNorm * o_norm * gate(z).
        for (int r = 0; r < m; ++r) {
            const int row = f + r;
            const bool save_r = (r < 32) && (((sb >> uint32_t(r)) & 1u) != 0u);
            const size_t slot = save_r ? size_t(__builtin_popcount(sb & ((1u << uint32_t(r)) - 1u))) : 0u;
            const float* x = qkv_out.data() + size_t(row) * size_t(conv_dim);
            for (int h = 0; h < vh; ++h) {
                const int hk = map_repeat ? (h / (vh / kh)) : (h % kh);
                const float* q = x + size_t(hk) * kDim;
                const float* k_vec = x + size_t(kh + hk) * kDim;
                const float* v_vec = x + size_t(2 * kh + h) * kDim;
                const float decay = alpha_out[size_t(row) * size_t(vh) + size_t(h)];
                const float bv = beta_out[size_t(row) * size_t(vh) + size_t(h)];
                float o_head[kDim];
                double os = 0.0;
                for (int j = 0; j < kDim; ++j) {
                    const size_t col_off = (size_t(h) * kDim + size_t(j)) * kDim;
                    double sk = 0.0;
                    for (int i = 0; i < kDim; ++i) sk += double(state[col_off + size_t(i)] * decay) * double(k_vec[i]);
                    const float delta = (v_vec[j] - float(sk)) * bv;
                    double o = 0.0;
                    for (int i = 0; i < kDim; ++i) {
                        const float nv = state[col_off + size_t(i)] * decay + k_vec[i] * delta;
                        state[col_off + size_t(i)] = nv;
                        o += double(nv) * double(q[i]);
                        if (save_r && !snap_states[si].empty()) {
                            snap_states[si][slot * snap_stride + col_off + size_t(i)] = nv;
                        }
                    }
                    o_head[j] = float(o);
                    os += double(o_head[j]) * double(o_head[j]);
                }
                const float inv = 1.0f / std::sqrt(float(os) / float(kDim) + eps);
                for (int j = 0; j < kDim; ++j) {
                    const size_t out_idx = size_t(row) * size_t(d_inner) + size_t(h) * kDim + size_t(j);
                    const float zv = z[out_idx];
                    const float gate = sigmoid_gate ? (1.0f / (1.0f + std::exp(-zv))) : (zv / (1.0f + std::exp(-zv)));
                    gated_out[out_idx] = o_head[j] * (inv * o_norm[size_t(j)] * gate);
                }
            }
        }
    }
}

struct CaseSpec {
    const char* name;
    int vh;
    int kh;
    std::vector<int> srows;
    std::vector<uint32_t> sbits;
    bool map_repeat;
    bool sigmoid_gate;
    bool emit_q8;
    bool null_gated_on_p1;
};

void run_parity_case(const CaseSpec& cs, std::mt19937& rng, g::Stream st) {
    const int n_seqs = int(cs.srows.size());
    const int conv_dim = (2 * cs.kh + cs.vh) * kDim;
    const int d_inner = cs.vh * kDim;
    const float eps = 1e-6f;
    std::vector<int> firsts(n_seqs);
    int total_rows = 0;
    for (int si = 0; si < n_seqs; ++si) {
        firsts[si] = total_rows;
        total_rows += cs.srows[si];
    }

    const size_t past_n = size_t(conv_dim) * 3u;
    const size_t state_n = size_t(cs.vh) * kDim * kDim;
    // Mirror Qwen35 layout: snap_stride covers both past and state, 128-float aligned.
    const size_t snap_stride = ((past_n + state_n + 127u) & ~size_t(127u));
    const size_t max_snap_slots = 4u;

    const auto h_proj   = rand_vec(size_t(total_rows) * size_t(conv_dim), rng, -0.7f, 0.7f);
    const auto h_conv_w = rand_vec(size_t(conv_dim) * 4u, rng, -0.5f, 0.5f);
    const auto h_alpha  = rand_vec(size_t(total_rows) * size_t(cs.vh), rng, -1.5f, 1.5f);
    const auto h_beta   = rand_vec(size_t(total_rows) * size_t(cs.vh), rng, -1.5f, 1.5f);
    const auto h_dt     = rand_vec(size_t(cs.vh), rng, -0.5f, 0.5f);
    const auto h_a_vec  = rand_vec(size_t(cs.vh), rng, -0.8f, -0.05f);
    const auto h_z      = rand_vec(size_t(total_rows) * size_t(d_inner), rng, -2.0f, 2.0f);
    const auto h_o_norm = rand_vec(kDim, rng, 0.5f, 1.5f);

    std::vector<std::vector<float>> h_pasts(n_seqs), h_states(n_seqs);
    for (int si = 0; si < n_seqs; ++si) {
        h_pasts[si] = rand_vec(past_n, rng, -0.6f, 0.6f);
        h_states[si] = rand_vec(state_n, rng, -0.25f, 0.25f);
    }

    // Reference: stock GPU conv4_silu + gdn_step (+ native_quantize_q8_1) when modulo + SiLU,
    // else exact CPU FP32 reference (also cross-checked on modulo + SiLU!).
    std::vector<std::vector<float>> ref_pasts = h_pasts;
    std::vector<std::vector<float>> ref_states = h_states;
    std::vector<std::vector<float>> ref_snap_pasts(n_seqs), ref_snap_states(n_seqs);
    for (int si = 0; si < n_seqs; ++si) {
        if (cs.sbits[si] != 0u) {
            ref_snap_pasts[si].assign(max_snap_slots * snap_stride, -77.0f);
            ref_snap_states[si].assign(max_snap_slots * snap_stride, -77.0f);
        }
    }
    std::vector<float> ref_qkv, ref_alpha, ref_beta, ref_gated;
    std::vector<uint8_t> ref_q8;

    const bool use_gpu_stock_ref = (!cs.map_repeat && !cs.sigmoid_gate);
    if (use_gpu_stock_ref) {
        Buffer d_proj(h_proj), d_conv_w(h_conv_w), d_qkv(size_t(total_rows) * size_t(conv_dim) * 4u);
        Buffer d_alpha(h_alpha), d_beta(h_beta), d_dt(h_dt), d_a(h_a_vec), d_z(h_z), d_onorm(h_o_norm);
        Buffer d_gated(size_t(total_rows) * size_t(d_inner) * 4u);
        for (int si = 0; si < n_seqs; ++si) {
            const int f = firsts[si];
            const int m = cs.srows[si];
            const uint32_t sb = cs.sbits[si];
            Buffer d_past(h_pasts[si]), d_state(h_states[si]);
            std::unique_ptr<Buffer> d_sp, d_ss;
            if (sb != 0u) {
                d_sp = std::make_unique<Buffer>(ref_snap_pasts[si]);
                d_ss = std::make_unique<Buffer>(ref_snap_states[si]);
            }
            const size_t c_off = size_t(f) * size_t(conv_dim);
            const size_t h_off = size_t(f) * size_t(cs.vh);
            const size_t d_off = size_t(f) * size_t(d_inner);
            p::conv4_silu(d_proj.as() + c_off, d_past.as(), d_conv_w.as(), d_qkv.as() + c_off,
                          conv_dim, m, st, d_sp ? d_sp->as() : nullptr, snap_stride, sb);
            p::gdn_step(d_qkv.as() + c_off, d_alpha.as() + h_off, d_beta.as() + h_off,
                        d_dt.as(), d_a.as(), d_state.as(), d_z.as() + d_off, d_onorm.as(),
                        d_gated.as() + d_off, kDim, cs.vh, cs.kh, m, eps, st,
                        d_ss ? d_ss->as() : nullptr, snap_stride, sb);
            ck(g::stream_synchronize(st));
            ref_pasts[si] = d_past.read<float>(past_n);
            ref_states[si] = d_state.read<float>(state_n);
            if (d_sp) ref_snap_pasts[si] = d_sp->read<float>(max_snap_slots * snap_stride);
            if (d_ss) ref_snap_states[si] = d_ss->read<float>(max_snap_slots * snap_stride);
        }
        ref_qkv = d_qkv.read<float>(size_t(total_rows) * size_t(conv_dim));
        ref_alpha = d_alpha.read<float>(size_t(total_rows) * size_t(cs.vh));
        ref_beta = d_beta.read<float>(size_t(total_rows) * size_t(cs.vh));
        ref_gated = d_gated.read<float>(size_t(total_rows) * size_t(d_inner));
        if (cs.emit_q8) {
            const size_t q8_b = k::native_q8_1_bytes(d_inner, total_rows);
            Buffer d_q8_ref(q8_b);
            k::native_quantize_q8_1(d_gated.as(), d_q8_ref.ptr, d_inner, total_rows, st);
            ck(g::stream_synchronize(st));
            ref_q8 = d_q8_ref.read<uint8_t>(q8_b);
        }
    } else {
        cpu_gdn_decode_ref(h_proj, h_conv_w, h_alpha, h_beta, h_dt, h_a_vec, h_z, h_o_norm,
                           firsts, cs.srows, cs.sbits, snap_stride, cs.vh, cs.kh, total_rows, eps,
                           cs.map_repeat, cs.sigmoid_gate,
                           ref_pasts, ref_snap_pasts, ref_states, ref_snap_states,
                           ref_qkv, ref_alpha, ref_beta, ref_gated);
        if (cs.emit_q8) {
            const size_t q8_b = k::native_q8_1_bytes(d_inner, total_rows);
            Buffer d_gated_cpu(ref_gated);
            Buffer d_q8_ref(q8_b);
            k::native_quantize_q8_1(d_gated_cpu.as(), d_q8_ref.ptr, d_inner, total_rows, st);
            ck(g::stream_synchronize(st));
            ref_q8 = d_q8_ref.read<uint8_t>(q8_b);
        }
    }

    // Run candidate: metal_gdn_decode_a10_try.
    Buffer d_proj(h_proj), d_conv_w(h_conv_w), d_qkv(size_t(total_rows) * size_t(conv_dim) * 4u);
    Buffer d_alpha(h_alpha), d_beta(h_beta), d_dt(h_dt), d_a(h_a_vec), d_z(h_z), d_onorm(h_o_norm);
    Buffer d_gated(size_t(total_rows) * size_t(d_inner) * 4u);
    std::unique_ptr<Buffer> d_q8;
    const size_t q8_b = cs.emit_q8 ? k::native_q8_1_bytes(d_inner, total_rows) : 0u;
    if (cs.emit_q8) d_q8 = std::make_unique<Buffer>(q8_b);

    std::vector<std::unique_ptr<Buffer>> d_pasts, d_states, d_sp, d_ss;
    p::GdnDecodeA10Seqs seqs{};
    seqs.n_seqs = n_seqs;
    seqs.snap_stride = snap_stride;
    for (int si = 0; si < n_seqs; ++si) {
        d_pasts.push_back(std::make_unique<Buffer>(h_pasts[si]));
        d_states.push_back(std::make_unique<Buffer>(h_states[si]));
        seqs.past[si] = d_pasts.back()->as();
        seqs.state[si] = d_states.back()->as();
        seqs.first[si] = firsts[si];
        seqs.rows[si] = cs.srows[si];
        seqs.snap_bits[si] = cs.sbits[si];
        if (cs.sbits[si] != 0u) {
            std::vector<float> sentinel(max_snap_slots * snap_stride, -77.0f);
            d_sp.push_back(std::make_unique<Buffer>(sentinel));
            d_ss.push_back(std::make_unique<Buffer>(sentinel));
            seqs.snap_past[si] = d_sp.back()->as();
            seqs.snap_state[si] = d_ss.back()->as();
        } else {
            d_sp.push_back(nullptr);
            d_ss.push_back(nullptr);
        }
    }

    float* gated_arg = (cs.null_gated_on_p1 && cs.emit_q8) ? nullptr : d_gated.as();
    const bool launched = p::metal_gdn_decode_a10_try(
        d_proj.as(), d_conv_w.as(), d_qkv.as(), d_alpha.as(), d_beta.as(),
        d_dt.as(), d_a.as(), seqs, d_z.as(), d_onorm.as(),
        gated_arg, d_q8 ? d_q8->ptr : nullptr,
        kDim, cs.vh, cs.kh, total_rows, eps, cs.map_repeat, cs.sigmoid_gate, st);
    ck(g::stream_synchronize(st));
    check_cond(launched, cs.name);
    if (!launched) return;

    auto mk = [&](const char* field) { return std::string(cs.name) + ":" + field; };
    check_max_abs(d_qkv.read<float>(size_t(total_rows) * size_t(conv_dim)), ref_qkv, 1e-4, mk("qkv").c_str());
    check_max_abs(d_alpha.read<float>(size_t(total_rows) * size_t(cs.vh)), ref_alpha, 1e-4, mk("alpha").c_str());
    check_max_abs(d_beta.read<float>(size_t(total_rows) * size_t(cs.vh)), ref_beta, 1e-4, mk("beta").c_str());
    for (int si = 0; si < n_seqs; ++si) {
        check_max_abs(d_pasts[si]->read<float>(past_n), ref_pasts[si], 1e-4, mk("past").c_str());
        check_max_abs(d_states[si]->read<float>(state_n), ref_states[si], 1e-4, mk("state").c_str());
        if (d_sp[si]) {
            check_max_abs(d_sp[si]->read<float>(max_snap_slots * snap_stride),
                          ref_snap_pasts[si], 1e-4, mk("snap_past").c_str());
        }
        if (d_ss[si]) {
            check_max_abs(d_ss[si]->read<float>(max_snap_slots * snap_stride),
                          ref_snap_states[si], 1e-4, mk("snap_state").c_str());
        }
    }
    if (!cs.emit_q8) {
        check_max_abs(d_gated.read<float>(size_t(total_rows) * size_t(d_inner)), ref_gated, 1e-4, mk("gated").c_str());
    } else {
        const auto got_q8 = d_q8->read<uint8_t>(q8_b);
        std::vector<float> got_vals, got_sums, ref_vals, ref_sums;
        dequant_q8_1(got_q8, d_inner, total_rows, got_vals, got_sums);
        dequant_q8_1(ref_q8, d_inner, total_rows, ref_vals, ref_sums);
        check_max_abs(got_vals, ref_vals, 2e-3, mk("q8_vals").c_str());
        check_max_abs(got_sums, ref_sums, 2e-3, mk("q8_sums").c_str());
    }
    std::printf("PASS [%s]\n", cs.name);
}

void test_tier_gating_and_guards(g::Stream st) {
    const md::MetalHwTopo a9_m4_16g      = make_topo(false, false, 16, 10,  16);
    const md::MetalHwTopo a9_m3_24g      = make_topo(false, false, 15, 10,  24);
    const md::MetalHwTopo a10_m5_16g     = make_topo(true,  false, 17,  8,  16);
    const md::MetalHwTopo a10_pro_48g    = make_topo(true,  false, 17, 20,  48);
    const md::MetalHwTopo a10_max_128g   = make_topo(true,  false, 17, 40, 128);
    const md::MetalHwTopo a11_256g       = make_topo(true,  true,  18, 64, 256);
    const md::MetalHwTopo a10_pro_64g    = make_topo(true,  false, 17, 20,  64);
    const md::MetalHwTopo a10_ultra_256g = make_topo(true,  false, 17, 64, 256);

    const int vh = 32, kh = 16, conv_dim = (2 * kh + vh) * kDim, d_inner = vh * kDim;
    const std::vector<float> h_zero_proj(conv_dim, 0.25f);
    const std::vector<float> h_conv_w(size_t(conv_dim) * 4u, 0.1f);
    const std::vector<float> h_sent_qkv(conv_dim, -12.5f);
    const std::vector<float> h_sent_ab(vh, -3.5f);
    const std::vector<float> h_sent_past(size_t(conv_dim) * 3u, 1.25f);
    const std::vector<float> h_sent_state(size_t(vh) * kDim * kDim, 0.5f);
    const std::vector<float> h_sent_gated(d_inner, -9.25f);
    const std::vector<float> h_dt(vh, 0.1f), h_a(vh, -0.2f), h_z(d_inner, 0.3f), h_onorm(kDim, 1.0f);

    Buffer d_proj(h_zero_proj), d_conv_w(h_conv_w), d_qkv(h_sent_qkv);
    Buffer d_alpha(h_sent_ab), d_beta(h_sent_ab), d_dt(h_dt), d_a(h_a), d_z(h_z), d_onorm(h_onorm);
    Buffer d_past(h_sent_past), d_state(h_sent_state), d_gated(h_sent_gated);
    const size_t q8_b = k::native_q8_1_bytes(d_inner, 1);
    Buffer d_q8(q8_b);
    std::vector<uint8_t> h_sent_q8(q8_b, 0x5Au);
    d_q8.put(h_sent_q8.data(), q8_b);

    p::GdnDecodeA10Seqs seqs{};
    seqs.n_seqs = 1;
    seqs.past[0] = d_past.as();
    seqs.state[0] = d_state.as();
    seqs.first[0] = 0;
    seqs.rows[0] = 1;

    // 1. Unmeasured tiers + AUTOTUNE=0 must return false and mutate ZERO bytes.
    auto check_rejected_clean = [&](const md::MetalHwTopo& topo, int autotune, const char* lbl) {
        md::set_hw_topo_override_for_test(&topo);
        md::set_metal_autotune_override_for_test(autotune);
        const bool ok = p::metal_gdn_decode_a10_try(
            d_proj.as(), d_conv_w.as(), d_qkv.as(), d_alpha.as(), d_beta.as(),
            d_dt.as(), d_a.as(), seqs, d_z.as(), d_onorm.as(),
            d_gated.as(), d_q8.ptr, kDim, vh, kh, 1, 1e-6f, false, false, st);
        check_cond(!ok, lbl);
        check_cond(d_past.read<float>(h_sent_past.size()) == h_sent_past, "rejected tier left past intact");
        check_cond(d_state.read<float>(h_sent_state.size()) == h_sent_state, "rejected tier left state intact");
        check_cond(d_qkv.read<float>(h_sent_qkv.size()) == h_sent_qkv, "rejected tier left qkv intact");
        check_cond(d_alpha.read<float>(h_sent_ab.size()) == h_sent_ab, "rejected tier left alpha intact");
        check_cond(d_beta.read<float>(h_sent_ab.size()) == h_sent_ab, "rejected tier left beta intact");
        check_cond(d_gated.read<float>(h_sent_gated.size()) == h_sent_gated, "rejected tier left gated intact");
        check_cond(d_q8.read<uint8_t>(q8_b) == h_sent_q8, "rejected tier left q8 intact");
    };
    check_rejected_clean(a9_m4_16g,    1, "reject a9_m4_16g");
    check_rejected_clean(a9_m3_24g,    1, "reject a9_m3_24g");
    check_rejected_clean(a10_m5_16g,   1, "reject a10_m5_16g");
    check_rejected_clean(a10_pro_48g,  1, "reject a10_pro_48g");
    check_rejected_clean(a10_max_128g, 1, "reject a10_max_128g");
    check_rejected_clean(a11_256g,     1, "reject a11_256g");
    check_rejected_clean(a10_pro_64g,  0, "reject a10_pro_64g autotune=0");
    check_rejected_clean(a10_ultra_256g, 0, "reject a10_ultra_256g autotune=0");

    g::metal::set_optimize(false);
    check_rejected_clean(a10_pro_64g,  1, "reject a10_pro_64g optimize=0");
    g::metal::set_optimize(true);

    // 2. Shape & alignment guards on verified apple10-pro-64g + autotune=1.
    md::set_hw_topo_override_for_test(&a10_pro_64g);
    md::set_metal_autotune_override_for_test(1);
    check_cond(!p::metal_gdn_decode_a10_try(
        d_proj.as(), d_conv_w.as(), d_qkv.as(), d_alpha.as(), d_beta.as(),
        d_dt.as(), d_a.as(), seqs, d_z.as(), d_onorm.as(),
        d_gated.as(), nullptr, 64, vh, kh, 1, 1e-6f, false, false, st), "reject s_dim != 128");
    check_cond(!p::metal_gdn_decode_a10_try(
        d_proj.as(), d_conv_w.as(), d_qkv.as(), d_alpha.as(), d_beta.as(),
        d_dt.as(), d_a.as(), seqs, d_z.as(), d_onorm.as(),
        d_gated.as(), nullptr, kDim, 32, 3, 1, 1e-6f, false, false, st), "reject vh % kh != 0");
    check_cond(!p::metal_gdn_decode_a10_try(
        d_proj.as(), d_conv_w.as(), d_qkv.as(), d_alpha.as(), d_beta.as(),
        d_dt.as(), d_a.as(), seqs, d_z.as(), d_onorm.as(),
        nullptr, nullptr, kDim, vh, kh, 1, 1e-6f, false, false, st), "reject null gated_io and q8_out");
    check_cond(!p::metal_gdn_decode_a10_try(
        d_proj.as(), d_conv_w.as(), d_qkv.as() + 1, d_alpha.as(), d_beta.as(),
        d_dt.as(), d_a.as(), seqs, d_z.as(), d_onorm.as(),
        d_gated.as(), nullptr, kDim, vh, kh, 1, 1e-6f, false, false, st), "reject misaligned qkv");
    {
        p::GdnDecodeA10Seqs bad = seqs;
        bad.rows[0] = 5;
        check_cond(!p::metal_gdn_decode_a10_try(
            d_proj.as(), d_conv_w.as(), d_qkv.as(), d_alpha.as(), d_beta.as(),
            d_dt.as(), d_a.as(), bad, d_z.as(), d_onorm.as(),
            d_gated.as(), nullptr, kDim, vh, kh, 5, 1e-6f, false, false, st), "reject rows > 4");
    }
    {
        p::GdnDecodeA10Seqs bad = seqs;
        bad.state[0] = d_state.as() + 1;
        check_cond(!p::metal_gdn_decode_a10_try(
            d_proj.as(), d_conv_w.as(), d_qkv.as(), d_alpha.as(), d_beta.as(),
            d_dt.as(), d_a.as(), bad, d_z.as(), d_onorm.as(),
            d_gated.as(), nullptr, kDim, vh, kh, 1, 1e-6f, false, false, st), "reject misaligned state");
    }
    {
        p::GdnDecodeA10Seqs bad = seqs;
        bad.snap_state[0] = d_state.as();
        bad.snap_bits[0] = 1u;
        bad.snap_stride = 3u;
        check_cond(!p::metal_gdn_decode_a10_try(
            d_proj.as(), d_conv_w.as(), d_qkv.as(), d_alpha.as(), d_beta.as(),
            d_dt.as(), d_a.as(), bad, d_z.as(), d_onorm.as(),
            d_gated.as(), nullptr, kDim, vh, kh, 1, 1e-6f, false, false, st), "reject misaligned snap_stride");
    }
    std::printf("PASS [tier_gating_and_guards]\n");
}

// Verify Metal graph capture + multi-layer replay under P=8 (back-to-back head_done serialization & reset).
void test_graph_capture_replay(std::mt19937& rng, g::Stream st) {
    const int vh = 32, kh = 16, conv_dim = (2 * kh + vh) * kDim, d_inner = vh * kDim;
    const size_t past_n = size_t(conv_dim) * 3u;
    const size_t state_n = size_t(vh) * kDim * kDim;
    const float eps = 1e-6f;

    p::metal_gdn_decode_a10_warm(st);

    const auto h_proj0 = rand_vec(conv_dim, rng, -0.6f, 0.6f);
    const auto h_proj1 = rand_vec(conv_dim, rng, -0.6f, 0.6f);
    const auto h_cw    = rand_vec(size_t(conv_dim) * 4u, rng, -0.5f, 0.5f);
    const auto h_al0   = rand_vec(vh, rng, -1.0f, 1.0f);
    const auto h_be0   = rand_vec(vh, rng, -1.0f, 1.0f);
    const auto h_al1   = rand_vec(vh, rng, -1.0f, 1.0f);
    const auto h_be1   = rand_vec(vh, rng, -1.0f, 1.0f);
    const auto h_dt    = rand_vec(vh, rng, -0.4f, 0.4f);
    const auto h_a     = rand_vec(vh, rng, -0.7f, -0.05f);
    const auto h_z0    = rand_vec(d_inner, rng, -1.5f, 1.5f);
    const auto h_z1    = rand_vec(d_inner, rng, -1.5f, 1.5f);
    const auto h_onorm = rand_vec(kDim, rng, 0.6f, 1.4f);
    const auto h_p0    = rand_vec(past_n, rng, -0.5f, 0.5f);
    const auto h_s0    = rand_vec(state_n, rng, -0.2f, 0.2f);
    const auto h_p1    = rand_vec(past_n, rng, -0.5f, 0.5f);
    const auto h_s1    = rand_vec(state_n, rng, -0.2f, 0.2f);

    Buffer d_proj0(h_proj0), d_proj1(h_proj1), d_cw(h_cw), d_dt(h_dt), d_a(h_a), d_onorm(h_onorm);
    Buffer d_qkv0(size_t(conv_dim) * 4u), d_qkv1(size_t(conv_dim) * 4u);
    Buffer d_al0(h_al0), d_be0(h_be0), d_al1(h_al1), d_be1(h_be1);
    Buffer d_z0(h_z0), d_z1(h_z1);
    Buffer d_p0(h_p0), d_s0(h_s0), d_p1(h_p1), d_s1(h_s1);
    Buffer d_g0(size_t(d_inner) * 4u), d_g1(size_t(d_inner) * 4u);

    p::GdnDecodeA10Seqs seq0{}, seq1{};
    seq0.n_seqs = 1; seq0.past[0] = d_p0.as(); seq0.state[0] = d_s0.as(); seq0.first[0] = 0; seq0.rows[0] = 1;
    seq1.n_seqs = 1; seq1.past[0] = d_p1.as(); seq1.state[0] = d_s1.as(); seq1.first[0] = 0; seq1.rows[0] = 1;

    g::Graph graph = nullptr;
    g::GraphExec exec = nullptr;
    ck(g::begin_capture(st));
    const bool ok0 = p::metal_gdn_decode_a10_try(
        d_proj0.as(), d_cw.as(), d_qkv0.as(), d_al0.as(), d_be0.as(), d_dt.as(), d_a.as(), seq0,
        d_z0.as(), d_onorm.as(), d_g0.as(), nullptr, kDim, vh, kh, 1, eps, false, false, st);
    const bool ok1 = p::metal_gdn_decode_a10_try(
        d_proj1.as(), d_cw.as(), d_qkv1.as(), d_al1.as(), d_be1.as(), d_dt.as(), d_a.as(), seq1,
        d_z1.as(), d_onorm.as(), d_g1.as(), nullptr, kDim, vh, kh, 1, eps, false, false, st);
    ck(g::end_capture(st, &graph));
    check_cond(ok0 && ok1, "graph capture back-to-back P=8 GDN layers");
    ck(g::graph_instantiate(&exec, graph));

    // Replay twice with reset inputs to verify head_done resets cleanly every launch.
    std::vector<std::vector<float>> ref_p0 = {h_p0}, ref_s0 = {h_s0}, ref_sp, ref_ss;
    std::vector<std::vector<float>> ref_p1 = {h_p1}, ref_s1 = {h_s1};
    std::vector<float> rq0, ra0, rb0, rg0, rq1, ra1, rb1, rg1;
    ref_sp.resize(1); ref_ss.resize(1);
    cpu_gdn_decode_ref(h_proj0, h_cw, h_al0, h_be0, h_dt, h_a, h_z0, h_onorm, {0}, {1}, {0u}, 0,
                       vh, kh, 1, eps, false, false, ref_p0, ref_sp, ref_s0, ref_ss, rq0, ra0, rb0, rg0);
    cpu_gdn_decode_ref(h_proj1, h_cw, h_al1, h_be1, h_dt, h_a, h_z1, h_onorm, {0}, {1}, {0u}, 0,
                       vh, kh, 1, eps, false, false, ref_p1, ref_sp, ref_s1, ref_ss, rq1, ra1, rb1, rg1);

    for (int iter = 0; iter < 2; ++iter) {
        d_al0.put(h_al0.data(), h_al0.size() * 4u);
        d_be0.put(h_be0.data(), h_be0.size() * 4u);
        d_al1.put(h_al1.data(), h_al1.size() * 4u);
        d_be1.put(h_be1.data(), h_be1.size() * 4u);
        d_p0.put(h_p0.data(), h_p0.size() * 4u);
        d_s0.put(h_s0.data(), h_s0.size() * 4u);
        d_p1.put(h_p1.data(), h_p1.size() * 4u);
        d_s1.put(h_s1.data(), h_s1.size() * 4u);
        ck(g::graph_launch(exec, st));
        ck(g::stream_synchronize(st));
        check_max_abs(d_g0.read<float>(d_inner), rg0, 1e-4, "graph_replay_l0_gated");
        check_max_abs(d_g1.read<float>(d_inner), rg1, 1e-4, "graph_replay_l1_gated");
        check_max_abs(d_s0.read<float>(state_n), ref_s0[0], 1e-4, "graph_replay_l0_state");
        check_max_abs(d_s1.read<float>(state_n), ref_s1[0], 1e-4, "graph_replay_l1_state");
    }

    ck(g::graph_exec_destroy(exec));
    ck(g::graph_destroy(graph));
    std::printf("PASS [graph_capture_replay_2x_p8]\n");
}

// Verify per-stream head_done isolation under concurrent/interleaved dual-stream P=8 execution.
void test_dual_stream_p8_isolation(std::mt19937& rng) {
    const int vh = 32, kh = 16, conv_dim = (2 * kh + vh) * kDim, d_inner = vh * kDim;
    const size_t past_n = size_t(conv_dim) * 3u;
    const size_t state_n = size_t(vh) * kDim * kDim;
    const float eps = 1e-6f;
    constexpr int kSteps = 4;

    struct StreamJob {
        g::Stream stream = nullptr;
        std::vector<float> h_cw, h_dt, h_a, h_onorm, h_p, h_s;
        std::vector<std::vector<float>> h_proj, h_al, h_be, h_z;
        std::unique_ptr<Buffer> d_cw, d_dt, d_a, d_onorm, d_p, d_s;
        std::vector<std::unique_ptr<Buffer>> d_proj, d_qkv, d_al, d_be, d_z, d_g;
        std::vector<std::vector<float>> ref_g;
        std::vector<float> ref_p, ref_s;
    };

    StreamJob jobs[2];
    for (int ji = 0; ji < 2; ++ji) {
        auto& J = jobs[ji];
        ck(g::stream_create(&J.stream));
        J.h_cw = rand_vec(size_t(conv_dim) * 4u, rng, -0.5f, 0.5f);
        J.h_dt = rand_vec(vh, rng, -0.4f, 0.4f);
        J.h_a = rand_vec(vh, rng, -0.7f, -0.05f);
        J.h_onorm = rand_vec(kDim, rng, 0.6f, 1.4f);
        J.h_p = rand_vec(past_n, rng, -0.5f, 0.5f);
        J.h_s = rand_vec(state_n, rng, -0.2f, 0.2f);
        J.d_cw = std::make_unique<Buffer>(J.h_cw);
        J.d_dt = std::make_unique<Buffer>(J.h_dt);
        J.d_a = std::make_unique<Buffer>(J.h_a);
        J.d_onorm = std::make_unique<Buffer>(J.h_onorm);
        J.d_p = std::make_unique<Buffer>(J.h_p);
        J.d_s = std::make_unique<Buffer>(J.h_s);

        std::vector<std::vector<float>> cur_p = {J.h_p}, cur_s = {J.h_s}, sp(1), ss(1);
        for (int step = 0; step < kSteps; ++step) {
            J.h_proj.push_back(rand_vec(conv_dim, rng, -0.6f, 0.6f));
            J.h_al.push_back(rand_vec(vh, rng, -1.0f, 1.0f));
            J.h_be.push_back(rand_vec(vh, rng, -1.0f, 1.0f));
            J.h_z.push_back(rand_vec(d_inner, rng, -1.5f, 1.5f));
            J.d_proj.push_back(std::make_unique<Buffer>(J.h_proj.back()));
            J.d_qkv.push_back(std::make_unique<Buffer>(size_t(conv_dim) * 4u));
            J.d_al.push_back(std::make_unique<Buffer>(J.h_al.back()));
            J.d_be.push_back(std::make_unique<Buffer>(J.h_be.back()));
            J.d_z.push_back(std::make_unique<Buffer>(J.h_z.back()));
            J.d_g.push_back(std::make_unique<Buffer>(size_t(d_inner) * 4u));

            std::vector<float> rq, ra, rb, rg;
            cpu_gdn_decode_ref(J.h_proj.back(), J.h_cw, J.h_al.back(), J.h_be.back(), J.h_dt, J.h_a,
                               J.h_z.back(), J.h_onorm, {0}, {1}, {0u}, 0, vh, kh, 1, eps, false, false,
                               cur_p, sp, cur_s, ss, rq, ra, rb, rg);
            J.ref_g.push_back(std::move(rg));
        }
        J.ref_p = std::move(cur_p[0]);
        J.ref_s = std::move(cur_s[0]);
    }

    // Interleave multi-step P=8 dispatches across both streams BEFORE syncing either stream.
    for (int step = 0; step < kSteps; ++step) {
        for (int ji = 0; ji < 2; ++ji) {
            auto& J = jobs[ji];
            p::GdnDecodeA10Seqs seq{};
            seq.n_seqs = 1;
            seq.past[0] = J.d_p->as();
            seq.state[0] = J.d_s->as();
            seq.first[0] = 0;
            seq.rows[0] = 1;
            const bool ok = p::metal_gdn_decode_a10_try(
                J.d_proj[step]->as(), J.d_cw->as(), J.d_qkv[step]->as(),
                J.d_al[step]->as(), J.d_be[step]->as(), J.d_dt->as(), J.d_a->as(), seq,
                J.d_z[step]->as(), J.d_onorm->as(), J.d_g[step]->as(), nullptr,
                kDim, vh, kh, 1, eps, false, false, J.stream);
            check_cond(ok, "dual_stream_p8_isolation launch");
        }
    }
    ck(g::stream_synchronize(jobs[0].stream));
    ck(g::stream_synchronize(jobs[1].stream));

    for (int ji = 0; ji < 2; ++ji) {
        auto& J = jobs[ji];
        for (int step = 0; step < kSteps; ++step) {
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "dual_stream_s%d_step%d_gated", ji, step);
            check_max_abs(J.d_g[step]->read<float>(d_inner), J.ref_g[step], 1e-4, lbl);
        }
        char lp[64], ls[64];
        std::snprintf(lp, sizeof(lp), "dual_stream_s%d_past", ji);
        std::snprintf(ls, sizeof(ls), "dual_stream_s%d_state", ji);
        check_max_abs(J.d_p->read<float>(past_n), J.ref_p, 1e-4, lp);
        check_max_abs(J.d_s->read<float>(state_n), J.ref_s, 1e-4, ls);
        p::metal_gdn_decode_a10_release_stream(J.stream);
        ck(g::stream_destroy(J.stream));
    }
    std::printf("PASS [dual_stream_p8_isolation]\n");
}

// Verify unwarmed Metal graph capture seamlessly degrades P=8 -> P=1 (returns true, exact parity).
void test_unwarmed_capture_p1_fallback(std::mt19937& rng) {
    const int vh = 32, kh = 16, conv_dim = (2 * kh + vh) * kDim, d_inner = vh * kDim;
    const size_t past_n = size_t(conv_dim) * 3u;
    const size_t state_n = size_t(vh) * kDim * kDim;
    const float eps = 1e-6f;

    g::Stream s_unwarmed = nullptr;
    ck(g::stream_create(&s_unwarmed));  // Intentionally NOT warmed via metal_gdn_decode_a10_warm.

    const auto h_cw    = rand_vec(size_t(conv_dim) * 4u, rng, -0.5f, 0.5f);
    const auto h_dt    = rand_vec(vh, rng, -0.4f, 0.4f);
    const auto h_a     = rand_vec(vh, rng, -0.7f, -0.05f);
    const auto h_onorm = rand_vec(kDim, rng, 0.6f, 1.4f);

    // Layer 0: C=1, rows=1, f32 output (would choose P=8, degrades to P=1 during unwarmed capture).
    const auto h_proj0 = rand_vec(conv_dim, rng, -0.6f, 0.6f);
    const auto h_al0   = rand_vec(vh, rng, -1.0f, 1.0f);
    const auto h_be0   = rand_vec(vh, rng, -1.0f, 1.0f);
    const auto h_z0    = rand_vec(d_inner, rng, -1.5f, 1.5f);
    const auto h_p0    = rand_vec(past_n, rng, -0.5f, 0.5f);
    const auto h_s0    = rand_vec(state_n, rng, -0.2f, 0.2f);

    // Layer 1: C=1, rows=2, Q8_1 output with gated_io == nullptr (P=1 path).
    const auto h_proj1 = rand_vec(size_t(2) * conv_dim, rng, -0.6f, 0.6f);
    const auto h_al1   = rand_vec(size_t(2) * vh, rng, -1.0f, 1.0f);
    const auto h_be1   = rand_vec(size_t(2) * vh, rng, -1.0f, 1.0f);
    const auto h_z1    = rand_vec(size_t(2) * d_inner, rng, -1.5f, 1.5f);
    const auto h_p1    = rand_vec(past_n, rng, -0.5f, 0.5f);
    const auto h_s1    = rand_vec(state_n, rng, -0.2f, 0.2f);

    Buffer d_cw(h_cw), d_dt(h_dt), d_a(h_a), d_onorm(h_onorm);
    Buffer d_proj0(h_proj0), d_qkv0(size_t(conv_dim) * 4u), d_al0(h_al0), d_be0(h_be0), d_z0(h_z0);
    Buffer d_p0(h_p0), d_s0(h_s0), d_g0(size_t(d_inner) * 4u);
    const size_t q8_b1 = k::native_q8_1_bytes(d_inner, 2);
    Buffer d_proj1(h_proj1), d_qkv1(size_t(2) * conv_dim * 4u), d_al1(h_al1), d_be1(h_be1), d_z1(h_z1);
    Buffer d_p1(h_p1), d_s1(h_s1), d_q8_1(q8_b1);

    p::GdnDecodeA10Seqs seq0{}, seq1{};
    seq0.n_seqs = 1; seq0.past[0] = d_p0.as(); seq0.state[0] = d_s0.as(); seq0.first[0] = 0; seq0.rows[0] = 1;
    seq1.n_seqs = 1; seq1.past[0] = d_p1.as(); seq1.state[0] = d_s1.as(); seq1.first[0] = 0; seq1.rows[0] = 2;

    g::Graph graph = nullptr;
    g::GraphExec exec = nullptr;
    ck(g::begin_capture(s_unwarmed));
    const bool ok0 = p::metal_gdn_decode_a10_try(
        d_proj0.as(), d_cw.as(), d_qkv0.as(), d_al0.as(), d_be0.as(), d_dt.as(), d_a.as(), seq0,
        d_z0.as(), d_onorm.as(), d_g0.as(), nullptr, kDim, vh, kh, 1, eps, false, false, s_unwarmed);
    const bool ok1 = p::metal_gdn_decode_a10_try(
        d_proj1.as(), d_cw.as(), d_qkv1.as(), d_al1.as(), d_be1.as(), d_dt.as(), d_a.as(), seq1,
        d_z1.as(), d_onorm.as(), nullptr, d_q8_1.ptr, kDim, vh, kh, 2, eps, false, false, s_unwarmed);
    ck(g::end_capture(s_unwarmed, &graph));
    check_cond(ok0 && ok1, "unwarmed capture P=8 -> P=1 fallback returned true");
    ck(g::graph_instantiate(&exec, graph));

    std::vector<std::vector<float>> ref_p0 = {h_p0}, ref_s0 = {h_s0}, ref_p1 = {h_p1}, ref_s1 = {h_s1};
    std::vector<std::vector<float>> sp(1), ss(1);
    std::vector<float> rq0, ra0, rb0, rg0, rq1, ra1, rb1, rg1;
    cpu_gdn_decode_ref(h_proj0, h_cw, h_al0, h_be0, h_dt, h_a, h_z0, h_onorm, {0}, {1}, {0u}, 0,
                       vh, kh, 1, eps, false, false, ref_p0, sp, ref_s0, ss, rq0, ra0, rb0, rg0);
    cpu_gdn_decode_ref(h_proj1, h_cw, h_al1, h_be1, h_dt, h_a, h_z1, h_onorm, {0}, {2}, {0u}, 0,
                       vh, kh, 2, eps, false, false, ref_p1, sp, ref_s1, ss, rq1, ra1, rb1, rg1);

    d_al0.put(h_al0.data(), h_al0.size() * 4u);
    d_be0.put(h_be0.data(), h_be0.size() * 4u);
    d_p0.put(h_p0.data(), h_p0.size() * 4u);
    d_s0.put(h_s0.data(), h_s0.size() * 4u);
    d_al1.put(h_al1.data(), h_al1.size() * 4u);
    d_be1.put(h_be1.data(), h_be1.size() * 4u);
    d_p1.put(h_p1.data(), h_p1.size() * 4u);
    d_s1.put(h_s1.data(), h_s1.size() * 4u);

    ck(g::graph_launch(exec, s_unwarmed));
    ck(g::stream_synchronize(s_unwarmed));

    check_max_abs(d_g0.read<float>(d_inner), rg0, 1e-4, "unwarmed_cap_l0_gated");
    check_max_abs(d_p0.read<float>(past_n), ref_p0[0], 1e-4, "unwarmed_cap_l0_past");
    check_max_abs(d_s0.read<float>(state_n), ref_s0[0], 1e-4, "unwarmed_cap_l0_state");
    check_max_abs(d_p1.read<float>(past_n), ref_p1[0], 1e-4, "unwarmed_cap_l1_past");
    check_max_abs(d_s1.read<float>(state_n), ref_s1[0], 1e-4, "unwarmed_cap_l1_state");

    const auto got_q8 = d_q8_1.read<uint8_t>(q8_b1);
    Buffer d_rg1(rg1), d_q8_ref(q8_b1);
    k::native_quantize_q8_1(d_rg1.as(), d_q8_ref.ptr, d_inner, 2, s_unwarmed);
    ck(g::stream_synchronize(s_unwarmed));
    std::vector<float> got_vals, got_sums, ref_vals, ref_sums;
    dequant_q8_1(got_q8, d_inner, 2, got_vals, got_sums);
    dequant_q8_1(d_q8_ref.read<uint8_t>(q8_b1), d_inner, 2, ref_vals, ref_sums);
    check_max_abs(got_vals, ref_vals, 2e-3, "unwarmed_cap_l1_q8_vals");
    check_max_abs(got_sums, ref_sums, 2e-3, "unwarmed_cap_l1_q8_sums");

    ck(g::graph_exec_destroy(exec));
    ck(g::graph_destroy(graph));
    p::metal_gdn_decode_a10_release_stream(s_unwarmed);
    ck(g::stream_destroy(s_unwarmed));
    std::printf("PASS [unwarmed_capture_p1_fallback]\n");
}

}  // namespace

int main() {
    struct Guard {
        bool prev_opt = g::metal::optimize();
        ~Guard() {
            g::metal::set_optimize(prev_opt);
            md::set_hw_topo_override_for_test(nullptr);
            md::set_metal_autotune_override_for_test(-1);
        }
    } guard;
    g::metal::set_optimize(true);

    g::Stream st = nullptr;
    ck(g::stream_create(&st));
    std::mt19937 rng(20261230u);

    test_tier_gating_and_guards(st);

    const md::MetalHwTopo a10_pro_64g    = make_topo(true, false, 17, 20,  64);
    const md::MetalHwTopo a10_ultra_256g = make_topo(true, false, 17, 64, 256);

    md::set_hw_topo_override_for_test(&a10_pro_64g);
    md::set_metal_autotune_override_for_test(1);

    const std::vector<CaseSpec> cases = {
        // C=1 (P=8: 1*32 = 32 < 128; plus null gated_io -> P=1 fallback)
        {"c1_r1_f32_mod_silu",       32, 16, {1},       {0u},      false, false, false, false},
        {"c1_r1_q8_mod_silu",        32, 16, {1},       {0u},      false, false, true,  false},
        {"c1_r1_q8_null_gated_p1",   32, 16, {1},       {0u},      false, false, true,  true},
        {"c1_r2_snap1_f32",          32, 16, {2},       {0x1u},    false, false, false, false},
        {"c1_r2_snap1_q8",           32, 16, {2},       {0x1u},    false, false, true,  false},
        {"c1_r4_snap5_f32",          32, 16, {4},       {0x5u},    false, false, false, false},
        {"c1_r4_snap5_q8",           32, 16, {4},       {0x5u},    false, false, true,  false},
        {"c1_r2_repeat_sigmoid_f32", 32, 16, {2},       {0x1u},    true,  true,  false, false},
        {"c1_r2_repeat_sigmoid_q8",  32, 16, {2},       {0x1u},    true,  true,  true,  false},
        // C=2, C=3 (P=8: 64, 96 < 128)
        {"c2_mixed_snap_f32",        32, 16, {1, 2},    {0u, 1u},  false, false, false, false},
        {"c2_mixed_snap_q8",         32, 16, {2, 1},    {1u, 0u},  false, false, true,  false},
        {"c3_mixed_snap_f32",        32, 16, {2, 1, 2}, {1u, 0u, 1u}, false, false, false, false},
        {"c3_mixed_snap_q8",         32, 16, {1, 2, 1}, {0u, 1u, 0u}, false, false, true,  false},
        // C=4 (P=1 exact boundary: 4*32 = 128 >= 128)
        {"c4_p1_mixed_snap_f32",     32, 16, {1, 2, 1, 2}, {0u, 1u, 0u, 1u}, false, false, false, false},
        {"c4_p1_mixed_snap_q8",      32, 16, {2, 1, 4, 1}, {1u, 0u, 5u, 0u}, false, false, true,  true},
        {"c4_p1_repeat_sigmoid_f32", 32, 16, {2, 1, 2, 1}, {1u, 0u, 1u, 0u}, true,  true,  false, false},
        // C=16 (P=1 high concurrency: 16*32 = 512 >= 128)
        {"c16_p1_mixed_snap_f32",    32, 16,
         {1, 2, 1, 2, 2, 1, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1},
         {0u, 1u, 0u, 1u, 1u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 1u, 0u, 1u, 0u},
         false, false, false, false},
        {"c16_p1_mixed_snap_q8",     32, 16,
         {2, 1, 2, 1, 1, 2, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2},
         {1u, 0u, 1u, 0u, 0u, 1u, 1u, 0u, 1u, 0u, 0u, 1u, 0u, 1u, 0u, 1u},
         false, false, true, true},
    };
    for (const auto& cs : cases) {
        run_parity_case(cs, rng, st);
    }

    test_graph_capture_replay(rng, st);
    test_dual_stream_p8_isolation(rng);
    test_unwarmed_capture_p1_fallback(rng);

    // Spot-check apple10-ultra-96g+ tier also executes both P=8 and P=1 cleanly.
    md::set_hw_topo_override_for_test(&a10_ultra_256g);
    run_parity_case({"ultra_c1_r2_q8", 32, 16, {2}, {1u}, false, false, true, false}, rng, st);
    run_parity_case({"ultra_c4_p1_f32", 32, 16, {1, 2, 1, 2}, {0u, 1u, 0u, 1u}, false, false, false, false}, rng, st);

    p::metal_gdn_decode_a10_release_stream(st);
    ck(g::stream_destroy(st));

    if (g_fail > 0) {
        std::printf("poly_gdn_decode_a10_parity: %d FAILURE(S)\n", g_fail);
        return 1;
    }
    std::printf("poly_gdn_decode_a10_parity: ALL TESTS PASSED\n");
    return 0;
}
