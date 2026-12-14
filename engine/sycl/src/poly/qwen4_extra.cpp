// engine/sycl/src/poly/qwen4_extra.cpp - Qwen4's opt-in kernels on SYCL: the looped Qwen4 sidecar's cross-pass
// bridges (q4_loop_*: the entry norm and mix, the mixer's combine and the convergence step's rescale) and the MTP draft
// head screened by a 2-bit copy of the output matrix (q4_head2_*, STRATA_QWEN4_DRAFT_HEAD2).  Each kernel is a
// translation of src/poly/qwen4.cu's kernel of the same name (sections 7 and 8), a CUDA block a work-group and a warp
// a sub-group of 32, with the sums in the same order and the head's pick by the same rules (ties to the lower row).
#include "dev.hpp"

#include "poly/qwen4_kernels.hpp"
#include "strata/poly/kernels.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace strata::poly {
namespace {

using namespace strata::sycl_dev;

constexpr float kInf = std::numeric_limits<float>::infinity();

// a launch of 256 work-items a work-group with qwen4.cu's `__shared__ float part[8]`
template <class K> void with_part(void* stream, int blocks, K k) {
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(8), h);
        h.parallel_for(grid(blocks, 1, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
            k(it, part.get_multi_ptr<sycl::access::decorated::no>().get());
        });
    });
}

// qwen4.cu's block_sum_256(): the eight warps' sums added by warp 0 (lanes 8 to 31 add zeros, the butterfly's order),
// its lane 0's result for every thread.  part: 8 floats.
inline float block_sum_256(float v, float* part, const sycl::nd_item<3>& it) {
    const int tid = (int) it.get_local_linear_id();
    const int lane = tid & (WARP - 1), warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    sync_block(it);
    float s = tid < 8 ? part[tid] : 0.0f;
    if (warp == 0) {   // uniform over the sub-group
        s = warp_sum(s);
        if (lane == 0) part[0] = s;
    }
    sync_block(it);
    const float tot = part[0];
    sync_block(it);
    return tot;
}

}  // namespace

// ---- the looped sidecar's bridges (qwen4.cu section 7)

void q4_loop_entry_prep(const float* anchor, const float* s_prev,
                        const float* w_norm_s, const float* w_norm_a,
                        float* cat_in, float* stats,
                        int n_embd, int hc, int rows, float eps, bool s_hat_mul_ref_rms, void* stream) {
    if (rows <= 0) return;
    const int mul_ref = s_hat_mul_ref_rms ? 1 : 0;
    with_part(stream, rows * hc, [=](sycl::nd_item<3> it, float* part) {
        const Cu cu{it};
        const int b = cu.bx();
        const int t = b / hc;
        const int c = b - t * hc;
        const int tid = cu.tx();
        const size_t hc_dim = size_t(hc) * size_t(n_embd);
        const size_t row_off = size_t(t) * hc_dim + size_t(c) * size_t(n_embd);
        const size_t w_off = size_t(c) * size_t(n_embd);
        const float* a_row = anchor + row_off;
        const float* s_row = s_prev + row_off;
        const float* ws = w_norm_s + w_off;
        const float* wa = w_norm_a + w_off;
        float* ns_out = cat_in + size_t(t) * (2 * hc_dim) + size_t(c) * size_t(n_embd);
        float* na_out = ns_out + hc_dim;

        float ss_s = 0.0f, ss_a = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float sv = s_row[d];
            const float av = a_row[d];
            ss_s += sv * sv;
            ss_a += av * av;
        }
        const float rms_s = sycl::sqrt(block_sum_256(ss_s, part, it) / float(n_embd) + eps);
        const float rms_a = sycl::sqrt(block_sum_256(ss_a, part, it) / float(n_embd) + eps);
        const float inv_s = 1.0f / rms_s;
        const float inv_a = 1.0f / rms_a;

        float ss_ns = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float ns = s_row[d] * inv_s * ws[d];
            const float na = a_row[d] * inv_a * wa[d];
            ns_out[d] = ns;
            na_out[d] = na;
            ss_ns += ns * ns;
        }
        const float rms_ns = sycl::sqrt(block_sum_256(ss_ns, part, it) / float(n_embd) + eps);
        if (tid == 0) {
            stats[size_t(b) * 2 + 0] = rms_a;
            stats[size_t(b) * 2 + 1] = mul_ref ? rms_a : (rms_a / rms_ns);
        }
    });
}

void q4_loop_entry_combine(const float* anchor, const float* cat_in, const float* delta, const float* stats,
                           const float* gs_tanh, const float* gm_eff, float* out,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream) {
    if (rows <= 0) return;
    const bool match = delta_rms_match;
    with_part(stream, rows * hc, [=](sycl::nd_item<3> it, float* part) {
        const Cu cu{it};
        const int b = cu.bx();
        const int t = b / hc;
        const int c = b - t * hc;
        const int tid = cu.tx();
        const size_t hc_dim = size_t(hc) * size_t(n_embd);
        const size_t row_off = size_t(t) * hc_dim + size_t(c) * size_t(n_embd);
        const size_t w_off = size_t(c) * size_t(n_embd);
        const float* a_row = anchor + row_off;
        const float* ns_row = cat_in + size_t(t) * (2 * hc_dim) + size_t(c) * size_t(n_embd);
        const float* d_row = delta + row_off;
        const float* gs = gs_tanh + w_off;
        const float* gm = gm_eff + w_off;
        float* o_row = out + row_off;

        const float rms_a = stats[size_t(b) * 2 + 0];
        const float s_hat_scale = stats[size_t(b) * 2 + 1];
        float d_scale = 1.0f;
        if (match) {
            float ss_d = 0.0f;
            for (int d = tid; d < n_embd; d += 256) {
                const float dv = d_row[d];
                ss_d += dv * dv;
            }
            const float rms_d = sycl::sqrt(block_sum_256(ss_d, part, it) / float(n_embd) + eps);
            d_scale = rms_a / rms_d;
        }
        for (int d = tid; d < n_embd; d += 256) {
            const float af = a_row[d];
            const float s_hat = ns_row[d] * s_hat_scale;
            const float dv = d_row[d] * d_scale;
            o_row[d] = af + gs[d] * (s_hat - af) + gm[d] * dv;
        }
    });
}

void q4_loop_mixer_combine(float* x_io, const float* delta,
                           const float* one_plus_dk_eff, const float* gamma_eff,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream) {
    if (rows <= 0) return;
    const bool match = delta_rms_match;
    with_part(stream, rows * hc, [=](sycl::nd_item<3> it, float* part) {
        const Cu cu{it};
        const int b = cu.bx();
        const int t = b / hc;
        const int c = b - t * hc;
        const int tid = cu.tx();
        const size_t hc_dim = size_t(hc) * size_t(n_embd);
        const size_t row_off = size_t(t) * hc_dim + size_t(c) * size_t(n_embd);
        const size_t w_off = size_t(c) * size_t(n_embd);
        float* x_row = x_io + row_off;
        const float* d_row = delta + row_off;
        const float* opdk = one_plus_dk_eff + w_off;
        const float* gam = gamma_eff + w_off;

        float d_scale = 1.0f;
        if (match) {
            float ss_x = 0.0f, ss_d = 0.0f;
            for (int d = tid; d < n_embd; d += 256) {
                const float xv = x_row[d];
                const float dv = d_row[d];
                ss_x += xv * xv;
                ss_d += dv * dv;
            }
            const float rms_x = sycl::sqrt(block_sum_256(ss_x, part, it) / float(n_embd) + eps);
            const float rms_d = sycl::sqrt(block_sum_256(ss_d, part, it) / float(n_embd) + eps);
            d_scale = rms_x / rms_d;
        }
        for (int d = tid; d < n_embd; d += 256) x_row[d] = opdk[d] * x_row[d] + gam[d] * (d_row[d] * d_scale);
    });
}

void q4_loop_cd_hidden(float* s_final, const float* s_ref, float omega,
                       int n_embd, int hc, int rows, bool per_stream, float eps, void* stream) {
    if (rows <= 0 || omega == 0.0f) return;
    const int groups = per_stream ? (rows * hc) : rows;
    const int group_w = per_stream ? n_embd : (hc * n_embd);
    with_part(stream, groups, [=](sycl::nd_item<3> it, float* part) {
        const Cu cu{it};
        const int tid = cu.tx();
        const size_t off = size_t(cu.bx()) * size_t(group_w);
        float* mf = s_final + off;
        const float* rf = s_ref + off;
        float ss_orig = 0.0f, ss_ext = 0.0f;
        for (int i = tid; i < group_w; i += 256) {
            const float m = mf[i];
            const float e = m + omega * (m - rf[i]);
            ss_orig += m * m;
            ss_ext += e * e;
        }
        const float rms_orig = sycl::sqrt(block_sum_256(ss_orig, part, it) / float(group_w) + eps);
        const float rms_ext = sycl::sqrt(block_sum_256(ss_ext, part, it) / float(group_w) + eps);
        const float scale = rms_orig / rms_ext;
        for (int i = tid; i < group_w; i += 256) {
            const float m = mf[i];
            mf[i] = (m + omega * (m - rf[i])) * scale;
        }
    });
}

// ---- The MTP draft head screened by a 2-bit copy of the output matrix (q4_head2_*, qwen4.cu section 8)
//
// A guess only has to be the head's most likely token: the window checks it.  The copy holds each Q6_K row of the
// output matrix as 2-bit levels (l - 1.5) * s with an FP16 scale s a 32 values, 640 bytes a row of 2,048 where the
// row has 1,680: every row is scored from it, the rows near the best are scored again from the Q6_K rows, and the
// best of those is the guess.  Its probability is the softmax's, with the other rows at their copies' scores.  CUDA's
// __expf is its approximate exp; here sycl::native::exp, the device's approximate one (the probability only decides
// whether a guess is offered, not which token it is).

namespace {

constexpr int kH2In = 2048;               // the rows' width (a lane takes 64 values)
constexpr int kH2RowCodes = kH2In / 4;    // bytes of 2-bit codes a row
constexpr int kH2RowScales = kH2In / 32;  // FP16 scales a row
constexpr int kH2BlockRows = 256;         // rows a score block takes (8 warps of 32)
constexpr int kH2Keep = 4;                // candidates a score block keeps
constexpr int kH2Cand = 64;               // rows scored exactly at most
constexpr float kH2Delta = 5.0f;          // a row is scored exactly when its copy's score is within this of the best
constexpr int kNone = 0x7fffffff;

inline float fexp(float x) { return sycl::native::exp(x); }   // CUDA's __expf

// value i (0 .. 255) of a Q6_K block (210 bytes: ql[128], qh[64], scales[16], d)
inline float h2_q6k(const uint8_t* b, int i) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*) (b + 192);
    const float d = half_to_float(uint16_t(b[208] | (uint16_t(b[209]) << 8)));
    const int half = i >> 7, r = i & 127, quad = r >> 5, l = r & 31;
    ql += half * 64;
    qh += half * 32;
    sc += half * 8;
    const int lo = (quad & 1) ? ql[l + 32] : ql[l];
    const int q = ((quad & 2) ? (lo >> 4) : (lo & 0xF)) | (((qh[l] >> (2 * quad)) & 3) << 4);
    return d * (float) sc[(l >> 4) + 2 * quad] * (float) (q - 32);
}

inline int h2_level(float w, float s) { return sycl::min(3, sycl::max(0, (int) sycl::floor(w / s + 2.0f))); }

inline float h2_round_half(float x) { return half_to_float(float_to_half(x)); }   // __half2float(__float2half(x))

// sum over the 16 values of a code word: levels times x
inline float h2_word(uint32_t c, const float* x) {
    float a = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) a = sycl::fma((float) ((c >> (2 * k)) & 3u), x[k], a);
    return a;
}

struct Float2 {   // CUDA's float2 in the scratch: the rows' max and sum of a score block
    float x, y;
};

}  // namespace

size_t q4_head2_bytes(int64_t n_rows) { return (size_t) n_rows * (kH2RowCodes + 2 * kH2RowScales); }

size_t q4_head2_scratch_bytes(int64_t n_rows) {
    const size_t nb = (size_t) ((n_rows + kH2BlockRows - 1) / kH2BlockRows);
    return nb * kH2Keep * (sizeof(float) + sizeof(int32_t)) + nb * sizeof(Float2) + 64;
}

void q4_head2_pack(const void* head_q6k, int n_in, int64_t n_rows, void* copy, void* stream) {
    if (n_in != kH2In) throw std::logic_error("q4_head2_pack: rows of 2,048");
    uint8_t* codes = (uint8_t*) copy;
    uint16_t* scales = (uint16_t*) (codes + (size_t) n_rows * kH2RowCodes);   // FP16 bits
    const int64_t n = n_rows * kH2RowScales;
    const uint8_t* head = (const uint8_t*) head_q6k;
    // q4_head2_pack_kernel: a work-item a 32-value group, the Q6_K group to 2-bit codes and a scale of least squared
    // error among a few, then stretched so the copy's dot products keep the row's length
    q(stream).parallel_for(grid(unsigned((n + 255) / 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const int64_t i = (int64_t) it.get_global_id(2);
        if (i >= n) return;
        const int64_t row = i / kH2RowScales;
        const int g = (int) (i % kH2RowScales);
        const uint8_t* blk = head + (size_t) row * (kH2In / 256) * 210 + (size_t) (g >> 3) * 210;
        float w[32];
        float amax = 1e-9f;
        for (int l = 0; l < 32; ++l) {
            w[l] = h2_q6k(blk, (g & 7) * 32 + l);
            amax = sycl::fmax(amax, sycl::fabs(w[l]));
        }
        float best_s = amax / 1.5f, best_e = kInf;
        for (int t = 0; t < 6; ++t) {
            const float sc = h2_round_half(amax / 1.5f * (1.0f - 0.1f * (float) t));
            float e = 0.0f;
            for (int l = 0; l < 32; ++l) {
                const float r = ((float) h2_level(w[l], sc) - 1.5f) * sc - w[l];
                e += r * r;
            }
            if (e < best_e) best_e = e, best_s = sc;
        }
        const float sh = h2_round_half(best_s);
        float ww = 0.0f, wr = 0.0f;
        uint32_t c0 = 0, c1 = 0;
        for (int l = 0; l < 32; ++l) {
            const int lv = h2_level(w[l], sh);
            const float r = ((float) lv - 1.5f) * sh;
            ww += w[l] * w[l];
            wr += w[l] * r;
            if (l < 16) c0 |= (uint32_t) lv << (2 * l);
            else c1 |= (uint32_t) lv << (2 * (l - 16));
        }
        uint32_t* out = (uint32_t*) (codes + (size_t) row * kH2RowCodes + (size_t) g * 8);
        out[0] = c0;
        out[1] = c1;
        scales[(size_t) row * kH2RowScales + g] = float_to_half(wr > 0.0f ? sh * sycl::sqrt(ww / wr) : sh);
    });
}

void q4_head2_pick(const void* copy, const void* head_q6k, const float* x, int64_t n_rows, void* scratch,
                   Likeliest* out, void* stream) {
    const int nb = (int) ((n_rows + kH2BlockRows - 1) / kH2BlockRows);
    const uint8_t* codes = (const uint8_t*) copy;
    const uint32_t* sc2 = (const uint32_t*) (codes + (size_t) n_rows * kH2RowCodes);
    Float2* part_ms = (Float2*) scratch;
    float* part_val = (float*) (part_ms + nb);
    int32_t* part_idx = (int32_t*) (part_val + (size_t) nb * kH2Keep);
    const sycl::uint4* code4 = (const sycl::uint4*) codes;

    // q4_head2_score_kernel: 8 sub-groups of 32 rows a work-group, a row's copy score by the whole sub-group, lane j
    // keeping row j's; then each work-group's best kH2Keep (the lower row of a tie) and its rows' max and sum of
    // exp(score - max)
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> wv(sycl::range<1>(16), h), wm(sycl::range<1>(8), h), ws(sycl::range<1>(8), h);
        sycl::local_accessor<int, 1> wi(sycl::range<1>(16), h);
        h.parallel_for(grid(nb, 1, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const int tid = (int) it.get_local_id(2);
            const int lane = tid & 31, warp = tid >> 5;
            const int bx = (int) it.get_group(2);
            float xr[64];
#pragma unroll
            for (int k = 0; k < 64; ++k) xr[k] = x[64 * lane + k];
            float gs0 = 0.0f, gs1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 32; ++k) gs0 += xr[k], gs1 += xr[32 + k];
            const int64_t row0 = (int64_t) bx * kH2BlockRows + warp * 32;
            float my = -kInf;
            constexpr int U = 4;   // rows whose loads are out at once
            for (int j0 = 0; j0 < 32; j0 += U) {
                if (row0 + j0 >= n_rows) break;
                sycl::uint4 c[U];
                uint32_t s[U];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const int64_t row = sycl::min(row0 + j0 + u, n_rows - 1);   // (a row past the end: scored, not kept)
                    c[u] = code4[(size_t) row * (kH2RowCodes / 16) + lane];
                    s[u] = sc2[(size_t) row * (kH2RowScales / 2) + lane];
                }
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const float s0 = half_to_float(uint16_t(s[u] & 0xFFFFu));
                    const float s1 = half_to_float(uint16_t(s[u] >> 16));
                    const float a0 = h2_word(c[u].x(), xr) + h2_word(c[u].y(), xr + 16);
                    const float a1 = h2_word(c[u].z(), xr + 32) + h2_word(c[u].w(), xr + 48);
                    float d = s0 * (a0 - 1.5f * gs0) + s1 * (a1 - 1.5f * gs1);
                    d = warp_sum(d);
                    if (lane == j0 + u && row0 + j0 + u < n_rows) my = d;
                }
            }
            const int64_t mine = row0 + lane;
            const float m = warp_max(my);
            const float e = my > -kInf ? fexp(my - m) : 0.0f;
            const float sum = warp_sum(e);
            // the sub-group's two best (the lower row of a tie)
            float v = my;
            for (int k = 0; k < 2; ++k) {
                float bv = v;
                int bi = v > -kInf ? (int) mine : kNone;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = shfl_xor(bv, o);
                    const int oi = shfl_xor(bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
                }
                if (lane == 0) wv[warp * 2 + k] = bv, wi[warp * 2 + k] = bi;
                if (bi == (int) mine) v = -kInf;
            }
            if (lane == 0) wm[warp] = m, ws[warp] = sum;
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                float M = -kInf;
                for (int w = 0; w < 8; ++w) M = sycl::fmax(M, wm[w]);
                float S = 0.0f;
                for (int w = 0; w < 8; ++w)
                    if (wm[w] > -kInf) S += ws[w] * fexp(wm[w] - M);
                part_ms[bx] = Float2{M, S};
                for (int k = 0; k < kH2Keep; ++k) {
                    int b = -1;
                    for (int c = 0; c < 16; ++c)
                        if (wi[c] != kNone && (b < 0 || wv[c] > wv[b] || (wv[c] == wv[b] && wi[c] < wi[b]))) b = c;
                    part_val[(size_t) bx * kH2Keep + k] = b >= 0 ? wv[b] : -kInf;
                    part_idx[(size_t) bx * kH2Keep + k] = b >= 0 ? wi[b] : -1;
                    if (b >= 0) wi[b] = kNone;
                }
            }
        });
    });

    // q4_head2_final_kernel: one work-group of 256, the candidates within kH2Delta of the best copy score (at most
    // kH2Cand, the threshold halved until they fit), scored exactly from the Q6_K rows (a sub-group a row), the best
    // the guess, its probability the softmax's
    const uint8_t* head = (const uint8_t*) head_q6k;
    const int n_parts = nb;
    q(stream).submit([&](sycl::handler& h) {
        // floats: xs[kH2In], red[8], cv[kH2Cand], ev[kH2Cand], thr; ints: ci[kH2Cand], n_c
        sycl::local_accessor<float, 1> lf(sycl::range<1>(kH2In + 8 + 2 * kH2Cand + 1), h);
        sycl::local_accessor<int, 1> li(sycl::range<1>(kH2Cand + 1), h);
        h.parallel_for(grid(1, 1, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
            float* xs = lf.get_multi_ptr<sycl::access::decorated::no>().get();
            float* red = xs + kH2In;
            float* cv = red + 8;
            float* ev = cv + kH2Cand;
            float& thr = ev[kH2Cand];
            int* ci = li.get_multi_ptr<sycl::access::decorated::no>().get();
            int& n_c = ci[kH2Cand];
            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space> nc_at(n_c);
            const int tid = (int) it.get_local_id(2), lane = tid & 31, warp = tid >> 5;
            auto bar = [&] { sycl::group_barrier(it.get_group()); };
            for (int k = tid; k < kH2In; k += 256) xs[k] = x[k];
            // the rows' max and sum
            float M = -kInf;
            for (int p = tid; p < n_parts; p += 256) M = sycl::fmax(M, part_ms[p].x);
            M = warp_max(M);
            if (lane == 0) red[warp] = M;
            bar();
            M = red[0];
            for (int w = 1; w < 8; ++w) M = sycl::fmax(M, red[w]);
            bar();
            float S = 0.0f;
            for (int p = tid; p < n_parts; p += 256)
                if (part_ms[p].x > -kInf) S += part_ms[p].y * fexp(part_ms[p].x - M);
            S = warp_sum(S);
            if (lane == 0) red[warp] = S;
            bar();
            S = 0.0f;
            for (int w = 0; w < 8; ++w) S += red[w];
            // candidates: the copy scores within delta of the best, the delta halved until at most kH2Cand are in it
            const int n_all = n_parts * kH2Keep;
            if (tid == 0) thr = M - kH2Delta;
            bar();
            for (int tries = 0; tries < 12; ++tries) {
                if (tid == 0) n_c = 0;
                bar();
                int cnt = 0;
                for (int k = tid; k < n_all; k += 256) cnt += part_idx[k] >= 0 && part_val[k] >= thr;
                nc_at.fetch_add(cnt);
                bar();
                const bool ok = n_c <= kH2Cand;
                bar();
                if (ok) break;
                if (tid == 0) thr = M - (M - thr) * 0.5f;
                bar();
            }
            if (tid == 0) n_c = 0;
            bar();
            for (int k = tid; k < n_all; k += 256)
                if (part_idx[k] >= 0 && part_val[k] >= thr) {
                    const int at = nc_at.fetch_add(1);
                    if (at < kH2Cand) ci[at] = part_idx[k], cv[at] = part_val[k];
                }
            bar();
            const int nc = sycl::min(n_c, kH2Cand);
            // exact scores
            for (int c = warp; c < nc; c += 8) {
                const uint8_t* row = head + (size_t) ci[c] * (kH2In / 256) * 210;
                float a = 0.0f;
                for (int i = lane; i < kH2In; i += 32) a = sycl::fma(h2_q6k(row + (size_t) (i >> 8) * 210, i & 255), xs[i], a);
                a = warp_sum(a);
                if (lane == 0) ev[c] = a;
            }
            bar();
            if (tid == 0) {
                int b = -1;
                for (int c = 0; c < nc; ++c)
                    if (b < 0 || ev[c] > ev[b] || (ev[c] == ev[b] && ci[c] < ci[b])) b = c;
                if (b < 0) {
                    out->token = 0;
                    out->prob = 0.0f;
                } else {
                    const float Mx = sycl::fmax(M, ev[b]);
                    float Z = S * fexp(M - Mx);
                    for (int c = 0; c < nc; ++c) Z += fexp(ev[c] - Mx) - fexp(cv[c] - Mx);
                    const float top = fexp(ev[b] - Mx);
                    out->token = ci[b];
                    out->prob = top / sycl::fmax(Z, top);
                }
            }
        });
    });
}


// ---- the CUDA engine's switches the shared Qwen4 code asks on SYCL too ----
// STRATA_POLY_BATCH_KV_F16's batched append (the same bits as store_f16() and store_f16_at()) is not on SYCL: the
// two stores write the cache.  q4_qsa_score_tiled() is the CUDA tests' switch of a kernel this port has one form of.
bool q4_batch_kv_f16_enabled() { return false; }
void q4_qsa_score_tiled(bool) {}

}  // namespace strata::poly
