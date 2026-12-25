// metal/src/poly/nemochonk.metal - Native Apple Silicon Metal 4 kernels for Mistral 5 Nano (NemoChonk 95B-A7B).
//
// Compiled in two variants:
//   - "poly_nemochonk"     (pure MSL, all Apple Silicon GPUs)
//   - "poly_nemochonk_mpp" (#define POLY_NEMO_MPP 1, Apple10 Metal 4 NAX matmul2d)
#include <metal_stdlib>
using namespace metal;
#ifdef POLY_NEMO_MPP
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ---- Constants & Helpers ----

constexpr constant float kNemoMxfp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float nemo_mxfp4_decode(uint nib) {
    return kNemoMxfp4Lut[nib & 15u];
}

static inline float nemo_e8m0_to_f32(uchar x) {
    const uint bits = (x == 0u) ? 0x00400000u : (uint(x) << 23u);
    return as_type<float>(bits);
}

static inline float nemo_softplus(float x) {
    return x > 20.0f ? x : log(1.0f + exp(x));
}

static inline float nemo_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline float nemo_sqrelu(float x, float limit) {
    if (x <= 0.0f) return 0.0f;
    const float z = tanh(x / limit) * limit;
    return z * z;
}

static inline float nemo_simd_max(float v) {
    return simd_max(v);
}

static inline uint nemo_ballot(bool pred) {
    return uint(static_cast<simd_vote::vote_t>(simd_ballot(pred)));
}

static inline long nemo_pos_of(device const long* at, long base_pos, int row) {
    return at ? at[row * 2] : (base_pos + long(row));
}

// Q8_1 block writer matching quantized.metal / strata::kernels::native_quantize_q8_1 (36 bytes/32 vals: half2(d, s), char[32]).
static inline void nemo_write_q8_1(device uchar* q8_base, ulong block_idx, uint lane, float xi) {
    const float amax = simd_max(fabs(xi));
    const float sum = simd_sum(xi);
    const float d = (amax > 0.0f && isfinite(amax)) ? (amax / 127.0f) : 0.0f;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = int(rint(xi * inv_d));
    q = clamp(q, -127, 127);
    device uchar* blk = q8_base + block_idx * 36ul;
    if (lane == 0u) {
        const float d_h = clamp(d, -65504.0f, 65504.0f);
        const float s_h = isfinite(sum) ? clamp(sum, -65504.0f, 65504.0f) : 0.0f;
        *reinterpret_cast<device half2*>(blk) = half2(half(d_h), half(s_h));
    }
    reinterpret_cast<device char*>(blk + 4u)[lane] = char(q);
}

// ============================================================================
// 1. HC3 Wide-Residual + Fused RMSNorm + FP16 / Q8_1 Emission
// ============================================================================

struct NemoHc3Args {
    device void* p[15];
    int n_embd;
    int rows;
    float eps;
    float extra_f;
};
static_assert(sizeof(NemoHc3Args) == 136, "NemoHc3Args size");

// p: 0=r, 1=wa, 2=na, 3=wm (opt), 4=nm (opt), 5=xn, 6=xn_h (opt), 7=xq (opt),
//    8=shortcut (opt), 9=short_h (opt), 10=xq_short (opt),
//    11=prev_mix (opt), 12=prev_ww (opt), 13=prev_upd (opt), 14=prev_extra (opt)
// Grid: {rows, 1, 1}, Threads: 256 (8 SGs x 32 lanes). n_embd must be a multiple of 32.
kernel void nemo_hc3_pre_norm(constant NemoHc3Args& a [[buffer(0)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const int row = int(tg);
    if (row >= a.rows) return;
    const int n_embd = a.n_embd;
    const int n_blk = n_embd >> 5;
    device float* p = static_cast<device float*>(a.p[0]) + ulong(row) * 3ul * ulong(n_embd);
    device const float* wa = static_cast<device const float*>(a.p[1]);
    device const float* na = static_cast<device const float*>(a.p[2]);
    device const float* wm = static_cast<device const float*>(a.p[3]);
    device const float* nm = static_cast<device const float*>(a.p[4]);
    const bool dual = (wm != nullptr);
    const bool has_prev = (a.p[11] != nullptr);

    const float wa0 = wa[0], wa1 = wa[1], wa2 = wa[2];
    const float wm0 = dual ? wm[0] : 0.0f;
    const float wm1 = dual ? wm[1] : 0.0f;
    const float wm2 = dual ? wm[2] : 0.0f;

    float pm00 = 0.0f, pm01 = 0.0f, pm02 = 0.0f;
    float pm10 = 0.0f, pm11 = 0.0f, pm12 = 0.0f;
    float pm20 = 0.0f, pm21 = 0.0f, pm22 = 0.0f;
    float pww0 = 0.0f, pww1 = 0.0f, pww2 = 0.0f;
    if (has_prev) {
        device const float* pmix = static_cast<device const float*>(a.p[11]);
        device const float* pww  = static_cast<device const float*>(a.p[12]);
        pm00 = pmix[0]; pm01 = pmix[1]; pm02 = pmix[2];
        pm10 = pmix[3]; pm11 = pmix[4]; pm12 = pmix[5];
        pm20 = pmix[6]; pm21 = pmix[7]; pm22 = pmix[8];
        pww0 = pww[0];  pww1 = pww[1];  pww2 = pww[2];
    }

    device float* xn = static_cast<device float*>(a.p[5]) + ulong(row) * ulong(n_embd);
    device half* xn_h = a.p[6] ? (static_cast<device half*>(a.p[6]) + ulong(row) * ulong(n_embd)) : nullptr;
    device uchar* xq = static_cast<device uchar*>(a.p[7]);
    device float* xs = dual ? (static_cast<device float*>(a.p[8]) + ulong(row) * ulong(n_embd)) : nullptr;
    device half* xs_h = (dual && a.p[9]) ? (static_cast<device half*>(a.p[9]) + ulong(row) * ulong(n_embd)) : nullptr;
    device uchar* xq_s = dual ? static_cast<device uchar*>(a.p[10]) : nullptr;

    threadgroup float red_a[8];
    threadgroup float red_b[8];

    // Fast 1-pass float4 register-cached path (0 Q8_1, reads 3-stream residual ONCE!)
    if (!xq && !xq_s && (n_embd & 3) == 0 && n_embd <= 4096) {
        const int n4 = n_embd >> 2;
        device float4* p4 = reinterpret_cast<device float4*>(p);
        device const float4* pu4 = has_prev ? reinterpret_cast<device const float4*>(
            static_cast<device const float*>(a.p[13]) + ulong(row) * ulong(n_embd)) : nullptr;
        device const float4* pe4 = (has_prev && a.p[14]) ? reinterpret_cast<device const float4*>(
            static_cast<device const float*>(a.p[14]) + ulong(row) * ulong(n_embd)) : nullptr;
        float4 va[4], vb[4];
        float sa = 0.0f, sb = 0.0f;
        int it = 0;
        for (int i = int(tid); i < n4; i += 256, ++it) {
            float4 p0 = p4[i];
            float4 p1 = p4[n4 + i];
            float4 p2 = p4[2 * n4 + i];
            if (has_prev) {
                float4 u = pu4[i];
                if (pe4) u += pe4[i];
                const float4 n0 = fma(float4(pww0), u, fma(float4(pm02), p2, fma(float4(pm01), p1, float4(pm00) * p0)));
                const float4 n1 = fma(float4(pww1), u, fma(float4(pm12), p2, fma(float4(pm11), p1, float4(pm10) * p0)));
                const float4 n2 = fma(float4(pww2), u, fma(float4(pm22), p2, fma(float4(pm21), p1, float4(pm20) * p0)));
                p4[i] = n0; p4[n4 + i] = n1; p4[2 * n4 + i] = n2;
                p0 = n0; p1 = n1; p2 = n2;
            }
            const float4 a4 = fma(float4(wa2), p2, fma(float4(wa1), p1, float4(wa0) * p0));
            va[it] = a4;
            sa += dot(a4, a4);
            if (dual) {
                const float4 b4 = fma(float4(wm2), p2, fma(float4(wm1), p1, float4(wm0) * p0));
                vb[it] = b4;
                sb += dot(b4, b4);
            }
        }
        sa = simd_sum(sa);
        if (lane == 0u) red_a[sg] = sa;
        if (dual) {
            sb = simd_sum(sb);
            if (lane == 0u) red_b[sg] = sb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tot_a = (red_a[0] + red_a[1]) + (red_a[2] + red_a[3]) + (red_a[4] + red_a[5]) + (red_a[6] + red_a[7]);
        const float sca = rsqrt(tot_a / float(n_embd) + a.eps);
        const float scb = dual ? rsqrt(((red_b[0] + red_b[1]) + (red_b[2] + red_b[3]) + (red_b[4] + red_b[5]) + (red_b[6] + red_b[7])) / float(n_embd) + a.eps) : 0.0f;

        device const float4* na4 = reinterpret_cast<device const float4*>(na);
        device const float4* nm4 = reinterpret_cast<device const float4*>(nm);
        device float4* xn4 = reinterpret_cast<device float4*>(xn);
        device half4* xnh4 = reinterpret_cast<device half4*>(xn_h);
        device float4* xs4 = reinterpret_cast<device float4*>(xs);
        device half4* xsh4 = reinterpret_cast<device half4*>(xs_h);

        it = 0;
        for (int i = int(tid); i < n4; i += 256, ++it) {
            const float4 xi = na4 ? (va[it] * sca * na4[i]) : (va[it] * sca);
            xn4[i] = xi;
            if (xnh4) xnh4[i] = half4(clamp(xi, float4(-65504.0f), float4(65504.0f)));
            if (dual) {
                const float4 xsi = nm4 ? (vb[it] * scb * nm4[i]) : (vb[it] * scb);
                xs4[i] = xsi;
                if (xsh4) xsh4[i] = half4(clamp(xsi, float4(-65504.0f), float4(65504.0f)));
            }
        }
        return;
    }

    device const float* pu = has_prev ? (static_cast<device const float*>(a.p[13]) + ulong(row) * ulong(n_embd)) : nullptr;
    device const float* pe = (has_prev && a.p[14]) ? (static_cast<device const float*>(a.p[14]) + ulong(row) * ulong(n_embd)) : nullptr;
    float sa = 0.0f, sb = 0.0f;
    for (int b = int(sg); b < n_blk; b += 8) {
        const int d = (b << 5) + int(lane);
        float p0 = p[d];
        float p1 = p[n_embd + d];
        float p2 = p[2 * n_embd + d];
        if (has_prev) {
            float u = pu[d];
            if (pe) u += pe[d];
            const float n0 = pm00 * p0 + pm01 * p1 + pm02 * p2 + pww0 * u;
            const float n1 = pm10 * p0 + pm11 * p1 + pm12 * p2 + pww1 * u;
            const float n2 = pm20 * p0 + pm21 * p1 + pm22 * p2 + pww2 * u;
            p[d] = n0; p[n_embd + d] = n1; p[2 * n_embd + d] = n2;
            p0 = n0; p1 = n1; p2 = n2;
        }
        const float va = wa0 * p0 + wa1 * p1 + wa2 * p2;
        sa = fma(va, va, sa);
        if (dual) {
            const float vb = wm0 * p0 + wm1 * p1 + wm2 * p2;
            sb = fma(vb, vb, sb);
        }
    }

    sa = simd_sum(sa);
    if (lane == 0u) red_a[sg] = sa;
    if (dual) {
        sb = simd_sum(sb);
        if (lane == 0u) red_b[sg] = sb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_a = (red_a[0] + red_a[1]) + (red_a[2] + red_a[3]) + (red_a[4] + red_a[5]) + (red_a[6] + red_a[7]);
    const float sca = rsqrt(tot_a / float(n_embd) + a.eps);
    float scb = 0.0f;
    if (dual) {
        float tot_b = (red_b[0] + red_b[1]) + (red_b[2] + red_b[3]) + (red_b[4] + red_b[5]) + (red_b[6] + red_b[7]);
        scb = rsqrt(tot_b / float(n_embd) + a.eps);
    }

    for (int b = int(sg); b < n_blk; b += 8) {
        const int d = (b << 5) + int(lane);
        const float p0 = p[d];
        const float p1 = p[n_embd + d];
        const float p2 = p[2 * n_embd + d];
        const float va = wa0 * p0 + wa1 * p1 + wa2 * p2;
        const float xi = na ? (va * sca * na[d]) : (va * sca);
        xn[d] = xi;
        if (xn_h) xn_h[d] = half(clamp(xi, -65504.0f, 65504.0f));
        if (xq) nemo_write_q8_1(xq, ulong(row) * ulong(n_blk) + ulong(b), lane, xi);
        if (dual) {
            const float vb = wm0 * p0 + wm1 * p1 + wm2 * p2;
            const float xsi = nm ? (vb * scb * nm[d]) : (vb * scb);
            xs[d] = xsi;
            if (xs_h) xs_h[d] = half(clamp(xsi, -65504.0f, 65504.0f));
            if (xq_s) nemo_write_q8_1(xq_s, ulong(row) * ulong(n_blk) + ulong(b), lane, xsi);
        }
    }
}

// p: 0=r, 1=mix, 2=w_write, 3=update, 4=wf, 5=nf, 6=xn, 7=xn_h (opt), 8=xq (opt)
// Grid: {rows, 1, 1}, Threads: 256.
kernel void nemo_hc3_write_ffn_norm(constant NemoHc3Args& a [[buffer(0)]],
                                    uint tg [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const int row = int(tg);
    if (row >= a.rows) return;
    const int n_embd = a.n_embd;
    const int n_blk = n_embd >> 5;
    device float* p = static_cast<device float*>(a.p[0]) + ulong(row) * 3ul * ulong(n_embd);
    device const float* mix = static_cast<device const float*>(a.p[1]);
    device const float* ww = static_cast<device const float*>(a.p[2]);
    device const float* upd = static_cast<device const float*>(a.p[3]) + ulong(row) * ulong(n_embd);
    device const float* wf = static_cast<device const float*>(a.p[4]);
    device const float* nf = static_cast<device const float*>(a.p[5]);

    const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float ww0 = ww[0], ww1 = ww[1], ww2 = ww[2];
    const float wf0 = wf[0], wf1 = wf[1], wf2 = wf[2];

    device float* xn = static_cast<device float*>(a.p[6]) + ulong(row) * ulong(n_embd);
    device half* xn_h = a.p[7] ? (static_cast<device half*>(a.p[7]) + ulong(row) * ulong(n_embd)) : nullptr;
    device uchar* xq = static_cast<device uchar*>(a.p[8]);
    threadgroup float red[8];

    // Fast 1-pass float4 register-cached path (0 Q8_1, ZERO readback of r!)
    if (!xq && (n_embd & 3) == 0 && n_embd <= 4096) {
        const int n4 = n_embd >> 2;
        device float4* p4 = reinterpret_cast<device float4*>(p);
        device const float4* u4 = reinterpret_cast<device const float4*>(upd);
        float4 vf[4];
        float ss = 0.0f;
        int it = 0;
        for (int i = int(tid); i < n4; i += 256, ++it) {
            const float4 r0 = p4[i], r1 = p4[n4 + i], r2 = p4[2 * n4 + i];
            const float4 u = u4[i];
            const float4 n0 = fma(float4(ww0), u, fma(float4(m02), r2, fma(float4(m01), r1, float4(m00) * r0)));
            const float4 n1 = fma(float4(ww1), u, fma(float4(m12), r2, fma(float4(m11), r1, float4(m10) * r0)));
            const float4 n2 = fma(float4(ww2), u, fma(float4(m22), r2, fma(float4(m21), r1, float4(m20) * r0)));
            p4[i] = n0;
            p4[n4 + i] = n1;
            p4[2 * n4 + i] = n2;
            const float4 v4 = fma(float4(wf2), n2, fma(float4(wf1), n1, float4(wf0) * n0));
            vf[it] = v4;
            ss += dot(v4, v4);
        }
        ss = simd_sum(ss);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
        const float sc = rsqrt(tot / float(n_embd) + a.eps);

        device const float4* nf4 = reinterpret_cast<device const float4*>(nf);
        device float4* xn4 = reinterpret_cast<device float4*>(xn);
        device half4* xnh4 = reinterpret_cast<device half4*>(xn_h);
        it = 0;
        for (int i = int(tid); i < n4; i += 256, ++it) {
            const float4 xi = nf4 ? (vf[it] * sc * nf4[i]) : (vf[it] * sc);
            xn4[i] = xi;
            if (xnh4) xnh4[i] = half4(clamp(xi, float4(-65504.0f), float4(65504.0f)));
        }
        return;
    }

    float ss = 0.0f;
    for (int b = int(sg); b < n_blk; b += 8) {
        const int d = (b << 5) + int(lane);
        const float r0 = p[d], r1 = p[n_embd + d], r2 = p[2 * n_embd + d];
        const float u = upd[d];
        const float n0 = m00 * r0 + m01 * r1 + m02 * r2 + ww0 * u;
        const float n1 = m10 * r0 + m11 * r1 + m12 * r2 + ww1 * u;
        const float n2 = m20 * r0 + m21 * r1 + m22 * r2 + ww2 * u;
        p[d] = n0;
        p[n_embd + d] = n1;
        p[2 * n_embd + d] = n2;
        const float v = wf0 * n0 + wf1 * n1 + wf2 * n2;
        ss = fma(v, v, ss);
    }

    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float sc = rsqrt(tot / float(n_embd) + a.eps);

    for (int b = int(sg); b < n_blk; b += 8) {
        const int d = (b << 5) + int(lane);
        const float v = wf0 * p[d] + wf1 * p[n_embd + d] + wf2 * p[2 * n_embd + d];
        const float xi = nf ? (v * sc * nf[d]) : (v * sc);
        xn[d] = xi;
        if (xn_h) xn_h[d] = half(clamp(xi, -65504.0f, 65504.0f));
        if (xq) nemo_write_q8_1(xq, ulong(row) * ulong(n_blk) + ulong(b), lane, xi);
    }
}

// p: 0=r, 1=mix, 2=w_write, 3=update, 4=extra (opt)
// Grid: {ceil(n4 / 256), rows, 1} when n_embd%4==0 else {ceil(n_embd / 256), rows, 1}, Threads: 256.
kernel void nemo_hc3_write(constant NemoHc3Args& a [[buffer(0)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const int row = int(tg.y);
    if (row >= a.rows) return;
    const int n_embd = a.n_embd;
    device const float* mix = static_cast<device const float*>(a.p[1]);
    device const float* ww = static_cast<device const float*>(a.p[2]);
    const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float ww0 = ww[0], ww1 = ww[1], ww2 = ww[2];
    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        const int i = int(tg.x * 256u + tid);
        if (i >= n4) return;
        device float4* p4 = reinterpret_cast<device float4*>(static_cast<device float*>(a.p[0]) + ulong(row) * 3ul * ulong(n_embd));
        const ulong uoff = ulong(row) * ulong(n4) + ulong(i);
        float4 u = reinterpret_cast<device const float4*>(a.p[3])[uoff];
        if (a.p[4]) u += reinterpret_cast<device const float4*>(a.p[4])[uoff];
        const float4 r0 = p4[i], r1 = p4[n4 + i], r2 = p4[2 * n4 + i];
        p4[i]          = fma(float4(ww0), u, fma(float4(m02), r2, fma(float4(m01), r1, float4(m00) * r0)));
        p4[n4 + i]     = fma(float4(ww1), u, fma(float4(m12), r2, fma(float4(m11), r1, float4(m10) * r0)));
        p4[2 * n4 + i] = fma(float4(ww2), u, fma(float4(m22), r2, fma(float4(m21), r1, float4(m20) * r0)));
        return;
    }
    const int d = int(tg.x * 256u + tid);
    if (d >= n_embd) return;
    device float* p = static_cast<device float*>(a.p[0]) + ulong(row) * 3ul * ulong(n_embd) + ulong(d);
    const ulong uoff = ulong(row) * ulong(n_embd) + ulong(d);
    float u = static_cast<device const float*>(a.p[3])[uoff];
    if (a.p[4]) u += static_cast<device const float*>(a.p[4])[uoff];
    const float r0 = p[0], r1 = p[n_embd], r2 = p[2 * n_embd];
    p[0]          = m00 * r0 + m01 * r1 + m02 * r2 + ww0 * u;
    p[n_embd]     = m10 * r0 + m11 * r1 + m12 * r2 + ww1 * u;
    p[2 * n_embd] = m20 * r0 + m21 * r1 + m22 * r2 + ww2 * u;
}

// p: 0=r, 1=hc_head_read, 2=out_norm, 3=h_out, 4=h_out_h (opt), 5=h_out_q8 (opt)
// Grid: {rows, 1, 1}, Threads: 256.
kernel void nemo_hc3_head_norm(constant NemoHc3Args& a [[buffer(0)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const int row = int(tg);
    if (row >= a.rows) return;
    const int n_embd = a.n_embd;
    const int n_blk = n_embd >> 5;
    device const float* p = static_cast<device const float*>(a.p[0]) + ulong(row) * 3ul * ulong(n_embd);
    device const float* w = static_cast<device const float*>(a.p[1]);
    device const float* nw = static_cast<device const float*>(a.p[2]);
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    device float* y = static_cast<device float*>(a.p[3]) + ulong(row) * ulong(n_embd);
    device half* yh = a.p[4] ? (static_cast<device half*>(a.p[4]) + ulong(row) * ulong(n_embd)) : nullptr;
    device uchar* yq = static_cast<device uchar*>(a.p[5]);
    threadgroup float red[8];

    if (!yq && (n_embd & 3) == 0 && n_embd <= 4096) {
        const int n4 = n_embd >> 2;
        device const float4* p4 = reinterpret_cast<device const float4*>(p);
        float4 vf[4];
        float ss = 0.0f;
        int it = 0;
        for (int i = int(tid); i < n4; i += 256, ++it) {
            const float4 v4 = fma(float4(w2), p4[2 * n4 + i], fma(float4(w1), p4[n4 + i], float4(w0) * p4[i]));
            vf[it] = v4;
            ss += dot(v4, v4);
        }
        ss = simd_sum(ss);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
        const float sc = rsqrt(tot / float(n_embd) + a.eps);
        device const float4* nw4 = reinterpret_cast<device const float4*>(nw);
        device float4* y4 = reinterpret_cast<device float4*>(y);
        device half4* yh4 = reinterpret_cast<device half4*>(yh);
        it = 0;
        for (int i = int(tid); i < n4; i += 256, ++it) {
            const float4 yi = nw4 ? (vf[it] * sc * nw4[i]) : (vf[it] * sc);
            y4[i] = yi;
            if (yh4) yh4[i] = half4(clamp(yi, float4(-65504.0f), float4(65504.0f)));
        }
        return;
    }

    float ss = 0.0f;
    for (int b = int(sg); b < n_blk; b += 8) {
        const int d = (b << 5) + int(lane);
        const float v = w0 * p[d] + w1 * p[n_embd + d] + w2 * p[2 * n_embd + d];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float sc = rsqrt(tot / float(n_embd) + a.eps);

    for (int b = int(sg); b < n_blk; b += 8) {
        const int d = (b << 5) + int(lane);
        const float v = w0 * p[d] + w1 * p[n_embd + d] + w2 * p[2 * n_embd + d];
        const float yi = nw ? (v * sc * nw[d]) : (v * sc);
        y[d] = yi;
        if (yh) yh[d] = half(clamp(yi, -65504.0f, 65504.0f));
        if (yq) nemo_write_q8_1(yq, ulong(row) * ulong(n_blk) + ulong(b), lane, yi);
    }
}

// Fused residual add (up to 2 addends) + RMSNorm -> F32 + optional FP16 + optional Q8_1 (draft_step!).
// p: 0=x (RW when add_a!=null else R), 1=add_a (opt), 2=add_b (opt), 3=norm_w (opt), 4=out_f32, 5=out_h (opt), 6=out_q8 (opt)
// Grid: {rows, 1, 1}, Threads: 256.
kernel void nemo_add2_rms_norm(constant NemoHc3Args& a [[buffer(0)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const int row = int(tg);
    if (row >= a.rows) return;
    const int n_embd = a.n_embd;
    const int n_blk = n_embd >> 5;
    device float* x = static_cast<device float*>(a.p[0]) + ulong(row) * ulong(n_embd);
    device const float* add_a = a.p[1] ? (static_cast<device const float*>(a.p[1]) + ulong(row) * ulong(n_embd)) : nullptr;
    device const float* add_b = a.p[2] ? (static_cast<device const float*>(a.p[2]) + ulong(row) * ulong(n_embd)) : nullptr;
    device const float* nw = static_cast<device const float*>(a.p[3]);
    device float* y = static_cast<device float*>(a.p[4]) + ulong(row) * ulong(n_embd);
    device half* yh = a.p[5] ? (static_cast<device half*>(a.p[5]) + ulong(row) * ulong(n_embd)) : nullptr;
    device uchar* yq = static_cast<device uchar*>(a.p[6]);
    threadgroup float red[8];

    if (!yq && (n_embd & 3) == 0 && n_embd <= 4096) {
        const int n4 = n_embd >> 2;
        device float4* x4 = reinterpret_cast<device float4*>(x);
        device const float4* a4 = reinterpret_cast<device const float4*>(add_a);
        device const float4* b4 = reinterpret_cast<device const float4*>(add_b);
        float4 vf[4];
        float ss = 0.0f;
        int it = 0;
        for (int i = int(tid); i < n4; i += 256, ++it) {
            float4 v = x4[i];
            if (a4) v += a4[i];
            if (b4) v += b4[i];
            if (a4 || b4) x4[i] = v;
            vf[it] = v;
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
        const float sc = rsqrt(tot / float(n_embd) + a.eps);
        device const float4* nw4 = reinterpret_cast<device const float4*>(nw);
        device float4* y4 = reinterpret_cast<device float4*>(y);
        device half4* yh4 = reinterpret_cast<device half4*>(yh);
        it = 0;
        for (int i = int(tid); i < n4; i += 256, ++it) {
            const float4 yi = nw4 ? (vf[it] * sc * nw4[i]) : (vf[it] * sc);
            y4[i] = yi;
            if (yh4) yh4[i] = half4(clamp(yi, float4(-65504.0f), float4(65504.0f)));
        }
        return;
    }

    float ss = 0.0f;
    for (int b = int(sg); b < n_blk; b += 8) {
        const int d = (b << 5) + int(lane);
        float v = x[d];
        if (add_a) v += add_a[d];
        if (add_b) v += add_b[d];
        if (add_a || add_b) x[d] = v;
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float sc = rsqrt(tot / float(n_embd) + a.eps);

    for (int b = int(sg); b < n_blk; b += 8) {
        const int d = (b << 5) + int(lane);
        const float yi = nw ? (x[d] * sc * nw[d]) : (x[d] * sc);
        y[d] = yi;
        if (yh) yh[d] = half(clamp(yi, -65504.0f, 65504.0f));
        if (yq) nemo_write_q8_1(yq, ulong(row) * ulong(n_blk) + ulong(b), lane, yi);
    }
}

// Fused MTP embed + hidden RMSNorm concatenation -> [rows, 2 * n_embd] (F32 + optional FP16 + optional Q8_1).
// p: 0=emb, 1=hid, 2=d_enorm (opt), 3=d_hnorm (opt), 4=out_f32, 5=out_h (opt), 6=out_q8 (opt)
// Grid: {rows, 2, 1}, Threads: 256. tg.y==0 normalizes emb -> slot 0, tg.y==1 normalizes hid -> slot 1.
kernel void nemo_mtp_eh_concat(constant NemoHc3Args& a [[buffer(0)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const int row = int(tg.x);
    const int side = int(tg.y);
    if (row >= a.rows || side >= 2) return;
    const int n_embd = a.n_embd;
    const int n_blk = n_embd >> 5;
    const ulong in_off = ulong(row) * ulong(n_embd);
    const ulong out_slot = ulong(row * 2 + side);
    device const float* src = static_cast<device const float*>(side == 0 ? a.p[0] : a.p[1]) + in_off;
    device const float* nw  = static_cast<device const float*>(side == 0 ? a.p[2] : a.p[3]);
    device float* y   = static_cast<device float*>(a.p[4]) + out_slot * ulong(n_embd);
    device half*  yh  = a.p[5] ? (static_cast<device half*>(a.p[5]) + out_slot * ulong(n_embd)) : nullptr;
    device uchar* yq  = static_cast<device uchar*>(a.p[6]);
    threadgroup float red[8];

    if (!yq && (n_embd & 3) == 0 && n_embd <= 4096) {
        const int n4 = n_embd >> 2;
        device const float4* s4 = reinterpret_cast<device const float4*>(src);
        float4 vf[4];
        float ss = 0.0f;
        int it = 0;
        for (int i = int(tid); i < n4; i += 256, ++it) {
            const float4 v = s4[i];
            vf[it] = v;
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
        const float sc = rsqrt(tot / float(n_embd) + a.eps);
        device const float4* nw4 = reinterpret_cast<device const float4*>(nw);
        device float4* y4 = reinterpret_cast<device float4*>(y);
        device half4* yh4 = reinterpret_cast<device half4*>(yh);
        it = 0;
        for (int i = int(tid); i < n4; i += 256, ++it) {
            const float4 yi = nw4 ? (vf[it] * sc * nw4[i]) : (vf[it] * sc);
            y4[i] = yi;
            if (yh4) yh4[i] = half4(clamp(yi, float4(-65504.0f), float4(65504.0f)));
        }
        return;
    }

    float ss = 0.0f;
    for (int b = int(sg); b < n_blk; b += 8) {
        const int d = (b << 5) + int(lane);
        const float v = src[d];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float sc = rsqrt(tot / float(n_embd) + a.eps);

    for (int b = int(sg); b < n_blk; b += 8) {
        const int d = (b << 5) + int(lane);
        const float yi = nw ? (src[d] * sc * nw[d]) : (src[d] * sc);
        y[d] = yi;
        if (yh) yh[d] = half(clamp(yi, -65504.0f, 65504.0f));
        if (yq) nemo_write_q8_1(yq, out_slot * ulong(n_blk) + ulong(b), lane, yi);
    }
}

// Single-read dual RMSNorm from x -> (out_a, out_ah, out_aq) AND (out_b, out_bh, out_bq) (draft blk.40 attn + shortcut!).
// p: 0=x, 1=nw_a (opt), 2=nw_b (opt), 3=out_a, 4=out_ah (opt), 5=out_aq (opt), 6=out_b, 7=out_bh (opt), 8=out_bq (opt)
// Grid: {rows, 1, 1}, Threads: 256.
kernel void nemo_dual_rms_norm(constant NemoHc3Args& a [[buffer(0)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const int row = int(tg);
    if (row >= a.rows) return;
    const int n_embd = a.n_embd;
    const int n_blk = n_embd >> 5;
    const ulong off = ulong(row) * ulong(n_embd);
    device const float* x   = static_cast<device const float*>(a.p[0]) + off;
    device const float* nwa = static_cast<device const float*>(a.p[1]);
    device const float* nwb = static_cast<device const float*>(a.p[2]);
    device float* oa  = static_cast<device float*>(a.p[3]) + off;
    device half*  oah = a.p[4] ? (static_cast<device half*>(a.p[4]) + off) : nullptr;
    device uchar* oaq = static_cast<device uchar*>(a.p[5]);
    device float* ob  = static_cast<device float*>(a.p[6]) + off;
    device half*  obh = a.p[7] ? (static_cast<device half*>(a.p[7]) + off) : nullptr;
    device uchar* obq = static_cast<device uchar*>(a.p[8]);
    threadgroup float red[8];

    if (!oaq && !obq && (n_embd & 3) == 0 && n_embd <= 4096) {
        const int n4 = n_embd >> 2;
        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        float4 vf[4];
        float ss = 0.0f;
        int it = 0;
        for (int i = int(tid); i < n4; i += 256, ++it) {
            const float4 v = x4[i];
            vf[it] = v;
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
        const float sc = rsqrt(tot / float(n_embd) + a.eps);

        device const float4* nwa4 = reinterpret_cast<device const float4*>(nwa);
        device const float4* nwb4 = reinterpret_cast<device const float4*>(nwb);
        device float4* oa4 = reinterpret_cast<device float4*>(oa);
        device half4* oah4 = reinterpret_cast<device half4*>(oah);
        device float4* ob4 = reinterpret_cast<device float4*>(ob);
        device half4* obh4 = reinterpret_cast<device half4*>(obh);
        it = 0;
        for (int i = int(tid); i < n4; i += 256, ++it) {
            const float4 base = vf[it] * sc;
            const float4 ya = nwa4 ? (base * nwa4[i]) : base;
            const float4 yb = nwb4 ? (base * nwb4[i]) : base;
            oa4[i] = ya;
            ob4[i] = yb;
            if (oah4) oah4[i] = half4(clamp(ya, float4(-65504.0f), float4(65504.0f)));
            if (obh4) obh4[i] = half4(clamp(yb, float4(-65504.0f), float4(65504.0f)));
        }
        return;
    }

    float ss = 0.0f;
    for (int b = int(sg); b < n_blk; b += 8) {
        const int d = (b << 5) + int(lane);
        const float v = x[d];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float sc = rsqrt(tot / float(n_embd) + a.eps);

    for (int b = int(sg); b < n_blk; b += 8) {
        const int d = (b << 5) + int(lane);
        const float base = x[d] * sc;
        const float ya = nwa ? (base * nwa[d]) : base;
        const float yb = nwb ? (base * nwb[d]) : base;
        oa[d] = ya;
        ob[d] = yb;
        if (oah) oah[d] = half(clamp(ya, -65504.0f, 65504.0f));
        if (obh) obh[d] = half(clamp(yb, -65504.0f, 65504.0f));
        if (oaq) nemo_write_q8_1(oaq, ulong(row) * ulong(n_blk) + ulong(b), lane, ya);
        if (obq) nemo_write_q8_1(obq, ulong(row) * ulong(n_blk) + ulong(b), lane, yb);
    }
}

// Squared-ReLU with tanh clamp + optional FP16 and Q8_1 emission.
// p: 0=x, 1=y (opt, may alias x), 2=y_h (opt), 3=y_q8 (opt)
// Grid: {ceil(n_total / 256), 1, 1}, Threads: 256 (8 SGs x 32 lanes). n_total multiple of 32 when y_q8 != nullptr.
kernel void nemo_sqrelu_clamp(constant NemoHc3Args& a [[buffer(0)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint blk = tg * 8u + sg;
    const int idx = int((blk << 5) + lane);
    if (idx >= a.n_embd) return;
    const float x = static_cast<device const float*>(a.p[0])[idx];
    const float y = nemo_sqrelu(x, a.extra_f);
    if (a.p[1]) static_cast<device float*>(a.p[1])[idx] = y;
    if (a.p[2]) static_cast<device half*>(a.p[2])[idx] = half(clamp(y, -65504.0f, 65504.0f));
    if (a.p[3]) nemo_write_q8_1(static_cast<device uchar*>(a.p[3]), ulong(blk), lane, y);
}

// ============================================================================
// 2. Fused Single-Dispatch Gated DeltaProduct (GDP)
//    conv4+SiLU(Q,K,V) + L2-norm(Q,K) + 3-step Householder recurrence +
//    snapshot(conv & state) + last-TG coherent conv writeback +
//    per-head SiLU-gate RMSNorm -> F32 + optional FP16 + optional Q8_1.
// ============================================================================

struct NemoGdpArgs {
    device const float* q_in;           // [rows, heads * dim]
    device const float* k_in;           // [rows, r * heads * dim]
    device const float* v_in;           // [rows, r * heads * v_dim]
    device const float* gate_in;        // [rows, heads * v_dim]
    device const float* alpha_in;       // [rows, heads]
    device const float* beta_in;        // [rows, r * heads]
    device const float* conv_w;         // [gdp_channels, 4]
    device const float* ssm_dt;         // [heads]
    device const float* ssm_a;          // [heads]
    device const float* ssm_norm;       // [heads * v_dim]
    device float* conv_state;           // [gdp_channels, 3]
    device float* gdp_state;            // [heads, v_dim, dim]
    coherent(device) device float* gdp_o; // [rows, heads * v_dim]
    device float* out_f32;              // [rows, heads * v_dim]
    device half* out_h;                 // [rows, heads * v_dim] (opt)
    device uchar* out_q8;               // Q8_1 [rows, heads * v_dim / 32] (opt)
    device float* snap_conv;            // (opt)
    device float* snap_state;           // (opt)
    device atomic_uint* head_done;      // [heads] zero-initialized
    device float* ro_buf;               // (opt) non-null => read-only verify stash
    ulong snap_stride;
    ulong ro_row_stride;                // floats per row in ro_buf
    int rows;
    int heads;
    int dim;
    int v_dim;
    int r;
    float eps;
    uint snaps;
    uint pad;
};
static_assert(sizeof(NemoGdpArgs) == 208, "NemoGdpArgs size");

template <int P_SPLIT, int DIM, int NSG = 4>
kernel void nemo_gdp_fused_t(constant NemoGdpArgs& a [[buffer(0)]],
                             uint tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    constexpr int PER = DIM / 32;
    const int heads = a.heads;
    const int v_dim = a.v_dim;
    const int r_steps = a.r;  // 3
    const int rows = a.rows;
    const bool is_ro = (a.ro_buf != nullptr);

    const int h = int(tg) / P_SPLIT;
    const int p = int(tg) - h * P_SPLIT;
    if (h >= heads) return;

    const int cols_per_tg = v_dim / P_SPLIT;
    const int j_tg0 = p * cols_per_tg;
    const int cols_per_sg = cols_per_tg / NSG;
    const int j_sg0 = j_tg0 + int(sg) * cols_per_sg;

    const ulong q_ch = ulong(heads) * ulong(DIM);
    const ulong k_ch = ulong(r_steps) * q_ch;
    const ulong hv = ulong(heads) * ulong(v_dim);
    const ulong v_ch = ulong(r_steps) * hv;
    // ro_buf per-row offsets (all multiples of 32 floats):
    const ulong ro_off_rk = q_ch;
    const ulong ro_off_rv = q_ch + k_ch;
    const ulong ro_off_kn = q_ch + k_ch + v_ch;
    const ulong ro_off_vs = q_ch + 2ul * k_ch + v_ch;
    const ulong ro_off_g0 = q_ch + 2ul * k_ch + 2ul * v_ch;
    const ulong ro_off_bt = ro_off_g0 + ulong(heads);

    // Conv weights & state base pointers
    device const float* wq_base = a.conv_w;
    device const float* wk_base = a.conv_w + 4ul * q_ch;
    device const float* wv_base = a.conv_w + 4ul * (q_ch + k_ch);
    device float* sq_base = a.conv_state;
    device float* sk_base = a.conv_state + 3ul * q_ch;
    device float* sv_base = a.conv_state + 3ul * (q_ch + k_ch);

    // Preload Q & K conv weights and initial state (first 4 SGs = 128 threads cover DIM)
    constexpr int QK_ITERS = (DIM > 128) ? (DIM / 128) : 1;
    float qw[QK_ITERS][4], qs[QK_ITERS][3];
    float kw[QK_ITERS][3][4], ks_st[QK_ITERS][3][3];
    if (sg < 4u) {
#pragma clang loop unroll(full)
        for (int it = 0; it < QK_ITERS; ++it) {
            const int d = it * 128 + int(tid);
            if (d < DIM) {
                const ulong cq = ulong(h) * ulong(DIM) + ulong(d);
                const float4 wq4 = *reinterpret_cast<device const float4*>(wq_base + cq * 4ul);
                qw[it][0] = wq4.x; qw[it][1] = wq4.y; qw[it][2] = wq4.z; qw[it][3] = wq4.w;
                qs[it][0] = sq_base[cq * 3ul + 0ul];
                qs[it][1] = sq_base[cq * 3ul + 1ul];
                qs[it][2] = sq_base[cq * 3ul + 2ul];
                for (int u = 0; u < 3; ++u) {
                    const ulong ck = (ulong(u) * ulong(heads) + ulong(h)) * ulong(DIM) + ulong(d);
                    const float4 wk4 = *reinterpret_cast<device const float4*>(wk_base + ck * 4ul);
                    kw[it][u][0] = wk4.x; kw[it][u][1] = wk4.y; kw[it][u][2] = wk4.z; kw[it][u][3] = wk4.w;
                    ks_st[it][u][0] = sk_base[ck * 3ul + 0ul];
                    ks_st[it][u][1] = sk_base[ck * 3ul + 1ul];
                    ks_st[it][u][2] = sk_base[ck * 3ul + 2ul];
                }
            }
        }
    }

    // Preload V conv weights & state
    float vw[3][4], vs[3][3];
    const bool owns_v = (int(lane) < cols_per_sg);
    const int my_j = j_sg0 + int(lane);
    if (owns_v) {
        for (int u = 0; u < 3; ++u) {
            const ulong cv = (ulong(u) * ulong(heads) + ulong(h)) * ulong(v_dim) + ulong(my_j);
            const float4 wv4 = *reinterpret_cast<device const float4*>(wv_base + cv * 4ul);
            vw[u][0] = wv4.x; vw[u][1] = wv4.y; vw[u][2] = wv4.z; vw[u][3] = wv4.w;
            vs[u][0] = sv_base[cv * 3ul + 0ul];
            vs[u][1] = sv_base[cv * 3ul + 1ul];
            vs[u][2] = sv_base[cv * 3ul + 2ul];
        }
    }

    // Preload GDP state columns (128-bit coalesced float4 when DIM == 128!)
    constexpr int MAX_COLS_SG = (P_SPLIT * NSG >= 64) ? 1 : ((P_SPLIT * NSG >= 32) ? 2 : ((P_SPLIT * NSG >= 16) ? 4 : 8));
    float4 st4[MAX_COLS_SG];
    float st_c[(DIM == 128) ? 1 : MAX_COLS_SG][(DIM == 128) ? 1 : PER];
    if constexpr (DIM == 128) {
        for (int c = 0; c < cols_per_sg; ++c) {
            device const float* col_ptr = a.gdp_state + ((ulong(h) * ulong(v_dim) + ulong(j_sg0 + c)) * 128ul);
            st4[c] = reinterpret_cast<device const float4*>(col_ptr)[lane];
        }
    } else {
        for (int c = 0; c < cols_per_sg; ++c) {
            device const float* col_ptr = a.gdp_state + ((ulong(h) * ulong(v_dim) + ulong(j_sg0 + c)) * ulong(DIM));
#pragma clang loop unroll(full)
            for (int k = 0; k < PER; ++k) st_c[c][k] = col_ptr[int(lane) + k * 32];
        }
    }

    threadgroup float4 s_q4[DIM / 4];
    threadgroup float4 s_k4[3][DIM / 4];
    threadgroup float* s_q = reinterpret_cast<threadgroup float*>(s_q4);
    threadgroup float s_red[4][4];
    threadgroup float s_v[NSG][8];
    threadgroup uint s_is_last;

    const float dt_h = a.ssm_dt[h];
    const float a_h = a.ssm_a[h];
    const float q_extra = rsqrt(float(DIM));

    for (int t = 0; t < rows; ++t) {
        const bool do_snap = !is_ro && (a.snap_state != nullptr) && (t < 32) && (((a.snaps >> uint(t)) & 1u) != 0u);
        const ulong snap_slot = do_snap ? ulong(popcount(a.snaps & ((1u << uint(t)) - 1u))) : 0ul;
        const ulong snap_off = snap_slot * a.snap_stride;
        device float* ro_row = is_ro ? (a.ro_buf + ulong(t) * a.ro_row_stride) : nullptr;

        // 1) Conv4+SiLU + L2 norm for Q and all 3 K updates (first 4 SGs, 1 single barrier for all 4 norms!)
        if (sg < 4u) {
            float q_ss = 0.0f;
            float k_ss[3] = {0.0f, 0.0f, 0.0f};
#pragma clang loop unroll(full)
            for (int it = 0; it < QK_ITERS; ++it) {
                const int d = it * 128 + int(tid);
                if (d < DIM) {
                    const float xq = a.q_in[ulong(t) * q_ch + ulong(h) * ulong(DIM) + ulong(d)];
                    float yq = fma(xq, qw[it][3], fma(qs[it][2], qw[it][2], fma(qs[it][1], qw[it][1], qs[it][0] * qw[it][0])));
                    yq = nemo_silu(yq);
                    qs[it][0] = qs[it][1]; qs[it][1] = qs[it][2]; qs[it][2] = xq;
                    s_q[d] = yq;
                    q_ss = fma(yq, yq, q_ss);
                    if (is_ro && p == 0) {
                        ro_row[ulong(h) * ulong(DIM) + ulong(d)] = xq;
                    }
                    if (do_snap && p == 0 && a.snap_conv) {
                        const ulong cq = ulong(h) * ulong(DIM) + ulong(d);
                        device float* sc = a.snap_conv + snap_off + cq * 3ul;
                        sc[0] = qs[it][0]; sc[1] = qs[it][1]; sc[2] = qs[it][2];
                    }
                    for (int u = 0; u < 3; ++u) {
                        const float xk = a.k_in[(ulong(t) * 3ul + ulong(u)) * q_ch + ulong(h) * ulong(DIM) + ulong(d)];
                        float yk = fma(xk, kw[it][u][3], fma(ks_st[it][u][2], kw[it][u][2], fma(ks_st[it][u][1], kw[it][u][1], ks_st[it][u][0] * kw[it][u][0])));
                        yk = nemo_silu(yk);
                        ks_st[it][u][0] = ks_st[it][u][1]; ks_st[it][u][1] = ks_st[it][u][2]; ks_st[it][u][2] = xk;
                        reinterpret_cast<threadgroup float*>(s_k4[u])[d] = yk;
                        k_ss[u] = fma(yk, yk, k_ss[u]);
                        if (is_ro && p == 0) {
                            ro_row[ro_off_rk + (ulong(u) * ulong(heads) + ulong(h)) * ulong(DIM) + ulong(d)] = xk;
                        }
                        if (do_snap && p == 0 && a.snap_conv) {
                            const ulong ck = (ulong(u) * ulong(heads) + ulong(h)) * ulong(DIM) + ulong(d);
                            device float* sc = a.snap_conv + snap_off + 3ul * q_ch + ck * 3ul;
                            sc[0] = ks_st[it][u][0]; sc[1] = ks_st[it][u][1]; sc[2] = ks_st[it][u][2];
                        }
                    }
                }
            }

            q_ss = simd_sum(q_ss);
            const float k0_s = simd_sum(k_ss[0]);
            const float k1_s = simd_sum(k_ss[1]);
            const float k2_s = simd_sum(k_ss[2]);
            if (lane == 0u) {
                s_red[0][sg] = q_ss;
                s_red[1][sg] = k0_s;
                s_red[2][sg] = k1_s;
                s_red[3][sg] = k2_s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < 4u) {
            const float q_inv  = q_extra * rsqrt((s_red[0][0] + s_red[0][1]) + (s_red[0][2] + s_red[0][3]) + 1e-6f);
            const float k_inv0 = rsqrt((s_red[1][0] + s_red[1][1]) + (s_red[1][2] + s_red[1][3]) + 1e-6f);
            const float k_inv1 = rsqrt((s_red[2][0] + s_red[2][1]) + (s_red[2][2] + s_red[2][3]) + 1e-6f);
            const float k_inv2 = rsqrt((s_red[3][0] + s_red[3][1]) + (s_red[3][2] + s_red[3][3]) + 1e-6f);

#pragma clang loop unroll(full)
            for (int it = 0; it < QK_ITERS; ++it) {
                const int d = it * 128 + int(tid);
                if (d < DIM) {
                    s_q[d] *= q_inv;
                    const float kn0 = reinterpret_cast<threadgroup float*>(s_k4[0])[d] * k_inv0;
                    const float kn1 = reinterpret_cast<threadgroup float*>(s_k4[1])[d] * k_inv1;
                    const float kn2 = reinterpret_cast<threadgroup float*>(s_k4[2])[d] * k_inv2;
                    reinterpret_cast<threadgroup float*>(s_k4[0])[d] = kn0;
                    reinterpret_cast<threadgroup float*>(s_k4[1])[d] = kn1;
                    reinterpret_cast<threadgroup float*>(s_k4[2])[d] = kn2;
                    if (is_ro && p == 0) {
                        ro_row[ro_off_kn + (0ul * ulong(heads) + ulong(h)) * ulong(DIM) + ulong(d)] = kn0;
                        ro_row[ro_off_kn + (1ul * ulong(heads) + ulong(h)) * ulong(DIM) + ulong(d)] = kn1;
                        ro_row[ro_off_kn + (2ul * ulong(heads) + ulong(h)) * ulong(DIM) + ulong(d)] = kn2;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2) Decay g0 and 3-step Householder recurrence
        const float g0 = exp(nemo_softplus(a.alpha_in[ulong(t) * ulong(heads) + ulong(h)] + dt_h) * a_h);
        if (is_ro && p == 0 && tid == 0u) ro_row[ro_off_g0 + ulong(h)] = g0;
        const float4 qv4 = (DIM == 128) ? s_q4[lane] : float4(0.0f);

        for (int u = 0; u < 3; ++u) {
            if (owns_v) {
                const float xv = a.v_in[(ulong(t) * 3ul + ulong(u)) * hv + ulong(h) * ulong(v_dim) + ulong(my_j)];
                float yv = fma(xv, vw[u][3], fma(vs[u][2], vw[u][2], fma(vs[u][1], vw[u][1], vs[u][0] * vw[u][0])));
                yv = nemo_silu(yv);
                vs[u][0] = vs[u][1]; vs[u][1] = vs[u][2]; vs[u][2] = xv;
                s_v[sg][lane] = yv;
                if (is_ro) {
                    const ulong cv = (ulong(u) * ulong(heads) + ulong(h)) * ulong(v_dim) + ulong(my_j);
                    ro_row[ro_off_rv + cv] = xv;
                    ro_row[ro_off_vs + cv] = yv;
                }
                if (do_snap && a.snap_conv) {
                    const ulong cv = (ulong(u) * ulong(heads) + ulong(h)) * ulong(v_dim) + ulong(my_j);
                    device float* sc = a.snap_conv + snap_off + 3ul * (q_ch + k_ch) + cv * 3ul;
                    sc[0] = vs[u][0]; sc[1] = vs[u][1]; sc[2] = vs[u][2];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const float decay = (u == 0) ? g0 : 1.0f;
            const float bt = 1.0f / (1.0f + exp(-a.beta_in[(ulong(t) * 3ul + ulong(u)) * ulong(heads) + ulong(h)]));
            if (is_ro && p == 0 && tid == 0u) ro_row[ro_off_bt + ulong(u) * ulong(heads) + ulong(h)] = bt;

            if constexpr (DIM == 128) {
                const float4 kv4 = s_k4[u][lane];
#pragma clang loop unroll(full)
                for (int c = 0; c < cols_per_sg; ++c) {
                    const float sk = simd_sum(dot(st4[c], kv4)) * decay;
                    const float delta = (s_v[sg][c] - sk) * bt;
                    st4[c] = fma(float4(decay), st4[c], kv4 * delta);
                    if (u == 2) {
                        const float o = simd_sum(dot(st4[c], qv4));
                        if (lane == 0u) {
                            a.gdp_o[ulong(t) * hv + ulong(h) * ulong(v_dim) + ulong(j_sg0 + c)] = o;
                        }
                        if (do_snap) {
                            device float* sd = a.snap_state + snap_off +
                                               ((ulong(h) * ulong(v_dim) + ulong(j_sg0 + c)) * 128ul);
                            reinterpret_cast<device float4*>(sd)[lane] = st4[c];
                        }
                    }
                }
            } else {
                threadgroup const float* s_ku = reinterpret_cast<threadgroup const float*>(s_k4[u]);
                float kv[PER];
#pragma clang loop unroll(full)
                for (int k = 0; k < PER; ++k) kv[k] = s_ku[int(lane) + k * 32];
                for (int c = 0; c < cols_per_sg; ++c) {
                    float sk = 0.0f;
#pragma clang loop unroll(full)
                    for (int k = 0; k < PER; ++k) sk = fma(st_c[c][k] * decay, kv[k], sk);
                    sk = simd_sum(sk);
                    const float delta = (s_v[sg][c] - sk) * bt;
                    float o = 0.0f;
#pragma clang loop unroll(full)
                    for (int k = 0; k < PER; ++k) {
                        const float nv = fma(st_c[c][k], decay, kv[k] * delta);
                        st_c[c][k] = nv;
                        if (u == 2) o = fma(nv, s_q[int(lane) + k * 32], o);
                    }
                    if (u == 2) {
                        o = simd_sum(o);
                        if (lane == 0u) {
                            a.gdp_o[ulong(t) * hv + ulong(h) * ulong(v_dim) + ulong(j_sg0 + c)] = o;
                        }
                        if (do_snap) {
                            device float* sd = a.snap_state + snap_off +
                                               ((ulong(h) * ulong(v_dim) + ulong(j_sg0 + c)) * ulong(DIM));
#pragma clang loop unroll(full)
                            for (int k = 0; k < PER; ++k) sd[int(lane) + k * 32] = st_c[c][k];
                        }
                    }
                }
            }
        }
        if (t + 1 < rows) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3) Write back disjoint GDP state & V conv_state (SKIPPED when is_ro!)
    if (!is_ro) {
        if constexpr (DIM == 128) {
#pragma clang loop unroll(full)
            for (int c = 0; c < cols_per_sg; ++c) {
                device float* col_ptr = a.gdp_state + ((ulong(h) * ulong(v_dim) + ulong(j_sg0 + c)) * 128ul);
                reinterpret_cast<device float4*>(col_ptr)[lane] = st4[c];
            }
        } else {
            for (int c = 0; c < cols_per_sg; ++c) {
                device float* col_ptr = a.gdp_state + ((ulong(h) * ulong(v_dim) + ulong(j_sg0 + c)) * ulong(DIM));
#pragma clang loop unroll(full)
                for (int k = 0; k < PER; ++k) col_ptr[int(lane) + k * 32] = st_c[c][k];
            }
        }
        if (owns_v) {
            for (int u = 0; u < 3; ++u) {
                const ulong cv = (ulong(u) * ulong(heads) + ulong(h)) * ulong(v_dim) + ulong(my_j);
                sv_base[cv * 3ul + 0ul] = vs[u][0];
                sv_base[cv * 3ul + 1ul] = vs[u][1];
                sv_base[cv * 3ul + 2ul] = vs[u][2];
            }
        }
    }

    // 4) Coherent last-TG barrier for head `h` (128B cacheline-padded head_done[h * 32] -> 0 atomic false sharing!)
    if constexpr (P_SPLIT > 1) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0u) {
            s_is_last = (atomic_fetch_add_explicit(&a.head_done[h * 32], 1u, memory_order_relaxed) == uint(P_SPLIT - 1))
                        ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_is_last == 0u) return;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    } else {
        threadgroup_barrier(mem_flags::mem_device);
    }

    // Unique last TG writes Q & K conv_state (SKIPPED when is_ro!)
    if (!is_ro && sg < 4u) {
#pragma clang loop unroll(full)
        for (int it = 0; it < QK_ITERS; ++it) {
            const int d = it * 128 + int(tid);
            if (d < DIM) {
                const ulong cq = ulong(h) * ulong(DIM) + ulong(d);
                sq_base[cq * 3ul + 0ul] = qs[it][0];
                sq_base[cq * 3ul + 1ul] = qs[it][1];
                sq_base[cq * 3ul + 2ul] = qs[it][2];
                for (int u = 0; u < 3; ++u) {
                    const ulong ck = (ulong(u) * ulong(heads) + ulong(h)) * ulong(DIM) + ulong(d);
                    sk_base[ck * 3ul + 0ul] = ks_st[it][u][0];
                    sk_base[ck * 3ul + 1ul] = ks_st[it][u][1];
                    sk_base[ck * 3ul + 2ul] = ks_st[it][u][2];
                }
            }
        }
    }

    // Per-head SiLU-gate RMSNorm -> F32/FP16/Q8_1:
    // Zero-barrier vectorized fast path when out_q8 == nullptr && v_dim == 64!
    if (!a.out_q8 && v_dim == 64) {
        const float2 nw2 = *reinterpret_cast<device const float2*>(a.ssm_norm + ulong(h) * 64ul + ulong(lane) * 2ul);
        for (int t = int(sg); t < rows; t += NSG) {
            const ulong base = ulong(t) * hv + ulong(h) * 64ul + ulong(lane) * 2ul;
            const float2 g2 = *reinterpret_cast<device const float2*>(a.gate_in + base);
            const float2 o2 = *reinterpret_cast<coherent(device) device const float2*>(a.gdp_o + base);
            const float2 a2 = float2(o2.x * nemo_silu(g2.x), o2.y * nemo_silu(g2.y));
            const float tot = simd_sum(dot(a2, a2));
            const float inv = rsqrt(tot / 64.0f + a.eps);
            const float2 y2 = a2 * inv * nw2;
            *reinterpret_cast<device float2*>(a.out_f32 + base) = y2;
            if (a.out_h) *reinterpret_cast<device half2*>(a.out_h + base) = half2(clamp(y2, float2(-65504.0f), float2(65504.0f)));
        }
    } else {
        const int v_blk = v_dim >> 5;
        const ulong hv_blk = hv >> 5;
        for (int t = 0; t < rows; ++t) {
            const ulong base = ulong(t) * hv + ulong(h) * ulong(v_dim);
            float a_val = 0.0f;
            float ss = 0.0f;
            if (int(sg) < v_blk) {
                const int i = int(sg) * 32 + int(lane);
                const float g = a.gate_in[base + ulong(i)];
                a_val = a.gdp_o[base + ulong(i)] * nemo_silu(g);
                ss = simd_sum(a_val * a_val);
            }
            if (lane == 0u && sg < 4u) s_red[0][sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            for (int b = 0; b < v_blk; ++b) tot += s_red[0][b];
            const float inv = rsqrt(tot / float(v_dim) + a.eps);
            if (int(sg) < v_blk) {
                const int i = int(sg) * 32 + int(lane);
                const float y = a_val * inv * a.ssm_norm[ulong(h) * ulong(v_dim) + ulong(i)];
                a.out_f32[base + ulong(i)] = y;
                if (a.out_h) a.out_h[base + ulong(i)] = half(clamp(y, -65504.0f, 65504.0f));
                if (a.out_q8) {
                    nemo_write_q8_1(a.out_q8, ulong(t) * hv_blk + ulong(h) * ulong(v_blk) + ulong(sg), lane, y);
                }
            }
            if (t + 1 < rows) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if constexpr (P_SPLIT > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            atomic_store_explicit(&a.head_done[h * 32], 0u, memory_order_relaxed);
        }
    }
}

#define NEMO_GDP_KERNEL(NAME, P_SPLIT, DIM) \
template [[host_name(#NAME)]] kernel decltype(nemo_gdp_fused_t<P_SPLIT, DIM, 4>) nemo_gdp_fused_t<P_SPLIT, DIM, 4>;

NEMO_GDP_KERNEL(nemo_gdp_fused_p1_d32,  1, 32)
NEMO_GDP_KERNEL(nemo_gdp_fused_p1_d64,  1, 64)
NEMO_GDP_KERNEL(nemo_gdp_fused_p1_d128, 1, 128)
NEMO_GDP_KERNEL(nemo_gdp_fused_p1_d256, 1, 256)
NEMO_GDP_KERNEL(nemo_gdp_fused_p4_d128, 4, 128)
NEMO_GDP_KERNEL(nemo_gdp_fused_p8_d128, 8, 128)
NEMO_GDP_KERNEL(nemo_gdp_fused_p16_d128, 16, 128)
NEMO_GDP_KERNEL(nemo_gdp_fused_p2_d128, 2, 128)
template [[host_name("nemo_gdp_fused_p4_s8_d128")]] kernel decltype(nemo_gdp_fused_t<4, 128, 8>) nemo_gdp_fused_t<4, 128, 8>;

// ---- Single-Dispatch All-Layers GDP RO-Verify Commit (0 barriers, 0 atomics!) ----

struct NemoGdpCommitLayer {
    device float* conv_state;
    device float* gdp_state;
    device const float* ro_buf;
};
static_assert(sizeof(NemoGdpCommitLayer) == 24, "NemoGdpCommitLayer size");

struct NemoGdpCommitArgs {
    device const NemoGdpCommitLayer* layers;
    ulong ro_row_stride;
    int n_layers;
    int n_keep;
    int heads;
    int dim;
    int v_dim;
    int r;
};
static_assert(sizeof(NemoGdpCommitArgs) == 40, "NemoGdpCommitArgs size");

// Grid: {heads * P_SPLIT, n_layers, 1}, Threads: NSG * 32.
template <int P_SPLIT, int DIM, int NSG = 4>
kernel void nemo_gdp_commit_all_t(constant NemoGdpCommitArgs& a [[buffer(0)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const int il = int(tg.y);
    if (il >= a.n_layers || a.n_keep <= 0) return;
    const int heads = a.heads;
    const int v_dim = a.v_dim;
    const int r_steps = a.r;
    const int h = int(tg.x) / P_SPLIT;
    const int p = int(tg.x) - h * P_SPLIT;
    if (h >= heads) return;

    const NemoGdpCommitLayer L = a.layers[il];
    const int cols_per_tg = v_dim / P_SPLIT;
    const int cols_per_sg = cols_per_tg / NSG;
    const int j_sg0 = p * cols_per_tg + int(sg) * cols_per_sg;

    const ulong q_ch = ulong(heads) * ulong(DIM);
    const ulong k_ch = ulong(r_steps) * q_ch;
    const ulong hv = ulong(heads) * ulong(v_dim);
    const ulong v_ch = ulong(r_steps) * hv;
    const ulong ro_off_rk = q_ch;
    const ulong ro_off_rv = q_ch + k_ch;
    const ulong ro_off_kn = q_ch + k_ch + v_ch;
    const ulong ro_off_vs = q_ch + 2ul * k_ch + v_ch;
    const ulong ro_off_g0 = q_ch + 2ul * k_ch + 2ul * v_ch;
    const ulong ro_off_bt = ro_off_g0 + ulong(heads);

    constexpr int PER = DIM / 32;
    constexpr int MAX_COLS_SG = (P_SPLIT * NSG >= 64) ? 1 : ((P_SPLIT * NSG >= 32) ? 2 : ((P_SPLIT * NSG >= 16) ? 4 : 8));

    // 1) Advance disjoint gdp_state columns by n_keep accepted tokens
    if constexpr (DIM == 128) {
        float4 st4[MAX_COLS_SG];
#pragma clang loop unroll(full)
        for (int c = 0; c < cols_per_sg; ++c) {
            device float* col_ptr = L.gdp_state + ((ulong(h) * ulong(v_dim) + ulong(j_sg0 + c)) * 128ul);
            st4[c] = reinterpret_cast<device const float4*>(col_ptr)[lane];
        }
        for (int t = 0; t < a.n_keep; ++t) {
            device const float* ro_row = L.ro_buf + ulong(t) * a.ro_row_stride;
            const float g0 = ro_row[ro_off_g0 + ulong(h)];
            for (int u = 0; u < 3; ++u) {
                const float decay = (u == 0) ? g0 : 1.0f;
                const float bt = ro_row[ro_off_bt + ulong(u) * ulong(heads) + ulong(h)];
                const float4 kv4 = reinterpret_cast<device const float4*>(
                    ro_row + ro_off_kn + (ulong(u) * ulong(heads) + ulong(h)) * 128ul)[lane];
                device const float* vs_u = ro_row + ro_off_vs + (ulong(u) * ulong(heads) + ulong(h)) * ulong(v_dim) + ulong(j_sg0);
#pragma clang loop unroll(full)
                for (int c = 0; c < cols_per_sg; ++c) {
                    const float sk = simd_sum(dot(st4[c], kv4)) * decay;
                    const float delta = (vs_u[c] - sk) * bt;
                    st4[c] = fma(float4(decay), st4[c], kv4 * delta);
                }
            }
        }
#pragma clang loop unroll(full)
        for (int c = 0; c < cols_per_sg; ++c) {
            device float* col_ptr = L.gdp_state + ((ulong(h) * ulong(v_dim) + ulong(j_sg0 + c)) * 128ul);
            reinterpret_cast<device float4*>(col_ptr)[lane] = st4[c];
        }
    } else {
        float st_c[MAX_COLS_SG][PER];
        for (int c = 0; c < cols_per_sg; ++c) {
            device const float* col_ptr = L.gdp_state + ((ulong(h) * ulong(v_dim) + ulong(j_sg0 + c)) * ulong(DIM));
#pragma clang loop unroll(full)
            for (int k = 0; k < PER; ++k) st_c[c][k] = col_ptr[int(lane) + k * 32];
        }
        for (int t = 0; t < a.n_keep; ++t) {
            device const float* ro_row = L.ro_buf + ulong(t) * a.ro_row_stride;
            const float g0 = ro_row[ro_off_g0 + ulong(h)];
            for (int u = 0; u < 3; ++u) {
                const float decay = (u == 0) ? g0 : 1.0f;
                const float bt = ro_row[ro_off_bt + ulong(u) * ulong(heads) + ulong(h)];
                device const float* ku = ro_row + ro_off_kn + (ulong(u) * ulong(heads) + ulong(h)) * ulong(DIM);
                device const float* vs_u = ro_row + ro_off_vs + (ulong(u) * ulong(heads) + ulong(h)) * ulong(v_dim) + ulong(j_sg0);
                float kv[PER];
#pragma clang loop unroll(full)
                for (int k = 0; k < PER; ++k) kv[k] = ku[int(lane) + k * 32];
                for (int c = 0; c < cols_per_sg; ++c) {
                    float sk = 0.0f;
#pragma clang loop unroll(full)
                    for (int k = 0; k < PER; ++k) sk = fma(st_c[c][k] * decay, kv[k], sk);
                    sk = simd_sum(sk);
                    const float delta = (vs_u[c] - sk) * bt;
#pragma clang loop unroll(full)
                    for (int k = 0; k < PER; ++k) st_c[c][k] = fma(st_c[c][k], decay, kv[k] * delta);
                }
            }
        }
        for (int c = 0; c < cols_per_sg; ++c) {
            device float* col_ptr = L.gdp_state + ((ulong(h) * ulong(v_dim) + ulong(j_sg0 + c)) * ulong(DIM));
#pragma clang loop unroll(full)
            for (int k = 0; k < PER; ++k) col_ptr[int(lane) + k * 32] = st_c[c][k];
        }
    }

    // 2) Advance disjoint V conv_state columns
    device float* sv_base = L.conv_state + 3ul * (q_ch + k_ch);
    if (int(lane) < cols_per_sg) {
        const int my_j = j_sg0 + int(lane);
        for (int u = 0; u < 3; ++u) {
            const ulong cv = (ulong(u) * ulong(heads) + ulong(h)) * ulong(v_dim) + ulong(my_j);
            float s0 = sv_base[cv * 3ul + 0ul];
            float s1 = sv_base[cv * 3ul + 1ul];
            float s2 = sv_base[cv * 3ul + 2ul];
            for (int t = 0; t < a.n_keep; ++t) {
                s0 = s1; s1 = s2;
                s2 = L.ro_buf[ulong(t) * a.ro_row_stride + ro_off_rv + cv];
            }
            sv_base[cv * 3ul + 0ul] = s0;
            sv_base[cv * 3ul + 1ul] = s1;
            sv_base[cv * 3ul + 2ul] = s2;
        }
    }

    // 3) Advance Q & K conv_state (p == 0 && sg < 4 only, disjoint per head h!)
    if (p == 0 && sg < 4u) {
        device float* sq_base = L.conv_state;
        device float* sk_base = L.conv_state + 3ul * q_ch;
        constexpr int QK_ITERS = (DIM > 128) ? (DIM / 128) : 1;
#pragma clang loop unroll(full)
        for (int it = 0; it < QK_ITERS; ++it) {
            const int d = it * 128 + int(tid);
            if (d < DIM) {
                const ulong cq = ulong(h) * ulong(DIM) + ulong(d);
                float q0 = sq_base[cq * 3ul + 0ul];
                float q1 = sq_base[cq * 3ul + 1ul];
                float q2 = sq_base[cq * 3ul + 2ul];
                for (int t = 0; t < a.n_keep; ++t) {
                    q0 = q1; q1 = q2;
                    q2 = L.ro_buf[ulong(t) * a.ro_row_stride + cq];
                }
                sq_base[cq * 3ul + 0ul] = q0;
                sq_base[cq * 3ul + 1ul] = q1;
                sq_base[cq * 3ul + 2ul] = q2;
                for (int u = 0; u < 3; ++u) {
                    const ulong ck = (ulong(u) * ulong(heads) + ulong(h)) * ulong(DIM) + ulong(d);
                    float k0 = sk_base[ck * 3ul + 0ul];
                    float k1 = sk_base[ck * 3ul + 1ul];
                    float k2 = sk_base[ck * 3ul + 2ul];
                    for (int t = 0; t < a.n_keep; ++t) {
                        k0 = k1; k1 = k2;
                        k2 = L.ro_buf[ulong(t) * a.ro_row_stride + ro_off_rk + ck];
                    }
                    sk_base[ck * 3ul + 0ul] = k0;
                    sk_base[ck * 3ul + 1ul] = k1;
                    sk_base[ck * 3ul + 2ul] = k2;
                }
            }
        }
    }
}

#define NEMO_GDP_COMMIT_KERNEL(NAME, P_SPLIT, DIM) \
template [[host_name(#NAME)]] kernel decltype(nemo_gdp_commit_all_t<P_SPLIT, DIM, 4>) nemo_gdp_commit_all_t<P_SPLIT, DIM, 4>;

NEMO_GDP_COMMIT_KERNEL(nemo_gdp_commit_p1_d32,  1, 32)
NEMO_GDP_COMMIT_KERNEL(nemo_gdp_commit_p1_d64,  1, 64)
NEMO_GDP_COMMIT_KERNEL(nemo_gdp_commit_p1_d128, 1, 128)
NEMO_GDP_COMMIT_KERNEL(nemo_gdp_commit_p1_d256, 1, 256)
NEMO_GDP_COMMIT_KERNEL(nemo_gdp_commit_p4_d128, 4, 128)
NEMO_GDP_COMMIT_KERNEL(nemo_gdp_commit_p8_d128, 8, 128)
NEMO_GDP_COMMIT_KERNEL(nemo_gdp_commit_p16_d128, 16, 128)
template [[host_name("nemo_gdp_commit_p4_s8_d128")]] kernel decltype(nemo_gdp_commit_all_t<4, 128, 8>) nemo_gdp_commit_all_t<4, 128, 8>;

// ---- 3-Stage Zero-Barrier Prefill GDP (dim=128, v_dim=64, r=3, rows >= 3) ----

struct NemoGdpPrefillArgs {
    device const float* q_in;
    device const float* k_in;
    device const float* v_in;
    device const float* gate_in;
    device const float* alpha_in;
    device const float* beta_in;
    device const float* conv_w;
    device const float* ssm_dt;
    device const float* ssm_a;
    device const float* ssm_norm;
    device float* conv_state;
    device float* gdp_state;
    device float* gdp_o;
    device float* pre_buf;
    device float* out_f32;
    device half* out_h;
    device uchar* out_q8;
    int rows;
    int heads;
    float eps;
    float pad;
};
static_assert(sizeof(NemoGdpPrefillArgs) == 152, "NemoGdpPrefillArgs size");

// Stage 1: 64-core parallel conv4+SiLU+L2norm(Q, K0..2), conv4+SiLU(V0..2), g0, bt0..2.
// conv_state is strictly read-only here (race-free!). Zero TG barriers, zero TGSM!
// Grid: {ceil(rows / 4), heads, 1}, Threads: 128 (4 SGs = 4 tokens/TG).
kernel void nemo_gdp_preproc_d128(constant NemoGdpPrefillArgs& a [[buffer(0)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const int t = int(tg.x) * 4 + int(sg);
    const int h = int(tg.y);
    const int rows = a.rows;
    const int heads = a.heads;
    if (t >= rows || h >= heads) return;

    const ulong q_ch = ulong(heads) * 128ul;
    const ulong k_ch = 3ul * q_ch;
    const ulong hv   = ulong(heads) * 64ul;
    const ulong v_ch = 3ul * hv;

    device float* pre_q  = a.pre_buf;
    device float* pre_k  = pre_q + ulong(rows) * q_ch;
    device float* pre_v  = pre_k + ulong(rows) * k_ch;
    device float* pre_g0 = pre_v + ulong(rows) * v_ch;
    device float* pre_bt = pre_g0 + ulong(rows) * ulong(heads);

    device const float* wq_base = a.conv_w;
    device const float* wk_base = a.conv_w + 4ul * q_ch;
    device const float* wv_base = a.conv_w + 4ul * (q_ch + k_ch);
    device const float* sq_base = a.conv_state;
    device const float* sk_base = a.conv_state + 3ul * q_ch;
    device const float* sv_base = a.conv_state + 3ul * (q_ch + k_ch);

    // 1) Q: 4 contiguous dims per lane (d0 = lane * 4)
    const int d0 = int(lane) * 4;
    const ulong cq0 = ulong(h) * 128ul + ulong(d0);
    float4 yq;
    {
        float yv[4];
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const ulong c = cq0 + ulong(i);
            const float4 w = *reinterpret_cast<device const float4*>(wq_base + c * 4ul);
            const float x3 = a.q_in[ulong(t) * q_ch + c];
            const float x2 = (t >= 1) ? a.q_in[ulong(t - 1) * q_ch + c] : sq_base[c * 3ul + 2ul];
            const float x1 = (t >= 2) ? a.q_in[ulong(t - 2) * q_ch + c] : sq_base[c * 3ul + ulong(1 + t)];
            const float x0 = (t >= 3) ? a.q_in[ulong(t - 3) * q_ch + c] : sq_base[c * 3ul + ulong(t)];
            yv[i] = nemo_silu(fma(x3, w.w, fma(x2, w.z, fma(x1, w.y, x0 * w.x))));
        }
        yq = float4(yv[0], yv[1], yv[2], yv[3]);
        const float q_ss = simd_sum(dot(yq, yq));
        const float q_inv = rsqrt(128.0f) * rsqrt(q_ss + 1e-6f);
        *reinterpret_cast<device float4*>(pre_q + ulong(t) * q_ch + cq0) = yq * q_inv;
    }

    // 2) K[0..2]: 4 contiguous dims per lane
    for (int u = 0; u < 3; ++u) {
        const ulong ck0 = (ulong(u) * ulong(heads) + ulong(h)) * 128ul + ulong(d0);
        const ulong k_t_stride = 3ul * q_ch;
        const ulong k_u_off = ulong(u) * q_ch + cq0;
        float yv[4];
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const ulong ck = ck0 + ulong(i);
            const ulong ko = k_u_off + ulong(i);
            const float4 w = *reinterpret_cast<device const float4*>(wk_base + ck * 4ul);
            const float x3 = a.k_in[ulong(t) * k_t_stride + ko];
            const float x2 = (t >= 1) ? a.k_in[ulong(t - 1) * k_t_stride + ko] : sk_base[ck * 3ul + 2ul];
            const float x1 = (t >= 2) ? a.k_in[ulong(t - 2) * k_t_stride + ko] : sk_base[ck * 3ul + ulong(1 + t)];
            const float x0 = (t >= 3) ? a.k_in[ulong(t - 3) * k_t_stride + ko] : sk_base[ck * 3ul + ulong(t)];
            yv[i] = nemo_silu(fma(x3, w.w, fma(x2, w.z, fma(x1, w.y, x0 * w.x))));
        }
        const float4 yk = float4(yv[0], yv[1], yv[2], yv[3]);
        const float k_ss = simd_sum(dot(yk, yk));
        const float k_inv = rsqrt(k_ss + 1e-6f);
        *reinterpret_cast<device float4*>(pre_k + ulong(t) * k_t_stride + k_u_off) = yk * k_inv;
    }

    // 3) V[0..2]: 2 contiguous dims per lane (v_dim == 64 -> j0 = lane * 2)
    const int j0 = int(lane) * 2;
    for (int u = 0; u < 3; ++u) {
        const ulong cv0 = (ulong(u) * ulong(heads) + ulong(h)) * 64ul + ulong(j0);
        const ulong v_t_stride = 3ul * hv;
        const ulong v_u_off = ulong(u) * hv + ulong(h) * 64ul + ulong(j0);
        float yv[2];
#pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const ulong cv = cv0 + ulong(i);
            const ulong vo = v_u_off + ulong(i);
            const float4 w = *reinterpret_cast<device const float4*>(wv_base + cv * 4ul);
            const float x3 = a.v_in[ulong(t) * v_t_stride + vo];
            const float x2 = (t >= 1) ? a.v_in[ulong(t - 1) * v_t_stride + vo] : sv_base[cv * 3ul + 2ul];
            const float x1 = (t >= 2) ? a.v_in[ulong(t - 2) * v_t_stride + vo] : sv_base[cv * 3ul + ulong(1 + t)];
            const float x0 = (t >= 3) ? a.v_in[ulong(t - 3) * v_t_stride + vo] : sv_base[cv * 3ul + ulong(t)];
            yv[i] = nemo_silu(fma(x3, w.w, fma(x2, w.z, fma(x1, w.y, x0 * w.x))));
        }
        *reinterpret_cast<device float2*>(pre_v + ulong(t) * v_t_stride + v_u_off) = float2(yv[0], yv[1]);
    }

    if (lane == 0u) {
        pre_g0[ulong(t) * ulong(heads) + ulong(h)] =
            exp(nemo_softplus(a.alpha_in[ulong(t) * ulong(heads) + ulong(h)] + a.ssm_dt[h]) * a.ssm_a[h]);
        for (int u = 0; u < 3; ++u) {
            const float b = a.beta_in[(ulong(t) * 3ul + ulong(u)) * ulong(heads) + ulong(h)];
            pre_bt[(ulong(t) * 3ul + ulong(u)) * ulong(heads) + ulong(h)] = 1.0f / (1.0f + exp(-b));
        }
    }
}

// Stage 2: 1-wave zero-barrier SIMD-local recurrence (P_SPLIT=4 -> 48 TGs on 64 cores, 0 TGSM, 0 barriers, 0 atomics!).
// Grid: {heads * 4, 1, 1}, Threads: 128 (4 SGs x 4 cols/SG = 16 cols/TG).
kernel void nemo_gdp_recur_p4_d128(constant NemoGdpPrefillArgs& a [[buffer(0)]],
                                   uint tg [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const int heads = a.heads;
    const int rows = a.rows;
    const int h = int(tg) >> 2;
    const int p = int(tg) & 3;
    if (h >= heads) return;
    const int j_sg0 = p * 16 + int(sg) * 4;

    const ulong q_ch = ulong(heads) * 128ul;
    const ulong k_ch = 3ul * q_ch;
    const ulong hv   = ulong(heads) * 64ul;
    const ulong v_ch = 3ul * hv;

    device const float* pre_q  = a.pre_buf;
    device const float* pre_k  = pre_q + ulong(rows) * q_ch;
    device const float* pre_v  = pre_k + ulong(rows) * k_ch;
    device const float* pre_g0 = pre_v + ulong(rows) * v_ch;
    device const float* pre_bt = pre_g0 + ulong(rows) * ulong(heads);

    float4 st0, st1, st2, st3;
    {
        device const float* sb = a.gdp_state + (ulong(h) * 64ul + ulong(j_sg0)) * 128ul;
        st0 = reinterpret_cast<device const float4*>(sb + 0ul * 128ul)[lane];
        st1 = reinterpret_cast<device const float4*>(sb + 1ul * 128ul)[lane];
        st2 = reinterpret_cast<device const float4*>(sb + 2ul * 128ul)[lane];
        st3 = reinterpret_cast<device const float4*>(sb + 3ul * 128ul)[lane];
    }

    for (int t = 0; t < rows; ++t) {
        const float g0 = pre_g0[ulong(t) * ulong(heads) + ulong(h)];
        const float4 qv4 = reinterpret_cast<device const float4*>(pre_q + ulong(t) * q_ch + ulong(h) * 128ul)[lane];

        for (int u = 0; u < 3; ++u) {
            const float decay = (u == 0) ? g0 : 1.0f;
            const float bt = pre_bt[(ulong(t) * 3ul + ulong(u)) * ulong(heads) + ulong(h)];
            const float4 kv4 = reinterpret_cast<device const float4*>(
                pre_k + (ulong(t) * 3ul + ulong(u)) * q_ch + ulong(h) * 128ul)[lane];
            const float4 vv4 = *reinterpret_cast<device const float4*>(
                pre_v + (ulong(t) * 3ul + ulong(u)) * hv + ulong(h) * 64ul + ulong(j_sg0));

            { const float sk = simd_sum(dot(st0, kv4)) * decay; st0 = fma(float4(decay), st0, kv4 * ((vv4.x - sk) * bt)); }
            { const float sk = simd_sum(dot(st1, kv4)) * decay; st1 = fma(float4(decay), st1, kv4 * ((vv4.y - sk) * bt)); }
            { const float sk = simd_sum(dot(st2, kv4)) * decay; st2 = fma(float4(decay), st2, kv4 * ((vv4.z - sk) * bt)); }
            { const float sk = simd_sum(dot(st3, kv4)) * decay; st3 = fma(float4(decay), st3, kv4 * ((vv4.w - sk) * bt)); }
        }

        const float o0 = simd_sum(dot(st0, qv4));
        const float o1 = simd_sum(dot(st1, qv4));
        const float o2 = simd_sum(dot(st2, qv4));
        const float o3 = simd_sum(dot(st3, qv4));
        if (lane == 0u) {
            *reinterpret_cast<device float4*>(a.gdp_o + ulong(t) * hv + ulong(h) * 64ul + ulong(j_sg0)) =
                float4(o0, o1, o2, o3);
        }
    }

    device float* sb = a.gdp_state + (ulong(h) * 64ul + ulong(j_sg0)) * 128ul;
    reinterpret_cast<device float4*>(sb + 0ul * 128ul)[lane] = st0;
    reinterpret_cast<device float4*>(sb + 1ul * 128ul)[lane] = st1;
    reinterpret_cast<device float4*>(sb + 2ul * 128ul)[lane] = st2;
    reinterpret_cast<device float4*>(sb + 3ul * 128ul)[lane] = st3;
}

// Stage 3: 64-core parallel SiLU-gate RMSNorm (v_dim=64) + final conv_state writeback (rows >= 3).
// Grid: {ceil(rows / 4), heads, 1}, Threads: 128 (4 SGs = 4 tokens/TG).
kernel void nemo_gdp_post_norm_v64(constant NemoGdpPrefillArgs& a [[buffer(0)]],
                                   uint2 tg [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const int t = int(tg.x) * 4 + int(sg);
    const int h = int(tg.y);
    const int rows = a.rows;
    const int heads = a.heads;
    if (t >= rows || h >= heads) return;

    const ulong hv = ulong(heads) * 64ul;
    const ulong base = ulong(t) * hv + ulong(h) * 64ul + ulong(lane) * 2ul;
    const float2 nw2 = *reinterpret_cast<device const float2*>(a.ssm_norm + ulong(h) * 64ul + ulong(lane) * 2ul);
    const float2 g2  = *reinterpret_cast<device const float2*>(a.gate_in + base);
    const float2 o2  = *reinterpret_cast<device const float2*>(a.gdp_o + base);
    const float2 a2  = float2(o2.x * nemo_silu(g2.x), o2.y * nemo_silu(g2.y));
    const float inv  = rsqrt(simd_sum(dot(a2, a2)) / 64.0f + a.eps);
    const float2 y2  = a2 * inv * nw2;
    *reinterpret_cast<device float2*>(a.out_f32 + base) = y2;
    if (a.out_h) {
        *reinterpret_cast<device half2*>(a.out_h + base) = half2(clamp(y2, float2(-65504.0f), float2(65504.0f)));
    }

    // Last token updates head h's disjoint conv_state (rows >= 3 guaranteed by launcher).
    if (t == rows - 1) {
        const ulong q_ch = ulong(heads) * 128ul;
        const ulong k_ch = 3ul * q_ch;
        device float* sq_base = a.conv_state;
        device float* sk_base = a.conv_state + 3ul * q_ch;
        device float* sv_base = a.conv_state + 3ul * (q_ch + k_ch);
        const int d0 = int(lane) * 4;
        for (int i = 0; i < 4; ++i) {
            const ulong cq = ulong(h) * 128ul + ulong(d0 + i);
            sq_base[cq * 3ul + 0ul] = a.q_in[ulong(rows - 3) * q_ch + cq];
            sq_base[cq * 3ul + 1ul] = a.q_in[ulong(rows - 2) * q_ch + cq];
            sq_base[cq * 3ul + 2ul] = a.q_in[ulong(rows - 1) * q_ch + cq];
            for (int u = 0; u < 3; ++u) {
                const ulong ck = (ulong(u) * ulong(heads) + ulong(h)) * 128ul + ulong(d0 + i);
                const ulong ko = ulong(u) * q_ch + cq;
                sk_base[ck * 3ul + 0ul] = a.k_in[ulong(rows - 3) * k_ch + ko];
                sk_base[ck * 3ul + 1ul] = a.k_in[ulong(rows - 2) * k_ch + ko];
                sk_base[ck * 3ul + 2ul] = a.k_in[ulong(rows - 1) * k_ch + ko];
            }
        }
        const int j0 = int(lane) * 2;
        for (int u = 0; u < 3; ++u) {
            for (int i = 0; i < 2; ++i) {
                const ulong cv = (ulong(u) * ulong(heads) + ulong(h)) * 64ul + ulong(j0 + i);
                const ulong vo = ulong(u) * hv + ulong(h) * 64ul + ulong(j0 + i);
                sv_base[cv * 3ul + 0ul] = a.v_in[ulong(rows - 3) * 3ul * hv + vo];
                sv_base[cv * 3ul + 1ul] = a.v_in[ulong(rows - 2) * 3ul * hv + vo];
                sv_base[cv * 3ul + 2ul] = a.v_in[ulong(rows - 1) * 3ul * hv + vo];
            }
        }
    }
}

// ============================================================================
// 3. Attention Prep (Fused idx_k LayerNorm + KV/idx store at `at_` + idx_q LayerNorm)
// ============================================================================

struct NemoAttnPrepArgs {
    device const float* k_in;
    device const float* v_in;
    device const float* idx_k_raw;
    device const float* idx_k_nw;
    device const float* idx_k_nb;
    device void* k_cache;         // half* (fp16) or char* (q8_0)
    device half* k_scales;        // half* (q8_0) or null
    device void* v_cache;         // half* (fp16) or char* (q8_0)
    device half* v_scales;        // half* (q8_0) or null
    device half* idx_keys;        // [max_ctx, idx_dim] fp16
    device const float* xn;       // (opt) for idx_q LayerNorm
    device const float* idx_q_nw; // (opt)
    device const float* idx_q_nb; // (opt)
    device float* idx_q_ln;       // (opt) F32 output of idx_q LayerNorm
    device half* idx_q_ln_h;      // (opt) FP16 output
    device uchar* idx_q_ln_q8;    // (opt) Q8_1 output
    device const long* at;        // (opt) Engine::at_
    long pos;
    int kv_dim;
    int idx_dim;
    int n_embd;
    int rows;
    int kv_q8;
    int do_q_ln;
    float idx_eps;
    float pad;
};
static_assert(sizeof(NemoAttnPrepArgs) == 176, "NemoAttnPrepArgs size");

static inline void nemo_store_q8_row(device const float* src, device char* codes, device half* scales,
                                     ulong row_idx, int dim, uint sg, uint lane) {
    const int n_blk = dim >> 5;
    for (int b = int(sg); b < n_blk; b += 8) {
        const int d = (b << 5) + int(lane);
        const float x = src[d];
        const float amax = simd_max(fabs(x));
        const float sc = (amax > 0.0f && isfinite(amax)) ? (amax / 127.0f) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const int q = clamp(int(rint(x * inv)), -127, 127);
        codes[row_idx * ulong(dim) + ulong(d)] = char(q);
        if (lane == 0u) scales[row_idx * ulong(n_blk) + ulong(b)] = half(sc);
    }
}

// Grid: {rows, 1, 1}, Threads: 256 (8 SGs x 32 lanes).
kernel void nemo_attn_prep_at(constant NemoAttnPrepArgs& a [[buffer(0)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const int row = int(tg);
    if (row >= a.rows) return;
    const long p = nemo_pos_of(a.at, a.pos, row);
    const ulong dst_row = ulong(p);

    // 1) Store K and V into FP16 or Q8_0 cache
    device const float* kr = a.k_in + ulong(row) * ulong(a.kv_dim);
    device const float* vr = a.v_in + ulong(row) * ulong(a.kv_dim);
    if (a.kv_q8) {
        nemo_store_q8_row(kr, static_cast<device char*>(a.k_cache), a.k_scales, dst_row, a.kv_dim, sg, lane);
        nemo_store_q8_row(vr, static_cast<device char*>(a.v_cache), a.v_scales, dst_row, a.kv_dim, sg, lane);
    } else {
        device half* kd = static_cast<device half*>(a.k_cache) + dst_row * ulong(a.kv_dim);
        device half* vd = static_cast<device half*>(a.v_cache) + dst_row * ulong(a.kv_dim);
        for (int d = int(tid); d < a.kv_dim; d += 256) {
            kd[d] = half(clamp(kr[d], -65504.0f, 65504.0f));
            vd[d] = half(clamp(vr[d], -65504.0f, 65504.0f));
        }
    }

    // 2) LayerNorm idx_k_raw (width = idx_dim = 128) -> FP16 idx_keys[p]
    threadgroup float red_s[8];
    threadgroup float red_q[8];
    if (a.idx_keys && a.idx_k_raw) {
        device const float* ik = a.idx_k_raw + ulong(row) * ulong(a.idx_dim);
        float sum = 0.0f;
        for (int d = int(tid); d < a.idx_dim; d += 256) sum += ik[d];
        sum = simd_sum(sum);
        if (lane == 0u) red_s[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mean = ((red_s[0] + red_s[1]) + (red_s[2] + red_s[3]) + (red_s[4] + red_s[5]) + (red_s[6] + red_s[7])) / float(a.idx_dim);
        float var = 0.0f;
        for (int d = int(tid); d < a.idx_dim; d += 256) {
            const float diff = ik[d] - mean;
            var = fma(diff, diff, var);
        }
        var = simd_sum(var);
        if (lane == 0u) red_q[sg] = var;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt(((red_q[0] + red_q[1]) + (red_q[2] + red_q[3]) + (red_q[4] + red_q[5]) + (red_q[6] + red_q[7])) / float(a.idx_dim) + a.idx_eps);
        device half* ik_dst = a.idx_keys + dst_row * ulong(a.idx_dim);
        for (int d = int(tid); d < a.idx_dim; d += 256) {
            const float v = (ik[d] - mean) * inv * a.idx_k_nw[d] + a.idx_k_nb[d];
            ik_dst[d] = half(clamp(v, -65504.0f, 65504.0f));
        }
    }

    // 3) Optional LayerNorm xn (width = n_embd) -> idx_q_ln (+ FP16 / Q8_1)
    if (a.do_q_ln && a.xn && a.idx_q_ln) {
        const int n_embd = a.n_embd;
        const int n_blk = n_embd >> 5;
        device const float* xr = a.xn + ulong(row) * ulong(n_embd);
        float sum = 0.0f;
        for (int b = int(sg); b < n_blk; b += 8) sum += xr[(b << 5) + int(lane)];
        sum = simd_sum(sum);
        if (lane == 0u) red_s[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mean = ((red_s[0] + red_s[1]) + (red_s[2] + red_s[3]) + (red_s[4] + red_s[5]) + (red_s[6] + red_s[7])) / float(n_embd);
        float var = 0.0f;
        for (int b = int(sg); b < n_blk; b += 8) {
            const float diff = xr[(b << 5) + int(lane)] - mean;
            var = fma(diff, diff, var);
        }
        var = simd_sum(var);
        if (lane == 0u) red_q[sg] = var;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt(((red_q[0] + red_q[1]) + (red_q[2] + red_q[3]) + (red_q[4] + red_q[5]) + (red_q[6] + red_q[7])) / float(n_embd) + a.idx_eps);

        device float* out_f = a.idx_q_ln + ulong(row) * ulong(n_embd);
        device half* out_h = a.idx_q_ln_h ? (a.idx_q_ln_h + ulong(row) * ulong(n_embd)) : nullptr;
        for (int b = int(sg); b < n_blk; b += 8) {
            const int d = (b << 5) + int(lane);
            const float v = (xr[d] - mean) * inv * a.idx_q_nw[d] + a.idx_q_nb[d];
            out_f[d] = v;
            if (out_h) out_h[d] = half(clamp(v, -65504.0f, 65504.0f));
            if (a.idx_q_ln_q8) nemo_write_q8_1(a.idx_q_ln_q8, ulong(row) * ulong(n_blk) + ulong(b), lane, v);
        }
    }
}

// ============================================================================
// 4. Indexer Scoring (4-head x 128-dim ReLU-weighted) + O(N) GPU Radix Top-K
// ============================================================================

struct NemoIdxArgs {
    device const float* q;       // [rows, idx_heads * 128]
    device const float* w;       // [rows, idx_heads]
    device const half* keys;     // [max_ctx, 128]
    device float* score;         // [rows, score_stride]
    device int* sel;             // [rows, sel_stride]
    device const long* at;       // (opt) Engine::at_ (for row offset `row_off`)
    long pos;
    int score_stride;
    int sel_stride;
    int rows;
    int row_off;                 // offset into Engine::at_ when scoring a chunk
    int top_k;
    int idx_heads;
    float wscale;
};
static_assert(sizeof(NemoIdxArgs) == 88, "NemoIdxArgs size");

static inline float nemo_idx4_dot(thread const float* qr, float wh, threadgroup const float4* k4, uint sub) {
    const float4 a0 = k4[0], a1 = k4[1], a2 = k4[2], a3 = k4[3];
    float d = qr[0] * a0.x + qr[1] * a0.y + qr[2] * a0.z + qr[3] * a0.w;
    d = fma(qr[4], a1.x, d); d = fma(qr[5], a1.y, d); d = fma(qr[6], a1.z, d); d = fma(qr[7], a1.w, d);
    d = fma(qr[8], a2.x, d); d = fma(qr[9], a2.y, d); d = fma(qr[10], a2.z, d); d = fma(qr[11], a2.w, d);
    d = fma(qr[12], a3.x, d); d = fma(qr[13], a3.y, d); d = fma(qr[14], a3.z, d); d = fma(qr[15], a3.w, d);
    d += simd_shuffle_xor(d, 4);
    d += simd_shuffle_xor(d, 2);
    d += simd_shuffle_xor(d, 1);
    float v = (sub == 0u) ? (max(d, 0.0f) * wh) : 0.0f;
    return simd_sum(v);
}

// Grid: {ceil(room / 32), rows, 1}, Threads: 256 (8 SGs x 32 lanes).
// Each TG scores 32 keys for 1 query row (all 8 SGs share the 32-key tile in TGSM).
kernel void nemo_idx_score4_at(constant NemoIdxArgs& a [[buffer(0)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const int row = int(tg.y);
    if (row >= a.rows) return;
    const long p = nemo_pos_of(a.at, a.pos, a.row_off + row);
    const int p0 = int(tg.x) * 32;
    const int rem = int(p + 1) - p0;
    if (rem <= 0) return;
    const int cnt = min(rem, 32);

    threadgroup float4 tile[32 * 32]; // 32 keys x 32 float4 = 16 KiB
    device const half4* kh = reinterpret_cast<device const half4*>(a.keys + ulong(p0) * 128ul);
    for (int i = int(tid); i < cnt * 32; i += 256) {
        tile[i] = float4(kh[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint grp = lane >> 3u;
    const uint sub = lane & 7u;
    float qr[16];
    device const float4* qv = reinterpret_cast<device const float4*>(
        a.q + (ulong(row) * 4ul + ulong(grp)) * 128ul + ulong(sub) * 16ul);
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        const float4 v = qv[i];
        qr[4 * i + 0] = v.x; qr[4 * i + 1] = v.y; qr[4 * i + 2] = v.z; qr[4 * i + 3] = v.w;
    }
    const float wh = a.w[ulong(row) * 4ul + ulong(grp)] * a.wscale;
    device float* dst = a.score + ulong(row) * ulong(a.score_stride) + ulong(p0);
    for (int j = int(sg); j < cnt; j += 8) {
        const float s = nemo_idx4_dot(qr, wh, tile + j * 32 + int(sub) * 4, sub);
        if (lane == 0u) dst[j] = s;
    }
}

// Generic indexer scorer (when idx_heads != 4). Grid: {ceil(room / 32), rows, 1}, Threads: 256.
kernel void nemo_idx_score_generic_at(constant NemoIdxArgs& a [[buffer(0)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const int row = int(tg.y);
    if (row >= a.rows) return;
    const long p = nemo_pos_of(a.at, a.pos, a.row_off + row);
    const int p0 = int(tg.x) * 32;
    const int rem = int(p + 1) - p0;
    if (rem <= 0) return;
    const int cnt = min(rem, 32);
    const int n_h = a.idx_heads;
    device float* dst = a.score + ulong(row) * ulong(a.score_stride) + ulong(p0);
    for (int j = int(sg); j < cnt; j += 8) {
        device const half* kp = a.keys + ulong(p0 + j) * 128ul;
        const float4 kv = float4(*reinterpret_cast<device const half4*>(kp + lane * 4u));
        float total = 0.0f;
        for (int h = 0; h < n_h; ++h) {
            device const float* qp = a.q + (ulong(row) * ulong(n_h) + ulong(h)) * 128ul + lane * 4u;
            const float4 qv = *reinterpret_cast<device const float4*>(qp);
            const float d = simd_sum(dot(qv, kv));
            total += max(d, 0.0f) * a.w[ulong(row) * ulong(n_h) + ulong(h)] * a.wscale;
        }
        if (lane == 0u) dst[j] = total;
    }
}

#ifdef POLY_NEMO_MPP
// Apple10 Metal 4 NAX prefill indexer scorer: 16 queries x 32 keys per TG across 4 heads!
// Grid: {ceil((pos + rows) / 32), ceil(rows / 16), 1}, Threads: 128 (4 SGs, 1 head per SG!).
kernel void nemo_idx_score4_mpp(constant NemoIdxArgs& a [[buffer(0)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const int q0 = int(tg.y) * 16;
    const int nq = min(16, a.rows - q0);
    const int k0 = int(tg.x) * 32;
    const long max_p = a.pos + long(a.row_off + q0 + nq - 1);
    if (nq <= 0 || long(k0) > max_p) return;
    const int nk = min(32, int(max_p + 1) - k0);

    threadgroup half sK[32 * 128];     // 8 KiB
    threadgroup half sQ[4][16 * 128];  // 16 KiB (1 head per SG)
    threadgroup float sOut[4][16 * 32];// 8 KiB (partial ReLU-weighted scores)

    // Load 32 keys into sK (128 threads load 32*128 halfs = 4096 halfs = 1024 half4)
    device const half4* k_src = reinterpret_cast<device const half4*>(a.keys + ulong(k0) * 128ul);
    threadgroup half4* sk4 = reinterpret_cast<threadgroup half4*>(sK);
    for (int i = int(tid); i < 1024; i += 128) {
        const int row_k = i >> 5;
        sk4[i] = (row_k < nk) ? k_src[i] : half4(0.0h);
    }

    // Each SG loads its own head's 16 queries (16 * 128 = 2048 floats = 512 float4)
    threadgroup half4* sq4 = reinterpret_cast<threadgroup half4*>(sQ[sg]);
    for (int i = int(lane); i < 512; i += 32) {
        const int rq = i >> 5;
        const int c4 = i & 31;
        if (rq < nq) {
            device const float4* q_src = reinterpret_cast<device const float4*>(
                a.q + (ulong(q0 + rq) * 4ul + ulong(sg)) * 128ul);
            sq4[i] = half4(clamp(q_src[c4], -65504.0f, 65504.0f));
        } else {
            sq4[i] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(16, 32, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(sQ[sg], dextents<int32_t, 2>(128, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(sK, dextents<int32_t, 2>(128, 32));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sOut[sg], dextents<int32_t, 2>(32, 16));
    op.run(tQ, tK, tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Combine 4 heads: ReLU(d) * w[q, h] * wscale
    for (int idx = int(tid); idx < nq * nk; idx += 128) {
        const int rq = idx / nk;
        const int ck = idx - rq * nk;
        if (long(k0 + ck) <= a.pos + long(a.row_off + q0 + rq)) {
            const ulong wb = ulong(q0 + rq) * 4ul;
            float s = 0.0f;
            s = fma(max(sOut[0][rq * 32 + ck], 0.0f), a.w[wb + 0ul], s);
            s = fma(max(sOut[1][rq * 32 + ck], 0.0f), a.w[wb + 1ul], s);
            s = fma(max(sOut[2][rq * 32 + ck], 0.0f), a.w[wb + 2ul], s);
            s = fma(max(sOut[3][rq * 32 + ck], 0.0f), a.w[wb + 3ul], s);
            a.score[ulong(q0 + rq) * ulong(a.score_stride) + ulong(k0 + ck)] = s * a.wscale;
        }
    }
}
#endif

// IEEE-754 float -> order-preserving uint32 (NaN mapped to 0, larger float -> larger uint).
static inline uint nemo_f32_to_ord(float v) {
    if (isnan(v)) return 0u;
    const uint b = as_type<uint>(v);
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

// O(N) 3-pass 256-thread GPU Radix Top-K selector (reads pos from `at_` when non-null).
// Exact deterministic tie-breaking: higher score wins, smaller index wins ties.
// Grid: {rows, 1, 1}, Threads: 256 (8 SGs x 32 lanes). TGSM: 8.5 KiB.
kernel void nemo_idx_select_at(constant NemoIdxArgs& a [[buffer(0)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const int row = int(tg);
    if (row >= a.rows) return;
    const long p = nemo_pos_of(a.at, a.pos, a.row_off + row);
    const int n_keys = int(p + 1);
    const int top_k = a.top_k;
    device int* sel = a.sel + ulong(row) * ulong(a.sel_stride);

    if (n_keys <= top_k) {
        for (int i = int(tid); i < top_k; i += 256) sel[i] = (i < n_keys) ? i : -1;
        return;
    }

    device const float* sc = a.score + ulong(row) * ulong(a.score_stride);
    threadgroup atomic_uint hist[2048];
    threadgroup uint s_sg_tot[8];
    threadgroup uint s_pivot;
    threadgroup uint s_greater;
    threadgroup atomic_uint s_out_cnt;

    // Helper lambda-style pattern via 3 explicit radix passes: 11 bits [31:21], 11 bits [20:10], 10 bits [9:0].
    uint prefix_val = 0u;
    uint need = uint(top_k);

    // ---- Pass 1: top 11 bits (2048 bins) ----
    for (uint i = tid; i < 2048u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < n_keys; i += 256) {
        const uint b = nemo_f32_to_ord(sc[i]) >> 21u;
        atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel descending scan of 2048 bins (8 SGs x 256 bins each; SG 0 owns highest bins 2047..1792)
    {
        uint my_sum = 0u;
        const uint base_desc = sg * 256u; // descending index 0 = bin 2047
        for (uint k = lane; k < 256u; k += 32u) {
            my_sum += atomic_load_explicit(&hist[2047u - (base_desc + k)], memory_order_relaxed);
        }
        my_sum = simd_sum(my_sum);
        if (lane == 0u) s_sg_tot[sg] = my_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint acc = 0u;
            uint win_sg = 7u;
            for (uint s = 0u; s < 8u; ++s) {
                if (acc + s_sg_tot[s] >= need) { win_sg = s; break; }
                acc += s_sg_tot[s];
            }
            const uint b_start = win_sg * 256u;
            uint piv = 0u;
            for (uint k = 0u; k < 256u; ++k) {
                const uint bin = 2047u - (b_start + k);
                const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (acc + c >= need) { piv = bin; break; }
                acc += c;
            }
            s_pivot = piv;
            s_greater = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix_val = s_pivot << 21u;
        need -= s_greater;
    }

    // ---- Pass 2: middle 11 bits (2048 bins) ----
    for (uint i = tid; i < 2048u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < n_keys; i += 256) {
        const uint ord = nemo_f32_to_ord(sc[i]);
        if ((ord & 0xFFE00000u) == prefix_val) {
            atomic_fetch_add_explicit(&hist[(ord >> 10u) & 2047u], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        uint my_sum = 0u;
        const uint base_desc = sg * 256u;
        for (uint k = lane; k < 256u; k += 32u) {
            my_sum += atomic_load_explicit(&hist[2047u - (base_desc + k)], memory_order_relaxed);
        }
        my_sum = simd_sum(my_sum);
        if (lane == 0u) s_sg_tot[sg] = my_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint acc = 0u;
            uint win_sg = 7u;
            for (uint s = 0u; s < 8u; ++s) {
                if (acc + s_sg_tot[s] >= need) { win_sg = s; break; }
                acc += s_sg_tot[s];
            }
            const uint b_start = win_sg * 256u;
            uint piv = 0u;
            for (uint k = 0u; k < 256u; ++k) {
                const uint bin = 2047u - (b_start + k);
                const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (acc + c >= need) { piv = bin; break; }
                acc += c;
            }
            s_pivot = piv;
            s_greater = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix_val |= (s_pivot << 10u);
        need -= s_greater;
    }

    // ---- Pass 3: bottom 10 bits (1024 bins) ----
    for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < n_keys; i += 256) {
        const uint ord = nemo_f32_to_ord(sc[i]);
        if ((ord & 0xFFFFFC00u) == prefix_val) {
            atomic_fetch_add_explicit(&hist[ord & 1023u], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        uint my_sum = 0u;
        const uint base_desc = sg * 128u;
        for (uint k = lane; k < 128u; k += 32u) {
            my_sum += atomic_load_explicit(&hist[1023u - (base_desc + k)], memory_order_relaxed);
        }
        my_sum = simd_sum(my_sum);
        if (lane == 0u) s_sg_tot[sg] = my_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint acc = 0u;
            uint win_sg = 7u;
            for (uint s = 0u; s < 8u; ++s) {
                if (acc + s_sg_tot[s] >= need) { win_sg = s; break; }
                acc += s_sg_tot[s];
            }
            const uint b_start = win_sg * 128u;
            uint piv = 0u;
            for (uint k = 0u; k < 128u; ++k) {
                const uint bin = 1023u - (b_start + k);
                const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (acc + c >= need) { piv = bin; break; }
                acc += c;
            }
            s_pivot = piv;
            s_greater = acc;
            atomic_store_explicit(&s_out_cnt, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thresh_ord = prefix_val | s_pivot;
    const uint tie_quota = need - s_greater;

    // ---- Pass 4: Emit strictly-greater indices in parallel ----
    for (int i = int(tid); i < n_keys; i += 256) {
        if (nemo_f32_to_ord(sc[i]) > thresh_ord) {
            const uint pos_out = atomic_fetch_add_explicit(&s_out_cnt, 1u, memory_order_relaxed);
            if (pos_out < uint(top_k)) sel[pos_out] = i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Deterministic tie emission (smallest indices first, chunked 256-wide prefix sum so zero O(N) single-thread scan)
    if (tie_quota > 0u) {
        threadgroup uint s_tie_rem;
        if (tid == 0u) s_tie_rem = tie_quota;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int base = 0; base < n_keys; base += 256) {
            if (s_tie_rem == 0u) break;
            const int i = base + int(tid);
            const bool is_tie = (i < n_keys) && (nemo_f32_to_ord(sc[i]) == thresh_ord);
            const uint mask = nemo_ballot(is_tie);
            const uint sg_cnt = popcount(mask);
            if (lane == 0u) s_sg_tot[sg] = sg_cnt;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint sg_off = 0u;
            for (uint s = 0u; s < sg; ++s) sg_off += s_sg_tot[s];
            const uint my_rank = sg_off + popcount(mask & ((1u << lane) - 1u));
            const uint rem = s_tie_rem;
            if (is_tie && my_rank < rem) {
                const uint out_idx = atomic_load_explicit(&s_out_cnt, memory_order_relaxed) + my_rank;
                if (out_idx < uint(top_k)) sel[out_idx] = i;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint tot = 0u;
                for (uint s = 0u; s < 8u; ++s) tot += s_sg_tot[s];
                const uint taken = min(tot, s_tie_rem);
                atomic_fetch_add_explicit(&s_out_cnt, taken, memory_order_relaxed);
                s_tie_rem -= taken;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 5. Ultra-Fast MQA Attention (16 Q-heads sharing 1 KV-head per TG!)
//    - Decode / Verify: Split-K shared-KV TGSM (reads KV ONCE per 16 Q-heads!)
//    - Prefill (Apple10 MPP): NAX matmul2d<16, 32, 32> MQA FlashAttention!
// ============================================================================

struct NemoAttnArgs {
    device const float* q;          // [rows, n_head, head_dim]
    device const void* k_cache;     // half* or char*
    device const half* k_scales;    // (q8)
    device const void* v_cache;     // half* or char*
    device const half* v_scales;    // (q8)
    device const int* sel;          // [rows, sel_stride] (opt)
    device float* out;              // [rows, n_head, head_dim]
    device half* out_h;             // [rows, n_head, head_dim] (opt)
    device float* part_m;           // [rows, n_head, n_splits]
    device float* part_l;           // [rows, n_head, n_splits]
    device float* part_acc;         // [rows, n_head, n_splits, head_dim]
    device const long* at;          // (opt) Engine::at_
    long pos;
    int rows;
    int n_head;
    int head_dim;
    int sel_stride;
    int top_k;
    int dense_rows;
    int n_splits;
    int kv_q8;
    float scale;
    float pad;
};
static_assert(sizeof(NemoAttnArgs) == 144, "NemoAttnArgs size");

// Shared-KV Split-K MQA Attention: 1 TG per (split, row), 256 threads (8 SGs x 32 lanes).
// Loads a 16-key tile of K and V ONCE into TGSM for ALL `n_head` (up to 16) Q-heads!
// Supports head_dim <= 256 (multiple of 32), both FP16 & Q8_0 KV, dense & sparse, reads pos from `at_`.
// Grid: {n_splits, rows, 1}, Threads: 256.
kernel void nemo_attend_mqa_split_at(constant NemoAttnArgs& a [[buffer(0)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const int s = int(tg.x);
    const int row = int(tg.y);
    if (s >= a.n_splits || row >= a.rows) return;

    const int n_head = a.n_head;
    const int dim = a.head_dim;
    const int per = dim >> 5; // up to 8 (dim <= 256)
    const long p = nemo_pos_of(a.at, a.pos, row);
    const bool is_dense = (row < a.dense_rows) || (int(p + 1) <= a.top_k);
    const int n_keys = is_dense ? int(p + 1) : a.top_k;
    const int per_split = (n_keys + a.n_splits - 1) / a.n_splits;
    const int first = s * per_split;
    const int last = min(first + per_split, n_keys);

    device const int* srow = is_dense ? nullptr : (a.sel + ulong(row) * ulong(a.sel_stride));

    // Each SG handles up to 2 Q-heads (8 SGs x 2 = 16 heads; supports n_head <= 16).
    const int h0 = int(sg);
    const int h1 = int(sg) + 8;
    const bool has0 = (h0 < n_head);
    const bool has1 = (h1 < n_head);

    float q0[8], q1[8];
    float acc0[8], acc1[8];
    for (int k = 0; k < 8; ++k) {
        q0[k] = 0.0f; q1[k] = 0.0f;
        acc0[k] = 0.0f; acc1[k] = 0.0f;
    }
    if (has0) {
        device const float* qp = a.q + (ulong(row) * ulong(n_head) + ulong(h0)) * ulong(dim);
        for (int k = 0; k < per; ++k) q0[k] = qp[int(lane) + k * 32];
    }
    if (has1) {
        device const float* qp = a.q + (ulong(row) * ulong(n_head) + ulong(h1)) * ulong(dim);
        for (int k = 0; k < per; ++k) q1[k] = qp[int(lane) + k * 32];
    }

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    constexpr int TILE = 16;
    threadgroup half sK[TILE * 256]; // 8 KiB
    threadgroup half sV[TILE * 256]; // 8 KiB
    threadgroup uchar sValid[TILE];

    if (dim == 256) {
        // Fast vectorized half4/float4 path for NemoChonk head_dim == 256 (2 half4 loads vs 8 scalar loads!)
        float4 q0a = float4(0.0f), q0b = float4(0.0f);
        float4 q1a = float4(0.0f), q1b = float4(0.0f);
        float4 a0a = float4(0.0f), a0b = float4(0.0f);
        float4 a1a = float4(0.0f), a1b = float4(0.0f);
        if (has0) {
            device const float4* qp4 = reinterpret_cast<device const float4*>(
                a.q + (ulong(row) * ulong(n_head) + ulong(h0)) * 256ul);
            q0a = qp4[lane];
            q0b = qp4[32u + lane];
        }
        if (has1) {
            device const float4* qp4 = reinterpret_cast<device const float4*>(
                a.q + (ulong(row) * ulong(n_head) + ulong(h1)) * 256ul);
            q1a = qp4[lane];
            q1b = qp4[32u + lane];
        }
        for (int k0 = first; k0 < last; k0 += TILE) {
            const int cnt = min(TILE, last - k0);
            if (tid < uint(TILE)) {
                if (int(tid) < cnt) {
                    const int key = is_dense ? (k0 + int(tid)) : srow[k0 + int(tid)];
                    sValid[tid] = (key >= 0 && long(key) <= p) ? 1u : 0u;
                } else {
                    sValid[tid] = 0u;
                }
            }
            for (int j = int(sg); j < cnt; j += 8) {
                const int key = is_dense ? (k0 + j) : srow[k0 + j];
                if (key >= 0 && long(key) <= p) {
                    if (a.kv_q8) {
                        device const char* kc = static_cast<device const char*>(a.k_cache) + ulong(key) * 256ul;
                        device const half* ks = a.k_scales + ulong(key) * 8ul;
                        device const char* vc = static_cast<device const char*>(a.v_cache) + ulong(key) * 256ul;
                        device const half* vs = a.v_scales + ulong(key) * 8ul;
                        for (int k = 0; k < 8; ++k) {
                            const int d = k * 32 + int(lane);
                            sK[j * 256 + d] = half(float(kc[d]) * float(ks[k]));
                            sV[j * 256 + d] = half(float(vc[d]) * float(vs[k]));
                        }
                    } else {
                        device const half4* kh4 = reinterpret_cast<device const half4*>(
                            static_cast<device const half*>(a.k_cache) + ulong(key) * 256ul);
                        device const half4* vh4 = reinterpret_cast<device const half4*>(
                            static_cast<device const half*>(a.v_cache) + ulong(key) * 256ul);
                        threadgroup half4* sk4 = reinterpret_cast<threadgroup half4*>(sK + j * 256);
                        threadgroup half4* sv4 = reinterpret_cast<threadgroup half4*>(sV + j * 256);
                        sk4[lane] = kh4[lane];
                        sk4[32u + lane] = kh4[32u + lane];
                        sv4[lane] = vh4[lane];
                        sv4[32u + lane] = vh4[32u + lane];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int j = 0; j < cnt; ++j) {
                if (!sValid[j]) continue;
                threadgroup const half4* kp4 = reinterpret_cast<threadgroup const half4*>(sK + j * 256);
                threadgroup const half4* vp4 = reinterpret_cast<threadgroup const half4*>(sV + j * 256);
                const float4 kva = float4(kp4[lane]);
                const float4 kvb = float4(kp4[32u + lane]);
                const float4 vva = float4(vp4[lane]);
                const float4 vvb = float4(vp4[32u + lane]);
                if (has0) {
                    const float d0 = simd_sum(dot(q0a, kva) + dot(q0b, kvb)) * a.scale;
                    const float mn = max(m0, d0);
                    const float alpha = (m0 == -INFINITY) ? 0.0f : exp(m0 - mn);
                    const float pr = exp(d0 - mn);
                    l0 = fma(l0, alpha, pr);
                    m0 = mn;
                    a0a = fma(a0a, float4(alpha), vva * pr);
                    a0b = fma(a0b, float4(alpha), vvb * pr);
                }
                if (has1) {
                    const float d1 = simd_sum(dot(q1a, kva) + dot(q1b, kvb)) * a.scale;
                    const float mn = max(m1, d1);
                    const float alpha = (m1 == -INFINITY) ? 0.0f : exp(m1 - mn);
                    const float pr = exp(d1 - mn);
                    l1 = fma(l1, alpha, pr);
                    m1 = mn;
                    a1a = fma(a1a, float4(alpha), vva * pr);
                    a1b = fma(a1b, float4(alpha), vvb * pr);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (a.n_splits == 1) {
            if (has0) {
                const float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
                const ulong o_off = (ulong(row) * ulong(n_head) + ulong(h0)) * 256ul;
                device float4* op4 = reinterpret_cast<device float4*>(a.out + o_off);
                const float4 va = a0a * inv, vb = a0b * inv;
                op4[lane] = va;
                op4[32u + lane] = vb;
                if (a.out_h) {
                    device half4* oh4 = reinterpret_cast<device half4*>(a.out_h + o_off);
                    oh4[lane] = half4(clamp(va, float4(-65504.0f), float4(65504.0f)));
                    oh4[32u + lane] = half4(clamp(vb, float4(-65504.0f), float4(65504.0f)));
                }
            }
            if (has1) {
                const float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
                const ulong o_off = (ulong(row) * ulong(n_head) + ulong(h1)) * 256ul;
                device float4* op4 = reinterpret_cast<device float4*>(a.out + o_off);
                const float4 va = a1a * inv, vb = a1b * inv;
                op4[lane] = va;
                op4[32u + lane] = vb;
                if (a.out_h) {
                    device half4* oh4 = reinterpret_cast<device half4*>(a.out_h + o_off);
                    oh4[lane] = half4(clamp(va, float4(-65504.0f), float4(65504.0f)));
                    oh4[32u + lane] = half4(clamp(vb, float4(-65504.0f), float4(65504.0f)));
                }
            }
        } else {
            if (has0) {
                const ulong idx = (ulong(row) * ulong(n_head) + ulong(h0)) * ulong(a.n_splits) + ulong(s);
                if (lane == 0u) { a.part_m[idx] = m0; a.part_l[idx] = l0; }
                device float4* dst4 = reinterpret_cast<device float4*>(a.part_acc + idx * 256ul);
                dst4[lane] = a0a;
                dst4[32u + lane] = a0b;
            }
            if (has1) {
                const ulong idx = (ulong(row) * ulong(n_head) + ulong(h1)) * ulong(a.n_splits) + ulong(s);
                if (lane == 0u) { a.part_m[idx] = m1; a.part_l[idx] = l1; }
                device float4* dst4 = reinterpret_cast<device float4*>(a.part_acc + idx * 256ul);
                dst4[lane] = a1a;
                dst4[32u + lane] = a1b;
            }
        }
        return;
    }

    const int n_blk_dim = dim >> 5;
    for (int k0 = first; k0 < last; k0 += TILE) {
        const int cnt = min(TILE, last - k0);
        // Cooperatively stage `cnt` K and V rows into TGSM once for ALL 16 Q-heads!
        if (tid < uint(TILE)) {
            if (int(tid) < cnt) {
                const int key = is_dense ? (k0 + int(tid)) : srow[k0 + int(tid)];
                sValid[tid] = (key >= 0 && long(key) <= p) ? 1u : 0u;
            } else {
                sValid[tid] = 0u;
            }
        }
        // 8 SGs stage 16 keys (2 keys per SG, 32 lanes x per elements)
        for (int j = int(sg); j < cnt; j += 8) {
            const int key = is_dense ? (k0 + j) : srow[k0 + j];
            if (key >= 0 && long(key) <= p) {
                if (a.kv_q8) {
                    device const char* kc = static_cast<device const char*>(a.k_cache) + ulong(key) * ulong(dim);
                    device const half* ks = a.k_scales + ulong(key) * ulong(n_blk_dim);
                    device const char* vc = static_cast<device const char*>(a.v_cache) + ulong(key) * ulong(dim);
                    device const half* vs = a.v_scales + ulong(key) * ulong(n_blk_dim);
                    for (int k = 0; k < per; ++k) {
                        const int d = k * 32 + int(lane);
                        sK[j * dim + d] = half(float(kc[d]) * float(ks[k]));
                        sV[j * dim + d] = half(float(vc[d]) * float(vs[k]));
                    }
                } else {
                    device const half4* kh4 = reinterpret_cast<device const half4*>(
                        static_cast<device const half*>(a.k_cache) + ulong(key) * ulong(dim));
                    device const half4* vh4 = reinterpret_cast<device const half4*>(
                        static_cast<device const half*>(a.v_cache) + ulong(key) * ulong(dim));
                    threadgroup half4* sk4 = reinterpret_cast<threadgroup half4*>(sK + j * dim);
                    threadgroup half4* sv4 = reinterpret_cast<threadgroup half4*>(sV + j * dim);
                    const int per4 = dim >> 7; // (dim / 4) / 32: 2 for dim=256, 1 for dim=128
                    if ((dim & 127) == 0 && per4 > 0) {
                        for (int k = 0; k < per4; ++k) {
                            const int idx4 = k * 32 + int(lane);
                            sk4[idx4] = kh4[idx4];
                            sv4[idx4] = vh4[idx4];
                        }
                    } else {
                        device const half* kh = static_cast<device const half*>(a.k_cache) + ulong(key) * ulong(dim);
                        device const half* vh = static_cast<device const half*>(a.v_cache) + ulong(key) * ulong(dim);
                        for (int k = 0; k < per; ++k) {
                            const int d = k * 32 + int(lane);
                            sK[j * dim + d] = kh[d];
                            sV[j * dim + d] = vh[d];
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute Q*K^T, online softmax, and P*V for both heads owned by this SG
        for (int j = 0; j < cnt; ++j) {
            if (!sValid[j]) continue;
            threadgroup const half* kp = sK + j * dim;
            threadgroup const half* vp = sV + j * dim;
            float d0 = 0.0f, d1 = 0.0f;
            for (int k = 0; k < per; ++k) {
                const float kv = float(kp[int(lane) + k * 32]);
                if (has0) d0 = fma(q0[k], kv, d0);
                if (has1) d1 = fma(q1[k], kv, d1);
            }
            if (has0) {
                d0 = simd_sum(d0) * a.scale;
                const float mn = max(m0, d0);
                const float alpha = (m0 == -INFINITY) ? 0.0f : exp(m0 - mn);
                const float pr = exp(d0 - mn);
                l0 = fma(l0, alpha, pr);
                m0 = mn;
                for (int k = 0; k < per; ++k) acc0[k] = fma(acc0[k], alpha, pr * float(vp[int(lane) + k * 32]));
            }
            if (has1) {
                d1 = simd_sum(d1) * a.scale;
                const float mn = max(m1, d1);
                const float alpha = (m1 == -INFINITY) ? 0.0f : exp(m1 - mn);
                const float pr = exp(d1 - mn);
                l1 = fma(l1, alpha, pr);
                m1 = mn;
                for (int k = 0; k < per; ++k) acc1[k] = fma(acc1[k], alpha, pr * float(vp[int(lane) + k * 32]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (a.n_splits == 1) {
        // Direct write to output (+ optional FP16) without combine pass!
        if (has0) {
            const float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            const ulong o_off = (ulong(row) * ulong(n_head) + ulong(h0)) * ulong(dim);
            device float* op = a.out + o_off;
            device half* oh = a.out_h ? (a.out_h + o_off) : nullptr;
            for (int k = 0; k < per; ++k) {
                const float val = acc0[k] * inv;
                op[int(lane) + k * 32] = val;
                if (oh) oh[int(lane) + k * 32] = half(clamp(val, -65504.0f, 65504.0f));
            }
        }
        if (has1) {
            const float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            const ulong o_off = (ulong(row) * ulong(n_head) + ulong(h1)) * ulong(dim);
            device float* op = a.out + o_off;
            device half* oh = a.out_h ? (a.out_h + o_off) : nullptr;
            for (int k = 0; k < per; ++k) {
                const float val = acc1[k] * inv;
                op[int(lane) + k * 32] = val;
                if (oh) oh[int(lane) + k * 32] = half(clamp(val, -65504.0f, 65504.0f));
            }
        }
    } else {
        if (has0) {
            const ulong idx = (ulong(row) * ulong(n_head) + ulong(h0)) * ulong(a.n_splits) + ulong(s);
            if (lane == 0u) { a.part_m[idx] = m0; a.part_l[idx] = l0; }
            device float* dst = a.part_acc + idx * ulong(dim);
            for (int k = 0; k < per; ++k) dst[int(lane) + k * 32] = acc0[k];
        }
        if (has1) {
            const ulong idx = (ulong(row) * ulong(n_head) + ulong(h1)) * ulong(a.n_splits) + ulong(s);
            if (lane == 0u) { a.part_m[idx] = m1; a.part_l[idx] = l1; }
            device float* dst = a.part_acc + idx * ulong(dim);
            for (int k = 0; k < per; ++k) dst[int(lane) + k * 32] = acc1[k];
        }
    }
}

// Split-K combine: Grid {n_head, rows, 1}, Threads: head_dim (<= 256).
kernel void nemo_attend_split_combine(constant NemoAttnArgs& a [[buffer(0)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const int h = int(tg.x);
    const int row = int(tg.y);
    if (h >= a.n_head || row >= a.rows) return;
    const int ns = a.n_splits;
    const ulong base = (ulong(row) * ulong(a.n_head) + ulong(h)) * ulong(ns);

    threadgroup float sw[64];
    threadgroup float s_inv_l;
    if (tid == 0u) {
        float mx = -INFINITY;
        for (int s = 0; s < ns; ++s) mx = max(mx, a.part_m[base + ulong(s)]);
        float L = 0.0f;
        for (int s = 0; s < ns; ++s) {
            const float ms = a.part_m[base + ulong(s)];
            const float w = (ms == -INFINITY || mx == -INFINITY) ? 0.0f : exp(ms - mx);
            sw[s] = w;
            L = fma(w, a.part_l[base + ulong(s)], L);
        }
        s_inv_l = (L > 0.0f) ? (1.0f / L) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(tid) < a.head_dim) {
        float sum = 0.0f;
        for (int s = 0; s < ns; ++s) {
            sum = fma(sw[s], a.part_acc[(base + ulong(s)) * ulong(a.head_dim) + ulong(tid)], sum);
        }
        const ulong dst_i = (ulong(row) * ulong(a.n_head) + ulong(h)) * ulong(a.head_dim) + ulong(tid);
        const float val = sum * s_inv_l;
        a.out[dst_i] = val;
        if (a.out_h) a.out_h[dst_i] = half(clamp(val, -65504.0f, 65504.0f));
    }
}

#ifdef POLY_NEMO_MPP
// Apple10 Metal 4 NAX MQA FlashAttention for Prefill / Large Batches (n_head == 16, head_dim == 256).
// 1 TG per query row, 128 threads (4 SGs): SG 0..3 split the 256 head_dim into 4 x 64-dim slices!
// Q[16, 256] * K[32, 256]^T -> S[16, 32] on NAX, online softmax, P[16, 32] * V[32, 256] on NAX!
// Grid: {rows, 1, 1}, Threads: 128 (4 SGs).
kernel void nemo_attend_mqa_mpp(constant NemoAttnArgs& a [[buffer(0)]],
                                uint tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const int row = int(tg);
    if (row >= a.rows) return;
    const long p = nemo_pos_of(a.at, a.pos, row);
    const bool is_dense = (row < a.dense_rows) || (int(p + 1) <= a.top_k);
    const int n_keys = is_dense ? int(p + 1) : a.top_k;
    if (n_keys <= 0) return;
    device const int* srow = is_dense ? nullptr : (a.sel + ulong(row) * ulong(a.sel_stride));

    // TGSM layout (total ~28 KiB <= 32 KiB limit):
    //   sQ[16 * 256] = 8 KiB (half)
    //   sKV[32 * 256] = 16 KiB (half, reused for K then V per chunk!)
    //   sPart[4][16 * 32] = 8 KiB (float, per-SG QK^T partial) — WAIT: 8+16+8 = 32 KiB!
    //   Better: sQ is 8 KiB, sK is 16 KiB (reused for V!), sS[16*32] = 2 KiB + sP[16*32] = 1 KiB (half) + sOut[4][16*64] = 16 KiB?
    //   Even better: let SG 0..3 each compute 8 of the 32 keys for QK^T? No, 16x32x64 per SG -> reduce 4 partial 16x32 in sPart[2][16*32] or use 16x16x256 across 4 SGs (2x2 or 1x4)!
    //   CHECK THIS: If CHUNK = 32 keys, each SG owns 8 keys? No, matmul2d<16, 16, 256> does ALL 256 K-dims inside ONE SG!
    //   WAIT A SECOND!! Look at matmul2d<16, 16, 256>:
    //   - 4 SGs = 4 x 16 = 64 keys per chunk, OR 2 SGs x 16 = 32 keys for QK^T (zero cross-SG reduction!) AND 4 SGs x 64 dims for P*V (16x64x32 per SG, zero cross-SG reduction!)!
    //   - Let's check TGSM for CHUNK = 32 keys:
    //     sQ[16 * 256] half = 8192 B
    //     sK[32 * 256] half = 16384 B (reused for V!)
    //     sS[16 * 32] float = 2048 B (SG 0 does keys 0..15, SG 1 does keys 16..31 — ZERO partial sum buffers!!)
    //     sP[16 * 32] half  = 1024 B
    //     sTmpO[4][16 * 64] — NO! Accumulate O directly in cooperative_tensor registers! ZERO sTmpO needed!!
    //     Total TGSM = 8192 + 16384 + 2048 + 1024 + 256 = 27,904 B (< 32 KiB!!)!
    threadgroup half sQ[16 * 256];
    threadgroup half sKV[32 * 256];
    threadgroup float sS[16 * 32];
    threadgroup half sP[16 * 32];
    threadgroup float sM[16];
    threadgroup float sL[16];
    threadgroup float sAlpha[16];
    threadgroup uchar sValid[32];

    // Load Q[16, 256] into sQ (FP16)
    device const float4* q_src = reinterpret_cast<device const float4*>(a.q + ulong(row) * 16ul * 256ul);
    threadgroup half4* sq4 = reinterpret_cast<threadgroup half4*>(sQ);
    for (int i = int(tid); i < 1024; i += 128) {
        sq4[i] = half4(clamp(q_src[i], -65504.0f, 65504.0f));
    }
    if (tid < 16u) {
        sM[tid] = -INFINITY;
        sL[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Prepare P*V cooperative accumulator in registers: each SG owns 64 output dims [sg*64 .. sg*64+63]
    constexpr auto desc_qk = matmul2d_descriptor(16, 16, 256, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, 64, 32, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(sQ, dextents<int32_t, 2>(256, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(sP, dextents<int32_t, 2>(32, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tKV(sKV, dextents<int32_t, 2>(256, 32));
    auto tV_sub = tKV.template slice<64, 32>(int(sg) * 64, 0);

    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tP)>;
    using VType = __tensor_ops_detail::__remove_addrspace_t<decltype(tV_sub)>;
    auto acc = op_pv.template get_destination_cooperative_tensor<PType, VType, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (int k0 = 0; k0 < n_keys; k0 += 32) {
        const int cnt = min(32, n_keys - k0);
        if (tid < 32u) {
            if (int(tid) < cnt) {
                const int key = is_dense ? (k0 + int(tid)) : srow[k0 + int(tid)];
                sValid[tid] = (key >= 0 && long(key) <= p) ? 1u : 0u;
            } else {
                sValid[tid] = 0u;
            }
        }
        // Stage 32 K rows into sKV
        for (int j = int(sg); j < 32; j += 4) {
            const int key = (j < cnt) ? (is_dense ? (k0 + j) : srow[k0 + j]) : -1;
            const bool ok = (key >= 0 && long(key) <= p);
            threadgroup half* dst = sKV + j * 256;
            if (ok) {
                if (a.kv_q8) {
                    device const char* kc = static_cast<device const char*>(a.k_cache) + ulong(key) * 256ul;
                    device const half* ks = a.k_scales + ulong(key) * 8ul;
                    for (int b = 0; b < 8; ++b) {
                        dst[b * 32 + int(lane)] = half(float(kc[b * 32 + int(lane)]) * float(ks[b]));
                    }
                } else {
                    device const half4* kh = reinterpret_cast<device const half4*>(
                        static_cast<device const half*>(a.k_cache) + ulong(key) * 256ul);
                    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
                    d4[lane] = kh[lane];
                    d4[lane + 32u] = kh[lane + 32u];
                }
            } else {
                threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
                d4[lane] = half4(0.0h);
                d4[lane + 32u] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // SG 0 computes Q * K[0..15]^T -> sS[:, 0..15]; SG 1 computes Q * K[16..31]^T -> sS[:, 16..31]
        if (sg < 2u) {
            const int k_off = int(sg) * 16;
            tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK_sub(
                sKV + k_off * 256, dextents<int32_t, 2>(256, 16));
            auto tS_sub = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                sS, dextents<int32_t, 2>(32, 16)).template slice<16, 16>(k_off, 0);
            using QType = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ)>;
            using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(tK_sub)>;
            auto s_ct = op_qk.template get_destination_cooperative_tensor<QType, KType, float>();
            op_qk.run(tQ, tK_sub, s_ct);
            s_ct.store(tS_sub);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax: 128 threads = 16 heads x 8 threads/head (4 keys/thread)
        {
            const int h = int(tid >> 3u);
            const int sub = int(tid & 7u);
            float xv[4];
            float mx = -INFINITY;
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                xv[j] = sValid[c] ? (sS[h * 32 + c] * a.scale) : -INFINITY;
                mx = max(mx, xv[j]);
            }
            mx = max(mx, simd_shuffle_xor(mx, 4));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            mx = max(mx, simd_shuffle_xor(mx, 1));
            const float m_old = sM[h];
            const bool any = (mx != -INFINITY);
            const float m_new = any ? max(m_old, mx) : m_old;
            float sum = 0.0f;
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const float pv = (any && xv[j] != -INFINITY) ? exp(xv[j] - m_new) : 0.0f;
                sP[h * 32 + sub * 4 + j] = half(pv);
                sum += pv;
            }
            sum += simd_shuffle_xor(sum, 4);
            sum += simd_shuffle_xor(sum, 2);
            sum += simd_shuffle_xor(sum, 1);
            if (sub == 0) {
                const float alpha = any ? ((m_old == -INFINITY) ? 0.0f : exp(m_old - m_new)) : 1.0f;
                sAlpha[h] = alpha;
                sL[h] = fma(sL[h], alpha, sum);
                sM[h] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 32 V rows into sKV
        for (int j = int(sg); j < 32; j += 4) {
            const int key = (j < cnt) ? (is_dense ? (k0 + j) : srow[k0 + j]) : -1;
            const bool ok = (key >= 0 && long(key) <= p);
            threadgroup half* dst = sKV + j * 256;
            if (ok) {
                if (a.kv_q8) {
                    device const char* vc = static_cast<device const char*>(a.v_cache) + ulong(key) * 256ul;
                    device const half* vs = a.v_scales + ulong(key) * 8ul;
                    for (int b = 0; b < 8; ++b) {
                        dst[b * 32 + int(lane)] = half(float(vc[b * 32 + int(lane)]) * float(vs[b]));
                    }
                } else {
                    device const half4* vh = reinterpret_cast<device const half4*>(
                        static_cast<device const half*>(a.v_cache) + ulong(key) * 256ul);
                    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
                    d4[lane] = vh[lane];
                    d4[lane + 32u] = vh[lane + 32u];
                }
            } else {
                threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
                d4[lane] = half4(0.0h);
                d4[lane + 32u] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale running accumulator by sAlpha[h], then P * V accumulate into acc!
        if (k0 > 0) {
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto coord = acc.get_multidimensional_index(i);
                    acc[i] *= sAlpha[int(coord[1])];
                }
            }
        }
        op_pv.run(tP, tV_sub, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize by sL[h] and store to a.out[row, 16, 256]
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto coord = acc.get_multidimensional_index(i);
            const int d_local = int(coord[0]);
            const int h = int(coord[1]);
            const float l = sL[h];
            const float v = (l > 0.0f) ? (acc[i] / l) : 0.0f;
            const ulong dst_i = (ulong(row) * 16ul + ulong(h)) * 256ul + ulong(int(sg) * 64 + d_local);
            a.out[dst_i] = v;
            if (a.out_h) a.out_h[dst_i] = half(clamp(v, -65504.0f, 65504.0f));
        }
    }
}
#endif

// ============================================================================
// 6. GPU Routing + Descending-m Grouping + Exact Zero-Skipping MXFP4 MoE
// ============================================================================

constant constexpr int kNemoMaxExperts = 512;
constant constexpr int kNemoMaxRoutes  = 49152;

struct NemoMoeGroup {
    int n_groups;
    int total_routes;
    int expert_id[kNemoMaxExperts];
    int start[kNemoMaxExperts + 1];
    int member[kNemoMaxRoutes];
    int tok_of[kNemoMaxRoutes];
};

struct NemoRouteArgs {
    device const float* logits;   // [rows, n_expert]
    device const float* bias;     // [n_expert] (opt)
    device int* ids;              // [rows, n_used]
    device float* weights;        // [rows, n_used]
    device NemoMoeGroup* grp;     // (opt) grouped descriptor
    int rows;
    int n_expert;
    int n_used;
    int w_norm;
    float min_sum;
    float w_scale;
};
static_assert(sizeof(NemoRouteArgs) == 64, "NemoRouteArgs size");

// Single-TG GPU top-k routing (sigmoid + bias, smallest id tie-break) + optional NemoMoeGroup builder.
// Supports rows = 1..2048, n_expert <= 512, n_used <= 32.
// Grid: {1, 1, 1}, Threads: 256 (8 SGs x 32 lanes).
kernel void nemo_route_group(constant NemoRouteArgs& a [[buffer(0)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const int n_exp = a.n_expert;
    const int n_used = a.n_used;
    const int rows = a.rows;

    // Ultra-fast 1-barrier rows == 1 path (100% of plain decode & draft_step; n_used <= 16, n_exp <= 512):
    // Each of the 8 SGs extracts its local top-n_used in registers (0 TG barriers), 1 single barrier, then SG 0 merges!
    if (rows == 1 && n_exp <= 512 && n_used <= 16) {
        const int e0 = int(sg) * 64 + int(lane);
        const int e1 = e0 + 32;
        const float p0 = (e0 < n_exp) ? (1.0f / (1.0f + exp(-a.logits[e0]))) : 0.0f;
        float pk0 = (e0 < n_exp) ? (p0 + (a.bias ? a.bias[e0] : 0.0f)) : -INFINITY;
        const float p1 = (e1 < n_exp) ? (1.0f / (1.0f + exp(-a.logits[e1]))) : 0.0f;
        float pk1 = (e1 < n_exp) ? (p1 + (a.bias ? a.bias[e1] : 0.0f)) : -INFINITY;

        threadgroup float s_cval[8 * 16];
        threadgroup int   s_cid[8 * 16];
        threadgroup float s_cp[8 * 16];
        threadgroup float s_picked_p[16];

        for (int k = 0; k < n_used; ++k) {
            float b = pk0;
            int bi = (e0 < n_exp) ? e0 : 0x7FFFFFFF;
            if (e1 < n_exp && (pk1 > b || (pk1 == b && e1 < bi))) {
                b = pk1;
                bi = e1;
            }
#pragma clang loop unroll(full)
            for (ushort o = 16u; o > 0u; o >>= 1u) {
                const float ov = simd_shuffle_xor(b, o);
                const int oi = simd_shuffle_xor(bi, o);
                if (ov > b || (ov == b && oi < bi)) {
                    b = ov;
                    bi = oi;
                }
            }
            const int slot = int(sg) * 16 + k;
            if (bi == 0x7FFFFFFF) {
                if (lane == 0u) {
                    s_cval[slot] = -INFINITY;
                    s_cid[slot] = 0x7FFFFFFF;
                    s_cp[slot] = 0.0f;
                }
            } else if (e0 == bi) {
                pk0 = -INFINITY;
                s_cval[slot] = b;
                s_cid[slot] = bi;
                s_cp[slot] = p0;
            } else if (e1 == bi) {
                pk1 = -INFINITY;
                s_cval[slot] = b;
                s_cid[slot] = bi;
                s_cp[slot] = p1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const int total_c = 8 * n_used; // <= 128 -> <= 4 per lane
            float cv[4], cp[4];
            int ci[4];
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const int idx = int(lane) + j * 32;
                if (idx < total_c) {
                    const int s_i = idx / n_used;
                    const int k_i = idx - s_i * n_used;
                    const int slot = s_i * 16 + k_i;
                    cv[j] = s_cval[slot];
                    ci[j] = s_cid[slot];
                    cp[j] = s_cp[slot];
                } else {
                    cv[j] = -INFINITY;
                    ci[j] = 0x7FFFFFFF;
                    cp[j] = 0.0f;
                }
            }
            for (int k = 0; k < n_used; ++k) {
                float gb = cv[0];
                int gbi = ci[0];
#pragma clang loop unroll(full)
                for (int j = 1; j < 4; ++j) {
                    if (cv[j] > gb || (cv[j] == gb && ci[j] < gbi)) {
                        gb = cv[j];
                        gbi = ci[j];
                    }
                }
#pragma clang loop unroll(full)
                for (ushort o = 16u; o > 0u; o >>= 1u) {
                    const float ov = simd_shuffle_xor(gb, o);
                    const int oi = simd_shuffle_xor(gbi, o);
                    if (ov > gb || (ov == gb && oi < gbi)) {
                        gb = ov;
                        gbi = oi;
                    }
                }
#pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    if (ci[j] == gbi) {
                        cv[j] = -INFINITY;
                        s_picked_p[k] = cp[j];
                        a.ids[k] = gbi;
                        if (a.grp) {
                            a.grp->expert_id[k] = gbi;
                            a.grp->start[k] = k;
                            a.grp->member[k] = k;
                            a.grp->tok_of[k] = 0;
                        }
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const float pv = (int(lane) < n_used) ? s_picked_p[lane] : 0.0f;
            const float sum = simd_sum(pv);
            const float denom = a.w_norm ? max(sum, a.min_sum) : 1.0f;
            if (int(lane) < n_used) {
                float w = pv / denom;
                if (a.w_scale != 0.0f) w *= a.w_scale;
                a.weights[lane] = w;
            }
            if (lane == 0u && a.grp) {
                a.grp->start[n_used] = n_used;
                a.grp->n_groups = n_used;
                a.grp->total_routes = n_used;
            }
        }
        return;
    }

    // Ultra-fast 2-barrier multi-row verify/draft path (rows in 2..8, n_exp <= 512, n_used <= 16, total <= 64):
    // 2 SGs/row when rows <= 4 (only 8 elems/lane -> 2x faster!) + 512-bit bitset compaction (0 512-elem atomic scan!).
    if (rows >= 2 && rows <= 8 && n_exp <= 512 && n_used <= 16 && rows * n_used <= 64) {
        const int total = rows * n_used;
        threadgroup atomic_uint s_bits[16];
        threadgroup float s_hval[4][2][16];
        threadgroup int   s_hid[4][2][16];
        threadgroup float s_hp[4][2][16];
        threadgroup float s_p[8][16];
        threadgroup int   s_ids[64];
        threadgroup int   s_gexp[64];

        if (tid < 16u) atomic_store_explicit(&s_bits[tid], 0u, memory_order_relaxed);

        if (rows <= 4) {
            const int row = int(sg >> 1u);
            const int half_id = int(sg & 1u);
            if (row < rows) {
                device const float* lr = a.logits + ulong(row) * ulong(n_exp);
                float p[8], pick[8];
                const int e_base = half_id * 256;
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    const int e = e_base + j * 32 + int(lane);
                    if (e < n_exp) {
                        p[j] = 1.0f / (1.0f + exp(-lr[e]));
                        pick[j] = p[j] + (a.bias ? a.bias[e] : 0.0f);
                    } else {
                        p[j] = 0.0f;
                        pick[j] = -INFINITY;
                    }
                }
                for (int k = 0; k < n_used; ++k) {
                    float b = pick[0];
                    int bi = (e_base + int(lane) < n_exp) ? (e_base + int(lane)) : 0x7FFFFFFF;
#pragma clang loop unroll(full)
                    for (int j = 1; j < 8; ++j) {
                        const int e = e_base + j * 32 + int(lane);
                        if (e < n_exp && (pick[j] > b || (pick[j] == b && e < bi))) {
                            b = pick[j];
                            bi = e;
                        }
                    }
#pragma clang loop unroll(full)
                    for (ushort o = 16u; o > 0u; o >>= 1u) {
                        const float ov = simd_shuffle_xor(b, o);
                        const int oi = simd_shuffle_xor(bi, o);
                        if (ov > b || (ov == b && oi < bi)) { b = ov; bi = oi; }
                    }
                    if (bi == 0x7FFFFFFF) {
                        if (lane == 0u) {
                            s_hval[row][half_id][k] = -INFINITY;
                            s_hid[row][half_id][k] = 0x7FFFFFFF;
                            s_hp[row][half_id][k] = 0.0f;
                        }
                    } else {
#pragma clang loop unroll(full)
                        for (int j = 0; j < 8; ++j) {
                            if (e_base + j * 32 + int(lane) == bi) {
                                pick[j] = -INFINITY;
                                s_hval[row][half_id][k] = b;
                                s_hid[row][half_id][k] = bi;
                                s_hp[row][half_id][k] = p[j];
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (int(sg) < rows) {
                const int row = int(sg);
                const int total_c = 2 * n_used;
                float cv = -INFINITY, cp = 0.0f;
                int ci = 0x7FFFFFFF;
                if (int(lane) < total_c) {
                    const int hi = (int(lane) >= n_used) ? 1 : 0;
                    const int ki = int(lane) - hi * n_used;
                    cv = s_hval[row][hi][ki];
                    ci = s_hid[row][hi][ki];
                    cp = s_hp[row][hi][ki];
                }
                for (int k = 0; k < n_used; ++k) {
                    float gb = cv;
                    int gbi = ci;
#pragma clang loop unroll(full)
                    for (ushort o = 16u; o > 0u; o >>= 1u) {
                        const float ov = simd_shuffle_xor(gb, o);
                        const int oi = simd_shuffle_xor(gbi, o);
                        if (ov > gb || (ov == gb && oi < gbi)) { gb = ov; gbi = oi; }
                    }
                    if (ci == gbi) {
                        cv = -INFINITY;
                        s_p[row][k] = cp;
                        const int idx = row * n_used + k;
                        s_ids[idx] = gbi;
                        a.ids[idx] = gbi;
                        if (a.grp && gbi >= 0 && gbi < n_exp) {
                            atomic_fetch_or_explicit(&s_bits[gbi >> 5], 1u << uint(gbi & 31), memory_order_relaxed);
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const float pv = (int(lane) < n_used) ? s_p[row][lane] : 0.0f;
                const float sum = simd_sum(pv);
                const float denom = a.w_norm ? max(sum, a.min_sum) : 1.0f;
                if (int(lane) < n_used) {
                    float w = pv / denom;
                    if (a.w_scale != 0.0f) w *= a.w_scale;
                    a.weights[ulong(row) * ulong(n_used) + ulong(lane)] = w;
                }
            }
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(sg) < rows) {
                const int row = int(sg);
                device const float* lr = a.logits + ulong(row) * ulong(n_exp);
                const int per = (n_exp + 31) >> 5;
                float p[16], pick[16];
                for (int j = 0; j < per; ++j) {
                    const int e = int(lane) + j * 32;
                    if (e < n_exp) {
                        p[j] = 1.0f / (1.0f + exp(-lr[e]));
                        pick[j] = p[j] + (a.bias ? a.bias[e] : 0.0f);
                    } else {
                        p[j] = 0.0f;
                        pick[j] = -INFINITY;
                    }
                }
                for (int k = 0; k < n_used; ++k) {
                    float best = -INFINITY;
                    int besti = 0x7FFFFFFF;
                    for (int j = 0; j < per; ++j) {
                        const int e = int(lane) + j * 32;
                        if (e < n_exp && (pick[j] > best || (pick[j] == best && e < besti))) {
                            best = pick[j]; besti = e;
                        }
                    }
#pragma clang loop unroll(full)
                    for (ushort o = 16u; o > 0u; o >>= 1u) {
                        const float ov = simd_shuffle_xor(best, o);
                        const int oi = simd_shuffle_xor(besti, o);
                        if (ov > best || (ov == best && oi < besti)) { best = ov; besti = oi; }
                    }
                    for (int j = 0; j < per; ++j) {
                        if (int(lane) + j * 32 == besti) {
                            pick[j] = -INFINITY;
                            s_p[row][k] = p[j];
                            const int idx = row * n_used + k;
                            s_ids[idx] = besti;
                            a.ids[idx] = besti;
                            if (a.grp && besti >= 0 && besti < n_exp) {
                                atomic_fetch_or_explicit(&s_bits[besti >> 5], 1u << uint(besti & 31), memory_order_relaxed);
                            }
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const float pv = (int(lane) < n_used) ? s_p[row][lane] : 0.0f;
                const float sum = simd_sum(pv);
                const float denom = a.w_norm ? max(sum, a.min_sum) : 1.0f;
                if (int(lane) < n_used) {
                    float w = pv / denom;
                    if (a.w_scale != 0.0f) w *= a.w_scale;
                    a.weights[ulong(row) * ulong(n_used) + ulong(lane)] = w;
                }
            }
        }

        if (!a.grp) return;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg != 0u) return;
        uint bits = (lane < 16u) ? atomic_load_explicit(&s_bits[lane], memory_order_relaxed) : 0u;
        const uint pc = popcount(bits);
        uint g_pos = simd_prefix_exclusive_sum(pc);
        const uint ng = simd_sum(pc);
        while (bits != 0u) {
            const uint b = ctz(bits);
            bits &= (bits - 1u);
            s_gexp[g_pos++] = int((lane << 5u) + b);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const int g0 = int(lane);
        const int g1 = int(lane) + 32;
        const int e0 = (g0 < int(ng)) ? s_gexp[g0] : -1;
        const int e1 = (g1 < int(ng)) ? s_gexp[g1] : -1;
        uint c0 = 0u, c1 = 0u;
        for (int i = 0; i < total; ++i) {
            const int id = s_ids[i];
            if (id == e0) ++c0;
            if (id == e1) ++c1;
        }
        const uint off0 = simd_prefix_exclusive_sum(c0);
        const uint sum0 = simd_sum(c0);
        const uint off1 = sum0 + simd_prefix_exclusive_sum(c1);

        if (g0 < int(ng)) {
            a.grp->expert_id[g0] = e0;
            a.grp->start[g0] = int(off0);
            uint cur = off0;
            for (int i = 0; i < total; ++i) {
                if (s_ids[i] == e0) {
                    a.grp->member[cur] = i;
                    a.grp->tok_of[cur] = i / n_used;
                    ++cur;
                }
            }
        }
        if (g1 < int(ng)) {
            a.grp->expert_id[g1] = e1;
            a.grp->start[g1] = int(off1);
            uint cur = off1;
            for (int i = 0; i < total; ++i) {
                if (s_ids[i] == e1) {
                    a.grp->member[cur] = i;
                    a.grp->tok_of[cur] = i / n_used;
                    ++cur;
                }
            }
        }
        if (lane == 0u) {
            a.grp->start[ng] = total;
            a.grp->n_groups = int(ng);
            a.grp->total_routes = total;
        }
        return;
    }

    const int per = (n_exp + 31) >> 5; // <= 16

    // Step 1: Route every row (8 SGs share rows stride 8, 1 SG per row!)
    for (int row = int(sg); row < rows; row += 8) {
        device const float* lr = a.logits + ulong(row) * ulong(n_exp);
        float p[16], pick[16];
        for (int j = 0; j < per; ++j) {
            const int e = int(lane) + j * 32;
            if (e < n_exp) {
                p[j] = 1.0f / (1.0f + exp(-lr[e]));
                pick[j] = p[j] + (a.bias ? a.bias[e] : 0.0f);
            } else {
                p[j] = 0.0f;
                pick[j] = -INFINITY;
            }
        }
        float sum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            float best = -INFINITY;
            int besti = 0x7FFFFFFF;
            for (int j = 0; j < per; ++j) {
                const int e = int(lane) + j * 32;
                if (e < n_exp && (pick[j] > best || (pick[j] == best && e < besti))) {
                    best = pick[j];
                    besti = e;
                }
            }
            for (uint o = 16u; o > 0u; o >>= 1u) {
                const float ov = simd_shuffle_xor(best, o);
                const int oi = simd_shuffle_xor(besti, o);
                if (ov > best || (ov == best && oi < besti)) {
                    best = ov;
                    besti = oi;
                }
            }
            float mine = 0.0f;
            for (int j = 0; j < per; ++j) {
                if (int(lane) + j * 32 == besti) {
                    mine = p[j];
                    pick[j] = -INFINITY;
                }
            }
            const float pw = simd_broadcast(mine, ushort(besti & 31));
            sum += pw;
            if (lane == 0u) {
                a.ids[ulong(row) * ulong(n_used) + ulong(k)] = besti;
                a.weights[ulong(row) * ulong(n_used) + ulong(k)] = pw;
            }
        }
        if (lane == 0u) {
            const float denom = a.w_norm ? max(sum, a.min_sum) : 1.0f;
            for (int k = 0; k < n_used; ++k) {
                float w = a.weights[ulong(row) * ulong(n_used) + ulong(k)] / denom;
                if (a.w_scale != 0.0f) w *= a.w_scale;
                a.weights[ulong(row) * ulong(n_used) + ulong(k)] = w;
            }
        }
    }

    if (!a.grp) return;
    threadgroup_barrier(mem_flags::mem_device);

    // Step 2: Parallel 8-SG histogram + simd_prefix_exclusive_sum compaction (0 serial 512-iter scan!)
    const int total = rows * n_used;
    threadgroup atomic_uint s_cnt[kNemoMaxExperts];
    threadgroup int s_exp_slot[kNemoMaxExperts];
    threadgroup atomic_uint s_cursor[kNemoMaxExperts];
    threadgroup uint s_sg_ng[8];
    threadgroup uint s_sg_acc[8];

    for (int e = int(tid); e < n_exp; e += 256) {
        atomic_store_explicit(&s_cnt[e], 0u, memory_order_relaxed);
        s_exp_slot[e] = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < total; i += 256) {
        const int e = a.ids[i];
        if (e >= 0 && e < n_exp) {
            atomic_fetch_add_explicit(&s_cnt[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base_ng = 0u;
    uint base_acc = 0u;
    for (int chunk = 0; chunk < n_exp; chunk += 256) {
        const int e = chunk + int(tid);
        const uint c = (e < n_exp) ? atomic_load_explicit(&s_cnt[e], memory_order_relaxed) : 0u;
        const uint act = (c > 0u) ? 1u : 0u;
        const uint p_ng = simd_prefix_exclusive_sum(act);
        const uint p_acc = simd_prefix_exclusive_sum(c);
        if (lane == 31u) {
            s_sg_ng[sg] = p_ng + act;
            s_sg_acc[sg] = p_acc + c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_ng = 0u, sg_acc = 0u, tot_ng = 0u, tot_acc = 0u;
#pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) {
            if (s < sg) {
                sg_ng += s_sg_ng[s];
                sg_acc += s_sg_acc[s];
            }
            tot_ng += s_sg_ng[s];
            tot_acc += s_sg_acc[s];
        }
        if (act != 0u) {
            const uint g = base_ng + sg_ng + p_ng;
            const uint off = base_acc + sg_acc + p_acc;
            a.grp->expert_id[g] = e;
            a.grp->start[g] = int(off);
            s_exp_slot[e] = int(g);
            atomic_store_explicit(&s_cursor[g], off, memory_order_relaxed);
        }
        base_ng += tot_ng;
        base_acc += tot_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        a.grp->start[base_ng] = int(base_acc);
        a.grp->n_groups = int(base_ng);
        a.grp->total_routes = int(base_acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < total; i += 256) {
        const int e = a.ids[i];
        if (e >= 0 && e < n_exp) {
            const int g = s_exp_slot[e];
            const uint dst = atomic_fetch_add_explicit(&s_cursor[g], 1u, memory_order_relaxed);
            a.grp->member[dst] = i;
            a.grp->tok_of[dst] = i / n_used;
        }
    }
}

// 64-core parallel top-k routing for prefill (rows > 16): 8 SGs = 8 rows per TG!
// Grid: {ceil(rows / 8), 1, 1}, Threads: 256.
kernel void nemo_route_tokens(constant NemoRouteArgs& a [[buffer(0)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const int row = int(tg) * 8 + int(sg);
    if (row >= a.rows) return;
    const int n_exp = a.n_expert;
    const int n_used = a.n_used;
    const int per = (n_exp + 31) >> 5;

    device const float* lr = a.logits + ulong(row) * ulong(n_exp);
    float p[16], pick[16];
    for (int j = 0; j < per; ++j) {
        const int e = int(lane) + j * 32;
        if (e < n_exp) {
            p[j] = 1.0f / (1.0f + exp(-lr[e]));
            pick[j] = p[j] + (a.bias ? a.bias[e] : 0.0f);
        } else {
            p[j] = 0.0f;
            pick[j] = -INFINITY;
        }
    }
    float sum = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        float best = -INFINITY;
        int besti = 0x7FFFFFFF;
        for (int j = 0; j < per; ++j) {
            const int e = int(lane) + j * 32;
            if (e < n_exp && (pick[j] > best || (pick[j] == best && e < besti))) {
                best = pick[j];
                besti = e;
            }
        }
#pragma clang loop unroll(full)
        for (ushort o = 16u; o > 0u; o >>= 1u) {
            const float ov = simd_shuffle_xor(best, o);
            const int oi = simd_shuffle_xor(besti, o);
            if (ov > best || (ov == best && oi < besti)) {
                best = ov;
                besti = oi;
            }
        }
        float mine = 0.0f;
        for (int j = 0; j < per; ++j) {
            if (int(lane) + j * 32 == besti) {
                mine = p[j];
                pick[j] = -INFINITY;
            }
        }
        const float pw = simd_broadcast(mine, ushort(besti & 31));
        sum += pw;
        if (lane == 0u) {
            a.ids[ulong(row) * ulong(n_used) + ulong(k)] = besti;
            a.weights[ulong(row) * ulong(n_used) + ulong(k)] = pw;
        }
    }
    if (lane == 0u) {
        const float denom = a.w_norm ? max(sum, a.min_sum) : 1.0f;
        for (int k = 0; k < n_used; ++k) {
            float w = a.weights[ulong(row) * ulong(n_used) + ulong(k)] / denom;
            if (a.w_scale != 0.0f) w *= a.w_scale;
            a.weights[ulong(row) * ulong(n_used) + ulong(k)] = w;
        }
    }
}

// Stage 2 of parallel prefill routing: build NemoMoeGroup histogram + scatter from precomputed a.ids.
// Grid: {1, 1, 1}, Threads: 256.
kernel void nemo_group_build(constant NemoRouteArgs& a [[buffer(0)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    if (!a.grp) return;
    const int n_exp = a.n_expert;
    const int n_used = a.n_used;
    const int total = a.rows * n_used;
    threadgroup atomic_uint s_cnt[kNemoMaxExperts];
    threadgroup int s_exp_slot[kNemoMaxExperts];
    threadgroup atomic_uint s_cursor[kNemoMaxExperts];
    threadgroup uint s_sg_ng[8];
    threadgroup uint s_sg_acc[8];

    for (int e = int(tid); e < n_exp; e += 256) {
        atomic_store_explicit(&s_cnt[e], 0u, memory_order_relaxed);
        s_exp_slot[e] = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < total; i += 256) {
        const int e = a.ids[i];
        if (e >= 0 && e < n_exp) {
            atomic_fetch_add_explicit(&s_cnt[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base_ng = 0u;
    uint base_acc = 0u;
    for (int chunk = 0; chunk < n_exp; chunk += 256) {
        const int e = chunk + int(tid);
        const uint c = (e < n_exp) ? atomic_load_explicit(&s_cnt[e], memory_order_relaxed) : 0u;
        const uint act = (c > 0u) ? 1u : 0u;
        const uint p_ng = simd_prefix_exclusive_sum(act);
        const uint p_acc = simd_prefix_exclusive_sum(c);
        if (lane == 31u) {
            s_sg_ng[sg] = p_ng + act;
            s_sg_acc[sg] = p_acc + c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_ng = 0u, sg_acc = 0u, tot_ng = 0u, tot_acc = 0u;
#pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) {
            if (s < sg) {
                sg_ng += s_sg_ng[s];
                sg_acc += s_sg_acc[s];
            }
            tot_ng += s_sg_ng[s];
            tot_acc += s_sg_acc[s];
        }
        if (act != 0u) {
            const uint g = base_ng + sg_ng + p_ng;
            const uint off = base_acc + sg_acc + p_acc;
            a.grp->expert_id[g] = e;
            a.grp->start[g] = int(off);
            s_exp_slot[e] = int(g);
            atomic_store_explicit(&s_cursor[g], off, memory_order_relaxed);
        }
        base_ng += tot_ng;
        base_acc += tot_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        a.grp->start[base_ng] = int(base_acc);
        a.grp->n_groups = int(base_ng);
        a.grp->total_routes = int(base_acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < total; i += 256) {
        const int e = a.ids[i];
        if (e >= 0 && e < n_exp) {
            const int g = s_exp_slot[e];
            const uint dst = atomic_fetch_add_explicit(&s_cursor[g], 1u, memory_order_relaxed);
            a.grp->member[dst] = i;
            a.grp->tok_of[dst] = i / n_used;
        }
    }
}

// ---- Repack MXFP4 Down Matrix [no, ni] -> 32x32 Transposed-Nibble Tiles (0 Extra Bytes!) ----
// Original: no rows x n_kb blocks x 17 B (`e` + 16 B `qs`, lo nibble = kk 0..15, hi nibble = kk 16..31).
// Repacked: (no/32) x n_kb tiles x 544 B:
//   tile[0..31]             = e[r] for r = 0..31
//   tile[32 + kk*16 + r16]  = lo nibble: weight(ot*32 + r16, kb*32 + kk)
//                             hi nibble: weight(ot*32 + 16 + r16, kb*32 + kk)

struct NemoRepackArgs {
    device const uchar* src;
    device uchar* dst;
    int no;
    int ni;
};
static_assert(sizeof(NemoRepackArgs) == 24, "NemoRepackArgs size");

// Grid: {ni / 32, no / 32, 1}, Threads: 32 (1 SG per 32x32 tile!).
kernel void nemo_repack_mxfp4_down_tile32(constant NemoRepackArgs& a [[buffer(0)]],
                                          uint2 tg [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const int kb = int(tg.x);
    const int ot = int(tg.y);
    const int n_kb = a.ni >> 5;
    const ulong row_bytes = ulong(n_kb) * 17ul;

    device const uchar* src_blk = a.src + ulong(ot * 32 + int(lane)) * row_bytes + ulong(kb) * 17ul;
    device uchar* tile = a.dst + (ulong(ot) * ulong(n_kb) + ulong(kb)) * 544ul;

    tile[lane] = src_blk[0];

    threadgroup uchar s_nib[32][32];
    for (int j = 0; j < 16; ++j) {
        const uchar b = src_blk[1 + j];
        s_nib[lane][j]      = b & 0x0Fu;
        s_nib[lane][16 + j] = b >> 4u;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device uchar* col_dst = tile + 32ul + ulong(lane) * 16ul;
    for (int r = 0; r < 16; ++r) {
        col_dst[r] = uchar(s_nib[r][lane] | (s_nib[16 + r][lane] << 4u));
    }
}

// Batched indirect repack (repacks `count` experts into contiguous bounce buffer in 1 dispatch!)
struct NemoRepackBatchArgs {
    device void* table;          // [n_expert] slot pointers
    device uchar* bounce;        // [count * exp_bytes]
    ulong w_off;                 // L.gu2()
    ulong exp_bytes;             // L.d_bytes
    int start_e;
    int count;
    int no;
    int ni;
};
static_assert(sizeof(NemoRepackBatchArgs) == 48, "NemoRepackBatchArgs size");

// Grid: {ni / 32, no / 32, count}, Threads: 32.
kernel void nemo_repack_mxfp4_down_batch(constant NemoRepackBatchArgs& a [[buffer(0)]],
                                         uint3 tg [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    const int bi = int(tg.z);
    if (bi >= a.count) return;
    device const uchar* base = static_cast<device const uchar* device const*>(a.table)[a.start_e + bi];
    if (!base) return;
    device const uchar* src = base + a.w_off;
    device uchar* dst = a.bounce + ulong(bi) * a.exp_bytes;
    const int kb = int(tg.x);
    const int ot = int(tg.y);
    const int n_kb = a.ni >> 5;
    const ulong row_bytes = ulong(n_kb) * 17ul;

    device const uchar* src_blk = src + ulong(ot * 32 + int(lane)) * row_bytes + ulong(kb) * 17ul;
    device uchar* tile = dst + (ulong(ot) * ulong(n_kb) + ulong(kb)) * 544ul;
    tile[lane] = src_blk[0];

    threadgroup uchar s_nib[32][32];
    for (int j = 0; j < 16; ++j) {
        const uchar b = src_blk[1 + j];
        s_nib[lane][j]      = b & 0x0Fu;
        s_nib[lane][16 + j] = b >> 4u;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device uchar* col_dst = tile + 32ul + ulong(lane) * 16ul;
    for (int r = 0; r < 16; ++r) {
        col_dst[r] = uchar(s_nib[r][lane] | (s_nib[16 + r][lane] << 4u));
    }
}

// Copy repacked bounce back to indirect expert slots in 1 dispatch!
// Grid: {ceil(exp_bytes / 16 / 256), count, 1}, Threads: 256.
kernel void nemo_copy_bounce_to_slots(constant NemoRepackBatchArgs& a [[buffer(0)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const int bi = int(tg.y);
    if (bi >= a.count) return;
    device uchar* base = static_cast<device uchar* device const*>(a.table)[a.start_e + bi];
    if (!base) return;
    device uchar* dst = base + a.w_off;
    device const uchar* src = a.bounce + ulong(bi) * a.exp_bytes;
    const ulong idx16 = ulong(tg.x) * 256ul + ulong(tid);
    const ulong byte_off = idx16 * 16ul;
    if (byte_off + 16ul <= a.exp_bytes) {
        *reinterpret_cast<device uint4*>(dst + byte_off) = *reinterpret_cast<device const uint4*>(src + byte_off);
    } else if (byte_off < a.exp_bytes) {
        for (ulong b = byte_off; b < a.exp_bytes; ++b) dst[b] = src[b];
    }
}

// ---- Repack MXFP4 Up Matrix [no, ni] -> 16-row 128-bit Aligned Tile16 (272 B/tile, 0 Extra Bytes!) ----
// tile[0..15]              = e[0..15] (16 B = 1 uint4)
// tile[16 + r16*16 .. +15] = 16 B nibbles for row ot16*16 + r16 (100% 16-byte aligned uint4!)

// Grid: {ni / 32, no / 32, 1}, Threads: 32 (lanes 0..15 -> ot16*2, lanes 16..31 -> ot16*2+1).
kernel void nemo_repack_mxfp4_up_tile16(constant NemoRepackArgs& a [[buffer(0)]],
                                        uint2 tg [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const int kb = int(tg.x);
    const int ot16 = int(tg.y) * 2 + int(lane >> 4u);
    const int r16 = int(lane & 15u);
    const int o = ot16 * 16 + r16;
    if (o >= a.no) return;
    const int n_kb = a.ni >> 5;
    const ulong row_bytes = ulong(n_kb) * 17ul;
    device const uchar* src_blk = a.src + ulong(o) * row_bytes + ulong(kb) * 17ul;
    device uchar* tile = a.dst + (ulong(ot16) * ulong(n_kb) + ulong(kb)) * 272ul;
    tile[r16] = src_blk[0];
    device uchar* dst_q = tile + 16ul + ulong(r16) * 16ul;
#pragma clang loop unroll(full)
    for (int j = 0; j < 16; ++j) dst_q[j] = src_blk[1 + j];
}

// Grid: {ni / 32, no / 32, count}, Threads: 32.
kernel void nemo_repack_mxfp4_up_batch(constant NemoRepackBatchArgs& a [[buffer(0)]],
                                       uint3 tg [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const int bi = int(tg.z);
    if (bi >= a.count) return;
    device const uchar* base = static_cast<device const uchar* device const*>(a.table)[a.start_e + bi];
    if (!base) return;
    device const uchar* src = base + a.w_off;
    device uchar* dst = a.bounce + ulong(bi) * a.exp_bytes;
    const int kb = int(tg.x);
    const int ot16 = int(tg.y) * 2 + int(lane >> 4u);
    const int r16 = int(lane & 15u);
    const int o = ot16 * 16 + r16;
    if (o >= a.no) return;
    const int n_kb = a.ni >> 5;
    const ulong row_bytes = ulong(n_kb) * 17ul;
    device const uchar* src_blk = src + ulong(o) * row_bytes + ulong(kb) * 17ul;
    device uchar* tile = dst + (ulong(ot16) * ulong(n_kb) + ulong(kb)) * 272ul;
    tile[r16] = src_blk[0];
    device uchar* dst_q = tile + 16ul + ulong(r16) * 16ul;
#pragma clang loop unroll(full)
    for (int j = 0; j < 16; ++j) dst_q[j] = src_blk[1 + j];
}

// ---- Repack MXFP4 Down Matrix [no, ni] -> 256-row 128-byte Apple-L2 Cacheline-Exact Sparse Tile256 (4352 B/tile, 0 Extra Bytes!) ----
// tile[0..255]                          = e[0..255] (2 exact 128 B cachelines!)
// tile[256 + kk*128 + sub*16 + j]       = nib(sub*32 + j, kk) | (nib(sub*32 + 16 + j, kk) << 4)
//   for sub = 0..7 (32 output rows each), j = 0..15.
// Every non-zero kk is EXACTLY 128 contiguous bytes (1 Apple Silicon L2 cacheline!) shared by 8 adjacent 32-row decode TGs
// (320 full-occupancy TGs on 64 cores!) AND unpacked 1-uint4/thread in single-acc 64x64 NAX MPP prefill!

// Grid: {ni / 32, no / 256, 1}, Threads: 256 (8 SGs x 32 lanes).
kernel void nemo_repack_mxfp4_down_tile256(constant NemoRepackArgs& a [[buffer(0)]],
                                           uint2 tg [[threadgroup_position_in_grid]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    const int kb = int(tg.x);
    const int ot = int(tg.y);
    const int n_kb = a.ni >> 5;
    const ulong row_bytes = ulong(n_kb) * 17ul;
    const int r = int(sg) * 32 + int(lane);
    device const uchar* src_blk = a.src + ulong(ot * 256 + r) * row_bytes + ulong(kb) * 17ul;
    device uchar* tile = a.dst + (ulong(ot) * ulong(n_kb) + ulong(kb)) * 4352ul;

    threadgroup uchar s_nib[256][32];
    tile[r] = src_blk[0];
    for (int j = 0; j < 16; ++j) {
        const uchar b = src_blk[1 + j];
        s_nib[r][j]      = b & 0x0Fu;
        s_nib[r][16 + j] = b >> 4u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane15 = lane & 15u;
    const uint half_sg = lane >> 4u;
    const int r_base = int(sg) * 32 + int(lane15);
    for (int kk = int(half_sg); kk < 32; kk += 2) {
        tile[256ul + ulong(kk) * 128ul + ulong(sg) * 16ul + ulong(lane15)] =
            uchar(s_nib[r_base][kk] | (s_nib[r_base + 16][kk] << 4u));
    }
}

// Grid: {ni / 32, no / 256, count}, Threads: 256 (8 SGs x 32 lanes).
kernel void nemo_repack_mxfp4_down_tile256_batch(constant NemoRepackBatchArgs& a [[buffer(0)]],
                                                 uint3 tg [[threadgroup_position_in_grid]],
                                                 uint sg [[simdgroup_index_in_threadgroup]],
                                                 uint lane [[thread_index_in_simdgroup]]) {
    const int bi = int(tg.z);
    if (bi >= a.count) return;
    device const uchar* base = static_cast<device const uchar* device const*>(a.table)[a.start_e + bi];
    if (!base) return;
    device const uchar* src = base + a.w_off;
    device uchar* dst = a.bounce + ulong(bi) * a.exp_bytes;
    const int kb = int(tg.x);
    const int ot = int(tg.y);
    const int n_kb = a.ni >> 5;
    const ulong row_bytes = ulong(n_kb) * 17ul;
    const int r = int(sg) * 32 + int(lane);
    device const uchar* src_blk = src + ulong(ot * 256 + r) * row_bytes + ulong(kb) * 17ul;
    device uchar* tile = dst + (ulong(ot) * ulong(n_kb) + ulong(kb)) * 4352ul;

    threadgroup uchar s_nib[256][32];
    tile[r] = src_blk[0];
    for (int j = 0; j < 16; ++j) {
        const uchar b = src_blk[1 + j];
        s_nib[r][j]      = b & 0x0Fu;
        s_nib[r][16 + j] = b >> 4u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane15 = lane & 15u;
    const uint half_sg = lane >> 4u;
    const int r_base = int(sg) * 32 + int(lane15);
    for (int kk = int(half_sg); kk < 32; kk += 2) {
        tile[256ul + ulong(kk) * 128ul + ulong(sg) * 16ul + ulong(lane15)] =
            uchar(s_nib[r_base][kk] | (s_nib[r_base + 16][kk] << 4u));
    }
}

// ---- Fused MXFP4 MoE Up + Squared-ReLU + nz_mask Bitmask Emission ----

struct NemoMoeArgs {
    device void* table;            // [n_expert] slot pointers (indirect_table)
    device const NemoMoeGroup* grp;
    device const float* x_in;      // up: latent_in [n_tok, latent]; down: mid_f32 [total_routes, n_ff_exp]
    device float* y_out;           // up: mid_f32 [total_routes, n_ff_exp]; down: dec_out [total_routes, latent]
    device uint* nz_mask;          // [total_routes, n_ff_exp / 32]
    ulong w_off;                   // up: 0, down: L.gu2()
    int ni;
    int no;
    int n_groups_cap;
    float clamp_limit;
};
static_assert(sizeof(NemoMoeArgs) == 64, "NemoMoeArgs size");

static inline float nemo_mxfp4_dot8_f4(float4 wlo, float4 whi, float4 xlo, float4 xhi, float b_acc) {
    b_acc = fma(wlo.x, xlo.x, b_acc);
    b_acc = fma(whi.x, xhi.x, b_acc);
    b_acc = fma(wlo.y, xlo.y, b_acc);
    b_acc = fma(whi.y, xhi.y, b_acc);
    b_acc = fma(wlo.z, xlo.z, b_acc);
    b_acc = fma(whi.z, xhi.z, b_acc);
    b_acc = fma(wlo.w, xlo.w, b_acc);
    b_acc = fma(whi.w, xhi.w, b_acc);
    return b_acc;
}

static inline float nemo_mxfp4_dot8_lut(uint u, float4 xlo, float4 xhi, float b_acc) {
    const uchar4 q = as_type<uchar4>(u);
    const float4 wlo = float4(kNemoMxfp4Lut[q.x & 15u], kNemoMxfp4Lut[q.y & 15u],
                              kNemoMxfp4Lut[q.z & 15u], kNemoMxfp4Lut[q.w & 15u]);
    const float4 whi = float4(kNemoMxfp4Lut[q.x >> 4u], kNemoMxfp4Lut[q.y >> 4u],
                              kNemoMxfp4Lut[q.z >> 4u], kNemoMxfp4Lut[q.w >> 4u]);
    return nemo_mxfp4_dot8_f4(wlo, whi, xlo, xhi, b_acc);
}

static inline float nemo_mxfp4_dot32_u4(uint4 qv, device const float* xp) {
    float acc = 0.0f;
    acc = nemo_mxfp4_dot8_lut(qv.x, *reinterpret_cast<device const float4*>(xp +  0), *reinterpret_cast<device const float4*>(xp + 16), acc);
    acc = nemo_mxfp4_dot8_lut(qv.y, *reinterpret_cast<device const float4*>(xp +  4), *reinterpret_cast<device const float4*>(xp + 20), acc);
    acc = nemo_mxfp4_dot8_lut(qv.z, *reinterpret_cast<device const float4*>(xp +  8), *reinterpret_cast<device const float4*>(xp + 24), acc);
    acc = nemo_mxfp4_dot8_lut(qv.w, *reinterpret_cast<device const float4*>(xp + 12), *reinterpret_cast<device const float4*>(xp + 28), acc);
    return acc;
}

// Coalesced 128-bit Tile16 MXFP4 Up + sqrelu + nz_mask (0-ULP bit-exact m_tot==1 == m_tot>=2!).
// 8 SGs (256 threads, 640 TGs = 5120 SGs = 80 SGs/core -> saturates M5 Ultra DRAM!):
// SG 0..3 cooperate on ot16_0 (rows 0..15) and SG 4..7 on ot16_1 (rows 16..31);
// inside each SG, half_sg=0/1 read ADJACENT kb & kb+1 of the SAME ot16 (544B contiguous burst, 0 8.7KiB warp split!),
// combine in registers via simd_shuffle_xor(16), then 4-SG reduce in ONLY 2 KiB TGSM!
// Grid: {(no + 31) / 32, n_groups_cap, 1}, Threads: 256 (8 SGs x 32 lanes).
kernel void nemo_moe_up_sqrelu_mxfp4_t16(constant NemoMoeArgs& a [[buffer(0)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    const int g = int(tg.y);
    if (g >= a.grp->n_groups) return;
    const int o_blk = int(tg.x);
    const int o0 = o_blk * 32;
    const int no = a.no;
    if (o0 >= no) return;

    const int e = a.grp->expert_id[g];
    const int r_start = a.grp->start[g];
    const int m_tot = a.grp->start[g + 1] - r_start;
    if (m_tot <= 0) return;

    const int ni = a.ni;
    const int n_kb = ni >> 5;
    device const uchar* w_base = static_cast<device const uchar* device const*>(a.table)[e] + a.w_off;

    const uint ot_half = sg >> 2u;       // 0 (rows 0..15) or 1 (rows 16..31)
    const uint k_sg    = sg & 3u;        // 0..3
    const uint half_sg = lane >> 4u;     // 0 or 1 (adjacent kb!)
    const uint r16     = lane & 15u;     // 0..15
    const int  ot16    = o_blk * 2 + int(ot_half);
    const int  o_row   = o0 + int(ot_half) * 16 + int(r16);
    const bool valid_row = (o_row < no);
    const int  k_init  = int(k_sg) * 2 + int(half_sg);
    device const uchar* ot_base = valid_row ? (w_base + ulong(ot16) * ulong(n_kb) * 272ul) : w_base;

    threadgroup float sRed[4][4][32]; // 2 KiB (2x smaller than Wave E!)

    if (m_tot == 1) {
        const int tok = a.grp->tok_of[r_start];
        device const float* xp = a.x_in + ulong(tok) * ulong(ni);
        float acc = 0.0f;
        if (valid_row) {
            for (int kb = k_init; kb < n_kb; kb += 8) {
                device const uchar* tile = ot_base + ulong(kb) * 272ul;
                const float d = nemo_e8m0_to_f32(tile[r16]);
                const uint4 qv = *reinterpret_cast<device const uint4*>(tile + 16u + ulong(r16) * 16ul);
                acc = fma(d, nemo_mxfp4_dot32_u4(qv, xp + kb * 32), acc);
            }
        }
        acc += simd_shuffle_xor(acc, 16);
        if (half_sg == 0u) sRed[0][k_sg][ot_half * 16u + r16] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const int my_o = o0 + int(lane);
            const bool valid_o = (my_o < no);
            const float sum = (sRed[0][0][lane] + sRed[0][1][lane]) + (sRed[0][2][lane] + sRed[0][3][lane]);
            const float act = valid_o ? nemo_sqrelu(sum, a.clamp_limit) : 0.0f;
            if (valid_o) a.y_out[ulong(r_start) * ulong(no) + ulong(my_o)] = act;
            const uint mask = nemo_ballot(act != 0.0f);
            if (lane == 0u) a.nz_mask[ulong(r_start) * ulong(no >> 5) + ulong(o_blk)] = mask;
        }
        return;
    }

    for (int r0 = 0; r0 < m_tot; r0 += 4) {
        const int rm = min(4, m_tot - r0);
        device const float* xp0 = a.x_in + ulong(a.grp->tok_of[r_start + r0 + 0]) * ulong(ni);
        device const float* xp1 = (rm > 1) ? (a.x_in + ulong(a.grp->tok_of[r_start + r0 + 1]) * ulong(ni)) : xp0;
        device const float* xp2 = (rm > 2) ? (a.x_in + ulong(a.grp->tok_of[r_start + r0 + 2]) * ulong(ni)) : xp0;
        device const float* xp3 = (rm > 3) ? (a.x_in + ulong(a.grp->tok_of[r_start + r0 + 3]) * ulong(ni)) : xp0;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (valid_row) {
            for (int kb = k_init; kb < n_kb; kb += 8) {
                device const uchar* tile = ot_base + ulong(kb) * 272ul;
                const float d = nemo_e8m0_to_f32(tile[r16]);
                const uint4 qv = *reinterpret_cast<device const uint4*>(tile + 16u + ulong(r16) * 16ul);
                const int k_base = kb * 32;
                const uint qs[4] = {qv.x, qv.y, qv.z, qv.w};
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    const uchar4 q = as_type<uchar4>(qs[j]);
                    const float4 wlo = float4(kNemoMxfp4Lut[q.x & 15u], kNemoMxfp4Lut[q.y & 15u],
                                              kNemoMxfp4Lut[q.z & 15u], kNemoMxfp4Lut[q.w & 15u]);
                    const float4 whi = float4(kNemoMxfp4Lut[q.x >> 4u], kNemoMxfp4Lut[q.y >> 4u],
                                              kNemoMxfp4Lut[q.z >> 4u], kNemoMxfp4Lut[q.w >> 4u]);
                    const int off = k_base + j * 4;
                    b0 = nemo_mxfp4_dot8_f4(wlo, whi, *reinterpret_cast<device const float4*>(xp0 + off),
                                            *reinterpret_cast<device const float4*>(xp0 + off + 16), b0);
                    if (rm > 1) b1 = nemo_mxfp4_dot8_f4(wlo, whi, *reinterpret_cast<device const float4*>(xp1 + off),
                                                        *reinterpret_cast<device const float4*>(xp1 + off + 16), b1);
                    if (rm > 2) b2 = nemo_mxfp4_dot8_f4(wlo, whi, *reinterpret_cast<device const float4*>(xp2 + off),
                                                        *reinterpret_cast<device const float4*>(xp2 + off + 16), b2);
                    if (rm > 3) b3 = nemo_mxfp4_dot8_f4(wlo, whi, *reinterpret_cast<device const float4*>(xp3 + off),
                                                        *reinterpret_cast<device const float4*>(xp3 + off + 16), b3);
                }
                a0 = fma(d, b0, a0);
                if (rm > 1) a1 = fma(d, b1, a1);
                if (rm > 2) a2 = fma(d, b2, a2);
                if (rm > 3) a3 = fma(d, b3, a3);
            }
        }
        a0 += simd_shuffle_xor(a0, 16);
        if (half_sg == 0u) sRed[0][k_sg][ot_half * 16u + r16] = a0;
        if (rm > 1) {
            a1 += simd_shuffle_xor(a1, 16);
            if (half_sg == 0u) sRed[1][k_sg][ot_half * 16u + r16] = a1;
        }
        if (rm > 2) {
            a2 += simd_shuffle_xor(a2, 16);
            if (half_sg == 0u) sRed[2][k_sg][ot_half * 16u + r16] = a2;
        }
        if (rm > 3) {
            a3 += simd_shuffle_xor(a3, 16);
            if (half_sg == 0u) sRed[3][k_sg][ot_half * 16u + r16] = a3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (int(sg) < rm) {
            const int r = int(sg);
            const int slot = r_start + r0 + r;
            const int my_o = o0 + int(lane);
            const bool valid_o = (my_o < no);
            const float sum = (sRed[r][0][lane] + sRed[r][1][lane]) + (sRed[r][2][lane] + sRed[r][3][lane]);
            const float act = valid_o ? nemo_sqrelu(sum, a.clamp_limit) : 0.0f;
            if (valid_o) a.y_out[ulong(slot) * ulong(no) + ulong(my_o)] = act;
            const uint mask = nemo_ballot(act != 0.0f);
            if (lane == 0u) a.nz_mask[ulong(slot) * ulong(no >> 5) + ulong(o_blk)] = mask;
        }
        if (r0 + 4 < m_tot) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Raw GGUF MXFP4 Up + sqrelu + nz_mask (exact same FMA order between m_tot==1 and m_tot>=2!).
kernel void nemo_moe_up_sqrelu_mxfp4(constant NemoMoeArgs& a [[buffer(0)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const int g = int(tg.y);
    if (g >= a.grp->n_groups) return;
    const int o_blk = int(tg.x);
    const int o0 = o_blk * 32;
    const int no = a.no;
    if (o0 >= no) return;

    const int e = a.grp->expert_id[g];
    const int r_start = a.grp->start[g];
    const int m_tot = a.grp->start[g + 1] - r_start;
    if (m_tot <= 0) return;

    const int ni = a.ni;
    const int n_kb = ni >> 5;
    const ulong row_bytes = ulong(n_kb) * 17ul;
    device const uchar* w_base = static_cast<device const uchar* device const*>(a.table)[e] + a.w_off;

    const uint sub_row = lane >> 3u;  // 0..3 (4 output rows per SG)
    const uint k_lane  = lane & 7u;   // 0..7 (8 lanes split n_kb blocks)
    const int my_o = o0 + int(sg) * 4 + int(sub_row);
    const bool valid_o = (my_o < no);
    device const uchar* w_row = valid_o ? (w_base + ulong(my_o) * row_bytes) : w_base;

    threadgroup float sAct[4][32]; // Only 512 B TGSM total!

    // Ultra-fast specialized path for m_tot == 1 (100% of plain decode & ~70% of MTP-3!)
    if (m_tot == 1) {
        const int tok = a.grp->tok_of[r_start];
        device const float* xp = a.x_in + ulong(tok) * ulong(ni);
        float acc = 0.0f;
        if (valid_o) {
            for (int kb = int(k_lane); kb < n_kb; kb += 8) {
                device const uchar* bl = w_row + ulong(kb) * 17ul;
                const float d = nemo_e8m0_to_f32(bl[0]);
                const int k_base = kb * 32;
                float b_acc = 0.0f;
#pragma clang loop unroll(full)
                for (int j4 = 0; j4 < 16; j4 += 4) {
                    const float4 xlo = *reinterpret_cast<device const float4*>(xp + k_base + j4);
                    const float4 xhi = *reinterpret_cast<device const float4*>(xp + k_base + 16 + j4);
                    const uchar q0 = bl[1 + j4], q1 = bl[2 + j4], q2 = bl[3 + j4], q3 = bl[4 + j4];
                    b_acc = fma(nemo_mxfp4_decode(q0 & 0x0Fu), xlo.x, b_acc);
                    b_acc = fma(nemo_mxfp4_decode(q0 >> 4u),   xhi.x, b_acc);
                    b_acc = fma(nemo_mxfp4_decode(q1 & 0x0Fu), xlo.y, b_acc);
                    b_acc = fma(nemo_mxfp4_decode(q1 >> 4u),   xhi.y, b_acc);
                    b_acc = fma(nemo_mxfp4_decode(q2 & 0x0Fu), xlo.z, b_acc);
                    b_acc = fma(nemo_mxfp4_decode(q2 >> 4u),   xhi.z, b_acc);
                    b_acc = fma(nemo_mxfp4_decode(q3 & 0x0Fu), xlo.w, b_acc);
                    b_acc = fma(nemo_mxfp4_decode(q3 >> 4u),   xhi.w, b_acc);
                }
                acc = fma(d, b_acc, acc);
            }
        }
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (k_lane == 0u) {
            sAct[0][sg * 4u + sub_row] = valid_o ? nemo_sqrelu(acc, a.clamp_limit) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float act = sAct[0][lane];
            const int o = o0 + int(lane);
            if (o < no) a.y_out[ulong(r_start) * ulong(no) + ulong(o)] = act;
            const uint mask = nemo_ballot(act != 0.0f);
            if (lane == 0u) a.nz_mask[ulong(r_start) * ulong(no >> 5) + ulong(o_blk)] = mask;
        }
        return;
    }

    // Grouped path (m_tot >= 2): chunk by 4 tokens in registers (zero dynamic array spills!)
    for (int r0 = 0; r0 < m_tot; r0 += 4) {
        const int rm = min(4, m_tot - r0);
        device const float* xp0 = a.x_in + ulong(a.grp->tok_of[r_start + r0 + 0]) * ulong(ni);
        device const float* xp1 = (rm > 1) ? (a.x_in + ulong(a.grp->tok_of[r_start + r0 + 1]) * ulong(ni)) : xp0;
        device const float* xp2 = (rm > 2) ? (a.x_in + ulong(a.grp->tok_of[r_start + r0 + 2]) * ulong(ni)) : xp0;
        device const float* xp3 = (rm > 3) ? (a.x_in + ulong(a.grp->tok_of[r_start + r0 + 3]) * ulong(ni)) : xp0;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (valid_o) {
            for (int kb = int(k_lane); kb < n_kb; kb += 8) {
                device const uchar* bl = w_row + ulong(kb) * 17ul;
                const float d = nemo_e8m0_to_f32(bl[0]);
                const int k_base = kb * 32;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma clang loop unroll(full)
                for (int j4 = 0; j4 < 16; j4 += 4) {
                    const uchar q0 = bl[1 + j4], q1 = bl[2 + j4], q2 = bl[3 + j4], q3 = bl[4 + j4];
                    const float w0l = nemo_mxfp4_decode(q0 & 0x0Fu), w0h = nemo_mxfp4_decode(q0 >> 4u);
                    const float w1l = nemo_mxfp4_decode(q1 & 0x0Fu), w1h = nemo_mxfp4_decode(q1 >> 4u);
                    const float w2l = nemo_mxfp4_decode(q2 & 0x0Fu), w2h = nemo_mxfp4_decode(q2 >> 4u);
                    const float w3l = nemo_mxfp4_decode(q3 & 0x0Fu), w3h = nemo_mxfp4_decode(q3 >> 4u);
                    {
                        const float4 xl = *reinterpret_cast<device const float4*>(xp0 + k_base + j4);
                        const float4 xh = *reinterpret_cast<device const float4*>(xp0 + k_base + 16 + j4);
                        b0 = fma(w0l, xl.x, b0); b0 = fma(w0h, xh.x, b0);
                        b0 = fma(w1l, xl.y, b0); b0 = fma(w1h, xh.y, b0);
                        b0 = fma(w2l, xl.z, b0); b0 = fma(w2h, xh.z, b0);
                        b0 = fma(w3l, xl.w, b0); b0 = fma(w3h, xh.w, b0);
                    }
                    if (rm > 1) {
                        const float4 xl = *reinterpret_cast<device const float4*>(xp1 + k_base + j4);
                        const float4 xh = *reinterpret_cast<device const float4*>(xp1 + k_base + 16 + j4);
                        b1 = fma(w0l, xl.x, b1); b1 = fma(w0h, xh.x, b1);
                        b1 = fma(w1l, xl.y, b1); b1 = fma(w1h, xh.y, b1);
                        b1 = fma(w2l, xl.z, b1); b1 = fma(w2h, xh.z, b1);
                        b1 = fma(w3l, xl.w, b1); b1 = fma(w3h, xh.w, b1);
                    }
                    if (rm > 2) {
                        const float4 xl = *reinterpret_cast<device const float4*>(xp2 + k_base + j4);
                        const float4 xh = *reinterpret_cast<device const float4*>(xp2 + k_base + 16 + j4);
                        b2 = fma(w0l, xl.x, b2); b2 = fma(w0h, xh.x, b2);
                        b2 = fma(w1l, xl.y, b2); b2 = fma(w1h, xh.y, b2);
                        b2 = fma(w2l, xl.z, b2); b2 = fma(w2h, xh.z, b2);
                        b2 = fma(w3l, xl.w, b2); b2 = fma(w3h, xh.w, b2);
                    }
                    if (rm > 3) {
                        const float4 xl = *reinterpret_cast<device const float4*>(xp3 + k_base + j4);
                        const float4 xh = *reinterpret_cast<device const float4*>(xp3 + k_base + 16 + j4);
                        b3 = fma(w0l, xl.x, b3); b3 = fma(w0h, xh.x, b3);
                        b3 = fma(w1l, xl.y, b3); b3 = fma(w1h, xh.y, b3);
                        b3 = fma(w2l, xl.z, b3); b3 = fma(w2h, xh.z, b3);
                        b3 = fma(w3l, xl.w, b3); b3 = fma(w3h, xh.w, b3);
                    }
                }
                a0 = fma(d, b0, a0);
                if (rm > 1) a1 = fma(d, b1, a1);
                if (rm > 2) a2 = fma(d, b2, a2);
                if (rm > 3) a3 = fma(d, b3, a3);
            }
        }

        a0 += simd_shuffle_xor(a0, 4); a0 += simd_shuffle_xor(a0, 2); a0 += simd_shuffle_xor(a0, 1);
        if (k_lane == 0u) sAct[0][sg * 4u + sub_row] = valid_o ? nemo_sqrelu(a0, a.clamp_limit) : 0.0f;
        if (rm > 1) {
            a1 += simd_shuffle_xor(a1, 4); a1 += simd_shuffle_xor(a1, 2); a1 += simd_shuffle_xor(a1, 1);
            if (k_lane == 0u) sAct[1][sg * 4u + sub_row] = valid_o ? nemo_sqrelu(a1, a.clamp_limit) : 0.0f;
        }
        if (rm > 2) {
            a2 += simd_shuffle_xor(a2, 4); a2 += simd_shuffle_xor(a2, 2); a2 += simd_shuffle_xor(a2, 1);
            if (k_lane == 0u) sAct[2][sg * 4u + sub_row] = valid_o ? nemo_sqrelu(a2, a.clamp_limit) : 0.0f;
        }
        if (rm > 3) {
            a3 += simd_shuffle_xor(a3, 4); a3 += simd_shuffle_xor(a3, 2); a3 += simd_shuffle_xor(a3, 1);
            if (k_lane == 0u) sAct[3][sg * 4u + sub_row] = valid_o ? nemo_sqrelu(a3, a.clamp_limit) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (int(sg) < rm) {
            const int r = int(sg);
            const int slot = r_start + r0 + r;
            const float act = sAct[r][lane];
            const int o = o0 + int(lane);
            if (o < no) a.y_out[ulong(slot) * ulong(no) + ulong(o)] = act;
            const uint mask = nemo_ballot(act != 0.0f);
            if (lane == 0u) a.nz_mask[ulong(slot) * ulong(no >> 5) + ulong(o_blk)] = mask;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#ifdef POLY_NEMO_MPP
// Apple10 Metal 4 NAX MXFP4 Up + sqrelu + nz_mask for grouped m >= 4 (prefill / wide verify!).
// Grid: {no / 32, n_groups_cap, 1}, Threads: 128 (4 SGs: 2x2 over 32 output rows, or K_SG=4 over ni!).
// Using K_SG = 4 over ni: each SG unpacks 1/4 of K blocks into TGSM half[32][32], runs matmul2d<16, 32, 32>
// against 16 tokens at a time!
kernel void nemo_moe_up_sqrelu_mxfp4_mpp(constant NemoMoeArgs& a [[buffer(0)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    const int g = int(tg.y);
    if (g >= a.grp->n_groups) return;
    const int o_blk = int(tg.x);
    const int o0 = o_blk * 32;
    const int no = a.no;
    if (o0 >= no) return;

    const int e = a.grp->expert_id[g];
    const int r_start = a.grp->start[g];
    const int m_tot = a.grp->start[g + 1] - r_start;
    if (m_tot <= 0) return;

    const int ni = a.ni;
    const int n_kb = ni >> 5;
    const ulong row_bytes = ulong(n_kb) * 17ul;
    device const uchar* w_base = static_cast<device const uchar* device const*>(a.table)[e] + a.w_off;

    // 4 SGs cooperate: K split across 2 SGs (K_SG=2), N split across 2 SGs (16 cols each) ->
    // or simpler: 1 SG per 16x16 tile? Even cleaner: 128 threads cooperatively unpack sW[32][32] (2 KiB) & sX[16][32] (1 KiB) per kb-step,
    // and SG 0 runs matmul2d<16, 32, 32> on sX * sW^T? Wait: 4 SGs each doing 1/4 of K into sRed[4][16*32] = 8 KiB!
    // Check TGSM: sW[4][32*32] half = 8 KiB, sX[4][16*32] half = 4 KiB, sRed[4][16*32] float = 8 KiB => Total 20 KiB!
    threadgroup half sW[4][32 * 32];
    threadgroup half sX[4][16 * 32];
    threadgroup float sRed[4][16 * 32];

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tX(sX[sg], dextents<int32_t, 2>(32, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW(sW[sg], dextents<int32_t, 2>(32, 32));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tR(sRed[sg], dextents<int32_t, 2>(32, 16));

    using XType = __tensor_ops_detail::__remove_addrspace_t<decltype(tX)>;
    using WType = __tensor_ops_detail::__remove_addrspace_t<decltype(tW)>;
    for (int r0 = 0; r0 < m_tot; r0 += 16) {
        const int rm = min(16, m_tot - r0);
        auto acc = op.template get_destination_cooperative_tensor<XType, WType, float>();
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }

        for (int kb = int(sg); kb < n_kb; kb += 4) {
            // Unpack 32 rows x 32 cols of W into sW[sg]: lane `l` unpacks output row `o0 + l`!
            const int o = o0 + int(lane);
            if (o < no) {
                device const uchar* bl = w_base + ulong(o) * row_bytes + ulong(kb) * 17ul;
                const float d = nemo_e8m0_to_f32(bl[0]);
                threadgroup half* dst_w = sW[sg] + int(lane) * 32;
                for (int j = 0; j < 16; ++j) {
                    const uchar q = bl[1 + j];
                    dst_w[j]      = half(d * nemo_mxfp4_decode(q & 0x0Fu));
                    dst_w[16 + j] = half(d * nemo_mxfp4_decode(q >> 4u));
                }
            } else {
                threadgroup half* dst_w = sW[sg] + int(lane) * 32;
                for (int j = 0; j < 32; ++j) dst_w[j] = 0.0h;
            }
            // Load rm x 32 slice of X into sX[sg]
            for (int r = 0; r < rm; ++r) {
                const int tok = a.grp->tok_of[r_start + r0 + r];
                sX[sg][r * 32 + int(lane)] = half(clamp(a.x_in[ulong(tok) * ulong(ni) + ulong(kb * 32 + int(lane))],
                                                        -65504.0f, 65504.0f));
            }
            for (int r = rm; r < 16; ++r) sX[sg][r * 32 + int(lane)] = 0.0h;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            op.run(tX, tW, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        acc.store(tR);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Reduce 4 SGs + sqrelu + nz_mask: 4 SGs share rm rows (stride 4)
        for (int r = int(sg); r < rm; r += 4) {
            const int idx = r * 32 + int(lane);
            const float sum = (sRed[0][idx] + sRed[1][idx]) + (sRed[2][idx] + sRed[3][idx]);
            const int o = o0 + int(lane);
            const float act = (o < no) ? nemo_sqrelu(sum, a.clamp_limit) : 0.0f;
            const int slot = r_start + r0 + r;
            if (o < no) a.y_out[ulong(slot) * ulong(no) + ulong(o)] = act;
            const uint mask = nemo_ballot(act != 0.0f);
            if (lane == 0u) a.nz_mask[ulong(slot) * ulong(no >> 5) + ulong(o_blk)] = mask;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
// Apple10 Metal 4 NAX Sparse-Skipping Tile32 MXFP4 Down Projection (prefill / wide batches!).
// Grid: {no / 32, n_groups_cap, 1}, Threads: 128 (4 SGs splitting n_kb = ni / 32).
kernel void nemo_moe_down_mxfp4_mpp(constant NemoMoeArgs& a [[buffer(0)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const int g = int(tg.y);
    if (g >= a.grp->n_groups) return;
    const int ot = int(tg.x);
    const int o0 = ot * 32;
    const int no = a.no;
    if (o0 >= no) return;

    const int e = a.grp->expert_id[g];
    const int r_start = a.grp->start[g];
    const int m_tot = a.grp->start[g + 1] - r_start;
    if (m_tot <= 0) return;

    const int ni = a.ni;
    const int n_kb = ni >> 5;
    device const uchar* w_base = static_cast<device const uchar* device const*>(a.table)[e] + a.w_off;
    device const uchar* ot_base = w_base + ulong(ot) * ulong(n_kb) * 544ul;

    threadgroup half sW[4][32 * 32];
    threadgroup half sX[4][16 * 32];
    threadgroup float sRed[4][16 * 32];

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tX(sX[sg], dextents<int32_t, 2>(32, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW(sW[sg], dextents<int32_t, 2>(32, 32));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tR(sRed[sg], dextents<int32_t, 2>(32, 16));

    using XType = __tensor_ops_detail::__remove_addrspace_t<decltype(tX)>;
    using WType = __tensor_ops_detail::__remove_addrspace_t<decltype(tW)>;
    const uint lane15 = lane & 15u;
    const uint half_sg = lane >> 4u;

    for (int r0 = 0; r0 < m_tot; r0 += 16) {
        const int rm = min(16, m_tot - r0);
        auto acc = op.template get_destination_cooperative_tensor<XType, WType, float>();
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }

        for (int kb = int(sg); kb < n_kb; kb += 4) {
            uint u_mask = 0u;
            for (int r = 0; r < rm; ++r) {
                u_mask |= a.nz_mask[ulong(r_start + r0 + r) * ulong(n_kb) + ulong(kb)];
            }
            if (u_mask == 0u) continue;

            device const uchar* tile = ot_base + ulong(kb) * 544ul;
            const float d_lo = nemo_e8m0_to_f32(tile[lane15]);
            const float d_hi = nemo_e8m0_to_f32(tile[16u + lane15]);
            threadgroup half* w_lo = sW[sg] + int(lane15) * 32;
            threadgroup half* w_hi = sW[sg] + int(16u + lane15) * 32;
            const int kk0 = int(half_sg) * 16;
            for (int j = 0; j < 16; ++j) {
                const int kk = kk0 + j;
                if (((u_mask >> uint(kk)) & 1u) != 0u) {
                    const uchar b = tile[32u + uint(kk) * 16u + lane15];
                    w_lo[kk] = half(d_lo * nemo_mxfp4_decode(uint(b) & 0x0Fu));
                    w_hi[kk] = half(d_hi * nemo_mxfp4_decode(uint(b) >> 4u));
                } else {
                    w_lo[kk] = 0.0h;
                    w_hi[kk] = 0.0h;
                }
            }
            const int k_base = kb * 32 + int(lane);
            for (int r = 0; r < rm; ++r) {
                sX[sg][r * 32 + int(lane)] = half(clamp(
                    a.x_in[ulong(r_start + r0 + r) * ulong(ni) + ulong(k_base)], -65504.0f, 65504.0f));
            }
            for (int r = rm; r < 16; ++r) sX[sg][r * 32 + int(lane)] = 0.0h;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            op.run(tX, tW, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        acc.store(tR);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = int(sg); r < rm; r += 4) {
            const int idx = r * 32 + int(lane);
            const float sum = (sRed[0][idx] + sRed[1][idx]) + (sRed[2][idx] + sRed[3][idx]);
            const int o = o0 + int(lane);
            if (o < no) {
                const int orig = a.grp->member[r_start + r0 + r];
                a.y_out[ulong(orig) * ulong(no) + ulong(o)] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Apple10 Metal 4 NAX 64-Token x 64-Row Tile16 MXFP4 Up + sqrelu + nz_mask!
// 4 SGs arranged 2x2 over (M=64, N=64): each SG runs matmul2d<32,32,32>, ZERO cross-SG reduction,
// 16 KiB aliased TGSM, unpacks each MXFP4 Tile16 ONCE for 64 tokens via 128-bit uint4!
// Grid: {no / 64, n_groups_cap, 1}, Threads: 128 (4 SGs).
kernel void nemo_moe_up_sqrelu_mxfp4_mpp_t16(constant NemoMoeArgs& a [[buffer(0)]],
                                             uint2 tg [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint sg [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    const int g = int(tg.y);
    if (g >= a.grp->n_groups) return;
    const int o_blk64 = int(tg.x);
    const int o0 = o_blk64 * 64;
    const int no = a.no;
    if (o0 >= no) return;

    const int e = a.grp->expert_id[g];
    const int r_start = a.grp->start[g];
    const int m_tot = a.grp->start[g + 1] - r_start;
    if (m_tot <= 0) return;

    const int ni = a.ni;
    const int n_kb = ni >> 5;
    device const uchar* w_base = static_cast<device const uchar* device const*>(a.table)[e] + a.w_off;

    threadgroup union {
        struct {
            half x[2][32 * 32];  // 4 KiB
            half w[2][32 * 32];  // 4 KiB
        } mm;                    // 8 KiB
        float out[4][32 * 32];   // 16 KiB
    } smem;

    const uint sm = sg >> 1u;  // 0..1 (32 tokens each)
    const uint sn = sg & 1u;   // 0..1 (32 output rows = 1 exact nz_mask word each!)

    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tX(smem.mm.x[sm], dextents<int32_t, 2>(32, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW(smem.mm.w[sn], dextents<int32_t, 2>(32, 32));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tR(smem.out[sg], dextents<int32_t, 2>(32, 32));

    using XType = __tensor_ops_detail::__remove_addrspace_t<decltype(tX)>;
    using WType = __tensor_ops_detail::__remove_addrspace_t<decltype(tW)>;

    for (int r0 = 0; r0 < m_tot; r0 += 64) {
        const int rm = min(64, m_tot - r0);
        const bool sg_active = (sm == 0u || rm > 32);
        auto acc = op.template get_destination_cooperative_tensor<XType, WType, float>();
        if (sg_active) {
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) acc[i] = 0.0f;
            }
        }

        for (int kb = 0; kb < n_kb; ++kb) {
            // Threads 0..63 unpack 64 output rows from Tile16 (1 uint4 load/thread) IN PARALLEL with
            // Threads 64..127 loading 64 tokens of X (8 float4 loads/thread)!
            if (tid < 64u) {
                const int r = int(tid);
                const int o = o0 + r;
                threadgroup half* dw = smem.mm.w[r >> 5] + (r & 31) * 32;
                if (o < no) {
                    const int ot16 = o >> 4;
                    const uint r16 = uint(o & 15);
                    device const uchar* tile = w_base + (ulong(ot16) * ulong(n_kb) + ulong(kb)) * 272ul;
                    const float d = nemo_e8m0_to_f32(tile[r16]);
                    const uint4 qv = *reinterpret_cast<device const uint4*>(tile + 16u + ulong(r16) * 16ul);
                    const uchar4 b0 = as_type<uchar4>(qv.x);
                    const uchar4 b1 = as_type<uchar4>(qv.y);
                    const uchar4 b2 = as_type<uchar4>(qv.z);
                    const uchar4 b3 = as_type<uchar4>(qv.w);
                    dw[ 0] = half(d * nemo_mxfp4_decode(b0.x & 15u)); dw[16] = half(d * nemo_mxfp4_decode(b0.x >> 4u));
                    dw[ 1] = half(d * nemo_mxfp4_decode(b0.y & 15u)); dw[17] = half(d * nemo_mxfp4_decode(b0.y >> 4u));
                    dw[ 2] = half(d * nemo_mxfp4_decode(b0.z & 15u)); dw[18] = half(d * nemo_mxfp4_decode(b0.z >> 4u));
                    dw[ 3] = half(d * nemo_mxfp4_decode(b0.w & 15u)); dw[19] = half(d * nemo_mxfp4_decode(b0.w >> 4u));
                    dw[ 4] = half(d * nemo_mxfp4_decode(b1.x & 15u)); dw[20] = half(d * nemo_mxfp4_decode(b1.x >> 4u));
                    dw[ 5] = half(d * nemo_mxfp4_decode(b1.y & 15u)); dw[21] = half(d * nemo_mxfp4_decode(b1.y >> 4u));
                    dw[ 6] = half(d * nemo_mxfp4_decode(b1.z & 15u)); dw[22] = half(d * nemo_mxfp4_decode(b1.z >> 4u));
                    dw[ 7] = half(d * nemo_mxfp4_decode(b1.w & 15u)); dw[23] = half(d * nemo_mxfp4_decode(b1.w >> 4u));
                    dw[ 8] = half(d * nemo_mxfp4_decode(b2.x & 15u)); dw[24] = half(d * nemo_mxfp4_decode(b2.x >> 4u));
                    dw[ 9] = half(d * nemo_mxfp4_decode(b2.y & 15u)); dw[25] = half(d * nemo_mxfp4_decode(b2.y >> 4u));
                    dw[10] = half(d * nemo_mxfp4_decode(b2.z & 15u)); dw[26] = half(d * nemo_mxfp4_decode(b2.z >> 4u));
                    dw[11] = half(d * nemo_mxfp4_decode(b2.w & 15u)); dw[27] = half(d * nemo_mxfp4_decode(b2.w >> 4u));
                    dw[12] = half(d * nemo_mxfp4_decode(b3.x & 15u)); dw[28] = half(d * nemo_mxfp4_decode(b3.x >> 4u));
                    dw[13] = half(d * nemo_mxfp4_decode(b3.y & 15u)); dw[29] = half(d * nemo_mxfp4_decode(b3.y >> 4u));
                    dw[14] = half(d * nemo_mxfp4_decode(b3.z & 15u)); dw[30] = half(d * nemo_mxfp4_decode(b3.z >> 4u));
                    dw[15] = half(d * nemo_mxfp4_decode(b3.w & 15u)); dw[31] = half(d * nemo_mxfp4_decode(b3.w >> 4u));
                } else {
                    threadgroup half4* dw4 = reinterpret_cast<threadgroup half4*>(dw);
#pragma clang loop unroll(full)
                    for (int j = 0; j < 8; ++j) dw4[j] = half4(0.0h);
                }
            } else {
                const int tr = int(tid - 64u);
                threadgroup half4* dx4 = reinterpret_cast<threadgroup half4*>(smem.mm.x[tr >> 5] + (tr & 31) * 32);
                if (tr < rm) {
                    const int tok = a.grp->tok_of[r_start + r0 + tr];
                    device const float4* xp4 = reinterpret_cast<device const float4*>(
                        a.x_in + ulong(tok) * ulong(ni) + ulong(kb) * 32ul);
#pragma clang loop unroll(full)
                    for (int j = 0; j < 8; ++j) dx4[j] = half4(clamp(xp4[j], float4(-65504.0f), float4(65504.0f)));
                } else {
#pragma clang loop unroll(full)
                    for (int j = 0; j < 8; ++j) dx4[j] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) op.run(tX, tW, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_active) {
            acc.store(tR);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const int o = o0 + int(sn) * 32 + int(lane);
            const int o_word = o_blk64 * 2 + int(sn);
            const int r_end = min(32, rm - int(sm) * 32);
            for (int r = 0; r < r_end; ++r) {
                const float act = (o < no) ? nemo_sqrelu(smem.out[sg][r * 32 + int(lane)], a.clamp_limit) : 0.0f;
                const int slot = r_start + r0 + int(sm) * 32 + r;
                if (o < no) a.y_out[ulong(slot) * ulong(no) + ulong(o)] = act;
                const uint mask = nemo_ballot(act != 0.0f);
                if (lane == 0u) a.nz_mask[ulong(slot) * ulong(no >> 5) + ulong(o_word)] = mask;
            }
        }
        if (r0 + 64 < m_tot) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Apple10 Metal 4 NAX 64-Token x 64-Row Single-Acc Tile256 MXFP4 Down Projection!
// Exact 2x2 SG mirror of nemo_moe_up_sqrelu_mxfp4_mpp_t16 (ONLY 1 cooperative acc/SG -> ZERO register spill!):
// Threads 0..63 unpack 64 rows x 32 cols from Tile256 (stride-1 store, 0 bank conflicts) IN PARALLEL with
// Threads 64..127 loading 64 tokens of X (8 float4 loads/thread) -> 16 KiB aliased TGSM, 0 cross-SG reduction!
// Grid: {no / 64, n_groups_cap, 1}, Threads: 128 (4 SGs).
kernel void nemo_moe_down_mxfp4_mpp_t256(constant NemoMoeArgs& a [[buffer(0)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    const int g = int(tg.y);
    if (g >= a.grp->n_groups) return;
    const int o_blk64 = int(tg.x);
    const int o0 = o_blk64 * 64;
    const int no = a.no;
    if (o0 >= no) return;

    const int e = a.grp->expert_id[g];
    const int r_start = a.grp->start[g];
    const int m_tot = a.grp->start[g + 1] - r_start;
    if (m_tot <= 0) return;

    const int ni = a.ni;
    const int n_kb = ni >> 5;
    const int ot256 = o_blk64 >> 2;
    const uint sub_base = uint(o_blk64 & 3) * 2u; // 0, 2, 4, 6
    device const uchar* w_base = static_cast<device const uchar* device const*>(a.table)[e] + a.w_off;
    device const uchar* ot_base = w_base + ulong(ot256) * ulong(n_kb) * 4352ul;

    threadgroup union {
        struct {
            half x[2][32 * 32];  // 4 KiB
            half w[2][32 * 32];  // 4 KiB ([K=32, N=32] stride-1 -> ZERO bank conflicts!)
        } mm;                    // 8 KiB
        float out[4][32 * 32];   // 16 KiB
    } smem;

    const uint sm = sg >> 1u;  // 0..1 (32 tokens each)
    const uint sn = sg & 1u;   // 0..1 (32 output rows each)

    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tX(smem.mm.x[sm], dextents<int32_t, 2>(32, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW(smem.mm.w[sn], dextents<int32_t, 2>(32, 32));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tR(smem.out[sg], dextents<int32_t, 2>(32, 32));

    using XType = __tensor_ops_detail::__remove_addrspace_t<decltype(tX)>;
    using WType = __tensor_ops_detail::__remove_addrspace_t<decltype(tW)>;

    for (int r0 = 0; r0 < m_tot; r0 += 64) {
        const int rm = min(64, m_tot - r0);
        const bool sg_active = (sm == 0u || rm > 32);
        auto acc = op.template get_destination_cooperative_tensor<XType, WType, float>();
        if (sg_active) {
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) acc[i] = 0.0f;
            }
        }

        for (int kb = 0; kb < n_kb; ++kb) {
            // Fast 1-op warp-wide skip when all <=64 tokens have 0 active channels in this kb
            const uint m0 = (int(lane) < rm) ? a.nz_mask[ulong(r_start + r0 + int(lane)) * ulong(n_kb) + ulong(kb)] : 0u;
            const uint m1 = (32 + int(lane) < rm) ? a.nz_mask[ulong(r_start + r0 + 32 + int(lane)) * ulong(n_kb) + ulong(kb)] : 0u;
            if (simd_max(m0 | m1) == 0u) continue;

            if (tid < 64u) {
                // SG 0 unpacks sub_base + 0 (32 rows), SG 1 unpacks sub_base + 1 (32 rows)
                // Each lane = 1 column kk: 1 single 128-bit uint4 nibble load + 8 contiguous half4 TGSM stores (32x fewer loads!)
                device const uchar* tile = ot_base + ulong(kb) * 4352ul;
                const uint sb = sg; // 0 or 1
                const uint sub = sub_base + sb;
                const uint kk = lane; // 0..31
                const uint4 ev0 = *reinterpret_cast<device const uint4*>(tile + ulong(sub) * 32ul);
                const uint4 ev1 = *reinterpret_cast<device const uint4*>(tile + ulong(sub) * 32ul + 16ul);
                const uint4 qv  = *reinterpret_cast<device const uint4*>(tile + 256ul + ulong(kk) * 128ul + ulong(sub) * 16ul);
                threadgroup half4* dw4 = reinterpret_cast<threadgroup half4*>(smem.mm.w[sb] + int(kk) * 32);
                const uchar4 b0 = as_type<uchar4>(qv.x), b1 = as_type<uchar4>(qv.y);
                const uchar4 b2 = as_type<uchar4>(qv.z), b3 = as_type<uchar4>(qv.w);
                const uchar4 e0 = as_type<uchar4>(ev0.x), e1 = as_type<uchar4>(ev0.y);
                const uchar4 e2 = as_type<uchar4>(ev0.z), e3 = as_type<uchar4>(ev0.w);
                const uchar4 e4 = as_type<uchar4>(ev1.x), e5 = as_type<uchar4>(ev1.y);
                const uchar4 e6 = as_type<uchar4>(ev1.z), e7 = as_type<uchar4>(ev1.w);
                dw4[0] = half4(nemo_e8m0_to_f32(e0.x) * nemo_mxfp4_decode(b0.x & 15u),
                               nemo_e8m0_to_f32(e0.y) * nemo_mxfp4_decode(b0.y & 15u),
                               nemo_e8m0_to_f32(e0.z) * nemo_mxfp4_decode(b0.z & 15u),
                               nemo_e8m0_to_f32(e0.w) * nemo_mxfp4_decode(b0.w & 15u));
                dw4[1] = half4(nemo_e8m0_to_f32(e1.x) * nemo_mxfp4_decode(b1.x & 15u),
                               nemo_e8m0_to_f32(e1.y) * nemo_mxfp4_decode(b1.y & 15u),
                               nemo_e8m0_to_f32(e1.z) * nemo_mxfp4_decode(b1.z & 15u),
                               nemo_e8m0_to_f32(e1.w) * nemo_mxfp4_decode(b1.w & 15u));
                dw4[2] = half4(nemo_e8m0_to_f32(e2.x) * nemo_mxfp4_decode(b2.x & 15u),
                               nemo_e8m0_to_f32(e2.y) * nemo_mxfp4_decode(b2.y & 15u),
                               nemo_e8m0_to_f32(e2.z) * nemo_mxfp4_decode(b2.z & 15u),
                               nemo_e8m0_to_f32(e2.w) * nemo_mxfp4_decode(b2.w & 15u));
                dw4[3] = half4(nemo_e8m0_to_f32(e3.x) * nemo_mxfp4_decode(b3.x & 15u),
                               nemo_e8m0_to_f32(e3.y) * nemo_mxfp4_decode(b3.y & 15u),
                               nemo_e8m0_to_f32(e3.z) * nemo_mxfp4_decode(b3.z & 15u),
                               nemo_e8m0_to_f32(e3.w) * nemo_mxfp4_decode(b3.w & 15u));
                dw4[4] = half4(nemo_e8m0_to_f32(e4.x) * nemo_mxfp4_decode(b0.x >> 4u),
                               nemo_e8m0_to_f32(e4.y) * nemo_mxfp4_decode(b0.y >> 4u),
                               nemo_e8m0_to_f32(e4.z) * nemo_mxfp4_decode(b0.z >> 4u),
                               nemo_e8m0_to_f32(e4.w) * nemo_mxfp4_decode(b0.w >> 4u));
                dw4[5] = half4(nemo_e8m0_to_f32(e5.x) * nemo_mxfp4_decode(b1.x >> 4u),
                               nemo_e8m0_to_f32(e5.y) * nemo_mxfp4_decode(b1.y >> 4u),
                               nemo_e8m0_to_f32(e5.z) * nemo_mxfp4_decode(b1.z >> 4u),
                               nemo_e8m0_to_f32(e5.w) * nemo_mxfp4_decode(b1.w >> 4u));
                dw4[6] = half4(nemo_e8m0_to_f32(e6.x) * nemo_mxfp4_decode(b2.x >> 4u),
                               nemo_e8m0_to_f32(e6.y) * nemo_mxfp4_decode(b2.y >> 4u),
                               nemo_e8m0_to_f32(e6.z) * nemo_mxfp4_decode(b2.z >> 4u),
                               nemo_e8m0_to_f32(e6.w) * nemo_mxfp4_decode(b2.w >> 4u));
                dw4[7] = half4(nemo_e8m0_to_f32(e7.x) * nemo_mxfp4_decode(b3.x >> 4u),
                               nemo_e8m0_to_f32(e7.y) * nemo_mxfp4_decode(b3.y >> 4u),
                               nemo_e8m0_to_f32(e7.z) * nemo_mxfp4_decode(b3.z >> 4u),
                               nemo_e8m0_to_f32(e7.w) * nemo_mxfp4_decode(b3.w >> 4u));
            } else {
                const int tr = int(tid - 64u);
                threadgroup half4* dx4 = reinterpret_cast<threadgroup half4*>(smem.mm.x[tr >> 5] + (tr & 31) * 32);
                if (tr < rm) {
                    device const float4* xp4 = reinterpret_cast<device const float4*>(
                        a.x_in + ulong(r_start + r0 + tr) * ulong(ni) + ulong(kb) * 32ul);
#pragma clang loop unroll(full)
                    for (int j = 0; j < 8; ++j) dx4[j] = half4(clamp(xp4[j], float4(-65504.0f), float4(65504.0f)));
                } else {
#pragma clang loop unroll(full)
                    for (int j = 0; j < 8; ++j) dx4[j] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) op.run(tX, tW, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_active) {
            acc.store(tR);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const int o = o0 + int(sn) * 32 + int(lane);
            const int r_end = min(32, rm - int(sm) * 32);
            if (o < no) {
                for (int r = 0; r < r_end; ++r) {
                    const int orig = a.grp->member[r_start + r0 + int(sm) * 32 + r];
                    a.y_out[ulong(orig) * ulong(no) + ulong(o)] = smem.out[sg][r * 32 + int(lane)];
                }
            }
        }
        if (r0 + 64 < m_tot) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

// ---- Full-Occupancy 16-Worker Zero-Skipping 32-Row Kernel on 128-Byte Apple-L2 Cacheline-Exact Tile256! ----
// Grid: {no / 32, n_groups_cap, 1} (= 320 TGs = 5 exact full waves on 64 GPU cores!), Threads: 256 (16 parallel kb workers!).
// 8 adjacent TGs (sub = 0..7) share ONE 128-byte Apple L2 cacheline per non-zero kk while 100% skipping zero columns,
// 2x unrolled ctz prefetch on BOTH m_tot==1 & m_tot>=2, 0-ULP bit-exact FMA order between m_tot==1 and m_tot>=2!
kernel void nemo_moe_down_mxfp4_sparse_t256(constant NemoMoeArgs& a [[buffer(0)]],
                                            uint2 tg [[threadgroup_position_in_grid]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    const int g = int(tg.y);
    if (g >= a.grp->n_groups) return;
    const int ot32 = int(tg.x);
    const int o0 = ot32 * 32;
    const int no = a.no;
    if (o0 >= no) return;

    const int e = a.grp->expert_id[g];
    const int r_start = a.grp->start[g];
    const int m_tot = a.grp->start[g + 1] - r_start;
    if (m_tot <= 0) return;

    const int ni = a.ni;
    const int n_kb = ni >> 5;
    const int ot256 = ot32 >> 3;
    const uint sub = uint(ot32 & 7);
    device const uchar* w_base = static_cast<device const uchar* device const*>(a.table)[e] + a.w_off;
    device const uchar* ot_base = w_base + ulong(ot256) * ulong(n_kb) * 4352ul;

    const uint lane15 = lane & 15u;
    const uint half_sg = lane >> 4u;
    const int worker = int(sg) * 2 + int(half_sg); // 0..15
    const ulong col_off = 256ul + ulong(sub) * 16ul + ulong(lane15);

    threadgroup float sRed[4][8][32]; // 4 KiB

    if (m_tot == 1) {
        device const float* x_row = a.x_in + ulong(r_start) * ulong(ni);
        device const uint* m_row = a.nz_mask + ulong(r_start) * ulong(n_kb);
        float acc_lo = 0.0f, acc_hi = 0.0f;
        for (int kb = worker; kb < n_kb; kb += 16) {
            uint mask = m_row[kb];
            if (mask == 0u) continue;
            device const uchar* tile = ot_base + ulong(kb) * 4352ul;
            const float d_lo = nemo_e8m0_to_f32(tile[sub * 32u + lane15]);
            const float d_hi = nemo_e8m0_to_f32(tile[sub * 32u + 16u + lane15]);
            float b_lo = 0.0f, b_hi = 0.0f;
            const int k_base = kb * 32;
            while (mask != 0u) {
                const uint kk0 = ctz(mask);
                mask &= (mask - 1u);
                if (mask != 0u) {
                    const uint kk1 = ctz(mask);
                    mask &= (mask - 1u);
                    const float xv0 = x_row[k_base + int(kk0)];
                    const float xv1 = x_row[k_base + int(kk1)];
                    const uchar q0 = tile[col_off + ulong(kk0) * 128ul];
                    const uchar q1 = tile[col_off + ulong(kk1) * 128ul];
                    b_lo = fma(nemo_mxfp4_decode(q0 & 0x0Fu), xv0, b_lo);
                    b_hi = fma(nemo_mxfp4_decode(q0 >> 4u),   xv0, b_hi);
                    b_lo = fma(nemo_mxfp4_decode(q1 & 0x0Fu), xv1, b_lo);
                    b_hi = fma(nemo_mxfp4_decode(q1 >> 4u),   xv1, b_hi);
                } else {
                    const float xv0 = x_row[k_base + int(kk0)];
                    const uchar q0 = tile[col_off + ulong(kk0) * 128ul];
                    b_lo = fma(nemo_mxfp4_decode(q0 & 0x0Fu), xv0, b_lo);
                    b_hi = fma(nemo_mxfp4_decode(q0 >> 4u),   xv0, b_hi);
                }
            }
            acc_lo = fma(d_lo, b_lo, acc_lo);
            acc_hi = fma(d_hi, b_hi, acc_hi);
        }
        acc_lo += simd_shuffle_xor(acc_lo, 16);
        acc_hi += simd_shuffle_xor(acc_hi, 16);
        if (half_sg == 0u) {
            sRed[0][sg][lane15]       = acc_lo;
            sRed[0][sg][16u + lane15] = acc_hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const int o = o0 + int(lane);
            if (o < no) {
                const float sum = ((sRed[0][0][lane] + sRed[0][1][lane]) + (sRed[0][2][lane] + sRed[0][3][lane]))
                                + ((sRed[0][4][lane] + sRed[0][5][lane]) + (sRed[0][6][lane] + sRed[0][7][lane]));
                a.y_out[ulong(a.grp->member[r_start]) * ulong(no) + ulong(o)] = sum;
            }
        }
        return;
    }

    // Grouped path (m_tot >= 2): 4 tokens/pass in registers + 2x unrolled ctz (0-ULP identical FMA order to m_tot == 1!)
    for (int r0 = 0; r0 < m_tot; r0 += 4) {
        const int rm = min(4, m_tot - r0);
        device const float* x0 = a.x_in + ulong(r_start + r0 + 0) * ulong(ni);
        device const float* x1 = (rm > 1) ? (a.x_in + ulong(r_start + r0 + 1) * ulong(ni)) : x0;
        device const float* x2 = (rm > 2) ? (a.x_in + ulong(r_start + r0 + 2) * ulong(ni)) : x0;
        device const float* x3 = (rm > 3) ? (a.x_in + ulong(r_start + r0 + 3) * ulong(ni)) : x0;
        device const uint* m0 = a.nz_mask + ulong(r_start + r0 + 0) * ulong(n_kb);
        device const uint* m1 = (rm > 1) ? (a.nz_mask + ulong(r_start + r0 + 1) * ulong(n_kb)) : m0;
        device const uint* m2 = (rm > 2) ? (a.nz_mask + ulong(r_start + r0 + 2) * ulong(n_kb)) : m0;
        device const uint* m3 = (rm > 3) ? (a.nz_mask + ulong(r_start + r0 + 3) * ulong(n_kb)) : m0;

        float a0_lo = 0.0f, a0_hi = 0.0f;
        float a1_lo = 0.0f, a1_hi = 0.0f;
        float a2_lo = 0.0f, a2_hi = 0.0f;
        float a3_lo = 0.0f, a3_hi = 0.0f;

        for (int kb = worker; kb < n_kb; kb += 16) {
            uint u_mask = m0[kb];
            if (rm > 1) u_mask |= m1[kb];
            if (rm > 2) u_mask |= m2[kb];
            if (rm > 3) u_mask |= m3[kb];
            if (u_mask == 0u) continue;
            device const uchar* tile = ot_base + ulong(kb) * 4352ul;
            const float d_lo = nemo_e8m0_to_f32(tile[sub * 32u + lane15]);
            const float d_hi = nemo_e8m0_to_f32(tile[sub * 32u + 16u + lane15]);
            float b0_lo = 0.0f, b0_hi = 0.0f;
            float b1_lo = 0.0f, b1_hi = 0.0f;
            float b2_lo = 0.0f, b2_hi = 0.0f;
            float b3_lo = 0.0f, b3_hi = 0.0f;
            const int k_base = kb * 32;
            while (u_mask != 0u) {
                const uint kk0 = ctz(u_mask);
                u_mask &= (u_mask - 1u);
                if (u_mask != 0u) {
                    const uint kk1 = ctz(u_mask);
                    u_mask &= (u_mask - 1u);
                    const uchar q0 = tile[col_off + ulong(kk0) * 128ul];
                    const uchar q1 = tile[col_off + ulong(kk1) * 128ul];
                    const float w0_lo = nemo_mxfp4_decode(q0 & 0x0Fu), w0_hi = nemo_mxfp4_decode(q0 >> 4u);
                    const float w1_lo = nemo_mxfp4_decode(q1 & 0x0Fu), w1_hi = nemo_mxfp4_decode(q1 >> 4u);
                    const int ki0 = k_base + int(kk0), ki1 = k_base + int(kk1);
                    const float v0a = x0[ki0], v0b = x0[ki1];
                    b0_lo = fma(w0_lo, v0a, b0_lo); b0_hi = fma(w0_hi, v0a, b0_hi);
                    b0_lo = fma(w1_lo, v0b, b0_lo); b0_hi = fma(w1_hi, v0b, b0_hi);
                    if (rm > 1) {
                        const float v1a = x1[ki0], v1b = x1[ki1];
                        b1_lo = fma(w0_lo, v1a, b1_lo); b1_hi = fma(w0_hi, v1a, b1_hi);
                        b1_lo = fma(w1_lo, v1b, b1_lo); b1_hi = fma(w1_hi, v1b, b1_hi);
                    }
                    if (rm > 2) {
                        const float v2a = x2[ki0], v2b = x2[ki1];
                        b2_lo = fma(w0_lo, v2a, b2_lo); b2_hi = fma(w0_hi, v2a, b2_hi);
                        b2_lo = fma(w1_lo, v2b, b2_lo); b2_hi = fma(w1_hi, v2b, b2_hi);
                    }
                    if (rm > 3) {
                        const float v3a = x3[ki0], v3b = x3[ki1];
                        b3_lo = fma(w0_lo, v3a, b3_lo); b3_hi = fma(w0_hi, v3a, b3_hi);
                        b3_lo = fma(w1_lo, v3b, b3_lo); b3_hi = fma(w1_hi, v3b, b3_hi);
                    }
                } else {
                    const uchar q0 = tile[col_off + ulong(kk0) * 128ul];
                    const float w0_lo = nemo_mxfp4_decode(q0 & 0x0Fu), w0_hi = nemo_mxfp4_decode(q0 >> 4u);
                    const int ki0 = k_base + int(kk0);
                    const float v0a = x0[ki0];
                    b0_lo = fma(w0_lo, v0a, b0_lo); b0_hi = fma(w0_hi, v0a, b0_hi);
                    if (rm > 1) { const float v1a = x1[ki0]; b1_lo = fma(w0_lo, v1a, b1_lo); b1_hi = fma(w0_hi, v1a, b1_hi); }
                    if (rm > 2) { const float v2a = x2[ki0]; b2_lo = fma(w0_lo, v2a, b2_lo); b2_hi = fma(w0_hi, v2a, b2_hi); }
                    if (rm > 3) { const float v3a = x3[ki0]; b3_lo = fma(w0_lo, v3a, b3_lo); b3_hi = fma(w0_hi, v3a, b3_hi); }
                }
            }
            a0_lo = fma(d_lo, b0_lo, a0_lo); a0_hi = fma(d_hi, b0_hi, a0_hi);
            if (rm > 1) { a1_lo = fma(d_lo, b1_lo, a1_lo); a1_hi = fma(d_hi, b1_hi, a1_hi); }
            if (rm > 2) { a2_lo = fma(d_lo, b2_lo, a2_lo); a2_hi = fma(d_hi, b2_hi, a2_hi); }
            if (rm > 3) { a3_lo = fma(d_lo, b3_lo, a3_lo); a3_hi = fma(d_hi, b3_hi, a3_hi); }
        }

        a0_lo += simd_shuffle_xor(a0_lo, 16); a0_hi += simd_shuffle_xor(a0_hi, 16);
        if (half_sg == 0u) { sRed[0][sg][lane15] = a0_lo; sRed[0][sg][16u + lane15] = a0_hi; }
        if (rm > 1) {
            a1_lo += simd_shuffle_xor(a1_lo, 16); a1_hi += simd_shuffle_xor(a1_hi, 16);
            if (half_sg == 0u) { sRed[1][sg][lane15] = a1_lo; sRed[1][sg][16u + lane15] = a1_hi; }
        }
        if (rm > 2) {
            a2_lo += simd_shuffle_xor(a2_lo, 16); a2_hi += simd_shuffle_xor(a2_hi, 16);
            if (half_sg == 0u) { sRed[2][sg][lane15] = a2_lo; sRed[2][sg][16u + lane15] = a2_hi; }
        }
        if (rm > 3) {
            a3_lo += simd_shuffle_xor(a3_lo, 16); a3_hi += simd_shuffle_xor(a3_hi, 16);
            if (half_sg == 0u) { sRed[3][sg][lane15] = a3_lo; sRed[3][sg][16u + lane15] = a3_hi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (int(sg) < rm) {
            const int r = int(sg);
            const int o = o0 + int(lane);
            if (o < no) {
                const float sum = ((sRed[r][0][lane] + sRed[r][1][lane]) + (sRed[r][2][lane] + sRed[r][3][lane]))
                                + ((sRed[r][4][lane] + sRed[r][5][lane]) + (sRed[r][6][lane] + sRed[r][7][lane]));
                a.y_out[ulong(a.grp->member[r_start + r0 + r]) * ulong(no) + ulong(o)] = sum;
            }
        }
        if (r0 + 4 < m_tot) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- Exact Zero-Skipping Transposed-Nibble 32x32 Tile MXFP4 Down Projection! ----
// 256 threads (8 SGs x 2 half-SGs = 16 parallel kb workers/TG!):
// Each lane loads 1 byte `tile[32 + kk*16 + lane15]` and updates BOTH row `lane15` (lo nibble)
// AND row `16 + lane15` (hi nibble) using pure-ALU MXFP4 decode -> 2x fewer loads, 4x more kb parallelism!
// Grid: {no / 32, n_groups_cap, 1}, Threads: 256.
kernel void nemo_moe_down_mxfp4_sparse(constant NemoMoeArgs& a [[buffer(0)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const int g = int(tg.y);
    if (g >= a.grp->n_groups) return;
    const int ot = int(tg.x);
    const int o0 = ot * 32;
    const int no = a.no;
    if (o0 >= no) return;

    const int e = a.grp->expert_id[g];
    const int r_start = a.grp->start[g];
    const int m_tot = a.grp->start[g + 1] - r_start;
    if (m_tot <= 0) return;

    const int ni = a.ni;
    const int n_kb = ni >> 5;
    device const uchar* w_base = static_cast<device const uchar* device const*>(a.table)[e] + a.w_off;
    device const uchar* ot_base = w_base + ulong(ot) * ulong(n_kb) * 544ul;

    const uint lane15 = lane & 15u;
    const uint half_sg = lane >> 4u;   // 0 or 1
    const int worker = int(sg) * 2 + int(half_sg); // 0..15

    threadgroup float sRed[4][8][32]; // 4 KiB: 1 single barrier for up to 4 tokens!

    // Fast path: m_tot == 1 (100% of plain decode & ~70% of MTP-3 verify!)
    if (m_tot == 1) {
        device const float* x_row = a.x_in + ulong(r_start) * ulong(ni);
        device const uint* m_row = a.nz_mask + ulong(r_start) * ulong(n_kb);
        float acc_lo = 0.0f, acc_hi = 0.0f;
        for (int kb = worker; kb < n_kb; kb += 16) {
            uint mask = m_row[kb];
            if (mask == 0u) continue;
            device const uchar* tile = ot_base + ulong(kb) * 544ul;
            const float d_lo = nemo_e8m0_to_f32(tile[lane15]);
            const float d_hi = nemo_e8m0_to_f32(tile[16u + lane15]);
            float b_lo = 0.0f, b_hi = 0.0f;
            const int k_base = kb * 32;
            while (mask != 0u) {
                const uint kk = ctz(mask);
                mask &= (mask - 1u);
                const float xv = x_row[k_base + int(kk)];
                const uchar b = tile[32u + kk * 16u + lane15];
                b_lo = fma(nemo_mxfp4_decode(uint(b) & 0x0Fu), xv, b_lo);
                b_hi = fma(nemo_mxfp4_decode(uint(b) >> 4u),   xv, b_hi);
            }
            acc_lo = fma(d_lo, b_lo, acc_lo);
            acc_hi = fma(d_hi, b_hi, acc_hi);
        }
        acc_lo += simd_shuffle_xor(acc_lo, 16);
        acc_hi += simd_shuffle_xor(acc_hi, 16);
        if (half_sg == 0u) {
            sRed[0][sg][lane15]       = acc_lo;
            sRed[0][sg][16u + lane15] = acc_hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const int o = o0 + int(lane);
            if (o < no) {
                const float sum = ((sRed[0][0][lane] + sRed[0][1][lane]) + (sRed[0][2][lane] + sRed[0][3][lane]))
                                + ((sRed[0][4][lane] + sRed[0][5][lane]) + (sRed[0][6][lane] + sRed[0][7][lane]));
                const int orig = a.grp->member[r_start];
                a.y_out[ulong(orig) * ulong(no) + ulong(o)] = sum;
            }
        }
        return;
    }

    // Grouped path (m_tot >= 2): chunk by 4 tokens in registers, 1 single reduction barrier per 4 tokens!
    for (int r0 = 0; r0 < m_tot; r0 += 4) {
        const int rm = min(4, m_tot - r0);
        device const float* x0 = a.x_in + ulong(r_start + r0 + 0) * ulong(ni);
        device const float* x1 = (rm > 1) ? (a.x_in + ulong(r_start + r0 + 1) * ulong(ni)) : x0;
        device const float* x2 = (rm > 2) ? (a.x_in + ulong(r_start + r0 + 2) * ulong(ni)) : x0;
        device const float* x3 = (rm > 3) ? (a.x_in + ulong(r_start + r0 + 3) * ulong(ni)) : x0;
        device const uint* m0 = a.nz_mask + ulong(r_start + r0 + 0) * ulong(n_kb);
        device const uint* m1 = (rm > 1) ? (a.nz_mask + ulong(r_start + r0 + 1) * ulong(n_kb)) : m0;
        device const uint* m2 = (rm > 2) ? (a.nz_mask + ulong(r_start + r0 + 2) * ulong(n_kb)) : m0;
        device const uint* m3 = (rm > 3) ? (a.nz_mask + ulong(r_start + r0 + 3) * ulong(n_kb)) : m0;

        float a0_lo = 0.0f, a0_hi = 0.0f;
        float a1_lo = 0.0f, a1_hi = 0.0f;
        float a2_lo = 0.0f, a2_hi = 0.0f;
        float a3_lo = 0.0f, a3_hi = 0.0f;
        for (int kb = worker; kb < n_kb; kb += 16) {
            uint u_mask = m0[kb];
            if (rm > 1) u_mask |= m1[kb];
            if (rm > 2) u_mask |= m2[kb];
            if (rm > 3) u_mask |= m3[kb];
            if (u_mask == 0u) continue;
            device const uchar* tile = ot_base + ulong(kb) * 544ul;
            const float d_lo = nemo_e8m0_to_f32(tile[lane15]);
            const float d_hi = nemo_e8m0_to_f32(tile[16u + lane15]);
            float b0_lo = 0.0f, b0_hi = 0.0f;
            float b1_lo = 0.0f, b1_hi = 0.0f;
            float b2_lo = 0.0f, b2_hi = 0.0f;
            float b3_lo = 0.0f, b3_hi = 0.0f;
            const int k_base = kb * 32;
            while (u_mask != 0u) {
                const uint kk = ctz(u_mask);
                u_mask &= (u_mask - 1u);
                const uchar b = tile[32u + kk * 16u + lane15];
                const float wlo = nemo_mxfp4_decode(uint(b) & 0x0Fu);
                const float whi = nemo_mxfp4_decode(uint(b) >> 4u);
                const int ki = k_base + int(kk);
                const float v0 = x0[ki];
                b0_lo = fma(wlo, v0, b0_lo); b0_hi = fma(whi, v0, b0_hi);
                if (rm > 1) { const float v1 = x1[ki]; b1_lo = fma(wlo, v1, b1_lo); b1_hi = fma(whi, v1, b1_hi); }
                if (rm > 2) { const float v2 = x2[ki]; b2_lo = fma(wlo, v2, b2_lo); b2_hi = fma(whi, v2, b2_hi); }
                if (rm > 3) { const float v3 = x3[ki]; b3_lo = fma(wlo, v3, b3_lo); b3_hi = fma(whi, v3, b3_hi); }
            }
            a0_lo = fma(d_lo, b0_lo, a0_lo); a0_hi = fma(d_hi, b0_hi, a0_hi);
            if (rm > 1) { a1_lo = fma(d_lo, b1_lo, a1_lo); a1_hi = fma(d_hi, b1_hi, a1_hi); }
            if (rm > 2) { a2_lo = fma(d_lo, b2_lo, a2_lo); a2_hi = fma(d_hi, b2_hi, a2_hi); }
            if (rm > 3) { a3_lo = fma(d_lo, b3_lo, a3_lo); a3_hi = fma(d_hi, b3_hi, a3_hi); }
        }
        a0_lo += simd_shuffle_xor(a0_lo, 16); a0_hi += simd_shuffle_xor(a0_hi, 16);
        if (half_sg == 0u) { sRed[0][sg][lane15] = a0_lo; sRed[0][sg][16u + lane15] = a0_hi; }
        if (rm > 1) {
            a1_lo += simd_shuffle_xor(a1_lo, 16); a1_hi += simd_shuffle_xor(a1_hi, 16);
            if (half_sg == 0u) { sRed[1][sg][lane15] = a1_lo; sRed[1][sg][16u + lane15] = a1_hi; }
        }
        if (rm > 2) {
            a2_lo += simd_shuffle_xor(a2_lo, 16); a2_hi += simd_shuffle_xor(a2_hi, 16);
            if (half_sg == 0u) { sRed[2][sg][lane15] = a2_lo; sRed[2][sg][16u + lane15] = a2_hi; }
        }
        if (rm > 3) {
            a3_lo += simd_shuffle_xor(a3_lo, 16); a3_hi += simd_shuffle_xor(a3_hi, 16);
            if (half_sg == 0u) { sRed[3][sg][lane15] = a3_lo; sRed[3][sg][16u + lane15] = a3_hi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (int(sg) < rm) {
            const int o = o0 + int(lane);
            if (o < no) {
                const float sum = ((sRed[sg][0][lane] + sRed[sg][1][lane]) + (sRed[sg][2][lane] + sRed[sg][3][lane]))
                                + ((sRed[sg][4][lane] + sRed[sg][5][lane]) + (sRed[sg][6][lane] + sRed[sg][7][lane]));
                a.y_out[ulong(a.grp->member[r_start + r0 + int(sg)]) * ulong(no) + ulong(o)] = sum;
            }
        }
        if (r0 + 4 < m_tot) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 7. Deterministic MoE Combine + Routed RMSNorm -> F32 + FP16 + Q8_1
// ============================================================================

struct NemoCombineArgs {
    device const float* exp_out;   // [rows, n_used, latent] (opt if no GPU experts)
    device const float* weights;   // [rows, n_used] (opt)
    device const float* cpu_lat;   // [rows, latent] (opt)
    device const float* norm_w;    // [latent]
    device float* out_f32;         // [rows, latent]
    device half* out_h;            // [rows, latent] (opt)
    device uchar* out_q8;          // Q8_1 [rows, latent/32] (opt)
    int latent;
    int n_used;
    int rows;
    float eps;
};
static_assert(sizeof(NemoCombineArgs) == 72, "NemoCombineArgs size");

// Grid: {rows, 1, 1}, Threads: 256 (8 SGs x 32 lanes). latent multiple of 32.
kernel void nemo_moe_combine_norm(constant NemoCombineArgs& a [[buffer(0)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const int row = int(tg);
    if (row >= a.rows) return;
    const int lat = a.latent;
    const int n_blk = lat >> 5;
    const int n_used = a.n_used;
    device float* dst_f = a.out_f32 + ulong(row) * ulong(lat);
    device half* dst_h = a.out_h ? (a.out_h + ulong(row) * ulong(lat)) : nullptr;

    threadgroup float s_w[32];
    threadgroup float red[8];
    if (a.exp_out && a.weights && int(tid) < n_used && int(tid) < 32) {
        s_w[tid] = a.weights[ulong(row) * ulong(n_used) + ulong(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fast 1-pass float4 register-cached path (0 Q8_1, ZERO readback from dst_f!)
    if (!a.out_q8 && (lat & 3) == 0 && lat <= 4096) {
        const int lat4 = lat >> 2;
        device const float4* cpu4 = a.cpu_lat ? reinterpret_cast<device const float4*>(a.cpu_lat + ulong(row) * ulong(lat)) : nullptr;
        device const float4* exp4 = a.exp_out ? reinterpret_cast<device const float4*>(a.exp_out + ulong(row) * ulong(n_used) * ulong(lat)) : nullptr;
        float4 vf[4];
        float ss = 0.0f;
        int it = 0;
        for (int i = int(tid); i < lat4; i += 256, ++it) {
            float4 v = cpu4 ? cpu4[i] : float4(0.0f);
            if (exp4 && a.weights && n_used > 0) {
                for (int k = 0; k < n_used; ++k) {
                    v = fma(float4(s_w[k]), exp4[ulong(k) * ulong(lat4) + ulong(i)], v);
                }
            }
            vf[it] = v;
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
        const float sc = rsqrt(tot / float(lat) + a.eps);

        device const float4* nw4 = reinterpret_cast<device const float4*>(a.norm_w);
        device float4* dst_f4 = reinterpret_cast<device float4*>(dst_f);
        device half4* dst_h4 = reinterpret_cast<device half4*>(dst_h);
        it = 0;
        for (int i = int(tid); i < lat4; i += 256, ++it) {
            const float4 y = vf[it] * sc * nw4[i];
            dst_f4[i] = y;
            if (dst_h4) dst_h4[i] = half4(clamp(y, float4(-65504.0f), float4(65504.0f)));
        }
        return;
    }

    float ss = 0.0f;
    for (int b = int(sg); b < n_blk; b += 8) {
        const int d = (b << 5) + int(lane);
        float v = a.cpu_lat ? a.cpu_lat[ulong(row) * ulong(lat) + ulong(d)] : 0.0f;
        if (a.exp_out && a.weights && n_used > 0) {
            const ulong base = ulong(row) * ulong(n_used) * ulong(lat) + ulong(d);
            for (int k = 0; k < n_used; ++k) {
                v = fma(s_w[k], a.exp_out[base + ulong(k) * ulong(lat)], v);
            }
        }
        dst_f[d] = v;
        ss = fma(v, v, ss);
    }

    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float sc = rsqrt(tot / float(lat) + a.eps);

    for (int b = int(sg); b < n_blk; b += 8) {
        const int d = (b << 5) + int(lane);
        const float y = dst_f[d] * sc * a.norm_w[d];
        dst_f[d] = y;
        if (dst_h) dst_h[d] = half(clamp(y, -65504.0f, 65504.0f));
        if (a.out_q8) nemo_write_q8_1(a.out_q8, ulong(row) * ulong(n_blk) + ulong(b), lane, y);
    }
}

// ============================================================================
// 8. 2-Bit Shortlist + Exact Top-64 TileQ8_0_K8 / Q8_0 Rescore Draft LM Head
//    (100% T=0 Lossless — leaves target output.weight completely untouched!)
// ============================================================================

struct NemoLikeliest {
    int token;
    float prob;
};
static_assert(sizeof(NemoLikeliest) == 8, "NemoLikeliest size");

struct NemoHeadScreenArgs {
    device const void* head;
    device void* screen;
    device const float* x;
    device float2* cand;
    device float2* part;
    device int* tok_next_out;
    device NemoLikeliest* block_out;
    int n_in;
    int n_out;
    int n_tiles;
    int is_k8;
    float head_scale;
    int rows;
};
static_assert(sizeof(NemoHeadScreenArgs) == 80, "NemoHeadScreenArgs size");

static inline int nemo_px_level(float w, float sh) {
    if (!(sh > 0.0f)) return 0;
    return clamp(int(floor(w / sh + 2.0f)), 0, 3);
}

static inline void nemo_px_pack_group32(thread const float w[32], thread uint& u0, thread uint& u1, thread half& hs) {
    float amax = 0.0f;
    for (int l = 0; l < 32; ++l) amax = max(amax, fabs(w[l]));
    if (!(amax > 1e-7f) || !isfinite(amax)) {
        u0 = 0u;
        u1 = 0u;
        hs = half(0.0f);
        return;
    }
    float best_s = amax / 1.5f;
    float best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float s = (amax / 1.5f) * (1.0f - 0.1f * float(t));
        const float sh = float(half(s));
        if (!(sh > 0.0f)) continue;
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = (float(nemo_px_level(w[l], sh)) - 1.5f) * sh - w[l];
            e = fma(r, r, e);
        }
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }
    hs = half(best_s);
    const float sh = float(hs);
    if (!(sh > 0.0f)) {
        u0 = 0u;
        u1 = 0u;
        hs = half(0.0f);
        return;
    }
    float ww = 0.0f, wr = 0.0f;
    uint w0 = 0u, w1 = 0u;
    for (int k = 0; k < 4; ++k) {
        const uint l0 = uint(nemo_px_level(w[k +  0], sh));
        const uint l1 = uint(nemo_px_level(w[k +  4], sh));
        const uint l2 = uint(nemo_px_level(w[k +  8], sh));
        const uint l3 = uint(nemo_px_level(w[k + 12], sh));
        const uint byte0 = l0 | (l1 << 2u) | (l2 << 4u) | (l3 << 6u);
        w0 |= (byte0 << (8u * uint(k)));

        const uint h0 = uint(nemo_px_level(w[k + 16], sh));
        const uint h1 = uint(nemo_px_level(w[k + 20], sh));
        const uint h2 = uint(nemo_px_level(w[k + 24], sh));
        const uint h3 = uint(nemo_px_level(w[k + 28], sh));
        const uint byte1 = h0 | (h1 << 2u) | (h2 << 4u) | (h3 << 6u);
        w1 |= (byte1 << (8u * uint(k)));
    }
    for (int l = 0; l < 32; ++l) {
        const float r = (float(nemo_px_level(w[l], sh)) - 1.5f) * sh;
        ww = fma(w[l], w[l], ww);
        wr = fma(w[l], r, wr);
    }
    if (wr > 0.0f) {
        const float ratio = ww / wr;
        if (isfinite(ratio) && ratio > 0.0f) {
            hs = half(min(sh * sqrt(ratio), 65504.0f));
        }
    }
    u0 = w0;
    u1 = w1;
}

// Pack output.weight (TileQ8_0_K8 when is_k8==1, or raw GGUF Q8_0 when is_k8==0) into 2-bit shortlist table:
//   codes  : uint4[n_out * nw4] at offset 0                         (16 B per 64 weights)
//   scales : half2[n_out * nw4] at offset n_out * nw4 * 16 B        ( 4 B per 64 weights)
// Grid: {ceil(n_out * (n_in/64) / 256), 1, 1}, Threads: 256.
kernel void nemo_pack_head_2bit_q8(constant NemoHeadScreenArgs& a [[buffer(0)]],
                                   uint gid [[thread_position_in_grid]]) {
    const ulong nw4 = ulong(a.n_in >> 6);
    const ulong total = ulong(a.n_out) * nw4;
    if (ulong(gid) >= total) return;

    const ulong row = ulong(gid) / nw4;
    const ulong w4  = ulong(gid) - row * nw4;
    float wa[32], wb[32];

    if (a.is_k8 != 0) {
        const ulong nsb = ulong(a.n_in >> 8);
        const ulong sb = w4 >> 2u;
        const uint p = uint(w4 & 3ul);
        device const uchar* wbase = static_cast<device const uchar*>(a.head);
        device const uint4* tile = reinterpret_cast<device const uint4*>(
            wbase + (row * nsb + sb) * 272ul);
        device const half* d8 = reinterpret_cast<device const half*>(tile + 16);
        const float d0 = float(d8[2u * p]);
        const float d1 = float(d8[2u * p + 1u]);
#pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) {
            const uint4 v = tile[4u * p + q];
            const char4 c0 = as_type<char4>(v.x);
            const char4 c1 = as_type<char4>(v.y);
            const char4 c2 = as_type<char4>(v.z);
            const char4 c3 = as_type<char4>(v.w);
            const int o = int(q * 4u);
            wa[o + 0] = float(c0.x) * d0; wa[o + 1] = float(c0.y) * d0; wa[o + 2] = float(c0.z) * d0; wa[o + 3] = float(c0.w) * d0;
            wa[o + 16] = float(c1.x) * d0; wa[o + 17] = float(c1.y) * d0; wa[o + 18] = float(c1.z) * d0; wa[o + 19] = float(c1.w) * d0;
            wb[o + 0] = float(c2.x) * d1; wb[o + 1] = float(c2.y) * d1; wb[o + 2] = float(c2.z) * d1; wb[o + 3] = float(c2.w) * d1;
            wb[o + 16] = float(c3.x) * d1; wb[o + 17] = float(c3.y) * d1; wb[o + 18] = float(c3.z) * d1; wb[o + 19] = float(c3.w) * d1;
        }
    } else {
        const ulong nb = ulong(a.n_in >> 5);
        device const uchar* wbase = static_cast<device const uchar*>(a.head);
        device const uchar* b0 = wbase + (row * nb + w4 * 2ul) * 34ul;
        device const uchar* b1 = b0 + 34ul;
        const float d0 = float(*reinterpret_cast<device const half*>(b0));
        const float d1 = float(*reinterpret_cast<device const half*>(b1));
        for (int l = 0; l < 32; ++l) {
            wa[l] = float(as_type<char>(b0[2 + l])) * d0;
            wb[l] = float(as_type<char>(b1[2 + l])) * d1;
        }
    }

    uint u0a = 0u, u1a = 0u, u0b = 0u, u1b = 0u;
    half hsa = half(0.0f), hsb = half(0.0f);
    nemo_px_pack_group32(wa, u0a, u1a, hsa);
    nemo_px_pack_group32(wb, u0b, u1b, hsb);

    device uint4* codes = static_cast<device uint4*>(a.screen);
    device half2* scales = reinterpret_cast<device half2*>(static_cast<device uchar*>(a.screen) + total * 16ul);
    codes[gid] = uint4(u0a, u1a, u0b, u1b);
    scales[gid] = half2(hsa, hsb);
}

static inline float nemo_2bit_dot16(uint u, float4 x0, float4 x1, float4 x2, float4 x3) {
    const uchar4 b = as_type<uchar4>(u);
    float4 acc = float4(b & uchar4(3u)) * x0;
    acc = fma(float4((b >> 2u) & uchar4(3u)), x1, acc);
    acc = fma(float4((b >> 4u) & uchar4(3u)), x2, acc);
    acc = fma(float4(b >> 6u), x3, acc);
    return (acc.x + acc.y) + (acc.z + acc.w);
}

// Stage 1: Coalesced 128-bit 2-bit full-vocab scan (64 rows / TG, 16 half-SGs x 4 rows each).
// Emits top-4 (score, row) candidates per 64-row tile into cand[tile*4..tile*4+3] and {m, esum} into part[tile].
// Grid: {n_tiles, 1, 1}, Threads: 256 (8 SGs x 32 lanes). n_in multiple of 256, n_in <= 4096.
kernel void nemo_head_screen_2bit(constant NemoHeadScreenArgs& a [[buffer(0)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const int tile = int(tg);
    if (tile >= a.n_tiles) return;
    const int n_in = a.n_in;
    const int n_out = a.n_out;
    const int nw4 = n_in >> 6;
    const int nb = n_in >> 5;

    threadgroup half4 s_x[1024];   // 8 KiB (up to n_in=4096)
    threadgroup float s_xsum[128]; // 512 B (-1.5f * sum_32(x))
    threadgroup float s_scores[64];

    device const float4* x4 = reinterpret_cast<device const float4*>(a.x);
    const int n4 = n_in >> 2;
    for (int i = int(tid); i < n4; i += 256) {
        s_x[i] = half4(clamp(x4[i], float4(-65504.0f), float4(65504.0f)));
    }
    for (int g = int(sg); g < nb; g += 8) {
        const float xv = a.x[(g << 5) + int(lane)];
        const float gs = simd_sum(xv);
        if (lane == 0u) s_xsum[g] = -1.5f * gs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hsg = tid >> 4u;    // 0..15
    const uint hl  = tid & 15u;    // 0..15 (16 lanes cooperate on 4 rows!)
    const int r0 = tile * 64 + int(hsg) * 4;

    const ulong total = ulong(n_out) * ulong(nw4);
    device const uint4* codes = static_cast<device const uint4*>(a.screen);
    device const half2* scales = reinterpret_cast<device const half2*>(
        static_cast<device const uchar*>(a.screen) + total * 16ul);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int row0 = min(r0 + 0, n_out - 1);
    const int row1 = min(r0 + 1, n_out - 1);
    const int row2 = min(r0 + 2, n_out - 1);
    const int row3 = min(r0 + 3, n_out - 1);
    const ulong off0 = ulong(row0) * ulong(nw4);
    const ulong off1 = ulong(row1) * ulong(nw4);
    const ulong off2 = ulong(row2) * ulong(nw4);
    const ulong off3 = ulong(row3) * ulong(nw4);

    if (r0 < n_out) {
        for (int w4 = int(hl); w4 < nw4; w4 += 16) {
            const uint4 c0 = codes[off0 + ulong(w4)];
            const uint4 c1 = codes[off1 + ulong(w4)];
            const uint4 c2 = codes[off2 + ulong(w4)];
            const uint4 c3 = codes[off3 + ulong(w4)];
            const half2 sc0 = scales[off0 + ulong(w4)];
            const half2 sc1 = scales[off1 + ulong(w4)];
            const half2 sc2 = scales[off2 + ulong(w4)];
            const half2 sc3 = scales[off3 + ulong(w4)];

            const int xb = w4 << 4;
            {
                const float4 x0 = float4(s_x[xb + 0]);
                const float4 x1 = float4(s_x[xb + 1]);
                const float4 x2 = float4(s_x[xb + 2]);
                const float4 x3 = float4(s_x[xb + 3]);
                const float4 x4v = float4(s_x[xb + 4]);
                const float4 x5 = float4(s_x[xb + 5]);
                const float4 x6 = float4(s_x[xb + 6]);
                const float4 x7 = float4(s_x[xb + 7]);
                const float xs0 = s_xsum[w4 * 2];
                acc0 = fma(float(sc0.x), nemo_2bit_dot16(c0.x, x0, x1, x2, x3) + nemo_2bit_dot16(c0.y, x4v, x5, x6, x7) + xs0, acc0);
                acc1 = fma(float(sc1.x), nemo_2bit_dot16(c1.x, x0, x1, x2, x3) + nemo_2bit_dot16(c1.y, x4v, x5, x6, x7) + xs0, acc1);
                acc2 = fma(float(sc2.x), nemo_2bit_dot16(c2.x, x0, x1, x2, x3) + nemo_2bit_dot16(c2.y, x4v, x5, x6, x7) + xs0, acc2);
                acc3 = fma(float(sc3.x), nemo_2bit_dot16(c3.x, x0, x1, x2, x3) + nemo_2bit_dot16(c3.y, x4v, x5, x6, x7) + xs0, acc3);
            }
            {
                const float4 x0 = float4(s_x[xb +  8]);
                const float4 x1 = float4(s_x[xb +  9]);
                const float4 x2 = float4(s_x[xb + 10]);
                const float4 x3 = float4(s_x[xb + 11]);
                const float4 x4v = float4(s_x[xb + 12]);
                const float4 x5 = float4(s_x[xb + 13]);
                const float4 x6 = float4(s_x[xb + 14]);
                const float4 x7 = float4(s_x[xb + 15]);
                const float xs1 = s_xsum[w4 * 2 + 1];
                acc0 = fma(float(sc0.y), nemo_2bit_dot16(c0.z, x0, x1, x2, x3) + nemo_2bit_dot16(c0.w, x4v, x5, x6, x7) + xs1, acc0);
                acc1 = fma(float(sc1.y), nemo_2bit_dot16(c1.z, x0, x1, x2, x3) + nemo_2bit_dot16(c1.w, x4v, x5, x6, x7) + xs1, acc1);
                acc2 = fma(float(sc2.y), nemo_2bit_dot16(c2.z, x0, x1, x2, x3) + nemo_2bit_dot16(c2.w, x4v, x5, x6, x7) + xs1, acc2);
                acc3 = fma(float(sc3.y), nemo_2bit_dot16(c3.z, x0, x1, x2, x3) + nemo_2bit_dot16(c3.w, x4v, x5, x6, x7) + xs1, acc3);
            }
        }
    }

    // 16-lane butterfly sum within each half-SIMDgroup
#pragma clang loop unroll(full)
    for (ushort o = 8u; o > 0u; o >>= 1u) {
        acc0 += simd_shuffle_xor(acc0, o);
        acc1 += simd_shuffle_xor(acc1, o);
        acc2 += simd_shuffle_xor(acc2, o);
        acc3 += simd_shuffle_xor(acc3, o);
    }
    if (hl == 0u) {
        const float s0 = (r0 + 0 < n_out && isfinite(acc0 * a.head_scale)) ? (acc0 * a.head_scale) : -INFINITY;
        const float s1 = (r0 + 1 < n_out && isfinite(acc1 * a.head_scale)) ? (acc1 * a.head_scale) : -INFINITY;
        const float s2 = (r0 + 2 < n_out && isfinite(acc2 * a.head_scale)) ? (acc2 * a.head_scale) : -INFINITY;
        const float s3 = (r0 + 3 < n_out && isfinite(acc3 * a.head_scale)) ? (acc3 * a.head_scale) : -INFINITY;
        s_scores[hsg * 4u + 0u] = s0;
        s_scores[hsg * 4u + 1u] = s1;
        s_scores[hsg * 4u + 2u] = s2;
        s_scores[hsg * 4u + 3u] = s3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg != 0u) return;

    float v0 = s_scores[lane];
    float v1 = s_scores[lane + 32u];
    const float m = simd_max(max(v0, v1));
    const float e0 = (v0 > -INFINITY && v0 > m - 20.0f) ? exp(v0 - m) : 0.0f;
    const float e1 = (v1 > -INFINITY && v1 > m - 20.0f) ? exp(v1 - m) : 0.0f;
    const float esum = simd_sum(e0 + e1);
    if (lane == 0u) a.part[tile] = float2(m, esum);

    for (int k = 0; k < 4; ++k) {
        float bv = v0;
        int bi = int(lane);
        if (v1 > bv) {
            bv = v1;
            bi = int(lane) + 32;
        }
#pragma clang loop unroll(full)
        for (ushort o = 16u; o > 0u; o >>= 1u) {
            const float ov = simd_shuffle_xor(bv, o);
            const int oi = simd_shuffle_xor(bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            a.cand[tile * 4 + k] = float2(bv, as_type<float>(tile * 64 + bi));
        }
        if (int(lane) == bi) v0 = -INFINITY;
        if (int(lane) + 32 == bi) v1 = -INFINITY;
    }
}

// Single-Pass Half4-Tiled 2-bit Multi-Row Shortlist Scan (ROWS in {2, 3, 4}):
// 32 quarter-SGs x 2 output rows = ALL 64 rows in ONE pass (8 lanes x 16B = 128B exact Apple L2 cacheline!).
// Only 4 KiB half4 s_x[ROWS][128] TGSM (2x smaller than r1!), 4 live float4s at a time -> ZERO register spill!
// Grid: {n_tiles, 1, 1}, Threads: 256 (8 SGs x 32 lanes). Supports any n_in <= 4096 (multiple of 256).
template <int ROWS>
kernel void nemo_head_screen_2bit_multi_t(constant NemoHeadScreenArgs& a [[buffer(0)]],
                                          uint tg [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const int tile = int(tg);
    if (tile >= a.n_tiles) return;
    const int n_in = a.n_in;
    const int n_out = a.n_out;
    const int nw4 = n_in >> 6;
    const int nb = n_in >> 5;

    threadgroup half4 s_x[ROWS][128];     // <= 4 KiB (512 elements/chunk x ROWS!)
    threadgroup float s_xsum[ROWS][128];  // <= 2 KiB
    threadgroup float s_scores[ROWS][64]; // <= 1 KiB (Total <= 7 KiB TGSM!)

    for (int r = 0; r < ROWS; ++r) {
        device const float* xr = a.x + ulong(r) * ulong(n_in);
        for (int g = int(sg); g < nb; g += 8) {
            const float gs = simd_sum(xr[(g << 5) + int(lane)]);
            if (lane == 0u) s_xsum[r][g] = -1.5f * gs;
        }
    }

    const uint qsg = tid >> 3u;  // 0..31 (2 output rows each = 64 rows in 1 pass!)
    const uint ql  = tid & 7u;   // 0..7  (8 lanes = 128B exact L2 cacheline!)
    const int r0 = tile * 64 + int(qsg) * 2;
    const ulong total = ulong(n_out) * ulong(nw4);
    device const uint4* codes = static_cast<device const uint4*>(a.screen);
    device const half2* scales = reinterpret_cast<device const half2*>(
        static_cast<device const uchar*>(a.screen) + total * 16ul);
    const ulong off0 = ulong(min(r0 + 0, n_out - 1)) * ulong(nw4);
    const ulong off1 = ulong(min(r0 + 1, n_out - 1)) * ulong(nw4);

    float acc0[ROWS], acc1[ROWS];
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

    for (int w_blk = 0; w_blk < nw4; w_blk += 8) {
        const int w_rem = min(8, nw4 - w_blk);
        const int n_h4 = w_rem << 4;
        if (w_rem == 8) {
            for (int idx = int(tid); idx < ROWS * 128; idx += 256) {
                const int rr = idx >> 7;
                const int ii = idx & 127;
                const float4 xv = reinterpret_cast<device const float4*>(a.x + ulong(rr) * ulong(n_in))[(w_blk << 4) + ii];
                s_x[rr][ii] = half4(clamp(xv, float4(-65504.0f), float4(65504.0f)));
            }
        } else {
            for (int rr = 0; rr < ROWS; ++rr) {
                if (int(tid) < n_h4) {
                    const float4 xv = reinterpret_cast<device const float4*>(a.x + ulong(rr) * ulong(n_in))[(w_blk << 4) + int(tid)];
                    s_x[rr][tid] = half4(clamp(xv, float4(-65504.0f), float4(65504.0f)));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r0 < n_out && int(ql) < w_rem) {
            const int w4 = w_blk + int(ql);
            const uint4 c0 = codes[off0 + ulong(w4)];
            const uint4 c1 = codes[off1 + ulong(w4)];
            const half2 sc0 = scales[off0 + ulong(w4)];
            const half2 sc1 = scales[off1 + ulong(w4)];
            const float sc0x = float(sc0.x), sc0y = float(sc0.y);
            const float sc1x = float(sc1.x), sc1y = float(sc1.y);
            const int xb = int(ql) << 4;

#pragma clang loop unroll(full)
            for (int r = 0; r < ROWS; ++r) {
                float d0, d1;
                {
                    const float4 x0 = float4(s_x[r][xb + 0]), x1 = float4(s_x[r][xb + 1]);
                    const float4 x2 = float4(s_x[r][xb + 2]), x3 = float4(s_x[r][xb + 3]);
                    d0 = nemo_2bit_dot16(c0.x, x0, x1, x2, x3);
                    d1 = nemo_2bit_dot16(c1.x, x0, x1, x2, x3);
                }
                {
                    const float4 x0 = float4(s_x[r][xb + 4]), x1 = float4(s_x[r][xb + 5]);
                    const float4 x2 = float4(s_x[r][xb + 6]), x3 = float4(s_x[r][xb + 7]);
                    const float xs0 = s_xsum[r][w4 * 2];
                    acc0[r] = fma(sc0x, d0 + nemo_2bit_dot16(c0.y, x0, x1, x2, x3) + xs0, acc0[r]);
                    acc1[r] = fma(sc1x, d1 + nemo_2bit_dot16(c1.y, x0, x1, x2, x3) + xs0, acc1[r]);
                }
                {
                    const float4 x0 = float4(s_x[r][xb + 8]), x1 = float4(s_x[r][xb + 9]);
                    const float4 x2 = float4(s_x[r][xb + 10]), x3 = float4(s_x[r][xb + 11]);
                    d0 = nemo_2bit_dot16(c0.z, x0, x1, x2, x3);
                    d1 = nemo_2bit_dot16(c1.z, x0, x1, x2, x3);
                }
                {
                    const float4 x0 = float4(s_x[r][xb + 12]), x1 = float4(s_x[r][xb + 13]);
                    const float4 x2 = float4(s_x[r][xb + 14]), x3 = float4(s_x[r][xb + 15]);
                    const float xs1 = s_xsum[r][w4 * 2 + 1];
                    acc0[r] = fma(sc0y, d0 + nemo_2bit_dot16(c0.w, x0, x1, x2, x3) + xs1, acc0[r]);
                    acc1[r] = fma(sc1y, d1 + nemo_2bit_dot16(c1.w, x0, x1, x2, x3) + xs1, acc1[r]);
                }
            }
        }
        if (w_blk + 8 < nw4) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; ++r) {
#pragma clang loop unroll(full)
        for (ushort o = 4u; o > 0u; o >>= 1u) {
            acc0[r] += simd_shuffle_xor(acc0[r], o);
            acc1[r] += simd_shuffle_xor(acc1[r], o);
        }
        if (ql == 0u) {
            s_scores[r][qsg * 2u + 0u] =
                (r0 + 0 < n_out && isfinite(acc0[r] * a.head_scale)) ? (acc0[r] * a.head_scale) : -INFINITY;
            s_scores[r][qsg * 2u + 1u] =
                (r0 + 1 < n_out && isfinite(acc1[r] * a.head_scale)) ? (acc1[r] * a.head_scale) : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel softmax & top-4 extraction: SG r handles query row r!
    if (int(sg) >= ROWS) return;
    const int r = int(sg);
    float v0 = s_scores[r][lane];
    float v1 = s_scores[r][lane + 32u];
    const float m = simd_max(max(v0, v1));
    const float e0 = (v0 > -INFINITY && v0 > m - 20.0f) ? exp(v0 - m) : 0.0f;
    const float e1 = (v1 > -INFINITY && v1 > m - 20.0f) ? exp(v1 - m) : 0.0f;
    const float esum = simd_sum(e0 + e1);
    if (lane == 0u) a.part[ulong(r) * ulong(a.n_tiles) + ulong(tile)] = float2(m, esum);

    const ulong cand_base = (ulong(r) * ulong(a.n_tiles) + ulong(tile)) * 4ul;
    for (int k = 0; k < 4; ++k) {
        float bv = v0;
        int bi = int(lane);
        if (v1 > bv) { bv = v1; bi = int(lane) + 32; }
#pragma clang loop unroll(full)
        for (ushort o = 16u; o > 0u; o >>= 1u) {
            const float ov = simd_shuffle_xor(bv, o);
            const int oi = simd_shuffle_xor(bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) a.cand[cand_base + ulong(k)] = float2(bv, as_type<float>(tile * 64 + bi));
        if (int(lane) == bi) v0 = -INFINITY;
        if (int(lane) + 32 == bi) v1 = -INFINITY;
    }
}

template [[host_name("nemo_head_screen_2bit_r2")]] kernel decltype(nemo_head_screen_2bit_multi_t<2>) nemo_head_screen_2bit_multi_t<2>;
template [[host_name("nemo_head_screen_2bit_r3")]] kernel decltype(nemo_head_screen_2bit_multi_t<3>) nemo_head_screen_2bit_multi_t<3>;
template [[host_name("nemo_head_screen_2bit_r4")]] kernel decltype(nemo_head_screen_2bit_multi_t<4>) nemo_head_screen_2bit_multi_t<4>;

// Stage 2: Parallel per-row top-64 exact rescore against untouched TileQ8_0_K8 or raw Q8_0 output.weight +
// full-vocab softmax probability + direct write to tok_next_out & block_out.
// Grid: {rows, 1, 1}, Threads: 256 (8 SGs x 32 lanes).
kernel void nemo_head_screen_rescore(constant NemoHeadScreenArgs& a [[buffer(0)]],
                                     uint tg [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const int qrow = int(tg);
    if (qrow >= a.rows) return;
    const int n_in = a.n_in;
    const int n_tiles = a.n_tiles;
    const int nc = n_tiles * 4;
    device const float* xr = a.x + ulong(qrow) * ulong(n_in);
    device const float2* cand_r = a.cand + ulong(qrow) * ulong(nc);
    device const float2* part_r = a.part + ulong(qrow) * ulong(n_tiles);
    device int* tok_out_r = a.tok_next_out ? (a.tok_next_out + qrow) : nullptr;
    device NemoLikeliest* blk_out_r = a.block_out ? (a.block_out + qrow) : nullptr;

    threadgroup float s_x[4096];
    threadgroup int s_list[64];
    threadgroup float s_lp[64];
    threadgroup float s_ex[64];
    threadgroup float s_red[8];
    threadgroup int s_ired[8];
    threadgroup atomic_uint s_cnt;

    for (int i = int(tid); i < n_in; i += 256) s_x[i] = xr[i];
    if (tid == 0u) atomic_store_explicit(&s_cnt, 0u, memory_order_relaxed);

    float m = -INFINITY;
    for (int i = int(tid); i < nc; i += 256) {
        m = max(m, cand_r[i].x);
    }
    m = simd_max(m);
    if (lane == 0u) s_red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = max(max(max(s_red[0], s_red[1]), max(s_red[2], s_red[3])),
            max(max(s_red[4], s_red[5]), max(s_red[6], s_red[7])));
    if (!isfinite(m) || m == -INFINITY) {
        if (tid == 0u) {
            if (tok_out_r) *tok_out_r = 0;
            if (blk_out_r) { blk_out_r->token = 0; blk_out_r->prob = 1.0f; }
        }
        return;
    }

    const float lo_base = m - 5.0f;
    for (int i = int(tid); i < nc; i += 256) {
        const float2 c = cand_r[i];
        if (c.x > -INFINITY && c.x >= lo_base) {
            const uint p = atomic_fetch_add_explicit(&s_cnt, 1u, memory_order_relaxed);
            if (p < 64u) {
                s_list[p] = as_type<int>(c.y);
                s_lp[p] = c.x;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = atomic_load_explicit(&s_cnt, memory_order_relaxed);
    if (total > 64u) {
        float lo = lo_base;
        float hi = m;
        for (int it = 0; it < 12; ++it) {
            const float mid = 0.5f * (lo + hi);
            int loc = 0;
            for (int i = int(tid); i < nc; i += 256) {
                if (cand_r[i].x > mid) ++loc;
            }
            loc = simd_sum(loc);
            if (lane == 0u) s_ired[sg] = loc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int cnt_gt = (s_ired[0] + s_ired[1]) + (s_ired[2] + s_ired[3]) +
                               (s_ired[4] + s_ired[5]) + (s_ired[6] + s_ired[7]);
            if (cnt_gt > 64) lo = mid;
            else hi = mid;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float thresh = hi;
        if (tid == 0u) atomic_store_explicit(&s_cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(tid); i < nc; i += 256) {
            const float2 c = cand_r[i];
            if (c.x > thresh) {
                const uint p = atomic_fetch_add_explicit(&s_cnt, 1u, memory_order_relaxed);
                if (p < 64u) {
                    s_list[p] = as_type<int>(c.y);
                    s_lp[p] = c.x;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&s_cnt, memory_order_relaxed) < 64u) {
            for (int i = int(tid); i < nc; i += 256) {
                const float2 c = cand_r[i];
                if (c.x <= thresh && c.x >= lo) {
                    const uint p = atomic_fetch_add_explicit(&s_cnt, 1u, memory_order_relaxed);
                    if (p < 64u) {
                        s_list[p] = as_type<int>(c.y);
                        s_lp[p] = c.x;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        total = atomic_load_explicit(&s_cnt, memory_order_relaxed);
    }

    const int n_cand = int(min(total, 64u));
    device const uchar* wbase = static_cast<device const uchar*>(a.head);

    if (a.is_k8 != 0) {
        const int nsb = n_in >> 8;
        const ulong row_bytes = ulong(nsb) * 272ul;
        const uint ix = lane >> 4u;
        const uint ltid = lane & 15u;
        const uint p = ltid >> 2u;
        const uint q = ltid & 3u;
        for (int c = int(sg); c < n_cand; c += 8) {
            const int row = s_list[c];
            device const uchar* wrow = wbase + ulong(row) * row_bytes;
            float acc = 0.0f;
            for (int sb = int(ix); sb < nsb; sb += 2) {
                device const uint4* tile = reinterpret_cast<device const uint4*>(wrow + ulong(sb) * 272ul);
                const uint4 v = tile[ltid];
                device const half* d8 = reinterpret_cast<device const half*>(tile + 16);
                const float d0 = float(d8[2u * p]);
                const float d1 = float(d8[2u * p + 1u]);
                threadgroup const float* xb = s_x + sb * 256 + int(64u * p) + int(4u * q);
                const float4 x0a = float4(xb[ 0], xb[ 1], xb[ 2], xb[ 3]);
                const float4 x0b = float4(xb[16], xb[17], xb[18], xb[19]);
                const float4 x1a = float4(xb[32], xb[33], xb[34], xb[35]);
                const float4 x1b = float4(xb[48], xb[49], xb[50], xb[51]);
                const float4 p0 = fma(float4(as_type<char4>(v.y)), x0b, float4(as_type<char4>(v.x)) * x0a);
                const float4 p1 = fma(float4(as_type<char4>(v.w)), x1b, float4(as_type<char4>(v.z)) * x1a);
                acc = fma(d0, (p0.x + p0.y) + (p0.z + p0.w),
                      fma(d1, (p1.x + p1.y) + (p1.z + p1.w), acc));
            }
            const float y = simd_sum(acc) * a.head_scale;
            if (lane == 0u) s_ex[c] = isfinite(y) ? y : -INFINITY;
        }
    } else {
        const int nb = n_in >> 5;
        const ulong row_bytes = ulong(nb) * 34ul;
        for (int c = int(sg); c < n_cand; c += 8) {
            const int row = s_list[c];
            device const uchar* wrow = wbase + ulong(row) * row_bytes;
            float acc = 0.0f;
            for (int b = int(lane); b < nb; b += 32) {
                device const uchar* blk = wrow + ulong(b) * 34ul;
                const float d = float(*reinterpret_cast<device const half*>(blk));
                threadgroup const float* xb = s_x + (b << 5);
                float sub = 0.0f;
                for (int l = 0; l < 32; ++l) sub = fma(float(as_type<char>(blk[2 + l])), xb[l], sub);
                acc = fma(d, sub, acc);
            }
            const float y = simd_sum(acc) * a.head_scale;
            if (lane == 0u) s_ex[c] = isfinite(y) ? y : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int c = int(lane); c < n_cand; c += 32) {
            if (s_ex[c] > bv || (s_ex[c] == bv && s_list[c] < bi)) {
                bv = s_ex[c];
                bi = s_list[c];
            }
        }
#pragma clang loop unroll(full)
        for (ushort o = 16u; o > 0u; o >>= 1u) {
            const float ov = simd_shuffle_xor(bv, o);
            const int oi = simd_shuffle_xor(bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_red[0] = bv;
            s_ired[0] = bi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float bv = s_red[0];
    const int bi = (s_ired[0] < 0x7fffffff) ? s_ired[0] : 0;

    float sum = 0.0f;
    for (int t = int(tid); t < n_tiles; t += 256) {
        const float2 pt = part_r[t];
        if (pt.y > 0.0f && pt.x > bv - 20.0f) {
            sum = fma(pt.y, exp(pt.x - bv), sum);
        }
    }
    for (int c = int(tid); c < n_cand; c += 256) {
        const float ex = (s_ex[c] > bv - 20.0f) ? exp(s_ex[c] - bv) : 0.0f;
        const float ap = (s_lp[c] > bv - 20.0f) ? exp(s_lp[c] - bv) : 0.0f;
        sum += (ex - ap);
    }
    sum = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) s_red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]) +
                    (s_red[4] + s_red[5]) + (s_red[6] + s_red[7]);
        tot = max(tot, 1.0f);
        const float prob = (isfinite(tot) && tot > 0.0f) ? (1.0f / tot) : 1.0f;
        if (tok_out_r) *tok_out_r = bi;
        if (blk_out_r) {
            blk_out_r->token = bi;
            blk_out_r->prob = prob;
        }
    }
}
