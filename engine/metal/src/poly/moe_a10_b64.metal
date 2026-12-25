// metal/src/poly/moe_a10_b64.metal - Opt-in Apple10 Metal 4 Unified Single-PSO Batched-64 Routed MoE:
//  - Unified single-PSO GU & NW=1 DN (16 cols/TG, 64 th/TG, 2 KiB TGSM) for n in [32, 64]:
//    inline m==1 native half4 dot, m>=2 dual-accumulator TM=32 COOP_K4 matmul2d<16,16,32>.
//  - Group512 (6152 B, cap=512), vectorized f32_to_f16, and deterministic combine_f32 utilities.
//  - 10 default pipelines + 5 opt-in m2simt pipelines in library "poly_moe_a10_b64" (Q4_K, Q5_K, Q6_K, TileQ6K_N8).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct MoeA10B64Args {
    device void* p[4];   // 0: table, 1: grp512, 2: x_in (x_h or mid_h), 3: y_out (mid_h or d_out)
    ulong row_bytes;
    ulong w_off;         // gu: gate_off (0), down: down_off
    ulong up_off;        // gu: up_off, down: 0
    int ni;
    int no;
    int n_used;
    float clamp_limit;   // > 0 enables SwiGLU clamp in GU
};
static_assert(sizeof(MoeA10B64Args) == 72, "MoeA10B64Args size mismatch");

struct MoeA10B64Group512Args {
    device void* p[2];   // 0: ids [count], 1: grp512 (6152 B)
    int count;
    int n_expert;
};
static_assert(sizeof(MoeA10B64Group512Args) == 24, "MoeA10B64Group512Args size mismatch");

struct MoeA10B64CvtArgs {
    device void* p[2];   // 0: src (float4*), 1: dst (half4*)
    uint total4;
    uint pad;
};
static_assert(sizeof(MoeA10B64CvtArgs) == 24, "MoeA10B64CvtArgs size mismatch");

struct MoeA10B64CombineArgs {
    device void* p[4];   // 0: d_out [n_tok * n_used, no], 1: ids, 2: d_wts, 3: fo [n_tok, no]
    int n_tok;
    int no;
    int n_used;
    int n_expert;
    int add_to_out;
    int pad;
};
static_assert(sizeof(MoeA10B64CombineArgs) == 56, "MoeA10B64CombineArgs size mismatch");

// ---- Common Pure-SIMT Unpack & Utility Helpers (0 MPP, 0 TGSM) ----

static inline uint b64_rd32(device const uchar* p) {
    device const ushort* s = reinterpret_cast<device const ushort*>(p);
    return uint(s[0]) | (uint(s[1]) << 16u);
}

static inline float b64_rdh(device const uchar* p) {
    return float(*reinterpret_cast<device const half*>(p));
}

static inline float4 b64_nib4(uint v, int hi) {
    const uint s = hi ? (v >> 4u) : v;
    return float4(as_type<uchar4>(s & 0x0F0F0F0Fu));
}

static inline void b64_scale_min_k4(int j, device const uchar* q, thread float& d, thread float& m) {
    if (j < 4) {
        d = float(q[j] & 63u);
        m = float(q[j + 4] & 63u);
    } else {
        d = float((q[j + 4] & 0xFu) | ((q[j - 4] >> 6u) << 4u));
        m = float((q[j + 4] >> 4u) | ((q[j] >> 6u) << 4u));
    }
}

static inline half b64_swiglu_h(float g, float u, float clamp_limit) {
    if (clamp_limit > 0.0f && isfinite(clamp_limit)) {
        g = min(g, clamp_limit);
        u = clamp(u, -clamp_limit, clamp_limit);
    }
    const float gc = max(g, -80.0f);
    const float sig = (g > -80.0f) ? (g / (1.0f + exp(-gc))) : 0.0f;
    return half(clamp(sig * u, -65504.0f, 65504.0f));
}


static inline void b64_unpack_k45_all_scales(device const uchar* bl,
                                               thread half4& d_lo, thread half4& d_hi,
                                               thread half4& nm_lo, thread half4& nm_hi) {
    const half d_h  = *reinterpret_cast<device const half*>(bl);
    const half dm_h = *reinterpret_cast<device const half*>(bl + 2u);
    device const uint* sc_u = reinterpret_cast<device const uint*>(bl + 4u);
    const uint s0 = sc_u[0], s1 = sc_u[1], s2 = sc_u[2];
    const uint sc_lo4 = s0 & 0x3F3F3F3Fu;
    const uint mn_lo4 = s1 & 0x3F3F3F3Fu;
    const uint sc_hi4 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2u) & 0x30303030u);
    const uint mn_hi4 = ((s2 >> 4u) & 0x0F0F0F0Fu) | ((s1 >> 2u) & 0x30303030u);
    d_lo  = half4(as_type<uchar4>(sc_lo4)) * d_h;
    d_hi  = half4(as_type<uchar4>(sc_hi4)) * d_h;
    nm_lo = -(half4(as_type<uchar4>(mn_lo4)) * dm_h);
    nm_hi = -(half4(as_type<uchar4>(mn_hi4)) * dm_h);
}

static inline void b64_unpack_k45_iq_u(device const uchar* bl, uint iq,
                                         thread uint& sc_u, thread uint& mn_u) {
    device const ushort* a_sc = reinterpret_cast<device const ushort*>(bl + 4u) + iq;
    const ushort a0 = a_sc[0], a2 = a_sc[2], a4 = a_sc[4];
    const ushort s01 = a0 & 0x3F3Fu;
    const ushort m01 = a2 & 0x3F3Fu;
    const ushort s45 = (a4 & 0x0F0Fu) | ((a0 & 0xC0C0u) >> 2u);
    const ushort m45 = ((a4 >> 4u) & 0x0F0Fu) | ((a2 & 0xC0C0u) >> 2u);
    sc_u = uint(s01) | (uint(s45) << 16u);
    mn_u = uint(m01) | (uint(m45) << 16u);
}

template <int SUB>
static inline uint b64_q5_hbit(uint qh) {
    if constexpr (SUB < 4)       return (qh << uint(4 - SUB)) & 0x10101010u;
    else if constexpr (SUB == 4) return qh & 0x10101010u;
    else                         return (qh >> uint(SUB - 4)) & 0x10101010u;
}

template <int QD>
static inline uint b64_q6_hbit(uint qh) {
    if constexpr (QD == 0)      return (qh << 4u) & 0x30303030u;
    else if constexpr (QD == 1) return (qh << 2u) & 0x30303030u;
    else if constexpr (QD == 2) return qh & 0x30303030u;
    else                        return (qh >> 2u) & 0x30303030u;
}

template <int FMT, int SUB>
static inline void b64_decode_k45_pair(uint qla, uint qlb, uint qha, uint qhb,
                                         half ds, half mn,
                                         thread half4& wa, thread half4& wb) {
    constexpr bool HI = (SUB & 1) != 0;
    uint qa = HI ? ((qla >> 4u) & 0x0F0F0F0Fu) : (qla & 0x0F0F0F0Fu);
    uint qb = HI ? ((qlb >> 4u) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu);
    if constexpr (FMT == 3) {
        qa |= b64_q5_hbit<SUB>(qha);
        qb |= b64_q5_hbit<SUB>(qhb);
    }
    wa = fma(half4(as_type<uchar4>(qa)), ds, mn);
    wb = fma(half4(as_type<uchar4>(qb)), ds, mn);
}

template <int QD>
static inline void b64_decode_q6_pair(uint qla, uint qlb, uint qha, uint qhb,
                                        half dsa, half dsb,
                                        thread half4& wa, thread half4& wb) {
    constexpr bool HI = (QD >= 2);
    const uint qa = (HI ? ((qla >> 4u) & 0x0F0F0F0Fu) : (qla & 0x0F0F0F0Fu)) | b64_q6_hbit<QD>(qha);
    const uint qb = (HI ? ((qlb >> 4u) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu)) | b64_q6_hbit<QD>(qhb);
    wa = (half4(as_type<uchar4>(qa)) - 32.0h) * dsa;
    wb = (half4(as_type<uchar4>(qb)) - 32.0h) * dsb;
}

template <int QD>
static inline void b64_decode_q6_pair_n8_f(uint qla, uint qlb, uint qha, uint qhb,
                                             float dsa, float dsb,
                                             thread half4& wa, thread half4& wb) {
    constexpr bool HI = (QD >= 2);
    const uint qa = (HI ? ((qla >> 4u) & 0x0F0F0F0Fu) : (qla & 0x0F0F0F0Fu)) | b64_q6_hbit<QD>(qha);
    const uint qb = (HI ? ((qlb >> 4u) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu)) | b64_q6_hbit<QD>(qhb);
    wa = half4((float4(as_type<uchar4>(qa)) - 32.0f) * dsa);
    wb = half4((float4(as_type<uchar4>(qb)) - 32.0f) * dsb);
}

static inline void b64_q6_n8_row_setup(device const uchar* base, int row, int no_full, int nb, int sb0,
                                         thread device const uchar*& body_ptr, thread ulong& body_step,
                                         thread device const uchar*& d_ptr, thread ulong& d_step) {
    const int full_rows = no_full & ~7;
    if (row < full_rows) {
        const int g = row >> 3;
        const int tr = row & 7;
        device const uchar* tile0 = base + (ulong(g) * ulong(nb) + ulong(sb0)) * 1680ul;
        body_ptr  = tile0 + ulong(tr) * 208ul;
        body_step = 1680ul;
        d_ptr     = tile0 + 1664ul + ulong(tr) * 2ul;
        d_step    = 1680ul;
    } else {
        const int tail = no_full - full_rows;
        const int tr = row - full_rows;
        device const uchar* tail_base = base + ulong(full_rows) * ulong(nb) * 210ul;
        const ulong idx0 = ulong(sb0) * ulong(tail) + ulong(tr);
        body_ptr  = tail_base + idx0 * 208ul;
        body_step = ulong(tail) * 208ul;
        d_ptr     = tail_base + ulong(tail) * ulong(nb) * 208ul + idx0 * 2ul;
        d_step    = ulong(tail) * 2ul;
    }
}

template <int FMT> struct B64DecodeW8;

template <>
struct B64DecodeW8<1> {
    static inline void run(device const uchar* w_base, ulong row_bytes, int n_col, int k,
                           thread half4& a, thread half4& b) {
        device const uchar* bl = w_base + ulong(n_col) * row_bytes + ulong(k >> 8) * 210ul;
        const int j = k & 255, n = j >> 7, jj = j & 127, qd = jj >> 5, l = jj & 31;
        device const uchar* ql = bl + 64 * n + l + ((qd & 1) ? 32 : 0);
        device const uchar* qh = bl + 128 + 32 * n + l;
        const float d = b64_rdh(bl + 208);
        device const char* sc = reinterpret_cast<device const char*>(bl + 192 + 8 * n);
        const float dsa = d * float(sc[2 * qd]), dsb = d * float(sc[1 + 2 * qd]);
        const uint la = b64_rd32(ql), lb = b64_rd32(ql + 16);
        const uint ha = b64_rd32(qh), hb = b64_rd32(qh + 16);
        const uint sl = (qd >> 1) ? 4u : 0u, shh = uint(2 * qd);
        const uint4 qa = uint4(as_type<uchar4>((la >> sl) & 0x0F0F0F0Fu))
                       | (uint4(as_type<uchar4>((ha >> shh) & 0x03030303u)) << 4);
        const uint4 qb = uint4(as_type<uchar4>((lb >> sl) & 0x0F0F0F0Fu))
                       | (uint4(as_type<uchar4>((hb >> shh) & 0x03030303u)) << 4);
        a = half4(dsa * (float4(qa) - 32.0f));
        b = half4(dsb * (float4(qb) - 32.0f));
    }
};

template <>
struct B64DecodeW8<2> {
    static inline void run(device const uchar* w_base, ulong row_bytes, int n_col, int k,
                           thread half4& a, thread half4& b) {
        device const uchar* bl = w_base + ulong(n_col) * row_bytes + ulong(k >> 8) * 144ul;
        const int j = k & 255, c = j >> 6, hi = (j >> 5) & 1, l = j & 31;
        float s, mm;
        b64_scale_min_k4(2 * c + hi, bl + 4, s, mm);
        const float d1 = b64_rdh(bl) * s, m1 = b64_rdh(bl + 2) * mm;
        device const uint* q = reinterpret_cast<device const uint*>(bl + 16 + 32 * c + l);
        a = half4(d1 * b64_nib4(q[0], hi) - m1);
        b = half4(d1 * b64_nib4(q[4], hi) - m1);
    }
};

template <>
struct B64DecodeW8<3> {
    static inline void run(device const uchar* w_base, ulong row_bytes, int n_col, int k,
                           thread half4& a, thread half4& b) {
        device const uchar* bl = w_base + ulong(n_col) * row_bytes + ulong(k >> 8) * 176ul;
        const int j = k & 255, c = j >> 6, hi = (j >> 5) & 1, l = j & 31;
        float s, mm;
        b64_scale_min_k4(2 * c + hi, bl + 4, s, mm);
        const float d1 = b64_rdh(bl) * s, m1 = b64_rdh(bl + 2) * mm;
        device const uint* qh = reinterpret_cast<device const uint*>(bl + 16 + l);
        device const uint* ql = reinterpret_cast<device const uint*>(bl + 48 + 32 * c + l);
        const uint sh = uint(2 * c + hi);
        const float4 ha = float4(as_type<uchar4>((qh[0] >> sh) & 0x01010101u)) * 16.0f;
        const float4 hb = float4(as_type<uchar4>((qh[4] >> sh) & 0x01010101u)) * 16.0f;
        a = half4(d1 * (b64_nib4(ql[0], hi) + ha) - m1);
        b = half4(d1 * (b64_nib4(ql[4], hi) + hb) - m1);
    }
};

// ---- Pure-SIMT m==1 Dot & Body Helpers (0 B TGSM, 0 barriers, 0 MPP) ----

static inline float b64_dot_q6k_16lane_h4(device const uchar* bl, uint n6, uint l0, uint is,
                                            half4 x0, half4 x1, half4 x2, half4 x3) {
    const float d_f = float(*reinterpret_cast<device const half*>(bl + 208u));
    const char4 c0 = as_type<char4>(b64_rd32(bl + 192u + 8u * n6));
    const char4 c1 = as_type<char4>(b64_rd32(bl + 196u + 8u * n6));
    const float4 sc_f = is ? float4(c0.y, c0.w, c1.y, c1.w) : float4(c0.x, c0.z, c1.x, c1.z);
    const uint ql0 = b64_rd32(bl + 64u * n6 + l0);
    const uint ql1 = b64_rd32(bl + 64u * n6 + 32u + l0);
    const uint qh  = b64_rd32(bl + 128u + 32u * n6 + l0);
    const uint q0 = (ql0 & 0x0F0F0F0Fu)         | ((qh << 4u) & 0x30303030u);
    const uint q1 = (ql1 & 0x0F0F0F0Fu)         | ((qh << 2u) & 0x30303030u);
    const uint q2 = ((ql0 >> 4u) & 0x0F0F0F0Fu) | (qh & 0x30303030u);
    const uint q3 = ((ql1 >> 4u) & 0x0F0F0F0Fu) | ((qh >> 2u) & 0x30303030u);
    const half4 p0 = (half4(as_type<uchar4>(q0)) - 32.0h) * x0;
    const half4 p1 = (half4(as_type<uchar4>(q1)) - 32.0h) * x1;
    const half4 p2 = (half4(as_type<uchar4>(q2)) - 32.0h) * x2;
    const half4 p3 = (half4(as_type<uchar4>(q3)) - 32.0h) * x3;
    const float4 av = float4(
        float(p0.x + p0.y) + float(p0.z + p0.w),
        float(p1.x + p1.y) + float(p1.z + p1.w),
        float(p2.x + p2.y) + float(p2.z + p2.w),
        float(p3.x + p3.y) + float(p3.z + p3.w));
    return d_f * dot(sc_f, av);
}

template <int FMT>
static inline float b64_dot_k45_8lane_h4(device const uchar* bl, uint iq, uint l0, uint q_off, uint sh_h,
                                           half4 x0a, half4 x0b, half4 x1a, half4 x1b,
                                           half4 x2a, half4 x2b, half4 x3a, half4 x3b,
                                           float4 sy_f) {
    constexpr uint QS_OFF = (FMT == 2) ? 16u : 48u;
    uint sc_u, mn_u;
    b64_unpack_k45_iq_u(bl, iq, sc_u, mn_u);
    const uint2 q1w = *reinterpret_cast<device const uint2*>(bl + QS_OFF + q_off);
    const uint2 q2w = *reinterpret_cast<device const uint2*>(bl + QS_OFF + q_off + 64u);
    float4 av;
    if constexpr (FMT == 2) {
        // Q4_K (0..15, sum of 4 terms <= 60*|x|) fits half up to |x|~1091; Q5_K (0..31, <= 124*|x|) overflows half at |x|>=529.
        const half4 p0 = fma(half4(as_type<uchar4>(q1w.y & 0x0F0F0F0Fu)), x0b,
                             half4(as_type<uchar4>(q1w.x & 0x0F0F0F0Fu)) * x0a);
        const half4 p1 = fma(half4(as_type<uchar4>((q1w.y >> 4u) & 0x0F0F0F0Fu)), x1b,
                             half4(as_type<uchar4>((q1w.x >> 4u) & 0x0F0F0F0Fu)) * x1a);
        const half4 p2 = fma(half4(as_type<uchar4>(q2w.y & 0x0F0F0F0Fu)), x2b,
                             half4(as_type<uchar4>(q2w.x & 0x0F0F0F0Fu)) * x2a);
        const half4 p3 = fma(half4(as_type<uchar4>((q2w.y >> 4u) & 0x0F0F0F0Fu)), x3b,
                             half4(as_type<uchar4>((q2w.x >> 4u) & 0x0F0F0F0Fu)) * x3a);
        av = float4(
            float(p0.x + p0.y) + float(p0.z + p0.w),
            float(p1.x + p1.y) + float(p1.z + p1.w),
            float(p2.x + p2.y) + float(p2.z + p2.w),
            float(p3.x + p3.y) + float(p3.z + p3.w));
    } else {
        const uint2 hw = (*reinterpret_cast<device const uint2*>(bl + 16u + l0)) >> sh_h;
        const float4 p0 = fma(float4(as_type<uchar4>((q1w.y & 0x0F0F0F0Fu)         | ((hw.y << 4u) & 0x10101010u))), float4(x0b),
                              float4(as_type<uchar4>((q1w.x & 0x0F0F0F0Fu)         | ((hw.x << 4u) & 0x10101010u))) * float4(x0a));
        const float4 p1 = fma(float4(as_type<uchar4>(((q1w.y >> 4u) & 0x0F0F0F0Fu) | ((hw.y << 3u) & 0x10101010u))), float4(x1b),
                              float4(as_type<uchar4>(((q1w.x >> 4u) & 0x0F0F0F0Fu) | ((hw.x << 3u) & 0x10101010u))) * float4(x1a));
        const float4 p2 = fma(float4(as_type<uchar4>((q2w.y & 0x0F0F0F0Fu)         | (hw.y & 0x10101010u))), float4(x2b),
                              float4(as_type<uchar4>((q2w.x & 0x0F0F0F0Fu)         | (hw.x & 0x10101010u))) * float4(x2a));
        const float4 p3 = fma(float4(as_type<uchar4>(((q2w.y >> 4u) & 0x0F0F0F0Fu) | ((hw.y >> 1u) & 0x10101010u))), float4(x3b),
                              float4(as_type<uchar4>(((q2w.x >> 4u) & 0x0F0F0F0Fu) | ((hw.x >> 1u) & 0x10101010u))) * float4(x3a));
        av = float4(
            (p0.x + p0.y) + (p0.z + p0.w),
            (p1.x + p1.y) + (p1.z + p1.w),
            (p2.x + p2.y) + (p2.z + p2.w),
            (p3.x + p3.y) + (p3.z + p3.w));
    }
    const float d_f  = float(*reinterpret_cast<device const half*>(bl));
    const float dm_f = float(*reinterpret_cast<device const half*>(bl + 2u));
    return d_f * dot(float4(as_type<uchar4>(sc_u)), av) - dm_f * dot(float4(as_type<uchar4>(mn_u)), sy_f);
}

static inline float b64_dot_q6k_n8_16lane(device const uint4* body, half d_h,
                                            uint n6, uint is, uint q,
                                            float4 x0, float4 x1, float4 x2, float4 x3) {
    device const uint* ql_p = reinterpret_cast<device const uint*>(body + 4u * n6 + q);
    const uint ql_0 = ql_p[is];
    const uint ql_1 = ql_p[2u + is];
    const uint qh_w = reinterpret_cast<device const uint*>(body + 8u + q)[2u * n6 + is];
    const uint2 sc2 = reinterpret_cast<device const uint2*>(body + 12)[n6];
    const char4 c0 = as_type<char4>(sc2.x);
    const char4 c1 = as_type<char4>(sc2.y);
    const float4 sc_f = is ? float4(c0.y, c0.w, c1.y, c1.w) : float4(c0.x, c0.z, c1.x, c1.z);

    const uint q0 = (ql_0 & 0x0F0F0F0Fu)         | ((qh_w << 4u) & 0x30303030u);
    const uint q1 = (ql_1 & 0x0F0F0F0Fu)         | ((qh_w << 2u) & 0x30303030u);
    const uint q2 = ((ql_0 >> 4u) & 0x0F0F0F0Fu) | (qh_w & 0x30303030u);
    const uint q3 = ((ql_1 >> 4u) & 0x0F0F0F0Fu) | ((qh_w >> 2u) & 0x30303030u);

    const float4 p0 = (float4(as_type<uchar4>(q0)) - 32.0f) * x0;
    const float4 p1 = (float4(as_type<uchar4>(q1)) - 32.0f) * x1;
    const float4 p2 = (float4(as_type<uchar4>(q2)) - 32.0f) * x2;
    const float4 p3 = (float4(as_type<uchar4>(q3)) - 32.0f) * x3;
    const float4 av = float4((p0.x + p0.y) + (p0.z + p0.w),
                             (p1.x + p1.y) + (p1.z + p1.w),
                             (p2.x + p2.y) + (p2.z + p2.w),
                             (p3.x + p3.y) + (p3.z + p3.w));
    return float(d_h) * dot(sc_f, av);
}

// 8 SGs (256 th/TG), 16 cols/TG (NR=2/SG), 0 B TGSM, 0 barriers, 0 MPP.
template <int FMT>
static inline void b64_gu_m1_body(device const uchar* wg_base,
                                    device const uchar* wu_base,
                                    ulong row_bytes,
                                    device const half* x_row,
                                    device half* h_row,
                                    int ni, int no, int n0, float clamp_limit,
                                    ushort sg, ushort lane) {
    const int o0 = n0 + int(sg) * 2;
    const int o1 = o0 + 1;
    const bool v0 = (o0 < no);
    const bool v1 = (o1 < no);
    if (!v0) return;

    device const half4* x4 = reinterpret_cast<device const half4*>(x_row);
    const int nb = ni >> 8;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    if constexpr (FMT == 1) {
        const uint ix   = uint(lane & 1u);
        const uint ltid = uint(lane >> 1u);
        const uint n6   = ltid >> 3u;
        const uint l4   = ltid & 7u;
        const uint l0   = 4u * l4;
        const uint is   = l4 >> 2u;
        for (int ib = int(ix); ib < nb; ib += 2) {
            device const half4* xb = x4 + ulong(ib) * 64ul;
            const half4 x0 = xb[32u * n6 + l4];
            const half4 x1 = xb[32u * n6 + 8u + l4];
            const half4 x2 = xb[32u * n6 + 16u + l4];
            const half4 x3 = xb[32u * n6 + 24u + l4];
            {
                const ulong ro = ulong(o0) * row_bytes + ulong(ib) * 210ul;
                ag0 += b64_dot_q6k_16lane_h4(wg_base + ro, n6, l0, is, x0, x1, x2, x3);
                au0 += b64_dot_q6k_16lane_h4(wu_base + ro, n6, l0, is, x0, x1, x2, x3);
            }
            if (v1) {
                const ulong ro = ulong(o1) * row_bytes + ulong(ib) * 210ul;
                ag1 += b64_dot_q6k_16lane_h4(wg_base + ro, n6, l0, is, x0, x1, x2, x3);
                au1 += b64_dot_q6k_16lane_h4(wu_base + ro, n6, l0, is, x0, x1, x2, x3);
            }
        }
    } else {
        constexpr ulong SB_BYTES = (FMT == 2) ? 144ul : 176ul;
        const uint ltid  = uint(lane >> 2u);
        const uint ix    = uint(lane & 3u);
        const uint iq    = ltid >> 2u;
        const uint ir    = ltid & 3u;
        const uint l0    = 8u * ir;
        const uint q_off = 32u * iq + l0;
        const uint sh_h  = 2u * iq;
        for (int ib = int(ix); ib < nb; ib += 4) {
            device const half4* xb = x4 + ulong(ib) * 64ul;
            const half4 x0a = xb[16u * iq + 2u * ir],            x0b = xb[16u * iq + 2u * ir + 1u];
            const half4 x1a = xb[16u * iq + 8u + 2u * ir],       x1b = xb[16u * iq + 8u + 2u * ir + 1u];
            const half4 x2a = xb[32u + 16u * iq + 2u * ir],      x2b = xb[32u + 16u * iq + 2u * ir + 1u];
            const half4 x3a = xb[32u + 16u * iq + 8u + 2u * ir], x3b = xb[32u + 16u * iq + 8u + 2u * ir + 1u];
            const half4 s0h = x0a + x0b, s1h = x1a + x1b, s2h = x2a + x2b, s3h = x3a + x3b;
            const float4 sy_f = float4(
                float(s0h.x + s0h.y) + float(s0h.z + s0h.w),
                float(s1h.x + s1h.y) + float(s1h.z + s1h.w),
                float(s2h.x + s2h.y) + float(s2h.z + s2h.w),
                float(s3h.x + s3h.y) + float(s3h.z + s3h.w));
            {
                const ulong ro = ulong(o0) * row_bytes + ulong(ib) * SB_BYTES;
                ag0 += b64_dot_k45_8lane_h4<FMT>(wg_base + ro, iq, l0, q_off, sh_h, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, sy_f);
                au0 += b64_dot_k45_8lane_h4<FMT>(wu_base + ro, iq, l0, q_off, sh_h, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, sy_f);
            }
            if (v1) {
                const ulong ro = ulong(o1) * row_bytes + ulong(ib) * SB_BYTES;
                ag1 += b64_dot_k45_8lane_h4<FMT>(wg_base + ro, iq, l0, q_off, sh_h, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, sy_f);
                au1 += b64_dot_k45_8lane_h4<FMT>(wu_base + ro, iq, l0, q_off, sh_h, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, sy_f);
            }
        }
    }
    const float g0 = simd_sum(ag0), u0 = simd_sum(au0);
    const float g1 = simd_sum(ag1), u1 = simd_sum(au1);
    if (lane == 0u) {
        h_row[ulong(o0)] = b64_swiglu_h(g0, u0, clamp_limit);
        if (v1) h_row[ulong(o1)] = b64_swiglu_h(g1, u1, clamp_limit);
    }
}

// NW=1 (2 SGs = 64 th/TG), 16 cols/TG (2 passes x NR=4/SG), 0 B TGSM, 0 barriers, 0 MPP.
template <int FMT>
static inline void b64_dn_m1_body(device const uchar* w_base,
                                    ulong row_bytes,
                                    device const half* h_row,
                                    device float* y_row,
                                    int ni, int no, int n0,
                                    ushort sg, ushort lane) {
    const int sg_base = n0 + int(sg) * 8;
    if (sg_base >= no) return;
    device const half4* h4 = reinterpret_cast<device const half4*>(h_row);
    const int nb = ni >> 8;
    const uint ix = uint(lane & 1u);
    const uint ltid = uint(lane >> 1u);

#pragma clang loop unroll(full)
    for (int pass = 0; pass < 2; ++pass) {
        const int o0 = sg_base + pass * 4;
        if (o0 >= no) break;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int ib = int(ix); ib < nb; ib += 2) {
            device const half4* hb = h4 + ulong(ib) * 64ul;
            if constexpr (FMT == 1) {
                const uint n6 = ltid >> 3u;
                const uint l4 = ltid & 7u;
                const uint l0 = 4u * l4;
                const uint is = l4 >> 2u;
                const half4 x0 = hb[32u * n6 + l4];
                const half4 x1 = hb[32u * n6 + 8u + l4];
                const half4 x2 = hb[32u * n6 + 16u + l4];
                const half4 x3 = hb[32u * n6 + 24u + l4];
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                    const int o = o0 + r;
                    if (o < no) {
                        device const uchar* bl = w_base + ulong(o) * row_bytes + ulong(ib) * 210ul;
                        acc[r] += b64_dot_q6k_16lane_h4(bl, n6, l0, is, x0, x1, x2, x3);
                    }
                }
            } else {
                constexpr ulong SB_BYTES = (FMT == 2) ? 144ul : 176ul;
                constexpr uint QS_OFF = (FMT == 2) ? 16u : 48u;
                const uint iq = ltid >> 3u;
                const uint ir = ltid & 7u;
                const uint l0 = 4u * ir;
                const uint q_off = 32u * iq + l0;
                const uint sh_h = 2u * iq;
                const half4 x0 = hb[16u * iq + ir];
                const half4 x1 = hb[16u * iq + 8u + ir];
                const half4 x2 = hb[32u + 16u * iq + ir];
                const half4 x3 = hb[32u + 16u * iq + 8u + ir];
                const float4 sy_f = float4(
                    float(x0.x + x0.y) + float(x0.z + x0.w),
                    float(x1.x + x1.y) + float(x1.z + x1.w),
                    float(x2.x + x2.y) + float(x2.z + x2.w),
                    float(x3.x + x3.y) + float(x3.z + x3.w));
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                    const int o = o0 + r;
                    if (o < no) {
                        device const uchar* bl = w_base + ulong(o) * row_bytes + ulong(ib) * SB_BYTES;
                        uint sc_u, mn_u;
                        b64_unpack_k45_iq_u(bl, iq, sc_u, mn_u);
                        const uint q1w = *reinterpret_cast<device const uint*>(bl + QS_OFF + q_off);
                        const uint q2w = *reinterpret_cast<device const uint*>(bl + QS_OFF + q_off + 64u);
                        float4 av;
                        if constexpr (FMT == 2) {
                            // Q5_K (0..31, <= 62*|x|) overflows half at |x|>=1057, so FMT == 3 uses FP32.
                            const half4 p0 = half4(as_type<uchar4>(q1w & 0x0F0F0F0Fu)) * x0;
                            const half4 p1 = half4(as_type<uchar4>((q1w >> 4u) & 0x0F0F0F0Fu)) * x1;
                            const half4 p2 = half4(as_type<uchar4>(q2w & 0x0F0F0F0Fu)) * x2;
                            const half4 p3 = half4(as_type<uchar4>((q2w >> 4u) & 0x0F0F0F0Fu)) * x3;
                            av = float4(
                                float(p0.x + p0.y) + float(p0.z + p0.w),
                                float(p1.x + p1.y) + float(p1.z + p1.w),
                                float(p2.x + p2.y) + float(p2.z + p2.w),
                                float(p3.x + p3.y) + float(p3.z + p3.w));
                        } else {
                            const uint hw = (*reinterpret_cast<device const uint*>(bl + 16u + l0)) >> sh_h;
                            const float4 p0 = float4(as_type<uchar4>((q1w & 0x0F0F0F0Fu)         | ((hw << 4u) & 0x10101010u))) * float4(x0);
                            const float4 p1 = float4(as_type<uchar4>(((q1w >> 4u) & 0x0F0F0F0Fu) | ((hw << 3u) & 0x10101010u))) * float4(x1);
                            const float4 p2 = float4(as_type<uchar4>((q2w & 0x0F0F0F0Fu)         | (hw & 0x10101010u))) * float4(x2);
                            const float4 p3 = float4(as_type<uchar4>(((q2w >> 4u) & 0x0F0F0F0Fu) | ((hw >> 1u) & 0x10101010u))) * float4(x3);
                            av = float4(
                                (p0.x + p0.y) + (p0.z + p0.w),
                                (p1.x + p1.y) + (p1.z + p1.w),
                                (p2.x + p2.y) + (p2.z + p2.w),
                                (p3.x + p3.y) + (p3.z + p3.w));
                        }
                        const float d_f  = float(*reinterpret_cast<device const half*>(bl));
                        const float dm_f = float(*reinterpret_cast<device const half*>(bl + 2u));
                        acc[r] += d_f * dot(float4(as_type<uchar4>(sc_u)), av) - dm_f * dot(float4(as_type<uchar4>(mn_u)), sy_f);
                    }
                }
            }
        }
        float4 out_f;
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) out_f[r] = simd_sum(acc[r]);
        if (lane == 0u) {
            if (((no & 3) == 0) && (o0 + 3 < no)) {
                *reinterpret_cast<device float4*>(y_row + ulong(o0)) = out_f;
            } else {
                for (int r = 0; r < 4; ++r) {
                    if (o0 + r < no) y_row[ulong(o0 + r)] = out_f[r];
                }
            }
        }
    }
}

// NW=1 (2 SGs = 64 th/TG), 16 cols/TG (1 x 8-row TileQ6K_N8 stripe/SG), 0 B TGSM, 0 barriers, 0 MPP.
static inline void b64_dn_m1_n8_body(device const uchar* w_base,
                                       device const half* h_ptr,
                                       device float* y_slot,
                                       int ni, int no, int n0,
                                       ushort sg, ushort lane) {
    const int stripe_row0 = n0 + int(sg) * 8;
    if (stripe_row0 >= no) return;
    device float* y_row = y_slot + ulong(stripe_row0);
    device const half4* h4 = reinterpret_cast<device const half4*>(h_ptr);
    const int nb = ni >> 8;

    const uint ix   = uint(lane) >> 4u;
    const uint ltid = uint(lane) & 15u;
    const uint n6   = ltid >> 3u;
    const uint l4   = ltid & 7u;
    const uint is   = l4 >> 2u;
    const uint q    = l4 & 3u;

    float acc[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

    if (stripe_row0 + 8 <= (no & ~7)) {
        device const uchar* tile = w_base + (ulong(stripe_row0 >> 3) * ulong(nb) + ulong(ix)) * 1680ul;
        for (int sb = int(ix); sb < nb; sb += 2) {
            device const half4* xb = h4 + ulong(sb) * 64ul + ulong(32u * n6);
            const float4 x0 = float4(xb[      l4]);
            const float4 x1 = float4(xb[ 8u + l4]);
            const float4 x2 = float4(xb[16u + l4]);
            const float4 x3 = float4(xb[24u + l4]);
            device const half* d_tile = reinterpret_cast<device const half*>(tile + 1664ul);
#pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                device const uint4* body = reinterpret_cast<device const uint4*>(tile + ulong(r) * 208ul);
                acc[r] += b64_dot_q6k_n8_16lane(body, d_tile[r], n6, is, q, x0, x1, x2, x3);
            }
            tile += 3360ul;
        }
    } else {
        for (int r = 0; r < 8; ++r) {
            if (stripe_row0 + r < no) {
                device const uchar* bp = nullptr;
                device const uchar* dp = nullptr;
                ulong bs = 0ul, ds = 0ul;
                b64_q6_n8_row_setup(w_base, stripe_row0 + r, no, nb, int(ix), bp, bs, dp, ds);
                for (int sb = int(ix); sb < nb; sb += 2) {
                    device const half4* xb = h4 + ulong(sb) * 64ul + ulong(32u * n6);
                    const float4 x0 = float4(xb[      l4]);
                    const float4 x1 = float4(xb[ 8u + l4]);
                    const float4 x2 = float4(xb[16u + l4]);
                    const float4 x3 = float4(xb[24u + l4]);
                    const half d_h = *reinterpret_cast<device const half*>(dp);
                    acc[r] += b64_dot_q6k_n8_16lane(reinterpret_cast<device const uint4*>(bp),
                                                      d_h, n6, is, q, x0, x1, x2, x3);
                    bp += bs * 2ul;
                    dp += ds * 2ul;
                }
            }
        }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
        const float tot = simd_sum(acc[r]);
        if (lane == 0u && stripe_row0 + r < no) y_row[r] = tot;
    }
}

// ---- Pure MPP Dual-Accumulator TM=32 Helper Bodies ----

#define B64_NOP_STEP(K0) ((void)0)

// Shared Q4_K / Q5_K / Q6_K superblock decode + MMA loop (fast half_cap==8 hoisted-scale path + fallback).
// Parameterized by PRE_STEP(k0) (optional X prefetch before weight decode) and POST_STEP(k0) (1-acc or dual-acc MMA).
#define B64_MPP_Q6_STEP(N6, QD, QL0A, QL0B, QL1A, QL1B, DS0A, DS0B, DS1A, DS1B, PRE_STEP, POST_STEP) \
    do { \
        const int k0 = (sb << 8) + ((N6) << 7) + ((QD) << 5); \
        PRE_STEP(k0); \
        half4 w0a, w0b, w1a, w1b; \
        b64_decode_q6_pair<QD>(QL0A, QL0B, qh0a, qh0b, DS0A, DS0B, w0a, w0b); \
        b64_decode_q6_pair<QD>(QL1A, QL1B, qh1a, qh1b, DS1A, DS1B, w1a, w1b); \
        rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w; \
        rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
        rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w; \
        rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
        POST_STEP(k0); \
    } while (0)

#define B64_MPP_Q6_HALF(N6, PRE_STEP, POST_STEP) \
    do { \
        half4 ds0_lo = half4(0.0h), ds0_hi = half4(0.0h); \
        half4 ds1_lo = half4(0.0h), ds1_hi = half4(0.0h); \
        uint qh0a = 0u, qh0b = 0u, ql0_0a = 0u, ql0_0b = 0u, ql0_1a = 0u, ql0_1b = 0u; \
        uint qh1a = 0u, qh1b = 0u, ql1_0a = 0u, ql1_0b = 0u, ql1_1a = 0u, ql1_1b = 0u; \
        if (v0) { \
            ds0_lo = half4(as_type<char4>(b64_rd32(bl0 + 192u + 8u * uint(N6)))) * d0_h; \
            ds0_hi = half4(as_type<char4>(b64_rd32(bl0 + 196u + 8u * uint(N6)))) * d0_h; \
            qh0a   = b64_rd32(bl0 + 128u + 32u * uint(N6) + uint(l0)); \
            qh0b   = b64_rd32(bl0 + 144u + 32u * uint(N6) + uint(l0)); \
            ql0_0a = b64_rd32(bl0 + 64u * uint(N6) + uint(l0)); \
            ql0_0b = b64_rd32(bl0 + 64u * uint(N6) + 16u + uint(l0)); \
            ql0_1a = b64_rd32(bl0 + 64u * uint(N6) + 32u + uint(l0)); \
            ql0_1b = b64_rd32(bl0 + 64u * uint(N6) + 48u + uint(l0)); \
        } \
        if (v1) { \
            ds1_lo = half4(as_type<char4>(b64_rd32(bl1 + 192u + 8u * uint(N6)))) * d1_h; \
            ds1_hi = half4(as_type<char4>(b64_rd32(bl1 + 196u + 8u * uint(N6)))) * d1_h; \
            qh1a   = b64_rd32(bl1 + 128u + 32u * uint(N6) + uint(l1)); \
            qh1b   = b64_rd32(bl1 + 144u + 32u * uint(N6) + uint(l1)); \
            ql1_0a = b64_rd32(bl1 + 64u * uint(N6) + uint(l1)); \
            ql1_0b = b64_rd32(bl1 + 64u * uint(N6) + 16u + uint(l1)); \
            ql1_1a = b64_rd32(bl1 + 64u * uint(N6) + 32u + uint(l1)); \
            ql1_1b = b64_rd32(bl1 + 64u * uint(N6) + 48u + uint(l1)); \
        } \
        B64_MPP_Q6_STEP(N6, 0, ql0_0a, ql0_0b, ql1_0a, ql1_0b, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y, PRE_STEP, POST_STEP); \
        B64_MPP_Q6_STEP(N6, 1, ql0_1a, ql0_1b, ql1_1a, ql1_1b, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w, PRE_STEP, POST_STEP); \
        B64_MPP_Q6_STEP(N6, 2, ql0_0a, ql0_0b, ql1_0a, ql1_0b, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y, PRE_STEP, POST_STEP); \
        B64_MPP_Q6_STEP(N6, 3, ql0_1a, ql0_1b, ql1_1a, ql1_1b, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w, PRE_STEP, POST_STEP); \
    } while (0)

#define B64_MPP_K45_STEP(SUB, DS0, MN0, DS1, MN1, PRE_STEP, POST_STEP) \
    do { \
        const int k0 = (sb << 8) + ((SUB) << 5); \
        PRE_STEP(k0); \
        half4 w0a, w0b, w1a, w1b; \
        b64_decode_k45_pair<FMT, SUB>(ql0a, ql0b, qh0a, qh0b, DS0, MN0, w0a, w0b); \
        b64_decode_k45_pair<FMT, SUB>(ql1a, ql1b, qh1a, qh1b, DS1, MN1, w1a, w1b); \
        rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w; \
        rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
        rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w; \
        rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
        POST_STEP(k0); \
    } while (0)

#define B64_MPP_K45_C(C, SUB0, SUB1, DS0_0, MN0_0, DS1_0, MN1_0, DS0_1, MN0_1, DS1_1, MN1_1, PRE_STEP, POST_STEP) \
    do { \
        uint ql0a = 0u, ql0b = 0u, ql1a = 0u, ql1b = 0u; \
        if (v0) { \
            ql0a = *reinterpret_cast<device const uint*>(bl0 + QS_OFF + 32u * C + uint(l0)); \
            ql0b = *reinterpret_cast<device const uint*>(bl0 + QS_OFF + 16u + 32u * C + uint(l0)); \
        } \
        if (v1) { \
            ql1a = *reinterpret_cast<device const uint*>(bl1 + QS_OFF + 32u * C + uint(l1)); \
            ql1b = *reinterpret_cast<device const uint*>(bl1 + QS_OFF + 16u + 32u * C + uint(l1)); \
        } \
        B64_MPP_K45_STEP(SUB0, DS0_0, MN0_0, DS1_0, MN1_0, PRE_STEP, POST_STEP); \
        B64_MPP_K45_STEP(SUB1, DS0_1, MN0_1, DS1_1, MN1_1, PRE_STEP, POST_STEP); \
    } while (0)

#define B64_MPP_DECODE_LOOP(PRE_STEP, POST_STEP) \
    do { \
        if (half_cap == 8) { \
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0)); \
            const auto ix1 = rw.get_multidimensional_index(uint16_t(4)); \
            const int ncol0 = n0 + ix0[1], l0 = ix0[0]; \
            const int ncol1 = n0 + ix1[1], l1 = ix1[0]; \
            const bool v0 = (ncol0 < a.no); \
            const bool v1 = (ncol1 < a.no); \
            device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * a.row_bytes) : w_base; \
            device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * a.row_bytes) : w_base; \
            for (int sb = sb_start; sb < sb_end; ++sb) { \
                if constexpr (FMT == 1) { \
                    device const uchar* bl0 = wrow0 + ulong(sb) * 210ul; \
                    device const uchar* bl1 = wrow1 + ulong(sb) * 210ul; \
                    const half d0_h = v0 ? *reinterpret_cast<device const half*>(bl0 + 208u) : 0.0h; \
                    const half d1_h = v1 ? *reinterpret_cast<device const half*>(bl1 + 208u) : 0.0h; \
                    B64_MPP_Q6_HALF(0, PRE_STEP, POST_STEP); \
                    B64_MPP_Q6_HALF(1, PRE_STEP, POST_STEP); \
                } else { \
                    constexpr ulong SB_BYTES = (FMT == 2) ? 144ul : 176ul; \
                    constexpr uint QS_OFF = (FMT == 2) ? 16u : 48u; \
                    device const uchar* bl0 = wrow0 + ulong(sb) * SB_BYTES; \
                    device const uchar* bl1 = wrow1 + ulong(sb) * SB_BYTES; \
                    half4 d0_lo = half4(0.0h), d0_hi = half4(0.0h), nm0_lo = half4(0.0h), nm0_hi = half4(0.0h); \
                    half4 d1_lo = half4(0.0h), d1_hi = half4(0.0h), nm1_lo = half4(0.0h), nm1_hi = half4(0.0h); \
                    uint qh0a = 0u, qh0b = 0u, qh1a = 0u, qh1b = 0u; \
                    if (v0) { \
                        b64_unpack_k45_all_scales(bl0, d0_lo, d0_hi, nm0_lo, nm0_hi); \
                        if constexpr (FMT == 3) { \
                            qh0a = *reinterpret_cast<device const uint*>(bl0 + 16u + uint(l0)); \
                            qh0b = *reinterpret_cast<device const uint*>(bl0 + 32u + uint(l0)); \
                        } \
                    } \
                    if (v1) { \
                        b64_unpack_k45_all_scales(bl1, d1_lo, d1_hi, nm1_lo, nm1_hi); \
                        if constexpr (FMT == 3) { \
                            qh1a = *reinterpret_cast<device const uint*>(bl1 + 16u + uint(l1)); \
                            qh1b = *reinterpret_cast<device const uint*>(bl1 + 32u + uint(l1)); \
                        } \
                    } \
                    B64_MPP_K45_C(0u, 0, 1, d0_lo.x, nm0_lo.x, d1_lo.x, nm1_lo.x, d0_lo.y, nm0_lo.y, d1_lo.y, nm1_lo.y, PRE_STEP, POST_STEP); \
                    B64_MPP_K45_C(1u, 2, 3, d0_lo.z, nm0_lo.z, d1_lo.z, nm1_lo.z, d0_lo.w, nm0_lo.w, d1_lo.w, nm1_lo.w, PRE_STEP, POST_STEP); \
                    B64_MPP_K45_C(2u, 4, 5, d0_hi.x, nm0_hi.x, d1_hi.x, nm1_hi.x, d0_hi.y, nm0_hi.y, d1_hi.y, nm1_hi.y, PRE_STEP, POST_STEP); \
                    B64_MPP_K45_C(3u, 6, 7, d0_hi.z, nm0_hi.z, d1_hi.z, nm1_hi.z, d0_hi.w, nm0_hi.w, d1_hi.w, nm1_hi.w, PRE_STEP, POST_STEP); \
                } \
            } \
        } else { \
            for (int k0 = (sb_start << 8); k0 < (sb_end << 8); k0 += 32) { \
                PRE_STEP(k0); \
                _Pragma("clang loop unroll(full)") \
                for (uint16_t i = 0; i < half_cap; i += 4) { \
                    const auto ix = rw.get_multidimensional_index(i); \
                    const int n_col = n0 + ix[1]; \
                    half4 w0 = half4(0.0h), w1 = half4(0.0h); \
                    if (n_col < a.no) B64DecodeW8<FMT>::run(w_base, a.row_bytes, n_col, k0 + ix[0], w0, w1); \
                    rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w; \
                    const uint16_t j2 = i + half_cap; \
                    rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w; \
                } \
                POST_STEP(k0); \
            } \
        } \
    } while (0)

// Shared TileQ6K_N8 superblock decode + MMA loop (fast 16B-aligned tile path + tail/fallback).
#define B64_MPP_Q6N8_STEP(N6, QD, QL0A, QL0B, QH0A, QH0B, QL1A, QL1B, QH1A, QH1B, DS0A, DS0B, DS1A, DS1B, POST_STEP) \
    do { \
        half4 w0a, w0b, w1a, w1b; \
        b64_decode_q6_pair_n8_f<QD>(QL0A, QL0B, QH0A, QH0B, DS0A, DS0B, w0a, w0b); \
        b64_decode_q6_pair_n8_f<QD>(QL1A, QL1B, QH1A, QH1B, DS1A, DS1B, w1a, w1b); \
        rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w; \
        rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
        rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w; \
        rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
        const int k0 = (sb << 8) + ((N6) << 7) + ((QD) << 5); \
        POST_STEP(k0); \
    } while (0)

#define B64_MPP_Q6N8_LOOP(POST_STEP) \
    do { \
        if (half_cap == 8 && (n0 + 16 <= full_rows)) { \
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0)); \
            const auto ix1 = rw.get_multidimensional_index(uint16_t(4)); \
            const int wrow0 = n0 + ix0[1]; \
            const int wrow1 = n0 + ix1[1]; \
            const uint q0 = uint(ix0[0]) >> 2u; \
            const uint q1 = uint(ix1[0]) >> 2u; \
            const uint tr0 = uint(wrow0 & 7); \
            const uint tr1 = uint(wrow1 & 7); \
            device const uchar* tile0 = w_base + (ulong(wrow0 >> 3) * ulong(nb) + ulong(sb_start)) * 1680ul; \
            device const uchar* tile1 = w_base + (ulong(wrow1 >> 3) * ulong(nb) + ulong(sb_start)) * 1680ul; \
            for (int sb = sb_start; sb < sb_end; ++sb) { \
                const float d0_f = float(*reinterpret_cast<device const half*>(tile0 + 1664ul + ulong(tr0) * 2ul)); \
                const float d1_f = float(*reinterpret_cast<device const half*>(tile1 + 1664ul + ulong(tr1) * 2ul)); \
                device const uint4* body0 = reinterpret_cast<device const uint4*>(tile0 + ulong(tr0) * 208ul); \
                device const uint4* body1 = reinterpret_cast<device const uint4*>(tile1 + ulong(tr1) * 208ul); \
                const uint4 sc0 = body0[12]; \
                const uint4 sc1 = body1[12]; \
                const uint4 qh0 = body0[8u + q0]; \
                const uint4 qh1 = body1[8u + q1]; \
                { \
                    const uint4 ql0 = body0[q0]; \
                    const uint4 ql1 = body1[q1]; \
                    const float4 ds0_lo = float4(as_type<char4>(sc0.x)) * d0_f; \
                    const float4 ds0_hi = float4(as_type<char4>(sc0.y)) * d0_f; \
                    const float4 ds1_lo = float4(as_type<char4>(sc1.x)) * d1_f; \
                    const float4 ds1_hi = float4(as_type<char4>(sc1.y)) * d1_f; \
                    B64_MPP_Q6N8_STEP(0, 0, ql0.x, ql0.y, qh0.x, qh0.y, ql1.x, ql1.y, qh1.x, qh1.y, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y, POST_STEP); \
                    B64_MPP_Q6N8_STEP(0, 1, ql0.z, ql0.w, qh0.x, qh0.y, ql1.z, ql1.w, qh1.x, qh1.y, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w, POST_STEP); \
                    B64_MPP_Q6N8_STEP(0, 2, ql0.x, ql0.y, qh0.x, qh0.y, ql1.x, ql1.y, qh1.x, qh1.y, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y, POST_STEP); \
                    B64_MPP_Q6N8_STEP(0, 3, ql0.z, ql0.w, qh0.x, qh0.y, ql1.z, ql1.w, qh1.x, qh1.y, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w, POST_STEP); \
                } \
                { \
                    const uint4 ql0 = body0[4u + q0]; \
                    const uint4 ql1 = body1[4u + q1]; \
                    const float4 ds0_lo = float4(as_type<char4>(sc0.z)) * d0_f; \
                    const float4 ds0_hi = float4(as_type<char4>(sc0.w)) * d0_f; \
                    const float4 ds1_lo = float4(as_type<char4>(sc1.z)) * d1_f; \
                    const float4 ds1_hi = float4(as_type<char4>(sc1.w)) * d1_f; \
                    B64_MPP_Q6N8_STEP(1, 0, ql0.x, ql0.y, qh0.z, qh0.w, ql1.x, ql1.y, qh1.z, qh1.w, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y, POST_STEP); \
                    B64_MPP_Q6N8_STEP(1, 1, ql0.z, ql0.w, qh0.z, qh0.w, ql1.z, ql1.w, qh1.z, qh1.w, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w, POST_STEP); \
                    B64_MPP_Q6N8_STEP(1, 2, ql0.x, ql0.y, qh0.z, qh0.w, ql1.x, ql1.y, qh1.z, qh1.w, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y, POST_STEP); \
                    B64_MPP_Q6N8_STEP(1, 3, ql0.z, ql0.w, qh0.z, qh0.w, ql1.z, ql1.w, qh1.z, qh1.w, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w, POST_STEP); \
                } \
                tile0 += 1680ul; \
                tile1 += 1680ul; \
            } \
        } else { \
            for (int sb = sb_start; sb < sb_end; ++sb) { \
                for (int n6 = 0; n6 < 2; ++n6) { \
                    for (int qd = 0; qd < 4; ++qd) { \
                        const int k0 = (sb << 8) + (n6 << 7) + (qd << 5); \
                        _Pragma("clang loop unroll(full)") \
                        for (uint16_t i = 0; i < half_cap; i += 4) { \
                            const auto ix = rw.get_multidimensional_index(i); \
                            const int col = n0 + ix[1]; \
                            half4 w0 = half4(0.0h), w1 = half4(0.0h); \
                            if (col < a.no) { \
                                device const uchar* bp = nullptr; \
                                device const uchar* dp = nullptr; \
                                ulong bs = 0ul, ds = 0ul; \
                                b64_q6_n8_row_setup(w_base, col, a.no, nb, sb, bp, bs, dp, ds); \
                                device const uint4* body = reinterpret_cast<device const uint4*>(bp); \
                                const float d_f = float(*reinterpret_cast<device const half*>(dp)); \
                                const uint q = uint(ix[0]) >> 2u; \
                                const uint4 ql = body[4u * uint(n6) + q]; \
                                const uint4 qhp = body[8u + q]; \
                                const uint4 sc = body[12]; \
                                const uint qla = (qd & 1) ? ql.z : ql.x; \
                                const uint qlb = (qd & 1) ? ql.w : ql.y; \
                                const uint qha = n6 ? qhp.z : qhp.x; \
                                const uint qhb = n6 ? qhp.w : qhp.y; \
                                const char4 sc4 = as_type<char4>(n6 ? ((qd >= 2) ? sc.w : sc.z) : ((qd >= 2) ? sc.y : sc.x)); \
                                const float dsa = float((qd & 1) ? sc4.z : sc4.x) * d_f; \
                                const float dsb = float((qd & 1) ? sc4.w : sc4.y) * d_f; \
                                const uint sl = (qd >= 2) ? 4u : 0u; \
                                const uint shh = uint(2 * qd); \
                                const uint qa = ((qla >> sl) & 0x0F0F0F0Fu) | (((qha >> shh) & 0x03030303u) << 4u); \
                                const uint qb = ((qlb >> sl) & 0x0F0F0F0Fu) | (((qhb >> shh) & 0x03030303u) << 4u); \
                                w0 = half4((float4(as_type<uchar4>(qa)) - 32.0f) * dsa); \
                                w1 = half4((float4(as_type<uchar4>(qb)) - 32.0f) * dsb); \
                            } \
                            rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w; \
                            const uint16_t j2 = i + half_cap; \
                            rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w; \
                        } \
                        POST_STEP(k0); \
                    } \
                } \
            } \
        } \
    } while (0)

template <int FMT>
static inline void b64_gu_mpp_body(constant MoeA10B64Args& a,
                                   device const int* member,
                                   device const uchar* slot_base,
                                   int s0, int m, int n0,
                                   threadgroup uint4 (*red_raw)[64],
                                   threadgroup int* s_tok,
                                   ushort sg, ushort lane) {
    constexpr int K_HALF = 4;
    const bool is_up = (int(sg) >= K_HALF);
    const int ksg = is_up ? (int(sg) - K_HALF) : int(sg);
    const int n_sb = a.ni >> 8;
    const int sb_start = (ksg * n_sb) / K_HALF;
    const int sb_end   = ((ksg + 1) * n_sb) / K_HALF;
    device const uchar* w_base = slot_base + (is_up ? a.up_off : a.w_off);
    device const half* x_base = static_cast<device const half*>(a.p[2]);
    device half* h_ptr = static_cast<device half*>(a.p[3]) + ulong(s0) * ulong(a.no);

    const int tid = int(sg) * 32 + int(lane);
    threadgroup float* red_sg = reinterpret_cast<threadgroup float*>(red_raw[sg]);
    threadgroup half*  sX_sg  = reinterpret_cast<threadgroup half*>(red_sg);

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tX_tg(
        sX_sg, dextents<int32_t, 2>(32, 16));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_init = tX_tg.slice(0, 0);

    const uint r_off = uint(lane) >> 3u;
    const uint k4    = uint(lane) & 7u;
    device const half* x_base_k4 = x_base + ulong(k4 * 4u);
    const uint16_t half_cap = rw.get_capacity() / 2;

    for (int r0 = 0; r0 < m; r0 += 32) {
        const int rm_tot = min(32, m - r0);
        if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < rm_tot) {
            s_tok[tid] = member[s0 + r0 + tid] / a.n_used;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (rm_tot > 16) {
            const int rm1 = rm_tot - 16;
            auto acc0 = op.template get_destination_cooperative_tensor<
                __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
                __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
            auto acc1 = op.template get_destination_cooperative_tensor<
                __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
                __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
            for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
                if (acc0.is_valid_element(i)) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
            }

            uint row_off0[4];
            uint row_off1[4];
            bool rvalid1[4];
#pragma clang loop unroll(full)
            for (int ri = 0; ri < 4; ++ri) {
                const int r = ri * 4 + int(r_off);
                row_off0[ri] = uint(s_tok[r]) * uint(a.ni);
                rvalid1[ri]  = (r < rm1);
                row_off1[ri] = rvalid1[ri] ? (uint(s_tok[16 + r]) * uint(a.ni)) : 0u;
            }

#define B64_GU_DUAL_MMA(K0) \
            do { \
                _Pragma("clang loop unroll(full)") \
                for (int ri = 0; ri < 4; ++ri) { \
                    const half4 xv = *reinterpret_cast<device const half4*>(x_base_k4 + ulong(row_off0[ri] + uint(K0))); \
                    reinterpret_cast<threadgroup half4*>(sX_sg + (ri * 4 + int(r_off)) * 32)[k4] = xv; \
                } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                { auto mA0 = tX_tg.slice(0, 0); op.run(mA0, rw, acc0); } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                _Pragma("clang loop unroll(full)") \
                for (int ri = 0; ri < 4; ++ri) { \
                    const half4 xv = rvalid1[ri] \
                        ? *reinterpret_cast<device const half4*>(x_base_k4 + ulong(row_off1[ri] + uint(K0))) \
                        : half4(0.0h); \
                    reinterpret_cast<threadgroup half4*>(sX_sg + (ri * 4 + int(r_off)) * 32)[k4] = xv; \
                } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                { auto mA1 = tX_tg.slice(0, 0); op.run(mA1, rw, acc1); } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
            } while (0)

            B64_MPP_DECODE_LOOP(B64_NOP_STEP, B64_GU_DUAL_MMA);
#undef B64_GU_DUAL_MMA

            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
                red_sg, dextents<int32_t, 2>(16, 16));
            acc0.store(tRed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                float g_v = reinterpret_cast<threadgroup const float*>(red_raw[0])[tid];
                float u_v = reinterpret_cast<threadgroup const float*>(red_raw[K_HALF])[tid];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_HALF; ++s) {
                    g_v += reinterpret_cast<threadgroup const float*>(red_raw[s])[tid];
                    u_v += reinterpret_cast<threadgroup const float*>(red_raw[K_HALF + s])[tid];
                }
                const int r = tid >> 4;
                const int f = tid & 15;
                if (n0 + f < a.no) {
                    h_ptr[ulong(r0 + r) * ulong(a.no) + ulong(n0 + f)] = b64_swiglu_h(g_v, u_v, a.clamp_limit);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            acc1.store(tRed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < rm1 * 16) {
                float g_v = reinterpret_cast<threadgroup const float*>(red_raw[0])[tid];
                float u_v = reinterpret_cast<threadgroup const float*>(red_raw[K_HALF])[tid];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_HALF; ++s) {
                    g_v += reinterpret_cast<threadgroup const float*>(red_raw[s])[tid];
                    u_v += reinterpret_cast<threadgroup const float*>(red_raw[K_HALF + s])[tid];
                }
                const int r = tid >> 4;
                const int f = tid & 15;
                if (n0 + f < a.no) {
                    h_ptr[ulong(r0 + 16 + r) * ulong(a.no) + ulong(n0 + f)] = b64_swiglu_h(g_v, u_v, a.clamp_limit);
                }
            }
        } else {
            auto acc0 = op.template get_destination_cooperative_tensor<
                __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
                __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
            for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
                if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
            }

            uint row_off0[4];
            bool rvalid0[4];
#pragma clang loop unroll(full)
            for (int ri = 0; ri < 4; ++ri) {
                const int r = ri * 4 + int(r_off);
                rvalid0[ri]  = (r < rm_tot);
                row_off0[ri] = rvalid0[ri] ? (uint(s_tok[r]) * uint(a.ni)) : 0u;
            }

#define B64_GU_1ACC_LOAD(K0) \
            do { \
                _Pragma("clang loop unroll(full)") \
                for (int ri = 0; ri < 4; ++ri) { \
                    const half4 xv = rvalid0[ri] \
                        ? *reinterpret_cast<device const half4*>(x_base_k4 + ulong(row_off0[ri] + uint(K0))) \
                        : half4(0.0h); \
                    reinterpret_cast<threadgroup half4*>(sX_sg + (ri * 4 + int(r_off)) * 32)[k4] = xv; \
                } \
            } while (0)

#define B64_GU_1ACC_RUN(K0) \
            do { \
                (void)(K0); \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                { auto mA = tX_tg.slice(0, 0); op.run(mA, rw, acc0); } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
            } while (0)

            B64_MPP_DECODE_LOOP(B64_GU_1ACC_LOAD, B64_GU_1ACC_RUN);
#undef B64_GU_1ACC_LOAD
#undef B64_GU_1ACC_RUN

            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
                red_sg, dextents<int32_t, 2>(16, 16));
            acc0.store(tRed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < rm_tot * 16) {
                float g_v = reinterpret_cast<threadgroup const float*>(red_raw[0])[tid];
                float u_v = reinterpret_cast<threadgroup const float*>(red_raw[K_HALF])[tid];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_HALF; ++s) {
                    g_v += reinterpret_cast<threadgroup const float*>(red_raw[s])[tid];
                    u_v += reinterpret_cast<threadgroup const float*>(red_raw[K_HALF + s])[tid];
                }
                const int r = tid >> 4;
                const int f = tid & 15;
                if (n0 + f < a.no) {
                    h_ptr[ulong(r0 + r) * ulong(a.no) + ulong(n0 + f)] = b64_swiglu_h(g_v, u_v, a.clamp_limit);
                }
            }
        }
    }
}

// NW=1 (2 SGs = 64 th/TG, 1 pair of K_SG=2), 16 cols/TG, 2 KiB red[2][256] TGSM, dual-acc TM=32 + 1-acc.
template <int FMT>
static inline void b64_dn_mpp_body(constant MoeA10B64Args& a,
                                   device const int* member,
                                   device const uchar* w_base,
                                   int s0, int m, int n0,
                                   threadgroup float (*red)[256],
                                   ushort sg, ushort lane) {
    const int ksg = int(sg);            // 0..1
    const int n_sb = a.ni >> 8;
    const int sb_start = (ksg * n_sb) / 2;
    const int sb_end   = ((ksg + 1) * n_sb) / 2;
    const int pair_tid = ksg * 32 + int(lane);

    device half* h_ptr = static_cast<device half*>(a.p[2]) + ulong(s0) * ulong(a.ni);
    device float* d_out = static_cast<device float*>(a.p[3]);

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    const uint16_t half_cap = rw.get_capacity() / 2;

    for (int r0 = 0; r0 < m; r0 += 32) {
        const int rm_tot = min(32, m - r0);
        if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);

        if (rm_tot > 16) {
            const int rm1 = rm_tot - 16;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tX0(
                h_ptr + ulong(r0) * ulong(a.ni), dextents<int32_t, 2>(a.ni, 16));
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tX1(
                h_ptr + ulong(r0 + 16) * ulong(a.ni), dextents<int32_t, 2>(a.ni, rm1));
            auto mA_init = tX0.slice(0, 0);
            auto acc0 = op.template get_destination_cooperative_tensor<
                __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
                __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
            auto acc1 = op.template get_destination_cooperative_tensor<
                __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
                __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
            for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
                if (acc0.is_valid_element(i)) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
            }

#define B64_DN_DUAL_MMA(K0) \
            do { \
                auto mA0 = tX0.slice(K0, 0); \
                auto mA1 = tX1.slice(K0, 0); \
                op.run(mA0, rw, acc0); \
                op.run(mA1, rw, acc1); \
            } while (0)

            B64_MPP_DECODE_LOOP(B64_NOP_STEP, B64_DN_DUAL_MMA);
#undef B64_DN_DUAL_MMA

            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
                red[ksg], dextents<int32_t, 2>(16, 16));
            acc0.store(tRed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int it = pair_tid; it < 256; it += 64) {
                const int r = it >> 4;
                const int f = it & 15;
                if (n0 + f < a.no) {
                    const float sum = red[0][it] + red[1][it];
                    const int slot = member[s0 + r0 + r];
                    d_out[ulong(slot) * ulong(a.no) + ulong(n0 + f)] = sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            acc1.store(tRed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int tot_el = rm1 * 16;
            for (int it = pair_tid; it < tot_el; it += 64) {
                const int r = it >> 4;
                const int f = it & 15;
                if (n0 + f < a.no) {
                    const float sum = red[0][it] + red[1][it];
                    const int slot = member[s0 + r0 + 16 + r];
                    d_out[ulong(slot) * ulong(a.no) + ulong(n0 + f)] = sum;
                }
            }
        } else {
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tX0(
                h_ptr + ulong(r0) * ulong(a.ni), dextents<int32_t, 2>(a.ni, rm_tot));
            auto mA_init = tX0.slice(0, 0);
            auto acc0 = op.template get_destination_cooperative_tensor<
                __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
                __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
            for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
                if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
            }

#define B64_DN_1ACC_MMA(K0) \
            do { \
                auto mA = tX0.slice(K0, 0); \
                op.run(mA, rw, acc0); \
            } while (0)

            B64_MPP_DECODE_LOOP(B64_NOP_STEP, B64_DN_1ACC_MMA);
#undef B64_DN_1ACC_MMA

            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
                red[ksg], dextents<int32_t, 2>(16, 16));
            acc0.store(tRed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int tot_el = rm_tot * 16;
            for (int it = pair_tid; it < tot_el; it += 64) {
                const int r = it >> 4;
                const int f = it & 15;
                if (n0 + f < a.no) {
                    const float sum = red[0][it] + red[1][it];
                    const int slot = member[s0 + r0 + r];
                    d_out[ulong(slot) * ulong(a.no) + ulong(n0 + f)] = sum;
                }
            }
        }
    }
}

// NW=1 (2 SGs = 64 th/TG, 1 pair of K_SG=2), 16 cols/TG, 2 KiB red[2][256] TGSM, TileQ6K_N8 dual-acc TM=32 + 1-acc.
static inline void b64_dn_n8_mpp_body(constant MoeA10B64Args& a,
                                      device const int* member,
                                      device const uchar* w_base,
                                      int s0, int m, int n0,
                                      threadgroup float (*red)[256],
                                      ushort sg, ushort lane) {
    const int ksg = int(sg);            // 0..1
    const int nb = a.ni >> 8;
    const int sb_start = (ksg * nb) / 2;
    const int sb_end   = ((ksg + 1) * nb) / 2;
    const int pair_tid = ksg * 32 + int(lane);
    const int full_rows = a.no & ~7;

    device half* h_ptr = static_cast<device half*>(a.p[2]) + ulong(s0) * ulong(a.ni);
    device float* d_out = static_cast<device float*>(a.p[3]);

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    const uint16_t half_cap = rw.get_capacity() / 2;

    for (int r0 = 0; r0 < m; r0 += 32) {
        const int rm_tot = min(32, m - r0);
        if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);

        if (rm_tot > 16) {
            const int rm1 = rm_tot - 16;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tX0(
                h_ptr + ulong(r0) * ulong(a.ni), dextents<int32_t, 2>(a.ni, 16));
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tX1(
                h_ptr + ulong(r0 + 16) * ulong(a.ni), dextents<int32_t, 2>(a.ni, rm1));
            auto mA_init = tX0.slice(0, 0);
            auto acc0 = op.template get_destination_cooperative_tensor<
                __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
                __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
            auto acc1 = op.template get_destination_cooperative_tensor<
                __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
                __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
            for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
                if (acc0.is_valid_element(i)) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
            }

#define B64_DN_N8_DUAL_MMA(K0) \
            do { \
                auto mA0 = tX0.slice(K0, 0); \
                auto mA1 = tX1.slice(K0, 0); \
                op.run(mA0, rw, acc0); \
                op.run(mA1, rw, acc1); \
            } while (0)

            B64_MPP_Q6N8_LOOP(B64_DN_N8_DUAL_MMA);
#undef B64_DN_N8_DUAL_MMA

            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
                red[ksg], dextents<int32_t, 2>(16, 16));
            acc0.store(tRed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int it = pair_tid; it < 256; it += 64) {
                const int r = it >> 4;
                const int f = it & 15;
                if (n0 + f < a.no) {
                    const float sum = red[0][it] + red[1][it];
                    const int slot = member[s0 + r0 + r];
                    d_out[ulong(slot) * ulong(a.no) + ulong(n0 + f)] = sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            acc1.store(tRed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int tot_el = rm1 * 16;
            for (int it = pair_tid; it < tot_el; it += 64) {
                const int r = it >> 4;
                const int f = it & 15;
                if (n0 + f < a.no) {
                    const float sum = red[0][it] + red[1][it];
                    const int slot = member[s0 + r0 + 16 + r];
                    d_out[ulong(slot) * ulong(a.no) + ulong(n0 + f)] = sum;
                }
            }
        } else {
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tX0(
                h_ptr + ulong(r0) * ulong(a.ni), dextents<int32_t, 2>(a.ni, rm_tot));
            auto mA_init = tX0.slice(0, 0);
            auto acc0 = op.template get_destination_cooperative_tensor<
                __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
                __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
            for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
                if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
            }

#define B64_DN_N8_1ACC_MMA(K0) \
            do { \
                auto mA = tX0.slice(K0, 0); \
                op.run(mA, rw, acc0); \
            } while (0)

            B64_MPP_Q6N8_LOOP(B64_DN_N8_1ACC_MMA);
#undef B64_DN_N8_1ACC_MMA

            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
                red[ksg], dextents<int32_t, 2>(16, 16));
            acc0.store(tRed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int tot_el = rm_tot * 16;
            for (int it = pair_tid; it < tot_el; it += 64) {
                const int r = it >> 4;
                const int f = it & 15;
                if (n0 + f < a.no) {
                    const float sum = red[0][it] + red[1][it];
                    const int slot = member[s0 + r0 + r];
                    d_out[ulong(slot) * ulong(a.no) + ulong(n0 + f)] = sum;
                }
            }
        }
    }
}

#undef B64_MPP_Q6N8_LOOP
#undef B64_MPP_Q6N8_STEP
#undef B64_MPP_DECODE_LOOP
#undef B64_MPP_K45_C
#undef B64_MPP_K45_STEP
#undef B64_MPP_Q6_HALF
#undef B64_MPP_Q6_STEP
#undef B64_NOP_STEP

// ====================================================================================================================
// 1. UNIFIED SINGLE-PSO b64 KERNELS (n in [32, 64]):
// inline m==1 native half4 dot, m>=2 dual-accumulator TM=32 COOP_K4 matmul2d<16,16,32>, NW=1 DN (16 cols/TG, 64 th).
// ====================================================================================================================

template <int FMT>
kernel void poly_a10_moe_b64_gu(constant MoeA10B64Args& a [[buffer(0)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    device const int* grp_raw = static_cast<device const int*>(a.p[1]);
    const int ng = grp_raw[0];
    const int g = int(tg.y);
    if (g >= ng) return;
    device const int* expert_id = grp_raw + 1;
    device const int* start     = grp_raw + 513;
    device const int* member    = grp_raw + 1026;

    const int s0 = start[g];
    const int m  = start[g + 1] - s0;
    if (m <= 0) return;
    const int eid = expert_id[g];
    if (eid < 0) return;
    const int n0 = int(tg.x) * 16;
    if (n0 >= a.no) return;

    device const uchar* slot_base = static_cast<device const uchar* device const*>(a.p[0])[eid];
    if (m == 1) {
        device const half* x_row = static_cast<device const half*>(a.p[2]) +
                                   ulong(member[s0] / a.n_used) * ulong(a.ni);
        device half* h_row = static_cast<device half*>(a.p[3]) + ulong(s0) * ulong(a.no);
        b64_gu_m1_body<FMT>(slot_base + a.w_off, slot_base + a.up_off, a.row_bytes,
                              x_row, h_row, a.ni, a.no, n0, a.clamp_limit, sg, lane);
        return;
    }

    threadgroup uint4 red_raw[8][64];
    threadgroup int s_tok[32];
    b64_gu_mpp_body<FMT>(a, member, slot_base, s0, m, n0, red_raw, s_tok, sg, lane);
}

template <int FMT>
kernel void poly_a10_moe_b64_dn(constant MoeA10B64Args& a [[buffer(0)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    device const int* grp_raw = static_cast<device const int*>(a.p[1]);
    const int ng = grp_raw[0];
    const int g = int(tg.y);
    if (g >= ng) return;
    device const int* expert_id = grp_raw + 1;
    device const int* start     = grp_raw + 513;
    device const int* member    = grp_raw + 1026;

    const int s0 = start[g];
    const int m  = start[g + 1] - s0;
    if (m <= 0) return;
    const int eid = expert_id[g];
    if (eid < 0) return;
    const int n0 = int(tg.x) * 16;
    if (n0 >= a.no) return;

    device const uchar* w_base = static_cast<device const uchar* device const*>(a.p[0])[eid] + a.w_off;
    if (m == 1) {
        device const half* h_row = static_cast<device const half*>(a.p[2]) + ulong(s0) * ulong(a.ni);
        device float* y_row = static_cast<device float*>(a.p[3]) + ulong(member[s0]) * ulong(a.no);
        b64_dn_m1_body<FMT>(w_base, a.row_bytes, h_row, y_row, a.ni, a.no, n0, sg, lane);
        return;
    }

    threadgroup float red[2][256];      // 2 KiB TGSM
    b64_dn_mpp_body<FMT>(a, member, w_base, s0, m, n0, red, sg, lane);
}

kernel void poly_a10_moe_b64_dn_n8_q6_K(constant MoeA10B64Args& a [[buffer(0)]],
                                        uint2 tg [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    device const int* grp_raw = static_cast<device const int*>(a.p[1]);
    const int ng = grp_raw[0];
    const int g = int(tg.y);
    if (g >= ng) return;
    device const int* expert_id = grp_raw + 1;
    device const int* start     = grp_raw + 513;
    device const int* member    = grp_raw + 1026;

    const int s0 = start[g];
    const int m  = start[g + 1] - s0;
    if (m <= 0) return;
    const int eid = expert_id[g];
    if (eid < 0) return;
    const int n0 = int(tg.x) * 16;
    if (n0 >= a.no) return;

    device const uchar* w_base = static_cast<device const uchar* device const*>(a.p[0])[eid] + a.w_off;
    if (m == 1) {
        device const half* h_ptr = static_cast<device const half*>(a.p[2]) + ulong(s0) * ulong(a.ni);
        device float* y_slot = static_cast<device float*>(a.p[3]) + ulong(member[s0]) * ulong(a.no);
        b64_dn_m1_n8_body(w_base, h_ptr, y_slot, a.ni, a.no, n0, sg, lane);
        return;
    }

    threadgroup float red[2][256];      // 2 KiB TGSM
    b64_dn_n8_mpp_body(a, member, w_base, s0, m, n0, red, sg, lane);
}

// ====================================================================================================================
// 1b. OPT-IN m==2 PURE-SIMT FAST-PATH VARIANTS (STRATA_METAL_MOE_A10_B64_M2_SIMT=1, default 0):
// Separate [[host_name]] PSOs so default kernels stay byte-identical. Pure FP32 intermediates inside m==2.
// ====================================================================================================================

static inline float b64_sum16(float v) {
    v += simd_shuffle_xor(v, ushort(8));
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(1));
    return v;
}

static inline float simt_dot_q6_n8_u16_f(uint4 ql, uint4 qhp, uint4 sc4, half d_h,
                                         uint n6, uint q, device const half4* xb) {
    const uint qha = n6 ? qhp.z : qhp.x;
    const uint qhb = n6 ? qhp.w : qhp.y;
    const char4 c0 = as_type<char4>(n6 ? sc4.z : sc4.x);
    const char4 c1 = as_type<char4>(n6 ? sc4.w : sc4.y);
    float tot = 0.0f;
    {
        const float4 p0 = (float4(as_type<uchar4>((ql.x & 0x0F0F0F0Fu) | ((qha << 4u) & 0x30303030u))) - 32.0f) * float4(xb[q]);
        const float4 p1 = (float4(as_type<uchar4>((ql.y & 0x0F0F0F0Fu) | ((qhb << 4u) & 0x30303030u))) - 32.0f) * float4(xb[4u + q]);
        tot = fma(float(c0.x), (p0.x + p0.y) + (p0.z + p0.w), tot);
        tot = fma(float(c0.y), (p1.x + p1.y) + (p1.z + p1.w), tot);
    }
    {
        const float4 p0 = (float4(as_type<uchar4>((ql.z & 0x0F0F0F0Fu) | ((qha << 2u) & 0x30303030u))) - 32.0f) * float4(xb[8u + q]);
        const float4 p1 = (float4(as_type<uchar4>((ql.w & 0x0F0F0F0Fu) | ((qhb << 2u) & 0x30303030u))) - 32.0f) * float4(xb[12u + q]);
        tot = fma(float(c0.z), (p0.x + p0.y) + (p0.z + p0.w), tot);
        tot = fma(float(c0.w), (p1.x + p1.y) + (p1.z + p1.w), tot);
    }
    {
        const float4 p0 = (float4(as_type<uchar4>(((ql.x >> 4u) & 0x0F0F0F0Fu) | (qha & 0x30303030u))) - 32.0f) * float4(xb[16u + q]);
        const float4 p1 = (float4(as_type<uchar4>(((ql.y >> 4u) & 0x0F0F0F0Fu) | (qhb & 0x30303030u))) - 32.0f) * float4(xb[20u + q]);
        tot = fma(float(c1.x), (p0.x + p0.y) + (p0.z + p0.w), tot);
        tot = fma(float(c1.y), (p1.x + p1.y) + (p1.z + p1.w), tot);
    }
    {
        const float4 p0 = (float4(as_type<uchar4>(((ql.z >> 4u) & 0x0F0F0F0Fu) | ((qha >> 2u) & 0x30303030u))) - 32.0f) * float4(xb[24u + q]);
        const float4 p1 = (float4(as_type<uchar4>(((ql.w >> 4u) & 0x0F0F0F0Fu) | ((qhb >> 2u) & 0x30303030u))) - 32.0f) * float4(xb[28u + q]);
        tot = fma(float(c1.z), (p0.x + p0.y) + (p0.z + p0.w), tot);
        tot = fma(float(c1.w), (p1.x + p1.y) + (p1.z + p1.w), tot);
    }
    return float(d_h) * tot;
}

template <int FMT>
static inline float simt_dot_k45_u8_f(uint2 q1w, uint2 q2w, uint2 hw, float4 sc_f, float4 mn_f,
                                      float d_f, float dm_f,
                                      float4 x0a, float4 x0b, float4 x1a, float4 x1b,
                                      float4 x2a, float4 x2b, float4 x3a, float4 x3b,
                                      float4 sy_f) {
    (void)hw;
    float4 p0, p1, p2, p3;
    if constexpr (FMT == 2) {
        p0 = fma(float4(as_type<uchar4>(q1w.y & 0x0F0F0F0Fu)), x0b,
                 float4(as_type<uchar4>(q1w.x & 0x0F0F0F0Fu)) * x0a);
        p1 = fma(float4(as_type<uchar4>((q1w.y >> 4u) & 0x0F0F0F0Fu)), x1b,
                 float4(as_type<uchar4>((q1w.x >> 4u) & 0x0F0F0F0Fu)) * x1a);
        p2 = fma(float4(as_type<uchar4>(q2w.y & 0x0F0F0F0Fu)), x2b,
                 float4(as_type<uchar4>(q2w.x & 0x0F0F0F0Fu)) * x2a);
        p3 = fma(float4(as_type<uchar4>((q2w.y >> 4u) & 0x0F0F0F0Fu)), x3b,
                 float4(as_type<uchar4>((q2w.x >> 4u) & 0x0F0F0F0Fu)) * x3a);
    } else {
        p0 = fma(float4(as_type<uchar4>((q1w.y & 0x0F0F0F0Fu)         | ((hw.y << 4u) & 0x10101010u))), x0b,
                 float4(as_type<uchar4>((q1w.x & 0x0F0F0F0Fu)         | ((hw.x << 4u) & 0x10101010u))) * x0a);
        p1 = fma(float4(as_type<uchar4>(((q1w.y >> 4u) & 0x0F0F0F0Fu) | ((hw.y << 3u) & 0x10101010u))), x1b,
                 float4(as_type<uchar4>(((q1w.x >> 4u) & 0x0F0F0F0Fu) | ((hw.x << 3u) & 0x10101010u))) * x1a);
        p2 = fma(float4(as_type<uchar4>((q2w.y & 0x0F0F0F0Fu)         | (hw.y & 0x10101010u))), x2b,
                 float4(as_type<uchar4>((q2w.x & 0x0F0F0F0Fu)         | (hw.x & 0x10101010u))) * x2a);
        p3 = fma(float4(as_type<uchar4>(((q2w.y >> 4u) & 0x0F0F0F0Fu) | ((hw.y >> 1u) & 0x10101010u))), x3b,
                 float4(as_type<uchar4>(((q2w.x >> 4u) & 0x0F0F0F0Fu) | ((hw.x >> 1u) & 0x10101010u))) * x3a);
    }
    const float4 av = float4((p0.x + p0.y) + (p0.z + p0.w),
                             (p1.x + p1.y) + (p1.z + p1.w),
                             (p2.x + p2.y) + (p2.z + p2.w),
                             (p3.x + p3.y) + (p3.z + p3.w));
    return d_f * dot(sc_f, av) - dm_f * dot(mn_f, sy_f);
}

template <int FMT>
static inline void simt_gu_m2_body(device const uchar* wg_base, device const uchar* wu_base,
                                   ulong row_bytes, device const half* x_base, device half* h_ptr,
                                   device const int* member, int s0, int ni, int no, int n0,
                                   int n_used, float clamp_limit, ushort sg, ushort lane) {
    const int o0 = n0 + int(sg) * 2, o1 = o0 + 1;
    if (o0 >= no) return;
    const bool v1 = (o1 < no);
    const int nb = ni >> 8;
    constexpr ulong SB_BYTES = (FMT == 2) ? 144ul : 176ul;
    constexpr uint QS_OFF = (FMT == 2) ? 16u : 48u;
    const uint ltid = uint(lane >> 2u), ix = uint(lane & 3u);
    const uint iq = ltid >> 2u, ir = ltid & 3u;
    const uint l0 = 8u * ir, q_off = 32u * iq + l0, sh_h = 2u * iq;
    const ulong xoff0 = ulong(member[s0] / n_used) * ulong(ni);
    const ulong xoff1 = ulong(member[s0 + 1] / n_used) * ulong(ni);
    float ag0_0 = 0.0f, ag0_1 = 0.0f, au0_0 = 0.0f, au0_1 = 0.0f;
    float ag1_0 = 0.0f, ag1_1 = 0.0f, au1_0 = 0.0f, au1_1 = 0.0f;

    for (int ib = int(ix); ib < nb; ib += 4) {
        device const half4* xb0 = reinterpret_cast<device const half4*>(x_base + xoff0) + ulong(ib) * 64ul;
        device const half4* xb1 = reinterpret_cast<device const half4*>(x_base + xoff1) + ulong(ib) * 64ul;
        const float4 t0_0a = float4(xb0[16u * iq + 2u * ir]),            t0_0b = float4(xb0[16u * iq + 2u * ir + 1u]);
        const float4 t0_1a = float4(xb0[16u * iq + 8u + 2u * ir]),       t0_1b = float4(xb0[16u * iq + 8u + 2u * ir + 1u]);
        const float4 t0_2a = float4(xb0[32u + 16u * iq + 2u * ir]),      t0_2b = float4(xb0[32u + 16u * iq + 2u * ir + 1u]);
        const float4 t0_3a = float4(xb0[32u + 16u * iq + 8u + 2u * ir]), t0_3b = float4(xb0[32u + 16u * iq + 8u + 2u * ir + 1u]);
        const float4 s00 = t0_0a+t0_0b, s01 = t0_1a+t0_1b, s02 = t0_2a+t0_2b, s03 = t0_3a+t0_3b;
        const float4 sy0 = float4((s00.x+s00.y)+(s00.z+s00.w), (s01.x+s01.y)+(s01.z+s01.w),
                                  (s02.x+s02.y)+(s02.z+s02.w), (s03.x+s03.y)+(s03.z+s03.w));

        const float4 t1_0a = float4(xb1[16u * iq + 2u * ir]),            t1_0b = float4(xb1[16u * iq + 2u * ir + 1u]);
        const float4 t1_1a = float4(xb1[16u * iq + 8u + 2u * ir]),       t1_1b = float4(xb1[16u * iq + 8u + 2u * ir + 1u]);
        const float4 t1_2a = float4(xb1[32u + 16u * iq + 2u * ir]),      t1_2b = float4(xb1[32u + 16u * iq + 2u * ir + 1u]);
        const float4 t1_3a = float4(xb1[32u + 16u * iq + 8u + 2u * ir]), t1_3b = float4(xb1[32u + 16u * iq + 8u + 2u * ir + 1u]);
        const float4 s10 = t1_0a+t1_0b, s11 = t1_1a+t1_1b, s12 = t1_2a+t1_2b, s13 = t1_3a+t1_3b;
        const float4 sy1 = float4((s10.x+s10.y)+(s10.z+s10.w), (s11.x+s11.y)+(s11.z+s11.w),
                                  (s12.x+s12.y)+(s12.z+s12.w), (s13.x+s13.y)+(s13.z+s13.w));

        {
            const ulong ro = ulong(o0) * row_bytes + ulong(ib) * SB_BYTES;
            device const uchar* bg = wg_base + ro, *bu = wu_base + ro;
            uint gsc, gmn, usc, umn;
            b64_unpack_k45_iq_u(bg, iq, gsc, gmn);
            b64_unpack_k45_iq_u(bu, iq, usc, umn);
            const uint2 gq1 = *reinterpret_cast<device const uint2*>(bg + QS_OFF + q_off);
            const uint2 gq2 = *reinterpret_cast<device const uint2*>(bg + QS_OFF + q_off + 64u);
            const uint2 uq1 = *reinterpret_cast<device const uint2*>(bu + QS_OFF + q_off);
            const uint2 uq2 = *reinterpret_cast<device const uint2*>(bu + QS_OFF + q_off + 64u);
            uint2 gh = uint2(0u), uh = uint2(0u);
            if constexpr (FMT == 3) {
                gh = (*reinterpret_cast<device const uint2*>(bg + 16u + l0)) >> sh_h;
                uh = (*reinterpret_cast<device const uint2*>(bu + 16u + l0)) >> sh_h;
            }
            const float gd = float(*reinterpret_cast<device const half*>(bg)), gm = float(*reinterpret_cast<device const half*>(bg + 2u));
            const float ud = float(*reinterpret_cast<device const half*>(bu)), um = float(*reinterpret_cast<device const half*>(bu + 2u));
            const float4 gscf = float4(as_type<uchar4>(gsc)), gmnf = float4(as_type<uchar4>(gmn));
            const float4 uscf = float4(as_type<uchar4>(usc)), umnf = float4(as_type<uchar4>(umn));
            ag0_0 += simt_dot_k45_u8_f<FMT>(gq1, gq2, gh, gscf, gmnf, gd, gm, t0_0a, t0_0b, t0_1a, t0_1b, t0_2a, t0_2b, t0_3a, t0_3b, sy0);
            ag0_1 += simt_dot_k45_u8_f<FMT>(gq1, gq2, gh, gscf, gmnf, gd, gm, t1_0a, t1_0b, t1_1a, t1_1b, t1_2a, t1_2b, t1_3a, t1_3b, sy1);
            au0_0 += simt_dot_k45_u8_f<FMT>(uq1, uq2, uh, uscf, umnf, ud, um, t0_0a, t0_0b, t0_1a, t0_1b, t0_2a, t0_2b, t0_3a, t0_3b, sy0);
            au0_1 += simt_dot_k45_u8_f<FMT>(uq1, uq2, uh, uscf, umnf, ud, um, t1_0a, t1_0b, t1_1a, t1_1b, t1_2a, t1_2b, t1_3a, t1_3b, sy1);
        }
        if (v1) {
            const ulong ro = ulong(o1) * row_bytes + ulong(ib) * SB_BYTES;
            device const uchar* bg = wg_base + ro, *bu = wu_base + ro;
            uint gsc, gmn, usc, umn;
            b64_unpack_k45_iq_u(bg, iq, gsc, gmn);
            b64_unpack_k45_iq_u(bu, iq, usc, umn);
            const uint2 gq1 = *reinterpret_cast<device const uint2*>(bg + QS_OFF + q_off);
            const uint2 gq2 = *reinterpret_cast<device const uint2*>(bg + QS_OFF + q_off + 64u);
            const uint2 uq1 = *reinterpret_cast<device const uint2*>(bu + QS_OFF + q_off);
            const uint2 uq2 = *reinterpret_cast<device const uint2*>(bu + QS_OFF + q_off + 64u);
            uint2 gh = uint2(0u), uh = uint2(0u);
            if constexpr (FMT == 3) {
                gh = (*reinterpret_cast<device const uint2*>(bg + 16u + l0)) >> sh_h;
                uh = (*reinterpret_cast<device const uint2*>(bu + 16u + l0)) >> sh_h;
            }
            const float gd = float(*reinterpret_cast<device const half*>(bg)), gm = float(*reinterpret_cast<device const half*>(bg + 2u));
            const float ud = float(*reinterpret_cast<device const half*>(bu)), um = float(*reinterpret_cast<device const half*>(bu + 2u));
            const float4 gscf = float4(as_type<uchar4>(gsc)), gmnf = float4(as_type<uchar4>(gmn));
            const float4 uscf = float4(as_type<uchar4>(usc)), umnf = float4(as_type<uchar4>(umn));
            ag1_0 += simt_dot_k45_u8_f<FMT>(gq1, gq2, gh, gscf, gmnf, gd, gm, t0_0a, t0_0b, t0_1a, t0_1b, t0_2a, t0_2b, t0_3a, t0_3b, sy0);
            ag1_1 += simt_dot_k45_u8_f<FMT>(gq1, gq2, gh, gscf, gmnf, gd, gm, t1_0a, t1_0b, t1_1a, t1_1b, t1_2a, t1_2b, t1_3a, t1_3b, sy1);
            au1_0 += simt_dot_k45_u8_f<FMT>(uq1, uq2, uh, uscf, umnf, ud, um, t0_0a, t0_0b, t0_1a, t0_1b, t0_2a, t0_2b, t0_3a, t0_3b, sy0);
            au1_1 += simt_dot_k45_u8_f<FMT>(uq1, uq2, uh, uscf, umnf, ud, um, t1_0a, t1_0b, t1_1a, t1_1b, t1_2a, t1_2b, t1_3a, t1_3b, sy1);
        }
    }
    const float g00 = simd_sum(ag0_0), u00 = simd_sum(au0_0);
    const float g01 = simd_sum(ag0_1), u01 = simd_sum(au0_1);
    const float g10 = simd_sum(ag1_0), u10 = simd_sum(au1_0);
    const float g11 = simd_sum(ag1_1), u11 = simd_sum(au1_1);
    if (lane == 0u) {
        h_ptr[ulong(o0)] = b64_swiglu_h(g00, u00, clamp_limit);
        h_ptr[ulong(no) + ulong(o0)] = b64_swiglu_h(g01, u01, clamp_limit);
        if (v1) {
            h_ptr[ulong(o1)] = b64_swiglu_h(g10, u10, clamp_limit);
            h_ptr[ulong(no) + ulong(o1)] = b64_swiglu_h(g11, u11, clamp_limit);
        }
    }
}

template <int FMT>
static inline void simt_dn_k45_m2_body(device const uchar* w_base, ulong row_bytes,
                                       device const half* h_ptr, device float* d_out,
                                       device const int* member, int s0, int ni, int no, int n0,
                                       ushort sg, ushort lane) {
    const int sg_base = n0 + int(sg) * 8;
    if (sg_base >= no) return;
    constexpr ulong SB_BYTES = (FMT == 2) ? 144ul : 176ul;
    constexpr uint QS_OFF = (FMT == 2) ? 16u : 48u;
    const int nb = ni >> 8;
    const uint r_half = uint(lane) >> 4u, l16 = uint(lane) & 15u;
    const uint ix = l16 >> 3u, iq = (l16 >> 2u) & 1u, ir = l16 & 3u;
    const uint l0 = 8u * ir, q_off = 32u * iq + l0, sh_h = 2u * iq;
    const int slot0 = member[s0], slot1 = member[s0 + 1];

    for (int p = 0; p < 4; ++p) {
        const int o = sg_base + p * 2 + int(r_half);
        if (sg_base + p * 2 >= no) break;
        const bool vo = (o < no);
        float acc0 = 0.0f, acc1 = 0.0f;
        if (vo) {
            for (int ib = int(ix); ib < nb; ib += 2) {
                device const uchar* bl = w_base + ulong(o) * row_bytes + ulong(ib) * SB_BYTES;
                uint sc_u, mn_u;
                b64_unpack_k45_iq_u(bl, iq, sc_u, mn_u);
                const uint2 q1w = *reinterpret_cast<device const uint2*>(bl + QS_OFF + q_off);
                const uint2 q2w = *reinterpret_cast<device const uint2*>(bl + QS_OFF + q_off + 64u);
                uint2 hw = uint2(0u);
                if constexpr (FMT == 3) {
                    hw = (*reinterpret_cast<device const uint2*>(bl + 16u + l0)) >> sh_h;
                }
                const float d_f  = float(*reinterpret_cast<device const half*>(bl));
                const float dm_f = float(*reinterpret_cast<device const half*>(bl + 2u));
                const float4 scf = float4(as_type<uchar4>(sc_u)), mnf = float4(as_type<uchar4>(mn_u));
                {
                    device const half4* hb = reinterpret_cast<device const half4*>(h_ptr) + ulong(ib) * 64ul;
                    const float4 x0a = float4(hb[16u * iq + 2u * ir]),            x0b = float4(hb[16u * iq + 2u * ir + 1u]);
                    const float4 x1a = float4(hb[16u * iq + 8u + 2u * ir]),       x1b = float4(hb[16u * iq + 8u + 2u * ir + 1u]);
                    const float4 x2a = float4(hb[32u + 16u * iq + 2u * ir]),      x2b = float4(hb[32u + 16u * iq + 2u * ir + 1u]);
                    const float4 x3a = float4(hb[32u + 16u * iq + 8u + 2u * ir]), x3b = float4(hb[32u + 16u * iq + 8u + 2u * ir + 1u]);
                    const float4 s0v = x0a+x0b, s1v = x1a+x1b, s2v = x2a+x2b, s3v = x3a+x3b;
                    const float4 sy = float4((s0v.x+s0v.y)+(s0v.z+s0v.w), (s1v.x+s1v.y)+(s1v.z+s1v.w),
                                             (s2v.x+s2v.y)+(s2v.z+s2v.w), (s3v.x+s3v.y)+(s3v.z+s3v.w));
                    acc0 += simt_dot_k45_u8_f<FMT>(q1w, q2w, hw, scf, mnf, d_f, dm_f, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, sy);
                }
                {
                    device const half4* hb = reinterpret_cast<device const half4*>(h_ptr + ulong(ni)) + ulong(ib) * 64ul;
                    const float4 x0a = float4(hb[16u * iq + 2u * ir]),            x0b = float4(hb[16u * iq + 2u * ir + 1u]);
                    const float4 x1a = float4(hb[16u * iq + 8u + 2u * ir]),       x1b = float4(hb[16u * iq + 8u + 2u * ir + 1u]);
                    const float4 x2a = float4(hb[32u + 16u * iq + 2u * ir]),      x2b = float4(hb[32u + 16u * iq + 2u * ir + 1u]);
                    const float4 x3a = float4(hb[32u + 16u * iq + 8u + 2u * ir]), x3b = float4(hb[32u + 16u * iq + 8u + 2u * ir + 1u]);
                    const float4 s0v = x0a+x0b, s1v = x1a+x1b, s2v = x2a+x2b, s3v = x3a+x3b;
                    const float4 sy = float4((s0v.x+s0v.y)+(s0v.z+s0v.w), (s1v.x+s1v.y)+(s1v.z+s1v.w),
                                             (s2v.x+s2v.y)+(s2v.z+s2v.w), (s3v.x+s3v.y)+(s3v.z+s3v.w));
                    acc1 += simt_dot_k45_u8_f<FMT>(q1w, q2w, hw, scf, mnf, d_f, dm_f, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, sy);
                }
            }
        }
        const float t0 = b64_sum16(acc0), t1 = b64_sum16(acc1);
        if (l16 == 0u && vo) {
            d_out[ulong(slot0) * ulong(no) + ulong(o)] = t0;
            d_out[ulong(slot1) * ulong(no) + ulong(o)] = t1;
        }
    }
}

static inline void simt_dn_n8_m2_body(device const uchar* w_base, device const half* h_ptr,
                                      device float* d_out, device const int* member,
                                      int s0, int ni, int no, int n0, ushort sg, ushort lane) {
    const int sr0 = n0 + int(sg) * 8;
    if (sr0 >= no) return;
    const int nb = ni >> 8;
    const bool full_stripe = (sr0 + 8 <= (no & ~7));
    const uint r_half = uint(lane) >> 4u, l16 = uint(lane) & 15u;
    const uint ix = l16 >> 3u, n6 = (l16 >> 2u) & 1u, q = l16 & 3u;
    const int slot0 = member[s0], slot1 = member[s0 + 1];

    for (int p = 0; p < 4; ++p) {
        const int tr = p * 2 + int(r_half);
        const int col = sr0 + tr;
        const bool vo = (col < no);
        float acc0 = 0.0f, acc1 = 0.0f;
        if (full_stripe) {
            device const uchar* tile = w_base + (ulong(sr0 >> 3) * ulong(nb) + ulong(ix)) * 1680ul;
            for (int sb = int(ix); sb < nb; sb += 2) {
                device const uint4* body = reinterpret_cast<device const uint4*>(tile + ulong(tr) * 208ul);
                const half d_h = *reinterpret_cast<device const half*>(tile + 1664ul + ulong(tr) * 2ul);
                const uint4 ql = body[4u * n6 + q], qhp = body[8u + q], sc4 = body[12];
                acc0 += simt_dot_q6_n8_u16_f(ql, qhp, sc4, d_h, n6, q, reinterpret_cast<device const half4*>(h_ptr) + ulong(sb) * 64ul + ulong(32u * n6));
                acc1 += simt_dot_q6_n8_u16_f(ql, qhp, sc4, d_h, n6, q, reinterpret_cast<device const half4*>(h_ptr + ulong(ni)) + ulong(sb) * 64ul + ulong(32u * n6));
                tile += 3360ul;
            }
        } else if (vo) {
            device const uchar* bp = nullptr;
            device const uchar* dp = nullptr;
            ulong bs = 0ul, ds = 0ul;
            b64_q6_n8_row_setup(w_base, col, no, nb, int(ix), bp, bs, dp, ds);
            for (int sb = int(ix); sb < nb; sb += 2) {
                device const uint4* body = reinterpret_cast<device const uint4*>(bp);
                const half d_h = *reinterpret_cast<device const half*>(dp);
                const uint4 ql = body[4u * n6 + q], qhp = body[8u + q], sc4 = body[12];
                acc0 += simt_dot_q6_n8_u16_f(ql, qhp, sc4, d_h, n6, q, reinterpret_cast<device const half4*>(h_ptr) + ulong(sb) * 64ul + ulong(32u * n6));
                acc1 += simt_dot_q6_n8_u16_f(ql, qhp, sc4, d_h, n6, q, reinterpret_cast<device const half4*>(h_ptr + ulong(ni)) + ulong(sb) * 64ul + ulong(32u * n6));
                bp += bs * 2ul;
                dp += ds * 2ul;
            }
        }
        const float t0 = b64_sum16(acc0), t1 = b64_sum16(acc1);
        if (l16 == 0u && vo) {
            d_out[ulong(slot0) * ulong(no) + ulong(col)] = t0;
            d_out[ulong(slot1) * ulong(no) + ulong(col)] = t1;
        }
    }
}

template <int FMT>
kernel void poly_a10_moe_b64_m2simt_gu(constant MoeA10B64Args& a [[buffer(0)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    device const int* grp_raw = static_cast<device const int*>(a.p[1]);
    const int ng = grp_raw[0];
    const int g = int(tg.y);
    if (g >= ng) return;
    device const int* expert_id = grp_raw + 1;
    device const int* start     = grp_raw + 513;
    device const int* member    = grp_raw + 1026;

    const int s0 = start[g];
    const int m  = start[g + 1] - s0;
    if (m <= 0) return;
    const int eid = expert_id[g];
    if (eid < 0) return;
    const int n0 = int(tg.x) * 16;
    if (n0 >= a.no) return;

    device const uchar* slot_base = static_cast<device const uchar* device const*>(a.p[0])[eid];
    if (m == 1) {
        device const half* x_row = static_cast<device const half*>(a.p[2]) +
                                   ulong(member[s0] / a.n_used) * ulong(a.ni);
        device half* h_row = static_cast<device half*>(a.p[3]) + ulong(s0) * ulong(a.no);
        b64_gu_m1_body<FMT>(slot_base + a.w_off, slot_base + a.up_off, a.row_bytes,
                            x_row, h_row, a.ni, a.no, n0, a.clamp_limit, sg, lane);
        return;
    }
    if (m == 2) {
        device const half* x_base = static_cast<device const half*>(a.p[2]);
        device half* h_ptr = static_cast<device half*>(a.p[3]) + ulong(s0) * ulong(a.no);
        simt_gu_m2_body<FMT>(slot_base + a.w_off, slot_base + a.up_off, a.row_bytes,
                             x_base, h_ptr, member, s0, a.ni, a.no, n0, a.n_used, a.clamp_limit, sg, lane);
        return;
    }

    threadgroup uint4 red_raw[8][64];
    threadgroup int s_tok[32];
    b64_gu_mpp_body<FMT>(a, member, slot_base, s0, m, n0, red_raw, s_tok, sg, lane);
}

template <int FMT>
kernel void poly_a10_moe_b64_m2simt_dn(constant MoeA10B64Args& a [[buffer(0)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    device const int* grp_raw = static_cast<device const int*>(a.p[1]);
    const int ng = grp_raw[0];
    const int g = int(tg.y);
    if (g >= ng) return;
    device const int* expert_id = grp_raw + 1;
    device const int* start     = grp_raw + 513;
    device const int* member    = grp_raw + 1026;

    const int s0 = start[g];
    const int m  = start[g + 1] - s0;
    if (m <= 0) return;
    const int eid = expert_id[g];
    if (eid < 0) return;
    const int n0 = int(tg.x) * 16;
    if (n0 >= a.no) return;

    device const uchar* w_base = static_cast<device const uchar* device const*>(a.p[0])[eid] + a.w_off;
    if (m == 1) {
        device const half* h_row = static_cast<device const half*>(a.p[2]) + ulong(s0) * ulong(a.ni);
        device float* y_row = static_cast<device float*>(a.p[3]) + ulong(member[s0]) * ulong(a.no);
        b64_dn_m1_body<FMT>(w_base, a.row_bytes, h_row, y_row, a.ni, a.no, n0, sg, lane);
        return;
    }
    if (m == 2) {
        device const half* h_ptr = static_cast<device const half*>(a.p[2]) + ulong(s0) * ulong(a.ni);
        device float* d_out = static_cast<device float*>(a.p[3]);
        simt_dn_k45_m2_body<FMT>(w_base, a.row_bytes, h_ptr, d_out, member, s0, a.ni, a.no, n0, sg, lane);
        return;
    }

    threadgroup float red[2][256];      // 2 KiB TGSM
    b64_dn_mpp_body<FMT>(a, member, w_base, s0, m, n0, red, sg, lane);
}

kernel void poly_a10_moe_b64_dn_n8_q6_K_m2simt(constant MoeA10B64Args& a [[buffer(0)]],
                                               uint2 tg [[threadgroup_position_in_grid]],
                                               ushort sg [[simdgroup_index_in_threadgroup]],
                                               ushort lane [[thread_index_in_simdgroup]]) {
    device const int* grp_raw = static_cast<device const int*>(a.p[1]);
    const int ng = grp_raw[0];
    const int g = int(tg.y);
    if (g >= ng) return;
    device const int* expert_id = grp_raw + 1;
    device const int* start     = grp_raw + 513;
    device const int* member    = grp_raw + 1026;

    const int s0 = start[g];
    const int m  = start[g + 1] - s0;
    if (m <= 0) return;
    const int eid = expert_id[g];
    if (eid < 0) return;
    const int n0 = int(tg.x) * 16;
    if (n0 >= a.no) return;

    device const uchar* w_base = static_cast<device const uchar* device const*>(a.p[0])[eid] + a.w_off;
    if (m == 1) {
        device const half* h_ptr = static_cast<device const half*>(a.p[2]) + ulong(s0) * ulong(a.ni);
        device float* y_slot = static_cast<device float*>(a.p[3]) + ulong(member[s0]) * ulong(a.no);
        b64_dn_m1_n8_body(w_base, h_ptr, y_slot, a.ni, a.no, n0, sg, lane);
        return;
    }
    if (m == 2) {
        device const half* h_ptr = static_cast<device const half*>(a.p[2]) + ulong(s0) * ulong(a.ni);
        device float* d_out = static_cast<device float*>(a.p[3]);
        simt_dn_n8_m2_body(w_base, h_ptr, d_out, member, s0, a.ni, a.no, n0, sg, lane);
        return;
    }

    threadgroup float red[2][256];      // 2 KiB TGSM
    b64_dn_n8_mpp_body(a, member, w_base, s0, m, n0, red, sg, lane);
}

// ====================================================================================================================
// 2. BATCHED n = 32..64 UTILITY KERNELS (Pure MSL, 0 MPP - runnable on Apple9 & Apple10)
// ====================================================================================================================

kernel void poly_a10_moe_b64_group512(constant MoeA10B64Group512Args& a [[buffer(0)]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint s_cnt[512];
    threadgroup uint s_active_e[512];
    threadgroup uint s_active_c[512];
    threadgroup int  s_e2g[512];
    threadgroup int  s_gcnt[512];
    threadgroup int  s_gpos[512];
    threadgroup uint s_sg[16];

    const uint sg   = tid >> 5u;
    const uint lane = tid & 31u;

    atomic_store_explicit(&s_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const int* ids = static_cast<device const int*>(a.p[0]);
    device int* grp_raw   = static_cast<device int*>(a.p[1]);
    device int* expert_id = grp_raw + 1;
    device int* start     = grp_raw + 513;
    device int* member    = grp_raw + 1026;

    const int my_e = (int(tid) < a.count) ? ids[tid] : -1;
    const bool valid = (int(tid) < a.count) && (my_e >= 0) && (my_e < a.n_expert);
    uint rank = 0u;
    if (valid) {
        rank = atomic_fetch_add_explicit(&s_cnt[uint(my_e)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint my_ecnt = (int(tid) < a.n_expert) ? atomic_load_explicit(&s_cnt[tid], memory_order_relaxed) : 0u;
    const uint is_act = (my_ecnt > 0u) ? 1u : 0u;
    const uint act_pre = simd_prefix_exclusive_sum(is_act);
    const uint act_tot = simd_sum(is_act);
    if (lane == 0u) s_sg[sg] = act_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_act_base = 0u, ng = 0u;
#pragma clang loop unroll(full)
    for (uint s = 0u; s < 16u; ++s) {
        if (s < sg) sg_act_base += s_sg[s];
        ng += s_sg[s];
    }
    if (is_act != 0u) {
        const uint u = sg_act_base + act_pre;
        s_active_e[u] = tid;
        s_active_c[u] = my_ecnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < ng) {
        const uint my_c = s_active_c[tid];
        const uint e_id = s_active_e[tid];
        uint sorted_g = 0u;
        for (uint v = 0u; v < ng; ++v) {
            const uint vc = s_active_c[v];
            if (vc > my_c || (vc == my_c && v < tid)) ++sorted_g;
        }
        s_e2g[e_id] = int(sorted_g);
        s_gcnt[sorted_g] = int(my_c);
        expert_id[sorted_g] = int(e_id);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c0 = (tid < ng) ? uint(s_gcnt[tid]) : 0u;
    const uint p0 = simd_prefix_exclusive_sum(c0);
    const uint t0 = simd_sum(c0);
    if (lane == 0u) s_sg[sg] = t0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_pos_base = 0u, tot_valid = 0u;
#pragma clang loop unroll(full)
    for (uint s = 0u; s < 16u; ++s) {
        if (s < sg) sg_pos_base += s_sg[s];
        tot_valid += s_sg[s];
    }
    if (tid < ng) {
        const int off = int(sg_pos_base + p0);
        s_gpos[tid] = off;
        start[tid] = off;
    }
    if (tid == 0u) {
        grp_raw[0] = int(ng);
        start[ng] = int(tot_valid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid) {
        const int g_idx = s_e2g[uint(my_e)];
        member[s_gpos[g_idx] + int(rank)] = int(tid);
    }
}

kernel void poly_a10_moe_b64_f32_to_f16(constant MoeA10B64CvtArgs& a [[buffer(0)]],
                                        uint gid [[thread_position_in_grid]]) {
    if (gid >= a.total4) return;
    device const float4* src = static_cast<device const float4*>(a.p[0]);
    device half4* dst        = static_cast<device half4*>(a.p[1]);
    dst[gid] = half4(clamp(src[gid], float4(-65504.0f), float4(65504.0f)));
}

kernel void poly_a10_moe_b64_combine_f32(constant MoeA10B64CombineArgs& a [[buffer(0)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         ushort tid [[thread_index_in_threadgroup]]) {
    const int c = int(tg.x) * 256 + int(tid);
    const int tok = int(tg.y);
    if (c >= a.no || tok >= a.n_tok) return;

    device const float* d_out = static_cast<device const float*>(a.p[0]);
    device const int* ids     = static_cast<device const int*>(a.p[1]);
    device const float* wts   = static_cast<device const float*>(a.p[2]);
    device float* fo          = static_cast<device float*>(a.p[3]);

    const ulong slot_base = ulong(tok) * ulong(a.n_used);
    float sum = 0.0f;
    if (a.n_used == 8) {
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int e = ids[slot_base + ulong(k)];
            const float wk = wts[slot_base + ulong(k)];
            if (e >= 0 && e < a.n_expert && wk != 0.0f && isfinite(wk)) {
                const float v = d_out[(slot_base + ulong(k)) * ulong(a.no) + ulong(c)];
                sum = fma(wk, isfinite(v) ? v : 0.0f, sum);
            }
        }
    } else {
        for (int k = 0; k < a.n_used; ++k) {
            const int e = ids[slot_base + ulong(k)];
            const float wk = wts[slot_base + ulong(k)];
            if (e >= 0 && e < a.n_expert && wk != 0.0f && isfinite(wk)) {
                const float v = d_out[(slot_base + ulong(k)) * ulong(a.no) + ulong(c)];
                sum = fma(wk, isfinite(v) ? v : 0.0f, sum);
            }
        }
    }

    const ulong out_idx = ulong(tok) * ulong(a.no) + ulong(c);
    if (a.add_to_out != 0) fo[out_idx] += sum;
    else                   fo[out_idx]  = sum;
}

// ---- Explicit Kernel Instantiations (10 total kernels in poly_moe_a10_b64) ----

template [[host_name("poly_a10_moe_b64_gu_q6_K")]]       kernel decltype(poly_a10_moe_b64_gu<1>)       poly_a10_moe_b64_gu<1>;
template [[host_name("poly_a10_moe_b64_gu_q4_K")]]       kernel decltype(poly_a10_moe_b64_gu<2>)       poly_a10_moe_b64_gu<2>;
template [[host_name("poly_a10_moe_b64_gu_q5_K")]]       kernel decltype(poly_a10_moe_b64_gu<3>)       poly_a10_moe_b64_gu<3>;

template [[host_name("poly_a10_moe_b64_dn_q6_K")]]       kernel decltype(poly_a10_moe_b64_dn<1>)       poly_a10_moe_b64_dn<1>;
template [[host_name("poly_a10_moe_b64_dn_q4_K")]]       kernel decltype(poly_a10_moe_b64_dn<2>)       poly_a10_moe_b64_dn<2>;
template [[host_name("poly_a10_moe_b64_dn_q5_K")]]       kernel decltype(poly_a10_moe_b64_dn<3>)       poly_a10_moe_b64_dn<3>;

// ---- Opt-in m==2 SIMT Kernel Instantiations (5 total additional kernels) ----

template [[host_name("poly_a10_moe_b64_gu_q4_K_m2simt")]] kernel decltype(poly_a10_moe_b64_m2simt_gu<2>) poly_a10_moe_b64_m2simt_gu<2>;
template [[host_name("poly_a10_moe_b64_gu_q5_K_m2simt")]] kernel decltype(poly_a10_moe_b64_m2simt_gu<3>) poly_a10_moe_b64_m2simt_gu<3>;

template [[host_name("poly_a10_moe_b64_dn_q4_K_m2simt")]] kernel decltype(poly_a10_moe_b64_m2simt_dn<2>) poly_a10_moe_b64_m2simt_dn<2>;
template [[host_name("poly_a10_moe_b64_dn_q5_K_m2simt")]] kernel decltype(poly_a10_moe_b64_m2simt_dn<3>) poly_a10_moe_b64_m2simt_dn<3>;
