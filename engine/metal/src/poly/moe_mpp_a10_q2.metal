// metal/src/poly/moe_mpp_a10_q2.metal - Apple10 Metal 4 Prefill Routed MoE Decoders & MPP Kernels for
// Q2_K (10), IQ2_XXS (16), IQ2_XS (17), and IQ2_S (22):
//   1) Mode 3/4 0-barrier 0-TGSM per-row INT8 weight decoders (poly_a10_moe_dq_i8_row_{gu,dn}_{q2_K,iq2_xxs,iq2_xs,iq2_s})
//      matching exact MoeA10DqSlcArgs (72 B) for seamless execution with moe_mpp_a10.metal SLC4 NAX GEMMs.
//   2) Mode 1/2 FP16 on-the-fly MPP kernels (poly_a10_moe_{gu_f16_tg,gu_f16_dev,down_f16}_{q2_K,iq2_xxs,iq2_xs,iq2_s})
//      matching exact MoeA10MppArgs (88 B) for n < 2560 prompts, tail chunks, and streaming Apple10 tiers.
//
// Compiled with <metal_stdlib>, <MetalPerformancePrimitives/MetalPerformancePrimitives.h>, and
// strata-quant-common.h (GGML_COMMON_DECL_METAL + GGML_COMMON_IMPL_METAL) prepended by moe_mpp_a10.cpp.

#define A10_FMT_Q2_K 10
#define A10_FMT_IQ2_XXS 16
#define A10_FMT_IQ2_XS 17
#define A10_FMT_IQ2_S 22

static inline half a10_q2_hsat(float v) { return half(clamp(v, -65504.0f, 65504.0f)); }
static inline half4 a10_q2_hsat4(float4 v) { return half4(clamp(v, float4(-65504.0f), float4(65504.0f))); }

static inline uint4 a10_q2_pack_h8(half4 lo, half4 hi) {
    return uint4(as_type<uint>(lo.xy), as_type<uint>(lo.zw),
                 as_type<uint>(hi.xy), as_type<uint>(hi.zw));
}

// Safe finite FP16->FP32 scale loader using integer exponent check (cannot be elided under fast-math).
static inline float a10_q2_rd_f16_safe(device const uchar* p) {
    const ushort bits = *reinterpret_cast<device const ushort*>(p);
    return ((bits & 0x7C00u) == 0x7C00u) ? 0.0f : float(as_type<half>(bits));
}

// Safe 2-byte-aligned loads for Q2_K (84 B), IQ2_XXS (66 B), IQ2_XS (74 B), and IQ2_S (82 B).
static inline uint a10_q2_rd32_u16(device const uchar* p) {
    device const ushort* s = reinterpret_cast<device const ushort*>(p);
    return uint(s[0]) | (uint(s[1]) << 16u);
}

static inline uint2 a10_q2_rd64_u16(device const uchar* p) {
    const ushort4 v = ushort4(*reinterpret_cast<device const packed_ushort4*>(p));
    return uint2(uint(v.x) | (uint(v.y) << 16u), uint(v.z) | (uint(v.w) << 16u));
}

static inline uint4 a10_q2_rd128_u16(device const uchar* p) {
    const uint2 lo = a10_q2_rd64_u16(p);
    const uint2 hi = a10_q2_rd64_u16(p + 8u);
    return uint4(lo.x, lo.y, hi.x, hi.y);
}

// Branchless SWAR sign flip for 4 positive IQ2 grid bytes (in [8, 43] <= 127) using sign_nib bits 0..3 (1 = negate).
static inline char4 a10_q2_swar_neg4(uint grid_u32, uint sign_nib) {
    const uint sbits = ((sign_nib & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint smask = sbits * 0xFFu;
    return as_type<char4>(grid_u32 ^ smask) + as_type<char4>(sbits);
}

static inline uchar a10_q2_uchar4_hmax(uchar4 v) {
    return max(max(v.x, v.y), max(v.z, v.w));
}

static inline float a10_q2_inv_amax_safe(float amax) {
    float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    return inv;
}

static inline float a10_q2_reduce_amax_8(float amax) {
    amax = max(amax, simd_shuffle_xor(amax, 4u));
    amax = max(amax, simd_shuffle_xor(amax, 2u));
    amax = max(amax, simd_shuffle_xor(amax, 1u));
    return amax;
}

static inline void a10_q2_u8_16_minmax(uint4 q, thread uchar& mn, thread uchar& mx) {
    const uchar4 a0 = as_type<uchar4>(q.x), a1 = as_type<uchar4>(q.y);
    const uchar4 a2 = as_type<uchar4>(q.z), a3 = as_type<uchar4>(q.w);
    const uchar4 lo = min(min(a0, a1), min(a2, a3));
    const uchar4 hi = max(max(a0, a1), max(a2, a3));
    mn = min(min(lo.x, lo.y), min(lo.z, lo.w));
    mx = max(max(hi.x, hi.y), max(hi.z, hi.w));
}

static inline uint a10_q2_pack_u4_affine(uint w, float dl_s, float nm_s) {
    return as_type<uint>(char4(clamp(rint(fma(float4(as_type<uchar4>(w)), dl_s, nm_s)),
                                     float4(-127.0f), float4(127.0f))));
}

static inline uint4 a10_q2_pack_u16_affine(uint4 q, float dl_s, float nm_s) {
    return uint4(a10_q2_pack_u4_affine(q.x, dl_s, nm_s),
                 a10_q2_pack_u4_affine(q.y, dl_s, nm_s),
                 a10_q2_pack_u4_affine(q.z, dl_s, nm_s),
                 a10_q2_pack_u4_affine(q.w, dl_s, nm_s));
}

static inline uint a10_q2_pack_i8_4(uint w, float sc) {
    const float4 f = float4(as_type<char4>(w)) * sc;
    return as_type<uint>(char4(clamp(rint(f), float4(-127.0f), float4(127.0f))));
}

static inline uint4 a10_q2_pack_i8_16(uint4 q, float sc) {
    return uint4(a10_q2_pack_i8_4(q.x, sc), a10_q2_pack_i8_4(q.y, sc),
                 a10_q2_pack_i8_4(q.z, sc), a10_q2_pack_i8_4(q.w, sc));
}

static inline uint2 a10_q2_decode_grid8(uint64_t g64, uint sgn8, thread uchar4& vmax) {
    const uint g_lo = uint(g64);
    const uint g_hi = uint(g64 >> 32ul);
    vmax = max(vmax, max(as_type<uchar4>(g_lo), as_type<uchar4>(g_hi)));
    return uint2(as_type<uint>(a10_q2_swar_neg4(g_lo, sgn8)),
                 as_type<uint>(a10_q2_swar_neg4(g_hi, sgn8 >> 4u)));
}

static inline uchar4 a10_q2_grid8_max(uint64_t g64) {
    return max(as_type<uchar4>(uint(g64)), as_type<uchar4>(uint(g64 >> 32ul)));
}

static inline float a10_q2_swiglu(float g, float u, bool do_clamp, float clamp_limit) {
    if (do_clamp) {
        g = min(g, clamp_limit);
        u = clamp(u, -clamp_limit, clamp_limit);
    }
    const float gc = max(g, -80.0f);
    const float sig = (g > -80.0f) ? (g / (1.0f + exp(-gc))) : 0.0f;
    return sig * u;
}

// ====================================================================================================================
// ---- 1. Mode 3/4 Per-Row INT8 Weight Decoders (0-Barrier, 0-TGSM, Exact MoeA10DqSlcArgs Layout) --------------------
// ====================================================================================================================

struct MoeA10DqSlcArgs {
    device void* p[4]; // 0:table, 1:ecnt, 2:w_i8, 3:ws
    ulong up_off;
    ulong down_off;
    uint row_bytes;
    uint n_expert;
    uint e_begin;
    uint nr;
    uint nc;
    uint n_ff;
};
static_assert(sizeof(MoeA10DqSlcArgs) == 72, "MoeA10DqSlcArgs size mismatch");

template <int FMT, bool REDUCE_32>
static inline void a10_q2_dq_i8_row_1pass_4th(device const uchar* w_base, uint sb, uint sub4,
                                              bool valid_row, bool write_scale,
                                              device int8_t* dst_sb, device float* dst_s) {
    if constexpr (FMT == A10_FMT_Q2_K) {
        float4 dl = float4(0.0f), nm = float4(0.0f);
        uint4 w0 = uint4(0u), w1 = uint4(0u), w2 = uint4(0u), w3 = uint4(0u);
        float amax = 0.0f;
        if (valid_row) {
            device const uchar* bl = w_base + ulong(sb) * 84ul;
            const float d_f  = a10_q2_rd_f16_safe(bl + 80u);
            const float dm_f = a10_q2_rd_f16_safe(bl + 82u);
            const uint sc_w  = a10_q2_rd32_u16(bl + 4u * sub4);
            const uchar4 sc4 = as_type<uchar4>(sc_w);
            dl = float4(sc4 & uchar4(0xFu)) * d_f;
            nm = -(float4(sc4 >> uchar4(4u)) * dm_f);
            const uint qs_off = 16u + ((sub4 >= 2u) ? 32u : 0u);
            const uint sh0 = (sub4 & 1u) ? 4u : 0u;
            const uint sh1 = sh0 + 2u;
            const uint4 q0 = a10_q2_rd128_u16(bl + qs_off);
            const uint4 q1 = a10_q2_rd128_u16(bl + qs_off + 16u);
            w0 = (q0 >> uint4(sh0)) & uint4(0x03030303u);
            w1 = (q1 >> uint4(sh0)) & uint4(0x03030303u);
            w2 = (q0 >> uint4(sh1)) & uint4(0x03030303u);
            w3 = (q1 >> uint4(sh1)) & uint4(0x03030303u);
            uchar mn0, mx0, mn1, mx1, mn2, mx2, mn3, mx3;
            a10_q2_u8_16_minmax(w0, mn0, mx0);
            a10_q2_u8_16_minmax(w1, mn1, mx1);
            a10_q2_u8_16_minmax(w2, mn2, mx2);
            a10_q2_u8_16_minmax(w3, mn3, mx3);
            const float a0 = max(fabs(fma(dl.x, float(mn0), nm.x)), fabs(fma(dl.x, float(mx0), nm.x)));
            const float a1 = max(fabs(fma(dl.y, float(mn1), nm.y)), fabs(fma(dl.y, float(mx1), nm.y)));
            const float a2 = max(fabs(fma(dl.z, float(mn2), nm.z)), fabs(fma(dl.z, float(mx2), nm.z)));
            const float a3 = max(fabs(fma(dl.w, float(mn3), nm.w)), fabs(fma(dl.w, float(mx3), nm.w)));
            amax = max(max(a0, a1), max(a2, a3));
        }
        amax = REDUCE_32 ? simd_max(amax) : a10_q2_reduce_amax_8(amax);
        if (valid_row) {
            if (write_scale) *dst_s = amax * (1.0f / 127.0f);
            const float inv = a10_q2_inv_amax_safe(amax);
            const float4 dls = dl * inv, nms = nm * inv;
            device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
            dst4[0] = a10_q2_pack_u16_affine(w0, dls.x, nms.x);
            dst4[1] = a10_q2_pack_u16_affine(w1, dls.y, nms.y);
            dst4[2] = a10_q2_pack_u16_affine(w2, dls.z, nms.z);
            dst4[3] = a10_q2_pack_u16_affine(w3, dls.w, nms.w);
        }
    } else if constexpr (FMT == A10_FMT_IQ2_XXS) {
        float dl0 = 0.0f, dl1 = 0.0f;
        uint4 w0 = uint4(0u), w1 = uint4(0u), w2 = uint4(0u), w3 = uint4(0u);
        float amax = 0.0f;
        if (valid_row) {
            device const uchar* bl = w_base + ulong(sb) * 66ul;
            const float d_f = a10_q2_rd_f16_safe(bl);
            const uint4 raw = a10_q2_rd128_u16(bl + 2u + 16u * sub4);
            dl0 = d_f * (0.5f + float(raw.y >> 28u)) * 0.25f;
            dl1 = d_f * (0.5f + float(raw.w >> 28u)) * 0.25f;
            uchar4 m0 = uchar4(0u), m1 = uchar4(0u);
            const uint2 p0 = a10_q2_decode_grid8(iq2xxs_grid[raw.x & 0xFFu],          uint(ksigns_iq2xs[raw.y & 127u]),          m0);
            const uint2 p1 = a10_q2_decode_grid8(iq2xxs_grid[(raw.x >> 8u) & 0xFFu],  uint(ksigns_iq2xs[(raw.y >> 7u) & 127u]),  m0);
            const uint2 p2 = a10_q2_decode_grid8(iq2xxs_grid[(raw.x >> 16u) & 0xFFu], uint(ksigns_iq2xs[(raw.y >> 14u) & 127u]), m0);
            const uint2 p3 = a10_q2_decode_grid8(iq2xxs_grid[raw.x >> 24u],           uint(ksigns_iq2xs[(raw.y >> 21u) & 127u]), m0);
            const uint2 p4 = a10_q2_decode_grid8(iq2xxs_grid[raw.z & 0xFFu],          uint(ksigns_iq2xs[raw.w & 127u]),          m1);
            const uint2 p5 = a10_q2_decode_grid8(iq2xxs_grid[(raw.z >> 8u) & 0xFFu],  uint(ksigns_iq2xs[(raw.w >> 7u) & 127u]),  m1);
            const uint2 p6 = a10_q2_decode_grid8(iq2xxs_grid[(raw.z >> 16u) & 0xFFu], uint(ksigns_iq2xs[(raw.w >> 14u) & 127u]), m1);
            const uint2 p7 = a10_q2_decode_grid8(iq2xxs_grid[raw.z >> 24u],           uint(ksigns_iq2xs[(raw.w >> 21u) & 127u]), m1);
            w0 = uint4(p0.x, p0.y, p1.x, p1.y);
            w1 = uint4(p2.x, p2.y, p3.x, p3.y);
            w2 = uint4(p4.x, p4.y, p5.x, p5.y);
            w3 = uint4(p6.x, p6.y, p7.x, p7.y);
            amax = max(fabs(dl0) * float(a10_q2_uchar4_hmax(m0)),
                       fabs(dl1) * float(a10_q2_uchar4_hmax(m1)));
        }
        amax = REDUCE_32 ? simd_max(amax) : a10_q2_reduce_amax_8(amax);
        if (valid_row) {
            if (write_scale) *dst_s = amax * (1.0f / 127.0f);
            const float inv = a10_q2_inv_amax_safe(amax);
            const float sc0 = dl0 * inv, sc1 = dl1 * inv;
            device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
            dst4[0] = a10_q2_pack_i8_16(w0, sc0);
            dst4[1] = a10_q2_pack_i8_16(w1, sc0);
            dst4[2] = a10_q2_pack_i8_16(w2, sc1);
            dst4[3] = a10_q2_pack_i8_16(w3, sc1);
        }
    } else if constexpr (FMT == A10_FMT_IQ2_XS) {
        float4 dl = float4(0.0f);
        uint4 w0 = uint4(0u), w1 = uint4(0u), w2 = uint4(0u), w3 = uint4(0u);
        float amax = 0.0f;
        if (valid_row) {
            device const uchar* bl = w_base + ulong(sb) * 74ul;
            const float d_f = a10_q2_rd_f16_safe(bl);
            const uint4 raw = a10_q2_rd128_u16(bl + 2u + 16u * sub4);
            const uint sc0  = uint(bl[66u + 2u * sub4]);
            const uint sc1  = uint(bl[67u + 2u * sub4]);
            dl = float4(0.5f + float(sc0 & 0xFu), 0.5f + float(sc0 >> 4u),
                        0.5f + float(sc1 & 0xFu), 0.5f + float(sc1 >> 4u)) * (d_f * 0.25f);
            uchar4 m0 = uchar4(0u), m1 = uchar4(0u), m2 = uchar4(0u), m3 = uchar4(0u);
            const uint2 p0 = a10_q2_decode_grid8(iq2xs_grid[raw.x & 511u],          uint(ksigns_iq2xs[(raw.x >> 9u) & 127u]),  m0);
            const uint2 p1 = a10_q2_decode_grid8(iq2xs_grid[(raw.x >> 16u) & 511u], uint(ksigns_iq2xs[raw.x >> 25u]),          m0);
            const uint2 p2 = a10_q2_decode_grid8(iq2xs_grid[raw.y & 511u],          uint(ksigns_iq2xs[(raw.y >> 9u) & 127u]),  m1);
            const uint2 p3 = a10_q2_decode_grid8(iq2xs_grid[(raw.y >> 16u) & 511u], uint(ksigns_iq2xs[raw.y >> 25u]),          m1);
            const uint2 p4 = a10_q2_decode_grid8(iq2xs_grid[raw.z & 511u],          uint(ksigns_iq2xs[(raw.z >> 9u) & 127u]),  m2);
            const uint2 p5 = a10_q2_decode_grid8(iq2xs_grid[(raw.z >> 16u) & 511u], uint(ksigns_iq2xs[raw.z >> 25u]),          m2);
            const uint2 p6 = a10_q2_decode_grid8(iq2xs_grid[raw.w & 511u],          uint(ksigns_iq2xs[(raw.w >> 9u) & 127u]),  m3);
            const uint2 p7 = a10_q2_decode_grid8(iq2xs_grid[(raw.w >> 16u) & 511u], uint(ksigns_iq2xs[raw.w >> 25u]),          m3);
            w0 = uint4(p0.x, p0.y, p1.x, p1.y);
            w1 = uint4(p2.x, p2.y, p3.x, p3.y);
            w2 = uint4(p4.x, p4.y, p5.x, p5.y);
            w3 = uint4(p6.x, p6.y, p7.x, p7.y);
            const float4 am = fabs(dl) * float4(a10_q2_uchar4_hmax(m0), a10_q2_uchar4_hmax(m1),
                                                a10_q2_uchar4_hmax(m2), a10_q2_uchar4_hmax(m3));
            amax = max(max(am.x, am.y), max(am.z, am.w));
        }
        amax = REDUCE_32 ? simd_max(amax) : a10_q2_reduce_amax_8(amax);
        if (valid_row) {
            if (write_scale) *dst_s = amax * (1.0f / 127.0f);
            const float inv = a10_q2_inv_amax_safe(amax);
            const float4 sc = dl * inv;
            device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
            dst4[0] = a10_q2_pack_i8_16(w0, sc.x);
            dst4[1] = a10_q2_pack_i8_16(w1, sc.y);
            dst4[2] = a10_q2_pack_i8_16(w2, sc.z);
            dst4[3] = a10_q2_pack_i8_16(w3, sc.w);
        }
    } else if constexpr (FMT == A10_FMT_IQ2_S) {
        float4 dl = float4(0.0f);
        uint4 w0 = uint4(0u), w1 = uint4(0u), w2 = uint4(0u), w3 = uint4(0u);
        float amax = 0.0f;
        if (valid_row) {
            device const uchar* bl = w_base + ulong(sb) * 82ul;
            const float d_f  = a10_q2_rd_f16_safe(bl);
            const uint2 q_lo = a10_q2_rd64_u16(bl + 2u + 8u * sub4);
            const uint2 sgn  = a10_q2_rd64_u16(bl + 34u + 8u * sub4);
            const uint qh0   = uint(bl[66u + 2u * sub4]);
            const uint qh1   = uint(bl[67u + 2u * sub4]);
            const uint sc0   = uint(bl[74u + 2u * sub4]);
            const uint sc1   = uint(bl[75u + 2u * sub4]);
            dl = float4(0.5f + float(sc0 & 0xFu), 0.5f + float(sc0 >> 4u),
                        0.5f + float(sc1 & 0xFu), 0.5f + float(sc1 >> 4u)) * (d_f * 0.25f);
            uchar4 m0 = uchar4(0u), m1 = uchar4(0u), m2 = uchar4(0u), m3 = uchar4(0u);
            const uint2 p0 = a10_q2_decode_grid8(iq2s_grid[(q_lo.x & 0xFFu)          | ((qh0 & 3u) << 8u)],         sgn.x & 0xFFu,          m0);
            const uint2 p1 = a10_q2_decode_grid8(iq2s_grid[((q_lo.x >> 8u) & 0xFFu)  | (((qh0 >> 2u) & 3u) << 8u)], (sgn.x >> 8u) & 0xFFu,  m0);
            const uint2 p2 = a10_q2_decode_grid8(iq2s_grid[((q_lo.x >> 16u) & 0xFFu) | (((qh0 >> 4u) & 3u) << 8u)], (sgn.x >> 16u) & 0xFFu, m1);
            const uint2 p3 = a10_q2_decode_grid8(iq2s_grid[(q_lo.x >> 24u)           | (((qh0 >> 6u) & 3u) << 8u)], sgn.x >> 24u,           m1);
            const uint2 p4 = a10_q2_decode_grid8(iq2s_grid[(q_lo.y & 0xFFu)          | ((qh1 & 3u) << 8u)],         sgn.y & 0xFFu,          m2);
            const uint2 p5 = a10_q2_decode_grid8(iq2s_grid[((q_lo.y >> 8u) & 0xFFu)  | (((qh1 >> 2u) & 3u) << 8u)], (sgn.y >> 8u) & 0xFFu,  m2);
            const uint2 p6 = a10_q2_decode_grid8(iq2s_grid[((q_lo.y >> 16u) & 0xFFu) | (((qh1 >> 4u) & 3u) << 8u)], (sgn.y >> 16u) & 0xFFu, m3);
            const uint2 p7 = a10_q2_decode_grid8(iq2s_grid[(q_lo.y >> 24u)           | (((qh1 >> 6u) & 3u) << 8u)], sgn.y >> 24u,           m3);
            w0 = uint4(p0.x, p0.y, p1.x, p1.y);
            w1 = uint4(p2.x, p2.y, p3.x, p3.y);
            w2 = uint4(p4.x, p4.y, p5.x, p5.y);
            w3 = uint4(p6.x, p6.y, p7.x, p7.y);
            const float4 am = fabs(dl) * float4(a10_q2_uchar4_hmax(m0), a10_q2_uchar4_hmax(m1),
                                                a10_q2_uchar4_hmax(m2), a10_q2_uchar4_hmax(m3));
            amax = max(max(am.x, am.y), max(am.z, am.w));
        }
        amax = REDUCE_32 ? simd_max(amax) : a10_q2_reduce_amax_8(amax);
        if (valid_row) {
            if (write_scale) *dst_s = amax * (1.0f / 127.0f);
            const float inv = a10_q2_inv_amax_safe(amax);
            const float4 sc = dl * inv;
            device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
            dst4[0] = a10_q2_pack_i8_16(w0, sc.x);
            dst4[1] = a10_q2_pack_i8_16(w1, sc.y);
            dst4[2] = a10_q2_pack_i8_16(w2, sc.z);
            dst4[3] = a10_q2_pack_i8_16(w3, sc.w);
        }
    }
}

template <int FMT>
static inline float a10_q2_sb_amax_4th(device const uchar* w_base, uint sb, uint sub4) {
    if constexpr (FMT == A10_FMT_Q2_K) {
        device const uchar* bl = w_base + ulong(sb) * 84ul;
        const float d_f  = a10_q2_rd_f16_safe(bl + 80u);
        const float dm_f = a10_q2_rd_f16_safe(bl + 82u);
        const uchar4 sc4 = as_type<uchar4>(a10_q2_rd32_u16(bl + 4u * sub4));
        const float4 dl  = float4(sc4 & uchar4(0xFu)) * d_f;
        const float4 nm  = -(float4(sc4 >> uchar4(4u)) * dm_f);
        const uint qs_off = 16u + ((sub4 >= 2u) ? 32u : 0u);
        const uint sh0 = (sub4 & 1u) ? 4u : 0u, sh1 = sh0 + 2u;
        const uint4 q0 = a10_q2_rd128_u16(bl + qs_off);
        const uint4 q1 = a10_q2_rd128_u16(bl + qs_off + 16u);
        uchar mn0, mx0, mn1, mx1, mn2, mx2, mn3, mx3;
        a10_q2_u8_16_minmax((q0 >> uint4(sh0)) & uint4(0x03030303u), mn0, mx0);
        a10_q2_u8_16_minmax((q1 >> uint4(sh0)) & uint4(0x03030303u), mn1, mx1);
        a10_q2_u8_16_minmax((q0 >> uint4(sh1)) & uint4(0x03030303u), mn2, mx2);
        a10_q2_u8_16_minmax((q1 >> uint4(sh1)) & uint4(0x03030303u), mn3, mx3);
        const float a0 = max(fabs(fma(dl.x, float(mn0), nm.x)), fabs(fma(dl.x, float(mx0), nm.x)));
        const float a1 = max(fabs(fma(dl.y, float(mn1), nm.y)), fabs(fma(dl.y, float(mx1), nm.y)));
        const float a2 = max(fabs(fma(dl.z, float(mn2), nm.z)), fabs(fma(dl.z, float(mx2), nm.z)));
        const float a3 = max(fabs(fma(dl.w, float(mn3), nm.w)), fabs(fma(dl.w, float(mx3), nm.w)));
        return max(max(a0, a1), max(a2, a3));
    } else if constexpr (FMT == A10_FMT_IQ2_XXS) {
        device const uchar* bl = w_base + ulong(sb) * 66ul;
        const float d_f = a10_q2_rd_f16_safe(bl);
        const uint4 raw = a10_q2_rd128_u16(bl + 2u + 16u * sub4);
        const float dl0 = d_f * (0.5f + float(raw.y >> 28u)) * 0.25f;
        const float dl1 = d_f * (0.5f + float(raw.w >> 28u)) * 0.25f;
        const uchar4 m0 = max(max(a10_q2_grid8_max(iq2xxs_grid[raw.x & 0xFFu]),
                                  a10_q2_grid8_max(iq2xxs_grid[(raw.x >> 8u) & 0xFFu])),
                              max(a10_q2_grid8_max(iq2xxs_grid[(raw.x >> 16u) & 0xFFu]),
                                  a10_q2_grid8_max(iq2xxs_grid[raw.x >> 24u])));
        const uchar4 m1 = max(max(a10_q2_grid8_max(iq2xxs_grid[raw.z & 0xFFu]),
                                  a10_q2_grid8_max(iq2xxs_grid[(raw.z >> 8u) & 0xFFu])),
                              max(a10_q2_grid8_max(iq2xxs_grid[(raw.z >> 16u) & 0xFFu]),
                                  a10_q2_grid8_max(iq2xxs_grid[raw.z >> 24u])));
        return max(fabs(dl0) * float(a10_q2_uchar4_hmax(m0)),
                   fabs(dl1) * float(a10_q2_uchar4_hmax(m1)));
    } else if constexpr (FMT == A10_FMT_IQ2_XS) {
        device const uchar* bl = w_base + ulong(sb) * 74ul;
        const float d_f = a10_q2_rd_f16_safe(bl);
        const uint4 raw = a10_q2_rd128_u16(bl + 2u + 16u * sub4);
        const uint sc0  = uint(bl[66u + 2u * sub4]);
        const uint sc1  = uint(bl[67u + 2u * sub4]);
        const float4 dl = float4(0.5f + float(sc0 & 0xFu), 0.5f + float(sc0 >> 4u),
                                 0.5f + float(sc1 & 0xFu), 0.5f + float(sc1 >> 4u)) * (d_f * 0.25f);
        const uchar4 m0 = max(a10_q2_grid8_max(iq2xs_grid[raw.x & 511u]), a10_q2_grid8_max(iq2xs_grid[(raw.x >> 16u) & 511u]));
        const uchar4 m1 = max(a10_q2_grid8_max(iq2xs_grid[raw.y & 511u]), a10_q2_grid8_max(iq2xs_grid[(raw.y >> 16u) & 511u]));
        const uchar4 m2 = max(a10_q2_grid8_max(iq2xs_grid[raw.z & 511u]), a10_q2_grid8_max(iq2xs_grid[(raw.z >> 16u) & 511u]));
        const uchar4 m3 = max(a10_q2_grid8_max(iq2xs_grid[raw.w & 511u]), a10_q2_grid8_max(iq2xs_grid[(raw.w >> 16u) & 511u]));
        const float4 am = fabs(dl) * float4(a10_q2_uchar4_hmax(m0), a10_q2_uchar4_hmax(m1),
                                            a10_q2_uchar4_hmax(m2), a10_q2_uchar4_hmax(m3));
        return max(max(am.x, am.y), max(am.z, am.w));
    } else if constexpr (FMT == A10_FMT_IQ2_S) {
        device const uchar* bl = w_base + ulong(sb) * 82ul;
        const float d_f  = a10_q2_rd_f16_safe(bl);
        const uint2 q_lo = a10_q2_rd64_u16(bl + 2u + 8u * sub4);
        const uint qh0   = uint(bl[66u + 2u * sub4]);
        const uint qh1   = uint(bl[67u + 2u * sub4]);
        const uint sc0   = uint(bl[74u + 2u * sub4]);
        const uint sc1   = uint(bl[75u + 2u * sub4]);
        const float4 dl  = float4(0.5f + float(sc0 & 0xFu), 0.5f + float(sc0 >> 4u),
                                  0.5f + float(sc1 & 0xFu), 0.5f + float(sc1 >> 4u)) * (d_f * 0.25f);
        const uchar4 m0 = max(a10_q2_grid8_max(iq2s_grid[(q_lo.x & 0xFFu)          | ((qh0 & 3u) << 8u)]),
                              a10_q2_grid8_max(iq2s_grid[((q_lo.x >> 8u) & 0xFFu)  | (((qh0 >> 2u) & 3u) << 8u)]));
        const uchar4 m1 = max(a10_q2_grid8_max(iq2s_grid[((q_lo.x >> 16u) & 0xFFu) | (((qh0 >> 4u) & 3u) << 8u)]),
                              a10_q2_grid8_max(iq2s_grid[(q_lo.x >> 24u)           | (((qh0 >> 6u) & 3u) << 8u)]));
        const uchar4 m2 = max(a10_q2_grid8_max(iq2s_grid[(q_lo.y & 0xFFu)          | ((qh1 & 3u) << 8u)]),
                              a10_q2_grid8_max(iq2s_grid[((q_lo.y >> 8u) & 0xFFu)  | (((qh1 >> 2u) & 3u) << 8u)]));
        const uchar4 m3 = max(a10_q2_grid8_max(iq2s_grid[((q_lo.y >> 16u) & 0xFFu) | (((qh1 >> 4u) & 3u) << 8u)]),
                              a10_q2_grid8_max(iq2s_grid[(q_lo.y >> 24u)           | (((qh1 >> 6u) & 3u) << 8u)]));
        const float4 am = fabs(dl) * float4(a10_q2_uchar4_hmax(m0), a10_q2_uchar4_hmax(m1),
                                            a10_q2_uchar4_hmax(m2), a10_q2_uchar4_hmax(m3));
        return max(max(am.x, am.y), max(am.z, am.w));
    }
    return 0.0f;
}

template <int FMT>
static inline void a10_q2_sb_quant_4th(device const uchar* w_base, uint sb, uint sub4,
                                       float inv, device int8_t* dst_sb) {
    if constexpr (FMT == A10_FMT_Q2_K) {
        device const uchar* bl = w_base + ulong(sb) * 84ul;
        const float d_f  = a10_q2_rd_f16_safe(bl + 80u);
        const float dm_f = a10_q2_rd_f16_safe(bl + 82u);
        const uchar4 sc4 = as_type<uchar4>(a10_q2_rd32_u16(bl + 4u * sub4));
        const float4 dls = float4(sc4 & uchar4(0xFu)) * (d_f * inv);
        const float4 nms = -(float4(sc4 >> uchar4(4u)) * (dm_f * inv));
        const uint qs_off = 16u + ((sub4 >= 2u) ? 32u : 0u);
        const uint sh0 = (sub4 & 1u) ? 4u : 0u, sh1 = sh0 + 2u;
        const uint4 q0 = a10_q2_rd128_u16(bl + qs_off);
        const uint4 q1 = a10_q2_rd128_u16(bl + qs_off + 16u);
        device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
        dst4[0] = a10_q2_pack_u16_affine((q0 >> uint4(sh0)) & uint4(0x03030303u), dls.x, nms.x);
        dst4[1] = a10_q2_pack_u16_affine((q1 >> uint4(sh0)) & uint4(0x03030303u), dls.y, nms.y);
        dst4[2] = a10_q2_pack_u16_affine((q0 >> uint4(sh1)) & uint4(0x03030303u), dls.z, nms.z);
        dst4[3] = a10_q2_pack_u16_affine((q1 >> uint4(sh1)) & uint4(0x03030303u), dls.w, nms.w);
    } else if constexpr (FMT == A10_FMT_IQ2_XXS) {
        device const uchar* bl = w_base + ulong(sb) * 66ul;
        const float d_f = a10_q2_rd_f16_safe(bl);
        const uint4 raw = a10_q2_rd128_u16(bl + 2u + 16u * sub4);
        const float sc0 = (d_f * (0.5f + float(raw.y >> 28u)) * 0.25f) * inv;
        const float sc1 = (d_f * (0.5f + float(raw.w >> 28u)) * 0.25f) * inv;
        uchar4 dummy = uchar4(0u);
        const uint2 p0 = a10_q2_decode_grid8(iq2xxs_grid[raw.x & 0xFFu],          uint(ksigns_iq2xs[raw.y & 127u]),          dummy);
        const uint2 p1 = a10_q2_decode_grid8(iq2xxs_grid[(raw.x >> 8u) & 0xFFu],  uint(ksigns_iq2xs[(raw.y >> 7u) & 127u]),  dummy);
        const uint2 p2 = a10_q2_decode_grid8(iq2xxs_grid[(raw.x >> 16u) & 0xFFu], uint(ksigns_iq2xs[(raw.y >> 14u) & 127u]), dummy);
        const uint2 p3 = a10_q2_decode_grid8(iq2xxs_grid[raw.x >> 24u],           uint(ksigns_iq2xs[(raw.y >> 21u) & 127u]), dummy);
        const uint2 p4 = a10_q2_decode_grid8(iq2xxs_grid[raw.z & 0xFFu],          uint(ksigns_iq2xs[raw.w & 127u]),          dummy);
        const uint2 p5 = a10_q2_decode_grid8(iq2xxs_grid[(raw.z >> 8u) & 0xFFu],  uint(ksigns_iq2xs[(raw.w >> 7u) & 127u]),  dummy);
        const uint2 p6 = a10_q2_decode_grid8(iq2xxs_grid[(raw.z >> 16u) & 0xFFu], uint(ksigns_iq2xs[(raw.w >> 14u) & 127u]), dummy);
        const uint2 p7 = a10_q2_decode_grid8(iq2xxs_grid[raw.z >> 24u],           uint(ksigns_iq2xs[(raw.w >> 21u) & 127u]), dummy);
        device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
        dst4[0] = a10_q2_pack_i8_16(uint4(p0.x, p0.y, p1.x, p1.y), sc0);
        dst4[1] = a10_q2_pack_i8_16(uint4(p2.x, p2.y, p3.x, p3.y), sc0);
        dst4[2] = a10_q2_pack_i8_16(uint4(p4.x, p4.y, p5.x, p5.y), sc1);
        dst4[3] = a10_q2_pack_i8_16(uint4(p6.x, p6.y, p7.x, p7.y), sc1);
    } else if constexpr (FMT == A10_FMT_IQ2_XS) {
        device const uchar* bl = w_base + ulong(sb) * 74ul;
        const float d_f = a10_q2_rd_f16_safe(bl);
        const uint4 raw = a10_q2_rd128_u16(bl + 2u + 16u * sub4);
        const uint sc0  = uint(bl[66u + 2u * sub4]);
        const uint sc1  = uint(bl[67u + 2u * sub4]);
        const float4 sc = float4(0.5f + float(sc0 & 0xFu), 0.5f + float(sc0 >> 4u),
                                 0.5f + float(sc1 & 0xFu), 0.5f + float(sc1 >> 4u)) * (d_f * 0.25f * inv);
        uchar4 dummy = uchar4(0u);
        const uint2 p0 = a10_q2_decode_grid8(iq2xs_grid[raw.x & 511u],          uint(ksigns_iq2xs[(raw.x >> 9u) & 127u]), dummy);
        const uint2 p1 = a10_q2_decode_grid8(iq2xs_grid[(raw.x >> 16u) & 511u], uint(ksigns_iq2xs[raw.x >> 25u]),         dummy);
        const uint2 p2 = a10_q2_decode_grid8(iq2xs_grid[raw.y & 511u],          uint(ksigns_iq2xs[(raw.y >> 9u) & 127u]), dummy);
        const uint2 p3 = a10_q2_decode_grid8(iq2xs_grid[(raw.y >> 16u) & 511u], uint(ksigns_iq2xs[raw.y >> 25u]),         dummy);
        const uint2 p4 = a10_q2_decode_grid8(iq2xs_grid[raw.z & 511u],          uint(ksigns_iq2xs[(raw.z >> 9u) & 127u]), dummy);
        const uint2 p5 = a10_q2_decode_grid8(iq2xs_grid[(raw.z >> 16u) & 511u], uint(ksigns_iq2xs[raw.z >> 25u]),         dummy);
        const uint2 p6 = a10_q2_decode_grid8(iq2xs_grid[raw.w & 511u],          uint(ksigns_iq2xs[(raw.w >> 9u) & 127u]), dummy);
        const uint2 p7 = a10_q2_decode_grid8(iq2xs_grid[(raw.w >> 16u) & 511u], uint(ksigns_iq2xs[raw.w >> 25u]),         dummy);
        device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
        dst4[0] = a10_q2_pack_i8_16(uint4(p0.x, p0.y, p1.x, p1.y), sc.x);
        dst4[1] = a10_q2_pack_i8_16(uint4(p2.x, p2.y, p3.x, p3.y), sc.y);
        dst4[2] = a10_q2_pack_i8_16(uint4(p4.x, p4.y, p5.x, p5.y), sc.z);
        dst4[3] = a10_q2_pack_i8_16(uint4(p6.x, p6.y, p7.x, p7.y), sc.w);
    } else if constexpr (FMT == A10_FMT_IQ2_S) {
        device const uchar* bl = w_base + ulong(sb) * 82ul;
        const float d_f  = a10_q2_rd_f16_safe(bl);
        const uint2 q_lo = a10_q2_rd64_u16(bl + 2u + 8u * sub4);
        const uint2 sgn  = a10_q2_rd64_u16(bl + 34u + 8u * sub4);
        const uint qh0   = uint(bl[66u + 2u * sub4]);
        const uint qh1   = uint(bl[67u + 2u * sub4]);
        const uint sc0   = uint(bl[74u + 2u * sub4]);
        const uint sc1   = uint(bl[75u + 2u * sub4]);
        const float4 sc  = float4(0.5f + float(sc0 & 0xFu), 0.5f + float(sc0 >> 4u),
                                  0.5f + float(sc1 & 0xFu), 0.5f + float(sc1 >> 4u)) * (d_f * 0.25f * inv);
        uchar4 dummy = uchar4(0u);
        const uint2 p0 = a10_q2_decode_grid8(iq2s_grid[(q_lo.x & 0xFFu)          | ((qh0 & 3u) << 8u)],         sgn.x & 0xFFu,          dummy);
        const uint2 p1 = a10_q2_decode_grid8(iq2s_grid[((q_lo.x >> 8u) & 0xFFu)  | (((qh0 >> 2u) & 3u) << 8u)], (sgn.x >> 8u) & 0xFFu,  dummy);
        const uint2 p2 = a10_q2_decode_grid8(iq2s_grid[((q_lo.x >> 16u) & 0xFFu) | (((qh0 >> 4u) & 3u) << 8u)], (sgn.x >> 16u) & 0xFFu, dummy);
        const uint2 p3 = a10_q2_decode_grid8(iq2s_grid[(q_lo.x >> 24u)           | (((qh0 >> 6u) & 3u) << 8u)], sgn.x >> 24u,           dummy);
        const uint2 p4 = a10_q2_decode_grid8(iq2s_grid[(q_lo.y & 0xFFu)          | ((qh1 & 3u) << 8u)],         sgn.y & 0xFFu,          dummy);
        const uint2 p5 = a10_q2_decode_grid8(iq2s_grid[((q_lo.y >> 8u) & 0xFFu)  | (((qh1 >> 2u) & 3u) << 8u)], (sgn.y >> 8u) & 0xFFu,  dummy);
        const uint2 p6 = a10_q2_decode_grid8(iq2s_grid[((q_lo.y >> 16u) & 0xFFu) | (((qh1 >> 4u) & 3u) << 8u)], (sgn.y >> 16u) & 0xFFu, dummy);
        const uint2 p7 = a10_q2_decode_grid8(iq2s_grid[(q_lo.y >> 24u)           | (((qh1 >> 6u) & 3u) << 8u)], sgn.y >> 24u,           dummy);
        device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
        dst4[0] = a10_q2_pack_i8_16(uint4(p0.x, p0.y, p1.x, p1.y), sc.x);
        dst4[1] = a10_q2_pack_i8_16(uint4(p2.x, p2.y, p3.x, p3.y), sc.y);
        dst4[2] = a10_q2_pack_i8_16(uint4(p4.x, p4.y, p5.x, p5.y), sc.z);
        dst4[3] = a10_q2_pack_i8_16(uint4(p6.x, p6.y, p7.x, p7.y), sc.w);
    }
}

template <int FMT>
kernel void poly_a10_moe_dq_i8_row_gu(constant MoeA10DqSlcArgs& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint local_e = tg.y;
    const uint e = a.e_begin + local_e;
    if (e >= a.n_expert || static_cast<device const uint*>(a.p[1])[e] == 0u) return;

    const uint row = tg.x * 8u + uint(sg);
    if (row >= a.nr) return;

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* E = table[e];
    const bool is_up = (row >= a.n_ff);
    const uint f = is_up ? (row - a.n_ff) : row;
    device const uchar* w_row_base = (is_up ? (E + a.up_off) : E) + ulong(f) * ulong(a.row_bytes);

    const ulong out_row = ulong(local_e) * ulong(a.nr) + ulong(row);
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[2]) + out_row * ulong(a.nc);
    device float*  dst_s   = static_cast<device float*>(a.p[3]) + out_row;

    const uint n_sb = a.nc >> 8u;
    const uint sub4 = uint(lane) & 3u;
    if (n_sb == 8u) {
        const uint sb = uint(lane) >> 2u;
        a10_q2_dq_i8_row_1pass_4th<FMT, true>(w_row_base, sb, sub4, true, lane == 0u,
                                              dst_row + ulong(sb) * 256ul, dst_s);
        return;
    }

    float amax = 0.0f;
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) amax = max(amax, a10_q2_sb_amax_4th<FMT>(w_row_base, sb, sub4));
    }
    amax = simd_max(amax);
    if (lane == 0u) *dst_s = amax * (1.0f / 127.0f);
    const float inv = a10_q2_inv_amax_safe(amax);
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) a10_q2_sb_quant_4th<FMT>(w_row_base, sb, sub4, inv, dst_row + ulong(sb) * 256ul);
    }
}

template <int FMT>
kernel void poly_a10_moe_dq_i8_row_dn(constant MoeA10DqSlcArgs& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint local_e = tg.y;
    const uint e = a.e_begin + local_e;
    if (e >= a.n_expert || static_cast<device const uint*>(a.p[1])[e] == 0u) return;

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* w_down_base = table[e] + a.down_off;
    const uint n_sb = a.nc >> 8u;

    if (n_sb == 2u) {
        const uint row_in_sg = uint(lane) >> 3u;
        const uint row = tg.x * 32u + uint(sg) * 4u + row_in_sg;
        const uint lane8 = uint(lane) & 7u;
        const uint sb   = lane8 >> 2u;
        const uint sub4 = lane8 & 3u;
        const bool valid_row = (row < a.nr);
        const uint safe_row = valid_row ? row : 0u;
        device const uchar* w_base = w_down_base + ulong(safe_row) * ulong(a.row_bytes);
        const ulong out_row = ulong(local_e) * ulong(a.nr) + ulong(safe_row);
        device int8_t* dst_sb = static_cast<device int8_t*>(a.p[2]) + out_row * 512ul + ulong(sb) * 256ul;
        device float*  dst_s  = static_cast<device float*>(a.p[3]) + out_row;
        a10_q2_dq_i8_row_1pass_4th<FMT, false>(w_base, sb, sub4, valid_row, lane8 == 0u, dst_sb, dst_s);
        return;
    }

    const uint row = tg.x * 8u + uint(sg);
    if (row >= a.nr) return;
    device const uchar* w_base = w_down_base + ulong(row) * ulong(a.row_bytes);
    const ulong out_row = ulong(local_e) * ulong(a.nr) + ulong(row);
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[2]) + out_row * ulong(a.nc);
    device float*  dst_s   = static_cast<device float*>(a.p[3]) + out_row;
    const uint sub4 = uint(lane) & 3u;

    float amax = 0.0f;
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) amax = max(amax, a10_q2_sb_amax_4th<FMT>(w_base, sb, sub4));
    }
    amax = simd_max(amax);
    if (lane == 0u) *dst_s = amax * (1.0f / 127.0f);
    const float inv = a10_q2_inv_amax_safe(amax);
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) a10_q2_sb_quant_4th<FMT>(w_base, sb, sub4, inv, dst_row + ulong(sb) * 256ul);
    }
}

#define A10_MOE_Q2_SLC_INST(nm, FMT) \
    template [[host_name("poly_a10_moe_dq_i8_row_gu_" #nm)]] kernel decltype(poly_a10_moe_dq_i8_row_gu<FMT>) poly_a10_moe_dq_i8_row_gu<FMT>; \
    template [[host_name("poly_a10_moe_dq_i8_row_dn_" #nm)]] kernel decltype(poly_a10_moe_dq_i8_row_dn<FMT>) poly_a10_moe_dq_i8_row_dn<FMT>;

A10_MOE_Q2_SLC_INST(q2_K, A10_FMT_Q2_K)
A10_MOE_Q2_SLC_INST(iq2_xxs, A10_FMT_IQ2_XXS)
A10_MOE_Q2_SLC_INST(iq2_xs, A10_FMT_IQ2_XS)
A10_MOE_Q2_SLC_INST(iq2_s, A10_FMT_IQ2_S)
#undef A10_MOE_Q2_SLC_INST

// ====================================================================================================================
// ---- 2. Mode 1/2 FP16 On-the-Fly MPP Kernels (SG=8, 256 th/TG, M_CAP=128) ------------------------------------------
// ====================================================================================================================

template <int FMT> struct Q2SbStateF16;

template <> struct Q2SbStateF16<A10_FMT_Q2_K> {
    device const uchar* bl;
    float d_f, dm_f;

    inline void load_sb(device const uchar* w_row_base, int sb, uint /*sub4*/) {
        bl = w_row_base + ulong(sb) * 84ul;
        d_f  = a10_q2_rd_f16_safe(bl + 80u);
        dm_f = a10_q2_rd_f16_safe(bl + 82u);
    }

    template <int C>
    inline void decode_k64(threadgroup half* sW_row, uint sub4) const {
        const uint is  = sub4 >> 1u;
        const uint sc0 = uint(bl[uint(4 * C) + is]);
        const uint sc1 = uint(bl[uint(4 * C + 2) + is]);
        const float dl0 = d_f * float(sc0 & 0xFu), nm0 = -(dm_f * float(sc0 >> 4u));
        const float dl1 = d_f * float(sc1 & 0xFu), nm1 = -(dm_f * float(sc1 >> 4u));
        constexpr uint sh0 = uint(C & 1) * 4u;
        constexpr uint sh1 = sh0 + 2u;
        const uint2 q2 = a10_q2_rd64_u16(bl + 16u + 32u * uint(C >> 1) + 8u * sub4);
        const half4 a0 = a10_q2_hsat4(fma(float4(as_type<uchar4>((q2.x >> sh0) & 0x03030303u)), dl0, nm0));
        const half4 a1 = a10_q2_hsat4(fma(float4(as_type<uchar4>((q2.y >> sh0) & 0x03030303u)), dl0, nm0));
        const half4 b0 = a10_q2_hsat4(fma(float4(as_type<uchar4>((q2.x >> sh1) & 0x03030303u)), dl1, nm1));
        const half4 b1 = a10_q2_hsat4(fma(float4(as_type<uchar4>((q2.y >> sh1) & 0x03030303u)), dl1, nm1));
        const uint o = 8u * sub4;
        *reinterpret_cast<threadgroup uint4*>(sW_row + o)       = a10_q2_pack_h8(a0, a1);
        *reinterpret_cast<threadgroup uint4*>(sW_row + 32u + o) = a10_q2_pack_h8(b0, b1);
    }
};

template <> struct Q2SbStateF16<A10_FMT_IQ2_XXS> {
    device const uchar* bl;
    float d_f;

    inline void load_sb(device const uchar* w_row_base, int sb, uint /*sub4*/) {
        bl  = w_row_base + ulong(sb) * 66ul;
        d_f = a10_q2_rd_f16_safe(bl);
    }

    template <int C>
    inline void decode_k64(threadgroup half* sW_row, uint sub4) const {
        const uint4 raw = a10_q2_rd128_u16(bl + 2u + 16u * uint(C));
        const float dl0 = d_f * (0.5f + float(raw.y >> 28u)) * 0.25f;
        const float dl1 = d_f * (0.5f + float(raw.w >> 28u)) * 0.25f;
        const uint64_t g0 = iq2xxs_grid[(raw.x >> (8u * sub4)) & 0xFFu];
        const uint64_t g1 = iq2xxs_grid[(raw.z >> (8u * sub4)) & 0xFFu];
        const uint s0 = uint(ksigns_iq2xs[(raw.y >> (7u * sub4)) & 127u]);
        const uint s1 = uint(ksigns_iq2xs[(raw.w >> (7u * sub4)) & 127u]);
        const half4 a0 = a10_q2_hsat4(float4(a10_q2_swar_neg4(uint(g0), s0)) * dl0);
        const half4 a1 = a10_q2_hsat4(float4(a10_q2_swar_neg4(uint(g0 >> 32ul), s0 >> 4u)) * dl0);
        const half4 b0 = a10_q2_hsat4(float4(a10_q2_swar_neg4(uint(g1), s1)) * dl1);
        const half4 b1 = a10_q2_hsat4(float4(a10_q2_swar_neg4(uint(g1 >> 32ul), s1 >> 4u)) * dl1);
        const uint o = 8u * sub4;
        *reinterpret_cast<threadgroup uint4*>(sW_row + o)       = a10_q2_pack_h8(a0, a1);
        *reinterpret_cast<threadgroup uint4*>(sW_row + 32u + o) = a10_q2_pack_h8(b0, b1);
    }
};

template <> struct Q2SbStateF16<A10_FMT_IQ2_XS> {
    device const uchar* bl;
    float d_f;

    inline void load_sb(device const uchar* w_row_base, int sb, uint /*sub4*/) {
        bl  = w_row_base + ulong(sb) * 74ul;
        d_f = a10_q2_rd_f16_safe(bl);
    }

    template <int C>
    inline void decode_k64(threadgroup half* sW_row, uint sub4) const {
        const uint sh_sc = (sub4 >> 1u) * 4u;
        const uint sc0   = uint(bl[66u + uint(2 * C)]);
        const uint sc1   = uint(bl[67u + uint(2 * C)]);
        const float dl0  = d_f * (0.5f + float((sc0 >> sh_sc) & 0xFu)) * 0.25f;
        const float dl1  = d_f * (0.5f + float((sc1 >> sh_sc) & 0xFu)) * 0.25f;
        const uint q0    = uint(*reinterpret_cast<device const ushort*>(bl + 2u + 16u * uint(C) + 2u * sub4));
        const uint q1    = uint(*reinterpret_cast<device const ushort*>(bl + 10u + 16u * uint(C) + 2u * sub4));
        const uint64_t g0 = iq2xs_grid[q0 & 511u];
        const uint64_t g1 = iq2xs_grid[q1 & 511u];
        const uint s0 = uint(ksigns_iq2xs[q0 >> 9u]);
        const uint s1 = uint(ksigns_iq2xs[q1 >> 9u]);
        const half4 a0 = a10_q2_hsat4(float4(a10_q2_swar_neg4(uint(g0), s0)) * dl0);
        const half4 a1 = a10_q2_hsat4(float4(a10_q2_swar_neg4(uint(g0 >> 32ul), s0 >> 4u)) * dl0);
        const half4 b0 = a10_q2_hsat4(float4(a10_q2_swar_neg4(uint(g1), s1)) * dl1);
        const half4 b1 = a10_q2_hsat4(float4(a10_q2_swar_neg4(uint(g1 >> 32ul), s1 >> 4u)) * dl1);
        const uint o = 8u * sub4;
        *reinterpret_cast<threadgroup uint4*>(sW_row + o)       = a10_q2_pack_h8(a0, a1);
        *reinterpret_cast<threadgroup uint4*>(sW_row + 32u + o) = a10_q2_pack_h8(b0, b1);
    }
};

template <> struct Q2SbStateF16<A10_FMT_IQ2_S> {
    device const uchar* bl;
    float d_f;

    inline void load_sb(device const uchar* w_row_base, int sb, uint /*sub4*/) {
        bl  = w_row_base + ulong(sb) * 82ul;
        d_f = a10_q2_rd_f16_safe(bl);
    }

    template <int C>
    inline void decode_k64(threadgroup half* sW_row, uint sub4) const {
        const uint sh_sc = (sub4 >> 1u) * 4u;
        const uint sc0   = uint(bl[74u + uint(2 * C)]);
        const uint sc1   = uint(bl[75u + uint(2 * C)]);
        const float dl0  = d_f * (0.5f + float((sc0 >> sh_sc) & 0xFu)) * 0.25f;
        const float dl1  = d_f * (0.5f + float((sc1 >> sh_sc) & 0xFu)) * 0.25f;
        const uint qh0   = uint(bl[66u + uint(2 * C)]);
        const uint qh1   = uint(bl[67u + uint(2 * C)]);
        const uint idx0  = uint(bl[2u + 8u * uint(C) + sub4])  | (((qh0 >> (2u * sub4)) & 3u) << 8u);
        const uint idx1  = uint(bl[6u + 8u * uint(C) + sub4])  | (((qh1 >> (2u * sub4)) & 3u) << 8u);
        const uint s0    = uint(bl[34u + 8u * uint(C) + sub4]);
        const uint s1    = uint(bl[38u + 8u * uint(C) + sub4]);
        const uint64_t g0 = iq2s_grid[idx0];
        const uint64_t g1 = iq2s_grid[idx1];
        const half4 a0 = a10_q2_hsat4(float4(a10_q2_swar_neg4(uint(g0), s0)) * dl0);
        const half4 a1 = a10_q2_hsat4(float4(a10_q2_swar_neg4(uint(g0 >> 32ul), s0 >> 4u)) * dl0);
        const half4 b0 = a10_q2_hsat4(float4(a10_q2_swar_neg4(uint(g1), s1)) * dl1);
        const half4 b1 = a10_q2_hsat4(float4(a10_q2_swar_neg4(uint(g1 >> 32ul), s1 >> 4u)) * dl1);
        const uint o = 8u * sub4;
        *reinterpret_cast<threadgroup uint4*>(sW_row + o)       = a10_q2_pack_h8(a0, a1);
        *reinterpret_cast<threadgroup uint4*>(sW_row + 32u + o) = a10_q2_pack_h8(b0, b1);
    }
};

struct MoeA10MppArgs {
    device void* p[6];
    ulong up_off;
    ulong down_off;
    uint gu_row;
    uint d_row;
    uint n_embd;
    uint n_ff;
    float clamp_limit;
    uint pad;
};
static_assert(sizeof(MoeA10MppArgs) == 88, "MoeA10MppArgs size mismatch");

template <int ROWS>
static inline void a10_q2_store_h_tile_sg8(threadgroup const half* s_out_h, device half* dst,
                                           int row0, int m_rows, int f0, uint stride_cols, ushort tid) {
    const uint r_sub = uint(tid) >> 3u;
    const uint c8    = uint(tid) & 7u;
    const ulong s_u4 = ulong(stride_cols >> 3u);
    device uint4* dst4 = reinterpret_cast<device uint4*>(dst) + ulong(f0 >> 3);
    threadgroup const uint4* src4 = reinterpret_cast<threadgroup const uint4*>(s_out_h);
    if constexpr (ROWS <= 32) {
        if (int(r_sub) < m_rows) {
            dst4[ulong(row0 + int(r_sub)) * s_u4 + ulong(c8)] = src4[r_sub * 8u + c8];
        }
    } else {
#pragma clang loop unroll(full)
        for (uint rb = 0u; rb < uint(ROWS); rb += 32u) {
            const uint r = rb + r_sub;
            if (int(r) < m_rows) {
                dst4[ulong(row0 + int(r)) * s_u4 + ulong(c8)] = src4[r * 8u + c8];
            }
        }
    }
}

template <int TM> struct Q2Sg8TileCfg;
template <> struct Q2Sg8TileCfg<128> {
    enum : int { kSgM = 32, kSgN = 32, kActiveSgs = 8 };
    static inline int rm0(ushort sg) { return int(sg >> 1u) * 32; }
    static inline int cn0(ushort sg) { return int(sg & 1u) * 32; }
};
template <> struct Q2Sg8TileCfg<64> {
    enum : int { kSgM = 16, kSgN = 32, kActiveSgs = 8 };
    static inline int rm0(ushort sg) { return int(sg >> 1u) * 16; }
    static inline int cn0(ushort sg) { return int(sg & 1u) * 32; }
};
template <> struct Q2Sg8TileCfg<32> {
    enum : int { kSgM = 16, kSgN = 16, kActiveSgs = 8 };
    static inline int rm0(ushort sg) { return int(sg >> 2u) * 16; }
    static inline int cn0(ushort sg) { return int(sg & 3u) * 16; }
};
template <> struct Q2Sg8TileCfg<16> {
    enum : int { kSgM = 16, kSgN = 16, kActiveSgs = 4 };
    static inline int rm0(ushort /*sg*/) { return 0; }
    static inline int cn0(ushort sg) { return int(sg & 3u) * 16; }
};

template <int FMT, int TM>
static inline void a10_q2_gu_f16_tg_body(constant MoeA10MppArgs& a,
                                         threadgroup half* sX, threadgroup half* sW,
                                         int e, int row0, int m_rows, int f0, ushort tid, ushort sg) {
    constexpr int kSgM = Q2Sg8TileCfg<TM>::kSgM;
    constexpr int kSgN = Q2Sg8TileCfg<TM>::kSgN;
    constexpr int kAct = Q2Sg8TileCfg<TM>::kActiveSgs;
    const int rm0 = Q2Sg8TileCfg<TM>::rm0(sg);
    const int cn0 = Q2Sg8TileCfg<TM>::cn0(sg);
    const bool sg_active = (int(sg) < kAct) && (rm0 < m_rows);
    const int sg_rm0 = sg_active ? rm0 : 0;

    const int K = int(a.n_embd);
    const int n_sb = K >> 8;
    const uint w_row = uint(tid) >> 2u;
    const uint sub4  = uint(tid) & 3u;

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* E = table[e];
    device const uchar* g_row = E + ulong(f0 + int(w_row)) * ulong(a.gu_row);
    device const uchar* u_row = E + a.up_off + ulong(f0 + int(w_row)) * ulong(a.gu_row);

    const uint r_sub = uint(tid) >> 3u;
    const uint k8    = uint(tid) & 7u;
    const ulong k_u4 = ulong(K >> 3);
    device const int* srt_tok = static_cast<device const int*>(a.p[5]);
    device const uint4* xn4   = static_cast<device const uint4*>(a.p[1]);
    constexpr int kBands = (TM > 32) ? 2 : 1;
    int tok_b[kBands];
    device const uint4* xp_b[kBands];
#pragma clang loop unroll(full)
    for (int b = 0; b < kBands; ++b) {
        const int r = b * 32 + int(r_sub);
        tok_b[b] = (r < m_rows) ? srt_tok[row0 + r] : -1;
        xp_b[b]  = (tok_b[b] >= 0) ? (xn4 + ulong(tok_b[b]) * k_u4 + ulong(k8)) : xn4;
    }
    threadgroup uint4* sX4 = reinterpret_cast<threadgroup uint4*>(sX);

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tX(sX + sg_rm0 * 64, dextents<int32_t, 2>(64, kSgM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW(sW + cn0 * 64, dextents<int32_t, 2>(64, kSgN));
    constexpr auto desc = matmul2d_descriptor(kSgM, kSgN, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto accg = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(tX)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tW)>, float>();
    auto accu = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(tX)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tW)>, float>();
    if (sg_active) {
        for (uint16_t i = 0; i < accg.get_capacity(); ++i) {
            if (accg.is_valid_element(i)) { accg[i] = 0.0f; accu[i] = 0.0f; }
        }
    }

    threadgroup half* sW_row = sW + w_row * 64u;
#define A10_Q2_GU_TG_STEP(C) \
    { \
        const ulong k_off_u4 = ulong(sb * 32 + (C) * 8); \
        if constexpr (TM == 16) { \
            if (r_sub < 16u) sX4[r_sub * 8u + k8] = (tok_b[0] >= 0) ? xp_b[0][k_off_u4] : uint4(0u); \
        } else { \
            _Pragma("clang loop unroll(full)") \
            for (int b = 0; b < kBands; ++b) { \
                sX4[(uint(b) * 32u + r_sub) * 8u + k8] = (tok_b[b] >= 0) ? xp_b[b][k_off_u4] : uint4(0u); \
            } \
        } \
        sg_st.template decode_k64<C>(sW_row, sub4); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (sg_active) op.run(tX, tW, accg); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        su_st.template decode_k64<C>(sW_row, sub4); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (sg_active) op.run(tX, tW, accu); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        Q2SbStateF16<FMT> sg_st, su_st;
        sg_st.load_sb(g_row, sb, sub4);
        su_st.load_sb(u_row, sb, sub4);
        A10_Q2_GU_TG_STEP(0)
        A10_Q2_GU_TG_STEP(1)
        A10_Q2_GU_TG_STEP(2)
        A10_Q2_GU_TG_STEP(3)
    }
#undef A10_Q2_GU_TG_STEP

    const bool do_clamp = (a.clamp_limit > 0.0f && isfinite(a.clamp_limit));
    if (sg_active) {
        for (uint16_t i = 0; i < accg.get_capacity(); ++i) {
            if (accg.is_valid_element(i)) {
                const auto ix = accg.get_multidimensional_index(i);
                const int r = rm0 + int(ix[1]), c = cn0 + int(ix[0]);
                if (r < TM && c < 64) {
                    sX[r * 64 + c] = a10_q2_hsat(a10_q2_swiglu(accg[i], accu[i], do_clamp, a.clamp_limit));
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    a10_q2_store_h_tile_sg8<TM>(sX, static_cast<device half*>(a.p[2]), row0, m_rows, f0, a.n_ff, tid);
}

template <int FMT>
kernel void poly_a10_moe_gu_f16_tg(constant MoeA10MppArgs& a [[buffer(0)]],
                                   uint3 tg [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]],
                                   ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (tg.y >= static_cast<device const uint*>(a.p[4])[0]) return;
    threadgroup half sX[64 * 64];
    threadgroup half sW[64 * 64];
    const int4 tl = static_cast<device const int4*>(a.p[3])[tg.y];
    const int e = tl.x, row0 = tl.y, m_rows = tl.z, f0 = int(tg.x) * 64;
    if (m_rows <= 0) return;
    for (int sub = 0; sub < m_rows; sub += 64) {
        if (sub > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cur_m = min(64, m_rows - sub);
        const int cur_r0 = row0 + sub;
        if (cur_m <= 16)      a10_q2_gu_f16_tg_body<FMT, 16>(a, sX, sW, e, cur_r0, cur_m, f0, tid, sg);
        else if (cur_m <= 32) a10_q2_gu_f16_tg_body<FMT, 32>(a, sX, sW, e, cur_r0, cur_m, f0, tid, sg);
        else                  a10_q2_gu_f16_tg_body<FMT, 64>(a, sX, sW, e, cur_r0, cur_m, f0, tid, sg);
    }
}

template <int FMT, int TM>
static inline void a10_q2_gu_f16_dev_body(constant MoeA10MppArgs& a,
                                          threadgroup half* sG, threadgroup half* sU,
                                          int e, int row0, int m_rows, int f0, ushort tid, ushort sg) {
    constexpr int kSgM = Q2Sg8TileCfg<TM>::kSgM;
    constexpr int kSgN = Q2Sg8TileCfg<TM>::kSgN;
    constexpr int kAct = Q2Sg8TileCfg<TM>::kActiveSgs;
    const int rm0 = Q2Sg8TileCfg<TM>::rm0(sg);
    const int cn0 = Q2Sg8TileCfg<TM>::cn0(sg);
    const bool sg_active = (int(sg) < kAct) && (rm0 < m_rows);
    const int sg_rm0  = sg_active ? rm0 : 0;
    const int sg_rows = sg_active ? min(kSgM, m_rows - rm0) : 1;

    const int K = int(a.n_embd);
    const int n_sb = K >> 8;
    const uint w_row = uint(tid) >> 2u;
    const uint sub4  = uint(tid) & 3u;

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* E = table[e];
    device const uchar* g_row = E + ulong(f0 + int(w_row)) * ulong(a.gu_row);
    device const uchar* u_row = E + a.up_off + ulong(f0 + int(w_row)) * ulong(a.gu_row);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        static_cast<device half*>(a.p[1]) + ulong(row0 + sg_rm0) * ulong(K),
        dextents<int32_t, 2>(K, sg_rows));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tG(
        sG + cn0 * 64, dextents<int32_t, 2>(64, kSgN));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tU(
        sU + cn0 * 64, dextents<int32_t, 2>(64, kSgN));

    constexpr auto desc = matmul2d_descriptor(kSgM, kSgN, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto mA0 = tX.slice(0, 0);
    auto accg = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tG)>, float>();
    auto accu = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tU)>, float>();
    if (sg_active) {
        for (uint16_t i = 0; i < accg.get_capacity(); ++i) {
            if (accg.is_valid_element(i)) { accg[i] = 0.0f; accu[i] = 0.0f; }
        }
    }

    threadgroup half* sG_row = sG + w_row * 64u;
    threadgroup half* sU_row = sU + w_row * 64u;
#define A10_Q2_GU_DEV_STEP(C) \
    { \
        sg_st.template decode_k64<C>(sG_row, sub4); \
        su_st.template decode_k64<C>(sU_row, sub4); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (sg_active) { \
            auto mA = tX.slice(sb * 256 + (C) * 64, 0); \
            op.run(mA, tG, accg); \
            op.run(mA, tU, accu); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        Q2SbStateF16<FMT> sg_st, su_st;
        sg_st.load_sb(g_row, sb, sub4);
        su_st.load_sb(u_row, sb, sub4);
        A10_Q2_GU_DEV_STEP(0)
        A10_Q2_GU_DEV_STEP(1)
        A10_Q2_GU_DEV_STEP(2)
        A10_Q2_GU_DEV_STEP(3)
    }
#undef A10_Q2_GU_DEV_STEP

    const bool do_clamp = (a.clamp_limit > 0.0f && isfinite(a.clamp_limit));
    if (sg_active) {
        for (uint16_t i = 0; i < accg.get_capacity(); ++i) {
            if (accg.is_valid_element(i)) {
                const auto ix = accg.get_multidimensional_index(i);
                const int r = rm0 + int(ix[1]), c = cn0 + int(ix[0]);
                if (r < TM && c < 64) {
                    const half hv = a10_q2_hsat(a10_q2_swiglu(accg[i], accu[i], do_clamp, a.clamp_limit));
                    if constexpr (TM <= 64) {
                        sG[r * 64 + c] = hv;
                    } else {
                        if (r < 64) sG[r * 64 + c] = hv;
                        else        sU[(r - 64) * 64 + c] = hv;
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* hs = static_cast<device half*>(a.p[2]);
    if constexpr (TM <= 64) {
        a10_q2_store_h_tile_sg8<TM>(sG, hs, row0, m_rows, f0, a.n_ff, tid);
    } else {
        a10_q2_store_h_tile_sg8<64>(sG, hs, row0, 64, f0, a.n_ff, tid);
        a10_q2_store_h_tile_sg8<64>(sU, hs, row0 + 64, m_rows - 64, f0, a.n_ff, tid);
    }
}

template <int FMT>
kernel void poly_a10_moe_gu_f16_dev(constant MoeA10MppArgs& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (tg.y >= static_cast<device const uint*>(a.p[4])[0]) return;
    threadgroup half sG[64 * 64];
    threadgroup half sU[64 * 64];
    const int4 tl = static_cast<device const int4*>(a.p[3])[tg.y];
    const int e = tl.x, row0 = tl.y, m_rows = tl.z, f0 = int(tg.x) * 64;
    if (m_rows <= 0) return;
    if (m_rows <= 16)      a10_q2_gu_f16_dev_body<FMT, 16>(a, sG, sU, e, row0, m_rows, f0, tid, sg);
    else if (m_rows <= 32) a10_q2_gu_f16_dev_body<FMT, 32>(a, sG, sU, e, row0, m_rows, f0, tid, sg);
    else if (m_rows <= 64) a10_q2_gu_f16_dev_body<FMT, 64>(a, sG, sU, e, row0, m_rows, f0, tid, sg);
    else                   a10_q2_gu_f16_dev_body<FMT, 128>(a, sG, sU, e, row0, m_rows, f0, tid, sg);
}

template <int FMT, int TM>
static inline void a10_q2_down_f16_body(constant MoeA10MppArgs& a, threadgroup half* sW,
                                        int e, int row0, int m_rows, int f0, ushort tid, ushort sg) {
    constexpr int kSgM = Q2Sg8TileCfg<TM>::kSgM;
    constexpr int kSgN = Q2Sg8TileCfg<TM>::kSgN;
    constexpr int kAct = Q2Sg8TileCfg<TM>::kActiveSgs;
    const int rm0 = Q2Sg8TileCfg<TM>::rm0(sg);
    const int cn0 = Q2Sg8TileCfg<TM>::cn0(sg);
    const bool sg_active = (int(sg) < kAct) && (rm0 < m_rows);
    const int sg_rm0  = sg_active ? rm0 : 0;
    const int sg_rows = sg_active ? min(kSgM, m_rows - rm0) : 1;

    const int K = int(a.n_ff);
    const int n_sb = K >> 8;
    const uint w_row = uint(tid) >> 2u;
    const uint sub4  = uint(tid) & 3u;

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* w_row_base = table[e] + a.down_off + ulong(f0 + int(w_row)) * ulong(a.d_row);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tH(
        static_cast<device half*>(a.p[1]) + ulong(row0 + sg_rm0) * ulong(K),
        dextents<int32_t, 2>(K, sg_rows));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW(
        sW + cn0 * 64, dextents<int32_t, 2>(64, kSgN));

    constexpr auto desc = matmul2d_descriptor(kSgM, kSgN, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto mA0 = tH.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tW)>, float>();
    if (sg_active) {
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
    }

    threadgroup half* sW_row = sW + w_row * 64u;
#define A10_Q2_DN_F16_STEP(C) \
    { \
        st.template decode_k64<C>(sW_row, sub4); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (sg_active) { \
            auto mA = tH.slice(sb * 256 + (C) * 64, 0); \
            op.run(mA, tW, acc); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        Q2SbStateF16<FMT> st;
        st.load_sb(w_row_base, sb, sub4);
        A10_Q2_DN_F16_STEP(0)
        A10_Q2_DN_F16_STEP(1)
        A10_Q2_DN_F16_STEP(2)
        A10_Q2_DN_F16_STEP(3)
    }
#undef A10_Q2_DN_F16_STEP

    device half* ye_h = static_cast<device half*>(a.p[2]);
    if constexpr (TM <= 64) {
        if (sg_active) {
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto ix = acc.get_multidimensional_index(i);
                    const int r = rm0 + int(ix[1]), c = cn0 + int(ix[0]);
                    if (r < TM && c < 64) sW[r * 64 + c] = a10_q2_hsat(acc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a10_q2_store_h_tile_sg8<TM>(sW, ye_h, row0, m_rows, f0, a.n_embd, tid);
    } else {
        if (sg < 4u) {
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto ix = acc.get_multidimensional_index(i);
                    const int r = rm0 + int(ix[1]), c = cn0 + int(ix[0]);
                    if (r < 64 && c < 64) sW[r * 64 + c] = a10_q2_hsat(acc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a10_q2_store_h_tile_sg8<64>(sW, ye_h, row0, 64, f0, a.n_embd, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 4u && sg_active) {
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto ix = acc.get_multidimensional_index(i);
                    const int r = (rm0 - 64) + int(ix[1]), c = cn0 + int(ix[0]);
                    if (r >= 0 && r < 64 && c < 64) sW[r * 64 + c] = a10_q2_hsat(acc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a10_q2_store_h_tile_sg8<64>(sW, ye_h, row0 + 64, m_rows - 64, f0, a.n_embd, tid);
    }
}

template <int FMT>
kernel void poly_a10_moe_down_f16(constant MoeA10MppArgs& a [[buffer(0)]],
                                  uint3 tg [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (tg.y >= static_cast<device const uint*>(a.p[4])[0]) return;
    threadgroup half sW[64 * 64];
    const int4 tl = static_cast<device const int4*>(a.p[3])[tg.y];
    const int e = tl.x, row0 = tl.y, m_rows = tl.z, f0 = int(tg.x) * 64;
    if (m_rows <= 0) return;
    if (m_rows <= 16)      a10_q2_down_f16_body<FMT, 16>(a, sW, e, row0, m_rows, f0, tid, sg);
    else if (m_rows <= 32) a10_q2_down_f16_body<FMT, 32>(a, sW, e, row0, m_rows, f0, tid, sg);
    else if (m_rows <= 64) a10_q2_down_f16_body<FMT, 64>(a, sW, e, row0, m_rows, f0, tid, sg);
    else                   a10_q2_down_f16_body<FMT, 128>(a, sW, e, row0, m_rows, f0, tid, sg);
}

template <int ROWS>
static inline void a10_q2_store_h_tile_sg2(threadgroup const half* s_out_h, device half* dst,
                                           int row0, int m_rows, int f0, uint stride_cols, ushort tid) {
    const uint r_sub = uint(tid) >> 1u;   // 0..31
    const uint c8    = uint(tid) & 1u;    // 0..1
    const ulong s_u4 = ulong(stride_cols >> 3u);
    device uint4* dst4 = reinterpret_cast<device uint4*>(dst) + ulong(f0 >> 3);
    threadgroup const uint4* src4 = reinterpret_cast<threadgroup const uint4*>(s_out_h);
    if constexpr (ROWS <= 32) {
        if (int(r_sub) < m_rows) {
            dst4[ulong(row0 + int(r_sub)) * s_u4 + ulong(c8)] = src4[r_sub * 2u + c8];
        }
    } else {
#pragma clang loop unroll(full)
        for (uint rb = 0u; rb < uint(ROWS); rb += 32u) {
            const uint r = rb + r_sub;
            if (int(r) < m_rows) {
                dst4[ulong(row0 + int(r)) * s_u4 + ulong(c8)] = src4[r * 2u + c8];
            }
        }
    }
}

template <int FMT>
static inline void a10_q2_gu_f16_dev_tn16_tm16(constant MoeA10MppArgs& a,
                                               threadgroup half* sG, threadgroup half* sU,
                                               int e, int row0, int m_rows, int f0, ushort tid, ushort sg) {
    const bool is_u = (sg == 1u);
    const int K = int(a.n_embd);
    const int n_sb = K >> 8;
    const uint w_row = uint(tid) >> 2u;   // 0..15
    const uint sub4  = uint(tid) & 3u;    // 0..3

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* E = table[e];
    device const uchar* g_row = E + ulong(f0 + int(w_row)) * ulong(a.gu_row);
    device const uchar* u_row = E + a.up_off + ulong(f0 + int(w_row)) * ulong(a.gu_row);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        static_cast<device half*>(a.p[1]) + ulong(row0) * ulong(K),
        dextents<int32_t, 2>(K, m_rows));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW(
        is_u ? sU : sG, dextents<int32_t, 2>(64, 16));

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tW)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    threadgroup half* sG_row = sG + w_row * 64u;
    threadgroup half* sU_row = sU + w_row * 64u;
#define A10_Q2_GU_TN16_STEP16(C) \
    { \
        sg_st.template decode_k64<C>(sG_row, sub4); \
        su_st.template decode_k64<C>(sU_row, sub4); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        auto mA = tX.slice(sb * 256 + (C) * 64, 0); \
        op.run(mA, tW, acc); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        Q2SbStateF16<FMT> sg_st, su_st;
        sg_st.load_sb(g_row, sb, sub4);
        su_st.load_sb(u_row, sb, sub4);
        A10_Q2_GU_TN16_STEP16(0)
        A10_Q2_GU_TN16_STEP16(1)
        A10_Q2_GU_TN16_STEP16(2)
        A10_Q2_GU_TN16_STEP16(3)
    }
#undef A10_Q2_GU_TN16_STEP16

    threadgroup float* fG = reinterpret_cast<threadgroup float*>(sG);
    threadgroup float* fU = reinterpret_cast<threadgroup float*>(sU);
    threadgroup float* fDst = is_u ? fU : fG;
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto ix = acc.get_multidimensional_index(i);
            const int r = int(ix[1]), c = int(ix[0]);
            if (r < 16 && c < 16) fDst[r * 16 + c] = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool do_clamp = (a.clamp_limit > 0.0f && isfinite(a.clamp_limit));
    if (uint(tid) < 32u) {
        const uint r  = uint(tid) >> 1u;
        const uint c8 = uint(tid) & 1u;
        if (int(r) < m_rows) {
            const uint base = r * 16u + c8 * 8u;
            half4 lo, hi;
            lo.x = a10_q2_hsat(a10_q2_swiglu(fG[base + 0u], fU[base + 0u], do_clamp, a.clamp_limit));
            lo.y = a10_q2_hsat(a10_q2_swiglu(fG[base + 1u], fU[base + 1u], do_clamp, a.clamp_limit));
            lo.z = a10_q2_hsat(a10_q2_swiglu(fG[base + 2u], fU[base + 2u], do_clamp, a.clamp_limit));
            lo.w = a10_q2_hsat(a10_q2_swiglu(fG[base + 3u], fU[base + 3u], do_clamp, a.clamp_limit));
            hi.x = a10_q2_hsat(a10_q2_swiglu(fG[base + 4u], fU[base + 4u], do_clamp, a.clamp_limit));
            hi.y = a10_q2_hsat(a10_q2_swiglu(fG[base + 5u], fU[base + 5u], do_clamp, a.clamp_limit));
            hi.z = a10_q2_hsat(a10_q2_swiglu(fG[base + 6u], fU[base + 6u], do_clamp, a.clamp_limit));
            hi.w = a10_q2_hsat(a10_q2_swiglu(fG[base + 7u], fU[base + 7u], do_clamp, a.clamp_limit));
            const ulong s_u4 = ulong(a.n_ff >> 3u);
            device uint4* dst4 = reinterpret_cast<device uint4*>(static_cast<device half*>(a.p[2])) + ulong(f0 >> 3);
            dst4[ulong(row0 + int(r)) * s_u4 + ulong(c8)] = a10_q2_pack_h8(lo, hi);
        }
    }
}

template <int FMT, int TM>
static inline void a10_q2_gu_f16_dev_tn16_hi(constant MoeA10MppArgs& a,
                                             threadgroup half* sG, threadgroup half* sU,
                                             int e, int row0, int m_rows, int f0, ushort tid, ushort sg) {
    constexpr int kSgM = TM / 2;
    const int rm0 = int(sg) * kSgM;
    const bool sg_active = (rm0 < m_rows);
    const int sg_rm0  = sg_active ? rm0 : 0;
    const int sg_rows = sg_active ? min(kSgM, m_rows - rm0) : 1;

    const int K = int(a.n_embd);
    const int n_sb = K >> 8;
    const uint w_row = uint(tid) >> 2u;
    const uint sub4  = uint(tid) & 3u;

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* E = table[e];
    device const uchar* g_row = E + ulong(f0 + int(w_row)) * ulong(a.gu_row);
    device const uchar* u_row = E + a.up_off + ulong(f0 + int(w_row)) * ulong(a.gu_row);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        static_cast<device half*>(a.p[1]) + ulong(row0 + sg_rm0) * ulong(K),
        dextents<int32_t, 2>(K, sg_rows));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tG(sG, dextents<int32_t, 2>(64, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tU(sU, dextents<int32_t, 2>(64, 16));

    constexpr auto desc = matmul2d_descriptor(kSgM, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto mA0 = tX.slice(0, 0);
    auto accg = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tG)>, float>();
    auto accu = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tU)>, float>();
    if (sg_active) {
        for (uint16_t i = 0; i < accg.get_capacity(); ++i) {
            if (accg.is_valid_element(i)) { accg[i] = 0.0f; accu[i] = 0.0f; }
        }
    }

    threadgroup half* sG_row = sG + w_row * 64u;
    threadgroup half* sU_row = sU + w_row * 64u;
#define A10_Q2_GU_TN16_STEPH(C) \
    { \
        sg_st.template decode_k64<C>(sG_row, sub4); \
        su_st.template decode_k64<C>(sU_row, sub4); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (sg_active) { \
            auto mA = tX.slice(sb * 256 + (C) * 64, 0); \
            op.run(mA, tG, accg); \
            op.run(mA, tU, accu); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        Q2SbStateF16<FMT> sg_st, su_st;
        sg_st.load_sb(g_row, sb, sub4);
        su_st.load_sb(u_row, sb, sub4);
        A10_Q2_GU_TN16_STEPH(0)
        A10_Q2_GU_TN16_STEPH(1)
        A10_Q2_GU_TN16_STEPH(2)
        A10_Q2_GU_TN16_STEPH(3)
    }
#undef A10_Q2_GU_TN16_STEPH

    const bool do_clamp = (a.clamp_limit > 0.0f && isfinite(a.clamp_limit));
    if (sg_active) {
        for (uint16_t i = 0; i < accg.get_capacity(); ++i) {
            if (accg.is_valid_element(i)) {
                const auto ix = accg.get_multidimensional_index(i);
                const int r = rm0 + int(ix[1]), c = int(ix[0]);
                if (r < TM && c < 16) {
                    const half hv = a10_q2_hsat(a10_q2_swiglu(accg[i], accu[i], do_clamp, a.clamp_limit));
                    if constexpr (TM <= 64) {
                        sG[r * 16 + c] = hv;
                    } else {
                        if (r < 64) sG[r * 16 + c] = hv;
                        else        sU[(r - 64) * 16 + c] = hv;
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* hs = static_cast<device half*>(a.p[2]);
    if constexpr (TM <= 64) {
        a10_q2_store_h_tile_sg2<TM>(sG, hs, row0, m_rows, f0, a.n_ff, tid);
    } else {
        a10_q2_store_h_tile_sg2<64>(sG, hs, row0, 64, f0, a.n_ff, tid);
        a10_q2_store_h_tile_sg2<64>(sU, hs, row0 + 64, m_rows - 64, f0, a.n_ff, tid);
    }
}

template <int FMT>
kernel void poly_a10_moe_gu_f16_dev_tn16(constant MoeA10MppArgs& a [[buffer(0)]],
                                         uint3 tg [[threadgroup_position_in_grid]],
                                         ushort tid [[thread_index_in_threadgroup]],
                                         ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (tg.y >= static_cast<device const uint*>(a.p[4])[0]) return;
    alignas(16) threadgroup half sG[16 * 64];
    alignas(16) threadgroup half sU[16 * 64];
    const int4 tl = static_cast<device const int4*>(a.p[3])[tg.y];
    const int e = tl.x, row0 = tl.y, m_rows = tl.z, f0 = int(tg.x) * 16;
    if (m_rows <= 0) return;
    if (m_rows <= 16)      a10_q2_gu_f16_dev_tn16_tm16<FMT>(a, sG, sU, e, row0, m_rows, f0, tid, sg);
    else if (m_rows <= 32) a10_q2_gu_f16_dev_tn16_hi<FMT, 32>(a, sG, sU, e, row0, m_rows, f0, tid, sg);
    else if (m_rows <= 64) a10_q2_gu_f16_dev_tn16_hi<FMT, 64>(a, sG, sU, e, row0, m_rows, f0, tid, sg);
    else                   a10_q2_gu_f16_dev_tn16_hi<FMT, 128>(a, sG, sU, e, row0, m_rows, f0, tid, sg);
}

template <int FMT, int TM_SG>
static inline void a10_q2_gu_f16_dev_tn16_k256_seq(constant MoeA10MppArgs& a,
                                                   threadgroup half* sG, threadgroup half* sU,
                                                   int e, int row0, int cur_m, int f0, ushort tid, ushort sg) {
    const bool is_u      = (sg >= 2u);
    const int m_sg       = int(sg & 1u);
    const int rm0        = m_sg * TM_SG;
    const bool sg_active = (rm0 < cur_m);
    const int sg_rm0     = sg_active ? rm0 : 0;
    const int sg_rows    = sg_active ? min(TM_SG, cur_m - rm0) : 1;
    const int K          = int(a.n_embd);
    const int n_sb       = K >> 8;
    const uint local_tid = uint(tid) & 63u;
    const uint w_row     = local_tid >> 2u;   // 0..15
    const uint sub4      = local_tid & 3u;    // 0..3

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* E = table[e];
    device const uchar* my_row = E + (is_u ? a.up_off : 0ul) + ulong(f0 + int(w_row)) * ulong(a.gu_row);
    threadgroup half* sW_mine = is_u ? sU : sG;
    threadgroup half* my_base = sW_mine + w_row * 64u;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        static_cast<device half*>(a.p[1]) + ulong(row0 + sg_rm0) * ulong(K),
        dextents<int32_t, 2>(K, sg_rows));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW0(sW_mine + 0,    dextents<int32_t, 2>(64, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW1(sW_mine + 1024, dextents<int32_t, 2>(64, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW2(sW_mine + 2048, dextents<int32_t, 2>(64, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW3(sW_mine + 3072, dextents<int32_t, 2>(64, 16));

    constexpr auto desc = matmul2d_descriptor(TM_SG, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tW0)>, float>();
    if (sg_active) {
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        Q2SbStateF16<FMT> st;
        st.load_sb(my_row, sb, sub4);
        st.template decode_k64<0>(my_base + 0u,    sub4);
        st.template decode_k64<1>(my_base + 1024u, sub4);
        st.template decode_k64<2>(my_base + 2048u, sub4);
        st.template decode_k64<3>(my_base + 3072u, sub4);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            auto m0 = tX.slice(sb * 256 + 0,   0);
            auto m1 = tX.slice(sb * 256 + 64,  0);
            auto m2 = tX.slice(sb * 256 + 128, 0);
            auto m3 = tX.slice(sb * 256 + 192, 0);
            op.run(m0, tW0, acc);
            op.run(m1, tW1, acc);
            op.run(m2, tW2, acc);
            op.run(m3, tW3, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* fG = reinterpret_cast<threadgroup float*>(sG);
    threadgroup float* fU = reinterpret_cast<threadgroup float*>(sU);
    threadgroup float* fDst = is_u ? fU : fG;
    if (sg_active) {
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const auto ix = acc.get_multidimensional_index(i);
                const int r = rm0 + int(ix[1]), c = int(ix[0]);
                if (r < cur_m && c < 16) fDst[r * 16 + c] = acc[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool do_clamp = (a.clamp_limit > 0.0f && isfinite(a.clamp_limit));
    const ulong s_u4 = ulong(a.n_ff >> 3u);
    device uint4* dst4 = reinterpret_cast<device uint4*>(static_cast<device half*>(a.p[2])) + ulong(f0 >> 3);
    for (int r8 = int(tid); r8 < cur_m * 2; r8 += 128) {
        const int r  = r8 >> 1;
        const int c8 = r8 & 1;
        const uint base = uint(r * 16 + c8 * 8);
        half4 lo, hi;
        lo.x = a10_q2_hsat(a10_q2_swiglu(fG[base + 0u], fU[base + 0u], do_clamp, a.clamp_limit));
        lo.y = a10_q2_hsat(a10_q2_swiglu(fG[base + 1u], fU[base + 1u], do_clamp, a.clamp_limit));
        lo.z = a10_q2_hsat(a10_q2_swiglu(fG[base + 2u], fU[base + 2u], do_clamp, a.clamp_limit));
        lo.w = a10_q2_hsat(a10_q2_swiglu(fG[base + 3u], fU[base + 3u], do_clamp, a.clamp_limit));
        hi.x = a10_q2_hsat(a10_q2_swiglu(fG[base + 4u], fU[base + 4u], do_clamp, a.clamp_limit));
        hi.y = a10_q2_hsat(a10_q2_swiglu(fG[base + 5u], fU[base + 5u], do_clamp, a.clamp_limit));
        hi.z = a10_q2_hsat(a10_q2_swiglu(fG[base + 6u], fU[base + 6u], do_clamp, a.clamp_limit));
        hi.w = a10_q2_hsat(a10_q2_swiglu(fG[base + 7u], fU[base + 7u], do_clamp, a.clamp_limit));
        dst4[ulong(row0 + r) * s_u4 + ulong(c8)] = a10_q2_pack_h8(lo, hi);
    }
}

template <int FMT>
kernel void poly_a10_moe_gu_f16_dev_tn16_k256(constant MoeA10MppArgs& a [[buffer(0)]],
                                              uint3 tg [[threadgroup_position_in_grid]],
                                              ushort tid [[thread_index_in_threadgroup]],
                                              ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (tg.y >= static_cast<device const uint*>(a.p[4])[0]) return;
    alignas(16) threadgroup half sG[4 * 16 * 64];
    alignas(16) threadgroup half sU[4 * 16 * 64];
    const int4 tl = static_cast<device const int4*>(a.p[3])[tg.y];
    const int e = tl.x, row0 = tl.y, m_rows = tl.z, f0 = int(tg.x) * 16;
    if (m_rows <= 0) return;
    for (int sub = 0; sub < m_rows; sub += 128) {
        if (sub > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cur_m  = min(128, m_rows - sub);
        const int cur_r0 = row0 + sub;
        if (cur_m <= 32)      a10_q2_gu_f16_dev_tn16_k256_seq<FMT, 16>(a, sG, sU, e, cur_r0, cur_m, f0, tid, sg);
        else if (cur_m <= 64) a10_q2_gu_f16_dev_tn16_k256_seq<FMT, 32>(a, sG, sU, e, cur_r0, cur_m, f0, tid, sg);
        else                  a10_q2_gu_f16_dev_tn16_k256_seq<FMT, 64>(a, sG, sU, e, cur_r0, cur_m, f0, tid, sg);
    }
}

#define A10_MOE_Q2_F16_INST(nm, FMT) \
    template [[host_name("poly_a10_moe_gu_f16_tg_" #nm)]]        kernel decltype(poly_a10_moe_gu_f16_tg<FMT>)        poly_a10_moe_gu_f16_tg<FMT>; \
    template [[host_name("poly_a10_moe_gu_f16_dev_" #nm)]]       kernel decltype(poly_a10_moe_gu_f16_dev<FMT>)       poly_a10_moe_gu_f16_dev<FMT>; \
    template [[host_name("poly_a10_moe_gu_f16_dev_tn16_" #nm)]]  kernel decltype(poly_a10_moe_gu_f16_dev_tn16<FMT>)  poly_a10_moe_gu_f16_dev_tn16<FMT>; \
    template [[host_name("poly_a10_moe_gu_f16_dev_tn16_k256_" #nm)]] kernel decltype(poly_a10_moe_gu_f16_dev_tn16_k256<FMT>) poly_a10_moe_gu_f16_dev_tn16_k256<FMT>; \
    template [[host_name("poly_a10_moe_down_f16_" #nm)]]         kernel decltype(poly_a10_moe_down_f16<FMT>)         poly_a10_moe_down_f16<FMT>;

A10_MOE_Q2_F16_INST(q2_K, A10_FMT_Q2_K)
A10_MOE_Q2_F16_INST(iq2_xxs, A10_FMT_IQ2_XXS)
A10_MOE_Q2_F16_INST(iq2_xs, A10_FMT_IQ2_XS)
A10_MOE_Q2_F16_INST(iq2_s, A10_FMT_IQ2_S)
#undef A10_MOE_Q2_F16_INST
