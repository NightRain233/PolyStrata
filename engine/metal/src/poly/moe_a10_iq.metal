// metal/src/poly/moe_a10_iq.metal - Apple10 Metal 4 Routed MoE Decode Kernels for Low-Bit Quants:
//   - Formats: Q2_K (10), Q3_K (11), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23)
//   - Pure 2-dispatch standalone GU -> Down (zero coherent(device) L1 bypass, zero spin-wait, zero device atomics,
//     zero deadlock fallback) split into 3 occupancy-maximized regimes per format:
//       * _r1 (n_tok == 1 / No-Draft): 0 B TGSM, 0 NAX, pure m==1 SIMT (128 th / 4 SGs, GU 16-row 4-SB parallel,
//         Down 32-row 8x mid_h preload reuse + float4 stores)
//       * _r8 (2 <= n_tok <= 8 / DFlash2): lean TM=8 NAX only (no TM=16 register blowup; GU 256 th / 4 KiB TGSM,
//         Down 128 th / 2 KiB TGSM / 32-row with 100% 4-SG active NAX) + m==1 SIMT
//       * _mb (n_tok >= 9 / Midbatch & Tree16): TM=8 (rm<=8) + TM=16 (rm>8) NAX (GU 256 th / 8 KiB TGSM,
//         Down 128 th / 4 KiB TGSM / 32-row 100% 4-SG active NAX) + m==1 SIMT
//   - Exact FP32 dot accumulation in SIMT (zero FP16 intermediate overflow even for IQ4_XS [-127..113] and IQ3_S).
//
// Compiled with <metal_stdlib>, <MetalPerformancePrimitives/MetalPerformancePrimitives.h>, and
// strata-quant-common.h (GGML_COMMON_DECL_METAL + GGML_COMMON_IMPL_METAL) prepended by moe_a10.cpp.

#define IQ_FMT_Q2_K    10
#define IQ_FMT_Q3_K    11
#define IQ_FMT_IQ2_XXS 16
#define IQ_FMT_IQ2_XS  17
#define IQ_FMT_IQ3_XXS 18
#define IQ_FMT_IQ3_S   21
#define IQ_FMT_IQ2_S   22
#define IQ_FMT_IQ4_XS  23

struct MmvqIdsGroup {
    int n_groups;
    int expert_id[256];
    int start[257];
    int member[256];
};
static_assert(sizeof(MmvqIdsGroup) == 3080, "MmvqIdsGroup size mismatch");

struct MoeA10Args {
    device void* p[4];   // 0: table, 1: grp, 2: x_in (x_h or mid_h), 3: y_out (mid_h or d_out)
    ulong row_bytes;
    ulong w_off;         // gu: gate_off (0), down: down_off (L.gu2())
    ulong up_off;        // gu: up_off (L.gu_bytes), down: 0
    int ni;
    int no;
    int n_groups_cap;
    int n_used;
};
static_assert(sizeof(MoeA10Args) == 72, "MoeA10Args size mismatch");

static constant half iq_kvalues_iq4nl_h[16] = {
    -127.0h, -104.0h, -83.0h, -65.0h, -49.0h, -35.0h, -22.0h, -10.0h,
       1.0h,   13.0h,  25.0h,  38.0h,  53.0h,  69.0h,  89.0h, 113.0h,
};

template <int FMT>
static constexpr ulong iq_sb_bytes() {
    if constexpr (FMT == IQ_FMT_Q2_K)    return 84ul;
    if constexpr (FMT == IQ_FMT_Q3_K)    return 110ul;
    if constexpr (FMT == IQ_FMT_IQ2_XXS) return 66ul;
    if constexpr (FMT == IQ_FMT_IQ2_XS)  return 74ul;
    if constexpr (FMT == IQ_FMT_IQ3_XXS) return 98ul;
    if constexpr (FMT == IQ_FMT_IQ3_S)   return 110ul;
    if constexpr (FMT == IQ_FMT_IQ2_S)   return 82ul;
    return 136ul;  // IQ4_XS
}

static inline half iq_hsat(float v) { return half(clamp(v, -65504.0f, 65504.0f)); }

static inline float iq_swiglu(float g, float u) {
    const float gc = max(g, -80.0f);
    return ((g > -80.0f) ? (g / (1.0f + exp(-gc))) : 0.0f) * u;
}

// Safe 2B-aligned 32-bit load (required for 66/74/82/84/98/110 B blocks at odd superblock counts).
static inline uint iq_rd32(device const uchar* p) {
    device const ushort* s = reinterpret_cast<device const ushort*>(p);
    return uint(s[0]) | (uint(s[1]) << 16u);
}

static inline float iq_rdh(device const uchar* p) {
    return float(*reinterpret_cast<device const half*>(p));
}

static inline uint iq_s8_7bit(uint v7) {
    const uint x = v7 & 0x7Fu;
    return x | ((popcount(x) & 1u) << 7u);
}

// Carry-free SWAR sign flip for 4 codebook bytes in [0, 127] (safe even if a byte is 0).
static inline char4 iq_swar_neg4(uint g_u32, uint sign_nib) {
    const uint sbits = ((sign_nib & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint smask = sbits * 0xFFu;
    return as_type<char4>(g_u32 ^ smask) + as_type<char4>(sbits);
}

static inline float iq_h4_sum(half4 v) {
    return (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
}

static inline float iq_fdot16_c4(char4 w0, char4 w1, char4 w2, char4 w3,
                                 half4 x0, half4 x1, half4 x2, half4 x3) {
    return (dot(float4(w0), float4(x0)) + dot(float4(w1), float4(x1)))
         + (dot(float4(w2), float4(x2)) + dot(float4(w3), float4(x3)));
}

static inline float iq_fdot16_f4(float4 w0, float4 w1, float4 w2, float4 w3,
                                 half4 x0, half4 x1, half4 x2, half4 x3) {
    return (dot(w0, float4(x0)) + dot(w1, float4(x1)))
         + (dot(w2, float4(x2)) + dot(w3, float4(x3)));
}

static inline float2 iq_q3k_sub_scales(device const uchar* bl, uint sub) {
    const uint s_lo = iq_rd32(bl + 96u + 4u * ((sub >> 1u) & 1u));
    const uint s2   = iq_rd32(bl + 104u);
    const uint sc_w = ((s_lo >> (sub & 4u)) & 0x0F0F0F0Fu)
                    | (((s2 >> (sub & 6u)) & 0x03030303u) << 4u);
    const uint sh = 16u * (sub & 1u);
    const float d_f = iq_rdh(bl + 108u);
    return float2(d_f * float(int((sc_w >> sh) & 0xFFu) - 32),
                  d_f * float(int((sc_w >> (sh + 8u)) & 0xFFu) - 32));
}

// ====================================================================================================================
// ---- 1A. Exact-FP32 32-Element Sub-Block Dot (GU m == 1, 4-SB Parallel, 1x Header Read) ----------------------------
// ====================================================================================================================

template <int FMT>
static inline float iq_dot32_m1(device const uchar* bl, uint sub,
                                const thread half4 (&x)[8], float sx0, float sx1) {
    if constexpr (FMT == IQ_FMT_Q2_K) {
        const float d_f  = iq_rdh(bl + 80u);
        const float dm_f = iq_rdh(bl + 82u);
        const uint sc0   = uint(bl[2u * sub]);
        const uint sc1   = uint(bl[2u * sub + 1u]);
        const float dl0  = d_f * float(sc0 & 0xFu), nm0 = -(dm_f * float(sc0 >> 4u));
        const float dl1  = d_f * float(sc1 & 0xFu), nm1 = -(dm_f * float(sc1 >> 4u));
        device const uchar* qp = bl + 16u + 32u * (sub >> 2u);
        const uint sh = 2u * (sub & 3u);
        const float p0 = iq_fdot16_f4(
            float4(as_type<uchar4>((iq_rd32(qp +  0u) >> sh) & 0x03030303u)),
            float4(as_type<uchar4>((iq_rd32(qp +  4u) >> sh) & 0x03030303u)),
            float4(as_type<uchar4>((iq_rd32(qp +  8u) >> sh) & 0x03030303u)),
            float4(as_type<uchar4>((iq_rd32(qp + 12u) >> sh) & 0x03030303u)),
            x[0], x[1], x[2], x[3]);
        const float p1 = iq_fdot16_f4(
            float4(as_type<uchar4>((iq_rd32(qp + 16u) >> sh) & 0x03030303u)),
            float4(as_type<uchar4>((iq_rd32(qp + 20u) >> sh) & 0x03030303u)),
            float4(as_type<uchar4>((iq_rd32(qp + 24u) >> sh) & 0x03030303u)),
            float4(as_type<uchar4>((iq_rd32(qp + 28u) >> sh) & 0x03030303u)),
            x[4], x[5], x[6], x[7]);
        return fma(dl0, p0, fma(nm0, sx0, fma(dl1, p1, nm1 * sx1)));
    } else if constexpr (FMT == IQ_FMT_IQ2_XXS) {
        const float d_f = iq_rdh(bl);
        const uint q_g  = iq_rd32(bl + 2u + 8u * sub);
        const uint q_s  = iq_rd32(bl + 6u + 8u * sub);
        const float dl  = d_f * (0.5f + float(q_s >> 28u)) * 0.25f;
        const uint64_t g0 = iq2xxs_grid[q_g & 0xFFu];
        const uint64_t g1 = iq2xxs_grid[(q_g >> 8u) & 0xFFu];
        const uint64_t g2 = iq2xxs_grid[(q_g >> 16u) & 0xFFu];
        const uint64_t g3 = iq2xxs_grid[q_g >> 24u];
        const uint s0 = iq_s8_7bit(q_s), s1 = iq_s8_7bit(q_s >> 7u);
        const uint s2 = iq_s8_7bit(q_s >> 14u), s3 = iq_s8_7bit(q_s >> 21u);
        const float p0 = iq_fdot16_c4(
            iq_swar_neg4(uint(g0), s0), iq_swar_neg4(uint(g0 >> 32ul), s0 >> 4u),
            iq_swar_neg4(uint(g1), s1), iq_swar_neg4(uint(g1 >> 32ul), s1 >> 4u),
            x[0], x[1], x[2], x[3]);
        const float p1 = iq_fdot16_c4(
            iq_swar_neg4(uint(g2), s2), iq_swar_neg4(uint(g2 >> 32ul), s2 >> 4u),
            iq_swar_neg4(uint(g3), s3), iq_swar_neg4(uint(g3 >> 32ul), s3 >> 4u),
            x[4], x[5], x[6], x[7]);
        return dl * (p0 + p1);
    } else if constexpr (FMT == IQ_FMT_IQ2_XS) {
        const float d_f = iq_rdh(bl);
        const uint scb  = uint(bl[66u + sub]);
        const float dl0 = d_f * (0.5f + float(scb & 0xFu)) * 0.25f;
        const float dl1 = d_f * (0.5f + float(scb >> 4u)) * 0.25f;
        device const ushort* q2 = reinterpret_cast<device const ushort*>(bl + 2u + 8u * sub);
        const uint u0 = uint(q2[0]), u1 = uint(q2[1]), u2 = uint(q2[2]), u3 = uint(q2[3]);
        const uint64_t g0 = iq2xs_grid[u0 & 511u], g1 = iq2xs_grid[u1 & 511u];
        const uint64_t g2 = iq2xs_grid[u2 & 511u], g3 = iq2xs_grid[u3 & 511u];
        const uint s0 = iq_s8_7bit(u0 >> 9u), s1 = iq_s8_7bit(u1 >> 9u);
        const uint s2 = iq_s8_7bit(u2 >> 9u), s3 = iq_s8_7bit(u3 >> 9u);
        const float p0 = iq_fdot16_c4(
            iq_swar_neg4(uint(g0), s0), iq_swar_neg4(uint(g0 >> 32ul), s0 >> 4u),
            iq_swar_neg4(uint(g1), s1), iq_swar_neg4(uint(g1 >> 32ul), s1 >> 4u),
            x[0], x[1], x[2], x[3]);
        const float p1 = iq_fdot16_c4(
            iq_swar_neg4(uint(g2), s2), iq_swar_neg4(uint(g2 >> 32ul), s2 >> 4u),
            iq_swar_neg4(uint(g3), s3), iq_swar_neg4(uint(g3 >> 32ul), s3 >> 4u),
            x[4], x[5], x[6], x[7]);
        return fma(dl0, p0, dl1 * p1);
    } else if constexpr (FMT == IQ_FMT_IQ2_S) {
        const float d_f = iq_rdh(bl);
        const uint scb  = uint(bl[74u + sub]);
        const float dl0 = d_f * (0.5f + float(scb & 0xFu)) * 0.25f;
        const float dl1 = d_f * (0.5f + float(scb >> 4u)) * 0.25f;
        const uint q4   = iq_rd32(bl + 2u + 4u * sub);
        const uint sg   = iq_rd32(bl + 34u + 4u * sub);
        const uint qh   = uint(bl[66u + sub]);
        const uint64_t g0 = iq2s_grid[(q4 & 0xFFu)          | ((qh & 3u) << 8u)];
        const uint64_t g1 = iq2s_grid[((q4 >> 8u) & 0xFFu)  | (((qh >> 2u) & 3u) << 8u)];
        const uint64_t g2 = iq2s_grid[((q4 >> 16u) & 0xFFu) | (((qh >> 4u) & 3u) << 8u)];
        const uint64_t g3 = iq2s_grid[(q4 >> 24u)           | (((qh >> 6u) & 3u) << 8u)];
        const float p0 = iq_fdot16_c4(
            iq_swar_neg4(uint(g0), sg),         iq_swar_neg4(uint(g0 >> 32ul), sg >> 4u),
            iq_swar_neg4(uint(g1), sg >> 8u),   iq_swar_neg4(uint(g1 >> 32ul), sg >> 12u),
            x[0], x[1], x[2], x[3]);
        const float p1 = iq_fdot16_c4(
            iq_swar_neg4(uint(g2), sg >> 16u),  iq_swar_neg4(uint(g2 >> 32ul), sg >> 20u),
            iq_swar_neg4(uint(g3), sg >> 24u),  iq_swar_neg4(uint(g3 >> 32ul), sg >> 28u),
            x[4], x[5], x[6], x[7]);
        return fma(dl0, p0, dl1 * p1);
    } else if constexpr (FMT == IQ_FMT_Q3_K) {
        const float2 ds = iq_q3k_sub_scales(bl, sub);
        const uint sh_q = 2u * (sub & 3u);
        device const uchar* qp = bl + 32u + 32u * (sub >> 2u);
        const float p0 = iq_fdot16_f4(
            float4(as_type<uchar4>(((iq_rd32(qp +  0u) >> sh_q) & 0x03030303u) | (((iq_rd32(bl +  0u) >> sub) & 0x01010101u) << 2u))) - 4.0f,
            float4(as_type<uchar4>(((iq_rd32(qp +  4u) >> sh_q) & 0x03030303u) | (((iq_rd32(bl +  4u) >> sub) & 0x01010101u) << 2u))) - 4.0f,
            float4(as_type<uchar4>(((iq_rd32(qp +  8u) >> sh_q) & 0x03030303u) | (((iq_rd32(bl +  8u) >> sub) & 0x01010101u) << 2u))) - 4.0f,
            float4(as_type<uchar4>(((iq_rd32(qp + 12u) >> sh_q) & 0x03030303u) | (((iq_rd32(bl + 12u) >> sub) & 0x01010101u) << 2u))) - 4.0f,
            x[0], x[1], x[2], x[3]);
        const float p1 = iq_fdot16_f4(
            float4(as_type<uchar4>(((iq_rd32(qp + 16u) >> sh_q) & 0x03030303u) | (((iq_rd32(bl + 16u) >> sub) & 0x01010101u) << 2u))) - 4.0f,
            float4(as_type<uchar4>(((iq_rd32(qp + 20u) >> sh_q) & 0x03030303u) | (((iq_rd32(bl + 20u) >> sub) & 0x01010101u) << 2u))) - 4.0f,
            float4(as_type<uchar4>(((iq_rd32(qp + 24u) >> sh_q) & 0x03030303u) | (((iq_rd32(bl + 24u) >> sub) & 0x01010101u) << 2u))) - 4.0f,
            float4(as_type<uchar4>(((iq_rd32(qp + 28u) >> sh_q) & 0x03030303u) | (((iq_rd32(bl + 28u) >> sub) & 0x01010101u) << 2u))) - 4.0f,
            x[4], x[5], x[6], x[7]);
        return fma(ds.x, p0, ds.y * p1);
    } else if constexpr (FMT == IQ_FMT_IQ3_XXS) {
        const uint aux32 = iq_rd32(bl + 66u + 4u * sub);
        const float dl = iq_rdh(bl) * (0.5f + float(aux32 >> 28u)) * 0.5f;
        const uint qa = iq_rd32(bl + 2u + 8u * sub);
        const uint qb = iq_rd32(bl + 6u + 8u * sub);
        const uint s0 = iq_s8_7bit(aux32), s1 = iq_s8_7bit(aux32 >> 7u);
        const uint s2 = iq_s8_7bit(aux32 >> 14u), s3 = iq_s8_7bit(aux32 >> 21u);
        const float p0 = iq_fdot16_c4(
            iq_swar_neg4(iq3xxs_grid[qa & 0xFFu],          s0),
            iq_swar_neg4(iq3xxs_grid[(qa >> 8u) & 0xFFu],  s0 >> 4u),
            iq_swar_neg4(iq3xxs_grid[(qa >> 16u) & 0xFFu], s1),
            iq_swar_neg4(iq3xxs_grid[qa >> 24u],           s1 >> 4u),
            x[0], x[1], x[2], x[3]);
        const float p1 = iq_fdot16_c4(
            iq_swar_neg4(iq3xxs_grid[qb & 0xFFu],          s2),
            iq_swar_neg4(iq3xxs_grid[(qb >> 8u) & 0xFFu],  s2 >> 4u),
            iq_swar_neg4(iq3xxs_grid[(qb >> 16u) & 0xFFu], s3),
            iq_swar_neg4(iq3xxs_grid[qb >> 24u],           s3 >> 4u),
            x[4], x[5], x[6], x[7]);
        return dl * (p0 + p1);
    } else if constexpr (FMT == IQ_FMT_IQ3_S) {
        const uint scb = uint(bl[106u + (sub >> 1u)]);
        const uint sc  = (sub & 1u) ? (scb >> 4u) : (scb & 0xFu);
        const float dl = iq_rdh(bl) * float(1u + 2u * sc);
        const uint qh  = uint(bl[66u + sub]);
        const uint qa  = iq_rd32(bl + 2u + 8u * sub);
        const uint qb  = iq_rd32(bl + 6u + 8u * sub);
        const uint sg  = iq_rd32(bl + 74u + 4u * sub);
        const float p0 = iq_fdot16_c4(
            iq_swar_neg4(iq3s_grid[(qa & 0xFFu)          | ((qh & 1u) << 8u)],          sg),
            iq_swar_neg4(iq3s_grid[((qa >> 8u) & 0xFFu)  | (((qh >> 1u) & 1u) << 8u)],  sg >> 4u),
            iq_swar_neg4(iq3s_grid[((qa >> 16u) & 0xFFu) | (((qh >> 2u) & 1u) << 8u)],  sg >> 8u),
            iq_swar_neg4(iq3s_grid[(qa >> 24u)           | (((qh >> 3u) & 1u) << 8u)],  sg >> 12u),
            x[0], x[1], x[2], x[3]);
        const float p1 = iq_fdot16_c4(
            iq_swar_neg4(iq3s_grid[(qb & 0xFFu)          | (((qh >> 4u) & 1u) << 8u)],  sg >> 16u),
            iq_swar_neg4(iq3s_grid[((qb >> 8u) & 0xFFu)  | (((qh >> 5u) & 1u) << 8u)],  sg >> 20u),
            iq_swar_neg4(iq3s_grid[((qb >> 16u) & 0xFFu) | (((qh >> 6u) & 1u) << 8u)],  sg >> 24u),
            iq_swar_neg4(iq3s_grid[(qb >> 24u)           | (((qh >> 7u) & 1u) << 8u)],  sg >> 28u),
            x[4], x[5], x[6], x[7]);
        return dl * (p0 + p1);
    } else {
        // IQ4_XS (136 B, 8B-aligned)
        const uint sh  = uint(*reinterpret_cast<device const ushort*>(bl + 2u));
        const uint sl  = *reinterpret_cast<device const uint*>(bl + 4u);
        const int  ls  = int(((sl >> (4u * sub)) & 0xFu) | (((sh >> (2u * sub)) & 3u) << 4u)) - 32;
        const float dl = iq_rdh(bl) * float(ls);
        device const uint* qp = reinterpret_cast<device const uint*>(bl + 8u + 16u * sub);
        const uint q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
        const float p0 = iq_fdot16_f4(
            float4(iq_kvalues_iq4nl_h[q0 & 0xFu], iq_kvalues_iq4nl_h[(q0 >> 8u) & 0xFu],
                   iq_kvalues_iq4nl_h[(q0 >> 16u) & 0xFu], iq_kvalues_iq4nl_h[(q0 >> 24u) & 0xFu]),
            float4(iq_kvalues_iq4nl_h[q1 & 0xFu], iq_kvalues_iq4nl_h[(q1 >> 8u) & 0xFu],
                   iq_kvalues_iq4nl_h[(q1 >> 16u) & 0xFu], iq_kvalues_iq4nl_h[(q1 >> 24u) & 0xFu]),
            float4(iq_kvalues_iq4nl_h[q2 & 0xFu], iq_kvalues_iq4nl_h[(q2 >> 8u) & 0xFu],
                   iq_kvalues_iq4nl_h[(q2 >> 16u) & 0xFu], iq_kvalues_iq4nl_h[(q2 >> 24u) & 0xFu]),
            float4(iq_kvalues_iq4nl_h[q3 & 0xFu], iq_kvalues_iq4nl_h[(q3 >> 8u) & 0xFu],
                   iq_kvalues_iq4nl_h[(q3 >> 16u) & 0xFu], iq_kvalues_iq4nl_h[(q3 >> 24u) & 0xFu]),
            x[0], x[1], x[2], x[3]);
        const float p1 = iq_fdot16_f4(
            float4(iq_kvalues_iq4nl_h[(q0 >> 4u) & 0xFu], iq_kvalues_iq4nl_h[(q0 >> 12u) & 0xFu],
                   iq_kvalues_iq4nl_h[(q0 >> 20u) & 0xFu], iq_kvalues_iq4nl_h[(q0 >> 28u) & 0xFu]),
            float4(iq_kvalues_iq4nl_h[(q1 >> 4u) & 0xFu], iq_kvalues_iq4nl_h[(q1 >> 12u) & 0xFu],
                   iq_kvalues_iq4nl_h[(q1 >> 20u) & 0xFu], iq_kvalues_iq4nl_h[(q1 >> 28u) & 0xFu]),
            float4(iq_kvalues_iq4nl_h[(q2 >> 4u) & 0xFu], iq_kvalues_iq4nl_h[(q2 >> 12u) & 0xFu],
                   iq_kvalues_iq4nl_h[(q2 >> 20u) & 0xFu], iq_kvalues_iq4nl_h[(q2 >> 28u) & 0xFu]),
            float4(iq_kvalues_iq4nl_h[(q3 >> 4u) & 0xFu], iq_kvalues_iq4nl_h[(q3 >> 12u) & 0xFu],
                   iq_kvalues_iq4nl_h[(q3 >> 20u) & 0xFu], iq_kvalues_iq4nl_h[(q3 >> 28u) & 0xFu]),
            x[4], x[5], x[6], x[7]);
        return dl * (p0 + p1);
    }
}

// ====================================================================================================================
// ---- 1B. Exact-FP32 16-Element Half-Sub-Block Dot (Down m == 1, 2-SB Parallel, 8x L1-Cached Preload Reuse) ---------
// ====================================================================================================================

template <int FMT>
static inline float iq_dot16_m1(device const uchar* bl, uint sub, uint hi,
                                const thread half4 (&x)[4], float sx) {
    if constexpr (FMT == IQ_FMT_Q2_K) {
        const float d_f  = iq_rdh(bl + 80u);
        const float dm_f = iq_rdh(bl + 82u);
        const uint sc    = uint(bl[2u * sub + hi]);
        const float dl   = d_f * float(sc & 0xFu);
        const float nm   = -(dm_f * float(sc >> 4u));
        device const uchar* qp = bl + 16u + 32u * (sub >> 2u) + 16u * hi;
        const uint sh = 2u * (sub & 3u);
        const float p = iq_fdot16_f4(
            float4(as_type<uchar4>((iq_rd32(qp +  0u) >> sh) & 0x03030303u)),
            float4(as_type<uchar4>((iq_rd32(qp +  4u) >> sh) & 0x03030303u)),
            float4(as_type<uchar4>((iq_rd32(qp +  8u) >> sh) & 0x03030303u)),
            float4(as_type<uchar4>((iq_rd32(qp + 12u) >> sh) & 0x03030303u)),
            x[0], x[1], x[2], x[3]);
        return fma(dl, p, nm * sx);
    } else if constexpr (FMT == IQ_FMT_IQ2_XXS) {
        const float d_f = iq_rdh(bl);
        const uint q_g  = iq_rd32(bl + 2u + 8u * sub);
        const uint q_s  = iq_rd32(bl + 6u + 8u * sub);
        const float dl  = d_f * (0.5f + float(q_s >> 28u)) * 0.25f;
        const uint sh_g = 16u * hi;
        const uint sh_s = 14u * hi;
        const uint64_t g0 = iq2xxs_grid[(q_g >> sh_g) & 0xFFu];
        const uint64_t g1 = iq2xxs_grid[(q_g >> (sh_g + 8u)) & 0xFFu];
        const uint s0 = iq_s8_7bit(q_s >> sh_s);
        const uint s1 = iq_s8_7bit(q_s >> (sh_s + 7u));
        return dl * iq_fdot16_c4(
            iq_swar_neg4(uint(g0), s0), iq_swar_neg4(uint(g0 >> 32ul), s0 >> 4u),
            iq_swar_neg4(uint(g1), s1), iq_swar_neg4(uint(g1 >> 32ul), s1 >> 4u),
            x[0], x[1], x[2], x[3]);
    } else if constexpr (FMT == IQ_FMT_IQ2_XS) {
        const float d_f = iq_rdh(bl);
        const uint scb  = uint(bl[66u + sub]);
        const float dl  = d_f * (0.5f + float((hi == 0u) ? (scb & 0xFu) : (scb >> 4u))) * 0.25f;
        device const ushort* q2 = reinterpret_cast<device const ushort*>(bl + 2u + 8u * sub + 4u * hi);
        const uint u0 = uint(q2[0]), u1 = uint(q2[1]);
        const uint64_t g0 = iq2xs_grid[u0 & 511u], g1 = iq2xs_grid[u1 & 511u];
        const uint s0 = iq_s8_7bit(u0 >> 9u), s1 = iq_s8_7bit(u1 >> 9u);
        return dl * iq_fdot16_c4(
            iq_swar_neg4(uint(g0), s0), iq_swar_neg4(uint(g0 >> 32ul), s0 >> 4u),
            iq_swar_neg4(uint(g1), s1), iq_swar_neg4(uint(g1 >> 32ul), s1 >> 4u),
            x[0], x[1], x[2], x[3]);
    } else if constexpr (FMT == IQ_FMT_IQ2_S) {
        const float d_f = iq_rdh(bl);
        const uint scb  = uint(bl[74u + sub]);
        const float dl  = d_f * (0.5f + float((hi == 0u) ? (scb & 0xFu) : (scb >> 4u))) * 0.25f;
        const uint q4   = iq_rd32(bl + 2u + 4u * sub);
        const uint sg   = iq_rd32(bl + 34u + 4u * sub);
        const uint qh   = uint(bl[66u + sub]) >> (4u * hi);
        const uint sh16 = 16u * hi;
        const uint64_t g0 = iq2s_grid[((q4 >> sh16) & 0xFFu)        | ((qh & 3u) << 8u)];
        const uint64_t g1 = iq2s_grid[((q4 >> (sh16 + 8u)) & 0xFFu) | (((qh >> 2u) & 3u) << 8u)];
        const uint sg16 = sg >> sh16;
        return dl * iq_fdot16_c4(
            iq_swar_neg4(uint(g0), sg16),        iq_swar_neg4(uint(g0 >> 32ul), sg16 >> 4u),
            iq_swar_neg4(uint(g1), sg16 >> 8u),  iq_swar_neg4(uint(g1 >> 32ul), sg16 >> 12u),
            x[0], x[1], x[2], x[3]);
    } else if constexpr (FMT == IQ_FMT_Q3_K) {
        const float2 ds = iq_q3k_sub_scales(bl, sub);
        const float dl  = (hi == 0u) ? ds.x : ds.y;
        const uint sh_q = 2u * (sub & 3u);
        device const uchar* qp = bl + 32u + 32u * (sub >> 2u) + 16u * hi;
        device const uchar* hp = bl + 16u * hi;
        return dl * iq_fdot16_f4(
            float4(as_type<uchar4>(((iq_rd32(qp +  0u) >> sh_q) & 0x03030303u) | (((iq_rd32(hp +  0u) >> sub) & 0x01010101u) << 2u))) - 4.0f,
            float4(as_type<uchar4>(((iq_rd32(qp +  4u) >> sh_q) & 0x03030303u) | (((iq_rd32(hp +  4u) >> sub) & 0x01010101u) << 2u))) - 4.0f,
            float4(as_type<uchar4>(((iq_rd32(qp +  8u) >> sh_q) & 0x03030303u) | (((iq_rd32(hp +  8u) >> sub) & 0x01010101u) << 2u))) - 4.0f,
            float4(as_type<uchar4>(((iq_rd32(qp + 12u) >> sh_q) & 0x03030303u) | (((iq_rd32(hp + 12u) >> sub) & 0x01010101u) << 2u))) - 4.0f,
            x[0], x[1], x[2], x[3]);
    } else if constexpr (FMT == IQ_FMT_IQ3_XXS) {
        const uint aux32 = iq_rd32(bl + 66u + 4u * sub);
        const float dl   = iq_rdh(bl) * (0.5f + float(aux32 >> 28u)) * 0.5f;
        const uint q4    = iq_rd32(bl + 2u + 8u * sub + 4u * hi);
        const uint sh_s  = 14u * hi;
        const uint s0 = iq_s8_7bit(aux32 >> sh_s);
        const uint s1 = iq_s8_7bit(aux32 >> (sh_s + 7u));
        return dl * iq_fdot16_c4(
            iq_swar_neg4(iq3xxs_grid[q4 & 0xFFu],          s0),
            iq_swar_neg4(iq3xxs_grid[(q4 >> 8u) & 0xFFu],  s0 >> 4u),
            iq_swar_neg4(iq3xxs_grid[(q4 >> 16u) & 0xFFu], s1),
            iq_swar_neg4(iq3xxs_grid[q4 >> 24u],           s1 >> 4u),
            x[0], x[1], x[2], x[3]);
    } else if constexpr (FMT == IQ_FMT_IQ3_S) {
        const uint scb = uint(bl[106u + (sub >> 1u)]);
        const uint sc  = (sub & 1u) ? (scb >> 4u) : (scb & 0xFu);
        const float dl = iq_rdh(bl) * float(1u + 2u * sc);
        const uint qh  = uint(bl[66u + sub]) >> (4u * hi);
        const uint q4  = iq_rd32(bl + 2u + 8u * sub + 4u * hi);
        const uint sg  = iq_rd32(bl + 74u + 4u * sub) >> (16u * hi);
        return dl * iq_fdot16_c4(
            iq_swar_neg4(iq3s_grid[(q4 & 0xFFu)          | ((qh & 1u) << 8u)],          sg),
            iq_swar_neg4(iq3s_grid[((q4 >> 8u) & 0xFFu)  | (((qh >> 1u) & 1u) << 8u)],  sg >> 4u),
            iq_swar_neg4(iq3s_grid[((q4 >> 16u) & 0xFFu) | (((qh >> 2u) & 1u) << 8u)],  sg >> 8u),
            iq_swar_neg4(iq3s_grid[(q4 >> 24u)           | (((qh >> 3u) & 1u) << 8u)],  sg >> 12u),
            x[0], x[1], x[2], x[3]);
    } else {
        const uint sh  = uint(*reinterpret_cast<device const ushort*>(bl + 2u));
        const uint sl  = *reinterpret_cast<device const uint*>(bl + 4u);
        const int  ls  = int(((sl >> (4u * sub)) & 0xFu) | (((sh >> (2u * sub)) & 3u) << 4u)) - 32;
        const float dl = iq_rdh(bl) * float(ls);
        device const uint* qp = reinterpret_cast<device const uint*>(bl + 8u + 16u * sub);
        const uint q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
        const uint bsh = 4u * hi;
        return dl * iq_fdot16_f4(
            float4(iq_kvalues_iq4nl_h[(q0 >> bsh) & 0xFu], iq_kvalues_iq4nl_h[(q0 >> (8u + bsh)) & 0xFu],
                   iq_kvalues_iq4nl_h[(q0 >> (16u + bsh)) & 0xFu], iq_kvalues_iq4nl_h[(q0 >> (24u + bsh)) & 0xFu]),
            float4(iq_kvalues_iq4nl_h[(q1 >> bsh) & 0xFu], iq_kvalues_iq4nl_h[(q1 >> (8u + bsh)) & 0xFu],
                   iq_kvalues_iq4nl_h[(q1 >> (16u + bsh)) & 0xFu], iq_kvalues_iq4nl_h[(q1 >> (24u + bsh)) & 0xFu]),
            float4(iq_kvalues_iq4nl_h[(q2 >> bsh) & 0xFu], iq_kvalues_iq4nl_h[(q2 >> (8u + bsh)) & 0xFu],
                   iq_kvalues_iq4nl_h[(q2 >> (16u + bsh)) & 0xFu], iq_kvalues_iq4nl_h[(q2 >> (24u + bsh)) & 0xFu]),
            float4(iq_kvalues_iq4nl_h[(q3 >> bsh) & 0xFu], iq_kvalues_iq4nl_h[(q3 >> (8u + bsh)) & 0xFu],
                   iq_kvalues_iq4nl_h[(q3 >> (16u + bsh)) & 0xFu], iq_kvalues_iq4nl_h[(q3 >> (24u + bsh)) & 0xFu]),
            x[0], x[1], x[2], x[3]);
    }
}

// ====================================================================================================================
// ---- 2. Superblock-Hoisted NAX Cooperative-Tensor Run (TM=8 for _r8, TM=8/16 for _mb) ------------------------------
// ====================================================================================================================

template <int FMT>
struct IqSbHdr {
    float d_f;
    float dm_f;
    uint  u0;
    uint  u1;
    uint  u2;
};

template <int FMT>
static inline IqSbHdr<FMT> iq_load_sb_hdr(device const uchar* bl) {
    IqSbHdr<FMT> h{0.0f, 0.0f, 0u, 0u, 0u};
    if constexpr (FMT == IQ_FMT_Q2_K) {
        h.d_f  = iq_rdh(bl + 80u);
        h.dm_f = iq_rdh(bl + 82u);
    } else if constexpr (FMT == IQ_FMT_Q3_K) {
        h.d_f = iq_rdh(bl + 108u);
        h.u0  = iq_rd32(bl + 96u);
        h.u1  = iq_rd32(bl + 100u);
        h.u2  = iq_rd32(bl + 104u);
    } else if constexpr (FMT == IQ_FMT_IQ3_S) {
        h.d_f = iq_rdh(bl);
        h.u0  = iq_rd32(bl + 106u);
        h.u1  = iq_rd32(bl + 66u);
        h.u2  = iq_rd32(bl + 70u);
    } else if constexpr (FMT == IQ_FMT_IQ4_XS) {
        h.d_f = iq_rdh(bl);
        h.u0  = uint(*reinterpret_cast<device const ushort*>(bl + 2u));
        h.u1  = *reinterpret_cast<device const uint*>(bl + 4u);
    } else {
        h.d_f = iq_rdh(bl);
    }
    return h;
}

template <int FMT>
static inline void iq_decode_nax_pair_hoist(device const uchar* bl, IqSbHdr<FMT> h, uint sub, uint l,
                                            thread half4& wa, thread half4& wb) {
    const uint q4 = l >> 2u;  // 0..3
    if constexpr (FMT == IQ_FMT_Q2_K) {
        const uint sc0  = uint(bl[2u * sub]);
        const uint sc1  = uint(bl[2u * sub + 1u]);
        const float dl0 = h.d_f * float(sc0 & 0xFu), nm0 = -(h.dm_f * float(sc0 >> 4u));
        const float dl1 = h.d_f * float(sc1 & 0xFu), nm1 = -(h.dm_f * float(sc1 >> 4u));
        device const uchar* qp = bl + 16u + 32u * (sub >> 2u);
        const uint sh = 2u * (sub & 3u);
        const uint qa = (iq_rd32(qp + l) >> sh) & 0x03030303u;
        const uint qb = (iq_rd32(qp + 16u + l) >> sh) & 0x03030303u;
        wa = half4(fma(float4(as_type<uchar4>(qa)), dl0, nm0));
        wb = half4(fma(float4(as_type<uchar4>(qb)), dl1, nm1));
    } else if constexpr (FMT == IQ_FMT_IQ2_XXS) {
        const uint q_g  = iq_rd32(bl + 2u + 8u * sub);
        const uint q_s  = iq_rd32(bl + 6u + 8u * sub);
        const float dl  = h.d_f * (0.5f + float(q_s >> 28u)) * 0.25f;
        const uint g_idx = q4 >> 1u, hsh = 32u * (q4 & 1u), nsh = 4u * (q4 & 1u);
        const uint idx_a = (q_g >> (8u * g_idx)) & 0xFFu;
        const uint idx_b = (q_g >> (16u + 8u * g_idx)) & 0xFFu;
        const uint s_a   = iq_s8_7bit(q_s >> (7u * g_idx));
        const uint s_b   = iq_s8_7bit(q_s >> (14u + 7u * g_idx));
        wa = half4(float4(iq_swar_neg4(uint(iq2xxs_grid[idx_a] >> hsh), s_a >> nsh)) * dl);
        wb = half4(float4(iq_swar_neg4(uint(iq2xxs_grid[idx_b] >> hsh), s_b >> nsh)) * dl);
    } else if constexpr (FMT == IQ_FMT_IQ2_XS) {
        const uint scb  = uint(bl[66u + sub]);
        const float dl0 = h.d_f * (0.5f + float(scb & 0xFu)) * 0.25f;
        const float dl1 = h.d_f * (0.5f + float(scb >> 4u)) * 0.25f;
        const uint g_idx = q4 >> 1u, hsh = 32u * (q4 & 1u), nsh = 4u * (q4 & 1u);
        const uint ua = uint(*reinterpret_cast<device const ushort*>(bl + 2u + 8u * sub + 2u * g_idx));
        const uint ub = uint(*reinterpret_cast<device const ushort*>(bl + 6u + 8u * sub + 2u * g_idx));
        const uint sa = iq_s8_7bit(ua >> 9u);
        const uint sb = iq_s8_7bit(ub >> 9u);
        wa = half4(float4(iq_swar_neg4(uint(iq2xs_grid[ua & 511u] >> hsh), sa >> nsh)) * dl0);
        wb = half4(float4(iq_swar_neg4(uint(iq2xs_grid[ub & 511u] >> hsh), sb >> nsh)) * dl1);
    } else if constexpr (FMT == IQ_FMT_IQ2_S) {
        const uint scb  = uint(bl[74u + sub]);
        const float dl0 = h.d_f * (0.5f + float(scb & 0xFu)) * 0.25f;
        const float dl1 = h.d_f * (0.5f + float(scb >> 4u)) * 0.25f;
        const uint qh   = uint(bl[66u + sub]);
        const uint g_idx = q4 >> 1u, hsh = 32u * (q4 & 1u), nsh = 4u * (q4 & 1u);
        const uint idx_a = uint(bl[2u + 4u * sub + g_idx])      | (((qh >> (2u * g_idx)) & 3u) << 8u);
        const uint idx_b = uint(bl[2u + 4u * sub + 2u + g_idx]) | (((qh >> (4u + 2u * g_idx)) & 3u) << 8u);
        const uint sa    = uint(bl[34u + 4u * sub + g_idx]);
        const uint sb    = uint(bl[34u + 4u * sub + 2u + g_idx]);
        wa = half4(float4(iq_swar_neg4(uint(iq2s_grid[idx_a] >> hsh), sa >> nsh)) * dl0);
        wb = half4(float4(iq_swar_neg4(uint(iq2s_grid[idx_b] >> hsh), sb >> nsh)) * dl1);
    } else if constexpr (FMT == IQ_FMT_Q3_K) {
        const uint s_lo = ((sub >> 1u) & 1u) ? h.u1 : h.u0;
        const uint sc_w = ((s_lo >> (sub & 4u)) & 0x0F0F0F0Fu) | (((h.u2 >> (sub & 6u)) & 0x03030303u) << 4u);
        const uint sh   = 16u * (sub & 1u);
        const float dsa = h.d_f * float(int((sc_w >> sh) & 0xFFu) - 32);
        const float dsb = h.d_f * float(int((sc_w >> (sh + 8u)) & 0xFFu) - 32);
        const uint sh_q = 2u * (sub & 3u);
        device const uchar* qp = bl + 32u + 32u * (sub >> 2u);
        const uint qla = (iq_rd32(qp + l) >> sh_q) & 0x03030303u;
        const uint qlb = (iq_rd32(qp + 16u + l) >> sh_q) & 0x03030303u;
        const uint hma = ((iq_rd32(bl + l) >> sub) & 0x01010101u) << 2u;
        const uint hmb = ((iq_rd32(bl + 16u + l) >> sub) & 0x01010101u) << 2u;
        wa = half4((float4(as_type<uchar4>(qla | hma)) - 4.0f) * dsa);
        wb = half4((float4(as_type<uchar4>(qlb | hmb)) - 4.0f) * dsb);
    } else if constexpr (FMT == IQ_FMT_IQ3_XXS) {
        const uint aux = iq_rd32(bl + 66u + 4u * sub);
        const float dl = h.d_f * (0.5f + float(aux >> 28u)) * 0.5f;
        const uint g8a = q4 >> 1u, g8b = 2u + g8a, nsh = 4u * (q4 & 1u);
        const uint ia  = uint(bl[2u + 8u * sub + q4]);
        const uint ib  = uint(bl[6u + 8u * sub + q4]);
        const uint sa  = (iq_s8_7bit(aux >> (7u * g8a)) >> nsh) & 0xFu;
        const uint sb  = (iq_s8_7bit(aux >> (7u * g8b)) >> nsh) & 0xFu;
        wa = half4(float4(iq_swar_neg4(iq3xxs_grid[ia], sa)) * dl);
        wb = half4(float4(iq_swar_neg4(iq3xxs_grid[ib], sb)) * dl);
    } else if constexpr (FMT == IQ_FMT_IQ3_S) {
        const uint sc  = (h.u0 >> (4u * sub)) & 0xFu;
        const float dl = h.d_f * float(1u + 2u * sc);
        const uint qh  = (((sub < 4u) ? h.u1 : h.u2) >> (8u * (sub & 3u))) & 0xFFu;
        const uint sg_off = q4 >> 1u, sg_sh = 4u * (q4 & 1u);
        const uint ia  = uint(bl[2u + 8u * sub + q4]) | (((qh >> q4) & 1u) << 8u);
        const uint ib  = uint(bl[6u + 8u * sub + q4]) | (((qh >> (4u + q4)) & 1u) << 8u);
        const uint sa  = (uint(bl[74u + 4u * sub + sg_off]) >> sg_sh) & 0xFu;
        const uint sb  = (uint(bl[76u + 4u * sub + sg_off]) >> sg_sh) & 0xFu;
        wa = half4(float4(iq_swar_neg4(iq3s_grid[ia], sa)) * dl);
        wb = half4(float4(iq_swar_neg4(iq3s_grid[ib], sb)) * dl);
    } else {
        const int ls = int(((h.u1 >> (4u * sub)) & 0xFu) | (((h.u0 >> (2u * sub)) & 3u) << 4u)) - 32;
        const float dl = h.d_f * float(ls);
        const uint qw = *reinterpret_cast<device const uint*>(bl + 8u + 16u * sub + l);
        wa = half4(float4(iq_kvalues_iq4nl_h[qw & 0xFu], iq_kvalues_iq4nl_h[(qw >> 8u) & 0xFu],
                          iq_kvalues_iq4nl_h[(qw >> 16u) & 0xFu], iq_kvalues_iq4nl_h[(qw >> 24u) & 0xFu]) * dl);
        wb = half4(float4(iq_kvalues_iq4nl_h[(qw >> 4u) & 0xFu], iq_kvalues_iq4nl_h[(qw >> 12u) & 0xFu],
                          iq_kvalues_iq4nl_h[(qw >> 20u) & 0xFu], iq_kvalues_iq4nl_h[(qw >> 28u) & 0xFu]) * dl);
    }
}

template <int FMT, int TM, bool DIRECT_X>
static inline void iq_nax_coop_run(device const uchar* w_base, ulong row_bytes,
                                   int no_lim, int n0, int ni, int rm,
                                   int sb_start, int sb_end,
                                   device const half* x_ptr,
                                   threadgroup const int* s_tok,
                                   threadgroup uint4* sg_buf,
                                   ushort lane) {
    constexpr auto desc = matmul2d_descriptor(TM, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    constexpr int N_RPASS = TM / 4;
    matmul2d<desc, execution_simdgroup> op;
    threadgroup half* sX_sg = reinterpret_cast<threadgroup half*>(sg_buf);
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tX_tg(
        sX_sg, dextents<int32_t, 2>(32, TM));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX_tg.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint r_off = uint(lane) >> 3u;
    const uint k4    = uint(lane) & 7u;
    const ulong k4_off = ulong(k4);
    device const half4* xp[N_RPASS];
    bool rvalid[N_RPASS];
#pragma clang loop unroll(full)
    for (int ri = 0; ri < N_RPASS; ++ri) {
        const int r = ri * 4 + int(r_off);
        rvalid[ri] = (r < rm);
        if constexpr (DIRECT_X) {
            xp[ri] = rvalid[ri]
                ? (reinterpret_cast<device const half4*>(x_ptr + ulong(s_tok[r]) * ulong(ni)) + k4_off)
                : reinterpret_cast<device const half4*>(x_ptr);
        } else {
            xp[ri] = rvalid[ri]
                ? (reinterpret_cast<device const half4*>(x_ptr + ulong(r) * ulong(ni)) + k4_off)
                : reinterpret_cast<device const half4*>(x_ptr);
        }
    }

    const uint16_t half_cap = rw.get_capacity() / 2;
    constexpr ulong SB_B = iq_sb_bytes<FMT>();

    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = n0 + ix0[1], l0 = ix0[0];
        const int ncol1 = n0 + ix1[1], l1 = ix1[0];
        const bool v0 = (ncol0 < no_lim);
        const bool v1 = (ncol1 < no_lim);
        device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * row_bytes) : w_base;
        device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * row_bytes) : w_base;

        for (int sb = sb_start; sb < sb_end; ++sb) {
            device const uchar* bl0 = wrow0 + ulong(sb) * SB_B;
            device const uchar* bl1 = wrow1 + ulong(sb) * SB_B;
            const IqSbHdr<FMT> h0 = v0 ? iq_load_sb_hdr<FMT>(bl0) : IqSbHdr<FMT>{0.0f, 0.0f, 0u, 0u, 0u};
            const IqSbHdr<FMT> h1 = v1 ? iq_load_sb_hdr<FMT>(bl1) : IqSbHdr<FMT>{0.0f, 0.0f, 0u, 0u, 0u};
#pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 8u; ++sub) {
                const ulong kb4 = ulong(((sb << 8) + int(sub << 5u)) >> 2);
#pragma clang loop unroll(full)
                for (int ri = 0; ri < N_RPASS; ++ri) {
                    const half4 xv = rvalid[ri] ? xp[ri][kb4] : half4(0.0h);
                    reinterpret_cast<threadgroup half4*>(sX_sg + (ri * 4 + int(r_off)) * 32)[k4] = xv;
                }
                half4 w0a = half4(0.0h), w0b = half4(0.0h), w1a = half4(0.0h), w1b = half4(0.0h);
                if (v0) iq_decode_nax_pair_hoist<FMT>(bl0, h0, sub, uint(l0), w0a, w0b);
                if (v1) iq_decode_nax_pair_hoist<FMT>(bl1, h1, sub, uint(l1), w1a, w1b);
                rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                auto mA = tX_tg.slice(0, 0);
                op.run(mA, rw, acc);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (int sb = sb_start; sb < sb_end; ++sb) {
            for (uint sub = 0u; sub < 8u; ++sub) {
                const ulong kb4 = ulong(((sb << 8) + int(sub << 5u)) >> 2);
#pragma clang loop unroll(full)
                for (int ri = 0; ri < N_RPASS; ++ri) {
                    const half4 xv = rvalid[ri] ? xp[ri][kb4] : half4(0.0h);
                    reinterpret_cast<threadgroup half4*>(sX_sg + (ri * 4 + int(r_off)) * 32)[k4] = xv;
                }
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < half_cap; i += 4) {
                    const auto ix = rw.get_multidimensional_index(i);
                    const int col = n0 + ix[1];
                    half4 wa = half4(0.0h), wb = half4(0.0h);
                    if (col < no_lim) {
                        device const uchar* bl = w_base + ulong(col) * row_bytes + ulong(sb) * SB_B;
                        iq_decode_nax_pair_hoist<FMT>(bl, iq_load_sb_hdr<FMT>(bl), sub, uint(ix[0]), wa, wb);
                    }
                    rw[i] = wa.x; rw[i + 1] = wa.y; rw[i + 2] = wa.z; rw[i + 3] = wa.w;
                    const uint16_t j2 = i + half_cap;
                    rw[j2] = wb.x; rw[j2 + 1] = wb.y; rw[j2 + 2] = wb.z; rw[j2 + 3] = wb.w;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                auto mA = tX_tg.slice(0, 0);
                op.run(mA, rw, acc);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red_sg = reinterpret_cast<threadgroup float*>(sg_buf);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red_sg, dextents<int32_t, 2>(16, TM));
    acc.store(tRed);
}

// ====================================================================================================================
// ---- 3. Lean Low-Register m == 1 SIMT Helpers (0 TGSM, 0 Barriers, Exact FP32 Dot, 4-SB GU & 32-Row 8x-Reuse Down) -
// ====================================================================================================================

template <int FMT, int N_SG>
static inline void iq_gu_simt_m1(device const uchar* wg_base,
                                 device const uchar* wu_base,
                                 ulong row_bytes,
                                 device const half* x_base,
                                 int member_slot,
                                 int n_used,
                                 device half* h_ptr,
                                 int ni, int n_ff, int n0,
                                 ushort sg, ushort lane) {
    constexpr int NR     = 16 / N_SG;  // 4 for 4-SG _r1 (8x x reuse), 2 for 8-SG _r8/_mb
    constexpr ulong SB_B = iq_sb_bytes<FMT>();
    const int nb = ni >> 8;
    device const half4* xp = reinterpret_cast<device const half4*>(x_base + ulong(member_slot / n_used) * ulong(ni));

    const uint ix  = uint(lane & 3u);   // 0..3 (4 SBs in parallel)
    const uint sub = uint(lane >> 2u);  // 0..7 (32 elems/lane)
    const int o_base = n0 + int(sg) * NR;

    float ag[NR], au[NR];
#pragma clang loop unroll(full)
    for (int k = 0; k < NR; ++k) { ag[k] = 0.0f; au[k] = 0.0f; }

    for (int ib = int(ix); ib < nb; ib += 4) {
        device const half4* xr = xp + ulong(ib) * 64ul + ulong(8u * sub);
        half4 xv[8];
        xv[0] = xr[0]; xv[1] = xr[1]; xv[2] = xr[2]; xv[3] = xr[3];
        xv[4] = xr[4]; xv[5] = xr[5]; xv[6] = xr[6]; xv[7] = xr[7];
        float sx0 = 0.0f, sx1 = 0.0f;
        if constexpr (FMT == IQ_FMT_Q2_K) {
            sx0 = iq_h4_sum(xv[0]) + iq_h4_sum(xv[1]) + iq_h4_sum(xv[2]) + iq_h4_sum(xv[3]);
            sx1 = iq_h4_sum(xv[4]) + iq_h4_sum(xv[5]) + iq_h4_sum(xv[6]) + iq_h4_sum(xv[7]);
        }
#pragma clang loop unroll(full)
        for (int k = 0; k < NR; ++k) {
            const int o = o_base + k;
            if (o < n_ff) {
                const ulong ro = ulong(o) * row_bytes + ulong(ib) * SB_B;
                ag[k] += iq_dot32_m1<FMT>(wg_base + ro, sub, xv, sx0, sx1);
                au[k] += iq_dot32_m1<FMT>(wu_base + ro, sub, xv, sx0, sx1);
            }
        }
    }

    half res[NR];
#pragma clang loop unroll(full)
    for (int k = 0; k < NR; ++k) {
        const float gv = simd_sum(ag[k]);
        const float uv = simd_sum(au[k]);
        res[k] = iq_hsat(iq_swiglu(gv, uv));
    }
    if (lane == 0u) {
#pragma clang loop unroll(full)
        for (int k = 0; k < NR; ++k) {
            if (o_base + k < n_ff) h_ptr[ulong(o_base + k)] = res[k];
        }
    }
}

// Down SIMT m==1: 4 SGs x 8 rows/SG = 32 rows/TG (2x fewer Down TGs, L1-cached mid_h preloaded ONCE at nb==2
// and reused across ALL 8 output rows + 2 coalesced float4 stores).
template <int FMT>
static inline void iq_dn_simt_m1_32(device const uchar* w_base,
                                    ulong row_bytes,
                                    device const half* h_ptr,
                                    int member_slot,
                                    device float* d_out,
                                    int ni, int no, int n0,
                                    ushort sg, ushort lane) {
    constexpr int NR     = 4;
    constexpr int PASSES = 2;  // 8 rows/SG x 4 SGs = 32 rows/TG
    constexpr ulong SB_B = iq_sb_bytes<FMT>();
    const int nb = ni >> 8;

    device const half4* hp = reinterpret_cast<device const half4*>(h_ptr);
    device float* y_row    = d_out + ulong(member_slot) * ulong(no);

    const uint ix   = uint(lane & 1u);
    const uint ltid = uint(lane >> 1u);
    const uint sub  = ltid >> 1u;
    const uint hi   = ltid & 1u;
    const int sg_base = n0 + int(sg) * 8;

    if (nb == 2) {
        const ulong x_off4 = ulong(ix) * 64ul + ulong(8u * sub + 4u * hi);
        half4 hv[4];
        hv[0] = hp[x_off4 + 0ul];
        hv[1] = hp[x_off4 + 1ul];
        hv[2] = hp[x_off4 + 2ul];
        hv[3] = hp[x_off4 + 3ul];
        float sx = 0.0f;
        if constexpr (FMT == IQ_FMT_Q2_K) {
            sx = iq_h4_sum(hv[0]) + iq_h4_sum(hv[1]) + iq_h4_sum(hv[2]) + iq_h4_sum(hv[3]);
        }
#pragma clang loop unroll(full)
        for (int pass = 0; pass < PASSES; ++pass) {
            const int o_base = sg_base + pass * NR;
            float a[NR];
#pragma clang loop unroll(full)
            for (int k = 0; k < NR; ++k) {
                const int o = o_base + k;
                a[k] = (o < no) ? iq_dot16_m1<FMT>(w_base + ulong(o) * row_bytes + ulong(ix) * SB_B, sub, hi, hv, sx)
                                : 0.0f;
            }
            float out_v[NR];
#pragma clang loop unroll(full)
            for (int k = 0; k < NR; ++k) out_v[k] = simd_sum(a[k]);
            if (lane == 0u) {
                if (((no & 3) == 0) && (o_base + 3 < no)) {
                    *reinterpret_cast<device float4*>(y_row + ulong(o_base)) =
                        float4(out_v[0], out_v[1], out_v[2], out_v[3]);
                } else {
                    for (int k = 0; k < NR; ++k) {
                        if (o_base + k < no) y_row[ulong(o_base + k)] = out_v[k];
                    }
                }
            }
        }
        return;
    }

#pragma clang loop unroll(full)
    for (int pass = 0; pass < PASSES; ++pass) {
        const int o_base = sg_base + pass * NR;
        float a[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int ib = int(ix); ib < nb; ib += 2) {
            const ulong x_off4 = ulong(ib) * 64ul + ulong(8u * sub + 4u * hi);
            half4 hv[4];
            hv[0] = hp[x_off4 + 0ul];
            hv[1] = hp[x_off4 + 1ul];
            hv[2] = hp[x_off4 + 2ul];
            hv[3] = hp[x_off4 + 3ul];
            float sx = 0.0f;
            if constexpr (FMT == IQ_FMT_Q2_K) {
                sx = iq_h4_sum(hv[0]) + iq_h4_sum(hv[1]) + iq_h4_sum(hv[2]) + iq_h4_sum(hv[3]);
            }
#pragma clang loop unroll(full)
            for (int k = 0; k < NR; ++k) {
                const int o = o_base + k;
                if (o < no) {
                    a[k] += iq_dot16_m1<FMT>(w_base + ulong(o) * row_bytes + ulong(ib) * SB_B, sub, hi, hv, sx);
                }
            }
        }
        float out_v[NR];
#pragma clang loop unroll(full)
        for (int k = 0; k < NR; ++k) out_v[k] = simd_sum(a[k]);
        if (lane == 0u) {
            for (int k = 0; k < NR; ++k) {
                if (o_base + k < no) y_row[ulong(o_base + k)] = out_v[k];
            }
        }
    }
}

// ====================================================================================================================
// ---- 4. Standalone 3-Regime Entry Points: GU (16 cols/TG) & Down (32 cols/TG, 100% 4-SG Active) --------------------
// ====================================================================================================================

// ---- GU Regime 1 (n_tok == 1 / No-Draft): 256 th / 8 SGs, 0 B TGSM, 0 NAX, NR=2 low-reg ----
template <int FMT>
kernel void poly_a10_moe_iq_gu_r1(constant MoeA10Args& a [[buffer(0)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    device const MmvqIdsGroup* grp = static_cast<device const MmvqIdsGroup*>(a.p[1]);
    const int g = int(tg.y);
    if (g >= grp->n_groups) return;
    const int s0 = grp->start[g];
    const int m  = grp->start[g + 1] - s0;
    if (m <= 0) return;
    const int eid = grp->expert_id[g];
    if (eid < 0) return;
    const int n0 = int(tg.x) * 16;
    if (n0 >= a.no) return;

    device const uchar* slot_base = static_cast<device const uchar* device const*>(a.p[0])[eid];
    device const uchar* wg_base   = slot_base + a.w_off;
    device const uchar* wu_base   = slot_base + a.up_off;
    device const half*  x_base    = static_cast<device const half*>(a.p[2]);
    device half*        h_ptr     = static_cast<device half*>(a.p[3]) + ulong(s0) * ulong(a.no);

    for (int r = 0; r < m; ++r) {
        iq_gu_simt_m1<FMT, 8>(wg_base, wu_base, a.row_bytes, x_base, grp->member[s0 + r], a.n_used,
                              h_ptr + ulong(r) * ulong(a.no), a.ni, a.no, n0, sg, lane);
    }
}

// ---- GU Regime 8 (2 <= n_tok <= 8 / DFlash2): 256 th / 8 SGs, 4 KiB TGSM, m==1 SIMT + TM=8 NAX only ----
template <int FMT>
kernel void poly_a10_moe_iq_gu_r8(constant MoeA10Args& a [[buffer(0)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    device const MmvqIdsGroup* grp = static_cast<device const MmvqIdsGroup*>(a.p[1]);
    const int g = int(tg.y);
    if (g >= grp->n_groups) return;
    const int s0 = grp->start[g];
    const int m  = grp->start[g + 1] - s0;
    if (m <= 0) return;
    const int eid = grp->expert_id[g];
    if (eid < 0) return;
    const int n0 = int(tg.x) * 16;
    if (n0 >= a.no) return;

    device const uchar* slot_base = static_cast<device const uchar* device const*>(a.p[0])[eid];
    device const uchar* wg_base   = slot_base + a.w_off;
    device const uchar* wu_base   = slot_base + a.up_off;
    device const half*  x_base    = static_cast<device const half*>(a.p[2]);
    device half*        h_ptr     = static_cast<device half*>(a.p[3]) + ulong(s0) * ulong(a.no);

    if (m == 1) {
        iq_gu_simt_m1<FMT, 8>(wg_base, wu_base, a.row_bytes, x_base, grp->member[s0], a.n_used,
                              h_ptr, a.ni, a.no, n0, sg, lane);
        return;
    }

    constexpr int K_HALF = 4;
    alignas(16) threadgroup uint4 red_raw[2 * K_HALF][32];  // 4 KiB (512 B/SG for TM=8)
    threadgroup int s_tok[8];
    const bool is_up = (int(sg) >= K_HALF);
    const int ksg    = is_up ? (int(sg) - K_HALF) : int(sg);
    const int n_sb   = a.ni >> 8;
    const int sb0    = (ksg * n_sb) / K_HALF;
    const int sb1    = ((ksg + 1) * n_sb) / K_HALF;
    device const uchar* w_src = is_up ? wu_base : wg_base;
    const int tid    = int(sg) * 32 + int(lane);

    for (int r0 = 0; r0 < m; r0 += 8) {
        const int rm = min(8, m - r0);
        if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < rm) s_tok[tid] = grp->member[s0 + r0 + tid] / a.n_used;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        iq_nax_coop_run<FMT, 8, true>(w_src, a.row_bytes, a.no, n0, a.ni, rm, sb0, sb1,
                                      x_base, s_tok, red_raw[sg], lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int tot_el = rm * 16;
        if (tid < tot_el) {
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
                h_ptr[ulong(r0 + r) * ulong(a.no) + ulong(n0 + f)] = iq_hsat(iq_swiglu(g_v, u_v));
            }
        }
    }
}

// ---- GU Regime 16 (n_tok >= 9 / Midbatch & Tree16): 256 th / 8 SGs, 8 KiB TGSM, TM=8/16 NAX ----
template <int FMT>
kernel void poly_a10_moe_iq_gu_mb(constant MoeA10Args& a [[buffer(0)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    device const MmvqIdsGroup* grp = static_cast<device const MmvqIdsGroup*>(a.p[1]);
    const int g = int(tg.y);
    if (g >= grp->n_groups) return;
    const int s0 = grp->start[g];
    const int m  = grp->start[g + 1] - s0;
    if (m <= 0) return;
    const int eid = grp->expert_id[g];
    if (eid < 0) return;
    const int n0 = int(tg.x) * 16;
    if (n0 >= a.no) return;

    device const uchar* slot_base = static_cast<device const uchar* device const*>(a.p[0])[eid];
    device const uchar* wg_base   = slot_base + a.w_off;
    device const uchar* wu_base   = slot_base + a.up_off;
    device const half*  x_base    = static_cast<device const half*>(a.p[2]);
    device half*        h_ptr     = static_cast<device half*>(a.p[3]) + ulong(s0) * ulong(a.no);

    if (m == 1) {
        iq_gu_simt_m1<FMT, 8>(wg_base, wu_base, a.row_bytes, x_base, grp->member[s0], a.n_used,
                              h_ptr, a.ni, a.no, n0, sg, lane);
        return;
    }

    constexpr int K_HALF = 4;
    alignas(16) threadgroup uint4 red_raw[2 * K_HALF][64];  // 8 KiB
    threadgroup int s_tok[16];
    const bool is_up = (int(sg) >= K_HALF);
    const int ksg    = is_up ? (int(sg) - K_HALF) : int(sg);
    const int n_sb   = a.ni >> 8;
    const int sb0    = (ksg * n_sb) / K_HALF;
    const int sb1    = ((ksg + 1) * n_sb) / K_HALF;
    device const uchar* w_src = is_up ? wu_base : wg_base;
    const int tid    = int(sg) * 32 + int(lane);

    for (int r0 = 0; r0 < m; r0 += 16) {
        const int rm = min(16, m - r0);
        if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < rm) s_tok[tid] = grp->member[s0 + r0 + tid] / a.n_used;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (rm <= 8) {
            iq_nax_coop_run<FMT, 8, true>(w_src, a.row_bytes, a.no, n0, a.ni, rm, sb0, sb1,
                                          x_base, s_tok, red_raw[sg], lane);
        } else {
            iq_nax_coop_run<FMT, 16, true>(w_src, a.row_bytes, a.no, n0, a.ni, rm, sb0, sb1,
                                           x_base, s_tok, red_raw[sg], lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int tot_el = rm * 16;
        if (tid < tot_el) {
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
                h_ptr[ulong(r0 + r) * ulong(a.no) + ulong(n0 + f)] = iq_hsat(iq_swiglu(g_v, u_v));
            }
        }
    }
}

// ---- Down Regime 1 (n_tok == 1 / No-Draft): 128 th / 4 SGs, 0 B TGSM, 0 NAX, 32 cols/TG (8 rows/SG) ----
template <int FMT>
kernel void poly_a10_moe_iq_dn_r1(constant MoeA10Args& a [[buffer(0)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    device const MmvqIdsGroup* grp = static_cast<device const MmvqIdsGroup*>(a.p[1]);
    const int g = int(tg.y);
    if (g >= grp->n_groups) return;
    const int s0 = grp->start[g];
    const int m  = grp->start[g + 1] - s0;
    if (m <= 0) return;
    const int eid = grp->expert_id[g];
    if (eid < 0) return;
    const int n0 = int(tg.x) * 32;
    if (n0 >= a.no) return;

    device const uchar* w_base = static_cast<device const uchar* device const*>(a.p[0])[eid] + a.w_off;
    device const half*  h_ptr  = static_cast<device const half*>(a.p[2]) + ulong(s0) * ulong(a.ni);
    device float*       d_out  = static_cast<device float*>(a.p[3]);

    for (int r = 0; r < m; ++r) {
        iq_dn_simt_m1_32<FMT>(w_base, a.row_bytes, h_ptr + ulong(r) * ulong(a.ni), grp->member[s0 + r], d_out,
                              a.ni, a.no, n0, sg, lane);
    }
}

// ---- Down Regime 8 (2 <= n_tok <= 8 / DFlash2): 128 th / 4 SGs, 2 KiB TGSM, 32 cols/TG (100% 4-SG active TM=8 NAX) ----
template <int FMT>
kernel void poly_a10_moe_iq_dn_r8(constant MoeA10Args& a [[buffer(0)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    device const MmvqIdsGroup* grp = static_cast<device const MmvqIdsGroup*>(a.p[1]);
    const int g = int(tg.y);
    if (g >= grp->n_groups) return;
    const int s0 = grp->start[g];
    const int m  = grp->start[g + 1] - s0;
    if (m <= 0) return;
    const int eid = grp->expert_id[g];
    if (eid < 0) return;
    const int n0 = int(tg.x) * 32;
    if (n0 >= a.no) return;

    device const uchar* w_base = static_cast<device const uchar* device const*>(a.p[0])[eid] + a.w_off;
    device const half*  h_ptr  = static_cast<device const half*>(a.p[2]) + ulong(s0) * ulong(a.ni);
    device float*       d_out  = static_cast<device float*>(a.p[3]);

    if (m == 1) {
        iq_dn_simt_m1_32<FMT>(w_base, a.row_bytes, h_ptr, grp->member[s0], d_out, a.ni, a.no, n0, sg, lane);
        return;
    }

    alignas(16) threadgroup uint4 red_raw[4][32];  // 2 KiB (512 B/SG for TM=8)
    const uint half_sg = uint(sg) >> 1u;
    const uint k_sg    = uint(sg) & 1u;
    const int  n_sb    = a.ni >> 8;
    const int  mid_sb  = n_sb >> 1;
    const int  sb0     = (k_sg == 0u) ? 0 : mid_sb;
    const int  sb1     = (k_sg == 0u) ? mid_sb : n_sb;
    const int  col0    = n0 + int(half_sg) * 16;
    const uint ltid    = (uint(sg) & 1u) * 32u + uint(lane);

    for (int r0 = 0; r0 < m; r0 += 8) {
        const int rm = min(8, m - r0);
        if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        iq_nax_coop_run<FMT, 8, false>(w_base, a.row_bytes, a.no, col0, a.ni, rm, sb0, sb1,
                                       h_ptr + ulong(r0) * ulong(a.ni), nullptr, red_raw[sg], lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int tot_el = rm * 16;
        threadgroup const float* r0p = reinterpret_cast<threadgroup const float*>(red_raw[half_sg * 2u]);
        threadgroup const float* r1p = reinterpret_cast<threadgroup const float*>(red_raw[half_sg * 2u + 1u]);
        for (int it = int(ltid); it < tot_el; it += 64) {
            const int r = it >> 4;
            const int f = it & 15;
            if (col0 + f < a.no) {
                d_out[ulong(grp->member[s0 + r0 + r]) * ulong(a.no) + ulong(col0 + f)] = r0p[it] + r1p[it];
            }
        }
    }
}

// ---- Down Regime 16 (n_tok >= 9 / Midbatch & Tree16): 128 th / 4 SGs, 4 KiB TGSM, 32 cols/TG (4-SG active TM=8/16) ----
template <int FMT>
kernel void poly_a10_moe_iq_dn_mb(constant MoeA10Args& a [[buffer(0)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    device const MmvqIdsGroup* grp = static_cast<device const MmvqIdsGroup*>(a.p[1]);
    const int g = int(tg.y);
    if (g >= grp->n_groups) return;
    const int s0 = grp->start[g];
    const int m  = grp->start[g + 1] - s0;
    if (m <= 0) return;
    const int eid = grp->expert_id[g];
    if (eid < 0) return;
    const int n0 = int(tg.x) * 32;
    if (n0 >= a.no) return;

    device const uchar* w_base = static_cast<device const uchar* device const*>(a.p[0])[eid] + a.w_off;
    device const half*  h_ptr  = static_cast<device const half*>(a.p[2]) + ulong(s0) * ulong(a.ni);
    device float*       d_out  = static_cast<device float*>(a.p[3]);

    if (m == 1) {
        iq_dn_simt_m1_32<FMT>(w_base, a.row_bytes, h_ptr, grp->member[s0], d_out, a.ni, a.no, n0, sg, lane);
        return;
    }

    alignas(16) threadgroup uint4 red_raw[4][64];  // 4 KiB (1 KiB/SG for TM=16)
    const uint half_sg = uint(sg) >> 1u;
    const uint k_sg    = uint(sg) & 1u;
    const int  n_sb    = a.ni >> 8;
    const int  mid_sb  = n_sb >> 1;
    const int  sb0     = (k_sg == 0u) ? 0 : mid_sb;
    const int  sb1     = (k_sg == 0u) ? mid_sb : n_sb;
    const int  col0    = n0 + int(half_sg) * 16;
    const uint ltid    = (uint(sg) & 1u) * 32u + uint(lane);

    for (int r0 = 0; r0 < m; r0 += 16) {
        const int rm = min(16, m - r0);
        if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rm <= 8) {
            iq_nax_coop_run<FMT, 8, false>(w_base, a.row_bytes, a.no, col0, a.ni, rm, sb0, sb1,
                                           h_ptr + ulong(r0) * ulong(a.ni), nullptr, red_raw[sg], lane);
        } else {
            iq_nax_coop_run<FMT, 16, false>(w_base, a.row_bytes, a.no, col0, a.ni, rm, sb0, sb1,
                                            h_ptr + ulong(r0) * ulong(a.ni), nullptr, red_raw[sg], lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int tot_el = rm * 16;
        threadgroup const float* r0p = reinterpret_cast<threadgroup const float*>(red_raw[half_sg * 2u]);
        threadgroup const float* r1p = reinterpret_cast<threadgroup const float*>(red_raw[half_sg * 2u + 1u]);
        for (int it = int(ltid); it < tot_el; it += 64) {
            const int r = it >> 4;
            const int f = it & 15;
            if (col0 + f < a.no) {
                d_out[ulong(grp->member[s0 + r0 + r]) * ulong(a.no) + ulong(col0 + f)] = r0p[it] + r1p[it];
            }
        }
    }
}

#ifndef POLY_IQ_MULTI_INST
#ifndef POLY_IQ_FMT
#define POLY_IQ_FMT IQ_FMT_IQ2_XS
#endif
template [[host_name("poly_a10_moe_iq_gu_r1")]] kernel decltype(poly_a10_moe_iq_gu_r1<POLY_IQ_FMT>) poly_a10_moe_iq_gu_r1<POLY_IQ_FMT>;
template [[host_name("poly_a10_moe_iq_gu_r8")]] kernel decltype(poly_a10_moe_iq_gu_r8<POLY_IQ_FMT>) poly_a10_moe_iq_gu_r8<POLY_IQ_FMT>;
template [[host_name("poly_a10_moe_iq_gu_mb")]] kernel decltype(poly_a10_moe_iq_gu_mb<POLY_IQ_FMT>) poly_a10_moe_iq_gu_mb<POLY_IQ_FMT>;
template [[host_name("poly_a10_moe_iq_dn_r1")]] kernel decltype(poly_a10_moe_iq_dn_r1<POLY_IQ_FMT>) poly_a10_moe_iq_dn_r1<POLY_IQ_FMT>;
template [[host_name("poly_a10_moe_iq_dn_r8")]] kernel decltype(poly_a10_moe_iq_dn_r8<POLY_IQ_FMT>) poly_a10_moe_iq_dn_r8<POLY_IQ_FMT>;
template [[host_name("poly_a10_moe_iq_dn_mb")]] kernel decltype(poly_a10_moe_iq_dn_mb<POLY_IQ_FMT>) poly_a10_moe_iq_dn_mb<POLY_IQ_FMT>;
#endif
