// metal/src/poly/qwen4_a10_midbatch_moe.metal - Opt-in Apple10 Ultra mid-batch
// Routed MoE kernels (STRATA_METAL_PLANAR_MOE_N16=2|midbatch):
//  1) 1-TG 3-bucket split plan kernel (n_expert <= 256, n_ent <= 4096, M_CAP = 32):
//     poly_a10_moe_plan_fused_1tg_split_m32
//     Partitions active experts into NAX tiles (17..32, (simt_max_m+1)..16, plus all
//     multi-tile full_t > 0 experts) and SIMT tiles (full_t == 0 && 1..simt_max_m) over
//     strictly disjoint row ranges, emitting 4 indirect dispatch descriptors at meta[4..19].
//  2) R=32..64 Hybrid m==1 SIMT kernels over Tile*K_N16:
//     - poly_a10_moe_simt_gu_4sg_m1_{q4_K,q5_K}: 4-SG (128 th), K_SG=2, gx=n_ff/8, 128 B TGSM
//     - poly_a10_moe_simt_dn_m1_{q5_K,q6_K}:     2-SG (64 th),  0 TGSM, 0 barriers, gx=n_embd/16
//  3) Whole-step Metal ICB-capturable adaptive DN kernels (R >= 12, MmvqIdsGroup):
//     - poly_a10_moe_dn_n16_midbatch_tm16_{q5_K,q6_K}: 2-SG (64 th), 2 KiB TGSM, persistent grid.y,
//       m in {1,2,3} 0-TGSM register-direct SIMT, m in {4..8} noinline TM=8 NAX,
//       m >= 9 noinline TM=16 NAX (with TM=8 tail).
// Compiled lazily into its own library ONLY when STRATA_METAL_PLANAR_MOE_N16=2|midbatch
// on apple10-ultra-96g+ (0 compile cost when OFF).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define A10_FMT_Q4_K_N16 212
#define A10_FMT_Q5_K_N16 213
#define A10_FMT_Q6_K_N16 214

struct MoeA10PlanSplitArgs {
    device void* p[6]; // 0:ids, 1:nax_tiles, 2:simt_tiles, 3:meta, 4:srt_tok, 5:pos
    uint n_ent;
    uint topk;
    uint n_expert;
    uint simt_max_m;
    uint gu_nax_gx;
    uint dn_nax_gx;
    uint gu_simt_gx;
    uint dn_simt_gx;
};
static_assert(sizeof(MoeA10PlanSplitArgs) == 80, "MoeA10PlanSplitArgs size mismatch");

struct MoeA10MppArgs {
    device void* p[6]; // 0:table, 1:x_or_h, 2:out_h, 3:tiles, 4:meta, 5:unused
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

struct MmvqIdsGroup {
    int n_groups;
    int expert_id[256];
    int start[257];
    int member[256];
};
static_assert(sizeof(MmvqIdsGroup) == 3080, "MmvqIdsGroup size mismatch");

struct MoeA10Args {
    device void* p[4];   // 0: table, 1: grp, 2: x_in (mid_h), 3: y_out (d_out)
    ulong row_bytes;
    ulong w_off;         // down_off
    ulong up_off;        // 0
    int ni;
    int no;
    int n_groups_cap;    // persistent grid_y stride (>= 1)
    int n_used;
};
static_assert(sizeof(MoeA10Args) == 72, "MoeA10Args size mismatch");

static inline half a10_hsat(float v) { return half(clamp(v, -65504.0f, 65504.0f)); }

static inline float a10_swiglu_fast(float g, float u, bool do_clamp, float clamp_limit) {
    if (do_clamp) {
        g = min(g, clamp_limit);
        u = clamp(u, -clamp_limit, clamp_limit);
    }
    const float gc = max(g, -80.0f);
    return ((g > -80.0f) ? (g / (1.0f + fast::exp2(-gc * 1.44269504f))) : 0.0f) * u;
}

static inline void a10_unpack_k45_scales_u4(uint4 h,
                                            thread half4& d_lo, thread half4& d_hi,
                                            thread half4& nm_lo, thread half4& nm_hi) {
    const half2 dd = as_type<half2>(h.x);
    const uint s0 = h.y, s1 = h.z, s2 = h.w;
    d_lo  = half4(as_type<uchar4>(s0 & 0x3F3F3F3Fu)) * dd.x;
    d_hi  = half4(as_type<uchar4>((s2 & 0x0F0F0F0Fu) | ((s0 >> 2u) & 0x30303030u))) * dd.x;
    nm_lo = -(half4(as_type<uchar4>(s1 & 0x3F3F3F3Fu)) * dd.y);
    nm_hi = -(half4(as_type<uchar4>(((s2 >> 4u) & 0x0F0F0F0Fu) | ((s1 >> 2u) & 0x30303030u))) * dd.y);
}

template <int SUB>
static inline uint a10_q5_hbit(uint qh) {
    if constexpr (SUB < 4)       return (qh << uint(4 - SUB)) & 0x10101010u;
    else if constexpr (SUB == 4) return qh & 0x10101010u;
    else                         return (qh >> uint(SUB - 4)) & 0x10101010u;
}

static inline uint2 a10_load_half_u4(device const uint4* tile, uint idx, uint side) {
    return reinterpret_cast<device const uint2*>(tile + idx)[side];
}

// ---- 1. Single-TG Fused 3-Bucket Split Plan (M_CAP = 32, n_expert <= 256, n_ent <= 4096) --------------------------

kernel void poly_a10_moe_plan_fused_1tg_split_m32(constant MoeA10PlanSplitArgs& a [[buffer(0)]],
                                                  ushort tid [[thread_index_in_threadgroup]],
                                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                                  ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint h[256];
    threadgroup uint s_eoff[256];
    threadgroup uint s_rows[8];
    threadgroup uint s_b[3][8];

    atomic_store_explicit(&h[tid], 0u, memory_order_relaxed);
    if (tid < 8u) {
        s_rows[tid] = 0u;
        s_b[0][tid] = 0u;
        s_b[1][tid] = 0u;
        s_b[2][tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const int* ids = static_cast<device const int*>(a.p[0]);
    int my_e[16];
    uint my_rk[16];
    uint my_cnt = 0u;
    for (uint i = uint(tid); i < a.n_ent && my_cnt < 16u; i += 256u) {
        const int ek = ids[i];
        my_e[my_cnt] = ek;
        if (ek >= 0 && uint(ek) < a.n_expert) {
            my_rk[my_cnt] = atomic_fetch_add_explicit(&h[uint(ek)], 1u, memory_order_relaxed);
        } else {
            my_rk[my_cnt] = 0u;
        }
        ++my_cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint e = uint(tid);
    const uint tot = (e < a.n_expert) ? atomic_load_explicit(&h[e], memory_order_relaxed) : 0u;
    const uint pr = simd_prefix_exclusive_sum(tot);
    if (lane == 31u) s_rows[sg] = pr + tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint orow = 0u, all_rows = 0u;
    for (uint s = 0u; s < 8u; ++s) {
        if (s < uint(sg)) orow += s_rows[s];
        all_rows += s_rows[s];
    }
    const uint r0 = orow + pr;
    s_eoff[e] = (e < a.n_expert) ? r0 : 0u;

    // Keep every multi-tile expert (tot > 32, full_t > 0) 100% on NAX so:
    //   1) no expert is loaded twice (once by NAX, once by SIMT), and
    //   2) non-deterministic atomic_fetch_add rank order can never flip a token between NAX and SIMT.
    // Clamp to 1u to match the m == 1 SIMT kernel contract (prevents silently dropping m >= 2 tiles).
    const uint simt_cap = min(a.simt_max_m, 1u);
    const uint full_t = tot >> 5u;
    const uint rem_t  = tot & 31u;
    const uint g0_rem = (rem_t > 16u) ? 1u : 0u;
    const uint g0 = full_t + g0_rem;
    const uint g2 = (full_t == 0u && rem_t > 0u && rem_t <= simt_cap) ? 1u : 0u;
    const uint g1 = (rem_t > 0u && rem_t <= 16u && g2 == 0u) ? 1u : 0u;

    const uint p0 = simd_prefix_exclusive_sum(g0);
    const uint p1 = simd_prefix_exclusive_sum(g1);
    const uint p2 = simd_prefix_exclusive_sum(g2);
    if (lane == 31u) {
        s_b[0][sg] = p0 + g0;
        s_b[1][sg] = p1 + g1;
        s_b[2][sg] = p2 + g2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint o0 = 0u, o1 = 0u, o2 = 0u;
    uint t0 = 0u, t1 = 0u, t2 = 0u;
    for (uint s = 0u; s < 8u; ++s) {
        if (s < uint(sg)) { o0 += s_b[0][s]; o1 += s_b[1][s]; o2 += s_b[2][s]; }
        t0 += s_b[0][s]; t1 += s_b[1][s]; t2 += s_b[2][s];
    }
    const uint n_nax  = t0 + t1;
    const uint n_simt = t2;

    device int4* nax_tiles  = static_cast<device int4*>(a.p[1]);
    device int4* simt_tiles = static_cast<device int4*>(a.p[2]);
    if (e < a.n_expert) {
        for (uint k = 0u; k < full_t; ++k) {
            nax_tiles[o0 + p0 + k] = int4(int(e), int(r0 + k * 32u), 32, 0);
        }
        if (g0_rem != 0u) {
            nax_tiles[o0 + p0 + full_t] = int4(int(e), int(r0 + full_t * 32u), int(rem_t), 0);
        } else if (g1 != 0u) {
            nax_tiles[t0 + o1 + p1] = int4(int(e), int(r0 + full_t * 32u), int(rem_t), 1);
        } else if (g2 != 0u) {
            simt_tiles[o2 + p2] = int4(int(e), int(r0 + full_t * 32u), int(rem_t), 2);
        }
    }

    device uint* meta = static_cast<device uint*>(a.p[3]);
    if (tid == 0u) {
        meta[0]  = n_nax;        meta[1]  = all_rows; meta[2]  = n_simt; meta[3]  = 0u;
        meta[4]  = a.gu_nax_gx;  meta[5]  = n_nax;    meta[6]  = 1u;     meta[7]  = 0u;
        meta[8]  = a.dn_nax_gx;  meta[9]  = n_nax;    meta[10] = 1u;     meta[11] = 0u;
        meta[12] = a.gu_simt_gx; meta[13] = n_simt;   meta[14] = 1u;     meta[15] = 0u;
        meta[16] = a.dn_simt_gx; meta[17] = n_simt;   meta[18] = 1u;     meta[19] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device int* srt_tok = static_cast<device int*>(a.p[4]);
    device int* pos     = static_cast<device int*>(a.p[5]);
    for (uint j = 0u; j < my_cnt; ++j) {
        const uint i = uint(tid) + j * 256u;
        const int ek = my_e[j];
        if (ek < 0 || uint(ek) >= a.n_expert) {
            pos[i] = -1;
        } else {
            const uint row = s_eoff[uint(ek)] + my_rk[j];
            srt_tok[row] = int(i / a.topk);
            pos[i] = int(row);
        }
    }
}

// ---- 2. Shared Register-Direct Half-Row SIMT Dot Helper (m in {1, 2, 3}) & Hybrid m==1 Kernels --------------------

#define MB_SACC(M_ROWS, SB, C, WA, WB, WC, WD) do { \
    const ulong _kb = ulong(((SB) * 256 + (C) * 64) >> 2) + ulong(_q); \
    const float4 _va = float4(WA), _vb = float4(WB), _vc = float4(WC), _vd = float4(WD); \
    _Pragma("clang loop unroll(full)") \
    for (int _r = 0; _r < (M_ROWS); ++_r) { \
        acc[_r] += dot(_va, float4(_xr[_r][_kb]))       + dot(_vb, float4(_xr[_r][_kb + 4ul])) + \
                   dot(_vc, float4(_xr[_r][_kb + 8ul])) + dot(_vd, float4(_xr[_r][_kb + 12ul])); \
    } \
} while (0)

#define MB_SQ4(M_ROWS, SB, C, Q, DA, MA, DB, MB) \
    MB_SACC(M_ROWS, SB, C, \
            fma(half4(as_type<uchar4>((Q).x & 0x0F0F0F0Fu)), (DA), (MA)), \
            fma(half4(as_type<uchar4>((Q).y & 0x0F0F0F0Fu)), (DA), (MA)), \
            fma(half4(as_type<uchar4>(((Q).x >> 4u) & 0x0F0F0F0Fu)), (DB), (MB)), \
            fma(half4(as_type<uchar4>(((Q).y >> 4u) & 0x0F0F0F0Fu)), (DB), (MB)))

#define MB_SQ5(M_ROWS, SB, C, Q, QH, DA, MA, DB, MB) \
    MB_SACC(M_ROWS, SB, C, \
            fma(half4(as_type<uchar4>(((Q).x & 0x0F0F0F0Fu) | a10_q5_hbit<2 * (C)>((QH).x))), (DA), (MA)), \
            fma(half4(as_type<uchar4>(((Q).y & 0x0F0F0F0Fu) | a10_q5_hbit<2 * (C)>((QH).y))), (DA), (MA)), \
            fma(half4(as_type<uchar4>((((Q).x >> 4u) & 0x0F0F0F0Fu) | a10_q5_hbit<2 * (C) + 1>((QH).x))), (DB), (MB)), \
            fma(half4(as_type<uchar4>((((Q).y >> 4u) & 0x0F0F0F0Fu) | a10_q5_hbit<2 * (C) + 1>((QH).y))), (DB), (MB)))

#define MB_SQ6(M_ROWS, SB, C, HI, QL, QH, SC, DH) do { \
    const half4 _q6ds = half4(as_type<char4>(SC)) * (DH); \
    const half4 _q6b  = -32.0h * _q6ds; \
    uint _qa, _qb, _qc, _qd; \
    if constexpr ((HI) == 0) { \
        _qa = ((QL).x & 0x0F0F0F0Fu)         | (((QH).x << 4u) & 0x30303030u); \
        _qb = ((QL).y & 0x0F0F0F0Fu)         | (((QH).y << 4u) & 0x30303030u); \
        _qc = (((QL).x >> 4u) & 0x0F0F0F0Fu) | (((QH).x << 2u) & 0x30303030u); \
        _qd = (((QL).y >> 4u) & 0x0F0F0F0Fu) | (((QH).y << 2u) & 0x30303030u); \
    } else { \
        _qa = ((QL).x & 0x0F0F0F0Fu)         | ((QH).x & 0x30303030u); \
        _qb = ((QL).y & 0x0F0F0F0Fu)         | ((QH).y & 0x30303030u); \
        _qc = (((QL).x >> 4u) & 0x0F0F0F0Fu) | (((QH).x >> 2u) & 0x30303030u); \
        _qd = (((QL).y >> 4u) & 0x0F0F0F0Fu) | (((QH).y >> 2u) & 0x30303030u); \
    } \
    MB_SACC(M_ROWS, SB, C, \
            fma(half4(as_type<uchar4>(_qa)), _q6ds.x, _q6b.x), \
            fma(half4(as_type<uchar4>(_qb)), _q6ds.y, _q6b.y), \
            fma(half4(as_type<uchar4>(_qc)), _q6ds.z, _q6b.z), \
            fma(half4(as_type<uchar4>(_qd)), _q6ds.w, _q6b.w)); \
} while (0)

template <int FMT, int M_ROWS>
static inline void a10_simt_half_dot_range(device const uchar* w_base,
                                           int tile_g, int n_sb, int sb0, int sb1,
                                           device const half* x_ptr, int ni,
                                           ushort lane, uint side,
                                           thread float (&acc)[M_ROWS]) {
    constexpr ulong TU4 = (FMT == A10_FMT_Q4_K_N16) ? 144ul
                        : ((FMT == A10_FMT_Q5_K_N16) ? 176ul : 210ul);
    device const uint4* tile = reinterpret_cast<device const uint4*>(w_base) +
                               (ulong(tile_g) * ulong(n_sb) + ulong(sb0)) * TU4;
    const uint _slot = uint(lane);
    const uint _q = _slot >> 3u;
    const uint _np = _slot & 7u;
    const uint _hidx = side * 8u + _np;
    device const half4* _xr[M_ROWS];
#pragma clang loop unroll(full)
    for (int r = 0; r < M_ROWS; ++r) {
        _xr[r] = reinterpret_cast<device const half4*>(x_ptr + ulong(r) * ulong(ni));
        acc[r] = 0.0f;
    }

    if (sb0 < sb1) {
        if constexpr (FMT == A10_FMT_Q4_K_N16) {
            uint4 h = tile[_hidx];
            uint2 qc = a10_load_half_u4(tile, 16u + _slot, side);
            for (int sb = sb0; sb < sb1; ++sb) {
                half4 dl, dh, ml, mh;
                a10_unpack_k45_scales_u4(h, dl, dh, ml, mh);
                uint2 qn = a10_load_half_u4(tile, 48u + _slot, side);
                MB_SQ4(M_ROWS, sb, 0, qc, dl.x, ml.x, dl.y, ml.y);
                qc = a10_load_half_u4(tile, 80u + _slot, side);
                MB_SQ4(M_ROWS, sb, 1, qn, dl.z, ml.z, dl.w, ml.w);
                qn = a10_load_half_u4(tile, 112u + _slot, side);
                MB_SQ4(M_ROWS, sb, 2, qc, dh.x, mh.x, dh.y, mh.y);
                tile += 144ul;
                if (sb + 1 < sb1) {
                    h = tile[_hidx];
                    qc = a10_load_half_u4(tile, 16u + _slot, side);
                }
                MB_SQ4(M_ROWS, sb, 3, qn, dh.z, mh.z, dh.w, mh.w);
            }
        } else if constexpr (FMT == A10_FMT_Q5_K_N16) {
            uint4 h = tile[_hidx];
            uint2 qhc = a10_load_half_u4(tile, 16u + _slot, side);
            uint2 qc  = a10_load_half_u4(tile, 48u + _slot, side);
            for (int sb = sb0; sb < sb1; ++sb) {
                half4 dl, dh, ml, mh;
                a10_unpack_k45_scales_u4(h, dl, dh, ml, mh);
                const uint2 qh = qhc;
                uint2 qn = a10_load_half_u4(tile, 80u + _slot, side);
                MB_SQ5(M_ROWS, sb, 0, qc, qh, dl.x, ml.x, dl.y, ml.y);
                qc = a10_load_half_u4(tile, 112u + _slot, side);
                MB_SQ5(M_ROWS, sb, 1, qn, qh, dl.z, ml.z, dl.w, ml.w);
                qn = a10_load_half_u4(tile, 144u + _slot, side);
                MB_SQ5(M_ROWS, sb, 2, qc, qh, dh.x, mh.x, dh.y, mh.y);
                tile += 176ul;
                if (sb + 1 < sb1) {
                    h = tile[_hidx];
                    qhc = a10_load_half_u4(tile, 16u + _slot, side);
                    qc  = a10_load_half_u4(tile, 48u + _slot, side);
                }
                MB_SQ5(M_ROWS, sb, 3, qn, qh, dh.z, mh.z, dh.w, mh.w);
            }
        } else {
            uint4 sc = tile[_hidx];
            half2 dp = reinterpret_cast<device const half2*>(tile + 16u)[_np];
            uint2 qhc = a10_load_half_u4(tile, 18u + _slot, side);
            uint2 qlc = a10_load_half_u4(tile, 82u + _slot, side);
            for (int sb = sb0; sb < sb1; ++sb) {
                const uint4 scc = sc;
                const half dc = (side == 0u) ? dp.x : dp.y;
                const uint2 qh0 = qhc;
                uint2 qln = a10_load_half_u4(tile, 114u + _slot, side);
                uint2 qh1 = a10_load_half_u4(tile, 50u + _slot, side);
                MB_SQ6(M_ROWS, sb, 0, 0, qlc, qh0, scc.x, dc);
                qlc = a10_load_half_u4(tile, 146u + _slot, side);
                MB_SQ6(M_ROWS, sb, 1, 1, qln, qh0, scc.y, dc);
                qln = a10_load_half_u4(tile, 178u + _slot, side);
                MB_SQ6(M_ROWS, sb, 2, 0, qlc, qh1, scc.z, dc);
                tile += 210ul;
                if (sb + 1 < sb1) {
                    sc = tile[_hidx];
                    dp = reinterpret_cast<device const half2*>(tile + 16u)[_np];
                    qhc = a10_load_half_u4(tile, 18u + _slot, side);
                    qlc = a10_load_half_u4(tile, 82u + _slot, side);
                }
                MB_SQ6(M_ROWS, sb, 3, 1, qln, qh1, scc.w, dc);
            }
        }
    }

#pragma clang loop unroll(full)
    for (int r = 0; r < M_ROWS; ++r) {
        acc[r] += simd_shuffle_xor(acc[r], 8u);
        acc[r] += simd_shuffle_xor(acc[r], 16u);
    }
}

#undef MB_SQ6
#undef MB_SQ5
#undef MB_SQ4
#undef MB_SACC

// 4-SG (128 threads), K_SG = 2, gx = n_ff / 8, 128 B TGSM (m == 1).
template <int FMT>
kernel void poly_a10_moe_simt_gu_4sg_m1_t(constant MoeA10MppArgs& a [[buffer(0)]],
                                          uint3 tg [[threadgroup_position_in_grid]],
                                          ushort sg [[simdgroup_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]]) {
    if (tg.y >= static_cast<device const uint*>(a.p[4])[2]) return;
    const int4 tl = static_cast<device const int4*>(a.p[3])[tg.y];
    const int e = tl.x, row0 = tl.y, m = tl.z, f0 = int(tg.x) * 8;
    if (m != 1 || f0 >= int(a.n_ff)) return;

    const int tile_g = int(tg.x) >> 1;
    const uint side = uint(tg.x) & 1u;
    const int k_sg = int(sg & 1u);
    const int K = int(a.n_embd);
    const int n_sb = K >> 8;
    const int mid_sb = n_sb >> 1;
    const int sb0 = (k_sg == 0) ? 0 : mid_sb;
    const int sb1 = (k_sg == 0) ? mid_sb : n_sb;

    device const uchar* w_src =
        static_cast<device const uchar* device const*>(a.p[0])[e] + ((sg >= 2u) ? a.up_off : 0ul);
    device const half* x_row = static_cast<device const half*>(a.p[1]) + ulong(row0) * ulong(K);
    device half* hs = static_cast<device half*>(a.p[2]);

    alignas(16) threadgroup float s_gu[4][8]; // 128 B TGSM
    float v[1];
    a10_simt_half_dot_range<FMT, 1>(w_src, tile_g, n_sb, sb0, sb1, x_row, K, lane, side, v);
    if (lane < 8u) s_gu[sg][lane] = v[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = uint(sg) * 32u + uint(lane);
    if (tid < 8u && f0 + int(tid) < int(a.n_ff)) {
        const bool do_clamp = (a.clamp_limit > 0.0f && isfinite(a.clamp_limit));
        hs[ulong(row0) * ulong(a.n_ff) + ulong(f0) + ulong(tid)] = a10_hsat(
            a10_swiglu_fast(s_gu[0][tid] + s_gu[1][tid],
                            s_gu[2][tid] + s_gu[3][tid],
                            do_clamp, a.clamp_limit));
    }
}

// 2-SG (64 threads), 0 TGSM, 0 barriers, gx = n_embd / 16 (m == 1).
template <int FMT>
kernel void poly_a10_moe_simt_dn_m1_t(constant MoeA10MppArgs& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    if (tg.y >= static_cast<device const uint*>(a.p[4])[2]) return;
    const int4 tl = static_cast<device const int4*>(a.p[3])[tg.y];
    const int e = tl.x, row0 = tl.y, m = tl.z, tile_g = int(tg.x);
    if (m != 1) return;

    device const uchar* w_dn =
        static_cast<device const uchar* device const*>(a.p[0])[e] + a.down_off;
    const int K = int(a.n_ff);
    const int n_sb = K >> 8;
    device const half* h_row = static_cast<device const half*>(a.p[1]) + ulong(row0) * ulong(K);
    device half* ye = static_cast<device half*>(a.p[2]);
    const uint side = uint(sg);
    const ulong col = ulong(tile_g * 16) + ulong(side * 8u + uint(lane));

    float v[1];
    a10_simt_half_dot_range<FMT, 1>(w_dn, tile_g, n_sb, 0, n_sb, h_row, K, lane, side, v);
    if (lane < 8u && col < ulong(a.n_embd)) {
        ye[ulong(row0) * ulong(a.n_embd) + col] = a10_hsat(v[0]);
    }
}

// ---- 3. Whole-Step ICB-Capturable Adaptive TM=16-for-m>=9 DN Kernels (2 SGs, 2 KiB TGSM) --------------------------

#define MB_RW_STORE_M1(W0A, W0B, W0C, W0D, W1A, W1B, W1C, W1D) \
    rw[ 0] = (W0A).x; rw[ 1] = (W0A).y; rw[ 2] = (W0A).z; rw[ 3] = (W0A).w; \
    rw[ 4] = (W1A).x; rw[ 5] = (W1A).y; rw[ 6] = (W1A).z; rw[ 7] = (W1A).w; \
    rw[ 8] = (W0B).x; rw[ 9] = (W0B).y; rw[10] = (W0B).z; rw[11] = (W0B).w; \
    rw[12] = (W1B).x; rw[13] = (W1B).y; rw[14] = (W1B).z; rw[15] = (W1B).w; \
    rw[16] = (W0C).x; rw[17] = (W0C).y; rw[18] = (W0C).z; rw[19] = (W0C).w; \
    rw[20] = (W1C).x; rw[21] = (W1C).y; rw[22] = (W1C).z; rw[23] = (W1C).w; \
    rw[24] = (W0D).x; rw[25] = (W0D).y; rw[26] = (W0D).z; rw[27] = (W0D).w; \
    rw[28] = (W1D).x; rw[29] = (W1D).y; rw[30] = (W1D).z; rw[31] = (W1D).w;

#define MB_DECODE_Q5K_STEP(C, QU4, QHU4, D0A, NM0A, D0B, NM0B, D1A, NM1A, D1B, NM1B) \
    do { \
        const uint _q0a = ((QU4).x & 0x0F0F0F0Fu)         | a10_q5_hbit<2 * (C)    >((QHU4).x); \
        const uint _q0b = ((QU4).y & 0x0F0F0F0Fu)         | a10_q5_hbit<2 * (C)    >((QHU4).y); \
        const uint _q0c = (((QU4).x >> 4u) & 0x0F0F0F0Fu) | a10_q5_hbit<2 * (C) + 1>((QHU4).x); \
        const uint _q0d = (((QU4).y >> 4u) & 0x0F0F0F0Fu) | a10_q5_hbit<2 * (C) + 1>((QHU4).y); \
        const uint _q1a = ((QU4).z & 0x0F0F0F0Fu)         | a10_q5_hbit<2 * (C)    >((QHU4).z); \
        const uint _q1b = ((QU4).w & 0x0F0F0F0Fu)         | a10_q5_hbit<2 * (C)    >((QHU4).w); \
        const uint _q1c = (((QU4).z >> 4u) & 0x0F0F0F0Fu) | a10_q5_hbit<2 * (C) + 1>((QHU4).z); \
        const uint _q1d = (((QU4).w >> 4u) & 0x0F0F0F0Fu) | a10_q5_hbit<2 * (C) + 1>((QHU4).w); \
        const half4 _w0a = fma(half4(as_type<uchar4>(_q0a)), (D0A), (NM0A)); \
        const half4 _w0b = fma(half4(as_type<uchar4>(_q0b)), (D0A), (NM0A)); \
        const half4 _w0c = fma(half4(as_type<uchar4>(_q0c)), (D0B), (NM0B)); \
        const half4 _w0d = fma(half4(as_type<uchar4>(_q0d)), (D0B), (NM0B)); \
        const half4 _w1a = fma(half4(as_type<uchar4>(_q1a)), (D1A), (NM1A)); \
        const half4 _w1b = fma(half4(as_type<uchar4>(_q1b)), (D1A), (NM1A)); \
        const half4 _w1c = fma(half4(as_type<uchar4>(_q1c)), (D1B), (NM1B)); \
        const half4 _w1d = fma(half4(as_type<uchar4>(_q1d)), (D1B), (NM1B)); \
        MB_RW_STORE_M1(_w0a, _w0b, _w0c, _w0d, _w1a, _w1b, _w1c, _w1d) \
    } while (0)

#define MB_DECODE_Q6K_STEP(HI, QLU4, QHU4, SC0_W, SC1_W, D0_H, D1_H) \
    do { \
        const half4 _ds0 = half4(as_type<char4>(SC0_W)) * (D0_H); \
        const half4 _ds1 = half4(as_type<char4>(SC1_W)) * (D1_H); \
        const half4 _b0  = -32.0h * _ds0; \
        const half4 _b1  = -32.0h * _ds1; \
        uint _q0a, _q0b, _q0c, _q0d, _q1a, _q1b, _q1c, _q1d; \
        if constexpr ((HI) == 0) { \
            _q0a = ((QLU4).x & 0x0F0F0F0Fu)         | (((QHU4).x << 4u) & 0x30303030u); \
            _q0b = ((QLU4).y & 0x0F0F0F0Fu)         | (((QHU4).y << 4u) & 0x30303030u); \
            _q0c = (((QLU4).x >> 4u) & 0x0F0F0F0Fu) | (((QHU4).x << 2u) & 0x30303030u); \
            _q0d = (((QLU4).y >> 4u) & 0x0F0F0F0Fu) | (((QHU4).y << 2u) & 0x30303030u); \
            _q1a = ((QLU4).z & 0x0F0F0F0Fu)         | (((QHU4).z << 4u) & 0x30303030u); \
            _q1b = ((QLU4).w & 0x0F0F0F0Fu)         | (((QHU4).w << 4u) & 0x30303030u); \
            _q1c = (((QLU4).z >> 4u) & 0x0F0F0F0Fu) | (((QHU4).z << 2u) & 0x30303030u); \
            _q1d = (((QLU4).w >> 4u) & 0x0F0F0F0Fu) | (((QHU4).w << 2u) & 0x30303030u); \
        } else { \
            _q0a = ((QLU4).x & 0x0F0F0F0Fu)         | ((QHU4).x         & 0x30303030u); \
            _q0b = ((QLU4).y & 0x0F0F0F0Fu)         | ((QHU4).y         & 0x30303030u); \
            _q0c = (((QLU4).x >> 4u) & 0x0F0F0F0Fu) | (((QHU4).x >> 2u) & 0x30303030u); \
            _q0d = (((QLU4).y >> 4u) & 0x0F0F0F0Fu) | (((QHU4).y >> 2u) & 0x30303030u); \
            _q1a = ((QLU4).z & 0x0F0F0F0Fu)         | ((QHU4).z         & 0x30303030u); \
            _q1b = ((QLU4).w & 0x0F0F0F0Fu)         | ((QHU4).w         & 0x30303030u); \
            _q1c = (((QLU4).z >> 4u) & 0x0F0F0F0Fu) | (((QHU4).z >> 2u) & 0x30303030u); \
            _q1d = (((QLU4).w >> 4u) & 0x0F0F0F0Fu) | (((QHU4).w >> 2u) & 0x30303030u); \
        } \
        const half4 _w0a = fma(half4(as_type<uchar4>(_q0a)), _ds0.x, _b0.x); \
        const half4 _w0b = fma(half4(as_type<uchar4>(_q0b)), _ds0.y, _b0.y); \
        const half4 _w0c = fma(half4(as_type<uchar4>(_q0c)), _ds0.z, _b0.z); \
        const half4 _w0d = fma(half4(as_type<uchar4>(_q0d)), _ds0.w, _b0.w); \
        const half4 _w1a = fma(half4(as_type<uchar4>(_q1a)), _ds1.x, _b1.x); \
        const half4 _w1b = fma(half4(as_type<uchar4>(_q1b)), _ds1.y, _b1.y); \
        const half4 _w1c = fma(half4(as_type<uchar4>(_q1c)), _ds1.z, _b1.z); \
        const half4 _w1d = fma(half4(as_type<uchar4>(_q1d)), _ds1.w, _b1.w); \
        MB_RW_STORE_M1(_w0a, _w0b, _w0c, _w0d, _w1a, _w1b, _w1c, _w1d) \
    } while (0)

template <int FMT>
static inline half midbatch_dn_fallback_elem(device const uint4* tile, uint n, uint k_in_256) {
    const uint c = k_in_256 >> 6u;
    const uint k64 = k_in_256 & 63u;
    const uint hi32 = k64 >> 5u;
    const uint l32 = k64 & 31u;
    const uint is16 = l32 >> 4u;
    const uint l16 = l32 & 15u;
    const uint q = l16 >> 2u;
    const uint b = l16 & 3u;
    const uint np = n & 7u;
    const uint side = n >> 3u;
    const uint slot = q * 8u + np;
    if constexpr (FMT == A10_FMT_Q5_K_N16) {
        half4 d_lo, d_hi, nm_lo, nm_hi;
        a10_unpack_k45_scales_u4(tile[n], d_lo, d_hi, nm_lo, nm_hi);
        const uint sub = 2u * c + hi32;
        const half dl = (sub < 4u) ? d_lo[sub] : d_hi[sub - 4u];
        const half nm = (sub < 4u) ? nm_lo[sub] : nm_hi[sub - 4u];
        const uint4 qu = tile[48u + 32u * c + slot];
        const uint w = (side == 0u) ? ((is16 == 0u) ? qu.x : qu.y) : ((is16 == 0u) ? qu.z : qu.w);
        uint nib = ((w >> (8u * b)) >> (hi32 ? 4u : 0u)) & 0xFu;
        const uint4 qhu = tile[16u + slot];
        const uint hw = (side == 0u) ? ((is16 == 0u) ? qhu.x : qhu.y) : ((is16 == 0u) ? qhu.z : qhu.w);
        nib |= (((hw >> (8u * b)) >> sub) & 1u) << 4u;
        return fma(half(nib), dl, nm);
    } else {
        const uint h6 = c >> 1u, hi = c & 1u;
        const uint4 sc = tile[n];
        const uint sc_w = (c == 0u) ? sc.x : (c == 1u) ? sc.y : (c == 2u) ? sc.z : sc.w;
        const char4 sc4 = as_type<char4>(sc_w);
        const half2 dp = reinterpret_cast<device const half2*>(tile + 16u)[np];
        const half d_h = (side == 0u) ? dp.x : dp.y;
        const half ds = half(sc4[hi32 * 2u + is16]) * d_h;
        const uint4 qlu = tile[82u + 32u * c + slot];
        const uint4 qhu = tile[18u + 32u * h6 + slot];
        const uint lw = (side == 0u) ? ((is16 == 0u) ? qlu.x : qlu.y) : ((is16 == 0u) ? qlu.z : qlu.w);
        const uint hw = (side == 0u) ? ((is16 == 0u) ? qhu.x : qhu.y) : ((is16 == 0u) ? qhu.z : qhu.w);
        const uint l4 = ((lw >> (8u * b)) >> (hi32 ? 4u : 0u)) & 0xFu;
        const uint hshift = 2u * (hi * 2u + hi32);
        const uint h2 = ((hw >> (8u * b)) >> hshift) & 3u;
        return (half(l4 | (h2 << 4u)) - 32.0h) * ds;
    }
}

#define PLANAR_CHECK_LANE_PAIR_N8(LANE_OK_VAR) \
    bool LANE_OK_VAR = (rw.get_capacity() == 32); \
    if (LANE_OK_VAR) { \
        for (uint16_t _g = 0; _g < 8 && LANE_OK_VAR; ++_g) { \
            const auto _b = rw.get_multidimensional_index(uint16_t(_g * 4)); \
            LANE_OK_VAR = ((_b[0] & 3) == 0); \
            for (uint16_t _s = 1; _s < 4 && LANE_OK_VAR; ++_s) { \
                const auto _e = rw.get_multidimensional_index(uint16_t(_g * 4 + _s)); \
                LANE_OK_VAR = (_e[0] == _b[0] + int(_s)) && (_e[1] == _b[1]); \
            } \
        } \
    } \
    if (LANE_OK_VAR) { \
        const auto _i0 = rw.get_multidimensional_index(uint16_t(0)); \
        const auto _i1 = rw.get_multidimensional_index(uint16_t(4)); \
        const auto _i2 = rw.get_multidimensional_index(uint16_t(8)); \
        const auto _i3 = rw.get_multidimensional_index(uint16_t(12)); \
        const auto _i4 = rw.get_multidimensional_index(uint16_t(16)); \
        const auto _i5 = rw.get_multidimensional_index(uint16_t(20)); \
        const auto _i6 = rw.get_multidimensional_index(uint16_t(24)); \
        const auto _i7 = rw.get_multidimensional_index(uint16_t(28)); \
        LANE_OK_VAR = (_i0[0] < 16) && (_i1[0] == _i0[0]) && (_i0[1] < 8) && (_i1[1] == _i0[1] + 8) && \
                      (_i2[0] == _i0[0] + 16 && _i2[1] == _i0[1]) && \
                      (_i4[0] == _i0[0] + 32 && _i4[1] == _i0[1]) && \
                      (_i6[0] == _i0[0] + 48 && _i6[1] == _i0[1]) && \
                      (_i3[0] == _i1[0] + 16 && _i3[1] == _i1[1]) && \
                      (_i5[0] == _i1[0] + 32 && _i5[1] == _i1[1]) && \
                      (_i7[0] == _i1[0] + 48 && _i7[1] == _i1[1]); \
    }

#define MB_DN_K64_PIPE_LOOP(FMT_T, W_BASE, TILE_G, N_SB, SB0, SB1, RUN_STEP) \
    do { \
        constexpr ulong _TILE_U4 = ((FMT_T) == A10_FMT_Q5_K_N16) ? 176ul : 210ul; \
        device const uint4* _tile = reinterpret_cast<device const uint4*>(W_BASE) \
                                  + (ulong(TILE_G) * ulong(N_SB) + ulong(SB0)) * _TILE_U4; \
        PLANAR_CHECK_LANE_PAIR_N8(_lane_ok) \
        if (simd_all(_lane_ok)) { \
            const auto _ix0 = rw.get_multidimensional_index(uint16_t(0)); \
            const uint _q = uint(_ix0[0]) >> 2u; \
            const uint _np = uint(_ix0[1]); \
            const uint _slot = _q * 8u + _np; \
            if ((SB0) < (SB1)) { \
                if constexpr ((FMT_T) == A10_FMT_Q5_K_N16) { \
                    uint4 _h0 = _tile[_np], _h1 = _tile[_np + 8u]; \
                    uint4 _qh_cur = _tile[16u + _slot]; \
                    uint4 _q_cur  = _tile[48u + _slot]; \
                    for (int _sb = (SB0); _sb < (SB1); ++_sb) { \
                        half4 _d0l, _d0h, _m0l, _m0h, _d1l, _d1h, _m1l, _m1h; \
                        a10_unpack_k45_scales_u4(_h0, _d0l, _d0h, _m0l, _m0h); \
                        a10_unpack_k45_scales_u4(_h1, _d1l, _d1h, _m1l, _m1h); \
                        const uint4 _qh = _qh_cur; \
                        uint4 _q_nxt = _tile[80u + _slot]; \
                        MB_DECODE_Q5K_STEP(0, _q_cur, _qh, _d0l.x, _m0l.x, _d0l.y, _m0l.y, _d1l.x, _m1l.x, _d1l.y, _m1l.y); \
                        RUN_STEP(_sb, 0) \
                        _q_cur = _tile[112u + _slot]; \
                        MB_DECODE_Q5K_STEP(1, _q_nxt, _qh, _d0l.z, _m0l.z, _d0l.w, _m0l.w, _d1l.z, _m1l.z, _d1l.w, _m1l.w); \
                        RUN_STEP(_sb, 1) \
                        _q_nxt = _tile[144u + _slot]; \
                        MB_DECODE_Q5K_STEP(2, _q_cur, _qh, _d0h.x, _m0h.x, _d0h.y, _m0h.y, _d1h.x, _m1h.x, _d1h.y, _m1h.y); \
                        RUN_STEP(_sb, 2) \
                        _tile += 176ul; \
                        if (_sb + 1 < (SB1)) { \
                            _h0 = _tile[_np]; _h1 = _tile[_np + 8u]; \
                            _qh_cur = _tile[16u + _slot]; _q_cur = _tile[48u + _slot]; \
                        } \
                        MB_DECODE_Q5K_STEP(3, _q_nxt, _qh, _d0h.z, _m0h.z, _d0h.w, _m0h.w, _d1h.z, _m1h.z, _d1h.w, _m1h.w); \
                        RUN_STEP(_sb, 3) \
                    } \
                } else { \
                    uint4 _sc0 = _tile[_np], _sc1 = _tile[_np + 8u]; \
                    half2 _dp  = reinterpret_cast<device const half2*>(_tile + 16u)[_np]; \
                    uint4 _qh_cur = _tile[18u + _slot]; \
                    uint4 _ql_cur = _tile[82u + _slot]; \
                    for (int _sb = (SB0); _sb < (SB1); ++_sb) { \
                        const uint4 _sc0_c = _sc0, _sc1_c = _sc1; \
                        const half2 _dp_c  = _dp; \
                        const uint4 _qh0   = _qh_cur; \
                        uint4 _ql_nxt = _tile[114u + _slot]; \
                        uint4 _qh1    = _tile[50u + _slot]; \
                        MB_DECODE_Q6K_STEP(0, _ql_cur, _qh0, _sc0_c.x, _sc1_c.x, _dp_c.x, _dp_c.y); \
                        RUN_STEP(_sb, 0) \
                        _ql_cur = _tile[146u + _slot]; \
                        MB_DECODE_Q6K_STEP(1, _ql_nxt, _qh0, _sc0_c.y, _sc1_c.y, _dp_c.x, _dp_c.y); \
                        RUN_STEP(_sb, 1) \
                        _ql_nxt = _tile[178u + _slot]; \
                        MB_DECODE_Q6K_STEP(0, _ql_cur, _qh1, _sc0_c.z, _sc1_c.z, _dp_c.x, _dp_c.y); \
                        RUN_STEP(_sb, 2) \
                        _tile += 210ul; \
                        if (_sb + 1 < (SB1)) { \
                            _sc0 = _tile[_np]; _sc1 = _tile[_np + 8u]; \
                            _dp  = reinterpret_cast<device const half2*>(_tile + 16u)[_np]; \
                            _qh_cur = _tile[18u + _slot]; _ql_cur = _tile[82u + _slot]; \
                        } \
                        MB_DECODE_Q6K_STEP(1, _ql_nxt, _qh1, _sc0_c.w, _sc1_c.w, _dp_c.x, _dp_c.y); \
                        RUN_STEP(_sb, 3) \
                    } \
                } \
            } \
        } else { \
            const uint16_t _cap = rw.get_capacity(); \
            for (int _sb = (SB0); _sb < (SB1); ++_sb) { \
                for (int _c = 0; _c < 4; ++_c) { \
                    for (uint16_t _i = 0; _i < _cap; ++_i) { \
                        if (rw.is_valid_element(_i)) { \
                            const auto _ix = rw.get_multidimensional_index(uint16_t(_i)); \
                            rw[_i] = midbatch_dn_fallback_elem<FMT_T>(_tile, uint(_ix[1]), uint(_c * 64 + int(_ix[0]))); \
                        } \
                    } \
                    if (_c == 0)      { RUN_STEP(_sb, 0) } \
                    else if (_c == 1) { RUN_STEP(_sb, 1) } \
                    else if (_c == 2) { RUN_STEP(_sb, 2) } \
                    else              { RUN_STEP(_sb, 3) } \
                } \
                _tile += _TILE_U4; \
            } \
        } \
    } while (0)

template <int FMT, int TM>
static __attribute__((noinline)) void midbatch_icb_dn_nax_body(device const uchar* w_base, int tile_g,
                                                               int n_sb, int sb0, int sb1, int ni,
                                                               int rm, device half* h_tile,
                                                               threadgroup float* red_sg) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tH(h_tile, dextents<int32_t, 2>(ni, rm));
    constexpr auto desc = matmul2d_descriptor(TM, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tH.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

#define MB_RUN_TH(SB, C) { auto _mA = tH.slice((SB) * 256 + (C) * 64, 0); op.run(_mA, rw, acc); }
    MB_DN_K64_PIPE_LOOP(FMT, w_base, tile_g, n_sb, sb0, sb1, MB_RUN_TH);
#undef MB_RUN_TH

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(red_sg, dextents<int32_t, 2>(16, TM));
    acc.store(tRed);
}

#undef MB_DN_K64_PIPE_LOOP
#undef PLANAR_CHECK_LANE_PAIR_N8
#undef MB_DECODE_Q6K_STEP
#undef MB_DECODE_Q5K_STEP
#undef MB_RW_STORE_M1

// 2 SGs (64 th/TG), exact 2 KiB TGSM: persistent bounded grid.y loop;
// m in {1, 2, 3} 0-TGSM register-direct SIMT; m in {4..8} noinline TM=8 NAX;
// m >= 9 noinline TM=16 NAX (with TM=8 tail).
template <int FMT>
kernel void poly_a10_moe_dn_n16_midbatch_tm16_t(constant MoeA10Args& a [[buffer(0)]],
                                                uint2 tg [[threadgroup_position_in_grid]],
                                                ushort sg [[simdgroup_index_in_threadgroup]],
                                                ushort lane [[thread_index_in_simdgroup]]) {
    const int tile_g = int(tg.x);
    const int n0 = tile_g * 16;
    if (n0 >= a.no) return;

    device const MmvqIdsGroup* grp = static_cast<device const MmvqIdsGroup*>(a.p[1]);
    const int n_groups = grp->n_groups;
    const int grid_y = max(1, a.n_groups_cap);
    const int n_sb = a.ni >> 8;
    const int mid_sb = n_sb >> 1;
    const int sb0 = (sg == 0u) ? 0 : mid_sb;
    const int sb1 = (sg == 0u) ? mid_sb : n_sb;
    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device half* h_base = static_cast<device half*>(a.p[2]);
    device float* d_out = static_cast<device float*>(a.p[3]);
    const uint tid = uint(sg) * 32u + uint(lane);
    const uint side = uint(sg);

    alignas(16) threadgroup float red[2][256]; // Exact 2 KiB TGSM

    for (int g = int(tg.y); g < n_groups; g += grid_y) {
        if (g > int(tg.y)) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int s0 = grp->start[g];
        const int m = grp->start[g + 1] - s0;
        if (m <= 0) continue;
        const int eid = grp->expert_id[g];
        if (eid < 0) continue;

        device const uchar* w_base = table[eid] + a.w_off;
        device half* h_ptr = h_base + ulong(s0) * ulong(a.ni);

        if (m == 1) {
            float acc[1];
            a10_simt_half_dot_range<FMT, 1>(w_base, tile_g, n_sb, 0, n_sb, h_ptr, a.ni, lane, side, acc);
            if (lane < 8u) {
                const ulong col = ulong(n0) + ulong(side * 8u + uint(lane));
                if (col < ulong(a.no)) {
                    d_out[ulong(grp->member[s0]) * ulong(a.no) + col] = acc[0];
                }
            }
            continue;
        }
        if (m == 2) {
            float acc[2];
            a10_simt_half_dot_range<FMT, 2>(w_base, tile_g, n_sb, 0, n_sb, h_ptr, a.ni, lane, side, acc);
            if (lane < 8u) {
                const ulong col = ulong(n0) + ulong(side * 8u + uint(lane));
                if (col < ulong(a.no)) {
                    d_out[ulong(grp->member[s0 + 0]) * ulong(a.no) + col] = acc[0];
                    d_out[ulong(grp->member[s0 + 1]) * ulong(a.no) + col] = acc[1];
                }
            }
            continue;
        }
        if (m == 3) {
            float acc[3];
            a10_simt_half_dot_range<FMT, 3>(w_base, tile_g, n_sb, 0, n_sb, h_ptr, a.ni, lane, side, acc);
            if (lane < 8u) {
                const ulong col = ulong(n0) + ulong(side * 8u + uint(lane));
                if (col < ulong(a.no)) {
                    d_out[ulong(grp->member[s0 + 0]) * ulong(a.no) + col] = acc[0];
                    d_out[ulong(grp->member[s0 + 1]) * ulong(a.no) + col] = acc[1];
                    d_out[ulong(grp->member[s0 + 2]) * ulong(a.no) + col] = acc[2];
                }
            }
            continue;
        }
        if (m >= 9) {
            for (int r0 = 0; r0 < m; r0 += 16) {
                const int rm = min(16, m - r0);
                if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                if (rm <= 8) {
                    midbatch_icb_dn_nax_body<FMT, 8>(
                        w_base, tile_g, n_sb, sb0, sb1, a.ni, rm,
                        h_ptr + ulong(r0) * ulong(a.ni), red[sg]);
                } else {
                    midbatch_icb_dn_nax_body<FMT, 16>(
                        w_base, tile_g, n_sb, sb0, sb1, a.ni, rm,
                        h_ptr + ulong(r0) * ulong(a.ni), red[sg]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int tot_el = rm * 16;
                for (int it = int(tid); it < tot_el; it += 64) {
                    const int r = it >> 4;
                    const int f = it & 15;
                    if (n0 + f < a.no) {
                        d_out[ulong(grp->member[s0 + r0 + r]) * ulong(a.no) + ulong(n0 + f)] =
                            red[0][it] + red[1][it];
                    }
                }
            }
            continue;
        }
        midbatch_icb_dn_nax_body<FMT, 8>(w_base, tile_g, n_sb, sb0, sb1, a.ni, m, h_ptr, red[sg]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int tot_el = m * 16;
        for (int it = int(tid); it < tot_el; it += 64) {
            const int r = it >> 4;
            const int f = it & 15;
            if (n0 + f < a.no) {
                d_out[ulong(grp->member[s0 + r]) * ulong(a.no) + ulong(n0 + f)] =
                    red[0][it] + red[1][it];
            }
        }
    }
}

template [[host_name("poly_a10_moe_simt_gu_4sg_m1_q4_K")]]
kernel decltype(poly_a10_moe_simt_gu_4sg_m1_t<A10_FMT_Q4_K_N16>) poly_a10_moe_simt_gu_4sg_m1_t<A10_FMT_Q4_K_N16>;
template [[host_name("poly_a10_moe_simt_gu_4sg_m1_q5_K")]]
kernel decltype(poly_a10_moe_simt_gu_4sg_m1_t<A10_FMT_Q5_K_N16>) poly_a10_moe_simt_gu_4sg_m1_t<A10_FMT_Q5_K_N16>;

template [[host_name("poly_a10_moe_simt_dn_m1_q5_K")]]
kernel decltype(poly_a10_moe_simt_dn_m1_t<A10_FMT_Q5_K_N16>) poly_a10_moe_simt_dn_m1_t<A10_FMT_Q5_K_N16>;
template [[host_name("poly_a10_moe_simt_dn_m1_q6_K")]]
kernel decltype(poly_a10_moe_simt_dn_m1_t<A10_FMT_Q6_K_N16>) poly_a10_moe_simt_dn_m1_t<A10_FMT_Q6_K_N16>;

template [[host_name("poly_a10_moe_dn_n16_midbatch_tm16_q5_K")]]
kernel decltype(poly_a10_moe_dn_n16_midbatch_tm16_t<A10_FMT_Q5_K_N16>) poly_a10_moe_dn_n16_midbatch_tm16_t<A10_FMT_Q5_K_N16>;
template [[host_name("poly_a10_moe_dn_n16_midbatch_tm16_q6_K")]]
kernel decltype(poly_a10_moe_dn_n16_midbatch_tm16_t<A10_FMT_Q6_K_N16>) poly_a10_moe_dn_n16_midbatch_tm16_t<A10_FMT_Q6_K_N16>;
