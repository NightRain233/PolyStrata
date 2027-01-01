// metal/src/poly/moe_a10_n16_chained.metal - Apple10 Ultra Metal 4 Single-Dispatch Tile-Chained
// Planar N=16 Routed MoE GU -> Down (indirect grid {grp->n_groups, gu_tiles + dn_tiles, 1},
// 128 th/TG, coherent(device) mid_h with zero-extra-TGSM coh->sg_buf staging + device-scope
// seq_cst fences + bounded spin-poll + zero-clear packed self-resetting sync counters +
// conditional masked 0-TG indirect deadlock-fallback DN).
// Compiled lazily into its own library "poly_moe_a10_n16_chained" (r8: fast_math=false, mb: fast_math=true).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define A10_FMT_Q4_K_N16 212
#define A10_FMT_Q5_K_N16 213
#define A10_FMT_Q6_K_N16 214

struct MmvqIdsGroup {
    int n_groups;
    int expert_id[256];
    int start[257];
    int member[256];
};
static_assert(sizeof(MmvqIdsGroup) == 3080, "MmvqIdsGroup size mismatch");

struct MoeA10ChainedArgs {
    device void*                  table;        // [n_expert] expert base pointers (MSL 4.0 ABI: device void*)
    device const MmvqIdsGroup*    grp;          // MmvqIdsGroup
    device const half*            x_in;         // [n_tok, n_embd]
    coherent(device) device half* mid_h_coh;    // [count, n_ff] coherent view (sole mid_h pointer; staged to TGSM for NAX)
    device float*                 d_out;        // [count, n_embd]
    device atomic_uint*           sync;         // [256 * 32] packed (all_done<<16 | gu_done), 128B cache-line padded
    device uint*                  fb_mask;      // [256 * 128] timeout mask indexed by g * dn_tiles + dn_tile
    device atomic_uint*           fb_ind;       // [4] indirect dispatch args {gx, gy, gz, arrive_cnt}
    ulong                         gate_off;     // gate byte offset (0 in production)
    ulong                         up_off;       // up byte offset
    ulong                         down_off;     // down byte offset
    int                           n_embd;
    int                           n_ff;
    int                           n_used;
    uint                          gu_tiles;     // n_ff / 16
    uint                          dn_tiles;     // n_embd / 16
    uint                          max_poll;     // bounded spin-poll limit (default 50000)
};
static_assert(sizeof(MoeA10ChainedArgs) == 112, "MoeA10ChainedArgs size mismatch");

static inline half a10_hsat(float v) { return half(clamp(v, -65504.0f, 65504.0f)); }

static inline float a10_swiglu_solo(float g, float u) {
    const float gc = max(g, -80.0f);
    return ((g > -80.0f) ? (g / (1.0f + exp(-gc))) : 0.0f) * u;
}

static inline void a10_unpack_k45_scales_u4(uint4 h,
                                            thread half4& d_lo, thread half4& d_hi,
                                            thread half4& nm_lo, thread half4& nm_hi) {
    const half2 dd = as_type<half2>(h.x);
    const uint s0 = h.y, s1 = h.z, s2 = h.w;
    const uint sc_lo4 = s0 & 0x3F3F3F3Fu;
    const uint mn_lo4 = s1 & 0x3F3F3F3Fu;
    const uint sc_hi4 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2u) & 0x30303030u);
    const uint mn_hi4 = ((s2 >> 4u) & 0x0F0F0F0Fu) | ((s1 >> 2u) & 0x30303030u);
    d_lo  = half4(as_type<uchar4>(sc_lo4)) * dd.x;
    d_hi  = half4(as_type<uchar4>(sc_hi4)) * dd.x;
    nm_lo = -(half4(as_type<uchar4>(mn_lo4)) * dd.y);
    nm_hi = -(half4(as_type<uchar4>(mn_hi4)) * dd.y);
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

// ---- 1A. Verbatim moe_a10_n16.metal m==1 Half-Row Dot Product (plain or coherent HalfPtr) ----

#define SOLO_HALF_ACC(SB, C, WA, WB, WC, WD) \
    do { \
        const ulong _kb4 = ulong(((SB) * 256 + (C) * 64) >> 2) + ulong(_q); \
        const float4 _x0 = float4(_xr[_kb4 +  0ul]); \
        const float4 _x1 = float4(_xr[_kb4 +  4ul]); \
        const float4 _x2 = float4(_xr[_kb4 +  8ul]); \
        const float4 _x3 = float4(_xr[_kb4 + 12ul]); \
        acc += dot(float4(WA), _x0) + dot(float4(WB), _x1) + dot(float4(WC), _x2) + dot(float4(WD), _x3); \
    } while (0)

#define SOLO_HALF_Q4K(SB, C, QU2, DA, NMA, DB, NMB) \
    do { \
        const half4 _wa = fma(half4(as_type<uchar4>((QU2).x & 0x0F0F0F0Fu)),         (DA), (NMA)); \
        const half4 _wb = fma(half4(as_type<uchar4>((QU2).y & 0x0F0F0F0Fu)),         (DA), (NMA)); \
        const half4 _wc = fma(half4(as_type<uchar4>(((QU2).x >> 4u) & 0x0F0F0F0Fu)), (DB), (NMB)); \
        const half4 _wd = fma(half4(as_type<uchar4>(((QU2).y >> 4u) & 0x0F0F0F0Fu)), (DB), (NMB)); \
        SOLO_HALF_ACC(SB, C, _wa, _wb, _wc, _wd); \
    } while (0)

#define SOLO_HALF_Q5K(SB, C, QU2, QHU2, DA, NMA, DB, NMB) \
    do { \
        const uint _qa = ((QU2).x & 0x0F0F0F0Fu)         | a10_q5_hbit<2 * (C)    >((QHU2).x); \
        const uint _qb = ((QU2).y & 0x0F0F0F0Fu)         | a10_q5_hbit<2 * (C)    >((QHU2).y); \
        const uint _qc = (((QU2).x >> 4u) & 0x0F0F0F0Fu) | a10_q5_hbit<2 * (C) + 1>((QHU2).x); \
        const uint _qd = (((QU2).y >> 4u) & 0x0F0F0F0Fu) | a10_q5_hbit<2 * (C) + 1>((QHU2).y); \
        const half4 _wa = fma(half4(as_type<uchar4>(_qa)), (DA), (NMA)); \
        const half4 _wb = fma(half4(as_type<uchar4>(_qb)), (DA), (NMA)); \
        const half4 _wc = fma(half4(as_type<uchar4>(_qc)), (DB), (NMB)); \
        const half4 _wd = fma(half4(as_type<uchar4>(_qd)), (DB), (NMB)); \
        SOLO_HALF_ACC(SB, C, _wa, _wb, _wc, _wd); \
    } while (0)

#define SOLO_HALF_Q6K(SB, C, HI, QLU2, QHU2, SC_W, D_H) \
    do { \
        const half4 _ds = half4(as_type<char4>(SC_W)) * (D_H); \
        const half4 _b  = -32.0h * _ds; \
        uint _qa, _qb, _qc, _qd; \
        if constexpr ((HI) == 0) { \
            _qa = ((QLU2).x & 0x0F0F0F0Fu)         | (((QHU2).x << 4u) & 0x30303030u); \
            _qb = ((QLU2).y & 0x0F0F0F0Fu)         | (((QHU2).y << 4u) & 0x30303030u); \
            _qc = (((QLU2).x >> 4u) & 0x0F0F0F0Fu) | (((QHU2).x << 2u) & 0x30303030u); \
            _qd = (((QLU2).y >> 4u) & 0x0F0F0F0Fu) | (((QHU2).y << 2u) & 0x30303030u); \
        } else { \
            _qa = ((QLU2).x & 0x0F0F0F0Fu)         | ((QHU2).x         & 0x30303030u); \
            _qb = ((QLU2).y & 0x0F0F0F0Fu)         | ((QHU2).y         & 0x30303030u); \
            _qc = (((QLU2).x >> 4u) & 0x0F0F0F0Fu) | (((QHU2).x >> 2u) & 0x30303030u); \
            _qd = (((QLU2).y >> 4u) & 0x0F0F0F0Fu) | (((QHU2).y >> 2u) & 0x30303030u); \
        } \
        const half4 _wa = fma(half4(as_type<uchar4>(_qa)), _ds.x, _b.x); \
        const half4 _wb = fma(half4(as_type<uchar4>(_qb)), _ds.y, _b.y); \
        const half4 _wc = fma(half4(as_type<uchar4>(_qc)), _ds.z, _b.z); \
        const half4 _wd = fma(half4(as_type<uchar4>(_qd)), _ds.w, _b.w); \
        SOLO_HALF_ACC(SB, C, _wa, _wb, _wc, _wd); \
    } while (0)

template <int FMT, typename HalfPtr = device const half*, typename Half4Ptr = device const half4*>
static inline float moe_a10_n16_m1_half_dot(device const uchar* w_base, int tile_g,
                                            int n_sb, int sb0, int sb1,
                                            HalfPtr x_row, ushort lane, uint side) {
    constexpr ulong TILE_U4 = (FMT == A10_FMT_Q4_K_N16) ? 144ul
                            : ((FMT == A10_FMT_Q5_K_N16) ? 176ul : 210ul);
    device const uint4* tile = reinterpret_cast<device const uint4*>(w_base)
                             + (ulong(tile_g) * ulong(n_sb) + ulong(sb0)) * TILE_U4;
    const uint _slot = uint(lane);
    const uint _q    = _slot >> 3u;
    const uint _np   = _slot & 7u;
    const uint _hidx = side * 8u + _np;
    Half4Ptr _xr = reinterpret_cast<Half4Ptr>(x_row);
    float acc = 0.0f;

    if (sb0 < sb1) {
        if constexpr (FMT == A10_FMT_Q4_K_N16) {
            uint4 h = tile[_hidx];
            uint2 q_cur = a10_load_half_u4(tile, 16u + _slot, side);
            for (int sb = sb0; sb < sb1; ++sb) {
                half4 dl, dh, ml, mh;
                a10_unpack_k45_scales_u4(h, dl, dh, ml, mh);
                uint2 q_nxt = a10_load_half_u4(tile, 48u + _slot, side);
                SOLO_HALF_Q4K(sb, 0, q_cur, dl.x, ml.x, dl.y, ml.y);
                q_cur = a10_load_half_u4(tile, 80u + _slot, side);
                SOLO_HALF_Q4K(sb, 1, q_nxt, dl.z, ml.z, dl.w, ml.w);
                q_nxt = a10_load_half_u4(tile, 112u + _slot, side);
                SOLO_HALF_Q4K(sb, 2, q_cur, dh.x, mh.x, dh.y, mh.y);
                tile += 144ul;
                if (sb + 1 < sb1) { h = tile[_hidx]; q_cur = a10_load_half_u4(tile, 16u + _slot, side); }
                SOLO_HALF_Q4K(sb, 3, q_nxt, dh.z, mh.z, dh.w, mh.w);
            }
        } else if constexpr (FMT == A10_FMT_Q5_K_N16) {
            uint4 h = tile[_hidx];
            uint2 qh_cur = a10_load_half_u4(tile, 16u + _slot, side);
            uint2 q_cur  = a10_load_half_u4(tile, 48u + _slot, side);
            for (int sb = sb0; sb < sb1; ++sb) {
                half4 dl, dh, ml, mh;
                a10_unpack_k45_scales_u4(h, dl, dh, ml, mh);
                const uint2 qh = qh_cur;
                uint2 q_nxt = a10_load_half_u4(tile, 80u + _slot, side);
                SOLO_HALF_Q5K(sb, 0, q_cur, qh, dl.x, ml.x, dl.y, ml.y);
                q_cur = a10_load_half_u4(tile, 112u + _slot, side);
                SOLO_HALF_Q5K(sb, 1, q_nxt, qh, dl.z, ml.z, dl.w, ml.w);
                q_nxt = a10_load_half_u4(tile, 144u + _slot, side);
                SOLO_HALF_Q5K(sb, 2, q_cur, qh, dh.x, mh.x, dh.y, mh.y);
                tile += 176ul;
                if (sb + 1 < sb1) {
                    h = tile[_hidx];
                    qh_cur = a10_load_half_u4(tile, 16u + _slot, side);
                    q_cur  = a10_load_half_u4(tile, 48u + _slot, side);
                }
                SOLO_HALF_Q5K(sb, 3, q_nxt, qh, dh.z, mh.z, dh.w, mh.w);
            }
        } else {
            uint4 sc = tile[_hidx];
            half2 dp = reinterpret_cast<device const half2*>(tile + 16u)[_np];
            uint2 qh_cur = a10_load_half_u4(tile, 18u + _slot, side);
            uint2 ql_cur = a10_load_half_u4(tile, 82u + _slot, side);
            for (int sb = sb0; sb < sb1; ++sb) {
                const uint4 sc_c = sc;
                const half  d_c  = (side == 0u) ? dp.x : dp.y;
                const uint2 qh0  = qh_cur;
                uint2 ql_nxt = a10_load_half_u4(tile, 114u + _slot, side);
                uint2 qh1    = a10_load_half_u4(tile, 50u + _slot, side);
                SOLO_HALF_Q6K(sb, 0, 0, ql_cur, qh0, sc_c.x, d_c);
                ql_cur = a10_load_half_u4(tile, 146u + _slot, side);
                SOLO_HALF_Q6K(sb, 1, 1, ql_nxt, qh0, sc_c.y, d_c);
                ql_nxt = a10_load_half_u4(tile, 178u + _slot, side);
                SOLO_HALF_Q6K(sb, 2, 0, ql_cur, qh1, sc_c.z, d_c);
                tile += 210ul;
                if (sb + 1 < sb1) {
                    sc = tile[_hidx];
                    dp = reinterpret_cast<device const half2*>(tile + 16u)[_np];
                    qh_cur = a10_load_half_u4(tile, 18u + _slot, side);
                    ql_cur = a10_load_half_u4(tile, 82u + _slot, side);
                }
                SOLO_HALF_Q6K(sb, 3, 1, ql_nxt, qh1, sc_c.w, d_c);
            }
        }
    }

    acc += simd_shuffle_xor(acc, 8u);
    acc += simd_shuffle_xor(acc, 16u);
    return acc;
}

#undef SOLO_HALF_Q6K
#undef SOLO_HALF_Q5K
#undef SOLO_HALF_Q4K
#undef SOLO_HALF_ACC

// ---- 1B. Verbatim midbatch m in {1, 2, 3} Half-Row SIMT Dot Product (plain or coherent HalfPtr) ----

#define MB_SACC(M_ROWS, SB, C, WA, WB, WC, WD) do { \
    const ulong _kb = ulong(((SB) * 256 + (C) * 64) >> 2) + ulong(_q); \
    const float4 _va = float4(WA), _vb = float4(WB), _vc = float4(WC), _vd = float4(WD); \
    _Pragma("clang loop unroll(full)") \
    for (int _r = 0; _r < (M_ROWS); ++_r) { \
        acc[_r] += dot(_va, float4(_xr[_r][_kb]))       + dot(_vb, float4(_xr[_r][_kb + 4ul])) + \
                   dot(_vc, float4(_xr[_r][_kb + 8ul])) + dot(_vd, float4(_xr[_r][_kb + 12ul])); \
    } \
} while (0)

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

template <int FMT, int M_ROWS, typename HalfPtr = device const half*, typename Half4Ptr = device const half4*>
static inline void a10_simt_half_dot_range(device const uchar* w_base,
                                           int tile_g, int n_sb, int sb0, int sb1,
                                           HalfPtr x_ptr, int ni,
                                           ushort lane, uint side,
                                           thread float (&acc)[M_ROWS]) {
    constexpr ulong TU4 = (FMT == A10_FMT_Q5_K_N16) ? 176ul : 210ul;
    device const uint4* tile = reinterpret_cast<device const uint4*>(w_base)
                             + (ulong(tile_g) * ulong(n_sb) + ulong(sb0)) * TU4;
    const uint _slot = uint(lane);
    const uint _q    = _slot >> 3u;
    const uint _np   = _slot & 7u;
    const uint _hidx = side * 8u + _np;
    Half4Ptr _xr[M_ROWS];
#pragma clang loop unroll(full)
    for (int r = 0; r < M_ROWS; ++r) {
        _xr[r] = reinterpret_cast<Half4Ptr>(x_ptr + ulong(r) * ulong(ni));
        acc[r] = 0.0f;
    }

    if (sb0 < sb1) {
        if constexpr (FMT == A10_FMT_Q5_K_N16) {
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
                const half  dc  = (side == 0u) ? dp.x : dp.y;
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
#undef MB_SACC

// ---- 2. Verbatim Register-Direct rw NAX matmul2d<TM, 16, 64> Helpers ----

#define PLANAR_RW_STORE_M1(W0A, W0B, W0C, W0D, W1A, W1B, W1C, W1D) \
    rw[ 0] = (W0A).x; rw[ 1] = (W0A).y; rw[ 2] = (W0A).z; rw[ 3] = (W0A).w; \
    rw[ 4] = (W1A).x; rw[ 5] = (W1A).y; rw[ 6] = (W1A).z; rw[ 7] = (W1A).w; \
    rw[ 8] = (W0B).x; rw[ 9] = (W0B).y; rw[10] = (W0B).z; rw[11] = (W0B).w; \
    rw[12] = (W1B).x; rw[13] = (W1B).y; rw[14] = (W1B).z; rw[15] = (W1B).w; \
    rw[16] = (W0C).x; rw[17] = (W0C).y; rw[18] = (W0C).z; rw[19] = (W0C).w; \
    rw[20] = (W1C).x; rw[21] = (W1C).y; rw[22] = (W1C).z; rw[23] = (W1C).w; \
    rw[24] = (W0D).x; rw[25] = (W0D).y; rw[26] = (W0D).z; rw[27] = (W0D).w; \
    rw[28] = (W1D).x; rw[29] = (W1D).y; rw[30] = (W1D).z; rw[31] = (W1D).w;

#define PLANAR_DECODE_Q4K_STEP(QU4, D0A, NM0A, D0B, NM0B, D1A, NM1A, D1B, NM1B) \
    do { \
        const half4 _w0a = fma(half4(as_type<uchar4>((QU4).x & 0x0F0F0F0Fu)),         (D0A), (NM0A)); \
        const half4 _w0b = fma(half4(as_type<uchar4>((QU4).y & 0x0F0F0F0Fu)),         (D0A), (NM0A)); \
        const half4 _w0c = fma(half4(as_type<uchar4>(((QU4).x >> 4u) & 0x0F0F0F0Fu)), (D0B), (NM0B)); \
        const half4 _w0d = fma(half4(as_type<uchar4>(((QU4).y >> 4u) & 0x0F0F0F0Fu)), (D0B), (NM0B)); \
        const half4 _w1a = fma(half4(as_type<uchar4>((QU4).z & 0x0F0F0F0Fu)),         (D1A), (NM1A)); \
        const half4 _w1b = fma(half4(as_type<uchar4>((QU4).w & 0x0F0F0F0Fu)),         (D1A), (NM1A)); \
        const half4 _w1c = fma(half4(as_type<uchar4>(((QU4).z >> 4u) & 0x0F0F0F0Fu)), (D1B), (NM1B)); \
        const half4 _w1d = fma(half4(as_type<uchar4>(((QU4).w >> 4u) & 0x0F0F0F0Fu)), (D1B), (NM1B)); \
        PLANAR_RW_STORE_M1(_w0a, _w0b, _w0c, _w0d, _w1a, _w1b, _w1c, _w1d) \
    } while (0)

#define PLANAR_DECODE_Q5K_STEP(C, QU4, QHU4, D0A, NM0A, D0B, NM0B, D1A, NM1A, D1B, NM1B) \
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
        PLANAR_RW_STORE_M1(_w0a, _w0b, _w0c, _w0d, _w1a, _w1b, _w1c, _w1d) \
    } while (0)

#define PLANAR_DECODE_Q6K_STEP(HI, QLU4, QHU4, SC0_W, SC1_W, D0_H, D1_H) \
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
        PLANAR_RW_STORE_M1(_w0a, _w0b, _w0c, _w0d, _w1a, _w1b, _w1c, _w1d) \
    } while (0)

template <int FMT>
static inline half planar_n16_fallback_elem(device const uint4* tile, uint n, uint k_in_256) {
    const uint c    = k_in_256 >> 6u;
    const uint k64  = k_in_256 & 63u;
    const uint hi32 = k64 >> 5u;
    const uint l32  = k64 & 31u;
    const uint is16 = l32 >> 4u;
    const uint l16  = l32 & 15u;
    const uint q    = l16 >> 2u;
    const uint b    = l16 & 3u;
    const uint np   = n & 7u;
    const uint side = n >> 3u;
    const uint slot = q * 8u + np;
    if constexpr (FMT == A10_FMT_Q4_K_N16 || FMT == A10_FMT_Q5_K_N16) {
        half4 d_lo, d_hi, nm_lo, nm_hi;
        a10_unpack_k45_scales_u4(tile[n], d_lo, d_hi, nm_lo, nm_hi);
        const uint sub = 2u * c + hi32;
        const half dl  = (sub < 4u) ? d_lo[sub] : d_hi[sub - 4u];
        const half nm  = (sub < 4u) ? nm_lo[sub] : nm_hi[sub - 4u];
        constexpr uint QS_BASE = (FMT == A10_FMT_Q4_K_N16) ? 16u : 48u;
        const uint4 qu = tile[QS_BASE + 32u * c + slot];
        const uint  w  = (side == 0u) ? ((is16 == 0u) ? qu.x : qu.y) : ((is16 == 0u) ? qu.z : qu.w);
        uint nib = ((w >> (8u * b)) >> (hi32 ? 4u : 0u)) & 0xFu;
        if constexpr (FMT == A10_FMT_Q5_K_N16) {
            const uint4 qhu = tile[16u + slot];
            const uint  hw  = (side == 0u) ? ((is16 == 0u) ? qhu.x : qhu.y) : ((is16 == 0u) ? qhu.z : qhu.w);
            nib |= (((hw >> (8u * b)) >> sub) & 1u) << 4u;
        }
        return fma(half(nib), dl, nm);
    } else {
        const uint  h6   = c >> 1u, hi = c & 1u;
        const uint4 sc   = tile[n];
        const uint  sc_w = (c == 0u) ? sc.x : (c == 1u) ? sc.y : (c == 2u) ? sc.z : sc.w;
        const char4 sc4  = as_type<char4>(sc_w);
        const half2 dp   = reinterpret_cast<device const half2*>(tile + 16u)[np];
        const half  d_h  = (side == 0u) ? dp.x : dp.y;
        const half  ds   = half(sc4[hi32 * 2u + is16]) * d_h;
        const uint4 qlu  = tile[82u + 32u * c + slot];
        const uint4 qhu  = tile[18u + 32u * h6 + slot];
        const uint  lw   = (side == 0u) ? ((is16 == 0u) ? qlu.x : qlu.y) : ((is16 == 0u) ? qlu.z : qlu.w);
        const uint  hw   = (side == 0u) ? ((is16 == 0u) ? qhu.x : qhu.y) : ((is16 == 0u) ? qhu.z : qhu.w);
        const uint  l4   = ((lw >> (8u * b)) >> (hi32 ? 4u : 0u)) & 0xFu;
        const uint  hsh  = 2u * (hi * 2u + hi32);
        const uint  h2   = ((hw >> (8u * b)) >> hsh) & 3u;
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

#define PLANAR_N16_K64_PIPE_LOOP(FMT_T, W_BASE, TILE_G, N_SB, SB0, SB1, RUN_STEP) \
    do { \
        constexpr ulong _TILE_U4 = \
            ((FMT_T) == A10_FMT_Q4_K_N16) ? 144ul : \
            ((FMT_T) == A10_FMT_Q5_K_N16) ? 176ul : 210ul; \
        device const uint4* _tile = reinterpret_cast<device const uint4*>(W_BASE) \
                                  + (ulong(TILE_G) * ulong(N_SB) + ulong(SB0)) * _TILE_U4; \
        PLANAR_CHECK_LANE_PAIR_N8(_lane_ok) \
        if (simd_all(_lane_ok)) { \
            const auto _ix0 = rw.get_multidimensional_index(uint16_t(0)); \
            const uint _q = uint(_ix0[0]) >> 2u; \
            const uint _np = uint(_ix0[1]); \
            const uint _slot = _q * 8u + _np; \
            if ((SB0) < (SB1)) { \
                if constexpr ((FMT_T) == A10_FMT_Q4_K_N16) { \
                    uint4 _h0 = _tile[_np], _h1 = _tile[_np + 8u]; \
                    uint4 _q_cur = _tile[16u + _slot]; \
                    for (int _sb = (SB0); _sb < (SB1); ++_sb) { \
                        half4 _d0l, _d0h, _m0l, _m0h, _d1l, _d1h, _m1l, _m1h; \
                        a10_unpack_k45_scales_u4(_h0, _d0l, _d0h, _m0l, _m0h); \
                        a10_unpack_k45_scales_u4(_h1, _d1l, _d1h, _m1l, _m1h); \
                        uint4 _q_nxt = _tile[48u + _slot]; \
                        PLANAR_DECODE_Q4K_STEP(_q_cur, _d0l.x, _m0l.x, _d0l.y, _m0l.y, _d1l.x, _m1l.x, _d1l.y, _m1l.y); \
                        RUN_STEP(_sb, 0) \
                        _q_cur = _tile[80u + _slot]; \
                        PLANAR_DECODE_Q4K_STEP(_q_nxt, _d0l.z, _m0l.z, _d0l.w, _m0l.w, _d1l.z, _m1l.z, _d1l.w, _m1l.w); \
                        RUN_STEP(_sb, 1) \
                        _q_nxt = _tile[112u + _slot]; \
                        PLANAR_DECODE_Q4K_STEP(_q_cur, _d0h.x, _m0h.x, _d0h.y, _m0h.y, _d1h.x, _m1h.x, _d1h.y, _m1h.y); \
                        RUN_STEP(_sb, 2) \
                        _tile += 144ul; \
                        if (_sb + 1 < (SB1)) { _h0 = _tile[_np]; _h1 = _tile[_np + 8u]; _q_cur = _tile[16u + _slot]; } \
                        PLANAR_DECODE_Q4K_STEP(_q_nxt, _d0h.z, _m0h.z, _d0h.w, _m0h.w, _d1h.z, _m1h.z, _d1h.w, _m1h.w); \
                        RUN_STEP(_sb, 3) \
                    } \
                } else if constexpr ((FMT_T) == A10_FMT_Q5_K_N16) { \
                    uint4 _h0 = _tile[_np], _h1 = _tile[_np + 8u]; \
                    uint4 _qh_cur = _tile[16u + _slot]; \
                    uint4 _q_cur  = _tile[48u + _slot]; \
                    for (int _sb = (SB0); _sb < (SB1); ++_sb) { \
                        half4 _d0l, _d0h, _m0l, _m0h, _d1l, _d1h, _m1l, _m1h; \
                        a10_unpack_k45_scales_u4(_h0, _d0l, _d0h, _m0l, _m0h); \
                        a10_unpack_k45_scales_u4(_h1, _d1l, _d1h, _m1l, _m1h); \
                        const uint4 _qh = _qh_cur; \
                        uint4 _q_nxt = _tile[80u + _slot]; \
                        PLANAR_DECODE_Q5K_STEP(0, _q_cur, _qh, _d0l.x, _m0l.x, _d0l.y, _m0l.y, _d1l.x, _m1l.x, _d1l.y, _m1l.y); \
                        RUN_STEP(_sb, 0) \
                        _q_cur = _tile[112u + _slot]; \
                        PLANAR_DECODE_Q5K_STEP(1, _q_nxt, _qh, _d0l.z, _m0l.z, _d0l.w, _m0l.w, _d1l.z, _m1l.z, _d1l.w, _m1l.w); \
                        RUN_STEP(_sb, 1) \
                        _q_nxt = _tile[144u + _slot]; \
                        PLANAR_DECODE_Q5K_STEP(2, _q_cur, _qh, _d0h.x, _m0h.x, _d0h.y, _m0h.y, _d1h.x, _m1h.x, _d1h.y, _m1h.y); \
                        RUN_STEP(_sb, 2) \
                        _tile += 176ul; \
                        if (_sb + 1 < (SB1)) { \
                            _h0 = _tile[_np]; _h1 = _tile[_np + 8u]; \
                            _qh_cur = _tile[16u + _slot]; _q_cur = _tile[48u + _slot]; \
                        } \
                        PLANAR_DECODE_Q5K_STEP(3, _q_nxt, _qh, _d0h.z, _m0h.z, _d0h.w, _m0h.w, _d1h.z, _m1h.z, _d1h.w, _m1h.w); \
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
                        PLANAR_DECODE_Q6K_STEP(0, _ql_cur, _qh0, _sc0_c.x, _sc1_c.x, _dp_c.x, _dp_c.y); \
                        RUN_STEP(_sb, 0) \
                        _ql_cur = _tile[146u + _slot]; \
                        PLANAR_DECODE_Q6K_STEP(1, _ql_nxt, _qh0, _sc0_c.y, _sc1_c.y, _dp_c.x, _dp_c.y); \
                        RUN_STEP(_sb, 1) \
                        _ql_nxt = _tile[178u + _slot]; \
                        PLANAR_DECODE_Q6K_STEP(0, _ql_cur, _qh1, _sc0_c.z, _sc1_c.z, _dp_c.x, _dp_c.y); \
                        RUN_STEP(_sb, 2) \
                        _tile += 210ul; \
                        if (_sb + 1 < (SB1)) { \
                            _sc0 = _tile[_np]; _sc1 = _tile[_np + 8u]; \
                            _dp  = reinterpret_cast<device const half2*>(_tile + 16u)[_np]; \
                            _qh_cur = _tile[18u + _slot]; _ql_cur = _tile[82u + _slot]; \
                        } \
                        PLANAR_DECODE_Q6K_STEP(1, _ql_nxt, _qh1, _sc0_c.w, _sc1_c.w, _dp_c.x, _dp_c.y); \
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
                            rw[_i] = planar_n16_fallback_elem<FMT_T>(_tile, uint(_ix[1]), uint(_c * 64 + int(_ix[0]))); \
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

template <int FMT>
static __attribute__((noinline)) void moe_a10_gu_n16_m2_body(device const uchar* w_src, int tile_g,
                                                             int n_sb, int sb0, int sb1, int ni,
                                                             int rm, device const half* x_base,
                                                             threadgroup const int* s_tok,
                                                             threadgroup uint4* sg_buf,
                                                             ushort lane) {
    threadgroup half*  sX_sg = reinterpret_cast<threadgroup half*>(sg_buf);
    threadgroup half4* sX_h4 = reinterpret_cast<threadgroup half4*>(sg_buf);
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tX_tg(sX_sg, dextents<int32_t, 2>(64, 16));
    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto rw  = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX_tg.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint r_in    = uint(lane) >> 3u;
    const uint k8      = uint(lane) & 7u;
    const ulong k4_off = ulong(k8 * 2u);
    device const half4* xp[4];
    bool rvalid[4];
#pragma clang loop unroll(full)
    for (int ri = 0; ri < 4; ++ri) {
        const int r = ri * 4 + int(r_in);
        rvalid[ri] = (r < rm);
        xp[ri] = rvalid[ri]
            ? (reinterpret_cast<device const half4*>(x_base + ulong(s_tok[r]) * ulong(ni)) + k4_off)
            : reinterpret_cast<device const half4*>(x_base);
    }

#define RUN_SX_SG(SB, C) { \
        const ulong _kb4 = ulong(((SB) * 256 + (C) * 64) >> 2); \
        _Pragma("clang loop unroll(full)") \
        for (int _ri = 0; _ri < 4; ++_ri) { \
            const uint _dst_i = uint(_ri * 4 + int(r_in)) * 16u + k8 * 2u; \
            if (rvalid[_ri]) { \
                sX_h4[_dst_i + 0u] = xp[_ri][_kb4 + 0ul]; \
                sX_h4[_dst_i + 1u] = xp[_ri][_kb4 + 1ul]; \
            } else { \
                sX_h4[_dst_i + 0u] = half4(0.0h); \
                sX_h4[_dst_i + 1u] = half4(0.0h); \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        auto _mA = tX_tg.slice(0, 0); \
        op.run(_mA, rw, acc); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    }
    PLANAR_N16_K64_PIPE_LOOP(FMT, w_src, tile_g, n_sb, sb0, sb1, RUN_SX_SG);
#undef RUN_SX_SG

    threadgroup float* red_sg = reinterpret_cast<threadgroup float*>(sg_buf);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(red_sg, dextents<int32_t, 2>(16, 16));
    acc.store(tRed);
}

template <int FMT, int TM>
static __attribute__((noinline)) void moe_a10_dn_n16_nax_coh_body(device const uchar* w_base, int tile_g,
                                                                  int n_sb, int sb0, int sb1, int ni,
                                                                  int rm, coherent(device) device const half* h_tile_coh,
                                                                  threadgroup uint4* sg_buf, ushort lane) {
    constexpr int N_RPASS = (TM == 8) ? 2 : 4;
    threadgroup half*  sH_sg = reinterpret_cast<threadgroup half*>(sg_buf);
    threadgroup half4* sH_h4 = reinterpret_cast<threadgroup half4*>(sg_buf);
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tH_tg(
        sH_sg, dextents<int32_t, 2>(64, TM));
    constexpr auto desc = matmul2d_descriptor(TM, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto rw  = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tH_tg.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint  r_in   = uint(lane) >> 3u;
    const uint  k8     = uint(lane) & 7u;
    const ulong k4_off = ulong(k8 * 2u);
    coherent(device) device const half4* hp[N_RPASS];
    bool rvalid[N_RPASS];
#pragma clang loop unroll(full)
    for (int ri = 0; ri < N_RPASS; ++ri) {
        const int r = ri * 4 + int(r_in);
        rvalid[ri] = (r < rm);
        hp[ri] = rvalid[ri]
            ? (reinterpret_cast<coherent(device) device const half4*>(h_tile_coh + ulong(r) * ulong(ni)) + k4_off)
            : reinterpret_cast<coherent(device) device const half4*>(h_tile_coh);
    }

#define RUN_SH_SG(SB, C) { \
        const ulong _kb4 = ulong(((SB) * 256 + (C) * 64) >> 2); \
        _Pragma("clang loop unroll(full)") \
        for (int _ri = 0; _ri < N_RPASS; ++_ri) { \
            const uint _dst_i = uint(_ri * 4 + int(r_in)) * 16u + k8 * 2u; \
            if (rvalid[_ri]) { \
                sH_h4[_dst_i + 0u] = hp[_ri][_kb4 + 0ul]; \
                sH_h4[_dst_i + 1u] = hp[_ri][_kb4 + 1ul]; \
            } else { \
                sH_h4[_dst_i + 0u] = half4(0.0h); \
                sH_h4[_dst_i + 1u] = half4(0.0h); \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        auto _mA = tH_tg.slice(0, 0); \
        op.run(_mA, rw, acc); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    }
    PLANAR_N16_K64_PIPE_LOOP(FMT, w_base, tile_g, n_sb, sb0, sb1, RUN_SH_SG);
#undef RUN_SH_SG

    threadgroup float* red_sg = reinterpret_cast<threadgroup float*>(sg_buf);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(red_sg, dextents<int32_t, 2>(16, TM));
    acc.store(tRed);
}

#undef PLANAR_N16_K64_PIPE_LOOP
#undef PLANAR_CHECK_LANE_PAIR_N8
#undef PLANAR_DECODE_Q6K_STEP
#undef PLANAR_DECODE_Q5K_STEP
#undef PLANAR_DECODE_Q4K_STEP
#undef PLANAR_RW_STORE_M1

// ---- 3. Single-Dispatch Tile-Chained MoE GU -> Down (Static GU-First + Bounded Poll) ----
// Grid: {grp->n_groups, gu_tiles + dn_tiles, 1}, Threads: 128 (4 SGs), Static TGSM: ~8.1 KiB.
// Single-word self-resetting atomic sync[g * 32]: [0..15] gu_done, [16..31] all_done.
// All mid_h producer stores and consumer loads (both SIMT and NAX coh->sg_buf staging) strictly use
// coherent(device) device half*, eliminating cross-TG plain-view MSL memory-model UB.

template <int GU_FMT, int DN_FMT, bool MIDBATCH>
kernel void poly_a10_moe_chained_n16_t(constant MoeA10ChainedArgs& a [[buffer(0)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       uint2 n_tgs [[threadgroups_per_grid]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup uint4 sg_buf[4][128];  // 8 KiB (GU staging/red OR DN coh->TGSM staging/red[0..1])
    threadgroup int  s_tok[16];
    threadgroup uint s_ready;

    const uint total_tgs = a.gu_tiles + a.dn_tiles;
    if (n_tgs.y != total_tgs) return;

    device const MmvqIdsGroup* grp = a.grp;
    const int g = int(tg.x);
    if (g >= grp->n_groups) return;
    const int s0 = grp->start[g];
    const int m  = grp->start[g + 1] - s0;
    if (m <= 0) return;
    const int eid = grp->expert_id[g];
    if (eid < 0) return;

    device const uchar* slot_base = static_cast<device const uchar* device const*>(a.table)[eid];
    const uint tid       = uint(sg) * 32u + uint(lane);
    const uint sync_slot = uint(g) * 32u;

    if (tg.y < a.gu_tiles) {
        // ---- Producer: Verbatim GU writing coherent(device) mid_h ----
        const int tile_g = int(tg.y);
        const int n0     = tile_g * 16;
        if (n0 < a.n_ff) {
            const bool is_up  = (sg >= 2u);
            const int  k_sg   = int(sg & 1u);
            const int  n_sb   = a.n_embd >> 8;
            const int  mid_sb = n_sb >> 1;
            const int  sb0    = (k_sg == 0) ? 0 : mid_sb;
            const int  sb1    = (k_sg == 0) ? mid_sb : n_sb;
            device const uchar* w_src  = slot_base + (is_up ? a.up_off : a.gate_off);
            device const half*  x_base = a.x_in;
            coherent(device) device half* h_ptr_coh = a.mid_h_coh + ulong(s0) * ulong(a.n_ff);

            if (m == 1) {
                device const half* x_row = x_base + ulong(grp->member[s0] / a.n_used) * ulong(a.n_embd);
                const uint  side  = uint(sg >> 1u);
                const bool  m1_up = ((sg & 1u) != 0u);
                device const uchar* m1_w = slot_base + (m1_up ? a.up_off : a.gate_off);
                const float val = moe_a10_n16_m1_half_dot<GU_FMT>(m1_w, tile_g, n_sb, 0, n_sb, x_row, lane, side);
                threadgroup float* s_m1 = reinterpret_cast<threadgroup float*>(sg_buf[0]);
                if (lane < 8u) {
                    s_m1[uint(sg) * 8u + uint(lane)] = val;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 16u) {
                    const uint  sd  = tid >> 3u;
                    const uint  ln  = tid & 7u;
                    const float g_v = s_m1[(sd * 2u) * 8u + ln];
                    const float u_v = s_m1[(sd * 2u + 1u) * 8u + ln];
                    h_ptr_coh[ulong(n0) + ulong(tid)] = a10_hsat(a10_swiglu_solo(g_v, u_v));
                }
            } else {
                for (int r0 = 0; r0 < m; r0 += 16) {
                    const int rm = min(16, m - r0);
                    if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (int(tid) < rm) {
                        s_tok[tid] = grp->member[s0 + r0 + int(tid)] / a.n_used;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    moe_a10_gu_n16_m2_body<GU_FMT>(w_src, tile_g, n_sb, sb0, sb1, a.n_embd, rm,
                                                   x_base, s_tok, sg_buf[sg], lane);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const int tot_el = rm * 16;
                    threadgroup const float* fG0 = reinterpret_cast<threadgroup const float*>(sg_buf[0]);
                    threadgroup const float* fG1 = reinterpret_cast<threadgroup const float*>(sg_buf[1]);
                    threadgroup const float* fU0 = reinterpret_cast<threadgroup const float*>(sg_buf[2]);
                    threadgroup const float* fU1 = reinterpret_cast<threadgroup const float*>(sg_buf[3]);
                    for (int it = int(tid); it < tot_el; it += 128) {
                        const float g_v = fG0[it] + fG1[it];
                        const float u_v = fU0[it] + fU1[it];
                        const int   r   = it >> 4;
                        const int   f   = it & 15;
                        h_ptr_coh[ulong(r0 + r) * ulong(a.n_ff) + ulong(n0 + f)] =
                            a10_hsat(a10_swiglu_solo(g_v, u_v));
                    }
                }
            }
        }

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0u) {
            const uint prev = atomic_fetch_add_explicit(&a.sync[sync_slot], 0x00010001u, memory_order_relaxed);
            if (((prev >> 16u) + 1u) == total_tgs) {
                atomic_store_explicit(&a.sync[sync_slot], 0u, memory_order_relaxed);
            }
        }
        return;
    }

    // ---- Consumer: Bounded Poll + Coherent DN (sg < 2 active, barriers uniform across all 128t) ----
    const uint dn_tile = tg.y - a.gu_tiles;
    const int  tile_g  = int(dn_tile);
    const int  n0      = tile_g * 16;

    if (tid == 0u) {
        uint it = 0u;
        uint ok = 0u;
        const uint lim = a.max_poll;
        while (it < lim) {
            if ((atomic_load_explicit(&a.sync[sync_slot], memory_order_relaxed) & 0xFFFFu) >= a.gu_tiles) {
                ok = 1u;
                break;
            }
            ++it;
        }
        s_ready = ok;
        if (ok == 0u) {
            a.fb_mask[uint(g) * a.dn_tiles + dn_tile] = 1u;
            atomic_store_explicit(&a.fb_ind[0], a.dn_tiles, memory_order_relaxed);
            atomic_store_explicit(&a.fb_ind[1], uint(grp->n_groups), memory_order_relaxed);
            atomic_store_explicit(&a.fb_ind[2], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_ready != 0u && dn_tile < a.dn_tiles && n0 < a.n_embd) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device);

        device const uchar* w_base = slot_base + a.down_off;
        coherent(device) device const half* h_ptr_coh = a.mid_h_coh + ulong(s0) * ulong(a.n_ff);
        device float* d_out = a.d_out;
        const int n_sb   = a.n_ff >> 8;
        const int mid_sb = n_sb >> 1;
        const int sb0    = (sg == 0u) ? 0 : mid_sb;
        const int sb1    = (sg == 0u) ? mid_sb : n_sb;

        if constexpr (!MIDBATCH) {
            if (m == 1) {
                if (sg < 2u) {
                    const uint side = uint(sg);
                    const float val = moe_a10_n16_m1_half_dot<
                        DN_FMT, coherent(device) device const half*, coherent(device) device const half4*>(
                        w_base, tile_g, n_sb, 0, n_sb, h_ptr_coh, lane, side);
                    if (lane < 8u) {
                        const int slot_out = grp->member[s0];
                        d_out[ulong(slot_out) * ulong(a.n_embd) + ulong(n0) + ulong(side * 8u + uint(lane))] = val;
                    }
                }
            } else {
                for (int r0 = 0; r0 < m; r0 += 16) {
                    const int rm = min(16, m - r0);
                    if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg < 2u) {
                        if (rm <= 8) {
                            moe_a10_dn_n16_nax_coh_body<DN_FMT, 8>(
                                w_base, tile_g, n_sb, sb0, sb1, a.n_ff, rm,
                                h_ptr_coh + ulong(r0) * ulong(a.n_ff), sg_buf[sg], lane);
                        } else {
                            moe_a10_dn_n16_nax_coh_body<DN_FMT, 16>(
                                w_base, tile_g, n_sb, sb0, sb1, a.n_ff, rm,
                                h_ptr_coh + ulong(r0) * ulong(a.n_ff), sg_buf[sg], lane);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg < 2u) {
                        const int tot_el = rm * 16;
                        threadgroup const float* r0p = reinterpret_cast<threadgroup const float*>(sg_buf[0]);
                        threadgroup const float* r1p = reinterpret_cast<threadgroup const float*>(sg_buf[1]);
                        for (int it = int(tid); it < tot_el; it += 64) {
                            const int r        = it >> 4;
                            const int f        = it & 15;
                            const int slot_out = grp->member[s0 + r0 + r];
                            d_out[ulong(slot_out) * ulong(a.n_embd) + ulong(n0 + f)] = r0p[it] + r1p[it];
                        }
                    }
                }
            }
        } else {
            if (m == 1) {
                if (sg < 2u) {
                    float acc[1];
                    const uint side = uint(sg);
                    a10_simt_half_dot_range<
                        DN_FMT, 1, coherent(device) device const half*, coherent(device) device const half4*>(
                        w_base, tile_g, n_sb, 0, n_sb, h_ptr_coh, a.n_ff, lane, side, acc);
                    if (lane < 8u) {
                        const ulong col = ulong(n0) + ulong(side * 8u + uint(lane));
                        if (col < ulong(a.n_embd)) {
                            d_out[ulong(grp->member[s0]) * ulong(a.n_embd) + col] = acc[0];
                        }
                    }
                }
            } else if (m == 2) {
                if (sg < 2u) {
                    float acc[2];
                    const uint side = uint(sg);
                    a10_simt_half_dot_range<
                        DN_FMT, 2, coherent(device) device const half*, coherent(device) device const half4*>(
                        w_base, tile_g, n_sb, 0, n_sb, h_ptr_coh, a.n_ff, lane, side, acc);
                    if (lane < 8u) {
                        const ulong col = ulong(n0) + ulong(side * 8u + uint(lane));
                        if (col < ulong(a.n_embd)) {
                            d_out[ulong(grp->member[s0 + 0]) * ulong(a.n_embd) + col] = acc[0];
                            d_out[ulong(grp->member[s0 + 1]) * ulong(a.n_embd) + col] = acc[1];
                        }
                    }
                }
            } else if (m == 3) {
                if (sg < 2u) {
                    float acc[3];
                    const uint side = uint(sg);
                    a10_simt_half_dot_range<
                        DN_FMT, 3, coherent(device) device const half*, coherent(device) device const half4*>(
                        w_base, tile_g, n_sb, 0, n_sb, h_ptr_coh, a.n_ff, lane, side, acc);
                    if (lane < 8u) {
                        const ulong col = ulong(n0) + ulong(side * 8u + uint(lane));
                        if (col < ulong(a.n_embd)) {
                            d_out[ulong(grp->member[s0 + 0]) * ulong(a.n_embd) + col] = acc[0];
                            d_out[ulong(grp->member[s0 + 1]) * ulong(a.n_embd) + col] = acc[1];
                            d_out[ulong(grp->member[s0 + 2]) * ulong(a.n_embd) + col] = acc[2];
                        }
                    }
                }
            } else {
                for (int r0 = 0; r0 < m; r0 += 16) {
                    const int rm = min(16, m - r0);
                    if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg < 2u) {
                        if (rm <= 8) {
                            moe_a10_dn_n16_nax_coh_body<DN_FMT, 8>(
                                w_base, tile_g, n_sb, sb0, sb1, a.n_ff, rm,
                                h_ptr_coh + ulong(r0) * ulong(a.n_ff), sg_buf[sg], lane);
                        } else {
                            moe_a10_dn_n16_nax_coh_body<DN_FMT, 16>(
                                w_base, tile_g, n_sb, sb0, sb1, a.n_ff, rm,
                                h_ptr_coh + ulong(r0) * ulong(a.n_ff), sg_buf[sg], lane);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg < 2u) {
                        const int tot_el = rm * 16;
                        threadgroup const float* r0p = reinterpret_cast<threadgroup const float*>(sg_buf[0]);
                        threadgroup const float* r1p = reinterpret_cast<threadgroup const float*>(sg_buf[1]);
                        for (int it = int(tid); it < tot_el; it += 64) {
                            const int r = it >> 4;
                            const int f = it & 15;
                            if (n0 + f < a.n_embd) {
                                d_out[ulong(grp->member[s0 + r0 + r]) * ulong(a.n_embd) + ulong(n0 + f)] =
                                    r0p[it] + r1p[it];
                            }
                        }
                    }
                }
            }
        }
    }

    if (tid == 0u) {
        const uint prev = atomic_fetch_add_explicit(&a.sync[sync_slot], 0x00010000u, memory_order_relaxed);
        if (((prev >> 16u) + 1u) == total_tgs) {
            atomic_store_explicit(&a.sync[sync_slot], 0u, memory_order_relaxed);
        }
    }
}

// ---- 4. Conditional Masked Indirect Deadlock-Fallback DN Kernel (64 th/TG) ----
// Dispatched indirectly via fb_ind = {0, 0, 0} on normal runs (0 TGs launched),
// or {dn_tiles, n_groups, 1} if any DN TG timed out. Clears fb_mask for executed
// tiles and resets fb_ind[0..3] = 0 on the last TG of the grid.

template <int DN_FMT, bool MIDBATCH>
kernel void poly_a10_moe_dn_fallback_n16_t(constant MoeA10ChainedArgs& a [[buffer(0)]],
                                           uint2 tg [[threadgroup_position_in_grid]],
                                           uint2 n_tgs [[threadgroups_per_grid]],
                                           ushort sg [[simdgroup_index_in_threadgroup]],
                                           ushort lane [[thread_index_in_simdgroup]]) {
    const uint tid    = uint(sg) * 32u + uint(lane);
    const int  g      = int(tg.y);
    const int  tile_g = int(tg.x);
    device const MmvqIdsGroup* grp = a.grp;

    alignas(16) threadgroup uint4 sg_buf[2][128];  // 4 KiB (shared coh->TGSM staging & reduction)
    threadgroup uint s_do_fb;

    if (tid == 0u) {
        uint do_fb = 0u;
        if (g < grp->n_groups && tile_g < int(a.dn_tiles)) {
            const uint mask_idx = uint(g) * a.dn_tiles + uint(tile_g);
            do_fb = a.fb_mask[mask_idx];
            if (do_fb != 0u) {
                a.fb_mask[mask_idx] = 0u;
            }
        }
        s_do_fb = do_fb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_do_fb != 0u) {
        const int s0  = grp->start[g];
        const int m   = grp->start[g + 1] - s0;
        const int eid = grp->expert_id[g];
        const int n0  = tile_g * 16;
        if (m > 0 && eid >= 0 && n0 < a.n_embd) {
            device const uchar* w_base = static_cast<device const uchar* device const*>(a.table)[eid] + a.down_off;
            coherent(device) device const half* h_ptr_coh = a.mid_h_coh + ulong(s0) * ulong(a.n_ff);
            device float* d_out = a.d_out;
            const int  n_sb   = a.n_ff >> 8;
            const int  mid_sb = n_sb >> 1;
            const int  sb0    = (sg == 0u) ? 0 : mid_sb;
            const int  sb1    = (sg == 0u) ? mid_sb : n_sb;
            const uint side   = uint(sg);

            if constexpr (!MIDBATCH) {
                if (m == 1) {
                    const float val = moe_a10_n16_m1_half_dot<
                        DN_FMT, coherent(device) device const half*, coherent(device) device const half4*>(
                        w_base, tile_g, n_sb, 0, n_sb, h_ptr_coh, lane, side);
                    if (lane < 8u) {
                        d_out[ulong(grp->member[s0]) * ulong(a.n_embd) + ulong(n0) + ulong(side * 8u + uint(lane))] = val;
                    }
                } else {
                    for (int r0 = 0; r0 < m; r0 += 16) {
                        const int rm = min(16, m - r0);
                        if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (rm <= 8) {
                            moe_a10_dn_n16_nax_coh_body<DN_FMT, 8>(
                                w_base, tile_g, n_sb, sb0, sb1, a.n_ff, rm,
                                h_ptr_coh + ulong(r0) * ulong(a.n_ff), sg_buf[sg], lane);
                        } else {
                            moe_a10_dn_n16_nax_coh_body<DN_FMT, 16>(
                                w_base, tile_g, n_sb, sb0, sb1, a.n_ff, rm,
                                h_ptr_coh + ulong(r0) * ulong(a.n_ff), sg_buf[sg], lane);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const int tot_el = rm * 16;
                        threadgroup const float* r0p = reinterpret_cast<threadgroup const float*>(sg_buf[0]);
                        threadgroup const float* r1p = reinterpret_cast<threadgroup const float*>(sg_buf[1]);
                        for (int it = int(tid); it < tot_el; it += 64) {
                            const int r = it >> 4;
                            const int f = it & 15;
                            d_out[ulong(grp->member[s0 + r0 + r]) * ulong(a.n_embd) + ulong(n0 + f)] =
                                r0p[it] + r1p[it];
                        }
                    }
                }
            } else {
                if (m == 1) {
                    float acc[1];
                    a10_simt_half_dot_range<
                        DN_FMT, 1, coherent(device) device const half*, coherent(device) device const half4*>(
                        w_base, tile_g, n_sb, 0, n_sb, h_ptr_coh, a.n_ff, lane, side, acc);
                    if (lane < 8u) {
                        const ulong col = ulong(n0) + ulong(side * 8u + uint(lane));
                        if (col < ulong(a.n_embd)) {
                            d_out[ulong(grp->member[s0]) * ulong(a.n_embd) + col] = acc[0];
                        }
                    }
                } else if (m == 2) {
                    float acc[2];
                    a10_simt_half_dot_range<
                        DN_FMT, 2, coherent(device) device const half*, coherent(device) device const half4*>(
                        w_base, tile_g, n_sb, 0, n_sb, h_ptr_coh, a.n_ff, lane, side, acc);
                    if (lane < 8u) {
                        const ulong col = ulong(n0) + ulong(side * 8u + uint(lane));
                        if (col < ulong(a.n_embd)) {
                            d_out[ulong(grp->member[s0 + 0]) * ulong(a.n_embd) + col] = acc[0];
                            d_out[ulong(grp->member[s0 + 1]) * ulong(a.n_embd) + col] = acc[1];
                        }
                    }
                } else if (m == 3) {
                    float acc[3];
                    a10_simt_half_dot_range<
                        DN_FMT, 3, coherent(device) device const half*, coherent(device) device const half4*>(
                        w_base, tile_g, n_sb, 0, n_sb, h_ptr_coh, a.n_ff, lane, side, acc);
                    if (lane < 8u) {
                        const ulong col = ulong(n0) + ulong(side * 8u + uint(lane));
                        if (col < ulong(a.n_embd)) {
                            d_out[ulong(grp->member[s0 + 0]) * ulong(a.n_embd) + col] = acc[0];
                            d_out[ulong(grp->member[s0 + 1]) * ulong(a.n_embd) + col] = acc[1];
                            d_out[ulong(grp->member[s0 + 2]) * ulong(a.n_embd) + col] = acc[2];
                        }
                    }
                } else {
                    for (int r0 = 0; r0 < m; r0 += 16) {
                        const int rm = min(16, m - r0);
                        if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (rm <= 8) {
                            moe_a10_dn_n16_nax_coh_body<DN_FMT, 8>(
                                w_base, tile_g, n_sb, sb0, sb1, a.n_ff, rm,
                                h_ptr_coh + ulong(r0) * ulong(a.n_ff), sg_buf[sg], lane);
                        } else {
                            moe_a10_dn_n16_nax_coh_body<DN_FMT, 16>(
                                w_base, tile_g, n_sb, sb0, sb1, a.n_ff, rm,
                                h_ptr_coh + ulong(r0) * ulong(a.n_ff), sg_buf[sg], lane);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const int tot_el = rm * 16;
                        threadgroup const float* r0p = reinterpret_cast<threadgroup const float*>(sg_buf[0]);
                        threadgroup const float* r1p = reinterpret_cast<threadgroup const float*>(sg_buf[1]);
                        for (int it = int(tid); it < tot_el; it += 64) {
                            const int r = it >> 4;
                            const int f = it & 15;
                            if (n0 + f < a.n_embd) {
                                d_out[ulong(grp->member[s0 + r0 + r]) * ulong(a.n_embd) + ulong(n0 + f)] =
                                    r0p[it] + r1p[it];
                            }
                        }
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const uint fb_total = n_tgs.x * n_tgs.y;
        if (fb_total > 0u &&
            atomic_fetch_add_explicit(&a.fb_ind[3], 1u, memory_order_relaxed) == fb_total - 1u) {
            atomic_store_explicit(&a.fb_ind[0], 0u, memory_order_relaxed);
            atomic_store_explicit(&a.fb_ind[1], 0u, memory_order_relaxed);
            atomic_store_explicit(&a.fb_ind[2], 0u, memory_order_relaxed);
            atomic_store_explicit(&a.fb_ind[3], 0u, memory_order_relaxed);
        }
    }
}

// ---- Explicit Kernel Instantiations (All 4 Qwen4/Planar N=16 Quant Pairs x {r8, mb} + 4 Fallbacks = 12 PSOs) ----

template [[host_name("poly_a10_moe_chained_n16_q4_K_q5_K_r8")]]
kernel decltype(poly_a10_moe_chained_n16_t<A10_FMT_Q4_K_N16, A10_FMT_Q5_K_N16, false>)
    poly_a10_moe_chained_n16_t<A10_FMT_Q4_K_N16, A10_FMT_Q5_K_N16, false>;
template [[host_name("poly_a10_moe_chained_n16_q4_K_q6_K_r8")]]
kernel decltype(poly_a10_moe_chained_n16_t<A10_FMT_Q4_K_N16, A10_FMT_Q6_K_N16, false>)
    poly_a10_moe_chained_n16_t<A10_FMT_Q4_K_N16, A10_FMT_Q6_K_N16, false>;
template [[host_name("poly_a10_moe_chained_n16_q5_K_q5_K_r8")]]
kernel decltype(poly_a10_moe_chained_n16_t<A10_FMT_Q5_K_N16, A10_FMT_Q5_K_N16, false>)
    poly_a10_moe_chained_n16_t<A10_FMT_Q5_K_N16, A10_FMT_Q5_K_N16, false>;
template [[host_name("poly_a10_moe_chained_n16_q5_K_q6_K_r8")]]
kernel decltype(poly_a10_moe_chained_n16_t<A10_FMT_Q5_K_N16, A10_FMT_Q6_K_N16, false>)
    poly_a10_moe_chained_n16_t<A10_FMT_Q5_K_N16, A10_FMT_Q6_K_N16, false>;

template [[host_name("poly_a10_moe_chained_n16_q4_K_q5_K_mb")]]
kernel decltype(poly_a10_moe_chained_n16_t<A10_FMT_Q4_K_N16, A10_FMT_Q5_K_N16, true>)
    poly_a10_moe_chained_n16_t<A10_FMT_Q4_K_N16, A10_FMT_Q5_K_N16, true>;
template [[host_name("poly_a10_moe_chained_n16_q4_K_q6_K_mb")]]
kernel decltype(poly_a10_moe_chained_n16_t<A10_FMT_Q4_K_N16, A10_FMT_Q6_K_N16, true>)
    poly_a10_moe_chained_n16_t<A10_FMT_Q4_K_N16, A10_FMT_Q6_K_N16, true>;
template [[host_name("poly_a10_moe_chained_n16_q5_K_q5_K_mb")]]
kernel decltype(poly_a10_moe_chained_n16_t<A10_FMT_Q5_K_N16, A10_FMT_Q5_K_N16, true>)
    poly_a10_moe_chained_n16_t<A10_FMT_Q5_K_N16, A10_FMT_Q5_K_N16, true>;
template [[host_name("poly_a10_moe_chained_n16_q5_K_q6_K_mb")]]
kernel decltype(poly_a10_moe_chained_n16_t<A10_FMT_Q5_K_N16, A10_FMT_Q6_K_N16, true>)
    poly_a10_moe_chained_n16_t<A10_FMT_Q5_K_N16, A10_FMT_Q6_K_N16, true>;

template [[host_name("poly_a10_moe_dn_fallback_n16_q5_K_r8")]]
kernel decltype(poly_a10_moe_dn_fallback_n16_t<A10_FMT_Q5_K_N16, false>)
    poly_a10_moe_dn_fallback_n16_t<A10_FMT_Q5_K_N16, false>;
template [[host_name("poly_a10_moe_dn_fallback_n16_q6_K_r8")]]
kernel decltype(poly_a10_moe_dn_fallback_n16_t<A10_FMT_Q6_K_N16, false>)
    poly_a10_moe_dn_fallback_n16_t<A10_FMT_Q6_K_N16, false>;
template [[host_name("poly_a10_moe_dn_fallback_n16_q5_K_mb")]]
kernel decltype(poly_a10_moe_dn_fallback_n16_t<A10_FMT_Q5_K_N16, true>)
    poly_a10_moe_dn_fallback_n16_t<A10_FMT_Q5_K_N16, true>;
template [[host_name("poly_a10_moe_dn_fallback_n16_q6_K_mb")]]
kernel decltype(poly_a10_moe_dn_fallback_n16_t<A10_FMT_Q6_K_N16, true>)
    poly_a10_moe_dn_fallback_n16_t<A10_FMT_Q6_K_N16, true>;
