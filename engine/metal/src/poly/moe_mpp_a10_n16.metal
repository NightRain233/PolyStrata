// metal/src/poly/moe_mpp_a10_n16.metal - Opt-in Apple10 Metal 4 Planar N=16 Routed MoE Kernels:
//  1) M_CAP=32 bucket-sorted plan kernels (1-TG fused n_expert<=256, n_ent<=4096 + multi-block scan fallback):
//     poly_a10_moe_plan_fused_1tg_m32, poly_a10_moe_plan_scan_v2_m32
//  2) Zero-weight-TGSM K=64 software-pipelined register-direct rw NAX decode kernels (mode=2, TM in {16, 32}):
//     GU: poly_a10_moe_gu_f16_n16_{ks,n32}_{q4_K,q5_K}
//     DN: poly_a10_moe_dn_f16_n16_{2sg,4sg}_{q5_K,q6_K}
//  3) Coalesced per-row INT8 weight decoders for Tile*K_N16 (mode=3 and mode=4 prefill):
//     poly_a10_moe_dq_i8_row_gu_q4_K_n16, poly_a10_moe_dq_i8_row_gu_q5_K_n16_v4,
//     poly_a10_moe_dq_i8_row_dn_q5_K_n16_v4, poly_a10_moe_dq_i8_row_dn_q6_K_n16_v4
// Compiled lazily into its own library ONLY when STRATA_METAL_PLANAR_MOE_N16=1 (0 compile cost when OFF).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define A10_FMT_Q4_K_N16 212
#define A10_FMT_Q5_K_N16 213
#define A10_FMT_Q6_K_N16 214

static inline half a10_hsat(float v) { return half(clamp(v, -65504.0f, 65504.0f)); }

static inline uint4 a10_pack_h8(half4 lo, half4 hi) {
    return uint4(as_type<uint>(lo.xy), as_type<uint>(lo.zw),
                 as_type<uint>(hi.xy), as_type<uint>(hi.zw));
}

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

// ---- 1. M_CAP = 32 Bucket-Sorted Plan Kernels ----------------------------------------------------------------------

struct MoeA10PlanArgs {
    device void* p[8]; // 0:ids, 1:bcnt, 2:boff, 3:eoff, 4:tiles, 5:meta, 6:srt_tok, 7:pos
    uint n_ent;
    uint topk;
    uint n_expert;
    uint n_blocks;
    uint block_th;
    uint pad;          // (gu_gx << 16) | dn_gx when indirect dispatch is requested
};

// Single-TG fused histogram + 2-bucket descending M_CAP=32 scan + placement (n_expert <= 256, n_ent <= 4096).
// Buckets: [0: 17..32 (full 32-row tiles + 17..31 tails), 1: 1..16].
kernel void poly_a10_moe_plan_fused_1tg_m32(constant MoeA10PlanArgs& a [[buffer(0)]],
                                            ushort tid [[thread_index_in_threadgroup]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint h[256];
    threadgroup uint s_eoff[256];
    threadgroup uint s_rows[8];
    threadgroup uint s_b[2][8];

    atomic_store_explicit(&h[tid], 0u, memory_order_relaxed);
    if (tid < 8u) {
        s_rows[tid] = 0u;
        s_b[0][tid] = 0u;
        s_b[1][tid] = 0u;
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

    device int4* tiles = static_cast<device int4*>(a.p[4]);
    device uint* meta  = static_cast<device uint*>(a.p[5]);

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

    const uint full_t = tot >> 5u;
    const uint rem_t  = tot & 31u;
    const uint g0_rem = (rem_t > 16u) ? 1u : 0u;
    const uint g0 = full_t + g0_rem;
    const uint g1 = (rem_t > 0u && rem_t <= 16u) ? 1u : 0u;

    const uint pg0 = simd_prefix_exclusive_sum(g0);
    const uint pg1 = simd_prefix_exclusive_sum(g1);
    if (lane == 31u) {
        s_b[0][sg] = pg0 + g0;
        s_b[1][sg] = pg1 + g1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint og0 = 0u, og1 = 0u, tg0 = 0u, tg1 = 0u;
    for (uint s = 0u; s < 8u; ++s) {
        if (s < uint(sg)) { og0 += s_b[0][s]; og1 += s_b[1][s]; }
        tg0 += s_b[0][s]; tg1 += s_b[1][s];
    }
    const uint all_tiles = tg0 + tg1;
    if (e < a.n_expert) {
        for (uint k = 0u; k < full_t; ++k) {
            tiles[og0 + pg0 + k] = int4(int(e), int(r0 + k * 32u), 32, 0);
        }
        if (g0_rem != 0u) {
            tiles[og0 + pg0 + full_t] = int4(int(e), int(r0 + full_t * 32u), int(rem_t), 0);
        } else if (g1 != 0u) {
            tiles[tg0 + og1 + pg1] = int4(int(e), int(r0 + full_t * 32u), int(rem_t), 1);
        }
    }

    if (tid == 0u) {
        meta[0] = all_tiles;
        meta[1] = all_rows;
        meta[2] = 0u;
        meta[3] = 0u;
        if (a.pad != 0u) {
            meta[4]  = a.pad >> 16u;
            meta[5]  = all_tiles;
            meta[6]  = 1u;
            meta[7]  = 0u;
            meta[8]  = a.pad & 0xFFFFu;
            meta[9]  = all_tiles;
            meta[10] = 1u;
            meta[11] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device int* srt_tok = static_cast<device int*>(a.p[6]);
    device int* pos     = static_cast<device int*>(a.p[7]);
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

// Multi-block companion scan for n_expert > 256 or n_ent > 4096 (emits M_CAP=32 2-bucket tile list).
kernel void poly_a10_moe_plan_scan_v2_m32(constant MoeA10PlanArgs& a [[buffer(0)]],
                                          ushort tid [[thread_index_in_threadgroup]],
                                          ushort sg [[simdgroup_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint s_rows[32];
    threadgroup uint s_b[2][32];
    if (tid < 32u) {
        s_rows[tid] = 0u;
        s_b[0][tid] = 0u;
        s_b[1][tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint* bcnt = static_cast<device const uint*>(a.p[1]);
    device uint* boff       = static_cast<device uint*>(a.p[2]);
    device uint* eoff       = static_cast<device uint*>(a.p[3]);
    device int4* tiles      = static_cast<device int4*>(a.p[4]);
    device uint* meta       = static_cast<device uint*>(a.p[5]);

    const uint e = tid;
    uint tot = 0u;
    if (e < a.n_expert) {
        for (uint b = 0u; b < a.n_blocks; ++b) {
            boff[b * a.n_expert + e] = tot;
            tot += bcnt[b * a.n_expert + e];
        }
    }

    const uint pr = simd_prefix_exclusive_sum(tot);
    if (lane == 31u) s_rows[sg] = pr + tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint orow = 0u, all_rows = 0u;
    for (uint s = 0u; s < 32u; ++s) {
        if (s < uint(sg)) orow += s_rows[s];
        all_rows += s_rows[s];
    }
    const uint r0 = orow + pr;
    if (e < a.n_expert) eoff[e] = r0;

    const uint full_t = tot >> 5u;
    const uint rem_t  = tot & 31u;
    const uint g0_rem = (rem_t > 16u) ? 1u : 0u;
    const uint g0 = full_t + g0_rem;
    const uint g1 = (rem_t > 0u && rem_t <= 16u) ? 1u : 0u;

    const uint pg0 = simd_prefix_exclusive_sum(g0);
    const uint pg1 = simd_prefix_exclusive_sum(g1);
    if (lane == 31u) {
        s_b[0][sg] = pg0 + g0;
        s_b[1][sg] = pg1 + g1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint og0 = 0u, og1 = 0u, tg0 = 0u, tg1 = 0u;
    for (uint s = 0u; s < 32u; ++s) {
        if (s < uint(sg)) { og0 += s_b[0][s]; og1 += s_b[1][s]; }
        tg0 += s_b[0][s]; tg1 += s_b[1][s];
    }
    const uint all_tiles = tg0 + tg1;
    if (e < a.n_expert) {
        for (uint k = 0u; k < full_t; ++k) {
            tiles[og0 + pg0 + k] = int4(int(e), int(r0 + k * 32u), 32, 0);
        }
        if (g0_rem != 0u) {
            tiles[og0 + pg0 + full_t] = int4(int(e), int(r0 + full_t * 32u), int(rem_t), 0);
        } else if (g1 != 0u) {
            tiles[tg0 + og1 + pg1] = int4(int(e), int(r0 + full_t * 32u), int(rem_t), 1);
        }
    }

    if (tid == 0u) {
        meta[0] = all_tiles;
        meta[1] = all_rows;
        meta[2] = 0u;
        meta[3] = 0u;
        if (a.pad != 0u) {
            meta[4]  = a.pad >> 16u;
            meta[5]  = all_tiles;
            meta[6]  = 1u;
            meta[7]  = 0u;
            meta[8]  = a.pad & 0xFFFFu;
            meta[9]  = all_tiles;
            meta[10] = 1u;
            meta[11] = 0u;
        }
    }
}

// ---- 2. Zero-Weight-TGSM K=64 Software-Pipelined Register-Direct rw NAX Kernels (M_CAP=32, TM in {16, 32}) --------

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
    if constexpr (FMT == A10_FMT_Q4_K_N16 || FMT == A10_FMT_Q5_K_N16) {
        half4 d_lo, d_hi, nm_lo, nm_hi;
        a10_unpack_k45_scales_u4(tile[n], d_lo, d_hi, nm_lo, nm_hi);
        const uint sub = 2u * c + hi32;
        const half dl = (sub < 4u) ? d_lo[sub] : d_hi[sub - 4u];
        const half nm = (sub < 4u) ? nm_lo[sub] : nm_hi[sub - 4u];
        constexpr uint QS_BASE = (FMT == A10_FMT_Q4_K_N16) ? 16u : 48u;
        const uint4 qu = tile[QS_BASE + 32u * c + slot];
        const uint w = (side == 0u) ? ((is16 == 0u) ? qu.x : qu.y) : ((is16 == 0u) ? qu.z : qu.w);
        uint nib = ((w >> (8u * b)) >> (hi32 ? 4u : 0u)) & 0xFu;
        if constexpr (FMT == A10_FMT_Q5_K_N16) {
            const uint4 qhu = tile[16u + slot];
            const uint hw = (side == 0u) ? ((is16 == 0u) ? qhu.x : qhu.y) : ((is16 == 0u) ? qhu.z : qhu.w);
            nib |= (((hw >> (8u * b)) >> sub) & 1u) << 4u;
        }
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

// ---- 2.1. GU 4-SG K-Split (128 th/TG, 2-way K-split x {Gate,Up}, TN=16, gx=n_ff/16, 8 KiB epilogue) ----
template <int FMT, int TM>
static inline void moe_gu_n16_ks_body(constant MoeA10MppArgs& a, threadgroup float* sEpi,
                                      int e, int row0, int cur_m, int f0, ushort tid, ushort sg) {
    const bool is_u = (sg >= 2u);
    const int k_sg = int(sg & 1u), K = int(a.n_embd), n_sb = K >> 8, tile_g = f0 >> 4;
    const int mid_sb = n_sb >> 1;
    const int sb0 = (k_sg == 0) ? 0 : mid_sb;
    const int sb1 = (k_sg == 0) ? mid_sb : n_sb;
    device const uchar* E = static_cast<device const uchar* device const*>(a.p[0])[e];
    device const uchar* w_base = E + (is_u ? a.up_off : 0ul);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        static_cast<device half*>(a.p[1]) + ulong(row0) * ulong(K), dextents<int32_t, 2>(K, cur_m));
    constexpr auto desc = matmul2d_descriptor(TM, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

#define RUN_TX(SB, C) { auto _mA = tX.slice((SB) * 256 + (C) * 64, 0); op.run(_mA, rw, acc); }
    PLANAR_N16_K64_PIPE_LOOP(FMT, w_base, tile_g, n_sb, sb0, sb1, RUN_TX);
#undef RUN_TX

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint stride = uint(TM * 16);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tEpi(sEpi + uint(sg) * stride, dextents<int32_t, 2>(16, TM));
    acc.store(tEpi);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool dc = (a.clamp_limit > 0.0f && isfinite(a.clamp_limit));
    const ulong s_u4 = ulong(a.n_ff >> 3u);
    device uint4* dst4 = reinterpret_cast<device uint4*>(static_cast<device half*>(a.p[2])) + ulong(f0 >> 3);
    threadgroup const float* fG0 = sEpi;
    threadgroup const float* fG1 = sEpi + stride;
    threadgroup const float* fU0 = sEpi + 2u * stride;
    threadgroup const float* fU1 = sEpi + 3u * stride;
    if (int(tid) < cur_m * 2) {
        const int r = int(tid) >> 1, c8 = int(tid) & 1;
        const uint b = uint(r * 16 + c8 * 8);
        half4 lo, hi;
        lo.x = a10_hsat(a10_swiglu_fast(fG0[b+0]+fG1[b+0], fU0[b+0]+fU1[b+0], dc, a.clamp_limit));
        lo.y = a10_hsat(a10_swiglu_fast(fG0[b+1]+fG1[b+1], fU0[b+1]+fU1[b+1], dc, a.clamp_limit));
        lo.z = a10_hsat(a10_swiglu_fast(fG0[b+2]+fG1[b+2], fU0[b+2]+fU1[b+2], dc, a.clamp_limit));
        lo.w = a10_hsat(a10_swiglu_fast(fG0[b+3]+fG1[b+3], fU0[b+3]+fU1[b+3], dc, a.clamp_limit));
        hi.x = a10_hsat(a10_swiglu_fast(fG0[b+4]+fG1[b+4], fU0[b+4]+fU1[b+4], dc, a.clamp_limit));
        hi.y = a10_hsat(a10_swiglu_fast(fG0[b+5]+fG1[b+5], fU0[b+5]+fU1[b+5], dc, a.clamp_limit));
        hi.z = a10_hsat(a10_swiglu_fast(fG0[b+6]+fG1[b+6], fU0[b+6]+fU1[b+6], dc, a.clamp_limit));
        hi.w = a10_hsat(a10_swiglu_fast(fG0[b+7]+fG1[b+7], fU0[b+7]+fU1[b+7], dc, a.clamp_limit));
        dst4[ulong(row0 + r) * s_u4 + ulong(c8)] = a10_pack_h8(lo, hi);
    }
}

template <int FMT>
kernel void poly_a10_moe_gu_f16_n16_ks_t(constant MoeA10MppArgs& a [[buffer(0)]],
                                         uint3 tg [[threadgroup_position_in_grid]],
                                         ushort tid [[thread_index_in_threadgroup]],
                                         ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (tg.y >= static_cast<device const uint*>(a.p[4])[0]) return;
    const int4 tl = static_cast<device const int4*>(a.p[3])[tg.y];
    const int e = tl.x, row0 = tl.y, m_rows = tl.z, f0 = int(tg.x) * 16;
    if (m_rows <= 0) return;
    alignas(16) threadgroup float sEpi[4 * 32 * 16];  // 8 KiB
    if (m_rows <= 16) moe_gu_n16_ks_body<FMT, 16>(a, sEpi, e, row0, m_rows, f0, tid, sg);
    else              moe_gu_n16_ks_body<FMT, 32>(a, sEpi, e, row0, min(32, m_rows), f0, tid, sg);
}

// ---- 2.2. GU 4-SG TN=32 (128 th/TG, 2x N=16 tiles x {Gate,Up}, gx=n_ff/32, 8 KiB epilogue) ----
template <int FMT, int TM>
static inline void moe_gu_n16_n32_body(constant MoeA10MppArgs& a, threadgroup float* sEpi,
                                       int e, int row0, int cur_m, int f0, ushort tid, ushort sg) {
    const bool is_u = (sg >= 2u);
    const int n_sub = int(sg & 1u), K = int(a.n_embd), n_sb = K >> 8;
    const int tile_g = (f0 >> 4) + n_sub;
    device const uchar* E = static_cast<device const uchar* device const*>(a.p[0])[e];
    device const uchar* w_base = E + (is_u ? a.up_off : 0ul);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        static_cast<device half*>(a.p[1]) + ulong(row0) * ulong(K), dextents<int32_t, 2>(K, cur_m));
    constexpr auto desc = matmul2d_descriptor(TM, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

#define RUN_TX(SB, C) { auto _mA = tX.slice((SB) * 256 + (C) * 64, 0); op.run(_mA, rw, acc); }
    PLANAR_N16_K64_PIPE_LOOP(FMT, w_base, tile_g, n_sb, 0, n_sb, RUN_TX);
#undef RUN_TX

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint stride = uint(TM * 16);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tEpi(sEpi + uint(sg) * stride, dextents<int32_t, 2>(16, TM));
    acc.store(tEpi);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool dc = (a.clamp_limit > 0.0f && isfinite(a.clamp_limit));
    const ulong s_u4 = ulong(a.n_ff >> 3u);
    device uint4* dst4 = reinterpret_cast<device uint4*>(static_cast<device half*>(a.p[2])) + ulong(f0 >> 3);
    if (int(tid) < cur_m * 4) {
        const int r = int(tid) >> 2, c8 = int(tid) & 3;
        const uint ns = uint(c8 >> 1), c_in = uint(c8 & 1);
        const uint b = uint(r * 16) + c_in * 8u;
        threadgroup const float* fG = sEpi + ns * stride;
        threadgroup const float* fU = sEpi + (2u + ns) * stride;
        half4 lo, hi;
        lo.x = a10_hsat(a10_swiglu_fast(fG[b+0], fU[b+0], dc, a.clamp_limit));
        lo.y = a10_hsat(a10_swiglu_fast(fG[b+1], fU[b+1], dc, a.clamp_limit));
        lo.z = a10_hsat(a10_swiglu_fast(fG[b+2], fU[b+2], dc, a.clamp_limit));
        lo.w = a10_hsat(a10_swiglu_fast(fG[b+3], fU[b+3], dc, a.clamp_limit));
        hi.x = a10_hsat(a10_swiglu_fast(fG[b+4], fU[b+4], dc, a.clamp_limit));
        hi.y = a10_hsat(a10_swiglu_fast(fG[b+5], fU[b+5], dc, a.clamp_limit));
        hi.z = a10_hsat(a10_swiglu_fast(fG[b+6], fU[b+6], dc, a.clamp_limit));
        hi.w = a10_hsat(a10_swiglu_fast(fG[b+7], fU[b+7], dc, a.clamp_limit));
        dst4[ulong(row0 + r) * s_u4 + ulong(c8)] = a10_pack_h8(lo, hi);
    }
}

template <int FMT>
kernel void poly_a10_moe_gu_f16_n16_n32_t(constant MoeA10MppArgs& a [[buffer(0)]],
                                          uint3 tg [[threadgroup_position_in_grid]],
                                          ushort tid [[thread_index_in_threadgroup]],
                                          ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (tg.y >= static_cast<device const uint*>(a.p[4])[0]) return;
    const int4 tl = static_cast<device const int4*>(a.p[3])[tg.y];
    const int e = tl.x, row0 = tl.y, m_rows = tl.z, f0 = int(tg.x) * 32;
    if (m_rows <= 0) return;
    alignas(16) threadgroup float sEpi[4 * 32 * 16];  // 8 KiB
    if (m_rows <= 16) moe_gu_n16_n32_body<FMT, 16>(a, sEpi, e, row0, m_rows, f0, tid, sg);
    else              moe_gu_n16_n32_body<FMT, 32>(a, sEpi, e, row0, min(32, m_rows), f0, tid, sg);
}

// ---- 2.3. DN 2-SG (TN=32, 64 th, gx=n_embd/32) & 4-SG (TN=64, 128 th, gx=n_embd/64) ----
template <int FMT, int TM, int NSG>
static inline void moe_dn_n16_body(constant MoeA10MppArgs& a, threadgroup float* sOut,
                                   int e, int row0, int cur_m, int f0, ushort tid, ushort sg) {
    constexpr int kTN = NSG * 16;
    constexpr int kNTH = NSG * 32;
    const int K = int(a.n_ff), n_sb = K >> 8, tile_g = (f0 >> 4) + int(sg);
    device const uchar* w_down = static_cast<device const uchar* device const*>(a.p[0])[e] + a.down_off;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tH(
        static_cast<device half*>(a.p[1]) + ulong(row0) * ulong(K), dextents<int32_t, 2>(K, cur_m));
    constexpr auto desc = matmul2d_descriptor(TM, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tH.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

#define RUN_TH(SB, C) { auto _mA = tH.slice((SB) * 256 + (C) * 64, 0); op.run(_mA, rw, acc); }
    PLANAR_N16_K64_PIPE_LOOP(FMT, w_down, tile_g, n_sb, 0, n_sb, RUN_TH);
#undef RUN_TH

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint stride = uint(TM * 16);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(sOut + uint(sg) * stride, dextents<int32_t, 2>(16, TM));
    acc.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int kCols8 = kTN >> 3;
    const ulong s_u4 = ulong(a.n_embd >> 3u);
    device uint4* dst4 = reinterpret_cast<device uint4*>(static_cast<device half*>(a.p[2])) + ulong(f0 >> 3);
    const int tot = cur_m * kCols8;
    for (int idx = int(tid); idx < tot; idx += kNTH) {
        const int r = idx / kCols8, c8 = idx - r * kCols8;
        const uint sg_c = uint(c8 >> 1), c_in = uint(c8 & 1);
        const uint b = uint(r * 16) + c_in * 8u;
        threadgroup const float* pF = sOut + sg_c * stride + b;
        const half4 lo = half4(a10_hsat(pF[0]), a10_hsat(pF[1]), a10_hsat(pF[2]), a10_hsat(pF[3]));
        const half4 hi = half4(a10_hsat(pF[4]), a10_hsat(pF[5]), a10_hsat(pF[6]), a10_hsat(pF[7]));
        dst4[ulong(row0 + r) * s_u4 + ulong(c8)] = a10_pack_h8(lo, hi);
    }
}

template <int FMT, int NSG>
kernel void poly_a10_moe_dn_f16_n16_t(constant MoeA10MppArgs& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]],
                                      ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (tg.y >= static_cast<device const uint*>(a.p[4])[0]) return;
    const int4 tl = static_cast<device const int4*>(a.p[3])[tg.y];
    const int e = tl.x, row0 = tl.y, m_rows = tl.z, f0 = int(tg.x) * (NSG * 16);
    if (m_rows <= 0) return;
    alignas(16) threadgroup float sOut[NSG * 32 * 16];  // 4 KiB (2-SG) or 8 KiB (4-SG)
    if (m_rows <= 16) moe_dn_n16_body<FMT, 16, NSG>(a, sOut, e, row0, m_rows, f0, tid, sg);
    else              moe_dn_n16_body<FMT, 32, NSG>(a, sOut, e, row0, min(32, m_rows), f0, tid, sg);
}

template [[host_name("poly_a10_moe_gu_f16_n16_ks_q4_K")]]  kernel decltype(poly_a10_moe_gu_f16_n16_ks_t<A10_FMT_Q4_K_N16>)  poly_a10_moe_gu_f16_n16_ks_t<A10_FMT_Q4_K_N16>;
template [[host_name("poly_a10_moe_gu_f16_n16_ks_q5_K")]]  kernel decltype(poly_a10_moe_gu_f16_n16_ks_t<A10_FMT_Q5_K_N16>)  poly_a10_moe_gu_f16_n16_ks_t<A10_FMT_Q5_K_N16>;
template [[host_name("poly_a10_moe_gu_f16_n16_n32_q4_K")]] kernel decltype(poly_a10_moe_gu_f16_n16_n32_t<A10_FMT_Q4_K_N16>) poly_a10_moe_gu_f16_n16_n32_t<A10_FMT_Q4_K_N16>;
template [[host_name("poly_a10_moe_gu_f16_n16_n32_q5_K")]] kernel decltype(poly_a10_moe_gu_f16_n16_n32_t<A10_FMT_Q5_K_N16>) poly_a10_moe_gu_f16_n16_n32_t<A10_FMT_Q5_K_N16>;
template [[host_name("poly_a10_moe_dn_f16_n16_2sg_q5_K")]] kernel decltype(poly_a10_moe_dn_f16_n16_t<A10_FMT_Q5_K_N16, 2>)  poly_a10_moe_dn_f16_n16_t<A10_FMT_Q5_K_N16, 2>;
template [[host_name("poly_a10_moe_dn_f16_n16_2sg_q6_K")]] kernel decltype(poly_a10_moe_dn_f16_n16_t<A10_FMT_Q6_K_N16, 2>)  poly_a10_moe_dn_f16_n16_t<A10_FMT_Q6_K_N16, 2>;
template [[host_name("poly_a10_moe_dn_f16_n16_4sg_q5_K")]] kernel decltype(poly_a10_moe_dn_f16_n16_t<A10_FMT_Q5_K_N16, 4>)  poly_a10_moe_dn_f16_n16_t<A10_FMT_Q5_K_N16, 4>;
template [[host_name("poly_a10_moe_dn_f16_n16_4sg_q6_K")]] kernel decltype(poly_a10_moe_dn_f16_n16_t<A10_FMT_Q6_K_N16, 4>)  poly_a10_moe_dn_f16_n16_t<A10_FMT_Q6_K_N16, 4>;

// ---- 3. Per-Row INT8 Weight Decoders for Tile*K_N16 (mode=3 and mode=4 prefill, fast_math=false) -------------------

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

static inline float a10_inv_amax_safe(float amax) {
    float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    return inv;
}

static inline float a10_reduce_amax_8(float amax) {
    amax = max(amax, simd_shuffle_xor(amax, 4u));
    amax = max(amax, simd_shuffle_xor(amax, 2u));
    amax = max(amax, simd_shuffle_xor(amax, 1u));
    return amax;
}

static inline uint a10_q5_hbit_dyn(uint qh, uint sb_idx) {
    return (sb_idx < 4u) ? ((qh << (4u - sb_idx)) & 0x10101010u)
                         : ((qh >> (sb_idx - 4u)) & 0x10101010u);
}

static inline uint4 a10_q5_hbit_dyn4(uint4 qh, uint sb_idx) {
    return uint4(a10_q5_hbit_dyn(qh.x, sb_idx), a10_q5_hbit_dyn(qh.y, sb_idx),
                 a10_q5_hbit_dyn(qh.z, sb_idx), a10_q5_hbit_dyn(qh.w, sb_idx));
}

static inline void a10_unpack_k45_scale_2_u4(uint4 h, uint sub4,
                                             thread float& dl0, thread float& nm0,
                                             thread float& dl1, thread float& nm1) {
    const half2 dd = as_type<half2>(h.x);
    float d_f  = float(dd.x);
    float dm_f = float(dd.y);
    if (!isfinite(d_f))  d_f  = 0.0f;
    if (!isfinite(dm_f)) dm_f = 0.0f;
    const uint s0 = h.y, s1 = h.z, s2 = h.w;
    const uint sc_w = (sub4 < 2u) ? (s0 & 0x3F3F3F3Fu)
                                  : ((s2 & 0x0F0F0F0Fu) | ((s0 >> 2u) & 0x30303030u));
    const uint mn_w = (sub4 < 2u) ? (s1 & 0x3F3F3F3Fu)
                                  : (((s2 >> 4u) & 0x0F0F0F0Fu) | ((s1 >> 2u) & 0x30303030u));
    const uint sh = (sub4 & 1u) * 16u;
    dl0 = float((sc_w >> sh) & 0xFFu) * d_f;
    dl1 = float((sc_w >> (sh + 8u)) & 0xFFu) * d_f;
    nm0 = -(float((mn_w >> sh) & 0xFFu) * dm_f);
    nm1 = -(float((mn_w >> (sh + 8u)) & 0xFFu) * dm_f);
}

static inline void a10_u8_32_minmax(uint4 q0, uint4 q1, thread uchar& mn, thread uchar& mx) {
    const uchar4 a0 = as_type<uchar4>(q0.x), a1 = as_type<uchar4>(q0.y);
    const uchar4 a2 = as_type<uchar4>(q0.z), a3 = as_type<uchar4>(q0.w);
    const uchar4 b0 = as_type<uchar4>(q1.x), b1 = as_type<uchar4>(q1.y);
    const uchar4 b2 = as_type<uchar4>(q1.z), b3 = as_type<uchar4>(q1.w);
    const uchar4 lo = min(min(min(a0, a1), min(a2, a3)), min(min(b0, b1), min(b2, b3)));
    const uchar4 hi = max(max(max(a0, a1), max(a2, a3)), max(max(b0, b1), max(b2, b3)));
    mn = min(min(lo.x, lo.y), min(lo.z, lo.w));
    mx = max(max(hi.x, hi.y), max(hi.z, hi.w));
}

static inline uint a10_pack_u4_affine(uint w, float dl_s, float nm_s) {
    return as_type<uint>(char4(clamp(rint(fma(float4(as_type<uchar4>(w)), dl_s, nm_s)),
                                     float4(-127.0f), float4(127.0f))));
}

static inline uint4 a10_pack_u16_affine(uint4 q, float dl_s, float nm_s) {
    return uint4(a10_pack_u4_affine(q.x, dl_s, nm_s),
                 a10_pack_u4_affine(q.y, dl_s, nm_s),
                 a10_pack_u4_affine(q.z, dl_s, nm_s),
                 a10_pack_u4_affine(q.w, dl_s, nm_s));
}

static inline int a10_q6_word_qmax(uint w) {
    const short4 a = abs(short4(as_type<uchar4>(w)) - short4(32));
    return int(max(max(a.x, a.y), max(a.z, a.w)));
}

static inline int a10_q6_u4_qmax(uint4 q) {
    return max(max(a10_q6_word_qmax(q.x), a10_q6_word_qmax(q.y)),
               max(a10_q6_word_qmax(q.z), a10_q6_word_qmax(q.w)));
}

static inline uint a10_pack_q6_4(uint w, float sc) {
    const float4 f = float4(short4(as_type<uchar4>(w)) - short4(32)) * sc;
    return as_type<uint>(char4(clamp(rint(f), float4(-127.0f), float4(127.0f))));
}

static inline uint4 a10_pack_q6_16(uint4 q, float sc) {
    return uint4(a10_pack_q6_4(q.x, sc), a10_pack_q6_4(q.y, sc),
                 a10_pack_q6_4(q.z, sc), a10_pack_q6_4(q.w, sc));
}

// Reconstruct raw 32-byte chunk (raw0 = bytes 0..15, raw1 = bytes 16..31) for row n = side*8 + np from a
// 32 x uint4 pair-packed N16 plane (slot = q * 8 + np).
static inline void a10_n16_gather_k32(device const uint4* plane_base, uint np, uint side,
                                      thread uint4& raw0, thread uint4& raw1) {
    device const uint2* p2 = reinterpret_cast<device const uint2*>(plane_base + np) + side;
    const uint2 a0 = p2[ 0];
    const uint2 a1 = p2[16];
    const uint2 a2 = p2[32];
    const uint2 a3 = p2[48];
    raw0 = uint4(a0.x, a1.x, a2.x, a3.x);
    raw1 = uint4(a0.y, a1.y, a2.y, a3.y);
}

template <int FMT>
static inline float a10_n16_sb_amax_4th(device const uchar* w_base, uint row, uint n_sb,
                                        uint sb, uint sub4) {
    constexpr ulong TILE_U4 = (FMT == A10_FMT_Q4_K_N16) ? 144ul : ((FMT == A10_FMT_Q5_K_N16) ? 176ul : 210ul);
    const uint tile_g = row >> 4u;
    const uint n = row & 15u;
    const uint np = n & 7u;
    const uint side = n >> 3u;
    device const uint4* tile = reinterpret_cast<device const uint4*>(w_base)
                             + (ulong(tile_g) * ulong(n_sb) + ulong(sb)) * TILE_U4;
    if constexpr (FMT == A10_FMT_Q4_K_N16 || FMT == A10_FMT_Q5_K_N16) {
        float dl0 = 0.0f, nm0 = 0.0f, dl1 = 0.0f, nm1 = 0.0f;
        a10_unpack_k45_scale_2_u4(tile[n], sub4, dl0, nm0, dl1, nm1);
        constexpr uint QS_BASE = (FMT == A10_FMT_Q4_K_N16) ? 16u : 48u;
        uint4 raw0, raw1;
        a10_n16_gather_k32(tile + QS_BASE + 32u * sub4, np, side, raw0, raw1);
        uint4 lo0 = raw0 & uint4(0x0F0F0F0Fu);
        uint4 lo1 = raw1 & uint4(0x0F0F0F0Fu);
        uint4 hi0 = (raw0 >> uint4(4u)) & uint4(0x0F0F0F0Fu);
        uint4 hi1 = (raw1 >> uint4(4u)) & uint4(0x0F0F0F0Fu);
        if constexpr (FMT == A10_FMT_Q5_K_N16) {
            uint4 qh0, qh1;
            a10_n16_gather_k32(tile + 16u, np, side, qh0, qh1);
            const uint sb0 = 2u * sub4, sb1 = sb0 + 1u;
            lo0 |= a10_q5_hbit_dyn4(qh0, sb0);
            lo1 |= a10_q5_hbit_dyn4(qh1, sb0);
            hi0 |= a10_q5_hbit_dyn4(qh0, sb1);
            hi1 |= a10_q5_hbit_dyn4(qh1, sb1);
        }
        uchar mn0, mx0, mn1, mx1;
        a10_u8_32_minmax(lo0, lo1, mn0, mx0);
        a10_u8_32_minmax(hi0, hi1, mn1, mx1);
        const float am0 = max(fabs(fma(dl0, float(mn0), nm0)), fabs(fma(dl0, float(mx0), nm0)));
        const float am1 = max(fabs(fma(dl1, float(mn1), nm1)), fabs(fma(dl1, float(mx1), nm1)));
        return max(am0, am1);
    } else {
        const half2 dp = reinterpret_cast<device const half2*>(tile + 16u)[np];
        float d_f = float((side == 0u) ? dp.x : dp.y);
        if (!isfinite(d_f)) d_f = 0.0f;
        const uint4 sc = tile[n];
        const uint sc_w = (sub4 == 0u) ? sc.x : (sub4 == 1u) ? sc.y : (sub4 == 2u) ? sc.z : sc.w;
        const float4 ds = float4(as_type<char4>(sc_w)) * d_f;
        uint4 ql0, ql1, qh0, qh1;
        a10_n16_gather_k32(tile + 82u + 32u * sub4, np, side, ql0, ql1);
        a10_n16_gather_k32(tile + 18u + 32u * (sub4 >> 1u), np, side, qh0, qh1);
        uint4 w0, w1, w2, w3;
        if ((sub4 & 1u) == 0u) {
            w0 = (ql0 & uint4(0x0F0F0F0Fu))          | ((qh0 << uint4(4u)) & uint4(0x30303030u));
            w1 = (ql1 & uint4(0x0F0F0F0Fu))          | ((qh1 << uint4(4u)) & uint4(0x30303030u));
            w2 = ((ql0 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | ((qh0 << uint4(2u)) & uint4(0x30303030u));
            w3 = ((ql1 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | ((qh1 << uint4(2u)) & uint4(0x30303030u));
        } else {
            w0 = (ql0 & uint4(0x0F0F0F0Fu))          | (qh0                & uint4(0x30303030u));
            w1 = (ql1 & uint4(0x0F0F0F0Fu))          | (qh1                & uint4(0x30303030u));
            w2 = ((ql0 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | ((qh0 >> uint4(2u)) & uint4(0x30303030u));
            w3 = ((ql1 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | ((qh1 >> uint4(2u)) & uint4(0x30303030u));
        }
        return max(max(float(a10_q6_u4_qmax(w0)) * fabs(ds.x), float(a10_q6_u4_qmax(w1)) * fabs(ds.y)),
                   max(float(a10_q6_u4_qmax(w2)) * fabs(ds.z), float(a10_q6_u4_qmax(w3)) * fabs(ds.w)));
    }
}

template <int FMT>
static inline void a10_n16_sb_quant_4th(device const uchar* w_base, uint row, uint n_sb,
                                        uint sb, uint sub4, float inv, device int8_t* dst_sb) {
    constexpr ulong TILE_U4 = (FMT == A10_FMT_Q4_K_N16) ? 144ul : ((FMT == A10_FMT_Q5_K_N16) ? 176ul : 210ul);
    const uint tile_g = row >> 4u;
    const uint n = row & 15u;
    const uint np = n & 7u;
    const uint side = n >> 3u;
    device const uint4* tile = reinterpret_cast<device const uint4*>(w_base)
                             + (ulong(tile_g) * ulong(n_sb) + ulong(sb)) * TILE_U4;
    device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
    if constexpr (FMT == A10_FMT_Q4_K_N16 || FMT == A10_FMT_Q5_K_N16) {
        float dl0 = 0.0f, nm0 = 0.0f, dl1 = 0.0f, nm1 = 0.0f;
        a10_unpack_k45_scale_2_u4(tile[n], sub4, dl0, nm0, dl1, nm1);
        constexpr uint QS_BASE = (FMT == A10_FMT_Q4_K_N16) ? 16u : 48u;
        uint4 raw0, raw1;
        a10_n16_gather_k32(tile + QS_BASE + 32u * sub4, np, side, raw0, raw1);
        uint4 lo0 = raw0 & uint4(0x0F0F0F0Fu);
        uint4 lo1 = raw1 & uint4(0x0F0F0F0Fu);
        uint4 hi0 = (raw0 >> uint4(4u)) & uint4(0x0F0F0F0Fu);
        uint4 hi1 = (raw1 >> uint4(4u)) & uint4(0x0F0F0F0Fu);
        if constexpr (FMT == A10_FMT_Q5_K_N16) {
            uint4 qh0, qh1;
            a10_n16_gather_k32(tile + 16u, np, side, qh0, qh1);
            const uint sb0 = 2u * sub4, sb1 = sb0 + 1u;
            lo0 |= a10_q5_hbit_dyn4(qh0, sb0);
            lo1 |= a10_q5_hbit_dyn4(qh1, sb0);
            hi0 |= a10_q5_hbit_dyn4(qh0, sb1);
            hi1 |= a10_q5_hbit_dyn4(qh1, sb1);
        }
        const float dl0_s = dl0 * inv, nm0_s = nm0 * inv;
        const float dl1_s = dl1 * inv, nm1_s = nm1 * inv;
        dst4[0] = a10_pack_u16_affine(lo0, dl0_s, nm0_s);
        dst4[1] = a10_pack_u16_affine(lo1, dl0_s, nm0_s);
        dst4[2] = a10_pack_u16_affine(hi0, dl1_s, nm1_s);
        dst4[3] = a10_pack_u16_affine(hi1, dl1_s, nm1_s);
    } else {
        const half2 dp = reinterpret_cast<device const half2*>(tile + 16u)[np];
        float d_f = float((side == 0u) ? dp.x : dp.y);
        if (!isfinite(d_f)) d_f = 0.0f;
        const uint4 sc = tile[n];
        const uint sc_w = (sub4 == 0u) ? sc.x : (sub4 == 1u) ? sc.y : (sub4 == 2u) ? sc.z : sc.w;
        const float4 ds = float4(as_type<char4>(sc_w)) * (d_f * inv);
        uint4 ql0, ql1, qh0, qh1;
        a10_n16_gather_k32(tile + 82u + 32u * sub4, np, side, ql0, ql1);
        a10_n16_gather_k32(tile + 18u + 32u * (sub4 >> 1u), np, side, qh0, qh1);
        uint4 w0, w1, w2, w3;
        if ((sub4 & 1u) == 0u) {
            w0 = (ql0 & uint4(0x0F0F0F0Fu))          | ((qh0 << uint4(4u)) & uint4(0x30303030u));
            w1 = (ql1 & uint4(0x0F0F0F0Fu))          | ((qh1 << uint4(4u)) & uint4(0x30303030u));
            w2 = ((ql0 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | ((qh0 << uint4(2u)) & uint4(0x30303030u));
            w3 = ((ql1 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | ((qh1 << uint4(2u)) & uint4(0x30303030u));
        } else {
            w0 = (ql0 & uint4(0x0F0F0F0Fu))          | (qh0                & uint4(0x30303030u));
            w1 = (ql1 & uint4(0x0F0F0F0Fu))          | (qh1                & uint4(0x30303030u));
            w2 = ((ql0 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | ((qh0 >> uint4(2u)) & uint4(0x30303030u));
            w3 = ((ql1 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | ((qh1 >> uint4(2u)) & uint4(0x30303030u));
        }
        dst4[0] = a10_pack_q6_16(w0, ds.x);
        dst4[1] = a10_pack_q6_16(w1, ds.y);
        dst4[2] = a10_pack_q6_16(w2, ds.z);
        dst4[3] = a10_pack_q6_16(w3, ds.w);
    }
}

template <int FMT, bool REDUCE_32>
static inline void a10_dq_i8_row_1pass_4th_n16(device const uchar* w_base, uint row, uint n_sb,
                                               uint sb, uint sub4, bool valid_row, bool write_scale,
                                               device int8_t* dst_sb, device float* dst_s) {
    constexpr ulong TILE_U4 = (FMT == A10_FMT_Q4_K_N16) ? 144ul : ((FMT == A10_FMT_Q5_K_N16) ? 176ul : 210ul);
    const uint tile_g = row >> 4u;
    const uint n = row & 15u;
    const uint np = n & 7u;
    const uint side = n >> 3u;
    if constexpr (FMT == A10_FMT_Q4_K_N16 || FMT == A10_FMT_Q5_K_N16) {
        float dl0 = 0.0f, nm0 = 0.0f, dl1 = 0.0f, nm1 = 0.0f;
        uint4 lo0 = uint4(0u), lo1 = uint4(0u), hi0 = uint4(0u), hi1 = uint4(0u);
        float amax = 0.0f;
        if (valid_row) {
            device const uint4* tile = reinterpret_cast<device const uint4*>(w_base)
                                     + (ulong(tile_g) * ulong(n_sb) + ulong(sb)) * TILE_U4;
            a10_unpack_k45_scale_2_u4(tile[n], sub4, dl0, nm0, dl1, nm1);
            constexpr uint QS_BASE = (FMT == A10_FMT_Q4_K_N16) ? 16u : 48u;
            uint4 raw0, raw1;
            a10_n16_gather_k32(tile + QS_BASE + 32u * sub4, np, side, raw0, raw1);
            lo0 = raw0 & uint4(0x0F0F0F0Fu);
            lo1 = raw1 & uint4(0x0F0F0F0Fu);
            hi0 = (raw0 >> uint4(4u)) & uint4(0x0F0F0F0Fu);
            hi1 = (raw1 >> uint4(4u)) & uint4(0x0F0F0F0Fu);
            if constexpr (FMT == A10_FMT_Q5_K_N16) {
                uint4 qh0, qh1;
                a10_n16_gather_k32(tile + 16u, np, side, qh0, qh1);
                const uint sb0 = 2u * sub4, sb1 = sb0 + 1u;
                lo0 |= a10_q5_hbit_dyn4(qh0, sb0);
                lo1 |= a10_q5_hbit_dyn4(qh1, sb0);
                hi0 |= a10_q5_hbit_dyn4(qh0, sb1);
                hi1 |= a10_q5_hbit_dyn4(qh1, sb1);
            }
            uchar mn0, mx0, mn1, mx1;
            a10_u8_32_minmax(lo0, lo1, mn0, mx0);
            a10_u8_32_minmax(hi0, hi1, mn1, mx1);
            const float am0 = max(fabs(fma(dl0, float(mn0), nm0)), fabs(fma(dl0, float(mx0), nm0)));
            const float am1 = max(fabs(fma(dl1, float(mn1), nm1)), fabs(fma(dl1, float(mx1), nm1)));
            amax = max(am0, am1);
        }
        amax = REDUCE_32 ? simd_max(amax) : a10_reduce_amax_8(amax);
        if (valid_row) {
            if (write_scale) *dst_s = amax * (1.0f / 127.0f);
            const float inv = a10_inv_amax_safe(amax);
            const float dl0_s = dl0 * inv, nm0_s = nm0 * inv;
            const float dl1_s = dl1 * inv, nm1_s = nm1 * inv;
            device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
            dst4[0] = a10_pack_u16_affine(lo0, dl0_s, nm0_s);
            dst4[1] = a10_pack_u16_affine(lo1, dl0_s, nm0_s);
            dst4[2] = a10_pack_u16_affine(hi0, dl1_s, nm1_s);
            dst4[3] = a10_pack_u16_affine(hi1, dl1_s, nm1_s);
        }
    } else {
        float4 ds = float4(0.0f);
        uint4 w0 = uint4(0u), w1 = uint4(0u), w2 = uint4(0u), w3 = uint4(0u);
        float amax = 0.0f;
        if (valid_row) {
            device const uint4* tile = reinterpret_cast<device const uint4*>(w_base)
                                     + (ulong(tile_g) * ulong(n_sb) + ulong(sb)) * TILE_U4;
            const half2 dp = reinterpret_cast<device const half2*>(tile + 16u)[np];
            float d_f = float((side == 0u) ? dp.x : dp.y);
            if (!isfinite(d_f)) d_f = 0.0f;
            const uint4 sc = tile[n];
            const uint sc_w = (sub4 == 0u) ? sc.x : (sub4 == 1u) ? sc.y : (sub4 == 2u) ? sc.z : sc.w;
            ds = float4(as_type<char4>(sc_w)) * d_f;
            uint4 ql0, ql1, qh0, qh1;
            a10_n16_gather_k32(tile + 82u + 32u * sub4, np, side, ql0, ql1);
            a10_n16_gather_k32(tile + 18u + 32u * (sub4 >> 1u), np, side, qh0, qh1);
            if ((sub4 & 1u) == 0u) {
                w0 = (ql0 & uint4(0x0F0F0F0Fu))          | ((qh0 << uint4(4u)) & uint4(0x30303030u));
                w1 = (ql1 & uint4(0x0F0F0F0Fu))          | ((qh1 << uint4(4u)) & uint4(0x30303030u));
                w2 = ((ql0 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | ((qh0 << uint4(2u)) & uint4(0x30303030u));
                w3 = ((ql1 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | ((qh1 << uint4(2u)) & uint4(0x30303030u));
            } else {
                w0 = (ql0 & uint4(0x0F0F0F0Fu))          | (qh0                & uint4(0x30303030u));
                w1 = (ql1 & uint4(0x0F0F0F0Fu))          | (qh1                & uint4(0x30303030u));
                w2 = ((ql0 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | ((qh0 >> uint4(2u)) & uint4(0x30303030u));
                w3 = ((ql1 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | ((qh1 >> uint4(2u)) & uint4(0x30303030u));
            }
            amax = max(max(float(a10_q6_u4_qmax(w0)) * fabs(ds.x), float(a10_q6_u4_qmax(w1)) * fabs(ds.y)),
                       max(float(a10_q6_u4_qmax(w2)) * fabs(ds.z), float(a10_q6_u4_qmax(w3)) * fabs(ds.w)));
        }
        amax = REDUCE_32 ? simd_max(amax) : a10_reduce_amax_8(amax);
        if (valid_row) {
            if (write_scale) *dst_s = amax * (1.0f / 127.0f);
            const float inv = a10_inv_amax_safe(amax);
            const float4 ds_s = ds * inv;
            device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
            dst4[0] = a10_pack_q6_16(w0, ds_s.x);
            dst4[1] = a10_pack_q6_16(w1, ds_s.y);
            dst4[2] = a10_pack_q6_16(w2, ds_s.z);
            dst4[3] = a10_pack_q6_16(w3, ds_s.w);
        }
    }
}

template <int FMT>
kernel void poly_a10_moe_dq_i8_row_gu_n16_t(constant MoeA10DqSlcArgs& a [[buffer(0)]],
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
    device const uchar* w_base = is_up ? (E + a.up_off) : E;

    const ulong out_row = ulong(local_e) * ulong(a.nr) + ulong(row);
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[2]) + out_row * ulong(a.nc);
    device float*  dst_s   = static_cast<device float*>(a.p[3]) + out_row;

    const uint n_sb = a.nc >> 8u;
    const uint sub4 = uint(lane) & 3u;
    if (n_sb == 8u) {
        const uint sb = uint(lane) >> 2u;
        a10_dq_i8_row_1pass_4th_n16<FMT, true>(w_base, f, 8u, sb, sub4, true, lane == 0u,
                                               dst_row + ulong(sb) * 256ul, dst_s);
        return;
    }

    float amax = 0.0f;
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) amax = max(amax, a10_n16_sb_amax_4th<FMT>(w_base, f, n_sb, sb, sub4));
    }
    amax = simd_max(amax);
    if (lane == 0u) *dst_s = amax * (1.0f / 127.0f);
    const float inv = a10_inv_amax_safe(amax);
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) a10_n16_sb_quant_4th<FMT>(w_base, f, n_sb, sb, sub4, inv, dst_row + ulong(sb) * 256ul);
    }
}

template <int FMT>
kernel void poly_a10_moe_dq_i8_row_dn_n16_t(constant MoeA10DqSlcArgs& a [[buffer(0)]],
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
        const uint row_in_sg = uint(lane) >> 3u; // 0..3
        const uint row = tg.x * 32u + uint(sg) * 4u + row_in_sg;
        const uint lane8 = uint(lane) & 7u;      // 0..7
        const uint sb   = lane8 >> 2u;           // 0..1
        const uint sub4 = lane8 & 3u;            // 0..3
        const bool valid_row = (row < a.nr);
        const uint safe_row = valid_row ? row : 0u;
        const ulong out_row = ulong(local_e) * ulong(a.nr) + ulong(safe_row);
        device int8_t* dst_sb = static_cast<device int8_t*>(a.p[2]) + out_row * 512ul + ulong(sb) * 256ul;
        device float*  dst_s  = static_cast<device float*>(a.p[3]) + out_row;
        a10_dq_i8_row_1pass_4th_n16<FMT, false>(w_down_base, safe_row, 2u, sb, sub4,
                                                valid_row, lane8 == 0u, dst_sb, dst_s);
        return;
    }

    const uint row = tg.x * 8u + uint(sg);
    if (row >= a.nr) return;
    const ulong out_row = ulong(local_e) * ulong(a.nr) + ulong(row);
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[2]) + out_row * ulong(a.nc);
    device float*  dst_s   = static_cast<device float*>(a.p[3]) + out_row;
    const uint sub4 = uint(lane) & 3u;

    float amax = 0.0f;
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) amax = max(amax, a10_n16_sb_amax_4th<FMT>(w_down_base, row, n_sb, sb, sub4));
    }
    amax = simd_max(amax);
    if (lane == 0u) *dst_s = amax * (1.0f / 127.0f);
    const float inv = a10_inv_amax_safe(amax);
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) a10_n16_sb_quant_4th<FMT>(w_down_base, row, n_sb, sb, sub4, inv, dst_row + ulong(sb) * 256ul);
    }
}

template [[host_name("poly_a10_moe_dq_i8_row_gu_q4_K_n16")]]    kernel decltype(poly_a10_moe_dq_i8_row_gu_n16_t<A10_FMT_Q4_K_N16>) poly_a10_moe_dq_i8_row_gu_n16_t<A10_FMT_Q4_K_N16>;
template [[host_name("poly_a10_moe_dq_i8_row_gu_q5_K_n16_v4")]] kernel decltype(poly_a10_moe_dq_i8_row_gu_n16_t<A10_FMT_Q5_K_N16>) poly_a10_moe_dq_i8_row_gu_n16_t<A10_FMT_Q5_K_N16>;
template [[host_name("poly_a10_moe_dq_i8_row_dn_q5_K_n16_v4")]] kernel decltype(poly_a10_moe_dq_i8_row_dn_n16_t<A10_FMT_Q5_K_N16>) poly_a10_moe_dq_i8_row_dn_n16_t<A10_FMT_Q5_K_N16>;
template [[host_name("poly_a10_moe_dq_i8_row_dn_q6_K_n16_v4")]] kernel decltype(poly_a10_moe_dq_i8_row_dn_n16_t<A10_FMT_Q6_K_N16>) poly_a10_moe_dq_i8_row_dn_n16_t<A10_FMT_Q6_K_N16>;
