// engine/metal/src/poly/repack_q6k_n16.metal - Opt-in Apple10 Metal 4 Planar Q6_K_N16 LM Head Kernels:
//  - poly_a10_q6_k_n16_gemm_{k2,k4}:          TM=16, TN=16, TK=64, 4 KiB TGSM (rows = 1..16)
//  - poly_a10_q6_k_n16_gemm_tm32_{k2,k4}:     dual-acc TM32, reusing 4 KiB TGSM (rows = 17..32)
//  - poly_a10_q6_k_n16_gemm_m1_{k2,k4}:       rows == 1 register-direct SIMT dot (128..256 B TGSM)
//  - poly_a10_q6_k_n16_gemm_idx_{k2,k4}:      indexed row_ids lookup (rows = 1..16, arbitrary n_sel)
//  - poly_a10_q6_k_n16_gemm_tm32_idx_{k2,k4}: indexed row_ids dual-acc TM32 (rows = 17..32)
// Compiled lazily into "poly_repack_q6k_n16_a10" ONLY when STRATA_METAL_HEAD_Q6K_N16=1 (0 cost when OFF).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct PlanarGemmF16Args {
    const device void* w;
    const device void* x;
    device void* y;
    const device void* ids;
    coherent(device) device float* part_sk;
    device atomic_uint* tile_arrive;
    ulong exp_stride_bytes;
    int ni;
    int no;
    int no_full;
    int rows;
    int sk;
    int n_active;
    int x_per_expert;
    int grid_x;
};
static_assert(sizeof(PlanarGemmF16Args) == 88, "PlanarGemmF16Args size mismatch");

static inline half q6_n16_fallback_elem(device const uint4* tile, uint n, uint k_in_256) {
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
    const uint h6 = c >> 1u;
    const uint hi = c & 1u;
    const uint4 sc = tile[n];
    const uint sc_w = (c == 0u) ? sc.x : (c == 1u) ? sc.y : (c == 2u) ? sc.z : sc.w;
    const char4 sc4 = as_type<char4>(sc_w);
    const half2 dp = reinterpret_cast<device const half2*>(tile + 16u)[np];
    const float d_f = float((side == 0u) ? dp.x : dp.y);
    const float ds = float(sc4[hi32 * 2u + is16]) * d_f;
    const uint4 qlu = tile[82u + 32u * c + slot];
    const uint4 qhu = tile[18u + 32u * h6 + slot];
    const uint lw = (side == 0u) ? ((is16 == 0u) ? qlu.x : qlu.y) : ((is16 == 0u) ? qlu.z : qlu.w);
    const uint hw = (side == 0u) ? ((is16 == 0u) ? qhu.x : qhu.y) : ((is16 == 0u) ? qhu.z : qhu.w);
    const uint l4 = ((lw >> (8u * b)) >> (hi32 ? 4u : 0u)) & 0xFu;
    const uint hshift = 2u * (hi * 2u + hi32);
    const uint h2 = ((hw >> (8u * b)) >> hshift) & 3u;
    return half(fma(float(l4 | (h2 << 4u)), ds, -32.0f * ds));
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

#define Q6N16_RW_STORE(W0A, W0B, W0C, W0D, W1A, W1B, W1C, W1D) \
    rw[ 0] = (W0A).x; rw[ 1] = (W0A).y; rw[ 2] = (W0A).z; rw[ 3] = (W0A).w; \
    rw[ 4] = (W1A).x; rw[ 5] = (W1A).y; rw[ 6] = (W1A).z; rw[ 7] = (W1A).w; \
    rw[ 8] = (W0B).x; rw[ 9] = (W0B).y; rw[10] = (W0B).z; rw[11] = (W0B).w; \
    rw[12] = (W1B).x; rw[13] = (W1B).y; rw[14] = (W1B).z; rw[15] = (W1B).w; \
    rw[16] = (W0C).x; rw[17] = (W0C).y; rw[18] = (W0C).z; rw[19] = (W0C).w; \
    rw[20] = (W1C).x; rw[21] = (W1C).y; rw[22] = (W1C).z; rw[23] = (W1C).w; \
    rw[24] = (W0D).x; rw[25] = (W0D).y; rw[26] = (W0D).z; rw[27] = (W0D).w; \
    rw[28] = (W1D).x; rw[29] = (W1D).y; rw[30] = (W1D).z; rw[31] = (W1D).w;

#define Q6N16_DECODE_STEP(SB, C, HI, QLU4, QHU4, SC0_W, SC1_W, D0_H, D1_H) \
    do { \
        const float4 _ds0 = float4(as_type<char4>(SC0_W)) * float(D0_H); \
        const float4 _ds1 = float4(as_type<char4>(SC1_W)) * float(D1_H); \
        const float4 _b0  = -32.0f * _ds0; \
        const float4 _b1  = -32.0f * _ds1; \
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
        const half4 _w0a = half4(fma(float4(as_type<uchar4>(_q0a)), _ds0.x, _b0.x)); \
        const half4 _w0b = half4(fma(float4(as_type<uchar4>(_q0b)), _ds0.y, _b0.y)); \
        const half4 _w0c = half4(fma(float4(as_type<uchar4>(_q0c)), _ds0.z, _b0.z)); \
        const half4 _w0d = half4(fma(float4(as_type<uchar4>(_q0d)), _ds0.w, _b0.w)); \
        const half4 _w1a = half4(fma(float4(as_type<uchar4>(_q1a)), _ds1.x, _b1.x)); \
        const half4 _w1b = half4(fma(float4(as_type<uchar4>(_q1b)), _ds1.y, _b1.y)); \
        const half4 _w1c = half4(fma(float4(as_type<uchar4>(_q1c)), _ds1.z, _b1.z)); \
        const half4 _w1d = half4(fma(float4(as_type<uchar4>(_q1d)), _ds1.w, _b1.w)); \
        Q6N16_RW_STORE(_w0a, _w0b, _w0c, _w0d, _w1a, _w1b, _w1c, _w1d) \
        const int _ks = (SB) * 256 + (C) * 64; \
        auto _mA = tX.slice(_ks, 0); \
        op.run(_mA, rw, acc); \
        if constexpr (TM32) { \
            auto _mA1 = tX1.slice(_ks, 0); \
            op.run(_mA1, rw, acc1); \
        } \
    } while (0)

template <int HI>
static inline void q6_n16_decode_row_chunk(uint2 ql2, uint2 qh2, uint sc_w, half d_h,
                                           thread half4& wa, thread half4& wb,
                                           thread half4& wc, thread half4& wd) {
    const float4 ds = float4(as_type<char4>(sc_w)) * float(d_h);
    const float4 b = -32.0f * ds;
    uint qa, qb, qc, qd;
    if constexpr (HI == 0) {
        qa = (ql2.x & 0x0F0F0F0Fu)         | ((qh2.x << 4u) & 0x30303030u);
        qb = (ql2.y & 0x0F0F0F0Fu)         | ((qh2.y << 4u) & 0x30303030u);
        qc = ((ql2.x >> 4u) & 0x0F0F0F0Fu) | ((qh2.x << 2u) & 0x30303030u);
        qd = ((ql2.y >> 4u) & 0x0F0F0F0Fu) | ((qh2.y << 2u) & 0x30303030u);
    } else {
        qa = (ql2.x & 0x0F0F0F0Fu)         | (qh2.x         & 0x30303030u);
        qb = (ql2.y & 0x0F0F0F0Fu)         | (qh2.y         & 0x30303030u);
        qc = ((ql2.x >> 4u) & 0x0F0F0F0Fu) | ((qh2.x >> 2u) & 0x30303030u);
        qd = ((ql2.y >> 4u) & 0x0F0F0F0Fu) | ((qh2.y >> 2u) & 0x30303030u);
    }
    wa = half4(fma(float4(as_type<uchar4>(qa)), ds.x, b.x));
    wb = half4(fma(float4(as_type<uchar4>(qb)), ds.y, b.y));
    wc = half4(fma(float4(as_type<uchar4>(qc)), ds.z, b.z));
    wd = half4(fma(float4(as_type<uchar4>(qd)), ds.w, b.w));
}

// =================================================================================================
// 1. Non-Indexed Q6_K_N16 Apple10 NAX GEMM (TM=16 / TM32, TN=16, TK=64, K_SG in {2, 4})
// =================================================================================================

template <int K_SG, bool TM32>
kernel void poly_a10_q6_k_n16_gemm_t(constant PlanarGemmF16Args& a [[buffer(0)]],
                                     uint tg_x [[threadgroup_position_in_grid]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 64;
    const int tile_g = int(tg_x);
    const int n0 = tile_g * TN;
    if (n0 >= a.no) return;

    const int n_sb = a.ni >> 8;
    const int sb0 = (int(sg) * n_sb) / K_SG;
    const int sb1 = ((int(sg) + 1) * n_sb) / K_SG;

    const int rows = a.rows;
    const int rows0 = TM32 ? TM : rows;
    const int rows1 = TM32 ? max(1, rows - TM) : 1;
    device half* x_ptr = const_cast<device half*>(static_cast<device const half*>(a.x));

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        x_ptr, dextents<int32_t, 2>(a.ni, rows0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX1(
        x_ptr + (TM32 ? ulong(TM) * ulong(a.ni) : 0ul), dextents<int32_t, 2>(a.ni, rows1));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    if constexpr (TM32) {
        for (uint16_t i = 0; i < acc1.get_capacity(); ++i) {
            if (acc1.is_valid_element(i)) acc1[i] = 0.0f;
        }
    }

    device const uint4* tile = reinterpret_cast<device const uint4*>(a.w)
                             + (ulong(tile_g) * ulong(n_sb) + ulong(sb0)) * 210ul;

    PLANAR_CHECK_LANE_PAIR_N8(_lane_ok)
    if (simd_all(_lane_ok)) {
        if (sb0 < sb1) {
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
            const uint q = uint(ix0[0]) >> 2u;
            const uint np = uint(ix0[1]);
            const uint slot = q * 8u + np;
            uint4 sc0 = tile[np], sc1 = tile[np + 8u];
            half2 dp = reinterpret_cast<device const half2*>(tile + 16u)[np];
            uint4 qh_cur = tile[18u + slot];
            uint4 ql_cur = tile[82u + slot];
            for (int sb = sb0; sb < sb1; ++sb) {
                const uint4 sc0_c = sc0, sc1_c = sc1;
                const half2 dp_c = dp;
                const uint4 qh0 = qh_cur;
                uint4 ql_nxt = tile[114u + slot];
                uint4 qh1 = tile[50u + slot];
                Q6N16_DECODE_STEP(sb, 0, 0, ql_cur, qh0, sc0_c.x, sc1_c.x, dp_c.x, dp_c.y);
                ql_cur = tile[146u + slot];
                Q6N16_DECODE_STEP(sb, 1, 1, ql_nxt, qh0, sc0_c.y, sc1_c.y, dp_c.x, dp_c.y);
                ql_nxt = tile[178u + slot];
                Q6N16_DECODE_STEP(sb, 2, 0, ql_cur, qh1, sc0_c.z, sc1_c.z, dp_c.x, dp_c.y);
                tile += 210ul;
                if (sb + 1 < sb1) {
                    sc0 = tile[np];
                    sc1 = tile[np + 8u];
                    dp = reinterpret_cast<device const half2*>(tile + 16u)[np];
                    qh_cur = tile[18u + slot];
                    ql_cur = tile[82u + slot];
                }
                Q6N16_DECODE_STEP(sb, 3, 1, ql_nxt, qh1, sc0_c.w, sc1_c.w, dp_c.x, dp_c.y);
            }
        }
    } else {
        for (int sb = sb0; sb < sb1; ++sb) {
            for (int c = 0; c < 4; ++c) {
                for (uint16_t i = 0; i < rw.get_capacity(); ++i) {
                    if (rw.is_valid_element(i)) {
                        const auto ix = rw.get_multidimensional_index(i);
                        rw[i] = q6_n16_fallback_elem(tile, uint(ix[1]), uint(c * 64 + ix[0]));
                    }
                }
                const int ks = sb * 256 + c * 64;
                auto mA = tX.slice(ks, 0);
                op.run(mA, rw, acc);
                if constexpr (TM32) {
                    auto mA1 = tX1.slice(ks, 0);
                    op.run(mA1, rw, acc1);
                }
            }
            tile += 210ul;
        }
    }

    threadgroup float red[K_SG][TM * TN];
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst_out = static_cast<device float*>(a.y);
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;
    const int tot_el0 = rows0 * TN;
    for (int it = tid; it < tot_el0; it += NTH) {
        const int r = it >> 4;
        const int f = it & 15;
        float sum = red[0][it];
#pragma clang loop unroll(full)
        for (int s = 1; s < K_SG; ++s) sum += red[s][it];
        dst_out[ulong(r) * ulong(a.no) + ulong(n0 + f)] = sum;
    }
    if constexpr (TM32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int rem_rows = max(0, rows - TM);
        const int tot_el1 = rem_rows * TN;
        for (int it = tid; it < tot_el1; it += NTH) {
            const int r = it >> 4;
            const int f = it & 15;
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            dst_out[ulong(TM + r) * ulong(a.no) + ulong(n0 + f)] = sum;
        }
    }
}

// =================================================================================================
// 2. rows == 1 Register-Direct SIMT Q6_K_N16 GEMV (K_SG in {2, 4}, 128..256 B TGSM)
// =================================================================================================

#define Q6N16_M1_ACC_STEP(SB, C, W0A, W0B, W0C, W0D, W1A, W1B, W1C, W1D) \
    do { \
        const ulong _kb4 = ulong(((SB) * 256 + (C) * 64) >> 2) + ulong(q); \
        const float4 _x0 = float4(xr[_kb4 +  0ul]); \
        const float4 _x1 = float4(xr[_kb4 +  4ul]); \
        const float4 _x2 = float4(xr[_kb4 +  8ul]); \
        const float4 _x3 = float4(xr[_kb4 + 12ul]); \
        a0 += dot(float4(W0A), _x0) + dot(float4(W0B), _x1) + dot(float4(W0C), _x2) + dot(float4(W0D), _x3); \
        a1 += dot(float4(W1A), _x0) + dot(float4(W1B), _x1) + dot(float4(W1C), _x2) + dot(float4(W1D), _x3); \
    } while (0)

#define Q6N16_M1_STEP(SB, C, HI, QLU4, QHU4, SC0_W, SC1_W, D0_H, D1_H) \
    do { \
        const float4 _ds0 = float4(as_type<char4>(SC0_W)) * float(D0_H); \
        const float4 _ds1 = float4(as_type<char4>(SC1_W)) * float(D1_H); \
        const float4 _b0  = -32.0f * _ds0; \
        const float4 _b1  = -32.0f * _ds1; \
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
        const float4 _w0a = fma(float4(as_type<uchar4>(_q0a)), _ds0.x, _b0.x); \
        const float4 _w0b = fma(float4(as_type<uchar4>(_q0b)), _ds0.y, _b0.y); \
        const float4 _w0c = fma(float4(as_type<uchar4>(_q0c)), _ds0.z, _b0.z); \
        const float4 _w0d = fma(float4(as_type<uchar4>(_q0d)), _ds0.w, _b0.w); \
        const float4 _w1a = fma(float4(as_type<uchar4>(_q1a)), _ds1.x, _b1.x); \
        const float4 _w1b = fma(float4(as_type<uchar4>(_q1b)), _ds1.y, _b1.y); \
        const float4 _w1c = fma(float4(as_type<uchar4>(_q1c)), _ds1.z, _b1.z); \
        const float4 _w1d = fma(float4(as_type<uchar4>(_q1d)), _ds1.w, _b1.w); \
        Q6N16_M1_ACC_STEP(SB, C, _w0a, _w0b, _w0c, _w0d, _w1a, _w1b, _w1c, _w1d); \
    } while (0)

template <int K_SG>
kernel void poly_a10_q6_k_n16_gemm_m1_t(constant PlanarGemmF16Args& a [[buffer(0)]],
                                        uint tg_x [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    const int tile_g = int(tg_x);
    const int n0 = tile_g * 16;
    if (n0 >= a.no) return;

    const int n_sb = a.ni >> 8;
    const int sb0 = (int(sg) * n_sb) / K_SG;
    const int sb1 = ((int(sg) + 1) * n_sb) / K_SG;

    const uint slot = uint(lane);
    const uint q = slot >> 3u;
    const uint np = slot & 7u;
    device const half4* xr = reinterpret_cast<device const half4*>(a.x);
    device const uint4* tile = reinterpret_cast<device const uint4*>(a.w)
                             + (ulong(tile_g) * ulong(n_sb) + ulong(sb0)) * 210ul;

    float a0 = 0.0f;
    float a1 = 0.0f;
    if (sb0 < sb1) {
        uint4 sc0 = tile[np], sc1 = tile[np + 8u];
        half2 dp = reinterpret_cast<device const half2*>(tile + 16u)[np];
        uint4 qh_cur = tile[18u + slot];
        uint4 ql_cur = tile[82u + slot];
        for (int sb = sb0; sb < sb1; ++sb) {
            const uint4 sc0_c = sc0, sc1_c = sc1;
            const half2 dp_c = dp;
            const uint4 qh0 = qh_cur;
            uint4 ql_nxt = tile[114u + slot];
            uint4 qh1 = tile[50u + slot];
            Q6N16_M1_STEP(sb, 0, 0, ql_cur, qh0, sc0_c.x, sc1_c.x, dp_c.x, dp_c.y);
            ql_cur = tile[146u + slot];
            Q6N16_M1_STEP(sb, 1, 1, ql_nxt, qh0, sc0_c.y, sc1_c.y, dp_c.x, dp_c.y);
            ql_nxt = tile[178u + slot];
            Q6N16_M1_STEP(sb, 2, 0, ql_cur, qh1, sc0_c.z, sc1_c.z, dp_c.x, dp_c.y);
            tile += 210ul;
            if (sb + 1 < sb1) {
                sc0 = tile[np];
                sc1 = tile[np + 8u];
                dp = reinterpret_cast<device const half2*>(tile + 16u)[np];
                qh_cur = tile[18u + slot];
                ql_cur = tile[82u + slot];
            }
            Q6N16_M1_STEP(sb, 3, 1, ql_nxt, qh1, sc0_c.w, sc1_c.w, dp_c.x, dp_c.y);
        }
    }

    a0 += simd_shuffle_xor(a0, 8u);
    a0 += simd_shuffle_xor(a0, 16u);
    a1 += simd_shuffle_xor(a1, 8u);
    a1 += simd_shuffle_xor(a1, 16u);

    threadgroup float red[K_SG][16];
    if (lane < 8u) {
        red[sg][lane] = a0;
        red[sg][lane + 8u] = a1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = uint(sg) * 32u + uint(lane);
    if (tid < 16u) {
        float sum = red[0][tid];
#pragma clang loop unroll(full)
        for (int s = 1; s < K_SG; ++s) sum += red[s][tid];
        static_cast<device float*>(a.y)[ulong(n0) + ulong(tid)] = sum;
    }
}

// =================================================================================================
// 3. Indexed Q6_K_N16 Apple10 NAX GEMM (arbitrary n_sel via row_ids, TM=16 / TM32, TK=64)
// =================================================================================================

template <int K_SG, bool TM32>
kernel void poly_a10_q6_k_n16_gemm_idx_t(constant PlanarGemmF16Args& a [[buffer(0)]],
                                         uint tg_x [[threadgroup_position_in_grid]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 64;
    const int n0 = int(tg_x) * TN;
    if (n0 >= a.no) return;

    const int n_sb = a.ni >> 8;
    const int sb0 = (int(sg) * n_sb) / K_SG;
    const int sb1 = ((int(sg) + 1) * n_sb) / K_SG;

    const int rows = a.rows;
    const int rows0 = TM32 ? TM : rows;
    const int rows1 = TM32 ? max(1, rows - TM) : 1;
    device half* x_ptr = const_cast<device half*>(static_cast<device const half*>(a.x));
    device const uint4* w_u4 = reinterpret_cast<device const uint4*>(a.w);
    device const int* row_ids = static_cast<device const int*>(a.ids);

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        x_ptr, dextents<int32_t, 2>(a.ni, rows0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX1(
        x_ptr + (TM32 ? ulong(TM) * ulong(a.ni) : 0ul), dextents<int32_t, 2>(a.ni, rows1));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    if constexpr (TM32) {
        for (uint16_t i = 0; i < acc1.get_capacity(); ++i) {
            if (acc1.is_valid_element(i)) acc1[i] = 0.0f;
        }
    }

    PLANAR_CHECK_LANE_PAIR_N8(_lane_ok)
    if (simd_all(_lane_ok)) {
        if (sb0 < sb1) {
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
            const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
            const uint q = uint(ix0[0]) >> 2u;
            const int col0 = n0 + int(ix0[1]);
            const int col1 = n0 + int(ix1[1]);
            const int wrow0 = (col0 < a.no) ? row_ids[col0] : -1;
            const int wrow1 = (col1 < a.no) ? row_ids[col1] : -1;
            const bool v0 = (wrow0 >= 0) && (wrow0 < a.no_full);
            const bool v1 = (wrow1 >= 0) && (wrow1 < a.no_full);

            const uint n0_t = v0 ? uint(wrow0 & 15) : 0u;
            const uint n1_t = v1 ? uint(wrow1 & 15) : 0u;
            const uint np0 = n0_t & 7u, side0 = n0_t >> 3u, slot0 = q * 8u + np0;
            const uint np1 = n1_t & 7u, side1 = n1_t >> 3u, slot1 = q * 8u + np1;

            device const uint4* tile0 = v0 ? (w_u4 + (ulong(wrow0 >> 4) * ulong(n_sb) + ulong(sb0)) * 210ul) : w_u4;
            device const uint4* tile1 = v1 ? (w_u4 + (ulong(wrow1 >> 4) * ulong(n_sb) + ulong(sb0)) * 210ul) : w_u4;

            for (int sb = sb0; sb < sb1; ++sb) {
                const uint4 sc0 = v0 ? tile0[n0_t] : uint4(0u);
                const uint4 sc1 = v1 ? tile1[n1_t] : uint4(0u);
                const half2 dp0 = v0 ? reinterpret_cast<device const half2*>(tile0 + 16u)[np0] : half2(0.0h);
                const half2 dp1 = v1 ? reinterpret_cast<device const half2*>(tile1 + 16u)[np1] : half2(0.0h);
                const half d0 = (side0 == 0u) ? dp0.x : dp0.y;
                const half d1 = (side1 == 0u) ? dp1.x : dp1.y;

                const uint4 qh0_a = v0 ? tile0[18u + slot0] : uint4(0u);
                const uint4 qh1_a = v1 ? tile1[18u + slot1] : uint4(0u);
                const uint2 qh0_0 = (side0 == 0u) ? qh0_a.xy : qh0_a.zw;
                const uint2 qh1_0 = (side1 == 0u) ? qh1_a.xy : qh1_a.zw;

                const uint4 qh0_b = v0 ? tile0[50u + slot0] : uint4(0u);
                const uint4 qh1_b = v1 ? tile1[50u + slot1] : uint4(0u);
                const uint2 qh0_1 = (side0 == 0u) ? qh0_b.xy : qh0_b.zw;
                const uint2 qh1_1 = (side1 == 0u) ? qh1_b.xy : qh1_b.zw;

#define Q6N16_IDX_RUN(C, HI, QH0, QH1, SC0W, SC1W) \
                do { \
                    const uint4 _ql0 = v0 ? tile0[82u + 32u * uint(C) + slot0] : uint4(0u); \
                    const uint4 _ql1 = v1 ? tile1[82u + 32u * uint(C) + slot1] : uint4(0u); \
                    const uint2 _ql0_2 = (side0 == 0u) ? _ql0.xy : _ql0.zw; \
                    const uint2 _ql1_2 = (side1 == 0u) ? _ql1.xy : _ql1.zw; \
                    half4 _w0a, _w0b, _w0c, _w0d, _w1a, _w1b, _w1c, _w1d; \
                    q6_n16_decode_row_chunk<HI>(_ql0_2, QH0, SC0W, d0, _w0a, _w0b, _w0c, _w0d); \
                    q6_n16_decode_row_chunk<HI>(_ql1_2, QH1, SC1W, d1, _w1a, _w1b, _w1c, _w1d); \
                    Q6N16_RW_STORE(_w0a, _w0b, _w0c, _w0d, _w1a, _w1b, _w1c, _w1d) \
                    const int _ks = sb * 256 + (C) * 64; \
                    auto _mA = tX.slice(_ks, 0); \
                    op.run(_mA, rw, acc); \
                    if constexpr (TM32) { \
                        auto _mA1 = tX1.slice(_ks, 0); \
                        op.run(_mA1, rw, acc1); \
                    } \
                } while (0)

                Q6N16_IDX_RUN(0, 0, qh0_0, qh1_0, sc0.x, sc1.x);
                Q6N16_IDX_RUN(1, 1, qh0_0, qh1_0, sc0.y, sc1.y);
                Q6N16_IDX_RUN(2, 0, qh0_1, qh1_1, sc0.z, sc1.z);
                Q6N16_IDX_RUN(3, 1, qh0_1, qh1_1, sc0.w, sc1.w);
#undef Q6N16_IDX_RUN

                tile0 += 210ul;
                tile1 += 210ul;
            }
        }
    } else {
        for (int sb = sb0; sb < sb1; ++sb) {
            for (int c = 0; c < 4; ++c) {
                for (uint16_t i = 0; i < rw.get_capacity(); ++i) {
                    if (rw.is_valid_element(i)) {
                        const auto ix = rw.get_multidimensional_index(i);
                        const int col = n0 + int(ix[1]);
                        const int wrow = (col < a.no) ? row_ids[col] : -1;
                        half val = 0.0h;
                        if (wrow >= 0 && wrow < a.no_full) {
                            device const uint4* t = w_u4 + (ulong(wrow >> 4) * ulong(n_sb) + ulong(sb)) * 210ul;
                            val = q6_n16_fallback_elem(t, uint(wrow & 15), uint(c * 64 + ix[0]));
                        }
                        rw[i] = val;
                    }
                }
                const int ks = sb * 256 + c * 64;
                auto mA = tX.slice(ks, 0);
                op.run(mA, rw, acc);
                if constexpr (TM32) {
                    auto mA1 = tX1.slice(ks, 0);
                    op.run(mA1, rw, acc1);
                }
            }
        }
    }

    threadgroup float red[K_SG][TM * TN];
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst_out = static_cast<device float*>(a.y);
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;
    const int tot_el0 = rows0 * TN;
    for (int it = tid; it < tot_el0; it += NTH) {
        const int r = it >> 4;
        const int f = it & 15;
        if (n0 + f < a.no) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            dst_out[ulong(r) * ulong(a.no) + ulong(n0 + f)] = sum;
        }
    }
    if constexpr (TM32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int rem_rows = max(0, rows - TM);
        const int tot_el1 = rem_rows * TN;
        for (int it = tid; it < tot_el1; it += NTH) {
            const int r = it >> 4;
            const int f = it & 15;
            if (n0 + f < a.no) {
                float sum = red[0][it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) sum += red[s][it];
                dst_out[ulong(TM + r) * ulong(a.no) + ulong(n0 + f)] = sum;
            }
        }
    }
}

template [[host_name("poly_a10_q6_k_n16_gemm_k2")]]          kernel decltype(poly_a10_q6_k_n16_gemm_t<2, false>)     poly_a10_q6_k_n16_gemm_t<2, false>;
template [[host_name("poly_a10_q6_k_n16_gemm_k4")]]          kernel decltype(poly_a10_q6_k_n16_gemm_t<4, false>)     poly_a10_q6_k_n16_gemm_t<4, false>;
template [[host_name("poly_a10_q6_k_n16_gemm_tm32_k2")]]     kernel decltype(poly_a10_q6_k_n16_gemm_t<2, true>)      poly_a10_q6_k_n16_gemm_t<2, true>;
template [[host_name("poly_a10_q6_k_n16_gemm_tm32_k4")]]     kernel decltype(poly_a10_q6_k_n16_gemm_t<4, true>)      poly_a10_q6_k_n16_gemm_t<4, true>;
template [[host_name("poly_a10_q6_k_n16_gemm_m1_k2")]]       kernel decltype(poly_a10_q6_k_n16_gemm_m1_t<2>)         poly_a10_q6_k_n16_gemm_m1_t<2>;
template [[host_name("poly_a10_q6_k_n16_gemm_m1_k4")]]       kernel decltype(poly_a10_q6_k_n16_gemm_m1_t<4>)         poly_a10_q6_k_n16_gemm_m1_t<4>;
template [[host_name("poly_a10_q6_k_n16_gemm_idx_k2")]]      kernel decltype(poly_a10_q6_k_n16_gemm_idx_t<2, false>) poly_a10_q6_k_n16_gemm_idx_t<2, false>;
template [[host_name("poly_a10_q6_k_n16_gemm_idx_k4")]]      kernel decltype(poly_a10_q6_k_n16_gemm_idx_t<4, false>) poly_a10_q6_k_n16_gemm_idx_t<4, false>;
template [[host_name("poly_a10_q6_k_n16_gemm_tm32_idx_k2")]] kernel decltype(poly_a10_q6_k_n16_gemm_idx_t<2, true>)  poly_a10_q6_k_n16_gemm_idx_t<2, true>;
template [[host_name("poly_a10_q6_k_n16_gemm_tm32_idx_k4")]] kernel decltype(poly_a10_q6_k_n16_gemm_idx_t<4, true>)  poly_a10_q6_k_n16_gemm_idx_t<4, true>;
