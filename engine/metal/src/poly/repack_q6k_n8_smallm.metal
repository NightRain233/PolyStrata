// engine/metal/src/poly/repack_q6k_n8_smallm.metal - Apple10 Metal 4 TileQ6K_N8 Small-M (M=1..8) Fast Path:
//  - poly_a10_q6_k_n8_simt_m1: 4-SG (128 th, 32 cols/TG, 0 TGSM, 0 barrier) FP32-accumulated SIMT for rows == 1
//  - poly_a10_q6_k_n8_simt_m2: 4-SG (128 th, 32 cols/TG, 0 TGSM, 0 barrier) FP32-accumulated SIMT for rows == 2
//  - poly_a10_q6_k_n8_tm8_k2:  2-SG (64 th, 16 cols/TG) TM=8, TN=16, TK=32 NAX for rows == 3..4 (or nb < 4)
//  - poly_a10_q6_k_n8_tm8_k4:  4-SG (128 th, 16 cols/TG) TM=8, TN=16, TK=32 NAX for rows == 5..8 (nb >= 4)
// Compiled lazily into "poly_repack_q6k_n8_smallm" with fast_math=false ONLY when enabled (0 compile cost when OFF).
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

static inline void rpk_q6_row_setup(device const uchar* base, int row, int no_full, int nb, int sb0,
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

template <int QD>
static inline uint rpk_q6_hbit(uint qh) {
    if constexpr (QD == 0)      return (qh << 4u) & 0x30303030u;
    else if constexpr (QD == 1) return (qh << 2u) & 0x30303030u;
    else if constexpr (QD == 2) return qh & 0x30303030u;
    else                        return (qh >> 2u) & 0x30303030u;
}

template <int QD>
static inline void rpk_decode_q6_pair_h(uint qla, uint qlb, uint qha, uint qhb,
                                        float dsa, float dsb,
                                        thread half4& wa, thread half4& wb) {
    constexpr bool HI = (QD >= 2);
    const uint qa = (HI ? ((qla >> 4u) & 0x0F0F0F0Fu) : (qla & 0x0F0F0F0Fu)) | rpk_q6_hbit<QD>(qha);
    const uint qb = (HI ? ((qlb >> 4u) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu)) | rpk_q6_hbit<QD>(qhb);
    wa = half4((float4(as_type<uchar4>(qa)) - 32.0f) * dsa);
    wb = half4((float4(as_type<uchar4>(qb)) - 32.0f) * dsb);
}

// 1. TM=8 NAX matmul2d<8, 16, 32> on exact TileQ6K_N8 layout (for rows <= 8, sk == 1)
template <int K_SG>
kernel void poly_a10_q6_k_n8_tm8_t(constant PlanarGemmF16Args& a [[buffer(0)]],
                                   uint3 tg [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 8;
    constexpr int TN = 16;
    constexpr int TK = 32;
    const int n0 = int(tg.x) * TN;
    if (n0 >= a.no) return;

    device const uchar* w_base = static_cast<device const uchar*>(a.w);
    const int rows = a.rows;
    const int nb = a.ni >> 8;
    const int sb_start = (int(sg) * nb) / K_SG;
    const int sb_end   = ((int(sg) + 1) * nb) / K_SG;

    device half* x_ptr = const_cast<device half*>(static_cast<device const half*>(a.x));
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(x_ptr, dextents<int32_t, 2>(a.ni, rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    bool lane_ok = (rw.get_capacity() == 16);
    if (lane_ok) {
        for (uint16_t g = 0; g < 4 && lane_ok; ++g) {
            const auto b = rw.get_multidimensional_index(uint16_t(g * 4));
            lane_ok = ((b[0] & 3) == 0);
            for (uint16_t s = 1; s < 4 && lane_ok; ++s) {
                const auto e = rw.get_multidimensional_index(uint16_t(g * 4 + s));
                lane_ok = (e[0] == b[0] + int(s)) && (e[1] == b[1]);
            }
        }
    }
    if (lane_ok) {
        const auto i0 = rw.get_multidimensional_index(uint16_t(0));
        const auto i1 = rw.get_multidimensional_index(uint16_t(4));
        const auto i2 = rw.get_multidimensional_index(uint16_t(8));
        const auto i3 = rw.get_multidimensional_index(uint16_t(12));
        lane_ok = (i0[0] >= 0 && i0[0] < 16) && (i1[0] >= 0 && i1[0] < 16) &&
                  (i0[1] >= 0 && i0[1] < 16) && (i1[1] >= 0 && i1[1] < 16) &&
                  (i2[0] == i0[0] + 16 && i2[1] == i0[1]) &&
                  (i3[0] == i1[0] + 16 && i3[1] == i1[1]);
    }

    if (simd_all(lane_ok)) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int raw_wrow0 = n0 + ix0[1];
        const int raw_wrow1 = n0 + ix1[1];
        const uint q0 = uint(ix0[0]) >> 2u;
        const uint q1 = uint(ix1[0]) >> 2u;
        const int full_rows = a.no & ~7;

#define SMALLM_Q6_STEP(N6, QD, QL0A, QL0B, QH0A, QH0B, QL1A, QL1B, QH1A, QH1B, DS0A, DS0B, DS1A, DS1B) { \
            half4 w0a, w0b, w1a, w1b; \
            rpk_decode_q6_pair_h<QD>(QL0A, QL0B, QH0A, QH0B, DS0A, DS0B, w0a, w0b); \
            rpk_decode_q6_pair_h<QD>(QL1A, QL1B, QH1A, QH1B, DS1A, DS1B, w1a, w1b); \
            rw[ 0] = w0a.x; rw[ 1] = w0a.y; rw[ 2] = w0a.z; rw[ 3] = w0a.w; \
            rw[ 8] = w0b.x; rw[ 9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
            rw[ 4] = w1a.x; rw[ 5] = w1a.y; rw[ 6] = w1a.z; rw[ 7] = w1a.w; \
            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
            auto mA = tX.slice((sb << 8) + ((N6) << 7) + ((QD) << 5), 0); \
            op.run(mA, rw, acc); \
        }

        if (n0 + TN <= full_rows) {
            const int wrow0 = min(raw_wrow0, a.no - 1);
            const int wrow1 = min(raw_wrow1, a.no - 1);
            const uint tr0 = uint(wrow0 & 7);
            const uint tr1 = uint(wrow1 & 7);
            device const uchar* tile0 = w_base + (ulong(wrow0 >> 3) * ulong(nb) + ulong(sb_start)) * 1680ul;
            device const uchar* tile1 = w_base + (ulong(wrow1 >> 3) * ulong(nb) + ulong(sb_start)) * 1680ul;

            for (int sb = sb_start; sb < sb_end; ++sb) {
                const float d0_f = float(*reinterpret_cast<device const half*>(tile0 + 1664ul + ulong(tr0) * 2ul));
                const float d1_f = float(*reinterpret_cast<device const half*>(tile1 + 1664ul + ulong(tr1) * 2ul));
                device const uint4* body0 = reinterpret_cast<device const uint4*>(tile0 + ulong(tr0) * 208ul);
                device const uint4* body1 = reinterpret_cast<device const uint4*>(tile1 + ulong(tr1) * 208ul);
                const uint4 sc0 = body0[12], sc1 = body1[12];
                const uint4 qh0 = body0[8u + q0], qh1 = body1[8u + q1];
                {
                    const uint4 ql0 = body0[q0], ql1 = body1[q1];
                    const float4 ds0_lo = float4(as_type<char4>(sc0.x)) * d0_f;
                    const float4 ds0_hi = float4(as_type<char4>(sc0.y)) * d0_f;
                    const float4 ds1_lo = float4(as_type<char4>(sc1.x)) * d1_f;
                    const float4 ds1_hi = float4(as_type<char4>(sc1.y)) * d1_f;
                    SMALLM_Q6_STEP(0, 0, ql0.x, ql0.y, qh0.x, qh0.y, ql1.x, ql1.y, qh1.x, qh1.y, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y)
                    SMALLM_Q6_STEP(0, 1, ql0.z, ql0.w, qh0.x, qh0.y, ql1.z, ql1.w, qh1.x, qh1.y, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w)
                    SMALLM_Q6_STEP(0, 2, ql0.x, ql0.y, qh0.x, qh0.y, ql1.x, ql1.y, qh1.x, qh1.y, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y)
                    SMALLM_Q6_STEP(0, 3, ql0.z, ql0.w, qh0.x, qh0.y, ql1.z, ql1.w, qh1.x, qh1.y, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w)
                }
                {
                    const uint4 ql0 = body0[4u + q0], ql1 = body1[4u + q1];
                    const float4 ds0_lo = float4(as_type<char4>(sc0.z)) * d0_f;
                    const float4 ds0_hi = float4(as_type<char4>(sc0.w)) * d0_f;
                    const float4 ds1_lo = float4(as_type<char4>(sc1.z)) * d1_f;
                    const float4 ds1_hi = float4(as_type<char4>(sc1.w)) * d1_f;
                    SMALLM_Q6_STEP(1, 0, ql0.x, ql0.y, qh0.z, qh0.w, ql1.x, ql1.y, qh1.z, qh1.w, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y)
                    SMALLM_Q6_STEP(1, 1, ql0.z, ql0.w, qh0.z, qh0.w, ql1.z, ql1.w, qh1.z, qh1.w, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w)
                    SMALLM_Q6_STEP(1, 2, ql0.x, ql0.y, qh0.z, qh0.w, ql1.x, ql1.y, qh1.z, qh1.w, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y)
                    SMALLM_Q6_STEP(1, 3, ql0.z, ql0.w, qh0.z, qh0.w, ql1.z, ql1.w, qh1.z, qh1.w, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w)
                }
                tile0 += 1680ul;
                tile1 += 1680ul;
            }
        } else {
            // Tail-safe path covering both no % 16 == 8 and 0-byte-overhead partial stripes (no % 8 != 0).
            const bool v0 = (raw_wrow0 < a.no);
            const bool v1 = (raw_wrow1 < a.no);
            const int wrow0 = min(raw_wrow0, a.no - 1);
            const int wrow1 = min(raw_wrow1, a.no - 1);
            device const uchar* b0_ptr = w_base;
            device const uchar* d0_ptr = w_base;
            ulong b0_step = 0ul, d0_step = 0ul;
            if (v0) rpk_q6_row_setup(w_base, wrow0, a.no, nb, sb_start, b0_ptr, b0_step, d0_ptr, d0_step);

            device const uchar* b1_ptr = w_base;
            device const uchar* d1_ptr = w_base;
            ulong b1_step = 0ul, d1_step = 0ul;
            if (v1) rpk_q6_row_setup(w_base, wrow1, a.no, nb, sb_start, b1_ptr, b1_step, d1_ptr, d1_step);

            for (int sb = sb_start; sb < sb_end; ++sb) {
                const float d0_f = v0 ? float(*reinterpret_cast<device const half*>(d0_ptr)) : 0.0f;
                const float d1_f = v1 ? float(*reinterpret_cast<device const half*>(d1_ptr)) : 0.0f;
                device const uint4* body0 = reinterpret_cast<device const uint4*>(b0_ptr);
                device const uint4* body1 = reinterpret_cast<device const uint4*>(b1_ptr);
                const uint4 sc0 = v0 ? body0[12] : uint4(0u);
                const uint4 sc1 = v1 ? body1[12] : uint4(0u);
                const uint4 qh0 = v0 ? body0[8u + q0] : uint4(0u);
                const uint4 qh1 = v1 ? body1[8u + q1] : uint4(0u);
                {
                    const uint4 ql0 = v0 ? body0[q0] : uint4(0u);
                    const uint4 ql1 = v1 ? body1[q1] : uint4(0u);
                    const float4 ds0_lo = float4(as_type<char4>(sc0.x)) * d0_f;
                    const float4 ds0_hi = float4(as_type<char4>(sc0.y)) * d0_f;
                    const float4 ds1_lo = float4(as_type<char4>(sc1.x)) * d1_f;
                    const float4 ds1_hi = float4(as_type<char4>(sc1.y)) * d1_f;
                    SMALLM_Q6_STEP(0, 0, ql0.x, ql0.y, qh0.x, qh0.y, ql1.x, ql1.y, qh1.x, qh1.y, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y)
                    SMALLM_Q6_STEP(0, 1, ql0.z, ql0.w, qh0.x, qh0.y, ql1.z, ql1.w, qh1.x, qh1.y, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w)
                    SMALLM_Q6_STEP(0, 2, ql0.x, ql0.y, qh0.x, qh0.y, ql1.x, ql1.y, qh1.x, qh1.y, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y)
                    SMALLM_Q6_STEP(0, 3, ql0.z, ql0.w, qh0.x, qh0.y, ql1.z, ql1.w, qh1.x, qh1.y, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w)
                }
                {
                    const uint4 ql0 = v0 ? body0[4u + q0] : uint4(0u);
                    const uint4 ql1 = v1 ? body1[4u + q1] : uint4(0u);
                    const float4 ds0_lo = float4(as_type<char4>(sc0.z)) * d0_f;
                    const float4 ds0_hi = float4(as_type<char4>(sc0.w)) * d0_f;
                    const float4 ds1_lo = float4(as_type<char4>(sc1.z)) * d1_f;
                    const float4 ds1_hi = float4(as_type<char4>(sc1.w)) * d1_f;
                    SMALLM_Q6_STEP(1, 0, ql0.x, ql0.y, qh0.z, qh0.w, ql1.x, ql1.y, qh1.z, qh1.w, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y)
                    SMALLM_Q6_STEP(1, 1, ql0.z, ql0.w, qh0.z, qh0.w, ql1.z, ql1.w, qh1.z, qh1.w, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w)
                    SMALLM_Q6_STEP(1, 2, ql0.x, ql0.y, qh0.z, qh0.w, ql1.x, ql1.y, qh1.z, qh1.w, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y)
                    SMALLM_Q6_STEP(1, 3, ql0.z, ql0.w, qh0.z, qh0.w, ql1.z, ql1.w, qh1.z, qh1.w, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w)
                }
                b0_ptr += b0_step;
                d0_ptr += d0_step;
                b1_ptr += b1_step;
                d1_ptr += d1_step;
            }
        }
#undef SMALLM_Q6_STEP
    } else {
        // Generic layout-agnostic fallback preserving full tail bounds safety (including no % 8 != 0).
        const uint16_t cap = rw.get_capacity();
        for (int sb = sb_start; sb < sb_end; ++sb) {
            for (int n6 = 0; n6 < 2; ++n6) {
                for (int qd = 0; qd < 4; ++qd) {
                    const int k0 = (sb << 8) + (n6 << 7) + (qd << 5);
                    for (uint16_t i = 0; i < cap; ++i) {
                        if (!rw.is_valid_element(i)) continue;
                        const auto ix = rw.get_multidimensional_index(i);
                        const int col = n0 + ix[1];
                        half val = half(0.0h);
                        if (col >= 0 && col < a.no) {
                            device const uchar* bp = nullptr;
                            device const uchar* dp = nullptr;
                            ulong bs = 0ul, ds_step = 0ul;
                            rpk_q6_row_setup(w_base, col, a.no, nb, sb, bp, bs, dp, ds_step);
                            device const uint4* body = reinterpret_cast<device const uint4*>(bp);
                            const float d_f = float(*reinterpret_cast<device const half*>(dp));
                            const uint k32 = uint(ix[0]);
                            const uint is16 = k32 >> 4u;
                            const uint l16 = k32 & 15u;
                            const uint q = l16 >> 2u;
                            const uint b = l16 & 3u;
                            const uint4 ql = body[4u * uint(n6) + q];
                            const uint4 qhp = body[8u + q];
                            const uint4 sc = body[12];
                            const uint qlw = (qd & 1) ? ((is16 == 0u) ? ql.z : ql.w)
                                                      : ((is16 == 0u) ? ql.x : ql.y);
                            const uint qhw = n6 ? ((is16 == 0u) ? qhp.z : qhp.w)
                                                : ((is16 == 0u) ? qhp.x : qhp.y);
                            const char4 sc4 = as_type<char4>(
                                n6 ? ((qd >= 2) ? sc.w : sc.z) : ((qd >= 2) ? sc.y : sc.x));
                            const char sc_val = (qd & 1) ? ((is16 == 0u) ? sc4.z : sc4.w)
                                                         : ((is16 == 0u) ? sc4.x : sc4.y);
                            const float ds = float(sc_val) * d_f;
                            const uint sl = (qd >= 2) ? 4u : 0u;
                            const uint shh = uint(2 * qd);
                            const uint ql4 = ((qlw >> (8u * b)) >> sl) & 0xFu;
                            const uint qh2 = ((qhw >> (8u * b)) >> shh) & 0x3u;
                            val = half((float(ql4 | (qh2 << 4u)) - 32.0f) * ds);
                        }
                        rw[i] = val;
                    }
                    auto mA = tX.slice(k0, 0);
                    op.run(mA, rw, acc);
                }
            }
        }
    }

    threadgroup float red[K_SG][TM * TN];
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst_out = static_cast<device float*>(a.y);
    const int tid = int(sg) * 32 + int(lane);
    const int tot_el = rows * TN;
    for (int it = tid; it < tot_el; it += K_SG * 32) {
        const int r = it >> 4;
        const int f = it & 15;
        if (n0 + f < a.no) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            dst_out[ulong(r) * ulong(a.no) + ulong(n0 + f)] = sum;
        }
    }
}

// 2. Register-direct 0-TGSM 0-barrier SIMT on exact TileQ6K_N8 layout (for rows == 1..2, sk == 1)
// 4 SGs/TG = 32 outputs/TG (1 SG handles 1 8-row stripe, 4 lanes per output row across q=0..3)
template <int M_ROWS>
kernel void poly_a10_q6_k_n8_simt_t(constant PlanarGemmF16Args& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    const int stripe = int(tg.x) * 4 + int(sg);
    const int row0 = stripe * 8;
    if (row0 >= a.no) return;

    const uint tr = uint(lane) & 7u;
    const uint q  = uint(lane) >> 3u;
    const int nb  = a.ni >> 8;
    const ulong ni4 = ulong(a.ni >> 2);

    device const uchar* w_base = static_cast<device const uchar*>(a.w);
    device const half4* x_base = reinterpret_cast<device const half4*>(a.x);

    float acc[M_ROWS];
#pragma clang loop unroll(full)
    for (int r = 0; r < M_ROWS; ++r) acc[r] = 0.0f;

#define SIMT_Q6_PAIR(N6, QD, QLA, QLB, QHA, QHB, DSA, DSB) { \
        half4 _wa, _wb; \
        rpk_decode_q6_pair_h<QD>(QLA, QLB, QHA, QHB, DSA, DSB, _wa, _wb); \
        const float4 _fa = float4(_wa), _fb = float4(_wb); \
        const ulong _k0 = ulong((sb << 8) + ((N6) << 7) + ((QD) << 5)) >> 2; \
        const ulong _ka = _k0 + ulong(q); \
        const ulong _kb = _ka + 4ul; \
        _Pragma("clang loop unroll(full)") \
        for (int _r = 0; _r < M_ROWS; ++_r) { \
            const ulong _ro = ulong(_r) * ni4; \
            acc[_r] += dot(_fa, float4(x_base[_ro + _ka])) + dot(_fb, float4(x_base[_ro + _kb])); \
        } \
    }

    const int full_rows = a.no & ~7;
    if (row0 + 8 <= full_rows) {
        device const uchar* tile = w_base + ulong(stripe) * ulong(nb) * 1680ul;
        for (int sb = 0; sb < nb; ++sb) {
            const float d_f = float(*reinterpret_cast<device const half*>(tile + 1664ul + ulong(tr) * 2ul));
            device const uint4* body = reinterpret_cast<device const uint4*>(tile + ulong(tr) * 208ul);
            const uint4 sc = body[12];
            const uint4 qh = body[8u + q];
            {
                const uint4 ql = body[q];
                const float4 dslo = float4(as_type<char4>(sc.x)) * d_f;
                const float4 dshi = float4(as_type<char4>(sc.y)) * d_f;
                SIMT_Q6_PAIR(0, 0, ql.x, ql.y, qh.x, qh.y, dslo.x, dslo.y)
                SIMT_Q6_PAIR(0, 1, ql.z, ql.w, qh.x, qh.y, dslo.z, dslo.w)
                SIMT_Q6_PAIR(0, 2, ql.x, ql.y, qh.x, qh.y, dshi.x, dshi.y)
                SIMT_Q6_PAIR(0, 3, ql.z, ql.w, qh.x, qh.y, dshi.z, dshi.w)
            }
            {
                const uint4 ql = body[4u + q];
                const float4 dslo = float4(as_type<char4>(sc.z)) * d_f;
                const float4 dshi = float4(as_type<char4>(sc.w)) * d_f;
                SIMT_Q6_PAIR(1, 0, ql.x, ql.y, qh.z, qh.w, dslo.x, dslo.y)
                SIMT_Q6_PAIR(1, 1, ql.z, ql.w, qh.z, qh.w, dslo.z, dslo.w)
                SIMT_Q6_PAIR(1, 2, ql.x, ql.y, qh.z, qh.w, dshi.x, dshi.y)
                SIMT_Q6_PAIR(1, 3, ql.z, ql.w, qh.z, qh.w, dshi.z, dshi.w)
            }
            tile += 1680ul;
        }
    } else {
        const int row = row0 + int(tr);
        if (row < a.no) {
            device const uchar* b_ptr = w_base;
            device const uchar* d_ptr = w_base;
            ulong b_step = 0ul, d_step = 0ul;
            rpk_q6_row_setup(w_base, row, a.no, nb, 0, b_ptr, b_step, d_ptr, d_step);
            for (int sb = 0; sb < nb; ++sb) {
                const float d_f = float(*reinterpret_cast<device const half*>(d_ptr));
                device const uint4* body = reinterpret_cast<device const uint4*>(b_ptr);
                const uint4 sc = body[12];
                const uint4 qh = body[8u + q];
                {
                    const uint4 ql = body[q];
                    const float4 dslo = float4(as_type<char4>(sc.x)) * d_f;
                    const float4 dshi = float4(as_type<char4>(sc.y)) * d_f;
                    SIMT_Q6_PAIR(0, 0, ql.x, ql.y, qh.x, qh.y, dslo.x, dslo.y)
                    SIMT_Q6_PAIR(0, 1, ql.z, ql.w, qh.x, qh.y, dslo.z, dslo.w)
                    SIMT_Q6_PAIR(0, 2, ql.x, ql.y, qh.x, qh.y, dshi.x, dshi.y)
                    SIMT_Q6_PAIR(0, 3, ql.z, ql.w, qh.x, qh.y, dshi.z, dshi.w)
                }
                {
                    const uint4 ql = body[4u + q];
                    const float4 dslo = float4(as_type<char4>(sc.z)) * d_f;
                    const float4 dshi = float4(as_type<char4>(sc.w)) * d_f;
                    SIMT_Q6_PAIR(1, 0, ql.x, ql.y, qh.z, qh.w, dslo.x, dslo.y)
                    SIMT_Q6_PAIR(1, 1, ql.z, ql.w, qh.z, qh.w, dslo.z, dslo.w)
                    SIMT_Q6_PAIR(1, 2, ql.x, ql.y, qh.z, qh.w, dshi.x, dshi.y)
                    SIMT_Q6_PAIR(1, 3, ql.z, ql.w, qh.z, qh.w, dshi.z, dshi.w)
                }
                b_ptr += b_step;
                d_ptr += d_step;
            }
        }
    }
#undef SIMT_Q6_PAIR

    device float* y = static_cast<device float*>(a.y);
#pragma clang loop unroll(full)
    for (int r = 0; r < M_ROWS; ++r) {
        acc[r] += simd_shuffle_xor(acc[r], 8u);
        acc[r] += simd_shuffle_xor(acc[r], 16u);
        if (lane < 8u && row0 + int(tr) < a.no) {
            y[ulong(r) * ulong(a.no) + ulong(row0 + int(tr))] = acc[r];
        }
    }
}

template [[host_name("poly_a10_q6_k_n8_simt_m1")]]
kernel decltype(poly_a10_q6_k_n8_simt_t<1>) poly_a10_q6_k_n8_simt_t<1>;
template [[host_name("poly_a10_q6_k_n8_simt_m2")]]
kernel decltype(poly_a10_q6_k_n8_simt_t<2>) poly_a10_q6_k_n8_simt_t<2>;
template [[host_name("poly_a10_q6_k_n8_tm8_k2")]]
kernel decltype(poly_a10_q6_k_n8_tm8_t<2>) poly_a10_q6_k_n8_tm8_t<2>;
template [[host_name("poly_a10_q6_k_n8_tm8_k4")]]
kernel decltype(poly_a10_q6_k_n8_tm8_t<4>) poly_a10_q6_k_n8_tm8_t<4>;
