// metal/src/poly/qwen4_a10_midbatch_dense_r48.metal - Opt-in Apple10 Ultra mid-batch
// TileQ8_0_K8 D1_1x48 pure-lossless FP16 dense GEMM kernels for rows in [33, 48]
// (STRATA_METAL_PLANAR_MOE_N16=2|midbatch):
//  1) poly_a10_b64_1x48_k64_sg1: TM=48, TN=16, TK=64, K_SG=1 (32 threads, 0 B TGSM, wide sum_no > 2048)
//  2) poly_a10_b64_1x48_k8:      TM=48, TN=16, TK=32, K_SG=8 (256 threads, 24 KiB TGSM, narrow sum_no <= 2048)
// Compiled lazily into its own library ONLY when STRATA_METAL_PLANAR_MOE_N16=2|midbatch
// on apple10-ultra-96g+ (0 compile cost when OFF).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct DenseA10B64Args {
    device const void* w[8];
    device float* y[8];
    device half* x_h;
    ulong row_bytes;
    uint no[8];
    uint tile_off[9];
    int ni;
    int rows;
    int count;
};
static_assert(sizeof(DenseA10B64Args) == 224, "DenseA10B64Args size mismatch");
static_assert(sizeof(DenseA10B64Args) <= 512, "DenseA10B64Args exceeds 512B limit");

static inline half d48_q8_k8_elem(device const uchar* w_base, ulong row_bytes,
                                  int cur_no, int n_col, int k_abs) {
    if (n_col >= cur_no) return 0.0h;
    const int blk = k_abs >> 5;
    const int sb = blk >> 3;
    const uint p = uint(blk & 7) >> 1u;
    const uint odd = uint(blk) & 1u;
    const uint hi16 = uint(k_abs >> 4) & 1u;
    const uint q = uint(k_abs & 15) >> 2u;
    const uint bi = uint(k_abs & 3);
    device const uint4* tile = reinterpret_cast<device const uint4*>(
        w_base + ulong(n_col) * row_bytes + ulong(sb) * 272ul);
    const uint4 u = tile[4u * p + q];
    const uint word = odd ? (hi16 ? u.w : u.z) : (hi16 ? u.y : u.x);
    return half(as_type<char4>(word)[bi]) * reinterpret_cast<device const half*>(tile + 16)[blk & 7];
}

#define D48_MAT_SELECT(TN_VAL, TILE_M_VAL) \
    int j = 0; \
    int n0 = int(tg.x) * (TN_VAL); \
    if (a.count > 1) { \
        for (; j + 1 < a.count && tg.x >= a.tile_off[j + 1]; ++j) {} \
        n0 = int(tg.x - a.tile_off[j]) * (TN_VAL); \
    } \
    const int cur_no = int(a.no[j]); \
    if (n0 >= cur_no) return; \
    const int r0 = int(tg.z) * (TILE_M_VAL); \
    const int rows_rem = a.rows - r0; \
    if (rows_rem <= 0) return;

#define D48_MK_ACC(OP, MA_REF, RW) \
    (OP).template get_destination_cooperative_tensor< \
        __tensor_ops_detail::__remove_addrspace_t<decltype((MA_REF))>, \
        __tensor_ops_detail::__remove_addrspace_t<decltype((RW))>, float>()

#define D48_Q8_LD(P_ABS, U0, U1, D0, D1) \
    { \
        const int _sb = (P_ABS) >> 2; \
        const uint _p = uint((P_ABS) & 3); \
        device const uint4* _t0 = reinterpret_cast<device const uint4*>(wrow0 + ulong(_sb) * 272ul); \
        device const uint4* _t1 = reinterpret_cast<device const uint4*>(wrow1 + ulong(_sb) * 272ul); \
        if constexpr (kFast) { \
            (U0) = _t0[4u * _p + q0]; \
            (U1) = _t1[4u * _p + q1]; \
            (D0) = reinterpret_cast<device const half2*>(_t0 + 16)[_p]; \
            (D1) = reinterpret_cast<device const half2*>(_t1 + 16)[_p]; \
        } else { \
            if (v0) { \
                (U0) = _t0[4u * _p + q0]; \
                (D0) = reinterpret_cast<device const half2*>(_t0 + 16)[_p]; \
            } \
            if (v1) { \
                (U1) = _t1[4u * _p + q1]; \
                (D1) = reinterpret_cast<device const half2*>(_t1 + 16)[_p]; \
            } \
        } \
    }

#define D48_FALLBACK_LOOP(TK_VAL, RUN_MACRO) \
    for (int k0 = k_start; k0 < k_end; k0 += (TK_VAL)) { \
        for (uint16_t i = 0; i < rw_cap; ++i) { \
            if (rw.is_valid_element(i)) { \
                const auto ix = rw.get_multidimensional_index(i); \
                rw[i] = d48_q8_k8_elem(w_base, a.row_bytes, cur_no, n0 + int(ix[1]), k0 + int(ix[0])); \
            } \
        } \
        RUN_MACRO(k0) \
    }

#define D48_TK32_PIPE(FAST_FULL, RUN_MACRO) \
    { \
        constexpr bool kFast = (FAST_FULL); \
        if (p_start < p_end) { \
            uint4 u0 = uint4(0u), u1 = uint4(0u); \
            half2 d0 = half2(0.0h), d1 = half2(0.0h); \
            D48_Q8_LD(p_start, u0, u1, d0, d1) \
            for (int p_abs = p_start; p_abs < p_end; ++p_abs) { \
                uint4 u0_n = uint4(0u), u1_n = uint4(0u); \
                half2 d0_n = half2(0.0h), d1_n = half2(0.0h); \
                if (p_abs + 1 < p_end) { D48_Q8_LD(p_abs + 1, u0_n, u1_n, d0_n, d1_n) } \
                { \
                    const half4 w0a = half4(as_type<char4>(u0.x)) * d0.x; \
                    const half4 w0b = half4(as_type<char4>(u0.y)) * d0.x; \
                    const half4 w1a = half4(as_type<char4>(u1.x)) * d1.x; \
                    const half4 w1b = half4(as_type<char4>(u1.y)) * d1.x; \
                    rw[ 0] = w0a.x; rw[ 1] = w0a.y; rw[ 2] = w0a.z; rw[ 3] = w0a.w; \
                    rw[ 8] = w0b.x; rw[ 9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
                    rw[ 4] = w1a.x; rw[ 5] = w1a.y; rw[ 6] = w1a.z; rw[ 7] = w1a.w; \
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                    RUN_MACRO(p_abs << 6) \
                } \
                { \
                    const half4 w0a = half4(as_type<char4>(u0.z)) * d0.y; \
                    const half4 w0b = half4(as_type<char4>(u0.w)) * d0.y; \
                    const half4 w1a = half4(as_type<char4>(u1.z)) * d1.y; \
                    const half4 w1b = half4(as_type<char4>(u1.w)) * d1.y; \
                    rw[ 0] = w0a.x; rw[ 1] = w0a.y; rw[ 2] = w0a.z; rw[ 3] = w0a.w; \
                    rw[ 8] = w0b.x; rw[ 9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
                    rw[ 4] = w1a.x; rw[ 5] = w1a.y; rw[ 6] = w1a.z; rw[ 7] = w1a.w; \
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                    RUN_MACRO((p_abs << 6) + 32) \
                } \
                u0 = u0_n; u1 = u1_n; d0 = d0_n; d1 = d1_n; \
            } \
        } \
    }

#define D48_TK32_FAST(RUN_MACRO) \
    { \
        bool lane_ok = (rw_cap == 16); \
        if (lane_ok) { \
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0)); \
            const auto ix1 = rw.get_multidimensional_index(uint16_t(4)); \
            const auto ix2 = rw.get_multidimensional_index(uint16_t(8)); \
            const auto ix3 = rw.get_multidimensional_index(uint16_t(12)); \
            lane_ok = ((ix0[0] & 3) == 0) && (ix0[0] < 16) && \
                      ((ix1[0] & 3) == 0) && (ix1[0] < 16) && \
                      (ix2[0] == ix0[0] + 16) && (ix2[1] == ix0[1]) && \
                      (ix3[0] == ix1[0] + 16) && (ix3[1] == ix1[1]); \
            for (uint16_t sub = 1; sub < 4 && lane_ok; ++sub) { \
                const auto a0 = rw.get_multidimensional_index(uint16_t(sub)); \
                const auto a1 = rw.get_multidimensional_index(uint16_t(4 + sub)); \
                const auto a2 = rw.get_multidimensional_index(uint16_t(8 + sub)); \
                const auto a3 = rw.get_multidimensional_index(uint16_t(12 + sub)); \
                lane_ok = (a0[0] == ix0[0] + int(sub)) && (a0[1] == ix0[1]) && \
                          (a1[0] == ix1[0] + int(sub)) && (a1[1] == ix1[1]) && \
                          (a2[0] == ix2[0] + int(sub)) && (a2[1] == ix2[1]) && \
                          (a3[0] == ix3[0] + int(sub)) && (a3[1] == ix3[1]); \
            } \
        } \
        if (simd_all(lane_ok) && k64_aligned) { \
            handled_fast = true; \
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0)); \
            const auto ix1 = rw.get_multidimensional_index(uint16_t(4)); \
            const int ncol0 = n0 + int(ix0[1]); \
            const int ncol1 = n0 + int(ix1[1]); \
            const uint q0 = uint(ix0[0]) >> 2u; \
            const uint q1 = uint(ix1[0]) >> 2u; \
            const bool v0 = full_n || (ncol0 < cur_no); \
            const bool v1 = full_n || (ncol1 < cur_no); \
            device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * a.row_bytes) : w_base; \
            device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * a.row_bytes) : w_base; \
            const int p_start = k_start >> 6; \
            const int p_end = k_end >> 6; \
            if (full_n && full_m) { D48_TK32_PIPE(true,  RUN_MACRO) } \
            else                  { D48_TK32_PIPE(false, RUN_MACRO) } \
        } \
    }

#define D48_TK64_PIPE(FAST_FULL, MODE_A, RUN_MACRO) \
    { \
        constexpr bool kFast = (FAST_FULL); \
        constexpr bool kModeA = (MODE_A); \
        if (p_start < p_end) { \
            uint4 u0 = uint4(0u), u1 = uint4(0u); \
            half2 d0 = half2(0.0h), d1 = half2(0.0h); \
            D48_Q8_LD(p_start, u0, u1, d0, d1) \
            for (int p_abs = p_start; p_abs < p_end; ++p_abs) { \
                uint4 u0_n = uint4(0u), u1_n = uint4(0u); \
                half2 d0_n = half2(0.0h), d1_n = half2(0.0h); \
                if (p_abs + 1 < p_end) { D48_Q8_LD(p_abs + 1, u0_n, u1_n, d0_n, d1_n) } \
                const half4 w0a = half4(as_type<char4>(u0.x)) * d0.x; \
                const half4 w0b = half4(as_type<char4>(u0.y)) * d0.x; \
                const half4 w0c = half4(as_type<char4>(u0.z)) * d0.y; \
                const half4 w0d = half4(as_type<char4>(u0.w)) * d0.y; \
                const half4 w1a = half4(as_type<char4>(u1.x)) * d1.x; \
                const half4 w1b = half4(as_type<char4>(u1.y)) * d1.x; \
                const half4 w1c = half4(as_type<char4>(u1.z)) * d1.y; \
                const half4 w1d = half4(as_type<char4>(u1.w)) * d1.y; \
                if constexpr (kModeA) { \
                    rw[ 0] = w0a.x; rw[ 1] = w0a.y; rw[ 2] = w0a.z; rw[ 3] = w0a.w; \
                    rw[ 8] = w0b.x; rw[ 9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
                    rw[16] = w0c.x; rw[17] = w0c.y; rw[18] = w0c.z; rw[19] = w0c.w; \
                    rw[24] = w0d.x; rw[25] = w0d.y; rw[26] = w0d.z; rw[27] = w0d.w; \
                    rw[ 4] = w1a.x; rw[ 5] = w1a.y; rw[ 6] = w1a.z; rw[ 7] = w1a.w; \
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                    rw[20] = w1c.x; rw[21] = w1c.y; rw[22] = w1c.z; rw[23] = w1c.w; \
                    rw[28] = w1d.x; rw[29] = w1d.y; rw[30] = w1d.z; rw[31] = w1d.w; \
                } else { \
                    rw[ 0] = w0a.x; rw[ 1] = w0a.y; rw[ 2] = w0a.z; rw[ 3] = w0a.w; \
                    rw[ 4] = w0b.x; rw[ 5] = w0b.y; rw[ 6] = w0b.z; rw[ 7] = w0b.w; \
                    rw[ 8] = w0c.x; rw[ 9] = w0c.y; rw[10] = w0c.z; rw[11] = w0c.w; \
                    rw[12] = w0d.x; rw[13] = w0d.y; rw[14] = w0d.z; rw[15] = w0d.w; \
                    rw[16] = w1a.x; rw[17] = w1a.y; rw[18] = w1a.z; rw[19] = w1a.w; \
                    rw[20] = w1b.x; rw[21] = w1b.y; rw[22] = w1b.z; rw[23] = w1b.w; \
                    rw[24] = w1c.x; rw[25] = w1c.y; rw[26] = w1c.z; rw[27] = w1c.w; \
                    rw[28] = w1d.x; rw[29] = w1d.y; rw[30] = w1d.z; rw[31] = w1d.w; \
                } \
                RUN_MACRO(p_abs << 6) \
                u0 = u0_n; u1 = u1_n; d0 = d0_n; d1 = d1_n; \
            } \
        } \
    }

#define D48_TK64_FAST(RUN_MACRO) \
    { \
        bool all_k4 = (rw_cap == 32); \
        if (all_k4) { \
            for (uint16_t g = 0; g < 8 && all_k4; ++g) { \
                const auto b = rw.get_multidimensional_index(uint16_t(g * 4)); \
                all_k4 = ((b[0] & 3) == 0); \
                for (uint16_t sub = 1; sub < 4 && all_k4; ++sub) { \
                    const auto e = rw.get_multidimensional_index(uint16_t(g * 4 + sub)); \
                    all_k4 = (e[0] == b[0] + int(sub)) && (e[1] == b[1]); \
                } \
            } \
        } \
        bool lane_m1 = false, lane_m2 = false; \
        if (all_k4) { \
            const auto i0 = rw.get_multidimensional_index(uint16_t(0)); \
            const auto i1 = rw.get_multidimensional_index(uint16_t(4)); \
            const auto i2 = rw.get_multidimensional_index(uint16_t(8)); \
            const auto i3 = rw.get_multidimensional_index(uint16_t(12)); \
            const auto i4 = rw.get_multidimensional_index(uint16_t(16)); \
            const auto i5 = rw.get_multidimensional_index(uint16_t(20)); \
            const auto i6 = rw.get_multidimensional_index(uint16_t(24)); \
            const auto i7 = rw.get_multidimensional_index(uint16_t(28)); \
            lane_m1 = (i0[0] < 16) && (i1[0] < 16) && \
                      (i2[0] == i0[0] + 16 && i2[1] == i0[1]) && \
                      (i4[0] == i0[0] + 32 && i4[1] == i0[1]) && \
                      (i6[0] == i0[0] + 48 && i6[1] == i0[1]) && \
                      (i3[0] == i1[0] + 16 && i3[1] == i1[1]) && \
                      (i5[0] == i1[0] + 32 && i5[1] == i1[1]) && \
                      (i7[0] == i1[0] + 48 && i7[1] == i1[1]); \
            lane_m2 = (i0[0] < 16) && (i4[0] < 16) && \
                      (i1[0] == i0[0] + 16 && i1[1] == i0[1]) && \
                      (i2[0] == i0[0] + 32 && i2[1] == i0[1]) && \
                      (i3[0] == i0[0] + 48 && i3[1] == i0[1]) && \
                      (i5[0] == i4[0] + 16 && i5[1] == i4[1]) && \
                      (i6[0] == i4[0] + 32 && i6[1] == i4[1]) && \
                      (i7[0] == i4[0] + 48 && i7[1] == i4[1]); \
        } \
        const bool is_m1 = simd_all(lane_m1) && k64_aligned; \
        const bool is_m2 = (!is_m1) && simd_all(lane_m2) && k64_aligned; \
        if (is_m1 || is_m2) { \
            handled_fast = true; \
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0)); \
            const auto ix1 = is_m1 ? rw.get_multidimensional_index(uint16_t(4)) \
                                   : rw.get_multidimensional_index(uint16_t(16)); \
            const int ncol0 = n0 + int(ix0[1]); \
            const int ncol1 = n0 + int(ix1[1]); \
            const uint q0 = uint(ix0[0]) >> 2u; \
            const uint q1 = uint(ix1[0]) >> 2u; \
            const bool v0 = full_n || (ncol0 < cur_no); \
            const bool v1 = full_n || (ncol1 < cur_no); \
            device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * a.row_bytes) : w_base; \
            device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * a.row_bytes) : w_base; \
            const int p_start = k_start >> 6; \
            const int p_end = k_end >> 6; \
            if (is_m1) { \
                if (full_n && full_m) { D48_TK64_PIPE(true,  true,  RUN_MACRO) } \
                else                  { D48_TK64_PIPE(false, true,  RUN_MACRO) } \
            } else { \
                if (full_n && full_m) { D48_TK64_PIPE(true,  false, RUN_MACRO) } \
                else                  { D48_TK64_PIPE(false, false, RUN_MACRO) } \
            } \
        } \
    }

template <int TK_VAL, int K_SG, typename RedPtr>
static inline void d48_1x48_body(constant DenseA10B64Args& a, uint3 tg,
                                 ushort sg, ushort lane, RedPtr red) {
    constexpr int TM = 48;
    constexpr int TN = 16;
    D48_MAT_SELECT(TN, TM)

    const int r_cnt0 = min(TM, rows_rem);
    const int n_blks = a.ni >> 5;
    const int k_start = (K_SG == 1) ? 0 : (((int(sg) * n_blks) / K_SG) << 5);
    const int k_end   = (K_SG == 1) ? a.ni : ((((int(sg) + 1) * n_blks) / K_SG) << 5);

    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        a.x_h, dextents<int32_t, 2>(a.ni, a.rows));
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, TK_VAL, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_ref = tX.slice(0, r0);
    auto acc0 = D48_MK_ACC(op, mA_ref, rw);
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
    }

    const uint16_t rw_cap = rw.get_capacity();
    const bool full_n = (n0 + TN <= cur_no);
    const bool full_m = (rows_rem >= TM);
    const bool k64_aligned = (((k_start | k_end) & 63) == 0);
    bool handled_fast = false;

#define D48_RUN_1ACC(KK) { auto _mA = tX.slice((KK), r0); op.run(_mA, rw, acc0); }
    if constexpr (TK_VAL == 32) {
        D48_TK32_FAST(D48_RUN_1ACC)
    } else {
        D48_TK64_FAST(D48_RUN_1ACC)
    }
    if (!handled_fast) {
        D48_FALLBACK_LOOP(TK_VAL, D48_RUN_1ACC)
    }
#undef D48_RUN_1ACC

    device float* y_base = a.y[j];
    if constexpr (K_SG == 1) {
        (void) lane;
        (void) red;
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(
            y_base + ulong(r0) * ulong(cur_no), dextents<int32_t, 2>(cur_no, r_cnt0));
        auto mY = tY.slice(n0, 0);
        acc0.store(mY);
    } else {
        constexpr int STRIDE = TM * TN;
        const int tid = int(sg) * 32 + int(lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tR(
            red + int(sg) * STRIDE, dextents<int32_t, 2>(TN, TM));
        acc0.store(tR);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = tid; idx < r_cnt0 * TN; idx += K_SG * 32) {
            const int r = idx >> 4;
            const int f = idx & 15;
            if (n0 + f < cur_no) {
                const float s =
                    ((red[0 * STRIDE + idx] + red[1 * STRIDE + idx]) +
                     (red[2 * STRIDE + idx] + red[3 * STRIDE + idx])) +
                    ((red[4 * STRIDE + idx] + red[5 * STRIDE + idx]) +
                     (red[6 * STRIDE + idx] + red[7 * STRIDE + idx]));
                y_base[ulong(r0 + r) * ulong(cur_no) + ulong(n0 + f)] = s;
            }
        }
    }
}

// 1) TM=48, M_ACC=1, TN=16, TK=64, K_SG=1 (32 threads/TG, 0 B TGSM, 0 barriers, direct store).
//    Selected for rows in [33, 48] && sum_no > 2048 under mid-batch mode.
kernel void poly_a10_b64_1x48_k64_sg1(constant DenseA10B64Args& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]]) {
    d48_1x48_body<64, 1>(a, tg, 0, 0, 0);
}

// 2) TM=48, M_ACC=1, TN=16, TK=32, K_SG=8 (256 threads/TG, 24 KiB red).
//    Selected for rows in [33, 48] && sum_no <= 2048 under mid-batch mode.
kernel void poly_a10_b64_1x48_k8(constant DenseA10B64Args& a [[buffer(0)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float red[8 * 48 * 16]; // 24 KiB TGSM
    d48_1x48_body<32, 8>(a, tg, sg, lane, red);
}
