// metal/src/poly/dense_a10_b64.metal - Opt-in Apple10 Metal 4 pure-lossless FP16
// (rows in [17, 256]) TileQ8_0_K8 dense decode GEMM (register-direct cooperative rw,
// zero sB TGSM, sk=1, zero atomics) with FP32->FP16 activation conversion.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct DenseA10B64ConvArgs {
    device const float* x;
    device half* y;
    int ni;
    int rows;
};
static_assert(sizeof(DenseA10B64ConvArgs) == 24, "DenseA10B64ConvArgs size mismatch");

kernel void poly_a10_b64_f32_to_half(constant DenseA10B64ConvArgs& a [[buffer(0)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    const int row = int(tg.y);
    if (row >= a.rows) return;
    const uint n4 = uint(a.ni) >> 2u;
    const uint i4 = tg.x * 256u + tid;
    if (i4 >= n4) return;
    const ulong off = (ulong(row) * ulong(n4) + ulong(i4)) * 4ul;
    const float4 v = float4(*reinterpret_cast<device const packed_float4*>(a.x + off));
    *reinterpret_cast<device packed_half4*>(a.y + off) =
        packed_half4(half4(clamp(v, float4(-65504.0f), float4(65504.0f))));
}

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

#define B64_MAT_SELECT(TN_VAL, TILE_M_VAL) \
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

#define B64_MK_ACC(OP, MA_REF, RW) \
    (OP).template get_destination_cooperative_tensor< \
        __tensor_ops_detail::__remove_addrspace_t<decltype((MA_REF))>, \
        __tensor_ops_detail::__remove_addrspace_t<decltype((RW))>, float>()

#define B64_FALLBACK_LOOP(TK_VAL, RUN_MACRO) \
    for (int k0 = k_start; k0 < k_end; k0 += (TK_VAL)) { \
        for (uint16_t i = 0; i < rw_cap; ++i) { \
            if (rw.is_valid_element(i)) { \
                const auto ix = rw.get_multidimensional_index(uint16_t(i)); \
                const int n_col = n0 + int(ix[1]); \
                half val = 0.0h; \
                if (n_col < cur_no) { \
                    const int k_abs = k0 + int(ix[0]); \
                    const int blk = k_abs >> 5; \
                    const int sb = blk >> 3; \
                    const uint p = uint(blk & 7) >> 1u; \
                    const uint odd = uint(blk) & 1u; \
                    const uint hi16 = uint(k_abs >> 4) & 1u; \
                    const uint q = uint(k_abs & 15) >> 2u; \
                    const uint bi = uint(k_abs & 3); \
                    device const uint4* tile = reinterpret_cast<device const uint4*>( \
                        w_base + ulong(n_col) * a.row_bytes + ulong(sb) * 272ul); \
                    const uint4 u = tile[4u * p + q]; \
                    const uint word = odd ? (hi16 ? u.w : u.z) : (hi16 ? u.y : u.x); \
                    const char4 c4 = as_type<char4>(word); \
                    const half d = reinterpret_cast<device const half*>(tile + 16)[blk & 7]; \
                    val = half(c4[bi]) * d; \
                } \
                rw[i] = val; \
            } \
        } \
        RUN_MACRO(k0, false) \
    }

#define B64_TK32_PIPE(FAST_FULL, RUN_MACRO) \
    { \
        constexpr bool kFast = (FAST_FULL); \
        if (p_start < p_end) { \
            const int sb0 = p_start >> 2; \
            const uint p0 = uint(p_start & 3); \
            device const uint4* t0 = reinterpret_cast<device const uint4*>(wrow0 + ulong(sb0) * 272ul); \
            device const uint4* t1 = reinterpret_cast<device const uint4*>(wrow1 + ulong(sb0) * 272ul); \
            uint4 u0 = uint4(0u), u1 = uint4(0u); \
            half2 d0 = half2(0.0h), d1 = half2(0.0h); \
            if constexpr (kFast) { \
                u0 = t0[4u * p0 + q0]; u1 = t1[4u * p0 + q1]; \
                d0 = reinterpret_cast<device const half2*>(t0 + 16)[p0]; \
                d1 = reinterpret_cast<device const half2*>(t1 + 16)[p0]; \
            } else { \
                if (v0) { u0 = t0[4u * p0 + q0]; d0 = reinterpret_cast<device const half2*>(t0 + 16)[p0]; } \
                if (v1) { u1 = t1[4u * p0 + q1]; d1 = reinterpret_cast<device const half2*>(t1 + 16)[p0]; } \
            } \
            for (int p_abs = p_start; p_abs < p_end; ++p_abs) { \
                uint4 u0_n = uint4(0u), u1_n = uint4(0u); \
                half2 d0_n = half2(0.0h), d1_n = half2(0.0h); \
                const int p_nxt = p_abs + 1; \
                if (p_nxt < p_end) { \
                    const int sb_n = p_nxt >> 2; \
                    const uint pn = uint(p_nxt & 3); \
                    device const uint4* t0_n = reinterpret_cast<device const uint4*>(wrow0 + ulong(sb_n) * 272ul); \
                    device const uint4* t1_n = reinterpret_cast<device const uint4*>(wrow1 + ulong(sb_n) * 272ul); \
                    if constexpr (kFast) { \
                        u0_n = t0_n[4u * pn + q0]; u1_n = t1_n[4u * pn + q1]; \
                        d0_n = reinterpret_cast<device const half2*>(t0_n + 16)[pn]; \
                        d1_n = reinterpret_cast<device const half2*>(t1_n + 16)[pn]; \
                    } else { \
                        if (v0) { u0_n = t0_n[4u * pn + q0]; d0_n = reinterpret_cast<device const half2*>(t0_n + 16)[pn]; } \
                        if (v1) { u1_n = t1_n[4u * pn + q1]; d1_n = reinterpret_cast<device const half2*>(t1_n + 16)[pn]; } \
                    } \
                } \
                { \
                    const half4 w0a = half4(as_type<char4>(u0.x)) * d0.x; \
                    const half4 w0b = half4(as_type<char4>(u0.y)) * d0.x; \
                    const half4 w1a = half4(as_type<char4>(u1.x)) * d1.x; \
                    const half4 w1b = half4(as_type<char4>(u1.y)) * d1.x; \
                    rw[ 0] = w0a.x; rw[ 1] = w0a.y; rw[ 2] = w0a.z; rw[ 3] = w0a.w; \
                    rw[ 8] = w0b.x; rw[ 9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
                    rw[ 4] = w1a.x; rw[ 5] = w1a.y; rw[ 6] = w1a.z; rw[ 7] = w1a.w; \
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                    const int kk0 = p_abs << 6; \
                    RUN_MACRO(kk0, kFast) \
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
                    const int kk1 = (p_abs << 6) + 32; \
                    RUN_MACRO(kk1, kFast) \
                } \
                u0 = u0_n; u1 = u1_n; d0 = d0_n; d1 = d1_n; \
            } \
        } \
    }

#define B64_TK32_MAIN(RUN_MACRO) \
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
            if (full_n && full_m) { B64_TK32_PIPE(true,  RUN_MACRO) } \
            else                  { B64_TK32_PIPE(false, RUN_MACRO) } \
        } \
    } \
    if (!handled_fast) { \
        B64_FALLBACK_LOOP(32, RUN_MACRO) \
    }

#define B64_TK64_PIPE(FAST_FULL, MODE_A, RUN_MACRO) \
    { \
        constexpr bool kFast = (FAST_FULL); \
        constexpr bool kModeA = (MODE_A); \
        if (p_start < p_end) { \
            const int sb0 = p_start >> 2; \
            const uint p0 = uint(p_start & 3); \
            device const uint4* t0 = reinterpret_cast<device const uint4*>(wrow0 + ulong(sb0) * 272ul); \
            device const uint4* t1 = reinterpret_cast<device const uint4*>(wrow1 + ulong(sb0) * 272ul); \
            uint4 u0 = uint4(0u), u1 = uint4(0u); \
            half2 d0 = half2(0.0h), d1 = half2(0.0h); \
            if constexpr (kFast) { \
                u0 = t0[4u * p0 + q0]; u1 = t1[4u * p0 + q1]; \
                d0 = reinterpret_cast<device const half2*>(t0 + 16)[p0]; \
                d1 = reinterpret_cast<device const half2*>(t1 + 16)[p0]; \
            } else { \
                if (v0) { u0 = t0[4u * p0 + q0]; d0 = reinterpret_cast<device const half2*>(t0 + 16)[p0]; } \
                if (v1) { u1 = t1[4u * p0 + q1]; d1 = reinterpret_cast<device const half2*>(t1 + 16)[p0]; } \
            } \
            for (int p_abs = p_start; p_abs < p_end; ++p_abs) { \
                uint4 u0_n = uint4(0u), u1_n = uint4(0u); \
                half2 d0_n = half2(0.0h), d1_n = half2(0.0h); \
                const int p_nxt = p_abs + 1; \
                if (p_nxt < p_end) { \
                    const int sb_n = p_nxt >> 2; \
                    const uint pn = uint(p_nxt & 3); \
                    device const uint4* t0_n = reinterpret_cast<device const uint4*>(wrow0 + ulong(sb_n) * 272ul); \
                    device const uint4* t1_n = reinterpret_cast<device const uint4*>(wrow1 + ulong(sb_n) * 272ul); \
                    if constexpr (kFast) { \
                        u0_n = t0_n[4u * pn + q0]; u1_n = t1_n[4u * pn + q1]; \
                        d0_n = reinterpret_cast<device const half2*>(t0_n + 16)[pn]; \
                        d1_n = reinterpret_cast<device const half2*>(t1_n + 16)[pn]; \
                    } else { \
                        if (v0) { u0_n = t0_n[4u * pn + q0]; d0_n = reinterpret_cast<device const half2*>(t0_n + 16)[pn]; } \
                        if (v1) { u1_n = t1_n[4u * pn + q1]; d1_n = reinterpret_cast<device const half2*>(t1_n + 16)[pn]; } \
                    } \
                } \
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
                const int kk = p_abs << 6; \
                RUN_MACRO(kk, kFast) \
                u0 = u0_n; u1 = u1_n; d0 = d0_n; d1 = d1_n; \
            } \
        } \
    }

#define B64_TK64_MAIN(RUN_MACRO) \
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
        const bool is_m3 = (!is_m1) && (!is_m2) && simd_all(all_k4) && k64_aligned; \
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
                if (full_n && full_m) { B64_TK64_PIPE(true,  true,  RUN_MACRO) } \
                else                  { B64_TK64_PIPE(false, true,  RUN_MACRO) } \
            } else { \
                if (full_n && full_m) { B64_TK64_PIPE(true,  false, RUN_MACRO) } \
                else                  { B64_TK64_PIPE(false, false, RUN_MACRO) } \
            } \
        } else if (is_m3) { \
            handled_fast = true; \
            device const uchar* wr[8]; \
            uint qg[8]; \
            uint sg_k[8]; \
            bool vg[8]; \
            for (uint16_t g = 0; g < 8; ++g) { \
                const auto ix = rw.get_multidimensional_index(uint16_t(g * 4)); \
                const int nc = n0 + int(ix[1]); \
                vg[g] = full_n || (nc < cur_no); \
                wr[g] = vg[g] ? (w_base + ulong(nc) * a.row_bytes) : w_base; \
                qg[g] = uint(ix[0] & 15) >> 2u; \
                sg_k[g] = uint(ix[0] >> 4) & 3u; \
            } \
            const int p_start = k_start >> 6; \
            const int p_end = k_end >> 6; \
            for (int p_abs = p_start; p_abs < p_end; ++p_abs) { \
                const ulong sb_off = ulong(p_abs >> 2) * 272ul; \
                const uint p = uint(p_abs & 3); \
                for (uint16_t g = 0; g < 8; ++g) { \
                    half4 w4 = half4(0.0h); \
                    if (vg[g]) { \
                        device const uint4* tile = reinterpret_cast<device const uint4*>(wr[g] + sb_off); \
                        const uint4 u = tile[4u * p + qg[g]]; \
                        const half2 d2 = reinterpret_cast<device const half2*>(tile + 16)[p]; \
                        const uint s_idx = sg_k[g]; \
                        const uint word = (s_idx == 0u) ? u.x : ((s_idx == 1u) ? u.y : ((s_idx == 2u) ? u.z : u.w)); \
                        const half d = (s_idx < 2u) ? d2.x : d2.y; \
                        w4 = half4(as_type<char4>(word)) * d; \
                    } \
                    rw[g * 4] = w4.x; rw[g * 4 + 1] = w4.y; rw[g * 4 + 2] = w4.z; rw[g * 4 + 3] = w4.w; \
                } \
                const int kk = p_abs << 6; \
                RUN_MACRO(kk, false) \
            } \
        } \
    } \
    if (!handled_fast) { \
        B64_FALLBACK_LOOP(64, RUN_MACRO) \
    }

// 1) TM=32, M_ACC=2 (64 rows/TG), TN=16, TK=32, K_SG=8 (256 threads/TG, 16 KiB red).
//    Selected for rows in [17, 32] (all sum_no).
kernel void poly_a10_b64_2x32_k8(constant DenseA10B64Args& a [[buffer(0)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 32;
    constexpr int TN = 16;
    constexpr int TK = 32;
    constexpr int K_SG = 8;
    constexpr int TILE_M = 64;

    B64_MAT_SELECT(TN, TILE_M)
    const int r_cnt0 = min(TM, rows_rem);
    const int r_cnt1 = max(0, min(TM, rows_rem - TM));

    alignas(16) threadgroup float red[K_SG][TM * TN];
    const int n_blks = a.ni >> 5;
    const int k_start = ((int(sg) * n_blks) / K_SG) << 5;
    const int k_end = (((int(sg) + 1) * n_blks) / K_SG) << 5;

    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    device half* x_h = a.x_h;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        x_h, dextents<int32_t, 2>(a.ni, a.rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_ref = tX.slice(0, r0);
    auto acc0 = B64_MK_ACC(op, mA_ref, rw);
    auto acc1 = B64_MK_ACC(op, mA_ref, rw);

    const uint16_t acc_cap = acc0.get_capacity();
    for (uint16_t i = 0; i < acc_cap; ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
    }

    const uint16_t rw_cap = rw.get_capacity();
    const bool full_n = (n0 + TN <= cur_no);
    const bool full_m = (rows_rem >= TILE_M);
    const bool k64_aligned = (((k_start | k_end) & 63) == 0);
    bool handled_fast = false;

#define B64_RUN_2ACC(KK, FULL_M) \
    { auto _mA = tX.slice((KK), r0); op.run(_mA, rw, acc0); } \
    if ((FULL_M) || r_cnt1 > 0) { auto _mA = tX.slice((KK), r0 + TM); op.run(_mA, rw, acc1); }

    B64_TK32_MAIN(B64_RUN_2ACC)
#undef B64_RUN_2ACC

    device float* y_base = a.y[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    const int tid = int(sg) * 32 + int(lane);

    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int tot = r_cnt0 * TN;
        for (int idx = tid; idx < tot; idx += K_SG * 32) {
            const int r = idx >> 4;
            const int f = idx & 15;
            if (n0 + f < cur_no) {
                const float s = ((red[0][idx] + red[1][idx]) + (red[2][idx] + red[3][idx])) +
                                ((red[4][idx] + red[5][idx]) + (red[6][idx] + red[7][idx]));
                y_base[ulong(r0 + r) * ulong(cur_no) + ulong(n0 + f)] = s;
            }
        }
    }
    if (r_cnt1 > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int tot = r_cnt1 * TN;
        for (int idx = tid; idx < tot; idx += K_SG * 32) {
            const int r = idx >> 4;
            const int f = idx & 15;
            if (n0 + f < cur_no) {
                const float s = ((red[0][idx] + red[1][idx]) + (red[2][idx] + red[3][idx])) +
                                ((red[4][idx] + red[5][idx]) + (red[6][idx] + red[7][idx]));
                y_base[ulong(r0 + TM + r) * ulong(cur_no) + ulong(n0 + f)] = s;
            }
        }
    }
}

// 2) TM=64, M_ACC=1, TN=16, TK=64, K_SG=1 (32 threads/TG, 0 B TGSM, 0 barriers, direct store).
//    Selected for rows in [33, 64] and [97, 256] when sum_no > 2048.
kernel void poly_a10_b64_1x64_k64_sg1(constant DenseA10B64Args& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    (void) sg;
    (void) lane;
    constexpr int TM = 64;
    constexpr int TN = 16;
    constexpr int TK = 64;
    constexpr int TILE_M = 64;

    B64_MAT_SELECT(TN, TILE_M)
    const int r_cnt0 = min(TM, rows_rem);
    const int k_start = 0;
    const int k_end = a.ni;

    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    device half* x_h = a.x_h;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        x_h, dextents<int32_t, 2>(a.ni, a.rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_ref = tX.slice(0, r0);
    auto acc0 = B64_MK_ACC(op, mA_ref, rw);

    const uint16_t acc_cap = acc0.get_capacity();
    for (uint16_t i = 0; i < acc_cap; ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
    }

    const uint16_t rw_cap = rw.get_capacity();
    const bool full_n = (n0 + TN <= cur_no);
    const bool full_m = (rows_rem >= TILE_M);
    const bool k64_aligned = (((k_start | k_end) & 63) == 0);
    bool handled_fast = false;

#define B64_RUN_1ACC(KK, FULL_M) \
    { auto _mA = tX.slice((KK), r0); op.run(_mA, rw, acc0); }

    B64_TK64_MAIN(B64_RUN_1ACC)
#undef B64_RUN_1ACC

    device float* y_base = a.y[j];
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY0(
        y_base + ulong(r0) * ulong(cur_no), dextents<int32_t, 2>(cur_no, r_cnt0));
    auto mY0 = tY0.slice(n0, 0);
    acc0.store(mY0);
}

// 3) TM=64, M_ACC=1, TN=16, TK=32, K_SG=8 (256 threads/TG, 32 KiB red).
//    Selected for rows in [33, 64] && sum_no <= 2048.
kernel void poly_a10_b64_1x64_k8(constant DenseA10B64Args& a [[buffer(0)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 64;
    constexpr int TN = 16;
    constexpr int TK = 32;
    constexpr int K_SG = 8;
    constexpr int TILE_M = 64;

    B64_MAT_SELECT(TN, TILE_M)
    const int r_cnt0 = min(TM, rows_rem);

    alignas(16) threadgroup float red[K_SG][TM * TN];
    const int n_blks = a.ni >> 5;
    const int k_start = ((int(sg) * n_blks) / K_SG) << 5;
    const int k_end = (((int(sg) + 1) * n_blks) / K_SG) << 5;

    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    device half* x_h = a.x_h;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        x_h, dextents<int32_t, 2>(a.ni, a.rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_ref = tX.slice(0, r0);
    auto acc0 = B64_MK_ACC(op, mA_ref, rw);

    const uint16_t acc_cap = acc0.get_capacity();
    for (uint16_t i = 0; i < acc_cap; ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
    }

    const uint16_t rw_cap = rw.get_capacity();
    const bool full_n = (n0 + TN <= cur_no);
    const bool full_m = (rows_rem >= TILE_M);
    const bool k64_aligned = (((k_start | k_end) & 63) == 0);
    bool handled_fast = false;

#define B64_RUN_1ACC(KK, FULL_M) \
    { auto _mA = tX.slice((KK), r0); op.run(_mA, rw, acc0); }

    B64_TK32_MAIN(B64_RUN_1ACC)
#undef B64_RUN_1ACC

    device float* y_base = a.y[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tid = int(sg) * 32 + int(lane);
    const int tot = r_cnt0 * TN;
    for (int idx = tid; idx < tot; idx += K_SG * 32) {
        const int r = idx >> 4;
        const int f = idx & 15;
        if (n0 + f < cur_no) {
            const float s = ((red[0][idx] + red[1][idx]) + (red[2][idx] + red[3][idx])) +
                            ((red[4][idx] + red[5][idx]) + (red[6][idx] + red[7][idx]));
            y_base[ulong(r0 + r) * ulong(cur_no) + ulong(n0 + f)] = s;
        }
    }
}

// 4) TM=64, M_ACC=1, TN=16, TK=64, K_SG=4 (128 threads/TG, 16 KiB red).
//    Selected for rows in [97, 128] && sum_no <= 2048.
kernel void poly_a10_b64_1x64_k64_sg4(constant DenseA10B64Args& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 64;
    constexpr int TN = 16;
    constexpr int TK = 64;
    constexpr int K_SG = 4;
    constexpr int TILE_M = 64;

    B64_MAT_SELECT(TN, TILE_M)
    const int r_cnt0 = min(TM, rows_rem);

    alignas(16) threadgroup float red[K_SG][TM * TN];
    const int n_blks = a.ni >> 5;
    const int k_start = ((int(sg) * n_blks) / K_SG) << 5;
    const int k_end = (((int(sg) + 1) * n_blks) / K_SG) << 5;

    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    device half* x_h = a.x_h;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        x_h, dextents<int32_t, 2>(a.ni, a.rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_ref = tX.slice(0, r0);
    auto acc0 = B64_MK_ACC(op, mA_ref, rw);

    const uint16_t acc_cap = acc0.get_capacity();
    for (uint16_t i = 0; i < acc_cap; ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
    }

    const uint16_t rw_cap = rw.get_capacity();
    const bool full_n = (n0 + TN <= cur_no);
    const bool full_m = (rows_rem >= TILE_M);
    const bool k64_aligned = (((k_start | k_end) & 63) == 0);
    bool handled_fast = false;

#define B64_RUN_1ACC(KK, FULL_M) \
    { auto _mA = tX.slice((KK), r0); op.run(_mA, rw, acc0); }

    B64_TK64_MAIN(B64_RUN_1ACC)
#undef B64_RUN_1ACC

    device float* y_base = a.y[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tid = int(sg) * 32 + int(lane);
    const int tot = r_cnt0 * TN;
    for (int idx = tid; idx < tot; idx += K_SG * 32) {
        const int r = idx >> 4;
        const int f = idx & 15;
        if (n0 + f < cur_no) {
            const float s = (red[0][idx] + red[1][idx]) + (red[2][idx] + red[3][idx]);
            y_base[ulong(r0 + r) * ulong(cur_no) + ulong(n0 + f)] = s;
        }
    }
}

// 5) TM=64, M_ACC=1, TN=16, TK=32, K_SG=2 (64 threads/TG, 8 KiB red).
//    Selected for rows in [129, 256] && sum_no <= 2048.
kernel void poly_a10_b64_1x64_k2(constant DenseA10B64Args& a [[buffer(0)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 64;
    constexpr int TN = 16;
    constexpr int TK = 32;
    constexpr int K_SG = 2;
    constexpr int TILE_M = 64;

    B64_MAT_SELECT(TN, TILE_M)
    const int r_cnt0 = min(TM, rows_rem);

    alignas(16) threadgroup float red[K_SG][TM * TN];
    const int n_blks = a.ni >> 5;
    const int k_start = ((int(sg) * n_blks) / K_SG) << 5;
    const int k_end = (((int(sg) + 1) * n_blks) / K_SG) << 5;

    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    device half* x_h = a.x_h;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        x_h, dextents<int32_t, 2>(a.ni, a.rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_ref = tX.slice(0, r0);
    auto acc0 = B64_MK_ACC(op, mA_ref, rw);

    const uint16_t acc_cap = acc0.get_capacity();
    for (uint16_t i = 0; i < acc_cap; ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
    }

    const uint16_t rw_cap = rw.get_capacity();
    const bool full_n = (n0 + TN <= cur_no);
    const bool full_m = (rows_rem >= TILE_M);
    const bool k64_aligned = (((k_start | k_end) & 63) == 0);
    bool handled_fast = false;

#define B64_RUN_1ACC(KK, FULL_M) \
    { auto _mA = tX.slice((KK), r0); op.run(_mA, rw, acc0); }

    B64_TK32_MAIN(B64_RUN_1ACC)
#undef B64_RUN_1ACC

    device float* y_base = a.y[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tid = int(sg) * 32 + int(lane);
    const int tot = r_cnt0 * TN;
    for (int idx = tid; idx < tot; idx += K_SG * 32) {
        const int r = idx >> 4;
        const int f = idx & 15;
        if (n0 + f < cur_no) {
            y_base[ulong(r0 + r) * ulong(cur_no) + ulong(n0 + f)] = red[0][idx] + red[1][idx];
        }
    }
}

// 6) Single-dispatch hybrid 64-or-32 (TILE_M=64, gz = ceil(rows/64), TN=16, TK=64, K_SG=1,
//    32 threads/TG, 0 B TGSM, 0 barriers, direct store): executes TM=32 when rows_rem <= 32
//    (tg.z == 1 for rows in [65, 96]), else TM=64.
//    Selected for rows in [65, 96] && sum_no > 2048.
kernel void poly_a10_b64_64_or_32_k64_sg1(constant DenseA10B64Args& a [[buffer(0)]],
                                          uint3 tg [[threadgroup_position_in_grid]],
                                          ushort sg [[simdgroup_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]]) {
    (void) sg;
    (void) lane;
    constexpr int TN = 16;
    constexpr int TK = 64;
    constexpr int TILE_M = 64;

    B64_MAT_SELECT(TN, TILE_M)
    const int k_start = 0;
    const int k_end = a.ni;

    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    device half* x_h = a.x_h;
    device float* y_base = a.y[j];
    const bool full_n = (n0 + TN <= cur_no);
    const bool k64_aligned = (((k_start | k_end) & 63) == 0);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        x_h, dextents<int32_t, 2>(a.ni, a.rows));

    if (rows_rem <= 32) {
        constexpr int TM = 32;
        const int r_cnt0 = rows_rem;
        constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto mA_ref = tX.slice(0, r0);
        auto acc0 = B64_MK_ACC(op, mA_ref, rw);

        const uint16_t acc_cap = acc0.get_capacity();
        for (uint16_t i = 0; i < acc_cap; ++i) {
            if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
        }

        const uint16_t rw_cap = rw.get_capacity();
        const bool full_m = (rows_rem >= TM);
        bool handled_fast = false;

#define B64_RUN_H32(KK, FULL_M) \
    { auto _mA = tX.slice((KK), r0); op.run(_mA, rw, acc0); }

        B64_TK64_MAIN(B64_RUN_H32)
#undef B64_RUN_H32

        tensor<device float, dextents<int32_t, 2>, tensor_inline> tY0(
            y_base + ulong(r0) * ulong(cur_no), dextents<int32_t, 2>(cur_no, r_cnt0));
        auto mY0 = tY0.slice(n0, 0);
        acc0.store(mY0);
    } else {
        constexpr int TM = 64;
        const int r_cnt0 = min(TM, rows_rem);
        constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto mA_ref = tX.slice(0, r0);
        auto acc0 = B64_MK_ACC(op, mA_ref, rw);

        const uint16_t acc_cap = acc0.get_capacity();
        for (uint16_t i = 0; i < acc_cap; ++i) {
            if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
        }

        const uint16_t rw_cap = rw.get_capacity();
        const bool full_m = (rows_rem >= TM);
        bool handled_fast = false;

#define B64_RUN_H64(KK, FULL_M) \
    { auto _mA = tX.slice((KK), r0); op.run(_mA, rw, acc0); }

        B64_TK64_MAIN(B64_RUN_H64)
#undef B64_RUN_H64

        tensor<device float, dextents<int32_t, 2>, tensor_inline> tY0(
            y_base + ulong(r0) * ulong(cur_no), dextents<int32_t, 2>(cur_no, r_cnt0));
        auto mY0 = tY0.slice(n0, 0);
        acc0.store(mY0);
    }
}

// 7) TM=32, M_ACC=1, TN=16, TK=64, K_SG=4 (128 threads/TG, 8 KiB red, TILE_M=32, gz = ceil(rows/32)).
//    Selected for rows in [65, 96] && sum_no <= 2048.
kernel void poly_a10_b64_1x32_k64_sg4(constant DenseA10B64Args& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 32;
    constexpr int TN = 16;
    constexpr int TK = 64;
    constexpr int K_SG = 4;
    constexpr int TILE_M = 32;

    B64_MAT_SELECT(TN, TILE_M)
    const int r_cnt0 = min(TM, rows_rem);

    alignas(16) threadgroup float red[K_SG][TM * TN];
    const int n_blks = a.ni >> 5;
    const int k_start = ((int(sg) * n_blks) / K_SG) << 5;
    const int k_end = (((int(sg) + 1) * n_blks) / K_SG) << 5;

    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    device half* x_h = a.x_h;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        x_h, dextents<int32_t, 2>(a.ni, a.rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_ref = tX.slice(0, r0);
    auto acc0 = B64_MK_ACC(op, mA_ref, rw);

    const uint16_t acc_cap = acc0.get_capacity();
    for (uint16_t i = 0; i < acc_cap; ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
    }

    const uint16_t rw_cap = rw.get_capacity();
    const bool full_n = (n0 + TN <= cur_no);
    const bool full_m = (rows_rem >= TILE_M);
    const bool k64_aligned = (((k_start | k_end) & 63) == 0);
    bool handled_fast = false;

#define B64_RUN_1ACC(KK, FULL_M) \
    { auto _mA = tX.slice((KK), r0); op.run(_mA, rw, acc0); }

    B64_TK64_MAIN(B64_RUN_1ACC)
#undef B64_RUN_1ACC

    device float* y_base = a.y[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tid = int(sg) * 32 + int(lane);
    const int tot = r_cnt0 * TN;
    for (int idx = tid; idx < tot; idx += K_SG * 32) {
        const int r = idx >> 4;
        const int f = idx & 15;
        if (n0 + f < cur_no) {
            const float s = (red[0][idx] + red[1][idx]) + (red[2][idx] + red[3][idx]);
            y_base[ulong(r0 + r) * ulong(cur_no) + ulong(n0 + f)] = s;
        }
    }
}

#undef B64_TK64_MAIN
#undef B64_TK64_PIPE
#undef B64_TK32_MAIN
#undef B64_TK32_PIPE
#undef B64_FALLBACK_LOOP

// ----------------------------------------------------------------------------
// Native raw Q6_K (type == 14, 210 B / 256-elem superblock, 2B-aligned) kernels
// for Apple10 Ultra Metal 4 batched decode (rows in [17, 256]).
// Splits K across 128-element half-superblocks so ni in {256, 512, 768, 2048,
// 4096, 8192} achieves balanced K_SG utilization with zero redundant ql/qh loads.
// ----------------------------------------------------------------------------

static inline uint b64_rd32_u16(device const uchar* p) {
    return as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(p)));
}

template <int QD>
static inline uint b64_q6_hbit(uint qh) {
    if constexpr (QD == 0)      return (qh << 4u) & 0x30303030u;
    else if constexpr (QD == 1) return (qh << 2u) & 0x30303030u;
    else if constexpr (QD == 2) return qh & 0x30303030u;
    else                        return (qh >> 2u) & 0x30303030u;
}

template <int QD>
static inline void b64_q6_decode_pair_h(uint qla, uint qlb, uint qha, uint qhb,
                                        half dsa, half dsb,
                                        thread half4& wa, thread half4& wb) {
    constexpr bool HI = (QD >= 2);
    const uint qa = (HI ? ((qla >> 4u) & 0x0F0F0F0Fu) : (qla & 0x0F0F0F0Fu)) | b64_q6_hbit<QD>(qha);
    const uint qb = (HI ? ((qlb >> 4u) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu)) | b64_q6_hbit<QD>(qhb);
    wa = half4(as_type<char4>(qa) - char4(32)) * dsa;
    wb = half4(as_type<char4>(qb) - char4(32)) * dsb;
}

static inline half b64_q6k_scalar_elem(device const uchar* w_base, ulong row_bytes, int n_col, int k_abs) {
    const int sb = k_abs >> 8;
    const uint m = uint(k_abs & 255);
    const uint half_idx = m >> 7u;
    const uint m128 = m & 127u;
    const uint qd = m128 >> 5u;
    const uint l = m128 & 31u;
    device const uchar* bl = w_base + ulong(n_col) * row_bytes + ulong(sb) * 210ul;
    const uint ql_b = uint(bl[64u * half_idx + (qd & 1u) * 32u + l]);
    const uint lo4 = (qd < 2u) ? (ql_b & 0xFu) : (ql_b >> 4u);
    const uint hi2 = (uint(bl[128u + 32u * half_idx + l]) >> (2u * qd)) & 0x3u;
    const int q6 = int(lo4 | (hi2 << 4u)) - 32;
    const int sc = int(as_type<char>(bl[192u + 8u * half_idx + 2u * qd + (l >> 4u)]));
    const float d = float(*reinterpret_cast<device const half*>(bl + 208u));
    return half(clamp(float(sc) * d, -65504.0f, 65504.0f)) * half(q6);
}

#define B64_Q6K_FALLBACK_LOOP(TK_VAL, RUN_MACRO) \
    for (int k0 = h_start << 7; k0 < (h_end << 7); k0 += (TK_VAL)) { \
        for (uint16_t i = 0; i < rw_cap; ++i) { \
            if (rw.is_valid_element(i)) { \
                const auto ix = rw.get_multidimensional_index(uint16_t(i)); \
                const int n_col = n0 + int(ix[1]); \
                rw[i] = (n_col < cur_no) ? b64_q6k_scalar_elem(w_base, a.row_bytes, n_col, k0 + int(ix[0])) : 0.0h; \
            } \
        } \
        RUN_MACRO(k0, false) \
    }

#define B64_Q6K_TK32_STEP(QD, L0A, L0B, H0A, H0B, L1A, L1B, H1A, H1B, DS0A, DS0B, DS1A, DS1B, KK, FAST_M, RUN_M) \
    { \
        half4 w0a, w0b, w1a, w1b; \
        b64_q6_decode_pair_h<QD>((L0A), (L0B), (H0A), (H0B), (DS0A), (DS0B), w0a, w0b); \
        b64_q6_decode_pair_h<QD>((L1A), (L1B), (H1A), (H1B), (DS1A), (DS1B), w1a, w1b); \
        rw[ 0] = w0a.x; rw[ 1] = w0a.y; rw[ 2] = w0a.z; rw[ 3] = w0a.w; \
        rw[ 8] = w0b.x; rw[ 9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
        rw[ 4] = w1a.x; rw[ 5] = w1a.y; rw[ 6] = w1a.z; rw[ 7] = w1a.w; \
        rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
        RUN_M((KK), (FAST_M)) \
    }

#define B64_Q6K_TK32_LOOP(FAST_FULL, RUN_MACRO) \
    { \
        constexpr bool kFast = (FAST_FULL); \
        for (int h_abs = h_start; h_abs < h_end; ++h_abs) { \
            const ulong sb_off = ulong(h_abs >> 1) * 210ul; \
            const uint hi = uint(h_abs & 1); \
            device const uchar* bl0 = wrow0 + sb_off; \
            device const uchar* bl1 = wrow1 + sb_off; \
            const float d0 = (kFast || v0) ? float(*reinterpret_cast<device const half*>(bl0 + 208u)) : 0.0f; \
            const float d1 = (kFast || v1) ? float(*reinterpret_cast<device const half*>(bl1 + 208u)) : 0.0f; \
            uint h0a = 0u, h0b = 0u, s0_lo = 0u, s0_hi = 0u; \
            uint h1a = 0u, h1b = 0u, s1_lo = 0u, s1_hi = 0u; \
            if (kFast || v0) { \
                device const uchar* qh0 = bl0 + 128u + 32u * hi + l0; \
                h0a = b64_rd32_u16(qh0); \
                h0b = b64_rd32_u16(qh0 + 16u); \
                s0_lo = b64_rd32_u16(bl0 + 192u + 8u * hi); \
                s0_hi = b64_rd32_u16(bl0 + 196u + 8u * hi); \
            } \
            if (kFast || v1) { \
                device const uchar* qh1 = bl1 + 128u + 32u * hi + l1; \
                h1a = b64_rd32_u16(qh1); \
                h1b = b64_rd32_u16(qh1 + 16u); \
                s1_lo = b64_rd32_u16(bl1 + 192u + 8u * hi); \
                s1_hi = b64_rd32_u16(bl1 + 196u + 8u * hi); \
            } \
            const half4 ds0_lo = half4(clamp(float4(as_type<char4>(s0_lo)) * d0, -65504.0f, 65504.0f)); \
            const half4 ds0_hi = half4(clamp(float4(as_type<char4>(s0_hi)) * d0, -65504.0f, 65504.0f)); \
            const half4 ds1_lo = half4(clamp(float4(as_type<char4>(s1_lo)) * d1, -65504.0f, 65504.0f)); \
            const half4 ds1_hi = half4(clamp(float4(as_type<char4>(s1_hi)) * d1, -65504.0f, 65504.0f)); \
            device const uchar* ql0 = bl0 + 64u * hi + l0; \
            device const uchar* ql1 = bl1 + 64u * hi + l1; \
            const int k_half = h_abs << 7; \
            { \
                uint l0a = 0u, l0b = 0u, l1a = 0u, l1b = 0u; \
                if (kFast || v0) { l0a = b64_rd32_u16(ql0); l0b = b64_rd32_u16(ql0 + 16u); } \
                if (kFast || v1) { l1a = b64_rd32_u16(ql1); l1b = b64_rd32_u16(ql1 + 16u); } \
                B64_Q6K_TK32_STEP(0, l0a, l0b, h0a, h0b, l1a, l1b, h1a, h1b, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y, k_half,      kFast, RUN_MACRO) \
                B64_Q6K_TK32_STEP(2, l0a, l0b, h0a, h0b, l1a, l1b, h1a, h1b, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y, k_half + 64, kFast, RUN_MACRO) \
            } \
            { \
                uint l0a = 0u, l0b = 0u, l1a = 0u, l1b = 0u; \
                if (kFast || v0) { l0a = b64_rd32_u16(ql0 + 32u); l0b = b64_rd32_u16(ql0 + 48u); } \
                if (kFast || v1) { l1a = b64_rd32_u16(ql1 + 32u); l1b = b64_rd32_u16(ql1 + 48u); } \
                B64_Q6K_TK32_STEP(1, l0a, l0b, h0a, h0b, l1a, l1b, h1a, h1b, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w, k_half + 32, kFast, RUN_MACRO) \
                B64_Q6K_TK32_STEP(3, l0a, l0b, h0a, h0b, l1a, l1b, h1a, h1b, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w, k_half + 96, kFast, RUN_MACRO) \
            } \
        } \
    }

#define B64_Q6K_TK32_MAIN(RUN_MACRO) \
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
        if (simd_all(lane_ok)) { \
            handled_fast = true; \
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0)); \
            const auto ix1 = rw.get_multidimensional_index(uint16_t(4)); \
            const int ncol0 = n0 + int(ix0[1]); \
            const int ncol1 = n0 + int(ix1[1]); \
            const uint l0 = uint(ix0[0]); \
            const uint l1 = uint(ix1[0]); \
            const bool v0 = full_n || (ncol0 < cur_no); \
            const bool v1 = full_n || (ncol1 < cur_no); \
            device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * a.row_bytes) : w_base; \
            device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * a.row_bytes) : w_base; \
            if (full_n && full_m) { B64_Q6K_TK32_LOOP(true,  RUN_MACRO) } \
            else                  { B64_Q6K_TK32_LOOP(false, RUN_MACRO) } \
        } \
    } \
    if (!handled_fast) { \
        B64_Q6K_FALLBACK_LOOP(32, RUN_MACRO) \
    }

#define B64_Q6K_TK64_STORE_RW(MODE_A) \
    if constexpr (MODE_A) { \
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
    }

#define B64_Q6K_TK64_LOOP(FAST_FULL, MODE_A, RUN_MACRO) \
    { \
        constexpr bool kFast = (FAST_FULL); \
        constexpr bool kModeA = (MODE_A); \
        for (int h_abs = h_start; h_abs < h_end; ++h_abs) { \
            const ulong sb_off = ulong(h_abs >> 1) * 210ul; \
            const uint hi = uint(h_abs & 1); \
            device const uchar* bl0 = wrow0 + sb_off; \
            device const uchar* bl1 = wrow1 + sb_off; \
            const float d0 = (kFast || v0) ? float(*reinterpret_cast<device const half*>(bl0 + 208u)) : 0.0f; \
            const float d1 = (kFast || v1) ? float(*reinterpret_cast<device const half*>(bl1 + 208u)) : 0.0f; \
            uint h0a = 0u, h0b = 0u, s0_lo = 0u, s0_hi = 0u; \
            uint h1a = 0u, h1b = 0u, s1_lo = 0u, s1_hi = 0u; \
            uint l0a = 0u, l0b = 0u, l0c = 0u, l0d = 0u; \
            uint l1a = 0u, l1b = 0u, l1c = 0u, l1d = 0u; \
            if (kFast || v0) { \
                device const uchar* ql0 = bl0 + 64u * hi + l0; \
                device const uchar* qh0 = bl0 + 128u + 32u * hi + l0; \
                l0a = b64_rd32_u16(ql0); \
                l0b = b64_rd32_u16(ql0 + 16u); \
                l0c = b64_rd32_u16(ql0 + 32u); \
                l0d = b64_rd32_u16(ql0 + 48u); \
                h0a = b64_rd32_u16(qh0); \
                h0b = b64_rd32_u16(qh0 + 16u); \
                s0_lo = b64_rd32_u16(bl0 + 192u + 8u * hi); \
                s0_hi = b64_rd32_u16(bl0 + 196u + 8u * hi); \
            } \
            if (kFast || v1) { \
                device const uchar* ql1 = bl1 + 64u * hi + l1; \
                device const uchar* qh1 = bl1 + 128u + 32u * hi + l1; \
                l1a = b64_rd32_u16(ql1); \
                l1b = b64_rd32_u16(ql1 + 16u); \
                l1c = b64_rd32_u16(ql1 + 32u); \
                l1d = b64_rd32_u16(ql1 + 48u); \
                h1a = b64_rd32_u16(qh1); \
                h1b = b64_rd32_u16(qh1 + 16u); \
                s1_lo = b64_rd32_u16(bl1 + 192u + 8u * hi); \
                s1_hi = b64_rd32_u16(bl1 + 196u + 8u * hi); \
            } \
            const half4 ds0_lo = half4(clamp(float4(as_type<char4>(s0_lo)) * d0, -65504.0f, 65504.0f)); \
            const half4 ds0_hi = half4(clamp(float4(as_type<char4>(s0_hi)) * d0, -65504.0f, 65504.0f)); \
            const half4 ds1_lo = half4(clamp(float4(as_type<char4>(s1_lo)) * d1, -65504.0f, 65504.0f)); \
            const half4 ds1_hi = half4(clamp(float4(as_type<char4>(s1_hi)) * d1, -65504.0f, 65504.0f)); \
            const int k_half = h_abs << 7; \
            { \
                half4 w0a, w0b, w0c, w0d, w1a, w1b, w1c, w1d; \
                b64_q6_decode_pair_h<0>(l0a, l0b, h0a, h0b, ds0_lo.x, ds0_lo.y, w0a, w0b); \
                b64_q6_decode_pair_h<1>(l0c, l0d, h0a, h0b, ds0_lo.z, ds0_lo.w, w0c, w0d); \
                b64_q6_decode_pair_h<0>(l1a, l1b, h1a, h1b, ds1_lo.x, ds1_lo.y, w1a, w1b); \
                b64_q6_decode_pair_h<1>(l1c, l1d, h1a, h1b, ds1_lo.z, ds1_lo.w, w1c, w1d); \
                B64_Q6K_TK64_STORE_RW(kModeA) \
                RUN_MACRO(k_half, kFast) \
            } \
            { \
                half4 w0a, w0b, w0c, w0d, w1a, w1b, w1c, w1d; \
                b64_q6_decode_pair_h<2>(l0a, l0b, h0a, h0b, ds0_hi.x, ds0_hi.y, w0a, w0b); \
                b64_q6_decode_pair_h<3>(l0c, l0d, h0a, h0b, ds0_hi.z, ds0_hi.w, w0c, w0d); \
                b64_q6_decode_pair_h<2>(l1a, l1b, h1a, h1b, ds1_hi.x, ds1_hi.y, w1a, w1b); \
                b64_q6_decode_pair_h<3>(l1c, l1d, h1a, h1b, ds1_hi.z, ds1_hi.w, w1c, w1d); \
                B64_Q6K_TK64_STORE_RW(kModeA) \
                RUN_MACRO(k_half + 64, kFast) \
            } \
        } \
    }

#define B64_Q6K_TK64_MAIN(RUN_MACRO) \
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
        const bool is_m1 = simd_all(lane_m1); \
        const bool is_m2 = (!is_m1) && simd_all(lane_m2); \
        if (is_m1 || is_m2) { \
            handled_fast = true; \
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0)); \
            const auto ix1 = is_m1 ? rw.get_multidimensional_index(uint16_t(4)) \
                                   : rw.get_multidimensional_index(uint16_t(16)); \
            const int ncol0 = n0 + int(ix0[1]); \
            const int ncol1 = n0 + int(ix1[1]); \
            const uint l0 = uint(ix0[0]); \
            const uint l1 = uint(ix1[0]); \
            const bool v0 = full_n || (ncol0 < cur_no); \
            const bool v1 = full_n || (ncol1 < cur_no); \
            device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * a.row_bytes) : w_base; \
            device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * a.row_bytes) : w_base; \
            if (is_m1) { \
                if (full_n && full_m) { B64_Q6K_TK64_LOOP(true,  true,  RUN_MACRO) } \
                else                  { B64_Q6K_TK64_LOOP(false, true,  RUN_MACRO) } \
            } else { \
                if (full_n && full_m) { B64_Q6K_TK64_LOOP(true,  false, RUN_MACRO) } \
                else                  { B64_Q6K_TK64_LOOP(false, false, RUN_MACRO) } \
            } \
        } \
    } \
    if (!handled_fast) { \
        B64_Q6K_FALLBACK_LOOP(64, RUN_MACRO) \
    }

template <int TM>
static inline void b64_q6k_sg1_body(constant DenseA10B64Args& a,
                                    device const uchar* w_base,
                                    device float* y_base,
                                    int n0, int cur_no, int r0, int rows_rem) {
    constexpr int TN = 16;
    constexpr int TK = 64;
    const int r_cnt0 = min(TM, rows_rem);
    const int h_start = 0;
    const int h_end = a.ni >> 7;
    device half* x_h = a.x_h;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        x_h, dextents<int32_t, 2>(a.ni, a.rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_ref = tX.slice(0, r0);
    auto acc0 = B64_MK_ACC(op, mA_ref, rw);
    const uint16_t acc_cap = acc0.get_capacity();
    for (uint16_t i = 0; i < acc_cap; ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
    }
    const uint16_t rw_cap = rw.get_capacity();
    const bool full_n = (n0 + TN <= cur_no);
    const bool full_m = (rows_rem >= TM);
    bool handled_fast = false;
#define B64_Q6K_RUN_1ACC(KK, FULL_M) \
    { auto _mA = tX.slice((KK), r0); op.run(_mA, rw, acc0); }
    B64_Q6K_TK64_MAIN(B64_Q6K_RUN_1ACC)
#undef B64_Q6K_RUN_1ACC
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY0(
        y_base + ulong(r0) * ulong(cur_no), dextents<int32_t, 2>(cur_no, r_cnt0));
    auto mY0 = tY0.slice(n0, 0);
    acc0.store(mY0);
}

template <int TM, int TK, int K_SG>
static inline void b64_q6k_ksg_body(constant DenseA10B64Args& a,
                                    uint3 tg, ushort sg, ushort lane,
                                    threadgroup float* red_flat) {
    constexpr int TN = 16;
    constexpr int STRIDE = TM * TN;
    B64_MAT_SELECT(TN, TM)
    const int r_cnt0 = min(TM, rows_rem);
    const int n_half = a.ni >> 7;
    const int h_start = (int(sg) * n_half) / K_SG;
    const int h_end = ((int(sg) + 1) * n_half) / K_SG;

    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    device half* x_h = a.x_h;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        x_h, dextents<int32_t, 2>(a.ni, a.rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_ref = tX.slice(0, r0);
    auto acc0 = B64_MK_ACC(op, mA_ref, rw);
    const uint16_t acc_cap = acc0.get_capacity();
    for (uint16_t i = 0; i < acc_cap; ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
    }
    const uint16_t rw_cap = rw.get_capacity();
    const bool full_n = (n0 + TN <= cur_no);
    const bool full_m = (rows_rem >= TM);
    bool handled_fast = false;

#define B64_Q6K_RUN_1ACC(KK, FULL_M) \
    { auto _mA = tX.slice((KK), r0); op.run(_mA, rw, acc0); }
    if constexpr (TK == 32) {
        B64_Q6K_TK32_MAIN(B64_Q6K_RUN_1ACC)
    } else {
        B64_Q6K_TK64_MAIN(B64_Q6K_RUN_1ACC)
    }
#undef B64_Q6K_RUN_1ACC

    device float* y_base = a.y[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red_flat + int(sg) * STRIDE, dextents<int32_t, 2>(TN, TM));
    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tid = int(sg) * 32 + int(lane);
    const int tot = r_cnt0 * TN;
    for (int idx = tid; idx < tot; idx += K_SG * 32) {
        const int r = idx >> 4;
        const int f = idx & 15;
        if (n0 + f < cur_no) {
            float s = 0.0f;
            if constexpr (K_SG == 8) {
                s = ((red_flat[0 * STRIDE + idx] + red_flat[1 * STRIDE + idx]) +
                     (red_flat[2 * STRIDE + idx] + red_flat[3 * STRIDE + idx])) +
                    ((red_flat[4 * STRIDE + idx] + red_flat[5 * STRIDE + idx]) +
                     (red_flat[6 * STRIDE + idx] + red_flat[7 * STRIDE + idx]));
            } else if constexpr (K_SG == 4) {
                s = (red_flat[0 * STRIDE + idx] + red_flat[1 * STRIDE + idx]) +
                    (red_flat[2 * STRIDE + idx] + red_flat[3 * STRIDE + idx]);
            } else {
                s = red_flat[0 * STRIDE + idx] + red_flat[1 * STRIDE + idx];
            }
            y_base[ulong(r0 + r) * ulong(cur_no) + ulong(n0 + f)] = s;
        }
    }
}

kernel void poly_a10_b64_2x32_k8_q6_K(constant DenseA10B64Args& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 32;
    constexpr int TN = 16;
    constexpr int TK = 32;
    constexpr int K_SG = 8;
    constexpr int TILE_M = 64;

    B64_MAT_SELECT(TN, TILE_M)
    const int r_cnt0 = min(TM, rows_rem);
    const int r_cnt1 = max(0, min(TM, rows_rem - TM));

    alignas(16) threadgroup float red[K_SG][TM * TN];
    const int n_half = a.ni >> 7;
    const int h_start = (int(sg) * n_half) / K_SG;
    const int h_end = ((int(sg) + 1) * n_half) / K_SG;

    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    device half* x_h = a.x_h;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        x_h, dextents<int32_t, 2>(a.ni, a.rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_ref = tX.slice(0, r0);
    auto acc0 = B64_MK_ACC(op, mA_ref, rw);
    auto acc1 = B64_MK_ACC(op, mA_ref, rw);

    const uint16_t acc_cap = acc0.get_capacity();
    for (uint16_t i = 0; i < acc_cap; ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
    }

    const uint16_t rw_cap = rw.get_capacity();
    const bool full_n = (n0 + TN <= cur_no);
    const bool full_m = (rows_rem >= TILE_M);
    bool handled_fast = false;

#define B64_Q6K_RUN_2ACC(KK, FULL_M) \
    { auto _mA = tX.slice((KK), r0); op.run(_mA, rw, acc0); } \
    if ((FULL_M) || r_cnt1 > 0) { auto _mA = tX.slice((KK), r0 + TM); op.run(_mA, rw, acc1); }

    B64_Q6K_TK32_MAIN(B64_Q6K_RUN_2ACC)
#undef B64_Q6K_RUN_2ACC

    device float* y_base = a.y[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    const int tid = int(sg) * 32 + int(lane);

    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int tot = r_cnt0 * TN;
        for (int idx = tid; idx < tot; idx += K_SG * 32) {
            const int r = idx >> 4;
            const int f = idx & 15;
            if (n0 + f < cur_no) {
                const float s = ((red[0][idx] + red[1][idx]) + (red[2][idx] + red[3][idx])) +
                                ((red[4][idx] + red[5][idx]) + (red[6][idx] + red[7][idx]));
                y_base[ulong(r0 + r) * ulong(cur_no) + ulong(n0 + f)] = s;
            }
        }
    }
    if (r_cnt1 > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int tot = r_cnt1 * TN;
        for (int idx = tid; idx < tot; idx += K_SG * 32) {
            const int r = idx >> 4;
            const int f = idx & 15;
            if (n0 + f < cur_no) {
                const float s = ((red[0][idx] + red[1][idx]) + (red[2][idx] + red[3][idx])) +
                                ((red[4][idx] + red[5][idx]) + (red[6][idx] + red[7][idx]));
                y_base[ulong(r0 + TM + r) * ulong(cur_no) + ulong(n0 + f)] = s;
            }
        }
    }
}

kernel void poly_a10_b64_1x64_k64_sg1_q6_K(constant DenseA10B64Args& a [[buffer(0)]],
                                           uint3 tg [[threadgroup_position_in_grid]],
                                           ushort sg [[simdgroup_index_in_threadgroup]],
                                           ushort lane [[thread_index_in_simdgroup]]) {
    (void) sg;
    (void) lane;
    B64_MAT_SELECT(16, 64)
    b64_q6k_sg1_body<64>(a, static_cast<device const uchar*>(a.w[j]), a.y[j], n0, cur_no, r0, rows_rem);
}

kernel void poly_a10_b64_64_or_32_k64_sg1_q6_K(constant DenseA10B64Args& a [[buffer(0)]],
                                               uint3 tg [[threadgroup_position_in_grid]],
                                               ushort sg [[simdgroup_index_in_threadgroup]],
                                               ushort lane [[thread_index_in_simdgroup]]) {
    (void) sg;
    (void) lane;
    B64_MAT_SELECT(16, 64)
    if (rows_rem <= 32) {
        b64_q6k_sg1_body<32>(a, static_cast<device const uchar*>(a.w[j]), a.y[j], n0, cur_no, r0, rows_rem);
    } else {
        b64_q6k_sg1_body<64>(a, static_cast<device const uchar*>(a.w[j]), a.y[j], n0, cur_no, r0, rows_rem);
    }
}

kernel void poly_a10_b64_1x64_k8_q6_K(constant DenseA10B64Args& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float red[8 * 64 * 16];
    b64_q6k_ksg_body<64, 32, 8>(a, tg, sg, lane, red);
}

kernel void poly_a10_b64_1x32_k64_sg4_q6_K(constant DenseA10B64Args& a [[buffer(0)]],
                                           uint3 tg [[threadgroup_position_in_grid]],
                                           ushort sg [[simdgroup_index_in_threadgroup]],
                                           ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float red[4 * 32 * 16];
    b64_q6k_ksg_body<32, 64, 4>(a, tg, sg, lane, red);
}

kernel void poly_a10_b64_1x64_k64_sg4_q6_K(constant DenseA10B64Args& a [[buffer(0)]],
                                           uint3 tg [[threadgroup_position_in_grid]],
                                           ushort sg [[simdgroup_index_in_threadgroup]],
                                           ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float red[4 * 64 * 16];
    b64_q6k_ksg_body<64, 64, 4>(a, tg, sg, lane, red);
}

kernel void poly_a10_b64_1x64_k2_q6_K(constant DenseA10B64Args& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float red[2 * 64 * 16];
    b64_q6k_ksg_body<64, 32, 2>(a, tg, sg, lane, red);
}

#undef B64_Q6K_TK64_MAIN
#undef B64_Q6K_TK64_LOOP
#undef B64_Q6K_TK64_STORE_RW
#undef B64_Q6K_TK32_MAIN
#undef B64_Q6K_TK32_LOOP
#undef B64_Q6K_TK32_STEP
#undef B64_Q6K_FALLBACK_LOOP
#undef B64_MK_ACC
#undef B64_MAT_SELECT
