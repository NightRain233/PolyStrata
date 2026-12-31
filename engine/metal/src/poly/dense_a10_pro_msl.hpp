// metal/src/poly/dense_a10_pro_msl.hpp - Embedded Metal 4 MPP companion source for verified
// apple10-64g+ (16..24 GPU cores, >= 64 GiB) TileQ8_0_K8 4-bucket dense decode GEMM and
// fused Shared-Expert Gate+Up+SwiGLU -> FP16 kernels (TN=16, 0 B extra weight VRAM).
//
// Embedded as a raw string literal so zero CMakeLists.txt changes or runtime file I/O are needed;
// compiled lazily into library "poly_dense_a10_pro" (fast_math=true) ONLY on verified apple10-64g+
// when metal_dense_a10_b64_enabled() is ON (0 compile cost on apple10-ultra-96g+, Apple9,
// unmeasured tiers, AUTOTUNE=0, or FORCE_M3=1).
#pragma once

namespace strata::poly::metal_detail {

inline constexpr const char kDenseA10ProMsl[] = R"MSL(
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

struct DenseA10ShGuArgs {
    device const void* w_gate;
    device const void* w_up;
    device half* x_h;
    device half* out_h;
    ulong row_bytes;
    int ni;
    int n_ff;
    int rows;
    float clamp_limit;
    uint pad0;
    uint pad1;
};
static_assert(sizeof(DenseA10ShGuArgs) == 64, "DenseA10ShGuArgs size mismatch");
static_assert(sizeof(DenseA10ShGuArgs) <= 512, "DenseA10ShGuArgs exceeds 512B limit");

static inline half a10_pro_q8_k8_elem(device const uchar* w_base, ulong row_bytes,
                                      int ni, int cur_no, int n_col, int k_abs) {
    if (n_col >= cur_no || k_abs >= ni) return 0.0h;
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
    return half(as_type<char4>(word)[bi]) *
           reinterpret_cast<device const half*>(tile + 16)[blk & 7];
}

// Host sanitizes non-finite or <= 0 clamp_limit to 0.0f so fast_math cannot mis-fold isfinite().
static inline half a10_pro_swiglu_clamp_h(float g, float u, float clamp_limit) {
    if (clamp_limit > 0.0f) {
        g = min(g, clamp_limit);
        u = clamp(u, -clamp_limit, clamp_limit);
    }
    const float gc = max(g, -80.0f);
    const float sig = (g > -80.0f) ? (g / (1.0f + exp(-gc))) : 0.0f;
    return half(clamp(sig * u, -65504.0f, 65504.0f));
}

#define PRO_MK_ACC(OP, MA_REF, RW) \
    (OP).template get_destination_cooperative_tensor< \
        __tensor_ops_detail::__remove_addrspace_t<decltype((MA_REF))>, \
        __tensor_ops_detail::__remove_addrspace_t<decltype((RW))>, float>()

#define PRO_FALLBACK_LOOP(TK_VAL, RUN_MACRO) \
    for (int k0 = k_start; k0 < k_end; k0 += (TK_VAL)) { \
        for (uint16_t i = 0; i < rw_cap; ++i) { \
            if (rw.is_valid_element(i)) { \
                const auto ix = rw.get_multidimensional_index(i); \
                rw[i] = a10_pro_q8_k8_elem(w_base, a.row_bytes, a.ni, cur_no, \
                                           n0 + int(ix[1]), k0 + int(ix[0])); \
            } \
        } \
        RUN_MACRO(k0, false) \
    }

#define PRO_Q8_LD2(P_ABS, U0, U1, D0, D1) \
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
            if (v0) { (U0) = _t0[4u * _p + q0]; (D0) = reinterpret_cast<device const half2*>(_t0 + 16)[_p]; } \
            if (v1) { (U1) = _t1[4u * _p + q1]; (D1) = reinterpret_cast<device const half2*>(_t1 + 16)[_p]; } \
        } \
    }

#define PRO_TN16_TK32_PIPE(FAST_FULL, RUN_MACRO) \
    { \
        constexpr bool kFast = (FAST_FULL); \
        if (p_start < p_end) { \
            uint4 u0 = uint4(0u), u1 = uint4(0u); \
            half2 d0 = half2(0.0h), d1 = half2(0.0h); \
            PRO_Q8_LD2(p_start, u0, u1, d0, d1) \
            for (int p_abs = p_start; p_abs < p_end; ++p_abs) { \
                uint4 u0_n = uint4(0u), u1_n = uint4(0u); \
                half2 d0_n = half2(0.0h), d1_n = half2(0.0h); \
                if (p_abs + 1 < p_end) { PRO_Q8_LD2(p_abs + 1, u0_n, u1_n, d0_n, d1_n) } \
                { \
                    const half4 w0a = half4(as_type<char4>(u0.x)) * d0.x; \
                    const half4 w0b = half4(as_type<char4>(u0.y)) * d0.x; \
                    const half4 w1a = half4(as_type<char4>(u1.x)) * d1.x; \
                    const half4 w1b = half4(as_type<char4>(u1.y)) * d1.x; \
                    rw[ 0]=w0a.x; rw[ 1]=w0a.y; rw[ 2]=w0a.z; rw[ 3]=w0a.w; \
                    rw[ 8]=w0b.x; rw[ 9]=w0b.y; rw[10]=w0b.z; rw[11]=w0b.w; \
                    rw[ 4]=w1a.x; rw[ 5]=w1a.y; rw[ 6]=w1a.z; rw[ 7]=w1a.w; \
                    rw[12]=w1b.x; rw[13]=w1b.y; rw[14]=w1b.z; rw[15]=w1b.w; \
                    RUN_MACRO(p_abs << 6, kFast) \
                } \
                { \
                    const half4 w0a = half4(as_type<char4>(u0.z)) * d0.y; \
                    const half4 w0b = half4(as_type<char4>(u0.w)) * d0.y; \
                    const half4 w1a = half4(as_type<char4>(u1.z)) * d1.y; \
                    const half4 w1b = half4(as_type<char4>(u1.w)) * d1.y; \
                    rw[ 0]=w0a.x; rw[ 1]=w0a.y; rw[ 2]=w0a.z; rw[ 3]=w0a.w; \
                    rw[ 8]=w0b.x; rw[ 9]=w0b.y; rw[10]=w0b.z; rw[11]=w0b.w; \
                    rw[ 4]=w1a.x; rw[ 5]=w1a.y; rw[ 6]=w1a.z; rw[ 7]=w1a.w; \
                    rw[12]=w1b.x; rw[13]=w1b.y; rw[14]=w1b.z; rw[15]=w1b.w; \
                    RUN_MACRO((p_abs << 6) + 32, kFast) \
                } \
                u0 = u0_n; u1 = u1_n; d0 = d0_n; d1 = d1_n; \
            } \
        } \
    }

#define PRO_TN16_TK32_MAIN(RUN_MACRO) \
    { \
        bool lane_ok = (rw_cap == 16); \
        for (uint16_t i = 0; i < 16 && lane_ok; ++i) lane_ok = rw.is_valid_element(i); \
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
            const int p_end   = k_end   >> 6; \
            if (full_n && full_m) { PRO_TN16_TK32_PIPE(true,  RUN_MACRO) } \
            else                  { PRO_TN16_TK32_PIPE(false, RUN_MACRO) } \
        } \
    } \
    if (!handled_fast) { PRO_FALLBACK_LOOP(32, RUN_MACRO) }

#define PRO_TN16_TK64_PIPE(FAST_FULL, MODE_A, RUN_MACRO) \
    { \
        constexpr bool kFast  = (FAST_FULL); \
        constexpr bool kModeA = (MODE_A); \
        if (p_start < p_end) { \
            uint4 u0 = uint4(0u), u1 = uint4(0u); \
            half2 d0 = half2(0.0h), d1 = half2(0.0h); \
            PRO_Q8_LD2(p_start, u0, u1, d0, d1) \
            for (int p_abs = p_start; p_abs < p_end; ++p_abs) { \
                uint4 u0_n = uint4(0u), u1_n = uint4(0u); \
                half2 d0_n = half2(0.0h), d1_n = half2(0.0h); \
                if (p_abs + 1 < p_end) { PRO_Q8_LD2(p_abs + 1, u0_n, u1_n, d0_n, d1_n) } \
                const half4 w0a = half4(as_type<char4>(u0.x)) * d0.x; \
                const half4 w0b = half4(as_type<char4>(u0.y)) * d0.x; \
                const half4 w0c = half4(as_type<char4>(u0.z)) * d0.y; \
                const half4 w0d = half4(as_type<char4>(u0.w)) * d0.y; \
                const half4 w1a = half4(as_type<char4>(u1.x)) * d1.x; \
                const half4 w1b = half4(as_type<char4>(u1.y)) * d1.x; \
                const half4 w1c = half4(as_type<char4>(u1.z)) * d1.y; \
                const half4 w1d = half4(as_type<char4>(u1.w)) * d1.y; \
                if constexpr (kModeA) { \
                    rw[ 0]=w0a.x; rw[ 1]=w0a.y; rw[ 2]=w0a.z; rw[ 3]=w0a.w; \
                    rw[ 8]=w0b.x; rw[ 9]=w0b.y; rw[10]=w0b.z; rw[11]=w0b.w; \
                    rw[16]=w0c.x; rw[17]=w0c.y; rw[18]=w0c.z; rw[19]=w0c.w; \
                    rw[24]=w0d.x; rw[25]=w0d.y; rw[26]=w0d.z; rw[27]=w0d.w; \
                    rw[ 4]=w1a.x; rw[ 5]=w1a.y; rw[ 6]=w1a.z; rw[ 7]=w1a.w; \
                    rw[12]=w1b.x; rw[13]=w1b.y; rw[14]=w1b.z; rw[15]=w1b.w; \
                    rw[20]=w1c.x; rw[21]=w1c.y; rw[22]=w1c.z; rw[23]=w1c.w; \
                    rw[28]=w1d.x; rw[29]=w1d.y; rw[30]=w1d.z; rw[31]=w1d.w; \
                } else { \
                    rw[ 0]=w0a.x; rw[ 1]=w0a.y; rw[ 2]=w0a.z; rw[ 3]=w0a.w; \
                    rw[ 4]=w0b.x; rw[ 5]=w0b.y; rw[ 6]=w0b.z; rw[ 7]=w0b.w; \
                    rw[ 8]=w0c.x; rw[ 9]=w0c.y; rw[10]=w0c.z; rw[11]=w0c.w; \
                    rw[12]=w0d.x; rw[13]=w0d.y; rw[14]=w0d.z; rw[15]=w0d.w; \
                    rw[16]=w1a.x; rw[17]=w1a.y; rw[18]=w1a.z; rw[19]=w1a.w; \
                    rw[20]=w1b.x; rw[21]=w1b.y; rw[22]=w1b.z; rw[23]=w1b.w; \
                    rw[24]=w1c.x; rw[25]=w1c.y; rw[26]=w1c.z; rw[27]=w1c.w; \
                    rw[28]=w1d.x; rw[29]=w1d.y; rw[30]=w1d.z; rw[31]=w1d.w; \
                } \
                RUN_MACRO(p_abs << 6, kFast) \
                u0 = u0_n; u1 = u1_n; d0 = d0_n; d1 = d1_n; \
            } \
        } \
    }

#define PRO_TN16_TK64_MAIN(RUN_MACRO) \
    { \
        bool all_k4 = (rw_cap == 32); \
        if (all_k4) { \
            for (uint16_t g = 0; g < 8 && all_k4; ++g) { \
                if (!rw.is_valid_element(uint16_t(g * 4))) { all_k4 = false; break; } \
                const auto b = rw.get_multidimensional_index(uint16_t(g * 4)); \
                all_k4 = ((b[0] & 3) == 0); \
                for (uint16_t sub = 1; sub < 4 && all_k4; ++sub) { \
                    if (!rw.is_valid_element(uint16_t(g * 4 + sub))) { all_k4 = false; break; } \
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
            const int p_end   = k_end   >> 6; \
            if (is_m1) { \
                if (full_n && full_m) { PRO_TN16_TK64_PIPE(true,  true,  RUN_MACRO) } \
                else                  { PRO_TN16_TK64_PIPE(false, true,  RUN_MACRO) } \
            } else { \
                if (full_n && full_m) { PRO_TN16_TK64_PIPE(true,  false, RUN_MACRO) } \
                else                  { PRO_TN16_TK64_PIPE(false, false, RUN_MACRO) } \
            } \
        } else if (is_m3) { \
            handled_fast = true; \
            device const uchar* wr[8]; uint qg[8]; uint sg_k[8]; bool vg[8]; \
            for (uint16_t g = 0; g < 8; ++g) { \
                const auto ix = rw.get_multidimensional_index(uint16_t(g * 4)); \
                const int nc = n0 + int(ix[1]); \
                vg[g] = full_n || (nc < cur_no); \
                wr[g] = vg[g] ? (w_base + ulong(nc) * a.row_bytes) : w_base; \
                qg[g] = uint(ix[0] & 15) >> 2u; \
                sg_k[g] = uint(ix[0] >> 4) & 3u; \
            } \
            const int p_start = k_start >> 6; \
            const int p_end   = k_end   >> 6; \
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
                RUN_MACRO(p_abs << 6, false) \
            } \
        } \
    } \
    if (!handled_fast) { PRO_FALLBACK_LOOP(64, RUN_MACRO) }

// =================================================================================================
// 1) Pro Dense b64 Kernels (TN=16, M_ACC=1, K_SG in {2, 4}, TGSM <= 8 KiB)
//    TG-uniform barriers before/after acc0.store(tRed) (A10U-L55); epilogue tile metadata
//    recomputed from tg + constant args after barriers (A10U-L131 / A10P-L38, 0 B extra TGSM).
// =================================================================================================
template <int TM, int TK, int K_SG>
kernel void a10_pro_b64_1xm_ksg_t(constant DenseA10B64Args& a [[buffer(0)]],
                                  uint3 tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TN = 16;
    static_assert(K_SG == 2 || K_SG == 4, "Pro dense K_SG must be 2 or 4");
    static_assert(K_SG * TM * TN * sizeof(float) <= 16384, "Pro dense TGSM exceeds 16 KiB");

    int j = 0;
    int n0 = int(tg.x) * TN;
    if (a.count > 1) {
        for (; j + 1 < a.count && tg.x >= a.tile_off[j + 1]; ++j) {}
        n0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (n0 >= cur_no) return;
    const int r0 = int(tg.z) * TM;
    const int rows_rem = a.rows - r0;
    if (rows_rem <= 0) return;

    alignas(16) threadgroup float red[K_SG][TM * TN];
    const int n_blks = a.ni >> 5;
    const int k_start = ((int(sg) * n_blks) / K_SG) << 5;
    const int k_end   = (((int(sg) + 1) * n_blks) / K_SG) << 5;

    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        a.x_h, dextents<int32_t, 2>(a.ni, a.rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_ref = tX.slice(0, r0);
    auto acc0 = PRO_MK_ACC(op, mA_ref, rw);
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
    }

    const uint16_t rw_cap = rw.get_capacity();
    const bool full_n = (n0 + TN <= cur_no);
    const bool full_m = (rows_rem >= TM);
    const bool k64_aligned = (((k_start | k_end) & 63) == 0);
    bool handled_fast = false;

#define PRO_DENSE_RUN(KK, FULL_M) { auto _mA = tX.slice((KK), r0); op.run(_mA, rw, acc0); }
    if constexpr (TK == 64) { PRO_TN16_TK64_MAIN(PRO_DENSE_RUN) }
    else                    { PRO_TN16_TK32_MAIN(PRO_DENSE_RUN) }
#undef PRO_DENSE_RUN

    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Recompute epilogue tile coordinates from tg + constant args (A10U-L131 / A10P-L38 safety).
    int ep_j = 0;
    int ep_n0 = int(tg.x) * TN;
    if (a.count > 1) {
        for (; ep_j + 1 < a.count && tg.x >= a.tile_off[ep_j + 1]; ++ep_j) {}
        ep_n0 = int(tg.x - a.tile_off[ep_j]) * TN;
    }
    const int ep_no = int(a.no[ep_j]);
    const int ep_r0 = int(tg.z) * TM;
    const int ep_tr = min(TM, a.rows - ep_r0);
    device float* y_base = a.y[ep_j];

    const int tid = int(sg) * 32 + int(lane);
    const int tot = ep_tr * TN;
    for (int idx = tid; idx < tot; idx += K_SG * 32) {
        const int r = idx >> 4;
        const int f = idx & 15;
        if (ep_n0 + f < ep_no) {
            float s = red[0][idx] + red[1][idx];
            if constexpr (K_SG == 4) s += (red[2][idx] + red[3][idx]);
            y_base[ulong(ep_r0 + r) * ulong(ep_no) + ulong(ep_n0 + f)] = s;
        }
    }
}

template [[host_name("poly_a10_b64_1x32_k32_sg4")]]
kernel decltype(a10_pro_b64_1xm_ksg_t<32, 32, 4>) a10_pro_b64_1xm_ksg_t<32, 32, 4>;

template [[host_name("poly_a10_b64_1x32_k32_sg2")]]
kernel decltype(a10_pro_b64_1xm_ksg_t<32, 32, 2>) a10_pro_b64_1xm_ksg_t<32, 32, 2>;

template [[host_name("poly_a10_b64_1x64_k64_sg2")]]
kernel decltype(a10_pro_b64_1xm_ksg_t<64, 64, 2>) a10_pro_b64_1xm_ksg_t<64, 64, 2>;

// =================================================================================================
// 2) Pro Fused Shared-Expert Gate+Up+SwiGLU(clamp) -> FP16 Kernels (TN=16, TK=64, K_HALF=4, 256 thr)
//    SGs [0..3] accumulate w_gate, SGs [4..7] accumulate w_up; zero FP32 HBM intermediate.
//    TGSM: TM=16 -> 8 KiB, TM=32 -> 16 KiB, TM=64 -> 32 KiB (parity-proven exact Gate 0 reduction;
//    epilogue metadata recomputed from tg + constant args so 0 B extra TGSM is consumed).
// =================================================================================================
template <int TM>
kernel void a10_pro_sh_gu_f16_1xm_k8_t(constant DenseA10ShGuArgs& a [[buffer(0)]],
                                       uint3 tg [[threadgroup_position_in_grid]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TN       = 16;
    constexpr int TK       = 64;
    constexpr int K_HALF   = 4;
    constexpr int K_SG_TOT = 2 * K_HALF;
    static_assert(K_SG_TOT * TM * TN * sizeof(float) <= (TM <= 32 ? 16384 : 32768),
                  "Pro sh_gu TGSM exceeds limit");

    const int n0 = int(tg.x) * TN;
    const int cur_no = a.n_ff;
    if (n0 >= cur_no) return;
    const int r0 = int(tg.z) * TM;
    const int rows_rem = a.rows - r0;
    if (rows_rem <= 0) return;

    alignas(16) threadgroup float red[K_SG_TOT][TM * TN];

    const bool is_up = (int(sg) >= K_HALF);
    const int ksg = is_up ? (int(sg) - K_HALF) : int(sg);
    const int n_blks = a.ni >> 5;
    const int k_start = ((ksg * n_blks) / K_HALF) << 5;
    const int k_end   = (((ksg + 1) * n_blks) / K_HALF) << 5;

    device const uchar* w_base = static_cast<device const uchar*>(is_up ? a.w_up : a.w_gate);
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        a.x_h, dextents<int32_t, 2>(a.ni, a.rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_ref = tX.slice(0, r0);
    auto acc0 = PRO_MK_ACC(op, mA_ref, rw);
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
    }

    const uint16_t rw_cap = rw.get_capacity();
    const bool full_n = (n0 + TN <= cur_no);
    const bool full_m = (rows_rem >= TM);
    const bool k64_aligned = (((k_start | k_end) & 63) == 0);
    bool handled_fast = false;

#define PRO_SH_RUN(KK, FULL_M) { auto _mA = tX.slice((KK), r0); op.run(_mA, rw, acc0); }
    PRO_TN16_TK64_MAIN(PRO_SH_RUN)
#undef PRO_SH_RUN

    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Recompute epilogue tile coordinates from tg + constant args (A10U-L131 / A10P-L38 safety).
    const int ep_n0 = int(tg.x) * TN;
    const int ep_no = a.n_ff;
    const int ep_r0 = int(tg.z) * TM;
    const int ep_tr = min(TM, a.rows - ep_r0);
    device half* out_h = a.out_h;
    const float clim = a.clamp_limit;

    const int tid = int(sg) * 32 + int(lane);
    const int tot = ep_tr * TN;
    for (int idx = tid; idx < tot; idx += K_SG_TOT * 32) {
        const int r = idx >> 4;
        const int f = idx & 15;
        if (ep_n0 + f < ep_no) {
            const float gv = (red[0][idx] + red[1][idx]) + (red[2][idx] + red[3][idx]);
            const float uv = (red[4][idx] + red[5][idx]) + (red[6][idx] + red[7][idx]);
            out_h[ulong(ep_r0 + r) * ulong(ep_no) + ulong(ep_n0 + f)] =
                a10_pro_swiglu_clamp_h(gv, uv, clim);
        }
    }
}

template [[host_name("poly_a10_sh_gu_f16_1x16_tn16_k8")]]
kernel decltype(a10_pro_sh_gu_f16_1xm_k8_t<16>) a10_pro_sh_gu_f16_1xm_k8_t<16>;

template [[host_name("poly_a10_sh_gu_f16_1x32_tn16_k8")]]
kernel decltype(a10_pro_sh_gu_f16_1xm_k8_t<32>) a10_pro_sh_gu_f16_1xm_k8_t<32>;

template [[host_name("poly_a10_sh_gu_f16_1x64_tn16_k8")]]
kernel decltype(a10_pro_sh_gu_f16_1xm_k8_t<64>) a10_pro_sh_gu_f16_1xm_k8_t<64>;

#undef PRO_TN16_TK64_MAIN
#undef PRO_TN16_TK64_PIPE
#undef PRO_TN16_TK32_MAIN
#undef PRO_TN16_TK32_PIPE
#undef PRO_Q8_LD2
#undef PRO_FALLBACK_LOOP
#undef PRO_MK_ACC
)MSL";

}  // namespace strata::poly::metal_detail
