// metal/src/poly/dense_a10_q4k_n16_msl.hpp - Embedded Metal 4 MPP source for 0-VRAM TileQ4K_N16
// Apple10 dense GEMV (M=1 register-direct m1_dot), zero-TGSM rw-NAX GEMM (M=2..64), fused
// Gate+Up+SwiGLU -> FP16 (M=1..64), and coalesced TileQ4K_N16 -> FP16 slice dequant kernels.
//
// Embedded as a raw string literal so zero CMakeLists.txt changes or runtime file I/O are needed;
// compiled lazily into library "poly_dense_a10_q4k_n16" (fast_math=true) ONLY when explicitly
// invoked (0 compile cost and 0 scratch bytes when unused).
#pragma once

namespace strata::poly::metal_detail {

inline constexpr const char kDenseA10Q4kN16Msl[] = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct DenseA10Q4kN16Args {
    device const void* x_h;       // half[rows, ni] (8B aligned)
    device const void* w[8];      // up to 8 TileQ4K_N16 weight matrices [no[j], ni] (16B aligned, no[j] % 16 == 0)
    device void* y[8];            // up to 8 FP32 outputs [rows, no[j]]
    ulong row_bytes;              // (ni / 256) * 144
    uint no[8];
    uint tile_off[9];             // prefix sum of no[j] / 16
    int ni;
    int rows;
    int count;
    float scale;
    uint pad;
};
static_assert(sizeof(DenseA10Q4kN16Args) == 232, "DenseA10Q4kN16Args size mismatch");

struct DenseA10Q4kN16GuArgs {
    device const void* x_h;       // half[rows, ni] (8B aligned)
    device const void* w_gate;    // TileQ4K_N16[n_ff, ni] (16B aligned, n_ff % 16 == 0)
    device const void* w_up;      // TileQ4K_N16[n_ff, ni] (16B aligned, n_ff % 16 == 0)
    device void* out_f16;         // half[rows, n_ff]
    device void* out_f32;         // optional float[rows, n_ff] (may be nullptr)
    ulong row_bytes;              // (ni / 256) * 144
    int ni;
    int n_ff;
    int rows;
    uint pad;
};
static_assert(sizeof(DenseA10Q4kN16GuArgs) == 64, "DenseA10Q4kN16GuArgs size mismatch");

struct DenseA10Q4kN16DqArgs {
    device const void* w_n16;     // TileQ4K_N16[no_full, ni] (16B aligned)
    device void* dst_f16;         // row-major half[n_slice, ni] (16B aligned)
    int ni;
    int n_slice;
    int tile_g0;                  // starting 16-row stripe index = n0 / 16
    int pad;
};
static_assert(sizeof(DenseA10Q4kN16DqArgs) == 32, "DenseA10Q4kN16DqArgs size mismatch");

static inline half n16_hsat(float v) {
    return half(clamp(v, -65504.0f, 65504.0f));
}

static inline float n16_swiglu(float g, float u) {
    const float gc = max(g, -80.0f);
    const float sig = (g > -80.0f) ? (g / (1.0f + exp(-gc))) : 0.0f;
    return sig * u;
}

static inline uint4 n16_pack_h8(half4 lo, half4 hi) {
    return uint4(as_type<uint>(lo.xy), as_type<uint>(lo.zw),
                 as_type<uint>(hi.xy), as_type<uint>(hi.zw));
}

// IEEE-754 FP16 magic-bias 0x6400 (1024.0h) nibble decode (0-ULP bit-exact for all n in 0..15):
// eliminates uchar->half i2f instructions in inner Q4_K decode loops.
static inline half4 n16_u32_lo_nib_h4(uint q) {
    const half2 p02 = as_type<half2>((q & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 p13 = as_type<half2>(((q >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    return half4(p02.x, p13.x, p02.y, p13.y);
}

static inline half4 n16_u32_hi_nib_h4(uint q) {
    const half2 p02 = as_type<half2>(((q >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 p13 = as_type<half2>(((q >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    return half4(p02.x, p13.x, p02.y, p13.y);
}

// Clamp unpacked scales to FP16 range in FP32 to guarantee zero FP16 overflow.
static inline void a10_unpack_k45_scales_u4(uint4 h,
                                            thread half4& d_lo, thread half4& d_hi,
                                            thread half4& nm_lo, thread half4& nm_hi) {
    const half2 dd = as_type<half2>(h.x);
    const float df = float(dd.x);
    const float dmf = float(dd.y);
    const uint s0 = h.y, s1 = h.z, s2 = h.w;
    const uint sc_lo4 = s0 & 0x3F3F3F3Fu;
    const uint mn_lo4 = s1 & 0x3F3F3F3Fu;
    const uint sc_hi4 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2u) & 0x30303030u);
    const uint mn_hi4 = ((s2 >> 4u) & 0x0F0F0F0Fu) | ((s1 >> 2u) & 0x30303030u);
    d_lo  = half4(clamp(float4(as_type<uchar4>(sc_lo4)) * df, -65504.0f, 65504.0f));
    d_hi  = half4(clamp(float4(as_type<uchar4>(sc_hi4)) * df, -65504.0f, 65504.0f));
    nm_lo = half4(clamp(-(float4(as_type<uchar4>(mn_lo4)) * dmf), -65504.0f, 65504.0f));
    nm_hi = half4(clamp(-(float4(as_type<uchar4>(mn_hi4)) * dmf), -65504.0f, 65504.0f));
}

// Scalar TileQ4K_N16 decoder for cooperative-tensor layout fallback.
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
    half4 d_lo, d_hi, nm_lo, nm_hi;
    a10_unpack_k45_scales_u4(tile[n], d_lo, d_hi, nm_lo, nm_hi);
    const uint sub = 2u * c + hi32;
    const half dl = (sub < 4u) ? d_lo[sub] : d_hi[sub - 4u];
    const half nm = (sub < 4u) ? nm_lo[sub] : nm_hi[sub - 4u];
    const uint4 qu = tile[16u + 32u * c + slot];
    const uint w = (side == 0u) ? ((is16 == 0u) ? qu.x : qu.y) : ((is16 == 0u) ? qu.z : qu.w);
    const uint nib = ((w >> (8u * b)) >> (hi32 ? 4u : 0u)) & 0xFu;
    return fma(half(nib), dl, nm);
}

// =================================================================================================
// Section 1: M == 1 Register-Direct m1_dot (Dedicated PSOs, strictly isolated from NAX rw: A10U-L131)
// =================================================================================================

#define N16_M1_DOT_ACC_STEP(SB, C, W0A, W0B, W0C, W0D, W1A, W1B, W1C, W1D) \
    do { \
        const ulong _kb4 = ulong(((SB) * 256 + (C) * 64) >> 2) + ulong(_q); \
        const float4 _x0 = float4(_xr[_kb4 +  0ul]); \
        const float4 _x1 = float4(_xr[_kb4 +  4ul]); \
        const float4 _x2 = float4(_xr[_kb4 +  8ul]); \
        const float4 _x3 = float4(_xr[_kb4 + 12ul]); \
        a0 += dot(float4(W0A), _x0) + dot(float4(W0B), _x1) + dot(float4(W0C), _x2) + dot(float4(W0D), _x3); \
        a1 += dot(float4(W1A), _x0) + dot(float4(W1B), _x1) + dot(float4(W1C), _x2) + dot(float4(W1D), _x3); \
    } while (0)

#define N16_M1_DOT_Q4K(SB, C, QU4, D0A, NM0A, D0B, NM0B, D1A, NM1A, D1B, NM1B) \
    do { \
        const half4 _w0a = fma(half4(as_type<uchar4>((QU4).x & 0x0F0F0F0Fu)),         (D0A), (NM0A)); \
        const half4 _w0b = fma(half4(as_type<uchar4>((QU4).y & 0x0F0F0F0Fu)),         (D0A), (NM0A)); \
        const half4 _w0c = fma(half4(as_type<uchar4>(((QU4).x >> 4u) & 0x0F0F0F0Fu)), (D0B), (NM0B)); \
        const half4 _w0d = fma(half4(as_type<uchar4>(((QU4).y >> 4u) & 0x0F0F0F0Fu)), (D0B), (NM0B)); \
        const half4 _w1a = fma(half4(as_type<uchar4>((QU4).z & 0x0F0F0F0Fu)),         (D1A), (NM1A)); \
        const half4 _w1b = fma(half4(as_type<uchar4>((QU4).w & 0x0F0F0F0Fu)),         (D1A), (NM1A)); \
        const half4 _w1c = fma(half4(as_type<uchar4>(((QU4).z >> 4u) & 0x0F0F0F0Fu)), (D1B), (NM1B)); \
        const half4 _w1d = fma(half4(as_type<uchar4>(((QU4).w >> 4u) & 0x0F0F0F0Fu)), (D1B), (NM1B)); \
        N16_M1_DOT_ACC_STEP(SB, C, _w0a, _w0b, _w0c, _w0d, _w1a, _w1b, _w1c, _w1d); \
    } while (0)

static inline void dense_a10_q4k_n16_m1_dot(device const uchar* w_base, int tile_g,
                                            int n_sb, int sb0, int sb1,
                                            device const half* x_row, ushort lane,
                                            thread float& out0, thread float& out1) {
    device const uint4* tile = reinterpret_cast<device const uint4*>(w_base)
                             + (ulong(tile_g) * ulong(n_sb) + ulong(sb0)) * 144ul;
    const uint _slot = uint(lane);
    const uint _q    = _slot >> 3u;
    const uint _np   = _slot & 7u;
    device const half4* _xr = reinterpret_cast<device const half4*>(x_row);
    float a0 = 0.0f;
    float a1 = 0.0f;

    if (sb0 < sb1) {
        uint4 h0 = tile[_np], h1 = tile[_np + 8u];
        uint4 q_cur = tile[16u + _slot];
        for (int sb = sb0; sb < sb1; ++sb) {
            half4 d0l, d0h, m0l, m0h, d1l, d1h, m1l, m1h;
            a10_unpack_k45_scales_u4(h0, d0l, d0h, m0l, m0h);
            a10_unpack_k45_scales_u4(h1, d1l, d1h, m1l, m1h);
            uint4 q_nxt = tile[48u + _slot];
            N16_M1_DOT_Q4K(sb, 0, q_cur, d0l.x, m0l.x, d0l.y, m0l.y, d1l.x, m1l.x, d1l.y, m1l.y);
            q_cur = tile[80u + _slot];
            N16_M1_DOT_Q4K(sb, 1, q_nxt, d0l.z, m0l.z, d0l.w, m0l.w, d1l.z, m1l.z, d1l.w, m1l.w);
            q_nxt = tile[112u + _slot];
            N16_M1_DOT_Q4K(sb, 2, q_cur, d0h.x, m0h.x, d0h.y, m0h.y, d1h.x, m1h.x, d1h.y, m1h.y);
            tile += 144ul;
            if (sb + 1 < sb1) { h0 = tile[_np]; h1 = tile[_np + 8u]; q_cur = tile[16u + _slot]; }
            N16_M1_DOT_Q4K(sb, 3, q_nxt, d0h.z, m0h.z, d0h.w, m0h.w, d1h.z, m1h.z, d1h.w, m1h.w);
        }
    }

    a0 += simd_shuffle_xor(a0, 8u);
    a0 += simd_shuffle_xor(a0, 16u);
    a1 += simd_shuffle_xor(a1, 8u);
    a1 += simd_shuffle_xor(a1, 16u);
    out0 = a0;
    out1 = a1;
}

#undef N16_M1_DOT_Q4K
#undef N16_M1_DOT_ACC_STEP

// Kernels 1 & 2: poly_a10_q4k_n16_m1_{k4, k8} (M=1, count=1..8, scale, contiguous sb0..sb1)
template <int K_SG>
kernel void poly_a10_q4k_n16_m1_t(constant DenseA10Q4kN16Args& a [[buffer(0)]],
                                  uint3 tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    int j = -1;
    int tile_g = 0;
    if (a.count == 1) {
        j = 0;
        tile_g = int(tg.x);
    } else {
        const uint tx = tg.x;
        for (int k = 0; k < a.count; ++k) {
            if (tx >= a.tile_off[k] && tx < a.tile_off[k + 1]) {
                j = k;
                tile_g = int(tx - a.tile_off[k]);
                break;
            }
        }
        if (j < 0) return;
    }
    const int no_j = int(a.no[j]);
    const int n0 = tile_g * 16;
    if (n0 >= no_j) return;

    const int n_sb = a.ni >> 8;
    const int sb0 = (n_sb * int(sg)) / K_SG;
    const int sb1 = (n_sb * (int(sg) + 1)) / K_SG;

    float a0 = 0.0f, a1 = 0.0f;
    dense_a10_q4k_n16_m1_dot(static_cast<device const uchar*>(a.w[j]), tile_g,
                             n_sb, sb0, sb1,
                             static_cast<device const half*>(a.x_h), lane, a0, a1);

    threadgroup float red[K_SG][16];
    if (lane < 8u) {
        red[sg][uint(lane)]      = a0;
        red[sg][uint(lane) + 8u] = a1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < 16u) {
        const int col = n0 + int(lane);
        if (col < no_j) {
            float sum = red[0][lane];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][lane];
            const float sc = a.scale;
            static_cast<device float*>(a.y[j])[col] = (sc == 1.0f) ? sum : (sum * sc);
        }
    }
}

template [[host_name("poly_a10_q4k_n16_m1_k4")]]
kernel decltype(poly_a10_q4k_n16_m1_t<4>) poly_a10_q4k_n16_m1_t<4>;

template [[host_name("poly_a10_q4k_n16_m1_k8")]]
kernel decltype(poly_a10_q4k_n16_m1_t<8>) poly_a10_q4k_n16_m1_t<8>;

// Kernel 3: poly_a10_q4k_n16_gu_swiglu_m1_kh4 (M=1, 8 SGs = 4 gate + 4 up -> FP16 + optional FP32)
kernel void poly_a10_q4k_n16_gu_swiglu_m1_kh4(constant DenseA10Q4kN16GuArgs& a [[buffer(0)]],
                                              uint3 tg [[threadgroup_position_in_grid]],
                                              ushort sg [[simdgroup_index_in_threadgroup]],
                                              ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int K_HALF = 4;
    const int tile_g = int(tg.x);
    const int n0 = tile_g * 16;
    if (n0 >= a.n_ff) return;

    const bool is_up = (int(sg) >= K_HALF);
    const int ksg = is_up ? (int(sg) - K_HALF) : int(sg);
    device const uchar* w_src = static_cast<device const uchar*>(is_up ? a.w_up : a.w_gate);
    const int n_sb = a.ni >> 8;
    const int sb0 = (n_sb * ksg) / K_HALF;
    const int sb1 = (n_sb * (ksg + 1)) / K_HALF;

    float a0 = 0.0f, a1 = 0.0f;
    dense_a10_q4k_n16_m1_dot(w_src, tile_g, n_sb, sb0, sb1,
                             static_cast<device const half*>(a.x_h), lane, a0, a1);

    threadgroup float red[2 * K_HALF][16];
    if (lane < 8u) {
        red[sg][uint(lane)]      = a0;
        red[sg][uint(lane) + 8u] = a1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < 16u) {
        const int col = n0 + int(lane);
        if (col < a.n_ff) {
            float gv = red[0][lane];
            float uv = red[K_HALF][lane];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_HALF; ++s) {
                gv += red[s][lane];
                uv += red[K_HALF + s][lane];
            }
            const float res = n16_swiglu(gv, uv);
            device half*  out_f16 = static_cast<device half*>(a.out_f16);
            device float* out_f32 = static_cast<device float*>(a.out_f32);
            if (out_f16 != nullptr) out_f16[col] = n16_hsat(res);
            if (out_f32 != nullptr) out_f32[col] = res;
        }
    }
}

// =================================================================================================
// Section 2: M >= 2 Zero-TGSM rw-NAX matmul2d<TM, 16, 64> Helpers & Kernels
// =================================================================================================

#define PLANAR_RW_STORE_M1(W0A, W0B, W0C, W0D, W1A, W1B, W1C, W1D) \
    rw[ 0] = (W0A).x; rw[ 1] = (W0A).y; rw[ 2] = (W0A).z; rw[ 3] = (W0A).w; \
    rw[ 4] = (W1A).x; rw[ 5] = (W1A).y; rw[ 6] = (W1A).z; rw[ 7] = (W1A).w; \
    rw[ 8] = (W0B).x; rw[ 9] = (W0B).y; rw[10] = (W0B).z; rw[11] = (W0B).w; \
    rw[12] = (W1B).x; rw[13] = (W1B).y; rw[14] = (W1B).z; rw[15] = (W1B).w; \
    rw[16] = (W0C).x; rw[17] = (W0C).y; rw[18] = (W0C).z; rw[19] = (W0C).w; \
    rw[20] = (W1C).x; rw[21] = (W1C).y; rw[22] = (W1C).z; rw[23] = (W1C).w; \
    rw[24] = (W0D).x; rw[25] = (W0D).y; rw[26] = (W0D).z; rw[27] = (W0D).w; \
    rw[28] = (W1D).x; rw[29] = (W1D).y; rw[30] = (W1D).z; rw[31] = (W1D).w;

#define PLANAR_DECODE_Q4K_STEP_MAGIC(QU4, D0A, NM0A, D0B, NM0B, D1A, NM1A, D1B, NM1B) \
    do { \
        const half4 _w0a = fma(n16_u32_lo_nib_h4((QU4).x), (D0A), (NM0A)); \
        const half4 _w0b = fma(n16_u32_lo_nib_h4((QU4).y), (D0A), (NM0A)); \
        const half4 _w0c = fma(n16_u32_hi_nib_h4((QU4).x), (D0B), (NM0B)); \
        const half4 _w0d = fma(n16_u32_hi_nib_h4((QU4).y), (D0B), (NM0B)); \
        const half4 _w1a = fma(n16_u32_lo_nib_h4((QU4).z), (D1A), (NM1A)); \
        const half4 _w1b = fma(n16_u32_lo_nib_h4((QU4).w), (D1A), (NM1A)); \
        const half4 _w1c = fma(n16_u32_hi_nib_h4((QU4).z), (D1B), (NM1B)); \
        const half4 _w1d = fma(n16_u32_hi_nib_h4((QU4).w), (D1B), (NM1B)); \
        PLANAR_RW_STORE_M1(_w0a, _w0b, _w0c, _w0d, _w1a, _w1b, _w1c, _w1d) \
    } while (0)

#define PLANAR_DECODE_Q4K_STEP_U8(QU4, D0A, NM0A, D0B, NM0B, D1A, NM1A, D1B, NM1B) \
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

#define PLANAR_DECODE_Q4K_STEP(USE_MAGIC, QU4, D0A, NM0A, D0B, NM0B, D1A, NM1A, D1B, NM1B) \
    do { \
        if constexpr (USE_MAGIC) { \
            PLANAR_DECODE_Q4K_STEP_MAGIC(QU4, D0A, NM0A, D0B, NM0B, D1A, NM1A, D1B, NM1B); \
        } else { \
            PLANAR_DECODE_Q4K_STEP_U8(QU4, D0A, NM0A, D0B, NM0B, D1A, NM1A, D1B, NM1B); \
        } \
    } while (0)

#define PLANAR_CHECK_LANE_PAIR_N8(LANE_OK_VAR) \
    bool LANE_OK_VAR = (rw.get_capacity() == 32u); \
    if (LANE_OK_VAR) { \
        for (uint16_t _g = 0; _g < 8 && LANE_OK_VAR; ++_g) { \
            if (!rw.is_valid_element(uint16_t(_g * 4))) { LANE_OK_VAR = false; break; } \
            const auto _b = rw.get_multidimensional_index(uint16_t(_g * 4)); \
            LANE_OK_VAR = ((int(_b[0]) & 3) == 0); \
            for (uint16_t _s = 1; _s < 4 && LANE_OK_VAR; ++_s) { \
                if (!rw.is_valid_element(uint16_t(_g * 4 + _s))) { LANE_OK_VAR = false; break; } \
                const auto _e = rw.get_multidimensional_index(uint16_t(_g * 4 + _s)); \
                LANE_OK_VAR = (int(_e[0]) == int(_b[0]) + int(_s)) && (int(_e[1]) == int(_b[1])); \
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
        LANE_OK_VAR = (int(_i0[0]) >= 0) && (int(_i0[0]) < 16) && (int(_i1[0]) == int(_i0[0])) && \
                      (int(_i0[1]) >= 0) && (int(_i0[1]) < 8)  && (int(_i1[1]) == int(_i0[1]) + 8) && \
                      (int(_i2[0]) == int(_i0[0]) + 16 && int(_i2[1]) == int(_i0[1])) && \
                      (int(_i4[0]) == int(_i0[0]) + 32 && int(_i4[1]) == int(_i0[1])) && \
                      (int(_i6[0]) == int(_i0[0]) + 48 && int(_i6[1]) == int(_i0[1])) && \
                      (int(_i3[0]) == int(_i1[0]) + 16 && int(_i3[1]) == int(_i1[1])) && \
                      (int(_i5[0]) == int(_i1[0]) + 32 && int(_i5[1]) == int(_i1[1])) && \
                      (int(_i7[0]) == int(_i1[0]) + 48 && int(_i7[1]) == int(_i1[1])); \
    }

#define PLANAR_N16_K64_PIPE_LOOP(W_BASE, TILE_G, N_SB, SB0, SB1, RUN_STEP) \
    do { \
        device const uint4* _tile = reinterpret_cast<device const uint4*>(W_BASE) \
                                  + (ulong(TILE_G) * ulong(N_SB) + ulong(SB0)) * 144ul; \
        PLANAR_CHECK_LANE_PAIR_N8(_lane_ok) \
        if (simd_all(_lane_ok)) { \
            const auto _ix0 = rw.get_multidimensional_index(uint16_t(0)); \
            const uint _q = uint(_ix0[0]) >> 2u; \
            const uint _np = uint(_ix0[1]); \
            const uint _slot = _q * 8u + _np; \
            if ((SB0) < (SB1)) { \
                uint4 _h0 = _tile[_np], _h1 = _tile[_np + 8u]; \
                uint4 _q_cur = _tile[16u + _slot]; \
                for (int _sb = (SB0); _sb < (SB1); ++_sb) { \
                    half4 _d0l, _d0h, _m0l, _m0h, _d1l, _d1h, _m1l, _m1h; \
                    a10_unpack_k45_scales_u4(_h0, _d0l, _d0h, _m0l, _m0h); \
                    a10_unpack_k45_scales_u4(_h1, _d1l, _d1h, _m1l, _m1h); \
                    uint4 _q_nxt = _tile[48u + _slot]; \
                    PLANAR_DECODE_Q4K_STEP(kUseMagicNib, _q_cur, _d0l.x, _m0l.x, _d0l.y, _m0l.y, _d1l.x, _m1l.x, _d1l.y, _m1l.y); \
                    RUN_STEP(_sb, 0) \
                    _q_cur = _tile[80u + _slot]; \
                    PLANAR_DECODE_Q4K_STEP(kUseMagicNib, _q_nxt, _d0l.z, _m0l.z, _d0l.w, _m0l.w, _d1l.z, _m1l.z, _d1l.w, _m1l.w); \
                    RUN_STEP(_sb, 1) \
                    _q_nxt = _tile[112u + _slot]; \
                    PLANAR_DECODE_Q4K_STEP(kUseMagicNib, _q_cur, _d0h.x, _m0h.x, _d0h.y, _m0h.y, _d1h.x, _m1h.x, _d1h.y, _m1h.y); \
                    RUN_STEP(_sb, 2) \
                    _tile += 144ul; \
                    if (_sb + 1 < (SB1)) { _h0 = _tile[_np]; _h1 = _tile[_np + 8u]; _q_cur = _tile[16u + _slot]; } \
                    PLANAR_DECODE_Q4K_STEP(kUseMagicNib, _q_nxt, _d0h.z, _m0h.z, _d0h.w, _m0h.w, _d1h.z, _m1h.z, _d1h.w, _m1h.w); \
                    RUN_STEP(_sb, 3) \
                } \
            } \
        } else { \
            const uint16_t _cap = rw.get_capacity(); \
            for (int _sb = (SB0); _sb < (SB1); ++_sb) { \
                for (int _c = 0; _c < 4; ++_c) { \
                    for (uint16_t _i = 0; _i < _cap; ++_i) { \
                        if (rw.is_valid_element(_i)) { \
                            const auto _ix = rw.get_multidimensional_index(uint16_t(_i)); \
                            rw[_i] = planar_n16_fallback_elem(_tile, uint(_ix[1]), uint(_c * 64 + int(_ix[0]))); \
                        } \
                    } \
                    if (_c == 0)      { RUN_STEP(_sb, 0) } \
                    else if (_c == 1) { RUN_STEP(_sb, 1) } \
                    else if (_c == 2) { RUN_STEP(_sb, 2) } \
                    else              { RUN_STEP(_sb, 3) } \
                } \
                _tile += 144ul; \
            } \
        } \
    } while (0)

// Kernels 4-8: poly_a10_q4k_n16_rw_{16x16_k64_{k4,k8}, 32x16_k64_{k4,k8}, 64x16_k64_k4}
// Zero-TGSM K-loop, double-buffered coalesced uint4 loads, contiguous sb0..sb1, count=1..8, scale.
template <int TM, int K_SG>
kernel void poly_a10_q4k_n16_rw_t(constant DenseA10Q4kN16Args& a [[buffer(0)]],
                                  uint3 tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TN = 16;
    constexpr int TK = 64;
    constexpr bool kUseMagicNib = (TM >= 32) || (K_SG <= 6);
    static_assert(K_SG * TM * TN * 4 <= 16384, "epilogue reduction TGSM must fit in <= 16 KiB");

    int j = -1;
    int tile_g = 0;
    if (a.count == 1) {
        j = 0;
        tile_g = int(tg.x);
    } else {
        const uint tx = tg.x;
        for (int k = 0; k < a.count; ++k) {
            if (tx >= a.tile_off[k] && tx < a.tile_off[k + 1]) {
                j = k;
                tile_g = int(tx - a.tile_off[k]);
                break;
            }
        }
        if (j < 0) return;
    }
    const int no_j = int(a.no[j]);
    const int n0 = tile_g * TN;
    if (n0 >= no_j) return;
    const int r0 = int(tg.z) * TM;
    const int tr = min(TM, a.rows - r0);
    if (tr <= 0) return;

    // A10P-L38: Preserve epilogue tile metadata in TGSM across matmul2d K-loops when m_tiles > 1.
    threadgroup int tg_meta[5];
    if (sg == 0u && lane == 0u) {
        tg_meta[0] = r0;
        tg_meta[1] = tr;
        tg_meta[2] = j;
        tg_meta[3] = n0;
        tg_meta[4] = no_j;
    }

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        const_cast<device half*>(static_cast<device const half*>(a.x_h) + ulong(r0) * ulong(a.ni)),
        dextents<int32_t, 2>(a.ni, tr));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const int n_sb = a.ni >> 8;
    const int sb0 = (n_sb * int(sg)) / K_SG;
    const int sb1 = (n_sb * (int(sg) + 1)) / K_SG;

#define N16_RUN_SINGLE(SB, C) { \
        auto _mA = tX.slice(((SB) << 8) + ((C) << 6), 0); \
        op.run(_mA, rw, acc); \
    }
    PLANAR_N16_K64_PIPE_LOOP(a.w[j], tile_g, n_sb, sb0, sb1, N16_RUN_SINGLE);
#undef N16_RUN_SINGLE

    // A10U-L55: TG-uniform barrier BEFORE acc.store(tRed) (also makes tg_meta visible).
    threadgroup float red[K_SG][TM * TN];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int ep_r0 = tg_meta[0];
    const int ep_tr = tg_meta[1];
    const int ep_j  = tg_meta[2];
    const int ep_n0 = tg_meta[3];
    const int ep_no = tg_meta[4];
    device float* out_y = static_cast<device float*>(a.y[ep_j]);
    const float sc = a.scale;
    const int tot_el = ep_tr * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;
    for (int it = tid; it < tot_el; it += NTH) {
        const int r = it >> 4;
        const int f = it & 15;
        if (ep_n0 + f < ep_no) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            out_y[ulong(ep_r0 + r) * ulong(ep_no) + ulong(ep_n0 + f)] = (sc == 1.0f) ? sum : (sum * sc);
        }
    }
}

template [[host_name("poly_a10_q4k_n16_rw_16x16_k64_k4")]]
kernel decltype(poly_a10_q4k_n16_rw_t<16, 4>) poly_a10_q4k_n16_rw_t<16, 4>;

template [[host_name("poly_a10_q4k_n16_rw_16x16_k64_k8")]]
kernel decltype(poly_a10_q4k_n16_rw_t<16, 8>) poly_a10_q4k_n16_rw_t<16, 8>;

template [[host_name("poly_a10_q4k_n16_rw_32x16_k64_k4")]]
kernel decltype(poly_a10_q4k_n16_rw_t<32, 4>) poly_a10_q4k_n16_rw_t<32, 4>;

template [[host_name("poly_a10_q4k_n16_rw_32x16_k64_k8")]]
kernel decltype(poly_a10_q4k_n16_rw_t<32, 8>) poly_a10_q4k_n16_rw_t<32, 8>;

template [[host_name("poly_a10_q4k_n16_rw_64x16_k64_k4")]]
kernel decltype(poly_a10_q4k_n16_rw_t<64, 4>) poly_a10_q4k_n16_rw_t<64, 4>;

// Kernel 9: poly_a10_q4k_n16_gu_swiglu_16x16_k64_kh4 (M=2..16, 8 SGs = 4 gate + 4 up, 8 KiB TGSM)
kernel void poly_a10_q4k_n16_gu_swiglu_16x16_k64_kh4(constant DenseA10Q4kN16GuArgs& a [[buffer(0)]],
                                                     uint3 tg [[threadgroup_position_in_grid]],
                                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                                     ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 64;
    constexpr int K_HALF = 4;
    constexpr bool kUseMagicNib = false;

    const int tile_g = int(tg.x);
    const int n0 = tile_g * TN;
    if (n0 >= a.n_ff) return;
    const int r0 = int(tg.z) * TM;
    const int tr = min(TM, a.rows - r0);
    if (tr <= 0) return;

    // A10P-L38: Preserve epilogue tile metadata in TGSM across matmul2d.
    threadgroup int tg_meta[3];
    if (sg == 0u && lane == 0u) {
        tg_meta[0] = r0;
        tg_meta[1] = tr;
        tg_meta[2] = n0;
    }

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        const_cast<device half*>(static_cast<device const half*>(a.x_h) + ulong(r0) * ulong(a.ni)),
        dextents<int32_t, 2>(a.ni, tr));
    auto rw = op.get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const bool is_up = (int(sg) >= K_HALF);
    const int ksg = is_up ? (int(sg) - K_HALF) : int(sg);
    device const uchar* w_src = static_cast<device const uchar*>(is_up ? a.w_up : a.w_gate);
    const int n_sb = a.ni >> 8;
    const int sb0 = (n_sb * ksg) / K_HALF;
    const int sb1 = (n_sb * (ksg + 1)) / K_HALF;

#define N16_RUN_GU16(SB, C) { \
        auto _mA = tX.slice(((SB) << 8) + ((C) << 6), 0); \
        op.run(_mA, rw, acc); \
    }
    PLANAR_N16_K64_PIPE_LOOP(w_src, tile_g, n_sb, sb0, sb1, N16_RUN_GU16);
#undef N16_RUN_GU16

    // A10U-L55: TG-uniform barrier BEFORE acc.store(tRed). 8 KiB TGSM (8 * 256 * 4 B).
    threadgroup float red[2 * K_HALF][TM * TN];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int ep_r0 = tg_meta[0];
    const int ep_tr = tg_meta[1];
    const int ep_n0 = tg_meta[2];
    device half*  out_f16 = static_cast<device half*>(a.out_f16);
    device float* out_f32 = static_cast<device float*>(a.out_f32);
    const int tot_el = ep_tr * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = 2 * K_HALF * 32;
    for (int it = tid; it < tot_el; it += NTH) {
        const int r = it >> 4;
        const int f = it & 15;
        if (ep_n0 + f < a.n_ff) {
            float gv = red[0][it];
            float uv = red[K_HALF][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_HALF; ++s) {
                gv += red[s][it];
                uv += red[K_HALF + s][it];
            }
            const float res = n16_swiglu(gv, uv);
            const ulong idx = ulong(ep_r0 + r) * ulong(a.n_ff) + ulong(ep_n0 + f);
            if (out_f16 != nullptr) out_f16[idx] = n16_hsat(res);
            if (out_f32 != nullptr) out_f32[idx] = res;
        }
    }
}

// Kernel 10: poly_a10_q4k_n16_gu_swiglu_32x16_k64_kh4 (M=17..64, 8 SGs = 4 gate + 4 up)
// Dual matmul2d<16,16,64> accumulators (acc0, acc1) sharing ONE TileQ4K_N16 rw load per 64-K step,
// with 2-phase 8 KiB epilogue TGSM reduction (<= 8 KiB per TG).
kernel void poly_a10_q4k_n16_gu_swiglu_32x16_k64_kh4(constant DenseA10Q4kN16GuArgs& a [[buffer(0)]],
                                                     uint3 tg [[threadgroup_position_in_grid]],
                                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                                     ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM_SUB = 16;
    constexpr int TN = 16;
    constexpr int TK = 64;
    constexpr int K_HALF = 4;
    constexpr bool kUseMagicNib = true;

    const int tile_g = int(tg.x);
    const int n0 = tile_g * TN;
    if (n0 >= a.n_ff) return;
    const int r0 = int(tg.z) * (2 * TM_SUB);
    const int tr0 = min(TM_SUB, a.rows - r0);
    if (tr0 <= 0) return;
    const int tr1 = max(0, min(TM_SUB, a.rows - r0 - TM_SUB));
    const bool has1 = (tr1 > 0);

    // A10P-L38: Preserve epilogue tile metadata in TGSM across matmul2d K-loops.
    threadgroup int tg_meta[4];
    if (sg == 0u && lane == 0u) {
        tg_meta[0] = r0;
        tg_meta[1] = tr0;
        tg_meta[2] = tr1;
        tg_meta[3] = n0;
    }

    constexpr auto desc = matmul2d_descriptor(TM_SUB, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    device const half* x_h = static_cast<device const half*>(a.x_h);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX0(
        const_cast<device half*>(x_h + ulong(r0) * ulong(a.ni)),
        dextents<int32_t, 2>(a.ni, tr0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX1(
        const_cast<device half*>(x_h + ulong(has1 ? (r0 + TM_SUB) : r0) * ulong(a.ni)),
        dextents<int32_t, 2>(a.ni, has1 ? tr1 : tr0));
    auto rw = op.get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX0.slice(0, 0);
    auto acc0 = op.get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
    }

    const bool is_up = (int(sg) >= K_HALF);
    const int ksg = is_up ? (int(sg) - K_HALF) : int(sg);
    device const uchar* w_src = static_cast<device const uchar*>(is_up ? a.w_up : a.w_gate);
    const int n_sb = a.ni >> 8;
    const int sb0 = (n_sb * ksg) / K_HALF;
    const int sb1 = (n_sb * (ksg + 1)) / K_HALF;

#define N16_RUN_GU32(SB, C) { \
        const int _k0 = ((SB) << 8) + ((C) << 6); \
        auto _mA0 = tX0.slice(_k0, 0); \
        op.run(_mA0, rw, acc0); \
        if (has1) { \
            auto _mA1 = tX1.slice(_k0, 0); \
            op.run(_mA1, rw, acc1); \
        } \
    }
    PLANAR_N16_K64_PIPE_LOOP(w_src, tile_g, n_sb, sb0, sb1, N16_RUN_GU32);
#undef N16_RUN_GU32

    // 2-phase 8 KiB reduction TGSM (8 SGs * 16 * 16 * 4 = 8,192 B).
    threadgroup float red[2 * K_HALF][TM_SUB * TN];
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM_SUB));

    // Phase 0: rows [ep_r0, ep_r0 + ep_tr0) (A10U-L55 barrier before acc0.store).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int ep_r0  = tg_meta[0];
    const int ep_tr0 = tg_meta[1];
    const int ep_tr1 = tg_meta[2];
    const int ep_n0  = tg_meta[3];
    device half*  out_f16 = static_cast<device half*>(a.out_f16);
    device float* out_f32 = static_cast<device float*>(a.out_f32);
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = 2 * K_HALF * 32;

    const int tot0 = ep_tr0 * TN;
    for (int it = tid; it < tot0; it += NTH) {
        const int r = it >> 4;
        const int f = it & 15;
        if (ep_n0 + f < a.n_ff) {
            float gv = red[0][it];
            float uv = red[K_HALF][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_HALF; ++s) {
                gv += red[s][it];
                uv += red[K_HALF + s][it];
            }
            const float res = n16_swiglu(gv, uv);
            const ulong idx = ulong(ep_r0 + r) * ulong(a.n_ff) + ulong(ep_n0 + f);
            if (out_f16 != nullptr) out_f16[idx] = n16_hsat(res);
            if (out_f32 != nullptr) out_f32[idx] = res;
        }
    }

    // Phase 1: rows [ep_r0 + 16, ep_r0 + 16 + ep_tr1) (ep_tr1 > 0 is TG-uniform).
    if (ep_tr1 > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int tot1 = ep_tr1 * TN;
        for (int it = tid; it < tot1; it += NTH) {
            const int r = it >> 4;
            const int f = it & 15;
            if (ep_n0 + f < a.n_ff) {
                float gv = red[0][it];
                float uv = red[K_HALF][it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_HALF; ++s) {
                    gv += red[s][it];
                    uv += red[K_HALF + s][it];
                }
                const float res = n16_swiglu(gv, uv);
                const ulong idx = ulong(ep_r0 + TM_SUB + r) * ulong(a.n_ff) + ulong(ep_n0 + f);
                if (out_f16 != nullptr) out_f16[idx] = n16_hsat(res);
                if (out_f32 != nullptr) out_f32[idx] = res;
            }
        }
    }
}

#undef PLANAR_N16_K64_PIPE_LOOP
#undef PLANAR_CHECK_LANE_PAIR_N8
#undef PLANAR_DECODE_Q4K_STEP
#undef PLANAR_DECODE_Q4K_STEP_U8
#undef PLANAR_DECODE_Q4K_STEP_MAGIC
#undef PLANAR_RW_STORE_M1

// =================================================================================================
// Section 3: Coalesced TileQ4K_N16 -> FP16 Slice Dequantization (4 SGs/TG, 128-bit R & W)
// =================================================================================================

kernel void poly_dq_q4_k_n16_to_f16(constant DenseA10Q4kN16DqArgs& a [[buffer(0)]],
                                    uint tg [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    const int n_sb = a.ni >> 8;
    const int n_stripes = (a.n_slice + 15) >> 4;
    const ulong total_tiles = ulong(n_stripes) * ulong(n_sb);
    const ulong tile_idx = ulong(tg) * 4ul + ulong(sg);
    if (tile_idx >= total_tiles) return;

    const int g_local = int(tile_idx / ulong(n_sb));
    const int sb = int(tile_idx - ulong(g_local) * ulong(n_sb));
    const int g_global = a.tile_g0 + g_local;

    device const uint4* tile = reinterpret_cast<device const uint4*>(a.w_n16)
                             + (ulong(g_global) * ulong(n_sb) + ulong(sb)) * 144ul;

    const uint slot = uint(lane);
    const uint q = slot >> 3u;
    const uint np = slot & 7u;

    const uint4 h0 = tile[np];
    const uint4 h1 = tile[np + 8u];
    uint4 q_cur = tile[16u + slot];

    half4 d0l, d0h, m0l, m0h, d1l, d1h, m1l, m1h;
    a10_unpack_k45_scales_u4(h0, d0l, d0h, m0l, m0h);
    a10_unpack_k45_scales_u4(h1, d1l, d1h, m1l, m1h);

    // Padded per-SG [16][17] half4 staging (8,704 B, zero bank conflicts; simdgroup_barrier only).
    alignas(16) threadgroup half4 s_tmp[4][16][17];
    device uint4* dst_u4 = reinterpret_cast<device uint4*>(a.dst_f16);
    const ulong row_u4_stride = ulong(a.ni) >> 3u;
    const uint out_r_base = slot >> 3u;
    const uint out_u4 = slot & 7u;

#define N16_DQ_EMIT_CHUNK(C, QU4, D0A, NM0A, D0B, NM0B, D1A, NM1A, D1B, NM1B) \
    do { \
        if ((C) > 0) simdgroup_barrier(mem_flags::mem_threadgroup); \
        s_tmp[sg][np     ][q +  0u] = fma(half4(as_type<uchar4>((QU4).x & 0x0F0F0F0Fu)),         (D0A), (NM0A)); \
        s_tmp[sg][np     ][q +  4u] = fma(half4(as_type<uchar4>((QU4).y & 0x0F0F0F0Fu)),         (D0A), (NM0A)); \
        s_tmp[sg][np     ][q +  8u] = fma(half4(as_type<uchar4>(((QU4).x >> 4u) & 0x0F0F0F0Fu)), (D0B), (NM0B)); \
        s_tmp[sg][np     ][q + 12u] = fma(half4(as_type<uchar4>(((QU4).y >> 4u) & 0x0F0F0F0Fu)), (D0B), (NM0B)); \
        s_tmp[sg][np + 8u][q +  0u] = fma(half4(as_type<uchar4>((QU4).z & 0x0F0F0F0Fu)),         (D1A), (NM1A)); \
        s_tmp[sg][np + 8u][q +  4u] = fma(half4(as_type<uchar4>((QU4).w & 0x0F0F0F0Fu)),         (D1A), (NM1A)); \
        s_tmp[sg][np + 8u][q +  8u] = fma(half4(as_type<uchar4>(((QU4).z >> 4u) & 0x0F0F0F0Fu)), (D1B), (NM1B)); \
        s_tmp[sg][np + 8u][q + 12u] = fma(half4(as_type<uchar4>(((QU4).w >> 4u) & 0x0F0F0F0Fu)), (D1B), (NM1B)); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        const ulong _ku4 = ulong(sb * 32 + (C) * 8) + ulong(out_u4); \
        _Pragma("clang loop unroll(full)") \
        for (uint _ri = 0u; _ri < 4u; ++_ri) { \
            const uint _r_in = _ri * 4u + out_r_base; \
            const int _lr = g_local * 16 + int(_r_in); \
            if (_lr < a.n_slice) { \
                const half4 _lo = s_tmp[sg][_r_in][out_u4 * 2u]; \
                const half4 _hi = s_tmp[sg][_r_in][out_u4 * 2u + 1u]; \
                dst_u4[ulong(_lr) * row_u4_stride + _ku4] = n16_pack_h8(_lo, _hi); \
            } \
        } \
    } while (0)

    uint4 q_nxt = tile[48u + slot];
    N16_DQ_EMIT_CHUNK(0, q_cur, d0l.x, m0l.x, d0l.y, m0l.y, d1l.x, m1l.x, d1l.y, m1l.y);
    q_cur = tile[80u + slot];
    N16_DQ_EMIT_CHUNK(1, q_nxt, d0l.z, m0l.z, d0l.w, m0l.w, d1l.z, m1l.z, d1l.w, m1l.w);
    q_nxt = tile[112u + slot];
    N16_DQ_EMIT_CHUNK(2, q_cur, d0h.x, m0h.x, d0h.y, m0h.y, d1h.x, m1h.x, d1h.y, m1h.y);
    N16_DQ_EMIT_CHUNK(3, q_nxt, d0h.z, m0h.z, d0h.w, m0h.w, d1h.z, m1h.z, d1h.w, m1h.w);

#undef N16_DQ_EMIT_CHUNK
}
)MSL";

// =================================================================================================
// Wave 4 Fast-Path TileQ4K_N16 Library ("poly_dense_a10_q4k_n16_w4"):
//   Compiled lazily ONLY when STRATA_METAL_MUSE_Q4K_W4 is enabled (or explicitly invoked in tests).
//   Eliminates PLANAR_CHECK_LANE_PAIR_N8 / scalar else-branch register bloat on aligned TileQ4K_N16
//   and replaces dual-16x16 GU accumulators at rows=17..64 with single matmul2d<32,16,64> (K_HALF=2/3).
//   Contains strictly the 12 validated production winners (8 GEMM + 4 fused Gate+Up+SwiGLU).
// =================================================================================================
inline constexpr const char kDenseA10Q4kN16W4Msl[] = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct DenseA10Q4kN16Args {
    device const void* x_h;
    device const void* w[8];
    device void* y[8];
    ulong row_bytes;
    uint no[8];
    uint tile_off[9];
    int ni;
    int rows;
    int count;
    float scale;
    uint pad;
};
static_assert(sizeof(DenseA10Q4kN16Args) == 232, "DenseA10Q4kN16Args size mismatch");

struct DenseA10Q4kN16GuArgs {
    device const void* x_h;
    device const void* w_gate;
    device const void* w_up;
    device void* out_f16;
    device void* out_f32;
    ulong row_bytes;
    int ni;
    int n_ff;
    int rows;
    uint pad;
};
static_assert(sizeof(DenseA10Q4kN16GuArgs) == 64, "DenseA10Q4kN16GuArgs size mismatch");

static inline half n16_hsat(float v) {
    return half(clamp(v, -65504.0f, 65504.0f));
}

static inline float n16_swiglu(float g, float u) {
    const float gc = max(g, -80.0f);
    const float sig = (g > -80.0f) ? (g / (1.0f + exp(-gc))) : 0.0f;
    return sig * u;
}

static inline half4 n16_u32_lo_nib_h4(uint q) {
    const half2 p02 = as_type<half2>((q & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 p13 = as_type<half2>(((q >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    return half4(p02.x, p13.x, p02.y, p13.y);
}

static inline half4 n16_u32_hi_nib_h4(uint q) {
    const half2 p02 = as_type<half2>(((q >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 p13 = as_type<half2>(((q >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    return half4(p02.x, p13.x, p02.y, p13.y);
}

static inline void a10_unpack_k45_scales_u4(uint4 h,
                                            thread half4& d_lo, thread half4& d_hi,
                                            thread half4& nm_lo, thread half4& nm_hi) {
    const half2 dd = as_type<half2>(h.x);
    const float df = float(dd.x);
    const float dmf = float(dd.y);
    const uint s0 = h.y, s1 = h.z, s2 = h.w;
    const uint sc_lo4 = s0 & 0x3F3F3F3Fu;
    const uint mn_lo4 = s1 & 0x3F3F3F3Fu;
    const uint sc_hi4 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2u) & 0x30303030u);
    const uint mn_hi4 = ((s2 >> 4u) & 0x0F0F0F0Fu) | ((s1 >> 2u) & 0x30303030u);
    d_lo  = half4(clamp(float4(as_type<uchar4>(sc_lo4)) * df, -65504.0f, 65504.0f));
    d_hi  = half4(clamp(float4(as_type<uchar4>(sc_hi4)) * df, -65504.0f, 65504.0f));
    nm_lo = half4(clamp(-(float4(as_type<uchar4>(mn_lo4)) * dmf), -65504.0f, 65504.0f));
    nm_hi = half4(clamp(-(float4(as_type<uchar4>(mn_hi4)) * dmf), -65504.0f, 65504.0f));
}

#define W4_RW_STORE_M1(W0A, W0B, W0C, W0D, W1A, W1B, W1C, W1D) \
    rw[ 0] = (W0A).x; rw[ 1] = (W0A).y; rw[ 2] = (W0A).z; rw[ 3] = (W0A).w; \
    rw[ 4] = (W1A).x; rw[ 5] = (W1A).y; rw[ 6] = (W1A).z; rw[ 7] = (W1A).w; \
    rw[ 8] = (W0B).x; rw[ 9] = (W0B).y; rw[10] = (W0B).z; rw[11] = (W0B).w; \
    rw[12] = (W1B).x; rw[13] = (W1B).y; rw[14] = (W1B).z; rw[15] = (W1B).w; \
    rw[16] = (W0C).x; rw[17] = (W0C).y; rw[18] = (W0C).z; rw[19] = (W0C).w; \
    rw[20] = (W1C).x; rw[21] = (W1C).y; rw[22] = (W1C).z; rw[23] = (W1C).w; \
    rw[24] = (W0D).x; rw[25] = (W0D).y; rw[26] = (W0D).z; rw[27] = (W0D).w; \
    rw[28] = (W1D).x; rw[29] = (W1D).y; rw[30] = (W1D).z; rw[31] = (W1D).w;

#define W4_DECODE_Q4K_STEP_MAGIC(QU4, D0A, NM0A, D0B, NM0B, D1A, NM1A, D1B, NM1B) \
    do { \
        const half4 _w0a = fma(n16_u32_lo_nib_h4((QU4).x), (D0A), (NM0A)); \
        const half4 _w0b = fma(n16_u32_lo_nib_h4((QU4).y), (D0A), (NM0A)); \
        const half4 _w0c = fma(n16_u32_hi_nib_h4((QU4).x), (D0B), (NM0B)); \
        const half4 _w0d = fma(n16_u32_hi_nib_h4((QU4).y), (D0B), (NM0B)); \
        const half4 _w1a = fma(n16_u32_lo_nib_h4((QU4).z), (D1A), (NM1A)); \
        const half4 _w1b = fma(n16_u32_lo_nib_h4((QU4).w), (D1A), (NM1A)); \
        const half4 _w1c = fma(n16_u32_hi_nib_h4((QU4).z), (D1B), (NM1B)); \
        const half4 _w1d = fma(n16_u32_hi_nib_h4((QU4).w), (D1B), (NM1B)); \
        W4_RW_STORE_M1(_w0a, _w0b, _w0c, _w0d, _w1a, _w1b, _w1c, _w1d) \
    } while (0)

#define W4_DECODE_Q4K_STEP_U8(QU4, D0A, NM0A, D0B, NM0B, D1A, NM1A, D1B, NM1B) \
    do { \
        const half4 _w0a = fma(half4(as_type<uchar4>((QU4).x & 0x0F0F0F0Fu)),         (D0A), (NM0A)); \
        const half4 _w0b = fma(half4(as_type<uchar4>((QU4).y & 0x0F0F0F0Fu)),         (D0A), (NM0A)); \
        const half4 _w0c = fma(half4(as_type<uchar4>(((QU4).x >> 4u) & 0x0F0F0F0Fu)), (D0B), (NM0B)); \
        const half4 _w0d = fma(half4(as_type<uchar4>(((QU4).y >> 4u) & 0x0F0F0F0Fu)), (D0B), (NM0B)); \
        const half4 _w1a = fma(half4(as_type<uchar4>((QU4).z & 0x0F0F0F0Fu)),         (D1A), (NM1A)); \
        const half4 _w1b = fma(half4(as_type<uchar4>((QU4).w & 0x0F0F0F0Fu)),         (D1A), (NM1A)); \
        const half4 _w1c = fma(half4(as_type<uchar4>(((QU4).z >> 4u) & 0x0F0F0F0Fu)), (D1B), (NM1B)); \
        const half4 _w1d = fma(half4(as_type<uchar4>(((QU4).w >> 4u) & 0x0F0F0F0Fu)), (D1B), (NM1B)); \
        W4_RW_STORE_M1(_w0a, _w0b, _w0c, _w0d, _w1a, _w1b, _w1c, _w1d) \
    } while (0)

#define W4_DECODE_Q4K_STEP(USE_MAGIC, QU4, D0A, NM0A, D0B, NM0B, D1A, NM1A, D1B, NM1B) \
    do { \
        if constexpr (USE_MAGIC) { \
            W4_DECODE_Q4K_STEP_MAGIC(QU4, D0A, NM0A, D0B, NM0B, D1A, NM1A, D1B, NM1B); \
        } else { \
            W4_DECODE_Q4K_STEP_U8(QU4, D0A, NM0A, D0B, NM0B, D1A, NM1A, D1B, NM1B); \
        } \
    } while (0)

#define W4_N16_K64_PIPE_LOOP_FAST(W_BASE, TILE_G, N_SB, SB0, SB1, RUN_STEP) \
    do { \
        device const uint4* _tile = reinterpret_cast<device const uint4*>(W_BASE) \
                                  + (ulong(TILE_G) * ulong(N_SB) + ulong(SB0)) * 144ul; \
        const auto _ix0 = rw.get_multidimensional_index(uint16_t(0)); \
        const uint _q = uint(_ix0[0]) >> 2u; \
        const uint _np = uint(_ix0[1]); \
        const uint _slot = _q * 8u + _np; \
        if ((SB0) < (SB1)) { \
            uint4 _h0 = _tile[_np], _h1 = _tile[_np + 8u]; \
            uint4 _q_cur = _tile[16u + _slot]; \
            for (int _sb = (SB0); _sb < (SB1); ++_sb) { \
                half4 _d0l, _d0h, _m0l, _m0h, _d1l, _d1h, _m1l, _m1h; \
                a10_unpack_k45_scales_u4(_h0, _d0l, _d0h, _m0l, _m0h); \
                a10_unpack_k45_scales_u4(_h1, _d1l, _d1h, _m1l, _m1h); \
                uint4 _q_nxt = _tile[48u + _slot]; \
                W4_DECODE_Q4K_STEP(kUseMagicNib, _q_cur, _d0l.x, _m0l.x, _d0l.y, _m0l.y, _d1l.x, _m1l.x, _d1l.y, _m1l.y); \
                RUN_STEP(_sb, 0) \
                _q_cur = _tile[80u + _slot]; \
                W4_DECODE_Q4K_STEP(kUseMagicNib, _q_nxt, _d0l.z, _m0l.z, _d0l.w, _m0l.w, _d1l.z, _m1l.z, _d1l.w, _m1l.w); \
                RUN_STEP(_sb, 1) \
                _q_nxt = _tile[112u + _slot]; \
                W4_DECODE_Q4K_STEP(kUseMagicNib, _q_cur, _d0h.x, _m0h.x, _d0h.y, _m0h.y, _d1h.x, _m1h.x, _d1h.y, _m1h.y); \
                RUN_STEP(_sb, 2) \
                _tile += 144ul; \
                if (_sb + 1 < (SB1)) { _h0 = _tile[_np]; _h1 = _tile[_np + 8u]; _q_cur = _tile[16u + _slot]; } \
                W4_DECODE_Q4K_STEP(kUseMagicNib, _q_nxt, _d0h.z, _m0h.z, _d0h.w, _m0h.w, _d1h.z, _m1h.z, _d1h.w, _m1h.w); \
                RUN_STEP(_sb, 3) \
            } \
        } \
    } while (0)

static inline bool n16_find_mat(constant DenseA10Q4kN16Args& a, uint tx,
                                thread int& out_j, thread int& out_tile) {
    if (a.count == 1) {
        out_j = 0;
        out_tile = int(tx);
        return true;
    }
    for (int k = 0; k < a.count; ++k) {
        if (tx >= a.tile_off[k] && tx < a.tile_off[k + 1]) {
            out_j = k;
            out_tile = int(tx - a.tile_off[k]);
            return true;
        }
    }
    return false;
}

template <int TM, int K_SG, bool kUseMagicNib>
kernel void poly_a10_q4k_n16_rw_fast_t(constant DenseA10Q4kN16Args& a [[buffer(0)]],
                                       uint3 tg [[threadgroup_position_in_grid]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TN = 16;
    constexpr int TK = 64;
    static_assert(K_SG * TM * TN * 4 <= 16384, "epilogue reduction TGSM must fit in <= 16 KiB");

    int j = 0, tile_g = 0;
    if (!n16_find_mat(a, tg.x, j, tile_g)) return;
    const int no_j = int(a.no[j]);
    const int n0 = tile_g * TN;
    if (n0 >= no_j) return;
    const int r0 = int(tg.z) * TM;
    const int tr = min(TM, a.rows - r0);
    if (tr <= 0) return;

    threadgroup int tg_meta[5];
    if (sg == 0u && lane == 0u) {
        tg_meta[0] = r0;
        tg_meta[1] = tr;
        tg_meta[2] = j;
        tg_meta[3] = n0;
        tg_meta[4] = no_j;
    }

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        const_cast<device half*>(static_cast<device const half*>(a.x_h) + ulong(r0) * ulong(a.ni)),
        dextents<int32_t, 2>(a.ni, tr));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const int n_sb = a.ni >> 8;
    const int sb0 = (n_sb * int(sg)) / K_SG;
    const int sb1 = (n_sb * (int(sg) + 1)) / K_SG;

#define W4_RUN_FAST(SB, C) { auto _mA = tX.slice(((SB) << 8) + ((C) << 6), 0); op.run(_mA, rw, acc); }
    W4_N16_K64_PIPE_LOOP_FAST(a.w[j], tile_g, n_sb, sb0, sb1, W4_RUN_FAST);
#undef W4_RUN_FAST

    threadgroup float red[K_SG][TM * TN];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int ep_r0 = tg_meta[0];
    const int ep_tr = tg_meta[1];
    const int ep_j  = tg_meta[2];
    const int ep_n0 = tg_meta[3];
    const int ep_no = tg_meta[4];
    device float* out_y = static_cast<device float*>(a.y[ep_j]);
    const float sc = a.scale;
    const int tot_el = ep_tr * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;
    for (int it = tid; it < tot_el; it += NTH) {
        const int r = it >> 4;
        const int f = it & 15;
        if (ep_n0 + f < ep_no) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            out_y[ulong(ep_r0 + r) * ulong(ep_no) + ulong(ep_n0 + f)] = (sc == 1.0f) ? sum : (sum * sc);
        }
    }
}

template [[host_name("poly_a10_q4k_n16_rw_16x16_k64_k2")]]
kernel decltype(poly_a10_q4k_n16_rw_fast_t<16, 2, true>) poly_a10_q4k_n16_rw_fast_t<16, 2, true>;

template [[host_name("poly_a10_q4k_n16_rw_16x16_k64_k4_fast")]]
kernel decltype(poly_a10_q4k_n16_rw_fast_t<16, 4, true>) poly_a10_q4k_n16_rw_fast_t<16, 4, true>;

template [[host_name("poly_a10_q4k_n16_rw_16x16_k64_k6_fast")]]
kernel decltype(poly_a10_q4k_n16_rw_fast_t<16, 6, true>) poly_a10_q4k_n16_rw_fast_t<16, 6, true>;

template [[host_name("poly_a10_q4k_n16_rw_16x16_k64_k8_fast")]]
kernel decltype(poly_a10_q4k_n16_rw_fast_t<16, 8, false>) poly_a10_q4k_n16_rw_fast_t<16, 8, false>;

template [[host_name("poly_a10_q4k_n16_rw_16x16_k64_k8_magic")]]
kernel decltype(poly_a10_q4k_n16_rw_fast_t<16, 8, true>) poly_a10_q4k_n16_rw_fast_t<16, 8, true>;

template [[host_name("poly_a10_q4k_n16_rw_32x16_k64_k2")]]
kernel decltype(poly_a10_q4k_n16_rw_fast_t<32, 2, true>) poly_a10_q4k_n16_rw_fast_t<32, 2, true>;

template [[host_name("poly_a10_q4k_n16_rw_32x16_k64_k4_fast")]]
kernel decltype(poly_a10_q4k_n16_rw_fast_t<32, 4, true>) poly_a10_q4k_n16_rw_fast_t<32, 4, true>;

template [[host_name("poly_a10_q4k_n16_rw_32x16_k64_k6_fast")]]
kernel decltype(poly_a10_q4k_n16_rw_fast_t<32, 6, true>) poly_a10_q4k_n16_rw_fast_t<32, 6, true>;

template <int TM, int K_HALF>
kernel void poly_a10_q4k_n16_gu_swiglu_fast_t(constant DenseA10Q4kN16GuArgs& a [[buffer(0)]],
                                              uint3 tg [[threadgroup_position_in_grid]],
                                              ushort sg [[simdgroup_index_in_threadgroup]],
                                              ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TN = 16;
    constexpr int TK = 64;
    constexpr bool kUseMagicNib = true;
    static_assert(2 * K_HALF * TM * TN * 4 <= 16384, "GU epilogue reduction TGSM must fit in <= 16 KiB");

    const int tile_g = int(tg.x);
    const int n0 = tile_g * TN;
    if (n0 >= a.n_ff) return;
    const int r0 = int(tg.z) * TM;
    const int tr = min(TM, a.rows - r0);
    if (tr <= 0) return;

    threadgroup int tg_meta[3];
    if (sg == 0u && lane == 0u) {
        tg_meta[0] = r0;
        tg_meta[1] = tr;
        tg_meta[2] = n0;
    }

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        const_cast<device half*>(static_cast<device const half*>(a.x_h) + ulong(r0) * ulong(a.ni)),
        dextents<int32_t, 2>(a.ni, tr));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const bool is_up = (int(sg) >= K_HALF);
    const int ksg = is_up ? (int(sg) - K_HALF) : int(sg);
    device const uchar* w_src = static_cast<device const uchar*>(is_up ? a.w_up : a.w_gate);
    const int n_sb = a.ni >> 8;
    const int sb0 = (n_sb * ksg) / K_HALF;
    const int sb1 = (n_sb * (ksg + 1)) / K_HALF;

#define W4_RUN_GU(SB, C) { auto _mA = tX.slice(((SB) << 8) + ((C) << 6), 0); op.run(_mA, rw, acc); }
    W4_N16_K64_PIPE_LOOP_FAST(w_src, tile_g, n_sb, sb0, sb1, W4_RUN_GU);
#undef W4_RUN_GU

    threadgroup float red[2 * K_HALF][TM * TN];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int ep_r0 = tg_meta[0];
    const int ep_tr = tg_meta[1];
    const int ep_n0 = tg_meta[2];
    device half*  out_f16 = static_cast<device half*>(a.out_f16);
    device float* out_f32 = static_cast<device float*>(a.out_f32);
    const int tot_el = ep_tr * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = 2 * K_HALF * 32;
    for (int it = tid; it < tot_el; it += NTH) {
        const int r = it >> 4;
        const int f = it & 15;
        if (ep_n0 + f < a.n_ff) {
            float gv = red[0][it];
            float uv = red[K_HALF][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_HALF; ++s) {
                gv += red[s][it];
                uv += red[K_HALF + s][it];
            }
            const float res = n16_swiglu(gv, uv);
            const ulong idx = ulong(ep_r0 + r) * ulong(a.n_ff) + ulong(ep_n0 + f);
            if (out_f16 != nullptr) out_f16[idx] = n16_hsat(res);
            if (out_f32 != nullptr) out_f32[idx] = res;
        }
    }
}

template [[host_name("poly_a10_q4k_n16_gu_swiglu_16x16_k64_kh2")]]
kernel decltype(poly_a10_q4k_n16_gu_swiglu_fast_t<16, 2>) poly_a10_q4k_n16_gu_swiglu_fast_t<16, 2>;

template [[host_name("poly_a10_q4k_n16_gu_swiglu_16x16_k64_kh4_fast")]]
kernel decltype(poly_a10_q4k_n16_gu_swiglu_fast_t<16, 4>) poly_a10_q4k_n16_gu_swiglu_fast_t<16, 4>;

template [[host_name("poly_a10_q4k_n16_gu_swiglu_32x16_k64_kh2")]]
kernel decltype(poly_a10_q4k_n16_gu_swiglu_fast_t<32, 2>) poly_a10_q4k_n16_gu_swiglu_fast_t<32, 2>;

template [[host_name("poly_a10_q4k_n16_gu_swiglu_32x16_k64_kh3")]]
kernel decltype(poly_a10_q4k_n16_gu_swiglu_fast_t<32, 3>) poly_a10_q4k_n16_gu_swiglu_fast_t<32, 3>;

struct DenseA10Q4kN16W4ProbeArgs {
    device uint* out;
    uint pad0;
    uint pad1;
};
static_assert(sizeof(DenseA10Q4kN16W4ProbeArgs) == 16, "DenseA10Q4kN16W4ProbeArgs size mismatch");

// One-time startup probe verifying that matmul2d<TM, 16, 64> right-input cooperative tensor matches
// the hardcoded M1 N8-pair rw[0..31] lane mapping assumed by W4_N16_K64_PIPE_LOOP_FAST.
template <int TM>
kernel void poly_a10_q4k_n16_w4_probe_t(constant DenseA10Q4kN16W4ProbeArgs& a [[buffer(0)]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr auto desc = matmul2d_descriptor(TM, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();

    bool lane_ok = (rw.get_capacity() == 32u);
    if (lane_ok) {
        for (uint16_t g = 0; g < 8 && lane_ok; ++g) {
            if (!rw.is_valid_element(uint16_t(g * 4))) { lane_ok = false; break; }
            const auto b = rw.get_multidimensional_index(uint16_t(g * 4));
            lane_ok = ((int(b[0]) & 3) == 0);
            for (uint16_t s = 1; s < 4 && lane_ok; ++s) {
                if (!rw.is_valid_element(uint16_t(g * 4 + s))) { lane_ok = false; break; }
                const auto e = rw.get_multidimensional_index(uint16_t(g * 4 + s));
                lane_ok = (int(e[0]) == int(b[0]) + int(s)) && (int(e[1]) == int(b[1]));
            }
        }
    }
    uint slot = 0u;
    if (lane_ok) {
        const auto i0 = rw.get_multidimensional_index(uint16_t(0));
        const auto i1 = rw.get_multidimensional_index(uint16_t(4));
        const auto i2 = rw.get_multidimensional_index(uint16_t(8));
        const auto i3 = rw.get_multidimensional_index(uint16_t(12));
        const auto i4 = rw.get_multidimensional_index(uint16_t(16));
        const auto i5 = rw.get_multidimensional_index(uint16_t(20));
        const auto i6 = rw.get_multidimensional_index(uint16_t(24));
        const auto i7 = rw.get_multidimensional_index(uint16_t(28));
        lane_ok = (int(i0[0]) >= 0) && (int(i0[0]) < 16) && (int(i1[0]) == int(i0[0])) &&
                  (int(i0[1]) >= 0) && (int(i0[1]) < 8)  && (int(i1[1]) == int(i0[1]) + 8) &&
                  (int(i2[0]) == int(i0[0]) + 16 && int(i2[1]) == int(i0[1])) &&
                  (int(i4[0]) == int(i0[0]) + 32 && int(i4[1]) == int(i0[1])) &&
                  (int(i6[0]) == int(i0[0]) + 48 && int(i6[1]) == int(i0[1])) &&
                  (int(i3[0]) == int(i1[0]) + 16 && int(i3[1]) == int(i1[1])) &&
                  (int(i5[0]) == int(i1[0]) + 32 && int(i5[1]) == int(i1[1])) &&
                  (int(i7[0]) == int(i1[0]) + 48 && int(i7[1]) == int(i1[1]));
        if (lane_ok) {
            slot = (uint(i0[0]) >> 2u) * 8u + uint(i0[1]);
            lane_ok = (slot < 32u);
        }
    }
    const bool all_ok = simd_all(lane_ok);
    const uint mask = simd_or(lane_ok ? (1u << slot) : 0u);
    if (lane == 0u) {
        a.out[0] = (all_ok && mask == 0xFFFFFFFFu) ? 1u : 0u;
    }
}

template [[host_name("poly_a10_q4k_n16_w4_probe_16")]]
kernel decltype(poly_a10_q4k_n16_w4_probe_t<16>) poly_a10_q4k_n16_w4_probe_t<16>;

template [[host_name("poly_a10_q4k_n16_w4_probe_32")]]
kernel decltype(poly_a10_q4k_n16_w4_probe_t<32>) poly_a10_q4k_n16_w4_probe_t<32>;

#undef W4_N16_K64_PIPE_LOOP_FAST
#undef W4_DECODE_Q4K_STEP
#undef W4_DECODE_Q4K_STEP_U8
#undef W4_DECODE_Q4K_STEP_MAGIC
#undef W4_RW_STORE_M1
)MSL";

}  // namespace strata::poly::metal_detail
