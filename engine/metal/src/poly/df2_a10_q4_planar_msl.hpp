// metal/src/poly/df2_a10_q4_planar_msl.hpp - Embedded Apple10 Metal 4 MSL source for 0-VRAM
// TileQ4_0_N16_K128 planar TK=64 0x6400 magic-nibble DFlash-2 GEMM & Fused Gate+Up+SwiGLU.
//
// Compiled lazily into library "poly_df2_a10_q4_planar" (fast_math=true) ONLY on verified
// Apple10 Pro/Ultra tiers when df2_a10_q4 is active (or in explicit parity tests), so
// non-Apple10 GPUs, Q8_0 drafters, AUTOTUNE=0, and FORCE_M3=1 pay zero compile cost.
#pragma once

namespace strata::poly::metal_detail {

inline constexpr const char kDf2A10Q4PlanarMslSource[] = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Df2A10Q4PlanarArgs {
    device const void* x_h;       // half[rows, ni]
    device const void* w[4];      // up to 4 TileQ4_0_N16_K128 matrices [no[j]/16, ni/128]
    device void* y[4];            // up to 4 FP32 outputs [rows, no[j]]
    uint no[4];
    uint tile_off[5];             // prefix sum of no[j] / 16
    int ni;
    int rows;
    int count;
    uint pad;
    uint pad2;
};
static_assert(sizeof(Df2A10Q4PlanarArgs) == 128, "Df2A10Q4PlanarArgs size mismatch");

struct Df2A10Q4PlanarGuArgs {
    device const void* x_h;       // half[rows, ni]
    device const void* w_gate;    // TileQ4_0_N16_K128[n_ff/16, ni/128]
    device const void* w_up;      // TileQ4_0_N16_K128[n_ff/16, ni/128]
    device void* out_f16;         // half[rows, n_ff]
    int ni;
    int n_ff;
    int rows;
    uint pad;
};
static_assert(sizeof(Df2A10Q4PlanarGuArgs) == 48, "Df2A10Q4PlanarGuArgs size mismatch");

struct Df2A10Q4PlanarProbeArgs {
    device uint* out;
    uint pad0;
    uint pad1;
};
static_assert(sizeof(Df2A10Q4PlanarProbeArgs) == 16, "Df2A10Q4PlanarProbeArgs size mismatch");

static inline half df2_q4p_hsat(float v) {
    return half(clamp(v, -65504.0f, 65504.0f));
}

static inline float df2_q4p_swiglu(float g, float u) {
    const float gc = max(g, -80.0f);
    const float sig = (g > -80.0f) ? (g / (1.0f + exp(-gc))) : 0.0f;
    return sig * u;
}

// IEEE-754 FP16 magic-bias 0x6400 (1024.0h) with Q4_0 -8 zero-point folded into -1032.0h:
// Input word `q` holds pre-swizzled bytes [b0, b2, b1, b3] (little-endian), so:
//   - lo(b0, b1) -> out01 = (q0-8, q1-8) * d    (direct packed half2, zero zip/shuffle)
//   - lo(b2, b3) -> out23 = (q2-8, q3-8) * d
//   - hi(b0, b1) -> out01 = (q16-8, q17-8) * d
//   - hi(b2, b3) -> out23 = (q18-8, q19-8) * d
// 0-ULP bit-exact with (half(nibble) - 8.0h) * d for all nibbles in 0..15 and all finite fp16 d.
static inline void df2_q4p_decode_u32_lo(uint q, half d, thread half2& out01, thread half2& out23) {
    const half2 d2 = half2(d);
    out01 = (as_type<half2>((q & 0x000F000Fu) | 0x64006400u) - half2(1032.0h)) * d2;
    out23 = (as_type<half2>(((q >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h)) * d2;
}

static inline void df2_q4p_decode_u32_hi(uint q, half d, thread half2& out01, thread half2& out23) {
    const half2 d2 = half2(d);
    out01 = (as_type<half2>(((q >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h)) * d2;
    out23 = (as_type<half2>(((q >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h)) * d2;
}

static inline bool df2_q4p_find_mat(constant Df2A10Q4PlanarArgs& a, uint tx,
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

// Decodes one 16x64 TileQ4_0_N16 chunk (2 Q4_0 blocks: b0 for k=0..31, b1 for k=32..63) directly
// into matmul2d<TM, 16, 64> right-input cooperative tensor rw[0..31] (M1 N8-pair mapping):
//   rw[ 0.. 3] = (np,   k=4q+ 0.. 3) = qu.x lo      rw[ 4.. 7] = (np+8, k=4q+ 0.. 3) = qu.z lo
//   rw[ 8..11] = (np,   k=4q+16..19) = qu.x hi      rw[12..15] = (np+8, k=4q+16..19) = qu.z hi
//   rw[16..19] = (np,   k=4q+32..35) = qu.y lo      rw[20..23] = (np+8, k=4q+32..35) = qu.w lo
//   rw[24..27] = (np,   k=4q+48..51) = qu.y hi      rw[28..31] = (np+8, k=4q+48..51) = qu.w hi
#define DF2_Q4P_DECODE_CHUNK_TO_RW(QU4, D0A, D0B, D1A, D1B) \
    do { \
        half2 _a01, _a23, _b01, _b23, _c01, _c23, _d01, _d23; \
        df2_q4p_decode_u32_lo((QU4).x, (D0A), _a01, _a23); \
        df2_q4p_decode_u32_hi((QU4).x, (D0A), _b01, _b23); \
        rw[ 0] = _a01.x; rw[ 1] = _a01.y; rw[ 2] = _a23.x; rw[ 3] = _a23.y; \
        rw[ 8] = _b01.x; rw[ 9] = _b01.y; rw[10] = _b23.x; rw[11] = _b23.y; \
        df2_q4p_decode_u32_lo((QU4).z, (D1A), _c01, _c23); \
        df2_q4p_decode_u32_hi((QU4).z, (D1A), _d01, _d23); \
        rw[ 4] = _c01.x; rw[ 5] = _c01.y; rw[ 6] = _c23.x; rw[ 7] = _c23.y; \
        rw[12] = _d01.x; rw[13] = _d01.y; rw[14] = _d23.x; rw[15] = _d23.y; \
        df2_q4p_decode_u32_lo((QU4).y, (D0B), _a01, _a23); \
        df2_q4p_decode_u32_hi((QU4).y, (D0B), _b01, _b23); \
        rw[16] = _a01.x; rw[17] = _a01.y; rw[18] = _a23.x; rw[19] = _a23.y; \
        rw[24] = _b01.x; rw[25] = _b01.y; rw[26] = _b23.x; rw[27] = _b23.y; \
        df2_q4p_decode_u32_lo((QU4).w, (D1B), _c01, _c23); \
        df2_q4p_decode_u32_hi((QU4).w, (D1B), _d01, _d23); \
        rw[20] = _c01.x; rw[21] = _c01.y; rw[22] = _c23.x; rw[23] = _c23.y; \
        rw[28] = _d01.x; rw[29] = _d01.y; rw[30] = _d23.x; rw[31] = _d23.y; \
    } while (0)

#define DF2_Q4P_N16_K128_LOOP(W_BASE, TILE_G, N_T, T0, T1, RUN_STEP) \
    do { \
        device const uint4* _tile = reinterpret_cast<device const uint4*>(W_BASE) \
                                  + (ulong(TILE_G) * ulong(N_T) + ulong(T0)) * 72ul; \
        const auto _ix0 = rw.get_multidimensional_index(uint16_t(0)); \
        const uint _q = uint(_ix0[0]) >> 2u; \
        const uint _np = uint(_ix0[1]); \
        const uint _slot = _q * 8u + _np; \
        if ((T0) < (T1)) { \
            uint4 _s_cur = _tile[_np]; \
            uint4 _q_cur = _tile[8u + _slot]; \
            for (int _t = (T0); _t < (T1); ++_t) { \
                const half4 _d0 = as_type<half4>(_s_cur.xy); \
                const half4 _d1 = as_type<half4>(_s_cur.zw); \
                const uint4 _q_nxt = _tile[40u + _slot]; \
                DF2_Q4P_DECODE_CHUNK_TO_RW(_q_cur, _d0.x, _d0.y, _d1.x, _d1.y); \
                RUN_STEP(_t, 0) \
                _tile += 72ul; \
                if (_t + 1 < (T1)) { \
                    _s_cur = _tile[_np]; \
                    _q_cur = _tile[8u + _slot]; \
                } \
                DF2_Q4P_DECODE_CHUNK_TO_RW(_q_nxt, _d0.z, _d0.w, _d1.z, _d1.w); \
                RUN_STEP(_t, 64) \
            } \
        } \
    } while (0)

// Startup M1 N8-pair cooperative tensor layout probe for TM in {16, 32, 64}.
template <int TM>
kernel void df2_a10_q4_planar_probe_t(constant Df2A10Q4PlanarProbeArgs& a [[buffer(0)]],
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

template [[host_name("df2_a10_q4_planar_probe_16")]]
kernel decltype(df2_a10_q4_planar_probe_t<16>) df2_a10_q4_planar_probe_t<16>;
template [[host_name("df2_a10_q4_planar_probe_32")]]
kernel decltype(df2_a10_q4_planar_probe_t<32>) df2_a10_q4_planar_probe_t<32>;
template [[host_name("df2_a10_q4_planar_probe_64")]]
kernel decltype(df2_a10_q4_planar_probe_t<64>) df2_a10_q4_planar_probe_t<64>;

// Single-Accumulator TileQ4_0_N16 GEMM (TM x 16, TK=64, M_ACC=1, zero atomics, 0x6400 magic).
template <int TM, int K_SG>
kernel void df2_a10_q4_planar_gemm_t(constant Df2A10Q4PlanarArgs& a [[buffer(0)]],
                                     uint3 tg [[threadgroup_position_in_grid]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TN = 16;
    constexpr int TK = 64;
    static_assert(K_SG * TM * TN * 4 <= 16384, "epilogue reduction TGSM must fit in <= 16 KiB");

    int j = 0, tile_g = 0;
    if (!df2_q4p_find_mat(a, tg.x, j, tile_g)) return;
    const int no_j = int(a.no[j]);
    const int n0 = tile_g * TN;
    if (n0 >= no_j) return;
    const int r0 = int(tg.z) * TM;
    const int tr = min(TM, a.rows - r0);
    if (tr <= 0) return;

    // A10P-L38 / A10U-L131: Preserve epilogue metadata in TGSM across matmul2d K-loops.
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

    const int n_t = a.ni >> 7;
    const int t0 = (n_t * int(sg)) / K_SG;
    const int t1 = (n_t * (int(sg) + 1)) / K_SG;

#define DF2_Q4P_RUN_SINGLE(T, KOFF) { auto _mA = tX.slice(((T) << 7) + (KOFF), 0); op.run(_mA, rw, acc); }
    DF2_Q4P_N16_K128_LOOP(a.w[j], tile_g, n_t, t0, t1, DF2_Q4P_RUN_SINGLE);
#undef DF2_Q4P_RUN_SINGLE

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
            out_y[ulong(ep_r0 + r) * ulong(ep_no) + ulong(ep_n0 + f)] = sum;
        }
    }
}

// 5 validated GEMM winners (no 16x32 / 32x32 killed variants).
template [[host_name("df2_a10_q4_planar_16x16_k64_k4")]]
kernel decltype(df2_a10_q4_planar_gemm_t<16, 4>) df2_a10_q4_planar_gemm_t<16, 4>;
template [[host_name("df2_a10_q4_planar_16x16_k64_k8")]]
kernel decltype(df2_a10_q4_planar_gemm_t<16, 8>) df2_a10_q4_planar_gemm_t<16, 8>;
template [[host_name("df2_a10_q4_planar_32x16_k64_k2")]]
kernel decltype(df2_a10_q4_planar_gemm_t<32, 2>) df2_a10_q4_planar_gemm_t<32, 2>;
template [[host_name("df2_a10_q4_planar_32x16_k64_k4")]]
kernel decltype(df2_a10_q4_planar_gemm_t<32, 4>) df2_a10_q4_planar_gemm_t<32, 4>;
template [[host_name("df2_a10_q4_planar_64x16_k64_k2")]]
kernel decltype(df2_a10_q4_planar_gemm_t<64, 2>) df2_a10_q4_planar_gemm_t<64, 2>;

// Fused Gate+Up+SwiGLU -> FP16 (TM x 16, TK=64, 2*K_HALF SGs: K_HALF gate + K_HALF up).
template <int TM, int K_HALF>
kernel void df2_a10_q4_planar_gu_t(constant Df2A10Q4PlanarGuArgs& a [[buffer(0)]],
                                   uint3 tg [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TN = 16;
    constexpr int TK = 64;
    static_assert(2 * K_HALF * TM * TN * 4 <= 16384, "GU epilogue TGSM must fit in <= 16 KiB");

    const int tile_g = int(tg.x);
    const int n0 = tile_g * TN;
    if (n0 >= a.n_ff) return;
    const int r0 = int(tg.z) * TM;
    const int tr = min(TM, a.rows - r0);
    if (tr <= 0) return;

    // A10P-L38 / A10U-L131: Preserve epilogue metadata in TGSM across matmul2d K-loops.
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
    device const void* w_src = is_up ? a.w_up : a.w_gate;
    const int n_t = a.ni >> 7;
    const int t0 = (n_t * ksg) / K_HALF;
    const int t1 = (n_t * (ksg + 1)) / K_HALF;

#define DF2_Q4P_RUN_GU(T, KOFF) { auto _mA = tX.slice(((T) << 7) + (KOFF), 0); op.run(_mA, rw, acc); }
    DF2_Q4P_N16_K128_LOOP(w_src, tile_g, n_t, t0, t1, DF2_Q4P_RUN_GU);
#undef DF2_Q4P_RUN_GU

    threadgroup float red[2 * K_HALF][TM * TN];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int ep_r0 = tg_meta[0];
    const int ep_tr = tg_meta[1];
    const int ep_n0 = tg_meta[2];
    device half* out_f16 = static_cast<device half*>(a.out_f16);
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
            const float res = df2_q4p_swiglu(gv, uv);
            out_f16[ulong(ep_r0 + r) * ulong(a.n_ff) + ulong(ep_n0 + f)] = df2_q4p_hsat(res);
        }
    }
}

// 4 validated fused Gate+Up+SwiGLU winners.
template [[host_name("df2_a10_q4_planar_gu_16x16_kh2")]]
kernel decltype(df2_a10_q4_planar_gu_t<16, 2>) df2_a10_q4_planar_gu_t<16, 2>;
template [[host_name("df2_a10_q4_planar_gu_32x16_kh2")]]
kernel decltype(df2_a10_q4_planar_gu_t<32, 2>) df2_a10_q4_planar_gu_t<32, 2>;
template [[host_name("df2_a10_q4_planar_gu_32x16_kh4")]]
kernel decltype(df2_a10_q4_planar_gu_t<32, 4>) df2_a10_q4_planar_gu_t<32, 4>;
template [[host_name("df2_a10_q4_planar_gu_64x16_kh2")]]
kernel decltype(df2_a10_q4_planar_gu_t<64, 2>) df2_a10_q4_planar_gu_t<64, 2>;

#undef DF2_Q4P_N16_K128_LOOP
#undef DF2_Q4P_DECODE_CHUNK_TO_RW
)MSL";

}  // namespace strata::poly::metal_detail
