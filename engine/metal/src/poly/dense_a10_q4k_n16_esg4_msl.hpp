// metal/src/poly/dense_a10_q4k_n16_esg4_msl.hpp - Embedded Metal 4 MPP source for Apple10 Pro 64G+
// multi-m_tile execution_simdgroups<4> TileQ4K_N16 BK=128 GEMM and stacked fused Gate+Up+SwiGLU
// (rows == 64 and rows in [65..384], eliminating FP16 dequantization suffix prefill traffic):
//   - poly_a10_q4k_n16_esg4_32x64_k128    : 4 SGs, TM=32, TN=64,      BK=128 (17,440 B TGSM)
//   - poly_a10_q4k_n16_esg4_64x64_k128    : 4 SGs, TM=64, TN=64,      BK=128 (17,440 B TGSM)
//   - poly_a10_q4k_n16_gu_esg4_32x32_k128 : 4 SGs, TM=32, TN=32G+32U, BK=128 (17,440 B TGSM)
//   - poly_a10_q4k_n16_gu_esg4_64x32_k128 : 4 SGs, TM=64, TN=32G+32U, BK=128 (17,440 B TGSM)
//
// Embedded as a raw string literal so zero CMakeLists.txt changes or runtime file I/O are needed;
// compiled lazily into library "poly_dense_a10_q4k_n16_esg4" (fast_math=true) strictly on
// verified Apple10 Pro 64G+ tiers (0 compile cost and 0 scratch bytes on all other tiers).
#pragma once

namespace strata::poly::metal_detail {

inline constexpr const char kDenseA10Q4kN16Esg4Msl[] = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct DenseA10Q4kN16Esg4Args {
    device const void* x_h;       // half[rows, ni] (8B aligned)
    device const void* w[8];      // up to 8 TileQ4K_N16 weight matrices [no[j], ni] (16B aligned, no[j] % 64 == 0)
    device void* y[8];            // up to 8 FP32 outputs [rows, no[j]]
    ulong row_bytes;              // (ni / 256) * 144
    uint no[8];
    uint tile_off[9];             // prefix sum of no[j] / 64
    int ni;
    int rows;
    int count;
    float scale;
    uint pad;
};
static_assert(sizeof(DenseA10Q4kN16Esg4Args) == 232, "DenseA10Q4kN16Esg4Args size mismatch");

struct DenseA10Q4kN16Esg4GuArgs {
    device const void* x_h;       // half[rows, ni] (8B aligned)
    device const void* w_gate;    // TileQ4K_N16[n_ff, ni] (16B aligned, n_ff % 32 == 0)
    device const void* w_up;      // TileQ4K_N16[n_ff, ni] (16B aligned, n_ff % 32 == 0)
    device void* out_f16;         // half[rows, n_ff] (16B aligned)
    device void* out_f32;         // unused (nullptr)
    ulong row_bytes;              // (ni / 256) * 144
    int ni;
    int n_ff;
    int rows;
    uint pad;
};
static_assert(sizeof(DenseA10Q4kN16Esg4GuArgs) == 64, "DenseA10Q4kN16Esg4GuArgs size mismatch");

static inline half esg4_hsat(float v) {
    return half(clamp(v, -65504.0f, 65504.0f));
}

static inline float esg4_swiglu(float g, float u) {
    const float gc = max(g, -80.0f);
    const float sig = (g > -80.0f) ? (g / (1.0f + exp(-gc))) : 0.0f;
    return sig * u;
}

static inline uint4 esg4_pack_h8(half4 lo, half4 hi) {
    return uint4(as_type<uint>(lo.xy), as_type<uint>(lo.zw),
                 as_type<uint>(hi.xy), as_type<uint>(hi.zw));
}

// IEEE-754 FP16 magic-bias 0x6400 (1024.0h) nibble decode (0-ULP exact for all n in 0..15).
static inline half4 esg4_u32_lo_nib_h4(uint q) {
    const half2 p02 = as_type<half2>((q & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 p13 = as_type<half2>(((q >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    return half4(p02.x, p13.x, p02.y, p13.y);
}

static inline half4 esg4_u32_hi_nib_h4(uint q) {
    const half2 p02 = as_type<half2>(((q >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 p13 = as_type<half2>(((q >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    return half4(p02.x, p13.x, p02.y, p13.y);
}

static inline void esg4_unpack_k45_scales_u4(uint4 h,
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

static inline bool esg4_find_mat(constant DenseA10Q4kN16Esg4Args& a, uint tx,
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

static inline void esg4_decode_n16_k64_to_tgsm(uint4 qu,
                                               half d0a, half m0a, half d0b, half m0b,
                                               half d1a, half m1a, half d1b, half m1b,
                                               threadgroup half* dst_r0,
                                               threadgroup half* dst_r1,
                                               uint q) {
    const uint kq = q * 4u;
    *reinterpret_cast<threadgroup half4*>(dst_r0 + kq +  0u) = fma(esg4_u32_lo_nib_h4(qu.x), d0a, m0a);
    *reinterpret_cast<threadgroup half4*>(dst_r0 + kq + 16u) = fma(esg4_u32_lo_nib_h4(qu.y), d0a, m0a);
    *reinterpret_cast<threadgroup half4*>(dst_r0 + kq + 32u) = fma(esg4_u32_hi_nib_h4(qu.x), d0b, m0b);
    *reinterpret_cast<threadgroup half4*>(dst_r0 + kq + 48u) = fma(esg4_u32_hi_nib_h4(qu.y), d0b, m0b);
    *reinterpret_cast<threadgroup half4*>(dst_r1 + kq +  0u) = fma(esg4_u32_lo_nib_h4(qu.z), d1a, m1a);
    *reinterpret_cast<threadgroup half4*>(dst_r1 + kq + 16u) = fma(esg4_u32_lo_nib_h4(qu.w), d1a, m1a);
    *reinterpret_cast<threadgroup half4*>(dst_r1 + kq + 32u) = fma(esg4_u32_hi_nib_h4(qu.z), d1b, m1b);
    *reinterpret_cast<threadgroup half4*>(dst_r1 + kq + 48u) = fma(esg4_u32_hi_nib_h4(qu.w), d1b, m1b);
}

static inline void esg4_zero_n16_k64_tgsm(threadgroup half* dst_r0,
                                          threadgroup half* dst_r1,
                                          uint q) {
    const uint kq = q * 4u;
    const half4 z = half4(0.0h);
    *reinterpret_cast<threadgroup half4*>(dst_r0 + kq +  0u) = z;
    *reinterpret_cast<threadgroup half4*>(dst_r0 + kq + 16u) = z;
    *reinterpret_cast<threadgroup half4*>(dst_r0 + kq + 32u) = z;
    *reinterpret_cast<threadgroup half4*>(dst_r0 + kq + 48u) = z;
    *reinterpret_cast<threadgroup half4*>(dst_r1 + kq +  0u) = z;
    *reinterpret_cast<threadgroup half4*>(dst_r1 + kq + 16u) = z;
    *reinterpret_cast<threadgroup half4*>(dst_r1 + kq + 32u) = z;
    *reinterpret_cast<threadgroup half4*>(dst_r1 + kq + 48u) = z;
}

// =================================================================================================
// Multi-m_tile esg<4> TileQ4K_N16 GEMM (4 SGs, TN=64, BK=128, sW[64][136] = 17,440 B <= 20 KiB)
// Supports mul_many (count = 1..8), scale != 1.0, and arbitrary non-TM tail rows via tg.z.
// =================================================================================================
template <int TM>
kernel void poly_a10_q4k_n16_esg4_tn64_k128_t(constant DenseA10Q4kN16Esg4Args& a [[buffer(0)]],
                                              uint3 tg [[threadgroup_position_in_grid]],
                                              ushort sg [[simdgroup_index_in_threadgroup]],
                                              ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TN = 64;
    constexpr int BK = 128;
    constexpr int STRIDE_K = 136;
    constexpr int kTgsmBytes = TN * STRIDE_K * 2 + 32;
    static_assert(kTgsmBytes <= 20480, "esg4_tn64_bk128 TGSM must stay <= 20 KiB");

    int j = 0, tile64 = 0;
    if (!esg4_find_mat(a, tg.x, j, tile64)) return;
    const int no_j = int(a.no[j]);
    const int n0 = tile64 * TN;
    if (n0 >= no_j) return;
    const int r0 = int(tg.z) * TM;
    const int tr = min(TM, a.rows - r0);
    if (tr <= 0) return;

    alignas(16) threadgroup uint4 sW_raw[(TN * STRIDE_K) / 8];
    threadgroup int tg_meta[8];
    if (sg == 0u && lane == 0u) {
        tg_meta[0] = r0;
        tg_meta[1] = tr;
        tg_meta[2] = j;
        tg_meta[3] = n0;
        tg_meta[4] = no_j;
    }

    threadgroup half* sW = reinterpret_cast<threadgroup half*>(sW_raw);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        const_cast<device half*>(static_cast<device const half*>(a.x_h) + ulong(r0) * ulong(a.ni)),
        dextents<int32_t, 2>(a.ni, tr));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW_full(
        sW, dextents<int32_t, 2>(STRIDE_K, TN));
    auto tW = tW_full.template slice<BK, TN>(0, 0);

    constexpr auto desc = matmul2d_descriptor(TM, TN, BK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tW)>, float>();
    const uint16_t cap = acc.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const int n_sb = a.ni >> 8;
    const int tile_g = tile64 * 4 + int(sg);
    const bool sg_valid = (tile_g * 16 < no_j);
    const uint q = uint(lane) >> 3u;
    const uint np = uint(lane) & 7u;
    threadgroup half* dst_r0 = sW + (uint(sg) * 16u + np) * uint(STRIDE_K);
    threadgroup half* dst_r1 = sW + (uint(sg) * 16u + np + 8u) * uint(STRIDE_K);
    device const uint4* tile = reinterpret_cast<device const uint4*>(a.w[j])
                             + (sg_valid ? (ulong(tile_g) * ulong(n_sb) * 144ul) : 0ul);

    if (!sg_valid) {
        esg4_zero_n16_k64_tgsm(dst_r0,       dst_r1,       q);
        esg4_zero_n16_k64_tgsm(dst_r0 + 64u, dst_r1 + 64u, q);
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        const int k_sb = sb << 8;
        half4 d0l, d0h, m0l, m0h, d1l, d1h, m1l, m1h;
        uint4 q0 = uint4(0u), q1 = uint4(0u), q2 = uint4(0u), q3 = uint4(0u);
        if (sg_valid) {
            esg4_unpack_k45_scales_u4(tile[np],      d0l, d0h, m0l, m0h);
            esg4_unpack_k45_scales_u4(tile[np + 8u], d1l, d1h, m1l, m1h);
            q0 = tile[16u + uint(lane)];
            q1 = tile[48u + uint(lane)];
            esg4_decode_n16_k64_to_tgsm(q0, d0l.x, m0l.x, d0l.y, m0l.y, d1l.x, m1l.x, d1l.y, m1l.y, dst_r0,       dst_r1,       q);
            esg4_decode_n16_k64_to_tgsm(q1, d0l.z, m0l.z, d0l.w, m0l.w, d1l.z, m1l.z, d1l.w, m1l.w, dst_r0 + 64u, dst_r1 + 64u, q);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        { auto mA = tX.slice(k_sb +   0, 0); op.run(mA, tW, acc); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_valid) {
            q2 = tile[80u + uint(lane)];
            q3 = tile[112u + uint(lane)];
            tile += 144ul;
            esg4_decode_n16_k64_to_tgsm(q2, d0h.x, m0h.x, d0h.y, m0h.y, d1h.x, m1h.x, d1h.y, m1h.y, dst_r0,       dst_r1,       q);
            esg4_decode_n16_k64_to_tgsm(q3, d0h.z, m0h.z, d0h.w, m0h.w, d1h.z, m1h.z, d1h.w, m1h.w, dst_r0 + 64u, dst_r1 + 64u, q);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        { auto mA = tX.slice(k_sb + 128, 0); op.run(mA, tW, acc); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int ep_r0 = tg_meta[0];
    const int ep_tr = tg_meta[1];
    const int ep_j  = tg_meta[2];
    const int ep_n0 = tg_meta[3];
    const int ep_no = tg_meta[4];
    const float sc = a.scale;
    if (sc != 1.0f) {
        const uint16_t ecap = acc.get_capacity();
        for (uint16_t i = 0; i < ecap; ++i) {
            if (acc.is_valid_element(i)) acc[i] = float(acc[i]) * sc;
        }
    }
    device float* out_y = static_cast<device float*>(a.y[ep_j]);
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(
        out_y + ulong(ep_r0) * ulong(ep_no), dextents<int32_t, 2>(ep_no, ep_tr));
    auto mY = tY.slice(ep_n0, 0);
    acc.store(mY);
}

template [[host_name("poly_a10_q4k_n16_esg4_32x64_k128")]]
kernel decltype(poly_a10_q4k_n16_esg4_tn64_k128_t<32>) poly_a10_q4k_n16_esg4_tn64_k128_t<32>;

template [[host_name("poly_a10_q4k_n16_esg4_64x64_k128")]]
kernel decltype(poly_a10_q4k_n16_esg4_tn64_k128_t<64>) poly_a10_q4k_n16_esg4_tn64_k128_t<64>;

// =================================================================================================
// Multi-m_tile Stacked Fused Gate+Up+SwiGLU -> FP16 (4 SGs, 32G+32U = TN_MM 64, BK=128)
// Reuses sW_raw[17,408 B] for single-pass FP32 epilogue (TM*64*4 <= 16,384 B <= 17,408 B).
// =================================================================================================
template <int TM>
kernel void poly_a10_q4k_n16_gu_esg4_tn32_k128_t(constant DenseA10Q4kN16Esg4GuArgs& a [[buffer(0)]],
                                                 uint3 tg [[threadgroup_position_in_grid]],
                                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                                 ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TN_EFF = 32;
    constexpr int TN_MM = 64;
    constexpr int BK = 128;
    constexpr int STRIDE_K = 136;
    constexpr int kTgsmBytes = TN_MM * STRIDE_K * 2 + 32;
    static_assert(kTgsmBytes <= 20480, "gu_esg4_tn32_bk128 TGSM must stay <= 20 KiB");
    static_assert(TM * TN_MM * 4 <= TN_MM * STRIDE_K * 2, "Full FP32 epilogue must fit in sW");

    const int tile32 = int(tg.x);
    const int n0 = tile32 * TN_EFF;
    if (n0 >= a.n_ff) return;
    const int r0 = int(tg.z) * TM;
    const int tr = min(TM, a.rows - r0);
    if (tr <= 0) return;

    alignas(16) threadgroup uint4 sW_raw[(TN_MM * STRIDE_K) / 8];
    threadgroup int tg_meta[8];
    if (sg == 0u && lane == 0u) {
        tg_meta[0] = r0;
        tg_meta[1] = tr;
        tg_meta[2] = n0;
        tg_meta[3] = a.n_ff;
    }

    threadgroup half* sW = reinterpret_cast<threadgroup half*>(sW_raw);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        const_cast<device half*>(static_cast<device const half*>(a.x_h) + ulong(r0) * ulong(a.ni)),
        dextents<int32_t, 2>(a.ni, tr));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW_full(
        sW, dextents<int32_t, 2>(STRIDE_K, TN_MM));
    auto tW = tW_full.template slice<BK, TN_MM>(0, 0);

    constexpr auto desc = matmul2d_descriptor(TM, TN_MM, BK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tW)>, float>();
    const uint16_t cap = acc.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const int n_sb = a.ni >> 8;
    const bool is_up = (sg >= 2u);
    const uint local_stripe = uint(sg) & 1u;
    const int tile_g = tile32 * 2 + int(local_stripe);
    const bool sg_valid = (tile_g * 16 < a.n_ff);
    const uint q = uint(lane) >> 3u;
    const uint np = uint(lane) & 7u;
    threadgroup half* dst_r0 = sW + (uint(sg) * 16u + np) * uint(STRIDE_K);
    threadgroup half* dst_r1 = sW + (uint(sg) * 16u + np + 8u) * uint(STRIDE_K);
    device const uint4* w_src = reinterpret_cast<device const uint4*>(is_up ? a.w_up : a.w_gate);
    device const uint4* tile = w_src + (sg_valid ? (ulong(tile_g) * ulong(n_sb) * 144ul) : 0ul);

    if (!sg_valid) {
        esg4_zero_n16_k64_tgsm(dst_r0,       dst_r1,       q);
        esg4_zero_n16_k64_tgsm(dst_r0 + 64u, dst_r1 + 64u, q);
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        const int k_sb = sb << 8;
        half4 d0l, d0h, m0l, m0h, d1l, d1h, m1l, m1h;
        uint4 q0 = uint4(0u), q1 = uint4(0u), q2 = uint4(0u), q3 = uint4(0u);
        if (sg_valid) {
            esg4_unpack_k45_scales_u4(tile[np],      d0l, d0h, m0l, m0h);
            esg4_unpack_k45_scales_u4(tile[np + 8u], d1l, d1h, m1l, m1h);
            q0 = tile[16u + uint(lane)];
            q1 = tile[48u + uint(lane)];
            esg4_decode_n16_k64_to_tgsm(q0, d0l.x, m0l.x, d0l.y, m0l.y, d1l.x, m1l.x, d1l.y, m1l.y, dst_r0,       dst_r1,       q);
            esg4_decode_n16_k64_to_tgsm(q1, d0l.z, m0l.z, d0l.w, m0l.w, d1l.z, m1l.z, d1l.w, m1l.w, dst_r0 + 64u, dst_r1 + 64u, q);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        { auto mA = tX.slice(k_sb +   0, 0); op.run(mA, tW, acc); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_valid) {
            q2 = tile[80u + uint(lane)];
            q3 = tile[112u + uint(lane)];
            tile += 144ul;
            esg4_decode_n16_k64_to_tgsm(q2, d0h.x, m0h.x, d0h.y, m0h.y, d1h.x, m1h.x, d1h.y, m1h.y, dst_r0,       dst_r1,       q);
            esg4_decode_n16_k64_to_tgsm(q3, d0h.z, m0h.z, d0h.w, m0h.w, d1h.z, m1h.z, d1h.w, m1h.w, dst_r0 + 64u, dst_r1 + 64u, q);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        { auto mA = tX.slice(k_sb + 128, 0); op.run(mA, tW, acc); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int ep_r0  = tg_meta[0];
    const int ep_tr  = tg_meta[1];
    const int ep_n0  = tg_meta[2];
    const int ep_nff = tg_meta[3];

    threadgroup float* s_f32 = reinterpret_cast<threadgroup float*>(sW_raw);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(
        s_f32, dextents<int32_t, 2>(TN_MM, TM));
    acc.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint4* dst_u4 = reinterpret_cast<device uint4*>(static_cast<device half*>(a.out_f16));
    const ulong nff_u4 = ulong(ep_nff) >> 3ul;
    const uint n0_u4 = uint(ep_n0) >> 3u;
    const uint tid = (uint(sg) << 5u) | uint(lane);
    const uint r_loc = tid >> 2u;  // 0..31
    const uint c8 = tid & 3u;      // 0..3
    for (int rb = 0; rb < TM; rb += 32) {
        const int r_out = rb + int(r_loc);
        if (r_out < ep_tr && (ep_n0 + int(c8) * 8) < ep_nff) {
            const uint bg = uint(r_out) * 64u + c8 * 8u;
            const uint bu = bg + 32u;
            half4 lo, hi;
            lo.x = esg4_hsat(esg4_swiglu(s_f32[bg + 0u], s_f32[bu + 0u]));
            lo.y = esg4_hsat(esg4_swiglu(s_f32[bg + 1u], s_f32[bu + 1u]));
            lo.z = esg4_hsat(esg4_swiglu(s_f32[bg + 2u], s_f32[bu + 2u]));
            lo.w = esg4_hsat(esg4_swiglu(s_f32[bg + 3u], s_f32[bu + 3u]));
            hi.x = esg4_hsat(esg4_swiglu(s_f32[bg + 4u], s_f32[bu + 4u]));
            hi.y = esg4_hsat(esg4_swiglu(s_f32[bg + 5u], s_f32[bu + 5u]));
            hi.z = esg4_hsat(esg4_swiglu(s_f32[bg + 6u], s_f32[bu + 6u]));
            hi.w = esg4_hsat(esg4_swiglu(s_f32[bg + 7u], s_f32[bu + 7u]));
            dst_u4[ulong(ep_r0 + r_out) * nff_u4 + ulong(n0_u4 + c8)] = esg4_pack_h8(lo, hi);
        }
    }
}

template [[host_name("poly_a10_q4k_n16_gu_esg4_32x32_k128")]]
kernel decltype(poly_a10_q4k_n16_gu_esg4_tn32_k128_t<32>) poly_a10_q4k_n16_gu_esg4_tn32_k128_t<32>;

template [[host_name("poly_a10_q4k_n16_gu_esg4_64x32_k128")]]
kernel decltype(poly_a10_q4k_n16_gu_esg4_tn32_k128_t<64>) poly_a10_q4k_n16_gu_esg4_tn32_k128_t<64>;
)MSL";

}  // namespace strata::poly::metal_detail
