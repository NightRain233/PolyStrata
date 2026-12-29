// metal/src/poly/dense_a10_q4k_hoist_msl.hpp - Embedded Metal 4 MPP source for Super-Block Hoisted Q4_K
// Apple10 dense GEMM and fused Gate+Up+SwiGLU -> FP16 kernels (opt-in via STRATA_METAL_MUSE_Q4K_MPP=1).
//
// Embedded as a raw string literal so zero CMakeLists.txt changes or runtime file I/O are needed;
// compiled lazily into library "poly_dense_a10_q4k_hoist" (fast_math=true) ONLY when enabled on Apple10.
#pragma once

namespace strata::poly::metal_detail {

inline constexpr const char kDenseA10Q4kHoistMsl[] = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct DenseA10Q4kHoistArgs {
    device const void* x_h;       // half[rows, ni]
    device const void* w[8];      // up to 8 Q4_K weight matrices [no[j], ni] (16B aligned)
    device void* y[8];            // up to 8 FP32 outputs [rows, no[j]]
    ulong row_bytes;              // (ni / 256) * 144
    uint no[8];
    uint tile_off[9];             // prefix sum of ceil(no[j] / TN)
    int ni;
    int rows;
    int count;
    float scale;
    uint pad;
};
static_assert(sizeof(DenseA10Q4kHoistArgs) == 232, "DenseA10Q4kHoistArgs size mismatch");

struct DenseA10Q4kHoistGuArgs {
    device const void* x_h;       // half[rows, ni]
    device const void* w_gate;    // Q4_K[n_ff, ni] (16B aligned)
    device const void* w_up;      // Q4_K[n_ff, ni] (16B aligned)
    device void* out_f16;         // half[rows, n_ff]
    device void* out_f32;         // optional float[rows, n_ff] (may be nullptr)
    ulong row_bytes;              // (ni / 256) * 144
    int ni;
    int n_ff;
    int rows;
    uint pad;
};
static_assert(sizeof(DenseA10Q4kHoistGuArgs) == 64, "DenseA10Q4kHoistGuArgs size mismatch");

static inline float q4k_hoist_swiglu(float g, float u) {
    const float gc = max(g, -80.0f);
    const float sig = (g > -80.0f) ? (g / (1.0f + exp(-gc))) : 0.0f;
    return sig * u;
}

static inline uint4 q4k_hoist_pack_h8(half4 lo, half4 hi) {
    return uint4(as_type<uint>(lo.xy), as_type<uint>(lo.zw),
                 as_type<uint>(hi.xy), as_type<uint>(hi.zw));
}

static inline void q4k_hoist_unpack_scales_h4(uint4 hdr,
                                              thread half4& d_lo, thread half4& d_hi,
                                              thread half4& nm_lo, thread half4& nm_hi) {
    const half2 dm = as_type<half2>(hdr.x);
    const float df = float(dm.x);
    const float dmf = float(dm.y);
    d_lo  = half4(clamp(float4(as_type<uchar4>(hdr.y & 0x3F3F3F3Fu)) * df, -65504.0f, 65504.0f));
    nm_lo = half4(clamp(-(float4(as_type<uchar4>(hdr.z & 0x3F3F3F3Fu)) * dmf), -65504.0f, 65504.0f));
    const uint sc_hi4 = (hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2u) & 0x30303030u);
    const uint mn_hi4 = ((hdr.w >> 4u) & 0x0F0F0F0Fu) | ((hdr.z >> 2u) & 0x30303030u);
    d_hi  = half4(clamp(float4(as_type<uchar4>(sc_hi4)) * df, -65504.0f, 65504.0f));
    nm_hi = half4(clamp(-(float4(as_type<uchar4>(mn_hi4)) * dmf), -65504.0f, 65504.0f));
}

static inline half q4k_hoist_decode_scalar(device const uchar* w_base, ulong row_bytes, int n_col, int k) {
    device const uchar* bl = w_base + ulong(n_col) * row_bytes + ulong(k >> 8) * 144ul;
    const int j = k & 255;
    const int g = j >> 6;
    const int hi = (j >> 5) & 1;
    const int l = j & 31;
    const int sub = 2 * g + hi;
    device const uchar* sc = bl + 4;
    uint s_u, m_u;
    if (sub < 4) {
        s_u = uint(sc[sub] & 63);
        m_u = uint(sc[sub + 4] & 63);
    } else {
        s_u = uint((sc[sub + 4] & 0xF) | ((sc[sub - 4] >> 6) << 4));
        m_u = uint((sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4));
    }
    const float d1 = float(*reinterpret_cast<device const half*>(bl)) * float(s_u);
    const float m1 = float(*reinterpret_cast<device const half*>(bl + 2)) * float(m_u);
    const uchar qb = bl[16 + 32 * g + l];
    const uint q = hi ? (uint(qb) >> 4u) : (uint(qb) & 0xFu);
    return half(clamp(d1 * float(q) - m1, -65504.0f, 65504.0f));
}

// =================================================================================================
// Per-SG Super-Block Hoisted Q4_K Accumulator #1: Per-SG TGSM Slice
//   - 128-bit uint4 loads for header & qs (1x hdr + 1x qs load per 256-elem super-block)
//   - Zero cross-SG barriers inside K-loop; loops `for (int sb = sg_k; sb < n_sb; sb += K_STRIDE)`
//     so arbitrary ni % 256 == 0 (e.g. n_sb = 26, 78) works without padding.
//   - sg_buf holds TN * 8 uint4s (= TN * 128B = 2 x [TN, 32] halfs; aliased with [16, TN] float red).
// =================================================================================================
template <int TN, int K_STRIDE>
static inline void q4k_hoist_tgsm_accum(device const uchar* w_base, ulong row_bytes,
                                        device const half* x_tile, int ni, int no,
                                        int n0, int tile_rows, int sg_k, ushort lane,
                                        threadgroup uint4* sg_buf) {
    constexpr int TM = 16;
    constexpr int TK = 32;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        const_cast<device half*>(x_tile), dextents<int32_t, 2>(ni, tile_rows));
    threadgroup half* sB_lo = reinterpret_cast<threadgroup half*>(sg_buf);
    threadgroup half* sB_hi = sB_lo + TN * TK;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB_lo(sB_lo, dextents<int32_t, 2>(TK, TN));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB_hi(sB_hi, dextents<int32_t, 2>(TK, TN));

    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tB_lo)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const int n_sb = ni >> 8;
    if constexpr (TN == 16) {
        const uint row = uint(lane) >> 1u;     // 0..15
        const uint half16 = uint(lane) & 1u;   // 0..1 (16 bytes of qs)
        const int ncol = n0 + int(row);
        const bool valid = (ncol < no);
        device const uchar* wrow = valid ? (w_base + ulong(ncol) * row_bytes) : w_base;
        threadgroup uint4* dst_lo = reinterpret_cast<threadgroup uint4*>(sB_lo + row * 32u + half16 * 16u);
        threadgroup uint4* dst_hi = reinterpret_cast<threadgroup uint4*>(sB_hi + row * 32u + half16 * 16u);

        for (int sb = sg_k; sb < n_sb; sb += K_STRIDE) {
            device const uchar* bl = wrow + ulong(sb) * 144ul;
            half4 d_lo = half4(0.0h), d_hi = half4(0.0h), nm_lo = half4(0.0h), nm_hi = half4(0.0h);
            if (valid) {
                const uint4 hdr = *reinterpret_cast<device const uint4*>(bl);
                q4k_hoist_unpack_scales_h4(hdr, d_lo, d_hi, nm_lo, nm_hi);
            }
            const int k_sb = sb << 8;
#pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                const half dl0 = (g == 0) ? d_lo.x  : (g == 1) ? d_lo.z  : (g == 2) ? d_hi.x  : d_hi.z;
                const half nm0 = (g == 0) ? nm_lo.x : (g == 1) ? nm_lo.z : (g == 2) ? nm_hi.x : nm_hi.z;
                const half dl1 = (g == 0) ? d_lo.y  : (g == 1) ? d_lo.w  : (g == 2) ? d_hi.y  : d_hi.w;
                const half nm1 = (g == 0) ? nm_lo.y : (g == 1) ? nm_lo.w : (g == 2) ? nm_hi.y : nm_hi.w;
                const uint4 q4 = valid
                    ? *reinterpret_cast<device const uint4*>(bl + 16u + uint(g) * 32u + half16 * 16u)
                    : uint4(0u);
                const half4 a0 = fma(half4(as_type<uchar4>(q4.x & 0x0F0F0F0Fu)), dl0, nm0);
                const half4 a1 = fma(half4(as_type<uchar4>(q4.y & 0x0F0F0F0Fu)), dl0, nm0);
                const half4 a2 = fma(half4(as_type<uchar4>(q4.z & 0x0F0F0F0Fu)), dl0, nm0);
                const half4 a3 = fma(half4(as_type<uchar4>(q4.w & 0x0F0F0F0Fu)), dl0, nm0);
                dst_lo[0] = q4k_hoist_pack_h8(a0, a1);
                dst_lo[1] = q4k_hoist_pack_h8(a2, a3);
                const half4 b0 = fma(half4(as_type<uchar4>((q4.x >> 4u) & 0x0F0F0F0Fu)), dl1, nm1);
                const half4 b1 = fma(half4(as_type<uchar4>((q4.y >> 4u) & 0x0F0F0F0Fu)), dl1, nm1);
                const half4 b2 = fma(half4(as_type<uchar4>((q4.z >> 4u) & 0x0F0F0F0Fu)), dl1, nm1);
                const half4 b3 = fma(half4(as_type<uchar4>((q4.w >> 4u) & 0x0F0F0F0Fu)), dl1, nm1);
                dst_hi[0] = q4k_hoist_pack_h8(b0, b1);
                dst_hi[1] = q4k_hoist_pack_h8(b2, b3);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                auto mA_lo = tX.slice(k_sb + g * 64, 0);
                op.run(mA_lo, tB_lo, acc);
                auto mA_hi = tX.slice(k_sb + g * 64 + 32, 0);
                op.run(mA_hi, tB_hi, acc);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        // TN == 32: 1 lane per output row (zero redundant header loads across lanes).
        const uint row = uint(lane);
        const int ncol = n0 + int(row);
        const bool valid = (ncol < no);
        device const uchar* wrow = valid ? (w_base + ulong(ncol) * row_bytes) : w_base;
        threadgroup uint4* dst_lo = reinterpret_cast<threadgroup uint4*>(sB_lo + row * 32u);
        threadgroup uint4* dst_hi = reinterpret_cast<threadgroup uint4*>(sB_hi + row * 32u);

        for (int sb = sg_k; sb < n_sb; sb += K_STRIDE) {
            device const uchar* bl = wrow + ulong(sb) * 144ul;
            half4 d_lo = half4(0.0h), d_hi = half4(0.0h), nm_lo = half4(0.0h), nm_hi = half4(0.0h);
            if (valid) {
                const uint4 hdr = *reinterpret_cast<device const uint4*>(bl);
                q4k_hoist_unpack_scales_h4(hdr, d_lo, d_hi, nm_lo, nm_hi);
            }
            const int k_sb = sb << 8;
#pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                const half dl0 = (g == 0) ? d_lo.x  : (g == 1) ? d_lo.z  : (g == 2) ? d_hi.x  : d_hi.z;
                const half nm0 = (g == 0) ? nm_lo.x : (g == 1) ? nm_lo.z : (g == 2) ? nm_hi.x : nm_hi.z;
                const half dl1 = (g == 0) ? d_lo.y  : (g == 1) ? d_lo.w  : (g == 2) ? d_hi.y  : d_hi.w;
                const half nm1 = (g == 0) ? nm_lo.y : (g == 1) ? nm_lo.w : (g == 2) ? nm_hi.y : nm_hi.w;
                device const uint4* qp = reinterpret_cast<device const uint4*>(bl + 16u + uint(g) * 32u);
                const uint4 q0 = valid ? qp[0] : uint4(0u);
                const uint4 q1 = valid ? qp[1] : uint4(0u);
                dst_lo[0] = q4k_hoist_pack_h8(fma(half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), dl0, nm0),
                                              fma(half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), dl0, nm0));
                dst_lo[1] = q4k_hoist_pack_h8(fma(half4(as_type<uchar4>(q0.z & 0x0F0F0F0Fu)), dl0, nm0),
                                              fma(half4(as_type<uchar4>(q0.w & 0x0F0F0F0Fu)), dl0, nm0));
                dst_lo[2] = q4k_hoist_pack_h8(fma(half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), dl0, nm0),
                                              fma(half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), dl0, nm0));
                dst_lo[3] = q4k_hoist_pack_h8(fma(half4(as_type<uchar4>(q1.z & 0x0F0F0F0Fu)), dl0, nm0),
                                              fma(half4(as_type<uchar4>(q1.w & 0x0F0F0F0Fu)), dl0, nm0));
                dst_hi[0] = q4k_hoist_pack_h8(fma(half4(as_type<uchar4>((q0.x >> 4u) & 0x0F0F0F0Fu)), dl1, nm1),
                                              fma(half4(as_type<uchar4>((q0.y >> 4u) & 0x0F0F0F0Fu)), dl1, nm1));
                dst_hi[1] = q4k_hoist_pack_h8(fma(half4(as_type<uchar4>((q0.z >> 4u) & 0x0F0F0F0Fu)), dl1, nm1),
                                              fma(half4(as_type<uchar4>((q0.w >> 4u) & 0x0F0F0F0Fu)), dl1, nm1));
                dst_hi[2] = q4k_hoist_pack_h8(fma(half4(as_type<uchar4>((q1.x >> 4u) & 0x0F0F0F0Fu)), dl1, nm1),
                                              fma(half4(as_type<uchar4>((q1.y >> 4u) & 0x0F0F0F0Fu)), dl1, nm1));
                dst_hi[3] = q4k_hoist_pack_h8(fma(half4(as_type<uchar4>((q1.z >> 4u) & 0x0F0F0F0Fu)), dl1, nm1),
                                              fma(half4(as_type<uchar4>((q1.w >> 4u) & 0x0F0F0F0Fu)), dl1, nm1));
                simdgroup_barrier(mem_flags::mem_threadgroup);
                auto mA_lo = tX.slice(k_sb + g * 64, 0);
                op.run(mA_lo, tB_lo, acc);
                auto mA_hi = tX.slice(k_sb + g * 64 + 32, 0);
                op.run(mA_hi, tB_hi, acc);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Store acc into the first half of this SG's slice (TN * 64B <= TN * 128B).
    threadgroup float* red_sg = reinterpret_cast<threadgroup float*>(sg_buf);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(red_sg, dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
}

// =================================================================================================
// Per-SG Super-Block Hoisted Q4_K Accumulator #2: Zero-TGSM Direct COOP_K4 rw (TN == 16)
// =================================================================================================
template <int K_STRIDE>
static inline void q4k_hoist_coop_16_accum(device const uchar* w_base, ulong row_bytes,
                                           device const half* x_tile, int ni, int no,
                                           int n0, int tile_rows, int sg_k,
                                           threadgroup float* red_sg) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 32;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        const_cast<device half*>(x_tile), dextents<int32_t, 2>(ni, tile_rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const int n_sb = ni >> 8;
    const uint16_t cap = rw.get_capacity();
    constexpr uint16_t half_cap = 8u;
    bool my_k4 = (cap == 16u);
    if (my_k4) {
#pragma clang loop unroll(full)
        for (uint16_t c = 0; c < half_cap; c += 4) {
            if (!rw.is_valid_element(c) || !rw.is_valid_element(uint16_t(c + half_cap))) {
                my_k4 = false;
                break;
            }
            const auto ix_lo = rw.get_multidimensional_index(c);
            const auto ix_hi = rw.get_multidimensional_index(uint16_t(c + half_cap));
            if ((ix_lo[0] & 3) != 0 || ix_lo[0] < 0 || ix_lo[0] >= 16 ||
                ix_hi[0] != ix_lo[0] + 16 || ix_hi[1] != ix_lo[1]) {
                my_k4 = false;
            }
#pragma clang loop unroll(full)
            for (uint16_t d = 1; d < 4; ++d) {
                if (!rw.is_valid_element(uint16_t(c + d)) ||
                    !rw.is_valid_element(uint16_t(c + half_cap + d))) {
                    my_k4 = false;
                    break;
                }
                const auto id_lo = rw.get_multidimensional_index(uint16_t(c + d));
                const auto id_hi = rw.get_multidimensional_index(uint16_t(c + half_cap + d));
                if (id_lo[0] != ix_lo[0] + int(d) || id_lo[1] != ix_lo[1] ||
                    id_hi[0] != ix_hi[0] + int(d) || id_hi[1] != ix_hi[1]) {
                    my_k4 = false;
                }
            }
        }
    }

    if (simd_all(my_k4)) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = n0 + int(ix0[1]);
        const int ncol1 = n0 + int(ix1[1]);
        const uint l0 = uint(ix0[0]);
        const uint l1 = uint(ix1[0]);
        const bool v0 = (ncol0 < no);
        const bool v1 = (ncol1 < no);
        device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * row_bytes) : w_base;
        device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * row_bytes) : w_base;

        for (int sb = sg_k; sb < n_sb; sb += K_STRIDE) {
            device const uchar* bl0 = wrow0 + ulong(sb) * 144ul;
            device const uchar* bl1 = wrow1 + ulong(sb) * 144ul;
            half4 d0_lo = half4(0.0h), d0_hi = half4(0.0h), nm0_lo = half4(0.0h), nm0_hi = half4(0.0h);
            half4 d1_lo = half4(0.0h), d1_hi = half4(0.0h), nm1_lo = half4(0.0h), nm1_hi = half4(0.0h);
            if (v0) q4k_hoist_unpack_scales_h4(*reinterpret_cast<device const uint4*>(bl0), d0_lo, d0_hi, nm0_lo, nm0_hi);
            if (v1) q4k_hoist_unpack_scales_h4(*reinterpret_cast<device const uint4*>(bl1), d1_lo, d1_hi, nm1_lo, nm1_hi);
            const int k_sb = sb << 8;
#pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                const half d0a = (g == 0) ? d0_lo.x  : (g == 1) ? d0_lo.z  : (g == 2) ? d0_hi.x  : d0_hi.z;
                const half m0a = (g == 0) ? nm0_lo.x : (g == 1) ? nm0_lo.z : (g == 2) ? nm0_hi.x : nm0_hi.z;
                const half d1a = (g == 0) ? d1_lo.x  : (g == 1) ? d1_lo.z  : (g == 2) ? d1_hi.x  : d1_hi.z;
                const half m1a = (g == 0) ? nm1_lo.x : (g == 1) ? nm1_lo.z : (g == 2) ? nm1_hi.x : nm1_hi.z;
                const half d0b = (g == 0) ? d0_lo.y  : (g == 1) ? d0_lo.w  : (g == 2) ? d0_hi.y  : d0_hi.w;
                const half m0b = (g == 0) ? nm0_lo.y : (g == 1) ? nm0_lo.w : (g == 2) ? nm0_hi.y : nm0_hi.w;
                const half d1b = (g == 0) ? d1_lo.y  : (g == 1) ? d1_lo.w  : (g == 2) ? d1_hi.y  : d1_hi.w;
                const half m1b = (g == 0) ? nm1_lo.y : (g == 1) ? nm1_lo.w : (g == 2) ? nm1_hi.y : nm1_hi.w;

                uint q0a = 0u, q0b = 0u, q1a = 0u, q1b = 0u;
                if (v0) {
                    device const uchar* p0 = bl0 + 16u + uint(g) * 32u + l0;
                    q0a = *reinterpret_cast<device const uint*>(p0);
                    q0b = *reinterpret_cast<device const uint*>(p0 + 16u);
                }
                if (v1) {
                    device const uchar* p1 = bl1 + 16u + uint(g) * 32u + l1;
                    q1a = *reinterpret_cast<device const uint*>(p1);
                    q1b = *reinterpret_cast<device const uint*>(p1 + 16u);
                }
                {
                    const half4 w0a = fma(half4(as_type<uchar4>(q0a & 0x0F0F0F0Fu)), d0a, m0a);
                    const half4 w0b = fma(half4(as_type<uchar4>(q0b & 0x0F0F0F0Fu)), d0a, m0a);
                    const half4 w1a = fma(half4(as_type<uchar4>(q1a & 0x0F0F0F0Fu)), d1a, m1a);
                    const half4 w1b = fma(half4(as_type<uchar4>(q1b & 0x0F0F0F0Fu)), d1a, m1a);
                    rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                    rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                    rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                    auto mA = tX.slice(k_sb + g * 64, 0);
                    op.run(mA, rw, acc);
                }
                {
                    const half4 w0a = fma(half4(as_type<uchar4>((q0a >> 4u) & 0x0F0F0F0Fu)), d0b, m0b);
                    const half4 w0b = fma(half4(as_type<uchar4>((q0b >> 4u) & 0x0F0F0F0Fu)), d0b, m0b);
                    const half4 w1a = fma(half4(as_type<uchar4>((q1a >> 4u) & 0x0F0F0F0Fu)), d1b, m1b);
                    const half4 w1b = fma(half4(as_type<uchar4>((q1b >> 4u) & 0x0F0F0F0Fu)), d1b, m1b);
                    rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                    rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                    rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                    auto mA = tX.slice(k_sb + g * 64 + 32, 0);
                    op.run(mA, rw, acc);
                }
            }
        }
    } else {
        for (int sb = sg_k; sb < n_sb; sb += K_STRIDE) {
            for (int sub = 0; sub < 8; ++sub) {
                const int k0 = (sb << 8) + (sub << 5);
                for (uint16_t i = 0; i < cap; ++i) {
                    if (rw.is_valid_element(i)) {
                        const auto ix = rw.get_multidimensional_index(i);
                        const int ncol = n0 + int(ix[1]);
                        rw[i] = (ncol < no) ? q4k_hoist_decode_scalar(w_base, row_bytes, ncol, k0 + int(ix[0])) : 0.0h;
                    }
                }
                auto mA = tX.slice(k0, 0);
                op.run(mA, rw, acc);
            }
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(red_sg, dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
}

#ifndef POLY_Q4K_HOIST_M5U_ONLY
// =================================================================================================
// Kernel 1: poly_a10_q4k_hoist_coop_16_k4 (TN=16, K_SG=4, 128 threads, count = 1..8, scale)
//   Winner for q_gate, wo, lm_head (M=2..8), ffn_down (M=13..16), and multi-matrix QKV+Gate fusion.
// =================================================================================================
kernel void poly_a10_q4k_hoist_coop_16_k4(constant DenseA10Q4kHoistArgs& a [[buffer(0)]],
                                          uint3 tg [[threadgroup_position_in_grid]],
                                          ushort sg [[simdgroup_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int K_SG = 4;

    int j = -1;
    int n0 = 0;
    if (a.count == 1) {
        j = 0;
        n0 = int(tg.x) * TN;
    } else {
        const uint tx = tg.x;
        for (int k = 0; k < a.count; ++k) {
            if (tx >= a.tile_off[k] && tx < a.tile_off[k + 1]) {
                j = k;
                n0 = int(tx - a.tile_off[k]) * TN;
                break;
            }
        }
        if (j < 0) return;
    }
    const int no_j = int(a.no[j]);
    if (n0 >= no_j) return;
    const int r0 = int(tg.z) * TM;
    const int tile_rows = min(TM, a.rows - r0);
    if (tile_rows <= 0) return;

    threadgroup float red[K_SG][TM * TN];
    q4k_hoist_coop_16_accum<K_SG>(
        static_cast<device const uchar*>(a.w[j]), a.row_bytes,
        static_cast<device const half*>(a.x_h) + ulong(r0) * ulong(a.ni),
        a.ni, no_j, n0, tile_rows, int(sg), red[sg]);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out_y = static_cast<device float*>(a.y[j]);
    const float sc = a.scale;
    const int tot_el = tile_rows * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;
    for (int it = tid; it < tot_el; it += NTH) {
        const int r = it / TN;
        const int f = it - r * TN;
        if (n0 + f < no_j) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            out_y[ulong(r0 + r) * ulong(no_j) + ulong(n0 + f)] = (sc == 1.0f) ? sum : (sum * sc);
        }
    }
}

// =================================================================================================
// Kernels 2 & 3: poly_a10_q4k_hoist_tgsm_{16,32}_k4 (K_SG=4, 128 threads, count = 1..8, scale)
//   - TN=16: winner for wide-K ffn_down (ni >= 12288, M=2..12)
//   - TN=32: winner for large-N lm_head (no >= 65536, M=9..16)
// =================================================================================================
template <int TN>
kernel void poly_a10_q4k_hoist_tgsm_k4_t(constant DenseA10Q4kHoistArgs& a [[buffer(0)]],
                                         uint3 tg [[threadgroup_position_in_grid]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int K_SG = 4;

    int j = -1;
    int n0 = 0;
    if (a.count == 1) {
        j = 0;
        n0 = int(tg.x) * TN;
    } else {
        const uint tx = tg.x;
        for (int k = 0; k < a.count; ++k) {
            if (tx >= a.tile_off[k] && tx < a.tile_off[k + 1]) {
                j = k;
                n0 = int(tx - a.tile_off[k]) * TN;
                break;
            }
        }
        if (j < 0) return;
    }
    const int no_j = int(a.no[j]);
    if (n0 >= no_j) return;
    const int r0 = int(tg.z) * TM;
    const int tile_rows = min(TM, a.rows - r0);
    if (tile_rows <= 0) return;

    threadgroup uint4 tg_raw[K_SG * TN * 8];
    q4k_hoist_tgsm_accum<TN, K_SG>(
        static_cast<device const uchar*>(a.w[j]), a.row_bytes,
        static_cast<device const half*>(a.x_h) + ulong(r0) * ulong(a.ni),
        a.ni, no_j, n0, tile_rows, int(sg), lane,
        tg_raw + uint(sg) * uint(TN * 8));

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out_y = static_cast<device float*>(a.y[j]);
    const float sc = a.scale;
    const int tot_el = tile_rows * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;
    for (int it = tid; it < tot_el; it += NTH) {
        const int r = it / TN;
        const int f = it - r * TN;
        if (n0 + f < no_j) {
            float sum = reinterpret_cast<threadgroup const float*>(tg_raw)[it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) {
                sum += reinterpret_cast<threadgroup const float*>(tg_raw + uint(s) * uint(TN * 8))[it];
            }
            out_y[ulong(r0 + r) * ulong(no_j) + ulong(n0 + f)] = (sc == 1.0f) ? sum : (sum * sc);
        }
    }
}

template [[host_name("poly_a10_q4k_hoist_tgsm_16_k4")]]
kernel decltype(poly_a10_q4k_hoist_tgsm_k4_t<16>) poly_a10_q4k_hoist_tgsm_k4_t<16>;

template [[host_name("poly_a10_q4k_hoist_tgsm_32_k4")]]
kernel decltype(poly_a10_q4k_hoist_tgsm_k4_t<32>) poly_a10_q4k_hoist_tgsm_k4_t<32>;

// =================================================================================================
// Kernel 4: poly_a10_q4k_hoist_gu_swiglu_coop_16_kh4 (TN=16, K_HALF=4, 8 SGs = 256 threads)
//   Dual-SG zero-TGSM COOP_K4 fused Gate + Up + SwiGLU -> FP16 (+ optional FP32).
//   SGs 0..3 compute gate, SGs 4..7 compute up, single epilogue barrier + silu(gate) * up.
// =================================================================================================
kernel void poly_a10_q4k_hoist_gu_swiglu_coop_16_kh4(constant DenseA10Q4kHoistGuArgs& a [[buffer(0)]],
                                                     uint3 tg [[threadgroup_position_in_grid]],
                                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                                     ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int K_HALF = 4;

    const int n0 = int(tg.x) * TN;
    if (n0 >= a.n_ff) return;
    const int r0 = int(tg.z) * TM;
    const int tile_rows = min(TM, a.rows - r0);
    if (tile_rows <= 0) return;

    const bool is_up = (int(sg) >= K_HALF);
    const int ksg = is_up ? (int(sg) - K_HALF) : int(sg);
    device const uchar* w_src = static_cast<device const uchar*>(is_up ? a.w_up : a.w_gate);

    threadgroup float red[2 * K_HALF][TM * TN];
    q4k_hoist_coop_16_accum<K_HALF>(
        w_src, a.row_bytes,
        static_cast<device const half*>(a.x_h) + ulong(r0) * ulong(a.ni),
        a.ni, a.n_ff, n0, tile_rows, ksg, red[sg]);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half*  out_f16 = static_cast<device half*>(a.out_f16);
    device float* out_f32 = static_cast<device float*>(a.out_f32);
    const int tot_el = tile_rows * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = 2 * K_HALF * 32;
    for (int it = tid; it < tot_el; it += NTH) {
        const int r = it / TN;
        const int f = it - r * TN;
        if (n0 + f < a.n_ff) {
            float gv = red[0][it];
            float uv = red[K_HALF][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_HALF; ++s) {
                gv += red[s][it];
                uv += red[K_HALF + s][it];
            }
            const float res = q4k_hoist_swiglu(gv, uv);
            const ulong idx = ulong(r0 + r) * ulong(a.n_ff) + ulong(n0 + f);
            if (out_f16 != nullptr) out_f16[idx] = half(clamp(res, -65504.0f, 65504.0f));
            if (out_f32 != nullptr) out_f32[idx] = res;
        }
    }
}
#endif

#ifdef POLY_Q4K_HOIST_M5U
// =================================================================================================
// Kernel 5 (opt-in STRATA_METAL_MUSE_Q4K_M5U=1): poly_a10_q4k_hoist_coop_16_k8
//   TN=16, K_SG=8, 256 threads, count = 1..8, scale.
//   Measured on Apple10 M5 Ultra (64C, 8 mGPUs), Muse Glimmer 1.5 Q4_K shapes:
//     - wk+wv    (ni=6656, total_no=512): 41.08 us -> 25.37 us (1.62x faster, max_abs=1.05e-05)
//     - ffn_down (ni=19968, no=6656):    141.79 us -> 131.44 us (+7.9% cold, 650.4 GB/s SLC, max_abs=4.39e-05)
//   Loop `sb = sg; sb < n_sb; sb += K_SG` handles non-multiple n_sb (e.g. 26, 78) and n_sb < 8
//   safely because acc is zero-initialized before the loop and stored to red[sg].
// =================================================================================================
kernel void poly_a10_q4k_hoist_coop_16_k8(constant DenseA10Q4kHoistArgs& a [[buffer(0)]],
                                          uint3 tg [[threadgroup_position_in_grid]],
                                          ushort sg [[simdgroup_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int K_SG = 8;

    int j = -1;
    int n0 = 0;
    if (a.count == 1) {
        j = 0;
        n0 = int(tg.x) * TN;
    } else {
        const uint tx = tg.x;
        for (int k = 0; k < a.count; ++k) {
            if (tx >= a.tile_off[k] && tx < a.tile_off[k + 1]) {
                j = k;
                n0 = int(tx - a.tile_off[k]) * TN;
                break;
            }
        }
        if (j < 0) return;
    }
    const int no_j = int(a.no[j]);
    if (n0 >= no_j) return;
    const int r0 = int(tg.z) * TM;
    const int tile_rows = min(TM, a.rows - r0);
    if (tile_rows <= 0) return;

    threadgroup float red[K_SG][TM * TN];
    q4k_hoist_coop_16_accum<K_SG>(
        static_cast<device const uchar*>(a.w[j]), a.row_bytes,
        static_cast<device const half*>(a.x_h) + ulong(r0) * ulong(a.ni),
        a.ni, no_j, n0, tile_rows, int(sg), red[sg]);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out_y = static_cast<device float*>(a.y[j]);
    const float sc = a.scale;
    const int tot_el = tile_rows * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;
    for (int it = tid; it < tot_el; it += NTH) {
        const int r = it / TN;
        const int f = it - r * TN;
        if (n0 + f < no_j) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            out_y[ulong(r0 + r) * ulong(no_j) + ulong(n0 + f)] = (sc == 1.0f) ? sum : (sum * sc);
        }
    }
}

// =================================================================================================
// Per-SG Super-Block Hoisted Q4_K Accumulator #3: Zero-TGSM Direct COOP_K64 rw (TM=16, TN=16, TK=64)
//   - Single op.run() per 64-element Q4_K group (lo nibbles -> rw[0..15], hi nibbles -> rw[16..31])
//   - Runtime simd_all layout guard with q4k_hoist_decode_scalar fallback
//   - TG-uniform barrier before acc.store(tRed) for multi-SG A10U-L55 safety
// =================================================================================================
template <int K_STRIDE>
static inline void q4k_hoist_coop_16_k64_accum(device const uchar* w_base, ulong row_bytes,
                                               device const half* x_tile, int ni, int no,
                                               int n0, int tile_rows, int sg_k,
                                               threadgroup float* red_sg) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 64;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        const_cast<device half*>(x_tile), dextents<int32_t, 2>(ni, tile_rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const int n_sb = ni >> 8;
    const uint16_t cap = rw.get_capacity();
    bool layout_ok = (cap == 32u);
    int l0 = 0, r0_n = 0, r1_n = 0;
    if (layout_ok) {
        if (!rw.is_valid_element(uint16_t(0)) || !rw.is_valid_element(uint16_t(4))) {
            layout_ok = false;
        } else {
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
            const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
            l0 = int(ix0[0]);
            r0_n = int(ix0[1]);
            r1_n = int(ix1[1]);
            if ((l0 & 3) != 0 || l0 < 0 || l0 >= 16 || int(ix1[0]) != l0 ||
                r0_n < 0 || r0_n >= 16 || r1_n < 0 || r1_n >= 16) {
                layout_ok = false;
            }
            constexpr int k_offs[8] = {0, 0, 16, 16, 32, 32, 48, 48};
            for (int blk = 0; blk < 8 && layout_ok; ++blk) {
                const int exp_r = (blk & 1) ? r1_n : r0_n;
                const int exp_k = l0 + k_offs[blk];
                for (int d = 0; d < 4; ++d) {
                    const uint16_t idx = uint16_t(blk * 4 + d);
                    if (!rw.is_valid_element(idx)) {
                        layout_ok = false;
                        break;
                    }
                    const auto ix = rw.get_multidimensional_index(idx);
                    if (int(ix[0]) != exp_k + d || int(ix[1]) != exp_r) {
                        layout_ok = false;
                        break;
                    }
                }
            }
        }
    }

    if (simd_all(layout_ok)) {
        const int ncol0 = n0 + r0_n;
        const int ncol1 = n0 + r1_n;
        const bool v0 = (ncol0 < no);
        const bool v1 = (ncol1 < no);
        device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * row_bytes) : w_base;
        device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * row_bytes) : w_base;
        const uint l0_u = uint(l0);

        for (int sb = sg_k; sb < n_sb; sb += K_STRIDE) {
            device const uchar* bl0 = wrow0 + ulong(sb) * 144ul;
            device const uchar* bl1 = wrow1 + ulong(sb) * 144ul;
            half4 d0_lo = half4(0.0h), d0_hi = half4(0.0h), nm0_lo = half4(0.0h), nm0_hi = half4(0.0h);
            half4 d1_lo = half4(0.0h), d1_hi = half4(0.0h), nm1_lo = half4(0.0h), nm1_hi = half4(0.0h);
            if (v0) q4k_hoist_unpack_scales_h4(*reinterpret_cast<device const uint4*>(bl0), d0_lo, d0_hi, nm0_lo, nm0_hi);
            if (v1) q4k_hoist_unpack_scales_h4(*reinterpret_cast<device const uint4*>(bl1), d1_lo, d1_hi, nm1_lo, nm1_hi);
            const int k_sb = sb << 8;
#pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                const half d0a = (g == 0) ? d0_lo.x  : (g == 1) ? d0_lo.z  : (g == 2) ? d0_hi.x  : d0_hi.z;
                const half m0a = (g == 0) ? nm0_lo.x : (g == 1) ? nm0_lo.z : (g == 2) ? nm0_hi.x : nm0_hi.z;
                const half d1a = (g == 0) ? d1_lo.x  : (g == 1) ? d1_lo.z  : (g == 2) ? d1_hi.x  : d1_hi.z;
                const half m1a = (g == 0) ? nm1_lo.x : (g == 1) ? nm1_lo.z : (g == 2) ? nm1_hi.x : nm1_hi.z;
                const half d0b = (g == 0) ? d0_lo.y  : (g == 1) ? d0_lo.w  : (g == 2) ? d0_hi.y  : d0_hi.w;
                const half m0b = (g == 0) ? nm0_lo.y : (g == 1) ? nm0_lo.w : (g == 2) ? nm0_hi.y : nm0_hi.w;
                const half d1b = (g == 0) ? d1_lo.y  : (g == 1) ? d1_lo.w  : (g == 2) ? d1_hi.y  : d1_hi.w;
                const half m1b = (g == 0) ? nm1_lo.y : (g == 1) ? nm1_lo.w : (g == 2) ? nm1_hi.y : nm1_hi.w;

                uint q0a = 0u, q0b = 0u, q1a = 0u, q1b = 0u;
                if (v0) {
                    device const uchar* p0 = bl0 + 16u + uint(g) * 32u + l0_u;
                    q0a = *reinterpret_cast<device const uint*>(p0);
                    q0b = *reinterpret_cast<device const uint*>(p0 + 16u);
                }
                if (v1) {
                    device const uchar* p1 = bl1 + 16u + uint(g) * 32u + l0_u;
                    q1a = *reinterpret_cast<device const uint*>(p1);
                    q1b = *reinterpret_cast<device const uint*>(p1 + 16u);
                }

                const half4 lo0a = fma(half4(as_type<uchar4>(q0a & 0x0F0F0F0Fu)), d0a, m0a);
                const half4 lo1a = fma(half4(as_type<uchar4>(q1a & 0x0F0F0F0Fu)), d1a, m1a);
                const half4 lo0b = fma(half4(as_type<uchar4>(q0b & 0x0F0F0F0Fu)), d0a, m0a);
                const half4 lo1b = fma(half4(as_type<uchar4>(q1b & 0x0F0F0F0Fu)), d1a, m1a);
                const half4 hi0a = fma(half4(as_type<uchar4>((q0a >> 4u) & 0x0F0F0F0Fu)), d0b, m0b);
                const half4 hi1a = fma(half4(as_type<uchar4>((q1a >> 4u) & 0x0F0F0F0Fu)), d1b, m1b);
                const half4 hi0b = fma(half4(as_type<uchar4>((q0b >> 4u) & 0x0F0F0F0Fu)), d0b, m0b);
                const half4 hi1b = fma(half4(as_type<uchar4>((q1b >> 4u) & 0x0F0F0F0Fu)), d1b, m1b);

                rw[0]  = lo0a.x; rw[1]  = lo0a.y; rw[2]  = lo0a.z; rw[3]  = lo0a.w;
                rw[4]  = lo1a.x; rw[5]  = lo1a.y; rw[6]  = lo1a.z; rw[7]  = lo1a.w;
                rw[8]  = lo0b.x; rw[9]  = lo0b.y; rw[10] = lo0b.z; rw[11] = lo0b.w;
                rw[12] = lo1b.x; rw[13] = lo1b.y; rw[14] = lo1b.z; rw[15] = lo1b.w;
                rw[16] = hi0a.x; rw[17] = hi0a.y; rw[18] = hi0a.z; rw[19] = hi0a.w;
                rw[20] = hi1a.x; rw[21] = hi1a.y; rw[22] = hi1a.z; rw[23] = hi1a.w;
                rw[24] = hi0b.x; rw[25] = hi0b.y; rw[26] = hi0b.z; rw[27] = hi0b.w;
                rw[28] = hi1b.x; rw[29] = hi1b.y; rw[30] = hi1b.z; rw[31] = hi1b.w;

                auto mA = tX.slice(k_sb + g * 64, 0);
                op.run(mA, rw, acc);
            }
        }
    } else {
        for (int sb = sg_k; sb < n_sb; sb += K_STRIDE) {
            for (int g = 0; g < 4; ++g) {
                const int k0 = (sb << 8) + g * 64;
                for (uint16_t i = 0; i < cap; ++i) {
                    if (rw.is_valid_element(i)) {
                        const auto ix = rw.get_multidimensional_index(i);
                        const int ncol = n0 + int(ix[1]);
                        rw[i] = (ncol < no) ? q4k_hoist_decode_scalar(w_base, row_bytes, ncol, k0 + int(ix[0])) : 0.0h;
                    }
                }
                auto mA = tX.slice(k0, 0);
                op.run(mA, rw, acc);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(red_sg, dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
}

template <int K_SG>
kernel void poly_a10_q4k_hoist_coop_16_k64_t(constant DenseA10Q4kHoistArgs& a [[buffer(0)]],
                                             uint3 tg [[threadgroup_position_in_grid]],
                                             ushort sg [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;

    int j = -1;
    int n0 = 0;
    if (a.count == 1) {
        j = 0;
        n0 = int(tg.x) * TN;
    } else {
        const uint tx = tg.x;
        for (int k = 0; k < a.count; ++k) {
            if (tx >= a.tile_off[k] && tx < a.tile_off[k + 1]) {
                j = k;
                n0 = int(tx - a.tile_off[k]) * TN;
                break;
            }
        }
        if (j < 0) return;
    }
    const int no_j = int(a.no[j]);
    if (n0 >= no_j) return;
    const int r0 = int(tg.z) * TM;
    const int tile_rows = min(TM, a.rows - r0);
    if (tile_rows <= 0) return;

    threadgroup float red[K_SG][TM * TN];
    q4k_hoist_coop_16_k64_accum<K_SG>(
        static_cast<device const uchar*>(a.w[j]), a.row_bytes,
        static_cast<device const half*>(a.x_h) + ulong(r0) * ulong(a.ni),
        a.ni, no_j, n0, tile_rows, int(sg), red[sg]);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out_y = static_cast<device float*>(a.y[j]);
    const float sc = a.scale;
    const int tot_el = tile_rows * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;
    for (int it = tid; it < tot_el; it += NTH) {
        const int r = it / TN;
        const int f = it - r * TN;
        if (n0 + f < no_j) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            out_y[ulong(r0 + r) * ulong(no_j) + ulong(n0 + f)] = (sc == 1.0f) ? sum : (sum * sc);
        }
    }
}

template [[host_name("poly_a10_q4k_hoist_coop_16_k64_k4")]]
kernel decltype(poly_a10_q4k_hoist_coop_16_k64_t<4>) poly_a10_q4k_hoist_coop_16_k64_t<4>;

template [[host_name("poly_a10_q4k_hoist_coop_16_k64_k8")]]
kernel decltype(poly_a10_q4k_hoist_coop_16_k64_t<8>) poly_a10_q4k_hoist_coop_16_k64_t<8>;
#endif
)MSL";

}  // namespace strata::poly::metal_detail
