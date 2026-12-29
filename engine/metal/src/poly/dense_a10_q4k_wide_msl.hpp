// metal/src/poly/dense_a10_q4k_wide_msl.hpp - Embedded Metal 4 MPP source for Wide-M (R = 17..64)
// Pure-FP16 Super-Block Hoisted Q4_K Apple10 dense GEMM and fused Gate+Up+SwiGLU -> FP16 kernels
// (opt-in via STRATA_METAL_MUSE_Q4K_WIDE=1, requires STRATA_METAL_MUSE_Q4K_MPP=1).
//
// Embedded as a raw string literal so zero runtime file I/O is needed; compiled lazily into
// library "poly_dense_a10_q4k_wide" (fast_math=true) ONLY when enabled on Apple10 Metal 4,
// leaving dense_a10_q4k_hoist_msl.hpp 100% untouched.
#pragma once

namespace strata::poly::metal_detail {

inline constexpr const char kDenseA10Q4kWideMsl[] = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct DenseA10Q4kWideArgs {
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
static_assert(sizeof(DenseA10Q4kWideArgs) == 232, "DenseA10Q4kWideArgs size mismatch");

struct DenseA10Q4kWideGuArgs {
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
static_assert(sizeof(DenseA10Q4kWideGuArgs) == 64, "DenseA10Q4kWideGuArgs size mismatch");

static inline float q4k_wide_swiglu(float g, float u) {
    const float gc = max(g, -80.0f);
    const float sig = (g > -80.0f) ? (g / (1.0f + exp(-gc))) : 0.0f;
    return sig * u;
}

static inline uint4 q4k_wide_pack_h8(half4 lo, half4 hi) {
    return uint4(as_type<uint>(lo.xy), as_type<uint>(lo.zw),
                 as_type<uint>(hi.xy), as_type<uint>(hi.zw));
}

static inline void q4k_wide_unpack_scales_h4(uint4 hdr,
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

static inline half q4k_wide_decode_scalar(device const uchar* w_base, ulong row_bytes, int n_col, int k) {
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
// Per-SG Super-Block Hoisted Q4_K Dequant + Dual-Tile (TM=32 = 2x16) MPP Accumulate
//   - Dequants each [TN, 32] weight tile ONCE into per-SG TGSM (sB_lo, sB_hi = TN * 128B)
//     and immediately consumes it for BOTH acc0 (rows r0..r0+15) and acc1 (rows r0+16..r0+31).
//   - Zero cross-SG barriers inside K-loop; loops `sb = sg_k; sb < n_sb; sb += K_STRIDE`
//     so arbitrary ni % 256 == 0 works without padding.
//   - Inserts TG-uniform threadgroup_barrier BEFORE acc.store(tRed) (A10U-L55 multi-SG hygiene).
//   - sg_buf holds TN * 8 uint4s (= 2 x [16, TN] float tiles = exact room for both acc0 & acc1).
// =================================================================================================
template <int TN, int K_STRIDE>
static inline void q4k_wide_tgsm_32_accum(device const uchar* w_base, ulong row_bytes,
                                          device const half* x_h, int ni, int no,
                                          int n0, int r0, int tile_rows0, int tile_rows1,
                                          int sg_k, ushort lane,
                                          threadgroup uint4* sg_buf) {
    constexpr int TM = 16;
    constexpr int TK = 32;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    const bool has1 = (tile_rows1 > 0);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX0(
        const_cast<device half*>(x_h + ulong(r0) * ulong(ni)),
        dextents<int32_t, 2>(ni, tile_rows0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX1(
        const_cast<device half*>(x_h + ulong(has1 ? (r0 + TM) : r0) * ulong(ni)),
        dextents<int32_t, 2>(ni, has1 ? tile_rows1 : tile_rows0));

    threadgroup half* sB_lo = reinterpret_cast<threadgroup half*>(sg_buf);
    threadgroup half* sB_hi = sB_lo + TN * TK;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB_lo(sB_lo, dextents<int32_t, 2>(TK, TN));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB_hi(sB_hi, dextents<int32_t, 2>(TK, TN));

    auto mA_init = tX0.slice(0, 0);
    auto acc0 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tB_lo)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tB_lo)>, float>();
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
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
                q4k_wide_unpack_scales_h4(hdr, d_lo, d_hi, nm_lo, nm_hi);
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
                dst_lo[0] = q4k_wide_pack_h8(a0, a1);
                dst_lo[1] = q4k_wide_pack_h8(a2, a3);
                const half4 b0 = fma(half4(as_type<uchar4>((q4.x >> 4u) & 0x0F0F0F0Fu)), dl1, nm1);
                const half4 b1 = fma(half4(as_type<uchar4>((q4.y >> 4u) & 0x0F0F0F0Fu)), dl1, nm1);
                const half4 b2 = fma(half4(as_type<uchar4>((q4.z >> 4u) & 0x0F0F0F0Fu)), dl1, nm1);
                const half4 b3 = fma(half4(as_type<uchar4>((q4.w >> 4u) & 0x0F0F0F0Fu)), dl1, nm1);
                dst_hi[0] = q4k_wide_pack_h8(b0, b1);
                dst_hi[1] = q4k_wide_pack_h8(b2, b3);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const int k_lo = k_sb + g * 64;
                const int k_hi = k_lo + 32;
                auto mA0_lo = tX0.slice(k_lo, 0);
                op.run(mA0_lo, tB_lo, acc0);
                if (has1) {
                    auto mA1_lo = tX1.slice(k_lo, 0);
                    op.run(mA1_lo, tB_lo, acc1);
                }
                auto mA0_hi = tX0.slice(k_hi, 0);
                op.run(mA0_hi, tB_hi, acc0);
                if (has1) {
                    auto mA1_hi = tX1.slice(k_hi, 0);
                    op.run(mA1_hi, tB_hi, acc1);
                }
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
                q4k_wide_unpack_scales_h4(hdr, d_lo, d_hi, nm_lo, nm_hi);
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
                dst_lo[0] = q4k_wide_pack_h8(fma(half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), dl0, nm0),
                                             fma(half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), dl0, nm0));
                dst_lo[1] = q4k_wide_pack_h8(fma(half4(as_type<uchar4>(q0.z & 0x0F0F0F0Fu)), dl0, nm0),
                                             fma(half4(as_type<uchar4>(q0.w & 0x0F0F0F0Fu)), dl0, nm0));
                dst_lo[2] = q4k_wide_pack_h8(fma(half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), dl0, nm0),
                                             fma(half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), dl0, nm0));
                dst_lo[3] = q4k_wide_pack_h8(fma(half4(as_type<uchar4>(q1.z & 0x0F0F0F0Fu)), dl0, nm0),
                                             fma(half4(as_type<uchar4>(q1.w & 0x0F0F0F0Fu)), dl0, nm0));
                dst_hi[0] = q4k_wide_pack_h8(fma(half4(as_type<uchar4>((q0.x >> 4u) & 0x0F0F0F0Fu)), dl1, nm1),
                                             fma(half4(as_type<uchar4>((q0.y >> 4u) & 0x0F0F0F0Fu)), dl1, nm1));
                dst_hi[1] = q4k_wide_pack_h8(fma(half4(as_type<uchar4>((q0.z >> 4u) & 0x0F0F0F0Fu)), dl1, nm1),
                                             fma(half4(as_type<uchar4>((q0.w >> 4u) & 0x0F0F0F0Fu)), dl1, nm1));
                dst_hi[2] = q4k_wide_pack_h8(fma(half4(as_type<uchar4>((q1.x >> 4u) & 0x0F0F0F0Fu)), dl1, nm1),
                                             fma(half4(as_type<uchar4>((q1.y >> 4u) & 0x0F0F0F0Fu)), dl1, nm1));
                dst_hi[3] = q4k_wide_pack_h8(fma(half4(as_type<uchar4>((q1.z >> 4u) & 0x0F0F0F0Fu)), dl1, nm1),
                                             fma(half4(as_type<uchar4>((q1.w >> 4u) & 0x0F0F0F0Fu)), dl1, nm1));
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const int k_lo = k_sb + g * 64;
                const int k_hi = k_lo + 32;
                auto mA0_lo = tX0.slice(k_lo, 0);
                op.run(mA0_lo, tB_lo, acc0);
                if (has1) {
                    auto mA1_lo = tX1.slice(k_lo, 0);
                    op.run(mA1_lo, tB_lo, acc1);
                }
                auto mA0_hi = tX0.slice(k_hi, 0);
                op.run(mA0_hi, tB_hi, acc0);
                if (has1) {
                    auto mA1_hi = tX1.slice(k_hi, 0);
                    op.run(mA1_hi, tB_hi, acc1);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // TG-uniform barrier outside tail guards before acc.store(tRed) (A10U-L55 multi-SG hazard hygiene).
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* red_sg0 = reinterpret_cast<threadgroup float*>(sg_buf);
    threadgroup float* red_sg1 = red_sg0 + TM * TN;
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed0(red_sg0, dextents<int32_t, 2>(TN, TM));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed1(red_sg1, dextents<int32_t, 2>(TN, TM));
    acc0.store(tRed0);
    if (has1) acc1.store(tRed1);
}

// =================================================================================================
// Kernels 1, 2, 4: poly_a10_q4k_wide_tgsm_{32x16_k4, 32x16_k8, 32x32_k4}
//   TM=32 (2 x 16), grid.z = ceil(rows / 32), count = 1..8, epilogue scale.
//   - 32x16_k4: 128 threads,  8 KiB TGSM
//   - 32x16_k8: 256 threads, 16 KiB TGSM (with A10U-L55 TG-uniform barrier before acc.store)
//   - 32x32_k4: 128 threads, 16 KiB TGSM (1 lane/row, zero redundant header loads)
// =================================================================================================
template <int TN, int K_SG>
kernel void poly_a10_q4k_wide_tgsm_32_t(constant DenseA10Q4kWideArgs& a [[buffer(0)]],
                                        uint3 tg [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int SG_U4 = TN * 8;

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

    const int r0 = int(tg.z) * (2 * TM);
    const int tile_rows0 = min(TM, a.rows - r0);
    if (tile_rows0 <= 0) return;
    const int tile_rows1 = max(0, min(TM, a.rows - r0 - TM));

    threadgroup uint4 tg_raw[K_SG * SG_U4];
    q4k_wide_tgsm_32_accum<TN, K_SG>(
        static_cast<device const uchar*>(a.w[j]), a.row_bytes,
        static_cast<device const half*>(a.x_h), a.ni, no_j, n0,
        r0, tile_rows0, tile_rows1, int(sg), lane,
        tg_raw + uint(sg) * uint(SG_U4));

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out_y = static_cast<device float*>(a.y[j]);
    const float sc = a.scale;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;

    const int tot0 = tile_rows0 * TN;
    for (int it = tid; it < tot0; it += NTH) {
        const int r = it / TN;
        const int f = it - r * TN;
        if (n0 + f < no_j) {
            float sum = reinterpret_cast<threadgroup const float*>(tg_raw)[it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) {
                sum += reinterpret_cast<threadgroup const float*>(tg_raw + uint(s) * uint(SG_U4))[it];
            }
            out_y[ulong(r0 + r) * ulong(no_j) + ulong(n0 + f)] = (sc == 1.0f) ? sum : (sum * sc);
        }
    }

    if (tile_rows1 > 0) {
        const int tot1 = tile_rows1 * TN;
        for (int it = tid; it < tot1; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (n0 + f < no_j) {
                const int off = TM * TN + it;
                float sum = reinterpret_cast<threadgroup const float*>(tg_raw)[off];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) {
                    sum += reinterpret_cast<threadgroup const float*>(tg_raw + uint(s) * uint(SG_U4))[off];
                }
                out_y[ulong(r0 + TM + r) * ulong(no_j) + ulong(n0 + f)] = (sc == 1.0f) ? sum : (sum * sc);
            }
        }
    }
}

template [[host_name("poly_a10_q4k_wide_tgsm_32x16_k4")]]
kernel decltype(poly_a10_q4k_wide_tgsm_32_t<16, 4>) poly_a10_q4k_wide_tgsm_32_t<16, 4>;

template [[host_name("poly_a10_q4k_wide_tgsm_32x16_k8")]]
kernel decltype(poly_a10_q4k_wide_tgsm_32_t<16, 8>) poly_a10_q4k_wide_tgsm_32_t<16, 8>;

template [[host_name("poly_a10_q4k_wide_tgsm_32x32_k4")]]
kernel decltype(poly_a10_q4k_wide_tgsm_32_t<32, 4>) poly_a10_q4k_wide_tgsm_32_t<32, 4>;

// =================================================================================================
// Kernel 3: poly_a10_q4k_wide_tgsm_64x16_k4 (TM=64 = 4x16, TN=16, K_SG=4, 128 threads, 8 KiB TGSM)
//   Holds 4 matmul2d<16,16,32> accumulators (32 float regs/lane, zero spill) and dequants each
//   [16, 32] weight tile STRICTLY ONCE across ALL R = 33..64 rows (grid.z = 1 for R <= 64).
// =================================================================================================
kernel void poly_a10_q4k_wide_tgsm_64x16_k4(constant DenseA10Q4kWideArgs& a [[buffer(0)]],
                                            uint3 tg [[threadgroup_position_in_grid]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 32;
    constexpr int K_SG = 4;
    constexpr int SG_U4 = TN * 8;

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

    const int r0 = int(tg.z) * (4 * TM);
    const int tile_rows0 = min(TM, a.rows - r0);
    if (tile_rows0 <= 0) return;
    const int tile_rows1 = max(0, min(TM, a.rows - r0 - TM));
    const int tile_rows2 = max(0, min(TM, a.rows - r0 - 2 * TM));
    const int tile_rows3 = max(0, min(TM, a.rows - r0 - 3 * TM));
    const bool has1 = (tile_rows1 > 0);
    const bool has2 = (tile_rows2 > 0);
    const bool has3 = (tile_rows3 > 0);

    threadgroup uint4 tg_raw[K_SG * SG_U4];
    threadgroup uint4* sg_buf = tg_raw + uint(sg) * uint(SG_U4);
    threadgroup half* sB_lo = reinterpret_cast<threadgroup half*>(sg_buf);
    threadgroup half* sB_hi = sB_lo + TN * TK;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    device const half* x_h = static_cast<device const half*>(a.x_h);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX0(
        const_cast<device half*>(x_h + ulong(r0) * ulong(a.ni)),
        dextents<int32_t, 2>(a.ni, tile_rows0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX1(
        const_cast<device half*>(x_h + ulong(has1 ? (r0 + TM) : r0) * ulong(a.ni)),
        dextents<int32_t, 2>(a.ni, has1 ? tile_rows1 : tile_rows0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX2(
        const_cast<device half*>(x_h + ulong(has2 ? (r0 + 2 * TM) : r0) * ulong(a.ni)),
        dextents<int32_t, 2>(a.ni, has2 ? tile_rows2 : tile_rows0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX3(
        const_cast<device half*>(x_h + ulong(has3 ? (r0 + 3 * TM) : r0) * ulong(a.ni)),
        dextents<int32_t, 2>(a.ni, has3 ? tile_rows3 : tile_rows0));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB_lo(sB_lo, dextents<int32_t, 2>(TK, TN));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB_hi(sB_hi, dextents<int32_t, 2>(TK, TN));

    auto mA_init = tX0.slice(0, 0);
    auto acc0 = op.get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tB_lo)>, float>();
    auto acc1 = op.get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tB_lo)>, float>();
    auto acc2 = op.get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tB_lo)>, float>();
    auto acc3 = op.get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tB_lo)>, float>();
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
            acc2[i] = 0.0f;
            acc3[i] = 0.0f;
        }
    }

    const int n_sb = a.ni >> 8;
    const uint row = uint(lane) >> 1u;     // 0..15
    const uint half16 = uint(lane) & 1u;   // 0..1
    const int ncol = n0 + int(row);
    const bool valid = (ncol < no_j);
    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    device const uchar* wrow = valid ? (w_base + ulong(ncol) * a.row_bytes) : w_base;
    threadgroup uint4* dst_lo = reinterpret_cast<threadgroup uint4*>(sB_lo + row * 32u + half16 * 16u);
    threadgroup uint4* dst_hi = reinterpret_cast<threadgroup uint4*>(sB_hi + row * 32u + half16 * 16u);

    for (int sb = int(sg); sb < n_sb; sb += K_SG) {
        device const uchar* bl = wrow + ulong(sb) * 144ul;
        half4 d_lo = half4(0.0h), d_hi = half4(0.0h), nm_lo = half4(0.0h), nm_hi = half4(0.0h);
        if (valid) {
            const uint4 hdr = *reinterpret_cast<device const uint4*>(bl);
            q4k_wide_unpack_scales_h4(hdr, d_lo, d_hi, nm_lo, nm_hi);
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
            dst_lo[0] = q4k_wide_pack_h8(a0, a1);
            dst_lo[1] = q4k_wide_pack_h8(a2, a3);
            const half4 b0 = fma(half4(as_type<uchar4>((q4.x >> 4u) & 0x0F0F0F0Fu)), dl1, nm1);
            const half4 b1 = fma(half4(as_type<uchar4>((q4.y >> 4u) & 0x0F0F0F0Fu)), dl1, nm1);
            const half4 b2 = fma(half4(as_type<uchar4>((q4.z >> 4u) & 0x0F0F0F0Fu)), dl1, nm1);
            const half4 b3 = fma(half4(as_type<uchar4>((q4.w >> 4u) & 0x0F0F0F0Fu)), dl1, nm1);
            dst_hi[0] = q4k_wide_pack_h8(b0, b1);
            dst_hi[1] = q4k_wide_pack_h8(b2, b3);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const int k_lo = k_sb + g * 64;
            const int k_hi = k_lo + 32;
            auto mA0_lo = tX0.slice(k_lo, 0);
            op.run(mA0_lo, tB_lo, acc0);
            if (has1) {
                auto mA1_lo = tX1.slice(k_lo, 0);
                op.run(mA1_lo, tB_lo, acc1);
            }
            if (has2) {
                auto mA2_lo = tX2.slice(k_lo, 0);
                op.run(mA2_lo, tB_lo, acc2);
            }
            if (has3) {
                auto mA3_lo = tX3.slice(k_lo, 0);
                op.run(mA3_lo, tB_lo, acc3);
            }
            auto mA0_hi = tX0.slice(k_hi, 0);
            op.run(mA0_hi, tB_hi, acc0);
            if (has1) {
                auto mA1_hi = tX1.slice(k_hi, 0);
                op.run(mA1_hi, tB_hi, acc1);
            }
            if (has2) {
                auto mA2_hi = tX2.slice(k_hi, 0);
                op.run(mA2_hi, tB_hi, acc2);
            }
            if (has3) {
                auto mA3_hi = tX3.slice(k_hi, 0);
                op.run(mA3_hi, tB_hi, acc3);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device float* out_y = static_cast<device float*>(a.y[j]);
    const float sc = a.scale;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;

    threadgroup float* red_sg0 = reinterpret_cast<threadgroup float*>(sg_buf);
    threadgroup float* red_sg1 = red_sg0 + TM * TN;
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed0(red_sg0, dextents<int32_t, 2>(TN, TM));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed1(red_sg1, dextents<int32_t, 2>(TN, TM));

    // Phase 1: reduce & store rows [r0, r0 + 32)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc0.store(tRed0);
    if (has1) acc1.store(tRed1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int it = tid; it < tile_rows0 * TN; it += NTH) {
        const int r = it >> 4;
        const int f = it & 15;
        if (n0 + f < no_j) {
            float sum = reinterpret_cast<threadgroup const float*>(tg_raw)[it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) {
                sum += reinterpret_cast<threadgroup const float*>(tg_raw + uint(s) * uint(SG_U4))[it];
            }
            out_y[ulong(r0 + r) * ulong(no_j) + ulong(n0 + f)] = (sc == 1.0f) ? sum : (sum * sc);
        }
    }
    if (has1) {
        for (int it = tid; it < tile_rows1 * TN; it += NTH) {
            const int r = it >> 4;
            const int f = it & 15;
            if (n0 + f < no_j) {
                const int off = TM * TN + it;
                float sum = reinterpret_cast<threadgroup const float*>(tg_raw)[off];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) {
                    sum += reinterpret_cast<threadgroup const float*>(tg_raw + uint(s) * uint(SG_U4))[off];
                }
                out_y[ulong(r0 + TM + r) * ulong(no_j) + ulong(n0 + f)] = (sc == 1.0f) ? sum : (sum * sc);
            }
        }
    }

    // Phase 2: reuse the exact same 8 KiB TGSM for rows [r0 + 32, r0 + 64) (has2 is TG-uniform)
    if (has2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc2.store(tRed0);
        if (has3) acc3.store(tRed1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int it = tid; it < tile_rows2 * TN; it += NTH) {
            const int r = it >> 4;
            const int f = it & 15;
            if (n0 + f < no_j) {
                float sum = reinterpret_cast<threadgroup const float*>(tg_raw)[it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) {
                    sum += reinterpret_cast<threadgroup const float*>(tg_raw + uint(s) * uint(SG_U4))[it];
                }
                out_y[ulong(r0 + 2 * TM + r) * ulong(no_j) + ulong(n0 + f)] = (sc == 1.0f) ? sum : (sum * sc);
            }
        }
        if (has3) {
            for (int it = tid; it < tile_rows3 * TN; it += NTH) {
                const int r = it >> 4;
                const int f = it & 15;
                if (n0 + f < no_j) {
                    const int off = TM * TN + it;
                    float sum = reinterpret_cast<threadgroup const float*>(tg_raw)[off];
#pragma clang loop unroll(full)
                    for (int s = 1; s < K_SG; ++s) {
                        sum += reinterpret_cast<threadgroup const float*>(tg_raw + uint(s) * uint(SG_U4))[off];
                    }
                    out_y[ulong(r0 + 3 * TM + r) * ulong(no_j) + ulong(n0 + f)] = (sc == 1.0f) ? sum : (sum * sc);
                }
            }
        }
    }
}

// =================================================================================================
// Kernel 5: poly_a10_q4k_wide_gu_swiglu_32x16_kh4
//   TM=32 (2x16), TN=16, K_HALF=4 per Gate/Up half (8 SGs = 256 threads, 16 KiB TGSM),
//   grid.z = ceil(rows / 32). Reads x_h ONCE across Gate & Up and writes FP16 [rows, n_ff]
//   (+ optional FP32) directly for ffn_down. Includes TG-uniform barrier before acc.store (A10U-L55).
// =================================================================================================
kernel void poly_a10_q4k_wide_gu_swiglu_32x16_kh4(constant DenseA10Q4kWideGuArgs& a [[buffer(0)]],
                                                  uint3 tg [[threadgroup_position_in_grid]],
                                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                                  ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int K_HALF = 4;
    constexpr int SG_U4 = TN * 8;

    const int n0 = int(tg.x) * TN;
    if (n0 >= a.n_ff) return;
    const int r0 = int(tg.z) * (2 * TM);
    const int tile_rows0 = min(TM, a.rows - r0);
    if (tile_rows0 <= 0) return;
    const int tile_rows1 = max(0, min(TM, a.rows - r0 - TM));

    const bool is_up = (int(sg) >= K_HALF);
    const int ksg = is_up ? (int(sg) - K_HALF) : int(sg);
    device const uchar* w_src = static_cast<device const uchar*>(is_up ? a.w_up : a.w_gate);

    threadgroup uint4 tg_raw[2 * K_HALF * SG_U4];
    q4k_wide_tgsm_32_accum<TN, K_HALF>(
        w_src, a.row_bytes,
        static_cast<device const half*>(a.x_h), a.ni, a.n_ff, n0,
        r0, tile_rows0, tile_rows1, ksg, lane,
        tg_raw + uint(sg) * uint(SG_U4));

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half*  out_f16 = static_cast<device half*>(a.out_f16);
    device float* out_f32 = static_cast<device float*>(a.out_f32);
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = 2 * K_HALF * 32;

    const int tot0 = tile_rows0 * TN;
    for (int it = tid; it < tot0; it += NTH) {
        const int r = it >> 4;
        const int f = it & 15;
        if (n0 + f < a.n_ff) {
            float gv = reinterpret_cast<threadgroup const float*>(tg_raw)[it];
            float uv = reinterpret_cast<threadgroup const float*>(tg_raw + uint(K_HALF) * uint(SG_U4))[it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_HALF; ++s) {
                gv += reinterpret_cast<threadgroup const float*>(tg_raw + uint(s) * uint(SG_U4))[it];
                uv += reinterpret_cast<threadgroup const float*>(tg_raw + uint(K_HALF + s) * uint(SG_U4))[it];
            }
            const float res = q4k_wide_swiglu(gv, uv);
            const ulong idx = ulong(r0 + r) * ulong(a.n_ff) + ulong(n0 + f);
            if (out_f16 != nullptr) out_f16[idx] = half(clamp(res, -65504.0f, 65504.0f));
            if (out_f32 != nullptr) out_f32[idx] = res;
        }
    }

    if (tile_rows1 > 0) {
        const int tot1 = tile_rows1 * TN;
        for (int it = tid; it < tot1; it += NTH) {
            const int r = it >> 4;
            const int f = it & 15;
            if (n0 + f < a.n_ff) {
                const int off = TM * TN + it;
                float gv = reinterpret_cast<threadgroup const float*>(tg_raw)[off];
                float uv = reinterpret_cast<threadgroup const float*>(tg_raw + uint(K_HALF) * uint(SG_U4))[off];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_HALF; ++s) {
                    gv += reinterpret_cast<threadgroup const float*>(tg_raw + uint(s) * uint(SG_U4))[off];
                    uv += reinterpret_cast<threadgroup const float*>(tg_raw + uint(K_HALF + s) * uint(SG_U4))[off];
                }
                const float res = q4k_wide_swiglu(gv, uv);
                const ulong idx = ulong(r0 + TM + r) * ulong(a.n_ff) + ulong(n0 + f);
                if (out_f16 != nullptr) out_f16[idx] = half(clamp(res, -65504.0f, 65504.0f));
                if (out_f32 != nullptr) out_f32[idx] = res;
            }
        }
    }
}

// =================================================================================================
// Kernels 6-8: Native Direct-Register rw Wide-M Q4_K (Zero-TGSM, Zero-Barrier K-loop)
//   - poly_a10_q4k_wide_rw_32x16_k64_k4: TM=32, TN=16, TK=64, K_SG=4 (128 thr, 8 KiB epilogue TGSM)
//   - poly_a10_q4k_wide_rw_64x16_k64_k4: TM=64, TN=16, TK=64, K_SG=4 (128 thr, 16 KiB epilogue TGSM)
//   - poly_a10_q4k_wide_rw_32x32_k32_k4: TM=32 (2x16), TN=32, TK=32, K_SG=4 (128 thr, 8 KiB 2-phase
//     epilogue TGSM; dedicated dual-16x32x32 kernel below to avoid macOS 27.2.1 matmul2d<32,32,32>
//     column-store NaN bug)
//   Uses native matmul2d_descriptor(TM, TN, TK) with execution_simdgroup + direct right-input
//   cooperative_tensor `rw` (0 TGSM & 0 simdgroup_barrier inside K-loop), runtime simd_all layout
//   check with q4k_wide_decode_scalar fallback, and TG-uniform barrier before acc.store (A10U-L55).
// =================================================================================================
template <int TM, int TN, int TK, int K_SG>
kernel void poly_a10_q4k_wide_rw_t(constant DenseA10Q4kWideArgs& a [[buffer(0)]],
                                   uint3 tg [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    static_assert(TN == 16 && TK == 64,
                  "poly_a10_q4k_wide_rw_t requires (TN=16,TK=64)");
    static_assert(K_SG * TM * TN * 4 <= 16384, "epilogue reduction TGSM must fit in <= 16 KiB");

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
    const int tr = min(TM, a.rows - r0);
    if (tr <= 0) return;

    // Preserve epilogue tile metadata in TGSM across matmul2d (macOS 26 Metal 4 AGX drops live r0
    // across matmul2d<32,32,32> when m_tiles > 1). Visible after the existing epilogue barriers.
    threadgroup int tg_meta[5];
    if (sg == 0 && lane == 0) {
        tg_meta[0] = r0; tg_meta[1] = tr; tg_meta[2] = j; tg_meta[3] = n0; tg_meta[4] = no_j;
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

    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    const int n_sb = a.ni >> 8;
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
        const bool v0 = (ncol0 < no_j);
        const bool v1 = (ncol1 < no_j);
        device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * a.row_bytes) : w_base;
        device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * a.row_bytes) : w_base;
        const uint l0_u = uint(l0);

        for (int sb = int(sg); sb < n_sb; sb += K_SG) {
            device const uchar* bl0 = wrow0 + ulong(sb) * 144ul;
            device const uchar* bl1 = wrow1 + ulong(sb) * 144ul;
            half4 d0_lo = half4(0.0h), d0_hi = half4(0.0h), nm0_lo = half4(0.0h), nm0_hi = half4(0.0h);
            half4 d1_lo = half4(0.0h), d1_hi = half4(0.0h), nm1_lo = half4(0.0h), nm1_hi = half4(0.0h);
            if (v0) q4k_wide_unpack_scales_h4(*reinterpret_cast<device const uint4*>(bl0), d0_lo, d0_hi, nm0_lo, nm0_hi);
            if (v1) q4k_wide_unpack_scales_h4(*reinterpret_cast<device const uint4*>(bl1), d1_lo, d1_hi, nm1_lo, nm1_hi);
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
        for (int sb = int(sg); sb < n_sb; sb += K_SG) {
            for (int g = 0; g < 4; ++g) {
                const int k0 = (sb << 8) + g * 64;
                for (uint16_t i = 0; i < cap; ++i) {
                    if (rw.is_valid_element(i)) {
                        const auto ix = rw.get_multidimensional_index(i);
                        const int ncol = n0 + int(ix[1]);
                        rw[i] = (ncol < no_j) ? q4k_wide_decode_scalar(w_base, a.row_bytes, ncol, k0 + int(ix[0])) : 0.0h;
                    }
                }
                auto mA = tX.slice(k0, 0);
                op.run(mA, rw, acc);
            }
        }
    }

    // TG-uniform barrier BEFORE acc.store(tRed) (A10U-L55 multi-SG TGSM store hygiene).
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
        const int r = it / TN;
        const int f = it - r * TN;
        if (ep_n0 + f < ep_no) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            out_y[ulong(ep_r0 + r) * ulong(ep_no) + ulong(ep_n0 + f)] = (sc == 1.0f) ? sum : (sum * sc);
        }
    }
}

template [[host_name("poly_a10_q4k_wide_rw_32x16_k64_k4")]]
kernel decltype(poly_a10_q4k_wide_rw_t<32, 16, 64, 4>) poly_a10_q4k_wide_rw_t<32, 16, 64, 4>;

template [[host_name("poly_a10_q4k_wide_rw_64x16_k64_k4")]]
kernel decltype(poly_a10_q4k_wide_rw_t<64, 16, 64, 4>) poly_a10_q4k_wide_rw_t<64, 16, 64, 4>;

// Dedicated direct-rw 32x32x32 kernel using 2 x matmul2d<16, 32, 32> + 8 KiB 2-phase reduction
// TGSM (replaces single matmul2d<32, 32, 32> which leaves cols f=1..31 NaN on macOS 27.2.1 Metal 4).
kernel void poly_a10_q4k_wide_rw_32x32_k32_k4(constant DenseA10Q4kWideArgs& a [[buffer(0)]],
                                              uint3 tg [[threadgroup_position_in_grid]],
                                              ushort sg [[simdgroup_index_in_threadgroup]],
                                              ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM_SUB = 16;
    constexpr int TN = 32;
    constexpr int TK = 32;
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

    const int r0 = int(tg.z) * (2 * TM_SUB);
    const int tile_rows0 = min(TM_SUB, a.rows - r0);
    if (tile_rows0 <= 0) return;
    const int tile_rows1 = max(0, min(TM_SUB, a.rows - r0 - TM_SUB));
    const bool has1 = (tile_rows1 > 0);

    // Preserve epilogue tile metadata in TGSM across matmul2d. Visible after epilogue barrier.
    threadgroup int tg_meta[6];
    if (sg == 0 && lane == 0) {
        tg_meta[0] = r0;
        tg_meta[1] = tile_rows0;
        tg_meta[2] = tile_rows1;
        tg_meta[3] = j;
        tg_meta[4] = n0;
        tg_meta[5] = no_j;
    }

    constexpr auto desc = matmul2d_descriptor(TM_SUB, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    device const half* x_h = static_cast<device const half*>(a.x_h);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX0(
        const_cast<device half*>(x_h + ulong(r0) * ulong(a.ni)),
        dextents<int32_t, 2>(a.ni, tile_rows0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX1(
        const_cast<device half*>(x_h + ulong(has1 ? (r0 + TM_SUB) : r0) * ulong(a.ni)),
        dextents<int32_t, 2>(a.ni, has1 ? tile_rows1 : tile_rows0));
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

    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    const int n_sb = a.ni >> 8;
    const uint16_t cap = rw.get_capacity();

    // TN == 32, TK == 32: 4 rows per lane, lo (k_sb + g*64) and hi (k_sb + g*64 + 32)
    bool layout_ok = (cap == 32u);
    int l0 = 0, r0_n = 0, r1_n = 0, r2_n = 0, r3_n = 0;
    if (layout_ok) {
        if (!rw.is_valid_element(uint16_t(0)) || !rw.is_valid_element(uint16_t(4)) ||
            !rw.is_valid_element(uint16_t(8)) || !rw.is_valid_element(uint16_t(12))) {
            layout_ok = false;
        } else {
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
            const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
            const auto ix2 = rw.get_multidimensional_index(uint16_t(8));
            const auto ix3 = rw.get_multidimensional_index(uint16_t(12));
            l0 = int(ix0[0]);
            r0_n = int(ix0[1]);
            r1_n = int(ix1[1]);
            r2_n = int(ix2[1]);
            r3_n = int(ix3[1]);
            if ((l0 & 3) != 0 || l0 < 0 || l0 >= 16 ||
                int(ix1[0]) != l0 || int(ix2[0]) != l0 || int(ix3[0]) != l0 ||
                r0_n < 0 || r0_n >= 32 || r1_n < 0 || r1_n >= 32 ||
                r2_n < 0 || r2_n >= 32 || r3_n < 0 || r3_n >= 32) {
                layout_ok = false;
            }
            for (int blk = 0; blk < 8 && layout_ok; ++blk) {
                const int bq = blk & 3;
                const int exp_r = (bq == 0) ? r0_n : (bq == 1) ? r1_n : (bq == 2) ? r2_n : r3_n;
                const int exp_k = l0 + ((blk >= 4) ? 16 : 0);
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
        const int ncol2 = n0 + r2_n;
        const int ncol3 = n0 + r3_n;
        const bool v0 = (ncol0 < no_j);
        const bool v1 = (ncol1 < no_j);
        const bool v2 = (ncol2 < no_j);
        const bool v3 = (ncol3 < no_j);
        device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * a.row_bytes) : w_base;
        device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * a.row_bytes) : w_base;
        device const uchar* wrow2 = v2 ? (w_base + ulong(ncol2) * a.row_bytes) : w_base;
        device const uchar* wrow3 = v3 ? (w_base + ulong(ncol3) * a.row_bytes) : w_base;
        const uint l0_u = uint(l0);

        for (int sb = int(sg); sb < n_sb; sb += K_SG) {
            device const uchar* bl0 = wrow0 + ulong(sb) * 144ul;
            device const uchar* bl1 = wrow1 + ulong(sb) * 144ul;
            device const uchar* bl2 = wrow2 + ulong(sb) * 144ul;
            device const uchar* bl3 = wrow3 + ulong(sb) * 144ul;
            half4 d0_lo = half4(0.0h), d0_hi = half4(0.0h), nm0_lo = half4(0.0h), nm0_hi = half4(0.0h);
            half4 d1_lo = half4(0.0h), d1_hi = half4(0.0h), nm1_lo = half4(0.0h), nm1_hi = half4(0.0h);
            half4 d2_lo = half4(0.0h), d2_hi = half4(0.0h), nm2_lo = half4(0.0h), nm2_hi = half4(0.0h);
            half4 d3_lo = half4(0.0h), d3_hi = half4(0.0h), nm3_lo = half4(0.0h), nm3_hi = half4(0.0h);
            if (v0) q4k_wide_unpack_scales_h4(*reinterpret_cast<device const uint4*>(bl0), d0_lo, d0_hi, nm0_lo, nm0_hi);
            if (v1) q4k_wide_unpack_scales_h4(*reinterpret_cast<device const uint4*>(bl1), d1_lo, d1_hi, nm1_lo, nm1_hi);
            if (v2) q4k_wide_unpack_scales_h4(*reinterpret_cast<device const uint4*>(bl2), d2_lo, d2_hi, nm2_lo, nm2_hi);
            if (v3) q4k_wide_unpack_scales_h4(*reinterpret_cast<device const uint4*>(bl3), d3_lo, d3_hi, nm3_lo, nm3_hi);
            const int k_sb = sb << 8;
#pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                const half d0a = (g == 0) ? d0_lo.x  : (g == 1) ? d0_lo.z  : (g == 2) ? d0_hi.x  : d0_hi.z;
                const half m0a = (g == 0) ? nm0_lo.x : (g == 1) ? nm0_lo.z : (g == 2) ? nm0_hi.x : nm0_hi.z;
                const half d1a = (g == 0) ? d1_lo.x  : (g == 1) ? d1_lo.z  : (g == 2) ? d1_hi.x  : d1_hi.z;
                const half m1a = (g == 0) ? nm1_lo.x : (g == 1) ? nm1_lo.z : (g == 2) ? nm1_hi.x : nm1_hi.z;
                const half d2a = (g == 0) ? d2_lo.x  : (g == 1) ? d2_lo.z  : (g == 2) ? d2_hi.x  : d2_hi.z;
                const half m2a = (g == 0) ? nm2_lo.x : (g == 1) ? nm2_lo.z : (g == 2) ? nm2_hi.x : nm2_hi.z;
                const half d3a = (g == 0) ? d3_lo.x  : (g == 1) ? d3_lo.z  : (g == 2) ? d3_hi.x  : d3_hi.z;
                const half m3a = (g == 0) ? nm3_lo.x : (g == 1) ? nm3_lo.z : (g == 2) ? nm3_hi.x : nm3_hi.z;

                const half d0b = (g == 0) ? d0_lo.y  : (g == 1) ? d0_lo.w  : (g == 2) ? d0_hi.y  : d0_hi.w;
                const half m0b = (g == 0) ? nm0_lo.y : (g == 1) ? nm0_lo.w : (g == 2) ? nm0_hi.y : nm0_hi.w;
                const half d1b = (g == 0) ? d1_lo.y  : (g == 1) ? d1_lo.w  : (g == 2) ? d1_hi.y  : d1_hi.w;
                const half m1b = (g == 0) ? nm1_lo.y : (g == 1) ? nm1_lo.w : (g == 2) ? nm1_hi.y : nm1_hi.w;
                const half d2b = (g == 0) ? d2_lo.y  : (g == 1) ? d2_lo.w  : (g == 2) ? d2_hi.y  : d2_hi.w;
                const half m2b = (g == 0) ? nm2_lo.y : (g == 1) ? nm2_lo.w : (g == 2) ? nm2_hi.y : nm2_hi.w;
                const half d3b = (g == 0) ? d3_lo.y  : (g == 1) ? d3_lo.w  : (g == 2) ? d3_hi.y  : d3_hi.w;
                const half m3b = (g == 0) ? nm3_lo.y : (g == 1) ? nm3_lo.w : (g == 2) ? nm3_hi.y : nm3_hi.w;

                uint q0a = 0u, q0b = 0u, q1a = 0u, q1b = 0u;
                uint q2a = 0u, q2b = 0u, q3a = 0u, q3b = 0u;
                const uint q_off = 16u + uint(g) * 32u + l0_u;
                if (v0) {
                    device const uchar* p0 = bl0 + q_off;
                    q0a = *reinterpret_cast<device const uint*>(p0);
                    q0b = *reinterpret_cast<device const uint*>(p0 + 16u);
                }
                if (v1) {
                    device const uchar* p1 = bl1 + q_off;
                    q1a = *reinterpret_cast<device const uint*>(p1);
                    q1b = *reinterpret_cast<device const uint*>(p1 + 16u);
                }
                if (v2) {
                    device const uchar* p2 = bl2 + q_off;
                    q2a = *reinterpret_cast<device const uint*>(p2);
                    q2b = *reinterpret_cast<device const uint*>(p2 + 16u);
                }
                if (v3) {
                    device const uchar* p3 = bl3 + q_off;
                    q3a = *reinterpret_cast<device const uint*>(p3);
                    q3b = *reinterpret_cast<device const uint*>(p3 + 16u);
                }

                {
                    const half4 w0a = fma(half4(as_type<uchar4>(q0a & 0x0F0F0F0Fu)), d0a, m0a);
                    const half4 w1a = fma(half4(as_type<uchar4>(q1a & 0x0F0F0F0Fu)), d1a, m1a);
                    const half4 w2a = fma(half4(as_type<uchar4>(q2a & 0x0F0F0F0Fu)), d2a, m2a);
                    const half4 w3a = fma(half4(as_type<uchar4>(q3a & 0x0F0F0F0Fu)), d3a, m3a);
                    const half4 w0b = fma(half4(as_type<uchar4>(q0b & 0x0F0F0F0Fu)), d0a, m0a);
                    const half4 w1b = fma(half4(as_type<uchar4>(q1b & 0x0F0F0F0Fu)), d1a, m1a);
                    const half4 w2b = fma(half4(as_type<uchar4>(q2b & 0x0F0F0F0Fu)), d2a, m2a);
                    const half4 w3b = fma(half4(as_type<uchar4>(q3b & 0x0F0F0F0Fu)), d3a, m3a);
                    rw[0]  = w0a.x; rw[1]  = w0a.y; rw[2]  = w0a.z; rw[3]  = w0a.w;
                    rw[4]  = w1a.x; rw[5]  = w1a.y; rw[6]  = w1a.z; rw[7]  = w1a.w;
                    rw[8]  = w2a.x; rw[9]  = w2a.y; rw[10] = w2a.z; rw[11] = w2a.w;
                    rw[12] = w3a.x; rw[13] = w3a.y; rw[14] = w3a.z; rw[15] = w3a.w;
                    rw[16] = w0b.x; rw[17] = w0b.y; rw[18] = w0b.z; rw[19] = w0b.w;
                    rw[20] = w1b.x; rw[21] = w1b.y; rw[22] = w1b.z; rw[23] = w1b.w;
                    rw[24] = w2b.x; rw[25] = w2b.y; rw[26] = w2b.z; rw[27] = w2b.w;
                    rw[28] = w3b.x; rw[29] = w3b.y; rw[30] = w3b.z; rw[31] = w3b.w;
                    const int k_lo = k_sb + g * 64;
                    auto mA0_lo = tX0.slice(k_lo, 0);
                    op.run(mA0_lo, rw, acc0);
                    if (has1) {
                        auto mA1_lo = tX1.slice(k_lo, 0);
                        op.run(mA1_lo, rw, acc1);
                    }
                }
                {
                    const half4 w0a = fma(half4(as_type<uchar4>((q0a >> 4u) & 0x0F0F0F0Fu)), d0b, m0b);
                    const half4 w1a = fma(half4(as_type<uchar4>((q1a >> 4u) & 0x0F0F0F0Fu)), d1b, m1b);
                    const half4 w2a = fma(half4(as_type<uchar4>((q2a >> 4u) & 0x0F0F0F0Fu)), d2b, m2b);
                    const half4 w3a = fma(half4(as_type<uchar4>((q3a >> 4u) & 0x0F0F0F0Fu)), d3b, m3b);
                    const half4 w0b = fma(half4(as_type<uchar4>((q0b >> 4u) & 0x0F0F0F0Fu)), d0b, m0b);
                    const half4 w1b = fma(half4(as_type<uchar4>((q1b >> 4u) & 0x0F0F0F0Fu)), d1b, m1b);
                    const half4 w2b = fma(half4(as_type<uchar4>((q2b >> 4u) & 0x0F0F0F0Fu)), d2b, m2b);
                    const half4 w3b = fma(half4(as_type<uchar4>((q3b >> 4u) & 0x0F0F0F0Fu)), d3b, m3b);
                    rw[0]  = w0a.x; rw[1]  = w0a.y; rw[2]  = w0a.z; rw[3]  = w0a.w;
                    rw[4]  = w1a.x; rw[5]  = w1a.y; rw[6]  = w1a.z; rw[7]  = w1a.w;
                    rw[8]  = w2a.x; rw[9]  = w2a.y; rw[10] = w2a.z; rw[11] = w2a.w;
                    rw[12] = w3a.x; rw[13] = w3a.y; rw[14] = w3a.z; rw[15] = w3a.w;
                    rw[16] = w0b.x; rw[17] = w0b.y; rw[18] = w0b.z; rw[19] = w0b.w;
                    rw[20] = w1b.x; rw[21] = w1b.y; rw[22] = w1b.z; rw[23] = w1b.w;
                    rw[24] = w2b.x; rw[25] = w2b.y; rw[26] = w2b.z; rw[27] = w2b.w;
                    rw[28] = w3b.x; rw[29] = w3b.y; rw[30] = w3b.z; rw[31] = w3b.w;
                    const int k_hi = k_sb + g * 64 + 32;
                    auto mA0_hi = tX0.slice(k_hi, 0);
                    op.run(mA0_hi, rw, acc0);
                    if (has1) {
                        auto mA1_hi = tX1.slice(k_hi, 0);
                        op.run(mA1_hi, rw, acc1);
                    }
                }
            }
        }
    } else {
        for (int sb = int(sg); sb < n_sb; sb += K_SG) {
            for (int sub = 0; sub < 8; ++sub) {
                const int k0 = (sb << 8) + (sub << 5);
                for (uint16_t i = 0; i < cap; ++i) {
                    if (rw.is_valid_element(i)) {
                        const auto ix = rw.get_multidimensional_index(i);
                        const int ncol = n0 + int(ix[1]);
                        rw[i] = (ncol < no_j) ? q4k_wide_decode_scalar(w_base, a.row_bytes, ncol, k0 + int(ix[0])) : 0.0h;
                    }
                }
                auto mA0_s = tX0.slice(k0, 0);
                op.run(mA0_s, rw, acc0);
                if (has1) {
                    auto mA1_s = tX1.slice(k0, 0);
                    op.run(mA1_s, rw, acc1);
                }
            }
        }
    }

    // 8 KiB 2-phase reduction TGSM: 4 SGs * (16 * 32) floats = 8,192 B.
    // TG-uniform barrier BEFORE acc0.store(tRed) (multi-SG TGSM store hygiene; also makes tg_meta visible).
    threadgroup float red[K_SG][TM_SUB * TN];
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM_SUB));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int ep_r0  = tg_meta[0];
    const int ep_tr0 = tg_meta[1];
    const int ep_tr1 = tg_meta[2];
    const int ep_j   = tg_meta[3];
    const int ep_n0  = tg_meta[4];
    const int ep_no  = tg_meta[5];
    device float* out_y = static_cast<device float*>(a.y[ep_j]);
    const float sc = a.scale;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;

    const int tot0 = ep_tr0 * TN;
    for (int it = tid; it < tot0; it += NTH) {
        const int r = it / TN;
        const int f = it - r * TN;
        if (ep_n0 + f < ep_no) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            out_y[ulong(ep_r0 + r) * ulong(ep_no) + ulong(ep_n0 + f)] = (sc == 1.0f) ? sum : (sum * sc);
        }
    }

    if (ep_tr1 > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int tot1 = ep_tr1 * TN;
        for (int it = tid; it < tot1; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (ep_n0 + f < ep_no) {
                float sum = red[0][it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) sum += red[s][it];
                out_y[ulong(ep_r0 + TM_SUB + r) * ulong(ep_no) + ulong(ep_n0 + f)] = (sc == 1.0f) ? sum : (sum * sc);
            }
        }
    }
}
)MSL";

}  // namespace strata::poly::metal_detail
