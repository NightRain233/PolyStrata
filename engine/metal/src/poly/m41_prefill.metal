// metal/src/poly/m41_prefill.metal - Apple11 Metal 4.1 (MTLLanguageVersion4_1) dense prefill kernels:
//   1. GGML block_mxfp4 -> Apple11 planar (lo_first adjacent nibbles + separate UE8M0 scale plane) repack
//      and hardware zero-LUT F16 x MXFP4 -> F32 NAX GEMM (<= 1024 outputs/SG: 64x64_sg4 & 32x64_sg2).
//   2. 1-pass balanced alpha=16 FP8 E4M3FN streaming quantizers (F16, BF16, and GGML quants)
//      and direct-store Swizzle-M (GROUP_M=8) FP8 x FP8 -> F32 NAX GEMM (64x64_sg2 & 128x64_sg4).
// Prepended with quant_block_source() (metal_stdlib + strata-quant-common.h + dequant.metal).

constexpr constant float kM41Fp8Alpha = 16.0f;
constexpr constant float kM41Fp8InvAlpha = 0.0625f;

// Exact IEEE/OCP E4M3FN encoder (bias=7, max finite = 448.0 -> 0x7E, subnormals = m/512, RTNE).
// Saturates finite values to +-448.0 and maps NaN to 0 so NaN code 0x7F/0xFF is never emitted.
static inline uchar poly_f32_to_fp8_e4m3(float x) {
    if (isnan(x)) return 0u;
    const uint bits = as_type<uint>(x);
    const uchar sign = uchar((bits >> 24) & 0x80u);
    const float ax = fabs(x);
    if (ax >= 448.0f) return sign | 0x7Eu;
    if (ax < 0.015625f) {
        const uint m = uint(rint(ax * 512.0f));
        return sign | uchar(m);
    }
    const uint abits = as_type<uint>(ax);
    const uint exp_biased = ((abits >> 23) & 0xFFu) - 120u;
    const uint mant23 = abits & 0x7FFFFFu;
    const uint r = mant23 + 0x7FFFFu + ((mant23 >> 20) & 1u);
    const uint code = (exp_biased << 3) + (r >> 20);
    return sign | uchar(min(code, 0x7Eu));
}

struct M41RepackMxfp4Args {
    device void* p[3];   // src_ggml, dst_data, dst_scales
    int n_in;
    int n_out;
};

kernel void poly_m41_repack_mxfp4_ggml_to_planar(constant M41RepackMxfp4Args& a [[buffer(0)]],
                                                 uint gid [[thread_position_in_grid]]) {
    const ulong n_kb = ulong(a.n_in >> 5);
    const ulong total_blocks = ulong(a.n_out) * n_kb;
    const ulong blk = ulong(gid);
    if (blk >= total_blocks) return;

    device const uchar* src = static_cast<device const uchar*>(a.p[0]) + blk * 17ul;
    static_cast<device uchar*>(a.p[2])[blk] = src[0];

    uchar o[16];
    for (int j = 0; j < 8; ++j) {
        const uchar b0 = src[1 + 2 * j];
        const uchar b1 = src[1 + 2 * j + 1];
        o[j]     = (b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4);
        o[8 + j] = (b0 >> 4)    | (b1 & 0xF0u);
    }

    const uint w0 = uint(o[0])  | (uint(o[1])  << 8) | (uint(o[2])  << 16) | (uint(o[3])  << 24);
    const uint w1 = uint(o[4])  | (uint(o[5])  << 8) | (uint(o[6])  << 16) | (uint(o[7])  << 24);
    const uint w2 = uint(o[8])  | (uint(o[9])  << 8) | (uint(o[10]) << 16) | (uint(o[11]) << 24);
    const uint w3 = uint(o[12]) | (uint(o[13]) << 8) | (uint(o[14]) << 16) | (uint(o[15]) << 24);
    *reinterpret_cast<device uint4*>(static_cast<device uchar*>(a.p[1]) + blk * 16ul) = uint4(w0, w1, w2, w3);
}

struct M41ElemFp8Args {
    device void* p[2];   // src, dst_fp8
    ulong n;
};

template<bool IS_BF16, bool IS_WEIGHT>
kernel void poly_m41_elem_to_fp8_a16(constant M41ElemFp8Args& a [[buffer(0)]],
                                     uint gid [[thread_position_in_grid]]) {
    constexpr float kScale = IS_WEIGHT ? kM41Fp8Alpha : kM41Fp8InvAlpha;
    const ulong idx = ulong(gid) * 4ul;
    if (idx >= a.n) return;
    device uchar* dst = static_cast<device uchar*>(a.p[1]);
    if (idx + 4ul <= a.n) {
        float4 v;
        if (IS_BF16) {
            const ushort4 u = *reinterpret_cast<device const ushort4*>(
                static_cast<device const ushort*>(a.p[0]) + idx);
            v = as_type<float4>(uint4(u) << 16u) * kScale;
        } else {
            v = float4(*reinterpret_cast<device const half4*>(
                static_cast<device const half*>(a.p[0]) + idx)) * kScale;
        }
        *reinterpret_cast<device uchar4*>(dst + idx) = uchar4(
            poly_f32_to_fp8_e4m3(v[0]), poly_f32_to_fp8_e4m3(v[1]),
            poly_f32_to_fp8_e4m3(v[2]), poly_f32_to_fp8_e4m3(v[3]));
    } else {
        for (ulong i = idx; i < a.n; ++i) {
            const float x = IS_BF16
                ? as_type<float>(uint(static_cast<device const ushort*>(a.p[0])[i]) << 16u)
                : float(static_cast<device const half*>(a.p[0])[i]);
            dst[i] = poly_f32_to_fp8_e4m3(x * kScale);
        }
    }
}

template [[host_name("poly_m41_half_to_fp8_a16")]]
kernel decltype(poly_m41_elem_to_fp8_a16<false, false>) poly_m41_elem_to_fp8_a16<false, false>;
template [[host_name("poly_m41_half_to_fp8_w_a16")]]
kernel decltype(poly_m41_elem_to_fp8_a16<false, true>) poly_m41_elem_to_fp8_a16<false, true>;
template [[host_name("poly_m41_bf16_to_fp8_a16")]]
kernel decltype(poly_m41_elem_to_fp8_a16<true, false>) poly_m41_elem_to_fp8_a16<true, false>;
template [[host_name("poly_m41_bf16_to_fp8_w_a16")]]
kernel decltype(poly_m41_elem_to_fp8_a16<true, true>) poly_m41_elem_to_fp8_a16<true, true>;

struct M41DqFp8Args {
    device void* p[2];   // w_quant, w_fp8
    ulong row_bytes;
    int ni;
    int no;
};

template<typename Block, int QK, void Deq(device const Block*, short, thread float4x4&)>
kernel void poly_m41_dq_fp8_a16(constant M41DqFp8Args& a [[buffer(0)]],
                                uint i [[thread_position_in_grid]]) {
    const uint per = uint(a.ni) >> 4u;
    const uint r = i / per;
    const uint k = (i % per) << 4u;
    if (r >= uint(a.no)) return;
    float4x4 v;
    Deq(reinterpret_cast<device const Block*>(
            static_cast<device const uchar*>(a.p[0]) + ulong(r) * a.row_bytes) + (k / QK),
        short((k % QK) >> 4u), v);
    const float4 f0 = v[0] * kM41Fp8Alpha;
    const float4 f1 = v[1] * kM41Fp8Alpha;
    const float4 f2 = v[2] * kM41Fp8Alpha;
    const float4 f3 = v[3] * kM41Fp8Alpha;
    const uchar4 q0 = uchar4(poly_f32_to_fp8_e4m3(f0[0]), poly_f32_to_fp8_e4m3(f0[1]),
                             poly_f32_to_fp8_e4m3(f0[2]), poly_f32_to_fp8_e4m3(f0[3]));
    const uchar4 q1 = uchar4(poly_f32_to_fp8_e4m3(f1[0]), poly_f32_to_fp8_e4m3(f1[1]),
                             poly_f32_to_fp8_e4m3(f1[2]), poly_f32_to_fp8_e4m3(f1[3]));
    const uchar4 q2 = uchar4(poly_f32_to_fp8_e4m3(f2[0]), poly_f32_to_fp8_e4m3(f2[1]),
                             poly_f32_to_fp8_e4m3(f2[2]), poly_f32_to_fp8_e4m3(f2[3]));
    const uchar4 q3 = uchar4(poly_f32_to_fp8_e4m3(f3[0]), poly_f32_to_fp8_e4m3(f3[1]),
                             poly_f32_to_fp8_e4m3(f3[2]), poly_f32_to_fp8_e4m3(f3[3]));
    *reinterpret_cast<device uint4*>(
        static_cast<device uchar*>(a.p[1]) + ulong(r) * ulong(a.ni) + ulong(k)) =
        uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
}

// FP32-scale q4_K decoder: avoids half subnormal loss from `xb->d / 16.h` in dequantize_q4_K
// on small LLM weight magnitudes while reusing get_scale_min_k4_just2 from dequant.metal.
template <typename type4x4>
void m41_dequantize_q4_K(device const block_q4_K* xb, short il, thread type4x4& reg) {
    device const uchar* q = xb->qs;
    const short is = (il / 4) * 2;
    q = q + (il / 4) * 32 + 16 * (il & 1);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il / 2, xb->scales);
    const float dl = float(xb->d) * float(sc[0]);
    const float ml = float(xb->dmin) * float(sc[1]);
    if (il < 2) {
        for (int i = 0; i < 16; ++i) {
            reg[i / 4][i % 4] = dl * float(q[i] & 0x0Fu) - ml;
        }
    } else {
        for (int i = 0; i < 16; ++i) {
            reg[i / 4][i % 4] = dl * float(q[i] >> 4) - ml;
        }
    }
}

#define M41_DQ_FP8(name, QK) \
    template [[host_name("poly_m41_dq_fp8_a16_" #name)]] \
    kernel decltype(poly_m41_dq_fp8_a16<block_##name, QK, dequantize_##name<float4x4>>) \
    poly_m41_dq_fp8_a16<block_##name, QK, dequantize_##name<float4x4>>;

template [[host_name("poly_m41_dq_fp8_a16_q4_K")]]
kernel decltype(poly_m41_dq_fp8_a16<block_q4_K, 256, m41_dequantize_q4_K<float4x4>>)
poly_m41_dq_fp8_a16<block_q4_K, 256, m41_dequantize_q4_K<float4x4>>;
M41_DQ_FP8(q5_K, 256)
M41_DQ_FP8(q6_K, 256)
M41_DQ_FP8(q8_0, 32)
M41_DQ_FP8(mxfp4, 32)
M41_DQ_FP8(iq3_xxs, 256)
M41_DQ_FP8(iq3_s, 256)
M41_DQ_FP8(iq4_xs, 256)

#if defined(STRATA_METAL_M41_NAX) && __METAL_VERSION__ >= 410
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

static inline int2 m41_swiz_tile_m(uint2 tg, int gm, int gn, int G) {
    if (G <= 1 || gm <= 1 || gn <= 1) return int2(int(tg.x), int(tg.y));
    const int idx = int(tg.y) * gn + int(tg.x);
    const int per_grp = G * gn;
    const int grp = idx / per_grp;
    const int m0 = grp * G;
    const int cur_g = min(G, gm - m0);
    const int in_grp = idx - grp * per_grp;
    const int tn = in_grp / cur_g;
    const int tm = m0 + (in_grp % cur_g);
    return int2(tn, tm);
}

struct M41Mxfp4GemmArgs {
    device void* p[4];   // A (half[m,k]), B_data (mxfp4[n,k/2]), B_scales (ue8m0[n,k/32]), Y (float[m,n])
    int m, n, k, group_m;
};

template<int TM, int TN, int SG>
kernel void poly_m41_gemm_f16_mxfp4(constant M41Mxfp4GemmArgs& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]]) {
    const int gn = (a.n + TN - 1) / TN;
    const int gm = (a.m + TM - 1) / TM;
    if (int(tg.x) >= gn || int(tg.y) >= gm) return;
    const int2 tile = m41_swiz_tile_m(tg.xy, gm, gn, a.group_m);
    const int m0 = tile.y * TM;
    const int n0 = tile.x * TN;
    if (m0 >= a.m || n0 >= a.n) return;

    device half* A_ptr = static_cast<device half*>(a.p[0]);
    device uchar* B_data = static_cast<device uchar*>(a.p[1]);
    device uchar* B_scales = static_cast<device uchar*>(a.p[2]);
    device float* C_ptr = static_cast<device float*>(a.p[3]);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(
        A_ptr, dextents<int32_t, 2>(a.k, a.m));
    auto pB = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(B_scales);
    auto tB = tensor<device metal_fp4_e2m1_format, dextents<int32_t, 2>, tensor_inline,
                     tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        B_data, dextents<int32_t, 2>(a.k, a.n), pB);
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(
        C_ptr, dextents<int32_t, 2>(a.n, a.m));

    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(metal::dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    auto sC = tC.slice(n0, m0);
    op.run(sA, sB, sC);
}

template [[host_name("poly_m41_gemm_f16_mxfp4_64_64_4")]]
kernel decltype(poly_m41_gemm_f16_mxfp4<64, 64, 4>) poly_m41_gemm_f16_mxfp4<64, 64, 4>;
template [[host_name("poly_m41_gemm_f16_mxfp4_32_64_2")]]
kernel decltype(poly_m41_gemm_f16_mxfp4<32, 64, 2>) poly_m41_gemm_f16_mxfp4<32, 64, 2>;

struct M41Fp8GemmArgs {
    device void* p[3];   // A (fp8_e4m3[m,k]), B (fp8_e4m3[n,k]), Y (float[m,n])
    int m, n, k, group_m;
};

template<int TM, int TN, int SG>
kernel void poly_m41_gemm_fp8_swiz(constant M41Fp8GemmArgs& a [[buffer(0)]],
                                   uint3 tg [[threadgroup_position_in_grid]]) {
    const int gn = (a.n + TN - 1) / TN;
    const int gm = (a.m + TM - 1) / TM;
    if (int(tg.x) >= gn || int(tg.y) >= gm) return;
    const int2 tile = m41_swiz_tile_m(tg.xy, gm, gn, a.group_m);
    const int m0 = tile.y * TM;
    const int n0 = tile.x * TN;
    if (m0 >= a.m || n0 >= a.n) return;

    device uchar* A_ptr = static_cast<device uchar*>(a.p[0]);
    device uchar* B_ptr = static_cast<device uchar*>(a.p[1]);
    device float* C_ptr = static_cast<device float*>(a.p[2]);

    tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline> tA(
        A_ptr, dextents<int32_t, 2>(a.k, a.m));
    tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline> tB(
        B_ptr, dextents<int32_t, 2>(a.k, a.n));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(
        C_ptr, dextents<int32_t, 2>(a.n, a.m));

    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(metal::dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    auto sC = tC.slice(n0, m0);
    op.run(sA, sB, sC);
}

template [[host_name("poly_m41_gemm_fp8_swiz_64_64_2")]]
kernel decltype(poly_m41_gemm_fp8_swiz<64, 64, 2>) poly_m41_gemm_fp8_swiz<64, 64, 2>;
template [[host_name("poly_m41_gemm_fp8_swiz_128_64_4")]]
kernel decltype(poly_m41_gemm_fp8_swiz<128, 64, 4>) poly_m41_gemm_fp8_swiz<128, 64, 4>;
#endif
