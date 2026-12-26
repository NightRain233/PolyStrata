// metal/src/poly/dense_a10_row_i8.metal - Opt-in Apple10 Ultra Metal 4 Row-INT8
// dense decode GEMM (rows in [24, 128], TileQ8_0_K8, PersistentWCache fmt_tag=1).
// Reuses DenseI8Mode::Row (int8_t[no*ni] + float[no] = amax/127.0f) for 0 B extra weight VRAM.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct DenseA10RowI8DqArgs {
    device const uchar* w_k8;
    device int8_t* dst_i8;
    device float* dst_s;
    ulong row_bytes;
    int ni;
    int no;
};
static_assert(sizeof(DenseA10RowI8DqArgs) == 40, "DenseA10RowI8DqArgs size mismatch");

struct DenseA10RowI8QuantArgs {
    device const void* x;
    device int8_t* x_i8;
    device float* x_s;
    int ni;
    int rows;
};
static_assert(sizeof(DenseA10RowI8QuantArgs) == 32, "DenseA10RowI8QuantArgs size mismatch");

struct DenseA10RowI8Args {
    device void* w[8];
    device float* y[8];
    device void* x_i8;
    device const float* x_s;
    device const float* w_s[8];
    uint no[8];
    uint tile_off[9];
    int ni;
    int rows;
    int count;
};
static_assert(sizeof(DenseA10RowI8Args) == 288, "DenseA10RowI8Args size mismatch");
static_assert(sizeof(DenseA10RowI8Args) <= 512, "DenseA10RowI8Args exceeds 512B limit");

// Convert TileQ8_0_K8 -> DenseI8Mode::Row (int8_t[no*ni] + float[no] = amax/127.0f).
// Layout is bit-identical to mm.metal's poly_dq_i8_row_q8_0_k8. 1 simdgroup per output row.
// Grid: {ceil(no / 8), 1, 1}, Threads: 256 (8 SGs). Compile with fast_math=false.
kernel void poly_a10_row_i8_dq_q8_k8(constant DenseA10RowI8DqArgs& a [[buffer(0)]],
                                     uint tg [[threadgroup_position_in_grid]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * 8u + uint(sg);
    if (row >= uint(a.no)) return;
    const uint ngrp = uint(a.ni >> 8);
    const uint blk = uint(lane) >> 2u;
    const uint q = uint(lane) & 3u;
    const uint p = blk >> 1u;
    const uint is_hi = blk & 1u;
    const uint word = (p << 2u) + q;
    device const uchar* wrow = a.w_k8 + ulong(row) * a.row_bytes;

    float lmax = 0.0f;
    for (uint g = 0u; g < ngrp; ++g) {
        device const uint4* tile = reinterpret_cast<device const uint4*>(wrow + ulong(g) * 272ul);
        const uint2 u2 = reinterpret_cast<device const uint2*>(tile)[(word << 1u) + is_hi];
        const short4 m4 = max(abs(short4(as_type<char4>(u2.x))), abs(short4(as_type<char4>(u2.y))));
        const int qm = int(max(max(m4[0], m4[1]), max(m4[2], m4[3])));
        float d = float(reinterpret_cast<device const half*>(tile + 16)[blk]);
        if (!isfinite(d)) d = 0.0f;
        lmax = max(lmax, fabs(d) * float(qm));
    }
    const float amax = simd_max(lmax);
    if (lane == 0u) a.dst_s[row] = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;

    device uint* dst_u = reinterpret_cast<device uint*>(a.dst_i8 + ulong(row) * ulong(a.ni));
    for (uint g = 0u; g < ngrp; ++g) {
        device const uint4* tile = reinterpret_cast<device const uint4*>(wrow + ulong(g) * 272ul);
        const uint2 u2 = reinterpret_cast<device const uint2*>(tile)[(word << 1u) + is_hi];
        float d = float(reinterpret_cast<device const half*>(tile + 16)[blk]);
        float sc = isfinite(d) ? (d * inv) : 0.0f;
        if (!isfinite(sc)) sc = 0.0f;
        const char4 r0 = char4(clamp(rint(float4(as_type<char4>(u2.x)) * sc), float4(-127.0f), float4(127.0f)));
        const char4 r1 = char4(clamp(rint(float4(as_type<char4>(u2.y)) * sc), float4(-127.0f), float4(127.0f)));
        dst_u[ulong(g) * 64ul + ulong(blk << 3u) + ulong(q)] = as_type<uint>(r0);
        dst_u[ulong(g) * 64ul + ulong(blk << 3u) + 4ul + ulong(q)] = as_type<uint>(r1);
    }
}

// Per-row activation quantizer (exact DenseI8Mode::Row): 1 TG (256 threads) per row.
// Uses packed_float4 / packed_half4 so 4B-aligned FP32 and 2B-aligned FP16 inputs are safe.
// Compile with fast_math=false for strict isfinite/rint behavior.
template <bool IS_HALF>
kernel void poly_a10_row_i8_quant_impl(constant DenseA10RowI8QuantArgs& a [[buffer(0)]],
                                       uint row [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_max[8];
    if (row >= uint(a.rows)) return;
    const uint n4 = uint(a.ni) >> 2u;
    const ulong base4 = ulong(row) * ulong(n4);

    float lmax = 0.0f;
    for (uint i4 = tid; i4 < n4; i4 += 256u) {
        float4 v;
        if constexpr (IS_HALF) {
            v = float4(half4(reinterpret_cast<device const packed_half4*>(a.x)[base4 + ulong(i4)]));
        } else {
            v = float4(reinterpret_cast<device const packed_float4*>(a.x)[base4 + ulong(i4)]);
        }
        v = select(float4(0.0f), v, isfinite(v));
        const float4 av = abs(v);
        lmax = max(lmax, max(max(av[0], av[1]), max(av[2], av[3])));
    }
    const float wmax = simd_max(lmax);
    if ((tid & 31u) == 0u) s_max[tid >> 5u] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float amax = max(max(max(s_max[0], s_max[1]), max(s_max[2], s_max[3])),
                           max(max(s_max[4], s_max[5]), max(s_max[6], s_max[7])));
    if (tid == 0u) a.x_s[row] = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;

    device uint* dst = reinterpret_cast<device uint*>(a.x_i8) + base4;
    for (uint i4 = tid; i4 < n4; i4 += 256u) {
        float4 v;
        if constexpr (IS_HALF) {
            v = float4(half4(reinterpret_cast<device const packed_half4*>(a.x)[base4 + ulong(i4)]));
        } else {
            v = float4(reinterpret_cast<device const packed_float4*>(a.x)[base4 + ulong(i4)]);
        }
        v = select(float4(0.0f), v, isfinite(v));
        dst[i4] = as_type<uint>(char4(clamp(rint(v * inv), float4(-127.0f), float4(127.0f))));
    }
}
template [[host_name("poly_a10_row_i8_f32_to_i8")]]
kernel decltype(poly_a10_row_i8_quant_impl<false>) poly_a10_row_i8_quant_impl<false>;
template [[host_name("poly_a10_row_i8_h_to_i8")]]
kernel decltype(poly_a10_row_i8_quant_impl<true>) poly_a10_row_i8_quant_impl<true>;

// Row-INT8 matmul2d<TM, TN, TK, mode::multiply_accumulate> into int32_t across all K.
// Grid: {total_tiles_TN, 1, ceil(rows / TM)}, Threads: K_SG * 32.
// Single sa*sw scale multiply at final write. Handles arbitrary row/no tails.
template <int TM, int TN, int TK, int K_SG>
kernel void poly_a10_row_i8_gemm_impl(constant DenseA10RowI8Args& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    (void) lane;
    static_assert(K_SG >= 2, "K_SG must be >= 2 for s_red");

    int j = 0;
    int n0 = int(tg.x) * TN;
    if (a.count > 1) {
        for (; j + 1 < a.count && tg.x >= a.tile_off[j + 1]; ++j) {}
        n0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (n0 >= cur_no) return;

    const int r0 = int(tg.z) * TM;
    const int n_steps = a.ni / TK;
    device int8_t* x_i8 = static_cast<device int8_t*>(a.x_i8);
    device int8_t* w_i8 = static_cast<device int8_t*>(a.w[j]);
    device const float* ws = a.w_s[j];
    device float* y_base = a.y[j];

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX(x_i8, dextents<int32_t, 2>(a.ni, a.rows));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW(w_i8, dextents<int32_t, 2>(a.ni, cur_no));
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto mA_ref = tX.slice(0, r0);
    auto mB_ref = tW.slice(0, n0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA_ref)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB_ref)>, int32_t>();
    const uint16_t cap = ci.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) {
        if (ci.is_valid_element(i)) ci[i] = 0;
    }

    for (int st = int(sg); st < n_steps; st += K_SG) {
        auto mA = tX.slice(st * TK, r0);
        auto mB = tW.slice(st * TK, n0);
        op.run(mA, mB, ci);
    }

    alignas(16) threadgroup int32_t s_red[K_SG - 1][TM * TN];
    if (sg > 0) {
        for (uint16_t i = 0; i < cap; ++i) {
            if (ci.is_valid_element(i)) {
                const auto ix = ci.get_multidimensional_index(i);
                s_red[int(sg) - 1][int(ix[1]) * TN + int(ix[0])] = ci[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (uint16_t i = 0; i < cap; ++i) {
            if (ci.is_valid_element(i)) {
                const auto ix = ci.get_multidimensional_index(i);
                const int row = r0 + int(ix[1]);
                const int col = n0 + int(ix[0]);
                if (row < a.rows && col < cur_no) {
                    const int idx = int(ix[1]) * TN + int(ix[0]);
                    int32_t tot = ci[i];
                    for (int k = 0; k < K_SG - 1; ++k) tot += s_red[k][idx];
                    y_base[ulong(row) * ulong(cur_no) + ulong(col)] = float(tot) * (a.x_s[row] * ws[col]);
                }
            }
        }
    }
}
template [[host_name("poly_a10_row_i8_32x16_tk128_k4")]]
kernel decltype(poly_a10_row_i8_gemm_impl<32, 16, 128, 4>) poly_a10_row_i8_gemm_impl<32, 16, 128, 4>;
template [[host_name("poly_a10_row_i8_32x32_tk128_k2")]]
kernel decltype(poly_a10_row_i8_gemm_impl<32, 32, 128, 2>) poly_a10_row_i8_gemm_impl<32, 32, 128, 2>;
