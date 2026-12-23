// metal/src/poly/dense_a10_b32.metal - Opt-in Apple10 Metal 4 TM=32 (rows in [17, 64])
// TileQ8_0_K8 dense decode GEMM (acc0 + acc1 sharing one cooperative right-input load,
// sk=1, zero atomics) with FP32->FP16 activation conversion.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct DenseA10B32ConvArgs {
    device const float* x;
    device half* y;
    int ni;
    int rows;
};
static_assert(sizeof(DenseA10B32ConvArgs) == 24, "DenseA10B32ConvArgs size mismatch");

kernel void poly_a10_b32_f32_to_half(constant DenseA10B32ConvArgs& a [[buffer(0)]],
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

struct DenseA10B32Args {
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
static_assert(sizeof(DenseA10B32Args) == 224, "DenseA10B32Args size mismatch");
static_assert(sizeof(DenseA10B32Args) <= 512, "DenseA10B32Args exceeds 512B limit");

// Pipelined TileQ8_0_K8 TM=32 (acc0 + acc1 sharing one rw load), TN=16, TK=32, K_SG=8, sk=1 (0 atomics).
// Grid: {total_tiles_16, 1, ceil(rows / 32)}, Threads: 256 (8 SGs).
// Hoisted software-pipelined 64-K loop when half_cap == 8 && ((k_start | k_end) & 63) == 0,
// with generic fallback for other 256-aligned ni (e.g. ni = 768).
kernel void poly_a10_b32_pipe_q8_k8_16_k8(constant DenseA10B32Args& a [[buffer(0)]],
                                          uint3 tg [[threadgroup_position_in_grid]],
                                          ushort sg [[simdgroup_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 32;
    constexpr int K_SG = 8;

    int j = 0;
    int n0 = int(tg.x) * TN;
    if (a.count > 1) {
        for (; j + 1 < a.count && tg.x >= a.tile_off[j + 1]; ++j) {}
        n0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (n0 >= cur_no) return;

    const int r0 = int(tg.z) * 32;
    const int rows_rem = a.rows - r0;
    if (rows_rem <= 0) return;
    const int rows0 = min(TM, rows_rem);
    const int rows1 = max(0, min(TM, rows_rem - TM));

    threadgroup float red[K_SG][TM * TN];

    const int n_blks = a.ni >> 5;
    const int k_start = ((int(sg) * n_blks) / K_SG) << 5;
    const int k_end = (((int(sg) + 1) * n_blks) / K_SG) << 5;

    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX0(
        a.x_h + ulong(r0) * ulong(a.ni), dextents<int32_t, 2>(a.ni, rows0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX1(
        a.x_h + ulong(r0 + (rows1 > 0 ? TM : 0)) * ulong(a.ni),
        dextents<int32_t, 2>(a.ni, max(1, rows1)));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0_ref = tX0.slice(0, 0);
    auto acc0 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0_ref)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0_ref)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
    }

    const uint16_t half_cap = rw.get_capacity() / 2;
    const bool full_tile = (n0 + TN <= cur_no);

    if (half_cap == 8 && ((k_start | k_end) & 63) == 0) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = n0 + int(ix0[1]);
        const int ncol1 = n0 + int(ix1[1]);
        const uint q0 = uint(ix0[0]) >> 2u;
        const uint q1 = uint(ix1[0]) >> 2u;
        const bool v0 = full_tile || (ncol0 < cur_no);
        const bool v1 = full_tile || (ncol1 < cur_no);
        device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * a.row_bytes) : w_base;
        device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * a.row_bytes) : w_base;
        const int p_start = k_start >> 6;
        const int p_end = k_end >> 6;

#define DA10_B32_PIPE_RUN(FULL_TILE, HAS_R1) \
        { \
            constexpr bool kFull = (FULL_TILE); \
            constexpr bool kR1 = (HAS_R1); \
            if (p_start < p_end) { \
                const int sb0 = p_start >> 2; \
                const uint p0 = uint(p_start & 3); \
                device const uint4* t0 = reinterpret_cast<device const uint4*>(wrow0 + ulong(sb0) * 272ul); \
                device const uint4* t1 = reinterpret_cast<device const uint4*>(wrow1 + ulong(sb0) * 272ul); \
                uint4 u0 = uint4(0u), u1 = uint4(0u); \
                half2 d0 = half2(0.0h), d1 = half2(0.0h); \
                if constexpr (kFull) { \
                    u0 = t0[4u * p0 + q0]; \
                    u1 = t1[4u * p0 + q1]; \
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
                        if constexpr (kFull) { \
                            u0_n = t0_n[4u * pn + q0]; \
                            u1_n = t1_n[4u * pn + q1]; \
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
                        rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w; \
                        rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
                        rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w; \
                        rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                        const int kk0 = p_abs << 6; \
                        auto mA0 = tX0.slice(kk0, 0); \
                        op.run(mA0, rw, acc0); \
                        if constexpr (kR1) { \
                            auto mA1 = tX1.slice(kk0, 0); \
                            op.run(mA1, rw, acc1); \
                        } \
                    } \
                    { \
                        const half4 w0a = half4(as_type<char4>(u0.z)) * d0.y; \
                        const half4 w0b = half4(as_type<char4>(u0.w)) * d0.y; \
                        const half4 w1a = half4(as_type<char4>(u1.z)) * d1.y; \
                        const half4 w1b = half4(as_type<char4>(u1.w)) * d1.y; \
                        rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w; \
                        rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
                        rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w; \
                        rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                        const int kk1 = (p_abs << 6) + 32; \
                        auto mA0 = tX0.slice(kk1, 0); \
                        op.run(mA0, rw, acc0); \
                        if constexpr (kR1) { \
                            auto mA1 = tX1.slice(kk1, 0); \
                            op.run(mA1, rw, acc1); \
                        } \
                    } \
                    u0 = u0_n; u1 = u1_n; d0 = d0_n; d1 = d1_n; \
                } \
            } \
        }

        if (full_tile) {
            if (rows1 > 0) { DA10_B32_PIPE_RUN(true, true) }
            else           { DA10_B32_PIPE_RUN(true, false) }
        } else {
            if (rows1 > 0) { DA10_B32_PIPE_RUN(false, true) }
            else           { DA10_B32_PIPE_RUN(false, false) }
        }
#undef DA10_B32_PIPE_RUN
    } else {
        for (int k0 = k_start; k0 < k_end; k0 += TK) {
            const int blk = k0 >> 5;
            const int sb = blk >> 3;
            const uint p = uint(blk & 7) >> 1u;
            const uint odd = uint(blk) & 1u;
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + int(ix[1]);
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < cur_no) {
                    device const uint4* tile = reinterpret_cast<device const uint4*>(
                        w_base + ulong(n_col) * a.row_bytes + ulong(sb) * 272ul);
                    const uint q = uint(ix[0]) >> 2u;
                    const uint4 u = tile[4u * p + q];
                    const half d = reinterpret_cast<device const half*>(tile + 16)[blk & 7];
                    w0 = half4(as_type<char4>(odd ? u.z : u.x)) * d;
                    w1 = half4(as_type<char4>(odd ? u.w : u.y)) * d;
                }
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA0 = tX0.slice(k0, 0);
            op.run(mA0, rw, acc0);
            if (rows1 > 0) {
                auto mA1 = tX1.slice(k0, 0);
                op.run(mA1, rw, acc1);
            }
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    const int tid = int(sg) * 32 + int(lane);
    device float* y_base = a.y[j];

    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < rows0 * TN) {
        const int r = tid >> 4;
        const int f = tid & 15;
        if (n0 + f < cur_no) {
            const float sum = ((red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid])) +
                              ((red[4][tid] + red[5][tid]) + (red[6][tid] + red[7][tid]));
            y_base[ulong(r0 + r) * ulong(cur_no) + ulong(n0 + f)] = sum;
        }
    }
    if (rows1 > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < rows1 * TN) {
            const int r = tid >> 4;
            const int f = tid & 15;
            if (n0 + f < cur_no) {
                const float sum = ((red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid])) +
                                  ((red[4][tid] + red[5][tid]) + (red[6][tid] + red[7][tid]));
                y_base[ulong(r0 + TM + r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }
    }
}

// Wide-N TileQ8_0_K8 TM=32 (acc0 + acc1 sharing one rw load), TN=32, TK=32, K_SG=4, sk=1 (0 atomics).
// Grid: {total_tiles_32, 1, ceil(rows / 32)}, Threads: 128 (4 SGs).
// Hoisted 256-K superblock loop when half_cap == 16 && ((k_start | k_end) & 255) == 0,
// with generic fallback for other 256-aligned ni (e.g. ni = 512 or ni = 768).
kernel void poly_a10_b32_q8_k8_32_k4(constant DenseA10B32Args& a [[buffer(0)]],
                                     uint3 tg [[threadgroup_position_in_grid]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 32;
    constexpr int TK = 32;
    constexpr int K_SG = 4;

    int j = 0;
    int n0 = int(tg.x) * TN;
    if (a.count > 1) {
        for (; j + 1 < a.count && tg.x >= a.tile_off[j + 1]; ++j) {}
        n0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (n0 >= cur_no) return;

    const int r0 = int(tg.z) * 32;
    const int rows_rem = a.rows - r0;
    if (rows_rem <= 0) return;
    const int rows0 = min(TM, rows_rem);
    const int rows1 = max(0, min(TM, rows_rem - TM));

    threadgroup float red[K_SG][TM * TN];

    const int n_blks = a.ni >> 5;
    const int k_start = ((int(sg) * n_blks) / K_SG) << 5;
    const int k_end = (((int(sg) + 1) * n_blks) / K_SG) << 5;

    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX0(
        a.x_h + ulong(r0) * ulong(a.ni), dextents<int32_t, 2>(a.ni, rows0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX1(
        a.x_h + ulong(r0 + (rows1 > 0 ? TM : 0)) * ulong(a.ni),
        dextents<int32_t, 2>(a.ni, max(1, rows1)));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0_ref = tX0.slice(0, 0);
    auto acc0 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0_ref)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0_ref)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
    }

    const uint16_t half_cap = rw.get_capacity() / 2;
    if (half_cap == 16 && ((k_start | k_end) & 255) == 0) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const auto ix2 = rw.get_multidimensional_index(uint16_t(8));
        const auto ix3 = rw.get_multidimensional_index(uint16_t(12));
        const int ncol0 = n0 + int(ix0[1]);
        const int ncol1 = n0 + int(ix1[1]);
        const int ncol2 = n0 + int(ix2[1]);
        const int ncol3 = n0 + int(ix3[1]);
        const bool v0 = (ncol0 < cur_no);
        const bool v1 = (ncol1 < cur_no);
        const bool v2 = (ncol2 < cur_no);
        const bool v3 = (ncol3 < cur_no);
        const uint q0 = uint(ix0[0]) >> 2u;
        const uint q1 = uint(ix1[0]) >> 2u;
        const uint q2 = uint(ix2[0]) >> 2u;
        const uint q3 = uint(ix3[0]) >> 2u;
        device const uchar* bl0 = (v0 ? (w_base + ulong(ncol0) * a.row_bytes) : w_base) + ulong(k_start >> 8) * 272ul;
        device const uchar* bl1 = (v1 ? (w_base + ulong(ncol1) * a.row_bytes) : w_base) + ulong(k_start >> 8) * 272ul;
        device const uchar* bl2 = (v2 ? (w_base + ulong(ncol2) * a.row_bytes) : w_base) + ulong(k_start >> 8) * 272ul;
        device const uchar* bl3 = (v3 ? (w_base + ulong(ncol3) * a.row_bytes) : w_base) + ulong(k_start >> 8) * 272ul;
        for (int k_sb = k_start; k_sb < k_end; k_sb += 256) {
            device const uint4* t0 = reinterpret_cast<device const uint4*>(bl0);
            device const uint4* t1 = reinterpret_cast<device const uint4*>(bl1);
            device const uint4* t2 = reinterpret_cast<device const uint4*>(bl2);
            device const uint4* t3 = reinterpret_cast<device const uint4*>(bl3);
#pragma clang loop unroll(disable)
            for (int p = 0; p < 4; ++p) {
                const half2 d0 = v0 ? reinterpret_cast<device const half2*>(t0 + 16)[p] : half2(0.0h);
                const half2 d1 = v1 ? reinterpret_cast<device const half2*>(t1 + 16)[p] : half2(0.0h);
                const half2 d2 = v2 ? reinterpret_cast<device const half2*>(t2 + 16)[p] : half2(0.0h);
                const half2 d3 = v3 ? reinterpret_cast<device const half2*>(t3 + 16)[p] : half2(0.0h);
                const uint4 u0 = v0 ? t0[4u * uint(p) + q0] : uint4(0u);
                const uint4 u1 = v1 ? t1[4u * uint(p) + q1] : uint4(0u);
                const uint4 u2 = v2 ? t2[4u * uint(p) + q2] : uint4(0u);
                const uint4 u3 = v3 ? t3[4u * uint(p) + q3] : uint4(0u);
#define DA10_B32_TN32_H(OFF, UX, UY, D) \
                { \
                    const half4 wa = half4(as_type<char4>((UX))) * (D); \
                    const half4 wb = half4(as_type<char4>((UY))) * (D); \
                    rw[(OFF)]      = wa.x; rw[(OFF) + 1]  = wa.y; rw[(OFF) + 2]  = wa.z; rw[(OFF) + 3]  = wa.w; \
                    rw[(OFF) + 16] = wb.x; rw[(OFF) + 17] = wb.y; rw[(OFF) + 18] = wb.z; rw[(OFF) + 19] = wb.w; \
                }
                DA10_B32_TN32_H(0,  u0.x, u0.y, d0.x)
                DA10_B32_TN32_H(4,  u1.x, u1.y, d1.x)
                DA10_B32_TN32_H(8,  u2.x, u2.y, d2.x)
                DA10_B32_TN32_H(12, u3.x, u3.y, d3.x)
                {
                    const int k0 = k_sb + ((2 * p) << 5);
                    auto mA0 = tX0.slice(k0, 0);
                    op.run(mA0, rw, acc0);
                    if (rows1 > 0) {
                        auto mA1 = tX1.slice(k0, 0);
                        op.run(mA1, rw, acc1);
                    }
                }
                DA10_B32_TN32_H(0,  u0.z, u0.w, d0.y)
                DA10_B32_TN32_H(4,  u1.z, u1.w, d1.y)
                DA10_B32_TN32_H(8,  u2.z, u2.w, d2.y)
                DA10_B32_TN32_H(12, u3.z, u3.w, d3.y)
                {
                    const int k1 = k_sb + ((2 * p + 1) << 5);
                    auto mA0 = tX0.slice(k1, 0);
                    op.run(mA0, rw, acc0);
                    if (rows1 > 0) {
                        auto mA1 = tX1.slice(k1, 0);
                        op.run(mA1, rw, acc1);
                    }
                }
#undef DA10_B32_TN32_H
            }
            bl0 += 272ul; bl1 += 272ul; bl2 += 272ul; bl3 += 272ul;
        }
    } else {
        for (int k0 = k_start; k0 < k_end; k0 += TK) {
            const int blk = k0 >> 5;
            const int sb = blk >> 3;
            const uint p = uint(blk & 7) >> 1u;
            const uint odd = uint(blk) & 1u;
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + int(ix[1]);
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < cur_no) {
                    device const uint4* tile = reinterpret_cast<device const uint4*>(
                        w_base + ulong(n_col) * a.row_bytes + ulong(sb) * 272ul);
                    const uint q = uint(ix[0]) >> 2u;
                    const uint4 u = tile[4u * p + q];
                    const half d = reinterpret_cast<device const half*>(tile + 16)[blk & 7];
                    w0 = half4(as_type<char4>(odd ? u.z : u.x)) * d;
                    w1 = half4(as_type<char4>(odd ? u.w : u.y)) * d;
                }
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA0 = tX0.slice(k0, 0);
            op.run(mA0, rw, acc0);
            if (rows1 > 0) {
                auto mA1 = tX1.slice(k0, 0);
                op.run(mA1, rw, acc1);
            }
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    const int tid = int(sg) * 32 + int(lane);
    device float* y_base = a.y[j];

    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int it = tid; it < rows0 * TN; it += 128) {
        const int r = it >> 5;
        const int f = it & 31;
        if (n0 + f < cur_no) {
            const float sum = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
            y_base[ulong(r0 + r) * ulong(cur_no) + ulong(n0 + f)] = sum;
        }
    }
    if (rows1 > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int it = tid; it < rows1 * TN; it += 128) {
            const int r = it >> 5;
            const int f = it & 31;
            if (n0 + f < cur_no) {
                const float sum = (red[0][it] + red[1][it]) + (red[2][it] + red[3][it]);
                y_base[ulong(r0 + TM + r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }
    }
}
