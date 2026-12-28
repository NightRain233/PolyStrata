// metal/src/poly/dense_a10_1pass.metal - Opt-in Apple10 Metal 4 1-pass TGSM-reduction kernels
// (STRATA_METAL_A10_1PASS_FUSE, default OFF):
//   - 2A: Lossless pure-FP16 direct-rw TileQ8_0_K8 narrow-N (16x16 K_SG=8, 0 B scratch)
//   - 2B: Lossless small-N BF16 (16x16/16x32/32x16 K_SG=8) & F32 direct-rw (16x16/32x16 K_SG=8)
//   - 2C: 1-pass INT8 K_SG=4 / K_SG=2 (32x16/32x32/64x32, single + paired, 0 B split-K partials)
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct A10OnePassQ8K8Args {
    device const void* w;
    device half* x_h;
    device float* y;
    ulong row_bytes;
    int m;
    int n;
    int k;
    int pad;
};
static_assert(sizeof(A10OnePassQ8K8Args) == 48, "A10OnePassQ8K8Args ABI");

struct A10OnePassSmallNArgs {
    device half* x_h;
    device const void* w;
    device float* y;
    int m;
    int n;
    int k;
    int pad;
};
static_assert(sizeof(A10OnePassSmallNArgs) == 40, "A10OnePassSmallNArgs ABI");

struct A10OnePassI8Args {
    device void* x;
    device void* xs;
    device void* w[2];
    device void* ws[2];
    device void* y[2];
    uint no[2];
    uint tile_off[3];
    int m;
    int k;
    int n_mats;
};
static_assert(sizeof(A10OnePassI8Args) == 96, "A10OnePassI8Args ABI");

// =================================================================================================
// 2A: Lossless Pure-FP16 Direct-rw TileQ8_0_K8 Narrow-N 1-Pass Kernel (TM=16, TN=16, TK=64, K_SG=8)
// =================================================================================================
#define A10_1P_MK_ACC(OP, MA_REF, RW) \
    (OP).template get_destination_cooperative_tensor< \
        __tensor_ops_detail::__remove_addrspace_t<decltype((MA_REF))>, \
        __tensor_ops_detail::__remove_addrspace_t<decltype((RW))>, float>()

#define A10_1P_Q8K8_TK64_PIPE(FAST_FULL, MODE_A) \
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
                auto mA_k = tX.slice(kk, r0); \
                op.run(mA_k, rw, acc0); \
                u0 = u0_n; u1 = u1_n; d0 = d0_n; d1 = d1_n; \
            } \
        } \
    }

kernel void poly_a10_1pass_q8k8_16x16_ksg8(constant A10OnePassQ8K8Args& a [[buffer(0)]],
                                           uint3 tg [[threadgroup_position_in_grid]],
                                           ushort sg [[simdgroup_index_in_threadgroup]],
                                           ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int K_SG = 8;
    const int n0 = int(tg.x) * TN;
    const int r0 = int(tg.y) * TM;
    if (r0 >= a.m || n0 >= a.n) return;
    const int r_cnt0 = min(TM, a.m - r0);

    alignas(16) threadgroup float red[K_SG][TM * TN];  // 8 KiB TGSM
    // Partition K in 64-element blocks so every SG always receives an exact multiple of TK=64.
    const int n_k64 = a.k >> 6;
    const int p_start = (int(sg) * n_k64) / K_SG;
    const int p_end = ((int(sg) + 1) * n_k64) / K_SG;
    const int k_start = p_start << 6;
    const int k_end = p_end << 6;

    device const uchar* w_base = static_cast<device const uchar*>(a.w);
    device half* x_h = a.x_h;

    constexpr auto desc = matmul2d_descriptor(TM, TN, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(x_h, dextents<int32_t, 2>(a.k, a.m));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_ref = tX.slice(0, r0);
    auto acc0 = A10_1P_MK_ACC(op, mA_ref, rw);
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
    }

    const uint16_t rw_cap = rw.get_capacity();
    const bool full_n = (n0 + TN <= a.n);
    const bool full_m = (a.m - r0 >= TM);
    bool handled_fast = false;

    {
        bool all_k4 = (rw_cap == 32);
        if (all_k4) {
            for (uint16_t g = 0; g < 8 && all_k4; ++g) {
                const auto b = rw.get_multidimensional_index(uint16_t(g * 4));
                all_k4 = ((b[0] & 3) == 0);
                for (uint16_t sub = 1; sub < 4 && all_k4; ++sub) {
                    const auto e = rw.get_multidimensional_index(uint16_t(g * 4 + sub));
                    all_k4 = (e[0] == b[0] + int(sub)) && (e[1] == b[1]);
                }
            }
        }
        bool lane_m1 = false, lane_m2 = false;
        if (all_k4) {
            const auto i0 = rw.get_multidimensional_index(uint16_t(0));
            const auto i1 = rw.get_multidimensional_index(uint16_t(4));
            const auto i2 = rw.get_multidimensional_index(uint16_t(8));
            const auto i3 = rw.get_multidimensional_index(uint16_t(12));
            const auto i4 = rw.get_multidimensional_index(uint16_t(16));
            const auto i5 = rw.get_multidimensional_index(uint16_t(20));
            const auto i6 = rw.get_multidimensional_index(uint16_t(24));
            const auto i7 = rw.get_multidimensional_index(uint16_t(28));
            lane_m1 = (i0[0] < 16) && (i1[0] < 16) &&
                      (i2[0] == i0[0] + 16 && i2[1] == i0[1]) &&
                      (i4[0] == i0[0] + 32 && i4[1] == i0[1]) &&
                      (i6[0] == i0[0] + 48 && i6[1] == i0[1]) &&
                      (i3[0] == i1[0] + 16 && i3[1] == i1[1]) &&
                      (i5[0] == i1[0] + 32 && i5[1] == i1[1]) &&
                      (i7[0] == i1[0] + 48 && i7[1] == i1[1]);
            lane_m2 = (i0[0] < 16) && (i4[0] < 16) &&
                      (i1[0] == i0[0] + 16 && i1[1] == i0[1]) &&
                      (i2[0] == i0[0] + 32 && i2[1] == i0[1]) &&
                      (i3[0] == i0[0] + 48 && i3[1] == i0[1]) &&
                      (i5[0] == i4[0] + 16 && i5[1] == i4[1]) &&
                      (i6[0] == i4[0] + 32 && i6[1] == i4[1]) &&
                      (i7[0] == i4[0] + 48 && i7[1] == i4[1]);
        }
        const bool is_m1 = simd_all(lane_m1);
        const bool is_m2 = (!is_m1) && simd_all(lane_m2);
        const bool is_m3 = (!is_m1) && (!is_m2) && simd_all(all_k4);
        if (is_m1 || is_m2) {
            handled_fast = true;
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
            const auto ix1 = is_m1 ? rw.get_multidimensional_index(uint16_t(4))
                                   : rw.get_multidimensional_index(uint16_t(16));
            const int ncol0 = n0 + int(ix0[1]);
            const int ncol1 = n0 + int(ix1[1]);
            const uint q0 = uint(ix0[0]) >> 2u;
            const uint q1 = uint(ix1[0]) >> 2u;
            const bool v0 = full_n || (ncol0 < a.n);
            const bool v1 = full_n || (ncol1 < a.n);
            device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * a.row_bytes) : w_base;
            device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * a.row_bytes) : w_base;
            if (is_m1) {
                if (full_n && full_m) { A10_1P_Q8K8_TK64_PIPE(true,  true) }
                else                  { A10_1P_Q8K8_TK64_PIPE(false, true) }
            } else {
                if (full_n && full_m) { A10_1P_Q8K8_TK64_PIPE(true,  false) }
                else                  { A10_1P_Q8K8_TK64_PIPE(false, false) }
            }
        } else if (is_m3) {
            handled_fast = true;
            device const uchar* wr[8];
            uint qg[8];
            uint sg_k[8];
            bool vg[8];
            for (uint16_t g = 0; g < 8; ++g) {
                const auto ix = rw.get_multidimensional_index(uint16_t(g * 4));
                const int nc = n0 + int(ix[1]);
                vg[g] = full_n || (nc < a.n);
                wr[g] = vg[g] ? (w_base + ulong(nc) * a.row_bytes) : w_base;
                qg[g] = uint(ix[0] & 15) >> 2u;
                sg_k[g] = uint(ix[0] >> 4) & 3u;
            }
            for (int p_abs = p_start; p_abs < p_end; ++p_abs) {
                const ulong sb_off = ulong(p_abs >> 2) * 272ul;
                const uint p = uint(p_abs & 3);
                for (uint16_t g = 0; g < 8; ++g) {
                    half4 w4 = half4(0.0h);
                    if (vg[g]) {
                        device const uint4* tile = reinterpret_cast<device const uint4*>(wr[g] + sb_off);
                        const uint4 u = tile[4u * p + qg[g]];
                        const half2 d2 = reinterpret_cast<device const half2*>(tile + 16)[p];
                        const uint s_idx = sg_k[g];
                        const uint word = (s_idx == 0u) ? u.x : ((s_idx == 1u) ? u.y : ((s_idx == 2u) ? u.z : u.w));
                        const half d = (s_idx < 2u) ? d2.x : d2.y;
                        w4 = half4(as_type<char4>(word)) * d;
                    }
                    rw[g * 4] = w4.x; rw[g * 4 + 1] = w4.y; rw[g * 4 + 2] = w4.z; rw[g * 4 + 3] = w4.w;
                }
                const int kk = p_abs << 6;
                auto mA_k = tX.slice(kk, r0);
                op.run(mA_k, rw, acc0);
            }
        }
    }
    if (!handled_fast) {
        for (int k0 = k_start; k0 < k_end; k0 += 64) {
            for (uint16_t i = 0; i < rw_cap; ++i) {
                if (rw.is_valid_element(i)) {
                    const auto ix = rw.get_multidimensional_index(i);
                    const int n_col = n0 + int(ix[1]);
                    half val = 0.0h;
                    if (n_col < a.n) {
                        const int k_abs = k0 + int(ix[0]);
                        const int blk = k_abs >> 5;
                        const int sb = blk >> 3;
                        const uint p = uint(blk & 7) >> 1u;
                        const uint odd = uint(blk) & 1u;
                        const uint hi16 = uint(k_abs >> 4) & 1u;
                        const uint q = uint(k_abs & 15) >> 2u;
                        const uint bi = uint(k_abs & 3);
                        device const uint4* tile = reinterpret_cast<device const uint4*>(
                            w_base + ulong(n_col) * a.row_bytes + ulong(sb) * 272ul);
                        const uint4 u = tile[4u * p + q];
                        const uint word = odd ? (hi16 ? u.w : u.z) : (hi16 ? u.y : u.x);
                        const char4 c4 = as_type<char4>(word);
                        const half d = reinterpret_cast<device const half*>(tile + 16)[blk & 7];
                        val = half(c4[bi]) * d;
                    }
                    rw[i] = val;
                }
            }
            auto mA_k = tX.slice(k0, r0);
            op.run(mA_k, rw, acc0);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(red[sg], dextents<int32_t, 2>(TN, TM));
    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tid = int(sg) * 32 + int(lane);
    const int tot = r_cnt0 * TN;
    for (int idx = tid; idx < tot; idx += K_SG * 32) {
        const int r = idx >> 4;
        const int f = idx & 15;
        if (n0 + f < a.n) {
            const float s = ((red[0][idx] + red[1][idx]) + (red[2][idx] + red[3][idx])) +
                            ((red[4][idx] + red[5][idx]) + (red[6][idx] + red[7][idx]));
            a.y[ulong(r0 + r) * ulong(a.n) + ulong(n0 + f)] = s;
        }
    }
}

#undef A10_1P_Q8K8_TK64_PIPE

// =================================================================================================
// 2B: Lossless 1-Pass K_SG=8 Small-N BF16 & F32 Router / Indexer Kernels
// =================================================================================================
template <int TM, int TN>
kernel void poly_a10_1pass_bf16_ksg8_t(constant A10OnePassSmallNArgs& a [[buffer(0)]],
                                       uint3 tg [[threadgroup_position_in_grid]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int K_SG = 8;
    const int n0 = int(tg.x) * TN;
    const int r0 = int(tg.y) * TM;
    if (r0 >= a.m || n0 >= a.n) return;

    alignas(16) threadgroup float red[K_SG][TM * TN];
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(
        a.x_h, dextents<int32_t, 2>(a.k, a.m));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device bfloat*>(static_cast<device const bfloat*>(a.w)),
        dextents<int32_t, 2>(a.k, a.n));
    constexpr auto desc = matmul2d_descriptor(TM, TN, 256, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto mA0 = tA.slice(0, r0);
    auto mB0 = tB.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB0)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    // Partition K in 256-element blocks so any (k % 256) == 0 is exact without overlap.
    const int n_k256 = a.k >> 8;
    const int b0 = (int(sg) * n_k256) / K_SG;
    const int b1 = ((int(sg) + 1) * n_k256) / K_SG;
    for (int b = b0; b < b1; ++b) {
        const int k0 = b << 8;
        auto mA = tA.slice(k0, r0);
        auto mB = tB.slice(k0, n0);
        op.run(mA, mB, acc);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tid = int(sg) * 32 + int(lane);
    const int tot = min(TM, a.m - r0) * TN;
    for (int idx = tid; idx < tot; idx += K_SG * 32) {
        const int r = idx / TN;
        const int f = idx & (TN - 1);
        if (n0 + f < a.n) {
            const float s = ((red[0][idx] + red[1][idx]) + (red[2][idx] + red[3][idx])) +
                            ((red[4][idx] + red[5][idx]) + (red[6][idx] + red[7][idx]));
            a.y[ulong(r0 + r) * ulong(a.n) + ulong(n0 + f)] = s;
        }
    }
}

template [[host_name("poly_a10_1pass_bf16_16x16_ksg8")]]
kernel decltype(poly_a10_1pass_bf16_ksg8_t<16, 16>) poly_a10_1pass_bf16_ksg8_t<16, 16>;
template [[host_name("poly_a10_1pass_bf16_16x32_ksg8")]]
kernel decltype(poly_a10_1pass_bf16_ksg8_t<16, 32>) poly_a10_1pass_bf16_ksg8_t<16, 32>;
template [[host_name("poly_a10_1pass_bf16_32x16_ksg8")]]
kernel decltype(poly_a10_1pass_bf16_ksg8_t<32, 16>) poly_a10_1pass_bf16_ksg8_t<32, 16>;

template <int TM>
kernel void poly_a10_1pass_f32rw_ksg8_t(constant A10OnePassSmallNArgs& a [[buffer(0)]],
                                        uint3 tg [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TN = 16;
    constexpr int TK = 64;
    constexpr int K_SG = 8;
    const int n0 = int(tg.x) * TN;
    const int r0 = int(tg.y) * TM;
    if (r0 >= a.m || n0 >= a.n) return;
    const int r_cnt0 = min(TM, a.m - r0);

    alignas(16) threadgroup float red[K_SG][TM * TN];
    device const float* w_f32 = static_cast<device const float*>(a.w);
    device half* x_h = a.x_h;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(x_h, dextents<int32_t, 2>(a.k, a.m));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_ref = tX.slice(0, r0);
    auto acc = A10_1P_MK_ACC(op, mA_ref, rw);
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const int n_k64 = a.k >> 6;
    const int k_start = ((int(sg) * n_k64) / K_SG) << 6;
    const int k_end = (((int(sg) + 1) * n_k64) / K_SG) << 6;

    const uint16_t rw_cap = rw.get_capacity();
    bool all_k4 = (rw_cap == 32);
    if (all_k4) {
        for (uint16_t g = 0; g < 8 && all_k4; ++g) {
            const auto b = rw.get_multidimensional_index(uint16_t(g * 4));
            all_k4 = ((b[0] & 3) == 0);
            for (uint16_t sub = 1; sub < 4 && all_k4; ++sub) {
                const auto e = rw.get_multidimensional_index(uint16_t(g * 4 + sub));
                all_k4 = (e[0] == b[0] + int(sub)) && (e[1] == b[1]);
            }
        }
    }
    bool lane_m1 = false, lane_m2 = false;
    if (all_k4) {
        const auto i0 = rw.get_multidimensional_index(uint16_t(0));
        const auto i1 = rw.get_multidimensional_index(uint16_t(4));
        const auto i2 = rw.get_multidimensional_index(uint16_t(8));
        const auto i3 = rw.get_multidimensional_index(uint16_t(12));
        const auto i4 = rw.get_multidimensional_index(uint16_t(16));
        const auto i5 = rw.get_multidimensional_index(uint16_t(20));
        const auto i6 = rw.get_multidimensional_index(uint16_t(24));
        const auto i7 = rw.get_multidimensional_index(uint16_t(28));
        lane_m1 = (i0[0] < 16) && (i1[0] < 16) &&
                  (i2[0] == i0[0] + 16 && i2[1] == i0[1]) &&
                  (i4[0] == i0[0] + 32 && i4[1] == i0[1]) &&
                  (i6[0] == i0[0] + 48 && i6[1] == i0[1]) &&
                  (i3[0] == i1[0] + 16 && i3[1] == i1[1]) &&
                  (i5[0] == i1[0] + 32 && i5[1] == i1[1]) &&
                  (i7[0] == i1[0] + 48 && i7[1] == i1[1]);
        lane_m2 = (i0[0] < 16) && (i4[0] < 16) &&
                  (i1[0] == i0[0] + 16 && i1[1] == i0[1]) &&
                  (i2[0] == i0[0] + 32 && i2[1] == i0[1]) &&
                  (i3[0] == i0[0] + 48 && i3[1] == i0[1]) &&
                  (i5[0] == i4[0] + 16 && i5[1] == i4[1]) &&
                  (i6[0] == i4[0] + 32 && i6[1] == i4[1]) &&
                  (i7[0] == i4[0] + 48 && i7[1] == i4[1]);
    }
    const bool is_m1 = simd_all(lane_m1);
    const bool is_m2 = (!is_m1) && simd_all(lane_m2);
    const float4 lo_c = float4(-65504.0f), hi_c = float4(65504.0f);

    if (is_m1 || is_m2) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = is_m1 ? rw.get_multidimensional_index(uint16_t(4))
                               : rw.get_multidimensional_index(uint16_t(16));
        const int ncol0 = n0 + int(ix0[1]);
        const int ncol1 = n0 + int(ix1[1]);
        const int q0 = int(ix0[0]);
        const int q1 = int(ix1[0]);
        const bool v0 = (ncol0 < a.n);
        const bool v1 = (ncol1 < a.n);
        device const float* wr0 = v0 ? (w_f32 + ulong(ncol0) * ulong(a.k)) : w_f32;
        device const float* wr1 = v1 ? (w_f32 + ulong(ncol1) * ulong(a.k)) : w_f32;
        for (int k0 = k_start; k0 < k_end; k0 += 64) {
            half4 w0a = half4(0.0h), w0b = half4(0.0h), w0c = half4(0.0h), w0d = half4(0.0h);
            half4 w1a = half4(0.0h), w1b = half4(0.0h), w1c = half4(0.0h), w1d = half4(0.0h);
            if (v0) {
                w0a = half4(clamp(*reinterpret_cast<device const float4*>(wr0 + k0 + q0),      lo_c, hi_c));
                w0b = half4(clamp(*reinterpret_cast<device const float4*>(wr0 + k0 + q0 + 16), lo_c, hi_c));
                w0c = half4(clamp(*reinterpret_cast<device const float4*>(wr0 + k0 + q0 + 32), lo_c, hi_c));
                w0d = half4(clamp(*reinterpret_cast<device const float4*>(wr0 + k0 + q0 + 48), lo_c, hi_c));
            }
            if (v1) {
                w1a = half4(clamp(*reinterpret_cast<device const float4*>(wr1 + k0 + q1),      lo_c, hi_c));
                w1b = half4(clamp(*reinterpret_cast<device const float4*>(wr1 + k0 + q1 + 16), lo_c, hi_c));
                w1c = half4(clamp(*reinterpret_cast<device const float4*>(wr1 + k0 + q1 + 32), lo_c, hi_c));
                w1d = half4(clamp(*reinterpret_cast<device const float4*>(wr1 + k0 + q1 + 48), lo_c, hi_c));
            }
            if (is_m1) {
                rw[ 0] = w0a.x; rw[ 1] = w0a.y; rw[ 2] = w0a.z; rw[ 3] = w0a.w;
                rw[ 8] = w0b.x; rw[ 9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                rw[16] = w0c.x; rw[17] = w0c.y; rw[18] = w0c.z; rw[19] = w0c.w;
                rw[24] = w0d.x; rw[25] = w0d.y; rw[26] = w0d.z; rw[27] = w0d.w;
                rw[ 4] = w1a.x; rw[ 5] = w1a.y; rw[ 6] = w1a.z; rw[ 7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                rw[20] = w1c.x; rw[21] = w1c.y; rw[22] = w1c.z; rw[23] = w1c.w;
                rw[28] = w1d.x; rw[29] = w1d.y; rw[30] = w1d.z; rw[31] = w1d.w;
            } else {
                rw[ 0] = w0a.x; rw[ 1] = w0a.y; rw[ 2] = w0a.z; rw[ 3] = w0a.w;
                rw[ 4] = w0b.x; rw[ 5] = w0b.y; rw[ 6] = w0b.z; rw[ 7] = w0b.w;
                rw[ 8] = w0c.x; rw[ 9] = w0c.y; rw[10] = w0c.z; rw[11] = w0c.w;
                rw[12] = w0d.x; rw[13] = w0d.y; rw[14] = w0d.z; rw[15] = w0d.w;
                rw[16] = w1a.x; rw[17] = w1a.y; rw[18] = w1a.z; rw[19] = w1a.w;
                rw[20] = w1b.x; rw[21] = w1b.y; rw[22] = w1b.z; rw[23] = w1b.w;
                rw[24] = w1c.x; rw[25] = w1c.y; rw[26] = w1c.z; rw[27] = w1c.w;
                rw[28] = w1d.x; rw[29] = w1d.y; rw[30] = w1d.z; rw[31] = w1d.w;
            }
            auto mA_k = tX.slice(k0, r0);
            op.run(mA_k, rw, acc);
        }
    } else {
        for (int k0 = k_start; k0 < k_end; k0 += 64) {
            for (uint16_t i = 0; i < rw_cap; ++i) {
                if (rw.is_valid_element(i)) {
                    const auto ix = rw.get_multidimensional_index(i);
                    const int nc = n0 + int(ix[1]);
                    rw[i] = (nc < a.n)
                        ? half(clamp(w_f32[ulong(nc) * ulong(a.k) + ulong(k0 + int(ix[0]))], -65504.0f, 65504.0f))
                        : 0.0h;
                }
            }
            auto mA_k = tX.slice(k0, r0);
            op.run(mA_k, rw, acc);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tid = int(sg) * 32 + int(lane);
    const int tot = r_cnt0 * TN;
    for (int idx = tid; idx < tot; idx += K_SG * 32) {
        const int r = idx >> 4;
        const int f = idx & 15;
        if (n0 + f < a.n) {
            const float s = ((red[0][idx] + red[1][idx]) + (red[2][idx] + red[3][idx])) +
                            ((red[4][idx] + red[5][idx]) + (red[6][idx] + red[7][idx]));
            a.y[ulong(r0 + r) * ulong(a.n) + ulong(n0 + f)] = s;
        }
    }
}

template [[host_name("poly_a10_1pass_f32rw_16x16_ksg8")]]
kernel decltype(poly_a10_1pass_f32rw_ksg8_t<16>) poly_a10_1pass_f32rw_ksg8_t<16>;
template [[host_name("poly_a10_1pass_f32rw_32x16_ksg8")]]
kernel decltype(poly_a10_1pass_f32rw_ksg8_t<32>) poly_a10_1pass_f32rw_ksg8_t<32>;

#undef A10_1P_MK_ACC

// =================================================================================================
// 2C: 1-Pass INT8 MPP K-Split TGSM Reduction Kernels (Single + Paired, 0 B Split-K Partials)
// =================================================================================================
template <int TM, int TN>
kernel void poly_a10_1pass_i8_ksg4_t(constant A10OnePassI8Args& a [[buffer(0)]],
                                     uint3 tg [[threadgroup_position_in_grid]],
                                     ushort tid [[thread_index_in_threadgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int K_SG = 4;
    const int r0 = int(tg.y) * TM;
    if (r0 >= a.m) return;
    int j = 0;
    int f0 = int(tg.x) * TN;
    if (a.n_mats > 1) {
        if (tg.x >= a.tile_off[1]) {
            j = 1;
            f0 = int(tg.x - a.tile_off[1]) * TN;
        }
    }
    const int cur_no = int(a.no[j]);
    if (f0 >= cur_no) return;

    const int k_slice = a.k >> 2;
    const int k0 = int(sg) * k_slice;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        static_cast<device int8_t*>(a.x) + ulong(k0),
        dextents<int32_t, 2>(k_slice, a.m), array<int32_t, 2>{1, a.k});
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        static_cast<device int8_t*>(a.w[j]) + ulong(k0),
        dextents<int32_t, 2>(k_slice, cur_no), array<int32_t, 2>{1, a.k});
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroup> op;
    auto mA = tA.slice(0, r0);
    auto mB = tB.slice(0, f0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>, int32_t>();
    op.run(mA, mB, ci);

    alignas(16) threadgroup int32_t sRed[K_SG][TM * TN];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < ci.get_capacity(); ++i) {
        if (ci.is_valid_element(i)) {
            const auto ix = ci.get_multidimensional_index(i);
            sRed[sg][int(ix[1]) * TN + int(ix[0])] = ci[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* As = static_cast<device const float*>(a.xs);
    device const float* Bs = static_cast<device const float*>(a.ws[j]);
    device float* C = static_cast<device float*>(a.y[j]);

    const threadgroup int4* s0 = reinterpret_cast<const threadgroup int4*>(sRed[0]);
    const threadgroup int4* s1 = reinterpret_cast<const threadgroup int4*>(sRed[1]);
    const threadgroup int4* s2 = reinterpret_cast<const threadgroup int4*>(sRed[2]);
    const threadgroup int4* s3 = reinterpret_cast<const threadgroup int4*>(sRed[3]);

    constexpr int kVecs = (TM * TN) >> 2;
    constexpr int kCol4 = TN >> 2;
    for (int it = int(tid); it < kVecs; it += K_SG * 32) {
        const int r = it / kCol4;
        const int c4 = it & (kCol4 - 1);
        const int row = r0 + r;
        const int col = f0 + (c4 << 2);
        if (row < a.m) {
            const int4 sum = (s0[it] + s1[it]) + (s2[it] + s3[it]);
            if (col + 3 < cur_no) {
                *reinterpret_cast<device float4*>(C + ulong(row) * ulong(cur_no) + ulong(col)) =
                    float4(sum) * (As[row] * (*reinterpret_cast<device const float4*>(Bs + col)));
            } else {
                const float as_r = As[row];
                const ulong rbase = ulong(row) * ulong(cur_no);
                for (int e = 0; e < 4 && col + e < cur_no; ++e) {
                    C[rbase + ulong(col + e)] = float(sum[e]) * (as_r * Bs[col + e]);
                }
            }
        }
    }
}

template [[host_name("poly_a10_1pass_i8_32x16_ksg4")]]
kernel decltype(poly_a10_1pass_i8_ksg4_t<32, 16>) poly_a10_1pass_i8_ksg4_t<32, 16>;
template [[host_name("poly_a10_1pass_i8_32x32_ksg4")]]
kernel decltype(poly_a10_1pass_i8_ksg4_t<32, 32>) poly_a10_1pass_i8_ksg4_t<32, 32>;

// 2M-pass x 4K-split INT8 MPP GEMM (TM=64, TN=32, 4 SGs, 16 KiB TGSM reused across 2 M-halves).
kernel void poly_a10_1pass_i8_64x32_ksg4(constant A10OnePassI8Args& a [[buffer(0)]],
                                         uint3 tg [[threadgroup_position_in_grid]],
                                         ushort tid [[thread_index_in_threadgroup]],
                                         ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int r0 = int(tg.y) * 64;
    if (r0 >= a.m) return;
    int j = 0;
    int f0 = int(tg.x) * 32;
    if (a.n_mats > 1) {
        if (tg.x >= a.tile_off[1]) {
            j = 1;
            f0 = int(tg.x - a.tile_off[1]) * 32;
        }
    }
    const int cur_no = int(a.no[j]);
    if (f0 >= cur_no) return;

    const int k_slice = a.k >> 2;
    const int k0 = int(sg) * k_slice;
    const bool has_m1 = (r0 + 32 < a.m);

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        static_cast<device int8_t*>(a.x) + ulong(k0),
        dextents<int32_t, 2>(k_slice, a.m), array<int32_t, 2>{1, a.k});
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        static_cast<device int8_t*>(a.w[j]) + ulong(k0),
        dextents<int32_t, 2>(k_slice, cur_no), array<int32_t, 2>{1, a.k});
    constexpr auto desc = matmul2d_descriptor(32, 32, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroup> op;
    auto mA0 = tA.slice(0, r0);
    auto mB = tB.slice(0, f0);
    auto ci0 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>, int32_t>();
    auto ci1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>, int32_t>();
    op.run(mA0, mB, ci0);
    if (has_m1) {
        auto mA1 = tA.slice(0, r0 + 32);
        op.run(mA1, mB, ci1);
    }

    alignas(16) threadgroup int32_t sRed[4][32 * 32];
    const threadgroup int4* s0 = reinterpret_cast<const threadgroup int4*>(sRed[0]);
    const threadgroup int4* s1 = reinterpret_cast<const threadgroup int4*>(sRed[1]);
    const threadgroup int4* s2 = reinterpret_cast<const threadgroup int4*>(sRed[2]);
    const threadgroup int4* s3 = reinterpret_cast<const threadgroup int4*>(sRed[3]);
    device const float* As = static_cast<device const float*>(a.xs);
    device const float* Bs = static_cast<device const float*>(a.ws[j]);
    device float* C = static_cast<device float*>(a.y[j]);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < ci0.get_capacity(); ++i) {
        if (ci0.is_valid_element(i)) {
            const auto ix = ci0.get_multidimensional_index(i);
            sRed[sg][int(ix[1]) * 32 + int(ix[0])] = ci0[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int it = int(tid); it < 256; it += 128) {
        const int r = it >> 3;
        const int c4 = it & 7;
        const int row = r0 + r;
        const int col = f0 + (c4 << 2);
        if (row < a.m) {
            const int4 sum = (s0[it] + s1[it]) + (s2[it] + s3[it]);
            if (col + 3 < cur_no) {
                *reinterpret_cast<device float4*>(C + ulong(row) * ulong(cur_no) + ulong(col)) =
                    float4(sum) * (As[row] * (*reinterpret_cast<device const float4*>(Bs + col)));
            } else {
                const float as_r = As[row];
                const ulong rbase = ulong(row) * ulong(cur_no);
                for (int e = 0; e < 4 && col + e < cur_no; ++e) {
                    C[rbase + ulong(col + e)] = float(sum[e]) * (as_r * Bs[col + e]);
                }
            }
        }
    }
    if (has_m1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < ci1.get_capacity(); ++i) {
            if (ci1.is_valid_element(i)) {
                const auto ix = ci1.get_multidimensional_index(i);
                sRed[sg][int(ix[1]) * 32 + int(ix[0])] = ci1[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int it = int(tid); it < 256; it += 128) {
            const int r = it >> 3;
            const int c4 = it & 7;
            const int row = r0 + 32 + r;
            const int col = f0 + (c4 << 2);
            if (row < a.m) {
                const int4 sum = (s0[it] + s1[it]) + (s2[it] + s3[it]);
                if (col + 3 < cur_no) {
                    *reinterpret_cast<device float4*>(C + ulong(row) * ulong(cur_no) + ulong(col)) =
                        float4(sum) * (As[row] * (*reinterpret_cast<device const float4*>(Bs + col)));
                } else {
                    const float as_r = As[row];
                    const ulong rbase = ulong(row) * ulong(cur_no);
                    for (int e = 0; e < 4 && col + e < cur_no; ++e) {
                        C[rbase + ulong(col + e)] = float(sum[e]) * (as_r * Bs[col + e]);
                    }
                }
            }
        }
    }
}

// 2M x 2K-split INT8 MPP GEMM (TM=64, TN=32, 4 SGs, 16 KiB TGSM, TG-uniform pre-store barrier).
kernel void poly_a10_1pass_i8_64x32_ksg2(constant A10OnePassI8Args& a [[buffer(0)]],
                                         uint3 tg [[threadgroup_position_in_grid]],
                                         ushort tid [[thread_index_in_threadgroup]],
                                         ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int r0 = int(tg.y) * 64;
    if (r0 >= a.m) return;
    int j = 0;
    int f0 = int(tg.x) * 32;
    if (a.n_mats > 1) {
        if (tg.x >= a.tile_off[1]) {
            j = 1;
            f0 = int(tg.x - a.tile_off[1]) * 32;
        }
    }
    const int cur_no = int(a.no[j]);
    if (f0 >= cur_no) return;

    const int sgm = int(sg) >> 1;
    const int sgk = int(sg) & 1;
    const int r_sg = r0 + sgm * 32;
    const int kh = a.k >> 1;
    const int k0 = sgk * kh;

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        static_cast<device int8_t*>(a.x) + ulong(k0),
        dextents<int32_t, 2>(kh, a.m), array<int32_t, 2>{1, a.k});
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        static_cast<device int8_t*>(a.w[j]) + ulong(k0),
        dextents<int32_t, 2>(kh, cur_no), array<int32_t, 2>{1, a.k});
    constexpr auto desc = matmul2d_descriptor(32, 32, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroup> op;
    auto mA = tA.slice(0, min(r_sg, a.m - 1));
    auto mB = tB.slice(0, f0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>, int32_t>();
    if (r_sg < a.m) {
        auto mA_sg = tA.slice(0, r_sg);
        op.run(mA_sg, mB, ci);
    }

    alignas(16) threadgroup int32_t sRed[4][32 * 32];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r_sg < a.m) {
        for (uint16_t i = 0; i < ci.get_capacity(); ++i) {
            if (ci.is_valid_element(i)) {
                const auto ix = ci.get_multidimensional_index(i);
                sRed[sg][int(ix[1]) * 32 + int(ix[0])] = ci[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* As = static_cast<device const float*>(a.xs);
    device const float* Bs = static_cast<device const float*>(a.ws[j]);
    device float* C = static_cast<device float*>(a.y[j]);
    for (int it = int(tid); it < 512; it += 128) {
        const int rl = it >> 3;
        const int c4 = it & 7;
        const int mh = rl >> 5;
        const int idx4 = ((rl & 31) << 3) | c4;
        const int row = r0 + rl;
        const int col = f0 + (c4 << 2);
        if (row < a.m) {
            const threadgroup int4* a4 = reinterpret_cast<const threadgroup int4*>(sRed[mh * 2]);
            const threadgroup int4* b4 = reinterpret_cast<const threadgroup int4*>(sRed[mh * 2 + 1]);
            const int4 sum = a4[idx4] + b4[idx4];
            if (col + 3 < cur_no) {
                *reinterpret_cast<device float4*>(C + ulong(row) * ulong(cur_no) + ulong(col)) =
                    float4(sum) * (As[row] * (*reinterpret_cast<device const float4*>(Bs + col)));
            } else {
                const float as_r = As[row];
                const ulong rbase = ulong(row) * ulong(cur_no);
                for (int e = 0; e < 4 && col + e < cur_no; ++e) {
                    C[rbase + ulong(col + e)] = float(sum[e]) * (as_r * Bs[col + e]);
                }
            }
        }
    }
}
