// metal/src/poly/q8k8_gu_swiglu_a10.metal - Apple10 Metal 4 fused TileQ8_0_K8 Gate+Up+SwiGLU -> FP16.
//   - poly_a10_q8k8_gu_swiglu_f16_16x16_k8: rows in [4, 32], 1-pass K_SG=8 matmul2d<16,16,64>
//     reusing 1 right-hand cooperative tensor across w_gate and w_up with 8 KiB TGSM epilogue.
//   - poly_a10_q8k8_gu_swiglu_simt_f16_r{1,2,3}: rows in [1, 3], K_SG=4 1-row/TG SIMT kernel
//     reading x_h once across both w_gate and w_up and emitting clamped SwiGLU FP16 directly.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct A10Q8K8GuSwigluArgs {
    device const void* w_gate;
    device const void* w_up;
    device half* x_h;
    device half* dst_h;
    ulong row_bytes;
    int m;
    int n;
    int k;
    float clamp_limit;
    int has_clamp;
    int pad1;
};
static_assert(sizeof(A10Q8K8GuSwigluArgs) == 64, "A10Q8K8GuSwigluArgs ABI");

static inline half q8k8_swiglu_eval_half(float gv, float uv, float clamp_limit, int has_clamp) {
    if (has_clamp != 0) {
        gv = min(gv, clamp_limit);
        uv = clamp(uv, -clamp_limit, clamp_limit);
    }
    const float sv = (gv / (1.0f + exp(-gv))) * uv;
    return half(clamp(sv, -65504.0f, 65504.0f));
}

#define Q8K8_GU_MK_ACC(OP, MA_REF, RW) \
    (OP).template get_destination_cooperative_tensor< \
        __tensor_ops_detail::__remove_addrspace_t<decltype((MA_REF))>, \
        __tensor_ops_detail::__remove_addrspace_t<decltype((RW))>, float>()

#define Q8K8_GU_UNPACK_RW(U0, U1, D0, D1, MODE_A) \
    { \
        const half4 w0a = half4(as_type<char4>((U0).x)) * (D0).x; \
        const half4 w0b = half4(as_type<char4>((U0).y)) * (D0).x; \
        const half4 w0c = half4(as_type<char4>((U0).z)) * (D0).y; \
        const half4 w0d = half4(as_type<char4>((U0).w)) * (D0).y; \
        const half4 w1a = half4(as_type<char4>((U1).x)) * (D1).x; \
        const half4 w1b = half4(as_type<char4>((U1).y)) * (D1).x; \
        const half4 w1c = half4(as_type<char4>((U1).z)) * (D1).y; \
        const half4 w1d = half4(as_type<char4>((U1).w)) * (D1).y; \
        if constexpr ((MODE_A)) { \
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
    }

#define Q8K8_GU_TK64_PIPE(FAST_FULL, MODE_A) \
    { \
        constexpr bool kFast = (FAST_FULL); \
        constexpr bool kModeA = (MODE_A); \
        if (p_start < p_end) { \
            const int sb0 = p_start >> 2; \
            const uint p0 = uint(p_start & 3); \
            device const uint4* tg0 = reinterpret_cast<device const uint4*>(wg_row0 + ulong(sb0) * 272ul); \
            device const uint4* tg1 = reinterpret_cast<device const uint4*>(wg_row1 + ulong(sb0) * 272ul); \
            uint4 u0g = uint4(0u), u1g = uint4(0u); \
            half2 d0g = half2(0.0h), d1g = half2(0.0h); \
            if constexpr (kFast) { \
                u0g = tg0[4u * p0 + q0]; u1g = tg1[4u * p0 + q1]; \
                d0g = reinterpret_cast<device const half2*>(tg0 + 16)[p0]; \
                d1g = reinterpret_cast<device const half2*>(tg1 + 16)[p0]; \
            } else { \
                if (v0) { u0g = tg0[4u * p0 + q0]; d0g = reinterpret_cast<device const half2*>(tg0 + 16)[p0]; } \
                if (v1) { u1g = tg1[4u * p0 + q1]; d1g = reinterpret_cast<device const half2*>(tg1 + 16)[p0]; } \
            } \
            for (int p_abs = p_start; p_abs < p_end; ++p_abs) { \
                const int sb = p_abs >> 2; \
                const uint pc = uint(p_abs & 3); \
                device const uint4* tu0 = reinterpret_cast<device const uint4*>(wu_row0 + ulong(sb) * 272ul); \
                device const uint4* tu1 = reinterpret_cast<device const uint4*>(wu_row1 + ulong(sb) * 272ul); \
                uint4 u0u = uint4(0u), u1u = uint4(0u); \
                half2 d0u = half2(0.0h), d1u = half2(0.0h); \
                if constexpr (kFast) { \
                    u0u = tu0[4u * pc + q0]; u1u = tu1[4u * pc + q1]; \
                    d0u = reinterpret_cast<device const half2*>(tu0 + 16)[pc]; \
                    d1u = reinterpret_cast<device const half2*>(tu1 + 16)[pc]; \
                } else { \
                    if (v0) { u0u = tu0[4u * pc + q0]; d0u = reinterpret_cast<device const half2*>(tu0 + 16)[pc]; } \
                    if (v1) { u1u = tu1[4u * pc + q1]; d1u = reinterpret_cast<device const half2*>(tu1 + 16)[pc]; } \
                } \
                const int kk = p_abs << 6; \
                auto mA_k = tX.slice(kk, r0); \
                Q8K8_GU_UNPACK_RW(u0g, u1g, d0g, d1g, kModeA) \
                op.run(mA_k, rw, acc_g); \
                const int p_nxt = p_abs + 1; \
                if (p_nxt < p_end) { \
                    const int sb_n = p_nxt >> 2; \
                    const uint pn = uint(p_nxt & 3); \
                    device const uint4* tg0_n = reinterpret_cast<device const uint4*>(wg_row0 + ulong(sb_n) * 272ul); \
                    device const uint4* tg1_n = reinterpret_cast<device const uint4*>(wg_row1 + ulong(sb_n) * 272ul); \
                    if constexpr (kFast) { \
                        u0g = tg0_n[4u * pn + q0]; u1g = tg1_n[4u * pn + q1]; \
                        d0g = reinterpret_cast<device const half2*>(tg0_n + 16)[pn]; \
                        d1g = reinterpret_cast<device const half2*>(tg1_n + 16)[pn]; \
                    } else { \
                        u0g = uint4(0u); u1g = uint4(0u); d0g = half2(0.0h); d1g = half2(0.0h); \
                        if (v0) { u0g = tg0_n[4u * pn + q0]; d0g = reinterpret_cast<device const half2*>(tg0_n + 16)[pn]; } \
                        if (v1) { u1g = tg1_n[4u * pn + q1]; d1g = reinterpret_cast<device const half2*>(tg1_n + 16)[pn]; } \
                    } \
                } \
                Q8K8_GU_UNPACK_RW(u0u, u1u, d0u, d1u, kModeA) \
                op.run(mA_k, rw, acc_u); \
            } \
        } \
    }

// ---- Kernel 1: 1-Pass K_SG=8 Matmul2D<16,16,64> Fused Gate+Up+SwiGLU -> FP16 (rows in [4, 32]) ----
// Grid: {ceil(n / 16), ceil(m / 16), 1}, Threads: 256 (8 SGs).
kernel void poly_a10_q8k8_gu_swiglu_f16_16x16_k8(constant A10Q8K8GuSwigluArgs& a [[buffer(0)]],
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

    alignas(16) threadgroup float red[K_SG][TM * TN];  // 8 KiB TGSM reused across acc_g then acc_u
    const int n_k64 = a.k >> 6;
    const int p_start = (int(sg) * n_k64) / K_SG;
    const int p_end = ((int(sg) + 1) * n_k64) / K_SG;
    const int k_start = p_start << 6;
    const int k_end = p_end << 6;

    device const uchar* wg_base = static_cast<device const uchar*>(a.w_gate);
    device const uchar* wu_base = static_cast<device const uchar*>(a.w_up);

    constexpr auto desc = matmul2d_descriptor(TM, TN, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(a.x_h, dextents<int32_t, 2>(a.k, a.m));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_ref = tX.slice(0, r0);
    auto acc_g = Q8K8_GU_MK_ACC(op, mA_ref, rw);
    auto acc_u = Q8K8_GU_MK_ACC(op, mA_ref, rw);
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            acc_g[i] = 0.0f;
            acc_u[i] = 0.0f;
        }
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
            device const uchar* wg_row0 = v0 ? (wg_base + ulong(ncol0) * a.row_bytes) : wg_base;
            device const uchar* wg_row1 = v1 ? (wg_base + ulong(ncol1) * a.row_bytes) : wg_base;
            device const uchar* wu_row0 = v0 ? (wu_base + ulong(ncol0) * a.row_bytes) : wu_base;
            device const uchar* wu_row1 = v1 ? (wu_base + ulong(ncol1) * a.row_bytes) : wu_base;
            if (is_m1) {
                if (full_n && full_m) { Q8K8_GU_TK64_PIPE(true,  true) }
                else                  { Q8K8_GU_TK64_PIPE(false, true) }
            } else {
                if (full_n && full_m) { Q8K8_GU_TK64_PIPE(true,  false) }
                else                  { Q8K8_GU_TK64_PIPE(false, false) }
            }
        } else if (is_m3) {
            handled_fast = true;
            device const uchar* wgr[8];
            device const uchar* wur[8];
            uint qg[8];
            uint sg_k[8];
            bool vg[8];
            for (uint16_t g = 0; g < 8; ++g) {
                const auto ix = rw.get_multidimensional_index(uint16_t(g * 4));
                const int nc = n0 + int(ix[1]);
                vg[g] = full_n || (nc < a.n);
                wgr[g] = vg[g] ? (wg_base + ulong(nc) * a.row_bytes) : wg_base;
                wur[g] = vg[g] ? (wu_base + ulong(nc) * a.row_bytes) : wu_base;
                qg[g] = uint(ix[0] & 15) >> 2u;
                sg_k[g] = uint(ix[0] >> 4) & 3u;
            }
            for (int p_abs = p_start; p_abs < p_end; ++p_abs) {
                const ulong sb_off = ulong(p_abs >> 2) * 272ul;
                const uint p = uint(p_abs & 3);
                const int kk = p_abs << 6;
                auto mA_k = tX.slice(kk, r0);
                for (uint16_t g = 0; g < 8; ++g) {
                    half4 w4 = half4(0.0h);
                    if (vg[g]) {
                        device const uint4* tile = reinterpret_cast<device const uint4*>(wgr[g] + sb_off);
                        const uint4 u = tile[4u * p + qg[g]];
                        const half2 d2 = reinterpret_cast<device const half2*>(tile + 16)[p];
                        const uint s_idx = sg_k[g];
                        const uint word = (s_idx == 0u) ? u.x : ((s_idx == 1u) ? u.y : ((s_idx == 2u) ? u.z : u.w));
                        const half d = (s_idx < 2u) ? d2.x : d2.y;
                        w4 = half4(as_type<char4>(word)) * d;
                    }
                    rw[g * 4] = w4.x; rw[g * 4 + 1] = w4.y; rw[g * 4 + 2] = w4.z; rw[g * 4 + 3] = w4.w;
                }
                op.run(mA_k, rw, acc_g);
                for (uint16_t g = 0; g < 8; ++g) {
                    half4 w4 = half4(0.0h);
                    if (vg[g]) {
                        device const uint4* tile = reinterpret_cast<device const uint4*>(wur[g] + sb_off);
                        const uint4 u = tile[4u * p + qg[g]];
                        const half2 d2 = reinterpret_cast<device const half2*>(tile + 16)[p];
                        const uint s_idx = sg_k[g];
                        const uint word = (s_idx == 0u) ? u.x : ((s_idx == 1u) ? u.y : ((s_idx == 2u) ? u.z : u.w));
                        const half d = (s_idx < 2u) ? d2.x : d2.y;
                        w4 = half4(as_type<char4>(word)) * d;
                    }
                    rw[g * 4] = w4.x; rw[g * 4 + 1] = w4.y; rw[g * 4 + 2] = w4.z; rw[g * 4 + 3] = w4.w;
                }
                op.run(mA_k, rw, acc_u);
            }
        }
    }
    if (!handled_fast) {
        for (int k0 = k_start; k0 < k_end; k0 += 64) {
            auto mA_k = tX.slice(k0, r0);
            for (int pass = 0; pass < 2; ++pass) {
                device const uchar* wb = (pass == 0) ? wg_base : wu_base;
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
                                wb + ulong(n_col) * a.row_bytes + ulong(sb) * 272ul);
                            const uint4 u = tile[4u * p + q];
                            const uint word = odd ? (hi16 ? u.w : u.z) : (hi16 ? u.y : u.x);
                            const char4 c4 = as_type<char4>(word);
                            const half d = reinterpret_cast<device const half*>(tile + 16)[blk & 7];
                            val = half(c4[bi]) * d;
                        }
                        rw[i] = val;
                    }
                }
                if (pass == 0) op.run(mA_k, rw, acc_g);
                else op.run(mA_k, rw, acc_u);
            }
        }
    }

    // 2-stage 8 KiB TGSM epilogue: 256 threads == 16x16 tile (1 element per thread).
    const int tid = int(sg) * 32 + int(lane);
    const int r = tid >> 4;
    const int f = tid & 15;
    const bool valid = (r < r_cnt0) && (n0 + f < a.n);

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(red[sg], dextents<int32_t, 2>(TN, TM));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc_g.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gv = valid
        ? (((red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid])) +
           ((red[4][tid] + red[5][tid]) + (red[6][tid] + red[7][tid])))
        : 0.0f;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc_u.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid) {
        const float uv = ((red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid])) +
                         ((red[4][tid] + red[5][tid]) + (red[6][tid] + red[7][tid]));
        a.dst_h[ulong(r0 + r) * ulong(a.n) + ulong(n0 + f)] =
            q8k8_swiglu_eval_half(gv, uv, a.clamp_limit, a.has_clamp);
    }
}

#undef Q8K8_GU_TK64_PIPE
#undef Q8K8_GU_UNPACK_RW
#undef Q8K8_GU_MK_ACC

// ---- Kernel 2: High-Occupancy K_SG=4 SIMT Fused Gate+Up+SwiGLU -> FP16 (rows in [1, 3]) ----
// Grid: {n, 1, 1}, Threads: 128 (4 SGs split-K across TileQ8_0_K8 superblocks, 1 output dim per TG).
// Reads x_h once across both w_gate and w_up and writes clamped SwiGLU FP16 directly to dst_h.
template <int R>
kernel void poly_a10_q8k8_gu_swiglu_simt_f16_t(constant A10Q8K8GuSwigluArgs& a [[buffer(0)]],
                                               uint3 tg [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]]) {
    const int o = int(tg.x);
    if (o >= a.n) return;

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint ix = lane >> 4u;
    const uint ltid = lane & 15u;
    const uint p = ltid >> 2u;
    const uint q = ltid & 3u;

    const int nsb = a.k >> 8;
    device const uchar* wg_row = static_cast<device const uchar*>(a.w_gate) + ulong(o) * a.row_bytes;
    device const uchar* wu_row = static_cast<device const uchar*>(a.w_up) + ulong(o) * a.row_bytes;

    float acc_g[R];
    float acc_u[R];
#pragma clang loop unroll(full)
    for (int t = 0; t < R; ++t) {
        acc_g[t] = 0.0f;
        acc_u[t] = 0.0f;
    }

    for (int sb = int(sg * 2u + ix); sb < nsb; sb += 8) {
        device const uint4* tg_tile = reinterpret_cast<device const uint4*>(wg_row + ulong(sb) * 272ul);
        device const uint4* tu_tile = reinterpret_cast<device const uint4*>(wu_row + ulong(sb) * 272ul);
        const uint4 vg = tg_tile[ltid];
        const uint4 vu = tu_tile[ltid];
        device const half* dg8 = reinterpret_cast<device const half*>(tg_tile + 16);
        device const half* du8 = reinterpret_cast<device const half*>(tu_tile + 16);
        const float dg0 = float(dg8[2u * p]);
        const float dg1 = float(dg8[2u * p + 1u]);
        const float du0 = float(du8[2u * p]);
        const float du1 = float(du8[2u * p + 1u]);

        // Keep packed uint4 weights in registers (8 uints vs 32 floats) to cut register pressure 2x
        // and double warp occupancy while preserving exact FP32 accumulation without FP16 overflow.
        const ulong k0 = ulong(sb * 256) + ulong(2u * p) * 32ul + ulong(4u * q);
#pragma clang loop unroll(full)
        for (int t = 0; t < R; ++t) {
            if (t >= a.m) break;
            device const half* xr = a.x_h + ulong(t) * ulong(a.k) + k0;
            const float4 x0a = float4(*reinterpret_cast<device const half4*>(xr));
            const float4 x0b = float4(*reinterpret_cast<device const half4*>(xr + 16));
            const float4 x1a = float4(*reinterpret_cast<device const half4*>(xr + 32));
            const float4 x1b = float4(*reinterpret_cast<device const half4*>(xr + 48));
            const float g0 = dot(float4(as_type<char4>(vg.x)), x0a) + dot(float4(as_type<char4>(vg.y)), x0b);
            const float g1 = dot(float4(as_type<char4>(vg.z)), x1a) + dot(float4(as_type<char4>(vg.w)), x1b);
            const float u0 = dot(float4(as_type<char4>(vu.x)), x0a) + dot(float4(as_type<char4>(vu.y)), x0b);
            const float u1 = dot(float4(as_type<char4>(vu.z)), x1a) + dot(float4(as_type<char4>(vu.w)), x1b);
            acc_g[t] = fma(dg0, g0, fma(dg1, g1, acc_g[t]));
            acc_u[t] = fma(du0, u0, fma(du1, u1, acc_u[t]));
        }
    }

    threadgroup float red_g[4][R];
    threadgroup float red_u[4][R];
#pragma clang loop unroll(full)
    for (int t = 0; t < R; ++t) {
        if (t >= a.m) break;
        const float sg_g = simd_sum(acc_g[t]);
        const float sg_u = simd_sum(acc_u[t]);
        if (lane == 0u) {
            red_g[sg][t] = sg_g;
            red_u[sg][t] = sg_u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < a.m) {
        const float gv = (red_g[0][tid] + red_g[1][tid]) + (red_g[2][tid] + red_g[3][tid]);
        const float uv = (red_u[0][tid] + red_u[1][tid]) + (red_u[2][tid] + red_u[3][tid]);
        a.dst_h[ulong(tid) * ulong(a.n) + ulong(o)] =
            q8k8_swiglu_eval_half(gv, uv, a.clamp_limit, a.has_clamp);
    }
}

template [[host_name("poly_a10_q8k8_gu_swiglu_simt_f16_r1")]]
kernel decltype(poly_a10_q8k8_gu_swiglu_simt_f16_t<1>) poly_a10_q8k8_gu_swiglu_simt_f16_t<1>;
template [[host_name("poly_a10_q8k8_gu_swiglu_simt_f16_r2")]]
kernel decltype(poly_a10_q8k8_gu_swiglu_simt_f16_t<2>) poly_a10_q8k8_gu_swiglu_simt_f16_t<2>;
template [[host_name("poly_a10_q8k8_gu_swiglu_simt_f16_r3")]]
kernel decltype(poly_a10_q8k8_gu_swiglu_simt_f16_t<3>) poly_a10_q8k8_gu_swiglu_simt_f16_t<3>;
