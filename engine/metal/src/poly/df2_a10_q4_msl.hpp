// metal/src/poly/df2_a10_q4_msl.hpp - Embedded Apple10 Metal 4 COOP_K4 matmul2d<16, TN, 32>
// MSL source for Planar Q4_0 DFlash2 GEMMs and wide-M (32/64-row) context/batch Q4_0 GEMMs.
//
// Compiled lazily into library "poly_dflash2_a10_q4" ONLY when df2_a10_q4 is enabled on
// Apple10 + optimize, so Q8_0 drafters and non-Apple10 GPUs pay zero extra JIT cost.
#pragma once

namespace strata::poly::metal_detail {

inline constexpr const char kDf2A10Q4MslSource[] = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Df2A10Args {
    device void* x_h;
    device void* w_q[3];
    device void* w_d[3];
    device void* y[3];
    coherent(device) device float* part_sk;
    device atomic_uint* tile_arrive;
    uint no[4];
    uint tile_off[4];
    int ni;
    int ncols;
    int n_mats;
    int sk;
};
static_assert(sizeof(Df2A10Args) == 144, "Df2A10Args size mismatch");

static inline half df2_a10_decode_w4_scalar(device const uchar* w_q, device const half* w_d,
                                            int ni, int n_col, int k) {
    const half d = w_d[ulong(n_col) * ulong(ni >> 5) + ulong(k >> 5)];
    const int j = k & 31;
    const uchar b = w_q[ulong(n_col) * ulong(ni >> 1) + ulong(k >> 5) * 16ul + ulong(j & 15)];
    const uint q = (j >= 16) ? (uint(b) >> 4u) : (uint(b) & 0xFu);
    return (half(q) - 8.0h) * d;
}

template <int TN, int K_SG, bool SINGLE_SK>
kernel void df2_a10_q4_coop(constant Df2A10Args& a [[buffer(0)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TK = 32;

    int j = 0;
    int n0 = int(tg.x) * TN;
    if (a.n_mats > 1) {
        for (; j + 1 < a.n_mats && tg.x >= a.tile_off[j + 1]; ++j) {}
        n0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (n0 >= cur_no) return;

    threadgroup float red[K_SG][TM * TN];

    const int split_id = int(tg.y) * K_SG + int(sg);
    const int total_splits = a.sk * K_SG;
    const int n_blks = a.ni >> 5;
    const int k_start = ((split_id * n_blks) / total_splits) * TK;
    const int k_end = (((split_id + 1) * n_blks) / total_splits) * TK;

    device const uchar* w_q = static_cast<device const uchar*>(a.w_q[j]);
    device const half*  w_d = static_cast<device const half*>(a.w_d[j]);

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        static_cast<device half*>(a.x_h), dextents<int32_t, 2>(a.ni, a.ncols));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint16_t cap = rw.get_capacity();
    const uint16_t half_cap = cap / 2;
    bool my_k4 = (cap == uint16_t(TN));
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
        const ulong half_ni = ulong(a.ni >> 1);
        const ulong nb_u = ulong(n_blks);
        const ulong b0 = ulong(k_start >> 5);
        const ulong q_off0 = ulong(k_start >> 1);

        if constexpr (TN == 16) {
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
            const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
            const int ncol0 = n0 + int(ix0[1]), l0 = int(ix0[0]);
            const int ncol1 = n0 + int(ix1[1]), l1 = int(ix1[0]);
            const bool v0 = (ncol0 < cur_no);
            const bool v1 = (ncol1 < cur_no);
            device const uchar* wq0 = (v0 ? (w_q + ulong(ncol0) * half_ni) : w_q) + q_off0 + ulong(l0);
            device const uchar* wq1 = (v1 ? (w_q + ulong(ncol1) * half_ni) : w_q) + q_off0 + ulong(l1);
            device const half*  wd0 = (v0 ? (w_d + ulong(ncol0) * nb_u) : w_d) + b0;
            device const half*  wd1 = (v1 ? (w_d + ulong(ncol1) * nb_u) : w_d) + b0;

            for (int k0 = k_start; k0 < k_end; k0 += TK) {
                half4 w0a = half4(0.0h), w0b = half4(0.0h);
                half4 w1a = half4(0.0h), w1b = half4(0.0h);
                if (v0) {
                    const half d = *wd0;
                    const uchar4 p = *reinterpret_cast<device const uchar4*>(wq0);
                    w0a = (half4(p & uchar4(0x0Fu)) - half4(8.0h)) * d;
                    w0b = (half4(p >> uchar4(4u))   - half4(8.0h)) * d;
                }
                if (v1) {
                    const half d = *wd1;
                    const uchar4 p = *reinterpret_cast<device const uchar4*>(wq1);
                    w1a = (half4(p & uchar4(0x0Fu)) - half4(8.0h)) * d;
                    w1b = (half4(p >> uchar4(4u))   - half4(8.0h)) * d;
                }
                rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                auto mA = tX.slice(k0, 0);
                op.run(mA, rw, acc);
                wq0 += 16ul;
                wq1 += 16ul;
                ++wd0;
                ++wd1;
            }
        } else {
            // TN == 32: hoist all 4 columns/lane for wide projections (total_rows >= 10240).
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
            const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
            const auto ix2 = rw.get_multidimensional_index(uint16_t(8));
            const auto ix3 = rw.get_multidimensional_index(uint16_t(12));
            const int ncol0 = n0 + int(ix0[1]), l0 = int(ix0[0]);
            const int ncol1 = n0 + int(ix1[1]), l1 = int(ix1[0]);
            const int ncol2 = n0 + int(ix2[1]), l2 = int(ix2[0]);
            const int ncol3 = n0 + int(ix3[1]), l3 = int(ix3[0]);
            const bool v0 = (ncol0 < cur_no);
            const bool v1 = (ncol1 < cur_no);
            const bool v2 = (ncol2 < cur_no);
            const bool v3 = (ncol3 < cur_no);
            device const uchar* wq0 = (v0 ? (w_q + ulong(ncol0) * half_ni) : w_q) + q_off0 + ulong(l0);
            device const uchar* wq1 = (v1 ? (w_q + ulong(ncol1) * half_ni) : w_q) + q_off0 + ulong(l1);
            device const uchar* wq2 = (v2 ? (w_q + ulong(ncol2) * half_ni) : w_q) + q_off0 + ulong(l2);
            device const uchar* wq3 = (v3 ? (w_q + ulong(ncol3) * half_ni) : w_q) + q_off0 + ulong(l3);
            device const half*  wd0 = (v0 ? (w_d + ulong(ncol0) * nb_u) : w_d) + b0;
            device const half*  wd1 = (v1 ? (w_d + ulong(ncol1) * nb_u) : w_d) + b0;
            device const half*  wd2 = (v2 ? (w_d + ulong(ncol2) * nb_u) : w_d) + b0;
            device const half*  wd3 = (v3 ? (w_d + ulong(ncol3) * nb_u) : w_d) + b0;

            for (int k0 = k_start; k0 < k_end; k0 += TK) {
                half4 w0a = half4(0.0h), w0b = half4(0.0h);
                half4 w1a = half4(0.0h), w1b = half4(0.0h);
                half4 w2a = half4(0.0h), w2b = half4(0.0h);
                half4 w3a = half4(0.0h), w3b = half4(0.0h);
                if (v0) {
                    const half d = *wd0;
                    const uchar4 p = *reinterpret_cast<device const uchar4*>(wq0);
                    w0a = (half4(p & uchar4(0x0Fu)) - half4(8.0h)) * d;
                    w0b = (half4(p >> uchar4(4u))   - half4(8.0h)) * d;
                }
                if (v1) {
                    const half d = *wd1;
                    const uchar4 p = *reinterpret_cast<device const uchar4*>(wq1);
                    w1a = (half4(p & uchar4(0x0Fu)) - half4(8.0h)) * d;
                    w1b = (half4(p >> uchar4(4u))   - half4(8.0h)) * d;
                }
                if (v2) {
                    const half d = *wd2;
                    const uchar4 p = *reinterpret_cast<device const uchar4*>(wq2);
                    w2a = (half4(p & uchar4(0x0Fu)) - half4(8.0h)) * d;
                    w2b = (half4(p >> uchar4(4u))   - half4(8.0h)) * d;
                }
                if (v3) {
                    const half d = *wd3;
                    const uchar4 p = *reinterpret_cast<device const uchar4*>(wq3);
                    w3a = (half4(p & uchar4(0x0Fu)) - half4(8.0h)) * d;
                    w3b = (half4(p >> uchar4(4u))   - half4(8.0h)) * d;
                }
                rw[0]  = w0a.x; rw[1]  = w0a.y; rw[2]  = w0a.z; rw[3]  = w0a.w;
                rw[16] = w0b.x; rw[17] = w0b.y; rw[18] = w0b.z; rw[19] = w0b.w;
                rw[4]  = w1a.x; rw[5]  = w1a.y; rw[6]  = w1a.z; rw[7]  = w1a.w;
                rw[20] = w1b.x; rw[21] = w1b.y; rw[22] = w1b.z; rw[23] = w1b.w;
                rw[8]  = w2a.x; rw[9]  = w2a.y; rw[10] = w2a.z; rw[11] = w2a.w;
                rw[24] = w2b.x; rw[25] = w2b.y; rw[26] = w2b.z; rw[27] = w2b.w;
                rw[12] = w3a.x; rw[13] = w3a.y; rw[14] = w3a.z; rw[15] = w3a.w;
                rw[28] = w3b.x; rw[29] = w3b.y; rw[30] = w3b.z; rw[31] = w3b.w;
                auto mA = tX.slice(k0, 0);
                op.run(mA, rw, acc);
                wq0 += 16ul;
                wq1 += 16ul;
                wq2 += 16ul;
                wq3 += 16ul;
                ++wd0;
                ++wd1;
                ++wd2;
                ++wd3;
            }
        }
    } else {
        for (int k0 = k_start; k0 < k_end; k0 += TK) {
            for (uint16_t i = 0; i < cap; ++i) {
                if (rw.is_valid_element(i)) {
                    const auto ix = rw.get_multidimensional_index(i);
                    const int n_col = n0 + int(ix[1]);
                    rw[i] = (n_col < cur_no)
                                ? df2_a10_decode_w4_scalar(w_q, w_d, a.ni, n_col, k0 + int(ix[0]))
                                : 0.0h;
                }
            }
            auto mA = tX.slice(k0, 0);
            op.run(mA, rw, acc);
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out_base = static_cast<device float*>(a.y[j]);
    const int tot_el = a.ncols * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;

    if constexpr (!SINGLE_SK) {
        for (int it = tid; it < tot_el; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (n0 + f < cur_no) {
                float sum = red[0][it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) sum += red[s][it];
                out_base[ulong(r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }
    } else {
        threadgroup uint s_arr;
        const ulong tile_base = ulong(tg.x) * ulong(a.sk) * ulong(TM * TN);
        coherent(device) device float* p_slot = a.part_sk + tile_base + ulong(tg.y) * ulong(TM * TN);

        for (int it = tid; it < tot_el; it += NTH) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            red[0][it] = sum;
            p_slot[it] = sum;
        }

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device);

        if (tid == 0) {
            s_arr = atomic_fetch_add_explicit(&a.tile_arrive[tg.x], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (s_arr != uint(a.sk - 1)) return;

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

        for (int it = tid; it < tot_el; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (n0 + f < cur_no) {
                float sum = (int(tg.y) == 0) ? red[0][it] : a.part_sk[tile_base + ulong(it)];
                for (int s = 1; s < a.sk; ++s) {
                    sum += (s == int(tg.y))
                               ? red[0][it]
                               : a.part_sk[tile_base + ulong(s) * ulong(TM * TN) + ulong(it)];
                }
                out_base[ulong(r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }

        threadgroup_barrier(mem_flags::mem_none);
        if (tid == 0) {
            atomic_store_explicit(&a.tile_arrive[tg.x], 0u, memory_order_relaxed);
        }
    }
}

#define DF2_A10_Q4_INST(TN, KSG) \
    template [[host_name("df2_a10_q4_" #TN "_k" #KSG)]] \
    kernel decltype(df2_a10_q4_coop<TN, KSG, false>) df2_a10_q4_coop<TN, KSG, false>;

#define DF2_A10_Q4_INST_SK(TN, KSG) \
    template [[host_name("df2_a10_q4_" #TN "_k" #KSG "_sk")]] \
    kernel decltype(df2_a10_q4_coop<TN, KSG, true>) df2_a10_q4_coop<TN, KSG, true>;

DF2_A10_Q4_INST(32, 4)
DF2_A10_Q4_INST(16, 4)
DF2_A10_Q4_INST(16, 8)
DF2_A10_Q4_INST(16, 2)
DF2_A10_Q4_INST_SK(16, 2)
DF2_A10_Q4_INST_SK(16, 4)
DF2_A10_Q4_INST_SK(16, 8)

#undef DF2_A10_Q4_INST
#undef DF2_A10_Q4_INST_SK

// Wide-M context GEMM (ncols > 16): dual-accumulator 2 x matmul2d<16, 32, 32> sharing one COOP_K4
// weight tile per 32 rows (8 KiB TGSM reused across acc0/acc1, 1 launch for arbitrary ncols).
kernel void df2_a10_q4_ctx_32_32_k4(constant Df2A10Args& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 32;
    constexpr int TK = 32;
    constexpr int K_SG = 4;

    int j = 0;
    int n0 = int(tg.x) * TN;
    if (a.n_mats > 1) {
        for (; j + 1 < a.n_mats && tg.x >= a.tile_off[j + 1]; ++j) {}
        n0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (n0 >= cur_no) return;

    const int m0 = int(tg.y) * (2 * TM);
    const int tile_rows0 = min(TM, a.ncols - m0);
    if (tile_rows0 <= 0) return;
    const int tile_rows1 = max(0, min(TM, a.ncols - m0 - TM));
    const bool has1 = (tile_rows1 > 0);

    threadgroup float red[K_SG][TM * TN];

    const int n_blks = a.ni >> 5;
    const int k_start = ((int(sg) * n_blks) / K_SG) * TK;
    const int k_end = (((int(sg) + 1) * n_blks) / K_SG) * TK;

    device const uchar* w_q = static_cast<device const uchar*>(a.w_q[j]);
    device const half*  w_d = static_cast<device const half*>(a.w_d[j]);

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX0(
        static_cast<device half*>(a.x_h) + ulong(m0) * ulong(a.ni), dextents<int32_t, 2>(a.ni, tile_rows0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX1(
        static_cast<device half*>(a.x_h) + ulong(has1 ? (m0 + TM) : m0) * ulong(a.ni),
        dextents<int32_t, 2>(a.ni, has1 ? tile_rows1 : tile_rows0));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_init = tX0.slice(0, 0);
    auto acc0 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
    }

    const uint16_t cap = rw.get_capacity();
    bool my_k4 = (cap == 32u);
    if (my_k4) {
#pragma clang loop unroll(full)
        for (uint16_t c = 0; c < 16u; c += 4) {
            if (!rw.is_valid_element(c) || !rw.is_valid_element(uint16_t(c + 16u))) {
                my_k4 = false;
                break;
            }
            const auto ix_lo = rw.get_multidimensional_index(c);
            const auto ix_hi = rw.get_multidimensional_index(uint16_t(c + 16u));
            if ((ix_lo[0] & 3) != 0 || ix_lo[0] < 0 || ix_lo[0] >= 16 ||
                ix_hi[0] != ix_lo[0] + 16 || ix_hi[1] != ix_lo[1]) {
                my_k4 = false;
            }
#pragma clang loop unroll(full)
            for (uint16_t d = 1; d < 4; ++d) {
                if (!rw.is_valid_element(uint16_t(c + d)) || !rw.is_valid_element(uint16_t(c + 16u + d))) {
                    my_k4 = false;
                    break;
                }
                const auto id_lo = rw.get_multidimensional_index(uint16_t(c + d));
                const auto id_hi = rw.get_multidimensional_index(uint16_t(c + 16u + d));
                if (id_lo[0] != ix_lo[0] + int(d) || id_lo[1] != ix_lo[1] ||
                    id_hi[0] != ix_hi[0] + int(d) || id_hi[1] != ix_hi[1]) {
                    my_k4 = false;
                }
            }
        }
    }

    if (simd_all(my_k4)) {
        const ulong half_ni = ulong(a.ni >> 1);
        const ulong nb_u = ulong(n_blks);
        const ulong b0 = ulong(k_start >> 5);
        const ulong q_off0 = ulong(k_start >> 1);
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const auto ix2 = rw.get_multidimensional_index(uint16_t(8));
        const auto ix3 = rw.get_multidimensional_index(uint16_t(12));
        const int ncol0 = n0 + int(ix0[1]), l0 = int(ix0[0]);
        const int ncol1 = n0 + int(ix1[1]), l1 = int(ix1[0]);
        const int ncol2 = n0 + int(ix2[1]), l2 = int(ix2[0]);
        const int ncol3 = n0 + int(ix3[1]), l3 = int(ix3[0]);
        const bool v0 = (ncol0 < cur_no);
        const bool v1 = (ncol1 < cur_no);
        const bool v2 = (ncol2 < cur_no);
        const bool v3 = (ncol3 < cur_no);
        device const uchar* wq0 = (v0 ? (w_q + ulong(ncol0) * half_ni) : w_q) + q_off0 + ulong(l0);
        device const uchar* wq1 = (v1 ? (w_q + ulong(ncol1) * half_ni) : w_q) + q_off0 + ulong(l1);
        device const uchar* wq2 = (v2 ? (w_q + ulong(ncol2) * half_ni) : w_q) + q_off0 + ulong(l2);
        device const uchar* wq3 = (v3 ? (w_q + ulong(ncol3) * half_ni) : w_q) + q_off0 + ulong(l3);
        device const half*  wd0 = (v0 ? (w_d + ulong(ncol0) * nb_u) : w_d) + b0;
        device const half*  wd1 = (v1 ? (w_d + ulong(ncol1) * nb_u) : w_d) + b0;
        device const half*  wd2 = (v2 ? (w_d + ulong(ncol2) * nb_u) : w_d) + b0;
        device const half*  wd3 = (v3 ? (w_d + ulong(ncol3) * nb_u) : w_d) + b0;

        for (int k0 = k_start; k0 < k_end; k0 += TK) {
            half4 w0a = half4(0.0h), w0b = half4(0.0h);
            half4 w1a = half4(0.0h), w1b = half4(0.0h);
            half4 w2a = half4(0.0h), w2b = half4(0.0h);
            half4 w3a = half4(0.0h), w3b = half4(0.0h);
            if (v0) {
                const half d = *wd0;
                const uchar4 p = *reinterpret_cast<device const uchar4*>(wq0);
                w0a = (half4(p & uchar4(0x0Fu)) - half4(8.0h)) * d;
                w0b = (half4(p >> uchar4(4u))   - half4(8.0h)) * d;
            }
            if (v1) {
                const half d = *wd1;
                const uchar4 p = *reinterpret_cast<device const uchar4*>(wq1);
                w1a = (half4(p & uchar4(0x0Fu)) - half4(8.0h)) * d;
                w1b = (half4(p >> uchar4(4u))   - half4(8.0h)) * d;
            }
            if (v2) {
                const half d = *wd2;
                const uchar4 p = *reinterpret_cast<device const uchar4*>(wq2);
                w2a = (half4(p & uchar4(0x0Fu)) - half4(8.0h)) * d;
                w2b = (half4(p >> uchar4(4u))   - half4(8.0h)) * d;
            }
            if (v3) {
                const half d = *wd3;
                const uchar4 p = *reinterpret_cast<device const uchar4*>(wq3);
                w3a = (half4(p & uchar4(0x0Fu)) - half4(8.0h)) * d;
                w3b = (half4(p >> uchar4(4u))   - half4(8.0h)) * d;
            }
            rw[0]  = w0a.x; rw[1]  = w0a.y; rw[2]  = w0a.z; rw[3]  = w0a.w;
            rw[16] = w0b.x; rw[17] = w0b.y; rw[18] = w0b.z; rw[19] = w0b.w;
            rw[4]  = w1a.x; rw[5]  = w1a.y; rw[6]  = w1a.z; rw[7]  = w1a.w;
            rw[20] = w1b.x; rw[21] = w1b.y; rw[22] = w1b.z; rw[23] = w1b.w;
            rw[8]  = w2a.x; rw[9]  = w2a.y; rw[10] = w2a.z; rw[11] = w2a.w;
            rw[24] = w2b.x; rw[25] = w2b.y; rw[26] = w2b.z; rw[27] = w2b.w;
            rw[12] = w3a.x; rw[13] = w3a.y; rw[14] = w3a.z; rw[15] = w3a.w;
            rw[28] = w3b.x; rw[29] = w3b.y; rw[30] = w3b.z; rw[31] = w3b.w;
            auto mA0 = tX0.slice(k0, 0);
            op.run(mA0, rw, acc0);
            if (has1) {
                auto mA1 = tX1.slice(k0, 0);
                op.run(mA1, rw, acc1);
            }
            wq0 += 16ul; wq1 += 16ul; wq2 += 16ul; wq3 += 16ul;
            ++wd0; ++wd1; ++wd2; ++wd3;
        }
    } else {
        for (int k0 = k_start; k0 < k_end; k0 += TK) {
            for (uint16_t i = 0; i < cap; ++i) {
                if (rw.is_valid_element(i)) {
                    const auto ix = rw.get_multidimensional_index(i);
                    const int n_col = n0 + int(ix[1]);
                    rw[i] = (n_col < cur_no)
                                ? df2_a10_decode_w4_scalar(w_q, w_d, a.ni, n_col, k0 + int(ix[0]))
                                : 0.0h;
                }
            }
            auto mA0 = tX0.slice(k0, 0);
            op.run(mA0, rw, acc0);
            if (has1) {
                auto mA1 = tX1.slice(k0, 0);
                op.run(mA1, rw, acc1);
            }
        }
    }

    device float* out_base = static_cast<device float*>(a.y[j]);
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));

    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int it = tid; it < tile_rows0 * TN; it += NTH) {
        const int r = it >> 5;
        const int f = it & 31;
        if (n0 + f < cur_no) {
            const float sum = red[0][it] + red[1][it] + red[2][it] + red[3][it];
            out_base[ulong(m0 + r) * ulong(cur_no) + ulong(n0 + f)] = sum;
        }
    }

    if (has1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int it = tid; it < tile_rows1 * TN; it += NTH) {
            const int r = it >> 5;
            const int f = it & 31;
            if (n0 + f < cur_no) {
                const float sum = red[0][it] + red[1][it] + red[2][it] + red[3][it];
                out_base[ulong(m0 + TM + r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }
    }
}

// Wide-M context/batch GEMM (ncols >= 49): cooperative TGSM Q4_0 weight tile [TN=32, TK_BUF=128]
// (8 KiB TGSM, 1 coalesced Q4_0 block per thread, 0 redundant scale loads) consumed by all 4 SGs
// across 64 rows (16 rows/SG, strictly ONE matmul2d<16, 32, 32> accumulator = 16 floats/lane,
// 0 K-reduction, 0 register spill, halving weight DRAM reads at M = 64, 128, 256).
kernel void df2_a10_q4_ctx_64_32_k4(constant Df2A10Args& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 32;
    constexpr int TK = 32;
    constexpr int TK_BUF = 128;

    int j = 0;
    int n0 = int(tg.x) * TN;
    if (a.n_mats > 1) {
        for (; j + 1 < a.n_mats && tg.x >= a.tile_off[j + 1]; ++j) {}
        n0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (n0 >= cur_no) return;

    const int m0 = int(tg.y) * (4 * TM);
    if (m0 >= a.ncols) return;

    const int r_sg = m0 + int(sg) * TM;
    const int tile_rows = max(0, min(TM, a.ncols - r_sg));
    const bool active = (tile_rows > 0);

    // 8 KiB shared buffer: K-loop holds sW[TN=32][TK_BUF=128] halfs; epilogue reuses as red[4][16*32] floats.
    threadgroup uint4 tg_raw[512];
    threadgroup half* sW = reinterpret_cast<threadgroup half*>(tg_raw);
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW(
        sW, dextents<int32_t, 2>(TK_BUF, TN));

    device half* x_h_base = static_cast<device half*>(a.x_h);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        x_h_base + ulong(active ? r_sg : m0) * ulong(a.ni),
        dextents<int32_t, 2>(a.ni, active ? tile_rows : 1));

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto mA_init = tX.slice(0, 0);
    auto mW_init = tW.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mW_init)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    // 128 threads = 32 output rows x 4 Q4_0 blocks (128 K-elements/step; dispatch guarantees a.ni % 128 == 0).
    const int tid = int(sg) * 32 + int(lane);
    const int w_col = tid >> 2;
    const int w_blk = tid & 3;
    const int ncol = n0 + w_col;
    const bool w_valid = (ncol < cur_no);
    const ulong half_ni = ulong(a.ni >> 1);
    const ulong n_blks = ulong(a.ni >> 5);
    device const uchar* wq_ptr = static_cast<device const uchar*>(a.w_q[j])
                               + (w_valid ? (ulong(ncol) * half_ni) : 0ul)
                               + ulong(w_blk) * 16ul;
    device const half*  wd_ptr = static_cast<device const half*>(a.w_d[j])
                               + (w_valid ? (ulong(ncol) * n_blks) : 0ul)
                               + ulong(w_blk);
    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sW + w_col * TK_BUF + w_blk * 32);

    for (int k0 = 0; k0 < a.ni; k0 += TK_BUF) {
        if (w_valid) {
            const half d = *wd_ptr;
            const uint4 q4 = *reinterpret_cast<device const uint4*>(wq_ptr);
            dst4[0] = (half4(as_type<uchar4>(q4.x & 0x0F0F0F0Fu)) - half4(8.0h)) * d;
            dst4[1] = (half4(as_type<uchar4>(q4.y & 0x0F0F0F0Fu)) - half4(8.0h)) * d;
            dst4[2] = (half4(as_type<uchar4>(q4.z & 0x0F0F0F0Fu)) - half4(8.0h)) * d;
            dst4[3] = (half4(as_type<uchar4>(q4.w & 0x0F0F0F0Fu)) - half4(8.0h)) * d;
            dst4[4] = (half4(as_type<uchar4>((q4.x >> 4u) & 0x0F0F0F0Fu)) - half4(8.0h)) * d;
            dst4[5] = (half4(as_type<uchar4>((q4.y >> 4u) & 0x0F0F0F0Fu)) - half4(8.0h)) * d;
            dst4[6] = (half4(as_type<uchar4>((q4.z >> 4u) & 0x0F0F0F0Fu)) - half4(8.0h)) * d;
            dst4[7] = (half4(as_type<uchar4>((q4.w >> 4u) & 0x0F0F0F0Fu)) - half4(8.0h)) * d;
        } else {
#pragma clang loop unroll(full)
            for (int u = 0; u < 8; ++u) dst4[u] = half4(0.0h);
        }
        wq_ptr += 64ul;
        wd_ptr += 4ul;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
#pragma clang loop unroll(full)
            for (int ks = 0; ks < 4; ++ks) {
                auto mA = tX.slice(k0 + ks * TK, 0);
                auto mW = tW.slice(ks * TK, 0);
                op.run(mA, mW, acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // TG-uniform barrier already completed on last K iteration; safe to reuse tg_raw as per-SG red[sg] (2 KiB each).
    threadgroup float* red_sg = reinterpret_cast<threadgroup float*>(tg_raw + uint(sg) * 128u);
    if (active) {
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
            red_sg, dextents<int32_t, 2>(TN, TM));
        acc.store(tRed);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device float* out_base = static_cast<device float*>(a.y[j]);
        const int tot = tile_rows * TN;
        for (int it = int(lane); it < tot; it += 32) {
            const int r = it >> 5;
            const int f = it & 31;
            if (n0 + f < cur_no) {
                out_base[ulong(r_sg + r) * ulong(cur_no) + ulong(n0 + f)] = red_sg[it];
            }
        }
    }
}
)MSL";

}  // namespace strata::poly::metal_detail
