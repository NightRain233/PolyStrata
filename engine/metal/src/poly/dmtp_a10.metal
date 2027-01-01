// metal/src/poly/dmtp_a10.metal - Apple10 Metal 4 native INT8 NAX GEMM for DMTP.
//
// Multiplies planar row-major Q8_0 weights (int8_t[no, ni], half[no, ni/32]) directly against Q8_0
// activations (int8_t[ncols, ni], float[ncols, ni/32]) via matmul2d<TM, TN, 32, mode::multiply>
// (int8 x int8 -> int32) with fast_layout scale shuffles and 0 B extra weight/scratch VRAM.
// Preserves exact Q8_0 x Q8_0 integer dot products for bit-faithful greedy decoding.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct DmtpA10GemmArgs {
    device void* wq[3];
    device const void* wd[3];
    device void* y[3];
    device void* xq;
    device const void* xd;
    uint no[4];
    uint tile_off[4];
    int ni;
    int ncols;
    int n_seg;
    int pad;
};
static_assert(sizeof(DmtpA10GemmArgs) == 136, "DmtpA10GemmArgs size mismatch");

// Draft / early-commit GEMM for ncols <= 8: matmul2d<16, TN, 32> int8 -> int32.
// Because m_rows <= 8, half of the 16xTN cooperative output elements (m >= 8) are skipped completely,
// halving register accumulators and reducing per-K=32 scale shuffles to 1 + (TN / 4).
template <int TN, int K_SG>
kernel void dmtp_a10_i8_m8(constant DmtpA10GemmArgs& a [[buffer(0)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TK = 32;
    constexpr int MAX_M = 8;
    constexpr int N_PER_LANE = TN / 4;

    int j = 0;
    int n0 = int(tg.x) * TN;
    if (a.n_seg > 1) {
        for (; j + 1 < a.n_seg && tg.x >= a.tile_off[j + 1]; ++j) {}
        n0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (n0 >= cur_no) return;

    const int m0 = int(tg.y) * MAX_M;
    const int m_rows = min(MAX_M, a.ncols - m0);
    if (m_rows <= 0) return;

    alignas(16) threadgroup float red[K_SG][MAX_M * TN];

    const int n_blks = a.ni >> 5;
    const int b_start = (int(sg) * n_blks) / K_SG;
    const int b_end = ((int(sg) + 1) * n_blks) / K_SG;
    const ulong ni_u = ulong(a.ni);
    const ulong nb_u = ulong(n_blks);

    device int8_t* x_q = static_cast<device int8_t*>(a.xq) + ulong(m0) * ni_u;
    device const float* x_d = static_cast<device const float*>(a.xd) + ulong(m0) * nb_u;
    device int8_t* w_q = static_cast<device int8_t*>(a.wq[j]);
    device const half* w_d = static_cast<device const half*>(a.wd[j]);

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(x_q, dextents<int32_t, 2>(a.ni, m_rows));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(w_q, dextents<int32_t, 2>(a.ni, cur_no));
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto mA0 = tA.slice(0, 0);
    auto mB0 = tB.slice(0, n0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB0)>, int32_t>();

    const uint16_t cap = ci.get_capacity();
    bool fast_layout = (cap == uint16_t(2 * N_PER_LANE));
    ushort m0_idx = 0u;
    ushort n_idx[N_PER_LANE];
    for (int k = 0; k < N_PER_LANE; ++k) n_idx[k] = 0u;

    if (fast_layout) {
        if (!ci.is_valid_element(uint16_t(0))) {
            fast_layout = false;
        } else {
            const auto ix0 = ci.get_multidimensional_index(uint16_t(0));
            if (uint(ix0[1]) >= uint(MAX_M)) {
                fast_layout = false;
            } else {
                m0_idx = ushort(ix0[1]);
            }
        }
        if (fast_layout) {
            for (int k = 0; k < N_PER_LANE; ++k) {
                const uint16_t live_i = uint16_t((k & 3) | ((k & ~3) << 1));
                const uint16_t dead_i = uint16_t(live_i + 4u);
                if (!ci.is_valid_element(live_i) || !ci.is_valid_element(dead_i)) {
                    fast_layout = false;
                    break;
                }
                const auto ixl = ci.get_multidimensional_index(live_i);
                const auto ixd = ci.get_multidimensional_index(dead_i);
                if (uint(ixl[0]) >= uint(TN) || ushort(ixl[1]) != m0_idx || uint(ixd[1]) < uint(MAX_M)) {
                    fast_layout = false;
                    break;
                }
                n_idx[k] = ushort(ixl[0]);
            }
        }
    }
    fast_layout = simd_all(fast_layout);

    device const float* xd_lane = (int(lane) < m_rows) ? (x_d + ulong(lane) * nb_u + ulong(b_start)) : nullptr;
    device const half* wd_lane =
        (int(lane) < TN && n0 + int(lane) < cur_no) ? (w_d + ulong(n0 + int(lane)) * nb_u + ulong(b_start)) : nullptr;

    if (fast_layout) {
        float acc[N_PER_LANE];
#pragma clang loop unroll(full)
        for (int k = 0; k < N_PER_LANE; ++k) acc[k] = 0.0f;

        for (int blk = b_start; blk < b_end; ++blk) {
            const float sa_l = xd_lane ? (*xd_lane++) : 0.0f;
            const float sw_l = wd_lane ? float(*wd_lane++) : 0.0f;
            auto mA = tA.slice(blk << 5, 0);
            auto mB = tB.slice(blk << 5, n0);
            op.run(mA, mB, ci);
            const float sa = simd_shuffle(sa_l, m0_idx);
            float sw[N_PER_LANE];
#pragma clang loop unroll(full)
            for (int k = 0; k < N_PER_LANE; ++k) {
                sw[k] = simd_shuffle(sw_l, n_idx[k]);
            }
#pragma clang loop unroll(full)
            for (int k = 0; k < N_PER_LANE; ++k) {
                const uint16_t live_i = uint16_t((k & 3) | ((k & ~3) << 1));
                acc[k] = fma(float(ci[live_i]), sa * sw[k], acc[k]);
            }
        }
        if (int(m0_idx) < m_rows) {
#pragma clang loop unroll(full)
            for (int k = 0; k < N_PER_LANE; ++k) {
                red[sg][int(m0_idx) * TN + int(n_idx[k])] = acc[k];
            }
        }
    } else {
        for (int it = int(lane); it < m_rows * TN; it += 32) red[sg][it] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t base_i = 0u; base_i < cap; base_i += 16u) {
            const uint16_t chunk = min(uint16_t(16u), uint16_t(cap - base_i));
            float acc[16];
            for (uint16_t j = 0u; j < chunk; ++j) acc[j] = 0.0f;
            device const float* xdl = xd_lane;
            device const half* wdl = wd_lane;
            for (int blk = b_start; blk < b_end; ++blk) {
                const float sa_l = xdl ? (*xdl++) : 0.0f;
                const float sw_l = wdl ? float(*wdl++) : 0.0f;
                auto mA = tA.slice(blk << 5, 0);
                auto mB = tB.slice(blk << 5, n0);
                op.run(mA, mB, ci);
                for (uint16_t j = 0u; j < chunk; ++j) {
                    const uint16_t i = uint16_t(base_i + j);
                    const bool valid = ci.is_valid_element(i);
                    int ix0 = 0, ix1 = 0;
                    if (valid) {
                        const auto ix = ci.get_multidimensional_index(i);
                        ix0 = int(ix[0]);
                        ix1 = int(ix[1]);
                    }
                    const float sa = simd_shuffle(sa_l, ushort(ix1));
                    const float sw = simd_shuffle(sw_l, ushort(ix0));
                    if (valid && ix1 < m_rows && ix0 < TN) {
                        acc[j] = fma(float(ci[i]), sa * sw, acc[j]);
                    }
                }
            }
            for (uint16_t j = 0u; j < chunk; ++j) {
                const uint16_t i = uint16_t(base_i + j);
                if (ci.is_valid_element(i)) {
                    const auto ix = ci.get_multidimensional_index(i);
                    if (int(ix[1]) < m_rows && int(ix[0]) < TN) {
                        red[sg][int(ix[1]) * TN + int(ix[0])] = acc[j];
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out_base = static_cast<device float*>(a.y[j]);
    const int tot_el = m_rows * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;
    for (int it = tid; it < tot_el; it += NTH) {
        const int r = it / TN;
        const int f = it - r * TN;
        if (n0 + f < cur_no) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            out_base[ulong(m0 + r) * ulong(cur_no) + ulong(n0 + f)] = sum;
        }
    }
}

template [[host_name("dmtp_a10_i8_8x16_k8")]]
kernel decltype(dmtp_a10_i8_m8<16, 8>) dmtp_a10_i8_m8<16, 8>;
template [[host_name("dmtp_a10_i8_8x32_k2")]]
kernel decltype(dmtp_a10_i8_m8<32, 2>) dmtp_a10_i8_m8<32, 2>;
template [[host_name("dmtp_a10_i8_8x32_k4")]]
kernel decltype(dmtp_a10_i8_m8<32, 4>) dmtp_a10_i8_m8<32, 4>;

// Wide-M context prefill GEMM (ncols > 8): matmul2d<32, 32, 32> int8 -> int32 with fast_layout
// (4 + 8 = 12 shuffles per K=32 block instead of 64) and K_SG-way in-TG reduction.
template <int K_SG>
kernel void dmtp_a10_i8_ctx(constant DmtpA10GemmArgs& a [[buffer(0)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 32;
    constexpr int TN = 32;
    constexpr int TK = 32;

    int j = 0;
    int n0 = int(tg.x) * TN;
    if (a.n_seg > 1) {
        for (; j + 1 < a.n_seg && tg.x >= a.tile_off[j + 1]; ++j) {}
        n0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (n0 >= cur_no) return;

    const int m0 = int(tg.y) * TM;
    const int m_rows = min(TM, a.ncols - m0);
    if (m_rows <= 0) return;

    alignas(16) threadgroup float red[K_SG][TM * TN];

    const int n_blks = a.ni >> 5;
    const int b_start = (int(sg) * n_blks) / K_SG;
    const int b_end = ((int(sg) + 1) * n_blks) / K_SG;
    const ulong ni_u = ulong(a.ni);
    const ulong nb_u = ulong(n_blks);

    device int8_t* x_q = static_cast<device int8_t*>(a.xq) + ulong(m0) * ni_u;
    device const float* x_d = static_cast<device const float*>(a.xd) + ulong(m0) * nb_u;
    device int8_t* w_q = static_cast<device int8_t*>(a.wq[j]);
    device const half* w_d = static_cast<device const half*>(a.wd[j]);

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(x_q, dextents<int32_t, 2>(a.ni, m_rows));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(w_q, dextents<int32_t, 2>(a.ni, cur_no));
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto mA0 = tA.slice(0, 0);
    auto mB0 = tB.slice(0, n0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB0)>, int32_t>();

    const uint16_t cap = ci.get_capacity();
    bool fast_layout = (cap == 32u);
    ushort m_idx[4] = {0, 0, 0, 0};
    ushort n_idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (fast_layout) {
        constexpr uint16_t m_src[4] = {0, 4, 16, 20};
        constexpr uint16_t n_src[8] = {0, 1, 2, 3, 8, 9, 10, 11};
        for (uint16_t k = 0; k < 4; ++k) {
            if (!ci.is_valid_element(m_src[k])) { fast_layout = false; break; }
            const auto ix = ci.get_multidimensional_index(m_src[k]);
            if (uint(ix[1]) >= 32u) { fast_layout = false; break; }
            m_idx[k] = ushort(ix[1]);
        }
        if (fast_layout) {
            for (uint16_t k = 0; k < 8; ++k) {
                if (!ci.is_valid_element(n_src[k])) { fast_layout = false; break; }
                const auto ix = ci.get_multidimensional_index(n_src[k]);
                if (uint(ix[0]) >= 32u) { fast_layout = false; break; }
                n_idx[k] = ushort(ix[0]);
            }
        }
        if (fast_layout) {
            for (uint16_t i = 0; i < 32; ++i) {
                if (!ci.is_valid_element(i)) { fast_layout = false; break; }
                const auto ix = ci.get_multidimensional_index(i);
                const uint mi = ((i >> 2) & 1u) | (((i >> 4) & 1u) << 1u);
                const uint ni = (i & 3u) | (((i >> 3) & 1u) << 2u);
                if (uint(ix[0]) >= 32u || uint(ix[1]) >= 32u ||
                    ushort(ix[1]) != m_idx[mi] || ushort(ix[0]) != n_idx[ni]) {
                    fast_layout = false;
                    break;
                }
            }
        }
    }
    fast_layout = simd_all(fast_layout);

    device const float* xd_lane = (int(lane) < m_rows) ? (x_d + ulong(lane) * nb_u + ulong(b_start)) : nullptr;
    device const half* wd_lane =
        (n0 + int(lane) < cur_no) ? (w_d + ulong(n0 + int(lane)) * nb_u + ulong(b_start)) : nullptr;

    if (fast_layout) {
        float acc[32];
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 32; ++i) acc[i] = 0.0f;

        for (int blk = b_start; blk < b_end; ++blk) {
            const float sa_l = xd_lane ? (*xd_lane++) : 0.0f;
            const float sw_l = wd_lane ? float(*wd_lane++) : 0.0f;
            auto mA = tA.slice(blk << 5, 0);
            auto mB = tB.slice(blk << 5, n0);
            op.run(mA, mB, ci);
            const float sa[4] = {
                simd_shuffle(sa_l, m_idx[0]), simd_shuffle(sa_l, m_idx[1]),
                simd_shuffle(sa_l, m_idx[2]), simd_shuffle(sa_l, m_idx[3])
            };
            const float sw[8] = {
                simd_shuffle(sw_l, n_idx[0]), simd_shuffle(sw_l, n_idx[1]),
                simd_shuffle(sw_l, n_idx[2]), simd_shuffle(sw_l, n_idx[3]),
                simd_shuffle(sw_l, n_idx[4]), simd_shuffle(sw_l, n_idx[5]),
                simd_shuffle(sw_l, n_idx[6]), simd_shuffle(sw_l, n_idx[7])
            };
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < 32; ++i) {
                const uint mi = ((i >> 2) & 1u) | (((i >> 4) & 1u) << 1u);
                const uint ni = (i & 3u) | (((i >> 3) & 1u) << 2u);
                acc[i] = fma(float(ci[i]), sa[mi] * sw[ni], acc[i]);
            }
        }
        for (uint16_t i = 0; i < 32; ++i) {
            const uint mi = ((i >> 2) & 1u) | (((i >> 4) & 1u) << 1u);
            const uint ni = (i & 3u) | (((i >> 3) & 1u) << 2u);
            const int r = int(m_idx[mi]);
            if (r < m_rows) red[sg][r * TN + int(n_idx[ni])] = acc[i];
        }
    } else {
        for (int it = int(lane); it < m_rows * TN; it += 32) red[sg][it] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t base_i = 0u; base_i < cap; base_i += 32u) {
            const uint16_t chunk = min(uint16_t(32u), uint16_t(cap - base_i));
            float acc[32];
            for (uint16_t j = 0u; j < chunk; ++j) acc[j] = 0.0f;
            device const float* xdl = xd_lane;
            device const half* wdl = wd_lane;
            for (int blk = b_start; blk < b_end; ++blk) {
                const float sa_l = xdl ? (*xdl++) : 0.0f;
                const float sw_l = wdl ? float(*wdl++) : 0.0f;
                auto mA = tA.slice(blk << 5, 0);
                auto mB = tB.slice(blk << 5, n0);
                op.run(mA, mB, ci);
                for (uint16_t j = 0u; j < chunk; ++j) {
                    const uint16_t i = uint16_t(base_i + j);
                    const bool valid = ci.is_valid_element(i);
                    int ix0 = 0, ix1 = 0;
                    if (valid) {
                        const auto ix = ci.get_multidimensional_index(i);
                        ix0 = int(ix[0]);
                        ix1 = int(ix[1]);
                    }
                    const float sa = simd_shuffle(sa_l, ushort(ix1));
                    const float sw = simd_shuffle(sw_l, ushort(ix0));
                    if (valid && ix1 < m_rows && ix0 < TN) {
                        acc[j] = fma(float(ci[i]), sa * sw, acc[j]);
                    }
                }
            }
            for (uint16_t j = 0u; j < chunk; ++j) {
                const uint16_t i = uint16_t(base_i + j);
                if (ci.is_valid_element(i)) {
                    const auto ix = ci.get_multidimensional_index(i);
                    if (int(ix[1]) < m_rows && int(ix[0]) < TN) {
                        red[sg][int(ix[1]) * TN + int(ix[0])] = acc[j];
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out_base = static_cast<device float*>(a.y[j]);
    const int tot_el = m_rows * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;
    for (int it = tid; it < tot_el; it += NTH) {
        const int r = it / TN;
        const int f = it - r * TN;
        if (n0 + f < cur_no) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            out_base[ulong(m0 + r) * ulong(cur_no) + ulong(n0 + f)] = sum;
        }
    }
}

template [[host_name("dmtp_a10_i8_ctx_32x32_k2")]]
kernel decltype(dmtp_a10_i8_ctx<2>) dmtp_a10_i8_ctx<2>;
template [[host_name("dmtp_a10_i8_ctx_32x32_k4")]]
kernel decltype(dmtp_a10_i8_ctx<4>) dmtp_a10_i8_ctx<4>;
