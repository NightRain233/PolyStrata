// metal/src/poly/qsa_cow_score_a10.metal - Apple10 Metal 4 MPP V4 64x64 monotonic-uint16 QSA indexer
// score kernels for 2-segment CoW FP16 idx_pool (pfx_idx_pool_h + sfx_idx_pool_h).
// Three entry points keep both aligned and unaligned CoW prefixes at full 16 KiB occupancy (2 TGs/core):
//   - q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16_cow_aligned (HAS_SKIP_COL = false):
//       ONLY 16 KiB sD4 TGSM (0 B sK); requires (pfx_blocks & 63) == 0 so every 64-block tile
//       is strictly inside pfx_idx_pool_h or strictly inside sfx_idx_pool_h via direct DevK slice.
//   - q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16_cow_nonboundary (HAS_SKIP_COL = true):
//       ONLY 16 KiB sD4 TGSM (0 B sK); handles all non-boundary X-tiles (int(group.x) != b_bnd, where
//       b_bnd = a.pfx_blocks >> 6) via direct DevK slice so ~99.9% of unaligned CoW tiles run at
//       full 2 TGs/core occupancy. Returns immediately when int(group.x) == b_bnd.
//   - q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16_cow_boundary:
//       16 KiB sD4 + 16 KiB sK = 32,768 B TGSM; dispatched on grid = {1, ceil(rows / 64), 1} to
//       process ONLY the single boundary column b0 = (a.pfx_blocks >> 6) * 64, splicing pfx/sfx into sK
//       (or using direct DevK slice when nv_eff <= pfx_blocks, and zeroing tail when b0 >= nv_max).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Q4Args {
    device void* p[15];
    device const void* pfx_p[4];
    long pos;
    long turn0;
    ulong stride;
    ulong kv_rs;
    ulong v_rs;
    int n[12];
    uint snaps;
    float f[4];
    int pfx_len;
    int pfx_blocks;
    int pad;
};
static_assert(sizeof(Q4Args) == 272, "Q4Args size mismatch");

constant float kQsaHalfMax = 65504.0f;

// Monotonic uint16_t score encoding matching qsa_mpp.metal::encode_qsa_score_u16 bit-for-bit.
inline ushort encode_qsa_score_u16(float sc, bool masked) {
    if (masked || !(sc > 0.0f)) {
        return (masked || !(sc == sc) || sc < 0.0f) ? ushort(0u) : ushort(1u);
    }
    const float clamped = min(sc, kQsaHalfMax);
    return ushort(1u + uint(as_type<ushort>(half(clamped))));
}

// Coalesced ushort4 epilogue matching qsa_mpp.metal::q4_qsa_score_v4_store_epilogue bit-for-bit.
inline void q4_qsa_score_v4_store_epilogue(thread const float4 (&tot)[8],
                                           device ushort* score_u16,
                                           int score_stride,
                                           int max_blocks,
                                           int idx_block,
                                           int rows,
                                           int t0,
                                           int b0,
                                           long base_pos,
                                           long pos_off,
                                           long nv_min,
                                           bool uniform_committed,
                                           ushort tid) {
    const float inv_sqrt_d = rsqrt(128.0f);
    const bool all_unmasked = (b0 + 64 <= max_blocks) && (b0 + 64 <= score_stride) &&
                              (long(b0 + 64) <= nv_min) && (t0 + 64 <= rows);
    const bool vec4_ok = ((score_stride & 3) == 0) && ((ulong(score_u16) & 7ul) == 0ul);

    if (all_unmasked && vec4_ok) {
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int idx4 = k * 128 + int(tid);
            const int r = idx4 >> 4;
            const int c4 = idx4 & 15;
            const int t = t0 + r;
            const int b = b0 + (c4 << 2);
            const float4 fv = tot[k] * inv_sqrt_d;
            const ushort4 u4 = ushort4(
                encode_qsa_score_u16(fv.x, false),
                encode_qsa_score_u16(fv.y, false),
                encode_qsa_score_u16(fv.z, false),
                encode_qsa_score_u16(fv.w, false));
            *reinterpret_cast<device ushort4*>(score_u16 + ulong(t) * ulong(score_stride) + ulong(b)) = u4;
        }
    } else {
        const bool blk4 = (idx_block == 4) && ((base_pos + pos_off) >= 0l);
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int idx4 = k * 128 + int(tid);
            const int r = idx4 >> 4;
            const int c4 = idx4 & 15;
            const int t = t0 + r;
            const int b = b0 + (c4 << 2);
            if (t < rows && b < score_stride) {
                const long nv = uniform_committed
                    ? (base_pos / long(idx_block))
                    : (blk4 ? ((base_pos + pos_off + long(t) + 1l) >> 2)
                            : ((base_pos + pos_off + long(t) + 1l) / long(idx_block)));
                const float4 fv = tot[k] * inv_sqrt_d;
                const ushort u0 = encode_qsa_score_u16(fv.x, (b + 0 >= max_blocks) || (long(b + 0) >= nv));
                const ushort u1 = encode_qsa_score_u16(fv.y, (b + 1 >= max_blocks) || (long(b + 1) >= nv));
                const ushort u2 = encode_qsa_score_u16(fv.z, (b + 2 >= max_blocks) || (long(b + 2) >= nv));
                const ushort u3 = encode_qsa_score_u16(fv.w, (b + 3 >= max_blocks) || (long(b + 3) >= nv));
                device ushort* dst = score_u16 + ulong(t) * ulong(score_stride) + ulong(b);
                if (vec4_ok && b + 3 < score_stride) {
                    *reinterpret_cast<device ushort4*>(dst) = ushort4(u0, u1, u2, u3);
                } else {
                    dst[0] = u0;
                    if (b + 1 < score_stride) dst[1] = u1;
                    if (b + 2 < score_stride) dst[2] = u2;
                    if (b + 3 < score_stride) dst[3] = u3;
                }
            }
        }
    }
}

// 16 KiB TGSM CoW V4 DevK kernel: ONLY 16 KiB sD4[64 * 16] TGSM (0 B sK -> 2 TGs/core).
//   - HAS_SKIP_COL == false (cow_aligned): requires pfx_blocks > 0 && (pfx_blocks & 63) == 0.
//   - HAS_SKIP_COL == true  (cow_nonboundary): skips column b_bnd = pfx_blocks >> 6 (handled by
//     cow_boundary); all remaining columns are strictly all_in_pfx (group.x < b_bnd) or strictly
//     all_in_sfx (group.x > b_bnd).
template <bool HAS_SKIP_COL>
kernel void q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16_cow_devk_kernel(
    constant Q4Args& a [[buffer(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM = 64;
    constexpr int TN = 64;
    constexpr int SG = 4;
    constexpr int NTH = SG * 32;
    threadgroup float4 sD4[TM * 16];

    const int pfx_blocks = a.pfx_blocks;
    if constexpr (HAS_SKIP_COL) {
        if (int(group.x) == (pfx_blocks >> 6)) return;
    }

    const int score_stride = a.n[0];
    const int max_blocks = a.n[1];
    const int idx_heads = a.n[2];
    const int idx_block = a.n[4];
    const int rows = a.n[5];
    const int rows_pad64 = (rows + 63) & ~63;

    const int b0 = int(group.x) * TN;
    const int t0 = int(group.y) * TM;
    if (b0 >= max_blocks || t0 >= rows) return;

    device const long* at = static_cast<device const long*>(a.p[3]);
    const long base_pos = at ? at[0] : a.pos;
    const long pos_off = long(a.n[6]);
    device ushort* score_u16 = static_cast<device ushort*>(a.p[2]);

    const bool uniform_committed = (a.n[7] != 0);
    const int t_last = min(t0 + TM, rows) - 1;
    const long nv_min = uniform_committed ? (base_pos / long(idx_block))
                                          : ((base_pos + pos_off + long(t0) + 1l) / long(idx_block));
    const long nv_max = uniform_committed ? (base_pos / long(idx_block))
                                          : ((base_pos + pos_off + long(t_last) + 1l) / long(idx_block));

    if (long(b0) >= nv_max) {
        for (int idx = int(tid); idx < TM * TN; idx += NTH) {
            const int r = idx / TN;
            const int c = idx % TN;
            const int t = t0 + r;
            const int b = b0 + c;
            if (t < rows && b < score_stride) {
                score_u16[ulong(t) * ulong(score_stride) + ulong(b)] = ushort(0u);
            }
        }
        return;
    }

    device half* idx_q_h = static_cast<device half*>(a.p[4]);
    device half* pfx_k_pool_h = const_cast<device half*>(static_cast<device const half*>(a.pfx_p[0]));
    device half* sfx_k_pool_h = static_cast<device half*>(a.p[1]);
    const int nv_eff = int(min(long(max_blocks), nv_max));

    const bool in_pfx = (b0 < pfx_blocks);
    device half* k_seg_ptr = in_pfx ? pfx_k_pool_h : sfx_k_pool_h;
    const int k_seg_rows = in_pfx ? min(nv_eff, pfx_blocks) : (nv_eff - pfx_blocks);
    const int k_row_off = in_pfx ? b0 : (b0 - pfx_blocks);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK_all(
        k_seg_ptr, dextents<int32_t, 2>(128, k_seg_rows));
    auto tK = tK_all.slice(0, k_row_off);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ0(
        idx_q_h + ulong(t0) * 128ul, dextents<int32_t, 2>(128, TM));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
        reinterpret_cast<threadgroup float*>(sD4), dextents<int32_t, 2>(TN, TM));

    constexpr auto desc = matmul2d_descriptor(TM, TN, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();

    float4 tot[8];
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) tot[k] = float4(0.0f);

    for (int h = 0; h < idx_heads; ++h) {
        device half* qh_ptr = idx_q_h + (ulong(h) * ulong(rows_pad64) + ulong(t0)) * 128ul;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(qh_ptr, dextents<int32_t, 2>(128, TM));
        op.run(tQ, tK, cDot);
        cDot.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const float4 dv = sD4[k * 128 + int(tid)];
            tot[k] += select(float4(0.0f), dv, dv > float4(0.0f));
        }
        if (h + 1 < idx_heads) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    q4_qsa_score_v4_store_epilogue(tot, score_u16, score_stride, max_blocks, idx_block, rows,
                                   t0, b0, base_pos, pos_off, nv_min, uniform_committed, tid);
}

template [[host_name("q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16_cow_aligned")]]
kernel decltype(q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16_cow_devk_kernel<false>)
    q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16_cow_devk_kernel<false>;

template [[host_name("q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16_cow_nonboundary")]]
kernel decltype(q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16_cow_devk_kernel<true>)
    q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16_cow_devk_kernel<true>;

// Single-column boundary-splice CoW V4 kernel: 16 KiB sD4 + 16 KiB sK = exact 32,768 B TGSM.
// Dispatched with grid = {1, ceil(rows / 64), 1} to process ONLY b0 = (a.pfx_blocks >> 6) * 64.
// Writes strictly columns [b0, min(b0 + 64, score_stride)), disjoint from cow_nonboundary.
kernel void q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16_cow_boundary(
    constant Q4Args& a [[buffer(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM = 64;
    constexpr int TN = 64;
    constexpr int SG = 4;
    constexpr int NTH = SG * 32;
    threadgroup float4 sD4[TM * 16];
    threadgroup half sK[TN * 128];

    const int score_stride = a.n[0];
    const int max_blocks = a.n[1];
    const int idx_heads = a.n[2];
    const int idx_block = a.n[4];
    const int rows = a.n[5];
    const int rows_pad64 = (rows + 63) & ~63;
    const int pfx_blocks = a.pfx_blocks;

    const int b0 = (pfx_blocks >> 6) * TN;
    const int t0 = int(group.y) * TM;
    if (b0 >= max_blocks || t0 >= rows) return;

    device const long* at = static_cast<device const long*>(a.p[3]);
    const long base_pos = at ? at[0] : a.pos;
    const long pos_off = long(a.n[6]);
    device ushort* score_u16 = static_cast<device ushort*>(a.p[2]);

    const bool uniform_committed = (a.n[7] != 0);
    const int t_last = min(t0 + TM, rows) - 1;
    const long nv_min = uniform_committed ? (base_pos / long(idx_block))
                                          : ((base_pos + pos_off + long(t0) + 1l) / long(idx_block));
    const long nv_max = uniform_committed ? (base_pos / long(idx_block))
                                          : ((base_pos + pos_off + long(t_last) + 1l) / long(idx_block));

    if (long(b0) >= nv_max) {
        for (int idx = int(tid); idx < TM * TN; idx += NTH) {
            const int r = idx / TN;
            const int c = idx % TN;
            const int t = t0 + r;
            const int b = b0 + c;
            if (t < rows && b < score_stride) {
                score_u16[ulong(t) * ulong(score_stride) + ulong(b)] = ushort(0u);
            }
        }
        return;
    }

    device half* idx_q_h = static_cast<device half*>(a.p[4]);
    device half* pfx_k_pool_h = const_cast<device half*>(static_cast<device const half*>(a.pfx_p[0]));
    device half* sfx_k_pool_h = static_cast<device half*>(a.p[1]);
    const int nv_eff = int(min(long(max_blocks), nv_max));

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ0(
        idx_q_h + ulong(t0) * 128ul, dextents<int32_t, 2>(128, TM));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
        reinterpret_cast<threadgroup float*>(sD4), dextents<int32_t, 2>(TN, TM));
    constexpr auto desc = matmul2d_descriptor(TM, TN, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;

    float4 tot[8];
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) tot[k] = float4(0.0f);

    const bool all_in_pfx = (min(b0 + TN, nv_eff) <= pfx_blocks);
    const bool all_in_sfx = (b0 >= pfx_blocks);

    if (all_in_pfx || all_in_sfx) {
        device half* k_seg_ptr = all_in_pfx ? pfx_k_pool_h : sfx_k_pool_h;
        const int k_seg_rows = all_in_pfx ? min(nv_eff, pfx_blocks) : (nv_eff - pfx_blocks);
        const int k_row_off = all_in_pfx ? b0 : (b0 - pfx_blocks);
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tK_all(
            k_seg_ptr, dextents<int32_t, 2>(128, k_seg_rows));
        auto tK = tK_all.slice(0, k_row_off);
        auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();

        for (int h = 0; h < idx_heads; ++h) {
            device half* qh_ptr = idx_q_h + (ulong(h) * ulong(rows_pad64) + ulong(t0)) * 128ul;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(qh_ptr, dextents<int32_t, 2>(128, TM));
            op.run(tQ, tK, cDot);
            cDot.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const float4 dv = sD4[k * 128 + int(tid)];
                tot[k] += select(float4(0.0f), dv, dv > float4(0.0f));
            }
            if (h + 1 < idx_heads) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (int idx4 = int(tid); idx4 < TN * 32; idx4 += NTH) {
            const int b_loc = idx4 >> 5;
            const int d4 = idx4 & 31;
            const int b = b0 + b_loc;
            half4 kh = half4(0.0h);
            if (b < nv_eff) {
                if (b < pfx_blocks) {
                    kh = *reinterpret_cast<device const half4*>(pfx_k_pool_h + ulong(b) * 128ul + ulong(d4 * 4));
                } else {
                    kh = *reinterpret_cast<device const half4*>(
                        sfx_k_pool_h + ulong(b - pfx_blocks) * 128ul + ulong(d4 * 4));
                }
            }
            *reinterpret_cast<threadgroup half4*>(sK + idx4 * 4) = kh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(sK, dextents<int32_t, 2>(128, TN));
        auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();

        for (int h = 0; h < idx_heads; ++h) {
            device half* qh_ptr = idx_q_h + (ulong(h) * ulong(rows_pad64) + ulong(t0)) * 128ul;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(qh_ptr, dextents<int32_t, 2>(128, TM));
            op.run(tQ, tK, cDot);
            cDot.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const float4 dv = sD4[k * 128 + int(tid)];
                tot[k] += select(float4(0.0f), dv, dv > float4(0.0f));
            }
            if (h + 1 < idx_heads) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    q4_qsa_score_v4_store_epilogue(tot, score_u16, score_stride, max_blocks, idx_block, rows,
                                   t0, b0, base_pos, pos_off, nv_min, uniform_committed, tid);
}
