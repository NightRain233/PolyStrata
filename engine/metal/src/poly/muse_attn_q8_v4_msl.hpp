// metal/src/poly/muse_attn_q8_v4_msl.hpp - Apple10 Pro 64G+ Metal 4 MPP Q8_0
// V4_64x32_regsm Attention MSL kernels (head_dim == 128, Q_TILE=64, K_TILE=32, 4 SGs=128 thr):
//   - Zero-sS register online softmax over 16x16x128 cS cooperative tensors per SG
//     (simd_shuffle_xor(..., 1u) / 8u, canonical writer (lane & 9u) == 0u; harvested from #1671)
//   - Bank-conflict-free padded sKV[32][136] (272 B/row = 17 x 16B) and
//     sP[4][16][40] (80 B/row = 5 x 16B) + sFac[4][16] (256 B) = 14,080 B (13.75 KiB) TGSM <= 16 KiB
//     -> 2 TGs/core on Apple10 Pro 64G+ (20c M5 Pro)
//   - 4 TG barriers per K=32 iter (3 on final tile), 0 simdgroup_barriers inside the K-loop,
//     V DRAM prefetch overlapped with register softmax + next-K DRAM prefetch overlapped with Bar 4.
//   - 3 winning kernels (CoW shared-prefix, Batched SWA/non-CoW, Solo Global/SWA) + 1-TG layout probe.
//
// Always compiled with fast_math = false (MTL::MathModeSafe) for exact -INFINITY guards.
// Apple10 Metal 4 safety: M_SG == 16 != 32 (A10U-L133), <= 2 output accs/SG (A10U-L108),
// TG-uniform barriers around all shared TGSM writes (A10U-L55).
#pragma once

namespace strata::poly::metal_detail {

inline constexpr const char* kMuseAttnQ8V4LibName = "poly_muse_attn_q8_v4";

inline constexpr const char* kMuseAttnQ8V4MslSource = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constexpr constant int kV4KvStride = 136;  // 136 halves = 272 B = 17 x 16 B (16B-aligned, odd banks)
constexpr constant int kV4PStride  = 40;   //  40 halves =  80 B =  5 x 16 B (K_TILE=32, odd banks)

struct AttnQ8MppArgs {
    device const void* q;
    device const void* k_codes;
    device const void* k_scales;
    device const void* v_codes;
    device const void* v_scales;
    device const void* at;
    device void*       out;
    device void*       part_o;
    device void*       part_m;
    device void*       part_l;
    device const void* d_tree16;
    long               pos0;
    int                rows;
    int                n_head;
    int                n_kv;
    int                window;
    int                ring;
    int                n_splits;
    float              scale;
    int                q_stride_m;
};
static_assert(sizeof(AttnQ8MppArgs) == 128, "AttnQ8MppArgs size mismatch");

struct MuseCowPfxArgs {
    device const void* q;
    device const void* pfx_k;
    device const void* pfx_ks;
    device const void* pfx_v;
    device const void* pfx_vs;
    device void*       part_o;
    device void*       part_m;
    device void*       part_l;
    int                group_src_rows[256];
    int                group_part_rows[256];
    int                group_rows;
    int                pfx_len;
    int                n_head;
    int                n_kv;
    int                n_splits;
    int                part_stride;
    int                q_stride_m;
    float              scale;
};
static_assert(sizeof(MuseCowPfxArgs) == 2144, "MuseCowPfxArgs size mismatch");

struct MuseBatchAttnArgs {
    device const void* q;
    device const void* q_pack;
    device void*       out;
    device void*       part_o;
    device void*       part_m;
    device void*       part_l;
    device const void* k_ptr[64];
    device const void* ks_ptr[64];
    device const void* v_ptr[64];
    device const void* vs_ptr[64];
    int                slot_src_row[64];
    int                slot_part_row[64];
    int                slot_n_tokens[64];
    int                slot_pos0[64];
    int                slot_pfx_len[64];
    int                slot_split_off[64];
    int                n_slots;
    int                n_head;
    int                n_kv;
    int                window;
    int                ring;
    int                n_splits;
    int                part_stride;
    int                q_stride_m;
    float              scale;
    int                pad0;
};
static_assert(sizeof(MuseBatchAttnArgs) == 3672, "MuseBatchAttnArgs size mismatch");

template <int K_TILE>
inline ulong q8_v4_solo_phys_offset(long k_sub, long k_sub_slot, int c, int ring, int n_kv, int kvh, int d) {
    long cell;
    if (ring > 0) {
        if (ring >= K_TILE) {
            cell = k_sub_slot + long(c);
            if (cell >= long(ring)) cell -= long(ring);
        } else {
            cell = (k_sub + long(c)) % long(ring);
        }
    } else {
        cell = k_sub + long(c);
    }
    return (ulong(cell) * ulong(n_kv) + ulong(kvh)) * 128ul + ulong(d);
}

template <int K_TILE>
inline ulong q8_v4_batch_phys_offset(long k_sub, long k_sub_slot, long pfx_len, int c, int ring, int n_kv, int kvh, int d) {
    long cell;
    if (ring > 0) {
        if (ring >= K_TILE) {
            cell = k_sub_slot + long(c);
            if (cell >= long(ring)) cell -= long(ring);
        } else {
            cell = (k_sub + long(c)) % long(ring);
        }
    } else {
        cell = (k_sub - pfx_len) + long(c);
    }
    return (ulong(cell) * ulong(n_kv) + ulong(kvh)) * 128ul + ulong(d);
}

inline void v4_dequant_q8_16(threadgroup half* dst_base, uint4 raw16, half hsc) {
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(dst_base);
    dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
    dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
    dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
    dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
}

inline void v4_zero_16(threadgroup half* dst_base) {
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(dst_base);
    dst[0] = half4(0.0h);
    dst[1] = half4(0.0h);
    dst[2] = half4(0.0h);
    dst[3] = half4(0.0h);
}

inline float v4_mask_solo_score(float val, int c, int c1, int c2,
                                bool has_tree, long k_sub, long pos0,
                                long lo_q, ushort q_tmask, int window,
                                device const uchar* tree_depth) {
    bool ok = (c >= c1 && c < c2);
    if (ok && has_tree) {
        const long k_pos = k_sub + long(c);
        if (k_pos >= pos0) {
            const uint k_idx = uint(k_pos - pos0);
            ok = (((q_tmask >> k_idx) & 1u) != 0u) &&
                 (window <= 0 || (pos0 + long(tree_depth[k_idx]) >= lo_q));
        }
    }
    return ok ? val : -INFINITY;
}

// Register online softmax over 32 keys (8 scores per lane across 4 peer lanes {lane, ^1, ^8, ^9})
// for one query row r in [0..15] within an SG. Writes half4 weights directly into padded sP_sg
// (zero sS TGSM, zero simdgroup_barrier) and updates sFac_sg[r] via canonical writer (lane & 9u) == 0u.
// Returns true iff m_run increased from an already-valid finite running max.
template <bool FULL_BLOCK>
inline bool v4_regsm_row_step(float s0, float s1, float s2, float s3,
                              float s4, float s5, float s6, float s7,
                              bool row_valid,
                              int r, int c0,
                              ushort lane,
                              thread float& m_run,
                              thread float& l_run,
                              threadgroup half* sP_sg,
                              threadgroup float* sFac_sg) {
    float m_blk = max(max(max(s0, s1), max(s2, s3)), max(max(s4, s5), max(s6, s7)));
    m_blk = max(m_blk, simd_shuffle_xor(m_blk, 1u));
    m_blk = max(m_blk, simd_shuffle_xor(m_blk, 8u));

    const bool  has_valid = row_valid && (m_blk != -INFINITY);
    const float m_old     = m_run;
    const bool  m_old_v   = (m_old != -INFINITY);
    const float m_new     = has_valid ? (m_old_v ? max(m_old, m_blk) : m_blk) : m_old;
    const bool  chg       = m_old_v && has_valid && (m_blk > m_old);
    const float corr      = chg ? metal::fast::exp2(m_old - m_new) : 1.0f;

    const float w0 = (FULL_BLOCK ? has_valid : (has_valid && s0 != -INFINITY)) ? metal::fast::exp2(s0 - m_new) : 0.0f;
    const float w1 = (FULL_BLOCK ? has_valid : (has_valid && s1 != -INFINITY)) ? metal::fast::exp2(s1 - m_new) : 0.0f;
    const float w2 = (FULL_BLOCK ? has_valid : (has_valid && s2 != -INFINITY)) ? metal::fast::exp2(s2 - m_new) : 0.0f;
    const float w3 = (FULL_BLOCK ? has_valid : (has_valid && s3 != -INFINITY)) ? metal::fast::exp2(s3 - m_new) : 0.0f;
    const float w4 = (FULL_BLOCK ? has_valid : (has_valid && s4 != -INFINITY)) ? metal::fast::exp2(s4 - m_new) : 0.0f;
    const float w5 = (FULL_BLOCK ? has_valid : (has_valid && s5 != -INFINITY)) ? metal::fast::exp2(s5 - m_new) : 0.0f;
    const float w6 = (FULL_BLOCK ? has_valid : (has_valid && s6 != -INFINITY)) ? metal::fast::exp2(s6 - m_new) : 0.0f;
    const float w7 = (FULL_BLOCK ? has_valid : (has_valid && s7 != -INFINITY)) ? metal::fast::exp2(s7 - m_new) : 0.0f;

    threadgroup half* p_row = sP_sg + r * kV4PStride;
    *reinterpret_cast<threadgroup half4*>(p_row + c0)      = half4(half(w0), half(w1), half(w2), half(w3));
    *reinterpret_cast<threadgroup half4*>(p_row + 16 + c0) = half4(half(w4), half(w5), half(w6), half(w7));

    float l_part = ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7));
    l_part += simd_shuffle_xor(l_part, 1u);
    l_part += simd_shuffle_xor(l_part, 8u);

    if (has_valid) {
        m_run = m_new;
        l_run = m_old_v ? fma(l_run, corr, l_part) : l_part;
    }
    if ((lane & 9u) == 0u) {
        sFac_sg[r] = row_valid ? corr : 0.0f;
    }
    return chg;
}

// =================================================================================================
// Kernel 0: One-time 1-TG cooperative-tensor layout probe for D = 128 V4_64x32_regsm kernels.
// Verifies every cS (16x16x128, 1-SG) and tot0/tot1 (16x64x32, 1-SG) fragment/lane invariant
// relied upon by V4_64x32_regsm.
// Grid: {1, 1, 1}, Threads: 32 or 128.
// =================================================================================================
kernel void muse_attn_q8_v4_layout_probe(device uint* ok_out [[buffer(0)]],
                                         ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint s_ok;
    threadgroup atomic_uint s_seen[32];  // 1024-bit bijective coverage mask for 16x64x32 tot0/tot1
    if (tid == 0u) atomic_store_explicit(&s_ok, 1u, memory_order_relaxed);
    if (tid < 32u) {
        atomic_store_explicit(&s_seen[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    using TqDev   = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using TkvFull = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TpFull  = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TkSg    = decltype(static_cast<thread TkvFull*>(nullptr)->template slice<128, 16>(0, 0));
    using TpSg    = decltype(static_cast<thread TpFull*>(nullptr)->template slice<32, 16>(0, 0));
    using TvHalf  = decltype(static_cast<thread TkvFull*>(nullptr)->template slice<64, 32>(0, 0));

    constexpr auto dS = matmul2d_descriptor(16, 16, 128, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(16, 64, 32, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    bool lane_ok = true;

    // 1. Verify Dev-Q cS (16x16x128, 1-SG) exact 8-element 4x2 fragment + xor{1,8} + canonical writer invariants.
    {
        auto cS = opS.template get_destination_cooperative_tensor<TqDev, TkSg, float>();
        int c0 = -1;
        int r0 = -1;
        if (cS.get_capacity() != 8u) {
            lane_ok = false;
        } else {
            for (uint16_t i = 0; i < 8u; ++i) {
                if (!cS.is_valid_element(i)) lane_ok = false;
            }
            if (lane_ok) {
                const auto ix0 = cS.get_multidimensional_index(uint16_t(0));
                c0 = int(ix0[0]);
                r0 = int(ix0[1]);
                if ((c0 & 3) != 0 || c0 < 0 || c0 > 12 || r0 < 0 || r0 >= 8) {
                    lane_ok = false;
                }
                for (uint16_t k = 0; k < 4u && lane_ok; ++k) {
                    const auto ixa = cS.get_multidimensional_index(k);
                    const auto ixb = cS.get_multidimensional_index(uint16_t(k + 4u));
                    if (int(ixa[0]) != c0 + int(k) || int(ixa[1]) != r0 ||
                        int(ixb[0]) != c0 + int(k) || int(ixb[1]) != r0 + 8) {
                        lane_ok = false;
                    }
                }
            }
        }
        const int r_x1 = simd_shuffle_xor(r0, 1u);
        const int r_x8 = simd_shuffle_xor(r0, 8u);
        const int c_x1 = simd_shuffle_xor(c0, 1u);
        const int c_x8 = simd_shuffle_xor(c0, 8u);
        uint qmask = (c0 >= 0 && c0 <= 12 && (c0 & 3) == 0) ? (1u << uint(c0 >> 2)) : 0u;
        qmask |= simd_shuffle_xor(qmask, 1u);
        qmask |= simd_shuffle_xor(qmask, 8u);
        const uint canon_bit  = ((lane & 9u) == 0u && r0 >= 0 && r0 < 8) ? (1u << uint(r0)) : 0u;
        const uint canon_mask = simd_or(canon_bit);
        if (r_x1 != r0 || r_x8 != r0 || c_x1 == c0 || c_x8 == c0 || qmask != 0xFu || canon_mask != 0xFFu) {
            lane_ok = false;
        }
    }

    // 2. Verify tot0/tot1 (16x64x32, 1-SG): exact in-bounds & bijective 1024-element coverage.
    {
        auto tot0 = opO.template get_destination_cooperative_tensor<TpSg, TvHalf, float>();
        if (tot0.get_capacity() == 0u) {
            lane_ok = false;
        } else {
            uint valid_cnt = 0u;
            for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
                if (tot0.is_valid_element(i)) {
                    const auto ix = tot0.get_multidimensional_index(i);
                    const int col = int(ix[0]);
                    const int row = int(ix[1]);
                    if (col < 0 || col >= 64 || row < 0 || row >= 16) {
                        lane_ok = false;
                    } else if (warp == 0u) {
                        const uint bit_idx = uint(row * 64 + col);
                        const uint bit = 1u << (bit_idx & 31u);
                        const uint old = atomic_fetch_or_explicit(&s_seen[bit_idx >> 5u], bit, memory_order_relaxed);
                        if ((old & bit) != 0u) lane_ok = false;
                    }
                    ++valid_cnt;
                }
            }
            if (simd_sum(valid_cnt) != 1024u) lane_ok = false;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        if (atomic_load_explicit(&s_seen[tid], memory_order_relaxed) != 0xFFFFFFFFu) {
            lane_ok = false;
        }
    }

    const bool warp_ok = simd_all(lane_ok);
    if (lane == 0u && !warp_ok) {
        atomic_store_explicit(&s_ok, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        ok_out[0] = atomic_load_explicit(&s_ok, memory_order_relaxed);
    }
}

// =================================================================================================
// Kernel 1: V4_regsm CoW Shared-Prefix Dev-Q Q8_0 Attention (Q_TILE=64, K_TILE=32, 4 SGs=128 thr).
// Zero sS TGSM, padded sKV[32][136] (8,704 B) + padded sP[4][16][40] (5,120 B) + sFac[4][16] (256 B)
// = 14,080 B (13.75 KiB) TGSM <= 16 KiB -> 2 TGs/core.
// 4 TG barriers per K=32 iter (3 on last tile), 0 simdgroup_barriers.
// Grid: {n_q_tiles, n_pfx_splits, n_kv}, Threads: 128 (4 SGs).
// =================================================================================================
kernel void muse_cow_pfx_q8_v4_regsm_devq(constant MuseCowPfxArgs& a [[buffer(0)]],
                                          uint3 tg [[threadgroup_position_in_grid]],
                                          ushort tid [[thread_index_in_threadgroup]],
                                          ushort sg [[simdgroup_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int Q_TILE     = 64;
    constexpr int K_TILE     = 32;
    constexpr int kHd        = 128;
    constexpr int M_SG       = 16;
    constexpr int kChunks    = 2;  // (32 * 8) / 128
    constexpr int kKvU4      = (K_TILE * kV4KvStride * 2) / 16;  // 544 uint4 = 8,704 B
    constexpr int kPU4PerSg  = (M_SG * kV4PStride * 2) / 16;     //  80 uint4 = 1,280 B/SG
    constexpr int kTotalTgsm = (K_TILE * kV4KvStride * 2) + 4 * (M_SG * kV4PStride * 2) + 4 * M_SG * 4;
    static_assert(kTotalTgsm == 14080 && kTotalTgsm <= 16384, "V4 CoW TGSM must be 14,080 B <= 16 KiB");

    alignas(16) threadgroup uint4 s_kv_raw[kKvU4];
    alignas(16) threadgroup uint4 s_p_raw[4][kPU4PerSg];
    alignas(16) threadgroup float s_fac[4][M_SG];

    threadgroup half*  sKV     = reinterpret_cast<threadgroup half*>(s_kv_raw);
    threadgroup half*  sP_sg   = reinterpret_cast<threadgroup half*>(s_p_raw[sg]);
    threadgroup float* sFac_sg = s_fac[sg];

    const int qt       = int(tg.x);
    const int split_id = int(tg.y);
    const int kvh      = int(tg.z);
    const int gqa      = a.n_head / a.n_kv;
    const int m_tot    = a.group_rows * gqa;
    const int gr0      = qt * Q_TILE;
    const int n_q      = min(Q_TILE, m_tot - gr0);
    if (n_q <= 0) return;

    const long pfx_len   = long(a.pfx_len);
    const int  n_splits  = max(a.n_splits, 1);
    const long n_kblocks = (pfx_len + long(K_TILE) - 1L) / long(K_TILE);
    const long q_blk     = n_kblocks / long(n_splits);
    const long r_blk     = n_kblocks % long(n_splits);
    const long b_begin   = long(split_id) * q_blk + min(long(split_id), r_blk);
    const long b_end     = b_begin + q_blk + (long(split_id) < r_blk ? 1L : 0L);
    const long k_begin   = b_begin * long(K_TILE);
    const long k_end     = min(pfx_len, b_end * long(K_TILE));

    device float* part_o = static_cast<device float*>(a.part_o);
    device float* part_m = static_cast<device float*>(a.part_m);
    device float* part_l = static_cast<device float*>(a.part_l);

    if (k_begin >= k_end) {
        for (int rr = int(tid); rr < n_q; rr += 128) {
            const int gr       = gr0 + rr;
            const int g        = gr / gqa;
            const int q_g      = gr - g * gqa;
            const int part_row = a.group_part_rows[g];
            const int q_head   = kvh * gqa + q_g;
            const ulong slot   =
                (ulong(part_row) * ulong(a.n_head) + ulong(q_head)) * ulong(a.part_stride) + ulong(split_id);
            part_m[slot] = -INFINITY;
            part_l[slot] = 0.0f;
        }
        return;
    }

    const int q_sg0     = gr0 + int(sg) * M_SG;
    const int n_q_sg    = clamp(m_tot - q_sg0, 0, M_SG);
    const int q_ptr_row = (q_sg0 + M_SG <= a.q_stride_m) ? q_sg0 : 0;

    device half* q_h_sg = static_cast<device half*>(const_cast<device void*>(a.q)) +
                          (ulong(kvh) * ulong(a.q_stride_m) + ulong(q_ptr_row)) * 128ul;
    tensor<device half,      dextents<int32_t, 2>, tensor_inline> tQ_sg(q_h_sg, dextents<int32_t, 2>(kHd, M_SG));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tKV_f(sKV,    dextents<int32_t, 2>(kV4KvStride, K_TILE));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP_f(sP_sg,   dextents<int32_t, 2>(kV4PStride, M_SG));

    auto tK_lo = tKV_f.template slice<128, 16>(0, 0);
    auto tK_hi = tKV_f.template slice<128, 16>(0, 16);
    auto tV_lo = tKV_f.template slice<64, 32>(0, 0);
    auto tV_hi = tKV_f.template slice<64, 32>(64, 0);
    auto tP_sg = tP_f.template slice<32, 16>(0, 0);

    constexpr auto dS = matmul2d_descriptor(M_SG, 16, kHd, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(M_SG, 64, K_TILE, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    using QType     = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ_sg)>;
    using KHalfType = __tensor_ops_detail::__remove_addrspace_t<decltype(tK_lo)>;
    using PType     = __tensor_ops_detail::__remove_addrspace_t<decltype(tP_sg)>;
    using VHalfType = __tensor_ops_detail::__remove_addrspace_t<decltype(tV_lo)>;

    auto tot0 = opO.template get_destination_cooperative_tensor<PType, VHalfType, float>();
    auto tot1 = opO.template get_destination_cooperative_tensor<PType, VHalfType, float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
        if (tot0.is_valid_element(i)) {
            tot0[i] = 0.0f;
            tot1[i] = 0.0f;
        }
    }

    int cs_c0 = 0;
    int cs_r0 = 0;
    {
        auto cS_meta = opS.template get_destination_cooperative_tensor<QType, KHalfType, float>();
        const auto ix0 = cS_meta.get_multidimensional_index(uint16_t(0));
        cs_c0 = int(ix0[0]);
        cs_r0 = int(ix0[1]);
    }
    const bool row_valid0 = (cs_r0 < n_q_sg);
    const bool row_valid1 = (cs_r0 + 8 < n_q_sg);

    device const char* kc_ptr = static_cast<device const char*>(a.pfx_k);
    device const half* ks_ptr = static_cast<device const half*>(a.pfx_ks);
    device const char* vc_ptr = static_cast<device const char*>(a.pfx_v);
    device const half* vs_ptr = static_cast<device const half*>(a.pfx_vs);

    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    // Prologue: prefetch first K tile into registers.
    ulong addr_reg[kChunks];
    uint4 kc_reg[kChunks];
    half  ks_reg[kChunks];
    {
        const int nc0 = int(min(long(K_TILE), k_end - k_begin));
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            if (c < nc0) {
                const ulong at = (ulong(k_begin + long(c)) * ulong(a.n_kv) + ulong(kvh)) * 128ul + ulong(d);
                addr_reg[p] = at;
                kc_reg[p]   = *reinterpret_cast<device const uint4*>(kc_ptr + at);
                ks_reg[p]   = ks_ptr[at >> 5];
            } else {
                addr_reg[p] = 0ul;
                kc_reg[p]   = uint4(0u);
                ks_reg[p]   = half(0.0h);
            }
        }
    }

    for (long k_sub = k_begin; k_sub < k_end; k_sub += long(K_TILE)) {
        const int  nc         = int(min(long(K_TILE), k_end - k_sub));
        const bool full_block = (nc == K_TILE);

        // 1. Dequantize prefetched Q8_0 K[32, 128] into bank-conflict-free padded sKV[32][136].
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half* dst = sKV + c * kV4KvStride + d;
            if (c < nc) v4_dequant_q8_16(dst, kc_reg[p], ks_reg[p]);
            else        v4_zero_16(dst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 1

        // 2. Two 16x16x128 per-SG score GEMMs (zero sS TGSM, 1 cS live at a time).
        float sc_lo[8];
        float sc_hi[8];
        {
            auto cS = opS.template get_destination_cooperative_tensor<QType, KHalfType, float>();
            opS.run(tQ_sg, tK_lo, cS);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) sc_lo[k] = cS[uint16_t(k)];
        }
        {
            auto cS = opS.template get_destination_cooperative_tensor<QType, KHalfType, float>();
            opS.run(tQ_sg, tK_hi, cS);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) sc_hi[k] = cS[uint16_t(k)];
        }

        // 3. Issue Q8_0 V DRAM loads into registers to overlap with register softmax.
        uint4 vc_reg[kChunks];
        half  vs_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            if (c < nc) {
                const ulong at = addr_reg[p];
                vc_reg[p] = *reinterpret_cast<device const uint4*>(vc_ptr + at);
                vs_reg[p] = vs_ptr[at >> 5];
            } else {
                vc_reg[p] = uint4(0u);
                vs_reg[p] = half(0.0h);
            }
        }

        // 4. Register online softmax -> padded sP_sg + sFac_sg (0 sS traffic, 0 simdgroup_barrier).
        bool chg0 = false;
        bool chg1 = false;
        if (full_block) {
            chg0 = v4_regsm_row_step<true>(
                row_valid0 ? sc_lo[0] : -INFINITY, row_valid0 ? sc_lo[1] : -INFINITY,
                row_valid0 ? sc_lo[2] : -INFINITY, row_valid0 ? sc_lo[3] : -INFINITY,
                row_valid0 ? sc_hi[0] : -INFINITY, row_valid0 ? sc_hi[1] : -INFINITY,
                row_valid0 ? sc_hi[2] : -INFINITY, row_valid0 ? sc_hi[3] : -INFINITY,
                row_valid0, cs_r0, cs_c0, lane, m_run[0], l_run[0], sP_sg, sFac_sg);
            chg1 = v4_regsm_row_step<true>(
                row_valid1 ? sc_lo[4] : -INFINITY, row_valid1 ? sc_lo[5] : -INFINITY,
                row_valid1 ? sc_lo[6] : -INFINITY, row_valid1 ? sc_lo[7] : -INFINITY,
                row_valid1 ? sc_hi[4] : -INFINITY, row_valid1 ? sc_hi[5] : -INFINITY,
                row_valid1 ? sc_hi[6] : -INFINITY, row_valid1 ? sc_hi[7] : -INFINITY,
                row_valid1, cs_r0 + 8, cs_c0, lane, m_run[1], l_run[1], sP_sg, sFac_sg);
        } else {
            const int c0 = cs_c0;
            const int c1 = 16 + cs_c0;
            chg0 = v4_regsm_row_step<false>(
                (row_valid0 && c0 + 0 < nc) ? sc_lo[0] : -INFINITY,
                (row_valid0 && c0 + 1 < nc) ? sc_lo[1] : -INFINITY,
                (row_valid0 && c0 + 2 < nc) ? sc_lo[2] : -INFINITY,
                (row_valid0 && c0 + 3 < nc) ? sc_lo[3] : -INFINITY,
                (row_valid0 && c1 + 0 < nc) ? sc_hi[0] : -INFINITY,
                (row_valid0 && c1 + 1 < nc) ? sc_hi[1] : -INFINITY,
                (row_valid0 && c1 + 2 < nc) ? sc_hi[2] : -INFINITY,
                (row_valid0 && c1 + 3 < nc) ? sc_hi[3] : -INFINITY,
                row_valid0, cs_r0, cs_c0, lane, m_run[0], l_run[0], sP_sg, sFac_sg);
            chg1 = v4_regsm_row_step<false>(
                (row_valid1 && c0 + 0 < nc) ? sc_lo[4] : -INFINITY,
                (row_valid1 && c0 + 1 < nc) ? sc_lo[5] : -INFINITY,
                (row_valid1 && c0 + 2 < nc) ? sc_lo[6] : -INFINITY,
                (row_valid1 && c0 + 3 < nc) ? sc_lo[7] : -INFINITY,
                (row_valid1 && c1 + 0 < nc) ? sc_hi[4] : -INFINITY,
                (row_valid1 && c1 + 1 < nc) ? sc_hi[5] : -INFINITY,
                (row_valid1 && c1 + 2 < nc) ? sc_hi[6] : -INFINITY,
                (row_valid1 && c1 + 3 < nc) ? sc_hi[7] : -INFINITY,
                row_valid1, cs_r0 + 8, cs_c0, lane, m_run[1], l_run[1], sP_sg, sFac_sg);
        }
        const bool any_chg_sg = simd_any(chg0 || chg1);

        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 2 (K read done + sP_sg/sFac_sg visible)

        // 5. Dequantize prefetched Q8_0 V into padded sKV + conditional SG accumulator rescale.
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half* dst = sKV + c * kV4KvStride + d;
            if (c < nc) v4_dequant_q8_16(dst, vc_reg[p], vs_reg[p]);
            else        v4_zero_16(dst);
        }
        if (k_sub > k_begin && any_chg_sg) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
                if (tot0.is_valid_element(i)) {
                    const float f = sFac_sg[tot0.get_multidimensional_index(i)[1]];
                    tot0[i] *= f;
                    tot1[i] *= f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 3 (V write visible)

        // 6. Per-SG Output GEMM O_sg += P_sg @ V (2 half-width accumulators, N_ACC=2).
        opO.run(tP_sg, tV_lo, tot0);
        opO.run(tP_sg, tV_hi, tot1);

        // 7. Prefetch next tile's K into registers + loop-carried barrier (skipped on final tile).
        const long k_next = k_sub + long(K_TILE);
        if (k_next < k_end) {
            const int nc_next = int(min(long(K_TILE), k_end - k_next));
#pragma clang loop unroll(full)
            for (int p = 0; p < kChunks; ++p) {
                const int it = p * 128 + int(tid);
                const int c  = it >> 3;
                const int d  = (it & 7) << 4;
                if (c < nc_next) {
                    const ulong at = (ulong(k_next + long(c)) * ulong(a.n_kv) + ulong(kvh)) * 128ul + ulong(d);
                    addr_reg[p] = at;
                    kc_reg[p]   = *reinterpret_cast<device const uint4*>(kc_ptr + at);
                    ks_reg[p]   = ks_ptr[at >> 5];
                } else {
                    addr_reg[p] = 0ul;
                    kc_reg[p]   = uint4(0u);
                    ks_reg[p]   = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 4 (V read & sP_sg read done)
        }
    }

    if ((lane & 9u) == 0u) {
        if (row_valid0) {
            const int gr       = q_sg0 + cs_r0;
            const int g        = gr / gqa;
            const int q_g      = gr - g * gqa;
            const int part_row = a.group_part_rows[g];
            const int q_head   = kvh * gqa + q_g;
            const ulong slot   =
                (ulong(part_row) * ulong(a.n_head) + ulong(q_head)) * ulong(a.part_stride) + ulong(split_id);
            part_m[slot] = (l_run[0] > 0.0f) ? m_run[0] : -INFINITY;
            part_l[slot] = l_run[0];
        }
        if (row_valid1) {
            const int gr       = q_sg0 + cs_r0 + 8;
            const int g        = gr / gqa;
            const int q_g      = gr - g * gqa;
            const int part_row = a.group_part_rows[g];
            const int q_head   = kvh * gqa + q_g;
            const ulong slot   =
                (ulong(part_row) * ulong(a.n_head) + ulong(q_head)) * ulong(a.part_stride) + ulong(split_id);
            part_m[slot] = (l_run[1] > 0.0f) ? m_run[1] : -INFINITY;
            part_l[slot] = l_run[1];
        }
    }
    for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
        if (tot0.is_valid_element(i)) {
            const auto ix = tot0.get_multidimensional_index(i);
            const int rr = int(ix[1]);
            if (rr < n_q_sg) {
                const int gr       = q_sg0 + rr;
                const int g        = gr / gqa;
                const int q_g      = gr - g * gqa;
                const int part_row = a.group_part_rows[g];
                const int q_head   = kvh * gqa + q_g;
                const ulong slot   =
                    (ulong(part_row) * ulong(a.n_head) + ulong(q_head)) * ulong(a.part_stride) + ulong(split_id);
                const ulong base = slot * 128ul;
                part_o[base + ulong(ix[0])]        = tot0[i];
                part_o[base + 64ul + ulong(ix[0])] = tot1[i];
            }
        }
    }
}

// =================================================================================================
// Kernel 2: V4_regsm Batched Multi-Slot Dev-Q Q8_0 Attention (Q_TILE=64, K_TILE=32, 4 SGs=128 thr).
// Targets 39L SWA batched (4x32k / 8x32k), non-CoW Global, and CoW Suffix.
// Halves Q-tiles vs Q_TILE=32 baseline while locking 14,080 B (13.75 KiB) TGSM <= 16 KiB -> 2 TGs/core.
// 4 TG barriers per K=32 iter (3 on last tile), 0 simdgroup_barriers in loop.
// Grid: {n_q_tiles_max, n_splits, n_slots * n_kv}, Threads: 128 (4 SGs).
// =================================================================================================
kernel void muse_batch_attn_q8_v4_regsm_devq(constant MuseBatchAttnArgs& a [[buffer(0)]],
                                             uint3 tg [[threadgroup_position_in_grid]],
                                             ushort tid [[thread_index_in_threadgroup]],
                                             ushort sg [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int Q_TILE     = 64;
    constexpr int K_TILE     = 32;
    constexpr int kHd        = 128;
    constexpr int M_SG       = 16;
    constexpr int kChunks    = 2;
    constexpr int kKvU4      = (K_TILE * kV4KvStride * 2) / 16;
    constexpr int kPU4PerSg  = (M_SG * kV4PStride * 2) / 16;
    constexpr int kTotalTgsm = (K_TILE * kV4KvStride * 2) + 4 * (M_SG * kV4PStride * 2) + 4 * M_SG * 4;
    static_assert(kTotalTgsm == 14080 && kTotalTgsm <= 16384, "V4 Batch TGSM must be 14,080 B <= 16 KiB");

    alignas(16) threadgroup uint4 s_kv_raw[kKvU4];
    alignas(16) threadgroup uint4 s_p_raw[4][kPU4PerSg];
    alignas(16) threadgroup float s_fac[4][M_SG];

    threadgroup half*  sKV     = reinterpret_cast<threadgroup half*>(s_kv_raw);
    threadgroup half*  sP_sg   = reinterpret_cast<threadgroup half*>(s_p_raw[sg]);
    threadgroup float* sFac_sg = s_fac[sg];

    const int qt       = int(tg.x);
    const int split_id = int(tg.y);
    const int slot_idx = int(tg.z) / a.n_kv;
    const int kvh      = int(tg.z) - slot_idx * a.n_kv;
    if (slot_idx >= a.n_slots) return;

    const int gqa      = a.n_head / a.n_kv;
    const int n_tokens = a.slot_n_tokens[slot_idx];
    const int m_tot    = n_tokens * gqa;
    const int gr0      = qt * Q_TILE;
    const int n_q      = min(Q_TILE, m_tot - gr0);
    if (n_q <= 0) return;

    const int  src_row0    = a.slot_src_row[slot_idx];
    const int  part_row0   = a.slot_part_row[slot_idx];
    const long pos0        = long(a.slot_pos0[slot_idx]);
    const long pfx_len     = long(a.slot_pfx_len[slot_idx]);
    const int  split_off   = a.slot_split_off[slot_idx];
    const int  part_stride = a.part_stride;

    const int  r_first   = gr0 / gqa;
    const int  r_last    = (gr0 + n_q - 1) / gqa;
    const long tile_lo   = (a.window > 0) ? max(0L, pos0 + long(r_first) - long(a.window) + 1L) : pfx_len;
    const long tile_hi   = pos0 + long(r_last);
    const long tile_keys = max(0L, tile_hi - tile_lo + 1L);

    const int  n_splits  = max(a.n_splits, 1);
    const long n_kblocks = (tile_keys + long(K_TILE) - 1L) / long(K_TILE);
    const long q_blk     = n_kblocks / long(n_splits);
    const long r_blk     = n_kblocks % long(n_splits);
    const long b_begin   = long(split_id) * q_blk + min(long(split_id), r_blk);
    const long b_end     = b_begin + q_blk + (long(split_id) < r_blk ? 1L : 0L);
    const long k_begin   = tile_lo + b_begin * long(K_TILE);
    const long k_end     = min(tile_hi + 1L, tile_lo + b_end * long(K_TILE));

    device float* part_o = static_cast<device float*>(a.part_o);
    device float* part_m = static_cast<device float*>(a.part_m);
    device float* part_l = static_cast<device float*>(a.part_l);
    device float* out    = static_cast<device float*>(a.out);

    if (k_begin >= k_end) {
        if (part_stride > 0) {
            const int out_split = split_off + split_id;
            for (int rr = int(tid); rr < n_q; rr += 128) {
                const int gr     = gr0 + rr;
                const int q_row  = gr / gqa;
                const int q_g    = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                const ulong slot =
                    (ulong(part_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(part_stride) +
                    ulong(out_split);
                part_m[slot] = -INFINITY;
                part_l[slot] = 0.0f;
            }
        } else {
            for (int it = int(tid); it < n_q * 32; it += 128) {
                const int rr     = it >> 5;
                const int d4     = it & 31;
                const int gr     = gr0 + rr;
                const int q_row  = gr / gqa;
                const int q_g    = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                reinterpret_cast<device float4*>(
                    out + (ulong(src_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul)[d4] = float4(0.0f);
            }
        }
        return;
    }

    const int q_sg0     = gr0 + int(sg) * M_SG;
    const int n_q_sg    = clamp(m_tot - q_sg0, 0, M_SG);
    const int q_ptr_row = (q_sg0 + M_SG <= a.q_stride_m) ? q_sg0 : 0;

    device half* q_h_sg = static_cast<device half*>(const_cast<device void*>(a.q_pack)) +
                          (ulong(slot_idx * a.n_kv + kvh) * ulong(a.q_stride_m) + ulong(q_ptr_row)) * 128ul;
    tensor<device half,      dextents<int32_t, 2>, tensor_inline> tQ_sg(q_h_sg, dextents<int32_t, 2>(kHd, M_SG));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tKV_f(sKV,    dextents<int32_t, 2>(kV4KvStride, K_TILE));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP_f(sP_sg,   dextents<int32_t, 2>(kV4PStride, M_SG));

    auto tK_lo = tKV_f.template slice<128, 16>(0, 0);
    auto tK_hi = tKV_f.template slice<128, 16>(0, 16);
    auto tV_lo = tKV_f.template slice<64, 32>(0, 0);
    auto tV_hi = tKV_f.template slice<64, 32>(64, 0);
    auto tP_sg = tP_f.template slice<32, 16>(0, 0);

    constexpr auto dS = matmul2d_descriptor(M_SG, 16, kHd, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(M_SG, 64, K_TILE, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    using QType     = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ_sg)>;
    using KHalfType = __tensor_ops_detail::__remove_addrspace_t<decltype(tK_lo)>;
    using PType     = __tensor_ops_detail::__remove_addrspace_t<decltype(tP_sg)>;
    using VHalfType = __tensor_ops_detail::__remove_addrspace_t<decltype(tV_lo)>;

    auto tot0 = opO.template get_destination_cooperative_tensor<PType, VHalfType, float>();
    auto tot1 = opO.template get_destination_cooperative_tensor<PType, VHalfType, float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
        if (tot0.is_valid_element(i)) {
            tot0[i] = 0.0f;
            tot1[i] = 0.0f;
        }
    }

    int cs_c0 = 0;
    int cs_r0 = 0;
    {
        auto cS_meta = opS.template get_destination_cooperative_tensor<QType, KHalfType, float>();
        const auto ix0 = cS_meta.get_multidimensional_index(uint16_t(0));
        cs_c0 = int(ix0[0]);
        cs_r0 = int(ix0[1]);
    }
    const bool row_valid0 = (cs_r0 < n_q_sg);
    const bool row_valid1 = (cs_r0 + 8 < n_q_sg);
    const int  qi_row0    = row_valid0 ? ((q_sg0 + cs_r0) / gqa) : 0;
    const int  qi_row1    = row_valid1 ? ((q_sg0 + cs_r0 + 8) / gqa) : 0;
    const long pos_q0     = pos0 + long(qi_row0);
    const long pos_q1     = pos0 + long(qi_row1);
    const long lo_q0      = (a.window > 0) ? max(0L, pos_q0 - long(a.window) + 1L) : pfx_len;
    const long lo_q1      = (a.window > 0) ? max(0L, pos_q1 - long(a.window) + 1L) : pfx_len;
    const long hi_q0      = pos_q0;
    const long hi_q1      = pos_q1;

    const long lo_max = (a.window > 0) ? max(0L, pos0 + long(r_last) - long(a.window) + 1L) : pfx_len;
    const long hi_min = pos0 + long(r_first);

    device const char* kc_ptr = static_cast<device const char*>(a.k_ptr[slot_idx]);
    device const half* ks_ptr = static_cast<device const half*>(a.ks_ptr[slot_idx]);
    device const char* vc_ptr = static_cast<device const char*>(a.v_ptr[slot_idx]);
    device const half* vs_ptr = static_cast<device const half*>(a.vs_ptr[slot_idx]);

    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};
    long k_sub_slot = (a.ring > 0) ? (k_begin % long(a.ring)) : (k_begin - pfx_len);

    // Prologue: prefetch first K tile into registers.
    ulong addr_reg[kChunks];
    uint4 kc_reg[kChunks];
    half  ks_reg[kChunks];
    {
        const int nc0 = int(min(long(K_TILE), k_end - k_begin));
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            if (c < nc0) {
                const ulong at = q8_v4_batch_phys_offset<K_TILE>(k_begin, k_sub_slot, pfx_len, c, a.ring, a.n_kv, kvh, d);
                addr_reg[p] = at;
                kc_reg[p]   = *reinterpret_cast<device const uint4*>(kc_ptr + at);
                ks_reg[p]   = ks_ptr[at >> 5];
            } else {
                addr_reg[p] = 0ul;
                kc_reg[p]   = uint4(0u);
                ks_reg[p]   = half(0.0h);
            }
        }
    }

    for (long k_sub = k_begin; k_sub < k_end; k_sub += long(K_TILE)) {
        const int  nc         = int(min(long(K_TILE), k_end - k_sub));
        const bool full_block = (nc == K_TILE) && (k_sub >= lo_max) && (k_sub + long(K_TILE) - 1L <= hi_min);

        // 1. Dequantize prefetched Q8_0 K into padded sKV[32][136].
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half* dst = sKV + c * kV4KvStride + d;
            if (c < nc) v4_dequant_q8_16(dst, kc_reg[p], ks_reg[p]);
            else        v4_zero_16(dst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 1

        // 2. Two 16x16x128 per-SG score GEMMs.
        float sc_lo[8];
        float sc_hi[8];
        {
            auto cS = opS.template get_destination_cooperative_tensor<QType, KHalfType, float>();
            opS.run(tQ_sg, tK_lo, cS);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) sc_lo[k] = cS[uint16_t(k)];
        }
        {
            auto cS = opS.template get_destination_cooperative_tensor<QType, KHalfType, float>();
            opS.run(tQ_sg, tK_hi, cS);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) sc_hi[k] = cS[uint16_t(k)];
        }

        // 3. Issue Q8_0 V DRAM loads into registers.
        uint4 vc_reg[kChunks];
        half  vs_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            if (c < nc) {
                const ulong at = addr_reg[p];
                vc_reg[p] = *reinterpret_cast<device const uint4*>(vc_ptr + at);
                vs_reg[p] = vs_ptr[at >> 5];
            } else {
                vc_reg[p] = uint4(0u);
                vs_reg[p] = half(0.0h);
            }
        }

        // 4. Register online softmax with causal + SWA bounds -> padded sP_sg + sFac_sg.
        bool chg0 = false;
        bool chg1 = false;
        if (full_block) {
            chg0 = v4_regsm_row_step<true>(
                row_valid0 ? sc_lo[0] : -INFINITY, row_valid0 ? sc_lo[1] : -INFINITY,
                row_valid0 ? sc_lo[2] : -INFINITY, row_valid0 ? sc_lo[3] : -INFINITY,
                row_valid0 ? sc_hi[0] : -INFINITY, row_valid0 ? sc_hi[1] : -INFINITY,
                row_valid0 ? sc_hi[2] : -INFINITY, row_valid0 ? sc_hi[3] : -INFINITY,
                row_valid0, cs_r0, cs_c0, lane, m_run[0], l_run[0], sP_sg, sFac_sg);
            chg1 = v4_regsm_row_step<true>(
                row_valid1 ? sc_lo[4] : -INFINITY, row_valid1 ? sc_lo[5] : -INFINITY,
                row_valid1 ? sc_lo[6] : -INFINITY, row_valid1 ? sc_lo[7] : -INFINITY,
                row_valid1 ? sc_hi[4] : -INFINITY, row_valid1 ? sc_hi[5] : -INFINITY,
                row_valid1 ? sc_hi[6] : -INFINITY, row_valid1 ? sc_hi[7] : -INFINITY,
                row_valid1, cs_r0 + 8, cs_c0, lane, m_run[1], l_run[1], sP_sg, sFac_sg);
        } else {
            const int c0_lo = cs_c0;
            const int c0_hi = 16 + cs_c0;
            const int a1 = int(clamp(lo_q0 - k_sub, 0L, long(nc)));
            const int a2 = int(clamp(hi_q0 - k_sub + 1L, 0L, long(nc)));
            const int b1 = int(clamp(lo_q1 - k_sub, 0L, long(nc)));
            const int b2 = int(clamp(hi_q1 - k_sub + 1L, 0L, long(nc)));
            chg0 = v4_regsm_row_step<false>(
                (row_valid0 && c0_lo + 0 >= a1 && c0_lo + 0 < a2) ? sc_lo[0] : -INFINITY,
                (row_valid0 && c0_lo + 1 >= a1 && c0_lo + 1 < a2) ? sc_lo[1] : -INFINITY,
                (row_valid0 && c0_lo + 2 >= a1 && c0_lo + 2 < a2) ? sc_lo[2] : -INFINITY,
                (row_valid0 && c0_lo + 3 >= a1 && c0_lo + 3 < a2) ? sc_lo[3] : -INFINITY,
                (row_valid0 && c0_hi + 0 >= a1 && c0_hi + 0 < a2) ? sc_hi[0] : -INFINITY,
                (row_valid0 && c0_hi + 1 >= a1 && c0_hi + 1 < a2) ? sc_hi[1] : -INFINITY,
                (row_valid0 && c0_hi + 2 >= a1 && c0_hi + 2 < a2) ? sc_hi[2] : -INFINITY,
                (row_valid0 && c0_hi + 3 >= a1 && c0_hi + 3 < a2) ? sc_hi[3] : -INFINITY,
                row_valid0, cs_r0, cs_c0, lane, m_run[0], l_run[0], sP_sg, sFac_sg);
            chg1 = v4_regsm_row_step<false>(
                (row_valid1 && c0_lo + 0 >= b1 && c0_lo + 0 < b2) ? sc_lo[4] : -INFINITY,
                (row_valid1 && c0_lo + 1 >= b1 && c0_lo + 1 < b2) ? sc_lo[5] : -INFINITY,
                (row_valid1 && c0_lo + 2 >= b1 && c0_lo + 2 < b2) ? sc_lo[6] : -INFINITY,
                (row_valid1 && c0_lo + 3 >= b1 && c0_lo + 3 < b2) ? sc_lo[7] : -INFINITY,
                (row_valid1 && c0_hi + 0 >= b1 && c0_hi + 0 < b2) ? sc_hi[4] : -INFINITY,
                (row_valid1 && c0_hi + 1 >= b1 && c0_hi + 1 < b2) ? sc_hi[5] : -INFINITY,
                (row_valid1 && c0_hi + 2 >= b1 && c0_hi + 2 < b2) ? sc_hi[6] : -INFINITY,
                (row_valid1 && c0_hi + 3 >= b1 && c0_hi + 3 < b2) ? sc_hi[7] : -INFINITY,
                row_valid1, cs_r0 + 8, cs_c0, lane, m_run[1], l_run[1], sP_sg, sFac_sg);
        }
        const bool any_chg_sg = simd_any(chg0 || chg1);

        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 2

        // 5. Dequantize prefetched Q8_0 V into padded sKV + conditional SG rescale.
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half* dst = sKV + c * kV4KvStride + d;
            if (c < nc) v4_dequant_q8_16(dst, vc_reg[p], vs_reg[p]);
            else        v4_zero_16(dst);
        }
        if (k_sub > k_begin && any_chg_sg) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
                if (tot0.is_valid_element(i)) {
                    const float f = sFac_sg[tot0.get_multidimensional_index(i)[1]];
                    tot0[i] *= f;
                    tot1[i] *= f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 3

        // 6. Per-SG Output GEMM O_sg += P_sg @ V.
        opO.run(tP_sg, tV_lo, tot0);
        opO.run(tP_sg, tV_hi, tot1);

        // 7. Advance ring slot + prefetch next tile's K + conditional Bar 4.
        const long k_next = k_sub + long(K_TILE);
        if (k_next < k_end) {
            if (a.ring >= K_TILE) {
                k_sub_slot += long(K_TILE);
                if (k_sub_slot >= long(a.ring)) k_sub_slot -= long(a.ring);
            }
            const int nc_next = int(min(long(K_TILE), k_end - k_next));
#pragma clang loop unroll(full)
            for (int p = 0; p < kChunks; ++p) {
                const int it = p * 128 + int(tid);
                const int c  = it >> 3;
                const int d  = (it & 7) << 4;
                if (c < nc_next) {
                    const ulong at = q8_v4_batch_phys_offset<K_TILE>(k_next, k_sub_slot, pfx_len, c, a.ring, a.n_kv, kvh, d);
                    addr_reg[p] = at;
                    kc_reg[p]   = *reinterpret_cast<device const uint4*>(kc_ptr + at);
                    ks_reg[p]   = ks_ptr[at >> 5];
                } else {
                    addr_reg[p] = 0ul;
                    kc_reg[p]   = uint4(0u);
                    ks_reg[p]   = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 4
        }
    }

    if (part_stride > 0) {
        const int out_split = split_off + split_id;
        if ((lane & 9u) == 0u) {
            if (row_valid0) {
                const int gr     = q_sg0 + cs_r0;
                const int q_row  = gr / gqa;
                const int q_g    = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                const ulong slot =
                    (ulong(part_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(part_stride) +
                    ulong(out_split);
                part_m[slot] = (l_run[0] > 0.0f) ? m_run[0] : -INFINITY;
                part_l[slot] = l_run[0];
            }
            if (row_valid1) {
                const int gr     = q_sg0 + cs_r0 + 8;
                const int q_row  = gr / gqa;
                const int q_g    = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                const ulong slot =
                    (ulong(part_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(part_stride) +
                    ulong(out_split);
                part_m[slot] = (l_run[1] > 0.0f) ? m_run[1] : -INFINITY;
                part_l[slot] = l_run[1];
            }
        }
        for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
            if (tot0.is_valid_element(i)) {
                const auto ix = tot0.get_multidimensional_index(i);
                const int rr = int(ix[1]);
                if (rr < n_q_sg) {
                    const int gr     = q_sg0 + rr;
                    const int q_row  = gr / gqa;
                    const int q_g    = gr - q_row * gqa;
                    const int q_head = kvh * gqa + q_g;
                    const ulong slot =
                        (ulong(part_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(part_stride) +
                        ulong(out_split);
                    const ulong base = slot * 128ul;
                    part_o[base + ulong(ix[0])]        = tot0[i];
                    part_o[base + 64ul + ulong(ix[0])] = tot1[i];
                }
            }
        }
    } else {
        if ((lane & 9u) == 0u) {
            sFac_sg[cs_r0]     = (row_valid0 && l_run[0] > 0.0f) ? (1.0f / l_run[0]) : 0.0f;
            sFac_sg[cs_r0 + 8] = (row_valid1 && l_run[1] > 0.0f) ? (1.0f / l_run[1]) : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
            if (tot0.is_valid_element(i)) {
                const auto ix = tot0.get_multidimensional_index(i);
                const int rr = int(ix[1]);
                if (rr < n_q_sg) {
                    const int gr      = q_sg0 + rr;
                    const int q_row   = gr / gqa;
                    const int q_g     = gr - q_row * gqa;
                    const int q_head  = kvh * gqa + q_g;
                    const float inv_l = sFac_sg[rr];
                    const ulong base  = (ulong(src_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul;
                    out[base + ulong(ix[0])]        = tot0[i] * inv_l;
                    out[base + 64ul + ulong(ix[0])] = tot1[i] * inv_l;
                }
            }
        }
    }
}

// =================================================================================================
// Kernel 3: V4_regsm Solo Dev-Q Q8_0 Attention (Q_TILE=64, K_TILE=32, 4 SGs=128 thr).
// Targets solo_32k Global 13L & solo_4k/32k SWA 39L (with pack_q).
// 14,080 B (13.75 KiB) TGSM <= 16 KiB -> 2 TGs/core, 4 TG barriers/iter (3 on last), 0 sg-barriers in loop.
// Supports dynamic `at`, causal + SWA (`window`/`ring`), Tree16 (`d_tree16`), split-K & direct-out.
// Grid: {n_q_tiles, n_splits, n_kv}, Threads: 128 (4 SGs).
// =================================================================================================
kernel void poly_attention_128_q8_v4_regsm_devq(constant AttnQ8MppArgs& a [[buffer(0)]],
                                                uint3 tg [[threadgroup_position_in_grid]],
                                                ushort tid [[thread_index_in_threadgroup]],
                                                ushort sg [[simdgroup_index_in_threadgroup]],
                                                ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int Q_TILE     = 64;
    constexpr int K_TILE     = 32;
    constexpr int kHd        = 128;
    constexpr int M_SG       = 16;
    constexpr int kChunks    = 2;
    constexpr int kKvU4      = (K_TILE * kV4KvStride * 2) / 16;
    constexpr int kPU4PerSg  = (M_SG * kV4PStride * 2) / 16;
    constexpr int kTotalTgsm = (K_TILE * kV4KvStride * 2) + 4 * (M_SG * kV4PStride * 2) + 4 * M_SG * 4;
    static_assert(kTotalTgsm == 14080 && kTotalTgsm <= 16384, "V4 Solo DevQ TGSM must be 14,080 B <= 16 KiB");

    alignas(16) threadgroup uint4 s_kv_raw[kKvU4];
    alignas(16) threadgroup uint4 s_p_raw[4][kPU4PerSg];
    alignas(16) threadgroup float s_fac[4][M_SG];

    threadgroup half*  sKV     = reinterpret_cast<threadgroup half*>(s_kv_raw);
    threadgroup half*  sP_sg   = reinterpret_cast<threadgroup half*>(s_p_raw[sg]);
    threadgroup float* sFac_sg = s_fac[sg];

    const int qt       = int(tg.x);
    const int split_id = int(tg.y);
    const int kvh      = int(tg.z);
    const int gqa      = a.n_head / a.n_kv;
    const int m_tot    = a.rows * gqa;
    const int gr0      = qt * Q_TILE;
    const int n_q      = min(Q_TILE, m_tot - gr0);
    if (n_q <= 0) return;

    const long pos0 = (a.at != nullptr) ? (*static_cast<device const long*>(a.at)) : a.pos0;
    const bool has_tree = (a.d_tree16 != nullptr);
    device const uchar*  tree_depth = has_tree ? (static_cast<device const uchar*>(a.d_tree16) + 24ul) : nullptr;
    device const ushort* tree_mask  = has_tree ? reinterpret_cast<device const ushort*>(
        static_cast<device const uchar*>(a.d_tree16) + 56ul) : nullptr;

    const int  r_first   = gr0 / gqa;
    const int  r_last    = (gr0 + n_q - 1) / gqa;
    const long tile_lo   = (a.window > 0)
                               ? max(0L, pos0 + (has_tree ? 0L : long(r_first)) - long(a.window) + 1L)
                               : 0L;
    const long tile_hi   = pos0 + long(r_last);
    const long tile_keys = max(0L, tile_hi - tile_lo + 1L);

    const int  n_splits  = max(a.n_splits, 1);
    const long n_kblocks = (tile_keys + long(K_TILE) - 1L) / long(K_TILE);
    const long q_blk     = n_kblocks / long(n_splits);
    const long r_blk     = n_kblocks % long(n_splits);
    const long b_begin   = long(split_id) * q_blk + min(long(split_id), r_blk);
    const long b_end     = b_begin + q_blk + (long(split_id) < r_blk ? 1L : 0L);
    const long k_begin   = tile_lo + b_begin * long(K_TILE);
    const long k_end     = min(tile_hi + 1L, tile_lo + b_end * long(K_TILE));

    device float* part_o = static_cast<device float*>(a.part_o);
    device float* part_m = static_cast<device float*>(a.part_m);
    device float* part_l = static_cast<device float*>(a.part_l);
    device float* out    = static_cast<device float*>(a.out);

    if (k_begin >= k_end) {
        if (n_splits > 1) {
            for (int rr = int(tid); rr < n_q; rr += 128) {
                const int gr     = gr0 + rr;
                const int q_row  = gr / gqa;
                const int q_g    = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
                part_m[slot] = -INFINITY;
                part_l[slot] = 0.0f;
            }
        } else {
            for (int it = int(tid); it < n_q * 32; it += 128) {
                const int rr     = it >> 5;
                const int d4     = it & 31;
                const int gr     = gr0 + rr;
                const int q_row  = gr / gqa;
                const int q_g    = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                reinterpret_cast<device float4*>(
                    out + (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul)[d4] = float4(0.0f);
            }
        }
        return;
    }

    const int q_sg0     = gr0 + int(sg) * M_SG;
    const int n_q_sg    = clamp(m_tot - q_sg0, 0, M_SG);
    const int q_ptr_row = (q_sg0 + M_SG <= a.q_stride_m) ? q_sg0 : 0;

    device half* q_h_sg = static_cast<device half*>(const_cast<device void*>(a.q)) +
                          (ulong(kvh) * ulong(a.q_stride_m) + ulong(q_ptr_row)) * 128ul;
    tensor<device half,      dextents<int32_t, 2>, tensor_inline> tQ_sg(q_h_sg, dextents<int32_t, 2>(kHd, M_SG));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tKV_f(sKV,    dextents<int32_t, 2>(kV4KvStride, K_TILE));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP_f(sP_sg,   dextents<int32_t, 2>(kV4PStride, M_SG));

    auto tK_lo = tKV_f.template slice<128, 16>(0, 0);
    auto tK_hi = tKV_f.template slice<128, 16>(0, 16);
    auto tV_lo = tKV_f.template slice<64, 32>(0, 0);
    auto tV_hi = tKV_f.template slice<64, 32>(64, 0);
    auto tP_sg = tP_f.template slice<32, 16>(0, 0);

    constexpr auto dS = matmul2d_descriptor(M_SG, 16, kHd, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(M_SG, 64, K_TILE, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    using QType     = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ_sg)>;
    using KHalfType = __tensor_ops_detail::__remove_addrspace_t<decltype(tK_lo)>;
    using PType     = __tensor_ops_detail::__remove_addrspace_t<decltype(tP_sg)>;
    using VHalfType = __tensor_ops_detail::__remove_addrspace_t<decltype(tV_lo)>;

    auto tot0 = opO.template get_destination_cooperative_tensor<PType, VHalfType, float>();
    auto tot1 = opO.template get_destination_cooperative_tensor<PType, VHalfType, float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
        if (tot0.is_valid_element(i)) {
            tot0[i] = 0.0f;
            tot1[i] = 0.0f;
        }
    }

    int cs_c0 = 0;
    int cs_r0 = 0;
    {
        auto cS_meta = opS.template get_destination_cooperative_tensor<QType, KHalfType, float>();
        const auto ix0 = cS_meta.get_multidimensional_index(uint16_t(0));
        cs_c0 = int(ix0[0]);
        cs_r0 = int(ix0[1]);
    }
    const bool   row_valid0 = (cs_r0 < n_q_sg);
    const bool   row_valid1 = (cs_r0 + 8 < n_q_sg);
    const int    qi_row0    = row_valid0 ? ((q_sg0 + cs_r0) / gqa) : 0;
    const int    qi_row1    = row_valid1 ? ((q_sg0 + cs_r0 + 8) / gqa) : 0;
    const long   q_depth0   = has_tree ? long(tree_depth[qi_row0]) : long(qi_row0);
    const long   q_depth1   = has_tree ? long(tree_depth[qi_row1]) : long(qi_row1);
    const ushort q_tmask0   = has_tree ? tree_mask[qi_row0] : ushort(0xffffu);
    const ushort q_tmask1   = has_tree ? tree_mask[qi_row1] : ushort(0xffffu);
    const long   lo_q0      = (a.window > 0) ? max(0L, pos0 + q_depth0 - long(a.window) + 1L) : 0L;
    const long   lo_q1      = (a.window > 0) ? max(0L, pos0 + q_depth1 - long(a.window) + 1L) : 0L;
    const long   hi_q0      = pos0 + long(qi_row0);
    const long   hi_q1      = pos0 + long(qi_row1);
    const long   lo_max     = (a.window > 0)
                                  ? max(0L, pos0 + long(has_tree ? (a.rows - 1) : r_last) - long(a.window) + 1L)
                                  : 0L;
    const long   hi_min     = has_tree ? (pos0 - 1L) : (pos0 + long(r_first));

    device const char* kc_ptr = static_cast<device const char*>(a.k_codes);
    device const half* ks_ptr = static_cast<device const half*>(a.k_scales);
    device const char* vc_ptr = static_cast<device const char*>(a.v_codes);
    device const half* vs_ptr = static_cast<device const half*>(a.v_scales);

    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};
    long k_sub_slot = (a.ring > 0) ? (k_begin % long(a.ring)) : k_begin;

    // Prologue: prefetch first K tile into registers.
    ulong addr_reg[kChunks];
    uint4 kc_reg[kChunks];
    half  ks_reg[kChunks];
    {
        const int nc0 = int(min(long(K_TILE), k_end - k_begin));
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            if (c < nc0) {
                const ulong at = q8_v4_solo_phys_offset<K_TILE>(k_begin, k_sub_slot, c, a.ring, a.n_kv, kvh, d);
                addr_reg[p] = at;
                kc_reg[p]   = *reinterpret_cast<device const uint4*>(kc_ptr + at);
                ks_reg[p]   = ks_ptr[at >> 5];
            } else {
                addr_reg[p] = 0ul;
                kc_reg[p]   = uint4(0u);
                ks_reg[p]   = half(0.0h);
            }
        }
    }

    for (long k_sub = k_begin; k_sub < k_end; k_sub += long(K_TILE)) {
        const int  nc         = int(min(long(K_TILE), k_end - k_sub));
        const bool full_block = (nc == K_TILE) && (k_sub >= lo_max) && (k_sub + long(K_TILE) - 1L <= hi_min);

        // 1. Dequantize prefetched Q8_0 K into padded sKV[32][136].
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half* dst = sKV + c * kV4KvStride + d;
            if (c < nc) v4_dequant_q8_16(dst, kc_reg[p], ks_reg[p]);
            else        v4_zero_16(dst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 1

        // 2. Two 16x16x128 per-SG score GEMMs.
        float sc_lo[8];
        float sc_hi[8];
        {
            auto cS = opS.template get_destination_cooperative_tensor<QType, KHalfType, float>();
            opS.run(tQ_sg, tK_lo, cS);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) sc_lo[k] = cS[uint16_t(k)];
        }
        {
            auto cS = opS.template get_destination_cooperative_tensor<QType, KHalfType, float>();
            opS.run(tQ_sg, tK_hi, cS);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) sc_hi[k] = cS[uint16_t(k)];
        }

        // 3. Issue Q8_0 V DRAM loads into registers.
        uint4 vc_reg[kChunks];
        half  vs_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            if (c < nc) {
                const ulong at = addr_reg[p];
                vc_reg[p] = *reinterpret_cast<device const uint4*>(vc_ptr + at);
                vs_reg[p] = vs_ptr[at >> 5];
            } else {
                vc_reg[p] = uint4(0u);
                vs_reg[p] = half(0.0h);
            }
        }

        // 4. Register online softmax (causal + SWA + Tree16) -> padded sP_sg + sFac_sg.
        bool chg0 = false;
        bool chg1 = false;
        if (full_block) {
            chg0 = v4_regsm_row_step<true>(
                row_valid0 ? sc_lo[0] : -INFINITY, row_valid0 ? sc_lo[1] : -INFINITY,
                row_valid0 ? sc_lo[2] : -INFINITY, row_valid0 ? sc_lo[3] : -INFINITY,
                row_valid0 ? sc_hi[0] : -INFINITY, row_valid0 ? sc_hi[1] : -INFINITY,
                row_valid0 ? sc_hi[2] : -INFINITY, row_valid0 ? sc_hi[3] : -INFINITY,
                row_valid0, cs_r0, cs_c0, lane, m_run[0], l_run[0], sP_sg, sFac_sg);
            chg1 = v4_regsm_row_step<true>(
                row_valid1 ? sc_lo[4] : -INFINITY, row_valid1 ? sc_lo[5] : -INFINITY,
                row_valid1 ? sc_lo[6] : -INFINITY, row_valid1 ? sc_lo[7] : -INFINITY,
                row_valid1 ? sc_hi[4] : -INFINITY, row_valid1 ? sc_hi[5] : -INFINITY,
                row_valid1 ? sc_hi[6] : -INFINITY, row_valid1 ? sc_hi[7] : -INFINITY,
                row_valid1, cs_r0 + 8, cs_c0, lane, m_run[1], l_run[1], sP_sg, sFac_sg);
        } else {
            const int c0_lo = cs_c0;
            const int c0_hi = 16 + cs_c0;
            const int a1 = int(clamp(lo_q0 - k_sub, 0L, long(nc)));
            const int a2 = int(clamp(hi_q0 - k_sub + 1L, 0L, long(nc)));
            const int b1 = int(clamp(lo_q1 - k_sub, 0L, long(nc)));
            const int b2 = int(clamp(hi_q1 - k_sub + 1L, 0L, long(nc)));
            chg0 = v4_regsm_row_step<false>(
                row_valid0 ? v4_mask_solo_score(sc_lo[0], c0_lo + 0, a1, a2, has_tree, k_sub, pos0, lo_q0, q_tmask0, a.window, tree_depth) : -INFINITY,
                row_valid0 ? v4_mask_solo_score(sc_lo[1], c0_lo + 1, a1, a2, has_tree, k_sub, pos0, lo_q0, q_tmask0, a.window, tree_depth) : -INFINITY,
                row_valid0 ? v4_mask_solo_score(sc_lo[2], c0_lo + 2, a1, a2, has_tree, k_sub, pos0, lo_q0, q_tmask0, a.window, tree_depth) : -INFINITY,
                row_valid0 ? v4_mask_solo_score(sc_lo[3], c0_lo + 3, a1, a2, has_tree, k_sub, pos0, lo_q0, q_tmask0, a.window, tree_depth) : -INFINITY,
                row_valid0 ? v4_mask_solo_score(sc_hi[0], c0_hi + 0, a1, a2, has_tree, k_sub, pos0, lo_q0, q_tmask0, a.window, tree_depth) : -INFINITY,
                row_valid0 ? v4_mask_solo_score(sc_hi[1], c0_hi + 1, a1, a2, has_tree, k_sub, pos0, lo_q0, q_tmask0, a.window, tree_depth) : -INFINITY,
                row_valid0 ? v4_mask_solo_score(sc_hi[2], c0_hi + 2, a1, a2, has_tree, k_sub, pos0, lo_q0, q_tmask0, a.window, tree_depth) : -INFINITY,
                row_valid0 ? v4_mask_solo_score(sc_hi[3], c0_hi + 3, a1, a2, has_tree, k_sub, pos0, lo_q0, q_tmask0, a.window, tree_depth) : -INFINITY,
                row_valid0, cs_r0, cs_c0, lane, m_run[0], l_run[0], sP_sg, sFac_sg);
            chg1 = v4_regsm_row_step<false>(
                row_valid1 ? v4_mask_solo_score(sc_lo[4], c0_lo + 0, b1, b2, has_tree, k_sub, pos0, lo_q1, q_tmask1, a.window, tree_depth) : -INFINITY,
                row_valid1 ? v4_mask_solo_score(sc_lo[5], c0_lo + 1, b1, b2, has_tree, k_sub, pos0, lo_q1, q_tmask1, a.window, tree_depth) : -INFINITY,
                row_valid1 ? v4_mask_solo_score(sc_lo[6], c0_lo + 2, b1, b2, has_tree, k_sub, pos0, lo_q1, q_tmask1, a.window, tree_depth) : -INFINITY,
                row_valid1 ? v4_mask_solo_score(sc_lo[7], c0_lo + 3, b1, b2, has_tree, k_sub, pos0, lo_q1, q_tmask1, a.window, tree_depth) : -INFINITY,
                row_valid1 ? v4_mask_solo_score(sc_hi[4], c0_hi + 0, b1, b2, has_tree, k_sub, pos0, lo_q1, q_tmask1, a.window, tree_depth) : -INFINITY,
                row_valid1 ? v4_mask_solo_score(sc_hi[5], c0_hi + 1, b1, b2, has_tree, k_sub, pos0, lo_q1, q_tmask1, a.window, tree_depth) : -INFINITY,
                row_valid1 ? v4_mask_solo_score(sc_hi[6], c0_hi + 2, b1, b2, has_tree, k_sub, pos0, lo_q1, q_tmask1, a.window, tree_depth) : -INFINITY,
                row_valid1 ? v4_mask_solo_score(sc_hi[7], c0_hi + 3, b1, b2, has_tree, k_sub, pos0, lo_q1, q_tmask1, a.window, tree_depth) : -INFINITY,
                row_valid1, cs_r0 + 8, cs_c0, lane, m_run[1], l_run[1], sP_sg, sFac_sg);
        }
        const bool any_chg_sg = simd_any(chg0 || chg1);

        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 2

        // 5. Dequantize prefetched Q8_0 V into padded sKV + conditional SG rescale.
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half* dst = sKV + c * kV4KvStride + d;
            if (c < nc) v4_dequant_q8_16(dst, vc_reg[p], vs_reg[p]);
            else        v4_zero_16(dst);
        }
        if (k_sub > k_begin && any_chg_sg) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
                if (tot0.is_valid_element(i)) {
                    const float f = sFac_sg[tot0.get_multidimensional_index(i)[1]];
                    tot0[i] *= f;
                    tot1[i] *= f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 3

        // 6. Per-SG Output GEMM O_sg += P_sg @ V.
        opO.run(tP_sg, tV_lo, tot0);
        opO.run(tP_sg, tV_hi, tot1);

        // 7. Advance ring slot + prefetch next tile's K + conditional Bar 4.
        const long k_next = k_sub + long(K_TILE);
        if (k_next < k_end) {
            if (a.ring >= K_TILE) {
                k_sub_slot += long(K_TILE);
                if (k_sub_slot >= long(a.ring)) k_sub_slot -= long(a.ring);
            }
            const int nc_next = int(min(long(K_TILE), k_end - k_next));
#pragma clang loop unroll(full)
            for (int p = 0; p < kChunks; ++p) {
                const int it = p * 128 + int(tid);
                const int c  = it >> 3;
                const int d  = (it & 7) << 4;
                if (c < nc_next) {
                    const ulong at = q8_v4_solo_phys_offset<K_TILE>(k_next, k_sub_slot, c, a.ring, a.n_kv, kvh, d);
                    addr_reg[p] = at;
                    kc_reg[p]   = *reinterpret_cast<device const uint4*>(kc_ptr + at);
                    ks_reg[p]   = ks_ptr[at >> 5];
                } else {
                    addr_reg[p] = 0ul;
                    kc_reg[p]   = uint4(0u);
                    ks_reg[p]   = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 4
        }
    }

    if (n_splits > 1) {
        if ((lane & 9u) == 0u) {
            if (row_valid0) {
                const int gr     = q_sg0 + cs_r0;
                const int q_row  = gr / gqa;
                const int q_g    = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
                part_m[slot] = (l_run[0] > 0.0f) ? m_run[0] : -INFINITY;
                part_l[slot] = l_run[0];
            }
            if (row_valid1) {
                const int gr     = q_sg0 + cs_r0 + 8;
                const int q_row  = gr / gqa;
                const int q_g    = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
                part_m[slot] = (l_run[1] > 0.0f) ? m_run[1] : -INFINITY;
                part_l[slot] = l_run[1];
            }
        }
        for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
            if (tot0.is_valid_element(i)) {
                const auto ix = tot0.get_multidimensional_index(i);
                const int rr = int(ix[1]);
                if (rr < n_q_sg) {
                    const int gr     = q_sg0 + rr;
                    const int q_row  = gr / gqa;
                    const int q_g    = gr - q_row * gqa;
                    const int q_head = kvh * gqa + q_g;
                    const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
                    const ulong base = slot * 128ul;
                    part_o[base + ulong(ix[0])]        = tot0[i];
                    part_o[base + 64ul + ulong(ix[0])] = tot1[i];
                }
            }
        }
    } else {
        if ((lane & 9u) == 0u) {
            sFac_sg[cs_r0]     = (row_valid0 && l_run[0] > 0.0f) ? (1.0f / l_run[0]) : 0.0f;
            sFac_sg[cs_r0 + 8] = (row_valid1 && l_run[1] > 0.0f) ? (1.0f / l_run[1]) : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
            if (tot0.is_valid_element(i)) {
                const auto ix = tot0.get_multidimensional_index(i);
                const int rr = int(ix[1]);
                if (rr < n_q_sg) {
                    const int gr      = q_sg0 + rr;
                    const int q_row   = gr / gqa;
                    const int q_g     = gr - q_row * gqa;
                    const int q_head  = kvh * gqa + q_g;
                    const float inv_l = sFac_sg[rr];
                    const ulong base  = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul;
                    out[base + ulong(ix[0])]        = tot0[i] * inv_l;
                    out[base + 64ul + ulong(ix[0])] = tot1[i] * inv_l;
                }
            }
        }
    }
}

)MSL";

}  // namespace strata::poly::metal_detail
