// metal/src/poly/muse_attn_q8_v5_msl.hpp - Apple10 Pro 64G+ Metal 4 MPP Q8_0
// V5 Zero-sP / Zero-sFac Register-cP Attention MSL kernels (head_dim == 128, K_TILE == 32):
//   - Single 16x32x128 per-SG score GEMM (cS) whose cooperative-tensor fragment layout is
//     verified at runtime to be 1-to-1 element-and-lane identical to opO's left-input
//     cooperative_tensor cP (16x64x32, <half, half, float>), eliminating sP (-5.0 KiB) completely.
//   - tot0/tot1 (16x64x32 dest float) share the exact same 2 rows (r0, r0+8) per lane across
//     4 blocks of 4 contiguous columns (16*b + cs_c0 + 0..3), eliminating sFac (-0.25 KiB)
//     and enabling register-only conditional rescaling + coalesced float4 epilogue stores.
//   - TGSM = sKV[32][136] ONLY = 8,704 B (8.50 KiB <= 16 KiB) -> 2 TGs/core for BOTH:
//       * 4-SG (128 thr) Q_TILE=64  (kChunks=2): Solo, CoW (m_tot < 256), Batched SWA/non-CoW
//       * 8-SG (256 thr) Q_TILE=128 (kChunks=1): Solo & CoW (2x fewer Q8_0 KV DRAM reads & dequants)
//   - 4 TG barriers per K=32 iter (3 on final tile), 0 simdgroup_barriers inside the K-loop,
//     V DRAM prefetch overlapped with register softmax + next-K DRAM prefetch overlapped with Bar 4.
//
// Always compiled with fast_math = false (MTL::MathModeSafe) for exact -INFINITY guards.
// Apple10 Metal 4 safety: M_SG == 16 != 32, <= 2 output accs/SG, TG-uniform barriers around all
// shared TGSM writes (inactive SGs with n_q_sg == 0 participate in all KV loads and TG barriers).
#pragma once

namespace strata::poly::metal_detail {

inline constexpr const char* kMuseAttnQ8V5LibName = "poly_muse_attn_q8_v5";

inline constexpr const char* kMuseAttnQ8V5MslSource = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constexpr constant int kV5KvStride = 136;  // 136 halves = 272 B = 17 x 16 B (16B-aligned, odd banks)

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
inline ulong q8_v5_solo_phys_offset(long k_sub, long k_sub_slot, int c, int ring, int n_kv, int kvh, int d) {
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
inline ulong q8_v5_batch_phys_offset(long k_sub, long k_sub_slot, long pfx_len, int c, int ring, int n_kv, int kvh, int d) {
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

inline void v5_dequant_q8_16(threadgroup half* dst_base, uint4 raw16, half hsc) {
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(dst_base);
    dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
    dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
    dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
    dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
}

inline void v5_zero_16(threadgroup half* dst_base) {
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(dst_base);
    dst[0] = half4(0.0h);
    dst[1] = half4(0.0h);
    dst[2] = half4(0.0h);
    dst[3] = half4(0.0h);
}

inline float v5_mask_solo_score(float val, int c, int c1, int c2,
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

// Register-only online softmax over 32 keys (8 scores per lane across 4 peer lanes
// {lane, ^1, ^8, ^9}) writing 8 half weights directly into register outputs (zero sP, zero sFac).
// Returns true iff m_run increased from an already-valid finite running max.
template <bool FULL_BLOCK>
inline bool v5_regsm_32(float s0, float s1, float s2, float s3,
                        float s4, float s5, float s6, float s7,
                        bool row_valid,
                        thread float& m_run,
                        thread float& l_run,
                        thread float& corr_out,
                        thread half& p0, thread half& p1, thread half& p2, thread half& p3,
                        thread half& p4, thread half& p5, thread half& p6, thread half& p7) {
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

    p0 = half(w0); p1 = half(w1); p2 = half(w2); p3 = half(w3);
    p4 = half(w4); p5 = half(w5); p6 = half(w6); p7 = half(w7);

    float l_part = ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7));
    l_part += simd_shuffle_xor(l_part, 1u);
    l_part += simd_shuffle_xor(l_part, 8u);

    if (has_valid) {
        m_run = m_new;
        l_run = m_old_v ? fma(l_run, corr, l_part) : l_part;
    }
    corr_out = corr;
    return chg;
}

// =================================================================================================
// Kernel 0: One-time 1-TG cooperative-tensor layout probe for D = 128 V5 register-cP kernels.
// Verifies:
//   1) Dev-Q x TG-K (16x32x128) cS exact 16-element (2 blocks x 4 cols x 2 rows) + xor{1,8} + canonical writer;
//   2) opO left-input cooperative_tensor cP (16x64x32 <half,half,float>) is 1-to-1 identical to cS;
//   3) opO dest cooperative_tensor tot (16x64x32 float) exact 32-element (4 blocks x 4 cols x 2 rows)
//      + bijective 1024-element coverage.
// Grid: {1, 1, 1}, Threads: 32, 128, or 256.
// =================================================================================================
kernel void muse_attn_q8_v5_layout_probe(device uint* ok_out [[buffer(0)]],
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

    using TqDev   = tensor<device half,      dextents<int32_t, 2>, tensor_inline>;
    using TkvFull = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TkFull  = __tensor_ops_detail::__remove_addrspace_t<
        decltype(static_cast<thread TkvFull*>(nullptr)->template slice<128, 32>(0, 0))>;
    using TvHalf  = __tensor_ops_detail::__remove_addrspace_t<
        decltype(static_cast<thread TkvFull*>(nullptr)->template slice<64, 32>(0, 0))>;

    constexpr auto dS = matmul2d_descriptor(16, 32, 128, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(16, 64, 32, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    bool lane_ok = true;
    int c0 = -1;
    int r0 = -1;

    // 1. Verify cS (16x32x128, 1-SG).
    auto cS = opS.template get_destination_cooperative_tensor<TqDev, TkFull, float>();
    if (cS.get_capacity() != 16u) {
        lane_ok = false;
    } else {
        for (uint16_t i = 0; i < 16u; ++i) {
            if (!cS.is_valid_element(i)) lane_ok = false;
        }
        if (lane_ok) {
            const auto ix0 = cS.get_multidimensional_index(uint16_t(0));
            c0 = int(ix0[0]);
            r0 = int(ix0[1]);
            if ((c0 & 3) != 0 || c0 < 0 || c0 > 12 || r0 < 0 || r0 >= 8) {
                lane_ok = false;
            }
            for (uint16_t b = 0; b < 2u && lane_ok; ++b) {
                for (uint16_t k = 0; k < 4u && lane_ok; ++k) {
                    const auto ixa = cS.get_multidimensional_index(uint16_t(b * 8u + k));
                    const auto ixb = cS.get_multidimensional_index(uint16_t(b * 8u + 4u + k));
                    const int ec = int(b) * 16 + c0 + int(k);
                    if (int(ixa[0]) != ec || int(ixa[1]) != r0 ||
                        int(ixb[0]) != ec || int(ixb[1]) != r0 + 8) {
                        lane_ok = false;
                    }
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

    // 2. Verify cP (16x64x32 left <half, half, float>) is 1-to-1 identical to cS across all 16 elements.
    auto cP = opO.template get_left_input_cooperative_tensor<half, half, float>();
    if (cP.get_capacity() != 16u || !lane_ok) {
        lane_ok = false;
    } else {
        for (uint16_t i = 0; i < 16u; ++i) {
            if (!cP.is_valid_element(i)) {
                lane_ok = false;
                break;
            }
            const auto ix_s = cS.get_multidimensional_index(i);
            const auto ix_p = cP.get_multidimensional_index(i);
            if (int(ix_s[0]) != int(ix_p[0]) || int(ix_s[1]) != int(ix_p[1])) {
                lane_ok = false;
            }
        }
    }

    // 3. Verify tot (16x64x32 dest float) exact 4-block x 4-col x 2-row layout + bijective coverage.
    auto tot = opO.template get_destination_cooperative_tensor<decltype(cP), TvHalf, float>();
    if (tot.get_capacity() != 32u || !lane_ok) {
        lane_ok = false;
    } else {
        uint valid_cnt = 0u;
        for (uint16_t b = 0; b < 4u && lane_ok; ++b) {
            for (uint16_t k = 0; k < 4u && lane_ok; ++k) {
                const uint16_t ia = uint16_t(b * 8u + k);
                const uint16_t ib = uint16_t(b * 8u + 4u + k);
                if (!tot.is_valid_element(ia) || !tot.is_valid_element(ib)) {
                    lane_ok = false;
                    break;
                }
                const auto ixa = tot.get_multidimensional_index(ia);
                const auto ixb = tot.get_multidimensional_index(ib);
                const int ec = int(b) * 16 + c0 + int(k);
                if (int(ixa[0]) != ec || int(ixa[1]) != r0 ||
                    int(ixb[0]) != ec || int(ixb[1]) != r0 + 8) {
                    lane_ok = false;
                } else if (warp == 0u) {
                    const uint bit_a = uint(r0 * 64 + ec);
                    const uint ma = 1u << (bit_a & 31u);
                    if ((atomic_fetch_or_explicit(&s_seen[bit_a >> 5u], ma, memory_order_relaxed) & ma) != 0u) {
                        lane_ok = false;
                    }
                    const uint bit_b = uint((r0 + 8) * 64 + ec);
                    const uint mb = 1u << (bit_b & 31u);
                    if ((atomic_fetch_or_explicit(&s_seen[bit_b >> 5u], mb, memory_order_relaxed) & mb) != 0u) {
                        lane_ok = false;
                    }
                }
                valid_cnt += 2u;
            }
        }
        if (simd_sum(valid_cnt) != 1024u) lane_ok = false;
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
// Kernel 1a/1b: V5 Solo Dev-Q Q8_0 Attention (Zero-sP, Zero-sFac, sKV[32][136] = 8,704 B = 8.50 KiB).
//   - SG_T = 4 (128 thr, Q_TILE=64,  kChunks=2): poly_attention_128_q8_v5_64x32_regcp
//   - SG_T = 8 (256 thr, Q_TILE=128, kChunks=1): poly_attention_128_q8_v5_128x32_regcp
// Supports dynamic `at`, causal + SWA (`window`/`ring`), Tree16 (`d_tree16`), split-K & direct-out,
// empty splits, and partial-tile m_tot tail masking (inactive SGs participate in all TG barriers).
// Grid: {n_q_tiles, n_splits, n_kv}, Threads: SG_T * 32.
// =================================================================================================
template <int SG_T>
kernel void poly_attention_128_q8_v5_regcp_impl(constant AttnQ8MppArgs& a [[buffer(0)]],
                                                uint3 tg [[threadgroup_position_in_grid]],
                                                ushort tid [[thread_index_in_threadgroup]],
                                                ushort sg [[simdgroup_index_in_threadgroup]],
                                                ushort lane [[thread_index_in_simdgroup]]) {
    static_assert(SG_T == 4 || SG_T == 8, "SG_T must be 4 or 8");
    constexpr int Q_TILE  = SG_T * 16;
    constexpr int K_TILE  = 32;
    constexpr int NTH     = SG_T * 32;
    constexpr int kHd     = 128;
    constexpr int M_SG    = 16;
    constexpr int kChunks = 256 / NTH;  // 2 for SG_T=4, 1 for SG_T=8
    constexpr int kKvU4   = (K_TILE * kV5KvStride * 2) / 16;  // 544 uint4 = 8,704 B (8.50 KiB)
    static_assert(K_TILE * kV5KvStride * 2 == 8704, "V5 Solo TGSM must be 8,704 B (8.50 KiB)");

    alignas(16) threadgroup uint4 s_kv_raw[kKvU4];
    threadgroup half* sKV = reinterpret_cast<threadgroup half*>(s_kv_raw);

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
            for (int rr = int(tid); rr < n_q; rr += NTH) {
                const int gr     = gr0 + rr;
                const int q_row  = gr / gqa;
                const int q_g    = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
                part_m[slot] = -INFINITY;
                part_l[slot] = 0.0f;
            }
        } else {
            for (int it = int(tid); it < n_q * 32; it += NTH) {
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
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tKV_f(sKV,    dextents<int32_t, 2>(kV5KvStride, K_TILE));
    auto tK_all = tKV_f.template slice<128, 32>(0, 0);
    auto tV_lo  = tKV_f.template slice<64, 32>(0, 0);
    auto tV_hi  = tKV_f.template slice<64, 32>(64, 0);

    constexpr auto dS = matmul2d_descriptor(M_SG, K_TILE, kHd, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(M_SG, 64, K_TILE, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    using QType     = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ_sg)>;
    using KFullType = __tensor_ops_detail::__remove_addrspace_t<decltype(tK_all)>;
    using VHalfType = __tensor_ops_detail::__remove_addrspace_t<decltype(tV_lo)>;

    auto cP_proto = opO.template get_left_input_cooperative_tensor<half, half, float>();
    using PType   = __tensor_ops_detail::__remove_addrspace_t<decltype(cP_proto)>;

    auto tot0 = opO.template get_destination_cooperative_tensor<PType, VHalfType, float>();
    auto tot1 = opO.template get_destination_cooperative_tensor<PType, VHalfType, float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < 32u; ++i) {
        tot0[i] = 0.0f;
        tot1[i] = 0.0f;
    }

    int cs_c0 = 0;
    int cs_r0 = 0;
    {
        auto cS_meta = opS.template get_destination_cooperative_tensor<QType, KFullType, float>();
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
            const int it = p * NTH + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            if (c < nc0) {
                const ulong at = q8_v5_solo_phys_offset<K_TILE>(k_begin, k_sub_slot, c, a.ring, a.n_kv, kvh, d);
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
            const int it = p * NTH + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half* dst = sKV + c * kV5KvStride + d;
            if (c < nc) v5_dequant_q8_16(dst, kc_reg[p], ks_reg[p]);
            else        v5_zero_16(dst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 1

        // 2. Single 16x32x128 per-SG score GEMM (reads tQ_sg once per 32 keys).
        float sc[16];
        if (n_q_sg > 0) {
            auto cS = opS.template get_destination_cooperative_tensor<QType, KFullType, float>();
            opS.run(tQ_sg, tK_all, cS);
#pragma clang loop unroll(full)
            for (int k = 0; k < 16; ++k) sc[k] = cS[uint16_t(k)];
        }

        // 3. Prefetch Q8_0 V from DRAM while softmax runs (overlapped with Bar 2).
        uint4 vc_reg[kChunks];
        half  vs_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * NTH + int(tid);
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

        // 4. Register-only online softmax (causal + SWA + Tree16) -> 1-to-1 fill into register cP.
        auto cP = opO.template get_left_input_cooperative_tensor<half, half, float>();
        float corr0 = 1.0f;
        float corr1 = 1.0f;
        bool  chg0  = false;
        bool  chg1  = false;
        if (n_q_sg > 0) {
            half p0, p1, p2, p3, p4, p5, p6, p7;
            if (full_block) {
                chg0 = v5_regsm_32<true>(
                    row_valid0 ? sc[0]  : -INFINITY, row_valid0 ? sc[1]  : -INFINITY,
                    row_valid0 ? sc[2]  : -INFINITY, row_valid0 ? sc[3]  : -INFINITY,
                    row_valid0 ? sc[8]  : -INFINITY, row_valid0 ? sc[9]  : -INFINITY,
                    row_valid0 ? sc[10] : -INFINITY, row_valid0 ? sc[11] : -INFINITY,
                    row_valid0, m_run[0], l_run[0], corr0, p0, p1, p2, p3, p4, p5, p6, p7);
                cP[0] = p0; cP[1] = p1; cP[2]  = p2; cP[3]  = p3;
                cP[8] = p4; cP[9] = p5; cP[10] = p6; cP[11] = p7;

                chg1 = v5_regsm_32<true>(
                    row_valid1 ? sc[4]  : -INFINITY, row_valid1 ? sc[5]  : -INFINITY,
                    row_valid1 ? sc[6]  : -INFINITY, row_valid1 ? sc[7]  : -INFINITY,
                    row_valid1 ? sc[12] : -INFINITY, row_valid1 ? sc[13] : -INFINITY,
                    row_valid1 ? sc[14] : -INFINITY, row_valid1 ? sc[15] : -INFINITY,
                    row_valid1, m_run[1], l_run[1], corr1, p0, p1, p2, p3, p4, p5, p6, p7);
                cP[4]  = p0; cP[5]  = p1; cP[6]  = p2; cP[7]  = p3;
                cP[12] = p4; cP[13] = p5; cP[14] = p6; cP[15] = p7;
            } else {
                const int c_a = cs_c0;
                const int c_b = 16 + cs_c0;
                const int a1  = int(clamp(lo_q0 - k_sub, 0L, long(nc)));
                const int a2  = int(clamp(hi_q0 - k_sub + 1L, 0L, long(nc)));
                const int b1  = int(clamp(lo_q1 - k_sub, 0L, long(nc)));
                const int b2  = int(clamp(hi_q1 - k_sub + 1L, 0L, long(nc)));

                chg0 = v5_regsm_32<false>(
                    row_valid0 ? v5_mask_solo_score(sc[0],  c_a + 0, a1, a2, has_tree, k_sub, pos0, lo_q0, q_tmask0, a.window, tree_depth) : -INFINITY,
                    row_valid0 ? v5_mask_solo_score(sc[1],  c_a + 1, a1, a2, has_tree, k_sub, pos0, lo_q0, q_tmask0, a.window, tree_depth) : -INFINITY,
                    row_valid0 ? v5_mask_solo_score(sc[2],  c_a + 2, a1, a2, has_tree, k_sub, pos0, lo_q0, q_tmask0, a.window, tree_depth) : -INFINITY,
                    row_valid0 ? v5_mask_solo_score(sc[3],  c_a + 3, a1, a2, has_tree, k_sub, pos0, lo_q0, q_tmask0, a.window, tree_depth) : -INFINITY,
                    row_valid0 ? v5_mask_solo_score(sc[8],  c_b + 0, a1, a2, has_tree, k_sub, pos0, lo_q0, q_tmask0, a.window, tree_depth) : -INFINITY,
                    row_valid0 ? v5_mask_solo_score(sc[9],  c_b + 1, a1, a2, has_tree, k_sub, pos0, lo_q0, q_tmask0, a.window, tree_depth) : -INFINITY,
                    row_valid0 ? v5_mask_solo_score(sc[10], c_b + 2, a1, a2, has_tree, k_sub, pos0, lo_q0, q_tmask0, a.window, tree_depth) : -INFINITY,
                    row_valid0 ? v5_mask_solo_score(sc[11], c_b + 3, a1, a2, has_tree, k_sub, pos0, lo_q0, q_tmask0, a.window, tree_depth) : -INFINITY,
                    row_valid0, m_run[0], l_run[0], corr0, p0, p1, p2, p3, p4, p5, p6, p7);
                cP[0] = p0; cP[1] = p1; cP[2]  = p2; cP[3]  = p3;
                cP[8] = p4; cP[9] = p5; cP[10] = p6; cP[11] = p7;

                chg1 = v5_regsm_32<false>(
                    row_valid1 ? v5_mask_solo_score(sc[4],  c_a + 0, b1, b2, has_tree, k_sub, pos0, lo_q1, q_tmask1, a.window, tree_depth) : -INFINITY,
                    row_valid1 ? v5_mask_solo_score(sc[5],  c_a + 1, b1, b2, has_tree, k_sub, pos0, lo_q1, q_tmask1, a.window, tree_depth) : -INFINITY,
                    row_valid1 ? v5_mask_solo_score(sc[6],  c_a + 2, b1, b2, has_tree, k_sub, pos0, lo_q1, q_tmask1, a.window, tree_depth) : -INFINITY,
                    row_valid1 ? v5_mask_solo_score(sc[7],  c_a + 3, b1, b2, has_tree, k_sub, pos0, lo_q1, q_tmask1, a.window, tree_depth) : -INFINITY,
                    row_valid1 ? v5_mask_solo_score(sc[12], c_b + 0, b1, b2, has_tree, k_sub, pos0, lo_q1, q_tmask1, a.window, tree_depth) : -INFINITY,
                    row_valid1 ? v5_mask_solo_score(sc[13], c_b + 1, b1, b2, has_tree, k_sub, pos0, lo_q1, q_tmask1, a.window, tree_depth) : -INFINITY,
                    row_valid1 ? v5_mask_solo_score(sc[14], c_b + 2, b1, b2, has_tree, k_sub, pos0, lo_q1, q_tmask1, a.window, tree_depth) : -INFINITY,
                    row_valid1 ? v5_mask_solo_score(sc[15], c_b + 3, b1, b2, has_tree, k_sub, pos0, lo_q1, q_tmask1, a.window, tree_depth) : -INFINITY,
                    row_valid1, m_run[1], l_run[1], corr1, p0, p1, p2, p3, p4, p5, p6, p7);
                cP[4]  = p0; cP[5]  = p1; cP[6]  = p2; cP[7]  = p3;
                cP[12] = p4; cP[13] = p5; cP[14] = p6; cP[15] = p7;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 2 (all SGs done reading K from sKV)

        // 5. Dequantize prefetched Q8_0 V into sKV + register-only conditional rescale of tot0/tot1.
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * NTH + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half* dst = sKV + c * kV5KvStride + d;
            if (c < nc) v5_dequant_q8_16(dst, vc_reg[p], vs_reg[p]);
            else        v5_zero_16(dst);
        }
        if (n_q_sg > 0 && k_sub > k_begin) {
            if (chg0) {
#pragma clang loop unroll(full)
                for (uint16_t b = 0; b < 4u; ++b) {
#pragma clang loop unroll(full)
                    for (uint16_t k = 0; k < 4u; ++k) {
                        const uint16_t idx = uint16_t(b * 8u + k);
                        tot0[idx] *= corr0;
                        tot1[idx] *= corr0;
                    }
                }
            }
            if (chg1) {
#pragma clang loop unroll(full)
                for (uint16_t b = 0; b < 4u; ++b) {
#pragma clang loop unroll(full)
                    for (uint16_t k = 0; k < 4u; ++k) {
                        const uint16_t idx = uint16_t(b * 8u + 4u + k);
                        tot0[idx] *= corr1;
                        tot1[idx] *= corr1;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 3 (V visible in sKV)

        // 6. Per-SG Output GEMM O_sg += cP @ V (register cP left operand).
        if (n_q_sg > 0) {
            opO.run(cP, tV_lo, tot0);
            opO.run(cP, tV_hi, tot1);
        }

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
                const int it = p * NTH + int(tid);
                const int c  = it >> 3;
                const int d  = (it & 7) << 4;
                if (c < nc_next) {
                    const ulong at = q8_v5_solo_phys_offset<K_TILE>(k_next, k_sub_slot, c, a.ring, a.n_kv, kvh, d);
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

    if (n_q_sg <= 0) return;

    // Coalesced float4 epilogue (zero sFac TGSM, zero barrier).
    if (n_splits > 1) {
        if (row_valid0) {
            const int gr     = q_sg0 + cs_r0;
            const int q_row  = gr / gqa;
            const int q_g    = gr - q_row * gqa;
            const int q_head = kvh * gqa + q_g;
            const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
            if ((lane & 9u) == 0u) {
                part_m[slot] = (l_run[0] > 0.0f) ? m_run[0] : -INFINITY;
                part_l[slot] = l_run[0];
            }
            device float* dst0 = part_o + slot * 128ul;
#pragma clang loop unroll(full)
            for (uint16_t b = 0; b < 4u; ++b) {
                const uint col0 = uint(b) * 16u + uint(cs_c0);
                *reinterpret_cast<device float4*>(dst0 + col0) =
                    float4(tot0[b * 8u + 0u], tot0[b * 8u + 1u], tot0[b * 8u + 2u], tot0[b * 8u + 3u]);
                *reinterpret_cast<device float4*>(dst0 + 64u + col0) =
                    float4(tot1[b * 8u + 0u], tot1[b * 8u + 1u], tot1[b * 8u + 2u], tot1[b * 8u + 3u]);
            }
        }
        if (row_valid1) {
            const int gr     = q_sg0 + cs_r0 + 8;
            const int q_row  = gr / gqa;
            const int q_g    = gr - q_row * gqa;
            const int q_head = kvh * gqa + q_g;
            const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
            if ((lane & 9u) == 0u) {
                part_m[slot] = (l_run[1] > 0.0f) ? m_run[1] : -INFINITY;
                part_l[slot] = l_run[1];
            }
            device float* dst1 = part_o + slot * 128ul;
#pragma clang loop unroll(full)
            for (uint16_t b = 0; b < 4u; ++b) {
                const uint col0 = uint(b) * 16u + uint(cs_c0);
                *reinterpret_cast<device float4*>(dst1 + col0) =
                    float4(tot0[b * 8u + 4u], tot0[b * 8u + 5u], tot0[b * 8u + 6u], tot0[b * 8u + 7u]);
                *reinterpret_cast<device float4*>(dst1 + 64u + col0) =
                    float4(tot1[b * 8u + 4u], tot1[b * 8u + 5u], tot1[b * 8u + 6u], tot1[b * 8u + 7u]);
            }
        }
    } else {
        if (row_valid0) {
            const float inv_l0 = (l_run[0] > 0.0f) ? (1.0f / l_run[0]) : 0.0f;
            const int gr       = q_sg0 + cs_r0;
            const int q_row    = gr / gqa;
            const int q_g      = gr - q_row * gqa;
            const int q_head   = kvh * gqa + q_g;
            device float* dst0 = out + (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul;
#pragma clang loop unroll(full)
            for (uint16_t b = 0; b < 4u; ++b) {
                const uint col0 = uint(b) * 16u + uint(cs_c0);
                *reinterpret_cast<device float4*>(dst0 + col0) =
                    float4(tot0[b * 8u + 0u], tot0[b * 8u + 1u], tot0[b * 8u + 2u], tot0[b * 8u + 3u]) * inv_l0;
                *reinterpret_cast<device float4*>(dst0 + 64u + col0) =
                    float4(tot1[b * 8u + 0u], tot1[b * 8u + 1u], tot1[b * 8u + 2u], tot1[b * 8u + 3u]) * inv_l0;
            }
        }
        if (row_valid1) {
            const float inv_l1 = (l_run[1] > 0.0f) ? (1.0f / l_run[1]) : 0.0f;
            const int gr       = q_sg0 + cs_r0 + 8;
            const int q_row    = gr / gqa;
            const int q_g      = gr - q_row * gqa;
            const int q_head   = kvh * gqa + q_g;
            device float* dst1 = out + (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul;
#pragma clang loop unroll(full)
            for (uint16_t b = 0; b < 4u; ++b) {
                const uint col0 = uint(b) * 16u + uint(cs_c0);
                *reinterpret_cast<device float4*>(dst1 + col0) =
                    float4(tot0[b * 8u + 4u], tot0[b * 8u + 5u], tot0[b * 8u + 6u], tot0[b * 8u + 7u]) * inv_l1;
                *reinterpret_cast<device float4*>(dst1 + 64u + col0) =
                    float4(tot1[b * 8u + 4u], tot1[b * 8u + 5u], tot1[b * 8u + 6u], tot1[b * 8u + 7u]) * inv_l1;
            }
        }
    }
}

template [[host_name("poly_attention_128_q8_v5_64x32_regcp")]]
kernel decltype(poly_attention_128_q8_v5_regcp_impl<4>) poly_attention_128_q8_v5_regcp_impl<4>;

template [[host_name("poly_attention_128_q8_v5_128x32_regcp")]]
kernel decltype(poly_attention_128_q8_v5_regcp_impl<8>) poly_attention_128_q8_v5_regcp_impl<8>;

// =================================================================================================
// Kernel 2a/2b: V5 CoW Shared-Prefix Dev-Q Q8_0 Attention (Zero-sP, Zero-sFac, 8,704 B = 8.50 KiB).
//   - SG_T = 4 (128 thr, Q_TILE=64,  kChunks=2): muse_cow_pfx_q8_v5_64x32_regcp  (m_tot < 256)
//   - SG_T = 8 (256 thr, Q_TILE=128, kChunks=1): muse_cow_pfx_q8_v5_128x32_regcp (m_tot >= 256)
// Supports partial-tile m_tot tail masking & empty splits.
// Grid: {n_q_tiles, n_pfx_splits, n_kv}, Threads: SG_T * 32.
// =================================================================================================
template <int SG_T>
kernel void muse_cow_pfx_q8_v5_regcp_impl(constant MuseCowPfxArgs& a [[buffer(0)]],
                                          uint3 tg [[threadgroup_position_in_grid]],
                                          ushort tid [[thread_index_in_threadgroup]],
                                          ushort sg [[simdgroup_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]]) {
    static_assert(SG_T == 4 || SG_T == 8, "SG_T must be 4 or 8");
    constexpr int Q_TILE  = SG_T * 16;
    constexpr int K_TILE  = 32;
    constexpr int NTH     = SG_T * 32;
    constexpr int kHd     = 128;
    constexpr int M_SG    = 16;
    constexpr int kChunks = 256 / NTH;  // 2 for SG_T=4, 1 for SG_T=8
    constexpr int kKvU4   = (K_TILE * kV5KvStride * 2) / 16;  // 544 uint4 = 8,704 B (8.50 KiB)
    static_assert(K_TILE * kV5KvStride * 2 == 8704, "V5 CoW TGSM must be 8,704 B (8.50 KiB)");

    alignas(16) threadgroup uint4 s_kv_raw[kKvU4];
    threadgroup half* sKV = reinterpret_cast<threadgroup half*>(s_kv_raw);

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
        for (int rr = int(tid); rr < n_q; rr += NTH) {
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
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tKV_f(sKV,    dextents<int32_t, 2>(kV5KvStride, K_TILE));
    auto tK_all = tKV_f.template slice<128, 32>(0, 0);
    auto tV_lo  = tKV_f.template slice<64, 32>(0, 0);
    auto tV_hi  = tKV_f.template slice<64, 32>(64, 0);

    constexpr auto dS = matmul2d_descriptor(M_SG, K_TILE, kHd, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(M_SG, 64, K_TILE, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    using QType     = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ_sg)>;
    using KFullType = __tensor_ops_detail::__remove_addrspace_t<decltype(tK_all)>;
    using VHalfType = __tensor_ops_detail::__remove_addrspace_t<decltype(tV_lo)>;

    auto cP_proto = opO.template get_left_input_cooperative_tensor<half, half, float>();
    using PType   = __tensor_ops_detail::__remove_addrspace_t<decltype(cP_proto)>;

    auto tot0 = opO.template get_destination_cooperative_tensor<PType, VHalfType, float>();
    auto tot1 = opO.template get_destination_cooperative_tensor<PType, VHalfType, float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < 32u; ++i) {
        tot0[i] = 0.0f;
        tot1[i] = 0.0f;
    }

    int cs_c0 = 0;
    int cs_r0 = 0;
    {
        auto cS_meta = opS.template get_destination_cooperative_tensor<QType, KFullType, float>();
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
            const int it = p * NTH + int(tid);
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

        // 1. Dequantize prefetched Q8_0 K into padded sKV[32][136].
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * NTH + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half* dst = sKV + c * kV5KvStride + d;
            if (c < nc) v5_dequant_q8_16(dst, kc_reg[p], ks_reg[p]);
            else        v5_zero_16(dst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 1

        // 2. Single 16x32x128 per-SG score GEMM.
        float sc[16];
        if (n_q_sg > 0) {
            auto cS = opS.template get_destination_cooperative_tensor<QType, KFullType, float>();
            opS.run(tQ_sg, tK_all, cS);
#pragma clang loop unroll(full)
            for (int k = 0; k < 16; ++k) sc[k] = cS[uint16_t(k)];
        }

        // 3. Prefetch Q8_0 V from DRAM.
        uint4 vc_reg[kChunks];
        half  vs_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * NTH + int(tid);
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

        // 4. Register-only online softmax -> direct 1-to-1 fill into register cP.
        auto cP = opO.template get_left_input_cooperative_tensor<half, half, float>();
        float corr0 = 1.0f;
        float corr1 = 1.0f;
        bool  chg0  = false;
        bool  chg1  = false;
        if (n_q_sg > 0) {
            half p0, p1, p2, p3, p4, p5, p6, p7;
            if (full_block) {
                chg0 = v5_regsm_32<true>(
                    row_valid0 ? sc[0]  : -INFINITY, row_valid0 ? sc[1]  : -INFINITY,
                    row_valid0 ? sc[2]  : -INFINITY, row_valid0 ? sc[3]  : -INFINITY,
                    row_valid0 ? sc[8]  : -INFINITY, row_valid0 ? sc[9]  : -INFINITY,
                    row_valid0 ? sc[10] : -INFINITY, row_valid0 ? sc[11] : -INFINITY,
                    row_valid0, m_run[0], l_run[0], corr0, p0, p1, p2, p3, p4, p5, p6, p7);
                cP[0] = p0; cP[1] = p1; cP[2]  = p2; cP[3]  = p3;
                cP[8] = p4; cP[9] = p5; cP[10] = p6; cP[11] = p7;

                chg1 = v5_regsm_32<true>(
                    row_valid1 ? sc[4]  : -INFINITY, row_valid1 ? sc[5]  : -INFINITY,
                    row_valid1 ? sc[6]  : -INFINITY, row_valid1 ? sc[7]  : -INFINITY,
                    row_valid1 ? sc[12] : -INFINITY, row_valid1 ? sc[13] : -INFINITY,
                    row_valid1 ? sc[14] : -INFINITY, row_valid1 ? sc[15] : -INFINITY,
                    row_valid1, m_run[1], l_run[1], corr1, p0, p1, p2, p3, p4, p5, p6, p7);
                cP[4]  = p0; cP[5]  = p1; cP[6]  = p2; cP[7]  = p3;
                cP[12] = p4; cP[13] = p5; cP[14] = p6; cP[15] = p7;
            } else {
                const int c_a = cs_c0;
                const int c_b = 16 + cs_c0;
                chg0 = v5_regsm_32<false>(
                    (row_valid0 && c_a + 0 < nc) ? sc[0]  : -INFINITY,
                    (row_valid0 && c_a + 1 < nc) ? sc[1]  : -INFINITY,
                    (row_valid0 && c_a + 2 < nc) ? sc[2]  : -INFINITY,
                    (row_valid0 && c_a + 3 < nc) ? sc[3]  : -INFINITY,
                    (row_valid0 && c_b + 0 < nc) ? sc[8]  : -INFINITY,
                    (row_valid0 && c_b + 1 < nc) ? sc[9]  : -INFINITY,
                    (row_valid0 && c_b + 2 < nc) ? sc[10] : -INFINITY,
                    (row_valid0 && c_b + 3 < nc) ? sc[11] : -INFINITY,
                    row_valid0, m_run[0], l_run[0], corr0, p0, p1, p2, p3, p4, p5, p6, p7);
                cP[0] = p0; cP[1] = p1; cP[2]  = p2; cP[3]  = p3;
                cP[8] = p4; cP[9] = p5; cP[10] = p6; cP[11] = p7;

                chg1 = v5_regsm_32<false>(
                    (row_valid1 && c_a + 0 < nc) ? sc[4]  : -INFINITY,
                    (row_valid1 && c_a + 1 < nc) ? sc[5]  : -INFINITY,
                    (row_valid1 && c_a + 2 < nc) ? sc[6]  : -INFINITY,
                    (row_valid1 && c_a + 3 < nc) ? sc[7]  : -INFINITY,
                    (row_valid1 && c_b + 0 < nc) ? sc[12] : -INFINITY,
                    (row_valid1 && c_b + 1 < nc) ? sc[13] : -INFINITY,
                    (row_valid1 && c_b + 2 < nc) ? sc[14] : -INFINITY,
                    (row_valid1 && c_b + 3 < nc) ? sc[15] : -INFINITY,
                    row_valid1, m_run[1], l_run[1], corr1, p0, p1, p2, p3, p4, p5, p6, p7);
                cP[4]  = p0; cP[5]  = p1; cP[6]  = p2; cP[7]  = p3;
                cP[12] = p4; cP[13] = p5; cP[14] = p6; cP[15] = p7;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 2

        // 5. Dequantize prefetched Q8_0 V into sKV + register-only conditional rescale of tot0/tot1.
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * NTH + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half* dst = sKV + c * kV5KvStride + d;
            if (c < nc) v5_dequant_q8_16(dst, vc_reg[p], vs_reg[p]);
            else        v5_zero_16(dst);
        }
        if (n_q_sg > 0 && k_sub > k_begin) {
            if (chg0) {
#pragma clang loop unroll(full)
                for (uint16_t b = 0; b < 4u; ++b) {
#pragma clang loop unroll(full)
                    for (uint16_t k = 0; k < 4u; ++k) {
                        const uint16_t idx = uint16_t(b * 8u + k);
                        tot0[idx] *= corr0;
                        tot1[idx] *= corr0;
                    }
                }
            }
            if (chg1) {
#pragma clang loop unroll(full)
                for (uint16_t b = 0; b < 4u; ++b) {
#pragma clang loop unroll(full)
                    for (uint16_t k = 0; k < 4u; ++k) {
                        const uint16_t idx = uint16_t(b * 8u + 4u + k);
                        tot0[idx] *= corr1;
                        tot1[idx] *= corr1;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 3

        // 6. Per-SG Output GEMM O_sg += cP @ V.
        if (n_q_sg > 0) {
            opO.run(cP, tV_lo, tot0);
            opO.run(cP, tV_hi, tot1);
        }

        // 7. Prefetch next tile's K + conditional Bar 4.
        const long k_next = k_sub + long(K_TILE);
        if (k_next < k_end) {
            const int nc_next = int(min(long(K_TILE), k_end - k_next));
#pragma clang loop unroll(full)
            for (int p = 0; p < kChunks; ++p) {
                const int it = p * NTH + int(tid);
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
            threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 4
        }
    }

    if (n_q_sg <= 0) return;

    if (row_valid0) {
        const int gr       = q_sg0 + cs_r0;
        const int g        = gr / gqa;
        const int q_g      = gr - g * gqa;
        const int part_row = a.group_part_rows[g];
        const int q_head   = kvh * gqa + q_g;
        const ulong slot   =
            (ulong(part_row) * ulong(a.n_head) + ulong(q_head)) * ulong(a.part_stride) + ulong(split_id);
        if ((lane & 9u) == 0u) {
            part_m[slot] = (l_run[0] > 0.0f) ? m_run[0] : -INFINITY;
            part_l[slot] = l_run[0];
        }
        device float* dst0 = part_o + slot * 128ul;
#pragma clang loop unroll(full)
        for (uint16_t b = 0; b < 4u; ++b) {
            const uint col0 = uint(b) * 16u + uint(cs_c0);
            *reinterpret_cast<device float4*>(dst0 + col0) =
                float4(tot0[b * 8u + 0u], tot0[b * 8u + 1u], tot0[b * 8u + 2u], tot0[b * 8u + 3u]);
            *reinterpret_cast<device float4*>(dst0 + 64u + col0) =
                float4(tot1[b * 8u + 0u], tot1[b * 8u + 1u], tot1[b * 8u + 2u], tot1[b * 8u + 3u]);
        }
    }
    if (row_valid1) {
        const int gr       = q_sg0 + cs_r0 + 8;
        const int g        = gr / gqa;
        const int q_g      = gr - g * gqa;
        const int part_row = a.group_part_rows[g];
        const int q_head   = kvh * gqa + q_g;
        const ulong slot   =
            (ulong(part_row) * ulong(a.n_head) + ulong(q_head)) * ulong(a.part_stride) + ulong(split_id);
        if ((lane & 9u) == 0u) {
            part_m[slot] = (l_run[1] > 0.0f) ? m_run[1] : -INFINITY;
            part_l[slot] = l_run[1];
        }
        device float* dst1 = part_o + slot * 128ul;
#pragma clang loop unroll(full)
        for (uint16_t b = 0; b < 4u; ++b) {
            const uint col0 = uint(b) * 16u + uint(cs_c0);
            *reinterpret_cast<device float4*>(dst1 + col0) =
                float4(tot0[b * 8u + 4u], tot0[b * 8u + 5u], tot0[b * 8u + 6u], tot0[b * 8u + 7u]);
            *reinterpret_cast<device float4*>(dst1 + 64u + col0) =
                float4(tot1[b * 8u + 4u], tot1[b * 8u + 5u], tot1[b * 8u + 6u], tot1[b * 8u + 7u]);
        }
    }
}

template [[host_name("muse_cow_pfx_q8_v5_64x32_regcp")]]
kernel decltype(muse_cow_pfx_q8_v5_regcp_impl<4>) muse_cow_pfx_q8_v5_regcp_impl<4>;

template [[host_name("muse_cow_pfx_q8_v5_128x32_regcp")]]
kernel decltype(muse_cow_pfx_q8_v5_regcp_impl<8>) muse_cow_pfx_q8_v5_regcp_impl<8>;

// =================================================================================================
// Kernel 3: V5 Batched Multi-Slot Dev-Q Q8_0 Attention (4 SGs=128 thr, Q_TILE=64, K_TILE=32,
// Zero-sP, Zero-sFac, sKV[32][136] = 8,704 B = 8.50 KiB).
// Targets 39L SWA batched (4x32k / 8x32k / 16x32k), non-CoW Global, and CoW Suffix.
// Supports ring-wrap (ring < 32 and ring >= 32), partial-tile m_tot safety, empty splits,
// split-K (part_stride > 0) and direct-out (part_stride == 0) with coalesced float4 epilogue.
// Grid: {n_q_tiles_max, n_splits, n_slots * n_kv}, Threads: 128 (4 SGs).
// =================================================================================================
kernel void muse_batch_attn_q8_v5_64x32_regcp(constant MuseBatchAttnArgs& a [[buffer(0)]],
                                              uint3 tg [[threadgroup_position_in_grid]],
                                              ushort tid [[thread_index_in_threadgroup]],
                                              ushort sg [[simdgroup_index_in_threadgroup]],
                                              ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int Q_TILE  = 64;
    constexpr int K_TILE  = 32;
    constexpr int NTH     = 128;
    constexpr int kHd     = 128;
    constexpr int M_SG    = 16;
    constexpr int kChunks = 2;  // (32 * 8) / 128
    constexpr int kKvU4   = (K_TILE * kV5KvStride * 2) / 16;  // 544 uint4 = 8,704 B (8.50 KiB)
    static_assert(K_TILE * kV5KvStride * 2 == 8704, "V5 Batch TGSM must be 8,704 B (8.50 KiB)");

    alignas(16) threadgroup uint4 s_kv_raw[kKvU4];
    threadgroup half* sKV = reinterpret_cast<threadgroup half*>(s_kv_raw);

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
            for (int rr = int(tid); rr < n_q; rr += NTH) {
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
            for (int it = int(tid); it < n_q * 32; it += NTH) {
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
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tKV_f(sKV,    dextents<int32_t, 2>(kV5KvStride, K_TILE));
    auto tK_all = tKV_f.template slice<128, 32>(0, 0);
    auto tV_lo  = tKV_f.template slice<64, 32>(0, 0);
    auto tV_hi  = tKV_f.template slice<64, 32>(64, 0);

    constexpr auto dS = matmul2d_descriptor(M_SG, K_TILE, kHd, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(M_SG, 64, K_TILE, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    using QType     = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ_sg)>;
    using KFullType = __tensor_ops_detail::__remove_addrspace_t<decltype(tK_all)>;
    using VHalfType = __tensor_ops_detail::__remove_addrspace_t<decltype(tV_lo)>;

    auto cP_proto = opO.template get_left_input_cooperative_tensor<half, half, float>();
    using PType   = __tensor_ops_detail::__remove_addrspace_t<decltype(cP_proto)>;

    auto tot0 = opO.template get_destination_cooperative_tensor<PType, VHalfType, float>();
    auto tot1 = opO.template get_destination_cooperative_tensor<PType, VHalfType, float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < 32u; ++i) {
        tot0[i] = 0.0f;
        tot1[i] = 0.0f;
    }

    int cs_c0 = 0;
    int cs_r0 = 0;
    {
        auto cS_meta = opS.template get_destination_cooperative_tensor<QType, KFullType, float>();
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
            const int it = p * NTH + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            if (c < nc0) {
                const ulong at = q8_v5_batch_phys_offset<K_TILE>(k_begin, k_sub_slot, pfx_len, c, a.ring, a.n_kv, kvh, d);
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
            const int it = p * NTH + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half* dst = sKV + c * kV5KvStride + d;
            if (c < nc) v5_dequant_q8_16(dst, kc_reg[p], ks_reg[p]);
            else        v5_zero_16(dst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 1

        // 2. Single 16x32x128 per-SG score GEMM.
        float sc[16];
        if (n_q_sg > 0) {
            auto cS = opS.template get_destination_cooperative_tensor<QType, KFullType, float>();
            opS.run(tQ_sg, tK_all, cS);
#pragma clang loop unroll(full)
            for (int k = 0; k < 16; ++k) sc[k] = cS[uint16_t(k)];
        }

        // 3. Prefetch Q8_0 V from DRAM.
        uint4 vc_reg[kChunks];
        half  vs_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * NTH + int(tid);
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

        // 4. Register-only online softmax with causal + SWA bounds -> direct 1-to-1 fill into cP.
        auto cP = opO.template get_left_input_cooperative_tensor<half, half, float>();
        float corr0 = 1.0f;
        float corr1 = 1.0f;
        bool  chg0  = false;
        bool  chg1  = false;
        if (n_q_sg > 0) {
            half p0, p1, p2, p3, p4, p5, p6, p7;
            if (full_block) {
                chg0 = v5_regsm_32<true>(
                    row_valid0 ? sc[0]  : -INFINITY, row_valid0 ? sc[1]  : -INFINITY,
                    row_valid0 ? sc[2]  : -INFINITY, row_valid0 ? sc[3]  : -INFINITY,
                    row_valid0 ? sc[8]  : -INFINITY, row_valid0 ? sc[9]  : -INFINITY,
                    row_valid0 ? sc[10] : -INFINITY, row_valid0 ? sc[11] : -INFINITY,
                    row_valid0, m_run[0], l_run[0], corr0, p0, p1, p2, p3, p4, p5, p6, p7);
                cP[0] = p0; cP[1] = p1; cP[2]  = p2; cP[3]  = p3;
                cP[8] = p4; cP[9] = p5; cP[10] = p6; cP[11] = p7;

                chg1 = v5_regsm_32<true>(
                    row_valid1 ? sc[4]  : -INFINITY, row_valid1 ? sc[5]  : -INFINITY,
                    row_valid1 ? sc[6]  : -INFINITY, row_valid1 ? sc[7]  : -INFINITY,
                    row_valid1 ? sc[12] : -INFINITY, row_valid1 ? sc[13] : -INFINITY,
                    row_valid1 ? sc[14] : -INFINITY, row_valid1 ? sc[15] : -INFINITY,
                    row_valid1, m_run[1], l_run[1], corr1, p0, p1, p2, p3, p4, p5, p6, p7);
                cP[4]  = p0; cP[5]  = p1; cP[6]  = p2; cP[7]  = p3;
                cP[12] = p4; cP[13] = p5; cP[14] = p6; cP[15] = p7;
            } else {
                const int c_a = cs_c0;
                const int c_b = 16 + cs_c0;
                const int a1  = int(clamp(lo_q0 - k_sub, 0L, long(nc)));
                const int a2  = int(clamp(hi_q0 - k_sub + 1L, 0L, long(nc)));
                const int b1  = int(clamp(lo_q1 - k_sub, 0L, long(nc)));
                const int b2  = int(clamp(hi_q1 - k_sub + 1L, 0L, long(nc)));

                chg0 = v5_regsm_32<false>(
                    (row_valid0 && c_a + 0 >= a1 && c_a + 0 < a2) ? sc[0]  : -INFINITY,
                    (row_valid0 && c_a + 1 >= a1 && c_a + 1 < a2) ? sc[1]  : -INFINITY,
                    (row_valid0 && c_a + 2 >= a1 && c_a + 2 < a2) ? sc[2]  : -INFINITY,
                    (row_valid0 && c_a + 3 >= a1 && c_a + 3 < a2) ? sc[3]  : -INFINITY,
                    (row_valid0 && c_b + 0 >= a1 && c_b + 0 < a2) ? sc[8]  : -INFINITY,
                    (row_valid0 && c_b + 1 >= a1 && c_b + 1 < a2) ? sc[9]  : -INFINITY,
                    (row_valid0 && c_b + 2 >= a1 && c_b + 2 < a2) ? sc[10] : -INFINITY,
                    (row_valid0 && c_b + 3 >= a1 && c_b + 3 < a2) ? sc[11] : -INFINITY,
                    row_valid0, m_run[0], l_run[0], corr0, p0, p1, p2, p3, p4, p5, p6, p7);
                cP[0] = p0; cP[1] = p1; cP[2]  = p2; cP[3]  = p3;
                cP[8] = p4; cP[9] = p5; cP[10] = p6; cP[11] = p7;

                chg1 = v5_regsm_32<false>(
                    (row_valid1 && c_a + 0 >= b1 && c_a + 0 < b2) ? sc[4]  : -INFINITY,
                    (row_valid1 && c_a + 1 >= b1 && c_a + 1 < b2) ? sc[5]  : -INFINITY,
                    (row_valid1 && c_a + 2 >= b1 && c_a + 2 < b2) ? sc[6]  : -INFINITY,
                    (row_valid1 && c_a + 3 >= b1 && c_a + 3 < b2) ? sc[7]  : -INFINITY,
                    (row_valid1 && c_b + 0 >= b1 && c_b + 0 < b2) ? sc[12] : -INFINITY,
                    (row_valid1 && c_b + 1 >= b1 && c_b + 1 < b2) ? sc[13] : -INFINITY,
                    (row_valid1 && c_b + 2 >= b1 && c_b + 2 < b2) ? sc[14] : -INFINITY,
                    (row_valid1 && c_b + 3 >= b1 && c_b + 3 < b2) ? sc[15] : -INFINITY,
                    row_valid1, m_run[1], l_run[1], corr1, p0, p1, p2, p3, p4, p5, p6, p7);
                cP[4]  = p0; cP[5]  = p1; cP[6]  = p2; cP[7]  = p3;
                cP[12] = p4; cP[13] = p5; cP[14] = p6; cP[15] = p7;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 2

        // 5. Dequantize prefetched Q8_0 V into sKV + register-only conditional rescale of tot0/tot1.
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * NTH + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half* dst = sKV + c * kV5KvStride + d;
            if (c < nc) v5_dequant_q8_16(dst, vc_reg[p], vs_reg[p]);
            else        v5_zero_16(dst);
        }
        if (n_q_sg > 0 && k_sub > k_begin) {
            if (chg0) {
#pragma clang loop unroll(full)
                for (uint16_t b = 0; b < 4u; ++b) {
#pragma clang loop unroll(full)
                    for (uint16_t k = 0; k < 4u; ++k) {
                        const uint16_t idx = uint16_t(b * 8u + k);
                        tot0[idx] *= corr0;
                        tot1[idx] *= corr0;
                    }
                }
            }
            if (chg1) {
#pragma clang loop unroll(full)
                for (uint16_t b = 0; b < 4u; ++b) {
#pragma clang loop unroll(full)
                    for (uint16_t k = 0; k < 4u; ++k) {
                        const uint16_t idx = uint16_t(b * 8u + 4u + k);
                        tot0[idx] *= corr1;
                        tot1[idx] *= corr1;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 3

        // 6. Per-SG Output GEMM O_sg += cP @ V.
        if (n_q_sg > 0) {
            opO.run(cP, tV_lo, tot0);
            opO.run(cP, tV_hi, tot1);
        }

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
                const int it = p * NTH + int(tid);
                const int c  = it >> 3;
                const int d  = (it & 7) << 4;
                if (c < nc_next) {
                    const ulong at = q8_v5_batch_phys_offset<K_TILE>(k_next, k_sub_slot, pfx_len, c, a.ring, a.n_kv, kvh, d);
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

    if (n_q_sg <= 0) return;

    if (part_stride > 0) {
        const int out_split = split_off + split_id;
        if (row_valid0) {
            const int gr     = q_sg0 + cs_r0;
            const int q_row  = gr / gqa;
            const int q_g    = gr - q_row * gqa;
            const int q_head = kvh * gqa + q_g;
            const ulong slot =
                (ulong(part_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(part_stride) +
                ulong(out_split);
            if ((lane & 9u) == 0u) {
                part_m[slot] = (l_run[0] > 0.0f) ? m_run[0] : -INFINITY;
                part_l[slot] = l_run[0];
            }
            device float* dst0 = part_o + slot * 128ul;
#pragma clang loop unroll(full)
            for (uint16_t b = 0; b < 4u; ++b) {
                const uint col0 = uint(b) * 16u + uint(cs_c0);
                *reinterpret_cast<device float4*>(dst0 + col0) =
                    float4(tot0[b * 8u + 0u], tot0[b * 8u + 1u], tot0[b * 8u + 2u], tot0[b * 8u + 3u]);
                *reinterpret_cast<device float4*>(dst0 + 64u + col0) =
                    float4(tot1[b * 8u + 0u], tot1[b * 8u + 1u], tot1[b * 8u + 2u], tot1[b * 8u + 3u]);
            }
        }
        if (row_valid1) {
            const int gr     = q_sg0 + cs_r0 + 8;
            const int q_row  = gr / gqa;
            const int q_g    = gr - q_row * gqa;
            const int q_head = kvh * gqa + q_g;
            const ulong slot =
                (ulong(part_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(part_stride) +
                ulong(out_split);
            if ((lane & 9u) == 0u) {
                part_m[slot] = (l_run[1] > 0.0f) ? m_run[1] : -INFINITY;
                part_l[slot] = l_run[1];
            }
            device float* dst1 = part_o + slot * 128ul;
#pragma clang loop unroll(full)
            for (uint16_t b = 0; b < 4u; ++b) {
                const uint col0 = uint(b) * 16u + uint(cs_c0);
                *reinterpret_cast<device float4*>(dst1 + col0) =
                    float4(tot0[b * 8u + 4u], tot0[b * 8u + 5u], tot0[b * 8u + 6u], tot0[b * 8u + 7u]);
                *reinterpret_cast<device float4*>(dst1 + 64u + col0) =
                    float4(tot1[b * 8u + 4u], tot1[b * 8u + 5u], tot1[b * 8u + 6u], tot1[b * 8u + 7u]);
            }
        }
    } else {
        if (row_valid0) {
            const float inv_l0 = (l_run[0] > 0.0f) ? (1.0f / l_run[0]) : 0.0f;
            const int gr       = q_sg0 + cs_r0;
            const int q_row    = gr / gqa;
            const int q_g      = gr - q_row * gqa;
            const int q_head   = kvh * gqa + q_g;
            device float* dst0 = out + (ulong(src_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul;
#pragma clang loop unroll(full)
            for (uint16_t b = 0; b < 4u; ++b) {
                const uint col0 = uint(b) * 16u + uint(cs_c0);
                *reinterpret_cast<device float4*>(dst0 + col0) =
                    float4(tot0[b * 8u + 0u], tot0[b * 8u + 1u], tot0[b * 8u + 2u], tot0[b * 8u + 3u]) * inv_l0;
                *reinterpret_cast<device float4*>(dst0 + 64u + col0) =
                    float4(tot1[b * 8u + 0u], tot1[b * 8u + 1u], tot1[b * 8u + 2u], tot1[b * 8u + 3u]) * inv_l0;
            }
        }
        if (row_valid1) {
            const float inv_l1 = (l_run[1] > 0.0f) ? (1.0f / l_run[1]) : 0.0f;
            const int gr       = q_sg0 + cs_r0 + 8;
            const int q_row    = gr / gqa;
            const int q_g      = gr - q_row * gqa;
            const int q_head   = kvh * gqa + q_g;
            device float* dst1 = out + (ulong(src_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul;
#pragma clang loop unroll(full)
            for (uint16_t b = 0; b < 4u; ++b) {
                const uint col0 = uint(b) * 16u + uint(cs_c0);
                *reinterpret_cast<device float4*>(dst1 + col0) =
                    float4(tot0[b * 8u + 4u], tot0[b * 8u + 5u], tot0[b * 8u + 6u], tot0[b * 8u + 7u]) * inv_l1;
                *reinterpret_cast<device float4*>(dst1 + 64u + col0) =
                    float4(tot1[b * 8u + 4u], tot1[b * 8u + 5u], tot1[b * 8u + 6u], tot1[b * 8u + 7u]) * inv_l1;
            }
        }
    }
}

)MSL";

}  // namespace strata::poly::metal_detail
