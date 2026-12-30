// metal/src/poly/attn_q8_mpp_msl.hpp - Embedded Metal 4 MPP Flash-Decode Q8_0 Attention MSL
// for dim == 128, GQA per in [4, 32], rows in [1, 16] (opt-in STRATA_METAL_ATTN_Q8_MPP=1).
// Kept separate from Metal 3 attention.metal so Apple7/8/9 builds never see MetalPerformancePrimitives.
// Always compiled with fast_math = false (MTL::MathModeSafe) for exact -INFINITY guards.
#pragma once

namespace strata::poly::metal_detail {

inline constexpr const char* kAttnQ8MppLibName = "poly_attn_q8_mpp";

inline constexpr const char* kAttnQ8MppMslSource = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant float kAttnMppLog2E   = 1.4426950408889634f;
constant float kAttnMppHalfMax = 65504.0f;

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

struct AttnQ8MppJoinArgs {
    device const void* part_o;
    device const void* part_m;
    device const void* part_l;
    device void*       out;
    int                rows;
    int                n_head;
    int                n_splits;
    int                pad;
};
static_assert(sizeof(AttnQ8MppJoinArgs) == 48, "AttnQ8MppJoinArgs size mismatch");

struct AttnQ8MppPackQArgs {
    device const void* q_in;
    device void*       q_out;
    int                rows;
    int                n_head;
    int                n_kv;
    int                padded_m;
    float              scale;
    int                pad;
};
static_assert(sizeof(AttnQ8MppPackQArgs) == 40, "AttnQ8MppPackQArgs size mismatch");

// Pack FP32 Q[rows, n_head, 128] -> pre-scaled FP16 Q_pack[n_kv, padded_m, 128], zero-padding tail rows.
// Grid: {(n_kv * padded_m + 3) / 4, 1, 1}, Threads: 128 (4 SIMD groups, 1 row per SG).
kernel void poly_attention_128_q8_mpp_pack_q(constant AttnQ8MppPackQArgs& a [[buffer(0)]],
                                             uint tg [[threadgroup_position_in_grid]],
                                             ushort sg [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]]) {
    const int idx = int(tg) * 4 + int(sg);
    const int total = a.n_kv * a.padded_m;
    if (idx >= total) return;
    const int kvh = idx / a.padded_m;
    const int gr = idx - kvh * a.padded_m;
    const int gqa = a.n_head / a.n_kv;
    const int m_tot = a.rows * gqa;
    device half4* dst = reinterpret_cast<device half4*>(
        static_cast<device half*>(a.q_out) + ulong(idx) * 128ul);
    if (gr < m_tot) {
        const int q_row = gr / gqa;
        const int q_g = gr - q_row * gqa;
        const int q_head = kvh * gqa + q_g;
        const float scale_log2 = a.scale * kAttnMppLog2E;
        device const float4* src = reinterpret_cast<device const float4*>(
            static_cast<device const float*>(a.q_in) +
            (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul);
        dst[lane] = half4(clamp(src[lane] * scale_log2, float4(-kAttnMppHalfMax), float4(kAttnMppHalfMax)));
    } else {
        dst[lane] = half4(0.0h);
    }
}

// Bank-conflict-free parallel online softmax over sS[Q_TILE, K_TILE] (already in base-2 log units)
// writing FP16 weights to sP[Q_TILE, K_TILE], per-query rescale factors to s_fac[Q_TILE], and
// per-SG change flags to sg_changed[4].
template <int Q_TILE, int K_TILE>
inline void attn_q8_mpp_softmax_step(threadgroup const float* sS,
                                     threadgroup half* sP,
                                     threadgroup float* s_fac,
                                     threadgroup uint* sg_changed,
                                     thread float& m_run,
                                     thread float& l_run,
                                     int n_q,
                                     long k_sub,
                                     int nc,
                                     long lo_q,
                                     long hi_q,
                                     bool full_block,
                                     bool has_tree,
                                     long pos0,
                                     ushort q_tmask,
                                     int window,
                                     device const uchar* tree_depth,
                                     ushort tid,
                                     ushort sg,
                                     ushort lane) {
    constexpr int TPR = 128 / Q_TILE;
    constexpr int KPT = K_TILE / TPR;
    static_assert(128 % Q_TILE == 0, "128 must divide by Q_TILE");
    static_assert(TPR >= 1 && TPR <= 32 && ((TPR & (TPR - 1)) == 0), "TPR must be pow2 <= 32");
    static_assert(K_TILE % TPR == 0, "K_TILE must divide by TPR");
    static_assert((KPT & (KPT - 1)) == 0, "KPT must be pow2");

    const int qi = int(tid) / TPR;
    const int j  = int(tid) % TPR;
    const int s_base = qi * K_TILE;

    bool changed = false;
    if (qi < n_q) {
        if (full_block) {
            float m_tile = -INFINITY;
#pragma clang loop unroll(full)
            for (int k = 0; k < KPT; ++k) {
                const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                m_tile = max(m_tile, sS[s_base + c]);
            }
            if (TPR >= 2) m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
            if (TPR >= 4) m_tile = max(m_tile, simd_shuffle_xor(m_tile, 2u));
            if (TPR >= 8) m_tile = max(m_tile, simd_shuffle_xor(m_tile, 4u));

            if (m_tile == -INFINITY) {
#pragma clang loop unroll(full)
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                    sP[s_base + c] = half(0.0h);
                }
                if (j == 0) s_fac[qi] = 1.0f;
            } else {
                const float m_old = m_run;
                const float m_new = max(m_old, m_tile);
                const float corr = (m_old == -INFINITY)
                                       ? 0.0f
                                       : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
                changed = (corr != 1.0f);
                float l_part = 0.0f;
#pragma clang loop unroll(full)
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                    const float e = metal::fast::exp2(sS[s_base + c] - m_new);
                    l_part += e;
                    sP[s_base + c] = half(e);
                }
                if (TPR >= 2) l_part += simd_shuffle_xor(l_part, 1u);
                if (TPR >= 4) l_part += simd_shuffle_xor(l_part, 2u);
                if (TPR >= 8) l_part += simd_shuffle_xor(l_part, 4u);
                m_run = m_new;
                l_run = l_run * corr + l_part;
                if (j == 0) s_fac[qi] = corr;
            }
        } else {
            const int c1 = int(clamp(lo_q - k_sub, 0L, long(nc)));
            const int c2 = int(clamp(hi_q - k_sub + 1L, 0L, long(nc)));
            if (c1 >= c2) {
#pragma clang loop unroll(full)
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                    sP[s_base + c] = half(0.0h);
                }
                if (j == 0) s_fac[qi] = 1.0f;
            } else {
                float m_tile = -INFINITY;
#pragma clang loop unroll(full)
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                    const long k_pos = k_sub + long(c);
                    bool ok = (c >= c1 && c < c2);
                    if (ok && has_tree && k_pos >= pos0) {
                        const uint k_idx = uint(k_pos - pos0);
                        ok = (((q_tmask >> k_idx) & 1u) != 0u) &&
                             (window <= 0 || (pos0 + long(tree_depth[k_idx]) >= lo_q));
                    }
                    if (ok) {
                        m_tile = max(m_tile, sS[s_base + c]);
                    }
                }
                if (TPR >= 2) m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
                if (TPR >= 4) m_tile = max(m_tile, simd_shuffle_xor(m_tile, 2u));
                if (TPR >= 8) m_tile = max(m_tile, simd_shuffle_xor(m_tile, 4u));

                if (m_tile == -INFINITY) {
#pragma clang loop unroll(full)
                    for (int k = 0; k < KPT; ++k) {
                        const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                        sP[s_base + c] = half(0.0h);
                    }
                    if (j == 0) s_fac[qi] = 1.0f;
                } else {
                    const float m_old = m_run;
                    const float m_new = max(m_old, m_tile);
                    const float corr = (m_old == -INFINITY)
                                           ? 0.0f
                                           : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
                    changed = (corr != 1.0f);
                    float l_part = 0.0f;
#pragma clang loop unroll(full)
                    for (int k = 0; k < KPT; ++k) {
                        const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                        float e = 0.0f;
                        const long k_pos = k_sub + long(c);
                        bool ok = (c >= c1 && c < c2);
                        if (ok && has_tree && k_pos >= pos0) {
                            const uint k_idx = uint(k_pos - pos0);
                            ok = (((q_tmask >> k_idx) & 1u) != 0u) &&
                                 (window <= 0 || (pos0 + long(tree_depth[k_idx]) >= lo_q));
                        }
                        if (ok) {
                            e = metal::fast::exp2(sS[s_base + c] - m_new);
                            l_part += e;
                        }
                        sP[s_base + c] = half(e);
                    }
                    if (TPR >= 2) l_part += simd_shuffle_xor(l_part, 1u);
                    if (TPR >= 4) l_part += simd_shuffle_xor(l_part, 2u);
                    if (TPR >= 8) l_part += simd_shuffle_xor(l_part, 4u);
                    m_run = m_new;
                    l_run = l_run * corr + l_part;
                    if (j == 0) s_fac[qi] = corr;
                }
            }
        }
    } else {
#pragma clang loop unroll(full)
        for (int k = 0; k < KPT; ++k) {
            const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
            sP[s_base + c] = half(0.0h);
        }
        if (j == 0) s_fac[qi] = 0.0f;
    }

    const uint any_sg = simd_any(changed) ? 1u : 0u;
    if (lane == 0u) sg_changed[sg] = any_sg;
}

// Compute Q8_0 cell index for key position k_sub + c without 64-bit modulo when ring >= K_TILE.
template <int K_TILE>
inline ulong attn_q8_mpp_offset(long k_sub, long k_sub_slot, int c, int ring, int n_kv, int kvh, int d) {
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

// TGSM-Q Apple10 MPP Flash-Decode Q8_0 Attention (hd=128).
// Grid: {n_qtiles, n_splits, n_kv} -> all Q-tiles for the same (kvh, split_id) run concurrently in L2.
// Threads: 128 (4 SIMD groups).
template <int Q_TILE, int K_TILE, bool ALIAS_S, bool PREFETCH_V>
kernel void attn_q8_mpp_tgq(constant AttnQ8MppArgs& a [[buffer(0)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int kHd = 128;
    constexpr int kChunks = (K_TILE * 8) / 128;  // 2 for K_TILE=32
    constexpr int kKvBytes = K_TILE * kHd * 2;
    constexpr int kSBytes  = Q_TILE * K_TILE * 4;
    constexpr int kRawBytes = ALIAS_S ? (kKvBytes > kSBytes ? kKvBytes : kSBytes) : kKvBytes;
    constexpr int kTgsmBytes = (Q_TILE * kHd * 2) + kRawBytes + (ALIAS_S ? 16 : kSBytes) +
                               (Q_TILE * K_TILE * 2) + (Q_TILE * 4) + 16;
    static_assert(kTgsmBytes <= 32768, "TGSM exceeds 32 KiB");

    alignas(16) threadgroup uint4 s_q_raw[(Q_TILE * kHd * 2) / 16];
    alignas(16) threadgroup uint4 s_raw[kRawBytes / 16];
    alignas(16) threadgroup uint4 s_s_sep[ALIAS_S ? 1 : (kSBytes / 16)];
    alignas(16) threadgroup uint4 s_p_raw[(Q_TILE * K_TILE * 2) / 16];
    threadgroup float s_fac[Q_TILE];
    threadgroup uint  sg_changed[4];

    threadgroup half*  sQ  = reinterpret_cast<threadgroup half*>(s_q_raw);
    threadgroup half*  sKV = reinterpret_cast<threadgroup half*>(s_raw);
    threadgroup float* sS  = ALIAS_S ? reinterpret_cast<threadgroup float*>(s_raw)
                                     : reinterpret_cast<threadgroup float*>(s_s_sep);
    threadgroup half*  sP  = reinterpret_cast<threadgroup half*>(s_p_raw);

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
    const int r_first = gr0 / gqa;
    const int r_last  = (gr0 + n_q - 1) / gqa;
    const long tile_lo = (a.window > 0)
                             ? max(0L, pos0 + (has_tree ? 0L : long(r_first)) - long(a.window) + 1L)
                             : 0L;
    const long tile_hi = pos0 + long(r_last);
    const long tile_keys = max(0L, tile_hi - tile_lo + 1L);

    const int n_splits = max(a.n_splits, 1);
    const long n_kblocks = (tile_keys + long(K_TILE) - 1L) / long(K_TILE);
    const long q_blk = n_kblocks / long(n_splits);
    const long r_blk = n_kblocks % long(n_splits);
    const long b_begin = long(split_id) * q_blk + min(long(split_id), r_blk);
    const long b_end   = b_begin + q_blk + (long(split_id) < r_blk ? 1L : 0L);
    const long k_begin = tile_lo + b_begin * long(K_TILE);
    const long k_end   = min(tile_hi + 1L, tile_lo + b_end * long(K_TILE));

    device float* part_o = static_cast<device float*>(a.part_o);
    device float* part_m = static_cast<device float*>(a.part_m);
    device float* part_l = static_cast<device float*>(a.part_l);
    device float* out    = static_cast<device float*>(a.out);

    if (k_begin >= k_end) {
        if (n_splits > 1) {
            for (int rr = int(tid); rr < n_q; rr += 128) {
                const int gr = gr0 + rr;
                const int q_row = gr / gqa;
                const int q_g = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
                part_m[slot] = -INFINITY;
                part_l[slot] = 0.0f;
            }
        } else {
            for (int it = int(tid); it < n_q * 32; it += 128) {
                const int rr = it >> 5;
                const int d4 = it & 31;
                const int gr = gr0 + rr;
                const int q_row = gr / gqa;
                const int q_g = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                reinterpret_cast<device float4*>(
                    out + (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul)[d4] = float4(0.0f);
            }
        }
        return;
    }

    // Load & pre-scale Q[Q_TILE, 128] into sQ (base-2 log scale so softmax exp2 needs zero multiply).
    device const float* q_ptr = static_cast<device const float*>(a.q);
    const float scale_log2 = a.scale * kAttnMppLog2E;
    for (int qr = int(sg); qr < Q_TILE; qr += 4) {
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sQ + qr * kHd + int(lane) * 4);
        if (qr < n_q) {
            const int gr = gr0 + qr;
            const int q_row = gr / gqa;
            const int q_g = gr - q_row * gqa;
            const int q_head = kvh * gqa + q_g;
            const float4 qv = *reinterpret_cast<device const float4*>(
                q_ptr + (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul + ulong(lane) * 4ul);
            *dst = half4(clamp(qv * scale_log2, float4(-kAttnMppHalfMax), float4(kAttnMppHalfMax)));
        } else {
            *dst = half4(0.0h);
        }
    }

    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tQ(sQ,   dextents<int32_t, 2>(kHd, Q_TILE));
    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tKV(sKV, dextents<int32_t, 2>(kHd, K_TILE));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sS,   dextents<int32_t, 2>(K_TILE, Q_TILE));
    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tP(sP,   dextents<int32_t, 2>(K_TILE, Q_TILE));

    constexpr auto dS = matmul2d_descriptor(Q_TILE, K_TILE, kHd, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(Q_TILE, kHd, K_TILE, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<4>> opS;
    matmul2d<dO, execution_simdgroups<4>> opO;

    using QType = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ)>;
    using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(tKV)>;
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tP)>;
    auto tot = opO.template get_destination_cooperative_tensor<PType, KType, float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) tot[i] = 0.0f;
    }

    constexpr int TPR = 128 / Q_TILE;
    const int qi = int(tid) / TPR;
    const int j  = int(tid) % TPR;
    const int qi_row = (qi < n_q) ? ((gr0 + qi) / gqa) : 0;
    const long q_depth = has_tree ? long(tree_depth[qi_row]) : long(qi_row);
    const ushort q_tmask = has_tree ? tree_mask[qi_row] : ushort(0xffffu);
    const long lo_q  = (a.window > 0) ? max(0L, pos0 + q_depth - long(a.window) + 1L) : 0L;
    const long hi_q  = pos0 + long(qi_row);

    const long lo_max = (a.window > 0) ? max(0L, pos0 + long(has_tree ? (a.rows - 1) : r_last) - long(a.window) + 1L) : 0L;
    const long hi_min = has_tree ? (pos0 - 1L) : (pos0 + long(r_first));

    device const char* kc_ptr = static_cast<device const char*>(a.k_codes);
    device const half* ks_ptr = static_cast<device const half*>(a.k_scales);
    device const char* vc_ptr = static_cast<device const char*>(a.v_codes);
    device const half* vs_ptr = static_cast<device const half*>(a.v_scales);

    float m_run = -INFINITY;
    float l_run = 0.0f;
    long k_sub_slot = (a.ring > 0) ? (k_begin % long(a.ring)) : k_begin;

    for (long k_sub = k_begin; k_sub < k_end; k_sub += long(K_TILE)) {
        const int nc = int(min(long(K_TILE), k_end - k_sub));
        const bool full_block = (nc == K_TILE) && (k_sub >= lo_max) && (k_sub + long(K_TILE) - 1L <= hi_min);

        // 1. Cooperatively load & dequantize K[K_TILE, 128] into sKV (saving Q8_0 addresses for V).
        ulong at_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c = it >> 3;
            const int d = (it & 7) << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                const ulong at = attn_q8_mpp_offset<K_TILE>(k_sub, k_sub_slot, c, a.ring, a.n_kv, kvh, d);
                at_reg[p] = at;
                const half hsc = ks_ptr[at >> 5];
                const uint4 raw16 = *reinterpret_cast<device const uint4*>(kc_ptr + at);
                dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
                dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
                dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
                dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
            } else {
                at_reg[p] = 0ul;
                dst[0] = half4(0.0h);
                dst[1] = half4(0.0h);
                dst[2] = half4(0.0h);
                dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Score GEMM S[Q_TILE, K_TILE] = Q @ K^T -> FP32 sS.
        {
            auto s_tile = opS.template get_destination_cooperative_tensor<QType, KType, float>();
            opS.run(tQ, tKV, s_tile);
            if (ALIAS_S) threadgroup_barrier(mem_flags::mem_threadgroup);
            s_tile.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Prefetch V Q8_0 into registers before softmax to overlap DRAM latency with exp2.
        uint4 vc_reg[PREFETCH_V ? kChunks : 1];
        half  vs_reg[PREFETCH_V ? kChunks : 1];
        if (PREFETCH_V) {
#pragma clang loop unroll(full)
            for (int p = 0; p < kChunks; ++p) {
                const int it = p * 128 + int(tid);
                const int c = it >> 3;
                if (c < nc) {
                    const ulong at = at_reg[p];
                    vc_reg[p] = *reinterpret_cast<device const uint4*>(vc_ptr + at);
                    vs_reg[p] = vs_ptr[at >> 5];
                } else {
                    vc_reg[p] = uint4(0u);
                    vs_reg[p] = half(0.0h);
                }
            }
        }

        // 4. Online softmax over sS -> sP, s_fac, sg_changed.
        attn_q8_mpp_softmax_step<Q_TILE, K_TILE>(sS, sP, s_fac, sg_changed, m_run, l_run,
                                                 n_q, k_sub, nc, lo_q, hi_q, full_block,
                                                 has_tree, pos0, q_tmask, a.window, tree_depth,
                                                 tid, sg, lane);

        if (ALIAS_S) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 5. Dequantize V[K_TILE, 128] into sKV.
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c = it >> 3;
            const int d = (it & 7) << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                uint4 raw16;
                half hsc;
                if (PREFETCH_V) {
                    raw16 = vc_reg[p];
                    hsc   = vs_reg[p];
                } else {
                    const ulong at = at_reg[p];
                    raw16 = *reinterpret_cast<device const uint4*>(vc_ptr + at);
                    hsc   = vs_ptr[at >> 5];
                }
                dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
                dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
                dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
                dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
            } else {
                dst[0] = half4(0.0h);
                dst[1] = half4(0.0h);
                dst[2] = half4(0.0h);
                dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. Rescale running accumulator when any query's max changed, then O += P @ V.
        if (k_sub > k_begin && ((sg_changed[0] | sg_changed[1] | sg_changed[2] | sg_changed[3]) != 0u)) {
            for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
                if (tot.is_valid_element(i)) {
                    tot[i] *= s_fac[tot.get_multidimensional_index(i)[1]];
                }
            }
        }
        opO.run(tP, tKV, tot);

        if (a.ring >= K_TILE) {
            k_sub_slot += long(K_TILE);
            if (k_sub_slot >= long(a.ring)) k_sub_slot -= long(a.ring);
        }
        // Unconditional barrier: synchronizes sKV/sP/s_fac reads before either the next K-tile
        // overwrites TGSM or the n_splits==1 epilogue overwrites s_fac[] after the final tile.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: write split partials or direct normalized output when n_splits == 1.
    if (n_splits > 1) {
        if (j == 0 && qi < n_q) {
            const int gr = gr0 + qi;
            const int q_row = gr / gqa;
            const int q_g = gr - q_row * gqa;
            const int q_head = kvh * gqa + q_g;
            const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
            part_m[slot] = (l_run > 0.0f) ? m_run : -INFINITY;
            part_l[slot] = l_run;
        }
        for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
            if (tot.is_valid_element(i)) {
                const auto ix = tot.get_multidimensional_index(i);
                const int rr = int(ix[1]);
                if (rr < n_q) {
                    const int gr = gr0 + rr;
                    const int q_row = gr / gqa;
                    const int q_g = gr - q_row * gqa;
                    const int q_head = kvh * gqa + q_g;
                    const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
                    part_o[slot * 128ul + ulong(ix[0])] = tot[i];
                }
            }
        }
    } else {
        if (j == 0 && qi < n_q) {
            s_fac[qi] = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
            if (tot.is_valid_element(i)) {
                const auto ix = tot.get_multidimensional_index(i);
                const int rr = int(ix[1]);
                if (rr < n_q) {
                    const int gr = gr0 + rr;
                    const int q_row = gr / gqa;
                    const int q_g = gr - q_row * gqa;
                    const int q_head = kvh * gqa + q_g;
                    out[(ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul + ulong(ix[0])] =
                        tot[i] * s_fac[rr];
                }
            }
        }
    }
}

// Device-Q 64x64 Apple10 MPP Flash-Decode Q8_0 Attention (hd=128).
// Reads pre-scaled packed FP16 Q[n_kv, q_stride_m, 128] directly from L1/L2, freeing 16 KiB TGSM
// to fit full 64x64 matmul2d tiles (24.3 KiB TGSM, 4x FLOPs/tile vs 32x32).
template <int Q_TILE, int K_TILE>
kernel void attn_q8_mpp_devq(constant AttnQ8MppArgs& a [[buffer(0)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int kHd = 128;
    constexpr int kChunks = (K_TILE * 8) / 128;  // 4 for K_TILE=64
    constexpr int kKvBytes = K_TILE * kHd * 2;
    constexpr int kSBytes  = Q_TILE * K_TILE * 4;
    constexpr int kRawBytes = (kKvBytes > kSBytes) ? kKvBytes : kSBytes;
    constexpr int kTgsmBytes = kRawBytes + (Q_TILE * K_TILE * 2) + (Q_TILE * 4) + 16;
    static_assert(kTgsmBytes <= 32768, "devq TGSM exceeds 32 KiB");

    alignas(16) threadgroup uint4 s_raw[kRawBytes / 16];
    alignas(16) threadgroup uint4 s_p_raw[(Q_TILE * K_TILE * 2) / 16];
    threadgroup float s_fac[Q_TILE];
    threadgroup uint  sg_changed[4];

    threadgroup half*  sKV = reinterpret_cast<threadgroup half*>(s_raw);
    threadgroup float* sS  = reinterpret_cast<threadgroup float*>(s_raw);
    threadgroup half*  sP  = reinterpret_cast<threadgroup half*>(s_p_raw);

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
    const int r_first = gr0 / gqa;
    const int r_last  = (gr0 + n_q - 1) / gqa;
    const long tile_lo = (a.window > 0)
                             ? max(0L, pos0 + (has_tree ? 0L : long(r_first)) - long(a.window) + 1L)
                             : 0L;
    const long tile_hi = pos0 + long(r_last);
    const long tile_keys = max(0L, tile_hi - tile_lo + 1L);

    const int n_splits = max(a.n_splits, 1);
    const long n_kblocks = (tile_keys + long(K_TILE) - 1L) / long(K_TILE);
    const long q_blk = n_kblocks / long(n_splits);
    const long r_blk = n_kblocks % long(n_splits);
    const long b_begin = long(split_id) * q_blk + min(long(split_id), r_blk);
    const long b_end   = b_begin + q_blk + (long(split_id) < r_blk ? 1L : 0L);
    const long k_begin = tile_lo + b_begin * long(K_TILE);
    const long k_end   = min(tile_hi + 1L, tile_lo + b_end * long(K_TILE));

    device float* part_o = static_cast<device float*>(a.part_o);
    device float* part_m = static_cast<device float*>(a.part_m);
    device float* part_l = static_cast<device float*>(a.part_l);
    device float* out    = static_cast<device float*>(a.out);

    if (k_begin >= k_end) {
        if (n_splits > 1) {
            for (int rr = int(tid); rr < n_q; rr += 128) {
                const int gr = gr0 + rr;
                const int q_row = gr / gqa;
                const int q_g = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
                part_m[slot] = -INFINITY;
                part_l[slot] = 0.0f;
            }
        } else {
            for (int it = int(tid); it < n_q * 32; it += 128) {
                const int rr = it >> 5;
                const int d4 = it & 31;
                const int gr = gr0 + rr;
                const int q_row = gr / gqa;
                const int q_g = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                reinterpret_cast<device float4*>(
                    out + (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul)[d4] = float4(0.0f);
            }
        }
        return;
    }

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ_head(
        static_cast<device half*>(const_cast<device void*>(a.q)) +
            ulong(kvh) * ulong(a.q_stride_m) * 128ul,
        dextents<int32_t, 2>(kHd, a.q_stride_m));
    auto mQ = tQ_head.slice(0, gr0);
    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tKV(sKV, dextents<int32_t, 2>(kHd, K_TILE));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sS,   dextents<int32_t, 2>(K_TILE, Q_TILE));
    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tP(sP,   dextents<int32_t, 2>(K_TILE, Q_TILE));

    constexpr auto dS = matmul2d_descriptor(Q_TILE, K_TILE, kHd, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(Q_TILE, kHd, K_TILE, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<4>> opS;
    matmul2d<dO, execution_simdgroups<4>> opO;

    using QType = __tensor_ops_detail::__remove_addrspace_t<decltype(mQ)>;
    using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(tKV)>;
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tP)>;
    auto tot = opO.template get_destination_cooperative_tensor<PType, KType, float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) tot[i] = 0.0f;
    }

    constexpr int TPR = 128 / Q_TILE;
    const int qi = int(tid) / TPR;
    const int j  = int(tid) % TPR;
    const int qi_row = (qi < n_q) ? ((gr0 + qi) / gqa) : 0;
    const long q_depth = has_tree ? long(tree_depth[qi_row]) : long(qi_row);
    const ushort q_tmask = has_tree ? tree_mask[qi_row] : ushort(0xffffu);
    const long lo_q  = (a.window > 0) ? max(0L, pos0 + q_depth - long(a.window) + 1L) : 0L;
    const long hi_q  = pos0 + long(qi_row);

    const long lo_max = (a.window > 0) ? max(0L, pos0 + long(has_tree ? (a.rows - 1) : r_last) - long(a.window) + 1L) : 0L;
    const long hi_min = has_tree ? (pos0 - 1L) : (pos0 + long(r_first));

    device const char* kc_ptr = static_cast<device const char*>(a.k_codes);
    device const half* ks_ptr = static_cast<device const half*>(a.k_scales);
    device const char* vc_ptr = static_cast<device const char*>(a.v_codes);
    device const half* vs_ptr = static_cast<device const half*>(a.v_scales);

    float m_run = -INFINITY;
    float l_run = 0.0f;
    long k_sub_slot = (a.ring > 0) ? (k_begin % long(a.ring)) : k_begin;

    for (long k_sub = k_begin; k_sub < k_end; k_sub += long(K_TILE)) {
        const int nc = int(min(long(K_TILE), k_end - k_sub));
        const bool full_block = (nc == K_TILE) && (k_sub >= lo_max) && (k_sub + long(K_TILE) - 1L <= hi_min);

        ulong at_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c = it >> 3;
            const int d = (it & 7) << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                const ulong at = attn_q8_mpp_offset<K_TILE>(k_sub, k_sub_slot, c, a.ring, a.n_kv, kvh, d);
                at_reg[p] = at;
                const half hsc = ks_ptr[at >> 5];
                const uint4 raw16 = *reinterpret_cast<device const uint4*>(kc_ptr + at);
                dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
                dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
                dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
                dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
            } else {
                at_reg[p] = 0ul;
                dst[0] = half4(0.0h);
                dst[1] = half4(0.0h);
                dst[2] = half4(0.0h);
                dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            auto s_tile = opS.template get_destination_cooperative_tensor<QType, KType, float>();
            opS.run(mQ, tKV, s_tile);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            s_tile.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        attn_q8_mpp_softmax_step<Q_TILE, K_TILE>(sS, sP, s_fac, sg_changed, m_run, l_run,
                                                 n_q, k_sub, nc, lo_q, hi_q, full_block,
                                                 has_tree, pos0, q_tmask, a.window, tree_depth,
                                                 tid, sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c = it >> 3;
            const int d = (it & 7) << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                const ulong at = at_reg[p];
                const half hsc = vs_ptr[at >> 5];
                const uint4 raw16 = *reinterpret_cast<device const uint4*>(vc_ptr + at);
                dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
                dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
                dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
                dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
            } else {
                dst[0] = half4(0.0h);
                dst[1] = half4(0.0h);
                dst[2] = half4(0.0h);
                dst[3] = half4(0.0h);
            }
        }
        if (k_sub > k_begin && ((sg_changed[0] | sg_changed[1] | sg_changed[2] | sg_changed[3]) != 0u)) {
            for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
                if (tot.is_valid_element(i)) {
                    tot[i] *= s_fac[tot.get_multidimensional_index(i)[1]];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opO.run(tP, tKV, tot);

        if (a.ring >= K_TILE) {
            k_sub_slot += long(K_TILE);
            if (k_sub_slot >= long(a.ring)) k_sub_slot -= long(a.ring);
        }
        // Unconditional barrier: ensures opO.run completes across all SGs before next K-tile or epilogue.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n_splits > 1) {
        if (j == 0 && qi < n_q) {
            const int gr = gr0 + qi;
            const int q_row = gr / gqa;
            const int q_g = gr - q_row * gqa;
            const int q_head = kvh * gqa + q_g;
            const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
            part_m[slot] = (l_run > 0.0f) ? m_run : -INFINITY;
            part_l[slot] = l_run;
        }
        for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
            if (tot.is_valid_element(i)) {
                const auto ix = tot.get_multidimensional_index(i);
                const int rr = int(ix[1]);
                if (rr < n_q) {
                    const int gr = gr0 + rr;
                    const int q_row = gr / gqa;
                    const int q_g = gr - q_row * gqa;
                    const int q_head = kvh * gqa + q_g;
                    const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
                    part_o[slot * 128ul + ulong(ix[0])] = tot[i];
                }
            }
        }
    } else {
        if (j == 0 && qi < n_q) {
            s_fac[qi] = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
            if (tot.is_valid_element(i)) {
                const auto ix = tot.get_multidimensional_index(i);
                const int rr = int(ix[1]);
                if (rr < n_q) {
                    const int gr = gr0 + rr;
                    const int q_row = gr / gqa;
                    const int q_g = gr - q_row * gqa;
                    const int q_head = kvh * gqa + q_g;
                    out[(ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul + ulong(ix[0])] =
                        tot[i] * s_fac[rr];
                }
            }
        }
    }
}

// Fast 0-TGSM 0-barrier float4-coalesced split-K reduction kernel (base-2 log m_s).
// Grid: {n_head, rows, 1}, Threads: 32 (1 SIMD group; lane d4 owns float4 at d = lane * 4).
kernel void poly_attention_128_q8_mpp_join(constant AttnQ8MppJoinArgs& a [[buffer(0)]],
                                           uint2 tg [[threadgroup_position_in_grid]],
                                           ushort lane [[thread_index_in_simdgroup]]) {
    const int h = int(tg.x);
    const int r = int(tg.y);
    if (h >= a.n_head || r >= a.rows) return;
    const int n_splits = a.n_splits;
    const ulong q_flat = ulong(r) * ulong(a.n_head) + ulong(h);
    const ulong base = q_flat * ulong(n_splits);

    device const float* pm = static_cast<device const float*>(a.part_m) + base;
    device const float* pl = static_cast<device const float*>(a.part_l) + base;
    device const float4* po4 = reinterpret_cast<device const float4*>(
        static_cast<device const float*>(a.part_o) + base * 128ul);
    device float4* out4 = reinterpret_cast<device float4*>(
        static_cast<device float*>(a.out) + q_flat * 128ul);

    float m_max = -INFINITY;
    for (int s0 = 0; s0 < n_splits; s0 += 32) {
        const int s = s0 + int(lane);
        const float ms = (s < n_splits && pl[s] > 0.0f) ? pm[s] : -INFINITY;
        m_max = max(m_max, simd_max(ms));
    }

    float total = 0.0f;
    float4 acc = float4(0.0f);
    if (m_max > -INFINITY) {
        for (int s0 = 0; s0 < n_splits; s0 += 32) {
            const int s = s0 + int(lane);
            float my_w = 0.0f;
            float my_wl = 0.0f;
            if (s < n_splits) {
                const float ls = pl[s];
                const float ms = pm[s];
                if (ls > 0.0f && ms > -INFINITY) {
                    my_w = metal::fast::exp2(ms - m_max);
                    my_wl = my_w * ls;
                }
            }
            total += simd_sum(my_wl);
            const int cnt = min(32, n_splits - s0);
            for (int k = 0; k < cnt; ++k) {
                const float wk = simd_broadcast(my_w, ushort(k));
                if (wk != 0.0f) {
                    acc = fma(float4(wk), po4[ulong(s0 + k) * 32ul + ulong(lane)], acc);
                }
            }
        }
    }
    const float inv_t = (total > 0.0f) ? (1.0f / total) : 0.0f;
    out4[lane] = acc * inv_t;
}

template [[host_name("poly_attention_128_q8_mpp_q16_k32")]]
kernel decltype(attn_q8_mpp_tgq<16, 32, false, true>)  attn_q8_mpp_tgq<16, 32, false, true>;

template [[host_name("poly_attention_128_q8_mpp_q32_k32")]]
kernel decltype(attn_q8_mpp_tgq<32, 32, false, true>)  attn_q8_mpp_tgq<32, 32, false, true>;

template [[host_name("poly_attention_128_q8_mpp_q64_k64_devq")]]
kernel decltype(attn_q8_mpp_devq<64, 64>)              attn_q8_mpp_devq<64, 64>;
)MSL";

}  // namespace strata::poly::metal_detail
