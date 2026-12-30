// metal/src/poly/attn_nvfp4_mpp_msl.hpp - Embedded Metal 3 NVFP4->FP16 dequant MSL and
// Apple10 Metal 4 MPP Flash-Decode NVFP4-G16 Attention MSL for dim == 128, GQA per in [4, 32],
// rows in [1, 16] (linear Global KV, no ring/window).
// Kept separate from Metal 3 attention.metal so Apple7/8/9 builds never compile MetalPerformancePrimitives.
// Both libraries are always compiled with fast_math = false (MTL::MathModeSafe) for exact UE4M3/E2M1
// bit-math and exact -INFINITY guards.
#pragma once

namespace strata::poly::metal_detail {

inline constexpr const char* kKvNvfp4DequantLibName = "poly_kv_nvfp4_dequant";

inline constexpr const char* kKvNvfp4DequantMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline half attn_nvfp4_ue4m3_to_half(uchar c) {
    const ushort bits = (c < 0x7Fu) ? ushort(uint(c) << 7u) : ushort(0u);
    return as_type<half>(bits) * half(0x1.0p+8f);
}

inline half4 attn_nvfp4_unpack4_half(uint p16, half sc) {
    const ushort4 bits = ushort4(
        ((p16 & 8u) << 12u) | ((p16 & 7u) << 9u),
        ((p16 & 0x80u) << 8u) | ((p16 & 0x70u) << 5u),
        ((p16 & 0x800u) << 4u) | ((p16 & 0x700u) << 1u),
        (p16 & 0x8000u) | ((p16 & 0x7000u) >> 3u));
    return (as_type<half4>(bits) * half(0x1.0p+14f)) * sc;
}

struct Nvfp4ToF16KvArgs {
    device const void* k_nvfp4;
    device const void* v_nvfp4;
    device void*       k_out;
    device void*       v_out;
    long               k_len;
    int                n_kv;
    int                pad;
};
static_assert(sizeof(Nvfp4ToF16KvArgs) == 48, "Nvfp4ToF16KvArgs size mismatch");

// Dequantize linear NVFP4-G16 K & V [k_len, n_kv, 72 B] -> exact IEEE FP16 [k_len, n_kv, 128 half].
// Grid: {(k_len * n_kv * 8 + 255) / 256, 1, 1}, Threads: 256 (1 thread per 16-element group).
kernel void poly_nvfp4_to_f16_kv_128(constant Nvfp4ToF16KvArgs& a [[buffer(0)]],
                                     uint gid [[thread_position_in_grid]]) {
    const ulong total_groups = ulong(a.k_len) * ulong(a.n_kv) * 8ul;
    if (ulong(gid) >= total_groups) return;
    const ulong head_idx = ulong(gid) >> 3;
    const ulong g = ulong(gid) & 7ul;
    const ulong src_off = head_idx * 72ul;
    const ulong dst_off = (head_idx << 7) + (g << 4);

    {
        device const uchar* base = static_cast<device const uchar*>(a.k_nvfp4) + src_off;
        const uint2 raw8 = *reinterpret_cast<device const uint2*>(base + (g << 3));
        const half sc = attn_nvfp4_ue4m3_to_half(base[64ul + g]);
        device half4* dst = reinterpret_cast<device half4*>(static_cast<device half*>(a.k_out) + dst_off);
        dst[0] = attn_nvfp4_unpack4_half(raw8.x, sc);
        dst[1] = attn_nvfp4_unpack4_half(raw8.x >> 16u, sc);
        dst[2] = attn_nvfp4_unpack4_half(raw8.y, sc);
        dst[3] = attn_nvfp4_unpack4_half(raw8.y >> 16u, sc);
    }
    {
        device const uchar* base = static_cast<device const uchar*>(a.v_nvfp4) + src_off;
        const uint2 raw8 = *reinterpret_cast<device const uint2*>(base + (g << 3));
        const half sc = attn_nvfp4_ue4m3_to_half(base[64ul + g]);
        device half4* dst = reinterpret_cast<device half4*>(static_cast<device half*>(a.v_out) + dst_off);
        dst[0] = attn_nvfp4_unpack4_half(raw8.x, sc);
        dst[1] = attn_nvfp4_unpack4_half(raw8.x >> 16u, sc);
        dst[2] = attn_nvfp4_unpack4_half(raw8.y, sc);
        dst[3] = attn_nvfp4_unpack4_half(raw8.y >> 16u, sc);
    }
}
)MSL";

inline constexpr const char* kAttnNvfp4MppLibName = "poly_attn_nvfp4_mpp";

inline constexpr const char* kAttnNvfp4MppMslSource = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant float kAttnNvfp4MppLog2E   = 1.4426950408889634f;
constant float kAttnNvfp4MppHalfMax = 65504.0f;

inline half attn_nvfp4_ue4m3_to_half(uchar c) {
    const ushort bits = (c < 0x7Fu) ? ushort(uint(c) << 7u) : ushort(0u);
    return as_type<half>(bits) * half(0x1.0p+8f);
}

inline half4 attn_nvfp4_unpack4_half(uint p16, half sc) {
    const ushort4 bits = ushort4(
        ((p16 & 8u) << 12u) | ((p16 & 7u) << 9u),
        ((p16 & 0x80u) << 8u) | ((p16 & 0x70u) << 5u),
        ((p16 & 0x800u) << 4u) | ((p16 & 0x700u) << 1u),
        (p16 & 0x8000u) | ((p16 & 0x7000u) >> 3u));
    return (as_type<half4>(bits) * half(0x1.0p+14f)) * sc;
}

struct AttnNvfp4MppArgs {
    device const void* q;
    device const void* k_nvfp4;
    device const void* v_nvfp4;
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
    int                n_splits;
    float              scale;
    int                q_stride_m;
    int                pad0;
    int                pad1;
};
static_assert(sizeof(AttnNvfp4MppArgs) == 112, "AttnNvfp4MppArgs size mismatch");

struct AttnNvfp4MppJoinArgs {
    device const void* part_o;
    device const void* part_m;
    device const void* part_l;
    device void*       out;
    int                rows;
    int                n_head;
    int                n_splits;
    int                pad;
};
static_assert(sizeof(AttnNvfp4MppJoinArgs) == 48, "AttnNvfp4MppJoinArgs size mismatch");

struct AttnNvfp4MppPackQArgs {
    device const void* q_in;
    device void*       q_out;
    int                rows;
    int                n_head;
    int                n_kv;
    int                padded_m;
    float              scale;
    int                pad;
};
static_assert(sizeof(AttnNvfp4MppPackQArgs) == 40, "AttnNvfp4MppPackQArgs size mismatch");

// Pack FP32 Q[rows, n_head, 128] -> pre-scaled FP16 Q_pack[n_kv, padded_m, 128], zero-padding tail rows.
// Grid: {(n_kv * padded_m + 3) / 4, 1, 1}, Threads: 128 (4 SIMD groups, 1 row per SG).
kernel void poly_attention_128_nvfp4_mpp_pack_q(constant AttnNvfp4MppPackQArgs& a [[buffer(0)]],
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
        const float scale_log2 = a.scale * kAttnNvfp4MppLog2E;
        device const float4* src = reinterpret_cast<device const float4*>(
            static_cast<device const float*>(a.q_in) +
            (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul);
        dst[lane] = half4(clamp(src[lane] * scale_log2, float4(-kAttnNvfp4MppHalfMax), float4(kAttnNvfp4MppHalfMax)));
    } else {
        dst[lane] = half4(0.0h);
    }
}

// Bank-conflict-free parallel online softmax over sS[Q_TILE, K_TILE] (already in base-2 log units)
// writing FP16 weights to sP[Q_TILE, K_TILE], per-query rescale factors to s_fac[Q_TILE], and
// per-SG change flags to sg_changed[4]. Linear Global KV (lo_q == 0).
template <int Q_TILE, int K_TILE>
inline void attn_nvfp4_mpp_softmax_step(threadgroup const float* sS,
                                        threadgroup half* sP,
                                        threadgroup float* s_fac,
                                        threadgroup uint* sg_changed,
                                        thread float& m_run,
                                        thread float& l_run,
                                        int n_q,
                                        long k_sub,
                                        int nc,
                                        long hi_q,
                                        bool full_block,
                                        bool has_tree,
                                        long pos0,
                                        ushort q_tmask,
                                        ushort tid,
                                        ushort sg,
                                        ushort lane) {
    constexpr int TPR = 128 / Q_TILE;
    constexpr int KPT = K_TILE / TPR;
    static_assert(128 % Q_TILE == 0, "128 must divide by Q_TILE");
    static_assert(TPR >= 1 && TPR <= 16 && ((TPR & (TPR - 1)) == 0), "TPR must be pow2 <= 16");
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
            if (TPR >= 2)  m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
            if (TPR >= 4)  m_tile = max(m_tile, simd_shuffle_xor(m_tile, 2u));
            if (TPR >= 8)  m_tile = max(m_tile, simd_shuffle_xor(m_tile, 4u));
            if (TPR >= 16) m_tile = max(m_tile, simd_shuffle_xor(m_tile, 8u));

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
                if (TPR >= 2)  l_part += simd_shuffle_xor(l_part, 1u);
                if (TPR >= 4)  l_part += simd_shuffle_xor(l_part, 2u);
                if (TPR >= 8)  l_part += simd_shuffle_xor(l_part, 4u);
                if (TPR >= 16) l_part += simd_shuffle_xor(l_part, 8u);
                m_run = m_new;
                l_run = l_run * corr + l_part;
                if (j == 0) s_fac[qi] = corr;
            }
        } else {
            const int c2 = int(clamp(hi_q - k_sub + 1L, 0L, long(nc)));
            if (c2 <= 0) {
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
                    const bool ok = (c < c2) && (!has_tree || k_pos < pos0 || (((q_tmask >> uint(k_pos - pos0)) & 1u) != 0u));
                    if (ok) {
                        m_tile = max(m_tile, sS[s_base + c]);
                    }
                }
                if (TPR >= 2)  m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
                if (TPR >= 4)  m_tile = max(m_tile, simd_shuffle_xor(m_tile, 2u));
                if (TPR >= 8)  m_tile = max(m_tile, simd_shuffle_xor(m_tile, 4u));
                if (TPR >= 16) m_tile = max(m_tile, simd_shuffle_xor(m_tile, 8u));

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
                        const bool ok = (c < c2) && (!has_tree || k_pos < pos0 || (((q_tmask >> uint(k_pos - pos0)) & 1u) != 0u));
                        if (ok) {
                            e = metal::fast::exp2(sS[s_base + c] - m_new);
                            l_part += e;
                        }
                        sP[s_base + c] = half(e);
                    }
                    if (TPR >= 2)  l_part += simd_shuffle_xor(l_part, 1u);
                    if (TPR >= 4)  l_part += simd_shuffle_xor(l_part, 2u);
                    if (TPR >= 8)  l_part += simd_shuffle_xor(l_part, 4u);
                    if (TPR >= 16) l_part += simd_shuffle_xor(l_part, 8u);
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

// TGSM-Q Apple10 MPP Flash-Decode NVFP4-G16 Attention (hd=128, linear Global KV).
// Grid: {n_qtiles, n_splits, n_kv}, Threads: 128 (4 SIMD groups).
template <int Q_TILE, int K_TILE, bool ALIAS_S, bool PREFETCH_V>
kernel void attn_nvfp4_mpp_tgq(constant AttnNvfp4MppArgs& a [[buffer(0)]],
                               uint3 tg [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int kHd = 128;
    constexpr int kChunks = (K_TILE * 8) / 128;  // 2 for K_TILE=32
    static_assert((K_TILE * 8) % 128 == 0 && kChunks >= 1, "K_TILE*8 must divide by 128");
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
    const int r_first = gr0 / gqa;
    const int r_last  = (gr0 + n_q - 1) / gqa;
    const long tile_hi = pos0 + long(r_last);
    const long tile_keys = max(0L, tile_hi + 1L);

    const int n_splits = max(a.n_splits, 1);
    const long n_kblocks = (tile_keys + long(K_TILE) - 1L) / long(K_TILE);
    const long q_blk = n_kblocks / long(n_splits);
    const long r_blk = n_kblocks % long(n_splits);
    const long b_begin = long(split_id) * q_blk + min(long(split_id), r_blk);
    const long b_end   = b_begin + q_blk + (long(split_id) < r_blk ? 1L : 0L);
    const long k_begin = b_begin * long(K_TILE);
    const long k_end   = min(tile_hi + 1L, b_end * long(K_TILE));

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
    const float scale_log2 = a.scale * kAttnNvfp4MppLog2E;
    for (int qr = int(sg); qr < Q_TILE; qr += 4) {
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sQ + qr * kHd + int(lane) * 4);
        if (qr < n_q) {
            const int gr = gr0 + qr;
            const int q_row = gr / gqa;
            const int q_g = gr - q_row * gqa;
            const int q_head = kvh * gqa + q_g;
            const float4 qv = *reinterpret_cast<device const float4*>(
                q_ptr + (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul + ulong(lane) * 4ul);
            *dst = half4(clamp(qv * scale_log2, float4(-kAttnNvfp4MppHalfMax), float4(kAttnNvfp4MppHalfMax)));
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
    const bool has_tree = (a.d_tree16 != nullptr);
    device const ushort* tree_mask = has_tree ? reinterpret_cast<device const ushort*>(
        static_cast<device const uchar*>(a.d_tree16) + 56ul) : nullptr;
    const ushort q_tmask = has_tree ? tree_mask[qi_row] : ushort(0xffffu);
    const long hi_q = pos0 + long(qi_row);
    const long hi_min = has_tree ? (pos0 - 1L) : (pos0 + long(r_first));

    device const uchar* knv_ptr = static_cast<device const uchar*>(a.k_nvfp4);
    device const uchar* vnv_ptr = static_cast<device const uchar*>(a.v_nvfp4);

    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (long k_sub = k_begin; k_sub < k_end; k_sub += long(K_TILE)) {
        const int nc = int(min(long(K_TILE), k_end - k_sub));
        const bool full_block = (nc == K_TILE) && (k_sub + long(K_TILE) - 1L <= hi_min);

        // 1. Cooperatively load & dequantize K[K_TILE, 128] into sKV (saving per-head byte offsets for V).
        ulong base_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c = it >> 3;
            const int g = it & 7;
            const int d = g << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                const ulong head_base = (ulong(k_sub + long(c)) * ulong(a.n_kv) + ulong(kvh)) * 72ul;
                base_reg[p] = head_base;
                const uint2 raw8 = *reinterpret_cast<device const uint2*>(knv_ptr + head_base + ulong(g << 3));
                const half sc = attn_nvfp4_ue4m3_to_half(knv_ptr[head_base + 64ul + ulong(g)]);
                dst[0] = attn_nvfp4_unpack4_half(raw8.x, sc);
                dst[1] = attn_nvfp4_unpack4_half(raw8.x >> 16u, sc);
                dst[2] = attn_nvfp4_unpack4_half(raw8.y, sc);
                dst[3] = attn_nvfp4_unpack4_half(raw8.y >> 16u, sc);
            } else {
                base_reg[p] = 0ul;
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

        // 3. Prefetch V NVFP4 into registers before softmax to overlap DRAM latency with exp2.
        uint2 vc_reg[PREFETCH_V ? kChunks : 1];
        uchar vs_reg[PREFETCH_V ? kChunks : 1];
        if (PREFETCH_V) {
#pragma clang loop unroll(full)
            for (int p = 0; p < kChunks; ++p) {
                const int it = p * 128 + int(tid);
                const int c = it >> 3;
                const int g = it & 7;
                if (c < nc) {
                    const ulong head_base = base_reg[p];
                    vc_reg[p] = *reinterpret_cast<device const uint2*>(vnv_ptr + head_base + ulong(g << 3));
                    vs_reg[p] = vnv_ptr[head_base + 64ul + ulong(g)];
                } else {
                    vc_reg[p] = uint2(0u);
                    vs_reg[p] = uchar(0u);
                }
            }
        }

        // 4. Online softmax over sS -> sP, s_fac, sg_changed.
        attn_nvfp4_mpp_softmax_step<Q_TILE, K_TILE>(sS, sP, s_fac, sg_changed, m_run, l_run,
                                                    n_q, k_sub, nc, hi_q, full_block,
                                                    has_tree, pos0, q_tmask, tid, sg, lane);

        if (ALIAS_S) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 5. Dequantize V[K_TILE, 128] into sKV.
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c = it >> 3;
            const int g = it & 7;
            const int d = g << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                uint2 raw8;
                uchar sc_u8;
                if (PREFETCH_V) {
                    raw8  = vc_reg[p];
                    sc_u8 = vs_reg[p];
                } else {
                    const ulong head_base = base_reg[p];
                    raw8  = *reinterpret_cast<device const uint2*>(vnv_ptr + head_base + ulong(g << 3));
                    sc_u8 = vnv_ptr[head_base + 64ul + ulong(g)];
                }
                const half sc = attn_nvfp4_ue4m3_to_half(sc_u8);
                dst[0] = attn_nvfp4_unpack4_half(raw8.x, sc);
                dst[1] = attn_nvfp4_unpack4_half(raw8.x >> 16u, sc);
                dst[2] = attn_nvfp4_unpack4_half(raw8.y, sc);
                dst[3] = attn_nvfp4_unpack4_half(raw8.y >> 16u, sc);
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

// Device-Q 64x32 Apple10 MPP Flash-Decode NVFP4-G16 Attention (hd=128, linear Global KV).
// Reads pre-scaled packed FP16 Q[n_kv, q_stride_m, 128] directly from L1/L2 and aliases sKV/sS
// (12.27 KiB TGSM -> 2 TGs/core!), with V prefetch before softmax and overlapped tot rescale.
template <int Q_TILE, int K_TILE, bool PREFETCH_V>
kernel void attn_nvfp4_mpp_devq(constant AttnNvfp4MppArgs& a [[buffer(0)]],
                                uint3 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int kHd = 128;
    constexpr int kChunks = (K_TILE * 8) / 128;  // 2 for K_TILE=32
    static_assert((K_TILE * 8) % 128 == 0 && kChunks >= 1, "K_TILE*8 must divide by 128");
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
    const int r_first = gr0 / gqa;
    const int r_last  = (gr0 + n_q - 1) / gqa;
    const long tile_hi = pos0 + long(r_last);
    const long tile_keys = max(0L, tile_hi + 1L);

    const int n_splits = max(a.n_splits, 1);
    const long n_kblocks = (tile_keys + long(K_TILE) - 1L) / long(K_TILE);
    const long q_blk = n_kblocks / long(n_splits);
    const long r_blk = n_kblocks % long(n_splits);
    const long b_begin = long(split_id) * q_blk + min(long(split_id), r_blk);
    const long b_end   = b_begin + q_blk + (long(split_id) < r_blk ? 1L : 0L);
    const long k_begin = b_begin * long(K_TILE);
    const long k_end   = min(tile_hi + 1L, b_end * long(K_TILE));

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
    const bool has_tree = (a.d_tree16 != nullptr);
    device const ushort* tree_mask = has_tree ? reinterpret_cast<device const ushort*>(
        static_cast<device const uchar*>(a.d_tree16) + 56ul) : nullptr;
    const ushort q_tmask = has_tree ? tree_mask[qi_row] : ushort(0xffffu);
    const long hi_q = pos0 + long(qi_row);
    const long hi_min = has_tree ? (pos0 - 1L) : (pos0 + long(r_first));

    device const uchar* knv_ptr = static_cast<device const uchar*>(a.k_nvfp4);
    device const uchar* vnv_ptr = static_cast<device const uchar*>(a.v_nvfp4);

    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (long k_sub = k_begin; k_sub < k_end; k_sub += long(K_TILE)) {
        const int nc = int(min(long(K_TILE), k_end - k_sub));
        const bool full_block = (nc == K_TILE) && (k_sub + long(K_TILE) - 1L <= hi_min);

        ulong base_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c = it >> 3;
            const int g = it & 7;
            const int d = g << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                const ulong head_base = (ulong(k_sub + long(c)) * ulong(a.n_kv) + ulong(kvh)) * 72ul;
                base_reg[p] = head_base;
                const uint2 raw8 = *reinterpret_cast<device const uint2*>(knv_ptr + head_base + ulong(g << 3));
                const half sc = attn_nvfp4_ue4m3_to_half(knv_ptr[head_base + 64ul + ulong(g)]);
                dst[0] = attn_nvfp4_unpack4_half(raw8.x, sc);
                dst[1] = attn_nvfp4_unpack4_half(raw8.x >> 16u, sc);
                dst[2] = attn_nvfp4_unpack4_half(raw8.y, sc);
                dst[3] = attn_nvfp4_unpack4_half(raw8.y >> 16u, sc);
            } else {
                base_reg[p] = 0ul;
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

        // Prefetch V NVFP4 into registers BEFORE softmax to overlap DRAM latency with exp2.
        uint2 vc_reg[PREFETCH_V ? kChunks : 1];
        uchar vs_reg[PREFETCH_V ? kChunks : 1];
        if (PREFETCH_V) {
#pragma clang loop unroll(full)
            for (int p = 0; p < kChunks; ++p) {
                const int it = p * 128 + int(tid);
                const int c = it >> 3;
                const int g = it & 7;
                if (c < nc) {
                    const ulong head_base = base_reg[p];
                    vc_reg[p] = *reinterpret_cast<device const uint2*>(vnv_ptr + head_base + ulong(g << 3));
                    vs_reg[p] = vnv_ptr[head_base + 64ul + ulong(g)];
                } else {
                    vc_reg[p] = uint2(0u);
                    vs_reg[p] = uchar(0u);
                }
            }
        }

        attn_nvfp4_mpp_softmax_step<Q_TILE, K_TILE>(sS, sP, s_fac, sg_changed, m_run, l_run,
                                                    n_q, k_sub, nc, hi_q, full_block,
                                                    has_tree, pos0, q_tmask, tid, sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c = it >> 3;
            const int g = it & 7;
            const int d = g << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                uint2 raw8;
                uchar sc_u8;
                if (PREFETCH_V) {
                    raw8  = vc_reg[p];
                    sc_u8 = vs_reg[p];
                } else {
                    const ulong head_base = base_reg[p];
                    raw8  = *reinterpret_cast<device const uint2*>(vnv_ptr + head_base + ulong(g << 3));
                    sc_u8 = vnv_ptr[head_base + 64ul + ulong(g)];
                }
                const half sc = attn_nvfp4_ue4m3_to_half(sc_u8);
                dst[0] = attn_nvfp4_unpack4_half(raw8.x, sc);
                dst[1] = attn_nvfp4_unpack4_half(raw8.x >> 16u, sc);
                dst[2] = attn_nvfp4_unpack4_half(raw8.y, sc);
                dst[3] = attn_nvfp4_unpack4_half(raw8.y >> 16u, sc);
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

        // Unconditional barrier: ensures opO.run completes across all SGs before next K-tile or n_splits==1 epilogue.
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
kernel void poly_attention_128_nvfp4_mpp_join(constant AttnNvfp4MppJoinArgs& a [[buffer(0)]],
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

template [[host_name("poly_attention_128_nvfp4_mpp_q16_k32")]]
kernel decltype(attn_nvfp4_mpp_tgq<16, 32, false, true>)  attn_nvfp4_mpp_tgq<16, 32, false, true>;

template [[host_name("poly_attention_128_nvfp4_mpp_q32_k32")]]
kernel decltype(attn_nvfp4_mpp_tgq<32, 32, false, true>)  attn_nvfp4_mpp_tgq<32, 32, false, true>;

template [[host_name("poly_attention_128_nvfp4_mpp_q64_k32_devq")]]
kernel decltype(attn_nvfp4_mpp_devq<64, 32, true>)        attn_nvfp4_mpp_devq<64, 32, true>;
)MSL";

}  // namespace strata::poly::metal_detail
