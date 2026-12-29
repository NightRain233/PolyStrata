// metal/src/poly/muse_attn_batch_a10_msl.hpp - Embedded Apple10 Metal 4 MPP Batched Multi-Slot
// Attention, Fused Batched K+V Store, and 13L Global 2-Segment CoW Cascade MSL for Muse Glimmer.
// Always compiled with fast_math = false (MTL::MathModeSafe) for exact -INFINITY, NaN,
// and UE4M3/E2M1 bit-math. Compiles 0 pipelines when disabled or on non-Apple10 GPUs.
#pragma once

namespace strata::poly::metal_detail {

inline constexpr const char* kMuseAttnBatchLibName = "poly_muse_attn_batch_a10";

inline constexpr const char* kMuseAttnBatchMslSource = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant float kMuseLog2E   = 1.4426950408889634f;
constant float kMuseHalfMax = 65504.0f;

// Exact IEEE-754 float32 reciprocals 1.0f / kv_nvfp4_ue4m3_to_f32(c) for c = 0x01..0x7E (0.0f for 0x00 and 0x7F).
constant float kMuseNvfp4Ue4m3Inv[128] = {
                0.0f,        0x1.0p+9f,        0x1.0p+8f,   0x1.555556p+7f,        0x1.0p+7f,   0x1.99999ap+6f,   0x1.555556p+6f,   0x1.24924ap+6f,
           0x1.0p+6f,   0x1.c71c72p+5f,   0x1.99999ap+5f,   0x1.745d18p+5f,   0x1.555556p+5f,   0x1.3b13b2p+5f,   0x1.24924ap+5f,   0x1.111112p+5f,
           0x1.0p+5f,   0x1.c71c72p+4f,   0x1.99999ap+4f,   0x1.745d18p+4f,   0x1.555556p+4f,   0x1.3b13b2p+4f,   0x1.24924ap+4f,   0x1.111112p+4f,
           0x1.0p+4f,   0x1.c71c72p+3f,   0x1.99999ap+3f,   0x1.745d18p+3f,   0x1.555556p+3f,   0x1.3b13b2p+3f,   0x1.24924ap+3f,   0x1.111112p+3f,
           0x1.0p+3f,   0x1.c71c72p+2f,   0x1.99999ap+2f,   0x1.745d18p+2f,   0x1.555556p+2f,   0x1.3b13b2p+2f,   0x1.24924ap+2f,   0x1.111112p+2f,
           0x1.0p+2f,   0x1.c71c72p+1f,   0x1.99999ap+1f,   0x1.745d18p+1f,   0x1.555556p+1f,   0x1.3b13b2p+1f,   0x1.24924ap+1f,   0x1.111112p+1f,
           0x1.0p+1f,   0x1.c71c72p+0f,   0x1.99999ap+0f,   0x1.745d18p+0f,   0x1.555556p+0f,   0x1.3b13b2p+0f,   0x1.24924ap+0f,   0x1.111112p+0f,
           0x1.0p+0f,   0x1.c71c72p-1f,   0x1.99999ap-1f,   0x1.745d18p-1f,   0x1.555556p-1f,   0x1.3b13b2p-1f,   0x1.24924ap-1f,   0x1.111112p-1f,
           0x1.0p-1f,   0x1.c71c72p-2f,   0x1.99999ap-2f,   0x1.745d18p-2f,   0x1.555556p-2f,   0x1.3b13b2p-2f,   0x1.24924ap-2f,   0x1.111112p-2f,
           0x1.0p-2f,   0x1.c71c72p-3f,   0x1.99999ap-3f,   0x1.745d18p-3f,   0x1.555556p-3f,   0x1.3b13b2p-3f,   0x1.24924ap-3f,   0x1.111112p-3f,
           0x1.0p-3f,   0x1.c71c72p-4f,   0x1.99999ap-4f,   0x1.745d18p-4f,   0x1.555556p-4f,   0x1.3b13b2p-4f,   0x1.24924ap-4f,   0x1.111112p-4f,
           0x1.0p-4f,   0x1.c71c72p-5f,   0x1.99999ap-5f,   0x1.745d18p-5f,   0x1.555556p-5f,   0x1.3b13b2p-5f,   0x1.24924ap-5f,   0x1.111112p-5f,
           0x1.0p-5f,   0x1.c71c72p-6f,   0x1.99999ap-6f,   0x1.745d18p-6f,   0x1.555556p-6f,   0x1.3b13b2p-6f,   0x1.24924ap-6f,   0x1.111112p-6f,
           0x1.0p-6f,   0x1.c71c72p-7f,   0x1.99999ap-7f,   0x1.745d18p-7f,   0x1.555556p-7f,   0x1.3b13b2p-7f,   0x1.24924ap-7f,   0x1.111112p-7f,
           0x1.0p-7f,   0x1.c71c72p-8f,   0x1.99999ap-8f,   0x1.745d18p-8f,   0x1.555556p-8f,   0x1.3b13b2p-8f,   0x1.24924ap-8f,   0x1.111112p-8f,
           0x1.0p-8f,   0x1.c71c72p-9f,   0x1.99999ap-9f,   0x1.745d18p-9f,   0x1.555556p-9f,   0x1.3b13b2p-9f,   0x1.24924ap-9f,             0.0f
};

inline uchar muse_nvfp4_f32_to_ue4m3(float x) {
    if (!(x > 0.0f)) return uchar(0u);
    if (x >= 448.0f) return uchar(0x7Eu);
    if (x < 0.015625f) {
        const float v = x * 512.0f;
        int n = int(v);
        const float f = v - float(n);
        if (f > 0.5f || (f == 0.5f && (n & 1) != 0)) ++n;
        return uchar(n);
    }
    const uint bits = as_type<uint>(x);
    const uint lsb = (bits >> 20u) & 1u;
    const uint rounded = bits + (0x7FFFFu + lsb);
    const uint exp = ((rounded >> 23u) & 0xFFu) - 120u;
    const uint mant = (rounded >> 20u) & 7u;
    const uint code = (exp << 3u) | mant;
    return uchar(code > 0x7Eu ? 0x7Eu : code);
}

inline uchar muse_nvfp4_f32_to_e2m1(float x) {
    const uint sign = x < 0.0f ? 8u : 0u;
    const float a = x < 0.0f ? -x : x;
    uint mag;
    if (!(a > 0.25f))    mag = 0u;
    else if (a < 0.75f)  mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f)  mag = 3u;
    else if (a <= 2.50f) mag = 4u;
    else if (a < 3.50f)  mag = 5u;
    else if (a <= 5.00f) mag = 6u;
    else                 mag = 7u;
    return uchar(sign | mag);
}

inline half muse_nvfp4_ue4m3_to_half(uchar c) {
    const ushort bits = (c < 0x7Fu) ? ushort(uint(c) << 7u) : ushort(0u);
    return as_type<half>(bits) * half(0x1.0p+8f);
}

inline half4 muse_nvfp4_unpack4_half(uint p16, half sc) {
    const ushort4 bits = ushort4(
        ((p16 & 8u) << 12u) | ((p16 & 7u) << 9u),
        ((p16 & 0x80u) << 8u) | ((p16 & 0x70u) << 5u),
        ((p16 & 0x800u) << 4u) | ((p16 & 0x700u) << 1u),
        (p16 & 0x8000u) | ((p16 & 0x7000u) >> 3u));
    return (as_type<half4>(bits) * half(0x1.0p+14f)) * sc;
}

struct MuseKvStoreArgs {
    device const void* k_in;
    device const void* v_in;
    device void*       dst_k[64];
    device void*       dst_ks[64];
    device void*       dst_v[64];
    device void*       dst_vs[64];
    int                slot_row_off[64];
    int                slot_first_row[64];
    int                slot_pos_adj[64];
    uchar              row_slot[256];
    int                chunk_rows;
    int                n_kv;
    int                ring;
    int                pad;
};
static_assert(sizeof(MuseKvStoreArgs) == 3104, "MuseKvStoreArgs size mismatch");

struct MuseBatchPackQArgs {
    device const void* q_in;
    device void*       q_out;
    int                slot_src_row[64];
    int                slot_n_tokens[64];
    int                n_slots;
    int                n_head;
    int                n_kv;
    int                q_stride_m;
    float              scale;
    int                pad0;
};
static_assert(sizeof(MuseBatchPackQArgs) == 552, "MuseBatchPackQArgs size mismatch");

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

struct MuseCowPackQArgs {
    device const void* q_in;
    device void*       q_out;
    int                group_src_rows[256];
    int                group_rows;
    int                n_head;
    int                n_kv;
    int                padded_m;
    float              scale;
    int                pad;
};
static_assert(sizeof(MuseCowPackQArgs) == 1064, "MuseCowPackQArgs size mismatch");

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

struct MuseJoinArgs {
    device const void* part_o;
    device const void* part_m;
    device const void* part_l;
    device void*       out;
    int                row_out_idx[256];
    int                row_n_splits[256];
    int                chunk_rows;
    int                n_head;
    int                part_stride;
    int                pad;
};
static_assert(sizeof(MuseJoinArgs) == 2096, "MuseJoinArgs size mismatch");

// =================================================================================================
// Kernel 1: Fused Batched K+V Store (ALL slots, K and V in ONE dispatch, hd == 128).
// Grid: {chunk_rows, n_kv * 2, 1}, Threads: 128 (tid == d in 0..127; 4 SGs = 4 Q8_0 blocks / 8 NVFP4 groups).
// =================================================================================================
template <int FMT>
kernel void muse_batch_kv_store_kernel(constant MuseKvStoreArgs& a [[buffer(0)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       ushort tid [[thread_index_in_threadgroup]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    const int r = int(tg.x);
    if (r >= a.chunk_rows) return;
    const int kvh = int(tg.y >> 1u);
    const bool is_v = (tg.y & 1u) != 0u;
    if (kvh >= a.n_kv) return;

    const int s = int(a.row_slot[r]);
    const int local_t = r - a.slot_first_row[s];
    const int src_r = a.slot_row_off[s] + local_t;
    long dst_r = long(a.slot_pos_adj[s]) + long(local_t);
    if (dst_r < 0L) return;
    if (a.ring > 0) dst_r %= long(a.ring);

    device const float* src = static_cast<device const float*>(is_v ? a.v_in : a.k_in);
    const float x = src[(ulong(src_r) * ulong(a.n_kv) + ulong(kvh)) * 128ul + ulong(tid)];

    if constexpr (FMT == 0) {
        device half* dst = static_cast<device half*>(is_v ? a.dst_v[s] : a.dst_k[s]);
        dst[(ulong(dst_r) * ulong(a.n_kv) + ulong(kvh)) * 128ul + ulong(tid)] =
            half(clamp(x, -kMuseHalfMax, kMuseHalfMax));
    } else if constexpr (FMT == 1) {
        const float d = simd_max(fabs(x)) / 127.0f;
        const char q = (d != 0.0f) ? char(clamp(round(x / d), -127.0f, 127.0f)) : char(0);
        const ulong base = (ulong(dst_r) * ulong(a.n_kv) + ulong(kvh)) * 128ul;
        device char* codes = static_cast<device char*>(is_v ? a.dst_v[s] : a.dst_k[s]);
        device half* scales = static_cast<device half*>(is_v ? a.dst_vs[s] : a.dst_ks[s]);
        codes[base + ulong(tid)] = q;
        if (lane == 0u) scales[(base >> 5) + ulong(sg)] = half(d);
    } else {
        float amax = fmax(0.0f, fabs(x));
        amax = fmax(amax, simd_shuffle_xor(amax, 8u));
        amax = fmax(amax, simd_shuffle_xor(amax, 4u));
        amax = fmax(amax, simd_shuffle_xor(amax, 2u));
        amax = fmax(amax, simd_shuffle_xor(amax, 1u));
        const uchar sc = muse_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
        const float inv = (sc >= 0x7Fu) ? 0.0f : kMuseNvfp4Ue4m3Inv[sc];
        const uchar q = muse_nvfp4_f32_to_e2m1(x * inv);
        const uchar q_hi = uchar(simd_shuffle_xor(uint(q), 1u));
        device uchar* dst = static_cast<device uchar*>(is_v ? a.dst_v[s] : a.dst_k[s]) +
                            (ulong(dst_r) * ulong(a.n_kv) + ulong(kvh)) * 72ul;
        if ((tid & 1u) == 0u) dst[tid >> 1u] = uchar(q | (q_hi << 4u));
        if ((tid & 15u) == 0u) dst[64ul + ulong(tid >> 4u)] = sc;
    }
}

// =================================================================================================
// Shared Bank-Conflict-Free Parallel Online Softmax Helper (base-2 log scale in sS)
// =================================================================================================
template <int Q_TILE, int K_TILE>
inline void muse_mpp_softmax_step(threadgroup const float* sS,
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
                    if (c >= c1 && c < c2) {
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
                        if (c >= c1 && c < c2) {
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

template <int K_TILE>
inline ulong muse_phys_cell(long k_sub, long k_sub_slot, long pfx_len, int c, int ring) {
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
    return ulong(cell);
}

// =================================================================================================
// Kernel 2: Batched Multi-Slot MPP Attention (SWA, non-CoW Global, and Stage 2 Suffix of CoW).
// Grid: {n_q_tiles_max, n_splits, n_slots * n_kv}, Threads: 128 (4 SIMD groups).
// =================================================================================================
template <int FMT, int Q_TILE, int K_TILE, bool ALIAS_S, bool PREFETCH_V>
kernel void muse_batch_attn_tgq(constant MuseBatchAttnArgs& a [[buffer(0)]],
                                uint3 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int kHd = 128;
    constexpr int kChunks = (K_TILE * 8) / 128;  // 2 for K_TILE=32
    static_assert((K_TILE * 8) % 128 == 0 && kChunks >= 1, "K_TILE*8 must divide by 128");
    constexpr int kKvBytes  = K_TILE * kHd * 2;
    constexpr int kSBytes   = Q_TILE * K_TILE * 4;
    constexpr int kRawBytes = ALIAS_S ? (kKvBytes > kSBytes ? kKvBytes : kSBytes) : kKvBytes;
    constexpr int kTgsmBytes = (Q_TILE * kHd * 2) + kRawBytes + (ALIAS_S ? 16 : kSBytes) +
                               (Q_TILE * K_TILE * 2) + (Q_TILE * 4) + 16;
    static_assert(kTgsmBytes <= 32768, "muse_batch_attn_tgq TGSM exceeds 32 KiB");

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
    const int slot_idx = int(tg.z) / a.n_kv;
    const int kvh      = int(tg.z) - slot_idx * a.n_kv;
    if (slot_idx >= a.n_slots) return;

    const int gqa      = a.n_head / a.n_kv;
    const int n_tokens = a.slot_n_tokens[slot_idx];
    const int m_tot    = n_tokens * gqa;
    const int gr0      = qt * Q_TILE;
    const int n_q      = min(Q_TILE, m_tot - gr0);
    if (n_q <= 0) return;

    const int src_row0  = a.slot_src_row[slot_idx];
    const int part_row0 = a.slot_part_row[slot_idx];
    const long pos0     = long(a.slot_pos0[slot_idx]);
    const long pfx_len  = long(a.slot_pfx_len[slot_idx]);
    const int split_off = a.slot_split_off[slot_idx];
    const int part_stride = a.part_stride;

    const int r_first = gr0 / gqa;
    const int r_last  = (gr0 + n_q - 1) / gqa;
    const long tile_lo = (a.window > 0) ? max(0L, pos0 + long(r_first) - long(a.window) + 1L) : pfx_len;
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
        if (part_stride > 0) {
            const int out_split = split_off + split_id;
            for (int rr = int(tid); rr < n_q; rr += 128) {
                const int gr = gr0 + rr;
                const int q_row = gr / gqa;
                const int q_g = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                const ulong slot =
                    (ulong(part_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(part_stride) +
                    ulong(out_split);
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
                    out + (ulong(src_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul)[d4] = float4(0.0f);
            }
        }
        return;
    }

    // Load & pre-scale Q[Q_TILE, 128] into sQ (base-2 log scale).
    device const float* q_ptr = static_cast<device const float*>(a.q);
    const float scale_log2 = a.scale * kMuseLog2E;
    for (int qr = int(sg); qr < Q_TILE; qr += 4) {
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sQ + qr * kHd + int(lane) * 4);
        if (qr < n_q) {
            const int gr = gr0 + qr;
            const int q_row = gr / gqa;
            const int q_g = gr - q_row * gqa;
            const int q_head = kvh * gqa + q_g;
            const float4 qv = *reinterpret_cast<device const float4*>(
                q_ptr + (ulong(src_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul + ulong(lane) * 4ul);
            *dst = half4(clamp(qv * scale_log2, float4(-kMuseHalfMax), float4(kMuseHalfMax)));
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
    const long pos_q = pos0 + long(qi_row);
    const long lo_q  = (a.window > 0) ? max(0L, pos_q - long(a.window) + 1L) : pfx_len;
    const long hi_q  = pos_q;

    const long lo_max = (a.window > 0) ? max(0L, pos0 + long(r_last) - long(a.window) + 1L) : pfx_len;
    const long hi_min = pos0 + long(r_first);

    device const void* kp_raw  = a.k_ptr[slot_idx];
    device const void* ksp_raw = a.ks_ptr[slot_idx];
    device const void* vp_raw  = a.v_ptr[slot_idx];
    device const void* vsp_raw = a.vs_ptr[slot_idx];

    float m_run = -INFINITY;
    float l_run = 0.0f;
    long k_sub_slot = (a.ring > 0) ? (k_begin % long(a.ring)) : (k_begin - pfx_len);

    for (long k_sub = k_begin; k_sub < k_end; k_sub += long(K_TILE)) {
        const int nc = int(min(long(K_TILE), k_end - k_sub));
        const bool full_block = (nc == K_TILE) && (k_sub >= lo_max) && (k_sub + long(K_TILE) - 1L <= hi_min);

        // 1. Cooperatively load & dequantize K[K_TILE, 128] into sKV.
        ulong addr_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c = it >> 3;
            const int g = it & 7;
            const int d = g << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                const ulong cell = muse_phys_cell<K_TILE>(k_sub, k_sub_slot, pfx_len, c, a.ring);
                if constexpr (FMT == 0) {
                    const ulong off = (cell * ulong(a.n_kv) + ulong(kvh)) * 128ul + ulong(d);
                    addr_reg[p] = off;
                    device const half* kf = static_cast<device const half*>(kp_raw) + off;
                    reinterpret_cast<threadgroup uint4*>(dst)[0] = *reinterpret_cast<device const uint4*>(kf);
                    reinterpret_cast<threadgroup uint4*>(dst)[1] = *reinterpret_cast<device const uint4*>(kf + 8ul);
                } else if constexpr (FMT == 1) {
                    const ulong at = (cell * ulong(a.n_kv) + ulong(kvh)) * 128ul + ulong(d);
                    addr_reg[p] = at;
                    const half hsc = static_cast<device const half*>(ksp_raw)[at >> 5];
                    const uint4 raw16 = *reinterpret_cast<device const uint4*>(static_cast<device const char*>(kp_raw) + at);
                    dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
                    dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
                    dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
                    dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
                } else {
                    const ulong head_base = (cell * ulong(a.n_kv) + ulong(kvh)) * 72ul;
                    addr_reg[p] = head_base;
                    device const uchar* knv = static_cast<device const uchar*>(kp_raw);
                    const uint2 raw8 = *reinterpret_cast<device const uint2*>(knv + head_base + ulong(g << 3));
                    const half sc = muse_nvfp4_ue4m3_to_half(knv[head_base + 64ul + ulong(g)]);
                    dst[0] = muse_nvfp4_unpack4_half(raw8.x, sc);
                    dst[1] = muse_nvfp4_unpack4_half(raw8.x >> 16u, sc);
                    dst[2] = muse_nvfp4_unpack4_half(raw8.y, sc);
                    dst[3] = muse_nvfp4_unpack4_half(raw8.y >> 16u, sc);
                }
            } else {
                addr_reg[p] = 0ul;
                dst[0] = half4(0.0h);
                dst[1] = half4(0.0h);
                dst[2] = half4(0.0h);
                dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Score GEMM S[Q_TILE, K_TILE] = Q @ K^T -> FP32 sS (A10U-L55 TG-uniform barriers).
        {
            auto s_tile = opS.template get_destination_cooperative_tensor<QType, KType, float>();
            opS.run(tQ, tKV, s_tile);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            s_tile.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Prefetch V into registers before softmax to overlap DRAM latency with exp2.
        uint4 vf16_lo[(PREFETCH_V && FMT == 0) ? kChunks : 1];
        uint4 vf16_hi[(PREFETCH_V && FMT == 0) ? kChunks : 1];
        uint4 vq8_c[(PREFETCH_V && FMT == 1) ? kChunks : 1];
        half  vq8_s[(PREFETCH_V && FMT == 1) ? kChunks : 1];
        uint2 vnv_c[(PREFETCH_V && FMT == 2) ? kChunks : 1];
        uchar vnv_s[(PREFETCH_V && FMT == 2) ? kChunks : 1];
        if constexpr (PREFETCH_V) {
#pragma clang loop unroll(full)
            for (int p = 0; p < kChunks; ++p) {
                const int it = p * 128 + int(tid);
                const int c = it >> 3;
                const int g = it & 7;
                if constexpr (FMT == 0) {
                    if (c < nc) {
                        device const half* vf = static_cast<device const half*>(vp_raw) + addr_reg[p];
                        vf16_lo[p] = *reinterpret_cast<device const uint4*>(vf);
                        vf16_hi[p] = *reinterpret_cast<device const uint4*>(vf + 8ul);
                    } else {
                        vf16_lo[p] = uint4(0u);
                        vf16_hi[p] = uint4(0u);
                    }
                } else if constexpr (FMT == 1) {
                    if (c < nc) {
                        const ulong at = addr_reg[p];
                        vq8_c[p] = *reinterpret_cast<device const uint4*>(static_cast<device const char*>(vp_raw) + at);
                        vq8_s[p] = static_cast<device const half*>(vsp_raw)[at >> 5];
                    } else {
                        vq8_c[p] = uint4(0u);
                        vq8_s[p] = half(0.0h);
                    }
                } else {
                    if (c < nc) {
                        const ulong hb = addr_reg[p];
                        device const uchar* vnv = static_cast<device const uchar*>(vp_raw);
                        vnv_c[p] = *reinterpret_cast<device const uint2*>(vnv + hb + ulong(g << 3));
                        vnv_s[p] = vnv[hb + 64ul + ulong(g)];
                    } else {
                        vnv_c[p] = uint2(0u);
                        vnv_s[p] = uchar(0u);
                    }
                }
            }
        }

        // 4. Online softmax over sS -> sP, s_fac, sg_changed.
        muse_mpp_softmax_step<Q_TILE, K_TILE>(sS, sP, s_fac, sg_changed, m_run, l_run,
                                              n_q, k_sub, nc, lo_q, hi_q, full_block, tid, sg, lane);

        if constexpr (ALIAS_S) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 5. Dequantize/write V[K_TILE, 128] into sKV.
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c = it >> 3;
            const int g = it & 7;
            const int d = g << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                if constexpr (FMT == 0) {
                    if constexpr (PREFETCH_V) {
                        reinterpret_cast<threadgroup uint4*>(dst)[0] = vf16_lo[p];
                        reinterpret_cast<threadgroup uint4*>(dst)[1] = vf16_hi[p];
                    } else {
                        device const half* vf = static_cast<device const half*>(vp_raw) + addr_reg[p];
                        reinterpret_cast<threadgroup uint4*>(dst)[0] = *reinterpret_cast<device const uint4*>(vf);
                        reinterpret_cast<threadgroup uint4*>(dst)[1] = *reinterpret_cast<device const uint4*>(vf + 8ul);
                    }
                } else if constexpr (FMT == 1) {
                    uint4 raw16;
                    half hsc;
                    if constexpr (PREFETCH_V) {
                        raw16 = vq8_c[p];
                        hsc   = vq8_s[p];
                    } else {
                        const ulong at = addr_reg[p];
                        raw16 = *reinterpret_cast<device const uint4*>(static_cast<device const char*>(vp_raw) + at);
                        hsc   = static_cast<device const half*>(vsp_raw)[at >> 5];
                    }
                    dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
                    dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
                    dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
                    dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
                } else {
                    uint2 raw8;
                    uchar sc_u8;
                    if constexpr (PREFETCH_V) {
                        raw8  = vnv_c[p];
                        sc_u8 = vnv_s[p];
                    } else {
                        const ulong hb = addr_reg[p];
                        device const uchar* vnv = static_cast<device const uchar*>(vp_raw);
                        raw8  = *reinterpret_cast<device const uint2*>(vnv + hb + ulong(g << 3));
                        sc_u8 = vnv[hb + 64ul + ulong(g)];
                    }
                    const half sc = muse_nvfp4_ue4m3_to_half(sc_u8);
                    dst[0] = muse_nvfp4_unpack4_half(raw8.x, sc);
                    dst[1] = muse_nvfp4_unpack4_half(raw8.x >> 16u, sc);
                    dst[2] = muse_nvfp4_unpack4_half(raw8.y, sc);
                    dst[3] = muse_nvfp4_unpack4_half(raw8.y >> 16u, sc);
                }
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: write partials when part_stride > 0, or direct normalized output when part_stride == 0.
    if (part_stride > 0) {
        const int out_split = split_off + split_id;
        if (j == 0 && qi < n_q) {
            const int gr = gr0 + qi;
            const int q_row = gr / gqa;
            const int q_g = gr - q_row * gqa;
            const int q_head = kvh * gqa + q_g;
            const ulong slot =
                (ulong(part_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(part_stride) + ulong(out_split);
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
                    const ulong slot =
                        (ulong(part_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(part_stride) +
                        ulong(out_split);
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
                    out[(ulong(src_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul + ulong(ix[0])] =
                        tot[i] * s_fac[rr];
                }
            }
        }
    }
}

// =================================================================================================
// Kernel 2a: Pack multi-slot FP32 Q -> pre-scaled FP16 Q_pack[n_slots, n_kv, q_stride_m, 128]
// for Device-Q batched attention (base-2 log scale, zero-padded to q_stride_m).
// Grid: {(n_slots * n_kv * q_stride_m + 3) / 4, 1, 1}, Threads: 128 (4 SGs, 1 row/SG).
// =================================================================================================
kernel void muse_batch_pack_q_slots(constant MuseBatchPackQArgs& a [[buffer(0)]],
                                    uint tg [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    const int idx = int(tg) * 4 + int(sg);
    const int total = a.n_slots * a.n_kv * a.q_stride_m;
    if (idx >= total) return;
    const int sk_idx   = idx / a.q_stride_m;
    const int gr       = idx - sk_idx * a.q_stride_m;
    const int slot_idx = sk_idx / a.n_kv;
    const int kvh      = sk_idx - slot_idx * a.n_kv;
    const int gqa      = a.n_head / a.n_kv;
    const int m_tot    = a.slot_n_tokens[slot_idx] * gqa;

    device half4* dst = reinterpret_cast<device half4*>(
        static_cast<device half*>(a.q_out) + ulong(idx) * 128ul);
    if (gr < m_tot) {
        const int q_row  = gr / gqa;
        const int q_g    = gr - q_row * gqa;
        const int q_head = kvh * gqa + q_g;
        const int src_r  = a.slot_src_row[slot_idx] + q_row;
        const float scale_log2 = a.scale * kMuseLog2E;
        device const float4* src = reinterpret_cast<device const float4*>(
            static_cast<device const float*>(a.q_in) +
            (ulong(src_r) * ulong(a.n_head) + ulong(q_head)) * 128ul);
        dst[lane] = half4(clamp(src[lane] * scale_log2, float4(-kMuseHalfMax), float4(kMuseHalfMax)));
    } else {
        dst[lane] = half4(0.0h);
    }
}

// =================================================================================================
// Kernel 2b: Opt-in Device-Q Q8_0 Batched Multi-Slot MPP Attention (Q_TILE=32, K_TILE=64,
// ALIAS_S=true, PREFETCH_V=false -> 20.14 KiB TGSM <= 20800 B). Supports SWA ring wrap-around
// (ring >= K_TILE and ring < K_TILE), non-CoW Global, CoW Suffix, split-K (part_stride > 0),
// and direct-out (part_stride == 0).
// Grid: {n_q_tiles_max, n_splits, n_slots * n_kv}, Threads: 128 (4 SIMD groups).
// =================================================================================================
template <int Q_TILE, int K_TILE, bool PREFETCH_V>
kernel void muse_batch_attn_q8_devq(constant MuseBatchAttnArgs& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int kHd       = 128;
    constexpr int kChunks   = (K_TILE * 8) / 128;  // 4 for K_TILE=64
    static_assert((K_TILE * 8) % 128 == 0 && kChunks >= 1, "K_TILE*8 must divide by 128");
    constexpr int kKvBytes  = K_TILE * kHd * 2;
    constexpr int kSBytes   = Q_TILE * K_TILE * 4;
    constexpr int kRawBytes = (kKvBytes > kSBytes) ? kKvBytes : kSBytes;
    constexpr int kTgsmBytes = kRawBytes + (Q_TILE * K_TILE * 2) + (Q_TILE * 4) + 16;
    static_assert(kTgsmBytes <= 20800, "muse_batch_attn_q8_devq TGSM exceeds 20800 B");

    alignas(16) threadgroup uint4 s_raw[kRawBytes / 16];
    alignas(16) threadgroup uint4 s_p_raw[(Q_TILE * K_TILE * 2) / 16];
    threadgroup float s_fac[Q_TILE];
    threadgroup uint  sg_changed[4];

    threadgroup half*  sKV = reinterpret_cast<threadgroup half*>(s_raw);
    threadgroup float* sS  = reinterpret_cast<threadgroup float*>(s_raw);
    threadgroup half*  sP  = reinterpret_cast<threadgroup half*>(s_p_raw);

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
                const int gr = gr0 + rr;
                const int q_row = gr / gqa;
                const int q_g = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                const ulong slot =
                    (ulong(part_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(part_stride) +
                    ulong(out_split);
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
                    out + (ulong(src_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul)[d4] = float4(0.0f);
            }
        }
        return;
    }

    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tKV(sKV, dextents<int32_t, 2>(kHd, K_TILE));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sS,   dextents<int32_t, 2>(K_TILE, Q_TILE));
    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tP(sP,   dextents<int32_t, 2>(K_TILE, Q_TILE));

    constexpr auto dS = matmul2d_descriptor(Q_TILE, K_TILE, kHd, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(Q_TILE, kHd, K_TILE, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<4>> opS;
    matmul2d<dO, execution_simdgroups<4>> opO;

    using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(tKV)>;
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tP)>;
    auto tot = opO.template get_destination_cooperative_tensor<PType, KType, float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) tot[i] = 0.0f;
    }

    constexpr int TPR = 128 / Q_TILE;
    const int  qi     = int(tid) / TPR;
    const int  j      = int(tid) % TPR;
    const int  qi_row = (qi < n_q) ? ((gr0 + qi) / gqa) : 0;
    const long pos_q  = pos0 + long(qi_row);
    const long lo_q   = (a.window > 0) ? max(0L, pos_q - long(a.window) + 1L) : pfx_len;
    const long hi_q   = pos_q;

    const long lo_max = (a.window > 0) ? max(0L, pos0 + long(r_last) - long(a.window) + 1L) : pfx_len;
    const long hi_min = pos0 + long(r_first);

    device const char* kp_c  = static_cast<device const char*>(a.k_ptr[slot_idx]);
    device const half* ksp_h = static_cast<device const half*>(a.ks_ptr[slot_idx]);
    device const char* vp_c  = static_cast<device const char*>(a.v_ptr[slot_idx]);
    device const half* vsp_h = static_cast<device const half*>(a.vs_ptr[slot_idx]);

    float m_run = -INFINITY;
    float l_run = 0.0f;
    long k_sub_slot = (a.ring > 0) ? (k_begin % long(a.ring)) : (k_begin - pfx_len);

    for (long k_sub = k_begin; k_sub < k_end; k_sub += long(K_TILE)) {
        const int  nc         = int(min(long(K_TILE), k_end - k_sub));
        const bool full_block = (nc == K_TILE) && (k_sub >= lo_max) && (k_sub + long(K_TILE) - 1L <= hi_min);

        // 1. Cooperatively load & dequantize Q8_0 K[K_TILE, 128] into sKV.
        ulong addr_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int g  = it & 7;
            const int d  = g << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                const ulong cell = muse_phys_cell<K_TILE>(k_sub, k_sub_slot, pfx_len, c, a.ring);
                const ulong at   = (cell * ulong(a.n_kv) + ulong(kvh)) * 128ul + ulong(d);
                addr_reg[p] = at;
                const half  hsc   = ksp_h[at >> 5];
                const uint4 raw16 = *reinterpret_cast<device const uint4*>(kp_c + at);
                dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
                dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
                dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
                dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
            } else {
                addr_reg[p] = 0ul;
                dst[0] = half4(0.0h);
                dst[1] = half4(0.0h);
                dst[2] = half4(0.0h);
                dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Score GEMM S[Q_TILE, K_TILE] = Q_dev @ K^T -> FP32 sS (A10U-L55 TG-uniform barriers).
        {
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ_dev(
                static_cast<device half*>(const_cast<device void*>(a.q_pack)) +
                    ulong(slot_idx * a.n_kv + kvh) * ulong(a.q_stride_m) * 128ul,
                dextents<int32_t, 2>(kHd, a.q_stride_m));
            auto mQ = tQ_dev.slice(0, gr0);
            using DevQType = __tensor_ops_detail::__remove_addrspace_t<decltype(mQ)>;
            auto s_tile = opS.template get_destination_cooperative_tensor<DevQType, KType, float>();
            opS.run(mQ, tKV, s_tile);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            s_tile.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Optional register prefetch of V before softmax.
        uint4 vq8_c[PREFETCH_V ? kChunks : 1];
        half  vq8_s[PREFETCH_V ? kChunks : 1];
        if constexpr (PREFETCH_V) {
#pragma clang loop unroll(full)
            for (int p = 0; p < kChunks; ++p) {
                const int it = p * 128 + int(tid);
                const int c  = it >> 3;
                if (c < nc) {
                    const ulong at = addr_reg[p];
                    vq8_c[p] = *reinterpret_cast<device const uint4*>(vp_c + at);
                    vq8_s[p] = vsp_h[at >> 5];
                } else {
                    vq8_c[p] = uint4(0u);
                    vq8_s[p] = half(0.0h);
                }
            }
        }

        // 4. Online softmax over sS -> sP, s_fac, sg_changed.
        muse_mpp_softmax_step<Q_TILE, K_TILE>(sS, sP, s_fac, sg_changed, m_run, l_run,
                                              n_q, k_sub, nc, lo_q, hi_q, full_block, tid, sg, lane);

        // Barrier required because sS aliases sKV.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Dequantize Q8_0 V[K_TILE, 128] into sKV.
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int g  = it & 7;
            const int d  = g << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                uint4 raw16;
                half  hsc;
                if constexpr (PREFETCH_V) {
                    raw16 = vq8_c[p];
                    hsc   = vq8_s[p];
                } else {
                    const ulong at = addr_reg[p];
                    raw16 = *reinterpret_cast<device const uint4*>(vp_c + at);
                    hsc   = vsp_h[at >> 5];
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: write partials when part_stride > 0, or direct normalized output when part_stride == 0.
    if (part_stride > 0) {
        const int out_split = split_off + split_id;
        if (j == 0 && qi < n_q) {
            const int gr     = gr0 + qi;
            const int q_row  = gr / gqa;
            const int q_g    = gr - q_row * gqa;
            const int q_head = kvh * gqa + q_g;
            const ulong slot =
                (ulong(part_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(part_stride) + ulong(out_split);
            part_m[slot] = (l_run > 0.0f) ? m_run : -INFINITY;
            part_l[slot] = l_run;
        }
        for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
            if (tot.is_valid_element(i)) {
                const auto ix = tot.get_multidimensional_index(i);
                const int rr = int(ix[1]);
                if (rr < n_q) {
                    const int gr     = gr0 + rr;
                    const int q_row  = gr / gqa;
                    const int q_g    = gr - q_row * gqa;
                    const int q_head = kvh * gqa + q_g;
                    const ulong slot =
                        (ulong(part_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(part_stride) +
                        ulong(out_split);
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
                    const int gr     = gr0 + rr;
                    const int q_row  = gr / gqa;
                    const int q_g    = gr - q_row * gqa;
                    const int q_head = kvh * gqa + q_g;
                    out[(ulong(src_row0 + q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul + ulong(ix[0])] =
                        tot[i] * s_fac[rr];
                }
            }
        }
    }
}

// =================================================================================================
// Kernel 3a: Pack shared-prefix group's FP32 Q -> pre-scaled FP16 Q_pack[n_kv, padded_m, 128].
// Grid: {(n_kv * padded_m + 3) / 4, 1, 1}, Threads: 128 (4 SIMD groups, 1 row per SG).
// =================================================================================================
kernel void muse_cow_pack_q(constant MuseCowPackQArgs& a [[buffer(0)]],
                            uint tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    const int idx = int(tg) * 4 + int(sg);
    const int total = a.n_kv * a.padded_m;
    if (idx >= total) return;
    const int kvh = idx / a.padded_m;
    const int gr  = idx - kvh * a.padded_m;
    const int gqa = a.n_head / a.n_kv;
    const int m_tot = a.group_rows * gqa;
    device half4* dst = reinterpret_cast<device half4*>(
        static_cast<device half*>(a.q_out) + ulong(idx) * 128ul);
    if (gr < m_tot) {
        const int g = gr / gqa;
        const int q_g = gr - g * gqa;
        const int q_row = a.group_src_rows[g];
        const int q_head = kvh * gqa + q_g;
        const float scale_log2 = a.scale * kMuseLog2E;
        device const float4* src = reinterpret_cast<device const float4*>(
            static_cast<device const float*>(a.q_in) +
            (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul);
        dst[lane] = half4(clamp(src[lane] * scale_log2, float4(-kMuseHalfMax), float4(kMuseHalfMax)));
    } else {
        dst[lane] = half4(0.0h);
    }
}

// =================================================================================================
// Kernel 3b: Global 2-Segment CoW Cascade Shared-Prefix Attention (TGSM-Q for small m_tot <= 32,
// Device-Q Q_TILE=64 for m_tot > 32). Reads shared prefix [0, pfx_len) ONCE across all slots in
// the group (zero causal masking needed since 0 <= k < pfx_len <= pos_q for all queries).
// Grid: {n_q_tiles, n_pfx_splits, n_kv}, Threads: 128 (4 SIMD groups).
// =================================================================================================
template <int FMT, int Q_TILE, int K_TILE, bool DEV_Q, bool PREFETCH_V>
kernel void muse_cow_pfx_kernel(constant MuseCowPfxArgs& a [[buffer(0)]],
                                uint3 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int kHd = 128;
    constexpr int kChunks = (K_TILE * 8) / 128;  // 2 for K_TILE=32, 4 for K_TILE=64
    static_assert((K_TILE * 8) % 128 == 0 && kChunks >= 1, "K_TILE*8 must divide by 128");
    constexpr bool ALIAS_S = DEV_Q;
    constexpr int kKvBytes  = K_TILE * kHd * 2;
    constexpr int kSBytes   = Q_TILE * K_TILE * 4;
    constexpr int kRawBytes = ALIAS_S ? (kKvBytes > kSBytes ? kKvBytes : kSBytes) : kKvBytes;
    constexpr int kQBytes   = DEV_Q ? 16 : (Q_TILE * kHd * 2);
    constexpr int kTgsmBytes = kQBytes + kRawBytes + (ALIAS_S ? 16 : kSBytes) +
                               (Q_TILE * K_TILE * 2) + (Q_TILE * 4) + 16;
    static_assert(kTgsmBytes <= 32768, "muse_cow_pfx_kernel TGSM exceeds 32 KiB");

    alignas(16) threadgroup uint4 s_q_raw[kQBytes / 16];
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
    const int m_tot    = a.group_rows * gqa;
    const int gr0      = qt * Q_TILE;
    const int n_q      = min(Q_TILE, m_tot - gr0);
    if (n_q <= 0) return;

    const long pfx_len = long(a.pfx_len);
    const int n_splits = max(a.n_splits, 1);
    const long n_kblocks = (pfx_len + long(K_TILE) - 1L) / long(K_TILE);
    const long q_blk = n_kblocks / long(n_splits);
    const long r_blk = n_kblocks % long(n_splits);
    const long b_begin = long(split_id) * q_blk + min(long(split_id), r_blk);
    const long b_end   = b_begin + q_blk + (long(split_id) < r_blk ? 1L : 0L);
    const long k_begin = b_begin * long(K_TILE);
    const long k_end   = min(pfx_len, b_end * long(K_TILE));

    device float* part_o = static_cast<device float*>(a.part_o);
    device float* part_m = static_cast<device float*>(a.part_m);
    device float* part_l = static_cast<device float*>(a.part_l);

    if (k_begin >= k_end) {
        for (int rr = int(tid); rr < n_q; rr += 128) {
            const int gr = gr0 + rr;
            const int g = gr / gqa;
            const int q_g = gr - g * gqa;
            const int part_row = a.group_part_rows[g];
            const int q_head = kvh * gqa + q_g;
            const ulong slot =
                (ulong(part_row) * ulong(a.n_head) + ulong(q_head)) * ulong(a.part_stride) + ulong(split_id);
            part_m[slot] = -INFINITY;
            part_l[slot] = 0.0f;
        }
        return;
    }

    if constexpr (!DEV_Q) {
        device const float* q_ptr = static_cast<device const float*>(a.q);
        const float scale_log2 = a.scale * kMuseLog2E;
        for (int qr = int(sg); qr < Q_TILE; qr += 4) {
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sQ + qr * kHd + int(lane) * 4);
            if (qr < n_q) {
                const int gr = gr0 + qr;
                const int g = gr / gqa;
                const int q_g = gr - g * gqa;
                const int q_row = a.group_src_rows[g];
                const int q_head = kvh * gqa + q_g;
                const float4 qv = *reinterpret_cast<device const float4*>(
                    q_ptr + (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul + ulong(lane) * 4ul);
                *dst = half4(clamp(qv * scale_log2, float4(-kMuseHalfMax), float4(kMuseHalfMax)));
            } else {
                *dst = half4(0.0h);
            }
        }
    }

    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tKV(sKV, dextents<int32_t, 2>(kHd, K_TILE));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sS,   dextents<int32_t, 2>(K_TILE, Q_TILE));
    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tP(sP,   dextents<int32_t, 2>(K_TILE, Q_TILE));

    constexpr auto dS = matmul2d_descriptor(Q_TILE, K_TILE, kHd, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(Q_TILE, kHd, K_TILE, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<4>> opS;
    matmul2d<dO, execution_simdgroups<4>> opO;

    using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(tKV)>;
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tP)>;
    auto tot = opO.template get_destination_cooperative_tensor<PType, KType, float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) tot[i] = 0.0f;
    }

    constexpr int TPR = 128 / Q_TILE;
    const int qi = int(tid) / TPR;
    const int j  = int(tid) % TPR;

    device const void* kp_raw  = a.pfx_k;
    device const void* ksp_raw = a.pfx_ks;
    device const void* vp_raw  = a.pfx_v;
    device const void* vsp_raw = a.pfx_vs;

    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (long k_sub = k_begin; k_sub < k_end; k_sub += long(K_TILE)) {
        const int nc = int(min(long(K_TILE), k_end - k_sub));
        const bool full_block = (nc == K_TILE);

        ulong addr_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c = it >> 3;
            const int g = it & 7;
            const int d = g << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                const ulong cell = ulong(k_sub + long(c));
                if constexpr (FMT == 0) {
                    const ulong off = (cell * ulong(a.n_kv) + ulong(kvh)) * 128ul + ulong(d);
                    addr_reg[p] = off;
                    device const half* kf = static_cast<device const half*>(kp_raw) + off;
                    reinterpret_cast<threadgroup uint4*>(dst)[0] = *reinterpret_cast<device const uint4*>(kf);
                    reinterpret_cast<threadgroup uint4*>(dst)[1] = *reinterpret_cast<device const uint4*>(kf + 8ul);
                } else if constexpr (FMT == 1) {
                    const ulong at = (cell * ulong(a.n_kv) + ulong(kvh)) * 128ul + ulong(d);
                    addr_reg[p] = at;
                    const half hsc = static_cast<device const half*>(ksp_raw)[at >> 5];
                    const uint4 raw16 = *reinterpret_cast<device const uint4*>(static_cast<device const char*>(kp_raw) + at);
                    dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
                    dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
                    dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
                    dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
                } else {
                    const ulong head_base = (cell * ulong(a.n_kv) + ulong(kvh)) * 72ul;
                    addr_reg[p] = head_base;
                    device const uchar* knv = static_cast<device const uchar*>(kp_raw);
                    const uint2 raw8 = *reinterpret_cast<device const uint2*>(knv + head_base + ulong(g << 3));
                    const half sc = muse_nvfp4_ue4m3_to_half(knv[head_base + 64ul + ulong(g)]);
                    dst[0] = muse_nvfp4_unpack4_half(raw8.x, sc);
                    dst[1] = muse_nvfp4_unpack4_half(raw8.x >> 16u, sc);
                    dst[2] = muse_nvfp4_unpack4_half(raw8.y, sc);
                    dst[3] = muse_nvfp4_unpack4_half(raw8.y >> 16u, sc);
                }
            } else {
                addr_reg[p] = 0ul;
                dst[0] = half4(0.0h);
                dst[1] = half4(0.0h);
                dst[2] = half4(0.0h);
                dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (DEV_Q) {
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ_dev(
                static_cast<device half*>(const_cast<device void*>(a.q)) +
                    ulong(kvh) * ulong(a.q_stride_m) * 128ul,
                dextents<int32_t, 2>(kHd, a.q_stride_m));
            auto mQ = tQ_dev.slice(0, gr0);
            using DevQType = __tensor_ops_detail::__remove_addrspace_t<decltype(mQ)>;
            auto s_tile = opS.template get_destination_cooperative_tensor<DevQType, KType, float>();
            opS.run(mQ, tKV, s_tile);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            s_tile.store(tS);
        } else {
            tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(
                sQ, dextents<int32_t, 2>(kHd, Q_TILE));
            using TgQType = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ)>;
            auto s_tile = opS.template get_destination_cooperative_tensor<TgQType, KType, float>();
            opS.run(tQ, tKV, s_tile);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            s_tile.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint4 vf16_lo[(PREFETCH_V && FMT == 0) ? kChunks : 1];
        uint4 vf16_hi[(PREFETCH_V && FMT == 0) ? kChunks : 1];
        uint4 vq8_c[(PREFETCH_V && FMT == 1) ? kChunks : 1];
        half  vq8_s[(PREFETCH_V && FMT == 1) ? kChunks : 1];
        uint2 vnv_c[(PREFETCH_V && FMT == 2) ? kChunks : 1];
        uchar vnv_s[(PREFETCH_V && FMT == 2) ? kChunks : 1];
        if constexpr (PREFETCH_V) {
#pragma clang loop unroll(full)
            for (int p = 0; p < kChunks; ++p) {
                const int it = p * 128 + int(tid);
                const int c = it >> 3;
                const int g = it & 7;
                if constexpr (FMT == 0) {
                    if (c < nc) {
                        device const half* vf = static_cast<device const half*>(vp_raw) + addr_reg[p];
                        vf16_lo[p] = *reinterpret_cast<device const uint4*>(vf);
                        vf16_hi[p] = *reinterpret_cast<device const uint4*>(vf + 8ul);
                    } else {
                        vf16_lo[p] = uint4(0u);
                        vf16_hi[p] = uint4(0u);
                    }
                } else if constexpr (FMT == 1) {
                    if (c < nc) {
                        const ulong at = addr_reg[p];
                        vq8_c[p] = *reinterpret_cast<device const uint4*>(static_cast<device const char*>(vp_raw) + at);
                        vq8_s[p] = static_cast<device const half*>(vsp_raw)[at >> 5];
                    } else {
                        vq8_c[p] = uint4(0u);
                        vq8_s[p] = half(0.0h);
                    }
                } else {
                    if (c < nc) {
                        const ulong hb = addr_reg[p];
                        device const uchar* vnv = static_cast<device const uchar*>(vp_raw);
                        vnv_c[p] = *reinterpret_cast<device const uint2*>(vnv + hb + ulong(g << 3));
                        vnv_s[p] = vnv[hb + 64ul + ulong(g)];
                    } else {
                        vnv_c[p] = uint2(0u);
                        vnv_s[p] = uchar(0u);
                    }
                }
            }
        }

        muse_mpp_softmax_step<Q_TILE, K_TILE>(sS, sP, s_fac, sg_changed, m_run, l_run,
                                              n_q, k_sub, nc, 0L, pfx_len - 1L, full_block, tid, sg, lane);

        if constexpr (ALIAS_S) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c = it >> 3;
            const int g = it & 7;
            const int d = g << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                if constexpr (FMT == 0) {
                    if constexpr (PREFETCH_V) {
                        reinterpret_cast<threadgroup uint4*>(dst)[0] = vf16_lo[p];
                        reinterpret_cast<threadgroup uint4*>(dst)[1] = vf16_hi[p];
                    } else {
                        device const half* vf = static_cast<device const half*>(vp_raw) + addr_reg[p];
                        reinterpret_cast<threadgroup uint4*>(dst)[0] = *reinterpret_cast<device const uint4*>(vf);
                        reinterpret_cast<threadgroup uint4*>(dst)[1] = *reinterpret_cast<device const uint4*>(vf + 8ul);
                    }
                } else if constexpr (FMT == 1) {
                    uint4 raw16;
                    half hsc;
                    if constexpr (PREFETCH_V) {
                        raw16 = vq8_c[p];
                        hsc   = vq8_s[p];
                    } else {
                        const ulong at = addr_reg[p];
                        raw16 = *reinterpret_cast<device const uint4*>(static_cast<device const char*>(vp_raw) + at);
                        hsc   = static_cast<device const half*>(vsp_raw)[at >> 5];
                    }
                    dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
                    dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
                    dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
                    dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
                } else {
                    uint2 raw8;
                    uchar sc_u8;
                    if constexpr (PREFETCH_V) {
                        raw8  = vnv_c[p];
                        sc_u8 = vnv_s[p];
                    } else {
                        const ulong hb = addr_reg[p];
                        device const uchar* vnv = static_cast<device const uchar*>(vp_raw);
                        raw8  = *reinterpret_cast<device const uint2*>(vnv + hb + ulong(g << 3));
                        sc_u8 = vnv[hb + 64ul + ulong(g)];
                    }
                    const half sc = muse_nvfp4_ue4m3_to_half(sc_u8);
                    dst[0] = muse_nvfp4_unpack4_half(raw8.x, sc);
                    dst[1] = muse_nvfp4_unpack4_half(raw8.x >> 16u, sc);
                    dst[2] = muse_nvfp4_unpack4_half(raw8.y, sc);
                    dst[3] = muse_nvfp4_unpack4_half(raw8.y >> 16u, sc);
                }
            } else {
                dst[0] = half4(0.0h);
                dst[1] = half4(0.0h);
                dst[2] = half4(0.0h);
                dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_sub > k_begin && ((sg_changed[0] | sg_changed[1] | sg_changed[2] | sg_changed[3]) != 0u)) {
            for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
                if (tot.is_valid_element(i)) {
                    tot[i] *= s_fac[tot.get_multidimensional_index(i)[1]];
                }
            }
        }
        opO.run(tP, tKV, tot);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (j == 0 && qi < n_q) {
        const int gr = gr0 + qi;
        const int g = gr / gqa;
        const int q_g = gr - g * gqa;
        const int part_row = a.group_part_rows[g];
        const int q_head = kvh * gqa + q_g;
        const ulong slot =
            (ulong(part_row) * ulong(a.n_head) + ulong(q_head)) * ulong(a.part_stride) + ulong(split_id);
        part_m[slot] = (l_run > 0.0f) ? m_run : -INFINITY;
        part_l[slot] = l_run;
    }
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) {
            const auto ix = tot.get_multidimensional_index(i);
            const int rr = int(ix[1]);
            if (rr < n_q) {
                const int gr = gr0 + rr;
                const int g = gr / gqa;
                const int q_g = gr - g * gqa;
                const int part_row = a.group_part_rows[g];
                const int q_head = kvh * gqa + q_g;
                const ulong slot =
                    (ulong(part_row) * ulong(a.n_head) + ulong(q_head)) * ulong(a.part_stride) + ulong(split_id);
                part_o[slot * 128ul + ulong(ix[0])] = tot[i];
            }
        }
    }
}

// =================================================================================================
// Kernel 4: Batched Split-K Join (0-TGSM, 0-barrier, float4-coalesced base-2 LSE reduction).
// Grid: {n_head, chunk_rows, 1}, Threads: 32 (1 SIMD group).
// =================================================================================================
kernel void muse_batch_attn_join(constant MuseJoinArgs& a [[buffer(0)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    const int h = int(tg.x);
    const int r = int(tg.y);
    if (h >= a.n_head || r >= a.chunk_rows) return;
    const int n_splits = a.row_n_splits[r];
    if (n_splits <= 0) return;

    const ulong q_part = ulong(r) * ulong(a.n_head) + ulong(h);
    const ulong base = q_part * ulong(a.part_stride);
    const int out_row = a.row_out_idx[r];
    const ulong q_out = ulong(out_row) * ulong(a.n_head) + ulong(h);

    device const float* pm = static_cast<device const float*>(a.part_m) + base;
    device const float* pl = static_cast<device const float*>(a.part_l) + base;
    device const float4* po4 = reinterpret_cast<device const float4*>(
        static_cast<device const float*>(a.part_o) + base * 128ul);
    device float4* out4 = reinterpret_cast<device float4*>(
        static_cast<device float*>(a.out) + q_out * 128ul);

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

// ---- Kernel template instantiations ----
template [[host_name("muse_batch_kv_store_f16")]]
kernel decltype(muse_batch_kv_store_kernel<0>) muse_batch_kv_store_kernel<0>;
template [[host_name("muse_batch_kv_store_q8")]]
kernel decltype(muse_batch_kv_store_kernel<1>) muse_batch_kv_store_kernel<1>;
template [[host_name("muse_batch_kv_store_nvfp4")]]
kernel decltype(muse_batch_kv_store_kernel<2>) muse_batch_kv_store_kernel<2>;

template [[host_name("muse_batch_attn_f16_q16_k32")]]
kernel decltype(muse_batch_attn_tgq<0, 16, 32, false, true>)  muse_batch_attn_tgq<0, 16, 32, false, true>;
template [[host_name("muse_batch_attn_f16_q32_k32")]]
kernel decltype(muse_batch_attn_tgq<0, 32, 32, false, true>)  muse_batch_attn_tgq<0, 32, 32, false, true>;
template [[host_name("muse_batch_attn_f16_q64_k32")]]
kernel decltype(muse_batch_attn_tgq<0, 64, 32, true,  true>)  muse_batch_attn_tgq<0, 64, 32, true,  true>;

template [[host_name("muse_batch_attn_q8_q16_k32")]]
kernel decltype(muse_batch_attn_tgq<1, 16, 32, false, true>)  muse_batch_attn_tgq<1, 16, 32, false, true>;
template [[host_name("muse_batch_attn_q8_q32_k32")]]
kernel decltype(muse_batch_attn_tgq<1, 32, 32, false, true>)  muse_batch_attn_tgq<1, 32, 32, false, true>;
template [[host_name("muse_batch_attn_q8_q64_k32")]]
kernel decltype(muse_batch_attn_tgq<1, 64, 32, true,  true>)  muse_batch_attn_tgq<1, 64, 32, true,  true>;
template [[host_name("muse_batch_attn_q8_q32_k64_devq")]]
kernel decltype(muse_batch_attn_q8_devq<32, 64, true>)        muse_batch_attn_q8_devq<32, 64, true>;

template [[host_name("muse_batch_attn_nvfp4_q16_k32")]]
kernel decltype(muse_batch_attn_tgq<2, 16, 32, false, true>)  muse_batch_attn_tgq<2, 16, 32, false, true>;
template [[host_name("muse_batch_attn_nvfp4_q32_k32")]]
kernel decltype(muse_batch_attn_tgq<2, 32, 32, false, true>)  muse_batch_attn_tgq<2, 32, 32, false, true>;
template [[host_name("muse_batch_attn_nvfp4_q64_k32")]]
kernel decltype(muse_batch_attn_tgq<2, 64, 32, true,  true>)  muse_batch_attn_tgq<2, 64, 32, true,  true>;

template [[host_name("muse_cow_pfx_f16_q16_k32")]]
kernel decltype(muse_cow_pfx_kernel<0, 16, 32, false, true>)  muse_cow_pfx_kernel<0, 16, 32, false, true>;
template [[host_name("muse_cow_pfx_f16_q32_k32")]]
kernel decltype(muse_cow_pfx_kernel<0, 32, 32, false, true>)  muse_cow_pfx_kernel<0, 32, 32, false, true>;
template [[host_name("muse_cow_pfx_f16_q64_k64_devq")]]
kernel decltype(muse_cow_pfx_kernel<0, 64, 64, true,  false>) muse_cow_pfx_kernel<0, 64, 64, true,  false>;

template [[host_name("muse_cow_pfx_q8_q16_k32")]]
kernel decltype(muse_cow_pfx_kernel<1, 16, 32, false, true>)  muse_cow_pfx_kernel<1, 16, 32, false, true>;
template [[host_name("muse_cow_pfx_q8_q32_k32")]]
kernel decltype(muse_cow_pfx_kernel<1, 32, 32, false, true>)  muse_cow_pfx_kernel<1, 32, 32, false, true>;
template [[host_name("muse_cow_pfx_q8_q64_k64_devq")]]
kernel decltype(muse_cow_pfx_kernel<1, 64, 64, true,  false>) muse_cow_pfx_kernel<1, 64, 64, true,  false>;
template [[host_name("muse_cow_pfx_q8_q64_k64_devq_pv")]]
kernel decltype(muse_cow_pfx_kernel<1, 64, 64, true,  true>)  muse_cow_pfx_kernel<1, 64, 64, true,  true>;

template [[host_name("muse_cow_pfx_nvfp4_q16_k32")]]
kernel decltype(muse_cow_pfx_kernel<2, 16, 32, false, true>)  muse_cow_pfx_kernel<2, 16, 32, false, true>;
template [[host_name("muse_cow_pfx_nvfp4_q32_k32")]]
kernel decltype(muse_cow_pfx_kernel<2, 32, 32, false, true>)  muse_cow_pfx_kernel<2, 32, 32, false, true>;
template [[host_name("muse_cow_pfx_nvfp4_q64_k32_devq")]]
kernel decltype(muse_cow_pfx_kernel<2, 64, 32, true,  true>)  muse_cow_pfx_kernel<2, 64, 32, true,  true>;
)MSL";

}  // namespace strata::poly::metal_detail
