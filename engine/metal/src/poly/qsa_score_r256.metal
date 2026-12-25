// metal/src/poly/qsa_score_r256.metal - Single-dispatch R <= 256 QSA non-attend batch kernels:
//   1. Shared-prefix & per-segment suffix MPP scoring (POLY_QSA_SCORE_R256_MPP)
//   2. General multi-sequence SIMT scoring (optional skip_pfx)
//   3. Single-dispatch R <= 256 exact radix top-K (small_4, small_8, small_16, coalesced s_win output)
//   4. Single-dispatch R <= 256 KV store (NVFP4-G16, Q8_0, FP16 with CoW suffix offsets)
//   5. Single-dispatch R <= 256 indexer raw store + block pool (FP16 and FP32 idx_pool)
// Always compiled with fast_math = false (MTL::MathModeSafe) for exact -INFINITY / NaN / NVFP4 / RoPE parity.

#ifndef POLY_QSA_SCORE_R256_MPP

#include <metal_stdlib>
using namespace metal;

constant float kR256HalfMax = 65504.0f;
constant int   kR256IdxRawRing = 128;

inline void r256_store_pool_val(device float* dst, uint idx, float v) {
    dst[idx] = v;
}
inline void r256_store_pool_val(device half* dst, uint idx, float v) {
    dst[idx] = half(clamp(v, -kR256HalfMax, kR256HalfMax));
}
inline float4 r256_load_pool_f4(device const float* p, uint off) {
    return *reinterpret_cast<device const float4*>(p + off);
}
inline float4 r256_load_pool_f4(device const half* p, uint off) {
    return float4(*reinterpret_cast<device const half4*>(p + off));
}

// ---- 1. General Multi-Sequence QSA Score (R <= 256, device descriptor array) ----

struct QsaScoreSeqsR256RowDesc {
    device const void* pool;
    device const void* pfx_pool;
    int pfx_blocks;
    int max_blocks;
};
static_assert(sizeof(QsaScoreSeqsR256RowDesc) == 24, "QsaScoreSeqsR256RowDesc size mismatch");

struct QsaScoreSeqsR256Args {
    device const void* idx_q;
    device void* score;
    device const void* at;
    device const void* descs;
    int score_stride;
    int max_blocks;
    int idx_heads;
    int idx_dim;
    int idx_block;
    int rows;
    int bpw;
    int skip_pfx;
};
static_assert(sizeof(QsaScoreSeqsR256Args) == 64, "QsaScoreSeqsR256Args size mismatch");

template <typename PoolT>
kernel void q4_qsa_score_seqs_r256_tmpl(constant QsaScoreSeqsR256Args& a [[buffer(0)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sQ[16 * 128];
    const int t = int(group.y);
    if (t >= a.rows) return;

    const int score_stride = a.score_stride;
    const int max_blocks = a.max_blocks;
    const int idx_heads = a.idx_heads;
    const int idx_dim = a.idx_dim;
    const int idx_block = a.idx_block;
    const int bpw = (a.bpw > 0) ? a.bpw : 1;

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const int b_base = int(group.x) * (8 * bpw) + int(warp);

    device const long* at = static_cast<device const long*>(a.at);
    device float* score = static_cast<device float*>(a.score);
    device const QsaScoreSeqsR256RowDesc* descs = static_cast<device const QsaScoreSeqsR256RowDesc*>(a.descs);
    const QsaScoreSeqsR256RowDesc desc = descs[t];

    const long p = at[2 * t];
    const long nv_raw = (p + 1l) / long(idx_block);
    const int mb_row = desc.max_blocks;
    const long nv = max(0l, (mb_row >= 0) ? min(nv_raw, long(mb_row)) : nv_raw);

    device const float* qt = static_cast<device const float*>(a.idx_q) + ulong(t) * ulong(idx_heads * idx_dim);
    const bool use_sq = (idx_dim == 128 && idx_heads <= 16);
    if (use_sq) {
        const int n4 = (idx_heads * 128) >> 2;
        for (int i4 = int(tid); i4 < n4; i4 += 256) {
            *reinterpret_cast<threadgroup float4*>(sQ + i4 * 4) =
                *reinterpret_cast<device const float4*>(qt + ulong(i4) * 4ul);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_sqrt_d = rsqrt(float(idx_dim));
    device const PoolT* k_pool = static_cast<device const PoolT*>(desc.pool);
    device const PoolT* pfx_k_pool = static_cast<device const PoolT*>(desc.pfx_pool);
    const int pfx_b = desc.pfx_blocks;
    const int base_off = (a.skip_pfx != 0 && pfx_b > 0) ? pfx_b : 0;

    for (int bk = 0; bk < bpw; ++bk) {
        const int b = base_off + b_base + bk * 8;
        if (b >= max_blocks) return;
        if (long(b) >= nv) {
            if (lane == 0u) score[ulong(t) * ulong(score_stride) + ulong(b)] = -INFINITY;
            continue;
        }
        const bool in_pfx = (pfx_b > 0 && b < pfx_b);
        device const PoolT* src_pool = in_pfx ? pfx_k_pool : k_pool;
        if (!src_pool) {
            if (lane == 0u) score[ulong(t) * ulong(score_stride) + ulong(b)] = -INFINITY;
            continue;
        }
        device const PoolT* kb = in_pfx
            ? (src_pool + ulong(b) * ulong(idx_dim))
            : (src_pool + ulong(b - pfx_b) * ulong(idx_dim));
        float total = 0.0f;
        if (use_sq) {
            const float4 k4 = r256_load_pool_f4(kb, lane * 4u);
            for (int h = 0; h < idx_heads; ++h) {
                const float4 q4 = *reinterpret_cast<threadgroup const float4*>(sQ + h * 128 + int(lane * 4u));
                const float d = simd_sum(dot(k4, q4));
                total += (d > 0.0f ? d : 0.0f);
            }
        } else if (idx_dim == 128) {
            const float4 k4 = r256_load_pool_f4(kb, lane * 4u);
            for (int h = 0; h < idx_heads; ++h) {
                const float4 q4 = *reinterpret_cast<device const float4*>(qt + ulong(h * 128) + lane * 4u);
                const float d = simd_sum(dot(k4, q4));
                total += (d > 0.0f ? d : 0.0f);
            }
        } else {
            for (int h = 0; h < idx_heads; ++h) {
                device const float* qh = qt + ulong(h * idx_dim);
                float d = 0.0f;
                for (int i = int(lane); i < idx_dim; i += 32) d = fma(qh[i], float(kb[i]), d);
                d = simd_sum(d);
                total += (d > 0.0f ? d : 0.0f);
            }
        }
        if (lane == 0u) score[ulong(t) * ulong(score_stride) + ulong(b)] = total * inv_sqrt_d;
    }
}
template [[host_name("q4_qsa_score_seqs_r256_f32")]]
kernel decltype(q4_qsa_score_seqs_r256_tmpl<float>) q4_qsa_score_seqs_r256_tmpl<float>;
template [[host_name("q4_qsa_score_seqs_r256_f16")]]
kernel decltype(q4_qsa_score_seqs_r256_tmpl<half>) q4_qsa_score_seqs_r256_tmpl<half>;

// ---- 2. Single-Dispatch R <= 256 Exact Radix Top-K (bit-identical tie-breaking + coalesced scatter) ----

struct QsaTopkR256Args {
    device const void* score;
    device void* sel_ids;
    device void* sel_count;
    device const void* at;
    int score_stride;
    int sel_cap;
    int top_blocks;
    int idx_block;
    int rows;
    int pad;
};
static_assert(sizeof(QsaTopkR256Args) == 56, "QsaTopkR256Args size mismatch");

inline uint r256_order_key_safe(float s) {
    const uint b = as_type<uint>(s);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0u;
    const uint b0 = ((b & 0x7fffffffu) == 0u) ? 0u : b;
    return (b0 & 0x80000000u) ? ~b0 : (b0 | 0x80000000u);
}

// Grid: {rows, 1, 1}, Threads: 256 (8 warps).
// Bit-identical to q4_qsa_topk_small_kernel (lowest block ID wins ties, ascending output order),
// with a dedicated MAX_PER=8 specialization for 4K-8K (nv <= 2048) and coalesced s_win[512] scatter.
template <int MAX_PER>
kernel void q4_qsa_topk_seqs_r256_small_tmpl(constant QsaTopkR256Args& a [[buffer(0)]],
                                             uint qi [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
    if (int(qi) >= a.rows) return;
    threadgroup atomic_uint hist[256];
    threadgroup int warp_tot[8];
    threadgroup int s_win[512];
    threadgroup int s_digit;
    threadgroup int s_above;

    const int score_stride = a.score_stride;
    const int sel_cap = a.sel_cap;
    const int top_blocks = a.top_blocks;
    const int idx_block = a.idx_block;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    device const float* score = static_cast<device const float*>(a.score);
    device int* sel_ids = static_cast<device int*>(a.sel_ids);
    device int* sel_count = static_cast<device int*>(a.sel_count);
    device const long* at = static_cast<device const long*>(a.at);

    const long p = at[2 * int(qi)];
    const int n_kv = int(p + 1l);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    device int* out = sel_ids + ulong(qi) * ulong(sel_cap);

    if (nv <= top_blocks) {
        if (tid == 0u) sel_count[qi] = n_kv;
        for (int j = int(tid); j < n_kv; j += 256) out[j] = j;
        return;
    }

    device const float* sc = score + ulong(qi) * ulong(score_stride);
    const int per = (nv + 255) / 256;
    const int b0 = int(tid) * per;
    const int b1 = (b0 + per < nv) ? (b0 + per) : nv;
    const bool cached = (per <= MAX_PER);

    uint k_reg[MAX_PER];
    if (cached) {
#pragma clang loop unroll(full)
        for (int r = 0; r < MAX_PER; ++r) {
            const int b = b0 + r;
            k_reg[r] = (b < b1) ? r256_order_key_safe(sc[b]) : 0u;
        }
    }

    uint prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint hi_mask = (shift == 24) ? 0u : (0xffffffffu << uint(shift + 8));
        if (cached) {
#pragma clang loop unroll(full)
            for (int r = 0; r < MAX_PER; ++r) {
                if (r >= per) break;
                const int b = b0 + r;
                const bool in_range = (b < b1);
                const uint k = in_range ? k_reg[r] : 0u;
                const bool valid = in_range && ((k & hi_mask) == prefix);
                const uint bin = valid ? ((k >> uint(shift)) & 255u) : 0xffffffffu;
                uint active = uint(static_cast<simd_vote::vote_t>(simd_ballot(valid)));
                while (active != 0u) {
                    const uint leader = ctz(active);
                    const uint target = simd_shuffle(bin, ushort(leader));
                    const uint match = uint(static_cast<simd_vote::vote_t>(simd_ballot(valid && (bin == target)))) & active;
                    if (lane == leader) {
                        atomic_fetch_add_explicit(&hist[target], popcount(match), memory_order_relaxed);
                    }
                    active &= ~match;
                }
            }
        } else {
            for (int r = 0; r < per; ++r) {
                const int b = b0 + r;
                const bool in_range = (b < b1);
                const uint k = in_range ? r256_order_key_safe(sc[b]) : 0u;
                const bool valid = in_range && ((k & hi_mask) == prefix);
                const uint bin = valid ? ((k >> uint(shift)) & 255u) : 0xffffffffu;
                uint active = uint(static_cast<simd_vote::vote_t>(simd_ballot(valid)));
                while (active != 0u) {
                    const uint leader = ctz(active);
                    const uint target = simd_shuffle(bin, ushort(leader));
                    const uint match = uint(static_cast<simd_vote::vote_t>(simd_ballot(valid && (bin == target)))) & active;
                    if (lane == leader) {
                        atomic_fetch_add_explicit(&hist[target], popcount(match), memory_order_relaxed);
                    }
                    active &= ~match;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int h = int(atomic_load_explicit(&hist[255u - tid], memory_order_relaxed));
        const int w_inc = simd_prefix_inclusive_sum(h);
        if (lane == 31u) warp_tot[warp] = w_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int w_off = 0;
        for (uint w = 0u; w < warp; ++w) w_off += warp_tot[w];
        const int cum_inc = above + w_off + w_inc;
        const int cum_exc = cum_inc - h;
        if (cum_exc < top_blocks && (cum_inc >= top_blocks || tid == 255u)) {
            s_digit = 255 - int(tid);
            s_above = cum_exc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= uint(s_digit) << uint(shift);
        above = s_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thr = prefix;
    const int eq_budget = top_blocks - above;
    int gt = 0, eq = 0;
    if (cached) {
#pragma clang loop unroll(full)
        for (int r = 0; r < MAX_PER; ++r) {
            const int b = b0 + r;
            if (b >= b1) break;
            const uint k = k_reg[r];
            if (k > thr) ++gt;
            else if (k == thr) ++eq;
        }
    } else {
        for (int b = b0; b < b1; ++b) {
            const uint k = r256_order_key_safe(sc[b]);
            if (k > thr) ++gt;
            else if (k == thr) ++eq;
        }
    }

    const int eq_w_exc = simd_prefix_exclusive_sum(eq);
    if (lane == 31u) warp_tot[warp] = eq_w_exc + eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int eq_prefix = eq_w_exc;
    for (uint w = 0u; w < warp; ++w) eq_prefix += warp_tot[w];
    const int my_eq = clamp(eq_budget - eq_prefix, 0, eq);
    const int sel_blocks = gt + my_eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sel_w_exc = simd_prefix_exclusive_sum(sel_blocks);
    if (lane == 31u) warp_tot[warp] = sel_w_exc + sel_blocks;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int sel_prefix = sel_w_exc;
    for (uint w = 0u; w < warp; ++w) sel_prefix += warp_tot[w];

    if (top_blocks <= 512) {
        int wp_blk = sel_prefix;
        int eq_left = my_eq;
        if (cached) {
#pragma clang loop unroll(full)
            for (int r = 0; r < MAX_PER; ++r) {
                const int b = b0 + r;
                if (b >= b1) break;
                const uint k = k_reg[r];
                if (k > thr) {
                    s_win[wp_blk++] = b;
                } else if (k == thr && eq_left > 0) {
                    --eq_left;
                    s_win[wp_blk++] = b;
                }
            }
        } else {
            for (int b = b0; b < b1; ++b) {
                const uint k = r256_order_key_safe(sc[b]);
                if (k > thr) {
                    s_win[wp_blk++] = b;
                } else if (k == thr && eq_left > 0) {
                    --eq_left;
                    s_win[wp_blk++] = b;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int total_full = top_blocks * idx_block;
        if (idx_block == 4) {
            for (int j = int(tid); j < total_full; j += 256) {
                out[j] = (s_win[j >> 2] << 2) | (j & 3);
            }
        } else {
            for (int j = int(tid); j < total_full; j += 256) {
                out[j] = s_win[j / idx_block] * idx_block + (j % idx_block);
            }
        }
    } else {
        int wpos = sel_prefix * idx_block;
        int eq_left = my_eq;
        if (cached) {
#pragma clang loop unroll(full)
            for (int r = 0; r < MAX_PER; ++r) {
                const int b = b0 + r;
                if (b >= b1) break;
                const uint k = k_reg[r];
                if (k > thr) {
                    for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
                } else if (k == thr && eq_left > 0) {
                    --eq_left;
                    for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
                }
            }
        } else {
            for (int b = b0; b < b1; ++b) {
                const uint k = r256_order_key_safe(sc[b]);
                if (k > thr) {
                    for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
                } else if (k == thr && eq_left > 0) {
                    --eq_left;
                    for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
                }
            }
        }
    }

    for (int t = int(tid); t < n_tail; t += 256) {
        out[top_blocks * idx_block + t] = nv * idx_block + t;
    }
    if (tid == 0u) sel_count[qi] = top_blocks * idx_block + n_tail;
}
template [[host_name("q4_qsa_topk_seqs_r256_small_4")]]
kernel decltype(q4_qsa_topk_seqs_r256_small_tmpl<4>) q4_qsa_topk_seqs_r256_small_tmpl<4>;
template [[host_name("q4_qsa_topk_seqs_r256_small_8")]]
kernel decltype(q4_qsa_topk_seqs_r256_small_tmpl<8>) q4_qsa_topk_seqs_r256_small_tmpl<8>;
template [[host_name("q4_qsa_topk_seqs_r256_small_16")]]
kernel decltype(q4_qsa_topk_seqs_r256_small_tmpl<16>) q4_qsa_topk_seqs_r256_small_tmpl<16>;

// ---- 3. Single-Dispatch R <= 256 Multi-Sequence KV Store (NVFP4-G16, Q8_0, FP16) ----

// Exact IEEE-754 float32 reciprocals 1.0f / kv_nvfp4_ue4m3_to_f32(c) (identical to qwen4.metal).
constant float kR256Nvfp4Ue4m3Inv[128] = {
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

inline uchar r256_nvfp4_f32_to_ue4m3(float x) {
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

inline uchar r256_nvfp4_f32_to_e2m1(float x) {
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

struct QsaKvStoreR256RowDesc {
    device void* k_data;
    device void* k_scales;
    device void* v_data;
    device void* v_scales;
    int pfx_len;
    int pad;
};
static_assert(sizeof(QsaKvStoreR256RowDesc) == 40, "QsaKvStoreR256RowDesc size mismatch");

struct QsaKvStoreR256Args {
    device const void* k;
    device const void* v;
    device const void* at;
    device const void* descs;
    int n_rows;
    int kv_elems;
    int n_kv;
    int head_dim;
    int is_q8;
    int pad;
};
static_assert(sizeof(QsaKvStoreR256Args) == 56, "QsaKvStoreR256Args size mismatch");

// Grid: {ceil(head_dim / threads) * n_kv, n_rows, 2} (z=0: K, z=1: V), Threads: multiple of 32 (256 at head_dim==256).
// Output bytes are 0-byte identical to q4_kv_store_seqs_nvfp4_kernel.
kernel void q4_kv_store_seqs_nvfp4_r256(constant QsaKvStoreR256Args& a [[buffer(0)]],
                                        uint3 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint3 tpg [[threads_per_threadgroup]]) {
    const int r = int(group.y);
    if (r >= a.n_rows) return;
    const int head_dim = a.head_dim;
    const int n_kv = a.n_kv;
    const uint blocks_per_head = (uint(head_dim) + tpg.x - 1u) / tpg.x;
    const int h = int(group.x / blocks_per_head);
    if (h >= n_kv) return;

    const long pos = static_cast<device const long*>(a.at)[2 * r];
    device const QsaKvStoreR256RowDesc* descs = static_cast<device const QsaKvStoreR256RowDesc*>(a.descs);
    const QsaKvStoreR256RowDesc desc = descs[r];
    const long pfx = (desc.pfx_len > 0) ? long(desc.pfx_len) : 0l;
    if (pos < pfx) return;

    const bool is_v = (group.z != 0u);
    device uchar* dst_base = static_cast<device uchar*>(is_v ? desc.v_data : desc.k_data);
    if (!dst_base) return;

    const uint blk = group.x % blocks_per_head;
    const uint d = blk * tpg.x + tid;

    device const float* src = static_cast<device const float*>(is_v ? a.v : a.k);
    const float x = (int(d) < head_dim)
                        ? src[(ulong(r) * ulong(n_kv) + ulong(h)) * ulong(head_dim) + ulong(d)]
                        : 0.0f;
    float amax = fmax(0.0f, fabs(x));
    amax = fmax(amax, simd_shuffle_xor(amax, 8u));
    amax = fmax(amax, simd_shuffle_xor(amax, 4u));
    amax = fmax(amax, simd_shuffle_xor(amax, 2u));
    amax = fmax(amax, simd_shuffle_xor(amax, 1u));

    const uchar sc = r256_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float inv = (sc >= 0x7Fu) ? 0.0f : kR256Nvfp4Ue4m3Inv[sc];
    const uchar q = r256_nvfp4_f32_to_e2m1(x * inv);
    const uchar q_hi = uchar(simd_shuffle_xor(uint(q), 1u));

    if (int(d) < head_dim) {
        const ulong phys_row = ulong(pos - pfx);
        const ulong packed_bytes = ulong(head_dim >> 1);
        const ulong head_bytes = packed_bytes + ulong(head_dim >> 4);
        device uchar* dst = dst_base + (phys_row * ulong(n_kv) + ulong(h)) * head_bytes;
        if ((d & 1u) == 0u) dst[d >> 1u] = uchar(q | (q_hi << 4u));
        if ((d & 15u) == 0u) dst[packed_bytes + ulong(d >> 4u)] = sc;
    }
}

// Grid: {ceil(kv_elems / threads), n_rows, 2}, Threads: multiple of 32 (256 when kv_elems >= 256).
// Output bytes are 0-byte identical to q4_kv_store_seqs_kernel.
kernel void q4_kv_store_seqs_q8_f16_r256(constant QsaKvStoreR256Args& a [[buffer(0)]],
                                         uint3 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint3 tpg [[threads_per_threadgroup]]) {
    const int r = int(group.y);
    if (r >= a.n_rows) return;
    const uint col = group.x * tpg.x + tid;
    if (int(col) >= a.kv_elems) return;

    const bool is_v = (group.z != 0u);
    device const QsaKvStoreR256RowDesc* descs = static_cast<device const QsaKvStoreR256RowDesc*>(a.descs);
    const QsaKvStoreR256RowDesc desc = descs[r];
    long pos = static_cast<device const long*>(a.at)[2 * r];
    if (a.is_q8 && desc.pfx_len > 0) {
        if (pos < long(desc.pfx_len)) return;
        pos -= long(desc.pfx_len);
    }

    device const float* src = static_cast<device const float*>(is_v ? a.v : a.k);
    const float x = src[ulong(r) * ulong(a.kv_elems) + ulong(col)];
    const ulong j = ulong(pos) * ulong(a.kv_elems) + ulong(col);
    if (a.is_q8) {
        const float d = simd_max(abs(x)) / 127.0f;
        device char* codes = static_cast<device char*>(is_v ? desc.v_data : desc.k_data);
        device half* scales = static_cast<device half*>(is_v ? desc.v_scales : desc.k_scales);
        if (!codes || !scales) return;
        codes[j] = char(d != 0.0f ? round(x / d) : 0.0f);
        if ((tid & 31u) == 0u) scales[j >> 5] = half(d);
    } else {
        device half* dst = static_cast<device half*>(is_v ? desc.v_data : desc.k_data);
        if (!dst) return;
        dst[j] = half(x);
    }
}

// ---- 4. Single-Dispatch R <= 256 Indexer Raw Store + Block Pool (race-free for per-seq m <= kR256IdxRawRing - idx_block) ----

struct QsaIdxStoreR256RowDesc {
    device void* raw_ring;
    device void* pool;
    int pfx_blocks;
    int seq_first;
};
static_assert(sizeof(QsaIdxStoreR256RowDesc) == 24, "QsaIdxStoreR256RowDesc size mismatch");

struct QsaIdxStoreR256Args {
    device const void* idx_kraw;
    device const void* w_k_norm;
    device const void* at;
    device const void* descs;
    int idx_dim;
    int idx_block;
    int n_rot;
    int sections;
    int rows;
    int pad0;
    float theta_scale;
    float eps;
};
static_assert(sizeof(QsaIdxStoreR256Args) == 64, "QsaIdxStoreR256Args size mismatch");

template <typename PoolT>
inline void r256_pool_and_rope_block(
        device const float* raw_cur, device const float* raw_ring,
        device const float* w_k_norm, device PoolT* dst_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long p_end, long p0, long turn_first,
        float eps, uint d, threadgroup float* s_vec, threadgroup float* s_part) {
    (void) sections;
    float sum = 0.0f;
    for (int k = 0; k < idx_block; ++k) {
        const long pk = p_end - long(idx_block - 1 - k);
        device const float* src = (pk >= p0)
            ? (raw_cur + ulong(pk - p0) * ulong(idx_dim))
            : (raw_ring + ulong(pk & (kR256IdxRawRing - 1)) * ulong(idx_dim));
        sum += src[d];
    }
    const float m = sum * (1.0f / float(idx_block));
    const float ss = simd_sum(m * m);
    const uint lane = d & 31u;
    const uint warp = d >> 5u;
    if (lane == 0u) s_part[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_warps = uint(idx_dim) >> 5u;
    float total_ss = 0.0f;
    for (uint w = 0u; w < n_warps; ++w) total_ss += s_part[w];
    const float inv = rsqrt(total_ss / float(idx_dim) + eps);
    s_vec[d] = m * inv * w_k_norm[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_rot = uint(n_rot) >> 1u;
    if (d < half_rot) {
        const float rp = float(turn_first);
        const float theta = rp * pow(theta_scale, float(d));
        const float c = precise::cos(theta);
        const float s = precise::sin(theta);
        const float x0 = s_vec[d];
        const float x1 = s_vec[d + half_rot];
        r256_store_pool_val(dst_pool, d, x0 * c - x1 * s);
        r256_store_pool_val(dst_pool, d + half_rot, x0 * s + x1 * c);
    } else if (int(d) >= n_rot) {
        r256_store_pool_val(dst_pool, d, s_vec[d]);
    }
}

template <typename PoolT>
kernel void q4_idx_store_pool_seqs_r256_tmpl(constant QsaIdxStoreR256Args& a [[buffer(0)]],
                                             uint t [[threadgroup_position_in_grid]],
                                             uint d [[thread_index_in_threadgroup]]) {
    if (int(t) >= a.rows) return;
    threadgroup float s_vec[256];
    threadgroup float s_part[8];
    const int idx_dim = a.idx_dim;
    const int idx_block = a.idx_block;
    const int n_rot = a.n_rot;
    const int sections = a.sections;
    const float theta_scale = a.theta_scale;
    const float eps = a.eps;

    device const float* idx_kraw = static_cast<device const float*>(a.idx_kraw);
    device const float* w_k_norm = static_cast<device const float*>(a.w_k_norm);
    device const long* at = static_cast<device const long*>(a.at);
    device const QsaIdxStoreR256RowDesc* descs = static_cast<device const QsaIdxStoreR256RowDesc*>(a.descs);
    const QsaIdxStoreR256RowDesc desc = descs[t];

    device float* ring_r = static_cast<device float*>(desc.raw_ring);
    device PoolT* pool_r = static_cast<device PoolT*>(desc.pool);

    const int rf = desc.seq_first;
    const long p0 = at[2 * rf];
    const long p = at[2 * int(t)];
    const long trn = at[2 * int(t) + 1];
    const long pfx_b = long(desc.pfx_blocks);
    if (pfx_b > 0 && p < pfx_b * long(idx_block)) return;

    if (p % long(idx_block) == long(idx_block - 1) && pool_r) {
        const long b = p / long(idx_block);
        const long turn_first = trn - long(idx_block - 1);
        device const float* kraw_seq = idx_kraw + ulong(rf) * ulong(idx_dim);
        r256_pool_and_rope_block(kraw_seq, ring_r, w_k_norm, pool_r + ulong(b - pfx_b) * ulong(idx_dim),
                                 idx_dim, idx_block, n_rot, theta_scale, sections,
                                 p, p0, turn_first, eps, d, s_vec, s_part);
    }
    ring_r[ulong(p & (kR256IdxRawRing - 1)) * ulong(idx_dim) + d] = idx_kraw[ulong(t) * ulong(idx_dim) + d];
}
template [[host_name("q4_idx_store_pool_seqs_r256_f32")]]
kernel decltype(q4_idx_store_pool_seqs_r256_tmpl<float>) q4_idx_store_pool_seqs_r256_tmpl<float>;
template [[host_name("q4_idx_store_pool_seqs_r256_f16")]]
kernel decltype(q4_idx_store_pool_seqs_r256_tmpl<half>) q4_idx_store_pool_seqs_r256_tmpl<half>;

#else  // POLY_QSA_SCORE_R256_MPP

constant float kR256MppHalfMax = 65504.0f;

struct QsaScoreR256SegDesc {
    device void* sfx_pool;
    int first;
    int rows;
};
static_assert(sizeof(QsaScoreR256SegDesc) == 16, "QsaScoreR256SegDesc size mismatch");

struct QsaScoreSharedPfxR256Slot {
    int row_max_blocks[256];
    QsaScoreR256SegDesc segs[256];
    ushort row_map[256];
};
static_assert(sizeof(QsaScoreSharedPfxR256Slot) == 5632, "QsaScoreSharedPfxR256Slot size mismatch");

struct QsaScoreSharedPfxR256Args {
    device const void* idx_q;
    device void*       pfx_idx_pool;
    device void*       score;
    device const void* at;
    device const void* slot;
    int score_stride;
    int max_blocks;
    int pfx_blocks;
    int eff_pfx_blocks;
    int idx_heads;
    int idx_block;
    int n_segs;
    int total_rows;
    int has_row_map;
    int pad;
};
static_assert(sizeof(QsaScoreSharedPfxR256Args) == 80, "QsaScoreSharedPfxR256Args size mismatch");

// Stage 1: Single-dispatch R <= 256 Shared-Prefix QSA Score over columns [0, eff_pfx_blocks).
// Grid: {ceil(eff_pfx_blocks / 64), ceil(total_rows / TM), 1}, Threads: 128 (SG = 4).
template <int TM, bool F16_IDX, bool DEV_K>
kernel void q4_qsa_score_shared_pfx_r256_kernel(constant QsaScoreSharedPfxR256Args& a [[buffer(0)]],
                                                uint2 group [[threadgroup_position_in_grid]],
                                                ushort tid [[thread_index_in_threadgroup]]) {
    static_assert(!DEV_K || F16_IDX, "DEV_K requires F16_IDX");
    constexpr int TN  = 64;
    constexpr int SG  = 4;
    constexpr int NTH = SG * 32;

    alignas(16) threadgroup half sK[DEV_K ? 1 : (TN * 128)];
    alignas(16) threadgroup half sQ[TM * 128];
    threadgroup long s_nv[TM];

    const int score_stride   = a.score_stride;
    const int eff_pfx_blocks = a.eff_pfx_blocks;
    const int idx_heads      = a.idx_heads;
    const int idx_block      = a.idx_block;
    const int total_rows     = a.total_rows;

    const int b0 = int(group.x) * TN;
    const int t0 = int(group.y) * TM;
    if (b0 >= eff_pfx_blocks || t0 >= total_rows) return;
    const bool has_rm = (a.has_row_map != 0);

    device const long* at = static_cast<device const long*>(a.at);
    device const QsaScoreSharedPfxR256Slot* slot = static_cast<device const QsaScoreSharedPfxR256Slot*>(a.slot);

    if (tid < ushort(TM)) {
        const int t = t0 + int(tid);
        long my_nv = 0l;
        if (t < total_rows) {
            const int dst = has_rm ? int(slot->row_map[t]) : t;
            const long p = at[2 * dst];
            const long nv_raw = (p + 1l) / long(idx_block);
            const int mb_row = slot->row_max_blocks[t];
            my_nv = max(0l, (mb_row >= 0) ? min(nv_raw, long(mb_row)) : nv_raw);
        }
        s_nv[tid] = my_nv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    long nv_max = s_nv[0];
#pragma clang loop unroll(full)
    for (int r = 1; r < TM; ++r) nv_max = max(nv_max, s_nv[r]);

    device float* score = static_cast<device float*>(a.score);
    if (long(b0) >= nv_max) {
        const int r_lim = min(TM, total_rows - t0);
        if (!has_rm && b0 + TN <= eff_pfx_blocks && (score_stride & 3) == 0 && (ulong(score) & 15ul) == 0ul) {
            const int total_v4 = r_lim << 4;
            const float4 neg_inf4 = float4(-INFINITY);
            for (int v = int(tid); v < total_v4; v += NTH) {
                const int r  = v >> 4;
                const int c4 = v & 15;
                *reinterpret_cast<device float4*>(
                    score + ulong(t0 + r) * ulong(score_stride) + ulong(b0) + ulong(c4 << 2)) = neg_inf4;
            }
        } else {
            const int c_lim = min(TN, eff_pfx_blocks - b0);
            const int total = r_lim << 6;
            for (int idx = int(tid); idx < total; idx += NTH) {
                const int r = idx >> 6;
                const int c = idx & 63;
                if (c < c_lim) {
                    const int t = t0 + r;
                    const int dst = has_rm ? int(slot->row_map[t]) : t;
                    score[ulong(dst) * ulong(score_stride) + ulong(b0 + c)] = -INFINITY;
                }
            }
        }
        return;
    }

    device const float* q_ptr = static_cast<device const float*>(a.idx_q);
    constexpr auto desc = matmul2d_descriptor(TM, TN, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(sQ, dextents<int32_t, 2>(128, TM));
    const ulong q_row_stride = ulong(idx_heads) * 128ul;
    const float inv_sqrt_d = rsqrt(128.0f);

    if constexpr (DEV_K) {
        device half* pfx_k_pool_h = static_cast<device half*>(a.pfx_idx_pool);
        const int nv_eff = int(min(long(eff_pfx_blocks), nv_max));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tK_all(
            pfx_k_pool_h, dextents<int32_t, 2>(128, nv_eff));
        auto tK = tK_all.slice(0, b0);
        auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        auto cTot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) cTot[i] = 0.0f;
        }
        for (int h = 0; h < idx_heads; ++h) {
            for (int idx4 = int(tid); idx4 < TM * 32; idx4 += NTH) {
                const int t_loc = idx4 >> 5;
                const int d4    = idx4 & 31;
                const int t     = t0 + t_loc;
                half4 qh = half4(0.0h);
                if (t < total_rows) {
                    const int dst = has_rm ? int(slot->row_map[t]) : t;
                    const float4 qv = *reinterpret_cast<device const float4*>(
                        q_ptr + ulong(dst) * q_row_stride + ulong(h) * 128ul + ulong(d4 * 4));
                    qh = half4(clamp(qv, float4(-kR256MppHalfMax), float4(kR256MppHalfMax)));
                }
                *reinterpret_cast<threadgroup half4*>(sQ + idx4 * 4) = qh;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tQ, tK, cDot);
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cDot.get_capacity(); ++i) {
                if (cDot.is_valid_element(i)) {
                    const float d = cDot[i];
                    if (d > 0.0f) cTot[i] += d;
                }
            }
            if (h + 1 < idx_heads) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) {
                const auto ids   = cTot.get_multidimensional_index(i);
                const int  b     = b0 + int(ids[0]);
                const int  t_loc = int(ids[1]);
                const int  t     = t0 + t_loc;
                if (t < total_rows && b < eff_pfx_blocks) {
                    const int dst = has_rm ? int(slot->row_map[t]) : t;
                    const bool masked = (long(b) >= s_nv[t_loc]);
                    score[ulong(dst) * ulong(score_stride) + ulong(b)] =
                        masked ? -INFINITY : (cTot[i] * inv_sqrt_d);
                }
            }
        }
    } else {
        device const float* pfx_k_pool_f = static_cast<device const float*>(a.pfx_idx_pool);
        device const half*  pfx_k_pool_h = static_cast<device const half*>(a.pfx_idx_pool);
        for (int idx4 = int(tid); idx4 < TN * 32; idx4 += NTH) {
            const int b_loc = idx4 >> 5;
            const int d4    = idx4 & 31;
            const int b     = b0 + b_loc;
            half4 kh = half4(0.0h);
            if (b < eff_pfx_blocks && long(b) < nv_max) {
                if constexpr (F16_IDX) {
                    kh = *reinterpret_cast<device const half4*>(pfx_k_pool_h + ulong(b) * 128ul + ulong(d4 * 4));
                } else {
                    const float4 kv = *reinterpret_cast<device const float4*>(
                        pfx_k_pool_f + ulong(b) * 128ul + ulong(d4 * 4));
                    kh = half4(clamp(kv, float4(-kR256MppHalfMax), float4(kR256MppHalfMax)));
                }
            }
            *reinterpret_cast<threadgroup half4*>(sK + idx4 * 4) = kh;
        }
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(sK, dextents<int32_t, 2>(128, TN));
        auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        auto cTot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) cTot[i] = 0.0f;
        }
        for (int h = 0; h < idx_heads; ++h) {
            for (int idx4 = int(tid); idx4 < TM * 32; idx4 += NTH) {
                const int t_loc = idx4 >> 5;
                const int d4    = idx4 & 31;
                const int t     = t0 + t_loc;
                half4 qh = half4(0.0h);
                if (t < total_rows) {
                    const int dst = has_rm ? int(slot->row_map[t]) : t;
                    const float4 qv = *reinterpret_cast<device const float4*>(
                        q_ptr + ulong(dst) * q_row_stride + ulong(h) * 128ul + ulong(d4 * 4));
                    qh = half4(clamp(qv, float4(-kR256MppHalfMax), float4(kR256MppHalfMax)));
                }
                *reinterpret_cast<threadgroup half4*>(sQ + idx4 * 4) = qh;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tQ, tK, cDot);
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cDot.get_capacity(); ++i) {
                if (cDot.is_valid_element(i)) {
                    const float d = cDot[i];
                    if (d > 0.0f) cTot[i] += d;
                }
            }
            if (h + 1 < idx_heads) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) {
                const auto ids   = cTot.get_multidimensional_index(i);
                const int  b     = b0 + int(ids[0]);
                const int  t_loc = int(ids[1]);
                const int  t     = t0 + t_loc;
                if (t < total_rows && b < eff_pfx_blocks) {
                    const int dst = has_rm ? int(slot->row_map[t]) : t;
                    const bool masked = (long(b) >= s_nv[t_loc]);
                    score[ulong(dst) * ulong(score_stride) + ulong(b)] =
                        masked ? -INFINITY : (cTot[i] * inv_sqrt_d);
                }
            }
        }
    }
}

template [[host_name("q4_qsa_score_shared_pfx_r256_16x64_f32")]]
kernel decltype(q4_qsa_score_shared_pfx_r256_kernel<16, false, false>) q4_qsa_score_shared_pfx_r256_kernel<16, false, false>;
template [[host_name("q4_qsa_score_shared_pfx_r256_16x64_f16")]]
kernel decltype(q4_qsa_score_shared_pfx_r256_kernel<16, true, false>) q4_qsa_score_shared_pfx_r256_kernel<16, true, false>;
template [[host_name("q4_qsa_score_shared_pfx_r256_16x64_f16_devk")]]
kernel decltype(q4_qsa_score_shared_pfx_r256_kernel<16, true, true>) q4_qsa_score_shared_pfx_r256_kernel<16, true, true>;
template [[host_name("q4_qsa_score_shared_pfx_r256_32x64_f32")]]
kernel decltype(q4_qsa_score_shared_pfx_r256_kernel<32, false, false>) q4_qsa_score_shared_pfx_r256_kernel<32, false, false>;
template [[host_name("q4_qsa_score_shared_pfx_r256_32x64_f16")]]
kernel decltype(q4_qsa_score_shared_pfx_r256_kernel<32, true, false>) q4_qsa_score_shared_pfx_r256_kernel<32, true, false>;
template [[host_name("q4_qsa_score_shared_pfx_r256_32x64_f16_devk")]]
kernel decltype(q4_qsa_score_shared_pfx_r256_kernel<32, true, true>) q4_qsa_score_shared_pfx_r256_kernel<32, true, true>;

// Stage 2: Single-dispatch R <= 256 Per-Segment Suffix QSA Score over columns [pfx_blocks, max_blocks).
// Supports up to 256 segments (<= 16 rows/seg), and also pfx_blocks == 0 for independent multi-row sequences.
// Grid: {ceil((max_blocks - pfx_blocks) / 64), n_segs, 1}, Threads: 128 (SG = 4).
template <bool F16_IDX, bool DEV_K>
kernel void q4_qsa_score_sfx_r256_16x64_kernel(constant QsaScoreSharedPfxR256Args& a [[buffer(0)]],
                                               uint2 group [[threadgroup_position_in_grid]],
                                               ushort tid [[thread_index_in_threadgroup]]) {
    static_assert(!DEV_K || F16_IDX, "DEV_K requires F16_IDX");
    constexpr int TM  = 16;
    constexpr int TN  = 64;
    constexpr int SG  = 4;
    constexpr int NTH = SG * 32;

    alignas(16) threadgroup half sK[DEV_K ? 1 : (TN * 128)];
    alignas(16) threadgroup half sQ[TM * 128];
    threadgroup long s_nv[TM];

    const int si = int(group.y);
    if (si >= a.n_segs) return;

    const int pfx_blocks = a.pfx_blocks;
    const int max_blocks = a.max_blocks;
    const int b0 = pfx_blocks + int(group.x) * TN;
    if (b0 >= max_blocks) return;

    device const long* at = static_cast<device const long*>(a.at);
    device const QsaScoreSharedPfxR256Slot* slot = static_cast<device const QsaScoreSharedPfxR256Slot*>(a.slot);
    const QsaScoreR256SegDesc seg = slot->segs[si];
    const int first        = seg.first;
    const int s_rows       = seg.rows;
    const int score_stride = a.score_stride;
    const int idx_heads    = a.idx_heads;
    const int idx_block    = a.idx_block;
    const bool has_rm      = (a.has_row_map != 0);

    if (tid < ushort(TM)) {
        long my_nv = 0l;
        if (int(tid) < s_rows) {
            const int t = first + int(tid);
            const int dst = has_rm ? int(slot->row_map[t]) : t;
            const long p = at[2 * dst];
            const long nv_raw = (p + 1l) / long(idx_block);
            const int mb_row = slot->row_max_blocks[t];
            my_nv = max(0l, (mb_row >= 0) ? min(nv_raw, long(mb_row)) : nv_raw);
        }
        s_nv[tid] = my_nv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    long nv_max = s_nv[0];
#pragma clang loop unroll(full)
    for (int r = 1; r < TM; ++r) nv_max = max(nv_max, s_nv[r]);
    if (!seg.sfx_pool) nv_max = min(nv_max, long(pfx_blocks));

    device float* score = static_cast<device float*>(a.score);
    if (long(b0) >= nv_max) {
        if (!has_rm && b0 + TN <= max_blocks && (b0 & 3) == 0 && (score_stride & 3) == 0 && (ulong(score) & 15ul) == 0ul) {
            const int total_v4 = s_rows << 4;
            const float4 neg_inf4 = float4(-INFINITY);
            for (int v = int(tid); v < total_v4; v += NTH) {
                const int r  = v >> 4;
                const int c4 = v & 15;
                *reinterpret_cast<device float4*>(
                    score + ulong(first + r) * ulong(score_stride) + ulong(b0) + ulong(c4 << 2)) = neg_inf4;
            }
        } else {
            const int c_lim = min(TN, max_blocks - b0);
            const int total = s_rows << 6;
            for (int idx = int(tid); idx < total; idx += NTH) {
                const int r = idx >> 6;
                const int c = idx & 63;
                if (c < c_lim) {
                    const int t = first + r;
                    const int dst = has_rm ? int(slot->row_map[t]) : t;
                    score[ulong(dst) * ulong(score_stride) + ulong(b0 + c)] = -INFINITY;
                }
            }
        }
        return;
    }

    device const float* q_ptr = static_cast<device const float*>(a.idx_q);
    constexpr auto desc = matmul2d_descriptor(TM, TN, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(sQ, dextents<int32_t, 2>(128, TM));
    const ulong q_row_stride = ulong(idx_heads) * 128ul;
    const float inv_sqrt_d = rsqrt(128.0f);

    if constexpr (DEV_K) {
        device half* sfx_k_pool_h = static_cast<device half*>(seg.sfx_pool);
        const int sfx_nv = int(min(long(max_blocks), nv_max)) - pfx_blocks;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tK_all(
            sfx_k_pool_h, dextents<int32_t, 2>(128, sfx_nv));
        auto tK = tK_all.slice(0, b0 - pfx_blocks);
        auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        auto cTot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) cTot[i] = 0.0f;
        }
        for (int h = 0; h < idx_heads; ++h) {
            for (int idx4 = int(tid); idx4 < TM * 32; idx4 += NTH) {
                const int r  = idx4 >> 5;
                const int d4 = idx4 & 31;
                half4 qh = half4(0.0h);
                if (r < s_rows) {
                    const int t = first + r;
                    const int dst = has_rm ? int(slot->row_map[t]) : t;
                    const float4 qv = *reinterpret_cast<device const float4*>(
                        q_ptr + ulong(dst) * q_row_stride + ulong(h) * 128ul + ulong(d4 * 4));
                    qh = half4(clamp(qv, float4(-kR256MppHalfMax), float4(kR256MppHalfMax)));
                }
                *reinterpret_cast<threadgroup half4*>(sQ + idx4 * 4) = qh;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tQ, tK, cDot);
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cDot.get_capacity(); ++i) {
                if (cDot.is_valid_element(i)) {
                    const float d = cDot[i];
                    if (d > 0.0f) cTot[i] += d;
                }
            }
            if (h + 1 < idx_heads) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) {
                const auto ids = cTot.get_multidimensional_index(i);
                const int  b   = b0 + int(ids[0]);
                const int  r   = int(ids[1]);
                if (r < s_rows && b < max_blocks) {
                    const int t = first + r;
                    const int dst = has_rm ? int(slot->row_map[t]) : t;
                    const bool masked = (long(b) >= s_nv[r]);
                    score[ulong(dst) * ulong(score_stride) + ulong(b)] =
                        masked ? -INFINITY : (cTot[i] * inv_sqrt_d);
                }
            }
        }
    } else {
        device const float* sfx_k_pool_f = static_cast<device const float*>(seg.sfx_pool);
        device const half*  sfx_k_pool_h = static_cast<device const half*>(seg.sfx_pool);
        for (int idx4 = int(tid); idx4 < TN * 32; idx4 += NTH) {
            const int b_loc = idx4 >> 5;
            const int d4    = idx4 & 31;
            const int b     = b0 + b_loc;
            half4 kh = half4(0.0h);
            if (b < max_blocks && long(b) < nv_max) {
                const ulong sfx_b = ulong(b - pfx_blocks);
                if constexpr (F16_IDX) {
                    kh = *reinterpret_cast<device const half4*>(sfx_k_pool_h + sfx_b * 128ul + ulong(d4 * 4));
                } else {
                    const float4 kv = *reinterpret_cast<device const float4*>(
                        sfx_k_pool_f + sfx_b * 128ul + ulong(d4 * 4));
                    kh = half4(clamp(kv, float4(-kR256MppHalfMax), float4(kR256MppHalfMax)));
                }
            }
            *reinterpret_cast<threadgroup half4*>(sK + idx4 * 4) = kh;
        }
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(sK, dextents<int32_t, 2>(128, TN));
        auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        auto cTot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) cTot[i] = 0.0f;
        }
        for (int h = 0; h < idx_heads; ++h) {
            for (int idx4 = int(tid); idx4 < TM * 32; idx4 += NTH) {
                const int r  = idx4 >> 5;
                const int d4 = idx4 & 31;
                half4 qh = half4(0.0h);
                if (r < s_rows) {
                    const int t = first + r;
                    const int dst = has_rm ? int(slot->row_map[t]) : t;
                    const float4 qv = *reinterpret_cast<device const float4*>(
                        q_ptr + ulong(dst) * q_row_stride + ulong(h) * 128ul + ulong(d4 * 4));
                    qh = half4(clamp(qv, float4(-kR256MppHalfMax), float4(kR256MppHalfMax)));
                }
                *reinterpret_cast<threadgroup half4*>(sQ + idx4 * 4) = qh;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tQ, tK, cDot);
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cDot.get_capacity(); ++i) {
                if (cDot.is_valid_element(i)) {
                    const float d = cDot[i];
                    if (d > 0.0f) cTot[i] += d;
                }
            }
            if (h + 1 < idx_heads) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) {
                const auto ids = cTot.get_multidimensional_index(i);
                const int  b   = b0 + int(ids[0]);
                const int  r   = int(ids[1]);
                if (r < s_rows && b < max_blocks) {
                    const int t = first + r;
                    const int dst = has_rm ? int(slot->row_map[t]) : t;
                    const bool masked = (long(b) >= s_nv[r]);
                    score[ulong(dst) * ulong(score_stride) + ulong(b)] =
                        masked ? -INFINITY : (cTot[i] * inv_sqrt_d);
                }
            }
        }
    }
}

template [[host_name("q4_qsa_score_sfx_r256_16x64_f32")]]
kernel decltype(q4_qsa_score_sfx_r256_16x64_kernel<false, false>) q4_qsa_score_sfx_r256_16x64_kernel<false, false>;
template [[host_name("q4_qsa_score_sfx_r256_16x64_f16")]]
kernel decltype(q4_qsa_score_sfx_r256_16x64_kernel<true, false>) q4_qsa_score_sfx_r256_16x64_kernel<true, false>;
template [[host_name("q4_qsa_score_sfx_r256_16x64_f16_devk")]]
kernel decltype(q4_qsa_score_sfx_r256_16x64_kernel<true, true>) q4_qsa_score_sfx_r256_16x64_kernel<true, true>;

#endif  // POLY_QSA_SCORE_R256_MPP
