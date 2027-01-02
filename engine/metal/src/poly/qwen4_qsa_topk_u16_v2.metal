// metal/src/poly/qwen4_qsa_topk_u16_v2.metal - Opt-in 2-stage 8-bank zero-bitset parallel U16 top-K
// kernels split out of qwen4.metal (STRATA_METAL_QSA_DECODE_U16=1, stride > 16384).
#include <metal_stdlib>
using namespace metal;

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

// ---- Opt-in 2-Stage 8-Bank Zero-Bitset Parallel U16 Top-K (STRATA_METAL_QSA_DECODE_U16=1, stride > 16384) ----

inline uint qsa_pack_clamp_u16x2(uint raw) {
    const uint a = min(32767u, raw & 0xFFFFu);
    const uint b = min(32767u, raw >> 16u);
    return a | (b << 16u);
}

inline void qsa_u16_emit_block(device int* out, int slot, int blk, int idx_block,
                               int full_emit, bool out_aligned4) {
    const int out0 = slot * idx_block;
    if (out_aligned4 && out0 + 4 <= full_emit) {
        const int base = blk * 4;
        *reinterpret_cast<device int4*>(out + ulong(out0)) = int4(base, base + 1, base + 2, base + 3);
    } else {
        const int base = blk * idx_block;
        for (int c = 0; c < idx_block; ++c) {
            if (out0 + c < full_emit) out[out0 + c] = base + c;
        }
    }
}

template <int PACK_N>
inline void qsa_load_u16_packed(device const ushort* sc, int b0, int b1,
                                thread uint (&k_pack)[PACK_N]) {
    static_assert((PACK_N % 4) == 0, "PACK_N must be a multiple of 4");
    if (b0 >= b1) {
#pragma clang loop unroll(full)
        for (int p = 0; p < PACK_N; ++p) k_pack[p] = 0u;
        return;
    }
    const ulong addr0 = ulong(sc + b0);
    if (((addr0 & 15ul) == 0ul) && (b0 + 8 <= b1)) {
#pragma clang loop unroll(full)
        for (int q = 0; q < PACK_N / 4; ++q) {
            const int b = b0 + q * 8;
            if (b + 8 <= b1) {
                const uint4 v = *reinterpret_cast<device const uint4*>(sc + b);
                k_pack[q * 4 + 0] = qsa_pack_clamp_u16x2(v.x);
                k_pack[q * 4 + 1] = qsa_pack_clamp_u16x2(v.y);
                k_pack[q * 4 + 2] = qsa_pack_clamp_u16x2(v.z);
                k_pack[q * 4 + 3] = qsa_pack_clamp_u16x2(v.w);
            } else {
#pragma clang loop unroll(full)
                for (int p = 0; p < 4; ++p) {
                    const int bp = b + p * 2;
                    const uint k0 = (bp + 0 < b1) ? min(32767u, uint(sc[bp + 0])) : 0u;
                    const uint k1 = (bp + 1 < b1) ? min(32767u, uint(sc[bp + 1])) : 0u;
                    k_pack[q * 4 + p] = k0 | (k1 << 16u);
                }
            }
        }
    } else if (((addr0 & 7ul) == 0ul) && (b0 + 4 <= b1)) {
#pragma clang loop unroll(full)
        for (int q = 0; q < PACK_N / 2; ++q) {
            const int b = b0 + q * 4;
            if (b + 4 <= b1) {
                const uint2 v = *reinterpret_cast<device const uint2*>(sc + b);
                k_pack[q * 2 + 0] = qsa_pack_clamp_u16x2(v.x);
                k_pack[q * 2 + 1] = qsa_pack_clamp_u16x2(v.y);
            } else {
                const uint k0 = (b + 0 < b1) ? min(32767u, uint(sc[b + 0])) : 0u;
                const uint k1 = (b + 1 < b1) ? min(32767u, uint(sc[b + 1])) : 0u;
                const uint k2 = (b + 2 < b1) ? min(32767u, uint(sc[b + 2])) : 0u;
                const uint k3 = (b + 3 < b1) ? min(32767u, uint(sc[b + 3])) : 0u;
                k_pack[q * 2 + 0] = k0 | (k1 << 16u);
                k_pack[q * 2 + 1] = k2 | (k3 << 16u);
            }
        }
    } else if (((addr0 & 3ul) == 0ul) && (b0 + 4 <= b1)) {
        k_pack[0] = qsa_pack_clamp_u16x2(*reinterpret_cast<device const uint*>(sc + b0));
#pragma clang loop unroll(full)
        for (int p = 1; p + 1 < PACK_N; p += 2) {
            const int b = b0 + p * 2;
            if (b + 4 <= b1) {
                const uint2 v = *reinterpret_cast<device const uint2*>(sc + b);
                k_pack[p + 0] = qsa_pack_clamp_u16x2(v.x);
                k_pack[p + 1] = qsa_pack_clamp_u16x2(v.y);
            } else {
                const uint k0 = (b + 0 < b1) ? min(32767u, uint(sc[b + 0])) : 0u;
                const uint k1 = (b + 1 < b1) ? min(32767u, uint(sc[b + 1])) : 0u;
                const uint k2 = (b + 2 < b1) ? min(32767u, uint(sc[b + 2])) : 0u;
                const uint k3 = (b + 3 < b1) ? min(32767u, uint(sc[b + 3])) : 0u;
                k_pack[p + 0] = k0 | (k1 << 16u);
                k_pack[p + 1] = k2 | (k3 << 16u);
            }
        }
        {
            const int b = b0 + (PACK_N - 1) * 2;
            if (b + 2 <= b1) {
                k_pack[PACK_N - 1] = qsa_pack_clamp_u16x2(*reinterpret_cast<device const uint*>(sc + b));
            } else {
                const uint k0 = (b < b1) ? min(32767u, uint(sc[b])) : 0u;
                k_pack[PACK_N - 1] = k0;
            }
        }
    } else {
#pragma clang loop unroll(full)
        for (int p = 0; p < PACK_N; ++p) {
            const int b = b0 + p * 2;
            const uint k0 = (b + 0 < b1) ? min(32767u, uint(sc[b + 0])) : 0u;
            const uint k1 = (b + 1 < b1) ? min(32767u, uint(sc[b + 1])) : 0u;
            k_pack[p] = k0 | (k1 << 16u);
        }
    }
}

// Stage 1: PART=4096, 256 threads (8 warps = 1 warp/bank -> zero cross-warp atomics),
// 8-bank 8b+7b + Zero-Bitset direct register emit (zero re-read of sc).
kernel void q4_qsa_topk_u16_part_4096_v2(constant Q4Args& a [[buffer(0)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    constexpr int PART = 4096;
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;
    constexpr int MAX_PER = 16;
    constexpr int PACK_N = 8;

    threadgroup atomic_uint s_hist[8][256];  // 8,192 B (1 bank per warp)
    threadgroup int s_wt[8];                 //    32 B
    threadgroup int s_wt_eq[8];              //    32 B
    threadgroup int s_target_bin;
    threadgroup int s_above;
    threadgroup int s_bkt_cnt;
    threadgroup int s_total_nz;
    threadgroup int s_sub_lo;
    threadgroup int s_sub_above;
    threadgroup int s_sub_cnt;

    const int score_stride = a.n[0];
    const int top_blocks = a.n[2];
    const int idx_block = a.n[3];
    const int n_parts = a.n[4];
    const int part_idx = int(tg.x);
    const uint qi = tg.y;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    device const ushort* score = static_cast<device const ushort*>(a.p[0]);
    device const long* at = static_cast<device const long*>(a.p[3]);
    device ushort* part_keys = static_cast<device ushort*>(a.p[4]);
    device int* part_ids = static_cast<device int*>(a.p[5]);
    device int* part_cnt = static_cast<device int*>(a.p[6]);

    const long pos_q = (a.n[7] != 0) ? at[2 * int(qi)] : ((at ? at[0] : a.pos) + long(qi));
    const int n_kv = max(0, int(pos_q + 1l));
    const int nv = n_kv / idx_block;
    if (nv <= top_blocks) return;

    const int nv_eff = min(nv, score_stride);
    const int p0 = part_idx * PART;
    const int n_here = max(0, min(PART, nv_eff - p0));
    const ulong p_off = ulong(qi) * ulong(n_parts) + ulong(part_idx);

    if (n_here <= 0 || top_blocks <= 0) {
        if (tid == 0u) part_cnt[p_off] = 0;
        return;
    }

    device const ushort* sc_p = score + ulong(qi) * ulong(score_stride) + ulong(p0);
    const ulong out_base = p_off * ulong(top_blocks);
    device ushort* out_keys = part_keys + out_base;
    device int* out_ids = part_ids + out_base;

    if (n_here <= top_blocks) {
        for (int i = int(tid); i < n_here; i += THREADS) {
            out_keys[i] = ushort(min(32767u, uint(sc_p[i])));
            out_ids[i] = p0 + i;
        }
        if (tid == 0u) part_cnt[p_off] = n_here;
        return;
    }

    int per = (n_here + THREADS - 1) / THREADS;
    if (per < MAX_PER) {
        if ((ulong(sc_p) & 15ul) == 0ul) per = min(MAX_PER, (per + 7) & ~7);
        else if ((ulong(sc_p) & 3ul) == 0ul) per = min(MAX_PER, (per + 3) & ~3);
    }
    const int b0 = int(tid) * per;
    const int b1 = min(b0 + per, n_here);

    uint k_pack[PACK_N];
    qsa_load_u16_packed<PACK_N>(sc_p, b0, b1, k_pack);

    for (uint idx = tid; idx < 2048u; idx += uint(THREADS)) {
        atomic_store_explicit(&s_hist[idx >> 8u][idx & 255u], 0u, memory_order_relaxed);
    }
    if (tid == 0u) {
        s_target_bin = 0;
        s_above = 0;
        s_bkt_cnt = 0;
        s_total_nz = 0;
        s_sub_lo = 0;
        s_sub_above = 0;
        s_sub_cnt = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (b0 < b1) {
#pragma clang loop unroll(full)
        for (int p = 0; p < PACK_N; ++p) {
            const uint pk = k_pack[p];
            const uint h0 = (pk & 0xFFFFu) >> 7u;
            const uint h1 = pk >> 23u;
            if (h0 != 0u) atomic_fetch_add_explicit(&s_hist[warp][h0], 1u, memory_order_relaxed);
            if (h1 != 0u) atomic_fetch_add_explicit(&s_hist[warp][h1], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int bin = 255 - int(tid);
    uint c1 = 0u;
    if (bin > 0) {
#pragma clang loop unroll(full)
        for (int bk = 0; bk < 8; ++bk) {
            c1 += atomic_load_explicit(&s_hist[bk][uint(bin)], memory_order_relaxed);
        }
    }
    const int p1_c = int(c1);
    const int p1_wp = simd_prefix_exclusive_sum(p1_c);
    if (lane == 31u) s_wt[warp] = p1_wp + p1_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        const int wt = (lane < 8u) ? s_wt[lane] : 0;
        const int wpp = simd_prefix_exclusive_sum(wt);
        if (lane < 8u) s_wt[lane] = wpp;
        if (lane == 7u) s_total_nz = wpp + wt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int cur = s_wt[warp] + p1_wp;
        if (bin > 0 && cur < top_blocks && cur + p1_c >= top_blocks) {
            s_target_bin = bin;
            s_above = cur;
            s_bkt_cnt = p1_c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int total_nz = s_total_nz;
    const int tbin = (total_nz >= top_blocks) ? s_target_bin : 0;
    const int above = (total_nz >= top_blocks) ? s_above : total_nz;
    const int bkt_cnt = (total_nz >= top_blocks) ? s_bkt_cnt : (n_here - total_nz);
    bool exact_cut = (tbin > 0) && (above + bkt_cnt == top_blocks);
    uint thr = uint(tbin) << 7u;
    int eq_budget = 0;

    if (!exact_cut) {
        for (uint idx = tid; idx < 1024u; idx += uint(THREADS)) {
            atomic_store_explicit(&s_hist[idx >> 7u][idx & 127u], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint utbin = uint(tbin);
        if (b0 < b1) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if ((k0 >> 7u) == utbin) {
                    const uint l0 = k0 & 127u;
                    if (l0 != 0u) atomic_fetch_add_explicit(&s_hist[warp][l0], 1u, memory_order_relaxed);
                }
                if ((k1 >> 7u) == utbin) {
                    const uint l1 = k1 & 127u;
                    if (l1 != 0u) atomic_fetch_add_explicit(&s_hist[warp][l1], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int p2_c = 0;
        int p2_wp = 0;
        if (tid < 128u) {
            const int lo = 127 - int(tid);
            uint c = 0u;
            if (lo > 0) {
#pragma clang loop unroll(full)
                for (int bk = 0; bk < 8; ++bk) {
                    c += atomic_load_explicit(&s_hist[bk][uint(lo)], memory_order_relaxed);
                }
            }
            p2_c = int(c);
            p2_wp = simd_prefix_exclusive_sum(p2_c);
            if (lane == 31u) s_wt[warp] = p2_wp + p2_c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (lane < 4u) ? s_wt[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (lane < 4u) s_wt[lane] = wpp;
            if (lane == 3u) s_total_nz = wpp + wt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int rem = top_blocks - above;
        if (tid < 128u) {
            const int lo = 127 - int(tid);
            const int cur = s_wt[warp] + p2_wp;
            if (lo > 0 && cur < rem && cur + p2_c >= rem) {
                s_sub_lo = lo;
                s_sub_above = cur;
                s_sub_cnt = p2_c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int sub_nz = s_total_nz;
        if (sub_nz >= rem) {
            thr = (uint(tbin) << 7u) | uint(s_sub_lo);
            eq_budget = rem - s_sub_above;
            exact_cut = (eq_budget == s_sub_cnt);
        } else {
            thr = uint(tbin) << 7u;
            eq_budget = rem - sub_nz;
            exact_cut = false;
        }
    }

    int my_gt = 0;
    int my_eq = 0;
    if (b0 < b1) {
        if (exact_cut) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                if ((pk & 0xFFFFu) >= thr) ++my_gt;
                if ((pk >> 16u) >= thr) ++my_gt;
            }
        } else if (thr > 0u) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (k0 > thr) ++my_gt; else if (k0 == thr) ++my_eq;
                if (k1 > thr) ++my_gt; else if (k1 == thr) ++my_eq;
            }
        } else {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const int b = b0 + p * 2;
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (b + 0 < b1) { if (k0 > 0u) ++my_gt; else ++my_eq; }
                if (b + 1 < b1) { if (k1 > 0u) ++my_gt; else ++my_eq; }
            }
        }
    }

    int take_eq = 0;
    if (!exact_cut && eq_budget > 0) {
        const int eq_wp = simd_prefix_exclusive_sum(my_eq);
        if (lane == 31u) s_wt_eq[warp] = eq_wp + my_eq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (lane < uint(WARPS)) ? s_wt_eq[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (lane < uint(WARPS)) s_wt_eq[lane] = wpp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int eq_before = s_wt_eq[warp] + eq_wp;
        take_eq = clamp(eq_budget - eq_before, 0, my_eq);
    }

    const int my_sel = exact_cut ? my_gt : (my_gt + take_eq);
    const int sel_wp = simd_prefix_exclusive_sum(my_sel);
    if (lane == 31u) s_wt[warp] = sel_wp + my_sel;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        const int wt = (lane < uint(WARPS)) ? s_wt[lane] : 0;
        const int wpp = simd_prefix_exclusive_sum(wt);
        if (lane < uint(WARPS)) s_wt[lane] = wpp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int slot = s_wt[warp] + sel_wp;
    if (my_sel > 0) {
        int eq_left = take_eq;
        if (exact_cut) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (k0 >= thr) {
                    out_keys[slot] = ushort(k0);
                    out_ids[slot] = p0 + b0 + p * 2;
                    ++slot;
                }
                if (k1 >= thr) {
                    out_keys[slot] = ushort(k1);
                    out_ids[slot] = p0 + b0 + p * 2 + 1;
                    ++slot;
                }
            }
        } else if (thr > 0u) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (k0 > thr || (k0 == thr && eq_left > 0)) {
                    if (k0 == thr) --eq_left;
                    out_keys[slot] = ushort(k0);
                    out_ids[slot] = p0 + b0 + p * 2;
                    ++slot;
                }
                if (k1 > thr || (k1 == thr && eq_left > 0)) {
                    if (k1 == thr) --eq_left;
                    out_keys[slot] = ushort(k1);
                    out_ids[slot] = p0 + b0 + p * 2 + 1;
                    ++slot;
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const int b = b0 + p * 2;
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (b + 0 < b1 && (k0 > 0u || eq_left > 0)) {
                    if (k0 == 0u) --eq_left;
                    out_keys[slot] = ushort(k0);
                    out_ids[slot] = p0 + b + 0;
                    ++slot;
                }
                if (b + 1 < b1 && (k1 > 0u || eq_left > 0)) {
                    if (k1 == 0u) --eq_left;
                    out_keys[slot] = ushort(k1);
                    out_ids[slot] = p0 + b + 1;
                    ++slot;
                }
            }
        }
    }
    if (tid == 0u) part_cnt[p_off] = top_blocks;
}

// Stage 2: 8-bank 8b+7b + Zero-Bitset merge over contiguous partition outputs.
template <int THREADS, int MAX_PER>
kernel void q4_qsa_topk_u16_merge_v2_kernel(constant Q4Args& a [[buffer(0)]],
                                            uint qi [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    static_assert((MAX_PER % 8) == 0, "MAX_PER must be a multiple of 8");
    constexpr int WARPS = THREADS / 32;
    constexpr int PACK_N = MAX_PER / 2;

    threadgroup atomic_uint s_hist[8][256];  // 8,192 B
    threadgroup int s_wt[32];                //   128 B
    threadgroup int s_wt_eq[32];             //   128 B
    threadgroup int s_target_bin;
    threadgroup int s_above;
    threadgroup int s_bkt_cnt;
    threadgroup int s_total_nz;
    threadgroup int s_sub_lo;
    threadgroup int s_sub_above;
    threadgroup int s_sub_cnt;

    const int sel_cap = a.n[1];
    const int top_blocks = a.n[2];
    const int idx_block = a.n[3];
    const int n_parts = a.n[4];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    device int* sel_ids = static_cast<device int*>(a.p[1]);
    device int* sel_count = static_cast<device int*>(a.p[2]);
    device const long* at = static_cast<device const long*>(a.p[3]);
    device const ushort* part_keys = static_cast<device const ushort*>(a.p[4]);
    device const int* part_ids = static_cast<device const int*>(a.p[5]);
    device const int* part_cnt = static_cast<device const int*>(a.p[6]);

    const long pos_q = (a.n[7] != 0) ? at[2 * int(qi)] : ((at ? at[0] : a.pos) + long(qi));
    const int n_kv = max(0, int(pos_q + 1l));
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    device int* out = sel_ids + ulong(qi) * ulong(sel_cap);

    if (nv <= top_blocks) {
        const int out_cnt = max(0, min(n_kv, sel_cap));
        if (tid == 0u) sel_count[qi] = out_cnt;
        for (int j = int(tid); j < out_cnt; j += THREADS) out[j] = j;
        return;
    }

    const ulong row_part_base = ulong(qi) * ulong(n_parts);
    int my_cnt = 0;
    for (int p = int(lane); p < n_parts; p += 32) {
        my_cnt += part_cnt[row_part_base + ulong(p)];
    }
    const int total_cand = simd_sum(my_cnt);

    const ulong cand_base = row_part_base * ulong(top_blocks);
    device const ushort* cand_keys = part_keys + cand_base;
    device const int* cand_ids = part_ids + cand_base;

    if (total_cand <= top_blocks || top_blocks <= 0) {
        const int total_full = (top_blocks <= 0) ? 0 : (total_cand * idx_block);
        const int out_cnt = max(0, min(total_full + n_tail, sel_cap));
        const int full_emit = min(total_full, out_cnt);
        for (int j = int(tid); j < full_emit; j += THREADS) {
            out[j] = cand_ids[j / idx_block] * idx_block + (j % idx_block);
        }
        for (int t = int(tid); full_emit + t < out_cnt; t += THREADS) {
            out[full_emit + t] = nv * idx_block + t;
        }
        if (tid == 0u) sel_count[qi] = out_cnt;
        return;
    }

    int per = (total_cand + THREADS - 1) / THREADS;
    if (per < MAX_PER) {
        if ((ulong(cand_keys) & 15ul) == 0ul) per = min(MAX_PER, (per + 7) & ~7);
        else if ((ulong(cand_keys) & 3ul) == 0ul) per = min(MAX_PER, (per + 3) & ~3);
    }
    const int b0 = int(tid) * per;
    const int b1 = min(b0 + per, total_cand);

    uint k_pack[PACK_N];
    qsa_load_u16_packed<PACK_N>(cand_keys, b0, b1, k_pack);

    for (uint idx = tid; idx < 2048u; idx += uint(THREADS)) {
        atomic_store_explicit(&s_hist[idx >> 8u][idx & 255u], 0u, memory_order_relaxed);
    }
    if (tid == 0u) {
        s_target_bin = 0;
        s_above = 0;
        s_bkt_cnt = 0;
        s_total_nz = 0;
        s_sub_lo = 0;
        s_sub_above = 0;
        s_sub_cnt = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint bank = warp & 7u;
    if (b0 < b1) {
#pragma clang loop unroll(full)
        for (int p = 0; p < PACK_N; ++p) {
            const uint pk = k_pack[p];
            const uint h0 = (pk & 0xFFFFu) >> 7u;
            const uint h1 = pk >> 23u;
            if (h0 != 0u) atomic_fetch_add_explicit(&s_hist[bank][h0], 1u, memory_order_relaxed);
            if (h1 != 0u) atomic_fetch_add_explicit(&s_hist[bank][h1], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int p1_c = 0;
    int p1_wp = 0;
    if (tid < 256u) {
        const int bin = 255 - int(tid);
        uint c = 0u;
        if (bin > 0) {
#pragma clang loop unroll(full)
            for (int bk = 0; bk < 8; ++bk) {
                c += atomic_load_explicit(&s_hist[bk][uint(bin)], memory_order_relaxed);
            }
        }
        p1_c = int(c);
        p1_wp = simd_prefix_exclusive_sum(p1_c);
        if (lane == 31u) s_wt[warp] = p1_wp + p1_c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        const int wt = (lane < 8u) ? s_wt[lane] : 0;
        const int wpp = simd_prefix_exclusive_sum(wt);
        if (lane < 8u) s_wt[lane] = wpp;
        if (lane == 7u) s_total_nz = wpp + wt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {
        const int bin = 255 - int(tid);
        const int cur = s_wt[warp] + p1_wp;
        if (bin > 0 && cur < top_blocks && cur + p1_c >= top_blocks) {
            s_target_bin = bin;
            s_above = cur;
            s_bkt_cnt = p1_c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int total_nz = s_total_nz;
    const int tbin = (total_nz >= top_blocks) ? s_target_bin : 0;
    const int above = (total_nz >= top_blocks) ? s_above : total_nz;
    const int bkt_cnt = (total_nz >= top_blocks) ? s_bkt_cnt : (total_cand - total_nz);
    bool exact_cut = (tbin > 0) && (above + bkt_cnt == top_blocks);
    uint thr = uint(tbin) << 7u;
    int eq_budget = 0;

    if (!exact_cut) {
        for (uint idx = tid; idx < 1024u; idx += uint(THREADS)) {
            atomic_store_explicit(&s_hist[idx >> 7u][idx & 127u], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint utbin = uint(tbin);
        if (b0 < b1) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if ((k0 >> 7u) == utbin) {
                    const uint l0 = k0 & 127u;
                    if (l0 != 0u) atomic_fetch_add_explicit(&s_hist[bank][l0], 1u, memory_order_relaxed);
                }
                if ((k1 >> 7u) == utbin) {
                    const uint l1 = k1 & 127u;
                    if (l1 != 0u) atomic_fetch_add_explicit(&s_hist[bank][l1], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int p2_c = 0;
        int p2_wp = 0;
        if (tid < 128u) {
            const int lo = 127 - int(tid);
            uint c = 0u;
            if (lo > 0) {
#pragma clang loop unroll(full)
                for (int bk = 0; bk < 8; ++bk) {
                    c += atomic_load_explicit(&s_hist[bk][uint(lo)], memory_order_relaxed);
                }
            }
            p2_c = int(c);
            p2_wp = simd_prefix_exclusive_sum(p2_c);
            if (lane == 31u) s_wt[warp] = p2_wp + p2_c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (lane < 4u) ? s_wt[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (lane < 4u) s_wt[lane] = wpp;
            if (lane == 3u) s_total_nz = wpp + wt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int rem = top_blocks - above;
        if (tid < 128u) {
            const int lo = 127 - int(tid);
            const int cur = s_wt[warp] + p2_wp;
            if (lo > 0 && cur < rem && cur + p2_c >= rem) {
                s_sub_lo = lo;
                s_sub_above = cur;
                s_sub_cnt = p2_c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int sub_nz = s_total_nz;
        if (sub_nz >= rem) {
            thr = (uint(tbin) << 7u) | uint(s_sub_lo);
            eq_budget = rem - s_sub_above;
            exact_cut = (eq_budget == s_sub_cnt);
        } else {
            thr = uint(tbin) << 7u;
            eq_budget = rem - sub_nz;
            exact_cut = false;
        }
    }

    int my_gt = 0;
    int my_eq = 0;
    if (b0 < b1) {
        if (exact_cut) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                if ((pk & 0xFFFFu) >= thr) ++my_gt;
                if ((pk >> 16u) >= thr) ++my_gt;
            }
        } else if (thr > 0u) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (k0 > thr) ++my_gt; else if (k0 == thr) ++my_eq;
                if (k1 > thr) ++my_gt; else if (k1 == thr) ++my_eq;
            }
        } else {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const int b = b0 + p * 2;
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (b + 0 < b1) { if (k0 > 0u) ++my_gt; else ++my_eq; }
                if (b + 1 < b1) { if (k1 > 0u) ++my_gt; else ++my_eq; }
            }
        }
    }

    int take_eq = 0;
    if (!exact_cut && eq_budget > 0) {
        const int eq_wp = simd_prefix_exclusive_sum(my_eq);
        if (lane == 31u) s_wt_eq[warp] = eq_wp + my_eq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (int(lane) < WARPS) ? s_wt_eq[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (int(lane) < WARPS) s_wt_eq[lane] = wpp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int eq_before = s_wt_eq[warp] + eq_wp;
        take_eq = clamp(eq_budget - eq_before, 0, my_eq);
    }

    const int my_sel = exact_cut ? my_gt : (my_gt + take_eq);
    const int sel_wp = simd_prefix_exclusive_sum(my_sel);
    if (lane == 31u) s_wt[warp] = sel_wp + my_sel;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        const int wt = (int(lane) < WARPS) ? s_wt[lane] : 0;
        const int wpp = simd_prefix_exclusive_sum(wt);
        if (int(lane) < WARPS) s_wt[lane] = wpp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int slot = s_wt[warp] + sel_wp;
    const int total_full = top_blocks * idx_block;
    const int out_cnt = max(0, min(total_full + n_tail, sel_cap));
    const int full_emit = min(total_full, out_cnt);
    const bool out_aligned4 = (idx_block == 4) && ((ulong(out) & 15ul) == 0ul);

    if (my_sel > 0) {
        int eq_left = take_eq;
        if (exact_cut) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                if ((pk & 0xFFFFu) >= thr) {
                    qsa_u16_emit_block(out, slot++, cand_ids[b0 + p * 2], idx_block, full_emit, out_aligned4);
                }
                if ((pk >> 16u) >= thr) {
                    qsa_u16_emit_block(out, slot++, cand_ids[b0 + p * 2 + 1], idx_block, full_emit, out_aligned4);
                }
            }
        } else if (thr > 0u) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (k0 > thr || (k0 == thr && eq_left > 0)) {
                    if (k0 == thr) --eq_left;
                    qsa_u16_emit_block(out, slot++, cand_ids[b0 + p * 2], idx_block, full_emit, out_aligned4);
                }
                if (k1 > thr || (k1 == thr && eq_left > 0)) {
                    if (k1 == thr) --eq_left;
                    qsa_u16_emit_block(out, slot++, cand_ids[b0 + p * 2 + 1], idx_block, full_emit, out_aligned4);
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const int b = b0 + p * 2;
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (b + 0 < b1 && (k0 > 0u || eq_left > 0)) {
                    if (k0 == 0u) --eq_left;
                    qsa_u16_emit_block(out, slot++, cand_ids[b + 0], idx_block, full_emit, out_aligned4);
                }
                if (b + 1 < b1 && (k1 > 0u || eq_left > 0)) {
                    if (k1 == 0u) --eq_left;
                    qsa_u16_emit_block(out, slot++, cand_ids[b + 1], idx_block, full_emit, out_aligned4);
                }
            }
        }
    }

    for (int t = int(tid); full_emit + t < out_cnt; t += THREADS) {
        out[full_emit + t] = nv * idx_block + t;
    }
    if (tid == 0u) sel_count[qi] = out_cnt;
}

template [[host_name("q4_qsa_topk_u16_merge_v2_8")]]
kernel decltype(q4_qsa_topk_u16_merge_v2_kernel<1024, 8>) q4_qsa_topk_u16_merge_v2_kernel<1024, 8>;
template [[host_name("q4_qsa_topk_u16_merge_v2_16")]]
kernel decltype(q4_qsa_topk_u16_merge_v2_kernel<1024, 16>) q4_qsa_topk_u16_merge_v2_kernel<1024, 16>;
template [[host_name("q4_qsa_topk_u16_merge_v2_512_16")]]
kernel decltype(q4_qsa_topk_u16_merge_v2_kernel<512, 16>) q4_qsa_topk_u16_merge_v2_kernel<512, 16>;
template [[host_name("q4_qsa_topk_u16_merge_v2_32")]]
kernel decltype(q4_qsa_topk_u16_merge_v2_kernel<512, 32>) q4_qsa_topk_u16_merge_v2_kernel<512, 32>;
