// metal/src/poly/qsa_decode.metal - Wave 4 Track 1 long-context QSA Decode accelerators:
//   Sub-1: Multi-TG parallel bit-exact radix Top-K (q4_qsa_topk_p1..p4)
//   Sub-2: 4-block ILP/MLP FP32 QSA indexer scoring (q4_qsa_score_decode_4b_*)
//   Sub-3: Higher-occupancy vectorized QSA split-K Q8_0 attend (q4_qsa_attend_split_fast_q8_8)
#include <metal_stdlib>
using namespace metal;

constant float kQsaHalfMax = 65504.0f;
constant int kQsaTopkHistBins = 4096;
constant int kQsaTopkStateWords = 16;
constant int kQsaTopkMaxCand = 8192;
constant int kQsaTopkMaxTopBlocks = 2048;
constant int kQsaChunkFast = 32;

struct QsaTopkArgs {
    device void* p[10];
    // [0] score, [1] sel_ids, [2] sel_count, [3] at,
    // [4] g_hist, [5] state, [6] cand_key, [7] cand_idx, [8] tmp_sel, [9] unused
    long pos;
    int n[8];
    // [0] score_stride, [1] sel_cap, [2] top_blocks, [3] idx_block, [4] rows, [5] n_parts
};
static_assert(sizeof(QsaTopkArgs) == 120, "QsaTopkArgs size mismatch");

struct QsaScoreArgs {
    device void* p[4];
    // [0] idx_q, [1] idx_pool, [2] score, [3] at
    long pos;
    int n[6];
    // [0] score_stride, [1] max_blocks, [2] idx_heads, [3] idx_dim, [4] idx_block, [5] rows
};
static_assert(sizeof(QsaScoreArgs) == 64, "QsaScoreArgs size mismatch");

struct QsaAttendArgs {
    device void* p[10];
    // [0] q, [1] k_codes, [2] k_scales, [3] v_codes, [4] v_scales,
    // [5] sel_ids, [6] sel_count, [7] part_acc, [8] part_m, [9] part_l
    ulong kv_rs;
    ulong v_rs;
    int n[6];
    // [0] sel_cap, [1] n_chunks, [2] dim, [3] n_head, [4] n_kv, [5] ring
    float scale;
    int pad;
};
static_assert(sizeof(QsaAttendArgs) == 128, "QsaAttendArgs size mismatch");

// Matches qwen4.metal::order_key byte-for-byte (requires MTL::MathModeSafe / fast_math=false).
inline uint qsa_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint b = as_type<uint>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

inline uint qsa_ballot_32(bool pred) {
    return uint(static_cast<simd_vote::vote_t>(simd_ballot(pred)));
}

// ============================================================================
// Sub-1: Multi-TG Parallel Bit-Exact Radix Top-K (4-Kernel Pipeline)
// ============================================================================

// K1: 64 TGs per row build a 12-bit top-prefix histogram using warp-coalesced TGSM atomics.
// Grid: {64, rows, 1}, Threads: 256.
kernel void q4_qsa_topk_p1_hist12(constant QsaTopkArgs& a [[buffer(0)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const int score_stride = a.n[0];
    const int sel_cap = a.n[1];
    const int top_blocks = a.n[2];
    const int idx_block = a.n[3];
    const int n_parts = a.n[5];

    const uint part = group.x;
    const uint qi = group.y;

    device const long* at = static_cast<device const long*>(a.p[3]);
    const long p = (at ? at[0] : a.pos) + long(qi);
    const int n_kv = int(p + 1l);
    const int nv = n_kv / idx_block;

    // Fast trivial path: all blocks fit within top_blocks. Never touch g_hist so it stays zeroed!
    if (nv <= top_blocks) {
        if (part == 0u) {
            device int* out = static_cast<device int*>(a.p[1]) + ulong(qi) * ulong(sel_cap);
            device int* sel_count = static_cast<device int*>(a.p[2]);
            if (tid == 0u) sel_count[qi] = n_kv;
            for (int j = int(tid); j < n_kv; j += 256) out[j] = j;
        }
        return;
    }

    threadgroup atomic_uint l_hist[kQsaTopkHistBins];
    for (uint i = tid; i < uint(kQsaTopkHistBins); i += 256u) {
        atomic_store_explicit(&l_hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int slice = (nv + n_parts - 1) / n_parts;
    const int b_start = int(part) * slice;
    const int b_end = min(b_start + slice, nv);

    device const float* sc = static_cast<device const float*>(a.p[0]) + ulong(qi) * ulong(score_stride);
    for (int b_base = b_start; b_base < b_end; b_base += 256) {
        const int b = b_base + int(tid);
        const bool valid = (b < b_end);
        const uint bin = valid ? (qsa_order_key(sc[b]) >> 20u) : 0xffffffffu;

        // Warp-coalesced atomic add eliminates 32-way bank contention on narrow exponent buckets.
        uint active = qsa_ballot_32(valid);
        while (active != 0u) {
            const uint leader = ctz(active);
            const uint target = simd_shuffle(bin, ushort(leader));
            const uint match = qsa_ballot_32(valid && (bin == target)) & active;
            if (lane == leader) {
                atomic_fetch_add_explicit(&l_hist[target], popcount(match), memory_order_relaxed);
            }
            active &= ~match;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device atomic_uint* gh = static_cast<device atomic_uint*>(a.p[4]) + ulong(qi) * ulong(kQsaTopkHistBins);
    for (uint i = tid; i < uint(kQsaTopkHistBins); i += 256u) {
        const uint c = atomic_load_explicit(&l_hist[i], memory_order_relaxed);
        if (c != 0u) {
            atomic_fetch_add_explicit(&gh[i], c, memory_order_relaxed);
        }
    }
}

// K2: 1 TG per row scans the 4096-bin histogram descending to locate thr12, resets g_hist to 0,
// and publishes row state {thr12, above12, eq12_cnt, out_cnt=0, cand_cnt=0, mode, nv, n_tail}.
// Grid: {rows, 1, 1}, Threads: 256.
kernel void q4_qsa_topk_p2_thr12(constant QsaTopkArgs& a [[buffer(0)]],
                                 uint qi [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const int top_blocks = a.n[2];
    const int idx_block = a.n[3];

    device const long* at = static_cast<device const long*>(a.p[3]);
    device uint* st = static_cast<device uint*>(a.p[5]) + ulong(qi) * ulong(kQsaTopkStateWords);

    const long p = (at ? at[0] : a.pos) + long(qi);
    const int n_kv = int(p + 1l);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;

    if (nv <= top_blocks) {
        if (tid == 0u) {
            st[0] = 0u;
            st[1] = 0u;
            st[2] = 0u;
            st[3] = 0u;
            st[4] = 0u;
            st[5] = 0u;  // mode 0: already completed in K1
            st[6] = uint(nv);
            st[7] = uint(n_tail);
        }
        return;
    }

    threadgroup uint s_hist[kQsaTopkHistBins];
    threadgroup uint s_chunk_sum[256];

    device uint* gh = static_cast<device uint*>(a.p[4]) + ulong(qi) * ulong(kQsaTopkHistBins);
    for (uint i = tid; i < uint(kQsaTopkHistBins); i += 256u) {
        const uint c = gh[i];
        s_hist[i] = c;
        gh[i] = 0u;  // Reset immediately so g_hist is guaranteed clean for the next invocation.
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Chunk c=tid sums 16 bins in descending bin order: [(255-tid)*16 .. (255-tid)*16 + 15].
    const uint base_bin = (255u - tid) * 16u;
    uint csum = 0u;
    for (uint k = 0u; k < 16u; ++k) {
        csum += s_hist[base_bin + k];
    }
    s_chunk_sum[tid] = csum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint cum = 0u;
        uint target_chunk = 255u;
        for (uint c = 0u; c < 256u; ++c) {
            const uint h = s_chunk_sum[c];
            if (cum + h >= uint(top_blocks)) {
                target_chunk = c;
                break;
            }
            cum += h;
        }
        uint thr12 = 0u;
        uint eq12 = 0u;
        const int b_hi = int((255u - target_chunk) * 16u + 15u);
        const int b_lo = int((255u - target_chunk) * 16u);
        for (int d = b_hi; d >= b_lo; --d) {
            const uint h = s_hist[d];
            if (cum + h >= uint(top_blocks)) {
                thr12 = uint(d);
                eq12 = h;
                break;
            }
            cum += h;
        }
        st[0] = thr12;
        st[1] = cum;
        st[2] = eq12;
        st[3] = 0u;  // out_cnt
        st[4] = 0u;  // cand_cnt
        st[5] = (eq12 <= uint(kQsaTopkMaxCand)) ? 1u : 2u;  // 1=fast candidates, 2=adversarial fallback
        st[6] = uint(nv);
        st[7] = uint(n_tail);
    }
}

// K3: 64 TGs per row scan scores once in parallel to gather (> thr12) into tmp_sel and
// (== thr12) into cand_key/cand_idx (fast path mode == 1 only).
// Grid: {64, rows, 1}, Threads: 256.
kernel void q4_qsa_topk_p3_collect(constant QsaTopkArgs& a [[buffer(0)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const int score_stride = a.n[0];
    const int n_parts = a.n[5];
    const uint part = group.x;
    const uint qi = group.y;

    device uint* st = static_cast<device uint*>(a.p[5]) + ulong(qi) * ulong(kQsaTopkStateWords);
    if (st[5] != 1u) return;

    const uint thr12 = st[0];
    const int nv = int(st[6]);
    const int slice = (nv + n_parts - 1) / n_parts;
    const int b_start = int(part) * slice;
    const int b_end = min(b_start + slice, nv);
    if (b_start >= b_end) return;

    threadgroup uint s_w_gt[8];
    threadgroup uint s_w_eq[8];
    threadgroup uint s_base_gt;
    threadgroup uint s_base_eq;

    const uint warp = tid >> 5u;
    const uint lane_mask = (1u << lane) - 1u;

    device const float* sc = static_cast<device const float*>(a.p[0]) + ulong(qi) * ulong(score_stride);
    device atomic_uint* a_out_cnt = reinterpret_cast<device atomic_uint*>(&st[3]);
    device atomic_uint* a_cand_cnt = reinterpret_cast<device atomic_uint*>(&st[4]);
    device uint* my_cand_key = static_cast<device uint*>(a.p[6]) + ulong(qi) * ulong(kQsaTopkMaxCand);
    device int* my_cand_idx = static_cast<device int*>(a.p[7]) + ulong(qi) * ulong(kQsaTopkMaxCand);
    device int* my_tmp_sel = static_cast<device int*>(a.p[8]) + ulong(qi) * ulong(kQsaTopkMaxTopBlocks);

    for (int b_base = b_start; b_base < b_end; b_base += 256) {
        const int b = b_base + int(tid);
        const bool valid = (b < b_end);
        const uint k = valid ? qsa_order_key(sc[b]) : 0u;
        const uint bin = k >> 20u;
        const bool is_gt = valid && (bin > thr12);
        const bool is_eq = valid && (bin == thr12);

        const uint m_gt = qsa_ballot_32(is_gt);
        const uint m_eq = qsa_ballot_32(is_eq);
        const uint l_gt = popcount(m_gt & lane_mask);
        const uint l_eq = popcount(m_eq & lane_mask);
        if (lane == 0u) {
            s_w_gt[warp] = popcount(m_gt);
            s_w_eq[warp] = popcount(m_eq);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint ag = 0u, ae = 0u;
            for (uint w = 0u; w < 8u; ++w) {
                const uint g = s_w_gt[w];
                const uint e = s_w_eq[w];
                s_w_gt[w] = ag;
                s_w_eq[w] = ae;
                ag += g;
                ae += e;
            }
            s_base_gt = (ag != 0u) ? atomic_fetch_add_explicit(a_out_cnt, ag, memory_order_relaxed) : 0u;
            s_base_eq = (ae != 0u) ? atomic_fetch_add_explicit(a_cand_cnt, ae, memory_order_relaxed) : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (is_gt) {
            my_tmp_sel[s_base_gt + s_w_gt[warp] + l_gt] = b;
        } else if (is_eq) {
            const uint pos_eq = s_base_eq + s_w_eq[warp] + l_eq;
            my_cand_key[pos_eq] = k;
            my_cand_idx[pos_eq] = b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// K4: 1 TG per row finishes exact 32-bit radix selection, smallest-index tie breaking,
// ascending sort, block expansion, and tail append. Handles both mode == 1 (fast candidates)
// and mode == 2 (adversarial > 8192 eq12 overflow fallback).
// Grid: {rows, 1, 1}, Threads: 256.
kernel void q4_qsa_topk_p4_finish(constant QsaTopkArgs& a [[buffer(0)]],
                                  uint qi [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    device const uint* st = static_cast<device const uint*>(a.p[5]) + ulong(qi) * ulong(kQsaTopkStateWords);
    const uint mode = st[5];
    if (mode == 0u) return;

    const int score_stride = a.n[0];
    const int sel_cap = a.n[1];
    const int top_blocks = a.n[2];
    const int idx_block = a.n[3];

    const uint thr12 = st[0];
    const int above12 = int(st[1]);
    const int cand_cnt = int(st[4]);
    const int nv = int(st[6]);
    const int n_tail = int(st[7]);

    device int* out = static_cast<device int*>(a.p[1]) + ulong(qi) * ulong(sel_cap);
    device int* sel_count = static_cast<device int*>(a.p[2]);

    threadgroup atomic_uint hist[256];
    threadgroup int s_ids[kQsaTopkMaxTopBlocks];
    threadgroup int s_a[256];
    threadgroup int s_b[256];
    threadgroup int s_digit;
    threadgroup int s_above;
    threadgroup int s_eq_total;
    threadgroup atomic_uint s_write_pos;

    constexpr int kShifts[3] = {12, 4, 0};
    constexpr uint kMasks[3] = {255u, 255u, 15u};
    constexpr uint kHiMasks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};

    if (mode == 2u) {
        // Adversarial fallback (eq12_cnt > 8192, e.g. all-equal scores): resolve remaining 20 bits
        // directly over sc[0..nv-1] with warp-coalesced histograms, then emit in ascending b order.
        device const float* sc = static_cast<device const float*>(a.p[0]) + ulong(qi) * ulong(score_stride);
        uint prefix = thr12 << 20u;
        int above = above12;

        for (int pass = 0; pass < 3; ++pass) {
            const int shift = kShifts[pass];
            const uint mask = kMasks[pass];
            const uint hi_mask = kHiMasks[pass];

            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int b_base = 0; b_base < nv; b_base += 256) {
                const int b = b_base + int(tid);
                const bool in_range = (b < nv);
                const uint k = in_range ? qsa_order_key(sc[b]) : 0u;
                const bool valid = in_range && ((k & hi_mask) == prefix);
                const uint bin = valid ? ((k >> uint(shift)) & mask) : 0xffffffffu;

                uint active = qsa_ballot_32(valid);
                while (active != 0u) {
                    const uint leader = ctz(active);
                    const uint target = simd_shuffle(bin, ushort(leader));
                    const uint match = qsa_ballot_32(valid && (bin == target)) & active;
                    if (lane == leader) {
                        atomic_fetch_add_explicit(&hist[target], popcount(match), memory_order_relaxed);
                    }
                    active &= ~match;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                int cum = above;
                int d = int(mask);
                for (; d > 0; --d) {
                    const int h = int(atomic_load_explicit(&hist[d], memory_order_relaxed));
                    if (cum + h >= top_blocks) break;
                    cum += h;
                }
                s_digit = d;
                s_above = cum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix |= uint(s_digit) << uint(shift);
            above = s_above;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint thr = prefix;
        const int eq_budget = top_blocks - above;
        const int per = (nv + 255) / 256;
        const int b0 = int(tid) * per;
        const int b1 = min(b0 + per, nv);

        int gt = 0, eq = 0;
        for (int b = b0; b < b1; ++b) {
            const uint k = qsa_order_key(sc[b]);
            if (k > thr) ++gt;
            else if (k == thr) ++eq;
        }
        s_a[tid] = gt;
        s_b[tid] = eq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            int ag = 0, ae = 0;
            for (int i = 0; i < 256; ++i) {
                const int g = s_a[i], e = s_b[i];
                s_a[i] = ag;
                s_b[i] = ae;
                ag += g;
                ae += e;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int my_eq = clamp(eq_budget - s_b[tid], 0, eq);
        const int sel_blocks = gt + my_eq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_a[tid] = sel_blocks;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            int acc = 0;
            for (int i = 0; i < 256; ++i) {
                const int c = s_a[i];
                s_a[i] = acc;
                acc += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int wpos = s_a[tid] * idx_block;
        int eq_left = my_eq;
        for (int b = b0; b < b1; ++b) {
            const uint k = qsa_order_key(sc[b]);
            if (k > thr) {
                for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
            } else if (k == thr && eq_left > 0) {
                --eq_left;
                for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
            }
        }
        const int total_sel = top_blocks * idx_block;
        for (int t = int(tid); t < n_tail; t += 256) {
            out[total_sel + t] = nv * idx_block + t;
        }
        if (tid == 0u) sel_count[qi] = total_sel + n_tail;
        return;
    }

    // Fast path (mode == 1): resolve remaining 20 bits over <= 8192 collected candidates.
    device const uint* my_cand_key = static_cast<device const uint*>(a.p[6]) + ulong(qi) * ulong(kQsaTopkMaxCand);
    device const int* my_cand_idx = static_cast<device const int*>(a.p[7]) + ulong(qi) * ulong(kQsaTopkMaxCand);
    device const int* my_tmp_sel = static_cast<device const int*>(a.p[8]) + ulong(qi) * ulong(kQsaTopkMaxTopBlocks);

    uint prefix = thr12 << 20u;
    int above = above12;

    for (int pass = 0; pass < 3; ++pass) {
        const int shift = kShifts[pass];
        const uint mask = kMasks[pass];
        const uint hi_mask = kHiMasks[pass];

        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i_base = 0; i_base < cand_cnt; i_base += 256) {
            const int i = i_base + int(tid);
            const bool in_range = (i < cand_cnt);
            const uint k = in_range ? my_cand_key[i] : 0u;
            const bool valid = in_range && ((k & hi_mask) == prefix);
            const uint bin = valid ? ((k >> uint(shift)) & mask) : 0xffffffffu;

            uint active = qsa_ballot_32(valid);
            while (active != 0u) {
                const uint leader = ctz(active);
                const uint target = simd_shuffle(bin, ushort(leader));
                const uint match = qsa_ballot_32(valid && (bin == target)) & active;
                if (lane == leader) {
                    atomic_fetch_add_explicit(&hist[target], popcount(match), memory_order_relaxed);
                }
                active &= ~match;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            int cum = above;
            int d = int(mask);
            int eq_h = 0;
            for (; d > 0; --d) {
                const int h = int(atomic_load_explicit(&hist[d], memory_order_relaxed));
                if (cum + h >= top_blocks) {
                    eq_h = h;
                    break;
                }
                cum += h;
            }
            if (d == 0) {
                eq_h = int(atomic_load_explicit(&hist[0], memory_order_relaxed));
            }
            s_digit = d;
            s_above = cum;
            s_eq_total = eq_h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= uint(s_digit) << uint(shift);
        above = s_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thr = prefix;
    const int eq_budget = top_blocks - above;
    const int eq_total = s_eq_total;

    // Exact tie-breaking on k == thr: pick the eq_budget smallest block indices b (all b are unique).
    uint b_thr = 0xffffffffu;
    if (eq_budget < eq_total) {
        uint b_prefix = 0u;
        int below = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint hi_mask = (shift == 24) ? 0u : (0xffffffffu << uint(shift + 8));
            for (int i_base = 0; i_base < cand_cnt; i_base += 256) {
                const int i = i_base + int(tid);
                const bool in_range = (i < cand_cnt);
                const uint k = in_range ? my_cand_key[i] : 0u;
                const uint ub = in_range ? uint(my_cand_idx[i]) : 0u;
                const bool valid = in_range && (k == thr) && ((ub & hi_mask) == b_prefix);
                const uint bin = valid ? ((ub >> uint(shift)) & 255u) : 0xffffffffu;

                uint active = qsa_ballot_32(valid);
                while (active != 0u) {
                    const uint leader = ctz(active);
                    const uint target = simd_shuffle(bin, ushort(leader));
                    const uint match = qsa_ballot_32(valid && (bin == target)) & active;
                    if (lane == leader) {
                        atomic_fetch_add_explicit(&hist[target], popcount(match), memory_order_relaxed);
                    }
                    active &= ~match;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                int cum = below;
                int d = 0;
                for (; d < 255; ++d) {
                    const int h = int(atomic_load_explicit(&hist[d], memory_order_relaxed));
                    if (cum + h >= eq_budget) break;
                    cum += h;
                }
                s_digit = d;
                s_above = cum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            b_prefix |= uint(s_digit) << uint(shift);
            below = s_above;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        b_thr = b_prefix;
    }

    // Gather all top_blocks selected IDs into s_ids[0..top_blocks-1].
    for (int i = int(tid); i < above12; i += 256) {
        s_ids[i] = my_tmp_sel[i];
    }
    if (tid == 0u) {
        atomic_store_explicit(&s_write_pos, uint(above12), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane_mask = (1u << lane) - 1u;
    for (int i_base = 0; i_base < cand_cnt; i_base += 256) {
        const int i = i_base + int(tid);
        bool take = false;
        int bid = 0;
        if (i < cand_cnt) {
            const uint k = my_cand_key[i];
            bid = my_cand_idx[i];
            take = (k > thr) || (k == thr && uint(bid) <= b_thr);
        }
        const uint m = qsa_ballot_32(take);
        uint wbase = 0u;
        if (lane == 0u && m != 0u) {
            wbase = atomic_fetch_add_explicit(&s_write_pos, popcount(m), memory_order_relaxed);
        }
        wbase = simd_shuffle(wbase, 0u);
        if (take) {
            s_ids[wbase + popcount(m & lane_mask)] = bid;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pad s_ids up to next power-of-2 (<= 2048) with INT_MAX and run in-place parallel bitonic sort.
    uint sort_n = 1u;
    uint log_n = 0u;
    while (sort_n < uint(top_blocks)) {
        sort_n <<= 1u;
        ++log_n;
    }
    for (uint i = uint(top_blocks) + tid; i < sort_n; i += 256u) {
        s_ids[i] = 0x7fffffff;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_n = sort_n >> 1u;
    for (uint size_sh = 1u; size_sh <= log_n; ++size_sh) {
        const uint size = 1u << size_sh;
        for (int stride_sh = int(size_sh) - 1; stride_sh >= 0; --stride_sh) {
            const uint stride = 1u << uint(stride_sh);
            const uint stride_mask = stride - 1u;
            for (uint p_idx = tid; p_idx < half_n; p_idx += 256u) {
                const uint block_id = p_idx >> uint(stride_sh);
                const uint offset = p_idx & stride_mask;
                const uint lo = (block_id << (uint(stride_sh) + 1u)) | offset;
                const uint hi = lo + stride;
                const bool ascending = ((lo & size) == 0u);
                const int a_val = s_ids[lo];
                const int b_val = s_ids[hi];
                if (ascending ? (a_val > b_val) : (a_val < b_val)) {
                    s_ids[lo] = b_val;
                    s_ids[hi] = a_val;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Coalesced expansion of ascending block IDs into token positions + tail tokens.
    const int total_sel = top_blocks * idx_block;
    if (idx_block == 4) {
        for (int j = int(tid); j < total_sel; j += 256) {
            out[j] = (s_ids[j >> 2] << 2) + (j & 3);
        }
    } else if (idx_block == 1) {
        for (int j = int(tid); j < total_sel; j += 256) {
            out[j] = s_ids[j];
        }
    } else {
        for (int j = int(tid); j < total_sel; j += 256) {
            const int bi = j / idx_block;
            const int ci = j - bi * idx_block;
            out[j] = s_ids[bi] * idx_block + ci;
        }
    }
    for (int t = int(tid); t < n_tail; t += 256) {
        out[total_sel + t] = nv * idx_block + t;
    }
    if (tid == 0u) {
        sel_count[qi] = total_sel + n_tail;
    }
}

// ============================================================================
// Sub-2: 4-Block ILP/MLP FP32 QSA Indexer Scoring (idx_dim == 128)
// ============================================================================

template <int FIXED_HEADS>
kernel void q4_qsa_score_decode_4b_impl(constant QsaScoreArgs& a [[buffer(0)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    const int score_stride = a.n[0];
    const int max_blocks = a.n[1];
    const int idx_heads = (FIXED_HEADS > 0) ? FIXED_HEADS : a.n[2];
    const int idx_block = a.n[4];

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const int b0 = int(group.x * 32u + warp * 4u);
    const int t = int(group.y);
    if (b0 >= max_blocks) return;

    device const long* at = static_cast<device const long*>(a.p[3]);
    device float* score = static_cast<device float*>(a.p[2]);
    const long p = (at ? at[0] : a.pos) + long(t);
    const long nv = (p + 1l) / long(idx_block);
    const ulong row_off = ulong(t) * ulong(score_stride);

    // Causal early-out: entire 4-block group is >= nv -> never read idx_q or idx_pool.
    if (long(b0) >= nv) {
        if (lane == 0u) {
            const int lim = min(4, max_blocks - b0);
            for (int j = 0; j < lim; ++j) {
                score[row_off + ulong(b0 + j)] = -INFINITY;
            }
        }
        return;
    }

    constexpr int kRegH = (FIXED_HEADS > 0) ? FIXED_HEADS : 8;
    device const float* qt = static_cast<device const float*>(a.p[0]) + ulong(t) * ulong(idx_heads * 128);
    float4 q4[kRegH];
#pragma clang loop unroll(full)
    for (int h = 0; h < kRegH; ++h) {
        if (FIXED_HEADS > 0 || h < idx_heads) {
            q4[h] = *reinterpret_cast<device const float4*>(qt + ulong(h) * 128ul + lane * 4u);
        }
    }

    device const float* k_pool = static_cast<device const float*>(a.p[1]);
    const float inv_sqrt_d = rsqrt(128.0f);

    // Fast path (99.9% of warps): issue 4 independent K loads concurrently (4x MLP) and interleave
    // all 4 block dot products + simd_sum across each head.
    if (b0 + 3 < max_blocks && long(b0 + 3) < nv) {
        const ulong loff = lane * 4u;
        const float4 k0 = *reinterpret_cast<device const float4*>(k_pool + ulong(b0 + 0) * 128ul + loff);
        const float4 k1 = *reinterpret_cast<device const float4*>(k_pool + ulong(b0 + 1) * 128ul + loff);
        const float4 k2 = *reinterpret_cast<device const float4*>(k_pool + ulong(b0 + 2) * 128ul + loff);
        const float4 k3 = *reinterpret_cast<device const float4*>(k_pool + ulong(b0 + 3) * 128ul + loff);

        float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
#pragma clang loop unroll(full)
        for (int h = 0; h < kRegH; ++h) {
            if (FIXED_HEADS > 0 || h < idx_heads) {
                const float4 qh = q4[h];
                const float d0 = simd_sum(dot(k0, qh));
                const float d1 = simd_sum(dot(k1, qh));
                const float d2 = simd_sum(dot(k2, qh));
                const float d3 = simd_sum(dot(k3, qh));
                tot0 += (d0 > 0.0f ? d0 : 0.0f);
                tot1 += (d1 > 0.0f ? d1 : 0.0f);
                tot2 += (d2 > 0.0f ? d2 : 0.0f);
                tot3 += (d3 > 0.0f ? d3 : 0.0f);
            }
        }
        if (lane == 0u) {
            score[row_off + ulong(b0 + 0)] = tot0 * inv_sqrt_d;
            score[row_off + ulong(b0 + 1)] = tot1 * inv_sqrt_d;
            score[row_off + ulong(b0 + 2)] = tot2 * inv_sqrt_d;
            score[row_off + ulong(b0 + 3)] = tot3 * inv_sqrt_d;
        }
        return;
    }

    // Boundary warp: per-block bounds & causal guard, never touches idx_pool[b] for b >= nv.
    for (int j = 0; j < 4; ++j) {
        const int b = b0 + j;
        if (b >= max_blocks) break;
        if (long(b) >= nv) {
            if (lane == 0u) score[row_off + ulong(b)] = -INFINITY;
            continue;
        }
        const float4 kb = *reinterpret_cast<device const float4*>(k_pool + ulong(b) * 128ul + lane * 4u);
        float total = 0.0f;
#pragma clang loop unroll(full)
        for (int h = 0; h < kRegH; ++h) {
            if (FIXED_HEADS > 0 || h < idx_heads) {
                const float d = simd_sum(dot(kb, q4[h]));
                total += (d > 0.0f ? d : 0.0f);
            }
        }
        if (lane == 0u) score[row_off + ulong(b)] = total * inv_sqrt_d;
    }
}

template [[host_name("q4_qsa_score_decode_4b_h4")]]
kernel decltype(q4_qsa_score_decode_4b_impl<4>) q4_qsa_score_decode_4b_impl<4>;

template [[host_name("q4_qsa_score_decode_4b_gen")]]
kernel decltype(q4_qsa_score_decode_4b_impl<0>) q4_qsa_score_decode_4b_impl<0>;

// ============================================================================
// Sub-3: Higher-Occupancy Vectorized QSA Split-K Attend (Q8_0, dim == 256, G <= 8)
// ============================================================================

// Chunk size = 32 (doubles active TGs vs kQsaChunk=64), ~6.2 KiB TGSM (half of original 12.5 KiB),
// register-cached Q slice per lane, 4x MLP K gather on full chunks, and 4x unrolled V gather.
// Grid: {n_chunks, n_kv, rows}, Threads: 256.
kernel void q4_qsa_attend_split_fast_q8_8(constant QsaAttendArgs& a [[buffer(0)]],
                                          uint3 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half sq[8][256];            // 4,096 B
    threadgroup float sp[8][kQsaChunkFast]; // 1,024 B
    threadgroup float spt[kQsaChunkFast][8];// 1,024 B
    threadgroup int scell[kQsaChunkFast];   //   128 B
    // Total TGSM = 6,272 B (~6.1 KiB)

    const int sel_cap = a.n[0];
    const int n_chunks = a.n[1];
    const int n_head = a.n[3];
    const int n_kv = a.n[4];
    const int ring = a.n[5];
    const float scale = a.scale;

    const int chunk = int(group.x);
    const int kvh = int(group.y);
    const int qi = int(group.z);
    const int G = n_head / n_kv;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    device const int* sel_ids = static_cast<device const int*>(a.p[5]);
    device const int* sel_count = static_cast<device const int*>(a.p[6]);
    device float* part_acc = static_cast<device float*>(a.p[7]);
    device float* part_m = static_cast<device float*>(a.p[8]);
    device float* part_l = static_cast<device float*>(a.p[9]);

    const int n_ids = sel_count[qi];
    const int c0 = chunk * kQsaChunkFast;
    const int n_here = min(kQsaChunkFast, n_ids - c0);

    const ulong ml_base = (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * ulong(n_chunks) + ulong(chunk);
    if (n_here <= 0) {
        if (int(tid) < G) {
            part_m[ml_base + ulong(tid) * ulong(n_chunks)] = -FLT_MAX;
            part_l[ml_base + ulong(tid) * ulong(n_chunks)] = 0.0f;
        }
        return;
    }

    // Coalesced load of Q [G, 256] into half TGSM (clamped to half finite range).
    device const float* q_base = static_cast<device const float*>(a.p[0]) +
                                 (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * 256ul;
    const int q_total = G * 256;
    for (int i = int(tid); i < q_total; i += 256) {
        sq[i >> 8][i & 255] = half(clamp(q_base[i], -kQsaHalfMax, kQsaHalfMax));
    }
    if (int(tid) < kQsaChunkFast) {
        int cell = (int(tid) < n_here) ? sel_ids[ulong(qi) * ulong(sel_cap) + ulong(c0 + int(tid))] : -1;
        if (cell >= 0 && ring > 0) cell %= ring;
        scell[tid] = cell;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1: Q * K^T (dim == 256 => each lane owns 8 fixed elements d0 = lane * 8).
    // Cache this lane's 8 half Q values per head in registers once across all keys in the chunk.
    const uint d0 = lane * 8u;
    half4 qh0[8];
    half4 qh1[8];
#pragma clang loop unroll(full)
    for (int h = 0; h < 8; ++h) {
        if (h < G) {
            qh0[h] = *reinterpret_cast<threadgroup const half4*>(&sq[h][d0]);
            qh1[h] = *reinterpret_cast<threadgroup const half4*>(&sq[h][d0 + 4u]);
        }
    }

    const ulong k_cs = a.kv_rs;
    const ulong k_ss = k_cs >> 5;
    device const char* k_codes = static_cast<device const char*>(a.p[1]) + ulong(kvh * 256) + ulong(d0);
    device const half* k_scales = static_cast<device const half*>(a.p[2]) + ulong(kvh * 8 + int(d0 >> 5));

    if (n_here == kQsaChunkFast) {
        // Full chunk (99% of chunks): issue all 4 K rows for this warp concurrently (4x MLP).
        const ulong r0 = ulong(scell[warp + 0u]);
        const ulong r1 = ulong(scell[warp + 8u]);
        const ulong r2 = ulong(scell[warp + 16u]);
        const ulong r3 = ulong(scell[warp + 24u]);

        const packed_char4 c00 = *reinterpret_cast<device const packed_char4*>(k_codes + r0 * k_cs);
        const packed_char4 c01 = *reinterpret_cast<device const packed_char4*>(k_codes + r0 * k_cs + 4ul);
        const float sc0 = float(k_scales[r0 * k_ss]);

        const packed_char4 c10 = *reinterpret_cast<device const packed_char4*>(k_codes + r1 * k_cs);
        const packed_char4 c11 = *reinterpret_cast<device const packed_char4*>(k_codes + r1 * k_cs + 4ul);
        const float sc1 = float(k_scales[r1 * k_ss]);

        const packed_char4 c20 = *reinterpret_cast<device const packed_char4*>(k_codes + r2 * k_cs);
        const packed_char4 c21 = *reinterpret_cast<device const packed_char4*>(k_codes + r2 * k_cs + 4ul);
        const float sc2 = float(k_scales[r2 * k_ss]);

        const packed_char4 c30 = *reinterpret_cast<device const packed_char4*>(k_codes + r3 * k_cs);
        const packed_char4 c31 = *reinterpret_cast<device const packed_char4*>(k_codes + r3 * k_cs + 4ul);
        const float sc3 = float(k_scales[r3 * k_ss]);

        const float4 k00 = float4(c00[0], c00[1], c00[2], c00[3]) * sc0;
        const float4 k01 = float4(c01[0], c01[1], c01[2], c01[3]) * sc0;
        const float4 k10 = float4(c10[0], c10[1], c10[2], c10[3]) * sc1;
        const float4 k11 = float4(c11[0], c11[1], c11[2], c11[3]) * sc1;
        const float4 k20 = float4(c20[0], c20[1], c20[2], c20[3]) * sc2;
        const float4 k21 = float4(c21[0], c21[1], c21[2], c21[3]) * sc2;
        const float4 k30 = float4(c30[0], c30[1], c30[2], c30[3]) * sc3;
        const float4 k31 = float4(c31[0], c31[1], c31[2], c31[3]) * sc3;

#pragma clang loop unroll(full)
        for (int h = 0; h < 8; ++h) {
            if (h < G) {
                const float4 q0 = float4(qh0[h]);
                const float4 q1 = float4(qh1[h]);
                const float s0 = simd_sum(dot(k00, q0) + dot(k01, q1));
                const float s1 = simd_sum(dot(k10, q0) + dot(k11, q1));
                const float s2 = simd_sum(dot(k20, q0) + dot(k21, q1));
                const float s3 = simd_sum(dot(k30, q0) + dot(k31, q1));
                if (lane == 0u) {
                    sp[h][warp + 0u]  = s0 * scale;
                    sp[h][warp + 8u]  = s1 * scale;
                    sp[h][warp + 16u] = s2 * scale;
                    sp[h][warp + 24u] = s3 * scale;
                }
            }
        }
    } else {
        for (int c = int(warp); c < n_here; c += 8) {
            const ulong row = ulong(scell[c]);
            const packed_char4 c0 = *reinterpret_cast<device const packed_char4*>(k_codes + row * k_cs);
            const packed_char4 c1 = *reinterpret_cast<device const packed_char4*>(k_codes + row * k_cs + 4ul);
            const float sc = float(k_scales[row * k_ss]);
            const float4 kf0 = float4(c0[0], c0[1], c0[2], c0[3]) * sc;
            const float4 kf1 = float4(c1[0], c1[1], c1[2], c1[3]) * sc;
#pragma clang loop unroll(full)
            for (int h = 0; h < 8; ++h) {
                if (h < G) {
                    const float s = simd_sum(dot(kf0, float4(qh0[h])) + dot(kf1, float4(qh1[h])));
                    if (lane == 0u) sp[h][c] = s * scale;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Chunk-local softmax (1 lane per key since kQsaChunkFast == 32 == simd_width).
    if (int(warp) < G) {
        const int h = int(warp);
        const float s0 = (int(lane) < n_here) ? sp[h][lane] : -FLT_MAX;
        const float m = simd_max(s0);
        const float w0 = (int(lane) < n_here) ? exp(s0 - m) : 0.0f;
        const float l = simd_sum(w0);
        if (int(lane) < n_here) spt[lane][h] = w0;
        if (lane == 0u) {
            part_m[ml_base + ulong(h) * ulong(n_chunks)] = m;
            part_l[ml_base + ulong(h) * ulong(n_chunks)] = l;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: 4x unrolled V gather & accumulation (dim == 256 => 1 thread per output dim tid).
    const ulong v_cs = a.v_rs;
    const ulong v_ss = v_cs >> 5;
    device const char* v_codes = static_cast<device const char*>(a.p[3]) + ulong(kvh * 256 + int(tid));
    device const half* v_scales = static_cast<device const half*>(a.p[4]) + ulong(kvh * 8 + (int(tid) >> 5));

    float acc[8];
#pragma clang loop unroll(full)
    for (int h = 0; h < 8; ++h) acc[h] = 0.0f;

    int c = 0;
    for (; c + 3 < n_here; c += 4) {
        const ulong r0 = ulong(scell[c + 0]);
        const ulong r1 = ulong(scell[c + 1]);
        const ulong r2 = ulong(scell[c + 2]);
        const ulong r3 = ulong(scell[c + 3]);

        const float v0 = float(v_codes[r0 * v_cs]) * float(v_scales[r0 * v_ss]);
        const float v1 = float(v_codes[r1 * v_cs]) * float(v_scales[r1 * v_ss]);
        const float v2 = float(v_codes[r2 * v_cs]) * float(v_scales[r2 * v_ss]);
        const float v3 = float(v_codes[r3 * v_cs]) * float(v_scales[r3 * v_ss]);

#pragma clang loop unroll(full)
        for (int h = 0; h < 8; ++h) {
            if (h < G) {
                float ah = acc[h];
                ah = fma(spt[c + 0][h], v0, ah);
                ah = fma(spt[c + 1][h], v1, ah);
                ah = fma(spt[c + 2][h], v2, ah);
                ah = fma(spt[c + 3][h], v3, ah);
                acc[h] = ah;
            }
        }
    }
    for (; c < n_here; ++c) {
        const ulong r0 = ulong(scell[c]);
        const float v0 = float(v_codes[r0 * v_cs]) * float(v_scales[r0 * v_ss]);
#pragma clang loop unroll(full)
        for (int h = 0; h < 8; ++h) {
            if (h < G) acc[h] = fma(spt[c][h], v0, acc[h]);
        }
    }

    for (int h = 0; h < G; ++h) {
        const ulong slot = (ulong(qi) * ulong(n_head) + ulong(kvh * G + h)) * ulong(n_chunks) + ulong(chunk);
        part_acc[slot * 256ul + tid] = acc[h];
    }
}
