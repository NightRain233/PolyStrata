// metal/src/poly/qsa_a10_nvfp4_mpp_v4.metal - Apple10 Ultra Metal 4 MPP V4 Split-K
// multi-sequence NVFP4-G16 QSA decode attention (non-CoW & 2-seg CoW, inline & device-ring).
// Always compiled with fast_math = false (MTL::MathModeSafe) for exact -INFINITY / NaN-free guards.
//
// Features ported from V4 prefill (qsa_attend_a10_nvfp4.metal) to Split-K multi-seq decode:
//   1. Bank-conflict-free sKV stride 264 + sP stride 40 (total TGSM <= 20 KiB)
//   2. 16-byte uint4 KV loads + 1 KiB s_lut[256] byte-LUT NVFP4 dequantization
//   3. Zero-sS register-resident online softmax + 2w/6w warp-specialized QK^T / V-load / merge overlap
//   4. Block-4 2-way 16-lane bitonic merge (8 blocks = 32 tokens/tile) with exact tail/unsorted handoff
//   5. Single-pass per-row sel_ids validation fused into pack_q (zero redundant per-split scans)
//   6. Coalesced float4 part_acc epilogue via sKV_raw alias
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant float kQsaV4Log2E   = 1.4426950408889634f;
constant float kQsaV4Ln2     = 0.6931471805599453f;
constant float kQsaV4HalfMax = 65504.0f;

// ============================================================================
// Host/Device ABI Structs (static_assert verified on both host and device)
// ============================================================================

struct QsaPackQFlagsArgs {
    device const void* q_in;
    device void*       q_out;
    device const void* sel_ids;
    device const void* sel_count;
    device void*       row_flags;
    int                rows;
    int                rows_pad;
    int                n_head;
    int                n_kv;
    int                sel_cap;
    int                pad;
};
static_assert(sizeof(QsaPackQFlagsArgs) == 64, "QsaPackQFlagsArgs size mismatch");

struct QsaA10SeqsGroupDesc {
    device const void* k_data;
    device const void* v_data;
    device const void* pfx_k_data;
    device const void* pfx_v_data;
    int                pfx_len;
    int                row0;
    int                qt;
    int                pad;
};
static_assert(sizeof(QsaA10SeqsGroupDesc) == 48, "QsaA10SeqsGroupDesc size mismatch");

struct QsaA10SeqsQdevArgs {
    device const void* q_h;
    device const void* groups;
    device const void* sel_ids;
    device const void* sel_count;
    device void*       part_acc;
    device void*       part_m;
    device void*       part_l;
    ulong              k_cs;
    ulong              v_cs;
    int                sel_cap;
    int                n_splits;
    int                n_head;
    int                n_kv;
    int                rows;
    int                rows_pad;
    int                n_groups;
    float              scale;
};
static_assert(sizeof(QsaA10SeqsQdevArgs) == 104, "QsaA10SeqsQdevArgs size mismatch");

struct QsaA10SeqsV4Args {
    QsaA10SeqsQdevArgs base;
    device const uint* row_flags;
};
static_assert(sizeof(QsaA10SeqsV4Args) == 112, "QsaA10SeqsV4Args size mismatch");

struct QsaA10SeqsV4InlineArgs {
    QsaA10SeqsQdevArgs  base;
    device const uint*  row_flags;
    QsaA10SeqsGroupDesc inline_groups[64];
};
static_assert(sizeof(QsaA10SeqsV4InlineArgs) == 3184, "QsaA10SeqsV4InlineArgs size mismatch");

inline bool qdev_v4_group_in_bounds(constant QsaA10SeqsV4Args& raw, int gi) {
    return gi < raw.base.n_groups;
}
inline bool qdev_v4_group_in_bounds(constant QsaA10SeqsV4InlineArgs& raw, int gi) {
    return gi < raw.base.n_groups && gi < 64;
}
inline QsaA10SeqsGroupDesc qdev_v4_load_group(constant QsaA10SeqsV4Args& raw, int gi) {
    device const QsaA10SeqsGroupDesc* groups = static_cast<device const QsaA10SeqsGroupDesc*>(raw.base.groups);
    return groups[gi];
}
inline QsaA10SeqsGroupDesc qdev_v4_load_group(constant QsaA10SeqsV4InlineArgs& raw, int gi) {
    return raw.inline_groups[gi];
}

// ============================================================================
// NVFP4-G16 Byte-LUT Decode & 16-Byte Vector Load Helpers
// ============================================================================

inline half qsa_v4_nvfp4_ue4m3_to_half(uchar c) {
    const ushort bits = (c < 0x7Fu) ? ushort(uint(c) << 7u) : ushort(0u);
    return as_type<half>(bits) * half(0x1.0p+8f);
}

struct QsaV4Nv4Grp32 {
    uint4  packed;
    ushort sc2;
};

// 1 KiB TGSM LUT mapping each packed byte -> 2 unscaled FP4 values in [-6.0h, +6.0h].
inline void qsa_v4_init_tlut(threadgroup half2* s_lut, uint tid, uint nth) {
    for (uint b = tid; b < 256u; b += nth) {
        const ushort b0 = ((b & 8u) << 12u) | ((b & 7u) << 9u);
        const ushort b1 = ((b & 0x80u) << 8u) | ((b & 0x70u) << 5u);
        s_lut[b] = half2(as_type<half>(b0) * half(0x1.0p+14f),
                         as_type<half>(b1) * half(0x1.0p+14f));
    }
}

template <bool HAS_COW>
inline void qsa_v4_load_g32(device const uchar* nv4, device const uchar* pfx_nv4, int pfx_len,
                            ulong row_cs, int cell, int kvh, int g32, thread QsaV4Nv4Grp32& d) {
    if (cell < 0) {
        d.packed = uint4(0u);
        d.sc2    = ushort(0u);
        return;
    }
    if constexpr (HAS_COW) {
        const bool in_pfx = (pfx_len > 0 && cell < pfx_len);
        const int  r_idx  = max(0, in_pfx ? cell : (cell - pfx_len));
        device const uchar* pool = in_pfx ? pfx_nv4 : nv4;
        if (pool == nullptr) {
            d.packed = uint4(0u);
            d.sc2    = ushort(0u);
            return;
        }
        device const uchar* b = pool + ulong(r_idx) * row_cs + ulong(kvh) * 144ul;
        d.packed = *reinterpret_cast<device const uint4*>(b + ulong(g32 * 16));
        d.sc2    = *reinterpret_cast<device const ushort*>(b + 128ul + ulong(g32 * 2));
    } else {
        if (nv4 == nullptr) {
            d.packed = uint4(0u);
            d.sc2    = ushort(0u);
            return;
        }
        device const uchar* b = nv4 + ulong(cell) * row_cs + ulong(kvh) * 144ul;
        d.packed = *reinterpret_cast<device const uint4*>(b + ulong(g32 * 16));
        d.sc2    = *reinterpret_cast<device const ushort*>(b + 128ul + ulong(g32 * 2));
    }
}

inline void qsa_v4_store_g32_tlut(QsaV4Nv4Grp32 s, threadgroup half* dst, threadgroup const half2* lut) {
    const half  s0 = qsa_v4_nvfp4_ue4m3_to_half(uchar(s.sc2 & 0xFFu));
    const half  s1 = qsa_v4_nvfp4_ue4m3_to_half(uchar(s.sc2 >> 8u));
    const half4 h0 = half4(lut[s.packed.x & 0xFFu], lut[(s.packed.x >> 8u) & 0xFFu]) * s0;
    const half4 h1 = half4(lut[(s.packed.x >> 16u) & 0xFFu], lut[s.packed.x >> 24u]) * s0;
    const half4 h2 = half4(lut[s.packed.y & 0xFFu], lut[(s.packed.y >> 8u) & 0xFFu]) * s0;
    const half4 h3 = half4(lut[(s.packed.y >> 16u) & 0xFFu], lut[s.packed.y >> 24u]) * s0;
    const half4 h4 = half4(lut[s.packed.z & 0xFFu], lut[(s.packed.z >> 8u) & 0xFFu]) * s1;
    const half4 h5 = half4(lut[(s.packed.z >> 16u) & 0xFFu], lut[s.packed.z >> 24u]) * s1;
    const half4 h6 = half4(lut[s.packed.w & 0xFFu], lut[(s.packed.w >> 8u) & 0xFFu]) * s1;
    const half4 h7 = half4(lut[(s.packed.w >> 16u) & 0xFFu], lut[s.packed.w >> 24u]) * s1;
    threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(dst);
    d4[0] = uint4(as_type<uint2>(h0), as_type<uint2>(h1));
    d4[1] = uint4(as_type<uint2>(h2), as_type<uint2>(h3));
    d4[2] = uint4(as_type<uint2>(h4), as_type<uint2>(h5));
    d4[3] = uint4(as_type<uint2>(h6), as_type<uint2>(h7));
}

// ============================================================================
// Fused Pack-Q + Single-Pass Per-Row sel_ids Validation
// ============================================================================

// Packs float Q[rows, n_head, 256] -> device half Q_h[n_kv, rows_pad, 8, 256] (clamped to FP16),
// zero-padding [rows, rows_pad) and heads [G, 8), and writes row_flags[qi] on kvh == 0:
//   bit 0 = strictly increasing in [0, INT_MAX - 1]
//   bit 1 = full 4-token blocks [0, ni & ~3) are 4-aligned contiguous blocks of 4
// Grid: {rows_pad, n_kv, 1}, Threads: 256.
kernel void q4_qsa_a10_pack_q_with_flags(constant QsaPackQFlagsArgs& a [[buffer(0)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint s_warp_flags[8];
    const int  qi   = int(group.x);
    const int  kvh  = int(group.y);
    const int  G    = a.n_head / a.n_kv;
    const uint h    = uint(tid) >> 5u;
    const uint lane = uint(tid) & 31u;

    device half* dst = static_cast<device half*>(a.q_out) +
                       ((ulong(kvh) * ulong(a.rows_pad) + ulong(qi)) * 8ul + ulong(h)) * 256ul + ulong(lane * 8u);
    if (qi < a.rows && int(h) < G) {
        device const float* src = static_cast<device const float*>(a.q_in) +
                                  (ulong(qi) * ulong(a.n_head) + ulong(kvh * G + int(h))) * 256ul + ulong(lane * 8u);
        const float4 q0 = clamp(*reinterpret_cast<device const float4*>(src),
                                float4(-kQsaV4HalfMax), float4(kQsaV4HalfMax));
        const float4 q1 = clamp(*reinterpret_cast<device const float4*>(src + 4),
                                float4(-kQsaV4HalfMax), float4(kQsaV4HalfMax));
        *reinterpret_cast<device uint4*>(dst) = uint4(as_type<uint2>(half4(q0)), as_type<uint2>(half4(q1)));
    } else {
        *reinterpret_cast<device uint4*>(dst) = uint4(0u);
    }

    // TG-uniform branch: validate sel_ids[qi, 0..ni) once on kvh == 0.
    if (kvh == 0 && qi < a.rows) {
        device const int* ids = static_cast<device const int*>(a.sel_ids) + ulong(qi) * ulong(a.sel_cap);
        const int ni          = clamp(static_cast<device const int*>(a.sel_count)[qi], 0, a.sel_cap);
        const int n_full      = ni & ~3;

        bool local_sorted = true;
        bool local_blk4   = true;
        for (int j = int(tid); j < ni; j += 256) {
            const int v = ids[j];
            if (v < 0 || v == INT_MAX || (j + 1 < ni && v >= ids[j + 1])) {
                local_sorted = false;
                local_blk4   = false;
                break;
            }
            if (local_blk4 && j < n_full) {
                if ((j & 3) == 0) {
                    if ((v & 3) != 0) local_blk4 = false;
                } else {
                    if ((v - 1) != ids[j - 1]) local_blk4 = false;
                }
            }
        }
        const bool ws = simd_all(local_sorted);
        const bool wb = ws && simd_all(local_blk4);
        if (lane == 0u) s_warp_flags[h] = (ws ? 1u : 0u) | (wb ? 2u : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            const uint fl = s_warp_flags[0] & s_warp_flags[1] & s_warp_flags[2] & s_warp_flags[3] &
                            s_warp_flags[4] & s_warp_flags[5] & s_warp_flags[6] & s_warp_flags[7];
            static_cast<device uint*>(a.row_flags)[qi] = fl;
        }
    }
}

// ============================================================================
// Split-K 2-Way Merge Helpers (Block-4 Bitonic Fast Path + Exact Slow Paths)
// ============================================================================

inline int qsa_v4_lower_bound(device const int* arr, int n, int target) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (arr[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

inline int qsa_v4_merge2_warp(device const int* ids0, thread int& p0, int e0,
                              device const int* ids1, thread int& p1, int e1,
                              uint lane,
                              threadgroup int* dst_cells, threadgroup uchar* dst_qmask) {
    const int x  = (p0 + int(lane) < e0) ? ids0[p0 + int(lane)] : INT_MAX;
    const int y  = (p1 + int(lane) < e1) ? ids1[p1 + int(lane)] : INT_MAX;
    const int x0 = simd_shuffle(x, 0u);
    const int y0 = simd_shuffle(y, 0u);
    if (x0 == INT_MAX && y0 == INT_MAX) return 0;

    uint pb = 0u;
    if (simd_shuffle(y, ushort(pb | 16u)) < x) pb |= 16u;
    if (simd_shuffle(y, ushort(pb |  8u)) < x) pb |=  8u;
    if (simd_shuffle(y, ushort(pb |  4u)) < x) pb |=  4u;
    if (simd_shuffle(y, ushort(pb |  2u)) < x) pb |=  2u;
    if (simd_shuffle(y, ushort(pb |  1u)) < x) pb |=  1u;
    const int  rb      = (pb > 0u || y0 < x) ? int(pb + 1u) : 0;
    const int  y_at_rb = simd_shuffle(y, ushort(rb & 31));
    const bool dup_b   = (x != INT_MAX) && (rb < 32) && (y_at_rb == x);

    uint pa = 0u;
    if (simd_shuffle(x, ushort(pa | 16u)) < y) pa |= 16u;
    if (simd_shuffle(x, ushort(pa |  8u)) < y) pa |=  8u;
    if (simd_shuffle(x, ushort(pa |  4u)) < y) pa |=  4u;
    if (simd_shuffle(x, ushort(pa |  2u)) < y) pa |=  2u;
    if (simd_shuffle(x, ushort(pa |  1u)) < y) pa |=  1u;
    const int  ra      = (pa > 0u || x0 < y) ? int(pa + 1u) : 0;
    const int  x_at_ra = simd_shuffle(x, ushort(ra & 31));
    const bool dup_a   = (y != INT_MAX) && (ra < 32) && (x_at_ra == y);

    const uint lane_mask  = (1u << lane) - 1u;
    const uint dup_a_mask = uint(simd_vote::vote_t(simd_ballot(dup_b)));
    const uint dup_b_mask = uint(simd_vote::vote_t(simd_ballot(dup_a)));
    const int  out_a      = int(lane) + rb - int(popcount(dup_a_mask & lane_mask));
    const int  out_b      = ra + int(lane) - int(popcount(dup_b_mask & lane_mask));

    const bool emit_a = (x != INT_MAX) && (out_a < 32);
    const bool emit_b = (y != INT_MAX) && (!dup_a) && (out_b < 32);
    const int  n_a    = int(popcount(uint(simd_vote::vote_t(simd_ballot(emit_a)))));
    const int  n_b    = int(popcount(uint(simd_vote::vote_t(simd_ballot(emit_b)))));
    const int  n_sub  = n_a + n_b;
    if (n_sub == 0) return 0;

    const int my_max   = max(emit_a ? x : -1, emit_b ? y : -1);
    const int last_val = simd_max(my_max);
    p0 += int(popcount(uint(simd_vote::vote_t(simd_ballot(x <= last_val)))));
    p1 += int(popcount(uint(simd_vote::vote_t(simd_ballot(y <= last_val)))));

    int my_tok = -1;
    if (emit_a) { dst_cells[out_a] = x; dst_qmask[out_a] = dup_b ? uchar(3u) : uchar(1u); my_tok = x; }
    if (emit_b) { dst_cells[out_b] = y; dst_qmask[out_b] = uchar(2u); if (my_tok < 0) my_tok = y; }
    const int valid_cell = simd_max(my_tok);
    if (int(lane) >= n_sub) {
        dst_cells[lane] = valid_cell;
        dst_qmask[lane] = uchar(0u);
    }
    return n_sub;
}

inline int qsa_v4_try_merge_blk4_2way_split(device const int* ids0, int e0, thread int& pb0,
                                            device const int* ids1, int e1, thread int& pb1,
                                            int blk4_lim, uint lane,
                                            threadgroup int* dst_cells, threadgroup uchar* dst_qmask,
                                            thread bool& handoff_to_pmerge) {
    constexpr int N_BLK = 8;
    const int nb0 = e0 >> 2, nb1 = e1 >> 2;
    if (pb0 >= nb0 && pb1 >= nb1) {
        handoff_to_pmerge = (blk4_lim != INT_MAX);
        return 0;
    }
    int  key = INT_MAX;
    uint m   = 0u;
    if (int(lane) < N_BLK) {
        const int b = pb0 + int(lane);
        if (b < nb0) {
            const int k = ids0[b << 2];
            if (k < blk4_lim) { key = k; m = 1u; }
        }
    } else if (int(lane) < 2 * N_BLK) {
        const int b = pb1 + (2 * N_BLK - 1 - int(lane));
        if (b < nb1) {
            const int k = ids1[b << 2];
            if (k < blk4_lim) { key = k; m = 2u; }
        }
    }
    const int orig_key = key;
#pragma clang loop unroll(full)
    for (uint s = uint(N_BLK); s >= 1u; s >>= 1u) {
        const int  ok = simd_shuffle_xor(key, ushort(s));
        const uint om = simd_shuffle_xor(m, ushort(s));
        if (((lane & s) == 0u) ? (ok < key) : (ok > key)) { key = ok; m = om; }
    }
    const int  prev_k    = simd_shuffle_up(key, 1u);
    const int  next_k    = simd_shuffle_down(key, 1u);
    const uint next_m    = simd_shuffle_down(m, 1u);
    if (lane + 1u < uint(2 * N_BLK) && next_k == key) m |= next_m;
    const bool is_head   = (lane < uint(2 * N_BLK)) && (key != INT_MAX) && (lane == 0u || key != prev_k);
    const uint head_mask = uint(simd_vote::vote_t(simd_ballot(is_head)));
    const int  n_blks    = min(N_BLK, int(popcount(head_mask)));
    if (n_blks == 0 || (n_blks < N_BLK && blk4_lim != INT_MAX)) {
        handoff_to_pmerge = (blk4_lim != INT_MAX);
        return 0;
    }
    const int  out_blk  = int(popcount(head_mask & ((1u << lane) - 1u)));
    const bool emit     = is_head && (out_blk < N_BLK);
    const int  last_key = simd_max(emit ? key : -1);
    const uint consumed = uint(simd_vote::vote_t(simd_ballot(orig_key <= last_key)));
    const uint q0_mask  = (1u << uint(N_BLK)) - 1u;
    pb0 += int(popcount(consumed & q0_mask));
    pb1 += int(popcount((consumed >> uint(N_BLK)) & q0_mask));
    if (emit) {
        const int base = out_blk << 2;
        *reinterpret_cast<threadgroup int4*>(dst_cells + base)   = int4(key, key + 1, key + 2, key + 3);
        *reinterpret_cast<threadgroup uchar4*>(dst_qmask + base) = uchar4(uchar(m));
    }
    const int n_sub      = n_blks << 2;
    const int first_cell = simd_shuffle(key, 0u);
    if (int(lane) >= n_sub) {
        dst_cells[lane] = first_cell;
        dst_qmask[lane] = uchar(0u);
    }
    return n_sub;
}

static __attribute__((noinline)) int qsa_v4_decode_next_tile_slow(
    bool use_sorted,
    device const int* ids0, int e0,
    device const int* ids1, int e1,
    thread int& st0, thread int& st1, uint lane,
    threadgroup int* dst_cells, threadgroup uchar* dst_qmask)
{
    if (use_sorted) {
        return qsa_v4_merge2_warp(ids0, st0, e0, ids1, st1, e1, lane, dst_cells, dst_qmask);
    }
    // Exact sequential split-K fallback for unsorted / duplicate / negative / INT_MAX IDs.
    // Padding and negative lanes store cell=-1 so qsa_v4_load_g32 skips dummy device reads.
    if (st0 < e0) {
        const int n_sub = min(32, e0 - st0);
        int   my_cell   = -1;
        uchar my_qm     = 0u;
        if (int(lane) < n_sub) {
            const int cell = ids0[st0 + int(lane)];
            if (cell >= 0) { my_cell = cell; my_qm = 1u; }
        }
        dst_cells[lane] = my_cell;
        dst_qmask[lane] = my_qm;
        st0 += n_sub;
        return n_sub;
    }
    if (st1 < e1) {
        const int n_sub = min(32, e1 - st1);
        int   my_cell   = -1;
        uchar my_qm     = 0u;
        if (int(lane) < n_sub) {
            const int cell = ids1[st1 + int(lane)];
            if (cell >= 0) { my_cell = cell; my_qm = 2u; }
        }
        dst_cells[lane] = my_cell;
        dst_qmask[lane] = my_qm;
        st1 += n_sub;
        return n_sub;
    }
    return 0;
}

inline int qsa_v4_decode_next_tile_warp2(bool use_sorted, thread bool& use_blk4,
                                         device const int* ids0, int e0,
                                         device const int* ids1, int e1,
                                         int blk4_lim, thread int& st0, thread int& st1, uint lane,
                                         threadgroup int* dst_cells, threadgroup uchar* dst_qmask) {
    if (use_blk4) {
        bool handoff = false;
        const int n  = qsa_v4_try_merge_blk4_2way_split(ids0, e0, st0, ids1, e1, st1, blk4_lim, lane,
                                                        dst_cells, dst_qmask, handoff);
        if (n > 0) return n;
        if (!handoff) return 0;
        use_blk4 = false;
        st0 <<= 2;
        st1 <<= 2;
    }
    return qsa_v4_decode_next_tile_slow(use_sorted, ids0, e0, ids1, e1, st0, st1, lane,
                                        dst_cells, dst_qmask);
}

// ============================================================================
// V4 Split-K Multi-Sequence NVFP4-G16 Decode Attention Kernel
// ============================================================================

template <bool HAS_COW, typename ArgsT>
kernel void q4_qsa_a10_attend_seqs_v4_kernel(constant ArgsT& raw [[buffer(0)]],
                                             uint3 group [[threadgroup_position_in_grid]],
                                             ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int kM = 16, kNK = 32, SG = 8, NTH = 256, STRIDE_H = 264, P_STRIDE = 40;
    constexpr int kTgsmBytes =
        kNK * STRIDE_H * 2 +
        kM * P_STRIDE * 2 +
        256 * 4 +
        2 * kM * 4 +
        2 * kM * 4 +
        2 * kNK * 4 +
        2 * kNK +
        kM * 4 +
        kM * 4 +
        4 +
        2 * 4;
    static_assert(kTgsmBytes <= 20480, "q4_qsa_a10_attend_seqs_v4_kernel TGSM must stay <= 20 KiB");

    constant QsaA10SeqsQdevArgs& a = raw.base;
    const int gi       = int(group.x);
    const int kvh      = int(group.y);
    const int split_id = int(group.z);
    if (!qdev_v4_group_in_bounds(raw, gi)) return;

    const QsaA10SeqsGroupDesc gd = qdev_v4_load_group(raw, gi);
    const int row0 = gd.row0;
    if (row0 < 0 || row0 >= a.rows || gd.qt < 1) return;
    const int qt_here  = min(gd.qt, min(2, a.rows - row0));
    const int n_head   = a.n_head;
    const int n_kv     = a.n_kv;
    const int G        = n_head / n_kv;
    const int h_base   = kvh * G;
    const int n_splits = a.n_splits;
    const int sel_cap  = a.sel_cap;
    const uint warp    = uint(tid) >> 5u;
    const uint lane    = uint(tid) & 31u;

    device const int* sel_ids   = static_cast<device const int*>(a.sel_ids);
    device const int* sel_count = static_cast<device const int*>(a.sel_count);
    device float*     part_acc  = static_cast<device float*>(a.part_acc);
    device float*     part_m    = static_cast<device float*>(a.part_m);
    device float*     part_l    = static_cast<device float*>(a.part_l);

    const int n0 = clamp(sel_count[row0], 0, sel_cap);
    const int n1 = (qt_here > 1) ? clamp(sel_count[row0 + 1], 0, sel_cap) : 0;
    if (n0 == 0 && n1 == 0) {
        if (tid < 16u) {
            const int q = int(tid) >> 3, h = int(tid) & 7;
            if (q < qt_here && h < G) {
                const ulong slot = (ulong(row0 + q) * ulong(n_head) + ulong(h_base + h)) * ulong(n_splits) + ulong(split_id);
                part_m[slot] = -FLT_MAX;
                part_l[slot] = 0.0f;
            }
        }
        return;
    }

    threadgroup uint4 sKV_raw[(kNK * STRIDE_H) / 8];
    threadgroup uint4 sP_raw[(kM * P_STRIDE) / 8];
    threadgroup half2 s_lut[256];
    threadgroup float s_mp[2 * kM], s_lp[2 * kM];
    alignas(16) threadgroup int   s_cells[2][kNK];
    alignas(4)  threadgroup uchar s_qmask[2][kNK];
    threadgroup float s_alpha[kM], s_l[kM];
    threadgroup uint  s_sg_changed;
    threadgroup int   s_n_sub[2];

    threadgroup half* sKV = reinterpret_cast<threadgroup half*>(sKV_raw);
    threadgroup half* sP  = reinterpret_cast<threadgroup half*>(sP_raw);

    qsa_v4_init_tlut(s_lut, uint(tid), NTH);

    // Read pre-validated per-row flags written once by q4_qsa_a10_pack_q_with_flags.
    const uint rf0        = raw.row_flags[row0];
    const uint rf1        = (qt_here > 1) ? raw.row_flags[row0 + 1] : 3u;
    const uint rf         = rf0 & rf1;
    const bool use_sorted = (rf & 1u) != 0u;
    bool use_blk4         = (rf & 2u) != 0u;

    device const int* ids0 = sel_ids + ulong(row0) * ulong(sel_cap);
    device const int* ids1 = (qt_here > 1) ? (sel_ids + ulong(row0 + 1) * ulong(sel_cap)) : nullptr;
    int st0 = 0, e0 = 0, st1 = 0, e1 = 0;
    int blk4_lim = INT_MAX;

    if (warp == 2u) {
        if (n_splits <= 1) {
            st0 = 0; e0 = n0; st1 = 0; e1 = n1;
        } else if (use_sorted) {
            const bool ref1  = (n1 > n0);
            const int  n_ref = ref1 ? n1 : n0;
            device const int* ids_ref = ref1 ? ids1 : ids0;
            int lo_val = 0, hi_val = INT_MAX;
            if (use_blk4 && (n_ref >> 2) >= n_splits) {
                const int nb_ref = n_ref >> 2;
                const int b_lo   = int((ulong(nb_ref) * ulong(split_id)) / ulong(n_splits));
                const int b_hi   = int((ulong(nb_ref) * ulong(split_id + 1)) / ulong(n_splits));
                lo_val = (split_id == 0) ? 0 : ids_ref[b_lo << 2];
                hi_val = (split_id + 1 >= n_splits) ? INT_MAX : ids_ref[b_hi << 2];
            } else {
                lo_val = (split_id == 0)
                    ? 0 : ids_ref[int((ulong(n_ref) * ulong(split_id)) / ulong(n_splits))];
                hi_val = (split_id + 1 >= n_splits)
                    ? INT_MAX : ids_ref[int((ulong(n_ref) * ulong(split_id + 1)) / ulong(n_splits))];
            }
            int my_p = 0, my_e = 0;
            if (lane == 0u) {
                my_p = (lo_val == 0) ? 0 : qsa_v4_lower_bound(ids0, n0, lo_val);
                my_e = (hi_val == INT_MAX) ? n0 : qsa_v4_lower_bound(ids0, n0, hi_val);
            } else if (lane == 1u && qt_here > 1) {
                my_p = (lo_val == 0) ? 0 : qsa_v4_lower_bound(ids1, n1, lo_val);
                my_e = (hi_val == INT_MAX) ? n1 : qsa_v4_lower_bound(ids1, n1, hi_val);
            }
            st0 = simd_broadcast(my_p, 0u);
            e0  = simd_broadcast(my_e, 0u);
            st1 = simd_broadcast(my_p, 1u);
            e1  = simd_broadcast(my_e, 1u);
        } else {
            st0 = int((ulong(n0) * ulong(split_id)) / ulong(n_splits));
            e0  = int((ulong(n0) * ulong(split_id + 1)) / ulong(n_splits));
            st1 = (qt_here > 1) ? int((ulong(n1) * ulong(split_id)) / ulong(n_splits)) : 0;
            e1  = (qt_here > 1) ? int((ulong(n1) * ulong(split_id + 1)) / ulong(n_splits)) : 0;
        }

        if (use_blk4 && ((st0 & 3) == 0) && ((st1 & 3) == 0)) {
            const int e0_blk   = e0 & ~3;
            const int e1_blk   = e1 & ~3;
            const int tail0    = (e0 > e0_blk) ? ids0[e0_blk] : INT_MAX;
            const int tail1    = (e1 > e1_blk) ? ids1[e1_blk] : INT_MAX;
            const int min_tail = min(tail0, tail1);
            blk4_lim = (min_tail == INT_MAX) ? INT_MAX : (min_tail & ~3);
            st0 >>= 2;
            st1 >>= 2;
        } else {
            use_blk4 = false;
        }

        const int n_first = qsa_v4_decode_next_tile_warp2(use_sorted, use_blk4, ids0, e0, ids1, e1,
                                                          blk4_lim, st0, st1, lane,
                                                          s_cells[0], s_qmask[0]);
        if (lane == 0u) s_n_sub[0] = n_first;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int cur   = 0;
    int n_sub = s_n_sub[0];
    if (n_sub <= 0) {
        if (tid < 16u) {
            const int q = int(tid) >> 3, h = int(tid) & 7;
            if (q < qt_here && h < G) {
                const ulong slot = (ulong(row0 + q) * ulong(n_head) + ulong(h_base + h)) * ulong(n_splits) + ulong(split_id);
                part_m[slot] = -FLT_MAX;
                part_l[slot] = 0.0f;
            }
        }
        return;
    }

    device const uchar* k_nv4     = static_cast<device const uchar*>(gd.k_data);
    device const uchar* v_nv4     = static_cast<device const uchar*>(gd.v_data);
    device const uchar* pfx_k_nv4 = HAS_COW ? static_cast<device const uchar*>(gd.pfx_k_data) : k_nv4;
    device const uchar* pfx_v_nv4 = HAS_COW ? static_cast<device const uchar*>(gd.pfx_v_data) : v_nv4;
    const int   pfx_len           = (HAS_COW && gd.pfx_len > 0) ? gd.pfx_len : 0;
    const ulong k_cs              = a.k_cs;
    const ulong v_cs              = a.v_cs;
    const float scale_log2        = a.scale * kQsaV4Log2E;

    device half* q_h_base = static_cast<device half*>(const_cast<device void*>(a.q_h)) +
                            (ulong(kvh) * ulong(a.rows_pad) + ulong(row0)) * 8ul * 256ul;
    tensor<device half, dextents<int32_t, 2>, tensor_inline>       tQ(q_h_base, dextents<int32_t, 2>(256, kM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>  tKV_f(sKV, dextents<int32_t, 2>(STRIDE_H, kNK));
    auto tKV = tKV_f.template slice<256, kNK>(0, 0);
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>  tP_f(sP, dextents<int32_t, 2>(P_STRIDE, kM));
    auto tP  = tP_f.template slice<kNK, kM>(0, 0);

    constexpr auto d_qk = matmul2d_descriptor(16, 16, 256, false, true, false);
    constexpr auto d_pv = matmul2d_descriptor(kM, 256, kNK, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qk, execution_simdgroup>      op_qk;
    matmul2d<d_pv, execution_simdgroups<SG>> op_pv;
    auto cO = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    float m_run[2] = {-FLT_MAX, -FLT_MAX};
    float l_run[2] = {0.0f, 0.0f};
    const int r0      = int(tid >> 3u);
    const int g32     = int(tid & 7u);
    const int r_extra = (tid >= 192u) ? int((tid - 192u) >> 3u) : 0;
    QsaV4Nv4Grp32 gb, gb_ex;
    int cs_r0 = 0;

    qsa_v4_load_g32<HAS_COW>(k_nv4, pfx_k_nv4, pfx_len, k_cs, s_cells[0][r0], kvh, g32, gb);

    while (n_sub > 0) {
        qsa_v4_store_g32_tlut(gb, sKV + r0 * STRIDE_H + g32 * 32, s_lut);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float reg_sc[8];
        int cs_c0 = 0;
        const int nxt = cur ^ 1;
        if (warp < 2u) {
            auto tK_sg = tKV_f.template slice<256, 16>(0, int(warp) * 16);
            auto cS    = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK_sg), float>();
            op_qk.run(tQ, tK_sg, cS);
            const auto ix0 = cS.get_multidimensional_index(uint16_t(0));
            cs_c0 = int(warp) * 16 + int(ix0[0]);
            cs_r0 = int(ix0[1]);
            const bool ok0  = (cs_r0 < G);
            const bool ok1  = (qt_here > 1) && (cs_r0 < G);
            const uchar4 qm = *reinterpret_cast<threadgroup uchar4*>(s_qmask[cur] + cs_c0);
            reg_sc[0] = (ok0 && cs_c0 + 0 < n_sub && (qm.x & 1u)) ? (cS[0] * scale_log2) : -FLT_MAX;
            reg_sc[1] = (ok0 && cs_c0 + 1 < n_sub && (qm.y & 1u)) ? (cS[1] * scale_log2) : -FLT_MAX;
            reg_sc[2] = (ok0 && cs_c0 + 2 < n_sub && (qm.z & 1u)) ? (cS[2] * scale_log2) : -FLT_MAX;
            reg_sc[3] = (ok0 && cs_c0 + 3 < n_sub && (qm.w & 1u)) ? (cS[3] * scale_log2) : -FLT_MAX;
            reg_sc[4] = (ok1 && cs_c0 + 0 < n_sub && (qm.x & 2u)) ? (cS[4] * scale_log2) : -FLT_MAX;
            reg_sc[5] = (ok1 && cs_c0 + 1 < n_sub && (qm.y & 2u)) ? (cS[5] * scale_log2) : -FLT_MAX;
            reg_sc[6] = (ok1 && cs_c0 + 2 < n_sub && (qm.z & 2u)) ? (cS[6] * scale_log2) : -FLT_MAX;
            reg_sc[7] = (ok1 && cs_c0 + 3 < n_sub && (qm.w & 2u)) ? (cS[7] * scale_log2) : -FLT_MAX;
            float m0 = max(max(reg_sc[0], reg_sc[1]), max(reg_sc[2], reg_sc[3]));
            float m1 = max(max(reg_sc[4], reg_sc[5]), max(reg_sc[6], reg_sc[7]));
            m0 = max(m0, simd_shuffle_xor(m0, 1u)); m0 = max(m0, simd_shuffle_xor(m0, 8u));
            m1 = max(m1, simd_shuffle_xor(m1, 1u)); m1 = max(m1, simd_shuffle_xor(m1, 8u));
            if ((lane & 9u) == 0u) {
                s_mp[int(warp) * 16 + cs_r0]     = m0;
                s_mp[int(warp) * 16 + cs_r0 + 8] = m1;
            }
        } else {
            qsa_v4_load_g32<HAS_COW>(v_nv4, pfx_v_nv4, pfx_len, v_cs, s_cells[cur][r0], kvh, g32, gb);
            if (warp >= 6u) {
                qsa_v4_load_g32<HAS_COW>(v_nv4, pfx_v_nv4, pfx_len, v_cs, s_cells[cur][r_extra], kvh, g32, gb_ex);
            }
            if (warp == 2u) {
                const int nn = qsa_v4_decode_next_tile_warp2(use_sorted, use_blk4, ids0, e0, ids1, e1,
                                                             blk4_lim, st0, st1, lane,
                                                             s_cells[nxt], s_qmask[nxt]);
                if (lane == 0u) s_n_sub[nxt] = nn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (warp >= 2u) {
            qsa_v4_store_g32_tlut(gb, sKV + r0 * STRIDE_H + g32 * 32, s_lut);
            if (warp >= 6u) qsa_v4_store_g32_tlut(gb_ex, sKV + r_extra * STRIDE_H + g32 * 32, s_lut);
        } else {
            bool any_chg = false;
#pragma clang loop unroll(full)
            for (int rr = 0; rr < 2; ++rr) {
                const int   r   = cs_r0 + rr * 8;
                const float mt  = max(s_mp[r], s_mp[16 + r]);
                const bool  ha  = (mt > -FLT_MAX * 0.5f);
                const bool  mov = (m_run[rr] > -FLT_MAX * 0.5f);
                const bool  chg = mov && ha && (mt > m_run[rr]);
                const float mn  = ha ? (mov ? max(m_run[rr], mt) : mt) : m_run[rr];
                const float df  = m_run[rr] - mn;
                const float al  = chg ? ((df > -150.0f) ? metal::fast::exp2(df) : 0.0f) : 1.0f;
                const int   b   = rr * 4;
                const float w0  = (reg_sc[b + 0] > -FLT_MAX * 0.5f && ha) ? metal::fast::exp2(reg_sc[b + 0] - mn) : 0.0f;
                const float w1  = (reg_sc[b + 1] > -FLT_MAX * 0.5f && ha) ? metal::fast::exp2(reg_sc[b + 1] - mn) : 0.0f;
                const float w2  = (reg_sc[b + 2] > -FLT_MAX * 0.5f && ha) ? metal::fast::exp2(reg_sc[b + 2] - mn) : 0.0f;
                const float w3  = (reg_sc[b + 3] > -FLT_MAX * 0.5f && ha) ? metal::fast::exp2(reg_sc[b + 3] - mn) : 0.0f;
                *reinterpret_cast<threadgroup half4*>(sP + r * P_STRIDE + cs_c0) = half4(half(w0), half(w1), half(w2), half(w3));
                float lt = (w0 + w1) + (w2 + w3);
                lt += simd_shuffle_xor(lt, 1u);
                lt += simd_shuffle_xor(lt, 8u);
                m_run[rr] = mn;
                if (ha) l_run[rr] = mov ? fma(l_run[rr], al, lt) : lt;
                if (warp == 0u && (lane & 9u) == 0u) s_alpha[r] = al;
                any_chg |= chg;
            }
            const uint scg = simd_any(any_chg) ? 1u : 0u;
            if (warp == 0u && lane == 0u) s_sg_changed = scg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (s_sg_changed != 0u) {
            const float al0 = s_alpha[int(cO.get_multidimensional_index(uint16_t(0))[1])];
            const float al1 = s_alpha[int(cO.get_multidimensional_index(uint16_t(4))[1])];
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < 16; ++i) cO[i] *= ((i & 4u) == 0u) ? al0 : al1;
        }
        op_pv.run(tP, tKV, cO);

        cur   = nxt;
        n_sub = s_n_sub[cur];
        if (n_sub > 0) {
            qsa_v4_load_g32<HAS_COW>(k_nv4, pfx_k_nv4, pfx_len, k_cs, s_cells[cur][r0], kvh, g32, gb);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Split-K Epilogue: store natural-log part_m, part_l, and coalesced float4 part_acc via sKV_raw alias.
    if (warp < 2u && (lane & 9u) == 0u) {
        s_lp[int(warp) * 16 + cs_r0]     = l_run[0];
        s_lp[int(warp) * 16 + cs_r0 + 8] = l_run[1];
        if (warp == 0u) {
            s_mp[cs_r0]     = m_run[0];
            s_mp[cs_r0 + 8] = m_run[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const int   r       = int(tid);
        const int   q       = r >> 3;
        const int   h       = r & 7;
        const float lt      = s_lp[tid] + s_lp[16u + tid];
        const bool  has_val = (lt > 0.0f);
        s_l[tid]            = has_val ? 1.0f : 0.0f;
        if (q < qt_here && h < G) {
            const ulong slot = (ulong(row0 + q) * ulong(n_head) + ulong(h_base + h)) * ulong(n_splits) + ulong(split_id);
            part_m[slot] = has_val ? (s_mp[tid] * kQsaV4Ln2) : -FLT_MAX;
            part_l[slot] = has_val ? lt : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* sO = reinterpret_cast<threadgroup float*>(sKV_raw);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(sO, dextents<int32_t, 2>(256, 16));
    cO.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx4 = int(tid); idx4 < 16 * 64; idx4 += NTH) {
        const int r  = idx4 >> 6;
        const int d4 = idx4 & 63;
        const int q  = r >> 3;
        const int h  = r & 7;
        if (q < qt_here && h < G && s_l[r] > 0.0f) {
            const ulong slot = (ulong(row0 + q) * ulong(n_head) + ulong(h_base + h)) * ulong(n_splits) + ulong(split_id);
            reinterpret_cast<device float4*>(part_acc + slot * 256ul)[d4] =
                reinterpret_cast<threadgroup float4*>(sO)[idx4];
        }
    }
}

template [[host_name("q4_qsa_a10_attend_seqs_v4")]]
kernel decltype(q4_qsa_a10_attend_seqs_v4_kernel<false, QsaA10SeqsV4Args>)
    q4_qsa_a10_attend_seqs_v4_kernel<false, QsaA10SeqsV4Args>;
template [[host_name("q4_qsa_a10_attend_seqs_v4_cow")]]
kernel decltype(q4_qsa_a10_attend_seqs_v4_kernel<true, QsaA10SeqsV4Args>)
    q4_qsa_a10_attend_seqs_v4_kernel<true, QsaA10SeqsV4Args>;
template [[host_name("q4_qsa_a10_attend_seqs_v4_inline")]]
kernel decltype(q4_qsa_a10_attend_seqs_v4_kernel<false, QsaA10SeqsV4InlineArgs>)
    q4_qsa_a10_attend_seqs_v4_kernel<false, QsaA10SeqsV4InlineArgs>;
template [[host_name("q4_qsa_a10_attend_seqs_v4_cow_inline")]]
kernel decltype(q4_qsa_a10_attend_seqs_v4_kernel<true, QsaA10SeqsV4InlineArgs>)
    q4_qsa_a10_attend_seqs_v4_kernel<true, QsaA10SeqsV4InlineArgs>;
