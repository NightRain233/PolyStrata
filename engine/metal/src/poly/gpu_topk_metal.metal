// metal/src/poly/gpu_topk_metal.metal - Opt-in Metal 3 2-stage exact pigeonhole top-64 logits
// selection kernel (STRATA_POLY_GPU_TOPK=1, default OFF).
//
// Standard Metal 3 compute only (Apple9 + Apple10, no Metal 4 / MPP dependencies).
// Compiled with fast_math=false (MTL::MathModeSafe) for exact IEEE-754 NaN/+Inf/-INFINITY
// classification and bit-exact tie-breaking.
//
// Stage 1 partitions [0, n_vocab) into 32 contiguous 128B-aligned slices per row (256 threads/TG):
//   - Pass 1 computes per-thread finite maximum and flags NaN / +Inf (kTopKNonFinite; -INFINITY is legal).
//   - A 256-element descending bitonic sort over per-thread maxima yields threshold tau = s_max[63].
//     By the pigeonhole principle, >= 64 distinct threads own >= 1 finite element >= tau, so no finite
//     element < tau can belong to the top-64. (If tau == -INFINITY, all finite elements are collected.)
//   - Pass 2 collects finite elements >= tau into a 512-entry TG buffer (overflow sets kTopKOverflow),
//     bitonic-sorts 512 pairs by exact (val desc, id asc), and writes the slice's top-64 to scratch.
// Stage 2 merges the 32 partial TopKRow structs (<= 2,048 entries) per row using the same register-cached
// pigeonhole filter + 512-entry exact bitonic sort to emit the exact global top-64 into `out[row]`.
#include <metal_stdlib>
using namespace metal;

constexpr constant int kTopKCap       = 64;
constexpr constant int kBlocksPerRow  = 32;
constexpr constant int kThreads       = 256;
constexpr constant int kBufCap        = 512;
constexpr constant uint kTopKOverflow  = 1u << 0;
constexpr constant uint kTopKNonFinite = 1u << 1;
constexpr constant uint kTopKHasExpSum = 1u << 2;
constexpr constant int kInt32Max      = 0x7FFFFFFF;

// Byte-for-byte mirror of strata::poly::TopKRow (528 bytes, 16-byte aligned).
struct TopKRow {
    int ids[kTopKCap];
    float vals[kTopKCap];
    int count;
    uint flags;
    float total_exp_sum;
    uint pad;
};
static_assert(sizeof(TopKRow) == 528, "TopKRow size mismatch");

// Mirror of TopKArgs in gpu_topk_metal.cpp (32 bytes); device pointers are Metal gpuAddress values.
struct TopKArgs {
    device void* p[3];
    int n[2];
};

inline bool topk_is_finite_bits(uint bits) {
    return (bits & 0x7F800000u) != 0x7F800000u;
}

inline bool topk_is_neg_inf_bits(uint bits) {
    return bits == 0xFF800000u;
}

inline bool topk_better(float av, int aid, float bv, int bid) {
    return (av != bv) ? (av > bv) : (aid < bid);
}

inline void bitonic_sort_256_desc(threadgroup float* s, int tid) {
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < 128) {
                const int lo_mask = j - 1;
                const int i = ((tid & ~lo_mask) << 1) | (tid & lo_mask);
                const int ixj = i | j;
                const bool desc = ((i & k) == 0);
                const float a = s[i];
                const float b = s[ixj];
                if (desc ? (b > a) : (a > b)) {
                    s[i] = b;
                    s[ixj] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

inline void bitonic_sort_512_desc(threadgroup float* sv, threadgroup int* si, int tid) {
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int lo_mask = j - 1;
            const int i = ((tid & ~lo_mask) << 1) | (tid & lo_mask);
            const int ixj = i | j;
            const bool desc = ((i & k) == 0);
            const float av = sv[i];
            const int aid = si[i];
            const float bv = sv[ixj];
            const int bid = si[ixj];
            if (desc ? topk_better(bv, bid, av, aid) : topk_better(av, aid, bv, bid)) {
                sv[i] = bv;
                si[i] = bid;
                sv[ixj] = av;
                si[ixj] = aid;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void poly_gpu_topk_stage1(constant TopKArgs& a [[buffer(0)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint tid_u [[thread_index_in_threadgroup]]) {
    const int blk = int(tg.x);
    const int row = int(tg.y);
    const int tid = int(tid_u);
    const int n_vocab = a.n[0];

    device const float* logits = static_cast<device const float*>(a.p[0]);
    device TopKRow* part = static_cast<device TopKRow*>(a.p[1]);
    device TopKRow* part_out = part + ulong(row) * ulong(kBlocksPerRow) + ulong(blk);

    // 128-byte aligned (32-float) contiguous slice boundaries covering [0, n_vocab) completely.
    const long chunk = (((long(n_vocab) + long(kBlocksPerRow) - long(1)) / long(kBlocksPerRow) + long(31)) & ~long(31));
    const long s0_64 = long(blk) * chunk;
    const int slice_base = (s0_64 < long(n_vocab)) ? int(s0_64) : n_vocab;
    const long s1_64 = s0_64 + chunk;
    const int slice_end = (s1_64 < long(n_vocab)) ? int(s1_64) : n_vocab;

    if (slice_base >= slice_end) {
        if (tid == 0) {
            part_out->count = 0;
            part_out->flags = 0u;
            part_out->total_exp_sum = 0.0f;
            part_out->pad = 0u;
        }
        return;
    }

    device const float* row_logits = logits + ulong(row) * ulong(n_vocab);

    threadgroup atomic_uint s_flags;
    threadgroup atomic_uint s_cnt;
    threadgroup float s_max[kThreads];
    threadgroup float s_val[kBufCap];
    threadgroup int s_id[kBufCap];

    if (tid == 0) {
        atomic_store_explicit(&s_flags, 0u, memory_order_relaxed);
        atomic_store_explicit(&s_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: per-thread finite maximum and NaN/+Inf detection.
    bool saw_nonfinite = false;
    float local_max = -INFINITY;
    for (int idx = slice_base + tid; idx < slice_end; idx += kThreads) {
        const float v = row_logits[idx];
        const uint bits = as_type<uint>(v);
        if (topk_is_finite_bits(bits)) {
            if (v > local_max) local_max = v;
        } else if (!topk_is_neg_inf_bits(bits)) {
            saw_nonfinite = true;
        }
    }

    if (saw_nonfinite) {
        atomic_fetch_or_explicit(&s_flags, kTopKNonFinite, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint flags = atomic_load_explicit(&s_flags, memory_order_relaxed);
    if ((flags & kTopKNonFinite) != 0u) {
        if (tid == 0) {
            part_out->count = 0;
            part_out->flags = flags;
            part_out->total_exp_sum = 0.0f;
            part_out->pad = 0u;
        }
        return;
    }

    s_max[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bitonic_sort_256_desc(s_max, tid);

    const float block_max = s_max[0];
    const float tau = s_max[kTopKCap - 1];
    const bool collect_all_finite = (tau == -INFINITY);

    // Pass 2: collect every finite element >= tau (or all finite if < 64 threads had finite values),
    // and accumulate exact exp(v - block_max) over all finite logits in the slice with 0 extra HBM reads.
    float local_sum = 0.0f;
    for (int idx = slice_base + tid; idx < slice_end; idx += kThreads) {
        const float v = row_logits[idx];
        const uint bits = as_type<uint>(v);
        if (topk_is_finite_bits(bits)) {
            local_sum += exp(v - block_max);
            if (collect_all_finite || v >= tau) {
                const uint pos = atomic_fetch_add_explicit(&s_cnt, 1u, memory_order_relaxed);
                if (pos < uint(kBufCap)) {
                    s_val[pos] = v;
                    s_id[pos] = idx;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cnt = atomic_load_explicit(&s_cnt, memory_order_relaxed);
    if (cnt > uint(kBufCap)) {
        if (tid == 0) {
            part_out->count = 0;
            part_out->flags = kTopKOverflow;
            part_out->total_exp_sum = 0.0f;
            part_out->pad = 0u;
        }
        return;
    }
    if (cnt == 0u) {
        if (tid == 0) {
            part_out->count = 0;
            part_out->flags = 0u;
            part_out->total_exp_sum = 0.0f;
            part_out->pad = 0u;
        }
        return;
    }

    // Reduce block exp sum across all 256 threads reusing s_max (no longer read after Pass-2 barrier).
    s_max[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int stride = kThreads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_max[tid] += s_max[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float block_exp_sum = s_max[0];

    if (tid_u >= cnt) {
        s_val[tid] = -INFINITY;
        s_id[tid] = kInt32Max;
    }
    if (tid_u + uint(kThreads) >= cnt) {
        s_val[tid + kThreads] = -INFINITY;
        s_id[tid + kThreads] = kInt32Max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bitonic_sort_512_desc(s_val, s_id, tid);

    const int out_cnt = (cnt < uint(kTopKCap)) ? int(cnt) : kTopKCap;
    if (tid < kTopKCap) {
        if (tid < out_cnt) {
            part_out->ids[tid] = s_id[tid];
            part_out->vals[tid] = s_val[tid];
        } else {
            part_out->ids[tid] = -1;
            part_out->vals[tid] = -INFINITY;
        }
    }
    if (tid == 0) {
        const bool has_exp = topk_is_finite_bits(as_type<uint>(block_exp_sum)) && (block_exp_sum > 0.0f);
        part_out->count = out_cnt;
        part_out->total_exp_sum = has_exp ? block_exp_sum : 0.0f;
        part_out->flags = has_exp ? kTopKHasExpSum : 0u;
        part_out->pad = 0u;
    }
}

kernel void poly_gpu_topk_stage2(constant TopKArgs& a [[buffer(0)]],
                                 uint row_u [[threadgroup_position_in_grid]],
                                 uint tid_u [[thread_index_in_threadgroup]]) {
    const int row = int(row_u);
    const int tid = int(tid_u);

    device const TopKRow* part = static_cast<device const TopKRow*>(a.p[0]);
    device TopKRow* out = static_cast<device TopKRow*>(a.p[1]);
    device const TopKRow* row_part = part + ulong(row) * ulong(kBlocksPerRow);
    device TopKRow* row_out = out + ulong(row);

    threadgroup atomic_uint s_flags;
    threadgroup atomic_uint s_exp_bad;
    threadgroup atomic_uint s_cnt;
    threadgroup int s_part_cnt[kBlocksPerRow];
    threadgroup float s_part_sum[kBlocksPerRow];
    threadgroup float s_part_max[kBlocksPerRow];
    threadgroup float s_max[kThreads];
    threadgroup float s_val[kBufCap];
    threadgroup int s_id[kBufCap];

    if (tid == 0) {
        atomic_store_explicit(&s_flags, 0u, memory_order_relaxed);
        atomic_store_explicit(&s_exp_bad, 0u, memory_order_relaxed);
        atomic_store_explicit(&s_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < kBlocksPerRow) {
        const uint f = row_part[tid].flags;
        const uint err_f = f & (kTopKOverflow | kTopKNonFinite);
        if (err_f != 0u) atomic_fetch_or_explicit(&s_flags, err_f, memory_order_relaxed);
        int c = row_part[tid].count;
        if (c < 0) c = 0;
        if (c > kTopKCap) c = kTopKCap;
        s_part_cnt[tid] = c;
        if (c > 0) {
            const float ps = row_part[tid].total_exp_sum;
            const float pm = row_part[tid].vals[0];
            const bool ok = ((f & kTopKHasExpSum) != 0u) &&
                            topk_is_finite_bits(as_type<uint>(ps)) && (ps > 0.0f) &&
                            topk_is_finite_bits(as_type<uint>(pm));
            s_part_sum[tid] = ok ? ps : 0.0f;
            s_part_max[tid] = ok ? pm : -INFINITY;
            if (!ok) atomic_fetch_or_explicit(&s_exp_bad, 1u, memory_order_relaxed);
        } else {
            s_part_sum[tid] = 0.0f;
            s_part_max[tid] = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint flags = atomic_load_explicit(&s_flags, memory_order_relaxed);
    if ((flags & (kTopKOverflow | kTopKNonFinite)) != 0u) {
        if (tid == 0) {
            row_out->count = 0;
            row_out->flags = flags;
            row_out->total_exp_sum = 0.0f;
            row_out->pad = 0u;
        }
        return;
    }

    // Pass 1: cache up to 8 partial entries per thread in registers and compute local finite maximum.
    float r_val[8];
    int r_id[8];
    float local_max = -INFINITY;
#pragma clang loop unroll(full)
    for (int u = 0; u < 8; ++u) {
        const int slot = tid + u * kThreads;   // 0 .. 2047
        const int b = slot >> 6;               // 0 .. 31
        const int j = slot & 63;               // 0 .. 63
        if (j < s_part_cnt[b]) {
            const float v = row_part[b].vals[j];
            const int id = row_part[b].ids[j];
            r_val[u] = v;
            r_id[u] = id;
            if (v > local_max) local_max = v;
        } else {
            r_val[u] = -INFINITY;
            r_id[u] = -1;
        }
    }

    s_max[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bitonic_sort_256_desc(s_max, tid);

    const float tau = s_max[kTopKCap - 1];
    const bool collect_all_finite = (tau == -INFINITY);

    // Pass 2: collect all register-cached entries >= tau (or all valid entries when < 64 threads had data).
#pragma clang loop unroll(full)
    for (int u = 0; u < 8; ++u) {
        if (r_id[u] >= 0 && (collect_all_finite || r_val[u] >= tau)) {
            const uint pos = atomic_fetch_add_explicit(&s_cnt, 1u, memory_order_relaxed);
            if (pos < uint(kBufCap)) {
                s_val[pos] = r_val[u];
                s_id[pos] = r_id[u];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cnt = atomic_load_explicit(&s_cnt, memory_order_relaxed);
    if (cnt == 0u || cnt > uint(kBufCap)) {
        if (tid == 0) {
            row_out->count = 0;
            row_out->flags = flags | kTopKOverflow;
            row_out->total_exp_sum = 0.0f;
            row_out->pad = 0u;
        }
        return;
    }

    if (tid_u >= cnt) {
        s_val[tid] = -INFINITY;
        s_id[tid] = kInt32Max;
    }
    if (tid_u + uint(kThreads) >= cnt) {
        s_val[tid + kThreads] = -INFINITY;
        s_id[tid + kThreads] = kInt32Max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bitonic_sort_512_desc(s_val, s_id, tid);

    const int out_cnt = (cnt < uint(kTopKCap)) ? int(cnt) : kTopKCap;
    if (tid < kTopKCap) {
        if (tid < out_cnt) {
            row_out->ids[tid] = s_id[tid];
            row_out->vals[tid] = s_val[tid];
        } else {
            row_out->ids[tid] = -1;
            row_out->vals[tid] = -INFINITY;
        }
    }

    const float row_max = s_val[0];
    const uint exp_bad = atomic_load_explicit(&s_exp_bad, memory_order_relaxed);
    if (tid < kBlocksPerRow) {
        s_part_sum[tid] = (exp_bad == 0u && s_part_cnt[tid] > 0)
                              ? (s_part_sum[tid] * exp(s_part_max[tid] - row_max))
                              : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int stride = kBlocksPerRow >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_part_sum[tid] += s_part_sum[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        const float total_sum = s_part_sum[0];
        const bool has_exp = (exp_bad == 0u) &&
                             topk_is_finite_bits(as_type<uint>(total_sum)) && (total_sum > 0.0f);
        row_out->count = out_cnt;
        row_out->total_exp_sum = has_exp ? total_sum : 0.0f;
        row_out->flags = has_exp ? kTopKHasExpSum : 0u;
        row_out->pad = 0u;
    }
}
