// metal/src/poly/qsa_a10_dense_nvfp4.metal - High-occupancy 0-TGSM 0-barrier Split-K
// dense causal NVFP4-G16 attention (1 SIMD group per Q head, 4-key unrolled software-pipelined
// K/V loads) + 1-warp 0-TGSM 0-barrier FP32 merge.
// Always compiled with fast_math = false (MTL::MathModeSafe) for exact -INFINITY / NaN-free guards.
#include <metal_stdlib>
using namespace metal;

constant float kDenseNvfp4Log2E = 1.4426950408889634f;
constant float kDenseNvfp4Ln2   = 0.6931471805599453f;

// Pure register ALU NVFP4-G16 decode helpers (bit-exact with qwen4.metal / qsa_a10.metal).
inline half dense_nvfp4_ue4m3_to_half(uchar c) {
    const ushort bits = (c < 0x7Fu) ? ushort(uint(c) << 7u) : ushort(0u);
    return as_type<half>(bits) * half(0x1.0p+8f);
}

inline half4 dense_nvfp4_unpack4_half(uint p16) {
    const ushort4 bits = ushort4(
        ((p16 & 8u) << 12u) | ((p16 & 7u) << 9u),
        ((p16 & 0x80u) << 8u) | ((p16 & 0x70u) << 5u),
        ((p16 & 0x800u) << 4u) | ((p16 & 0x700u) << 1u),
        (p16 & 0x8000u) | ((p16 & 0x7000u) >> 3u));
    return as_type<half4>(bits) * half(0x1.0p+14f);
}

struct QsaA10DenseNvfp4SplitArgs {
    device const void* q;
    device const void* k_nvfp4;
    device const void* v_nvfp4;
    device const void* pfx_k_nvfp4;
    device const void* pfx_v_nvfp4;
    device const void* at;
    device const void* tree_masks;
    device void*       part_acc;
    device void*       part_m;
    device void*       part_l;
    long               pos;
    int                rows;
    int                n_splits;
    int                n_head;
    int                n_kv;
    int                ring;
    int                pfx_len;
    float              scale;
    int                pad;
};
static_assert(sizeof(QsaA10DenseNvfp4SplitArgs) == 120, "QsaA10DenseNvfp4SplitArgs size mismatch");

struct QsaA10DenseNvfp4MergeArgs {
    device const void* part_acc;
    device const void* part_m;
    device const void* part_l;
    device void*       out;
    int                n_splits;
    int                n_head;
    int                rows;
    int                pad;
};
static_assert(sizeof(QsaA10DenseNvfp4MergeArgs) == 48, "QsaA10DenseNvfp4MergeArgs size mismatch");

struct QsaA10DenseNvfp4MergeGateHalfArgs {
    device const void* part_acc;
    device const void* part_m;
    device const void* part_l;
    device const void* gate;
    device void*       out_xh;
    int                n_splits;
    int                n_head;
    int                rows;
    int                gate_stride_elems;
    int                gate_col_off;
    int                pad;
};
static_assert(sizeof(QsaA10DenseNvfp4MergeGateHalfArgs) == 64, "QsaA10DenseNvfp4MergeGateHalfArgs size mismatch");

// 0-TGSM 0-barrier dense causal / Tree16 NVFP4-G16 split-K core for dim == 256, G in [1, 8].
// Grid: {rows, n_kv, n_splits}, Threads: {32 * G, 1, 1} (1 SIMD group per Q head).
// Each lane l in 0..31 owns 8 contiguous dims d0 = l * 8 .. l * 8 + 7 (16B packed nibbles -> 4B/lane).
// All G warps in a TG read the same K/V rows for (kvh, c_start..c_end) via core-local L1 cache.
template <bool HAS_RING, bool FAST_EXP, bool HAS_COW, bool HAS_TREE>
inline void q4_a10_dense_nvfp4_split_core(constant QsaA10DenseNvfp4SplitArgs& a,
                                          uint3 group, uint tid) {
    const int  qi       = int(group.x);
    const int  kvh      = int(group.y);
    const int  split_id = int(group.z);
    const uint lane     = tid & 31u;
    const uint sg_id    = tid >> 5u;
    const int  G        = a.n_head / a.n_kv;
    if (qi >= a.rows || int(sg_id) >= G) return;

    const int   h        = kvh * G + int(sg_id);
    const ulong slot     = (ulong(qi) * ulong(a.n_head) + ulong(h)) * ulong(a.n_splits) + ulong(split_id);
    device float* part_acc = static_cast<device float*>(a.part_acc);
    device float* part_m   = static_cast<device float*>(a.part_m);
    device float* part_l   = static_cast<device float*>(a.part_l);

    device const long* at = static_cast<device const long*>(a.at);
    const long base_pos   = at ? *at : a.pos;
    if (HAS_TREE && base_pos < 0l) {
        if (lane == 0u) {
            part_m[slot] = -INFINITY;
            part_l[slot] = 0.0f;
        }
        return;
    }
    const long n_valid    = HAS_TREE ? max(base_pos + long(a.rows), 0l) : max(base_pos + long(qi) + 1l, 0l);
    const long c_start    = (n_valid * long(split_id)) / long(a.n_splits);
    const long c_end      = (n_valid * long(split_id + 1)) / long(a.n_splits);

    if (c_start >= c_end) {
        if (lane == 0u) {
            part_m[slot] = -INFINITY;
            part_l[slot] = 0.0f;
        }
        return;
    }

    const ushort my_mask = HAS_TREE ? static_cast<device const ushort*>(a.tree_masks)[qi] : ushort(0u);

    const uint d0 = lane * 8u;
    device const float* qh = static_cast<device const float*>(a.q) +
                             (ulong(qi) * ulong(a.n_head) + ulong(h)) * 256ul + ulong(d0);
    const float4 q0 = *reinterpret_cast<device const float4*>(qh);
    const float4 q1 = *reinterpret_cast<device const float4*>(qh + 4);

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float  m    = -INFINITY;
    float  l    = 0.0f;

    const float scale_log2e = a.scale * kDenseNvfp4Log2E;
    const ulong row_stride  = ulong(a.n_kv) * 144ul;
    const ulong kv_head_off = ulong(kvh) * 144ul;
    const ulong lane_off    = ulong(lane * 4u);
    const ulong scale_off   = 128ul + ulong(lane >> 1u);

    device const uchar* k_sfx = static_cast<device const uchar*>(a.k_nvfp4);
    device const uchar* v_sfx = static_cast<device const uchar*>(a.v_nvfp4);
    device const uchar* k_pfx = HAS_COW ? static_cast<device const uchar*>(a.pfx_k_nvfp4) : k_sfx;
    device const uchar* v_pfx = HAS_COW ? static_cast<device const uchar*>(a.pfx_v_nvfp4) : v_sfx;
    const long pfx_len = HAS_COW ? long(a.pfx_len) : 0l;
    const long ring    = HAS_RING ? long(a.ring) : 0l;

    // 4-key unrolled software-pipelined main loop (issues Kx4, computes QK, issues Vx4 before exp2).
    long c = c_start;
    for (; c + 4l <= c_end; c += 4l) {
        uint  knv[4];
        uchar knvs[4];
        bool  in_pfx_arr[4];
        bool  vis_arr[4];
        ulong row_arr[4];

        // 1. Issue all 4 K loads back-to-back.
#pragma clang loop unroll(full)
        for (int b = 0; b < 4; ++b) {
            const long key_idx = c + long(b);
            bool vis = true;
            if (HAS_TREE && key_idx >= base_pos) {
                const uint rel = uint(key_idx - base_pos);
                vis = (rel < 16u) && (((my_mask >> rel) & 1u) != 0u);
            }
            vis_arr[b] = vis;
            if (HAS_TREE && !vis) {
                knv[b]        = 0u;
                knvs[b]       = uchar(0u);
                in_pfx_arr[b] = false;
                row_arr[b]    = 0ul;
                continue;
            }
            if (HAS_COW) {
                const bool in_pfx = (pfx_len > 0l && key_idx < pfx_len);
                long r_idx = in_pfx ? key_idx : (key_idx - pfx_len);
                if (!in_pfx && HAS_RING && ring > 0l) r_idx %= ring;
                in_pfx_arr[b] = in_pfx;
                row_arr[b]    = ulong(r_idx);
                device const uchar* k_seg = in_pfx ? k_pfx : k_sfx;
                if (k_seg != nullptr) {
                    device const uchar* kp = k_seg + ulong(r_idx) * row_stride + kv_head_off;
                    knv[b]  = *reinterpret_cast<device const uint*>(kp + lane_off);
                    knvs[b] = kp[scale_off];
                } else {
                    knv[b]  = 0u;
                    knvs[b] = uchar(0u);
                }
            } else {
                long r_idx = key_idx;
                if (HAS_RING && ring > 0l) r_idx %= ring;
                in_pfx_arr[b] = false;
                row_arr[b]    = ulong(r_idx);
                device const uchar* kp = k_sfx + ulong(r_idx) * row_stride + kv_head_off;
                knv[b]  = *reinterpret_cast<device const uint*>(kp + lane_off);
                knvs[b] = kp[scale_off];
            }
        }

        // 2. Decode K and compute 4 QK dot products in FP32 with factored group scale.
        float s[4];
#pragma clang loop unroll(full)
        for (int b = 0; b < 4; ++b) {
            if (HAS_TREE && !vis_arr[b]) {
                s[b] = -INFINITY;
            } else {
                const float4 k0   = float4(dense_nvfp4_unpack4_half(knv[b] & 0xFFFFu));
                const float4 k1   = float4(dense_nvfp4_unpack4_half(knv[b] >> 16u));
                const float  ks_f = float(dense_nvfp4_ue4m3_to_half(knvs[b]));
                const float  d    = (dot(q0, k0) + dot(q1, k1)) * ks_f;
                s[b] = simd_sum(d) * scale_log2e;
            }
        }

        // 3. Issue all 4 V loads BEFORE softmax exp2 to hide V load latency.
        uint  vnv[4];
        uchar vnvs[4];
#pragma clang loop unroll(full)
        for (int b = 0; b < 4; ++b) {
            if (HAS_TREE && !vis_arr[b]) {
                vnv[b]  = 0u;
                vnvs[b] = uchar(0u);
            } else if (HAS_COW) {
                device const uchar* v_seg = in_pfx_arr[b] ? v_pfx : v_sfx;
                if (v_seg != nullptr) {
                    device const uchar* vp = v_seg + row_arr[b] * row_stride + kv_head_off;
                    vnv[b]  = *reinterpret_cast<device const uint*>(vp + lane_off);
                    vnvs[b] = vp[scale_off];
                } else {
                    vnv[b]  = 0u;
                    vnvs[b] = uchar(0u);
                }
            } else {
                device const uchar* vp = v_sfx + row_arr[b] * row_stride + kv_head_off;
                vnv[b]  = *reinterpret_cast<device const uint*>(vp + lane_off);
                vnvs[b] = vp[scale_off];
            }
        }

        // 4. Block-4 online softmax with warp-uniform rescale skip.
        const float m_blk = max(max(s[0], s[1]), max(s[2], s[3]));
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        if (m_blk > -INFINITY) {
            if (m_blk > m) {
                if (l > 0.0f) {
                    const float diff = m - m_blk;
                    const float rescale = FAST_EXP ? ((diff > -150.0f) ? metal::fast::exp2(diff) : 0.0f) : exp2(diff);
                    l    *= rescale;
                    acc0 *= rescale;
                    acc1 *= rescale;
                }
                m = m_blk;
            }
            w0 = (s[0] > -INFINITY) ? (FAST_EXP ? metal::fast::exp2(s[0] - m) : exp2(s[0] - m)) : 0.0f;
            w1 = (s[1] > -INFINITY) ? (FAST_EXP ? metal::fast::exp2(s[1] - m) : exp2(s[1] - m)) : 0.0f;
            w2 = (s[2] > -INFINITY) ? (FAST_EXP ? metal::fast::exp2(s[2] - m) : exp2(s[2] - m)) : 0.0f;
            w3 = (s[3] > -INFINITY) ? (FAST_EXP ? metal::fast::exp2(s[3] - m) : exp2(s[3] - m)) : 0.0f;
            l += (w0 + w1) + (w2 + w3);
        }

        // 5. PV accumulate with factored V group scale.
        const float w[4] = {w0, w1, w2, w3};
#pragma clang loop unroll(full)
        for (int b = 0; b < 4; ++b) {
            const float4 v0   = float4(dense_nvfp4_unpack4_half(vnv[b] & 0xFFFFu));
            const float4 v1   = float4(dense_nvfp4_unpack4_half(vnv[b] >> 16u));
            const float  vs_f = float(dense_nvfp4_ue4m3_to_half(vnvs[b]));
            const float  wv   = w[b] * vs_f;
            acc0 = fma(wv, v0, acc0);
            acc1 = fma(wv, v1, acc1);
        }
    }

    // Exact 1-key tail loop for remainder 0..3 keys.
    for (; c < c_end; ++c) {
        if (HAS_TREE && c >= base_pos) {
            const uint rel = uint(c - base_pos);
            if (rel >= 16u || (((my_mask >> rel) & 1u) == 0u)) continue;
        }
        uint  knv = 0u, vnv = 0u;
        uchar knvs = uchar(0u), vnvs = uchar(0u);
        if (HAS_COW) {
            const bool in_pfx = (pfx_len > 0l && c < pfx_len);
            long r_idx = in_pfx ? c : (c - pfx_len);
            if (!in_pfx && HAS_RING && ring > 0l) r_idx %= ring;
            device const uchar* k_seg = in_pfx ? k_pfx : k_sfx;
            device const uchar* v_seg = in_pfx ? v_pfx : v_sfx;
            if (k_seg != nullptr) {
                device const uchar* kp = k_seg + ulong(r_idx) * row_stride + kv_head_off;
                knv  = *reinterpret_cast<device const uint*>(kp + lane_off);
                knvs = kp[scale_off];
            }
            if (v_seg != nullptr) {
                device const uchar* vp = v_seg + ulong(r_idx) * row_stride + kv_head_off;
                vnv  = *reinterpret_cast<device const uint*>(vp + lane_off);
                vnvs = vp[scale_off];
            }
        } else {
            long r_idx = c;
            if (HAS_RING && ring > 0l) r_idx %= ring;
            device const uchar* kp = k_sfx + ulong(r_idx) * row_stride + kv_head_off;
            knv  = *reinterpret_cast<device const uint*>(kp + lane_off);
            knvs = kp[scale_off];
            device const uchar* vp = v_sfx + ulong(r_idx) * row_stride + kv_head_off;
            vnv  = *reinterpret_cast<device const uint*>(vp + lane_off);
            vnvs = vp[scale_off];
        }

        const float4 k0   = float4(dense_nvfp4_unpack4_half(knv & 0xFFFFu));
        const float4 k1   = float4(dense_nvfp4_unpack4_half(knv >> 16u));
        const float  ks_f = float(dense_nvfp4_ue4m3_to_half(knvs));
        const float  sc   = simd_sum((dot(q0, k0) + dot(q1, k1)) * ks_f) * scale_log2e;
        if (sc > -INFINITY) {
            if (sc > m) {
                if (l > 0.0f) {
                    const float diff = m - sc;
                    const float rescale = FAST_EXP ? ((diff > -150.0f) ? metal::fast::exp2(diff) : 0.0f) : exp2(diff);
                    l    *= rescale;
                    acc0 *= rescale;
                    acc1 *= rescale;
                }
                m = sc;
            }
            const float  w    = FAST_EXP ? metal::fast::exp2(sc - m) : exp2(sc - m);
            l                += w;
            const float4 v0   = float4(dense_nvfp4_unpack4_half(vnv & 0xFFFFu));
            const float4 v1   = float4(dense_nvfp4_unpack4_half(vnv >> 16u));
            const float  vs_f = float(dense_nvfp4_ue4m3_to_half(vnvs));
            const float  wv   = w * vs_f;
            acc0 = fma(wv, v0, acc0);
            acc1 = fma(wv, v1, acc1);
        }
    }

    // Epilogue: store natural-log part_m, part_l, and coalesced float4 part_acc.
    const bool has_val = (l > 0.0f);
    if (lane == 0u) {
        part_m[slot] = has_val ? (m * kDenseNvfp4Ln2) : -INFINITY;
        part_l[slot] = has_val ? l : 0.0f;
    }
    if (has_val) {
        device float* dst = part_acc + slot * 256ul + ulong(d0);
        *reinterpret_cast<device float4*>(dst)     = acc0;
        *reinterpret_cast<device float4*>(dst + 4) = acc1;
    }
}

template <bool HAS_RING, bool FAST_EXP, bool HAS_COW, bool HAS_TREE>
kernel void q4_a10_dense_nvfp4_split_kernel(constant QsaA10DenseNvfp4SplitArgs& a [[buffer(0)]],
                                            uint3 group [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    q4_a10_dense_nvfp4_split_core<HAS_RING, FAST_EXP, HAS_COW, HAS_TREE>(a, group, tid);
}

template [[host_name("q4_a10_dense_nvfp4_split")]]
kernel decltype(q4_a10_dense_nvfp4_split_kernel<false, false, false, false>)
    q4_a10_dense_nvfp4_split_kernel<false, false, false, false>;
template [[host_name("q4_a10_dense_nvfp4_split_fexp")]]
kernel decltype(q4_a10_dense_nvfp4_split_kernel<false, true, false, false>)
    q4_a10_dense_nvfp4_split_kernel<false, true, false, false>;
template [[host_name("q4_a10_dense_nvfp4_split_ring")]]
kernel decltype(q4_a10_dense_nvfp4_split_kernel<true, false, false, false>)
    q4_a10_dense_nvfp4_split_kernel<true, false, false, false>;
template [[host_name("q4_a10_dense_nvfp4_split_ring_fexp")]]
kernel decltype(q4_a10_dense_nvfp4_split_kernel<true, true, false, false>)
    q4_a10_dense_nvfp4_split_kernel<true, true, false, false>;
template [[host_name("q4_a10_dense_nvfp4_split_cow")]]
kernel decltype(q4_a10_dense_nvfp4_split_kernel<true, false, true, false>)
    q4_a10_dense_nvfp4_split_kernel<true, false, true, false>;
template [[host_name("q4_a10_dense_nvfp4_split_cow_fexp")]]
kernel decltype(q4_a10_dense_nvfp4_split_kernel<true, true, true, false>)
    q4_a10_dense_nvfp4_split_kernel<true, true, true, false>;
template [[host_name("q4_a10_dense_nvfp4_split_tree16")]]
kernel decltype(q4_a10_dense_nvfp4_split_kernel<false, false, false, true>)
    q4_a10_dense_nvfp4_split_kernel<false, false, false, true>;
template [[host_name("q4_a10_dense_nvfp4_split_tree16_fexp")]]
kernel decltype(q4_a10_dense_nvfp4_split_kernel<false, true, false, true>)
    q4_a10_dense_nvfp4_split_kernel<false, true, false, true>;
template [[host_name("q4_a10_dense_nvfp4_split_tree16_cow")]]
kernel decltype(q4_a10_dense_nvfp4_split_kernel<false, false, true, true>)
    q4_a10_dense_nvfp4_split_kernel<false, false, true, true>;
template [[host_name("q4_a10_dense_nvfp4_split_tree16_cow_fexp")]]
kernel decltype(q4_a10_dense_nvfp4_split_kernel<false, true, true, true>)
    q4_a10_dense_nvfp4_split_kernel<false, true, true, true>;

// 1-warp 0-TGSM 0-barrier FP32 merge: Grid {n_head, rows, 1}, Threads 32, n_splits in [1, 64].
// NaN/Inf safe: guards empty/all-masked splits (m_max == -INFINITY or l_sum == 0 -> outputs 0.0f).
kernel void q4_a10_dense_nvfp4_merge(constant QsaA10DenseNvfp4MergeArgs& a [[buffer(0)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_threadgroup]]) {
    const int   h        = int(group.x);
    const int   qi       = int(group.y);
    if (h >= a.n_head || qi >= a.rows) return;

    const int   n_splits = a.n_splits;
    const ulong head_i   = ulong(qi) * ulong(a.n_head) + ulong(h);
    const ulong base     = head_i * ulong(n_splits);
    const uint  d0       = lane * 8u;

    device const float* part_acc = static_cast<device const float*>(a.part_acc);
    device const float* part_m   = static_cast<device const float*>(a.part_m);
    device const float* part_l   = static_cast<device const float*>(a.part_l);
    device float*       out_dst  = static_cast<device float*>(a.out) + head_i * 256ul + ulong(d0);

    const bool  v0 = (int(lane) < n_splits);
    const bool  v1 = (int(lane) + 32 < n_splits);
    const float l0 = v0 ? part_l[base + ulong(lane)] : 0.0f;
    const float m0 = (v0 && l0 > 0.0f) ? part_m[base + ulong(lane)] : -INFINITY;
    const float l1 = v1 ? part_l[base + ulong(lane + 32u)] : 0.0f;
    const float m1 = (v1 && l1 > 0.0f) ? part_m[base + ulong(lane + 32u)] : -INFINITY;

    const float m_max = simd_max(max(m0, m1));
    if (!(m_max > -INFINITY)) {
        *reinterpret_cast<device float4*>(out_dst)     = float4(0.0f);
        *reinterpret_cast<device float4*>(out_dst + 4) = float4(0.0f);
        return;
    }

    const float a0    = (v0 && l0 > 0.0f) ? exp(m0 - m_max) : 0.0f;
    const float a1    = (v1 && l1 > 0.0f) ? exp(m1 - m_max) : 0.0f;
    const float l_sum = simd_sum(a0 * l0 + a1 * l1);
    if (!(l_sum > 0.0f)) {
        *reinterpret_cast<device float4*>(out_dst)     = float4(0.0f);
        *reinterpret_cast<device float4*>(out_dst + 4) = float4(0.0f);
        return;
    }

    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    for (int k = 0; k < n_splits; ++k) {
        const float w = simd_broadcast((k < 32) ? a0 : a1, ushort(k & 31));
        if (w != 0.0f) {
            device const float* src = part_acc + (base + ulong(k)) * 256ul + ulong(d0);
            o0 = fma(w, *reinterpret_cast<device const float4*>(src),     o0);
            o1 = fma(w, *reinterpret_cast<device const float4*>(src + 4), o1);
        }
    }
    const float inv_l = 1.0f / l_sum;
    *reinterpret_cast<device float4*>(out_dst)     = o0 * inv_l;
    *reinterpret_cast<device float4*>(out_dst + 4) = o1 * inv_l;
}

// 1-warp 0-TGSM 0-barrier fused FP32 merge + sigmoid gate + FP16 clamp/pack:
// Grid {n_head, rows, 1}, Threads 32, n_splits in [1, 64], fast_math=false.
// Matches q4_a10_dense_nvfp4_merge -> poly_elementwise(mul_sigmoid) -> poly_a10_f32_to_half.
// NaN/Inf safe: guards empty/all-masked splits (m_max == -INFINITY or l_sum == 0 -> outputs 0.0h).
kernel void q4_a10_dense_nvfp4_merge_gate_half(constant QsaA10DenseNvfp4MergeGateHalfArgs& a [[buffer(0)]],
                                               uint2 group [[threadgroup_position_in_grid]],
                                               uint lane [[thread_index_in_threadgroup]]) {
    const int   h        = int(group.x);
    const int   qi       = int(group.y);
    if (h >= a.n_head || qi >= a.rows) return;

    const int   n_splits = a.n_splits;
    const ulong head_i   = ulong(qi) * ulong(a.n_head) + ulong(h);
    const ulong base     = head_i * ulong(n_splits);
    const uint  d0       = lane * 8u;

    device const float* part_acc = static_cast<device const float*>(a.part_acc);
    device const float* part_m   = static_cast<device const float*>(a.part_m);
    device const float* part_l   = static_cast<device const float*>(a.part_l);
    device half*        xh_dst   = static_cast<device half*>(a.out_xh) + head_i * 256ul + ulong(d0);

    const bool  v0 = (int(lane) < n_splits);
    const bool  v1 = (int(lane) + 32 < n_splits);
    const float l0 = v0 ? part_l[base + ulong(lane)] : 0.0f;
    const float m0 = (v0 && l0 > 0.0f) ? part_m[base + ulong(lane)] : -INFINITY;
    const float l1 = v1 ? part_l[base + ulong(lane + 32u)] : 0.0f;
    const float m1 = (v1 && l1 > 0.0f) ? part_m[base + ulong(lane + 32u)] : -INFINITY;

    const float m_max = simd_max(max(m0, m1));
    if (!(m_max > -INFINITY)) {
        *reinterpret_cast<device half4*>(xh_dst)     = half4(0.0h);
        *reinterpret_cast<device half4*>(xh_dst + 4) = half4(0.0h);
        return;
    }

    const float a0    = (v0 && l0 > 0.0f) ? exp(m0 - m_max) : 0.0f;
    const float a1    = (v1 && l1 > 0.0f) ? exp(m1 - m_max) : 0.0f;
    const float l_sum = simd_sum(a0 * l0 + a1 * l1);
    if (!(l_sum > 0.0f)) {
        *reinterpret_cast<device half4*>(xh_dst)     = half4(0.0h);
        *reinterpret_cast<device half4*>(xh_dst + 4) = half4(0.0h);
        return;
    }

    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    for (int k = 0; k < n_splits; ++k) {
        const float w = simd_broadcast((k < 32) ? a0 : a1, ushort(k & 31));
        if (w != 0.0f) {
            device const float* src = part_acc + (base + ulong(k)) * 256ul + ulong(d0);
            o0 = fma(w, *reinterpret_cast<device const float4*>(src),     o0);
            o1 = fma(w, *reinterpret_cast<device const float4*>(src + 4), o1);
        }
    }

    const float  inv_l = 1.0f / l_sum;
    const float4 val0  = o0 * inv_l;
    const float4 val1  = o1 * inv_l;
    device const float* g_src = static_cast<device const float*>(a.gate) +
                                head_i * ulong(a.gate_stride_elems) +
                                ulong(a.gate_col_off) + ulong(d0);
    const float4 g0 = *reinterpret_cast<device const float4*>(g_src);
    const float4 g1 = *reinterpret_cast<device const float4*>(g_src + 4);
    const float4 y0 = val0 / (1.0f + exp(-g0));
    const float4 y1 = val1 / (1.0f + exp(-g1));
    *reinterpret_cast<device half4*>(xh_dst)     = half4(clamp(y0, -65504.0f, 65504.0f));
    *reinterpret_cast<device half4*>(xh_dst + 4) = half4(clamp(y1, -65504.0f, 65504.0f));
}

// ============================================================================
// Cooperative K_TILE=16 uint4 + 1 KiB s_lut[256] + stride-264 Tree16 Split-K
// (17,920 B TGSM, 256 threads: warps 0..3 unpack K[0..15], warps 4..7 unpack V[0..15])
// ============================================================================

struct DenseSlutGrp32 {
    uint4  packed;
    ushort sc2;
};

inline void dense_slut_init_tlut(threadgroup half2* s_lut, uint tid, uint nth) {
    for (uint b = tid; b < 256u; b += nth) {
        const ushort b0 = ((b & 8u) << 12u) | ((b & 7u) << 9u);
        const ushort b1 = ((b & 0x80u) << 8u) | ((b & 0x70u) << 5u);
        s_lut[b] = half2(as_type<half>(b0) * half(0x1.0p+14f),
                         as_type<half>(b1) * half(0x1.0p+14f));
    }
}

template <bool HAS_COW>
inline void dense_slut_load_g32(device const uchar* nv4, device const uchar* pfx_nv4, long pfx_len,
                                ulong row_cs, long key_idx, int kvh, int g32, thread DenseSlutGrp32& d) {
    if (key_idx < 0l) {
        d.packed = uint4(0u);
        d.sc2    = ushort(0u);
        return;
    }
    if constexpr (HAS_COW) {
        const bool  in_pfx = (pfx_len > 0l && key_idx < pfx_len);
        const ulong r_idx  = ulong(max(0l, in_pfx ? key_idx : (key_idx - pfx_len)));
        device const uchar* pool = in_pfx ? pfx_nv4 : nv4;
        if (pool == nullptr) {
            d.packed = uint4(0u);
            d.sc2    = ushort(0u);
            return;
        }
        device const uchar* b = pool + r_idx * row_cs + ulong(kvh) * 144ul;
        d.packed = *reinterpret_cast<device const uint4*>(b + ulong(g32 * 16));
        d.sc2    = *reinterpret_cast<device const ushort*>(b + 128ul + ulong(g32 * 2));
    } else {
        if (nv4 == nullptr) {
            d.packed = uint4(0u);
            d.sc2    = ushort(0u);
            return;
        }
        device const uchar* b = nv4 + ulong(key_idx) * row_cs + ulong(kvh) * 144ul;
        d.packed = *reinterpret_cast<device const uint4*>(b + ulong(g32 * 16));
        d.sc2    = *reinterpret_cast<device const ushort*>(b + 128ul + ulong(g32 * 2));
    }
}

inline void dense_slut_store_g32(DenseSlutGrp32 s, threadgroup half* dst, threadgroup const half2* lut) {
    const half  s0 = dense_nvfp4_ue4m3_to_half(uchar(s.sc2 & 0xFFu));
    const half  s1 = dense_nvfp4_ue4m3_to_half(uchar(s.sc2 >> 8u));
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

template <bool FAST_EXP, bool HAS_COW>
kernel void q4_a10_dense_nvfp4_split_tree16_slut_kernel(constant QsaA10DenseNvfp4SplitArgs& a [[buffer(0)]],
                                                        uint3 group [[threadgroup_position_in_grid]],
                                                        uint tid [[thread_index_in_threadgroup]]) {
    constexpr int K_TILE     = 16;
    constexpr int STRIDE_H   = 264;
    constexpr int kTgsmBytes = 2 * K_TILE * STRIDE_H * 2 + 256 * 4;
    static_assert(kTgsmBytes == 17920, "dense tree16 slut TGSM must be 17,920 B");

    const int qi       = int(group.x);
    const int kvh      = int(group.y);
    const int split_id = int(group.z);
    const int n_splits = a.n_splits;
    if (qi >= a.rows) return;

    const uint lane  = tid & 31u;
    const uint sg_id = tid >> 5u;
    const int  G     = a.n_head / a.n_kv;
    const int  h     = kvh * G + int(sg_id);

    device const long* at = static_cast<device const long*>(a.at);
    const long base_pos   = at ? *at : a.pos;
    const long n_valid    = (base_pos >= 0l) ? max(base_pos + long(a.rows), 0l) : 0l;
    const long c_start    = (n_valid * long(split_id)) / long(n_splits);
    const long c_end      = (n_valid * long(split_id + 1)) / long(n_splits);

    if (base_pos < 0l || c_start >= c_end) {
        if (int(sg_id) < G && lane == 0u) {
            const ulong slot = (ulong(qi) * ulong(a.n_head) + ulong(h)) * ulong(n_splits) + ulong(split_id);
            static_cast<device float*>(a.part_m)[slot] = -INFINITY;
            static_cast<device float*>(a.part_l)[slot] = 0.0f;
        }
        return;
    }

    threadgroup uint4 sK_raw[(K_TILE * STRIDE_H) / 8];
    threadgroup uint4 sV_raw[(K_TILE * STRIDE_H) / 8];
    threadgroup half2 s_lut[256];
    threadgroup half* sK = reinterpret_cast<threadgroup half*>(sK_raw);
    threadgroup half* sV = reinterpret_cast<threadgroup half*>(sV_raw);
    dense_slut_init_tlut(s_lut, tid, 256u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ushort my_mask = static_cast<device const ushort*>(a.tree_masks)[qi];
    const uint d0        = lane * 8u;
    float4 q0 = float4(0.0f), q1 = float4(0.0f);
    if (int(sg_id) < G) {
        device const float* qh = static_cast<device const float*>(a.q) +
                                 (ulong(qi) * ulong(a.n_head) + ulong(h)) * 256ul + ulong(d0);
        q0 = *reinterpret_cast<device const float4*>(qh);
        q1 = *reinterpret_cast<device const float4*>(qh + 4);
    }

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float  m    = -INFINITY;
    float  l    = 0.0f;

    const float scale_log2e   = a.scale * kDenseNvfp4Log2E;
    const ulong row_stride    = ulong(a.n_kv) * 144ul;
    device const uchar* k_sfx = static_cast<device const uchar*>(a.k_nvfp4);
    device const uchar* v_sfx = static_cast<device const uchar*>(a.v_nvfp4);
    device const uchar* k_pfx = HAS_COW ? static_cast<device const uchar*>(a.pfx_k_nvfp4) : k_sfx;
    device const uchar* v_pfx = HAS_COW ? static_cast<device const uchar*>(a.pfx_v_nvfp4) : v_sfx;
    const long pfx_len        = HAS_COW ? long(a.pfx_len) : 0l;

    // Warps 0..3 load & unpack K[0..15]; Warps 4..7 simultaneously load & unpack V[0..15] -> 1 barrier / 16 keys.
    const bool is_v_loader = (tid >= 128u);
    const int  t_loc       = int((tid & 127u) >> 3u);
    const int  g32         = int(tid & 7u);

    for (long c = c_start; c < c_end; c += long(K_TILE)) {
        const int  n_tile = int(min(long(K_TILE), c_end - c));
        const long key_l  = c + long(t_loc);
        bool vis_l = (t_loc < n_tile);
        if (vis_l && key_l >= base_pos) {
            const uint rel = uint(key_l - base_pos);
            vis_l = (rel < 16u) && (((my_mask >> rel) & 1u) != 0u);
        }
        DenseSlutGrp32 gb;
        dense_slut_load_g32<HAS_COW>(is_v_loader ? v_sfx : k_sfx,
                                     is_v_loader ? v_pfx : k_pfx,
                                     pfx_len, row_stride, vis_l ? key_l : -1l, kvh, g32, gb);
        dense_slut_store_g32(gb, (is_v_loader ? sV : sK) + t_loc * STRIDE_H + g32 * 32, s_lut);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (int(sg_id) < G) {
            int tk = 0;
            for (; tk + 4 <= n_tile; tk += 4) {
                float s[4];
#pragma clang loop unroll(full)
                for (int b = 0; b < 4; ++b) {
                    const long kidx = c + long(tk + b);
                    bool vis = true;
                    if (kidx >= base_pos) {
                        const uint rel = uint(kidx - base_pos);
                        vis = (rel < 16u) && (((my_mask >> rel) & 1u) != 0u);
                    }
                    if (!vis) {
                        s[b] = -INFINITY;
                    } else {
                        const uint4 kh = *reinterpret_cast<threadgroup const uint4*>(
                            sK + (tk + b) * STRIDE_H + int(d0));
                        const float4 k0 = float4(as_type<half4>(kh.xy));
                        const float4 k1 = float4(as_type<half4>(kh.zw));
                        s[b] = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale_log2e;
                    }
                }
                const float m_blk = max(max(s[0], s[1]), max(s[2], s[3]));
                float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
                if (m_blk > -INFINITY) {
                    if (m_blk > m) {
                        if (l > 0.0f) {
                            const float diff = m - m_blk;
                            const float rescale = FAST_EXP ? ((diff > -150.0f) ? metal::fast::exp2(diff) : 0.0f) : exp2(diff);
                            l    *= rescale;
                            acc0 *= rescale;
                            acc1 *= rescale;
                        }
                        m = m_blk;
                    }
                    w0 = (s[0] > -INFINITY) ? (FAST_EXP ? metal::fast::exp2(s[0] - m) : exp2(s[0] - m)) : 0.0f;
                    w1 = (s[1] > -INFINITY) ? (FAST_EXP ? metal::fast::exp2(s[1] - m) : exp2(s[1] - m)) : 0.0f;
                    w2 = (s[2] > -INFINITY) ? (FAST_EXP ? metal::fast::exp2(s[2] - m) : exp2(s[2] - m)) : 0.0f;
                    w3 = (s[3] > -INFINITY) ? (FAST_EXP ? metal::fast::exp2(s[3] - m) : exp2(s[3] - m)) : 0.0f;
                    l += (w0 + w1) + (w2 + w3);
                }
                const float w[4] = {w0, w1, w2, w3};
#pragma clang loop unroll(full)
                for (int b = 0; b < 4; ++b) {
                    const uint4 vh = *reinterpret_cast<threadgroup const uint4*>(
                        sV + (tk + b) * STRIDE_H + int(d0));
                    acc0 = fma(w[b], float4(as_type<half4>(vh.xy)), acc0);
                    acc1 = fma(w[b], float4(as_type<half4>(vh.zw)), acc1);
                }
            }
            for (; tk < n_tile; ++tk) {
                const long kidx = c + long(tk);
                if (kidx >= base_pos) {
                    const uint rel = uint(kidx - base_pos);
                    if (rel >= 16u || (((my_mask >> rel) & 1u) == 0u)) continue;
                }
                const uint4 kh = *reinterpret_cast<threadgroup const uint4*>(sK + tk * STRIDE_H + int(d0));
                const float sc = simd_sum(dot(q0, float4(as_type<half4>(kh.xy))) +
                                          dot(q1, float4(as_type<half4>(kh.zw)))) * scale_log2e;
                if (sc > -INFINITY) {
                    if (sc > m) {
                        if (l > 0.0f) {
                            const float diff = m - sc;
                            const float rescale = FAST_EXP ? ((diff > -150.0f) ? metal::fast::exp2(diff) : 0.0f) : exp2(diff);
                            l    *= rescale;
                            acc0 *= rescale;
                            acc1 *= rescale;
                        }
                        m = sc;
                    }
                    const float w  = FAST_EXP ? metal::fast::exp2(sc - m) : exp2(sc - m);
                    l             += w;
                    const uint4 vh = *reinterpret_cast<threadgroup const uint4*>(sV + tk * STRIDE_H + int(d0));
                    acc0 = fma(w, float4(as_type<half4>(vh.xy)), acc0);
                    acc1 = fma(w, float4(as_type<half4>(vh.zw)), acc1);
                }
            }
        }
        if (c + long(K_TILE) < c_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (int(sg_id) >= G) return;
    const ulong slot   = (ulong(qi) * ulong(a.n_head) + ulong(h)) * ulong(n_splits) + ulong(split_id);
    const bool has_val = (l > 0.0f);
    if (lane == 0u) {
        static_cast<device float*>(a.part_m)[slot] = has_val ? (m * kDenseNvfp4Ln2) : -INFINITY;
        static_cast<device float*>(a.part_l)[slot] = has_val ? l : 0.0f;
    }
    if (has_val) {
        device float* dst = static_cast<device float*>(a.part_acc) + slot * 256ul + ulong(d0);
        *reinterpret_cast<device float4*>(dst)     = acc0;
        *reinterpret_cast<device float4*>(dst + 4) = acc1;
    }
}

template [[host_name("q4_a10_dense_nvfp4_split_tree16_slut")]]
kernel decltype(q4_a10_dense_nvfp4_split_tree16_slut_kernel<false, false>)
    q4_a10_dense_nvfp4_split_tree16_slut_kernel<false, false>;
template [[host_name("q4_a10_dense_nvfp4_split_tree16_slut_fexp")]]
kernel decltype(q4_a10_dense_nvfp4_split_tree16_slut_kernel<true, false>)
    q4_a10_dense_nvfp4_split_tree16_slut_kernel<true, false>;
template [[host_name("q4_a10_dense_nvfp4_split_tree16_cow_slut")]]
kernel decltype(q4_a10_dense_nvfp4_split_tree16_slut_kernel<false, true>)
    q4_a10_dense_nvfp4_split_tree16_slut_kernel<false, true>;
template [[host_name("q4_a10_dense_nvfp4_split_tree16_cow_slut_fexp")]]
kernel decltype(q4_a10_dense_nvfp4_split_tree16_slut_kernel<true, true>)
    q4_a10_dense_nvfp4_split_tree16_slut_kernel<true, true>;
