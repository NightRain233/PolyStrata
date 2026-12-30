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
