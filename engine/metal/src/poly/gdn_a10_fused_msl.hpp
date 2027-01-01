// metal/src/poly/gdn_a10_fused_msl.hpp - Embedded MSL source for Apple10 single-dispatch fused
// GDN Stage-1 (conv1d + SiLU + L2 + alpha/beta gates) prologue + Stage-2 Adjoint Query Back-Propagation
// kernels (zero cross-TG sync, +0 B extra VRAM, FP32 & BF16 recurrent state).
//
// Compiled lazily into dedicated Metal libraries "poly_gdn_a10_fused" and "poly_gdn_a10_fused_bf16"
// (fast_math=true) ONLY when enabled on verified Apple10 Pro >= 64 GiB / Ultra >= 96 GiB tiers
// (or via test override).
//
// Pre-order DFS tree invariant:
//   Reverse-order in-place conv4 (t_loc = n_valid - 1 down to 0) requires every tree node r >= 1
//   to satisfy parent[r] < r (hence gdn_anc[r][0..2] < r). This is guaranteed across PolyStrata by
//   PolyTreeSpec / PolyTreeSpec16 (fill_linear_poly_tree*, rebuild_poly_tree*_dfs,
//   rebuild_solo_tree16_dfs_preserve_order, and Engine::step_windows() validation).
#pragma once

namespace strata::poly::metal_detail {

inline constexpr const char* kGdnA10FusedMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

static_assert(sizeof(float4) == 16, "float4 must be 16 bytes");

struct alignas(16) GdnA10FusedPolyTreeSpec {
    char   n;
    char   is_linear;
    char   _pad[6];
    char   parent[8];
    char   depth[8];
    char   branch_slot[8];
    ushort mask[8];
    char   anc[8][8];
    char   gdn_anc[8][3];
    char   ple_anc[8][3];
};
static_assert(sizeof(GdnA10FusedPolyTreeSpec) == 160, "GdnA10FusedPolyTreeSpec size mismatch");
static_assert(__builtin_offsetof(GdnA10FusedPolyTreeSpec, parent) == 8, "parent offset");
static_assert(__builtin_offsetof(GdnA10FusedPolyTreeSpec, gdn_anc) == 112, "gdn_anc offset");

struct alignas(16) GdnA10FusedPolyTreeSpec16 {
    uchar  n;
    uchar  is_linear;
    uchar  max_branch_slot;
    uchar  _pad[5];
    char   parent[16];
    uchar  depth[16];
    char   branch_slot[16];
    ushort mask[16];
    uchar  anc[16][16];
    char   gdn_anc[16][3];
    char   ple_anc[16][3];
    uchar  _tail_pad[8];
};
static_assert(sizeof(GdnA10FusedPolyTreeSpec16) == 448, "GdnA10FusedPolyTreeSpec16 size mismatch");
static_assert(__builtin_offsetof(GdnA10FusedPolyTreeSpec16, parent) == 8, "parent offset");
static_assert(__builtin_offsetof(GdnA10FusedPolyTreeSpec16, gdn_anc) == 344, "gdn_anc offset");

struct alignas(16) MetalStepTree16SegMeta {
    int  first[64];
    int  rows[64];
    int  tree_idx[64];
    int  row_seg[64];
    int  row_off[64];
    long seg_pos[64];
    int  n_seqs;
    int  total_rows;
    int  _pad[2];
};
static_assert(sizeof(MetalStepTree16SegMeta) == 1808, "MetalStepTree16SegMeta size mismatch");
static_assert(__builtin_offsetof(MetalStepTree16SegMeta, first) == 0, "MetalStepTree16SegMeta::first offset");
static_assert(__builtin_offsetof(MetalStepTree16SegMeta, rows) == 256, "MetalStepTree16SegMeta::rows offset");
static_assert(__builtin_offsetof(MetalStepTree16SegMeta, tree_idx) == 512, "MetalStepTree16SegMeta::tree_idx offset");
static_assert(__builtin_offsetof(MetalStepTree16SegMeta, row_seg) == 768, "MetalStepTree16SegMeta::row_seg offset");
static_assert(__builtin_offsetof(MetalStepTree16SegMeta, row_off) == 1024, "MetalStepTree16SegMeta::row_off offset");
static_assert(__builtin_offsetof(MetalStepTree16SegMeta, seg_pos) == 1280, "MetalStepTree16SegMeta::seg_pos offset");
static_assert(__builtin_offsetof(MetalStepTree16SegMeta, n_seqs) == 1792, "MetalStepTree16SegMeta::n_seqs offset");
static_assert(__builtin_offsetof(MetalStepTree16SegMeta, total_rows) == 1796, "MetalStepTree16SegMeta::total_rows offset");

struct GdnA10FusedSoloArgs {
    device const float* qkv_gate;             // [rows, conv_dim + d_inner] (16B aligned)
    device const float* beta_alpha;           // [rows, 2 * v_heads]
    device const float* conv_w;               // [conv_dim, 4] (16B aligned)
    device const float* past;                 // [conv_dim, 3] (16B aligned, read-only)
    device float* ro_raw_qkv;                 // [rows, conv_dim] (16B aligned)
    device float* ro_qkv;                     // [rows, conv_dim] (16B aligned)
    device float* ro_alpha;                   // [rows, v_heads]
    device float* ro_beta;                    // [rows, v_heads]
    device const float* dt;                   // [v_heads]
    device const float* a_vec;                // [v_heads]
    device const float* state;                // [v_heads, 128, 128] (16B FP32 / 8B BF16, read-only)
    device const float* o_norm;               // [128] (16B aligned)
    coherent(device) device float* gated_io;  // [rows, d_inner] (16B aligned)
    device half* out_xh;                      // [rows, d_inner] (16B aligned)
    device atomic_uint* head_done;            // [>= v_heads * head_done_stride]
    device const GdnA10FusedPolyTreeSpec16* d_tree;
    int v_heads;
    int k_heads;
    int rows;
    int conv_dim;
    float eps;
    uint head_done_stride;
};
static_assert(sizeof(GdnA10FusedSoloArgs) == 152, "GdnA10FusedSoloArgs size mismatch");

struct GdnA10FusedSeqsArgs {
    device const float* qkv_gate;             // [total_rows, conv_dim + d_inner] (16B aligned)
    device const float* beta_alpha;           // [total_rows, 2 * v_heads]
    device const float* conv_w;               // [conv_dim, 4] (16B aligned)
    device float* ro_raw_qkv;                 // [total_rows, conv_dim] (16B aligned)
    device float* ro_qkv;                     // [total_rows, conv_dim] (16B aligned)
    device float* ro_alpha;                   // [total_rows, v_heads]
    device float* ro_beta;                    // [total_rows, v_heads]
    device const float* dt;                   // [v_heads]
    device const float* a_vec;                // [v_heads]
    device const float* o_norm;               // [128] (16B aligned)
    coherent(device) device float* gated_io;  // [total_rows, d_inner] (unused for P=1)
    device half* out_xh;                      // [total_rows, d_inner] (16B aligned)
    device atomic_uint* head_done;            // [>= n_seqs * v_heads * head_done_stride] (unused for P=1)
    device const float* past[64];             // [conv_dim, 3] per seq (16B aligned, read-only)
    device const float* state[64];            // [v_heads, 128, 128] per seq (16B FP32 / 8B BF16, read-only)
    int first[64];
    int rows[64];
    int v_heads;
    int k_heads;
    int total_rows;
    int n_seqs;
    int conv_dim;
    float eps;
    device const void* d_trees;               // PolyTreeSpec* (tree_is_spec16==0) or PolyTreeSpec16* (!=0)
    int tree_idx[64];
    uint head_done_stride;
    int tree_is_spec16;
    device const MetalStepTree16SegMeta* d_segs;
};
static_assert(sizeof(GdnA10FusedSeqsArgs) == 1944, "GdnA10FusedSeqsArgs size mismatch");
static_assert(sizeof(GdnA10FusedSeqsArgs) < 4096, "GdnA10FusedSeqsArgs exceeds Metal setBytes limit");
static_assert(__builtin_offsetof(GdnA10FusedSeqsArgs, d_trees) == 1664, "d_trees offset mismatch");
static_assert(__builtin_offsetof(GdnA10FusedSeqsArgs, tree_idx) == 1672, "tree_idx offset mismatch");
static_assert(__builtin_offsetof(GdnA10FusedSeqsArgs, head_done_stride) == 1928, "head_done_stride offset mismatch");
static_assert(__builtin_offsetof(GdnA10FusedSeqsArgs, tree_is_spec16) == 1932, "tree_is_spec16 offset mismatch");
static_assert(__builtin_offsetof(GdnA10FusedSeqsArgs, d_segs) == 1936, "d_segs offset mismatch");

inline float gdn_fused_sig(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float4 gdn_fused_sig4(float4 x) {
    return 1.0f / (1.0f + exp(-x));
}

template <bool STATE_BF16>
inline float4 gdn_fused_state_load4(device const float* state_base, ulong row_off, uint lane) {
#ifdef STRATA_GDN_BF16
    if (STATE_BF16) {
        return float4(reinterpret_cast<device const bfloat4*>(
            reinterpret_cast<device const bfloat*>(state_base) + row_off)[lane]);
    }
#endif
    return reinterpret_cast<device const float4*>(state_base + row_off)[lane];
}

// Stage-1 Q/K fused prologue (1 SG = 32 lanes x float4 = 128 channels, 0 TG barriers).
// Precondition: canonical pre-order DFS tree (gdn_anc[t_loc][0..2] < t_loc) so reverse-order
// in-place conv4 reads untouched raw inputs from s_out4[a_k] and writes post-conv/SiLU/L2 to s_out4[t_loc].
// Race-free DRAM write-out: caller sets write_dram = (p == 0 && h < k_heads).
template <int MAX_M, bool IS_Q>
inline void gdn_fused_prologue_qk_v4(device const float* qkv_gate,
                                     device const float* conv_w,
                                     device const float* past_ptr,
                                     device float* ro_raw_qkv,
                                     device float* ro_qkv,
                                     int first,
                                     int srows,
                                     int n_valid,
                                     ulong conv_dim,
                                     ulong qg_stride,
                                     int head_base_ch,
                                     float eps,
                                     bool is_tree,
                                     device const char* gdn_anc_ptr,
                                     bool write_dram,
                                     uint lane,
                                     threadgroup float4* s_out4) {
    const int c0 = head_base_ch + int(lane) * 4;

    device const float4* wc = reinterpret_cast<device const float4*>(conv_w + ulong(c0) * 4ul);
    const float4 cw0 = wc[0];
    const float4 cw1 = wc[1];
    const float4 cw2 = wc[2];
    const float4 cw3 = wc[3];
    const float4 w0 = float4(cw0.x, cw1.x, cw2.x, cw3.x);
    const float4 w1 = float4(cw0.y, cw1.y, cw2.y, cw3.y);
    const float4 w2 = float4(cw0.z, cw1.z, cw2.z, cw3.z);
    const float4 w3 = float4(cw0.w, cw1.w, cw2.w, cw3.w);

    device const float4* sp = reinterpret_cast<device const float4*>(past_ptr + ulong(c0) * 3ul);
    const float4 p0 = sp[0];
    const float4 p1 = sp[1];
    const float4 p2 = sp[2];
    const float4 st0 = float4(p0.x, p0.w, p1.z, p2.y);
    const float4 st1 = float4(p0.y, p1.x, p1.w, p2.z);
    const float4 st2 = float4(p0.z, p1.y, p2.x, p2.w);

    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        const int t = first + t_loc;
        if (t_loc >= n_valid) {
            if (write_dram) {
                *reinterpret_cast<device float4*>(ro_raw_qkv + ulong(t) * conv_dim + ulong(c0)) = float4(0.0f);
                *reinterpret_cast<device float4*>(ro_qkv     + ulong(t) * conv_dim + ulong(c0)) = float4(0.0f);
            }
            continue;
        }
        const float4 raw = *reinterpret_cast<device const float4*>(qkv_gate + ulong(t) * qg_stride + ulong(c0));
        s_out4[t_loc * 32 + int(lane)] = raw;
        if (write_dram) {
            *reinterpret_cast<device float4*>(ro_raw_qkv + ulong(t) * conv_dim + ulong(c0)) = raw;
        }
    }

    const float q_scale = rsqrt(128.0f);
    for (int t_loc = n_valid - 1; t_loc >= 0; --t_loc) {
        const int a0 = is_tree ? int(gdn_anc_ptr[t_loc * 3 + 0]) : (t_loc - 3);
        const int a1 = is_tree ? int(gdn_anc_ptr[t_loc * 3 + 1]) : (t_loc - 2);
        const int a2 = is_tree ? int(gdn_anc_ptr[t_loc * 3 + 2]) : (t_loc - 1);
        const float4 x0 = (a0 >= 0 && a0 < n_valid) ? s_out4[a0 * 32 + int(lane)]
                                                    : (a0 == -3 ? st0 : (a0 == -2 ? st1 : st2));
        const float4 x1 = (a1 >= 0 && a1 < n_valid) ? s_out4[a1 * 32 + int(lane)]
                                                    : (a1 == -3 ? st0 : (a1 == -2 ? st1 : st2));
        const float4 x2 = (a2 >= 0 && a2 < n_valid) ? s_out4[a2 * 32 + int(lane)]
                                                    : (a2 == -3 ? st0 : (a2 == -2 ? st1 : st2));
        const float4 x3 = s_out4[t_loc * 32 + int(lane)];
        const float4 sum = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        float4 y4 = sum * gdn_fused_sig4(sum);
        const float ss = simd_sum(dot(y4, y4));
        y4 *= rsqrt(ss + eps);
        if (IS_Q) y4 *= q_scale;
        s_out4[t_loc * 32 + int(lane)] = y4;
        if (write_dram) {
            const int t = first + t_loc;
            *reinterpret_cast<device float4*>(ro_qkv + ulong(t) * conv_dim + ulong(c0)) = y4;
        }
    }
}

// Stage-1 V fused prologue (bank-conflict-free 132-float TGSM stride).
// p == 0 computes all 128 channels via float4 and commits ro_raw_qkv / ro_qkv (race-free 1:1 per head h).
// p > 0 computes only this TG's COLS_PER_TG channels with zero DRAM writes.
template <int MAX_M, int COLS_PER_TG>
inline void gdn_fused_prologue_v(device const float* qkv_gate,
                                 device const float* conv_w,
                                 device const float* past_ptr,
                                 device float* ro_raw_qkv,
                                 device float* ro_qkv,
                                 int first,
                                 int srows,
                                 int n_valid,
                                 ulong conv_dim,
                                 ulong qg_stride,
                                 int v_head_base_ch,
                                 int p,
                                 bool is_tree,
                                 device const char* gdn_anc_ptr,
                                 uint lane,
                                 threadgroup float4* s_v4) {
    if (p == 0) {
        const int c0 = v_head_base_ch + int(lane) * 4;
        device const float4* wc = reinterpret_cast<device const float4*>(conv_w + ulong(c0) * 4ul);
        const float4 cw0 = wc[0];
        const float4 cw1 = wc[1];
        const float4 cw2 = wc[2];
        const float4 cw3 = wc[3];
        const float4 w0 = float4(cw0.x, cw1.x, cw2.x, cw3.x);
        const float4 w1 = float4(cw0.y, cw1.y, cw2.y, cw3.y);
        const float4 w2 = float4(cw0.z, cw1.z, cw2.z, cw3.z);
        const float4 w3 = float4(cw0.w, cw1.w, cw2.w, cw3.w);

        device const float4* sp = reinterpret_cast<device const float4*>(past_ptr + ulong(c0) * 3ul);
        const float4 p0 = sp[0];
        const float4 p1 = sp[1];
        const float4 p2 = sp[2];
        const float4 st0 = float4(p0.x, p0.w, p1.z, p2.y);
        const float4 st1 = float4(p0.y, p1.x, p1.w, p2.z);
        const float4 st2 = float4(p0.z, p1.y, p2.x, p2.w);

        for (int t_loc = 0; t_loc < srows; ++t_loc) {
            const int t = first + t_loc;
            if (t_loc >= n_valid) {
                *reinterpret_cast<device float4*>(ro_raw_qkv + ulong(t) * conv_dim + ulong(c0)) = float4(0.0f);
                *reinterpret_cast<device float4*>(ro_qkv     + ulong(t) * conv_dim + ulong(c0)) = float4(0.0f);
                continue;
            }
            const float4 raw = *reinterpret_cast<device const float4*>(qkv_gate + ulong(t) * qg_stride + ulong(c0));
            s_v4[t_loc * 33 + int(lane)] = raw;
            *reinterpret_cast<device float4*>(ro_raw_qkv + ulong(t) * conv_dim + ulong(c0)) = raw;
        }

        for (int t_loc = n_valid - 1; t_loc >= 0; --t_loc) {
            const int a0 = is_tree ? int(gdn_anc_ptr[t_loc * 3 + 0]) : (t_loc - 3);
            const int a1 = is_tree ? int(gdn_anc_ptr[t_loc * 3 + 1]) : (t_loc - 2);
            const int a2 = is_tree ? int(gdn_anc_ptr[t_loc * 3 + 2]) : (t_loc - 1);
            const float4 x0 = (a0 >= 0 && a0 < n_valid) ? s_v4[a0 * 33 + int(lane)]
                                                        : (a0 == -3 ? st0 : (a0 == -2 ? st1 : st2));
            const float4 x1 = (a1 >= 0 && a1 < n_valid) ? s_v4[a1 * 33 + int(lane)]
                                                        : (a1 == -3 ? st0 : (a1 == -2 ? st1 : st2));
            const float4 x2 = (a2 >= 0 && a2 < n_valid) ? s_v4[a2 * 33 + int(lane)]
                                                        : (a2 == -3 ? st0 : (a2 == -2 ? st1 : st2));
            const float4 x3 = s_v4[t_loc * 33 + int(lane)];
            const float4 sum = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
            const float4 y4 = sum * gdn_fused_sig4(sum);
            s_v4[t_loc * 33 + int(lane)] = y4;
            const int t = first + t_loc;
            *reinterpret_cast<device float4*>(ro_qkv + ulong(t) * conv_dim + ulong(c0)) = y4;
        }
    } else if (lane < uint(COLS_PER_TG)) {
        const int c = v_head_base_ch + p * COLS_PER_TG + int(lane);
        device const float* wc = conv_w + ulong(c) * 4ul;
        const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
        device const float* st = past_ptr + ulong(c) * 3ul;
        const float st0 = st[0], st1 = st[1], st2 = st[2];

        threadgroup float* s_vf = reinterpret_cast<threadgroup float*>(s_v4);
        for (int t_loc = 0; t_loc < n_valid; ++t_loc) {
            const int t = first + t_loc;
            s_vf[t_loc * 132 + int(lane)] = qkv_gate[ulong(t) * qg_stride + ulong(c)];
        }
        for (int t_loc = n_valid - 1; t_loc >= 0; --t_loc) {
            const int a0 = is_tree ? int(gdn_anc_ptr[t_loc * 3 + 0]) : (t_loc - 3);
            const int a1 = is_tree ? int(gdn_anc_ptr[t_loc * 3 + 1]) : (t_loc - 2);
            const int a2 = is_tree ? int(gdn_anc_ptr[t_loc * 3 + 2]) : (t_loc - 1);
            const float x0 = (a0 >= 0 && a0 < n_valid) ? s_vf[a0 * 132 + int(lane)]
                                                       : (a0 == -3 ? st0 : (a0 == -2 ? st1 : st2));
            const float x1 = (a1 >= 0 && a1 < n_valid) ? s_vf[a1 * 132 + int(lane)]
                                                       : (a1 == -3 ? st0 : (a1 == -2 ? st1 : st2));
            const float x2 = (a2 >= 0 && a2 < n_valid) ? s_vf[a2 * 132 + int(lane)]
                                                       : (a2 == -3 ? st0 : (a2 == -2 ? st1 : st2));
            const float x3 = s_vf[t_loc * 132 + int(lane)];
            const float sum = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
            s_vf[t_loc * 132 + int(lane)] = sum * gdn_fused_sig(sum);
        }
    }
}

template <int P>
inline void gdn_fused_epilogue_half_solo_vec4(constant GdnA10FusedSoloArgs& a, int h, int rows, int n_valid,
                                              uint tid, uint sg, uint lane, threadgroup uint& s_is_last) {
    constexpr int N_SG = 4;
    const uint hd_slot = uint(h) * a.head_done_stride;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        s_is_last = (atomic_fetch_add_explicit(&a.head_done[hd_slot], 1u, memory_order_relaxed) == uint(P - 1))
                    ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    const ulong d_inner = ulong(a.v_heads) * 128ul;
    const ulong conv_dim = ulong(a.conv_dim);
    const ulong qg_stride = conv_dim + d_inner;
    const float eps = a.eps;
    const float4 ow4 = reinterpret_cast<device const float4*>(a.o_norm)[lane];

    for (int t = int(sg); t < rows; t += N_SG) {
        const ulong out_base = ulong(t) * d_inner + ulong(h) * 128ul + ulong(lane) * 4ul;
        if (t >= n_valid) {
            *reinterpret_cast<device half4*>(a.out_xh + out_base) = half4(0.0f);
            continue;
        }
        const float4 o4 = *reinterpret_cast<coherent(device) device const float4*>(a.gated_io + out_base);
        const float os = simd_sum(dot(o4, o4));
        const float inv_rms = rsqrt(os / 128.0f + eps);
        const float4 z4 = *reinterpret_cast<device const float4*>(
            a.qkv_gate + ulong(t) * qg_stride + conv_dim + ulong(h) * 128ul + ulong(lane) * 4ul);
        const float4 sig4 = 1.0f / (1.0f + exp(-z4));
        const float4 y4 = o4 * inv_rms * ow4 * sig4;
        *reinterpret_cast<device half4*>(a.out_xh + out_base) =
            half4(clamp(y4, float4(-65504.0f), float4(65504.0f)));
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_store_explicit(&a.head_done[hd_slot], 0u, memory_order_relaxed);
    }
}

template <int P>
inline void gdn_fused_epilogue_half_seqs_vec4(constant GdnA10FusedSeqsArgs& a,
                                              int si, int h, int first, int srows, int n_valid,
                                              uint tid, uint sg, uint lane, threadgroup uint& s_is_last) {
    constexpr int N_SG = 4;
    const uint hd_slot = uint(si * a.v_heads + h) * a.head_done_stride;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        s_is_last = (atomic_fetch_add_explicit(&a.head_done[hd_slot], 1u, memory_order_relaxed) == uint(P - 1))
                    ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    const ulong d_inner = ulong(a.v_heads) * 128ul;
    const ulong conv_dim = ulong(a.conv_dim);
    const ulong qg_stride = conv_dim + d_inner;
    const float eps = a.eps;
    const float4 ow4 = reinterpret_cast<device const float4*>(a.o_norm)[lane];

    for (int t_loc = int(sg); t_loc < srows; t_loc += N_SG) {
        const int t = first + t_loc;
        const ulong out_base = ulong(t) * d_inner + ulong(h) * 128ul + ulong(lane) * 4ul;
        if (t_loc >= n_valid) {
            *reinterpret_cast<device half4*>(a.out_xh + out_base) = half4(0.0f);
            continue;
        }
        const float4 o4 = *reinterpret_cast<coherent(device) device const float4*>(a.gated_io + out_base);
        const float os = simd_sum(dot(o4, o4));
        const float inv_rms = rsqrt(os / 128.0f + eps);
        const float4 z4 = *reinterpret_cast<device const float4*>(
            a.qkv_gate + ulong(t) * qg_stride + conv_dim + ulong(h) * 128ul + ulong(lane) * 4ul);
        const float4 sig4 = 1.0f / (1.0f + exp(-z4));
        const float4 y4 = o4 * inv_rms * ow4 * sig4;
        *reinterpret_cast<device half4*>(a.out_xh + out_base) =
            half4(clamp(y4, float4(-65504.0f), float4(65504.0f)));
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_store_explicit(&a.head_done[hd_slot], 0u, memory_order_relaxed);
    }
}

// Single-dispatch fused Solo Kernel (P in {4, 8}, MAX_M = 8): Grid {v_heads * P, 1, 1}, Threads 128.
// TGSM: s_q4 (4 KiB) + s_k4 (4 KiB) + s_v4 (4.125 KiB) + s_c/scalars (~0.4 KiB) ~= 12.5 KiB.
template <int P, bool STATE_BF16>
kernel void poly_a10_gdn_fused_conv_adjoint_solo_t(constant GdnA10FusedSoloArgs& a [[buffer(0)]],
                                                   uint tg [[threadgroup_position_in_grid]],
                                                   uint tid [[thread_index_in_threadgroup]],
                                                   uint sg [[simdgroup_index_in_threadgroup]],
                                                   uint lane [[thread_index_in_simdgroup]]) {
    static_assert(P == 4 || P == 8, "unsupported solo P");
    constexpr int DIM = 128;
    constexpr int N_SG = 4;
    constexpr int MAX_M = 8;
    constexpr int COLS_PER_TG = DIM / P;
    constexpr int J_PER_SG = COLS_PER_TG / N_SG;

    threadgroup float4 s_q4[MAX_M * 32];  // Prologue: q4 -> Step 1: overwritten in-place with z4
    threadgroup float4 s_k4[MAX_M * 32];  // Prologue: k4 -> Step 1: read-only
    threadgroup float4 s_v4[MAX_M * 33];  // Stride 33 float4 (132 floats) -> 0 bank conflicts
    threadgroup float  s_c[MAX_M * MAX_M];
    threadgroup float  s_dc[MAX_M];
    threadgroup float  s_sh[MAX_M];
    threadgroup char   s_par[MAX_M];
    threadgroup uint   s_is_last;

    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const int rows = a.rows;
    if (rows <= 0 || rows > MAX_M) return;

    const int h = int(tg) / P;
    const int p = int(tg) - h * P;
    if (h >= v_heads) return;
    const int hk = h % k_heads;
    const int j_tg0 = p * COLS_PER_TG;
    const int j_sg0 = j_tg0 + int(sg) * J_PER_SG;

    const ulong conv_dim = ulong(a.conv_dim);
    const ulong d_inner = ulong(DIM) * ulong(v_heads);
    const ulong qg_stride = conv_dim + d_inner;

    device const GdnA10FusedPolyTreeSpec16* d_tree = a.d_tree;
    const bool is_tree = (d_tree != nullptr && d_tree->is_linear == 0);
    const int n_valid = (d_tree != nullptr) ? max(0, min(rows, int(d_tree->n))) : rows;
    device const char* gdn_anc_ptr = is_tree ? &d_tree->gdn_anc[0][0] : nullptr;

    // Parallel 4-SG fused Stage-1 prologue (zero inter-SG barriers during prologue).
    if (sg == 0u) {
        gdn_fused_prologue_qk_v4<MAX_M, true>(
            a.qkv_gate, a.conv_w, a.past, a.ro_raw_qkv, a.ro_qkv,
            0, rows, n_valid, conv_dim, qg_stride, hk * DIM, a.eps,
            is_tree, gdn_anc_ptr, /*write_dram=*/(p == 0 && h < k_heads), lane, s_q4);
    } else if (sg == 1u) {
        gdn_fused_prologue_qk_v4<MAX_M, false>(
            a.qkv_gate, a.conv_w, a.past, a.ro_raw_qkv, a.ro_qkv,
            0, rows, n_valid, conv_dim, qg_stride, (k_heads + hk) * DIM, a.eps,
            is_tree, gdn_anc_ptr, /*write_dram=*/(p == 0 && h < k_heads), lane, s_k4);
    } else if (sg == 2u) {
        gdn_fused_prologue_v<MAX_M, COLS_PER_TG>(
            a.qkv_gate, a.conv_w, a.past, a.ro_raw_qkv, a.ro_qkv,
            0, rows, n_valid, conv_dim, qg_stride, (2 * k_heads + h) * DIM, p,
            is_tree, gdn_anc_ptr, lane, s_v4);
    } else {
        const float dt_h = a.dt[h];
        const float a_h = a.a_vec[h];
        if (int(lane) < rows) {
            const int t = int(lane);
            const ulong at = ulong(t) * ulong(v_heads) + ulong(h);
            if (t >= n_valid) {
                if (p == 0) {
                    a.ro_alpha[at] = 0.0f;
                    a.ro_beta[at] = 0.0f;
                }
            } else {
                device const float* ba = a.beta_alpha + ulong(t) * ulong(2 * v_heads);
                const float raw_b = ba[h];
                const float raw_a = ba[v_heads + h];
                const float g = raw_a + dt_h;
                const float alpha = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_h);
                const float beta = gdn_fused_sig(raw_b);
                s_dc[t] = alpha;
                s_sh[t] = beta;
                s_par[t] = is_tree ? d_tree->parent[t] : char(t - 1);
                if (p == 0) {
                    a.ro_alpha[at] = alpha;
                    a.ro_beta[at] = beta;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1: adjoint query back-propagation reading q4/k4 purely from TGSM.
    for (int m = int(sg); m < n_valid; m += N_SG) {
        if (lane < uint(MAX_M)) s_c[m * MAX_M + int(lane)] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float4 u4 = s_q4[m * 32 + int(lane)];
        int cur = m;
        for (int steps = 0; cur >= 0 && cur < n_valid && steps < n_valid; ++steps) {
            const float4 k4 = s_k4[cur * 32 + int(lane)];
            const float c = s_sh[cur] * simd_sum(dot(k4, u4));
            if (lane == 0u) s_c[m * MAX_M + cur] = c;
            u4 = s_dc[cur] * fma(float4(-c), k4, u4);
            cur = int(s_par[cur]);
        }
        s_q4[m * 32 + int(lane)] = u4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: S_0 * Z + y_path reading v_val purely from TGSM s_v4.
    threadgroup const float* s_vf = reinterpret_cast<threadgroup const float*>(&s_v4[0]);
    for (int jj = 0; jj < J_PER_SG; ++jj) {
        const int j = j_sg0 + jj;
        const int j_loc = j - j_tg0;
        const float4 s4 = gdn_fused_state_load4<STATE_BF16>(a.state, (ulong(h) * 128ul + ulong(j)) * 128ul, lane);
        const float v_val = (lane < uint(n_valid)) ? s_vf[int(lane) * 132 + j_loc] : 0.0f;
        int m = 0;
        for (; m + 3 < n_valid; m += 4) {
            const float c0 = (lane < uint(n_valid)) ? s_c[(m + 0) * MAX_M + int(lane)] : 0.0f;
            const float c1 = (lane < uint(n_valid)) ? s_c[(m + 1) * MAX_M + int(lane)] : 0.0f;
            const float c2 = (lane < uint(n_valid)) ? s_c[(m + 2) * MAX_M + int(lane)] : 0.0f;
            const float c3 = (lane < uint(n_valid)) ? s_c[(m + 3) * MAX_M + int(lane)] : 0.0f;
            const float o0 = simd_sum(fma(c0, v_val, dot(s4, s_q4[(m + 0) * 32 + int(lane)])));
            const float o1 = simd_sum(fma(c1, v_val, dot(s4, s_q4[(m + 1) * 32 + int(lane)])));
            const float o2 = simd_sum(fma(c2, v_val, dot(s4, s_q4[(m + 2) * 32 + int(lane)])));
            const float o3 = simd_sum(fma(c3, v_val, dot(s4, s_q4[(m + 3) * 32 + int(lane)])));
            if (lane == 0u) {
                a.gated_io[ulong(m + 0) * d_inner + ulong(h) * 128ul + ulong(j)] = o0;
                a.gated_io[ulong(m + 1) * d_inner + ulong(h) * 128ul + ulong(j)] = o1;
                a.gated_io[ulong(m + 2) * d_inner + ulong(h) * 128ul + ulong(j)] = o2;
                a.gated_io[ulong(m + 3) * d_inner + ulong(h) * 128ul + ulong(j)] = o3;
            }
        }
        for (; m < n_valid; ++m) {
            const float cm = (lane < uint(n_valid)) ? s_c[m * MAX_M + int(lane)] : 0.0f;
            const float o = simd_sum(fma(cm, v_val, dot(s4, s_q4[m * 32 + int(lane)])));
            if (lane == 0u) {
                a.gated_io[ulong(m) * d_inner + ulong(h) * 128ul + ulong(j)] = o;
            }
        }
        if (lane == 0u) {
            for (int mz = n_valid; mz < rows; ++mz) {
                a.gated_io[ulong(mz) * d_inner + ulong(h) * 128ul + ulong(j)] = 0.0f;
            }
        }
    }

    gdn_fused_epilogue_half_solo_vec4<P>(a, h, rows, n_valid, tid, sg, lane, s_is_last);
}

// Single-dispatch fused Multi-Seq Kernel (P = 4, MAX_M = 8): Grid {v_heads * 4, n_seqs, 1}, Threads 128.
// Supports linear (d_trees == nullptr), PolyTreeSpec (tree_is_spec16 == 0), and PolyTreeSpec16 (!= 0).
template <int P, bool STATE_BF16>
kernel void poly_a10_gdn_fused_conv_adjoint_seqs_t(constant GdnA10FusedSeqsArgs& a [[buffer(0)]],
                                                   uint2 tg [[threadgroup_position_in_grid]],
                                                   uint tid [[thread_index_in_threadgroup]],
                                                   uint sg [[simdgroup_index_in_threadgroup]],
                                                   uint lane [[thread_index_in_simdgroup]]) {
    static_assert(P == 4, "unsupported multi-seq P");
    constexpr int DIM = 128;
    constexpr int N_SG = 4;
    constexpr int MAX_M = 8;
    constexpr int COLS_PER_TG = DIM / P;
    constexpr int J_PER_SG = COLS_PER_TG / N_SG;

    threadgroup float4 s_q4[MAX_M * 32];
    threadgroup float4 s_k4[MAX_M * 32];
    threadgroup float4 s_v4[MAX_M * 33];
    threadgroup float  s_c[MAX_M * MAX_M];
    threadgroup float  s_dc[MAX_M];
    threadgroup float  s_sh[MAX_M];
    threadgroup char   s_par[MAX_M];
    threadgroup uint   s_is_last;

    const int si = int(tg.y);
    if (si >= a.n_seqs) return;
    const int first = a.d_segs ? a.d_segs->first[si] : a.first[si];
    const int srows = a.d_segs ? a.d_segs->rows[si] : a.rows[si];
    if (srows <= 0 || srows > MAX_M) return;

    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const int h = int(tg.x) / P;
    const int p = int(tg.x) - h * P;
    if (h >= v_heads) return;
    const int hk = h % k_heads;
    const int j_tg0 = p * COLS_PER_TG;
    const int j_sg0 = j_tg0 + int(sg) * J_PER_SG;

    const ulong conv_dim = ulong(a.conv_dim);
    const ulong d_inner = ulong(DIM) * ulong(v_heads);
    const ulong qg_stride = conv_dim + d_inner;

    bool is_tree = false;
    int n_valid = srows;
    device const char* gdn_anc_ptr = nullptr;
    device const char* par_ptr = nullptr;
    if (a.d_trees != nullptr) {
        const int tidx = a.d_segs ? a.d_segs->tree_idx[si] : a.tree_idx[si];
        if (a.tree_is_spec16 != 0) {
            device const GdnA10FusedPolyTreeSpec16* t16 =
                reinterpret_cast<device const GdnA10FusedPolyTreeSpec16*>(a.d_trees) + tidx;
            is_tree = (t16->is_linear == 0);
            n_valid = max(0, min(srows, int(t16->n)));
            if (is_tree) {
                gdn_anc_ptr = &t16->gdn_anc[0][0];
                par_ptr = &t16->parent[0];
            }
        } else {
            device const GdnA10FusedPolyTreeSpec* t8 =
                reinterpret_cast<device const GdnA10FusedPolyTreeSpec*>(a.d_trees) + tidx;
            is_tree = (t8->is_linear == 0);
            n_valid = max(0, min(srows, int(t8->n)));
            if (is_tree) {
                gdn_anc_ptr = &t8->gdn_anc[0][0];
                par_ptr = &t8->parent[0];
            }
        }
    }
    device const float* seq_past = a.past[si];

    if (sg == 0u) {
        gdn_fused_prologue_qk_v4<MAX_M, true>(
            a.qkv_gate, a.conv_w, seq_past, a.ro_raw_qkv, a.ro_qkv,
            first, srows, n_valid, conv_dim, qg_stride, hk * DIM, a.eps,
            is_tree, gdn_anc_ptr, /*write_dram=*/(p == 0 && h < k_heads), lane, s_q4);
    } else if (sg == 1u) {
        gdn_fused_prologue_qk_v4<MAX_M, false>(
            a.qkv_gate, a.conv_w, seq_past, a.ro_raw_qkv, a.ro_qkv,
            first, srows, n_valid, conv_dim, qg_stride, (k_heads + hk) * DIM, a.eps,
            is_tree, gdn_anc_ptr, /*write_dram=*/(p == 0 && h < k_heads), lane, s_k4);
    } else if (sg == 2u) {
        gdn_fused_prologue_v<MAX_M, COLS_PER_TG>(
            a.qkv_gate, a.conv_w, seq_past, a.ro_raw_qkv, a.ro_qkv,
            first, srows, n_valid, conv_dim, qg_stride, (2 * k_heads + h) * DIM, p,
            is_tree, gdn_anc_ptr, lane, s_v4);
    } else {
        const float dt_h = a.dt[h];
        const float a_h = a.a_vec[h];
        if (int(lane) < srows) {
            const int t_loc = int(lane);
            const int t = first + t_loc;
            const ulong at = ulong(t) * ulong(v_heads) + ulong(h);
            if (t_loc >= n_valid) {
                if (p == 0) {
                    a.ro_alpha[at] = 0.0f;
                    a.ro_beta[at] = 0.0f;
                }
            } else {
                device const float* ba = a.beta_alpha + ulong(t) * ulong(2 * v_heads);
                const float raw_b = ba[h];
                const float raw_a = ba[v_heads + h];
                const float g = raw_a + dt_h;
                const float alpha = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_h);
                const float beta = gdn_fused_sig(raw_b);
                s_dc[t_loc] = alpha;
                s_sh[t_loc] = beta;
                s_par[t_loc] = is_tree ? par_ptr[t_loc] : char(t_loc - 1);
                if (p == 0) {
                    a.ro_alpha[at] = alpha;
                    a.ro_beta[at] = beta;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int m = int(sg); m < n_valid; m += N_SG) {
        if (lane < uint(MAX_M)) s_c[m * MAX_M + int(lane)] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float4 u4 = s_q4[m * 32 + int(lane)];
        int cur = m;
        for (int steps = 0; cur >= 0 && cur < n_valid && steps < n_valid; ++steps) {
            const float4 k4 = s_k4[cur * 32 + int(lane)];
            const float c = s_sh[cur] * simd_sum(dot(k4, u4));
            if (lane == 0u) s_c[m * MAX_M + cur] = c;
            u4 = s_dc[cur] * fma(float4(-c), k4, u4);
            cur = int(s_par[cur]);
        }
        s_q4[m * 32 + int(lane)] = u4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* seq_state = a.state[si];
    threadgroup const float* s_vf = reinterpret_cast<threadgroup const float*>(&s_v4[0]);
    for (int jj = 0; jj < J_PER_SG; ++jj) {
        const int j = j_sg0 + jj;
        const int j_loc = j - j_tg0;
        const float4 s4 = gdn_fused_state_load4<STATE_BF16>(seq_state, (ulong(h) * 128ul + ulong(j)) * 128ul, lane);
        const float v_val = (lane < uint(n_valid)) ? s_vf[int(lane) * 132 + j_loc] : 0.0f;
        int m = 0;
        for (; m + 3 < n_valid; m += 4) {
            const float c0 = (lane < uint(n_valid)) ? s_c[(m + 0) * MAX_M + int(lane)] : 0.0f;
            const float c1 = (lane < uint(n_valid)) ? s_c[(m + 1) * MAX_M + int(lane)] : 0.0f;
            const float c2 = (lane < uint(n_valid)) ? s_c[(m + 2) * MAX_M + int(lane)] : 0.0f;
            const float c3 = (lane < uint(n_valid)) ? s_c[(m + 3) * MAX_M + int(lane)] : 0.0f;
            const float o0 = simd_sum(fma(c0, v_val, dot(s4, s_q4[(m + 0) * 32 + int(lane)])));
            const float o1 = simd_sum(fma(c1, v_val, dot(s4, s_q4[(m + 1) * 32 + int(lane)])));
            const float o2 = simd_sum(fma(c2, v_val, dot(s4, s_q4[(m + 2) * 32 + int(lane)])));
            const float o3 = simd_sum(fma(c3, v_val, dot(s4, s_q4[(m + 3) * 32 + int(lane)])));
            if (lane == 0u) {
                a.gated_io[ulong(first + m + 0) * d_inner + ulong(h) * 128ul + ulong(j)] = o0;
                a.gated_io[ulong(first + m + 1) * d_inner + ulong(h) * 128ul + ulong(j)] = o1;
                a.gated_io[ulong(first + m + 2) * d_inner + ulong(h) * 128ul + ulong(j)] = o2;
                a.gated_io[ulong(first + m + 3) * d_inner + ulong(h) * 128ul + ulong(j)] = o3;
            }
        }
        for (; m < n_valid; ++m) {
            const float cm = (lane < uint(n_valid)) ? s_c[m * MAX_M + int(lane)] : 0.0f;
            const float o = simd_sum(fma(cm, v_val, dot(s4, s_q4[m * 32 + int(lane)])));
            if (lane == 0u) {
                a.gated_io[ulong(first + m) * d_inner + ulong(h) * 128ul + ulong(j)] = o;
            }
        }
        if (lane == 0u) {
            for (int mz = n_valid; mz < srows; ++mz) {
                a.gated_io[ulong(first + mz) * d_inner + ulong(h) * 128ul + ulong(j)] = 0.0f;
            }
        }
    }

    gdn_fused_epilogue_half_seqs_vec4<P>(a, si, h, first, srows, n_valid, tid, sg, lane, s_is_last);
}

// Single-dispatch fused Multi-Seq Kernel (P = 1, MAX_M = 8): Grid {v_heads, n_seqs, 1}, Threads 128.
// Zero gated_io traffic, zero head_done atomics, zero seq_cst fences.
template <bool STATE_BF16>
kernel void poly_a10_gdn_fused_conv_adjoint_seqs_p1_t(constant GdnA10FusedSeqsArgs& a [[buffer(0)]],
                                                      uint2 tg [[threadgroup_position_in_grid]],
                                                      uint tid [[thread_index_in_threadgroup]],
                                                      uint sg [[simdgroup_index_in_threadgroup]],
                                                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr int DIM = 128;
    constexpr int N_SG = 4;
    constexpr int MAX_M = 8;

    threadgroup float4 s_q4[MAX_M * 32];
    threadgroup float4 s_k4[MAX_M * 32];
    threadgroup float4 s_v4[MAX_M * 33];
    threadgroup float  s_c[MAX_M * MAX_M];
    threadgroup float  s_ss[MAX_M][N_SG];
    threadgroup float  s_dc[MAX_M];
    threadgroup float  s_sh[MAX_M];
    threadgroup char   s_par[MAX_M];

    const int si = int(tg.y);
    if (si >= a.n_seqs) return;
    const int first = a.d_segs ? a.d_segs->first[si] : a.first[si];
    const int srows = a.d_segs ? a.d_segs->rows[si] : a.rows[si];
    if (srows <= 0 || srows > MAX_M) return;

    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const int h = int(tg.x);
    if (h >= v_heads) return;
    const int hk = h % k_heads;

    const ulong conv_dim = ulong(a.conv_dim);
    const ulong d_inner = ulong(DIM) * ulong(v_heads);
    const ulong qg_stride = conv_dim + d_inner;

    bool is_tree = false;
    int n_valid = srows;
    device const char* gdn_anc_ptr = nullptr;
    device const char* par_ptr = nullptr;
    if (a.d_trees != nullptr) {
        const int tidx = a.d_segs ? a.d_segs->tree_idx[si] : a.tree_idx[si];
        if (a.tree_is_spec16 != 0) {
            device const GdnA10FusedPolyTreeSpec16* t16 =
                reinterpret_cast<device const GdnA10FusedPolyTreeSpec16*>(a.d_trees) + tidx;
            is_tree = (t16->is_linear == 0);
            n_valid = max(0, min(srows, int(t16->n)));
            if (is_tree) {
                gdn_anc_ptr = &t16->gdn_anc[0][0];
                par_ptr = &t16->parent[0];
            }
        } else {
            device const GdnA10FusedPolyTreeSpec* t8 =
                reinterpret_cast<device const GdnA10FusedPolyTreeSpec*>(a.d_trees) + tidx;
            is_tree = (t8->is_linear == 0);
            n_valid = max(0, min(srows, int(t8->n)));
            if (is_tree) {
                gdn_anc_ptr = &t8->gdn_anc[0][0];
                par_ptr = &t8->parent[0];
            }
        }
    }
    device const float* seq_past = a.past[si];

    if (sg == 0u) {
        gdn_fused_prologue_qk_v4<MAX_M, true>(
            a.qkv_gate, a.conv_w, seq_past, a.ro_raw_qkv, a.ro_qkv,
            first, srows, n_valid, conv_dim, qg_stride, hk * DIM, a.eps,
            is_tree, gdn_anc_ptr, /*write_dram=*/(h < k_heads), lane, s_q4);
    } else if (sg == 1u) {
        gdn_fused_prologue_qk_v4<MAX_M, false>(
            a.qkv_gate, a.conv_w, seq_past, a.ro_raw_qkv, a.ro_qkv,
            first, srows, n_valid, conv_dim, qg_stride, (k_heads + hk) * DIM, a.eps,
            is_tree, gdn_anc_ptr, /*write_dram=*/(h < k_heads), lane, s_k4);
    } else if (sg == 2u) {
        gdn_fused_prologue_v<MAX_M, DIM>(
            a.qkv_gate, a.conv_w, seq_past, a.ro_raw_qkv, a.ro_qkv,
            first, srows, n_valid, conv_dim, qg_stride, (2 * k_heads + h) * DIM, /*p=*/0,
            is_tree, gdn_anc_ptr, lane, s_v4);
    } else {
        const float dt_h = a.dt[h];
        const float a_h = a.a_vec[h];
        if (int(lane) < srows) {
            const int t_loc = int(lane);
            const int t = first + t_loc;
            const ulong at = ulong(t) * ulong(v_heads) + ulong(h);
            if (t_loc >= n_valid) {
                a.ro_alpha[at] = 0.0f;
                a.ro_beta[at] = 0.0f;
            } else {
                device const float* ba = a.beta_alpha + ulong(t) * ulong(2 * v_heads);
                const float raw_b = ba[h];
                const float raw_a = ba[v_heads + h];
                const float g = raw_a + dt_h;
                const float alpha = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_h);
                const float beta = gdn_fused_sig(raw_b);
                s_dc[t_loc] = alpha;
                s_sh[t_loc] = beta;
                s_par[t_loc] = is_tree ? par_ptr[t_loc] : char(t_loc - 1);
                a.ro_alpha[at] = alpha;
                a.ro_beta[at] = beta;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int m = int(sg); m < n_valid; m += N_SG) {
        if (lane < uint(MAX_M)) s_c[m * MAX_M + int(lane)] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float4 u4 = s_q4[m * 32 + int(lane)];
        int cur = m;
        for (int steps = 0; cur >= 0 && cur < n_valid && steps < n_valid; ++steps) {
            const float4 k4 = s_k4[cur * 32 + int(lane)];
            const float c = s_sh[cur] * simd_sum(dot(k4, u4));
            if (lane == 0u) s_c[m * MAX_M + cur] = c;
            u4 = s_dc[cur] * fma(float4(-c), k4, u4);
            cur = int(s_par[cur]);
        }
        s_q4[m * 32 + int(lane)] = u4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float my_o[MAX_M];
#pragma clang loop unroll(full)
    for (int m = 0; m < MAX_M; ++m) my_o[m] = 0.0f;

    device const float* seq_state = a.state[si];
    threadgroup const float* s_vf = reinterpret_cast<threadgroup const float*>(&s_v4[0]);
    for (int jj = 0; jj < 32; ++jj) {
        const int j = int(sg) * 32 + jj;
        const float4 s4 = gdn_fused_state_load4<STATE_BF16>(seq_state, (ulong(h) * 128ul + ulong(j)) * 128ul, lane);
        const float v_val = (lane < uint(n_valid)) ? s_vf[int(lane) * 132 + j] : 0.0f;
        const bool take = (lane == uint(jj));
#pragma clang loop unroll(full)
        for (int mb = 0; mb < MAX_M; mb += 4) {
            if (mb + 3 < n_valid) {
                const float c0 = (lane < uint(n_valid)) ? s_c[(mb + 0) * MAX_M + int(lane)] : 0.0f;
                const float c1 = (lane < uint(n_valid)) ? s_c[(mb + 1) * MAX_M + int(lane)] : 0.0f;
                const float c2 = (lane < uint(n_valid)) ? s_c[(mb + 2) * MAX_M + int(lane)] : 0.0f;
                const float c3 = (lane < uint(n_valid)) ? s_c[(mb + 3) * MAX_M + int(lane)] : 0.0f;
                const float o0 = simd_sum(fma(c0, v_val, dot(s4, s_q4[(mb + 0) * 32 + int(lane)])));
                const float o1 = simd_sum(fma(c1, v_val, dot(s4, s_q4[(mb + 1) * 32 + int(lane)])));
                const float o2 = simd_sum(fma(c2, v_val, dot(s4, s_q4[(mb + 2) * 32 + int(lane)])));
                const float o3 = simd_sum(fma(c3, v_val, dot(s4, s_q4[(mb + 3) * 32 + int(lane)])));
                if (take) {
                    my_o[mb + 0] = o0;
                    my_o[mb + 1] = o1;
                    my_o[mb + 2] = o2;
                    my_o[mb + 3] = o3;
                }
            } else if (mb < n_valid) {
#pragma clang loop unroll(full)
                for (int k = 0; k < 4; ++k) {
                    if (mb + k < n_valid) {
                        const float cm = (lane < uint(n_valid)) ? s_c[(mb + k) * MAX_M + int(lane)] : 0.0f;
                        const float o = simd_sum(fma(cm, v_val, dot(s4, s_q4[(mb + k) * 32 + int(lane)])));
                        if (take) my_o[mb + k] = o;
                    }
                }
            }
        }
    }

#pragma clang loop unroll(full)
    for (int m = 0; m < MAX_M; ++m) {
        if (m < n_valid) {
            const float sg_ss = simd_sum(my_o[m] * my_o[m]);
            if (lane == 0u) s_ss[m][sg] = sg_ss;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int col = int(sg) * 32 + int(lane);
    const float ow = a.o_norm[col];
    const float eps = a.eps;

#pragma clang loop unroll(full)
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= srows) break;
        const int t = first + m;
        const ulong out_idx = ulong(t) * d_inner + ulong(h) * 128ul + ulong(col);
        if (m >= n_valid) {
            a.out_xh[out_idx] = half(0.0f);
        } else {
            const float ss = (s_ss[m][0] + s_ss[m][1]) + (s_ss[m][2] + s_ss[m][3]);
            const float inv_rms = rsqrt(ss / 128.0f + eps);
            const float z = a.qkv_gate[ulong(t) * qg_stride + conv_dim + ulong(h) * 128ul + ulong(col)];
            const float y = my_o[m] * inv_rms * ow * (1.0f / (1.0f + exp(-z)));
            a.out_xh[out_idx] = half(clamp(y, -65504.0f, 65504.0f));
        }
    }
}

#ifdef STRATA_GDN_BF16
template [[host_name("poly_a10_gdn_fused_conv_adjoint_solo_p4_bf16")]]
kernel decltype(poly_a10_gdn_fused_conv_adjoint_solo_t<4, true>) poly_a10_gdn_fused_conv_adjoint_solo_t<4, true>;

template [[host_name("poly_a10_gdn_fused_conv_adjoint_solo_p8_bf16")]]
kernel decltype(poly_a10_gdn_fused_conv_adjoint_solo_t<8, true>) poly_a10_gdn_fused_conv_adjoint_solo_t<8, true>;

template [[host_name("poly_a10_gdn_fused_conv_adjoint_seqs_p4_bf16")]]
kernel decltype(poly_a10_gdn_fused_conv_adjoint_seqs_t<4, true>) poly_a10_gdn_fused_conv_adjoint_seqs_t<4, true>;

template [[host_name("poly_a10_gdn_fused_conv_adjoint_seqs_p1_bf16")]]
kernel decltype(poly_a10_gdn_fused_conv_adjoint_seqs_p1_t<true>) poly_a10_gdn_fused_conv_adjoint_seqs_p1_t<true>;
#else
template [[host_name("poly_a10_gdn_fused_conv_adjoint_solo_p4")]]
kernel decltype(poly_a10_gdn_fused_conv_adjoint_solo_t<4, false>) poly_a10_gdn_fused_conv_adjoint_solo_t<4, false>;

template [[host_name("poly_a10_gdn_fused_conv_adjoint_solo_p8")]]
kernel decltype(poly_a10_gdn_fused_conv_adjoint_solo_t<8, false>) poly_a10_gdn_fused_conv_adjoint_solo_t<8, false>;

template [[host_name("poly_a10_gdn_fused_conv_adjoint_seqs_p4")]]
kernel decltype(poly_a10_gdn_fused_conv_adjoint_seqs_t<4, false>) poly_a10_gdn_fused_conv_adjoint_seqs_t<4, false>;

template [[host_name("poly_a10_gdn_fused_conv_adjoint_seqs_p1")]]
kernel decltype(poly_a10_gdn_fused_conv_adjoint_seqs_p1_t<false>) poly_a10_gdn_fused_conv_adjoint_seqs_p1_t<false>;
#endif
)MSL";

}  // namespace strata::poly::metal_detail
