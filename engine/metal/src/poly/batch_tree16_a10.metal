// metal/src/poly/batch_tree16_a10.metal - Dedicated Apple Silicon Metal kernels for multi-sequence
// B<=16 (PolyTreeSpec16, total_rows <= 64, n_seqs <= 64) speculative tree verification.
//
// Kernel groups:
//  1. 1-dispatch fused RO GDN Tree16 -> direct FP16 out_xh for B.wo (MAX_BRANCH = 2, lock-free
//     coherent last-TG-per-(seq,head) epilogue; 0 cross-TG spin-wait loops):
//       - poly_a10_gdn_fused_ro_seqs_tree16_p8[_bf16]
//       - poly_a10_gdn_fused_ro_seqs_tree16_p16[_bf16]
//  1B. 2-stage Adjoint RO GDN Tree16 -> direct FP16 out_xh (arbitrary max_branch_slot <= 7, 0 branch
//      checkpoint TGSM; P=1 zero-seq_cst/zero-gated_io/zero-head_done register epilogue +
//      P=8/16 vec4 4-SG lock-free coherent last-TG handoff):
//       - poly_a10_gdn_conv_l2_gates_ro_seqs_tree16_tgsm
//       - poly_a10_gdn_adjoint_seqs_tree16_s2_p{1,8,16}[_bf16]
//  2. Generic fallback RO GDN Tree16 (supports max_branch_slot <= 7, q_wo Q8_1, non-FP16 wo):
//       - q4_gdn_conv_l2_gates_ro_seqs_tree16_kernel
//       - q4_gdn_state_reg_ro_seqs_tree16_128_kernel[_bf16]
//       - q4_tree16_gdn_out_sigmoid_quant_{0,1}
//  3. PLE RO Tree16:
//       - q4_ple_ro_seqs_tree16_kernel
//  4. QSA RO Tree16 (4 kernels):
//       - q4_tree16_idx_stash_pool_seqs_kernel
//       - q4_tree16_qsa_score_spec_seqs_kernel
//       - q4_tree16_build_dense_sel_seqs_kernel
//       - q4_tree16_remap_sel_ids_seqs_kernel
#include <metal_stdlib>
using namespace metal;

constant int kTree16IdxRawRing = 128;

// Exact 448-byte mirror of strata::poly::PolyTreeSpec16 (engine/src/poly/poly_tree.hpp).
struct alignas(16) MetalPolyTreeSpec16 {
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
static_assert(sizeof(MetalPolyTreeSpec16) == 448, "MetalPolyTreeSpec16 size mismatch");
static_assert(__builtin_offsetof(MetalPolyTreeSpec16, n) == 0, "MetalPolyTreeSpec16::n offset");
static_assert(__builtin_offsetof(MetalPolyTreeSpec16, is_linear) == 1, "MetalPolyTreeSpec16::is_linear offset");
static_assert(__builtin_offsetof(MetalPolyTreeSpec16, max_branch_slot) == 2, "MetalPolyTreeSpec16::max_branch_slot offset");
static_assert(__builtin_offsetof(MetalPolyTreeSpec16, _pad) == 3, "MetalPolyTreeSpec16::_pad offset");
static_assert(__builtin_offsetof(MetalPolyTreeSpec16, parent) == 8, "MetalPolyTreeSpec16::parent offset");
static_assert(__builtin_offsetof(MetalPolyTreeSpec16, depth) == 24, "MetalPolyTreeSpec16::depth offset");
static_assert(__builtin_offsetof(MetalPolyTreeSpec16, branch_slot) == 40, "MetalPolyTreeSpec16::branch_slot offset");
static_assert(__builtin_offsetof(MetalPolyTreeSpec16, mask) == 56, "MetalPolyTreeSpec16::mask offset");
static_assert(__builtin_offsetof(MetalPolyTreeSpec16, anc) == 88, "MetalPolyTreeSpec16::anc offset");
static_assert(__builtin_offsetof(MetalPolyTreeSpec16, gdn_anc) == 344, "MetalPolyTreeSpec16::gdn_anc offset");
static_assert(__builtin_offsetof(MetalPolyTreeSpec16, ple_anc) == 392, "MetalPolyTreeSpec16::ple_anc offset");
static_assert(__builtin_offsetof(MetalPolyTreeSpec16, _tail_pad) == 440, "MetalPolyTreeSpec16::_tail_pad offset");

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

inline float bt16_sig(float x) {
    return 1.0f / (1.0f + exp(-x));
}

template <bool STATE_BF16>
inline float bt16_gdn_state_load(device const float* state_base, ulong elem_idx) {
#ifdef STRATA_GDN_BF16
    if (STATE_BF16) {
        return float(reinterpret_cast<device const bfloat*>(state_base)[elem_idx]);
    }
#endif
    return state_base[elem_idx];
}

template <bool STATE_BF16>
inline float4 bt16_gdn_state_load4(device const float* state_base, ulong row_off, uint lane) {
#ifdef STRATA_GDN_BF16
    if (STATE_BF16) {
        return float4(reinterpret_cast<device const bfloat4*>(
            reinterpret_cast<device const bfloat*>(state_base) + row_off)[lane]);
    }
#endif
    return reinterpret_cast<device const float4*>(state_base + row_off)[lane];
}

// ============================================================================
// 1. 1-Dispatch Fused Multi-Seq Read-Only GDN Tree16 -> Direct FP16 out_xh
// ============================================================================

struct BatchTree16GdnFusedArgs {
    device const float* qkv_gate;               // [total_rows, conv_dim + d_inner]
    device const float* beta_alpha;             // [total_rows, 2 * v_heads]
    device const float* conv_w;                 // [conv_dim, 4]
    device float* ro_raw_qkv;                   // [total_rows, conv_dim]
    device float* ro_qkv;                       // [total_rows, conv_dim]
    device float* ro_alpha;                     // [total_rows, v_heads]
    device float* ro_beta;                      // [total_rows, v_heads]
    device const float* dt;                     // [v_heads]
    device const float* a_vec;                  // [v_heads]
    device const float* o_norm;                 // [128]
    coherent(device) device float* gated_io;    // [total_rows, d_inner] (coherent cross-TG handoff)
    device half* out_xh;                        // [total_rows, d_inner] (FP16 output for B.wo)
    device atomic_uint* head_done;              // [>= n_seqs * v_heads] zero-initialized per-(seq,head) counter
    device const float* past[64];               // [conv_dim, 3] per seq (read-only)
    device const float* state[64];              // [v_heads, 128, 128] per seq (read-only)
    int first[64];
    int rows[64];
    int v_heads;
    int k_heads;
    int total_rows;
    int n_seqs;
    int conv_dim;
    float eps;
    device const MetalPolyTreeSpec16* d_trees;  // indexed by tree_idx[si] (max_branch_slot <= 2)
    int tree_idx[64];
    device const MetalStepTree16SegMeta* d_segs;
};
static_assert(sizeof(BatchTree16GdnFusedArgs) == 1936, "BatchTree16GdnFusedArgs size mismatch");
static_assert(sizeof(BatchTree16GdnFusedArgs) < 4096, "BatchTree16GdnFusedArgs exceeds Metal setBytes limit");
static_assert(__builtin_offsetof(BatchTree16GdnFusedArgs, gated_io) == 80, "gated_io offset");
static_assert(__builtin_offsetof(BatchTree16GdnFusedArgs, head_done) == 96, "head_done offset");
static_assert(__builtin_offsetof(BatchTree16GdnFusedArgs, past) == 104, "past offset");
static_assert(__builtin_offsetof(BatchTree16GdnFusedArgs, d_trees) == 1664, "d_trees offset");
static_assert(__builtin_offsetof(BatchTree16GdnFusedArgs, tree_idx) == 1672, "tree_idx offset");
static_assert(__builtin_offsetof(BatchTree16GdnFusedArgs, d_segs) == 1928, "d_segs offset");

template <int P>
inline void bt16_gdn_epilogue_half(constant BatchTree16GdnFusedArgs& a, int si, int h, int first, int srows,
                                   uint tid, threadgroup float* s_part, threadgroup uint& s_is_last) {
    const int hd_idx = (si * a.v_heads + h) * 32;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        s_is_last = (atomic_fetch_add_explicit(&a.head_done[hd_idx], 1u, memory_order_relaxed) == uint(P - 1))
                    ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    const int d_inner = a.v_heads * 128;
    const int conv_dim = a.conv_dim;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const float eps = a.eps;
    const float o_w = a.o_norm[tid];
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        const int t = first + t_loc;
        const ulong out_idx = ulong(t) * ulong(d_inner) + ulong(h) * 128ul + ulong(tid);
        const float o = a.gated_io[out_idx];
        threadgroup float* part = s_part + ((t_loc & 1) << 2);
        const float sq = simd_sum(o * o);
        if (lane == 0u) part[warp] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float os = part[0] + part[1] + part[2] + part[3];
        const float z = a.qkv_gate[ulong(t) * qg_stride + ulong(conv_dim) + ulong(h) * 128ul + ulong(tid)];
        const float y = o * rsqrt(os / 128.0f + eps) * o_w * bt16_sig(z);
        a.out_xh[out_idx] = half(clamp(y, -65504.0f, 65504.0f));
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_store_explicit(&a.head_done[hd_idx], 0u, memory_order_relaxed);
    }
}

template <int P, bool STATE_BF16 = false>
kernel void poly_a10_gdn_fused_ro_seqs_tree16(constant BatchTree16GdnFusedArgs& a [[buffer(0)]],
                                              uint2 tg [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]],
                                              uint sg [[simdgroup_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    static_assert(P == 8 || P == 16, "unsupported P");
    constexpr int DIM = 128;
    constexpr int MAX_BRANCH = 2;
    constexpr int COLS_PER_TG = DIM / P;
    constexpr int J_PER_SG = COLS_PER_TG / 4;

    threadgroup float s_branch_c[MAX_BRANCH][J_PER_SG][4][128];
    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_part[8];
    threadgroup uint s_is_last;

    const int si = int(tg.y);
    if (si >= a.n_seqs) return;
    const int first = a.d_segs ? a.d_segs->first[si] : a.first[si];
    const int srows = a.d_segs ? a.d_segs->rows[si] : a.rows[si];
    if (srows <= 0 || srows > 16) return;

    const int tidx = a.d_segs ? a.d_segs->tree_idx[si] : a.tree_idx[si];
    device const MetalPolyTreeSpec16* dt_spec = a.d_trees ? (a.d_trees + tidx) : nullptr;
    const bool is_tree = (dt_spec != nullptr && dt_spec->is_linear == 0);
    const int n_valid = (dt_spec != nullptr) ? min(srows, int(dt_spec->n)) : srows;

    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const int conv_dim = a.conv_dim;
    const int d_inner = v_heads * DIM;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const float eps = a.eps;
    const float q_scale = rsqrt(128.0f);

    const int h = int(tg.x) / P;
    const int p = int(tg.x) - h * P;
    const int hk = h % k_heads;
    const int j_sg0 = p * COLS_PER_TG + int(sg) * J_PER_SG;
    const bool write_qk_ro = (h == hk && p == 0);

    device const float* seq_past = a.past[si];
    device const float* seq_state = a.state[si];

    const int cq = hk * DIM + int(tid);
    const int ck = (k_heads + hk) * DIM + int(tid);
    device const float* wc_q = a.conv_w + ulong(cq) * 4ul;
    device const float* st_q = seq_past + ulong(cq) * 3ul;
    const float qw0 = wc_q[0], qw1 = wc_q[1], qw2 = wc_q[2], qw3 = wc_q[3];
    float qs0 = st_q[0], qs1 = st_q[1], qs2 = st_q[2];

    device const float* wc_k = a.conv_w + ulong(ck) * 4ul;
    device const float* st_k = seq_past + ulong(ck) * 3ul;
    const float kw0 = wc_k[0], kw1 = wc_k[1], kw2 = wc_k[2], kw3 = wc_k[3];
    float ks0 = st_k[0], ks1 = st_k[1], ks2 = st_k[2];

    const int cv = (2 * k_heads + h) * DIM + j_sg0 + int(lane);
    float vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f;
    if (lane < uint(J_PER_SG)) {
        device const float* wc_v = a.conv_w + ulong(cv) * 4ul;
        device const float* st_v = seq_past + ulong(cv) * 3ul;
        vw0 = wc_v[0]; vw1 = wc_v[1]; vw2 = wc_v[2]; vw3 = wc_v[3];
        vs0 = st_v[0]; vs1 = st_v[1]; vs2 = st_v[2];
    }

    // Scalar register conv4 Markov checkpoints for branch slots 0 and 1.
    float qs0_b0 = 0.0f, qs1_b0 = 0.0f, qs2_b0 = 0.0f;
    float ks0_b0 = 0.0f, ks1_b0 = 0.0f, ks2_b0 = 0.0f;
    float vs0_b0 = 0.0f, vs1_b0 = 0.0f, vs2_b0 = 0.0f;
    float qs0_b1 = 0.0f, qs1_b1 = 0.0f, qs2_b1 = 0.0f;
    float ks0_b1 = 0.0f, ks1_b1 = 0.0f, ks2_b1 = 0.0f;
    float vs0_b1 = 0.0f, vs1_b1 = 0.0f, vs2_b1 = 0.0f;

    const float dt_h = a.dt[h];
    const float a_h = a.a_vec[h];

    float c[J_PER_SG][4];
#pragma clang loop unroll(full)
    for (int m = 0; m < J_PER_SG; ++m) {
        const int j = j_sg0 + m;
        const ulong row_off = (ulong(h) * 128ul + ulong(j)) * 128ul;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            c[m][k] = bt16_gdn_state_load<STATE_BF16>(seq_state, row_off + ulong(lane + uint(k) * 32u));
        }
    }

    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        const int t = first + t_loc;
        const ulong out_row_h = ulong(t) * ulong(d_inner) + ulong(h) * 128ul;
        if (t_loc >= n_valid) {
            if (lane == 0u) {
#pragma clang loop unroll(full)
                for (int m = 0; m < J_PER_SG; ++m) {
                    a.gated_io[out_row_h + ulong(j_sg0 + m)] = 0.0f;
                }
            }
            continue;
        }
        if (is_tree && t_loc > 0) {
            const int par = int(dt_spec->parent[t_loc]);
            if (par >= 0 && par != t_loc - 1) {
                const int slot = int(dt_spec->branch_slot[par]);
                if (slot == 0) {
                    qs0 = qs0_b0; qs1 = qs1_b0; qs2 = qs2_b0;
                    ks0 = ks0_b0; ks1 = ks1_b0; ks2 = ks2_b0;
                    vs0 = vs0_b0; vs1 = vs1_b0; vs2 = vs2_b0;
#pragma clang loop unroll(full)
                    for (int m = 0; m < J_PER_SG; ++m) {
#pragma clang loop unroll(full)
                        for (int k = 0; k < 4; ++k) {
                            c[m][k] = s_branch_c[0][m][k][tid];
                        }
                    }
                } else if (slot == 1) {
                    qs0 = qs0_b1; qs1 = qs1_b1; qs2 = qs2_b1;
                    ks0 = ks0_b1; ks1 = ks1_b1; ks2 = ks2_b1;
                    vs0 = vs0_b1; vs1 = vs1_b1; vs2 = vs2_b1;
#pragma clang loop unroll(full)
                    for (int m = 0; m < J_PER_SG; ++m) {
#pragma clang loop unroll(full)
                        for (int k = 0; k < 4; ++k) {
                            c[m][k] = s_branch_c[1][m][k][tid];
                        }
                    }
                }
            }
        }

        const ulong qg_row = ulong(t) * qg_stride;
        const ulong qkv_row = ulong(t) * ulong(conv_dim);

        const float qr = a.qkv_gate[qg_row + ulong(cq)];
        const float kr = a.qkv_gate[qg_row + ulong(ck)];
        if (write_qk_ro) {
            a.ro_raw_qkv[qkv_row + ulong(cq)] = qr;
            a.ro_raw_qkv[qkv_row + ulong(ck)] = kr;
        }
        const float qsum = qs0 * qw0 + qs1 * qw1 + qs2 * qw2 + qr * qw3;
        qs0 = qs1; qs1 = qs2; qs2 = qr;
        float qy = qsum * bt16_sig(qsum);

        const float ksum = ks0 * kw0 + ks1 * kw1 + ks2 * kw2 + kr * kw3;
        ks0 = ks1; ks1 = ks2; ks2 = kr;
        float ky = ksum * bt16_sig(ksum);

        const float qss_sg = simd_sum(qy * qy);
        const float kss_sg = simd_sum(ky * ky);
        if (lane == 0u) {
            s_part[sg] = qss_sg;
            s_part[4u + sg] = kss_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float qss = s_part[0] + s_part[1] + s_part[2] + s_part[3];
        const float kss = s_part[4] + s_part[5] + s_part[6] + s_part[7];
        qy *= rsqrt(qss + eps);
        qy *= q_scale;
        ky *= rsqrt(kss + eps);
        if (write_qk_ro) {
            a.ro_qkv[qkv_row + ulong(cq)] = qy;
            a.ro_qkv[qkv_row + ulong(ck)] = ky;
        }
        s_q[tid] = qy;
        s_k[tid] = ky;

        float vy_lane = 0.0f;
        if (lane < uint(J_PER_SG)) {
            const float vr = a.qkv_gate[qg_row + ulong(cv)];
            a.ro_raw_qkv[qkv_row + ulong(cv)] = vr;
            const float vsum = vs0 * vw0 + vs1 * vw1 + vs2 * vw2 + vr * vw3;
            vs0 = vs1; vs1 = vs2; vs2 = vr;
            vy_lane = vsum * bt16_sig(vsum);
            a.ro_qkv[qkv_row + ulong(cv)] = vy_lane;
        }

        device const float* ba = a.beta_alpha + ulong(t) * ulong(2 * v_heads);
        const float raw_b = ba[h];
        const float raw_a = ba[v_heads + h];
        const float g = raw_a + dt_h;
        const float dc = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_h);
        const float sh = bt16_sig(raw_b);
        if (p == 0 && tid == 0u) {
            const ulong ab_idx = ulong(t) * ulong(v_heads) + ulong(h);
            a.ro_alpha[ab_idx] = dc;
            a.ro_beta[ab_idx] = sh;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q[4], kk[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            q[k]  = s_q[lane + uint(k) * 32u];
            kk[k] = s_k[lane + uint(k) * 32u];
        }

#pragma clang loop unroll(full)
        for (int m = 0; m < J_PER_SG; ++m) {
            const float v_val = simd_broadcast(vy_lane, ushort(m));
            float sk = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                sk = fma(dc * c[m][k], kk[k], sk);
            }
            sk = simd_sum(sk);
            const float delta = (v_val - sk) * sh;

            float o = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const float nv = fma(dc, c[m][k], kk[k] * delta);
                c[m][k] = nv;
                o = fma(nv, q[k], o);
            }
            o = simd_sum(o);
            if (lane == 0u) {
                a.gated_io[out_row_h + ulong(j_sg0 + m)] = o;
            }
        }

        if (is_tree) {
            const int bslot = int(dt_spec->branch_slot[t_loc]);
            if (bslot == 0) {
                qs0_b0 = qs0; qs1_b0 = qs1; qs2_b0 = qs2;
                ks0_b0 = ks0; ks1_b0 = ks1; ks2_b0 = ks2;
                vs0_b0 = vs0; vs1_b0 = vs1; vs2_b0 = vs2;
#pragma clang loop unroll(full)
                for (int m = 0; m < J_PER_SG; ++m) {
#pragma clang loop unroll(full)
                    for (int k = 0; k < 4; ++k) {
                        s_branch_c[0][m][k][tid] = c[m][k];
                    }
                }
            } else if (bslot == 1) {
                qs0_b1 = qs0; qs1_b1 = qs1; qs2_b1 = qs2;
                ks0_b1 = ks0; ks1_b1 = ks1; ks2_b1 = ks2;
                vs0_b1 = vs0; vs1_b1 = vs1; vs2_b1 = vs2;
#pragma clang loop unroll(full)
                for (int m = 0; m < J_PER_SG; ++m) {
#pragma clang loop unroll(full)
                    for (int k = 0; k < 4; ++k) {
                        s_branch_c[1][m][k][tid] = c[m][k];
                    }
                }
            }
        }
    }

    bt16_gdn_epilogue_half<P>(a, si, h, first, srows, tid, s_part, s_is_last);
}

#ifdef STRATA_GDN_BF16
template [[host_name("poly_a10_gdn_fused_ro_seqs_tree16_p8_bf16")]]
kernel decltype(poly_a10_gdn_fused_ro_seqs_tree16<8, true>) poly_a10_gdn_fused_ro_seqs_tree16<8, true>;

template [[host_name("poly_a10_gdn_fused_ro_seqs_tree16_p16_bf16")]]
kernel decltype(poly_a10_gdn_fused_ro_seqs_tree16<16, true>) poly_a10_gdn_fused_ro_seqs_tree16<16, true>;
#else
template [[host_name("poly_a10_gdn_fused_ro_seqs_tree16_p8")]]
kernel decltype(poly_a10_gdn_fused_ro_seqs_tree16<8, false>) poly_a10_gdn_fused_ro_seqs_tree16<8, false>;

template [[host_name("poly_a10_gdn_fused_ro_seqs_tree16_p16")]]
kernel decltype(poly_a10_gdn_fused_ro_seqs_tree16<16, false>) poly_a10_gdn_fused_ro_seqs_tree16<16, false>;
#endif

// ============================================================================
// 1B. 2-Stage Adjoint Multi-Seq Read-Only GDN Tree16 -> Direct FP16 out_xh
// ============================================================================
// Supports arbitrary PolyTreeSpec16 topologies (srows <= 16, max_branch_slot <= 7,
// total_rows <= 64, n_seqs <= 64) and FP32/BF16 S.s with zero branch-checkpoint TGSM.

// Stage 1: Grid {conv_heads, n_seqs, 1}, Threads 128. TGSM s_vr[16][128] (8 KiB) + s_part[8] (32 B).
kernel void poly_a10_gdn_conv_l2_gates_ro_seqs_tree16_tgsm(constant BatchTree16GdnFusedArgs& a [[buffer(0)]],
                                                           uint2 tg [[threadgroup_position_in_grid]],
                                                           uint d [[thread_index_in_threadgroup]],
                                                           uint sg [[simdgroup_index_in_threadgroup]],
                                                           uint lane [[thread_index_in_simdgroup]]) {
    constexpr int DIM = 128;
    const int k_heads = a.k_heads;
    const int v_heads = a.v_heads;
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = int(tg.x);
    const int si = int(tg.y);
    if (b >= conv_heads || si >= a.n_seqs) return;

    const int first = a.d_segs ? a.d_segs->first[si] : a.first[si];
    const int srows = a.d_segs ? a.d_segs->rows[si] : a.rows[si];
    if (srows <= 0 || srows > 16) return;

    const int tidx = a.d_segs ? a.d_segs->tree_idx[si] : a.tree_idx[si];
    device const MetalPolyTreeSpec16* dt_spec = a.d_trees ? (a.d_trees + tidx) : nullptr;
    const bool is_tree = (dt_spec != nullptr && dt_spec->is_linear == 0);
    const int n_valid = (dt_spec != nullptr) ? min(srows, int(dt_spec->n)) : srows;

    threadgroup float s_vr[16][128];
    threadgroup float s_part[8];

    const int conv_dim = a.conv_dim;
    const int d_inner = v_heads * DIM;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const int c = b * DIM + int(d);
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = rsqrt(128.0f);
    const float eps = a.eps;

    device const float* wc = a.conv_w + ulong(c) * 4ul;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    device const float* st = a.past[si] + ulong(c) * 3ul;
    const float st0 = st[0], st1 = st[1], st2 = st[2];

    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        const int t = first + t_loc;
        const ulong row_c = ulong(t) * ulong(conv_dim) + ulong(c);
        if (t_loc >= n_valid) {
            a.ro_raw_qkv[row_c] = 0.0f;
            a.ro_qkv[row_c] = 0.0f;
            continue;
        }
        const float v = a.qkv_gate[ulong(t) * qg_stride + ulong(c)];
        s_vr[t_loc][d] = v;
        a.ro_raw_qkv[row_c] = v;
    }

    for (int t_loc = 0; t_loc < n_valid; ++t_loc) {
        const int t = first + t_loc;
        const int a0 = is_tree ? int(dt_spec->gdn_anc[t_loc][0]) : (t_loc - 3);
        const int a1 = is_tree ? int(dt_spec->gdn_anc[t_loc][1]) : (t_loc - 2);
        const int a2 = is_tree ? int(dt_spec->gdn_anc[t_loc][2]) : (t_loc - 1);
        const float x0 = (a0 >= 0 && a0 < n_valid) ? s_vr[a0][d] : (a0 == -3 ? st0 : (a0 == -2 ? st1 : st2));
        const float x1 = (a1 >= 0 && a1 < n_valid) ? s_vr[a1][d] : (a1 == -3 ? st0 : (a1 == -2 ? st1 : st2));
        const float x2 = (a2 >= 0 && a2 < n_valid) ? s_vr[a2][d] : (a2 == -3 ? st0 : (a2 == -2 ? st1 : st2));
        const float sum = x0 * w0 + x1 * w1 + x2 * w2 + s_vr[t_loc][d] * w3;
        float y = sum * bt16_sig(sum);
        if (is_qk) {
            threadgroup float* part = s_part + ((t_loc & 1) << 2);
            const float ss_sg = simd_sum(y * y);
            if (lane == 0u) part[sg] = ss_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float ss = part[0] + part[1] + part[2] + part[3];
            y *= rsqrt(ss + eps);
            if (is_q) y *= q_scale;
        }
        a.ro_qkv[ulong(t) * ulong(conv_dim) + ulong(c)] = y;
    }

    if (!is_qk) {
        const int h = b - 2 * k_heads;
        if (h < v_heads) {
            const float dt_h = a.dt[h];
            const float a_h = a.a_vec[h];
            for (int t_loc = int(d); t_loc < srows; t_loc += DIM) {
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
                    a.ro_alpha[at] = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_h);
                    a.ro_beta[at] = bt16_sig(raw_b);
                }
            }
        }
    }
}

template <int P>
inline void bt16_gdn_epilogue_half_vec4(constant BatchTree16GdnFusedArgs& a,
                                        int si, int h, int first, int srows, int n_valid,
                                        uint tid, uint sg, uint lane, threadgroup uint& s_is_last) {
    constexpr int N_SG = 4;
    const int hd_idx = (si * a.v_heads + h) * 32;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        s_is_last = (atomic_fetch_add_explicit(&a.head_done[hd_idx], 1u, memory_order_relaxed) == uint(P - 1))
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
        atomic_store_explicit(&a.head_done[hd_idx], 0u, memory_order_relaxed);
    }
}

// Stage 2: MAX_M=16, P in {8, 16}, N_SG=4 (128 threads), ~9.2 KiB TGSM.
// Grid: {v_heads * P, n_seqs, 1}, Threads: 128.
template <int P, bool STATE_BF16>
kernel void poly_a10_gdn_adjoint_seqs_tree16_s2(constant BatchTree16GdnFusedArgs& a [[buffer(0)]],
                                                uint2 tg [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]],
                                                uint sg [[simdgroup_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]]) {
    static_assert(P == 8 || P == 16, "unsupported P");
    constexpr int DIM = 128;
    constexpr int N_SG = 4;
    constexpr int MAX_M = 16;
    constexpr int COLS_PER_TG = DIM / P;
    constexpr int J_PER_SG = COLS_PER_TG / N_SG;

    threadgroup float4 s_z4[MAX_M * 32];
    threadgroup float s_c[MAX_M * MAX_M];
    threadgroup float s_dc[MAX_M];
    threadgroup float s_sh[MAX_M];
    threadgroup char s_par[MAX_M];
    threadgroup uint s_is_last;

    const int si = int(tg.y);
    if (si >= a.n_seqs) return;
    const int first = a.d_segs ? a.d_segs->first[si] : a.first[si];
    const int srows = a.d_segs ? a.d_segs->rows[si] : a.rows[si];
    if (srows <= 0 || srows > MAX_M) return;

    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const int h = int(tg.x) / P;
    if (h >= v_heads) return;
    const int p = int(tg.x) - h * P;
    const int hk = h % k_heads;
    const int j_sg0 = p * COLS_PER_TG + int(sg) * J_PER_SG;

    const ulong keys = ulong(DIM) * ulong(k_heads);
    const ulong d_inner = ulong(DIM) * ulong(v_heads);
    const ulong row_n = 2ul * keys + d_inner;

    const int tidx = a.d_segs ? a.d_segs->tree_idx[si] : a.tree_idx[si];
    device const MetalPolyTreeSpec16* dt_spec = a.d_trees ? (a.d_trees + tidx) : nullptr;
    const bool is_tree = (dt_spec != nullptr && dt_spec->is_linear == 0);
    const int n_valid = (dt_spec != nullptr) ? min(srows, int(dt_spec->n)) : srows;

    if (tid < uint(n_valid)) {
        const int idx = int(tid);
        const int t = first + idx;
        s_dc[idx] = a.ro_alpha[ulong(t) * ulong(v_heads) + ulong(h)];
        s_sh[idx] = a.ro_beta[ulong(t) * ulong(v_heads) + ulong(h)];
        s_par[idx] = is_tree ? dt_spec->parent[idx] : char(idx - 1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1: 4-SG parallel adjoint query back-propagation along s_par.
    for (int m = int(sg); m < n_valid; m += N_SG) {
        if (lane < uint(MAX_M)) s_c[m * MAX_M + int(lane)] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float4 u4 = reinterpret_cast<device const float4*>(
            a.ro_qkv + ulong(first + m) * row_n + ulong(hk) * 128ul)[lane];
        int cur = m;
        for (int steps = 0; cur >= 0 && cur < n_valid && steps < n_valid; ++steps) {
            const float4 k4 = reinterpret_cast<device const float4*>(
                a.ro_qkv + ulong(first + cur) * row_n + keys + ulong(hk) * 128ul)[lane];
            const float c = s_sh[cur] * simd_sum(dot(k4, u4));
            if (lane == 0u) s_c[m * MAX_M + cur] = c;
            u4 = s_dc[cur] * fma(float4(-c), k4, u4);
            cur = int(s_par[cur]);
        }
        s_z4[m * 32 + int(lane)] = u4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: S_0 * Z + y_path in one coalesced float4/bfloat4 state read per column j.
    device const float* seq_state = a.state[si];
#pragma clang loop unroll(full)
    for (int jj = 0; jj < J_PER_SG; ++jj) {
        const int j = j_sg0 + jj;
        const float4 s4 = bt16_gdn_state_load4<STATE_BF16>(seq_state, (ulong(h) * 128ul + ulong(j)) * 128ul, lane);
        const float v_val = (lane < uint(n_valid))
                                ? a.ro_qkv[ulong(first + int(lane)) * row_n + 2ul * keys + ulong(h) * 128ul + ulong(j)]
                                : 0.0f;
        int m = 0;
        for (; m + 3 < n_valid; m += 4) {
            const float c0 = (lane < uint(n_valid)) ? s_c[(m + 0) * MAX_M + int(lane)] : 0.0f;
            const float c1 = (lane < uint(n_valid)) ? s_c[(m + 1) * MAX_M + int(lane)] : 0.0f;
            const float c2 = (lane < uint(n_valid)) ? s_c[(m + 2) * MAX_M + int(lane)] : 0.0f;
            const float c3 = (lane < uint(n_valid)) ? s_c[(m + 3) * MAX_M + int(lane)] : 0.0f;
            const float o0 = simd_sum(fma(c0, v_val, dot(s4, s_z4[(m + 0) * 32 + int(lane)])));
            const float o1 = simd_sum(fma(c1, v_val, dot(s4, s_z4[(m + 1) * 32 + int(lane)])));
            const float o2 = simd_sum(fma(c2, v_val, dot(s4, s_z4[(m + 2) * 32 + int(lane)])));
            const float o3 = simd_sum(fma(c3, v_val, dot(s4, s_z4[(m + 3) * 32 + int(lane)])));
            if (lane == 0u) {
                a.gated_io[ulong(first + m + 0) * d_inner + ulong(h) * 128ul + ulong(j)] = o0;
                a.gated_io[ulong(first + m + 1) * d_inner + ulong(h) * 128ul + ulong(j)] = o1;
                a.gated_io[ulong(first + m + 2) * d_inner + ulong(h) * 128ul + ulong(j)] = o2;
                a.gated_io[ulong(first + m + 3) * d_inner + ulong(h) * 128ul + ulong(j)] = o3;
            }
        }
        for (; m < n_valid; ++m) {
            const float cm = (lane < uint(n_valid)) ? s_c[m * MAX_M + int(lane)] : 0.0f;
            const float o = simd_sum(fma(cm, v_val, dot(s4, s_z4[m * 32 + int(lane)])));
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

    bt16_gdn_epilogue_half_vec4<P>(a, si, h, first, srows, n_valid, tid, sg, lane, s_is_last);
}

// Stage 2 (P=1): MAX_M=16, N_SG=4 (128 threads), 1 TG owns all 128 columns of (seq, head).
// Zero gated_io HBM traffic, zero seq_cst fences, zero head_done atomics, zero coherent(device).
// TGSM: s_z4 (8 KiB) + s_c (1 KiB) + s_ss (256 B) + s_dc/s_sh/s_par (~144 B) = ~9.4 KiB.
// Grid: {v_heads, n_seqs, 1}, Threads: 128.
template <bool STATE_BF16>
kernel void poly_a10_gdn_adjoint_seqs_tree16_s2_p1_t(constant BatchTree16GdnFusedArgs& a [[buffer(0)]],
                                                     uint2 tg [[threadgroup_position_in_grid]],
                                                     uint tid [[thread_index_in_threadgroup]],
                                                     uint sg [[simdgroup_index_in_threadgroup]],
                                                     uint lane [[thread_index_in_simdgroup]]) {
    constexpr int DIM = 128;
    constexpr int N_SG = 4;
    constexpr int MAX_M = 16;

    threadgroup float4 s_z4[MAX_M * 32];
    threadgroup float s_c[MAX_M * MAX_M];
    threadgroup float s_ss[MAX_M][N_SG];
    threadgroup float s_dc[MAX_M];
    threadgroup float s_sh[MAX_M];
    threadgroup char s_par[MAX_M];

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

    const ulong keys = ulong(DIM) * ulong(k_heads);
    const ulong d_inner = ulong(DIM) * ulong(v_heads);
    const ulong row_n = 2ul * keys + d_inner;

    const int tidx = a.d_segs ? a.d_segs->tree_idx[si] : a.tree_idx[si];
    device const MetalPolyTreeSpec16* dt_spec = a.d_trees ? (a.d_trees + tidx) : nullptr;
    const bool is_tree = (dt_spec != nullptr && dt_spec->is_linear == 0);
    const int n_valid = (dt_spec != nullptr) ? min(srows, int(dt_spec->n)) : srows;

    if (tid < uint(n_valid)) {
        const int idx = int(tid);
        const int t = first + idx;
        s_dc[idx] = a.ro_alpha[ulong(t) * ulong(v_heads) + ulong(h)];
        s_sh[idx] = a.ro_beta[ulong(t) * ulong(v_heads) + ulong(h)];
        s_par[idx] = is_tree ? dt_spec->parent[idx] : char(idx - 1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1: 4-SG parallel adjoint query back-propagation along s_par.
    for (int m = int(sg); m < n_valid; m += N_SG) {
        if (lane < uint(MAX_M)) s_c[m * MAX_M + int(lane)] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float4 u4 = reinterpret_cast<device const float4*>(
            a.ro_qkv + ulong(first + m) * row_n + ulong(hk) * 128ul)[lane];
        int cur = m;
        for (int steps = 0; cur >= 0 && cur < n_valid && steps < n_valid; ++steps) {
            const float4 k4 = reinterpret_cast<device const float4*>(
                a.ro_qkv + ulong(first + cur) * row_n + keys + ulong(hk) * 128ul)[lane];
            const float c = s_sh[cur] * simd_sum(dot(k4, u4));
            if (lane == 0u) s_c[m * MAX_M + cur] = c;
            u4 = s_dc[cur] * fma(float4(-c), k4, u4);
            cur = int(s_par[cur]);
        }
        s_z4[m * 32 + int(lane)] = u4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: each SG owns 32 contiguous columns j = sg*32 + jj; lane == jj captures o[m, j] in registers.
    float my_o[MAX_M];
#pragma clang loop unroll(full)
    for (int m = 0; m < MAX_M; ++m) my_o[m] = 0.0f;

    device const float* seq_state = a.state[si];
    for (int jj = 0; jj < 32; ++jj) {
        const int j = int(sg) * 32 + jj;
        const float4 s4 = bt16_gdn_state_load4<STATE_BF16>(seq_state, (ulong(h) * 128ul + ulong(j)) * 128ul, lane);
        const float v_val = (lane < uint(n_valid))
                                ? a.ro_qkv[ulong(first + int(lane)) * row_n + 2ul * keys + ulong(h) * 128ul + ulong(j)]
                                : 0.0f;
        const bool take = (lane == uint(jj));
#pragma clang loop unroll(full)
        for (int mb = 0; mb < MAX_M; mb += 4) {
            if (mb + 3 < n_valid) {
                const float c0 = (lane < uint(n_valid)) ? s_c[(mb + 0) * MAX_M + int(lane)] : 0.0f;
                const float c1 = (lane < uint(n_valid)) ? s_c[(mb + 1) * MAX_M + int(lane)] : 0.0f;
                const float c2 = (lane < uint(n_valid)) ? s_c[(mb + 2) * MAX_M + int(lane)] : 0.0f;
                const float c3 = (lane < uint(n_valid)) ? s_c[(mb + 3) * MAX_M + int(lane)] : 0.0f;
                const float o0 = simd_sum(fma(c0, v_val, dot(s4, s_z4[(mb + 0) * 32 + int(lane)])));
                const float o1 = simd_sum(fma(c1, v_val, dot(s4, s_z4[(mb + 1) * 32 + int(lane)])));
                const float o2 = simd_sum(fma(c2, v_val, dot(s4, s_z4[(mb + 2) * 32 + int(lane)])));
                const float o3 = simd_sum(fma(c3, v_val, dot(s4, s_z4[(mb + 3) * 32 + int(lane)])));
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
                        const float o = simd_sum(fma(cm, v_val, dot(s4, s_z4[(mb + k) * 32 + int(lane)])));
                        if (take) my_o[mb + k] = o;
                    }
                }
            }
        }
    }

    // In-TG register RMSNorm + sigmoid(z) -> coalesced FP16 out_xh write (0 device fences, 0 atomics).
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
    const ulong conv_dim = ulong(a.conv_dim);
    const ulong qg_stride = conv_dim + d_inner;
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
template [[host_name("poly_a10_gdn_adjoint_seqs_tree16_s2_p1_bf16")]]
kernel decltype(poly_a10_gdn_adjoint_seqs_tree16_s2_p1_t<true>) poly_a10_gdn_adjoint_seqs_tree16_s2_p1_t<true>;

template [[host_name("poly_a10_gdn_adjoint_seqs_tree16_s2_p8_bf16")]]
kernel decltype(poly_a10_gdn_adjoint_seqs_tree16_s2<8, true>) poly_a10_gdn_adjoint_seqs_tree16_s2<8, true>;

template [[host_name("poly_a10_gdn_adjoint_seqs_tree16_s2_p16_bf16")]]
kernel decltype(poly_a10_gdn_adjoint_seqs_tree16_s2<16, true>) poly_a10_gdn_adjoint_seqs_tree16_s2<16, true>;
#else
template [[host_name("poly_a10_gdn_adjoint_seqs_tree16_s2_p1")]]
kernel decltype(poly_a10_gdn_adjoint_seqs_tree16_s2_p1_t<false>) poly_a10_gdn_adjoint_seqs_tree16_s2_p1_t<false>;

template [[host_name("poly_a10_gdn_adjoint_seqs_tree16_s2_p8")]]
kernel decltype(poly_a10_gdn_adjoint_seqs_tree16_s2<8, false>) poly_a10_gdn_adjoint_seqs_tree16_s2<8, false>;

template [[host_name("poly_a10_gdn_adjoint_seqs_tree16_s2_p16")]]
kernel decltype(poly_a10_gdn_adjoint_seqs_tree16_s2<16, false>) poly_a10_gdn_adjoint_seqs_tree16_s2<16, false>;
#endif

// ============================================================================
// 2. Generic Fallback Multi-Seq RO GDN Tree16 (supports max_branch_slot <= 7)
// ============================================================================

struct BatchTree16GdnFallbackArgs {
    device void* p[10];  // [0] qkv_gate, [1] beta_alpha, [2] conv_w, [3] ro_qkv, [4] ro_alpha,
                         // [5] ro_beta, [6] dt, [7] a_vec, [8] out, [9] ro_raw_qkv
    device const void* state[64];  // past[si] in pass 1, state[si] in pass 2
    device const MetalPolyTreeSpec16* d_trees;
    int first[64];
    int rows[64];
    int tree_idx[64];
    int s_dim;
    int v_heads;
    int k_heads;
    int total_rows;
    int n_seqs;
    int conv_dim;
    float eps;
    int _pad;
};
static_assert(sizeof(BatchTree16GdnFallbackArgs) == 1400, "BatchTree16GdnFallbackArgs size mismatch");
static_assert(sizeof(BatchTree16GdnFallbackArgs) < 4096, "BatchTree16GdnFallbackArgs exceeds Metal setBytes limit");
static_assert(__builtin_offsetof(BatchTree16GdnFallbackArgs, state) == 80, "state offset");
static_assert(__builtin_offsetof(BatchTree16GdnFallbackArgs, d_trees) == 592, "d_trees offset");
static_assert(__builtin_offsetof(BatchTree16GdnFallbackArgs, first) == 600, "first offset");
static_assert(__builtin_offsetof(BatchTree16GdnFallbackArgs, s_dim) == 1368, "s_dim offset");

template <bool STATE_BF16>
kernel void q4_gdn_state_reg_ro_seqs_tree16_128_kernel_t(constant BatchTree16GdnFallbackArgs& a [[buffer(0)]],
                                                         uint2 group [[threadgroup_position_in_grid]],
                                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_branch_c[7][4][128];
    const int dim = 128;
    const int n_head = a.v_heads;
    const int k_heads = a.k_heads;
    const int si = int(group.y);
    if (si >= a.n_seqs) return;
    const int first = a.first[si];
    const int srows = a.rows[si];
    if (srows <= 0 || srows > 16) return;

    const int bx = int(group.x);
    const int per_head = dim / 4;
    const int h = bx / per_head;
    const int hk = h % k_heads;
    const int j = (bx % per_head) * 4 + int(tid >> 5u);
    const int lane = int(tid & 31u);
    if (j >= dim) return;

    device const float* qkv = static_cast<device const float*>(a.p[3]);
    device const float* decay = static_cast<device const float*>(a.p[4]);
    device const float* share = static_cast<device const float*>(a.p[5]);
    device const float* s = static_cast<device const float*>(a.state[si]);
    device float* out = static_cast<device float*>(a.p[8]);
    device const MetalPolyTreeSpec16* d_tree = a.d_trees + a.tree_idx[si];

    const ulong keys = ulong(dim) * ulong(k_heads);
    const ulong d_inner = ulong(dim) * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;
    const ulong mine = (ulong(h) * ulong(dim) + ulong(j)) * ulong(dim);

    float c[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) c[k] = bt16_gdn_state_load<STATE_BF16>(s, mine + ulong(lane + k * 32));

    const bool is_tree = (d_tree != nullptr && d_tree->is_linear == 0);
    const int n_valid = (d_tree != nullptr) ? min(srows, int(d_tree->n)) : srows;
    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        const int row = first + t_loc;
        if (t_loc >= n_valid) {
            if (lane == 0) out[ulong(row) * d_inner + ulong(h) * ulong(dim) + ulong(j)] = 0.0f;
            continue;
        }
        if (is_tree && t_loc > 0) {
            const int par = int(d_tree->parent[t_loc]);
            if (par >= 0 && par != t_loc - 1) {
                const int slot = int(d_tree->branch_slot[par]);
                if (slot >= 0 && slot < 7) {
#pragma clang loop unroll(full)
                    for (int k = 0; k < 4; ++k) c[k] = s_branch_c[slot][k][tid];
                }
            }
        }
        device const float* x = qkv + ulong(row) * row_n;
        float qa[4], ka[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            qa[k] = x[ulong(hk) * ulong(dim) + ulong(lane + k * 32)];
            ka[k] = x[keys + ulong(hk) * ulong(dim) + ulong(lane + k * 32)];
        }
        const float va = x[2ul * keys + ulong(h) * ulong(dim) + ulong(j)];
        const float da = decay[ulong(row) * ulong(n_head) + ulong(h)];
        const float sa = share[ulong(row) * ulong(n_head) + ulong(h)];
        float sk = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) sk = fma(da * c[k], ka[k], sk);
        sk = simd_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            const float nv = fma(da, c[k], ka[k] * delta);
            c[k] = nv;
            o = fma(nv, qa[k], o);
        }
        o = simd_sum(o);
        if (lane == 0) out[ulong(row) * d_inner + ulong(h) * ulong(dim) + ulong(j)] = o;
        if (is_tree) {
            const int bslot = int(d_tree->branch_slot[t_loc]);
            if (bslot >= 0 && bslot < 7) {
#pragma clang loop unroll(full)
                for (int k = 0; k < 4; ++k) s_branch_c[bslot][k][tid] = c[k];
            }
        }
    }
}

#ifdef STRATA_GDN_BF16
template [[host_name("q4_gdn_state_reg_ro_seqs_tree16_128_kernel_bf16")]]
kernel decltype(q4_gdn_state_reg_ro_seqs_tree16_128_kernel_t<true>) q4_gdn_state_reg_ro_seqs_tree16_128_kernel_t<true>;
#else
template [[host_name("q4_gdn_state_reg_ro_seqs_tree16_128_kernel")]]
kernel decltype(q4_gdn_state_reg_ro_seqs_tree16_128_kernel_t<false>) q4_gdn_state_reg_ro_seqs_tree16_128_kernel_t<false>;

inline float bt16_block_sum_128(float v, threadgroup float* part, uint tid) {
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    v = simd_sum(v);
    if (lane == 0u) part[warp] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = part[0] + part[1] + part[2] + part[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline float bt16_q8_1_finite(float x) {
    return isfinite(x) ? clamp(x, -65504.0f, 65504.0f) : 0.0f;
}

inline void bt16_q8_put(device uchar* row_q, int elem_idx, float xi) {
    const float amax = simd_max(abs(xi));
    float sum = xi;
    for (uint k = 16u; k > 0u; k >>= 1u) sum += simd_shuffle_xor(sum, k);
    const float d = bt16_q8_1_finite(amax / 127.0f);
    char q = 0;
    if (amax != 0.0f && d != 0.0f) {
        const float rq = round(xi / d);
        q = char(clamp(rq, -127.0f, 127.0f));
    }
    device uchar* blk = row_q + ulong(elem_idx >> 5) * 36ul;
    reinterpret_cast<device char*>(blk + 4)[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) {
        reinterpret_cast<device half*>(blk)[0] = half(d);
        reinterpret_cast<device half*>(blk)[1] = half(bt16_q8_1_finite(sum));
    }
}

kernel void q4_gdn_conv_l2_gates_ro_seqs_tree16_kernel(constant BatchTree16GdnFallbackArgs& a [[buffer(0)]],
                                                       uint2 group [[threadgroup_position_in_grid]],
                                                       uint d [[thread_index_in_threadgroup]]) {
    const int s_dim = a.s_dim;
    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const int total_rows = a.total_rows;
    const float eps = a.eps;
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = int(group.x);
    const int si = int(group.y);

    if (b == conv_heads) {
        if (si != 0) return;
        device const float* beta_alpha = static_cast<device const float*>(a.p[1]);
        device float* alpha_out = static_cast<device float*>(a.p[4]);
        device float* beta_out = static_cast<device float*>(a.p[5]);
        device const float* dt = static_cast<device const float*>(a.p[6]);
        device const float* a_vec = static_cast<device const float*>(a.p[7]);
        const int total = total_rows * v_heads;
        for (int at = int(d); at < total; at += s_dim) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            device const float* ba = beta_alpha + ulong(t) * ulong(2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_vec[h]);
            beta_out[at] = bt16_sig(raw_b);
        }
        return;
    }

    if (si >= a.n_seqs) return;
    const int first = a.first[si];
    const int srows = a.rows[si];
    if (srows <= 0 || srows > 16 || first < 0 || first + srows > total_rows) return;

    threadgroup float part[4];
    const int conv_dim = a.conv_dim;
    const int d_inner = v_heads * s_dim;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const int c = b * s_dim + int(d);
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = rsqrt(float(s_dim));

    device const float* qkv_gate = static_cast<device const float*>(a.p[0]);
    device const float* wc = static_cast<device const float*>(a.p[2]) + ulong(c) * 4ul;
    device const float* st = static_cast<device const float*>(a.state[si]) + ulong(c) * 3ul;
    device float* qkv_out = static_cast<device float*>(a.p[3]);
    device float* ro_raw_qkv = static_cast<device float*>(a.p[9]);
    device const MetalPolyTreeSpec16* d_tree = a.d_trees + a.tree_idx[si];
    const int n_valid = min(srows, int(d_tree->n));

    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const float st0 = st[0], st1 = st[1], st2 = st[2];

    float vr[16];
    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        const int row = first + t_loc;
        const float v = qkv_gate[ulong(row) * qg_stride + ulong(c)];
        vr[t_loc] = v;
        ro_raw_qkv[ulong(row) * ulong(conv_dim) + ulong(c)] = v;
    }

    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        if (t_loc >= n_valid) {
            qkv_out[ulong(first + t_loc) * ulong(conv_dim) + ulong(c)] = 0.0f;
            continue;
        }
        const int a0 = int(d_tree->gdn_anc[t_loc][0]);
        const int a1 = int(d_tree->gdn_anc[t_loc][1]);
        const int a2 = int(d_tree->gdn_anc[t_loc][2]);
        const float x0 = (a0 >= 0) ? vr[a0] : (a0 == -3 ? st0 : (a0 == -2 ? st1 : st2));
        const float x1 = (a1 >= 0) ? vr[a1] : (a1 == -2 ? st1 : st2);
        const float x2 = (a2 >= 0) ? vr[a2] : st2;
        const float sum = x0 * w0 + x1 * w1 + x2 * w2 + vr[t_loc] * w3;
        float y = sum * bt16_sig(sum);
        if (is_qk) {
            const float ss = bt16_block_sum_128(y * y, part, d);
            y *= rsqrt(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[ulong(first + t_loc) * ulong(conv_dim) + ulong(c)] = y;
    }
}

struct BatchTree16GdnOutArgs {
    device const float* qkv_gate;
    device const float* o_norm;
    device float* out;
    device uchar* out_xq;
    int s_dim;
    int v_heads;
    int conv_dim;
    float eps;
};
static_assert(sizeof(BatchTree16GdnOutArgs) == 48, "BatchTree16GdnOutArgs size mismatch");

template <bool QUANT>
kernel void q4_tree16_gdn_out_sigmoid_quant_kernel(constant BatchTree16GdnOutArgs& a [[buffer(0)]],
                                                   uint bh [[threadgroup_position_in_grid]],
                                                   uint d [[thread_index_in_threadgroup]]) {
    threadgroup float part[4];
    const int s_dim = a.s_dim;
    const int v_heads = a.v_heads;
    const int conv_dim = a.conv_dim;
    const float eps = a.eps;
    const int t = int(bh) / v_heads;
    const int h = int(bh) - t * v_heads;
    const int d_inner = v_heads * s_dim;
    const ulong qg_stride = ulong(conv_dim + d_inner);

    const ulong at = ulong(bh) * ulong(s_dim) + d;
    const float o = a.out[at];
    const float os = bt16_block_sum_128(o * o, part, d);
    const float z = a.qkv_gate[ulong(t) * qg_stride + ulong(conv_dim) + ulong(h * s_dim) + d];
    const float y = o * rsqrt(os / float(s_dim) + eps) * a.o_norm[d] * bt16_sig(z);
    a.out[at] = y;
    if (QUANT) {
        device uchar* q_row = a.out_xq + ulong(t) * ulong(d_inner >> 5) * 36ul;
        bt16_q8_put(q_row, h * s_dim + int(d), y);
    }
}
template [[host_name("q4_tree16_gdn_out_sigmoid_quant_0")]]
kernel decltype(q4_tree16_gdn_out_sigmoid_quant_kernel<false>) q4_tree16_gdn_out_sigmoid_quant_kernel<false>;
template [[host_name("q4_tree16_gdn_out_sigmoid_quant_1")]]
kernel decltype(q4_tree16_gdn_out_sigmoid_quant_kernel<true>) q4_tree16_gdn_out_sigmoid_quant_kernel<true>;

// ============================================================================
// 3. PLE Multi-Seq Read-Only Tree16 Kernel
// ============================================================================

struct BatchTree16PleArgs {
    device void* p[5];  // [0] conv_in, [1] gated, [2] w_conv, [3] ro_in, [4] hidden
    device const void* hist[64];
    device const MetalPolyTreeSpec16* d_trees;
    int first[64];
    int rows[64];
    int tree_idx[64];
    int channels;
    int conv_k;
    int dil;
    int n_seqs;
    int total_rows;
    int _pad;
    device const MetalStepTree16SegMeta* d_segs;
};
static_assert(sizeof(BatchTree16PleArgs) == 1360, "BatchTree16PleArgs size mismatch");
static_assert(sizeof(BatchTree16PleArgs) < 4096, "BatchTree16PleArgs exceeds Metal setBytes limit");
static_assert(__builtin_offsetof(BatchTree16PleArgs, hist) == 40, "hist offset");
static_assert(__builtin_offsetof(BatchTree16PleArgs, d_trees) == 552, "d_trees offset");
static_assert(__builtin_offsetof(BatchTree16PleArgs, channels) == 1328, "channels offset");
static_assert(__builtin_offsetof(BatchTree16PleArgs, d_segs) == 1352, "d_segs offset");

kernel void q4_ple_ro_seqs_tree16_kernel(constant BatchTree16PleArgs& a [[buffer(0)]],
                                         uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x);
    const int si = int(gid.y);
    const int channels = a.channels;
    if (c >= channels || si >= a.n_seqs) return;
    const int conv_k = a.conv_k;
    const int dil = a.dil;
    const int hlen = (conv_k - 1) * dil;
    const int first = a.d_segs ? a.d_segs->first[si] : a.first[si];
    const int srows = a.d_segs ? a.d_segs->rows[si] : a.rows[si];
    if (srows <= 0 || srows > 16 || hlen <= 0 || hlen > 16 || first < 0 || first + srows > a.total_rows) return;

    device const float* conv_in = static_cast<device const float*>(a.p[0]);
    device const float* gated   = static_cast<device const float*>(a.p[1]);
    device const float* w_conv  = static_cast<device const float*>(a.p[2]);
    device float* ro_in         = static_cast<device float*>(a.p[3]);
    device float* hidden        = static_cast<device float*>(a.p[4]);
    device const float* hist    = static_cast<device const float*>(a.hist[si]);
    const int tidx = a.d_segs ? a.d_segs->tree_idx[si] : a.tree_idx[si];
    device const MetalPolyTreeSpec16* d_tree = a.d_trees + tidx;
    const int n_valid = min(srows, int(d_tree->n));

    float h[16];
    float xv[16];
    device const float* hc_ptr = hist + ulong(c) * ulong(hlen);
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        const ulong idx = ulong(first + t_loc) * ulong(channels) + ulong(c);
        const float x_cur = conv_in[idx];
        xv[t_loc] = x_cur;
        ro_in[idx] = x_cur;
    }

    const bool is_lin = (d_tree->is_linear != 0);
    device const float* wc = w_conv + ulong(c) * ulong(conv_k);
    for (int t_loc = 0; t_loc < n_valid; ++t_loc) {
        const int dep = is_lin ? t_loc : int(d_tree->depth[t_loc]);
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) {
            const int lag = (conv_k - 1 - k) * dil;
            const float tap = (dep >= lag)
                ? xv[is_lin ? (t_loc - lag) : int(d_tree->anc[t_loc][dep - lag])]
                : h[hlen + dep - lag];
            sum = fma(tap, wc[k], sum);
        }
        sum = fma(xv[t_loc], wc[conv_k - 1], sum);
        const ulong idx = ulong(first + t_loc) * ulong(channels) + ulong(c);
        const float act = sum * bt16_sig(sum);
        hidden[idx] += gated[idx] + act;
    }
}

// ============================================================================
// 4. QSA Multi-Seq Tree16 Kernels (stash+pool, score_spec, dense_sel, remap)
// ============================================================================

struct BatchTree16QsaArgs {
    device void* p[4];
    device const void* rings[64];
    device const long* at;
    device const MetalPolyTreeSpec16* d_trees;
    int first[64];
    int rows[64];
    int tree_idx[64];
    int n[8];
    float f[4];
    int n_seqs;
    int total_rows;
    device const MetalStepTree16SegMeta* d_segs;
};
static_assert(sizeof(BatchTree16QsaArgs) == 1392, "BatchTree16QsaArgs size mismatch");
static_assert(sizeof(BatchTree16QsaArgs) < 4096, "BatchTree16QsaArgs exceeds Metal setBytes limit");
static_assert(__builtin_offsetof(BatchTree16QsaArgs, rings) == 32, "rings offset");
static_assert(__builtin_offsetof(BatchTree16QsaArgs, at) == 544, "at offset");
static_assert(__builtin_offsetof(BatchTree16QsaArgs, d_trees) == 552, "d_trees offset");
static_assert(__builtin_offsetof(BatchTree16QsaArgs, n) == 1328, "n offset");
static_assert(__builtin_offsetof(BatchTree16QsaArgs, n_seqs) == 1376, "n_seqs offset");
static_assert(__builtin_offsetof(BatchTree16QsaArgs, d_segs) == 1384, "d_segs offset");

inline bool bt16_find_seg(constant BatchTree16QsaArgs& a, int r, thread int& si_out, thread int& u_out) {
    if (a.d_segs != nullptr) {
        if (r < 0 || r >= a.total_rows) return false;
        const int si = a.d_segs->row_seg[r];
        if (si < 0 || si >= a.n_seqs) return false;
        si_out = si;
        u_out = a.d_segs->row_off[r];
        return true;
    }
    for (int s = 0; s < a.n_seqs; ++s) {
        const int f = a.first[s];
        const int sr = a.rows[s];
        if (r >= f && r < f + sr) {
            si_out = s;
            u_out = r - f;
            return true;
        }
    }
    return false;
}

inline int bt16_seg_first(constant BatchTree16QsaArgs& a, int si) {
    return a.d_segs ? a.d_segs->first[si] : a.first[si];
}

inline int bt16_seg_tree_idx(constant BatchTree16QsaArgs& a, int si) {
    return a.d_segs ? a.d_segs->tree_idx[si] : a.tree_idx[si];
}

kernel void q4_tree16_build_dense_sel_seqs_kernel(constant BatchTree16QsaArgs& a [[buffer(0)]],
                                                  uint b [[threadgroup_position_in_grid]],
                                                  uint tid [[thread_index_in_threadgroup]]) {
    const int r = int(b);
    if (r >= a.total_rows) return;
    int si = 0, u = 0;
    if (!bt16_find_seg(a, r, si, u)) return;

    device int* sel_ids = static_cast<device int*>(a.p[0]);
    device int* sel_count = static_cast<device int*>(a.p[1]);
    const int seg_first = bt16_seg_first(a, si);
    device const MetalPolyTreeSpec16* d_tree = a.d_trees + bt16_seg_tree_idx(a, si);
    const long cap = long(a.n[0]);
    const long p0 = a.at[2 * seg_first];
    const int dep = int(d_tree->depth[u]);
    const long lim0 = (p0 < cap) ? p0 : cap;
    device int* dst = sel_ids + ulong(r) * ulong(a.n[0]);
    for (long k = long(tid); k < lim0; k += 256l) dst[k] = int(k);
    if (int(tid) <= dep && p0 + long(tid) < cap) {
        dst[p0 + long(tid)] = int(p0 + long(int(d_tree->anc[u][tid])));
    }
    if (tid == 0u) {
        const long cnt = p0 + long(dep) + 1l;
        sel_count[r] = int((cnt < cap) ? cnt : cap);
    }
}

kernel void q4_tree16_idx_stash_pool_seqs_kernel(constant BatchTree16QsaArgs& a [[buffer(0)]],
                                                 uint u_row [[threadgroup_position_in_grid]],
                                                 uint d [[thread_index_in_threadgroup]]) {
    threadgroup float s_vec[256];
    threadgroup float s_part[8];
    const int r = int(u_row);
    const int idx_dim = a.n[0];
    const int idx_block = a.n[1];
    const int n_rot = a.n[2];
    const float theta_scale = a.f[0];
    const float eps = a.f[1];
    if (r >= a.total_rows || int(d) >= idx_dim) return;

    device const float* idx_kraw = static_cast<device const float*>(a.p[0]);
    device const float* w_k_norm = static_cast<device const float*>(a.p[1]);
    device float* ro_kraw_dst = static_cast<device float*>(a.p[2]);
    device float* spec_pool_dst = static_cast<device float*>(a.p[3]);

    ro_kraw_dst[ulong(r) * ulong(idx_dim) + ulong(d)] = idx_kraw[ulong(r) * ulong(idx_dim) + ulong(d)];
    if (!spec_pool_dst) return;

    int si = 0, u = 0;
    if (!bt16_find_seg(a, r, si, u)) return;

    const int seg_first = bt16_seg_first(a, si);
    device const MetalPolyTreeSpec16* d_tree = a.d_trees + bt16_seg_tree_idx(a, si);
    device const float* ring = static_cast<device const float*>(a.rings[si]);
    device const float* idx_kraw_seg = idx_kraw + ulong(seg_first) * ulong(idx_dim);
    const long p0 = a.at[2 * seg_first];
    const long t0 = a.at[2 * seg_first + 1];
    const int dep = int(d_tree->depth[u]);
    const long p_u = p0 + long(dep);
    if (p_u < long(idx_block - 1) || (p_u % long(idx_block)) != long(idx_block - 1)) return;

    float sum = 0.0f;
    for (int k = 0; k < idx_block; ++k) {
        const long pk = p_u - long(idx_block - 1 - k);
        device const float* src = (pk >= p0)
            ? (idx_kraw_seg + ulong(int(d_tree->anc[u][pk - p0])) * ulong(idx_dim))
            : (ring + ulong(pk & (kTree16IdxRawRing - 1)) * ulong(idx_dim));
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

    const long turn_first = t0 + long(dep) - long(idx_block - 1);
    const uint half_rot = uint(n_rot) >> 1u;
    device float* dst = spec_pool_dst + ulong(r) * ulong(idx_dim);
    if (d < half_rot) {
        const float rp = float(turn_first);
        const float theta = rp * pow(theta_scale, float(d));
        const float c = precise::cos(theta);
        const float s = precise::sin(theta);
        const float x0 = s_vec[d];
        const float x1 = s_vec[d + half_rot];
        dst[d] = x0 * c - x1 * s;
        dst[d + half_rot] = x0 * s + x1 * c;
    } else if (int(d) >= n_rot) {
        dst[d] = s_vec[d];
    }
}

kernel void q4_tree16_qsa_score_spec_seqs_kernel(constant BatchTree16QsaArgs& a [[buffer(0)]],
                                                 uint b [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]]) {
    const int r = int(b);
    if (r >= a.total_rows) return;
    int si = 0, u = 0;
    if (!bt16_find_seg(a, r, si, u)) return;

    const int score_stride = a.n[0];
    const int max_blocks = a.n[1];
    const int idx_heads = a.n[2];
    const int idx_dim = a.n[3];
    const int idx_block = a.n[4];

    device const float* idx_q = static_cast<device const float*>(a.p[0]);
    device const float* spec_pool = static_cast<device const float*>(a.p[1]);
    device float* score = static_cast<device float*>(a.p[2]);
    const int seg_first = bt16_seg_first(a, si);
    device const MetalPolyTreeSpec16* d_tree = a.d_trees + bt16_seg_tree_idx(a, si);

    const long p0 = a.at[2 * seg_first];
    const int dep = int(d_tree->depth[u]);
    const long n_comm = p0 / long(idx_block);
    const long nv = (p0 + long(dep) + 1l) / long(idx_block);
    const int n_spec = int(nv - n_comm);
    if (n_spec <= 0) return;

    const int w = int(tid >> 5u);
    const uint l = tid & 31u;
    const float inv_sqrt_d = rsqrt(float(idx_dim));
    device const float* qt = idx_q + ulong(r) * ulong(idx_heads * idx_dim);
    const bool aligned16 = (a.n[5] != 0);

    for (int s = w; s < n_spec; s += 4) {
        const long blk = n_comm + long(s);
        if (blk >= long(max_blocks)) break;
        const int d_end = int((blk + 1l) * long(idx_block) - 1l - p0);
        if (d_end < 0 || d_end > dep) continue;
        const int v = int(d_tree->anc[u][d_end]);
        device const float* kb = spec_pool + ulong(seg_first + v) * ulong(idx_dim);
        float total = 0.0f;
        if (aligned16) {
            const float4 k4 = *reinterpret_cast<device const float4*>(kb + l * 4u);
            for (int h = 0; h < idx_heads; ++h) {
                const float4 q4 = *reinterpret_cast<device const float4*>(qt + ulong(h) * 128ul + l * 4u);
                float d = dot(k4, q4);
                d = simd_sum(d);
                total += (d > 0.0f ? d : 0.0f);
            }
        } else {
            for (int h = 0; h < idx_heads; ++h) {
                device const float* qh = qt + ulong(h) * ulong(idx_dim);
                float d = 0.0f;
                for (int i = int(l); i < idx_dim; i += 32) d = fma(kb[i], qh[i], d);
                d = simd_sum(d);
                total += (d > 0.0f ? d : 0.0f);
            }
        }
        if (l == 0u) score[ulong(r) * ulong(score_stride) + ulong(blk)] = total * inv_sqrt_d;
    }
}

kernel void q4_tree16_remap_sel_ids_seqs_kernel(constant BatchTree16QsaArgs& a [[buffer(0)]],
                                                uint b [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint s_has_invalid;
    const int r = int(b);
    if (r >= a.total_rows) return;
    int si = 0, u = 0;
    if (!bt16_find_seg(a, r, si, u)) return;

    device int* sel_ids = static_cast<device int*>(a.p[0]);
    device int* sel_count = static_cast<device int*>(a.p[1]);
    const int seg_first = bt16_seg_first(a, si);
    device const MetalPolyTreeSpec16* d_tree = a.d_trees + bt16_seg_tree_idx(a, si);
    const int sel_cap = a.n[0];
    const long p0 = a.at[2 * seg_first];
    const int dep = int(d_tree->depth[u]);
    const int cnt = min(sel_count[r], sel_cap);

    if (tid == 0u) s_has_invalid = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device int* dst = sel_ids + ulong(r) * ulong(sel_cap);
    uint local_bad = 0u;
    for (int j = int(tid); j < cnt; j += 256) {
        const long c = long(dst[j]);
        if (c >= p0) {
            const long d_off = c - p0;
            if (d_off <= long(dep)) {
                dst[j] = int(p0 + long(int(d_tree->anc[u][d_off])));
            } else {
                dst[j] = -1;
                local_bad = 1u;
            }
        }
    }
    if (local_bad != 0u) s_has_invalid = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u && s_has_invalid != 0u) {
        int out_cnt = 0;
        for (int j = 0; j < cnt; ++j) {
            const int v = dst[j];
            if (v >= 0) dst[out_cnt++] = v;
        }
        sel_count[r] = out_cnt;
    }
}
#endif  // !STRATA_GDN_BF16
