// metal/src/poly/solo_tree16_presubmit.metal - Pure public Metal 4 cross-queue pre-submit
// kernels for solo Tree16 decode (Greedy T<=0 and Residual Leviathan T>0).
//
// Zero spin-wait shaders. All cross-queue synchronization uses standard Metal MTLEvent /
// MTLSharedEvent via cudaEventRecord + gpu::metal::submit -> cudaStreamWaitEvent + cudaGraphLaunch.
// `poly_a10_solo_tree16_verify_and_stage` MUST be compiled with fast_math=false (MTL::MathModeSafe).
#include <metal_stdlib>
using namespace metal;

struct SoloTree16CommitPlan {
    int kept_n;
    uint flags;
    uint path_lo;
    uint path_hi;
};
static_assert(sizeof(SoloTree16CommitPlan) == 16, "SoloTree16CommitPlan size mismatch");
static_assert(__builtin_offsetof(SoloTree16CommitPlan, kept_n) == 0, "plan.kept_n offset");
static_assert(__builtin_offsetof(SoloTree16CommitPlan, flags) == 4, "plan.flags offset");
static_assert(__builtin_offsetof(SoloTree16CommitPlan, path_lo) == 8, "plan.path_lo offset");
static_assert(__builtin_offsetof(SoloTree16CommitPlan, path_hi) == 12, "plan.path_hi offset");

struct SoloGdnRoLayerMetal {
    device float* past;
    device float* state;
    device const float* raw_qkv;
    device const float* qkv;
    device const float* alpha;
    device const float* beta;
};
static_assert(sizeof(SoloGdnRoLayerMetal) == 48, "SoloGdnRoLayerMetal size mismatch");

struct SoloGdnCommitArgs {
    device const SoloGdnRoLayerMetal* layers;
    device const SoloTree16CommitPlan* plan;
    int s_dim;
    int v_heads;
    int k_heads;
    int state_blocks;
};
static_assert(sizeof(SoloGdnCommitArgs) == 32, "SoloGdnCommitArgs size mismatch");

static inline int solo_plan_path_at(uint path_lo, uint path_hi, int step) {
    const uint w = (step < 8) ? path_lo : path_hi;
    const uint sh = uint((step & 7) * 4);
    return int((w >> sh) & 0xFu);
}

#ifdef STRATA_SOLO_T16_GDN_COMMIT_V2

// Vectorized P=8 (J_PER_SG=4, 4 conv heads/TG) float4/bfloat4 fast_math device-indirect GDN commit
// across all layers. Compiled into separate library poly_solo_tree16_presubmit_v2[_bf16] (fast_math=true)
// so `poly_a10_solo_tree16_verify_and_stage` strictly stays in the fast_math=false library.
// Bit-for-bit identical math and layout to `q4_gdn_commit_all_layers_v2_kernel_t` in gdn_a10.metal.
#ifdef STRATA_GDN_BF16
inline bfloat4 solo_gdn_v2_f32x4_to_bf16x4_rtne(float4 v) {
    const uint4 u = as_type<uint4>(v);
    const bool4 is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
    const uint4 r = (u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u;
    return as_type<bfloat4>(ushort4(select(r, uint4(0x7FC0u), is_nan)));
}
#endif

template <bool STATE_BF16>
inline float4 solo_gdn_v2_state_load4(device const float* state_base, ulong row_off, uint lane) {
#ifdef STRATA_GDN_BF16
    if (STATE_BF16) {
        return float4(reinterpret_cast<device const bfloat4*>(
            reinterpret_cast<device const bfloat*>(state_base) + row_off)[lane]);
    }
#endif
    return reinterpret_cast<device const float4*>(state_base + row_off)[lane];
}

template <bool STATE_BF16>
inline void solo_gdn_v2_state_store4(device float* state_base, ulong row_off, uint lane, float4 v) {
#ifdef STRATA_GDN_BF16
    if (STATE_BF16) {
        reinterpret_cast<device bfloat4*>(
            reinterpret_cast<device bfloat*>(state_base) + row_off)[lane] = solo_gdn_v2_f32x4_to_bf16x4_rtne(v);
        return;
    }
#endif
    reinterpret_cast<device float4*>(state_base + row_off)[lane] = v;
}

template <bool STATE_BF16 = false>
kernel void poly_a10_solo_t16_gdn_commit_all_layers_v2_t(constant SoloGdnCommitArgs& a [[buffer(0)]],
                                                         uint2 tg [[threadgroup_position_in_grid]],
                                                         uint sg [[simdgroup_index_in_threadgroup]],
                                                         uint lane [[thread_index_in_simdgroup]]) {
    const SoloTree16CommitPlan plan = *a.plan;
    const int n_keep = plan.kept_n;
    if (n_keep <= 0 || n_keep > 16) return;

    const SoloGdnRoLayerMetal info = a.layers[tg.y];
    const int n_head = a.v_heads;
    const int k_heads = a.k_heads;
    const int state_blocks = a.state_blocks;  // v_heads * 8

    const int bx = int(tg.x);
    if (bx >= state_blocks) {
        const int conv_heads = 2 * k_heads + n_head;
        const int conv_dim = conv_heads * 128;
        const int cb = (bx - state_blocks) * 4 + int(sg);
        if (cb >= conv_heads) return;
        device float4* p4 = reinterpret_cast<device float4*>(
            info.past + ulong(cb) * 384ul + ulong(lane) * 12ul);
        const float4 a0 = p4[0];
        const float4 a1 = p4[1];
        const float4 a2 = p4[2];
        float4 s0 = float4(a0.x, a0.w, a1.z, a2.y);
        float4 s1 = float4(a0.y, a1.x, a1.w, a2.z);
        float4 s2 = float4(a0.z, a1.y, a2.x, a2.w);
        const ulong c4_off = ulong(cb) * 128ul + ulong(lane) * 4ul;
        for (int step = 0; step < n_keep; ++step) {
            const int row = solo_plan_path_at(plan.path_lo, plan.path_hi, step);
            const float4 v4 = *reinterpret_cast<device const float4*>(
                info.raw_qkv + ulong(row) * ulong(conv_dim) + c4_off);
            s0 = s1;
            s1 = s2;
            s2 = v4;
        }
        p4[0] = float4(s0.x, s1.x, s2.x, s0.y);
        p4[1] = float4(s1.y, s2.y, s0.z, s1.z);
        p4[2] = float4(s2.z, s0.w, s1.w, s2.w);
        return;
    }

    const int h = bx >> 3;
    const int p = bx & 7;
    const int hk = h % k_heads;
    const int j_sg0 = p * 16 + int(sg) * 4;

    const ulong keys = ulong(128) * ulong(k_heads);
    const ulong d_inner = ulong(128) * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;

    float4 c[4];
#pragma clang loop unroll(full)
    for (int m = 0; m < 4; ++m) {
        const ulong mine = (ulong(h) * 128ul + ulong(j_sg0 + m)) * 128ul;
        c[m] = solo_gdn_v2_state_load4<STATE_BF16>(info.state, mine, lane);
    }

    const ulong k_off = keys + ulong(hk) * 128ul + ulong(lane) * 4ul;
    const ulong v_off = 2ul * keys + ulong(h) * 128ul + ulong(j_sg0);

    for (int step = 0; step < n_keep; ++step) {
        const int row = solo_plan_path_at(plan.path_lo, plan.path_hi, step);
        device const float* x = info.qkv + ulong(row) * row_n;
        const float4 ka4 = *reinterpret_cast<device const float4*>(x + k_off);
        const float4 va4 = *reinterpret_cast<device const float4*>(x + v_off);
        const float da = info.alpha[ulong(row) * ulong(n_head) + ulong(h)];
        const float sa = info.beta[ulong(row) * ulong(n_head) + ulong(h)];

        const float d0 = dot(c[0], ka4);
        const float d1 = dot(c[1], ka4);
        const float d2 = dot(c[2], ka4);
        const float d3 = dot(c[3], ka4);
        const float dl0 = (va4.x - simd_sum(d0) * da) * sa;
        const float dl1 = (va4.y - simd_sum(d1) * da) * sa;
        const float dl2 = (va4.z - simd_sum(d2) * da) * sa;
        const float dl3 = (va4.w - simd_sum(d3) * da) * sa;
        c[0] = fma(float4(da), c[0], ka4 * dl0);
        c[1] = fma(float4(da), c[1], ka4 * dl1);
        c[2] = fma(float4(da), c[2], ka4 * dl2);
        c[3] = fma(float4(da), c[3], ka4 * dl3);
    }

#pragma clang loop unroll(full)
    for (int m = 0; m < 4; ++m) {
        const ulong mine = (ulong(h) * 128ul + ulong(j_sg0 + m)) * 128ul;
        solo_gdn_v2_state_store4<STATE_BF16>(info.state, mine, lane, c[m]);
    }
}

#ifdef STRATA_GDN_BF16
template [[host_name("poly_a10_solo_t16_gdn_commit_all_layers_v2_bf16")]]
kernel decltype(poly_a10_solo_t16_gdn_commit_all_layers_v2_t<true>) poly_a10_solo_t16_gdn_commit_all_layers_v2_t<true>;
#else
template [[host_name("poly_a10_solo_t16_gdn_commit_all_layers_v2_f32")]]
kernel decltype(poly_a10_solo_t16_gdn_commit_all_layers_v2_t<false>) poly_a10_solo_t16_gdn_commit_all_layers_v2_t<false>;
#endif

#else  // !STRATA_SOLO_T16_GDN_COMMIT_V2

constant int kSoloTopKCap = 64;
constant int kSoloIdxRawRing = 128;
constant uint kSoloTopKOverflow = 1u << 0;
constant uint kSoloTopKNonFinite = 1u << 1;
constant float kSoloHalfMax = 65504.0f;

struct SoloLikeliest {
    int token;
    float prob;
};
static_assert(sizeof(SoloLikeliest) == 8, "SoloLikeliest size mismatch");

struct SoloTopKRow {
    int ids[kSoloTopKCap];
    float vals[kSoloTopKCap];
    int count;
    uint flags;
    float total_exp_sum;
    uint pad;
};
static_assert(sizeof(SoloTopKRow) == 528, "SoloTopKRow size mismatch");

struct SoloTree16GpuVerOut {
    SoloTree16CommitPlan plan;
    int next_token;
    int right;
    int rng_draws;
    int fallback_reason;
    char cpath_idx[16];
    int acc_toks[16];
};
static_assert(sizeof(SoloTree16GpuVerOut) == 112, "SoloTree16GpuVerOut size mismatch");
static_assert(__builtin_offsetof(SoloTree16GpuVerOut, plan) == 0, "out.plan offset");
static_assert(__builtin_offsetof(SoloTree16GpuVerOut, next_token) == 16, "out.next_token offset");
static_assert(__builtin_offsetof(SoloTree16GpuVerOut, right) == 20, "out.right offset");
static_assert(__builtin_offsetof(SoloTree16GpuVerOut, rng_draws) == 24, "out.rng_draws offset");
static_assert(__builtin_offsetof(SoloTree16GpuVerOut, fallback_reason) == 28, "out.fallback_reason offset");
static_assert(__builtin_offsetof(SoloTree16GpuVerOut, cpath_idx) == 32, "out.cpath_idx offset");
static_assert(__builtin_offsetof(SoloTree16GpuVerOut, acc_toks) == 48, "out.acc_toks offset");

struct SoloTree16VerifyReq {
    long pos0;
    int t;
    int mode;
    int n_vocab;
    int top_k;
    float temperature;
    float top_p;
    float min_p;
    int max_emit;
    int epoch;
    int mask_tok;
    int meta_half;
    int meta_blk_off;
    int meta_anc_off;
    int meta_tok_off;
    int meta_total_ints;
    int n_stops;
    int stop_toks[32];
    int win_tok[16];
    char parent[16];
    int q_n[16];
    int q_ids[16][16];
    float q_p[16][16];
    float u_hi[32];
    float u_lo[32];
    int _pad[2];
};
static_assert(sizeof(SoloTree16VerifyReq) == 2656, "SoloTree16VerifyReq size mismatch");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, pos0) == 0, "req.pos0 offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, t) == 8, "req.t offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, mode) == 12, "req.mode offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, n_vocab) == 16, "req.n_vocab offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, top_k) == 20, "req.top_k offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, temperature) == 24, "req.temperature offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, top_p) == 28, "req.top_p offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, min_p) == 32, "req.min_p offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, max_emit) == 36, "req.max_emit offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, epoch) == 40, "req.epoch offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, mask_tok) == 44, "req.mask_tok offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, meta_half) == 48, "req.meta_half offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, meta_blk_off) == 52, "req.meta_blk_off offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, meta_anc_off) == 56, "req.meta_anc_off offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, meta_tok_off) == 60, "req.meta_tok_off offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, meta_total_ints) == 64, "req.meta_total_ints offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, n_stops) == 68, "req.n_stops offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, stop_toks) == 72, "req.stop_toks offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, win_tok) == 200, "req.win_tok offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, parent) == 264, "req.parent offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, q_n) == 280, "req.q_n offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, q_ids) == 344, "req.q_ids offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, q_p) == 1368, "req.q_p offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, u_hi) == 2392, "req.u_hi offset");
static_assert(__builtin_offsetof(SoloTree16VerifyReq, u_lo) == 2520, "req.u_lo offset");

struct SoloVerifyStageArgs {
    device const SoloTree16VerifyReq* req;
    device const SoloLikeliest* picks;
    device const SoloTopKRow* topk;
    device SoloTree16GpuVerOut* out;
    device int* meta;
};
static_assert(sizeof(SoloVerifyStageArgs) == 40, "SoloVerifyStageArgs size mismatch");

struct SoloCompactRowsArgs {
    device float* buf;
    device const SoloTree16CommitPlan* plan;
    ulong row_floats;
};
static_assert(sizeof(SoloCompactRowsArgs) == 24, "SoloCompactRowsArgs size mismatch");

struct SoloPleCommitArgs {
    device const float* ro_in;
    device float* hist;
    device const SoloTree16CommitPlan* plan;
    int channels;
    int hlen;
};
static_assert(sizeof(SoloPleCommitArgs) == 32, "SoloPleCommitArgs size mismatch");

struct SoloKvCompactLayerMetal {
    device void* k_primary;
    device void* v_primary;
    device void* k_aux;
    device void* v_aux;
    device void* k_q4;
    device void* v_q4;
};
static_assert(sizeof(SoloKvCompactLayerMetal) == 48, "SoloKvCompactLayerMetal size mismatch");

struct SoloKvCompactArgs {
    device const SoloKvCompactLayerMetal* layers;
    device const SoloTree16CommitPlan* plan;
    long pos;
    ulong q8_rs;
    int kv_mode;
    int n_kv;
    int head_dim;
    int pfx_len;
};
static_assert(sizeof(SoloKvCompactArgs) == 48, "SoloKvCompactArgs size mismatch");

struct SoloIdxCommitArgs {
    device const float* kraw_src;
    device const float* w_k_norm;
    device float* idx_raw_ring;
    device void* idx_pool;
    device const SoloTree16CommitPlan* plan;
    long pos;
    long turn0;
    int idx_dim;
    int idx_block;
    int n_rot;
    int pfx_blocks;
    float theta_scale;
    float eps;
};
static_assert(sizeof(SoloIdxCommitArgs) == 80, "SoloIdxCommitArgs size mismatch");

static inline bool solo_is_finite(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

static inline bool solo_is_stop(device const SoloTree16VerifyReq& req, int tok) {
    const int n = min(req.n_stops, 32);
    for (int i = 0; i < n; ++i) {
        if (req.stop_toks[i] == tok) return true;
    }
    return false;
}

static inline bool solo_comes_before(float va, int ia, float vb, int ib) {
    return (va != vb) ? (va > vb) : (ia < ib);
}

static inline void solo_stage_meta(device int* meta, device const SoloTree16VerifyReq& req,
                                   bool certified, int kept_n, int next_token) {
    if (!meta) return;
    const int total = req.meta_total_ints;
    const int mh = req.meta_half;
    const int blk_off = req.meta_blk_off;
    const int anc_off = req.meta_anc_off;
    const int tok_off = req.meta_tok_off;
    if (total <= 0 || total > 64 || mh <= 0 || mh > 16) return;

    for (int i = 0; i < total; ++i) meta[i] = 0;

    int safe_fallback_tok = req.win_tok[0];
    if (safe_fallback_tok < 0 || (req.n_vocab > 0 && safe_fallback_tok >= req.n_vocab)) {
        safe_fallback_tok = 0;
    }

    if (certified) {
        for (int i = 0; i < mh && i < total; ++i) {
            meta[i] = (i < kept_n) ? int(req.pos0 + long(i)) : -1;
        }
        const int s_next = int(req.pos0 + long(kept_n));
        for (int i = 0; i < mh && (blk_off + i) < total; ++i) {
            meta[blk_off + i] = s_next + i;
        }
        if (anc_off + 2 < total) {
            meta[anc_off + 0] = next_token;
            meta[anc_off + 1] = s_next;
            meta[anc_off + 2] = req.epoch;
        }
        if (tok_off < total) meta[tok_off] = next_token;
        for (int i = 1; i < mh && (tok_off + i) < total; ++i) {
            meta[tok_off + i] = req.mask_tok;
        }
    } else {
        for (int i = 0; i < mh && i < total; ++i) {
            meta[i] = -1;
        }
        const int s_same = int(req.pos0);
        for (int i = 0; i < mh && (blk_off + i) < total; ++i) {
            meta[blk_off + i] = s_same + i;
        }
        if (anc_off + 2 < total) {
            meta[anc_off + 0] = safe_fallback_tok;
            meta[anc_off + 1] = s_same;
            meta[anc_off + 2] = req.epoch;
        }
        if (tok_off < total) meta[tok_off] = safe_fallback_tok;
        for (int i = 1; i < mh && (tok_off + i) < total; ++i) {
            meta[tok_off + i] = req.mask_tok;
        }
    }
}

static inline void solo_write_ver_out(device SoloTree16GpuVerOut* out, device int* meta,
                                      device const SoloTree16VerifyReq& req, int fail_reason, int kept_n,
                                      int next_token, int draw_idx, threadgroup const char* cpath_idx,
                                      threadgroup const int* acc_toks) {
    if (fail_reason == 0) {
        bool need_compact = false;
        uint path_lo = 0u;
        uint path_hi = 0u;
        for (int i = 0; i < kept_n; ++i) {
            const int idx = int(cpath_idx[i]);
            if (idx != i) need_compact = true;
            const uint nib = uint(idx & 0xF);
            if (i < 8) path_lo |= (nib << uint(i * 4));
            else path_hi |= (nib << uint((i - 8) * 4));
        }
        out->plan.kept_n = kept_n;
        out->plan.flags = 1u | (need_compact ? 2u : 0u);
        out->plan.path_lo = path_lo;
        out->plan.path_hi = path_hi;
        out->next_token = next_token;
        out->right = kept_n - 1;
        out->rng_draws = draw_idx;
        out->fallback_reason = 0;
        for (int i = 0; i < 16; ++i) {
            out->cpath_idx[i] = cpath_idx[i];
            out->acc_toks[i] = acc_toks[i];
        }
        solo_stage_meta(meta, req, true, kept_n, next_token);
    } else {
        out->plan.kept_n = 0;
        out->plan.flags = 0u;
        out->plan.path_lo = 0u;
        out->plan.path_hi = 0u;
        out->next_token = 0;
        out->right = 0;
        out->rng_draws = 0;
        out->fallback_reason = fail_reason;
        for (int i = 0; i < 16; ++i) {
            out->cpath_idx[i] = char(0);
            out->acc_toks[i] = 0;
        }
        solo_stage_meta(meta, req, false, 0, 0);
    }
}

// Kernel 1: GPU-side Tree16 verification + DFlash2 d_meta staging (1 TG x 64 threads, fast_math=false).
// Mode 0 (Greedy) runs barrier-free on lane 0; Mode 1 (Residual Leviathan) runs parallelized across 64 threads
// in threadgroup SRAM (zero thread-private array spills, 100% uniform threadgroup barriers, bit-exact with CPU).
kernel void poly_a10_solo_tree16_verify_and_stage(constant SoloVerifyStageArgs& a [[buffer(0)]],
                                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int s_id[kSoloTopKCap];
    threadgroup float s_val[kSoloTopKCap];
    threadgroup float s_p[kSoloTopKCap];
    threadgroup float s_cur_p[kSoloTopKCap];
    threadgroup float s_res[kSoloTopKCap];
    threadgroup int s_q_id[16];
    threadgroup float s_q_p[16];
    threadgroup int s_ch_idx[16];
    threadgroup char s_cpath[16];
    threadgroup int s_acc_toks[16];

    threadgroup atomic_uint s_bad_load;
    threadgroup atomic_uint s_bad_dup;
    threadgroup atomic_uint s_bad_topp;
    threadgroup atomic_uint s_bad_minp;
    threadgroup atomic_uint s_bad_exp;
    threadgroup atomic_uint s_unsorted;
    threadgroup int s_fail;
    threadgroup int s_cur;
    threadgroup int s_m;
    threadgroup int s_kept_n;
    threadgroup int s_next_token;
    threadgroup int s_draw_idx;
    threadgroup int s_n_cand;
    threadgroup int s_nc;
    threadgroup int s_q_cnt;
    threadgroup int s_acc_child;
    threadgroup int s_have_unnorm_res;
    threadgroup float s_raw_last_val;
    threadgroup float s_mx;
    threadgroup float s_inv;
    threadgroup float s_err_el;
    threadgroup float s_err_sum;
    threadgroup float s_last_res_sum;
    threadgroup float s_last_err_res_sum;

    device const SoloTree16VerifyReq& req = *a.req;
    device SoloTree16GpuVerOut* out = a.out;

    const int t = req.t;
    const int n_vocab = req.n_vocab;
    const int max_keep = min(min(req.max_emit, req.meta_half), 16);
    const int mode = req.mode;

    const bool bad_header =
        (t < 2 || t > 16 || n_vocab <= 0 || max_keep < 1 || req.pos0 < 0 ||
         req.meta_half < 1 || req.meta_half > 16 || req.meta_total_ints < req.meta_tok_off + req.meta_half ||
         req.meta_total_ints > 64 || req.n_stops < 0 || req.n_stops > 32);

    if (bad_header || (mode != 0 && mode != 1)) {
        if (tid == 0u) {
            solo_write_ver_out(out, a.meta, req, 8, 0, 0, 0, s_cpath, s_acc_toks);
        }
        return;
    }

    if (mode == 0) {
        if (tid != 0u) return;
        for (int i = 0; i < 16; ++i) {
            s_cpath[i] = char(0);
            s_acc_toks[i] = 0;
        }
        int fail_reason = 0;
        int kept_n = 1;
        int next_token = 0;
        if (!a.picks) {
            fail_reason = 8;
        } else {
            s_cpath[0] = char(0);
            s_acc_toks[0] = req.win_tok[0];
            int cur = 0;
            while (true) {
                const SoloLikeliest pk = a.picks[cur];
                if (!(pk.prob > 0.0f) || !solo_is_finite(pk.prob)) {
                    fail_reason = 1;
                    break;
                }
                const int t_tok = pk.token;
                if (t_tok < 0 || t_tok >= n_vocab) {
                    fail_reason = 8;
                    break;
                }
                if (solo_is_stop(req, t_tok)) {
                    fail_reason = 6;
                    break;
                }
                int matched = -1;
                for (int b = cur + 1; b < t; ++b) {
                    if (int(req.parent[b]) == cur && req.win_tok[b] == t_tok) {
                        matched = b;
                        break;
                    }
                }
                if (matched < 0) {
                    next_token = t_tok;
                    break;
                }
                if (kept_n >= max_keep) {
                    fail_reason = 7;
                    break;
                }
                s_cpath[kept_n] = char(matched);
                s_acc_toks[kept_n] = req.win_tok[matched];
                ++kept_n;
                cur = matched;
            }
        }
        solo_write_ver_out(out, a.meta, req, fail_reason, kept_n, next_token, 0, s_cpath, s_acc_toks);
        return;
    }

    // Mode 1: Residual Tree16 Leviathan (64-thread parallel in TGSM SRAM, uniform barriers).
    const bool bad_mode1 =
        (!a.topk || !(req.temperature > 0.0f) || !solo_is_finite(req.temperature) ||
         !solo_is_finite(req.top_p) || !(req.top_p > 0.0f) || req.top_p > 1.0f ||
         !solo_is_finite(req.min_p) || req.min_p < 0.0f || req.min_p > 1.0f ||
         req.top_k <= 0 || req.top_k > kSoloTopKCap);
    if (bad_mode1) {
        if (tid == 0u) {
            solo_write_ver_out(out, a.meta, req, 8, 0, 0, 0, s_cpath, s_acc_toks);
        }
        return;
    }

    const float log_mp = (req.min_p > 0.0f) ? log(req.min_p) : 0.0f;
    if (req.min_p > 0.0f && !solo_is_finite(log_mp)) {
        if (tid == 0u) {
            solo_write_ver_out(out, a.meta, req, 2, 0, 0, 0, s_cpath, s_acc_toks);
        }
        return;
    }

    if (tid < 16u) {
        s_cpath[tid] = char(0);
        s_acc_toks[tid] = 0;
    }
    if (tid == 0u) {
        s_fail = 0;
        s_kept_n = 1;
        s_next_token = 0;
        s_draw_idx = 0;
        s_cur = 0;
        s_cpath[0] = char(0);
        s_acc_toks[0] = req.win_tok[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int tail_fail = 0;

    while (true) {
        const int cur = s_cur;
        device const SoloTopKRow& tk = a.topk[cur];

        // Step A: Header validation & parallel 64-thread load from TopKRow into TGSM SRAM.
        if (tid == 0u) {
            atomic_store_explicit(&s_bad_load, 0u, memory_order_relaxed);
            atomic_store_explicit(&s_bad_dup, 0u, memory_order_relaxed);
            atomic_store_explicit(&s_bad_topp, 0u, memory_order_relaxed);
            atomic_store_explicit(&s_bad_minp, 0u, memory_order_relaxed);
            atomic_store_explicit(&s_bad_exp, 0u, memory_order_relaxed);
            atomic_store_explicit(&s_unsorted, 0u, memory_order_relaxed);
            if ((tk.flags & (kSoloTopKOverflow | kSoloTopKNonFinite)) != 0u) {
                s_fail = 1;
                s_m = 0;
            } else {
                const int m_in = tk.count;
                if (m_in <= 0 || m_in > kSoloTopKCap || m_in > n_vocab || req.top_k > m_in) {
                    s_fail = 1;
                    s_m = 0;
                } else {
                    const float last_v = tk.vals[m_in - 1];
                    if (!solo_is_finite(last_v)) {
                        s_fail = 1;
                        s_m = 0;
                    } else {
                        s_m = m_in;
                        s_raw_last_val = last_v;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_fail != 0) break;

        const int m = s_m;
        {
            bool bad = false;
            if (int(tid) < m) {
                const int id = tk.ids[tid];
                const float val = tk.vals[tid];
                if (id < 0 || id >= n_vocab || !solo_is_finite(val)) {
                    bad = true;
                }
                s_id[tid] = id;
                s_val[tid] = val;
            } else {
                s_id[tid] = 0x7FFFFFFF;
                s_val[tid] = -INFINITY;
            }
            if (simd_any(bad) && (tid & 31u) == 0u) {
                atomic_store_explicit(&s_bad_load, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&s_bad_load, memory_order_relaxed) != 0u) {
            tail_fail = 1;
            break;
        }

        // Step B: Parallel duplicate ID validation & sortedness check across all m <= 64 entries in TGSM SRAM.
        {
            bool dup = false;
            if (int(tid) < m) {
                const int my_id = s_id[tid];
                for (int j = int(tid) + 1; j < m; ++j) {
                    if (s_id[j] == my_id) {
                        dup = true;
                        break;
                    }
                }
            }
            if (simd_any(dup) && (tid & 31u) == 0u) {
                atomic_store_explicit(&s_bad_dup, 1u, memory_order_relaxed);
            }
            const bool unsorted =
                (int(tid) + 1 < m) && !solo_comes_before(s_val[tid], s_id[tid], s_val[tid + 1], s_id[tid + 1]);
            if (simd_any(unsorted) && (tid & 31u) == 0u) {
                atomic_store_explicit(&s_unsorted, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&s_bad_dup, memory_order_relaxed) != 0u) {
            tail_fail = 1;
            break;
        }

        // Step C: 64-element parallel Bitonic Sort by (logit desc, id asc), exact match to Sampler::by_logit.
        // Fast-path skipped when TopKRow is already sorted (standard GPU TopK stage-2 output).
        if (atomic_load_explicit(&s_unsorted, memory_order_relaxed) != 0u) {
            for (uint k = 2u; k <= 64u; k <<= 1u) {
                for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                    const uint ixj = tid ^ j;
                    if (ixj > tid) {
                        const float va = s_val[tid];
                        const int ia = s_id[tid];
                        const float vb = s_val[ixj];
                        const int ib = s_id[ixj];
                        const bool asc = ((tid & k) == 0u);
                        const bool swap_ab = asc ? solo_comes_before(vb, ib, va, ia)
                                                 : solo_comes_before(va, ia, vb, ib);
                        if (swap_ab) {
                            s_val[tid] = vb;
                            s_id[tid] = ib;
                            s_val[ixj] = va;
                            s_id[ixj] = ia;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // Step D: k_req check + Sampler::finalize_target_dist (top_p -> min_p -> /temperature -> softmax).
        if (tid == 0u) {
            const int k_req = min(req.top_k, n_vocab);
            if (k_req <= 0 || k_req > m) {
                s_fail = 1;
            } else {
                const float kth_logit = s_val[k_req - 1];
                if (!solo_is_finite(kth_logit) || (m < n_vocab && !(kth_logit > s_raw_last_val))) {
                    s_fail = 1;
                } else {
                    s_n_cand = k_req;
                    s_mx = s_val[0];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_fail != 0) break;

        if (req.top_p < 1.0f) {
            const int nc_cur = s_n_cand;
            const float mx = s_mx;
            bool ebad = false;
            if (int(tid) < nc_cur) {
                const float e = exp(s_val[tid] - mx);
                if (!solo_is_finite(e)) ebad = true;
                s_p[tid] = e;
            }
            if (simd_any(ebad) && (tid & 31u) == 0u) {
                atomic_store_explicit(&s_bad_topp, 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                if (atomic_load_explicit(&s_bad_topp, memory_order_relaxed) != 0u) {
                    s_fail = 2;
                } else {
                    float sum = 0.0f;
                    float comp = 0.0f;
                    for (int i = 0; i < nc_cur; ++i) {
                        const float e = s_p[i];
                        const float ts = sum + e;
                        if (fabs(sum) >= fabs(e)) comp += (sum - ts) + e;
                        else comp += (e - ts) + sum;
                        sum = ts;
                    }
                    sum += comp;
                    if (!(sum > 0.0f) || !solo_is_finite(sum)) {
                        s_fail = 2;
                    } else {
                        const float inv_s = 1.0f / sum;
                        int keep = nc_cur;
                        float cum = 0.0f;
                        float ccomp = 0.0f;
                        for (int i = 0; i < nc_cur; ++i) {
                            const float v = s_p[i] * inv_s;
                            const float ts = cum + v;
                            if (fabs(cum) >= fabs(v)) ccomp += (cum - ts) + v;
                            else ccomp += (v - ts) + cum;
                            cum = ts;
                            const float c_eff = cum + ccomp;
                            if (i + 1 < nc_cur && fabs(c_eff - req.top_p) <= 1e-4f) {
                                s_fail = 2;
                                break;
                            }
                            if (c_eff >= req.top_p) {
                                keep = i + 1;
                                break;
                            }
                        }
                        if (s_fail == 0) s_n_cand = keep;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s_fail != 0) break;
        }

        if (req.min_p > 0.0f) {
            const int nc_cur = s_n_cand;
            const float flr = s_val[0] + log_mp;
            const float flr_margin = 1e-4f * fmax(1.0f, fabs(flr));
            bool mbad = false;
            if (tid > 0u && int(tid) < nc_cur) {
                if (fabs(s_val[tid] - flr) <= flr_margin) mbad = true;
            }
            if (simd_any(mbad) && (tid & 31u) == 0u) {
                atomic_store_explicit(&s_bad_minp, 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                if (atomic_load_explicit(&s_bad_minp, memory_order_relaxed) != 0u) {
                    s_fail = 2;
                } else {
                    int keep = 1;
                    while (keep < nc_cur && s_val[keep] >= flr) ++keep;
                    s_n_cand = keep;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s_fail != 0) break;
        }

        // Combined temperature divide + final softmax exp() in parallel across all n_cand threads.
        const int n_cand = s_n_cand;
        {
            bool ebad = false;
            if (int(tid) < n_cand) {
                const float v0 = s_val[0] / req.temperature;
                const float v = s_val[tid] / req.temperature;
                if (!solo_is_finite(v0) || !solo_is_finite(v)) {
                    ebad = true;
                    s_p[tid] = 0.0f;
                } else {
                    const float e = exp(v - v0);
                    if (!solo_is_finite(e)) ebad = true;
                    s_p[tid] = e;
                }
            }
            if (simd_any(ebad) && (tid & 31u) == 0u) {
                atomic_store_explicit(&s_bad_exp, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            if (atomic_load_explicit(&s_bad_exp, memory_order_relaxed) != 0u) {
                s_fail = 2;
            } else {
                float sum = 0.0f;
                float comp = 0.0f;
                for (int i = 0; i < n_cand; ++i) {
                    const float e = s_p[i];
                    const float ts = sum + e;
                    if (fabs(sum) >= fabs(e)) comp += (sum - ts) + e;
                    else comp += (e - ts) + sum;
                    sum = ts;
                }
                sum += comp;
                if (!(sum > 0.0f) || !solo_is_finite(sum)) {
                    s_fail = 2;
                } else {
                    s_inv = 1.0f / sum;
                    // Collect children of `cur` in ascending DFS index (= chronological draw order).
                    int nc = 0;
                    for (int b = cur + 1; b < t; ++b) {
                        if (int(req.parent[b]) == cur) {
                            s_ch_idx[nc++] = b;
                        }
                    }
                    s_nc = nc;
                    s_err_el = 4e-6f;
                    s_err_sum = 3e-5f;
                    s_acc_child = -1;
                    s_have_unnorm_res = 0;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_fail != 0) break;

        if (int(tid) < n_cand) {
            const float pi = s_p[tid] * s_inv;
            s_p[tid] = pi;
            s_cur_p[tid] = pi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step E: Leaf bonus draw OR parallel multi-sibling residual rejection sampling.
        const int nc = s_nc;
        if (nc == 0) {
            if (tid == 0u) {
                // Leaf bonus draw mirroring std::discrete_distribution<size_t>(p.begin(), p.end())(rng).
                if (s_draw_idx >= 32) {
                    tail_fail = 8;
                } else {
                    const float u_hi = req.u_hi[s_draw_idx];
                    const float u_lo = req.u_lo[s_draw_idx];
                    ++s_draw_idx;
                    const float u = u_hi + u_lo;

                    int pick_idx = n_cand - 1;
                    if (n_cand == 1) {
                        pick_idx = 0;
                    } else {
                        float ps = 0.0f, pcomp = 0.0f;
                        for (int i = 0; i < n_cand; ++i) {
                            const float v = s_p[i];
                            const float ts = ps + v;
                            if (fabs(ps) >= fabs(v)) pcomp += (ps - ts) + v;
                            else pcomp += (v - ts) + ps;
                            ps = ts;
                        }
                        ps += pcomp;
                        if (!(ps > 0.0f) || !solo_is_finite(ps)) {
                            tail_fail = 4;
                        } else {
                            const float inv_ps = 1.0f / ps;
                            const float margin_leaf = fmax(1e-4f, 4.0f * s_err_sum);
                            float cum = 0.0f, ccomp = 0.0f;
                            bool picked = false;
                            for (int i = 0; i < n_cand - 1; ++i) {
                                const float v = s_p[i] * inv_ps;
                                const float ts = cum + v;
                                if (fabs(cum) >= fabs(v)) ccomp += (cum - ts) + v;
                                else ccomp += (v - ts) + cum;
                                cum = ts;
                                const float c_eff = cum + ccomp;
                                if (fabs(u - c_eff) <= margin_leaf) {
                                    tail_fail = 4;
                                    break;
                                }
                                if (!picked && u < c_eff) {
                                    pick_idx = i;
                                    picked = true;
                                }
                            }
                        }
                    }
                    if (tail_fail == 0) {
                        s_next_token = s_id[pick_idx];
                        if (solo_is_stop(req, s_next_token)) {
                            tail_fail = 6;
                        }
                    }
                }
            }
            break;
        }

        // Multi-sibling residual rejection sampling (SpecInfer Theorem 4.2).
        for (int j = 0; j < nc; ++j) {
            if (tid == 0u) {
                const int b = s_ch_idx[j];
                const int draft_tok = req.win_tok[b];
                const int raw_qn = min(max(req.q_n[b], 0), 16);

                int q_cnt = 0;
                float q_sum = 0.0f;
                float q_comp = 0.0f;
                for (int qi = 0; qi < raw_qn; ++qi) {
                    const int qid = req.q_ids[b][qi];
                    const float qp = req.q_p[b][qi];
                    if (qid < 0 || qid >= n_vocab || !(qp > 0.0f) || !solo_is_finite(qp)) continue;
                    const float ts = q_sum + qp;
                    if (fabs(q_sum) >= fabs(qp)) q_comp += (q_sum - ts) + qp;
                    else q_comp += (qp - ts) + q_sum;
                    q_sum = ts;
                    int at = -1;
                    for (int k = 0; k < q_cnt; ++k) {
                        if (s_q_id[k] == qid) {
                            at = k;
                            break;
                        }
                    }
                    if (at >= 0) {
                        s_q_p[at] += qp;
                    } else {
                        s_q_id[q_cnt] = qid;
                        s_q_p[q_cnt] = qp;
                        ++q_cnt;
                    }
                }
                q_sum += q_comp;

                if (!(q_sum > 0.0f) || !solo_is_finite(q_sum)) {
                    q_cnt = 0;
                    if (draft_tok >= 0 && draft_tok < n_vocab) {
                        s_q_id[0] = draft_tok;
                        s_q_p[0] = 1.0f;
                        q_cnt = 1;
                    }
                } else {
                    const float inv_q = 1.0f / q_sum;
                    for (int k = 0; k < q_cnt; ++k) s_q_p[k] *= inv_q;
                }
                s_q_cnt = q_cnt;

                int p_idx = -1;
                float p_d = 0.0f;
                for (int i = 0; i < n_cand; ++i) {
                    if (s_id[i] == draft_tok) {
                        p_idx = i;
                        p_d = s_cur_p[i];
                        break;
                    }
                }
                float q_d = 0.0f;
                for (int k = 0; k < q_cnt; ++k) {
                    if (s_q_id[k] == draft_tok) {
                        q_d = s_q_p[k];
                        break;
                    }
                }

                if (s_draw_idx >= 32) {
                    s_fail = 8;
                } else {
                    const float u_hi = req.u_hi[s_draw_idx];
                    const float u_lo = req.u_lo[s_draw_idx];
                    ++s_draw_idx;

                    if (p_idx >= 0 && q_d > 0.0f) {
                        const float uq = fma(u_hi, q_d, u_lo * q_d);
                        const float margin_acc = fmax(1e-4f * fmax(q_d, p_d), 4.0f * s_err_el);
                        if (fabs(uq - p_d) <= margin_acc) {
                            s_fail = 3;
                        } else if (p_d > 0.0f && (p_d >= q_d || uq < p_d)) {
                            if (solo_is_stop(req, draft_tok)) {
                                s_fail = 6;
                            } else if (s_kept_n >= max_keep) {
                                s_fail = 7;
                            } else {
                                s_cpath[s_kept_n] = char(b);
                                s_acc_toks[s_kept_n] = draft_tok;
                                ++s_kept_n;
                                s_cur = b;
                                s_acc_child = j;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s_fail != 0 || s_acc_child >= 0) break;

            // Rejected sibling j: compute residual vector s_res[0..n_cand-1] in parallel across 64 threads.
            const int q_cnt = s_q_cnt;
            if (int(tid) < n_cand) {
                const int id = s_id[tid];
                float qx = 0.0f;
                for (int k = 0; k < q_cnt; ++k) {
                    if (s_q_id[k] == id) {
                        qx = s_q_p[k];
                        break;
                    }
                }
                s_res[tid] = fmax(0.0f, s_cur_p[tid] - qx);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                float res_sum = 0.0f;
                float res_comp = 0.0f;
                for (int i = 0; i < n_cand; ++i) {
                    const float r = s_res[i];
                    const float ts = res_sum + r;
                    if (fabs(res_sum) >= fabs(r)) res_comp += (res_sum - ts) + r;
                    else res_comp += (r - ts) + res_sum;
                    res_sum = ts;
                }
                res_sum += res_comp;

                const float err_res_sum = s_err_sum + float(n_cand) * 2e-6f;
                if (!(res_sum > fmax(1e-3f, 20.0f * err_res_sum)) || !solo_is_finite(res_sum)) {
                    s_fail = 5;
                } else if (j + 1 < nc) {
                    const float inv_r = 1.0f / res_sum;
                    s_inv = inv_r;
                    s_err_el = (s_err_el + 2e-6f + err_res_sum) * inv_r;
                    s_err_sum = (2.0f * err_res_sum) * inv_r;
                    if (s_err_sum > 0.05f || !solo_is_finite(s_err_el) || !solo_is_finite(s_err_sum)) {
                        s_fail = 5;
                    }
                } else {
                    s_have_unnorm_res = 1;
                    s_last_res_sum = res_sum;
                    s_last_err_res_sum = err_res_sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s_fail != 0) break;

            if (j + 1 < nc) {
                if (int(tid) < n_cand) {
                    s_cur_p[tid] = s_res[tid] * s_inv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (s_fail != 0) break;
        if (s_acc_child >= 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // All siblings rejected: exact residual CDF draw on lane 0 from TGSM SRAM.
        if (tid == 0u) {
            if (s_have_unnorm_res == 0) {
                tail_fail = 5;
            } else if (s_draw_idx >= 32) {
                tail_fail = 8;
            } else {
                const float u_hi = req.u_hi[s_draw_idx];
                const float u_lo = req.u_lo[s_draw_idx];
                ++s_draw_idx;

                const float last_res_sum = s_last_res_sum;
                const float last_err_res_sum = s_last_err_res_sum;
                const float target = fma(u_hi, last_res_sum, u_lo * last_res_sum);
                const float margin_res = fmax(1e-4f * last_res_sum, 4.0f * last_err_res_sum);
                int last_pos = -1;
                for (int i = 0; i < n_cand; ++i) {
                    if (s_res[i] > 0.0f) last_pos = i;
                }
                if (last_pos < 0) {
                    tail_fail = 5;
                } else if (last_pos + 1 < n_cand && (last_res_sum - target) <= margin_res) {
                    tail_fail = 4;
                } else {
                    float cum = 0.0f;
                    float ccomp = 0.0f;
                    int pick_idx = last_pos;
                    bool picked = false;
                    for (int i = 0; i < n_cand; ++i) {
                        const float ri = s_res[i];
                        if (ri > 0.0f) {
                            const float ts = cum + ri;
                            if (fabs(cum) >= fabs(ri)) ccomp += (cum - ts) + ri;
                            else ccomp += (ri - ts) + cum;
                            cum = ts;
                            const float c_eff = cum + ccomp;
                            if (i < last_pos && fabs(target - c_eff) <= margin_res) {
                                tail_fail = 4;
                                break;
                            }
                            if (!picked && target < c_eff) {
                                pick_idx = i;
                                picked = true;
                            }
                        }
                    }
                    if (tail_fail == 0) {
                        s_next_token = s_id[pick_idx];
                        if (solo_is_stop(req, s_next_token)) {
                            tail_fail = 6;
                        }
                    }
                }
            }
        }
        break;
    }

    if (tid == 0u) {
        const int final_fail = (s_fail != 0) ? s_fail : tail_fail;
        solo_write_ver_out(out, a.meta, req, final_fail, s_kept_n, s_next_token, s_draw_idx, s_cpath, s_acc_toks);
    }
}

// Kernel 2: Device-indirect row compaction (exact mirror of q4_compact_rows_f32_kernel).
kernel void poly_a10_solo_t16_compact_rows_f32(constant SoloCompactRowsArgs& a [[buffer(0)]],
                                               uint gid [[thread_position_in_grid]]) {
    const SoloTree16CommitPlan plan = *a.plan;
    if (plan.kept_n <= 1 || (plan.flags & 2u) == 0u) return;
    const ulong i = ulong(gid);
    const ulong row_floats = a.row_floats;
    if (i >= row_floats) return;
    device float* buf = a.buf;
    for (int step = 1; step < plan.kept_n; ++step) {
        const int src = solo_plan_path_at(plan.path_lo, plan.path_hi, step);
        if (src == step) continue;
        buf[ulong(step) * row_floats + i] = buf[ulong(src) * row_floats + i];
    }
}

inline ushort solo_pack_bf16(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort(0x7FC0u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return ushort(u >> 16u);
}

inline float solo_bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

template <bool STATE_BF16>
inline float solo_gdn_state_load(device const float* base, ulong off) {
    if constexpr (STATE_BF16) {
        return solo_bf16_to_f32(reinterpret_cast<device const ushort*>(base)[off]);
    } else {
        return base[off];
    }
}

template <bool STATE_BF16>
inline void solo_gdn_state_store(device float* base, ulong off, float v) {
    if constexpr (STATE_BF16) {
        reinterpret_cast<device ushort*>(base)[off] = solo_pack_bf16(v);
    } else {
        base[off] = v;
    }
}

// Kernel 3: Device-indirect GDN commit across all layers (exact mirror of q4_gdn_commit_all_layers_kernel_t).
template <bool STATE_BF16>
kernel void poly_a10_solo_t16_gdn_commit_all_layers_t(constant SoloGdnCommitArgs& a [[buffer(0)]],
                                                      uint2 tg [[threadgroup_position_in_grid]],
                                                      uint tid [[thread_index_in_threadgroup]]) {
    const SoloTree16CommitPlan plan = *a.plan;
    const int n_keep = plan.kept_n;
    if (n_keep <= 0) return;

    const SoloGdnRoLayerMetal info = a.layers[tg.y];
    const int dim = 128;
    const int n_head = a.v_heads;
    const int k_heads = a.k_heads;
    const int state_blocks = a.state_blocks;

    const int bx = int(tg.x);
    if (bx >= state_blocks) {
        const int conv_heads = 2 * k_heads + n_head;
        const int conv_dim = conv_heads * dim;
        const int cb = bx - state_blocks;
        if (cb >= conv_heads) return;
        const int c = cb * dim + int(tid);
        device float* st = info.past + ulong(c) * 3ul;
        float s0 = st[0], s1 = st[1], s2 = st[2];
        for (int step = 0; step < n_keep; ++step) {
            const int row = solo_plan_path_at(plan.path_lo, plan.path_hi, step);
            const float v = info.raw_qkv[ulong(row) * ulong(conv_dim) + ulong(c)];
            s0 = s1;
            s1 = s2;
            s2 = v;
        }
        st[0] = s0;
        st[1] = s1;
        st[2] = s2;
        return;
    }

    const int per_head = 32;
    const int h = bx / per_head;
    const int hk = h % k_heads;
    const int j = (bx % per_head) * 4 + int(tid >> 5u);
    const uint lane = tid & 31u;
    if (j >= dim) return;

    const ulong keys = ulong(dim) * ulong(k_heads);
    const ulong d_inner = ulong(dim) * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;
    const ulong mine = (ulong(h) * ulong(dim) + ulong(j)) * ulong(dim);

    float c[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) c[k] = solo_gdn_state_load<STATE_BF16>(info.state, mine + lane + uint(k) * 32u);

    for (int step = 0; step < n_keep; ++step) {
        const int row = solo_plan_path_at(plan.path_lo, plan.path_hi, step);
        device const float* x = info.qkv + ulong(row) * row_n;
        float ka[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) ka[k] = x[keys + ulong(hk) * ulong(dim) + lane + uint(k) * 32u];
        const float va = x[2ul * keys + ulong(h) * ulong(dim) + ulong(j)];
        const float da = info.alpha[ulong(row) * ulong(n_head) + ulong(h)];
        const float sa = info.beta[ulong(row) * ulong(n_head) + ulong(h)];
        float sk = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) sk = fma(da * c[k], ka[k], sk);
        sk = simd_sum(sk);
        const float delta = (va - sk) * sa;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) c[k] = fma(da, c[k], ka[k] * delta);
    }
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) solo_gdn_state_store<STATE_BF16>(info.state, mine + lane + uint(k) * 32u, c[k]);
}
template [[host_name("poly_a10_solo_t16_gdn_commit_all_layers_f32")]]
kernel decltype(poly_a10_solo_t16_gdn_commit_all_layers_t<false>) poly_a10_solo_t16_gdn_commit_all_layers_t<false>;
template [[host_name("poly_a10_solo_t16_gdn_commit_all_layers_bf16")]]
kernel decltype(poly_a10_solo_t16_gdn_commit_all_layers_t<true>) poly_a10_solo_t16_gdn_commit_all_layers_t<true>;

// Kernel 4: Device-indirect PLE history commit (exact mirror of q4_ple_hist_commit_kernel).
kernel void poly_a10_solo_t16_ple_hist_commit(constant SoloPleCommitArgs& a [[buffer(0)]],
                                              uint c [[thread_position_in_grid]]) {
    const SoloTree16CommitPlan plan = *a.plan;
    const int n_keep = plan.kept_n;
    if (n_keep <= 0 || int(c) >= a.channels) return;
    const int channels = a.channels;
    const int hlen = a.hlen;

    float h[16];
    device float* hc_ptr = a.hist + ulong(c) * ulong(hlen);
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    for (int step = 0; step < n_keep; ++step) {
        const int row = solo_plan_path_at(plan.path_lo, plan.path_hi, step);
        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = a.ro_in[ulong(row) * ulong(channels) + ulong(c)];
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

// Kernel 5: Device-indirect KV cache compaction across all layers (exact mirror of q4_kv_compact_all_layers_kernel).
kernel void poly_a10_solo_t16_kv_compact_all_layers(constant SoloKvCompactArgs& a [[buffer(0)]],
                                                    uint2 gid [[thread_position_in_grid]]) {
    const SoloTree16CommitPlan plan = *a.plan;
    const int n_keep = plan.kept_n;
    if (n_keep <= 1 || (plan.flags & 2u) == 0u) return;

    const long pfx_len = long(a.pfx_len);
    if (pfx_len > 0l && a.pos < pfx_len) return;
    const long pos0 = (pfx_len > 0l) ? (a.pos - pfx_len) : a.pos;

    const SoloKvCompactLayerMetal L = a.layers[gid.y];
    const int kv_mode = a.kv_mode;
    const ulong stride = ulong(a.n_kv) * ulong(a.head_dim);
    const ulong tid = ulong(gid.x);

    if (kv_mode == 0) {
        if (tid >= stride) return;
        device ushort* kp = static_cast<device ushort*>(L.k_primary);
        device ushort* vp = static_cast<device ushort*>(L.v_primary);
        for (int step = 1; step < n_keep; ++step) {
            const int src = solo_plan_path_at(plan.path_lo, plan.path_hi, step);
            if (src == step) continue;
            kp[ulong(pos0 + step) * stride + tid] = kp[ulong(pos0 + src) * stride + tid];
            vp[ulong(pos0 + step) * stride + tid] = vp[ulong(pos0 + src) * stride + tid];
        }
    } else if (kv_mode == 1 || kv_mode == 3) {
        const ulong cs = a.q8_rs ? a.q8_rs : stride;
        const ulong ss = cs >> 5u;
        const ulong nb = stride >> 5u;
        if (tid < stride) {
            device char* kc = static_cast<device char*>(L.k_primary);
            device char* vc = static_cast<device char*>(L.v_primary);
            for (int step = 1; step < n_keep; ++step) {
                const int src = solo_plan_path_at(plan.path_lo, plan.path_hi, step);
                if (src == step) continue;
                kc[ulong(pos0 + step) * cs + tid] = kc[ulong(pos0 + src) * cs + tid];
                vc[ulong(pos0 + step) * cs + tid] = vc[ulong(pos0 + src) * cs + tid];
            }
        }
        if (tid < nb) {
            device ushort* ks = static_cast<device ushort*>(L.k_aux);
            device ushort* vs = static_cast<device ushort*>(L.v_aux);
            for (int step = 1; step < n_keep; ++step) {
                const int src = solo_plan_path_at(plan.path_lo, plan.path_hi, step);
                if (src == step) continue;
                ks[ulong(pos0 + step) * ss + tid] = ks[ulong(pos0 + src) * ss + tid];
                vs[ulong(pos0 + step) * ss + tid] = vs[ulong(pos0 + src) * ss + tid];
            }
            if (kv_mode == 3 && L.k_q4 && L.v_q4) {
                device uchar* kq = static_cast<device uchar*>(L.k_q4);
                device uchar* vq = static_cast<device uchar*>(L.v_q4);
                for (int step = 1; step < n_keep; ++step) {
                    const int src = solo_plan_path_at(plan.path_lo, plan.path_hi, step);
                    if (src == step) continue;
                    const ulong dst_off = (ulong(pos0 + step) * nb + tid) * 18ul;
                    const ulong src_off = (ulong(pos0 + src) * nb + tid) * 18ul;
                    for (ulong b = 0; b < 18ul; ++b) {
                        kq[dst_off + b] = kq[src_off + b];
                        vq[dst_off + b] = vq[src_off + b];
                    }
                }
            }
        }
    } else if (kv_mode == 2) {
        const ulong row_b = ulong(a.n_kv) * (ulong(a.head_dim >> 1) + ulong(a.head_dim >> 4));
        if (tid >= row_b) return;
        device uchar* kp = static_cast<device uchar*>(L.k_primary);
        device uchar* vp = static_cast<device uchar*>(L.v_primary);
        for (int step = 1; step < n_keep; ++step) {
            const int src = solo_plan_path_at(plan.path_lo, plan.path_hi, step);
            if (src == step) continue;
            kp[ulong(pos0 + step) * row_b + tid] = kp[ulong(pos0 + src) * row_b + tid];
            vp[ulong(pos0 + step) * row_b + tid] = vp[ulong(pos0 + src) * row_b + tid];
        }
    }
}

inline void solo_store_pool_val(device float* dst, uint idx, float v) {
    dst[idx] = v;
}
inline void solo_store_pool_val(device half* dst, uint idx, float v) {
    dst[idx] = half(clamp(v, -kSoloHalfMax, kSoloHalfMax));
}

template <typename PoolT>
inline void solo_idx_norm_rope_store(float mean_val,
                                     device const float* w_k_norm,
                                     device PoolT* dst,
                                     threadgroup float* s_vec,
                                     threadgroup float* s_part,
                                     uint d, int idx_dim, int n_rot,
                                     long turn_first, float theta_scale, float eps) {
    const float ss = simd_sum(mean_val * mean_val);
    const uint lane = d & 31u;
    const uint warp = d >> 5u;
    if (lane == 0u) s_part[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_warps = uint(idx_dim) >> 5u;
    float total_ss = 0.0f;
    for (uint w = 0u; w < n_warps; ++w) total_ss += s_part[w];
    const float inv = rsqrt(total_ss / float(idx_dim) + eps);
    s_vec[d] = mean_val * inv * w_k_norm[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_rot = uint(n_rot) >> 1u;
    if (d < half_rot) {
        const float theta = float(turn_first) * pow(theta_scale, float(d));
        const float c = precise::cos(theta);
        const float s = precise::sin(theta);
        const float x0 = s_vec[d];
        const float x1 = s_vec[d + half_rot];
        solo_store_pool_val(dst, d, x0 * c - x1 * s);
        solo_store_pool_val(dst, d + half_rot, x0 * s + x1 * c);
    } else if (int(d) >= n_rot) {
        solo_store_pool_val(dst, d, s_vec[d]);
    }
}

// Kernel 6: Device-indirect QSA indexer commit (exact mirror of q4_tree16_idx_commit_tmpl in poly_qwen4, fast_math=false).
template <typename PoolT>
kernel void poly_a10_solo_t16_idx_commit_tmpl(constant SoloIdxCommitArgs& a [[buffer(0)]],
                                              uint d [[thread_index_in_threadgroup]]) {
    threadgroup float s_vec[256];
    threadgroup float s_part[8];

    const SoloTree16CommitPlan plan = *a.plan;
    const int n_keep = plan.kept_n;
    const int idx_dim = a.idx_dim;
    const int idx_block = a.idx_block;
    const int n_rot = a.n_rot;
    if (n_keep <= 0 || idx_block <= 0 || int(d) >= idx_dim) return;

    device const float* kraw_src = a.kraw_src;
    device const float* w_k_norm = a.w_k_norm;
    device float* idx_raw_ring = a.idx_raw_ring;
    device PoolT* idx_pool = static_cast<device PoolT*>(a.idx_pool);

    const long p0 = a.pos;
    const long t0 = a.turn0;
    const long pfx_b = (a.pfx_blocks > 0) ? long(a.pfx_blocks) : 0l;
    if (pfx_b > 0 && p0 < pfx_b * long(idx_block)) return;

    for (int step = 0; step < n_keep; ++step) {
        const long p = p0 + long(step);
        if (p >= long(idx_block - 1) && (p % long(idx_block)) == long(idx_block - 1)) {
            const long b = p / long(idx_block);
            if (!(pfx_b > 0 && b < pfx_b)) {
                float sum = 0.0f;
                for (int k = 0; k < idx_block; ++k) {
                    const long pk = p - long(idx_block - 1 - k);
                    device const float* src;
                    if (pk >= p0) {
                        const int src_row = solo_plan_path_at(plan.path_lo, plan.path_hi, int(pk - p0));
                        src = kraw_src + ulong(src_row) * ulong(idx_dim);
                    } else {
                        src = idx_raw_ring + ulong(pk & (kSoloIdxRawRing - 1)) * ulong(idx_dim);
                    }
                    sum += src[d];
                }
                const long turn_first = t0 + long(step) - long(idx_block - 1);
                solo_idx_norm_rope_store(sum * (1.0f / float(idx_block)), w_k_norm,
                                         idx_pool + ulong(b - pfx_b) * ulong(idx_dim),
                                         s_vec, s_part, d, idx_dim, n_rot, turn_first, a.theta_scale, a.eps);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        const int cur_row = solo_plan_path_at(plan.path_lo, plan.path_hi, step);
        idx_raw_ring[ulong(p & (kSoloIdxRawRing - 1)) * ulong(idx_dim) + ulong(d)] =
            kraw_src[ulong(cur_row) * ulong(idx_dim) + ulong(d)];
    }
}
template [[host_name("poly_a10_solo_t16_idx_commit_f32")]]
kernel decltype(poly_a10_solo_t16_idx_commit_tmpl<float>) poly_a10_solo_t16_idx_commit_tmpl<float>;
template [[host_name("poly_a10_solo_t16_idx_commit_f16")]]
kernel decltype(poly_a10_solo_t16_idx_commit_tmpl<half>) poly_a10_solo_t16_idx_commit_tmpl<half>;

// ============================================================================
// Stage-2 (T2) GPU Stage Kernels (Greedy & Residual Leviathan, fast_math=false)
// ============================================================================

struct SoloPolyTreeSpec16 {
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
static_assert(sizeof(SoloPolyTreeSpec16) == 448, "SoloPolyTreeSpec16 size mismatch");
static_assert(__builtin_offsetof(SoloPolyTreeSpec16, n) == 0, "ts16.n offset");
static_assert(__builtin_offsetof(SoloPolyTreeSpec16, is_linear) == 1, "ts16.is_linear offset");
static_assert(__builtin_offsetof(SoloPolyTreeSpec16, max_branch_slot) == 2, "ts16.max_branch_slot offset");
static_assert(__builtin_offsetof(SoloPolyTreeSpec16, parent) == 8, "ts16.parent offset");
static_assert(__builtin_offsetof(SoloPolyTreeSpec16, depth) == 24, "ts16.depth offset");
static_assert(__builtin_offsetof(SoloPolyTreeSpec16, branch_slot) == 40, "ts16.branch_slot offset");
static_assert(__builtin_offsetof(SoloPolyTreeSpec16, mask) == 56, "ts16.mask offset");
static_assert(__builtin_offsetof(SoloPolyTreeSpec16, anc) == 88, "ts16.anc offset");
static_assert(__builtin_offsetof(SoloPolyTreeSpec16, gdn_anc) == 344, "ts16.gdn_anc offset");
static_assert(__builtin_offsetof(SoloPolyTreeSpec16, ple_anc) == 392, "ts16.ple_anc offset");
static_assert(__builtin_offsetof(SoloPolyTreeSpec16, _tail_pad) == 440, "ts16._tail_pad offset");

struct SoloTree16StageReq {
    long  pos0;
    long  turn0;
    ulong seed;
    ulong counter;
    int   anchor;
    int   t_expected;
    int   n_vocab;
    int   df2_rank;
    int   df2_ndraft;
    int   max_width;
    int   ple_ngram;
    int   ple_eos;
    float depth_decay;
    float draw_temp;
    float df2_out_mult;
    float df2_softcap;
    int   ple_hist_tail[16];
};
static_assert(sizeof(SoloTree16StageReq) == 144, "SoloTree16StageReq size mismatch");
static_assert(__builtin_offsetof(SoloTree16StageReq, pos0) == 0, "sreq.pos0 offset");
static_assert(__builtin_offsetof(SoloTree16StageReq, turn0) == 8, "sreq.turn0 offset");
static_assert(__builtin_offsetof(SoloTree16StageReq, seed) == 16, "sreq.seed offset");
static_assert(__builtin_offsetof(SoloTree16StageReq, counter) == 24, "sreq.counter offset");
static_assert(__builtin_offsetof(SoloTree16StageReq, anchor) == 32, "sreq.anchor offset");
static_assert(__builtin_offsetof(SoloTree16StageReq, t_expected) == 36, "sreq.t_expected offset");
static_assert(__builtin_offsetof(SoloTree16StageReq, n_vocab) == 40, "sreq.n_vocab offset");
static_assert(__builtin_offsetof(SoloTree16StageReq, df2_rank) == 44, "sreq.df2_rank offset");
static_assert(__builtin_offsetof(SoloTree16StageReq, df2_ndraft) == 48, "sreq.df2_ndraft offset");
static_assert(__builtin_offsetof(SoloTree16StageReq, max_width) == 52, "sreq.max_width offset");
static_assert(__builtin_offsetof(SoloTree16StageReq, ple_ngram) == 56, "sreq.ple_ngram offset");
static_assert(__builtin_offsetof(SoloTree16StageReq, ple_eos) == 60, "sreq.ple_eos offset");
static_assert(__builtin_offsetof(SoloTree16StageReq, depth_decay) == 64, "sreq.depth_decay offset");
static_assert(__builtin_offsetof(SoloTree16StageReq, draw_temp) == 68, "sreq.draw_temp offset");
static_assert(__builtin_offsetof(SoloTree16StageReq, df2_out_mult) == 72, "sreq.df2_out_mult offset");
static_assert(__builtin_offsetof(SoloTree16StageReq, df2_softcap) == 76, "sreq.df2_softcap offset");
static_assert(__builtin_offsetof(SoloTree16StageReq, ple_hist_tail) == 80, "sreq.ple_hist_tail offset");

struct SoloTree16StageOut {
    int   valid;
    int   t_built;
    int   _pad[2];
    float probs[16];
};
static_assert(sizeof(SoloTree16StageOut) == 80, "SoloTree16StageOut size mismatch");
static_assert(__builtin_offsetof(SoloTree16StageOut, valid) == 0, "sout.valid offset");
static_assert(__builtin_offsetof(SoloTree16StageOut, t_built) == 4, "sout.t_built offset");
static_assert(__builtin_offsetof(SoloTree16StageOut, probs) == 16, "sout.probs offset");

struct SoloStageGreedyArgs {
    device const SoloTree16StageReq* req;
    device const SoloPolyTreeSpec16* df2_tree16;
    device const int* df2_out_tok;
    device const float* df2_out_prob;
    device SoloPolyTreeSpec16* q4_tree16;
    device int* q4_tok_ids;
    device long* q4_at;
    device int* q4_ple_ctx;
    device SoloTree16VerifyReq* next_req;
    device SoloTree16StageOut* stage_out;
};
static_assert(sizeof(SoloStageGreedyArgs) == 80, "SoloStageGreedyArgs size mismatch");

struct SoloStageResidualArgs {
    device const SoloTree16StageReq* req;
    device const float* hsel;
    device const float* topval;
    device const int* toptok;
    device const ushort* pred_cb;
    device const ushort* succ_cb;
    device SoloPolyTreeSpec16* q4_tree16;
    device int* q4_tok_ids;
    device long* q4_at;
    device int* q4_ple_ctx;
    device SoloTree16VerifyReq* next_req;
    device SoloTree16StageOut* stage_out;
};
static_assert(sizeof(SoloStageResidualArgs) == 96, "SoloStageResidualArgs size mismatch");

static inline void solo_stage_write_ple_ctx_row(device int* q4_ple_ctx, int b, int ple_ngram, int ple_eos,
                                                device const int* toks, int dep,
                                                device const uchar* anc_row,
                                                device const int* ple_hist_tail) {
    if (!q4_ple_ctx || ple_ngram <= 0 || ple_ngram > 16) return;
    device int* row = q4_ple_ctx + b * ple_ngram;
    row[0] = toks[b];
    bool cut = false;
    for (int s = 1; s < ple_ngram; ++s) {
        int pt = -1;
        if (!cut) {
            if (s <= dep) {
                pt = toks[int(anc_row[dep - s])];
            } else {
                const int k = s - dep - 1;
                pt = (k >= 0 && k < 16) ? ple_hist_tail[k] : -1;
            }
        }
        cut = cut || (pt < 0) || (pt == ple_eos);
        row[s] = cut ? ple_eos : pt;
    }
}

static inline void solo_stage_write_ple_ctx_row_tg(device int* q4_ple_ctx, int b, int ple_ngram, int ple_eos,
                                                   threadgroup const int* toks, int dep,
                                                   threadgroup const uchar* anc_row,
                                                   device const int* ple_hist_tail) {
    if (!q4_ple_ctx || ple_ngram <= 0 || ple_ngram > 16) return;
    device int* row = q4_ple_ctx + b * ple_ngram;
    row[0] = toks[b];
    bool cut = false;
    for (int s = 1; s < ple_ngram; ++s) {
        int pt = -1;
        if (!cut) {
            if (s <= dep) {
                pt = toks[int(anc_row[dep - s])];
            } else {
                const int k = s - dep - 1;
                pt = (k >= 0 && k < 16) ? ple_hist_tail[k] : -1;
            }
        }
        cut = cut || (pt < 0) || (pt == ple_eos);
        row[s] = cut ? ple_eos : pt;
    }
}

static inline void solo_stage_write_fail_closed(device const SoloTree16StageReq& req,
                                                device SoloPolyTreeSpec16* q4_tree16,
                                                device int* q4_tok_ids,
                                                device long* q4_at,
                                                device int* q4_ple_ctx,
                                                device SoloTree16VerifyReq* next_req,
                                                device SoloTree16StageOut* stage_out) {
    const int t_safe = clamp(req.t_expected, 1, 16);
    const int safe_anc = (req.n_vocab > 0 && req.anchor >= 0 && req.anchor < req.n_vocab) ? req.anchor : 0;
    const long safe_pos0 = (req.pos0 > 0l) ? req.pos0 : 0l;

    if (q4_tree16) {
        q4_tree16->n = uchar(t_safe);
        q4_tree16->is_linear = uchar(1);
        q4_tree16->max_branch_slot = uchar(0);
        for (int i = 0; i < 5; ++i) q4_tree16->_pad[i] = uchar(0);
        for (int i = 0; i < 8; ++i) q4_tree16->_tail_pad[i] = uchar(0);
        for (int b = 0; b < 16; ++b) {
            if (b >= t_safe) {
                q4_tree16->parent[b] = char(-1);
                q4_tree16->depth[b] = uchar(0);
                q4_tree16->branch_slot[b] = char(-1);
                q4_tree16->mask[b] = ushort(0);
                for (int d = 0; d < 16; ++d) q4_tree16->anc[b][d] = uchar(0);
                for (int k = 0; k < 3; ++k) q4_tree16->gdn_anc[b][k] = char(-1);
                for (int k = 0; k < 3; ++k) q4_tree16->ple_anc[b][k] = char(-1);
            } else {
                q4_tree16->parent[b] = (b == 0) ? char(-1) : char(b - 1);
                q4_tree16->depth[b] = uchar(b);
                q4_tree16->branch_slot[b] = char(-1);
                q4_tree16->mask[b] = ushort((1u << uint(b + 1)) - 1u);
                for (int d = 0; d < 16; ++d) q4_tree16->anc[b][d] = (d <= b) ? uchar(d) : uchar(0);
                q4_tree16->gdn_anc[b][0] = char(b - 3);
                q4_tree16->gdn_anc[b][1] = char(b - 2);
                q4_tree16->gdn_anc[b][2] = char(b - 1);
                q4_tree16->ple_anc[b][0] = char(b - 9);
                q4_tree16->ple_anc[b][1] = char(b - 6);
                q4_tree16->ple_anc[b][2] = char(b - 3);
            }
        }
    }
    if (q4_tok_ids) {
        for (int b = 0; b < t_safe; ++b) q4_tok_ids[b] = safe_anc;
    }
    if (q4_at) {
        for (int b = 0; b < t_safe; ++b) {
            q4_at[2 * b] = safe_pos0 + long(b);
            q4_at[2 * b + 1] = req.turn0 + long(b);
        }
    }
    if (q4_ple_ctx && req.ple_ngram > 0 && req.ple_ngram <= 16 && q4_tok_ids && q4_tree16) {
        for (int b = 0; b < t_safe; ++b) {
            solo_stage_write_ple_ctx_row(q4_ple_ctx, b, req.ple_ngram, req.ple_eos,
                                         q4_tok_ids, b, q4_tree16->anc[b], req.ple_hist_tail);
        }
    }
    if (next_req) {
        next_req->t = 0;
        next_req->win_tok[0] = safe_anc;
    }
    if (stage_out) {
        stage_out->valid = 0;
        stage_out->t_built = 0;
        stage_out->_pad[0] = 0;
        stage_out->_pad[1] = 0;
        for (int i = 0; i < 16; ++i) stage_out->probs[i] = 0.0f;
    }
}

// Kernel 7: GPU-side Greedy Tree16 staging on q_cs ({1, 1, 1}, 32 threads, fast_math=false).
kernel void poly_a10_solo_t16_stage_next_greedy(constant SoloStageGreedyArgs& a [[buffer(0)]],
                                                uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0u) return;
    device const SoloTree16StageReq& req = *a.req;
    const int t = req.t_expected;
    const int n_vocab = req.n_vocab;

    bool ok = (t >= 2 && t <= 16 && n_vocab > 0 && req.pos0 >= 0l &&
               req.anchor >= 0 && req.anchor < n_vocab &&
               req.ple_ngram >= 0 && req.ple_ngram <= 16 &&
               a.df2_tree16 != nullptr && a.df2_out_tok != nullptr && a.df2_out_prob != nullptr &&
               a.q4_tree16 != nullptr && a.q4_tok_ids != nullptr && a.q4_at != nullptr &&
               a.next_req != nullptr && a.stage_out != nullptr);
    if (ok) {
        const SoloPolyTreeSpec16 ts = *a.df2_tree16;
        if (int(ts.n) != t || ts.is_linear > 1u || int(ts.parent[0]) != -1 || ts.depth[0] != 0u) {
            ok = false;
        }
        for (int b = 1; ok && b < t; ++b) {
            const int par = int(ts.parent[b]);
            const int dep = int(ts.depth[b]);
            const int tok = a.df2_out_tok[b - 1];
            if (par < 0 || par >= b || dep != int(ts.depth[par]) + 1 || dep >= 16 ||
                tok < 0 || tok >= n_vocab) {
                ok = false;
                break;
            }
            for (int d = 0; d <= dep; ++d) {
                if (int(ts.anc[b][d]) >= t) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            *a.q4_tree16 = ts;
            a.q4_tok_ids[0] = req.anchor;
            a.q4_at[0] = req.pos0;
            a.q4_at[1] = req.turn0;
            a.next_req->t = t;
            a.next_req->win_tok[0] = req.anchor;
            a.next_req->parent[0] = char(-1);
            a.stage_out->valid = 1;
            a.stage_out->t_built = t;
            a.stage_out->_pad[0] = 0;
            a.stage_out->_pad[1] = 0;
            a.stage_out->probs[0] = 1.0f;
            for (int b = 1; b < t; ++b) {
                const int tok = a.df2_out_tok[b - 1];
                a.q4_tok_ids[b] = tok;
                a.q4_at[2 * b] = req.pos0 + long(b);
                a.q4_at[2 * b + 1] = req.turn0 + long(ts.depth[b]);
                a.next_req->win_tok[b] = tok;
                a.next_req->parent[b] = ts.parent[b];
                a.stage_out->probs[b] = a.df2_out_prob[b - 1];
            }
            for (int b = t; b < 16; ++b) {
                a.stage_out->probs[b] = 0.0f;
            }
            if (a.q4_ple_ctx && req.ple_ngram > 0) {
                for (int b = 0; b < t; ++b) {
                    solo_stage_write_ple_ctx_row(a.q4_ple_ctx, b, req.ple_ngram, req.ple_eos,
                                                 a.q4_tok_ids, int(ts.depth[b]), a.q4_tree16->anc[b],
                                                 req.ple_hist_tail);
                }
            }
            return;
        }
    }
    solo_stage_write_fail_closed(req, a.q4_tree16, a.q4_tok_ids, a.q4_at, a.q4_ple_ctx, a.next_req, a.stage_out);
}

static inline ulong solo_philox_u53(ulong seed, ulong counter, uint step) {
    uint c0 = uint(counter & 0xFFFFFFFFul);
    uint c1 = uint(counter >> 32u);
    uint c2 = 0x54523136u;  // "TR16" domain separation tag (bit-exact with C++ philox_uniform_f64)
    uint c3 = step;
    uint k0 = uint(seed & 0xFFFFFFFFul);
    uint k1 = uint(seed >> 32u);
    for (int r = 0; r < 10; ++r) {
        const ulong p0 = ulong(c0) * 0xD2511F53ul;
        const ulong p1 = ulong(c2) * 0xCD9E8D57ul;
        const uint lo0 = uint(p0);
        const uint hi0 = uint(p0 >> 32u);
        const uint lo1 = uint(p1);
        const uint hi1 = uint(p1 >> 32u);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const ulong bits64 = (ulong(c0) << 32u) | ulong(c1);
    return bits64 >> 11u;
}

static inline int solo_stage_width_cap_for_depth(int dep, int max_width) {
    const int w = clamp(max_width, 2, 4);
    return (dep <= 1) ? w : min(w, 2);
}

static inline float solo_stage_bf16_dot8(uint4 p, threadgroup const float* v) {
    float acc = 0.0f;
    acc = fma(as_type<float>((p.x & 0xFFFFu) << 16u), v[0], acc);
    acc = fma(as_type<float>(p.x & 0xFFFF0000u),      v[1], acc);
    acc = fma(as_type<float>((p.y & 0xFFFFu) << 16u), v[2], acc);
    acc = fma(as_type<float>(p.y & 0xFFFF0000u),      v[3], acc);
    acc = fma(as_type<float>((p.z & 0xFFFFu) << 16u), v[4], acc);
    acc = fma(as_type<float>(p.z & 0xFFFF0000u),      v[5], acc);
    acc = fma(as_type<float>((p.w & 0xFFFFu) << 16u), v[6], acc);
    acc = fma(as_type<float>(p.w & 0xFFFF0000u),      v[7], acc);
    return acc;
}

template <bool Q4>
static inline void solo_stage_score_candidates(int prev_tok, int depth_row, int rank, int n_vocab,
                                               float out_mult, float softcap,
                                               device const float* hsel, device const float* topval,
                                               device const int* toptok,
                                               device const ushort* pred_cb, device const ushort* succ_cb,
                                               threadgroup float* vp, threadgroup float* sc, uint tid) {
    const uint w = tid >> 5u;
    const uint lane = tid & 31u;
    const int j0 = int(w) * 2;
    const int j1 = j0 + 1;
    if constexpr (Q4) {
        device const uchar* pr =
            reinterpret_cast<device const uchar*>(pred_cb) + ulong(prev_tok) * ulong((rank >> 5) * 18);
        device const uchar* blk = pr + ulong(tid >> 5u) * 18ul;
        const float d = float(*reinterpret_cast<device const half*>(blk));
        const int j = int(tid & 31u);
        const uchar by = blk[2 + (j & 15)];
        const float pv = float(((j < 16) ? int(by & 15u) : int(by >> 4u)) - 8) * d;
        vp[tid] = pv * hsel[ulong(depth_row) * ulong(rank) + ulong(tid)];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int j = j0; j <= j1; ++j) {
            const int tok = toptok[depth_row * 16 + j];
            const bool valid = (tok >= 0 && tok < n_vocab);
            float acc = 0.0f;
            if (valid) {
                device const uchar* sr =
                    reinterpret_cast<device const uchar*>(succ_cb) + ulong(tok) * ulong((rank >> 5) * 18);
                const uint blk_idx = lane >> 2u;
                const uint sub = lane & 3u;
                device const uchar* sblk = sr + ulong(blk_idx) * 18ul;
                const float sd = float(*reinterpret_cast<device const half*>(sblk));
                const uint byte_off = 2u + ((sub & 1u) ? 8u : 0u);
                const bool hi_nib = (sub >= 2u);
                const uint v_base = lane * 8u;
#pragma clang loop unroll(full)
                for (uint e = 0u; e < 8u; ++e) {
                    const uchar sby = sblk[byte_off + e];
                    const int q = int(hi_nib ? (sby >> 4u) : (sby & 15u)) - 8;
                    acc = fma(float(q) * sd, vp[v_base + e], acc);
                }
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                float val = valid ? (topval[depth_row * 16 + j] * out_mult + acc) : -INFINITY;
                if (valid && softcap > 0.0f) val = softcap * precise::tanh(val / softcap);
                sc[j] = val;
            }
        }
    } else {
        const bool succ_a16 = ((reinterpret_cast<ulong>(succ_cb) & 15ul) == 0ul);
        const bool pred_a16 = ((reinterpret_cast<ulong>(pred_cb) & 15ul) == 0ul);
        const bool hsel_a16 = ((reinterpret_cast<ulong>(hsel) & 15ul) == 0ul);
        const int tok0 = toptok[depth_row * 16 + j0];
        const int tok1 = toptok[depth_row * 16 + j1];
        const bool v0 = (tok0 >= 0 && tok0 < n_vocab);
        const bool v1 = (tok1 >= 0 && tok1 < n_vocab);

        // Issue pred_cb + all 16 succ_cb 16B vector loads in one parallel wave before the vp barrier.
        uint4 p0 = uint4(0u);
        uint4 p1 = uint4(0u);
        if (succ_a16) {
            if (v0) p0 = *reinterpret_cast<device const uint4*>(succ_cb + ulong(tok0) * ulong(rank) + ulong(lane) * 8ul);
            if (v1) p1 = *reinterpret_cast<device const uint4*>(succ_cb + ulong(tok1) * ulong(rank) + ulong(lane) * 8ul);
        }
        if (pred_a16) {
            if (tid < 32u) {
                const uint4 pr = *reinterpret_cast<device const uint4*>(
                    pred_cb + ulong(prev_tok) * ulong(rank) + ulong(tid) * 8ul);
                const uint base = tid * 8u;
                device const float* hr = hsel + ulong(depth_row) * ulong(rank) + ulong(base);
                float4 h0, h1;
                if (hsel_a16) {
                    h0 = *reinterpret_cast<device const float4*>(hr);
                    h1 = *reinterpret_cast<device const float4*>(hr + 4);
                } else {
                    h0 = float4(hr[0], hr[1], hr[2], hr[3]);
                    h1 = float4(hr[4], hr[5], hr[6], hr[7]);
                }
                vp[base + 0u] = as_type<float>((pr.x & 0xFFFFu) << 16u) * h0.x;
                vp[base + 1u] = as_type<float>(pr.x & 0xFFFF0000u)      * h0.y;
                vp[base + 2u] = as_type<float>((pr.y & 0xFFFFu) << 16u) * h0.z;
                vp[base + 3u] = as_type<float>(pr.y & 0xFFFF0000u)      * h0.w;
                vp[base + 4u] = as_type<float>((pr.z & 0xFFFFu) << 16u) * h1.x;
                vp[base + 5u] = as_type<float>(pr.z & 0xFFFF0000u)      * h1.y;
                vp[base + 6u] = as_type<float>((pr.w & 0xFFFFu) << 16u) * h1.z;
                vp[base + 7u] = as_type<float>(pr.w & 0xFFFF0000u)      * h1.w;
            }
        } else {
            vp[tid] = solo_bf16_to_f32(pred_cb[ulong(prev_tok) * ulong(rank) + ulong(tid)]) *
                      hsel[ulong(depth_row) * ulong(rank) + ulong(tid)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint v_base = lane * 8u;
        if (succ_a16) {
            float acc0 = v0 ? solo_stage_bf16_dot8(p0, vp + v_base) : 0.0f;
            float acc1 = v1 ? solo_stage_bf16_dot8(p1, vp + v_base) : 0.0f;
            acc0 = simd_sum(acc0);
            acc1 = simd_sum(acc1);
            if (lane == 0u) {
                float val0 = v0 ? (topval[depth_row * 16 + j0] * out_mult + acc0) : -INFINITY;
                if (v0 && softcap > 0.0f) val0 = softcap * precise::tanh(val0 / softcap);
                sc[j0] = val0;
                float val1 = v1 ? (topval[depth_row * 16 + j1] * out_mult + acc1) : -INFINITY;
                if (v1 && softcap > 0.0f) val1 = softcap * precise::tanh(val1 / softcap);
                sc[j1] = val1;
            }
        } else {
            for (int j = j0; j <= j1; ++j) {
                const int tok = (j == j0) ? tok0 : tok1;
                const bool valid = (j == j0) ? v0 : v1;
                float acc = 0.0f;
                if (valid) {
                    device const ushort* sr = succ_cb + ulong(tok) * ulong(rank) + ulong(lane) * 8ul;
#pragma clang loop unroll(full)
                    for (uint e = 0u; e < 8u; ++e) {
                        acc = fma(solo_bf16_to_f32(sr[e]), vp[v_base + e], acc);
                    }
                }
                acc = simd_sum(acc);
                if (lane == 0u) {
                    float val = valid ? (topval[depth_row * 16 + j] * out_mult + acc) : -INFINITY;
                    if (valid && softcap > 0.0f) val = softcap * precise::tanh(val / softcap);
                    sc[j] = val;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void solo_stage_refresh_unused_cache(int u, threadgroup float base_p[16][16],
                                                   threadgroup const int* base_n,
                                                   threadgroup const ushort* used_mask,
                                                   threadgroup float* unused_sum_c,
                                                   threadgroup int* best_k_c,
                                                   threadgroup float* best_p_c) {
    const int bn = base_n[u];
    const ushort um = used_mask[u];
    float usum = 0.0f;
    float ucomp = 0.0f;
    int bk = -1;
    float bp = -1.0f;
    for (int k = 0; k < bn; ++k) {
        if ((um & ushort(1u << uint(k))) != 0u) continue;
        const float pk = base_p[u][k];
        if (pk > 0.0f) {
            const float ts = usum + pk;
            if (fabs(usum) >= fabs(pk)) ucomp += (usum - ts) + pk;
            else ucomp += (pk - ts) + usum;
            usum = ts;
            if (pk > bp) {
                bp = pk;
                bk = k;
            }
        }
    }
    unused_sum_c[u] = usum + ucomp;
    best_k_c[u] = bk;
    best_p_c[u] = bp;
}

static inline void solo_stage_finish_softmax(int u, int depth_row, int n_vocab, float inv_temp,
                                             device const int* toptok, threadgroup const float* sc,
                                             threadgroup float* w_tmp, threadgroup int* tok_tmp,
                                             threadgroup int base_ids[16][16], threadgroup float base_p[16][16],
                                             threadgroup int* base_n, threadgroup float* coll_p,
                                             threadgroup uchar* base_ready, threadgroup const ushort* used_mask,
                                             threadgroup float* unused_sum_c, threadgroup int* best_k_c,
                                             threadgroup float* best_p_c, uint tid) {
    if (tid >= 32u) return;
    int tok_l = -1;
    float sc_l = -INFINITY;
    bool val_l = false;
    if (tid < 16u) {
        tok_l = toptok[depth_row * 16 + int(tid)];
        sc_l = sc[tid];
        val_l = (tok_l >= 0 && tok_l < n_vocab && solo_is_finite(sc_l));
    }
    const float mx = simd_max(val_l ? sc_l : -INFINITY);
    if (tid < 16u) {
        float wl = 0.0f;
        if (val_l && solo_is_finite(mx)) {
            const float e = exp((sc_l - mx) * inv_temp);
            if (e > 0.0f && solo_is_finite(e)) wl = e;
        }
        w_tmp[tid] = wl;
        tok_tmp[tid] = tok_l;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (tid != 0u) return;
    base_ready[u] = uchar(1);
    base_n[u] = 0;
    coll_p[u] = 0.0f;
    unused_sum_c[u] = 0.0f;
    best_k_c[u] = -1;
    best_p_c[u] = -1.0f;
    if (!solo_is_finite(mx)) return;

    float w_sum = 0.0f;
    float w_comp = 0.0f;
    int m = 0;
    for (int j = 0; j < 16; ++j) {
        const float w = w_tmp[j];
        if (!(w > 0.0f)) continue;
        const int tok = tok_tmp[j];
        int at = -1;
        for (int k = 0; k < m; ++k) {
            if (base_ids[u][k] == tok) {
                at = k;
                break;
            }
        }
        if (at >= 0) {
            base_p[u][at] += w;
        } else {
            base_ids[u][m] = tok;
            base_p[u][m] = w;
            ++m;
        }
        const float ts = w_sum + w;
        if (fabs(w_sum) >= fabs(w)) w_comp += (w_sum - ts) + w;
        else w_comp += (w - ts) + w_sum;
        w_sum = ts;
    }
    w_sum += w_comp;
    if (m <= 0 || !(w_sum > 0.0f) || !solo_is_finite(w_sum)) return;

    const float inv_w = 1.0f / w_sum;
    float c_sum = 0.0f;
    for (int k = 0; k < m; ++k) {
        const float pk = base_p[u][k] * inv_w;
        base_p[u][k] = pk;
        c_sum += pk * pk;
    }
    base_n[u] = m;
    coll_p[u] = c_sum;
    solo_stage_refresh_unused_cache(u, base_p, base_n, used_mask, unused_sum_c, best_k_c, best_p_c);
}

static inline float solo_stage_a_first_for(int u, threadgroup const float* coll_p, threadgroup const uchar* raw_dep) {
    const float clamped_c = clamp(coll_p[u], 0.05f, 0.96f);
    return (raw_dep[u] == 0u) ? clamp(0.54f + 0.38f * clamped_c, 0.56f, 0.92f)
                              : clamp(0.46f + 0.42f * clamped_c, 0.48f, 0.88f);
}

static inline int solo_stage_draw_child(int u, float child_reach, ulong seed, ulong counter,
                                        threadgroup uint* draw_step, threadgroup int* n_nodes,
                                        threadgroup int* n_branch_nodes,
                                        threadgroup int base_ids[16][16], threadgroup float base_p[16][16],
                                        threadgroup int* base_n, threadgroup ushort* used_mask,
                                        threadgroup float* unused_sum_c, threadgroup int* best_k_c,
                                        threadgroup float* best_p_c,
                                        threadgroup int* raw_tok, threadgroup char* raw_par, threadgroup uchar* raw_dep,
                                        threadgroup uchar raw_ch[16][16], threadgroup uchar* raw_nch,
                                        threadgroup float* raw_prob, threadgroup float* est_reach,
                                        threadgroup int* raw_q_n, threadgroup int raw_q_ids[16][16],
                                        threadgroup float raw_q_p[16][16]) {
    const int bn = base_n[u];
    const float unused_sum = unused_sum_c[u];
    const int best_unused_k = best_k_c[u];
    if (best_unused_k < 0 || !(unused_sum > 0.0f) || !solo_is_finite(unused_sum)) return -1;

    const int v = *n_nodes;
    int qn = 0;
    int cand_k_map[16];
    const float inv_unused = 1.0f / unused_sum;
    for (int k = 0; k < bn; ++k) {
        if ((used_mask[u] & ushort(1u << uint(k))) != 0u) continue;
        const float pk = base_p[u][k];
        if (!(pk > 0.0f)) continue;
        const float qp_f = pk * inv_unused;
        if (qp_f > 0.0f && solo_is_finite(qp_f)) {
            raw_q_ids[v][qn] = base_ids[u][k];
            raw_q_p[v][qn] = qp_f;
            cand_k_map[qn] = k;
            ++qn;
        }
    }
    if (qn == 0) {
        raw_q_ids[v][0] = base_ids[u][best_unused_k];
        raw_q_p[v][0] = 1.0f;
        cand_k_map[0] = best_unused_k;
        qn = 1;
    }
    raw_q_n[v] = qn;

    // Sample child on the exact stored float proposal raw_q_p[v][0..qn-1] via Kahan sum + 53-bit Philox
    // split (u_hi, u_lo) so draft law == verifier q_j (SpecInfer Theorem 4.2, TVD == 0).
    float q_sum = 0.0f;
    float q_comp = 0.0f;
    for (int m = 0; m < qn; ++m) {
        const float qp = raw_q_p[v][m];
        const float ts = q_sum + qp;
        if (fabs(q_sum) >= fabs(qp)) q_comp += (q_sum - ts) + qp;
        else q_comp += (qp - ts) + q_sum;
        q_sum = ts;
    }
    q_sum += q_comp;

    const uint step_now = *draw_step;
    *draw_step = step_now + 1u;
    const ulong u53 = solo_philox_u53(seed, counter, step_now);
    const float u_hi = float(u53 >> 29u) * (1.0f / 16777216.0f);
    const float u_lo = float(u53 & ((1ul << 29u) - 1ul)) * (1.0f / 9007199254740992.0f);
    const float target = fma(u_hi, q_sum, u_lo * q_sum);

    float cum = 0.0f;
    float ccomp = 0.0f;
    int chosen_m = qn - 1;
    for (int m = 0; m < qn; ++m) {
        const float qp = raw_q_p[v][m];
        const float ts = cum + qp;
        if (fabs(cum) >= fabs(qp)) ccomp += (cum - ts) + qp;
        else ccomp += (qp - ts) + cum;
        cum = ts;
        if (target < (cum + ccomp)) {
            chosen_m = m;
            break;
        }
    }
    const int chosen_k = cand_k_map[chosen_m];

    *n_nodes = v + 1;
    raw_tok[v] = base_ids[u][chosen_k];
    raw_par[v] = char(u);
    raw_dep[v] = uchar(raw_dep[u] + 1u);
    raw_prob[v] = base_p[u][chosen_k];
    if (raw_nch[u] == 1u) *n_branch_nodes = *n_branch_nodes + 1;
    raw_ch[u][raw_nch[u]++] = uchar(v);
    used_mask[u] |= ushort(1u << uint(chosen_k));
    est_reach[v] = child_reach;
    solo_stage_refresh_unused_cache(u, base_p, base_n, used_mask, unused_sum_c, best_k_c, best_p_c);
    return v;
}

// Kernel 8: GPU-side Filtration-Safe Without-Replacement Residual Tree16 builder + stager on q_cs
// ({1, 1, 1}, 256 threads, fast_math=false, BF16 and Q4_0 codebooks).
template <bool Q4>
kernel void poly_a10_solo_t16_stage_next_residual_t(constant SoloStageResidualArgs& a [[buffer(0)]],
                                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float vp[256];
    threadgroup float sc[16];
    threadgroup float w_tmp[16];
    threadgroup int tok_tmp[16];
    threadgroup int base_ids[16][16];
    threadgroup float base_p[16][16];
    threadgroup int base_n[16];
    threadgroup float coll_p[16];
    threadgroup uchar base_ready[16];
    threadgroup float unused_sum_c[16];
    threadgroup int best_k_c[16];
    threadgroup float best_p_c[16];
    threadgroup int raw_tok[16];
    threadgroup char raw_par[16];
    threadgroup uchar raw_dep[16];
    threadgroup uchar raw_ch[16][16];
    threadgroup uchar raw_nch[16];
    threadgroup float raw_prob[16];
    threadgroup float est_reach[16];
    threadgroup ushort used_mask[16];
    threadgroup int raw_q_n[16];
    threadgroup int raw_q_ids[16][16];
    threadgroup float raw_q_p[16][16];
    threadgroup int s_dfs_to_raw[16];
    threadgroup char s_par[16];
    threadgroup uchar s_dep[16];
    threadgroup char s_bslot[16];
    threadgroup ushort s_mask[16];
    threadgroup uchar s_anc[16][16];
    threadgroup int s_dfs_tok[16];
    threadgroup int s_n_nodes;
    threadgroup int s_n_branch_nodes;
    threadgroup uint s_draw_step;
    threadgroup int s_break;
    threadgroup int s_n_dfs;

    device const SoloTree16StageReq& req = *a.req;
    const int target_nodes = req.t_expected;
    const int n_vocab = req.n_vocab;
    const int rank = req.df2_rank;
    const int df2_ndraft = req.df2_ndraft;

    const bool bad_args =
        (target_nodes < 2 || target_nodes > 16 || n_vocab <= 0 || req.pos0 < 0l ||
         req.anchor < 0 || req.anchor >= n_vocab || rank != 256 ||
         df2_ndraft < 1 || df2_ndraft > 15 || req.ple_ngram < 0 || req.ple_ngram > 16 ||
         a.hsel == nullptr || a.topval == nullptr || a.toptok == nullptr ||
         a.pred_cb == nullptr || a.succ_cb == nullptr ||
         a.q4_tree16 == nullptr || a.q4_tok_ids == nullptr || a.q4_at == nullptr ||
         a.next_req == nullptr || a.stage_out == nullptr);
    if (bad_args) {
        if (tid == 0u) {
            solo_stage_write_fail_closed(req, a.q4_tree16, a.q4_tok_ids, a.q4_at, a.q4_ple_ctx,
                                         a.next_req, a.stage_out);
        }
        return;
    }

    const int eff_width = clamp(req.max_width, 2, 4);
    const float eff_decay = solo_is_finite(req.depth_decay) ? clamp(req.depth_decay, 0.50f, 1.0f) : 0.96f;
    const float eff_temp = solo_is_finite(req.draw_temp) ? clamp(req.draw_temp, 0.05f, 4.0f) : 1.0f;
    const float inv_temp = 1.0f / eff_temp;
    const float out_mult = req.df2_out_mult;
    const float softcap = req.df2_softcap;

    float decay_pows[16];
    if (tid == 0u) {
        decay_pows[0] = 1.0f;
        for (int d = 1; d < 16; ++d) decay_pows[d] = decay_pows[d - 1] * eff_decay;
    }

    if (tid < 16u) {
        base_n[tid] = 0;
        coll_p[tid] = 0.0f;
        base_ready[tid] = uchar(0);
        unused_sum_c[tid] = 0.0f;
        best_k_c[tid] = -1;
        best_p_c[tid] = -1.0f;
        raw_tok[tid] = 0;
        raw_par[tid] = char(-1);
        raw_dep[tid] = uchar(0);
        raw_nch[tid] = uchar(0);
        raw_prob[tid] = 0.0f;
        est_reach[tid] = 0.0f;
        used_mask[tid] = ushort(0);
        raw_q_n[tid] = 0;
    }
    if (tid == 0u) {
        raw_tok[0] = req.anchor;
        raw_par[0] = char(-1);
        raw_dep[0] = uchar(0);
        raw_prob[0] = 1.0f;
        est_reach[0] = 1.0f;
        s_n_nodes = 1;
        s_n_branch_nodes = 0;
        s_draw_step = 0u;
        s_break = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1: score root node 0 across all 256 threads, warp-0 parallel softmax, draw root's first child 0 -> 1.
    solo_stage_score_candidates<Q4>(req.anchor, 0, rank, n_vocab, out_mult, softcap,
                                    a.hsel, a.topval, a.toptok, a.pred_cb, a.succ_cb, vp, sc, tid);
    solo_stage_finish_softmax(0, 0, n_vocab, inv_temp, a.toptok, sc, w_tmp, tok_tmp,
                              base_ids, base_p, base_n, coll_p, base_ready, used_mask,
                              unused_sum_c, best_k_c, best_p_c, tid);
    if (tid == 0u) {
        const float a1_root = solo_stage_a_first_for(0, coll_p, raw_dep);
        if (solo_stage_draw_child(0, a1_root, req.seed, req.counter, &s_draw_step, &s_n_nodes, &s_n_branch_nodes,
                                  base_ids, base_p, base_n, used_mask, unused_sum_c, best_k_c, best_p_c,
                                  raw_tok, raw_par, raw_dep, raw_ch, raw_nch, raw_prob, est_reach,
                                  raw_q_n, raw_q_ids, raw_q_p) < 0) {
            s_break = 1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: F_{t-1}-measurable marginal gain expansion up to target_nodes (all barriers uniform).
    while (s_break == 0 && s_n_nodes < target_nodes) {
        const int last_u = s_n_nodes - 1;
        const int last_du = int(raw_dep[last_u]);
        if (last_du < df2_ndraft && base_ready[last_u] == 0u) {
            solo_stage_score_candidates<Q4>(raw_tok[last_u], last_du, rank, n_vocab, out_mult, softcap,
                                            a.hsel, a.topval, a.toptok, a.pred_cb, a.succ_cb, vp, sc, tid);
            solo_stage_finish_softmax(last_u, last_du, n_vocab, inv_temp, a.toptok, sc, w_tmp, tok_tmp,
                                      base_ids, base_p, base_n, coll_p, base_ready, used_mask,
                                      unused_sum_c, best_k_c, best_p_c, tid);
        }

        if (tid == 0u) {
            int best_u = -1;
            float best_gain = -1.0f;
            float best_next_reach = 0.0f;
            const int cur_n = s_n_nodes;
            for (int u = 0; u < cur_n; ++u) {
                const int du = int(raw_dep[u]);
                if (du >= df2_ndraft) continue;
                if (int(raw_nch[u]) >= solo_stage_width_cap_for_depth(du, eff_width)) continue;
                if (raw_nch[u] == 1u && s_n_branch_nodes >= 7) continue;

                const float unused_sum = unused_sum_c[u];
                const int best_unused_k = best_k_c[u];
                const float best_unused_p = best_p_c[u];
                if (best_unused_k < 0 || !(unused_sum > 0.0f)) continue;

                const float top1_wor = clamp(best_unused_p / unused_sum, 0.0f, 1.0f);
                const float decay_pow = decay_pows[du];
                float next_reach = 0.0f;
                if (raw_nch[u] == 0u) {
                    next_reach = est_reach[u] * solo_stage_a_first_for(u, coll_p, raw_dep);
                } else {
                    const float a1 = solo_stage_a_first_for(u, coll_p, raw_dep);
                    const float fail_rate = (1.0f - a1) / fmax(0.25f, 1.0f - coll_p[u]);
                    const float p_wor_accept = fmin(1.0f, unused_sum * fail_rate) * (0.45f + 0.55f * top1_wor);
                    next_reach = est_reach[u] * p_wor_accept;
                }
                const float gain = next_reach * decay_pow;
                if (gain > best_gain) {
                    best_gain = gain;
                    best_u = u;
                    best_next_reach = next_reach;
                }
            }

            if (best_u < 0 ||
                solo_stage_draw_child(best_u, best_next_reach, req.seed, req.counter, &s_draw_step, &s_n_nodes,
                                      &s_n_branch_nodes, base_ids, base_p, base_n, used_mask, unused_sum_c, best_k_c,
                                      best_p_c, raw_tok, raw_par, raw_dep, raw_ch, raw_nch, raw_prob, est_reach,
                                      raw_q_n, raw_q_ids, raw_q_p) < 0) {
                s_break = 1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 3: tid==0 computes DFS order & metadata; tid<16 stages all rows in parallel (100% uniform barrier).
    if (tid == 0u) {
        const int n_nodes = s_n_nodes;
        int stk[16];
        int raw_to_dfs[16];
        int valid_nch[16];
        bool visited[16];
        for (int i = 0; i < 16; ++i) {
            raw_to_dfs[i] = -1;
            valid_nch[i] = 0;
            visited[i] = false;
        }
        int top = 0;
        int n_dfs = 0;
        if (n_nodes >= 2) {
            stk[top++] = 0;
            visited[0] = true;
            while (top > 0) {
                const int r = stk[--top];
                raw_to_dfs[r] = n_dfs;
                s_dfs_to_raw[n_dfs] = r;
                ++n_dfs;
                const int nc = min(int(raw_nch[r]), 16);
                for (int i = nc - 1; i >= 0; --i) {
                    const int c = int(raw_ch[r][i]);
                    if (c > 0 && c < n_nodes && !visited[c] && int(raw_par[c]) == r) {
                        visited[c] = true;
                        ++valid_nch[r];
                        stk[top++] = c;
                    }
                }
            }
        }
        s_n_dfs = n_dfs;
        if (n_dfs != target_nodes) {
            solo_stage_write_fail_closed(req, a.q4_tree16, a.q4_tok_ids, a.q4_at, a.q4_ple_ctx,
                                         a.next_req, a.stage_out);
        } else {
            int next_bslot = 0;
            int is_lin = 1;
            for (int b = 0; b < n_dfs; ++b) {
                const int r = s_dfs_to_raw[b];
                const char par = (b == 0) ? char(-1) : char(raw_to_dfs[int(raw_par[r])]);
                const int dep = (b == 0) ? 0 : (int(s_dep[int(par)]) + 1);
                s_par[b] = par;
                s_dep[b] = uchar(dep);
                s_dfs_tok[b] = raw_tok[r];
                if (b > 0 && int(par) != b - 1) is_lin = 0;
                s_bslot[b] = (valid_nch[r] >= 2) ? char(next_bslot++) : char(-1);
                if (b == 0) {
                    s_mask[0] = ushort(1u);
                    s_anc[0][0] = uchar(0);
                    for (int d = 1; d < 16; ++d) s_anc[0][d] = uchar(0);
                } else {
                    s_mask[b] = ushort(s_mask[int(par)] | (1u << uint(b)));
                    for (int d = 0; d < dep; ++d) s_anc[b][d] = s_anc[int(par)][d];
                    s_anc[b][dep] = uchar(b);
                    for (int d = dep + 1; d < 16; ++d) s_anc[b][d] = uchar(0);
                }
            }
            device SoloPolyTreeSpec16* ts = a.q4_tree16;
            ts->n = uchar(n_dfs);
            ts->is_linear = uchar(is_lin);
            ts->max_branch_slot = uchar(next_bslot);
            for (int i = 0; i < 5; ++i) ts->_pad[i] = uchar(0);
            for (int i = 0; i < 8; ++i) ts->_tail_pad[i] = uchar(0);
            a.next_req->t = n_dfs;
            a.stage_out->valid = 1;
            a.stage_out->t_built = n_dfs;
            a.stage_out->_pad[0] = 0;
            a.stage_out->_pad[1] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int n_dfs = s_n_dfs;
    if (n_dfs != target_nodes || tid >= 16u) return;

    const int b = int(tid);
    device SoloPolyTreeSpec16* ts = a.q4_tree16;
    if (b >= n_dfs) {
        ts->parent[b] = char(-1);
        ts->depth[b] = uchar(0);
        ts->branch_slot[b] = char(-1);
        ts->mask[b] = ushort(0);
        for (int d = 0; d < 16; ++d) ts->anc[b][d] = uchar(0);
        for (int k = 0; k < 3; ++k) ts->gdn_anc[b][k] = char(-1);
        for (int k = 0; k < 3; ++k) ts->ple_anc[b][k] = char(-1);
        a.stage_out->probs[b] = 0.0f;
        return;
    }

    const int r = s_dfs_to_raw[b];
    const int tok = s_dfs_tok[b];
    const char par = s_par[b];
    const int dep = int(s_dep[b]);

    ts->parent[b] = par;
    ts->depth[b] = uchar(dep);
    ts->branch_slot[b] = s_bslot[b];
    ts->mask[b] = s_mask[b];
    for (int d = 0; d < 16; ++d) ts->anc[b][d] = s_anc[b][d];
    ts->gdn_anc[b][0] = (dep >= 3) ? char(s_anc[b][dep - 3]) : char(dep - 3);
    ts->gdn_anc[b][1] = (dep >= 2) ? char(s_anc[b][dep - 2]) : char(dep - 2);
    ts->gdn_anc[b][2] = (dep >= 1) ? char(s_anc[b][dep - 1]) : char(dep - 1);
    ts->ple_anc[b][0] = (dep >= 9) ? char(s_anc[b][dep - 9]) : char(dep - 9);
    ts->ple_anc[b][1] = (dep >= 6) ? char(s_anc[b][dep - 6]) : char(dep - 6);
    ts->ple_anc[b][2] = (dep >= 3) ? char(s_anc[b][dep - 3]) : char(dep - 3);

    a.q4_tok_ids[b] = tok;
    a.q4_at[2 * b] = req.pos0 + long(b);
    a.q4_at[2 * b + 1] = req.turn0 + long(dep);
    a.next_req->win_tok[b] = tok;
    a.next_req->parent[b] = par;
    a.stage_out->probs[b] = (b == 0) ? 1.0f : raw_prob[r];

    if (b == 0) {
        a.next_req->q_n[0] = 0;
    } else {
        const int qn = clamp(raw_q_n[r], 0, 16);
        a.next_req->q_n[b] = qn;
        for (int k = 0; k < qn; ++k) {
            a.next_req->q_ids[b][k] = raw_q_ids[r][k];
            a.next_req->q_p[b][k] = raw_q_p[r][k];
        }
    }
    if (a.q4_ple_ctx && req.ple_ngram > 0) {
        solo_stage_write_ple_ctx_row_tg(a.q4_ple_ctx, b, req.ple_ngram, req.ple_eos,
                                        s_dfs_tok, dep, s_anc[b], req.ple_hist_tail);
    }
}
template [[host_name("poly_a10_solo_t16_stage_next_residual_bf16")]]
kernel decltype(poly_a10_solo_t16_stage_next_residual_t<false>) poly_a10_solo_t16_stage_next_residual_t<false>;
template [[host_name("poly_a10_solo_t16_stage_next_residual_q4")]]
kernel decltype(poly_a10_solo_t16_stage_next_residual_t<true>) poly_a10_solo_t16_stage_next_residual_t<true>;

#endif  // !STRATA_SOLO_T16_GDN_COMMIT_V2
