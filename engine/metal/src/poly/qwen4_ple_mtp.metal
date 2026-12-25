// metal/src/poly/qwen4_ple_mtp.metal - Zero-copy GPU PLE gather+dequant, GPU token_embd gather,
// GPU-chained MTP pick, and DFlash2 fused greedy accept + meta staging.
// Compiled after strata-quant-common.h (Metal mode) and dequant.metal.

struct PleMtpArgs {
    device void* p[8];
    ulong u64[4];
    int n[8];
    float f[2];
};

// ---- 1. GPU PLE N-gram Hash + Gather + Dequantize ----

inline ulong ple_compute_row(device const int* ctx, device const ulong* mult, device const ulong* off,
                             device const ulong* voc, int h, int per_gram) {
    const int ng = 2 + h / per_gram;
    ulong mixed = ulong(long(ctx[0])) * mult[0];
    for (int j = 1; j < ng; ++j) {
        mixed ^= ulong(long(ctx[j])) * mult[j];
    }
    return mixed % voc[h] + off[h];
}

template <typename Block, int QK, void Deq(device const Block*, short, thread float4x4&)>
kernel void q4_ple_gather_q(constant PleMtpArgs& a [[buffer(0)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_threadgroup]]) {
    const int h = int(tg.x);
    const int t = int(tg.y);
    const int ngram = a.n[0];
    const int per_gram = a.n[1];
    const int n_heads = a.n[2];
    const int head_dim = a.n[3];
    const ulong row_bytes = a.u64[0];
    const ulong table_rows = a.u64[1];

    device const int* ctx = static_cast<device const int*>(a.p[1]) + ulong(t) * ulong(ngram);
    device const ulong* mult = static_cast<device const ulong*>(a.p[2]);
    device const ulong* off = static_cast<device const ulong*>(a.p[3]);
    device const ulong* voc = static_cast<device const ulong*>(a.p[4]);
    device float* dst = static_cast<device float*>(a.p[5]) +
                        (ulong(t) * ulong(n_heads) + ulong(h)) * ulong(head_dim);

    const ulong row = ple_compute_row(ctx, mult, off, voc, h, per_gram);
    if (row >= table_rows) {
        for (int col = int(lane) * 16; col < head_dim; col += 512) {
            for (int j = 0; j < 16; ++j) dst[col + j] = 0.0f;
        }
        return;
    }

    device const Block* w = reinterpret_cast<device const Block*>(
        static_cast<device const uchar*>(a.p[0]) + row * row_bytes);
    for (int col = int(lane) * 16; col < head_dim; col += 512) {
        float4x4 d;
        Deq(w + col / QK, short((col % QK) / 16), d);
        for (int j = 0; j < 16; ++j) dst[col + j] = d[j >> 2][j & 3];
    }
}

#define PLE_Q(name, QK)                                                                                        \
    template [[host_name("q4_ple_gather_" #name)]] kernel decltype(                                            \
        q4_ple_gather_q<block_##name, QK, dequantize_##name<float4x4>>)                                        \
        q4_ple_gather_q<block_##name, QK, dequantize_##name<float4x4>>;

PLE_Q(q4_0, 32) PLE_Q(q4_1, 32) PLE_Q(q5_0, 32) PLE_Q(q5_1, 32) PLE_Q(q8_0, 32) PLE_Q(q2_0, 64)
PLE_Q(iq4_nl, 32) PLE_Q(iq4_xs, 256) PLE_Q(iq2_xxs, 256) PLE_Q(iq2_xs, 256) PLE_Q(iq3_xxs, 256)
PLE_Q(iq1_s, 256) PLE_Q(iq3_s, 256) PLE_Q(iq2_s, 256) PLE_Q(iq1_m, 256) PLE_Q(mxfp4, 32) PLE_Q(nvfp4, 64)
PLE_Q(q2_K, 256) PLE_Q(q3_K, 256) PLE_Q(q4_K, 256) PLE_Q(q5_K, 256) PLE_Q(q6_K, 256)

kernel void q4_ple_gather_f32(constant PleMtpArgs& a [[buffer(0)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
    const int h = int(tg.x), t = int(tg.y);
    const int ngram = a.n[0], per_gram = a.n[1], n_heads = a.n[2], head_dim = a.n[3];
    const ulong row_bytes = a.u64[0], table_rows = a.u64[1];
    device const int* ctx = static_cast<device const int*>(a.p[1]) + ulong(t) * ulong(ngram);
    const ulong row = ple_compute_row(ctx, static_cast<device const ulong*>(a.p[2]),
                                      static_cast<device const ulong*>(a.p[3]),
                                      static_cast<device const ulong*>(a.p[4]), h, per_gram);
    device float* dst = static_cast<device float*>(a.p[5]) +
                        (ulong(t) * ulong(n_heads) + ulong(h)) * ulong(head_dim);
    if (row >= table_rows) {
        for (int col = int(lane); col < head_dim; col += 32) dst[col] = 0.0f;
        return;
    }
    device const float* src = reinterpret_cast<device const float*>(
        static_cast<device const uchar*>(a.p[0]) + row * row_bytes);
    for (int col = int(lane); col < head_dim; col += 32) dst[col] = src[col];
}

kernel void q4_ple_gather_f16(constant PleMtpArgs& a [[buffer(0)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
    const int h = int(tg.x), t = int(tg.y);
    const int ngram = a.n[0], per_gram = a.n[1], n_heads = a.n[2], head_dim = a.n[3];
    const ulong row_bytes = a.u64[0], table_rows = a.u64[1];
    device const int* ctx = static_cast<device const int*>(a.p[1]) + ulong(t) * ulong(ngram);
    const ulong row = ple_compute_row(ctx, static_cast<device const ulong*>(a.p[2]),
                                      static_cast<device const ulong*>(a.p[3]),
                                      static_cast<device const ulong*>(a.p[4]), h, per_gram);
    device float* dst = static_cast<device float*>(a.p[5]) +
                        (ulong(t) * ulong(n_heads) + ulong(h)) * ulong(head_dim);
    if (row >= table_rows) {
        for (int col = int(lane); col < head_dim; col += 32) dst[col] = 0.0f;
        return;
    }
    device const half* src = reinterpret_cast<device const half*>(
        static_cast<device const uchar*>(a.p[0]) + row * row_bytes);
    for (int col = int(lane); col < head_dim; col += 32) dst[col] = float(src[col]);
}

kernel void q4_ple_gather_bf16(constant PleMtpArgs& a [[buffer(0)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]]) {
    const int h = int(tg.x), t = int(tg.y);
    const int ngram = a.n[0], per_gram = a.n[1], n_heads = a.n[2], head_dim = a.n[3];
    const ulong row_bytes = a.u64[0], table_rows = a.u64[1];
    device const int* ctx = static_cast<device const int*>(a.p[1]) + ulong(t) * ulong(ngram);
    const ulong row = ple_compute_row(ctx, static_cast<device const ulong*>(a.p[2]),
                                      static_cast<device const ulong*>(a.p[3]),
                                      static_cast<device const ulong*>(a.p[4]), h, per_gram);
    device float* dst = static_cast<device float*>(a.p[5]) +
                        (ulong(t) * ulong(n_heads) + ulong(h)) * ulong(head_dim);
    if (row >= table_rows) {
        for (int col = int(lane); col < head_dim; col += 32) dst[col] = 0.0f;
        return;
    }
    device const ushort* src = reinterpret_cast<device const ushort*>(
        static_cast<device const uchar*>(a.p[0]) + row * row_bytes);
    for (int col = int(lane); col < head_dim; col += 32) dst[col] = as_type<float>(uint(src[col]) << 16);
}

// ---- 2. GPU token_embd Gather + Dequantize + Scale + Multi-Stream Broadcast ----

template <typename Block, int QK, void Deq(device const Block*, short, thread float4x4&)>
kernel void q4_embed_gather_q(constant PleMtpArgs& a [[buffer(0)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
    const int n_embd = a.n[0];
    const int streams = a.n[1];
    const ulong row_bytes = a.u64[0];
    const ulong n_vocab = a.u64[1];
    const float scale = a.f[0];
    const uint col = (tg.x * 32u + lane) * 16u;
    if (col >= uint(n_embd)) return;

    const int row = int(tg.y);
    const int tok = static_cast<device const int*>(a.p[1])[row];
    device float* out_base = static_cast<device float*>(a.p[2]) +
                             ulong(row) * ulong(streams) * ulong(n_embd);

    if (tok < 0 || ulong(tok) >= n_vocab) {
        for (int c = 0; c < streams; ++c) {
            device float* dst = out_base + ulong(c) * ulong(n_embd) + col;
            for (int j = 0; j < 16; ++j) dst[j] = 0.0f;
        }
        return;
    }

    device const Block* w = reinterpret_cast<device const Block*>(
        static_cast<device const uchar*>(a.p[0]) + ulong(tok) * row_bytes);
    float4x4 d;
    Deq(w + col / uint(QK), short((col % uint(QK)) / 16u), d);
    for (int c = 0; c < streams; ++c) {
        device float* dst = out_base + ulong(c) * ulong(n_embd) + col;
        for (int j = 0; j < 16; ++j) {
            const float v = d[j >> 2][j & 3];
            dst[j] = (scale == 1.0f) ? v : (v * scale);
        }
    }
}

#define EMB_Q(name, QK)                                                                                        \
    template [[host_name("q4_embed_gather_" #name)]] kernel decltype(                                          \
        q4_embed_gather_q<block_##name, QK, dequantize_##name<float4x4>>)                                      \
        q4_embed_gather_q<block_##name, QK, dequantize_##name<float4x4>>;

EMB_Q(q4_0, 32) EMB_Q(q4_1, 32) EMB_Q(q5_0, 32) EMB_Q(q5_1, 32) EMB_Q(q8_0, 32) EMB_Q(q2_0, 64)
EMB_Q(iq4_nl, 32) EMB_Q(iq4_xs, 256) EMB_Q(iq2_xxs, 256) EMB_Q(iq2_xs, 256) EMB_Q(iq3_xxs, 256)
EMB_Q(iq1_s, 256) EMB_Q(iq3_s, 256) EMB_Q(iq2_s, 256) EMB_Q(iq1_m, 256) EMB_Q(mxfp4, 32) EMB_Q(nvfp4, 64)
EMB_Q(q2_K, 256) EMB_Q(q3_K, 256) EMB_Q(q4_K, 256) EMB_Q(q5_K, 256) EMB_Q(q6_K, 256)

kernel void q4_embed_gather_f32(constant PleMtpArgs& a [[buffer(0)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    const int n_embd = a.n[0], streams = a.n[1];
    const ulong row_bytes = a.u64[0], n_vocab = a.u64[1];
    const float scale = a.f[0];
    const uint col = tg.x * 256u + tid;
    if (col >= uint(n_embd)) return;
    const int row = int(tg.y);
    const int tok = static_cast<device const int*>(a.p[1])[row];
    device float* out_base = static_cast<device float*>(a.p[2]) +
                             ulong(row) * ulong(streams) * ulong(n_embd);
    float v = 0.0f;
    if (tok >= 0 && ulong(tok) < n_vocab) {
        v = reinterpret_cast<device const float*>(
            static_cast<device const uchar*>(a.p[0]) + ulong(tok) * row_bytes)[col];
        if (scale != 1.0f) v *= scale;
    }
    for (int c = 0; c < streams; ++c) out_base[ulong(c) * ulong(n_embd) + col] = v;
}

kernel void q4_embed_gather_f16(constant PleMtpArgs& a [[buffer(0)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    const int n_embd = a.n[0], streams = a.n[1];
    const ulong row_bytes = a.u64[0], n_vocab = a.u64[1];
    const float scale = a.f[0];
    const uint col = tg.x * 256u + tid;
    if (col >= uint(n_embd)) return;
    const int row = int(tg.y);
    const int tok = static_cast<device const int*>(a.p[1])[row];
    device float* out_base = static_cast<device float*>(a.p[2]) +
                             ulong(row) * ulong(streams) * ulong(n_embd);
    float v = 0.0f;
    if (tok >= 0 && ulong(tok) < n_vocab) {
        v = float(reinterpret_cast<device const half*>(
            static_cast<device const uchar*>(a.p[0]) + ulong(tok) * row_bytes)[col]);
        if (scale != 1.0f) v *= scale;
    }
    for (int c = 0; c < streams; ++c) out_base[ulong(c) * ulong(n_embd) + col] = v;
}

kernel void q4_embed_gather_bf16(constant PleMtpArgs& a [[buffer(0)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const int n_embd = a.n[0], streams = a.n[1];
    const ulong row_bytes = a.u64[0], n_vocab = a.u64[1];
    const float scale = a.f[0];
    const uint col = tg.x * 256u + tid;
    if (col >= uint(n_embd)) return;
    const int row = int(tg.y);
    const int tok = static_cast<device const int*>(a.p[1])[row];
    device float* out_base = static_cast<device float*>(a.p[2]) +
                             ulong(row) * ulong(streams) * ulong(n_embd);
    float v = 0.0f;
    if (tok >= 0 && ulong(tok) < n_vocab) {
        const ushort raw = reinterpret_cast<device const ushort*>(
            static_cast<device const uchar*>(a.p[0]) + ulong(tok) * row_bytes)[col];
        v = as_type<float>(uint(raw) << 16);
        if (scale != 1.0f) v *= scale;
    }
    for (int c = 0; c < streams; ++c) out_base[ulong(c) * ulong(n_embd) + col] = v;
}

// ---- 3. GPU-Chained MTP Pick (exact poly_likeliest semantics) ----

kernel void q4_mtp_pick(constant PleMtpArgs& a [[buffer(0)]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint nt [[threads_per_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[32], ts[32];
    threadgroup int ta[32];
    device const float* x = static_cast<device const float*>(a.p[0]);
    device const int* vmap = static_cast<device const int*>(a.p[1]);
    device int* tok_next = static_cast<device int*>(a.p[2]);
    device float* blk_out = static_cast<device float*>(a.p[3]);
    const int nv = a.n[0];
    const uint groups = (nt + 31u) / 32u;

    float m = -INFINITY;
    for (int i = int(tid); i < nv; i += int(nt)) m = fmax(m, x[i]);
    m = simd_max(m);
    if (!lane) tm[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = tm[0];
    for (uint g = 1u; g < groups; ++g) m = fmax(m, tm[g]);

    float sum = 0.0f;
    int at = nv;
    for (int i = int(tid); i < nv; i += int(nt)) {
        const float v = x[i];
        if (v == m) at = min(at, i);
        if (v - m > -20.0f) sum += exp(v - m);
    }
    sum = simd_sum(sum);
    at = simd_min(at);
    if (!lane) {
        ts[sg] = sum;
        ta[sg] = at;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid) return;

    sum = 0.0f;
    at = nv;
    for (uint g = 0u; g < groups; ++g) {
        sum += ts[g];
        at = min(at, ta[g]);
    }
    const int idx = at < nv ? at : 0;
    const int tok = vmap ? vmap[idx] : idx;
    const float prob = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;
    if (tok_next) tok_next[0] = tok;
    if (blk_out) {
        reinterpret_cast<device int*>(blk_out)[0] = tok;
        blk_out[1] = prob;
    }
}

// ---- 4. GPU Greedy Window Accept + DFlash2 Meta Staging ----

kernel void q4_df2_eval_accept(constant PleMtpArgs& a [[buffer(0)]],
                               uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0u) return;
    device const int* picks_raw = static_cast<device const int*>(a.p[0]);  // Likeliest: {int32 token, float prob}
    device const int* win_tok = static_cast<device const int*>(a.p[1]);
    device int* meta = static_cast<device int*>(a.p[2]);
    device int* acc_out = static_cast<device int*>(a.p[3]);

    const int t = a.n[0];
    const int pos0 = a.n[1];
    const int epoch = a.n[2];
    const int mask_tok = a.n[3];

    int right = 0;
    while (right < t - 1 && picks_raw[right * 2] == win_tok[right + 1]) {
        ++right;
    }
    const int n_acc = right + 1;
    const int next_s = pos0 + n_acc;
    const int anchor = picks_raw[right * 2];

    for (int i = 0; i < 8; ++i) meta[i] = (i < n_acc) ? (pos0 + i) : -1;
    for (int i = 0; i < 8; ++i) meta[8 + i] = next_s + i;
    meta[16] = anchor;
    meta[17] = next_s;
    meta[18] = epoch;
    meta[19] = 0;
    meta[20] = 0;
    meta[21] = 0;
    meta[22] = 0;
    meta[23] = 0;
    meta[24] = anchor;
    for (int i = 1; i < 8; ++i) meta[24 + i] = mask_tok;
    if (acc_out) {
        acc_out[0] = right;
        acc_out[1] = anchor;
    }
}

// ---- 5. GPU Tree16 Greedy Window Accept + DFlash2 Meta Staging + Commit Descriptor ----

struct alignas(16) PleMetalPolyTreeSpec16 {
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
static_assert(sizeof(PleMetalPolyTreeSpec16) == 448, "PleMetalPolyTreeSpec16 size mismatch");

struct Tree16AcceptArgs {
    device const void* d_picks;
    device const void* d_win_tok;
    device const void* d_tree16;
    device void* d_meta_out;
    device void* d_acc_out;
    long pos0;
    int t;
    int epoch;
    int mask_tok;
    int n_stop;
    int stop_toks[8];
};
static_assert(sizeof(Tree16AcceptArgs) == 96, "Tree16AcceptArgs size mismatch");

kernel void q4_df2_eval_accept_tree16(constant Tree16AcceptArgs& a [[buffer(0)]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0u) return;
    device const int* picks_raw = static_cast<device const int*>(a.d_picks);
    device const int* win_tok = static_cast<device const int*>(a.d_win_tok);
    device const PleMetalPolyTreeSpec16* tree = static_cast<device const PleMetalPolyTreeSpec16*>(a.d_tree16);
    device int* meta = static_cast<device int*>(a.d_meta_out);
    device int* acc_out = static_cast<device int*>(a.d_acc_out);

    const int t = a.t;
    const int n_stop = a.n_stop;
    const long pos0 = a.pos0;
    const int epoch = a.epoch;
    const int mask_tok = a.mask_tok;

    int path[8];
    path[0] = 0;
    int cur = 0;
    int n_acc = 1;
    int picked = picks_raw[0];  // Likeliest[0].token
    while (n_acc < 8) {
        bool is_stop = false;
        for (int s = 0; s < n_stop; ++s) {
            if (picked == a.stop_toks[s]) {
                is_stop = true;
                break;
            }
        }
        if (is_stop) break;
        int matched = -1;
        for (int bi = cur + 1; bi < t; ++bi) {
            if (int(tree->parent[bi]) == cur && win_tok[bi] == picked) {
                matched = bi;
                break;
            }
        }
        if (matched < 0) break;
        path[n_acc] = matched;
        ++n_acc;
        cur = matched;
        picked = picks_raw[cur * 2];
    }

    int need_compact = 0;
    ulong path_lo = 0ul;
    const ulong path_hi = 0ul;
    for (int i = 0; i < n_acc; ++i) {
        if (i > 0 && path[i] != i) need_compact = 1;
        path_lo |= ulong(uint(path[i]) & 0xFFu) << uint(i * 8);
    }

    const int right = n_acc - 1;
    const int next_s = int(pos0 + long(n_acc));

    if (acc_out) {
        acc_out[0] = right;
        acc_out[1] = picked;
        acc_out[2] = n_acc;
        acc_out[3] = need_compact;
        acc_out[4] = int(uint(path_lo & 0xFFFFFFFFul));
        acc_out[5] = int(uint(path_lo >> 32u));
        acc_out[6] = int(uint(path_hi & 0xFFFFFFFFul));
        acc_out[7] = int(uint(path_hi >> 32u));
        for (int i = 8; i < 16; ++i) acc_out[i] = 0;
    }

    if (meta) {
        for (int i = 0; i < 8; ++i) meta[i] = (i < n_acc) ? int(pos0 + long(i)) : -1;
        for (int i = 0; i < 8; ++i) meta[8 + i] = next_s + i;
        meta[16] = picked;
        meta[17] = next_s;
        meta[18] = epoch;
        meta[19] = 0;
        meta[20] = 0;
        meta[21] = 0;
        meta[22] = 0;
        meta[23] = 0;
        meta[24] = picked;
        for (int i = 1; i < 8; ++i) meta[24 + i] = mask_tok;
    }
}
