// metal/src/poly/gdn_decode_a10.metal - Apple10 2-dispatch coalesced float4 fused GDN+Conv decode.
// Supports C=1 (rows=1..4) and C=2..32 multi-sequence decode (rows_per_seq=1..4), optional rollback
// snapshots, modulo/interleave key-head mapping, SiLU/sigmoid output gate, and direct Q8_1 emission.
#include <metal_stdlib>
using namespace metal;

struct GdnDecA10Args {
    device const float* proj;                 // [total_rows, conv_dim]
    device const float* conv_w;               // [conv_dim, 4]
    device float* qkv;                        // [total_rows, conv_dim]
    device float* alpha;                      // [total_rows, v_heads]
    device float* beta;                       // [total_rows, v_heads]
    device const float* dt;                   // [v_heads]
    device const float* a_vec;                // [v_heads]
    device const float* z;                    // [total_rows, d_inner]
    device const float* o_norm;               // [128]
    coherent(device) device float* gated_io;  // [total_rows, d_inner]
    device uchar* q8_out;                     // [total_rows, (d_inner / 32) * 36] (optional)
    device atomic_uint* head_done;            // [128 * 32] cacheline-padded counters (P=8 only)
    device float* past[32];                   // [conv_dim, 3] per seq
    device float* snap_past[32];              // optional rollback snapshot base for past
    device float* state[32];                  // [v_heads, 128, 128] per seq
    device float* snap_state[32];             // optional rollback snapshot base for state
    int first[32];
    int rows[32];
    uint snap_bits[32];
    ulong snap_stride;                        // snapshot slot stride in floats
    int v_heads;
    int k_heads;
    int total_rows;
    int n_seqs;
    int conv_dim;
    int map_repeat;
    int sigmoid_gate;
    float eps;
};
static_assert(sizeof(GdnDecA10Args) == 1544, "GdnDecA10Args size mismatch");
static_assert(sizeof(GdnDecA10Args) < 4096, "GdnDecA10Args exceeds Metal setBytes limit");

constant float kGdnDecHalfMax = 65504.0f;

inline float gdn_dec_q8_1_finite(float v) {
    return abs(v) > kGdnDecHalfMax ? copysign(kGdnDecHalfMax, v) : v;
}

// Bit-exact match to q8_put in qwen4.metal / native_quantize_q8_1.
inline void gdn_dec_q8_put(device uchar* row_q, int elem_idx, float xi) {
    const float amax = simd_max(abs(xi));
    float sum = xi;
    for (uint k = 16u; k > 0u; k >>= 1u) sum += simd_shuffle_xor(sum, k);
    const float d = gdn_dec_q8_1_finite(amax / 127.0f);
    char q = 0;
    if (amax != 0.0f && d != 0.0f) {
        const float rq = round(xi / d);
        q = char(clamp(rq, -127.0f, 127.0f));
    }
    device uchar* blk = row_q + ulong(elem_idx >> 5) * 36ul;
    reinterpret_cast<device char*>(blk + 4)[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) {
        reinterpret_cast<device half*>(blk)[0] = half(d);
        reinterpret_cast<device half*>(blk)[1] = half(gdn_dec_q8_1_finite(sum));
    }
}

// Dispatch 1: Fused Conv4+SiLU + past update/snap + Q/K L2-norm + alpha/beta gates across n_seqs.
// Grid: {2 * k_heads + v_heads, n_seqs, 1}, Threads: 128 (4 SGs x 32 lanes).
kernel void poly_gdn_dec_a10_conv_norm_gates(constant GdnDecA10Args& a [[buffer(0)]],
                                             uint2 tg [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint sg [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_part[8];
    const int head_blk = int(tg.x);
    const int si = int(tg.y);
    const int c = head_blk * 128 + int(tid);
    const int f = a.first[si];
    const int m = a.rows[si];
    const ulong conv_dim = ulong(a.conv_dim);

    device const float* w = a.conv_w + ulong(c) * 4ul;
    const float w0 = w[0];
    const float w1 = w[1];
    const float w2 = w[2];
    const float w3 = w[3];

    device float* p = a.past[si] + ulong(c) * 3ul;
    float s0 = p[0];
    float s1 = p[1];
    float s2 = p[2];

    const uint sb = a.snap_bits[si];
    device float* snap_base = a.snap_past[si];
    const bool is_qk = (head_blk < 2 * a.k_heads);
    const bool is_q = (head_blk < a.k_heads);
    const int vh = head_blk - 2 * a.k_heads;

    for (int r = 0; r < m; ++r) {
        const ulong row = ulong(f + r);
        const float v = a.proj[row * conv_dim + ulong(c)];
        float y = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        y = y / (1.0f + exp(-y));

        s0 = s1;
        s1 = s2;
        s2 = v;

        if (snap_base != nullptr && r < 32 && (((sb >> uint(r)) & 1u) != 0u)) {
            const ulong slot = ulong(popcount(sb & ((1u << uint(r)) - 1u)));
            device float* dst = snap_base + slot * a.snap_stride + ulong(c) * 3ul;
            dst[0] = s0;
            dst[1] = s1;
            dst[2] = s2;
        }

        if (is_qk) {
            threadgroup float* part = s_part + ((r & 1) << 2);
            const float sq = simd_sum(y * y);
            if (lane == 0u) part[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float ss = part[0] + part[1] + part[2] + part[3];
            float inv = rsqrt(ss + a.eps);
            if (is_q) inv *= rsqrt(128.0f);
            y *= inv;
        }

        a.qkv[row * conv_dim + ulong(c)] = y;

        if (!is_qk && tid == 0u) {
            const ulong ab_off = row * ulong(a.v_heads) + ulong(vh);
            const float g = a.alpha[ab_off] + a.dt[vh];
            a.alpha[ab_off] = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a.a_vec[vh]);
            a.beta[ab_off] = 1.0f / (1.0f + exp(-a.beta[ab_off]));
        }
    }

    p[0] = s0;
    p[1] = s1;
    p[2] = s2;
}

// Dispatch 2A (low concurrency, n_seqs * v_heads < 128): P=8 split-column coalesced float4 state
// recurrence + coherent last-TG RMSNorm * o_norm * gate(z) -> FP32 gated_io or Q8_1 q8_out.
// Grid: {v_heads * 8, n_seqs, 1}, Threads: 128 (4 SGs x 32 lanes).
template <bool QUANT_Q8>
kernel void poly_gdn_dec_a10_state_out_p8_t(constant GdnDecA10Args& a [[buffer(0)]],
                                            uint2 tg [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_part[8];
    threadgroup uint s_is_last;

    const int h = int(tg.x) / 8;
    const int p = int(tg.x) - h * 8;
    const int si = int(tg.y);
    const int hk = a.map_repeat ? (h / (a.v_heads / a.k_heads)) : (h % a.k_heads);
    const int j_sg0 = p * 16 + int(sg) * 4;
    const int f = a.first[si];
    const int m = a.rows[si];
    const ulong conv_dim = ulong(a.conv_dim);
    const ulong d_inner = ulong(a.v_heads) * 128ul;

    device float* st_base = a.state[si];
    device float* snap_base = a.snap_state[si];
    const uint sb = a.snap_bits[si];

    float4 st[4];
#pragma clang loop unroll(full)
    for (int col = 0; col < 4; ++col) {
        const ulong row_off = (ulong(h) * 128ul + ulong(j_sg0 + col)) * 128ul;
        st[col] = reinterpret_cast<device const float4*>(st_base + row_off)[lane];
    }

    for (int r = 0; r < m; ++r) {
        const ulong row = ulong(f + r);
        device const float* x = a.qkv + row * conv_dim;
        const float4 q4 = reinterpret_cast<device const float4*>(x + ulong(hk) * 128ul)[lane];
        const float4 k4 = reinterpret_cast<device const float4*>(x + ulong(a.k_heads + hk) * 128ul)[lane];
        const float decay = a.alpha[row * ulong(a.v_heads) + ulong(h)];
        const float beta_v = a.beta[row * ulong(a.v_heads) + ulong(h)];
        const float4 v4 = *reinterpret_cast<device const float4*>(
            x + ulong(2 * a.k_heads + h) * 128ul + ulong(j_sg0));
        const float vv[4] = {v4.x, v4.y, v4.z, v4.w};

        const bool save = (snap_base != nullptr) && (r < 32) && (((sb >> uint(r)) & 1u) != 0u);
        const ulong snap_slot = save ? ulong(popcount(sb & ((1u << uint(r)) - 1u))) : 0ul;
        const ulong snap_off0 = save ? (snap_slot * a.snap_stride) : 0ul;

#pragma clang loop unroll(full)
        for (int col = 0; col < 4; ++col) {
            const float sk = simd_sum(dot(st[col] * decay, k4));
            const float delta = (vv[col] - sk) * beta_v;
            st[col] = fma(float4(decay), st[col], k4 * delta);
            const float o = simd_sum(dot(st[col], q4));
            if (lane == 0u) {
                a.gated_io[row * d_inner + ulong(h) * 128ul + ulong(j_sg0 + col)] = o;
            }
            if (save) {
                const ulong row_off = (ulong(h) * 128ul + ulong(j_sg0 + col)) * 128ul;
                reinterpret_cast<device float4*>(snap_base + snap_off0 + row_off)[lane] = st[col];
            }
        }
    }

#pragma clang loop unroll(full)
    for (int col = 0; col < 4; ++col) {
        const ulong row_off = (ulong(h) * 128ul + ulong(j_sg0 + col)) * 128ul;
        reinterpret_cast<device float4*>(st_base + row_off)[lane] = st[col];
    }

    // Lock-free last-TG-per-(si, h) coherent epilogue (128B cacheline padded counter).
    const uint hd_slot = (uint(si) * uint(a.v_heads) + uint(h)) * 32u;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        s_is_last = (atomic_fetch_add_explicit(&a.head_done[hd_slot], 1u, memory_order_relaxed) == 7u)
                    ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    const float o_w = a.o_norm[tid];
    const ulong q8_row_bytes = (d_inner >> 5) * 36ul;
    for (int r = 0; r < m; ++r) {
        const ulong row = ulong(f + r);
        const ulong out_idx = row * d_inner + ulong(h) * 128ul + ulong(tid);
        const float o = a.gated_io[out_idx];
        threadgroup float* part = s_part + ((r & 1) << 2);
        const float sq = simd_sum(o * o);
        if (lane == 0u) part[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float os = part[0] + part[1] + part[2] + part[3];
        const float inv = rsqrt(os / 128.0f + a.eps);
        const float zv = a.z[out_idx];
        const float gate = a.sigmoid_gate ? (1.0f / (1.0f + exp(-zv))) : (zv / (1.0f + exp(-zv)));
        const float y = o * (inv * o_w * gate);
        if constexpr (QUANT_Q8) {
            gdn_dec_q8_put(a.q8_out + row * q8_row_bytes, h * 128 + int(tid), y);
        } else {
            a.gated_io[out_idx] = y;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_store_explicit(&a.head_done[hd_slot], 0u, memory_order_relaxed);
    }
}

// Dispatch 2B (high concurrency, n_seqs * v_heads >= 128): P=1 zero-atomic, zero-fence coalesced
// float4 state recurrence staging o in 2 KiB TGSM s_o[4][128] -> RMSNorm * o_norm * gate(z).
// Grid: {v_heads, n_seqs, 1}, Threads: 128 (4 SGs x 32 lanes).
template <bool QUANT_Q8>
kernel void poly_gdn_dec_a10_state_out_p1_t(constant GdnDecA10Args& a [[buffer(0)]],
                                            uint2 tg [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_o[4][128];  // 2,048 B (m <= 4 rows)
    threadgroup float s_part[8];

    const int h = int(tg.x);
    const int si = int(tg.y);
    const int hk = a.map_repeat ? (h / (a.v_heads / a.k_heads)) : (h % a.k_heads);
    const int f = a.first[si];
    const int m = a.rows[si];
    const ulong conv_dim = ulong(a.conv_dim);
    const ulong d_inner = ulong(a.v_heads) * 128ul;

    device float* st_base = a.state[si];
    device float* snap_base = a.snap_state[si];
    const uint sb = a.snap_bits[si];

    for (int blk = 0; blk < 8; ++blk) {
        const int j_sg0 = blk * 16 + int(sg) * 4;
        float4 st[4];
#pragma clang loop unroll(full)
        for (int col = 0; col < 4; ++col) {
            const ulong row_off = (ulong(h) * 128ul + ulong(j_sg0 + col)) * 128ul;
            st[col] = reinterpret_cast<device const float4*>(st_base + row_off)[lane];
        }

        for (int r = 0; r < m; ++r) {
            const ulong row = ulong(f + r);
            device const float* x = a.qkv + row * conv_dim;
            const float4 q4 = reinterpret_cast<device const float4*>(x + ulong(hk) * 128ul)[lane];
            const float4 k4 = reinterpret_cast<device const float4*>(x + ulong(a.k_heads + hk) * 128ul)[lane];
            const float decay = a.alpha[row * ulong(a.v_heads) + ulong(h)];
            const float beta_v = a.beta[row * ulong(a.v_heads) + ulong(h)];
            const float4 v4 = *reinterpret_cast<device const float4*>(
                x + ulong(2 * a.k_heads + h) * 128ul + ulong(j_sg0));
            const float vv[4] = {v4.x, v4.y, v4.z, v4.w};

            const bool save = (snap_base != nullptr) && (r < 32) && (((sb >> uint(r)) & 1u) != 0u);
            const ulong snap_slot = save ? ulong(popcount(sb & ((1u << uint(r)) - 1u))) : 0ul;
            const ulong snap_off0 = save ? (snap_slot * a.snap_stride) : 0ul;

#pragma clang loop unroll(full)
            for (int col = 0; col < 4; ++col) {
                const float sk = simd_sum(dot(st[col] * decay, k4));
                const float delta = (vv[col] - sk) * beta_v;
                st[col] = fma(float4(decay), st[col], k4 * delta);
                const float o = simd_sum(dot(st[col], q4));
                if (lane == 0u) {
                    s_o[r][j_sg0 + col] = o;
                }
                if (save) {
                    const ulong row_off = (ulong(h) * 128ul + ulong(j_sg0 + col)) * 128ul;
                    reinterpret_cast<device float4*>(snap_base + snap_off0 + row_off)[lane] = st[col];
                }
            }
        }

#pragma clang loop unroll(full)
        for (int col = 0; col < 4; ++col) {
            const ulong row_off = (ulong(h) * 128ul + ulong(j_sg0 + col)) * 128ul;
            reinterpret_cast<device float4*>(st_base + row_off)[lane] = st[col];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float o_w = a.o_norm[tid];
    const ulong q8_row_bytes = (d_inner >> 5) * 36ul;
    for (int r = 0; r < m; ++r) {
        const ulong row = ulong(f + r);
        const float o = s_o[r][tid];
        threadgroup float* part = s_part + ((r & 1) << 2);
        const float sq = simd_sum(o * o);
        if (lane == 0u) part[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float os = part[0] + part[1] + part[2] + part[3];
        const float inv = rsqrt(os / 128.0f + a.eps);
        const ulong out_idx = row * d_inner + ulong(h) * 128ul + ulong(tid);
        const float zv = a.z[out_idx];
        const float gate = a.sigmoid_gate ? (1.0f / (1.0f + exp(-zv))) : (zv / (1.0f + exp(-zv)));
        const float y = o * (inv * o_w * gate);
        if constexpr (QUANT_Q8) {
            gdn_dec_q8_put(a.q8_out + row * q8_row_bytes, h * 128 + int(tid), y);
        } else {
            a.gated_io[out_idx] = y;
        }
    }
}

template [[host_name("poly_gdn_dec_a10_state_out_p8_f32")]] kernel decltype(poly_gdn_dec_a10_state_out_p8_t<false>) poly_gdn_dec_a10_state_out_p8_t<false>;
template [[host_name("poly_gdn_dec_a10_state_out_p8_q8")]]  kernel decltype(poly_gdn_dec_a10_state_out_p8_t<true>)  poly_gdn_dec_a10_state_out_p8_t<true>;
template [[host_name("poly_gdn_dec_a10_state_out_p1_f32")]] kernel decltype(poly_gdn_dec_a10_state_out_p1_t<false>) poly_gdn_dec_a10_state_out_p1_t<false>;
template [[host_name("poly_gdn_dec_a10_state_out_p1_q8")]]  kernel decltype(poly_gdn_dec_a10_state_out_p1_t<true>)  poly_gdn_dec_a10_state_out_p1_t<true>;
