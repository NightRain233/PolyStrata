// Pure Metal 3 (MSL 3.1) chunked WY-representation simdgroup_half8x8 GDN prefill scan (dim == 128, chunk = 64).
// Zero Metal 4 / MetalPerformancePrimitives dependencies and zero MSL bfloat keyword (compiles under MSL 3.1 + MathModeSafe).
// Stage 0 (poly_gdn_wy_m3_norm_pack / poly_gdn_wy_m3_conv4_norm_pack + poly_gdn_wy_m3_conv4_state_update):
//   fused [conv1d(k=4) + SiLU +] Q/K L2-norm + FP16 packing of Q, K, V with multi-slice row_offset support.
// Stage 1A (poly_gdn_wy_m3_gram): GQA-shared K@K^T and Q@K^T via 2x2 simdgroup_half8x8 (skips upper-right quadrant).
// Stage 1B (poly_gdn_wy_m3_prepare): 2-warp gate prefix sum, M_qk scaling, 4-way 16x16 FP32 lower-tri inversion,
//   32x32->64x64 simdgroup combine, and U = M_solve @ V, W = (M_solve * diag(pref)) @ K (<= 16 KiB TGSM).
// Stage 2 (poly_gdn_wy_m3_state_scan[_bf16]): VT=32 sequential recurrence (W@S and K^T@Dh_suf) with in-register
//   simdgroup_multiply diagonal decay, FP32 or BF16 RTNE state I/O (<= 16 KiB TGSM).
// Stage 3 (poly_gdn_wy_m3_out_fused): 16x128 parallel output O = pref*(Q@S_chunk) + M_qk@Delta + fused RMSNorm +
//   sigmoid/silu gate + coalesced float4/half4 store (<= 16 KiB TGSM).
#include <metal_stdlib>
using namespace metal;

struct GdnWyM3Args {
    // 0:qkv/proj, 1:alpha, 2:beta, 3:dt, 4:a_w, 5:state, 6:out, 7:z, 8:norm,
    // 9:qh, 10:kh, 11:vh, 12:wh, 13:uh_delta, 14:m_qk, 15:meta, 16:s_chunks,
    // 17:conv_state, 18:conv_w, 19:g_kk, 20:g_qk
    device void* p[21];
    int heads, keys, rows, num_chunks;
    float eps;
    int flags, z_stride, ab_stride;
    int x_stride, row_offset;
};
static_assert(sizeof(GdnWyM3Args) == 208, "GdnWyM3Args must be 208 bytes");

constant float kGdnHalfMax = 65504.0f;

// Stage 0 (post-conv): Grid {num_chunks, heads, 1}, Threads 256.
kernel void poly_gdn_wy_m3_norm_pack(constant GdnWyM3Args& a [[buffer(0)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     ushort tid [[thread_index_in_threadgroup]]) {
    const int c = int(tg.x);
    const int h = int(tg.y);
    const int r0 = c * 64;
    const int len = min(64, a.rows - r0);
    if (len <= 0) return;

    const ulong keys_d = ulong(a.keys) * 128ul;
    const ulong inner = ulong(a.heads) * 128ul;
    const ulong row_n = 2ul * keys_d + inner;

    device const float* qkv = static_cast<device const float*>(a.p[0]);
    device half* vh_out = static_cast<device half*>(a.p[11]) + (ulong(c) * ulong(a.heads) + ulong(h)) * 8192ul;
    const bool pack_qk = (h < a.keys);
    device half* qh_out = static_cast<device half*>(a.p[9]) + (ulong(c) * ulong(a.keys) + ulong(h)) * 8192ul;
    device half* kh_out = static_cast<device half*>(a.p[10]) + (ulong(c) * ulong(a.keys) + ulong(h)) * 8192ul;

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const float inv_sqrt_d = rsqrt(128.0f);

    for (int r = int(warp); r < 64; r += 8) {
        const ulong dst_off = ulong(r) * 128ul + ulong(lane * 4u);
        if (r < len) {
            device const float* xr = qkv + ulong(a.row_offset + r0 + r) * row_n;
            const float4 vv = *reinterpret_cast<device const float4*>(xr + 2ul * keys_d + ulong(h) * 128ul + lane * 4u);
            *reinterpret_cast<device half4*>(vh_out + dst_off) = half4(clamp(vv, float4(-kGdnHalfMax), float4(kGdnHalfMax)));
            if (pack_qk) {
                const float4 qv = *reinterpret_cast<device const float4*>(xr + ulong(h) * 128ul + lane * 4u);
                const float4 kv = *reinterpret_cast<device const float4*>(xr + keys_d + ulong(h) * 128ul + lane * 4u);
                const float qs = simd_sum(dot(qv, qv));
                const float ks = simd_sum(dot(kv, kv));
                const float qi = rsqrt(qs + a.eps) * inv_sqrt_d;
                const float ki = rsqrt(ks + a.eps);
                *reinterpret_cast<device half4*>(qh_out + dst_off) = half4(clamp(qv * qi, float4(-kGdnHalfMax), float4(kGdnHalfMax)));
                *reinterpret_cast<device half4*>(kh_out + dst_off) = half4(clamp(kv * ki, float4(-kGdnHalfMax), float4(kGdnHalfMax)));
            }
        } else {
            *reinterpret_cast<device half4*>(vh_out + dst_off) = half4(0.0h);
            if (pack_qk) {
                *reinterpret_cast<device half4*>(qh_out + dst_off) = half4(0.0h);
                *reinterpret_cast<device half4*>(kh_out + dst_off) = half4(0.0h);
            }
        }
    }
}

// Stage 0 (fused conv4 + SiLU + Q/K L2-norm + FP16 pack): Grid {num_chunks, heads + 2 * keys, 1}, Threads 32.
// Supports multi-slice execution via a.row_offset (un-offset proj in a.p[0]; halo reads proj[global_r0 - 3..-1] when global_r0 > 0).
kernel void poly_gdn_wy_m3_conv4_norm_pack(constant GdnWyM3Args& a [[buffer(0)]],
                                           uint2 tg [[threadgroup_position_in_grid]],
                                           ushort tid [[thread_index_in_threadgroup]]) {
    const int c = int(tg.x);
    const int local_r0 = c * 64;
    const int len = min(64, a.rows - local_r0);
    if (len <= 0) return;

    const int global_r0 = a.row_offset + local_r0;
    const int grp = int(tg.y);
    const int keys = a.keys;
    const int heads = a.heads;
    const int conv_dim = (2 * keys + heads) * 128;
    const ulong eff_x_stride = ulong(a.x_stride > 0 ? a.x_stride : conv_dim);

    int kind = 0;
    int h = 0;
    int base_ch = 0;
    device half* dst_out = nullptr;
    if (grp < keys) {
        kind = 0;
        h = grp;
        base_ch = h * 128;
        dst_out = static_cast<device half*>(a.p[9]) + (ulong(c) * ulong(keys) + ulong(h)) * 8192ul;
    } else if (grp < 2 * keys) {
        kind = 1;
        h = grp - keys;
        base_ch = (keys + h) * 128;
        dst_out = static_cast<device half*>(a.p[10]) + (ulong(c) * ulong(keys) + ulong(h)) * 8192ul;
    } else {
        kind = 2;
        h = grp - 2 * keys;
        base_ch = (2 * keys + h) * 128;
        dst_out = static_cast<device half*>(a.p[11]) + (ulong(c) * ulong(heads) + ulong(h)) * 8192ul;
    }

    const uint lane = uint(tid);
    const uint c0 = uint(base_ch) + lane * 4u;
    device const float* proj = static_cast<device const float*>(a.p[0]);
    device const float* conv_state = static_cast<device const float*>(a.p[17]);
    device const float* conv_w = static_cast<device const float*>(a.p[18]);

    // conv_w[ch * 4 + tap]: load 4 float4s for channels c0..c0+3 and transpose in registers.
    const float4 cw0 = *reinterpret_cast<device const float4*>(conv_w + ulong(c0 + 0u) * 4ul);
    const float4 cw1 = *reinterpret_cast<device const float4*>(conv_w + ulong(c0 + 1u) * 4ul);
    const float4 cw2 = *reinterpret_cast<device const float4*>(conv_w + ulong(c0 + 2u) * 4ul);
    const float4 cw3 = *reinterpret_cast<device const float4*>(conv_w + ulong(c0 + 3u) * 4ul);
    const float4 w0 = float4(cw0.x, cw1.x, cw2.x, cw3.x);
    const float4 w1 = float4(cw0.y, cw1.y, cw2.y, cw3.y);
    const float4 w2 = float4(cw0.z, cw1.z, cw2.z, cw3.z);
    const float4 w3 = float4(cw0.w, cw1.w, cw2.w, cw3.w);

    float4 s0, s1, s2;
    if (global_r0 == 0) {
        device const float* st0 = conv_state + ulong(c0) * 3ul;
        s0 = float4(st0[0], st0[3], st0[6], st0[9]);
        s1 = float4(st0[1], st0[4], st0[7], st0[10]);
        s2 = float4(st0[2], st0[5], st0[8], st0[11]);
    } else {
        s0 = *reinterpret_cast<device const float4*>(proj + ulong(global_r0 - 3) * eff_x_stride + ulong(c0));
        s1 = *reinterpret_cast<device const float4*>(proj + ulong(global_r0 - 2) * eff_x_stride + ulong(c0));
        s2 = *reinterpret_cast<device const float4*>(proj + ulong(global_r0 - 1) * eff_x_stride + ulong(c0));
    }

    const float inv_sqrt_d = rsqrt(128.0f);
    for (int r = 0; r < 64; ++r) {
        const ulong dst_off = ulong(r) * 128ul + ulong(lane * 4u);
        if (r < len) {
            const float4 s3 = *reinterpret_cast<device const float4*>(proj + ulong(global_r0 + r) * eff_x_stride + ulong(c0));
            float4 y = fma(s3, w3, fma(s2, w2, fma(s1, w1, s0 * w0)));
            y = y / (1.0f + exp(-y));
            s0 = s1;
            s1 = s2;
            s2 = s3;
            if (kind == 0) {
                const float ss = simd_sum(dot(y, y));
                y *= rsqrt(ss + a.eps) * inv_sqrt_d;
            } else if (kind == 1) {
                const float ss = simd_sum(dot(y, y));
                y *= rsqrt(ss + a.eps);
            }
            *reinterpret_cast<device half4*>(dst_out + dst_off) = half4(clamp(y, float4(-kGdnHalfMax), float4(kGdnHalfMax)));
        } else {
            *reinterpret_cast<device half4*>(dst_out + dst_off) = half4(0.0h);
        }
    }
}

// Race-free conv_state update dispatched ONCE after all slices complete (total rows >= 64 >= 3).
// Grid: {(conv_dim + 255) / 256, 1, 1}, Threads: 256.
kernel void poly_gdn_wy_m3_conv4_state_update(constant GdnWyM3Args& a [[buffer(0)]],
                                              uint ch [[thread_position_in_grid]]) {
    const uint conv_dim = uint(2 * a.keys + a.heads) * 128u;
    if (ch >= conv_dim) return;
    device const float* proj = static_cast<device const float*>(a.p[0]);
    device float* conv_state = static_cast<device float*>(a.p[17]);
    const ulong eff_x_stride = ulong(a.x_stride > 0 ? a.x_stride : int(conv_dim));
    const ulong base_r = ulong(a.rows - 3);
    device float* dst = conv_state + ulong(ch) * 3ul;
    dst[0] = proj[(base_r + 0ul) * eff_x_stride + ulong(ch)];
    dst[1] = proj[(base_r + 1ul) * eff_x_stride + ulong(ch)];
    dst[2] = proj[(base_r + 2ul) * eff_x_stride + ulong(ch)];
}

// Stage 1A: GQA-shared Gram matrices K@K^T (tg.z == 0 -> g_kk) and Q@K^T (tg.z == 1 -> g_qk).
// Grid: {num_chunks, keys, 2}, Threads: 128 (4 SGs, 2x2), 10,240 B TGSM <= 16 KiB.
// Skips sg_m == 0 && sg_n == 1 (strictly upper-right 32x32 quadrant, never read by lower-tri L or M_qk).
kernel void poly_gdn_wy_m3_gram(constant GdnWyM3Args& a [[buffer(0)]],
                                uint3 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TK = 32;
    constexpr int STRIDE = 40;  // 40 halfs = 80 B = 5 uint4s: 16B-aligned, bank-conflict-free transposed load
    constexpr int kSmemBytes = 2 * 64 * STRIDE * int(sizeof(half));  // 10,240 B
    static_assert(kSmemBytes == 10240 && kSmemBytes <= 16384, "poly_gdn_wy_m3_gram TGSM must stay <= 16 KiB");

    const int c = int(tg.x);
    const int hk = int(tg.y);
    const bool is_qk = (tg.z != 0u);
    if (c * 64 >= a.rows) return;

    const ulong qk_idx = ulong(c) * ulong(a.keys) + ulong(hk);
    device const half* src_a = static_cast<device const half*>(is_qk ? a.p[9] : a.p[10]) + qk_idx * 8192ul;
    device const half* src_b = static_cast<device const half*>(a.p[10]) + qk_idx * 8192ul;
    device half* dst = static_cast<device half*>(is_qk ? a.p[20] : a.p[19]) + qk_idx * 4096ul;

    threadgroup float4 smem[kSmemBytes / 16];
    threadgroup half* sa = reinterpret_cast<threadgroup half*>(smem);
    threadgroup half* sb = sa + 64 * STRIDE;

    const int sg_m = int(sg >> 1u);
    const int sg_n = int(sg & 1u);
    const bool active_sg = !(sg_m == 0 && sg_n == 1);

    simdgroup_float8x8 acc[4][4];
    if (active_sg) {
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
    }

    const int m_tid = int(tid >> 2u);   // 0..31
    const int u4_col = int(tid & 3u);   // 0..3 (32 halfs = 4 uint4s)
    device const uint4* a_u4 = reinterpret_cast<device const uint4*>(src_a) + ulong(m_tid) * 16ul + ulong(u4_col);
    device const uint4* b_u4 = reinterpret_cast<device const uint4*>(src_b) + ulong(m_tid) * 16ul + ulong(u4_col);
    threadgroup uint4* sa_u4 = reinterpret_cast<threadgroup uint4*>(sa) + m_tid * 5 + u4_col;
    threadgroup uint4* sb_u4 = reinterpret_cast<threadgroup uint4*>(sb) + m_tid * 5 + u4_col;

    for (int k0 = 0; k0 < 128; k0 += TK) {
        const ulong k_u4 = ulong(k0 >> 3);
        sa_u4[0] = a_u4[k_u4];
        sa_u4[32 * 5] = a_u4[32ul * 16ul + k_u4];
        if (is_qk) {
            sb_u4[0] = b_u4[k_u4];
            sb_u4[32 * 5] = b_u4[32ul * 16ul + k_u4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            threadgroup const half* b_tile = is_qk ? sb : sa;
            #pragma unroll
            for (int kk = 0; kk < TK; kk += 8) {
                simdgroup_half8x8 ma[4];
                simdgroup_half8x8 mb[4];
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    simdgroup_load(ma[im], sa + (sg_m * 32 + im * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
                }
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    simdgroup_load(mb[in], b_tile + (sg_n * 32 + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                }
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    #pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_sg) {
        // Stage 8x32 floats per active SG (4 * 256 * 4 = 4,096 B <= 10,240 B) and write coalesced half4.
        threadgroup float* sy = reinterpret_cast<threadgroup float*>(smem) + int(sg) * 256;
        const int sub_r = int(lane >> 3u);   // 0..3
        const int sub_c4 = int(lane & 7u);   // 0..7
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                simdgroup_store(acc[im][in], sy + in * 8, 32, ulong2(0, 0), false);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int base_r = 0; base_r < 8; base_r += 4) {
                const int dr = base_r + sub_r;
                const float4 fv = *reinterpret_cast<threadgroup const float4*>(sy + dr * 32 + sub_c4 * 4);
                const int out_r = sg_m * 32 + im * 8 + dr;
                const int out_c = sg_n * 32 + sub_c4 * 4;
                *reinterpret_cast<device half4*>(dst + ulong(out_r) * 64ul + ulong(out_c)) =
                    half4(clamp(fv, float4(-kGdnHalfMax), float4(kGdnHalfMax)));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Stage 1B: Gate prefix sum, M_qk scaling, 4-way 16x16 FP32 lower-tri inversion, 32x32->64x64 combine,
// and U = M_solve @ V, W = (M_solve * diag(pref)) @ K.
// Grid: {num_chunks, heads, 1}, Threads: 128 (4 SGs, 2x2), 15,620 B TGSM <= 16 KiB.
kernel void poly_gdn_wy_m3_prepare(constant GdnWyM3Args& a [[buffer(0)]],
                                   uint2 tg [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int kSmemFloat4 = 928;  // 14,848 B
    constexpr int kTotalTgBytes = kSmemFloat4 * 16 + (64 + 64 + 64 + 1) * 4;  // 15,620 B
    static_assert(kTotalTgBytes <= 16384, "poly_gdn_wy_m3_prepare TGSM must stay <= 16 KiB");

    threadgroup float4 smem[kSmemFloat4];
    threadgroup float g_cum[64];
    threadgroup float s_beta[64];
    threadgroup float s_pref[64];
    threadgroup float s_g0_tot;

    const int c = int(tg.x);
    const int h = int(tg.y);
    const int hk = h % a.keys;
    const int r0 = c * 64;
    const int len = min(64, a.rows - r0);
    if (len <= 0) return;

    device const float* alpha = static_cast<device const float*>(a.p[1]);
    device const float* beta = static_cast<device const float*>(a.p[2]);
    device const float* dt = static_cast<device const float*>(a.p[3]);
    device const float* a_w = static_cast<device const float*>(a.p[4]);
    const ulong qk_idx = ulong(c) * ulong(a.keys) + ulong(hk);
    device const half* kh_c = static_cast<device const half*>(a.p[10]) + qk_idx * 8192ul;
    device const half* g_kk_c = static_cast<device const half*>(a.p[19]) + qk_idx * 4096ul;
    device const half* g_qk_c = static_cast<device const half*>(a.p[20]) + qk_idx * 4096ul;
    const ulong ch = ulong(c) * ulong(a.heads) + ulong(h);
    device const half* vh_c = static_cast<device const half*>(a.p[11]) + ch * 8192ul;
    device half* wh_c = static_cast<device half*>(a.p[12]) + ch * 8192ul;
    device half* uh_c = static_cast<device half*>(a.p[13]) + ch * 8192ul;
    device half* mqk_c = static_cast<device half*>(a.p[14]) + ch * 4096ul;
    device float* meta_c = static_cast<device float*>(a.p[15]) + ch * 132ul;

    const ulong ab_str = ulong(a.ab_stride > 0 ? a.ab_stride : a.heads);

    // Phase 0: 2-warp parallel inclusive prefix sum for g_cum[0..len), write meta_c and scaled M_qk.
    float g_pref = 0.0f;
    if (tid < 64u) {
        const int r = int(tid);
        float g_val = 0.0f;
        if (r < len) {
            const ulong gi = ulong(r0 + r) * ab_str + ulong(h);
            const float g = alpha[gi] + dt[h];
            g_val = (g > 20.0f ? g : log(1.0f + exp(g))) * a_w[h];
            s_beta[r] = 1.0f / (1.0f + exp(-beta[gi]));
        } else {
            s_beta[r] = 0.0f;
        }
        g_pref = simd_prefix_inclusive_sum(g_val);
        if (tid == 31u) s_g0_tot = g_pref;
        if (tid < 32u) g_cum[r] = (r < len) ? g_pref : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 32u && tid < 64u) {
        const int r = int(tid);
        g_cum[r] = (r < len) ? (g_pref + s_g0_tot) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g_end = g_cum[len - 1];
    if (tid < 64u) {
        const int r = int(tid);
        const float pf = (r < len) ? exp(g_cum[r]) : 0.0f;
        s_pref[r] = pf;
        meta_c[r] = pf;
        meta_c[64 + r] = (r < len) ? exp(g_end - g_cum[r]) : 0.0f;
        if (tid == 0u) meta_c[128] = exp(g_end);
    }

    // Scale g_qk (lower triangle col <= r; upper-right quadrant never read) -> mqk_c directly.
    for (int idx4 = int(tid); idx4 < 1024; idx4 += 128) {
        const int r = idx4 >> 4;
        const int col0 = (idx4 & 15) * 4;
        if (r >= len || col0 > r) {
            *reinterpret_cast<device half4*>(mqk_c + idx4 * 4) = half4(0.0h);
        } else {
            const half4 raw = *reinterpret_cast<device const half4*>(g_qk_c + idx4 * 4);
            const float gr = g_cum[r];
            half4 mv = half4(0.0h);
            mv[0] = half(clamp(exp(gr - g_cum[col0 + 0]) * float(raw[0]), -kGdnHalfMax, kGdnHalfMax));
            if (col0 + 1 <= r) mv[1] = half(clamp(exp(gr - g_cum[col0 + 1]) * float(raw[1]), -kGdnHalfMax, kGdnHalfMax));
            if (col0 + 2 <= r) mv[2] = half(clamp(exp(gr - g_cum[col0 + 2]) * float(raw[2]), -kGdnHalfMax, kGdnHalfMax));
            if (col0 + 3 <= r) mv[3] = half(clamp(exp(gr - g_cum[col0 + 3]) * float(raw[3]), -kGdnHalfMax, kGdnHalfMax));
            *reinterpret_cast<device half4*>(mqk_c + idx4 * 4) = mv;
        }
    }

    // Phase 1: Build scaled strictly lower-triangular L blocks from g_kk into sWorkF[2048] and sB[32 * 40].
    // smem[0..511]   = sWorkF[2048] (FP32: D0..D3 [0..1023], L10 [1024..1279], L32 [1280..1535], T0/T1 [1536..2047])
    // smem[512..671] = sB[32 * 40]  (FP16: rows 32..63, cols 0..31, stride 40)
    threadgroup float* sWorkF = reinterpret_cast<threadgroup float*>(smem);
    threadgroup half* sB = reinterpret_cast<threadgroup half*>(smem + 512);

    const int r16_base = int(tid >> 4u);  // 0..7
    const int c16 = int(tid & 15u);       // 0..15

    #pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int r16 = r16_base + hr * 8;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int gr = q * 16 + r16;
            const int gc = q * 16 + c16;
            float lv = 0.0f;
            if (gr < len && c16 < r16) {
                lv = s_beta[gr] * exp(g_cum[gr] - g_cum[gc]) * float(g_kk_c[gr * 64 + gc]);
            }
            sWorkF[q * 256 + r16 * 16 + c16] = lv;
        }
        const int gr10 = 16 + r16;
        float lv10 = 0.0f;
        if (gr10 < len) {
            lv10 = s_beta[gr10] * exp(g_cum[gr10] - g_cum[c16]) * float(g_kk_c[gr10 * 64 + c16]);
        }
        sWorkF[1024 + r16 * 16 + c16] = lv10;

        const int gr32 = 48 + r16;
        const int gc32 = 32 + c16;
        float lv32 = 0.0f;
        if (gr32 < len) {
            lv32 = s_beta[gr32] * exp(g_cum[gr32] - g_cum[gc32]) * float(g_kk_c[gr32 * 64 + gc32]);
        }
        sWorkF[1280 + r16 * 16 + c16] = lv32;
    }
    for (int idx = int(tid); idx < 1024; idx += 128) {
        const int br = idx >> 5;
        const int bc = idx & 31;
        const int gr = 32 + br;
        float lv = 0.0f;
        if (gr < len) {
            lv = s_beta[gr] * exp(g_cum[gr] - g_cum[bc]) * float(g_kk_c[gr * 64 + bc]);
        }
        sB[br * 40 + bc] = half(clamp(lv, -kGdnHalfMax, kGdnHalfMax));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: 4-way parallel 16x16 FP32 unit lower-triangular inversion (64 threads, max depth 15).
    float inv[16];
    if (tid < 64u) {
        const int q = int(tid >> 4u);
        const int col = int(tid & 15u);
        const int base = q * 16;
        const int sub_len = clamp(len - base, 0, 16);
        for (int r = 0; r < 16; ++r) inv[r] = 0.0f;
        if (col < sub_len) {
            inv[col] = 1.0f;
            for (int r = col + 1; r < sub_len; ++r) {
                float s = 0.0f;
                const int row_off = q * 256 + r * 16;
                for (int k = col; k < r; ++k) {
                    s = fma(sWorkF[row_off + k], inv[k], s);
                }
                inv[r] = -s;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const int q = int(tid >> 4u);
        const int col = int(tid & 15u);
        for (int r = 0; r < 16; ++r) {
            sWorkF[q * 256 + r * 16 + col] = inv[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: 128-thread FP32 16x16 -> 32x32 block combine (2 rows per thread).
    #pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int r16 = r16_base + hr * 8;
        float t0 = 0.0f;
        if (16 + r16 < len) {
            const int row_off = 1024 + r16 * 16;
            for (int k = c16; k < 16; ++k) {
                t0 = fma(sWorkF[row_off + k], sWorkF[k * 16 + c16], t0);
            }
        }
        sWorkF[1536 + r16 * 16 + c16] = t0;

        float t1 = 0.0f;
        if (48 + r16 < len) {
            const int row_off = 1280 + r16 * 16;
            for (int k = c16; k < 16; ++k) {
                t1 = fma(sWorkF[row_off + k], sWorkF[512 + k * 16 + c16], t1);
            }
        }
        sWorkF[1792 + r16 * 16 + c16] = t1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Keep d0..d3, a10, c10 in registers across the barrier so smem[0..511] can be reused for sAinv/sCinv and sMsolve.
    float d0v[2], d1v[2], d2v[2], d3v[2], a10[2], c10[2];
    #pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int r16 = r16_base + hr * 8;
        float va = 0.0f;
        if (16 + r16 < len) {
            const int row_off = 256 + r16 * 16;
            for (int k = 0; k <= r16; ++k) {
                va = fma(sWorkF[row_off + k], sWorkF[1536 + k * 16 + c16], va);
            }
            va = -va;
        }
        float vc = 0.0f;
        if (48 + r16 < len) {
            const int row_off = 768 + r16 * 16;
            for (int k = 0; k <= r16; ++k) {
                vc = fma(sWorkF[row_off + k], sWorkF[1792 + k * 16 + c16], vc);
            }
            vc = -vc;
        }
        a10[hr] = va;
        c10[hr] = vc;
        d0v[hr] = sWorkF[0 * 256 + r16 * 16 + c16];
        d1v[hr] = sWorkF[1 * 256 + r16 * 16 + c16];
        d2v[hr] = sWorkF[2 * 256 + r16 * 16 + c16];
        d3v[hr] = sWorkF[3 * 256 + r16 * 16 + c16];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_m = int(sg >> 1u);
    const int sg_n = int(sg & 1u);

    // Phase 4: 32x32 -> 64x64 bottom-left combine via simdgroup_half8x8 (only when len > 32).
    // smem[0..159]   = sAinv[32 * 40] (half)
    // smem[160..319] = sCinv[32 * 40] (half)
    // smem[512..671] = sB[32 * 40]    (half)
    // smem[672..927] = sTmp32[32 * 32] (float) — disjoint from sMsolve[64 * 72] at smem[0..575]!
    threadgroup float* sTmp32 = reinterpret_cast<threadgroup float*>(smem + 672);
    if (len > 32) {
        threadgroup half* sAinv = reinterpret_cast<threadgroup half*>(smem);
        threadgroup half* sCinv = reinterpret_cast<threadgroup half*>(smem + 160);
        #pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int r16 = r16_base + hr * 8;
            sAinv[r16 * 40 + c16] = half(clamp(d0v[hr], -kGdnHalfMax, kGdnHalfMax));
            sAinv[r16 * 40 + (16 + c16)] = half(0.0h);
            sAinv[(16 + r16) * 40 + c16] = half(clamp(a10[hr], -kGdnHalfMax, kGdnHalfMax));
            sAinv[(16 + r16) * 40 + (16 + c16)] = half(clamp(d1v[hr], -kGdnHalfMax, kGdnHalfMax));

            sCinv[r16 * 40 + c16] = half(clamp(d2v[hr], -kGdnHalfMax, kGdnHalfMax));
            sCinv[r16 * 40 + (16 + c16)] = half(0.0h);
            sCinv[(16 + r16) * 40 + c16] = half(clamp(c10[hr], -kGdnHalfMax, kGdnHalfMax));
            sCinv[(16 + r16) * 40 + (16 + c16)] = half(clamp(d3v[hr], -kGdnHalfMax, kGdnHalfMax));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // BA = sB @ sAinv -> sTmp32 -> sB
        simdgroup_float8x8 c2[2][2];
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                c2[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 ma[2], mb[2];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                simdgroup_load(ma[im], sB + (sg_m * 16 + im * 8) * 40 + kk, 40, ulong2(0, 0), false);
            }
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                simdgroup_load(mb[in], sAinv + kk * 40 + (sg_n * 16 + in * 8), 40, ulong2(0, 0), false);
            }
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    simdgroup_multiply_accumulate(c2[im][in], ma[im], mb[in], c2[im][in]);
                }
            }
        }
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                simdgroup_store(c2[im][in], sTmp32 + (sg_m * 16 + im * 8) * 32 + (sg_n * 16 + in * 8), 32, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < 1024; idx += 128) {
            const int br = idx >> 5;
            const int bc = idx & 31;
            sB[br * 40 + bc] = half(clamp(sTmp32[idx], -kGdnHalfMax, kGdnHalfMax));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // BL = sCinv @ sB -> sTmp32
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                c2[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 ma[2], mb[2];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                simdgroup_load(ma[im], sCinv + (sg_m * 16 + im * 8) * 40 + kk, 40, ulong2(0, 0), false);
            }
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                simdgroup_load(mb[in], sB + kk * 40 + (sg_n * 16 + in * 8), 40, ulong2(0, 0), false);
            }
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    simdgroup_multiply_accumulate(c2[im][in], ma[im], mb[in], c2[im][in]);
                }
            }
        }
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                simdgroup_store(c2[im][in], sTmp32 + (sg_m * 16 + im * 8) * 32 + (sg_n * 16 + in * 8), 32, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Assemble sMsolve[64 * 72] at smem[0..575] (disjoint from sTmp32 at smem[672..927]).
    threadgroup half* sMsolve = reinterpret_cast<threadgroup half*>(smem);
    const float b0 = s_beta[c16];
    const float b1 = s_beta[16 + c16];
    const float b2 = s_beta[32 + c16];
    const float b3 = s_beta[48 + c16];
    #pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int r16 = r16_base + hr * 8;
        sMsolve[r16 * 72 + c16] = half(clamp(d0v[hr] * b0, -kGdnHalfMax, kGdnHalfMax));
        sMsolve[r16 * 72 + (16 + c16)] = half(0.0h);
        sMsolve[(16 + r16) * 72 + c16] = half(clamp(a10[hr] * b0, -kGdnHalfMax, kGdnHalfMax));
        sMsolve[(16 + r16) * 72 + (16 + c16)] = half(clamp(d1v[hr] * b1, -kGdnHalfMax, kGdnHalfMax));

        sMsolve[r16 * 72 + (32 + c16)] = half(0.0h);
        sMsolve[r16 * 72 + (48 + c16)] = half(0.0h);
        sMsolve[(16 + r16) * 72 + (32 + c16)] = half(0.0h);
        sMsolve[(16 + r16) * 72 + (48 + c16)] = half(0.0h);

        sMsolve[(32 + r16) * 72 + (32 + c16)] = half(clamp(d2v[hr] * b2, -kGdnHalfMax, kGdnHalfMax));
        sMsolve[(32 + r16) * 72 + (48 + c16)] = half(0.0h);
        sMsolve[(48 + r16) * 72 + (32 + c16)] = half(clamp(c10[hr] * b2, -kGdnHalfMax, kGdnHalfMax));
        sMsolve[(48 + r16) * 72 + (48 + c16)] = half(clamp(d3v[hr] * b3, -kGdnHalfMax, kGdnHalfMax));
    }
    for (int idx = int(tid); idx < 1024; idx += 128) {
        const int br = idx >> 5;
        const int bc = idx & 31;
        const int gr = 32 + br;
        const float v = (len > 32 && gr < len && bc < len) ? (-sTmp32[idx] * s_beta[bc]) : 0.0f;
        sMsolve[gr * 72 + bc] = half(clamp(v, -kGdnHalfMax, kGdnHalfMax));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 5: Compute U = sMsolve @ V -> uh_c (pass 0) and W = (sMsolve * diag(s_pref)) @ K -> wh_c (pass 1).
    // sMsolve[64 * 72] stays at smem[0..575]; sTile[32 * 72] (smem[576..863]) and sStage[4 * 256] (smem[576..831]) share tail.
    threadgroup half* sTile = reinterpret_cast<threadgroup half*>(smem + 576);
    threadgroup uint4* tile_u4 = reinterpret_cast<threadgroup uint4*>(sTile);
    threadgroup float* sy = reinterpret_cast<threadgroup float*>(smem + 576) + int(sg) * 256;
    const int t_row = int(tid >> 3u);    // 0..15
    const int t_u4 = int(tid & 7u);      // 0..7 (64 halfs = 8 uint4s)
    const int sub_r = int(lane >> 3u);   // 0..3
    const int sub_c4 = int(lane & 7u);   // 0..7

    for (int pass = 0; pass < 2; ++pass) {
        device const half* src_mat = (pass == 0) ? vh_c : kh_c;
        device half* out_mat = (pass == 0) ? uh_c : wh_c;

        for (int n_half = 0; n_half < 2; ++n_half) {
            const int n_off = n_half * 64;
            simdgroup_float8x8 acc[4][4];
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
            }

            for (int k0 = 0; k0 < 64; k0 += 32) {
                device const uint4* src_u4 = reinterpret_cast<device const uint4*>(src_mat) +
                                             ulong(k0 + t_row) * 16ul + ulong(n_half * 8 + t_u4);
                tile_u4[t_row * 9 + t_u4] = src_u4[0];
                tile_u4[(t_row + 16) * 9 + t_u4] = src_u4[16ul * 16ul];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (int kk = 0; kk < 32; kk += 8) {
                    simdgroup_half8x8 ma[4], mb[4];
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        simdgroup_load(ma[im], sMsolve + (sg_m * 32 + im * 8) * 72 + (k0 + kk), 72, ulong2(0, 0), false);
                    }
                    #pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        simdgroup_load(mb[in], sTile + kk * 72 + (sg_n * 32 + in * 8), 72, ulong2(0, 0), false);
                    }
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        #pragma unroll
                        for (int in = 0; in < 4; ++in) {
                            simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    simdgroup_store(acc[im][in], sy + in * 8, 32, ulong2(0, 0), false);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int base_r = 0; base_r < 8; base_r += 4) {
                    const int dr = base_r + sub_r;
                    const float4 fv = *reinterpret_cast<threadgroup const float4*>(sy + dr * 32 + sub_c4 * 4);
                    const int out_r = sg_m * 32 + im * 8 + dr;
                    const int out_c = n_off + sg_n * 32 + sub_c4 * 4;
                    *reinterpret_cast<device half4*>(out_mat + ulong(out_r) * 128ul + ulong(out_c)) =
                        half4(clamp(fv, float4(-kGdnHalfMax), float4(kGdnHalfMax)));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (pass == 0) {
            for (int idx = int(tid); idx < 4096; idx += 128) {
                const int r = idx >> 6;
                const int col = idx & 63;
                if (col <= r) {
                    sMsolve[r * 72 + col] = half(clamp(float(sMsolve[r * 72 + col]) * s_pref[col], -kGdnHalfMax, kGdnHalfMax));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#ifdef STRATA_GDN_BF16
inline ushort gdn_wy_m3_f32_to_bf16_rtne(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort(0x7FC0u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return ushort(u >> 16u);
}
#endif

// Stage 2: Minimal 2-matmul sequential state recurrence (W@S and K^T@Dh_suf), VT = 32.
// Grid: {heads * 4, 1, 1}, Threads: 256 (8 SGs), 15,872 B TGSM <= 16 KiB.
// Each SG owns 16x32 of S (cS[2][4] = 8 accs) and 8x32 of WS (cWS[4] = 4 accs) -> 12 live accs/SG.
template<bool STATE_BF16>
kernel void poly_gdn_wy_m3_state_scan_impl(constant GdnWyM3Args& a [[buffer(0)]],
                                           uint tg [[threadgroup_position_in_grid]],
                                           ushort tid [[thread_index_in_threadgroup]],
                                           ushort sg [[simdgroup_index_in_threadgroup]],
                                           ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int VT = 32;
    constexpr int kSmemFloat4 = 960;  // 15,360 B
    constexpr int kTotalTgBytes = kSmemFloat4 * 16 + (64 + 64) * 4;  // 15,872 B
    static_assert(kTotalTgBytes <= 16384, "poly_gdn_wy_m3_state_scan TGSM must stay <= 16 KiB");

    threadgroup float4 smem[kSmemFloat4];
    threadgroup float s_suf[64];
    threadgroup float sDiag[64];

    const uint c0 = tg * uint(VT);
    const int h = int(tg >> 2u);
    const int v_tile = int(tg & 3u);
    const int hk = h % a.keys;
    const int k_sg = int(sg) * 16;

    device float* state = static_cast<device float*>(a.p[5]);
    device const half* kh_all = static_cast<device const half*>(a.p[10]);
    device const half* wh_all = static_cast<device const half*>(a.p[12]);
    device half* uh_all = static_cast<device half*>(a.p[13]);
    device const float* meta_all = static_cast<device const float*>(a.p[15]);
    device half* schunk_all = static_cast<device half*>(a.p[16]);

    simdgroup_float8x8 cS[2][4];
    simdgroup_float8x8 cWS[4];

    // Load initial state[v, k] -> cS[k, v] in two 32x64 passes via sSt[32 * 68] at smem[0..543].
    threadgroup float* sSt = reinterpret_cast<threadgroup float*>(smem);
    for (int k_half = 0; k_half < 2; ++k_half) {
        for (int idx4 = int(tid); idx4 < 512; idx4 += 256) {
            const int v = idx4 >> 4;
            const int k4 = (idx4 & 15) * 4;
            const ulong off = ulong(c0 + uint(v)) * 128ul + ulong(k_half * 64 + k4);
            float4 fv;
#ifdef STRATA_GDN_BF16
            if constexpr (STATE_BF16) {
                const ushort4 bv = *reinterpret_cast<device const ushort4*>(reinterpret_cast<device const ushort*>(state) + off);
                fv = as_type<float4>(uint4(bv) << 16u);
            } else {
                fv = *reinterpret_cast<device const float4*>(state + off);
            }
#else
            fv = *reinterpret_cast<device const float4*>(state + off);
#endif
            *reinterpret_cast<threadgroup float4*>(sSt + v * 68 + k4) = fv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg >> 2u) == k_half) {
            const int k_sub = int(sg & 3u) * 16;
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int iv = 0; iv < 4; ++iv) {
                    simdgroup_load(cS[im][iv], sSt + (iv * 8) * 68 + (k_sub + im * 8), 68, ulong2(0, 0), true);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int sub_r = int(lane >> 3u);   // 0..3
    const int sub_c4 = int(lane & 7u);   // 0..7

    for (int c = 0; c < a.num_chunks; ++c) {
        const int r0 = c * 64;
        const int len = min(64, a.rows - r0);
        const ulong qk_base = (ulong(c) * ulong(a.keys) + ulong(hk)) * 8192ul;
        const ulong ch = ulong(c) * ulong(a.heads) + ulong(h);
        device const float* meta = meta_all + ch * 132ul;

        const float chunk_decay = meta[128];
        if (tid < 64u) {
            s_suf[tid] = meta[64 + tid];
            const uint dr = tid >> 3u;
            const uint dc = tid & 7u;
            sDiag[tid] = (dr == dc) ? chunk_decay : 0.0f;
        }

        // Step 1: Export cS -> Sh[128 * 40] (smem[0..639]) and schunk_all (coalesced half4)
        // using non-overlapping sExp[4 * 256] at smem[640..895] in two half_sg passes.
        threadgroup half* Sh = reinterpret_cast<threadgroup half*>(smem);
        device half* s_out = schunk_all + ch * 16384ul + ulong(v_tile * VT);
        for (int half_sg = 0; half_sg < 2; ++half_sg) {
            if (int(sg >> 2u) == half_sg) {
                threadgroup float* sy = reinterpret_cast<threadgroup float*>(smem + 640) + int(sg & 3u) * 256;
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    #pragma unroll
                    for (int iv = 0; iv < 4; ++iv) {
                        simdgroup_store(cS[im][iv], sy + iv * 8, 32, ulong2(0, 0), false);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (int base_r = 0; base_r < 8; base_r += 4) {
                        const int dr = base_r + sub_r;
                        const int k_row = k_sg + im * 8 + dr;
                        const float4 fv = *reinterpret_cast<threadgroup const float4*>(sy + dr * 32 + sub_c4 * 4);
                        const half4 hv = half4(clamp(fv, float4(-kGdnHalfMax), float4(kGdnHalfMax)));
                        *reinterpret_cast<threadgroup half4*>(Sh + k_row * 40 + sub_c4 * 4) = hv;
                        *reinterpret_cast<device half4*>(s_out + ulong(k_row) * 128ul + ulong(sub_c4 * 4)) = hv;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Step 2: Compute cWS = W[64, 128] @ Sh[128, 32] (sW[64 * 40] at smem[640..959]).
        #pragma unroll
        for (int iv = 0; iv < 4; ++iv) {
            cWS[iv] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        threadgroup half* sW = reinterpret_cast<threadgroup half*>(smem + 640);
        threadgroup uint4* sw_u4 = reinterpret_cast<threadgroup uint4*>(sW);
        const int w_row = int(tid >> 2u);  // 0..63
        const int w_u4 = int(tid & 3u);    // 0..3
        device const uint4* w_src = reinterpret_cast<device const uint4*>(wh_all + ch * 8192ul) +
                                    ulong(w_row) * 16ul + ulong(w_u4);

        for (int k0 = 0; k0 < 128; k0 += 32) {
            sw_u4[w_row * 5 + w_u4] = w_src[ulong(k0 >> 3)];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mw;
                simdgroup_load(mw, sW + (int(sg) * 8) * 40 + kk, 40, ulong2(0, 0), false);
                #pragma unroll
                for (int iv = 0; iv < 4; ++iv) {
                    simdgroup_half8x8 ms;
                    simdgroup_load(ms, Sh + (k0 + kk) * 40 + iv * 8, 40, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(cWS[iv], mw, ms, cWS[iv]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Step 3: Stage cWS -> sStage (smem[320..831]), compute Delta = U - cWS,
        // write Delta to u_c and Delta * s_suf[r] to sDh[64 * 40] (smem[0..319]).
        threadgroup float* sStage_sg = reinterpret_cast<threadgroup float*>(smem + 320) + int(sg) * 256;
        threadgroup half* sDh = reinterpret_cast<threadgroup half*>(smem);
        device half* u_c = uh_all + ch * 8192ul + ulong(v_tile * VT);

        #pragma unroll
        for (int iv = 0; iv < 4; ++iv) {
            simdgroup_store(cWS[iv], sStage_sg + iv * 8, 32, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int base_r = 0; base_r < 8; base_r += 4) {
            const int dr = base_r + sub_r;
            const int r = int(sg) * 8 + dr;
            half4 dh = half4(0.0h);
            half4 dh_suf = half4(0.0h);
            if (r < len) {
                const half4 uv = *reinterpret_cast<device const half4*>(u_c + ulong(r) * 128ul + ulong(sub_c4 * 4));
                const float4 wsv = *reinterpret_cast<threadgroup const float4*>(sStage_sg + dr * 32 + sub_c4 * 4);
                const float4 dv = clamp(float4(uv) - wsv, float4(-kGdnHalfMax), float4(kGdnHalfMax));
                dh = half4(dv);
                dh_suf = half4(clamp(float4(dh) * s_suf[r], float4(-kGdnHalfMax), float4(kGdnHalfMax)));
            }
            *reinterpret_cast<device half4*>(u_c + ulong(r) * 128ul + ulong(sub_c4 * 4)) = dh;
            *reinterpret_cast<threadgroup half4*>(sDh + r * 40 + sub_c4 * 4) = dh_suf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 4: Decay cS in registers via simdgroup_multiply with diag(chunk_decay).
        simdgroup_float8x8 m_dec;
        simdgroup_load(m_dec, sDiag, 8, ulong2(0, 0), false);
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int iv = 0; iv < 4; ++iv) {
                simdgroup_multiply(cS[im][iv], m_dec, cS[im][iv]);
            }
        }

        // Step 5: Update cS += K^T[128, 64] @ sDh[64, 32] (sK[32 * 136] at smem[320..863]).
        threadgroup half* sK = reinterpret_cast<threadgroup half*>(smem + 320);
        threadgroup uint4* sk_u4 = reinterpret_cast<threadgroup uint4*>(sK);
        const int k_row = int(tid >> 4u);  // 0..15
        const int k_u4 = int(tid & 15u);   // 0..15 (128 halfs = 16 uint4s)
        device const uint4* k_base_u4 = reinterpret_cast<device const uint4*>(kh_all + qk_base) +
                                        ulong(k_row) * 16ul + ulong(k_u4);

        for (int t0 = 0; t0 < 64; t0 += 32) {
            device const uint4* k_src = k_base_u4 + ulong(t0) * 16ul;
            sk_u4[k_row * 17 + k_u4] = k_src[0];
            sk_u4[(k_row + 16) * 17 + k_u4] = k_src[16ul * 16ul];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (int tt = 0; tt < 32; tt += 8) {
                simdgroup_half8x8 mk[2], md[4];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    simdgroup_load(mk[im], sK + tt * 136 + (k_sg + im * 8), 136, ulong2(0, 0), true);
                }
                #pragma unroll
                for (int iv = 0; iv < 4; ++iv) {
                    simdgroup_load(md[iv], sDh + (t0 + tt) * 40 + iv * 8, 40, ulong2(0, 0), false);
                }
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    #pragma unroll
                    for (int iv = 0; iv < 4; ++iv) {
                        simdgroup_multiply_accumulate(cS[im][iv], mk[im], md[iv], cS[im][iv]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Store final cS[k, v] -> state[v, k] (FP32 or BF16 RTNE) via sSt[32 * 68] at smem[0..543].
    for (int k_half = 0; k_half < 2; ++k_half) {
        if (int(sg >> 2u) == k_half) {
            const int k_sub = int(sg & 3u) * 16;
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int iv = 0; iv < 4; ++iv) {
                    simdgroup_store(cS[im][iv], sSt + (iv * 8) * 68 + (k_sub + im * 8), 68, ulong2(0, 0), true);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx4 = int(tid); idx4 < 512; idx4 += 256) {
            const int v = idx4 >> 4;
            const int k4 = (idx4 & 15) * 4;
            const float4 fv = *reinterpret_cast<threadgroup const float4*>(sSt + v * 68 + k4);
            const ulong off = ulong(c0 + uint(v)) * 128ul + ulong(k_half * 64 + k4);
#ifdef STRATA_GDN_BF16
            if constexpr (STATE_BF16) {
                const ushort4 bv = ushort4(gdn_wy_m3_f32_to_bf16_rtne(fv.x),
                                           gdn_wy_m3_f32_to_bf16_rtne(fv.y),
                                           gdn_wy_m3_f32_to_bf16_rtne(fv.z),
                                           gdn_wy_m3_f32_to_bf16_rtne(fv.w));
                *reinterpret_cast<device ushort4*>(reinterpret_cast<device ushort*>(state) + off) = bv;
            } else {
                *reinterpret_cast<device float4*>(state + off) = fv;
            }
#else
            *reinterpret_cast<device float4*>(state + off) = fv;
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#ifdef STRATA_GDN_BF16
template [[host_name("poly_gdn_wy_m3_state_scan_bf16")]]
kernel decltype(poly_gdn_wy_m3_state_scan_impl<true>) poly_gdn_wy_m3_state_scan_impl<true>;
#else
template [[host_name("poly_gdn_wy_m3_state_scan")]]
kernel decltype(poly_gdn_wy_m3_state_scan_impl<false>) poly_gdn_wy_m3_state_scan_impl<false>;
#endif

// Stage 3: 100% parallel output + fused RMSNorm + sigmoid/silu gate.
// Grid: {num_chunks * 4, heads, 1}, Threads: 128 (4 SGs), 16 rows x 128 cols, 10,304 B TGSM <= 16 KiB.
kernel void poly_gdn_wy_m3_out_fused(constant GdnWyM3Args& a [[buffer(0)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     ushort tid [[thread_index_in_threadgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kSmemFloat4 = 640;  // 10,240 B
    constexpr int kTotalTgBytes = kSmemFloat4 * 16 + 16 * 4;  // 10,304 B
    static_assert(kTotalTgBytes == 10304 && kTotalTgBytes <= 16384, "poly_gdn_wy_m3_out_fused TGSM must stay <= 16 KiB");

    threadgroup float4 smem[kSmemFloat4];
    threadgroup float s_pref[16];

    const int c = int(tg.x >> 2u);
    const int r_q = int(tg.x & 3u);
    const int h = int(tg.y);
    const int hk = h % a.keys;
    const int r0 = c * 64 + r_q * 16;
    const int len = min(16, a.rows - r0);
    if (len <= 0) return;

    const ulong qk_base = (ulong(c) * ulong(a.keys) + ulong(hk)) * 8192ul;
    const ulong ch = ulong(c) * ulong(a.heads) + ulong(h);
    const ulong inner = ulong(a.heads) * 128ul;

    device const half* qh_sub = static_cast<device const half*>(a.p[9]) + qk_base + ulong(r_q * 16) * 128ul;
    device const half* schunk = static_cast<device const half*>(a.p[16]) + ch * 16384ul;
    device const half* mqk_sub = static_cast<device const half*>(a.p[14]) + ch * 4096ul + ulong(r_q * 16) * 64ul;
    device const half* delta_c = static_cast<device const half*>(a.p[13]) + ch * 8192ul;
    device const float* meta = static_cast<device const float*>(a.p[15]) + ch * 132ul + ulong(r_q * 16);
    device const float* z_ptr = static_cast<device const float*>(a.p[7]);
    device const float* norm_ptr = static_cast<device const float*>(a.p[8]);

    if (tid < 16u) s_pref[tid] = meta[tid];

    // Step 1: O_qs = Q[16, 128] @ S_chunk[128, 128] into acc[2][4] (each SG owns 16x32).
    // sL[16 * 40] at smem[0..79], sR[32 * 136] at smem[80..623].
    threadgroup half* sL = reinterpret_cast<threadgroup half*>(smem);
    threadgroup half* sR = reinterpret_cast<threadgroup half*>(smem + 80);
    threadgroup uint4* sL_u4 = reinterpret_cast<threadgroup uint4*>(sL);
    threadgroup uint4* sR_u4 = reinterpret_cast<threadgroup uint4*>(sR);

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const int q_r = int(tid >> 2u);    // 0..15 (valid for tid < 64)
    const int q_u4 = int(tid & 3u);    // 0..3
    const int s_r = int(tid >> 4u);    // 0..7
    const int s_u4 = int(tid & 15u);   // 0..15
    device const uint4* qh_u4 = reinterpret_cast<device const uint4*>(qh_sub) + ulong(q_r) * 16ul + ulong(q_u4);
    device const uint4* schunk_u4 = reinterpret_cast<device const uint4*>(schunk) + ulong(s_r) * 16ul + ulong(s_u4);

    for (int k0 = 0; k0 < 128; k0 += 32) {
        if (tid < 64u) {
            sL_u4[q_r * 5 + q_u4] = qh_u4[ulong(k0 >> 3)];
        }
        device const uint4* s_src = schunk_u4 + ulong(k0) * 16ul;
        sR_u4[(s_r + 0) * 17 + s_u4] = s_src[0ul * 16ul];
        sR_u4[(s_r + 8) * 17 + s_u4] = s_src[8ul * 16ul];
        sR_u4[(s_r + 16) * 17 + s_u4] = s_src[16ul * 16ul];
        sR_u4[(s_r + 24) * 17 + s_u4] = s_src[24ul * 16ul];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mq[2], ms[4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                simdgroup_load(mq[im], sL + (im * 8) * 40 + kk, 40, ulong2(0, 0), false);
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                simdgroup_load(ms[in], sR + kk * 136 + (int(sg) * 32 + in * 8), 136, ulong2(0, 0), false);
            }
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], mq[im], ms[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 2: Scale O_qs row r by s_pref[r] in FP32 via sOut[16 * 128] (smem[0..511]), reload into acc.
    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(smem);
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            simdgroup_store(acc[im][in], sOut + (im * 8) * 128 + (int(sg) * 32 + in * 8), 128, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx4 = int(tid); idx4 < 512; idx4 += 128) {
        const int r = idx4 >> 5;
        smem[idx4] = smem[idx4] * s_pref[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            simdgroup_load(acc[im][in], sOut + (im * 8) * 128 + (int(sg) * 32 + in * 8), 128, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Accumulate acc += M_qk[16, 64] @ Delta[64, 128].
    device const uint4* mqk_u4 = reinterpret_cast<device const uint4*>(mqk_sub) + ulong(q_r) * 8ul + ulong(q_u4);
    device const uint4* delta_u4 = reinterpret_cast<device const uint4*>(delta_c) + ulong(s_r) * 16ul + ulong(s_u4);

    for (int t0 = 0; t0 < 64; t0 += 32) {
        if (tid < 64u) {
            sL_u4[q_r * 5 + q_u4] = mqk_u4[ulong(t0 >> 3)];
        }
        device const uint4* d_src = delta_u4 + ulong(t0) * 16ul;
        sR_u4[(s_r + 0) * 17 + s_u4] = d_src[0ul * 16ul];
        sR_u4[(s_r + 8) * 17 + s_u4] = d_src[8ul * 16ul];
        sR_u4[(s_r + 16) * 17 + s_u4] = d_src[16ul * 16ul];
        sR_u4[(s_r + 24) * 17 + s_u4] = d_src[24ul * 16ul];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mm[2], md[4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                simdgroup_load(mm[im], sL + (im * 8) * 40 + kk, 40, ulong2(0, 0), false);
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                simdgroup_load(md[in], sR + kk * 136 + (int(sg) * 32 + in * 8), 136, ulong2(0, 0), false);
            }
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], mm[im], md[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 4: Store final acc -> sOut[16 * 128], warp-parallel RMSNorm + gate + coalesced float4/half4 store.
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            simdgroup_store(acc[im][in], sOut + (im * 8) * 128 + (int(sg) * 32 + in * 8), 128, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const float4 nw = *reinterpret_cast<device const float4*>(norm_ptr + lane * 4u);
    const ulong head_off = ulong(h) * 128ul + ulong(lane * 4u);
    const ulong z_str = ulong(a.z_stride > 0 ? a.z_stride : int(inner));
    const bool use_sig = (a.flags & 1) != 0;
    const bool out_f16 = (a.flags & 2) != 0;

    for (int r = int(warp); r < len; r += 4) {
        const float4 ov = *reinterpret_cast<threadgroup const float4*>(sOut + r * 128 + lane * 4u);
        const float ss = simd_sum(dot(ov, ov));
        const float inv = rsqrt(ss * (1.0f / 128.0f) + a.eps);
        const ulong row_off = ulong(r0 + r) * inner + head_off;
        const ulong z_off = ulong(r0 + r) * z_str + head_off;
        const float4 zv = *reinterpret_cast<device const float4*>(z_ptr + z_off);
        const float4 g = use_sig ? (1.0f / (1.0f + exp(-zv))) : (zv / (1.0f + exp(-zv)));
        const float4 res = ov * (inv * nw * g);
        if (out_f16) {
            *reinterpret_cast<device half4*>(static_cast<device half*>(a.p[6]) + row_off) = half4(res);
        } else {
            *reinterpret_cast<device float4*>(static_cast<device float*>(a.p[6]) + row_off) = res;
        }
    }
}
