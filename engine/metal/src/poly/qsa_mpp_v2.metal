// metal/src/poly/qsa_mpp_v2.metal - Metal 4 MPP direct device FP16 matmul2d QSA indexer (Part 3A):
//   q4_qsa_pack_f32_h128, q4_qsa_pack_idx_q_gen, q4_qsa_score_mpp_h4, q4_qsa_score_mpp_gen.
// Lazily compiled ONLY when enabled on Apple10 (or forced via STRATA_METAL_QSA_MPP_FORCE=1).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr float kHalfMax = 65504.0f;

struct QsaMppArgs {
    device void* p[4];
    long pos;
    int n[9];
    int pad;
};

// Pack FP32 [n_valid_rows, 128] -> FP16 [n_pad_rows, 128], clamping to [-kHalfMax, kHalfMax]
// and strictly zero-padding rows [n_valid_rows, n_pad_rows). Never reads src >= n_valid_rows.
// Grid: {ceil(n_pad_rows / 8), 1, 1}, Threads: 256 (8 warps = 8 rows/TG, 32 float4/row).
// TGSM: 0 B.
kernel void q4_qsa_pack_f32_h128(constant QsaMppArgs& a [[buffer(0)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const int n_valid = a.n[0];
    const int n_pad = a.n[1];
    const int row = int(group * 8u + (tid >> 5u));
    if (row >= n_pad) return;

    const uint col4 = (tid & 31u) * 4u;
    device const float* src = static_cast<device const float*>(a.p[0]);
    device half* dst = static_cast<device half*>(a.p[1]);

    half4 v = half4(0.0h);
    if (row < n_valid) {
        const float4 x = *reinterpret_cast<device const float4*>(src + ulong(row) * 128ul + ulong(col4));
        v = half4(clamp(x, float4(-kHalfMax), float4(kHalfMax)));
    }
    *reinterpret_cast<device half4*>(dst + ulong(row) * 128ul + ulong(col4)) = v;
}

// Pack & transpose FP32 [strip_rows, idx_heads, 128] -> head-major FP16 [idx_heads, strip_rows_pad, 128],
// clamping to [-kHalfMax, kHalfMax] and strictly zero-padding t >= strip_rows.
// Grid: {ceil(strip_rows_pad / 8), idx_heads, 1}, Threads: 256.
// TGSM: 0 B.
kernel void q4_qsa_pack_idx_q_gen(constant QsaMppArgs& a [[buffer(0)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    const int strip_rows = a.n[0];
    const int strip_rows_pad = a.n[1];
    const int idx_heads = a.n[2];

    const int t = int(group.x * 8u + (tid >> 5u));
    const int h = int(group.y);
    if (t >= strip_rows_pad || h >= idx_heads) return;

    const uint col4 = (tid & 31u) * 4u;
    device const float* src = static_cast<device const float*>(a.p[0]);
    device half* dst = static_cast<device half*>(a.p[1]);

    half4 v = half4(0.0h);
    if (t < strip_rows) {
        const float4 x = *reinterpret_cast<device const float4*>(
            src + (ulong(t) * ulong(idx_heads) + ulong(h)) * 128ul + ulong(col4));
        v = half4(clamp(x, float4(-kHalfMax), float4(kHalfMax)));
    }
    *reinterpret_cast<device half4*>(
        dst + (ulong(h) * ulong(strip_rows_pad) + ulong(t)) * 128ul + ulong(col4)) = v;
}

// TGSM layout for Part 3A: EXACTLY 16,384 B (16 KB -> 2 concurrent TGs/core), 16B aligned.
union QsaScoreTg {
    float  sO[64 * 64];     // 16,384 B
    float4 align_dummy[1];
};

// Direct device FP16 matmul2d QSA indexer for idx_heads == 4, idx_dim == 128.
// MT = 16 tokens x 4 heads = 64 rows per 64x64 tile.
// Grid: {ceil(max_blocks / 64), ceil(strip_rows / 16), 1}, Threads: 128 (4 SGs).
// TGSM: 16,384 B.
kernel void q4_qsa_score_mpp_h4(constant QsaMppArgs& a [[buffer(0)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup QsaScoreTg tg;

    const int score_stride = a.n[0];
    const int max_blocks = a.n[1];
    const int idx_block = a.n[4];
    const int strip_rows = a.n[5];
    const int strip_rows_pad = a.n[6];
    const int valid_blocks_pad = a.n[7];

    const int b0 = int(group.x) * 64;
    const int t0 = int(group.y) * 16;
    if (b0 >= max_blocks || t0 >= strip_rows) return;

    device float* score = static_cast<device float*>(a.p[2]);
    const int t_last = min(t0 + 16, strip_rows) - 1;
    const long nv_max = (a.pos + long(t_last) + 1l) / long(idx_block);

    // Causal early-out FIRST (also handles valid_blocks == 0 without ever touching qh/kh).
    if (long(b0) >= nv_max) {
        for (uint idx = tid; idx < 16u * 64u; idx += 128u) {
            const int tt = int(idx >> 6u);
            const int j = int(idx & 63u);
            const int t = t0 + tt;
            const int b = b0 + j;
            if (t < strip_rows && b < max_blocks) {
                score[ulong(t) * ulong(score_stride) + ulong(b)] = -INFINITY;
            }
        }
        return;
    }

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(
        static_cast<device half*>(a.p[0]), dextents<int32_t, 2>(128, strip_rows_pad * 4));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(
        static_cast<device half*>(a.p[1]), dextents<int32_t, 2>(128, valid_blocks_pad));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(
        tg.sO, dextents<int32_t, 2>(64, 64));

    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mQ = tQ.slice(0, t0 * 4);
    auto mK = tK.slice(0, b0);
    op.run(mQ, mK, tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_sqrt_d = rsqrt(128.0f);
    const long nv_min = (a.pos + long(t0) + 1l) / long(idx_block);
    if (long(b0 + 64) <= nv_min) {
        // Interior causal tile (all 16x64 entries strictly valid): float4 TGSM loads + coalesced stores, 0 divisions.
        const uint row_g = tid >> 4u;
        const uint col4 = (tid & 15u) * 4u;
        const int b = b0 + int(col4);
        const bool vec4_dst = (a.n[8] != 0) && (b + 4 <= max_blocks);
#pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint tt = row_g + pass * 8u;
            const int t = t0 + int(tt);
            if (t < strip_rows && b < max_blocks) {
                const uint base = tt * 256u + col4;
                const float4 h0 = max(*reinterpret_cast<threadgroup const float4*>(tg.sO + base + 0u),   float4(0.0f));
                const float4 h1 = max(*reinterpret_cast<threadgroup const float4*>(tg.sO + base + 64u),  float4(0.0f));
                const float4 h2 = max(*reinterpret_cast<threadgroup const float4*>(tg.sO + base + 128u), float4(0.0f));
                const float4 h3 = max(*reinterpret_cast<threadgroup const float4*>(tg.sO + base + 192u), float4(0.0f));
                const float4 out4 = (h0 + h1 + h2 + h3) * inv_sqrt_d;
                device float* dst = score + ulong(t) * ulong(score_stride) + ulong(b);
                if (vec4_dst) {
                    *reinterpret_cast<device float4*>(dst) = out4;
                } else {
                    for (int k = 0; k < 4; ++k) {
                        if (b + k < max_blocks) dst[k] = out4[k];
                    }
                }
            }
        }
    } else {
        for (uint idx = tid; idx < 16u * 64u; idx += 128u) {
            const int tt = int(idx >> 6u);
            const int j = int(idx & 63u);
            const int t = t0 + tt;
            const int b = b0 + j;
            if (t < strip_rows && b < max_blocks) {
                const long nv = (a.pos >= 0l && idx_block == 4)
                                    ? ((a.pos + long(t) + 1l) >> 2l)
                                    : ((a.pos + long(t) + 1l) / long(idx_block));
                if (long(b) >= nv) {
                    score[ulong(t) * ulong(score_stride) + ulong(b)] = -INFINITY;
                } else {
                    const uint base = uint(tt) * 256u + uint(j);
                    const float tot = max(tg.sO[base + 0u], 0.0f)
                                    + max(tg.sO[base + 64u], 0.0f)
                                    + max(tg.sO[base + 128u], 0.0f)
                                    + max(tg.sO[base + 192u], 0.0f);
                    score[ulong(t) * ulong(score_stride) + ulong(b)] = tot * inv_sqrt_d;
                }
            }
        }
    }
}

// Direct device FP16 matmul2d QSA indexer for general idx_heads in 1..16, idx_dim == 128.
// Reads head-major pre-packed qh[idx_heads, strip_rows_pad, 128] and kh[valid_blocks_pad, 128].
// Grid: {ceil(max_blocks / 64), ceil(strip_rows / 64), 1}, Threads: 128 (4 SGs).
// TGSM: 16,384 B.
kernel void q4_qsa_score_mpp_gen(constant QsaMppArgs& a [[buffer(0)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup QsaScoreTg tg;

    const int score_stride = a.n[0];
    const int max_blocks = a.n[1];
    const int idx_heads = a.n[2];
    const int idx_block = a.n[4];
    const int strip_rows = a.n[5];
    const int strip_rows_pad = a.n[6];
    const int valid_blocks_pad = a.n[7];

    const int b0 = int(group.x) * 64;
    const int t0 = int(group.y) * 64;
    if (b0 >= max_blocks || t0 >= strip_rows) return;

    device float* score = static_cast<device float*>(a.p[2]);
    const int t_last = min(t0 + 64, strip_rows) - 1;
    const long nv_max = (a.pos + long(t_last) + 1l) / long(idx_block);

    if (long(b0) >= nv_max) {
        for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
            const int tt = int(idx >> 6u);
            const int j = int(idx & 63u);
            const int t = t0 + tt;
            const int b = b0 + j;
            if (t < strip_rows && b < max_blocks) {
                score[ulong(t) * ulong(score_stride) + ulong(b)] = -INFINITY;
            }
        }
        return;
    }

    device half* qh_base = static_cast<device half*>(a.p[0]);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(
        static_cast<device half*>(a.p[1]), dextents<int32_t, 2>(128, valid_blocks_pad));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(
        tg.sO, dextents<int32_t, 2>(64, 64));

    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mK = tK.slice(0, b0);

    float acc[32];
#pragma clang loop unroll(full)
    for (int k = 0; k < 32; ++k) acc[k] = 0.0f;

    for (int h = 0; h < idx_heads; ++h) {
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tQh(
            qh_base + ulong(h) * ulong(strip_rows_pad) * 128ul,
            dextents<int32_t, 2>(128, strip_rows_pad));
        auto mQ = tQh.slice(0, t0);
        op.run(mQ, mK, tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (int k = 0; k < 32; ++k) {
            acc[k] += max(tg.sO[uint(k) * 128u + tid], 0.0f);
        }
        if (h + 1 < idx_heads) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float inv_sqrt_d = rsqrt(128.0f);
    const long nv_min = (a.pos + long(t0) + 1l) / long(idx_block);
    const bool all_valid = (long(b0 + 64) <= nv_min);
#pragma clang loop unroll(full)
    for (int k = 0; k < 32; ++k) {
        const uint idx = uint(k) * 128u + tid;
        const int tt = int(idx >> 6u);
        const int j = int(idx & 63u);
        const int t = t0 + tt;
        const int b = b0 + j;
        if (t < strip_rows && b < max_blocks) {
            const bool masked = !all_valid &&
                (long(b) >= ((a.pos >= 0l && idx_block == 4)
                                 ? ((a.pos + long(t) + 1l) >> 2l)
                                 : ((a.pos + long(t) + 1l) / long(idx_block))));
            score[ulong(t) * ulong(score_stride) + ulong(b)] = masked ? -INFINITY : (acc[k] * inv_sqrt_d);
        }
    }
}
