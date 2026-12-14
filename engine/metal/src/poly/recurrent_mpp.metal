// Apple10 Metal 4 tensor-core (MPP matmul2d) chunked GDN prefill (GC = 64, D = 128).
// Kept in a separate MSL file from recurrent.metal so macOS 15 / Apple7-9 never compile
// <MetalPerformancePrimitives/MetalPerformancePrimitives.h>.
//
// Three kernels execute per strip of up to 1024 rows (512 on <=24 GB Macs, configurable via STRATA_METAL_GDN_MPP_STRIP):
//   1. poly_gdn_cprep_qk_64   (grid: keys x nc, 128 thr, 0 B TGSM)
//      Optionally fuses Q/K L2 norm (flags & 1, cancelling rsqrt(128)*sqrt(128) cleanly in registers),
//      packs Q*sqrt(128) and K into FP16 [64, 128], and computes FP32 KK = K K^T, QK = Q K^T.
//   2. poly_gdn_cprep_wu_64   (grid: heads x nc, 128 thr, 16384 B TGSM)
//      Builds cumulative log-decay lg, strictly lower-triangular A, lower-triangular Mh,
//      inverts T = (I + A)^-1 in FP32 via 16x16 -> 32x32 -> 64x64 block inversion, and computes
//      Wh = T * (diag(beta * exp(lg)) K / w_scale) and Uh = T * (diag(beta) V / u_scale) with matmul2d.
//   3. poly_gdn_cstate_mpp_64 (grid: heads * 4, 128 thr, 12304 B TGSM)
//      Carries the [128, 32] state tile in FP32 cooperative registers across chunks, computing
//      Delta = U - W S, Y = Q S, X = M Delta, out = (exp(lg) Y + X) / sqrt(128), and
//      S = exp(lgl) S + K^T Delta' using dynamic power-of-2 FP16 scaling and non-accumulating
//      matmul2d + fma (ABI-safe, M4/M5 safe, max 2-3 live cooperative tensors, 5-6 barriers/chunk).
//
// State layout matches recurrent.metal: state[(h * 128 + j) * 128 + i] holds S[i, j]
// where i is key dim and j is value dim.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int kGdnDim = 128;
constant constexpr int kGdnGC = 64;
constant constexpr float kSqrt128 = 11.313708498984761f;
constant constexpr float kInvSqrt128 = 0.08838834764831845f;

struct GdnMppArgs {
    device void* p[14]; // 0:qkv, 1:alpha, 2:beta, 3:state, 4:out,
                        // 5:Qh, 6:Kh, 7:KK, 8:QK, 9:Uh, 10:Wh, 11:Mh, 12:lgo, 13:uscale
    int heads, keys, strip_rows, row_off;
    int nc, flags;      // flags bit 0: fuse Q/K L2 norm in poly_gdn_cprep_qk_64 (skip standalone poly_gdn_norm)
    float eps;
    int pad2;
};

// Power-of-2 scale via IEEE-754 exponent bits: keeps FP16 operands in [32, 64)
// without mantissa rounding error or transcendental log2/exp2 calls.
inline void pow2_scale(float mx, thread float& sc, thread float& inv_sc) {
    if (mx > 256.0f || (mx > 0.0f && mx < 1e-2f)) {
        const int exp_mx = int((as_type<uint>(mx) >> 23) & 0xFFu) - 127;
        const int e = clamp(exp_mx - 5, -120, 120);
        sc = as_type<float>(uint(127 + e) << 23);
        inv_sc = as_type<float>(uint(127 - e) << 23);
    } else {
        sc = 1.0f;
        inv_sc = 1.0f;
    }
}

kernel void poly_gdn_cprep_qk_64(constant GdnMppArgs& a [[buffer(0)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    const int hk = int(tg.x);
    const int c = int(tg.y);
    const int t0 = c * kGdnGC;
    const int nb = min(kGdnGC, a.strip_rows - t0);
    const ulong row_n = ulong(2 * a.keys + a.heads) * kGdnDim;
    const ulong kc_idx = ulong(hk) * ulong(a.nc) + ulong(c);

    device const float* qkv = static_cast<device const float*>(a.p[0]);
    device half* qh_c = static_cast<device half*>(a.p[5]) + kc_idx * (kGdnGC * kGdnDim);
    device half* kh_c = static_cast<device half*>(a.p[6]) + kc_idx * (kGdnGC * kGdnDim);
    device float* kk_c = static_cast<device float*>(a.p[7]) + kc_idx * (kGdnGC * kGdnGC);
    device float* qk_c = static_cast<device float*>(a.p[8]) + kc_idx * (kGdnGC * kGdnGC);

    device half4* qh4 = reinterpret_cast<device half4*>(qh_c);
    device half4* kh4 = reinterpret_cast<device half4*>(kh_c);
    if ((a.flags & 1) != 0) {
        // Fused Q/K L2 norm + FP16 pack: 4 warps x 32 lanes, each warp owns full 128-dim head for 16 rows.
        // Exact mathematical cancellation: (q * rsqrt(qs + eps) * rsqrt(128)) * sqrt(128) == q * rsqrt(qs + eps).
        // Zero TGSM and zero threadgroup barriers needed during normalization; leaves qkv un-mutated.
        for (int t = int(sg); t < kGdnGC; t += 4) {
            const int idx = (t << 5) + int(lane);
            if (t < nb) {
                const ulong base = ulong(a.row_off + t0 + t) * row_n;
                const float4 qv = *reinterpret_cast<device const float4*>(
                    qkv + base + ulong(hk) * kGdnDim + ulong(lane) * 4);
                const float4 kv = *reinterpret_cast<device const float4*>(
                    qkv + base + ulong(a.keys + hk) * kGdnDim + ulong(lane) * 4);
                const float qs = simd_sum(dot(qv, qv));
                const float ks = simd_sum(dot(kv, kv));
                const float qi = rsqrt(qs + a.eps);
                const float ki = rsqrt(ks + a.eps);
                qh4[idx] = half4(qv * qi);
                kh4[idx] = half4(kv * ki);
            } else {
                qh4[idx] = half4(0.0h);
                kh4[idx] = half4(0.0h);
            }
        }
    } else {
        for (int idx = int(tid); idx < kGdnGC * 32; idx += 128) {
            const int t = idx >> 5;
            const int w = idx & 31;
            if (t < nb) {
                const ulong base = ulong(a.row_off + t0 + t) * row_n;
                const float4 qv = *reinterpret_cast<device const float4*>(
                    qkv + base + ulong(hk) * kGdnDim + ulong(w) * 4);
                const float4 kv = *reinterpret_cast<device const float4*>(
                    qkv + base + ulong(a.keys + hk) * kGdnDim + ulong(w) * 4);
                qh4[idx] = half4(qv * kSqrt128);
                kh4[idx] = half4(kv);
            } else {
                qh4[idx] = half4(0.0h);
                kh4[idx] = half4(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    constexpr auto desc = matmul2d_descriptor(kGdnGC, kGdnGC, kGdnDim, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(qh_c, dextents<int32_t, 2>(kGdnDim, kGdnGC));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(kh_c, dextents<int32_t, 2>(kGdnDim, kGdnGC));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK2(kh_c, dextents<int32_t, 2>(kGdnDim, kGdnGC));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tKK(kk_c, dextents<int32_t, 2>(kGdnGC, kGdnGC));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tQK(qk_c, dextents<int32_t, 2>(kGdnGC, kGdnGC));
    op.run(tK, tK2, tKK);
    op.run(tQ, tK, tQK);
}

union GdnPrepTg {
    float M[kGdnGC * kGdnGC]; // 16,384 B
    struct {
        half Th[kGdnGC * kGdnGC]; // 8,192 B
        half Bh[kGdnGC * kGdnGC]; // 8,192 B
    } h;
};

kernel void poly_gdn_cprep_wu_64(constant GdnMppArgs& a [[buffer(0)]],
                                 uint2 tg_pos [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup GdnPrepTg tg;

    const int h = int(tg_pos.x);
    const int c = int(tg_pos.y);
    const int hk = h % a.keys;
    const int t0 = c * kGdnGC;
    const int nb = min(kGdnGC, a.strip_rows - t0);
    const ulong row_n = ulong(2 * a.keys + a.heads) * kGdnDim;
    const ulong kc_idx = ulong(hk) * ulong(a.nc) + ulong(c);
    const ulong hc_idx = ulong(h) * ulong(a.nc) + ulong(c);

    device const float* qkv = static_cast<device const float*>(a.p[0]);
    device const float* alpha = static_cast<device const float*>(a.p[1]);
    device const float* beta = static_cast<device const float*>(a.p[2]);
    device const half* kh_c = static_cast<device const half*>(a.p[6]) + kc_idx * (kGdnGC * kGdnDim);
    device const float* kk_c = static_cast<device const float*>(a.p[7]) + kc_idx * (kGdnGC * kGdnGC);
    device const float* qk_c = static_cast<device const float*>(a.p[8]) + kc_idx * (kGdnGC * kGdnGC);
    device half* uh_c = static_cast<device half*>(a.p[9]) + hc_idx * (kGdnGC * kGdnDim);
    device half* wh_c = static_cast<device half*>(a.p[10]) + hc_idx * (kGdnGC * kGdnDim);
    device half* mh_c = static_cast<device half*>(a.p[11]) + hc_idx * (kGdnGC * kGdnGC);
    device float2* gf_c = static_cast<device float2*>(a.p[12]) + hc_idx * kGdnGC; // (exp(lg[t]), exp(lgl - lg[t]))
    device float2* uw_scale = static_cast<device float2*>(a.p[13]); // (u_scale, w_scale)

    // Step 0: parallel prefix sum of log-decay lg[0..63] across SGs 0..1 (64 threads)
    // into unused upper-right rows 0..3, cols 32..63 of tg.M, then parallel exp() into gf_c
    // and wmax reduction into row 4, cols 32..33.
    {
        float p_val = 0.0f;
        float b_val = 0.0f;
        if (tid < kGdnGC) {
            const int t = int(tid);
            float x = 0.0f;
            if (t < nb) {
                const ulong g_idx = ulong(a.row_off + t0 + t) * ulong(a.heads) + ulong(h);
                const float d = alpha[g_idx];
                x = (d > 0.0f) ? max(log(d), -40.0f) : -40.0f;
                b_val = beta[g_idx];
            }
            p_val = simd_prefix_inclusive_sum(x);
            if (sg == 0) {
                tg.M[32 + lane] = p_val;
                tg.M[2 * kGdnGC + 32 + lane] = b_val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 1) {
            const float sum0 = tg.M[32 + 31];
            tg.M[kGdnGC + 32 + lane] = p_val + sum0;
            tg.M[3 * kGdnGC + 32 + lane] = b_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < kGdnGC) {
            const int t = int(tid);
            const float lgt = tg.M[(t >> 5) * kGdnGC + 32 + (t & 31)];
            const float lgl = tg.M[((nb - 1) >> 5) * kGdnGC + 32 + ((nb - 1) & 31)];
            const float exp_lgt = exp(lgt);
            gf_c[t] = float2(exp_lgt, (t < nb) ? exp(lgl - lgt) : 0.0f);
            const float w_elt = (t < nb) ? fabs(b_val * exp_lgt) : 0.0f;
            const float w_sg = simd_max(w_elt);
            if (lane == 0) tg.M[4 * kGdnGC + 32 + sg] = w_sg;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    float w_scale, inv_w_scale;
    pow2_scale(max(tg.M[4 * kGdnGC + 32], tg.M[4 * kGdnGC + 33]), w_scale, inv_w_scale);

    // Step 0b: fill strictly lower-triangular A into tg.M (preserving upper-right 32x32 while lg/bt live there)
    // and write lower-triangular Mh to device memory.
    for (int idx = int(tid); idx < kGdnGC * kGdnGC; idx += 128) {
        const int t = idx >> 6;
        const int s = idx & 63;
        float av = 0.0f;
        float mv = 0.0f;
        if (t < nb && s <= t) {
            const float lgt = tg.M[(t >> 5) * kGdnGC + 32 + (t & 31)];
            const float lgs = tg.M[(s >> 5) * kGdnGC + 32 + (s & 31)];
            const float f = exp(lgt - lgs);
            mv = qk_c[idx] * f;
            if (s < t) {
                const float btt = tg.M[(2 + (t >> 5)) * kGdnGC + 32 + (t & 31)];
                av = btt * kk_c[idx] * f;
            }
        }
        mh_c[idx] = half(mv);
        if (!(t < 32 && s >= 32)) {
            tg.M[idx] = av;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1: invert 4 diagonal 16x16 blocks (I_16 + A_bb) in parallel (SG b owns block b).
    {
        const int base = int(sg) * 16;
        float col[16];
        if (lane < 16) {
            const int cj = int(lane);
#pragma clang loop unroll(full)
            for (int r = 0; r < 16; ++r) col[r] = 0.0f;
            col[cj] = 1.0f;
            for (int r = cj + 1; r < 16; ++r) {
                float acc = 0.0f;
                const int row_base = (base + r) * kGdnGC + base;
                for (int m = cj; m < r; ++m) {
                    acc = fma(tg.M[row_base + m], col[m], acc);
                }
                col[r] = -acc;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 16) {
            const int cj = int(lane);
#pragma clang loop unroll(full)
            for (int r = 0; r < 16; ++r) {
                tg.M[(base + r) * kGdnGC + (base + cj)] = col[r];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: 2 x 16x16 off-diagonal blocks -> 32x32 inverses T_top and T_bot.
    // Substep 2a: Z_10 = T_11 * A_10 -> tg.M[0..15][32..47] (SGs 0,1)
    //             Z_32 = T_33 * A_32 -> tg.M[16..31][48..63] (SGs 2,3)
    {
        const int p = int(sg >> 1);
        const int r_sub = int(sg & 1) * 8;
        const int a_r = (p == 0 ? 16 : 48) + r_sub;
        const int a_c = (p == 0 ? 16 : 48);
        const int b_r = (p == 0 ? 16 : 48);
        const int b_c = (p == 0 ? 0 : 32);
        const int z_r = (p == 0 ? 0 : 16) + r_sub;
        const int z_c = (p == 0 ? 32 : 48);
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(full)
        for (int k = 0; k < 16; k += 8) {
            simdgroup_float8x8 ma, mb0, mb1;
            simdgroup_load(ma, tg.M + a_r * kGdnGC + a_c + k, kGdnGC);
            simdgroup_load(mb0, tg.M + (b_r + k) * kGdnGC + b_c, kGdnGC);
            simdgroup_load(mb1, tg.M + (b_r + k) * kGdnGC + b_c + 8, kGdnGC);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }
        simdgroup_store(acc0, tg.M + z_r * kGdnGC + z_c, kGdnGC);
        simdgroup_store(acc1, tg.M + z_r * kGdnGC + z_c + 8, kGdnGC);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Substep 2b: P_10 = Z_10 * T_00 -> tg.M[16..31][0..15], P_32 = Z_32 * T_22 -> tg.M[48..63][32..47], then negate.
    {
        const int p = int(sg >> 1);
        const int r_sub = int(sg & 1) * 8;
        const int a_r = (p == 0 ? 0 : 16) + r_sub;
        const int a_c = (p == 0 ? 32 : 48);
        const int b_r = (p == 0 ? 0 : 32);
        const int b_c = (p == 0 ? 0 : 32);
        const int o_r = (p == 0 ? 16 : 48) + r_sub;
        const int o_c = (p == 0 ? 0 : 32);
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(full)
        for (int k = 0; k < 16; k += 8) {
            simdgroup_float8x8 ma, mb0, mb1;
            simdgroup_load(ma, tg.M + a_r * kGdnGC + a_c + k, kGdnGC);
            simdgroup_load(mb0, tg.M + (b_r + k) * kGdnGC + b_c, kGdnGC);
            simdgroup_load(mb1, tg.M + (b_r + k) * kGdnGC + b_c + 8, kGdnGC);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }
        simdgroup_store(acc0, tg.M + o_r * kGdnGC + o_c, kGdnGC);
        simdgroup_store(acc1, tg.M + o_r * kGdnGC + o_c + 8, kGdnGC);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < 256; idx += 128) {
        const int r = idx >> 4;
        const int cj = idx & 15;
        tg.M[(16 + r) * kGdnGC + cj] = -tg.M[(16 + r) * kGdnGC + cj];
        tg.M[(48 + r) * kGdnGC + (32 + cj)] = -tg.M[(48 + r) * kGdnGC + (32 + cj)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: 32x32 bottom-left block -> 64x64 inverse T = (I + A)^-1.
    // Substep 3a: Z_bl = T_bot * A_bl -> tg.M[0..31][32..63].
    {
        const int r_sub = int(sg) * 8;
        simdgroup_float8x8 acc[4];
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(full)
        for (int k = 0; k < 32; k += 8) {
            simdgroup_float8x8 ma;
            simdgroup_load(ma, tg.M + (32 + r_sub) * kGdnGC + 32 + k, kGdnGC);
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                simdgroup_float8x8 mb;
                simdgroup_load(mb, tg.M + (32 + k) * kGdnGC + j * 8, kGdnGC);
                simdgroup_multiply_accumulate(acc[j], ma, mb, acc[j]);
            }
        }
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(acc[j], tg.M + r_sub * kGdnGC + 32 + j * 8, kGdnGC);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Substep 3b: P_bl = Z_bl * T_top -> tg.M[32..63][0..31] (negated during Step 4 cast).
    {
        const int r_sub = int(sg) * 8;
        simdgroup_float8x8 acc[4];
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(full)
        for (int k = 0; k < 32; k += 8) {
            simdgroup_float8x8 ma;
            simdgroup_load(ma, tg.M + r_sub * kGdnGC + 32 + k, kGdnGC);
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                simdgroup_float8x8 mb;
                simdgroup_load(mb, tg.M + k * kGdnGC + j * 8, kGdnGC);
                simdgroup_multiply_accumulate(acc[j], ma, mb, acc[j]);
            }
        }
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(acc[j], tg.M + (32 + r_sub) * kGdnGC + j * 8, kGdnGC);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 4: cast tg.M -> tg.h.Th safely via registers (zeroing upper triangle and negating P_bl).
    {
        half tmp[32];
#pragma clang loop unroll(full)
        for (int k = 0; k < 32; ++k) {
            const int idx = int(tid) + k * 128;
            const int t = idx >> 6;
            const int s = idx & 63;
            float v = 0.0f;
            if (s <= t) {
                v = tg.M[idx];
                if (t >= 32 && s < 32) v = -v;
            }
            tmp[k] = half(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (int k = 0; k < 32; ++k) {
            tg.h.Th[int(tid) + k * 128] = tmp[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc64 = matmul2d_descriptor(kGdnGC, kGdnGC, kGdnGC, false, false, false);
    matmul2d<desc64, execution_simdgroups<4>> op64;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tTh(tg.h.Th, dextents<int32_t, 2>(kGdnGC, kGdnGC));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tBh(tg.h.Bh, dextents<int32_t, 2>(kGdnGC, kGdnGC));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tWh(wh_c, dextents<int32_t, 2>(kGdnDim, kGdnGC));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tUh(uh_c, dextents<int32_t, 2>(kGdnDim, kGdnGC));

    threadgroup half4* bh4 = reinterpret_cast<threadgroup half4*>(tg.h.Bh);
    device const half4* kh4 = reinterpret_cast<device const half4*>(kh_c);

    // Wh = T * (diag(beta * exp(lg)) * K / w_scale) in 2 passes of 64 columns.
    for (int d0 = 0; d0 < kGdnDim; d0 += kGdnGC) {
        for (int idx = int(tid); idx < kGdnGC * 16; idx += 128) {
            const int t = idx >> 4;
            const int d4 = idx & 15;
            if (t < nb) {
                const float scale_t = beta[ulong(a.row_off + t0 + t) * ulong(a.heads) + ulong(h)] * gf_c[t].x * inv_w_scale;
                const half4 kv = kh4[t * 32 + (d0 >> 2) + d4];
                bh4[idx] = half4(float4(kv) * scale_t);
            } else {
                bh4[idx] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mWh = tWh.slice(d0, 0);
        op64.run(tTh, tBh, mWh);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Dynamic scale u_scale + single-pass V load for Uh = T * (diag(beta) * V / u_scale).
    float4 bv0[8], bv1[8];
    float vmax = 0.0f;
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) {
        const int idx = int(tid) + k * 128;
        const int t = idx >> 4;
        const int d4 = idx & 15;
        if (t < nb) {
            const ulong row = ulong(a.row_off + t0 + t);
            const float b = beta[row * ulong(a.heads) + ulong(h)];
            device const float* v_row = qkv + row * row_n + ulong(2 * a.keys + h) * kGdnDim;
            const float4 v0 = *reinterpret_cast<device const float4*>(v_row + ulong(d4 * 4)) * b;
            const float4 v1 = *reinterpret_cast<device const float4*>(v_row + ulong(kGdnGC + d4 * 4)) * b;
            bv0[k] = v0;
            bv1[k] = v1;
            const float4 ab = max(fabs(v0), fabs(v1));
            vmax = max(vmax, max(max(ab.x, ab.y), max(ab.z, ab.w)));
        } else {
            bv0[k] = float4(0.0f);
            bv1[k] = float4(0.0f);
        }
    }
    vmax = simd_max(vmax);
    threadgroup float* red4 = reinterpret_cast<threadgroup float*>(tg.h.Bh);
    if (lane == 0) red4[sg] = vmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vmax = max(max(red4[0], red4[1]), max(red4[2], red4[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float u_scale, inv_u_scale;
    pow2_scale(vmax, u_scale, inv_u_scale);
    if (tid == 0) uw_scale[hc_idx] = float2(u_scale, w_scale);

#pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) {
        bh4[int(tid) + k * 128] = half4(bv0[k] * inv_u_scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mUh0 = tUh.slice(0, 0);
    op64.run(tTh, tBh, mUh0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) {
        bh4[int(tid) + k * 128] = half4(bv1[k] * inv_u_scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mUh1 = tUh.slice(kGdnGC, 0);
    op64.run(tTh, tBh, mUh1);
}

kernel void poly_gdn_cstate_mpp_64(constant GdnMppArgs& a [[buffer(0)]],
                                   uint tg_x [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    // 12,304 B total TGSM (8,192 B Sh/Y_tg + 4,096 B Dh + 16 B red) -> <= 16 KB (2 TGs/core on Apple10).
    threadgroup uint32_t Sh_raw[kGdnDim * 16];
    threadgroup uint32_t Dh_raw[kGdnGC * 16];
    threadgroup float red[4];
    threadgroup half* Sh = reinterpret_cast<threadgroup half*>(Sh_raw);
    threadgroup float* Y_tg = reinterpret_cast<threadgroup float*>(Sh_raw);
    threadgroup half* Dh = reinterpret_cast<threadgroup half*>(Dh_raw);
    threadgroup half4* dh4 = reinterpret_cast<threadgroup half4*>(Dh_raw);

    const int h = int(tg_x >> 2);
    const int j0 = int(tg_x & 3u) * 32;
    const int hk = h % a.keys;

    device float* state = static_cast<device float*>(a.p[3]);
    device float* out = static_cast<device float*>(a.p[4]);
    device half* Qh = static_cast<device half*>(a.p[5]);
    device half* Kh = static_cast<device half*>(a.p[6]);
    device const half* Uh = static_cast<device const half*>(a.p[9]);
    device half* Wh = static_cast<device half*>(a.p[10]);
    device half* Mh = static_cast<device half*>(a.p[11]);
    device const float2* gf = static_cast<device const float2*>(a.p[12]);
    device const float2* uw_scale = static_cast<device const float2*>(a.p[13]);

    constexpr auto d_ws = matmul2d_descriptor(kGdnGC, 32, kGdnDim, false, false, false);
    constexpr auto d_md = matmul2d_descriptor(kGdnGC, 32, kGdnGC, false, false, false);
    constexpr auto d_up = matmul2d_descriptor(kGdnDim, 32, kGdnGC, true, false, false);
    matmul2d<d_ws, execution_simdgroups<4>> op_ws;
    matmul2d<d_md, execution_simdgroups<4>> op_md;
    matmul2d<d_up, execution_simdgroups<4>> op_up;

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tSh(Sh, dextents<int32_t, 2>(32, kGdnDim));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tDh(Dh, dextents<int32_t, 2>(32, kGdnGC));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tY(Y_tg, dextents<int32_t, 2>(32, kGdnGC));

    using DevHalf2D = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using TgHalf2D = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

    auto cS = op_up.template get_destination_cooperative_tensor<DevHalf2D, TgHalf2D, float>();
    float init_smax = 0.0f;
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
        if (cS.is_valid_element(i)) {
            const auto ids = cS.get_multidimensional_index(i); // ids[0]=j_loc (0..31), ids[1]=i_row (0..127)
            const float v = state[(ulong(h) * kGdnDim + ulong(j0 + ids[0])) * kGdnDim + ulong(ids[1])];
            cS[i] = v;
            init_smax = max(init_smax, fabs(v));
        }
    }
    init_smax = simd_max(init_smax);
    if (lane == 0) red[sg] = init_smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int c = 0; c < a.nc; ++c) {
        const int t0 = c * kGdnGC;
        const int nb = min(kGdnGC, a.strip_rows - t0);
        const ulong kc_idx = ulong(hk) * ulong(a.nc) + ulong(c);
        const ulong hc_idx = ulong(h) * ulong(a.nc) + ulong(c);

        device half* qh_c = Qh + kc_idx * (kGdnGC * kGdnDim);
        device half* kh_c = Kh + kc_idx * (kGdnGC * kGdnDim);
        device const half* uh_c = Uh + hc_idx * (kGdnGC * kGdnDim);
        device half* wh_c = Wh + hc_idx * (kGdnGC * kGdnDim);
        device half* mh_c = Mh + hc_idx * (kGdnGC * kGdnGC);
        device const float2* gf_c = gf + hc_idx * kGdnGC;

        // 1. Scale and stage current state cS -> Sh[128, 32] (red[0..3] already holds smax from init or previous chunk).
        const float smax = max(max(red[0], red[1]), max(red[2], red[3]));
        float s_scale, inv_s_scale;
        pow2_scale(smax, s_scale, inv_s_scale);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                const auto ids = cS.get_multidimensional_index(i);
                Sh[ids[1] * 32 + ids[0]] = half(cS[i] * inv_s_scale);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 1: Sh ready for op_ws, red[0..3] read done

        // 2. cX = W * Sh, cY = Q * Sh, Delta = U - (s_scale * w_scale) * cX, stage Dh & Y_tg (cX/cY die at scope end).
        float d_scale, inv_d_scale;
        {
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tW(wh_c, dextents<int32_t, 2>(kGdnDim, kGdnGC));
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(qh_c, dextents<int32_t, 2>(kGdnDim, kGdnGC));
            auto cX = op_ws.template get_destination_cooperative_tensor<DevHalf2D, TgHalf2D, float>();
            auto cY = op_ws.template get_destination_cooperative_tensor<DevHalf2D, TgHalf2D, float>();
            op_ws.run(tW, tSh, cX);
            op_ws.run(tQ, tSh, cY);

            const float2 uw_sc = uw_scale[hc_idx];
            const float sw_scale = s_scale * uw_sc.y;
            float dmax = 0.0f;
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cX.get_capacity(); ++i) {
                if (cX.is_valid_element(i)) {
                    const auto ids = cX.get_multidimensional_index(i); // ids[0]=j_loc, ids[1]=t
                    const int t = int(ids[1]);
                    const int j = int(ids[0]);
                    const float d = (t < nb) ? (uw_sc.x * float(uh_c[t * kGdnDim + j0 + j]) - sw_scale * cX[i]) : 0.0f;
                    cX[i] = d;
                    dmax = max(dmax, fabs(d));
                }
            }
            dmax = simd_max(dmax);
            if (lane == 0) red[sg] = dmax;
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 2: op_ws done on Sh_raw AND red[0..3] ready

            dmax = max(max(red[0], red[1]), max(red[2], red[3]));
            pow2_scale(dmax, d_scale, inv_d_scale);

#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cX.get_capacity(); ++i) {
                if (cX.is_valid_element(i)) {
                    const auto ids = cX.get_multidimensional_index(i);
                    Dh[ids[1] * 32 + ids[0]] = half(cX[i] * inv_d_scale);
                }
            }
            cY.store(tY);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 3: Dh & Y_tg ready, red[0..3] read done

        // 3. cZ = M * Dh, combine with Y_tg (ABI-safe across op_ws/op_md), write out (only cS & cZ live).
        {
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tM(mh_c, dextents<int32_t, 2>(kGdnGC, kGdnGC));
            auto cZ = op_md.template get_destination_cooperative_tensor<DevHalf2D, TgHalf2D, float>();
            op_md.run(tM, tDh, cZ);
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cZ.get_capacity(); ++i) {
                if (cZ.is_valid_element(i)) {
                    const auto ids = cZ.get_multidimensional_index(i);
                    const int t = int(ids[1]);
                    const int j = int(ids[0]);
                    if (t < nb) {
                        const float o_val = fma(gf_c[t].x * s_scale, Y_tg[t * 32 + j], d_scale * cZ[i]) * kInvSqrt128;
                        out[(ulong(a.row_off + t0 + t) * ulong(a.heads) + ulong(h)) * kGdnDim + ulong(j0 + j)] = o_val;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 4: op_md done on Dh & out write done on Y_tg

        // 4. Scale Dh in-place by gf_c[t].y = exp(lgl - lg[t]) <= 1.0 (preserves d_scale FP16 range, vectorized half4).
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            const int idx = int(tid) + k * 128;
            const int t = idx >> 3;
            const float g_tail = (t < nb) ? gf_c[t].y : 0.0f;
            dh4[idx] = half4(float4(dh4[idx]) * g_tail);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 5: Dh' ready for op_up

        // 5. cDeltaS = K^T * Dh' (non-accumulating mode::multiply), cS = fma(cS, gl, d_scale * cDeltaS) + next_smax.
        {
            const float gl = gf_c[nb - 1].x;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(kh_c, dextents<int32_t, 2>(kGdnDim, kGdnGC));
            auto cDeltaS = op_up.template get_destination_cooperative_tensor<DevHalf2D, TgHalf2D, float>();
            op_up.run(tK, tDh, cDeltaS);
            float next_smax = 0.0f;
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
                if (cS.is_valid_element(i)) {
                    const float nv = fma(cS[i], gl, d_scale * cDeltaS[i]);
                    cS[i] = nv;
                    next_smax = max(next_smax, fabs(nv));
                }
            }
            if (c + 1 < a.nc) {
                next_smax = simd_max(next_smax);
                if (lane == 0) red[sg] = next_smax;
                threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 6: op_up done on Dh & next red[0..3] ready
            }
        }
    }

#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
        if (cS.is_valid_element(i)) {
            const auto ids = cS.get_multidimensional_index(i);
            state[(ulong(h) * kGdnDim + ulong(j0 + ids[0])) * kGdnDim + ulong(ids[1])] = cS[i];
        }
    }
}
