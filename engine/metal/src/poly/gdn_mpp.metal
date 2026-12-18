// Chunked WY-representation Metal 4 matmul2d GDN prefill scan (dim == 128, chunk = 64).
// Stage 0 (poly_gdn_wy_norm_pack): fused Q/K L2-norm + FP16 packing of Q, K, V (replaces poly_gdn_norm + pack).
// Stage 1 (poly_gdn_wy_prepare): parallel across (chunks x heads) — fuses gate softplus/sigmoid in log-decay
//   space, computes K@K^T and Q@K^T via matmul2d, block-recursive 2x2 lower-triangular inversion,
//   and exports M_qk, U = M_solve @ V, and W = (M_solve * diag(pref)) @ K via direct device matmul2d stores.
// Stage 2 (poly_gdn_wy_state_scan): minimal 2-matmul sequential recurrence (W@S and K^T@Dh_suf only!),
//   128 TGs (heads * 4), 12.5 KiB TG mem (2 TGs/core), saving S_chunk[c,h,128,128] and Delta[c,h,64,128] in place.
// Stage 3 (poly_gdn_wy_out_fused): 100% parallel across (chunks*2 x heads) — computes
//   O = pref * (Q @ S_chunk) + M_qk @ Delta via matmul2d(32,128,128) + matmul2d(32,128,64) AND fuses
//   RMSNorm + sigmoid/silu gate directly before coalesced float4 output write (replaces poly_gdn_out[_sigmoid]!).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct GdnMppArgs {
    // 0:qkv, 1:alpha, 2:beta, 3:dt, 4:a_w, 5:state, 6:out, 7:z, 8:norm,
    // 9:qh, 10:kh, 11:vh, 12:wh, 13:uh_delta, 14:m_qk, 15:meta, 16:s_chunks
    device void* p[17];
    int heads, keys, rows, num_chunks;
    float eps;
    int flags, z_stride, ab_stride;
};

constant float kGdnHalfMax = 65504.0f;

// Stage 0: Grid {num_chunks, heads, 1}, Threads 256.
kernel void poly_gdn_wy_norm_pack(constant GdnMppArgs& a [[buffer(0)]],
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
            device const float* xr = qkv + ulong(r0 + r) * row_n;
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

// Stage 1: Grid {num_chunks, heads, 1}, Threads 256 (8 SIMD groups).
kernel void poly_gdn_wy_prepare(constant GdnMppArgs& a [[buffer(0)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sL[64 * 64];       // 16,384 B
    threadgroup half sMsolve[64 * 64];   //  8,192 B
    threadgroup half sAinv[32 * 32];     //  2,048 B
    threadgroup half sCinv[32 * 32];     //  2,048 B
    threadgroup half sB[32 * 32];        //  2,048 B
    threadgroup float g_cum[64];         //    256 B
    threadgroup float s_beta[64];        //    256 B
    threadgroup float s_pref[64];        //    256 B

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
    device half* qh_c = static_cast<device half*>(a.p[9]) + (ulong(c) * ulong(a.keys) + ulong(hk)) * 8192ul;
    device half* kh_c = static_cast<device half*>(a.p[10]) + (ulong(c) * ulong(a.keys) + ulong(hk)) * 8192ul;
    const ulong ch = ulong(c) * ulong(a.heads) + ulong(h);
    device half* vh_c = static_cast<device half*>(a.p[11]) + ch * 8192ul;
    device half* wh_c = static_cast<device half*>(a.p[12]) + ch * 8192ul;
    device half* uh_c = static_cast<device half*>(a.p[13]) + ch * 8192ul;
    device half* mqk_c = static_cast<device half*>(a.p[14]) + ch * 4096ul;
    device float* meta_c = static_cast<device float*>(a.p[15]) + ch * 132ul;

    if (tid < 64u) {
        const int r = int(tid);
        if (r < len) {
            const ulong ab_str = ulong(a.ab_stride > 0 ? a.ab_stride : a.heads);
            const ulong gi = ulong(r0 + r) * ab_str + ulong(h);
            const float g = alpha[gi] + dt[h];
            g_cum[r] = (g > 20.0f ? g : log(1.0f + exp(g))) * a_w[h];
            s_beta[r] = 1.0f / (1.0f + exp(-beta[gi]));
        } else {
            g_cum[r] = 0.0f;
            s_beta[r] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float acc = 0.0f;
        for (int r = 0; r < len; ++r) {
            acc += g_cum[r];
            g_cum[r] = acc;
        }
    }

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(qh_c, dextents<int32_t, 2>(128, 64));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(kh_c, dextents<int32_t, 2>(128, 64));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tV(vh_c, dextents<int32_t, 2>(128, 64));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tL(sL, dextents<int32_t, 2>(64, 64));

    constexpr auto d_gram = matmul2d_descriptor(64, 64, 128, false, true, false);
    matmul2d<d_gram, execution_simdgroups<8>> op_gram;
    op_gram.run(tK, tK, tL);
    auto cGqk = op_gram.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    op_gram.run(tQ, tK, cGqk);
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

#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGqk.get_capacity(); ++i) {
        if (cGqk.is_valid_element(i)) {
            const auto ids = cGqk.get_multidimensional_index(i);
            const int col = int(ids[0]);
            const int r = int(ids[1]);
            half v = half(0.0h);
            if (r < len && col <= r) {
                const float gam = exp(g_cum[r] - g_cum[col]);
                v = half(clamp(gam * cGqk[i], -kGdnHalfMax, kGdnHalfMax));
            }
            sMsolve[r * 64 + col] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx4 = int(tid); idx4 < 1024; idx4 += 256) {
        *reinterpret_cast<device half4*>(mqk_c + idx4 * 4) = *reinterpret_cast<threadgroup const half4*>(sMsolve + idx4 * 4);
    }

    for (int idx = int(tid); idx < 4096; idx += 256) {
        const int r = idx >> 6;
        const int col = idx & 63;
        float lv = 0.0f;
        if (r < len && col < r) {
            lv = s_beta[r] * exp(g_cum[r] - g_cum[col]) * sL[idx];
        }
        sL[idx] = lv;
        if (r >= 32 && col < 32) {
            sB[(r - 32) * 32 + col] = half(clamp(lv, -kGdnHalfMax, kGdnHalfMax));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const int half_id = int(tid >> 5u);
        const int col = int(tid & 31u);
        const int base = half_id * 32;
        const int sub_len = clamp(len - base, 0, 32);
        float inv[32];
        for (int r = 0; r < 32; ++r) inv[r] = 0.0f;
        if (col < sub_len) {
            inv[col] = 1.0f;
            for (int r = col + 1; r < sub_len; ++r) {
                float s = 0.0f;
                const int gr = base + r;
                for (int k = col; k < r; ++k) {
                    s = fma(sL[gr * 64 + (base + k)], inv[k], s);
                }
                inv[r] = -s;
            }
        }
        const float bc = (col < sub_len) ? s_beta[base + col] : 0.0f;
        threadgroup half* dst_blk = half_id ? sCinv : sAinv;
        for (int r = 0; r < 32; ++r) {
            const float iv = (r < sub_len && col <= r) ? inv[r] : 0.0f;
            dst_blk[r * 32 + col] = half(clamp(iv, -kGdnHalfMax, kGdnHalfMax));
            sMsolve[(base + r) * 64 + (base + col)] = half(clamp(iv * bc, -kGdnHalfMax, kGdnHalfMax));
            if (half_id == 0) sMsolve[r * 64 + (32 + col)] = half(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tAinv(sAinv, dextents<int32_t, 2>(32, 32));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tCinv(sCinv, dextents<int32_t, 2>(32, 32));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(sB, dextents<int32_t, 2>(32, 32));
        constexpr auto d32 = matmul2d_descriptor(32, 32, 32, false, false, false);
        matmul2d<d32, execution_simdgroups<8>> op32;
        auto cBA = op32.get_destination_cooperative_tensor<decltype(tB), decltype(tAinv), float>();
        op32.run(tB, tAinv, cBA);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cBA.get_capacity(); ++i) {
            if (cBA.is_valid_element(i)) {
                const auto ids = cBA.get_multidimensional_index(i);
                sB[ids[1] * 32 + ids[0]] = half(clamp(cBA[i], -kGdnHalfMax, kGdnHalfMax));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto cBL = op32.get_destination_cooperative_tensor<decltype(tCinv), decltype(tB), float>();
        op32.run(tCinv, tB, cBL);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cBL.get_capacity(); ++i) {
            if (cBL.is_valid_element(i)) {
                const auto ids = cBL.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int r = 32 + int(ids[1]);
                const float v = (r < len && col < len) ? (-cBL[i] * s_beta[col]) : 0.0f;
                sMsolve[r * 64 + col] = half(clamp(v, -kGdnHalfMax, kGdnHalfMax));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tMs(sMsolve, dextents<int32_t, 2>(64, 64));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tU_out(uh_c, dextents<int32_t, 2>(128, 64));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tW_out(wh_c, dextents<int32_t, 2>(128, 64));
    constexpr auto d_wu = matmul2d_descriptor(64, 128, 64, false, false, false);
    matmul2d<d_wu, execution_simdgroups<8>> op_wu;
    op_wu.run(tMs, tV, tU_out);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 4096; idx += 256) {
        const int col = idx & 63;
        sMsolve[idx] = half(clamp(float(sMsolve[idx]) * s_pref[col], -kGdnHalfMax, kGdnHalfMax));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op_wu.run(tMs, tK, tW_out);
}

// Stage 2: Minimal 2-matmul sequential state recurrence (W@S and K^T@Dh_suf only).
// Grid: {heads * 2, 1, 1}, Threads: 256 (8 SIMD groups), 24.25 KiB TG mem — halves W/K reads vs 4 v_tiles!
// Saves S_chunk[c, h, 128, 128] (half) and overwrites uh_delta[c, h, 64, 128] with Delta (half).
kernel void poly_gdn_wy_state_scan(constant GdnMppArgs& a [[buffer(0)]],
                                   uint tg [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half Sh[128 * 64];  // 16,384 B (also reused for Dh_suf[64*64])
    threadgroup half Dh[64 * 64];   //  8,192 B
    threadgroup float s_suf[64];    //    256 B

    const uint c0 = tg * 64u;
    const int h = int(tg >> 1u);
    const int v_half = int(tg & 1u);
    const int hk = h % a.keys;

    device float* state = static_cast<device float*>(a.p[5]);
    device half* kh_all = static_cast<device half*>(a.p[10]);
    device half* wh_all = static_cast<device half*>(a.p[12]);
    device half* uh_all = static_cast<device half*>(a.p[13]);
    device const float* meta_all = static_cast<device const float*>(a.p[15]);
    device half* schunk_all = static_cast<device half*>(a.p[16]);

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tSh(Sh, dextents<int32_t, 2>(64, 128));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tDhSuf(Sh, dextents<int32_t, 2>(64, 64));

    constexpr auto d_ws = matmul2d_descriptor(64, 64, 128, false, false, false);
    constexpr auto d_up = matmul2d_descriptor(128, 64, 64, true, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_ws, execution_simdgroups<8>> op_ws;
    matmul2d<d_up, execution_simdgroups<8>> op_up;

    using DevT = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using TgT = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    auto cS = op_up.get_destination_cooperative_tensor<DevT, TgT, float>();
    auto cWS = op_ws.get_destination_cooperative_tensor<DevT, TgT, float>();

#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
        if (cS.is_valid_element(i)) {
            const auto ids = cS.get_multidimensional_index(i);
            cS[i] = state[ulong(c0 + ids[0]) * 128ul + ulong(ids[1])];
        }
    }

    for (int c = 0; c < a.num_chunks; ++c) {
        const int r0 = c * 64;
        const int len = min(64, a.rows - r0);
        const ulong qk_base = (ulong(c) * ulong(a.keys) + ulong(hk)) * 8192ul;
        const ulong ch = ulong(c) * ulong(a.heads) + ulong(h);
        device const float* meta = meta_all + ch * 132ul;

        if (tid < 64u) s_suf[tid] = meta[64 + tid];
        const float chunk_decay = meta[128];

#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                const auto ids = cS.get_multidimensional_index(i);
                Sh[ids[1] * 64 + ids[0]] = half(clamp(cS[i], -kGdnHalfMax, kGdnHalfMax));
            }
        }
        device half* u_c = uh_all + ch * 8192ul + ulong(v_half * 64);
        for (int idx4 = int(tid); idx4 < 1024; idx4 += 256) {
            const int r = idx4 >> 4;
            const int d4 = idx4 & 15;
            *reinterpret_cast<threadgroup half4*>(Dh + idx4 * 4) =
                (r < len) ? *reinterpret_cast<device const half4*>(u_c + r * 128 + d4 * 4) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Export S_chunk[c, h, 128, 128] (coalesced half4) AND run W @ S.
        device half* s_out = schunk_all + ch * 16384ul + ulong(v_half * 64);
        for (int idx4 = int(tid); idx4 < 2048; idx4 += 256) {
            const int k_row = idx4 >> 4;
            const int d4 = idx4 & 15;
            *reinterpret_cast<device half4*>(s_out + k_row * 128 + d4 * 4) =
                *reinterpret_cast<threadgroup const half4*>(Sh + idx4 * 4);
        }

        tensor<device half, dextents<int32_t, 2>, tensor_inline> tW(wh_all + ch * 8192ul, dextents<int32_t, 2>(128, 64));
        op_ws.run(tW, tSh, cWS);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cWS.get_capacity(); ++i) {
            if (cWS.is_valid_element(i)) {
                const auto ids = cWS.get_multidimensional_index(i);
                const int r = int(ids[1]);
                const int idx = r * 64 + int(ids[0]);
                const float dv = (r < len) ? (float(Dh[idx]) - cWS[i]) : 0.0f;
                Dh[idx] = half(clamp(dv, -kGdnHalfMax, kGdnHalfMax));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Store Delta back to u_c (coalesced half4), build Dh_suf in Sh, and decay cS.
        for (int idx4 = int(tid); idx4 < 1024; idx4 += 256) {
            const int r = idx4 >> 4;
            const int d4 = idx4 & 15;
            const half4 dv = *reinterpret_cast<threadgroup const half4*>(Dh + idx4 * 4);
            *reinterpret_cast<device half4*>(u_c + r * 128 + d4 * 4) = dv;
            const half sf = (r < len) ? half(s_suf[r]) : half(0.0h);
            *reinterpret_cast<threadgroup half4*>(Sh + idx4 * 4) = dv * sf;
        }
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] *= chunk_decay;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(kh_all + qk_base, dextents<int32_t, 2>(128, 64));
        op_up.run(tK, tDhSuf, cS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
        if (cS.is_valid_element(i)) {
            const auto ids = cS.get_multidimensional_index(i);
            state[ulong(c0 + ids[0]) * 128ul + ulong(ids[1])] = cS[i];
        }
    }
}

// Stage 3: 100% parallel output + fused RMSNorm + sigmoid/silu gate.
// Grid: {num_chunks * 2, heads, 1}, Threads: 128 (4 SIMD groups), 16.1 KiB TG mem!
// Each TG owns 32 rows x all 128 value cols of one head -> computes O = pref*(Q@S) + M_qk@Delta,
// then runs warp-parallel RMSNorm + z-gate and writes coalesced float4 directly to out!
kernel void poly_gdn_wy_out_fused(constant GdnMppArgs& a [[buffer(0)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sOut[32 * 128];  // 16,384 B

    const int c = int(tg.x >> 1u);
    const int r_half = int(tg.x & 1u);
    const int h = int(tg.y);
    const int hk = h % a.keys;
    const int r0 = c * 64 + r_half * 32;
    const int len = min(32, a.rows - r0);
    if (len <= 0) return;

    const ulong qk_base = (ulong(c) * ulong(a.keys) + ulong(hk)) * 8192ul;
    const ulong ch = ulong(c) * ulong(a.heads) + ulong(h);
    const ulong inner = ulong(a.heads) * 128ul;

    device half* qh_sub = static_cast<device half*>(a.p[9]) + qk_base + ulong(r_half * 32) * 128ul;
    device half* schunk = static_cast<device half*>(a.p[16]) + ch * 16384ul;
    device half* mqk_sub = static_cast<device half*>(a.p[14]) + ch * 4096ul + ulong(r_half * 32) * 64ul;
    device half* delta_c = static_cast<device half*>(a.p[13]) + ch * 8192ul;
    device const float* meta = static_cast<device const float*>(a.p[15]) + ch * 132ul + ulong(r_half * 32);
    device const float* z_ptr = static_cast<device const float*>(a.p[7]);
    device const float* norm_ptr = static_cast<device const float*>(a.p[8]);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(qh_sub, dextents<int32_t, 2>(128, 32));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tS(schunk, dextents<int32_t, 2>(128, 128));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tMq(mqk_sub, dextents<int32_t, 2>(64, 32));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tD(delta_c, dextents<int32_t, 2>(128, 64));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(sOut, dextents<int32_t, 2>(128, 32));

    constexpr auto d_qs = matmul2d_descriptor(32, 128, 128, false, false, false);
    constexpr auto d_md = matmul2d_descriptor(32, 128, 64, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qs, execution_simdgroups<4>> op_qs;
    matmul2d<d_md, execution_simdgroups<4>> op_md;

    auto cO = op_qs.get_destination_cooperative_tensor<decltype(tQ), decltype(tS), float>();
    op_qs.run(tQ, tS, cO);
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            const auto ids = cO.get_multidimensional_index(i);
            cO[i] *= meta[ids[1]];
        }
    }
    op_md.run(tMq, tD, cO);
    // Scatter cO -> sOut (no device scatter!) so warps can RMSNorm + z-gate + coalesced float4 write!
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            const auto ids = cO.get_multidimensional_index(i);
            sOut[ids[1] * 128 + ids[0]] = cO[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 warps x 8 rows = 32 rows; each lane owns 4 contiguous dims (d = lane * 4).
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
