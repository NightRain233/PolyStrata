// src/poly/gdn_ro_indirect_cuda.cuh - Track 3: High-throughput float4 + __ldcs CUDA RO-indirect GDN state kernel.
//
// Included by qwen4.cu inside `namespace strata::poly { namespace {` on CUDA (non-HIP) builds.
// Uses WPC = 8 warps/CTA (256 threads/CTA -> grid.x = v_heads * (128 / 8) = 512 for v_heads=32, s_dim=128),
// grid.y = max_segs (upper bound on active sequences, avoiding wasted empty segment CTAs),
// streaming __ldcs float4 loads for read-only GDN state columns (avoiding L2 cache pollution),
// 128-bit float4 loads for q/k (with 16B alignment guard fallback), exact FP32 FMA recurrence,
// PDL overlap (state preload before pdl_wait()), and STACK:0 LOCAL:0 (__launch_bounds__(256)).
#pragma once

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)

template <int WPC>
__global__ void __launch_bounds__(WPC * 32)
q4_gdn_state_reg_segs_ro_indirect_f4_kernel(const float* qkv, const float* decay,
                                            const float* share,
                                            const Q4StepIndirectMeta* __restrict__ d_meta,
                                            ptrdiff_t state_off, float* out,
                                            int dim, int n_head, int k_heads) {
    static_assert(WPC == 8, "q4_gdn_state_reg_segs_ro_indirect_f4_kernel expects WPC == 8 (256T)");
    pdl_trigger();
    const int sg = static_cast<int>(blockIdx.y);
    if (sg >= d_meta->n_gdn_segs) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & (WARP - 1);
    const int per_head = dim / WPC;
    const int h = static_cast<int>(blockIdx.x) / per_head;
    const int hk = h % k_heads;
    const int j = (static_cast<int>(blockIdx.x) % per_head) * WPC + warp;
    if (j >= dim) return;

    const size_t keys = static_cast<size_t>(dim) * static_cast<size_t>(k_heads);
    const size_t d_inner = static_cast<size_t>(dim) * static_cast<size_t>(n_head);
    const size_t row_n = 2u * keys + d_inner;
    const size_t mine = (static_cast<size_t>(h) * static_cast<size_t>(dim) + static_cast<size_t>(j)) *
                        static_cast<size_t>(dim);
    const float* const col = d_meta->gdn_state_base[sg] + state_off + mine;

    // Preload read-only GDN state column via streaming __ldcs before pdl_wait() (state is immutable during RO verify).
    float c[4];
    if ((reinterpret_cast<uintptr_t>(col) & 15u) == 0u) {
#if defined(__CUDA_ARCH__)
        const float4 cv = __ldcs(reinterpret_cast<const float4*>(col) + lane);
#else
        const float4 cv = reinterpret_cast<const float4*>(col)[lane];
#endif
        c[0] = cv.x;
        c[1] = cv.y;
        c[2] = cv.z;
        c[3] = cv.w;
    } else {
        const int base = lane * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#if defined(__CUDA_ARCH__)
            c[k] = __ldcs(col + base + k);
#else
            c[k] = col[base + k];
#endif
        }
    }

    pdl_wait();
    const int r0 = static_cast<int>(d_meta->gdn_first[sg]);
    const int m = static_cast<int>(d_meta->gdn_rows[sg]);

    float qa[4], ka[4], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + static_cast<size_t>(row) * row_n;
        ind_fetch_qk4(x, keys, hk, dim, lane, q, kk);
        v = x[2u * keys + static_cast<size_t>(h) * static_cast<size_t>(dim) + static_cast<size_t>(j)];
        dc = decay[static_cast<size_t>(row) * static_cast<size_t>(n_head) + static_cast<size_t>(h)];
        sh = share[static_cast<size_t>(row) * static_cast<size_t>(n_head) + static_cast<size_t>(h)];
    };

    if (m > 0) fetch(r0, qa, ka, va, da, sa);
    for (int lt = 0; lt < m; ++lt) {
        float qb[4], kb[4], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (lt + 1 < m) fetch(r0 + lt + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float nv = fmaf(da, c[k], ka[k] * delta);
            c[k] = nv;
            o = fmaf(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) {
            out[static_cast<size_t>(r0 + lt) * d_inner + static_cast<size_t>(h) * static_cast<size_t>(dim) +
                static_cast<size_t>(j)] = o;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            qa[k] = qb[k];
            ka[k] = kb[k];
        }
        va = vb;
        da = db;
        sa = sb;
    }
}

#endif  // !STRATA_USE_HIP && !__HIPCC__
