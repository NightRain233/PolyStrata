// src/poly/gdn_ro_wide_cuda.cuh - Opt-in (STRATA_POLY_CUDA_GDN_RO_WIDE=1) CUDA float4 + streaming
// (__ldcs / __stcs) 256-thread GDN read-only verify & multi-layer commit kernels, plus bucketed
// indirect segment-grid policy for CUDA Graph replay safety.
#pragma once

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::poly {

/// Parses STRATA_POLY_CUDA_GDN_RO_WIDE: active iff the string is exact "1".
inline constexpr bool parse_cuda_gdn_ro_wide_env(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

/// Pure resolver honoring STRATA_CUDA_AUTOTUNE=0 atomic rollback.
inline constexpr bool resolve_cuda_gdn_ro_wide_env(const char* raw, bool autotune_enabled) noexcept {
    return autotune_enabled && parse_cuda_gdn_ro_wide_env(raw);
}

/// Rounds `n_segs` up to the smallest bucket in {4, 8, 16, 32, 48, 64, 128, 256},
/// clamped to min(total_rows, 256). Returns `total_rows` if `n_segs <= 0 || n_segs > total_rows`.
inline constexpr int cuda_gdn_ro_wide_segs_bucket(int n_segs, int total_rows) noexcept {
    if (total_rows <= 0 || n_segs <= 0 || n_segs > total_rows) return total_rows;
    const int cap = total_rows < 256 ? total_rows : 256;
    if (n_segs > cap) return cap;
    constexpr int kBuckets[] = {4, 8, 16, 32, 48, 64, 128, 256};
    for (int b : kBuckets) {
        if (n_segs <= b) return b < cap ? b : cap;
    }
    return cap;
}

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

inline void cuda_gdn_ro_wide_override(int mode) noexcept { (void) mode; }

inline bool cuda_gdn_ro_wide_enabled() noexcept { return false; }

#else

namespace detail {
inline std::atomic<int>& cuda_gdn_ro_wide_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
}  // namespace detail

/// Test override for STRATA_POLY_CUDA_GDN_RO_WIDE: -1 = read env, 0 = force OFF, 1 = force ON on CUDA.
inline void cuda_gdn_ro_wide_override(int mode) noexcept {
    detail::cuda_gdn_ro_wide_override_ref().store(mode, std::memory_order_relaxed);
}

/// True on CUDA when STRATA_POLY_CUDA_GDN_RO_WIDE=1 (default OFF; forced OFF when STRATA_CUDA_AUTOTUNE=0),
/// unless overridden via cuda_gdn_ro_wide_override().
inline bool cuda_gdn_ro_wide_enabled() noexcept {
    const int ov = detail::cuda_gdn_ro_wide_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    static const bool env = parse_cuda_gdn_ro_wide_env(strata::poly::env::env_str("STRATA_POLY_CUDA_GDN_RO_WIDE"));
    return env;
}

#endif

}  // namespace strata::poly

#if defined(__CUDACC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

#include "qwen4_kernels.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_runtime.h>

namespace strata::poly {

__device__ __forceinline__ float gdn_ro_wide_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// 256-thread (8 warps = 8 state columns/CTA) float4 + __ldcs streaming read-only GDN recurrence:
__device__ __forceinline__ float4 gdn_ro_wide_load_f4_cs(const float* p, int lane) noexcept {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        return __ldcs(reinterpret_cast<const float4*>(p) + lane);
    }
    const float* s = p + (lane << 2);
    return make_float4(__ldcs(s), __ldcs(s + 1), __ldcs(s + 2), __ldcs(s + 3));
}

__device__ __forceinline__ void gdn_ro_wide_store_f4_cs(float* p, int lane, float4 v) noexcept {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        __stcs(reinterpret_cast<float4*>(p) + lane, v);
        return;
    }
    float* s = p + (lane << 2);
    __stcs(s, v.x);
    __stcs(s + 1, v.y);
    __stcs(s + 2, v.z);
    __stcs(s + 3, v.w);
}

__device__ __forceinline__ float4 gdn_ro_wide_load_f4(const float* p, int lane) noexcept {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        return reinterpret_cast<const float4*>(p)[lane];
    }
    const float* s = p + (lane << 2);
    return make_float4(s[0], s[1], s[2], s[3]);
}

// 256-thread (8 warps = 8 state columns/CTA) float4 + __ldcs streaming GDN read-only verify kernel:
//   - grid = dim3(v_heads * (DIM / 8), max_segs), block = dim3(256).
//   - Early-exits idle segment CTAs before pdl_wait() and triggers dependents after writes finish.
//   - Requires DIM == 128 and FP32 state. Uses float4 + __ldcs when state_base[sg] + state_off and qkv
//     are 16-byte aligned (the standard dmalloc + up64 path) and falls back cleanly to 4x scalar loads
//     if any device-side pointer is only 4-byte aligned.
template <int DIM = 128>
__global__ void __launch_bounds__(256)
q4_gdn_state_reg_segs_ro_wide_kernel(const float* qkv_, const float* decay_, const float* share_,
                                     const Q4StepIndirectMeta* __restrict__ d_meta,
                                     ptrdiff_t state_off, float* out_,
                                     int n_head, int k_heads) {
    static_assert(DIM == 128, "q4_gdn_state_reg_segs_ro_wide_kernel requires DIM == 128");
    const int sg = static_cast<int>(blockIdx.y);
    if (sg >= d_meta->n_gdn_segs) {
        strata::kernels::pdl_trigger();
        return;
    }
    const int m = static_cast<int>(d_meta->gdn_rows[sg]);
    if (m <= 0) {
        strata::kernels::pdl_trigger();
        return;
    }
    strata::kernels::pdl_wait();

    const float* STRATA_PDL_RESTRICT qkv = qkv_;
    const float* STRATA_PDL_RESTRICT decay = decay_;
    const float* STRATA_PDL_RESTRICT share = share_;
    float* out = out_;

    const int r0 = static_cast<int>(d_meta->gdn_first[sg]);
    const int h = static_cast<int>(blockIdx.x) >> 4;
    const int hk = h % k_heads;
    const int j = (static_cast<int>(blockIdx.x) & 15) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const size_t keys = static_cast<size_t>(DIM) * static_cast<size_t>(k_heads);
    const size_t d_inner = static_cast<size_t>(DIM) * static_cast<size_t>(n_head);
    const size_t row_n = 2u * keys + d_inner;
    const size_t mine = (static_cast<size_t>(h) * static_cast<size_t>(DIM) + static_cast<size_t>(j)) *
                        static_cast<size_t>(DIM);

    const float* col_ptr = d_meta->gdn_state_base[sg] + state_off + mine;
    float4 cv = gdn_ro_wide_load_f4_cs(col_ptr, lane);

    for (int lt = 0; lt < m; ++lt) {
        const int row = r0 + lt;
        const float* x = qkv + static_cast<size_t>(row) * row_n;
        const float4 qv = gdn_ro_wide_load_f4(x + static_cast<size_t>(hk) * static_cast<size_t>(DIM), lane);
        const float4 kv = gdn_ro_wide_load_f4(x + keys + static_cast<size_t>(hk) * static_cast<size_t>(DIM), lane);
        const float va = x[2u * keys + static_cast<size_t>(h) * static_cast<size_t>(DIM) + static_cast<size_t>(j)];
        const float da = decay[static_cast<size_t>(row) * static_cast<size_t>(n_head) + static_cast<size_t>(h)];
        const float sa = share[static_cast<size_t>(row) * static_cast<size_t>(n_head) + static_cast<size_t>(h)];
        float sk = fmaf(da * cv.x, kv.x, fmaf(da * cv.y, kv.y, fmaf(da * cv.z, kv.z, (da * cv.w) * kv.w)));
        sk = gdn_ro_wide_warp_sum(sk);
        const float delta = (va - sk) * sa;
        cv.x = fmaf(da, cv.x, kv.x * delta);
        cv.y = fmaf(da, cv.y, kv.y * delta);
        cv.z = fmaf(da, cv.z, kv.z * delta);
        cv.w = fmaf(da, cv.w, kv.w * delta);
        float o = fmaf(cv.x, qv.x, fmaf(cv.y, qv.y, fmaf(cv.z, qv.z, cv.w * qv.w)));
        o = gdn_ro_wide_warp_sum(o);
        if (lane == 0) {
            out[static_cast<size_t>(row) * d_inner + static_cast<size_t>(h) * static_cast<size_t>(DIM) +
                static_cast<size_t>(j)] = o;
        }
    }
    strata::kernels::pdl_trigger();
}

// 256-thread (8 warps = 8 state columns/CTA) float4 + __ldcs/__stcs streaming multi-layer GDN commit + conv tail:
//   - grid = dim3(state_blocks + conv_heads, n_layers, segs.n_segs), block = dim3(256),
//     where state_blocks = v_heads * (DIM / 8).
//   - Requires DIM == 128 and FP32 state. Uses float4 + __ldcs/__stcs when sbase + info.state_off and info.qkv
//     are 16-byte aligned and falls back cleanly to 4x scalar loads/stores if any device-side pointer is 4-byte aligned.
template <int DIM = 128>
__global__ void __launch_bounds__(256)
q4_gdn_commit_segs_all_layers_wide_kernel(const Q4BatchGdnRoLayer* __restrict__ layers, const Q4BatchCommitSegs segs,
                                          int n_head, int k_heads, int state_blocks) {
    static_assert(DIM == 128, "q4_gdn_commit_segs_all_layers_wide_kernel requires DIM == 128");
    const int sg = static_cast<int>(blockIdx.z);
    const int n_keep = segs.keep[sg];
    if (n_keep <= 0) return;
    const int r0 = segs.first[sg];
    const Q4BatchGdnRoLayer info = layers[blockIdx.y];
    float* const sbase = segs.state_base[sg];
    const int bx = static_cast<int>(blockIdx.x);
    if (bx >= state_blocks) {
        const int conv_heads = 2 * k_heads + n_head;
        const int conv_dim = conv_heads * DIM;
        const int cb = bx - state_blocks;
        if (cb >= conv_heads || static_cast<int>(threadIdx.x) >= DIM) return;
        const int c = cb * DIM + static_cast<int>(threadIdx.x);
        float* st = sbase + info.past_off + static_cast<size_t>(c) * 3u;
        float s0 = st[0], s1 = st[1], s2 = st[2];
        for (int step = 0; step < n_keep; ++step) {
            const float v =
                info.raw_qkv[static_cast<size_t>(r0 + step) * static_cast<size_t>(conv_dim) + static_cast<size_t>(c)];
            s0 = s1;
            s1 = s2;
            s2 = v;
        }
        st[0] = s0;
        st[1] = s1;
        st[2] = s2;
        return;
    }

    const int h = bx >> 4;
    const int hk = h % k_heads;
    const int j = (bx & 15) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const size_t keys = static_cast<size_t>(DIM) * static_cast<size_t>(k_heads);
    const size_t d_inner = static_cast<size_t>(DIM) * static_cast<size_t>(n_head);
    const size_t row_n = 2u * keys + d_inner;
    const size_t mine = (static_cast<size_t>(h) * static_cast<size_t>(DIM) + static_cast<size_t>(j)) *
                        static_cast<size_t>(DIM);

    float* col_ptr = sbase + info.state_off + mine;
    float4 cv = gdn_ro_wide_load_f4_cs(col_ptr, lane);

    for (int step = 0; step < n_keep; ++step) {
        const int row = r0 + step;
        const float* x = info.qkv + static_cast<size_t>(row) * row_n;
        const float4 kv = gdn_ro_wide_load_f4(x + keys + static_cast<size_t>(hk) * static_cast<size_t>(DIM), lane);
        const float va = x[2u * keys + static_cast<size_t>(h) * static_cast<size_t>(DIM) + static_cast<size_t>(j)];
        const float da = info.alpha[static_cast<size_t>(row) * static_cast<size_t>(n_head) + static_cast<size_t>(h)];
        const float sa = info.beta[static_cast<size_t>(row) * static_cast<size_t>(n_head) + static_cast<size_t>(h)];
        float sk = fmaf(da * cv.x, kv.x, fmaf(da * cv.y, kv.y, fmaf(da * cv.z, kv.z, (da * cv.w) * kv.w)));
        sk = gdn_ro_wide_warp_sum(sk);
        const float delta = (va - sk) * sa;
        cv.x = fmaf(da, cv.x, kv.x * delta);
        cv.y = fmaf(da, cv.y, kv.y * delta);
        cv.z = fmaf(da, cv.z, kv.z * delta);
        cv.w = fmaf(da, cv.w, kv.w * delta);
    }
    gdn_ro_wide_store_f4_cs(col_ptr, lane, cv);
}

}  // namespace strata::poly

#endif  // __CUDACC__ && CUDA
