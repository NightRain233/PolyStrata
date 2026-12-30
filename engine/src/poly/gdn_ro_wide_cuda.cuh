// src/poly/gdn_ro_wide_cuda.cuh - Opt-in (STRATA_POLY_CUDA_GDN_RO_WIDE=1) CUDA float4 + streaming
// (__ldcs / __stcs) 256-thread GDN read-only verify & multi-layer commit kernels, bucketed
// indirect segment-grid policy for CUDA Graph replay safety, and opt-in 1-step Batch-MTP read-only
// GDN/PLE verify switch (STRATA_POLY_CUDA_GDN_RO_WIDE=bmtp|3).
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

/// Pure resolver honoring STRATA_CUDA_AUTOTUNE=0 atomic rollback and optional tier default.
inline constexpr bool resolve_cuda_gdn_ro_wide_env(const char* raw, bool autotune_enabled,
                                                   bool tier_default = false) noexcept {
    if (!autotune_enabled) return false;
    if (raw && *raw) return parse_cuda_gdn_ro_wide_env(raw);
    return tier_default;
}

/// Pure parser for STRATA_POLY_CUDA_GDN_RO_WIDE 1-step Batch-MTP read-only GDN/PLE verify token:
///   nullptr / "" / "1" / other -> -1 (defer to active_cuda_tier_defaults().cuda_bmtp_gdn_ro)
///   "bmtp" / "3" (ASCII case-insensitive) -> 1 (explicit ON; keeps cuda_gdn_ro_wide_enabled() false)
///   "nobmtp" / "0" (ASCII case-insensitive) -> 0 (explicit OFF)
inline int parse_cuda_bmtp_gdn_ro_env(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0') return -1;
    using strata::poly::env::detail::ieq_literal;
    if (ieq_literal(raw, "bmtp") || ieq_literal(raw, "3")) return 1;
    if (ieq_literal(raw, "nobmtp") || ieq_literal(raw, "0")) return 0;
    return -1;
}

/// Pure eligibility predicate for CUDA 1-step Batch-MTP read-only GDN/PLE verify in Engine::step() + Engine::keep_step().
/// Requires `any_guess` so all-1-row steps stay on the cheaper direct-write path (1R+1W, 0 snapshots, 0 restores).
inline constexpr bool compute_cuda_bmtp_gdn_ro_step_active(bool flag_on, bool stash_ready, bool has_guesses,
                                                           bool any_guess, bool is_multi, bool split,
                                                           bool has_next, bool has_pass, bool any_image,
                                                           int n_seqs, int total_rows, int max_seqs,
                                                           int max_rows) noexcept {
    if (!flag_on || !stash_ready || !has_guesses || !any_guess || is_multi || split || has_next ||
        has_pass || any_image) {
        return false;
    }
    if (max_seqs < 1 || max_rows < 1) return false;
    return n_seqs >= 1 && n_seqs <= max_seqs && total_rows >= 1 && total_rows <= max_rows;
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

inline void cuda_bmtp_gdn_ro_override(int mode) noexcept { (void) mode; }

inline bool cuda_bmtp_gdn_ro_enabled() noexcept { return false; }

#else

namespace detail {
inline std::atomic<int>& cuda_gdn_ro_wide_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
inline std::atomic<int>& cuda_bmtp_gdn_ro_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
inline const char* cuda_gdn_ro_wide_env_raw() noexcept {
    static const char* raw = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_GDN_RO_WIDE");
    return raw;
}
}  // namespace detail

/// Test override for STRATA_POLY_CUDA_GDN_RO_WIDE: -1 = read env, 0 = force OFF, 1 = force ON on CUDA.
inline void cuda_gdn_ro_wide_override(int mode) noexcept {
    detail::cuda_gdn_ro_wide_override_ref().store(mode, std::memory_order_relaxed);
}

/// True on CUDA when STRATA_POLY_CUDA_GDN_RO_WIDE=1 or tier-default active on verified sm120-96g-linux
/// (forced OFF atomically when STRATA_CUDA_AUTOTUNE=0), unless overridden via cuda_gdn_ro_wide_override().
inline bool cuda_gdn_ro_wide_enabled() noexcept {
    const int ov = detail::cuda_gdn_ro_wide_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    static const int env = []() noexcept {
        const char* v = detail::cuda_gdn_ro_wide_env_raw();
        if (!v) return -1;
        return parse_cuda_gdn_ro_wide_env(v) ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    return cuda_detail::active_cuda_tier_defaults().cuda_gdn_ro_wide;
}

/// Test override for 1-step Batch-MTP read-only GDN/PLE verify: -1 = read env / active tier default,
/// 0 = force OFF, 1 = force ON on CUDA.
inline void cuda_bmtp_gdn_ro_override(int mode) noexcept {
    detail::cuda_bmtp_gdn_ro_override_ref().store(mode, std::memory_order_relaxed);
}

/// True on CUDA when STRATA_POLY_CUDA_GDN_RO_WIDE=bmtp|3, or auto-promoted by
/// active_cuda_tier_defaults().cuda_bmtp_gdn_ro when unset/"1" (default OFF on all tiers;
/// always false on HIP/Metal/SYCL).
inline bool cuda_bmtp_gdn_ro_enabled() noexcept {
    const int ov = detail::cuda_bmtp_gdn_ro_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env_mode = parse_cuda_bmtp_gdn_ro_env(detail::cuda_gdn_ro_wide_env_raw());
    if (env_mode >= 0) return env_mode != 0;
    return cuda_detail::active_cuda_tier_defaults().cuda_bmtp_gdn_ro;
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

// 256-thread (8 warps = 8 state columns/CTA) float4 + __ldcs/__stcs 0-ULP FP32 Fused Lazy Commit + RO Verify:
//   - Loads state S ONCE via float4 + __ldcs.
//   - If d_meta->gdn_prev_keep[sg] > 0: advances S in registers over previous step's kept tokens from
//     `prev_slot` in 0-ULP identical FMA order to commit_wide, and stores committed S ONCE via float4 + __stcs.
//   - Immediately continues in the SAME cv registers over step t's `m` verify tokens from `cur_slot` and writes `out`.
//   - Single CUDA Graph handles both ping-pong slots (0<->1) and mixed prev_keep == 0 / > 0 segments.
template <int DIM = 128>
__global__ void __launch_bounds__(256)
q4_gdn_state_reg_segs_ro_lazy_commit_wide_kernel(const float* qkv_0_, const float* decay_0_, const float* share_0_,
                                                 size_t ro_slot_stride_f,
                                                 const Q4StepIndirectMeta* __restrict__ d_meta,
                                                 ptrdiff_t state_off, float* out_,
                                                 int n_head, int k_heads) {
    static_assert(DIM == 128, "q4_gdn_state_reg_segs_ro_lazy_commit_wide_kernel requires DIM == 128");
    const int sg = static_cast<int>(blockIdx.y);
    if (sg >= d_meta->n_gdn_segs) {
        strata::kernels::pdl_trigger();
        return;
    }
    const int m = static_cast<int>(d_meta->gdn_rows[sg]);
    const int n_keep = (ro_slot_stride_f > 0u) ? static_cast<int>(d_meta->gdn_prev_keep[sg]) : 0;
    if (m <= 0 && n_keep <= 0) {
        strata::kernels::pdl_trigger();
        return;
    }
    strata::kernels::pdl_wait();

    const float* STRATA_PDL_RESTRICT qkv_0 = qkv_0_;
    const float* STRATA_PDL_RESTRICT decay_0 = decay_0_;
    const float* STRATA_PDL_RESTRICT share_0 = share_0_;
    float* out = out_;

    const int h = static_cast<int>(blockIdx.x) >> 4;
    const int hk = h % k_heads;
    const int j = (static_cast<int>(blockIdx.x) & 15) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const size_t keys = static_cast<size_t>(DIM) * static_cast<size_t>(k_heads);
    const size_t d_inner = static_cast<size_t>(DIM) * static_cast<size_t>(n_head);
    const size_t row_n = 2u * keys + d_inner;
    const size_t mine = (static_cast<size_t>(h) * static_cast<size_t>(DIM) + static_cast<size_t>(j)) *
                        static_cast<size_t>(DIM);

    float* col_ptr = d_meta->gdn_state_base[sg] + state_off + mine;
    float4 cv = gdn_ro_wide_load_f4_cs(col_ptr, lane);

    if (n_keep > 0) {
        const size_t prev_off = d_meta->gdn_prev_ro_slot ? ro_slot_stride_f : 0u;
        const float* pqkv = qkv_0 + prev_off;
        const float* pdec = decay_0 + prev_off;
        const float* pshr = share_0 + prev_off;
        const int pr0 = static_cast<int>(d_meta->gdn_prev_first[sg]);
        for (int step = 0; step < n_keep; ++step) {
            const int row = pr0 + step;
            const float* x = pqkv + static_cast<size_t>(row) * row_n;
            const float4 kv = gdn_ro_wide_load_f4(x + keys + static_cast<size_t>(hk) * static_cast<size_t>(DIM), lane);
            const float va = x[2u * keys + static_cast<size_t>(h) * static_cast<size_t>(DIM) + static_cast<size_t>(j)];
            const float da = pdec[static_cast<size_t>(row) * static_cast<size_t>(n_head) + static_cast<size_t>(h)];
            const float sa = pshr[static_cast<size_t>(row) * static_cast<size_t>(n_head) + static_cast<size_t>(h)];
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

    if (m > 0) {
        const size_t cur_off = (ro_slot_stride_f > 0u && d_meta->gdn_ro_slot) ? ro_slot_stride_f : 0u;
        const float* cqkv = qkv_0 + cur_off;
        const float* cdec = decay_0 + cur_off;
        const float* cshr = share_0 + cur_off;
        const int r0 = static_cast<int>(d_meta->gdn_first[sg]);
        for (int lt = 0; lt < m; ++lt) {
            const int row = r0 + lt;
            const float* x = cqkv + static_cast<size_t>(row) * row_n;
            const float4 qv = gdn_ro_wide_load_f4(x + static_cast<size_t>(hk) * static_cast<size_t>(DIM), lane);
            const float4 kv = gdn_ro_wide_load_f4(x + keys + static_cast<size_t>(hk) * static_cast<size_t>(DIM), lane);
            const float va = x[2u * keys + static_cast<size_t>(h) * static_cast<size_t>(DIM) + static_cast<size_t>(j)];
            const float da = cdec[static_cast<size_t>(row) * static_cast<size_t>(n_head) + static_cast<size_t>(h)];
            const float sa = cshr[static_cast<size_t>(row) * static_cast<size_t>(n_head) + static_cast<size_t>(h)];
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
    }
    strata::kernels::pdl_trigger();
}

// 256-thread (8 warps = 8 state columns/CTA) float4 + __ldcs/__stcs streaming multi-layer GDN commit + conv tail:
//   - DO_STATE=true,  DO_CONV=true : grid.x = state_blocks + conv_heads, block = 256 (full commit)
//   - DO_STATE=false, DO_CONV=true : grid.x = conv_heads,                block = 128 (conv-only commit)
//   - DO_STATE=true,  DO_CONV=false: grid.x = state_blocks,              block = 256 (state-only flush)
template <int DIM = 128, bool DO_STATE = true, bool DO_CONV = true>
__global__ void __launch_bounds__(DO_STATE ? 256 : 128)
q4_gdn_commit_segs_all_layers_wide_kernel(const Q4BatchGdnRoLayer* __restrict__ layers, const Q4BatchCommitSegs segs,
                                          int n_head, int k_heads, int state_blocks) {
    static_assert(DIM == 128, "q4_gdn_commit_segs_all_layers_wide_kernel requires DIM == 128");
    static_assert(DO_STATE || DO_CONV, "at least one of DO_STATE or DO_CONV must be true");
    const int sg = static_cast<int>(blockIdx.z);
    const int n_keep = segs.keep[sg];
    if (n_keep <= 0) return;
    const int r0 = segs.first[sg];
    const Q4BatchGdnRoLayer info = layers[blockIdx.y];
    float* const sbase = segs.state_base[sg];
    const int bx = static_cast<int>(blockIdx.x);
    if constexpr (DO_CONV) {
        const bool is_conv = !DO_STATE || (bx >= state_blocks);
        if (is_conv) {
            const int conv_heads = 2 * k_heads + n_head;
            const int conv_dim = conv_heads * DIM;
            const int cb = DO_STATE ? (bx - state_blocks) : bx;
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
    }
    if constexpr (DO_STATE) {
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
}

}  // namespace strata::poly

#endif  // __CUDACC__ && CUDA
