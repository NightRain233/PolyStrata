// src/poly/muse_kernels_norm.cu - Dedicated Muse Glimmer 1.5 CUDA/HIP norm, fast head_norm_rope,
// and GPU token-embedding gather kernels.
//
// Extracted from kernels.cu to keep core kernels lean and modular. Zero raw env reads:
// fast_head_norm_rope reads active_cuda_tier_defaults().fast_head_norm_rope + C++ test override.
#define STRATA_Q81_FASTMATH_DIV 1
#include "muse_kernels.hpp"
#include "cuda_tier_query.hpp"
#if STRATA_POLY_MUSE_CUDA_KERNELS
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int kWarp = 32;

inline cudaStream_t cs(void* stream) noexcept { return static_cast<cudaStream_t>(stream); }

__device__ __forceinline__ int hip_xor_lane_i(int bits, int offset) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    if (offset == 1) return __builtin_amdgcn_mov_dpp(bits, 0xB1, 0xF, 0xF, false);
    if (offset == 2) return __builtin_amdgcn_mov_dpp(bits, 0x4E, 0xF, 0xF, false);
    if (offset == 4) return __builtin_amdgcn_update_dpp(bits, bits, 0x164, 0xF, 0xF, false);
    if (offset == 8) return __builtin_amdgcn_update_dpp(bits, bits, 0x168, 0xF, 0xF, false);
    if (offset == 16) return __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xFEDCBA98u, false, false);
    return __shfl_xor_sync(0xffffffffu, bits, offset, kWarp);
#else
    return __shfl_xor_sync(0xffffffffu, bits, offset, kWarp);
#endif
}

__device__ __forceinline__ float hip_xor_lane_f(float v, int offset) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    return __int_as_float(hip_xor_lane_i(__float_as_int(v), offset));
#else
    return __shfl_xor_sync(0xffffffffu, v, offset, kWarp);
#endif
}

__device__ __forceinline__ float warp_sum(float x) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    x += hip_xor_lane_f(x, 1);
    x += hip_xor_lane_f(x, 2);
    x += hip_xor_lane_f(x, 4);
    x += hip_xor_lane_f(x, 8);
    x += hip_xor_lane_f(x, 16);
    return x;
#else
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, kWarp);
    return x;
#endif
}

__device__ __forceinline__ float block_sum(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / kWarp; ++k) s += part[k];
    __syncthreads();
    return s;
}

// ---- Fast constant-table head_norm_rope kernels ----
// - Constant-memory host-precomputed double-rounded inv-freq table (zero device powf/exp2f/SFU, 0.5-ULP exact).
// - 1-warp (32-thread) zero-SMEM, zero-__syncthreads() fast paths for dim == 128:
//     * NoPE (n_rot == 0, Global layers)
//     * NORM adjacent pairs (n_rot == -128, SWA layers, float4 = 2 pairs/thread)
//     * NEOX half-split pairs (n_rot == 128, 2 float2s = 2 pairs/thread)
// - General pair-per-thread kernel with sincosf (half the trig calls, exact range reduction even at 128K).
struct RopeInvFreq64 {
    float f[64];
};

struct RopeInvFreq128 {
    float f[128];
};

inline const RopeInvFreq64& rope_inv_freq64(float theta_scale) noexcept {
    thread_local float cached_ts = 0.0f;
    thread_local bool cached_ok = false;
    thread_local RopeInvFreq64 tbl{};
    if (!cached_ok || !(cached_ts == theta_scale)) {
        const double d_ts = static_cast<double>(theta_scale);
        for (int j = 0; j < 64; ++j) {
            tbl.f[j] = static_cast<float>(std::pow(d_ts, static_cast<double>(j)));
        }
        cached_ts = theta_scale;
        cached_ok = true;
    }
    return tbl;
}

inline const RopeInvFreq128& rope_inv_freq128(float theta_scale) noexcept {
    thread_local float cached_ts = 0.0f;
    thread_local bool cached_ok = false;
    thread_local RopeInvFreq128 tbl{};
    if (!cached_ok || !(cached_ts == theta_scale)) {
        const double d_ts = static_cast<double>(theta_scale);
        for (int j = 0; j < 128; ++j) {
            tbl.f[j] = static_cast<float>(std::pow(d_ts, static_cast<double>(j)));
        }
        cached_ts = theta_scale;
        cached_ok = true;
    }
    return tbl;
}

template <bool ALIGNED16>
__device__ __forceinline__ float4 hnr_ld_f4(const float* p) {
    if constexpr (ALIGNED16) return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0], p[1], p[2], p[3]);
}

template <bool ALIGNED16>
__device__ __forceinline__ void hnr_st_f4(float* p, float4 v) {
    if constexpr (ALIGNED16) {
        *reinterpret_cast<float4*>(p) = v;
    } else {
        p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w;
    }
}

template <bool ALIGNED8>
__device__ __forceinline__ float2 hnr_ld_f2(const float* p) {
    if constexpr (ALIGNED8) return *reinterpret_cast<const float2*>(p);
    return make_float2(p[0], p[1]);
}

template <bool ALIGNED8>
__device__ __forceinline__ void hnr_st_f2(float* p, float2 v) {
    if constexpr (ALIGNED8) {
        *reinterpret_cast<float2*>(p) = v;
    } else {
        p[0] = v.x; p[1] = v.y;
    }
}

template <bool ALIGNED16>
__global__ void __launch_bounds__(32)
head_norm_rope_nope128_kernel(const float* __restrict__ x, int x_stride, const float* __restrict__ w,
                              float* __restrict__ y, float eps) {
    const int t = static_cast<int>(threadIdx.x);
    const float* xr = x + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(x_stride);
    float* yr = y + static_cast<size_t>(blockIdx.x) * 128u;

    const float4 xv = hnr_ld_f4<ALIGNED16>(xr + t * 4);
    float scale = 1.0f;
    if (eps >= 0.0f) {
        float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        ss = warp_sum(ss);
        scale = 1.0f / sqrtf(ss * (1.0f / 128.0f) + eps);
    }

    float4 out;
    if (w != nullptr) {
        const float4 wv = hnr_ld_f4<ALIGNED16>(w + t * 4);
        out.x = xv.x * scale * wv.x;
        out.y = xv.y * scale * wv.y;
        out.z = xv.z * scale * wv.z;
        out.w = xv.w * scale * wv.w;
    } else {
        out.x = xv.x * scale;
        out.y = xv.y * scale;
        out.z = xv.z * scale;
        out.w = xv.w * scale;
    }
    hnr_st_f4<ALIGNED16>(yr + t * 4, out);
}

template <bool ALIGNED16>
__global__ void __launch_bounds__(32)
head_norm_rope_norm128_kernel(const float* __restrict__ x, int x_stride, const float* __restrict__ w,
                              float* __restrict__ y, int heads, RopeInvFreq64 inv_f,
                              const float* __restrict__ freq, long long pos, float eps,
                              const int* __restrict__ axes, int sections,
                              const long long* __restrict__ at, int at_stride) {
    const int t = static_cast<int>(threadIdx.x);
    const float* xr = x + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(x_stride);
    float* yr = y + static_cast<size_t>(blockIdx.x) * 128u;

    const float4 xv = hnr_ld_f4<ALIGNED16>(xr + t * 4);
    float scale = 1.0f;
    if (eps >= 0.0f) {
        float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        ss = warp_sum(ss);
        scale = 1.0f / sqrtf(ss * (1.0f / 128.0f) + eps);
    }

    float a0 = xv.x * scale, a1 = xv.y * scale, b0 = xv.z * scale, b1 = xv.w * scale;
    if (w != nullptr) {
        const float4 wv = hnr_ld_f4<ALIGNED16>(w + t * 4);
        a0 *= wv.x; a1 *= wv.y; b0 *= wv.z; b1 *= wv.w;
    }

    const int tok = static_cast<int>(blockIdx.x) / heads;
    const float own = at_stride ? float(at[size_t(tok) * at_stride]) : float((at ? *at : pos) + tok);
    const int j0 = t * 2;
    const int j1 = j0 + 1;

    const float p0 = axes ? float(axes[size_t(tok) * 3 + (j0 % sections) % 3]) : own;
    const float turn0 = p0 * inv_f.f[j0];
    const float theta0 = freq ? (turn0 / freq[j0]) : turn0;
    float s0, c0;
    sincosf(theta0, &s0, &c0);

    const float p1 = axes ? float(axes[size_t(tok) * 3 + (j1 % sections) % 3]) : own;
    const float turn1 = p1 * inv_f.f[j1];
    const float theta1 = freq ? (turn1 / freq[j1]) : turn1;
    float s1, c1;
    sincosf(theta1, &s1, &c1);

    float4 out;
    out.x = a0 * c0 - a1 * s0;
    out.y = a0 * s0 + a1 * c0;
    out.z = b0 * c1 - b1 * s1;
    out.w = b0 * s1 + b1 * c1;
    hnr_st_f4<ALIGNED16>(yr + t * 4, out);
}

template <bool ALIGNED8>
__global__ void __launch_bounds__(32)
head_norm_rope_neox128_kernel(const float* __restrict__ x, int x_stride, const float* __restrict__ w,
                              float* __restrict__ y, int heads, RopeInvFreq64 inv_f,
                              const float* __restrict__ freq, long long pos, float eps,
                              const int* __restrict__ axes, int sections,
                              const long long* __restrict__ at, int at_stride) {
    const int t = static_cast<int>(threadIdx.x);
    const float* xr = x + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(x_stride);
    float* yr = y + static_cast<size_t>(blockIdx.x) * 128u;

    const float2 lo = hnr_ld_f2<ALIGNED8>(xr + t * 2);
    const float2 hi = hnr_ld_f2<ALIGNED8>(xr + 64 + t * 2);
    float scale = 1.0f;
    if (eps >= 0.0f) {
        float ss = lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y;
        ss = warp_sum(ss);
        scale = 1.0f / sqrtf(ss * (1.0f / 128.0f) + eps);
    }

    float a0 = lo.x * scale, b0 = lo.y * scale, a1 = hi.x * scale, b1 = hi.y * scale;
    if (w != nullptr) {
        const float2 wlo = hnr_ld_f2<ALIGNED8>(w + t * 2);
        const float2 whi = hnr_ld_f2<ALIGNED8>(w + 64 + t * 2);
        a0 *= wlo.x; b0 *= wlo.y; a1 *= whi.x; b1 *= whi.y;
    }

    const int tok = static_cast<int>(blockIdx.x) / heads;
    const float own = at_stride ? float(at[size_t(tok) * at_stride]) : float((at ? *at : pos) + tok);
    const int j0 = t * 2;
    const int j1 = j0 + 1;

    const float p0 = axes ? float(axes[size_t(tok) * 3 + (j0 % sections) % 3]) : own;
    const float turn0 = p0 * inv_f.f[j0];
    const float theta0 = freq ? (turn0 / freq[j0]) : turn0;
    float s0, c0;
    sincosf(theta0, &s0, &c0);

    const float p1 = axes ? float(axes[size_t(tok) * 3 + (j1 % sections) % 3]) : own;
    const float turn1 = p1 * inv_f.f[j1];
    const float theta1 = freq ? (turn1 / freq[j1]) : turn1;
    float s1, c1;
    sincosf(theta1, &s1, &c1);

    hnr_st_f2<ALIGNED8>(yr + t * 2,      make_float2(a0 * c0 - a1 * s0, b0 * c1 - b1 * s1));
    hnr_st_f2<ALIGNED8>(yr + 64 + t * 2, make_float2(a0 * s0 + a1 * c0, b0 * s1 + b1 * c1));
}

__global__ void head_norm_rope_fast_gen_kernel(const float* __restrict__ x, int x_stride, const float* __restrict__ w,
                                               float* __restrict__ y, int dim, int heads, int n_rot,
                                               float theta_scale, RopeInvFreq128 inv_f,
                                               const float* __restrict__ freq, long long pos, float eps,
                                               const int* __restrict__ axes, int sections,
                                               const long long* __restrict__ at, int at_stride) {
    __shared__ float part[8];
    const float* xr = x + size_t(blockIdx.x) * x_stride;
    float* yr = y + size_t(blockIdx.x) * dim;
    float scale = 1.0f;
    if (eps >= 0.0f) {
        float ss = 0.0f;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
        ss = block_sum(ss, part);
        scale = 1.0f / sqrtf(ss / float(dim) + eps);
    }
    const bool norm_pair = n_rot < 0;
    const int rot = norm_pair ? -n_rot : n_rot;
    const int half = rot / 2;
    if (half > 0) {
        const int tok = blockIdx.x / heads;
        const float own = at_stride ? float(at[size_t(tok) * at_stride]) : float((at ? *at : pos) + tok);
        for (int j = threadIdx.x; j < half; j += blockDim.x) {
            const int i0 = norm_pair ? (2 * j) : j;
            const int i1 = norm_pair ? (2 * j + 1) : (j + half);
            const float x0 = w ? xr[i0] * scale * w[i0] : xr[i0] * scale;
            const float x1 = w ? xr[i1] * scale * w[i1] : xr[i1] * scale;
            const float p = axes ? float(axes[size_t(tok) * 3 + (j % sections) % 3]) : own;
            const float turn = p * ((j < 128) ? inv_f.f[j] : powf(theta_scale, float(j)));
            const float theta = freq ? (turn / freq[j]) : turn;
            float s, c;
            sincosf(theta, &s, &c);
            yr[i0] = x0 * c - x1 * s;
            yr[i1] = x0 * s + x1 * c;
        }
    }
    for (int i = rot + threadIdx.x; i < dim; i += blockDim.x) {
        yr[i] = w ? xr[i] * scale * w[i] : xr[i] * scale;
    }
}

std::atomic<int> g_fast_head_norm_rope_override{-1};

#if STRATA_POLY_MUSE_CUDA_KERNELS
struct MuseQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(MuseQ81Block) == 36 && alignof(MuseQ81Block) == 4 && offsetof(MuseQ81Block, qs) == 4);

// Single-launch fused post-norm + residual add (+ optional strided DFlash2 tap store) + pre-norm (+ optional Q8_1 quantization) for Muse Glimmer:
//   r[row]   += rms_norm(y_in[row], w_post, post_eps)
//   tap[row]  = r[row]                  (only when tap_dst_ != nullptr, strided by tap_stride floats)
//   xn[row]   = rms_norm(r[row],    w_pre,  pre_eps)
//   xq[row]   = quantize_q8_1(xn[row])  (only when WRITE_Q8 == true)
// Eliminates cur_ HBM round-trip and collapses up to 4 launches into 1 (n_embd <= 8192, n_embd % 32 == 0).
template <bool WRITE_Q8>
__launch_bounds__(1024, 1)
__global__ void muse_post_add_pre_rms_norm_kernel(
    const float* y_in_, const float* __restrict__ w_post, float post_eps,
    float* r_, const float* __restrict__ w_pre, float pre_eps,
    float* xn_, MuseQ81Block* xq_, int n_embd,
    float* tap_dst_, int64_t tap_stride) {
    const float* STRATA_PDL_RESTRICT y_in = y_in_;
    float* STRATA_PDL_RESTRICT r = r_;
    float* STRATA_PDL_RESTRICT xn = xn_;

    __shared__ float s_post[32];
    __shared__ float s_pre[32];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = int(blockIdx.x);
    const size_t row_off = (size_t) row * (size_t) n_embd;
    float* STRATA_PDL_RESTRICT tap_row =
        tap_dst_ ? (tap_dst_ + (size_t) row * (size_t) tap_stride) : nullptr;

    // Prefetch constant norm weights before pdl_wait() so PDL overlaps them with the preceding GEMM.
    float wp[8], wr[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = k * 1024 + tid;
        if (i < n_embd) {
            wp[k] = w_post[i];
            wr[k] = w_pre[i];
        }
    }

    strata::kernels::pdl_wait();

    // Pass 1: load y_in into registers and compute post-norm inverse RMS.
    float v[8];
    float ss_post = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = k * 1024 + tid;
        if (i < n_embd) {
            const float yv = y_in[row_off + i];
            v[k] = yv;
            ss_post = __fmaf_rn(yv, yv, ss_post);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss_post += __shfl_xor_sync(0xffffffffu, ss_post, off);
    if (lane == 0) s_post[warp] = ss_post;
    __syncthreads();

    float sum_post = 0.0f;
#pragma unroll
    for (int w = 0; w < 32; ++w) sum_post = __fadd_rn(sum_post, s_post[w]);
    const float inv_post = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_post, float(n_embd)), post_eps)));

    // Pass 2: fuse post-norm + residual add into r[] (and optional DFlash2 tap_row) and compute pre-norm inverse RMS.
    float ss_pre = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = k * 1024 + tid;
        if (i < n_embd) {
            const float normed = __fmul_rn(__fmul_rn(v[k], inv_post), wp[k]);
            const float rn = __fadd_rn(r[row_off + i], normed);
            r[row_off + i] = rn;
            if (tap_row != nullptr) tap_row[i] = rn;
            v[k] = rn;
            ss_pre = __fmaf_rn(rn, rn, ss_pre);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss_pre += __shfl_xor_sync(0xffffffffu, ss_pre, off);
    if (lane == 0) s_pre[warp] = ss_pre;
    __syncthreads();

    float sum_pre = 0.0f;
#pragma unroll
    for (int w = 0; w < 32; ++w) sum_pre = __fadd_rn(sum_pre, s_pre[w]);
    const float inv_pre = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_pre, float(n_embd)), pre_eps)));

    // Allow dependent projection kernel to start prefetching constant weights while Pass 3 writes xn(/xq).
    strata::kernels::pdl_trigger();

    // Pass 3: write xn[] (and Q8_1 blocks when WRITE_Q8; n_embd % 32 == 0 => each active warp is 1 exact Q8_1 block).
    if constexpr (WRITE_Q8) {
        MuseQ81Block* STRATA_PDL_RESTRICT xq = xq_;
        MuseQ81Block* qr = xq + (size_t) row * (size_t) (n_embd / 32);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = k * 1024 + tid;
            if (i < n_embd) {
                const float xi = __fmul_rn(__fmul_rn(v[k], inv_pre), wr[k]);
                xn[row_off + i] = xi;
                float amax = fabsf(xi);
                float bsum = xi;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                    bsum += __shfl_xor_sync(0xffffffffu, bsum, off);
                }
                const float d = strata::kernels::q8_1_finite(amax / 127.0f);
                const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
                const int blk = i >> 5;
                qr[blk].qs[lane] = q;
                if (lane == 0) qr[blk].ds = strata::kernels::q8_1_ds(d, bsum);
            }
        }
    } else {
        (void) xq_;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = k * 1024 + tid;
            if (i < n_embd) {
                xn[row_off + i] = __fmul_rn(__fmul_rn(v[k], inv_pre), wr[k]);
            }
        }
    }
}

// Single-launch fused residual add (optional) + RMSNorm into FP32 `xn` (register-resident for n_embd <= 8192).
template <bool HAS_ADD>
__launch_bounds__(1024, 1)
__global__ void add_rms_norm_f32_reg_kernel(
    float* r_, const float* add_, const float* __restrict__ w, float* xn_, int n_embd, float eps) {
    float* STRATA_PDL_RESTRICT r = r_;
    const float* STRATA_PDL_RESTRICT add = add_;
    float* STRATA_PDL_RESTRICT xn = xn_;

    __shared__ float s_sum[32];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = int(blockIdx.x);
    const size_t row_off = (size_t) row * (size_t) n_embd;

    float wr[8];
    if (w != nullptr) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = k * 1024 + tid;
            if (i < n_embd) wr[k] = w[i];
        }
    }

    strata::kernels::pdl_wait();

    float v[8];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = k * 1024 + tid;
        if (i < n_embd) {
            float rn = r[row_off + i];
            if constexpr (HAS_ADD) {
                rn = __fadd_rn(rn, add[row_off + i]);
                r[row_off + i] = rn;
            }
            v[k] = rn;
            ss = __fmaf_rn(rn, rn, ss);
        }
    }
    if constexpr (!HAS_ADD) (void) add;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();

    float sum = 0.0f;
#pragma unroll
    for (int wb = 0; wb < 32; ++wb) sum = __fadd_rn(sum, s_sum[wb]);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, float(n_embd)), eps)));

    strata::kernels::pdl_trigger();

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = k * 1024 + tid;
        if (i < n_embd) {
            const float scaled = __fmul_rn(v[k], inv);
            xn[row_off + i] = (w != nullptr) ? __fmul_rn(scaled, wr[k]) : scaled;
        }
    }
}

// General fallback for n_embd > 8192 (still single launch).
template <bool HAS_ADD>
__launch_bounds__(1024, 1)
__global__ void add_rms_norm_f32_gen_kernel(
    float* r_, const float* add_, const float* __restrict__ w, float* xn_, int n_embd, float eps) {
    float* STRATA_PDL_RESTRICT r = r_;
    const float* STRATA_PDL_RESTRICT add = add_;
    float* STRATA_PDL_RESTRICT xn = xn_;

    __shared__ float s_sum[32];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = int(blockIdx.x);
    const size_t row_off = (size_t) row * (size_t) n_embd;

    strata::kernels::pdl_wait();

    float ss = 0.0f;
    for (int i = tid; i < n_embd; i += 1024) {
        float rn = r[row_off + i];
        if constexpr (HAS_ADD) {
            rn = __fadd_rn(rn, add[row_off + i]);
            r[row_off + i] = rn;
        }
        ss = __fmaf_rn(rn, rn, ss);
    }
    if constexpr (!HAS_ADD) (void) add;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();

    float sum = 0.0f;
#pragma unroll
    for (int wb = 0; wb < 32; ++wb) sum = __fadd_rn(sum, s_sum[wb]);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, float(n_embd)), eps)));

    strata::kernels::pdl_trigger();

    for (int i = tid; i < n_embd; i += 1024) {
        const float scaled = __fmul_rn(r[row_off + i], inv);
        xn[row_off + i] = (w != nullptr) ? __fmul_rn(scaled, w[i]) : scaled;
    }
}
#endif  // STRATA_POLY_MUSE_CUDA_KERNELS

// ---- GPU token embedding gather kernel ----
__constant__ int8_t kPolyEmbedIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

__constant__ float kPolyEmbedE2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__device__ __forceinline__ float poly_embed_ue4m3(uint8_t x) {
    const uint8_t ax = x & 0x7Fu;
    if (ax == 0u || ax == 0x7Fu) return 0.0f;
    const uint32_t e = (ax >> 3) & 0x0Fu;
    const uint32_t m = ax & 0x07u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ void poly_embed_k4_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__global__ void __launch_bounds__(256)
cuda_embed_gather_kernel(const uint8_t* __restrict__ tok_embd, uint32_t tok_type, size_t row_bytes,
                         uint64_t n_vocab, const int32_t* __restrict__ tokens, float* __restrict__ dst,
                         int n_embd, int streams, int rows, float scale) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= n_embd) return;

    for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
        const int32_t raw_tok = tokens[r];
        const uint64_t tok = (raw_tok >= 0 && static_cast<uint64_t>(raw_tok) < n_vocab)
                                 ? static_cast<uint64_t>(raw_tok)
                                 : 0ull;
        const uint8_t* row_ptr = tok_embd + static_cast<size_t>(tok) * row_bytes;
        float v = 0.0f;
        if (tok_type == 0u) {   // F32
            v = reinterpret_cast<const float*>(row_ptr)[i];
        } else if (tok_type == 1u) {   // F16
            v = __half2float(reinterpret_cast<const __half*>(row_ptr)[i]);
        } else if (tok_type == 30u) {   // BF16
            const uint16_t bits = reinterpret_cast<const uint16_t*>(row_ptr)[i];
            v = __uint_as_float(static_cast<uint32_t>(bits) << 16);
        } else if (tok_type == 2u) {   // Q4_0: 18 B / 32
            const uint8_t* blk = row_ptr + static_cast<size_t>(i >> 5) * 18u;
            const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8)));
            const int j = i & 31;
            const uint8_t b = blk[2 + (j & 15)];
            const int q = (j < 16) ? (b & 15) : (b >> 4);
            v = static_cast<float>(q - 8) * d;
        } else if (tok_type == 6u) {   // Q5_0: 22 B / 32
            const uint8_t* blk = row_ptr + static_cast<size_t>(i >> 5) * 22u;
            const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8)));
            const uint32_t qh = static_cast<uint32_t>(blk[2]) | (static_cast<uint32_t>(blk[3]) << 8) |
                                (static_cast<uint32_t>(blk[4]) << 16) | (static_cast<uint32_t>(blk[5]) << 24);
            const int j = i & 31;
            const int jl = j & 15;
            const uint8_t b = blk[6 + jl];
            const int lo4 = (j < 16) ? (b & 15) : (b >> 4);
            const int hi1 = (j < 16) ? (((qh >> jl) & 1u) << 4) : (((qh >> (jl + 16)) & 1u) << 4);
            v = static_cast<float>((lo4 | hi1) - 16) * d;
        } else if (tok_type == 8u) {   // Q8_0: 34 B / 32
            const uint8_t* blk = row_ptr + static_cast<size_t>(i >> 5) * 34u;
            const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8)));
            v = d * static_cast<float>(static_cast<int8_t>(blk[2 + (i & 31)]));
        } else if (tok_type == 12u) {   // Q4_K: 144 B / 256
            const uint8_t* blk = row_ptr + static_cast<size_t>(i >> 8) * 144u;
            const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8)));
            const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8)));
            const int rem = i & 255, sb = rem >> 5, l = rem & 31;
            uint8_t s0, m0;
            poly_embed_k4_scale_min(sb, blk + 4, s0, m0);
            const uint8_t b = blk[16 + 32 * (sb >> 1) + l];
            const int qv = (sb & 1) ? (b >> 4) : (b & 15);
            v = d * static_cast<float>(s0) * static_cast<float>(qv) - dmin * static_cast<float>(m0);
        } else if (tok_type == 13u) {   // Q5_K: 176 B / 256
            const uint8_t* blk = row_ptr + static_cast<size_t>(i >> 8) * 176u;
            const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8)));
            const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8)));
            const int rem = i & 255, sb = rem >> 5, l = rem & 31;
            uint8_t s0, m0;
            poly_embed_k4_scale_min(sb, blk + 4, s0, m0);
            const uint8_t b = blk[48 + 32 * (sb >> 1) + l];
            const uint8_t qh = blk[16 + l];
            const int qv = ((sb & 1) ? (b >> 4) : (b & 15)) + ((qh & (1u << sb)) ? 16 : 0);
            v = d * static_cast<float>(s0) * static_cast<float>(qv) - dmin * static_cast<float>(m0);
        } else if (tok_type == 14u) {   // Q6_K: 210 B / 256
            const uint8_t* blk = row_ptr + static_cast<size_t>(i >> 8) * 210u;
            const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(blk[208]) | (static_cast<uint16_t>(blk[209]) << 8)));
            const int rem = i & 255;
            const int half = rem >> 7;
            const int rem128 = rem & 127;
            const int q_grp = rem128 >> 5;
            const int l = rem128 & 31;
            const uint8_t* ql = blk + half * 64;
            const uint8_t* qh = blk + 128 + half * 32;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
            const int is = l >> 4;
            int q = 0;
            if (q_grp == 0)      q = ((ql[l] & 0xF)      | (((qh[l] >> 0) & 3) << 4)) - 32;
            else if (q_grp == 1) q = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            else if (q_grp == 2) q = ((ql[l] >> 4)       | (((qh[l] >> 4) & 3) << 4)) - 32;
            else                 q = ((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
            v = d * static_cast<float>(sc[is + q_grp * 2]) * static_cast<float>(q);
        } else if (tok_type == 20u) {   // IQ4_NL: 18 B / 32
            const uint8_t* blk = row_ptr + static_cast<size_t>(i >> 5) * 18u;
            const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8)));
            const int j = i & 31;
            const uint8_t b = blk[2 + (j & 15)];
            const int q = (j < 16) ? (b & 15) : (b >> 4);
            v = d * static_cast<float>(kPolyEmbedIq4Nl[q]);
        } else if (tok_type == 23u) {   // IQ4_XS: 136 B / 256
            const uint8_t* blk = row_ptr + static_cast<size_t>(i >> 8) * 136u;
            const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8)));
            const uint16_t sh = static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
            const int rem = i & 255, ib = rem >> 5, j = rem & 31;
            const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t b = blk[8 + ib * 16 + (j & 15)];
            const int q = (j < 16) ? (b & 15) : (b >> 4);
            v = dl * static_cast<float>(kPolyEmbedIq4Nl[q]);
        } else if (tok_type == 40u) {   // NVFP4: 36 B / 64
            const uint8_t* blk = row_ptr + static_cast<size_t>(i >> 6) * 36u;
            const int rem = i & 63, sb = rem >> 4, j = rem & 15;
            const float d = poly_embed_ue4m3(blk[sb]);
            const uint8_t b = blk[4 + sb * 8 + (j & 7)];
            const int q = (j < 8) ? (b & 15) : (b >> 4);
            v = d * kPolyEmbedE2M1[q];
        }
        if (scale != 1.0f) v *= scale;
        const size_t base = static_cast<size_t>(r) * static_cast<size_t>(streams) * static_cast<size_t>(n_embd) +
                            static_cast<size_t>(i);
        for (int s = 0; s < streams; ++s) {
            dst[base + static_cast<size_t>(s) * static_cast<size_t>(n_embd)] = v;
        }
    }
}

}  // namespace

// ---- Public Host API ----

bool fast_head_norm_rope_enabled() noexcept {
    const int ov = g_fast_head_norm_rope_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
#if STRATA_POLY_MUSE_CUDA_KERNELS
    return STRATA_CUDA_TIER_BOOL("fast_head_norm_rope");
#else
    return false;
#endif
}

void set_fast_head_norm_rope_for_test(int mode) noexcept {
    g_fast_head_norm_rope_override.store(mode, std::memory_order_relaxed);
}

void launch_head_norm_rope_fast(const float* x, int x_stride, const float* w, float* y, int dim, int heads, int n_rot,
                                float theta_scale, const float* freq, long long pos, int rows, float eps,
                                const int* axes, int sections, const long long* at, int at_stride, void* stream) {
    if (rows <= 0 || heads <= 0 || dim <= 0) return;
    const cudaStream_t st = cs(stream);
    const int n_blocks = rows * heads;
    if (dim == 128 && n_rot == 0) {
        const bool al16 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) & 15u) == 0u &&
                          (x_stride & 3) == 0 && (w == nullptr || (reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
        if (al16) head_norm_rope_nope128_kernel<true><<<n_blocks, 32, 0, st>>>(x, x_stride, w, y, eps);
        else      head_norm_rope_nope128_kernel<false><<<n_blocks, 32, 0, st>>>(x, x_stride, w, y, eps);
        return;
    }
    if (dim == 128 && n_rot == -128) {
        const bool al16 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) & 15u) == 0u &&
                          (x_stride & 3) == 0 && (w == nullptr || (reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
        const RopeInvFreq64& tbl = rope_inv_freq64(theta_scale);
        if (al16) {
            head_norm_rope_norm128_kernel<true><<<n_blocks, 32, 0, st>>>(
                x, x_stride, w, y, heads, tbl, freq, pos, eps, axes, sections, at, at_stride);
        } else {
            head_norm_rope_norm128_kernel<false><<<n_blocks, 32, 0, st>>>(
                x, x_stride, w, y, heads, tbl, freq, pos, eps, axes, sections, at, at_stride);
        }
        return;
    }
    if (dim == 128 && n_rot == 128) {
        const bool al8 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) & 7u) == 0u &&
                         (x_stride & 1) == 0 && (w == nullptr || (reinterpret_cast<uintptr_t>(w) & 7u) == 0u);
        const RopeInvFreq64& tbl = rope_inv_freq64(theta_scale);
        if (al8) {
            head_norm_rope_neox128_kernel<true><<<n_blocks, 32, 0, st>>>(
                x, x_stride, w, y, heads, tbl, freq, pos, eps, axes, sections, at, at_stride);
        } else {
            head_norm_rope_neox128_kernel<false><<<n_blocks, 32, 0, st>>>(
                x, x_stride, w, y, heads, tbl, freq, pos, eps, axes, sections, at, at_stride);
        }
        return;
    }
    const RopeInvFreq128& tbl128 = rope_inv_freq128(theta_scale);
    head_norm_rope_fast_gen_kernel<<<n_blocks, dim >= 256 ? 256 : 128, 0, st>>>(
        x, x_stride, w, y, dim, heads, n_rot, theta_scale, tbl128, freq, pos, eps, axes, sections, at, at_stride);
}

#if STRATA_POLY_MUSE_CUDA_KERNELS
void muse_post_add_pre_rms_norm_q8_1(const float* y_in, const float* w_post, float post_eps,
                                     float* r, const float* w_pre, float pre_eps,
                                     float* xn, void* xq_q8_1, int n_embd, int rows, void* stream,
                                     float* tap_dst, int64_t tap_stride) {
    if (rows <= 0) return;
    if (!y_in || !w_post || !r || !w_pre || !xn || !xq_q8_1 || n_embd <= 0 || n_embd > 8192 || (n_embd & 31) != 0) {
        throw std::invalid_argument("muse_post_add_pre_rms_norm_q8_1: invalid arguments or n_embd");
    }
    if (tap_dst != nullptr && tap_stride < int64_t(n_embd)) {
        throw std::invalid_argument("muse_post_add_pre_rms_norm_q8_1: tap_stride < n_embd");
    }
    auto* xq = static_cast<MuseQ81Block*>(xq_q8_1);
    strata::kernels::launch_pdl(muse_post_add_pre_rms_norm_kernel<true>, dim3((unsigned) rows), dim3(1024), 0,
                                cs(stream), y_in, w_post, post_eps, r, w_pre, pre_eps, xn, xq, n_embd,
                                tap_dst, tap_stride);
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
        throw std::runtime_error(std::string("muse_post_add_pre_rms_norm_q8_1: ") + cudaGetErrorString(err));
    }
}

void muse_post_add_pre_rms_norm_f32(const float* y_in, const float* w_post, float post_eps,
                                    float* r, const float* w_pre, float pre_eps,
                                    float* xn, int n_embd, int rows, void* stream,
                                    float* tap_dst, int64_t tap_stride) {
    if (rows <= 0) return;
    if (!y_in || !w_post || !r || !w_pre || !xn || n_embd <= 0 || n_embd > 8192 || (n_embd & 31) != 0) {
        throw std::invalid_argument("muse_post_add_pre_rms_norm_f32: invalid arguments or n_embd");
    }
    if (tap_dst != nullptr && tap_stride < int64_t(n_embd)) {
        throw std::invalid_argument("muse_post_add_pre_rms_norm_f32: tap_stride < n_embd");
    }
    strata::kernels::launch_pdl(muse_post_add_pre_rms_norm_kernel<false>, dim3((unsigned) rows), dim3(1024), 0,
                                cs(stream), y_in, w_post, post_eps, r, w_pre, pre_eps, xn,
                                static_cast<MuseQ81Block*>(nullptr), n_embd, tap_dst, tap_stride);
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
        throw std::runtime_error(std::string("muse_post_add_pre_rms_norm_f32: ") + cudaGetErrorString(err));
    }
}

void add_rms_norm_f32(float* r, const float* add, const float* w, float* xn, int n_embd, int rows, float eps,
                      void* stream) {
    if (rows <= 0) return;
    if (!r || !xn || n_embd <= 0) {
        throw std::invalid_argument("add_rms_norm_f32: invalid arguments");
    }
    if (n_embd <= 8192) {
        if (add != nullptr) {
            strata::kernels::launch_pdl(add_rms_norm_f32_reg_kernel<true>, dim3((unsigned) rows), dim3(1024), 0,
                                        cs(stream), r, add, w, xn, n_embd, eps);
        } else {
            strata::kernels::launch_pdl(add_rms_norm_f32_reg_kernel<false>, dim3((unsigned) rows), dim3(1024), 0,
                                        cs(stream), r, add, w, xn, n_embd, eps);
        }
    } else {
        if (add != nullptr) {
            strata::kernels::launch_pdl(add_rms_norm_f32_gen_kernel<true>, dim3((unsigned) rows), dim3(1024), 0,
                                        cs(stream), r, add, w, xn, n_embd, eps);
        } else {
            strata::kernels::launch_pdl(add_rms_norm_f32_gen_kernel<false>, dim3((unsigned) rows), dim3(1024), 0,
                                        cs(stream), r, add, w, xn, n_embd, eps);
        }
    }
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
        throw std::runtime_error(std::string("add_rms_norm_f32: ") + cudaGetErrorString(err));
    }
}
#endif  // STRATA_POLY_MUSE_CUDA_KERNELS

bool cuda_embed_gather_type_supported(uint32_t tok_type, int n_embd) noexcept {
    if (n_embd <= 0) return false;
    switch (tok_type) {
    case 0u: case 1u: case 30u:
        return true;
    case 2u: case 6u: case 8u: case 20u:
        return (n_embd & 31) == 0;
    case 40u:
        return (n_embd & 63) == 0;
    case 12u: case 13u: case 14u: case 23u:
        return (n_embd & 255) == 0;
    default:
        return false;
    }
}

void cuda_embed_gather(const void* tok_embd_dev, uint32_t tok_type, size_t row_bytes, uint64_t n_vocab,
                       const int32_t* d_tokens, float* dst, int n_embd, int streams, int rows, float scale,
                       void* stream) {
    if (rows <= 0) return;
    if (!tok_embd_dev || !d_tokens || !dst || streams < 1 || !cuda_embed_gather_type_supported(tok_type, n_embd)) {
        throw std::invalid_argument("cuda_embed_gather: invalid arguments or unsupported tok_type");
    }
    const dim3 grid(static_cast<unsigned>((n_embd + 255) / 256), static_cast<unsigned>(std::min(rows, 65535)));
    cuda_embed_gather_kernel<<<grid, 256, 0, cs(stream)>>>(
        static_cast<const uint8_t*>(tok_embd_dev), tok_type, row_bytes, n_vocab, d_tokens, dst,
        n_embd, streams, rows, scale);
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
        throw std::runtime_error(std::string("cuda_embed_gather: ") + cudaGetErrorString(err));
    }
}

}  // namespace strata::poly
