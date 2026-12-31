// src/poly/qwen4_rope_bf16_fast.cu - Token-level warp-per-head BF16 RMSNorm + RoPE (0-ULP bit-exact
// with kernels.cu::head_norm_rope_kernel<false>, LOCAL:0, 0 spills).
//
// For dim == 256 (Qwen4 Q heads=16 / K heads=2, n_rot=64), launches 1 CTA per token instead of
// rows * heads CTAs, computing powf/cosf/sinf once per token into shared memory and caching w[256]
// across all heads, eliminating 32x redundant transcendental calls on Q (4x on K) and 16x norm-weight
// re-reads. Each warp processes one head using the exact 8-chunk warp_sum(16,8,4,2,1) reduction order
// and exact FMA pairing of head_norm_rope_kernel<false> for 0-ULP bit-exact FP32 parity without any
// per-head barrier.
#include "qwen4_kernels.hpp"
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
#include "qwen4_cu_common.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::poly {
using namespace qwen4_cu_detail;
namespace {

template <bool HALF32>
__global__ void __launch_bounds__(256)
q4_head_norm_rope_bf16_dim256_kernel(const uint16_t* __restrict__ x, int x_stride, const float* __restrict__ w,
                                     float* __restrict__ y, int heads, [[maybe_unused]] int n_rot, float theta_scale,
                                     const float* __restrict__ freq, long long pos, float eps,
                                     const int32_t* __restrict__ axes, int sections,
                                     const long long* __restrict__ at) {
    constexpr int kCosCap = HALF32 ? 32 : 128;
    __shared__ float s_cos[kCosCap];
    __shared__ float s_sin[kCosCap];
    __shared__ float s_w[256];

    const int tid = static_cast<int>(threadIdx.x);
    const int tok = static_cast<int>(blockIdx.x);
    const int bdim = static_cast<int>(blockDim.x);

    // Issue w[0..255] loads before powf/cosf/sinf so norm-weight latency overlaps with SFU work.
    if (w) {
        for (int i = tid; i < 256; i += bdim) {
            s_w[i] = w[i];
        }
    }
    if constexpr (HALF32) {
        if (tid < 32) {
            const float own = float((at ? *at : pos) + tok);
            const float p =
                axes ? float(axes[static_cast<size_t>(tok) * 3u + static_cast<size_t>((tid % sections) % 3)]) : own;
            const float turn = p * powf(theta_scale, float(tid));
            const float theta = freq ? (turn / freq[tid]) : turn;
            s_cos[tid] = cosf(theta);
            s_sin[tid] = sinf(theta);
        }
    } else {
        const int half = n_rot >> 1;
        if (tid < half) {
            const float own = float((at ? *at : pos) + tok);
            for (int j = tid; j < half; j += bdim) {
                const float p =
                    axes ? float(axes[static_cast<size_t>(tok) * 3u + static_cast<size_t>((j % sections) % 3)]) : own;
                const float turn = p * powf(theta_scale, float(j));
                const float theta = freq ? (turn / freq[j]) : turn;
                s_cos[j] = cosf(theta);
                s_sin[j] = sinf(theta);
            }
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warps = bdim >> 5;
    const size_t tok_head_base = static_cast<size_t>(tok) * static_cast<size_t>(heads);

    for (int h = warp; h < heads; h += warps) {
        const size_t row_idx = tok_head_base + static_cast<size_t>(h);
        const uint16_t* xr = x + row_idx * static_cast<size_t>(x_stride);
        float* yr = y + row_idx * 256u;

        // Load all 8 coalesced 64B BF16 slices into registers before reduction to overlap LDG latency.
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            v[k] = __uint_as_float(static_cast<uint32_t>(xr[k * 32 + lane]) << 16);
        }

        // Exact 0-ULP RMSNorm reduction matching head_norm_rope_kernel<false> (dim=256, blockDim=256):
        // warp k reduces xr[k*32 + 0..31]^2 via warp_sum(16,8,4,2,1), then sums k = 0..7 in ascending order.
        float scale = 1.0f;
        if (eps >= 0.0f) {
            float ss = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                ss += warp_sum(v[k] * v[k]);
            }
            scale = 1.0f / sqrtf(__fadd_rn(__fmul_rn(ss, 1.0f / 256.0f), eps));
        }

        // Match head_norm_rope_kernel<false>'s exact FMA contraction order:
        //   x0 * cosf(theta) - x1 * sinf(theta) -> fmaf(-x1, s, __fmul_rn(x0, c))
        //   x0 * sinf(theta) + x1 * cosf(theta) -> fmaf( x1, c, __fmul_rn(x0, s))
        if constexpr (HALF32) {
            // Qwen4 hot path (n_rot == 64): v[0] and v[1] are already register-resident on matching lanes.
            const float x0 = w ? (v[0] * scale * s_w[lane]) : (v[0] * scale);
            const float x1 = w ? (v[1] * scale * s_w[32 + lane]) : (v[1] * scale);
            const float c = s_cos[lane];
            const float s = s_sin[lane];
            yr[lane] = fmaf(-x1, s, __fmul_rn(x0, c));
            yr[32 + lane] = fmaf(x1, c, __fmul_rn(x0, s));
#pragma unroll
            for (int k = 2; k < 8; ++k) {
                const int idx = k * 32 + lane;
                yr[idx] = w ? (v[k] * scale * s_w[idx]) : (v[k] * scale);
            }
        } else {
            const int half = n_rot >> 1;
            for (int j = lane; j < half; j += 32) {
                const float v0 = __uint_as_float(static_cast<uint32_t>(xr[j]) << 16);
                const float v1 = __uint_as_float(static_cast<uint32_t>(xr[j + half]) << 16);
                const float x0 = w ? (v0 * scale * s_w[j]) : (v0 * scale);
                const float x1 = w ? (v1 * scale * s_w[j + half]) : (v1 * scale);
                const float c = s_cos[j];
                const float s = s_sin[j];
                yr[j] = fmaf(-x1, s, __fmul_rn(x0, c));
                yr[j + half] = fmaf(x1, c, __fmul_rn(x0, s));
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int idx = k * 32 + lane;
                if (idx >= n_rot) {
                    yr[idx] = w ? (v[k] * scale * s_w[idx]) : (v[k] * scale);
                }
            }
        }
    }
}

// Generic fallback for dim != 256 or unsupported n_rot (matches kernels.cu::head_norm_rope_kernel<false>, LOCAL:0).
__global__ void __launch_bounds__(256)
q4_head_norm_rope_bf16_generic_kernel(const uint16_t* __restrict__ x, int x_stride, const float* __restrict__ w,
                                      float* __restrict__ y, int dim, int heads, int n_rot, float theta_scale,
                                      const float* __restrict__ freq, long long pos, float eps,
                                      const int32_t* __restrict__ axes, int sections,
                                      const long long* __restrict__ at) {
    __shared__ float part[8];
    const uint16_t* xr = x + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(x_stride);
    float* yr = y + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(dim);
    float scale = 1.0f;
    if (eps >= 0.0f) {
        float ss = 0.0f;
        for (int i = static_cast<int>(threadIdx.x); i < dim; i += static_cast<int>(blockDim.x)) {
            const float v = __uint_as_float(static_cast<uint32_t>(xr[i]) << 16);
            ss += v * v;
        }
        ss = warp_sum(ss);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
        __syncthreads();
        ss = 0.0f;
        for (int k = 0; k < static_cast<int>(blockDim.x) / 32; ++k) ss += part[k];
        __syncthreads();
        scale = 1.0f / sqrtf(ss / float(dim) + eps);
    }
    const int tok = static_cast<int>(blockIdx.x) / heads;
    const float own = float((at ? *at : pos) + tok);
    const bool norm_pair = n_rot < 0;
    const int rot = norm_pair ? -n_rot : n_rot;
    const int half = rot / 2;
    for (int i = static_cast<int>(threadIdx.x); i < dim; i += static_cast<int>(blockDim.x)) {
        if (i >= rot) {
            const float vi = __uint_as_float(static_cast<uint32_t>(xr[i]) << 16);
            yr[i] = w ? vi * scale * w[i] : vi * scale;
            continue;
        }
        const int j = norm_pair ? (i >> 1) : (i < half ? i : i - half);
        const bool first = norm_pair ? ((i & 1) == 0) : (i < half);
        const int i0 = norm_pair ? (2 * j) : j;
        const int i1 = norm_pair ? (2 * j + 1) : (j + half);
        const float p = axes ? float(axes[static_cast<size_t>(tok) * 3 + (j % sections) % 3]) : own;
        const float turn = p * powf(theta_scale, float(j));
        const float theta = freq ? turn / freq[j] : turn;
        const float v0 = __uint_as_float(static_cast<uint32_t>(xr[i0]) << 16);
        const float v1 = __uint_as_float(static_cast<uint32_t>(xr[i1]) << 16);
        const float x0 = w ? v0 * scale * w[i0] : v0 * scale;
        const float x1 = w ? v1 * scale * w[i1] : v1 * scale;
        yr[i] = first ? x0 * cosf(theta) - x1 * sinf(theta) : x0 * sinf(theta) + x1 * cosf(theta);
    }
}

}  // namespace

void q4_head_norm_rope_bf16(const uint16_t* x_bf16, int x_stride, const float* w, float* y, int dim, int heads,
                            int n_rot, float theta_scale, int64_t pos, int rows, float eps, void* stream,
                            const float* freq, const int32_t* axes, int sections, const long long* at) {
    if (rows <= 0 || heads <= 0) return;
    if (dim == 256 && n_rot > 0 && (n_rot & 1) == 0 && n_rot <= 256) {
        const int warps = (heads < 8) ? heads : 8;
        if (n_rot == 64) {
            q4_head_norm_rope_bf16_dim256_kernel<true><<<static_cast<unsigned>(rows), warps * 32, 0, cs(stream)>>>(
                x_bf16, x_stride, w, y, heads, n_rot, theta_scale, freq, static_cast<long long>(pos), eps,
                axes, sections, at);
        } else {
            q4_head_norm_rope_bf16_dim256_kernel<false><<<static_cast<unsigned>(rows), warps * 32, 0, cs(stream)>>>(
                x_bf16, x_stride, w, y, heads, n_rot, theta_scale, freq, static_cast<long long>(pos), eps,
                axes, sections, at);
        }
        launched("q4_head_norm_rope_bf16");
        return;
    }
    q4_head_norm_rope_bf16_generic_kernel<<<static_cast<unsigned>(static_cast<size_t>(rows) * static_cast<size_t>(heads)),
                                            dim >= 256 ? 256 : 128, 0, cs(stream)>>>(
        x_bf16, x_stride, w, y, dim, heads, n_rot, theta_scale, freq, static_cast<long long>(pos), eps,
        axes, sections, at);
    launched("q4_head_norm_rope_bf16");
}

}  // namespace strata::poly
#endif
