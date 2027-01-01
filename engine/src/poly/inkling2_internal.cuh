// src/poly/inkling2_internal.cuh - shared device/launch helpers for Inkling 2 kernel shards
// (inkling2.cu, inkling2_attend.cu, inkling2_draft.cu).
#pragma once

#ifndef STRATA_Q81_FASTMATH_DIV
#define STRATA_Q81_FASTMATH_DIV 1
#endif
#include "bell.cuh"
#include "inkling2_kernels.hpp"
#include "poly_env.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !defined(__HIPCC__)
#include <cuda_fp8.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>
#if defined(__HIPCC__)
#include "strata/kernels/gfx_arch.hpp"
#endif

namespace strata::poly::ink_detail {

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }
using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;
inline int grid(size_t n, int per) { return (int) ((n + (size_t) per - 1) / (size_t) per); }

// A launch the driver refused leaves its error for whoever asks next: ask here, so that it names its kernel.
inline void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

#if defined(__HIPCC__)
// HIP has __ldcs and __ldcg for halves only.  The DSpark screen's are cache hints (a copy's words read once, the
// tiles' candidates from earlier launches), so on HIP they are plain loads.
template <typename T> __device__ __forceinline__ T __ldcs(const T* p) { return *p; }
template <typename T> __device__ __forceinline__ T __ldcg(const T* p) { return *p; }
#endif

constexpr int WARP = 32;   // the lanes a shuffle spans: a warp, or half of a 64-lane wavefront

// The warp's sum of x, in every lane.
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, WARP);
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o, WARP));
    return x;
}

// A controller's weight: F32, or BF16 (--loop-bf16) widened as bf16_to_f32() does it.
__device__ __forceinline__ float wval(const float* w, size_t i) { return w[i]; }
__device__ __forceinline__ float wval(const uint16_t* w, size_t i) { return __uint_as_float(uint32_t(w[i]) << 16); }

struct QB {   // a q8_1 block, as native_quantize_q8_1() writes it
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "q8_1 block");

// Value i of a row into its q8_1 blocks, native_quantize_q8_1_kernel's arithmetic; a warp's 32 lanes hold one block.
__device__ __forceinline__ void q8_put(QB* y, int i, float xi) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    y[i / 32].qs[i % 32] = q;
    if (i % 32 == 0) y[i / 32].ds = strata::kernels::q8_1_ds(d, sum);
}

// native_add_rms_norm_q8_1_kernel<blockDim>'s norm (no add) of a row x, a thread over its values, into y and q.
__device__ __forceinline__ void add_rms_q8(const float* x, const float* __restrict__ w, float* y, QB* q, int n,
                                           float eps, float* part) {
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = x[i];
        ss = __fmaf_rn(v, v, ss);
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) part[tid >> 5] = ss;
    __syncthreads();
    float sum = 0.0f;
    for (int k = 0; k < int(blockDim.x) / WARP; ++k) sum = __fadd_rn(sum, part[k]);
    __syncthreads();
    const float scale = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, float(n)), eps)));
    for (int i = tid; i < n; i += blockDim.x) {
        const float xi = __fmul_rn(__fmul_rn(x[i], scale), w[i]);
        y[i] = xi;
        q8_put(q, i, xi);
    }
}

constexpr int kNormHeld = 4;   // the values a thread of a norm keeps: sum_threads() gives it at most 4 below 4,096

// add_rms_q8() of the H values a thread holds (value h is the row's threadIdx.x + h * blockDim.x), the same arithmetic
template <int H>
__device__ __forceinline__ void add_rms_q8_held(const float (&v)[H], const float* __restrict__ w, float* y, QB* q,
                                                int n, float eps, float* part) {
    const int tid = threadIdx.x;
    float ss = 0.0f;
#pragma unroll
    for (int h = 0; h < H; ++h)
        if (tid + h * int(blockDim.x) < n) ss = __fmaf_rn(v[h], v[h], ss);
    ss = warp_sum(ss);
    if ((tid & 31) == 0) part[tid >> 5] = ss;
    __syncthreads();
    float sum = 0.0f;
    for (int k = 0; k < int(blockDim.x) / WARP; ++k) sum = __fadd_rn(sum, part[k]);
    __syncthreads();
    const float scale = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, float(n)), eps)));
#pragma unroll
    for (int h = 0; h < H; ++h) {
        const int i = tid + h * int(blockDim.x);
        if (i < n) {
            const float xi = __fmul_rn(__fmul_rn(v[h], scale), w[i]);
            y[i] = xi;
            q8_put(q, i, xi);
        }
    }
}

// The block's sum of x, the same in every thread: the warps' sums added in their order.  blockDim.x is a multiple
// of 32, and `part` has a float a warp.
__device__ __forceinline__ float block_sum(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / WARP; ++k) s += part[k];
    __syncthreads();   // part is free again
    return s;
}

__device__ __forceinline__ float block_max(float x, float* part) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o, WARP));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float m = part[0];
    for (int k = 1; k < int(blockDim.x) / WARP; ++k) m = fmaxf(m, part[k]);
    __syncthreads();
    return m;
}

// ---- the attention caches in FP8 E4M3 (InkAttn::kv8): a row the n_kv heads' dim codes, then a float scale a head,
// the head's largest magnitude over 448, so that its codes span E4M3's range ----
__device__ __forceinline__ size_t kv8_row(int n_kv, int dim) { return (size_t) n_kv * dim + (size_t) n_kv * 4; }

#if !defined(__HIPCC__)
__device__ __forceinline__ uint8_t e4m3_of(float x) { return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3); }
__device__ __forceinline__ float e4m3_val(uint8_t c) { return __half2float(__half(__nv_cvt_fp8_to_halfraw(c, __NV_E4M3))); }
#else
__device__ __forceinline__ uint8_t e4m3_of(float) { return 0; }   // (ink_kv8_ok() is false under HIP)
__device__ __forceinline__ float e4m3_val(uint8_t) { return 0.0f; }
#endif

// A head of dim values v (a thread's values those of i = tid, tid + blockDim.x, ...) into row `cell` of an FP8
// cache, head h of its n_kv.  Every thread of the block takes part (block_max()).
inline __device__ void kv8_store(const float* v, uint8_t* cache, long long cell, int n_kv, int dim, int h, float* part) {
    float a = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) a = fmaxf(a, fabsf(v[i]));
    a = block_max(a, part);
    const float sc = a > 0.0f ? a / 448.0f : 1.0f, inv = 1.0f / sc;
    uint8_t* row = cache + (size_t) cell * kv8_row(n_kv, dim);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) row[(size_t) h * dim + i] = e4m3_of(v[i] * inv);
    if (threadIdx.x == 0) reinterpret_cast<float*>(row + (size_t) n_kv * dim)[h] = sc;
}

// ---- the attention caches in Q8_0 (InkAttn::kvq8, --kv q8_0): a row the n_kv heads' dim int8 codes, then a half
// scale for each block of 32 values (n_kv * dim / 32 of them, in the codes' order), ink_kvq8_row() bytes.  A block's
// scale is its largest magnitude over 127 and a code round(x / scale), as llama.cpp's quantize_row_q8_0 makes them.
// A row's codes start 4-aligned (dp4a can read them as they lie) and its scales 2-aligned. ----
constexpr int kKvF16 = 0, kKvFp8 = 1, kKvQ8 = 2;   // the token kernels' cache formats (InkAttn::kv8, ::kvq8)
// ink_score_kernel() of a Q8_0 cache with InkAttn::int8_dot (STRATA_KV_INT8): a token that reads kInt8From keys or
// more takes its scores by __dp4a, its queries quantized to Q8_0 codes too; the other tokens kKvQ8's way
constexpr int kKvQ8Dot = 3;
// --kv q4_0 (InkAttn::kvq4): a row the n_kv heads' dim 4-bit codes, packed as ggml's block_q4_0 packs a block of 32
// (byte j value j's code in its low nibble and value j + 16's in its high), then a half scale for each block of 32
// values (a block's largest magnitude over 8, a code round(x / d) + 8).  ink_kvq4_row() bytes a row.
constexpr int kKvQ4 = 4;
constexpr int kInt8From = 32768;
__device__ __forceinline__ size_t kvq8_row(int n_kv, int dim) { return (size_t) n_kv * dim + (size_t) n_kv * dim / 16; }
__device__ __forceinline__ const uint16_t* kvq8_scales(const uint8_t* row, int n_kv, int dim) {
    return reinterpret_cast<const uint16_t*>(row + (size_t) n_kv * dim);
}
__device__ __forceinline__ size_t kvq4_row(int n_kv, int dim) { return (size_t) n_kv * dim / 2 + (size_t) n_kv * dim / 16; }
__device__ __forceinline__ const uint16_t* kvq4_scales(const uint8_t* row, int n_kv, int dim) {
    return reinterpret_cast<const uint16_t*>(row + (size_t) n_kv * dim / 2);
}
// A value's code in its block's 16 code bytes: byte p & 15, the low nibble when p < 16 else the high one.
__device__ __forceinline__ int kvq4_code(const uint8_t* blk, int p) {
    const int b = blk[p & 15];
    return (p < 16 ? b & 15 : b >> 4) - 8;
}

// kv8_store() for a Q8_0 cache.  A block's 32 values are one warp's in one pass (dim and blockDim.x multiples of 32),
// so a warp finds its block's largest magnitude by itself.
inline __device__ void kvq8_store(const float* v, uint8_t* cache, long long cell, int n_kv, int dim, int h) {
    uint8_t* row = cache + (size_t) cell * kvq8_row(n_kv, dim);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float x = v[i];
        float a = fabsf(x);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o, 32));
        const float d = a / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        reinterpret_cast<int8_t*>(row)[(size_t) h * dim + i] = (int8_t) roundf(x * id);
        if ((i & 31) == 0)
            reinterpret_cast<uint16_t*>(row + (size_t) n_kv * dim)[((size_t) h * dim + i) >> 5] =
                __half_as_ushort(__float2half(d));
    }
}

// kvq8_store() for a Q4_0 cache.  A warp's block of 32 values packs lane l's code with lane l + 16's in one byte
// (the shuffled exchange), so lanes 0-15 write the block's 16 code bytes.
inline __device__ void kvq4_store(const float* v, uint8_t* cache, long long cell, int n_kv, int dim, int h) {
    uint8_t* row = cache + (size_t) cell * kvq4_row(n_kv, dim);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float x = v[i];
        float a = fabsf(x);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o, 32));
        const float d = a / 8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const int q = min(15, max(0, (int) roundf(x * id) + 8));
        const int other = __shfl_xor_sync(0xffffffff, q, 16);
        if ((threadIdx.x & 31) < 16)
            row[(((size_t) h * dim + i) >> 5 << 4) + (threadIdx.x & 31)] = (uint8_t) (q | (other << 4));
        if ((i & 31) == 0)
            reinterpret_cast<uint16_t*>(row + (size_t) n_kv * dim / 2)[((size_t) h * dim + i) >> 5] =
                __half_as_ushort(__float2half(d));
    }
}

template <int KV>
__device__ __forceinline__ void kv_store(const float* v, void* cache, long long cell, int n_kv, int dim, int h,
                                         float* part) {
    if (KV == kKvFp8) kv8_store(v, (uint8_t*) cache, cell, n_kv, dim, h, part);
    else if (KV == kKvQ8) kvq8_store(v, (uint8_t*) cache, cell, n_kv, dim, h);
    else if (KV == kKvQ4) kvq4_store(v, (uint8_t*) cache, cell, n_kv, dim, h);
}

constexpr int kLaneHalves = 4;       // the most halves of a cache row's head a lane holds: heads of up to 128 values

// A lane's share of a head's row of the cache, which the warp reads side by side: n halves (2 or 4) of the row's
// 32 * n, as floats.  The rest of out is 0.
// lane_halves() of an FP8 cache: row `row`'s head g, its codes times its scale
__device__ __forceinline__ void lane_fp8(const void* cache, long long row, int n_kv, int dim, int g, int lane, int n,
                                         float* out) {
    const uint8_t* r = (const uint8_t*) cache + (size_t) row * kv8_row(n_kv, dim);
    const float sc = reinterpret_cast<const float*>(r + (size_t) n_kv * dim)[g];
    const uint8_t* p = r + (size_t) g * dim + lane * n;
#pragma unroll
    for (int c = 0; c < kLaneHalves; ++c) out[c] = c < n ? e4m3_val(p[c]) * sc : 0.0f;
}

// lane_halves() of a Q8_0 cache: row `row`'s head g, its codes times their block's scale (a lane's n values lie in
// one block)
__device__ __forceinline__ void lane_q8(const void* cache, long long row, int n_kv, int dim, int g, int lane, int n,
                                        float* out) {
    const uint8_t* r = (const uint8_t*) cache + (size_t) row * kvq8_row(n_kv, dim);
    const size_t at = (size_t) g * dim + lane * n;
    const float d = __half2float(__ushort_as_half(kvq8_scales(r, n_kv, dim)[at >> 5]));
    const int8_t* p = reinterpret_cast<const int8_t*>(r) + at;
#pragma unroll
    for (int c = 0; c < kLaneHalves; ++c) out[c] = c < n ? (float) p[c] * d : 0.0f;
}

// lane_halves() of a Q4_0 cache: row `row`'s head g, its 4-bit codes less 8 times their block's scale (a lane's n
// values lie in one block, as lane_q8's do)
__device__ __forceinline__ void lane_q4(const void* cache, long long row, int n_kv, int dim, int g, int lane, int n,
                                        float* out) {
    const uint8_t* r = (const uint8_t*) cache + (size_t) row * kvq4_row(n_kv, dim);
    const size_t at = (size_t) g * dim + lane * n;
    const float d = __half2float(__ushort_as_half(kvq4_scales(r, n_kv, dim)[at >> 5]));
    const uint8_t* blk = r + (at >> 5 << 4);
#pragma unroll
    for (int c = 0; c < kLaneHalves; ++c) out[c] = c < n ? (float) kvq4_code(blk, (int) (at & 31) + c) * d : 0.0f;
}

// A lane's n (2 or 4) codes of row `row`'s head g in a Q8_0 cache as one word for __dp4a (the rest of it 0), and
// their block's scale
__device__ __forceinline__ int lane_q8_codes(const void* cache, long long row, int n_kv, int dim, int g, int lane,
                                             int n, float* d) {
    const uint8_t* r = (const uint8_t*) cache + (size_t) row * kvq8_row(n_kv, dim);
    const size_t at = (size_t) g * dim + lane * n;
    *d = __half2float(__ushort_as_half(kvq8_scales(r, n_kv, dim)[at >> 5]));
    return n == 4 ? *reinterpret_cast<const int*>(r + at) : (int) *reinterpret_cast<const uint16_t*>(r + at);
}

__device__ __forceinline__ void lane_halves(const __half* head, int lane, int n, float* out) {
    const __half2* p = (const __half2*) (head + lane * n);
#pragma unroll
    for (int c = 0; c < kLaneHalves / 2; ++c) {
        float2 f = make_float2(0.0f, 0.0f);
        if (2 * c < n) f = __half22float2(p[c]);
        out[2 * c] = f.x;
        out[2 * c + 1] = f.y;
    }
}

}  // namespace strata::poly::ink_detail
