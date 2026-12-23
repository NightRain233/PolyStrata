// src/poly/qwen4_qsa_idx_f16.cu - Opt-in native FP16 QSA indexer idx_pool storage & scoring for CUDA/HIP.
//
// Activated only when STRATA_POLY_IDX_POOL_FP16=1 (default OFF). Halves QSA idx_pool VRAM footprint and
// scoring bandwidth while preserving FP32 block-mean + RMSNorm + RoPE + scoring arithmetic.
// Pure CUDA/HIP C++ (no CUDA-only inline PTX) so CUDA and wave32 HIP build identically.
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

#include "qwen4_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int WARP = 32;
constexpr int kIdxRawRing = 32;

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }
inline int grid_div(size_t n, int per) { return (int) ((n + (size_t) per - 1) / (size_t) per); }

void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
__device__ __forceinline__ int q4_xor_lane_i(int v, int offset) {
    if (offset == 1) return __builtin_amdgcn_mov_dpp(v, 0xB1, 0xF, 0xF, false);
    if (offset == 2) return __builtin_amdgcn_mov_dpp(v, 0x4E, 0xF, 0xF, false);
    if (offset == 4) return __builtin_amdgcn_update_dpp(v, v, 0x164, 0xF, 0xF, false);
    if (offset == 8) return __builtin_amdgcn_update_dpp(v, v, 0x168, 0xF, 0xF, false);
    if (offset == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, false);
    return __shfl_xor_sync(0xffffffffu, v, offset, WARP);
}

__device__ __forceinline__ float q4_xor_lane_f(float v, int offset) {
    return __int_as_float(q4_xor_lane_i(__float_as_int(v), offset));
}
#endif

__device__ __forceinline__ float warp_sum(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    v += q4_xor_lane_f(v, 1);
    v += q4_xor_lane_f(v, 2);
    v += q4_xor_lane_f(v, 4);
    v += q4_xor_lane_f(v, 8);
    v += q4_xor_lane_f(v, 16);
    return v;
#else
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, WARP);
    return v;
#endif
}

// Clamped FP32 -> IEEE FP16 (round-to-nearest-even) matching host f32_to_idx_f16() in qwen4.cpp.
__device__ __forceinline__ uint16_t q4_f32_to_idx_f16(float x) {
    if (isnan(x)) return 0x7E00u;
    constexpr float kF16Max = 65504.0f;
    const float clamped = x < -kF16Max ? -kF16Max : (x > kF16Max ? kF16Max : x);
    return __half_as_ushort(__float2half_rn(clamped));
}

// Vectorized 4 x FP16 (64-bit) load -> float4 via 2 x __half22float2.
__device__ __forceinline__ float4 q4_load_f16_4(const uint16_t* p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
    const float2 f0 = __half22float2(h2[0]);
    const float2 f1 = __half22float2(h2[1]);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Block-mean + RMSNorm + IMRoPE in FP32 (identical math to pool_and_rope_block in qwen4.cu), storing FP16.
__device__ __forceinline__ void pool_and_rope_block_f16(
        const float* __restrict__ raw_cur, const float* __restrict__ raw_ring,
        const float* __restrict__ w_k_norm, uint16_t* __restrict__ dst_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long p_end, long long p0, long long turn_first, const int32_t* block_axis3,
        float eps, float* s_vec, float* s_part) {
    const int d = threadIdx.x;
    float sum = 0.0f;
    for (int k = 0; k < idx_block; ++k) {
        const long long pk = p_end - (idx_block - 1 - k);
        const float* src = (pk >= p0)
            ? (raw_cur + (size_t) (pk - p0) * idx_dim)
            : (raw_ring + (size_t) (pk & (kIdxRawRing - 1)) * idx_dim);
        sum += src[d];
    }
    const float m = sum * (1.0f / float(idx_block));
    float ss = m * m;
    const int lane = d & 31, warp = d >> 5;
    ss = warp_sum(ss);
    if (lane == 0) s_part[warp] = ss;
    __syncthreads();
    const int n_warps = idx_dim >> 5;
    float total_ss = 0.0f;
    for (int w = 0; w < n_warps; ++w) total_ss += s_part[w];
    const float inv = rsqrtf(total_ss / float(idx_dim) + eps);
    s_vec[d] = m * inv * w_k_norm[d];
    __syncthreads();

    const int half = n_rot >> 1;
    if (d < half) {
        const float rp = block_axis3 ? float(block_axis3[(d % sections) % 3]) : float(turn_first);
        const float theta = rp * powf(theta_scale, float(d));
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = s_vec[d], x1 = s_vec[d + half];
        dst_pool[d] = q4_f32_to_idx_f16(x0 * c - x1 * s);
        dst_pool[d + half] = q4_f32_to_idx_f16(x0 * s + x1 * c);
    } else if (d >= n_rot) {
        dst_pool[d] = q4_f32_to_idx_f16(s_vec[d]);
    }
}

// Small batch (rows <= kIdxRawRing - idx_block): pools completed blocks and updates raw ring in one race-free launch.
__global__ void q4_idx_store_pool_f16_small_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        float* __restrict__ idx_raw_ring, uint16_t* __restrict__ idx_pool_f16,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long pos, long long turn0, float eps, const long long* __restrict__ at,
        const int32_t* __restrict__ block_axes) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    const long long p0 = at ? at[0] : pos;
    const long long t0 = at ? at[1] : turn0;
    const long long p = p0 + t;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = t0 + t - (idx_block - 1);
        const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
        pool_and_rope_block_f16(idx_kraw, idx_raw_ring, w_k_norm, idx_pool_f16 + (size_t) b * idx_dim,
                                idx_dim, idx_block, n_rot, theta_scale, sections,
                                p, p0, turn_first, ax, eps, s_vec, s_part);
    }
    idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
}

// Large batch (rows > kIdxRawRing - idx_block): step 1 pools completed blocks without mutating raw ring.
__global__ void q4_idx_pool_only_f16_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const float* __restrict__ idx_raw_ring, uint16_t* __restrict__ idx_pool_f16,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long pos, long long turn0, float eps, const int32_t* __restrict__ block_axes) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const long long p = pos + t;
    if (p % idx_block != idx_block - 1) return;
    const long long b = p / idx_block;
    const long long turn_first = turn0 + t - (idx_block - 1);
    const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
    pool_and_rope_block_f16(idx_kraw, idx_raw_ring, w_k_norm, idx_pool_f16 + (size_t) b * idx_dim,
                            idx_dim, idx_block, n_rot, theta_scale, sections,
                            p, pos, turn_first, ax, eps, s_vec, s_part);
}

// Large batch step 2: saves the last min(rows, idx_block - 1) raw keys into idx_raw_ring.
__global__ void q4_idx_save_tail_f16_kernel(
        const float* __restrict__ idx_kraw, float* __restrict__ idx_raw_ring,
        int idx_dim, int idx_block, long long pos, int rows) {
    const int d = threadIdx.x;
    const int keep = rows < (idx_block - 1) ? rows : (idx_block - 1);
    const int first = rows - keep;
    for (int t = first; t < rows; ++t) {
        const long long p = pos + t;
        idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
    }
}

__global__ void q4_idx_store_pool_seqs_f16_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const Q4IdxSeqsF16 seqs, const long long* __restrict__ at,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections, float eps) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int r = blockIdx.x;
    const int d = threadIdx.x;
    const long long p = at[2 * r];
    const long long trn = at[2 * r + 1];
    float* ring = seqs.raw_ring[r];
    // Walk back to the first row of this sequence's contiguous segment so pool_and_rope_block_f16 reads all
    // in-flight rows from read-only idx_kraw (zero race with sibling blocks writing raw_ring).
    int r0 = r;
    while (r0 > 0 && seqs.raw_ring[r0 - 1] == ring) --r0;
    const long long p0 = at[2 * r0];
    const float* raw_cur = idx_kraw + (size_t) r0 * idx_dim;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = trn - (idx_block - 1);
        pool_and_rope_block_f16(raw_cur, ring, w_k_norm, seqs.pool[r] + (size_t) b * idx_dim,
                                idx_dim, idx_block, n_rot, theta_scale, sections,
                                p, p0, turn_first, nullptr, eps, s_vec, s_part);
    }
    ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) r * idx_dim + d];
}

// Decode multi-row fast path (idx_dim == 128, 1 <= rows <= 16): 8 warps/CTA, 1 warp per pooled block b.
// Loads block b's 128 FP16 values ONCE via 1 vectorized uint2 load per lane (2x less VRAM traffic than FP32)
// and reuses them in registers across all rows t = 0..rows-1 (eliminating redundant idx_pool reads during MTP).
__global__ void __launch_bounds__(256)
q4_qsa_score_f16_decode_kernel(const float* __restrict__ idx_q, const uint16_t* __restrict__ idx_pool_f16,
                               float* __restrict__ score, int score_stride, int max_blocks, int rows,
                               int idx_heads, int idx_dim, int idx_block, long long pos,
                               const long long* __restrict__ at) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp;
    if (b >= max_blocks) return;

    const long long p0 = at ? at[0] : pos;
    const long long nv_max = (p0 + rows) / idx_block;
    if (b >= nv_max) {
        if (lane == 0) {
            for (int t = 0; t < rows; ++t) score[(size_t) t * score_stride + b] = -INFINITY;
        }
        return;
    }

    const uint16_t* kb = idx_pool_f16 + (size_t) b * 128;
    const float4 k4 = q4_load_f16_4(kb + lane * 4);
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    for (int t = 0; t < rows; ++t) {
        const long long nv = (p0 + t + 1) / idx_block;
        if (b >= nv) {
            if (lane == 0) score[(size_t) t * score_stride + b] = -INFINITY;
            continue;
        }
        const float* qt = idx_q + (size_t) t * idx_heads * 128;
        float total = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + (size_t) h * 128 + lane * 4);
            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
        if (lane == 0) score[(size_t) t * score_stride + b] = total * inv_sqrt_d;
    }
}

// Tiled prefill path (idx_dim == 128, rows > 16): exact mirror of q4_qsa_score_tiled_kernel in qwen4.cu
// (32 rows x 64 pooled blocks per CTA, bank-conflict-free swizzled shared memory, warp_sum-order binary-counter
// reduction for bit-identical parity with the warp-per-block kernel), loading sk from FP16 idx_pool_f16.
constexpr int kScT = 32, kScB = 64;
__device__ __forceinline__ int sc_swz(int r, int l) { return ((l ^ r) & 31) * 4; }

__global__ void __launch_bounds__(256)
q4_qsa_score_f16_tiled_kernel(const float* __restrict__ idx_q, const uint16_t* __restrict__ idx_pool_f16,
                              float* __restrict__ score, int score_stride, int max_blocks, int rows,
                              int idx_heads, int idx_dim, int idx_block, long long pos,
                              const long long* __restrict__ at) {
    __shared__ __align__(16) float sk[kScB][128];
    __shared__ __align__(16) float sq[kScT][128];
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int b0 = blockIdx.x * kScB, t0 = blockIdx.y * kScT;
    const long long p0 = at ? at[0] : pos;
    const long long nv_last = (p0 + min(t0 + kScT, rows)) / idx_block;
    if (b0 >= nv_last) {
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            const int t = t0 + ty + 16 * a;
            if (t >= rows) continue;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int b = b0 + tx + 16 * c;
                if (b < max_blocks) score[(size_t) t * score_stride + b] = -INFINITY;
            }
        }
        return;
    }

    for (int i = tid; i < kScB * 32; i += 256) {
        const int r = i >> 5, l = i & 31;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (b0 + r < max_blocks && b0 + r < nv_last)
            v = q4_load_f16_4(idx_pool_f16 + (size_t) (b0 + r) * 128 + l * 4);
        *reinterpret_cast<float4*>(&sk[r][sc_swz(r, l)]) = v;
    }
    float total[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int c = 0; c < 4; ++c) total[a][c] = 0.0f;

    for (int h = 0; h < idx_heads; ++h) {
        __syncthreads();
        for (int i = tid; i < kScT * 32; i += 256) {
            const int r = i >> 5, l = i & 31;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t0 + r < rows)
                v = *reinterpret_cast<const float4*>(idx_q + ((size_t) (t0 + r) * idx_heads + h) * 128 + l * 4);
            *reinterpret_cast<float4*>(&sq[r][sc_swz(r, l)]) = v;
        }
        __syncthreads();
        float st[2][4][5];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
            // Match gfx11 warp_sum pairing order (offsets 1, 2, 4, 8, 16).
            const int l = j;
#else
            // Match CUDA/wave32 warp_sum pairing order (offsets 16, 8, 4, 2, 1).
            const int l = ((j & 1) << 4) | ((j & 2) << 2) | (j & 4) | ((j & 8) >> 2) | ((j & 16) >> 4);
#endif
            float4 qv[2], kv[4];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                const int r = ty + 16 * a;
                qv[a] = *reinterpret_cast<const float4*>(&sq[r][sc_swz(r, l)]);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int r = tx + 16 * c;
                kv[c] = *reinterpret_cast<const float4*>(&sk[r][sc_swz(r, l)]);
            }
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float4 k4 = kv[c], q4 = qv[a];
                    float v = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                    int lvl = 0;
#pragma unroll
                    for (; lvl < 5 && ((j >> lvl) & 1); ++lvl) v = st[a][c][lvl] + v;
                    if (lvl < 5) st[a][c][lvl] = v;
                    else total[a][c] += (v > 0.0f ? v : 0.0f);
                }
        }
    }
    const float inv_sqrt_d = rsqrtf(float(idx_dim));
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int t = t0 + ty + 16 * a;
        if (t >= rows) continue;
        const long long nv = (p0 + t + 1) / idx_block;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int b = b0 + tx + 16 * c;
            if (b >= max_blocks) continue;
            score[(size_t) t * score_stride + b] = b >= nv ? -INFINITY : total[a][c] * inv_sqrt_d;
        }
    }
}

// Generic warp-per-block fallback (all valid idx_dim multiples of 32 up to 256, misaligned pointers, or !tiled).
__global__ void __launch_bounds__(256)
q4_qsa_score_f16_generic_kernel(const float* __restrict__ idx_q, const uint16_t* __restrict__ idx_pool_f16,
                                float* __restrict__ score, int score_stride, int max_blocks,
                                int idx_heads, int idx_dim, int idx_block, long long pos,
                                const long long* __restrict__ at, bool use_vec128) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp;
    const int t = blockIdx.y;
    if (b >= max_blocks) return;

    const long long p = (at ? at[0] : pos) + t;
    const long long nv = (p + 1) / idx_block;
    if (b >= nv) {
        if (lane == 0) score[(size_t) t * score_stride + b] = -INFINITY;
        return;
    }

    const uint16_t* kb = idx_pool_f16 + (size_t) b * idx_dim;
    const float* qt = idx_q + (size_t) t * idx_heads * idx_dim;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    float total = 0.0f;
    if (use_vec128) {
        const float4 k4 = q4_load_f16_4(kb + lane * 4);
        for (int h = 0; h < idx_heads; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + (size_t) h * 128 + lane * 4);
            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    } else {
        for (int h = 0; h < idx_heads; ++h) {
            const float* qh = qt + (size_t) h * idx_dim;
            float d = 0.0f;
            for (int i = lane; i < idx_dim; i += WARP)
                d = fmaf(__half2float(__ushort_as_half(kb[i])), qh[i], d);
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    }
    if (lane == 0) score[(size_t) t * score_stride + b] = total * inv_sqrt_d;
}

std::atomic<bool> g_qsa_score_f16_tiled{true};

}  // namespace

void q4_qsa_score_f16_tiled(bool on) { g_qsa_score_f16_tiled.store(on, std::memory_order_relaxed); }

void q4_idx_store_pool_f16(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, uint16_t* idx_pool_f16,
                           int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                           int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                           const long long* at, const int32_t* block_axes) {
    if (rows <= 0) return;
    if (!idx_kraw || !w_k_norm || !idx_raw_ring || !idx_pool_f16)
        throw std::invalid_argument("q4_idx_store_pool_f16: null pointer");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool_f16: idx_dim must be a multiple of 32 up to 256");
    if (idx_block < 1 || idx_block >= kIdxRawRing)
        throw std::invalid_argument("q4_idx_store_pool_f16: idx_block must be in [1, 31]");
    if (n_rot < 0 || n_rot > idx_dim || (n_rot & 1) != 0)
        throw std::invalid_argument("q4_idx_store_pool_f16: bad n_rot");
    if (sections <= 0)
        throw std::invalid_argument("q4_idx_store_pool_f16: bad sections");

    if (rows <= kIdxRawRing - idx_block) {
        q4_idx_store_pool_f16_small_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, idx_pool_f16, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, at, block_axes);
    } else {
        if (at) throw std::invalid_argument("q4_idx_store_pool_f16: device `at` is only for small decode/window rows");
        q4_idx_pool_only_f16_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, idx_pool_f16, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, block_axes);
        q4_idx_save_tail_f16_kernel<<<1, idx_dim, 0, cs(stream)>>>(
            idx_kraw, idx_raw_ring, idx_dim, idx_block, (long long) pos, rows);
    }
    launched("q4_idx_store_pool_f16");
}

void q4_idx_store_pool_seqs_f16(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqsF16& seqs,
                                const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                                int sections, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (!idx_kraw || !w_k_norm || !at)
        throw std::invalid_argument("q4_idx_store_pool_seqs_f16: null pointer");
    if (rows > Q4IdxSeqsF16::kMax)
        throw std::invalid_argument("q4_idx_store_pool_seqs_f16: too many rows");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool_seqs_f16: bad idx_dim");
    if (idx_block < 1 || idx_block >= kIdxRawRing)
        throw std::invalid_argument("q4_idx_store_pool_seqs_f16: idx_block must be in [1, 31]");
    if (n_rot < 0 || n_rot > idx_dim || (n_rot & 1) != 0)
        throw std::invalid_argument("q4_idx_store_pool_seqs_f16: bad n_rot");
    if (sections <= 0)
        throw std::invalid_argument("q4_idx_store_pool_seqs_f16: bad sections");
    const int max_seg_rows = kIdxRawRing - idx_block;
    int run = 0;
    for (int r = 0; r < rows; ++r) {
        if (!seqs.raw_ring[r] || !seqs.pool[r])
            throw std::invalid_argument("q4_idx_store_pool_seqs_f16: null sequence buffer");
        run = (r > 0 && seqs.raw_ring[r] == seqs.raw_ring[r - 1]) ? (run + 1) : 1;
        if (run > max_seg_rows)
            throw std::invalid_argument("q4_idx_store_pool_seqs_f16: sequence segment exceeds kIdxRawRing - idx_block");
    }
    q4_idx_store_pool_seqs_f16_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
        idx_kraw, w_k_norm, seqs, at, idx_dim, idx_block, n_rot, theta_scale, sections, eps);
    launched("q4_idx_store_pool_seqs_f16");
}

void q4_qsa_score_f16(const float* idx_q, const uint16_t* idx_pool_f16, float* score, int score_stride,
                      int max_blocks, int idx_heads, int idx_dim, int idx_block,
                      int64_t pos, int rows, void* stream, const long long* at) {
    if (rows < 0 || max_blocks < 0)
        throw std::invalid_argument("q4_qsa_score_f16: negative rows or max_blocks");
    if (rows == 0 || max_blocks == 0) return;
    if (!idx_q || !idx_pool_f16 || !score)
        throw std::invalid_argument("q4_qsa_score_f16: null pointer");
    if (idx_heads <= 0)
        throw std::invalid_argument("q4_qsa_score_f16: bad idx_heads");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_qsa_score_f16: idx_dim must be a multiple of 32 up to 256");
    if (idx_block <= 0)
        throw std::invalid_argument("q4_qsa_score_f16: bad idx_block");
    if (score_stride < max_blocks)
        throw std::invalid_argument("q4_qsa_score_f16: score_stride < max_blocks");

    const bool aligned_128 = (idx_dim == 128) &&
                             ((reinterpret_cast<uintptr_t>(idx_pool_f16) & 7u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(idx_q) & 15u) == 0u);
    const bool fast_on = g_qsa_score_f16_tiled.load(std::memory_order_relaxed);
    if (fast_on && aligned_128 && rows <= 16) {
        q4_qsa_score_f16_decode_kernel<<<grid_div(max_blocks, 8), 256, 0, cs(stream)>>>(
            idx_q, idx_pool_f16, score, score_stride, max_blocks, rows, idx_heads, idx_dim, idx_block,
            (long long) pos, at);
        launched("q4_qsa_score_f16");
        return;
    }
    if (fast_on && aligned_128 && rows > 16) {
        const dim3 tiles(grid_div(max_blocks, kScB), grid_div(rows, kScT));
        q4_qsa_score_f16_tiled_kernel<<<tiles, 256, 0, cs(stream)>>>(
            idx_q, idx_pool_f16, score, score_stride, max_blocks, rows, idx_heads, idx_dim, idx_block,
            (long long) pos, at);
        launched("q4_qsa_score_f16");
        return;
    }
    const dim3 blocks(grid_div(max_blocks, 8), rows);
    q4_qsa_score_f16_generic_kernel<<<blocks, 256, 0, cs(stream)>>>(
        idx_q, idx_pool_f16, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
        (long long) pos, at, aligned_128);
    launched("q4_qsa_score_f16");
}

}  // namespace strata::poly

#endif  // !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
