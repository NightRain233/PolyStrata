// src/poly/qwen4_qsa_idx_f16.cu - Opt-in native FP16 QSA indexer idx_pool storage & scoring for CUDA/HIP.
//
// Activated only when STRATA_POLY_IDX_POOL_FP16=1 (default OFF). Halves QSA idx_pool VRAM footprint and
// scoring bandwidth while preserving FP32 block-mean + RMSNorm + RoPE + scoring arithmetic.
// Opt-in CUDA SM80+ Tensor Core prompt scoring (STRATA_POLY_IDX_POOL_FP16_TC=1, default OFF) is strictly
// guarded for CUDA SM80+ so HIP and SM75 builds compile cleanly without inline PTX.
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"
#include "qsa_idx_f16_helpers.cuh"
#include "qwen4_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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
        dst_pool[d] = detail::q4_f32_to_idx_f16(x0 * c - x1 * s);
        dst_pool[d + half] = detail::q4_f32_to_idx_f16(x0 * s + x1 * c);
    } else if (d >= n_rot) {
        dst_pool[d] = detail::q4_f32_to_idx_f16(s_vec[d]);
    }
}

// Small batch (rows <= kIdxRawRing - idx_block): pools completed blocks and updates raw ring in one race-free launch.
__global__ void q4_idx_store_pool_f16_small_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        float* __restrict__ idx_raw_ring, uint16_t* __restrict__ idx_pool_f16,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long pos, long long turn0, float eps, const long long* __restrict__ at,
        const int32_t* __restrict__ block_axes, int pfx_blocks) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    const long long p0 = at ? at[0] : pos;
    const long long t0 = at ? at[1] : turn0;
    const long long p = p0 + t;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        // idx_pool_f16 may be null strictly for pure-prefix CoW segments (no completed block >= pfx_blocks).
        if (b >= (long long) pfx_blocks && idx_pool_f16) {
            const long long lb = b - (long long) pfx_blocks;
            const long long turn_first = t0 + t - (idx_block - 1);
            const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
            pool_and_rope_block_f16(idx_kraw, idx_raw_ring, w_k_norm, idx_pool_f16 + (size_t) lb * idx_dim,
                                    idx_dim, idx_block, n_rot, theta_scale, sections,
                                    p, p0, turn_first, ax, eps, s_vec, s_part);
        }
    }
    idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
}

// Large batch (rows > kIdxRawRing - idx_block): step 1 pools completed blocks without mutating raw ring.
__global__ void q4_idx_pool_only_f16_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const float* __restrict__ idx_raw_ring, uint16_t* __restrict__ idx_pool_f16,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long pos, long long turn0, float eps, const int32_t* __restrict__ block_axes,
        int pfx_blocks) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const long long p = pos + t;
    if (p % idx_block != idx_block - 1) return;
    const long long b = p / idx_block;
    if (b < (long long) pfx_blocks || !idx_pool_f16) return;
    const long long lb = b - (long long) pfx_blocks;
    const long long turn_first = turn0 + t - (idx_block - 1);
    const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
    pool_and_rope_block_f16(idx_kraw, idx_raw_ring, w_k_norm, idx_pool_f16 + (size_t) lb * idx_dim,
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

struct Q4IdxPfxBlocksF16 {
    int32_t b[Q4IdxSeqsF16::kMax] = {};
};

__global__ void q4_idx_store_pool_seqs_f16_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const Q4IdxSeqsF16 seqs, const Q4IdxPfxBlocksF16 pfx, const long long* __restrict__ at,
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
        const long long pb = (long long) pfx.b[r];
        if (b >= pb && seqs.pool[r]) {
            const long long lb = b - pb;
            const long long turn_first = trn - (idx_block - 1);
            pool_and_rope_block_f16(raw_cur, ring, w_k_norm, seqs.pool[r] + (size_t) lb * idx_dim,
                                    idx_dim, idx_block, n_rot, theta_scale, sections,
                                    p, p0, turn_first, nullptr, eps, s_vec, s_part);
        }
    }
    ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) r * idx_dim + d];
}

// Decode multi-row fast path (idx_dim == 128, 1 <= rows <= 16): 8 warps/CTA, 1 warp per pooled block b.
// Loads block b's 128 FP16 values ONCE via 1 vectorized uint2 load per lane (2x less VRAM traffic than FP32)
// and reuses them in registers across all rows t = 0..rows-1 (eliminating redundant idx_pool reads during MTP).
template <bool TWO_SEG = false>
__global__ void __launch_bounds__(256)
q4_qsa_score_f16_decode_kernel(const float* __restrict__ idx_q, const uint16_t* __restrict__ idx_pool_f16,
                               const uint16_t* __restrict__ pfx_idx_pool, int pfx_blocks,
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

    const bool in_pfx = TWO_SEG && pfx_blocks > 0 && b < pfx_blocks;
    const uint16_t* kb = in_pfx
        ? (pfx_idx_pool + (size_t) b * 128)
        : (idx_pool_f16 + (size_t) (TWO_SEG ? (b - pfx_blocks) : b) * 128);
    const float4 k4 = detail::q4_load_f16_4(kb + lane * 4);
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

template <bool TWO_SEG = false>
__global__ void __launch_bounds__(256)
q4_qsa_score_f16_tiled_kernel(const float* __restrict__ idx_q, const uint16_t* __restrict__ idx_pool_f16,
                              const uint16_t* __restrict__ pfx_idx_pool, int pfx_blocks,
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
        const int b = b0 + r;
        if (b < max_blocks && b < nv_last) {
            const bool in_pfx = TWO_SEG && pfx_blocks > 0 && b < pfx_blocks;
            const uint16_t* kb = in_pfx
                ? (pfx_idx_pool + (size_t) b * 128)
                : (idx_pool_f16 + (size_t) (TWO_SEG ? (b - pfx_blocks) : b) * 128);
            v = detail::q4_load_f16_4(kb + l * 4);
        }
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
template <bool TWO_SEG = false>
__global__ void __launch_bounds__(256)
q4_qsa_score_f16_generic_kernel(const float* __restrict__ idx_q, const uint16_t* __restrict__ idx_pool_f16,
                                const uint16_t* __restrict__ pfx_idx_pool, int pfx_blocks,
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

    const bool in_pfx = TWO_SEG && pfx_blocks > 0 && b < pfx_blocks;
    const uint16_t* kb = in_pfx
        ? (pfx_idx_pool + (size_t) b * idx_dim)
        : (idx_pool_f16 + (size_t) (TWO_SEG ? (b - pfx_blocks) : b) * idx_dim);
    const float* qt = idx_q + (size_t) t * idx_heads * idx_dim;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    float total = 0.0f;
    if (use_vec128) {
        const float4 k4 = detail::q4_load_f16_4(kb + lane * 4);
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
std::atomic<int> g_qsa_score_f16_tc_override{-1};

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
bool q4_qsa_score_f16_tc_enabled(bool latched_tc = false) {
    const int ov = g_qsa_score_f16_tc_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = []() noexcept {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_IDX_POOL_FP16_TC");
        if (!v) return -1;
        return (v[0] == '1' && v[1] == '\0') ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
#if !defined(STRATA_HIP_GFX906)
    return latched_tc || cuda_detail::active_cuda_tier_defaults().idx_pool_fp16_tc;
#else
    (void) latched_tc;
    return false;
#endif
}

bool device_sm_info(int& dev_out, int& major_out, int& sms_out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    dev_out = dev;
    static std::atomic<int> sm_major[64];
    static std::atomic<int> sm_count[64];
    int maj = sm_major[dev].load(std::memory_order_relaxed);
    int sms = sm_count[dev].load(std::memory_order_relaxed);
    if (maj == 0 || sms == 0) {
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
            cudaGetLastError();
            sms = 64;
        }
        sm_major[dev].store(maj, std::memory_order_relaxed);
        sm_count[dev].store(sms, std::memory_order_relaxed);
    }
    major_out = maj;
    sms_out = sms;
    return true;
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t f16x2_cvt_clamped(float lo, float hi) {
    constexpr float kF16Max = 65504.0f;
    const float clo = lo < -kF16Max ? -kF16Max : (lo > kF16Max ? kF16Max : lo);
    const float chi = hi < -kF16Max ? -kF16Max : (hi > kF16Max ? kF16Max : hi);
    const __half2 h = __floats2half2_rn(clo, chi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma_f16_sel(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

constexpr int kTcIdxDim = 128;
constexpr int kTcIdxHeads = 4;
constexpr int kTcQt = 32;
constexpr int kTcNb = 64;
constexpr int kTcKs = kTcIdxDim + 8;
constexpr int kTcSmem = 2 * kTcNb * kTcKs * (int) sizeof(uint16_t);  // 34,816 B (<= 48 KiB, 2 CTAs/SM on sm_120)

// Opt-in SM80+ Tensor Core FP16 prompt scorer (STRATA_POLY_IDX_POOL_FP16_TC=1).
// Tile geometry: 32 queries (128 head rows = 8 warps x 16 rows/warp) x 64 pooled blocks, 2-stage double-buffered
// SMEM streaming 16B uint4 directly from FP16 idx_pool_f16 (and pfx_idx_pool when TWO_SEG) with zero format conversion.
template <bool TWO_SEG = false>
__global__ void __launch_bounds__(256, 2)
q4_qsa_score_f16_tc_kernel(const float* __restrict__ idx_q, const uint16_t* __restrict__ idx_pool_f16,
                           const uint16_t* __restrict__ pfx_idx_pool, int pfx_blocks,
                           float* __restrict__ score, int score_stride, int max_blocks,
                           int idx_block, long long pos, const long long* __restrict__ at, int rows) {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (!TWO_SEG) {
        (void) pfx_idx_pool;
        (void) pfx_blocks;
    }
    extern __shared__ __align__(16) uint16_t ksm[];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int q0 = (int) blockIdx.y * kTcQt;
    if (q0 >= rows) return;
    const long long p0 = at ? at[0] : pos;
    const int q_end = q0 + kTcQt < rows ? q0 + kTcQt : rows;
    const long long hi_nv = (p0 + q_end) / idx_block;
    const int64_t hi = (int64_t) max_blocks < (int64_t) hi_nv ? (int64_t) max_blocks : (int64_t) hi_nv;
    const int64_t first = (int64_t) blockIdx.x * kTcNb;
    const int64_t stride = (int64_t) gridDim.x * kTcNb;
    const float inv_sqrt_d = rsqrtf((float) kTcIdxDim);

    uint32_t qa[kTcIdxDim / 16][4];
    long long nbid[2];
    int qrow[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = warp * 16 + gid + half * 8;
        qrow[half] = q0 + (r >> 2);
        nbid[half] = qrow[half] < rows ? ((p0 + qrow[half] + 1) / idx_block) : 0LL;
        const float* qp = idx_q + (size_t) (qrow[half] < rows ? qrow[half] : 0) * kTcIdxHeads * kTcIdxDim +
                          (size_t) (r & 3) * kTcIdxDim;
#pragma unroll
        for (int k = 0; k < kTcIdxDim / 16; ++k) {
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                float2 v = make_float2(0.f, 0.f);
                if (qrow[half] < rows) v = *reinterpret_cast<const float2*>(qp + k * 16 + lid * 2 + col * 8);
                qa[k][half + 2 * col] = f16x2_cvt_clamped(v.x, v.y);
            }
        }
    }

    constexpr int kPf = (kTcNb * kTcIdxDim / 8) / 256;
    static_assert(kPf == 4, "expected 4 uint4 loads per thread for 64x128 FP16 tile");
    uint4 pf[kPf];
    auto load = [&](int64_t b0) {
#pragma unroll
        for (int i = 0; i < kPf; ++i) {
            const int e = i * 256 + t;
            const int row = e / (kTcIdxDim / 8);
            const int c = (e % (kTcIdxDim / 8)) * 8;
            const int64_t idx_b = b0 + row;
            if (idx_b < hi) {
                if constexpr (TWO_SEG) {
                    const uint16_t* rp = (idx_b < (int64_t) pfx_blocks)
                                             ? (pfx_idx_pool + (size_t) idx_b * kTcIdxDim)
                                             : (idx_pool_f16 + (size_t) (idx_b - pfx_blocks) * kTcIdxDim);
                    pf[i] = __ldg(reinterpret_cast<const uint4*>(rp + c));
                } else {
                    pf[i] = __ldg(reinterpret_cast<const uint4*>(idx_pool_f16 + (size_t) idx_b * kTcIdxDim + c));
                }
            } else {
                pf[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto store = [&](int buf) {
        uint16_t* dst = ksm + buf * kTcNb * kTcKs;
#pragma unroll
        for (int i = 0; i < kPf; ++i) {
            const int e = i * 256 + t;
            const int row = e / (kTcIdxDim / 8);
            const int c = (e % (kTcIdxDim / 8)) * 8;
            *reinterpret_cast<uint4*>(dst + row * kTcKs + c) = pf[i];
        }
    };

    if (first < hi) {
        load(first);
        store(0);
    }
    __syncthreads();

    int buf = 0;
    for (int64_t b0 = first; b0 < max_blocks; b0 += stride) {
        if (b0 >= hi) {
            // Fill masked tail [b0, min(b0 + kTcNb, max_blocks)) with -INFINITY; leave score_stride padding untouched.
            const int64_t rem = (int64_t) max_blocks - b0;
            const int nb_here = (int) (rem < (int64_t) kTcNb ? rem : (int64_t) kTcNb);
            const int q_cnt = q_end - q0;
            for (int e = t; e < q_cnt * nb_here; e += 256) {
                const int qr = e / nb_here;
                const int bc = e - qr * nb_here;
                score[(size_t) (q0 + qr) * score_stride + b0 + bc] = -INFINITY;
            }
            continue;
        }
        const bool more = (b0 + stride < hi);
        if (more) load(b0 + stride);
        const uint16_t* keys = ksm + buf * kTcNb * kTcKs;
        float acc[kTcNb / 8][4];
#pragma unroll
        for (int n = 0; n < kTcNb / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int k = 0; k < kTcIdxDim / 16; ++k) {
#pragma unroll
            for (int n = 0; n < kTcNb / 8; ++n) {
                const uint16_t* kr = keys + (n * 8 + gid) * kTcKs + k * 16 + lid * 2;
                mma_f16_sel(acc[n], qa[k], *reinterpret_cast<const uint32_t*>(kr),
                            *reinterpret_cast<const uint32_t*>(kr + 8));
            }
        }
#pragma unroll
        for (int n = 0; n < kTcNb / 8; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = fmaxf(acc[n][j], 0.f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int half = j >> 1;
                const int64_t b = b0 + n * 8 + lid * 2 + (j & 1);
                if ((gid & 3) == 0 && qrow[half] < rows && b < max_blocks) {
                    score[(size_t) qrow[half] * score_stride + b] = (b < nbid[half]) ? (v * inv_sqrt_d) : -INFINITY;
                }
            }
        }
        if (more) store(1 - buf);
        __syncthreads();
        buf = 1 - buf;
    }
#else
    (void) idx_q;
    (void) idx_pool_f16;
    (void) pfx_idx_pool;
    (void) pfx_blocks;
    (void) score;
    (void) score_stride;
    (void) max_blocks;
    (void) idx_block;
    (void) pos;
    (void) at;
    (void) rows;
    __trap();
#endif
}

template <bool TWO_SEG>
bool f16_tc_kernel_ready(int dev) {
    static std::atomic<int> ready[64];
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaFuncAttributes fa{};
        const cudaError_t e = cudaFuncGetAttributes(&fa, q4_qsa_score_f16_tc_kernel<TWO_SEG>);
        if (e != cudaSuccess) {
            cudaGetLastError();
            if (e == cudaErrorStreamCaptureUnsupported) return false;
            ready[dev].store(-1, std::memory_order_release);
            return false;
        }
        v = (fa.ptxVersion >= 80 && fa.binaryVersion >= 80) ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}
#endif

}  // namespace

void q4_qsa_score_f16_tiled(bool on) { g_qsa_score_f16_tiled.store(on, std::memory_order_relaxed); }

void q4_qsa_score_f16_tc_override(int mode) { g_qsa_score_f16_tc_override.store(mode, std::memory_order_relaxed); }

void q4_idx_store_pool_f16(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, uint16_t* idx_pool_f16,
                           int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                           int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                           const long long* at, const int32_t* block_axes
#if defined(STRATA_POLY_HAS_KV_COW)
                           , int32_t pfx_blocks
#endif
                           ) {
    if (rows <= 0) return;
#if defined(STRATA_POLY_HAS_KV_COW)
    const int pfx_b = pfx_blocks > 0 ? pfx_blocks : 0;
#else
    const int pfx_b = 0;
#endif
    if (!idx_kraw || !w_k_norm || !idx_raw_ring || (pfx_b <= 0 && !idx_pool_f16))
        throw std::invalid_argument("q4_idx_store_pool_f16: null pointer");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool_f16: idx_dim must be a multiple of 32 up to 256");
    if (idx_block < 1 || idx_block >= kIdxRawRing)
        throw std::invalid_argument("q4_idx_store_pool_f16: idx_block must be in [1, 31]");
    if (n_rot < 0 || n_rot > idx_dim || (n_rot & 1) != 0)
        throw std::invalid_argument("q4_idx_store_pool_f16: bad n_rot");
    if (sections <= 0)
        throw std::invalid_argument("q4_idx_store_pool_f16: bad sections");
    if (!idx_pool_f16 && !at && pos >= 0) {
        const int64_t b_end = (pos + rows) / idx_block;
        if (b_end > pos / idx_block && b_end - 1 >= pfx_b)
            throw std::invalid_argument("q4_idx_store_pool_f16: null suffix idx_pool_f16");
    }

    if (rows <= kIdxRawRing - idx_block) {
        q4_idx_store_pool_f16_small_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, idx_pool_f16, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, at, block_axes, pfx_b);
    } else {
        if (at) throw std::invalid_argument("q4_idx_store_pool_f16: device `at` is only for small decode/window rows");
        q4_idx_pool_only_f16_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, idx_pool_f16, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, block_axes, pfx_b);
        q4_idx_save_tail_f16_kernel<<<1, idx_dim, 0, cs(stream)>>>(
            idx_kraw, idx_raw_ring, idx_dim, idx_block, (long long) pos, rows);
    }
    launched("q4_idx_store_pool_f16");
}

void q4_idx_store_pool_seqs_f16(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqsF16& seqs,
                                const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                                int sections, int rows, float eps, void* stream
#if defined(STRATA_POLY_HAS_KV_COW)
                                , const int32_t* pfx_blocks
#endif
                                ) {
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
    Q4IdxPfxBlocksF16 pfx{};
#if defined(STRATA_POLY_HAS_KV_COW)
    if (pfx_blocks) {
        for (int r = 0; r < rows; ++r) pfx.b[r] = pfx_blocks[r] > 0 ? pfx_blocks[r] : 0;
    }
#endif
    const int max_seg_rows = kIdxRawRing - idx_block;
    int run = 0;
    for (int r = 0; r < rows; ++r) {
        if (!seqs.raw_ring[r] || (!seqs.pool[r] && pfx.b[r] <= 0))
            throw std::invalid_argument("q4_idx_store_pool_seqs_f16: null sequence buffer");
        run = (r > 0 && seqs.raw_ring[r] == seqs.raw_ring[r - 1]) ? (run + 1) : 1;
        if (run > max_seg_rows)
            throw std::invalid_argument("q4_idx_store_pool_seqs_f16: sequence segment exceeds kIdxRawRing - idx_block");
    }
    q4_idx_store_pool_seqs_f16_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
        idx_kraw, w_k_norm, seqs, pfx, at, idx_dim, idx_block, n_rot, theta_scale, sections, eps);
    launched("q4_idx_store_pool_seqs_f16");
}

void q4_qsa_score_f16(const float* idx_q, const uint16_t* idx_pool_f16, float* score, int score_stride,
                      int max_blocks, int idx_heads, int idx_dim, int idx_block,
                      int64_t pos, int rows, void* stream, const long long* at
#if defined(STRATA_POLY_HAS_KV_COW)
                      , const QsaKv2Seg* pfx, bool uniform_committed
#endif
                      , bool latched_tc) {
    if (rows < 0 || max_blocks < 0)
        throw std::invalid_argument("q4_qsa_score_f16: negative rows or max_blocks");
    if (rows == 0 || max_blocks == 0) return;
    const uint16_t* pfx_pool = nullptr;
    int pfx_blocks = 0;
#if defined(STRATA_POLY_HAS_KV_COW)
    (void) uniform_committed;
    if (pfx && pfx->pfx_blocks > 0) {
        if (!pfx->idx_pool)
            throw std::invalid_argument("q4_qsa_score_f16: non-zero pfx_blocks with null pfx->idx_pool");
        pfx_pool = static_cast<const uint16_t*>(pfx->idx_pool);
        pfx_blocks = pfx->pfx_blocks;
    }
#endif
    const bool two_seg = (pfx_pool != nullptr);
    if (!idx_q || !score || (!idx_pool_f16 && (!two_seg || max_blocks > pfx_blocks)))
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
                             ((reinterpret_cast<uintptr_t>(idx_q) & 15u) == 0u) &&
                             (!idx_pool_f16 || ((reinterpret_cast<uintptr_t>(idx_pool_f16) & 7u) == 0u)) &&
                             (!pfx_pool || ((reinterpret_cast<uintptr_t>(pfx_pool) & 7u) == 0u));
    const bool fast_on = g_qsa_score_f16_tiled.load(std::memory_order_relaxed);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    const bool aligned_tc =
        ((reinterpret_cast<uintptr_t>(idx_q) & 15u) == 0u) &&
        (!idx_pool_f16 || ((reinterpret_cast<uintptr_t>(idx_pool_f16) & 15u) == 0u)) &&
        (!pfx_pool || ((reinterpret_cast<uintptr_t>(pfx_pool) & 15u) == 0u));
    if (fast_on && q4_qsa_score_f16_tc_enabled(latched_tc) && rows >= 16 &&
        idx_heads == kTcIdxHeads && idx_dim == kTcIdxDim && aligned_tc) {
        int dev = 0, major = 0, sms = 0;
        if (device_sm_info(dev, major, sms) && major >= 8 &&
            (two_seg ? f16_tc_kernel_ready<true>(dev) : f16_tc_kernel_ready<false>(dev))) {
            const int tiles = (rows + kTcQt - 1) / kTcQt;
            const int stages = (max_blocks + kTcNb - 1) / kTcNb;
            const int max_stripes = (stages / 8) > 1 ? (stages / 8) : 1;
            int stripes = (4 * sms + tiles - 1) / tiles;
            if (stripes > max_stripes) stripes = max_stripes;
            if (stripes < 1) stripes = 1;
            if (two_seg) {
                q4_qsa_score_f16_tc_kernel<true><<<dim3((unsigned) stripes, (unsigned) tiles), 256, kTcSmem, cs(stream)>>>(
                    idx_q, idx_pool_f16, pfx_pool, pfx_blocks, score, score_stride, max_blocks,
                    idx_block, (long long) pos, at, rows);
            } else {
                q4_qsa_score_f16_tc_kernel<false><<<dim3((unsigned) stripes, (unsigned) tiles), 256, kTcSmem, cs(stream)>>>(
                    idx_q, idx_pool_f16, nullptr, 0, score, score_stride, max_blocks,
                    idx_block, (long long) pos, at, rows);
            }
            launched("q4_qsa_score_f16_tc");
            return;
        }
    }
#else
    (void) latched_tc;
#endif
    if (fast_on && aligned_128 && rows <= 16) {
        if (two_seg) {
            q4_qsa_score_f16_decode_kernel<true><<<grid_div(max_blocks, 8), 256, 0, cs(stream)>>>(
                idx_q, idx_pool_f16, pfx_pool, pfx_blocks, score, score_stride, max_blocks, rows,
                idx_heads, idx_dim, idx_block, (long long) pos, at);
        } else {
            q4_qsa_score_f16_decode_kernel<false><<<grid_div(max_blocks, 8), 256, 0, cs(stream)>>>(
                idx_q, idx_pool_f16, nullptr, 0, score, score_stride, max_blocks, rows,
                idx_heads, idx_dim, idx_block, (long long) pos, at);
        }
        launched("q4_qsa_score_f16");
        return;
    }
    if (fast_on && aligned_128 && rows > 16) {
        const dim3 tiles(grid_div(max_blocks, kScB), grid_div(rows, kScT));
        if (two_seg) {
            q4_qsa_score_f16_tiled_kernel<true><<<tiles, 256, 0, cs(stream)>>>(
                idx_q, idx_pool_f16, pfx_pool, pfx_blocks, score, score_stride, max_blocks, rows,
                idx_heads, idx_dim, idx_block, (long long) pos, at);
        } else {
            q4_qsa_score_f16_tiled_kernel<false><<<tiles, 256, 0, cs(stream)>>>(
                idx_q, idx_pool_f16, nullptr, 0, score, score_stride, max_blocks, rows,
                idx_heads, idx_dim, idx_block, (long long) pos, at);
        }
        launched("q4_qsa_score_f16");
        return;
    }
    const dim3 blocks(grid_div(max_blocks, 8), rows);
    if (two_seg) {
        q4_qsa_score_f16_generic_kernel<true><<<blocks, 256, 0, cs(stream)>>>(
            idx_q, idx_pool_f16, pfx_pool, pfx_blocks, score, score_stride, max_blocks,
            idx_heads, idx_dim, idx_block, (long long) pos, at, aligned_128);
    } else {
        q4_qsa_score_f16_generic_kernel<false><<<blocks, 256, 0, cs(stream)>>>(
            idx_q, idx_pool_f16, nullptr, 0, score, score_stride, max_blocks,
            idx_heads, idx_dim, idx_block, (long long) pos, at, aligned_128);
    }
    launched("q4_qsa_score_f16");
}

namespace qwen4_preload_detail {
void preload_qwen4_qsa_idx_f16_cubins() noexcept {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(q4_qsa_score_f16_generic_kernel<false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(q4_qsa_score_f16_tc_kernel<false>));
#endif
}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly

#endif  // !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
