// src/poly/basinkv.cu - CUDA / HIP implementation of BasinKV sparse KV offload & lookahead prefetch
// for strata-poly (native row-major NHD FP16 hot slabs, Quest INT8 & SphereIndex INT4 block indices,
// INT8 & WHT-INT4 pinned host KV tiers, fused Radix Top-K + LRS eviction, CUDA-graph-safe decode).
//
// Attribution: clean-room strata-poly implementation inspired by BasinKV (Zellige AI, Apache-2.0)
// and OasisKV (Xiao, Cho, et al., arXiv:2608.08097, 2026).
#include "basinkv.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::poly {
namespace {

constexpr int32_t kMaxSparseSlots = 2048;
constexpr int32_t kMaxTransferCap = 64;
constexpr int32_t kPrefillTile    = 256;   // blocks per non-UVA staging tile

// Strict outward-rounding scale factor: (1 + 2^-20) / 127, paired with 1-ULP IEEE-754 guard.
constexpr float kQuestScaleFactor = static_cast<float>((1.0 + (1.0 / 1048576.0)) / 127.0);

inline void bck(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return;
    cudaGetLastError();
    throw std::runtime_error(std::string("BasinKV: ") + what + ": " + cudaGetErrorString(err));
}

struct ScopedDevice {
    int prev = -1;
    bool switched = false;
    explicit ScopedDevice(int target) {
        if (target < 0) return;
        bck(cudaGetDevice(&prev), "cudaGetDevice");
        if (prev != target) {
            bck(cudaSetDevice(target), "cudaSetDevice");
            switched = true;
        }
    }
    ~ScopedDevice() {
        if (switched && prev >= 0) (void) cudaSetDevice(prev);
    }
    ScopedDevice(const ScopedDevice&) = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;
};

inline cudaStream_t to_stream(void* s) noexcept { return static_cast<cudaStream_t>(s); }

// ---- 32-lane logical-warp primitives (CUDA + HIP wave32/wave64 safe) ----

template <typename T>
__device__ __forceinline__ T b_shfl_xor_32(T v, int mask) {
    return __shfl_xor_sync(0xffffffffu, v, mask, 32);
}

template <typename T>
__device__ __forceinline__ T b_shfl_down_32(T v, unsigned int delta) {
    return __shfl_down_sync(0xffffffffu, v, delta, 32);
}

template <typename T>
__device__ __forceinline__ T b_shfl_xor_width(T v, int mask, int width, unsigned int cuda_mask) {
#if defined(STRATA_USE_HIP)
    (void) cuda_mask;
    return __shfl_xor(v, mask, width);
#else
    return __shfl_xor_sync(cuda_mask, v, mask, width);
#endif
}

__device__ __forceinline__ uint32_t b_ballot_32(bool pred) {
#if defined(STRATA_USE_HIP) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
    return static_cast<uint32_t>(static_cast<unsigned long long>(__ballot(pred)) >> (__lane_id() & 32u));
#else
    return __ballot_sync(0xffffffffu, pred);
#endif
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += b_shfl_down_32(v, off);
    return v;
}

__device__ __forceinline__ float warp_max_all_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = b_shfl_xor_32(v, off);
        if (isnan(o) || o > v) v = o;
    }
    return v;
}

template <typename T>
__device__ __forceinline__ float to_f32(T x);
template <> __device__ __forceinline__ float to_f32<half>(half x) { return __half2float(x); }
template <> __device__ __forceinline__ float to_f32<float>(float x) { return x; }

template <typename T>
__device__ __forceinline__ float2 load_pair_f32(const T* p) {
    return make_float2(to_f32(p[0]), to_f32(p[1]));
}
template <>
__device__ __forceinline__ float2 load_pair_f32<half>(const half* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) return __half22float2(*reinterpret_cast<const half2*>(p));
    return make_float2(__half2float(p[0]), __half2float(p[1]));
}
template <>
__device__ __forceinline__ float2 load_pair_f32<float>(const float* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) return *reinterpret_cast<const float2*>(p);
    return make_float2(p[0], p[1]);
}

// ---- In-register orthonormal Walsh-Hadamard Transform across a 32-lane warp ----
// Full-D orthonormal WHT for power-of-2 D in {64, 128, 256, 512};
// 64-element block-diagonal orthonormal WHT for D in {192, 320}.
template <int D_CONST>
__device__ __forceinline__ void warp_wht_inplace(float* v, int lane) {
    constexpr int C = D_CONST / 64;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        float a = v[2 * c], b = v[2 * c + 1];
        v[2 * c]     = a + b;
        v[2 * c + 1] = a - b;
    }
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 2 * C; ++i) {
            float x = v[i];
            float o = b_shfl_xor_32(x, mask);
            v[i] = hi ? (o - x) : (x + o);
        }
    }
    if constexpr (D_CONST == 128) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float a = v[r], b = v[2 + r];
            v[r] = a + b;
            v[2 + r] = a - b;
        }
    } else if constexpr (D_CONST == 256) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float a0 = v[r], b0 = v[2 + r];
            v[r] = a0 + b0; v[2 + r] = a0 - b0;
            float a1 = v[4 + r], b1 = v[6 + r];
            v[4 + r] = a1 + b1; v[6 + r] = a1 - b1;
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float a = v[r], b = v[4 + r];
            v[r] = a + b; v[4 + r] = a - b;
        }
    } else if constexpr (D_CONST == 512) {
#pragma unroll
        for (int base = 0; base < 16; base += 4)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float a = v[base + r], b = v[base + 2 + r];
                v[base + r] = a + b; v[base + 2 + r] = a - b;
            }
#pragma unroll
        for (int base = 0; base < 16; base += 8)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float a = v[base + r], b = v[base + 4 + r];
                v[base + r] = a + b; v[base + 4 + r] = a - b;
            }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float a = v[r], b = v[8 + r];
            v[r] = a + b; v[8 + r] = a - b;
        }
    }
    constexpr float inv_sqrt =
        (D_CONST == 512) ? 0.04419417382415922f :
        (D_CONST == 256) ? 0.0625f :
        (D_CONST == 128) ? 0.08838834764831845f :
                           0.125f;
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) v[i] *= inv_sqrt;
}

__device__ __forceinline__ void unpack_u32_to_8f(uint32_t w, float* dst) {
    dst[0] = static_cast<float>(static_cast<int>((w      ) & 0xFu) - 8);
    dst[1] = static_cast<float>(static_cast<int>((w >>  4) & 0xFu) - 8);
    dst[2] = static_cast<float>(static_cast<int>((w >>  8) & 0xFu) - 8);
    dst[3] = static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8);
    dst[4] = static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8);
    dst[5] = static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8);
    dst[6] = static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8);
    dst[7] = static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8);
}

// ---- Per-token INT8 and WHT-INT4 quantize/dequantize (1 warp per token) ----

template <typename IN_T>
__device__ __forceinline__ void quantize_token_int8_warp(
    const IN_T* __restrict__ tk, const IN_T* __restrict__ tv,
    int8_t* __restrict__ dtk, int8_t* __restrict__ dtv,
    float* __restrict__ out_sk, float* __restrict__ out_sv,
    int32_t D, int lane
) {
    float mk = 0.0f, mv = 0.0f;
    for (int32_t d = lane; d < D; d += 32) {
        float fk = fabsf(to_f32(tk[d]));
        float fv = fabsf(to_f32(tv[d]));
        if (fk > mk) mk = fk;
        if (fv > mv) mv = fv;
    }
    mk = warp_max_all_f32(mk);
    mv = warp_max_all_f32(mv);
    float sk = fmaxf(__fdiv_rn(mk, 127.0f), 1e-7f);
    float sv = fmaxf(__fdiv_rn(mv, 127.0f), 1e-7f);
    float inv_sk = __fdiv_rn(1.0f, sk);
    float inv_sv = __fdiv_rn(1.0f, sv);
    if (lane == 0) {
        *out_sk = sk;
        *out_sv = sv;
    }
    if ((D & 3) == 0 && (((reinterpret_cast<uintptr_t>(dtk) | reinterpret_cast<uintptr_t>(dtv)) & 3u) == 0u)) {
        int32_t vecs = D >> 2;
        uint32_t* dk4 = reinterpret_cast<uint32_t*>(dtk);
        uint32_t* dv4 = reinterpret_cast<uint32_t*>(dtv);
        for (int32_t v = lane; v < vecs; v += 32) {
            int32_t base = v << 2;
            int8_t ck[4], cv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ck[i] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tk[base + i]) * inv_sk), -127.0f), 127.0f));
                cv[i] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tv[base + i]) * inv_sv), -127.0f), 127.0f));
            }
            uint32_t pk = 0u, pv = 0u;
            memcpy(&pk, ck, 4);
            memcpy(&pv, cv, 4);
            dk4[v] = pk;
            dv4[v] = pv;
        }
    } else {
        for (int32_t d = lane; d < D; d += 32) {
            dtk[d] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tk[d]) * inv_sk), -127.0f), 127.0f));
            dtv[d] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tv[d]) * inv_sv), -127.0f), 127.0f));
        }
    }
}

template <typename IN_T, int D_CONST>
__device__ __forceinline__ void quantize_vec_wht4_warp(
    const IN_T* __restrict__ src, const float* __restrict__ signs,
    uint8_t* __restrict__ dst_packed, float* __restrict__ out_scale, int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 p = load_pair_f32<IN_T>(src + d0);
        float2 s = load_pair_f32<float>(signs + d0);
        v[2 * c]     = p.x * s.x;
        v[2 * c + 1] = p.y * s.y;
    }
    warp_wht_inplace<D_CONST>(v, lane);
    float lm = 0.0f;
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabsf(v[i]);
        if (isnan(a) || a > lm) lm = a;
    }
    float scale = fmaxf(warp_max_all_f32(lm) / 7.0f, 1e-30f);
    if (lane == 0) *out_scale = scale;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int q0 = static_cast<int>(fminf(fmaxf(rintf(v[2 * c] / scale), -7.0f), 7.0f));
        int q1 = static_cast<int>(fminf(fmaxf(rintf(v[2 * c + 1] / scale), -7.0f), 7.0f));
        dst_packed[c * 32 + lane] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

template <int D_CONST>
__device__ __forceinline__ void dequantize_vec_wht4_to_f16_warp(
    const uint8_t* __restrict__ src_packed, float scale, const float* __restrict__ signs,
    half* __restrict__ dst, int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        uint8_t b = src_packed[c * 32 + lane];
        v[2 * c]     = static_cast<float>(static_cast<int>(b & 0xFu) - 8) * scale;
        v[2 * c + 1] = static_cast<float>(static_cast<int>((b >> 4) & 0xFu) - 8) * scale;
    }
    warp_wht_inplace<D_CONST>(v, lane);
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 s = load_pair_f32<float>(signs + d0);
        dst[d0]     = __float2half(v[2 * c] * s.x);
        dst[d0 + 1] = __float2half(v[2 * c + 1] * s.y);
    }
}

// ---- Strict outward-rounding Quest INT8 sealer (warp 0 min, warp 1 max) ----

__device__ __forceinline__ void seal_quest_int8_head(
    const float* __restrict__ k_min_f32, const float* __restrict__ k_max_f32,
    int8_t* __restrict__ dst_min, int8_t* __restrict__ dst_max,
    float* __restrict__ dst_smin, float* __restrict__ dst_smax,
    int32_t D, int warp_id, int lane
) {
    if (warp_id == 0) {
        float mx = 0.0f;
        for (int32_t d = lane; d < D; d += 32) {
            float a = fabsf(k_min_f32[d]);
            if (a > mx) mx = a;
        }
        mx = warp_max_all_f32(mx);
        float scale = fmaxf(mx * kQuestScaleFactor, 1e-30f);
        if (lane == 0) *dst_smin = scale;
        for (int32_t d = lane; d < D; d += 32) {
            float x = k_min_f32[d];
            float q = fminf(fmaxf(floorf(__fdiv_rn(x, scale)), -127.0f), 127.0f);
            if (__fmul_rn(q, scale) > x && q > -127.0f) q -= 1.0f;
            dst_min[d] = static_cast<int8_t>(q);
        }
    } else if (warp_id == 1) {
        float mx = 0.0f;
        for (int32_t d = lane; d < D; d += 32) {
            float a = fabsf(k_max_f32[d]);
            if (a > mx) mx = a;
        }
        mx = warp_max_all_f32(mx);
        float scale = fmaxf(mx * kQuestScaleFactor, 1e-30f);
        if (lane == 0) *dst_smax = scale;
        for (int32_t d = lane; d < D; d += 32) {
            float x = k_max_f32[d];
            float q = fminf(fmaxf(ceilf(__fdiv_rn(x, scale)), -127.0f), 127.0f);
            if (__fmul_rn(q, scale) < x && q < 127.0f) q += 1.0f;
            dst_max[d] = static_cast<int8_t>(q);
        }
    }
}

// ---- Warp-level SphereIndex INT4 WHT sealer ----

template <typename T, int D_CONST>
__device__ __forceinline__ void seal_sphere_block_warp(
    const T* __restrict__ k_blk, int64_t tok_stride,
    const float* __restrict__ signs, int32_t B, int32_t rope_dim,
    uint8_t* __restrict__ dst_packed, float* __restrict__ dst_scale, half* __restrict__ dst_radii,
    int lane
) {
    constexpr int C = D_CONST / 64;
    float mu[2 * C];
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) mu[i] = 0.0f;

    for (int32_t t = 0; t < B; ++t) {
        const T* row = k_blk + static_cast<int64_t>(t) * tok_stride;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            int d0 = c * 64 + 2 * lane;
            float2 p = load_pair_f32<T>(row + d0);
            mu[2 * c]     += p.x;
            mu[2 * c + 1] += p.y;
        }
    }
    const float inv_B = 1.0f / static_cast<float>(B);
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) mu[i] *= inv_B;

    float max_sq_rope = 0.0f, max_sq_nope = 0.0f;
    if (B > 1) {
        for (int32_t t = 0; t < B; ++t) {
            const T* row = k_blk + static_cast<int64_t>(t) * tok_stride;
            float sr = 0.0f, sn = 0.0f;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                float2 p = load_pair_f32<T>(row + d0);
                float df0 = p.x - mu[2 * c];
                float df1 = p.y - mu[2 * c + 1];
                if (d0 < rope_dim) sr = fmaf(df0, df0, sr);
                else sn = fmaf(df0, df0, sn);
                if (d0 + 1 < rope_dim) sr = fmaf(df1, df1, sr);
                else sn = fmaf(df1, df1, sn);
            }
            sr = warp_sum_f32(sr);
            sn = warp_sum_f32(sn);
            if (lane == 0) {
                if (isnan(sr) || sr > max_sq_rope) max_sq_rope = sr;
                if (isnan(sn) || sn > max_sq_nope) max_sq_nope = sn;
            }
        }
    }
    if (lane == 0) {
        dst_radii[0] = __float2half(fminf(fmaxf(sqrtf(max_sq_rope), 0.0f), 65504.0f));
        dst_radii[1] = __float2half(fminf(fmaxf(sqrtf(max_sq_nope), 0.0f), 65504.0f));
    }

#pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 s = load_pair_f32<float>(signs + d0);
        mu[2 * c]     *= s.x;
        mu[2 * c + 1] *= s.y;
    }
    warp_wht_inplace<D_CONST>(mu, lane);
    float lm = 0.0f;
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabsf(mu[i]);
        if (isnan(a) || a > lm) lm = a;
    }
    float scale = fmaxf(warp_max_all_f32(lm) / 7.0f, 1e-30f);
    if (lane == 0) *dst_scale = scale;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int q0 = static_cast<int>(fminf(fmaxf(rintf(mu[2 * c] / scale), -7.0f), 7.0f));
        int q1 = static_cast<int>(fminf(fmaxf(rintf(mu[2 * c + 1] / scale), -7.0f), 7.0f));
        dst_packed[c * 32 + lane] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

// ---- Bijection-preserving page table rebind (single KV head) ----

__device__ __forceinline__ void rebind_slot(
    int32_t* __restrict__ g2c, int32_t* __restrict__ c2g,
    int32_t W, int32_t M, int32_t slot, int32_t new_blk
) {
    if (slot < 0 || slot >= W) return;
    int32_t old_cpu = g2c[slot];
    if (old_cpu >= 0 && old_cpu < M && c2g[old_cpu] == slot) c2g[old_cpu] = -1;
    if (new_blk >= 0 && new_blk < M) {
        int32_t prev_slot = c2g[new_blk];
        if (prev_slot >= 0 && prev_slot < W && prev_slot != slot) g2c[prev_slot] = -1;
        c2g[new_blk] = slot;
    }
    g2c[slot] = new_blk;
}

__host__ __device__ __forceinline__ int32_t canonical_ring_slot(
    int32_t blk, int32_t lstart, int32_t local_blocks
) {
    const int32_t cap = local_blocks - 1;
    if (cap <= 0) return -1;
    int32_t off = (blk - lstart) % cap;
    if (off < 0) off += cap;
    return lstart + off;
}

// ---- Tiny stream-ordered scalar / q-staging kernels ----

__global__ void set_scalars_kernel(int32_t* d_seq_len, int32_t seq_val,
                                   int64_t* d_step, int64_t step_val,
                                   long long* d_eff_pos, long long eff_val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (d_seq_len) *d_seq_len = seq_val;
        if (d_step) *d_step = step_val;
        if (d_eff_pos) *d_eff_pos = eff_val;
    }
}

__global__ void stage_q_and_inc_step_kernel(float* __restrict__ dst_q, const float* __restrict__ src_q,
                                            int32_t n_elems, int64_t* __restrict__ d_step) {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < n_elems; i += static_cast<int32_t>(blockDim.x))
        dst_q[i] = src_q[i];
    if (threadIdx.x == 0 && d_step) *d_step = (*d_step) + 1;
}

__global__ void fill_i32_kernel(int32_t* dst, int64_t n, int32_t val) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

// Single-thread GPU micro-kernel for paged block-boundary allocation / CoW write fault.
// Runs right before flush_rotate_seal_kernel in UVA decode (eager & CUDA-Graph) with zero host sync.
__global__ void alloc_phys_blk_if_boundary_kernel(
    int32_t* __restrict__ block_table,
    int32_t* __restrict__ free_stack,
    int32_t* __restrict__ free_top,
    int32_t* __restrict__ refcount,
    int32_t* __restrict__ pool_oom,
    int32_t* __restrict__ flush_dst_phys,
    const long long* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_seq_len_ptr,
    int32_t static_pos, int32_t B, int32_t M, int32_t max_seq_len, int32_t P_cap
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int32_t pos = static_pos;
    if (d_pos_ptr != nullptr) pos = static_cast<int32_t>(*d_pos_ptr);
    else if (d_seq_len_ptr != nullptr) pos = *d_seq_len_ptr;
    if (pos <= 0 || pos >= max_seq_len) {
        if (flush_dst_phys) *flush_dst_phys = -1;
        return;
    }
    const int32_t new_blk = pos / B;
    if (pos != new_blk * B) {
        if (flush_dst_phys) *flush_dst_phys = -1;
        return;
    }
    const int32_t prev_blk = new_blk - 1;
    if (prev_blk < 0 || prev_blk >= M) {
        if (flush_dst_phys) *flush_dst_phys = -1;
        return;
    }

    int* ft_i  = reinterpret_cast<int*>(free_top);
    int* rc_i  = reinterpret_cast<int*>(refcount);
    int* oom_i = reinterpret_cast<int*>(pool_oom);

    const int32_t old_phys = block_table[prev_blk];
    if (old_phys >= 0 && old_phys < P_cap) {
        const int32_t rc = static_cast<int32_t>(atomicAdd(rc_i + old_phys, 0));
        if (rc == 1) {
            if (flush_dst_phys) *flush_dst_phys = old_phys;
            return;
        }
    }

    const int32_t prev_top = static_cast<int32_t>(atomicSub(ft_i, 1));
    if (prev_top <= 0) {
        atomicAdd(ft_i, 1);
        atomicExch(oom_i, 1);
        if (flush_dst_phys) *flush_dst_phys = -1;
        return;
    }

    const int32_t new_phys = free_stack[prev_top - 1];
    atomicExch(rc_i + new_phys, 1);
    block_table[prev_blk] = new_phys;
    if (flush_dst_phys) *flush_dst_phys = new_phys;

    if (old_phys >= 0 && old_phys < P_cap) {
        const int32_t old_rc = static_cast<int32_t>(atomicSub(rc_i + old_phys, 1));
        if (old_rc == 1) {
            const int32_t push_idx = static_cast<int32_t>(atomicAdd(ft_i, 1));
            if (push_idx >= 0 && push_idx < P_cap) free_stack[push_idx] = old_phys;
        }
    }
}

// ---- 1. Shrunk-Box Quest INT8 Scorer (Fast Path D in {128, 256} + General Fallback) ----

template <int D_CONST>
__global__ void quest_score_fast_kernel(
    const float* __restrict__ q,             // [H_q, D]
    const int8_t* __restrict__ k_min,        // [H_kv, M, D]
    const int8_t* __restrict__ k_max,        // [H_kv, M, D]
    const float* __restrict__ k_min_scale,   // [H_kv, M]
    const float* __restrict__ k_max_scale,   // [H_kv, M]
    float* __restrict__ scores_out,          // [H_kv, M]
    int32_t H_q, int32_t H_kv, int32_t M, int32_t B, int32_t local_blocks,
    int32_t elig_start, int32_t elig_end, const int32_t* __restrict__ d_seq_len_ptr,
    float alpha, int32_t reduce_mode
) {
    constexpr int kWarps = 8;
    constexpr int kBlocksPerWarp = 4;
    constexpr int kBlocksPerCta = kWarps * kBlocksPerWarp;
    constexpr int kKW = D_CONST / 32;
    constexpr int kSmemHalf = 2048;

    const int32_t h = static_cast<int32_t>(blockIdx.y);
    const int32_t tile_start = static_cast<int32_t>(blockIdx.x) * kBlocksPerCta;
    if (h >= H_kv || tile_start >= M) return;
    int32_t tile_end = tile_start + kBlocksPerCta;
    if (tile_end > M) tile_end = M;

    const int tid = threadIdx.x;
    float* out_row = scores_out + static_cast<int64_t>(h) * M;
    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr;
        int32_t nb = sl > 0 ? ((sl + B - 1) / B) : 0;
        elig_end = nb - local_blocks;
        if (elig_end < 0) elig_end = 0;
        if (elig_end > M) elig_end = M;
    }
    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) out_row[b] = -INFINITY;
        return;
    }

    __shared__ __align__(16) float smem_q_hi[kSmemHalf];
    __shared__ __align__(16) float smem_q_lo[kSmemHalf];

    const int32_t G = H_q / H_kv;
    const float c_hi = 0.5f * (1.0f + alpha);
    const float c_lo = 0.5f * (1.0f - alpha);
    const float* q_base = q + static_cast<int64_t>(h) * G * D_CONST;

    const int32_t q_elems = G * D_CONST;
    for (int32_t idx = tid; idx < q_elems; idx += 256) {
        int32_t g = idx / D_CONST;
        int32_t d = idx - g * D_CONST;
        int32_t l = d / kKW;
        int32_t k = d - l * kKW;
        float qf = q_base[idx];
        float qp = isnan(qf) ? qf : (qf > 0.0f ? qf : 0.0f);
        float qn = isnan(qf) ? qf : (qf < 0.0f ? qf : 0.0f);
        int32_t sidx = (g * kKW + k) * 32 + l;
        smem_q_hi[sidx] = c_hi * qp + c_lo * qn;
        smem_q_lo[sidx] = c_hi * qn + c_lo * qp;
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int8_t* kmin_base = k_min + static_cast<int64_t>(h) * M * D_CONST;
    const int8_t* kmax_base = k_max + static_cast<int64_t>(h) * M * D_CONST;
    const float* smin_base  = k_min_scale + static_cast<int64_t>(h) * M;
    const float* smax_base  = k_max_scale + static_cast<int64_t>(h) * M;
    const float inv_g = 1.0f / static_cast<float>(G);

#pragma unroll 1
    for (int it = 0; it < kBlocksPerWarp; ++it) {
        int32_t b = tile_start + it * kWarps + warp_id;
        if (b >= tile_end) continue;
        if (b < elig_start || b >= elig_end) {
            if (lane == 0) out_row[b] = -INFINITY;
            continue;
        }
        const int8_t* kmn = kmin_base + static_cast<int64_t>(b) * D_CONST;
        const int8_t* kmx = kmax_base + static_cast<int64_t>(b) * D_CONST;
        float s_min = smin_base[b], s_max = smax_base[b];
        float fn[kKW], fx[kKW];
        if constexpr (D_CONST == 256) {
            uint2 vn = reinterpret_cast<const uint2*>(kmn)[lane];
            uint2 vx = reinterpret_cast<const uint2*>(kmx)[lane];
            int8_t cn[8], cx[8];
            memcpy(cn, &vn, 8);
            memcpy(cx, &vx, 8);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                fn[k] = static_cast<float>(cn[k]) * s_min;
                fx[k] = static_cast<float>(cx[k]) * s_max;
            }
        } else {
            uint32_t vn = reinterpret_cast<const uint32_t*>(kmn)[lane];
            uint32_t vx = reinterpret_cast<const uint32_t*>(kmx)[lane];
            int8_t cn[4], cx[4];
            memcpy(cn, &vn, 4);
            memcpy(cx, &vx, 4);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                fn[k] = static_cast<float>(cn[k]) * s_min;
                fx[k] = static_cast<float>(cx[k]) * s_max;
            }
        }
        float best = (reduce_mode == 0) ? -INFINITY : 0.0f;
        for (int32_t g = 0; g < G; ++g) {
            float acc = 0.0f;
            int32_t base_s = g * kKW * 32 + lane;
#pragma unroll
            for (int k = 0; k < kKW; ++k) {
                acc = fmaf(smem_q_hi[base_s + k * 32], fx[k], acc);
                acc = fmaf(smem_q_lo[base_s + k * 32], fn[k], acc);
            }
            acc = warp_sum_f32(acc);
            if (lane == 0) {
                if (reduce_mode == 0) {
                    if (g == 0 || isnan(acc) || acc > best) best = acc;
                } else {
                    best += acc;
                }
            }
        }
        if (lane == 0) out_row[b] = (reduce_mode == 0) ? best : (best * inv_g);
    }
}

__global__ void quest_score_general_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_min, const int8_t* __restrict__ k_max,
    const float* __restrict__ k_min_scale, const float* __restrict__ k_max_scale,
    float* __restrict__ scores_out,
    int32_t H_q, int32_t H_kv, int32_t M, int32_t B, int32_t local_blocks, int32_t D,
    int32_t elig_start, int32_t elig_end, const int32_t* __restrict__ d_seq_len_ptr,
    float alpha, int32_t reduce_mode
) {
    constexpr int kWarps = 8;
    constexpr int kBlocksPerWarp = 4;
    constexpr int kBlocksPerCta = kWarps * kBlocksPerWarp;
    constexpr int kSmemHalf = 2048;

    const int32_t h = static_cast<int32_t>(blockIdx.y);
    const int32_t tile_start = static_cast<int32_t>(blockIdx.x) * kBlocksPerCta;
    if (h >= H_kv || tile_start >= M) return;
    int32_t tile_end = tile_start + kBlocksPerCta;
    if (tile_end > M) tile_end = M;

    const int tid = threadIdx.x;
    float* out_row = scores_out + static_cast<int64_t>(h) * M;
    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr;
        int32_t nb = sl > 0 ? ((sl + B - 1) / B) : 0;
        elig_end = nb - local_blocks;
        if (elig_end < 0) elig_end = 0;
        if (elig_end > M) elig_end = M;
    }
    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) out_row[b] = -INFINITY;
        return;
    }

    __shared__ __align__(16) float smem_q_hi[kSmemHalf];
    __shared__ __align__(16) float smem_q_lo[kSmemHalf];

    const int32_t G = H_q / H_kv;
    int32_t g_chunk = kSmemHalf / D;
    if (g_chunk > 8) g_chunk = 8;
    if (g_chunk < 1) g_chunk = 1;
    const float c_hi = 0.5f * (1.0f + alpha);
    const float c_lo = 0.5f * (1.0f - alpha);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int8_t* kmin_base = k_min + static_cast<int64_t>(h) * M * D;
    const int8_t* kmax_base = k_max + static_cast<int64_t>(h) * M * D;
    const float* smin_base  = k_min_scale + static_cast<int64_t>(h) * M;
    const float* smax_base  = k_max_scale + static_cast<int64_t>(h) * M;
    const float* q_base     = q + static_cast<int64_t>(h) * G * D;

    float out_val[kBlocksPerWarp];
#pragma unroll
    for (int it = 0; it < kBlocksPerWarp; ++it) out_val[it] = (reduce_mode == 0) ? -INFINITY : 0.0f;

    for (int32_t g0 = 0; g0 < G; g0 += g_chunk) {
        int32_t gc = G - g0;
        if (gc > g_chunk) gc = g_chunk;
        int32_t q_elems = gc * D;
        for (int32_t idx = tid; idx < q_elems; idx += 256) {
            float qf = q_base[static_cast<int64_t>(g0) * D + idx];
            float qp = isnan(qf) ? qf : (qf > 0.0f ? qf : 0.0f);
            float qn = isnan(qf) ? qf : (qf < 0.0f ? qf : 0.0f);
            smem_q_hi[idx] = c_hi * qp + c_lo * qn;
            smem_q_lo[idx] = c_hi * qn + c_lo * qp;
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < kBlocksPerWarp; ++it) {
            int32_t b = tile_start + it * kWarps + warp_id;
            if (b >= elig_start && b < elig_end) {
                const int8_t* kmn = kmin_base + static_cast<int64_t>(b) * D;
                const int8_t* kmx = kmax_base + static_cast<int64_t>(b) * D;
                float s_min = smin_base[b], s_max = smax_base[b];
                float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int32_t d = lane; d < D; d += 32) {
                    float fn = static_cast<float>(kmn[d]) * s_min;
                    float fx = static_cast<float>(kmx[d]) * s_max;
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        if (g < gc) {
                            float a = acc[g];
                            a = fmaf(smem_q_hi[g * D + d], fx, a);
                            a = fmaf(smem_q_lo[g * D + d], fn, a);
                            acc[g] = a;
                        }
                    }
                }
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    if (g < gc) {
                        float val = warp_sum_f32(acc[g]);
                        if (lane == 0) {
                            if (reduce_mode == 0) {
                                if ((g0 == 0 && g == 0) || isnan(val) || val > out_val[it]) out_val[it] = val;
                            } else {
                                out_val[it] += val;
                            }
                        }
                    }
                }
            }
        }
        if (g0 + g_chunk < G) __syncthreads();
    }
    if (lane == 0) {
        const float inv_g = 1.0f / static_cast<float>(G);
#pragma unroll
        for (int it = 0; it < kBlocksPerWarp; ++it) {
            int32_t b = tile_start + it * kWarps + warp_id;
            if (b < tile_end) {
                out_row[b] = (b < elig_start || b >= elig_end)
                    ? -INFINITY
                    : ((reduce_mode == 0) ? out_val[it] : (out_val[it] * inv_g));
            }
        }
    }
}

// ---- 1b. Fused SphereIndex INT4 WHT Scorer ----

template <int D_CONST>
__global__ void sphere_score_int4_kernel(
    const float* __restrict__ q,          // [H_q, D]
    const uint8_t* __restrict__ packed,   // [H_kv, M, D/2]
    const float* __restrict__ scale,      // [H_kv, M]
    const half* __restrict__ radii,       // [H_kv, M, 2]
    const float* __restrict__ signs,      // [D]
    float* __restrict__ scores_out,       // [H_kv, M]
    int32_t H_q, int32_t H_kv, int32_t M, int32_t B, int32_t local_blocks, int32_t rope_dim,
    int32_t elig_start, int32_t elig_end, const int32_t* __restrict__ d_seq_len_ptr,
    float beta, int32_t reduce_mode
) {
    constexpr int NUM_WARPS = 8;
    constexpr int C = D_CONST / 64;
    constexpr int SUBWARP = (D_CONST == 64 || D_CONST == 128) ? 4 : (D_CONST == 512 ? 16 : 8);
    constexpr int SUBWARPS_PER_CTA = NUM_WARPS * (32 / SUBWARP);
    constexpr int BLOCKS_PER_CTA = 64;
    constexpr int ITERS = BLOCKS_PER_CTA / SUBWARPS_PER_CTA;
    constexpr int ELEMS = D_CONST / SUBWARP;
    constexpr int Q_TILE = (D_CONST <= 128) ? 32 : (D_CONST <= 256 ? 16 : (D_CONST == 320 ? 12 : 8));

    const int32_t tile_start = static_cast<int32_t>(blockIdx.x) * BLOCKS_PER_CTA;
    const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
    if (h_kv >= H_kv || tile_start >= M) return;
    int32_t tile_end = tile_start + BLOCKS_PER_CTA;
    if (tile_end > M) tile_end = M;

    const int tid = threadIdx.x;
    float* out_row = scores_out + static_cast<int64_t>(h_kv) * M;
    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr;
        int32_t nb = sl > 0 ? ((sl + B - 1) / B) : 0;
        elig_end = nb - local_blocks;
        if (elig_end < 0) elig_end = 0;
        if (elig_end > M) elig_end = M;
    }
    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) out_row[b] = -INFINITY;
        return;
    }

    __shared__ float smem_q[Q_TILE * D_CONST];
    __shared__ float smem_qn_rope[Q_TILE];
    __shared__ float smem_qn_nope[Q_TILE];

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int subwarp_id = tid / SUBWARP;
    const int gl = tid & (SUBWARP - 1);
    const unsigned int sub_mask = ((1u << SUBWARP) - 1u) << ((lane / SUBWARP) * SUBWARP);

    const int32_t G = H_q / H_kv;
    const float inv_g = 1.0f / static_cast<float>(G);
    const bool use_beta = (beta != 0.0f);

    const uint8_t* packed_base = packed + (static_cast<int64_t>(h_kv) * M) * (D_CONST / 2);
    const float* scale_base = scale + static_cast<int64_t>(h_kv) * M;
    const half* radii_base = radii + (static_cast<int64_t>(h_kv) * M) * 2;

    float best[ITERS];
#pragma unroll
    for (int it = 0; it < ITERS; ++it) best[it] = (reduce_mode == 0) ? -INFINITY : 0.0f;

    for (int32_t q0 = 0; q0 < G; q0 += Q_TILE) {
        int q_n = G - q0;
        if (q_n > Q_TILE) q_n = Q_TILE;

        for (int ql = warp_id; ql < q_n; ql += NUM_WARPS) {
            int32_t g = q0 + ql;
            const float* q_vec = q + static_cast<int64_t>(h_kv * G + g) * D_CONST;
            float v[2 * C];
            float sq_r = 0.0f, sq_n = 0.0f;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                float2 pq = load_pair_f32<float>(q_vec + d0);
                if (use_beta) {
                    if (d0 < rope_dim) sq_r = fmaf(pq.x, pq.x, sq_r);
                    else sq_n = fmaf(pq.x, pq.x, sq_n);
                    if (d0 + 1 < rope_dim) sq_r = fmaf(pq.y, pq.y, sq_r);
                    else sq_n = fmaf(pq.y, pq.y, sq_n);
                }
                float2 ps = load_pair_f32<float>(signs + d0);
                v[2 * c]     = pq.x * ps.x;
                v[2 * c + 1] = pq.y * ps.y;
            }
            if (use_beta) {
                sq_r = warp_sum_f32(sq_r);
                sq_n = warp_sum_f32(sq_n);
                if (lane == 0) {
                    smem_qn_rope[ql] = sqrtf(sq_r);
                    smem_qn_nope[ql] = sqrtf(sq_n);
                }
            }
            warp_wht_inplace<D_CONST>(v, lane);
            float* sq_dst = smem_q + ql * D_CONST;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int d = d0 + r;
                    int dst_gl, dst_k;
                    if constexpr (D_CONST == 64) {
                        dst_gl = d >> 4; dst_k = d & 15;
                    } else if constexpr (D_CONST == 128 || D_CONST == 256 || D_CONST == 512) {
                        dst_gl = d >> 5; dst_k = d & 31;
                    } else {
                        dst_gl = (d >> 3) & 7; dst_k = ((d >> 6) << 3) | (d & 7);
                    }
                    sq_dst[dst_k * SUBWARP + dst_gl] = v[2 * c + r];
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            int32_t b = tile_start + it * SUBWARPS_PER_CTA + subwarp_id;
            if (b >= tile_end) continue;
            if (b < elig_start || b >= elig_end) {
                if (q0 == 0 && gl == 0) out_row[b] = -INFINITY;
                continue;
            }
            const uint8_t* p_blk = packed_base + static_cast<int64_t>(b) * (D_CONST / 2);
            float kv[ELEMS];
            if constexpr (D_CONST == 64) {
                uint2 raw;
                memcpy(&raw, p_blk + gl * 8, 8);
                unpack_u32_to_8f(raw.x, kv + 0);
                unpack_u32_to_8f(raw.y, kv + 8);
            } else if constexpr (D_CONST == 128 || D_CONST == 256 || D_CONST == 512) {
                uint4 raw;
                memcpy(&raw, p_blk + gl * 16, 16);
                unpack_u32_to_8f(raw.x, kv + 0);
                unpack_u32_to_8f(raw.y, kv + 8);
                unpack_u32_to_8f(raw.z, kv + 16);
                unpack_u32_to_8f(raw.w, kv + 24);
            } else {
#pragma unroll
                for (int u = 0; u < C; ++u) {
                    uint32_t w;
                    memcpy(&w, p_blk + (u * 8 + gl) * 4, 4);
                    unpack_u32_to_8f(w, kv + u * 8);
                }
            }
            float sc = 0.0f, rr = 0.0f, rn = 0.0f;
            if (gl == 0) {
                sc = scale_base[b];
                if (use_beta) {
                    const half* rp = radii_base + static_cast<int64_t>(b) * 2;
                    rr = __half2float(rp[0]);
                    rn = __half2float(rp[1]);
                }
            }
            float cur = best[it];
            for (int ql = 0; ql < q_n; ++ql) {
                const float* sq_ptr = smem_q + ql * D_CONST + gl;
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < ELEMS; ++k) acc = fmaf(sq_ptr[k * SUBWARP], kv[k], acc);
#pragma unroll
                for (int off = SUBWARP >> 1; off > 0; off >>= 1)
                    acc += b_shfl_xor_width(acc, off, SUBWARP, sub_mask);
                if (gl == 0) {
                    float s = acc * sc;
                    if (use_beta) s = fmaf(beta, fmaf(smem_qn_rope[ql], rr, smem_qn_nope[ql] * rn), s);
                    if (reduce_mode == 0) {
                        if ((q0 == 0 && ql == 0) || isnan(s) || s > cur) cur = s;
                    } else {
                        cur += s;
                    }
                }
            }
            best[it] = cur;
        }
        if (q0 + Q_TILE < G) __syncthreads();
    }
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int32_t b = tile_start + it * SUBWARPS_PER_CTA + subwarp_id;
        if (b < tile_end && b >= elig_start && b < elig_end && gl == 0)
            out_row[b] = (reduce_mode == 0) ? best[it] : (best[it] * inv_g);
    }
}

// ---- 2. Fused 1-Launch Radix Top-K + Bitonic Sort + 1-Hop Co-Fetch + LRS Evict + Rebind ----

__device__ __forceinline__ bool valid_score(float sc) {
    return !isnan(sc) && (sc != -INFINITY);
}

__device__ __forceinline__ float effective_score(const float* __restrict__ row, int32_t b,
                                                 int32_t elig_start, bool cofetch) {
    float sc = row[b];
    if (!cofetch || b <= elig_start || !valid_score(sc)) return sc;
    float prev = row[b - 1];
    if (isfinite(prev)) {
        float prop = nextafterf(prev, -INFINITY);
        if (prop > sc) sc = prop;
    }
    return sc;
}

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    uint32_t bits = 0u;
    memcpy(&bits, &f, 4);
    uint32_t mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ bool topk_better(uint32_t ua, int32_t ba, uint32_t ub, int32_t bb) {
    if (ba < 0) return false;
    if (bb < 0) return true;
    return (ua > ub) || (ua == ub && ba < bb);
}

__device__ __forceinline__ bool victim_better(int32_t ar, int32_t ae, int64_t al,
                                              int32_t br, int32_t be, int64_t bl) {
    if (ar < 0) return false;
    if (br < 0) return true;
    if (ae != be) return ae > be;
    if (ae) return ar < br;
    if (al != bl) return al < bl;
    return ar < br;
}

__global__ void topk_evict_rebind_kernel(
    const float* __restrict__ scores,         // [H_kv, M]
    int32_t* __restrict__ gpu_to_cpu,         // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M]
    int64_t* __restrict__ last_selected_step, // [H_kv, W]
    int32_t* __restrict__ src_cpu_blocks,     // [H_kv, C]
    int32_t* __restrict__ dst_gpu_slots,      // [H_kv, C]
    uint8_t* __restrict__ admit_valid,        // [H_kv, C]
    uint64_t* __restrict__ admitted_counter,  // [1]
    int32_t H_kv, int32_t M, int32_t W, int32_t B, int32_t local_blocks,
    int32_t sink, int32_t lstart, int32_t elig_start, int32_t elig_end,
    const int32_t* __restrict__ d_seq_len_ptr, const int64_t* __restrict__ d_step_ptr,
    int32_t C, int64_t step, bool successor_cofetch
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr;
        int32_t nb = sl > 0 ? ((sl + B - 1) / B) : 0;
        elig_end = nb - local_blocks;
        if (elig_end < 0) elig_end = 0;
        if (elig_end > M) elig_end = M;
    }
    if (d_step_ptr != nullptr) step = *d_step_ptr;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int32_t s_cnt = lstart - sink;

    for (int32_t j = tid; j < C; j += 256) {
        src_cpu_blocks[h * C + j] = -1;
        dst_gpu_slots[h * C + j]  = -1;
        admit_valid[h * C + j]    = 0;
    }

    const int32_t n_elig = elig_end - elig_start;
    if (n_elig <= 0 || s_cnt <= 0) return;

    int32_t K_req = (s_cnt < n_elig) ? s_cnt : n_elig;
    if (K_req > kMaxSparseSlots) K_req = kMaxSparseSlots;

    union SharedStage {
        uint32_t top_u[kMaxSparseSlots];
        int32_t  sparse_g2c[kMaxSparseSlots];
    };
    __shared__ SharedStage s_stage;
    __shared__ int32_t  s_top_blk[kMaxSparseSlots];
    __shared__ int32_t  s_top_slot[kMaxSparseSlots];
    __shared__ int64_t  s_sparse_lrs[kMaxSparseSlots];
    __shared__ uint32_t s_prot[64];
    __shared__ int32_t  s_misses[kMaxTransferCap];
    __shared__ int32_t  s_n_miss, s_best_rel;
    __shared__ int32_t  s_red_rel[8], s_red_empty[8];
    __shared__ int64_t  s_red_lrs[8];
    __shared__ uint32_t s_hist[256];
    __shared__ int32_t  s_warp_gt[8], s_warp_eq[8];
    __shared__ uint32_t s_prefix, s_mask, s_remaining, s_n_greater, s_total_valid;
    __shared__ int32_t  s_gt_off, s_eq_off, s_cgt, s_ceq;

    const float* score_row = scores + static_cast<int64_t>(h) * M;

    // Pass 0 (bits 24..31)
    s_hist[tid] = 0u;
    __syncthreads();
    for (int32_t b = elig_start + tid; b < elig_end; b += 256) {
        float sc = effective_score(score_row, b, elig_start, successor_cofetch);
        if (valid_score(sc)) atomicAdd(&s_hist[f32_to_ordered_u32(sc) >> 24], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t tot = 0u;
        for (int bin = 255; bin >= 0; --bin) tot += s_hist[bin];
        s_total_valid = tot;
        s_prefix = 0u; s_mask = 0u; s_n_greater = 0u;
        s_remaining = static_cast<uint32_t>(K_req);
        if (tot > static_cast<uint32_t>(K_req)) {
            uint32_t acc = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                uint32_t cnt = s_hist[bin];
                if (acc + cnt >= static_cast<uint32_t>(K_req)) {
                    s_n_greater = acc;
                    s_remaining = static_cast<uint32_t>(K_req) - acc;
                    s_prefix = static_cast<uint32_t>(bin) << 24;
                    s_mask = 0xff000000u;
                    break;
                }
                acc += cnt;
            }
        }
    }
    __syncthreads();

    const uint32_t total_valid = s_total_valid;
    if (total_valid == 0u) return;

    int32_t K_eff = 0;
    if (total_valid <= static_cast<uint32_t>(K_req)) {
        K_eff = static_cast<int32_t>(total_valid);
        if (tid == 0) s_gt_off = 0;
        __syncthreads();
        for (int32_t base = elig_start; base < elig_end; base += 256) {
            int32_t b = base + tid;
            bool ok = false;
            uint32_t u = 0u;
            if (b < elig_end) {
                float sc = effective_score(score_row, b, elig_start, successor_cofetch);
                if (valid_score(sc)) { ok = true; u = f32_to_ordered_u32(sc); }
            }
            uint32_t wm = b_ballot_32(ok);
            int32_t intra = __popc(wm & ((1u << lane) - 1u));
            if (lane == 0) s_warp_gt[warp_id] = __popc(wm);
            __syncthreads();
            if (tid == 0) {
                int32_t sum = 0;
                for (int w = 0; w < 8; ++w) { int32_t c = s_warp_gt[w]; s_warp_gt[w] = sum; sum += c; }
                s_cgt = s_gt_off;
                s_gt_off += sum;
            }
            __syncthreads();
            if (ok) {
                int32_t dst = s_cgt + s_warp_gt[warp_id] + intra;
                if (dst < K_eff) { s_stage.top_u[dst] = u; s_top_blk[dst] = b; }
            }
            __syncthreads();
        }
    } else {
        K_eff = K_req;
#pragma unroll
        for (int pass = 1; pass < 4; ++pass) {
            int shift = 24 - pass * 8;
            s_hist[tid] = 0u;
            __syncthreads();
            uint32_t cm = s_mask, cp = s_prefix;
            for (int32_t b = elig_start + tid; b < elig_end; b += 256) {
                float sc = effective_score(score_row, b, elig_start, successor_cofetch);
                if (valid_score(sc)) {
                    uint32_t u = f32_to_ordered_u32(sc);
                    if ((u & cm) == cp) atomicAdd(&s_hist[(u >> shift) & 0xffu], 1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u, rem = s_remaining;
                for (int bin = 255; bin >= 0; --bin) {
                    uint32_t cnt = s_hist[bin];
                    if (acc + cnt >= rem) {
                        s_n_greater += acc;
                        s_remaining = rem - acc;
                        s_prefix |= (static_cast<uint32_t>(bin) << shift);
                        s_mask |= (0xffu << shift);
                        break;
                    }
                    acc += cnt;
                }
            }
            __syncthreads();
        }
        const uint32_t thresh = s_prefix;
        const int32_t n_gt = static_cast<int32_t>(s_n_greater);
        const int32_t n_eq_need = K_eff - n_gt;
        if (tid == 0) { s_gt_off = 0; s_eq_off = 0; }
        __syncthreads();
        for (int32_t base = elig_start; base < elig_end; base += 256) {
            int32_t b = base + tid;
            bool is_gt = false, is_eq = false;
            uint32_t u = 0u;
            if (b < elig_end) {
                float sc = effective_score(score_row, b, elig_start, successor_cofetch);
                if (valid_score(sc)) {
                    u = f32_to_ordered_u32(sc);
                    is_gt = (u > thresh);
                    is_eq = (u == thresh);
                }
            }
            uint32_t mg = b_ballot_32(is_gt), me = b_ballot_32(is_eq);
            uint32_t lm = (1u << lane) - 1u;
            int32_t ig = __popc(mg & lm), ie = __popc(me & lm);
            if (lane == 0) { s_warp_gt[warp_id] = __popc(mg); s_warp_eq[warp_id] = __popc(me); }
            __syncthreads();
            if (tid == 0) {
                int32_t sg = 0, se = 0;
                for (int w = 0; w < 8; ++w) {
                    int32_t cg = s_warp_gt[w], ce = s_warp_eq[w];
                    s_warp_gt[w] = sg; s_warp_eq[w] = se;
                    sg += cg; se += ce;
                }
                s_cgt = s_gt_off; s_gt_off += sg;
                s_ceq = s_eq_off; s_eq_off += se;
            }
            __syncthreads();
            if (is_gt) {
                int32_t dst = s_cgt + s_warp_gt[warp_id] + ig;
                if (dst < n_gt) { s_stage.top_u[dst] = u; s_top_blk[dst] = b; }
            }
            if (is_eq) {
                int32_t eqi = s_ceq + s_warp_eq[warp_id] + ie;
                if (eqi < n_eq_need) { int32_t dst = n_gt + eqi; s_stage.top_u[dst] = u; s_top_blk[dst] = b; }
            }
            __syncthreads();
        }
    }

    // Parallel Bitonic Sort: descending score, ascending block id tie-break
    int32_t P = 1;
    while (P < K_eff) P <<= 1;
    for (int32_t i = K_eff + tid; i < P; i += 256) { s_stage.top_u[i] = 0u; s_top_blk[i] = -1; }
    __syncthreads();
    for (int32_t k = 2; k <= P; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            for (int32_t idx = tid; idx < P; idx += 256) {
                int32_t ixj = idx ^ j;
                if (ixj > idx) {
                    bool asc = ((idx & k) == 0);
                    uint32_t ua = s_stage.top_u[idx], ub = s_stage.top_u[ixj];
                    int32_t  ba = s_top_blk[idx],     bb = s_top_blk[ixj];
                    if (asc ? topk_better(ub, bb, ua, ba) : topk_better(ua, ba, ub, bb)) {
                        s_stage.top_u[idx] = ub; s_top_blk[idx] = bb;
                        s_stage.top_u[ixj] = ua; s_top_blk[ixj] = ba;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Stage sparse page table & LRS into SMEM
    int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
    int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
    int64_t* lrs_row = last_selected_step + static_cast<int64_t>(h) * W;
    for (int32_t rel = tid; rel < s_cnt; rel += 256) {
        s_stage.sparse_g2c[rel] = g2c[sink + rel];
        s_sparse_lrs[rel] = lrs_row[sink + rel];
    }
    int n_words = (s_cnt + 31) >> 5;
    if (n_words > 64) n_words = 64;
    if (tid < n_words) s_prot[tid] = 0u;
    __syncthreads();

    // Protect hits & refresh LRS
    for (int32_t i = tid; i < K_eff; i += 256) {
        int32_t blk = s_top_blk[i];
        int32_t slot = (blk >= 0 && blk < M) ? c2g[blk] : INT32_MIN;
        s_top_slot[i] = slot;
        if (slot >= sink && slot < lstart) {
            int32_t rel = slot - sink;
            if (rel < kMaxSparseSlots) {
                atomicOr(&s_prot[rel >> 5], 1u << (rel & 31));
                s_sparse_lrs[rel] = step;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t max_c = (C < kMaxTransferCap) ? C : kMaxTransferCap;
        int32_t nm = 0;
        for (int32_t i = 0; i < K_eff && nm < max_c; ++i) {
            int32_t slot = s_top_slot[i];
            if (slot < 0 && slot != INT32_MIN) s_misses[nm++] = s_top_blk[i];
        }
        s_n_miss = nm;
    }
    __syncthreads();

    const int32_t n_miss_total = s_n_miss;
    uint64_t admitted_local = 0u;
    for (int32_t j = 0; j < n_miss_total; ++j) {
        int32_t my_rel = -1, my_empty = 0;
        int64_t my_lrs = (1LL << 62);
        for (int32_t rel = tid; rel < s_cnt; rel += 256) {
            if (rel < kMaxSparseSlots && (s_prot[rel >> 5] & (1u << (rel & 31)))) continue;
            int32_t cur_cpu = s_stage.sparse_g2c[rel];
            int32_t ce = (cur_cpu < 0) ? 1 : 0;
            int64_t cl = ce ? 0LL : s_sparse_lrs[rel];
            if (victim_better(rel, ce, cl, my_rel, my_empty, my_lrs)) {
                my_rel = rel; my_empty = ce; my_lrs = cl;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            int32_t o_rel = b_shfl_down_32(my_rel, off);
            int32_t o_emp = b_shfl_down_32(my_empty, off);
            int64_t o_lrs = static_cast<int64_t>(b_shfl_down_32(static_cast<long long>(my_lrs), off));
            if (victim_better(o_rel, o_emp, o_lrs, my_rel, my_empty, my_lrs)) {
                my_rel = o_rel; my_empty = o_emp; my_lrs = o_lrs;
            }
        }
        if (lane == 0) {
            s_red_rel[warp_id] = my_rel;
            s_red_empty[warp_id] = my_empty;
            s_red_lrs[warp_id] = my_lrs;
        }
        __syncthreads();
        if (tid == 0) {
            int32_t br = -1, be = 0;
            int64_t bl = (1LL << 62);
            for (int w = 0; w < 8; ++w) {
                if (victim_better(s_red_rel[w], s_red_empty[w], s_red_lrs[w], br, be, bl)) {
                    br = s_red_rel[w]; be = s_red_empty[w]; bl = s_red_lrs[w];
                }
            }
            s_best_rel = br;
            if (br >= 0) {
                int32_t best_slot = sink + br;
                if (br < kMaxSparseSlots) s_prot[br >> 5] |= (1u << (br & 31));
                int32_t old_cpu = s_stage.sparse_g2c[br];
                if (old_cpu >= 0 && old_cpu < M) c2g[old_cpu] = -1;
                int32_t new_cpu = s_misses[j];
                s_stage.sparse_g2c[br] = new_cpu;
                c2g[new_cpu] = best_slot;
                s_sparse_lrs[br] = step;
                src_cpu_blocks[h * C + j] = new_cpu;
                dst_gpu_slots[h * C + j]  = best_slot;
                admit_valid[h * C + j]    = 1;
                ++admitted_local;
            }
        }
        __syncthreads();
        if (s_best_rel < 0) break;
    }

    if (tid == 0 && admitted_local > 0u && admitted_counter != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(admitted_counter),
                  static_cast<unsigned long long>(admitted_local));
    }
    __syncthreads();
    for (int32_t rel = tid; rel < s_cnt; rel += 256) {
        g2c[sink + rel] = s_stage.sparse_g2c[rel];
        lrs_row[sink + rel] = s_sparse_lrs[rel];
    }
}

// ---- 3. Zero-Copy UVA & Staged Host KV -> GPU Hot Slab Gather (NHD FP16) ----

__global__ void uva_gather_int8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    const int32_t* __restrict__ src_blks, const int32_t* __restrict__ dst_slots,
    const uint8_t* __restrict__ valid,
    const int32_t* __restrict__ block_table,
    int32_t H_kv, int32_t C, int32_t M, int32_t W, int32_t B, int32_t D, int32_t P_cap
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= H_kv * C || !valid[task]) return;
    const int32_t h = task / C;
    const int32_t sb = src_blks[task], ds = dst_slots[task];
    if (h >= H_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    int64_t src_idx = 0;
    if (block_table != nullptr) {
        const int32_t phys = block_table[sb];
        if (phys < 0 || phys >= P_cap) return;
        src_idx = static_cast<int64_t>(phys) * H_kv + h;
    } else {
        src_idx = static_cast<int64_t>(h) * M + sb;
    }
    const int8_t* sk_src = cpu_k + src_idx * blk_elems;
    const int8_t* sv_src = cpu_v + src_idx * blk_elems;
    const float* ks_ptr = cpu_sk + src_idx * B;
    const float* vs_ptr = cpu_sv + src_idx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;

    if ((D & 3) == 0 && (((reinterpret_cast<uintptr_t>(sk_src) | reinterpret_cast<uintptr_t>(sv_src)) & 3u) == 0u)) {
        const int64_t vecs = blk_elems >> 2;
        const uint32_t* k4 = reinterpret_cast<const uint32_t*>(sk_src);
        const uint32_t* v4 = reinterpret_cast<const uint32_t*>(sv_src);
        for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
            int64_t base = v << 2;
            int64_t tok = base / D;
            int64_t d0  = base - tok * D;
            float ks = ks_ptr[tok], vs = vs_ptr[tok];
            uint32_t pk = k4[v], pv = v4[v];
            int8_t ck[4], cv[4];
            memcpy(ck, &pk, 4); memcpy(cv, &pv, 4);
            int64_t off = tok * tok_stride + d0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dk[off + i] = __float2half(static_cast<float>(ck[i]) * ks);
                dv[off + i] = __float2half(static_cast<float>(cv[i]) * vs);
            }
        }
    } else {
        for (int64_t idx = threadIdx.x; idx < blk_elems; idx += blockDim.x) {
            int64_t tok = idx / D, d = idx - tok * D;
            int64_t off = tok * tok_stride + d;
            dk[off] = __float2half(static_cast<float>(sk_src[idx]) * ks_ptr[tok]);
            dv[off] = __float2half(static_cast<float>(sv_src[idx]) * vs_ptr[tok]);
        }
    }
}

template <int D_CONST>
__global__ void uva_gather_wht4_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    const int32_t* __restrict__ src_blks, const int32_t* __restrict__ dst_slots,
    const uint8_t* __restrict__ valid,
    const int32_t* __restrict__ block_table,
    int32_t H_kv, int32_t C, int32_t M, int32_t W, int32_t B, int32_t P_cap
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= H_kv * C || !valid[task]) return;
    const int32_t h = task / C;
    const int32_t sb = src_blks[task], ds = dst_slots[task];
    if (h >= H_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) return;

    constexpr int32_t D_HALF = D_CONST / 2;
    const int64_t blk_bytes = static_cast<int64_t>(B) * D_HALF;
    int64_t src_idx = 0;
    if (block_table != nullptr) {
        const int32_t phys = block_table[sb];
        if (phys < 0 || phys >= P_cap) return;
        src_idx = static_cast<int64_t>(phys) * H_kv + h;
    } else {
        src_idx = static_cast<int64_t>(h) * M + sb;
    }
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(cpu_k) + src_idx * blk_bytes;
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(cpu_v) + src_idx * blk_bytes;
    const float* ks_ptr = cpu_sk + src_idx * B;
    const float* vs_ptr = cpu_sv + src_idx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk_src + static_cast<int64_t>(tok) * D_HALF, ks_ptr[tok],
                                                 signs, dk + static_cast<int64_t>(tok) * tok_stride, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv_src + static_cast<int64_t>(tok) * D_HALF, vs_ptr[tok],
                                                 signs, dv + static_cast<int64_t>(tok) * tok_stride, lane);
    }
}

// Non-UVA staged gather kernels (reads packed GPU staging buffer [n_valid, B, host_kv_dim])
__global__ void staged_gather_int8_kernel(
    const int8_t* __restrict__ st_k, const int8_t* __restrict__ st_v,
    const float* __restrict__ st_sk, const float* __restrict__ st_sv,
    const int32_t* __restrict__ th, const int32_t* __restrict__ ts,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    int32_t n_valid, int32_t H_kv, int32_t W, int32_t B, int32_t D
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= n_valid) return;
    const int32_t h = th[task], ds = ts[task];
    if (h < 0 || h >= H_kv || ds < 0 || ds >= W) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    const int8_t* sk_src = st_k + static_cast<int64_t>(task) * blk_elems;
    const int8_t* sv_src = st_v + static_cast<int64_t>(task) * blk_elems;
    const float* ks_ptr = st_sk + static_cast<int64_t>(task) * B;
    const float* vs_ptr = st_sv + static_cast<int64_t>(task) * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;
    for (int64_t idx = threadIdx.x; idx < blk_elems; idx += blockDim.x) {
        int64_t tok = idx / D, d = idx - tok * D;
        int64_t off = tok * tok_stride + d;
        dk[off] = __float2half(static_cast<float>(sk_src[idx]) * ks_ptr[tok]);
        dv[off] = __float2half(static_cast<float>(sv_src[idx]) * vs_ptr[tok]);
    }
}

template <int D_CONST>
__global__ void staged_gather_wht4_kernel(
    const int8_t* __restrict__ st_k, const int8_t* __restrict__ st_v,
    const float* __restrict__ st_sk, const float* __restrict__ st_sv,
    const float* __restrict__ signs,
    const int32_t* __restrict__ th, const int32_t* __restrict__ ts,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    int32_t n_valid, int32_t H_kv, int32_t W, int32_t B
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= n_valid) return;
    const int32_t h = th[task], ds = ts[task];
    if (h < 0 || h >= H_kv || ds < 0 || ds >= W) return;

    constexpr int32_t D_HALF = D_CONST / 2;
    const int64_t blk_bytes = static_cast<int64_t>(B) * D_HALF;
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(st_k) + static_cast<int64_t>(task) * blk_bytes;
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(st_v) + static_cast<int64_t>(task) * blk_bytes;
    const float* ks_ptr = st_sk + static_cast<int64_t>(task) * B;
    const float* vs_ptr = st_sv + static_cast<int64_t>(task) * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk_src + static_cast<int64_t>(tok) * D_HALF, ks_ptr[tok],
                                                 signs, dk + static_cast<int64_t>(tok) * tok_stride, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv_src + static_cast<int64_t>(tok) * D_HALF, vs_ptr[tok],
                                                 signs, dv + static_cast<int64_t>(tok) * tok_stride, lane);
    }
}

// ---- 4. 1-Launch Block-Boundary Flush + Ring Rotate + Seal + Zero + Rebind ----
// Handles BOTH linear fill (`new_blk < W`: flush & seal prev_slot = prev_blk, zero new_slot = new_blk, no ring rotate)
// AND sparse steady state (`new_blk >= W`: flush & seal tail_slot = W-1, copy -> ring_slot, zero W-1, rebind).

template <int D_CONST, bool SPHERE, bool WHT4>
__global__ void flush_rotate_seal_kernel(
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    int8_t* __restrict__ cpu_k, int8_t* __restrict__ cpu_v,
    float* __restrict__ cpu_sk, float* __restrict__ cpu_sv,
    int32_t* __restrict__ gpu_to_cpu, int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    const float* __restrict__ tail_k_min, const float* __restrict__ tail_k_max,
    int8_t* __restrict__ idx_k_min, int8_t* __restrict__ idx_k_max,
    float* __restrict__ idx_smin, float* __restrict__ idx_smax,
    const float* __restrict__ wht_signs,
    uint8_t* __restrict__ sphere_packed, float* __restrict__ sphere_scale, half* __restrict__ sphere_radii,
    int32_t H_kv, int32_t W, int32_t M, int32_t B, int32_t D_runtime, int32_t rope_dim,
    int32_t max_seq_len, int32_t local_blocks, int32_t lstart,
    int32_t cpu_M, int32_t cpu_dst_blk,
    int32_t static_pos, int64_t step,
    const long long* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_seq_len_ptr,
    const int64_t* __restrict__ d_step_ptr,
    const int32_t* __restrict__ d_flush_dst_phys,
    int32_t P_cap
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    int32_t pos = static_pos;
    if (d_pos_ptr != nullptr) pos = static_cast<int32_t>(*d_pos_ptr);
    else if (d_seq_len_ptr != nullptr) pos = *d_seq_len_ptr;
    if (pos <= 0 || pos >= max_seq_len) return;
    const int32_t new_blk = pos / B;
    if (pos != new_blk * B) return;   // not on a block boundary
    if (d_step_ptr != nullptr) step = *d_step_ptr;

    const int32_t prev_blk  = new_blk - 1;
    const int32_t prev_slot = (new_blk < W) ? prev_blk : (W - 1);
    const int32_t new_slot  = (new_blk < W) ? new_blk  : (W - 1);
    const int32_t ring_slot = (new_blk < W) ? -1 : canonical_ring_slot(prev_blk, lstart, local_blocks);
    const int32_t host_blk  = (cpu_dst_blk >= 0) ? cpu_dst_blk : prev_blk;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int32_t D = (D_CONST > 0) ? D_CONST : D_runtime;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t slot_stride = static_cast<int64_t>(B) * tok_stride;
    const int64_t head_off = static_cast<int64_t>(h) * D;
    const int64_t blk_elems = static_cast<int64_t>(B) * D;

    // 1) Quantize & flush prev_slot -> pinned host (or non-UVA flush staging at host_blk)
    int64_t dst_blk_idx = -1;
    if (d_flush_dst_phys != nullptr) {
        const int32_t phys = *d_flush_dst_phys;
        if (phys >= 0 && phys < P_cap) dst_blk_idx = static_cast<int64_t>(phys) * H_kv + h;
    } else if (host_blk >= 0 && host_blk < cpu_M) {
        dst_blk_idx = static_cast<int64_t>(h) * cpu_M + host_blk;
    }
    if (prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M && dst_blk_idx >= 0) {
        const int64_t src_base = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
        float* sk_ptr = cpu_sk + dst_blk_idx * B;
        float* sv_ptr = cpu_sv + dst_blk_idx * B;
        if constexpr (WHT4) {
            constexpr int32_t DH = D_CONST / 2;
            uint8_t* dk = reinterpret_cast<uint8_t*>(cpu_k) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            uint8_t* dv = reinterpret_cast<uint8_t*>(cpu_v) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            for (int32_t t = warp_id; t < B; t += 8) {
                const half* tk = hot_k + src_base + static_cast<int64_t>(t) * tok_stride;
                const half* tv = hot_v + src_base + static_cast<int64_t>(t) * tok_stride;
                quantize_vec_wht4_warp<half, D_CONST>(tk, wht_signs, dk + static_cast<int64_t>(t) * DH, sk_ptr + t, lane);
                quantize_vec_wht4_warp<half, D_CONST>(tv, wht_signs, dv + static_cast<int64_t>(t) * DH, sv_ptr + t, lane);
            }
        } else {
            int8_t* dk = cpu_k + dst_blk_idx * blk_elems;
            int8_t* dv = cpu_v + dst_blk_idx * blk_elems;
            for (int32_t t = warp_id; t < B; t += 8) {
                const half* tk = hot_k + src_base + static_cast<int64_t>(t) * tok_stride;
                const half* tv = hot_v + src_base + static_cast<int64_t>(t) * tok_stride;
                quantize_token_int8_warp<half>(tk, tv, dk + static_cast<int64_t>(t) * D, dv + static_cast<int64_t>(t) * D,
                                               sk_ptr + t, sv_ptr + t, D, lane);
            }
        }
    }

    // 2) Copy prev_slot -> ring_slot when rotating into local ring
    if (ring_slot >= 0 && ring_slot < W && ring_slot != prev_slot) {
        const int64_t src_base = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
        const int64_t dst_base = static_cast<int64_t>(ring_slot) * slot_stride + head_off;
        for (int64_t idx = tid; idx < blk_elems; idx += 256) {
            int64_t t = idx / D, d = idx - t * D;
            int64_t off = t * tok_stride + d;
            hot_k[dst_base + off] = hot_k[src_base + off];
            hot_v[dst_base + off] = hot_v[src_base + off];
        }
    }

    // 3) Seal completed block into GPU index (BEFORE zeroing new_slot, since prev_slot == new_slot == W-1!)
    if constexpr (SPHERE) {
        // Externally scored layer (--basinkv-qsa trunk): no sphere index to seal.
        if (sphere_packed != nullptr && warp_id == 0 && prev_slot >= 0 && prev_blk >= 0 && prev_blk < M) {
            const int64_t src_base = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
            const int64_t bidx = static_cast<int64_t>(h) * M + prev_blk;
            seal_sphere_block_warp<half, D_CONST>(
                hot_k + src_base, tok_stride, wht_signs, B, rope_dim,
                sphere_packed + bidx * (D_CONST / 2), sphere_scale + bidx, sphere_radii + bidx * 2, lane);
        }
    } else {
        if (prev_blk >= 0 && prev_blk < M && tail_k_min != nullptr && idx_k_min != nullptr) {
            const int64_t bidx = static_cast<int64_t>(h) * M + prev_blk;
            seal_quest_int8_head(
                tail_k_min + static_cast<int64_t>(h) * D, tail_k_max + static_cast<int64_t>(h) * D,
                idx_k_min + bidx * D, idx_k_max + bidx * D,
                idx_smin + bidx, idx_smax + bidx, D, warp_id, lane);
        }
    }

    __syncthreads();

    // 4) Zero new_slot
    if (new_slot >= 0 && new_slot < W) {
        const int64_t dst_base = static_cast<int64_t>(new_slot) * slot_stride + head_off;
        const half zf = __float2half(0.0f);
        for (int64_t idx = tid; idx < blk_elems; idx += 256) {
            int64_t t = idx / D, d = idx - t * D;
            int64_t off = t * tok_stride + d;
            hot_k[dst_base + off] = zf;
            hot_v[dst_base + off] = zf;
        }
    }

    // 5) Rebind page tables (ring first, then new open slot)
    if (tid == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

// ---- 5. Single-Token Decode Append (Dynamic / CUDA-Graph-Safe & Eager) ----
// Grid: (1), Block: (256). Writes hot_k/hot_v using __float2half (bit-identical to store_f16!),
// updates open-tail FP32 extrema (Quest mode), rebinds on off == 0, updates *d_seq_len and *d_eff_pos.
__global__ void append_decode_token_kernel(
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    float* __restrict__ tail_k_min, float* __restrict__ tail_k_max,
    int32_t* __restrict__ gpu_to_cpu, int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    const float* __restrict__ k_new, const float* __restrict__ v_new,
    const long long* __restrict__ d_pos_ptr,
    int32_t* __restrict__ d_seq_len, const int64_t* __restrict__ d_step_ptr,
    long long* __restrict__ d_eff_pos,
    int32_t static_pos, int64_t static_step,
    int32_t H_kv, int32_t W, int32_t M, int32_t B, int32_t D, int32_t max_seq_len
) {
    int32_t pos = static_pos;
    if (d_pos_ptr != nullptr) pos = static_cast<int32_t>(*d_pos_ptr);
    else if (static_pos < 0 && d_seq_len != nullptr) pos = *d_seq_len;
    if (pos < 0 || pos >= max_seq_len) return;
    int64_t step = (d_step_ptr != nullptr) ? (*d_step_ptr) : static_step;

    const int32_t blk = pos / B;
    const int32_t off = pos - blk * B;
    const int32_t dst_slot = (blk < W) ? blk : (W - 1);
    const int32_t dst_row  = dst_slot * B + off;
    const int64_t total    = static_cast<int64_t>(H_kv) * D;
    const int64_t row_off  = static_cast<int64_t>(dst_row) * total;

    for (int64_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const half kv = __float2half(k_new[idx]);
        const half vv = __float2half(v_new[idx]);
        hot_k[row_off + idx] = kv;
        hot_v[row_off + idx] = vv;

        if (tail_k_min != nullptr) {
            const float f = __half2float(kv);
            if (off == 0) {
                tail_k_min[idx] = f;
                tail_k_max[idx] = f;
            } else {
                tail_k_min[idx] = fminf(tail_k_min[idx], f);
                tail_k_max[idx] = fmaxf(tail_k_max[idx], f);
            }
        }
        if (off == 0) {
            int32_t h = static_cast<int32_t>(idx / D);
            int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);
            if (d == 0) {
                rebind_slot(gpu_to_cpu + static_cast<int64_t>(h) * W,
                            cpu_to_gpu + static_cast<int64_t>(h) * M, W, M, dst_slot, blk);
                last_selected_step[static_cast<int64_t>(h) * W + dst_slot] = step;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (d_seq_len) *d_seq_len = pos + 1;
        if (d_eff_pos) *d_eff_pos = static_cast<long long>(dst_row);
    }
}

// ---- 6. Prefill Block Quantize + Index Seal Kernels ----
// Quantize `n_blks` full blocks starting at `blk0` directly from FP32 NHD `[n_tokens, H_kv, D]`
// (token offset `tok0 = blk0 * B - start_pos`, may start mid-block if handled separately; here all
// tokens of each full block lie inside `k_in`/`v_in`, OR come from host/hot_k for boundary block).

template <int D_CONST, bool SPHERE, bool WHT4>
__global__ void prefill_seal_full_blocks_kernel(
    const float* __restrict__ k_in, const float* __restrict__ v_in, // NHD FP32 [n_tok, H_kv, D]
    int8_t* __restrict__ cpu_k, int8_t* __restrict__ cpu_v,
    float* __restrict__ cpu_sk, float* __restrict__ cpu_sv,
    int8_t* __restrict__ idx_k_min, int8_t* __restrict__ idx_k_max,
    float* __restrict__ idx_smin, float* __restrict__ idx_smax,
    const float* __restrict__ wht_signs,
    uint8_t* __restrict__ sphere_packed, float* __restrict__ sphere_scale, half* __restrict__ sphere_radii,
    const int32_t* __restrict__ block_table,
    int32_t H_kv, int32_t M, int32_t cpu_M, int32_t B, int32_t D_runtime, int32_t rope_dim,
    int32_t blk0, int32_t cpu_blk0, int32_t n_blks, int32_t in_tok_offset, int32_t P_cap
) {
    const int32_t bi = static_cast<int32_t>(blockIdx.x);
    const int32_t h  = static_cast<int32_t>(blockIdx.y);
    if (bi >= n_blks || h >= H_kv) return;

    const int32_t blk     = blk0 + bi;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int32_t D = (D_CONST > 0) ? D_CONST : D_runtime;
    const int64_t in_tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t in_blk_base = static_cast<int64_t>(in_tok_offset + bi * B) * in_tok_stride + static_cast<int64_t>(h) * D;

    // 1) Quantize each token in block -> host KV (skipped when cpu_k == nullptr for index-only rebuild)
    if (cpu_k != nullptr) {
        int64_t dst_blk_idx = -1;
        if (block_table != nullptr) {
            const int32_t phys = block_table[blk];
            if (phys >= 0 && phys < P_cap) dst_blk_idx = static_cast<int64_t>(phys) * H_kv + h;
        } else {
            const int32_t cpu_blk = cpu_blk0 + bi;
            dst_blk_idx = static_cast<int64_t>(h) * cpu_M + cpu_blk;
        }
        if (dst_blk_idx >= 0) {
            float* sk_ptr = cpu_sk + dst_blk_idx * B;
            float* sv_ptr = cpu_sv + dst_blk_idx * B;
            if constexpr (WHT4) {
                constexpr int32_t DH = D_CONST / 2;
                uint8_t* dk = reinterpret_cast<uint8_t*>(cpu_k) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
                uint8_t* dv = reinterpret_cast<uint8_t*>(cpu_v) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
                for (int32_t t = warp_id; t < B; t += 8) {
                    const float* tk = k_in + in_blk_base + static_cast<int64_t>(t) * in_tok_stride;
                    const float* tv = v_in + in_blk_base + static_cast<int64_t>(t) * in_tok_stride;
                    quantize_vec_wht4_warp<float, D_CONST>(tk, wht_signs, dk + static_cast<int64_t>(t) * DH, sk_ptr + t, lane);
                    quantize_vec_wht4_warp<float, D_CONST>(tv, wht_signs, dv + static_cast<int64_t>(t) * DH, sv_ptr + t, lane);
                }
            } else {
                int8_t* dk = cpu_k + dst_blk_idx * (static_cast<int64_t>(B) * D);
                int8_t* dv = cpu_v + dst_blk_idx * (static_cast<int64_t>(B) * D);
                for (int32_t t = warp_id; t < B; t += 8) {
                    const float* tk = k_in + in_blk_base + static_cast<int64_t>(t) * in_tok_stride;
                    const float* tv = v_in + in_blk_base + static_cast<int64_t>(t) * in_tok_stride;
                    quantize_token_int8_warp<float>(tk, tv, dk + static_cast<int64_t>(t) * D, dv + static_cast<int64_t>(t) * D,
                                                    sk_ptr + t, sv_ptr + t, D, lane);
                }
            }
        }
    }

    // 2) Seal GPU index for block `blk`
    const int64_t idx_blk = static_cast<int64_t>(h) * M + blk;
    if constexpr (SPHERE) {
        // Externally scored layer (--basinkv-qsa trunk): no sphere index to seal.
        if (sphere_packed != nullptr && warp_id == 0) {
            seal_sphere_block_warp<float, D_CONST>(
                k_in + in_blk_base, in_tok_stride, wht_signs, B, rope_dim,
                sphere_packed + idx_blk * (D_CONST / 2), sphere_scale + idx_blk, sphere_radii + idx_blk * 2, lane);
        }
    } else if (idx_k_min != nullptr) {
        // Compute exact per-dim min/max across B tokens into shared memory, then outward-round into INT8
        extern __shared__ float smem_mm[];
        float* s_min = smem_mm;
        float* s_max = smem_mm + D;
        for (int32_t d = tid; d < D; d += 256) {
            float mn = __half2float(__float2half(k_in[in_blk_base + d]));
            float mx = mn;
            for (int32_t t = 1; t < B; ++t) {
                float f = __half2float(__float2half(k_in[in_blk_base + static_cast<int64_t>(t) * in_tok_stride + d]));
                mn = fminf(mn, f);
                mx = fmaxf(mx, f);
            }
            s_min[d] = mn;
            s_max[d] = mx;
        }
        __syncthreads();
        seal_quest_int8_head(s_min, s_max, idx_k_min + idx_blk * D, idx_k_max + idx_blk * D,
                             idx_smin + idx_blk, idx_smax + idx_blk, D, warp_id, lane);
    }
}

// Seal & quantize ONE full block already sitting in FP16 hot_k/hot_v[src_slot] -> host[host_blk] & index[blk]
template <int D_CONST, bool SPHERE, bool WHT4>
__global__ void seal_hot_slot_block_kernel(
    const half* __restrict__ hot_k, const half* __restrict__ hot_v,
    int8_t* __restrict__ cpu_k, int8_t* __restrict__ cpu_v,
    float* __restrict__ cpu_sk, float* __restrict__ cpu_sv,
    int8_t* __restrict__ idx_k_min, int8_t* __restrict__ idx_k_max,
    float* __restrict__ idx_smin, float* __restrict__ idx_smax,
    const float* __restrict__ wht_signs,
    uint8_t* __restrict__ sphere_packed, float* __restrict__ sphere_scale, half* __restrict__ sphere_radii,
    const int32_t* __restrict__ block_table,
    int32_t H_kv, int32_t M, int32_t cpu_M, int32_t B, int32_t D_runtime, int32_t rope_dim,
    int32_t src_slot, int32_t blk, int32_t host_blk, int32_t P_cap
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int32_t D = (D_CONST > 0) ? D_CONST : D_runtime;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t src_base = static_cast<int64_t>(src_slot) * B * tok_stride + static_cast<int64_t>(h) * D;
    int64_t dst_blk_idx = -1;
    if (block_table != nullptr) {
        const int32_t phys = block_table[blk];
        if (phys >= 0 && phys < P_cap) dst_blk_idx = static_cast<int64_t>(phys) * H_kv + h;
    } else {
        dst_blk_idx = static_cast<int64_t>(h) * cpu_M + host_blk;
    }

    if (dst_blk_idx >= 0) {
        float* sk_ptr = cpu_sk + dst_blk_idx * B;
        float* sv_ptr = cpu_sv + dst_blk_idx * B;
        if constexpr (WHT4) {
            constexpr int32_t DH = D_CONST / 2;
            uint8_t* dk = reinterpret_cast<uint8_t*>(cpu_k) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            uint8_t* dv = reinterpret_cast<uint8_t*>(cpu_v) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            for (int32_t t = warp_id; t < B; t += 8) {
                const half* tk = hot_k + src_base + static_cast<int64_t>(t) * tok_stride;
                const half* tv = hot_v + src_base + static_cast<int64_t>(t) * tok_stride;
                quantize_vec_wht4_warp<half, D_CONST>(tk, wht_signs, dk + static_cast<int64_t>(t) * DH, sk_ptr + t, lane);
                quantize_vec_wht4_warp<half, D_CONST>(tv, wht_signs, dv + static_cast<int64_t>(t) * DH, sv_ptr + t, lane);
            }
        } else {
            int8_t* dk = cpu_k + dst_blk_idx * (static_cast<int64_t>(B) * D);
            int8_t* dv = cpu_v + dst_blk_idx * (static_cast<int64_t>(B) * D);
            for (int32_t t = warp_id; t < B; t += 8) {
                const half* tk = hot_k + src_base + static_cast<int64_t>(t) * tok_stride;
                const half* tv = hot_v + src_base + static_cast<int64_t>(t) * tok_stride;
                quantize_token_int8_warp<half>(tk, tv, dk + static_cast<int64_t>(t) * D, dv + static_cast<int64_t>(t) * D,
                                               sk_ptr + t, sv_ptr + t, D, lane);
            }
        }
    }

    const int64_t idx_blk = static_cast<int64_t>(h) * M + blk;
    if constexpr (SPHERE) {
        // Externally scored layer (--basinkv-qsa trunk): no sphere index to seal.
        if (sphere_packed != nullptr && warp_id == 0) {
            seal_sphere_block_warp<half, D_CONST>(
                hot_k + src_base, tok_stride, wht_signs, B, rope_dim,
                sphere_packed + idx_blk * (D_CONST / 2), sphere_scale + idx_blk, sphere_radii + idx_blk * 2, lane);
        }
    } else if (idx_k_min != nullptr) {
        extern __shared__ float smem_mm[];
        float* s_min = smem_mm;
        float* s_max = smem_mm + D;
        for (int32_t d = tid; d < D; d += 256) {
            float mn = __half2float(hot_k[src_base + d]);
            float mx = mn;
            for (int32_t t = 1; t < B; ++t) {
                float f = __half2float(hot_k[src_base + static_cast<int64_t>(t) * tok_stride + d]);
                mn = fminf(mn, f);
                mx = fmaxf(mx, f);
            }
            s_min[d] = mn;
            s_max[d] = mx;
        }
        __syncthreads();
        seal_quest_int8_head(s_min, s_max, idx_k_min + idx_blk * D, idx_k_max + idx_blk * D,
                             idx_smin + idx_blk, idx_smax + idx_blk, D, warp_id, lane);
    }
}

// Copy `count` contiguous FP32 NHD rows from `k_in`/`v_in` [in_row0 ..) into FP16 NHD `hot_k`/`hot_v` [dst_row0 ..)
__global__ void copy_f32_to_f16_rows_kernel(
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    int64_t in_row0, int64_t dst_row0, int32_t count, int32_t row_elems
) {
    const int64_t total = static_cast<int64_t>(count) * row_elems;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t src_i = in_row0 * row_elems + idx;
    const int64_t dst_i = dst_row0 * row_elems + idx;
    hot_k[dst_i] = __float2half(k_in[src_i]);
    hot_v[dst_i] = __float2half(v_in[src_i]);
}

// Recompute exact FP32 tail_k_min / tail_k_max from hot_k[slot][0 .. valid_toks)
__global__ void recompute_tail_extrema_kernel(
    const half* __restrict__ hot_k, float* __restrict__ tail_k_min, float* __restrict__ tail_k_max,
    int32_t H_kv, int32_t B, int32_t D, int32_t slot, int32_t valid_toks
) {
    const int64_t total = static_cast<int64_t>(H_kv) * D;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t h = static_cast<int32_t>(idx / D);
    const int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);
    if (valid_toks <= 0) {
        tail_k_min[idx] = 0.0f;
        tail_k_max[idx] = 0.0f;
        return;
    }
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D + d;
    float mn = __half2float(hot_k[base]);
    float mx = mn;
    for (int32_t t = 1; t < valid_toks; ++t) {
        float f = __half2float(hot_k[base + static_cast<int64_t>(t) * tok_stride]);
        mn = fminf(mn, f);
        mx = fmaxf(mx, f);
    }
    tail_k_min[idx] = mn;
    tail_k_max[idx] = mx;
}

// Zero `count` rows starting at `dst_row0` in hot_k/hot_v
__global__ void zero_f16_rows_kernel(half* hot_k, half* hot_v, int64_t dst_row0, int32_t count, int32_t row_elems) {
    const int64_t total = static_cast<int64_t>(count) * row_elems;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t dst_i = dst_row0 * row_elems + idx;
    hot_k[dst_i] = __float2half(0.0f);
    hot_v[dst_i] = __float2half(0.0f);
}

// ---- 7. Materialize Logical Range [row0, row0 + count) -> Contiguous NHD FP16 ----
// Dequantizes full-block rows from pinned host KV (INT8 or WHT-INT4) and copies any unsealed
// open-tail rows (`row >= flushed_blks * B`) directly from hot_k/hot_v[tail_slot].

__global__ void materialize_range_int8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const half* __restrict__ hot_k, const half* __restrict__ hot_v,
    half* __restrict__ dst_k, half* __restrict__ dst_v,
    const int32_t* __restrict__ block_table,
    int32_t H_kv, int32_t M, int32_t B, int32_t D,
    int32_t row0, int32_t count, int32_t flushed_rows, int32_t tail_slot, int32_t P_cap
) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (r >= count || h >= H_kv) return;
    const int32_t log_row = row0 + r;
    const int64_t dst_off = (static_cast<int64_t>(r) * H_kv + h) * D;

    if (log_row < flushed_rows) {
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        int64_t bidx = 0;
        if (block_table != nullptr) {
            const int32_t phys = block_table[blk];
            if (phys < 0 || phys >= P_cap) return;
            bidx = static_cast<int64_t>(phys) * H_kv + h;
        } else {
            bidx = static_cast<int64_t>(h) * M + blk;
        }
        const int64_t src_base = (bidx * B + off) * D;
        const float ks = cpu_sk[bidx * B + off];
        const float vs = cpu_sv[bidx * B + off];
        for (int32_t d = threadIdx.x; d < D; d += blockDim.x) {
            dst_k[dst_off + d] = __float2half(static_cast<float>(cpu_k[src_base + d]) * ks);
            dst_v[dst_off + d] = __float2half(static_cast<float>(cpu_v[src_base + d]) * vs);
        }
    } else {
        const int32_t off = log_row - flushed_rows;
        const int64_t hot_row = static_cast<int64_t>(tail_slot) * B + off;
        const int64_t src_off = (hot_row * H_kv + h) * D;
        for (int32_t d = threadIdx.x; d < D; d += blockDim.x) {
            dst_k[dst_off + d] = hot_k[src_off + d];
            dst_v[dst_off + d] = hot_v[src_off + d];
        }
    }
}

template <int D_CONST>
__global__ void materialize_range_wht4_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs,
    const half* __restrict__ hot_k, const half* __restrict__ hot_v,
    half* __restrict__ dst_k, half* __restrict__ dst_v,
    const int32_t* __restrict__ block_table,
    int32_t H_kv, int32_t M, int32_t B,
    int32_t row0, int32_t count, int32_t flushed_rows, int32_t tail_slot, int32_t P_cap
) {
    // 1 warp per (row, h) -> 8 warps per block
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t item = static_cast<int32_t>(blockIdx.x) * 8 + warp_id;
    const int32_t total_items = count * H_kv;
    if (item >= total_items) return;
    const int32_t r = item / H_kv;
    const int32_t h = item - r * H_kv;
    const int32_t log_row = row0 + r;
    const int64_t dst_off = static_cast<int64_t>(item) * D_CONST;

    if (log_row < flushed_rows) {
        constexpr int32_t DH = D_CONST / 2;
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        int64_t bidx = 0;
        if (block_table != nullptr) {
            const int32_t phys = block_table[blk];
            if (phys < 0 || phys >= P_cap) return;
            bidx = static_cast<int64_t>(phys) * H_kv + h;
        } else {
            bidx = static_cast<int64_t>(h) * M + blk;
        }
        const int64_t src_base = (bidx * B + off) * DH;
        const uint8_t* sk = reinterpret_cast<const uint8_t*>(cpu_k) + src_base;
        const uint8_t* sv = reinterpret_cast<const uint8_t*>(cpu_v) + src_base;
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk, cpu_sk[bidx * B + off], signs, dst_k + dst_off, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv, cpu_sv[bidx * B + off], signs, dst_v + dst_off, lane);
    } else {
        const int32_t off = log_row - flushed_rows;
        const int64_t hot_row = static_cast<int64_t>(tail_slot) * B + off;
        const int64_t src_off = (hot_row * H_kv + h) * D_CONST;
        for (int32_t d = lane; d < D_CONST; d += 32) {
            dst_k[dst_off + d] = hot_k[src_off + d];
            dst_v[dst_off + d] = hot_v[src_off + d];
        }
    }
}

// Re-seed hot slab from host KV according to `gpu_to_cpu[H_kv, W]` (for truncate / prefill / import)
__global__ void reseed_hot_from_host_int8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const int32_t* __restrict__ gpu_to_cpu,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    const int32_t* __restrict__ block_table,
    int32_t H_kv, int32_t M, int32_t W, int32_t B, int32_t D,
    int32_t flushed_blks, int32_t P_cap
) {
    const int32_t slot = static_cast<int32_t>(blockIdx.x);
    const int32_t h    = static_cast<int32_t>(blockIdx.y);
    if (slot >= W || h >= H_kv) return;
    const int32_t blk = gpu_to_cpu[static_cast<int64_t>(h) * W + slot];
    if (blk < 0 || blk >= flushed_blks) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    int64_t bidx = 0;
    if (block_table != nullptr) {
        const int32_t phys = block_table[blk];
        if (phys < 0 || phys >= P_cap) return;
        bidx = static_cast<int64_t>(phys) * H_kv + h;
    } else {
        bidx = static_cast<int64_t>(h) * M + blk;
    }
    const int8_t* sk_src = cpu_k + bidx * blk_elems;
    const int8_t* sv_src = cpu_v + bidx * blk_elems;
    const float* ks_ptr = cpu_sk + bidx * B;
    const float* vs_ptr = cpu_sv + bidx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t dst_base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;
    for (int64_t idx = threadIdx.x; idx < blk_elems; idx += blockDim.x) {
        int64_t tok = idx / D, d = idx - tok * D;
        int64_t off = tok * tok_stride + d;
        dk[off] = __float2half(static_cast<float>(sk_src[idx]) * ks_ptr[tok]);
        dv[off] = __float2half(static_cast<float>(sv_src[idx]) * vs_ptr[tok]);
    }
}

template <int D_CONST>
__global__ void reseed_hot_from_host_wht4_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs, const int32_t* __restrict__ gpu_to_cpu,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    const int32_t* __restrict__ block_table,
    int32_t H_kv, int32_t M, int32_t W, int32_t B, int32_t flushed_blks, int32_t P_cap
) {
    const int32_t slot = static_cast<int32_t>(blockIdx.x);
    const int32_t h    = static_cast<int32_t>(blockIdx.y);
    if (slot >= W || h >= H_kv) return;
    const int32_t blk = gpu_to_cpu[static_cast<int64_t>(h) * W + slot];
    if (blk < 0 || blk >= flushed_blks) return;

    constexpr int32_t DH = D_CONST / 2;
    int64_t bidx = 0;
    if (block_table != nullptr) {
        const int32_t phys = block_table[blk];
        if (phys < 0 || phys >= P_cap) return;
        bidx = static_cast<int64_t>(phys) * H_kv + h;
    } else {
        bidx = static_cast<int64_t>(h) * M + blk;
    }
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(cpu_k) + bidx * (static_cast<int64_t>(B) * DH);
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(cpu_v) + bidx * (static_cast<int64_t>(B) * DH);
    const float* ks_ptr = cpu_sk + bidx * B;
    const float* vs_ptr = cpu_sv + bidx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t dst_base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk_src + static_cast<int64_t>(tok) * DH, ks_ptr[tok],
                                                 signs, dk + static_cast<int64_t>(tok) * tok_stride, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv_src + static_cast<int64_t>(tok) * DH, vs_ptr[tok],
                                                 signs, dv + static_cast<int64_t>(tok) * tok_stride, lane);
    }
}

// Convert FP16 NHD [n_rows, H_kv, D] -> FP32 NHD [n_rows, H_kv, D] (for import_rows_f16)
__global__ void f16_to_f32_kernel(const half* src, float* dst, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

// ============================================================================
// ---- 8. Opt-in Q8_0 GPU Hot Slab Helpers & Kernels (WHI-1372, P2-C) ----
// ============================================================================

__device__ __forceinline__ float2 load_q8_pair_f32(const int8_t* codes, const half* scales, int32_t d0) {
    const float sc = __half2float(scales[d0 >> 5]);
    return make_float2(static_cast<float>(codes[d0]) * sc, static_cast<float>(codes[d0 + 1]) * sc);
}

__device__ __forceinline__ void quantize_token_int8_from_q8_warp(
    const int8_t* __restrict__ tk_c, const half* __restrict__ tk_s,
    const int8_t* __restrict__ tv_c, const half* __restrict__ tv_s,
    int8_t* __restrict__ dtk, int8_t* __restrict__ dtv,
    float* __restrict__ out_sk, float* __restrict__ out_sv,
    int32_t D, int lane
) {
    float mk = 0.0f, mv = 0.0f;
    for (int32_t d = lane; d < D; d += 32) {
        float fk = fabsf(static_cast<float>(tk_c[d]) * __half2float(tk_s[d >> 5]));
        float fv = fabsf(static_cast<float>(tv_c[d]) * __half2float(tv_s[d >> 5]));
        if (fk > mk) mk = fk;
        if (fv > mv) mv = fv;
    }
    mk = warp_max_all_f32(mk);
    mv = warp_max_all_f32(mv);
    float sk = fmaxf(__fdiv_rn(mk, 127.0f), 1e-7f);
    float sv = fmaxf(__fdiv_rn(mv, 127.0f), 1e-7f);
    float inv_sk = __fdiv_rn(1.0f, sk);
    float inv_sv = __fdiv_rn(1.0f, sv);
    if (lane == 0) {
        *out_sk = sk;
        *out_sv = sv;
    }
    for (int32_t d = lane; d < D; d += 32) {
        float fk = static_cast<float>(tk_c[d]) * __half2float(tk_s[d >> 5]);
        float fv = static_cast<float>(tv_c[d]) * __half2float(tv_s[d >> 5]);
        dtk[d] = static_cast<int8_t>(fminf(fmaxf(rintf(fk * inv_sk), -127.0f), 127.0f));
        dtv[d] = static_cast<int8_t>(fminf(fmaxf(rintf(fv * inv_sv), -127.0f), 127.0f));
    }
}

template <int D_CONST>
__device__ __forceinline__ void quantize_vec_wht4_from_q8_warp(
    const int8_t* __restrict__ src_c, const half* __restrict__ src_s,
    const float* __restrict__ signs,
    uint8_t* __restrict__ dst_packed, float* __restrict__ out_scale, int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 p = load_q8_pair_f32(src_c, src_s, d0);
        float2 s = load_pair_f32<float>(signs + d0);
        v[2 * c]     = p.x * s.x;
        v[2 * c + 1] = p.y * s.y;
    }
    warp_wht_inplace<D_CONST>(v, lane);
    float lm = 0.0f;
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabsf(v[i]);
        if (isnan(a) || a > lm) lm = a;
    }
    float scale = fmaxf(warp_max_all_f32(lm) / 7.0f, 1e-30f);
    if (lane == 0) *out_scale = scale;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int q0 = static_cast<int>(fminf(fmaxf(rintf(v[2 * c] / scale), -7.0f), 7.0f));
        int q1 = static_cast<int>(fminf(fmaxf(rintf(v[2 * c + 1] / scale), -7.0f), 7.0f));
        dst_packed[c * 32 + lane] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

__device__ __forceinline__ void dequantize_token_int8_to_q8_warp(
    const int8_t* __restrict__ sk_src, const int8_t* __restrict__ sv_src,
    float ks, float vs,
    int8_t* __restrict__ dk_c, half* __restrict__ dk_s,
    int8_t* __restrict__ dv_c, half* __restrict__ dv_s,
    int32_t D, int lane
) {
    const int32_t n_groups = D >> 5;
    for (int32_t g = 0; g < n_groups; ++g) {
        const int32_t d = (g << 5) + lane;
        const float fk = static_cast<float>(sk_src[d]) * ks;
        const float fv = static_cast<float>(sv_src[d]) * vs;
        const float dk = warp_max_all_f32(fabsf(fk)) / 127.0f;
        const float dv = warp_max_all_f32(fabsf(fv)) / 127.0f;
        const float idk = (dk > 0.0f) ? (1.0f / dk) : 0.0f;
        const float idv = (dv > 0.0f) ? (1.0f / dv) : 0.0f;
        dk_c[d] = static_cast<int8_t>(fminf(fmaxf(rintf(fk * idk), -127.0f), 127.0f));
        dv_c[d] = static_cast<int8_t>(fminf(fmaxf(rintf(fv * idv), -127.0f), 127.0f));
        if (lane == 0) {
            dk_s[g] = __float2half(dk);
            dv_s[g] = __float2half(dv);
        }
    }
}

template <int D_CONST>
__device__ __forceinline__ void dequantize_vec_wht4_to_q8_warp(
    const uint8_t* __restrict__ src_packed, float scale, const float* __restrict__ signs,
    int8_t* __restrict__ dst_c, half* __restrict__ dst_s, int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        uint8_t b = src_packed[c * 32 + lane];
        v[2 * c]     = static_cast<float>(static_cast<int>(b & 0xFu) - 8) * scale;
        v[2 * c + 1] = static_cast<float>(static_cast<int>((b >> 4) & 0xFu) - 8) * scale;
    }
    warp_wht_inplace<D_CONST>(v, lane);
#pragma unroll
    for (int c = 0; c < C; ++c) {
        const int32_t d0 = c * 64 + 2 * lane;
        const float2 s = load_pair_f32<float>(signs + d0);
        const float x0 = v[2 * c] * s.x;
        const float x1 = v[2 * c + 1] * s.y;
        float m = fmaxf(fabsf(x0), fabsf(x1));
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float o = b_shfl_xor_32(m, off);
            if (isnan(o) || o > m) m = o;
        }
        const float d  = m / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst_c[d0]     = static_cast<int8_t>(fminf(fmaxf(rintf(x0 * id), -127.0f), 127.0f));
        dst_c[d0 + 1] = static_cast<int8_t>(fminf(fmaxf(rintf(x1 * id), -127.0f), 127.0f));
        if ((lane & 15) == 0) {
            dst_s[2 * c + (lane >> 4)] = __float2half(d);
        }
    }
}

template <int D_CONST>
__device__ __forceinline__ void seal_sphere_block_from_q8_warp(
    const int8_t* __restrict__ k_blk_c, const half* __restrict__ k_blk_s,
    int64_t tok_stride, int64_t sc_tok_stride,
    const float* __restrict__ signs, int32_t B, int32_t rope_dim,
    uint8_t* __restrict__ dst_packed, float* __restrict__ dst_scale, half* __restrict__ dst_radii,
    int lane
) {
    constexpr int C = D_CONST / 64;
    float mu[2 * C];
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) mu[i] = 0.0f;

    for (int32_t t = 0; t < B; ++t) {
        const int8_t* row_c = k_blk_c + static_cast<int64_t>(t) * tok_stride;
        const half*   row_s = k_blk_s + static_cast<int64_t>(t) * sc_tok_stride;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            int d0 = c * 64 + 2 * lane;
            float2 p = load_q8_pair_f32(row_c, row_s, d0);
            mu[2 * c]     += p.x;
            mu[2 * c + 1] += p.y;
        }
    }
    const float inv_B = 1.0f / static_cast<float>(B);
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) mu[i] *= inv_B;

    float max_sq_rope = 0.0f, max_sq_nope = 0.0f;
    if (B > 1) {
        for (int32_t t = 0; t < B; ++t) {
            const int8_t* row_c = k_blk_c + static_cast<int64_t>(t) * tok_stride;
            const half*   row_s = k_blk_s + static_cast<int64_t>(t) * sc_tok_stride;
            float sr = 0.0f, sn = 0.0f;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                float2 p = load_q8_pair_f32(row_c, row_s, d0);
                float df0 = p.x - mu[2 * c];
                float df1 = p.y - mu[2 * c + 1];
                if (d0 < rope_dim) sr = fmaf(df0, df0, sr);
                else sn = fmaf(df0, df0, sn);
                if (d0 + 1 < rope_dim) sr = fmaf(df1, df1, sr);
                else sn = fmaf(df1, df1, sn);
            }
            sr = warp_sum_f32(sr);
            sn = warp_sum_f32(sn);
            if (lane == 0) {
                if (isnan(sr) || sr > max_sq_rope) max_sq_rope = sr;
                if (isnan(sn) || sn > max_sq_nope) max_sq_nope = sn;
            }
        }
    }
    if (lane == 0) {
        dst_radii[0] = __float2half(fminf(fmaxf(sqrtf(max_sq_rope), 0.0f), 65504.0f));
        dst_radii[1] = __float2half(fminf(fmaxf(sqrtf(max_sq_nope), 0.0f), 65504.0f));
    }

#pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 s = load_pair_f32<float>(signs + d0);
        mu[2 * c]     *= s.x;
        mu[2 * c + 1] *= s.y;
    }
    warp_wht_inplace<D_CONST>(mu, lane);
    float lm = 0.0f;
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabsf(mu[i]);
        if (isnan(a) || a > lm) lm = a;
    }
    float scale = fmaxf(warp_max_all_f32(lm) / 7.0f, 1e-30f);
    if (lane == 0) *dst_scale = scale;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int q0 = static_cast<int>(fminf(fmaxf(rintf(mu[2 * c] / scale), -7.0f), 7.0f));
        int q1 = static_cast<int>(fminf(fmaxf(rintf(mu[2 * c + 1] / scale), -7.0f), 7.0f));
        dst_packed[c * 32 + lane] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

template <typename IN_T>
__global__ void copy_to_q8_rows_kernel(
    const IN_T* __restrict__ k_in, const IN_T* __restrict__ v_in,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    int64_t in_row0, int64_t dst_row0, int32_t count, int32_t row_elems
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int64_t row_groups = static_cast<int64_t>(row_elems >> 5);
    const int64_t total_groups = static_cast<int64_t>(count) * row_groups;
    const int64_t g = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
    if (g >= total_groups) return;

    const int64_t src_g = in_row0 * row_groups + g;
    const int64_t dst_g = dst_row0 * row_groups + g;
    const int64_t src_i = (src_g << 5) + lane;
    const int64_t dst_i = (dst_g << 5) + lane;

    const float fk = to_f32(k_in[src_i]);
    const float fv = to_f32(v_in[src_i]);
    const float dk = warp_max_all_f32(fabsf(fk)) / 127.0f;
    const float dv = warp_max_all_f32(fabsf(fv)) / 127.0f;
    const float idk = (dk > 0.0f) ? (1.0f / dk) : 0.0f;
    const float idv = (dv > 0.0f) ? (1.0f / dv) : 0.0f;
    hot_k_q8[dst_i] = static_cast<int8_t>(fminf(fmaxf(rintf(fk * idk), -127.0f), 127.0f));
    hot_v_q8[dst_i] = static_cast<int8_t>(fminf(fmaxf(rintf(fv * idv), -127.0f), 127.0f));
    if (lane == 0) {
        hot_k_scale[dst_g] = __float2half(dk);
        hot_v_scale[dst_g] = __float2half(dv);
    }
}

__global__ void dequant_q8_to_f16_rows_kernel(
    const int8_t* __restrict__ hot_k_q8, const int8_t* __restrict__ hot_v_q8,
    const half* __restrict__ hot_k_scale, const half* __restrict__ hot_v_scale,
    half* __restrict__ dst_k, half* __restrict__ dst_v,
    int64_t src_row0, int64_t dst_row0, int32_t count, int32_t row_elems
) {
    const int64_t total = static_cast<int64_t>(count) * row_elems;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t src_i = src_row0 * row_elems + idx;
    const int64_t dst_i = dst_row0 * row_elems + idx;
    const int64_t src_g = src_i >> 5;
    dst_k[dst_i] = __float2half(static_cast<float>(hot_k_q8[src_i]) * __half2float(hot_k_scale[src_g]));
    dst_v[dst_i] = __float2half(static_cast<float>(hot_v_q8[src_i]) * __half2float(hot_v_scale[src_g]));
}

__global__ void zero_q8_rows_kernel(
    int8_t* hot_k_q8, int8_t* hot_v_q8, half* hot_k_scale, half* hot_v_scale,
    int64_t dst_row0, int32_t count, int32_t row_elems
) {
    const int64_t total = static_cast<int64_t>(count) * row_elems;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t dst_i = dst_row0 * row_elems + idx;
    hot_k_q8[dst_i] = 0;
    hot_v_q8[dst_i] = 0;
    if ((idx & 31) == 0) {
        const int64_t dst_g = dst_i >> 5;
        hot_k_scale[dst_g] = __float2half(0.0f);
        hot_v_scale[dst_g] = __float2half(0.0f);
    }
}

__global__ void recompute_tail_extrema_q8_kernel(
    const int8_t* __restrict__ hot_k_q8, const half* __restrict__ hot_k_scale,
    float* __restrict__ tail_k_min, float* __restrict__ tail_k_max,
    int32_t H_kv, int32_t B, int32_t D, int32_t slot, int32_t valid_toks
) {
    const int64_t total = static_cast<int64_t>(H_kv) * D;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    if (valid_toks <= 0) {
        tail_k_min[idx] = 0.0f;
        tail_k_max[idx] = 0.0f;
        return;
    }
    const int32_t h = static_cast<int32_t>(idx / D);
    const int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);
    const int32_t nb_head = D >> 5;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D + d;
    const int64_t sc_base = static_cast<int64_t>(slot) * B * sc_tok_stride + static_cast<int64_t>(h) * nb_head + (d >> 5);
    float mn = static_cast<float>(hot_k_q8[base]) * __half2float(hot_k_scale[sc_base]);
    float mx = mn;
    for (int32_t t = 1; t < valid_toks; ++t) {
        float f = static_cast<float>(hot_k_q8[base + static_cast<int64_t>(t) * tok_stride]) *
                  __half2float(hot_k_scale[sc_base + static_cast<int64_t>(t) * sc_tok_stride]);
        mn = fminf(mn, f);
        mx = fmaxf(mx, f);
    }
    tail_k_min[idx] = mn;
    tail_k_max[idx] = mx;
}

__global__ void append_decode_token_q8_kernel(
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    float* __restrict__ tail_k_min, float* __restrict__ tail_k_max,
    int32_t* __restrict__ gpu_to_cpu, int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    const float* __restrict__ k_new, const float* __restrict__ v_new,
    const long long* __restrict__ d_pos_ptr,
    int32_t* __restrict__ d_seq_len, const int64_t* __restrict__ d_step_ptr,
    long long* __restrict__ d_eff_pos,
    int32_t static_pos, int64_t static_step,
    int32_t H_kv, int32_t W, int32_t M, int32_t B, int32_t D, int32_t max_seq_len
) {
    int32_t pos = static_pos;
    if (d_pos_ptr != nullptr) pos = static_cast<int32_t>(*d_pos_ptr);
    else if (static_pos < 0 && d_seq_len != nullptr) pos = *d_seq_len;
    if (pos < 0 || pos >= max_seq_len) return;
    int64_t step = (d_step_ptr != nullptr) ? (*d_step_ptr) : static_step;

    const int32_t blk = pos / B;
    const int32_t off = pos - blk * B;
    const int32_t dst_slot = (blk < W) ? blk : (W - 1);
    const int32_t dst_row  = dst_slot * B + off;
    const int64_t total    = static_cast<int64_t>(H_kv) * D;
    const int32_t n_groups = static_cast<int32_t>(total >> 5);
    const int64_t row_off  = static_cast<int64_t>(dst_row) * total;
    const int64_t sc_off   = static_cast<int64_t>(dst_row) * n_groups;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    for (int32_t g = warp_id; g < n_groups; g += n_warps) {
        const int64_t idx = (static_cast<int64_t>(g) << 5) + lane;
        const float fk = k_new[idx];
        const float fv = v_new[idx];
        const float dk = warp_max_all_f32(fabsf(fk)) / 127.0f;
        const float dv = warp_max_all_f32(fabsf(fv)) / 127.0f;
        const half  sk = __float2half(dk);
        const half  sv = __float2half(dv);
        const float idk = (dk > 0.0f) ? (1.0f / dk) : 0.0f;
        const float idv = (dv > 0.0f) ? (1.0f / dv) : 0.0f;
        const int8_t ck = static_cast<int8_t>(fminf(fmaxf(rintf(fk * idk), -127.0f), 127.0f));
        const int8_t cv = static_cast<int8_t>(fminf(fmaxf(rintf(fv * idv), -127.0f), 127.0f));
        hot_k_q8[row_off + idx] = ck;
        hot_v_q8[row_off + idx] = cv;
        if (lane == 0) {
            hot_k_scale[sc_off + g] = sk;
            hot_v_scale[sc_off + g] = sv;
        }
        if (tail_k_min != nullptr) {
            const float f = static_cast<float>(ck) * __half2float(sk);
            if (off == 0) {
                tail_k_min[idx] = f;
                tail_k_max[idx] = f;
            } else {
                tail_k_min[idx] = fminf(tail_k_min[idx], f);
                tail_k_max[idx] = fmaxf(tail_k_max[idx], f);
            }
        }
    }
    if (off == 0) {
        for (int32_t h = threadIdx.x; h < H_kv; h += blockDim.x) {
            rebind_slot(gpu_to_cpu + static_cast<int64_t>(h) * W,
                        cpu_to_gpu + static_cast<int64_t>(h) * M, W, M, dst_slot, blk);
            last_selected_step[static_cast<int64_t>(h) * W + dst_slot] = step;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (d_seq_len) *d_seq_len = pos + 1;
        if (d_eff_pos) *d_eff_pos = static_cast<long long>(dst_row);
    }
}

__global__ void uva_gather_int8_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    const int32_t* __restrict__ src_blks, const int32_t* __restrict__ dst_slots,
    const uint8_t* __restrict__ valid, const int32_t* __restrict__ block_table,
    int32_t H_kv, int32_t C, int32_t M, int32_t W, int32_t B, int32_t D, int32_t P_cap
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= H_kv * C || !valid[task]) return;
    const int32_t h = task / C;
    const int32_t sb = src_blks[task], ds = dst_slots[task];
    if (h >= H_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    int64_t src_idx = 0;
    if (block_table != nullptr) {
        const int32_t phys = block_table[sb];
        if (phys < 0 || phys >= P_cap) return;
        src_idx = static_cast<int64_t>(phys) * H_kv + h;
    } else {
        src_idx = static_cast<int64_t>(h) * M + sb;
    }
    const int8_t* sk_src = cpu_k + src_idx * blk_elems;
    const int8_t* sv_src = cpu_v + src_idx * blk_elems;
    const float*  ks_ptr = cpu_sk + src_idx * B;
    const float*  vs_ptr = cpu_sv + src_idx * B;

    const int32_t nb_head = D >> 5;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D;
    const int64_t sc_dst_base = static_cast<int64_t>(ds) * B * sc_tok_stride + static_cast<int64_t>(h) * nb_head;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_token_int8_to_q8_warp(
            sk_src + static_cast<int64_t>(tok) * D, sv_src + static_cast<int64_t>(tok) * D,
            ks_ptr[tok], vs_ptr[tok],
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, D, lane);
    }
}

template <int D_CONST>
__global__ void uva_gather_wht4_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    const int32_t* __restrict__ src_blks, const int32_t* __restrict__ dst_slots,
    const uint8_t* __restrict__ valid, const int32_t* __restrict__ block_table,
    int32_t H_kv, int32_t C, int32_t M, int32_t W, int32_t B, int32_t P_cap
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= H_kv * C || !valid[task]) return;
    const int32_t h = task / C;
    const int32_t sb = src_blks[task], ds = dst_slots[task];
    if (h >= H_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) return;

    constexpr int32_t D_HALF  = D_CONST / 2;
    constexpr int32_t NB_HEAD = D_CONST / 32;
    const int64_t blk_bytes = static_cast<int64_t>(B) * D_HALF;
    int64_t src_idx = 0;
    if (block_table != nullptr) {
        const int32_t phys = block_table[sb];
        if (phys < 0 || phys >= P_cap) return;
        src_idx = static_cast<int64_t>(phys) * H_kv + h;
    } else {
        src_idx = static_cast<int64_t>(h) * M + sb;
    }
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(cpu_k) + src_idx * blk_bytes;
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(cpu_v) + src_idx * blk_bytes;
    const float*   ks_ptr = cpu_sk + src_idx * B;
    const float*   vs_ptr = cpu_sv + src_idx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * NB_HEAD;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    const int64_t sc_dst_base = static_cast<int64_t>(ds) * B * sc_tok_stride + static_cast<int64_t>(h) * NB_HEAD;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sk_src + static_cast<int64_t>(tok) * D_HALF, ks_ptr[tok], signs,
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sv_src + static_cast<int64_t>(tok) * D_HALF, vs_ptr[tok], signs,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
    }
}

__global__ void staged_gather_int8_q8_kernel(
    const int8_t* __restrict__ st_k, const int8_t* __restrict__ st_v,
    const float* __restrict__ st_sk, const float* __restrict__ st_sv,
    const int32_t* __restrict__ th, const int32_t* __restrict__ ts,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    int32_t n_valid, int32_t H_kv, int32_t W, int32_t B, int32_t D
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= n_valid) return;
    const int32_t h = th[task], ds = ts[task];
    if (h < 0 || h >= H_kv || ds < 0 || ds >= W) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    const int8_t* sk_src = st_k + static_cast<int64_t>(task) * blk_elems;
    const int8_t* sv_src = st_v + static_cast<int64_t>(task) * blk_elems;
    const float*  ks_ptr = st_sk + static_cast<int64_t>(task) * B;
    const float*  vs_ptr = st_sv + static_cast<int64_t>(task) * B;

    const int32_t nb_head = D >> 5;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D;
    const int64_t sc_dst_base = static_cast<int64_t>(ds) * B * sc_tok_stride + static_cast<int64_t>(h) * nb_head;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_token_int8_to_q8_warp(
            sk_src + static_cast<int64_t>(tok) * D, sv_src + static_cast<int64_t>(tok) * D,
            ks_ptr[tok], vs_ptr[tok],
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, D, lane);
    }
}

template <int D_CONST>
__global__ void staged_gather_wht4_q8_kernel(
    const int8_t* __restrict__ st_k, const int8_t* __restrict__ st_v,
    const float* __restrict__ st_sk, const float* __restrict__ st_sv,
    const float* __restrict__ signs,
    const int32_t* __restrict__ th, const int32_t* __restrict__ ts,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    int32_t n_valid, int32_t H_kv, int32_t W, int32_t B
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= n_valid) return;
    const int32_t h = th[task], ds = ts[task];
    if (h < 0 || h >= H_kv || ds < 0 || ds >= W) return;

    constexpr int32_t D_HALF  = D_CONST / 2;
    constexpr int32_t NB_HEAD = D_CONST / 32;
    const int64_t blk_bytes = static_cast<int64_t>(B) * D_HALF;
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(st_k) + static_cast<int64_t>(task) * blk_bytes;
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(st_v) + static_cast<int64_t>(task) * blk_bytes;
    const float*   ks_ptr = st_sk + static_cast<int64_t>(task) * B;
    const float*   vs_ptr = st_sv + static_cast<int64_t>(task) * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * NB_HEAD;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    const int64_t sc_dst_base = static_cast<int64_t>(ds) * B * sc_tok_stride + static_cast<int64_t>(h) * NB_HEAD;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sk_src + static_cast<int64_t>(tok) * D_HALF, ks_ptr[tok], signs,
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sv_src + static_cast<int64_t>(tok) * D_HALF, vs_ptr[tok], signs,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
    }
}

template <int D_CONST, bool SPHERE, bool WHT4>
__global__ void flush_rotate_seal_q8_kernel(
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    int8_t* __restrict__ cpu_k, int8_t* __restrict__ cpu_v,
    float* __restrict__ cpu_sk, float* __restrict__ cpu_sv,
    int32_t* __restrict__ gpu_to_cpu, int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    const float* __restrict__ tail_k_min, const float* __restrict__ tail_k_max,
    int8_t* __restrict__ idx_k_min, int8_t* __restrict__ idx_k_max,
    float* __restrict__ idx_smin, float* __restrict__ idx_smax,
    const float* __restrict__ wht_signs,
    uint8_t* __restrict__ sphere_packed, float* __restrict__ sphere_scale, half* __restrict__ sphere_radii,
    int32_t H_kv, int32_t W, int32_t M, int32_t B, int32_t D_runtime, int32_t rope_dim,
    int32_t max_seq_len, int32_t local_blocks, int32_t lstart,
    int32_t cpu_M, int32_t cpu_dst_blk,
    int32_t static_pos, int64_t step,
    const long long* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_seq_len_ptr,
    const int64_t* __restrict__ d_step_ptr,
    const int32_t* __restrict__ d_flush_dst_phys,
    int32_t P_cap
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    int32_t pos = static_pos;
    if (d_pos_ptr != nullptr) pos = static_cast<int32_t>(*d_pos_ptr);
    else if (d_seq_len_ptr != nullptr) pos = *d_seq_len_ptr;
    if (pos <= 0 || pos >= max_seq_len) return;
    const int32_t new_blk = pos / B;
    if (pos != new_blk * B) return;
    if (d_step_ptr != nullptr) step = *d_step_ptr;

    const int32_t prev_blk  = new_blk - 1;
    const int32_t prev_slot = (new_blk < W) ? prev_blk : (W - 1);
    const int32_t new_slot  = (new_blk < W) ? new_blk  : (W - 1);
    const int32_t ring_slot = (new_blk < W) ? -1 : canonical_ring_slot(prev_blk, lstart, local_blocks);
    const int32_t host_blk  = (cpu_dst_blk >= 0) ? cpu_dst_blk : prev_blk;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int32_t D   = (D_CONST > 0) ? D_CONST : D_runtime;
    const int32_t nb_head     = D >> 5;
    const int64_t tok_stride  = static_cast<int64_t>(H_kv) * D;
    const int64_t slot_stride = static_cast<int64_t>(B) * tok_stride;
    const int64_t head_off    = static_cast<int64_t>(h) * D;
    const int64_t blk_elems   = static_cast<int64_t>(B) * D;
    const int64_t sc_tok_stride  = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t sc_slot_stride = static_cast<int64_t>(B) * sc_tok_stride;
    const int64_t sc_head_off    = static_cast<int64_t>(h) * nb_head;
    const int64_t blk_scales     = static_cast<int64_t>(B) * nb_head;

    int64_t dst_blk_idx = -1;
    if (d_flush_dst_phys != nullptr) {
        const int32_t phys = *d_flush_dst_phys;
        if (phys >= 0 && phys < P_cap) dst_blk_idx = static_cast<int64_t>(phys) * H_kv + h;
    } else if (host_blk >= 0 && host_blk < cpu_M) {
        dst_blk_idx = static_cast<int64_t>(h) * cpu_M + host_blk;
    }
    if (prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M && dst_blk_idx >= 0) {
        const int64_t src_base    = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
        const int64_t sc_src_base = static_cast<int64_t>(prev_slot) * sc_slot_stride + sc_head_off;
        float* sk_ptr = cpu_sk + dst_blk_idx * B;
        float* sv_ptr = cpu_sv + dst_blk_idx * B;
        if constexpr (WHT4) {
            constexpr int32_t DH = D_CONST / 2;
            uint8_t* dk = reinterpret_cast<uint8_t*>(cpu_k) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            uint8_t* dv = reinterpret_cast<uint8_t*>(cpu_v) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            for (int32_t t = warp_id; t < B; t += 8) {
                quantize_vec_wht4_from_q8_warp<D_CONST>(
                    hot_k_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                    hot_k_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                    wht_signs, dk + static_cast<int64_t>(t) * DH, sk_ptr + t, lane);
                quantize_vec_wht4_from_q8_warp<D_CONST>(
                    hot_v_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                    hot_v_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                    wht_signs, dv + static_cast<int64_t>(t) * DH, sv_ptr + t, lane);
            }
        } else {
            int8_t* dk = cpu_k + dst_blk_idx * blk_elems;
            int8_t* dv = cpu_v + dst_blk_idx * blk_elems;
            for (int32_t t = warp_id; t < B; t += 8) {
                quantize_token_int8_from_q8_warp(
                    hot_k_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                    hot_k_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                    hot_v_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                    hot_v_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                    dk + static_cast<int64_t>(t) * D, dv + static_cast<int64_t>(t) * D,
                    sk_ptr + t, sv_ptr + t, D, lane);
            }
        }
    }

    if (ring_slot >= 0 && ring_slot < W && ring_slot != prev_slot) {
        const int64_t src_base    = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
        const int64_t dst_base    = static_cast<int64_t>(ring_slot) * slot_stride + head_off;
        const int64_t sc_src_base = static_cast<int64_t>(prev_slot) * sc_slot_stride + sc_head_off;
        const int64_t sc_dst_base = static_cast<int64_t>(ring_slot) * sc_slot_stride + sc_head_off;
        for (int64_t idx = tid; idx < blk_elems; idx += 256) {
            int64_t t = idx / D, d = idx - t * D;
            int64_t off = t * tok_stride + d;
            hot_k_q8[dst_base + off] = hot_k_q8[src_base + off];
            hot_v_q8[dst_base + off] = hot_v_q8[src_base + off];
        }
        for (int64_t idx = tid; idx < blk_scales; idx += 256) {
            int64_t t = idx / nb_head, g = idx - t * nb_head;
            int64_t off = t * sc_tok_stride + g;
            hot_k_scale[sc_dst_base + off] = hot_k_scale[sc_src_base + off];
            hot_v_scale[sc_dst_base + off] = hot_v_scale[sc_src_base + off];
        }
    }

    if constexpr (SPHERE) {
        // Externally scored layer (--basinkv-qsa trunk): no sphere index to seal.
        if (sphere_packed != nullptr && warp_id == 0 && prev_slot >= 0 && prev_blk >= 0 && prev_blk < M) {
            const int64_t src_base    = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
            const int64_t sc_src_base = static_cast<int64_t>(prev_slot) * sc_slot_stride + sc_head_off;
            const int64_t bidx = static_cast<int64_t>(h) * M + prev_blk;
            seal_sphere_block_from_q8_warp<D_CONST>(
                hot_k_q8 + src_base, hot_k_scale + sc_src_base, tok_stride, sc_tok_stride,
                wht_signs, B, rope_dim,
                sphere_packed + bidx * (D_CONST / 2), sphere_scale + bidx, sphere_radii + bidx * 2, lane);
        }
    } else {
        if (prev_blk >= 0 && prev_blk < M && tail_k_min != nullptr && idx_k_min != nullptr) {
            const int64_t bidx = static_cast<int64_t>(h) * M + prev_blk;
            seal_quest_int8_head(
                tail_k_min + static_cast<int64_t>(h) * D, tail_k_max + static_cast<int64_t>(h) * D,
                idx_k_min + bidx * D, idx_k_max + bidx * D,
                idx_smin + bidx, idx_smax + bidx, D, warp_id, lane);
        }
    }

    __syncthreads();

    if (new_slot >= 0 && new_slot < W) {
        const int64_t dst_base    = static_cast<int64_t>(new_slot) * slot_stride + head_off;
        const int64_t sc_dst_base = static_cast<int64_t>(new_slot) * sc_slot_stride + sc_head_off;
        for (int64_t idx = tid; idx < blk_elems; idx += 256) {
            int64_t t = idx / D, d = idx - t * D;
            int64_t off = t * tok_stride + d;
            hot_k_q8[dst_base + off] = 0;
            hot_v_q8[dst_base + off] = 0;
        }
        const half zh = __float2half(0.0f);
        for (int64_t idx = tid; idx < blk_scales; idx += 256) {
            int64_t t = idx / nb_head, g = idx - t * nb_head;
            int64_t off = t * sc_tok_stride + g;
            hot_k_scale[sc_dst_base + off] = zh;
            hot_v_scale[sc_dst_base + off] = zh;
        }
    }

    if (tid == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

template <int D_CONST, bool SPHERE, bool WHT4>
__global__ void seal_hot_slot_block_q8_kernel(
    const int8_t* __restrict__ hot_k_q8, const int8_t* __restrict__ hot_v_q8,
    const half* __restrict__ hot_k_scale, const half* __restrict__ hot_v_scale,
    int8_t* __restrict__ cpu_k, int8_t* __restrict__ cpu_v,
    float* __restrict__ cpu_sk, float* __restrict__ cpu_sv,
    int8_t* __restrict__ idx_k_min, int8_t* __restrict__ idx_k_max,
    float* __restrict__ idx_smin, float* __restrict__ idx_smax,
    const float* __restrict__ wht_signs,
    uint8_t* __restrict__ sphere_packed, float* __restrict__ sphere_scale, half* __restrict__ sphere_radii,
    const int32_t* __restrict__ block_table,
    int32_t H_kv, int32_t M, int32_t cpu_M, int32_t B, int32_t D_runtime, int32_t rope_dim,
    int32_t src_slot, int32_t blk, int32_t host_blk, int32_t P_cap
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int32_t D   = (D_CONST > 0) ? D_CONST : D_runtime;
    const int32_t nb_head = D >> 5;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t src_base = static_cast<int64_t>(src_slot) * B * tok_stride + static_cast<int64_t>(h) * D;
    const int64_t sc_src_base = static_cast<int64_t>(src_slot) * B * sc_tok_stride + static_cast<int64_t>(h) * nb_head;
    int64_t dst_blk_idx = -1;
    if (block_table != nullptr) {
        const int32_t phys = block_table[blk];
        if (phys >= 0 && phys < P_cap) dst_blk_idx = static_cast<int64_t>(phys) * H_kv + h;
    } else {
        dst_blk_idx = static_cast<int64_t>(h) * cpu_M + host_blk;
    }

    if (dst_blk_idx >= 0) {
        float* sk_ptr = cpu_sk + dst_blk_idx * B;
        float* sv_ptr = cpu_sv + dst_blk_idx * B;
        if constexpr (WHT4) {
            constexpr int32_t DH = D_CONST / 2;
            uint8_t* dk = reinterpret_cast<uint8_t*>(cpu_k) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            uint8_t* dv = reinterpret_cast<uint8_t*>(cpu_v) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            for (int32_t t = warp_id; t < B; t += 8) {
                quantize_vec_wht4_from_q8_warp<D_CONST>(
                    hot_k_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                    hot_k_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                    wht_signs, dk + static_cast<int64_t>(t) * DH, sk_ptr + t, lane);
                quantize_vec_wht4_from_q8_warp<D_CONST>(
                    hot_v_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                    hot_v_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                    wht_signs, dv + static_cast<int64_t>(t) * DH, sv_ptr + t, lane);
            }
        } else {
            int8_t* dk = cpu_k + dst_blk_idx * (static_cast<int64_t>(B) * D);
            int8_t* dv = cpu_v + dst_blk_idx * (static_cast<int64_t>(B) * D);
            for (int32_t t = warp_id; t < B; t += 8) {
                quantize_token_int8_from_q8_warp(
                    hot_k_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                    hot_k_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                    hot_v_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                    hot_v_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                    dk + static_cast<int64_t>(t) * D, dv + static_cast<int64_t>(t) * D,
                    sk_ptr + t, sv_ptr + t, D, lane);
            }
        }
    }

    const int64_t idx_blk = static_cast<int64_t>(h) * M + blk;
    if constexpr (SPHERE) {
        // Externally scored layer (--basinkv-qsa trunk): no sphere index to seal.
        if (sphere_packed != nullptr && warp_id == 0) {
            seal_sphere_block_from_q8_warp<D_CONST>(
                hot_k_q8 + src_base, hot_k_scale + sc_src_base, tok_stride, sc_tok_stride,
                wht_signs, B, rope_dim,
                sphere_packed + idx_blk * (D_CONST / 2), sphere_scale + idx_blk, sphere_radii + idx_blk * 2, lane);
        }
    } else if (idx_k_min != nullptr) {
        extern __shared__ float smem_mm[];
        float* s_min = smem_mm;
        float* s_max = smem_mm + D;
        for (int32_t d = tid; d < D; d += 256) {
            const int32_t g = d >> 5;
            float mn = static_cast<float>(hot_k_q8[src_base + d]) * __half2float(hot_k_scale[sc_src_base + g]);
            float mx = mn;
            for (int32_t t = 1; t < B; ++t) {
                float f = static_cast<float>(hot_k_q8[src_base + static_cast<int64_t>(t) * tok_stride + d]) *
                          __half2float(hot_k_scale[sc_src_base + static_cast<int64_t>(t) * sc_tok_stride + g]);
                mn = fminf(mn, f);
                mx = fmaxf(mx, f);
            }
            s_min[d] = mn;
            s_max[d] = mx;
        }
        __syncthreads();
        seal_quest_int8_head(s_min, s_max, idx_k_min + idx_blk * D, idx_k_max + idx_blk * D,
                             idx_smin + idx_blk, idx_smax + idx_blk, D, warp_id, lane);
    }
}

__global__ void materialize_range_int8_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const int8_t* __restrict__ hot_k_q8, const int8_t* __restrict__ hot_v_q8,
    const half* __restrict__ hot_k_scale, const half* __restrict__ hot_v_scale,
    half* __restrict__ dst_k, half* __restrict__ dst_v,
    const int32_t* __restrict__ block_table,
    int32_t H_kv, int32_t M, int32_t B, int32_t D,
    int32_t row0, int32_t count, int32_t flushed_rows, int32_t tail_slot, int32_t P_cap
) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (r >= count || h >= H_kv) return;
    const int32_t log_row = row0 + r;
    const int64_t dst_off = (static_cast<int64_t>(r) * H_kv + h) * D;

    if (log_row < flushed_rows) {
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        int64_t bidx = 0;
        if (block_table != nullptr) {
            const int32_t phys = block_table[blk];
            if (phys < 0 || phys >= P_cap) return;
            bidx = static_cast<int64_t>(phys) * H_kv + h;
        } else {
            bidx = static_cast<int64_t>(h) * M + blk;
        }
        const int64_t src_base = (bidx * B + off) * D;
        const float ks = cpu_sk[bidx * B + off];
        const float vs = cpu_sv[bidx * B + off];
        for (int32_t d = threadIdx.x; d < D; d += blockDim.x) {
            dst_k[dst_off + d] = __float2half(static_cast<float>(cpu_k[src_base + d]) * ks);
            dst_v[dst_off + d] = __float2half(static_cast<float>(cpu_v[src_base + d]) * vs);
        }
    } else {
        const int32_t off = log_row - flushed_rows;
        const int32_t nb_head = D >> 5;
        const int64_t hot_row = static_cast<int64_t>(tail_slot) * B + off;
        const int64_t src_off = (hot_row * H_kv + h) * D;
        const int64_t sc_off  = (hot_row * H_kv + h) * nb_head;
        for (int32_t d = threadIdx.x; d < D; d += blockDim.x) {
            dst_k[dst_off + d] = __float2half(static_cast<float>(hot_k_q8[src_off + d]) * __half2float(hot_k_scale[sc_off + (d >> 5)]));
            dst_v[dst_off + d] = __float2half(static_cast<float>(hot_v_q8[src_off + d]) * __half2float(hot_v_scale[sc_off + (d >> 5)]));
        }
    }
}

template <int D_CONST>
__global__ void materialize_range_wht4_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs,
    const int8_t* __restrict__ hot_k_q8, const int8_t* __restrict__ hot_v_q8,
    const half* __restrict__ hot_k_scale, const half* __restrict__ hot_v_scale,
    half* __restrict__ dst_k, half* __restrict__ dst_v,
    const int32_t* __restrict__ block_table,
    int32_t H_kv, int32_t M, int32_t B,
    int32_t row0, int32_t count, int32_t flushed_rows, int32_t tail_slot, int32_t P_cap
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int32_t item = static_cast<int32_t>(blockIdx.x) * 8 + warp_id;
    const int32_t total_items = count * H_kv;
    if (item >= total_items) return;
    const int32_t r = item / H_kv;
    const int32_t h = item - r * H_kv;
    const int32_t log_row = row0 + r;
    const int64_t dst_off = static_cast<int64_t>(item) * D_CONST;

    if (log_row < flushed_rows) {
        constexpr int32_t DH = D_CONST / 2;
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        int64_t bidx = 0;
        if (block_table != nullptr) {
            const int32_t phys = block_table[blk];
            if (phys < 0 || phys >= P_cap) return;
            bidx = static_cast<int64_t>(phys) * H_kv + h;
        } else {
            bidx = static_cast<int64_t>(h) * M + blk;
        }
        const int64_t src_base = (bidx * B + off) * DH;
        const uint8_t* sk = reinterpret_cast<const uint8_t*>(cpu_k) + src_base;
        const uint8_t* sv = reinterpret_cast<const uint8_t*>(cpu_v) + src_base;
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk, cpu_sk[bidx * B + off], signs, dst_k + dst_off, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv, cpu_sv[bidx * B + off], signs, dst_v + dst_off, lane);
    } else {
        constexpr int32_t NB_HEAD = D_CONST / 32;
        const int32_t off = log_row - flushed_rows;
        const int64_t hot_row = static_cast<int64_t>(tail_slot) * B + off;
        const int64_t src_off = (hot_row * H_kv + h) * D_CONST;
        const int64_t sc_off  = (hot_row * H_kv + h) * NB_HEAD;
        for (int32_t d = lane; d < D_CONST; d += 32) {
            dst_k[dst_off + d] = __float2half(static_cast<float>(hot_k_q8[src_off + d]) * __half2float(hot_k_scale[sc_off + (d >> 5)]));
            dst_v[dst_off + d] = __float2half(static_cast<float>(hot_v_q8[src_off + d]) * __half2float(hot_v_scale[sc_off + (d >> 5)]));
        }
    }
}

__global__ void reseed_hot_from_host_int8_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const int32_t* __restrict__ gpu_to_cpu,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    const int32_t* __restrict__ block_table,
    int32_t H_kv, int32_t M, int32_t W, int32_t B, int32_t D,
    int32_t flushed_blks, int32_t P_cap
) {
    const int32_t slot = static_cast<int32_t>(blockIdx.x);
    const int32_t h    = static_cast<int32_t>(blockIdx.y);
    if (slot >= W || h >= H_kv) return;
    const int32_t blk = gpu_to_cpu[static_cast<int64_t>(h) * W + slot];
    if (blk < 0 || blk >= flushed_blks) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    int64_t bidx = 0;
    if (block_table != nullptr) {
        const int32_t phys = block_table[blk];
        if (phys < 0 || phys >= P_cap) return;
        bidx = static_cast<int64_t>(phys) * H_kv + h;
    } else {
        bidx = static_cast<int64_t>(h) * M + blk;
    }
    const int8_t* sk_src = cpu_k + bidx * blk_elems;
    const int8_t* sv_src = cpu_v + bidx * blk_elems;
    const float*  ks_ptr = cpu_sk + bidx * B;
    const float*  vs_ptr = cpu_sv + bidx * B;

    const int32_t nb_head = D >> 5;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t dst_base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D;
    const int64_t sc_dst_base = static_cast<int64_t>(slot) * B * sc_tok_stride + static_cast<int64_t>(h) * nb_head;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_token_int8_to_q8_warp(
            sk_src + static_cast<int64_t>(tok) * D, sv_src + static_cast<int64_t>(tok) * D,
            ks_ptr[tok], vs_ptr[tok],
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, D, lane);
    }
}

template <int D_CONST>
__global__ void reseed_hot_from_host_wht4_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs, const int32_t* __restrict__ gpu_to_cpu,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    const int32_t* __restrict__ block_table,
    int32_t H_kv, int32_t M, int32_t W, int32_t B, int32_t flushed_blks, int32_t P_cap
) {
    const int32_t slot = static_cast<int32_t>(blockIdx.x);
    const int32_t h    = static_cast<int32_t>(blockIdx.y);
    if (slot >= W || h >= H_kv) return;
    const int32_t blk = gpu_to_cpu[static_cast<int64_t>(h) * W + slot];
    if (blk < 0 || blk >= flushed_blks) return;

    constexpr int32_t DH      = D_CONST / 2;
    constexpr int32_t NB_HEAD = D_CONST / 32;
    int64_t bidx = 0;
    if (block_table != nullptr) {
        const int32_t phys = block_table[blk];
        if (phys < 0 || phys >= P_cap) return;
        bidx = static_cast<int64_t>(phys) * H_kv + h;
    } else {
        bidx = static_cast<int64_t>(h) * M + blk;
    }
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(cpu_k) + bidx * (static_cast<int64_t>(B) * DH);
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(cpu_v) + bidx * (static_cast<int64_t>(B) * DH);
    const float*   ks_ptr = cpu_sk + bidx * B;
    const float*   vs_ptr = cpu_sv + bidx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * NB_HEAD;
    const int64_t dst_base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    const int64_t sc_dst_base = static_cast<int64_t>(slot) * B * sc_tok_stride + static_cast<int64_t>(h) * NB_HEAD;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sk_src + static_cast<int64_t>(tok) * DH, ks_ptr[tok], signs,
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sv_src + static_cast<int64_t>(tok) * DH, vs_ptr[tok], signs,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
    }
}

// ---- Template dispatchers ----

#define DISPATCH_WHT_DIM(D_VAR, FN, ...)                         \
    switch (D_VAR) {                                             \
        case 64:  FN<64>(__VA_ARGS__);  break;                   \
        case 128: FN<128>(__VA_ARGS__); break;                   \
        case 192: FN<192>(__VA_ARGS__); break;                   \
        case 256: FN<256>(__VA_ARGS__); break;                   \
        case 320: FN<320>(__VA_ARGS__); break;                   \
        case 512: FN<512>(__VA_ARGS__); break;                   \
        default: throw std::invalid_argument("BasinKV: unsupported WHT head_dim"); \
    }

struct LayerState {
    // Fixed GPU hot slab: either FP16 NHD [W * B, H_kv, D] OR opt-in Q8_0 (codes + FP16 scales)
    half*   hot_k       = nullptr;
    half*   hot_v       = nullptr;
    int8_t* hot_k_q8    = nullptr;
    int8_t* hot_v_q8    = nullptr;
    half*   hot_k_scale = nullptr;
    half*   hot_v_scale = nullptr;

    // Pinned host KV tier + UVA mapped device pointers
    int8_t* host_k_i8     = nullptr;
    int8_t* host_v_i8     = nullptr;
    float*  host_k_scale  = nullptr;
    float*  host_v_scale  = nullptr;
    int8_t* dev_host_k_i8 = nullptr;
    int8_t* dev_host_v_i8 = nullptr;
    float*  dev_host_sk   = nullptr;
    float*  dev_host_sv   = nullptr;

    // GPU Quest INT8 index
    int8_t* idx_k_min  = nullptr;
    int8_t* idx_k_max  = nullptr;
    float*  idx_smin   = nullptr;
    float*  idx_smax   = nullptr;
    float*  tail_k_min = nullptr;
    float*  tail_k_max = nullptr;

    // GPU SphereIndex INT4
    uint8_t* sphere_packed = nullptr;
    float*   sphere_scale  = nullptr;
    half*    sphere_radii  = nullptr;

    // Device scalars for CUDA-graph-safe decode
    int32_t*   d_seq_len = nullptr;
    int64_t*   d_step    = nullptr;
    long long* d_eff_pos = nullptr;

    // Page tables & transfer plan
    int32_t*  gpu_to_cpu         = nullptr; // [H_kv, W]
    int32_t*  cpu_to_gpu         = nullptr; // [H_kv, M]
    int64_t*  last_selected_step = nullptr; // [H_kv, W]
    int32_t*  src_cpu_blocks     = nullptr; // [H_kv, plan_cap]
    int32_t*  dst_gpu_slots      = nullptr; // [H_kv, plan_cap]
    uint8_t*  admit_valid        = nullptr; // [H_kv, plan_cap]
    uint64_t* admitted_counter   = nullptr; // [1]
    float*    q_staging          = nullptr; // [H_q, D]
    float*    ext_scores         = nullptr; // [H_kv, M] per-(seq, layer) external scores (--basinkv-qsa)

    // Paged cold-pool per-(seq, layer) block table (allocated only when cfg.is_paged())
    int32_t*             d_block_table    = nullptr; // [M]
    std::vector<int32_t> h_block_table;              // [M] host mirror
    int32_t*             d_flush_dst_phys = nullptr; // [1] scratch for GPU boundary alloc -> flush
    bool                 bt_gpu_dirty     = false;

    cudaEvent_t q_ready_event = nullptr;
    cudaEvent_t ready_event   = nullptr;

    int32_t seq_len            = 0;
    int32_t flushed_blks       = 0;
    int32_t host_valid_rows    = 0;
    int64_t step               = 0;
    bool    lookahead_pending  = false;
    bool    device_state_dirty = false;
};

struct BasinPrefixSnapshot {
    uint64_t id          = 0;
    int32_t  prefix_len  = 0;
    uint64_t lru_tick    = 0;
    size_t   index_bytes = 0;

    std::vector<int32_t>              layer_len;    // [L]
    std::vector<std::vector<int32_t>> phys_blocks;  // [L][full_blks]

    // Compact GPU index snapshots
    std::vector<std::vector<uint8_t>>  sp_packed;   // [L][H * full_blks * (D/2)]
    std::vector<std::vector<float>>    sp_scale;    // [L][H * full_blks]
    std::vector<std::vector<uint16_t>> sp_radii;    // [L][H * full_blks * 2]
    std::vector<std::vector<int8_t>>   q_kmin;      // [L][H * full_blks * D]
    std::vector<std::vector<int8_t>>   q_kmax;      // [L][H * full_blks * D]
    std::vector<std::vector<float>>    q_smin;      // [L][H * full_blks]
    std::vector<std::vector<float>>    q_smax;      // [L][H * full_blks]

    // Open unsealed tail rows (0 .. B-1 FP16 rows per layer)
    std::vector<std::vector<uint16_t>> open_tail_k; // [L][open_rem * H * D]
    std::vector<std::vector<uint16_t>> open_tail_v; // [L][open_rem * H * D]
};

}  // namespace

struct BasinKvPool::Impl {
    BasinKvConfig cfg{};
    bool initialized = false;
    bool use_uva     = false;
    bool is_paged    = false;
    int32_t pool_cap = 0;
    static constexpr uintptr_t kNoCapture = ~static_cast<uintptr_t>(0);
    std::atomic<uintptr_t> bg_capture_stream{kNoCapture};

    cudaStream_t bg_stream          = nullptr;
    cudaEvent_t  capture_join_event = nullptr;
    std::vector<float> h_wht_signs;
    float*       d_wht_signs        = nullptr; // [D]
    float*       shared_scores      = nullptr; // [H_kv, M]

    // Shared paged cold-block pool (allocated only when is_paged == true).
    // Physical layout: [P_cap, H_kv, B, host_kv_dim] (int8) and [P_cap, H_kv, B] (scales).
    int8_t* pool_host_k_i8    = nullptr;
    int8_t* pool_host_v_i8    = nullptr;
    float*  pool_host_k_scale = nullptr;
    float*  pool_host_v_scale = nullptr;
    int8_t* pool_dev_k_i8     = nullptr;
    int8_t* pool_dev_v_i8     = nullptr;
    float*  pool_dev_sk       = nullptr;
    float*  pool_dev_sv       = nullptr;

    // Device-side allocator metadata (VRAM native atomics) + host mirrors
    int32_t* d_free_stack = nullptr; // [P_cap]
    int32_t* d_free_top   = nullptr; // [1]
    int32_t* d_refcount   = nullptr; // [P_cap]
    int32_t* d_pool_oom   = nullptr; // [1]
    std::vector<int32_t> h_free_stack;
    int32_t              h_free_top = 0;
    std::vector<int32_t> h_refcount;
    int32_t              h_pool_oom = 0;
    bool                 pool_gpu_dirty = false;
    int32_t              approx_free_blocks = 0;

    // Direct CoW shared-prefix snapshots
    std::unordered_map<uint64_t, BasinPrefixSnapshot> prefix_snapshots;
    uint64_t next_prefix_id   = 0;
    uint64_t prefix_lru_clock = 0;

    // Non-UVA staging buffers (only allocated when !use_uva)
    int8_t*  stage_k_dev  = nullptr;
    int8_t*  stage_v_dev  = nullptr;
    float*   stage_sk_dev = nullptr;
    float*   stage_sv_dev = nullptr;
    int32_t* stage_h_dev  = nullptr;
    int32_t* stage_s_dev  = nullptr;
    int32_t  stage_cap_blks = 0;

    std::vector<LayerState> layers; // flat [seq * n_layers + layer]

    // ---- Paged cold-pool helpers ----

    int8_t* cold_host_k(const LayerState& st) const noexcept { return is_paged ? pool_host_k_i8 : st.host_k_i8; }
    int8_t* cold_host_v(const LayerState& st) const noexcept { return is_paged ? pool_host_v_i8 : st.host_v_i8; }
    float*  cold_host_sk(const LayerState& st) const noexcept { return is_paged ? pool_host_k_scale : st.host_k_scale; }
    float*  cold_host_sv(const LayerState& st) const noexcept { return is_paged ? pool_host_v_scale : st.host_v_scale; }
    int8_t* cold_dev_k(const LayerState& st) const noexcept { return is_paged ? pool_dev_k_i8 : st.dev_host_k_i8; }
    int8_t* cold_dev_v(const LayerState& st) const noexcept { return is_paged ? pool_dev_v_i8 : st.dev_host_v_i8; }
    float*  cold_dev_sk(const LayerState& st) const noexcept { return is_paged ? pool_dev_sk : st.dev_host_sk; }
    float*  cold_dev_sv(const LayerState& st) const noexcept { return is_paged ? pool_dev_sv : st.dev_host_sv; }

    bool host_block_index(const LayerState& st, int32_t h, int32_t logical_blk, size_t& out_idx) const noexcept {
        if (!is_paged) {
            out_idx = static_cast<size_t>(h) * static_cast<size_t>(cfg.max_blocks()) + static_cast<size_t>(logical_blk);
            return true;
        }
        if (logical_blk < 0 || logical_blk >= cfg.max_blocks() || st.h_block_table.empty()) return false;
        const int32_t phys = st.h_block_table[static_cast<size_t>(logical_blk)];
        if (phys < 0 || phys >= pool_cap) return false;
        out_idx = static_cast<size_t>(phys) * static_cast<size_t>(cfg.n_head_kv) + static_cast<size_t>(h);
        return true;
    }

    void upload_pool_meta(cudaStream_t ms) {
        if (!is_paged) return;
        const size_t P = static_cast<size_t>(pool_cap);
        bck(cudaMemcpyAsync(d_free_stack, h_free_stack.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "upload d_free_stack");
        bck(cudaMemcpyAsync(d_free_top, &h_free_top, sizeof(int32_t), cudaMemcpyHostToDevice, ms), "upload d_free_top");
        bck(cudaMemcpyAsync(d_refcount, h_refcount.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "upload d_refcount");
        bck(cudaMemcpyAsync(d_pool_oom, &h_pool_oom, sizeof(int32_t), cudaMemcpyHostToDevice, ms), "upload d_pool_oom");
    }

    void upload_block_table(LayerState& st, cudaStream_t ms) {
        if (!is_paged || !st.d_block_table) return;
        bck(cudaMemcpyAsync(st.d_block_table, st.h_block_table.data(),
                            static_cast<size_t>(cfg.max_blocks()) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, ms), "upload d_block_table");
        st.bt_gpu_dirty = false;
    }

    void pull_pool_after_sync() {
        if (!is_paged) return;
        const size_t P = static_cast<size_t>(pool_cap);
        const size_t M = static_cast<size_t>(cfg.max_blocks());
        bck(cudaMemcpy(h_free_stack.data(), d_free_stack, P * sizeof(int32_t), cudaMemcpyDeviceToHost), "pull d_free_stack");
        bck(cudaMemcpy(&h_free_top, d_free_top, sizeof(int32_t), cudaMemcpyDeviceToHost), "pull d_free_top");
        bck(cudaMemcpy(h_refcount.data(), d_refcount, P * sizeof(int32_t), cudaMemcpyDeviceToHost), "pull d_refcount");
        bck(cudaMemcpy(&h_pool_oom, d_pool_oom, sizeof(int32_t), cudaMemcpyDeviceToHost), "pull d_pool_oom");
        for (auto& st : layers) {
            if (st.bt_gpu_dirty && st.d_block_table) {
                bck(cudaMemcpy(st.h_block_table.data(), st.d_block_table, M * sizeof(int32_t), cudaMemcpyDeviceToHost), "pull d_block_table");
                st.bt_gpu_dirty = false;
            }
        }
        pool_gpu_dirty = false;
        approx_free_blocks = h_free_top;
    }

    void sync_pool_if_dirty(cudaStream_t ms, bool throw_on_oom) {
        if (!is_paged) return;
        if (pool_gpu_dirty) {
            bck(cudaStreamSynchronize(ms), "sync_pool_if_dirty(main)");
            if (bg_stream) bck(cudaStreamSynchronize(bg_stream), "sync_pool_if_dirty(bg)");
            pull_pool_after_sync();
        }
        if (throw_on_oom && h_pool_oom != 0) {
            h_pool_oom = 0;
            bck(cudaMemcpyAsync(d_pool_oom, &h_pool_oom, sizeof(int32_t), cudaMemcpyHostToDevice, ms), "clear d_pool_oom");
            throw BasinKvPoolExhausted(
                "BasinKV paged cold pool exhausted during GPU decode (free=" +
                std::to_string(h_free_top) + ", cap=" + std::to_string(pool_cap) + ")");
        }
    }

    void decref_phys_block_synced(int32_t phys) {
        if (phys < 0 || phys >= pool_cap) return;
        int32_t& rc = h_refcount[static_cast<size_t>(phys)];
        if (rc <= 0) throw std::logic_error("BasinKV: physical block refcount underflow");
        --rc;
        if (rc == 0) {
            if (h_free_top >= pool_cap)
                throw std::logic_error("BasinKV: free_stack overflow on physical block release");
            h_free_stack[static_cast<size_t>(h_free_top++)] = phys;
            approx_free_blocks = h_free_top;
        }
    }

    void incref_phys_block_synced(int32_t phys) {
        if (phys < 0 || phys >= pool_cap)
            throw std::logic_error("BasinKV: invalid physical block index in incref");
        int32_t& rc = h_refcount[static_cast<size_t>(phys)];
        if (rc <= 0) throw std::logic_error("BasinKV: incref on unreferenced physical block");
        ++rc;
    }

    struct PhysBlockLease {
        Impl* impl = nullptr;
        std::vector<int32_t> blocks;
        bool committed = false;
        explicit PhysBlockLease(Impl* p) : impl(p) {}
        PhysBlockLease(PhysBlockLease&& o) noexcept
            : impl(o.impl), blocks(std::move(o.blocks)), committed(o.committed) {
            o.committed = true;
            o.impl = nullptr;
        }
        PhysBlockLease& operator=(const PhysBlockLease&) = delete;
        PhysBlockLease(const PhysBlockLease&) = delete;
        ~PhysBlockLease() {
            if (!committed && impl && impl->is_paged) {
                for (int32_t phys : blocks) {
                    if (phys >= 0 && phys < impl->pool_cap) {
                        impl->h_refcount[static_cast<size_t>(phys)] = 0;
                        impl->h_free_stack[static_cast<size_t>(impl->h_free_top++)] = phys;
                    }
                }
                impl->approx_free_blocks = impl->h_free_top;
                // Best-effort sync back to device in case prefix eviction mutated metadata before throw
                const size_t P = static_cast<size_t>(impl->pool_cap);
                (void) cudaMemcpy(impl->d_free_stack, impl->h_free_stack.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice);
                (void) cudaMemcpy(impl->d_free_top, &impl->h_free_top, sizeof(int32_t), cudaMemcpyHostToDevice);
                (void) cudaMemcpy(impl->d_refcount, impl->h_refcount.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice);
            }
        }
    };

    bool evict_lru_prefix_cow_synced() {
        if (!is_paged || prefix_snapshots.empty()) return false;
        auto victim = prefix_snapshots.begin();
        for (auto it = std::next(victim); it != prefix_snapshots.end(); ++it) {
            if (it->second.lru_tick < victim->second.lru_tick) victim = it;
        }
        for (const auto& layer_blks : victim->second.phys_blocks) {
            for (int32_t phys : layer_blks) {
                if (phys >= 0) decref_phys_block_synced(phys);
            }
        }
        prefix_snapshots.erase(victim);
        return true;
    }

    PhysBlockLease acquire_blocks_lease(int32_t count, cudaStream_t stream) {
        PhysBlockLease lease(this);
        if (!is_paged || count <= 0) {
            lease.committed = true;
            return lease;
        }
        sync_pool_if_dirty(stream, /*throw_on_oom=*/true);
        bool evicted = false;
        while (h_free_top < count) {
            if (!evict_lru_prefix_cow_synced()) {
                if (evicted) upload_pool_meta(stream);
                throw BasinKvPoolExhausted(
                    "BasinKV paged cold pool exhausted: need " + std::to_string(count) +
                    " blocks, free=" + std::to_string(h_free_top) +
                    ", cap=" + std::to_string(pool_cap));
            }
            evicted = true;
        }
        lease.blocks.reserve(static_cast<size_t>(count));
        for (int32_t i = 0; i < count; ++i) {
            const int32_t phys = h_free_stack[static_cast<size_t>(--h_free_top)];
            h_refcount[static_cast<size_t>(phys)] = 1;
            lease.blocks.push_back(phys);
        }
        approx_free_blocks = h_free_top;
        return lease;
    }

    void copy_phys_block_prefix_rows(int32_t src_phys, int32_t dst_phys, int32_t n_rows) {
        if (n_rows <= 0 || src_phys < 0 || dst_phys < 0 || src_phys == dst_phys) return;
        const int32_t H = cfg.n_head_kv;
        const int32_t B = cfg.block_size;
        const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
        const size_t  copy_kv_bytes = static_cast<size_t>(n_rows) * hd;
        const size_t  copy_sc_bytes = static_cast<size_t>(n_rows) * sizeof(float);
        for (int32_t h = 0; h < H; ++h) {
            const size_t sidx = static_cast<size_t>(src_phys) * static_cast<size_t>(H) + static_cast<size_t>(h);
            const size_t didx = static_cast<size_t>(dst_phys) * static_cast<size_t>(H) + static_cast<size_t>(h);
            const size_t soff = sidx * static_cast<size_t>(B);
            const size_t doff = didx * static_cast<size_t>(B);
            std::memcpy(pool_host_k_i8 + doff * hd, pool_host_k_i8 + soff * hd, copy_kv_bytes);
            std::memcpy(pool_host_v_i8 + doff * hd, pool_host_v_i8 + soff * hd, copy_kv_bytes);
            std::memcpy(pool_host_k_scale + doff, pool_host_k_scale + soff, copy_sc_bytes);
            std::memcpy(pool_host_v_scale + doff, pool_host_v_scale + soff, copy_sc_bytes);
        }
    }

    // Ensure logical `blk` of `st` maps to an exclusively owned (refcount == 1) physical block
    // and upload updated block_table + pool metadata to GPU.
    int32_t cow_prepare_write_block(LayerState& st, int32_t blk, int32_t preserve_rows, cudaStream_t stream) {
        if (!is_paged) return blk;
        sync_pool_if_dirty(stream, /*throw_on_oom=*/true);
        const int32_t old_phys = st.h_block_table[static_cast<size_t>(blk)];
        if (old_phys >= 0 && old_phys < pool_cap && h_refcount[static_cast<size_t>(old_phys)] == 1) {
            return old_phys;
        }
        PhysBlockLease lease = acquire_blocks_lease(1, stream);
        const int32_t new_phys = lease.blocks[0];
        if (old_phys >= 0 && old_phys < pool_cap && preserve_rows > 0) {
            copy_phys_block_prefix_rows(old_phys, new_phys, preserve_rows);
        }
        st.h_block_table[static_cast<size_t>(blk)] = new_phys;
        lease.committed = true;
        if (old_phys >= 0 && old_phys < pool_cap) {
            decref_phys_block_synced(old_phys);
        }
        upload_block_table(st, stream);
        upload_pool_meta(stream);
        return new_phys;
    }

    // Release all physical blocks in `st.h_block_table[first_blk .. end_blk)` after ensuring GPU is done reading.
    bool release_block_table_range(LayerState& st, int32_t first_blk, int32_t end_blk,
                                   cudaStream_t stream, bool upload_now = true) {
        if (!is_paged || st.h_block_table.empty()) return false;
        const int32_t M = cfg.max_blocks();
        first_blk = std::max<int32_t>(0, first_blk);
        end_blk   = std::min<int32_t>(M, end_blk);
        if (first_blk >= end_blk) return false;

        sync_pool_if_dirty(stream, /*throw_on_oom=*/false);
        bool any_live = false;
        for (int32_t b = first_blk; b < end_blk; ++b) {
            if (st.h_block_table[static_cast<size_t>(b)] >= 0) {
                any_live = true;
                break;
            }
        }
        if (!any_live) return false;
        bck(cudaStreamSynchronize(stream), "release_block_table_range(main)");
        if (bg_stream) bck(cudaStreamSynchronize(bg_stream), "release_block_table_range(bg)");
        for (int32_t b = first_blk; b < end_blk; ++b) {
            const int32_t phys = st.h_block_table[static_cast<size_t>(b)];
            if (phys >= 0) {
                st.h_block_table[static_cast<size_t>(b)] = -1;
                decref_phys_block_synced(phys);
            }
        }
        if (upload_now) {
            upload_block_table(st, stream);
            upload_pool_meta(stream);
        }
        return true;
    }

    void launch_alloc_phys_blk_if_boundary(LayerState& st, const long long* d_pos_ptr,
                                           const int32_t* d_seq_len_ptr, int32_t static_pos,
                                           cudaStream_t stream) {
        alloc_phys_blk_if_boundary_kernel<<<1, 1, 0, stream>>>(
            st.d_block_table, d_free_stack, d_free_top, d_refcount, d_pool_oom,
            st.d_flush_dst_phys, d_pos_ptr, d_seq_len_ptr,
            static_pos, cfg.block_size, cfg.max_blocks(), cfg.max_seq_len, pool_cap);
        bck(cudaGetLastError(), "alloc_phys_blk_if_boundary_kernel");
        pool_gpu_dirty = true;
        st.bt_gpu_dirty = true;
    }

    int32_t slot_index(int32_t seq, int32_t layer) const {
        if (!initialized) throw std::logic_error("BasinKV: pool not initialized");
        if (seq < 0 || seq >= cfg.n_seqs) throw std::out_of_range("BasinKV: sequence index out of range");
        if (layer < 0 || layer >= cfg.n_layers) throw std::out_of_range("BasinKV: layer index out of range");
        return seq * cfg.n_layers + layer;
    }

    void validate_seq(int32_t seq) const {
        if (!initialized) throw std::logic_error("BasinKV: pool not initialized");
        if (seq < 0 || seq >= cfg.n_seqs) throw std::out_of_range("BasinKV: sequence index out of range");
    }

    void sync_slot_scalars_after_sync(LayerState& st) {
        bck(cudaMemcpy(&st.seq_len, st.d_seq_len, sizeof(int32_t), cudaMemcpyDeviceToHost), "sync d_seq_len");
        bck(cudaMemcpy(&st.step, st.d_step, sizeof(int64_t), cudaMemcpyDeviceToHost), "sync d_step");
        if (st.seq_len <= 0) {
            st.flushed_blks = 0;
        } else {
            // Decode flushes block b-1 lazily when token b*B arrives, so after graph decode at seq_len,
            // blocks [0 .. (seq_len - 1) / B) are guaranteed flushed (while prefill may already have
            // flushed up to seq_len / B).
            const int32_t lazy_flushed = (st.seq_len - 1) / cfg.block_size;
            st.flushed_blks = std::min(st.seq_len / cfg.block_size, std::max(st.flushed_blks, lazy_flushed));
        }
        st.host_valid_rows = st.flushed_blks * cfg.block_size;
        st.lookahead_pending = false;
        st.device_state_dirty = false;
    }

    void sync_seqs_if_dirty(const int32_t* seqs, int32_t count, cudaStream_t stream) {
        if (!seqs || count <= 0) return;
        bool any_dirty = false;
        for (int32_t i = 0; i < count && !any_dirty; ++i) {
            const int32_t seq = seqs[i];
            if (seq < 0 || seq >= cfg.n_seqs) continue;
            const size_t base = static_cast<size_t>(seq) * static_cast<size_t>(cfg.n_layers);
            for (int32_t l = 0; l < cfg.n_layers; ++l) {
                if (layers[base + static_cast<size_t>(l)].device_state_dirty) {
                    any_dirty = true;
                    break;
                }
            }
        }
        if (!any_dirty) return;
        bck(cudaStreamSynchronize(stream), "sync_seqs_if_dirty(main)");
        if (bg_stream) bck(cudaStreamSynchronize(bg_stream), "sync_seqs_if_dirty(bg)");
        for (int32_t i = 0; i < count; ++i) {
            const int32_t seq = seqs[i];
            if (seq < 0 || seq >= cfg.n_seqs) continue;
            const size_t base = static_cast<size_t>(seq) * static_cast<size_t>(cfg.n_layers);
            for (int32_t l = 0; l < cfg.n_layers; ++l) {
                LayerState& st = layers[base + static_cast<size_t>(l)];
                if (st.device_state_dirty) sync_slot_scalars_after_sync(st);
            }
        }
        if (is_paged && pool_gpu_dirty) pull_pool_after_sync();
        if (is_paged && h_pool_oom != 0) {
            h_pool_oom = 0;
            bck(cudaMemcpyAsync(d_pool_oom, &h_pool_oom, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "clear d_pool_oom");
            throw BasinKvPoolExhausted("BasinKV paged cold pool exhausted during GPU decode");
        }
    }

    void sync_all_if_dirty(cudaStream_t stream) {
        bool any_dirty = false;
        for (const auto& st : layers) {
            if (st.device_state_dirty) {
                any_dirty = true;
                break;
            }
        }
        if (!any_dirty) {
            if (is_paged) sync_pool_if_dirty(stream, /*throw_on_oom=*/true);
            return;
        }
        bck(cudaStreamSynchronize(stream), "sync_all_if_dirty(main)");
        if (bg_stream) bck(cudaStreamSynchronize(bg_stream), "sync_all_if_dirty(bg)");
        for (auto& st : layers) {
            if (st.device_state_dirty) sync_slot_scalars_after_sync(st);
        }
        if (is_paged && pool_gpu_dirty) pull_pool_after_sync();
        if (is_paged && h_pool_oom != 0) {
            h_pool_oom = 0;
            bck(cudaMemcpyAsync(d_pool_oom, &h_pool_oom, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "clear d_pool_oom");
            throw BasinKvPoolExhausted("BasinKV paged cold pool exhausted during GPU decode");
        }
    }

    void sync_layer_if_dirty(int32_t slot, cudaStream_t stream) {
        if (!layers[static_cast<size_t>(slot)].device_state_dirty) return;
        const int32_t seq = slot / cfg.n_layers;
        sync_seqs_if_dirty(&seq, 1, stream);
    }

    // If single-token decode left a completed block at `seq_len % B == 0` unflushed in the hot slab,
    // flush & seal it now so `st.flushed_blks == st.seq_len / B` before prefill, truncate, or materialize.
    void ensure_completed_tail_flushed(LayerState& st, cudaStream_t stream) {
        const int32_t B = cfg.block_size;
        const int32_t W = cfg.resident_blocks();
        if (st.seq_len <= 0 || (st.seq_len % B) != 0) return;
        const int32_t full_blks = st.seq_len / B;
        if (st.flushed_blks >= full_blks) return;
        const int32_t blk = full_blks - 1;
        const int32_t slot = (st.seq_len <= W * B) ? blk : cfg.tail_slot();
        if (is_paged) (void) cow_prepare_write_block(st, blk, 0, stream);
        launch_seal_hot_slot(st, slot, blk, stream);
        st.flushed_blks = full_blks;
        st.host_valid_rows = std::max(st.host_valid_rows, st.flushed_blks * B);
    }

    void launch_flush_rotate_seal(LayerState& st, int32_t cpu_M, int32_t cpu_dst_blk,
                                  int8_t* ck, int8_t* cv, float* csk, float* csv,
                                  int32_t static_pos, int64_t step,
                                  const long long* d_pos_ptr, const int32_t* d_seq_len_ptr,
                                  const int64_t* d_step_ptr, const int32_t* d_flush_dst_phys,
                                  cudaStream_t stream) {
        const unsigned grid = static_cast<unsigned>(cfg.n_head_kv);
        const bool is_sphere = cfg.index_mode == BasinIndexMode::kSphereInt4;
        const bool is_wht4   = cfg.host_quant == BasinHostQuant::kWhtInt4;
        const bool is_q8_hot = cfg.hot_is_q8();
        auto call = [&](auto tag_d, auto tag_s, auto tag_w) {
            constexpr int DC = decltype(tag_d)::value;
            constexpr bool SP = decltype(tag_s)::value;
            constexpr bool W4 = decltype(tag_w)::value;
            if (is_q8_hot) {
                flush_rotate_seal_q8_kernel<DC, SP, W4><<<grid, 256, 0, stream>>>(
                    st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, ck, cv, csk, csv,
                    st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                    st.tail_k_min, st.tail_k_max, st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax,
                    d_wht_signs, st.sphere_packed, st.sphere_scale, st.sphere_radii,
                    cfg.n_head_kv, cfg.resident_blocks(), cfg.max_blocks(), cfg.block_size,
                    cfg.head_dim, cfg.effective_rope_dim(), cfg.max_seq_len,
                    cfg.local_blocks, cfg.local_slot_start(),
                    cpu_M, cpu_dst_blk, static_pos, step, d_pos_ptr, d_seq_len_ptr, d_step_ptr,
                    d_flush_dst_phys, pool_cap);
            } else {
                flush_rotate_seal_kernel<DC, SP, W4><<<grid, 256, 0, stream>>>(
                    st.hot_k, st.hot_v, ck, cv, csk, csv,
                    st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                    st.tail_k_min, st.tail_k_max, st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax,
                    d_wht_signs, st.sphere_packed, st.sphere_scale, st.sphere_radii,
                    cfg.n_head_kv, cfg.resident_blocks(), cfg.max_blocks(), cfg.block_size,
                    cfg.head_dim, cfg.effective_rope_dim(), cfg.max_seq_len,
                    cfg.local_blocks, cfg.local_slot_start(),
                    cpu_M, cpu_dst_blk, static_pos, step, d_pos_ptr, d_seq_len_ptr, d_step_ptr,
                    d_flush_dst_phys, pool_cap);
            }
        };
        if (!is_sphere && !is_wht4) {
            call(std::integral_constant<int, 0>{}, std::false_type{}, std::false_type{});
        } else {
            auto by_dim = [&](auto td) {
                if (is_sphere && is_wht4) call(td, std::true_type{}, std::true_type{});
                else if (is_sphere)       call(td, std::true_type{}, std::false_type{});
                else                      call(td, std::false_type{}, std::true_type{});
            };
            switch (cfg.head_dim) {
                case 64:  by_dim(std::integral_constant<int, 64>{});  break;
                case 128: by_dim(std::integral_constant<int, 128>{}); break;
                case 192: by_dim(std::integral_constant<int, 192>{}); break;
                case 256: by_dim(std::integral_constant<int, 256>{}); break;
                case 320: by_dim(std::integral_constant<int, 320>{}); break;
                case 512: by_dim(std::integral_constant<int, 512>{}); break;
                default: throw std::invalid_argument("BasinKV: unsupported WHT head_dim");
            }
        }
        bck(cudaGetLastError(), "flush_rotate_seal_kernel");
    }

    void launch_score(int32_t slot, const float* q_dev, float* out_dev,
                      int32_t elig_start, int32_t elig_end, const int32_t* d_seq_len_ptr,
                      cudaStream_t stream) {
        LayerState& st = layers[static_cast<size_t>(slot)];
        if (cfg.index_mode == BasinIndexMode::kQuestInt8 && st.idx_k_min == nullptr)
            throw std::logic_error("BasinKV: launch_score on a layer without a block summary index "
                                   "(it must be scored through submit_select_from_scores)");
        if (cfg.index_mode == BasinIndexMode::kSphereInt4 && st.sphere_packed == nullptr)
            throw std::logic_error("BasinKV: launch_score on a layer without a block summary index "
                                   "(it must be scored through submit_select_from_scores)");
        const int32_t M = cfg.max_blocks();
        const int32_t G = cfg.gqa_group();
        const int32_t rm = static_cast<int32_t>(cfg.gqa_reduce);
        if (cfg.index_mode == BasinIndexMode::kSphereInt4) {
            const dim3 grid(static_cast<unsigned>((M + 63) / 64), static_cast<unsigned>(cfg.n_head_kv));
            auto run = [&](auto td) {
                constexpr int DC = decltype(td)::value;
                sphere_score_int4_kernel<DC><<<grid, 256, 0, stream>>>(
                    q_dev, st.sphere_packed, st.sphere_scale, st.sphere_radii, d_wht_signs, out_dev,
                    cfg.n_head_q, cfg.n_head_kv, M, cfg.block_size, cfg.local_blocks, cfg.effective_rope_dim(),
                    elig_start, elig_end, d_seq_len_ptr, cfg.sphere_beta, rm);
            };
            switch (cfg.head_dim) {
                case 64:  run(std::integral_constant<int, 64>{});  break;
                case 128: run(std::integral_constant<int, 128>{}); break;
                case 192: run(std::integral_constant<int, 192>{}); break;
                case 256: run(std::integral_constant<int, 256>{}); break;
                case 320: run(std::integral_constant<int, 320>{}); break;
                case 512: run(std::integral_constant<int, 512>{}); break;
                default: throw std::invalid_argument("BasinKV: unsupported SphereIndex head_dim");
            }
            bck(cudaGetLastError(), "sphere_score_int4_kernel");
        } else {
            const dim3 grid(static_cast<unsigned>((M + 31) / 32), static_cast<unsigned>(cfg.n_head_kv));
            const float alpha = cfg.effective_alpha();
            if (cfg.head_dim == 256 && G * 256 <= 2048) {
                quest_score_fast_kernel<256><<<grid, 256, 0, stream>>>(
                    q_dev, st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax, out_dev,
                    cfg.n_head_q, cfg.n_head_kv, M, cfg.block_size, cfg.local_blocks,
                    elig_start, elig_end, d_seq_len_ptr, alpha, rm);
            } else if (cfg.head_dim == 128 && G * 128 <= 2048) {
                quest_score_fast_kernel<128><<<grid, 256, 0, stream>>>(
                    q_dev, st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax, out_dev,
                    cfg.n_head_q, cfg.n_head_kv, M, cfg.block_size, cfg.local_blocks,
                    elig_start, elig_end, d_seq_len_ptr, alpha, rm);
            } else {
                quest_score_general_kernel<<<grid, 256, 0, stream>>>(
                    q_dev, st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax, out_dev,
                    cfg.n_head_q, cfg.n_head_kv, M, cfg.block_size, cfg.local_blocks, cfg.head_dim,
                    elig_start, elig_end, d_seq_len_ptr, alpha, rm);
            }
            bck(cudaGetLastError(), "quest_score_kernel");
        }
    }

    void launch_uva_gather(LayerState& st, int32_t eff_cap, cudaStream_t stream) {
        const unsigned grid = static_cast<unsigned>(cfg.n_head_kv * eff_cap);
        const bool is_q8_hot = cfg.hot_is_q8();
        const int8_t* ck  = cold_dev_k(st);
        const int8_t* cv  = cold_dev_v(st);
        const float*  csk = cold_dev_sk(st);
        const float*  csv = cold_dev_sv(st);
        const int32_t* bt = is_paged ? st.d_block_table : nullptr;
        if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
            auto run = [&](auto td) {
                constexpr int DC = decltype(td)::value;
                if (is_q8_hot) {
                    uva_gather_wht4_q8_kernel<DC><<<grid, 256, 0, stream>>>(
                        ck, cv, csk, csv, d_wht_signs,
                        st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                        st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid,
                        bt, cfg.n_head_kv, eff_cap, cfg.max_blocks(), cfg.resident_blocks(), cfg.block_size, pool_cap);
                } else {
                    uva_gather_wht4_kernel<DC><<<grid, 256, 0, stream>>>(
                        ck, cv, csk, csv, d_wht_signs,
                        st.hot_k, st.hot_v, st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid,
                        bt, cfg.n_head_kv, eff_cap, cfg.max_blocks(), cfg.resident_blocks(), cfg.block_size, pool_cap);
                }
            };
            switch (cfg.head_dim) {
                case 64:  run(std::integral_constant<int, 64>{});  break;
                case 128: run(std::integral_constant<int, 128>{}); break;
                case 192: run(std::integral_constant<int, 192>{}); break;
                case 256: run(std::integral_constant<int, 256>{}); break;
                case 320: run(std::integral_constant<int, 320>{}); break;
                case 512: run(std::integral_constant<int, 512>{}); break;
                default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
            }
        } else if (is_q8_hot) {
            uva_gather_int8_q8_kernel<<<grid, 256, 0, stream>>>(
                ck, cv, csk, csv,
                st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid,
                bt, cfg.n_head_kv, eff_cap, cfg.max_blocks(), cfg.resident_blocks(), cfg.block_size, cfg.head_dim, pool_cap);
        } else {
            uva_gather_int8_kernel<<<grid, 256, 0, stream>>>(
                ck, cv, csk, csv,
                st.hot_k, st.hot_v, st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid,
                bt, cfg.n_head_kv, eff_cap, cfg.max_blocks(), cfg.resident_blocks(), cfg.block_size, cfg.head_dim, pool_cap);
        }
        bck(cudaGetLastError(), "uva_gather_kernel");
    }

    // Non-UVA synchronous fallback gather (copies transfer plan to host, packs admitted blocks, uploads & dequantizes)
    void run_non_uva_gather(LayerState& st, int32_t eff_cap, cudaStream_t stream) {
        const int32_t total_tasks = cfg.n_head_kv * eff_cap;
        std::vector<int32_t> h_src(static_cast<size_t>(total_tasks));
        std::vector<int32_t> h_dst(static_cast<size_t>(total_tasks));
        std::vector<uint8_t> h_val(static_cast<size_t>(total_tasks));
        bck(cudaMemcpyAsync(h_src.data(), st.src_cpu_blocks, h_src.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "non-uva src");
        bck(cudaMemcpyAsync(h_dst.data(), st.dst_gpu_slots,  h_dst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "non-uva dst");
        bck(cudaMemcpyAsync(h_val.data(), st.admit_valid,    h_val.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream), "non-uva val");
        bck(cudaStreamSynchronize(stream), "non-uva plan sync");

        const int32_t M  = cfg.max_blocks();
        const int32_t W  = cfg.resident_blocks();
        const int32_t B  = cfg.block_size;
        const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
        const size_t  be = static_cast<size_t>(B) * hd;

        const int8_t* hk_base = cold_host_k(st);
        const int8_t* hv_base = cold_host_v(st);
        const float*  sk_base = cold_host_sk(st);
        const float*  sv_base = cold_host_sv(st);

        std::vector<int8_t>  pk, pv;
        std::vector<float>   psk, psv;
        std::vector<int32_t> ph, ps;
        for (int32_t t = 0; t < total_tasks; ++t) {
            if (!h_val[static_cast<size_t>(t)]) continue;
            const int32_t h  = t / eff_cap;
            const int32_t sb = h_src[static_cast<size_t>(t)];
            const int32_t ds = h_dst[static_cast<size_t>(t)];
            if (h < 0 || h >= cfg.n_head_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) continue;
            size_t idx = 0;
            if (!host_block_index(st, h, sb, idx)) continue;
            const size_t cur = ph.size();
            pk.resize((cur + 1) * be);
            pv.resize((cur + 1) * be);
            psk.resize((cur + 1) * static_cast<size_t>(B));
            psv.resize((cur + 1) * static_cast<size_t>(B));
            std::memcpy(pk.data() + cur * be, hk_base + idx * be, be);
            std::memcpy(pv.data() + cur * be, hv_base + idx * be, be);
            std::memcpy(psk.data() + cur * static_cast<size_t>(B), sk_base + idx * static_cast<size_t>(B), static_cast<size_t>(B) * sizeof(float));
            std::memcpy(psv.data() + cur * static_cast<size_t>(B), sv_base + idx * static_cast<size_t>(B), static_cast<size_t>(B) * sizeof(float));
            ph.push_back(h);
            ps.push_back(ds);
        }
        const int32_t n_valid = static_cast<int32_t>(ph.size());
        if (n_valid <= 0) return;
        for (int32_t off = 0; off < n_valid; off += stage_cap_blks) {
            const int32_t m = std::min(n_valid - off, stage_cap_blks);
            bck(cudaMemcpyAsync(stage_k_dev,  pk.data() + static_cast<size_t>(off) * be, static_cast<size_t>(m) * be, cudaMemcpyHostToDevice, stream), "non-uva h2d k");
            bck(cudaMemcpyAsync(stage_v_dev,  pv.data() + static_cast<size_t>(off) * be, static_cast<size_t>(m) * be, cudaMemcpyHostToDevice, stream), "non-uva h2d v");
            bck(cudaMemcpyAsync(stage_sk_dev, psk.data() + static_cast<size_t>(off) * B, static_cast<size_t>(m) * B * sizeof(float), cudaMemcpyHostToDevice, stream), "non-uva h2d sk");
            bck(cudaMemcpyAsync(stage_sv_dev, psv.data() + static_cast<size_t>(off) * B, static_cast<size_t>(m) * B * sizeof(float), cudaMemcpyHostToDevice, stream), "non-uva h2d sv");
            bck(cudaMemcpyAsync(stage_h_dev,  ph.data() + off, static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "non-uva h2d h");
            bck(cudaMemcpyAsync(stage_s_dev,  ps.data() + off, static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "non-uva h2d s");
            const bool is_q8_hot = cfg.hot_is_q8();
            if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
                auto run = [&](auto td) {
                    constexpr int DC = decltype(td)::value;
                    if (is_q8_hot) {
                        staged_gather_wht4_q8_kernel<DC><<<static_cast<unsigned>(m), 256, 0, stream>>>(
                            stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, d_wht_signs,
                            stage_h_dev, stage_s_dev, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                            m, cfg.n_head_kv, W, B);
                    } else {
                        staged_gather_wht4_kernel<DC><<<static_cast<unsigned>(m), 256, 0, stream>>>(
                            stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, d_wht_signs,
                            stage_h_dev, stage_s_dev, st.hot_k, st.hot_v, m, cfg.n_head_kv, W, B);
                    }
                };
                switch (cfg.head_dim) {
                    case 64:  run(std::integral_constant<int, 64>{});  break;
                    case 128: run(std::integral_constant<int, 128>{}); break;
                    case 192: run(std::integral_constant<int, 192>{}); break;
                    case 256: run(std::integral_constant<int, 256>{}); break;
                    case 320: run(std::integral_constant<int, 320>{}); break;
                    case 512: run(std::integral_constant<int, 512>{}); break;
                    default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
                }
            } else if (is_q8_hot) {
                staged_gather_int8_q8_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
                    stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                    stage_h_dev, stage_s_dev, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                    m, cfg.n_head_kv, W, B, cfg.head_dim);
            } else {
                staged_gather_int8_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
                    stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                    stage_h_dev, stage_s_dev, st.hot_k, st.hot_v, m, cfg.n_head_kv, W, B, cfg.head_dim);
            }
            bck(cudaGetLastError(), "staged_gather_kernel");
            bck(cudaStreamSynchronize(stream), "non-uva chunk sync");
        }
    }

    void launch_seal_prefill_blocks(LayerState& st, const float* k_f32, const float* v_f32,
                                    int32_t blk0, int32_t n_blks, int32_t in_tok_offset, cudaStream_t stream,
                                    bool write_host = true) {
        if (n_blks <= 0) return;
        const bool is_sphere = cfg.index_mode == BasinIndexMode::kSphereInt4;
        const bool is_wht4   = cfg.host_quant == BasinHostQuant::kWhtInt4;
        const size_t smem = is_sphere ? 0u : static_cast<size_t>(2 * cfg.head_dim) * sizeof(float);

        auto dispatch = [&](int8_t* ck, int8_t* cv, float* csk, float* csv, const int32_t* bt,
                            int32_t cpu_M, int32_t b0, int32_t cb0, int32_t nb, int32_t ito) {
            const dim3 grid(static_cast<unsigned>(nb), static_cast<unsigned>(cfg.n_head_kv));
            const float* v_arg = write_host ? v_f32 : nullptr;
            auto call = [&](auto td, auto ts, auto tw) {
                constexpr int DC = decltype(td)::value;
                constexpr bool SP = decltype(ts)::value;
                constexpr bool W4 = decltype(tw)::value;
                prefill_seal_full_blocks_kernel<DC, SP, W4><<<grid, 256, smem, stream>>>(
                    k_f32, v_arg, ck, cv, csk, csv,
                    st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax,
                    d_wht_signs, st.sphere_packed, st.sphere_scale, st.sphere_radii,
                    bt, cfg.n_head_kv, cfg.max_blocks(), cpu_M, cfg.block_size,
                    cfg.head_dim, cfg.effective_rope_dim(), b0, cb0, nb, ito, pool_cap);
            };
            if (!is_sphere && !is_wht4) {
                call(std::integral_constant<int, 0>{}, std::false_type{}, std::false_type{});
            } else {
                auto by_dim = [&](auto td) {
                    if (is_sphere && is_wht4) call(td, std::true_type{}, std::true_type{});
                    else if (is_sphere)       call(td, std::true_type{}, std::false_type{});
                    else                      call(td, std::false_type{}, std::true_type{});
                };
                switch (cfg.head_dim) {
                    case 64:  by_dim(std::integral_constant<int, 64>{});  break;
                    case 128: by_dim(std::integral_constant<int, 128>{}); break;
                    case 192: by_dim(std::integral_constant<int, 192>{}); break;
                    case 256: by_dim(std::integral_constant<int, 256>{}); break;
                    case 320: by_dim(std::integral_constant<int, 320>{}); break;
                    case 512: by_dim(std::integral_constant<int, 512>{}); break;
                    default: throw std::invalid_argument("BasinKV: unsupported WHT head_dim");
                }
            }
            bck(cudaGetLastError(), "prefill_seal_full_blocks_kernel");
        };

        if (!write_host) {
            dispatch(nullptr, nullptr, nullptr, nullptr, nullptr,
                     cfg.max_blocks(), blk0, blk0, n_blks, in_tok_offset);
        } else if (use_uva) {
            dispatch(cold_dev_k(st), cold_dev_v(st), cold_dev_sk(st), cold_dev_sv(st),
                     is_paged ? st.d_block_table : nullptr,
                     cfg.max_blocks(), blk0, blk0, n_blks, in_tok_offset);
        } else {
            const int32_t M = cfg.max_blocks();
            const int32_t B = cfg.block_size;
            const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            const int32_t max_tile = std::max<int32_t>(1, stage_cap_blks / cfg.n_head_kv);
            int8_t* hk_base = cold_host_k(st);
            int8_t* hv_base = cold_host_v(st);
            float*  sk_base = cold_host_sk(st);
            float*  sv_base = cold_host_sv(st);
            for (int32_t off = 0; off < n_blks; off += max_tile) {
                const int32_t nb = std::min(n_blks - off, max_tile);
                dispatch(stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, nullptr,
                         nb, blk0 + off, 0, nb, in_tok_offset + off * B);
                if (is_paged) {
                    for (int32_t bi = 0; bi < nb; ++bi) {
                        const int32_t lb = blk0 + off + bi;
                        for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
                            size_t dst_off = 0;
                            if (!host_block_index(st, h, lb, dst_off)) continue;
                            const size_t src_off = static_cast<size_t>(h) * static_cast<size_t>(nb) + static_cast<size_t>(bi);
                            bck(cudaMemcpyAsync(hk_base + dst_off * be, stage_k_dev + src_off * be, be, cudaMemcpyDeviceToHost, stream), "non-uva paged prefill d2h k");
                            bck(cudaMemcpyAsync(hv_base + dst_off * be, stage_v_dev + src_off * be, be, cudaMemcpyDeviceToHost, stream), "non-uva paged prefill d2h v");
                            bck(cudaMemcpyAsync(sk_base + dst_off * B, stage_sk_dev + src_off * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, stream), "non-uva paged prefill d2h sk");
                            bck(cudaMemcpyAsync(sv_base + dst_off * B, stage_sv_dev + src_off * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, stream), "non-uva paged prefill d2h sv");
                        }
                    }
                } else {
                    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
                        const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(blk0 + off);
                        const size_t src_off = static_cast<size_t>(h) * static_cast<size_t>(nb);
                        bck(cudaMemcpyAsync(hk_base + dst_off * be, stage_k_dev + src_off * be, static_cast<size_t>(nb) * be, cudaMemcpyDeviceToHost, stream), "non-uva prefill d2h k");
                        bck(cudaMemcpyAsync(hv_base + dst_off * be, stage_v_dev + src_off * be, static_cast<size_t>(nb) * be, cudaMemcpyDeviceToHost, stream), "non-uva prefill d2h v");
                        bck(cudaMemcpyAsync(sk_base + dst_off * B, stage_sk_dev + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyDeviceToHost, stream), "non-uva prefill d2h sk");
                        bck(cudaMemcpyAsync(sv_base + dst_off * B, stage_sv_dev + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyDeviceToHost, stream), "non-uva prefill d2h sv");
                    }
                }
                bck(cudaStreamSynchronize(stream), "non-uva prefill sync");
            }
        }
    }

    void launch_seal_hot_slot(LayerState& st, int32_t src_slot, int32_t blk, cudaStream_t stream) {
        const bool is_sphere = cfg.index_mode == BasinIndexMode::kSphereInt4;
        const bool is_wht4   = cfg.host_quant == BasinHostQuant::kWhtInt4;
        const bool is_q8_hot = cfg.hot_is_q8();
        const size_t smem = is_sphere ? 0u : static_cast<size_t>(2 * cfg.head_dim) * sizeof(float);

        auto dispatch = [&](int8_t* ck, int8_t* cv, float* csk, float* csv, const int32_t* bt,
                            int32_t cpu_M, int32_t host_blk) {
            const unsigned grid = static_cast<unsigned>(cfg.n_head_kv);
            auto call = [&](auto td, auto ts, auto tw) {
                constexpr int DC = decltype(td)::value;
                constexpr bool SP = decltype(ts)::value;
                constexpr bool W4 = decltype(tw)::value;
                if (is_q8_hot) {
                    seal_hot_slot_block_q8_kernel<DC, SP, W4><<<grid, 256, smem, stream>>>(
                        st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, ck, cv, csk, csv,
                        st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax,
                        d_wht_signs, st.sphere_packed, st.sphere_scale, st.sphere_radii,
                        bt, cfg.n_head_kv, cfg.max_blocks(), cpu_M, cfg.block_size,
                        cfg.head_dim, cfg.effective_rope_dim(), src_slot, blk, host_blk, pool_cap);
                } else {
                    seal_hot_slot_block_kernel<DC, SP, W4><<<grid, 256, smem, stream>>>(
                        st.hot_k, st.hot_v, ck, cv, csk, csv,
                        st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax,
                        d_wht_signs, st.sphere_packed, st.sphere_scale, st.sphere_radii,
                        bt, cfg.n_head_kv, cfg.max_blocks(), cpu_M, cfg.block_size,
                        cfg.head_dim, cfg.effective_rope_dim(), src_slot, blk, host_blk, pool_cap);
                }
            };
            if (!is_sphere && !is_wht4) {
                call(std::integral_constant<int, 0>{}, std::false_type{}, std::false_type{});
            } else {
                auto by_dim = [&](auto td) {
                    if (is_sphere && is_wht4) call(td, std::true_type{}, std::true_type{});
                    else if (is_sphere)       call(td, std::true_type{}, std::false_type{});
                    else                      call(td, std::false_type{}, std::true_type{});
                };
                switch (cfg.head_dim) {
                    case 64:  by_dim(std::integral_constant<int, 64>{});  break;
                    case 128: by_dim(std::integral_constant<int, 128>{}); break;
                    case 192: by_dim(std::integral_constant<int, 192>{}); break;
                    case 256: by_dim(std::integral_constant<int, 256>{}); break;
                    case 320: by_dim(std::integral_constant<int, 320>{}); break;
                    case 512: by_dim(std::integral_constant<int, 512>{}); break;
                    default: throw std::invalid_argument("BasinKV: unsupported WHT head_dim");
                }
            }
            bck(cudaGetLastError(), "seal_hot_slot_block_kernel");
        };

        if (use_uva) {
            dispatch(cold_dev_k(st), cold_dev_v(st), cold_dev_sk(st), cold_dev_sv(st),
                     is_paged ? st.d_block_table : nullptr, cfg.max_blocks(), blk);
        } else {
            dispatch(stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, nullptr, 1, 0);
            const int32_t B = cfg.block_size;
            const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            int8_t* hk_base = cold_host_k(st);
            int8_t* hv_base = cold_host_v(st);
            float*  sk_base = cold_host_sk(st);
            float*  sv_base = cold_host_sv(st);
            for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
                size_t dst_off = 0;
                if (!host_block_index(st, h, blk, dst_off)) continue;
                bck(cudaMemcpyAsync(hk_base + dst_off * be, stage_k_dev + static_cast<size_t>(h) * be, be, cudaMemcpyDeviceToHost, stream), "non-uva slot d2h k");
                bck(cudaMemcpyAsync(hv_base + dst_off * be, stage_v_dev + static_cast<size_t>(h) * be, be, cudaMemcpyDeviceToHost, stream), "non-uva slot d2h v");
                bck(cudaMemcpyAsync(sk_base + dst_off * B, stage_sk_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, stream), "non-uva slot d2h sk");
                bck(cudaMemcpyAsync(sv_base + dst_off * B, stage_sv_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, stream), "non-uva slot d2h sv");
            }
            bck(cudaStreamSynchronize(stream), "non-uva slot sync");
        }
    }

    // Re-seed hot slab & page tables from host KV for `new_seq_len` (maintains zero-hole invariant).
    // If `preserve_sparse` is true, keeps already-resident sparse blocks in `[sink, elig_end)` when valid.
    // `preserve_open_tail_from_slot`: if >= 0 and `new_seq_len % B != 0`, preserves open-tail tokens
    // `[0, new_seq_len % B)` already sitting in `hot_k/v[preserve_open_tail_from_slot]`.
    void rebuild_hot_slab_for_len(int32_t slot, int32_t new_seq_len, bool preserve_sparse,
                                  int32_t preserve_open_tail_from_slot, cudaStream_t stream) {
        LayerState& st = layers[static_cast<size_t>(slot)];
        const int32_t H = cfg.n_head_kv;
        const int32_t W = cfg.resident_blocks();
        const int32_t M = cfg.max_blocks();
        const int32_t B = cfg.block_size;
        const int32_t D = cfg.head_dim;
        const int32_t sink   = cfg.sink_blocks;
        const int32_t local  = cfg.local_blocks;
        const int32_t lstart = cfg.local_slot_start();
        const int32_t tslot  = cfg.tail_slot();
        const int32_t row_elems = H * D;

        // Read existing page table if preserving sparse hits across rollback/prefill
        std::vector<int32_t> old_g2c;
        if (preserve_sparse && new_seq_len > W * B) {
            old_g2c.resize(static_cast<size_t>(H) * static_cast<size_t>(W), -1);
            bck(cudaMemcpyAsync(old_g2c.data(), st.gpu_to_cpu, old_g2c.size() * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream), "reseed read g2c");
            bck(cudaStreamSynchronize(stream), "reseed sync g2c");
        }

        // Preserve unsealed open-tail tokens if they sit in a slot that might be overwritten
        const int32_t full_blks  = new_seq_len / B;
        const int32_t open_valid = new_seq_len % B;
        const int32_t n_blks     = (new_seq_len + B - 1) / B;
        const int32_t last_blk   = (new_seq_len > 0) ? ((new_seq_len - 1) / B) : -1;
        const int32_t target_tail_slot = (new_seq_len <= W * B) ? last_blk : tslot;

        std::vector<uint16_t> saved_tail_k, saved_tail_v;
        std::vector<int8_t>   saved_tail_k_q8, saved_tail_v_q8;
        std::vector<uint16_t> saved_tail_ks, saved_tail_vs;
        const bool is_q8_hot = cfg.hot_is_q8();
        const int32_t row_scales = row_elems >> 5;
        if (open_valid > 0 && preserve_open_tail_from_slot >= 0) {
            if (is_q8_hot) {
                const size_t n_c = static_cast<size_t>(open_valid) * static_cast<size_t>(row_elems);
                const size_t n_s = static_cast<size_t>(open_valid) * static_cast<size_t>(row_scales);
                saved_tail_k_q8.resize(n_c);
                saved_tail_v_q8.resize(n_c);
                saved_tail_ks.resize(n_s);
                saved_tail_vs.resize(n_s);
                const size_t src_off    = static_cast<size_t>(preserve_open_tail_from_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                const size_t sc_src_off = static_cast<size_t>(preserve_open_tail_from_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_scales);
                bck(cudaMemcpyAsync(saved_tail_k_q8.data(), st.hot_k_q8 + src_off, n_c, cudaMemcpyDeviceToHost, stream), "save open tail k_q8");
                bck(cudaMemcpyAsync(saved_tail_v_q8.data(), st.hot_v_q8 + src_off, n_c, cudaMemcpyDeviceToHost, stream), "save open tail v_q8");
                bck(cudaMemcpyAsync(saved_tail_ks.data(), st.hot_k_scale + sc_src_off, n_s * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "save open tail ks");
                bck(cudaMemcpyAsync(saved_tail_vs.data(), st.hot_v_scale + sc_src_off, n_s * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "save open tail vs");
                bck(cudaStreamSynchronize(stream), "save open tail q8 sync");
            } else {
                const size_t n_h = static_cast<size_t>(open_valid) * static_cast<size_t>(row_elems);
                saved_tail_k.resize(n_h);
                saved_tail_v.resize(n_h);
                const size_t src_off = static_cast<size_t>(preserve_open_tail_from_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                bck(cudaMemcpyAsync(saved_tail_k.data(), st.hot_k + src_off, n_h * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "save open tail k");
                bck(cudaMemcpyAsync(saved_tail_v.data(), st.hot_v + src_off, n_h * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "save open tail v");
                bck(cudaStreamSynchronize(stream), "save open tail sync");
            }
        }

        std::vector<int32_t> g2c(static_cast<size_t>(H) * static_cast<size_t>(W), -1);
        std::vector<int32_t> c2g(static_cast<size_t>(H) * static_cast<size_t>(M), -1);
        std::vector<int64_t> lrs(static_cast<size_t>(H) * static_cast<size_t>(W), st.step);

        if (new_seq_len > 0) {
            if (new_seq_len <= W * B) {
                // Linear 1:1 mapping for short context (bit-identical to dense FP16!)
                for (int32_t h = 0; h < H; ++h) {
                    for (int32_t b = 0; b < n_blks; ++b) {
                        g2c[static_cast<size_t>(h) * W + b] = b;
                        c2g[static_cast<size_t>(h) * M + b] = b;
                    }
                }
            } else {
                // Sparse steady state: zero-hole canonical slot map
                //   [0, sink)          <- sink blocks 0..sink-1
                //   [lstart, W-1)      <- local ring: [last_blk - (local - 1) .. last_blk - 1]
                //   W - 1              <- last_blk (full if new_seq_len % B == 0, else open_valid rows)
                //   [sink, lstart)     <- preserved eligible sparse blocks + backfilled most-recent eligible blocks
                const int32_t ring_start_blk = last_blk - (local - 1);   // > sink + sparse - 1 >= sink
                for (int32_t h = 0; h < H; ++h) {
                    int32_t* g_row = g2c.data() + static_cast<size_t>(h) * W;
                    int32_t* c_row = c2g.data() + static_cast<size_t>(h) * M;
                    for (int32_t b = 0; b < sink; ++b) {
                        g_row[b] = b;
                        c_row[b] = b;
                    }
                    for (int32_t b = ring_start_blk; b < last_blk; ++b) {
                        int32_t rs = canonical_ring_slot(b, lstart, local);
                        g_row[rs] = b;
                        c_row[b]  = rs;
                    }
                    g_row[tslot]    = last_blk;
                    c_row[last_blk] = tslot;

                    // Preserve valid sparse slots first
                    if (!old_g2c.empty()) {
                        const int32_t* og = old_g2c.data() + static_cast<size_t>(h) * W;
                        for (int32_t s = sink; s < lstart; ++s) {
                            int32_t b = og[s];
                            if (b >= sink && b < ring_start_blk && c_row[b] < 0) {
                                g_row[s] = b;
                                c_row[b] = s;
                            }
                        }
                    }
                    // Backfill any unfilled sparse slots with most recent non-resident eligible blocks
                    int32_t cand = ring_start_blk - 1;
                    for (int32_t s = sink; s < lstart; ++s) {
                        if (g_row[s] >= 0) continue;
                        while (cand >= sink && c_row[cand] >= 0) --cand;
                        if (cand >= sink) {
                            g_row[s] = cand;
                            c_row[cand] = s;
                            --cand;
                        }
                    }
                }
            }
        }

        bck(cudaMemcpyAsync(st.gpu_to_cpu, g2c.data(), g2c.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "reseed g2c");
        bck(cudaMemcpyAsync(st.cpu_to_gpu, c2g.data(), c2g.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "reseed c2g");
        bck(cudaMemcpyAsync(st.last_selected_step, lrs.data(), lrs.size() * sizeof(int64_t), cudaMemcpyHostToDevice, stream), "reseed lrs");

        // Populate all resident full blocks from host KV
        if (full_blks > 0) {
            if (use_uva) {
                const dim3 grid(static_cast<unsigned>(W), static_cast<unsigned>(H));
                const int8_t* ck  = cold_dev_k(st);
                const int8_t* cv  = cold_dev_v(st);
                const float*  csk = cold_dev_sk(st);
                const float*  csv = cold_dev_sv(st);
                const int32_t* bt = is_paged ? st.d_block_table : nullptr;
                if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
                    auto run = [&](auto td) {
                        constexpr int DC = decltype(td)::value;
                        if (is_q8_hot) {
                            reseed_hot_from_host_wht4_q8_kernel<DC><<<grid, 256, 0, stream>>>(
                                ck, cv, csk, csv,
                                d_wht_signs, st.gpu_to_cpu, st.hot_k_q8, st.hot_v_q8,
                                st.hot_k_scale, st.hot_v_scale, bt, H, M, W, B, full_blks, pool_cap);
                        } else {
                            reseed_hot_from_host_wht4_kernel<DC><<<grid, 256, 0, stream>>>(
                                ck, cv, csk, csv,
                                d_wht_signs, st.gpu_to_cpu, st.hot_k, st.hot_v, bt, H, M, W, B, full_blks, pool_cap);
                        }
                    };
                    switch (D) {
                        case 64:  run(std::integral_constant<int, 64>{});  break;
                        case 128: run(std::integral_constant<int, 128>{}); break;
                        case 192: run(std::integral_constant<int, 192>{}); break;
                        case 256: run(std::integral_constant<int, 256>{}); break;
                        case 320: run(std::integral_constant<int, 320>{}); break;
                        case 512: run(std::integral_constant<int, 512>{}); break;
                        default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
                    }
                } else if (is_q8_hot) {
                    reseed_hot_from_host_int8_q8_kernel<<<grid, 256, 0, stream>>>(
                        ck, cv, csk, csv,
                        st.gpu_to_cpu, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                        bt, H, M, W, B, D, full_blks, pool_cap);
                } else {
                    reseed_hot_from_host_int8_kernel<<<grid, 256, 0, stream>>>(
                        ck, cv, csk, csv,
                        st.gpu_to_cpu, st.hot_k, st.hot_v, bt, H, M, W, B, D, full_blks, pool_cap);
                }
                bck(cudaGetLastError(), "reseed_hot_from_host_kernel");
            } else {
                // Non-UVA: gather all resident full blocks via staging
                const size_t hd = static_cast<size_t>(cfg.host_kv_dim());
                const size_t be = static_cast<size_t>(B) * hd;
                const int8_t* hk_base = cold_host_k(st);
                const int8_t* hv_base = cold_host_v(st);
                const float*  sk_base = cold_host_sk(st);
                const float*  sv_base = cold_host_sv(st);
                std::vector<int8_t> pk, pv;
                std::vector<float> psk, psv;
                std::vector<int32_t> ph, ps;
                for (int32_t h = 0; h < H; ++h) {
                    for (int32_t s = 0; s < W; ++s) {
                        int32_t blk = g2c[static_cast<size_t>(h) * W + s];
                        if (blk < 0 || blk >= full_blks) continue;
                        size_t idx = 0;
                        if (!host_block_index(st, h, blk, idx)) continue;
                        const size_t cur = ph.size();
                        pk.resize((cur + 1) * be); pv.resize((cur + 1) * be);
                        psk.resize((cur + 1) * B); psv.resize((cur + 1) * B);
                        std::memcpy(pk.data() + cur * be, hk_base + idx * be, be);
                        std::memcpy(pv.data() + cur * be, hv_base + idx * be, be);
                        std::memcpy(psk.data() + cur * B, sk_base + idx * B, static_cast<size_t>(B) * sizeof(float));
                        std::memcpy(psv.data() + cur * B, sv_base + idx * B, static_cast<size_t>(B) * sizeof(float));
                        ph.push_back(h); ps.push_back(s);
                    }
                }
                const int32_t nv = static_cast<int32_t>(ph.size());
                for (int32_t off = 0; off < nv; off += stage_cap_blks) {
                    const int32_t m = std::min(nv - off, stage_cap_blks);
                    bck(cudaMemcpyAsync(stage_k_dev, pk.data() + static_cast<size_t>(off) * be, static_cast<size_t>(m) * be, cudaMemcpyHostToDevice, stream), "reseed stage k");
                    bck(cudaMemcpyAsync(stage_v_dev, pv.data() + static_cast<size_t>(off) * be, static_cast<size_t>(m) * be, cudaMemcpyHostToDevice, stream), "reseed stage v");
                    bck(cudaMemcpyAsync(stage_sk_dev, psk.data() + static_cast<size_t>(off) * B, static_cast<size_t>(m) * B * sizeof(float), cudaMemcpyHostToDevice, stream), "reseed stage sk");
                    bck(cudaMemcpyAsync(stage_sv_dev, psv.data() + static_cast<size_t>(off) * B, static_cast<size_t>(m) * B * sizeof(float), cudaMemcpyHostToDevice, stream), "reseed stage sv");
                    bck(cudaMemcpyAsync(stage_h_dev, ph.data() + off, static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "reseed stage h");
                    bck(cudaMemcpyAsync(stage_s_dev, ps.data() + off, static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "reseed stage s");
                    if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
                        auto run = [&](auto td) {
                            constexpr int DC = decltype(td)::value;
                            if (is_q8_hot) {
                                staged_gather_wht4_q8_kernel<DC><<<static_cast<unsigned>(m), 256, 0, stream>>>(
                                    stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, d_wht_signs,
                                    stage_h_dev, stage_s_dev, st.hot_k_q8, st.hot_v_q8,
                                    st.hot_k_scale, st.hot_v_scale, m, H, W, B);
                            } else {
                                staged_gather_wht4_kernel<DC><<<static_cast<unsigned>(m), 256, 0, stream>>>(
                                    stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, d_wht_signs,
                                    stage_h_dev, stage_s_dev, st.hot_k, st.hot_v, m, H, W, B);
                            }
                        };
                        switch (D) {
                            case 64:  run(std::integral_constant<int, 64>{});  break;
                            case 128: run(std::integral_constant<int, 128>{}); break;
                            case 192: run(std::integral_constant<int, 192>{}); break;
                            case 256: run(std::integral_constant<int, 256>{}); break;
                            case 320: run(std::integral_constant<int, 320>{}); break;
                            case 512: run(std::integral_constant<int, 512>{}); break;
                            default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
                        }
                    } else if (is_q8_hot) {
                        staged_gather_int8_q8_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
                            stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                            stage_h_dev, stage_s_dev, st.hot_k_q8, st.hot_v_q8,
                            st.hot_k_scale, st.hot_v_scale, m, H, W, B, D);
                    } else {
                        staged_gather_int8_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
                            stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                            stage_h_dev, stage_s_dev, st.hot_k, st.hot_v, m, H, W, B, D);
                    }
                    bck(cudaGetLastError(), "reseed staged_gather");
                    bck(cudaStreamSynchronize(stream), "reseed stage sync");
                }
            }
        }

        // Restore unsealed open-tail tokens & zero unused remainder of target_tail_slot
        if (open_valid > 0 && target_tail_slot >= 0) {
            if (is_q8_hot) {
                if (!saved_tail_k_q8.empty()) {
                    const size_t dst_off    = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                    const size_t sc_dst_off = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_scales);
                    bck(cudaMemcpyAsync(st.hot_k_q8 + dst_off, saved_tail_k_q8.data(), saved_tail_k_q8.size(), cudaMemcpyHostToDevice, stream), "restore tail k_q8");
                    bck(cudaMemcpyAsync(st.hot_v_q8 + dst_off, saved_tail_v_q8.data(), saved_tail_v_q8.size(), cudaMemcpyHostToDevice, stream), "restore tail v_q8");
                    bck(cudaMemcpyAsync(st.hot_k_scale + sc_dst_off, saved_tail_ks.data(), saved_tail_ks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "restore tail ks");
                    bck(cudaMemcpyAsync(st.hot_v_scale + sc_dst_off, saved_tail_vs.data(), saved_tail_vs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "restore tail vs");
                    bck(cudaStreamSynchronize(stream), "restore tail q8 sync");
                }
                const int32_t rem = B - open_valid;
                if (rem > 0) {
                    const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
                    zero_q8_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, stream>>>(
                        st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                        static_cast<int64_t>(target_tail_slot) * B + open_valid, rem, row_elems);
                    bck(cudaGetLastError(), "zero_q8_rows_kernel");
                }
            } else {
                if (!saved_tail_k.empty()) {
                    const size_t dst_off = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                    bck(cudaMemcpyAsync(st.hot_k + dst_off, saved_tail_k.data(), saved_tail_k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "restore tail k");
                    bck(cudaMemcpyAsync(st.hot_v + dst_off, saved_tail_v.data(), saved_tail_v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "restore tail v");
                }
                const int32_t rem = B - open_valid;
                if (rem > 0) {
                    const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
                    zero_f16_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, stream>>>(
                        st.hot_k, st.hot_v, static_cast<int64_t>(target_tail_slot) * B + open_valid, rem, row_elems);
                    bck(cudaGetLastError(), "zero_f16_rows_kernel");
                }
            }
        }

        // Recompute exact FP32 tail_k_min/max for Quest mode on the active last slot
        if (st.tail_k_min != nullptr) {
            const int32_t valid_in_last = (new_seq_len == 0) ? 0 : (open_valid > 0 ? open_valid : B);
            const int32_t last_slot = (target_tail_slot >= 0) ? target_tail_slot : 0;
            const int64_t tot = static_cast<int64_t>(H) * D;
            if (is_q8_hot) {
                recompute_tail_extrema_q8_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, stream>>>(
                    st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max, H, B, D, last_slot, valid_in_last);
            } else {
                recompute_tail_extrema_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, stream>>>(
                    st.hot_k, st.tail_k_min, st.tail_k_max, H, B, D, last_slot, valid_in_last);
            }
            bck(cudaGetLastError(), "recompute_tail_extrema_kernel");
        }

        st.seq_len = new_seq_len;
        st.flushed_blks = full_blks;
        st.host_valid_rows = std::max(full_blks * B, std::min(st.host_valid_rows, new_seq_len));
        const long long eff = new_seq_len > 0
            ? ((new_seq_len - 1 < W * B) ? static_cast<long long>(new_seq_len - 1)
                                         : static_cast<long long>((W - 1) * B + ((new_seq_len - 1) % B)))
            : 0LL;
        set_scalars_kernel<<<1, 1, 0, stream>>>(st.d_seq_len, st.seq_len, st.d_step, st.step, st.d_eff_pos, eff);
        bck(cudaGetLastError(), "set_scalars_kernel(reseed)");
    }

    void launch_materialize_raw(const int8_t* ck, const int8_t* cv, const float* csk, const float* csv,
                                const half* hot_k, const half* hot_v,
                                half* dst_k, half* dst_v,
                                const int32_t* block_table,
                                int32_t M_stride, int32_t row0, int32_t count,
                                int32_t flushed_rows, int32_t tail_slot, cudaStream_t ms) {
        const int32_t H = cfg.n_head_kv;
        const int32_t B = cfg.block_size;
        const int32_t D = cfg.head_dim;
        if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
            const int64_t items = static_cast<int64_t>(count) * H;
            const unsigned grid = static_cast<unsigned>((items + 7) / 8);
            auto run = [&](auto td) {
                constexpr int DC = decltype(td)::value;
                materialize_range_wht4_kernel<DC><<<grid, 256, 0, ms>>>(
                    ck, cv, csk, csv, d_wht_signs,
                    hot_k, hot_v, dst_k, dst_v,
                    block_table, H, M_stride, B, row0, count, flushed_rows, tail_slot, pool_cap);
            };
            switch (D) {
                case 64:  run(std::integral_constant<int, 64>{});  break;
                case 128: run(std::integral_constant<int, 128>{}); break;
                case 192: run(std::integral_constant<int, 192>{}); break;
                case 256: run(std::integral_constant<int, 256>{}); break;
                case 320: run(std::integral_constant<int, 320>{}); break;
                case 512: run(std::integral_constant<int, 512>{}); break;
                default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
            }
        } else {
            const dim3 grid(static_cast<unsigned>(count), static_cast<unsigned>(H));
            materialize_range_int8_kernel<<<grid, 128, 0, ms>>>(
                ck, cv, csk, csv,
                hot_k, hot_v, dst_k, dst_v,
                block_table, H, M_stride, B, D, row0, count, flushed_rows, tail_slot, pool_cap);
        }
        bck(cudaGetLastError(), "materialize_range_kernel");
    }

    void launch_materialize_raw_q8(const int8_t* ck, const int8_t* cv, const float* csk, const float* csv,
                                   const int8_t* hot_k_q8, const int8_t* hot_v_q8,
                                   const half* hot_k_scale, const half* hot_v_scale,
                                   half* dst_k, half* dst_v,
                                   const int32_t* block_table,
                                   int32_t M_stride, int32_t row0, int32_t count,
                                   int32_t flushed_rows, int32_t tail_slot, cudaStream_t ms) {
        const int32_t H = cfg.n_head_kv;
        const int32_t B = cfg.block_size;
        const int32_t D = cfg.head_dim;
        if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
            const int64_t items = static_cast<int64_t>(count) * H;
            const unsigned grid = static_cast<unsigned>((items + 7) / 8);
            auto run = [&](auto td) {
                constexpr int DC = decltype(td)::value;
                materialize_range_wht4_q8_kernel<DC><<<grid, 256, 0, ms>>>(
                    ck, cv, csk, csv, d_wht_signs,
                    hot_k_q8, hot_v_q8, hot_k_scale, hot_v_scale, dst_k, dst_v,
                    block_table, H, M_stride, B, row0, count, flushed_rows, tail_slot, pool_cap);
            };
            switch (D) {
                case 64:  run(std::integral_constant<int, 64>{});  break;
                case 128: run(std::integral_constant<int, 128>{}); break;
                case 192: run(std::integral_constant<int, 192>{}); break;
                case 256: run(std::integral_constant<int, 256>{}); break;
                case 320: run(std::integral_constant<int, 320>{}); break;
                case 512: run(std::integral_constant<int, 512>{}); break;
                default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
            }
        } else {
            const dim3 grid(static_cast<unsigned>(count), static_cast<unsigned>(H));
            materialize_range_int8_q8_kernel<<<grid, 128, 0, ms>>>(
                ck, cv, csk, csv,
                hot_k_q8, hot_v_q8, hot_k_scale, hot_v_scale, dst_k, dst_v,
                block_table, H, M_stride, B, D, row0, count, flushed_rows, tail_slot, pool_cap);
        }
        bck(cudaGetLastError(), "materialize_range_q8_kernel");
    }

    void materialize_from_host_to_hot_q8(LayerState& st, int32_t row0, int32_t count,
                                         int64_t dst_hot_row0, cudaStream_t ms) {
        if (count <= 0) return;
        const int32_t row_elems = cfg.n_head_kv * cfg.head_dim;
        const size_t  row_bytes = static_cast<size_t>(row_elems) * sizeof(half);
        const int32_t chunk_cap = std::min<int32_t>(count, 2048);
        half *tmp_k = nullptr, *tmp_v = nullptr;
        try {
            bck(cudaMalloc(&tmp_k, static_cast<size_t>(chunk_cap) * row_bytes), "mat_host_q8 tmp_k");
            bck(cudaMalloc(&tmp_v, static_cast<size_t>(chunk_cap) * row_bytes), "mat_host_q8 tmp_v");
            for (int32_t off = 0; off < count; off += chunk_cap) {
                const int32_t m = std::min(count - off, chunk_cap);
                materialize_from_host_f16(st, row0 + off, m, tmp_k, tmp_v, ms);
                const int64_t total_groups = static_cast<int64_t>(m) * (row_elems >> 5);
                copy_to_q8_rows_kernel<half><<<static_cast<unsigned>((total_groups + 7) / 8), 256, 0, ms>>>(
                    tmp_k, tmp_v, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                    0, dst_hot_row0 + off, m, row_elems);
                bck(cudaGetLastError(), "copy_to_q8_rows_kernel<half>");
                bck(cudaStreamSynchronize(ms), "mat_host_q8 sync");
            }
        } catch (...) {
            (void) cudaStreamSynchronize(ms);
            if (tmp_v) (void) cudaFree(tmp_v);
            if (tmp_k) (void) cudaFree(tmp_k);
            throw;
        }
        (void) cudaFree(tmp_v);
        (void) cudaFree(tmp_k);
    }

    // Dequantize [row0, row0 + count) unconditionally from st's cold host KV (never reads st.hot_*).
    void materialize_from_host_f16(const LayerState& st, int32_t row0, int32_t count,
                                   half* dst_k_f16, half* dst_v_f16, cudaStream_t ms) {
        if (count <= 0) return;
        const int32_t H = cfg.n_head_kv;
        const int32_t M = cfg.max_blocks();
        const int32_t B = cfg.block_size;
        const int32_t D = cfg.head_dim;
        if (use_uva) {
            launch_materialize_raw(cold_dev_k(st), cold_dev_v(st), cold_dev_sk(st), cold_dev_sv(st),
                                   nullptr, nullptr, dst_k_f16, dst_v_f16,
                                   is_paged ? st.d_block_table : nullptr,
                                   M, row0, count, row0 + count, 0, ms);
        } else {
            const int32_t row_end = row0 + count;
            const int32_t b0 = row0 / B;
            const int32_t b1 = (row_end + B - 1) / B;
            const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            const int32_t max_tile = std::max<int32_t>(1, stage_cap_blks / H);
            const int8_t* hk_base = cold_host_k(st);
            const int8_t* hv_base = cold_host_v(st);
            const float*  sk_base = cold_host_sk(st);
            const float*  sv_base = cold_host_sv(st);
            for (int32_t blk = b0; blk < b1; blk += max_tile) {
                const int32_t nb = std::min(b1 - blk, max_tile);
                if (is_paged) {
                    for (int32_t bi = 0; bi < nb; ++bi) {
                        const int32_t lb = blk + bi;
                        for (int32_t h = 0; h < H; ++h) {
                            size_t src_off = 0;
                            if (!host_block_index(st, h, lb, src_off)) continue;
                            const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(nb) + static_cast<size_t>(bi);
                            bck(cudaMemcpyAsync(stage_k_dev + dst_off * be, hk_base + src_off * be, be, cudaMemcpyHostToDevice, ms), "non-uva paged mat_host k");
                            bck(cudaMemcpyAsync(stage_v_dev + dst_off * be, hv_base + src_off * be, be, cudaMemcpyHostToDevice, ms), "non-uva paged mat_host v");
                            bck(cudaMemcpyAsync(stage_sk_dev + dst_off * B, sk_base + src_off * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyHostToDevice, ms), "non-uva paged mat_host sk");
                            bck(cudaMemcpyAsync(stage_sv_dev + dst_off * B, sv_base + src_off * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyHostToDevice, ms), "non-uva paged mat_host sv");
                        }
                    }
                } else {
                    for (int32_t h = 0; h < H; ++h) {
                        const size_t src_off = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(blk);
                        const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(nb);
                        bck(cudaMemcpyAsync(stage_k_dev + dst_off * be, hk_base + src_off * be,
                                            static_cast<size_t>(nb) * be, cudaMemcpyHostToDevice, ms), "non-uva mat_host k");
                        bck(cudaMemcpyAsync(stage_v_dev + dst_off * be, hv_base + src_off * be,
                                            static_cast<size_t>(nb) * be, cudaMemcpyHostToDevice, ms), "non-uva mat_host v");
                        bck(cudaMemcpyAsync(stage_sk_dev + dst_off * B, sk_base + src_off * B,
                                            static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyHostToDevice, ms), "non-uva mat_host sk");
                        bck(cudaMemcpyAsync(stage_sv_dev + dst_off * B, sv_base + src_off * B,
                                            static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyHostToDevice, ms), "non-uva mat_host sv");
                    }
                }
                const int32_t tr0 = std::max(row0, blk * B);
                const int32_t tr1 = std::min(row_end, (blk + nb) * B);
                const int32_t tc  = tr1 - tr0;
                const int32_t local_row0  = tr0 - blk * B;
                const int64_t dst_row_off = static_cast<int64_t>(tr0 - row0) * H * D;
                launch_materialize_raw(stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                                       nullptr, nullptr,
                                       dst_k_f16 + dst_row_off, dst_v_f16 + dst_row_off,
                                       nullptr, nb, local_row0, tc, nb * B, 0, ms);
                bck(cudaStreamSynchronize(ms), "non-uva mat_host sync");
            }
        }
    }
};

bool basinkv_gpu_available() noexcept { return true; }

BasinKvPool::BasinKvPool() : impl_(std::make_unique<Impl>()) {}
BasinKvPool::~BasinKvPool() {
    try { destroy(); } catch (...) {}
}

void BasinKvPool::init(const BasinKvConfig& cfg) {
    destroy();
    basinkv_validate_config(cfg);
    ScopedDevice dev(cfg.device_id);

    impl_->cfg = cfg;
    const int32_t S  = cfg.n_seqs;
    const int32_t L  = cfg.n_layers;
    const size_t  total_slots = static_cast<size_t>(S) * static_cast<size_t>(L);
    const int32_t Hq = cfg.n_head_q;
    const int32_t Hk = cfg.n_head_kv;
    const int32_t D  = cfg.head_dim;
    const int32_t B  = cfg.block_size;
    const int32_t W  = cfg.resident_blocks();
    const int32_t M  = cfg.max_blocks();
    // Size transfer-plan and non-UVA staging buffers for kMaxTransferCap so cap_override up to 64
    // (e.g. post-prefill priming when cfg.transfer_cap < 64) never overflows in UVA or staged modes.
    const int32_t plan_cap = std::max<int32_t>(cfg.transfer_cap, kMaxTransferCap);
    const int32_t hd = cfg.host_kv_dim();

    // Probe UVA capability
    cudaDeviceProp prop{};
    bck(cudaGetDeviceProperties(&prop, cfg.device_id), "cudaGetDeviceProperties");
    impl_->use_uva  = (!cfg.disable_uva) && (prop.canMapHostMemory != 0);
    impl_->is_paged = cfg.is_paged();
    impl_->pool_cap = impl_->is_paged ? basinkv_resolve_pool_blocks(cfg) : 0;

    try {
        bck(cudaStreamCreateWithFlags(&impl_->bg_stream, cudaStreamNonBlocking), "bg_stream");
        bck(cudaEventCreateWithFlags(&impl_->capture_join_event, cudaEventDisableTiming), "capture_join_event");
        bck(cudaMalloc(&impl_->shared_scores, static_cast<size_t>(Hk) * M * sizeof(float)), "shared_scores");

        if (cfg.index_mode == BasinIndexMode::kSphereInt4 || cfg.host_quant == BasinHostQuant::kWhtInt4) {
            basinkv_generate_wht_signs(D, cfg.wht_seed, impl_->h_wht_signs);
            bck(cudaMalloc(&impl_->d_wht_signs, static_cast<size_t>(D) * sizeof(float)), "d_wht_signs");
            bck(cudaMemcpy(impl_->d_wht_signs, impl_->h_wht_signs.data(), static_cast<size_t>(D) * sizeof(float),
                           cudaMemcpyHostToDevice), "upload d_wht_signs");
        }

        if (impl_->is_paged) {
            const size_t P = static_cast<size_t>(impl_->pool_cap);
            const size_t pool_kv_bytes = P * static_cast<size_t>(Hk) * static_cast<size_t>(B) * static_cast<size_t>(hd);
            const size_t pool_sc_bytes = P * static_cast<size_t>(Hk) * static_cast<size_t>(B) * sizeof(float);
            if (impl_->use_uva) {
                const unsigned flags = cudaHostAllocMapped | cudaHostAllocPortable;
                cudaError_t ek  = cudaHostAlloc(&impl_->pool_host_k_i8, pool_kv_bytes, flags);
                cudaError_t ev  = (ek  == cudaSuccess) ? cudaHostAlloc(&impl_->pool_host_v_i8, pool_kv_bytes, flags) : ek;
                cudaError_t esk = (ev  == cudaSuccess) ? cudaHostAlloc(&impl_->pool_host_k_scale, pool_sc_bytes, flags) : ev;
                cudaError_t esv = (esk == cudaSuccess) ? cudaHostAlloc(&impl_->pool_host_v_scale, pool_sc_bytes, flags) : esk;
                if (esv == cudaSuccess) {
                    void *pk = nullptr, *pv = nullptr, *psk = nullptr, *psv = nullptr;
                    ek  = cudaHostGetDevicePointer(&pk, impl_->pool_host_k_i8, 0);
                    ev  = (ek  == cudaSuccess) ? cudaHostGetDevicePointer(&pv, impl_->pool_host_v_i8, 0) : ek;
                    esk = (ev  == cudaSuccess) ? cudaHostGetDevicePointer(&psk, impl_->pool_host_k_scale, 0) : ev;
                    esv = (esk == cudaSuccess) ? cudaHostGetDevicePointer(&psv, impl_->pool_host_v_scale, 0) : esk;
                    if (esv == cudaSuccess) {
                        impl_->pool_dev_k_i8 = static_cast<int8_t*>(pk);
                        impl_->pool_dev_v_i8 = static_cast<int8_t*>(pv);
                        impl_->pool_dev_sk   = static_cast<float*>(psk);
                        impl_->pool_dev_sv   = static_cast<float*>(psv);
                    }
                }
                if (esv != cudaSuccess) {
                    cudaGetLastError();
                    if (impl_->pool_host_k_i8) { cudaFreeHost(impl_->pool_host_k_i8); impl_->pool_host_k_i8 = nullptr; }
                    if (impl_->pool_host_v_i8) { cudaFreeHost(impl_->pool_host_v_i8); impl_->pool_host_v_i8 = nullptr; }
                    if (impl_->pool_host_k_scale) { cudaFreeHost(impl_->pool_host_k_scale); impl_->pool_host_k_scale = nullptr; }
                    if (impl_->pool_host_v_scale) { cudaFreeHost(impl_->pool_host_v_scale); impl_->pool_host_v_scale = nullptr; }
                    impl_->pool_dev_k_i8 = impl_->pool_dev_v_i8 = nullptr;
                    impl_->pool_dev_sk = impl_->pool_dev_sv = nullptr;
                    impl_->use_uva = false;
                }
            }
            if (!impl_->pool_host_k_i8) {
                bck(cudaMallocHost(&impl_->pool_host_k_i8, pool_kv_bytes), "pool_host_k_i8");
                bck(cudaMallocHost(&impl_->pool_host_v_i8, pool_kv_bytes), "pool_host_v_i8");
                bck(cudaMallocHost(&impl_->pool_host_k_scale, pool_sc_bytes), "pool_host_k_scale");
                bck(cudaMallocHost(&impl_->pool_host_v_scale, pool_sc_bytes), "pool_host_v_scale");
            }

            bck(cudaMalloc(&impl_->d_free_stack, P * sizeof(int32_t)), "d_free_stack");
            bck(cudaMalloc(&impl_->d_free_top, sizeof(int32_t)), "d_free_top");
            bck(cudaMalloc(&impl_->d_refcount, P * sizeof(int32_t)), "d_refcount");
            bck(cudaMalloc(&impl_->d_pool_oom, sizeof(int32_t)), "d_pool_oom");

            impl_->h_free_stack.resize(P);
            impl_->h_refcount.assign(P, 0);
            for (int32_t i = 0; i < impl_->pool_cap; ++i) {
                impl_->h_free_stack[static_cast<size_t>(i)] = impl_->pool_cap - 1 - i;
            }
            impl_->h_free_top = impl_->pool_cap;
            impl_->h_pool_oom = 0;
            impl_->pool_gpu_dirty = false;
            impl_->approx_free_blocks = impl_->pool_cap;
            impl_->upload_pool_meta(nullptr);
        }

        impl_->layers.resize(total_slots);
        const bool   is_q8_hot    = cfg.hot_is_q8();
        const size_t hot_bytes    = static_cast<size_t>(W) * B * Hk * D * sizeof(half);
        const size_t hot_q8_bytes = static_cast<size_t>(W) * B * Hk * D * sizeof(int8_t);
        const size_t hot_sc_bytes = static_cast<size_t>(W) * B * Hk * (D / 32) * sizeof(half);
        const size_t host_kv_bytes = static_cast<size_t>(Hk) * M * B * static_cast<size_t>(hd);
        const size_t host_sc_bytes = static_cast<size_t>(Hk) * M * B * sizeof(float);

        for (size_t slot = 0; slot < total_slots; ++slot) {
            LayerState& st = impl_->layers[slot];
            if (is_q8_hot) {
                bck(cudaMalloc(&st.hot_k_q8, hot_q8_bytes), "hot_k_q8");
                bck(cudaMalloc(&st.hot_v_q8, hot_q8_bytes), "hot_v_q8");
                bck(cudaMalloc(&st.hot_k_scale, hot_sc_bytes), "hot_k_scale");
                bck(cudaMalloc(&st.hot_v_scale, hot_sc_bytes), "hot_v_scale");
                bck(cudaMemset(st.hot_k_q8, 0, hot_q8_bytes), "zero hot_k_q8");
                bck(cudaMemset(st.hot_v_q8, 0, hot_q8_bytes), "zero hot_v_q8");
                bck(cudaMemset(st.hot_k_scale, 0, hot_sc_bytes), "zero hot_k_scale");
                bck(cudaMemset(st.hot_v_scale, 0, hot_sc_bytes), "zero hot_v_scale");
            } else {
                bck(cudaMalloc(&st.hot_k, hot_bytes), "hot_k");
                bck(cudaMalloc(&st.hot_v, hot_bytes), "hot_v");
                bck(cudaMemset(st.hot_k, 0, hot_bytes), "zero hot_k");
                bck(cudaMemset(st.hot_v, 0, hot_bytes), "zero hot_v");
            }

            if (impl_->is_paged) {
                bck(cudaMalloc(&st.d_block_table, static_cast<size_t>(M) * sizeof(int32_t)), "d_block_table");
                bck(cudaMalloc(&st.d_flush_dst_phys, sizeof(int32_t)), "d_flush_dst_phys");
                st.h_block_table.assign(static_cast<size_t>(M), -1);
                impl_->upload_block_table(st, nullptr);
                const int32_t neg1 = -1;
                bck(cudaMemcpy(st.d_flush_dst_phys, &neg1, sizeof(int32_t), cudaMemcpyHostToDevice), "init d_flush_dst_phys");
            } else {
                // Allocate pinned host KV tier; fall back cleanly to non-UVA if mapped host alloc fails
                if (impl_->use_uva) {
                    const unsigned flags = cudaHostAllocMapped | cudaHostAllocPortable;
                    cudaError_t ek = cudaHostAlloc(&st.host_k_i8, host_kv_bytes, flags);
                    cudaError_t ev = (ek == cudaSuccess) ? cudaHostAlloc(&st.host_v_i8, host_kv_bytes, flags) : ek;
                    cudaError_t esk = (ev == cudaSuccess) ? cudaHostAlloc(&st.host_k_scale, host_sc_bytes, flags) : ev;
                    cudaError_t esv = (esk == cudaSuccess) ? cudaHostAlloc(&st.host_v_scale, host_sc_bytes, flags) : esk;
                    if (esv == cudaSuccess) {
                        void *pk = nullptr, *pv = nullptr, *psk = nullptr, *psv = nullptr;
                        ek  = cudaHostGetDevicePointer(&pk, st.host_k_i8, 0);
                        ev  = (ek == cudaSuccess) ? cudaHostGetDevicePointer(&pv, st.host_v_i8, 0) : ek;
                        esk = (ev == cudaSuccess) ? cudaHostGetDevicePointer(&psk, st.host_k_scale, 0) : ev;
                        esv = (esk == cudaSuccess) ? cudaHostGetDevicePointer(&psv, st.host_v_scale, 0) : esk;
                        if (esv == cudaSuccess) {
                            st.dev_host_k_i8 = static_cast<decltype(st.dev_host_k_i8)>(pk);
                            st.dev_host_v_i8 = static_cast<decltype(st.dev_host_v_i8)>(pv);
                            st.dev_host_sk   = static_cast<decltype(st.dev_host_sk)>(psk);
                            st.dev_host_sv   = static_cast<decltype(st.dev_host_sv)>(psv);
                        }
                    }
                    if (esv != cudaSuccess) {
                        cudaGetLastError();
                        // Fall back to non-UVA across all layers
                        if (st.host_k_i8) { cudaFreeHost(st.host_k_i8); st.host_k_i8 = nullptr; }
                        if (st.host_v_i8) { cudaFreeHost(st.host_v_i8); st.host_v_i8 = nullptr; }
                        if (st.host_k_scale) { cudaFreeHost(st.host_k_scale); st.host_k_scale = nullptr; }
                        if (st.host_v_scale) { cudaFreeHost(st.host_v_scale); st.host_v_scale = nullptr; }
                        st.dev_host_k_i8 = st.dev_host_v_i8 = nullptr;
                        st.dev_host_sk = st.dev_host_sv = nullptr;
                        impl_->use_uva = false;
                    }
                }
                if (!st.host_k_i8) {
                    bck(cudaMallocHost(&st.host_k_i8, host_kv_bytes), "host_k_i8");
                    bck(cudaMallocHost(&st.host_v_i8, host_kv_bytes), "host_v_i8");
                    bck(cudaMallocHost(&st.host_k_scale, host_sc_bytes), "host_k_scale");
                    bck(cudaMallocHost(&st.host_v_scale, host_sc_bytes), "host_v_scale");
                }
            }

            // Block summary index: kept only for layers that seal and score with it (slot % L).
            // Layers below `summary_first_layer` are scored externally (--basinkv-qsa trunk) and never read it.
            const int32_t layer_idx = static_cast<int32_t>(slot % static_cast<size_t>(L));
            if (cfg.layer_has_summary(layer_idx)) {
                if (cfg.index_mode == BasinIndexMode::kSphereInt4) {
                    bck(cudaMalloc(&st.sphere_packed, static_cast<size_t>(Hk) * M * (D / 2)), "sphere_packed");
                    bck(cudaMalloc(&st.sphere_scale,  static_cast<size_t>(Hk) * M * sizeof(float)), "sphere_scale");
                    bck(cudaMalloc(&st.sphere_radii,  static_cast<size_t>(Hk) * M * 2 * sizeof(half)), "sphere_radii");
                } else {
                    bck(cudaMalloc(&st.idx_k_min,  static_cast<size_t>(Hk) * M * D), "idx_k_min");
                    bck(cudaMalloc(&st.idx_k_max,  static_cast<size_t>(Hk) * M * D), "idx_k_max");
                    bck(cudaMalloc(&st.idx_smin,   static_cast<size_t>(Hk) * M * sizeof(float)), "idx_smin");
                    bck(cudaMalloc(&st.idx_smax,   static_cast<size_t>(Hk) * M * sizeof(float)), "idx_smax");
                    bck(cudaMalloc(&st.tail_k_min, static_cast<size_t>(Hk) * D * sizeof(float)), "tail_k_min");
                    bck(cudaMalloc(&st.tail_k_max, static_cast<size_t>(Hk) * D * sizeof(float)), "tail_k_max");
                }
            }

            bck(cudaMalloc(&st.d_seq_len, sizeof(int32_t)), "d_seq_len");
            bck(cudaMalloc(&st.d_step,    sizeof(int64_t)), "d_step");
            bck(cudaMalloc(&st.d_eff_pos, sizeof(long long)), "d_eff_pos");

            bck(cudaMalloc(&st.gpu_to_cpu,         static_cast<size_t>(Hk) * W * sizeof(int32_t)), "gpu_to_cpu");
            bck(cudaMalloc(&st.cpu_to_gpu,         static_cast<size_t>(Hk) * M * sizeof(int32_t)), "cpu_to_gpu");
            bck(cudaMalloc(&st.last_selected_step, static_cast<size_t>(Hk) * W * sizeof(int64_t)), "last_selected_step");
            bck(cudaMalloc(&st.src_cpu_blocks,     static_cast<size_t>(Hk) * static_cast<size_t>(plan_cap) * sizeof(int32_t)), "src_cpu_blocks");
            bck(cudaMalloc(&st.dst_gpu_slots,      static_cast<size_t>(Hk) * static_cast<size_t>(plan_cap) * sizeof(int32_t)), "dst_gpu_slots");
            bck(cudaMalloc(&st.admit_valid,        static_cast<size_t>(Hk) * static_cast<size_t>(plan_cap) * sizeof(uint8_t)), "admit_valid");
            bck(cudaMalloc(&st.admitted_counter,   sizeof(uint64_t)), "admitted_counter");
            bck(cudaMalloc(&st.q_staging,          static_cast<size_t>(Hq) * D * sizeof(float)), "q_staging");
            if (cfg.external_scores) {
                bck(cudaMalloc(&st.ext_scores, static_cast<size_t>(Hk) * M * sizeof(float)), "ext_scores");
            }

            bck(cudaEventCreateWithFlags(&st.q_ready_event, cudaEventDisableTiming), "q_ready_event");
            bck(cudaEventCreateWithFlags(&st.ready_event,   cudaEventDisableTiming), "ready_event");
        }

        if (!impl_->use_uva) {
            impl_->stage_cap_blks = std::max<int32_t>(Hk * plan_cap, Hk * std::min<int32_t>(kPrefillTile, M));
            const size_t cap = static_cast<size_t>(impl_->stage_cap_blks);
            bck(cudaMalloc(&impl_->stage_k_dev,  cap * B * static_cast<size_t>(hd)), "stage_k_dev");
            bck(cudaMalloc(&impl_->stage_v_dev,  cap * B * static_cast<size_t>(hd)), "stage_v_dev");
            bck(cudaMalloc(&impl_->stage_sk_dev, cap * B * sizeof(float)), "stage_sk_dev");
            bck(cudaMalloc(&impl_->stage_sv_dev, cap * B * sizeof(float)), "stage_sv_dev");
            bck(cudaMalloc(&impl_->stage_h_dev,  cap * sizeof(int32_t)), "stage_h_dev");
            bck(cudaMalloc(&impl_->stage_s_dev,  cap * sizeof(int32_t)), "stage_s_dev");
        }

        impl_->initialized = true;
        reset_all(nullptr);
        bck(cudaDeviceSynchronize(), "BasinKV init sync");
    } catch (...) {
        destroy();
        throw;
    }
}

void BasinKvPool::destroy() {
    if (!impl_) return;
    if (impl_->bg_stream) (void) cudaStreamSynchronize(impl_->bg_stream);
    for (auto& st : impl_->layers) {
        if (st.hot_k) cudaFree(st.hot_k);
        if (st.hot_v) cudaFree(st.hot_v);
        if (st.hot_k_q8) cudaFree(st.hot_k_q8);
        if (st.hot_v_q8) cudaFree(st.hot_v_q8);
        if (st.hot_k_scale) cudaFree(st.hot_k_scale);
        if (st.hot_v_scale) cudaFree(st.hot_v_scale);
        if (st.host_k_i8) cudaFreeHost(st.host_k_i8);
        if (st.host_v_i8) cudaFreeHost(st.host_v_i8);
        if (st.host_k_scale) cudaFreeHost(st.host_k_scale);
        if (st.host_v_scale) cudaFreeHost(st.host_v_scale);
        if (st.idx_k_min) cudaFree(st.idx_k_min);
        if (st.idx_k_max) cudaFree(st.idx_k_max);
        if (st.idx_smin) cudaFree(st.idx_smin);
        if (st.idx_smax) cudaFree(st.idx_smax);
        if (st.tail_k_min) cudaFree(st.tail_k_min);
        if (st.tail_k_max) cudaFree(st.tail_k_max);
        if (st.sphere_packed) cudaFree(st.sphere_packed);
        if (st.sphere_scale) cudaFree(st.sphere_scale);
        if (st.sphere_radii) cudaFree(st.sphere_radii);
        if (st.d_seq_len) cudaFree(st.d_seq_len);
        if (st.d_step) cudaFree(st.d_step);
        if (st.d_eff_pos) cudaFree(st.d_eff_pos);
        if (st.gpu_to_cpu) cudaFree(st.gpu_to_cpu);
        if (st.cpu_to_gpu) cudaFree(st.cpu_to_gpu);
        if (st.last_selected_step) cudaFree(st.last_selected_step);
        if (st.src_cpu_blocks) cudaFree(st.src_cpu_blocks);
        if (st.dst_gpu_slots) cudaFree(st.dst_gpu_slots);
        if (st.admit_valid) cudaFree(st.admit_valid);
        if (st.admitted_counter) cudaFree(st.admitted_counter);
        if (st.q_staging) cudaFree(st.q_staging);
        if (st.ext_scores) cudaFree(st.ext_scores);
        if (st.d_block_table) cudaFree(st.d_block_table);
        if (st.d_flush_dst_phys) cudaFree(st.d_flush_dst_phys);
        st.h_block_table.clear();
        if (st.q_ready_event) cudaEventDestroy(st.q_ready_event);
        if (st.ready_event) cudaEventDestroy(st.ready_event);
    }
    impl_->layers.clear();
    impl_->prefix_snapshots.clear();
    impl_->next_prefix_id = 0;
    impl_->prefix_lru_clock = 0;
    if (impl_->d_free_stack) { cudaFree(impl_->d_free_stack); impl_->d_free_stack = nullptr; }
    if (impl_->d_free_top) { cudaFree(impl_->d_free_top); impl_->d_free_top = nullptr; }
    if (impl_->d_refcount) { cudaFree(impl_->d_refcount); impl_->d_refcount = nullptr; }
    if (impl_->d_pool_oom) { cudaFree(impl_->d_pool_oom); impl_->d_pool_oom = nullptr; }
    impl_->h_free_stack.clear();
    impl_->h_refcount.clear();
    impl_->h_free_top = 0;
    impl_->h_pool_oom = 0;
    impl_->pool_gpu_dirty = false;
    impl_->approx_free_blocks = 0;
    if (impl_->pool_host_k_i8) { cudaFreeHost(impl_->pool_host_k_i8); impl_->pool_host_k_i8 = nullptr; }
    if (impl_->pool_host_v_i8) { cudaFreeHost(impl_->pool_host_v_i8); impl_->pool_host_v_i8 = nullptr; }
    if (impl_->pool_host_k_scale) { cudaFreeHost(impl_->pool_host_k_scale); impl_->pool_host_k_scale = nullptr; }
    if (impl_->pool_host_v_scale) { cudaFreeHost(impl_->pool_host_v_scale); impl_->pool_host_v_scale = nullptr; }
    impl_->pool_dev_k_i8 = impl_->pool_dev_v_i8 = nullptr;
    impl_->pool_dev_sk = impl_->pool_dev_sv = nullptr;
    if (impl_->stage_k_dev) { cudaFree(impl_->stage_k_dev); impl_->stage_k_dev = nullptr; }
    if (impl_->stage_v_dev) { cudaFree(impl_->stage_v_dev); impl_->stage_v_dev = nullptr; }
    if (impl_->stage_sk_dev) { cudaFree(impl_->stage_sk_dev); impl_->stage_sk_dev = nullptr; }
    if (impl_->stage_sv_dev) { cudaFree(impl_->stage_sv_dev); impl_->stage_sv_dev = nullptr; }
    if (impl_->stage_h_dev) { cudaFree(impl_->stage_h_dev); impl_->stage_h_dev = nullptr; }
    if (impl_->stage_s_dev) { cudaFree(impl_->stage_s_dev); impl_->stage_s_dev = nullptr; }
    if (impl_->shared_scores) { cudaFree(impl_->shared_scores); impl_->shared_scores = nullptr; }
    if (impl_->d_wht_signs) { cudaFree(impl_->d_wht_signs); impl_->d_wht_signs = nullptr; }
    impl_->h_wht_signs.clear();
    if (impl_->capture_join_event) { cudaEventDestroy(impl_->capture_join_event); impl_->capture_join_event = nullptr; }
    if (impl_->bg_stream) { cudaStreamDestroy(impl_->bg_stream); impl_->bg_stream = nullptr; }
    impl_->bg_capture_stream.store(Impl::kNoCapture, std::memory_order_release);
    impl_->initialized = false;
    impl_->use_uva = false;
    impl_->is_paged = false;
    impl_->pool_cap = 0;
}

bool BasinKvPool::is_initialized() const noexcept { return impl_ && impl_->initialized; }
bool BasinKvPool::is_using_uva() const noexcept { return impl_ && impl_->use_uva; }
bool BasinKvPool::is_paged() const noexcept { return impl_ && impl_->is_paged; }
int32_t BasinKvPool::pool_capacity_blocks() const noexcept { return (impl_ && impl_->is_paged) ? impl_->pool_cap : 0; }
int32_t BasinKvPool::pool_free_blocks(void* main_stream) {
    if (!impl_ || !impl_->initialized || !impl_->is_paged) return 0;
    ScopedDevice dev(impl_->cfg.device_id);
    impl_->sync_pool_if_dirty(to_stream(main_stream), /*throw_on_oom=*/false);
    return impl_->h_free_top;
}

void BasinKvPool::ensure_decode_headroom(const int32_t* seqs, int32_t n_seqs, int32_t tokens_per_seq,
                                         void* main_stream, bool allow_sync) {
    if (!impl_ || !impl_->initialized || !impl_->is_paged) return;
    if (n_seqs <= 0) return;
    (void) seqs;
    const int32_t B = impl_->cfg.block_size;
    const int32_t L = impl_->cfg.n_layers;
    const int32_t boundary_crossings = (std::max<int32_t>(1, tokens_per_seq) + B - 1) / B;
    const int32_t need = n_seqs * L * boundary_crossings;

    if (!allow_sync) {
        if (!impl_->pool_gpu_dirty) {
            bool evicted = false;
            while (impl_->h_free_top < need) {
                if (!impl_->evict_lru_prefix_cow_synced()) break;
                evicted = true;
            }
            if (evicted) {
                ScopedDevice dev(impl_->cfg.device_id);
                impl_->upload_pool_meta(to_stream(main_stream));
            }
            impl_->approx_free_blocks = impl_->h_free_top;
        }
        return;
    }

    if (impl_->approx_free_blocks >= need && impl_->h_pool_oom == 0) {
        return;
    }

    ScopedDevice dev(impl_->cfg.device_id);
    const cudaStream_t ms = to_stream(main_stream);
    impl_->sync_pool_if_dirty(ms, /*throw_on_oom=*/true);
    bool evicted = false;
    while (impl_->h_free_top < need) {
        if (!impl_->evict_lru_prefix_cow_synced()) {
            if (evicted) impl_->upload_pool_meta(ms);
            throw BasinKvPoolExhausted(
                "BasinKV paged cold pool exhausted before decode: need " + std::to_string(need) +
                " blocks for " + std::to_string(n_seqs) + " active seq(s), free=" +
                std::to_string(impl_->h_free_top) + ", cap=" + std::to_string(impl_->pool_cap));
        }
        evicted = true;
    }
    if (evicted) impl_->upload_pool_meta(ms);
    impl_->approx_free_blocks = impl_->h_free_top;
}

void BasinKvPool::check_pool_oom(void* main_stream) {
    if (!impl_ || !impl_->initialized || !impl_->is_paged) return;
    ScopedDevice dev(impl_->cfg.device_id);
    impl_->sync_pool_if_dirty(to_stream(main_stream), /*throw_on_oom=*/true);
}
const BasinKvConfig& BasinKvPool::config() const noexcept { return impl_->cfg; }
BasinKvFootprint BasinKvPool::footprint() const noexcept { return basinkv_estimate_footprint(impl_->cfg); }

BasinHotQuant BasinKvPool::hot_quant() const noexcept {
    return impl_ ? impl_->cfg.hot_quant : BasinHotQuant::kF16;
}

uint16_t* BasinKvPool::hot_k_seq(int32_t seq, int32_t layer) const noexcept {
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) + static_cast<size_t>(layer);
    return reinterpret_cast<uint16_t*>(impl_->layers[idx].hot_k);
}
uint16_t* BasinKvPool::hot_k(int32_t layer) const noexcept { return hot_k_seq(0, layer); }

uint16_t* BasinKvPool::hot_v_seq(int32_t seq, int32_t layer) const noexcept {
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) + static_cast<size_t>(layer);
    return reinterpret_cast<uint16_t*>(impl_->layers[idx].hot_v);
}
uint16_t* BasinKvPool::hot_v(int32_t layer) const noexcept { return hot_v_seq(0, layer); }

int8_t* BasinKvPool::hot_k_q8_seq(int32_t seq, int32_t layer) const noexcept {
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) + static_cast<size_t>(layer);
    return impl_->layers[idx].hot_k_q8;
}
int8_t* BasinKvPool::hot_k_q8(int32_t layer) const noexcept { return hot_k_q8_seq(0, layer); }

int8_t* BasinKvPool::hot_v_q8_seq(int32_t seq, int32_t layer) const noexcept {
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) + static_cast<size_t>(layer);
    return impl_->layers[idx].hot_v_q8;
}
int8_t* BasinKvPool::hot_v_q8(int32_t layer) const noexcept { return hot_v_q8_seq(0, layer); }

uint16_t* BasinKvPool::hot_k_scale_seq(int32_t seq, int32_t layer) const noexcept {
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) + static_cast<size_t>(layer);
    return reinterpret_cast<uint16_t*>(impl_->layers[idx].hot_k_scale);
}
uint16_t* BasinKvPool::hot_k_scale(int32_t layer) const noexcept { return hot_k_scale_seq(0, layer); }

uint16_t* BasinKvPool::hot_v_scale_seq(int32_t seq, int32_t layer) const noexcept {
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) + static_cast<size_t>(layer);
    return reinterpret_cast<uint16_t*>(impl_->layers[idx].hot_v_scale);
}
uint16_t* BasinKvPool::hot_v_scale(int32_t layer) const noexcept { return hot_v_scale_seq(0, layer); }

const long long* BasinKvPool::d_eff_pos_seq(int32_t seq, int32_t layer) const noexcept {
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) + static_cast<size_t>(layer);
    return impl_->layers[idx].d_eff_pos;
}
const long long* BasinKvPool::d_eff_pos(int32_t layer) const noexcept { return d_eff_pos_seq(0, layer); }

float* BasinKvPool::external_scores_buffer_seq(int32_t seq, int32_t layer) const noexcept {
    if (!impl_ || !impl_->initialized || seq < 0 || seq >= impl_->cfg.n_seqs ||
        layer < 0 || layer >= impl_->cfg.n_layers)
        return nullptr;
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) +
                       static_cast<size_t>(layer);
    return impl_->layers[idx].ext_scores;
}
float* BasinKvPool::external_scores_buffer(int32_t layer) const noexcept {
    return external_scores_buffer_seq(0, layer);
}

int64_t BasinKvPool::effective_pos(int64_t pos) const noexcept {
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t B = impl_->cfg.block_size;
    const int64_t res = static_cast<int64_t>(W) * B;
    return (pos < res) ? pos : (static_cast<int64_t>(W - 1) * B + (pos % B));
}

int32_t BasinKvPool::seq_len_seq(int32_t seq, int32_t layer) const noexcept {
    const size_t idx = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers) + static_cast<size_t>(layer);
    return impl_->layers[idx].seq_len;
}
int32_t BasinKvPool::seq_len(int32_t layer) const noexcept { return seq_len_seq(0, layer); }

int32_t BasinKvPool::resident_tokens() const noexcept { return impl_->cfg.resident_tokens(); }

void BasinKvPool::wait_layer_ready_seq(int32_t seq, int32_t layer, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    if (!st.lookahead_pending) return;
    ScopedDevice dev(impl_->cfg.device_id);
    bck(cudaStreamWaitEvent(to_stream(main_stream), st.ready_event, 0), "wait_layer_ready");
    st.lookahead_pending = false;
}
void BasinKvPool::wait_layer_ready(int32_t layer, void* main_stream) { wait_layer_ready_seq(0, layer, main_stream); }

void BasinKvPool::join_all_pending(void* main_stream) {
    if (!impl_->initialized) return;
    ScopedDevice dev(impl_->cfg.device_id);
    const cudaStream_t ms = to_stream(main_stream);
    for (auto& st : impl_->layers) {
        if (st.lookahead_pending) {
            bck(cudaStreamWaitEvent(ms, st.ready_event, 0), "join_all_pending");
            st.lookahead_pending = false;
        }
    }
}

void BasinKvPool::join_bg_in_capture(void* main_stream) {
    if (!impl_->initialized) return;
    const uintptr_t cur = impl_->bg_capture_stream.load(std::memory_order_acquire);
    if (cur == Impl::kNoCapture) return;
    ScopedDevice dev(impl_->cfg.device_id);
    bck(cudaEventRecord(impl_->capture_join_event, impl_->bg_stream), "join_bg_in_capture record");
    bck(cudaStreamWaitEvent(to_stream(main_stream), impl_->capture_join_event, 0), "join_bg_in_capture wait");
    impl_->bg_capture_stream.store(Impl::kNoCapture, std::memory_order_release);
}

void BasinKvPool::mark_device_state_dirty() noexcept {
    if (!impl_) return;
    for (auto& st : impl_->layers) {
        st.device_state_dirty = true;
        if (impl_->is_paged) st.bt_gpu_dirty = true;
    }
    if (impl_->is_paged) {
        impl_->pool_gpu_dirty = true;
        const int32_t dec = impl_->cfg.n_seqs * impl_->cfg.n_layers;
        impl_->approx_free_blocks = std::max<int32_t>(0, impl_->approx_free_blocks - dec);
    }
}

void BasinKvPool::mark_seq_dirty(int32_t seq) noexcept {
    if (!impl_ || !impl_->initialized) return;
    if (seq < 0 || seq >= impl_->cfg.n_seqs) return;
    const size_t base = static_cast<size_t>(seq) * static_cast<size_t>(impl_->cfg.n_layers);
    for (int32_t l = 0; l < impl_->cfg.n_layers; ++l) {
        LayerState& st = impl_->layers[base + static_cast<size_t>(l)];
        st.device_state_dirty = true;
        if (impl_->is_paged) st.bt_gpu_dirty = true;
    }
    if (impl_->is_paged) {
        impl_->pool_gpu_dirty = true;
        impl_->approx_free_blocks = std::max<int32_t>(0, impl_->approx_free_blocks - impl_->cfg.n_layers);
    }
}

void BasinKvPool::sync_host_state(void* main_stream) {
    if (!impl_->initialized) return;
    ScopedDevice dev(impl_->cfg.device_id);
    impl_->sync_all_if_dirty(to_stream(main_stream));
}

void BasinKvPool::sync_background() {
    if (!impl_->initialized || !impl_->bg_stream) return;
    ScopedDevice dev(impl_->cfg.device_id);
    bck(cudaStreamSynchronize(impl_->bg_stream), "sync_background");
    for (auto& st : impl_->layers) st.lookahead_pending = false;
}

void BasinKvPool::reset_layer_seq(int32_t seq, int32_t layer, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready_seq(seq, layer, main_stream);
    LayerState& st = impl_->layers[static_cast<size_t>(slot)];

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t B = impl_->cfg.block_size;
    const int32_t D = impl_->cfg.head_dim;

    if (impl_->is_paged) {
        (void) impl_->release_block_table_range(st, 0, M, ms, /*upload_now=*/true);
    }

    const int64_t g2c_n = static_cast<int64_t>(H) * W;
    const int64_t c2g_n = static_cast<int64_t>(H) * M;
    fill_i32_kernel<<<static_cast<unsigned>((g2c_n + 255) / 256), 256, 0, ms>>>(st.gpu_to_cpu, g2c_n, -1);
    fill_i32_kernel<<<static_cast<unsigned>((c2g_n + 255) / 256), 256, 0, ms>>>(st.cpu_to_gpu, c2g_n, -1);
    bck(cudaMemsetAsync(st.last_selected_step, 0, static_cast<size_t>(g2c_n) * sizeof(int64_t), ms), "reset lrs");
    bck(cudaMemsetAsync(st.admitted_counter, 0, sizeof(uint64_t), ms), "reset admitted");
    if (st.tail_k_min) {
        bck(cudaMemsetAsync(st.tail_k_min, 0, static_cast<size_t>(H) * D * sizeof(float), ms), "reset tail_min");
        bck(cudaMemsetAsync(st.tail_k_max, 0, static_cast<size_t>(H) * D * sizeof(float), ms), "reset tail_max");
    }
    if (impl_->cfg.hot_is_q8()) {
        const size_t q8_bytes = static_cast<size_t>(W) * B * H * D;
        const size_t sc_bytes = static_cast<size_t>(W) * B * H * (D / 32) * sizeof(half);
        bck(cudaMemsetAsync(st.hot_k_q8, 0, q8_bytes, ms), "reset hot_k_q8");
        bck(cudaMemsetAsync(st.hot_v_q8, 0, q8_bytes, ms), "reset hot_v_q8");
        bck(cudaMemsetAsync(st.hot_k_scale, 0, sc_bytes, ms), "reset hot_k_scale");
        bck(cudaMemsetAsync(st.hot_v_scale, 0, sc_bytes, ms), "reset hot_v_scale");
    } else {
        bck(cudaMemsetAsync(st.hot_k, 0, static_cast<size_t>(W) * B * H * D * sizeof(half), ms), "reset hot_k");
        bck(cudaMemsetAsync(st.hot_v, 0, static_cast<size_t>(W) * B * H * D * sizeof(half), ms), "reset hot_v");
    }
    set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, 0, st.d_step, 0, st.d_eff_pos, 0);
    bck(cudaGetLastError(), "reset_layer kernels");

    st.seq_len = 0;
    st.flushed_blks = 0;
    st.host_valid_rows = 0;
    st.step = 0;
    st.lookahead_pending = false;
    st.device_state_dirty = false;
}
void BasinKvPool::reset_layer(int32_t layer, void* main_stream) { reset_layer_seq(0, layer, main_stream); }

void BasinKvPool::reset_seq(int32_t seq, void* main_stream) {
    impl_->validate_seq(seq);
    for (int32_t l = 0; l < impl_->cfg.n_layers; ++l) reset_layer_seq(seq, l, main_stream);
}

void BasinKvPool::reset_all(void* main_stream) {
    if (!impl_->initialized) return;
    for (int32_t s = 0; s < impl_->cfg.n_seqs; ++s) reset_seq(s, main_stream);
}

void BasinKvPool::truncate_layer_seq(int32_t seq, int32_t layer, int32_t new_seq_len, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready_seq(seq, layer, main_stream);
    impl_->sync_layer_if_dirty(slot, ms);
    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    impl_->ensure_completed_tail_flushed(st, ms);

    if (new_seq_len <= 0) {
        reset_layer_seq(seq, layer, main_stream);
        return;
    }
    if (new_seq_len >= st.seq_len) return;

    const int32_t B = impl_->cfg.block_size;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t row_elems = H * D;
    const int32_t new_full_blks = new_seq_len / B;
    const int32_t new_open      = new_seq_len % B;
    const int32_t old_full_blks = st.flushed_blks;

    // Fast path A: lossless short-context rollback (`st.seq_len <= W * B`).
    // All rows `[0 .. new_seq_len)` already reside untouched in exact FP16 in `hot_k/hot_v` -- never
    // overwrite them from quantized host KV, preserving 100% bit-identicality with dense FP16!
    const bool is_q8_hot = impl_->cfg.hot_is_q8();
    if (st.seq_len <= W * B) {
        if (new_open > 0) {
            const int32_t rem = B - new_open;
            const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
            if (is_q8_hot) {
                zero_q8_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                    static_cast<int64_t>(new_full_blks) * B + new_open, rem, row_elems);
            } else {
                zero_f16_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.hot_v, static_cast<int64_t>(new_full_blks) * B + new_open, rem, row_elems);
            }
            bck(cudaGetLastError(), "truncate(short) zero tail");
        }
        const int32_t n_blks = (new_seq_len + B - 1) / B;
        std::vector<int32_t> g2c(static_cast<size_t>(H) * W, -1);
        std::vector<int32_t> c2g(static_cast<size_t>(H) * M, -1);
        std::vector<int64_t> lrs(static_cast<size_t>(H) * W, st.step);
        for (int32_t h = 0; h < H; ++h) {
            for (int32_t b = 0; b < n_blks; ++b) {
                g2c[static_cast<size_t>(h) * W + b] = b;
                c2g[static_cast<size_t>(h) * M + b] = b;
            }
        }
        bck(cudaMemcpyAsync(st.gpu_to_cpu, g2c.data(), g2c.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "trunc short g2c");
        bck(cudaMemcpyAsync(st.cpu_to_gpu, c2g.data(), c2g.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "trunc short c2g");
        bck(cudaMemcpyAsync(st.last_selected_step, lrs.data(), lrs.size() * sizeof(int64_t), cudaMemcpyHostToDevice, ms), "trunc short lrs");
        if (st.tail_k_min != nullptr) {
            const int32_t last_blk = (new_seq_len - 1) / B;
            const int32_t valid_in_last = new_open > 0 ? new_open : B;
            const int64_t tot = static_cast<int64_t>(H) * D;
            if (is_q8_hot) {
                recompute_tail_extrema_q8_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max, H, B, D, last_blk, valid_in_last);
            } else {
                recompute_tail_extrema_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.tail_k_min, st.tail_k_max, H, B, D, last_blk, valid_in_last);
            }
            bck(cudaGetLastError(), "truncate(short) tail extrema");
        }
        st.seq_len = new_seq_len;
        st.flushed_blks = new_full_blks;
        if (impl_->is_paged) {
            (void) impl_->release_block_table_range(st, new_full_blks, M, ms, /*upload_now=*/true);
            st.host_valid_rows = new_full_blks * B;
        } else {
            st.host_valid_rows = std::max(new_full_blks * B, std::min(st.host_valid_rows, new_seq_len));
        }
        set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, st.seq_len, st.d_step, st.step,
                                            st.d_eff_pos, static_cast<long long>(new_seq_len - 1));
        bck(cudaGetLastError(), "truncate(short) scalars");
        return;
    }

    // Fast path B: long-context intra-tail rollback (same open block, e.g. speculative decode rejection).
    // Sink, sparse, and local ring slots + page tables are already 100% valid -- zero host sync or reseed needed!
    if (new_seq_len > W * B && new_full_blks == old_full_blks && new_open > 0) {
        const int32_t tslot = impl_->cfg.tail_slot();
        const int32_t rem = B - new_open;
        const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
        if (is_q8_hot) {
            zero_q8_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                static_cast<int64_t>(tslot) * B + new_open, rem, row_elems);
        } else {
            zero_f16_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                st.hot_k, st.hot_v, static_cast<int64_t>(tslot) * B + new_open, rem, row_elems);
        }
        if (st.tail_k_min != nullptr) {
            const int64_t tot = static_cast<int64_t>(H) * D;
            if (is_q8_hot) {
                recompute_tail_extrema_q8_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max, H, B, D, tslot, new_open);
            } else {
                recompute_tail_extrema_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.tail_k_min, st.tail_k_max, H, B, D, tslot, new_open);
            }
        }
        st.seq_len = new_seq_len;
        if (impl_->is_paged) {
            (void) impl_->release_block_table_range(st, new_full_blks, M, ms, /*upload_now=*/true);
            st.host_valid_rows = new_full_blks * B;
        } else {
            st.host_valid_rows = std::max(new_full_blks * B, std::min(st.host_valid_rows, new_seq_len));
        }
        const long long eff = static_cast<long long>(W - 1) * B + (new_open - 1);
        set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, st.seq_len, st.d_step, st.step, st.d_eff_pos, eff);
        bck(cudaGetLastError(), "truncate(intra-tail)");
        return;
    }

    // Where do the `new_open` rows of block `new_full_blks` live right now?
    // Case A: `new_full_blks < old_full_blks` => block `new_full_blks` is ALREADY flushed in host KV!
    //         Decompress it via materialize into hot_k/hot_v[target_tail_slot], then re-seed!
    // Case B: `new_full_blks == old_full_blks` => block `new_full_blks` is still the current unsealed open tail!
    int32_t tail_from_slot = -1;
    if (new_open > 0) {
        if (new_full_blks == old_full_blks) {
            tail_from_slot = (st.seq_len <= W * B) ? new_full_blks : impl_->cfg.tail_slot();
        } else {
            const int32_t dst_slot = (new_seq_len <= W * B) ? new_full_blks : impl_->cfg.tail_slot();
            if (is_q8_hot) {
                impl_->materialize_from_host_to_hot_q8(st, new_full_blks * B, new_open,
                                                       static_cast<int64_t>(dst_slot) * B, ms);
            } else {
                const int64_t dst_off = static_cast<int64_t>(dst_slot) * B * row_elems;
                materialize_range_seq_f16(seq, layer, new_full_blks * B, new_open,
                                          reinterpret_cast<uint16_t*>(st.hot_k + dst_off),
                                          reinterpret_cast<uint16_t*>(st.hot_v + dst_off), main_stream);
            }
            tail_from_slot = dst_slot;
        }
    }
    if (impl_->is_paged) {
        // Ensure materialize_range_seq_f16 has finished reading block_table[new_full_blks] before releasing it.
        (void) impl_->release_block_table_range(st, new_full_blks, M, ms, /*upload_now=*/true);
    }
    impl_->rebuild_hot_slab_for_len(slot, new_seq_len, /*preserve_sparse=*/true, tail_from_slot, ms);
    if (impl_->is_paged) {
        st.host_valid_rows = new_full_blks * B;
    }
}
void BasinKvPool::truncate_layer(int32_t layer, int32_t new_seq_len, void* main_stream) {
    truncate_layer_seq(0, layer, new_seq_len, main_stream);
}

void BasinKvPool::truncate_seq(int32_t seq, int32_t new_seq_len, void* main_stream) {
    impl_->validate_seq(seq);
    for (int32_t l = 0; l < impl_->cfg.n_layers; ++l) truncate_layer_seq(seq, l, new_seq_len, main_stream);
}

void BasinKvPool::truncate_all(int32_t new_seq_len, void* main_stream) {
    if (!impl_->initialized) return;
    ScopedDevice dev(impl_->cfg.device_id);
    impl_->sync_all_if_dirty(to_stream(main_stream));
    for (int32_t s = 0; s < impl_->cfg.n_seqs; ++s) truncate_seq(s, new_seq_len, main_stream);
}

void BasinKvPool::copy_seq(int32_t src_seq, int32_t dst_seq, void* main_stream) {
    impl_->validate_seq(src_seq);
    impl_->validate_seq(dst_seq);
    if (src_seq == dst_seq) return;

    ScopedDevice dev(impl_->cfg.device_id);
    const cudaStream_t ms = to_stream(main_stream);
    const int32_t pair[2] = {src_seq, dst_seq};
    impl_->sync_seqs_if_dirty(pair, 2, ms);

    const int32_t L  = impl_->cfg.n_layers;
    const int32_t Hk = impl_->cfg.n_head_kv;
    const int32_t D  = impl_->cfg.head_dim;
    const int32_t B  = impl_->cfg.block_size;
    const int32_t W  = impl_->cfg.resident_blocks();
    const int32_t M  = impl_->cfg.max_blocks();
    const size_t  hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
    const size_t  blk_kv_bytes = static_cast<size_t>(B) * hd;
    const size_t  blk_sc_elems = static_cast<size_t>(B);

    for (int32_t layer = 0; layer < L; ++layer) {
        wait_layer_ready_seq(src_seq, layer, main_stream);
        wait_layer_ready_seq(dst_seq, layer, main_stream);
        const int32_t src_slot = impl_->slot_index(src_seq, layer);
        const int32_t dst_slot = impl_->slot_index(dst_seq, layer);

        LayerState& src = impl_->layers[static_cast<size_t>(src_slot)];
        LayerState& dst = impl_->layers[static_cast<size_t>(dst_slot)];
        if (src.seq_len <= 0) {
            reset_layer_seq(dst_seq, layer, main_stream);
            continue;
        }

        const int32_t used_blks = (src.seq_len + B - 1) / B;
        const int32_t hot_blks  = std::min(W, used_blks);
        if (impl_->cfg.hot_is_q8()) {
            const size_t hot_q8_bytes = static_cast<size_t>(hot_blks) * static_cast<size_t>(B) *
                                        static_cast<size_t>(Hk) * static_cast<size_t>(D);
            const size_t hot_sc_bytes = static_cast<size_t>(hot_blks) * static_cast<size_t>(B) *
                                        static_cast<size_t>(Hk) * static_cast<size_t>(D / 32) * sizeof(half);
            bck(cudaMemcpyAsync(dst.hot_k_q8, src.hot_k_q8, hot_q8_bytes, cudaMemcpyDeviceToDevice, ms), "copy_seq hot_k_q8");
            bck(cudaMemcpyAsync(dst.hot_v_q8, src.hot_v_q8, hot_q8_bytes, cudaMemcpyDeviceToDevice, ms), "copy_seq hot_v_q8");
            bck(cudaMemcpyAsync(dst.hot_k_scale, src.hot_k_scale, hot_sc_bytes, cudaMemcpyDeviceToDevice, ms), "copy_seq hot_k_scale");
            bck(cudaMemcpyAsync(dst.hot_v_scale, src.hot_v_scale, hot_sc_bytes, cudaMemcpyDeviceToDevice, ms), "copy_seq hot_v_scale");
        } else {
            const size_t hot_bytes = static_cast<size_t>(hot_blks) * static_cast<size_t>(B) *
                                     static_cast<size_t>(Hk) * static_cast<size_t>(D) * sizeof(half);
            bck(cudaMemcpyAsync(dst.hot_k, src.hot_k, hot_bytes, cudaMemcpyDeviceToDevice, ms), "copy_seq hot_k");
            bck(cudaMemcpyAsync(dst.hot_v, src.hot_v, hot_bytes, cudaMemcpyDeviceToDevice, ms), "copy_seq hot_v");
        }

        const int32_t host_blks = std::max(src.flushed_blks, (src.host_valid_rows + B - 1) / B);
        if (impl_->is_paged) {
            // O(M) CoW share: release dst's old physical blocks, then shallow-copy block_table & incref.
            impl_->sync_pool_if_dirty(ms, /*throw_on_oom=*/true);
            (void) impl_->release_block_table_range(dst, 0, M, ms, /*upload_now=*/false);
            for (int32_t b = 0; b < host_blks && b < M; ++b) {
                const int32_t phys = src.h_block_table[static_cast<size_t>(b)];
                dst.h_block_table[static_cast<size_t>(b)] = phys;
                if (phys >= 0) impl_->incref_phys_block_synced(phys);
            }
            impl_->upload_block_table(dst, ms);
        } else if (host_blks > 0) {
            const size_t hb = static_cast<size_t>(host_blks);
            if (impl_->use_uva) {
                for (int32_t h = 0; h < Hk; ++h) {
                    const size_t kv_off = static_cast<size_t>(h) * static_cast<size_t>(M) * blk_kv_bytes;
                    const size_t sc_off = static_cast<size_t>(h) * static_cast<size_t>(M) * blk_sc_elems;
                    bck(cudaMemcpyAsync(dst.dev_host_k_i8 + kv_off, src.dev_host_k_i8 + kv_off,
                                        hb * blk_kv_bytes, cudaMemcpyDefault, ms), "copy_seq host_k");
                    bck(cudaMemcpyAsync(dst.dev_host_v_i8 + kv_off, src.dev_host_v_i8 + kv_off,
                                        hb * blk_kv_bytes, cudaMemcpyDefault, ms), "copy_seq host_v");
                    bck(cudaMemcpyAsync(dst.dev_host_sk + sc_off, src.dev_host_sk + sc_off,
                                        hb * blk_sc_elems * sizeof(float), cudaMemcpyDefault, ms), "copy_seq host_sk");
                    bck(cudaMemcpyAsync(dst.dev_host_sv + sc_off, src.dev_host_sv + sc_off,
                                        hb * blk_sc_elems * sizeof(float), cudaMemcpyDefault, ms), "copy_seq host_sv");
                }
            } else {
                bck(cudaStreamSynchronize(ms), "copy_seq non-uva sync");
                for (int32_t h = 0; h < Hk; ++h) {
                    const size_t kv_off = static_cast<size_t>(h) * static_cast<size_t>(M) * blk_kv_bytes;
                    const size_t sc_off = static_cast<size_t>(h) * static_cast<size_t>(M) * blk_sc_elems;
                    std::memcpy(dst.host_k_i8 + kv_off, src.host_k_i8 + kv_off, hb * blk_kv_bytes);
                    std::memcpy(dst.host_v_i8 + kv_off, src.host_v_i8 + kv_off, hb * blk_kv_bytes);
                    std::memcpy(dst.host_k_scale + sc_off, src.host_k_scale + sc_off, hb * blk_sc_elems * sizeof(float));
                    std::memcpy(dst.host_v_scale + sc_off, src.host_v_scale + sc_off, hb * blk_sc_elems * sizeof(float));
                }
            }
        }

        if (src.flushed_blks > 0 && impl_->cfg.layer_has_summary(layer)) {
            const size_t fb = static_cast<size_t>(src.flushed_blks);
            if (impl_->cfg.index_mode == BasinIndexMode::kSphereInt4) {
                const size_t packed_d = static_cast<size_t>(D / 2);
                for (int32_t h = 0; h < Hk; ++h) {
                    const size_t hm_off = static_cast<size_t>(h) * static_cast<size_t>(M);
                    bck(cudaMemcpyAsync(dst.sphere_packed + hm_off * packed_d, src.sphere_packed + hm_off * packed_d,
                                        fb * packed_d, cudaMemcpyDeviceToDevice, ms), "copy_seq sphere_packed");
                    bck(cudaMemcpyAsync(dst.sphere_scale + hm_off, src.sphere_scale + hm_off,
                                        fb * sizeof(float), cudaMemcpyDeviceToDevice, ms), "copy_seq sphere_scale");
                    bck(cudaMemcpyAsync(dst.sphere_radii + hm_off * 2u, src.sphere_radii + hm_off * 2u,
                                        fb * 2u * sizeof(half), cudaMemcpyDeviceToDevice, ms), "copy_seq sphere_radii");
                }
            } else {
                for (int32_t h = 0; h < Hk; ++h) {
                    const size_t hm_off = static_cast<size_t>(h) * static_cast<size_t>(M);
                    bck(cudaMemcpyAsync(dst.idx_k_min + hm_off * static_cast<size_t>(D),
                                        src.idx_k_min + hm_off * static_cast<size_t>(D),
                                        fb * static_cast<size_t>(D), cudaMemcpyDeviceToDevice, ms), "copy_seq idx_k_min");
                    bck(cudaMemcpyAsync(dst.idx_k_max + hm_off * static_cast<size_t>(D),
                                        src.idx_k_max + hm_off * static_cast<size_t>(D),
                                        fb * static_cast<size_t>(D), cudaMemcpyDeviceToDevice, ms), "copy_seq idx_k_max");
                    bck(cudaMemcpyAsync(dst.idx_smin + hm_off, src.idx_smin + hm_off,
                                        fb * sizeof(float), cudaMemcpyDeviceToDevice, ms), "copy_seq idx_smin");
                    bck(cudaMemcpyAsync(dst.idx_smax + hm_off, src.idx_smax + hm_off,
                                        fb * sizeof(float), cudaMemcpyDeviceToDevice, ms), "copy_seq idx_smax");
                }
            }
        }

        if (src.tail_k_min != nullptr) {
            const size_t tail_bytes = static_cast<size_t>(Hk) * static_cast<size_t>(D) * sizeof(float);
            bck(cudaMemcpyAsync(dst.tail_k_min, src.tail_k_min, tail_bytes, cudaMemcpyDeviceToDevice, ms), "copy_seq tail_k_min");
            bck(cudaMemcpyAsync(dst.tail_k_max, src.tail_k_max, tail_bytes, cudaMemcpyDeviceToDevice, ms), "copy_seq tail_k_max");
        }

        bck(cudaMemcpyAsync(dst.gpu_to_cpu, src.gpu_to_cpu,
                            static_cast<size_t>(Hk) * static_cast<size_t>(W) * sizeof(int32_t),
                            cudaMemcpyDeviceToDevice, ms), "copy_seq g2c");
        bck(cudaMemcpyAsync(dst.cpu_to_gpu, src.cpu_to_gpu,
                            static_cast<size_t>(Hk) * static_cast<size_t>(M) * sizeof(int32_t),
                            cudaMemcpyDeviceToDevice, ms), "copy_seq c2g");
        bck(cudaMemcpyAsync(dst.last_selected_step, src.last_selected_step,
                            static_cast<size_t>(Hk) * static_cast<size_t>(W) * sizeof(int64_t),
                            cudaMemcpyDeviceToDevice, ms), "copy_seq lrs");
        bck(cudaMemcpyAsync(dst.admitted_counter, src.admitted_counter,
                            sizeof(uint64_t), cudaMemcpyDeviceToDevice, ms), "copy_seq admitted");

        const long long eff = (src.seq_len <= W * B)
            ? static_cast<long long>(src.seq_len - 1)
            : static_cast<long long>((W - 1) * B + ((src.seq_len - 1) % B));
        set_scalars_kernel<<<1, 1, 0, ms>>>(dst.d_seq_len, src.seq_len, dst.d_step, src.step, dst.d_eff_pos, eff);
        bck(cudaGetLastError(), "copy_seq set_scalars");

        dst.seq_len = src.seq_len;
        dst.flushed_blks = src.flushed_blks;
        dst.host_valid_rows = src.host_valid_rows;
        dst.step = src.step;
        dst.lookahead_pending = false;
        dst.device_state_dirty = false;
    }
    if (impl_->is_paged) impl_->upload_pool_meta(ms);
}

void BasinKvPool::append_prefill_chunk_seq_f32(int32_t seq, int32_t layer, const float* k_f32, const float* v_f32,
                                               int32_t start_pos, int32_t n_tokens, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (n_tokens <= 0) return;
    if (!k_f32 || !v_f32) throw std::invalid_argument("BasinKV: null prefill k/v pointer");
    if (start_pos < 0 || start_pos + n_tokens > impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV: prefill chunk exceeds max_seq_len");

    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready_seq(seq, layer, main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    if (start_pos < st.seq_len) {
        truncate_layer_seq(seq, layer, start_pos, main_stream);
    } else if (start_pos > st.seq_len) {
        throw std::invalid_argument("BasinKV: non-contiguous prefill chunk (start_pos > seq_len)");
    } else {
        impl_->ensure_completed_tail_flushed(st, ms);
    }

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t B = impl_->cfg.block_size;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t row_elems = H * D;
    const int32_t end_pos = start_pos + n_tokens;

    int32_t cur_pos = start_pos;
    int32_t in_off  = 0;

    // Two-phase atomic upfront lease of all cold blocks that this prefill chunk will seal (zero leak on OOM).
    if (impl_->is_paged) {
        const int32_t first_sealed_blk = start_pos / B;
        const int32_t end_sealed_blks  = end_pos / B;
        if (end_sealed_blks > first_sealed_blk) {
            impl_->sync_pool_if_dirty(ms, /*throw_on_oom=*/true);
            int32_t need = 0;
            for (int32_t b = first_sealed_blk; b < end_sealed_blks; ++b) {
                const int32_t op = st.h_block_table[static_cast<size_t>(b)];
                if (op < 0 || impl_->h_refcount[static_cast<size_t>(op)] > 1) ++need;
            }
            if (need > 0) {
                auto lease = impl_->acquire_blocks_lease(need, ms);
                size_t li = 0;
                for (int32_t b = first_sealed_blk; b < end_sealed_blks; ++b) {
                    const int32_t op = st.h_block_table[static_cast<size_t>(b)];
                    if (op < 0 || impl_->h_refcount[static_cast<size_t>(op)] > 1) {
                        st.h_block_table[static_cast<size_t>(b)] = lease.blocks[li++];
                        if (op >= 0) impl_->decref_phys_block_synced(op);
                    }
                }
                lease.committed = true;
                impl_->upload_block_table(st, ms);
                impl_->upload_pool_meta(ms);
            }
        }
    }

    const bool is_q8_hot = impl_->cfg.hot_is_q8();

    // 1) If starting mid-block (`cur_pos % B != 0`), finish (or extend) the open tail block in hot slab
    if (cur_pos % B != 0) {
        const int32_t blk = cur_pos / B;
        const int32_t off = cur_pos - blk * B;
        const int32_t take = std::min(n_tokens, B - off);
        const int32_t hslot = (blk < W) ? blk : impl_->cfg.tail_slot();
        if (is_q8_hot) {
            const int64_t tg = static_cast<int64_t>(take) * (row_elems >> 5);
            copy_to_q8_rows_kernel<float><<<static_cast<unsigned>((tg + 7) / 8), 256, 0, ms>>>(
                k_f32, v_f32, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                in_off, static_cast<int64_t>(hslot) * B + off, take, row_elems);
            bck(cudaGetLastError(), "copy_to_q8_rows(mid-block)");
        } else {
            const int64_t tot = static_cast<int64_t>(take) * row_elems;
            copy_f32_to_f16_rows_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                k_f32, v_f32, st.hot_k, st.hot_v, in_off, static_cast<int64_t>(hslot) * B + off, take, row_elems);
            bck(cudaGetLastError(), "copy_f32_to_f16_rows(mid-block)");
        }
        cur_pos += take;
        in_off  += take;
        if (cur_pos % B == 0) {
            impl_->launch_seal_hot_slot(st, hslot, blk, ms);
            st.flushed_blks = blk + 1;
            st.host_valid_rows = std::max(st.host_valid_rows, st.flushed_blks * B);
        }
    }

    // 2) Bulk-quantize & seal all complete blocks wholly inside the remaining chunk
    const int32_t rem_full_blks = (end_pos - cur_pos) / B;
    if (rem_full_blks > 0) {
        const int32_t blk0 = cur_pos / B;
        impl_->launch_seal_prefill_blocks(st, k_f32, v_f32, blk0, rem_full_blks, in_off, ms);
        if (end_pos <= W * B) {
            const int32_t copy_rows = rem_full_blks * B;
            if (is_q8_hot) {
                const int64_t tg = static_cast<int64_t>(copy_rows) * (row_elems >> 5);
                copy_to_q8_rows_kernel<float><<<static_cast<unsigned>((tg + 7) / 8), 256, 0, ms>>>(
                    k_f32, v_f32, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                    in_off, cur_pos, copy_rows, row_elems);
                bck(cudaGetLastError(), "copy_to_q8_rows(short)");
            } else {
                const int64_t tot = static_cast<int64_t>(copy_rows) * row_elems;
                copy_f32_to_f16_rows_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    k_f32, v_f32, st.hot_k, st.hot_v, in_off, cur_pos, copy_rows, row_elems);
                bck(cudaGetLastError(), "copy_f32_to_f16_rows(short)");
            }
        }
        cur_pos += rem_full_blks * B;
        in_off  += rem_full_blks * B;
        st.flushed_blks = blk0 + rem_full_blks;
        st.host_valid_rows = std::max(st.host_valid_rows, st.flushed_blks * B);
    }

    // 3) Trailing partial open block `[cur_pos .. end_pos)`
    const int32_t tail_rem = end_pos - cur_pos;
    int32_t open_slot = -1;
    if (tail_rem > 0) {
        const int32_t blk = cur_pos / B;
        open_slot = (end_pos <= W * B) ? blk : impl_->cfg.tail_slot();
        if (is_q8_hot) {
            const int64_t tg = static_cast<int64_t>(tail_rem) * (row_elems >> 5);
            copy_to_q8_rows_kernel<float><<<static_cast<unsigned>((tg + 7) / 8), 256, 0, ms>>>(
                k_f32, v_f32, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                in_off, static_cast<int64_t>(open_slot) * B, tail_rem, row_elems);
            bck(cudaGetLastError(), "copy_to_q8_rows(tail)");
        } else {
            const int64_t tot = static_cast<int64_t>(tail_rem) * row_elems;
            copy_f32_to_f16_rows_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                k_f32, v_f32, st.hot_k, st.hot_v, in_off, static_cast<int64_t>(open_slot) * B, tail_rem, row_elems);
            bck(cudaGetLastError(), "copy_f32_to_f16_rows(tail)");
        }
    }

    // 4) Maintain page tables & hot slab cleanly
    if (end_pos <= W * B) {
        const int32_t n_blks = (end_pos + B - 1) / B;
        const int32_t M = impl_->cfg.max_blocks();
        std::vector<int32_t> g2c(static_cast<size_t>(H) * W, -1);
        std::vector<int32_t> c2g(static_cast<size_t>(H) * M, -1);
        std::vector<int64_t> lrs(static_cast<size_t>(H) * W, st.step);
        for (int32_t h = 0; h < H; ++h) {
            for (int32_t b = 0; b < n_blks; ++b) {
                g2c[static_cast<size_t>(h) * W + b] = b;
                c2g[static_cast<size_t>(h) * M + b] = b;
            }
        }
        bck(cudaMemcpyAsync(st.gpu_to_cpu, g2c.data(), g2c.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "short g2c");
        bck(cudaMemcpyAsync(st.cpu_to_gpu, c2g.data(), c2g.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "short c2g");
        bck(cudaMemcpyAsync(st.last_selected_step, lrs.data(), lrs.size() * sizeof(int64_t), cudaMemcpyHostToDevice, ms), "short lrs");
        if (st.tail_k_min != nullptr) {
            const int32_t last_blk = (end_pos - 1) / B;
            const int32_t valid_in_last = (end_pos % B == 0) ? B : (end_pos % B);
            const int64_t tot = static_cast<int64_t>(H) * D;
            if (is_q8_hot) {
                recompute_tail_extrema_q8_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max, H, B, D, last_blk, valid_in_last);
            } else {
                recompute_tail_extrema_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.tail_k_min, st.tail_k_max, H, B, D, last_blk, valid_in_last);
            }
            bck(cudaGetLastError(), "recompute_tail_extrema(short)");
        }
        st.seq_len = end_pos;
        set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, st.seq_len, st.d_step, st.step,
                                            st.d_eff_pos, static_cast<long long>(end_pos - 1));
        bck(cudaGetLastError(), "set_scalars(short)");
    } else {
        // Long context (> W * B): rebuild canonical zero-hole hot slab (sink + preserved/backfilled sparse + ring + tail)
        impl_->rebuild_hot_slab_for_len(slot, end_pos, /*preserve_sparse=*/true,
                                        (tail_rem > 0) ? open_slot : -1, ms);
    }
}
void BasinKvPool::append_prefill_chunk_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                           int32_t start_pos, int32_t n_tokens, void* main_stream) {
    append_prefill_chunk_seq_f32(0, layer, k_f32, v_f32, start_pos, n_tokens, main_stream);
}

void BasinKvPool::pad_zeros_seq(int32_t seq, int32_t layer, int32_t target_len, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (target_len < 0 || target_len > impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV: pad_zeros target_len out of range");

    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready_seq(seq, layer, main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    if (st.seq_len >= target_len) return;

    const int32_t gap        = target_len - st.seq_len;
    const int32_t row_elems  = impl_->cfg.n_head_kv * impl_->cfg.head_dim;
    const int32_t chunk_cap  = std::min<int32_t>(gap, 2048);
    const size_t  zero_bytes = static_cast<size_t>(chunk_cap) * static_cast<size_t>(row_elems) * sizeof(float);

    float* zero_f32 = nullptr;
    bck(cudaMalloc(&zero_f32, zero_bytes), "pad_zeros malloc");
    try {
        bck(cudaMemsetAsync(zero_f32, 0, zero_bytes, ms), "pad_zeros memset");
        for (int32_t cur = st.seq_len; cur < target_len; ) {
            const int32_t m = std::min(target_len - cur, chunk_cap);
            append_prefill_chunk_seq_f32(seq, layer, zero_f32, zero_f32, cur, m, main_stream);
            cur += m;
        }
        bck(cudaStreamSynchronize(ms), "pad_zeros sync");
    } catch (...) {
        (void) cudaStreamSynchronize(ms);
        (void) cudaFree(zero_f32);
        throw;
    }
    bck(cudaFree(zero_f32), "pad_zeros free");
}
void BasinKvPool::pad_zeros(int32_t layer, int32_t target_len, void* main_stream) {
    pad_zeros_seq(0, layer, target_len, main_stream);
}

void BasinKvPool::materialize_range_seq_f16(int32_t seq, int32_t layer, int32_t row0, int32_t count,
                                            uint16_t* dst_k_f16, uint16_t* dst_v_f16, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (count <= 0) return;
    if (!dst_k_f16 || !dst_v_f16) throw std::invalid_argument("BasinKV: null materialize destination");

    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready_seq(seq, layer, main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    impl_->ensure_completed_tail_flushed(st, ms);
    if (row0 < 0 || row0 + count > st.seq_len)
        throw std::out_of_range("BasinKV: materialize_range_f16 out of seq_len bounds");

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t B = impl_->cfg.block_size;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t flushed_rows = st.flushed_blks * B;
    const int32_t tail_slot = (st.seq_len <= W * B) ? st.flushed_blks : impl_->cfg.tail_slot();

    const bool is_q8_hot = impl_->cfg.hot_is_q8();
    if (impl_->use_uva) {
        if (is_q8_hot) {
            impl_->launch_materialize_raw_q8(impl_->cold_dev_k(st), impl_->cold_dev_v(st),
                                             impl_->cold_dev_sk(st), impl_->cold_dev_sv(st),
                                             st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                                             reinterpret_cast<half*>(dst_k_f16), reinterpret_cast<half*>(dst_v_f16),
                                             impl_->is_paged ? st.d_block_table : nullptr,
                                             M, row0, count, flushed_rows, tail_slot, ms);
        } else {
            impl_->launch_materialize_raw(impl_->cold_dev_k(st), impl_->cold_dev_v(st),
                                          impl_->cold_dev_sk(st), impl_->cold_dev_sv(st),
                                          st.hot_k, st.hot_v, reinterpret_cast<half*>(dst_k_f16),
                                          reinterpret_cast<half*>(dst_v_f16),
                                          impl_->is_paged ? st.d_block_table : nullptr,
                                          M, row0, count, flushed_rows, tail_slot, ms);
        }
    } else {
        const int32_t row_end = row0 + count;
        const int32_t host_end = std::min(row_end, flushed_rows);
        if (row0 < host_end) {
            const int32_t b0 = row0 / B;
            const int32_t b1 = (host_end + B - 1) / B;
            const size_t hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
            const size_t be = static_cast<size_t>(B) * hd;
            const int32_t max_tile = std::max<int32_t>(1, impl_->stage_cap_blks / H);
            const int8_t* hk_base = impl_->cold_host_k(st);
            const int8_t* hv_base = impl_->cold_host_v(st);
            const float*  sk_base = impl_->cold_host_sk(st);
            const float*  sv_base = impl_->cold_host_sv(st);
            for (int32_t blk = b0; blk < b1; blk += max_tile) {
                const int32_t nb = std::min(b1 - blk, max_tile);
                if (impl_->is_paged) {
                    for (int32_t bi = 0; bi < nb; ++bi) {
                        const int32_t lb = blk + bi;
                        for (int32_t h = 0; h < H; ++h) {
                            size_t src_off = 0;
                            if (!impl_->host_block_index(st, h, lb, src_off)) continue;
                            const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(nb) + static_cast<size_t>(bi);
                            bck(cudaMemcpyAsync(impl_->stage_k_dev + dst_off * be, hk_base + src_off * be, be, cudaMemcpyHostToDevice, ms), "non-uva paged mat k");
                            bck(cudaMemcpyAsync(impl_->stage_v_dev + dst_off * be, hv_base + src_off * be, be, cudaMemcpyHostToDevice, ms), "non-uva paged mat v");
                            bck(cudaMemcpyAsync(impl_->stage_sk_dev + dst_off * B, sk_base + src_off * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyHostToDevice, ms), "non-uva paged mat sk");
                            bck(cudaMemcpyAsync(impl_->stage_sv_dev + dst_off * B, sv_base + src_off * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyHostToDevice, ms), "non-uva paged mat sv");
                        }
                    }
                } else {
                    for (int32_t h = 0; h < H; ++h) {
                        const size_t src_off = static_cast<size_t>(h) * M + static_cast<size_t>(blk);
                        const size_t dst_off = static_cast<size_t>(h) * nb;
                        bck(cudaMemcpyAsync(impl_->stage_k_dev + dst_off * be, hk_base + src_off * be, static_cast<size_t>(nb) * be, cudaMemcpyHostToDevice, ms), "non-uva mat k");
                        bck(cudaMemcpyAsync(impl_->stage_v_dev + dst_off * be, hv_base + src_off * be, static_cast<size_t>(nb) * be, cudaMemcpyHostToDevice, ms), "non-uva mat v");
                        bck(cudaMemcpyAsync(impl_->stage_sk_dev + dst_off * B, sk_base + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyHostToDevice, ms), "non-uva mat sk");
                        bck(cudaMemcpyAsync(impl_->stage_sv_dev + dst_off * B, sv_base + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyHostToDevice, ms), "non-uva mat sv");
                    }
                }
                const int32_t tr0 = std::max(row0, blk * B);
                const int32_t tr1 = std::min(host_end, (blk + nb) * B);
                const int32_t tc  = tr1 - tr0;
                const int32_t local_row0 = tr0 - blk * B;
                const int64_t dst_row_off = static_cast<int64_t>(tr0 - row0) * H * D;
                impl_->launch_materialize_raw(impl_->stage_k_dev, impl_->stage_v_dev,
                                              impl_->stage_sk_dev, impl_->stage_sv_dev,
                                              nullptr, nullptr,
                                              reinterpret_cast<half*>(dst_k_f16) + dst_row_off,
                                              reinterpret_cast<half*>(dst_v_f16) + dst_row_off,
                                              nullptr, nb, local_row0, tc, nb * B, tail_slot, ms);
                bck(cudaStreamSynchronize(ms), "non-uva mat sync");
            }
        }
        if (row_end > flushed_rows) {
            const int32_t tr0 = std::max(row0, flushed_rows);
            const int32_t tc  = row_end - tr0;
            const int64_t src_row0 = static_cast<int64_t>(tail_slot) * B + (tr0 - flushed_rows);
            const int64_t dst_row0 = static_cast<int64_t>(tr0 - row0);
            if (is_q8_hot) {
                const int64_t tot = static_cast<int64_t>(tc) * H * D;
                dequant_q8_to_f16_rows_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                    reinterpret_cast<half*>(dst_k_f16), reinterpret_cast<half*>(dst_v_f16),
                    src_row0, dst_row0, tc, H * D);
                bck(cudaGetLastError(), "dequant_q8_to_f16_rows_kernel");
            } else {
                const size_t row_bytes = static_cast<size_t>(H) * D * sizeof(half);
                const size_t src_off = static_cast<size_t>(src_row0) * H * D;
                const size_t dst_off = static_cast<size_t>(dst_row0) * H * D;
                bck(cudaMemcpyAsync(reinterpret_cast<half*>(dst_k_f16) + dst_off, st.hot_k + src_off, static_cast<size_t>(tc) * row_bytes, cudaMemcpyDeviceToDevice, ms), "mat tail k");
                bck(cudaMemcpyAsync(reinterpret_cast<half*>(dst_v_f16) + dst_off, st.hot_v + src_off, static_cast<size_t>(tc) * row_bytes, cudaMemcpyDeviceToDevice, ms), "mat tail v");
            }
        }
    }
}
void BasinKvPool::materialize_range_f16(int32_t layer, int32_t row0, int32_t count,
                                        uint16_t* dst_k_f16, uint16_t* dst_v_f16, void* main_stream) {
    materialize_range_seq_f16(0, layer, row0, count, dst_k_f16, dst_v_f16, main_stream);
}

void BasinKvPool::append_decode_token_seq_f32(int32_t seq, int32_t layer, const float* k_f32, const float* v_f32,
                                              int32_t pos, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (!k_f32 || !v_f32) throw std::invalid_argument("BasinKV: null decode k/v pointer");
    if (pos < 0 || pos >= impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV: decode pos out of bounds");

    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready_seq(seq, layer, main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    if (pos < st.seq_len) {
        truncate_layer_seq(seq, layer, pos, main_stream);
    } else if (pos > st.seq_len) {
        throw std::invalid_argument("BasinKV: non-contiguous decode append (pos > seq_len)");
    }

    const int32_t B = impl_->cfg.block_size;
    if (pos > 0 && (pos % B) == 0) {
        const int32_t prev_blk = (pos / B) - 1;
        if (impl_->use_uva) {
            if (impl_->is_paged) {
                // Zero-sync GPU micro-kernel allocation / CoW write fault (Contract S2)
                impl_->launch_alloc_phys_blk_if_boundary(st, nullptr, nullptr, pos, ms);
                impl_->launch_flush_rotate_seal(st, impl_->cfg.max_blocks(), -1,
                                                impl_->cold_dev_k(st), impl_->cold_dev_v(st),
                                                impl_->cold_dev_sk(st), impl_->cold_dev_sv(st),
                                                pos, st.step, nullptr, nullptr, nullptr,
                                                st.d_flush_dst_phys, ms);
                if (impl_->approx_free_blocks > 0) --impl_->approx_free_blocks;
            } else {
                impl_->launch_flush_rotate_seal(st, impl_->cfg.max_blocks(), prev_blk,
                                                st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                                                pos, st.step, nullptr, nullptr, nullptr, nullptr, ms);
            }
        } else {
            if (impl_->is_paged) (void) impl_->cow_prepare_write_block(st, prev_blk, 0, ms);
            impl_->launch_flush_rotate_seal(st, 1, 0,
                                            impl_->stage_k_dev, impl_->stage_v_dev, impl_->stage_sk_dev, impl_->stage_sv_dev,
                                            pos, st.step, nullptr, nullptr, nullptr, nullptr, ms);
            const size_t hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
            const size_t be = static_cast<size_t>(B) * hd;
            int8_t* hk_base = impl_->cold_host_k(st);
            int8_t* hv_base = impl_->cold_host_v(st);
            float*  sk_base = impl_->cold_host_sk(st);
            float*  sv_base = impl_->cold_host_sv(st);
            for (int32_t h = 0; h < impl_->cfg.n_head_kv; ++h) {
                size_t dst_off = 0;
                if (!impl_->host_block_index(st, h, prev_blk, dst_off)) continue;
                bck(cudaMemcpyAsync(hk_base + dst_off * be, impl_->stage_k_dev + static_cast<size_t>(h) * be, be, cudaMemcpyDeviceToHost, ms), "non-uva flush k");
                bck(cudaMemcpyAsync(hv_base + dst_off * be, impl_->stage_v_dev + static_cast<size_t>(h) * be, be, cudaMemcpyDeviceToHost, ms), "non-uva flush v");
                bck(cudaMemcpyAsync(sk_base + dst_off * B, impl_->stage_sk_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, ms), "non-uva flush sk");
                bck(cudaMemcpyAsync(sv_base + dst_off * B, impl_->stage_sv_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, ms), "non-uva flush sv");
            }
            bck(cudaStreamSynchronize(ms), "non-uva flush sync");
        }
        st.flushed_blks = prev_blk + 1;
        st.host_valid_rows = std::max(st.host_valid_rows, st.flushed_blks * B);
    }

    if (impl_->cfg.hot_is_q8()) {
        append_decode_token_q8_kernel<<<1, 256, 0, ms>>>(
            st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, st.tail_k_min, st.tail_k_max,
            st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
            k_f32, v_f32, nullptr, st.d_seq_len, nullptr, st.d_eff_pos,
            pos, st.step, impl_->cfg.n_head_kv, impl_->cfg.resident_blocks(),
            impl_->cfg.max_blocks(), B, impl_->cfg.head_dim, impl_->cfg.max_seq_len);
    } else {
        append_decode_token_kernel<<<1, 256, 0, ms>>>(
            st.hot_k, st.hot_v, st.tail_k_min, st.tail_k_max,
            st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
            k_f32, v_f32, nullptr, st.d_seq_len, nullptr, st.d_eff_pos,
            pos, st.step, impl_->cfg.n_head_kv, impl_->cfg.resident_blocks(),
            impl_->cfg.max_blocks(), B, impl_->cfg.head_dim, impl_->cfg.max_seq_len);
    }
    bck(cudaGetLastError(), "append_decode_token_kernel");
    st.seq_len = pos + 1;
}
void BasinKvPool::append_decode_token_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                          int32_t pos, void* main_stream) {
    append_decode_token_seq_f32(0, layer, k_f32, v_f32, pos, main_stream);
}

void BasinKvPool::submit_lookahead_seq_f32(int32_t seq, int32_t layer, const float* q_f32,
                                           void* main_stream, int32_t cap_override) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (!q_f32) throw std::invalid_argument("BasinKV: null lookahead q pointer");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready_seq(seq, layer, main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : impl_->cfg.transfer_cap;
    const int32_t q_elems = impl_->cfg.n_head_q * impl_->cfg.head_dim;
    stage_q_and_inc_step_kernel<<<1, 256, 0, ms>>>(st.q_staging, q_f32, q_elems, st.d_step);
    bck(cudaGetLastError(), "stage_q_and_inc_step_kernel");
    ++st.step;

    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t B = impl_->cfg.block_size;
    // Short context (<= W * B): all blocks are already resident linearly -> zero evictions/gathers needed!
    if (st.seq_len <= W * B || impl_->cfg.sparse_blocks <= 0 || eff_cap <= 0) return;
    // Externally scored layer (--basinkv-qsa trunk) has no Quest/Sphere lookahead to run; its blocks
    // are selected by submit_select_from_scores_seq(). Degrade to "no lookahead" instead of scoring null.
    if (!st.idx_k_min && !st.sphere_packed) return;

    const int32_t nb = (st.seq_len + B - 1) / B;
    const int32_t elig_start = impl_->cfg.sink_blocks;
    const int32_t elig_end = std::min<int32_t>(impl_->cfg.max_blocks(), std::max<int32_t>(0, nb - impl_->cfg.local_blocks));
    if (elig_end <= elig_start) return;

    bck(cudaEventRecord(st.q_ready_event, ms), "q_ready_event record");
    bck(cudaStreamWaitEvent(impl_->bg_stream, st.q_ready_event, 0), "bg wait q_ready");

    impl_->launch_score(slot, st.q_staging, impl_->shared_scores, elig_start, elig_end, nullptr, impl_->bg_stream);

    topk_evict_rebind_kernel<<<static_cast<unsigned>(impl_->cfg.n_head_kv), 256, 0, impl_->bg_stream>>>(
        impl_->shared_scores, st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
        st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid, st.admitted_counter,
        impl_->cfg.n_head_kv, impl_->cfg.max_blocks(), W, B, impl_->cfg.local_blocks,
        impl_->cfg.sink_blocks, impl_->cfg.local_slot_start(), elig_start, elig_end,
        nullptr, nullptr, eff_cap, st.step, impl_->cfg.successor_cofetch);
    bck(cudaGetLastError(), "topk_evict_rebind_kernel");

    if (impl_->use_uva) {
        impl_->launch_uva_gather(st, eff_cap, impl_->bg_stream);
    } else {
        impl_->run_non_uva_gather(st, eff_cap, impl_->bg_stream);
    }
    bck(cudaEventRecord(st.ready_event, impl_->bg_stream), "ready_event record");
    st.lookahead_pending = true;
}
void BasinKvPool::submit_lookahead_f32(int32_t layer, const float* q_f32, void* main_stream, int32_t cap_override) {
    submit_lookahead_seq_f32(0, layer, q_f32, main_stream, cap_override);
}

namespace {

// QSA index-block scores -> this pool's block scores, broadcast over KV heads.
__global__ void qsa_to_basin_blocks_kernel(const float* __restrict__ qsa, int32_t n_qsa_blocks,
                                           float* __restrict__ out, int32_t n_out_blocks,
                                           int32_t out_stride, int32_t ratio, int32_t n_kv) {
    const int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= n_out_blocks) return;
    const int64_t lo = static_cast<int64_t>(b) * ratio;
    int64_t hi = lo + ratio;
    if (hi > n_qsa_blocks) hi = n_qsa_blocks;
    float m = -INFINITY;
    for (int64_t i = lo; i < hi; ++i) {
        const float v = qsa[i];
        if (!isnan(v) && v > m) m = v;
    }
    for (int32_t h = 0; h < n_kv; ++h) out[static_cast<size_t>(h) * out_stride + b] = m;
}

__global__ void set_device_step_kernel(int64_t* __restrict__ d_step, int64_t v) {
    if (d_step) *d_step = v;
}

}  // namespace

void basinkv_qsa_reduce_blocks(const float* qsa_scores, int32_t n_qsa_blocks, float* out,
                               int32_t n_out_blocks, int32_t out_stride, int32_t ratio,
                               int32_t n_kv, void* stream) {
    if (!qsa_scores || !out || n_out_blocks <= 0 || n_qsa_blocks <= 0 || ratio <= 0 || n_kv <= 0 ||
        out_stride < n_out_blocks)
        return;
    const int32_t threads = 256;
    const int32_t grid = (n_out_blocks + threads - 1) / threads;
    qsa_to_basin_blocks_kernel<<<static_cast<unsigned>(grid), static_cast<unsigned>(threads), 0,
                                 to_stream(stream)>>>(qsa_scores, n_qsa_blocks, out, n_out_blocks,
                                                      out_stride, ratio, n_kv);
    bck(cudaGetLastError(), "qsa_to_basin_blocks_kernel");
}

void BasinKvPool::submit_select_from_scores_seq(int32_t seq, int32_t layer, const float* scores_dev,
                                                void* main_stream, int32_t cap_override) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (!scores_dev) throw std::invalid_argument("BasinKV: null score plane for select");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready_seq(seq, layer, main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : std::min<int32_t>(impl_->cfg.transfer_cap, kMaxTransferCap);
    ++st.step;
    if (st.d_step) {
        set_device_step_kernel<<<1, 1, 0, ms>>>(st.d_step, st.step);
        bck(cudaGetLastError(), "set_device_step_kernel(qsa)");
    }

    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t B = impl_->cfg.block_size;
    // Short context (<= W * B): every block is resident linearly, nothing to select or fetch.
    if (st.seq_len <= W * B || impl_->cfg.sparse_blocks <= 0 || eff_cap <= 0) return;

    const int32_t nb = (st.seq_len + B - 1) / B;
    const int32_t elig_start = impl_->cfg.sink_blocks;
    const int32_t elig_end = std::min<int32_t>(impl_->cfg.max_blocks(), std::max<int32_t>(0, nb - impl_->cfg.local_blocks));
    if (elig_end <= elig_start) return;

    // Ensure bg_stream reads from a slot-private score plane so subsequent layers on `ms` can never race with it.
    const size_t score_bytes =
        static_cast<size_t>(impl_->cfg.n_head_kv) * static_cast<size_t>(impl_->cfg.max_blocks()) * sizeof(float);
    if (!st.ext_scores) {
        bck(cudaMalloc(&st.ext_scores, score_bytes), "ext_scores");
    }
    if (scores_dev != st.ext_scores) {
        bck(cudaMemcpyAsync(st.ext_scores, scores_dev, score_bytes, cudaMemcpyDeviceToDevice, ms), "copy ext_scores");
    }

    bck(cudaEventRecord(st.q_ready_event, ms), "score_ready_event record");
    bck(cudaStreamWaitEvent(impl_->bg_stream, st.q_ready_event, 0), "bg wait score_ready");

    topk_evict_rebind_kernel<<<static_cast<unsigned>(impl_->cfg.n_head_kv), 256, 0, impl_->bg_stream>>>(
        st.ext_scores, st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
        st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid, st.admitted_counter,
        impl_->cfg.n_head_kv, impl_->cfg.max_blocks(), W, B, impl_->cfg.local_blocks,
        impl_->cfg.sink_blocks, impl_->cfg.local_slot_start(), elig_start, elig_end,
        nullptr, nullptr, eff_cap, st.step, impl_->cfg.successor_cofetch);
    bck(cudaGetLastError(), "topk_evict_rebind_kernel(qsa)");

    if (impl_->use_uva) {
        impl_->launch_uva_gather(st, eff_cap, impl_->bg_stream);
    } else {
        impl_->run_non_uva_gather(st, eff_cap, impl_->bg_stream);
    }
    bck(cudaEventRecord(st.ready_event, impl_->bg_stream), "ready_event record");
    st.lookahead_pending = true;
}
void BasinKvPool::submit_select_from_scores(int32_t layer, const float* scores_dev,
                                            void* main_stream, int32_t cap_override) {
    submit_select_from_scores_seq(0, layer, scores_dev, main_stream, cap_override);
}

void BasinKvPool::append_decode_token_graph_seq_f32(int32_t seq, int32_t layer, const float* k_f32, const float* v_f32,
                                                    const long long* d_pos_ptr, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (!impl_->use_uva) throw std::logic_error("BasinKV: CUDA-graph decode requires UVA");
    if (!k_f32 || !v_f32) throw std::invalid_argument("BasinKV: null graph decode k/v pointer");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    LayerState& st = impl_->layers[static_cast<size_t>(slot)];

    // 1) Fixed-topology block-boundary allocation (paged) + flush+rotate+seal+zero+rebind (no-op unless pos > 0 && pos % B == 0)
    if (impl_->is_paged) {
        impl_->launch_alloc_phys_blk_if_boundary(st, d_pos_ptr, st.d_seq_len, -1, ms);
        impl_->launch_flush_rotate_seal(st, impl_->cfg.max_blocks(), -1,
                                        impl_->cold_dev_k(st), impl_->cold_dev_v(st),
                                        impl_->cold_dev_sk(st), impl_->cold_dev_sv(st),
                                        -1, 0, d_pos_ptr, st.d_seq_len, st.d_step,
                                        st.d_flush_dst_phys, ms);
    } else {
        impl_->launch_flush_rotate_seal(st, impl_->cfg.max_blocks(), -1,
                                        st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                                        -1, 0, d_pos_ptr, st.d_seq_len, st.d_step, nullptr, ms);
    }

    // 2) Single-CTA dynamic append + updates *d_seq_len and *d_eff_pos
    if (impl_->cfg.hot_is_q8()) {
        append_decode_token_q8_kernel<<<1, 256, 0, ms>>>(
            st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, st.tail_k_min, st.tail_k_max,
            st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
            k_f32, v_f32, d_pos_ptr, st.d_seq_len, st.d_step, st.d_eff_pos,
            -1, 0, impl_->cfg.n_head_kv, impl_->cfg.resident_blocks(),
            impl_->cfg.max_blocks(), impl_->cfg.block_size, impl_->cfg.head_dim, impl_->cfg.max_seq_len);
    } else {
        append_decode_token_kernel<<<1, 256, 0, ms>>>(
            st.hot_k, st.hot_v, st.tail_k_min, st.tail_k_max,
            st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
            k_f32, v_f32, d_pos_ptr, st.d_seq_len, st.d_step, st.d_eff_pos,
            -1, 0, impl_->cfg.n_head_kv, impl_->cfg.resident_blocks(),
            impl_->cfg.max_blocks(), impl_->cfg.block_size, impl_->cfg.head_dim, impl_->cfg.max_seq_len);
    }
    bck(cudaGetLastError(), "append_decode_token_kernel(graph)");
    st.device_state_dirty = true;
}
void BasinKvPool::append_decode_token_graph_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                                const long long* d_pos_ptr, void* main_stream) {
    append_decode_token_graph_seq_f32(0, layer, k_f32, v_f32, d_pos_ptr, main_stream);
}

void BasinKvPool::submit_lookahead_graph_seq_f32(int32_t seq, int32_t layer, const float* q_f32,
                                                 void* main_stream, int32_t cap_override) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (!impl_->use_uva) throw std::logic_error("BasinKV: CUDA-graph lookahead requires UVA");
    if (!q_f32) throw std::invalid_argument("BasinKV: null graph lookahead q pointer");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    LayerState& st = impl_->layers[static_cast<size_t>(slot)];

    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : impl_->cfg.transfer_cap;
    const int32_t q_elems = impl_->cfg.n_head_q * impl_->cfg.head_dim;
    stage_q_and_inc_step_kernel<<<1, 256, 0, ms>>>(st.q_staging, q_f32, q_elems, st.d_step);
    bck(cudaGetLastError(), "stage_q_and_inc_step_kernel(graph)");
    st.device_state_dirty = true;

    if (impl_->cfg.sparse_blocks <= 0 || eff_cap <= 0) return;
    // Externally scored layer (--basinkv-qsa trunk): nothing to score here (see submit_lookahead_seq_f32).
    if (!st.idx_k_min && !st.sphere_packed) return;

    // Fork bg_stream inside the CUDA graph capture
    bck(cudaEventRecord(st.q_ready_event, ms), "q_ready_event(graph)");
    bck(cudaStreamWaitEvent(impl_->bg_stream, st.q_ready_event, 0), "bg wait(graph)");
    impl_->bg_capture_stream.store(reinterpret_cast<uintptr_t>(ms), std::memory_order_release);

    impl_->launch_score(slot, st.q_staging, impl_->shared_scores,
                        impl_->cfg.sink_blocks, 0, st.d_seq_len, impl_->bg_stream);

    topk_evict_rebind_kernel<<<static_cast<unsigned>(impl_->cfg.n_head_kv), 256, 0, impl_->bg_stream>>>(
        impl_->shared_scores, st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
        st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid, st.admitted_counter,
        impl_->cfg.n_head_kv, impl_->cfg.max_blocks(), impl_->cfg.resident_blocks(),
        impl_->cfg.block_size, impl_->cfg.local_blocks, impl_->cfg.sink_blocks,
        impl_->cfg.local_slot_start(), impl_->cfg.sink_blocks, 0,
        st.d_seq_len, st.d_step, eff_cap, 0, impl_->cfg.successor_cofetch);
    bck(cudaGetLastError(), "topk_evict_rebind_kernel(graph)");

    impl_->launch_uva_gather(st, eff_cap, impl_->bg_stream);
}
void BasinKvPool::submit_lookahead_graph_f32(int32_t layer, const float* q_f32, void* main_stream, int32_t cap_override) {
    submit_lookahead_graph_seq_f32(0, layer, q_f32, main_stream, cap_override);
}

void BasinKvPool::export_rows_seq_f16(int32_t seq, int32_t layer, int32_t first, int32_t count,
                                      uint16_t* dst_k_host, uint16_t* dst_v_host, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (count <= 0) return;
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready_seq(seq, layer, main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    const int32_t row_elems = impl_->cfg.n_head_kv * impl_->cfg.head_dim;
    const size_t row_bytes = static_cast<size_t>(row_elems) * sizeof(uint16_t);
    const int32_t chunk_cap = std::min<int32_t>(count, 2048);

    uint16_t *tmp_k = nullptr, *tmp_v = nullptr;
    bck(cudaMalloc(&tmp_k, static_cast<size_t>(chunk_cap) * row_bytes), "export tmp_k");
    try {
        bck(cudaMalloc(&tmp_v, static_cast<size_t>(chunk_cap) * row_bytes), "export tmp_v");
        for (int32_t off = 0; off < count; off += chunk_cap) {
            const int32_t m = std::min(count - off, chunk_cap);
            materialize_range_seq_f16(seq, layer, first + off, m, tmp_k, tmp_v, main_stream);
            bck(cudaMemcpyAsync(dst_k_host + static_cast<size_t>(off) * row_elems, tmp_k,
                                static_cast<size_t>(m) * row_bytes, cudaMemcpyDeviceToHost, ms), "export d2h k");
            bck(cudaMemcpyAsync(dst_v_host + static_cast<size_t>(off) * row_elems, tmp_v,
                                static_cast<size_t>(m) * row_bytes, cudaMemcpyDeviceToHost, ms), "export d2h v");
            bck(cudaStreamSynchronize(ms), "export sync");
        }
    } catch (...) {
        if (tmp_v) cudaFree(tmp_v);
        if (tmp_k) cudaFree(tmp_k);
        throw;
    }
    cudaFree(tmp_v);
    cudaFree(tmp_k);
}
void BasinKvPool::export_rows_f16(int32_t layer, int32_t first, int32_t count,
                                  uint16_t* dst_k_host, uint16_t* dst_v_host, void* main_stream) {
    export_rows_seq_f16(0, layer, first, count, dst_k_host, dst_v_host, main_stream);
}

void BasinKvPool::import_rows_seq_f16(int32_t seq, int32_t layer, const uint16_t* src_k_host, const uint16_t* src_v_host,
                                      int32_t first, int32_t count, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (count <= 0) return;
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready_seq(seq, layer, main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    const int32_t row_elems = impl_->cfg.n_head_kv * impl_->cfg.head_dim;
    const size_t row_f16_bytes = static_cast<size_t>(row_elems) * sizeof(uint16_t);
    const size_t row_f32_bytes = static_cast<size_t>(row_elems) * sizeof(float);
    const int32_t chunk_cap = std::min<int32_t>(count, 2048);

    half *hk = nullptr, *hv = nullptr;
    float *fk = nullptr, *fv = nullptr;
    try {
        bck(cudaMalloc(&hk, static_cast<size_t>(chunk_cap) * row_f16_bytes), "import hk");
        bck(cudaMalloc(&hv, static_cast<size_t>(chunk_cap) * row_f16_bytes), "import hv");
        bck(cudaMalloc(&fk, static_cast<size_t>(chunk_cap) * row_f32_bytes), "import fk");
        bck(cudaMalloc(&fv, static_cast<size_t>(chunk_cap) * row_f32_bytes), "import fv");
        for (int32_t off = 0; off < count; off += chunk_cap) {
            const int32_t m = std::min(count - off, chunk_cap);
            const int64_t elems = static_cast<int64_t>(m) * row_elems;
            bck(cudaMemcpyAsync(hk, src_k_host + static_cast<size_t>(off) * row_elems,
                                static_cast<size_t>(m) * row_f16_bytes, cudaMemcpyHostToDevice, ms), "import h2d k");
            bck(cudaMemcpyAsync(hv, src_v_host + static_cast<size_t>(off) * row_elems,
                                static_cast<size_t>(m) * row_f16_bytes, cudaMemcpyHostToDevice, ms), "import h2d v");
            f16_to_f32_kernel<<<static_cast<unsigned>((elems + 255) / 256), 256, 0, ms>>>(hk, fk, elems);
            f16_to_f32_kernel<<<static_cast<unsigned>((elems + 255) / 256), 256, 0, ms>>>(hv, fv, elems);
            bck(cudaGetLastError(), "f16_to_f32_kernel");
            append_prefill_chunk_seq_f32(seq, layer, fk, fv, first + off, m, main_stream);
            bck(cudaStreamSynchronize(ms), "import sync");
        }
    } catch (...) {
        if (fv) cudaFree(fv);
        if (fk) cudaFree(fk);
        if (hv) cudaFree(hv);
        if (hk) cudaFree(hk);
        throw;
    }
    cudaFree(fv);
    cudaFree(fk);
    cudaFree(hv);
    cudaFree(hk);
}
void BasinKvPool::import_rows_f16(int32_t layer, const uint16_t* src_k_host, const uint16_t* src_v_host,
                                  int32_t first, int32_t count, void* main_stream) {
    import_rows_seq_f16(0, layer, src_k_host, src_v_host, first, count, main_stream);
}

size_t BasinKvPool::packed_row_bytes() const noexcept {
    if (!impl_ || !impl_->initialized) return 0u;
    return basinkv_packed_row_bytes(impl_->cfg.n_head_kv, impl_->cfg.head_dim, impl_->cfg.host_quant);
}

void BasinKvPool::export_rows_seq_packed(int32_t seq, int32_t layer, int32_t first, int32_t count,
                                         uint8_t* dst_host, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (count < 0) throw std::out_of_range("BasinKV: export_rows_packed negative count");
    if (count == 0) return;
    if (!dst_host) throw std::invalid_argument("BasinKV: null export_rows_packed destination");

    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready_seq(seq, layer, main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    impl_->ensure_completed_tail_flushed(st, ms);
    if (first < 0 || first > st.seq_len || count > st.seq_len - first)
        throw std::out_of_range("BasinKV: export_rows_packed out of seq_len bounds");

    bck(cudaStreamSynchronize(ms), "export_rows_packed pre-sync");
    if (impl_->is_paged) impl_->sync_pool_if_dirty(ms, /*throw_on_oom=*/true);

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t B = impl_->cfg.block_size;
    const int32_t W = impl_->cfg.resident_blocks();
    const size_t  hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
    const bool    is_wht4 = (impl_->cfg.host_quant == BasinHostQuant::kWhtInt4);
    const size_t  row_b = basinkv_packed_row_bytes(H, D, impl_->cfg.host_quant);
    const size_t  k_q_off  = 0u;
    const size_t  v_q_off  = static_cast<size_t>(H) * hd;
    const size_t  k_sc_off = 2u * static_cast<size_t>(H) * hd;
    const size_t  v_sc_off = k_sc_off + static_cast<size_t>(H) * sizeof(float);

    const int32_t end_row      = first + count;
    const int32_t flushed_rows = st.flushed_blks * B;
    const int32_t host_rows    = std::min(st.seq_len, std::max(flushed_rows, st.host_valid_rows));
    const int32_t host_end     = std::min(end_row, host_rows);

    const int8_t* hk_base = impl_->cold_host_k(st);
    const int8_t* hv_base = impl_->cold_host_v(st);
    const float*  sk_base = impl_->cold_host_sk(st);
    const float*  sv_base = impl_->cold_host_sv(st);

    for (int32_t log_row = first; log_row < host_end; ++log_row) {
        const int32_t r   = log_row - first;
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        uint8_t* rp = dst_host + static_cast<size_t>(r) * row_b;
        for (int32_t h = 0; h < H; ++h) {
            size_t bidx = 0;
            if (!impl_->host_block_index(st, h, blk, bidx))
                throw std::logic_error("BasinKV: export_rows_packed missing physical block for logical block " +
                                       std::to_string(blk));
            const size_t ti   = bidx * static_cast<size_t>(B) + static_cast<size_t>(off);
            std::memcpy(rp + k_q_off  + static_cast<size_t>(h) * hd, hk_base + ti * hd, hd);
            std::memcpy(rp + v_q_off  + static_cast<size_t>(h) * hd, hv_base + ti * hd, hd);
            std::memcpy(rp + k_sc_off + static_cast<size_t>(h) * sizeof(float), sk_base + ti, sizeof(float));
            std::memcpy(rp + v_sc_off + static_cast<size_t>(h) * sizeof(float), sv_base + ti, sizeof(float));
        }
    }

    if (end_row > host_rows) {
        const int32_t tail_begin = std::max(first, host_rows);
        const int32_t tail_cnt   = end_row - tail_begin;
        const int32_t tail_slot  = (st.seq_len <= W * B) ? st.flushed_blks : impl_->cfg.tail_slot();
        const size_t  row_elems  = static_cast<size_t>(H) * static_cast<size_t>(D);
        const size_t  src_row0   = static_cast<size_t>(tail_slot) * static_cast<size_t>(B) +
                                   static_cast<size_t>(tail_begin - flushed_rows);
        const size_t  n_halves   = static_cast<size_t>(tail_cnt) * row_elems;
        std::vector<uint16_t> hk(n_halves);
        std::vector<uint16_t> hv(n_halves);
        if (impl_->cfg.hot_is_q8()) {
            const size_t row_scales = row_elems >> 5;
            const size_t n_sc = static_cast<size_t>(tail_cnt) * row_scales;
            std::vector<int8_t>   qk(n_halves), qv(n_halves);
            std::vector<uint16_t> sk(n_sc), sv(n_sc);
            bck(cudaMemcpyAsync(qk.data(), st.hot_k_q8 + src_row0 * row_elems, n_halves, cudaMemcpyDeviceToHost, ms), "export_packed tail d2h k_q8");
            bck(cudaMemcpyAsync(qv.data(), st.hot_v_q8 + src_row0 * row_elems, n_halves, cudaMemcpyDeviceToHost, ms), "export_packed tail d2h v_q8");
            bck(cudaMemcpyAsync(sk.data(), st.hot_k_scale + src_row0 * row_scales, n_sc * sizeof(uint16_t), cudaMemcpyDeviceToHost, ms), "export_packed tail d2h ks");
            bck(cudaMemcpyAsync(sv.data(), st.hot_v_scale + src_row0 * row_scales, n_sc * sizeof(uint16_t), cudaMemcpyDeviceToHost, ms), "export_packed tail d2h vs");
            bck(cudaStreamSynchronize(ms), "export_packed tail q8 sync");
            basinkv_dequant_q8_rows_to_f16(qk.data(), sk.data(), tail_cnt, H, D, hk.data());
            basinkv_dequant_q8_rows_to_f16(qv.data(), sv.data(), tail_cnt, H, D, hv.data());
        } else {
            bck(cudaMemcpyAsync(hk.data(), st.hot_k + src_row0 * row_elems, n_halves * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, ms), "export_packed tail d2h k");
            bck(cudaMemcpyAsync(hv.data(), st.hot_v + src_row0 * row_elems, n_halves * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, ms), "export_packed tail d2h v");
            bck(cudaStreamSynchronize(ms), "export_packed tail sync");
        }

        for (int32_t t = 0; t < tail_cnt; ++t) {
            const int32_t r = (tail_begin + t) - first;
            uint8_t* rp = dst_host + static_cast<size_t>(r) * row_b;
            for (int32_t h = 0; h < H; ++h) {
                const uint16_t* k_src = hk.data() + (static_cast<size_t>(t) * static_cast<size_t>(H) +
                                                     static_cast<size_t>(h)) * static_cast<size_t>(D);
                const uint16_t* v_src = hv.data() + (static_cast<size_t>(t) * static_cast<size_t>(H) +
                                                     static_cast<size_t>(h)) * static_cast<size_t>(D);
                float sk = 0.0f, sv = 0.0f;
                if (is_wht4) {
                    basinkv_quantize_vec_f16_wht4(k_src, impl_->h_wht_signs.data(), D,
                                                  rp + k_q_off + static_cast<size_t>(h) * hd, &sk);
                    basinkv_quantize_vec_f16_wht4(v_src, impl_->h_wht_signs.data(), D,
                                                  rp + v_q_off + static_cast<size_t>(h) * hd, &sv);
                } else {
                    basinkv_quantize_vec_f16_int8(k_src, D,
                                                  reinterpret_cast<int8_t*>(rp + k_q_off + static_cast<size_t>(h) * hd), &sk);
                    basinkv_quantize_vec_f16_int8(v_src, D,
                                                  reinterpret_cast<int8_t*>(rp + v_q_off + static_cast<size_t>(h) * hd), &sv);
                }
                std::memcpy(rp + k_sc_off + static_cast<size_t>(h) * sizeof(float), &sk, sizeof(float));
                std::memcpy(rp + v_sc_off + static_cast<size_t>(h) * sizeof(float), &sv, sizeof(float));
            }
        }
    }
}
void BasinKvPool::export_rows_packed(int32_t layer, int32_t first, int32_t count,
                                     uint8_t* dst_host, void* main_stream) {
    export_rows_seq_packed(0, layer, first, count, dst_host, main_stream);
}

void BasinKvPool::import_rows_seq_packed(int32_t seq, int32_t layer, const uint8_t* src_host,
                                         int32_t first, int32_t count, void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (count < 0) throw std::out_of_range("BasinKV: import_rows_packed negative count");
    if (count == 0) return;
    if (!src_host) throw std::invalid_argument("BasinKV: null import_rows_packed source");
    if (first < 0 || first > impl_->cfg.max_seq_len || count > impl_->cfg.max_seq_len - first)
        throw std::out_of_range("BasinKV: import_rows_packed exceeds max_seq_len");

    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready_seq(seq, layer, main_stream);
    impl_->sync_layer_if_dirty(slot, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    if (first > st.seq_len)
        throw std::invalid_argument("BasinKV: non-contiguous packed import (first > seq_len)");
    if (first < st.seq_len) {
        truncate_layer_seq(seq, layer, first, main_stream);
    } else {
        impl_->ensure_completed_tail_flushed(st, ms);
    }
    bck(cudaStreamSynchronize(ms), "import_rows_packed pre-sync");

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t B = impl_->cfg.block_size;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t row_elems = H * D;
    const size_t  hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
    const bool    is_wht4 = (impl_->cfg.host_quant == BasinHostQuant::kWhtInt4);
    const size_t  row_b = basinkv_packed_row_bytes(H, D, impl_->cfg.host_quant);
    const size_t  k_q_off  = 0u;
    const size_t  v_q_off  = static_cast<size_t>(H) * hd;
    const size_t  k_sc_off = 2u * static_cast<size_t>(H) * hd;
    const size_t  v_sc_off = k_sc_off + static_cast<size_t>(H) * sizeof(float);

    const int32_t end_pos          = first + count;
    const int32_t start_blk        = first / B;
    const int32_t end_full_blks    = end_pos / B;
    const int32_t open_rem         = end_pos % B;
    const int32_t last_touched_blk = (end_pos - 1) / B;

    // Two-phase atomic upfront CoW preparation for all blocks touched by [first, end_pos).
    // Preserves surviving [0 .. first % B) prefix rows if CoW faulting a shared partial tail block.
    if (impl_->is_paged) {
        impl_->sync_pool_if_dirty(ms, /*throw_on_oom=*/true);
        int32_t need = 0;
        for (int32_t b = start_blk; b <= last_touched_blk; ++b) {
            const int32_t op = st.h_block_table[static_cast<size_t>(b)];
            if (op < 0 || impl_->h_refcount[static_cast<size_t>(op)] > 1) ++need;
        }
        if (need > 0) {
            auto lease = impl_->acquire_blocks_lease(need, ms);
            size_t li = 0;
            for (int32_t b = start_blk; b <= last_touched_blk; ++b) {
                const int32_t op = st.h_block_table[static_cast<size_t>(b)];
                if (op < 0 || impl_->h_refcount[static_cast<size_t>(op)] > 1) {
                    const int32_t np = lease.blocks[li++];
                    if (b == start_blk && op >= 0 && (first % B) > 0) {
                        const int32_t avail_prefix = std::min<int32_t>(first % B,
                            std::max<int32_t>(0, st.host_valid_rows - start_blk * B));
                        if (avail_prefix > 0) {
                            impl_->copy_phys_block_prefix_rows(op, np, avail_prefix);
                        }
                    }
                    st.h_block_table[static_cast<size_t>(b)] = np;
                    if (op >= 0) impl_->decref_phys_block_synced(op);
                }
            }
            lease.committed = true;
            impl_->upload_block_table(st, ms);
            impl_->upload_pool_meta(ms);
        }
    }

    int8_t* hk_base = impl_->cold_host_k(st);
    int8_t* hv_base = impl_->cold_host_v(st);
    float*  sk_base = impl_->cold_host_sk(st);
    float*  sv_base = impl_->cold_host_sv(st);

    // Preserve any unsealed open-tail prefix [start_blk * B .. first) not yet in cold host KV
    if ((first % B) != 0) {
        const int32_t miss_begin = std::max(start_blk * B, st.host_valid_rows);
        const int32_t miss_cnt   = first - miss_begin;
        if (miss_cnt > 0) {
            const int32_t cur_tail_slot = (st.seq_len <= W * B) ? start_blk : impl_->cfg.tail_slot();
            const size_t  src_row0 = static_cast<size_t>(cur_tail_slot) * static_cast<size_t>(B) +
                                     static_cast<size_t>(miss_begin - start_blk * B);
            const size_t  n_halves = static_cast<size_t>(miss_cnt) * static_cast<size_t>(row_elems);
            std::vector<uint16_t> hk(n_halves);
            std::vector<uint16_t> hv(n_halves);
            if (impl_->cfg.hot_is_q8()) {
                const size_t row_scales = static_cast<size_t>(row_elems >> 5);
                const size_t n_sc = static_cast<size_t>(miss_cnt) * row_scales;
                std::vector<int8_t>   qk(n_halves), qv(n_halves);
                std::vector<uint16_t> sk(n_sc), sv(n_sc);
                bck(cudaMemcpyAsync(qk.data(), st.hot_k_q8 + src_row0 * static_cast<size_t>(row_elems), n_halves, cudaMemcpyDeviceToHost, ms), "import_packed prefix d2h k_q8");
                bck(cudaMemcpyAsync(qv.data(), st.hot_v_q8 + src_row0 * static_cast<size_t>(row_elems), n_halves, cudaMemcpyDeviceToHost, ms), "import_packed prefix d2h v_q8");
                bck(cudaMemcpyAsync(sk.data(), st.hot_k_scale + src_row0 * row_scales, n_sc * sizeof(uint16_t), cudaMemcpyDeviceToHost, ms), "import_packed prefix d2h ks");
                bck(cudaMemcpyAsync(sv.data(), st.hot_v_scale + src_row0 * row_scales, n_sc * sizeof(uint16_t), cudaMemcpyDeviceToHost, ms), "import_packed prefix d2h vs");
                bck(cudaStreamSynchronize(ms), "import_packed prefix q8 sync");
                basinkv_dequant_q8_rows_to_f16(qk.data(), sk.data(), miss_cnt, H, D, hk.data());
                basinkv_dequant_q8_rows_to_f16(qv.data(), sv.data(), miss_cnt, H, D, hv.data());
            } else {
                bck(cudaMemcpyAsync(hk.data(), st.hot_k + src_row0 * static_cast<size_t>(row_elems),
                                    n_halves * sizeof(uint16_t), cudaMemcpyDeviceToHost, ms), "import_packed prefix d2h k");
                bck(cudaMemcpyAsync(hv.data(), st.hot_v + src_row0 * static_cast<size_t>(row_elems),
                                    n_halves * sizeof(uint16_t), cudaMemcpyDeviceToHost, ms), "import_packed prefix d2h v");
                bck(cudaStreamSynchronize(ms), "import_packed prefix sync");
            }

            for (int32_t t = 0; t < miss_cnt; ++t) {
                const int32_t log_row = miss_begin + t;
                const int32_t off = log_row - start_blk * B;
                for (int32_t h = 0; h < H; ++h) {
                    const uint16_t* k_src = hk.data() + (static_cast<size_t>(t) * static_cast<size_t>(H) +
                                                         static_cast<size_t>(h)) * static_cast<size_t>(D);
                    const uint16_t* v_src = hv.data() + (static_cast<size_t>(t) * static_cast<size_t>(H) +
                                                         static_cast<size_t>(h)) * static_cast<size_t>(D);
                    size_t bidx = 0;
                    if (!impl_->host_block_index(st, h, start_blk, bidx))
                        throw std::logic_error("BasinKV: import_rows_packed missing start_blk");
                    const size_t ti   = bidx * static_cast<size_t>(B) + static_cast<size_t>(off);
                    if (is_wht4) {
                        basinkv_quantize_vec_f16_wht4(k_src, impl_->h_wht_signs.data(), D,
                                                      reinterpret_cast<uint8_t*>(hk_base + ti * hd),
                                                      sk_base + ti);
                        basinkv_quantize_vec_f16_wht4(v_src, impl_->h_wht_signs.data(), D,
                                                      reinterpret_cast<uint8_t*>(hv_base + ti * hd),
                                                      sv_base + ti);
                    } else {
                        basinkv_quantize_vec_f16_int8(k_src, D, hk_base + ti * hd, sk_base + ti);
                        basinkv_quantize_vec_f16_int8(v_src, D, hv_base + ti * hd, sv_base + ti);
                    }
                }
            }
            st.host_valid_rows = first;
        }
    }

    // Scatter all `count` packed rows directly into cold host KV (zero double-quantization)
    for (int32_t r = 0; r < count; ++r) {
        const int32_t log_row = first + r;
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        const uint8_t* rp = src_host + static_cast<size_t>(r) * row_b;
        for (int32_t h = 0; h < H; ++h) {
            size_t bidx = 0;
            if (!impl_->host_block_index(st, h, blk, bidx))
                throw std::logic_error("BasinKV: import_rows_packed missing block " + std::to_string(blk));
            const size_t ti   = bidx * static_cast<size_t>(B) + static_cast<size_t>(off);
            std::memcpy(hk_base + ti * hd, rp + k_q_off + static_cast<size_t>(h) * hd, hd);
            std::memcpy(hv_base + ti * hd, rp + v_q_off + static_cast<size_t>(h) * hd, hd);
            std::memcpy(sk_base + ti, rp + k_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
            std::memcpy(sv_base + ti, rp + v_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
        }
    }

    // Rebuild GPU block summary index (Quest or Sphere) for all newly completed blocks [start_blk .. end_full_blks)
    if (end_full_blks > start_blk && impl_->cfg.layer_has_summary(layer)) {
        const int32_t n_new_blks = end_full_blks - start_blk;
        const int32_t max_chunk_blks = std::max<int32_t>(1, 2048 / B);
        const int32_t chunk_blks = std::min<int32_t>(n_new_blks, max_chunk_blks);
        const size_t  chunk_rows = static_cast<size_t>(chunk_blks) * static_cast<size_t>(B);
        const size_t  f16_bytes  = chunk_rows * static_cast<size_t>(row_elems) * sizeof(half);
        const size_t  f32_bytes  = chunk_rows * static_cast<size_t>(row_elems) * sizeof(float);

        half  *tmp_k_f16 = nullptr, *tmp_v_f16 = nullptr;
        float *tmp_k_f32 = nullptr;
        try {
            bck(cudaMalloc(&tmp_k_f16, f16_bytes), "import_packed tmp_k_f16");
            bck(cudaMalloc(&tmp_v_f16, f16_bytes), "import_packed tmp_v_f16");
            bck(cudaMalloc(&tmp_k_f32, f32_bytes), "import_packed tmp_k_f32");
            for (int32_t blk = start_blk; blk < end_full_blks; blk += chunk_blks) {
                const int32_t nb = std::min(end_full_blks - blk, chunk_blks);
                const int32_t n_rows = nb * B;
                const int64_t elems  = static_cast<int64_t>(n_rows) * row_elems;
                impl_->materialize_from_host_f16(st, blk * B, n_rows, tmp_k_f16, tmp_v_f16, ms);
                f16_to_f32_kernel<<<static_cast<unsigned>((elems + 255) / 256), 256, 0, ms>>>(tmp_k_f16, tmp_k_f32, elems);
                bck(cudaGetLastError(), "import_packed f16_to_f32");
                impl_->launch_seal_prefill_blocks(st, tmp_k_f32, nullptr, blk, nb, 0, ms, /*write_host=*/false);
            }
            bck(cudaStreamSynchronize(ms), "import_packed seal sync");
        } catch (...) {
            (void) cudaStreamSynchronize(ms);
            if (tmp_k_f32) (void) cudaFree(tmp_k_f32);
            if (tmp_v_f16) (void) cudaFree(tmp_v_f16);
            if (tmp_k_f16) (void) cudaFree(tmp_k_f16);
            throw;
        }
        (void) cudaFree(tmp_k_f32);
        (void) cudaFree(tmp_v_f16);
        (void) cudaFree(tmp_k_f16);
    }

    // Update GPU hot slab, page tables, tail extrema, and device scalars
    const bool is_q8_hot = impl_->cfg.hot_is_q8();
    if (end_pos <= W * B) {
        if (is_q8_hot) {
            impl_->materialize_from_host_to_hot_q8(st, first, count, first, ms);
            if (open_rem > 0) {
                const int32_t rem  = B - open_rem;
                const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
                zero_q8_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                    static_cast<int64_t>(end_pos), rem, row_elems);
                bck(cudaGetLastError(), "import_packed short zero tail q8");
            }
        } else {
            const size_t dst_off = static_cast<size_t>(first) * static_cast<size_t>(row_elems);
            impl_->materialize_from_host_f16(st, first, count, st.hot_k + dst_off, st.hot_v + dst_off, ms);
            if (open_rem > 0) {
                const int32_t rem  = B - open_rem;
                const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
                zero_f16_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.hot_v, static_cast<int64_t>(end_pos), rem, row_elems);
                bck(cudaGetLastError(), "import_packed short zero tail");
            }
        }
        const int32_t n_blks = (end_pos + B - 1) / B;
        std::vector<int32_t> g2c(static_cast<size_t>(H) * W, -1);
        std::vector<int32_t> c2g(static_cast<size_t>(H) * M, -1);
        std::vector<int64_t> lrs(static_cast<size_t>(H) * W, st.step);
        for (int32_t h = 0; h < H; ++h) {
            for (int32_t b = 0; b < n_blks; ++b) {
                g2c[static_cast<size_t>(h) * W + b] = b;
                c2g[static_cast<size_t>(h) * M + b] = b;
            }
        }
        bck(cudaMemcpyAsync(st.gpu_to_cpu, g2c.data(), g2c.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "import_packed short g2c");
        bck(cudaMemcpyAsync(st.cpu_to_gpu, c2g.data(), c2g.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "import_packed short c2g");
        bck(cudaMemcpyAsync(st.last_selected_step, lrs.data(), lrs.size() * sizeof(int64_t), cudaMemcpyHostToDevice, ms), "import_packed short lrs");
        if (st.tail_k_min != nullptr) {
            const int32_t last_blk = (end_pos - 1) / B;
            const int32_t valid_in_last = (open_rem > 0) ? open_rem : B;
            const int64_t tot = static_cast<int64_t>(H) * D;
            if (is_q8_hot) {
                recompute_tail_extrema_q8_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max, H, B, D, last_blk, valid_in_last);
            } else {
                recompute_tail_extrema_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.tail_k_min, st.tail_k_max, H, B, D, last_blk, valid_in_last);
            }
            bck(cudaGetLastError(), "import_packed short tail extrema");
        }
        set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, end_pos, st.d_step, st.step,
                                            st.d_eff_pos, static_cast<long long>(end_pos - 1));
        bck(cudaGetLastError(), "import_packed short scalars");
        bck(cudaStreamSynchronize(ms), "import_packed short sync");
        st.seq_len = end_pos;
        st.flushed_blks = end_full_blks;
        st.host_valid_rows = end_pos;
    } else if (st.seq_len > W * B && (first % B) != 0 && start_blk == end_full_blks && open_rem > 0) {
        const int32_t tslot = impl_->cfg.tail_slot();
        const int64_t dst_row0 = static_cast<int64_t>(tslot) * B + (first % B);
        const int32_t rem  = B - open_rem;
        const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
        if (is_q8_hot) {
            impl_->materialize_from_host_to_hot_q8(st, first, count, dst_row0, ms);
            zero_q8_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                static_cast<int64_t>(tslot) * B + open_rem, rem, row_elems);
        } else {
            const size_t dst_off = static_cast<size_t>(dst_row0) * static_cast<size_t>(row_elems);
            impl_->materialize_from_host_f16(st, first, count, st.hot_k + dst_off, st.hot_v + dst_off, ms);
            zero_f16_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                st.hot_k, st.hot_v, static_cast<int64_t>(tslot) * B + open_rem, rem, row_elems);
        }
        if (st.tail_k_min != nullptr) {
            const int64_t tot = static_cast<int64_t>(H) * D;
            if (is_q8_hot) {
                recompute_tail_extrema_q8_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max, H, B, D, tslot, open_rem);
            } else {
                recompute_tail_extrema_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.tail_k_min, st.tail_k_max, H, B, D, tslot, open_rem);
            }
        }
        const long long eff = static_cast<long long>(W - 1) * B + (open_rem - 1);
        set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, end_pos, st.d_step, st.step, st.d_eff_pos, eff);
        bck(cudaGetLastError(), "import_packed intra-tail");
        bck(cudaStreamSynchronize(ms), "import_packed intra-tail sync");
        st.seq_len = end_pos;
        st.host_valid_rows = end_pos;
    } else {
        const int32_t tslot = impl_->cfg.tail_slot();
        if (open_rem > 0) {
            if (is_q8_hot) {
                impl_->materialize_from_host_to_hot_q8(st, end_full_blks * B, open_rem,
                                                       static_cast<int64_t>(tslot) * B, ms);
            } else {
                const size_t dst_off = static_cast<size_t>(tslot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                impl_->materialize_from_host_f16(st, end_full_blks * B, open_rem,
                                                 st.hot_k + dst_off, st.hot_v + dst_off, ms);
            }
        }
        impl_->rebuild_hot_slab_for_len(slot, end_pos, /*preserve_sparse=*/true,
                                        (open_rem > 0) ? tslot : -1, ms);
        bck(cudaStreamSynchronize(ms), "import_packed sparse sync");
        st.host_valid_rows = end_pos;
    }
}
void BasinKvPool::import_rows_packed(int32_t layer, const uint8_t* src_host,
                                     int32_t first, int32_t count, void* main_stream) {
    import_rows_seq_packed(0, layer, src_host, first, count, main_stream);
}

// ---- Test & diagnostic helpers ----

void BasinKvPool::score_layer_seq_f32(int32_t seq, int32_t layer, const float* q_f32, float* scores_out_dev, void* stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready_seq(seq, layer, stream);
    impl_->sync_layer_if_dirty(slot, s);
    const LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    const int32_t nb = (st.seq_len + impl_->cfg.block_size - 1) / impl_->cfg.block_size;
    const int32_t elig_end = std::min<int32_t>(impl_->cfg.max_blocks(), std::max<int32_t>(0, nb - impl_->cfg.local_blocks));
    impl_->launch_score(slot, q_f32, scores_out_dev, impl_->cfg.sink_blocks, elig_end, nullptr, s);
}
void BasinKvPool::score_layer_f32(int32_t layer, const float* q_f32, float* scores_out_dev, void* stream) {
    score_layer_seq_f32(0, layer, q_f32, scores_out_dev, stream);
}

void BasinKvPool::run_select_from_scores_seq(int32_t seq, int32_t layer, const float* scores_dev,
                                             int32_t elig_start, int32_t elig_end, int64_t step,
                                             int32_t cap_override, void* stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready_seq(seq, layer, stream);
    LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : impl_->cfg.transfer_cap;
    topk_evict_rebind_kernel<<<static_cast<unsigned>(impl_->cfg.n_head_kv), 256, 0, s>>>(
        scores_dev, st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
        st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid, st.admitted_counter,
        impl_->cfg.n_head_kv, impl_->cfg.max_blocks(), impl_->cfg.resident_blocks(),
        impl_->cfg.block_size, impl_->cfg.local_blocks, impl_->cfg.sink_blocks,
        impl_->cfg.local_slot_start(), elig_start, elig_end,
        nullptr, nullptr, eff_cap, step, impl_->cfg.successor_cofetch);
    bck(cudaGetLastError(), "run_select_from_scores");
}
void BasinKvPool::run_select_from_scores(int32_t layer, const float* scores_dev,
                                         int32_t elig_start, int32_t elig_end, int64_t step,
                                         int32_t cap_override, void* stream) {
    run_select_from_scores_seq(0, layer, scores_dev, elig_start, elig_end, step, cap_override, stream);
}

void BasinKvPool::read_page_tables_seq(int32_t seq, int32_t layer, std::vector<int32_t>& gpu_to_cpu,
                                       std::vector<int32_t>& cpu_to_gpu, void* stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready_seq(seq, layer, stream);
    const LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    gpu_to_cpu.resize(static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.resident_blocks());
    cpu_to_gpu.resize(static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.max_blocks());
    bck(cudaMemcpyAsync(gpu_to_cpu.data(), st.gpu_to_cpu, gpu_to_cpu.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "read g2c");
    bck(cudaMemcpyAsync(cpu_to_gpu.data(), st.cpu_to_gpu, cpu_to_gpu.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "read c2g");
    bck(cudaStreamSynchronize(s), "read_page_tables sync");
}
void BasinKvPool::read_page_tables(int32_t layer, std::vector<int32_t>& gpu_to_cpu,
                                   std::vector<int32_t>& cpu_to_gpu, void* stream) {
    read_page_tables_seq(0, layer, gpu_to_cpu, cpu_to_gpu, stream);
}

void BasinKvPool::read_quest_index_seq(int32_t seq, int32_t layer, std::vector<int8_t>& k_min, std::vector<int8_t>& k_max,
                                       std::vector<float>& k_min_scale, std::vector<float>& k_max_scale, void* stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (impl_->cfg.index_mode != BasinIndexMode::kQuestInt8)
        throw std::logic_error("BasinKV: read_quest_index called in non-Quest mode");
    if (!impl_->layers[static_cast<size_t>(slot)].idx_k_min)
        throw std::logic_error("BasinKV: read_quest_index on a layer without a block summary index");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready_seq(seq, layer, stream);
    const LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    const size_t hm = static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.max_blocks();
    k_min.resize(hm * impl_->cfg.head_dim);
    k_max.resize(hm * impl_->cfg.head_dim);
    k_min_scale.resize(hm);
    k_max_scale.resize(hm);
    bck(cudaMemcpyAsync(k_min.data(), st.idx_k_min, k_min.size(), cudaMemcpyDeviceToHost, s), "read idx_k_min");
    bck(cudaMemcpyAsync(k_max.data(), st.idx_k_max, k_max.size(), cudaMemcpyDeviceToHost, s), "read idx_k_max");
    bck(cudaMemcpyAsync(k_min_scale.data(), st.idx_smin, hm * sizeof(float), cudaMemcpyDeviceToHost, s), "read idx_smin");
    bck(cudaMemcpyAsync(k_max_scale.data(), st.idx_smax, hm * sizeof(float), cudaMemcpyDeviceToHost, s), "read idx_smax");
    bck(cudaStreamSynchronize(s), "read_quest_index sync");
}
void BasinKvPool::read_quest_index(int32_t layer, std::vector<int8_t>& k_min, std::vector<int8_t>& k_max,
                                   std::vector<float>& k_min_scale, std::vector<float>& k_max_scale, void* stream) {
    read_quest_index_seq(0, layer, k_min, k_max, k_min_scale, k_max_scale, stream);
}

void BasinKvPool::read_sphere_index_seq(int32_t seq, int32_t layer, std::vector<uint8_t>& packed, std::vector<float>& scale,
                                        std::vector<uint16_t>& radii_f16, void* stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    if (impl_->cfg.index_mode != BasinIndexMode::kSphereInt4)
        throw std::logic_error("BasinKV: read_sphere_index called in non-Sphere mode");
    if (!impl_->layers[static_cast<size_t>(slot)].sphere_packed)
        throw std::logic_error("BasinKV: read_sphere_index on a layer without a block summary index");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready_seq(seq, layer, stream);
    const LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    const size_t hm = static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.max_blocks();
    packed.resize(hm * (impl_->cfg.head_dim / 2));
    scale.resize(hm);
    radii_f16.resize(hm * 2);
    bck(cudaMemcpyAsync(packed.data(), st.sphere_packed, packed.size(), cudaMemcpyDeviceToHost, s), "read sphere_packed");
    bck(cudaMemcpyAsync(scale.data(), st.sphere_scale, hm * sizeof(float), cudaMemcpyDeviceToHost, s), "read sphere_scale");
    bck(cudaMemcpyAsync(radii_f16.data(), st.sphere_radii, hm * 2 * sizeof(uint16_t), cudaMemcpyDeviceToHost, s), "read sphere_radii");
    bck(cudaStreamSynchronize(s), "read_sphere_index sync");
}
void BasinKvPool::read_sphere_index(int32_t layer, std::vector<uint8_t>& packed, std::vector<float>& scale,
                                    std::vector<uint16_t>& radii_f16, void* stream) {
    read_sphere_index_seq(0, layer, packed, scale, radii_f16, stream);
}

uint64_t BasinKvPool::read_admitted_count_seq(int32_t seq, int32_t layer, void* stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready_seq(seq, layer, stream);
    uint64_t val = 0;
    bck(cudaMemcpyAsync(&val, impl_->layers[static_cast<size_t>(slot)].admitted_counter,
                        sizeof(uint64_t), cudaMemcpyDeviceToHost, s), "read admitted_counter");
    bck(cudaStreamSynchronize(s), "read_admitted_count sync");
    return val;
}
uint64_t BasinKvPool::read_admitted_count(int32_t layer, void* stream) {
    return read_admitted_count_seq(0, layer, stream);
}

// ---- Direct CoW Shared-Prefix Snapshot API ----

uint64_t BasinKvPool::capture_prefix_cow(int32_t src_seq, int32_t prefix_len, void* main_stream) {
    impl_->validate_seq(src_seq);
    if (!impl_->is_paged) return 0;
    if (prefix_len <= 0 || prefix_len > impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV: capture_prefix_cow prefix_len out of range");

    ScopedDevice dev(impl_->cfg.device_id);
    const cudaStream_t ms = to_stream(main_stream);
    impl_->sync_seqs_if_dirty(&src_seq, 1, ms);
    impl_->sync_pool_if_dirty(ms, /*throw_on_oom=*/true);

    const int32_t L = impl_->cfg.n_layers;
    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t B = impl_->cfg.block_size;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t M = impl_->cfg.max_blocks();
    const bool is_sphere = (impl_->cfg.index_mode == BasinIndexMode::kSphereInt4);
    const size_t row_elems = static_cast<size_t>(H) * static_cast<size_t>(D);

    BasinPrefixSnapshot snap;
    snap.prefix_len = prefix_len;
    snap.layer_len.assign(static_cast<size_t>(L), 0);
    snap.phys_blocks.resize(static_cast<size_t>(L));
    snap.open_tail_k.resize(static_cast<size_t>(L));
    snap.open_tail_v.resize(static_cast<size_t>(L));
    if (is_sphere) {
        snap.sp_packed.resize(static_cast<size_t>(L));
        snap.sp_scale.resize(static_cast<size_t>(L));
        snap.sp_radii.resize(static_cast<size_t>(L));
    } else {
        snap.q_kmin.resize(static_cast<size_t>(L));
        snap.q_kmax.resize(static_cast<size_t>(L));
        snap.q_smin.resize(static_cast<size_t>(L));
        snap.q_smax.resize(static_cast<size_t>(L));
    }

    // Build snapshot entirely before committing refcount increments (zero leak on exception).
    for (int32_t l = 0; l < L; ++l) {
        wait_layer_ready_seq(src_seq, l, main_stream);
        const int32_t slot = impl_->slot_index(src_seq, l);
        LayerState& st = impl_->layers[static_cast<size_t>(slot)];
        impl_->ensure_completed_tail_flushed(st, ms);

        const int32_t eff_len = std::min(st.seq_len, prefix_len);
        snap.layer_len[static_cast<size_t>(l)] = eff_len;
        if (eff_len <= 0) continue;

        const int32_t full_blks = eff_len / B;
        const int32_t open_rem  = eff_len % B;

        if (full_blks > 0) {
            snap.phys_blocks[static_cast<size_t>(l)].resize(static_cast<size_t>(full_blks), -1);
            for (int32_t b = 0; b < full_blks; ++b) {
                const int32_t phys = st.h_block_table[static_cast<size_t>(b)];
                if (phys < 0 || phys >= impl_->pool_cap)
                    throw std::logic_error("BasinKV: capture_prefix_cow missing physical block " + std::to_string(b));
                snap.phys_blocks[static_cast<size_t>(l)][static_cast<size_t>(b)] = phys;
            }
            if (impl_->cfg.layer_has_summary(l)) {
                const size_t fb = static_cast<size_t>(full_blks);
                if (is_sphere) {
                    const size_t pd = static_cast<size_t>(D / 2);
                    auto& pk = snap.sp_packed[static_cast<size_t>(l)];
                    auto& sc = snap.sp_scale[static_cast<size_t>(l)];
                    auto& rd = snap.sp_radii[static_cast<size_t>(l)];
                    pk.resize(static_cast<size_t>(H) * fb * pd);
                    sc.resize(static_cast<size_t>(H) * fb);
                    rd.resize(static_cast<size_t>(H) * fb * 2u);
                    for (int32_t h = 0; h < H; ++h) {
                        const size_t src_hm = static_cast<size_t>(h) * static_cast<size_t>(M);
                        const size_t dst_hf = static_cast<size_t>(h) * fb;
                        bck(cudaMemcpyAsync(pk.data() + dst_hf * pd, st.sphere_packed + src_hm * pd,
                                            fb * pd, cudaMemcpyDeviceToHost, ms), "cow cap sp_packed");
                        bck(cudaMemcpyAsync(sc.data() + dst_hf, st.sphere_scale + src_hm,
                                            fb * sizeof(float), cudaMemcpyDeviceToHost, ms), "cow cap sp_scale");
                        bck(cudaMemcpyAsync(rd.data() + dst_hf * 2u, st.sphere_radii + src_hm * 2u,
                                            fb * 2u * sizeof(uint16_t), cudaMemcpyDeviceToHost, ms), "cow cap sp_radii");
                    }
                    snap.index_bytes += pk.size() + sc.size() * sizeof(float) + rd.size() * sizeof(uint16_t);
                } else {
                    auto& mn  = snap.q_kmin[static_cast<size_t>(l)];
                    auto& mx  = snap.q_kmax[static_cast<size_t>(l)];
                    auto& smn = snap.q_smin[static_cast<size_t>(l)];
                    auto& smx = snap.q_smax[static_cast<size_t>(l)];
                    mn.resize(static_cast<size_t>(H) * fb * static_cast<size_t>(D));
                    mx.resize(static_cast<size_t>(H) * fb * static_cast<size_t>(D));
                    smn.resize(static_cast<size_t>(H) * fb);
                    smx.resize(static_cast<size_t>(H) * fb);
                    for (int32_t h = 0; h < H; ++h) {
                        const size_t src_hm = static_cast<size_t>(h) * static_cast<size_t>(M);
                        const size_t dst_hf = static_cast<size_t>(h) * fb;
                        bck(cudaMemcpyAsync(mn.data() + dst_hf * static_cast<size_t>(D),
                                            st.idx_k_min + src_hm * static_cast<size_t>(D),
                                            fb * static_cast<size_t>(D), cudaMemcpyDeviceToHost, ms), "cow cap q_kmin");
                        bck(cudaMemcpyAsync(mx.data() + dst_hf * static_cast<size_t>(D),
                                            st.idx_k_max + src_hm * static_cast<size_t>(D),
                                            fb * static_cast<size_t>(D), cudaMemcpyDeviceToHost, ms), "cow cap q_kmax");
                        bck(cudaMemcpyAsync(smn.data() + dst_hf, st.idx_smin + src_hm,
                                            fb * sizeof(float), cudaMemcpyDeviceToHost, ms), "cow cap q_smin");
                        bck(cudaMemcpyAsync(smx.data() + dst_hf, st.idx_smax + src_hm,
                                            fb * sizeof(float), cudaMemcpyDeviceToHost, ms), "cow cap q_smax");
                    }
                    snap.index_bytes += mn.size() + mx.size() + smn.size() * sizeof(float) + smx.size() * sizeof(float);
                }
            }
        }

        if (open_rem > 0) {
            const size_t n_halves = static_cast<size_t>(open_rem) * row_elems;
            snap.open_tail_k[static_cast<size_t>(l)].resize(n_halves);
            snap.open_tail_v[static_cast<size_t>(l)].resize(n_halves);
            if (full_blks < st.flushed_blks) {
                export_rows_seq_f16(src_seq, l, full_blks * B, open_rem,
                                    snap.open_tail_k[static_cast<size_t>(l)].data(),
                                    snap.open_tail_v[static_cast<size_t>(l)].data(), main_stream);
            } else {
                const int32_t tslot = (st.seq_len <= W * B) ? full_blks : impl_->cfg.tail_slot();
                const size_t src_off = static_cast<size_t>(tslot) * static_cast<size_t>(B) * row_elems;
                if (impl_->cfg.hot_is_q8()) {
                    const size_t row_scales = row_elems >> 5;
                    const size_t sc_off = static_cast<size_t>(tslot) * static_cast<size_t>(B) * row_scales;
                    const size_t n_sc = static_cast<size_t>(open_rem) * row_scales;
                    std::vector<int8_t>   qk(n_halves), qv(n_halves);
                    std::vector<uint16_t> sk(n_sc), sv(n_sc);
                    bck(cudaMemcpyAsync(qk.data(), st.hot_k_q8 + src_off, n_halves, cudaMemcpyDeviceToHost, ms), "cow cap tail k_q8");
                    bck(cudaMemcpyAsync(qv.data(), st.hot_v_q8 + src_off, n_halves, cudaMemcpyDeviceToHost, ms), "cow cap tail v_q8");
                    bck(cudaMemcpyAsync(sk.data(), st.hot_k_scale + sc_off, n_sc * sizeof(uint16_t), cudaMemcpyDeviceToHost, ms), "cow cap tail ks");
                    bck(cudaMemcpyAsync(sv.data(), st.hot_v_scale + sc_off, n_sc * sizeof(uint16_t), cudaMemcpyDeviceToHost, ms), "cow cap tail vs");
                    bck(cudaStreamSynchronize(ms), "cow cap tail q8 sync");
                    basinkv_dequant_q8_rows_to_f16(qk.data(), sk.data(), open_rem, H, D,
                                                   snap.open_tail_k[static_cast<size_t>(l)].data());
                    basinkv_dequant_q8_rows_to_f16(qv.data(), sv.data(), open_rem, H, D,
                                                   snap.open_tail_v[static_cast<size_t>(l)].data());
                } else {
                    bck(cudaMemcpyAsync(snap.open_tail_k[static_cast<size_t>(l)].data(),
                                        st.hot_k + src_off, n_halves * sizeof(uint16_t),
                                        cudaMemcpyDeviceToHost, ms), "cow cap tail k");
                    bck(cudaMemcpyAsync(snap.open_tail_v[static_cast<size_t>(l)].data(),
                                        st.hot_v + src_off, n_halves * sizeof(uint16_t),
                                        cudaMemcpyDeviceToHost, ms), "cow cap tail v");
                }
            }
            snap.index_bytes += 2u * n_halves * sizeof(uint16_t);
        }
    }
    bck(cudaStreamSynchronize(ms), "capture_prefix_cow sync");

    // Atomic no-throw commit: bump refcounts, insert snapshot, and upload updated refcounts to GPU.
    const uint64_t id = ++impl_->next_prefix_id;
    snap.id = id;
    snap.lru_tick = ++impl_->prefix_lru_clock;
    for (const auto& layer_blks : snap.phys_blocks) {
        for (int32_t phys : layer_blks) {
            if (phys >= 0) impl_->incref_phys_block_synced(phys);
        }
    }
    impl_->prefix_snapshots.emplace(id, std::move(snap));
    impl_->upload_pool_meta(ms);
    return id;
}

bool BasinKvPool::mount_prefix_cow(uint64_t snapshot_id, int32_t dst_seq, int32_t target_len, void* main_stream) {
    impl_->validate_seq(dst_seq);
    if (!impl_->is_paged || snapshot_id == 0) return false;
    auto it = impl_->prefix_snapshots.find(snapshot_id);
    if (it == impl_->prefix_snapshots.end()) return false;

    BasinPrefixSnapshot& snap = it->second;
    snap.lru_tick = ++impl_->prefix_lru_clock;

    ScopedDevice dev(impl_->cfg.device_id);
    const cudaStream_t ms = to_stream(main_stream);
    impl_->sync_seqs_if_dirty(&dst_seq, 1, ms);
    impl_->sync_pool_if_dirty(ms, /*throw_on_oom=*/true);

    const int32_t L = impl_->cfg.n_layers;
    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t B = impl_->cfg.block_size;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t M = impl_->cfg.max_blocks();
    const bool is_sphere = (impl_->cfg.index_mode == BasinIndexMode::kSphereInt4);
    const size_t row_elems = static_cast<size_t>(H) * static_cast<size_t>(D);

    for (int32_t l = 0; l < L; ++l) {
        wait_layer_ready_seq(dst_seq, l, main_stream);
        const int32_t dst_slot = impl_->slot_index(dst_seq, l);
        LayerState& dst = impl_->layers[static_cast<size_t>(dst_slot)];

        const int32_t snap_len = snap.layer_len[static_cast<size_t>(l)];
        const int32_t eff_len  = (target_len >= 0) ? std::min(target_len, snap_len) : snap_len;
        if (eff_len <= 0) {
            reset_layer_seq(dst_seq, l, main_stream);
            continue;
        }

        const int32_t full_blks = eff_len / B;
        const int32_t open_rem  = eff_len % B;
        const int32_t target_tail_slot = (eff_len <= W * B) ? full_blks : impl_->cfg.tail_slot();

        // Release dst's old physical blocks, then mount snap's shared blocks (zero allocs!).
        (void) impl_->release_block_table_range(dst, 0, M, ms, /*upload_now=*/false);
        const auto& src_blks = snap.phys_blocks[static_cast<size_t>(l)];
        for (int32_t b = 0; b < full_blks; ++b) {
            const int32_t phys = src_blks[static_cast<size_t>(b)];
            dst.h_block_table[static_cast<size_t>(b)] = phys;
            impl_->incref_phys_block_synced(phys);
        }
        impl_->upload_block_table(dst, ms);

        // Restore compact GPU index for [0..full_blks-1] directly (zero GPU dequant/rebuild).
        if (full_blks > 0 && impl_->cfg.layer_has_summary(l)) {
            const size_t fb = static_cast<size_t>(full_blks);
            const size_t snap_fb = src_blks.size();
            if (is_sphere) {
                const size_t pd = static_cast<size_t>(D / 2);
                const auto& pk = snap.sp_packed[static_cast<size_t>(l)];
                const auto& sc = snap.sp_scale[static_cast<size_t>(l)];
                const auto& rd = snap.sp_radii[static_cast<size_t>(l)];
                for (int32_t h = 0; h < H; ++h) {
                    const size_t dst_hm = static_cast<size_t>(h) * static_cast<size_t>(M);
                    const size_t src_hf = static_cast<size_t>(h) * snap_fb;
                    bck(cudaMemcpyAsync(dst.sphere_packed + dst_hm * pd, pk.data() + src_hf * pd,
                                        fb * pd, cudaMemcpyHostToDevice, ms), "cow mount sp_packed");
                    bck(cudaMemcpyAsync(dst.sphere_scale + dst_hm, sc.data() + src_hf,
                                        fb * sizeof(float), cudaMemcpyHostToDevice, ms), "cow mount sp_scale");
                    bck(cudaMemcpyAsync(dst.sphere_radii + dst_hm * 2u, rd.data() + src_hf * 2u,
                                        fb * 2u * sizeof(uint16_t), cudaMemcpyHostToDevice, ms), "cow mount sp_radii");
                }
            } else {
                const auto& mn  = snap.q_kmin[static_cast<size_t>(l)];
                const auto& mx  = snap.q_kmax[static_cast<size_t>(l)];
                const auto& smn = snap.q_smin[static_cast<size_t>(l)];
                const auto& smx = snap.q_smax[static_cast<size_t>(l)];
                for (int32_t h = 0; h < H; ++h) {
                    const size_t dst_hm = static_cast<size_t>(h) * static_cast<size_t>(M);
                    const size_t src_hf = static_cast<size_t>(h) * snap_fb;
                    bck(cudaMemcpyAsync(dst.idx_k_min + dst_hm * static_cast<size_t>(D),
                                        mn.data() + src_hf * static_cast<size_t>(D),
                                        fb * static_cast<size_t>(D), cudaMemcpyHostToDevice, ms), "cow mount q_kmin");
                    bck(cudaMemcpyAsync(dst.idx_k_max + dst_hm * static_cast<size_t>(D),
                                        mx.data() + src_hf * static_cast<size_t>(D),
                                        fb * static_cast<size_t>(D), cudaMemcpyHostToDevice, ms), "cow mount q_kmax");
                    bck(cudaMemcpyAsync(dst.idx_smin + dst_hm, smn.data() + src_hf,
                                        fb * sizeof(float), cudaMemcpyHostToDevice, ms), "cow mount q_smin");
                    bck(cudaMemcpyAsync(dst.idx_smax + dst_hm, smx.data() + src_hf,
                                        fb * sizeof(float), cudaMemcpyHostToDevice, ms), "cow mount q_smax");
                }
            }
        }

        // Restore <= B-1 open-tail rows into target_tail_slot before rebuilding hot slab.
        if (open_rem > 0) {
            const size_t dst_off = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * row_elems;
            if (full_blks < static_cast<int32_t>(src_blks.size())) {
                const int32_t borrow_phys = src_blks[static_cast<size_t>(full_blks)];
                dst.h_block_table[static_cast<size_t>(full_blks)] = borrow_phys;
                bck(cudaMemcpyAsync(dst.d_block_table + full_blks, &borrow_phys, sizeof(int32_t),
                                    cudaMemcpyHostToDevice, ms), "cow mount borrow phys");
                if (impl_->cfg.hot_is_q8()) {
                    impl_->materialize_from_host_to_hot_q8(dst, full_blks * B, open_rem,
                                                           static_cast<int64_t>(target_tail_slot) * B, ms);
                } else {
                    impl_->materialize_from_host_f16(dst, full_blks * B, open_rem,
                                                     dst.hot_k + dst_off, dst.hot_v + dst_off, ms);
                    bck(cudaStreamSynchronize(ms), "cow mount partial tail sync");
                }
                const int32_t neg1 = -1;
                dst.h_block_table[static_cast<size_t>(full_blks)] = neg1;
                bck(cudaMemcpyAsync(dst.d_block_table + full_blks, &neg1, sizeof(int32_t),
                                    cudaMemcpyHostToDevice, ms), "cow mount unborrow phys");
            } else if (impl_->cfg.hot_is_q8()) {
                const size_t row_scales = row_elems >> 5;
                const size_t n_c = static_cast<size_t>(open_rem) * row_elems;
                const size_t n_s = static_cast<size_t>(open_rem) * row_scales;
                const size_t sc_dst_off = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * row_scales;
                std::vector<int8_t>   qk(n_c), qv(n_c);
                std::vector<uint16_t> sk(n_s), sv(n_s);
                basinkv_quantize_f16_rows_to_q8(snap.open_tail_k[static_cast<size_t>(l)].data(),
                                                open_rem, H, D, qk.data(), sk.data());
                basinkv_quantize_f16_rows_to_q8(snap.open_tail_v[static_cast<size_t>(l)].data(),
                                                open_rem, H, D, qv.data(), sv.data());
                bck(cudaMemcpyAsync(dst.hot_k_q8 + dst_off, qk.data(), n_c, cudaMemcpyHostToDevice, ms), "cow mount tail k_q8");
                bck(cudaMemcpyAsync(dst.hot_v_q8 + dst_off, qv.data(), n_c, cudaMemcpyHostToDevice, ms), "cow mount tail v_q8");
                bck(cudaMemcpyAsync(dst.hot_k_scale + sc_dst_off, sk.data(), n_s * sizeof(uint16_t), cudaMemcpyHostToDevice, ms), "cow mount tail ks");
                bck(cudaMemcpyAsync(dst.hot_v_scale + sc_dst_off, sv.data(), n_s * sizeof(uint16_t), cudaMemcpyHostToDevice, ms), "cow mount tail vs");
                bck(cudaStreamSynchronize(ms), "cow mount tail q8 sync");
            } else {
                const size_t n_halves = static_cast<size_t>(open_rem) * row_elems;
                bck(cudaMemcpyAsync(dst.hot_k + dst_off, snap.open_tail_k[static_cast<size_t>(l)].data(),
                                    n_halves * sizeof(uint16_t), cudaMemcpyHostToDevice, ms), "cow mount tail k");
                bck(cudaMemcpyAsync(dst.hot_v + dst_off, snap.open_tail_v[static_cast<size_t>(l)].data(),
                                    n_halves * sizeof(uint16_t), cudaMemcpyHostToDevice, ms), "cow mount tail v");
            }
        }

        dst.step = 0;
        bck(cudaMemsetAsync(dst.admitted_counter, 0, sizeof(uint64_t), ms), "cow mount reset admitted");
        impl_->rebuild_hot_slab_for_len(dst_slot, eff_len, /*preserve_sparse=*/false,
                                        open_rem > 0 ? target_tail_slot : -1, ms);
        dst.host_valid_rows = full_blks * B;
        dst.lookahead_pending = false;
        dst.device_state_dirty = false;
    }
    impl_->upload_pool_meta(ms);
    return true;
}

bool BasinKvPool::has_prefix_cow(uint64_t snapshot_id) const noexcept {
    if (!impl_ || !impl_->is_paged || snapshot_id == 0) return false;
    return impl_->prefix_snapshots.find(snapshot_id) != impl_->prefix_snapshots.end();
}

size_t BasinKvPool::prefix_cow_index_bytes(uint64_t snapshot_id) const noexcept {
    if (!impl_ || !impl_->is_paged || snapshot_id == 0) return 0u;
    auto it = impl_->prefix_snapshots.find(snapshot_id);
    return it != impl_->prefix_snapshots.end() ? it->second.index_bytes : 0u;
}

void BasinKvPool::release_prefix_cow(uint64_t snapshot_id, void* main_stream) {
    if (!impl_ || !impl_->initialized || !impl_->is_paged || snapshot_id == 0) return;
    auto it = impl_->prefix_snapshots.find(snapshot_id);
    if (it == impl_->prefix_snapshots.end()) return;
    ScopedDevice dev(impl_->cfg.device_id);
    const cudaStream_t ms = to_stream(main_stream);
    impl_->sync_pool_if_dirty(ms, /*throw_on_oom=*/false);
    for (const auto& layer_blks : it->second.phys_blocks) {
        for (int32_t phys : layer_blks) {
            if (phys >= 0) impl_->decref_phys_block_synced(phys);
        }
    }
    impl_->prefix_snapshots.erase(it);
    impl_->upload_pool_meta(ms);
}

bool BasinKvPool::evict_lru_prefix_cow(void* main_stream) {
    if (!impl_ || !impl_->initialized || !impl_->is_paged) return false;
    ScopedDevice dev(impl_->cfg.device_id);
    const cudaStream_t ms = to_stream(main_stream);
    impl_->sync_pool_if_dirty(ms, /*throw_on_oom=*/false);
    if (!impl_->evict_lru_prefix_cow_synced()) return false;
    impl_->upload_pool_meta(ms);
    return true;
}

BasinKvPool::PoolAccounting BasinKvPool::verify_pool_accounting(void* main_stream) {
    PoolAccounting acc;
    if (!impl_ || !impl_->initialized || !impl_->is_paged) {
        acc.consistent = true;
        return acc;
    }
    ScopedDevice dev(impl_->cfg.device_id);
    const cudaStream_t ms = to_stream(main_stream);
    bck(cudaStreamSynchronize(ms), "verify_pool_accounting(main)");
    if (impl_->bg_stream) bck(cudaStreamSynchronize(impl_->bg_stream), "verify_pool_accounting(bg)");
    impl_->pull_pool_after_sync();

    const int32_t P = impl_->pool_cap;
    const int32_t M = impl_->cfg.max_blocks();
    acc.capacity = P;
    acc.free_blocks = impl_->h_free_top;
    acc.oom_flag = (impl_->h_pool_oom != 0);
    acc.live_prefixes = static_cast<int32_t>(impl_->prefix_snapshots.size());
    impl_->approx_free_blocks = acc.free_blocks;

    bool ok = (acc.free_blocks >= 0 && acc.free_blocks <= P);
    std::vector<int32_t> expected_ref(static_cast<size_t>(P), 0);
    for (const auto& st : impl_->layers) {
        for (int32_t b = 0; b < M; ++b) {
            const int32_t phys = st.h_block_table[static_cast<size_t>(b)];
            if (phys == -1) continue;
            if (phys < 0 || phys >= P) { ok = false; continue; }
            ++expected_ref[static_cast<size_t>(phys)];
            ++acc.seq_refs;
        }
    }
    for (const auto& [id, snap] : impl_->prefix_snapshots) {
        (void) id;
        for (const auto& lblks : snap.phys_blocks) {
            for (int32_t phys : lblks) {
                if (phys < 0 || phys >= P) { ok = false; continue; }
                ++expected_ref[static_cast<size_t>(phys)];
                ++acc.prefix_refs;
            }
        }
    }
    std::vector<uint8_t> in_free(static_cast<size_t>(P), 0);
    if (acc.free_blocks >= 0 && acc.free_blocks <= P) {
        for (int32_t i = 0; i < acc.free_blocks; ++i) {
            const int32_t phys = impl_->h_free_stack[static_cast<size_t>(i)];
            if (phys < 0 || phys >= P || in_free[static_cast<size_t>(phys)]) {
                ok = false;
            } else {
                in_free[static_cast<size_t>(phys)] = 1;
            }
        }
    }
    for (int32_t p = 0; p < P; ++p) {
        const int32_t rc = impl_->h_refcount[static_cast<size_t>(p)];
        if (rc != expected_ref[static_cast<size_t>(p)]) ok = false;
        if (rc > 0) {
            ++acc.used_blocks;
            acc.total_refs += rc;
            if (in_free[static_cast<size_t>(p)]) ok = false;
        } else if (rc == 0) {
            if (!in_free[static_cast<size_t>(p)]) ok = false;
        } else {
            ok = false;
        }
    }
    if (acc.free_blocks + acc.used_blocks != P) ok = false;
    acc.consistent = ok;
    return acc;
}

void BasinKvPool::read_block_table_seq(int32_t seq, int32_t layer, std::vector<int32_t>& block_table,
                                       void* main_stream) {
    const int32_t slot = impl_->slot_index(seq, layer);
    const int32_t M = impl_->cfg.max_blocks();
    block_table.assign(static_cast<size_t>(M), -1);
    if (!impl_->is_paged) return;
    ScopedDevice dev(impl_->cfg.device_id);
    const cudaStream_t ms = to_stream(main_stream);
    bck(cudaStreamSynchronize(ms), "read_block_table(main)");
    if (impl_->bg_stream) bck(cudaStreamSynchronize(impl_->bg_stream), "read_block_table(bg)");
    impl_->pull_pool_after_sync();
    const LayerState& st = impl_->layers[static_cast<size_t>(slot)];
    block_table = st.h_block_table;
}

}  // namespace strata::poly
