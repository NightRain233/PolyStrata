// src/poly/muse_kernels_attn.cu - Dedicated Muse Glimmer 1.5 CUDA/HIP attention and KV-store kernels:
//   - Multi-CTA ring and 2-segment CoW KV stores (FP16 & Q8_0)
//   - G=16 D=128 Flash128 prompt attention fallback + Flash128 V2 dispatch
//   - Split-K G=16 D=128 FlashDecoding (FP16, Q8_0, Q8_0 v2 2-stage cp.async)
//   - 2-segment KV CoW single-seq & multi-seq FlashDecoding
//
// Zero raw env reads: all switches read cuda_tier_query.hpp + C++ test overrides.
// SM-count gating uses cuda_detail::cuda_tier_muse_attn_high_sm() from cuda_tier_query.hpp
// (populated by cuda_hw_topo.cpp / sync_cuda_tier_raw_store()).
#include "muse_kernels.hpp"
#include "attn_flash128_v2.hpp"
#include "cuda_tier_query.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

#if defined(__linux__)
#include <unistd.h>
#endif

#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750)
#define STRATA_MUSE_MMA 0
#else
#define STRATA_MUSE_MMA 1
#endif

namespace strata::poly {
namespace {

constexpr int WARP = 32;
constexpr int FLASH128_WARPS = 8;
constexpr int kFlash128TokensG16 = FLASH128_WARPS;
constexpr int FLASH128_KEYS = 64;
constexpr int FLASH128_ROW = 128 + 8;
constexpr int FLASH128_SMEM = 2 * 2 * FLASH128_KEYS * FLASH128_ROW * int(sizeof(half));
constexpr int FLASH128_Q8_SMEM = 2 * FLASH128_KEYS * FLASH128_ROW * int(sizeof(half));

constexpr int FDEC128_WARPS = 8;
constexpr int FDEC128_KEYS = 32;
constexpr int FDEC128_ROW = 128 + 8;

inline cudaStream_t cs(void* stream) noexcept { return static_cast<cudaStream_t>(stream); }
inline int grid(size_t n, int block) noexcept { return int((n + size_t(block) - 1u) / size_t(block)); }

__device__ __forceinline__ int hip_xor_lane_i(int bits, int offset) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    if (offset == 1) return __builtin_amdgcn_mov_dpp(bits, 0xB1, 0xF, 0xF, false);
    if (offset == 2) return __builtin_amdgcn_mov_dpp(bits, 0x4E, 0xF, 0xF, false);
    if (offset == 4) return __builtin_amdgcn_update_dpp(bits, bits, 0x164, 0xF, 0xF, false);
    if (offset == 8) return __builtin_amdgcn_update_dpp(bits, bits, 0x168, 0xF, 0xF, false);
    if (offset == 16) return __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xFEDCBA98u, false, false);
    return __shfl_xor_sync(0xffffffffu, bits, offset, WARP);
#else
    return __shfl_xor_sync(0xffffffffu, bits, offset, WARP);
#endif
}

__device__ __forceinline__ float hip_xor_lane_f(float v, int offset) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    return __int_as_float(hip_xor_lane_i(__float_as_int(v), offset));
#else
    return __shfl_xor_sync(0xffffffffu, v, offset, WARP);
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
    for (int o = WARP / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, WARP);
    return x;
#endif
}

__device__ __forceinline__ float block_sum(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / WARP; ++k) s += part[k];
    __syncthreads();
    return s;
}

__device__ __forceinline__ float block_max(float x, float* part) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    x = fmaxf(x, hip_xor_lane_f(x, 1));
    x = fmaxf(x, hip_xor_lane_f(x, 2));
    x = fmaxf(x, hip_xor_lane_f(x, 4));
    x = fmaxf(x, hip_xor_lane_f(x, 8));
    x = fmaxf(x, hip_xor_lane_f(x, 16));
#else
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, WARP));
#endif
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float m = part[0];
    for (int k = 1; k < int(blockDim.x) / WARP; ++k) m = fmaxf(m, part[k]);
    __syncthreads();
    return m;
}

__device__ __forceinline__ float kv_q8_clamp_scale(float amax) {
    constexpr float kMaxScale = 515.5f;  // floor_fp16(65504.0f / 127.0f)
    if (!(amax > 0.0f)) return 0.0f;
    return fminf(amax / 127.0f, kMaxScale);
}
__device__ __forceinline__ uint16_t kv_q8_finite_hbits(uint16_t h) {
    return (h & 0x7c00u) == 0x7c00u ? 0u : h;
}
__device__ __forceinline__ __half kv_q8_finite_half(uint16_t h) {
    return __ushort_as_half(kv_q8_finite_hbits(h));
}
__device__ __forceinline__ float kv_q8_finite_f32(uint16_t h) {
    return __half2float(kv_q8_finite_half(h));
}
__device__ __forceinline__ int8_t kv_q8_quant_rint(float v, float id) {
    if (isnan(v)) return 0;
    float q = rintf(v * id);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    return (int8_t) q;
}

// ---- Multi-seq ring KV stores (CUDA + HIP) ----

__global__ void store_q8_rows_ring_kernel(const float* __restrict__ x, const RowCaches caches, int n, int rows, int nb,
                                          const long long* __restrict__ at, int ring) {
    const int gb = blockIdx.x * blockDim.x + threadIdx.x;
    if (gb >= nb * rows) return;
    const int trow = gb / nb, blk = gb % nb;
    long long row = at[2 * size_t(trow)];
    if (ring > 0) row %= ring;
    const float* xr = x + (size_t) trow * n + blk * 32;
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(xr[j]));
    const float d = kv_q8_clamp_scale(amax);
    const float id = d > 0.f ? 1.0f / d : 0.0f;
    const size_t rs = caches.rs ? caches.rs : (size_t) n;
    ((half*) caches.scales[trow])[(size_t) row * (rs / 32) + blk] = __float2half(d);
    int8_t* cr = caches.codes[trow] + (size_t) row * rs + blk * 32;
#pragma unroll
    for (int j = 0; j < 32; ++j) cr[j] = kv_q8_quant_rint(xr[j], id);
}

__global__ void store_f16_rows_ring_kernel(const float* __restrict__ x, const RowHalves caches, int n, int rows,
                                           const long long* __restrict__ at, int ring) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * rows) return;
    const int trow = i / n, col = i % n;
    long long row = at[2 * size_t(trow)];
    if (ring > 0) row %= ring;
    ((half*) caches.rows[trow])[(size_t) row * (size_t) n + (size_t) col] = __float2half(x[i]);
}

std::atomic<int> g_flash_dec_g16_override{-1};
std::atomic<int> g_muse_q8_decode_v2_override{-1};

#if STRATA_POLY_MUSE_CUDA_KERNELS

#if STRATA_MUSE_MMA
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, const half* p, bool trans) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    if (trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ uint32_t half2_bits(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void flash_copy(half* dst, const half* src, bool whole) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(whole ? 16 : 0));
#else
    *reinterpret_cast<uint4*>(dst) = whole ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void flash_copy_cg16(void* dst, const void* src, bool whole) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(whole ? 16 : 0));
#else
    *reinterpret_cast<uint4*>(dst) = whole ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void flash_copy_ca16(void* dst, const void* src, bool whole) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(whole ? 16 : 0));
#else
    *reinterpret_cast<uint4*>(dst) = whole ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void flash_copy_ca8(void* dst, const void* src, bool whole) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(whole ? 8 : 0));
#else
    *reinterpret_cast<uint2*>(dst) = whole ? *reinterpret_cast<const uint2*>(src) : make_uint2(0, 0);
#endif
}

__device__ __forceinline__ void flash_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int ahead> __device__ __forceinline__ void flash_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(ahead));
#endif
}

__device__ __forceinline__ uint4 dequant_i8x8_to_h2x4(uint2 u, float d) {
    const int8_t c0 = (int8_t) (u.x & 0xffu);
    const int8_t c1 = (int8_t) ((u.x >> 8) & 0xffu);
    const int8_t c2 = (int8_t) ((u.x >> 16) & 0xffu);
    const int8_t c3 = (int8_t) ((u.x >> 24) & 0xffu);
    const int8_t c4 = (int8_t) (u.y & 0xffu);
    const int8_t c5 = (int8_t) ((u.y >> 8) & 0xffu);
    const int8_t c6 = (int8_t) ((u.y >> 16) & 0xffu);
    const int8_t c7 = (int8_t) ((u.y >> 24) & 0xffu);
    return make_uint4(half2_bits((float) c0 * d, (float) c1 * d),
                      half2_bits((float) c2 * d, (float) c3 * d),
                      half2_bits((float) c4 * d, (float) c5 * d),
                      half2_bits((float) c6 * d, (float) c7 * d));
}

__device__ __forceinline__ uint4 dequant_i8x8_to_h2x4_fast(uint2 packed, uint16_t scale_bits) {
    const __half2 sc = __half2half2(kv_q8_finite_half(scale_bits));
    const __half2 off = __float2half2_rn(1152.0f);
    auto dec4 = [&](uint32_t v, uint32_t& out0, uint32_t& out1) {
        const uint32_t biased = v ^ 0x80808080u;
        const uint32_t lo = __byte_perm(biased, 0x64646464u, 0x4140);
        const uint32_t hi = __byte_perm(biased, 0x64646464u, 0x4342);
        const __half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&lo), off), sc);
        const __half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&hi), off), sc);
        out0 = *reinterpret_cast<const uint32_t*>(&h0);
        out1 = *reinterpret_cast<const uint32_t*>(&h1);
    };
    uint4 r;
    dec4(packed.x, r.x, r.y);
    dec4(packed.y, r.z, r.w);
    return r;
}
#endif  // STRATA_MUSE_MMA

// ---- 2-segment-safe KV store kernels ----

__global__ void store_f16_at_pfx_kernel(const float* __restrict__ x, half* __restrict__ cache, int n, int rows,
                                        const long long* __restrict__ at, int ring, long long pfx_len) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(n) * size_t(rows);
    if (i >= total) return;
    const int trow = int(i / size_t(n)), col = int(i % size_t(n));
    const long long logical = *at + trow;
    if (pfx_len > 0 && logical < pfx_len) return;
    const long long local = pfx_len > 0 ? (logical - pfx_len) : logical;
    const long long row = ring > 0 ? local % ring : local;
    cache[size_t(row) * size_t(n) + size_t(col)] = __float2half(x[i]);
}

__global__ void store_q8_rows_ring_pfx_kernel(const float* __restrict__ x, const MuseRowCachesPfx caches,
                                              int n, int rows, int nb, const long long* __restrict__ at, int ring) {
    const int trow = int(blockIdx.x);
    if (trow >= rows) return;
    long long row = at[2 * size_t(trow)];
    const long long pfx = caches.pfx_len[trow];
    if (pfx > 0) {
        row -= pfx;
        if (row < 0) return;
    } else if (ring > 0) {
        row %= ring;
    }
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int n_warps = int(blockDim.x) >> 5;
    const size_t rs = caches.rs ? caches.rs : size_t(n);
    const float* x_row = x + size_t(trow) * size_t(n);
    int8_t* c_row = caches.codes[trow] + size_t(row) * rs;
    half* s_row = reinterpret_cast<half*>(caches.scales[trow]) + size_t(row) * (rs >> 5);
    for (int blk = warp; blk < nb; blk += n_warps) {
        const float v = x_row[blk * 32 + lane];
        float amax = fabsf(v);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const float d = kv_q8_clamp_scale(amax);
        const float id = d > 0.f ? (1.0f / d) : 0.0f;
        if (lane == 0) s_row[blk] = __float2half(d);
        c_row[blk * 32 + lane] = kv_q8_quant_rint(v, id);
    }
}

__global__ void store_f16_rows_ring_pfx_kernel(const float* __restrict__ x, const MuseRowHalvesPfx caches,
                                               int n, int rows, const long long* __restrict__ at, int ring) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(n) * size_t(rows);
    if (i >= total) return;
    const int trow = int(i / size_t(n)), col = int(i % size_t(n));
    long long row = at[2 * size_t(trow)];
    const long long pfx = caches.pfx_len[trow];
    if (pfx > 0) {
        row -= pfx;
        if (row < 0) return;
    } else if (ring > 0) {
        row %= ring;
    }
    ((half*) caches.rows[trow])[size_t(row) * size_t(n) + size_t(col)] = __float2half(x[i]);
}

// ---- G=16 D=128 Flash128 prompt attention fallback (FP16 & Q8_0) ----

template <bool Q8>
__global__ void __launch_bounds__(FLASH128_WARPS * WARP)
attn_flash128_g16_kernel(const float* __restrict__ q, const half* __restrict__ kcache, const half* __restrict__ vcache,
                         float* __restrict__ out, int rows, int n_head, int kv_heads, long long pos, float scale_log2,
                         int window, int ring, const float* __restrict__ sinks,
                         const int8_t* __restrict__ kcodes = nullptr, const uint16_t* __restrict__ kscales = nullptr,
                         size_t krs = 0, size_t kss = 0, const int8_t* __restrict__ vcodes = nullptr,
                         const uint16_t* __restrict__ vscales = nullptr, size_t vrs = 0, size_t vss = 0) {
#if STRATA_MUSE_MMA
    constexpr int DIM = 128, G = 16, KEYS = FLASH128_KEYS, ROW = FLASH128_ROW, TOKENS = kFlash128TokensG16;
    constexpr int NBUF = Q8 ? 1 : 2;
    extern __shared__ __align__(16) half flash_sm[];
    half(*ks)[KEYS][ROW] = reinterpret_cast<half(*)[KEYS][ROW]>(flash_sm);
    half(*vs)[KEYS][ROW] = reinterpret_cast<half(*)[KEYS][ROW]>(flash_sm + NBUF * KEYS * ROW);
    const int g = blockIdx.y;
    const int t0 = (int(gridDim.x) - 1 - int(blockIdx.x)) * TOKENS;
    const int lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    const int gid = lane / 4, tig = lane % 4;
    const int tok = t0 + w;
    const int head[2] = {g * G + gid, g * G + gid + 8};
    uint32_t qa[8][4];
    for (int k = 0; k < 8; ++k)
        for (int i = 0; i < 2; ++i)
            for (int hi = 0; hi < 2; ++hi) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok < rows)
                    x = *reinterpret_cast<const float2*>(q + (size_t(tok) * n_head + head[i]) * DIM + 16 * k +
                                                         8 * hi + 2 * tig);
                qa[k][i + 2 * hi] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }
    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    const long long hi = pos + min(t0 + TOKENS, rows);
    const long long lo = window > 0 ? max(0LL, pos + t0 - window + 1) : 0;
    const long long first = lo / KEYS * KEYS;

    const auto compute_tile = [&](int buf, long long k0) {
        float s[8][4];
        for (int n = 0; n < 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &ks[buf][8 * n + lane % 8][16 * k + 8 * (lane / 8)], false);
                mma16816(s[n], qa[k], b);
                mma16816(s[n], qa[k + 1], b + 2);
            }
        }
        float f_scale[2];
        const long long own = pos + tok;
        for (int i = 0; i < 2; ++i) {
            float mx = -INFINITY;
            for (int n = 0; n < 8; ++n)
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const long long key = k0 + 8 * n + 2 * tig + (j & 1);
                    if (key < lo || key > own || (window > 0 && key <= own - window)) s[n][j] = -INFINITY;
                    mx = fmaxf(mx, s[n][j]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = now == -INFINITY ? 0.0f : now;
            f_scale[i] = exp2f(m[i] - base);
            m[i] = now;
            l[i] *= f_scale[i];
            for (int n = 0; n < 8; ++n)
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = exp2f(s[n][j] - base);
                    l[i] += s[n][j];
                }
        }
        if (!__all_sync(0xffffffffu, f_scale[0] == 1.0f && f_scale[1] == 1.0f)) {
            for (int n = 0; n < 16; ++n) {
                o[n][0] *= f_scale[0];
                o[n][1] *= f_scale[0];
                o[n][2] *= f_scale[1];
                o[n][3] *= f_scale[1];
            }
        }
        for (int k = 0; k < 4; ++k) {
            const uint32_t pa[4] = {half2_bits(s[2 * k][0], s[2 * k][1]), half2_bits(s[2 * k][2], s[2 * k][3]),
                                    half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                                    half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])};
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &vs[buf][16 * k + lane % 8 + 8 * (lane / 8 % 2)][8 * n + 8 * (lane / 16)], true);
                mma16816(o[n], pa, b);
                mma16816(o[n + 1], pa, b + 2);
            }
        }
    };

    if constexpr (Q8) {
        for (long long k0 = first; k0 < hi; k0 += KEYS) {
            for (int i = threadIdx.x; i < KEYS * (DIM / 8); i += FLASH128_WARPS * WARP) {
                const int r = i >> 4, c = (i & 15) << 3;
                const long long key = k0 + r;
                const bool whole = key >= lo && key < hi;
                if (whole) {
                    const size_t row_idx = size_t(ring > 0 ? key % ring : key);
                    const size_t col = size_t(g) * DIM + size_t(c);
                    const float dk = kv_q8_finite_f32(kscales[row_idx * kss + (col >> 5)]);
                    const uint32_t* kp = reinterpret_cast<const uint32_t*>(kcodes + row_idx * krs + col);
                    *reinterpret_cast<uint4*>(&ks[0][r][c]) = dequant_i8x8_to_h2x4(make_uint2(kp[0], kp[1]), dk);
                    const float dv = kv_q8_finite_f32(vscales[row_idx * vss + (col >> 5)]);
                    const uint32_t* vp = reinterpret_cast<const uint32_t*>(vcodes + row_idx * vrs + col);
                    *reinterpret_cast<uint4*>(&vs[0][r][c]) = dequant_i8x8_to_h2x4(make_uint2(vp[0], vp[1]), dv);
                } else {
                    *reinterpret_cast<uint4*>(&ks[0][r][c]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&vs[0][r][c]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();
            compute_tile(0, k0);
            __syncthreads();
        }
    } else {
        const auto fetch = [&](int buf, long long k0) {
            for (int i = threadIdx.x; i < KEYS * (DIM / 8); i += FLASH128_WARPS * WARP) {
                const int r = i / (DIM / 8), c = 8 * (i % (DIM / 8));
                const long long key = k0 + r;
                const bool whole = key >= lo && key < hi;
                const size_t at = whole ? (size_t(ring > 0 ? key % ring : key) * kv_heads + g) * DIM + c : 0;
                flash_copy(&ks[buf][r][c], kcache + at, whole);
                flash_copy(&vs[buf][r][c], vcache + at, whole);
            }
            flash_commit();
        };
        fetch(0, first);
        int buf = 0;
        for (long long k0 = first; k0 < hi; k0 += KEYS, buf ^= 1) {
            __syncthreads();
            if (k0 + KEYS < hi) {
                fetch(buf ^ 1, k0 + KEYS);
                flash_wait<1>();
            } else {
                flash_wait<0>();
            }
            __syncthreads();
            compute_tile(buf, k0);
        }
    }
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        float f = 1.0f;
        if (sinks) {
            const float sink = sinks[head[i]] * 1.44269504f, now = fmaxf(m[i], sink);
            f = exp2f(m[i] - now);
            l[i] = l[i] * f + exp2f(sink - now);
        }
        if (tok >= rows) continue;
        float* y = out + (size_t(tok) * n_head + head[i]) * DIM + 2 * tig;
        const float inv_l = l[i] > 0.0f ? (f / l[i]) : 0.0f;
        for (int n = 0; n < 16; ++n)
            *reinterpret_cast<float2*>(y + 8 * n) = make_float2(o[n][2 * i] * inv_l, o[n][2 * i + 1] * inv_l);
    }
#else
    (void) q, (void) kcache, (void) vcache, (void) out, (void) rows, (void) n_head, (void) kv_heads, (void) pos,
        (void) scale_log2, (void) window, (void) ring, (void) sinks, (void) kcodes, (void) kscales, (void) krs,
        (void) kss, (void) vcodes, (void) vscales, (void) vrs, (void) vss;
#endif
}

// ---- Split-K Tensor-Core FlashDecoding for dim == 128, G == 16 ----

__host__ __device__ __forceinline__ int flash_dec128_g16_seq_splits(int keys, int window, int tokens, int n_seqs) {
    const int span = (window > 0 && window + tokens - 1 < keys) ? (window + tokens - 1) : keys;
    const int by_keys = (span + 63) / 64;
    const int cap = 128 / (n_seqs > 0 ? n_seqs : 1);
    const int per_seq_cap = cap < 1 ? 1 : (cap > 128 ? 128 : cap);
    const int ns = by_keys < 1 ? 1 : (by_keys < per_seq_cap ? by_keys : per_seq_cap);
    return ns;
}

template <bool Q8>
__device__ __forceinline__ void
attn_flash_decode128_g16_body(const float* __restrict__ q, const half* __restrict__ kcache,
                              const half* __restrict__ vcache, float* __restrict__ part, float* __restrict__ out,
                              int rows, int n_head, int kv_heads, long long pos, float scale_log2, int window, int ring,
                              const long long* __restrict__ at, const float* __restrict__ sinks, int n_splits,
                              int split_idx, int g, int tok_off, const int8_t* __restrict__ kcodes,
                              const uint16_t* __restrict__ kscales, size_t krs, size_t kss,
                              const int8_t* __restrict__ vcodes, const uint16_t* __restrict__ vscales, size_t vrs,
                              size_t vss) {
#if STRATA_MUSE_MMA
    constexpr int DIM = 128, KEYS = FDEC128_KEYS, ROW = FDEC128_ROW;
    constexpr int NBUF = Q8 ? 1 : 2;
    __shared__ __align__(16) half ks[NBUF][KEYS][ROW], vs[NBUF][KEYS][ROW];
    const int lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    const int gid = lane / 4, tig = lane % 4;
    const int tok = tok_off + w;
    const int head[2] = {g * 16 + gid, g * 16 + gid + 8};

    const long long p0 = at ? at[0] : pos;
    const long long hi = p0 + rows;
    const long long lo = (window > 0) ? max(0LL, p0 - window + 1) : 0LL;
    const long long first_blk = lo / KEYS;
    const long long end_blk = (hi + KEYS - 1) / KEYS;
    const long long total_blks = max(0LL, end_blk - first_blk);
    const long long blk_lo = first_blk + (total_blks * split_idx) / n_splits;
    const long long blk_hi = first_blk + (total_blks * (split_idx + 1)) / n_splits;

    if (blk_lo >= blk_hi && n_splits > 1) {
        if (tok < rows && tig == 0) {
            for (int i = 0; i < 2; ++i) {
                float* pb = part + ((size_t(tok) * n_head + head[i]) * size_t(n_splits) + size_t(split_idx)) * 130u;
                pb[128] = -INFINITY;
                pb[129] = 0.0f;
            }
        }
        return;
    }

    uint32_t qa[8][4];
    for (int k = 0; k < 8; ++k)
        for (int i = 0; i < 2; ++i)
            for (int hi2 = 0; hi2 < 2; ++hi2) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok < rows)
                    x = *reinterpret_cast<const float2*>(q + (size_t(tok) * n_head + head[i]) * DIM + 16 * k +
                                                         8 * hi2 + 2 * tig);
                qa[k][i + 2 * hi2] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }

    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    const long long k_lo = blk_lo * KEYS;
    const long long k_hi = min(hi, blk_hi * KEYS);

    const auto compute_tile = [&](int buf, long long k0) {
        float s[4][4];
        for (int n = 0; n < 4; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &ks[buf][8 * n + lane % 8][16 * k + 8 * (lane / 8)], false);
                mma16816(s[n], qa[k], b);
                mma16816(s[n], qa[k + 1], b + 2);
            }
        }
        float f_scale[2];
        const long long own = p0 + tok;
        for (int i = 0; i < 2; ++i) {
            float mx = -INFINITY;
            for (int n = 0; n < 4; ++n)
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const long long key = k0 + 8 * n + 2 * tig + (j & 1);
                    if (key < lo || key >= k_hi || key > own || (window > 0 && key <= own - window))
                        s[n][j] = -INFINITY;
                    mx = fmaxf(mx, s[n][j]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = (now == -INFINITY) ? 0.0f : now;
            f_scale[i] = exp2f(m[i] - base);
            m[i] = now;
            l[i] *= f_scale[i];
            for (int n = 0; n < 4; ++n)
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = exp2f(s[n][j] - base);
                    l[i] += s[n][j];
                }
        }
        if (!__all_sync(0xffffffffu, f_scale[0] == 1.0f && f_scale[1] == 1.0f)) {
            for (int n = 0; n < 16; ++n) {
                o[n][0] *= f_scale[0];
                o[n][1] *= f_scale[0];
                o[n][2] *= f_scale[1];
                o[n][3] *= f_scale[1];
            }
        }
        for (int k = 0; k < 2; ++k) {
            const uint32_t pa[4] = {half2_bits(s[2 * k][0], s[2 * k][1]), half2_bits(s[2 * k][2], s[2 * k][3]),
                                    half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                                    half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])};
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &vs[buf][16 * k + lane % 8 + 8 * (lane / 8 % 2)][8 * n + 8 * (lane / 16)], true);
                mma16816(o[n], pa, b);
                mma16816(o[n + 1], pa, b + 2);
            }
        }
    };

    if (k_lo < k_hi) {
        if constexpr (Q8) {
            for (long long k0 = k_lo; k0 < k_hi; k0 += KEYS) {
                for (int i = threadIdx.x; i < KEYS * (DIM / 8); i += FDEC128_WARPS * WARP) {
                    const int r = i >> 4, c = (i & 15) << 3;
                    const long long key = k0 + r;
                    const bool whole = key >= lo && key < k_hi;
                    if (whole) {
                        const size_t row_idx = size_t(ring > 0 ? key % ring : key);
                        const size_t col = size_t(g) * DIM + size_t(c);
                        const float dk = kv_q8_finite_f32(kscales[row_idx * kss + (col >> 5)]);
                        const uint32_t* kp = reinterpret_cast<const uint32_t*>(kcodes + row_idx * krs + col);
                        *reinterpret_cast<uint4*>(&ks[0][r][c]) = dequant_i8x8_to_h2x4(make_uint2(kp[0], kp[1]), dk);
                        const float dv = kv_q8_finite_f32(vscales[row_idx * vss + (col >> 5)]);
                        const uint32_t* vp = reinterpret_cast<const uint32_t*>(vcodes + row_idx * vrs + col);
                        *reinterpret_cast<uint4*>(&vs[0][r][c]) = dequant_i8x8_to_h2x4(make_uint2(vp[0], vp[1]), dv);
                    } else {
                        *reinterpret_cast<uint4*>(&ks[0][r][c]) = make_uint4(0, 0, 0, 0);
                        *reinterpret_cast<uint4*>(&vs[0][r][c]) = make_uint4(0, 0, 0, 0);
                    }
                }
                __syncthreads();
                compute_tile(0, k0);
                __syncthreads();
            }
        } else {
            const auto fetch = [&](int buf, long long k0) {
                for (int i = threadIdx.x; i < KEYS * (DIM / 8); i += FDEC128_WARPS * WARP) {
                    const int r = i >> 4, c = (i & 15) << 3;
                    const long long key = k0 + r;
                    const bool whole = key >= lo && key < k_hi;
                    const size_t at_kv = whole ? (size_t(ring > 0 ? key % ring : key) * kv_heads + g) * DIM + c : 0;
                    flash_copy(&ks[buf][r][c], kcache + at_kv, whole);
                    flash_copy(&vs[buf][r][c], vcache + at_kv, whole);
                }
                flash_commit();
            };
            fetch(0, k_lo);
            int buf = 0;
            for (long long k0 = k_lo; k0 < k_hi; k0 += KEYS, buf ^= 1) {
                __syncthreads();
                if (k0 + KEYS < k_hi) {
                    fetch(buf ^ 1, k0 + KEYS);
                    flash_wait<1>();
                } else {
                    flash_wait<0>();
                }
                __syncthreads();
                compute_tile(buf, k0);
            }
        }
    }

    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (tok >= rows) continue;
        if (n_splits == 1) {
            float f = 1.0f;
            if (sinks) {
                const float sink = sinks[head[i]] * 1.44269504f, now = fmaxf(m[i], sink);
                const float base = (now == -INFINITY) ? 0.0f : now;
                f = (m[i] == -INFINITY) ? 0.0f : exp2f(m[i] - base);
                l[i] = l[i] * f + exp2f(sink - base);
            }
            const float inv_l = (l[i] > 0.0f) ? (f / l[i]) : 0.0f;
            float* y = out + (size_t(tok) * n_head + head[i]) * DIM + 2 * tig;
            for (int n = 0; n < 16; ++n)
                *reinterpret_cast<float2*>(y + 8 * n) = make_float2(o[n][2 * i] * inv_l, o[n][2 * i + 1] * inv_l);
        } else {
            float* pb = part + ((size_t(tok) * n_head + head[i]) * size_t(n_splits) + size_t(split_idx)) * 130u;
            if (m[i] != -INFINITY) {
                float* py = pb + 2 * tig;
                for (int n = 0; n < 16; ++n)
                    *reinterpret_cast<float2*>(py + 8 * n) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
            }
            if (tig == 0) {
                pb[128] = m[i];
                pb[129] = l[i];
            }
        }
    }
#else
    (void) q, (void) kcache, (void) vcache, (void) part, (void) out, (void) rows, (void) n_head, (void) kv_heads,
        (void) pos, (void) scale_log2, (void) window, (void) ring, (void) at, (void) sinks, (void) n_splits,
        (void) split_idx, (void) g, (void) tok_off, (void) kcodes, (void) kscales, (void) krs, (void) kss,
        (void) vcodes, (void) vscales, (void) vrs, (void) vss;
#endif
}

template <bool Q8>
__global__ void __launch_bounds__(FDEC128_WARPS * WARP)
attn_flash_decode128_g16_kernel(const float* __restrict__ q, const half* __restrict__ kcache,
                                const half* __restrict__ vcache, float* __restrict__ part, float* __restrict__ out,
                                int rows, int n_head, int kv_heads, long long pos, float scale_log2, int window,
                                int ring, const long long* __restrict__ at, const float* __restrict__ sinks,
                                int n_splits, const int8_t* __restrict__ kcodes, const uint16_t* __restrict__ kscales,
                                size_t krs, size_t kss, const int8_t* __restrict__ vcodes,
                                const uint16_t* __restrict__ vscales, size_t vrs, size_t vss) {
    attn_flash_decode128_g16_body<Q8>(q, kcache, vcache, part, out, rows, n_head, kv_heads, pos, scale_log2, window,
                                      ring, at, sinks, n_splits, int(blockIdx.x), int(blockIdx.y),
                                      int(blockIdx.z) * 8, kcodes, kscales, krs, kss, vcodes, vscales, vrs, vss);
}

__device__ __forceinline__ void
attn_flash_decode128_join_body(const float* __restrict__ part, float* __restrict__ out, int n_head, int n_splits,
                               const float* __restrict__ sinks, int h, int t) {
    __shared__ float sm_red[4];
    __shared__ float sm_w[128];
    const int d = threadIdx.x;
    const float* pb = part + (size_t(t) * n_head + h) * size_t(n_splits) * 130u;
    const float ms = (d < n_splits) ? pb[size_t(d) * 130u + 128u] : -INFINITY;
    const float ls = (d < n_splits) ? pb[size_t(d) * 130u + 129u] : 0.0f;
    float mx = block_max(ms, sm_red);
    if (sinks) mx = fmaxf(mx, sinks[h] * 1.44269504f);
    const float base = (mx == -INFINITY) ? 0.0f : mx;
    const float w = (d < n_splits && ms != -INFINITY) ? exp2f(ms - base) : 0.0f;
    sm_w[d] = w;
    float tot_l = block_sum(w * ls, sm_red);
    if (sinks) tot_l += exp2f(sinks[h] * 1.44269504f - base);
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ws = sm_w[s];
        if (ws != 0.0f) acc += ws * pb[size_t(s) * 130u + d];
    }
    out[(size_t(t) * n_head + h) * 128u + d] = (tot_l > 0.0f) ? (acc / tot_l) : 0.0f;
}

__global__ void __launch_bounds__(128)
attn_flash_decode128_join_kernel(const float* __restrict__ part, float* __restrict__ out, int n_head, int n_splits,
                                 const float* __restrict__ sinks) {
    attn_flash_decode128_join_body(part, out, n_head, n_splits, sinks, int(blockIdx.x), int(blockIdx.y));
}

template <bool Q8>
__global__ void __launch_bounds__(FDEC128_WARPS * WARP)
attn_flash_decode128_g16_seqs_kernel(const AttnSeqs a, int n_head, int kv_heads, float scale_log2, int window,
                                     int ring, int max_row_tiles) {
    const int k = int(blockIdx.z) / max_row_tiles;
    const int rt = int(blockIdx.z) % max_row_tiles;
    const int tok_off = rt * 8;
    const int c = a.tokens[k];
    if (tok_off >= c) return;
    const int ns = flash_dec128_g16_seq_splits(a.keys[k], window, c, a.n);
    if (int(blockIdx.x) >= ns) return;
    const size_t rs = a.rs ? a.rs : size_t(kv_heads) * 128u;
    const size_t ss = rs >> 5;
    attn_flash_decode128_g16_body<Q8>(a.q[k], Q8 ? nullptr : (const half*) a.kc[k],
                                      Q8 ? nullptr : (const half*) a.vc[k], a.score[k], a.out[k], c, n_head, kv_heads,
                                      0LL, scale_log2, window, ring, a.at[k], nullptr, ns, int(blockIdx.x),
                                      int(blockIdx.y), tok_off, Q8 ? a.kc[k] : nullptr, Q8 ? a.ks[k] : nullptr, rs, ss,
                                      Q8 ? a.vc[k] : nullptr, Q8 ? a.vs[k] : nullptr, rs, ss);
}

__global__ void __launch_bounds__(128)
attn_flash_decode128_seqs_join_kernel(const AttnSeqs a, int n_head, int window) {
    const int k = int(blockIdx.z);
    const int t = int(blockIdx.y);
    const int c = a.tokens[k];
    if (t >= c) return;
    const int ns = flash_dec128_g16_seq_splits(a.keys[k], window, c, a.n);
    if (ns <= 1) return;
    attn_flash_decode128_join_body(a.score[k], a.out[k], n_head, ns, nullptr, int(blockIdx.x), t);
}

// ---- Q8_0 decode v2 (2-stage cp.async double-buffered raw int8+scale, 34 KiB static SMEM) ----

__global__ void __launch_bounds__(FDEC128_WARPS * WARP)
attn_flash_decode128_g16_q8_v2_kernel(
    const float* __restrict__ q, float* __restrict__ part, float* __restrict__ out,
    int rows, int n_head, int kv_heads, long long pos, float scale_log2,
    int window, int ring, const long long* __restrict__ at, const float* __restrict__ sinks,
    int n_splits, const int8_t* __restrict__ kcodes, const uint16_t* __restrict__ kscales,
    size_t krs, size_t kss, const int8_t* __restrict__ vcodes, const uint16_t* __restrict__ vscales,
    size_t vrs, size_t vss) {
#if STRATA_MUSE_MMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int DIM = 128, KEYS = FDEC128_KEYS, ROW = FDEC128_ROW;
    __shared__ __align__(16) int8_t raw_k[2][KEYS][DIM], raw_v[2][KEYS][DIM];
    __shared__ __align__(16) uint16_t raw_ks[2][KEYS][4], raw_vs[2][KEYS][4];
    __shared__ __align__(16) half ks_h[KEYS][ROW], vs_h[KEYS][ROW];

    const int split_idx = int(blockIdx.x);
    const int g = int(blockIdx.y);
    const int tok_off = int(blockIdx.z) * 8;
    const int lane = int(threadIdx.x) & 31, w = int(threadIdx.x) >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int tok = tok_off + w;
    const int head[2] = {g * 16 + gid, g * 16 + gid + 8};

    const long long p0 = at ? at[0] : pos;
    const long long hi = p0 + rows;
    const long long lo = (window > 0) ? max(0LL, p0 - window + 1) : 0LL;
    const long long first_blk = lo / KEYS;
    const long long end_blk = (hi + KEYS - 1) / KEYS;
    const long long total_blks = max(0LL, end_blk - first_blk);
    const long long blk_lo = first_blk + (total_blks * split_idx) / n_splits;
    const long long blk_hi = first_blk + (total_blks * (split_idx + 1)) / n_splits;

    if (blk_lo >= blk_hi && n_splits > 1) {
        if (tok < rows && tig == 0) {
            for (int i = 0; i < 2; ++i) {
                float* pb = part + ((size_t(tok) * n_head + head[i]) * size_t(n_splits) + size_t(split_idx)) * 130u;
                pb[128] = -INFINITY;
                pb[129] = 0.0f;
            }
        }
        return;
    }

    uint32_t qa[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int hi2 = 0; hi2 < 2; ++hi2) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok < rows)
                    x = *reinterpret_cast<const float2*>(q + (size_t(tok) * n_head + head[i]) * DIM + 16 * k +
                                                         8 * hi2 + 2 * tig);
                qa[k][i + 2 * hi2] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }

    float o[16][4];
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    const long long k_lo = blk_lo * KEYS;
    const long long k_hi = min(hi, blk_hi * KEYS);

    const int fetch_r = int(threadIdx.x) >> 3;
    const int fetch_c = (int(threadIdx.x) & 7) << 4;
    const size_t fetch_col = size_t(g) * DIM + size_t(fetch_c);
    const size_t sc_g_off = size_t(g) * 4u;

    const auto fetch_raw = [&](int st, long long k0) {
        const long long key = k0 + fetch_r;
        const bool ok = (key >= lo && key < k_hi);
        const size_t row_idx = ok ? size_t(ring > 0 ? key % ring : key) : 0u;
        flash_copy_ca16(&raw_k[st][fetch_r][fetch_c], kcodes + (ok ? row_idx * krs + fetch_col : 0u), ok);
        flash_copy_ca16(&raw_v[st][fetch_r][fetch_c], vcodes + (ok ? row_idx * vrs + fetch_col : 0u), ok);
        if (int(threadIdx.x) < KEYS) {
            const long long ks_key = k0 + int(threadIdx.x);
            const bool kok = (ks_key >= lo && ks_key < k_hi);
            const size_t krow = kok ? size_t(ring > 0 ? ks_key % ring : ks_key) : 0u;
            flash_copy_ca8(&raw_ks[st][threadIdx.x][0], kscales + (kok ? krow * kss + sc_g_off : 0u), kok);
            flash_copy_ca8(&raw_vs[st][threadIdx.x][0], vscales + (kok ? krow * vss + sc_g_off : 0u), kok);
        }
        flash_commit();
    };

    const auto dequant_stage = [&](int st) {
#pragma unroll
        for (int i = int(threadIdx.x); i < KEYS * (DIM / 8); i += FDEC128_WARPS * WARP) {
            const int r = i >> 4, c = (i & 15) << 3;
            const uint2 kp = *reinterpret_cast<const uint2*>(&raw_k[st][r][c]);
            *reinterpret_cast<uint4*>(&ks_h[r][c]) = dequant_i8x8_to_h2x4_fast(kp, raw_ks[st][r][c >> 5]);
            const uint2 vp = *reinterpret_cast<const uint2*>(&raw_v[st][r][c]);
            *reinterpret_cast<uint4*>(&vs_h[r][c]) = dequant_i8x8_to_h2x4_fast(vp, raw_vs[st][r][c >> 5]);
        }
    };

    const auto compute_tile = [&](long long k0) {
        if (tok >= rows) return;
        float s[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &ks_h[8 * n + (lane & 7)][16 * k + 8 * (lane >> 3)], false);
                mma16816(s[n], qa[k], b);
                mma16816(s[n], qa[k + 1], b + 2);
            }
        }
        float f_scale[2];
        const long long own = p0 + tok;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float mx = -INFINITY;
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const long long key = k0 + 8 * n + 2 * tig + (j & 1);
                    if (key < lo || key >= k_hi || key > own || (window > 0 && key <= own - window))
                        s[n][j] = -INFINITY;
                    mx = fmaxf(mx, s[n][j]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = (now == -INFINITY) ? 0.0f : now;
            f_scale[i] = exp2f(m[i] - base);
            m[i] = now;
            l[i] *= f_scale[i];
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = exp2f(s[n][j] - base);
                    l[i] += s[n][j];
                }
        }
        if (!__all_sync(0xffffffffu, f_scale[0] == 1.0f && f_scale[1] == 1.0f)) {
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][0] *= f_scale[0];
                o[n][1] *= f_scale[0];
                o[n][2] *= f_scale[1];
                o[n][3] *= f_scale[1];
            }
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t pa[4] = {half2_bits(s[2 * k][0], s[2 * k][1]), half2_bits(s[2 * k][2], s[2 * k][3]),
                                    half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                                    half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &vs_h[16 * k + (lane & 7) + 8 * ((lane >> 3) & 1)][8 * n + 8 * (lane >> 4)], true);
                mma16816(o[n], pa, b);
                mma16816(o[n + 1], pa, b + 2);
            }
        }
    };

    if (k_lo < k_hi) {
        fetch_raw(0, k_lo);
        if (k_lo + KEYS < k_hi) {
            fetch_raw(1, k_lo + KEYS);
            flash_wait<1>();
        } else {
            flash_wait<0>();
        }
        __syncthreads();
        dequant_stage(0);
        __syncthreads();

        int st = 0;
        for (long long k0 = k_lo; k0 < k_hi; k0 += KEYS, st ^= 1) {
            if (k0 + 2 * KEYS < k_hi) {
                fetch_raw(st, k0 + 2 * KEYS);
            }
            compute_tile(k0);
            if (k0 + KEYS < k_hi) {
                if (k0 + 2 * KEYS < k_hi) {
                    flash_wait<1>();
                } else {
                    flash_wait<0>();
                }
                __syncthreads();
                dequant_stage(st ^ 1);
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (tok >= rows) continue;
        if (n_splits == 1) {
            float f = 1.0f;
            if (sinks) {
                const float sink = sinks[head[i]] * 1.44269504f, now = fmaxf(m[i], sink);
                const float base = (now == -INFINITY) ? 0.0f : now;
                f = (m[i] == -INFINITY) ? 0.0f : exp2f(m[i] - base);
                l[i] = l[i] * f + exp2f(sink - base);
            }
            const float inv_l = (l[i] > 0.0f) ? (f / l[i]) : 0.0f;
            float* y = out + (size_t(tok) * n_head + head[i]) * DIM + 2 * tig;
#pragma unroll
            for (int n = 0; n < 16; ++n)
                *reinterpret_cast<float2*>(y + 8 * n) = make_float2(o[n][2 * i] * inv_l, o[n][2 * i + 1] * inv_l);
        } else {
            float* pb = part + ((size_t(tok) * n_head + head[i]) * size_t(n_splits) + size_t(split_idx)) * 130u;
            if (m[i] != -INFINITY) {
                float* py = pb + 2 * tig;
#pragma unroll
                for (int n = 0; n < 16; ++n)
                    *reinterpret_cast<float2*>(py + 8 * n) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
            }
            if (tig == 0) {
                pb[128] = m[i];
                pb[129] = l[i];
            }
        }
    }
#else
    (void) q; (void) part; (void) out; (void) rows; (void) n_head; (void) kv_heads; (void) pos; (void) scale_log2;
    (void) window; (void) ring; (void) at; (void) sinks; (void) n_splits; (void) kcodes; (void) kscales; (void) krs;
    (void) kss; (void) vcodes; (void) vscales; (void) vrs; (void) vss;
#endif
}

// ---- Q8_0 decode v2 (sm_89 24G Linux): KEYS=64 cp.async.cg (rows 1..8) and single-read 16-warp M=16 (rows 9..16) ----

constexpr size_t kFdecV2K64SmemBytes =
    size_t(2 * 64 * 128 + 2 * 64 * 128 + 2 * 64 * 4 * sizeof(uint16_t) + 2 * 64 * 4 * sizeof(uint16_t) +
           64 * FDEC128_ROW * sizeof(half) + 64 * FDEC128_ROW * sizeof(half));  // 69632 B (68 KiB)

__global__ void __launch_bounds__(FDEC128_WARPS * WARP)
attn_flash_decode128_g16_q8_v2_k64_cg_kernel(
    const float* __restrict__ q, float* __restrict__ part, float* __restrict__ out,
    int rows, int n_head, int kv_heads, long long pos, float scale_log2,
    int window, int ring, const long long* __restrict__ at, const float* __restrict__ sinks,
    int n_splits, const int8_t* __restrict__ kcodes, const uint16_t* __restrict__ kscales,
    size_t krs, size_t kss, const int8_t* __restrict__ vcodes, const uint16_t* __restrict__ vscales,
    size_t vrs, size_t vss) {
#if STRATA_MUSE_MMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int DIM = 128, KEYS = 64, ROW = FDEC128_ROW;
    extern __shared__ __align__(16) uint8_t smem[];
    int8_t (*raw_k)[KEYS][DIM] = reinterpret_cast<int8_t (*)[KEYS][DIM]>(smem);
    int8_t (*raw_v)[KEYS][DIM] = reinterpret_cast<int8_t (*)[KEYS][DIM]>(smem + 2 * KEYS * DIM);
    uint16_t (*raw_ks)[KEYS][4] = reinterpret_cast<uint16_t (*)[KEYS][4]>(smem + 4 * KEYS * DIM);
    uint16_t (*raw_vs)[KEYS][4] =
        reinterpret_cast<uint16_t (*)[KEYS][4]>(smem + 4 * KEYS * DIM + 2 * KEYS * 4 * sizeof(uint16_t));
    half (*ks_h)[ROW] =
        reinterpret_cast<half (*)[ROW]>(smem + 4 * KEYS * DIM + 4 * KEYS * 4 * sizeof(uint16_t));
    half (*vs_h)[ROW] = reinterpret_cast<half (*)[ROW]>(
        smem + 4 * KEYS * DIM + 4 * KEYS * 4 * sizeof(uint16_t) + KEYS * ROW * sizeof(half));

    const int split_idx = int(blockIdx.x);
    const int g = int(blockIdx.y);
    const int tok_off = int(blockIdx.z) * 8;
    const int lane = int(threadIdx.x) & 31, w = int(threadIdx.x) >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int tok = tok_off + w;
    const int head[2] = {g * 16 + gid, g * 16 + gid + 8};

    const long long p0 = at ? at[0] : pos;
    const long long hi = p0 + rows;
    const long long lo = (window > 0) ? max(0LL, p0 - window + 1) : 0LL;
    const long long first_blk = lo / KEYS;
    const long long end_blk = (hi + KEYS - 1) / KEYS;
    const long long total_blks = max(0LL, end_blk - first_blk);
    const long long blk_lo = first_blk + (total_blks * split_idx) / n_splits;
    const long long blk_hi = first_blk + (total_blks * (split_idx + 1)) / n_splits;

    if (blk_lo >= blk_hi && n_splits > 1) {
        if (tok < rows && tig == 0) {
            for (int i = 0; i < 2; ++i) {
                float* pb = part + ((size_t(tok) * n_head + head[i]) * size_t(n_splits) + size_t(split_idx)) * 130u;
                pb[128] = -INFINITY;
                pb[129] = 0.0f;
            }
        }
        return;
    }

    uint32_t qa[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int hi2 = 0; hi2 < 2; ++hi2) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok < rows)
                    x = *reinterpret_cast<const float2*>(q + (size_t(tok) * n_head + head[i]) * DIM + 16 * k +
                                                         8 * hi2 + 2 * tig);
                qa[k][i + 2 * hi2] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }

    float o[16][4];
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    const long long k_lo = blk_lo * KEYS;
    const long long k_hi = min(hi, blk_hi * KEYS);

    const int fetch_r0 = int(threadIdx.x) >> 3;
    const int fetch_c = (int(threadIdx.x) & 7) << 4;
    const size_t fetch_col = size_t(g) * DIM + size_t(fetch_c);
    const size_t sc_g_off = size_t(g) * 4u;

    const auto fetch_raw = [&](int st, long long k0) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = fetch_r0 + rr * 32;
            const long long key = k0 + r;
            const bool ok = (key >= lo && key < k_hi);
            const size_t row_idx = ok ? size_t(ring > 0 ? key % ring : key) : 0u;
            flash_copy_cg16(&raw_k[st][r][fetch_c], kcodes + (ok ? row_idx * krs + fetch_col : 0u), ok);
            flash_copy_cg16(&raw_v[st][r][fetch_c], vcodes + (ok ? row_idx * vrs + fetch_col : 0u), ok);
        }
        if (int(threadIdx.x) < KEYS) {
            const long long ks_key = k0 + int(threadIdx.x);
            const bool kok = (ks_key >= lo && ks_key < k_hi);
            const size_t krow = kok ? size_t(ring > 0 ? ks_key % ring : ks_key) : 0u;
            flash_copy_ca8(&raw_ks[st][threadIdx.x][0], kscales + (kok ? krow * kss + sc_g_off : 0u), kok);
            flash_copy_ca8(&raw_vs[st][threadIdx.x][0], vscales + (kok ? krow * vss + sc_g_off : 0u), kok);
        }
        flash_commit();
    };

    const auto dequant_stage = [&](int st) {
#pragma unroll
        for (int i = int(threadIdx.x); i < KEYS * (DIM / 8); i += FDEC128_WARPS * WARP) {
            const int r = i >> 4, c = (i & 15) << 3;
            const uint2 kp = *reinterpret_cast<const uint2*>(&raw_k[st][r][c]);
            *reinterpret_cast<uint4*>(&ks_h[r][c]) = dequant_i8x8_to_h2x4_fast(kp, raw_ks[st][r][c >> 5]);
            const uint2 vp = *reinterpret_cast<const uint2*>(&raw_v[st][r][c]);
            *reinterpret_cast<uint4*>(&vs_h[r][c]) = dequant_i8x8_to_h2x4_fast(vp, raw_vs[st][r][c >> 5]);
        }
    };

    const auto compute_sub32 = [&](long long k0, int base_r) {
        float s[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &ks_h[base_r + 8 * n + (lane & 7)][16 * k + 8 * (lane >> 3)], false);
                mma16816(s[n], qa[k], b);
                mma16816(s[n], qa[k + 1], b + 2);
            }
        }
        float f_scale[2];
        const long long own = p0 + tok;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float mx = -INFINITY;
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const long long key = k0 + base_r + 8 * n + 2 * tig + (j & 1);
                    if (key < lo || key >= k_hi || key > own || (window > 0 && key <= own - window))
                        s[n][j] = -INFINITY;
                    mx = fmaxf(mx, s[n][j]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = (now == -INFINITY) ? 0.0f : now;
            f_scale[i] = exp2f(m[i] - base);
            m[i] = now;
            l[i] *= f_scale[i];
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = exp2f(s[n][j] - base);
                    l[i] += s[n][j];
                }
        }
        if (!__all_sync(0xffffffffu, f_scale[0] == 1.0f && f_scale[1] == 1.0f)) {
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][0] *= f_scale[0];
                o[n][1] *= f_scale[0];
                o[n][2] *= f_scale[1];
                o[n][3] *= f_scale[1];
            }
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t pa[4] = {half2_bits(s[2 * k][0], s[2 * k][1]), half2_bits(s[2 * k][2], s[2 * k][3]),
                                    half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                                    half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &vs_h[base_r + 16 * k + (lane & 7) + 8 * ((lane >> 3) & 1)][8 * n + 8 * (lane >> 4)],
                            true);
                mma16816(o[n], pa, b);
                mma16816(o[n + 1], pa, b + 2);
            }
        }
    };

    if (k_lo < k_hi) {
        fetch_raw(0, k_lo);
        if (k_lo + KEYS < k_hi) {
            fetch_raw(1, k_lo + KEYS);
            flash_wait<1>();
        } else {
            flash_wait<0>();
        }
        __syncthreads();
        dequant_stage(0);
        __syncthreads();

        int st = 0;
        for (long long k0 = k_lo; k0 < k_hi; k0 += KEYS, st ^= 1) {
            if (k0 + 2 * KEYS < k_hi) {
                fetch_raw(st, k0 + 2 * KEYS);
            }
            if (tok < rows) {
                compute_sub32(k0, 0);
                if (k0 + 32 < k_hi) compute_sub32(k0, 32);
            }
            if (k0 + KEYS < k_hi) {
                if (k0 + 2 * KEYS < k_hi) {
                    flash_wait<1>();
                } else {
                    flash_wait<0>();
                }
                __syncthreads();
                dequant_stage(st ^ 1);
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (tok >= rows) continue;
        if (n_splits == 1) {
            float f = 1.0f;
            if (sinks) {
                const float sink = sinks[head[i]] * 1.44269504f, now = fmaxf(m[i], sink);
                const float base = (now == -INFINITY) ? 0.0f : now;
                f = (m[i] == -INFINITY) ? 0.0f : exp2f(m[i] - base);
                l[i] = l[i] * f + exp2f(sink - base);
            }
            const float inv_l = (l[i] > 0.0f) ? (f / l[i]) : 0.0f;
            float* y = out + (size_t(tok) * n_head + head[i]) * DIM + 2 * tig;
#pragma unroll
            for (int n = 0; n < 16; ++n)
                *reinterpret_cast<float2*>(y + 8 * n) = make_float2(o[n][2 * i] * inv_l, o[n][2 * i + 1] * inv_l);
        } else {
            float* pb = part + ((size_t(tok) * n_head + head[i]) * size_t(n_splits) + size_t(split_idx)) * 130u;
            if (m[i] != -INFINITY) {
                float* py = pb + 2 * tig;
#pragma unroll
                for (int n = 0; n < 16; ++n)
                    *reinterpret_cast<float2*>(py + 8 * n) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
            }
            if (tig == 0) {
                pb[128] = m[i];
                pb[129] = l[i];
            }
        }
    }
#else
    (void) q; (void) part; (void) out; (void) rows; (void) n_head; (void) kv_heads; (void) pos; (void) scale_log2;
    (void) window; (void) ring; (void) at; (void) sinks; (void) n_splits; (void) kcodes; (void) kscales; (void) krs;
    (void) kss; (void) vcodes; (void) vscales; (void) vrs; (void) vss;
#endif
}

__global__ void __launch_bounds__(16 * WARP)
attn_flash_decode128_g16_q8_v2_m16_cg_kernel(
    const float* __restrict__ q, float* __restrict__ part, float* __restrict__ out,
    int rows, int n_head, int kv_heads, long long pos, float scale_log2,
    int window, int ring, const long long* __restrict__ at, const float* __restrict__ sinks,
    int n_splits, const int8_t* __restrict__ kcodes, const uint16_t* __restrict__ kscales,
    size_t krs, size_t kss, const int8_t* __restrict__ vcodes, const uint16_t* __restrict__ vscales,
    size_t vrs, size_t vss) {
#if STRATA_MUSE_MMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int DIM = 128, KEYS = FDEC128_KEYS, ROW = FDEC128_ROW;
    __shared__ __align__(16) int8_t raw_k[2][KEYS][DIM], raw_v[2][KEYS][DIM];
    __shared__ __align__(16) uint16_t raw_ks[2][KEYS][4], raw_vs[2][KEYS][4];
    __shared__ __align__(16) half ks_h[KEYS][ROW], vs_h[KEYS][ROW];

    const int split_idx = int(blockIdx.x);
    const int g = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31, w = tid >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int tok = w;
    const int head[2] = {g * 16 + gid, g * 16 + gid + 8};

    const long long p0 = at ? at[0] : pos;
    const long long hi = p0 + rows;
    const long long lo = (window > 0) ? max(0LL, p0 - window + 1) : 0LL;
    const long long first_blk = lo / KEYS;
    const long long end_blk = (hi + KEYS - 1) / KEYS;
    const long long total_blks = max(0LL, end_blk - first_blk);
    const long long blk_lo = first_blk + (total_blks * split_idx) / n_splits;
    const long long blk_hi = first_blk + (total_blks * (split_idx + 1)) / n_splits;

    if (blk_lo >= blk_hi && n_splits > 1) {
        if (tok < rows && tig == 0) {
            for (int i = 0; i < 2; ++i) {
                float* pb = part + ((size_t(tok) * n_head + head[i]) * size_t(n_splits) + size_t(split_idx)) * 130u;
                pb[128] = -INFINITY;
                pb[129] = 0.0f;
            }
        }
        return;
    }

    uint32_t qa[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int hi2 = 0; hi2 < 2; ++hi2) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok < rows)
                    x = *reinterpret_cast<const float2*>(q + (size_t(tok) * n_head + head[i]) * DIM + 16 * k +
                                                         8 * hi2 + 2 * tig);
                qa[k][i + 2 * hi2] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }

    float o[16][4];
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    const long long k_lo = blk_lo * KEYS;
    const long long k_hi = min(hi, blk_hi * KEYS);

    const int fetch_r = tid >> 3;
    const int fetch_c = (tid & 7) << 4;
    const size_t fetch_col = size_t(g) * DIM + size_t(fetch_c);
    const size_t sc_g_off = size_t(g) * 4u;

    const auto fetch_raw = [&](int st, long long k0) {
        if (tid < 256) {
            const long long key = k0 + fetch_r;
            const bool ok = (key >= lo && key < k_hi);
            const size_t row_idx = ok ? size_t(ring > 0 ? key % ring : key) : 0u;
            flash_copy_cg16(&raw_k[st][fetch_r][fetch_c], kcodes + (ok ? row_idx * krs + fetch_col : 0u), ok);
            flash_copy_cg16(&raw_v[st][fetch_r][fetch_c], vcodes + (ok ? row_idx * vrs + fetch_col : 0u), ok);
        }
        if (tid < KEYS) {
            const long long ks_key = k0 + tid;
            const bool kok = (ks_key >= lo && ks_key < k_hi);
            const size_t krow = kok ? size_t(ring > 0 ? ks_key % ring : ks_key) : 0u;
            flash_copy_ca8(&raw_ks[st][tid][0], kscales + (kok ? krow * kss + sc_g_off : 0u), kok);
            flash_copy_ca8(&raw_vs[st][tid][0], vscales + (kok ? krow * vss + sc_g_off : 0u), kok);
        }
        flash_commit();
    };

    const auto dequant_stage = [&](int st) {
        const int r = tid >> 4;
        const int c = (tid & 15) << 3;
        const uint2 kp = *reinterpret_cast<const uint2*>(&raw_k[st][r][c]);
        *reinterpret_cast<uint4*>(&ks_h[r][c]) = dequant_i8x8_to_h2x4_fast(kp, raw_ks[st][r][c >> 5]);
        const uint2 vp = *reinterpret_cast<const uint2*>(&raw_v[st][r][c]);
        *reinterpret_cast<uint4*>(&vs_h[r][c]) = dequant_i8x8_to_h2x4_fast(vp, raw_vs[st][r][c >> 5]);
    };

    const auto compute_tile = [&](long long k0) {
        if (tok >= rows) return;
        float s[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &ks_h[8 * n + (lane & 7)][16 * k + 8 * (lane >> 3)], false);
                mma16816(s[n], qa[k], b);
                mma16816(s[n], qa[k + 1], b + 2);
            }
        }
        float f_scale[2];
        const long long own = p0 + tok;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float mx = -INFINITY;
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const long long key = k0 + 8 * n + 2 * tig + (j & 1);
                    if (key < lo || key >= k_hi || key > own || (window > 0 && key <= own - window))
                        s[n][j] = -INFINITY;
                    mx = fmaxf(mx, s[n][j]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = (now == -INFINITY) ? 0.0f : now;
            f_scale[i] = exp2f(m[i] - base);
            m[i] = now;
            l[i] *= f_scale[i];
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = exp2f(s[n][j] - base);
                    l[i] += s[n][j];
                }
        }
        if (!__all_sync(0xffffffffu, f_scale[0] == 1.0f && f_scale[1] == 1.0f)) {
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][0] *= f_scale[0];
                o[n][1] *= f_scale[0];
                o[n][2] *= f_scale[1];
                o[n][3] *= f_scale[1];
            }
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t pa[4] = {half2_bits(s[2 * k][0], s[2 * k][1]), half2_bits(s[2 * k][2], s[2 * k][3]),
                                    half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                                    half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &vs_h[16 * k + (lane & 7) + 8 * ((lane >> 3) & 1)][8 * n + 8 * (lane >> 4)], true);
                mma16816(o[n], pa, b);
                mma16816(o[n + 1], pa, b + 2);
            }
        }
    };

    if (k_lo < k_hi) {
        fetch_raw(0, k_lo);
        if (k_lo + KEYS < k_hi) {
            fetch_raw(1, k_lo + KEYS);
            flash_wait<1>();
        } else {
            flash_wait<0>();
        }
        __syncthreads();
        dequant_stage(0);
        __syncthreads();

        int st = 0;
        for (long long k0 = k_lo; k0 < k_hi; k0 += KEYS, st ^= 1) {
            if (k0 + 2 * KEYS < k_hi) {
                fetch_raw(st, k0 + 2 * KEYS);
            }
            compute_tile(k0);
            if (k0 + KEYS < k_hi) {
                if (k0 + 2 * KEYS < k_hi) {
                    flash_wait<1>();
                } else {
                    flash_wait<0>();
                }
                __syncthreads();
                dequant_stage(st ^ 1);
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (tok >= rows) continue;
        if (n_splits == 1) {
            float f = 1.0f;
            if (sinks) {
                const float sink = sinks[head[i]] * 1.44269504f, now = fmaxf(m[i], sink);
                const float base = (now == -INFINITY) ? 0.0f : now;
                f = (m[i] == -INFINITY) ? 0.0f : exp2f(m[i] - base);
                l[i] = l[i] * f + exp2f(sink - base);
            }
            const float inv_l = (l[i] > 0.0f) ? (f / l[i]) : 0.0f;
            float* y = out + (size_t(tok) * n_head + head[i]) * DIM + 2 * tig;
#pragma unroll
            for (int n = 0; n < 16; ++n)
                *reinterpret_cast<float2*>(y + 8 * n) = make_float2(o[n][2 * i] * inv_l, o[n][2 * i + 1] * inv_l);
        } else {
            float* pb = part + ((size_t(tok) * n_head + head[i]) * size_t(n_splits) + size_t(split_idx)) * 130u;
            if (m[i] != -INFINITY) {
                float* py = pb + 2 * tig;
#pragma unroll
                for (int n = 0; n < 16; ++n)
                    *reinterpret_cast<float2*>(py + 8 * n) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
            }
            if (tig == 0) {
                pb[128] = m[i];
                pb[129] = l[i];
            }
        }
    }
#else
    (void) q; (void) part; (void) out; (void) rows; (void) n_head; (void) kv_heads; (void) pos; (void) scale_log2;
    (void) window; (void) ring; (void) at; (void) sinks; (void) n_splits; (void) kcodes; (void) kscales; (void) krs;
    (void) kss; (void) vcodes; (void) vscales; (void) vrs; (void) vss;
#endif
}

// Strict hardware-tier gate for the RTX 4090 D 24G (native Linux, sm_89, 114 SMs, 20-28 GiB) 1-wave Q8_0 decode kernels.
bool is_sm89_24g_linux_hw() noexcept {
#if !defined(__linux__)
    return false;
#else
    static std::atomic<int> cache[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    const int cached = cache[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached > 0;
    if (::access("/dev/dxg", F_OK) == 0) {
        cache[dev].store(-1, std::memory_order_release);
        return false;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    constexpr size_t k20GiB = size_t(20) << 30;
    constexpr size_t k28GiB = size_t(28) << 30;
    const bool ok = (prop.major == 8 && prop.minor == 9 && prop.multiProcessorCount == 114 &&
                     prop.totalGlobalMem >= k20GiB && prop.totalGlobalMem <= k28GiB);
    cache[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
#endif
}

std::atomic<int> g_fdec_v2_k64_smem_state[64];

// Per-device opt-in dynamic SMEM setup for k64_cg (CUDA Graph capture safe: fail-closed if uninitialized during capture).
bool ensure_fdec_v2_k64_smem_attr(cudaStream_t stream) noexcept {
    static std::mutex mu;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int st = g_fdec_v2_k64_smem_state[dev].load(std::memory_order_acquire);
    if (st == 1) return true;
    if (st < 0) return false;

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (cap != cudaStreamCaptureStatusNone) {
        return false;
    }

    std::lock_guard<std::mutex> lk(mu);
    st = g_fdec_v2_k64_smem_state[dev].load(std::memory_order_relaxed);
    if (st == 1) return true;
    if (st < 0) return false;

    int max_optin = 0;
    const cudaError_t qerr = cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (qerr != cudaSuccess) {
        (void) cudaGetLastError();
        if (qerr == cudaErrorStreamCaptureUnsupported || qerr == cudaErrorStreamCaptureInvalidated) {
            return false;
        }
        g_fdec_v2_k64_smem_state[dev].store(-1, std::memory_order_release);
        return false;
    }
    if (max_optin < int(kFdecV2K64SmemBytes)) {
        g_fdec_v2_k64_smem_state[dev].store(-1, std::memory_order_release);
        return false;
    }
    const cudaError_t err = cudaFuncSetAttribute(attn_flash_decode128_g16_q8_v2_k64_cg_kernel,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 int(kFdecV2K64SmemBytes));
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        if (err == cudaErrorStreamCaptureUnsupported || err == cudaErrorStreamCaptureInvalidated) {
            return false;
        }
        g_fdec_v2_k64_smem_state[dev].store(-1, std::memory_order_release);
        return false;
    }
    g_fdec_v2_k64_smem_state[dev].store(1, std::memory_order_release);
    return true;
}

// Split-K join kernel supporting up to 256 splits (used when Q8 decode v2 selects >128 splits).
__global__ void __launch_bounds__(128)
attn_flash_decode128_join_v2_kernel(const float* __restrict__ part, float* __restrict__ out, int n_head, int n_splits,
                                    const float* __restrict__ sinks) {
    __shared__ float sm_red[4];
    __shared__ float sm_w[256];
    const int d = int(threadIdx.x);
    const int h = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const float* pb = part + (size_t(t) * n_head + h) * size_t(n_splits) * 130u;

    float ms_local = -INFINITY;
    for (int s = d; s < n_splits; s += 128) {
        ms_local = fmaxf(ms_local, pb[size_t(s) * 130u + 128u]);
    }
    float mx = block_max(ms_local, sm_red);
    if (sinks) mx = fmaxf(mx, sinks[h] * 1.44269504f);
    const float base = (mx == -INFINITY) ? 0.0f : mx;

    float wl_local = 0.0f;
    for (int s = d; s < n_splits; s += 128) {
        const float ms = pb[size_t(s) * 130u + 128u];
        const float ls = pb[size_t(s) * 130u + 129u];
        const float w = (ms != -INFINITY) ? exp2f(ms - base) : 0.0f;
        sm_w[s] = w;
        wl_local += w * ls;
    }
    float tot_l = block_sum(wl_local, sm_red);
    if (sinks) tot_l += exp2f(sinks[h] * 1.44269504f - base);
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ws = sm_w[s];
        if (ws != 0.0f) acc += ws * pb[size_t(s) * 130u + d];
    }
    out[(size_t(t) * n_head + h) * 128u + d] = (tot_l > 0.0f) ? (acc / tot_l) : 0.0f;
}

// ---- 2-segment G=16 D=128 FlashDecoding (FP16 & Q8_0 2-stage cp.async) ----

template <bool Q8>
__device__ __forceinline__ void
attn_flash_decode128_g16_2seg_body(
    const float* __restrict__ q,
    const half* __restrict__ kcache, const half* __restrict__ vcache,
    const half* __restrict__ pfx_kcache, const half* __restrict__ pfx_vcache,
    float* __restrict__ part, float* __restrict__ out,
    int rows, int n_head, int kv_heads, long long pos, float scale_log2,
    int window, int ring, const long long* __restrict__ at, const float* __restrict__ sinks,
    int n_splits, int split_idx, int g, int tok_off,
    const int8_t* __restrict__ kcodes, const uint16_t* __restrict__ kscales,
    const int8_t* __restrict__ pfx_kcodes, const uint16_t* __restrict__ pfx_kscales,
    size_t krs, size_t kss,
    const int8_t* __restrict__ vcodes, const uint16_t* __restrict__ vscales,
    const int8_t* __restrict__ pfx_vcodes, const uint16_t* __restrict__ pfx_vscales,
    size_t vrs, size_t vss,
    long long pfx_len) {
#if STRATA_MUSE_MMA
    constexpr int DIM = 128, KEYS = FDEC128_KEYS, ROW = FDEC128_ROW;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int tok = tok_off + w;
    const int head[2] = {g * 16 + gid, g * 16 + gid + 8};

    const long long p0 = at ? at[0] : pos;
    const long long hi = p0 + rows;
    const long long lo = (window > 0) ? max(0LL, p0 - window + 1) : 0LL;
    const long long first_blk = lo / KEYS;
    const long long end_blk = (hi + KEYS - 1) / KEYS;
    const long long total_blks = max(0LL, end_blk - first_blk);
    const long long blk_lo = first_blk + (total_blks * split_idx) / n_splits;
    const long long blk_hi = first_blk + (total_blks * (split_idx + 1)) / n_splits;

    if (blk_lo >= blk_hi && n_splits > 1) {
        if (tok < rows && tig == 0) {
            for (int i = 0; i < 2; ++i) {
                float* pb = part + ((size_t(tok) * n_head + head[i]) * size_t(n_splits) + size_t(split_idx)) * 130u;
                pb[128] = -INFINITY;
                pb[129] = 0.0f;
            }
        }
        return;
    }

    uint32_t qa[8][4];
    for (int k = 0; k < 8; ++k)
        for (int i = 0; i < 2; ++i)
            for (int hi2 = 0; hi2 < 2; ++hi2) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok < rows)
                    x = *reinterpret_cast<const float2*>(q + (size_t(tok) * n_head + head[i]) * DIM + 16 * k +
                                                         8 * hi2 + 2 * tig);
                qa[k][i + 2 * hi2] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }

    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    const long long k_lo = blk_lo * KEYS;
    const long long k_hi = min(hi, blk_hi * KEYS);

    const auto compute_tile = [&](const half (*k_sm)[ROW], const half (*v_sm)[ROW], long long k0) {
        if (tok >= rows) return;
        float s[4][4];
        for (int n = 0; n < 4; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &k_sm[8 * n + (lane & 7)][16 * k + 8 * (lane >> 3)], false);
                mma16816(s[n], qa[k], b);
                mma16816(s[n], qa[k + 1], b + 2);
            }
        }
        float f_scale[2];
        const long long own = p0 + tok;
        for (int i = 0; i < 2; ++i) {
            float mx = -INFINITY;
            for (int n = 0; n < 4; ++n)
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const long long key = k0 + 8 * n + 2 * tig + (j & 1);
                    if (key < lo || key >= k_hi || key > own || (window > 0 && key <= own - window))
                        s[n][j] = -INFINITY;
                    mx = fmaxf(mx, s[n][j]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = (now == -INFINITY) ? 0.0f : now;
            f_scale[i] = exp2f(m[i] - base);
            m[i] = now;
            l[i] *= f_scale[i];
            for (int n = 0; n < 4; ++n)
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = exp2f(s[n][j] - base);
                    l[i] += s[n][j];
                }
        }
        if (!__all_sync(0xffffffffu, f_scale[0] == 1.0f && f_scale[1] == 1.0f)) {
            for (int n = 0; n < 16; ++n) {
                o[n][0] *= f_scale[0];
                o[n][1] *= f_scale[0];
                o[n][2] *= f_scale[1];
                o[n][3] *= f_scale[1];
            }
        }
        for (int k = 0; k < 2; ++k) {
            const uint32_t pa[4] = {half2_bits(s[2 * k][0], s[2 * k][1]), half2_bits(s[2 * k][2], s[2 * k][3]),
                                    half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                                    half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])};
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, &v_sm[16 * k + (lane & 7) + 8 * ((lane >> 3) & 1)][8 * n + 8 * (lane >> 4)], true);
                mma16816(o[n], pa, b);
                mma16816(o[n + 1], pa, b + 2);
            }
        }
    };

    if constexpr (Q8) {
        __shared__ __align__(16) int8_t raw_k[2][KEYS][DIM], raw_v[2][KEYS][DIM];
        __shared__ __align__(16) uint16_t raw_ks[2][KEYS][4], raw_vs[2][KEYS][4];
        __shared__ __align__(16) half ks_h[KEYS][ROW], vs_h[KEYS][ROW];

        const auto fetch_raw = [&](int st, long long k0) {
            const int r = int(threadIdx.x) >> 3;
            const int c = (int(threadIdx.x) & 7) << 4;
            const long long key = k0 + r;
            const bool ok = (key >= lo && key < k_hi);
            const bool in_pfx = ok && (pfx_len > 0) && (key < pfx_len);
            const size_t row_idx =
                ok ? (pfx_len > 0 ? size_t(in_pfx ? key : (key - pfx_len)) : size_t(ring > 0 ? key % ring : key)) : 0;
            const size_t col = size_t(g) * DIM + size_t(c);
            const int8_t* kc_src = in_pfx ? pfx_kcodes : kcodes;
            const int8_t* vc_src = in_pfx ? pfx_vcodes : vcodes;
            flash_copy_ca16(&raw_k[st][r][c], kc_src + (ok ? row_idx * krs + col : 0), ok);
            flash_copy_ca16(&raw_v[st][r][c], vc_src + (ok ? row_idx * vrs + col : 0), ok);
            if (int(threadIdx.x) < KEYS) {
                const long long ks_key = k0 + int(threadIdx.x);
                const bool kok = (ks_key >= lo && ks_key < k_hi);
                const bool kin_pfx = kok && (pfx_len > 0) && (ks_key < pfx_len);
                const size_t krow = kok ? (pfx_len > 0 ? size_t(kin_pfx ? ks_key : (ks_key - pfx_len))
                                                       : size_t(ring > 0 ? ks_key % ring : ks_key))
                                        : 0;
                const uint16_t* ks_src = kin_pfx ? pfx_kscales : kscales;
                const uint16_t* vs_src = kin_pfx ? pfx_vscales : vscales;
                flash_copy_ca8(&raw_ks[st][threadIdx.x][0], ks_src + (kok ? krow * kss + size_t(g) * 4 : 0), kok);
                flash_copy_ca8(&raw_vs[st][threadIdx.x][0], vs_src + (kok ? krow * vss + size_t(g) * 4 : 0), kok);
            }
            flash_commit();
        };

        if (k_lo < k_hi) {
            fetch_raw(0, k_lo);
            int st = 0;
            for (long long k0 = k_lo; k0 < k_hi; k0 += KEYS, st ^= 1) {
                if (k0 + KEYS < k_hi) {
                    fetch_raw(st ^ 1, k0 + KEYS);
                    flash_wait<1>();
                } else {
                    flash_wait<0>();
                }
                __syncthreads();

#pragma unroll
                for (int i = int(threadIdx.x); i < KEYS * (DIM / 8); i += FDEC128_WARPS * WARP) {
                    const int r = i >> 4, c = (i & 15) << 3;
                    const uint2 kp = *reinterpret_cast<const uint2*>(&raw_k[st][r][c]);
                    *reinterpret_cast<uint4*>(&ks_h[r][c]) = dequant_i8x8_to_h2x4_fast(kp, raw_ks[st][r][c >> 5]);
                    const uint2 vp = *reinterpret_cast<const uint2*>(&raw_v[st][r][c]);
                    *reinterpret_cast<uint4*>(&vs_h[r][c]) = dequant_i8x8_to_h2x4_fast(vp, raw_vs[st][r][c >> 5]);
                }
                __syncthreads();
                compute_tile(ks_h, vs_h, k0);
                __syncthreads();
            }
        }
    } else {
        __shared__ __align__(16) half ks[2][KEYS][ROW], vs[2][KEYS][ROW];
        const auto fetch = [&](int buf, long long k0) {
            for (int i = int(threadIdx.x); i < KEYS * (DIM / 8); i += FDEC128_WARPS * WARP) {
                const int r = i >> 4, c = (i & 15) << 3;
                const long long key = k0 + r;
                const bool ok = (key >= lo && key < k_hi);
                const bool in_pfx = ok && (pfx_len > 0) && (key < pfx_len);
                const size_t row_idx =
                    ok ? (pfx_len > 0 ? size_t(in_pfx ? key : (key - pfx_len)) : size_t(ring > 0 ? key % ring : key))
                       : 0;
                const size_t at_kv = ok ? (row_idx * kv_heads + g) * DIM + c : 0;
                const half* kc_src = in_pfx ? pfx_kcache : kcache;
                const half* vc_src = in_pfx ? pfx_vcache : vcache;
                flash_copy_ca16(&ks[buf][r][c], kc_src + at_kv, ok);
                flash_copy_ca16(&vs[buf][r][c], vc_src + at_kv, ok);
            }
            flash_commit();
        };

        if (k_lo < k_hi) {
            fetch(0, k_lo);
            int buf = 0;
            for (long long k0 = k_lo; k0 < k_hi; k0 += KEYS, buf ^= 1) {
                __syncthreads();
                if (k0 + KEYS < k_hi) {
                    fetch(buf ^ 1, k0 + KEYS);
                    flash_wait<1>();
                } else {
                    flash_wait<0>();
                }
                __syncthreads();
                compute_tile(ks[buf], vs[buf], k0);
            }
        }
    }

    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (tok >= rows) continue;
        if (n_splits == 1) {
            float f = 1.0f;
            if (sinks) {
                const float sink = sinks[head[i]] * 1.44269504f, now = fmaxf(m[i], sink);
                const float base = (now == -INFINITY) ? 0.0f : now;
                f = (m[i] == -INFINITY) ? 0.0f : exp2f(m[i] - base);
                l[i] = l[i] * f + exp2f(sink - base);
            }
            const float inv_l = (l[i] > 0.0f) ? (f / l[i]) : 0.0f;
            float* y = out + (size_t(tok) * n_head + head[i]) * DIM + 2 * tig;
            for (int n = 0; n < 16; ++n)
                *reinterpret_cast<float2*>(y + 8 * n) = make_float2(o[n][2 * i] * inv_l, o[n][2 * i + 1] * inv_l);
        } else {
            float* pb = part + ((size_t(tok) * n_head + head[i]) * size_t(n_splits) + size_t(split_idx)) * 130u;
            if (m[i] != -INFINITY) {
                float* py = pb + 2 * tig;
                for (int n = 0; n < 16; ++n)
                    *reinterpret_cast<float2*>(py + 8 * n) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
            }
            if (tig == 0) {
                pb[128] = m[i];
                pb[129] = l[i];
            }
        }
    }
#else
    (void) q; (void) kcache; (void) vcache; (void) pfx_kcache; (void) pfx_vcache; (void) part; (void) out;
    (void) rows; (void) n_head; (void) kv_heads; (void) pos; (void) scale_log2; (void) window; (void) ring;
    (void) at; (void) sinks; (void) n_splits; (void) split_idx; (void) g; (void) tok_off;
    (void) kcodes; (void) kscales; (void) pfx_kcodes; (void) pfx_kscales; (void) krs; (void) kss;
    (void) vcodes; (void) vscales; (void) pfx_vcodes; (void) pfx_vscales; (void) vrs; (void) vss; (void) pfx_len;
#endif
}

template <bool Q8>
__global__ void __launch_bounds__(FDEC128_WARPS * WARP)
attn_flash_decode128_g16_2seg_kernel(
    const float* __restrict__ q,
    const half* __restrict__ kcache, const half* __restrict__ vcache,
    const half* __restrict__ pfx_kcache, const half* __restrict__ pfx_vcache,
    float* __restrict__ part, float* __restrict__ out,
    int rows, int n_head, int kv_heads, long long pos, float scale_log2,
    int window, int ring, const long long* __restrict__ at, const float* __restrict__ sinks,
    int n_splits,
    const int8_t* __restrict__ kcodes, const uint16_t* __restrict__ kscales,
    const int8_t* __restrict__ pfx_kcodes, const uint16_t* __restrict__ pfx_kscales,
    size_t krs, size_t kss,
    const int8_t* __restrict__ vcodes, const uint16_t* __restrict__ vscales,
    const int8_t* __restrict__ pfx_vcodes, const uint16_t* __restrict__ pfx_vscales,
    size_t vrs, size_t vss, long long pfx_len) {
    attn_flash_decode128_g16_2seg_body<Q8>(q, kcache, vcache, pfx_kcache, pfx_vcache, part, out, rows, n_head,
                                           kv_heads, pos, scale_log2, window, ring, at, sinks, n_splits,
                                           int(blockIdx.x), int(blockIdx.y), int(blockIdx.z) * 8,
                                           kcodes, kscales, pfx_kcodes, pfx_kscales, krs, kss,
                                           vcodes, vscales, pfx_vcodes, pfx_vscales, vrs, vss, pfx_len);
}

template <bool Q8>
__global__ void __launch_bounds__(FDEC128_WARPS * WARP)
attn_flash_decode128_g16_seqs_2seg_kernel(const MuseSeqs2Seg a, int n_head, int kv_heads, float scale_log2,
                                          int window, int ring, int max_row_tiles) {
    const int k = int(blockIdx.z) / max_row_tiles;
    const int rt = int(blockIdx.z) % max_row_tiles;
    const int tok_off = rt * 8;
    const int c = a.tokens[k];
    if (tok_off >= c) return;
    const int ns = flash_dec128_g16_seq_splits(a.keys[k], window, c, a.n);
    if (int(blockIdx.x) >= ns) return;
    const size_t rs = a.rs ? a.rs : size_t(kv_heads) * 128u;
    const size_t ss = rs >> 5;
    attn_flash_decode128_g16_2seg_body<Q8>(
        a.q[k], Q8 ? nullptr : (const half*) a.kc[k], Q8 ? nullptr : (const half*) a.vc[k],
        Q8 ? nullptr : (const half*) a.pfx_kc[k], Q8 ? nullptr : (const half*) a.pfx_vc[k],
        a.score[k], a.out[k], c, n_head, kv_heads, 0LL, scale_log2, window, ring, a.at[k], nullptr,
        ns, int(blockIdx.x), int(blockIdx.y), tok_off,
        Q8 ? a.kc[k] : nullptr, Q8 ? a.ks[k] : nullptr,
        Q8 ? a.pfx_kc[k] : nullptr, Q8 ? a.pfx_ks[k] : nullptr, rs, ss,
        Q8 ? a.vc[k] : nullptr, Q8 ? a.vs[k] : nullptr,
        Q8 ? a.pfx_vc[k] : nullptr, Q8 ? a.pfx_vs[k] : nullptr, rs, ss, a.pfx_len[k]);
}

__global__ void __launch_bounds__(128)
attn_flash_decode128_seqs_2seg_join_kernel(const MuseSeqs2Seg a, int n_head, int window) {
    const int k = int(blockIdx.z);
    const int t = int(blockIdx.y);
    const int c = a.tokens[k];
    if (t >= c) return;
    const int ns = flash_dec128_g16_seq_splits(a.keys[k], window, c, a.n);
    if (ns <= 1) return;
    attn_flash_decode128_join_body(a.score[k], a.out[k], n_head, ns, nullptr, int(blockIdx.x), t);
}

int muse_kernels_ptx() noexcept {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, attn_flash_decode128_g16_kernel<false>) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return a.ptxVersion;
}

int muse_device_sm_count() noexcept {
    static std::atomic<int> sm_cache[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 64;
    }
    int mp = sm_cache[dev].load(std::memory_order_relaxed);
    if (mp <= 0) {
        int val = 0;
        if (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && val > 0) {
            mp = val;
            sm_cache[dev].store(mp, std::memory_order_relaxed);
        } else {
            (void) cudaGetLastError();
            mp = 64;
        }
    }
    return mp;
}

#endif  // STRATA_POLY_MUSE_CUDA_KERNELS

}  // namespace

// ---- Public Host API (CUDA + HIP) ----

void store_q8_rows_ring(const float* x, const RowCaches& caches, int n, const long long* at, int rows, int ring,
                        void* stream) {
    if ((n & 31) != 0) throw std::invalid_argument("store_q8_rows_ring: n is not a multiple of 32");
    if (rows < 1 || rows > RowCaches::kMax) throw std::invalid_argument("store_q8_rows_ring: 1 to 32 rows");
    const int nb = n >> 5;
    store_q8_rows_ring_kernel<<<grid((size_t) nb * rows, 256), 256, 0, cs(stream)>>>(x, caches, n, rows, nb, at, ring);
}

void store_f16_rows_ring(const float* x, const RowHalves& caches, int n, const long long* at, int rows, int ring,
                         void* stream) {
    if (rows < 1 || rows > RowHalves::kMax) throw std::invalid_argument("store_f16_rows_ring: 1 to 32 rows");
    store_f16_rows_ring_kernel<<<grid((size_t) n * rows, 256), 256, 0, cs(stream)>>>(x, caches, n, rows, at, ring);
}

bool flash_dec_g16_enabled() noexcept {
    const int ov = g_flash_dec_g16_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
#if STRATA_POLY_MUSE_CUDA_KERNELS
    return true;
#else
    return false;
#endif
}

void set_flash_dec_g16_for_test(int mode) noexcept {
    g_flash_dec_g16_override.store(mode, std::memory_order_relaxed);
}

bool muse_q8_decode_v2_enabled() noexcept {
    const int ov = g_muse_q8_decode_v2_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
#if STRATA_POLY_MUSE_CUDA_KERNELS
    return STRATA_CUDA_TIER_BOOL("muse_q8_decode_v2");
#else
    return false;
#endif
}

void set_muse_q8_decode_v2_for_test(int mode) noexcept {
    g_muse_q8_decode_v2_override.store(mode, std::memory_order_relaxed);
}

bool attend_seqs_g16_plan(AttnSeqs& a, float* score, size_t score_floats, int chunk, int dim, int n_head,
                          int kv_heads, int window, int ring) {
#if !STRATA_POLY_MUSE_CUDA_KERNELS
    (void) a, (void) score, (void) score_floats, (void) chunk, (void) dim, (void) n_head, (void) kv_heads,
        (void) window, (void) ring;
    return false;
#else
    (void) chunk;
    const int per = kv_heads > 0 ? n_head / kv_heads : 0;
    if (dim != 128 || per != 16 || per * kv_heads != n_head) return false;
    if (a.n < 1 || a.n > AttnSeqs::kMax) return false;
    if (!flash_dec_g16_enabled() || muse_kernels_ptx() < 80) return false;
    if (window < 0 || ring < 0 || uintptr_t(score) % 16) return false;
    size_t at = 0;
    for (int k = 0; k < a.n; ++k) {
        const int c = a.tokens[k], keys = a.keys[k];
        if (c < 1 || c > 16 || keys < 1 || !a.q[k] || !a.out[k] || !a.kc[k] || !a.vc[k] || !a.at[k]) return false;
        if (uintptr_t(a.q[k]) % 16) return false;
        if (a.f16) {
            if (uintptr_t(a.kc[k]) % 16 || uintptr_t(a.vc[k]) % 16) return false;
        } else {
            if (!a.ks[k] || !a.vs[k]) return false;
        }
        const int ns = flash_dec128_g16_seq_splits(keys, window, c, a.n);
        const size_t mine = (ns > 1) ? size_t(c) * size_t(n_head) * size_t(ns) * 130u : 0u;
        if (at + mine > score_floats) return false;
        a.score[k] = (ns > 1) ? (score + at) : nullptr;
        a.wt[k] = nullptr;
        at += (mine + 3u) / 4u * 4u;
    }
    return true;
#endif
}

void attend_seqs_g16(const AttnSeqs& a, int dim, int n_head, int kv_heads, float scale, int window, int ring,
                     void* stream) {
#if !STRATA_POLY_MUSE_CUDA_KERNELS
    (void) a, (void) dim, (void) n_head, (void) kv_heads, (void) scale, (void) window, (void) ring, (void) stream;
    throw std::runtime_error("attend_seqs_g16: unsupported on HIP");
#else
    (void) dim;
    int max_splits = 1, max_row_tiles = 1, max_tokens = 1;
    for (int k = 0; k < a.n; ++k) {
        const int c = a.tokens[k];
        max_splits = std::max(max_splits, flash_dec128_g16_seq_splits(a.keys[k], window, c, a.n));
        max_row_tiles = std::max(max_row_tiles, (c + 7) / 8);
        max_tokens = std::max(max_tokens, c);
    }
    const float scale_log2 = scale * 1.44269504f;
    const dim3 sg(max_splits, kv_heads, a.n * max_row_tiles);
    if (a.f16) {
        attn_flash_decode128_g16_seqs_kernel<false><<<sg, FDEC128_WARPS * WARP, 0, cs(stream)>>>(
            a, n_head, kv_heads, scale_log2, window, ring, max_row_tiles);
    } else {
        attn_flash_decode128_g16_seqs_kernel<true><<<sg, FDEC128_WARPS * WARP, 0, cs(stream)>>>(
            a, n_head, kv_heads, scale_log2, window, ring, max_row_tiles);
    }
    if (max_splits > 1) {
        attn_flash_decode128_seqs_join_kernel<<<dim3(n_head, max_tokens, a.n), 128, 0, cs(stream)>>>(a, n_head, window);
    }
#endif
}

// ---- Public Host API (CUDA-only) ----
#if STRATA_POLY_MUSE_CUDA_KERNELS

bool muse_sm80_supported(int dev) noexcept {
    static std::atomic<int> sm80_cache[64];
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (dev < 0 || dev >= 64) return false;
    int st = sm80_cache[dev].load(std::memory_order_relaxed);
    if (st == 0) {
        int major = 0;
        const bool ok =
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            major >= 8 && muse_kernels_ptx() >= 80;
        if (!ok) (void) cudaGetLastError();
        st = ok ? 1 : -1;
        sm80_cache[dev].store(st, std::memory_order_relaxed);
    }
    return st > 0;
}

void store_f16_at_pfx(const float* x, uint16_t* cache, int n, const long long* at, int rows, int ring,
                      int64_t pfx_len, void* stream) {
    const size_t total = size_t(n) * size_t(rows);
    if (!total) return;
    if (pfx_len <= 0) {
        store_f16_at(x, cache, n, at, rows, ring, stream);
        return;
    }
    store_f16_at_pfx_kernel<<<grid(total, 256), 256, 0, cs(stream)>>>(
        x, (half*) cache, n, rows, at, ring, (long long) pfx_len);
}

void store_q8_rows_ring_pfx(const float* x, const MuseRowCachesPfx& caches, int n, const long long* at, int rows,
                            int ring, void* stream) {
    if ((n & 31) != 0 || (caches.rs & 31u) != 0u)
        throw std::invalid_argument("store_q8_rows_ring_pfx: n or rs is not a multiple of 32");
    if (rows < 1 || rows > MuseRowCachesPfx::kMax)
        throw std::invalid_argument("store_q8_rows_ring_pfx: 1 to 32 rows");
    const int nb = n >> 5;
    if (nb <= 0) return;
    const int threads = std::min(nb, 32) * 32;
    store_q8_rows_ring_pfx_kernel<<<dim3(unsigned(rows), 1u, 1u), unsigned(threads), 0, cs(stream)>>>(
        x, caches, n, rows, nb, at, ring);
}

void store_f16_rows_ring_pfx(const float* x, const MuseRowHalvesPfx& caches, int n, const long long* at, int rows,
                             int ring, void* stream) {
    if (rows < 1 || rows > MuseRowHalvesPfx::kMax)
        throw std::invalid_argument("store_f16_rows_ring_pfx: 1 to 32 rows");
    const size_t total = size_t(n) * size_t(rows);
    if (!total) return;
    store_f16_rows_ring_pfx_kernel<<<grid(total, 256), 256, 0, cs(stream)>>>(x, caches, n, rows, at, ring);
}

bool try_attend_g16_muse(const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows,
                         float* score, float* out, int dim, int n_head, int kv_heads, float scale, void* stream,
                         int window, int ring, bool whole, const long long* at, int room, size_t score_floats,
                         Kvq8 kq8, Kvq8 vq8, const float* sinks, float* ml_out) {
    const int per = kv_heads > 0 ? n_head / kv_heads : 0;
    const bool kq = kq8.codes != nullptr, vq = vq8.codes != nullptr;
    if (dim != 128 || per != 16 || per * kv_heads != n_head || whole || ml_out != nullptr || (kq != vq) ||
        rows < 1 || rows > 16 || !flash_dec_g16_enabled() || muse_kernels_ptx() < 80 ||
        (reinterpret_cast<uintptr_t>(q) & 7u) != 0u || (reinterpret_cast<uintptr_t>(out) & 7u) != 0u) {
        return false;
    }
    if (!kq && (uintptr_t(kcache) % 16 != 0 || uintptr_t(vcache) % 16 != 0)) {
        return false;
    }

    const int64_t span_max =
        window > 0 ? std::min<int64_t>((int64_t) window + rows - 1, at ? (int64_t) room : pos + rows)
                   : (at ? (int64_t) room : pos + rows);
    const int row_tiles = (rows + 7) / 8;
    const int by_keys = (int) std::max<int64_t>(1, (span_max + 63) / 64);
    const size_t per_split_floats = size_t(rows) * size_t(n_head) * 130u;
    const int max_splits =
        per_split_floats > 0 ? (int) std::min<size_t>(128u, score_floats / per_split_floats) : 0;
    const int n_splits = (max_splits >= 1) ? std::clamp(by_keys, 1, max_splits) : 1;
    const size_t krs = kq8.rs ? kq8.rs : size_t(kv_heads) * 128u;
    const size_t kss = kq8.ss ? kq8.ss : (krs >> 5);
    const size_t vrs = vq8.rs ? vq8.rs : size_t(kv_heads) * 128u;
    const size_t vss = vq8.ss ? vq8.ss : (vrs >> 5);
    const float scale_log2 = scale * 1.44269504f;

    if (kq && muse_q8_decode_v2_enabled() && muse_sm80_supported() &&
        (uintptr_t(kq8.codes) & 15u) == 0u && (uintptr_t(vq8.codes) & 15u) == 0u &&
        (uintptr_t(kq8.scales) & 7u) == 0u && (uintptr_t(vq8.scales) & 7u) == 0u &&
        (krs & 15u) == 0u && (vrs & 15u) == 0u && (kss & 3u) == 0u && (vss & 3u) == 0u) {
        constexpr size_t v2_cap = 256u;
        const int v2_max_splits =
            per_split_floats > 0 ? (int) std::min<size_t>(v2_cap, score_floats / per_split_floats) : 0;
        if (kv_heads == 2 && window == 0 && span_max >= 32768 && v2_max_splits >= 57 &&
            kq8.scales != nullptr && vq8.scales != nullptr &&
            (reinterpret_cast<uintptr_t>(score) & 7u) == 0u && is_sm89_24g_linux_hw()) {
            constexpr int kSm89Splits = 57;
            if (rows <= 8) {
                if (ensure_fdec_v2_k64_smem_attr(cs(stream))) {
                    const dim3 sg_k64(kSm89Splits, kv_heads, 1);
                    attn_flash_decode128_g16_q8_v2_k64_cg_kernel<<<sg_k64, FDEC128_WARPS * WARP,
                                                                   kFdecV2K64SmemBytes, cs(stream)>>>(
                        q, score, out, rows, n_head, kv_heads, (long long) pos, scale_log2, window, ring, at, sinks,
                        kSm89Splits, kq8.codes, kq8.scales, krs, kss, vq8.codes, vq8.scales, vrs, vss);
                    attn_flash_decode128_join_kernel<<<dim3(n_head, rows), 128, 0, cs(stream)>>>(
                        score, out, n_head, kSm89Splits, sinks);
                    return true;
                }
            } else {
                const dim3 sg_m16(kSm89Splits, kv_heads, 1);
                attn_flash_decode128_g16_q8_v2_m16_cg_kernel<<<sg_m16, 16 * WARP, 0, cs(stream)>>>(
                    q, score, out, rows, n_head, kv_heads, (long long) pos, scale_log2, window, ring, at, sinks,
                    kSm89Splits, kq8.codes, kq8.scales, krs, kss, vq8.codes, vq8.scales, vrs, vss);
                attn_flash_decode128_join_kernel<<<dim3(n_head, rows), 128, 0, cs(stream)>>>(
                    score, out, n_head, kSm89Splits, sinks);
                return true;
            }
        }
        int v2_splits = (v2_max_splits >= 1) ? std::clamp(by_keys, 1, std::min(v2_max_splits, 128)) : 1;
        const int sm_count = muse_device_sm_count();
        if (kv_heads == 2 && cuda_detail::cuda_tier_muse_attn_high_sm(sm_count) && v2_max_splits >= 1) {
            const int base_ctas = kv_heads * row_tiles;
            const int w1 = std::max(1, sm_count / base_ctas);
            const int w2 = std::max(1, (2 * sm_count) / base_ctas);
            if (span_max >= 131072 && v2_max_splits >= w2) {
                v2_splits = w2;
            } else if (span_max >= 32768 && v2_max_splits >= w1) {
                v2_splits = w1;
            } else {
                v2_splits = std::clamp(by_keys, 1, std::min(v2_max_splits, w1));
            }
        }
        const dim3 sg_v2(v2_splits, kv_heads, row_tiles);
        attn_flash_decode128_g16_q8_v2_kernel<<<sg_v2, FDEC128_WARPS * WARP, 0, cs(stream)>>>(
            q, score, out, rows, n_head, kv_heads, (long long) pos, scale_log2, window, ring, at, sinks,
            v2_splits, kq8.codes, kq8.scales, krs, kss, vq8.codes, vq8.scales, vrs, vss);
        if (v2_splits > 1) {
            if (v2_splits <= 128) {
                attn_flash_decode128_join_kernel<<<dim3(n_head, rows), 128, 0, cs(stream)>>>(
                    score, out, n_head, v2_splits, sinks);
            } else {
                attn_flash_decode128_join_v2_kernel<<<dim3(n_head, rows), 128, 0, cs(stream)>>>(
                    score, out, n_head, v2_splits, sinks);
            }
        }
        return true;
    }

    const dim3 sg(n_splits, kv_heads, row_tiles);
    if (kq) {
        attn_flash_decode128_g16_kernel<true><<<sg, FDEC128_WARPS * WARP, 0, cs(stream)>>>(
            q, nullptr, nullptr, score, out, rows, n_head, kv_heads, (long long) pos, scale_log2, window, ring,
            at, sinks, n_splits, kq8.codes, kq8.scales, krs, kss, vq8.codes, vq8.scales, vrs, vss);
    } else {
        attn_flash_decode128_g16_kernel<false><<<sg, FDEC128_WARPS * WARP, 0, cs(stream)>>>(
            q, (const half*) kcache, (const half*) vcache, score, out, rows, n_head, kv_heads, (long long) pos,
            scale_log2, window, ring, at, sinks, n_splits, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, 0);
    }
    if (n_splits > 1) {
        attn_flash_decode128_join_kernel<<<dim3(n_head, rows), 128, 0, cs(stream)>>>(score, out, n_head, n_splits,
                                                                                     sinks);
    }
    return true;
}

bool attend_g16_q8_v2_sm89_for_test(const float* q, int64_t pos, int rows, float* score, float* out, int dim,
                                    int n_head, int kv_heads, float scale, void* stream, int ring,
                                    const long long* at, int room, size_t score_floats, Kvq8 kq8, Kvq8 vq8,
                                    const float* sinks, bool use_k64_m16) {
    const int per = kv_heads > 0 ? n_head / kv_heads : 0;
    const size_t krs = kq8.rs ? kq8.rs : size_t(kv_heads) * 128u;
    const size_t kss = kq8.ss ? kq8.ss : (krs >> 5);
    const size_t vrs = vq8.rs ? vq8.rs : size_t(kv_heads) * 128u;
    const size_t vss = vq8.ss ? vq8.ss : (vrs >> 5);
    if (dim != 128 || per != 16 || per * kv_heads != n_head || rows < 1 || rows > 16 ||
        !muse_sm80_supported() || kq8.codes == nullptr || vq8.codes == nullptr ||
        kq8.scales == nullptr || vq8.scales == nullptr ||
        (reinterpret_cast<uintptr_t>(q) & 7u) != 0u || (reinterpret_cast<uintptr_t>(out) & 7u) != 0u ||
        (uintptr_t(kq8.codes) & 15u) != 0u || (uintptr_t(vq8.codes) & 15u) != 0u ||
        (uintptr_t(kq8.scales) & 7u) != 0u || (uintptr_t(vq8.scales) & 7u) != 0u ||
        (krs & 15u) != 0u || (vrs & 15u) != 0u || (kss & 3u) != 0u || (vss & 3u) != 0u) {
        return false;
    }
    const size_t per_split_floats = size_t(rows) * size_t(n_head) * 130u;
    const int v2_max_splits =
        per_split_floats > 0 ? (int) std::min<size_t>(256u, score_floats / per_split_floats) : 0;
    if (v2_max_splits < 57) return false;
    (void) room;
    const float scale_log2 = scale * 1.44269504f;
    if (use_k64_m16) {
        constexpr int kSplits = 57;
        if (rows <= 8) {
            if (!ensure_fdec_v2_k64_smem_attr(cs(stream))) return false;
            attn_flash_decode128_g16_q8_v2_k64_cg_kernel<<<dim3(kSplits, kv_heads, 1), FDEC128_WARPS * WARP,
                                                           kFdecV2K64SmemBytes, cs(stream)>>>(
                q, score, out, rows, n_head, kv_heads, (long long) pos, scale_log2, 0, ring, at, sinks,
                kSplits, kq8.codes, kq8.scales, krs, kss, vq8.codes, vq8.scales, vrs, vss);
        } else {
            attn_flash_decode128_g16_q8_v2_m16_cg_kernel<<<dim3(kSplits, kv_heads, 1), 16 * WARP, 0, cs(stream)>>>(
                q, score, out, rows, n_head, kv_heads, (long long) pos, scale_log2, 0, ring, at, sinks,
                kSplits, kq8.codes, kq8.scales, krs, kss, vq8.codes, vq8.scales, vrs, vss);
        }
        attn_flash_decode128_join_kernel<<<dim3(n_head, rows), 128, 0, cs(stream)>>>(
            score, out, n_head, kSplits, sinks);
        return true;
    }
    const int ref_splits = (kv_heads == 2 && v2_max_splits >= 114) ? 114 : 57;
    const int row_tiles = (rows + 7) / 8;
    attn_flash_decode128_g16_q8_v2_kernel<<<dim3(ref_splits, kv_heads, row_tiles), FDEC128_WARPS * WARP, 0,
                                            cs(stream)>>>(
        q, score, out, rows, n_head, kv_heads, (long long) pos, scale_log2, 0, ring, at, sinks,
        ref_splits, kq8.codes, kq8.scales, krs, kss, vq8.codes, vq8.scales, vrs, vss);
    attn_flash_decode128_join_kernel<<<dim3(n_head, rows), 128, 0, cs(stream)>>>(
        score, out, n_head, ref_splits, sinks);
    return true;
}

int fdec_v2_k64_smem_state_for_test() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return -1;
    }
    return g_fdec_v2_k64_smem_state[dev].load(std::memory_order_acquire);
}

bool try_attend_batch_flash128_muse(const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos,
                                    int rows, float* out, int dim, int n_head, int kv_heads, float scale, void* stream,
                                    int window, int ring, Kvq8 kq8, Kvq8 vq8, const float* sinks) {
    const int per = kv_heads > 0 ? n_head / kv_heads : 0;
    const bool kq_b = kq8.codes != nullptr, vq_b = vq8.codes != nullptr;
    if (dim != 128 || per != 16 || per * kv_heads != n_head || (kq_b != vq_b) || muse_kernels_ptx() < 80 ||
        (reinterpret_cast<uintptr_t>(q) & 7u) != 0u || (reinterpret_cast<uintptr_t>(out) & 7u) != 0u) {
        return false;
    }
    if (!kq_b && (uintptr_t(kcache) % 16 != 0 || uintptr_t(vcache) % 16 != 0)) {
        return false;
    }
    const size_t width = size_t(kv_heads) * size_t(dim);
    const size_t krs = kq8.rs ? kq8.rs : width;
    const size_t kss = kq8.ss ? kq8.ss : (krs >> 5);
    const size_t vrs = vq8.rs ? vq8.rs : width;
    const size_t vss = vq8.ss ? vq8.ss : (vrs >> 5);
    if (rows >= 256 && sinks == nullptr &&
        attn_flash128_v2::try_launch(q, kcache, vcache, out, rows, n_head, kv_heads, pos, scale, window, ring,
                                     sinks, /*softcap=*/0.0f, kq8.codes, kq8.scales, krs, kss, vq8.codes,
                                     vq8.scales, vrs, vss, stream)) {
        return true;
    }
    const int smem = kq_b ? FLASH128_Q8_SMEM : FLASH128_SMEM;
    const auto launch = [&](auto kernel) {
        if (smem > 48 * 1024) {
            const cudaError_t e =
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("attend_batch: shared memory: ") + cudaGetErrorString(e));
        }
        kernel<<<dim3(grid(rows, kFlash128TokensG16), kv_heads), FLASH128_WARPS * WARP, smem, cs(stream)>>>(
            q, (const half*) kcache, (const half*) vcache, out, rows, n_head, kv_heads, (long long) pos,
            scale * 1.44269504f, window, ring, sinks, kq8.codes, kq8.scales, krs, kss, vq8.codes, vq8.scales,
            vrs, vss);
    };
    if (kq_b) launch(attn_flash128_g16_kernel<true>);
    else launch(attn_flash128_g16_kernel<false>);
    return true;
}

bool attend_g16_2seg(const float* q, const uint16_t* pfx_k16, const uint16_t* pfx_v16, const uint16_t* sfx_k16,
                     const uint16_t* sfx_v16, const int8_t* pfx_kc, const uint16_t* pfx_ks, const int8_t* pfx_vc,
                     const uint16_t* pfx_vs, const int8_t* sfx_kc, const uint16_t* sfx_ks, const int8_t* sfx_vc,
                     const uint16_t* sfx_vs, bool is_q8, int64_t pfx_len, int64_t pos, int rows, float* score,
                     size_t score_floats, float* out, int dim, int n_head, int kv_heads, float scale, int window,
                     int ring, const long long* at, int room, void* stream) {
    const int per = kv_heads > 0 ? n_head / kv_heads : 0;
    if (dim != 128 || per != 16 || per * kv_heads != n_head || rows < 1 || !q || !out) return false;
    if (!muse_sm80_supported()) return false;
    if (at && rows > 16) return false;
    if (pfx_len > 0 && (window != 0 || ring != 0)) return false;
    if ((uintptr_t(q) & 15u) != 0u || (uintptr_t(out) & 7u) != 0u) return false;
    if (score && (uintptr_t(score) & 7u) != 0u) return false;
    const size_t krs = size_t(kv_heads) * 128u;
    const size_t kss = krs >> 5;
    if (is_q8) {
        if (!sfx_kc || !sfx_vc || !sfx_ks || !sfx_vs) return false;
        if ((uintptr_t(sfx_kc) & 15u) != 0u || (uintptr_t(sfx_vc) & 15u) != 0u ||
            (uintptr_t(sfx_ks) & 7u) != 0u || (uintptr_t(sfx_vs) & 7u) != 0u)
            return false;
        if (pfx_len > 0) {
            if (!pfx_kc || !pfx_vc || !pfx_ks || !pfx_vs) return false;
            if ((uintptr_t(pfx_kc) & 15u) != 0u || (uintptr_t(pfx_vc) & 15u) != 0u ||
                (uintptr_t(pfx_ks) & 7u) != 0u || (uintptr_t(pfx_vs) & 7u) != 0u)
                return false;
        }
    } else {
        if (!sfx_k16 || !sfx_v16) return false;
        if ((uintptr_t(sfx_k16) & 15u) != 0u || (uintptr_t(sfx_v16) & 15u) != 0u) return false;
        if (pfx_len > 0) {
            if (!pfx_k16 || !pfx_v16) return false;
            if ((uintptr_t(pfx_k16) & 15u) != 0u || (uintptr_t(pfx_v16) & 15u) != 0u) return false;
        }
    }

    const float scale_log2 = scale * 1.44269504f;
    const size_t row_stride = size_t(n_head) * 128u;
    for (int off = 0; off < rows; off += 16) {
        const int c = std::min(16, rows - off);
        const int64_t cur_pos = pos + off;
        const int64_t span_max =
            window > 0 ? std::min<int64_t>((int64_t) window + c - 1, at ? (int64_t) room : cur_pos + c)
                       : (at ? (int64_t) room : cur_pos + c);
        const int row_tiles = (c + 7) / 8;
        const int by_keys = (int) std::max<int64_t>(1, (span_max + 63) / 64);
        const size_t per_split_floats = size_t(c) * size_t(n_head) * 130u;
        const int max_splits =
            (score && per_split_floats > 0) ? (int) std::min<size_t>(128u, score_floats / per_split_floats) : 0;
        const int n_splits = (max_splits >= 1) ? std::clamp(by_keys, 1, max_splits) : 1;
        const dim3 sg{static_cast<unsigned>(n_splits), static_cast<unsigned>(kv_heads),
                      static_cast<unsigned>(row_tiles)};
        const float* qc = q + size_t(off) * row_stride;
        float* oc = out + size_t(off) * row_stride;
        if (is_q8) {
            attn_flash_decode128_g16_2seg_kernel<true><<<sg, FDEC128_WARPS * WARP, 0, cs(stream)>>>(
                qc, nullptr, nullptr, nullptr, nullptr, score, oc, c, n_head, kv_heads, (long long) cur_pos,
                scale_log2, window, ring, at, nullptr, n_splits, sfx_kc, sfx_ks, pfx_kc, pfx_ks, krs, kss, sfx_vc,
                sfx_vs, pfx_vc, pfx_vs, krs, kss, (long long) pfx_len);
        } else {
            attn_flash_decode128_g16_2seg_kernel<false><<<sg, FDEC128_WARPS * WARP, 0, cs(stream)>>>(
                qc, (const half*) sfx_k16, (const half*) sfx_v16, (const half*) pfx_k16, (const half*) pfx_v16,
                score, oc, c, n_head, kv_heads, (long long) cur_pos, scale_log2, window, ring, at, nullptr, n_splits,
                nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr, 0, 0,
                (long long) pfx_len);
        }
        if (n_splits > 1) {
            attn_flash_decode128_join_kernel<<<dim3{static_cast<unsigned>(n_head), static_cast<unsigned>(c)}, 128, 0,
                                               cs(stream)>>>(score, oc, n_head, n_splits, nullptr);
        }
    }
    return true;
}

bool attend_seqs_g16_2seg_plan(MuseSeqs2Seg& a, float* score, size_t score_floats, int dim, int n_head, int kv_heads,
                               int window, int ring) {
    const int per = kv_heads > 0 ? n_head / kv_heads : 0;
    if (dim != 128 || per != 16 || per * kv_heads != n_head) return false;
    if (a.n < 1 || a.n > MuseSeqs2Seg::kMax) return false;
    if (!muse_sm80_supported()) return false;
    if (window < 0 || ring < 0 || uintptr_t(score) % 16) return false;
    const size_t rs = a.rs ? a.rs : size_t(kv_heads) * 128u;
    const size_t ss = rs >> 5;
    if (!a.f16 && ((rs & 15u) != 0u || (ss & 3u) != 0u)) return false;
    size_t at_off = 0;
    for (int k = 0; k < a.n; ++k) {
        const int c = a.tokens[k], keys = a.keys[k];
        if (c < 1 || c > 16 || keys < 1 || !a.q[k] || !a.out[k] || !a.kc[k] || !a.vc[k] || !a.at[k]) return false;
        if ((uintptr_t(a.q[k]) & 15u) != 0u || (uintptr_t(a.out[k]) & 7u) != 0u) return false;
        if ((uintptr_t(a.kc[k]) & 15u) != 0u || (uintptr_t(a.vc[k]) & 15u) != 0u) return false;
        if (!a.f16) {
            if (!a.ks[k] || !a.vs[k] || (uintptr_t(a.ks[k]) & 7u) != 0u || (uintptr_t(a.vs[k]) & 7u) != 0u)
                return false;
        }
        if (a.pfx_len[k] > 0) {
            if (window != 0 || ring != 0) return false;
            if (!a.pfx_kc[k] || !a.pfx_vc[k] || (uintptr_t(a.pfx_kc[k]) & 15u) != 0u ||
                (uintptr_t(a.pfx_vc[k]) & 15u) != 0u)
                return false;
            if (!a.f16) {
                if (!a.pfx_ks[k] || !a.pfx_vs[k] || (uintptr_t(a.pfx_ks[k]) & 7u) != 0u ||
                    (uintptr_t(a.pfx_vs[k]) & 7u) != 0u)
                    return false;
            }
        }
        const int ns = flash_dec128_g16_seq_splits(keys, window, c, a.n);
        const size_t mine = (ns > 1) ? size_t(c) * size_t(n_head) * size_t(ns) * 130u : 0u;
        if (at_off + mine > score_floats) return false;
        a.score[k] = (ns > 1) ? (score + at_off) : nullptr;
        at_off += (mine + 3u) / 4u * 4u;
    }
    return true;
}

void attend_seqs_g16_2seg(const MuseSeqs2Seg& a, int dim, int n_head, int kv_heads, float scale, int window, int ring,
                          void* stream) {
    (void) dim;
    int max_splits = 1, max_row_tiles = 1, max_tokens = 1;
    for (int k = 0; k < a.n; ++k) {
        const int c = a.tokens[k];
        max_splits = std::max(max_splits, flash_dec128_g16_seq_splits(a.keys[k], window, c, a.n));
        max_row_tiles = std::max(max_row_tiles, (c + 7) / 8);
        max_tokens = std::max(max_tokens, c);
    }
    const float scale_log2 = scale * 1.44269504f;
    const dim3 sg{static_cast<unsigned>(max_splits), static_cast<unsigned>(kv_heads),
                  static_cast<unsigned>(a.n * max_row_tiles)};
    if (a.f16) {
        attn_flash_decode128_g16_seqs_2seg_kernel<false><<<sg, FDEC128_WARPS * WARP, 0, cs(stream)>>>(
            a, n_head, kv_heads, scale_log2, window, ring, max_row_tiles);
    } else {
        attn_flash_decode128_g16_seqs_2seg_kernel<true><<<sg, FDEC128_WARPS * WARP, 0, cs(stream)>>>(
            a, n_head, kv_heads, scale_log2, window, ring, max_row_tiles);
    }
    if (max_splits > 1) {
        attn_flash_decode128_seqs_2seg_join_kernel<<<dim3{static_cast<unsigned>(n_head),
                                                          static_cast<unsigned>(max_tokens),
                                                          static_cast<unsigned>(a.n)},
                                                     128, 0, cs(stream)>>>(a, n_head, window);
    }
}


#endif  // STRATA_POLY_MUSE_CUDA_KERNELS

}  // namespace strata::poly
