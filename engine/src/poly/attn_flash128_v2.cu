// src/poly/attn_flash128_v2.cu - Opt-in Blackwell/Ampere+ Flash128 V2 prompt attention kernels (G=16, D=128)
// for FP16 and Q8_0 KV caches (STRATA_POLY_FLASH128_V2=0|1|2, default OFF=0).
//
// Compiles cleanly on sm_75+ (graceful runtime skip < sm_80, mode 2 -> mode 1 fallback < sm_89),
// sm_120a (Blackwell full-rate FP8/INT8/FP16-acc TC), and HIP (no-op stub).
#include "attn_flash128_v2.hpp"
#include "cuda_tier_query.hpp"
#include "poly_env.hpp"
#include "vram_physical.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_POLY_NO_SM80_CUDA)

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <new>

namespace strata::poly::attn_flash128_v2 {
namespace {

constexpr int kWarps = 8;
constexpr int kWarpSize = 32;
constexpr int kThreads = kWarps * kWarpSize;  // 256
constexpr int kG = 16;
constexpr int kDim = 128;
constexpr int kKeys = 64;
constexpr int kRowF16 = kDim + 8;  // 136 halves = 272 B, 16-byte aligned, bank-conflict-free for ldmatrix

// Dynamic SMEM sizes:
//   V1 (FP16 2-stage dbl-buf): 2 * 2 * 64 * 136 * 2 = 69,632 B (68 KiB)
//   V7A (Q8 2-stage K + CTA-coop V->FP16 swz16 + ks->FP32): 5*64*128 + 3*64*4*2 + 64*4*4 = 43,520 B (42.5 KiB)
//   V5 FP16->E4M3 (overlapped stage + dynamic reduction): 2*64*128 + 2*64*128*2 + 16*4 = 49,216 B (~48.1 KiB)
//   V5 Q8->E4M3 (overlapped stage + dynamic reduction): 4*64*128 + 2*64*4*2 + 16*4 = 33,856 B (~33.1 KiB)
constexpr int kSmemV1F16 = 2 * 2 * kKeys * kRowF16 * int(sizeof(half));
constexpr int kSmemV7Q8 =
    5 * kKeys * kDim + 3 * kKeys * 4 * int(sizeof(uint16_t)) + kKeys * 4 * int(sizeof(float));
constexpr int kSmemV5Fp16 = 2 * kKeys * kDim + 2 * kKeys * kDim * int(sizeof(half)) + 16 * int(sizeof(float));
constexpr int kSmemV5Q8 = 4 * kKeys * kDim + 2 * kKeys * 4 * int(sizeof(uint16_t)) + 16 * int(sizeof(float));

constexpr float kLog2e = 1.4426950408889634f;
constexpr float kFp8Max = 448.0f;
constexpr float kScaleMin = 1e-6f;
constexpr size_t kVramHeadroomBytes = size_t(256) << 20;  // keep >= 256 MiB free before allocating Split-K scratch
constexpr int kMaxDevices = 64;
constexpr int kMaxSplitK = 16;

std::atomic<int> g_mode_override{-1};
std::atomic<int> g_force_splitk{0};

inline cudaStream_t cs(void* s) noexcept { return static_cast<cudaStream_t>(s); }

int parse_mode_env(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 0;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) return 0;
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "safe") == 0 || std::strcmp(v, "SAFE") == 0) return 1;
    if (std::strcmp(v, "2") == 0 || std::strcmp(v, "fp8") == 0 || std::strcmp(v, "FP8") == 0) return 2;
    const int n = std::atoi(v);
    if (n >= 2) return 2;
    return n > 0 ? 1 : 0;
}

// ============================================================================
// Device PTX & Math Helpers
// ============================================================================

__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

// 16-byte XOR swizzle for 128-byte rows (8 x 16B chunks): 0-way bank conflicts for cp.async, LDS, and ldmatrix.
__device__ __forceinline__ int swz16(int row, int row_bytes, int chunk) {
    return row * row_bytes + ((chunk ^ (row & 7)) << 4);
}

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t half2_bits(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// INT8 KV finite-scale guard: non-finite FP16 scales (inf/NaN) read as 0.0f so 0 * inf != NaN.
__device__ __forceinline__ uint16_t kv_q8_finite_hbits(uint16_t h) {
    return (h & 0x7c00u) == 0x7c00u ? 0u : h;
}

__device__ __forceinline__ __half kv_q8_finite_h(uint16_t h) {
    return __ushort_as_half(kv_q8_finite_hbits(h));
}

__device__ __forceinline__ float kv_q8_finite_f32(uint16_t h) {
    return __half2float(kv_q8_finite_h(h));
}

__device__ __forceinline__ uint32_t pack4_s8(float v0, float v1, float v2, float v3, float inv) {
    auto q = [inv](float v) -> uint32_t {
        int qi = __float2int_rn(v * inv);
        qi = max(-127, min(127, qi));
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };
    return q(v0) | (q(v1) << 8) | (q(v2) << 16) | (q(v3) << 24);
}

__device__ __forceinline__ uint32_t pack4_e4m3(float v0, float v1, float v2, float v3) {
    const uint16_t p0 =
        static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 =
        static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v2, v3), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
}

// 1-instruction hardware FP16x4 -> E4M3x4 conversion (zero float unpack / fmul; used when 1.0 <= blk <= 448.0).
__device__ __forceinline__ uint32_t cvt_h2x2_to_e4m3x4(uint32_t h01, uint32_t h23) {
    const __half2_raw r0 = *reinterpret_cast<const __half2_raw*>(&h01);
    const __half2_raw r1 = *reinterpret_cast<const __half2_raw*>(&h23);
    const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(r0, __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(r1, __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
}

// Convert two half2 words (4 halves) scaled by FP32 `inv` to 4 packed E4M3 bytes.
// Scaling in FP32 handles arbitrarily tiny norms (inv up to 1e6) without FP16 overflow.
__device__ __forceinline__ uint32_t cvt_h2x2_scaled_e4m3x4(uint32_t h01, uint32_t h23, float inv) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    return pack4_e4m3(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
}

__device__ __forceinline__ uint32_t cvt_i8x4_scaled_e4m3x4(uint32_t w, float sc) {
    const float c0 = static_cast<float>(static_cast<int8_t>(w & 0xffu)) * sc;
    const float c1 = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xffu)) * sc;
    const float c2 = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xffu)) * sc;
    const float c3 = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xffu)) * sc;
    return pack4_e4m3(c0, c1, c2, c3);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_cg_16(void* dst, const void* src, bool whole) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr(dst)), "l"(src), "r"(whole ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cp_async_ca_8(void* dst, const void* src, bool whole) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(smem_addr(dst)), "l"(src), "r"(whole ? 8 : 0) : "memory");
}

__device__ __forceinline__ void flash_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int AHEAD>
__device__ __forceinline__ void flash_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(AHEAD) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, const void* p, bool trans) {
    const unsigned a = smem_addr(p);
    if (trans) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                     : "r"(a));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                     : "r"(a));
    }
}

__device__ __forceinline__ void mma16816_f32(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma16816_f16_2(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma16832_s8(int& c0, int& c1, int& c2, int& c3, uint32_t a0, uint32_t a1, uint32_t a2,
                                            uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ void mma16832_fp8_e4m3_f32(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c;
    (void) a;
    (void) b0;
    (void) b1;
#endif
}

// ============================================================================
// Split-K Online-Softmax Reduction Kernel (Canonical [sk, rows, n_head, 128])
// ============================================================================
__global__ void __launch_bounds__(128)
splitk_reduce_kernel(const float* __restrict__ sk_o, const float* __restrict__ sk_m, const float* __restrict__ sk_l,
                     float* __restrict__ out, int rows, int n_head, int sk) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_idx = int(blockIdx.x) * 4 + warp;
    const int total_rows = rows * n_head;
    if (row_idx >= total_rows) return;

    const size_t stride_ml = size_t(total_rows);
    const size_t stride_o = size_t(total_rows) * kDim;

    float m_max = -INFINITY;
    for (int s = 0; s < sk; ++s) {
        const float ms = sk_m[size_t(s) * stride_ml + size_t(row_idx)];
        m_max = fmaxf(m_max, ms);
    }

    float l_tot = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (m_max != -INFINITY) {
        for (int s = 0; s < sk; ++s) {
            const float ls = sk_l[size_t(s) * stride_ml + size_t(row_idx)];
            if (ls > 0.0f) {
                const float ms = sk_m[size_t(s) * stride_ml + size_t(row_idx)];
                const float w = exp2f(ms - m_max);
                l_tot += ls * w;
                const float4 os =
                    *reinterpret_cast<const float4*>(sk_o + size_t(s) * stride_o + size_t(row_idx) * kDim + lane * 4);
                acc.x = fmaf(os.x, w, acc.x);
                acc.y = fmaf(os.y, w, acc.y);
                acc.z = fmaf(os.z, w, acc.z);
                acc.w = fmaf(os.w, w, acc.w);
            }
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    *reinterpret_cast<float4*>(out + size_t(row_idx) * kDim + lane * 4) =
        make_float4(acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l);
}

// ============================================================================
// Mode 1 (FP16 KV): V1_FASTEXP_EDGE_F16 (8W, 68 KiB dbl-buf, lossless, optional Split-K + 2-seg CoW)
// ============================================================================
template <bool UseSplitK, bool TwoSeg>
__global__ void __launch_bounds__(kThreads, 1)
v1_fastexp_edge_f16_kernel(const float* __restrict__ q, const half* __restrict__ kcache,
                           const half* __restrict__ vcache, const half* __restrict__ pfx_kcache,
                           const half* __restrict__ pfx_vcache, long long pfx_len, float* __restrict__ out,
                           float* __restrict__ sk_o, float* __restrict__ sk_m, float* __restrict__ sk_l, int rows,
                           int n_head, int kv_heads, long long pos, float scale_log2, int window, int ring, int sk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int DIM = kDim, KEYS = kKeys, ROW = kRowF16, TOKENS = kWarps;
    extern __shared__ __align__(16) half flash_sm[];
    half(*ks)[KEYS][ROW] = reinterpret_cast<half(*)[KEYS][ROW]>(flash_sm);
    half(*vs)[KEYS][ROW] = reinterpret_cast<half(*)[KEYS][ROW]>(flash_sm + 2 * KEYS * ROW);

    const int g = blockIdx.y;
    const int split_id = UseSplitK ? int(blockIdx.z) : 0;
    const int t0 = (int(gridDim.x) - 1 - int(blockIdx.x)) * TOKENS;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int tok_w = t0 + w;
    const int head[2] = {g * kG + gid, g * kG + gid + 8};

    uint32_t qa[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int hi_i = 0; hi_i < 2; ++hi_i) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok_w < rows) {
                    x = *reinterpret_cast<const float2*>(q + (size_t(tok_w) * n_head + head[i]) * DIM + 16 * k +
                                                         8 * hi_i + 2 * tig);
                }
                qa[k][i + 2 * hi_i] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }

    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    const long long hi = pos + min(t0 + TOKENS, rows);
    const long long lo = window > 0 ? max(0LL, pos + t0 - window + 1) : 0LL;
    long long chunk_start = lo;
    long long chunk_end = hi;
    if constexpr (UseSplitK) {
        const long long span = max(0LL, hi - lo);
        const long long n_tiles = (span + KEYS - 1) / KEYS;
        const long long tiles_per_split = (n_tiles + sk - 1) / sk;
        const long long tile_begin = (long long) split_id * tiles_per_split;
        const long long tile_end = min(n_tiles, tile_begin + tiles_per_split);
        chunk_start = lo + tile_begin * KEYS;
        chunk_end = min(hi, lo + tile_end * KEYS);
    }
    const long long own = pos + tok_w;
    const long long tok_lo = window > 0 ? max(0LL, own - window + 1) : 0LL;
    const long long eff_lo = (tok_w < rows) ? (UseSplitK ? max(tok_lo, chunk_start) : tok_lo) : 1LL;
    const long long eff_hi = (tok_w < rows) ? (UseSplitK ? min(own, chunk_end - 1) : own) : -1LL;

    const auto fetch = [&](int buf, long long k0) {
        for (int i = threadIdx.x; i < KEYS * (DIM / 8); i += kThreads) {
            const int r = i >> 4, c = (i & 15) << 3;
            const long long key = k0 + r;
            const bool whole = (key >= chunk_start && key < chunk_end);
            if constexpr (TwoSeg) {
                const bool in_pfx = whole && (key < pfx_len);
                const size_t row_idx = whole ? size_t(in_pfx ? key : (key - pfx_len)) : 0;
                const size_t at = whole ? (row_idx * kv_heads + g) * DIM + c : 0;
                cp_async_cg_16(&ks[buf][r][c], (in_pfx ? pfx_kcache : kcache) + at, whole);
                cp_async_cg_16(&vs[buf][r][c], (in_pfx ? pfx_vcache : vcache) + at, whole);
            } else {
                const size_t at = whole ? (size_t(ring > 0 ? key % ring : key) * kv_heads + g) * DIM + c : 0;
                cp_async_cg_16(&ks[buf][r][c], kcache + at, whole);
                cp_async_cg_16(&vs[buf][r][c], vcache + at, whole);
            }
        }
        flash_commit();
    };

    if (chunk_start < chunk_end) {
        fetch(0, chunk_start);
        int buf = 0;
        for (long long k0 = chunk_start; k0 < chunk_end; k0 += KEYS, buf ^= 1) {
            const bool more = (k0 + KEYS < chunk_end);
            if (more) {
                fetch(buf ^ 1, k0 + KEYS);
                flash_wait<1>();
            } else {
                flash_wait<0>();
            }
            __syncthreads();

            const bool warp_skip = (k0 > eff_hi) || (k0 + KEYS - 1 < eff_lo);
            if (!warp_skip) {
                float s[8][4];
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
                    for (int k = 0; k < 8; k += 2) {
                        uint32_t b[4];
                        ldmatrix_x4(b, &ks[buf][8 * n + (lane & 7)][16 * k + 8 * (lane >> 3)], false);
                        mma16816_f32(s[n], qa[k], b);
                        mma16816_f32(s[n], qa[k + 1], b + 2);
                    }
                }
                const bool interior = (k0 >= eff_lo) && (k0 + KEYS - 1 <= eff_hi);
                float f_scale[2];
                if (interior) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float mx = -INFINITY;
#pragma unroll
                        for (int n = 0; n < 8; ++n) {
                            mx = fmaxf(mx, s[n][2 * i]);
                            mx = fmaxf(mx, s[n][2 * i + 1]);
                        }
                        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                        const float now = fmaxf(m[i], mx);
                        const float base = (now == -INFINITY) ? 0.0f : now;
                        f_scale[i] = fast_exp2(m[i] - base);
                        m[i] = now;
                        l[i] *= f_scale[i];
#pragma unroll
                        for (int n = 0; n < 8; ++n) {
                            s[n][2 * i] = fast_exp2(s[n][2 * i] - base);
                            s[n][2 * i + 1] = fast_exp2(s[n][2 * i + 1] - base);
                            l[i] += s[n][2 * i] + s[n][2 * i + 1];
                        }
                    }
                } else {
                    const int vlo = (eff_lo > k0) ? int(eff_lo - k0) : 0;
                    const int vhi = (eff_hi < k0 + KEYS - 1) ? int(eff_hi - k0) : (KEYS - 1);
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float mx = -INFINITY;
#pragma unroll
                        for (int n = 0; n < 8; ++n) {
                            const int c0 = 8 * n + 2 * tig;
                            if (c0 < vlo || c0 > vhi) s[n][2 * i] = -INFINITY;
                            if (c0 + 1 < vlo || c0 + 1 > vhi) s[n][2 * i + 1] = -INFINITY;
                            mx = fmaxf(mx, s[n][2 * i]);
                            mx = fmaxf(mx, s[n][2 * i + 1]);
                        }
                        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                        const float now = fmaxf(m[i], mx);
                        const float base = (now == -INFINITY) ? 0.0f : now;
                        f_scale[i] = fast_exp2(m[i] - base);
                        m[i] = now;
                        l[i] *= f_scale[i];
#pragma unroll
                        for (int n = 0; n < 8; ++n) {
                            s[n][2 * i] = fast_exp2(s[n][2 * i] - base);
                            s[n][2 * i + 1] = fast_exp2(s[n][2 * i + 1] - base);
                            l[i] += s[n][2 * i] + s[n][2 * i + 1];
                        }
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
                for (int k = 0; k < 4; ++k) {
                    const uint32_t pa[4] = {half2_bits(s[2 * k][0], s[2 * k][1]),
                                            half2_bits(s[2 * k][2], s[2 * k][3]),
                                            half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                                            half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
                    for (int n = 0; n < 16; n += 2) {
                        uint32_t b[4];
                        ldmatrix_x4(b, &vs[buf][16 * k + (lane & 7) + 8 * ((lane >> 3) & 1)][8 * n + 8 * (lane >> 4)],
                                    true);
                        mma16816_f32(o[n], pa, b);
                        mma16816_f32(o[n + 1], pa, b + 2);
                    }
                }
            }
            if (more) __syncthreads();
        }
    }

    const size_t total_rows = size_t(rows) * size_t(n_head);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (tok_w >= rows) continue;
        const size_t row_id = size_t(tok_w) * size_t(n_head) + size_t(head[i]);
        if constexpr (!UseSplitK) {
            float* y = out + row_id * DIM + 2 * tig;
            const float inv_l = l[i] > 0.0f ? (1.0f / l[i]) : 0.0f;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                *reinterpret_cast<float2*>(y + 8 * n) = make_float2(o[n][2 * i] * inv_l, o[n][2 * i + 1] * inv_l);
            }
        } else {
            if (tig == 0) {
                sk_m[size_t(split_id) * total_rows + row_id] = m[i];
                sk_l[size_t(split_id) * total_rows + row_id] = l[i];
            }
            float* y = sk_o + (size_t(split_id) * total_rows + row_id) * DIM + 2 * tig;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                *reinterpret_cast<float2*>(y + 8 * n) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
            }
        }
    }
#else
    (void) q; (void) kcache; (void) vcache; (void) pfx_kcache; (void) pfx_vcache; (void) pfx_len; (void) out;
    (void) sk_o; (void) sk_m; (void) sk_l; (void) rows; (void) n_head; (void) kv_heads;
    (void) pos; (void) scale_log2; (void) window; (void) ring; (void) sk;
#endif
}

// ============================================================================
// Mode 1 (Q8_0 KV): V7A_V2_Q8_INT8_QK_F16ACC_PV_8W
//   8W, 42.5 KiB SMEM (2-stage swz16 K + CTA-cooperative V->FP16 swz16 + ks->FP32),
//   0 redundant warp V decode, Split-K + SWA/ring + optional 2-seg CoW.
// ============================================================================
template <bool TwoSeg>
__global__ void __launch_bounds__(kThreads, 1)
v7a_q8_int8_qk_f16acc_pv_8w_kernel(const float* __restrict__ q, const int8_t* __restrict__ kcodes,
                                   const uint16_t* __restrict__ kscales, size_t krs, size_t kss,
                                   const int8_t* __restrict__ vcodes, const uint16_t* __restrict__ vscales, size_t vrs,
                                   size_t vss, const int8_t* __restrict__ pfx_kcodes,
                                   const uint16_t* __restrict__ pfx_kscales, const int8_t* __restrict__ pfx_vcodes,
                                   const uint16_t* __restrict__ pfx_vscales, long long pfx_len, float* __restrict__ out,
                                   float* __restrict__ sk_o, float* __restrict__ sk_m, float* __restrict__ sk_l,
                                   int rows, int n_head, int kv_heads, long long pos, float scale_log2, int window,
                                   int ring, int sk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int DIM = kDim, KEYS = kKeys, TOKENS = kWarps;
    extern __shared__ __align__(16) uint8_t q8_sm[];
    uint8_t* vc_raw = q8_sm + 2 * KEYS * DIM;                                                     //  8,192 B (linear)
    uint8_t* vh_f16 = q8_sm + 3 * KEYS * DIM;                                                     // 16,384 B (swz16 f16)
    uint16_t(*ks_raw)[KEYS][4] = reinterpret_cast<uint16_t(*)[KEYS][4]>(q8_sm + 5 * KEYS * DIM);  //  1,024 B
    uint16_t(*vs_raw)[4] = reinterpret_cast<uint16_t(*)[4]>(q8_sm + 5 * KEYS * DIM + 2 * KEYS * 4 * 2);  // 512 B
    float(*ks_f32)[4] = reinterpret_cast<float(*)[4]>(q8_sm + 5 * KEYS * DIM + 3 * KEYS * 4 * 2);        // 1,024 B
    const auto kc_buf = [&](int st) -> uint8_t* { return q8_sm + (st ? (KEYS * DIM) : 0); };

    const int g = blockIdx.y;
    const int split_id = blockIdx.z;
    const int t0 = (int(gridDim.x) - 1 - int(blockIdx.x)) * TOKENS;
    const int tid = threadIdx.x;
    const int lane = tid & 31, w = tid >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int tok_w = t0 + w;
    const int head[2] = {g * kG + gid, g * kG + gid + 8};

    // Quantize Q per 32-element sub-block to int8 once before K-loop.
    uint32_t qa_i8[4][4];
    float q_scale[4][2];
#pragma unroll
    for (int sg = 0; sg < 4; ++sg) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float4 x0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 x1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok_w < rows) {
                const float* qp = q + (size_t(tok_w) * n_head + head[i]) * DIM + 32 * sg + 4 * tig;
                x0 = *reinterpret_cast<const float4*>(qp);
                x1 = *reinterpret_cast<const float4*>(qp + 16);
            }
            float amax = fmaxf(fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w))),
                               fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            q_scale[sg][i] = (amax * (1.0f / 127.0f)) * scale_log2;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            qa_i8[sg][i] = pack4_s8(x0.x, x0.y, x0.z, x0.w, inv);
            qa_i8[sg][i + 2] = pack4_s8(x1.x, x1.y, x1.z, x1.w, inv);
        }
    }

    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    const long long hi = pos + min(t0 + TOKENS, rows);
    const long long lo = window > 0 ? max(0LL, pos + t0 - window + 1) : 0LL;

    const long long span = max(0LL, hi - lo);
    const long long n_tiles = (span + KEYS - 1) / KEYS;
    const long long tiles_per_split = (n_tiles + sk - 1) / sk;
    const long long tile_begin = (long long) split_id * tiles_per_split;
    const long long tile_end = min(n_tiles, tile_begin + tiles_per_split);
    const long long chunk_start = lo + tile_begin * KEYS;
    const long long chunk_end = min(hi, lo + tile_end * KEYS);

    const long long own = pos + tok_w;
    const long long tok_lo = window > 0 ? max(0LL, own - window + 1) : 0LL;
    const long long eff_lo = (tok_w < rows) ? max(tok_lo, chunk_start) : 1LL;
    const long long eff_hi = (tok_w < rows) ? min(own, chunk_end - 1) : -1LL;

    const auto fetch = [&](int k_stage, long long k0) {
        uint8_t* const kc_dst = kc_buf(k_stage);
#pragma unroll 1
        for (int i = tid; i < KEYS * (DIM / 16); i += kThreads) {
            const int r = i >> 3;
            const int ch = i & 7;
            const long long key = k0 + r;
            const bool whole = (key >= chunk_start && key < chunk_end);
            const bool in_pfx = TwoSeg && whole && (key < pfx_len);
            const size_t row_idx = whole ? (TwoSeg ? size_t(in_pfx ? key : (key - pfx_len))
                                                   : size_t(ring > 0 ? key % ring : key))
                                         : 0;
            const size_t off_k = whole ? row_idx * krs + size_t(g) * DIM + size_t(ch << 4) : 0;
            const size_t off_v = whole ? row_idx * vrs + size_t(g) * DIM + size_t(ch << 4) : 0;
            cp_async_cg_16(kc_dst + swz16(r, DIM, ch), (in_pfx ? pfx_kcodes : kcodes) + off_k, whole);
            cp_async_cg_16(vc_raw + size_t(r) * DIM + size_t(ch << 4), (in_pfx ? pfx_vcodes : vcodes) + off_v, whole);
        }
        if (tid < KEYS) {
            const long long key = k0 + tid;
            const bool whole = (key >= chunk_start && key < chunk_end);
            const bool in_pfx = TwoSeg && whole && (key < pfx_len);
            const size_t row_idx = whole ? (TwoSeg ? size_t(in_pfx ? key : (key - pfx_len))
                                                   : size_t(ring > 0 ? key % ring : key))
                                         : 0;
            const size_t off_ks = whole ? row_idx * kss + size_t(g) * 4 : 0;
            const size_t off_vs = whole ? row_idx * vss + size_t(g) * 4 : 0;
            cp_async_ca_8(&ks_raw[k_stage][tid][0], (in_pfx ? pfx_kscales : kscales) + off_ks, whole);
            cp_async_ca_8(&vs_raw[tid][0], (in_pfx ? pfx_vscales : vscales) + off_vs, whole);
        }
        flash_commit();
    };

    const auto unpack_v_and_ks = [&](int k_stage) {
        // CTA-cooperative V int8 -> swizzled FP16 SMEM (64 rows x 16 groups of 8 elems = 1024 items, 4 iters/thread).
        const __half2 bias = __half2half2(__ushort_as_half(0x6480u));
#pragma unroll 1
        for (int idx = tid; idx < KEYS * 16; idx += kThreads) {
            const int r = idx >> 4;
            const int ch16 = idx & 15;
            const int sg = ch16 >> 2;
            const __half2 sc = __half2half2(kv_q8_finite_h(vs_raw[r][sg]));
            const uint2 raw8 = *reinterpret_cast<const uint2*>(vc_raw + r * DIM + (ch16 << 3));
            const uint32_t u0 = raw8.x ^ 0x80808080u;
            const uint32_t u1 = raw8.y ^ 0x80808080u;
            const uint32_t b0 = __byte_perm(u0, 0x64006400u, 0x7150u);
            const uint32_t b1 = __byte_perm(u0, 0x64006400u, 0x7352u);
            const uint32_t b2 = __byte_perm(u1, 0x64006400u, 0x7150u);
            const uint32_t b3 = __byte_perm(u1, 0x64006400u, 0x7352u);
            const __half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b0), bias), sc);
            const __half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b1), bias), sc);
            const __half2 h2 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b2), bias), sc);
            const __half2 h3 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b3), bias), sc);
            uint4 out4;
            out4.x = *reinterpret_cast<const uint32_t*>(&h0);
            out4.y = *reinterpret_cast<const uint32_t*>(&h1);
            out4.z = *reinterpret_cast<const uint32_t*>(&h2);
            out4.w = *reinterpret_cast<const uint32_t*>(&h3);
            const int dst_off = r * 256 + ((ch16 ^ (r & 7)) << 4);
            *reinterpret_cast<uint4*>(vh_f16 + dst_off) = out4;
        }
        // Cooperative ks_raw[k_stage] -> ks_f32 (64 * 4 = 256 elements = 1 elem/thread).
        {
            const int r = tid >> 2;
            const int sg = tid & 3;
            ks_f32[r][sg] = kv_q8_finite_f32(ks_raw[k_stage][r][sg]);
        }
    };

    if (chunk_start < chunk_end) {
        fetch(0, chunk_start);
        flash_wait<0>();
        __syncthreads();
        int k_stage = 0;
        for (long long k0 = chunk_start; k0 < chunk_end; k0 += KEYS, k_stage ^= 1) {
            // Unpack current tile's V and K-scales cooperatively; after sync, vc_raw & vs_raw are free for next tile.
            unpack_v_and_ks(k_stage);
            __syncthreads();

            const bool more = (k0 + KEYS < chunk_end);
            if (more) {
                fetch(k_stage ^ 1, k0 + KEYS);
            }

            const bool warp_skip = (eff_lo > eff_hi) || (k0 > eff_hi) || (k0 + KEYS - 1 < eff_lo);
            if (!warp_skip) {
                float s[8][4];
#pragma unroll
                for (int n = 0; n < 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;

                // Native INT8 m16n8k32 QK^T directly on raw Q8_0 K codes (zero K dequant).
                uint8_t* const kc_cur = kc_buf(k_stage);
#pragma unroll
                for (int sg = 0; sg < 4; ++sg) {
                    const float dq0 = q_scale[sg][0], dq1 = q_scale[sg][1];
                    const int k_ch = 2 * sg + ((lane >> 3) & 1);
#pragma unroll
                    for (int n = 0; n < 8; n += 2) {
                        const int k_row = 8 * (n + (lane >> 4)) + (lane & 7);
                        uint32_t rb[4];
                        ldmatrix_x4(rb, kc_cur + swz16(k_row, DIM, k_ch), false);

                        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        mma16832_s8(c0, c1, c2, c3, qa_i8[sg][0], qa_i8[sg][1], qa_i8[sg][2], qa_i8[sg][3], rb[0],
                                    rb[1]);
                        mma16832_s8(d0, d1, d2, d3, qa_i8[sg][0], qa_i8[sg][1], qa_i8[sg][2], qa_i8[sg][3], rb[2],
                                    rb[3]);
                        const float ks0 = ks_f32[8 * n + 2 * tig][sg];
                        const float ks1 = ks_f32[8 * n + 2 * tig + 1][sg];
                        const float ks2 = ks_f32[8 * (n + 1) + 2 * tig][sg];
                        const float ks3 = ks_f32[8 * (n + 1) + 2 * tig + 1][sg];
                        s[n][0] = fmaf(static_cast<float>(c0), dq0 * ks0, s[n][0]);
                        s[n][1] = fmaf(static_cast<float>(c1), dq0 * ks1, s[n][1]);
                        s[n][2] = fmaf(static_cast<float>(c2), dq1 * ks0, s[n][2]);
                        s[n][3] = fmaf(static_cast<float>(c3), dq1 * ks1, s[n][3]);
                        s[n + 1][0] = fmaf(static_cast<float>(d0), dq0 * ks2, s[n + 1][0]);
                        s[n + 1][1] = fmaf(static_cast<float>(d1), dq0 * ks3, s[n + 1][1]);
                        s[n + 1][2] = fmaf(static_cast<float>(d2), dq1 * ks2, s[n + 1][2]);
                        s[n + 1][3] = fmaf(static_cast<float>(d3), dq1 * ks3, s[n + 1][3]);
                    }
                }

                // FP32 online softmax with warp-uniform edge mask + fast_exp2.
                const bool interior = (k0 >= eff_lo) && (k0 + KEYS - 1 <= eff_hi);
                const int vlo = interior ? 0 : ((eff_lo > k0) ? int(eff_lo - k0) : 0);
                const int vhi = interior ? (KEYS - 1) : ((eff_hi < k0 + KEYS - 1) ? int(eff_hi - k0) : (KEYS - 1));
                float f_scale[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float mx = -INFINITY;
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        if (!interior) {
                            const int c0 = 8 * n + 2 * tig;
                            if (c0 < vlo || c0 > vhi) s[n][2 * i] = -INFINITY;
                            if (c0 + 1 < vlo || c0 + 1 > vhi) s[n][2 * i + 1] = -INFINITY;
                        }
                        mx = fmaxf(mx, s[n][2 * i]);
                        mx = fmaxf(mx, s[n][2 * i + 1]);
                    }
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                    const float now = fmaxf(m[i], mx);
                    const float base = (now == -INFINITY) ? 0.0f : now;
                    f_scale[i] = fast_exp2(m[i] - base);
                    m[i] = now;
                    l[i] *= f_scale[i];
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        s[n][2 * i] = fast_exp2(s[n][2 * i] - base);
                        s[n][2 * i + 1] = fast_exp2(s[n][2 * i + 1] - base);
                        l[i] += s[n][2 * i] + s[n][2 * i + 1];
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

                // FP16-acc m16n8k16 PV directly from swizzled vh_f16 SMEM, flushed to FP32 O per K-tile.
                uint32_t pa[4][4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    pa[k][0] = half2_bits(s[2 * k][0], s[2 * k][1]);
                    pa[k][1] = half2_bits(s[2 * k][2], s[2 * k][3]);
                    pa[k][2] = half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]);
                    pa[k][3] = half2_bits(s[2 * k + 1][2], s[2 * k + 1][3]);
                }
#pragma unroll
                for (int nb = 0; nb < 16; nb += 2) {
                    uint32_t acc0[2] = {0u, 0u}, acc1[2] = {0u, 0u};
                    const int ch16 = nb + (lane >> 4);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int v_row = 16 * k + (lane & 7) + (((lane >> 3) & 1) << 3);
                        uint32_t r[4];
                        ldmatrix_x4(r, vh_f16 + v_row * 256 + ((ch16 ^ (v_row & 7)) << 4), true);
                        mma16816_f16_2(acc0, pa[k], r[0], r[1]);
                        mma16816_f16_2(acc1, pa[k], r[2], r[3]);
                    }
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc0[0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc0[1]));
                    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&acc1[0]));
                    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&acc1[1]));
                    o[nb][0] += f0.x;
                    o[nb][1] += f0.y;
                    o[nb][2] += f1.x;
                    o[nb][3] += f1.y;
                    o[nb + 1][0] += f2.x;
                    o[nb + 1][1] += f2.y;
                    o[nb + 1][2] += f3.x;
                    o[nb + 1][3] += f3.y;
                }
            }

            if (more) {
                flash_wait<0>();
                __syncthreads();
            }
        }
    }

    const size_t total_rows = size_t(rows) * size_t(n_head);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (tok_w >= rows) continue;
        const size_t row_id = size_t(tok_w) * size_t(n_head) + size_t(head[i]);
        if (sk == 1) {
            float* y = out + row_id * DIM + 2 * tig;
            const float inv_l = l[i] > 0.0f ? (1.0f / l[i]) : 0.0f;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                *reinterpret_cast<float2*>(y + 8 * n) = make_float2(o[n][2 * i] * inv_l, o[n][2 * i + 1] * inv_l);
            }
        } else {
            if (tig == 0) {
                sk_m[size_t(split_id) * total_rows + row_id] = m[i];
                sk_l[size_t(split_id) * total_rows + row_id] = l[i];
            }
            float* y = sk_o + (size_t(split_id) * total_rows + row_id) * DIM + 2 * tig;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                *reinterpret_cast<float2*>(y + 8 * n) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
            }
        }
    }
#else
    (void) q; (void) kcodes; (void) kscales; (void) krs; (void) kss; (void) vcodes; (void) vscales; (void) vrs;
    (void) vss; (void) pfx_kcodes; (void) pfx_kscales; (void) pfx_vcodes; (void) pfx_vscales; (void) pfx_len;
    (void) out; (void) sk_o; (void) sk_m; (void) sk_l; (void) rows; (void) n_head; (void) kv_heads;
    (void) pos; (void) scale_log2; (void) window; (void) ring; (void) sk;
#endif
}

// ============================================================================
// Mode 2 (FP16 KV & Q8_0 KV): V5_FP8_F32ACC_8W / V5_Q8_TO_FP8_8W (sm_89+)
//   Dynamic per-64-key-tile K/V scaling (prevents clipping on +-1000 outliers AND underflow on tiny norms)
//   + native mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 for BOTH QK^T and PV + Global Split-K.
// ============================================================================
template <bool Q8_KV, bool TwoSeg>
__global__ void __launch_bounds__(kThreads, 1)
v5_fp8_f32acc_8w_kernel(const float* __restrict__ q, const half* __restrict__ kcache_f16,
                        const half* __restrict__ vcache_f16, const int8_t* __restrict__ kcodes,
                        const uint16_t* __restrict__ kscales, size_t krs, size_t kss,
                        const int8_t* __restrict__ vcodes, const uint16_t* __restrict__ vscales, size_t vrs,
                        size_t vss, const half* __restrict__ pfx_kcache_f16, const half* __restrict__ pfx_vcache_f16,
                        const int8_t* __restrict__ pfx_kcodes, const uint16_t* __restrict__ pfx_kscales,
                        const int8_t* __restrict__ pfx_vcodes, const uint16_t* __restrict__ pfx_vscales,
                        long long pfx_len, float* __restrict__ out, float* __restrict__ sk_o, float* __restrict__ sk_m,
                        float* __restrict__ sk_l, int rows, int n_head, int kv_heads, long long pos, float scale_log2,
                        int window, int ring, int sk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int DIM = kDim, KEYS = kKeys, TOKENS = kWarps;
    extern __shared__ __align__(16) uint8_t fp8_sm[];

    uint8_t* k_fp8 = fp8_sm;
    uint8_t* v_fp8 = fp8_sm + KEYS * DIM;
    half* k_stage_f16 = nullptr;
    half* v_stage_f16 = nullptr;
    uint8_t* k_stage_i8 = nullptr;
    uint8_t* v_stage_i8 = nullptr;
    uint16_t(*ks_stage)[4] = nullptr;
    uint16_t(*vs_stage)[4] = nullptr;
    float* red_sm = nullptr;

    if constexpr (Q8_KV) {
        k_stage_i8 = fp8_sm + 2 * KEYS * DIM;
        v_stage_i8 = fp8_sm + 3 * KEYS * DIM;
        ks_stage = reinterpret_cast<uint16_t(*)[4]>(fp8_sm + 4 * KEYS * DIM);
        vs_stage = reinterpret_cast<uint16_t(*)[4]>(fp8_sm + 4 * KEYS * DIM + KEYS * 4 * 2);
        red_sm = reinterpret_cast<float*>(fp8_sm + 4 * KEYS * DIM + 2 * KEYS * 4 * 2);
    } else {
        k_stage_f16 = reinterpret_cast<half*>(fp8_sm + 2 * KEYS * DIM);
        v_stage_f16 = k_stage_f16 + KEYS * DIM;
        red_sm = reinterpret_cast<float*>(fp8_sm + 2 * KEYS * DIM + 2 * KEYS * DIM * 2);
    }

    const int g = blockIdx.y;
    const int split_id = blockIdx.z;
    const int t0 = (int(gridDim.x) - 1 - int(blockIdx.x)) * TOKENS;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int tok_w = t0 + w;
    const int head[2] = {g * kG + gid, g * kG + gid + 8};

    // Quantize Q per-row/head into E4M3 (q_scale includes scale_log2).
    uint32_t qa8[4][4];
    float q_scale[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float4 x0[4], x1[4];
        float amax = 0.0f;
#pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
            if (tok_w < rows) {
                const float* qp = q + (size_t(tok_w) * n_head + head[i]) * DIM + 32 * k32 + 4 * tig;
                x0[k32] = *reinterpret_cast<const float4*>(qp);
                x1[k32] = *reinterpret_cast<const float4*>(qp + 16);
            } else {
                x0[k32] = make_float4(0.f, 0.f, 0.f, 0.f);
                x1[k32] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(x0[k32].x), fabsf(x0[k32].y)),
                                     fmaxf(fabsf(x0[k32].z), fabsf(x0[k32].w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(x1[k32].x), fabsf(x1[k32].y)),
                                     fmaxf(fabsf(x1[k32].z), fabsf(x1[k32].w))));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        q_scale[i] = (amax * (1.0f / kFp8Max)) * scale_log2;
        const float q_inv = (amax > 0.0f) ? (kFp8Max / amax) : 0.0f;
#pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
            qa8[k32][i] = pack4_e4m3(x0[k32].x * q_inv, x0[k32].y * q_inv, x0[k32].z * q_inv, x0[k32].w * q_inv);
            qa8[k32][i + 2] = pack4_e4m3(x1[k32].x * q_inv, x1[k32].y * q_inv, x1[k32].z * q_inv, x1[k32].w * q_inv);
        }
    }

    // Running online softmax + per-row dynamic V scale tracker `ov[2]` (0.0f until first non-skipped tile).
    // Invariant: o_reg[i] = (448.0f / ov[i]) * sum_j exp2(score_j - m[i]) * V_j.
    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f}, ov[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    const long long hi = pos + min(t0 + TOKENS, rows);
    const long long lo = window > 0 ? max(0LL, pos + t0 - window + 1) : 0LL;

    const long long span = max(0LL, hi - lo);
    const long long n_tiles = (span + KEYS - 1) / KEYS;
    const long long tiles_per_split = (n_tiles + sk - 1) / sk;
    const long long tile_begin = (long long) split_id * tiles_per_split;
    const long long tile_end = min(n_tiles, tile_begin + tiles_per_split);
    const long long chunk_start = lo + tile_begin * KEYS;
    const long long chunk_end = min(hi, lo + tile_end * KEYS);

    const long long own = pos + tok_w;
    const long long tok_lo = window > 0 ? max(0LL, own - window + 1) : 0LL;
    const long long eff_lo = (tok_w < rows) ? max(tok_lo, chunk_start) : 1LL;
    const long long eff_hi = (tok_w < rows) ? min(own, chunk_end - 1) : -1LL;

    const auto fetch_stage = [&](long long k0) {
        if constexpr (Q8_KV) {
            for (int i = threadIdx.x; i < KEYS * (DIM / 16); i += kThreads) {
                const int r = i >> 3;
                const int ch = i & 7;
                const long long key = k0 + r;
                const bool whole = (key >= chunk_start && key < chunk_end);
                const bool in_pfx = TwoSeg && whole && (key < pfx_len);
                const size_t row_idx = whole ? (TwoSeg ? size_t(in_pfx ? key : (key - pfx_len))
                                                       : size_t(ring > 0 ? key % ring : key))
                                             : 0;
                const size_t off_k = whole ? row_idx * krs + size_t(g) * DIM + size_t(ch << 4) : 0;
                const size_t off_v = whole ? row_idx * vrs + size_t(g) * DIM + size_t(ch << 4) : 0;
                cp_async_cg_16(k_stage_i8 + r * DIM + (ch << 4), (in_pfx ? pfx_kcodes : kcodes) + off_k, whole);
                cp_async_cg_16(v_stage_i8 + r * DIM + (ch << 4), (in_pfx ? pfx_vcodes : vcodes) + off_v, whole);
            }
            for (int r = threadIdx.x; r < KEYS; r += kThreads) {
                const long long key = k0 + r;
                const bool whole = (key >= chunk_start && key < chunk_end);
                const bool in_pfx = TwoSeg && whole && (key < pfx_len);
                const size_t row_idx = whole ? (TwoSeg ? size_t(in_pfx ? key : (key - pfx_len))
                                                       : size_t(ring > 0 ? key % ring : key))
                                             : 0;
                const size_t off_ks = whole ? row_idx * kss + size_t(g) * 4 : 0;
                const size_t off_vs = whole ? row_idx * vss + size_t(g) * 4 : 0;
                cp_async_ca_8(&ks_stage[r][0], (in_pfx ? pfx_kscales : kscales) + off_ks, whole);
                cp_async_ca_8(&vs_stage[r][0], (in_pfx ? pfx_vscales : vscales) + off_vs, whole);
            }
        } else {
            for (int i = threadIdx.x; i < KEYS * (DIM / 8); i += kThreads) {
                const int r = i >> 4, c8 = i & 15;
                const long long key = k0 + r;
                const bool whole = (key >= chunk_start && key < chunk_end);
                const bool in_pfx = TwoSeg && whole && (key < pfx_len);
                const size_t row_idx = whole ? (TwoSeg ? size_t(in_pfx ? key : (key - pfx_len))
                                                       : size_t(ring > 0 ? key % ring : key))
                                             : 0;
                const size_t at = whole ? (row_idx * kv_heads + g) * DIM + size_t(c8 << 3) : 0;
                cp_async_cg_16(k_stage_f16 + r * DIM + (c8 << 3), (in_pfx ? pfx_kcache_f16 : kcache_f16) + at, whole);
                cp_async_cg_16(v_stage_f16 + r * DIM + (c8 << 3), (in_pfx ? pfx_vcache_f16 : vcache_f16) + at, whole);
            }
        }
        flash_commit();
    };

    // Convert staged tile into swizzled E4M3 SMEM with dynamic per-tile k_scale / v_scale.
    const auto convert_stage_to_fp8 = [&](float& out_k_scale, float& out_v_scale) {
        float am_k = 0.0f;
        float am_v = 0.0f;
        if constexpr (Q8_KV) {
            // Exact upper bound from the 256 per-32 scales (1 LDS.U16 per thread, zero extra scan over int8 codes!).
            const int r = threadIdx.x >> 2;
            const int sg = threadIdx.x & 3;
            am_k = 128.0f * fabsf(kv_q8_finite_f32(ks_stage[r][sg]));
            am_v = 128.0f * fabsf(kv_q8_finite_f32(vs_stage[r][sg]));
        } else {
            __half2 mk = __float2half2_rn(0.0f);
            __half2 mv = __float2half2_rn(0.0f);
            for (int i = threadIdx.x; i < KEYS * (DIM / 8); i += kThreads) {
                const int r = i >> 4, c8 = i & 15;
                const uint4 kh = *reinterpret_cast<const uint4*>(k_stage_f16 + r * DIM + (c8 << 3));
                const uint4 vh = *reinterpret_cast<const uint4*>(v_stage_f16 + r * DIM + (c8 << 3));
                mk = __hmax2(mk, __habs2(*reinterpret_cast<const __half2*>(&kh.x)));
                mk = __hmax2(mk, __habs2(*reinterpret_cast<const __half2*>(&kh.y)));
                mk = __hmax2(mk, __habs2(*reinterpret_cast<const __half2*>(&kh.z)));
                mk = __hmax2(mk, __habs2(*reinterpret_cast<const __half2*>(&kh.w)));
                mv = __hmax2(mv, __habs2(*reinterpret_cast<const __half2*>(&vh.x)));
                mv = __hmax2(mv, __habs2(*reinterpret_cast<const __half2*>(&vh.y)));
                mv = __hmax2(mv, __habs2(*reinterpret_cast<const __half2*>(&vh.z)));
                mv = __hmax2(mv, __habs2(*reinterpret_cast<const __half2*>(&vh.w)));
            }
            const float2 fk = __half22float2(mk);
            const float2 fv = __half22float2(mv);
            am_k = fmaxf(fk.x, fk.y);
            am_v = fmaxf(fv.x, fv.y);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            am_k = fmaxf(am_k, __shfl_xor_sync(0xffffffffu, am_k, off));
            am_v = fmaxf(am_v, __shfl_xor_sync(0xffffffffu, am_v, off));
        }
        if (lane == 0) {
            red_sm[w] = am_k;
            red_sm[8 + w] = am_v;
        }
        __syncthreads();
        float blk_k = red_sm[0], blk_v = red_sm[8];
#pragma unroll
        for (int ww = 1; ww < kWarps; ++ww) {
            blk_k = fmaxf(blk_k, red_sm[ww]);
            blk_v = fmaxf(blk_v, red_sm[8 + ww]);
        }
        if constexpr (Q8_KV) {
            out_k_scale = fmaxf(blk_k * (1.0f / kFp8Max), kScaleMin);
            out_v_scale = fmaxf(blk_v * (1.0f / kFp8Max), kScaleMin);
            const float k_inv = 1.0f / out_k_scale;
            const float v_inv = 1.0f / out_v_scale;
            for (int i = threadIdx.x; i < KEYS * (DIM / 16); i += kThreads) {
                const int r = i >> 3;
                const int ch = i & 7;
                const int sg = ch >> 1;
                const float dk = kv_q8_finite_f32(ks_stage[r][sg]) * k_inv;
                const float dv = kv_q8_finite_f32(vs_stage[r][sg]) * v_inv;
                const uint4 ku = *reinterpret_cast<const uint4*>(k_stage_i8 + r * DIM + (ch << 4));
                const uint4 vu = *reinterpret_cast<const uint4*>(v_stage_i8 + r * DIM + (ch << 4));
                *reinterpret_cast<uint4*>(k_fp8 + swz16(r, DIM, ch)) =
                    make_uint4(cvt_i8x4_scaled_e4m3x4(ku.x, dk), cvt_i8x4_scaled_e4m3x4(ku.y, dk),
                               cvt_i8x4_scaled_e4m3x4(ku.z, dk), cvt_i8x4_scaled_e4m3x4(ku.w, dk));
                *reinterpret_cast<uint4*>(v_fp8 + swz16(r, DIM, ch)) =
                    make_uint4(cvt_i8x4_scaled_e4m3x4(vu.x, dv), cvt_i8x4_scaled_e4m3x4(vu.y, dv),
                               cvt_i8x4_scaled_e4m3x4(vu.z, dv), cvt_i8x4_scaled_e4m3x4(vu.w, dv));
            }
        } else {
            // Fast path for normal LLM FP16 tiles (1.0 <= blk <= 448.0): constant scale = 1.0 and
            // 1-instruction hardware FP16x2 -> E4M3x2 conversion (zero float unpack / fmul).
            // Preserves dynamic scaling for >448 outliers and <1.0 tiny norms.
            const bool k_direct = (blk_k <= kFp8Max && blk_k >= 1.0f);
            const bool v_direct = (blk_v <= kFp8Max && blk_v >= 1.0f);
            out_k_scale = k_direct ? 1.0f : fmaxf(blk_k * (1.0f / kFp8Max), kScaleMin);
            out_v_scale = v_direct ? 1.0f : fmaxf(blk_v * (1.0f / kFp8Max), kScaleMin);
            if (k_direct && v_direct) {
                for (int i = threadIdx.x; i < KEYS * (DIM / 8); i += kThreads) {
                    const int r = i >> 4, c8 = i & 15;
                    const int ch = c8 >> 1;
                    const int half8 = (c8 & 1) << 3;
                    const uint4 kh = *reinterpret_cast<const uint4*>(k_stage_f16 + r * DIM + (c8 << 3));
                    *reinterpret_cast<uint2*>(k_fp8 + swz16(r, DIM, ch) + half8) =
                        make_uint2(cvt_h2x2_to_e4m3x4(kh.x, kh.y), cvt_h2x2_to_e4m3x4(kh.z, kh.w));
                    const uint4 vh = *reinterpret_cast<const uint4*>(v_stage_f16 + r * DIM + (c8 << 3));
                    *reinterpret_cast<uint2*>(v_fp8 + swz16(r, DIM, ch) + half8) =
                        make_uint2(cvt_h2x2_to_e4m3x4(vh.x, vh.y), cvt_h2x2_to_e4m3x4(vh.z, vh.w));
                }
            } else {
                const float k_inv = 1.0f / out_k_scale;
                const float v_inv = 1.0f / out_v_scale;
                for (int i = threadIdx.x; i < KEYS * (DIM / 8); i += kThreads) {
                    const int r = i >> 4, c8 = i & 15;
                    const int ch = c8 >> 1;
                    const int half8 = (c8 & 1) << 3;
                    const uint4 kh = *reinterpret_cast<const uint4*>(k_stage_f16 + r * DIM + (c8 << 3));
                    *reinterpret_cast<uint2*>(k_fp8 + swz16(r, DIM, ch) + half8) =
                        k_direct ? make_uint2(cvt_h2x2_to_e4m3x4(kh.x, kh.y), cvt_h2x2_to_e4m3x4(kh.z, kh.w))
                                 : make_uint2(cvt_h2x2_scaled_e4m3x4(kh.x, kh.y, k_inv),
                                              cvt_h2x2_scaled_e4m3x4(kh.z, kh.w, k_inv));
                    const uint4 vh = *reinterpret_cast<const uint4*>(v_stage_f16 + r * DIM + (c8 << 3));
                    *reinterpret_cast<uint2*>(v_fp8 + swz16(r, DIM, ch) + half8) =
                        v_direct ? make_uint2(cvt_h2x2_to_e4m3x4(vh.x, vh.y), cvt_h2x2_to_e4m3x4(vh.z, vh.w))
                                 : make_uint2(cvt_h2x2_scaled_e4m3x4(vh.x, vh.y, v_inv),
                                              cvt_h2x2_scaled_e4m3x4(vh.z, vh.w, v_inv));
                }
            }
        }
    };

    const auto compute_fp8_tile = [&](long long k0, float tile_k_scale, float tile_v_scale) {
        const bool warp_skip = (k0 > eff_hi) || (k0 + KEYS - 1 < eff_lo);
        if (warp_skip) return;

        // 1. QK^T in native FP8 E4M3 m16n8k32.
        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;

#pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
            const int k_ch = 2 * k32 + ((lane >> 3) & 1);
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                const int k_row = 8 * (n + (lane >> 4)) + (lane & 7);
                uint32_t b[4];
                ldmatrix_x4(b, k_fp8 + swz16(k_row, DIM, k_ch), false);
                mma16832_fp8_e4m3_f32(s[n], qa8[k32], b[0], b[1]);
                mma16832_fp8_e4m3_f32(s[n + 1], qa8[k32], b[2], b[3]);
            }
        }

        // Fold q_scale * tile_k_scale BEFORE causal/window masking so -inf * 0 never occurs.
        const float qk_sc0 = q_scale[0] * tile_k_scale;
        const float qk_sc1 = q_scale[1] * tile_k_scale;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            s[n][0] *= qk_sc0;
            s[n][1] *= qk_sc0;
            s[n][2] *= qk_sc1;
            s[n][3] *= qk_sc1;
        }

        // 2. FP32 online softmax + dynamic V-scale piggyback onto O rescaling.
        const bool interior = (k0 >= eff_lo) && (k0 + KEYS - 1 <= eff_hi);
        float o_scale[2];
        float p_mult[2];
        if (interior) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float mx = -INFINITY;
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    mx = fmaxf(mx, s[n][2 * i]);
                    mx = fmaxf(mx, s[n][2 * i + 1]);
                }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                const float now = fmaxf(m[i], mx);
                const float base = (now == -INFINITY) ? 0.0f : now;
                const float f_exp = fast_exp2(m[i] - base);
                m[i] = now;
                l[i] *= f_exp;
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    s[n][2 * i] = fast_exp2(s[n][2 * i] - base);
                    s[n][2 * i + 1] = fast_exp2(s[n][2 * i + 1] - base);
                    l[i] += s[n][2 * i] + s[n][2 * i + 1];
                }
                if (ov[i] == 0.0f || f_exp == 0.0f) {
                    o_scale[i] = 0.0f;
                    ov[i] = tile_v_scale;
                    p_mult[i] = kFp8Max;
                } else if (tile_v_scale >= ov[i] * f_exp) {
                    o_scale[i] = (ov[i] * f_exp) / tile_v_scale;  // guaranteed <= 1.0f, zero overflow
                    ov[i] = tile_v_scale;
                    p_mult[i] = kFp8Max;
                } else {
                    o_scale[i] = f_exp;
                    p_mult[i] = kFp8Max * (tile_v_scale / ov[i]);
                }
            }
        } else {
            const int vlo = (eff_lo > k0) ? int(eff_lo - k0) : 0;
            const int vhi = (eff_hi < k0 + KEYS - 1) ? int(eff_hi - k0) : (KEYS - 1);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float mx = -INFINITY;
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const int c0 = 8 * n + 2 * tig;
                    if (c0 < vlo || c0 > vhi) s[n][2 * i] = -INFINITY;
                    if (c0 + 1 < vlo || c0 + 1 > vhi) s[n][2 * i + 1] = -INFINITY;
                    mx = fmaxf(mx, s[n][2 * i]);
                    mx = fmaxf(mx, s[n][2 * i + 1]);
                }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                const float now = fmaxf(m[i], mx);
                const float base = (now == -INFINITY) ? 0.0f : now;
                const float f_exp = fast_exp2(m[i] - base);
                m[i] = now;
                l[i] *= f_exp;
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    s[n][2 * i] = fast_exp2(s[n][2 * i] - base);
                    s[n][2 * i + 1] = fast_exp2(s[n][2 * i + 1] - base);
                    l[i] += s[n][2 * i] + s[n][2 * i + 1];
                }
                if (ov[i] == 0.0f || f_exp == 0.0f) {
                    o_scale[i] = 0.0f;
                    ov[i] = tile_v_scale;
                    p_mult[i] = kFp8Max;
                } else if (tile_v_scale >= ov[i] * f_exp) {
                    o_scale[i] = (ov[i] * f_exp) / tile_v_scale;  // guaranteed <= 1.0f, zero overflow
                    ov[i] = tile_v_scale;
                    p_mult[i] = kFp8Max;
                } else {
                    o_scale[i] = f_exp;
                    p_mult[i] = kFp8Max * (tile_v_scale / ov[i]);
                }
            }
        }
        if (!__all_sync(0xffffffffu, o_scale[0] == 1.0f && o_scale[1] == 1.0f)) {
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][0] *= o_scale[0];
                o[n][1] *= o_scale[0];
                o[n][2] *= o_scale[1];
                o[n][3] *= o_scale[1];
            }
        }

        // 3. PV in native FP8 E4M3 m16n8k32.
        const float pm0 = p_mult[0], pm1 = p_mult[1];
#pragma unroll
        for (int k32 = 0; k32 < 2; ++k32) {
            const int b0 = 4 * k32;
            const uint32_t pa[4] = {
                pack4_e4m3(s[b0 + 0][0] * pm0, s[b0 + 0][1] * pm0, s[b0 + 1][0] * pm0, s[b0 + 1][1] * pm0),
                pack4_e4m3(s[b0 + 0][2] * pm1, s[b0 + 0][3] * pm1, s[b0 + 1][2] * pm1, s[b0 + 1][3] * pm1),
                pack4_e4m3(s[b0 + 2][0] * pm0, s[b0 + 2][1] * pm0, s[b0 + 3][0] * pm0, s[b0 + 3][1] * pm0),
                pack4_e4m3(s[b0 + 2][2] * pm1, s[b0 + 2][3] * pm1, s[b0 + 3][2] * pm1, s[b0 + 3][3] * pm1)};
            const int v_row = 32 * k32 + lane;
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                uint32_t r[4];
                ldmatrix_x4(r, v_fp8 + swz16(v_row, DIM, db), true);
                mma16832_fp8_e4m3_f32(o[2 * db], pa, __byte_perm(r[0], r[1], 0x6420),
                                      __byte_perm(r[2], r[3], 0x6420));
                mma16832_fp8_e4m3_f32(o[2 * db + 1], pa, __byte_perm(r[0], r[1], 0x7531),
                                      __byte_perm(r[2], r[3], 0x7531));
            }
        }
    };

    if (chunk_start < chunk_end) {
        float cur_k_scale = 1.0f, cur_v_scale = 1.0f;
        fetch_stage(chunk_start);
        flash_wait<0>();
        __syncthreads();
        convert_stage_to_fp8(cur_k_scale, cur_v_scale);
        __syncthreads();
        for (long long k0 = chunk_start; k0 < chunk_end; k0 += KEYS) {
            const bool more = (k0 + KEYS < chunk_end);
            if (more) fetch_stage(k0 + KEYS);
            compute_fp8_tile(k0, cur_k_scale, cur_v_scale);
            if (more) {
                flash_wait<0>();
                __syncthreads();
                convert_stage_to_fp8(cur_k_scale, cur_v_scale);
                __syncthreads();
            }
        }
    }

    // Epilogue: fold ov[i] / 448.0f so both sk==1 output and sk>1 partial sk_o are in exact unscaled units.
    const size_t total_rows = size_t(rows) * size_t(n_head);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (tok_w >= rows) continue;
        const size_t row_id = size_t(tok_w) * size_t(n_head) + size_t(head[i]);
        if (sk == 1) {
            float* y = out + row_id * DIM + 4 * tig;
            const float sc = (l[i] > 0.0f && ov[i] > 0.0f) ? (ov[i] / (kFp8Max * l[i])) : 0.0f;
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                *reinterpret_cast<float4*>(y + 16 * db) =
                    make_float4(o[2 * db][2 * i] * sc, o[2 * db + 1][2 * i] * sc, o[2 * db][2 * i + 1] * sc,
                                o[2 * db + 1][2 * i + 1] * sc);
            }
        } else {
            if (tig == 0) {
                sk_m[size_t(split_id) * total_rows + row_id] = m[i];
                sk_l[size_t(split_id) * total_rows + row_id] = l[i];
            }
            float* y = sk_o + (size_t(split_id) * total_rows + row_id) * DIM + 4 * tig;
            const float sc = (l[i] > 0.0f && ov[i] > 0.0f) ? (ov[i] * (1.0f / kFp8Max)) : 0.0f;
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                *reinterpret_cast<float4*>(y + 16 * db) =
                    make_float4(o[2 * db][2 * i] * sc, o[2 * db + 1][2 * i] * sc, o[2 * db][2 * i + 1] * sc,
                                o[2 * db + 1][2 * i + 1] * sc);
            }
        }
    }
#else
    (void) q; (void) kcache_f16; (void) vcache_f16; (void) kcodes; (void) kscales; (void) krs; (void) kss;
    (void) vcodes; (void) vscales; (void) vrs; (void) vss; (void) pfx_kcache_f16; (void) pfx_vcache_f16;
    (void) pfx_kcodes; (void) pfx_kscales; (void) pfx_vcodes; (void) pfx_vscales; (void) pfx_len;
    (void) out; (void) sk_o; (void) sk_m; (void) sk_l;
    (void) rows; (void) n_head; (void) kv_heads; (void) pos; (void) scale_log2; (void) window; (void) ring; (void) sk;
#endif
}

// ============================================================================
// Per-Device Split-K Scratch & Capability State (Heap-Allocated, Cross-Stream Safe)
// ============================================================================

struct KernelCap {
    bool inited = false;
    bool supported = false;
    int occ = 1;
};

struct DeviceCaps {
    int cc = 0;        // major * 10 + minor (0 = unknown, -1 = error)
    int sm_count = 0;
    KernelCap v1;
    KernelCap v1_sk;
    KernelCap v1_2seg;
    KernelCap v1_sk_2seg;
    KernelCap v7a;
    KernelCap v7a_2seg;
    KernelCap v5_f16;
    KernelCap v5_f16_2seg;
    KernelCap v5_q8;
    KernelCap v5_q8_2seg;
};

struct SplitKState {
    std::mutex mu;
    DeviceCaps caps;
    bool caps_inited = false;

    void* sk_buf = nullptr;
    size_t sk_cap = 0;

    cudaEvent_t last_use_ev = nullptr;
    void* last_use_stream = nullptr;
    bool last_use_pending = false;
    bool last_use_ev_failed = false;

    bool ensure_caps(int dev) noexcept {
        if (caps_inited) return caps.cc > 0;
        int major = 0, minor = 0, mp = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            caps.cc = -1;
            caps_inited = true;
            return false;
        }
        caps.cc = major * 10 + minor;
        caps.sm_count = mp;
        caps_inited = true;
        return caps.cc > 0;
    }

    template <typename KernelT>
    bool ensure_kernel_attr(KernelCap& cap, KernelT kernel, int smem_bytes, bool carve_max, int min_ptx) noexcept {
        if (cap.inited) return cap.supported;
        cap.inited = true;
        cap.supported = false;
        cap.occ = 1;

        // Verify the compiled PTX image actually contains the kernel body (>= min_ptx),
        // preventing silent empty-kernel launches in multi-arch or older-arch binaries.
        cudaFuncAttributes fa{};
        if (cudaFuncGetAttributes(&fa, kernel) != cudaSuccess || fa.ptxVersion < min_ptx) {
            (void) cudaGetLastError();
            return false;
        }
        if (smem_bytes > 48 * 1024) {
            if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
        if (carve_max) {
            (void) cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared);
            (void) cudaGetLastError();
        }
        int occ = 1;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, kThreads, smem_bytes) == cudaSuccess &&
            occ > 0) {
            cap.occ = occ;
        } else {
            (void) cudaGetLastError();
            cap.occ = 1;
        }
        cap.supported = true;
        return true;
    }

    bool ensure_event() noexcept {
        if (last_use_ev != nullptr) return true;
        if (cudaEventCreateWithFlags(&last_use_ev, cudaEventDisableTiming) != cudaSuccess) {
            last_use_ev = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }

    bool wait_other_stream(cudaStream_t s) noexcept {
        if (last_use_ev_failed || !ensure_event()) return false;
        if (last_use_pending && last_use_stream != static_cast<void*>(s)) {
            if (cudaStreamWaitEvent(s, last_use_ev, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
        return true;
    }

    void record_stream_use(cudaStream_t s) noexcept {
        if (!ensure_event() || cudaEventRecord(last_use_ev, s) != cudaSuccess) {
            (void) cudaGetLastError();
            last_use_ev_failed = true;
            return;
        }
        last_use_stream = static_cast<void*>(s);
        last_use_pending = true;
    }

    bool sync_last_use() noexcept {
        if (last_use_ev_failed) return false;
        if (!last_use_pending) return true;
        if (last_use_ev == nullptr) return false;
        if (cudaEventSynchronize(last_use_ev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        last_use_pending = false;
        last_use_stream = nullptr;
        return true;
    }

    bool ensure_sk_buf(size_t need_bytes, cudaStream_t s) noexcept {
        if (need_bytes <= sk_cap && sk_buf != nullptr) return true;
        if (sk_buf != nullptr) {
            if (!sync_last_use()) return false;
            if (cudaStreamSynchronize(s) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            (void) cudaFree(sk_buf);
            sk_buf = nullptr;
            sk_cap = 0;
        }
        const size_t alloc = (need_bytes + 65535u) & ~size_t(65535u);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        size_t free_avail = strata::poly::sizing_free_bytes(free_b);
        if (strata::poly::vram_cap_active()) {
            int cur_dev = -1;
            if (cudaGetDevice(&cur_dev) != cudaSuccess) {
                (void) cudaGetLastError();
                cur_dev = -1;
            }
            free_avail = strata::poly::vram_cap_free_bytes(free_avail, cur_dev);
        }
        if (free_avail < alloc + kVramHeadroomBytes) {
            return false;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, alloc) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        sk_buf = p;
        sk_cap = alloc;
        return true;
    }

    void free_scratch() noexcept {
        if (sk_buf == nullptr) return;
        if (!sync_last_use()) return;
        (void) cudaFree(sk_buf);
        sk_buf = nullptr;
        sk_cap = 0;
        last_use_pending = false;
        last_use_stream = nullptr;
        (void) cudaGetLastError();
    }
};

struct ScopedCudaDevice {
    int prev = -1;
    bool switched = false;
    bool ok = true;

    explicit ScopedCudaDevice(int target_dev) noexcept {
        if (target_dev < 0) return;
        if (cudaGetDevice(&prev) != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
            return;
        }
        if (prev != target_dev) {
            if (cudaSetDevice(target_dev) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
                return;
            }
            switched = true;
        }
    }

    ~ScopedCudaDevice() {
        if (switched) (void) cudaSetDevice(prev);
    }
};

std::atomic<SplitKState*> g_states[kMaxDevices];

bool resolve_device_id(int device, int& out_dev) noexcept {
    if (device >= 0) {
        if (device >= kMaxDevices) return false;
        out_dev = device;
        return true;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) {
        (void) cudaGetLastError();
        return false;
    }
    out_dev = dev;
    return true;
}

SplitKState* state_if_exists(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevices) return nullptr;
    return g_states[dev].load(std::memory_order_acquire);
}

SplitKState* get_state(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevices) return nullptr;
    SplitKState* p = g_states[dev].load(std::memory_order_acquire);
    if (p != nullptr) return p;
    static std::mutex init_mu;
    std::lock_guard<std::mutex> lk(init_mu);
    p = g_states[dev].load(std::memory_order_relaxed);
    if (p == nullptr) {
        p = new (std::nothrow) SplitKState();
        g_states[dev].store(p, std::memory_order_release);
    }
    return p;
}

bool stream_is_capturing(cudaStream_t s) noexcept {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    return cap != cudaStreamCaptureStatusNone;
}

int choose_splitk(int base_ctas, int sm_count, int occ, int64_t kv_end, int rows, int window) noexcept {
    if (window > 0) return 1;
    const int forced = g_force_splitk.load(std::memory_order_relaxed);
    if (forced >= 2) return std::min(forced, kMaxSplitK);
    const int wave = std::max(1, sm_count * std::max(1, occ));
    auto wave_eff = [wave, base_ctas](int s) -> double {
        const int tot = base_ctas * s;
        const int waves = (tot + wave - 1) / wave;
        return static_cast<double>(tot) / static_cast<double>(waves * wave);
    };
    if (rows < 512) {
        if (kv_end < 4096) return 1;
        const int max_by_keys = static_cast<int>(std::min<int64_t>(kMaxSplitK, kv_end / 1024));
        if (max_by_keys <= 1) return 1;
        const int target = std::clamp(wave / std::max(1, base_ctas), 1, max_by_keys);
        if (target >= 2) return target;
        const double base_eff = wave_eff(1);
        if (base_eff >= 0.96) return 1;
        int best_s = 1;
        double best_eff = base_eff;
        for (int s = 2; s <= std::min(4, max_by_keys); ++s) {
            const double e = wave_eff(s);
            if (e >= 0.96) return s;
            if (e > best_eff + 0.01) {
                best_eff = e;
                best_s = s;
            }
        }
        return best_s;
    }
    if (kv_end < 16384) return 1;
    const double base_eff = wave_eff(1);
    if (base_eff >= 0.96) return 1;
    int best_s = 1;
    double best_eff = base_eff;
    for (int s : {2, 3, 4}) {
        if (kv_end / s < 2048) continue;
        const double e = wave_eff(s);
        if (e >= 0.96) return s;
        if (e > best_eff + 0.01) {
            best_eff = e;
            best_s = s;
        }
    }
    return best_s;
}

inline size_t align256(size_t n) noexcept { return (n + 255u) & ~size_t(255u); }

}  // namespace

int mode() noexcept {
    const int ov = g_mode_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 2 ? 2 : ov;
    static const int env_mode = []() noexcept {
        const char* v = strata::poly::env::env_str("STRATA_POLY_FLASH128_V2");
        if (!v || !*v) return -1;
        return parse_mode_env(v);
    }();
    if (env_mode >= 0) return env_mode;
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    return std::clamp(STRATA_CUDA_TIER_INT("flash128_v2_mode", 0), 0, 2);
#else
    return 0;
#endif
}

void set_mode_for_test(int m) noexcept {
    if (m < 0) {
        g_mode_override.store(-1, std::memory_order_relaxed);
    } else {
        g_mode_override.store(m > 2 ? 2 : m, std::memory_order_relaxed);
    }
}

void set_force_splitk_for_test(int sk) noexcept {
    g_force_splitk.store(sk >= 2 ? std::min(sk, kMaxSplitK) : 0, std::memory_order_relaxed);
}

bool device_supported_safe() noexcept {
    int dev = -1;
    if (!resolve_device_id(-1, dev)) return false;
    SplitKState* st = get_state(dev);
    if (st == nullptr) return false;
    std::lock_guard<std::mutex> lk(st->mu);
    if (!st->ensure_caps(dev) || st->caps.cc < 80) return false;
    cudaFuncAttributes fa_v1{}, fa_v7a{};
    if (cudaFuncGetAttributes(&fa_v1, v1_fastexp_edge_f16_kernel<false, false>) != cudaSuccess ||
        fa_v1.ptxVersion < 80 ||
        cudaFuncGetAttributes(&fa_v7a, v7a_q8_int8_qk_f16acc_pv_8w_kernel<false>) != cudaSuccess ||
        fa_v7a.ptxVersion < 80) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool device_supported_fp8() noexcept {
    int dev = -1;
    if (!resolve_device_id(-1, dev)) return false;
    SplitKState* st = get_state(dev);
    if (st == nullptr) return false;
    std::lock_guard<std::mutex> lk(st->mu);
    if (!st->ensure_caps(dev) || st->caps.cc < 89) return false;
    cudaFuncAttributes fa_f16{}, fa_q8{};
    if (cudaFuncGetAttributes(&fa_f16, v5_fp8_f32acc_8w_kernel<false, false>) != cudaSuccess ||
        fa_f16.ptxVersion < 89 ||
        cudaFuncGetAttributes(&fa_q8, v5_fp8_f32acc_8w_kernel<true, false>) != cudaSuccess ||
        fa_q8.ptxVersion < 89) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool try_launch_2seg(const float* q, const uint16_t* kcache, const uint16_t* vcache, float* out, int rows, int n_head,
                     int kv_heads, int64_t pos, float scale, int window, int ring, const float* sinks, float softcap,
                     const int8_t* kcodes, const uint16_t* kscales, size_t krs, size_t kss, const int8_t* vcodes,
                     const uint16_t* vscales, size_t vrs, size_t vss, const uint16_t* pfx_kcache,
                     const uint16_t* pfx_vcache, const int8_t* pfx_kcodes, const uint16_t* pfx_kscales,
                     const int8_t* pfx_vcodes, const uint16_t* pfx_vscales, int64_t pfx_len, void* stream) noexcept {
    const int req_mode = mode();
    if (req_mode <= 0) return false;
    const bool two_seg = (pfx_len > 0);
    if (two_seg && (window != 0 || ring != 0)) return false;
    const bool small_row_ok = two_seg ? (rows >= 16) : (window == 0 && pos >= 4096 && rows >= 16);
    if ((rows < 256 && !small_row_ok) || kv_heads <= 0 || n_head != kv_heads * kG) return false;
    if (sinks != nullptr || softcap > 0.0f) return false;
    if (q == nullptr || out == nullptr) return false;

    const bool is_q8 = (kcodes != nullptr);
    if (is_q8 != (vcodes != nullptr)) return false;
    if (is_q8) {
        if (kscales == nullptr || vscales == nullptr) return false;
        if ((reinterpret_cast<uintptr_t>(kcodes) & 15u) != 0u || (krs & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(vcodes) & 15u) != 0u || (vrs & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(kscales) & 7u) != 0u || (kss & 3u) != 0u ||
            (reinterpret_cast<uintptr_t>(vscales) & 7u) != 0u || (vss & 3u) != 0u) {
            return false;
        }
        if (two_seg) {
            if (pfx_kcodes == nullptr || pfx_vcodes == nullptr || pfx_kscales == nullptr || pfx_vscales == nullptr)
                return false;
            if ((reinterpret_cast<uintptr_t>(pfx_kcodes) & 15u) != 0u ||
                (reinterpret_cast<uintptr_t>(pfx_vcodes) & 15u) != 0u ||
                (reinterpret_cast<uintptr_t>(pfx_kscales) & 7u) != 0u ||
                (reinterpret_cast<uintptr_t>(pfx_vscales) & 7u) != 0u) {
                return false;
            }
        }
    } else {
        if (kcache == nullptr || vcache == nullptr) return false;
        if ((reinterpret_cast<uintptr_t>(kcache) & 15u) != 0u || (reinterpret_cast<uintptr_t>(vcache) & 15u) != 0u) {
            return false;
        }
        if (two_seg) {
            if (pfx_kcache == nullptr || pfx_vcache == nullptr) return false;
            if ((reinterpret_cast<uintptr_t>(pfx_kcache) & 15u) != 0u ||
                (reinterpret_cast<uintptr_t>(pfx_vcache) & 15u) != 0u) {
                return false;
            }
        }
    }

    const cudaStream_t s = cs(stream);
    if (stream_is_capturing(s)) return false;

    int dev = -1;
    if (!resolve_device_id(-1, dev)) return false;
    SplitKState* st = get_state(dev);
    if (st == nullptr) return false;

    int cc = 0;
    int sm_count = 0;
    int eff_mode = 0;
    int occ = 1;
    bool v1_sk_ok = false;
    {
        std::lock_guard<std::mutex> lk(st->mu);
        if (!st->ensure_caps(dev)) return false;
        cc = st->caps.cc;
        sm_count = st->caps.sm_count;
        if (cc < 80) return false;

        // Mode 2 requires runtime sm_89+ AND compiled v5 PTX >= 89; cleanly degrade to mode 1 otherwise.
        if (req_mode >= 2 && cc >= 89) {
            const bool v5_ok =
                is_q8
                    ? (two_seg ? st->ensure_kernel_attr(st->caps.v5_q8_2seg, v5_fp8_f32acc_8w_kernel<true, true>,
                                                        kSmemV5Q8, true, 89)
                               : st->ensure_kernel_attr(st->caps.v5_q8, v5_fp8_f32acc_8w_kernel<true, false>,
                                                        kSmemV5Q8, true, 89))
                    : (two_seg ? st->ensure_kernel_attr(st->caps.v5_f16_2seg, v5_fp8_f32acc_8w_kernel<false, true>,
                                                        kSmemV5Fp16, true, 89)
                               : st->ensure_kernel_attr(st->caps.v5_f16, v5_fp8_f32acc_8w_kernel<false, false>,
                                                        kSmemV5Fp16, true, 89));
            if (v5_ok) {
                eff_mode = 2;
                occ = is_q8 ? (two_seg ? st->caps.v5_q8_2seg.occ : st->caps.v5_q8.occ)
                            : (two_seg ? st->caps.v5_f16_2seg.occ : st->caps.v5_f16.occ);
            }
        }
        if (eff_mode == 0) {
            if (is_q8) {
                const bool v7_ok =
                    two_seg ? st->ensure_kernel_attr(st->caps.v7a_2seg, v7a_q8_int8_qk_f16acc_pv_8w_kernel<true>,
                                                     kSmemV7Q8, true, 80)
                            : st->ensure_kernel_attr(st->caps.v7a, v7a_q8_int8_qk_f16acc_pv_8w_kernel<false>,
                                                     kSmemV7Q8, true, 80);
                if (!v7_ok) return false;
                eff_mode = 1;
                occ = two_seg ? st->caps.v7a_2seg.occ : st->caps.v7a.occ;
            } else {
                const bool v1_ok =
                    two_seg ? st->ensure_kernel_attr(st->caps.v1_2seg, v1_fastexp_edge_f16_kernel<false, true>,
                                                     kSmemV1F16, false, 80)
                            : st->ensure_kernel_attr(st->caps.v1, v1_fastexp_edge_f16_kernel<false, false>,
                                                     kSmemV1F16, false, 80);
                if (!v1_ok) return false;
                if (window == 0) {
                    v1_sk_ok = two_seg
                                   ? st->ensure_kernel_attr(st->caps.v1_sk_2seg,
                                                            v1_fastexp_edge_f16_kernel<true, true>, kSmemV1F16, false,
                                                            80)
                                   : st->ensure_kernel_attr(st->caps.v1_sk, v1_fastexp_edge_f16_kernel<true, false>,
                                                            kSmemV1F16, false, 80);
                }
                eff_mode = 1;
                occ = 1;
            }
        }
    }

    // Vector load/store alignment guards: V1 (sk==1) uses float2 (8B); V7A, V5, and splitk_reduce use float4 (16B).
    const size_t q_align = (eff_mode == 1 && !is_q8) ? 8u : 16u;
    if ((reinterpret_cast<uintptr_t>(q) & (q_align - 1u)) != 0u ||
        (reinterpret_cast<uintptr_t>(out) & (q_align - 1u)) != 0u) {
        return false;
    }

    const int q_blocks = (rows + kWarps - 1) / kWarps;
    const float scale_log2 = scale * kLog2e;
    const int64_t kv_end = pos + static_cast<int64_t>(rows);
    int sk = choose_splitk(q_blocks * kv_heads, sm_count, occ, kv_end, rows, window);
    if (eff_mode == 1 && !is_q8 && sk > 1) {
        if (!v1_sk_ok || (reinterpret_cast<uintptr_t>(out) & 15u) != 0u) sk = 1;
    }

    auto launch_core = [&](int active_sk, float* sk_o, float* sk_m, float* sk_l) -> bool {
        const dim3 grid{static_cast<unsigned>(q_blocks), static_cast<unsigned>(kv_heads),
                        static_cast<unsigned>(active_sk)};
        if (eff_mode == 1 && !is_q8) {
            if (active_sk == 1) {
                if (two_seg) {
                    v1_fastexp_edge_f16_kernel<false, true><<<dim3(unsigned(q_blocks), unsigned(kv_heads)), kThreads,
                                                              kSmemV1F16, s>>>(
                        q, reinterpret_cast<const half*>(kcache), reinterpret_cast<const half*>(vcache),
                        reinterpret_cast<const half*>(pfx_kcache), reinterpret_cast<const half*>(pfx_vcache),
                        static_cast<long long>(pfx_len), out, nullptr, nullptr, nullptr, rows, n_head, kv_heads,
                        static_cast<long long>(pos), scale_log2, window, ring, 1);
                } else {
                    v1_fastexp_edge_f16_kernel<false, false><<<dim3(unsigned(q_blocks), unsigned(kv_heads)), kThreads,
                                                               kSmemV1F16, s>>>(
                        q, reinterpret_cast<const half*>(kcache), reinterpret_cast<const half*>(vcache), nullptr,
                        nullptr, 0LL, out, nullptr, nullptr, nullptr, rows, n_head, kv_heads,
                        static_cast<long long>(pos), scale_log2, window, ring, 1);
                }
            } else {
                if (two_seg) {
                    v1_fastexp_edge_f16_kernel<true, true><<<grid, kThreads, kSmemV1F16, s>>>(
                        q, reinterpret_cast<const half*>(kcache), reinterpret_cast<const half*>(vcache),
                        reinterpret_cast<const half*>(pfx_kcache), reinterpret_cast<const half*>(pfx_vcache),
                        static_cast<long long>(pfx_len), out, sk_o, sk_m, sk_l, rows, n_head, kv_heads,
                        static_cast<long long>(pos), scale_log2, window, ring, active_sk);
                } else {
                    v1_fastexp_edge_f16_kernel<true, false><<<grid, kThreads, kSmemV1F16, s>>>(
                        q, reinterpret_cast<const half*>(kcache), reinterpret_cast<const half*>(vcache), nullptr,
                        nullptr, 0LL, out, sk_o, sk_m, sk_l, rows, n_head, kv_heads, static_cast<long long>(pos),
                        scale_log2, window, ring, active_sk);
                }
            }
        } else if (eff_mode == 1) {
            if (two_seg) {
                v7a_q8_int8_qk_f16acc_pv_8w_kernel<true><<<grid, kThreads, kSmemV7Q8, s>>>(
                    q, kcodes, kscales, krs, kss, vcodes, vscales, vrs, vss, pfx_kcodes, pfx_kscales, pfx_vcodes,
                    pfx_vscales, static_cast<long long>(pfx_len), out, sk_o, sk_m, sk_l, rows, n_head, kv_heads,
                    static_cast<long long>(pos), scale_log2, window, ring, active_sk);
            } else {
                v7a_q8_int8_qk_f16acc_pv_8w_kernel<false><<<grid, kThreads, kSmemV7Q8, s>>>(
                    q, kcodes, kscales, krs, kss, vcodes, vscales, vrs, vss, nullptr, nullptr, nullptr, nullptr, 0LL,
                    out, sk_o, sk_m, sk_l, rows, n_head, kv_heads, static_cast<long long>(pos), scale_log2, window,
                    ring, active_sk);
            }
        } else if (!is_q8) {
            if (two_seg) {
                v5_fp8_f32acc_8w_kernel<false, true><<<grid, kThreads, kSmemV5Fp16, s>>>(
                    q, reinterpret_cast<const half*>(kcache), reinterpret_cast<const half*>(vcache), nullptr, nullptr,
                    0, 0, nullptr, nullptr, 0, 0, reinterpret_cast<const half*>(pfx_kcache),
                    reinterpret_cast<const half*>(pfx_vcache), nullptr, nullptr, nullptr, nullptr,
                    static_cast<long long>(pfx_len), out, sk_o, sk_m, sk_l, rows, n_head, kv_heads,
                    static_cast<long long>(pos), scale_log2, window, ring, active_sk);
            } else {
                v5_fp8_f32acc_8w_kernel<false, false><<<grid, kThreads, kSmemV5Fp16, s>>>(
                    q, reinterpret_cast<const half*>(kcache), reinterpret_cast<const half*>(vcache), nullptr, nullptr,
                    0, 0, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0LL, out, sk_o,
                    sk_m, sk_l, rows, n_head, kv_heads, static_cast<long long>(pos), scale_log2, window, ring,
                    active_sk);
            }
        } else {
            if (two_seg) {
                v5_fp8_f32acc_8w_kernel<true, true><<<grid, kThreads, kSmemV5Q8, s>>>(
                    q, nullptr, nullptr, kcodes, kscales, krs, kss, vcodes, vscales, vrs, vss, nullptr, nullptr,
                    pfx_kcodes, pfx_kscales, pfx_vcodes, pfx_vscales, static_cast<long long>(pfx_len), out, sk_o, sk_m,
                    sk_l, rows, n_head, kv_heads, static_cast<long long>(pos), scale_log2, window, ring, active_sk);
            } else {
                v5_fp8_f32acc_8w_kernel<true, false><<<grid, kThreads, kSmemV5Q8, s>>>(
                    q, nullptr, nullptr, kcodes, kscales, krs, kss, vcodes, vscales, vrs, vss, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, 0LL, out, sk_o, sk_m, sk_l, rows, n_head, kv_heads,
                    static_cast<long long>(pos), scale_log2, window, ring, active_sk);
            }
        }
        if (cudaGetLastError() != cudaSuccess) return false;
        if (active_sk > 1) {
            const int total_rows = rows * n_head;
            const unsigned red_blocks = unsigned((total_rows + 3) / 4);
            splitk_reduce_kernel<<<red_blocks, 128, 0, s>>>(sk_o, sk_m, sk_l, out, rows, n_head, active_sk);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
        return true;
    };

    if (sk > 1) {
        std::lock_guard<std::mutex> lk(st->mu);
        const size_t total_rows = size_t(rows) * size_t(n_head);
        const size_t o_bytes = align256(size_t(sk) * total_rows * kDim * sizeof(float));
        const size_t ml_bytes = align256(size_t(sk) * total_rows * sizeof(float));
        const size_t total_bytes = o_bytes + 2u * ml_bytes;
        if (st->wait_other_stream(s) && st->ensure_sk_buf(total_bytes, s)) {
            uint8_t* base = static_cast<uint8_t*>(st->sk_buf);
            float* sk_o = reinterpret_cast<float*>(base);
            float* sk_m = reinterpret_cast<float*>(base + o_bytes);
            float* sk_l = reinterpret_cast<float*>(base + o_bytes + ml_bytes);
            const bool ok = launch_core(sk, sk_o, sk_m, sk_l);
            st->record_stream_use(s);
            return ok;
        }
        // Tight VRAM or event error: fall back cleanly to sk = 1 (zero scratch required).
        sk = 1;
    }

    return launch_core(1, nullptr, nullptr, nullptr);
}

bool try_launch(const float* q, const uint16_t* kcache, const uint16_t* vcache, float* out, int rows, int n_head,
                int kv_heads, int64_t pos, float scale, int window, int ring, const float* sinks, float softcap,
                const int8_t* kcodes, const uint16_t* kscales, size_t krs, size_t kss, const int8_t* vcodes,
                const uint16_t* vscales, size_t vrs, size_t vss, void* stream) noexcept {
    return try_launch_2seg(q, kcache, vcache, out, rows, n_head, kv_heads, pos, scale, window, ring, sinks, softcap,
                           kcodes, kscales, krs, kss, vcodes, vscales, vrs, vss, nullptr, nullptr, nullptr, nullptr,
                           nullptr, nullptr, 0, stream);
}

void release_scratch(int device) noexcept {
    int dev = -1;
    if (!resolve_device_id(device, dev)) return;
    SplitKState* st = state_if_exists(dev);
    if (st == nullptr) return;
    ScopedCudaDevice guard(dev);
    if (!guard.ok) return;
    std::lock_guard<std::mutex> lk(st->mu);
    st->free_scratch();
}

size_t scratch_bytes(int device) noexcept {
    int dev = -1;
    if (!resolve_device_id(device, dev)) return 0;
    SplitKState* st = state_if_exists(dev);
    if (st == nullptr) return 0;
    std::lock_guard<std::mutex> lk(st->mu);
    return st->sk_cap;
}

}  // namespace strata::poly::attn_flash128_v2

#else  // HIP build: clean no-op stub

namespace strata::poly::attn_flash128_v2 {

int mode() noexcept { return 0; }
void set_mode_for_test(int) noexcept {}
void set_force_splitk_for_test(int) noexcept {}
bool device_supported_safe() noexcept { return false; }
bool device_supported_fp8() noexcept { return false; }

bool try_launch(const float*, const uint16_t*, const uint16_t*, float*, int, int, int, int64_t, float, int, int,
                const float*, float, const int8_t*, const uint16_t*, size_t, size_t, const int8_t*, const uint16_t*,
                size_t, size_t, void*) noexcept {
    return false;
}

bool try_launch_2seg(const float*, const uint16_t*, const uint16_t*, float*, int, int, int, int64_t, float, int, int,
                     const float*, float, const int8_t*, const uint16_t*, size_t, size_t, const int8_t*,
                     const uint16_t*, size_t, size_t, const uint16_t*, const uint16_t*, const int8_t*,
                     const uint16_t*, const int8_t*, const uint16_t*, int64_t, void*) noexcept {
    return false;
}

void release_scratch(int) noexcept {}
size_t scratch_bytes(int) noexcept { return 0; }

}  // namespace strata::poly::attn_flash128_v2

#endif
