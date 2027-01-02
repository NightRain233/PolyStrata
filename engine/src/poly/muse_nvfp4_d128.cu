// src/poly/muse_nvfp4_d128.cu - Dedicated opt-in CUDA SM80+ Tensor-Core NVFP4-G16 D=128 G=16 attention,
// 2-segment KV CoW, multi-sequence decode, and 8-warp Shared-Prefix Cascade Attention kernels
// for Muse Glimmer 1.5 (`--kv nvfp4`); graduated ON for sm120-96g-linux autotune (override STRATA_CUDA_MUSE_NVFP4_D128=0|1).
//
// NVFP4 D=128 layout (72 bytes/head = 64 packed E2M1 bytes + 8 UE4M3 scale bytes):
//   - Row stride = kv_heads * 72 bytes. Head 1 starts at offset 72 (8-byte aligned, NOT 16-byte aligned).
//   - All global->shared copies for NVFP4 K/V use 8-byte `cp.async.ca.shared.global [%0], [%1], 8, %2`.
//   - Zero-spill branchless `__byte_perm` E2M1 + `__nv_cvt_fp8x2_to_halfraw2` UE4M3 exact FP16 dequant.
//   - Static SMEM <= 41,984 B (41 KiB prefill / 26 KiB legacy decode & cascade; 25 KiB wave k32 decode).
//     Wave k64 decode uses 51,200 B (50 KiB) dynamic SMEM configured once lazily outside CUDA Graph capture
//     with automatic capture-safe fallback to legacy static-SMEM decode.
//   - Compiles cleanly on sm_75+ (graceful runtime skip < sm_80) and HIP (clean no-op stubs).
#include "muse_nvfp4_d128.hpp"

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_NO_GPU) && \
    !defined(STRATA_POLY_NO_SM80_CUDA)

#include "cuda_tier_query.hpp"
#include "muse_nvfp4_d128_sm120.hpp"
#include "poly_env.hpp"
#include "qwen4_kv_nvfp4.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define MUSE_NVFP4_SM80 1
#else
#define MUSE_NVFP4_SM80 0
#endif

namespace strata::poly::muse_nvfp4_d128 {
namespace {

constexpr int kWarps = 8;
constexpr int kWarp = 32;
constexpr int kThreads = kWarps * kWarp;   // 256
constexpr int kDim = 128;
constexpr int kKeys = 32;
constexpr int kPrefillKeys = 64;
constexpr int kRow = kDim + 8;             // 136 halves = 272 B (16B aligned, bank-conflict-free ldmatrix)
constexpr size_t kNv4HeadBytes = 72u;      // 64 packed E2M1 bytes + 8 UE4M3 scale bytes
constexpr float kLog2e = 1.4426950408889634f;

std::atomic<int> g_enabled_override{-1};

inline cudaStream_t cs(void* s) noexcept { return static_cast<cudaStream_t>(s); }

int device_sm_count() noexcept {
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

__host__ __device__ __forceinline__ int seq_splits_g16(int keys, int n_seqs) {
    const int by_keys = (keys + 63) / 64;
    const int cap = 128 / (n_seqs > 0 ? n_seqs : 1);
    const int per_seq_cap = cap < 1 ? 1 : (cap > 128 ? 128 : cap);
    const int ns = by_keys < 1 ? 1 : (by_keys < per_seq_cap ? by_keys : per_seq_cap);
    return ns;
}

// ============================================================================
// Device PTX & Exact Zero-Spill NVFP4 Dequant Helpers (SM80+)
// ============================================================================

#if MUSE_NVFP4_SM80
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma16816_f16_2(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float fast_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const half* p, bool trans) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    if (trans) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                     : "r"(a));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                     : "r"(a));
    }
}

__device__ __forceinline__ void cp_async_ca_8(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))),
                    "l"(src),
                    "r"(ok ? 8 : 0)
                 : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kAhead>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kAhead) : "memory");
}

__device__ __forceinline__ uint32_t half2_bits(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t e2m1x2_to_f16x2_bits(uint32_t b) {
    const uint32_t sel = ((b & 7u) << 4) | (((b >> 4) & 7u) << 12);
    return __byte_perm(0x3E3C3800u, 0x46444240u, sel) | ((b & 0x08u) << 12) | ((b & 0x80u) << 24);
}

__device__ __forceinline__ __half2 ue4m3_to_h2(uint8_t sb) {
    const uint32_t clean = (sb < 0x7Fu) ? static_cast<uint32_t>(sb) : 0u;
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(clean), __NV_E4M3);
    const __half2 h2 = *reinterpret_cast<const __half2*>(&hr);
    return __half2half2(__low2half(h2));
}

__device__ __forceinline__ uint4 dequant_nvfp4x8_to_h2x4(uint32_t packed4, uint8_t sb) {
    const __half2 sc = ue4m3_to_h2(sb);
    const uint32_t b0 = e2m1x2_to_f16x2_bits(packed4 & 0xFFu);
    const uint32_t b1 = e2m1x2_to_f16x2_bits((packed4 >> 8) & 0xFFu);
    const uint32_t b2 = e2m1x2_to_f16x2_bits((packed4 >> 16) & 0xFFu);
    const uint32_t b3 = e2m1x2_to_f16x2_bits(packed4 >> 24);
    const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&b0), sc);
    const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&b1), sc);
    const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&b2), sc);
    const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&b3), sc);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    return out;
}
#endif  // MUSE_NVFP4_SM80

// ============================================================================
// Block-128 Reduction & LSE Join Helpers (compiles on all sm_75+ archs)
// ============================================================================

__device__ __forceinline__ float block_sum_128(float x, float* sm) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = x;
    __syncthreads();
    const float s = sm[0] + sm[1] + sm[2] + sm[3];
    __syncthreads();
    return s;
}

__device__ __forceinline__ float block_max_128(float x, float* sm) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = x;
    __syncthreads();
    const float m = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    __syncthreads();
    return m;
}

__device__ __forceinline__ void
join_nvfp4_d128_body(const float* __restrict__ part, float* __restrict__ out,
                     int n_head, int n_splits, int h, int t) {
    __shared__ float sm_red[4];
    __shared__ float sm_w[256];
    const int d = int(threadIdx.x);
    const float* pb = part + (size_t(t) * size_t(n_head) + size_t(h)) * size_t(n_splits) * 130u;
    if (n_splits <= 128) {
        const float ms = (d < n_splits) ? pb[size_t(d) * 130u + 128u] : -INFINITY;
        const float ls = (d < n_splits) ? pb[size_t(d) * 130u + 129u] : 0.0f;
        const float mx = block_max_128(ms, sm_red);
        const float base = (mx == -INFINITY) ? 0.0f : mx;
        const float w = (d < n_splits && ms != -INFINITY) ? exp2f(ms - base) : 0.0f;
        sm_w[d] = w;
        const float tot_l = block_sum_128(w * ls, sm_red);
        float acc = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float ws = sm_w[s];
            if (ws != 0.0f) acc += ws * pb[size_t(s) * 130u + size_t(d)];
        }
        out[(size_t(t) * size_t(n_head) + size_t(h)) * 128u + size_t(d)] = (tot_l > 0.0f) ? (acc / tot_l) : 0.0f;
        return;
    }
    float ms_local = -INFINITY;
    for (int s = d; s < n_splits; s += 128) {
        ms_local = fmaxf(ms_local, pb[size_t(s) * 130u + 128u]);
    }
    const float mx = block_max_128(ms_local, sm_red);
    const float base = (mx == -INFINITY) ? 0.0f : mx;
    float acc = 0.0f;
    float l_local = 0.0f;
    for (int s0 = 0; s0 < n_splits; s0 += 256) {
        const int lim = min(256, n_splits - s0);
        for (int j = d; j < lim; j += 128) {
            const int s = s0 + j;
            const float ms = pb[size_t(s) * 130u + 128u];
            const float ls = pb[size_t(s) * 130u + 129u];
            const float w = (ms != -INFINITY) ? exp2f(ms - base) : 0.0f;
            sm_w[j] = w;
            l_local += w * ls;
        }
        __syncthreads();
        for (int j = 0; j < lim; ++j) {
            const float ws = sm_w[j];
            if (ws != 0.0f) acc += ws * pb[size_t(s0 + j) * 130u + size_t(d)];
        }
        __syncthreads();
    }
    const float tot_l = block_sum_128(l_local, sm_red);
    out[(size_t(t) * size_t(n_head) + size_t(h)) * 128u + size_t(d)] = (tot_l > 0.0f) ? (acc / tot_l) : 0.0f;
}

__global__ void __launch_bounds__(128)
join_nvfp4_d128_kernel(const float* __restrict__ part, float* __restrict__ out, int n_head, int n_splits) {
    join_nvfp4_d128_body(part, out, n_head, n_splits, int(blockIdx.x), int(blockIdx.y));
}

// ============================================================================
// Kernel 1: Fused Multi-Row NVFP4-G16 Store with Per-Row pfx_len CoW Guard
// ============================================================================

__global__ void store_rows_pfx_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                      const RowsPfx caches, int n_kv, int head_dim,
                                      const long long* __restrict__ at) {
    const int trow = int(blockIdx.x);
    const int h = int(blockIdx.y);
    const bool is_v = blockIdx.z != 0u;
    const int tid = int(threadIdx.x);

    // CTA-uniform guard before warp shuffles so immutable prefix rows are never overwritten.
    const long long logical = at[2 * size_t(trow)];
    const long long pfx = caches.pfx_len[trow];
    if (logical < 0 || (pfx > 0 && logical < pfx)) return;
    uint8_t* const base = is_v ? caches.v[trow] : caches.k[trow];
    if (!base) return;

    const float x = (tid < head_dim)
                        ? (is_v ? v : k)[(size_t(trow) * size_t(n_kv) + size_t(h)) * size_t(head_dim) + size_t(tid)]
                        : 0.0f;
    float amax = fabsf(x);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
    const uint8_t sc = kv_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float sf = kv_nvfp4_ue4m3_to_f32(sc);
    const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
    const uint8_t q = kv_nvfp4_f32_to_e2m1(x * inv);
    const uint8_t q_hi = static_cast<uint8_t>(__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(q), 1, 16));

    if (tid < head_dim) {
        const long long dst_row = (pfx > 0) ? (logical - pfx) : logical;
        const size_t packed_bytes = static_cast<size_t>(head_dim >> 1);
        const size_t head_bytes = packed_bytes + static_cast<size_t>(head_dim >> 4);
        uint8_t* dst =
            base + (static_cast<size_t>(dst_row) * static_cast<size_t>(n_kv) + static_cast<size_t>(h)) * head_bytes;
        if ((tid & 1) == 0) dst[tid >> 1] = static_cast<uint8_t>(q | (q_hi << 4));
        if ((tid & 15) == 0) dst[packed_bytes + (tid >> 4)] = sc;
    }
}

// ============================================================================
// Core 2-Segment NVFP4-G16 D=128 G=16 Attention Body (shared by fattn / fdec / seqs)
// ============================================================================

template <bool kTileTightHi>
__device__ __forceinline__ void
nvfp4_d128_2seg_body(
    const float* __restrict__ q,
    const uint8_t* __restrict__ pfx_k, const uint8_t* __restrict__ pfx_v,
    const uint8_t* __restrict__ sfx_k, const uint8_t* __restrict__ sfx_v,
    float* __restrict__ part, float* __restrict__ out,
    int rows, int n_head, int kv_heads, long long pos, float scale_log2,
    const long long* __restrict__ at, int n_splits, int split_idx, int g, int tok_off,
    long long pfx_len) {
#if MUSE_NVFP4_SM80
    const int tid = int(threadIdx.x);
    const int lane = tid & 31, w = tid >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int tok = tok_off + w;
    const int head[2] = {g * 16 + gid, g * 16 + gid + 8};

    const long long p0 = at ? at[0] : pos;
    const long long hi = kTileTightHi ? (p0 + min(rows, tok_off + kWarps)) : (p0 + rows);
    const long long total_blks = max(0LL, (hi + kKeys - 1) / kKeys);
    const long long blk_lo = (total_blks * split_idx) / n_splits;
    const long long blk_hi = (total_blks * (split_idx + 1)) / n_splits;

    if (blk_lo >= blk_hi && n_splits > 1) {
        if (tok < rows && tig == 0) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float* pb = part + ((size_t(tok) * size_t(n_head) + size_t(head[i])) * size_t(n_splits) +
                                    size_t(split_idx)) *
                                       130u;
                pb[128] = -INFINITY;
                pb[129] = 0.0f;
            }
        }
        return;
    }

    uint32_t qa[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int hi2 = 0; hi2 < 2; ++hi2) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok < rows) {
                    x = *reinterpret_cast<const float2*>(
                        q + (size_t(tok) * size_t(n_head) + size_t(head[i])) * kDim + 16 * k + 8 * hi2 + 2 * tig);
                }
                qa[k][i + 2 * hi2] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }
        }
    }

    float o[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        o[n][0] = 0.0f;
        o[n][1] = 0.0f;
        o[n][2] = 0.0f;
        o[n][3] = 0.0f;
    }
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

    __shared__ __align__(16) uint8_t raw_k[2][kKeys][64];
    __shared__ __align__(16) uint8_t raw_v[2][kKeys][64];
    __shared__ __align__(16) uint8_t raw_ks[2][kKeys][8];
    __shared__ __align__(16) uint8_t raw_vs[2][kKeys][8];
    __shared__ __align__(16) half ks_h[kKeys][kRow];
    __shared__ __align__(16) half vs_h[kKeys][kRow];

    const long long k_lo = blk_lo * kKeys;
    const long long k_hi = min(hi, blk_hi * kKeys);
    const long long own = p0 + tok;

    const auto fetch_raw = [&](int st, long long k0) {
        const int r = tid >> 3;
        const size_t off = size_t(tid & 7) * 8u;
        const long long key = k0 + r;
        const bool ok = (key >= 0 && key < k_hi);
        const bool in_pfx = ok && (pfx_len > 0) && (key < pfx_len);
        const size_t row_idx = ok ? size_t(in_pfx ? key : (key - pfx_len)) : 0u;
        const size_t head_off = (row_idx * size_t(kv_heads) + size_t(g)) * kNv4HeadBytes;
        const uint8_t* k_base = in_pfx ? pfx_k : sfx_k;
        const uint8_t* v_base = in_pfx ? pfx_v : sfx_v;
        cp_async_ca_8(&raw_k[st][r][off], k_base + (ok ? head_off + off : 0u), ok);
        cp_async_ca_8(&raw_v[st][r][off], v_base + (ok ? head_off + off : 0u), ok);
        if (tid < kKeys) {
            const long long skey = k0 + tid;
            const bool kok = (skey >= 0 && skey < k_hi);
            const bool kin_pfx = kok && (pfx_len > 0) && (skey < pfx_len);
            const size_t krow = kok ? size_t(kin_pfx ? skey : (skey - pfx_len)) : 0u;
            const size_t s_off = (krow * size_t(kv_heads) + size_t(g)) * kNv4HeadBytes + 64u;
            const uint8_t* ks_base = kin_pfx ? pfx_k : sfx_k;
            const uint8_t* vs_base = kin_pfx ? pfx_v : sfx_v;
            cp_async_ca_8(&raw_ks[st][tid][0], ks_base + (kok ? s_off : 0u), kok);
            cp_async_ca_8(&raw_vs[st][tid][0], vs_base + (kok ? s_off : 0u), kok);
        }
        cp_async_commit();
    };

    const auto compute_tile = [&](long long k0) {
        if (tok >= rows) return;
        float s[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            s[n][0] = 0.0f;
            s[n][1] = 0.0f;
            s[n][2] = 0.0f;
            s[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &ks_h[8 * n + (lane & 7)][16 * k + 8 * (lane >> 3)], false);
                mma16816(s[n], qa[k], b0, b1);
                mma16816(s[n], qa[k + 1], b2, b3);
            }
        }
        float f_scale[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float mx = -INFINITY;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const int j = 2 * i + jj;
                    const long long key = k0 + 8 * n + 2 * tig + jj;
                    if (key >= k_hi || key > own) s[n][j] = -INFINITY;
                    mx = fmaxf(mx, s[n][j]);
                }
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx);
            const float base = (now == -INFINITY) ? 0.0f : now;
            f_scale[i] = (m[i] == -INFINITY) ? 0.0f : exp2f(m[i] - base);
            m[i] = now;
            l[i] *= f_scale[i];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const int j = 2 * i + jj;
                    const float e = (s[n][j] == -INFINITY) ? 0.0f : exp2f(s[n][j] - base);
                    s[n][j] = e;
                    l[i] += e;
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
        for (int k = 0; k < 2; ++k) {
            const uint32_t pa[4] = {half2_bits(s[2 * k][0], s[2 * k][1]),
                                    half2_bits(s[2 * k][2], s[2 * k][3]),
                                    half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                                    half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3,
                            &vs_h[16 * k + (lane & 7) + 8 * ((lane >> 3) & 1)][8 * n + 8 * (lane >> 4)], true);
                mma16816(o[n], pa, b0, b1);
                mma16816(o[n + 1], pa, b2, b3);
            }
        }
    };

    if (k_lo < k_hi) {
        fetch_raw(0, k_lo);
        int st = 0;
        for (long long k0 = k_lo; k0 < k_hi; k0 += kKeys, st ^= 1) {
            if (k0 + kKeys < k_hi) {
                fetch_raw(st ^ 1, k0 + kKeys);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
#pragma unroll
            for (int i = tid; i < kKeys * (kDim / 8); i += kThreads) {
                const int r = i >> 4, c = (i & 15) << 3;
                const uint32_t kp = *reinterpret_cast<const uint32_t*>(&raw_k[st][r][c >> 1]);
                *reinterpret_cast<uint4*>(&ks_h[r][c]) = dequant_nvfp4x8_to_h2x4(kp, raw_ks[st][r][c >> 4]);
                const uint32_t vp = *reinterpret_cast<const uint32_t*>(&raw_v[st][r][c >> 1]);
                *reinterpret_cast<uint4*>(&vs_h[r][c]) = dequant_nvfp4x8_to_h2x4(vp, raw_vs[st][r][c >> 4]);
            }
            __syncthreads();
            compute_tile(k0);
            __syncthreads();
        }
    }

    if (tok < rows) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            if (n_splits == 1) {
                const float inv_l = (l[i] > 0.0f) ? (1.0f / l[i]) : 0.0f;
                float* y = out + (size_t(tok) * size_t(n_head) + size_t(head[i])) * kDim + 2 * tig;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    *reinterpret_cast<float2*>(y + 8 * n) =
                        make_float2(o[n][2 * i] * inv_l, o[n][2 * i + 1] * inv_l);
                }
            } else {
                float* pb = part + ((size_t(tok) * size_t(n_head) + size_t(head[i])) * size_t(n_splits) +
                                    size_t(split_idx)) *
                                       130u;
                if (m[i] != -INFINITY) {
                    float* py = pb + 2 * tig;
#pragma unroll
                    for (int n = 0; n < 16; ++n) {
                        *reinterpret_cast<float2*>(py + 8 * n) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
                    }
                }
                if (tig == 0) {
                    pb[128] = m[i];
                    pb[129] = l[i];
                }
            }
        }
    }
#else
    (void) q; (void) pfx_k; (void) pfx_v; (void) sfx_k; (void) sfx_v; (void) part; (void) out;
    (void) rows; (void) n_head; (void) kv_heads; (void) pos; (void) scale_log2; (void) at;
    (void) n_splits; (void) split_idx; (void) g; (void) tok_off; (void) pfx_len;
#endif
}

// ============================================================================
// Kernel 2: Prefill 2-Segment NVFP4-G16 (Arm 1: kKeys=64, FP16-acc PV, fast_exp2, swz16 SMEM)
//   Static SMEM = 41,984 B (41 KiB < 48 KiB -> zero cudaFuncSetAttribute, SM80+ & Graph safe).
//   Tail-first row-tile ordering + Adaptive Split-K + 2-segment CoW.
// ============================================================================

__global__ void __launch_bounds__(kThreads, 1)
fattn_nvfp4_d128_2seg_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ pfx_k, const uint8_t* __restrict__ pfx_v,
    const uint8_t* __restrict__ sfx_k, const uint8_t* __restrict__ sfx_v,
    float* __restrict__ part, float* __restrict__ out,
    int rows, int n_head, int kv_heads, long long pos, float scale_log2,
    int n_splits, int row_tiles, long long pfx_len) {
#if MUSE_NVFP4_SM80
    const int split_idx = int(blockIdx.x);
    const int g = int(blockIdx.y);
    const int rt = (row_tiles - 1) - int(blockIdx.z);
    const int tok_off = rt * kWarps;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31, w = tid >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int tok = tok_off + w;
    const int head[2] = {g * 16 + gid, g * 16 + gid + 8};

    const long long hi = pos + min(rows, tok_off + kWarps);
    const long long total_blks = max(0LL, (hi + kPrefillKeys - 1) / kPrefillKeys);
    const long long blk_lo = (total_blks * split_idx) / n_splits;
    const long long blk_hi = (total_blks * (split_idx + 1)) / n_splits;

    if (blk_lo >= blk_hi && n_splits > 1) {
        if (tok < rows && tig == 0) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float* pb = part + ((size_t(tok) * size_t(n_head) + size_t(head[i])) * size_t(n_splits) +
                                    size_t(split_idx)) *
                                       130u;
                pb[128] = -INFINITY;
                pb[129] = 0.0f;
            }
        }
        return;
    }

    uint32_t qa[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int hi2 = 0; hi2 < 2; ++hi2) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok < rows) {
                    x = *reinterpret_cast<const float2*>(
                        q + (size_t(tok) * size_t(n_head) + size_t(head[i])) * kDim + 16 * k + 8 * hi2 + 2 * tig);
                }
                qa[k][i + 2 * hi2] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }
        }
    }

    float o[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        o[n][0] = 0.0f;
        o[n][1] = 0.0f;
        o[n][2] = 0.0f;
        o[n][3] = 0.0f;
    }
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

    // Static SMEM = 4096 + 4096 + 512 + 512 + 16384 + 16384 = 41,984 B (41.0 KiB)
    __shared__ __align__(16) uint8_t raw_k[kPrefillKeys][64];
    __shared__ __align__(16) uint8_t raw_v[kPrefillKeys][64];
    __shared__ __align__(16) uint8_t raw_ks[kPrefillKeys][8];
    __shared__ __align__(16) uint8_t raw_vs[kPrefillKeys][8];
    __shared__ __align__(16) uint8_t ks_h[kPrefillKeys * 256];
    __shared__ __align__(16) uint8_t vs_h[kPrefillKeys * 256];

    const long long k_lo = blk_lo * kPrefillKeys;
    const long long k_hi = min(hi, blk_hi * kPrefillKeys);
    const long long own = pos + tok;
    const long long eff_hi = (tok < rows) ? min(own, k_hi - 1) : -1LL;

    const auto fetch_raw = [&](long long k0) {
#pragma unroll 1
        for (int i = tid; i < kPrefillKeys * 8; i += kThreads) {
            const int r = i >> 3;
            const size_t off = size_t(i & 7) * 8u;
            const long long key = k0 + r;
            const bool ok = (key >= 0 && key < k_hi);
            const bool in_pfx = ok && (pfx_len > 0) && (key < pfx_len);
            const size_t row_idx = ok ? size_t(in_pfx ? key : (key - pfx_len)) : 0u;
            const size_t head_off = (row_idx * size_t(kv_heads) + size_t(g)) * kNv4HeadBytes;
            const uint8_t* k_base = in_pfx ? pfx_k : sfx_k;
            const uint8_t* v_base = in_pfx ? pfx_v : sfx_v;
            cp_async_ca_8(&raw_k[r][off], k_base + (ok ? head_off + off : 0u), ok);
            cp_async_ca_8(&raw_v[r][off], v_base + (ok ? head_off + off : 0u), ok);
        }
        if (tid < kPrefillKeys) {
            const long long skey = k0 + tid;
            const bool kok = (skey >= 0 && skey < k_hi);
            const bool kin_pfx = kok && (pfx_len > 0) && (skey < pfx_len);
            const size_t krow = kok ? size_t(kin_pfx ? skey : (skey - pfx_len)) : 0u;
            const size_t s_off = (krow * size_t(kv_heads) + size_t(g)) * kNv4HeadBytes + 64u;
            const uint8_t* ks_base = kin_pfx ? pfx_k : sfx_k;
            const uint8_t* vs_base = kin_pfx ? pfx_v : sfx_v;
            cp_async_ca_8(&raw_ks[tid][0], ks_base + (kok ? s_off : 0u), kok);
            cp_async_ca_8(&raw_vs[tid][0], vs_base + (kok ? s_off : 0u), kok);
        }
        cp_async_commit();
    };

    if (k_lo < k_hi) {
        fetch_raw(k_lo);
        cp_async_wait<0>();
        __syncthreads();
        for (long long k0 = k_lo; k0 < k_hi; k0 += kPrefillKeys) {
            // CTA-cooperative NVFP4 -> swizzled FP16 SMEM unpack; after sync, raw_* buffers are free for next fetch.
#pragma unroll 1
            for (int i = tid; i < kPrefillKeys * 16; i += kThreads) {
                const int r = i >> 4, ch16 = i & 15;
                const int dst_off = r * 256 + ((ch16 ^ (r & 7)) << 4);
                const uint32_t kp = *reinterpret_cast<const uint32_t*>(&raw_k[r][ch16 << 2]);
                *reinterpret_cast<uint4*>(ks_h + dst_off) = dequant_nvfp4x8_to_h2x4(kp, raw_ks[r][ch16 >> 1]);
                const uint32_t vp = *reinterpret_cast<const uint32_t*>(&raw_v[r][ch16 << 2]);
                *reinterpret_cast<uint4*>(vs_h + dst_off) = dequant_nvfp4x8_to_h2x4(vp, raw_vs[r][ch16 >> 1]);
            }
            __syncthreads();

            const bool more = (k0 + kPrefillKeys < k_hi);
            if (more) fetch_raw(k0 + kPrefillKeys);

            if (k0 <= eff_hi) {
                float s[8][4];
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    s[n][0] = 0.0f;
                    s[n][1] = 0.0f;
                    s[n][2] = 0.0f;
                    s[n][3] = 0.0f;
                    const int k_row = 8 * n + (lane & 7);
#pragma unroll
                    for (int k = 0; k < 8; k += 2) {
                        const int ch16 = 2 * k + (lane >> 3);
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3,
                                    reinterpret_cast<const half*>(ks_h + k_row * 256 + ((ch16 ^ (k_row & 7)) << 4)),
                                    false);
                        mma16816(s[n], qa[k], b0, b1);
                        mma16816(s[n], qa[k + 1], b2, b3);
                    }
                }
                const bool interior = (k0 + kPrefillKeys - 1 <= eff_hi);
                const int vhi = interior ? (kPrefillKeys - 1) : int(eff_hi - k0);
                float f_scale[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float mx = -INFINITY;
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        if (!interior) {
                            const int c0 = 8 * n + 2 * tig;
                            if (c0 > vhi) s[n][2 * i] = -INFINITY;
                            if (c0 + 1 > vhi) s[n][2 * i + 1] = -INFINITY;
                        }
                        mx = fmaxf(mx, s[n][2 * i]);
                        mx = fmaxf(mx, s[n][2 * i + 1]);
                    }
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                    const float now = fmaxf(m[i], mx);
                    const float base = (now == -INFINITY) ? 0.0f : now;
                    f_scale[i] = (m[i] == -INFINITY) ? 0.0f : fast_exp2(m[i] - base);
                    m[i] = now;
                    l[i] *= f_scale[i];
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        const float e0 = (s[n][2 * i] == -INFINITY) ? 0.0f : fast_exp2(s[n][2 * i] - base);
                        const float e1 = (s[n][2 * i + 1] == -INFINITY) ? 0.0f : fast_exp2(s[n][2 * i + 1] - base);
                        s[n][2 * i] = e0;
                        s[n][2 * i + 1] = e1;
                        l[i] += e0 + e1;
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
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3,
                                    reinterpret_cast<const half*>(vs_h + v_row * 256 + ((ch16 ^ (v_row & 7)) << 4)),
                                    true);
                        mma16816_f16_2(acc0, pa[k], b0, b1);
                        mma16816_f16_2(acc1, pa[k], b2, b3);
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
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    }

    if (tok < rows) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            if (n_splits == 1) {
                const float inv_l = (l[i] > 0.0f) ? (1.0f / l[i]) : 0.0f;
                float* y = out + (size_t(tok) * size_t(n_head) + size_t(head[i])) * kDim + 2 * tig;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    *reinterpret_cast<float2*>(y + 8 * n) =
                        make_float2(o[n][2 * i] * inv_l, o[n][2 * i + 1] * inv_l);
                }
            } else {
                float* pb = part + ((size_t(tok) * size_t(n_head) + size_t(head[i])) * size_t(n_splits) +
                                    size_t(split_idx)) *
                                       130u;
                if (m[i] != -INFINITY) {
                    float* py = pb + 2 * tig;
#pragma unroll
                    for (int n = 0; n < 16; ++n) {
                        *reinterpret_cast<float2*>(py + 8 * n) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
                    }
                }
                if (tig == 0) {
                    pb[128] = m[i];
                    pb[129] = l[i];
                }
            }
        }
    }
#else
    (void) q; (void) pfx_k; (void) pfx_v; (void) sfx_k; (void) sfx_v; (void) part; (void) out;
    (void) rows; (void) n_head; (void) kv_heads; (void) pos; (void) scale_log2;
    (void) n_splits; (void) row_tiles; (void) pfx_len;
#endif
}

// ============================================================================
// Kernel 3: Decode 2-Segment NVFP4-G16 (CUDA Graph Safe Dynamic-at + Split-K)
// ============================================================================

__global__ void __launch_bounds__(kThreads)
fdec_nvfp4_d128_2seg_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ pfx_k, const uint8_t* __restrict__ pfx_v,
    const uint8_t* __restrict__ sfx_k, const uint8_t* __restrict__ sfx_v,
    float* __restrict__ part, float* __restrict__ out,
    int rows, int n_head, int kv_heads, long long pos, float scale_log2,
    const long long* __restrict__ at, int n_splits, long long pfx_len) {
    nvfp4_d128_2seg_body<false>(q, pfx_k, pfx_v, sfx_k, sfx_v, part, out, rows, n_head, kv_heads, pos, scale_log2, at,
                                n_splits, int(blockIdx.x), int(blockIdx.y), int(blockIdx.z) * 8, pfx_len);
}

// Wave-aligned decode kernel with swapped grid (row_tiles, kv_heads, n_splits), XOR-swizzled FP16 SMEM,
// fast_exp2, and FP32-acc PV. kKeysT=64/kTPW=1 uses 51,200 B dynamic SMEM (c<=8); kKeysT=32/kTPW=2 uses
// 25,600 B static SMEM (c=9..16).
template <int kKeysT>
struct WaveSmemStorage {
    static constexpr size_t kRawBytes = 2u * size_t(kKeysT) * 64u;
    static constexpr size_t kScaleBytes = 2u * size_t(kKeysT) * 8u;
    static constexpr size_t kHalfBytes = size_t(kKeysT) * 256u;
    static constexpr size_t kTotalBytes = 2u * kRawBytes + 2u * kScaleBytes + 2u * kHalfBytes;

    __device__ __forceinline__ static uint8_t* base() {
        extern __shared__ __align__(16) uint8_t dyn[];
        return dyn;
    }
};

template <>
struct WaveSmemStorage<32> {
    static constexpr size_t kRawBytes = 2u * 32u * 64u;
    static constexpr size_t kScaleBytes = 2u * 32u * 8u;
    static constexpr size_t kHalfBytes = 32u * 256u;
    static constexpr size_t kTotalBytes = 2u * kRawBytes + 2u * kScaleBytes + 2u * kHalfBytes;

    __device__ __forceinline__ static uint8_t* base() {
        __shared__ __align__(16) uint8_t stat[kTotalBytes];
        return stat;
    }
};

template <int kKeysT, int kTPW>
__global__ void __launch_bounds__(kThreads, 1)
fdec_nvfp4_d128_2seg_wave_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ pfx_k, const uint8_t* __restrict__ pfx_v,
    const uint8_t* __restrict__ sfx_k, const uint8_t* __restrict__ sfx_v,
    float* __restrict__ part, float* __restrict__ out,
    int rows, int n_head, int kv_heads, long long pos, float scale_log2,
    const long long* __restrict__ at, int n_splits, long long pfx_len) {
#if MUSE_NVFP4_SM80
    static_assert(kKeysT == 32 || kKeysT == 64, "kKeysT must be 32 or 64");
    static_assert(kTPW == 1 || kTPW == 2, "kTPW must be 1 or 2");
    const int rt = int(blockIdx.x);
    const int g = int(blockIdx.y);
    const int split_idx = int(blockIdx.z);
    const int tok_off = rt * (kWarps * kTPW);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31, w = tid >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int head[2] = {g * 16 + gid, g * 16 + gid + 8};

    const long long p0 = at ? at[0] : pos;
    const long long hi = p0 + rows;
    const long long total_blks = max(0LL, (hi + kKeysT - 1) / kKeysT);
    const long long blk_lo = (total_blks * split_idx) / n_splits;
    const long long blk_hi = (total_blks * (split_idx + 1)) / n_splits;

    if (blk_lo >= blk_hi && n_splits > 1) {
        if (tig == 0) {
#pragma unroll
            for (int tt = 0; tt < kTPW; ++tt) {
                const int tok = tok_off + w * kTPW + tt;
                if (tok < rows) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float* pb = part + ((size_t(tok) * size_t(n_head) + size_t(head[i])) * size_t(n_splits) +
                                            size_t(split_idx)) *
                                               130u;
                        pb[128] = -INFINITY;
                        pb[129] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    uint32_t qa[kTPW][8][4];
#pragma unroll
    for (int tt = 0; tt < kTPW; ++tt) {
        const int tok = tok_off + w * kTPW + tt;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int hi2 = 0; hi2 < 2; ++hi2) {
                    float2 x = make_float2(0.0f, 0.0f);
                    if (tok < rows) {
                        x = *reinterpret_cast<const float2*>(
                            q + (size_t(tok) * size_t(n_head) + size_t(head[i])) * kDim + 16 * k + 8 * hi2 +
                            2 * tig);
                    }
                    qa[tt][k][i + 2 * hi2] = half2_bits(x.x * scale_log2, x.y * scale_log2);
                }
            }
        }
    }

    float o[kTPW][16][4];
    float m[kTPW][2];
    float l[kTPW][2];
#pragma unroll
    for (int tt = 0; tt < kTPW; ++tt) {
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            o[tt][n][0] = 0.0f;
            o[tt][n][1] = 0.0f;
            o[tt][n][2] = 0.0f;
            o[tt][n][3] = 0.0f;
        }
        m[tt][0] = -INFINITY;
        m[tt][1] = -INFINITY;
        l[tt][0] = 0.0f;
        l[tt][1] = 0.0f;
    }

    using Smem = WaveSmemStorage<kKeysT>;
    uint8_t* const smem = Smem::base();
    uint8_t* const raw_k = smem;
    uint8_t* const raw_v = raw_k + Smem::kRawBytes;
    uint8_t* const raw_ks = raw_v + Smem::kRawBytes;
    uint8_t* const raw_vs = raw_ks + Smem::kScaleBytes;
    uint8_t* const ks_h = raw_vs + Smem::kScaleBytes;
    uint8_t* const vs_h = ks_h + Smem::kHalfBytes;

    const long long k_lo = blk_lo * kKeysT;
    const long long k_hi = min(hi, blk_hi * kKeysT);

    const auto fetch_raw = [&](int st, long long k0) {
        const size_t st_kv = size_t(st) * (size_t(kKeysT) * 64u);
        const size_t st_sc = size_t(st) * (size_t(kKeysT) * 8u);
#pragma unroll
        for (int i = tid; i < kKeysT * 8; i += kThreads) {
            const int r = i >> 3;
            const size_t off = size_t(i & 7) * 8u;
            const long long key = k0 + r;
            const bool ok = (key >= 0 && key < k_hi);
            const bool in_pfx = ok && (pfx_len > 0) && (key < pfx_len);
            const size_t row_idx = ok ? size_t(in_pfx ? key : (key - pfx_len)) : 0u;
            const size_t head_off = (row_idx * size_t(kv_heads) + size_t(g)) * kNv4HeadBytes;
            const uint8_t* k_base = in_pfx ? pfx_k : sfx_k;
            const uint8_t* v_base = in_pfx ? pfx_v : sfx_v;
            cp_async_ca_8(raw_k + st_kv + size_t(r) * 64u + off, k_base + (ok ? head_off + off : 0u), ok);
            cp_async_ca_8(raw_v + st_kv + size_t(r) * 64u + off, v_base + (ok ? head_off + off : 0u), ok);
        }
        if (tid < kKeysT) {
            const long long skey = k0 + tid;
            const bool kok = (skey >= 0 && skey < k_hi);
            const bool kin_pfx = kok && (pfx_len > 0) && (skey < pfx_len);
            const size_t krow = kok ? size_t(kin_pfx ? skey : (skey - pfx_len)) : 0u;
            const size_t s_off = (krow * size_t(kv_heads) + size_t(g)) * kNv4HeadBytes + 64u;
            const uint8_t* ks_base = kin_pfx ? pfx_k : sfx_k;
            const uint8_t* vs_base = kin_pfx ? pfx_v : sfx_v;
            cp_async_ca_8(raw_ks + st_sc + size_t(tid) * 8u, ks_base + (kok ? s_off : 0u), kok);
            cp_async_ca_8(raw_vs + st_sc + size_t(tid) * 8u, vs_base + (kok ? s_off : 0u), kok);
        }
        cp_async_commit();
    };

    const auto compute_tile = [&](long long k0) {
        constexpr int kNTiles = kKeysT / 8;
        constexpr int kPVSteps = kKeysT / 16;
#pragma unroll
        for (int tt = 0; tt < kTPW; ++tt) {
            const int tok = tok_off + w * kTPW + tt;
            if (tok >= rows) continue;
            const long long own = p0 + tok;
            const long long eff_hi = min(own, k_hi - 1);
            if (k0 > eff_hi) continue;
            float s[kNTiles][4];
#pragma unroll
            for (int n = 0; n < kNTiles; ++n) {
                s[n][0] = 0.0f;
                s[n][1] = 0.0f;
                s[n][2] = 0.0f;
                s[n][3] = 0.0f;
                const int k_row = 8 * n + (lane & 7);
#pragma unroll
                for (int k = 0; k < 8; k += 2) {
                    const int ch16 = 2 * k + (lane >> 3);
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3,
                                reinterpret_cast<const half*>(ks_h + k_row * 256 + ((ch16 ^ (k_row & 7)) << 4)),
                                false);
                    mma16816(s[n], qa[tt][k], b0, b1);
                    mma16816(s[n], qa[tt][k + 1], b2, b3);
                }
            }
            const bool interior = (k0 + kKeysT - 1 <= eff_hi);
            const int vhi = interior ? (kKeysT - 1) : int(eff_hi - k0);
            float f_scale[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float mx = -INFINITY;
#pragma unroll
                for (int n = 0; n < kNTiles; ++n) {
                    if (!interior) {
                        const int c0 = 8 * n + 2 * tig;
                        if (c0 > vhi) s[n][2 * i] = -INFINITY;
                        if (c0 + 1 > vhi) s[n][2 * i + 1] = -INFINITY;
                    }
                    mx = fmaxf(mx, s[n][2 * i]);
                    mx = fmaxf(mx, s[n][2 * i + 1]);
                }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                const float now = fmaxf(m[tt][i], mx);
                const float base = (now == -INFINITY) ? 0.0f : now;
                f_scale[i] = (m[tt][i] == -INFINITY) ? 0.0f : fast_exp2(m[tt][i] - base);
                m[tt][i] = now;
                l[tt][i] *= f_scale[i];
#pragma unroll
                for (int n = 0; n < kNTiles; ++n) {
                    const float e0 = (s[n][2 * i] == -INFINITY) ? 0.0f : fast_exp2(s[n][2 * i] - base);
                    const float e1 = (s[n][2 * i + 1] == -INFINITY) ? 0.0f : fast_exp2(s[n][2 * i + 1] - base);
                    s[n][2 * i] = e0;
                    s[n][2 * i + 1] = e1;
                    l[tt][i] += e0 + e1;
                }
            }
            if (!__all_sync(0xffffffffu, f_scale[0] == 1.0f && f_scale[1] == 1.0f)) {
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    o[tt][n][0] *= f_scale[0];
                    o[tt][n][1] *= f_scale[0];
                    o[tt][n][2] *= f_scale[1];
                    o[tt][n][3] *= f_scale[1];
                }
            }
#pragma unroll
            for (int k = 0; k < kPVSteps; ++k) {
                const uint32_t pa[4] = {half2_bits(s[2 * k][0], s[2 * k][1]),
                                        half2_bits(s[2 * k][2], s[2 * k][3]),
                                        half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                                        half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])};
                const int v_row = 16 * k + (lane & 7) + (((lane >> 3) & 1) << 3);
#pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    const int ch16 = n + (lane >> 4);
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3,
                                reinterpret_cast<const half*>(vs_h + v_row * 256 + ((ch16 ^ (v_row & 7)) << 4)),
                                true);
                    mma16816(o[tt][n], pa, b0, b1);
                    mma16816(o[tt][n + 1], pa, b2, b3);
                }
            }
        }
    };

    if (k_lo < k_hi) {
        fetch_raw(0, k_lo);
        int st = 0;
        for (long long k0 = k_lo; k0 < k_hi; k0 += kKeysT, st ^= 1) {
            if (k0 + kKeysT < k_hi) {
                fetch_raw(st ^ 1, k0 + kKeysT);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            const size_t st_kv = size_t(st) * (size_t(kKeysT) * 64u);
            const size_t st_sc = size_t(st) * (size_t(kKeysT) * 8u);
#pragma unroll
            for (int i = tid; i < kKeysT * (kDim / 8); i += kThreads) {
                const int r = i >> 4, ch16 = i & 15;
                const int dst_off = r * 256 + ((ch16 ^ (r & 7)) << 4);
                const uint32_t kp =
                    *reinterpret_cast<const uint32_t*>(raw_k + st_kv + size_t(r) * 64u + size_t(ch16 << 2));
                *reinterpret_cast<uint4*>(ks_h + dst_off) =
                    dequant_nvfp4x8_to_h2x4(kp, raw_ks[st_sc + size_t(r) * 8u + size_t(ch16 >> 1)]);
                const uint32_t vp =
                    *reinterpret_cast<const uint32_t*>(raw_v + st_kv + size_t(r) * 64u + size_t(ch16 << 2));
                *reinterpret_cast<uint4*>(vs_h + dst_off) =
                    dequant_nvfp4x8_to_h2x4(vp, raw_vs[st_sc + size_t(r) * 8u + size_t(ch16 >> 1)]);
            }
            __syncthreads();
            compute_tile(k0);
            __syncthreads();
        }
    }

#pragma unroll
    for (int tt = 0; tt < kTPW; ++tt) {
        const int tok = tok_off + w * kTPW + tt;
        if (tok >= rows) continue;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            l[tt][i] += __shfl_xor_sync(0xffffffffu, l[tt][i], 1);
            l[tt][i] += __shfl_xor_sync(0xffffffffu, l[tt][i], 2);
            if (n_splits == 1) {
                const float inv_l = (l[tt][i] > 0.0f) ? (1.0f / l[tt][i]) : 0.0f;
                float* y = out + (size_t(tok) * size_t(n_head) + size_t(head[i])) * kDim + 2 * tig;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    *reinterpret_cast<float2*>(y + 8 * n) =
                        make_float2(o[tt][n][2 * i] * inv_l, o[tt][n][2 * i + 1] * inv_l);
                }
            } else {
                float* pb = part + ((size_t(tok) * size_t(n_head) + size_t(head[i])) * size_t(n_splits) +
                                    size_t(split_idx)) *
                                       130u;
                if (m[tt][i] != -INFINITY) {
                    float* py = pb + 2 * tig;
#pragma unroll
                    for (int n = 0; n < 16; ++n) {
                        *reinterpret_cast<float2*>(py + 8 * n) =
                            make_float2(o[tt][n][2 * i], o[tt][n][2 * i + 1]);
                    }
                }
                if (tig == 0) {
                    pb[128] = m[tt][i];
                    pb[129] = l[tt][i];
                }
            }
        }
    }
#else
    (void) q; (void) pfx_k; (void) pfx_v; (void) sfx_k; (void) sfx_v; (void) part; (void) out;
    (void) rows; (void) n_head; (void) kv_heads; (void) pos; (void) scale_log2; (void) at;
    (void) n_splits; (void) pfx_len;
#endif
}

constexpr int kWaveMaxSplits = 256;
constexpr int kWaveRowCap = 16;

struct FdecWavePlan {
    int n_splits = 1;
    int row_tiles = 1;
    bool use_wave = false;
    bool use_k64 = false;
};

inline FdecWavePlan plan_fdec_wave(int c, int64_t span_max, int sm_count, int kv_heads, int n_head,
                                   bool has_score, size_t score_floats, bool fast_enabled) noexcept {
    FdecWavePlan p{};
    const size_t per_split_floats = size_t(c) * size_t(n_head) * 130u;
    if (!fast_enabled || c < 1 || c > kWaveRowCap) {
        p.use_wave = false;
        p.use_k64 = false;
        p.row_tiles = (c + 7) / 8;
        const int by_keys = int(std::max<int64_t>(1, (span_max + 63) / 64));
        const int max_splits =
            (has_score && per_split_floats > 0) ? int(std::min<size_t>(128u, score_floats / per_split_floats)) : 0;
        p.n_splits = (max_splits >= 1) ? std::clamp(by_keys, 1, max_splits) : 1;
        return p;
    }
    const bool use_k64 = (c <= 8);
    const int k_keys = use_k64 ? 64 : 32;
    const int wave_splits = std::max(1, sm_count / std::max(1, kv_heads));
    const int64_t by_keys = std::max<int64_t>(1, (span_max + (k_keys - 1)) / k_keys);
    const int max_splits = (has_score && per_split_floats > 0)
                               ? int(std::min<size_t>(size_t(kWaveMaxSplits), score_floats / per_split_floats))
                               : 0;
    p.use_wave = true;
    p.use_k64 = use_k64;
    p.row_tiles = 1;
    p.n_splits = (max_splits >= 1) ? std::clamp<int>(int(std::min<int64_t>(by_keys, wave_splits)), 1, max_splits) : 1;
    return p;
}

inline bool fdec_wave_k64_enabled() noexcept {
    return cuda_detail::cuda_autotune_enabled() &&
           enabled() &&
           STRATA_CUDA_TIER_BOOL("muse_fdec_wave_k64");
}

bool ensure_wave_k64_smem_attr(cudaStream_t stream) noexcept {
    static std::atomic<int> state[64];
    static std::mutex mu;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int st = state[dev].load(std::memory_order_acquire);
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
    st = state[dev].load(std::memory_order_relaxed);
    if (st == 1) return true;
    if (st < 0) return false;

    int max_optin = 0;
    if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
        max_optin < int(WaveSmemStorage<64>::kTotalBytes)) {
        (void) cudaGetLastError();
        state[dev].store(-1, std::memory_order_release);
        return false;
    }
    if (cudaFuncSetAttribute(fdec_nvfp4_d128_2seg_wave_kernel<64, 1>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             int(WaveSmemStorage<64>::kTotalBytes)) != cudaSuccess) {
        (void) cudaGetLastError();
        state[dev].store(-1, std::memory_order_release);
        return false;
    }
    state[dev].store(1, std::memory_order_release);
    return true;
}

// ============================================================================
// Kernel 4: Multi-Sequence 2-Segment NVFP4-G16 Decode + LSE Join
// ============================================================================

__global__ void __launch_bounds__(kThreads)
seqs_nvfp4_d128_2seg_kernel(const Seqs2Seg a, int n_head, int kv_heads, float scale_log2, int max_row_tiles) {
    const int k = int(blockIdx.z) / max_row_tiles;
    const int rt = int(blockIdx.z) % max_row_tiles;
    const int tok_off = rt * 8;
    const int c = a.tokens[k];
    if (tok_off >= c) return;
    const int ns = seq_splits_g16(a.keys[k], a.n);
    if (int(blockIdx.x) >= ns) return;
    nvfp4_d128_2seg_body<false>(a.q[k], a.pfx_k[k], a.pfx_v[k], a.sfx_k[k], a.sfx_v[k], a.score[k], a.out[k], c,
                                n_head, kv_heads, 0LL, scale_log2, a.at[k], ns, int(blockIdx.x), int(blockIdx.y),
                                tok_off, a.pfx_len[k]);
}

__global__ void __launch_bounds__(128)
seqs_nvfp4_d128_join_kernel(const Seqs2Seg a, int n_head) {
    const int k = int(blockIdx.z);
    const int t = int(blockIdx.y);
    const int c = a.tokens[k];
    if (t >= c) return;
    const int ns = seq_splits_g16(a.keys[k], a.n);
    if (ns <= 1) return;
    join_nvfp4_d128_body(a.score[k], a.out[k], n_head, ns, int(blockIdx.x), t);
}

// ============================================================================
// Kernel 5: 8-Warp Shared-Prefix Cascade Attention (Kernel A pfx, Kernel B sfx, Kernel C join)
// ============================================================================

struct alignas(256) CascadeDevDesc {
    const float* q[CascadeGroup::kMaxRows];
    float* out[CascadeGroup::kMaxRows];
    float* part[CascadeGroup::kMaxRows];
    const uint8_t* sfx_k[CascadeGroup::kMaxRows];
    const uint8_t* sfx_v[CascadeGroup::kMaxRows];
    const long long* at[CascadeGroup::kMaxRows];
    int seq_row0[CascadeGroup::kMaxRows];
    int seq_tokens[CascadeGroup::kMaxRows];
};
static_assert((sizeof(CascadeDevDesc) % 256u) == 0u, "CascadeDevDesc must be 256-byte aligned");

struct CascadeDescChunk2K {
    uint64_t words[256];
};

__global__ void __launch_bounds__(256)
cascade_write_desc_chunk_kernel(uint64_t* __restrict__ dst, const CascadeDescChunk2K src, int n_words) {
    const int i = int(threadIdx.x);
    if (i < n_words) dst[i] = src.words[i];
}

struct CascadePfxArgs {
    const CascadeDevDesc* desc;
    const uint8_t* pfx_k;
    const uint8_t* pfx_v;
    long long pfx_len;
    int n_rows;
    int sk_pfx;
    int sk_sfx;
    int n_row_groups;
};

struct CascadeSfxArgs {
    const CascadeDevDesc* desc;
    long long pfx_len;
    int n_seqs;
    int sk_pfx;
    int sk_sfx;
    int max_row_tiles;
};

struct CascadeJoinArgs {
    const CascadeDevDesc* desc;
    int total_splits;
};

static_assert(sizeof(CascadePfxArgs) <= 128u, "CascadePfxArgs must remain compact");
static_assert(sizeof(CascadeSfxArgs) <= 128u, "CascadeSfxArgs must remain compact");
static_assert(sizeof(CascadeJoinArgs) <= 128u, "CascadeJoinArgs must remain compact");

__global__ void __launch_bounds__(kThreads)
cascade_pfx_nvfp4_d128_kernel(const CascadePfxArgs a, int n_head, int kv_heads, float scale_log2) {
#if MUSE_NVFP4_SM80
    (void) n_head;
    const int split_idx = int(blockIdx.x) / a.n_row_groups;
    const int grp = int(blockIdx.x) % a.n_row_groups;
    const int g = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31, w = tid >> 5;
    const int row = grp * 8 + w;
    const int gid = lane >> 2, tig = lane & 3;
    const int head[2] = {g * 16 + gid, g * 16 + gid + 8};
    const int total_splits = a.sk_pfx + a.sk_sfx;
    const float* const q_row = (row < a.n_rows) ? a.desc->q[row] : nullptr;
    float* const part_row = (row < a.n_rows) ? a.desc->part[row] : nullptr;

    const long long hi = a.pfx_len;
    const long long total_blks = (hi + kKeys - 1) / kKeys;
    const long long blk_lo = (total_blks * split_idx) / a.sk_pfx;
    const long long blk_hi = (total_blks * (split_idx + 1)) / a.sk_pfx;

    if (blk_lo >= blk_hi) {
        if (row < a.n_rows && tig == 0) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float* pb = part_row + (size_t(head[i]) * size_t(total_splits) + size_t(split_idx)) * 130u;
                pb[128] = -INFINITY;
                pb[129] = 0.0f;
            }
        }
        return;
    }

    uint32_t qa[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int hi2 = 0; hi2 < 2; ++hi2) {
                float2 x = make_float2(0.0f, 0.0f);
                if (row < a.n_rows) {
                    x = *reinterpret_cast<const float2*>(q_row + size_t(head[i]) * kDim + 16 * k + 8 * hi2 +
                                                         2 * tig);
                }
                qa[k][i + 2 * hi2] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }
        }
    }

    float o[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        o[n][0] = 0.0f;
        o[n][1] = 0.0f;
        o[n][2] = 0.0f;
        o[n][3] = 0.0f;
    }
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

    __shared__ __align__(16) uint8_t raw_k[2][kKeys][64];
    __shared__ __align__(16) uint8_t raw_v[2][kKeys][64];
    __shared__ __align__(16) uint8_t raw_ks[2][kKeys][8];
    __shared__ __align__(16) uint8_t raw_vs[2][kKeys][8];
    __shared__ __align__(16) half ks_h[kKeys][kRow];
    __shared__ __align__(16) half vs_h[kKeys][kRow];

    const long long k_lo = blk_lo * kKeys;
    const long long k_hi = min(hi, blk_hi * kKeys);

    const auto fetch_raw = [&](int st, long long k0) {
        const int r = tid >> 3;
        const size_t off = size_t(tid & 7) * 8u;
        const long long key = k0 + r;
        const bool ok = (key < k_hi);
        const size_t head_off = ok ? (size_t(key) * size_t(kv_heads) + size_t(g)) * kNv4HeadBytes : 0u;
        cp_async_ca_8(&raw_k[st][r][off], a.pfx_k + (ok ? head_off + off : 0u), ok);
        cp_async_ca_8(&raw_v[st][r][off], a.pfx_v + (ok ? head_off + off : 0u), ok);
        if (tid < kKeys) {
            const long long skey = k0 + tid;
            const bool kok = (skey < k_hi);
            const size_t s_off = kok ? (size_t(skey) * size_t(kv_heads) + size_t(g)) * kNv4HeadBytes + 64u : 0u;
            cp_async_ca_8(&raw_ks[st][tid][0], a.pfx_k + s_off, kok);
            cp_async_ca_8(&raw_vs[st][tid][0], a.pfx_v + s_off, kok);
        }
        cp_async_commit();
    };

    const auto compute_tile = [&](long long k0) {
        if (row >= a.n_rows) return;
        float s[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            s[n][0] = 0.0f;
            s[n][1] = 0.0f;
            s[n][2] = 0.0f;
            s[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &ks_h[8 * n + (lane & 7)][16 * k + 8 * (lane >> 3)], false);
                mma16816(s[n], qa[k], b0, b1);
                mma16816(s[n], qa[k + 1], b2, b3);
            }
        }
        float f_scale[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float mx = -INFINITY;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const int j = 2 * i + jj;
                    const long long key = k0 + 8 * n + 2 * tig + jj;
                    if (key >= k_hi) s[n][j] = -INFINITY;
                    mx = fmaxf(mx, s[n][j]);
                }
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx);
            const float base = (now == -INFINITY) ? 0.0f : now;
            f_scale[i] = (m[i] == -INFINITY) ? 0.0f : exp2f(m[i] - base);
            m[i] = now;
            l[i] *= f_scale[i];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const int j = 2 * i + jj;
                    const float e = (s[n][j] == -INFINITY) ? 0.0f : exp2f(s[n][j] - base);
                    s[n][j] = e;
                    l[i] += e;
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
        for (int k = 0; k < 2; ++k) {
            const uint32_t pa[4] = {half2_bits(s[2 * k][0], s[2 * k][1]),
                                    half2_bits(s[2 * k][2], s[2 * k][3]),
                                    half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                                    half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3,
                            &vs_h[16 * k + (lane & 7) + 8 * ((lane >> 3) & 1)][8 * n + 8 * (lane >> 4)], true);
                mma16816(o[n], pa, b0, b1);
                mma16816(o[n + 1], pa, b2, b3);
            }
        }
    };

    fetch_raw(0, k_lo);
    int st = 0;
    for (long long k0 = k_lo; k0 < k_hi; k0 += kKeys, st ^= 1) {
        if (k0 + kKeys < k_hi) {
            fetch_raw(st ^ 1, k0 + kKeys);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (int i = tid; i < kKeys * (kDim / 8); i += kThreads) {
            const int r = i >> 4, c = (i & 15) << 3;
            const uint32_t kp = *reinterpret_cast<const uint32_t*>(&raw_k[st][r][c >> 1]);
            *reinterpret_cast<uint4*>(&ks_h[r][c]) = dequant_nvfp4x8_to_h2x4(kp, raw_ks[st][r][c >> 4]);
            const uint32_t vp = *reinterpret_cast<const uint32_t*>(&raw_v[st][r][c >> 1]);
            *reinterpret_cast<uint4*>(&vs_h[r][c]) = dequant_nvfp4x8_to_h2x4(vp, raw_vs[st][r][c >> 4]);
        }
        __syncthreads();
        compute_tile(k0);
        __syncthreads();
    }

    if (row < a.n_rows) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            float* pb = part_row + (size_t(head[i]) * size_t(total_splits) + size_t(split_idx)) * 130u;
            if (m[i] != -INFINITY) {
                float* py = pb + 2 * tig;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    *reinterpret_cast<float2*>(py + 8 * n) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
                }
            }
            if (tig == 0) {
                pb[128] = m[i];
                pb[129] = l[i];
            }
        }
    }
#else
    (void) a; (void) n_head; (void) kv_heads; (void) scale_log2;
#endif
}

__global__ void __launch_bounds__(kThreads)
cascade_sfx_nvfp4_d128_kernel(const CascadeSfxArgs a, int n_head, int kv_heads, float scale_log2) {
#if MUSE_NVFP4_SM80
    (void) n_head;
    const int s_idx = int(blockIdx.z) / a.max_row_tiles;
    const int rt = int(blockIdx.z) % a.max_row_tiles;
    const int tok_off = rt * 8;
    const CascadeDevDesc* const desc = a.desc;
    const int c = desc->seq_tokens[s_idx];
    if (tok_off >= c) return;

    const int split_idx = int(blockIdx.x);
    const int g = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31, w = tid >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int tok = tok_off + w;
    const int row = desc->seq_row0[s_idx] + tok;
    const int head[2] = {g * 16 + gid, g * 16 + gid + 8};
    const int total_splits = a.sk_pfx + a.sk_sfx;
    const int part_slot = a.sk_pfx + split_idx;
    const float* const q_row = (tok < c) ? desc->q[row] : nullptr;
    float* const part_row = (tok < c) ? desc->part[row] : nullptr;

    const long long p0 = desc->at[s_idx][0];
    const long long pfx_len = a.pfx_len;
    const long long sfx_hi = max(0LL, (p0 + c) - pfx_len);
    const long long total_blks = (sfx_hi + kKeys - 1) / kKeys;
    const long long blk_lo = (total_blks * split_idx) / a.sk_sfx;
    const long long blk_hi = (total_blks * (split_idx + 1)) / a.sk_sfx;

    if (blk_lo >= blk_hi) {
        if (tok < c && tig == 0) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float* pb = part_row + (size_t(head[i]) * size_t(total_splits) + size_t(part_slot)) * 130u;
                pb[128] = -INFINITY;
                pb[129] = 0.0f;
            }
        }
        return;
    }

    uint32_t qa[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int hi2 = 0; hi2 < 2; ++hi2) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok < c) {
                    x = *reinterpret_cast<const float2*>(q_row + size_t(head[i]) * kDim + 16 * k + 8 * hi2 +
                                                         2 * tig);
                }
                qa[k][i + 2 * hi2] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }
        }
    }

    float o[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        o[n][0] = 0.0f;
        o[n][1] = 0.0f;
        o[n][2] = 0.0f;
        o[n][3] = 0.0f;
    }
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

    __shared__ __align__(16) uint8_t raw_k[2][kKeys][64];
    __shared__ __align__(16) uint8_t raw_v[2][kKeys][64];
    __shared__ __align__(16) uint8_t raw_ks[2][kKeys][8];
    __shared__ __align__(16) uint8_t raw_vs[2][kKeys][8];
    __shared__ __align__(16) half ks_h[kKeys][kRow];
    __shared__ __align__(16) half vs_h[kKeys][kRow];

    const uint8_t* const sfx_k = desc->sfx_k[s_idx];
    const uint8_t* const sfx_v = desc->sfx_v[s_idx];
    const long long s_lo = blk_lo * kKeys;
    const long long s_hi = min(sfx_hi, blk_hi * kKeys);
    const long long sfx_own = (p0 + tok) - pfx_len;

    const auto fetch_raw = [&](int st, long long s0) {
        const int r = tid >> 3;
        const size_t off = size_t(tid & 7) * 8u;
        const long long skey = s0 + r;
        const bool ok = (skey < s_hi);
        const size_t head_off = ok ? (size_t(skey) * size_t(kv_heads) + size_t(g)) * kNv4HeadBytes : 0u;
        cp_async_ca_8(&raw_k[st][r][off], sfx_k + (ok ? head_off + off : 0u), ok);
        cp_async_ca_8(&raw_v[st][r][off], sfx_v + (ok ? head_off + off : 0u), ok);
        if (tid < kKeys) {
            const long long k_skey = s0 + tid;
            const bool kok = (k_skey < s_hi);
            const size_t s_off = kok ? (size_t(k_skey) * size_t(kv_heads) + size_t(g)) * kNv4HeadBytes + 64u : 0u;
            cp_async_ca_8(&raw_ks[st][tid][0], sfx_k + s_off, kok);
            cp_async_ca_8(&raw_vs[st][tid][0], sfx_v + s_off, kok);
        }
        cp_async_commit();
    };

    const auto compute_tile = [&](long long s0) {
        if (tok >= c) return;
        float s[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            s[n][0] = 0.0f;
            s[n][1] = 0.0f;
            s[n][2] = 0.0f;
            s[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &ks_h[8 * n + (lane & 7)][16 * k + 8 * (lane >> 3)], false);
                mma16816(s[n], qa[k], b0, b1);
                mma16816(s[n], qa[k + 1], b2, b3);
            }
        }
        float f_scale[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float mx = -INFINITY;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const int j = 2 * i + jj;
                    const long long skey = s0 + 8 * n + 2 * tig + jj;
                    if (skey >= s_hi || skey > sfx_own) s[n][j] = -INFINITY;
                    mx = fmaxf(mx, s[n][j]);
                }
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx);
            const float base = (now == -INFINITY) ? 0.0f : now;
            f_scale[i] = (m[i] == -INFINITY) ? 0.0f : exp2f(m[i] - base);
            m[i] = now;
            l[i] *= f_scale[i];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const int j = 2 * i + jj;
                    const float e = (s[n][j] == -INFINITY) ? 0.0f : exp2f(s[n][j] - base);
                    s[n][j] = e;
                    l[i] += e;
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
        for (int k = 0; k < 2; ++k) {
            const uint32_t pa[4] = {half2_bits(s[2 * k][0], s[2 * k][1]),
                                    half2_bits(s[2 * k][2], s[2 * k][3]),
                                    half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                                    half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3,
                            &vs_h[16 * k + (lane & 7) + 8 * ((lane >> 3) & 1)][8 * n + 8 * (lane >> 4)], true);
                mma16816(o[n], pa, b0, b1);
                mma16816(o[n + 1], pa, b2, b3);
            }
        }
    };

    fetch_raw(0, s_lo);
    int st = 0;
    for (long long s0 = s_lo; s0 < s_hi; s0 += kKeys, st ^= 1) {
        if (s0 + kKeys < s_hi) {
            fetch_raw(st ^ 1, s0 + kKeys);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (int i = tid; i < kKeys * (kDim / 8); i += kThreads) {
            const int r = i >> 4, col = (i & 15) << 3;
            const uint32_t kp = *reinterpret_cast<const uint32_t*>(&raw_k[st][r][col >> 1]);
            *reinterpret_cast<uint4*>(&ks_h[r][col]) = dequant_nvfp4x8_to_h2x4(kp, raw_ks[st][r][col >> 4]);
            const uint32_t vp = *reinterpret_cast<const uint32_t*>(&raw_v[st][r][col >> 1]);
            *reinterpret_cast<uint4*>(&vs_h[r][col]) = dequant_nvfp4x8_to_h2x4(vp, raw_vs[st][r][col >> 4]);
        }
        __syncthreads();
        compute_tile(s0);
        __syncthreads();
    }

    if (tok < c) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            float* pb = part_row + (size_t(head[i]) * size_t(total_splits) + size_t(part_slot)) * 130u;
            if (m[i] != -INFINITY) {
                float* py = pb + 2 * tig;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    *reinterpret_cast<float2*>(py + 8 * n) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
                }
            }
            if (tig == 0) {
                pb[128] = m[i];
                pb[129] = l[i];
            }
        }
    }
#else
    (void) a; (void) n_head; (void) kv_heads; (void) scale_log2;
#endif
}

__global__ void __launch_bounds__(128)
cascade_join_nvfp4_d128_kernel(const CascadeJoinArgs a, int n_head) {
    const int h = int(blockIdx.x);
    const int r = int(blockIdx.y);
    join_nvfp4_d128_body(a.desc->part[r], a.desc->out[r], n_head, a.total_splits, h, 0);
}

struct CascadeDescRing {
    static constexpr int kMaxDevs = 16;
    static constexpr int kSlots = 32;
    struct Slot {
        CascadeDevDesc* host = nullptr;
        cudaEvent_t ev = nullptr;
        bool recorded = false;
    };
    struct DevRing {
        Slot slots[kSlots];
        int cursor = 0;
    };
    std::mutex mu;
    DevRing devs[kMaxDevs];
};

inline void fill_cascade_dev_desc(CascadeDevDesc& d, const CascadeGroup& grp) noexcept {
    for (int r = 0; r < grp.n_rows; ++r) {
        d.q[r] = grp.q[r];
        d.out[r] = grp.out[r];
        d.part[r] = grp.part[r];
    }
    for (int s = 0; s < grp.n_seqs; ++s) {
        d.sfx_k[s] = grp.sfx_k[s];
        d.sfx_v[s] = grp.sfx_v[s];
        d.at[s] = grp.at[s];
        d.seq_row0[s] = grp.seq_row0[s];
        d.seq_tokens[s] = grp.seq_tokens[s];
    }
}

inline void upload_cascade_desc_chunks(void* d_desc, const CascadeGroup& grp, cudaStream_t s) {
    CascadeDevDesc host_desc{};
    fill_cascade_dev_desc(host_desc, grp);
    const auto* src_bytes = reinterpret_cast<const uint8_t*>(&host_desc);
    auto* dst_u64 = static_cast<uint64_t*>(d_desc);

    const size_t nr_ptr = size_t(grp.n_rows) * sizeof(void*);
    const size_t ns_ptr = size_t(grp.n_seqs) * sizeof(void*);
    const size_t ns_int = size_t(grp.n_seqs) * sizeof(int);
    struct ByteRange {
        size_t lo;
        size_t hi;
    };
    const ByteRange active[] = {
        {offsetof(CascadeDevDesc, q), offsetof(CascadeDevDesc, q) + nr_ptr},
        {offsetof(CascadeDevDesc, out), offsetof(CascadeDevDesc, out) + nr_ptr},
        {offsetof(CascadeDevDesc, part), offsetof(CascadeDevDesc, part) + nr_ptr},
        {offsetof(CascadeDevDesc, sfx_k), offsetof(CascadeDevDesc, sfx_k) + ns_ptr},
        {offsetof(CascadeDevDesc, sfx_v), offsetof(CascadeDevDesc, sfx_v) + ns_ptr},
        {offsetof(CascadeDevDesc, at), offsetof(CascadeDevDesc, at) + ns_ptr},
        {offsetof(CascadeDevDesc, seq_row0), offsetof(CascadeDevDesc, seq_row0) + ns_int},
        {offsetof(CascadeDevDesc, seq_tokens), offsetof(CascadeDevDesc, seq_tokens) + ns_int},
    };
    constexpr size_t kChunkBytes = sizeof(CascadeDescChunk2K);
    for (size_t off = 0; off < sizeof(CascadeDevDesc); off += kChunkBytes) {
        const size_t len = std::min(kChunkBytes, sizeof(CascadeDevDesc) - off);
        bool needed = false;
        for (const auto& br : active) {
            if (br.lo < off + len && br.hi > off) {
                needed = true;
                break;
            }
        }
        if (!needed) continue;
        CascadeDescChunk2K chunk{};
        std::memcpy(chunk.words, src_bytes + off, len);
        const int n_words = int(len / sizeof(uint64_t));
        cascade_write_desc_chunk_kernel<<<1, 256, 0, s>>>(dst_u64 + (off / sizeof(uint64_t)), chunk, n_words);
    }
}

inline void upload_cascade_desc(void* d_desc, const CascadeGroup& grp, cudaStream_t s) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
        upload_cascade_desc_chunks(d_desc, grp, s);
        return;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= CascadeDescRing::kMaxDevs) {
        (void) cudaGetLastError();
        upload_cascade_desc_chunks(d_desc, grp, s);
        return;
    }
    static auto* ring = new CascadeDescRing();
    std::lock_guard<std::mutex> lk(ring->mu);
    auto& dr = ring->devs[dev];
    auto& slot = dr.slots[dr.cursor];
    dr.cursor = (dr.cursor + 1) & (CascadeDescRing::kSlots - 1);
    if (!slot.host) {
        void* p = nullptr;
        if (cudaHostAlloc(&p, sizeof(CascadeDevDesc), cudaHostAllocDefault) == cudaSuccess) {
            slot.host = static_cast<CascadeDevDesc*>(p);
        } else {
            (void) cudaGetLastError();
            upload_cascade_desc_chunks(d_desc, grp, s);
            return;
        }
    }
    if (!slot.ev) {
        if (cudaEventCreateWithFlags(&slot.ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            upload_cascade_desc_chunks(d_desc, grp, s);
            return;
        }
    }
    if (slot.recorded) {
        (void) cudaEventSynchronize(slot.ev);
    }
    fill_cascade_dev_desc(*slot.host, grp);
    if (cudaMemcpyAsync(d_desc, slot.host, sizeof(CascadeDevDesc), cudaMemcpyHostToDevice, s) == cudaSuccess) {
        if (cudaEventRecord(slot.ev, s) == cudaSuccess) {
            slot.recorded = true;
            return;
        }
        (void) cudaGetLastError();
        (void) cudaStreamSynchronize(s);
        slot.recorded = false;
        return;
    }
    (void) cudaGetLastError();
    upload_cascade_desc_chunks(d_desc, grp, s);
}

}  // namespace

// ============================================================================
// Public Host API
// ============================================================================

int cached_env_value() noexcept {
    static const int env = strata::poly::env::env_tri("STRATA_CUDA_MUSE_NVFP4_D128");
    return env;
}

bool enabled() noexcept {
    return cuda_detail::resolve_cuda_muse_nvfp4_d128_enabled(
        g_enabled_override.load(std::memory_order_relaxed),
        cached_env_value(),
        STRATA_CUDA_TIER_BOOL("muse_nvfp4_d128"));
}

void set_enabled_for_test(int mode) noexcept {
    g_enabled_override.store(mode, std::memory_order_relaxed);
}

int override_for_test() noexcept {
    return g_enabled_override.load(std::memory_order_relaxed);
}

int env_value() noexcept {
    return cached_env_value();
}

bool prewarm_fdec_wave(void* stream) noexcept {
    return muse_sm80_supported() && fdec_wave_k64_enabled() && ensure_wave_k64_smem_attr(cs(stream));
}

void store_rows_pfx(const float* k, const float* v, const RowsPfx& caches, int n_kv, int head_dim, const long long* at,
                    int rows, void* stream) {
    if (rows <= 0) return;
    if (rows > RowsPfx::kMax || n_kv <= 0 || head_dim <= 0 || head_dim > 1024 ||
        (head_dim % kKvNvfp4Group) != 0 || !k || !at) {
        throw std::invalid_argument("muse_nvfp4_d128::store_rows_pfx: invalid geometry or null input");
    }
    (void) prewarm_fdec_wave(stream);
    const unsigned planes = (v != nullptr) ? 2u : 1u;
    const unsigned bdim = static_cast<unsigned>((head_dim + 31) & ~31);
    const dim3 grid{static_cast<unsigned>(rows), static_cast<unsigned>(n_kv), planes};
    store_rows_pfx_kernel<<<grid, bdim, 0, cs(stream)>>>(k, v, caches, n_kv, head_dim, at);
}

bool fattn_2seg(const float* q, const uint8_t* pfx_k, const uint8_t* pfx_v, const uint8_t* sfx_k, const uint8_t* sfx_v,
                int64_t pfx_len, int64_t pos, int rows, float* score, size_t score_floats, float* out, int dim,
                int n_head, int kv_heads, float scale, void* stream) {
    const int per = kv_heads > 0 ? n_head / kv_heads : 0;
    if (dim != 128 || per != 16 || per * kv_heads != n_head || rows < 1 || pos < 0 || pfx_len < 0) return false;
    if (!q || !out || !sfx_k || !sfx_v) return false;
    if (!muse_sm80_supported()) return false;
    if ((uintptr_t(q) & 15u) != 0u || (uintptr_t(out) & 7u) != 0u) return false;
    if (score && (uintptr_t(score) & 15u) != 0u) return false;
    if ((uintptr_t(sfx_k) & 7u) != 0u || (uintptr_t(sfx_v) & 7u) != 0u) return false;
    if (pfx_len > 0) {
        if (!pfx_k || !pfx_v || (uintptr_t(pfx_k) & 7u) != 0u || (uintptr_t(pfx_v) & 7u) != 0u) return false;
    }

    (void) prewarm_fdec_wave(stream);

    int sm120_sk = 1;
    if (cuda_detail::resolve_cuda_muse_nvfp4_d128_enabled(override_for_test(), env_value(), /*tier_default=*/true) &&
        muse_nvfp4_d128_sm120::fattn_2seg_enabled() &&
        muse_nvfp4_d128_sm120::try_fattn_2seg(q, pfx_k, pfx_v, sfx_k, sfx_v, pfx_len, pos, rows, score,
                                              score_floats, out, dim, n_head, kv_heads, scale, stream, &sm120_sk)) {
        if (sm120_sk > 1) {
            join_nvfp4_d128_kernel<<<dim3{static_cast<unsigned>(n_head), static_cast<unsigned>(rows)}, 128, 0,
                                     cs(stream)>>>(score, out, n_head, sm120_sk);
        }
        return true;
    }

    const int row_tiles = (rows + 7) / 8;
    const int base_ctas = row_tiles * kv_heads;
    const int sm_count = device_sm_count();
    const int64_t total_keys = pos + rows;
    int sk = 1;
    if (base_ctas < sm_count && total_keys >= 512 && score && (uintptr_t(score) & 15u) == 0u) {
        const size_t per_split_floats = size_t(rows) * size_t(n_head) * 130u;
        const int max_splits_from_score =
            (per_split_floats > 0) ? int(std::min<size_t>(128u, score_floats / per_split_floats)) : 0;
        const int max_by_keys = int(std::max<int64_t>(1, (total_keys + 255) / 256));
        const int cap = std::min(max_splits_from_score, max_by_keys);
        if (cap >= 2) {
            sk = std::clamp((sm_count + base_ctas - 1) / base_ctas, 1, cap);
        }
    }

    const float scale_log2 = scale * kLog2e;
    const dim3 grid{static_cast<unsigned>(sk), static_cast<unsigned>(kv_heads), static_cast<unsigned>(row_tiles)};
    fattn_nvfp4_d128_2seg_kernel<<<grid, kThreads, 0, cs(stream)>>>(
        q, pfx_k, pfx_v, sfx_k, sfx_v, (sk > 1) ? score : nullptr, out, rows, n_head, kv_heads,
        static_cast<long long>(pos), scale_log2, sk, row_tiles, static_cast<long long>(pfx_len));
    if (sk > 1) {
        join_nvfp4_d128_kernel<<<dim3{static_cast<unsigned>(n_head), static_cast<unsigned>(rows)}, 128, 0,
                                 cs(stream)>>>(score, out, n_head, sk);
    }
    return true;
}

bool fdec_2seg(const float* q, const uint8_t* pfx_k, const uint8_t* pfx_v, const uint8_t* sfx_k, const uint8_t* sfx_v,
               int64_t pfx_len, int64_t pos, int rows, float* score, size_t score_floats, float* out, int dim,
               int n_head, int kv_heads, float scale, const long long* at, int room, void* stream) {
    const int per = kv_heads > 0 ? n_head / kv_heads : 0;
    if (dim != 128 || per != 16 || per * kv_heads != n_head || rows < 1 || pfx_len < 0) return false;
    if (!q || !out || !sfx_k || !sfx_v) return false;
    if (!muse_sm80_supported()) return false;
    if (at) {
        if (rows > 16 || room < 1) return false;
    } else {
        if (pos < 0) return false;
    }
    if ((uintptr_t(q) & 15u) != 0u || (uintptr_t(out) & 7u) != 0u) return false;
    if (score && (uintptr_t(score) & 15u) != 0u) return false;
    if ((uintptr_t(sfx_k) & 7u) != 0u || (uintptr_t(sfx_v) & 7u) != 0u) return false;
    if (pfx_len > 0) {
        if (!pfx_k || !pfx_v || (uintptr_t(pfx_k) & 7u) != 0u || (uintptr_t(pfx_v) & 7u) != 0u) return false;
    }

    const bool wave_on = fdec_wave_k64_enabled();
    const int sm_count = wave_on ? device_sm_count() : 0;
    const float scale_log2 = scale * kLog2e;
    const size_t row_stride = size_t(n_head) * 128u;
    for (int off = 0; off < rows; off += 16) {
        const int c = std::min(16, rows - off);
        const int64_t cur_pos = pos + off;
        const int64_t span_max = at ? int64_t(room) : (cur_pos + c);
        FdecWavePlan plan = plan_fdec_wave(c, span_max, sm_count, kv_heads, n_head, score != nullptr, score_floats,
                                           wave_on);
        if (plan.use_wave && plan.use_k64 && !ensure_wave_k64_smem_attr(cs(stream))) {
            plan = plan_fdec_wave(c, span_max, 0, kv_heads, n_head, score != nullptr, score_floats, false);
        }
        const float* qc = q + size_t(off) * row_stride;
        float* oc = out + size_t(off) * row_stride;
        if (plan.use_wave) {
            const dim3 sg{static_cast<unsigned>(plan.row_tiles), static_cast<unsigned>(kv_heads),
                          static_cast<unsigned>(plan.n_splits)};
            if (plan.use_k64) {
                fdec_nvfp4_d128_2seg_wave_kernel<64, 1>
                    <<<sg, kThreads, WaveSmemStorage<64>::kTotalBytes, cs(stream)>>>(
                        qc, pfx_k, pfx_v, sfx_k, sfx_v, (plan.n_splits > 1) ? score : nullptr, oc, c, n_head,
                        kv_heads, static_cast<long long>(cur_pos), scale_log2, at, plan.n_splits,
                        static_cast<long long>(pfx_len));
            } else {
                fdec_nvfp4_d128_2seg_wave_kernel<32, 2><<<sg, kThreads, 0, cs(stream)>>>(
                    qc, pfx_k, pfx_v, sfx_k, sfx_v, (plan.n_splits > 1) ? score : nullptr, oc, c, n_head, kv_heads,
                    static_cast<long long>(cur_pos), scale_log2, at, plan.n_splits, static_cast<long long>(pfx_len));
            }
        } else {
            const dim3 sg{static_cast<unsigned>(plan.n_splits), static_cast<unsigned>(kv_heads),
                          static_cast<unsigned>(plan.row_tiles)};
            fdec_nvfp4_d128_2seg_kernel<<<sg, kThreads, 0, cs(stream)>>>(
                qc, pfx_k, pfx_v, sfx_k, sfx_v, (plan.n_splits > 1) ? score : nullptr, oc, c, n_head, kv_heads,
                static_cast<long long>(cur_pos), scale_log2, at, plan.n_splits, static_cast<long long>(pfx_len));
        }
        if (plan.n_splits > 1) {
            join_nvfp4_d128_kernel<<<dim3{static_cast<unsigned>(n_head), static_cast<unsigned>(c)}, 128, 0,
                                     cs(stream)>>>(score, oc, n_head, plan.n_splits);
        }
    }
    return true;
}

bool attend_seqs_2seg_plan(Seqs2Seg& a, float* score, size_t score_floats, int dim, int n_head, int kv_heads) {
    const int per = kv_heads > 0 ? n_head / kv_heads : 0;
    if (dim != 128 || per != 16 || per * kv_heads != n_head) return false;
    if (a.n < 1 || a.n > Seqs2Seg::kMax) return false;
    if (!muse_sm80_supported()) return false;
    if (score && (uintptr_t(score) & 15u) != 0u) return false;
    size_t at_off = 0;
    for (int k = 0; k < a.n; ++k) {
        const int c = a.tokens[k], keys = a.keys[k];
        if (c < 1 || c > 16 || keys < 1 || a.pfx_len[k] < 0) return false;
        if (!a.q[k] || !a.out[k] || !a.sfx_k[k] || !a.sfx_v[k] || !a.at[k]) return false;
        if ((uintptr_t(a.q[k]) & 15u) != 0u || (uintptr_t(a.out[k]) & 7u) != 0u) return false;
        if ((uintptr_t(a.sfx_k[k]) & 7u) != 0u || (uintptr_t(a.sfx_v[k]) & 7u) != 0u) return false;
        if (a.pfx_len[k] > 0) {
            if (!a.pfx_k[k] || !a.pfx_v[k] || (uintptr_t(a.pfx_k[k]) & 7u) != 0u ||
                (uintptr_t(a.pfx_v[k]) & 7u) != 0u) {
                return false;
            }
        }
        const int ns = seq_splits_g16(keys, a.n);
        const size_t mine = (ns > 1) ? size_t(c) * size_t(n_head) * size_t(ns) * 130u : 0u;
        if (ns > 1 && (!score || at_off + mine > score_floats)) return false;
        a.score[k] = (ns > 1) ? (score + at_off) : nullptr;
        at_off += ((mine + 3u) / 4u) * 4u;
    }
    return true;
}

void attend_seqs_2seg(const Seqs2Seg& a, int dim, int n_head, int kv_heads, float scale, void* stream) {
    (void) dim;
    int max_splits = 1, max_row_tiles = 1, max_tokens = 1;
    for (int k = 0; k < a.n; ++k) {
        const int c = a.tokens[k];
        max_splits = std::max(max_splits, seq_splits_g16(a.keys[k], a.n));
        max_row_tiles = std::max(max_row_tiles, (c + 7) / 8);
        max_tokens = std::max(max_tokens, c);
    }
    const float scale_log2 = scale * kLog2e;
    const dim3 sg{static_cast<unsigned>(max_splits), static_cast<unsigned>(kv_heads),
                  static_cast<unsigned>(a.n * max_row_tiles)};
    seqs_nvfp4_d128_2seg_kernel<<<sg, kThreads, 0, cs(stream)>>>(a, n_head, kv_heads, scale_log2, max_row_tiles);
    if (max_splits > 1) {
        seqs_nvfp4_d128_join_kernel<<<dim3{static_cast<unsigned>(n_head), static_cast<unsigned>(max_tokens),
                                           static_cast<unsigned>(a.n)},
                                      128, 0, cs(stream)>>>(a, n_head);
    }
}

bool cascade_group_plan(CascadeGroup& grp, float* score, size_t score_floats, int dim, int n_head, int kv_heads) {
    grp.d_desc = nullptr;
    const int per = kv_heads > 0 ? n_head / kv_heads : 0;
    if (dim != 128 || per != 16 || per * kv_heads != n_head) return false;
    if (!muse_sm80_supported()) return false;
    if (grp.n_rows < 2 || grp.n_rows > CascadeGroup::kMaxRows) return false;
    if (grp.n_seqs < 1 || grp.n_seqs > CascadeGroup::kMaxRows) return false;
    if (grp.pfx_len < 256 || !grp.pfx_k || !grp.pfx_v || !score) return false;
    if ((uintptr_t(score) & 15u) != 0u || (uintptr_t(grp.pfx_k) & 7u) != 0u || (uintptr_t(grp.pfx_v) & 7u) != 0u)
        return false;
    for (int r = 0; r < grp.n_rows; ++r) {
        if (!grp.q[r] || !grp.out[r] || (uintptr_t(grp.q[r]) & 15u) != 0u || (uintptr_t(grp.out[r]) & 7u) != 0u)
            return false;
    }
    int max_sfx_sized = 0;
    uint64_t covered[4] = {};
    for (int s = 0; s < grp.n_seqs; ++s) {
        if (grp.seq_tokens[s] < 1 || grp.seq_tokens[s] > 16 || grp.seq_row0[s] < 0 ||
            grp.seq_row0[s] + grp.seq_tokens[s] > grp.n_rows || !grp.at[s] || !grp.sfx_k[s] || !grp.sfx_v[s]) {
            return false;
        }
        if ((uintptr_t(grp.sfx_k[s]) & 7u) != 0u || (uintptr_t(grp.sfx_v[s]) & 7u) != 0u) return false;
        for (int t = 0; t < grp.seq_tokens[s]; ++t) {
            const int r = grp.seq_row0[s] + t;
            const uint64_t bit = uint64_t(1) << (r & 63);
            if ((covered[r >> 6] & bit) != 0u) return false;
            covered[r >> 6] |= bit;
        }
        max_sfx_sized = std::max(max_sfx_sized, grp.seq_sfx_sized[s]);
    }
    for (int w = 0; w < 4; ++w) {
        const int rem = grp.n_rows - w * 64;
        const uint64_t expect = (rem <= 0) ? uint64_t(0)
                                           : (rem >= 64 ? ~uint64_t(0) : ((uint64_t(1) << rem) - 1u));
        if (covered[w] != expect) return false;
    }

    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(score);
    const uintptr_t aligned_addr = (base_addr + 255u) & ~uintptr_t(255u);
    const size_t pad_bytes = aligned_addr - base_addr;
    const size_t desc_bytes = (sizeof(CascadeDevDesc) + 255u) & ~size_t(255u);
    const size_t header_floats = (pad_bytes + desc_bytes) / sizeof(float);
    if (score_floats <= header_floats) return false;
    const size_t rem_floats = score_floats - header_floats;
    float* const part_base = score + header_floats;

    int sk_sfx = (max_sfx_sized > 2048) ? std::clamp((max_sfx_sized + 1023) / 1024, 1, 16) : 1;
    const size_t per_split_floats = size_t(grp.n_rows) * size_t(n_head) * 130u;
    if (per_split_floats == 0) return false;
    const int max_total_splits = int(std::min<size_t>(64u, rem_floats / per_split_floats));
    if (max_total_splits < 2) return false;
    if (sk_sfx >= max_total_splits) sk_sfx = std::max(1, max_total_splits - 1);
    const int max_sk_mem = std::max(1, max_total_splits - sk_sfx);

    const int sm_count = device_sm_count();
    const int n_row_groups = (grp.n_rows + 7) / 8;
    const int base = std::max(1, n_row_groups * kv_heads);
    const int max_by_keys = (grp.pfx_len >= 4096) ? int(std::max<int64_t>(1, (grp.pfx_len + 511) / 512))
                                                  : int(std::max<int64_t>(1, (grp.pfx_len + 255) / 256));
    const int cap_sk = std::min(max_sk_mem, max_by_keys);
    const int sk_pfx = std::clamp((grp.pfx_len >= 4096) ? ((sm_count + base - 1) / base) : (sm_count / base), 1,
                                  cap_sk);

    const int total_splits = sk_pfx + sk_sfx;
    const size_t per_row_floats = ((size_t(n_head) * size_t(total_splits) * 130u + 3u) / 4u) * 4u;
    if (per_row_floats * size_t(grp.n_rows) > rem_floats) return false;

    grp.sk_pfx = sk_pfx;
    grp.sk_sfx = sk_sfx;
    grp.d_desc = reinterpret_cast<void*>(aligned_addr);
    for (int r = 0; r < grp.n_rows; ++r) {
        grp.part[r] = part_base + size_t(r) * per_row_floats;
    }
    return true;
}

void cascade_group_run(const CascadeGroup& grp, int dim, int n_head, int kv_heads, float scale, void* stream) {
    (void) dim;
    if (!grp.d_desc || grp.n_rows < 2 || grp.n_rows > CascadeGroup::kMaxRows || grp.n_seqs < 1 ||
        grp.n_seqs > CascadeGroup::kMaxRows) {
        return;
    }
    const int n_row_groups = (grp.n_rows + 7) / 8;
    const float scale_log2 = scale * kLog2e;
    const cudaStream_t s = cs(stream);

    upload_cascade_desc(grp.d_desc, grp, s);
    const auto* const d_desc = static_cast<const CascadeDevDesc*>(grp.d_desc);

    CascadePfxArgs pfx_a{};
    pfx_a.desc = d_desc;
    pfx_a.pfx_k = grp.pfx_k;
    pfx_a.pfx_v = grp.pfx_v;
    pfx_a.pfx_len = static_cast<long long>(grp.pfx_len);
    pfx_a.n_rows = grp.n_rows;
    pfx_a.sk_pfx = grp.sk_pfx;
    pfx_a.sk_sfx = grp.sk_sfx;
    pfx_a.n_row_groups = n_row_groups;

    int max_row_tiles = 1;
    for (int s_idx = 0; s_idx < grp.n_seqs; ++s_idx) {
        max_row_tiles = std::max(max_row_tiles, (grp.seq_tokens[s_idx] + 7) / 8);
    }
    CascadeSfxArgs sfx_a{};
    sfx_a.desc = d_desc;
    sfx_a.pfx_len = static_cast<long long>(grp.pfx_len);
    sfx_a.n_seqs = grp.n_seqs;
    sfx_a.sk_pfx = grp.sk_pfx;
    sfx_a.sk_sfx = grp.sk_sfx;
    sfx_a.max_row_tiles = max_row_tiles;

    CascadeJoinArgs join_a{};
    join_a.desc = d_desc;
    join_a.total_splits = grp.sk_pfx + grp.sk_sfx;

    const dim3 pfx_grid{static_cast<unsigned>(grp.sk_pfx * n_row_groups), static_cast<unsigned>(kv_heads), 1u};
    const dim3 sfx_grid{static_cast<unsigned>(grp.sk_sfx), static_cast<unsigned>(kv_heads),
                        static_cast<unsigned>(grp.n_seqs * max_row_tiles)};
    const dim3 join_grid{static_cast<unsigned>(n_head), static_cast<unsigned>(grp.n_rows), 1u};

    cascade_pfx_nvfp4_d128_kernel<<<pfx_grid, kThreads, 0, s>>>(pfx_a, n_head, kv_heads, scale_log2);
    cascade_sfx_nvfp4_d128_kernel<<<sfx_grid, kThreads, 0, s>>>(sfx_a, n_head, kv_heads, scale_log2);
    cascade_join_nvfp4_d128_kernel<<<join_grid, 128, 0, s>>>(join_a, n_head);
}

}  // namespace strata::poly::muse_nvfp4_d128

#else  // HIP build: clean no-op stubs (matching attn_flash128_v2.cu)

namespace strata::poly::muse_nvfp4_d128 {

bool enabled() noexcept { return false; }
void set_enabled_for_test(int) noexcept {}
int override_for_test() noexcept { return -1; }
int env_value() noexcept { return -1; }
bool prewarm_fdec_wave(void*) noexcept { return false; }

void store_rows_pfx(const float*, const float*, const RowsPfx&, int, int, const long long*, int, void*) {}

bool fattn_2seg(const float*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, int64_t, int64_t, int,
                float*, size_t, float*, int, int, int, float, void*) {
    return false;
}

bool fdec_2seg(const float*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, int64_t, int64_t, int,
               float*, size_t, float*, int, int, int, float, const long long*, int, void*) {
    return false;
}

bool attend_seqs_2seg_plan(Seqs2Seg&, float*, size_t, int, int, int) { return false; }
void attend_seqs_2seg(const Seqs2Seg&, int, int, int, float, void*) {}

bool cascade_group_plan(CascadeGroup&, float*, size_t, int, int, int) { return false; }
void cascade_group_run(const CascadeGroup&, int, int, int, float, void*) {}

}  // namespace strata::poly::muse_nvfp4_d128

#endif
