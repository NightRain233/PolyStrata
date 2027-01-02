// src/poly/dflash2_poly.cu - standalone DFlash2 speculative drafter for strata-poly (CUDA & HIP).
//
// See dflash2_poly.hpp for architecture overview.
// Zero edits to strata core/program/kernels: every DFlash2-specific kernel lives in this translation unit and
// links only public headers (strata/kernels/dp4a.hpp, strata/kernels/native_mmvq.hpp, strata/kernels/gfx_arch.hpp,
// strata/poly/kernels.hpp) plus hip_compat on HIP builds.
#include "dflash2_poly.hpp"
#include "batch_leviathan_ctx.hpp"
#include "dflash2_poly_nvfp4.cuh"
#include "dflash2_poly_batch_tc.cuh"
#include "draft_head_q4.hpp"
#include "draft_head_screen.hpp"
#include "hip_mall_io.cuh"
#include "poly_env.hpp"
#include "poly_pdl.hpp"
#include "vram_physical.hpp"
#include "wide_mmvq.hpp"
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
#define STRATA_DF2_HAS_CUBLAS 1
#include "cuda_tier_query.hpp"
#include "df2_head_slice_policy.hpp"
#define STRATA_POLY_DF2_SM120_NG_IMPL 1
#include "df2_sm120_ng.cuh"
#endif
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
#define STRATA_POLY_DF2_Q4_SM120_IMPL 1
#endif
#include "df2_q4_sm120.cuh"
#if defined(STRATA_POLY_HIP_F16_WMMA)
#include "mmq_hip_wmma.hpp"
#endif

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/poly/kernels.hpp"

#if defined(STRATA_DF2_HAS_CUBLAS)
#include <cublas_v2.h>
#include <cuda_bf16.h>
#elif !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::poly {
namespace {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

struct OnDevice {
    int prev = 0;
    bool restore = false;
    explicit OnDevice(int dev) {
        if (dev >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            if (cudaSetDevice(dev) == cudaSuccess) restore = true;
        }
    }
    ~OnDevice() {
        if (restore) (void) cudaSetDevice(prev);
    }
};

inline void check_kernel(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dflash2_poly kernel %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("dflash2_poly kernel ") + what + ": " + cudaGetErrorString(e));
    }
}

inline bool alloc_mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// ============================================================================
// Device primitives (CUDA + HIP Wave32 dual-compatible)
// ============================================================================

constexpr int kHd = 128;
constexpr int kAttnChunk = 64;     // 64 keys/CTA -> 33 chunks for 2048 window; saturates 114+ SMs even at NKV=2
constexpr int kMaxAttnChunks = 33; // ceil((2047 + 8) / 64) = 33
constexpr int kTopBlocks = 64;
constexpr int kMaxTopBlocks = 256; // max partial top-k blocks (64 standard, up to 256 fused Q4 head top-k)
constexpr int kTopK = 16;
constexpr int kTopChunkMax = 8192; // supports up to 64 * 8192 = 524,288 vocab

template <typename T>
__device__ __forceinline__ T df2_ldg(const T* p) {
#if defined(__HIPCC__)
    return *p;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ float df2_bf16f(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }
#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ uint16_t df2_f2fp16(float x) {
    return __half_as_ushort(__float2half_rn(x));
}
#endif

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
template <int O>
__device__ __forceinline__ float df2_xmov(float v) {
    if constexpr (O == 16) {
        return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u,
                                                           0xfedcba98u, false, false));
    } else {
        return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + O, 0xf, 0xf, false));
    }
}
template <int O>
__device__ __forceinline__ int df2_xmov_i32(int v) {
    if constexpr (O == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_update_dpp(0, v, 0x160 + O, 0xf, 0xf, false);
}
#else
template <int O>
__device__ __forceinline__ float df2_xmov(float v) {
    return __shfl_xor_sync(0xffffffffu, v, O);
}
template <int O>
__device__ __forceinline__ int df2_xmov_i32(int v) {
    return __shfl_xor_sync(0xffffffffu, v, O);
}
#endif

template <int O>
__device__ __forceinline__ float df2_tplain(float x) {
    if constexpr (O >= 1) {
        x += df2_xmov<O>(x);
        return df2_tplain<O / 2>(x);
    } else {
        return x;
    }
}

__device__ __forceinline__ float df2_wave_sum(float v) { return df2_tplain<16>(v); }

__device__ __forceinline__ float df2_wave_max(float v) {
    v = fmaxf(v, df2_xmov<16>(v));
    v = fmaxf(v, df2_xmov<8>(v));
    v = fmaxf(v, df2_xmov<4>(v));
    v = fmaxf(v, df2_xmov<2>(v));
    v = fmaxf(v, df2_xmov<1>(v));
    return v;
}

__host__ __device__ constexpr int df2_log2c(int p) {
    return p <= 1 ? 0 : p == 2 ? 1 : p == 4 ? 2 : p == 8 ? 3 : p == 16 ? 4 : 5;
}

template <int CNT, int O = 16>
__device__ __forceinline__ float df2_tsum(float* v, int lane) {
    if constexpr (CNT > 1) {
        constexpr int H = CNT / 2;
        const bool hi = (lane & O) != 0;
#pragma unroll
        for (int j = 0; j < H; ++j) {
            const float send = hi ? v[j] : v[j + H];
            const float keep = hi ? v[j + H] : v[j];
            v[j] = keep + df2_xmov<O>(send);
        }
        return df2_tsum<H, O / 2>(v, lane);
    } else {
        return df2_tplain<O>(v[0]);
    }
}

template <int P>
__device__ __forceinline__ int df2_tsum_token(int lane) {
    constexpr int L = df2_log2c(P);
    int k = 0;
#pragma unroll
    for (int b = 0; b < L; ++b) k = (k << 1) | ((lane >> (4 - b)) & 1);
    return k;
}

template <int P>
__device__ __forceinline__ int df2_tsum_lane(int k) {
    constexpr int L = df2_log2c(P);
    int lane = 0;
#pragma unroll
    for (int b = 0; b < L; ++b) lane |= ((k >> (L - 1 - b)) & 1) << (4 - b);
    return lane;
}

template <int O>
__device__ __forceinline__ void df2_topk_step(float& bv, int& bi) {
    const float ov = df2_xmov<O>(bv);
    const int oi = df2_xmov_i32<O>(bi);
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

template <int O>
__device__ __forceinline__ void df2_topk_step3(float& bv, int& bi, int& bp) {
    const float ov = df2_xmov<O>(bv);
    const int oi = df2_xmov_i32<O>(bi);
    const int op = df2_xmov_i32<O>(bp);
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        bp = op;
    }
}

#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define POLY_DF2_TC_SM80 1
#else
#define POLY_DF2_TC_SM80 0
#endif

#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define POLY_DF2_WMMA_GFX11 1
#else
#define POLY_DF2_WMMA_GFX11 0
#endif

#if POLY_DF2_TC_SM80
__device__ __forceinline__ void df2_mma_bf16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                      uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void df2_mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                    uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t df2_u4x4_to_s8x4(uint32_t q) {
    return (q & 0x07070707u) | ((~q & 0x08080808u) * 0x1Fu);
}

__device__ __forceinline__ uint32_t df2_f2bf16x2(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

__device__ __forceinline__ uint16_t df2_f2bf16(float a) {
    const __nv_bfloat16 h = __float2bfloat16_rn(a);
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}
#endif

#if defined(STRATA_DF2_HAS_CUBLAS)
std::atomic<int> g_df2_ctx_cublas_override{-1};

inline bool df2_ctx_cublas_enabled_impl() noexcept {
    const int ov = g_df2_ctx_cublas_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const int env = cuda_detail::parse_optional_bool_env("STRATA_POLY_DF2_CTX_CUBLAS");
    if (env >= 0) return env != 0;
    return STRATA_CUDA_TIER_BOOL("df2_ctx_cublas");
}

// ============================================================================
// CUDA cuBLAS BF16 Tensor Core prefill context kernels (zero local arrays -> STACK:0 LOCAL:0)
// ============================================================================

__global__ void __launch_bounds__(256)
f32_to_bf16_vec_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n_elems) {
#if POLY_DF2_TC_SM80
    const size_t i4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = i4 * 4u;
    if (base + 3u < n_elems) {
        const float4 v = *reinterpret_cast<const float4*>(src + base);
        uint2 out;
        out.x = df2_f2bf16x2(v.x, v.y);
        out.y = df2_f2bf16x2(v.z, v.w);
        *reinterpret_cast<uint2*>(dst + base) = out;
    } else if (base < n_elems) {
        for (size_t k = base; k < n_elems; ++k) {
            dst[k] = df2_f2bf16(src[k]);
        }
    }
#else
    (void) src; (void) dst; (void) n_elems;
#endif
}

// Dequantizes rows [r0, r0 + slice_rows) of tiled Q4_0 MatSlot (matching bf16_to_q4_tile_kernel) to row-major BF16.
// 8 threads per 32-element block (4 contiguous elements/thread, 100% coalesced uint2 stores).
__global__ void __launch_bounds__(256)
dequant_q4_0_to_bf16_kernel(const uint8_t* __restrict__ qs, const __half* __restrict__ dpl,
                            uint16_t* __restrict__ dst, int r0, int slice_rows, int n_in) {
#if POLY_DF2_TC_SM80
    const size_t nb = static_cast<size_t>(n_in >> 5);
    const size_t total_blocks = static_cast<size_t>(slice_rows) * nb;
    const size_t blk_idx = static_cast<size_t>(blockIdx.x) * 32u + static_cast<size_t>(threadIdx.x >> 3);
    if (blk_idx >= total_blocks) return;
    const int t = static_cast<int>(threadIdx.x & 7);
    const size_t local_row = blk_idx / nb;
    const size_t blk = blk_idx - local_row * nb;
    const size_t row = static_cast<size_t>(r0) + local_row;
    const size_t g = row >> 3;
    const size_t r = row & 7u;
    const size_t st = blk >> 4;
    const size_t bi = blk & 15u;

    const float d = __half2float(df2_ldg(dpl + g * 8u * nb + st * 128u + r * 16u + bi));
    const uint8_t* q_blk = qs + g * 8u * static_cast<size_t>(n_in >> 1) + st * 2048u + r * 256u + bi * 16u;
    const uint32_t word = df2_ldg(reinterpret_cast<const uint32_t*>(q_blk) + (t >> 1));
    const int sh = (t & 1) ? 4 : 0;
    const int q0 = static_cast<int>((word >> (sh + 0)) & 0xFu) - 8;
    const int q1 = static_cast<int>((word >> (sh + 8)) & 0xFu) - 8;
    const int q2 = static_cast<int>((word >> (sh + 16)) & 0xFu) - 8;
    const int q3 = static_cast<int>((word >> (sh + 24)) & 0xFu) - 8;

    uint2 out;
    out.x = df2_f2bf16x2(static_cast<float>(q0) * d, static_cast<float>(q1) * d);
    out.y = df2_f2bf16x2(static_cast<float>(q2) * d, static_cast<float>(q3) * d);
    *reinterpret_cast<uint2*>(dst + local_row * static_cast<size_t>(n_in) + blk * 32u +
                              static_cast<size_t>(t) * 4u) = out;
#else
    (void) qs; (void) dpl; (void) dst; (void) r0; (void) slice_rows; (void) n_in;
#endif
}

// Dequantizes rows [r0, r0 + slice_rows) of tiled Q8_0 MatSlot (matching bf16_to_q8_tile_kernel) to row-major BF16.
// 8 threads per 32-element block (4 contiguous elements/thread, 100% coalesced uint2 stores).
__global__ void __launch_bounds__(256)
dequant_q8_0_to_bf16_kernel(const int8_t* __restrict__ qs, const __half* __restrict__ dpl,
                            uint16_t* __restrict__ dst, int r0, int slice_rows, int n_in) {
#if POLY_DF2_TC_SM80
    const size_t nb = static_cast<size_t>(n_in >> 5);
    const size_t total_blocks = static_cast<size_t>(slice_rows) * nb;
    const size_t blk_idx = static_cast<size_t>(blockIdx.x) * 32u + static_cast<size_t>(threadIdx.x >> 3);
    if (blk_idx >= total_blocks) return;
    const int t = static_cast<int>(threadIdx.x & 7);
    const size_t local_row = blk_idx / nb;
    const size_t blk = blk_idx - local_row * nb;
    const size_t row = static_cast<size_t>(r0) + local_row;
    const size_t g = row >> 3;
    const size_t r = row & 7u;
    const size_t st = blk >> 4;
    const size_t bi = blk & 15u;

    const float d = __half2float(df2_ldg(dpl + g * 8u * nb + st * 128u + r * 16u + bi));
    const int8_t* q_blk = qs + g * 8u * static_cast<size_t>(n_in) + st * 4096u + r * 512u + bi * 32u;
    const uint32_t w4 = df2_ldg(reinterpret_cast<const uint32_t*>(q_blk) + t);
    const int q0 = static_cast<int>(static_cast<int8_t>(w4 & 0xFFu));
    const int q1 = static_cast<int>(static_cast<int8_t>((w4 >> 8) & 0xFFu));
    const int q2 = static_cast<int>(static_cast<int8_t>((w4 >> 16) & 0xFFu));
    const int q3 = static_cast<int>(static_cast<int8_t>((w4 >> 24) & 0xFFu));

    uint2 out;
    out.x = df2_f2bf16x2(static_cast<float>(q0) * d, static_cast<float>(q1) * d);
    out.y = df2_f2bf16x2(static_cast<float>(q2) * d, static_cast<float>(q3) * d);
    *reinterpret_cast<uint2*>(dst + local_row * static_cast<size_t>(n_in) + blk * 32u +
                              static_cast<size_t>(t) * 4u) = out;
#else
    (void) qs; (void) dpl; (void) dst; (void) r0; (void) slice_rows; (void) n_in;
#endif
}

// RMSNorm on FP32 h[m, N] with gamma[N] -> BF16 out_bf16[m, N] (exact FP32 reduction + rsqrtf matching rms_quant_kernel).
__global__ void __launch_bounds__(256)
rms_norm_to_bf16_kernel(const float* __restrict__ h, const float* __restrict__ gamma,
                        uint16_t* __restrict__ out_bf16, int N, float eps) {
#if POLY_DF2_TC_SM80
    const int col = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float red[8];
    const float* row = h + static_cast<size_t>(col) * static_cast<size_t>(N);
    uint16_t* dst = out_bf16 + static_cast<size_t>(col) * static_cast<size_t>(N);
    const int n4 = N >> 2;
    float ss = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += 256) {
        const float4 v = *reinterpret_cast<const float4*>(row + i4 * 4);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float scale = rsqrtf(tot / static_cast<float>(N) + eps);
    for (int i4 = tid; i4 < n4; i4 += 256) {
        const float4 v = *reinterpret_cast<const float4*>(row + i4 * 4);
        const float4 g = *reinterpret_cast<const float4*>(gamma + i4 * 4);
        uint2 out;
        out.x = df2_f2bf16x2(v.x * scale * g.x, v.y * scale * g.y);
        out.y = df2_f2bf16x2(v.z * scale * g.z, v.w * scale * g.w);
        *reinterpret_cast<uint2*>(dst + i4 * 4) = out;
    }
#else
    (void) h; (void) gamma; (void) out_bf16; (void) N; (void) eps;
#endif
}
#endif

// ============================================================================
// Load-time GPU weight conversion & tiling kernels (zero external packing)
// ============================================================================

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n, float add) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = df2_bf16f(src[i]) + add;
}

__global__ void add_const_f32_kernel(float* __restrict__ dst, size_t n, float add) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += add;
}

// BF16 row-major [n_out, n_in] -> tiled Q8_0 (qs plane [n_out * n_in], dpl [n_out * n_in / 32]).
// One thread per 32-element block.
__global__ void bf16_to_q8_tile_kernel(const uint16_t* __restrict__ src, int8_t* __restrict__ qs,
                                       __half* __restrict__ dpl, int n_in, int64_t n_blocks) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const int nb = n_in / 32;
    const int64_t row = b / nb;
    const int blk = (int) (b % nb);
    const int64_t g = row / 8;
    const int r = (int) (row % 8), st = blk / 16, bi = blk % 16;

    const uint16_t* s = src + b * 32;
    float v[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = df2_bf16f(s[i]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const float d = amax / 127.0f;
    const __half dh = __float2half(d);
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    dpl[g * 8 * nb + (int64_t) st * 128 + r * 16 + bi] = dh;
    int8_t* o = qs + g * 8 * n_in + (int64_t) st * 4096 + r * 512 + bi * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        int q = __float2int_rn(v[i] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        o[i] = (int8_t) q;
    }
}

// BF16 row-major [n_out, n_in] -> tiled Q4_0 nibble plane + fp16 scale plane (ggml Q4_0 quantization).
// One thread per 32-element block.
__global__ void bf16_to_q4_tile_kernel(const uint16_t* __restrict__ src, uint8_t* __restrict__ qs,
                                       __half* __restrict__ dpl, int n_in, int64_t n_blocks) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const int nb = n_in / 32;
    const int64_t row = b / nb;
    const int blk = (int) (b % nb);
    const int64_t g = row / 8;
    const int r = (int) (row % 8), st = blk / 16, bi = blk % 16;

    const uint16_t* s = src + b * 32;
    float v[32];
    float amax = 0.0f, mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = df2_bf16f(s[i]);
        const float a = fabsf(v[i]);
        if (a > amax) {
            amax = a;
            mx = v[i];
        }
    }
    const float d = mx / -8.0f;
    const __half dh = __float2half(d);
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t q[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        int qi = (int) (v[i] * inv + 8.5f);
        if (qi < 0) qi = 0;
        if (qi > 15) qi = 15;
        q[i] = (uint8_t) qi;
    }
    dpl[g * 8 * nb + (int64_t) st * 128 + r * 16 + bi] = dh;

    uint32_t wd[4];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int base = half * 16;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t word = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t q_lo = q[base + w * 8 + p];
                const uint32_t q_hi = q[base + w * 8 + 4 + p];
                word |= (q_lo | (q_hi << 4)) << (p * 8);
            }
            wd[half * 2 + w] = word;
        }
    }
    uint8_t* o = qs + g * 8 * (n_in / 2) + (int64_t) st * 2048 + r * 256 + bi * 16;
    *reinterpret_cast<uint4*>(o) = make_uint4(wd[0], wd[1], wd[2], wd[3]);
}

// BF16 [rows, rank] -> standard ggml Q4_0 rows (18 bytes / 32 vals), for optional Q4_0 selector codebooks.
__global__ void bf16_to_q4_rows_kernel(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst,
                                       int64_t n_blocks) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const uint16_t* s = src + b * 32;
    float v[32];
    float amax = 0.0f, mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = df2_bf16f(s[i]);
        const float a = fabsf(v[i]);
        if (a > amax) {
            amax = a;
            mx = v[i];
        }
    }
    const float d = mx / -8.0f;
    const __half dh = __float2half(d);
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t* out = dst + b * 18;
    const uint16_t d_bits = __half_as_ushort(dh);
    out[0] = (uint8_t) (d_bits & 0xffu);
    out[1] = (uint8_t) (d_bits >> 8);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int q0 = (int) (v[i] * inv + 8.5f);
        int q1 = (int) (v[i + 16] * inv + 8.5f);
        q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
        q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
        out[2 + i] = (uint8_t) (q0 | (q1 << 4));
    }
}

__global__ void gather_rows_kernel(const uint8_t* __restrict__ src, int64_t row_bytes,
                                   const int32_t* __restrict__ idx, int64_t n_rows, uint8_t* __restrict__ dst) {
    const int64_t r = blockIdx.x;
    if (r >= n_rows) return;
    const uint8_t* s = src + (int64_t) idx[r] * row_bytes;
    uint8_t* d = dst + r * row_bytes;
    for (int64_t i = threadIdx.x; i < row_bytes; i += blockDim.x) d[i] = s[i];
}

// ============================================================================
// Target token_embd GPU gather & metadata staging kernels
// ============================================================================

__constant__ int8_t kIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

__device__ __forceinline__ void k4_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Gathers `n` token rows from device `tok_embd` (GGUF type) into float32 `out[n][n_embd]`.
__global__ void embed_gather_kernel(const uint8_t* __restrict__ tok_embd, uint32_t tok_type, int64_t n_vocab,
                                    const int32_t* tokens, int n_embd, float* out) {
    poly_pdl_wait();
    poly_pdl_trigger();
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    int64_t tok = (int64_t) tokens[r];
    if (tok < 0 || tok >= n_vocab) tok = 0;
    float v = 0.0f;
    if (tok_type == 0u) {   // F32
        v = reinterpret_cast<const float*>(tok_embd)[tok * n_embd + i];
    } else if (tok_type == 1u) {   // F16
        v = __half2float(reinterpret_cast<const __half*>(tok_embd)[tok * n_embd + i]);
    } else if (tok_type == 30u) {   // BF16
        v = df2_bf16f(reinterpret_cast<const uint16_t*>(tok_embd)[tok * n_embd + i]);
    } else if (tok_type == 2u) {   // Q4_0: 18 B / 32
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 18u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const int j = i & 31;
        const uint8_t b = blk[2 + (j & 15)];
        const int q = (j < 16) ? (b & 15) : (b >> 4);
        v = (float) (q - 8) * d;
    } else if (tok_type == 6u) {   // Q5_0: 22 B / 32
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 22u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const uint32_t qh = (uint32_t) blk[2] | ((uint32_t) blk[3] << 8) | ((uint32_t) blk[4] << 16) |
                            ((uint32_t) blk[5] << 24);
        const int j = i & 31;
        const int jl = j & 15;
        const uint8_t b = blk[6 + jl];
        const int lo4 = (j < 16) ? (b & 15) : (b >> 4);
        const int hi1 = (j < 16) ? (((qh >> jl) & 1u) << 4) : (((qh >> (jl + 16)) & 1u) << 4);
        v = (float) ((lo4 | hi1) - 16) * d;
    } else if (tok_type == 8u) {   // Q8_0: 34 B / 32
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 34u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        v = d * (float) (int8_t) blk[2 + (i & 31)];
    } else if (tok_type == 12u) {   // Q4_K: 144 B / 256
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 8) + (i >> 8)) * 144u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const float dmin = __half2float(__ushort_as_half((uint16_t) blk[2] | ((uint16_t) blk[3] << 8)));
        const int rem = i & 255, sb = rem >> 5, l = rem & 31;
        uint8_t s0, m0;
        k4_scale_min(sb, blk + 4, s0, m0);
        const uint8_t b = blk[16 + 32 * (sb >> 1) + l];
        const int qv = (sb & 1) ? (b >> 4) : (b & 15);
        v = d * (float) s0 * (float) qv - dmin * (float) m0;
    } else if (tok_type == 13u) {   // Q5_K: 176 B / 256
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 8) + (i >> 8)) * 176u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const float dmin = __half2float(__ushort_as_half((uint16_t) blk[2] | ((uint16_t) blk[3] << 8)));
        const int rem = i & 255, sb = rem >> 5, l = rem & 31;
        uint8_t s0, m0;
        k4_scale_min(sb, blk + 4, s0, m0);
        const uint8_t b = blk[48 + 32 * (sb >> 1) + l];
        const uint8_t qh = blk[16 + l];
        const int qv = ((sb & 1) ? (b >> 4) : (b & 15)) + ((qh & (1u << sb)) ? 16 : 0);
        v = d * (float) s0 * (float) qv - dmin * (float) m0;
    } else if (tok_type == 14u) {   // Q6_K: 210 B / 256
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 8) + (i >> 8)) * 210u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[208] | ((uint16_t) blk[209] << 8)));
        const int rem = i & 255;
        const int half = rem >> 7;        // 0..1 (128 vals each)
        const int rem128 = rem & 127;
        const int q_grp = rem128 >> 5;    // 0..3 (32 vals each)
        const int l = rem128 & 31;
        const uint8_t* ql = blk + half * 64;
        const uint8_t* qh = blk + 128 + half * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
        const int is = l >> 4;
        int q = 0;
        if (q_grp == 0) q = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        else if (q_grp == 1) q = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        else if (q_grp == 2) q = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        else q = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        v = d * (float) sc[is + q_grp * 2] * (float) q;
    } else if (tok_type == 20u) {   // IQ4_NL: 18 B / 32
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 18u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const int j = i & 31;
        const uint8_t b = blk[2 + (j & 15)];
        const int q = (j < 16) ? (b & 15) : (b >> 4);
        v = d * (float) kIq4NlValues[q];
    } else if (tok_type == 23u) {   // IQ4_XS: 136 B / 256
        const uint8_t* blk = tok_embd + (tok * (n_embd >> 8) + (i >> 8)) * 136u;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const uint16_t sh = (uint16_t) blk[2] | ((uint16_t) blk[3] << 8);
        const int rem = i & 255, ib = rem >> 5, j = rem & 31;
        const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        const uint8_t b = blk[8 + ib * 16 + (j & 15)];
        const int q = (j < 16) ? (b & 15) : (b >> 4);
        v = dl * (float) kIq4NlValues[q];
    }
    out[(size_t) r * n_embd + i] = v;
}

__global__ void host_embed_fill_kernel(const float* anchor_emb, const float* __restrict__ mask_emb,
                                       float* out, int n_embd, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float mv = (i < n_embd) ? mask_emb[i] : 0.0f;
    poly_pdl_wait();
    poly_pdl_trigger();
    if (i >= n_embd) return;
    out[i] = anchor_emb[i];
    for (int r = 1; r < rows; ++r) out[(size_t) r * n_embd + i] = mv;
}

__global__ void host_embed_fill_slots_kernel(const float* anchor_embs, const float* __restrict__ mask_emb,
                                             float* out, int n_embd, int block_size, int n_slots) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = blockIdx.y;
    const float mv = (i < n_embd) ? mask_emb[i] : 0.0f;
    poly_pdl_wait();
    poly_pdl_trigger();
    if (i >= n_embd || s >= n_slots) return;
    const float av = anchor_embs[(size_t) s * n_embd + i];
    float* dst = out + (size_t) s * (size_t) block_size * (size_t) n_embd;
    dst[i] = av;
    for (int r = 1; r < block_size; ++r) dst[(size_t) r * n_embd + i] = mv;
}

__global__ void gather_slot_rows_kernel(const float* fn, int slot_stride, int row0, int m, int N,
                                        float* out) {
    poly_pdl_wait();
    poly_pdl_trigger();
    const int dst_r = (int) blockIdx.x;
    const int s = dst_r / m;
    const int k = dst_r - s * m;
    const float* src = fn + (size_t) (s * slot_stride + row0 + k) * (size_t) N;
    float* dst = out + (size_t) dst_r * (size_t) N;
    for (int i = (int) threadIdx.x; i < N; i += (int) blockDim.x) dst[i] = src[i];
}

__global__ void copy_i32_kernel(int32_t* dst, const int32_t* src, int n) {
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) dst[i] = src[i];
    poly_pdl_trigger();
}

__global__ void iota_pos_kernel(int32_t* __restrict__ pos, int32_t pos0, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) pos[i] = pos0 + i;
}

__global__ void tap_hc_mean_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t out_stride, int n,
                                   int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[((size_t) r * hc + c) * n + i];
    out[(size_t) r * out_stride + i] = s / (float) hc;
}

__global__ void tap_copy_rows_kernel(const float* __restrict__ src, int64_t src_stride, float* __restrict__ out,
                                     int64_t out_stride, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    out[(size_t) r * out_stride + i] = src[(size_t) r * src_stride + i];
}

// ============================================================================
// Planar Q8 quantization + fused elementwise / conv / norm / rope kernels
// ============================================================================

__device__ __forceinline__ void quant_block(float v, int blk, int col, int K, int8_t* xq, float* xd) {
    const int lane = threadIdx.x & 31;
    const float amax = df2_wave_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int q = __float2int_rn(v * inv);
    xq[(size_t) col * K + blk * 32 + lane] = (int8_t) q;
    if (lane == 0) xd[(size_t) col * (K / 32) + blk] = d;
}

__global__ void quant_rows_kernel(const float* x, int K, int8_t* xq, float* xd) {
    poly_pdl_wait();
    poly_pdl_trigger();
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), col = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= K) return;
    quant_block(x[(size_t) col * K + blk * 32 + lane], blk, col, K, xq, xd);
}

__global__ void rms_quant_kernel(const float* h, const float* __restrict__ gamma, float* xn, int N, float eps,
                                 int8_t* xq, float* xd) {
    poly_pdl_wait();
    poly_pdl_trigger();
    const int col = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[8];
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = h[(size_t) col * N + i];
        ss += v * v;
    }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) N + eps);
    for (int blk = warp; blk * 32 < N; blk += 8) {
        const int i = blk * 32 + lane;
        const float v = h[(size_t) col * N + i] * scale * gamma[i];
        if (xn) xn[(size_t) col * N + i] = v;
        if (xq) quant_block(v, blk, col, N, xq, xd);
    }
}

__global__ void conv_quant_kernel(const float* x, const float* dyn, int dyn_stride, const float* __restrict__ base,
                                  int H, int group, float* xc, int8_t* xq, float* xd, int block_len = 0) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= H) return;
    const int c = blk * 32 + lane, groups = H / group;
    const int local_b = (block_len > 0) ? (b % block_len) : b;
    const float b0 = base[c];
    const float b1 = base[H + c];
    poly_pdl_wait();
    poly_pdl_trigger();
    float acc = 0.0f;
    {
        const float k0 = b0 + dyn[(size_t) b * dyn_stride + c / group];
        acc = fmaf(k0, x[(size_t) b * H + c], acc);
        if (local_b >= 1) {
            const float k1 = b1 + dyn[(size_t) b * dyn_stride + groups + c / group];
            acc = fmaf(k1, x[(size_t) (b - 1) * H + c], acc);
        }
    }
    if (xc) xc[(size_t) b * H + c] = acc;
    if (xq) quant_block(acc, blk, b, H, xq, xd);
}

#if defined(__HIP_PLATFORM_AMD__)
// On RDNA3/3.5 (40 CUs, 32 waves/CU max), 256 threads (8 waves/CTA -> 4 CTAs/CU) avoids the 1024-thread
// single-CTA occupancy cliff and prevents CU starvation when overlapping draft_slots with GDN commit_segs.
__global__ void __launch_bounds__(256) conv_rms_quant_kernel(const float* x, const float* dyn, int dyn_stride,
                                                             const float* __restrict__ base, float* h,
                                                             const float* __restrict__ gamma, float* xn, int H,
                                                             int group, float eps, int8_t* xq, float* xd,
                                                             int block_len = 0) {
    poly_pdl_wait();
    poly_pdl_trigger();
    const int b = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int local_b = (block_len > 0) ? (b % block_len) : b;
    const int groups = H / group, nb = H / 32;
    __shared__ float red[8];
    if (nb <= 96) {
        float v[12];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 12; ++j) {
            const int blk = warp + j * 8;
            v[j] = 0.0f;
            if (blk < nb) {
                const int c = blk * 32 + lane;
                float acc = 0.0f;
#pragma unroll
                for (int o = 0; o < 2; ++o) {
                    if (local_b - o < 0) continue;
                    const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
                    acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
                }
                v[j] = h[(size_t) b * H + c] + acc;
                h[(size_t) b * H + c] = v[j];
                ss += v[j] * v[j];
            }
        }
        ss = df2_wave_sum(ss);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += red[w];
        const float scale = rsqrtf(tot / (float) H + eps);
#pragma unroll
        for (int j = 0; j < 12; ++j) {
            const int blk = warp + j * 8;
            if (blk < nb) {
                const int c = blk * 32 + lane;
                const float y = v[j] * scale * gamma[c];
                if (xn) xn[(size_t) b * H + c] = y;
                if (xq) quant_block(y, blk, b, H, xq, xd);
            }
        }
    } else {
        float ss = 0.0f;
        for (int blk = warp; blk < nb; blk += 8) {
            const int c = blk * 32 + lane;
            float acc = 0.0f;
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                if (local_b - o < 0) continue;
                const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
                acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
            }
            const float val = h[(size_t) b * H + c] + acc;
            h[(size_t) b * H + c] = val;
            ss += val * val;
        }
        ss = df2_wave_sum(ss);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += red[w];
        const float scale = rsqrtf(tot / (float) H + eps);
        for (int blk = warp; blk < nb; blk += 8) {
            const int c = blk * 32 + lane;
            const float y = h[(size_t) b * H + c] * scale * gamma[c];
            if (xn) xn[(size_t) b * H + c] = y;
            if (xq) quant_block(y, blk, b, H, xq, xd);
        }
    }
}
#else
__global__ void __launch_bounds__(1024) conv_rms_quant_kernel(const float* x, const float* dyn, int dyn_stride,
                                                              const float* __restrict__ base, float* h,
                                                              const float* __restrict__ gamma, float* xn, int H,
                                                              int group, float eps, int8_t* xq, float* xd,
                                                              int block_len = 0) {
    poly_pdl_wait();
    poly_pdl_trigger();
    const int b = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int local_b = (block_len > 0) ? (b % block_len) : b;
    const int groups = H / group, nb = H / 32;
    __shared__ float red[32];
    if (nb <= 96) {
        float v[3];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int blk = warp + j * 32;
            v[j] = 0.0f;
            if (blk < nb) {
                const int c = blk * 32 + lane;
                float acc = 0.0f;
#pragma unroll
                for (int o = 0; o < 2; ++o) {
                    if (local_b - o < 0) continue;
                    const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
                    acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
                }
                v[j] = h[(size_t) b * H + c] + acc;
                h[(size_t) b * H + c] = v[j];
                ss += v[j] * v[j];
            }
        }
        ss = df2_wave_sum(ss);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        float tot = 0.0f;
        for (int w = 0; w < 32; ++w) tot += red[w];
        const float scale = rsqrtf(tot / (float) H + eps);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int blk = warp + j * 32;
            if (blk < nb) {
                const int c = blk * 32 + lane;
                const float y = v[j] * scale * gamma[c];
                if (xn) xn[(size_t) b * H + c] = y;
                if (xq) quant_block(y, blk, b, H, xq, xd);
            }
        }
    } else {
        float ss = 0.0f;
        for (int blk = warp; blk < nb; blk += 32) {
            const int c = blk * 32 + lane;
            float acc = 0.0f;
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                if (local_b - o < 0) continue;
                const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
                acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
            }
            const float val = h[(size_t) b * H + c] + acc;
            h[(size_t) b * H + c] = val;
            ss += val * val;
        }
        ss = df2_wave_sum(ss);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        float tot = 0.0f;
        for (int w = 0; w < 32; ++w) tot += red[w];
        const float scale = rsqrtf(tot / (float) H + eps);
        for (int blk = warp; blk < nb; blk += 32) {
            const int c = blk * 32 + lane;
            const float y = h[(size_t) b * H + c] * scale * gamma[c];
            if (xn) xn[(size_t) b * H + c] = y;
            if (xq) quant_block(y, blk, b, H, xq, xd);
        }
    }
}
#endif

__global__ void swiglu_quant_kernel(const float* gate, const float* up, int I, float* out, int8_t* xq, float* xd) {
    poly_pdl_wait();
    poly_pdl_trigger();
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= I) return;
    const size_t i = (size_t) b * I + blk * 32 + lane;
    const float g = gate[i];
    const float y = g / (1.0f + __expf(-g)) * up[i];
    if (out) out[i] = y;
    if (xq) quant_block(y, blk, b, I, xq, xd);
}

__global__ void rope_inv_kernel(double theta, double* __restrict__ inv) {
    const int i = threadIdx.x;   // 64 threads
    inv[i] = pow(theta, -(double) (2 * i) / (double) kHd);
}

__global__ void rope_table_inv_kernel(const int32_t* pos, int rows, const double* __restrict__ inv_tab, float* table) {
    const int r = blockIdx.x, i = threadIdx.x;   // 64 threads
    if (r >= rows) return;
    const double inv = inv_tab[i];
    poly_pdl_wait();
    poly_pdl_trigger();
    double ang = (double) pos[r] * inv;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);   // [-pi, pi]
    float s, c;
    sincosf((float) ang, &s, &c);
    table[(r * 2 + 0) * 64 + i] = c;
    table[(r * 2 + 1) * 64 + i] = s;
}

__global__ void norm_rope_qk_kernel(const float* q, const float* k, const float* __restrict__ gq,
                                    const float* __restrict__ gk, const float* table, float* qo, float* ko, int q_heads,
                                    int k_heads, float eps) {
    const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const bool isq = hh < q_heads;
    const int h = isq ? hh : hh - q_heads, heads = isq ? q_heads : k_heads;
    const float* in = isq ? q : k;
    const float gval = (isq ? gq : gk)[d];
    float* out = isq ? qo : ko;
    poly_pdl_wait();
    poly_pdl_trigger();
    __shared__ float red[4];
    __shared__ float y[kHd];
    const float x = in[((size_t) r * heads + h) * kHd + d];
    float ss = df2_wave_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) kHd + eps) * gval;
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    out[((size_t) r * heads + h) * kHd + d] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
}

static constexpr int kLegacyBatchSlots = 8;

struct Df2KvSlotsDesc {
    float* kring[kLegacyBatchSlots];
    float* vring[kLegacyBatchSlots];
    uint16_t* kring_b[kLegacyBatchSlots];
    uint16_t* vring_b[kLegacyBatchSlots];
    int64_t* tag[kLegacyBatchSlots];
};

struct Df2KvSlotsDescDev {
    float* kring[DFlash2Drafter::kMaxBatchSlots];
    float* vring[DFlash2Drafter::kMaxBatchSlots];
    uint16_t* kring_b[DFlash2Drafter::kMaxBatchSlots];
    uint16_t* vring_b[DFlash2Drafter::kMaxBatchSlots];
    int64_t* tag[DFlash2Drafter::kMaxBatchSlots];
};

template <bool KV_BF16>
__global__ void kv_ring_slots_indirect_kernel(const float* kin, const float* vin, const float* __restrict__ gk,
                                              const int32_t* pos, const float* table,
                                              const Df2KvSlotsDescDev* desc,
                                              const uint8_t* row_slot, int slots, int heads, float eps,
                                              const int32_t* epochs) {
    __shared__ float red[4];
    __shared__ float y[kHd];
    poly_pdl_wait();
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int si = (int) row_slot[r];
    if (si < DFlash2Drafter::kMaxBatchSlots) {
        const float gval = gk[d];
        const float x = kin[((size_t) r * heads + h) * kHd + d];
        float ss = df2_wave_sum(x * x);
        if ((d & 31) == 0) red[d >> 5] = ss;
        __syncthreads();
        const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) kHd + eps) * gval;
        y[d] = v;
        __syncthreads();
        const int i = d & 63;
        const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
        const int slot = (int) (pos[r] % slots);
        const size_t at = ((size_t) h * slots + slot) * kHd + d;
        const float kr = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
        const float vr = vin[((size_t) r * heads + h) * kHd + d];
        if constexpr (KV_BF16) {
#if POLY_DF2_TC_SM80
            desc->kring_b[si][at] = df2_f2bf16(kr);
            desc->vring_b[si][at] = df2_f2bf16(vr);
#elif defined(__HIP_PLATFORM_AMD__)
            desc->kring_b[si][at] = df2_f2fp16(kr);
            desc->vring_b[si][at] = df2_f2fp16(vr);
#else
            (void) kr; (void) vr;
#endif
        } else {
            desc->kring[si][at] = kr;
            desc->vring[si][at] = vr;
        }
        int64_t* tag = desc->tag[si];
        if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) epochs[si] << 32) | (int64_t) pos[r];
    }
    poly_pdl_trigger();
}

template <bool KV_BF16>
__global__ void kv_ring_slots_kernel(const float* kin, const float* vin, const float* __restrict__ gk,
                                     const int32_t* pos, const float* table, Df2KvSlotsDesc desc,
                                     const uint8_t* row_slot, int slots, int heads, float eps,
                                     const int32_t* epochs) {
    __shared__ float red[4];
    __shared__ float y[kHd];
    poly_pdl_wait();
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int si = (int) row_slot[r];
    if (si < kLegacyBatchSlots) {
        const float gval = gk[d];
        const float x = kin[((size_t) r * heads + h) * kHd + d];
        float ss = df2_wave_sum(x * x);
        if ((d & 31) == 0) red[d >> 5] = ss;
        __syncthreads();
        const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) kHd + eps) * gval;
        y[d] = v;
        __syncthreads();
        const int i = d & 63;
        const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
        const int slot = (int) (pos[r] % slots);
        const size_t at = ((size_t) h * slots + slot) * kHd + d;
        const float kr = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
        const float vr = vin[((size_t) r * heads + h) * kHd + d];
        if constexpr (KV_BF16) {
#if POLY_DF2_TC_SM80
            desc.kring_b[si][at] = df2_f2bf16(kr);
            desc.vring_b[si][at] = df2_f2bf16(vr);
#elif defined(__HIP_PLATFORM_AMD__)
            desc.kring_b[si][at] = df2_f2fp16(kr);
            desc.vring_b[si][at] = df2_f2fp16(vr);
#else
            (void) kr; (void) vr;
#endif
        } else {
            desc.kring[si][at] = kr;
            desc.vring[si][at] = vr;
        }
        int64_t* tag = desc.tag[si];
        if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) epochs[si] << 32) | (int64_t) pos[r];
    }
    poly_pdl_trigger();
}

__global__ void kv_ring_kernel(const float* kin, const float* vin, const float* __restrict__ gk, const int32_t* pos,
                               const float* table, float* kring, float* vring, int slots, int heads, float eps,
                               int64_t* tag, const int32_t* epoch_ptr) {
    poly_pdl_wait();
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float gval = gk[d];
    __shared__ float red[4];
    __shared__ float y[kHd];
    const float x = kin[((size_t) r * heads + h) * kHd + d];
    float ss = df2_wave_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) kHd + eps) * gval;
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * kHd + d;
    kring[at] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    vring[at] = vin[((size_t) r * heads + h) * kHd + d];
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
    poly_pdl_trigger();
}

__global__ void kv_ring_bf16_kernel(const float* kin, const float* vin, const float* __restrict__ gk, const int32_t* pos,
                                    const float* table, uint16_t* kring, uint16_t* vring, int slots, int heads,
                                    float eps, int64_t* tag, const int32_t* epoch_ptr) {
#if POLY_DF2_TC_SM80 || defined(__HIP_PLATFORM_AMD__)
    poly_pdl_wait();
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float gval = gk[d];
    __shared__ float red[4];
    __shared__ float y[kHd];
    const float x = kin[((size_t) r * heads + h) * kHd + d];
    float ss = df2_wave_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) kHd + eps) * gval;
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * kHd + d;
    const float kr = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
#if POLY_DF2_TC_SM80
    kring[at] = df2_f2bf16(kr);
    vring[at] = df2_f2bf16(vin[((size_t) r * heads + h) * kHd + d]);
#else
    kring[at] = df2_f2fp16(kr);
    vring[at] = df2_f2fp16(vin[((size_t) r * heads + h) * kHd + d]);
#endif
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
    poly_pdl_trigger();
#else
    (void) kin; (void) vin; (void) gk; (void) pos; (void) table;
    (void) kring; (void) vring; (void) slots; (void) heads; (void) eps; (void) tag; (void) epoch_ptr;
#endif
}

__global__ void save_spec_kv_bf16_kernel(const float* kblk, const float* vblk,
                                         uint16_t* sk, uint16_t* sv, int count) {
#if POLY_DF2_TC_SM80 || defined(__HIP_PLATFORM_AMD__)
    poly_pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
#if POLY_DF2_TC_SM80
        sk[i] = df2_f2bf16(kblk[i]);
        sv[i] = df2_f2bf16(vblk[i]);
#else
        sk[i] = df2_f2fp16(kblk[i]);
        sv[i] = df2_f2fp16(vblk[i]);
#endif
    }
    poly_pdl_trigger();
#else
    (void) kblk; (void) vblk; (void) sk; (void) sv; (void) count;
#endif
}

__global__ void save_spec_kv_f32_kernel(const float* kblk, const float* vblk,
                                        float* sk, float* sv, int count) {
    poly_pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        sk[i] = kblk[i];
        sv[i] = vblk[i];
    }
    poly_pdl_trigger();
}

// ============================================================================
// Generalized GQA Attention (supports 8:1, 4:1, etc. + is_causal + sliding window)
// Each CTA handles 32 queries = 8 block rows x 4 Q-heads (q_tiles = gqa / 4 per KV head).
// ============================================================================

constexpr int AS_F32 = 132;
constexpr int PS_F32 = 36;
constexpr int AS16 = 136;
constexpr int VS16 = 36;

// Portable FP32 fallback (pre-sm_80 CUDA & non-gfx11 HIP).
__global__ void __launch_bounds__(128) attn_part_f32_kernel(
    const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk,
    const int32_t* anchor_pos, int ring_slots, int window, int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal,
    float* part, const int64_t* tag, const int32_t* epoch_ptr,
    const float* spec_k = nullptr, const float* spec_v = nullptr, int n_spec = 0) {
    poly_pdl_wait();
    poly_pdl_trigger();
    __shared__ __align__(16) float Qs[32 * AS_F32];
    __shared__ __align__(16) float Ks[32 * AS_F32];
    __shared__ __align__(16) float Ps[32 * PS_F32];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int tile_idx = blockIdx.x, chunk = blockIdx.y, row_off = (int) blockIdx.z * 8, tid = threadIdx.x;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx % q_tiles;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;
    const int pq = (n_blk > 8) ? 64 : 32;

    const int s = *anchor_pos;
    const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
    const int nprev = s - lo;
    const int s_real = s - n_spec;
    const int nctx = (s_real > lo) ? (s_real - lo) : 0;
    const int nkeys = nprev + n_blk;
    const int k_begin = chunk * kAttnChunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * n_tiles + tile_idx) * (size_t) pq + (size_t) row_off * 4) * 130;
    if (k_begin >= nkeys) return;

    const float scale = rsqrtf((float) kHd);
    for (int i = tid; i < 32 * (kHd / 4); i += 128) {
        const int a = i / (kHd / 4), d4 = i % (kHd / 4);
        const int row = row_off + (a >> 2), g = qt * 4 + (a & 3);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row < n_blk && g < gqa) {
            v = *reinterpret_cast<const float4*>(q + ((size_t) row * n_heads + kvh * gqa + g) * kHd + d4 * 4);
            v.x *= scale;
            v.y *= scale;
            v.z *= scale;
            v.w *= scale;
        }
        *reinterpret_cast<float4*>(&Qs[a * AS_F32 + d4 * 4]) = v;
    }
    if (tid < 32) {
        m_s[tid] = -INFINITY;
        l_s[tid] = 0.0f;
    }
    float O[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;

    const int qg_pv = tid >> 4, dg_pv = tid & 15;
    const int k_end = min(k_begin + kAttnChunk, nkeys);
    auto fetch = [&](int k0, float4 (&reg)[8], const float* ring, const float* spec, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4), k = k0 + t;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k < nctx)
                v = *reinterpret_cast<const float4*>(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * kHd +
                                                     d4 * 4);
            else if (k < nprev)
                v = *reinterpret_cast<const float4*>(spec + ((size_t) (lo + k - s_real) * n_kv + kvh) * kHd + d4 * 4);
            else if (k < nkeys)
                v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nprev) * n_kv + kvh) * kHd + d4 * 4);
            reg[u] = v;
        }
    };
    auto put = [&](const float4 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4);
            *reinterpret_cast<float4*>(&Ks[t * AS_F32 + d4 * 4]) = reg[u];
        }
    };

    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, spec_k, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys)
                              ? 1
                              : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, spec_v, vblk);
        __syncthreads();
        if (tid < 64) {
            const int qg = tid >> 3, kg = tid & 7;
            float acc[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
#pragma unroll 4
            for (int d = 0; d < kHd; d += 4) {
                float4 qv[4], kv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) qv[i] = *reinterpret_cast<const float4*>(&Qs[(qg * 4 + i) * AS_F32 + d]);
#pragma unroll
                for (int j = 0; j < 4; ++j) kv[j] = *reinterpret_cast<const float4*>(&Ks[(kg * 4 + j) * AS_F32 + d]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] += qv[i].x * kv[j].x + qv[i].y * kv[j].y + qv[i].z * kv[j].z + qv[i].w * kv[j].w;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qi = qg * 4 + i, t = kg * 4 + j, k = k0 + t, row = row_off + (qi >> 2),
                              g = qt * 4 + (qi & 3);
                    bool ok = (row < n_blk) && (g < gqa) && (k < nkeys);
                    if (ok) {
                        if (k < nprev) {
                            ok = (window <= 0 || (lo + k) > (s + row - window)) && (kvalid[t] != 0);
                        } else if (is_causal) {
                            ok = (k - nprev) <= row;
                        }
                    }
                    Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;
                }
        }
        __syncthreads();
        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                v[u] = Sc[qi * 33 + sub * 8 + u];
                tmax = fmaxf(tmax, v[u]);
            }
            tmax = fmaxf(tmax, df2_xmov<1>(tmax));
            tmax = fmaxf(tmax, df2_xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = (v[u] == -INFINITY) ? 0.0f : __expf(v[u] - mn);
                Ps[(sub * 8 + u) * PS_F32 + qi] = p;
                psum += p;
            }
            psum += df2_xmov<1>(psum);
            psum += df2_xmov<2>(psum);
            if (sub == 0) {
                l_s[qi] = l_s[qi] * corr + psum;
                m_s[qi] = mn;
                corr_s[qi] = corr;
            }
        }
        __syncthreads();
        put(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, spec_k, kblk);
        __syncthreads();
        {
            const float4 c4 = *reinterpret_cast<const float4*>(&corr_s[qg_pv * 4]);
            const float cr[4] = {c4.x, c4.y, c4.z, c4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
#pragma unroll 4
            for (int t = 0; t < 32; ++t) {
                const float4 p4 = *reinterpret_cast<const float4*>(&Ps[t * PS_F32 + qg_pv * 4]);
                const float4 va = *reinterpret_cast<const float4*>(&Ks[t * AS_F32 + dg_pv * 8]);
                const float4 vb = *reinterpret_cast<const float4*>(&Ks[t * AS_F32 + dg_pv * 8 + 4]);
                const float pv[4] = {p4.x, p4.y, p4.z, p4.w};
                const float vv[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) O[i][j] = fmaf(pv[i], vv[j], O[i][j]);
            }
        }
    }
    __syncthreads();
    if (tid < 32) {
        pbase[tid * 130] = m_s[tid];
        pbase[tid * 130 + 1] = l_s[tid];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float* o = pbase + (size_t) (qg_pv * 4 + i) * 130 + 2 + dg_pv * 8;
        *reinterpret_cast<float2*>(o) = make_float2(O[i][0], O[i][1]);
        *reinterpret_cast<float2*>(o + 2) = make_float2(O[i][2], O[i][3]);
        *reinterpret_cast<float2*>(o + 4) = make_float2(O[i][4], O[i][5]);
        *reinterpret_cast<float2*>(o + 6) = make_float2(O[i][6], O[i][7]);
    }
}

#if defined(__HIP_PLATFORM_AMD__)
typedef _Float16 poly_df2_h16 __attribute__((ext_vector_type(16)));
typedef float poly_df2_f8 __attribute__((ext_vector_type(8)));
typedef int poly_df2_i4 __attribute__((ext_vector_type(4)));
typedef int poly_df2_i8 __attribute__((ext_vector_type(8)));
typedef uint32_t poly_df2_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t poly_df2_u32x2 __attribute__((ext_vector_type(2)));
#if POLY_DF2_WMMA_GFX11
static constexpr int kDf2WeightBufAux = hip_mall::kBypassGl2AndMall;
__device__ __forceinline__ hip_mall::rsrc_t df2_make_ro_rsrc(const void* base) {
    return hip_mall::make_rsrc(base);
}
__device__ __forceinline__ uint4 df2_buf_ld_u4(hip_mall::rsrc_t rsrc, uint32_t voff, uint32_t soff) {
    return hip_mall::ld_b128<kDf2WeightBufAux>(rsrc, voff, soff);
}
__device__ __forceinline__ __half df2_buf_ld_f16(hip_mall::rsrc_t rsrc, uint32_t voff, uint32_t soff) {
    return __ushort_as_half(hip_mall::ld_b16<kDf2WeightBufAux>(rsrc, voff, soff));
}
__device__ __forceinline__ uint2 df2_buf_ld_u2_cached(hip_mall::rsrc_t rsrc, uint32_t voff, uint32_t soff) {
    return hip_mall::ld_b64<hip_mall::kCached>(rsrc, voff, soff);
}
#endif
__device__ __forceinline__ uint32_t df2_hip_u4x4_to_s8x4(uint32_t q) {
    return (q & 0x07070707u) | ((~q & 0x08080808u) * 0x1Fu);
}
__device__ __forceinline__ poly_df2_f8 poly_df2_wmma_f16(poly_df2_h16 a, poly_df2_h16 b, poly_df2_f8 c) {
#if POLY_DF2_WMMA_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a;
    (void) b;
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ poly_df2_i8 poly_df2_wmma_i8(poly_df2_i4 a, poly_df2_i4 b, poly_df2_i8 c) {
#if POLY_DF2_WMMA_GFX11
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void) a;
    (void) b;
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ poly_df2_h16 poly_df2_ld_h16(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    struct {
        uint4 x, y;
    } t{a, b};
    return __builtin_bit_cast(poly_df2_h16, t);
}

constexpr int AS_H = 136;
constexpr int VS_H = 40;
constexpr int PS_H = 40;

template <bool KV_FP16>
__global__ void __launch_bounds__(128) attn_part_wmma_gfx11_kernel(
    const float* __restrict__ q, const void* __restrict__ kring, const void* __restrict__ vring,
    const float* __restrict__ kblk, const float* __restrict__ vblk, const int32_t* __restrict__ anchor_pos,
    int ring_slots, int window, int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal,
    float* __restrict__ part, const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr,
    const void* __restrict__ spec_k = nullptr, const void* __restrict__ spec_v = nullptr, int n_spec = 0,
    int chunk_tokens = kAttnChunk) {
#if POLY_DF2_WMMA_GFX11
    __shared__ __align__(16) _Float16 Qs[32 * AS_H];
    __shared__ __align__(16) union {
        _Float16 Ks[32 * AS_H];
        _Float16 Vt[kHd * VS_H];
    } KV;
    __shared__ __align__(16) _Float16 Ps[32 * PS_H];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int tile_idx = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx % q_tiles;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;

    const int s = *anchor_pos;
    const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
    const int nprev = s - lo;
    const int s_real = s - n_spec;
    const int nctx = (s_real > lo) ? (s_real - lo) : 0;
    const int nkeys = nprev + n_blk;
    const int k_begin = chunk * chunk_tokens;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * n_tiles + tile_idx) * 32) * 130;
    if (k_begin >= nkeys) return;

    const float scale = rsqrtf((float) kHd);
    for (int i = tid; i < 32 * (kHd / 4); i += 128) {
        const int a = i / (kHd / 4), d4 = i % (kHd / 4);
        const int row = a >> 2, g = qt * 4 + (a & 3);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row < n_blk && g < gqa)
            v = *reinterpret_cast<const float4*>(q + ((size_t) row * n_heads + kvh * gqa + g) * kHd + d4 * 4);
        _Float16 h4[4] = {(_Float16) (v.x * scale), (_Float16) (v.y * scale), (_Float16) (v.z * scale),
                          (_Float16) (v.w * scale)};
        *reinterpret_cast<uint2*>(&Qs[a * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
    }
    if (tid < 32) {
        m_s[tid] = -INFINITY;
        l_s[tid] = 0.0f;
    }

    const int q_tile = (wave >> 1) * 16;
    const int k_tile = (wave & 1) * 16;
    const int d_base = (wave & 1) * 64;
    poly_df2_f8 O[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) O[dt] = poly_df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_end = min(k_begin + chunk_tokens, nkeys);
    const int t0_tid = tid >> 5;
    const int d4_tid = tid & 31;
    const uint32_t d4_bytes = static_cast<uint32_t>(d4_tid) * 8u;
    const size_t kvh_off_b = (size_t) kvh * (size_t) ring_slots * (size_t) kHd * 2u;
    const bool ring_buf_ok = KV_FP16 && (ring_slots >= 32) &&
                             ((size_t) ring_slots * (size_t) kHd * 2u <= 0xFFFF0000ull);
    const auto rsrc_k = df2_make_ro_rsrc(static_cast<const uint8_t*>(kring) + (ring_buf_ok ? kvh_off_b : 0u));
    const auto rsrc_v = df2_make_ro_rsrc(static_cast<const uint8_t*>(vring) + (ring_buf_ok ? kvh_off_b : 0u));
    // Scalar ring cursor: 1 modulo per CTA instead of 16 vector v_rcp_f32 modulos per K-step.
    int r_cur = (ring_slots > 0) ? ((lo + k_begin) % ring_slots) : 0;

    auto fetch = [&](int k0, int r_base, uint2 (&reg)[8], const auto& rsrc_ring, const void* ring_v,
                     const void* spec_v_p, const float* blk) {
        if constexpr (KV_FP16) {
            if (ring_buf_ok && k0 + 32 <= nctx) {
                if (r_base + 32 <= ring_slots) {
                    // Contiguous pure-ring fast path: 8 coalesced cached raw_buffer_load_b64 in 1 s_clause (stays hot in MALL!).
                    const uint32_t soff = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(r_base)) * 256u;
                    const uint32_t v0 = static_cast<uint32_t>(t0_tid) * 256u + d4_bytes;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        reg[u] = df2_buf_ld_u2_cached(rsrc_ring, v0 + static_cast<uint32_t>(u * 1024), soff);
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        int sl = r_base + t0_tid + u * 4;
                        if (sl >= ring_slots) sl -= ring_slots;
                        reg[u] = df2_buf_ld_u2_cached(rsrc_ring, static_cast<uint32_t>(sl) * 256u + d4_bytes, 0u);
                    }
                }
                return;
            }
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int t = t0_tid + u * 4, k = k0 + t;
            uint2 v = make_uint2(0u, 0u);
            if (k < nctx) {
                int sl = 0;
                if (ring_slots >= 32) {
                    sl = r_base + t;
                    if (sl >= ring_slots) sl -= ring_slots;
                } else if (ring_slots > 0) {
                    sl = (lo + k) % ring_slots;
                }
                if constexpr (KV_FP16) {
                    if (ring_buf_ok) {
                        v = df2_buf_ld_u2_cached(rsrc_ring, static_cast<uint32_t>(sl) * 256u + d4_bytes, 0u);
                    } else {
                        const size_t off = ((size_t) kvh * (size_t) ring_slots + (size_t) sl) * kHd + d4_tid * 4;
                        v = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(ring_v) + off);
                    }
                } else {
                    const size_t off = ((size_t) kvh * ring_slots + sl) * kHd + d4_tid * 4;
                    const float4 fv = *reinterpret_cast<const float4*>(static_cast<const float*>(ring_v) + off);
                    _Float16 h4[4] = {(_Float16) fv.x, (_Float16) fv.y, (_Float16) fv.z, (_Float16) fv.w};
                    v = *reinterpret_cast<const uint2*>(h4);
                }
            } else if (k < nprev) {
                const size_t soff = ((size_t) (lo + k - s_real) * n_kv + kvh) * kHd + d4_tid * 4;
                if constexpr (KV_FP16) {
                    v = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(spec_v_p) + soff);
                } else {
                    const float4 fv = *reinterpret_cast<const float4*>(static_cast<const float*>(spec_v_p) + soff);
                    _Float16 h4[4] = {(_Float16) fv.x, (_Float16) fv.y, (_Float16) fv.z, (_Float16) fv.w};
                    v = *reinterpret_cast<const uint2*>(h4);
                }
            } else if (k < nkeys) {
                const float4 fv = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nprev) * n_kv + kvh) * kHd + d4_tid * 4);
                _Float16 h4[4] = {(_Float16) fv.x, (_Float16) fv.y, (_Float16) fv.z, (_Float16) fv.w};
                v = *reinterpret_cast<const uint2*>(h4);
            }
            reg[u] = v;
        }
    };

    uint2 kreg[8], vreg[8];
    fetch(k_begin, r_cur, kreg, rsrc_k, kring, spec_k, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int t = t0_tid + u * 4;
            *reinterpret_cast<uint2*>(&KV.Ks[t * AS_H + d4_tid * 4]) = kreg[u];
        }
        if (tid < 32) {
            const int k = k0 + tid;
            int sl = 0;
            if (ring_slots >= 32) {
                sl = r_cur + tid;
                if (sl >= ring_slots) sl -= ring_slots;
            } else if (ring_slots > 0) {
                sl = (lo + k) % ring_slots;
            }
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys)
                              ? 1
                              : (tag[sl] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, r_cur, vreg, rsrc_v, vring, spec_v, vblk);
        __syncthreads();

        poly_df2_f8 sc_acc = poly_df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int d = 0; d < kHd; d += 16) {
            const poly_df2_h16 qa = poly_df2_ld_h16(&Qs[(q_tile + l16) * AS_H + d]);
            const poly_df2_h16 kb = poly_df2_ld_h16(&KV.Ks[(k_tile + l16) * AS_H + d]);
            sc_acc = poly_df2_wmma_f16(qa, kb, sc_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = q_tile + 2 * i + hi;
            const int t = k_tile + l16;
            const int k = k0 + t;
            const int row = qi >> 2;
            const int g = qt * 4 + (qi & 3);
            bool ok = (row < n_blk) && (g < gqa) && (k < nkeys);
            if (ok) {
                if (k < nprev) ok = (window <= 0 || (lo + k) > (s + row - window)) && (kvalid[t] != 0);
                else if (is_causal) ok = (k - nprev) <= row;
            }
            Sc[qi * 33 + t] = ok ? sc_acc[i] : -INFINITY;
        }
        __syncthreads();

        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                v[u] = Sc[qi * 33 + sub * 8 + u];
                tmax = fmaxf(tmax, v[u]);
            }
            tmax = fmaxf(tmax, df2_xmov<1>(tmax));
            tmax = fmaxf(tmax, df2_xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            _Float16 ph[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = (v[u] == -INFINITY) ? 0.0f : __expf(v[u] - mn);
                ph[u] = (_Float16) p;
                psum += p;
            }
            *reinterpret_cast<uint4*>(&Ps[qi * PS_H + sub * 8]) = *reinterpret_cast<const uint4*>(ph);
            psum += df2_xmov<1>(psum);
            psum += df2_xmov<2>(psum);
            if (sub == 0) {
                l_s[qi] = l_s[qi] * corr + psum;
                m_s[qi] = mn;
                corr_s[qi] = corr;
            }
        }
        __syncthreads();

#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int t = t0_tid + u * 4;
            const uint2 v = vreg[u];
            KV.Vt[(d4_tid * 4 + 0) * VS_H + t] = __builtin_bit_cast(_Float16, (uint16_t) (v.x & 0xFFFFu));
            KV.Vt[(d4_tid * 4 + 1) * VS_H + t] = __builtin_bit_cast(_Float16, (uint16_t) (v.x >> 16));
            KV.Vt[(d4_tid * 4 + 2) * VS_H + t] = __builtin_bit_cast(_Float16, (uint16_t) (v.y & 0xFFFFu));
            KV.Vt[(d4_tid * 4 + 3) * VS_H + t] = __builtin_bit_cast(_Float16, (uint16_t) (v.y >> 16));
        }
        if (ring_slots >= 32) {
            r_cur += 32;
            if (r_cur >= ring_slots) r_cur -= ring_slots;
        } else if (ring_slots > 0) {
            r_cur = (lo + k0 + 32) % ring_slots;
        }
        if (k0 + 32 < k_end) fetch(k0 + 32, r_cur, kreg, rsrc_k, kring, spec_k, kblk);
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float cr = corr_s[q_tile + 2 * i + hi];
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) O[dt][i] *= cr;
        }
        const poly_df2_h16 pa0 = poly_df2_ld_h16(&Ps[(q_tile + l16) * PS_H + 0]);
        const poly_df2_h16 pa1 = poly_df2_ld_h16(&Ps[(q_tile + l16) * PS_H + 16]);
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const poly_df2_h16 vb0 = poly_df2_ld_h16(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 0]);
            const poly_df2_h16 vb1 = poly_df2_ld_h16(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 16]);
            O[dt] = poly_df2_wmma_f16(pa0, vb0, O[dt]);
            O[dt] = poly_df2_wmma_f16(pa1, vb1, O[dt]);
        }
    }
    __syncthreads();
    if (tid < 32) {
        pbase[tid * 130] = m_s[tid];
        pbase[tid * 130 + 1] = l_s[tid];
    }
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int col = d_base + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = q_tile + 2 * i + hi;
            pbase[(size_t) qi * 130 + 2 + col] = O[dt][i];
        }
    }
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) ring_slots; (void) window; (void) n_heads; (void) n_kv; (void) q_tiles; (void) n_blk;
    (void) is_causal; (void) part; (void) tag; (void) epoch_ptr; (void) spec_k; (void) spec_v; (void) n_spec;
    (void) chunk_tokens;
    __builtin_trap();
#endif
}

struct Df2AttnSlotsDesc {
    const void* kring[8];
    const void* vring[8];
    const int64_t* tag[8];
};

template <bool KV_FP16>
__global__ void __launch_bounds__(128) attn_part_wmma_gfx11_batch_kernel(
    const float* __restrict__ q_all, Df2AttnSlotsDesc desc, const float* __restrict__ kblk_all,
    const float* __restrict__ vblk_all, const int32_t* __restrict__ anchor_pos_all, int ring_slots, int window,
    int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal, int chunk_tokens, float* __restrict__ part_all,
    size_t part_stride, const int32_t* __restrict__ epoch_all) {
#if POLY_DF2_WMMA_GFX11
    __shared__ __align__(16) _Float16 Qs[32 * AS_H];
    __shared__ __align__(16) union {
        _Float16 Ks[32 * AS_H];
        _Float16 Vt[kHd * VS_H];
    } KV;
    __shared__ __align__(16) _Float16 Ps[32 * PS_H];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int tile_idx = blockIdx.x, chunk = blockIdx.y, item = blockIdx.z, tid = threadIdx.x;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx % q_tiles;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;

    const float* q = q_all + (size_t) item * (size_t) n_blk * (size_t) n_heads * kHd;
    const float* kblk = kblk_all + (size_t) item * (size_t) n_blk * (size_t) n_kv * kHd;
    const float* vblk = vblk_all + (size_t) item * (size_t) n_blk * (size_t) n_kv * kHd;
    const void* kring = desc.kring[item];
    const void* vring = desc.vring[item];
    const int64_t* tag = desc.tag[item];

    const int s = anchor_pos_all[item];
    const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
    const int nprev = s - lo;
    const int nkeys = nprev + n_blk;
    const int k_begin = chunk * chunk_tokens;
    const int64_t ep = tag != nullptr ? ((int64_t) epoch_all[item] << 32) : 0;
    float* const pbase = part_all + (size_t) item * part_stride + (((size_t) chunk * n_tiles + tile_idx) * 32) * 130;
    if (k_begin >= nkeys) return;

    const float scale = rsqrtf((float) kHd);
    for (int i = tid; i < 32 * (kHd / 4); i += 128) {
        const int a = i / (kHd / 4), d4 = i % (kHd / 4);
        const int row = a >> 2, g = qt * 4 + (a & 3);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row < n_blk && g < gqa)
            v = *reinterpret_cast<const float4*>(q + ((size_t) row * n_heads + kvh * gqa + g) * kHd + d4 * 4);
        _Float16 h4[4] = {(_Float16) (v.x * scale), (_Float16) (v.y * scale), (_Float16) (v.z * scale),
                          (_Float16) (v.w * scale)};
        *reinterpret_cast<uint2*>(&Qs[a * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
    }
    if (tid < 32) {
        m_s[tid] = -INFINITY;
        l_s[tid] = 0.0f;
    }

    const int q_tile = (wave >> 1) * 16;
    const int k_tile = (wave & 1) * 16;
    const int d_base = (wave & 1) * 64;
    poly_df2_f8 O[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) O[dt] = poly_df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_end = min(k_begin + chunk_tokens, nkeys);
    const size_t kvh_off_b = (size_t) kvh * (size_t) ring_slots * (size_t) kHd * 2u;
    const bool ring_buf_ok = KV_FP16 && (ring_slots >= 32) &&
                             ((size_t) ring_slots * (size_t) kHd * 2u <= 0xFFFF0000ull);
    const auto rsrc_k = df2_make_ro_rsrc(static_cast<const uint8_t*>(kring) + (ring_buf_ok ? kvh_off_b : 0u));
    const auto rsrc_v = df2_make_ro_rsrc(static_cast<const uint8_t*>(vring) + (ring_buf_ok ? kvh_off_b : 0u));
    uint32_t ring_voff_base[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4);
        ring_voff_base[u] = static_cast<uint32_t>(t * kHd + d4 * 4) * 2u;
    }

    auto fetch = [&](int k0, int r_off, uint2 (&reg)[8], const void* ring_v, const auto& rsrc_ring, const float* blk) {
        if constexpr (KV_FP16) {
            if (ring_buf_ok && k0 + 32 <= nprev && r_off + 32 <= ring_slots) {
                // Pure-ring contiguous fast path: 0 v_rcp, wave-uniform soff + cached s_clause (4x q_tile reuse in GL2/MALL)!
                const uint32_t soff = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(r_off)) *
                                      static_cast<uint32_t>(kHd * 2);
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    reg[u] = df2_buf_ld_u2_cached(rsrc_ring, ring_voff_base[u], soff);
                }
                return;
            }
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4), k = k0 + t;
            uint2 v = make_uint2(0u, 0u);
            if (k < nprev) {
                int r_idx;
                if (ring_slots >= 32) {
                    r_idx = r_off + t;
                    if (r_idx >= ring_slots) r_idx -= ring_slots;
                } else {
                    r_idx = (lo + k) % ring_slots;
                }
                const size_t off = ((size_t) kvh * (size_t) ring_slots + (size_t) r_idx) * kHd + d4 * 4;
                if constexpr (KV_FP16) {
                    v = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(ring_v) + off);
                } else {
                    const float4 fv = *reinterpret_cast<const float4*>(static_cast<const float*>(ring_v) + off);
                    _Float16 h4[4] = {(_Float16) fv.x, (_Float16) fv.y, (_Float16) fv.z, (_Float16) fv.w};
                    v = *reinterpret_cast<const uint2*>(h4);
                }
            } else if (k < nkeys) {
                const float4 fv = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nprev) * n_kv + kvh) * kHd + d4 * 4);
                _Float16 h4[4] = {(_Float16) fv.x, (_Float16) fv.y, (_Float16) fv.z, (_Float16) fv.w};
                v = *reinterpret_cast<const uint2*>(h4);
            }
            reg[u] = v;
        }
    };

    int r_cur = (ring_slots > 0) ? ((lo + k_begin) % ring_slots) : 0;
    uint2 kreg[8], vreg[8];
    fetch(k_begin, r_cur, kreg, kring, rsrc_k, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        int r_nxt = 0;
        if (ring_slots >= 32) {
            r_nxt = r_cur + 32;
            if (r_nxt >= ring_slots) r_nxt -= ring_slots;
        } else if (ring_slots > 0) {
            r_nxt = (lo + k0 + 32) % ring_slots;
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4);
            *reinterpret_cast<uint2*>(&KV.Ks[t * AS_H + d4 * 4]) = kreg[u];
        }
        if (tid < 32) {
            const int k = k0 + tid;
            int r_t = 0;
            if (ring_slots >= 32) {
                r_t = r_cur + tid;
                if (r_t >= ring_slots) r_t -= ring_slots;
            } else if (ring_slots > 0) {
                r_t = (lo + k) % ring_slots;
            }
            kvalid[tid] = (tag == nullptr || k >= nprev || k >= nkeys)
                              ? 1
                              : (tag[r_t] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, r_cur, vreg, vring, rsrc_v, vblk);
        __syncthreads();

        poly_df2_f8 sc_acc = poly_df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int d = 0; d < kHd; d += 16) {
            const poly_df2_h16 qa = poly_df2_ld_h16(&Qs[(q_tile + l16) * AS_H + d]);
            const poly_df2_h16 kb = poly_df2_ld_h16(&KV.Ks[(k_tile + l16) * AS_H + d]);
            sc_acc = poly_df2_wmma_f16(qa, kb, sc_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = q_tile + 2 * i + hi;
            const int t = k_tile + l16;
            const int k = k0 + t;
            const int row = qi >> 2;
            const int g = qt * 4 + (qi & 3);
            bool ok = (row < n_blk) && (g < gqa) && (k < nkeys);
            if (ok) {
                if (k < nprev) ok = (window <= 0 || (lo + k) > (s + row - window)) && (kvalid[t] != 0);
                else if (is_causal) ok = (k - nprev) <= row;
            }
            Sc[qi * 33 + t] = ok ? sc_acc[i] : -INFINITY;
        }
        __syncthreads();

        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                v[u] = Sc[qi * 33 + sub * 8 + u];
                tmax = fmaxf(tmax, v[u]);
            }
            tmax = fmaxf(tmax, df2_xmov<1>(tmax));
            tmax = fmaxf(tmax, df2_xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            _Float16 ph[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = (v[u] == -INFINITY) ? 0.0f : __expf(v[u] - mn);
                ph[u] = (_Float16) p;
                psum += p;
            }
            *reinterpret_cast<uint4*>(&Ps[qi * PS_H + sub * 8]) = *reinterpret_cast<const uint4*>(ph);
            psum += df2_xmov<1>(psum);
            psum += df2_xmov<2>(psum);
            if (sub == 0) {
                l_s[qi] = l_s[qi] * corr + psum;
                m_s[qi] = mn;
                corr_s[qi] = corr;
            }
        }
        __syncthreads();

#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4);
            const uint2 v = vreg[u];
            KV.Vt[(d4 * 4 + 0) * VS_H + t] = __builtin_bit_cast(_Float16, (uint16_t) (v.x & 0xFFFFu));
            KV.Vt[(d4 * 4 + 1) * VS_H + t] = __builtin_bit_cast(_Float16, (uint16_t) (v.x >> 16));
            KV.Vt[(d4 * 4 + 2) * VS_H + t] = __builtin_bit_cast(_Float16, (uint16_t) (v.y & 0xFFFFu));
            KV.Vt[(d4 * 4 + 3) * VS_H + t] = __builtin_bit_cast(_Float16, (uint16_t) (v.y >> 16));
        }
        if (k0 + 32 < k_end) fetch(k0 + 32, r_nxt, kreg, kring, rsrc_k, kblk);
        r_cur = r_nxt;
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float cr = corr_s[q_tile + 2 * i + hi];
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) O[dt][i] *= cr;
        }
        const poly_df2_h16 pa0 = poly_df2_ld_h16(&Ps[(q_tile + l16) * PS_H + 0]);
        const poly_df2_h16 pa1 = poly_df2_ld_h16(&Ps[(q_tile + l16) * PS_H + 16]);
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const poly_df2_h16 vb0 = poly_df2_ld_h16(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 0]);
            const poly_df2_h16 vb1 = poly_df2_ld_h16(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 16]);
            O[dt] = poly_df2_wmma_f16(pa0, vb0, O[dt]);
            O[dt] = poly_df2_wmma_f16(pa1, vb1, O[dt]);
        }
    }
    __syncthreads();
    if (tid < 32) {
        pbase[tid * 130] = m_s[tid];
        pbase[tid * 130 + 1] = l_s[tid];
    }
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int col = d_base + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = q_tile + 2 * i + hi;
            pbase[(size_t) qi * 130 + 2 + col] = O[dt][i];
        }
    }
#else
    (void) q_all; (void) desc; (void) kblk_all; (void) vblk_all; (void) anchor_pos_all;
    (void) ring_slots; (void) window; (void) n_heads; (void) n_kv; (void) q_tiles; (void) n_blk;
    (void) is_causal; (void) chunk_tokens; (void) part_all; (void) part_stride; (void) epoch_all;
    __builtin_trap();
#endif
}

// Fast 0-ULP Q16 specialization for KV_FP16 && n_blk <= 4 (<= 16 active queries per q_tile):
// - Halves Qs/Ps/Sc LDS (18.2 KiB -> 3 CTAs/CU) and halves part_all write/read traffic (16*130 vs 32*130)
// - Keeps 128 threads for coalesced 8-word KV s_clause fetch and splits PV across all 4 waves (O[2] = 16 VGPRs, -45 VGPRs!)
// - Preserves exact 2-wave sequential QK^T and 64-thread softmax reduction order (0-ULP bit-exact to Q32!).
__global__ void __launch_bounds__(128, 3) attn_part_wmma_gfx11_batch_q16_kernel(
    const float* __restrict__ q_all, Df2AttnSlotsDesc desc, const float* __restrict__ kblk_all,
    const float* __restrict__ vblk_all, const int32_t* __restrict__ anchor_pos_all, int ring_slots, int window,
    int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal, int chunk_tokens, float* __restrict__ part_all,
    size_t part_stride, const int32_t* __restrict__ epoch_all) {
#if POLY_DF2_WMMA_GFX11
    __shared__ __align__(16) _Float16 Qs[16 * AS_H];
    __shared__ __align__(16) union {
        _Float16 Ks[32 * AS_H];
        _Float16 Vt[kHd * VS_H];
    } KV;
    __shared__ __align__(16) _Float16 Ps[16 * PS_H];
    __shared__ float Sc[16 * 33];
    __shared__ float m_s[16], l_s[16], corr_s[16];
    __shared__ unsigned char kvalid[32];

    const int tile_idx = blockIdx.x, chunk = blockIdx.y, item = blockIdx.z, tid = threadIdx.x;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx % q_tiles;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;

    const float* q = q_all + (size_t) item * (size_t) n_blk * (size_t) n_heads * kHd;
    const float* kblk = kblk_all + (size_t) item * (size_t) n_blk * (size_t) n_kv * kHd;
    const float* vblk = vblk_all + (size_t) item * (size_t) n_blk * (size_t) n_kv * kHd;
    const void* kring = desc.kring[item];
    const void* vring = desc.vring[item];
    const int64_t* tag = desc.tag[item];

    const int s = anchor_pos_all[item];
    const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
    const int nprev = s - lo;
    const int nkeys = nprev + n_blk;
    const int k_begin = chunk * chunk_tokens;
    const int64_t ep = tag != nullptr ? ((int64_t) epoch_all[item] << 32) : 0;
    float* const pbase = part_all + (size_t) item * part_stride + (((size_t) chunk * n_tiles + tile_idx) * 16) * 130;
    if (k_begin >= nkeys) return;

    const float scale = rsqrtf((float) kHd);
    for (int i = tid; i < 16 * (kHd / 4); i += 128) {
        const int a = i / (kHd / 4), d4 = i % (kHd / 4);
        const int row = a >> 2, g = qt * 4 + (a & 3);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row < n_blk && g < gqa)
            v = *reinterpret_cast<const float4*>(q + ((size_t) row * n_heads + kvh * gqa + g) * kHd + d4 * 4);
        _Float16 h4[4] = {(_Float16) (v.x * scale), (_Float16) (v.y * scale), (_Float16) (v.z * scale),
                          (_Float16) (v.w * scale)};
        *reinterpret_cast<uint2*>(&Qs[a * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
    }
    if (tid < 16) {
        m_s[tid] = -INFINITY;
        l_s[tid] = 0.0f;
    }

    const int k_tile = (wave & 1) * 16;
    const int d_base = wave * 32;  // 4 waves x 32 = 128
    poly_df2_f8 O[2];
    O[0] = poly_df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    O[1] = poly_df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_end = min(k_begin + chunk_tokens, nkeys);
    const size_t kvh_off_b = (size_t) kvh * (size_t) ring_slots * (size_t) kHd * 2u;
    const bool ring_buf_ok = (ring_slots >= 32) && ((size_t) ring_slots * (size_t) kHd * 2u <= 0xFFFF0000ull);
    const auto rsrc_k = df2_make_ro_rsrc(static_cast<const uint8_t*>(kring) + (ring_buf_ok ? kvh_off_b : 0u));
    const auto rsrc_v = df2_make_ro_rsrc(static_cast<const uint8_t*>(vring) + (ring_buf_ok ? kvh_off_b : 0u));
    const uint32_t voff0 = static_cast<uint32_t>(wave * kHd + lane * 4) * 2u;

    auto fetch = [&](int k0, int r_off, uint2 (&reg)[8], const void* ring_v, const auto& rsrc_ring, const float* blk) {
        if (ring_buf_ok && k0 + 32 <= nprev && r_off + 32 <= ring_slots) {
            const uint32_t soff = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(r_off)) *
                                  static_cast<uint32_t>(kHd * 2);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                reg[u] = df2_buf_ld_u2_cached(rsrc_ring, voff0 + static_cast<uint32_t>(u * 1024), soff);
            }
            return;
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int t = wave + u * 4, d4 = lane, k = k0 + t;
            uint2 v = make_uint2(0u, 0u);
            if (k < nprev) {
                int r_idx;
                if (ring_slots >= 32) {
                    r_idx = r_off + t;
                    if (r_idx >= ring_slots) r_idx -= ring_slots;
                } else {
                    r_idx = (lo + k) % ring_slots;
                }
                const size_t off = ((size_t) kvh * (size_t) ring_slots + (size_t) r_idx) * kHd + d4 * 4;
                v = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(ring_v) + off);
            } else if (k < nkeys) {
                const float4 fv =
                    *reinterpret_cast<const float4*>(blk + ((size_t) (k - nprev) * n_kv + kvh) * kHd + d4 * 4);
                _Float16 h4[4] = {(_Float16) fv.x, (_Float16) fv.y, (_Float16) fv.z, (_Float16) fv.w};
                v = *reinterpret_cast<const uint2*>(h4);
            }
            reg[u] = v;
        }
    };

    int r_cur = (ring_slots > 0) ? ((lo + k_begin) % ring_slots) : 0;
    uint2 kreg[8], vreg[8];
    fetch(k_begin, r_cur, kreg, kring, rsrc_k, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        int r_nxt = 0;
        if (ring_slots >= 32) {
            r_nxt = r_cur + 32;
            if (r_nxt >= ring_slots) r_nxt -= ring_slots;
        } else if (ring_slots > 0) {
            r_nxt = (lo + k0 + 32) % ring_slots;
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int t = wave + u * 4;
            *reinterpret_cast<uint2*>(&KV.Ks[t * AS_H + lane * 4]) = kreg[u];
        }
        if (tid < 32) {
            const int k = k0 + tid;
            int r_t = 0;
            if (ring_slots >= 32) {
                r_t = r_cur + tid;
                if (r_t >= ring_slots) r_t -= ring_slots;
            } else if (ring_slots > 0) {
                r_t = (lo + k) % ring_slots;
            }
            kvalid[tid] = (tag == nullptr || k >= nprev || k >= nkeys)
                              ? 1
                              : (tag[r_t] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, r_cur, vreg, vring, rsrc_v, vblk);
        __syncthreads();

        if (wave < 2) {
            poly_df2_f8 sc_acc = poly_df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int d = 0; d < kHd; d += 16) {
                const poly_df2_h16 qa = poly_df2_ld_h16(&Qs[l16 * AS_H + d]);
                const poly_df2_h16 kb = poly_df2_ld_h16(&KV.Ks[(k_tile + l16) * AS_H + d]);
                sc_acc = poly_df2_wmma_f16(qa, kb, sc_acc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int qi = 2 * i + hi;
                const int t = k_tile + l16;
                const int k = k0 + t;
                const int row = qi >> 2;
                const int g = qt * 4 + (qi & 3);
                bool ok = (row < n_blk) && (g < gqa) && (k < nkeys);
                if (ok) {
                    if (k < nprev) ok = (window <= 0 || (lo + k) > (s + row - window)) && (kvalid[t] != 0);
                    else if (is_causal) ok = (k - nprev) <= row;
                }
                Sc[qi * 33 + t] = ok ? sc_acc[i] : -INFINITY;
            }
        }
        __syncthreads();

        if (tid < 64) {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                v[u] = Sc[qi * 33 + sub * 8 + u];
                tmax = fmaxf(tmax, v[u]);
            }
            tmax = fmaxf(tmax, df2_xmov<1>(tmax));
            tmax = fmaxf(tmax, df2_xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            _Float16 ph[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = (v[u] == -INFINITY) ? 0.0f : __expf(v[u] - mn);
                ph[u] = (_Float16) p;
                psum += p;
            }
            *reinterpret_cast<uint4*>(&Ps[qi * PS_H + sub * 8]) = *reinterpret_cast<const uint4*>(ph);
            psum += df2_xmov<1>(psum);
            psum += df2_xmov<2>(psum);
            if (sub == 0) {
                l_s[qi] = l_s[qi] * corr + psum;
                m_s[qi] = mn;
                corr_s[qi] = corr;
            }
        }
        __syncthreads();

#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int t = wave + u * 4;
            const uint2 v = vreg[u];
            KV.Vt[(lane * 4 + 0) * VS_H + t] = __builtin_bit_cast(_Float16, (uint16_t) (v.x & 0xFFFFu));
            KV.Vt[(lane * 4 + 1) * VS_H + t] = __builtin_bit_cast(_Float16, (uint16_t) (v.x >> 16));
            KV.Vt[(lane * 4 + 2) * VS_H + t] = __builtin_bit_cast(_Float16, (uint16_t) (v.y & 0xFFFFu));
            KV.Vt[(lane * 4 + 3) * VS_H + t] = __builtin_bit_cast(_Float16, (uint16_t) (v.y >> 16));
        }
        if (k0 + 32 < k_end) fetch(k0 + 32, r_nxt, kreg, kring, rsrc_k, kblk);
        r_cur = r_nxt;
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float cr = corr_s[2 * i + hi];
            O[0][i] *= cr;
            O[1][i] *= cr;
        }
        const poly_df2_h16 pa0 = poly_df2_ld_h16(&Ps[l16 * PS_H + 0]);
        const poly_df2_h16 pa1 = poly_df2_ld_h16(&Ps[l16 * PS_H + 16]);
#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            const poly_df2_h16 vb0 = poly_df2_ld_h16(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 0]);
            const poly_df2_h16 vb1 = poly_df2_ld_h16(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 16]);
            O[dt] = poly_df2_wmma_f16(pa0, vb0, O[dt]);
            O[dt] = poly_df2_wmma_f16(pa1, vb1, O[dt]);
        }
    }
    __syncthreads();
    if (tid < 16) {
        pbase[tid * 130] = m_s[tid];
        pbase[tid * 130 + 1] = l_s[tid];
    }
#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        const int col = d_base + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = 2 * i + hi;
            pbase[(size_t) qi * 130 + 2 + col] = O[dt][i];
        }
    }
#else
    (void) q_all; (void) desc; (void) kblk_all; (void) vblk_all; (void) anchor_pos_all;
    (void) ring_slots; (void) window; (void) n_heads; (void) n_kv; (void) q_tiles; (void) n_blk;
    (void) is_causal; (void) chunk_tokens; (void) part_all; (void) part_stride; (void) epoch_all;
    __builtin_trap();
#endif
}
#endif

// sm_80+ BF16 Tensor Core DFlash2 Attention (Ampere / Ada RTX 4090 D / Blackwell RTX 5090).
template <bool KV_BF16>
__global__ void __launch_bounds__(128) attn_part_tc_kernel(
    const float* q, const void* kring, const void* vring, const float* kblk, const float* vblk,
    const int32_t* anchor_pos, int ring_slots, int window, int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal,
    float* part, const int64_t* tag, const int32_t* epoch_ptr,
    const uint16_t* spec_k = nullptr, const uint16_t* spec_v = nullptr, int n_spec = 0,
    int chunk_tokens = kAttnChunk) {
#if POLY_DF2_TC_SM80
    poly_pdl_wait();
    poly_pdl_trigger();
    __shared__ __align__(16) uint16_t Qs[32 * AS16];
    __shared__ __align__(16) union {
        uint16_t K[32 * AS16];
        uint16_t VT[kHd * VS16];
    } kv_s;
    __shared__ __align__(16) uint16_t Ps16[32 * VS16];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int tile_idx = blockIdx.x, chunk = blockIdx.y, row_off = (int) blockIdx.z * 8, tid = threadIdx.x;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx % q_tiles;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;
    const int pq = (n_blk > 8) ? 64 : 32;

    const int warp = tid >> 5, lane = tid & 31;
    const int wq = warp >> 1;
    const int wk = warp & 1;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int s = *anchor_pos;
    const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
    const int nprev = s - lo;
    const int s_real = s - n_spec;
    const int nctx = (s_real > lo) ? (s_real - lo) : 0;
    const int nkeys = nprev + n_blk;
    const int k_begin = chunk * chunk_tokens;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * n_tiles + tile_idx) * (size_t) pq + (size_t) row_off * 4) * 130;
    if (k_begin >= nkeys) return;

    const float scale = rsqrtf((float) kHd);
    for (int i = tid; i < 32 * (kHd / 4); i += 128) {
        const int a = i / (kHd / 4), d4 = i % (kHd / 4);
        const int row = row_off + (a >> 2), gq = qt * 4 + (a & 3);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row < n_blk && gq < gqa)
            v = *reinterpret_cast<const float4*>(q + ((size_t) row * n_heads + kvh * gqa + gq) * kHd + d4 * 4);
        const uint32_t p0 = df2_f2bf16x2(v.x * scale, v.y * scale);
        const uint32_t p1 = df2_f2bf16x2(v.z * scale, v.w * scale);
        *reinterpret_cast<uint2*>(&Qs[a * AS16 + d4 * 4]) = make_uint2(p0, p1);
    }
    if (tid < 32) {
        m_s[tid] = -INFINITY;
        l_s[tid] = 0.0f;
    }

    float O[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) O[nd][0] = O[nd][1] = O[nd][2] = O[nd][3] = 0.0f;

    const int k_end = min(k_begin + chunk_tokens, nkeys);
    auto fetch = [&](int k0, uint2 (&reg)[8], const void* ring_v, const uint16_t* spec_p, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4), k = k0 + t;
            uint2 v = make_uint2(0u, 0u);
            if (k < nctx) {
                const size_t off = ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * kHd + d4 * 4;
                if constexpr (KV_BF16) {
                    v = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(ring_v) + off);
                } else {
                    const float4 fv = *reinterpret_cast<const float4*>(static_cast<const float*>(ring_v) + off);
                    v = make_uint2(df2_f2bf16x2(fv.x, fv.y), df2_f2bf16x2(fv.z, fv.w));
                }
            } else if (k < nprev) {
                const size_t soff = ((size_t) (lo + k - s_real) * n_kv + kvh) * kHd + d4 * 4;
                v = *reinterpret_cast<const uint2*>(spec_p + soff);
            } else if (k < nkeys) {
                const float4 fv = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nprev) * n_kv + kvh) * kHd + d4 * 4);
                v = make_uint2(df2_f2bf16x2(fv.x, fv.y), df2_f2bf16x2(fv.z, fv.w));
            }
            reg[u] = v;
        }
    };
    auto put_k = [&](const uint2 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4);
            *reinterpret_cast<uint2*>(&kv_s.K[t * AS16 + d4 * 4]) = reg[u];
        }
    };
    auto put_vt = [&](const uint2 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4);
            const int d0 = d4 * 4;
            const uint32_t p0 = reg[u].x;
            const uint32_t p1 = reg[u].y;
            kv_s.VT[(d0 + 0) * VS16 + t] = (uint16_t) (p0 & 0xffffu);
            kv_s.VT[(d0 + 1) * VS16 + t] = (uint16_t) (p0 >> 16);
            kv_s.VT[(d0 + 2) * VS16 + t] = (uint16_t) (p1 & 0xffffu);
            kv_s.VT[(d0 + 3) * VS16 + t] = (uint16_t) (p1 >> 16);
        }
    };

    uint2 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, spec_k, kblk);

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put_k(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys)
                              ? 1
                              : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, spec_v, vblk);
        __syncthreads();

        float sc0[4] = {0.f, 0.f, 0.f, 0.f};
        float sc1[4] = {0.f, 0.f, 0.f, 0.f};
        const int q0 = wq * 16;
        const int kb0 = wk * 16;
#pragma unroll
        for (int d = 0; d < kHd; d += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 8 + 2 * tig]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 8 + 2 * tig]);
            df2_mma_bf16_m16n8k16(sc0, a0, a1, a2, a3, b0, b1);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 2 * tig]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 8 + 2 * tig]);
            df2_mma_bf16_m16n8k16(sc1, a0, a1, a2, a3, b2, b3);
        }
        auto store_sc = [&](int qi, int t, float val) {
            const int k = k0 + t, row = row_off + (qi >> 2), gq = qt * 4 + (qi & 3);
            bool ok = (row < n_blk) && (gq < gqa) && (k < nkeys);
            if (ok) {
                if (k < nprev) ok = (window <= 0 || (lo + k) > (s + row - window)) && (kvalid[t] != 0);
                else if (is_causal) ok = (k - nprev) <= row;
            }
            Sc[qi * 33 + t] = ok ? val : -INFINITY;
        };
        store_sc(q0 + g, kb0 + 2 * tig, sc0[0]);
        store_sc(q0 + g, kb0 + 2 * tig + 1, sc0[1]);
        store_sc(q0 + g + 8, kb0 + 2 * tig, sc0[2]);
        store_sc(q0 + g + 8, kb0 + 2 * tig + 1, sc0[3]);
        store_sc(q0 + g, kb0 + 8 + 2 * tig, sc1[0]);
        store_sc(q0 + g, kb0 + 8 + 2 * tig + 1, sc1[1]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig, sc1[2]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig + 1, sc1[3]);
        __syncthreads();

        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                v[u] = Sc[qi * 33 + sub * 8 + u];
                tmax = fmaxf(tmax, v[u]);
            }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            float pf[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = (v[u] == -INFINITY) ? 0.0f : __expf(v[u] - mn);
                pf[u] = p;
                psum += p;
            }
            uint32_t* pdst = reinterpret_cast<uint32_t*>(&Ps16[qi * VS16 + sub * 8]);
            pdst[0] = df2_f2bf16x2(pf[0], pf[1]);
            pdst[1] = df2_f2bf16x2(pf[2], pf[3]);
            pdst[2] = df2_f2bf16x2(pf[4], pf[5]);
            pdst[3] = df2_f2bf16x2(pf[6], pf[7]);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) {
                l_s[qi] = l_s[qi] * corr + psum;
                m_s[qi] = mn;
                corr_s[qi] = corr;
            }
        }
        __syncthreads();

        put_vt(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, spec_k, kblk);
        __syncthreads();

        const float cr0 = corr_s[q0 + g];
        const float cr1 = corr_s[q0 + g + 8];
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            O[nd][0] *= cr0;
            O[nd][1] *= cr0;
            O[nd][2] *= cr1;
            O[nd][3] *= cr1;
        }
        const int d_base = wk * 64;
#pragma unroll
        for (int t = 0; t < 32; t += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 8 + 2 * tig]);
#pragma unroll
            for (int nd = 0; nd < 8; ++nd) {
                const int d_row = d_base + nd * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 8 + 2 * tig]);
                df2_mma_bf16_m16n8k16(O[nd], a0, a1, a2, a3, b0, b1);
            }
        }
    }

    __syncthreads();
    if (tid < 32) {
        pbase[tid * 130] = m_s[tid];
        pbase[tid * 130 + 1] = l_s[tid];
    }
    const int q0 = wq * 16;
    const int d_base = wk * 64;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        const int d_off = 2 + d_base + nd * 8 + 2 * tig;
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g) * 130 + d_off) = make_float2(O[nd][0], O[nd][1]);
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g + 8) * 130 + d_off) = make_float2(O[nd][2], O[nd][3]);
    }
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) ring_slots; (void) window; (void) n_heads; (void) n_kv; (void) q_tiles; (void) n_blk;
    (void) is_causal; (void) part; (void) tag; (void) epoch_ptr;
    (void) spec_k; (void) spec_v; (void) n_spec; (void) chunk_tokens;
#endif
}

struct Df2AttnSlotsDescDev {
    const void* kring[DFlash2Drafter::kMaxBatchSlots];
    const void* vring[DFlash2Drafter::kMaxBatchSlots];
    const int64_t* tag[DFlash2Drafter::kMaxBatchSlots];
};

struct Df2LayerDescPair {
    Df2KvSlotsDescDev kv;
    Df2AttnSlotsDescDev attn;
};

static int compute_cuda_batch_attn_chunks(int n_items, int n_tiles, int max_keys, int sm_count,
                                          int& chunk_tokens_out, int gz = 1) noexcept {
    const int target_ctas = std::max(96, sm_count > 0 ? 2 * sm_count : 128);
    const int denom = std::max(1, n_tiles * std::max(1, n_items) * std::max(1, gz));
    int n_chunks = std::clamp((target_ctas + denom - 1) / denom, 1, kMaxAttnChunks);
    int chunk_tokens = ((max_keys + n_chunks - 1) / n_chunks + 31) & ~31;
    if (chunk_tokens < 64) chunk_tokens = 64;
    n_chunks = std::min(kMaxAttnChunks, std::max(1, (max_keys + chunk_tokens - 1) / chunk_tokens));
    if (n_chunks * chunk_tokens < max_keys) {
        chunk_tokens = ((max_keys + n_chunks - 1) / n_chunks + 31) & ~31;
    }
    chunk_tokens_out = chunk_tokens;
    return n_chunks;
}

// sm_80+ single-launch batched BF16 Tensor Core DFlash2 attention across n_items independent KV rings
// (reads per-item ring pointers from device memory `desc` so CUDA Graphs stay slot-independent).
template <bool KV_BF16>
__global__ void __launch_bounds__(128) attn_part_tc_batch_kernel(
    const float* q_all, const Df2AttnSlotsDescDev* desc,
    const float* kblk_all, const float* vblk_all,
    const int32_t* anchor_pos_all, int ring_slots, int window,
    int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal, int chunk_tokens,
    float* part_all, size_t part_stride, const int32_t* epoch_all) {
#if POLY_DF2_TC_SM80
    poly_pdl_wait();
    poly_pdl_trigger();
    __shared__ __align__(16) uint16_t Qs[32 * AS16];
    __shared__ __align__(16) union {
        uint16_t K[32 * AS16];
        uint16_t VT[kHd * VS16];
    } kv_s;
    __shared__ __align__(16) uint16_t Ps16[32 * VS16];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int tile_idx = (int) blockIdx.x, chunk = (int) blockIdx.y;
    const int gz = (n_blk > 8) ? 2 : 1;
    const int pq = (n_blk > 8) ? 64 : 32;
    const int item = (int) blockIdx.z / gz;
    const int row_off = ((int) blockIdx.z % gz) * 8;
    const int tid = (int) threadIdx.x;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx % q_tiles;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;

    const int warp = tid >> 5, lane = tid & 31;
    const int wq = warp >> 1;
    const int wk = warp & 1;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const float* q = q_all + (size_t) item * (size_t) n_blk * (size_t) n_heads * kHd;
    const float* kblk = kblk_all + (size_t) item * (size_t) n_blk * (size_t) n_kv * kHd;
    const float* vblk = vblk_all + (size_t) item * (size_t) n_blk * (size_t) n_kv * kHd;
    const void* kring = desc->kring[item];
    const void* vring = desc->vring[item];
    const int64_t* tag = desc->tag[item];

    const int s = anchor_pos_all[item];
    const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
    const int nprev = s - lo;
    const int nkeys = nprev + n_blk;
    const int k_begin = chunk * chunk_tokens;
    const int64_t ep = tag != nullptr ? ((int64_t) epoch_all[item] << 32) : 0;
    float* const pbase =
        part_all + (size_t) item * part_stride +
        (((size_t) chunk * n_tiles + tile_idx) * (size_t) pq + (size_t) row_off * 4) * 130;
    if (k_begin >= nkeys) return;

    const float scale = rsqrtf((float) kHd);
    for (int i = tid; i < 32 * (kHd / 4); i += 128) {
        const int a = i / (kHd / 4), d4 = i % (kHd / 4);
        const int row = row_off + (a >> 2), gq = qt * 4 + (a & 3);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row < n_blk && gq < gqa)
            v = *reinterpret_cast<const float4*>(q + ((size_t) row * n_heads + kvh * gqa + gq) * kHd + d4 * 4);
        const uint32_t p0 = df2_f2bf16x2(v.x * scale, v.y * scale);
        const uint32_t p1 = df2_f2bf16x2(v.z * scale, v.w * scale);
        *reinterpret_cast<uint2*>(&Qs[a * AS16 + d4 * 4]) = make_uint2(p0, p1);
    }
    if (tid < 32) {
        m_s[tid] = -INFINITY;
        l_s[tid] = 0.0f;
    }

    float O[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) O[nd][0] = O[nd][1] = O[nd][2] = O[nd][3] = 0.0f;

    const int k_end = min(k_begin + chunk_tokens, nkeys);
    auto fetch = [&](int k0, uint2 (&reg)[8], const void* ring_v, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4), k = k0 + t;
            uint2 v = make_uint2(0u, 0u);
            if (k < nprev) {
                const size_t off = ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * kHd + d4 * 4;
                if constexpr (KV_BF16) {
                    v = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(ring_v) + off);
                } else {
                    const float4 fv = *reinterpret_cast<const float4*>(static_cast<const float*>(ring_v) + off);
                    v = make_uint2(df2_f2bf16x2(fv.x, fv.y), df2_f2bf16x2(fv.z, fv.w));
                }
            } else if (k < nkeys) {
                const float4 fv = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nprev) * n_kv + kvh) * kHd + d4 * 4);
                v = make_uint2(df2_f2bf16x2(fv.x, fv.y), df2_f2bf16x2(fv.z, fv.w));
            }
            reg[u] = v;
        }
    };
    auto put_k = [&](const uint2 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4);
            *reinterpret_cast<uint2*>(&kv_s.K[t * AS16 + d4 * 4]) = reg[u];
        }
    };
    auto put_vt = [&](const uint2 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4);
            const int d0 = d4 * 4;
            const uint32_t p0 = reg[u].x;
            const uint32_t p1 = reg[u].y;
            kv_s.VT[(d0 + 0) * VS16 + t] = (uint16_t) (p0 & 0xffffu);
            kv_s.VT[(d0 + 1) * VS16 + t] = (uint16_t) (p0 >> 16);
            kv_s.VT[(d0 + 2) * VS16 + t] = (uint16_t) (p1 & 0xffffu);
            kv_s.VT[(d0 + 3) * VS16 + t] = (uint16_t) (p1 >> 16);
        }
    };

    uint2 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put_k(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nprev || k >= nkeys)
                              ? 1
                              : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, vblk);
        __syncthreads();

        float sc0[4] = {0.f, 0.f, 0.f, 0.f};
        float sc1[4] = {0.f, 0.f, 0.f, 0.f};
        const int q0 = wq * 16;
        const int kb0 = wk * 16;
#pragma unroll
        for (int d = 0; d < kHd; d += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 8 + 2 * tig]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 8 + 2 * tig]);
            df2_mma_bf16_m16n8k16(sc0, a0, a1, a2, a3, b0, b1);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 2 * tig]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 8 + 2 * tig]);
            df2_mma_bf16_m16n8k16(sc1, a0, a1, a2, a3, b2, b3);
        }
        auto store_sc = [&](int qi, int t, float val) {
            const int k = k0 + t, row = row_off + (qi >> 2), gq = qt * 4 + (qi & 3);
            bool ok = (row < n_blk) && (gq < gqa) && (k < nkeys);
            if (ok) {
                if (k < nprev) ok = (window <= 0 || (lo + k) > (s + row - window)) && (kvalid[t] != 0);
                else if (is_causal) ok = (k - nprev) <= row;
            }
            Sc[qi * 33 + t] = ok ? val : -INFINITY;
        };
        store_sc(q0 + g, kb0 + 2 * tig, sc0[0]);
        store_sc(q0 + g, kb0 + 2 * tig + 1, sc0[1]);
        store_sc(q0 + g + 8, kb0 + 2 * tig, sc0[2]);
        store_sc(q0 + g + 8, kb0 + 2 * tig + 1, sc0[3]);
        store_sc(q0 + g, kb0 + 8 + 2 * tig, sc1[0]);
        store_sc(q0 + g, kb0 + 8 + 2 * tig + 1, sc1[1]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig, sc1[2]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig + 1, sc1[3]);
        __syncthreads();

        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                v[u] = Sc[qi * 33 + sub * 8 + u];
                tmax = fmaxf(tmax, v[u]);
            }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            float pf[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = (v[u] == -INFINITY) ? 0.0f : __expf(v[u] - mn);
                pf[u] = p;
                psum += p;
            }
            uint32_t* pdst = reinterpret_cast<uint32_t*>(&Ps16[qi * VS16 + sub * 8]);
            pdst[0] = df2_f2bf16x2(pf[0], pf[1]);
            pdst[1] = df2_f2bf16x2(pf[2], pf[3]);
            pdst[2] = df2_f2bf16x2(pf[4], pf[5]);
            pdst[3] = df2_f2bf16x2(pf[6], pf[7]);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) {
                l_s[qi] = l_s[qi] * corr + psum;
                m_s[qi] = mn;
                corr_s[qi] = corr;
            }
        }
        __syncthreads();

        put_vt(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
        __syncthreads();

        const float cr0 = corr_s[q0 + g];
        const float cr1 = corr_s[q0 + g + 8];
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            O[nd][0] *= cr0;
            O[nd][1] *= cr0;
            O[nd][2] *= cr1;
            O[nd][3] *= cr1;
        }
        const int d_base = wk * 64;
#pragma unroll
        for (int t = 0; t < 32; t += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 8 + 2 * tig]);
#pragma unroll
            for (int nd = 0; nd < 8; ++nd) {
                const int d_row = d_base + nd * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 8 + 2 * tig]);
                df2_mma_bf16_m16n8k16(O[nd], a0, a1, a2, a3, b0, b1);
            }
        }
    }

    __syncthreads();
    if (tid < 32) {
        pbase[tid * 130] = m_s[tid];
        pbase[tid * 130 + 1] = l_s[tid];
    }
    const int q0 = wq * 16;
    const int d_base = wk * 64;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        const int d_off = 2 + d_base + nd * 8 + 2 * tig;
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g) * 130 + d_off) = make_float2(O[nd][0], O[nd][1]);
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g + 8) * 130 + d_off) = make_float2(O[nd][2], O[nd][3]);
    }
#else
    (void) q_all; (void) desc; (void) kblk_all; (void) vblk_all; (void) anchor_pos_all;
    (void) ring_slots; (void) window; (void) n_heads; (void) n_kv; (void) q_tiles; (void) n_blk;
    (void) is_causal; (void) chunk_tokens; (void) part_all; (void) part_stride; (void) epoch_all;
#endif
}

__global__ void attn_merge_kernel(const float* part, const int32_t* anchor_pos, int window, int n_heads, int n_kv,
                                  int q_tiles, int n_blk, float* ao_out, int8_t* xq, float* xd,
                                  int chunk_tokens = kAttnChunk, int max_chunks = kMaxAttnChunks) {
    poly_pdl_wait();
    poly_pdl_trigger();
    const int a = blockIdx.x;
    const int pq = (n_blk > 8) ? 64 : 32;
    const int tile_idx = a / pq, qi = a % pq, d = threadIdx.x;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx % q_tiles;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;
    const int row = qi >> 2, g = qt * 4 + (qi & 3);
    if (row >= n_blk || g >= gqa) return;

    const int s = *anchor_pos;
    const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
    const int nkeys = (s - lo) + n_blk;
    int active_chunks = (nkeys + chunk_tokens - 1) / chunk_tokens;
    if (active_chunks < 1) active_chunks = 1;
    if (active_chunks > max_chunks) active_chunks = max_chunks;

    float M = -INFINITY;
    for (int c = 0; c < active_chunks; ++c)
        M = fmaxf(M, part[(((size_t) c * n_tiles + tile_idx) * (size_t) pq + qi) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < active_chunks; ++c) {
        const float* p = part + (((size_t) c * n_tiles + tile_idx) * (size_t) pq + qi) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const float val = L > 0.0f ? o / L : 0.0f;
    const int qh = kvh * gqa + g;
    if (ao_out != nullptr) ao_out[((size_t) row * n_heads + qh) * kHd + d] = val;
    if (xq != nullptr) quant_block(val, qh * (kHd / 32) + (d >> 5), row, n_heads * kHd, xq, xd);
}

template <int Q_STRIDE = 0>
__global__ void attn_merge_batch_kernel(const float* part_all, size_t part_stride, const int32_t* anchor_pos_all,
                                        int window, int n_heads, int n_kv, int q_tiles, int n_blk, int chunk_tokens,
                                        int max_chunks, float* ao_all, int8_t* xq_all, float* xd_all) {
    poly_pdl_wait();
    poly_pdl_trigger();
    const int a = blockIdx.x, item = blockIdx.z;
    const int pq = (Q_STRIDE > 0) ? Q_STRIDE : ((n_blk > 8) ? 64 : 32);
    const int tile_idx = (Q_STRIDE == 16) ? (a >> 4) : ((Q_STRIDE == 32) ? (a >> 5) : (a / pq));
    const int qi = (Q_STRIDE == 16 || Q_STRIDE == 32) ? (a & (Q_STRIDE - 1)) : (a % pq), d = threadIdx.x;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx % q_tiles;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;
    const int row = qi >> 2, g = qt * 4 + (qi & 3);
    if (row >= n_blk || g >= gqa) return;

    const float* part = part_all + (size_t) item * part_stride;
    const int s = anchor_pos_all[item];
    const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
    const int nkeys = (s - lo) + n_blk;
    int active_chunks = (nkeys + chunk_tokens - 1) / chunk_tokens;
    if (active_chunks < 1) active_chunks = 1;
    if (active_chunks > max_chunks) active_chunks = max_chunks;

    float M = -INFINITY;
    for (int c = 0; c < active_chunks; ++c)
        M = fmaxf(M, part[(((size_t) c * n_tiles + tile_idx) * (size_t) pq + qi) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < active_chunks; ++c) {
        const float* p = part + (((size_t) c * n_tiles + tile_idx) * (size_t) pq + qi) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const float val = L > 0.0f ? o / L : 0.0f;
    const int qh = kvh * gqa + g;
    const size_t hq = (size_t) n_heads * (size_t) kHd;
    if (ao_all != nullptr) {
        float* ao_out = ao_all + (size_t) item * (size_t) n_blk * hq;
        ao_out[((size_t) row * n_heads + qh) * kHd + d] = val;
    }
    if (xq_all != nullptr) {
        int8_t* xq = xq_all + (size_t) item * (size_t) n_blk * hq;
        float* xd = xd_all + (size_t) item * (size_t) n_blk * (hq / 32u);
        quant_block(val, qh * (kHd / 32) + (d >> 5), row, (int) hq, xq, xd);
    }
}

// ============================================================================
// Tiled Q8_0, Q4_0, and Native BF16 Multi-Column GEMMs (1..3 fused matrices)
// ============================================================================

struct Df2Seg {
    const void* q;
    const __half* d;
    float* y;
    int n_out;
    int row0;
};
struct Df2Segs {
    Df2Seg s[3];
    int n;
    int total_rows;
};

__device__ __forceinline__ Df2Seg df2_pick(const Df2Segs& segs, int row_g) {
    Df2Seg sg = segs.s[0];
    if (segs.n > 1 && row_g >= segs.s[1].row0) sg = segs.s[1];
    if (segs.n > 2 && row_g >= segs.s[2].row0) sg = segs.s[2];
    return sg;
}

template <int R>
__device__ __forceinline__ void df2_reduce_store_cols(float (&acc)[R][8], int lane, int ncols, const Df2Seg& sg,
                                                      int row_base) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c >= ncols) break;
        float vr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vr[r] = acc[r][c];
        const float sum = df2_tsum<R>(vr, lane);
        const int r_out = df2_tsum_token<R>(lane);
        if (lane == df2_tsum_lane<R>(r_out)) sg.y[(size_t) c * sg.n_out + row_base + r_out] = sum;
    }
}

template <int WARPS, int R, int UNR>
__global__ void __launch_bounds__(WARPS * 32) gemm8_rows_kernel(Df2Segs segs, const int8_t* xq, const float* xd,
                                                                int n_in, int ncols) {
    constexpr int SUBS = 8 / R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
    if (row_g >= segs.total_rows) return;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const int4* wq = reinterpret_cast<const int4*>(static_cast<const int8_t*>(sg.q) + (size_t) row0 * n_in) + lane +
                     sub * R * 32;
    const __half* wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            w[r] = wq[(size_t) st * 256 + r * 32];
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if (st == 0) {
            poly_pdl_wait();
            poly_pdl_trigger();
        }
        float xs[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs[c], (float) isum, acc[r][c]);
            }
        }
    }
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
}

template <int WARPS, int R, int UNR>
__global__ void __launch_bounds__(WARPS * 32) gemm4_rows_kernel(Df2Segs segs, const int8_t* xq, const float* xd,
                                                                int n_in, int ncols) {
    constexpr int SUBS = 8 / R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
    if (row_g >= segs.total_rows) return;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const uint2* wq = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(sg.q) + (size_t) row0 * (n_in / 2)) +
                      lane + sub * R * 32;
    const __half* wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 raw = wq[(size_t) st * 256 + r * 32];
            w[r] = make_int4((int) (raw.x & 0x0F0F0F0Fu), (int) ((raw.x >> 4) & 0x0F0F0F0Fu),
                             (int) (raw.y & 0x0F0F0F0Fu), (int) ((raw.y >> 4) & 0x0F0F0F0Fu));
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if (st == 0) {
            poly_pdl_wait();
            poly_pdl_trigger();
        }
        float xs[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
            int xsum = STRATA_DP4A(0x01010101, x.x, 0);
            xsum = STRATA_DP4A(0x01010101, x.y, xsum);
            xsum = STRATA_DP4A(0x01010101, x.z, xsum);
            xsum = STRATA_DP4A(0x01010101, x.w, xsum);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs[c], (float) (isum - 8 * xsum), acc[r][c]);
            }
        }
    }
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
}

// sm_80+ INT8 Tensor Core GEMM for ncols <= 8 (optional via STRATA_POLY_DF2_GEMM_TC=1).
template <bool Q4>
__global__ void __launch_bounds__(128) gemm_tc_kernel(Df2Segs segs, const int8_t* xq, const float* xd, int n_in,
                                                      int ncols) {
#if POLY_DF2_TC_SM80
    __shared__ alignas(16) int8_t s_xq[8][512];
    __shared__ float s_xd[8][16];
    __shared__ float s_out[4][16][8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int t0 = 2 * tig, t1 = t0 + 1;

    const int row_g = blockIdx.x * 16;
    if (row_g >= segs.total_rows) return;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5, steps = nb >> 4;

    const uint8_t* base_q0 = static_cast<const uint8_t*>(sg.q) + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * (Q4 ? (n_in >> 1) : n_in);
    const __half* base_d0 = sg.d + (size_t) row0 * nb;
    const __half* base_d1 = base_d0 + (size_t) 8 * nb;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_in_i4 = n_in >> 4;
    const int4* xq4 = reinterpret_cast<const int4*>(xq);

    poly_pdl_wait();
    poly_pdl_trigger();

    for (int st = 0; st < steps; ++st) {
        const int tot_i4 = ncols * 32;
        for (int i = tid; i < tot_i4; i += 128) {
            const int c = i >> 5, k4 = i & 31;
            *reinterpret_cast<int4*>(&s_xq[c][k4 * 16]) = xq4[(size_t) c * n_in_i4 + st * 32 + k4];
        }
        if (tid < ncols * 16) {
            const int c = tid >> 4, bi = tid & 15;
            s_xd[c][bi] = xd[(size_t) c * nb + st * 16 + bi];
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int bi = warp + s * 4;
            uint32_t a0, a1, a2, a3;
            if constexpr (Q4) {
                const uint4 r0 = df2_ldg(reinterpret_cast<const uint4*>(base_q0 + (size_t) st * 2048 + g * 256 + bi * 16));
                const uint4 r1 = df2_ldg(reinterpret_cast<const uint4*>(base_q1 + (size_t) st * 2048 + g * 256 + bi * 16));
                const uint32_t w0_lo = (tig < 2) ? r0.x : r0.y;
                const uint32_t w0_hi = (tig < 2) ? r0.z : r0.w;
                const uint32_t w1_lo = (tig < 2) ? r1.x : r1.y;
                const uint32_t w1_hi = (tig < 2) ? r1.z : r1.w;
                const int sh = (tig & 1) ? 4 : 0;
                a0 = df2_u4x4_to_s8x4((w0_lo >> sh) & 0x0F0F0F0Fu);
                a2 = df2_u4x4_to_s8x4((w0_hi >> sh) & 0x0F0F0F0Fu);
                a1 = df2_u4x4_to_s8x4((w1_lo >> sh) & 0x0F0F0F0Fu);
                a3 = df2_u4x4_to_s8x4((w1_hi >> sh) & 0x0F0F0F0Fu);
            } else {
                const uint8_t* p0 = base_q0 + (size_t) st * 4096 + g * 512 + bi * 32;
                const uint8_t* p1 = base_q1 + (size_t) st * 4096 + g * 512 + bi * 32;
                a0 = df2_ldg(reinterpret_cast<const uint32_t*>(p0 + tig * 4));
                a2 = df2_ldg(reinterpret_cast<const uint32_t*>(p0 + 16 + tig * 4));
                a1 = df2_ldg(reinterpret_cast<const uint32_t*>(p1 + tig * 4));
                a3 = df2_ldg(reinterpret_cast<const uint32_t*>(p1 + 16 + tig * 4));
            }
            const float dw0 = __half2float(df2_ldg(base_d0 + (size_t) st * 128 + g * 16 + bi));
            const float dw1 = __half2float(df2_ldg(base_d1 + (size_t) st * 128 + g * 16 + bi));
            const uint32_t b0 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + tig * 4]) : 0u;
            const uint32_t b1 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + 16 + tig * 4]) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            df2_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            if (t0 < ncols) {
                const float dx0 = s_xd[t0][bi];
                acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            }
            if (t1 < ncols) {
                const float dx1 = s_xd[t1][bi];
                acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
            }
        }
        __syncthreads();
    }

    s_out[warp][g][t0] = acc[0];
    s_out[warp][g][t1] = acc[1];
    s_out[warp][8 + g][t0] = acc[2];
    s_out[warp][8 + g][t1] = acc[3];
    __syncthreads();

    const int r = tid >> 3, c = tid & 7;
    if (c < ncols) {
        sg.y[(size_t) c * sg.n_out + row0 + r] =
            (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
#endif
}

// sm_80+ batched INT8 Tensor Core GEMM for prefill context updates (up to 64 cols/CTA).
template <bool Q4>
__global__ void __launch_bounds__(128) gemm_batch_tc_kernel(Df2Segs segs, const int8_t* xq, const float* xd, int n_in,
                                                            int ncols) {
#if POLY_DF2_TC_SM80
    __shared__ alignas(16) int8_t s_xq[64][128];
    __shared__ float s_xd[64][4];
    __shared__ float s_out[4][16][8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int t0 = 2 * tig, t1 = t0 + 1;

    const int row_g = blockIdx.x * 16;
    const int c_base = blockIdx.y * 64;
    const int nc = min(64, ncols - c_base);
    if (row_g >= segs.total_rows || nc <= 0) return;

    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5, steps = nb >> 4;
    const int n_in_i4 = n_in >> 4;
    const int4* xq4 = reinterpret_cast<const int4*>(xq);

    const uint8_t* base_q0 = static_cast<const uint8_t*>(sg.q) + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * (Q4 ? (n_in >> 1) : n_in);
    const __half* base_d0 = sg.d + (size_t) row0 * nb;
    const __half* base_d1 = base_d0 + (size_t) 8 * nb;

    float acc[8][4];
#pragma unroll
    for (int ct = 0; ct < 8; ++ct) acc[ct][0] = acc[ct][1] = acc[ct][2] = acc[ct][3] = 0.0f;

    const int tot_i4 = nc * 8;
    const int tot_d = nc * 4;
    poly_pdl_wait();
    poly_pdl_trigger();
    for (int st = 0; st < steps; ++st) {
        for (int s = 0; s < 4; ++s) {
            for (int i = tid; i < tot_i4; i += 128) {
                const int c = i >> 3, k4 = i & 7;
                *reinterpret_cast<int4*>(&s_xq[c][k4 * 16]) =
                    xq4[(size_t) (c_base + c) * n_in_i4 + st * 32 + s * 8 + k4];
            }
            for (int i = tid; i < tot_d; i += 128) {
                const int c = i >> 2, bi4 = i & 3;
                s_xd[c][bi4] = xd[(size_t) (c_base + c) * nb + st * 16 + s * 4 + bi4];
            }
            __syncthreads();

            const int bi = s * 4 + warp;
            uint32_t a0, a1, a2, a3;
            if constexpr (Q4) {
                const uint4 r0 = df2_ldg(reinterpret_cast<const uint4*>(base_q0 + (size_t) st * 2048 + g * 256 + bi * 16));
                const uint4 r1 = df2_ldg(reinterpret_cast<const uint4*>(base_q1 + (size_t) st * 2048 + g * 256 + bi * 16));
                const uint32_t w0_lo = (tig < 2) ? r0.x : r0.y;
                const uint32_t w0_hi = (tig < 2) ? r0.z : r0.w;
                const uint32_t w1_lo = (tig < 2) ? r1.x : r1.y;
                const uint32_t w1_hi = (tig < 2) ? r1.z : r1.w;
                const int sh = (tig & 1) ? 4 : 0;
                a0 = df2_u4x4_to_s8x4((w0_lo >> sh) & 0x0F0F0F0Fu);
                a2 = df2_u4x4_to_s8x4((w0_hi >> sh) & 0x0F0F0F0Fu);
                a1 = df2_u4x4_to_s8x4((w1_lo >> sh) & 0x0F0F0F0Fu);
                a3 = df2_u4x4_to_s8x4((w1_hi >> sh) & 0x0F0F0F0Fu);
            } else {
                const uint8_t* p0 = base_q0 + (size_t) st * 4096 + g * 512 + bi * 32;
                const uint8_t* p1 = base_q1 + (size_t) st * 4096 + g * 512 + bi * 32;
                a0 = df2_ldg(reinterpret_cast<const uint32_t*>(p0 + tig * 4));
                a2 = df2_ldg(reinterpret_cast<const uint32_t*>(p0 + 16 + tig * 4));
                a1 = df2_ldg(reinterpret_cast<const uint32_t*>(p1 + tig * 4));
                a3 = df2_ldg(reinterpret_cast<const uint32_t*>(p1 + 16 + tig * 4));
            }
            const float dw0 = __half2float(df2_ldg(base_d0 + (size_t) st * 128 + g * 16 + bi));
            const float dw1 = __half2float(df2_ldg(base_d1 + (size_t) st * 128 + g * 16 + bi));

#pragma unroll
            for (int ct = 0; ct < 8; ++ct) {
                const int c0 = ct * 8;
                if (c0 >= nc) break;
                const int cg = c0 + g;
                const uint32_t b0 = (cg < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[cg][warp * 32 + tig * 4]) : 0u;
                const uint32_t b1 = (cg < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[cg][warp * 32 + 16 + tig * 4]) : 0u;
                int32_t d[4] = {0, 0, 0, 0};
                df2_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                if (c0 + t0 < nc) {
                    const float dx0 = s_xd[c0 + t0][warp];
                    acc[ct][0] = fmaf(dw0 * dx0, (float) d[0], acc[ct][0]);
                    acc[ct][2] = fmaf(dw1 * dx0, (float) d[2], acc[ct][2]);
                }
                if (c0 + t1 < nc) {
                    const float dx1 = s_xd[c0 + t1][warp];
                    acc[ct][1] = fmaf(dw0 * dx1, (float) d[1], acc[ct][1]);
                    acc[ct][3] = fmaf(dw1 * dx1, (float) d[3], acc[ct][3]);
                }
            }
            __syncthreads();
        }
    }

    const int r = tid >> 3, c = tid & 7;
    for (int ct = 0; ct < 8; ++ct) {
        const int c0 = ct * 8;
        if (c0 >= nc) break;
        s_out[warp][g][t0] = acc[ct][0];
        s_out[warp][g][t1] = acc[ct][1];
        s_out[warp][8 + g][t0] = acc[ct][2];
        s_out[warp][8 + g][t1] = acc[ct][3];
        __syncthreads();
        if (c0 + c < nc) {
            sg.y[(size_t) (c_base + c0 + c) * sg.n_out + row0 + r] =
                (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
        }
        __syncthreads();
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
// AMD gfx11 Wave32 INT8 WMMA batched GEMM for Q8_0 / Q4_0 tiled weights (16 rows x up to MAX_C cols per CTA).
// Coalesced 128-thread LDS weight staging + uniform cached raw_buffer_load (aux=0: full GL0/GL1/GL2 + s_clause).
// For Q4_0 with MAX_C == 8 (Single-DFlash2 B <= 8), stages xq[8][33] + xd[8][17] in LDS once per K-tile
// (total <= 10 KiB LDS -> 6 CTAs/CU), eliminating strided global xq4 reads & vmcnt FIFO stalls inside s = 0..3.
template <bool Q4, int NT_MAX, int MAX_C = NT_MAX * 16>
__global__ void __launch_bounds__(128, (Q4 && NT_MAX == 1 && MAX_C == 8) ? 6 : (NT_MAX <= 2 ? 8 : 4))
gemm_batch_wmma_gfx11_kernel(Df2Segs segs, const int8_t* __restrict__ xq,
                             const float* __restrict__ xd, int n_in, int ncols) {
#if POLY_DF2_WMMA_GFX11
    constexpr int kMaxCols = MAX_C;
    constexpr bool kStageX = Q4 && (NT_MAX == 1) && (MAX_C == 8);
    __shared__ __align__(16) union {
        struct {
            union {
                uint4 wq4[Q4 ? 16 : 1][Q4 ? 17 : 1];
                int4 wq8[Q4 ? 1 : 16][Q4 ? 1 : 33];
            };
            float dw[16][17];
            int4 xq[kStageX ? 8 : 1][kStageX ? 33 : 1];
            float xd[kStageX ? 8 : 1][kStageX ? 17 : 1];
        } stg;
        float out[4][16][kMaxCols];
    } smem;

    const int tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;

    const int row_g = blockIdx.x * 16;
    const int c_base = blockIdx.y * kMaxCols;
    const int nc = min(kMaxCols, ncols - c_base);
    if (row_g >= segs.total_rows || nc <= 0) return;

    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5, steps = nb >> 4;
    const int n_in_i4 = n_in >> 4;
    const int4* xq4 = reinterpret_cast<const int4*>(xq);

    const size_t strip_q = (size_t) 8 * (size_t) (Q4 ? (n_in >> 1) : n_in);
    const size_t strip_d = (size_t) 8 * (size_t) nb;
    const uint8_t* base_q0 = static_cast<const uint8_t*>(sg.q) + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const __half* base_d0 = sg.d + (size_t) row0 * nb;
    const auto rsrc_q = df2_make_ro_rsrc(base_q0);
    const auto rsrc_d = df2_make_ro_rsrc(base_d0);
    const uint32_t strip_q_u32 = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(strip_q))));
    const uint32_t strip_d_b = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(strip_d * 2u))));
    const uint32_t voff_q0 = static_cast<uint32_t>(tid) * 16u;
    const uint32_t voff_q1 = static_cast<uint32_t>(tid + 128) * 16u;
    const uint32_t voff_d = static_cast<uint32_t>(tid) * 2u;

    float acc[NT_MAX][8];
#pragma unroll
    for (int nt = 0; nt < NT_MAX; ++nt)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[nt][i] = 0.0f;

    const int r8_t = tid >> 4, bi_t = tid & 15;
    const int r0_8 = tid >> 5, k0_8 = tid & 31;
    const int r1_8 = (tid + 128) >> 5, k1_8 = (tid + 128) & 31;

    uint4 pq0_r{}, pq1_r{};
    int4 pq8_0a{}, pq8_0b{}, pq8_1a{}, pq8_1b{};
    __half pd0_r{}, pd1_r{};
    auto load_w_step = [&](int st_idx) {
        if constexpr (Q4) {
            const uint32_t sq = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(st_idx * 2048));
            pq0_r = df2_buf_ld_u4(rsrc_q, voff_q0, sq);
            pq1_r = df2_buf_ld_u4(rsrc_q, voff_q0, sq + strip_q_u32);
        } else {
            const uint32_t sq = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(st_idx * 4096));
            const uint4 a0 = df2_buf_ld_u4(rsrc_q, voff_q0, sq);
            const uint4 b0 = df2_buf_ld_u4(rsrc_q, voff_q1, sq);
            const uint4 a1 = df2_buf_ld_u4(rsrc_q, voff_q0, sq + strip_q_u32);
            const uint4 b1 = df2_buf_ld_u4(rsrc_q, voff_q1, sq + strip_q_u32);
            pq8_0a = make_int4((int) a0.x, (int) a0.y, (int) a0.z, (int) a0.w);
            pq8_0b = make_int4((int) b0.x, (int) b0.y, (int) b0.z, (int) b0.w);
            pq8_1a = make_int4((int) a1.x, (int) a1.y, (int) a1.z, (int) a1.w);
            pq8_1b = make_int4((int) b1.x, (int) b1.y, (int) b1.z, (int) b1.w);
        }
        const uint32_t sd = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(st_idx * 256));
        pd0_r = df2_buf_ld_f16(rsrc_d, voff_d, sd);
        pd1_r = df2_buf_ld_f16(rsrc_d, voff_d, sd + strip_d_b);
    };
    if (steps > 0) load_w_step(0);

    for (int st = 0; st < steps; ++st) {
        if constexpr (Q4) {
            smem.stg.wq4[r8_t][bi_t] = pq0_r;
            smem.stg.wq4[8 + r8_t][bi_t] = pq1_r;
        } else {
            smem.stg.wq8[r0_8][k0_8] = pq8_0a;
            smem.stg.wq8[r1_8][k1_8] = pq8_0b;
            smem.stg.wq8[8 + r0_8][k0_8] = pq8_1a;
            smem.stg.wq8[8 + r1_8][k1_8] = pq8_1b;
        }
        smem.stg.dw[r8_t][bi_t] = __half2float(pd0_r);
        smem.stg.dw[8 + r8_t][bi_t] = __half2float(pd1_r);
        if constexpr (kStageX) {
            const int tot_x4 = nc * 32;
            for (int i = tid; i < tot_x4; i += 128) {
                const int c = i >> 5, k4 = i & 31;
                smem.stg.xq[c][k4] = xq4[(size_t) (c_base + c) * n_in_i4 + st * 32 + k4];
            }
            const int tot_xd = nc * 16;
            for (int i = tid; i < tot_xd; i += 128) {
                const int c = i >> 4, bi_x = i & 15;
                smem.stg.xd[c][bi_x] = xd[(size_t) (c_base + c) * nb + st * 16 + bi_x];
            }
        }
        __syncthreads();
        if (st + 1 < steps) load_w_step(st + 1);

#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const int bi = s * 4 + wave;
            poly_df2_i4 a_lo, a_hi;
            if constexpr (Q4) {
                const uint4 raw = smem.stg.wq4[l16][bi];
                a_lo = poly_df2_i4{(int) df2_hip_u4x4_to_s8x4(raw.x & 0x0F0F0F0Fu),
                                   (int) df2_hip_u4x4_to_s8x4((raw.x >> 4) & 0x0F0F0F0Fu),
                                   (int) df2_hip_u4x4_to_s8x4(raw.y & 0x0F0F0F0Fu),
                                   (int) df2_hip_u4x4_to_s8x4((raw.y >> 4) & 0x0F0F0F0Fu)};
                a_hi = poly_df2_i4{(int) df2_hip_u4x4_to_s8x4(raw.z & 0x0F0F0F0Fu),
                                   (int) df2_hip_u4x4_to_s8x4((raw.z >> 4) & 0x0F0F0F0Fu),
                                   (int) df2_hip_u4x4_to_s8x4(raw.w & 0x0F0F0F0Fu),
                                   (int) df2_hip_u4x4_to_s8x4((raw.w >> 4) & 0x0F0F0F0Fu)};
            } else {
                const int4 w0 = smem.stg.wq8[l16][bi * 2 + 0];
                const int4 w1 = smem.stg.wq8[l16][bi * 2 + 1];
                a_lo = poly_df2_i4{w0.x, w0.y, w0.z, w0.w};
                a_hi = poly_df2_i4{w1.x, w1.y, w1.z, w1.w};
            }

            const int k4_base = st * 32 + bi * 2;
            const int d_off = st * 16 + bi;
            float dw_r[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) dw_r[i] = smem.stg.dw[2 * i + hi][bi];
#pragma unroll
            for (int nt = 0; nt < NT_MAX; ++nt) {
                if (nt * 16 >= nc) break;
                const int c_col = nt * 16 + l16;
                int4 b0 = make_int4(0, 0, 0, 0);
                int4 b1 = make_int4(0, 0, 0, 0);
                float dx = 0.0f;
                if (c_col < nc) {
                    if constexpr (kStageX) {
                        b0 = smem.stg.xq[c_col][bi * 2 + 0];
                        b1 = smem.stg.xq[c_col][bi * 2 + 1];
                        dx = smem.stg.xd[c_col][bi];
                    } else {
                        const size_t x_row = (size_t) (c_base + c_col) * n_in_i4 + k4_base;
                        b0 = xq4[x_row];
                        b1 = xq4[x_row + 1];
                        dx = xd[(size_t) (c_base + c_col) * nb + d_off];
                    }
                }
                const poly_df2_i4 b_lo = poly_df2_i4{b0.x, b0.y, b0.z, b0.w};
                const poly_df2_i4 b_hi = poly_df2_i4{b1.x, b1.y, b1.z, b1.w};
                poly_df2_i8 d = poly_df2_i8{0, 0, 0, 0, 0, 0, 0, 0};
                d = poly_df2_wmma_i8(a_lo, b_lo, d);
                d = poly_df2_wmma_i8(a_hi, b_hi, d);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[nt][i] = fmaf(dw_r[i] * dx, (float) d[i], acc[nt][i]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NT_MAX; ++nt) {
        const int c_col = nt * 16 + l16;
        if (c_col < nc) {
#pragma unroll
            for (int i = 0; i < 8; ++i) smem.out[wave][2 * i + hi][c_col] = acc[nt][i];
        }
    }
    __syncthreads();

    const int r = tid >> 3, c_sub = tid & 7;
    for (int c = c_sub; c < nc; c += 8) {
        sg.y[(size_t) (c_base + c) * sg.n_out + row0 + r] =
            (smem.out[0][r][c] + smem.out[1][r][c]) + (smem.out[2][r][c] + smem.out[3][r][c]);
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
    __builtin_trap();
#endif
}

// 2D-tiled BM=32 Wave32 INT8 WMMA Q4_0 GEMM for gfx11:
// - Uniform streaming raw_buffer_load (aux=6 slc+dlc: bypasses GL2 + 32 MiB MALL while keeping GL0/L1 + s_clause)
// - Coalesced along-K LDS activation staging shared 2x across M=32 rows (zero 2048B-strided L1 thrash)
// - MAX_C == 8 specialization (Single-DFlash2 B <= 8): 15.6 KiB LDS -> 4 CTAs/CU (+33% occupancy!)
// - For NT_MAX >= 2 (2x2 wave tiling): zero K-split, zero smem.out, direct wave-to-global store!
template <int NT_MAX, int MAX_C = NT_MAX * 16>
__global__ void __launch_bounds__(128, MAX_C == 8 ? 4 : 3) gemm4_m32_wmma_gfx11_kernel(
    Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in, int ncols) {
#if POLY_DF2_WMMA_GFX11
    static_assert((NT_MAX == 1 && (MAX_C == 8 || MAX_C == 16)) || (NT_MAX == 2 && MAX_C == 32) ||
                  (NT_MAX == 4 && MAX_C == 64));
    constexpr int kMaxCols = MAX_C;
    constexpr int kSub = (NT_MAX == 1) ? 1 : (NT_MAX / 2);
    __shared__ __align__(16) union {
        struct {
            uint4 wq4[32][17];
            float dw[32][17];
            int4 xq[NT_MAX == 1 ? MAX_C : 32][NT_MAX == 1 ? 33 : 17];
            float xd[NT_MAX == 1 ? MAX_C : 32][NT_MAX == 1 ? 17 : 9];
        } stg;
        float out[2][32][NT_MAX == 1 ? MAX_C : 16];
    } smem;

    const int tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave >> 1;  // 0 (rows 0..15) or 1 (rows 16..31)
    const int w1 = wave & 1;   // K-half for NT_MAX==1; N-half (cols 0..15 vs 16..31) for NT_MAX>=2

    const int row_g = blockIdx.x * 32;
    const int c_base = blockIdx.y * kMaxCols;
    const int nc = min(kMaxCols, ncols - c_base);
    if (row_g >= segs.total_rows || nc <= 0) return;

    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5, steps = nb >> 4;
    const int n_in_i4 = n_in >> 4;
    const int4* xq4 = reinterpret_cast<const int4*>(xq);

    const size_t strip_q = (size_t) 8 * (size_t) (n_in >> 1);
    const size_t strip_d = (size_t) 8 * (size_t) nb;
    const uint8_t* base_q0 = static_cast<const uint8_t*>(sg.q) + (size_t) row0 * (size_t) (n_in >> 1);
    const __half* base_d0 = sg.d + (size_t) row0 * (size_t) nb;
    const auto rsrc_q = df2_make_ro_rsrc(base_q0);
    const auto rsrc_d = df2_make_ro_rsrc(base_d0);
    const uint32_t sq_stride = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(strip_q))));
    const uint32_t sd_stride = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(strip_d * 2u))));
    const uint32_t voff_q = static_cast<uint32_t>(tid) * 16u;
    const uint32_t voff_d = static_cast<uint32_t>(tid) * 2u;

    float acc[kSub][8];
#pragma unroll
    for (int s = 0; s < kSub; ++s)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[s][i] = 0.0f;

    const int r8_t = tid >> 4, bi_t = tid & 15;
    uint4 pq0{}, pq1{}, pq2{}, pq3{};
    __half pd0{}, pd1{}, pd2{}, pd3{};
    auto load_w_step = [&](int st_idx) {
        const uint32_t sq = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(st_idx * 2048));
        const uint32_t sd = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(st_idx * 256));
        pq0 = df2_buf_ld_u4(rsrc_q, voff_q, sq);
        pq1 = df2_buf_ld_u4(rsrc_q, voff_q, sq + sq_stride);
        pq2 = df2_buf_ld_u4(rsrc_q, voff_q, sq + 2u * sq_stride);
        pq3 = df2_buf_ld_u4(rsrc_q, voff_q, sq + 3u * sq_stride);
        pd0 = df2_buf_ld_f16(rsrc_d, voff_d, sd);
        pd1 = df2_buf_ld_f16(rsrc_d, voff_d, sd + sd_stride);
        pd2 = df2_buf_ld_f16(rsrc_d, voff_d, sd + 2u * sd_stride);
        pd3 = df2_buf_ld_f16(rsrc_d, voff_d, sd + 3u * sd_stride);
    };
    if (steps > 0) load_w_step(0);

    for (int st = 0; st < steps; ++st) {
        smem.stg.wq4[r8_t][bi_t] = pq0;
        smem.stg.wq4[8 + r8_t][bi_t] = pq1;
        smem.stg.wq4[16 + r8_t][bi_t] = pq2;
        smem.stg.wq4[24 + r8_t][bi_t] = pq3;
        smem.stg.dw[r8_t][bi_t] = __half2float(pd0);
        smem.stg.dw[8 + r8_t][bi_t] = __half2float(pd1);
        smem.stg.dw[16 + r8_t][bi_t] = __half2float(pd2);
        smem.stg.dw[24 + r8_t][bi_t] = __half2float(pd3);

        if constexpr (NT_MAX == 1) {
            const int tot_x4 = nc * 32;
            for (int i = tid; i < tot_x4; i += 128) {
                const int c = i >> 5, k4 = i & 31;
                smem.stg.xq[c][k4] = xq4[(size_t) (c_base + c) * n_in_i4 + st * 32 + k4];
            }
            const int tot_xd = nc * 16;
            for (int i = tid; i < tot_xd; i += 128) {
                const int c = i >> 4, bi_x = i & 15;
                smem.stg.xd[c][bi_x] = xd[(size_t) (c_base + c) * nb + st * 16 + bi_x];
            }
            __syncthreads();
            if (st + 1 < steps) load_w_step(st + 1);

#pragma unroll 1
            for (int s = 0; s < 8; ++s) {
                const int bi = w1 * 8 + s;
                const uint4 raw = smem.stg.wq4[wm * 16 + l16][bi];
                const poly_df2_i4 a_lo{(int) df2_hip_u4x4_to_s8x4(raw.x & 0x0F0F0F0Fu),
                                       (int) df2_hip_u4x4_to_s8x4((raw.x >> 4) & 0x0F0F0F0Fu),
                                       (int) df2_hip_u4x4_to_s8x4(raw.y & 0x0F0F0F0Fu),
                                       (int) df2_hip_u4x4_to_s8x4((raw.y >> 4) & 0x0F0F0F0Fu)};
                const poly_df2_i4 a_hi{(int) df2_hip_u4x4_to_s8x4(raw.z & 0x0F0F0F0Fu),
                                       (int) df2_hip_u4x4_to_s8x4((raw.z >> 4) & 0x0F0F0F0Fu),
                                       (int) df2_hip_u4x4_to_s8x4(raw.w & 0x0F0F0F0Fu),
                                       (int) df2_hip_u4x4_to_s8x4((raw.w >> 4) & 0x0F0F0F0Fu)};
                int4 b0 = make_int4(0, 0, 0, 0);
                int4 b1 = make_int4(0, 0, 0, 0);
                float dx = 0.0f;
                if (l16 < nc) {
                    b0 = smem.stg.xq[l16][bi * 2 + 0];
                    b1 = smem.stg.xq[l16][bi * 2 + 1];
                    dx = smem.stg.xd[l16][bi];
                }
                const poly_df2_i4 b_lo{b0.x, b0.y, b0.z, b0.w};
                const poly_df2_i4 b_hi{b1.x, b1.y, b1.z, b1.w};
                poly_df2_i8 d{0, 0, 0, 0, 0, 0, 0, 0};
                d = poly_df2_wmma_i8(a_lo, b_lo, d);
                d = poly_df2_wmma_i8(a_hi, b_hi, d);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[0][i] = fmaf(smem.stg.dw[wm * 16 + 2 * i + hi][bi] * dx, (float) d[i], acc[0][i]);
                }
            }
            __syncthreads();
        } else {
            const int active_subs = (nc + 31) >> 5;
            for (int sub = 0; sub < kSub; ++sub) {
                const int sub_c0 = sub * 32;
                if (sub_c0 >= nc) break;
                const int sub_nc = min(32, nc - sub_c0);
                const bool is_last_sub = (sub + 1 >= active_subs);
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int tot_x4 = sub_nc * 16;
                    for (int i = tid; i < tot_x4; i += 128) {
                        const int c = i >> 4, k4 = i & 15;
                        smem.stg.xq[c][k4] = xq4[(size_t) (c_base + sub_c0 + c) * n_in_i4 + st * 32 + kh * 16 + k4];
                    }
                    const int tot_xd = sub_nc * 8;
                    for (int i = tid; i < tot_xd; i += 128) {
                        const int c = i >> 3, bi_x = i & 7;
                        smem.stg.xd[c][bi_x] = xd[(size_t) (c_base + sub_c0 + c) * nb + st * 16 + kh * 8 + bi_x];
                    }
                    __syncthreads();
                    if (is_last_sub && kh == 1 && st + 1 < steps) load_w_step(st + 1);

                    const int lc = w1 * 16 + l16;
#pragma unroll 1
                    for (int s = 0; s < 8; ++s) {
                        const int bi = kh * 8 + s;
                        const uint4 raw = smem.stg.wq4[wm * 16 + l16][bi];
                        const poly_df2_i4 a_lo{(int) df2_hip_u4x4_to_s8x4(raw.x & 0x0F0F0F0Fu),
                                               (int) df2_hip_u4x4_to_s8x4((raw.x >> 4) & 0x0F0F0F0Fu),
                                               (int) df2_hip_u4x4_to_s8x4(raw.y & 0x0F0F0F0Fu),
                                               (int) df2_hip_u4x4_to_s8x4((raw.y >> 4) & 0x0F0F0F0Fu)};
                        const poly_df2_i4 a_hi{(int) df2_hip_u4x4_to_s8x4(raw.z & 0x0F0F0F0Fu),
                                               (int) df2_hip_u4x4_to_s8x4((raw.z >> 4) & 0x0F0F0F0Fu),
                                               (int) df2_hip_u4x4_to_s8x4(raw.w & 0x0F0F0F0Fu),
                                               (int) df2_hip_u4x4_to_s8x4((raw.w >> 4) & 0x0F0F0F0Fu)};
                        int4 b0 = make_int4(0, 0, 0, 0);
                        int4 b1 = make_int4(0, 0, 0, 0);
                        float dx = 0.0f;
                        if (lc < sub_nc) {
                            b0 = smem.stg.xq[lc][s * 2 + 0];
                            b1 = smem.stg.xq[lc][s * 2 + 1];
                            dx = smem.stg.xd[lc][s];
                        }
                        const poly_df2_i4 b_lo{b0.x, b0.y, b0.z, b0.w};
                        const poly_df2_i4 b_hi{b1.x, b1.y, b1.z, b1.w};
                        poly_df2_i8 d{0, 0, 0, 0, 0, 0, 0, 0};
                        d = poly_df2_wmma_i8(a_lo, b_lo, d);
                        d = poly_df2_wmma_i8(a_hi, b_hi, d);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc[sub][i] = fmaf(smem.stg.dw[wm * 16 + 2 * i + hi][bi] * dx, (float) d[i], acc[sub][i]);
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }

    if constexpr (NT_MAX == 1) {
        if (l16 < nc) {
#pragma unroll
            for (int i = 0; i < 8; ++i) smem.out[w1][wm * 16 + 2 * i + hi][l16] = acc[0][i];
        }
        __syncthreads();
        const int r = tid >> 2, c_sub = tid & 3;
        for (int c = c_sub; c < nc; c += 4) {
            sg.y[(size_t) (c_base + c) * sg.n_out + row0 + r] = smem.out[0][r][c] + smem.out[1][r][c];
        }
    } else {
#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
            const int c_col = sub * 32 + w1 * 16 + l16;
            if (c_col < nc) {
                float* dst = sg.y + (size_t) (c_base + c_col) * sg.n_out + row0 + wm * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) dst[2 * i + hi] = acc[sub][i];
            }
        }
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
    __builtin_trap();
#endif
}
#endif

// Portable FP32-acc BF16 GEMM (used on HIP, pre-sm_80 CUDA, and default exact FP32-input BF16 mode).
template <int WARPS, int R>
__global__ void __launch_bounds__(WARPS * 32) gemm_bf16_f32_kernel(Df2Segs segs, const float* x, int n_in, int ncols) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_g = (blockIdx.x * WARPS + warp) * R;
    if (row_g >= segs.total_rows) return;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const uint16_t* wbase = static_cast<const uint16_t*>(sg.q) + (size_t) row0 * n_in;

    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

    const int n8 = n_in >> 3;
    for (int k8 = lane; k8 < n8; k8 += 32) {
        uint4 wraw[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
            wraw[r] = df2_ldg(reinterpret_cast<const uint4*>(wbase + (size_t) r * n_in + k8 * 8));
        if (k8 == lane) {
            poly_pdl_wait();
            poly_pdl_trigger();
        }
        for (int c = 0; c < ncols; ++c) {
            const float4 xa = *reinterpret_cast<const float4*>(x + (size_t) c * n_in + k8 * 8);
            const float4 xb = *reinterpret_cast<const float4*>(x + (size_t) c * n_in + k8 * 8 + 4);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float s = acc[r][c];
                s = fmaf(df2_bf16f((uint16_t) (wraw[r].x & 0xffffu)), xa.x, s);
                s = fmaf(df2_bf16f((uint16_t) (wraw[r].x >> 16)), xa.y, s);
                s = fmaf(df2_bf16f((uint16_t) (wraw[r].y & 0xffffu)), xa.z, s);
                s = fmaf(df2_bf16f((uint16_t) (wraw[r].y >> 16)), xa.w, s);
                s = fmaf(df2_bf16f((uint16_t) (wraw[r].z & 0xffffu)), xb.x, s);
                s = fmaf(df2_bf16f((uint16_t) (wraw[r].z >> 16)), xb.y, s);
                s = fmaf(df2_bf16f((uint16_t) (wraw[r].w & 0xffffu)), xb.z, s);
                s = fmaf(df2_bf16f((uint16_t) (wraw[r].w >> 16)), xb.w, s);
                acc[r][c] = s;
            }
        }
    }
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0);
}

// ============================================================================
// Top-16 + Candidate Selector Walk
// ============================================================================

__device__ __forceinline__ bool better_cand(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

// Per-thread local top-16 streaming over a contiguous slice [c0, c1) — supports arbitrary n <= 64 * 8192 without
// overflowing shared memory (uses only 17 KB smem total, zero second pass over logits!).
__global__ void __launch_bounds__(256) topk_part_kernel(const float* logits, int n, float* cval, int32_t* cidx) {
    poly_pdl_wait();
    poly_pdl_trigger();
    __shared__ float sv[256][kTopK + 1];
    __shared__ int si[256][kTopK + 1];
    __shared__ float wv[8];
    __shared__ int wi[8], wt[8];

    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int cs = (n + kTopBlocks - 1) / kTopBlocks;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);

    float lv[kTopK];
    int li[kTopK];
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
        lv[j] = -INFINITY;
        li[j] = 0x7fffffff;
    }

    const float* lrow = logits + (size_t) row * n;
    for (int i = c0 + tid; i < c1; i += 256) {
        float v = lrow[i];
        int id = i;
        if (!(v > lv[kTopK - 1])) continue;
#pragma unroll
        for (int j = 0; j < kTopK; ++j) {
            if (v > lv[j]) {
                const float tv = lv[j];
                const int ti = li[j];
                lv[j] = v;
                li[j] = id;
                v = tv;
                id = ti;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
        sv[tid][j] = lv[j];
        si[tid][j] = li[j];
    }
    int head = 0;
    for (int k = 0; k < kTopK; ++k) {
        float v = head < kTopK ? sv[tid][head] : -INFINITY;
        int id = head < kTopK ? si[tid][head] : 0x7fffffff;
        int who = tid;
        df2_topk_step3<16>(v, id, who);
        df2_topk_step3<8>(v, id, who);
        df2_topk_step3<4>(v, id, who);
        df2_topk_step3<2>(v, id, who);
        df2_topk_step3<1>(v, id, who);
        if (lane == 0) {
            wv[warp] = v;
            wi[warp] = id;
            wt[warp] = who;
        }
        __syncthreads();
        float bv = wv[0];
        int bi = wi[0], bw = wt[0];
        for (int w = 1; w < 8; ++w) {
            if (better_cand(wv[w], wi[w], bv, bi)) {
                bv = wv[w];
                bi = wi[w];
                bw = wt[w];
            }
        }
        if (tid == 0) {
            const size_t o = ((size_t) row * kTopBlocks + blk) * kTopK + k;
            cval[o] = bv;
            cidx[o] = (bv == -INFINITY) ? -1 : bi;
        }
        if (tid == bw) ++head;
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) topk_merge_kernel(const float* cval, const int32_t* cidx,
                                                         const int32_t* __restrict__ idx_map, int n_blocks, float* val,
                                                         int32_t* tok) {
    poly_pdl_wait();
    poly_pdl_trigger();
    __shared__ float sv[kMaxTopBlocks * kTopK];
    __shared__ int si[kMaxTopBlocks * kTopK];
    __shared__ float wv[8];
    __shared__ int wi[8], wp[8];

    const int nc = n_blocks * kTopK;
    const int row = blockIdx.x, tid = threadIdx.x;
    for (int i = tid; i < nc; i += 256) {
        sv[i] = cval[(size_t) row * nc + i];
        si[i] = cidx[(size_t) row * nc + i];
    }
    __syncthreads();
    for (int k = 0; k < kTopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bp = -1;
        for (int i = tid; i < nc; i += 256) {
            if (si[i] >= 0 && better_cand(sv[i], si[i], bv, bi)) {
                bv = sv[i];
                bi = si[i];
                bp = i;
            }
        }
        df2_topk_step3<16>(bv, bi, bp);
        df2_topk_step3<8>(bv, bi, bp);
        df2_topk_step3<4>(bv, bi, bp);
        df2_topk_step3<2>(bv, bi, bp);
        df2_topk_step3<1>(bv, bi, bp);
        if ((tid & 31) == 0) {
            wv[tid >> 5] = bv;
            wi[tid >> 5] = bi;
            wp[tid >> 5] = bp;
        }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w) {
                if (better_cand(wv[w], wi[w], v, ix)) {
                    v = wv[w];
                    ix = wi[w];
                    p = wp[w];
                }
            }
            if (p >= 0) si[p] = -1;
            val[row * kTopK + k] = v;
            tok[row * kTopK + k] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float q4row_at(const uint8_t* row, int i) {
    const uint8_t* blk = row + (size_t) (i >> 5) * 18;
    const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
    const int j = i & 31, byte = blk[2 + (j & 15)];
    return (float) ((j < 16 ? (byte & 15) : (byte >> 4)) - 8) * d;
}

__device__ __forceinline__ float df2_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) (counter & 0xffffffffull);
    uint32_t c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = 0x44463251u;  // "DF2Q" stream tag
    uint32_t c3 = 0u;
    uint32_t k0 = (uint32_t) (seed & 0xffffffffull);
    uint32_t k1 = (uint32_t) (seed >> 32);
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t) c0 * 0xD2511F53ull;
        const uint64_t p1 = (uint64_t) c2 * 0xCD9E8D57ull;
        const uint32_t lo0 = (uint32_t) p0;
        const uint32_t hi0 = (uint32_t) (p0 >> 32);
        const uint32_t lo1 = (uint32_t) p1;
        const uint32_t hi1 = (uint32_t) (p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

template <bool Q4>
__global__ void __launch_bounds__(256) select_kernel(const float* hp, const float* unary, const int32_t* tok,
                                                     const uint16_t* __restrict__ pred_cb,
                                                     const uint16_t* __restrict__ succ_cb, int rank, int rows,
                                                     int64_t vocab_size, float out_mult, float softcap,
                                                     const int32_t* anchor_tok, int32_t* out_tok, float* out_prob,
                                                     const int32_t* draw_meta, int32_t* out_q_ids, float* out_q_p) {
    poly_pdl_wait();
    poly_pdl_trigger();
    __shared__ float vp[256];
    __shared__ float sc[kTopK];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid == 0) {
        int a = *anchor_tok;
        if (a < 0 || (int64_t) a >= vocab_size) a = 0;
        prev = a;
    }
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        if constexpr (Q4) {
            vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) *
                      hp[(size_t) i * rank + tid];
        } else {
            vp[tid] = df2_bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
        }
        __syncthreads();
        for (int j = w * 2; j < w * 2 + 2; ++j) {
            const int t = tok[i * kTopK + j];
            const bool valid = t >= 0 && (int64_t) t < vocab_size;
            float acc = 0.0f;
            if (valid) {
                if constexpr (Q4) {
                    const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
                } else {
                    const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                    const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                        acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                    }
                }
            }
            acc = df2_wave_sum(acc);
            if (lane == 0) {
                float s = valid ? (unary[i * kTopK + j] * out_mult + acc) : -INFINITY;
                if (valid && softcap > 0.0f) s = softcap * tanhf(s / softcap);
                sc[j] = s;
            }
        }
        __syncthreads();
        if (tid == 0) {
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kTopK; ++j) {
                if (sc[j] > bv || (sc[j] == bv && tok[i * kTopK + j] < tok[i * kTopK + bj])) {
                    bv = sc[j];
                    bj = j;
                }
            }
            float z = 0.0f;
            for (int j = 0; j < kTopK; ++j) z += (sc[j] == -INFINITY) ? 0.0f : __expf(sc[j] - bv);

            const float draw_temp = draw_meta ? __int_as_float(draw_meta[0]) : 0.0f;
            int pick = bj;
            if (draw_temp > 0.0f) {
                const uint64_t seed =
                    (uint64_t) (uint32_t) draw_meta[1] | ((uint64_t) (uint32_t) draw_meta[2] << 32);
                const uint64_t counter =
                    (uint64_t) (uint32_t) draw_meta[3] | ((uint64_t) (uint32_t) draw_meta[4] << 32);
                const float inv_t = 1.0f / draw_temp;
                float qw[kTopK];
                float zt = 0.0f;
                for (int j = 0; j < kTopK; ++j) {
                    const float e = (sc[j] == -INFINITY) ? 0.0f : ((sc[j] == bv) ? 1.0f : __expf((sc[j] - bv) * inv_t));
                    qw[j] = e;
                    zt += e;
                }
                if (zt > 0.0f) {
                    const float inv_zt = 1.0f / zt;
                    const float u = df2_philox_uniform(seed, counter + (uint64_t) i);
                    float cum = 0.0f;
                    int chosen = -1;
                    int last_pos = bj;
                    for (int j = 0; j < kTopK; ++j) {
                        const float pj = qw[j] * inv_zt;
                        if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                        if (out_q_p) out_q_p[i * kTopK + j] = pj;
                        if (pj > 0.0f) {
                            last_pos = j;
                            cum += pj;
                            if (chosen < 0 && u < cum) chosen = j;
                        }
                    }
                    pick = (chosen >= 0) ? chosen : last_pos;
                } else {
                    for (int j = 0; j < kTopK; ++j) {
                        if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                        if (out_q_p) out_q_p[i * kTopK + j] = (j == bj) ? 1.0f : 0.0f;
                    }
                }
            }
            const int32_t tk = tok[i * kTopK + pick];
            out_tok[i] = tk;
            out_prob[i] = z > 0.0f ? 1.0f / z : 0.0f;
            prev = (tk >= 0 && (int64_t) tk < vocab_size) ? tk : 0;
        }
        __syncthreads();
    }
}

template <bool Q4>
__global__ void __launch_bounds__(256) select_batch_kernel(
    const float* hp_all, const float* unary_all, const int32_t* tok_all, const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb, int rank, int rows, int64_t vocab_size, float out_mult, float softcap,
    const int32_t* anchor_tok_all, int32_t* out_tok_all, float* out_prob_all, int out_stride,
    const int32_t* draw_meta_all = nullptr, int32_t* out_q_ids_all = nullptr, float* out_q_p_all = nullptr) {
    poly_pdl_wait();
    poly_pdl_trigger();
    __shared__ float vp[256];
    __shared__ float sc[kTopK];
    __shared__ int prev;
    const int item = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const float* hp = hp_all + (size_t) item * (size_t) rows * (size_t) rank;
    const float* unary = unary_all + (size_t) item * (size_t) rows * (size_t) kTopK;
    const int32_t* tok = tok_all + (size_t) item * (size_t) rows * (size_t) kTopK;
    int32_t* out_tok = out_tok_all + (size_t) item * (size_t) out_stride;
    float* out_prob = out_prob_all + (size_t) item * (size_t) out_stride;
    const int32_t* draw_meta = draw_meta_all ? (draw_meta_all + (size_t) item * 8u) : nullptr;
    int32_t* out_q_ids = out_q_ids_all ? (out_q_ids_all + (size_t) item * (size_t) rows * (size_t) kTopK) : nullptr;
    float* out_q_p = out_q_p_all ? (out_q_p_all + (size_t) item * (size_t) rows * (size_t) kTopK) : nullptr;
    if (tid == 0) {
        int a = anchor_tok_all[item];
        if (a < 0 || (int64_t) a >= vocab_size) a = 0;
        prev = a;
    }
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        if constexpr (Q4) {
            vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) *
                      hp[(size_t) i * rank + tid];
        } else {
            vp[tid] = df2_bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
        }
        __syncthreads();
        for (int j = w * 2; j < w * 2 + 2; ++j) {
            const int t = tok[i * kTopK + j];
            const bool valid = t >= 0 && (int64_t) t < vocab_size;
            float acc = 0.0f;
            if (valid) {
                if constexpr (Q4) {
                    const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
                } else {
                    const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                    const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                        acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                    }
                }
            }
            acc = df2_wave_sum(acc);
            if (lane == 0) {
                float s = valid ? (unary[i * kTopK + j] * out_mult + acc) : -INFINITY;
                if (valid && softcap > 0.0f) s = softcap * tanhf(s / softcap);
                sc[j] = s;
            }
        }
        __syncthreads();
        if (tid == 0) {
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kTopK; ++j) {
                if (sc[j] > bv || (sc[j] == bv && tok[i * kTopK + j] < tok[i * kTopK + bj])) {
                    bv = sc[j];
                    bj = j;
                }
            }
            float z = 0.0f;
            for (int j = 0; j < kTopK; ++j) z += (sc[j] == -INFINITY) ? 0.0f : __expf(sc[j] - bv);
            const float draw_temp = draw_meta ? __int_as_float(draw_meta[0]) : 0.0f;
            int pick = bj;
            if (draw_temp > 0.0f) {
                const uint64_t seed =
                    (uint64_t) (uint32_t) draw_meta[1] | ((uint64_t) (uint32_t) draw_meta[2] << 32);
                const uint64_t counter =
                    (uint64_t) (uint32_t) draw_meta[3] | ((uint64_t) (uint32_t) draw_meta[4] << 32);
                const float inv_t = 1.0f / draw_temp;
                float qw[kTopK];
                float zt = 0.0f;
                for (int j = 0; j < kTopK; ++j) {
                    const float e = (sc[j] == -INFINITY) ? 0.0f : ((sc[j] == bv) ? 1.0f : __expf((sc[j] - bv) * inv_t));
                    qw[j] = e;
                    zt += e;
                }
                if (zt > 0.0f) {
                    const float inv_zt = 1.0f / zt;
                    const float u = df2_philox_uniform(seed, counter + (uint64_t) i);
                    float cum = 0.0f;
                    int chosen = -1;
                    int last_pos = bj;
                    for (int j = 0; j < kTopK; ++j) {
                        const float pj = qw[j] * inv_zt;
                        if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                        if (out_q_p) out_q_p[i * kTopK + j] = pj;
                        if (pj > 0.0f) {
                            last_pos = j;
                            cum += pj;
                            if (chosen < 0 && u < cum) chosen = j;
                        }
                    }
                    pick = (chosen >= 0) ? chosen : last_pos;
                } else {
                    for (int j = 0; j < kTopK; ++j) {
                        if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                        if (out_q_p) out_q_p[i * kTopK + j] = (j == bj) ? 1.0f : 0.0f;
                    }
                }
            }
            const int32_t tk = tok[i * kTopK + pick];
            out_tok[i] = tk;
            out_prob[i] = z > 0.0f ? 1.0f / z : 0.0f;
            prev = (tk >= 0 && (int64_t) tk < vocab_size) ? tk : 0;
        }
        __syncthreads();
    }
}

// Best-first B<=8 Lattice-DDTree bilinear selector + pre-order DFS renumbering (greedy T=0).
// Falls back to exact linear chain when draw_temp > 0, tree_temp <= 0, max_width <= 1, or rows < 2.
template <bool Q4>
__global__ void __launch_bounds__(256) select_tree_kernel(
    const float* hp, const float* unary, const int32_t* tok,
    const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb,
    int rank, int rows, int64_t vocab_size, float out_mult, float softcap,
    const int32_t* anchor_tok, int32_t* out_tok, float* out_prob,
    const int32_t* draw_meta, int32_t* out_q_ids, float* out_q_p,
    PolyTreeSpec* out_tree, float tree_temp, float depth_decay, int max_width) {
    poly_pdl_wait();
    poly_pdl_trigger();
    __shared__ float vp[256];
    __shared__ float sc[kTopK];
    __shared__ float cand_prob[8][kTopK];
    __shared__ uint8_t cand_used[8][kTopK];
    __shared__ int32_t raw_tok[8];
    __shared__ int8_t raw_par[8];
    __shared__ int8_t raw_dep[8];
    __shared__ int8_t raw_nch[8];
    __shared__ float raw_prob[8];
    __shared__ float raw_cond[8];
    __shared__ float top1_p[8];
    __shared__ int total_forks;
    __shared__ int expand_u;
    __shared__ int ch[8][8];
    __shared__ int ch_cnt[8];
    __shared__ int stk[8];
    __shared__ int dfs_to_raw[8];
    __shared__ int raw_to_dfs[8];

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const float draw_temp = draw_meta ? __int_as_float(draw_meta[0]) : 0.0f;
    const bool use_tree = (rows >= 2 && rows <= 7 && tree_temp > 0.0f && max_width >= 2 && draw_temp <= 0.0f);

    if (!use_tree) {
        if (tid == 0) {
            int a = *anchor_tok;
            if (a < 0 || (int64_t) a >= vocab_size) a = 0;
            raw_tok[0] = a;
            if (out_tree) fill_linear_poly_tree(*out_tree, rows + 1);
        }
        __syncthreads();
        for (int i = 0; i < rows; ++i) {
            const int prev = raw_tok[i];
            if constexpr (Q4) {
                vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) *
                          hp[(size_t) i * rank + tid];
            } else {
                vp[tid] = df2_bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
            }
            __syncthreads();
            for (int j = w * 2; j < w * 2 + 2; ++j) {
                const int t = tok[i * kTopK + j];
                const bool valid = t >= 0 && (int64_t) t < vocab_size;
                float acc = 0.0f;
                if (valid) {
                    if constexpr (Q4) {
                        const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
                    } else {
                        const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                        const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                            acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                        }
                    }
                }
                acc = df2_wave_sum(acc);
                if (lane == 0) {
                    float s = valid ? (unary[i * kTopK + j] * out_mult + acc) : -INFINITY;
                    if (valid && softcap > 0.0f) s = softcap * tanhf(s / softcap);
                    sc[j] = s;
                }
            }
            __syncthreads();
            if (tid == 0) {
                int bj = 0;
                float bv = sc[0];
                for (int j = 1; j < kTopK; ++j) {
                    if (sc[j] > bv || (sc[j] == bv && tok[i * kTopK + j] < tok[i * kTopK + bj])) {
                        bv = sc[j];
                        bj = j;
                    }
                }
                float z = 0.0f;
                for (int j = 0; j < kTopK; ++j) z += (sc[j] == -INFINITY) ? 0.0f : __expf(sc[j] - bv);
                int pick = bj;
                if (draw_temp > 0.0f) {
                    const uint64_t seed =
                        (uint64_t) (uint32_t) draw_meta[1] | ((uint64_t) (uint32_t) draw_meta[2] << 32);
                    const uint64_t counter =
                        (uint64_t) (uint32_t) draw_meta[3] | ((uint64_t) (uint32_t) draw_meta[4] << 32);
                    const float inv_t = 1.0f / draw_temp;
                    float qw[kTopK];
                    float zt = 0.0f;
                    for (int j = 0; j < kTopK; ++j) {
                        const float e = (sc[j] == -INFINITY) ? 0.0f : ((sc[j] == bv) ? 1.0f : __expf((sc[j] - bv) * inv_t));
                        qw[j] = e;
                        zt += e;
                    }
                    if (zt > 0.0f) {
                        const float inv_zt = 1.0f / zt;
                        const float u = df2_philox_uniform(seed, counter + (uint64_t) i);
                        float cum = 0.0f;
                        int chosen = -1;
                        int last_pos = bj;
                        for (int j = 0; j < kTopK; ++j) {
                            const float pj = qw[j] * inv_zt;
                            if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                            if (out_q_p) out_q_p[i * kTopK + j] = pj;
                            if (pj > 0.0f) {
                                last_pos = j;
                                cum += pj;
                                if (chosen < 0 && u < cum) chosen = j;
                            }
                        }
                        pick = (chosen >= 0) ? chosen : last_pos;
                    } else {
                        for (int j = 0; j < kTopK; ++j) {
                            if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                            if (out_q_p) out_q_p[i * kTopK + j] = (j == bj) ? 1.0f : 0.0f;
                        }
                    }
                }
                const int32_t tk = tok[i * kTopK + pick];
                out_tok[i] = tk;
                out_prob[i] = z > 0.0f ? 1.0f / z : 0.0f;
                if (i + 1 < 8) raw_tok[i + 1] = (tk >= 0 && (int64_t) tk < vocab_size) ? tk : 0;
            }
            __syncthreads();
        }
        return;
    }

    // Best-first Lattice-DDTree growth (1 root + `rows` drafted nodes, total n = rows + 1 <= 8)
    if (tid == 0) {
        int a = *anchor_tok;
        if (a < 0 || (int64_t) a >= vocab_size) a = 0;
        raw_tok[0] = a;
        raw_par[0] = (int8_t) -1;
        raw_dep[0] = (int8_t) 0;
        raw_nch[0] = (int8_t) 0;
        raw_prob[0] = 1.0f;
        raw_cond[0] = 1.0f;
        top1_p[0] = 1.0f;
        total_forks = 0;
        expand_u = 0;
    }
    __syncthreads();

    const float inv_tree_t = 1.0f / tree_temp;
    for (int step = 0; step < rows; ++step) {
        const int u = expand_u;
        if (u >= 0) {
            const int s = (int) raw_dep[u];
            const int prev = raw_tok[u];
            if constexpr (Q4) {
                vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) *
                          hp[(size_t) s * rank + tid];
            } else {
                vp[tid] = df2_bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) s * rank + tid];
            }
            __syncthreads();
            for (int j = w * 2; j < w * 2 + 2; ++j) {
                const int t = tok[s * kTopK + j];
                const bool valid = t >= 0 && (int64_t) t < vocab_size;
                float acc = 0.0f;
                if (valid) {
                    if constexpr (Q4) {
                        const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
                    } else {
                        const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                        const uint32_t uv[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            acc = fmaf(__uint_as_float(uv[e] << 16), vp[lane * 8 + e * 2], acc);
                            acc = fmaf(__uint_as_float(uv[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                        }
                    }
                }
                acc = df2_wave_sum(acc);
                if (lane == 0) {
                    float val = valid ? (unary[s * kTopK + j] * out_mult + acc) : -INFINITY;
                    if (valid && softcap > 0.0f) val = softcap * tanhf(val / softcap);
                    sc[j] = val;
                }
            }
            __syncthreads();
            if (tid == 0) {
                float bv = sc[0];
                for (int j = 1; j < kTopK; ++j) {
                    if (sc[j] > bv) bv = sc[j];
                }
                float sum_e = 0.0f;
                float ex[kTopK];
                for (int j = 0; j < kTopK; ++j) {
                    const float e = (sc[j] == -INFINITY) ? 0.0f : __expf((sc[j] - bv) * inv_tree_t);
                    ex[j] = e;
                    sum_e += e;
                }
                const float scale_p = (sum_e > 0.0f) ? ((raw_prob[u] * depth_decay) / sum_e) : 0.0f;
                top1_p[u] = (sum_e > 0.0f) ? (1.0f / sum_e) : 1.0f;
                for (int j = 0; j < kTopK; ++j) {
                    cand_prob[u][j] = (sc[j] == -INFINITY) ? -1.0f : (ex[j] * scale_p);
                    cand_used[u][j] = 0;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            // MoE-Coherent Entropy-Gated Tree Growth:
            // Primary path extensions (raw_nch == 0) score at full probability.
            // Sibling forks (raw_nch >= 1) expand the MoE unique-expert union, so they are gated on genuine
            // parent uncertainty (top1_p < 0.78), minimum conditional prob (>= 0.14), max 2 forks total, and
            // scored with a 0.65x MoE divergence factor. Confident rounds collapse cleanly to is_linear=1.
            constexpr float kForkParentCap = 0.78f;
            constexpr float kForkMinCond = 0.14f;
            constexpr float kForkPenalty = 0.65f;
            constexpr int kMaxForks = 2;
            int best_u = 0, best_c = 0;
            float best_score = -2.0f;
            float best_p = 0.0f;
            for (int ui = 0; ui <= step; ++ui) {
                if ((int) raw_dep[ui] >= rows || (int) raw_nch[ui] >= max_width) continue;
                const bool is_fork = (raw_nch[ui] > 0);
                if (is_fork && (total_forks >= kMaxForks || top1_p[ui] >= kForkParentCap)) continue;
                const float min_p = is_fork ? (kForkMinCond * raw_prob[ui] * depth_decay) : -1.0f;
                for (int j = 0; j < kTopK; ++j) {
                    if (cand_used[ui][j]) continue;
                    const float p = cand_prob[ui][j];
                    if (is_fork && p < min_p) continue;
                    const float sc_rank = is_fork ? (p * kForkPenalty) : p;
                    if (sc_rank > best_score) {
                        best_score = sc_rank;
                        best_p = p;
                        best_u = ui;
                        best_c = j;
                    }
                }
            }
            // Fallback if entropy gate filtered every fork and no primary leaf remained
            if (best_score < -1.5f) {
                for (int ui = 0; ui <= step; ++ui) {
                    if ((int) raw_dep[ui] >= rows || (int) raw_nch[ui] >= max_width) continue;
                    for (int j = 0; j < kTopK; ++j) {
                        if (cand_used[ui][j]) continue;
                        const float p = cand_prob[ui][j];
                        if (p > best_score) {
                            best_score = p;
                            best_p = p;
                            best_u = ui;
                            best_c = j;
                        }
                    }
                }
            }
            const int v = step + 1;
            const int s_par = (int) raw_dep[best_u];
            cand_used[best_u][best_c] = 1;
            if (raw_nch[best_u] > 0) ++total_forks;
            raw_nch[best_u]++;
            int32_t tk = tok[s_par * kTopK + best_c];
            if (tk < 0 || (int64_t) tk >= vocab_size) tk = 0;
            raw_tok[v] = tk;
            raw_par[v] = (int8_t) best_u;
            raw_dep[v] = (int8_t) (s_par + 1);
            raw_nch[v] = (int8_t) 0;
            raw_prob[v] = best_p > 0.0f ? best_p : 0.0f;
            const float denom = raw_prob[best_u] * depth_decay;
            raw_cond[v] = (best_p > 0.0f && denom > 0.0f) ? fminf(1.0f, best_p / denom) : 0.0f;
            top1_p[v] = 1.0f;
            expand_u = ((int) raw_dep[v] < rows && step + 1 < rows) ? v : -1;
        }
        __syncthreads();
    }

    // Pre-order DFS renumbering (highest-prob child first) + populate PolyTreeSpec
    if (tid == 0) {
        const int n_nodes = rows + 1;
        for (int i = 0; i < 8; ++i) ch_cnt[i] = 0;
        for (int r = 1; r < n_nodes; ++r) {
            const int p = (int) raw_par[r];
            ch[p][ch_cnt[p]++] = r;
        }
        int top = 0, n_dfs = 0;
        stk[top++] = 0;
        while (top > 0) {
            const int r = stk[--top];
            raw_to_dfs[r] = n_dfs;
            dfs_to_raw[n_dfs] = r;
            ++n_dfs;
            for (int i = ch_cnt[r] - 1; i >= 0; --i) stk[top++] = ch[r][i];
        }
        if (out_tree) {
            out_tree->n = (int8_t) n_nodes;
            for (int i = 0; i < 6; ++i) out_tree->_pad[i] = 0;
            int next_bslot = 0;
            int is_lin = 1;
            for (int b = 0; b < 8; ++b) {
                if (b >= n_nodes) {
                    out_tree->parent[b] = (int8_t) -1;
                    out_tree->depth[b] = (int8_t) 0;
                    out_tree->branch_slot[b] = (int8_t) -1;
                    out_tree->mask[b] = 0u;
                    for (int d = 0; d < 8; ++d) out_tree->anc[b][d] = 0;
                    for (int k = 0; k < 3; ++k) out_tree->gdn_anc[b][k] = (int8_t) -1;
                    for (int k = 0; k < 3; ++k) out_tree->ple_anc[b][k] = (int8_t) -1;
                    continue;
                }
                const int r = dfs_to_raw[b];
                if (b > 0) {
                    out_tok[b - 1] = raw_tok[r];
                    out_prob[b - 1] = raw_prob[r];
                }
                const int8_t par = (b == 0) ? (int8_t) -1 : (int8_t) raw_to_dfs[(int) raw_par[r]];
                const int8_t dep = raw_dep[r];
                out_tree->parent[b] = par;
                out_tree->depth[b] = dep;
                if (b > 0 && par != b - 1) is_lin = 0;
                out_tree->branch_slot[b] = (ch_cnt[r] >= 2) ? (int8_t) (next_bslot++) : (int8_t) -1;
                if (b == 0) {
                    out_tree->mask[0] = 1u;
                    out_tree->anc[0][0] = 0;
                    for (int d = 1; d < 8; ++d) out_tree->anc[0][d] = 0;
                } else {
                    out_tree->mask[b] = (uint16_t) (out_tree->mask[(int) par] | (1u << b));
                    for (int d = 0; d < dep; ++d) out_tree->anc[b][d] = out_tree->anc[(int) par][d];
                    out_tree->anc[b][(int) dep] = (int8_t) b;
                    for (int d = dep + 1; d < 8; ++d) out_tree->anc[b][d] = 0;
                }
                out_tree->gdn_anc[b][0] = (dep >= 3) ? out_tree->anc[b][dep - 3] : (int8_t) (dep - 3);
                out_tree->gdn_anc[b][1] = (dep >= 2) ? out_tree->anc[b][dep - 2] : (int8_t) (dep - 2);
                out_tree->gdn_anc[b][2] = (dep >= 1) ? out_tree->anc[b][dep - 1] : (int8_t) (dep - 1);
                out_tree->ple_anc[b][0] = (dep >= 9) ? out_tree->anc[b][dep - 9] : (int8_t) (dep - 9);
                out_tree->ple_anc[b][1] = (dep >= 6) ? out_tree->anc[b][dep - 6] : (int8_t) (dep - 6);
                out_tree->ple_anc[b][2] = (dep >= 3) ? out_tree->anc[b][dep - 3] : (int8_t) (dep - 3);
            }
            out_tree->is_linear = (int8_t) is_lin;
            if (is_lin) {
                for (int b = 1; b < n_nodes; ++b) out_prob[b - 1] = raw_cond[dfs_to_raw[b]];
            }
        } else {
            for (int b = 1; b < n_nodes; ++b) {
                const int r = dfs_to_raw[b];
                out_tok[b - 1] = raw_tok[r];
                out_prob[b - 1] = raw_prob[r];
            }
        }
    }
}

// ============================================================================
// Minimal zero-dependency JSON parser for config.json + safetensors header
// ============================================================================

struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    int64_t i64 = 0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != kObj) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    bool parse(JsonVal& out, std::string& err) {
        if (!parse_val(out, err)) return false;
        skip_ws();
        if (i_ != s_.size()) {
            err = "unexpected trailing characters in JSON";
            return false;
        }
        return true;
    }

private:
    const std::string& s_;
    size_t i_ = 0;

    void skip_ws() {
        while (i_ < s_.size() && std::isspace((unsigned char) s_[i_])) ++i_;
    }

    bool parse_str(std::string& out, std::string& err) {
        skip_ws();
        if (i_ >= s_.size() || s_[i_] != '"') {
            err = "expected '\"'";
            return false;
        }
        ++i_;
        out.clear();
        while (i_ < s_.size() && s_[i_] != '"') {
            if (s_[i_] == '\\') {
                ++i_;
                if (i_ >= s_.size()) {
                    err = "unterminated escape";
                    return false;
                }
                const char c = s_[i_++];
                switch (c) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u':
                    if (i_ + 4 > s_.size()) {
                        err = "short \\u escape";
                        return false;
                    }
                    // keep ASCII range or placeholder
                    {
                        unsigned cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s_[i_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (unsigned) (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned) (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned) (h - 'A' + 10);
                        }
                        if (cp < 0x80u) out.push_back((char) cp);
                        else out.push_back('?');
                    }
                    break;
                default: out.push_back(c); break;
                }
            } else {
                out.push_back(s_[i_++]);
            }
        }
        if (i_ >= s_.size()) {
            err = "unterminated string";
            return false;
        }
        ++i_;
        return true;
    }

    bool parse_val(JsonVal& out, std::string& err) {
        skip_ws();
        if (i_ >= s_.size()) {
            err = "unexpected EOF";
            return false;
        }
        const char c = s_[i_];
        if (c == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str, err);
        }
        if (c == '{') {
            ++i_;
            out.type = JsonVal::kObj;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == '}') {
                ++i_;
                return true;
            }
            while (true) {
                std::string k;
                if (!parse_str(k, err)) return false;
                skip_ws();
                if (i_ >= s_.size() || s_[i_] != ':') {
                    err = "expected ':'";
                    return false;
                }
                ++i_;
                JsonVal v;
                if (!parse_val(v, err)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ >= s_.size() || s_[i_] != '}') {
                    err = "expected '}'";
                    return false;
                }
                ++i_;
                return true;
            }
        }
        if (c == '[') {
            ++i_;
            out.type = JsonVal::kArr;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ']') {
                ++i_;
                return true;
            }
            while (true) {
                JsonVal v;
                if (!parse_val(v, err)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ >= s_.size() || s_[i_] != ']') {
                    err = "expected ']'";
                    return false;
                }
                ++i_;
                return true;
            }
        }
        if (s_.compare(i_, 4, "true") == 0) {
            i_ += 4;
            out.type = JsonVal::kBool;
            out.b = true;
            return true;
        }
        if (s_.compare(i_, 5, "false") == 0) {
            i_ += 5;
            out.type = JsonVal::kBool;
            out.b = false;
            return true;
        }
        if (s_.compare(i_, 4, "null") == 0) {
            i_ += 4;
            out.type = JsonVal::kNull;
            return true;
        }
        // number
        const char* start = s_.c_str() + i_;
        char* end = nullptr;
        const double d = std::strtod(start, &end);
        if (end == start) {
            err = "unexpected token in JSON";
            return false;
        }
        out.type = JsonVal::kNum;
        out.num = d;
        char* iend = nullptr;
        const long long iv = std::strtoll(start, &iend, 10);
        out.i64 = (iend == end) ? (int64_t) iv : (int64_t) std::llround(d);
        i_ = (size_t) (end - s_.c_str());
        return true;
    }
};

struct SafeTensorsFile {
    struct Entry {
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t begin = 0, end = 0;
        int64_t elements() const {
            int64_t n = 1;
            for (int64_t d : shape) n *= d;
            return n;
        }
    };
    std::string path;
    uint64_t data_base = 0, file_size = 0;
    std::unordered_map<std::string, Entry> tensors;

    bool open(const std::string& p, std::string& err) {
        path = p;
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) {
            err = "dflash2_poly: cannot open " + p;
            return false;
        }
        file_size = (uint64_t) f.tellg();
        if (file_size < 16) {
            err = "dflash2_poly: truncated safetensors file " + p;
            return false;
        }
        f.seekg(0);
        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (64ULL << 20) || 8 + hdr_len > file_size) {
            err = "dflash2_poly: invalid safetensors header length in " + p;
            return false;
        }
        data_base = 8 + hdr_len;
        std::string hdr((size_t) hdr_len, '\0');
        f.read(hdr.data(), (std::streamsize) hdr_len);
        if (!f) {
            err = "dflash2_poly: truncated safetensors header in " + p;
            return false;
        }
        JsonVal root;
        std::string jerr;
        if (!JsonParser(hdr).parse(root, jerr) || root.type != JsonVal::kObj) {
            err = "dflash2_poly: malformed safetensors JSON (" + jerr + ")";
            return false;
        }
        struct Span {
            uint64_t begin, end;
            std::string name;
        };
        std::vector<Span> spans;
        spans.reserve(root.obj.size());
        const uint64_t payload_avail = file_size - data_base;
        auto dtype_elem_bytes = [](const std::string& dt) -> uint64_t {
            if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") return 2u;
            if (dt == "F32" || dt == "I32" || dt == "U32") return 4u;
            if (dt == "F64" || dt == "I64" || dt == "U64") return 8u;
            if (dt == "I8" || dt == "U8" || dt == "BOOL" || dt == "F8_E4M3" || dt == "F8_E5M2") return 1u;
            return 0u;
        };
        for (const auto& [k, v] : root.obj) {
            if (k == "__metadata__") continue;
            if (v.type != JsonVal::kObj) continue;
            Entry e;
            const JsonVal* dt = v.get("dtype");
            const JsonVal* sh = v.get("shape");
            const JsonVal* off = v.get("data_offsets");
            if (!dt || dt->type != JsonVal::kStr || !sh || sh->type != JsonVal::kArr || !off ||
                off->type != JsonVal::kArr || off->arr.size() != 2 || off->arr[0].type != JsonVal::kNum ||
                off->arr[1].type != JsonVal::kNum || off->arr[0].i64 < 0 || off->arr[1].i64 < 0) {
                err = "dflash2_poly: bad tensor metadata for " + k;
                return false;
            }
            e.dtype = dt->str;
            uint64_t elems = 1;
            for (const auto& d : sh->arr) {
                if (d.type != JsonVal::kNum || d.i64 < 0) {
                    err = "dflash2_poly: negative or non-numeric shape dimension for " + k;
                    return false;
                }
                const uint64_t ud = (uint64_t) d.i64;
                if (ud > 0 && elems > (UINT64_MAX / ud)) {
                    err = "dflash2_poly: shape overflow for tensor " + k;
                    return false;
                }
                elems *= ud;
                e.shape.push_back(d.i64);
            }
            e.begin = (uint64_t) off->arr[0].i64;
            e.end = (uint64_t) off->arr[1].i64;
            if (e.end < e.begin || e.end > payload_avail) {
                err = "dflash2_poly: out-of-bounds offset for tensor " + k;
                return false;
            }
            const uint64_t eb = dtype_elem_bytes(e.dtype);
            if (eb > 0) {
                if (elems > (UINT64_MAX / eb) || elems * eb != (e.end - e.begin)) {
                    err = "dflash2_poly: byte length mismatch for tensor " + k;
                    return false;
                }
            }
            spans.push_back(Span{e.begin, e.end, k});
            tensors.emplace(k, std::move(e));
        }
        std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
            return a.begin != b.begin ? a.begin < b.begin : a.end < b.end;
        });
        for (size_t i = 1; i < spans.size(); ++i) {
            if (spans[i].begin < spans[i - 1].end) {
                err = "dflash2_poly: overlapping tensor byte ranges ('" + spans[i - 1].name + "' and '" +
                      spans[i].name + "') in " + p;
                return false;
            }
        }
        return true;
    }

    const Entry* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    bool read_into(std::ifstream& f, const Entry& e, std::vector<uint8_t>& buf, std::string& err) const {
        const size_t n = (size_t) (e.end - e.begin);
        buf.resize(n);
        f.seekg((std::streamoff) (data_base + e.begin));
        if (n > 0) f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) n);
        if (!f) {
            err = "dflash2_poly: failed reading tensor payload from " + path;
            return false;
        }
        return true;
    }
};

// Runtime hardware capability checks (cached per process)
bool cuda_sm80_or_newer(int dev) {
#if defined(__HIPCC__)
    (void) dev;
    return false;
#else
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return major >= 8;
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
bool hip_is_gfx11_wmma(int dev) {
    cudaDeviceProp p{};
    return cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
           strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName);
}
bool hip_is_rdna34(int dev) {
    cudaDeviceProp p{};
    return cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
           (strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ||
            strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName));
}
#endif

struct Df2PdlScope {
    bool prev_poly = false;
#if !defined(__HIPCC__)
    bool prev_kern = false;
#endif
    explicit Df2PdlScope(bool on) {
        prev_poly = poly_pdl_scope();
        poly_pdl_scope() = on;
#if !defined(__HIPCC__)
        prev_kern = strata::kernels::pdl_scope();
        if (on) strata::kernels::pdl_scope() = true;
#endif
    }
    ~Df2PdlScope() {
        poly_pdl_scope() = prev_poly;
#if !defined(__HIPCC__)
        strata::kernels::pdl_scope() = prev_kern;
#endif
    }
};

}  // namespace

// ============================================================================
// DFlash2Drafter::Impl
// ============================================================================

struct DFlash2Drafter::Impl {
    struct MatSlot {
        size_t off = 0;
        int n_out = 0;
        int n_in = 0;
        WeightQuant fmt = WeightQuant::kQ4_0;
    };

    struct LayerWeights {
        MatSlot q_proj, k_proj, v_proj, o_proj;
        MatSlot gate_proj, up_proj, down_proj;
        MatSlot attn_conv_proj, mlp_conv_proj;
        const float* input_norm = nullptr;
        const float* post_attn_norm = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* attn_conv_base = nullptr;   // [2][2][N]
        const float* mlp_conv_base = nullptr;    // [2][2][N]
    };

    struct CtxBatch {
        static constexpr int kB = 64;
        static constexpr int kBFast = 512;
        static constexpr int kBNv4 = 512;
        int cap = kB;
        int32_t* pos = nullptr;
        float* rt = nullptr;
        uint8_t* xqc = nullptr;
        float* xdc = nullptr;
        float* fcy = nullptr;
        float* hctx = nullptr;
        float* kc = nullptr;
        float* vc = nullptr;
        float* nv4_kv_tmp = nullptr;
    };

#if defined(STRATA_DF2_HAS_CUBLAS)
    struct CtxCublasScratch {
        static constexpr int kMaxM = 1024;
        static constexpr int kTileRows = 2048;
        void* base = nullptr;
        size_t bytes = 0;
        int max_m = 0;
        int tile_rows = 0;
        uint16_t* x_bf16 = nullptr;
        uint16_t* w_bf16 = nullptr;
        float* fcy = nullptr;
        float* kc = nullptr;
        float* vc = nullptr;
        int32_t* pos = nullptr;
        float* rt = nullptr;
    };
#endif

    struct SlotRing {
        float* kring[8] = {};
        float* vring[8] = {};
        uint16_t* kring_b[8] = {};
        uint16_t* vring_b[8] = {};
        int64_t* tag = nullptr;
        int32_t epoch = 0;
        bool owned = false;      // slot 0 aliases primary ring; slots >= 1 own their GPU allocations
        bool allocated = false;  // lazy slots 1..kMaxSlotRings-1 start false until ensure_slot_ring()
    };

    struct BatchSlotsWork {
        static constexpr int kMaxS = DFlash2Drafter::kMaxBatchSlots;
        static constexpr int kLegacyS = kLegacyBatchSlots;
        static constexpr int kOutStride = 16;

        int cap_slots = 0;
        int max_ctx = 0;
        int max_blk = 0;
        int max_head = 0;
        int head_chunk = 0;
        size_t part_floats = 0;
        size_t vram_bytes = 0;
        bool wide_mode = false;

        // Dynamic metadata layout (int32 word offsets into h_meta / m_meta / d_meta):
        int off_ctx_pos = 0;
        int off_blk_pos = 0;
        int off_blk_tok = 0;
        int off_anchor_tok = 0;
        int off_anchor_pos = 0;
        int off_epoch = 0;
        int off_draw_meta = 0;
        int off_row_slot = 0;
        int meta_words = 0;

        int32_t* d_meta = nullptr;
        int32_t* h_meta = nullptr;
        int32_t* m_meta = nullptr;
        int32_t* h_out = nullptr;
        int32_t* out_tok = nullptr;
        float* out_prob = nullptr;
        // Lazily allocated mapped buffers for batch Leviathan stochastic sampling (0 B when unused).
        int32_t* h_q_ids = nullptr;
        int32_t* d_q_ids = nullptr;
        float* h_q_p = nullptr;
        float* d_q_p = nullptr;
        size_t lev_q_elems = 0;
        float* h_anchor_embs = nullptr;   // mapped host [cap_slots][N] for kHostFn
        float* m_anchor_embs = nullptr;   // device alias
        Df2LayerDescPair* d_descs = nullptr;   // device [num_layers] (wide indirect mode only)
        Df2LayerDescPair* h_descs = nullptr;   // pinned host [num_layers] (wide indirect mode only)

        float* taps = nullptr;            // [max_ctx][n_taps * N]
        float* rt_ctx = nullptr;          // [max_ctx * 128]
        float* rt_blk = nullptr;          // [max_blk * 128]
        uint8_t* xqc = nullptr;
        float* xdc = nullptr;
        float* fcy = nullptr;
        float* hctx = nullptr;
        float* kc = nullptr;
        float* vc = nullptr;
        float* nv4_kv_tmp = nullptr;

        float* h = nullptr;
        float* xn = nullptr;
        float* xc = nullptr;
        float* dyn = nullptr;
        float* q = nullptr;
        float* qn = nullptr;
        float* k = nullptr;
        float* v = nullptr;
        float* kblk = nullptr;
        float* ao = nullptr;
        float* o = nullptr;
        float* gate = nullptr;
        float* up = nullptr;
        float* swi = nullptr;
        float* mlp = nullptr;
        float* part = nullptr;
        float* fn = nullptr;
        float* fn_draft = nullptr;
        uint8_t* xqp = nullptr;
        float* xdp = nullptr;
        uint8_t* xq_head = nullptr;
        uint8_t* xil_head = nullptr;
        void* q4_act = nullptr;
        void* screen_scratch = nullptr;
        float* logits = nullptr;
        uint32_t* topscratch = nullptr;
        float* topval = nullptr;
        int32_t* toptok = nullptr;
        float* hsel = nullptr;

        struct GraphEntry {
            int n_slots = 0;
            int nd = 0;
            int total_ctx = -1;
            bool indirect = false;
            bool batch_leviathan = false;
            int slots[kMaxS] = {};
            cudaGraphExec_t exec = nullptr;
        };
        std::vector<GraphEntry> graphs;
    };

    int batch_bctx_stride = 0;

    Config cfg;
    WeightQuant wquant = WeightQuant::kQ4_0;
    bool cb_q4 = false;
    bool head_q4 = false;
    bool head_screen = false;
    bool loaded = false;
    bool bound_embed = false;
    bool bound_head = false;
    bool graphs_on = true;
    int device = -1;
    int sm_count = 0;
    uint64_t vram = 0;
    int ndraft = 7;

    // Weight arena
    uint8_t* blob = nullptr;
    MatSlot fc_w;
    MatSlot sel_proj_w;
    df2_nvfp4_detail::Df2Nvfp4State* nv4 = nullptr;
    float* nv4_ctx_kv_tmp = nullptr;
    const float* hidden_norm = nullptr;
    const float* final_norm = nullptr;
    const uint16_t* pred_cb = nullptr;   // BF16 or Q4_0 raw bytes
    const uint16_t* succ_cb = nullptr;
    std::vector<LayerWeights> layers;

    // Target bindings
    enum class EmbedKind { kNone, kDeviceBuf, kCallback, kHostFn };
    EmbedKind embed_kind = EmbedKind::kNone;
    const void* tok_embd_dev = nullptr;
    uint32_t tok_embd_type = 0;
    int64_t tok_embd_vocab = 0;
    EmbedFn embed_fn;
    HostEmbedFn host_embed_fn;
    float* mask_emb_dev = nullptr;
    float* h_anchor_emb = nullptr;   // mapped host
    float* m_anchor_emb = nullptr;   // device alias

    const void* head_w = nullptr;
    uint32_t head_type = 0;
    int64_t n_dvocab = 0;
    float head_scale = 1.0f;
    HeadGemmFn head_gemm_fn;
    int32_t* dvocab = nullptr;       // owned if draft_vocab provided
    uint8_t* dhead = nullptr;        // owned if draft_vocab provided (non-Q4 path)
    void* q4_head = nullptr;         // owned if head_q4 enabled (planar Q4_0 draft LM head)
    void* q4_act = nullptr;          // owned if head_q4 enabled (planar Q8_0 activation scratch)
    void* screen_table = nullptr;    // owned or borrowed if head_screen enabled (2-bit bit-plane shortlist table)
    bool screen_table_owned = false;
    const void* ext_screen_table = nullptr;   // optional externally owned table set via set_shared_screen_table()
    void* screen_scratch = nullptr;  // owned if head_screen enabled (per-tile top candidates scratch)
    uint64_t head_vram = 0;          // bytes owned by current bind_head() (subtracted on rebind)

    // Streams, events, graphs
    cudaStream_t cs = nullptr;
    cudaStream_t cs2 = nullptr;
    cudaStream_t early = nullptr;
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join = nullptr;
    cudaEvent_t ev_hs[2] = {};
    cudaEvent_t ev_ctx[8] = {};
    cudaEvent_t early_done = nullptr;
    cudaEvent_t ev_a = nullptr;
    cudaEvent_t ev_b = nullptr;
    bool fork_active = false;
    bool timing = false;
    bool ctx_pending = false;
    bool early_inflight = false;
    bool draft_waited_early = false;
    bool launched = false;
    bool last_draw_active = false;
    int64_t last_draw_pos = -1;
    int32_t last_draw_anchor = -1;
    Clock::time_point launch_t0{};

    // Graphs: exec[0] = n_new==0 (block only), exec[1..meta_half()] = context(n_new) + block
    // exec_ctx[1..kLandingRows] = early context commit only (on `early` stream for `landing`)
    // exec_mega = n_new==0 mega-graph variant (device d_meta already populated by verify-tail kernel)
    cudaGraphExec_t exec[kMaxBlockRows + 1] = {};
    cudaGraphExec_t exec_ctx[kLandingRows + 1] = {};
    cudaGraphExec_t exec_mega = nullptr;
    cudaGraphExec_t exec_chain = nullptr;
    const float* graph_taps = nullptr;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && \
    !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    Df2SlotSliceState slice_state{};
    uint8_t solo0_graph_slice_tier = kDf2SliceTierFull;

    bool screen_slice_eligible() const noexcept {
        return cuda_detail::cuda_autotune_enabled() &&
               STRATA_CUDA_TIER_BOOL("df2_screen_slice") &&
               head_screen && screen_table != nullptr &&
               n_dvocab == kDf2SliceQwen4Vocab &&
               dvocab == nullptr &&
               cfg.hidden_size == 2048 &&
               cfg.mask_token_id == kDf2SliceQwen4MaskTok &&
               active_slot == 0;
    }

    uint8_t resolved_solo_screen_slice_tier() const noexcept {
        if (!screen_slice_eligible()) return kDf2SliceTierFull;
        const uint8_t t = slice_state.tier;
        return (t == kDf2SliceTierEnCode || t == kDf2SliceTierEnZh) ? t : kDf2SliceTierFull;
    }

    void sync_solo_graph_slice_tier() {
        const uint8_t cur = resolved_solo_screen_slice_tier();
        if (solo0_graph_slice_tier != cur) {
            if (cs) (void) cudaStreamSynchronize(cs);
            drop_graphs();
            if (timing && screen_slice_eligible()) {
                std::fprintf(stderr, "dflash2_poly: head_slice tier %u -> %u\n",
                             (unsigned) solo0_graph_slice_tier, (unsigned) cur);
            }
            solo0_graph_slice_tier = cur;
        }
    }
#endif

    // Device scratch & ring buffers
    // Dynamic solo d_meta layout (mh = meta_half() = 8 for block_size <= 8, 16 for block_size <= 16):
    //   [0 .. mh-1]       context positions (up to mh)
    //   [mh .. 2*mh-1]    block positions (up to mh)
    //   [2*mh]            anchor token id
    //   [2*mh + 1]        anchor position `s`
    //   [2*mh + 2]        ring epoch
    //   [2*mh + 3..+7]    Leviathan draw_temp bits, Philox seed (lo, hi), counter (lo, hi)
    //   [2*mh + 8..+7+mh] block token ids (anchor, mask, ..., mask)
    int meta_half() const noexcept { return cfg.block_size > 8 ? 16 : 8; }
    int max_drafts_for_cfg() const noexcept { return meta_half() - 1; }
    int meta_blk_off() const noexcept { return meta_half(); }
    int meta_anc_off() const noexcept { return 2 * meta_half(); }
    int meta_s_off() const noexcept { return 2 * meta_half() + 1; }
    int meta_ep_off() const noexcept { return 2 * meta_half() + 2; }
    int meta_draw_off() const noexcept { return 2 * meta_half() + 3; }
    int meta_tok_off() const noexcept { return 2 * meta_half() + 8; }
    int meta_ints() const noexcept { return cfg.block_size > 8 ? 64 : 32; }
    int part_q_stride() const noexcept { return cfg.block_size > 8 ? 64 : 32; }

    int32_t* d_meta = nullptr;
    int32_t* h_meta = nullptr;   // mapped host
    int32_t* m_meta = nullptr;   // device alias
    int32_t* d_meta_early = nullptr;
    int32_t* h_meta_early = nullptr;
    int32_t* m_meta_early = nullptr;
    int32_t* h_out = nullptr;    // mapped host: [0..15] tokens, [16..31] probs, [32..143] q_ids, [144..255] q_p
    int32_t* out_tok = nullptr;  // device alias
    float* out_prob = nullptr;   // device alias
    int32_t* out_q_ids = nullptr;  // device alias [kMaxDrafts * kTopK]
    float* out_q_p = nullptr;      // device alias [kMaxDrafts * kTopK]
    PolyTreeSpec* h_tree = nullptr; // mapped pinned PolyTreeSpec (160 B)
    PolyTreeSpec* d_tree = nullptr; // device alias
    bool tree_on = false;
    float tree_temp = 1.0f;
    float tree_decay = 0.96f;
    int tree_width = 4;

    float* landing = nullptr;           // [kLandingRows][n_taps * N]
    float* batch_landing_dev = nullptr; // lazily allocated [batch_landing_cap][n_taps * N] for batch verify
    int batch_landing_cap = 0;
    float* kring[8] = {};
    float* vring[8] = {};
    uint16_t* kring_b[8] = {};
    uint16_t* vring_b[8] = {};
    uint16_t* spec_k_b[8] = {};  // [n_spec][num_kv_heads][kHd] BF16 scratch for 2-block chained DFlash2 (70 KB total)
    uint16_t* spec_v_b[8] = {};
    float* spec_k_f[8] = {};     // FP32 fallback for pre-sm80 / HIP
    float* spec_v_f[8] = {};
    bool kv_bf16 = false;
    bool chain_on = true;        // Wave 2A: 2-block self-speculative chained DFlash2 (STRATA_POLY_DF2_CHAIN=0 disables)
    int64_t* tag = nullptr;      // [kRing]
    int32_t epoch = 0;

    double* rope_inv = nullptr;  // [64]
    float* rt_ctx = nullptr;     // [kMaxRows * 128]
    float* rt_blk = nullptr;     // rt_ctx + kMaxRows * 128

    // Planar Q8 activations for drafter GEMMs + Q8_1 for target LM head
    uint8_t* xq_head = nullptr;
    uint8_t* xil_head = nullptr;
    uint8_t* xqp = nullptr;
    float* xdp = nullptr;
    uint8_t* xqc = nullptr;
    float* xdc = nullptr;

    // Intermediate float buffers
    float *fcy = nullptr, *hctx = nullptr, *kc = nullptr, *vc = nullptr;
    float *h = nullptr, *xn = nullptr, *xc = nullptr, *dyn = nullptr;
    float *q = nullptr, *qn = nullptr, *k = nullptr, *v = nullptr, *kblk = nullptr;
    float *ao = nullptr, *o = nullptr, *gate = nullptr, *up = nullptr, *swi = nullptr, *mlp = nullptr;
    float *part = nullptr, *fn = nullptr;
    float* q4_sk_part = nullptr;
    size_t q4_sk_part_elems = 0;
    size_t part_floats = 0;
    float *logits = nullptr, *topval = nullptr, *hsel = nullptr;
    int32_t* toptok = nullptr;
    uint32_t* topscratch = nullptr;

    CtxBatch* ctx_batch = nullptr;
#if defined(STRATA_DF2_HAS_CUBLAS)
    cublasHandle_t ctx_cublas = nullptr;
    CtxCublasScratch ctx_cublas_scratch{};
#endif
    std::vector<SlotRing> slot_rings;
    int active_slot = 0;
    int graph_slot = 0;
    BatchSlotsWork* batch_work = nullptr;

    // Hardware & opt-in optimization flags
    bool sm80 = false;
    mutable bool batch_tc_preloaded = false;
    bool attn_tc = false;
    bool gemm_tc = false;
    bool sm120_96g_hw = false;
    bool fork_default = true;
    bool pdl_on = false;       ///< opt-in STRATA_POLY_DF2_PDL=1: programmatic dependent launch inside DF2 graphs (sm_90+)
    bool fused_topk = false;   ///< opt-in STRATA_POLY_DF2_FUSED_TOPK=1: fused Q4_0 draft head GEMV + per-CTA top-16
    bool q4_variant_explicit = false;
    int q4_variant = 17;
    int q8_tune = 1;
#if defined(__HIP_PLATFORM_AMD__)
    bool hip_wmma = false;
    bool hip_rdna34 = false;
    int hip_wmma_gemm_min_cols = 9;
#endif

    void drop_graphs(bool drop_early = false) {
        for (auto& e : exec) {
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
        if (exec_mega) {
            cudaGraphExecDestroy(exec_mega);
            exec_mega = nullptr;
        }
        if (exec_chain) {
            cudaGraphExecDestroy(exec_chain);
            exec_chain = nullptr;
        }
        if (drop_early) {
            if (early) cudaStreamSynchronize(early);
            early_inflight = false;
            draft_waited_early = false;
            for (auto& e : exec_ctx) {
                if (e) {
                    cudaGraphExecDestroy(e);
                    e = nullptr;
                }
            }
        }
        if (batch_work) {
            for (auto& ge : batch_work->graphs) {
                if (ge.exec) {
                    cudaGraphExecDestroy(ge.exec);
                    ge.exec = nullptr;
                }
            }
            batch_work->graphs.clear();
        }
        graph_taps = nullptr;
    }

    void free_batch_work() {
        if (!batch_work) return;
        auto* bw = batch_work;
        batch_work = nullptr;
        for (auto& ge : bw->graphs) {
            if (ge.exec) cudaGraphExecDestroy(ge.exec);
        }
        auto fr = [](void* p) {
            if (p) cudaFree(p);
        };
        fr(bw->d_meta);
        if (bw->h_meta) cudaFreeHost(bw->h_meta);
        if (bw->h_out) cudaFreeHost(bw->h_out);
        if (bw->h_q_ids) cudaFreeHost(bw->h_q_ids);
        if (bw->h_q_p) cudaFreeHost(bw->h_q_p);
        if (bw->h_anchor_embs) cudaFreeHost(bw->h_anchor_embs);
        fr(bw->d_descs);
        if (bw->h_descs) cudaFreeHost(bw->h_descs);
        fr(bw->taps);
        fr(bw->rt_ctx);
        fr(bw->rt_blk);
        fr(bw->xqc);
        fr(bw->xdc);
        fr(bw->fcy);
        fr(bw->hctx);
        fr(bw->kc);
        fr(bw->vc);
        fr(bw->nv4_kv_tmp);
        fr(bw->h);
        fr(bw->xn);
        fr(bw->xc);
        fr(bw->dyn);
        fr(bw->q);
        fr(bw->qn);
        fr(bw->k);
        fr(bw->v);
        fr(bw->kblk);
        fr(bw->ao);
        fr(bw->o);
        fr(bw->gate);
        fr(bw->up);
        fr(bw->swi);
        fr(bw->mlp);
        fr(bw->part);
        fr(bw->fn);
        fr(bw->fn_draft);
        fr(bw->xqp);
        fr(bw->xdp);
        fr(bw->xq_head);
        fr(bw->xil_head);
        fr(bw->q4_act);
        fr(bw->screen_scratch);
        fr(bw->logits);
        fr(bw->topscratch);
        fr(bw->topval);
        fr(bw->toptok);
        fr(bw->hsel);
        delete bw;
    }

    void free_slot_rings() {
        auto fr = [](void* p) {
            if (p) cudaFree(p);
        };
        for (auto& sr : slot_rings) {
            if (!sr.owned || !sr.allocated) continue;
            for (int l = 0; l < 8; ++l) {
                fr(sr.kring[l]);
                fr(sr.vring[l]);
                fr(sr.kring_b[l]);
                fr(sr.vring_b[l]);
            }
            fr(sr.tag);
        }
        slot_rings.clear();
        active_slot = 0;
        graph_slot = 0;
    }

    SlotRing make_primary_ring() const {
        SlotRing sr{};
        for (int l = 0; l < 8; ++l) {
            sr.kring[l] = kring[l];
            sr.vring[l] = vring[l];
            sr.kring_b[l] = kring_b[l];
            sr.vring_b[l] = vring_b[l];
        }
        sr.tag = tag;
        sr.epoch = epoch;
        sr.owned = false;
        sr.allocated = true;
        return sr;
    }

    bool has_slot_ring(int slot) const noexcept {
        if (!loaded || slot < 0 || slot >= DFlash2Drafter::kMaxSlotRings) return false;
        if (slot == 0) return true;
        return slot < (int) slot_rings.size() && slot_rings[(size_t) slot].allocated;
    }

    bool ensure_slot_ring(int slot, std::string& err) {
        if (!loaded) {
            err = "dflash2_poly: not loaded";
            return false;
        }
        if (slot < 0 || slot >= DFlash2Drafter::kMaxSlotRings) {
            err = "dflash2_poly: slot index out of range";
            return false;
        }
        if (slot_rings.empty()) {
            slot_rings.push_back(make_primary_ring());
        } else {
            slot_rings[0].epoch = epoch;
        }
        if (slot == 0) return true;
        if (slot < (int) slot_rings.size() && slot_rings[(size_t) slot].allocated) return true;
        const OnDevice on_dev(device);
        const size_t ring_elems = (size_t) kRing * (size_t) cfg.num_kv_heads * (size_t) kHd;
        SlotRing sr{};
        sr.owned = true;
        sr.allocated = true;
        sr.epoch = 1;
        bool ok = (cudaMalloc((void**) &sr.tag, (size_t) kRing * sizeof(int64_t)) == cudaSuccess);
        for (int l = 0; ok && l < cfg.num_layers; ++l) {
            if (kv_bf16) {
                ok = (cudaMalloc((void**) &sr.kring_b[l], ring_elems * sizeof(uint16_t)) == cudaSuccess) &&
                     (cudaMalloc((void**) &sr.vring_b[l], ring_elems * sizeof(uint16_t)) == cudaSuccess);
            } else {
                ok = (cudaMalloc((void**) &sr.kring[l], ring_elems * sizeof(float)) == cudaSuccess) &&
                     (cudaMalloc((void**) &sr.vring[l], ring_elems * sizeof(float)) == cudaSuccess);
            }
        }
        if (!ok) {
            (void) cudaGetLastError();
            if (sr.tag) cudaFree(sr.tag);
            for (int l = 0; l < 8; ++l) {
                if (sr.kring_b[l]) cudaFree(sr.kring_b[l]);
                if (sr.vring_b[l]) cudaFree(sr.vring_b[l]);
                if (sr.kring[l]) cudaFree(sr.kring[l]);
                if (sr.vring[l]) cudaFree(sr.vring[l]);
            }
            err = "dflash2_poly: failed allocating per-slot KV ring";
            return false;
        }
        size_t ring_bytes = (size_t) kRing * sizeof(int64_t);
        cudaMemsetAsync(sr.tag, 0xff, (size_t) kRing * sizeof(int64_t), cs);
        for (int l = 0; l < cfg.num_layers; ++l) {
            if (kv_bf16) {
                cudaMemsetAsync(sr.kring_b[l], 0, ring_elems * sizeof(uint16_t), cs);
                cudaMemsetAsync(sr.vring_b[l], 0, ring_elems * sizeof(uint16_t), cs);
                ring_bytes += 2u * ring_elems * sizeof(uint16_t);
            } else {
                cudaMemsetAsync(sr.kring[l], 0, ring_elems * sizeof(float), cs);
                cudaMemsetAsync(sr.vring[l], 0, ring_elems * sizeof(float), cs);
                ring_bytes += 2u * ring_elems * sizeof(float);
            }
        }
        const cudaError_t se = cudaStreamSynchronize(cs);
        if (se != cudaSuccess) {
            err = std::string("dflash2_poly: slot ring init sync: ") + cudaGetErrorString(se);
            if (sr.tag) cudaFree(sr.tag);
            for (int l = 0; l < 8; ++l) {
                if (sr.kring_b[l]) cudaFree(sr.kring_b[l]);
                if (sr.vring_b[l]) cudaFree(sr.vring_b[l]);
                if (sr.kring[l]) cudaFree(sr.kring[l]);
                if (sr.vring[l]) cudaFree(sr.vring[l]);
            }
            return false;
        }
        if (slot >= (int) slot_rings.size()) {
            slot_rings.resize((size_t) (slot + 1));
        }
        slot_rings[(size_t) slot] = sr;
        vram += ring_bytes;
        return true;
    }

    SlotRing& ring_of(int slot) {
        if (slot_rings.empty()) {
            slot_rings.push_back(make_primary_ring());
        } else {
            slot_rings[0].epoch = epoch;
        }
        return slot_rings[(size_t) slot];
    }

    const SlotRing& ring_of(int slot) const {
        return slot_rings[(size_t) slot];
    }

    bool ensure_batch_work(std::string& err, int min_slots = 0, int req_blk_rows = 0, int req_head_rows = 0,
                           int req_ctx_rows = 0, int preserve_taps_rows = 0) {
        if (!loaded || !bound_embed || !bound_head) {
            err = "dflash2_poly: batch_work requires loaded and bound drafter";
            return false;
        }
        if (cfg.block_size > kMaxBlockRows) {
            err = "dflash2_poly: draft_slots requires block_size <= 16";
            return false;
        }
        const bool is_nv4 = (wquant == WeightQuant::kNVFP4 && df2_nvfp4_detail::nv4_has_ctx(nv4));
        const bool nv4_head = df2_nvfp4_detail::nv4_has_head(nv4);
        const bool big_cfg = (cfg.block_size > 8) || is_nv4 || nv4_head;
        const bool wide_cfg = (big_cfg || cuda_batch_df2_wide_enabled()) && attn_tc;

        const int B = std::max(1, cfg.block_size);
        const int max_d_cfg = max_drafts_for_cfg();
        int want_cap = 0;
        int want_ctx = 0;
        int want_blk = 0;
        int want_head = 0;
        if (!big_cfg) {
            const int cur_rings = slot_rings.empty() ? 1 : (int) slot_rings.size();
            want_cap = wide_cfg
                           ? std::clamp(std::max(cur_rings, min_slots), 1, DFlash2Drafter::effective_max_batch_slots())
                           : BatchSlotsWork::kLegacyS;
            want_ctx = std::max(want_cap * DFlash2Drafter::kMaxRows, req_ctx_rows);
            want_blk = std::max(want_cap * DFlash2Drafter::kMaxRows, req_blk_rows);
            want_head = std::max(want_cap * DFlash2Drafter::kMaxDrafts, req_head_rows);
            if (batch_work && batch_work->wide_mode == wide_cfg && batch_work->cap_slots >= want_cap &&
                batch_work->max_ctx >= want_ctx && batch_work->max_blk >= want_blk &&
                batch_work->max_head >= want_head) {
                return true;
            }
        } else {
            const int lim_slots = wide_cfg ? DFlash2Drafter::kMaxBatchReqs : BatchSlotsWork::kLegacyS;
            const int eff_req_slots = std::clamp(min_slots > 0 ? min_slots : 8, 1, lim_slots);
            const int eff_req_blk = std::max(req_blk_rows > 0 ? req_blk_rows : eff_req_slots * B, eff_req_slots);
            const int eff_req_head = std::clamp(req_head_rows > 0 ? req_head_rows : eff_req_slots * max_d_cfg, 1,
                                                lim_slots * max_d_cfg);
            const int eff_req_ctx = std::max(req_ctx_rows > 0 ? req_ctx_rows : eff_req_slots * B, eff_req_slots);
            if (batch_work && batch_work->wide_mode == wide_cfg && batch_work->cap_slots >= eff_req_slots &&
                batch_work->max_blk >= eff_req_blk && batch_work->max_head >= eff_req_head &&
                batch_work->max_ctx >= eff_req_ctx) {
                return true;
            }
            auto next_pow2 = [lim_slots](int v) noexcept {
                int p = 1;
                while (p < v && p < lim_slots) p <<= 1;
                return std::min(p, lim_slots);
            };
            const int old_cap = batch_work ? batch_work->cap_slots : 0;
            const int old_blk = batch_work ? batch_work->max_blk : 0;
            const int old_head = batch_work ? batch_work->max_head : 0;
            const int old_ctx = batch_work ? batch_work->max_ctx : 0;
            want_cap = std::min(lim_slots, std::max({std::min(8, lim_slots), next_pow2(eff_req_slots), old_cap}));
            want_blk = std::max({want_cap * B, eff_req_blk, old_blk});
            want_head = std::min(lim_slots * max_d_cfg,
                                 std::max({std::min(64, lim_slots * max_d_cfg), eff_req_head, old_head}));
            want_ctx = std::max({want_cap * B, eff_req_ctx, old_ctx});
        }

        const OnDevice on_dev(device);
        const size_t N = (size_t) cfg.hidden_size;
        const size_t I = (size_t) cfg.intermediate_size;
        const size_t HQ = (size_t) cfg.num_heads * (size_t) kHd;
        const size_t KV = (size_t) cfg.num_kv_heads * (size_t) kHd;
        const size_t DYN_R = (size_t) (2 * cfg.conv_kernel_size * (cfg.hidden_size / cfg.conv_group_size));
        const size_t TAP_N = std::max<size_t>(cfg.tap_layers.size(), 1) * N;
        const size_t block_w = std::max<size_t>({N, HQ, I});
        const size_t ctx_w = std::max<size_t>(TAP_N, N);

        std::vector<float> saved_taps;
        if (batch_work) {
            if (cs) (void) cudaStreamSynchronize(cs);
            if (preserve_taps_rows > 0 && batch_work->taps) {
                const int copy_rows = std::min(preserve_taps_rows, batch_work->max_ctx);
                if (copy_rows > 0) {
                    saved_taps.resize((size_t) copy_rows * TAP_N);
                    if (cudaMemcpy(saved_taps.data(), batch_work->taps, saved_taps.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost) != cudaSuccess) {
                        (void) cudaGetLastError();
                        err = "dflash2_poly: batch_slots taps preserve failed";
                        return false;
                    }
                }
            }
            free_batch_work();
        }

        auto* bw = new BatchSlotsWork();
        bw->cap_slots = want_cap;
        bw->max_ctx = want_ctx;
        bw->max_blk = want_blk;
        bw->max_head = want_head;
        bw->head_chunk = nv4_head ? std::min(want_head, 256) : want_head;
        bw->wide_mode = wide_cfg;

        // Dynamic metadata layout: off_draw_meta always reserves want_cap * 8 words (per-slot Leviathan draw meta).
        {
            auto align4 = [](int x) noexcept { return (x + 3) & ~3; };
            int off = 0;
            bw->off_ctx_pos = off;     off = align4(off + bw->max_ctx);
            bw->off_blk_pos = off;     off = align4(off + bw->max_blk);
            bw->off_blk_tok = off;     off = align4(off + bw->max_blk);
            bw->off_anchor_tok = off;  off = align4(off + want_cap);
            bw->off_anchor_pos = off;  off = align4(off + want_cap);
            bw->off_epoch = off;       off = align4(off + want_cap);
            bw->off_draw_meta = off;   off = align4(off + want_cap * 8);
            bw->off_row_slot = off;    off = align4(off + (bw->max_ctx + 3) / 4);
            bw->meta_words = (off + 31) & ~31;
        }

        size_t alloc_vram = 0;
        auto dev = [&](auto** p, size_t cnt) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
            const size_t bytes = cnt * sizeof(T);
            if (cudaMalloc((void**) p, bytes) != cudaSuccess) return false;
            alloc_vram += bytes;
            return true;
        };
        const int n_tiles = cfg.num_kv_heads * (((cfg.num_heads / cfg.num_kv_heads) + 3) / 4);
        const size_t pq = (size_t) part_q_stride();
        const size_t part_n = (size_t) kMaxAttnChunks * (size_t) n_tiles * pq * 130u;
        size_t part_elems = (size_t) want_cap * part_n;
        if (wide_cfg) {
            if (attn_tc) {
                const int max_prev =
                    (cfg.use_sliding_window && cfg.sliding_window > 0) ? std::min(cfg.sliding_window, kRing) : kRing;
                const int max_keys = max_prev + cfg.block_size;
                const int max_gz = (cfg.block_size > 8) ? 2 : 1;
                size_t max_part_chunks = (size_t) kMaxAttnChunks;
                for (int gz_m = 1; gz_m <= max_gz; ++gz_m) {
                    for (int m = 1; m <= want_cap; ++m) {
                        int ct = 0;
                        const int nc = compute_cuda_batch_attn_chunks(m, n_tiles, max_keys, sm_count, ct, gz_m);
                        max_part_chunks = std::max(max_part_chunks, (size_t) m * (size_t) nc);
                    }
                }
                part_elems = max_part_chunks * (size_t) n_tiles * pq * 130u;
            } else {
                part_elems = part_n;
            }
        }
        bw->part_floats = part_elems;

        const bool fused_gu = is_nv4 && df2_nvfp4_detail::nv4_all_gate_up_fused(nv4);
        void *hm = nullptr, *dm = nullptr, *ho = nullptr, *dout = nullptr, *ha = nullptr, *da = nullptr;
        void* hdesc = nullptr;
        bool ok = dev(&bw->d_meta, (size_t) bw->meta_words) &&
                  alloc_mapped((size_t) bw->meta_words * sizeof(int32_t), &hm, &dm) &&
                  alloc_mapped((size_t) want_cap * 2u * BatchSlotsWork::kOutStride * sizeof(int32_t), &ho, &dout) &&
                  alloc_mapped((size_t) want_cap * N * sizeof(float), &ha, &da) &&
                  dev(&bw->taps, (size_t) bw->max_ctx * TAP_N) &&
                  dev(&bw->rt_ctx, (size_t) bw->max_ctx * 128u) &&
                  dev(&bw->rt_blk, (size_t) bw->max_blk * 128u) &&
                  (is_nv4 || (dev(&bw->xqc, (size_t) bw->max_ctx * ctx_w + 4096u) &&
                              dev(&bw->xdc, (size_t) bw->max_ctx * (ctx_w / 32u) + 64u))) &&
                  dev(&bw->fcy, (size_t) bw->max_ctx * N) &&
                  dev(&bw->hctx, (size_t) bw->max_ctx * N) &&
                  dev(&bw->kc, (size_t) bw->max_ctx * KV) &&
                  dev(&bw->vc, (size_t) bw->max_ctx * KV) &&
                  (!is_nv4 || dev(&bw->nv4_kv_tmp, (size_t) bw->max_ctx * 2u * KV)) &&
                  dev(&bw->h, (size_t) bw->max_blk * N) &&
                  dev(&bw->xn, (size_t) bw->max_blk * N) &&
                  dev(&bw->xc, (size_t) bw->max_blk * N) &&
                  dev(&bw->dyn, (size_t) bw->max_blk * DYN_R) &&
                  dev(&bw->q, (size_t) bw->max_blk * HQ) &&
                  dev(&bw->qn, (size_t) bw->max_blk * HQ) &&
                  dev(&bw->k, (size_t) bw->max_blk * KV) &&
                  dev(&bw->v, (size_t) bw->max_blk * KV) &&
                  dev(&bw->kblk, (size_t) bw->max_blk * KV) &&
                  dev(&bw->ao, (size_t) bw->max_blk * HQ) &&
                  dev(&bw->o, (size_t) bw->max_blk * N) &&
                  dev(&bw->gate,
                      (size_t) bw->max_blk * (is_nv4 ? std::max<size_t>(2u * I, HQ + 2u * KV) : I)) &&
                  (fused_gu || dev(&bw->up, (size_t) bw->max_blk * I)) &&
                  dev(&bw->swi, fused_gu ? I : ((size_t) bw->max_blk * I)) &&
                  dev(&bw->mlp, (size_t) bw->max_blk * N) &&
                  dev(&bw->part, part_elems) &&
                  dev(&bw->fn, (size_t) bw->max_blk * N) &&
                  dev(&bw->fn_draft, (size_t) bw->max_head * N) &&
                  (is_nv4 || (dev(&bw->xqp, (size_t) bw->max_blk * block_w + 4096u) &&
                              dev(&bw->xdp, (size_t) bw->max_blk * (block_w / 32u) + 64u))) &&
                  (nv4_head ||
                   (dev(&bw->xq_head, kernels::native_q8_1_bytes((int) N, 1) * (size_t) bw->max_head + 4096u) &&
                    dev(&bw->xil_head, kernels::native_q8_1_il_bytes((int) N, 1) * (size_t) bw->max_head + 4096u))) &&
                  dev(&bw->topscratch, (size_t) bw->head_chunk * (size_t) kMaxTopBlocks * kTopK * 2u) &&
                  dev(&bw->topval, (size_t) bw->max_head * kTopK) &&
                  dev(&bw->toptok, (size_t) bw->max_head * kTopK) &&
                  dev(&bw->hsel, (size_t) bw->max_head * (size_t) cfg.selector_rank);
        if (ok && wide_cfg && attn_tc) {
            const size_t n_desc = std::max<size_t>(1u, (size_t) cfg.num_layers);
            ok = dev(&bw->d_descs, n_desc) &&
                 (cudaHostAlloc(&hdesc, n_desc * sizeof(Df2LayerDescPair), cudaHostAllocDefault) == cudaSuccess);
        }
        if (ok && nv4_head) {
            ok = dev(&bw->logits, (size_t) bw->head_chunk * (size_t) n_dvocab);
        } else if (ok && screen_table != nullptr) {
            const size_t scr_b = draft_head_screen_topk_scratch_bytes(n_dvocab, bw->max_head);
            ok = (cudaMalloc(&bw->screen_scratch, scr_b) == cudaSuccess);
            if (ok) alloc_vram += scr_b;
        } else if (ok) {
            ok = dev(&bw->logits, (size_t) bw->max_head * (size_t) n_dvocab);
            if (ok && q4_head != nullptr) {
                const size_t act_b = q4_draft_head_act_bytes((int) N, 8);
                ok = (cudaMalloc(&bw->q4_act, act_b) == cudaSuccess);
                if (ok) alloc_vram += act_b;
            }
        }
        if (ok && !saved_taps.empty()) {
            ok = (cudaMemcpyAsync(bw->taps, saved_taps.data(), saved_taps.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, cs) == cudaSuccess) &&
                 (cudaStreamSynchronize(cs) == cudaSuccess);
        }
        if (!ok) {
            (void) cudaGetLastError();
            bw->h_meta = static_cast<int32_t*>(hm);
            bw->h_out = static_cast<int32_t*>(ho);
            bw->h_anchor_embs = static_cast<float*>(ha);
            bw->h_descs = static_cast<Df2LayerDescPair*>(hdesc);
            batch_work = bw;
            free_batch_work();
            err = "dflash2_poly: batch_slots workspace allocation failed";
            return false;
        }
        bw->h_meta = static_cast<int32_t*>(hm);
        bw->m_meta = static_cast<int32_t*>(dm);
        bw->h_out = static_cast<int32_t*>(ho);
        bw->out_tok = static_cast<int32_t*>(dout);
        bw->out_prob = reinterpret_cast<float*>(bw->out_tok + (size_t) want_cap * BatchSlotsWork::kOutStride);
        bw->h_anchor_embs = static_cast<float*>(ha);
        bw->m_anchor_embs = static_cast<float*>(da);
        bw->h_descs = static_cast<Df2LayerDescPair*>(hdesc);
        bw->vram_bytes = alloc_vram;
        batch_work = bw;
        return true;
    }

    bool ensure_batch_leviathan(BatchSlotsWork* bw, size_t min_elems, std::string& err) {
        if (!bw) {
            err = "dflash2_poly: batch_leviathan requires batch_work";
            return false;
        }
        const size_t want = std::max<size_t>((size_t) bw->max_head * (size_t) kTopK, min_elems);
        if (bw->h_q_ids && bw->h_q_p && bw->lev_q_elems >= want) return true;
        const OnDevice on_dev(device);
        if (bw->h_q_ids || bw->h_q_p) {
            if (cs) (void) cudaStreamSynchronize(cs);
            for (auto& ge : bw->graphs) {
                if (ge.exec) cudaGraphExecDestroy(ge.exec);
            }
            bw->graphs.clear();
            if (bw->h_q_ids) {
                cudaFreeHost(bw->h_q_ids);
                bw->h_q_ids = nullptr;
                bw->d_q_ids = nullptr;
            }
            if (bw->h_q_p) {
                cudaFreeHost(bw->h_q_p);
                bw->h_q_p = nullptr;
                bw->d_q_p = nullptr;
            }
            bw->lev_q_elems = 0;
        }
        void *hq = nullptr, *dq = nullptr, *hp = nullptr, *dp = nullptr;
        if (!alloc_mapped(want * sizeof(int32_t), &hq, &dq) ||
            !alloc_mapped(want * sizeof(float), &hp, &dp)) {
            (void) cudaGetLastError();
            if (hq) cudaFreeHost(hq);
            if (hp) cudaFreeHost(hp);
            err = "dflash2_poly: batch_leviathan buffer allocation failed";
            return false;
        }
        bw->h_q_ids = static_cast<int32_t*>(hq);
        bw->d_q_ids = static_cast<int32_t*>(dq);
        bw->h_q_p = static_cast<float*>(hp);
        bw->d_q_p = static_cast<float*>(dp);
        bw->lev_q_elems = want;
        return true;
    }

    void free_ctx_batch() {
        if (!ctx_batch) return;
        auto* cb = ctx_batch;
        ctx_batch = nullptr;
        auto fr = [](void* p) {
            if (p) cudaFree(p);
        };
        fr(cb->pos);
        fr(cb->rt);
        fr(cb->xqc);
        fr(cb->xdc);
        fr(cb->fcy);
        fr(cb->hctx);
        fr(cb->kc);
        fr(cb->vc);
        fr(cb->nv4_kv_tmp);
        delete cb;
    }

#if defined(STRATA_DF2_HAS_CUBLAS)
    bool ensure_ctx_cublas_handle() noexcept {
        if (ctx_cublas != nullptr) return true;
        if (!sm80 || cs == nullptr) return false;
        if (cublasCreate(&ctx_cublas) != CUBLAS_STATUS_SUCCESS) {
            ctx_cublas = nullptr;
            return false;
        }
        if (cublasSetStream(ctx_cublas, cs) != CUBLAS_STATUS_SUCCESS) {
            (void) cublasDestroy(ctx_cublas);
            ctx_cublas = nullptr;
            return false;
        }
        return true;
    }

    bool try_alloc_ctx_cublas_scratch(int req_m, uint64_t headroom_bytes, CtxCublasScratch& out) const noexcept {
        out = CtxCublasScratch{};
        const int N = cfg.hidden_size;
        const int tap_n = static_cast<int>(cfg.tap_layers.size()) * N;
        const int kv_dim = cfg.num_kv_heads * kHd;
        if (req_m <= 0 || N <= 0 || tap_n <= 0 || kv_dim <= 0) return false;
        const int tile_rows = std::min(N, CtxCublasScratch::kTileRows);
        const bool need_w_buf = (wquant != WeightQuant::kBF16);

        const size_t x_elems = std::max(static_cast<size_t>(req_m) * static_cast<size_t>(tap_n),
                                        static_cast<size_t>(req_m) * static_cast<size_t>(N));
        const size_t w_elems = need_w_buf
                                   ? std::max(static_cast<size_t>(tile_rows) * static_cast<size_t>(tap_n),
                                              static_cast<size_t>(kv_dim) * static_cast<size_t>(N))
                                   : 0u;
        size_t off = 0;
        const size_t off_x   = off; off = align256(off + x_elems * sizeof(uint16_t));
        const size_t off_w   = off; off = align256(off + w_elems * sizeof(uint16_t));
        const size_t off_fcy = off; off = align256(off + static_cast<size_t>(req_m) * static_cast<size_t>(N) * sizeof(float));
        const size_t off_kc  = off; off = align256(off + static_cast<size_t>(req_m) * static_cast<size_t>(kv_dim) * sizeof(float));
        const size_t off_vc  = off; off = align256(off + static_cast<size_t>(req_m) * static_cast<size_t>(kv_dim) * sizeof(float));
        const size_t off_pos = off; off = align256(off + static_cast<size_t>(req_m) * sizeof(int32_t));
        const size_t off_rt  = off; off = align256(off + static_cast<size_t>(req_m) * static_cast<size_t>(kHd) * sizeof(float));
        const size_t total = off;

        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        const uint64_t free_avail = static_cast<uint64_t>(vram_cap_free_bytes(sizing_free_bytes(free_b), device));
        if (free_avail < headroom_bytes || static_cast<uint64_t>(total) > free_avail - headroom_bytes) {
            return false;
        }
        void* mem = nullptr;
        if (cudaMalloc(&mem, total) != cudaSuccess || mem == nullptr) {
            (void) cudaGetLastError();
            return false;
        }
        uint8_t* p = static_cast<uint8_t*>(mem);
        out.base = mem;
        out.bytes = total;
        out.max_m = req_m;
        out.tile_rows = tile_rows;
        out.x_bf16 = reinterpret_cast<uint16_t*>(p + off_x);
        out.w_bf16 = need_w_buf ? reinterpret_cast<uint16_t*>(p + off_w) : nullptr;
        out.fcy    = reinterpret_cast<float*>(p + off_fcy);
        out.kc     = reinterpret_cast<float*>(p + off_kc);
        out.vc     = reinterpret_cast<float*>(p + off_vc);
        out.pos    = reinterpret_cast<int32_t*>(p + off_pos);
        out.rt     = reinterpret_cast<float*>(p + off_rt);
        return true;
    }

    const uint16_t* dequant_mat_slice_to_bf16(const MatSlot& m, int r0, int tr, uint16_t* w_bf16_buf,
                                              cudaStream_t st) const {
        const uint8_t* base = blob + m.off;
        if (m.fmt == WeightQuant::kBF16) {
            return reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(r0) * static_cast<size_t>(m.n_in);
        }
        const int nb = m.n_in / 32;
        const size_t total_blocks = static_cast<size_t>(tr) * static_cast<size_t>(nb);
        const unsigned grid = static_cast<unsigned>((total_blocks + 31u) / 32u);
        if (m.fmt == WeightQuant::kQ4_0) {
            const __half* dpl = reinterpret_cast<const __half*>(base + static_cast<size_t>(m.n_out) * (m.n_in / 2));
            dequant_q4_0_to_bf16_kernel<<<grid, 256, 0, st>>>(base, dpl, w_bf16_buf, r0, tr, m.n_in);
            check_kernel("dequant_q4_0_to_bf16");
            return w_bf16_buf;
        }
        const __half* dpl = reinterpret_cast<const __half*>(base + static_cast<size_t>(m.n_out) * m.n_in);
        dequant_q8_0_to_bf16_kernel<<<grid, 256, 0, st>>>(
            reinterpret_cast<const int8_t*>(base), dpl, w_bf16_buf, r0, tr, m.n_in);
        check_kernel("dequant_q8_0_to_bf16");
        return w_bf16_buf;
    }

    void warm_ctx_cublas() noexcept {
        if (!sm80 || !df2_ctx_cublas_enabled_impl()) return;
        if (ctx_cublas_scratch.base != nullptr && ctx_cublas != nullptr) return;
        const int N = cfg.hidden_size;
        const int tap_n = static_cast<int>(cfg.tap_layers.size()) * N;
        const int kv_dim = cfg.num_kv_heads * kHd;
        if (tap_n <= 0 || N <= 0 || kv_dim <= 0 || layers.empty() ||
            (tap_n & 31) != 0 || (N & 31) != 0 ||
            (wquant != WeightQuant::kQ4_0 && wquant != WeightQuant::kQ8_0 && wquant != WeightQuant::kBF16)) {
            return;
        }
        bool newly_allocated = false;
        if (ctx_cublas_scratch.base == nullptr) {
            if (!try_alloc_ctx_cublas_scratch(CtxCublasScratch::kMaxM, uint64_t(8) << 30, ctx_cublas_scratch)) {
                return;
            }
            newly_allocated = true;
        }
        if (!ensure_ctx_cublas_handle()) {
            if (newly_allocated && ctx_cublas_scratch.base != nullptr) {
                (void) cudaFree(ctx_cublas_scratch.base);
                ctx_cublas_scratch = CtxCublasScratch{};
            }
            return;
        }
        if (newly_allocated) {
            vram += ctx_cublas_scratch.bytes;
        }
        const int warm_n = ctx_cublas_scratch.tile_rows;
        const int warm_m = std::min(256, ctx_cublas_scratch.max_m);
        if (warm_n <= 0 || warm_m <= 0) return;

        const size_t x_bytes = std::max(static_cast<size_t>(warm_m) * static_cast<size_t>(tap_n),
                                        static_cast<size_t>(warm_m) * static_cast<size_t>(N)) *
                               sizeof(uint16_t);
        if (cudaMemsetAsync(ctx_cublas_scratch.x_bf16, 0, x_bytes, cs) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        const void* fc_w_ptr = nullptr;
        const void* kv_w_ptr = nullptr;
        if (ctx_cublas_scratch.w_bf16 != nullptr) {
            const size_t w_bytes = std::max(static_cast<size_t>(warm_n) * static_cast<size_t>(tap_n),
                                            static_cast<size_t>(kv_dim) * static_cast<size_t>(N)) *
                                   sizeof(uint16_t);
            if (cudaMemsetAsync(ctx_cublas_scratch.w_bf16, 0, w_bytes, cs) != cudaSuccess) {
                (void) cudaGetLastError();
                return;
            }
            fc_w_ptr = ctx_cublas_scratch.w_bf16;
            kv_w_ptr = ctx_cublas_scratch.w_bf16;
        } else if (blob != nullptr) {
            fc_w_ptr = blob + fc_w.off;
            kv_w_ptr = blob + layers[0].k_proj.off;
        } else {
            return;
        }

        const float alpha = 1.0f, beta = 0.0f;
        (void) cublasGemmEx(ctx_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            warm_n, warm_m, tap_n, &alpha,
                            fc_w_ptr, CUDA_R_16BF, tap_n,
                            ctx_cublas_scratch.x_bf16, CUDA_R_16BF, tap_n,
                            &beta, ctx_cublas_scratch.fcy, CUDA_R_32F, N,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        (void) cublasGemmEx(ctx_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            kv_dim, warm_m, N, &alpha,
                            kv_w_ptr, CUDA_R_16BF, N,
                            ctx_cublas_scratch.x_bf16, CUDA_R_16BF, N,
                            &beta, ctx_cublas_scratch.kc, CUDA_R_32F, kv_dim,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        (void) cudaStreamSynchronize(cs);
        (void) cudaGetLastError();
    }

    void free_ctx_cublas() noexcept {
        if (ctx_cublas_scratch.base) {
            (void) cudaFree(ctx_cublas_scratch.base);
            ctx_cublas_scratch = CtxCublasScratch{};
        }
        if (ctx_cublas) {
            (void) cublasDestroy(ctx_cublas);
            ctx_cublas = nullptr;
        }
    }

    enum class CtxCublasStatus { kSkipped, kOk, kError };

    CtxCublasStatus run_context_cublas(const SlotRing& sr, const float* taps_dev, int64_t n, int64_t pos0,
                                       bool record_fork_ev, const char* caller_tag, std::string& err) {
        const int N = cfg.hidden_size;
        const int tap_n = static_cast<int>(cfg.tap_layers.size()) * N;
        // Skip small (<=64-row) host-ring slices when scratch is unwarmed to avoid per-call transient alloc/sync.
        const int min_cublas_n = (ctx_cublas_scratch.base != nullptr) ? 64 : 128;
        if (!df2_ctx_cublas_enabled_impl() || !sm80 || n < min_cublas_n ||
            (reinterpret_cast<uintptr_t>(taps_dev) & 15u) != 0u ||
            (tap_n & 31) != 0 || (N & 31) != 0 ||
            (wquant != WeightQuant::kQ4_0 && wquant != WeightQuant::kQ8_0 && wquant != WeightQuant::kBF16)) {
            return CtxCublasStatus::kSkipped;
        }
        struct TransientGuard {
            cudaStream_t st = nullptr;
            void* ptr = nullptr;
            ~TransientGuard() {
                if (ptr) {
                    if (st) (void) cudaStreamSynchronize(st);
                    (void) cudaFree(ptr);
                }
            }
        } tmp_guard{cs, nullptr};

        const int chunk_m = static_cast<int>(std::min<int64_t>(CtxCublasScratch::kMaxM, n));
        CtxCublasScratch transient{};
        CtxCublasScratch* scr = nullptr;
        if (ctx_cublas_scratch.base != nullptr && ctx_cublas_scratch.max_m >= chunk_m) {
            scr = &ctx_cublas_scratch;
        } else if (try_alloc_ctx_cublas_scratch(chunk_m, uint64_t(1) << 30, transient)) {
            tmp_guard.ptr = transient.base;
            scr = &transient;
        }
        if (scr == nullptr || !ensure_ctx_cublas_handle()) {
            return CtxCublasStatus::kSkipped;
        }
        const int kv_dim = cfg.num_kv_heads * kHd;
        const int32_t* ep = d_meta + meta_ep_off();
        const float alpha = 1.0f;
        const float beta = 0.0f;
        auto fail = [&](const std::string& msg) -> CtxCublasStatus {
            (void) cudaStreamSynchronize(cs);
            tmp_guard.st = nullptr;
            err = msg;
            return CtxCublasStatus::kError;
        };
        try {
            int64_t off = 0;
            while (off < n) {
                const int m = static_cast<int>(std::min<int64_t>(scr->max_m, n - off));
                const float* src = taps_dev + off * static_cast<int64_t>(tap_n);
                iota_pos_kernel<<<(m + 255) / 256, 256, 0, cs>>>(scr->pos, static_cast<int32_t>(pos0 + off), m);
                check_kernel("iota_pos_cublas");
                rope_table_inv_kernel<<<m, 64, 0, cs>>>(scr->pos, m, rope_inv, scr->rt);
                check_kernel("rope_table_cublas");

                const size_t x_elems = static_cast<size_t>(m) * static_cast<size_t>(tap_n);
                const unsigned x_grid = static_cast<unsigned>((((x_elems + 3u) / 4u) + 255u) / 256u);
                f32_to_bf16_vec_kernel<<<x_grid, 256, 0, cs>>>(src, scr->x_bf16, x_elems);
                check_kernel("f32_to_bf16_vec");

                for (int r0 = 0; r0 < N; r0 += scr->tile_rows) {
                    const int tr = std::min(scr->tile_rows, N - r0);
                    const uint16_t* w_ptr = dequant_mat_slice_to_bf16(fc_w, r0, tr, scr->w_bf16, cs);
                    if (cublasGemmEx(ctx_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                     tr, m, tap_n, &alpha,
                                     w_ptr, CUDA_R_16BF, tap_n,
                                     scr->x_bf16, CUDA_R_16BF, tap_n,
                                     &beta, scr->fcy + r0, CUDA_R_32F, N,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                        return fail(std::string("dflash2_poly: ") + caller_tag + " cublasGemmEx(fc) failed");
                    }
                }

                rms_norm_to_bf16_kernel<<<static_cast<unsigned>(m), 256, 0, cs>>>(
                    scr->fcy, hidden_norm, scr->x_bf16, N, cfg.rms_norm_eps);
                check_kernel("rms_norm_to_bf16");

                for (int l = 0; l < cfg.num_layers; ++l) {
                    const auto& L = layers[static_cast<size_t>(l)];
                    const uint16_t* wk_ptr = dequant_mat_slice_to_bf16(L.k_proj, 0, kv_dim, scr->w_bf16, cs);
                    if (cublasGemmEx(ctx_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                     kv_dim, m, N, &alpha,
                                     wk_ptr, CUDA_R_16BF, N,
                                     scr->x_bf16, CUDA_R_16BF, N,
                                     &beta, scr->kc, CUDA_R_32F, kv_dim,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                        return fail(std::string("dflash2_poly: ") + caller_tag + " cublasGemmEx(k_proj) failed");
                    }
                    const uint16_t* wv_ptr = dequant_mat_slice_to_bf16(L.v_proj, 0, kv_dim, scr->w_bf16, cs);
                    if (cublasGemmEx(ctx_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                     kv_dim, m, N, &alpha,
                                     wv_ptr, CUDA_R_16BF, N,
                                     scr->x_bf16, CUDA_R_16BF, N,
                                     &beta, scr->vc, CUDA_R_32F, kv_dim,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                        return fail(std::string("dflash2_poly: ") + caller_tag + " cublasGemmEx(v_proj) failed");
                    }
                    if (kv_bf16) {
                        poly_launch_pdl(kv_ring_bf16_kernel,
                                        dim3(static_cast<unsigned>(m), static_cast<unsigned>(cfg.num_kv_heads)),
                                        dim3(kHd), 0, cs, scr->kc, scr->vc, L.k_norm, scr->pos, scr->rt,
                                        sr.kring_b[l], sr.vring_b[l], kRing, cfg.num_kv_heads,
                                        cfg.rms_norm_eps, l == 0 ? sr.tag : static_cast<int64_t*>(nullptr), ep);
                    } else {
                        poly_launch_pdl(kv_ring_kernel,
                                        dim3(static_cast<unsigned>(m), static_cast<unsigned>(cfg.num_kv_heads)),
                                        dim3(kHd), 0, cs, scr->kc, scr->vc, L.k_norm, scr->pos, scr->rt,
                                        sr.kring[l], sr.vring[l], kRing, cfg.num_kv_heads,
                                        cfg.rms_norm_eps, l == 0 ? sr.tag : static_cast<int64_t*>(nullptr), ep);
                    }
                    check_kernel("kv_ring");
                    if (record_fork_ev && fork_active) cudaEventRecord(ev_ctx[l], cs);
                }
                off += m;
            }
        } catch (const std::exception& e) {
            return fail(e.what());
        }
        if (tmp_guard.ptr != nullptr) {
            const cudaError_t se = cudaStreamSynchronize(cs);
            if (se != cudaSuccess) {
                tmp_guard.st = nullptr;
                err = std::string("dflash2_poly: ") + caller_tag + " sync: " + cudaGetErrorString(se);
                return CtxCublasStatus::kError;
            }
            tmp_guard.st = nullptr;
        }
        return CtxCublasStatus::kOk;
    }
#endif

    void release_all() {
        if (device < 0) return;
        const OnDevice on_dev(device);
        if (early) cudaStreamSynchronize(early);
        if (cs) cudaStreamSynchronize(cs);
        if (cs2) cudaStreamSynchronize(cs2);
        early_inflight = false;
        draft_waited_early = false;
        batch_tc_preloaded = false;
        drop_graphs(true);
        free_batch_work();
        free_slot_rings();
        free_ctx_batch();
#if defined(STRATA_DF2_HAS_CUBLAS)
        free_ctx_cublas();
#endif
        auto fr = [](void* p) {
            if (p) cudaFree(p);
        };
        fr(blob);
        blob = nullptr;
        df2_nvfp4_detail::nv4_destroy(nv4);
        nv4 = nullptr;
        fr(nv4_ctx_kv_tmp);
        nv4_ctx_kv_tmp = nullptr;
        fr(mask_emb_dev);
        mask_emb_dev = nullptr;
        if (h_anchor_emb) {
            cudaFreeHost(h_anchor_emb);
            h_anchor_emb = nullptr;
            m_anchor_emb = nullptr;
        }
        fr(dvocab);
        dvocab = nullptr;
        fr(dhead);
        dhead = nullptr;
        fr(q4_head);
        q4_head = nullptr;
        fr(q4_act);
        q4_act = nullptr;
        if (screen_table_owned) fr(screen_table);
        screen_table = nullptr;
        screen_table_owned = false;
        ext_screen_table = nullptr;
        fr(screen_scratch);
        screen_scratch = nullptr;
        head_gemm_fn = nullptr;
        head_vram = 0;
        fr(d_meta);
        d_meta = nullptr;
        if (h_meta) {
            cudaFreeHost(h_meta);
            h_meta = nullptr;
            m_meta = nullptr;
        }
        fr(d_meta_early);
        d_meta_early = nullptr;
        if (h_meta_early) {
            cudaFreeHost(h_meta_early);
            h_meta_early = nullptr;
            m_meta_early = nullptr;
        }
        if (h_out) {
            cudaFreeHost(h_out);
            h_out = nullptr;
            out_tok = nullptr;
            out_prob = nullptr;
            out_q_ids = nullptr;
            out_q_p = nullptr;
        }
        if (h_tree) {
            cudaFreeHost(h_tree);
            h_tree = nullptr;
            d_tree = nullptr;
        }
        fr(landing);
        landing = nullptr;
        fr(batch_landing_dev);
        batch_landing_dev = nullptr;
        batch_landing_cap = 0;
        for (int l = 0; l < 8; ++l) {
            fr(kring[l]);
            fr(vring[l]);
            fr(kring_b[l]);
            fr(vring_b[l]);
            fr(spec_k_b[l]);
            fr(spec_v_b[l]);
            fr(spec_k_f[l]);
            fr(spec_v_f[l]);
            kring[l] = nullptr;
            vring[l] = nullptr;
            kring_b[l] = nullptr;
            vring_b[l] = nullptr;
            spec_k_b[l] = nullptr;
            spec_v_b[l] = nullptr;
            spec_k_f[l] = nullptr;
            spec_v_f[l] = nullptr;
        }
        fr(tag);
        tag = nullptr;
        fr(rope_inv);
        rope_inv = nullptr;
        fr(rt_ctx);
        rt_ctx = nullptr;
        rt_blk = nullptr;
        fr(xq_head);
        xq_head = nullptr;
        fr(xil_head);
        xil_head = nullptr;
        fr(xqp);
        xqp = nullptr;
        fr(xdp);
        xdp = nullptr;
        fr(xqc);
        xqc = nullptr;
        fr(xdc);
        xdc = nullptr;
        fr(fcy);
        fr(hctx);
        fr(kc);
        fr(vc);
        fr(h);
        fr(xn);
        fr(xc);
        fr(dyn);
        fr(q);
        fr(qn);
        fr(k);
        fr(v);
        fr(kblk);
        fr(ao);
        fr(o);
        fr(gate);
        fr(up);
        fr(swi);
        fr(mlp);
        fr(part);
        fr(q4_sk_part);
        q4_sk_part = nullptr;
        q4_sk_part_elems = 0;
        fr(fn);
        fr(logits);
        fr(topval);
        fr(hsel);
        fr(toptok);
        fr(topscratch);
        fcy = hctx = kc = vc = h = xn = xc = dyn = q = qn = k = v = kblk = ao = o = gate = up = swi = mlp = part = fn =
            logits = topval = hsel = nullptr;
        toptok = nullptr;
        topscratch = nullptr;
        part_floats = 0;
        sm120_96g_hw = false;
        if (cs) {
            cudaStreamDestroy(cs);
            cs = nullptr;
        }
        if (cs2) {
            cudaStreamDestroy(cs2);
            cs2 = nullptr;
        }
        if (early) {
            cudaStreamDestroy(early);
            early = nullptr;
        }
        if (ev_fork) {
            cudaEventDestroy(ev_fork);
            ev_fork = nullptr;
        }
        if (ev_join) {
            cudaEventDestroy(ev_join);
            ev_join = nullptr;
        }
        if (early_done) {
            cudaEventDestroy(early_done);
            early_done = nullptr;
        }
        for (auto& e : ev_hs) {
            if (e) {
                cudaEventDestroy(e);
                e = nullptr;
            }
        }
        for (auto& e : ev_ctx) {
            if (e) {
                cudaEventDestroy(e);
                e = nullptr;
            }
        }
        if (ev_a) {
            cudaEventDestroy(ev_a);
            ev_a = nullptr;
        }
        if (ev_b) {
            cudaEventDestroy(ev_b);
            ev_b = nullptr;
        }
        timing = false;
        last_draw_active = false;
        loaded = false;
        bound_embed = false;
        bound_head = false;
        device = -1;
        vram = 0;
    }

    ~Impl() { release_all(); }

    void launch_gemm(const MatSlot* const* mats, float* const* outs, int n_mats, const float* f32_in,
                     const uint8_t* xq_in, const float* xd_in, int ncols, cudaStream_t st,
                     bool try_nv4_bf16 = true) {
        if (n_mats < 1 || n_mats > 3 || ncols < 1) throw std::invalid_argument("dflash2_poly: bad gemm args");
        const int n_in = mats[0]->n_in;
        const WeightQuant fmt = mats[0]->fmt;
        Df2Segs segs{};
        int total_rows = 0;
        for (int i = 0; i < n_mats; ++i) {
            const MatSlot& m = *mats[i];
            if (m.n_in != n_in || m.fmt != fmt) throw std::invalid_argument("dflash2_poly: mismatched gemm mats");
            const uint8_t* base = blob + m.off;
            const __half* dptr = nullptr;
            if (fmt == WeightQuant::kQ8_0) dptr = reinterpret_cast<const __half*>(base + (size_t) m.n_out * n_in);
            else if (fmt == WeightQuant::kQ4_0)
                dptr = reinterpret_cast<const __half*>(base + (size_t) m.n_out * (n_in / 2));
            segs.s[i] = Df2Seg{base, dptr, outs[i], m.n_out, total_rows};
            total_rows += m.n_out;
        }
        segs.n = n_mats;
        segs.total_rows = total_rows;

        if (fmt == WeightQuant::kBF16) {
#if !defined(__HIPCC__)
            if (try_nv4_bf16 && wquant == WeightQuant::kNVFP4 && df2_nvfp4_detail::nv4_has_ctx(nv4) &&
                n_mats == 1 && ncols >= 8) {
                const int nv_slot = (st == cs2) ? 1 : 0;
                if (df2_nvfp4_detail::nv4_bf16_matmul_f32(nv4, blob + mats[0]->off, f32_in, outs[0], ncols,
                                                          mats[0]->n_out, n_in, st, nv_slot)) {
                    return;
                }
            }
#endif
            if (ncols > 8) {
                for (int c0 = 0; c0 < ncols; c0 += 8) {
                    const int nc = std::min(8, ncols - c0);
                    float* sub_outs[3];
                    for (int i = 0; i < n_mats; ++i) sub_outs[i] = outs[i] + (size_t) c0 * (size_t) mats[i]->n_out;
                    launch_gemm(mats, sub_outs, n_mats, f32_in + (size_t) c0 * (size_t) n_in, nullptr, nullptr, nc, st,
                                /*try_nv4_bf16=*/false);
                }
                return;
            }
            if (total_rows <= 1024) {
                constexpr int W = 4, R = 1;
                const int blocks = ((total_rows + R - 1) / R + W - 1) / W;
                poly_launch_pdl(gemm_bf16_f32_kernel<W, R>, dim3((unsigned) blocks), dim3(W * 32), 0, st, segs, f32_in,
                                n_in, ncols);
            } else {
                constexpr int W = 4, R = 2;
                const int blocks = ((total_rows + R - 1) / R + W - 1) / W;
                poly_launch_pdl(gemm_bf16_f32_kernel<W, R>, dim3((unsigned) blocks), dim3(W * 32), 0, st, segs, f32_in,
                                n_in, ncols);
            }
            check_kernel("gemm_bf16_f32");
            return;
        }

        const bool is_q4 = (fmt == WeightQuant::kQ4_0);
        const int8_t* xqp_ptr = reinterpret_cast<const int8_t*>(xq_in);
#if defined(__HIP_PLATFORM_AMD__)
        if (hip_wmma && ncols >= hip_wmma_gemm_min_cols && (total_rows & 15) == 0 && (n_in & 511) == 0) {
            // 2D-tiled BM=32 Q4_0 kernel wins when grid has >= 80 CTAs (qkv=2560 -> 80, gate_up=12288 -> 384;
            // also 2048-row o/down/fc when ncols>32 split into 2x64=128 CTAs). Small <=512/2048 matrices keep BM=16
            // to avoid starving the 40-CU GPU (16 CTAs vs 32 CTAs).
            bool all_mod32 = is_q4 && ((total_rows & 31) == 0) &&
                             (total_rows >= 2560 || (total_rows >= 2048 && ncols > 32));
            for (int i = 0; all_mod32 && i < n_mats; ++i) {
                if ((segs.s[i].n_out & 31) != 0) all_mod32 = false;
            }
            if (all_mod32) {
                if (ncols <= 8) {
                    gemm4_m32_wmma_gfx11_kernel<1, 8><<<dim3((unsigned) (total_rows / 32), 1u), 128, 0, st>>>(
                        segs, xqp_ptr, xd_in, n_in, ncols);
                } else if (ncols <= 16) {
                    gemm4_m32_wmma_gfx11_kernel<1, 16><<<dim3((unsigned) (total_rows / 32), 1u), 128, 0, st>>>(
                        segs, xqp_ptr, xd_in, n_in, ncols);
                } else if (ncols <= 32) {
                    gemm4_m32_wmma_gfx11_kernel<2><<<dim3((unsigned) (total_rows / 32), 1u), 128, 0, st>>>(
                        segs, xqp_ptr, xd_in, n_in, ncols);
                } else if (total_rows < 2560) {
                    const dim3 grid((unsigned) (total_rows / 32), (unsigned) ((ncols + 31) / 32));
                    gemm4_m32_wmma_gfx11_kernel<2><<<grid, 128, 0, st>>>(segs, xqp_ptr, xd_in, n_in, ncols);
                } else {
                    const dim3 grid((unsigned) (total_rows / 32), (unsigned) ((ncols + 63) / 64));
                    gemm4_m32_wmma_gfx11_kernel<4><<<grid, 128, 0, st>>>(segs, xqp_ptr, xd_in, n_in, ncols);
                }
                check_kernel("gemm4_m32_wmma_gfx11");
                return;
            }
            if (ncols <= 8 && is_q4) {
                const dim3 grid((unsigned) (total_rows / 16), 1u);
                gemm_batch_wmma_gfx11_kernel<true, 1, 8><<<grid, 128, 0, st>>>(segs, xqp_ptr, xd_in, n_in, ncols);
            } else if (ncols <= 16) {
                const dim3 grid((unsigned) (total_rows / 16), 1u);
                if (is_q4) gemm_batch_wmma_gfx11_kernel<true, 1, 16><<<grid, 128, 0, st>>>(segs, xqp_ptr, xd_in, n_in, ncols);
                else gemm_batch_wmma_gfx11_kernel<false, 1, 16><<<grid, 128, 0, st>>>(segs, xqp_ptr, xd_in, n_in, ncols);
            } else if (ncols <= 32) {
                const dim3 grid((unsigned) (total_rows / 16), 1u);
                if (is_q4) gemm_batch_wmma_gfx11_kernel<true, 2><<<grid, 128, 0, st>>>(segs, xqp_ptr, xd_in, n_in, ncols);
                else gemm_batch_wmma_gfx11_kernel<false, 2><<<grid, 128, 0, st>>>(segs, xqp_ptr, xd_in, n_in, ncols);
            } else if (ncols <= 48) {
                const dim3 grid((unsigned) (total_rows / 16), 1u);
                if (is_q4) gemm_batch_wmma_gfx11_kernel<true, 3><<<grid, 128, 0, st>>>(segs, xqp_ptr, xd_in, n_in, ncols);
                else gemm_batch_wmma_gfx11_kernel<false, 3><<<grid, 128, 0, st>>>(segs, xqp_ptr, xd_in, n_in, ncols);
            } else {
                const dim3 grid((unsigned) (total_rows / 16), (unsigned) ((ncols + 63) / 64));
                if (is_q4) gemm_batch_wmma_gfx11_kernel<true, 4><<<grid, 128, 0, st>>>(segs, xqp_ptr, xd_in, n_in, ncols);
                else gemm_batch_wmma_gfx11_kernel<false, 4><<<grid, 128, 0, st>>>(segs, xqp_ptr, xd_in, n_in, ncols);
            }
            check_kernel(is_q4 ? "gemm4_batch_wmma_gfx11" : "gemm8_batch_wmma_gfx11");
            return;
        }
#endif
#if !defined(__HIPCC__)
        {
            df2_nvfp4_detail::Df2B16Segs b16_segs{};
            b16_segs.n = segs.n;
            b16_segs.total_rows = segs.total_rows;
            for (int i = 0; i < segs.n; ++i) {
                b16_segs.s[i] = df2_nvfp4_detail::Df2B16Seg{
                    segs.s[i].q, segs.s[i].d, segs.s[i].y, segs.s[i].n_out, segs.s[i].row0};
            }
            const char* b16_tag = nullptr;
            if (df2_nvfp4_detail::launch_df2_gemm_b16_tc(is_q4, sm80, b16_segs, xqp_ptr, xd_in, n_in, ncols, st,
                                                         b16_tag)) {
                check_kernel(b16_tag);
                return;
            }
        }
#endif
        if (ncols > 8) {
#if !defined(__HIPCC__)
            if (sm80 && (total_rows & 15) == 0 && (n_in & 511) == 0) {
                {
                    df2_batch_tc_detail::Df2BatchTcSegs btc_segs{};
                    btc_segs.n = segs.n;
                    btc_segs.total_rows = segs.total_rows;
                    for (int i = 0; i < segs.n; ++i) {
                        btc_segs.s[i] = df2_batch_tc_detail::Df2BatchTcSeg{
                            segs.s[i].q, segs.s[i].d, segs.s[i].y, segs.s[i].n_out, segs.s[i].row0};
                    }
                    const char* btc_tag = nullptr;
                    if (df2_batch_tc_detail::launch_df2_gemm_batch_tc(is_q4, sm80, btc_segs, xqp_ptr, xd_in, n_in,
                                                                      ncols, st, btc_tag)) {
                        check_kernel(btc_tag);
                        return;
                    }
                }
                const dim3 grid((unsigned) (total_rows / 16), (unsigned) ((ncols + 63) / 64));
                if (is_q4) poly_launch_pdl(gemm_batch_tc_kernel<true>, grid, dim3(128), 0, st, segs, xqp_ptr, xd_in, n_in, ncols);
                else poly_launch_pdl(gemm_batch_tc_kernel<false>, grid, dim3(128), 0, st, segs, xqp_ptr, xd_in, n_in, ncols);
                check_kernel(is_q4 ? "gemm4_batch_tc" : "gemm8_batch_tc");
                return;
            }
#endif
            const int nb = n_in / 32;
            for (int c0 = 0; c0 < ncols; c0 += 8) {
                const int nc = std::min(8, ncols - c0);
                float* sub_outs[3];
                for (int i = 0; i < n_mats; ++i) sub_outs[i] = outs[i] + (size_t) c0 * (size_t) mats[i]->n_out;
                launch_gemm(mats, sub_outs, n_mats, nullptr, xq_in + (size_t) c0 * (size_t) n_in,
                            xd_in + (size_t) c0 * (size_t) nb, nc, st);
            }
            return;
        }

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
        const bool autotune_on = cuda_detail::cuda_autotune_enabled();
        if (is_q4 && !q4_variant_explicit && sm120_96g_hw && gemm_tc && sm80 && autotune_on && st == cs) {
            df2_q4_sm120::Df2Q4Segs q4s{};
            q4s.n = segs.n;
            q4s.total_rows = segs.total_rows;
            for (int i = 0; i < segs.n; ++i) {
                q4s.s[i] = df2_q4_sm120::Df2Q4Seg{segs.s[i].q, segs.s[i].d, segs.s[i].y, segs.s[i].n_out,
                                                  segs.s[i].row0};
            }
            if (df2_q4_sm120::maybe_launch(sm120_96g_hw, autotune_on, gemm_tc, sm80, is_q4, st == cs,
                                           q4s, xqp_ptr, xd_in, q4_sk_part, q4_sk_part_elems, n_in, ncols, st)) {
                check_kernel("df2_q4_sm120_tc_sk");
                return;
            }
        }
#endif

#if !defined(__HIPCC__)
        if (gemm_tc && sm80 && ncols >= 2 && total_rows >= 1024 && (total_rows & 15) == 0) {
            if (is_q4)
                poly_launch_pdl(gemm_tc_kernel<true>, dim3((unsigned) (total_rows / 16)), dim3(128), 0, st, segs,
                                xqp_ptr, xd_in, n_in, ncols);
            else
                poly_launch_pdl(gemm_tc_kernel<false>, dim3((unsigned) (total_rows / 16)), dim3(128), 0, st, segs,
                                xqp_ptr, xd_in, n_in, ncols);
            check_kernel(is_q4 ? "gemm4_tc" : "gemm8_tc");
            return;
        }
#endif

        if (is_q4) {
            int v4 = q4_variant;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
            if (!q4_variant_explicit && sm120_96g_hw && autotune_on) v4 = 20;
#endif
#if defined(__HIP_PLATFORM_AMD__)
            if (v4 == 0 && hip_rdna34) v4 = total_rows <= 640 ? 31 : 26;
#endif
            if (v4 == 0) v4 = 20;   // measured fastest on RTX 4090 D for N=2048 (4 warps/block, 1 row/warp, unroll 8; STRATA_DF2_GEMM=17 selects 2x2)
            auto run_q4 = [&](auto W_tag, auto R_tag, auto U_tag) {
                constexpr int W = decltype(W_tag)::value;
                constexpr int R = decltype(R_tag)::value;
                constexpr int U = decltype(U_tag)::value;
                const int warps = ((total_rows + 7) / 8) * (8 / R);
                const int grid = (warps + W - 1) / W;
                poly_launch_pdl(gemm4_rows_kernel<W, R, U>, dim3((unsigned) grid), dim3(W * 32), 0, st, segs, xqp_ptr,
                                xd_in, n_in, ncols);
            };
            using std::integral_constant;
            switch (v4) {
            case 26: run_q4(integral_constant<int, 2>{}, integral_constant<int, 2>{}, integral_constant<int, 1>{}); break;
            case 31: run_q4(integral_constant<int, 1>{}, integral_constant<int, 1>{}, integral_constant<int, 1>{}); break;
            case 20: run_q4(integral_constant<int, 4>{}, integral_constant<int, 1>{}, integral_constant<int, 8>{}); break;
            case 13: run_q4(integral_constant<int, 8>{}, integral_constant<int, 2>{}, integral_constant<int, 2>{}); break;
            case 10: run_q4(integral_constant<int, 4>{}, integral_constant<int, 4>{}, integral_constant<int, 2>{}); break;
            case 17:
            default: run_q4(integral_constant<int, 2>{}, integral_constant<int, 2>{}, integral_constant<int, 2>{}); break;
            }
            check_kernel("gemm4_rows");
            return;
        }

        // Q8_0 tuned rows-per-warp table (matches strata dflash2.cu: 20 <=1024, 13 <=3072, 10 >=12000, else 4x8)
        auto run_q8 = [&](auto W_tag, auto R_tag, auto U_tag) {
            constexpr int W = decltype(W_tag)::value;
            constexpr int R = decltype(R_tag)::value;
            constexpr int U = decltype(U_tag)::value;
            const int warps = ((total_rows + 7) / 8) * (8 / R);
            const int grid = (warps + W - 1) / W;
            poly_launch_pdl(gemm8_rows_kernel<W, R, U>, dim3((unsigned) grid), dim3(W * 32), 0, st, segs, xqp_ptr,
                            xd_in, n_in, ncols);
        };
        using std::integral_constant;
        if (q8_tune == 17) {
            run_q8(integral_constant<int, 2>{}, integral_constant<int, 2>{}, integral_constant<int, 2>{});
        } else if (total_rows <= 1024) {
            run_q8(integral_constant<int, 4>{}, integral_constant<int, 1>{}, integral_constant<int, 8>{});
        } else if (total_rows <= 3072) {
            run_q8(integral_constant<int, 8>{}, integral_constant<int, 2>{}, integral_constant<int, 2>{});
        } else {
            run_q8(integral_constant<int, 4>{}, integral_constant<int, 4>{}, integral_constant<int, 2>{});
        }
        check_kernel("gemm8_rows");
    }

    void launch_attention_for(int layer_idx, const SlotRing& sr, const float* qn_in, const float* kblk_in,
                              const float* v_in, const int32_t* pos_dev, const int32_t* epoch_dev, float* part_buf,
                              size_t part_buf_floats, float* ao_out, uint8_t* xqp_out, float* xdp_out, cudaStream_t st,
                              int n_spec = 0, int n_blk_override = 0) {
        const int gqa = cfg.num_heads / cfg.num_kv_heads;
        const int q_tiles = (gqa + 3) / 4;
        const int n_tiles = cfg.num_kv_heads * q_tiles;
        const int win = cfg.use_sliding_window ? cfg.sliding_window : 0;
        const int causal = cfg.is_causal ? 1 : 0;
        const int B = n_blk_override > 0 ? n_blk_override : cfg.block_size;
        const int pq = (B > 8) ? 64 : 32;
        const unsigned gz = (unsigned) ((B + 7) / 8);
        const bool bf16 = (wquant == WeightQuant::kBF16 || wquant == WeightQuant::kNVFP4);

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
        if (df2_sm120_ng::maybe_launch_attn(
                sm120_96g_hw, cuda_detail::cuda_autotune_enabled(), wquant == WeightQuant::kNVFP4, attn_tc, kv_bf16,
                st == cs, qn_in, (const void*) sr.kring_b[layer_idx], (const void*) sr.vring_b[layer_idx], kblk_in,
                v_in, pos_dev, kRing, win, cfg.num_heads, cfg.num_kv_heads, q_tiles, B, causal, part_buf,
                part_buf_floats, sr.tag, epoch_dev,
                n_spec > 0 ? (const uint16_t*) spec_k_b[layer_idx] : (const uint16_t*) nullptr,
                n_spec > 0 ? (const uint16_t*) spec_v_b[layer_idx] : (const uint16_t*) nullptr, n_spec,
                bf16 ? ao_out : (float*) nullptr, bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp_out),
                bf16 ? (float*) nullptr : xdp_out, st)) {
            check_kernel("df2_sm120_ng_attn");
            return;
        }
#else
        (void) part_buf_floats;
#endif

        int attn_chunk_tokens = kAttnChunk;
        int attn_n_chunks = kMaxAttnChunks;
#if defined(__HIP_PLATFORM_AMD__)
        if (hip_wmma && B <= 8) {
            // 128 keys/CTA (17 chunks -> 68 CTAs at n_tiles=4) halves part write+read traffic & merge work on gfx11.
            const int max_keys = (win > 0 ? win : kRing) + B;
            attn_chunk_tokens = 128;
            attn_n_chunks = std::min(kMaxAttnChunks, std::max(1, (max_keys + attn_chunk_tokens - 1) / attn_chunk_tokens));
            if (kv_bf16) {
                attn_part_wmma_gfx11_kernel<true><<<dim3((unsigned) n_tiles, (unsigned) attn_n_chunks), 128, 0, st>>>(
                    qn_in, (const void*) sr.kring_b[layer_idx], (const void*) sr.vring_b[layer_idx], kblk_in, v_in,
                    pos_dev, kRing, win, cfg.num_heads, cfg.num_kv_heads, q_tiles, B, causal, part_buf, sr.tag,
                    epoch_dev, n_spec > 0 ? (const void*) spec_k_b[layer_idx] : nullptr,
                    n_spec > 0 ? (const void*) spec_v_b[layer_idx] : nullptr, n_spec, attn_chunk_tokens);
            } else {
                attn_part_wmma_gfx11_kernel<false><<<dim3((unsigned) n_tiles, (unsigned) attn_n_chunks), 128, 0, st>>>(
                    qn_in, (const void*) sr.kring[layer_idx], (const void*) sr.vring[layer_idx], kblk_in, v_in,
                    pos_dev, kRing, win, cfg.num_heads, cfg.num_kv_heads, q_tiles, B, causal, part_buf, sr.tag,
                    epoch_dev, n_spec > 0 ? (const void*) spec_k_f[layer_idx] : nullptr,
                    n_spec > 0 ? (const void*) spec_v_f[layer_idx] : nullptr, n_spec, attn_chunk_tokens);
            }
            check_kernel("attn_part_wmma_gfx11");
        } else
#elif !defined(__HIPCC__)
        if (attn_tc) {
            if (B <= 8) {
                const int max_keys = (win > 0 ? win : kRing) + B;
                attn_chunk_tokens = 128;
                attn_n_chunks = std::min(kMaxAttnChunks, std::max(1, (max_keys + attn_chunk_tokens - 1) / attn_chunk_tokens));
            }
            if (kv_bf16) {
                poly_launch_pdl(attn_part_tc_kernel<true>, dim3((unsigned) n_tiles, (unsigned) attn_n_chunks, gz),
                                dim3(128), 0, st, qn_in, (const void*) sr.kring_b[layer_idx],
                                (const void*) sr.vring_b[layer_idx], kblk_in, v_in, pos_dev, kRing, win, cfg.num_heads,
                                cfg.num_kv_heads, q_tiles, B, causal, part_buf, sr.tag, epoch_dev,
                                n_spec > 0 ? (const uint16_t*) spec_k_b[layer_idx] : (const uint16_t*) nullptr,
                                n_spec > 0 ? (const uint16_t*) spec_v_b[layer_idx] : (const uint16_t*) nullptr, n_spec,
                                attn_chunk_tokens);
            } else {
                poly_launch_pdl(attn_part_tc_kernel<false>, dim3((unsigned) n_tiles, (unsigned) attn_n_chunks, gz),
                                dim3(128), 0, st, qn_in, (const void*) sr.kring[layer_idx],
                                (const void*) sr.vring[layer_idx], kblk_in, v_in, pos_dev, kRing, win, cfg.num_heads,
                                cfg.num_kv_heads, q_tiles, B, causal, part_buf, sr.tag, epoch_dev,
                                n_spec > 0 ? (const uint16_t*) spec_k_b[layer_idx] : (const uint16_t*) nullptr,
                                n_spec > 0 ? (const uint16_t*) spec_v_b[layer_idx] : (const uint16_t*) nullptr, n_spec,
                                attn_chunk_tokens);
            }
            check_kernel("attn_part_tc");
        } else
#endif
        {
            poly_launch_pdl(attn_part_f32_kernel, dim3((unsigned) n_tiles, (unsigned) kMaxAttnChunks, gz), dim3(128), 0,
                            st, qn_in, sr.kring[layer_idx], sr.vring[layer_idx], kblk_in, v_in, pos_dev, kRing, win,
                            cfg.num_heads, cfg.num_kv_heads, q_tiles, B, causal, part_buf, sr.tag, epoch_dev,
                            n_spec > 0 ? (const float*) spec_k_f[layer_idx] : (const float*) nullptr,
                            n_spec > 0 ? (const float*) spec_v_f[layer_idx] : (const float*) nullptr, n_spec);
            check_kernel("attn_part_f32");
        }

        poly_launch_pdl(attn_merge_kernel, dim3((unsigned) (n_tiles * pq)), dim3(kHd), 0, st, part_buf, pos_dev, win,
                        cfg.num_heads, cfg.num_kv_heads, q_tiles, B, bf16 ? ao_out : (float*) nullptr,
                        bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp_out),
                        bf16 ? (float*) nullptr : xdp_out, attn_chunk_tokens, attn_n_chunks);
        check_kernel("attn_merge");
    }

    void launch_attention(int layer_idx, cudaStream_t st, int n_spec = 0) {
        const SlotRing& sr = ring_of(active_slot);
        launch_attention_for(layer_idx, sr, qn, kblk, v, d_meta + meta_s_off(), d_meta + meta_ep_off(), part,
                             part_floats, ao, xqp, xdp, st, n_spec);
    }

    bool prewarm_nv4_for_solo(std::string& err) {
        if (!df2_nvfp4_detail::nv4_has_ctx(nv4)) return true;
        const int N = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const int HQ = cfg.num_heads * kHd;
        const int TAP_N = (int) cfg.tap_layers.size() * N;
        const int DYN_R = 2 * cfg.conv_kernel_size * (N / cfg.conv_group_size);
        const int R = cfg.selector_rank;
        const int B = cfg.block_size;
        bool scratch_resized = false;
        if (!df2_nvfp4_detail::nv4_prewarm_solo(nv4, wquant == WeightQuant::kNVFP4, N, I, HQ, TAP_N, DYN_R, R, B, cs,
                                                scratch_resized, err)) {
            return false;
        }
        if (scratch_resized) {
            drop_graphs(false);
        }
        return true;
    }

    bool prewarm_nv4_for_batch(int B_all, int M_head, int total_ctx, std::string& err) {
        if (!df2_nvfp4_detail::nv4_has_ctx(nv4)) return true;
        const int N = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const int HQ = cfg.num_heads * kHd;
        const int TAP_N = (int) cfg.tap_layers.size() * N;
        const int DYN_R = 2 * cfg.conv_kernel_size * (N / cfg.conv_group_size);
        const int R = cfg.selector_rank;
        bool scratch_resized = false;
        if (!df2_nvfp4_detail::nv4_prewarm_batch(nv4, wquant == WeightQuant::kNVFP4, N, I, HQ, TAP_N, DYN_R, R,
                                                 B_all, M_head, total_ctx, cs, scratch_resized, err)) {
            return false;
        }
        if (scratch_resized) {
            drop_graphs(false);
        }
        return true;
    }

    bool record_context_kv_for(const SlotRing& sr, int n, const float* h_in, const uint8_t* xq_in, const float* xd_in,
                               const int32_t* pos, const float* rt, float* kc_buf, float* vc_buf, cudaStream_t st,
                               std::string& err, const int32_t* epoch_ptr = nullptr, bool allow_fork_ev = true,
                               float* nv4_kv_tmp_buf = nullptr) {
        try {
            const int32_t* ep = epoch_ptr ? epoch_ptr : (d_meta + meta_ep_off());
            const int KV = cfg.num_kv_heads * kHd;
            const int nv_slot = (st == cs2) ? 1 : 0;
            const bool is_nv4 = (wquant == WeightQuant::kNVFP4 && df2_nvfp4_detail::nv4_has_ctx(nv4));
            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerWeights& L = layers[(size_t) l];
                if (is_nv4) {
                    float* tmp = nv4_kv_tmp_buf ? nv4_kv_tmp_buf : nv4_ctx_kv_tmp;
                    df2_nvfp4_detail::nv4_matmul_kv(nv4, l, h_in, tmp, kc_buf, vc_buf, n, KV, st, nv_slot);
                } else {
                    const MatSlot* ms[2] = {&L.k_proj, &L.v_proj};
                    float* os[2] = {kc_buf, vc_buf};
                    launch_gemm(ms, os, 2, h_in, xq_in, xd_in, n, st);
                }
                if (kv_bf16) {
                    poly_launch_pdl(kv_ring_bf16_kernel, dim3((unsigned) n, (unsigned) cfg.num_kv_heads), dim3(kHd), 0,
                                    st, kc_buf, vc_buf, L.k_norm, pos, rt, sr.kring_b[l], sr.vring_b[l], kRing,
                                    cfg.num_kv_heads, cfg.rms_norm_eps, l == 0 ? sr.tag : (int64_t*) nullptr, ep);
                } else {
                    poly_launch_pdl(kv_ring_kernel, dim3((unsigned) n, (unsigned) cfg.num_kv_heads), dim3(kHd), 0, st,
                                    kc_buf, vc_buf, L.k_norm, pos, rt, sr.kring[l], sr.vring[l], kRing,
                                    cfg.num_kv_heads, cfg.rms_norm_eps, l == 0 ? sr.tag : (int64_t*) nullptr, ep);
                }
                check_kernel("kv_ring");
                if (allow_fork_ev && fork_active) cudaEventRecord(ev_ctx[l], st);
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return true;
    }

    bool record_context_kv(int n, const float* h_in, const uint8_t* xq_in, const float* xd_in, const int32_t* pos,
                           const float* rt, float* kc_buf, float* vc_buf, cudaStream_t st, std::string& err,
                           const int32_t* epoch_ptr = nullptr, bool allow_fork_ev = true,
                           float* nv4_kv_tmp_buf = nullptr) {
        const SlotRing& sr = ring_of(active_slot);
        return record_context_kv_for(sr, n, h_in, xq_in, xd_in, pos, rt, kc_buf, vc_buf, st, err, epoch_ptr,
                                     allow_fork_ev, nv4_kv_tmp_buf);
    }

    bool record_context(const float* taps, int n, cudaStream_t st, std::string& err, bool do_rope,
                        const int32_t* meta_dev = nullptr, bool allow_fork_ev = true) {
        try {
            const int32_t* md = meta_dev ? meta_dev : d_meta;
            const int tap_n = (int) cfg.tap_layers.size() * cfg.hidden_size;
            const bool is_nv4 = (wquant == WeightQuant::kNVFP4 && df2_nvfp4_detail::nv4_has_ctx(nv4));
            const bool bf16 = (wquant == WeightQuant::kBF16 || is_nv4);
            const int nv_slot = (st == cs2) ? 1 : 0;
            if (do_rope) {
                poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) n), dim3(64), 0, st, md + 0, n, rope_inv,
                                rt_ctx);
                check_kernel("rope_table_ctx");
            }
            if (!bf16) {
                poly_launch_pdl(quant_rows_kernel, dim3((unsigned) ((tap_n / 32 + 7) / 8), (unsigned) n), dim3(256), 0,
                                st, taps, tap_n, reinterpret_cast<int8_t*>(xqc), xdc);
                check_kernel("quant_rows_ctx");
            }
            if (is_nv4) {
                df2_nvfp4_detail::nv4_matmul_fc(nv4, taps, fcy, n, st, nv_slot);
            } else {
                const MatSlot* fcm[1] = {&fc_w};
                float* fco[1] = {fcy};
                launch_gemm(fcm, fco, 1, taps, xqc, xdc, n, st);
            }
            poly_launch_pdl(rms_quant_kernel, dim3((unsigned) n), dim3(256), 0, st, fcy, hidden_norm,
                            bf16 ? hctx : (float*) nullptr, cfg.hidden_size, cfg.rms_norm_eps,
                            bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqc),
                            bf16 ? (float*) nullptr : xdc);
            check_kernel("rms_quant_ctx");
            return record_context_kv(n, hctx, xqc, xdc, md + 0, rt_ctx, kc, vc, st, err, md + meta_ep_off(),
                                     allow_fork_ev, nv4_ctx_kv_tmp);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

    bool record_context_early(const float* taps, int n, cudaStream_t st, std::string& err) {
        copy_i32_kernel<<<1, meta_ints(), 0, st>>>(d_meta_early, m_meta_early, meta_ints());
        check_kernel("copy_meta_early");
        return record_context(taps, n, st, err, true, d_meta_early, false);
    }

    bool record_block(cudaStream_t st, std::string& err, bool do_rope, bool wait_ctx,
                      bool save_spec_kv = false, int n_spec = 0) {
        try {
            const int B = cfg.block_size;
            const int N = cfg.hidden_size;
            const int I = cfg.intermediate_size;
            const int G = cfg.conv_group_size;
            const int dyn_stride = 2 * cfg.conv_kernel_size * (N / G);
            const int dyn_half = cfg.conv_kernel_size * (N / G);
            const bool is_nv4 = (wquant == WeightQuant::kNVFP4 && df2_nvfp4_detail::nv4_has_ctx(nv4));
            const bool bf16 = (wquant == WeightQuant::kBF16 || is_nv4);
            const int HQ = cfg.num_heads * kHd;
            const int KV = cfg.num_kv_heads * kHd;

            if (do_rope) {
                poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) B), dim3(64), 0, st, d_meta + meta_blk_off(), B,
                                rope_inv, rt_blk);
                check_kernel("rope_table_blk");
            }

            // Fill block input embeddings h[0..B-1]
            if (embed_kind == EmbedKind::kDeviceBuf) {
                poly_launch_pdl(embed_gather_kernel, dim3((unsigned) ((N + 255) / 256), (unsigned) B), dim3(256), 0, st,
                                static_cast<const uint8_t*>(tok_embd_dev), tok_embd_type, tok_embd_vocab,
                                d_meta + meta_tok_off(), N, h);
                check_kernel("embed_gather");
            } else if (embed_kind == EmbedKind::kCallback) {
                embed_fn(d_meta + meta_tok_off(), B, h, st);
            } else if (embed_kind == EmbedKind::kHostFn) {
                poly_launch_pdl(host_embed_fill_kernel, dim3((unsigned) ((N + 255) / 256)), dim3(256), 0, st,
                                m_anchor_emb, mask_emb_dev, h, N, B);
                check_kernel("host_embed_fill");
            } else {
                err = "dflash2_poly: embedding not bound";
                return false;
            }

            // Layer 0 input RMSNorm
            poly_launch_pdl(rms_quant_kernel, dim3((unsigned) B), dim3(256), 0, st, h, layers[0].input_norm, xn, N,
                            cfg.rms_norm_eps, bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp),
                            bf16 ? (float*) nullptr : xdp);
            check_kernel("rms_quant_l0");

            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerWeights& L = layers[(size_t) l];
                // 1. Attention dynamic conv prepare
                {
                    const MatSlot* m[1] = {&L.attn_conv_proj};
                    float* y[1] = {dyn};
                    launch_gemm(m, y, 1, xn, xqp, xdp, B, st);
                }
                poly_launch_pdl(conv_quant_kernel, dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) B), dim3(256), 0, st,
                                xn, dyn, dyn_stride, L.attn_conv_base, N, G, bf16 ? xc : (float*) nullptr,
                                bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp),
                                bf16 ? (float*) nullptr : xdp, 0);
                check_kernel("conv_quant_attn");

                // 2. Q, K, V fused projection
                if (is_nv4) {
                    df2_nvfp4_detail::nv4_matmul_qkv(nv4, l, xc, gate, q, k, v, B, HQ, KV, st, 0);
                } else {
                    const MatSlot* m[3] = {&L.q_proj, &L.k_proj, &L.v_proj};
                    float* y[3] = {q, k, v};
                    launch_gemm(m, y, 3, xc, xqp, xdp, B, st);
                }

                // 3. Q/K norm + RoPE (fused with 3b save_spec_kv_bf16 on sm120-96g-linux when eligible)
                bool spec_saved = false;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
                if (df2_sm120_ng::maybe_launch_norm_rope_save_spec(
                        sm120_96g_hw, cuda_detail::cuda_autotune_enabled(), is_nv4, st == cs, save_spec_kv, attn_tc,
                        B, q, k, v, L.q_norm, L.k_norm, rt_blk, qn, kblk, spec_k_b[l], spec_v_b[l],
                        cfg.num_heads, cfg.num_kv_heads, cfg.rms_norm_eps, st)) {
                    check_kernel("norm_rope_qk_save_spec_fused");
                    spec_saved = true;
                } else
#endif
                {
                    poly_launch_pdl(norm_rope_qk_kernel, dim3((unsigned) B, (unsigned) (cfg.num_heads + cfg.num_kv_heads)),
                                    dim3(kHd), 0, st, q, k, L.q_norm, L.k_norm, rt_blk, qn, kblk, cfg.num_heads,
                                    cfg.num_kv_heads, cfg.rms_norm_eps);
                    check_kernel("norm_rope_qk");
                }

                // 3b. Wave 2A: stash Block 1's first (B - 1) K/V rows in scratch for zero-pollution chained Block 2
                if (!spec_saved && save_spec_kv && B > 1) {
                    const int cnt = (B - 1) * cfg.num_kv_heads * kHd;
                    const unsigned blks = (unsigned) ((cnt + 255) / 256);
#if defined(__HIP_PLATFORM_AMD__)
                    if (hip_wmma && B <= 8 && kv_bf16 && spec_k_b[l] != nullptr) {
                        poly_launch_pdl(save_spec_kv_bf16_kernel, dim3(blks), dim3(256), 0, st,
                                        kblk, v, spec_k_b[l], spec_v_b[l], cnt);
                        check_kernel("save_spec_kv_bf16");
                    } else
#elif !defined(__HIPCC__)
                    if (attn_tc && spec_k_b[l] != nullptr) {
                        poly_launch_pdl(save_spec_kv_bf16_kernel, dim3(blks), dim3(256), 0, st,
                                        kblk, v, spec_k_b[l], spec_v_b[l], cnt);
                        check_kernel("save_spec_kv_bf16");
                    } else
#endif
                    if (spec_k_f[l] != nullptr) {
                        poly_launch_pdl(save_spec_kv_f32_kernel, dim3(blks), dim3(256), 0, st,
                                        kblk, v, spec_k_f[l], spec_v_f[l], cnt);
                        check_kernel("save_spec_kv_f32");
                    }
                }

                // 4. Synchronize with forked context update for this layer, then GQA attention
                if (wait_ctx && fork_active) cudaStreamWaitEvent(st, ev_ctx[l], 0);
                launch_attention(l, st, n_spec);

                // 5. O projection
                if (is_nv4) {
                    df2_nvfp4_detail::nv4_matmul_o(nv4, l, ao, o, B, st, 0);
                } else {
                    const MatSlot* m[1] = {&L.o_proj};
                    float* y[1] = {o};
                    launch_gemm(m, y, 1, ao, xqp, xdp, B, st);
                }

#if defined(__HIP_PLATFORM_AMD__)
                constexpr unsigned kConvRmsThreads = 256u;
#else
                constexpr unsigned kConvRmsThreads = 1024u;
#endif
                // 6. Attention conv finish + residual + post_attention_layernorm
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
                if (df2_sm120_ng::maybe_launch_conv_rms_quant(
                        sm120_96g_hw, cuda_detail::cuda_autotune_enabled(), is_nv4, st == cs, B, o, dyn + dyn_half,
                        dyn_stride, L.attn_conv_base + 2 * N, h, L.post_attn_norm, xn, N, G, cfg.rms_norm_eps,
                        bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp),
                        bf16 ? (float*) nullptr : xdp, 0, st)) {
                    check_kernel("conv_rms_quant_attn_f4_512");
                } else
#endif
                {
                    poly_launch_pdl(conv_rms_quant_kernel, dim3((unsigned) B), dim3(kConvRmsThreads), 0, st, o,
                                    dyn + dyn_half, dyn_stride, L.attn_conv_base + 2 * N, h, L.post_attn_norm, xn, N,
                                    G, cfg.rms_norm_eps, bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp),
                                    bf16 ? (float*) nullptr : xdp, 0);
                    check_kernel("conv_rms_quant_attn");
                }

                // 7. MLP dynamic conv prepare
                {
                    const MatSlot* m[1] = {&L.mlp_conv_proj};
                    float* y[1] = {dyn};
                    launch_gemm(m, y, 1, xn, xqp, xdp, B, st);
                }
                poly_launch_pdl(conv_quant_kernel, dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) B), dim3(256), 0, st,
                                xn, dyn, dyn_stride, L.mlp_conv_base, N, G, bf16 ? xc : (float*) nullptr,
                                bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp),
                                bf16 ? (float*) nullptr : xdp, 0);
                check_kernel("conv_quant_mlp");

                // 8-10. Gate + Up + SwiGLU + Down projection
                if (is_nv4 && df2_nvfp4_detail::nv4_layer_has_gate_up(nv4, l)) {
                    df2_nvfp4_detail::nv4_matmul_gate_up_down(nv4, l, xc, gate, swi, mlp, B, I, st, 0);
                } else if (is_nv4) {
                    df2_nvfp4_detail::nv4_matmul_gate_up_sep(nv4, l, xc, gate, up, B, st, 0);
                    poly_launch_pdl(swiglu_quant_kernel, dim3((unsigned) ((I / 32 + 7) / 8), (unsigned) B), dim3(256),
                                    0, st, gate, up, I, swi, (int8_t*) nullptr, (float*) nullptr);
                    check_kernel("swiglu_quant");
                    df2_nvfp4_detail::nv4_matmul_down(nv4, l, swi, mlp, B, st, 0);
                } else {
                    {
                        const MatSlot* m[2] = {&L.gate_proj, &L.up_proj};
                        float* y[2] = {gate, up};
                        launch_gemm(m, y, 2, xc, xqp, xdp, B, st);
                    }
                    poly_launch_pdl(swiglu_quant_kernel, dim3((unsigned) ((I / 32 + 7) / 8), (unsigned) B), dim3(256),
                                    0, st, gate, up, I, bf16 ? swi : (float*) nullptr,
                                    bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(xqp),
                                    bf16 ? (float*) nullptr : xdp);
                    check_kernel("swiglu_quant");
                    {
                        const MatSlot* m[1] = {&L.down_proj};
                        float* y[1] = {mlp};
                        launch_gemm(m, y, 1, swi, xqp, xdp, B, st);
                    }
                }

                // 11. MLP conv finish + residual + next layer input_norm (or final norm -> fn)
                const float* next_gamma = (l + 1 < cfg.num_layers) ? layers[(size_t) (l + 1)].input_norm : final_norm;
                float* next_out = (l + 1 < cfg.num_layers) ? xn : fn;
                const bool quant_next = (!bf16) && (l + 1 < cfg.num_layers);
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
                if (df2_sm120_ng::maybe_launch_conv_rms_quant(
                        sm120_96g_hw, cuda_detail::cuda_autotune_enabled(), is_nv4, st == cs, B, mlp, dyn + dyn_half,
                        dyn_stride, L.mlp_conv_base + 2 * N, h, next_gamma, next_out, N, G, cfg.rms_norm_eps,
                        quant_next ? reinterpret_cast<int8_t*>(xqp) : (int8_t*) nullptr,
                        quant_next ? xdp : (float*) nullptr, 0, st)) {
                    check_kernel("conv_rms_quant_mlp_f4_512");
                } else
#endif
                {
                    poly_launch_pdl(conv_rms_quant_kernel, dim3((unsigned) B), dim3(kConvRmsThreads), 0, st, mlp,
                                    dyn + dyn_half, dyn_stride, L.mlp_conv_base + 2 * N, h, next_gamma, next_out, N, G,
                                    cfg.rms_norm_eps, quant_next ? reinterpret_cast<int8_t*>(xqp) : (int8_t*) nullptr,
                                    quant_next ? xdp : (float*) nullptr, 0);
                    check_kernel("conv_rms_quant_mlp");
                }
            }

            // ---- LM head + candidate selector over rows 1..ndraft ----
            const float* mask_rows = fn + N;
            if (!bf16) {
                poly_launch_pdl(quant_rows_kernel, dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) ndraft), dim3(256), 0,
                                st, mask_rows, N, reinterpret_cast<int8_t*>(xqp), xdp);
                check_kernel("quant_rows_sel");
            }

            // Overlap selector hidden_projection on cs2 beside the heavy LM head + topk on cs
            const bool hs_fork = fork_active && cs2 != nullptr && ev_hs[0] != nullptr;
            if (hs_fork) {
                cudaEventRecord(ev_hs[0], st);
                cudaStreamWaitEvent(cs2, ev_hs[0], 0);
                const MatSlot* m[1] = {&sel_proj_w};
                float* y[1] = {hsel};
                launch_gemm(m, y, 1, mask_rows, xqp, xdp, ndraft, cs2);
                cudaEventRecord(ev_hs[1], cs2);
            }

            // Target LM head (NVFP4 native head, universal 2-bit shortlist, planar Q4_0 draft head, or native)
            if (df2_nvfp4_detail::nv4_has_head(nv4) && df2_nvfp4_detail::nv4_has_ctx(nv4)) {
                df2_nvfp4_detail::nv4_matmul_head(nv4, mask_rows, logits, ndraft, st, 0,
                                                  df2_nvfp4_detail::nv4_head_f32_enabled());
                float* cval = reinterpret_cast<float*>(topscratch);
                int32_t* cidx = reinterpret_cast<int32_t*>(topscratch + (size_t) ndraft * kTopBlocks * kTopK);
                poly_launch_pdl(topk_part_kernel, dim3((unsigned) ndraft, (unsigned) kTopBlocks), dim3(256), 0, st,
                                logits, (int) n_dvocab, cval, cidx);
                check_kernel("topk_part_nv4");
                poly_launch_pdl(topk_merge_kernel, dim3((unsigned) ndraft), dim3(256), 0, st, cval, cidx, nullptr,
                                kTopBlocks, topval, toptok);
                check_kernel("topk_merge_nv4");
            } else if (screen_table != nullptr) {
                kernels::native_quantize_q8_1(mask_rows, xq_head, N, ndraft, st);
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && \
    !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
                const uint8_t slice_tier = resolved_solo_screen_slice_tier();
                if (slice_tier < kDf2SliceTierFull) {
                    const Df2HeadSliceSpec spec = df2_head_slice_spec(slice_tier);
                    draft_head_screen_topk_sliced(screen_table, head_w, head_type, xq_head, mask_rows, N, n_dvocab,
                                                  ndraft, kTopK, head_scale, dvocab,
                                                  spec.n0 / 32, spec.v_tail / 32, spec.n1 / 32,
                                                  screen_scratch, topval, toptok, st);
                } else
#endif
                {
                    draft_head_screen_topk(screen_table, head_w, head_type, xq_head, mask_rows, N, n_dvocab, ndraft,
                                           kTopK, head_scale, dvocab, screen_scratch, topval, toptok, st);
                }
            } else if (q4_head != nullptr && fused_topk && N <= 2048 && ndraft <= 8) {
                const int max_b = std::min<int>(kMaxTopBlocks, std::max<int>(1, (int) ((n_dvocab + 255) / 256)));
                int n_blocks = max_b;
                if (sm_count > 0 && sm_count <= max_b) {
                    n_blocks = (max_b / sm_count) * sm_count;
                }
                float* cval = reinterpret_cast<float*>(topscratch);
                int32_t* cidx = reinterpret_cast<int32_t*>(topscratch + (size_t) ndraft * (size_t) n_blocks * kTopK);
                q4_draft_head_gemv_topk(q4_head, mask_rows, q4_act, cval, cidx, N, n_dvocab, ndraft, n_blocks,
                                        head_scale, st);
                poly_launch_pdl(topk_merge_kernel, dim3((unsigned) ndraft), dim3(256), 0, st, cval, cidx, dvocab,
                                n_blocks, topval, toptok);
                check_kernel("topk_merge");
            } else {
                if (q4_head != nullptr) {
                    q4_draft_head_gemv(q4_head, mask_rows, q4_act, logits, N, n_dvocab, ndraft, head_scale, st);
                } else {
                    bool head_scaled = false;
                    if (head_type == 0u) {
                        for (int c0 = 0; c0 < ndraft; c0 += 8) {
                            const int nc = std::min(8, ndraft - c0);
                            gemv_f32(static_cast<const float*>(head_w), mask_rows + (size_t) c0 * N,
                                     logits + (size_t) c0 * n_dvocab, N, (int) n_dvocab, (int) n_dvocab, nc, st);
                        }
                    } else if (head_type == 30u) {
                        for (int c0 = 0; c0 < ndraft; c0 += 8) {
                            const int nc = std::min(8, ndraft - c0);
                            gemv_bf16(static_cast<const uint16_t*>(head_w), mask_rows + (size_t) c0 * N,
                                      logits + (size_t) c0 * n_dvocab, N, (int) n_dvocab, (int) n_dvocab, nc, st);
                        }
                    } else {
                        const size_t gate_bytes =
                            (size_t) B * (is_nv4 ? std::max<size_t>(2u * (size_t) I, (size_t) (HQ + 2 * KV)) : (size_t) I) *
                            sizeof(float);
                        if (head_gemm_fn &&
                            head_gemm_fn(head_w, head_scale, mask_rows, logits, ndraft, (int) n_dvocab, N, st, gate,
                                         gate_bytes)) {
                            head_scaled = true;
                        } else {
                            kernels::native_quantize_q8_1(mask_rows, xq_head, N, ndraft, st);
                            // Measured on RTX 4090 D: direct native_mmvq is ~30-34 us faster than native_mmvq_il on Q6_K (type 14).
                            const bool il_on = (head_type != 14u);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
                            static const bool head_mma_on = env::env_flag_default("STRATA_POLY_DF2_HEAD_MMA", true);
                            if (head_mma_on && wide_mmvq::enabled() &&
                                wide_mmvq::run((int) head_type, head_w, xq_head, logits, N, (int) n_dvocab, ndraft, st)) {
                                // Fast INT8 TC MMA Q6_K/Q5_K/Q4_K/Q8_0 draft head (~2.1x faster than native_mmvq at ndraft=7)
                            } else
#endif
#if defined(STRATA_POLY_HIP_F16_WMMA)
                            if (head_type == 14u &&
                                hip_q6k_head_mul(head_w, xq_head, logits, N, (int) n_dvocab, ndraft, st)) {
                                // gfx1151 1-pass Q6_K LM head (Wave32 GEMV n<=2, INT8 WMMA n=3..64)
                            } else
#endif
                            if (il_on && kernels::native_mmvq_il_supported((int) head_type, ndraft, (int) n_dvocab)) {
                                kernels::native_q8_1_interleave(xq_head, xil_head, N, ndraft, st);
                                kernels::native_mmvq_il((int) head_type, head_w, xq_head, xil_head, logits, N,
                                                        (int) n_dvocab, ndraft, st);
                            } else {
                                const size_t xq_row = kernels::native_q8_1_bytes(N, 1);
                                for (int c0 = 0; c0 < ndraft; c0 += 8) {
                                    const int nc = std::min(8, ndraft - c0);
                                    kernels::native_mmvq(
                                        (int) head_type, head_w,
                                        static_cast<const uint8_t*>(static_cast<const void*>(xq_head)) +
                                            (size_t) c0 * xq_row,
                                        logits + (size_t) c0 * n_dvocab, N, (int) n_dvocab, nc, st);
                                }
                            }
                        }
                    }
                    if (!head_scaled && head_scale != 1.0f) {
                        axpy(logits, head_scale, logits, (int) (ndraft * n_dvocab), false, st);
                    }
                }

                // Top-16 per draft row
                float* cval = reinterpret_cast<float*>(topscratch);
                int32_t* cidx = reinterpret_cast<int32_t*>(topscratch + (size_t) ndraft * kTopBlocks * kTopK);
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
                if (df2_sm120_ng::maybe_launch_topk(sm120_96g_hw, cuda_detail::cuda_autotune_enabled(), is_nv4,
                                                    st == cs, logits, ndraft, (int) n_dvocab, kTopBlocks, cval, cidx,
                                                    dvocab, topval, toptok, st)) {
                    check_kernel("topk_u64");
                } else
#endif
                {
                    poly_launch_pdl(topk_part_kernel, dim3((unsigned) ndraft, (unsigned) kTopBlocks), dim3(256), 0, st,
                                    logits, (int) n_dvocab, cval, cidx);
                    check_kernel("topk_part");
                    poly_launch_pdl(topk_merge_kernel, dim3((unsigned) ndraft), dim3(256), 0, st, cval, cidx, dvocab,
                                    kTopBlocks, topval, toptok);
                    check_kernel("topk_merge");
                }
            }

            if (hs_fork) {
                cudaStreamWaitEvent(st, ev_hs[1], 0);
            } else {
                const MatSlot* m[1] = {&sel_proj_w};
                float* y[1] = {hsel};
                launch_gemm(m, y, 1, mask_rows, xqp, xdp, ndraft, st);
            }

            if (tree_on && d_tree != nullptr && cfg.block_size <= 8) {
                if (cb_q4) {
                    poly_launch_pdl(select_tree_kernel<true>, dim3(1), dim3(256), 0, st, hsel, topval, toptok, pred_cb,
                                    succ_cb, cfg.selector_rank, ndraft, cfg.vocab_size, cfg.output_multiplier,
                                    cfg.logit_softcap, d_meta + meta_anc_off(), out_tok, out_prob,
                                    d_meta + meta_draw_off(), out_q_ids, out_q_p, d_tree, tree_temp, tree_decay,
                                    tree_width);
                } else {
                    poly_launch_pdl(select_tree_kernel<false>, dim3(1), dim3(256), 0, st, hsel, topval, toptok, pred_cb,
                                    succ_cb, cfg.selector_rank, ndraft, cfg.vocab_size, cfg.output_multiplier,
                                    cfg.logit_softcap, d_meta + meta_anc_off(), out_tok, out_prob,
                                    d_meta + meta_draw_off(), out_q_ids, out_q_p, d_tree, tree_temp, tree_decay,
                                    tree_width);
                }
            } else if (cb_q4) {
                poly_launch_pdl(select_kernel<true>, dim3(1), dim3(256), 0, st, hsel, topval, toptok, pred_cb, succ_cb,
                                cfg.selector_rank, ndraft, cfg.vocab_size, cfg.output_multiplier, cfg.logit_softcap,
                                d_meta + meta_anc_off(), out_tok, out_prob, d_meta + meta_draw_off(), out_q_ids,
                                out_q_p);
            } else {
                poly_launch_pdl(select_kernel<false>, dim3(1), dim3(256), 0, st, hsel, topval, toptok, pred_cb, succ_cb,
                                cfg.selector_rank, ndraft, cfg.vocab_size, cfg.output_multiplier, cfg.logit_softcap,
                                d_meta + meta_anc_off(), out_tok, out_prob, d_meta + meta_draw_off(), out_q_ids,
                                out_q_p);
            }
            check_kernel("select");
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return true;
    }

    bool record_round(const float* taps, int n_new, cudaStream_t st, std::string& err) {
        copy_i32_kernel<<<1, meta_ints(), 0, st>>>(d_meta, m_meta, meta_ints());
        check_kernel("copy_meta");
        if (n_new > 0) {
            // Compute both context [0..mh-1] and block [mh..2*mh-1] RoPE tables in one launch before forking
            const int both = 2 * meta_half();
            poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) both), dim3(64), 0, st, d_meta, both, rope_inv,
                            rt_ctx);
            check_kernel("rope_table_both");
            fork_active = fork_default && cs2 != nullptr;
            if (fork_active) {
                cudaEventRecord(ev_fork, st);
                cudaStreamWaitEvent(cs2, ev_fork, 0);
            }
            bool ok = record_context(taps, n_new, fork_active ? cs2 : st, err, false);
            if (fork_active) cudaEventRecord(ev_join, cs2);
            if (ok) ok = record_block(st, err, false, true, chain_on && !tree_on && cfg.block_size >= 2, 0);
            if (fork_active) cudaStreamWaitEvent(st, ev_join, 0);
            fork_active = false;
            return ok;
        } else {
            poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) cfg.block_size), dim3(64), 0, st,
                            d_meta + meta_blk_off(), cfg.block_size, rope_inv, rt_blk);
            check_kernel("rope_table_blk");
            fork_active = fork_default && cs2 != nullptr;
            bool ok = record_block(st, err, false, false, chain_on && !tree_on && cfg.block_size >= 2, 0);
            fork_active = false;
            return ok;
        }
    }

    bool record_round_mega(cudaStream_t st, std::string& err) {
        poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) cfg.block_size), dim3(64), 0, st,
                        d_meta + meta_blk_off(), cfg.block_size, rope_inv, rt_blk);
        check_kernel("rope_table_blk");
        fork_active = fork_default && cs2 != nullptr;
        bool ok = record_block(st, err, false, false, chain_on && !tree_on && cfg.block_size >= 2, 0);
        fork_active = false;
        return ok;
    }

    bool record_round_chain(cudaStream_t st, std::string& err) {
        copy_i32_kernel<<<1, meta_ints(), 0, st>>>(d_meta, m_meta, meta_ints());
        check_kernel("copy_meta_chain");
        poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) cfg.block_size), dim3(64), 0, st,
                        d_meta + meta_blk_off(), cfg.block_size, rope_inv, rt_blk);
        check_kernel("rope_table_chain");
        fork_active = fork_default && cs2 != nullptr;
        bool ok = record_block(st, err, false, false, false, cfg.block_size - 1);
        fork_active = false;
        return ok;
    }

    void maybe_preload_batch_tc() const noexcept {
#if !defined(__HIP_PLATFORM_AMD__)
        if (!batch_tc_preloaded && sm80 && df2_ctx_batch_tc_enabled()) {
            df2_batch_tc_detail::preload_df2_gemm_batch_tc();
            batch_tc_preloaded = true;
        }
#endif
    }

    bool capture_chain_graph(std::string& err) {
        if (exec_chain) return true;
        maybe_preload_batch_tc();
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: cudaStreamBeginCapture(chain) failed";
            return false;
        }
        bool ok = false;
        {
            Df2PdlScope pdl(pdl_on);
            ok = record_round_chain(cs, err);
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&exec_chain, graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: chain graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(exec_chain, cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool capture_mega_graph(std::string& err) {
        if (exec_mega) return true;
        maybe_preload_batch_tc();
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: cudaStreamBeginCapture(mega) failed";
            return false;
        }
        bool ok = false;
        {
            Df2PdlScope pdl(pdl_on);
            ok = record_round_mega(cs, err);
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&exec_mega, graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: mega graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(exec_mega, cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool capture_graph(int n_new, const float* taps, std::string& err) {
        if (exec[n_new]) return true;
        maybe_preload_batch_tc();
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: cudaStreamBeginCapture failed";
            return false;
        }
        bool ok = false;
        {
            Df2PdlScope pdl(pdl_on);
            ok = record_round(taps, n_new, cs, err);
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&exec[n_new], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(exec[n_new], cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool capture_early_graph(int n, const float* taps, std::string& err) {
        if (n < 1 || n > kLandingRows) return false;
        if (exec_ctx[n]) return true;
        maybe_preload_batch_tc();
        if (cudaStreamBeginCapture(early, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: cudaStreamBeginCapture(early) failed";
            return false;
        }
        bool ok = false;
        {
            Df2PdlScope pdl(pdl_on);
            ok = record_context_early(taps, n, early, err);
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(early, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&exec_ctx[n], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: early commit graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        const cudaError_t ue = cudaGraphUpload(exec_ctx[n], early);
        const cudaError_t se = cudaStreamSynchronize(early);
        if (ue != cudaSuccess || se != cudaSuccess) {
            cudaGraphExecDestroy(exec_ctx[n]);
            exec_ctx[n] = nullptr;
            err = std::string("dflash2_poly: early commit graph upload failed: ") +
                  cudaGetErrorString(ue != cudaSuccess ? ue : se);
            return false;
        }
        return true;
    }

    bool ensure_ctx_batch() {
        maybe_preload_batch_tc();
        if (ctx_batch) return true;
        const bool is_nv4 = (wquant == WeightQuant::kNVFP4);
        const size_t N = (size_t) cfg.hidden_size;
        const size_t tap_n = std::max<size_t>(cfg.tap_layers.size(), 1) * N;
        const size_t KV = (size_t) cfg.num_kv_heads * (size_t) kHd;
        auto try_alloc = [&](int B) -> bool {
            auto* cb = new CtxBatch();
            cb->cap = B;
            auto dev = [&](auto** p, size_t cnt) {
                using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
                return cudaMalloc((void**) p, cnt * sizeof(T)) == cudaSuccess;
            };
            const bool ok = dev(&cb->pos, (size_t) B) && dev(&cb->rt, (size_t) B * 128) &&
                            (is_nv4 || (dev(&cb->xqc, (size_t) B * tap_n + 4096) &&
                                        dev(&cb->xdc, (size_t) B * (tap_n / 32) + 64))) &&
                            dev(&cb->fcy, (size_t) B * N) && dev(&cb->hctx, (size_t) B * N) &&
                            dev(&cb->kc, (size_t) B * KV) && dev(&cb->vc, (size_t) B * KV) &&
                            (!is_nv4 || dev(&cb->nv4_kv_tmp, (size_t) B * 2u * KV));
            if (!ok) {
                (void) cudaGetLastError();
                ctx_batch = cb;
                free_ctx_batch();
                return false;
            }
            ctx_batch = cb;
            return true;
        };
        if (is_nv4) return try_alloc(CtxBatch::kBNv4);
        if (sm80 && wquant != WeightQuant::kBF16 && df2_ctx_batch_tc_enabled()) {
            size_t free_b = 0, tot_b = 0;
            if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
                const uint64_t free_avail = static_cast<uint64_t>(vram_cap_free_bytes(sizing_free_bytes(free_b), device));
                if (free_avail > (uint64_t(512) << 20) && try_alloc(CtxBatch::kBFast)) {
                    return true;
                }
            } else {
                (void) cudaGetLastError();
            }
        }
        return try_alloc(CtxBatch::kB);
    }
};

// ============================================================================
// Public DFlash2Drafter implementation
// ============================================================================

DFlash2Drafter::DFlash2Drafter() : impl_(new Impl()) {}
DFlash2Drafter::~DFlash2Drafter() {
    if (impl_ && impl_->timing && rounds > 0) {
        std::fprintf(stderr,
                     "dflash2_poly: timing (%lld rounds): avg draft=%.3f ms, gpu=%.3f ms, head=%.3f ms "
                     "(screen=%d, q4=%d, graphs=%d, n_dvocab=%lld)\n",
                     (long long) rounds, ms_draft / (double) rounds, ms_gpu / (double) rounds,
                     ms_head / (double) rounds, impl_->screen_table ? 1 : 0, impl_->q4_head ? 1 : 0,
                     impl_->graphs_on ? 1 : 0, (long long) impl_->n_dvocab);
    }
    delete impl_;
}

bool DFlash2Drafter::validate_taps(int target_n_layer, std::string& err) const {
    if (!impl_ || impl_->cfg.tap_layers.empty()) {
        err = "dflash2_poly: tap_layers is empty";
        return false;
    }
    for (size_t i = 0; i < impl_->cfg.tap_layers.size(); ++i) {
        const int t = impl_->cfg.tap_layers[i];
        if (t < 0 || (target_n_layer > 0 && t >= target_n_layer)) {
            err = "dflash2_poly: tap layer " + std::to_string(t) + " out of range [0, " +
                  std::to_string(target_n_layer) + ")";
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            if (impl_->cfg.tap_layers[j] == t) {
                err = "dflash2_poly: duplicate tap layer " + std::to_string(t);
                return false;
            }
        }
    }
    return true;
}

bool DFlash2Drafter::load(const std::string& path, int device, std::string& err, const LoadOptions& opts) {
    impl_->release_all();
    batch_calls = 0;
    namespace fs = std::filesystem;
    std::string cfg_path, st_path;
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        cfg_path = (fs::path(path) / "config.json").string();
        st_path = (fs::path(path) / "model.safetensors").string();
    } else {
        st_path = path;
        cfg_path = (fs::path(path).parent_path() / "config.json").string();
    }

    // 1. Parse config.json
    std::string cfg_text;
    {
        std::ifstream f(cfg_path, std::ios::binary);
        if (!f) {
            err = "dflash2_poly: cannot open " + cfg_path;
            return false;
        }
        cfg_text.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    JsonVal jcfg;
    std::string jerr;
    if (!JsonParser(cfg_text).parse(jcfg, jerr) || jcfg.type != JsonVal::kObj) {
        err = "dflash2_poly: malformed " + cfg_path + " (" + jerr + ")";
        return false;
    }

    Config& C = impl_->cfg;
    C = Config{};
    auto get_i = [&](const JsonVal& obj, const char* k, int def) -> int {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? (int) v->i64 : def;
    };
    auto get_i64 = [&](const JsonVal& obj, const char* k, int64_t def) -> int64_t {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? v->i64 : def;
    };
    auto get_f = [&](const JsonVal& obj, const char* k, float def) -> float {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? (float) v->num : def;
    };
    auto get_d = [&](const JsonVal& obj, const char* k, double def) -> double {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? v->num : def;
    };
    auto get_b = [&](const JsonVal& obj, const char* k, bool def) -> bool {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kBool) ? v->b : def;
    };

    C.hidden_size = get_i(jcfg, "hidden_size", 0);
    C.num_layers = get_i(jcfg, "num_hidden_layers", 0);
    C.num_heads = get_i(jcfg, "num_attention_heads", 0);
    C.num_kv_heads = get_i(jcfg, "num_key_value_heads", 0);
    C.head_dim = get_i(jcfg, "head_dim", 128);
    C.intermediate_size = get_i(jcfg, "intermediate_size", 0);
    C.vocab_size = get_i64(jcfg, "draft_vocab_size", get_i64(jcfg, "vocab_size", 0));
    C.block_size = get_i(jcfg, "block_size", 8);
    C.sliding_window = get_i(jcfg, "sliding_window", 2048);
    C.use_sliding_window = get_b(jcfg, "use_sliding_window", true);
    const bool def_causal = (opts.default_is_causal >= 0) ? (opts.default_is_causal != 0) : true;
    C.is_causal = get_b(jcfg, "is_causal", def_causal);
    C.use_gemma_norm = get_b(jcfg, "use_gemma_norm", false);
    C.rms_norm_eps = get_f(jcfg, "rms_norm_eps", 1e-6f);
    double rope_theta_d = get_d(jcfg, "rope_theta", 10000.0);
    if (const JsonVal* rs = jcfg.get("rope_scaling")) rope_theta_d = get_d(*rs, "rope_theta", rope_theta_d);
    if (const JsonVal* rp = jcfg.get("rope_parameters")) rope_theta_d = get_d(*rp, "rope_theta", rope_theta_d);
    C.rope_theta = (float) rope_theta_d;

    if (opts.ring_window_fallback && !C.use_sliding_window) {
        C.use_sliding_window = true;
        C.sliding_window = kRing - 16;
        std::fprintf(stderr,
                     "strata-poly: dflash2_poly: config has use_sliding_window=false; enabling bounded %d-token "
                     "drafter ring fallback (target remains full-context lossless)\n",
                     C.sliding_window);
    }

    const JsonVal* dc = jcfg.get("dflash_config");
    if (!dc || dc->type != JsonVal::kObj) {
        err = "dflash2_poly: config.json missing dflash_config object";
        return false;
    }
    C.block_size = get_i(*dc, "block_size", C.block_size);
    C.mask_token_id = get_i(*dc, "mask_token_id", -1);
    C.conv_kernel_size = get_i(*dc, "conv_kernel_size", 2);
    C.conv_group_size = get_i(*dc, "conv_group_size", 16);
    C.selector_rank = get_i(*dc, "selector_rank", 256);
    C.selector_top_k = get_i(*dc, "selector_top_k", 16);
    C.output_multiplier = get_f(*dc, "output_multiplier", 1.0f);
    C.logit_softcap = get_f(*dc, "final_logit_softcapping", 0.0f);
    if (const JsonVal* tl = dc->get("target_layer_ids"); tl && tl->type == JsonVal::kArr) {
        for (const auto& x : tl->arr) {
            if (x.type != JsonVal::kNum) {
                err = "dflash2_poly: non-numeric entry in target_layer_ids";
                return false;
            }
            C.tap_layers.push_back((int) x.i64);
        }
    }

    // Strict config & tap bounds validation
    if (!validate_taps(opts.target_n_layer, err)) return false;
    if (opts.target_n_embd > 0 && C.hidden_size != opts.target_n_embd) {
        err = "dflash2_poly: hidden_size " + std::to_string(C.hidden_size) + " != target n_embd " +
              std::to_string(opts.target_n_embd);
        return false;
    }
    if (opts.target_n_vocab > 0 && C.vocab_size > opts.target_n_vocab) {
        err = "dflash2_poly: draft vocab " + std::to_string(C.vocab_size) + " > target n_vocab " +
              std::to_string(opts.target_n_vocab);
        return false;
    }
    if (C.hidden_size <= 0 || C.hidden_size % 512 != 0 || C.hidden_size > 16384 ||
        C.intermediate_size <= 0 || C.intermediate_size % 512 != 0 ||
        C.num_layers < 1 || C.num_layers > 8 || C.head_dim != kHd ||
        C.num_kv_heads < 1 || C.num_kv_heads > 16 || C.num_heads < C.num_kv_heads ||
        C.num_heads % C.num_kv_heads != 0 || (C.num_heads % 4) != 0 ||
        C.block_size < 2 || C.block_size > kMaxBlockRows || C.conv_kernel_size != 2 ||
        C.conv_group_size <= 0 || C.hidden_size % C.conv_group_size != 0 ||
        ((2 * C.conv_kernel_size * (C.hidden_size / C.conv_group_size)) % 16) != 0 ||
        C.selector_rank != 256 || C.selector_top_k != kTopK ||
        (C.use_sliding_window && (C.sliding_window < C.block_size || C.sliding_window + 16 > kRing)) ||
        C.vocab_size <= 0 || C.mask_token_id < 0 || C.mask_token_id >= C.vocab_size) {
        err = "dflash2_poly: unsupported drafter geometry in " + cfg_path;
        return false;
    }

    // 2. Open model.safetensors & detect weight quantization mode (including native ModelOpt NVFP4)
    SafeTensorsFile st;
    if (!st.open(st_path, err)) return false;

    const SafeTensorsFile::Entry* fc_probe = st.find("fc.weight");
    const bool st_is_nvfp4 = (fc_probe != nullptr && fc_probe->dtype == "U8" && st.find("fc.weight_scale") != nullptr);

    WeightQuant wq = opts.quant;
    const char* qenv = env::env_nonempty_str("STRATA_POLY_DF2_QUANT");
    if (wq == WeightQuant::kAuto) {
        if (qenv != nullptr) {
            if (std::strcmp(qenv, "bf16") == 0 || std::strcmp(qenv, "BF16") == 0) wq = WeightQuant::kBF16;
            else if (std::strcmp(qenv, "q8_0") == 0 || std::strcmp(qenv, "Q8_0") == 0 || std::strcmp(qenv, "q8") == 0)
                wq = WeightQuant::kQ8_0;
            else if (std::strcmp(qenv, "q4_0") == 0 || std::strcmp(qenv, "Q4_0") == 0 || std::strcmp(qenv, "q4") == 0)
                wq = WeightQuant::kQ4_0;
            else if (std::strcmp(qenv, "nvfp4") == 0 || std::strcmp(qenv, "NVFP4") == 0)
                wq = WeightQuant::kNVFP4;
            else
                wq = st_is_nvfp4 ? WeightQuant::kNVFP4 : WeightQuant::kQ4_0;
        } else if (st_is_nvfp4 && df2_nvfp4_detail::nv4_device_supported(device)) {
            wq = WeightQuant::kNVFP4;
        } else {
            // Q4_0 saves ~302 MiB VRAM vs Q8_0 (fitting +320 more GPU experts) and runs 2x faster with gfx11/CUDA TC;
            // target verification stays 100% lossless. Override with STRATA_POLY_DF2_QUANT=q8_0|bf16.
            wq = WeightQuant::kQ4_0;
        }
    }
    if (st_is_nvfp4 && wq != WeightQuant::kNVFP4) {
        if (!df2_nvfp4_detail::nv4_device_supported(device)) {
            err = "dflash2_poly: ModelOpt NVFP4 drafter checkpoint requires CUDA SM120+ (Blackwell) with CUDA >= 12.8";
        } else {
            err = "dflash2_poly: ModelOpt NVFP4 drafter checkpoint cannot be loaded with non-NVFP4 weight quant";
        }
        return false;
    }
    if (!st_is_nvfp4 && wq == WeightQuant::kNVFP4) {
        err = "dflash2_poly: WeightQuant::kNVFP4 requested on a non-NVFP4 checkpoint";
        return false;
    }
    if (wq == WeightQuant::kNVFP4 && !df2_nvfp4_detail::nv4_device_supported(device)) {
        err = "dflash2_poly: WeightQuant::kNVFP4 requires CUDA SM120+ (Blackwell) with CUDA >= 12.8";
        return false;
    }
    const bool is_nv4 = (wq == WeightQuant::kNVFP4);
    const WeightQuant mat_blob_wq = is_nv4 ? WeightQuant::kBF16 : wq;
    impl_->wquant = wq;
#if defined(STRATA_USE_HIP)
    // Default to exact BF16 selector codebooks on HIP (~60 KiB/rd, zero 4-bit rerank noise); env override still applies.
    impl_->cb_q4 = env::env_flag_default("STRATA_POLY_DF2_CB_Q4", opts.codebook_q4, env::BoolParse::OneFirst);
#else
    impl_->cb_q4 = env::env_flag_default("STRATA_POLY_DF2_CB_Q4", true, env::BoolParse::OneFirst);
#endif
    impl_->head_q4 = opts.head_q4;
    impl_->head_screen = !impl_->head_q4 && (opts.head_screen || draft_head_screen_enabled());

    const int N = C.hidden_size;
    const int I = C.intermediate_size;
    const int HQ = C.num_heads * kHd;
    const int KV = C.num_kv_heads * kHd;
    const int TAP_N = (int) C.tap_layers.size() * N;
    const int DYN_R = 2 * C.conv_kernel_size * (N / C.conv_group_size);
    const int R = C.selector_rank;

    struct PlanItem {
        std::string name;
        enum Kind { kMat, kNormF32, kBaseF32, kCodebook } kind;
        int64_t rows = 0, cols = 0;
        size_t dst_off = 0, dst_bytes = 0;
        bool gemma_add1 = false;
    };
    std::vector<PlanItem> plan;
    size_t blob_bytes = 0;
    size_t max_src_bytes = 0;

    auto add_item = [&](const std::string& name, PlanItem::Kind kind, int64_t rows, int64_t cols,
                        bool gemma_add1 = false) -> bool {
        const SafeTensorsFile::Entry* e = st.find(name);
        if (!e) {
            err = "dflash2_poly: missing tensor '" + name + "' in " + st_path;
            return false;
        }
        if (e->dtype != "BF16" && e->dtype != "F32") {
            err = "dflash2_poly: tensor '" + name + "' has unsupported dtype " + e->dtype;
            return false;
        }
        if (e->elements() != rows * cols) {
            err = "dflash2_poly: tensor '" + name + "' element count mismatch (got " + std::to_string(e->elements()) +
                  ", expected " + std::to_string(rows * cols) + ")";
            return false;
        }
        const size_t src_b = (size_t) (e->end - e->begin);
        max_src_bytes = std::max(max_src_bytes, src_b);

        size_t dst_b = 0;
        if (kind == PlanItem::kMat) {
            if (mat_blob_wq == WeightQuant::kBF16) dst_b = (size_t) rows * (size_t) cols * 2u;
            else if (mat_blob_wq == WeightQuant::kQ8_0) dst_b = (size_t) rows * (size_t) (cols / 32) * 34u;
            else dst_b = (size_t) rows * (size_t) (cols / 32) * 18u;
        } else if (kind == PlanItem::kNormF32 || kind == PlanItem::kBaseF32) {
            dst_b = (size_t) rows * (size_t) cols * 4u;
        } else {   // kCodebook
            dst_b = impl_->cb_q4 ? ((size_t) rows * (size_t) (cols / 32) * 18u) : ((size_t) rows * (size_t) cols * 2u);
        }
        blob_bytes = align256(blob_bytes);
        plan.push_back(PlanItem{name, kind, rows, cols, blob_bytes, dst_b, gemma_add1});
        blob_bytes += dst_b;
        return true;
    };

    const bool gn = C.use_gemma_norm;
    if (!is_nv4) {
        if (!add_item("fc.weight", PlanItem::kMat, N, TAP_N)) return false;
    }
    if (!add_item("hidden_norm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
    if (!add_item("norm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
    if (!add_item("candidate_selector.hidden_projection.weight", PlanItem::kMat, R, N)) return false;
    if (!add_item("candidate_selector.predecessor_codebook", PlanItem::kCodebook, C.vocab_size, R)) return false;
    if (!add_item("candidate_selector.successor_codebook", PlanItem::kCodebook, C.vocab_size, R)) return false;

    for (int l = 0; l < C.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        if (!add_item(p + "input_layernorm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
        if (!add_item(p + "post_attention_layernorm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
        if (!add_item(p + "self_attn.q_norm.weight", PlanItem::kNormF32, 1, kHd, gn)) return false;
        if (!add_item(p + "self_attn.k_norm.weight", PlanItem::kNormF32, 1, kHd, gn)) return false;
        if (!add_item(p + "attention_conv.base_kernel", PlanItem::kBaseF32, 4, N)) return false;
        if (!add_item(p + "mlp_conv.base_kernel", PlanItem::kBaseF32, 4, N)) return false;
        if (!add_item(p + "attention_conv.kernel_projection.weight", PlanItem::kMat, DYN_R, N)) return false;
        if (!add_item(p + "mlp_conv.kernel_projection.weight", PlanItem::kMat, DYN_R, N)) return false;
        if (!is_nv4) {
            if (!add_item(p + "self_attn.q_proj.weight", PlanItem::kMat, HQ, N)) return false;
            if (!add_item(p + "self_attn.k_proj.weight", PlanItem::kMat, KV, N)) return false;
            if (!add_item(p + "self_attn.v_proj.weight", PlanItem::kMat, KV, N)) return false;
            if (!add_item(p + "self_attn.o_proj.weight", PlanItem::kMat, N, HQ)) return false;
            if (!add_item(p + "mlp.gate_proj.weight", PlanItem::kMat, I, N)) return false;
            if (!add_item(p + "mlp.up_proj.weight", PlanItem::kMat, I, N)) return false;
            if (!add_item(p + "mlp.down_proj.weight", PlanItem::kMat, N, I)) return false;
        }
    }
    blob_bytes = align256(blob_bytes);

    // 4. Allocate device weight arena & convert/tile directly on GPU
    impl_->device = device;
    const OnDevice on_dev(device);
    impl_->sm80 = cuda_sm80_or_newer(device);
#if defined(__HIP_PLATFORM_AMD__)
    impl_->hip_wmma = hip_is_gfx11_wmma(device) && (C.block_size <= 8);
    if (!env::env_flag_default("STRATA_DFLASH_WMMA", true)) impl_->hip_wmma = false;
    impl_->kv_bf16 = impl_->hip_wmma;  // FP16 KV ring on gfx11 WMMA: halves KV DRAM BW and ring VRAM
    if (!env::env_flag_default("STRATA_POLY_DF2_KV_BF16", true)) impl_->kv_bf16 = false;
    impl_->hip_wmma_gemm_min_cols = 2;
    if (const char* e = env::env_nonempty_str("STRATA_POLY_DF2_HIP_WMMA_MIN_COLS")) {
        const int v = std::atoi(e);
        if (v > 0) impl_->hip_wmma_gemm_min_cols = v;
    }
    impl_->hip_rdna34 = hip_is_rdna34(device);
    impl_->fork_default = false;
#else
    impl_->attn_tc = impl_->sm80;
    if (!env::env_flag_default("STRATA_POLY_DF2_ATTN_TC", true)) impl_->attn_tc = false;
    impl_->kv_bf16 = impl_->attn_tc;
    if (!env::env_flag_default("STRATA_POLY_DF2_KV_BF16", true)) impl_->kv_bf16 = false;
    impl_->gemm_tc = env::env_flag_default("STRATA_POLY_DF2_GEMM_TC", impl_->sm80);
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    impl_->sm120_96g_hw = df2_q4_sm120::eligible_hw(device) && df2_sm120_ng::eligible_hw(device);
#endif
    impl_->fork_default = true;
    impl_->maybe_preload_batch_tc();
#endif
    impl_->fork_default = env::env_flag_default("STRATA_POLY_DF2_FORK", impl_->fork_default, env::BoolParse::OneFirst);
    if (const char* e = env::env_nonempty_str("STRATA_DF2_GEMM")) {
        const int v = std::atoi(e);
        if (v > 0) {
            impl_->q4_variant = v;
            impl_->q4_variant_explicit = true;
            impl_->q8_tune = v;
        }
    }
    {
#if !defined(__HIP_PLATFORM_AMD__)
        impl_->pdl_on = env::env_flag_default("STRATA_POLY_DF2_PDL", true);
#else
        impl_->pdl_on = false;
#endif
    }
    {
#if !defined(__HIP_PLATFORM_AMD__)
        impl_->fused_topk = env::env_flag_default("STRATA_POLY_DF2_FUSED_TOPK", true);
#else
        impl_->fused_topk = env::env_flag_default("STRATA_POLY_DF2_FUSED_TOPK", false, env::BoolParse::OneFirst);
#endif
    }
    impl_->sm_count = 0;
    if (cudaDeviceGetAttribute(&impl_->sm_count, cudaDevAttrMultiProcessorCount, impl_->device) != cudaSuccess) {
        (void) cudaGetLastError();
        impl_->sm_count = 0;
    }

    if (cudaMalloc((void**) &impl_->blob, blob_bytes) != cudaSuccess) {
        err = "dflash2_poly: failed allocating " + std::to_string(blob_bytes >> 20) + " MiB weight arena";
        impl_->release_all();
        return false;
    }
    impl_->vram += blob_bytes;

    uint8_t* tmp_dev = nullptr;
    if (cudaMalloc((void**) &tmp_dev, max_src_bytes) != cudaSuccess) {
        err = "dflash2_poly: failed allocating upload staging buffer";
        impl_->release_all();
        return false;
    }
    struct TmpGuard {
        uint8_t* p;
        ~TmpGuard() {
            if (p) cudaFree(p);
        }
    } tmp_guard{tmp_dev};

    std::ifstream sf(st_path, std::ios::binary);
    if (!sf) {
        err = "dflash2_poly: cannot reopen " + st_path;
        impl_->release_all();
        return false;
    }
    std::vector<uint8_t> hbuf;
    std::unordered_map<std::string, size_t> slot_off;
    for (const PlanItem& item : plan) {
        const SafeTensorsFile::Entry* e = st.find(item.name);
        if (!st.read_into(sf, *e, hbuf, err)) {
            impl_->release_all();
            return false;
        }
        const int64_t nel = item.rows * item.cols;
        uint8_t* dst = impl_->blob + item.dst_off;
        slot_off[item.name] = item.dst_off;

        if (item.kind == PlanItem::kNormF32 || item.kind == PlanItem::kBaseF32) {
            if (e->dtype == "F32") {
                if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
                if (item.gemma_add1) {
                    add_const_f32_kernel<<<(unsigned) ((nel + 255) / 256), 256>>>(reinterpret_cast<float*>(dst),
                                                                                  (size_t) nel, 1.0f);
                }
            } else {
                if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
                bf16_to_f32_kernel<<<(unsigned) ((nel + 255) / 256), 256>>>(
                    reinterpret_cast<const uint16_t*>(tmp_dev), reinterpret_cast<float*>(dst), (size_t) nel,
                    item.gemma_add1 ? 1.0f : 0.0f);
            }
        } else if (item.kind == PlanItem::kCodebook) {
            if (e->dtype != "BF16") {
                err = "dflash2_poly: codebook '" + item.name + "' must be BF16";
                impl_->release_all();
                return false;
            }
            if (!impl_->cb_q4) {
                if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
            } else {
                if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
                const int64_t nblk = nel / 32;
                bf16_to_q4_rows_kernel<<<(unsigned) ((nblk + 255) / 256), 256>>>(
                    reinterpret_cast<const uint16_t*>(tmp_dev), dst, nblk);
            }
        } else {   // kMat
            if (e->dtype != "BF16") {
                err = "dflash2_poly: matrix '" + item.name + "' must be BF16";
                impl_->release_all();
                return false;
            }
            if (mat_blob_wq == WeightQuant::kBF16) {
                if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
            } else {
                if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2_poly: upload failed for " + item.name;
                    impl_->release_all();
                    return false;
                }
                const int64_t nblk = nel / 32;
                if (mat_blob_wq == WeightQuant::kQ8_0) {
                    bf16_to_q8_tile_kernel<<<(unsigned) ((nblk + 255) / 256), 256>>>(
                        reinterpret_cast<const uint16_t*>(tmp_dev), reinterpret_cast<int8_t*>(dst),
                        reinterpret_cast<__half*>(dst + (size_t) nel), (int) item.cols, nblk);
                } else {
                    bf16_to_q4_tile_kernel<<<(unsigned) ((nblk + 255) / 256), 256>>>(
                        reinterpret_cast<const uint16_t*>(tmp_dev), dst,
                        reinterpret_cast<__half*>(dst + (size_t) nel / 2), (int) item.cols, nblk);
                }
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = std::string("dflash2_poly: GPU conversion failed for ") + item.name + ": " +
                  cudaGetErrorString(cudaGetLastError());
            impl_->release_all();
            return false;
        }
    }

    auto mat_slot = [&](const std::string& name, int rows, int cols) {
        return Impl::MatSlot{slot_off.at(name), rows, cols, mat_blob_wq};
    };
    auto f32_ptr = [&](const std::string& name) -> const float* {
        return reinterpret_cast<const float*>(impl_->blob + slot_off.at(name));
    };

    if (!is_nv4) {
        impl_->fc_w = mat_slot("fc.weight", N, TAP_N);
    }
    impl_->sel_proj_w = mat_slot("candidate_selector.hidden_projection.weight", R, N);
    impl_->hidden_norm = f32_ptr("hidden_norm.weight");
    impl_->final_norm = f32_ptr("norm.weight");
    impl_->pred_cb = reinterpret_cast<const uint16_t*>(impl_->blob + slot_off.at("candidate_selector.predecessor_codebook"));
    impl_->succ_cb = reinterpret_cast<const uint16_t*>(impl_->blob + slot_off.at("candidate_selector.successor_codebook"));

    impl_->layers.resize((size_t) C.num_layers);
    for (int l = 0; l < C.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Impl::LayerWeights& L = impl_->layers[(size_t) l];
        L.input_norm = f32_ptr(p + "input_layernorm.weight");
        L.post_attn_norm = f32_ptr(p + "post_attention_layernorm.weight");
        L.q_norm = f32_ptr(p + "self_attn.q_norm.weight");
        L.k_norm = f32_ptr(p + "self_attn.k_norm.weight");
        L.attn_conv_base = f32_ptr(p + "attention_conv.base_kernel");
        L.mlp_conv_base = f32_ptr(p + "mlp_conv.base_kernel");
        L.attn_conv_proj = mat_slot(p + "attention_conv.kernel_projection.weight", DYN_R, N);
        L.mlp_conv_proj = mat_slot(p + "mlp_conv.kernel_projection.weight", DYN_R, N);
        if (!is_nv4) {
            L.q_proj = mat_slot(p + "self_attn.q_proj.weight", HQ, N);
            L.k_proj = mat_slot(p + "self_attn.k_proj.weight", KV, N);
            L.v_proj = mat_slot(p + "self_attn.v_proj.weight", KV, N);
            L.o_proj = mat_slot(p + "self_attn.o_proj.weight", N, HQ);
            L.gate_proj = mat_slot(p + "mlp.gate_proj.weight", I, N);
            L.up_proj = mat_slot(p + "mlp.up_proj.weight", I, N);
            L.down_proj = mat_slot(p + "mlp.down_proj.weight", N, I);
        }
    }

    if (is_nv4) {
        impl_->nv4 = df2_nvfp4_detail::nv4_create();
        auto nv4_lookup = [&](const std::string& name, std::string& dtype_out, int64_t& elems_out) -> bool {
            const SafeTensorsFile::Entry* e = st.find(name);
            if (!e) return false;
            dtype_out = e->dtype;
            elems_out = e->elements();
            return true;
        };
        auto nv4_read = [&](const std::string& name, std::vector<uint8_t>& out, std::string& rerr) -> bool {
            const SafeTensorsFile::Entry* e = st.find(name);
            if (!e) {
                rerr = "dflash2_poly: missing NVFP4 tensor '" + name + "'";
                return false;
            }
            return st.read_into(sf, *e, out, rerr);
        };
        size_t nv4_arena_bytes = 0;
        if (!df2_nvfp4_detail::nv4_load_safetensors(impl_->nv4, device, C.num_layers, N, I, HQ, KV, TAP_N,
                                                    nv4_lookup, nv4_read, nv4_arena_bytes, err)) {
            impl_->release_all();
            return false;
        }
        impl_->vram += nv4_arena_bytes;
    }

    // 5. Create streams & events
#if defined(STRATA_USE_HIP)
    if (hipStreamCreateWithPriority(&impl_->cs, hipStreamNonBlocking, 0) != cudaSuccess ||
        hipStreamCreateWithPriority(&impl_->cs2, hipStreamNonBlocking, 0) != cudaSuccess ||
        hipStreamCreateWithPriority(&impl_->early, hipStreamNonBlocking, 0) != cudaSuccess) {
#else
    int prio_lo = 0, prio_hi = 0;
    cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (cudaStreamCreateWithPriority(&impl_->cs, cudaStreamNonBlocking, prio_hi) != cudaSuccess ||
        cudaStreamCreateWithPriority(&impl_->cs2, cudaStreamNonBlocking, prio_hi) != cudaSuccess ||
        cudaStreamCreateWithPriority(&impl_->early, cudaStreamNonBlocking, prio_hi) != cudaSuccess) {
#endif
        err = "dflash2_poly: failed creating streams";
        impl_->release_all();
        return false;
    }
    bool ev_ok = cudaEventCreateWithFlags(&impl_->ev_fork, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&impl_->ev_join, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&impl_->early_done, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&impl_->ev_hs[0], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&impl_->ev_hs[1], cudaEventDisableTiming) == cudaSuccess;
    for (int l = 0; ev_ok && l < 8; ++l)
        ev_ok = cudaEventCreateWithFlags(&impl_->ev_ctx[l], cudaEventDisableTiming) == cudaSuccess;
    if (!ev_ok) {
        err = "dflash2_poly: failed creating events";
        impl_->release_all();
        return false;
    }
    if (env::env_flag_default("STRATA_POLY_DF2_TIMING", false, env::BoolParse::OneFirst)) {
        impl_->timing = true;
        cudaEventCreate(&impl_->ev_a);
        cudaEventCreate(&impl_->ev_b);
    }

    // 6. Allocate scratch, KV ring, and mapped staging buffers
    auto dev_alloc = [&](auto** p, size_t cnt) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**) p, cnt * sizeof(T)) != cudaSuccess) return false;
        impl_->vram += cnt * sizeof(T);
        return true;
    };
    const size_t B = (size_t) impl_->meta_half();
    const size_t CL = kLandingRows;
    const size_t max_d = (size_t) impl_->max_drafts_for_cfg();
    const size_t max_k_act = std::max<size_t>({(size_t) TAP_N, (size_t) I, (size_t) HQ, (size_t) N});
    const int n_tiles = C.num_kv_heads * (((C.num_heads / C.num_kv_heads) + 3) / 4);

    bool ok = dev_alloc(&impl_->d_meta, (size_t) impl_->meta_ints()) &&
              dev_alloc(&impl_->d_meta_early, (size_t) impl_->meta_ints()) &&
              dev_alloc(&impl_->xq_head, kernels::native_q8_1_bytes(N, 1) * B + 4096) &&
              dev_alloc(&impl_->xil_head, kernels::native_q8_1_il_bytes(N, std::min<int>((int) B, 8)) + 4096) &&
              dev_alloc(&impl_->xqp, B * max_k_act + 4096) &&
              dev_alloc(&impl_->xdp, B * (max_k_act / 32) + 64) &&
              dev_alloc(&impl_->xqc, CL * (size_t) TAP_N + 4096) &&
              dev_alloc(&impl_->xdc, CL * ((size_t) TAP_N / 32) + 64) &&
              dev_alloc(&impl_->rt_ctx, 2 * CL * 128) &&
              dev_alloc(&impl_->rope_inv, 64) &&
              dev_alloc(&impl_->fcy, CL * N) &&
              dev_alloc(&impl_->hctx, CL * N) &&
              dev_alloc(&impl_->kc, CL * KV) &&
              dev_alloc(&impl_->vc, CL * KV) &&
              (!is_nv4 || dev_alloc(&impl_->nv4_ctx_kv_tmp, CL * 2u * KV)) &&
              dev_alloc(&impl_->h, B * N) &&
              dev_alloc(&impl_->xn, B * N) &&
              dev_alloc(&impl_->xc, B * N) &&
              dev_alloc(&impl_->dyn, B * DYN_R) &&
              dev_alloc(&impl_->q, B * HQ) &&
              dev_alloc(&impl_->qn, B * HQ) &&
              dev_alloc(&impl_->k, B * KV) &&
              dev_alloc(&impl_->v, B * KV) &&
              dev_alloc(&impl_->kblk, B * KV) &&
              dev_alloc(&impl_->ao, B * HQ) &&
              dev_alloc(&impl_->o, B * N) &&
              dev_alloc(&impl_->gate,
                        B * (is_nv4 ? std::max<size_t>(2u * (size_t) I, (size_t) (HQ + 2 * KV)) : (size_t) I)) &&
              dev_alloc(&impl_->up, B * I) &&
              dev_alloc(&impl_->swi, B * I) &&
              dev_alloc(&impl_->mlp, B * N) &&
              dev_alloc(&impl_->fn, B * N) &&
              dev_alloc(&impl_->topval, max_d * kTopK) &&
              dev_alloc(&impl_->toptok, max_d * kTopK) &&
              dev_alloc(&impl_->hsel, max_d * R) &&
              dev_alloc(&impl_->topscratch, max_d * kMaxTopBlocks * kTopK * 2) &&
              dev_alloc(&impl_->landing, (size_t) kLandingRows * (size_t) TAP_N) &&
              dev_alloc(&impl_->tag, (size_t) kRing);
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    if (ok && !is_nv4 && impl_->sm120_96g_hw && impl_->wquant == WeightQuant::kQ4_0) {
        const size_t q4_sk_max_rows =
            std::min<size_t>(std::max<size_t>({(size_t) (HQ + 2 * KV), (size_t) N, (size_t) DYN_R}), 4096u);
        const size_t elems = (size_t) df2_q4_sm120::kMaxSplitK * df2_q4_sm120::kMaxNcols * q4_sk_max_rows;
        if (dev_alloc(&impl_->q4_sk_part, elems)) {
            impl_->q4_sk_part_elems = elems;
        } else {
            (void) cudaGetLastError();
            impl_->q4_sk_part = nullptr;
            impl_->q4_sk_part_elems = 0;
        }
        // Soft fail-closed: if optional scratch allocation fails, maybe_launch returns false and baseline runs.
    }
#endif
    if (ok) {
        const size_t base_part = (size_t) kMaxAttnChunks * (size_t) n_tiles * (size_t) impl_->part_q_stride() * 130u;
        size_t alloc_part = base_part;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
        if (impl_->sm120_96g_hw && cuda_detail::cuda_autotune_enabled() && !is_nv4 && impl_->attn_tc &&
            impl_->kv_bf16 && C.block_size <= 8) {
            const int win_alloc = C.use_sliding_window ? C.sliding_window : 0;
            const int ng_chunks = df2_sm120_ng::attn_n_chunks_for(win_alloc, kRing, C.block_size);
            if (ng_chunks >= 1 && ng_chunks <= df2_sm120_ng::kMaxAttnChunksNg) {
                const size_t ng_part =
                    (size_t) ng_chunks * (size_t) n_tiles * (size_t) impl_->part_q_stride() * 130u;
                if (ng_part > alloc_part) {
                    if (dev_alloc(&impl_->part, ng_part)) {
                        alloc_part = ng_part;
                    } else {
                        (void) cudaGetLastError();
                        impl_->part = nullptr;
                    }
                }
            }
        }
#endif
        if (impl_->part == nullptr) {
            ok = dev_alloc(&impl_->part, base_part);
            alloc_part = base_part;
        }
        impl_->part_floats = ok ? alloc_part : 0;
    }
    impl_->chain_on = env::env_flag_default("STRATA_POLY_DF2_CHAIN", true) && C.block_size >= 2;
    const size_t spec_elems = (size_t) std::max(1, C.block_size - 1) * (size_t) C.num_kv_heads * (size_t) kHd;
    for (int l = 0; ok && l < C.num_layers; ++l) {
        if (impl_->kv_bf16) {
            ok = dev_alloc(&impl_->kring_b[l], (size_t) kRing * C.num_kv_heads * kHd) &&
                 dev_alloc(&impl_->vring_b[l], (size_t) kRing * C.num_kv_heads * kHd);
        } else {
            ok = dev_alloc(&impl_->kring[l], (size_t) kRing * C.num_kv_heads * kHd) &&
                 dev_alloc(&impl_->vring[l], (size_t) kRing * C.num_kv_heads * kHd);
        }
        if (ok && impl_->chain_on) {
#if defined(__HIP_PLATFORM_AMD__)
            if (impl_->hip_wmma && impl_->kv_bf16) {
                ok = dev_alloc(&impl_->spec_k_b[l], spec_elems) && dev_alloc(&impl_->spec_v_b[l], spec_elems);
            } else
#elif !defined(__HIPCC__)
            if (impl_->attn_tc) {
                ok = dev_alloc(&impl_->spec_k_b[l], spec_elems) && dev_alloc(&impl_->spec_v_b[l], spec_elems);
            } else
#endif
            {
                ok = dev_alloc(&impl_->spec_k_f[l], spec_elems) && dev_alloc(&impl_->spec_v_f[l], spec_elems);
            }
        }
    }
    if (!ok) {
        err = "dflash2_poly: failed allocating scratch/ring buffers in VRAM";
        impl_->release_all();
        return false;
    }

    void* hd = nullptr;
    void* dd = nullptr;
    const size_t meta_bytes = (size_t) impl_->meta_ints() * sizeof(int32_t);
    if (!alloc_mapped(meta_bytes, &hd, &dd)) {
        err = "dflash2_poly: mapped meta allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_meta = static_cast<int32_t*>(hd);
    impl_->m_meta = static_cast<int32_t*>(dd);
    if (!alloc_mapped(meta_bytes, &hd, &dd)) {
        err = "dflash2_poly: mapped early meta allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_meta_early = static_cast<int32_t*>(hd);
    impl_->m_meta_early = static_cast<int32_t*>(dd);
    const size_t out_ints = 32u + 2u * max_d * (size_t) kTopK;
    if (!alloc_mapped(out_ints * sizeof(int32_t), &hd, &dd)) {
        err = "dflash2_poly: mapped output allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_out = static_cast<int32_t*>(hd);
    impl_->out_tok = static_cast<int32_t*>(dd);
    impl_->out_prob = reinterpret_cast<float*>(dd) + 16;
    impl_->out_q_ids = static_cast<int32_t*>(dd) + 32;
    impl_->out_q_p = reinterpret_cast<float*>(dd) + 32 + max_d * kTopK;
    if (!alloc_mapped(sizeof(PolyTreeSpec), &hd, &dd)) {
        err = "dflash2_poly: mapped tree spec allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_tree = static_cast<PolyTreeSpec*>(hd);
    impl_->d_tree = static_cast<PolyTreeSpec*>(dd);
    if (C.block_size > 8) impl_->tree_on = false;
    fill_linear_poly_tree(*impl_->h_tree, std::min(C.block_size, 8));

    impl_->rt_blk = impl_->rt_ctx + B * 128;
    impl_->ndraft = C.block_size - 1;

    // Stream-ordered initialization on impl_->cs (zero legacy-stream cudaMemset races; Strata 7d447c688).
    // Zero `landing` too so startup warm_commit() reads deterministic zeros before any target window runs (#1734).
    cudaMemsetAsync(impl_->rt_ctx, 0, 2 * CL * 128 * sizeof(float), impl_->cs);
    cudaMemsetAsync(impl_->tag, 0xff, (size_t) kRing * sizeof(int64_t), impl_->cs);
    cudaMemsetAsync(impl_->landing, 0, (size_t) kLandingRows * (size_t) TAP_N * sizeof(float), impl_->cs);
    cudaMemsetAsync(impl_->xqp, 0, B * max_k_act + 4096, impl_->cs);
    cudaMemsetAsync(impl_->xdp, 0, (B * (max_k_act / 32) + 64) * sizeof(float), impl_->cs);
    cudaMemsetAsync(impl_->xqc, 0, CL * (size_t) TAP_N + 4096, impl_->cs);
    cudaMemsetAsync(impl_->xdc, 0, (CL * ((size_t) TAP_N / 32) + 64) * sizeof(float), impl_->cs);
    for (int l = 0; l < C.num_layers; ++l) {
        if (impl_->kv_bf16) {
            cudaMemsetAsync(impl_->kring_b[l], 0, (size_t) kRing * C.num_kv_heads * kHd * sizeof(uint16_t), impl_->cs);
            cudaMemsetAsync(impl_->vring_b[l], 0, (size_t) kRing * C.num_kv_heads * kHd * sizeof(uint16_t), impl_->cs);
        } else {
            cudaMemsetAsync(impl_->kring[l], 0, (size_t) kRing * C.num_kv_heads * kHd * sizeof(float), impl_->cs);
            cudaMemsetAsync(impl_->vring[l], 0, (size_t) kRing * C.num_kv_heads * kHd * sizeof(float), impl_->cs);
        }
    }
    rope_inv_kernel<<<1, 64, 0, impl_->cs>>>(rope_theta_d, impl_->rope_inv);
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = "dflash2_poly: init sync failed";
        impl_->release_all();
        return false;
    }

    impl_->slot_rings.clear();
    impl_->slot_rings.push_back(impl_->make_primary_ring());
    impl_->active_slot = 0;
    impl_->graph_slot = 0;
    impl_->loaded = true;
    return true;
}

bool DFlash2Drafter::bind_device_embed(const void* tok_embd_dev, uint32_t tok_type, int64_t n_vocab, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_device_embed()";
        return false;
    }
    if (!tok_embd_dev || n_vocab < impl_->cfg.vocab_size) {
        err = "dflash2_poly: invalid device token_embd pointer or vocab size";
        return false;
    }
    switch (tok_type) {
    case 0u: case 1u: case 2u: case 6u: case 8u:
    case 12u: case 13u: case 14u: case 20u: case 23u: case 30u:
        break;
    default:
        err = "dflash2_poly: unsupported device token_embd GGUF type " + std::to_string(tok_type);
        return false;
    }
    const OnDevice on_dev(impl_->device);
    impl_->drop_graphs();
    impl_->free_batch_work();
    impl_->embed_kind = Impl::EmbedKind::kDeviceBuf;
    impl_->tok_embd_dev = tok_embd_dev;
    impl_->tok_embd_type = tok_type;
    impl_->tok_embd_vocab = n_vocab;
    impl_->embed_fn = nullptr;
    impl_->host_embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_embed_fn(EmbedFn fn, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_embed_fn()";
        return false;
    }
    if (!fn) {
        err = "dflash2_poly: empty EmbedFn";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    impl_->drop_graphs();
    impl_->free_batch_work();
    impl_->embed_kind = Impl::EmbedKind::kCallback;
    impl_->embed_fn = std::move(fn);
    impl_->host_embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_host_embed(HostEmbedFn fn, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_host_embed()";
        return false;
    }
    if (!fn) {
        err = "dflash2_poly: empty HostEmbedFn";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    impl_->drop_graphs();
    impl_->free_batch_work();
    const size_t N = (size_t) impl_->cfg.hidden_size;
    if (!impl_->mask_emb_dev) {
        if (cudaMalloc((void**) &impl_->mask_emb_dev, N * sizeof(float)) != cudaSuccess) {
            err = "dflash2_poly: failed allocating mask embedding buffer";
            return false;
        }
        impl_->vram += N * sizeof(float);
    }
    if (!impl_->h_anchor_emb) {
        void* hd = nullptr;
        void* dd = nullptr;
        if (!alloc_mapped(N * sizeof(float), &hd, &dd)) {
            err = "dflash2_poly: failed allocating mapped anchor embedding buffer";
            return false;
        }
        impl_->h_anchor_emb = static_cast<float*>(hd);
        impl_->m_anchor_emb = static_cast<float*>(dd);
    }
    std::vector<float> mask_row(N);
    fn(impl_->cfg.mask_token_id, mask_row.data());
    if (cudaMemcpyAsync(impl_->mask_emb_dev, mask_row.data(), N * sizeof(float), cudaMemcpyHostToDevice, impl_->cs) !=
            cudaSuccess ||
        cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = "dflash2_poly: failed uploading mask token embedding";
        return false;
    }
    impl_->embed_kind = Impl::EmbedKind::kHostFn;
    impl_->host_embed_fn = std::move(fn);
    impl_->embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_head(const void* head_w_dev, uint32_t head_type, int64_t head_rows,
                               const std::vector<int32_t>& draft_vocab, std::string& err, float head_scale) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_head()";
        return false;
    }
    if (!head_w_dev || head_rows <= 0) {
        err = "dflash2_poly: invalid head_w_dev or head_rows";
        return false;
    }
    if (impl_->head_q4) {
        if (!q4_draft_head_type_supported(head_type)) {
            err = "dflash2_poly: head_q4 does not support head GGUF type " + std::to_string(head_type);
            return false;
        }
        const int align = q4_draft_head_type_align(head_type);
        if ((impl_->cfg.hidden_size % align) != 0) {
            err = "dflash2_poly: head_q4 requires hidden_size divisible by " + std::to_string(align);
            return false;
        }
    } else if (head_type != 0u && head_type != 30u && !kernels::native_mmvq_supported((int) head_type) &&
               !(impl_->head_screen && draft_head_screen_supported(head_type, impl_->cfg.hidden_size))) {
        err = "dflash2_poly: unsupported head GGUF type " + std::to_string(head_type);
        return false;
    }

    const OnDevice on_dev(impl_->device);
    impl_->drop_graphs();
    impl_->free_batch_work();
    if (impl_->dvocab) {
        cudaFree(impl_->dvocab);
        impl_->dvocab = nullptr;
    }
    if (impl_->dhead) {
        cudaFree(impl_->dhead);
        impl_->dhead = nullptr;
    }
    if (impl_->q4_head) {
        cudaFree(impl_->q4_head);
        impl_->q4_head = nullptr;
    }
    if (impl_->q4_act) {
        cudaFree(impl_->q4_act);
        impl_->q4_act = nullptr;
    }
    if (impl_->screen_table) {
        if (impl_->screen_table_owned) cudaFree(impl_->screen_table);
        impl_->screen_table = nullptr;
        impl_->screen_table_owned = false;
    }
    if (impl_->screen_scratch) {
        cudaFree(impl_->screen_scratch);
        impl_->screen_scratch = nullptr;
    }
    if (impl_->logits) {
        cudaFree(impl_->logits);
        impl_->logits = nullptr;
    }
    if (impl_->vram >= impl_->head_vram) impl_->vram -= impl_->head_vram;
    impl_->head_vram = 0;
    impl_->head_gemm_fn = nullptr;
    df2_nvfp4_detail::nv4_clear_head(impl_->nv4);
    impl_->bound_head = false;

    auto free_new_head = [&]() {
        if (impl_->dvocab) {
            cudaFree(impl_->dvocab);
            impl_->dvocab = nullptr;
        }
        if (impl_->dhead) {
            cudaFree(impl_->dhead);
            impl_->dhead = nullptr;
        }
        if (impl_->q4_head) {
            cudaFree(impl_->q4_head);
            impl_->q4_head = nullptr;
        }
        if (impl_->q4_act) {
            cudaFree(impl_->q4_act);
            impl_->q4_act = nullptr;
        }
        if (impl_->screen_table) {
            if (impl_->screen_table_owned) cudaFree(impl_->screen_table);
            impl_->screen_table = nullptr;
            impl_->screen_table_owned = false;
        }
        if (impl_->screen_scratch) {
            cudaFree(impl_->screen_scratch);
            impl_->screen_scratch = nullptr;
        }
    };

    const int N = impl_->cfg.hidden_size;
    const int max_d = impl_->max_drafts_for_cfg();
    const void* active_head = head_w_dev;
    int64_t active_rows = head_rows;
    uint64_t added_vram = 0;

    if (!draft_vocab.empty()) {
        for (int32_t id : draft_vocab) {
            if (id < 0 || id >= head_rows) {
                err = "dflash2_poly: draft_vocab id out of range";
                return false;
            }
        }
        active_rows = (int64_t) draft_vocab.size();
    }

    if ((active_rows + kTopBlocks - 1) / kTopBlocks > kTopChunkMax) {
        err = "dflash2_poly: head_rows exceeds top-k capacity";
        return false;
    }

    bool used_screen = false;
    if (impl_->head_screen && !impl_->head_q4 && draft_head_screen_supported(head_type, N)) {
        const size_t dv_bytes = draft_vocab.size() * sizeof(int32_t);
        const bool borrow_shared = (impl_->ext_screen_table != nullptr && draft_vocab.empty());
        const size_t tbl_bytes = borrow_shared ? 0u : draft_head_screen_bytes(N, active_rows);
        const size_t scr_bytes = draft_head_screen_topk_scratch_bytes(active_rows, max_d);
        size_t free_b = 0, total_b = 0;
        const bool have_info = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
        if (have_info) free_b = vram_cap_free_bytes(sizing_free_bytes(free_b), impl_->device);
        const size_t need_b = dv_bytes + tbl_bytes + scr_bytes + (borrow_shared ? (64ULL << 20) : (256ULL << 20));
        if (have_info && free_b < need_b) {
            std::fprintf(stderr,
                         "dflash2_poly: 2-bit shortlist head needs %.1f MiB (+%u MiB margin), only %.1f MiB free; "
                         "falling back to native head\n",
                         double(dv_bytes + tbl_bytes + scr_bytes) / 1048576.0, borrow_shared ? 64u : 256u,
                         double(free_b) / 1048576.0);
        } else {
            bool s_ok = true;
            if (dv_bytes > 0) {
                s_ok = cudaMalloc((void**) &impl_->dvocab, dv_bytes) == cudaSuccess &&
                       cudaMemcpyAsync(impl_->dvocab, draft_vocab.data(), dv_bytes, cudaMemcpyHostToDevice,
                                       impl_->cs) == cudaSuccess &&
                       cudaStreamSynchronize(impl_->cs) == cudaSuccess;
            }
            if (s_ok) {
                if (borrow_shared) {
                    impl_->screen_table = const_cast<void*>(impl_->ext_screen_table);
                    impl_->screen_table_owned = false;
                } else {
                    s_ok = cudaMalloc(&impl_->screen_table, tbl_bytes) == cudaSuccess;
                    impl_->screen_table_owned = s_ok;
                }
            }
            if (s_ok) s_ok = cudaMalloc(&impl_->screen_scratch, scr_bytes) == cudaSuccess;
            if (s_ok && !borrow_shared) {
                try {
                    draft_head_screen_pack(head_w_dev, head_type, N, head_rows, impl_->dvocab, active_rows,
                                           impl_->screen_table, impl_->cs);
                    s_ok = (cudaStreamSynchronize(impl_->cs) == cudaSuccess);
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "dflash2_poly: 2-bit shortlist pack failed (%s); falling back to native head\n",
                                 ex.what());
                    s_ok = false;
                }
            }
            if (s_ok) {
                added_vram += dv_bytes + tbl_bytes + scr_bytes;
                active_head = head_w_dev;   // native target head stays untouched for exact rescoring
                used_screen = true;
                std::fprintf(stderr,
                             "dflash2_poly: 2-bit shortlist draft head active (rows=%lld/%lld, type=%u, table=%.1f MiB%s, "
                             "scratch=%.1f MiB)\n",
                             (long long) active_rows, (long long) head_rows, head_type,
                             double(draft_head_screen_bytes(N, active_rows)) / 1048576.0,
                             borrow_shared ? " shared" : "", double(scr_bytes) / 1048576.0);
            } else {
                (void) cudaGetLastError();
                free_new_head();
            }
        }
    }

    if (used_screen) {
        // already packed & ready above
    } else if (impl_->head_q4) {
        size_t dv_bytes = 0;
        if (!draft_vocab.empty()) {
            dv_bytes = draft_vocab.size() * sizeof(int32_t);
            if (cudaMalloc((void**) &impl_->dvocab, dv_bytes) != cudaSuccess) {
                err = "dflash2_poly: draft vocab index table does not fit in VRAM";
                return false;
            }
            if (cudaMemcpyAsync(impl_->dvocab, draft_vocab.data(), dv_bytes, cudaMemcpyHostToDevice, impl_->cs) !=
                    cudaSuccess ||
                cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
                cudaFree(impl_->dvocab);
                impl_->dvocab = nullptr;
                err = "dflash2_poly: failed uploading draft vocab index table";
                return false;
            }
        }
        const size_t q4_bytes = q4_draft_head_bytes(N, active_rows);
        const size_t act_bytes = q4_draft_head_act_bytes(N, max_d);
        if (cudaMalloc(&impl_->q4_head, q4_bytes) != cudaSuccess ||
            cudaMalloc(&impl_->q4_act, act_bytes) != cudaSuccess) {
            if (impl_->dvocab) {
                cudaFree(impl_->dvocab);
                impl_->dvocab = nullptr;
            }
            if (impl_->q4_head) {
                cudaFree(impl_->q4_head);
                impl_->q4_head = nullptr;
            }
            if (impl_->q4_act) {
                cudaFree(impl_->q4_act);
                impl_->q4_act = nullptr;
            }
            err = "dflash2_poly: Q4_0 draft head does not fit in VRAM";
            return false;
        }
        try {
            q4_draft_head_pack(head_w_dev, head_type, N, head_rows, impl_->dvocab, active_rows, impl_->q4_head,
                               impl_->cs);
        } catch (const std::exception& ex) {
            cudaFree(impl_->q4_head);
            impl_->q4_head = nullptr;
            cudaFree(impl_->q4_act);
            impl_->q4_act = nullptr;
            if (impl_->dvocab) {
                cudaFree(impl_->dvocab);
                impl_->dvocab = nullptr;
            }
            err = std::string("dflash2_poly: Q4_0 draft head pack failed: ") + ex.what();
            return false;
        }
        if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
            free_new_head();
            err = "dflash2_poly: Q4_0 draft head pack sync failed";
            return false;
        }
        added_vram += dv_bytes + q4_bytes + act_bytes;
        active_head = impl_->q4_head;
    } else if (!draft_vocab.empty()) {
        const size_t row_bytes = (head_type == 0u)    ? ((size_t) N * 4u)
                                 : (head_type == 30u) ? ((size_t) N * 2u)
                                                      : kernels::native_mmvq_weight_bytes((int) head_type, N, 1);
        const size_t dv_bytes = draft_vocab.size() * sizeof(int32_t);
        const size_t dh_bytes = draft_vocab.size() * row_bytes;
        if (cudaMalloc((void**) &impl_->dvocab, dv_bytes) != cudaSuccess ||
            cudaMalloc((void**) &impl_->dhead, dh_bytes) != cudaSuccess) {
            if (impl_->dvocab) {
                cudaFree(impl_->dvocab);
                impl_->dvocab = nullptr;
            }
            if (impl_->dhead) {
                cudaFree(impl_->dhead);
                impl_->dhead = nullptr;
            }
            err = "dflash2_poly: draft head subset does not fit in VRAM";
            return false;
        }
        if (cudaMemcpyAsync(impl_->dvocab, draft_vocab.data(), dv_bytes, cudaMemcpyHostToDevice, impl_->cs) !=
            cudaSuccess) {
            free_new_head();
            err = "dflash2_poly: failed uploading draft vocab index table";
            return false;
        }
        gather_rows_kernel<<<(unsigned) draft_vocab.size(), 256, 0, impl_->cs>>>(
            static_cast<const uint8_t*>(head_w_dev), (int64_t) row_bytes, impl_->dvocab,
            (int64_t) draft_vocab.size(), impl_->dhead);
        if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
            free_new_head();
            err = "dflash2_poly: draft head gather failed";
            return false;
        }
        added_vram += dv_bytes + dh_bytes;
        active_head = impl_->dhead;
    }

    const bool skip_logits = (impl_->head_q4 && impl_->fused_topk && N <= 2048 && max_d <= 8) || used_screen;
    if (!skip_logits) {
        const size_t logits_bytes = (size_t) max_d * (size_t) active_rows * sizeof(float);
        if (cudaMalloc((void**) &impl_->logits, logits_bytes) != cudaSuccess) {
            free_new_head();
            err = "dflash2_poly: failed allocating draft logits buffer";
            return false;
        }
        added_vram += logits_bytes;
    }
    impl_->head_vram = added_vram;
    impl_->vram += added_vram;
    impl_->head_w = active_head;
    impl_->head_type = head_type;
    impl_->n_dvocab = active_rows;
    impl_->head_scale = head_scale;
    impl_->bound_head = true;
    return true;
}

bool DFlash2Drafter::bind_nvfp4_head(const muse_nvfp4_dense::Nvfp4Matrix& head, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_nvfp4_head()";
        return false;
    }
    if (!df2_nvfp4_detail::nv4_device_supported(impl_->device)) {
        err = "dflash2_poly: bind_nvfp4_head requires CUDA SM120+ with CUDA >= 12.8";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    impl_->drop_graphs();
    impl_->free_batch_work();
    if (impl_->dvocab) { cudaFree(impl_->dvocab); impl_->dvocab = nullptr; }
    if (impl_->dhead) { cudaFree(impl_->dhead); impl_->dhead = nullptr; }
    if (impl_->q4_head) { cudaFree(impl_->q4_head); impl_->q4_head = nullptr; }
    if (impl_->q4_act) { cudaFree(impl_->q4_act); impl_->q4_act = nullptr; }
    if (impl_->screen_table) {
        if (impl_->screen_table_owned) cudaFree(impl_->screen_table);
        impl_->screen_table = nullptr;
        impl_->screen_table_owned = false;
    }
    if (impl_->screen_scratch) { cudaFree(impl_->screen_scratch); impl_->screen_scratch = nullptr; }
    if (impl_->logits) { cudaFree(impl_->logits); impl_->logits = nullptr; }
    if (impl_->vram >= impl_->head_vram) impl_->vram -= impl_->head_vram;
    impl_->head_vram = 0;
    impl_->head_gemm_fn = nullptr;
    df2_nvfp4_detail::nv4_clear_head(impl_->nv4);
    impl_->bound_head = false;

    if (!impl_->nv4) {
        impl_->nv4 = df2_nvfp4_detail::nv4_create();
    }
    const void* hw = nullptr;
    int64_t ndv = 0;
    float hscale = 1.0f;
    if (!df2_nvfp4_detail::nv4_bind_head(impl_->nv4, impl_->device, impl_->cfg.hidden_size, kTopBlocks, kTopChunkMax,
                                         head, impl_->cs, hw, ndv, hscale, err)) {
        return false;
    }
    const int max_d = impl_->max_drafts_for_cfg();
    const size_t logits_bytes = (size_t) max_d * (size_t) ndv * sizeof(float);
    if (cudaMalloc((void**) &impl_->logits, logits_bytes) != cudaSuccess) {
        df2_nvfp4_detail::nv4_clear_head(impl_->nv4);
        err = "dflash2_poly: failed allocating NVFP4 draft logits buffer";
        return false;
    }
    impl_->head_vram = logits_bytes;
    impl_->vram += logits_bytes;
    impl_->head_w = hw;
    impl_->head_type = 40u;
    impl_->n_dvocab = ndv;
    impl_->head_scale = hscale;
    impl_->bound_head = true;
    return true;
}

void DFlash2Drafter::bind_head_gemm_fn(HeadGemmFn fn) {
    if (!impl_ || !impl_->loaded) return;
    const OnDevice on_dev(impl_->device);
    impl_->drop_graphs();
    impl_->free_batch_work();
    impl_->head_gemm_fn = std::move(fn);
}

void DFlash2Drafter::set_shared_screen_table(const void* tbl) {
    if (impl_) impl_->ext_screen_table = tbl;
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && \
    !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
void DFlash2Drafter::observe_prompt_tokens(int slot, const int32_t* tokens, int64_t n) {
    if (!impl_ || slot != 0 || !tokens || n <= 0) return;
    impl_->slice_state.observe_prompt(tokens, n);
}

void DFlash2Drafter::observe_anchor_token(int slot, int32_t anchor) {
    if (!impl_ || slot != 0) return;
    impl_->slice_state.observe_token(anchor);
}

bool DFlash2Drafter::peek_anchor_escalates_slice_tier(int slot, int32_t anchor) const noexcept {
    if (!impl_ || slot != 0) return false;
    Df2SlotSliceState tmp = impl_->slice_state;
    tmp.observe_token(anchor);
    return tmp.tier > impl_->slice_state.tier;
}

void DFlash2Drafter::reset_slice_tier(int slot) {
    if (!impl_ || (slot >= 0 && slot != 0)) return;
    impl_->slice_state.reset();
}

void DFlash2Drafter::copy_slot_slice_tier(int, int) {}

uint8_t DFlash2Drafter::slot_slice_tier_for_test(int slot) const noexcept {
    if (!impl_ || slot != 0) return kDf2SliceTierFull;
    return impl_->slice_state.tier;
}

void DFlash2Drafter::set_head_slice_tier(int tier) {
    if (!impl_) return;
    if (tier <= 0) return;
    const uint8_t clamped = (tier >= (int) kDf2SliceTierFull) ? kDf2SliceTierFull : (uint8_t) tier;
    if (clamped > impl_->slice_state.tier) {
        impl_->slice_state.tier = clamped;
    }
}

bool DFlash2Drafter::head_screen_slice() const noexcept {
    return impl_ && impl_->screen_slice_eligible();
}

void DFlash2Drafter::set_head_screen(bool on) {
    if (!impl_) return;
    impl_->head_screen = on && !impl_->head_q4;
    if (!on) impl_->ext_screen_table = nullptr;
}
#endif

void DFlash2Drafter::reset() {
    if (!impl_->loaded) return;
    reset_slot(impl_->active_slot);
}

bool DFlash2Drafter::early_commit_sync(std::string& err) {
    if (!impl_->early_inflight) return true;
    const OnDevice on_dev(impl_->device);
    const cudaError_t se = cudaEventSynchronize(impl_->early_done);
    impl_->early_inflight = false;
    impl_->draft_waited_early = false;
    if (se != cudaSuccess) {
        err = std::string("dflash2_poly: early_commit_sync: ") + cudaGetErrorString(se);
        return false;
    }
    return true;
}

void DFlash2Drafter::wait_early_commit(void* stream) {
    if (!impl_->early_inflight || !impl_->early_done || !stream) return;
    const OnDevice on_dev(impl_->device);
    (void) cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), impl_->early_done, 0);
}

bool DFlash2Drafter::warm_commit(std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before warm_commit()";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    if (!early_commit_sync(err)) return false;
    if (!context_wait(err)) return false;
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess || cudaStreamSynchronize(impl_->early) != cudaSuccess) {
        err = std::string("dflash2_poly: warm_commit idle sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const size_t tap_floats = (size_t) impl_->cfg.tap_layers.size() * (size_t) impl_->cfg.hidden_size;
    if (cudaMemsetAsync(impl_->landing, 0, (size_t) kLandingRows * tap_floats * sizeof(float), impl_->early) !=
        cudaSuccess) {
        err = std::string("dflash2_poly: warm_commit zero landing: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaStreamSynchronize(impl_->early) != cudaSuccess) {
        err = std::string("dflash2_poly: warm_commit zero sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (df2_nvfp4_detail::nv4_has_ctx(impl_->nv4) && !impl_->prewarm_nv4_for_solo(err)) return false;
    impl_->maybe_preload_batch_tc();
    if (impl_->graphs_on) {
        const int max_cap = impl_->chain_on ? kLandingRows : impl_->meta_half();
        for (int n = 1; n <= max_cap; ++n) {
            if (!impl_->capture_early_graph(n, impl_->landing, err)) return false;
        }
    }
    // Run one throwaway 1-row commit on the idle device so lazy CUDA module loading finishes before any live
    // doorbell verify window (Basalt #1734). Also run 2 rows if INT8 TC GEMM is enabled (ncols >= 2 path).
    auto run_throwaway = [&](int n) -> bool {
        for (int i = 0; i < n; ++i) impl_->h_meta_early[i] = i;
        impl_->h_meta_early[impl_->meta_ep_off()] = impl_->ring_of(impl_->active_slot).epoch;
        if (impl_->graphs_on && impl_->exec_ctx[n]) {
            const cudaError_t le = cudaGraphLaunch(impl_->exec_ctx[n], impl_->early);
            if (le != cudaSuccess) {
                err = std::string("dflash2_poly: warm_commit launch: ") + cudaGetErrorString(le);
                return false;
            }
        } else {
            if (!impl_->record_context_early(impl_->landing, n, impl_->early, err)) return false;
        }
        const cudaError_t se = cudaStreamSynchronize(impl_->early);
        if (se != cudaSuccess) {
            err = std::string("dflash2_poly: warm_commit sync: ") + cudaGetErrorString(se);
            return false;
        }
        return true;
    };
    if (!run_throwaway(1)) return false;
    if (impl_->gemm_tc && kMaxRows >= 2) {
        if (!run_throwaway(2)) return false;
    }
    reset();
    return true;
}

bool DFlash2Drafter::commit_after(void* ev_after, const float* taps_dev, int n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (n < 1 || n > kLandingRows || taps_dev == nullptr || pos0 < 0) {
        err = "dflash2_poly: invalid commit_after args";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: commit_after exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    if (!context_wait(err)) return false;
    if (!early_commit_sync(err)) return false;
    const OnDevice on_dev(impl_->device);
    if (df2_nvfp4_detail::nv4_has_ctx(impl_->nv4) && !impl_->prewarm_nv4_for_solo(err)) return false;
    impl_->maybe_preload_batch_tc();
    if (impl_->graphs_on && taps_dev == impl_->landing && impl_->exec_ctx[n] == nullptr) {
        const Clock::time_point tc = Clock::now();
        if (!impl_->capture_early_graph(n, taps_dev, err)) return false;
        ms_capture += ms_since(tc);
    }
    for (int i = 0; i < n; ++i) impl_->h_meta_early[i] = (int32_t) (pos0 + i);
    impl_->h_meta_early[impl_->meta_ep_off()] = impl_->ring_of(impl_->active_slot).epoch;
    if (ev_after != nullptr) {
        const cudaError_t we = cudaStreamWaitEvent(impl_->early, static_cast<cudaEvent_t>(ev_after), 0);
        if (we != cudaSuccess) {
            err = std::string("dflash2_poly: commit_after wait: ") + cudaGetErrorString(we);
            return false;
        }
    }
    if (impl_->graphs_on && taps_dev == impl_->landing && impl_->exec_ctx[n] != nullptr) {
        const cudaError_t le = cudaGraphLaunch(impl_->exec_ctx[n], impl_->early);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: commit_after graph launch: ") + cudaGetErrorString(le);
            return false;
        }
    } else {
        if (!impl_->record_context_early(taps_dev, n, impl_->early, err)) return false;
    }
    const cudaError_t re = cudaEventRecord(impl_->early_done, impl_->early);
    if (re != cudaSuccess) {
        err = std::string("dflash2_poly: commit_after event record: ") + cudaGetErrorString(re);
        return false;
    }
    impl_->early_inflight = true;
    return true;
}

bool DFlash2Drafter::context_wait(std::string& err) {
    if (!impl_->ctx_pending) return true;
    const OnDevice on_dev(impl_->device);
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: context_wait: ") + cudaGetErrorString(cudaGetLastError());
        impl_->ctx_pending = false;
        return false;
    }
    impl_->ctx_pending = false;
    return true;
}

bool DFlash2Drafter::context_async(const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (n <= 0) return true;
    if (pos0 < 0) {
        err = "dflash2_poly: negative pos0";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length " + std::to_string(pos0 + n) + " exceeds ring capacity " +
              std::to_string(kRing) + " with use_sliding_window=false";
        return false;
    }
    if (n > kLandingRows) {
        err = "dflash2_poly: context_async supports at most 16 rows (use context() for larger batches)";
        return false;
    }
    if (!context_wait(err)) return false;
    const OnDevice on_dev(impl_->device);
    if (impl_->early_inflight) {
        if (cudaStreamWaitEvent(impl_->cs, impl_->early_done, 0) != cudaSuccess) {
            err = std::string("dflash2_poly: context_async wait early: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (df2_nvfp4_detail::nv4_has_ctx(impl_->nv4) && !impl_->prewarm_nv4_for_solo(err)) return false;
    impl_->maybe_preload_batch_tc();
    if (n > impl_->meta_half()) {
        if (!impl_->ensure_ctx_batch()) {
            err = "dflash2_poly: context_async batch scratch allocation failed";
            return false;
        }
        auto* cb = impl_->ctx_batch;
        const int m = (int) n;
        const int N = impl_->cfg.hidden_size;
        const int tap_n = (int) impl_->cfg.tap_layers.size() * N;
        const bool is_nv4 = (impl_->wquant == WeightQuant::kNVFP4 && df2_nvfp4_detail::nv4_has_ctx(impl_->nv4));
        const bool bf16 = (impl_->wquant == WeightQuant::kBF16 || is_nv4);
        impl_->h_meta[impl_->meta_ep_off()] = impl_->ring_of(impl_->active_slot).epoch;
        copy_i32_kernel<<<1, impl_->meta_ints(), 0, impl_->cs>>>(impl_->d_meta, impl_->m_meta, impl_->meta_ints());
        iota_pos_kernel<<<(m + 255) / 256, 256, 0, impl_->cs>>>(cb->pos, (int32_t) pos0, m);
        rope_table_inv_kernel<<<m, 64, 0, impl_->cs>>>(cb->pos, m, impl_->rope_inv, cb->rt);
        if (!bf16) {
            quant_rows_kernel<<<dim3((tap_n / 32 + 7) / 8, m), 256, 0, impl_->cs>>>(
                taps_dev, tap_n, reinterpret_cast<int8_t*>(cb->xqc), cb->xdc);
        }
        try {
            if (is_nv4) {
                df2_nvfp4_detail::nv4_matmul_fc(impl_->nv4, taps_dev, cb->fcy, m, impl_->cs, 0);
            } else {
                const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
                float* fco[1] = {cb->fcy};
                impl_->launch_gemm(fcm, fco, 1, taps_dev, cb->xqc, cb->xdc, m, impl_->cs);
            }
        } catch (const std::exception& e) {
            err = std::string("dflash2_poly: context_async fc: ") + e.what();
            return false;
        }
        rms_quant_kernel<<<m, 256, 0, impl_->cs>>>(cb->fcy, impl_->hidden_norm, bf16 ? cb->hctx : nullptr, N,
                                                   impl_->cfg.rms_norm_eps,
                                                   bf16 ? nullptr : reinterpret_cast<int8_t*>(cb->xqc),
                                                   bf16 ? nullptr : cb->xdc);
        if (!impl_->record_context_kv(m, cb->hctx, cb->xqc, cb->xdc, cb->pos, cb->rt, cb->kc, cb->vc, impl_->cs, err,
                                      impl_->d_meta + impl_->meta_ep_off(), false, cb->nv4_kv_tmp))
            return false;
        impl_->ctx_pending = true;
        return true;
    }
    for (int i = 0; i < (int) n; ++i) impl_->h_meta[i] = (int32_t) (pos0 + i);
    impl_->h_meta[impl_->meta_ep_off()] = impl_->ring_of(impl_->active_slot).epoch;
    copy_i32_kernel<<<1, impl_->meta_ints(), 0, impl_->cs>>>(impl_->d_meta, impl_->m_meta, impl_->meta_ints());
    if (!impl_->record_context(taps_dev, (int) n, impl_->cs, err, true)) return false;
    impl_->ctx_pending = true;
    return true;
}

bool DFlash2Drafter::context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (n <= 0) return true;
    if (pos0 < 0) {
        err = "dflash2_poly: negative pos0";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length " + std::to_string(pos0 + n) + " exceeds ring capacity " +
              std::to_string(kRing) + " with use_sliding_window=false";
        return false;
    }
    if (!context_wait(err)) return false;
    if (!early_commit_sync(err)) return false;
    const Clock::time_point t0 = Clock::now();
    const OnDevice on_dev(impl_->device);
    const int N = impl_->cfg.hidden_size;
    const int tap_n = (int) impl_->cfg.tap_layers.size() * N;
    const bool is_nv4 = (impl_->wquant == WeightQuant::kNVFP4 && df2_nvfp4_detail::nv4_has_ctx(impl_->nv4));
    const bool bf16 = (impl_->wquant == WeightQuant::kBF16 || is_nv4);
    if (df2_nvfp4_detail::nv4_has_ctx(impl_->nv4) && !impl_->prewarm_nv4_for_solo(err)) return false;
    impl_->maybe_preload_batch_tc();

    // If n exceeds the sliding window, only the tail window rows can ever be attended
    if (impl_->cfg.use_sliding_window && n > impl_->cfg.sliding_window) {
        const int64_t skip = n - impl_->cfg.sliding_window;
        taps_dev += skip * (int64_t) tap_n;
        pos0 += skip;
        n -= skip;
    }

    impl_->h_meta[impl_->meta_ep_off()] = impl_->ring_of(impl_->active_slot).epoch;
    copy_i32_kernel<<<1, impl_->meta_ints(), 0, impl_->cs>>>(impl_->d_meta, impl_->m_meta, impl_->meta_ints());

#if defined(STRATA_DF2_HAS_CUBLAS)
    const auto cublas_st = impl_->run_context_cublas(
        impl_->ring_of(impl_->active_slot), taps_dev, n, pos0, /*record_fork_ev=*/true, "context", err);
    if (cublas_st == Impl::CtxCublasStatus::kError) return false;
    if (cublas_st == Impl::CtxCublasStatus::kOk) {
        // Completed via cuBLAS BF16 Tensor Core path; proceed to final stream sync.
    } else
#endif
    if (n > impl_->meta_half() && impl_->ensure_ctx_batch()) {
        auto* cb = impl_->ctx_batch;
        const int kB = cb->cap;
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(kB, n - off);
            const float* src = taps_dev + off * (int64_t) tap_n;
            iota_pos_kernel<<<(m + 255) / 256, 256, 0, impl_->cs>>>(cb->pos, (int32_t) (pos0 + off), m);
            rope_table_inv_kernel<<<m, 64, 0, impl_->cs>>>(cb->pos, m, impl_->rope_inv, cb->rt);
            if (!bf16) {
                quant_rows_kernel<<<dim3((tap_n / 32 + 7) / 8, m), 256, 0, impl_->cs>>>(
                    src, tap_n, reinterpret_cast<int8_t*>(cb->xqc), cb->xdc);
            }
            try {
                if (is_nv4) {
                    df2_nvfp4_detail::nv4_matmul_fc(impl_->nv4, src, cb->fcy, m, impl_->cs, 0);
                } else {
                    const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
                    float* fco[1] = {cb->fcy};
                    impl_->launch_gemm(fcm, fco, 1, src, cb->xqc, cb->xdc, m, impl_->cs);
                }
            } catch (const std::exception& e) {
                err = std::string("dflash2_poly: context fc: ") + e.what();
                return false;
            }
            rms_quant_kernel<<<m, 256, 0, impl_->cs>>>(cb->fcy, impl_->hidden_norm, bf16 ? cb->hctx : nullptr, N,
                                                       impl_->cfg.rms_norm_eps,
                                                       bf16 ? nullptr : reinterpret_cast<int8_t*>(cb->xqc),
                                                       bf16 ? nullptr : cb->xdc);
            if (!impl_->record_context_kv(m, cb->hctx, cb->xqc, cb->xdc, cb->pos, cb->rt, cb->kc, cb->vc, impl_->cs,
                                          err, nullptr, true, cb->nv4_kv_tmp))
                return false;
            off += m;
        }
    } else {
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(impl_->meta_half(), n - off);
            for (int i = 0; i < m; ++i) impl_->h_meta[i] = (int32_t) (pos0 + off + i);
            impl_->h_meta[impl_->meta_ep_off()] = impl_->ring_of(impl_->active_slot).epoch;
            copy_i32_kernel<<<1, impl_->meta_ints(), 0, impl_->cs>>>(impl_->d_meta, impl_->m_meta, impl_->meta_ints());
            if (!impl_->record_context(taps_dev + off * (int64_t) tap_n, m, impl_->cs, err, true)) return false;
            if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
                err = std::string("dflash2_poly: context sync: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            off += m;
        }
    }

    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: context sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ms_ctx += ms_since(t0);
    return true;
}

#if defined(STRATA_DF2_HAS_CUBLAS)
void DFlash2Drafter::warm_ctx_cublas() noexcept {
    if (!impl_ || !impl_->loaded) return;
    if (!impl_->sm80 || !df2_ctx_cublas_enabled_impl()) return;
    const OnDevice on_dev(impl_->device);
    impl_->warm_ctx_cublas();
}
#endif

bool DFlash2Drafter::prepare(const float* taps_dev, std::string& err) {
    if (!loaded() || !bound()) {
        err = "dflash2_poly: must load() and bind embed+head before prepare()";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    impl_->maybe_preload_batch_tc();
    if (df2_nvfp4_detail::nv4_has_ctx(impl_->nv4) && !impl_->prewarm_nv4_for_solo(err)) return false;
    if (!impl_->graphs_on) return true;
    const Clock::time_point t0 = Clock::now();
    if (impl_->graph_taps != taps_dev) {
        impl_->drop_graphs();
        impl_->graph_taps = taps_dev;
    }
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && \
    !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    impl_->sync_solo_graph_slice_tier();
#endif
    for (int n = 0; n <= impl_->meta_half(); ++n) {
        if (!impl_->capture_graph(n, taps_dev, err)) return false;
    }
    if (impl_->embed_kind == Impl::EmbedKind::kDeviceBuf && impl_->cfg.block_size <= 8) {
        if (!impl_->capture_mega_graph(err)) return false;
    }
    if (impl_->chain_on && !impl_->tree_on) {
        if (!impl_->capture_chain_graph(err)) return false;
    }
    ms_capture += ms_since(t0);
    return true;
}

bool DFlash2Drafter::draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
    if (!loaded() || !bound()) {
        err = "dflash2_poly: must load() and bind embed+head before draft()";
        return false;
    }
    if (n_new < 0 || n_new > kMaxBlockRows) {
        err = "dflash2_poly: n_new out of range [0, kMaxBlockRows]";
        return false;
    }
    if (n_new > 0 && taps_dev == nullptr) {
        err = "dflash2_poly: taps_dev is null with n_new > 0";
        return false;
    }
    if (pos0 < 0) {
        err = "dflash2_poly: negative pos0";
        return false;
    }
    const int64_t s = pos0 + n_new;
    if (!impl_->cfg.use_sliding_window && s > kRing) {
        err = "dflash2_poly: context length " + std::to_string(s) + " exceeds ring capacity " +
              std::to_string(kRing) + " with use_sliding_window=false";
        return false;
    }
    if (!context_wait(err)) return false;

    const int mh = impl_->meta_half();
    if (n_new > mh) {
        if (!early_commit_sync(err)) return false;
        if (!context_async(taps_dev, n_new, pos0, err)) return false;
        if (!context_wait(err)) return false;
        pos0 += n_new;
        n_new = 0;
    }

    const OnDevice on_dev(impl_->device);
    if (df2_nvfp4_detail::nv4_has_ctx(impl_->nv4) && !impl_->prewarm_nv4_for_solo(err)) return false;
    impl_->maybe_preload_batch_tc();
    impl_->launch_t0 = Clock::now();
    impl_->draft_waited_early = false;
    if (impl_->early_inflight) {
        if (cudaStreamWaitEvent(impl_->cs, impl_->early_done, 0) != cudaSuccess) {
            err = std::string("dflash2_poly: draft wait early: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        impl_->draft_waited_early = true;
    }
    const int B = impl_->cfg.block_size;
    const int blk_off = impl_->meta_blk_off();
    const int anc_off = impl_->meta_anc_off();
    const int s_off = impl_->meta_s_off();
    const int ep_off = impl_->meta_ep_off();
    const int draw_off = impl_->meta_draw_off();
    const int tok_off = impl_->meta_tok_off();

    for (int i = 0; i < mh; ++i) impl_->h_meta[i] = (int32_t) (i < n_new ? (pos0 + i) : pos0);
    for (int i = 0; i < mh; ++i) impl_->h_meta[blk_off + i] = (int32_t) (s + i);
    impl_->h_meta[anc_off] = anchor;
    impl_->h_meta[s_off] = (int32_t) s;
    impl_->h_meta[ep_off] = impl_->ring_of(impl_->active_slot).epoch;
    {
        auto& dctx = dflash2_draw_context();
        const float dt = dctx.temperature;
        int32_t dt_bits = 0;
        std::memcpy(&dt_bits, &dt, sizeof(dt_bits));
        impl_->h_meta[draw_off + 0] = dt_bits;
        impl_->h_meta[draw_off + 1] = (int32_t) (uint32_t) (dctx.seed & 0xffffffffull);
        impl_->h_meta[draw_off + 2] = (int32_t) (uint32_t) (dctx.seed >> 32);
        impl_->h_meta[draw_off + 3] = (int32_t) (uint32_t) (dctx.counter & 0xffffffffull);
        impl_->h_meta[draw_off + 4] = (int32_t) (uint32_t) (dctx.counter >> 32);
        impl_->last_draw_active = (dt > 0.0f);
        impl_->last_draw_pos = s;
        impl_->last_draw_anchor = anchor;
        if (impl_->last_draw_active) dctx.valid = false;
    }
    impl_->h_meta[tok_off] = anchor;
    for (int i = 1; i < B; ++i) impl_->h_meta[tok_off + i] = impl_->cfg.mask_token_id;
    for (int i = B; i < mh; ++i) impl_->h_meta[tok_off + i] = impl_->cfg.mask_token_id;

    if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
        impl_->host_embed_fn(anchor, impl_->h_anchor_emb);
    }

    const bool use_graph = impl_->graphs_on && (n_new == 0 || taps_dev != nullptr);
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && \
    !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    impl_->sync_solo_graph_slice_tier();
#endif
    if (use_graph) {
        if (n_new > 0 && impl_->graph_taps != taps_dev) {
            impl_->drop_graphs();
            impl_->graph_taps = taps_dev;
        }
        if (!impl_->exec[n_new]) {
            const Clock::time_point tc = Clock::now();
            if (!impl_->capture_graph(n_new, taps_dev, err)) return false;
            ms_capture += ms_since(tc);
        }
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        const cudaError_t le = cudaGraphLaunch(impl_->exec[n_new], impl_->cs);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: cudaGraphLaunch: ") + cudaGetErrorString(le);
            return false;
        }
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    } else {
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        if (!impl_->record_round(taps_dev, n_new, impl_->cs, err)) return false;
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    }

    impl_->launched = true;
    return true;
}

bool DFlash2Drafter::draft_finish(int32_t* drafts, float* probs, std::string& err) {
    if (!impl_->launched) {
        err = "dflash2_poly: draft_finish() without draft_launch()";
        return false;
    }
    impl_->launched = false;
    const OnDevice on_dev(impl_->device);
    const cudaError_t se = cudaStreamSynchronize(impl_->cs);
    if (se != cudaSuccess) {
        err = std::string("dflash2_poly: draft sync: ") + cudaGetErrorString(se);
        return false;
    }
    if (impl_->draft_waited_early) {
        impl_->early_inflight = false;
        impl_->draft_waited_early = false;
    }
    const float* hp = reinterpret_cast<const float*>(impl_->h_out) + 16;
    const int k_max = impl_->cfg.block_size - 1;
    for (int i = 0; i < k_max; ++i) {
        if (i < impl_->ndraft) {
            if (drafts) drafts[i] = impl_->h_out[i];
            if (probs) probs[i] = hp[i];
        } else {
            if (drafts) drafts[i] = 0;
            if (probs) probs[i] = 0.0f;
        }
    }
    if (impl_->last_draw_active) {
        auto& dctx = dflash2_draw_context();
        const int max_d_cfg = impl_->max_drafts_for_cfg();
        const int n_out = std::min(impl_->ndraft, max_d_cfg);
        const int32_t* hq_ids = impl_->h_out + 32;
        const float* hq_p = reinterpret_cast<const float*>(impl_->h_out) + 32 + max_d_cfg * kTopK;
        std::memcpy(dctx.q_ids, hq_ids, (size_t) n_out * kTopK * sizeof(int32_t));
        std::memcpy(dctx.q_p, hq_p, (size_t) n_out * kTopK * sizeof(float));
        dctx.pos = impl_->last_draw_pos;
        dctx.anchor = impl_->last_draw_anchor;
        dctx.n_drafts = n_out;
        dctx.top_k = kTopK;
        dctx.valid = true;
        impl_->last_draw_active = false;
    }
    if (impl_->timing) {
        float g = 0.0f;
        cudaEventElapsedTime(&g, impl_->ev_a, impl_->ev_b);
        ms_gpu += g;
    }
    ms_draft += ms_since(impl_->launch_t0);
    ++rounds;
    return true;
}

bool DFlash2Drafter::draft_launch_mega(void* verify_ev, std::string& err) {
    if (!loaded() || !bound() || impl_->embed_kind != Impl::EmbedKind::kDeviceBuf) {
        err = "dflash2_poly: mega launch requires loaded + bound device_embed";
        return false;
    }
    if (impl_->cfg.block_size > 8) {
        err = "dflash2_poly: draft_launch_mega requires block_size <= 8";
        return false;
    }
    if (!context_wait(err)) return false;

    const OnDevice on_dev(impl_->device);
    if (df2_nvfp4_detail::nv4_has_ctx(impl_->nv4) && !impl_->prewarm_nv4_for_solo(err)) return false;
    impl_->maybe_preload_batch_tc();
    impl_->launch_t0 = Clock::now();
    impl_->draft_waited_early = false;
    impl_->last_draw_active = false;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && \
    !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    impl_->sync_solo_graph_slice_tier();
#endif
    if (impl_->graphs_on && !impl_->exec_mega) {
        const Clock::time_point tc = Clock::now();
        if (!impl_->capture_mega_graph(err)) return false;
        ms_capture += ms_since(tc);
    }
    if (impl_->early_inflight) {
        if (cudaStreamWaitEvent(impl_->cs, impl_->early_done, 0) != cudaSuccess) {
            err = std::string("dflash2_poly: mega draft wait early: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        impl_->draft_waited_early = true;
    }
    if (verify_ev != nullptr) {
        if (cudaStreamWaitEvent(impl_->cs, static_cast<cudaEvent_t>(verify_ev), 0) != cudaSuccess) {
            err = std::string("dflash2_poly: mega draft wait verify: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (impl_->graphs_on && impl_->exec_mega) {
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        const cudaError_t le = cudaGraphLaunch(impl_->exec_mega, impl_->cs);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: mega cudaGraphLaunch: ") + cudaGetErrorString(le);
            return false;
        }
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    } else {
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        if (!impl_->record_round_mega(impl_->cs, err)) return false;
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    }
    impl_->launched = true;
    return true;
}

void DFlash2Drafter::draft_discard_inflight() {
    if (!impl_ || !impl_->launched) return;
    const OnDevice on_dev(impl_->device);
    (void) cudaStreamSynchronize(impl_->cs);
    impl_->launched = false;
    impl_->last_draw_active = false;
    if (impl_->draft_waited_early) {
        impl_->early_inflight = false;
        impl_->draft_waited_early = false;
    }
}

int32_t* DFlash2Drafter::device_meta() const {
    return (impl_ && impl_->loaded && impl_->cfg.block_size <= 8) ? impl_->d_meta : nullptr;
}
int32_t DFlash2Drafter::epoch_value() const {
    return (impl_ && impl_->loaded) ? impl_->ring_of(impl_->active_slot).epoch : 0;
}
bool DFlash2Drafter::uses_device_embed() const {
    return impl_ && impl_->bound_embed &&
           (impl_->embed_kind == Impl::EmbedKind::kDeviceBuf || impl_->embed_kind == Impl::EmbedKind::kCallback);
}

bool DFlash2Drafter::draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts,
                           float* probs, std::string& err) {
    return draft_launch(taps_dev, n_new, pos0, anchor, err) && draft_finish(drafts, probs, err);
}

bool DFlash2Drafter::chain_supported() const {
    return impl_ && impl_->loaded && impl_->bound_embed && impl_->bound_head && impl_->chain_on && !impl_->tree_on &&
           impl_->cfg.block_size >= 2;
}

bool DFlash2Drafter::draft_chain(int64_t pos_blk2, int32_t anchor_blk2, int32_t* drafts2, float* probs2,
                                 std::string& err) {
    if (!chain_supported()) {
        err = "dflash2_poly: chain draft not supported";
        return false;
    }
    if (impl_->launched) {
        err = "dflash2_poly: draft_chain() while Block 1 is still in-flight";
        return false;
    }
    const int B = impl_->cfg.block_size;
    if (pos_blk2 < B - 1) {
        err = "dflash2_poly: invalid pos_blk2";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos_blk2 + B > kRing) {
        err = "dflash2_poly: chain draft exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    if (df2_nvfp4_detail::nv4_has_ctx(impl_->nv4) && !impl_->prewarm_nv4_for_solo(err)) return false;
    impl_->maybe_preload_batch_tc();
    const Clock::time_point t0 = Clock::now();
    const int mh = impl_->meta_half();
    const int blk_off = impl_->meta_blk_off();
    const int tok_off = impl_->meta_tok_off();
    for (int i = 0; i < mh; ++i) impl_->h_meta[blk_off + i] = (int32_t) (pos_blk2 + i);
    impl_->h_meta[impl_->meta_anc_off()] = anchor_blk2;
    impl_->h_meta[impl_->meta_s_off()] = (int32_t) pos_blk2;
    impl_->h_meta[impl_->meta_ep_off()] = impl_->ring_of(impl_->active_slot).epoch;
    impl_->h_meta[impl_->meta_draw_off()] = 0;   // greedy T=0 chain only
    impl_->h_meta[tok_off] = anchor_blk2;
    for (int i = 1; i < mh; ++i) impl_->h_meta[tok_off + i] = impl_->cfg.mask_token_id;
    if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
        impl_->host_embed_fn(anchor_blk2, impl_->h_anchor_emb);
    }

    if (impl_->graphs_on) {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && \
    !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
        impl_->sync_solo_graph_slice_tier();
#endif
        if (!impl_->exec_chain) {
            const Clock::time_point tc = Clock::now();
            if (!impl_->capture_chain_graph(err)) return false;
            ms_capture += ms_since(tc);
        }
        const cudaError_t le = cudaGraphLaunch(impl_->exec_chain, impl_->cs);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: chain cudaGraphLaunch: ") + cudaGetErrorString(le);
            return false;
        }
    } else {
        if (!impl_->record_round_chain(impl_->cs, err)) return false;
    }
    const cudaError_t se = cudaStreamSynchronize(impl_->cs);
    if (se != cudaSuccess) {
        err = std::string("dflash2_poly: chain draft sync: ") + cudaGetErrorString(se);
        return false;
    }
    const float* hp = reinterpret_cast<const float*>(impl_->h_out) + 16;
    const int k_max = B - 1;
    for (int i = 0; i < k_max; ++i) {
        if (i < impl_->ndraft) {
            if (drafts2) drafts2[i] = impl_->h_out[i];
            if (probs2) probs2[i] = hp[i];
        } else {
            if (drafts2) drafts2[i] = 0;
            if (probs2) probs2[i] = 0.0f;
        }
    }
    ms_draft += ms_since(t0);
    return true;
}

void DFlash2Drafter::set_max_drafts(int n) {
    const int lim = impl_->loaded ? (impl_->cfg.block_size - 1) : kMaxBlockDrafts;
    n = std::max(1, std::min(n, lim));
    if (n == impl_->ndraft) return;
    if (impl_->device >= 0) {
        const OnDevice on_dev(impl_->device);
        if (impl_->cs) cudaStreamSynchronize(impl_->cs);
        impl_->drop_graphs();
    }
    impl_->ndraft = n;
}

int DFlash2Drafter::max_drafts() const { return impl_->ndraft; }

void DFlash2Drafter::set_tree_mode(bool on, float temp, float depth_decay, int max_width) {
    if (on && impl_->loaded && impl_->cfg.block_size > 8) on = false;
    max_width = std::max(1, std::min(max_width, 16));
    const bool changed = (impl_->tree_on != on) || (impl_->tree_temp != temp) ||
                         (impl_->tree_decay != depth_decay) || (impl_->tree_width != max_width);
    if (!changed) return;
    if (impl_->device >= 0) {
        const OnDevice on_dev(impl_->device);
        if (impl_->cs) cudaStreamSynchronize(impl_->cs);
        impl_->drop_graphs();
    }
    impl_->tree_on = on;
    impl_->tree_temp = temp;
    impl_->tree_decay = depth_decay;
    impl_->tree_width = max_width;
}

bool DFlash2Drafter::tree_mode() const { return impl_ && impl_->tree_on && impl_->h_tree != nullptr; }

const PolyTreeSpec* DFlash2Drafter::last_tree() const {
    return (impl_ && impl_->tree_on && impl_->h_tree) ? impl_->h_tree : nullptr;
}

void DFlash2Drafter::set_graphs_enabled(bool on) {
    if (impl_->graphs_on == on) return;
    impl_->graphs_on = on;
    if (!on && impl_->device >= 0) {
        const OnDevice on_dev(impl_->device);
        if (impl_->cs) cudaStreamSynchronize(impl_->cs);
        impl_->drop_graphs(true);
    }
}

bool DFlash2Drafter::loaded() const { return impl_->loaded; }
bool DFlash2Drafter::bound() const { return impl_->bound_embed && impl_->bound_head; }
const DFlash2Drafter::Config& DFlash2Drafter::config() const { return impl_->cfg; }
DFlash2Drafter::WeightQuant DFlash2Drafter::weight_quant() const { return impl_->wquant; }
const char* DFlash2Drafter::weight_quant_name() const {
    switch (impl_->wquant) {
    case WeightQuant::kBF16: return "BF16";
    case WeightQuant::kQ8_0: return "Q8_0";
    case WeightQuant::kQ4_0: return "Q4_0";
    case WeightQuant::kNVFP4: return "NVFP4";
    default: return "auto";
    }
}
bool DFlash2Drafter::codebook_q4() const { return impl_->cb_q4; }
bool DFlash2Drafter::head_screen() const { return impl_->screen_table != nullptr; }
int DFlash2Drafter::device() const { return impl_->device; }
uint64_t DFlash2Drafter::vram_bytes() const { return impl_->vram; }
float* DFlash2Drafter::landing() const { return impl_->landing; }
void* DFlash2Drafter::stream() const { return impl_->cs; }

bool DFlash2Drafter::debug_final_hidden(std::vector<float>& out, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    const size_t cnt = (size_t) impl_->cfg.block_size * (size_t) impl_->cfg.hidden_size;
    out.resize(cnt);
    if (cudaMemcpyAsync(out.data(), impl_->fn, cnt * sizeof(float), cudaMemcpyDeviceToHost, impl_->cs) != cudaSuccess ||
        cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = "dflash2_poly: debug_final_hidden memcpy failed";
        return false;
    }
    return true;
}

bool DFlash2Drafter::debug_topk(std::vector<int32_t>& tok, std::vector<float>& val, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    const OnDevice on_dev(impl_->device);
    const size_t cnt = (size_t) impl_->ndraft * kTopK;
    tok.resize(cnt);
    val.resize(cnt);
    if (cudaMemcpyAsync(tok.data(), impl_->toptok, cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->cs) !=
            cudaSuccess ||
        cudaMemcpyAsync(val.data(), impl_->topval, cnt * sizeof(float), cudaMemcpyDeviceToHost, impl_->cs) !=
            cudaSuccess ||
        cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = "dflash2_poly: debug_topk memcpy failed";
        return false;
    }
    return true;
}

void DFlash2Drafter::tap_hc_mean(const float* hc_streams, float* out, int64_t out_stride, int n_embd, int hc,
                                 int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0 || hc <= 0) return;
    tap_hc_mean_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), (unsigned) rows), 256, 0,
                         static_cast<cudaStream_t>(stream)>>>(hc_streams, out, out_stride, n_embd, hc);
    check_kernel("tap_hc_mean");
}

void DFlash2Drafter::tap_copy_rows(const float* src, int64_t src_stride, float* out, int64_t out_stride, int n_embd,
                                   int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    tap_copy_rows_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), (unsigned) rows), 256, 0,
                           static_cast<cudaStream_t>(stream)>>>(src, src_stride, out, out_stride, n_embd);
    check_kernel("tap_copy_rows");
}

bool DFlash2Drafter::ensure_slot_rings(int n_slots, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (n_slots < 1) n_slots = 1;
    if (n_slots > kMaxSlotRings) {
        err = "dflash2_poly: requested slot rings exceed kMaxSlotRings";
        return false;
    }
    if (impl_->slot_rings.empty()) {
        impl_->slot_rings.push_back(impl_->make_primary_ring());
    }
    // Lazy per-slot allocation: reserve logical slot entries with allocated=false (0 B VRAM until first use).
    if ((int) impl_->slot_rings.size() < n_slots) {
        impl_->slot_rings.resize((size_t) n_slots);
    }
    return true;
}

int DFlash2Drafter::num_slot_rings() const {
    return impl_->slot_rings.empty() ? (impl_->loaded ? 1 : 0) : (int) impl_->slot_rings.size();
}

bool DFlash2Drafter::has_slot_ring(int slot) const {
    return impl_ && impl_->has_slot_ring(slot);
}

size_t DFlash2Drafter::debug_batch_slot_graph_count() const {
    return (impl_ && impl_->batch_work) ? impl_->batch_work->graphs.size() : 0u;
}

void DFlash2Drafter::set_active_slot(int slot) {
    if (!impl_->loaded) return;
    if (slot < 0 || slot >= kMaxSlotRings) return;
    if (slot > 0 && !impl_->has_slot_ring(slot)) {
        std::string err;
        if (!impl_->ensure_slot_ring(slot, err)) {
            throw std::runtime_error("dflash2_poly: set_active_slot(" + std::to_string(slot) + "): " + err);
        }
    }
    if (impl_->active_slot == slot) return;
    const OnDevice on_dev(impl_->device);
    if (impl_->launched) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->launched = false;
    }
    if (impl_->early_inflight) {
        (void) cudaEventSynchronize(impl_->early_done);
        impl_->early_inflight = false;
        impl_->draft_waited_early = false;
    }
    if (impl_->ctx_pending) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->ctx_pending = false;
    }
    impl_->active_slot = slot;
    if (impl_->graph_slot != slot) {
        for (auto& e : impl_->exec) {
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
        if (impl_->exec_mega) {
            cudaGraphExecDestroy(impl_->exec_mega);
            impl_->exec_mega = nullptr;
        }
        if (impl_->exec_chain) {
            cudaGraphExecDestroy(impl_->exec_chain);
            impl_->exec_chain = nullptr;
        }
        for (auto& e : impl_->exec_ctx) {
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
        impl_->graph_slot = slot;
    }
}

int DFlash2Drafter::active_slot() const { return impl_->active_slot; }

void DFlash2Drafter::reset_slot(int slot) {
    if (!impl_->loaded) return;
    if (!impl_->has_slot_ring(slot)) return;  // unallocated lazy slot -> no-op, 0 allocation
    const OnDevice on_dev(impl_->device);
    if (impl_->launched) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->launched = false;
        if (impl_->draft_waited_early) {
            impl_->early_inflight = false;
            impl_->draft_waited_early = false;
        }
    }
    if (impl_->early_inflight) {
        (void) cudaEventSynchronize(impl_->early_done);
        impl_->early_inflight = false;
        impl_->draft_waited_early = false;
    }
    if (impl_->ctx_pending) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->ctx_pending = false;
    }
    auto& sr = impl_->ring_of(slot);
    ++sr.epoch;
    if (sr.epoch == 0) {
        cudaMemsetAsync(sr.tag, 0xff, (size_t) kRing * sizeof(int64_t), impl_->cs);
        cudaStreamSynchronize(impl_->cs);
        sr.epoch = 1;
    }
    if (slot == 0) impl_->epoch = sr.epoch;
}

bool DFlash2Drafter::copy_slot_ring(int from_slot, int to_slot, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (from_slot < 0 || to_slot < 0 || from_slot >= kMaxSlotRings || to_slot >= kMaxSlotRings) {
        err = "dflash2_poly: copy_slot_ring out of range";
        return false;
    }
    if (from_slot == to_slot) return true;
    if (!impl_->has_slot_ring(from_slot)) {
        reset_slot(to_slot);
        return true;
    }
    if (!context_wait(err) || !early_commit_sync(err)) return false;
    if (!impl_->ensure_slot_ring(to_slot, err)) return false;
    const OnDevice on_dev(impl_->device);
    if (impl_->launched) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->launched = false;
    }
    const auto& src = impl_->ring_of(from_slot);
    auto& dst = impl_->ring_of(to_slot);
    const size_t ring_elems = (size_t) kRing * (size_t) impl_->cfg.num_kv_heads * (size_t) kHd;
    const size_t elem_b = impl_->kv_bf16 ? sizeof(uint16_t) : sizeof(float);
    for (int l = 0; l < impl_->cfg.num_layers; ++l) {
        const void* ks = impl_->kv_bf16 ? (const void*) src.kring_b[l] : (const void*) src.kring[l];
        void* kd = impl_->kv_bf16 ? (void*) dst.kring_b[l] : (void*) dst.kring[l];
        const void* vs = impl_->kv_bf16 ? (const void*) src.vring_b[l] : (const void*) src.vring[l];
        void* vd = impl_->kv_bf16 ? (void*) dst.vring_b[l] : (void*) dst.vring[l];
        if (cudaMemcpyAsync(kd, ks, ring_elems * elem_b, cudaMemcpyDeviceToDevice, impl_->cs) != cudaSuccess ||
            cudaMemcpyAsync(vd, vs, ring_elems * elem_b, cudaMemcpyDeviceToDevice, impl_->cs) != cudaSuccess) {
            err = std::string("dflash2_poly: copy_slot_ring kv: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (cudaMemcpyAsync(dst.tag, src.tag, (size_t) kRing * sizeof(int64_t), cudaMemcpyDeviceToDevice, impl_->cs) !=
        cudaSuccess) {
        err = std::string("dflash2_poly: copy_slot_ring tag: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    dst.epoch = src.epoch;
    if (to_slot == 0) impl_->epoch = dst.epoch;
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: copy_slot_ring sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool DFlash2Drafter::copy_slot(int from_slot, int to_slot, std::string& err) {
    return copy_slot_ring(from_slot, to_slot, err);
}

bool DFlash2Drafter::copy_slot_many(int from_slot, const std::vector<int>& to_slots, bool src_empty,
                                    std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (from_slot < 0 || from_slot >= kMaxSlotRings) {
        err = "dflash2_poly: copy_slot_many from_slot out of range";
        return false;
    }
    if (to_slots.empty()) return true;
    if (src_empty || !impl_->has_slot_ring(from_slot)) {
        for (int to : to_slots) {
            if (to != from_slot && to >= 0 && to < kMaxSlotRings) {
                reset_slot(to);
            }
        }
        return true;
    }
    if (!context_wait(err) || !early_commit_sync(err)) return false;
    for (int to : to_slots) {
        if (to < 0 || to >= kMaxSlotRings) {
            err = "dflash2_poly: copy_slot_many to_slot out of range";
            return false;
        }
        if (to != from_slot && !impl_->ensure_slot_ring(to, err)) return false;
    }
    const OnDevice on_dev(impl_->device);
    if (impl_->launched) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->launched = false;
    }
    const auto& src = impl_->ring_of(from_slot);
    const size_t ring_elems = (size_t) kRing * (size_t) impl_->cfg.num_kv_heads * (size_t) kHd;
    const size_t elem_b = impl_->kv_bf16 ? sizeof(uint16_t) : sizeof(float);
    bool any_copied = false;
    for (int to : to_slots) {
        if (to == from_slot) continue;
        auto& dst = impl_->ring_of(to);
        for (int l = 0; l < impl_->cfg.num_layers; ++l) {
            const void* ks = impl_->kv_bf16 ? (const void*) src.kring_b[l] : (const void*) src.kring[l];
            void* kd = impl_->kv_bf16 ? (void*) dst.kring_b[l] : (void*) dst.kring[l];
            const void* vs = impl_->kv_bf16 ? (const void*) src.vring_b[l] : (const void*) src.vring[l];
            void* vd = impl_->kv_bf16 ? (void*) dst.vring_b[l] : (void*) dst.vring[l];
            if (cudaMemcpyAsync(kd, ks, ring_elems * elem_b, cudaMemcpyDeviceToDevice, impl_->cs) != cudaSuccess ||
                cudaMemcpyAsync(vd, vs, ring_elems * elem_b, cudaMemcpyDeviceToDevice, impl_->cs) != cudaSuccess) {
                err = std::string("dflash2_poly: copy_slot_many kv: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        if (cudaMemcpyAsync(dst.tag, src.tag, (size_t) kRing * sizeof(int64_t), cudaMemcpyDeviceToDevice, impl_->cs) !=
            cudaSuccess) {
            err = std::string("dflash2_poly: copy_slot_many tag: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        dst.epoch = src.epoch;
        if (to == 0) impl_->epoch = dst.epoch;
        any_copied = true;
    }
    if (any_copied && cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: copy_slot_many sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

size_t DFlash2Drafter::slot_ring_bytes() const {
    if (!impl_ || !impl_->loaded) return 0;
    const size_t ring_elems = (size_t) kRing * (size_t) impl_->cfg.num_kv_heads * (size_t) kHd;
    const size_t elem_b = impl_->kv_bf16 ? sizeof(uint16_t) : sizeof(float);
    return (size_t) impl_->cfg.num_layers * 2u * ring_elems * elem_b + (size_t) kRing * sizeof(int64_t);
}

bool DFlash2Drafter::save_slot_ring_host(int slot, void* host_dst, int32_t& epoch_out, std::string& err) {
    if (!impl_ || !impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (!impl_->has_slot_ring(slot) || !host_dst) {
        err = "dflash2_poly: save_slot_ring_host invalid args or unallocated slot";
        return false;
    }
    if (!context_wait(err) || !early_commit_sync(err)) return false;
    const OnDevice on_dev(impl_->device);
    if (impl_->launched) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->launched = false;
    }
    const auto& src = impl_->ring_of(slot);
    const size_t ring_elems = (size_t) kRing * (size_t) impl_->cfg.num_kv_heads * (size_t) kHd;
    const size_t elem_b = impl_->kv_bf16 ? sizeof(uint16_t) : sizeof(float);
    const size_t kv_bytes = ring_elems * elem_b;
    uint8_t* p = static_cast<uint8_t*>(host_dst);
    for (int l = 0; l < impl_->cfg.num_layers; ++l) {
        const void* ks = impl_->kv_bf16 ? (const void*) src.kring_b[l] : (const void*) src.kring[l];
        const void* vs = impl_->kv_bf16 ? (const void*) src.vring_b[l] : (const void*) src.vring[l];
        if (cudaMemcpyAsync(p, ks, kv_bytes, cudaMemcpyDeviceToHost, impl_->cs) != cudaSuccess ||
            cudaMemcpyAsync(p + kv_bytes, vs, kv_bytes, cudaMemcpyDeviceToHost, impl_->cs) != cudaSuccess) {
            err = std::string("dflash2_poly: save_slot_ring_host kv: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        p += 2u * kv_bytes;
    }
    if (cudaMemcpyAsync(p, src.tag, (size_t) kRing * sizeof(int64_t), cudaMemcpyDeviceToHost, impl_->cs) !=
        cudaSuccess) {
        err = std::string("dflash2_poly: save_slot_ring_host tag: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: save_slot_ring_host sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    epoch_out = src.epoch;
    return true;
}

bool DFlash2Drafter::load_slot_ring_host(int slot, const void* host_src, int32_t epoch_in, std::string& err) {
    if (!impl_ || !impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (slot < 0 || slot >= kMaxSlotRings || !host_src) {
        err = "dflash2_poly: load_slot_ring_host invalid args";
        return false;
    }
    if (!context_wait(err) || !early_commit_sync(err)) return false;
    if (!impl_->ensure_slot_ring(slot, err)) return false;
    const OnDevice on_dev(impl_->device);
    if (impl_->launched) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->launched = false;
    }
    auto& dst = impl_->ring_of(slot);
    const size_t ring_elems = (size_t) kRing * (size_t) impl_->cfg.num_kv_heads * (size_t) kHd;
    const size_t elem_b = impl_->kv_bf16 ? sizeof(uint16_t) : sizeof(float);
    const size_t kv_bytes = ring_elems * elem_b;
    const uint8_t* p = static_cast<const uint8_t*>(host_src);
    for (int l = 0; l < impl_->cfg.num_layers; ++l) {
        void* kd = impl_->kv_bf16 ? (void*) dst.kring_b[l] : (void*) dst.kring[l];
        void* vd = impl_->kv_bf16 ? (void*) dst.vring_b[l] : (void*) dst.vring[l];
        if (cudaMemcpyAsync(kd, p, kv_bytes, cudaMemcpyHostToDevice, impl_->cs) != cudaSuccess ||
            cudaMemcpyAsync(vd, p + kv_bytes, kv_bytes, cudaMemcpyHostToDevice, impl_->cs) != cudaSuccess) {
            err = std::string("dflash2_poly: load_slot_ring_host kv: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        p += 2u * kv_bytes;
    }
    if (cudaMemcpyAsync(dst.tag, p, (size_t) kRing * sizeof(int64_t), cudaMemcpyHostToDevice, impl_->cs) !=
        cudaSuccess) {
        err = std::string("dflash2_poly: load_slot_ring_host tag: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    dst.epoch = epoch_in;
    if (slot == 0) impl_->epoch = dst.epoch;
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: load_slot_ring_host sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool DFlash2Drafter::context_slot(int slot, const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (slot < 0 || slot >= kMaxSlotRings) {
        err = "dflash2_poly: context_slot out of range";
        return false;
    }
    if (n <= 0) return true;
    if (pos0 < 0) {
        err = "dflash2_poly: negative pos0";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity";
        return false;
    }
    if (!impl_->ensure_slot_ring(slot, err)) return false;
    if (impl_->launched) {
        const OnDevice sync_dev(impl_->device);
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->launched = false;
    }
    if (slot == impl_->active_slot) {
        return context(taps_dev, n, pos0, err);
    }
    if (!context_wait(err) || !early_commit_sync(err)) return false;
    const Clock::time_point t0 = Clock::now();
    const OnDevice on_dev(impl_->device);
    const int N = impl_->cfg.hidden_size;
    const int tap_n = (int) impl_->cfg.tap_layers.size() * N;
    const bool is_nv4 = (impl_->wquant == WeightQuant::kNVFP4 && df2_nvfp4_detail::nv4_has_ctx(impl_->nv4));
    const bool bf16 = (impl_->wquant == WeightQuant::kBF16 || is_nv4);
    if (df2_nvfp4_detail::nv4_has_ctx(impl_->nv4) && !impl_->prewarm_nv4_for_solo(err)) return false;
    impl_->maybe_preload_batch_tc();
    if (impl_->cfg.use_sliding_window && n > impl_->cfg.sliding_window) {
        const int64_t skip = n - impl_->cfg.sliding_window;
        taps_dev += skip * (int64_t) tap_n;
        pos0 += skip;
        n -= skip;
    }
    const auto& sr = impl_->ring_of(slot);
    impl_->h_meta[impl_->meta_ep_off()] = sr.epoch;
    copy_i32_kernel<<<1, impl_->meta_ints(), 0, impl_->cs>>>(impl_->d_meta, impl_->m_meta, impl_->meta_ints());

#if defined(STRATA_DF2_HAS_CUBLAS)
    const auto cublas_st = impl_->run_context_cublas(
        sr, taps_dev, n, pos0, /*record_fork_ev=*/false, "context_slot", err);
    if (cublas_st == Impl::CtxCublasStatus::kError) return false;
    if (cublas_st == Impl::CtxCublasStatus::kOk) {
        // Completed via cuBLAS BF16 Tensor Core path; proceed to final stream sync.
    } else
#endif
    if (impl_->ensure_ctx_batch()) {
        auto* cb = impl_->ctx_batch;
        const int kB = cb->cap;
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(kB, n - off);
            const float* src = taps_dev + off * (int64_t) tap_n;
            iota_pos_kernel<<<(m + 255) / 256, 256, 0, impl_->cs>>>(cb->pos, (int32_t) (pos0 + off), m);
            rope_table_inv_kernel<<<m, 64, 0, impl_->cs>>>(cb->pos, m, impl_->rope_inv, cb->rt);
            if (!bf16) {
                quant_rows_kernel<<<dim3((tap_n / 32 + 7) / 8, m), 256, 0, impl_->cs>>>(
                    src, tap_n, reinterpret_cast<int8_t*>(cb->xqc), cb->xdc);
            }
            try {
                if (is_nv4) {
                    df2_nvfp4_detail::nv4_matmul_fc(impl_->nv4, src, cb->fcy, m, impl_->cs, 0);
                } else {
                    const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
                    float* fco[1] = {cb->fcy};
                    impl_->launch_gemm(fcm, fco, 1, src, cb->xqc, cb->xdc, m, impl_->cs);
                }
            } catch (const std::exception& e) {
                err = std::string("dflash2_poly: context_slot fc: ") + e.what();
                return false;
            }
            rms_quant_kernel<<<m, 256, 0, impl_->cs>>>(cb->fcy, impl_->hidden_norm, bf16 ? cb->hctx : nullptr, N,
                                                       impl_->cfg.rms_norm_eps,
                                                       bf16 ? nullptr : reinterpret_cast<int8_t*>(cb->xqc),
                                                       bf16 ? nullptr : cb->xdc);
            if (!impl_->record_context_kv_for(sr, m, cb->hctx, cb->xqc, cb->xdc, cb->pos, cb->rt, cb->kc, cb->vc,
                                              impl_->cs, err, impl_->d_meta + impl_->meta_ep_off(), false,
                                              cb->nv4_kv_tmp))
                return false;
            off += m;
        }
    } else {
        err = "dflash2_poly: ctx_batch allocation failed";
        return false;
    }
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: context_slot sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ms_ctx += ms_since(t0);
    return true;
}

bool DFlash2Drafter::draft_slot(int slot, const float* taps_dev, int n_new, int64_t pos0, int32_t anchor,
                                int32_t* drafts, float* probs, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return false;
    }
    if (slot < 0 || slot >= kMaxSlotRings) {
        err = "dflash2_poly: draft_slot out of range";
        return false;
    }
    if (!impl_->ensure_slot_ring(slot, err)) return false;
    set_active_slot(slot);
    return draft(taps_dev, n_new, pos0, anchor, drafts, probs, err);
}

int DFlash2Drafter::batch_landing_rows() const {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    return kBatchLandingRows;
#else
    return 64;
#endif
}

float* DFlash2Drafter::batch_landing(std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: not loaded";
        return nullptr;
    }
    const int cap = batch_landing_rows();
    if (impl_->batch_landing_dev && impl_->batch_landing_cap >= cap) {
        return impl_->batch_landing_dev;
    }
    const OnDevice on_dev(impl_->device);
    const size_t tap_n = std::max<size_t>(impl_->cfg.tap_layers.size(), 1) * (size_t) impl_->cfg.hidden_size;
    const size_t bytes = (size_t) cap * tap_n * sizeof(float);
    float* ptr = nullptr;
    if (cudaMalloc((void**) &ptr, bytes) != cudaSuccess) {
        err = std::string("dflash2_poly: batch_landing alloc: ") + cudaGetErrorString(cudaGetLastError());
        return nullptr;
    }
    impl_->batch_landing_dev = ptr;
    impl_->batch_landing_cap = cap;
    impl_->vram += bytes;
    return impl_->batch_landing_dev;
}

bool DFlash2Drafter::draft_batch(const float* batch_taps_dev, const BatchSlotReq* reqs, int n_reqs,
                                 int32_t* drafts_out, float* probs_out, int stride_drafts, std::string& err,
                                 int max_drafts_override) {
    if (!loaded() || !bound()) {
        err = "dflash2_poly: draft_batch requires loaded and bound drafter";
        return false;
    }
    if (!reqs || n_reqs < 1 || n_reqs > kMaxBatchReqs || stride_drafts < 1) {
        err = "dflash2_poly: draft_batch invalid args";
        return false;
    }
    const size_t tap_n = impl_->cfg.tap_layers.size() * (size_t) impl_->cfg.hidden_size;
    BatchSlotItem items[kMaxBatchReqs]{};
    int32_t tmp_tok[kMaxBatchReqs][kMaxBlockDrafts]{};
    float tmp_prob[kMaxBatchReqs][kMaxBlockDrafts]{};
    for (int i = 0; i < n_reqs; ++i) {
        const BatchSlotReq& r = reqs[i];
        if (r.slot < 0 || r.slot >= kMaxSlotRings || r.n_new < 0 || r.pos0 < 0 ||
            (r.n_new > 0 && (batch_taps_dev == nullptr || r.row_off < 0))) {
            err = "dflash2_poly: draft_batch invalid slot request";
            return false;
        }
        items[i].slot = r.slot;
        items[i].taps_dev = (r.n_new > 0) ? (batch_taps_dev + (size_t) r.row_off * tap_n) : nullptr;
        items[i].n_new = r.n_new;
        items[i].pos0 = r.pos0;
        items[i].anchor = r.anchor;
        items[i].out_drafts = tmp_tok[i];
        items[i].out_probs = probs_out ? tmp_prob[i] : nullptr;
        items[i].taps_in_batch = false;
    }
    struct BctxStrideGuard {
        int& dst;
        int prev;
        BctxStrideGuard(int& d, int v) noexcept : dst(d), prev(d) { dst = v; }
        ~BctxStrideGuard() noexcept { dst = prev; }
    } bctx_stride_guard(impl_->batch_bctx_stride, stride_drafts);
    if (!draft_slots(items, n_reqs, max_drafts_override, err)) return false;
    const int B = impl_->cfg.block_size;
    const int nd = std::clamp(max_drafts_override > 0 ? std::min(B - 1, max_drafts_override) : impl_->ndraft, 1,
                              impl_->max_drafts_for_cfg());
    const int copy_n = std::min(nd, stride_drafts);
    for (int i = 0; i < n_reqs; ++i) {
        if (drafts_out) {
            for (int j = 0; j < copy_n; ++j) drafts_out[(size_t) i * (size_t) stride_drafts + j] = tmp_tok[i][j];
        }
        if (probs_out) {
            for (int j = 0; j < copy_n; ++j) probs_out[(size_t) i * (size_t) stride_drafts + j] = tmp_prob[i][j];
        }
    }
    return true;
}

bool DFlash2Drafter::wide_batch_supported() const noexcept {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    return impl_ != nullptr && impl_->attn_tc;
#else
    return false;
#endif
}

int DFlash2Drafter::max_batch_slots() const noexcept {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (!wide_batch_supported()) return kLegacyBatchSlots;
    if (impl_ != nullptr && impl_->loaded && impl_->cfg.block_size > 8) return kMaxBatchReqs;
    return effective_max_batch_slots();
#else
    return kMaxBatchSlots;
#endif
}

int DFlash2Drafter::batch_work_cap_slots() const {
    return (impl_ && impl_->batch_work) ? impl_->batch_work->cap_slots : 0;
}

size_t DFlash2Drafter::batch_work_vram_bytes() const {
    return (impl_ && impl_->batch_work) ? impl_->batch_work->vram_bytes : 0;
}

float* DFlash2Drafter::batch_taps(std::string& err) {
    if (!impl_->ensure_batch_work(err)) return nullptr;
    return impl_->batch_work->taps;
}

bool DFlash2Drafter::can_draft_slots(const BatchSlotItem* items, int n_items) const {
    if (!loaded() || !bound() || impl_->cfg.block_size > kMaxBlockRows || items == nullptr || n_items < 1 ||
        n_items > max_batch_slots())
        return false;
    // draft_slots() uses batch_work and batch_work->graphs exclusively and never reads or mutates tree_on / h_tree /
    // solo exec[0..meta_half()], so it coexists with solo tree_mode() without tearing down solo graphs.
    const int ns = (impl_->cfg.block_size > 8) ? kMaxSlotRings : num_slot_rings();
    for (int i = 0; i < n_items; ++i) {
        if (items[i].slot < 0 || items[i].slot >= ns || items[i].n_new < 0 || items[i].pos0 < 0 ||
            items[i].out_drafts == nullptr) {
            return false;
        }
    }
    return true;
}

bool DFlash2Drafter::draft_slots(const BatchSlotItem* items, int n_items, int max_drafts, std::string& err) {
    if (!can_draft_slots(items, n_items)) {
        err = "dflash2_poly: draft_slots preconditions not met";
        return false;
    }
    if (!context_wait(err) || !early_commit_sync(err)) return false;
    if (impl_->launched) {
        const OnDevice sync_dev(impl_->device);
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->launched = false;
    }
    const int B = impl_->cfg.block_size;
    const int nd = std::clamp(max_drafts > 0 ? std::min(B - 1, max_drafts) : impl_->ndraft, 1,
                              impl_->max_drafts_for_cfg());
    // Strictly causal block truncation: rows [0..nd] never read rows > nd (conv reads only local_b/local_b-1;
    // causal attention masks (k - nprev) <= row), so B_eff = nd + 1 is 0-ULP exact and cuts B_all up to 2.67x.
    const int B_eff = (impl_->cfg.is_causal && nd + 1 < B) ? (nd + 1) : B;
    int req_ctx = 0;
    int preserve_taps = 0;
    for (int i = 0; i < n_items; ++i) {
        if (items[i].n_new > 0) {
            if (items[i].taps_in_batch) {
                req_ctx += items[i].n_new;
                preserve_taps += items[i].n_new;
            } else if (items[i].n_new <= B) {
                req_ctx += items[i].n_new;
            }
        }
    }
    const bool is_nv4 = (impl_->wquant == WeightQuant::kNVFP4 && df2_nvfp4_detail::nv4_has_ctx(impl_->nv4));
    const bool is_nv4_bucket_ctx =
        is_nv4 && (df2_nvfp4_detail::nv4_sm120_plan_active(impl_->nv4) ||
                   df2_nvfp4_detail::nv4_sm121_pad16_active(impl_->nv4));
    const int req_ctx_pad = (is_nv4_bucket_ctx && req_ctx > 0) ? ((req_ctx + 15) & ~15) : req_ctx;
    if (!impl_->ensure_batch_work(err, n_items, n_items * B_eff, n_items * nd,
                                  std::max(n_items * B, req_ctx_pad), preserve_taps)) {
        return false;
    }
    for (int i = 0; i < n_items; ++i) {
        if (!impl_->ensure_slot_ring(items[i].slot, err)) return false;
    }

    const int bctx_stride_d = (impl_->batch_bctx_stride > 0) ? impl_->batch_bctx_stride : nd;
    auto& bctx = batch_dflash2_draw_context();
    const bool use_batch_lev = bctx.active && bctx.n_reqs > 0 && bctx.chunk_off >= 0 &&
                               (bctx.chunk_off + n_items) <= bctx.n_reqs &&
                               (bctx.chunk_off + n_items) <= BatchDFlash2DrawContext::kMaxReqs &&
                               bctx_stride_d > 0 &&
                               bctx_stride_d <= BatchDFlash2DrawContext::kMaxDrafts;
    bool lev_committed = false;
    struct LevFailGuard {
        BatchDFlash2DrawContext& ctx;
        bool active;
        bool& committed;
        ~LevFailGuard() noexcept {
            if (active && !committed) ctx.valid = false;
        }
    } lev_fail_guard{bctx, use_batch_lev, lev_committed};

    const OnDevice on_dev(impl_->device);
    impl_->maybe_preload_batch_tc();
    const Clock::time_point t0 = Clock::now();
    auto* bw = impl_->batch_work;
    if (use_batch_lev && !impl_->ensure_batch_leviathan(bw, (size_t) n_items * (size_t) nd * kTopK, err)) {
        return false;
    }
    const bool use_indirect_wide = bw->wide_mode && impl_->attn_tc && bw->d_descs != nullptr && bw->h_descs != nullptr;
    const int N = impl_->cfg.hidden_size;
    const int I = impl_->cfg.intermediate_size;
    const int G = impl_->cfg.conv_group_size;
    const int HQ = impl_->cfg.num_heads * kHd;
    const int KV = impl_->cfg.num_kv_heads * kHd;
    const int dyn_stride = 2 * impl_->cfg.conv_kernel_size * (N / G);
    const int dyn_half = impl_->cfg.conv_kernel_size * (N / G);
    const size_t tap_n = impl_->cfg.tap_layers.size() * (size_t) N;
    const bool bf16 = (impl_->wquant == WeightQuant::kBF16 || is_nv4);

    // 1. Gather context rows across all slots (flushing any wide > B commits directly first).
    int ctx_n[Impl::BatchSlotsWork::kMaxS] = {};
    int ctx_off[Impl::BatchSlotsWork::kMaxS] = {};
    int total_ctx = 0;
    for (int i = 0; i < n_items; ++i) {
        if (items[i].n_new == 0) {
            ctx_n[i] = 0;
            ctx_off[i] = total_ctx;
        } else if (items[i].n_new > bw->max_ctx - total_ctx ||
                   (!items[i].taps_in_batch && items[i].n_new > B)) {
            if (items[i].taps_dev == nullptr) {
                err = "dflash2_poly: wide slot requires taps_dev";
                return false;
            }
            if (!context_slot(items[i].slot, items[i].taps_dev, items[i].n_new, items[i].pos0, err)) return false;
            ctx_n[i] = 0;
            ctx_off[i] = total_ctx;
        } else {
            ctx_n[i] = items[i].n_new;
            ctx_off[i] = total_ctx;
            if (!items[i].taps_in_batch) {
                if (items[i].taps_dev == nullptr) {
                    err = "dflash2_poly: slot missing taps_dev";
                    return false;
                }
                if (cudaMemcpyAsync(bw->taps + (size_t) total_ctx * tap_n, items[i].taps_dev,
                                    (size_t) ctx_n[i] * tap_n * sizeof(float), cudaMemcpyDeviceToDevice, impl_->cs) !=
                    cudaSuccess) {
                    err = std::string("dflash2_poly: draft_slots taps copy: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
            total_ctx += ctx_n[i];
        }
    }
    // Bucket wide indirect context execution to multiples of 16 strictly on native NVFP4 sm120_plan
    // or sm121_pad16 tiers (matching NVFP4 pad16 without inflating non-NVFP4 or AUTOTUNE=0 GEMMs).
    // Zero padding taps outside graph so dynamic amax is 0-ULP invariant.
    const int ctx_exec =
        (use_indirect_wide && is_nv4_bucket_ctx && total_ctx > 0 && ((total_ctx + 15) & ~15) <= bw->max_ctx)
            ? ((total_ctx + 15) & ~15)
            : total_ctx;
    if (ctx_exec > total_ctx) {
        if (cudaMemsetAsync(bw->taps + (size_t) total_ctx * tap_n, 0,
                            (size_t) (ctx_exec - total_ctx) * tap_n * sizeof(float), impl_->cs) != cudaSuccess) {
            err = std::string("dflash2_poly: draft_slots taps pad zero: ") +
                  cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }

    // 2. Populate mapped metadata buffer for both context and block passes (and pinned layer descriptors in wide mode).
    int32_t* hm = bw->h_meta;
    uint8_t* hm_row_slot = reinterpret_cast<uint8_t*>(hm + bw->off_row_slot);
    if (use_batch_lev) {
        for (int i = 0; i < n_items; ++i) {
            const int src_req = bctx.chunk_off + i;
            const float raw_dt = bctx.draw_temp[src_req];
            const float dt = (std::isfinite(raw_dt) && raw_dt > 0.0f) ? raw_dt : 0.0f;
            int32_t* dm = hm + bw->off_draw_meta + i * 8;
            if (dt > 0.0f) {
                int32_t dt_bits = 0;
                std::memcpy(&dt_bits, &dt, sizeof(dt_bits));
                const uint64_t seed = bctx.seed[src_req];
                const uint64_t ctr = bctx.counter[src_req];
                dm[0] = dt_bits;
                dm[1] = static_cast<int32_t>(static_cast<uint32_t>(seed & 0xffffffffull));
                dm[2] = static_cast<int32_t>(static_cast<uint32_t>(seed >> 32));
                dm[3] = static_cast<int32_t>(static_cast<uint32_t>(ctr & 0xffffffffull));
                dm[4] = static_cast<int32_t>(static_cast<uint32_t>(ctr >> 32));
                dm[5] = 0;
                dm[6] = 0;
                dm[7] = 0;
            } else {
                std::memset(dm, 0, 8u * sizeof(int32_t));
            }
        }
    } else {
        std::memset(hm + bw->off_draw_meta, 0, (size_t) n_items * 8u * sizeof(int32_t));
    }
    for (int i = 0; i < n_items; ++i) {
        const auto& sr = impl_->ring_of(items[i].slot);
        for (int r = 0; r < ctx_n[i]; ++r) {
            hm[bw->off_ctx_pos + ctx_off[i] + r] = (int32_t) (items[i].pos0 + r);
            hm_row_slot[ctx_off[i] + r] = (uint8_t) i;
        }
        const int64_t s_pos = items[i].pos0 + items[i].n_new;
        if (!impl_->cfg.use_sliding_window && s_pos > kRing) {
            err = "dflash2_poly: draft_slots context exceeds ring capacity";
            return false;
        }
        for (int r = 0; r < B_eff; ++r) {
            hm[bw->off_blk_pos + i * B_eff + r] = (int32_t) (s_pos + r);
            hm[bw->off_blk_tok + i * B_eff + r] = (r == 0) ? items[i].anchor : impl_->cfg.mask_token_id;
        }
        hm[bw->off_anchor_tok + i] = items[i].anchor;
        hm[bw->off_anchor_pos + i] = (int32_t) s_pos;
        hm[bw->off_epoch + i] = sr.epoch;
        if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
            impl_->host_embed_fn(items[i].anchor, bw->h_anchor_embs + (size_t) i * (size_t) N);
        }
    }
    for (int r = total_ctx; r < ctx_exec; ++r) {
        hm[bw->off_ctx_pos + r] = 0;
        hm_row_slot[r] = 0xFFu;
    }
    if (use_indirect_wide) {
        for (int l = 0; l < impl_->cfg.num_layers; ++l) {
            auto& kv_d = bw->h_descs[l].kv;
            auto& at_d = bw->h_descs[l].attn;
            for (int i = 0; i < n_items; ++i) {
                const auto& sr = impl_->ring_of(items[i].slot);
                kv_d.kring[i] = sr.kring[l];
                kv_d.vring[i] = sr.vring[l];
                kv_d.kring_b[i] = sr.kring_b[l];
                kv_d.vring_b[i] = sr.vring_b[l];
                kv_d.tag[i] = (l == 0) ? sr.tag : nullptr;
                at_d.kring[i] = impl_->kv_bf16 ? (const void*) sr.kring_b[l] : (const void*) sr.kring[l];
                at_d.vring[i] = impl_->kv_bf16 ? (const void*) sr.vring_b[l] : (const void*) sr.vring[l];
                at_d.tag[i] = sr.tag;
            }
        }
    }
    for (int i = 0; i < n_items; ++i) {
        for (int j = 0; j < nd; ++j) ((volatile int32_t*) bw->h_out)[i * Impl::BatchSlotsWork::kOutStride + j] = -1;
    }

    if (df2_nvfp4_detail::nv4_has_ctx(impl_->nv4) &&
        !impl_->prewarm_nv4_for_batch(n_items * B_eff, n_items * nd, ctx_exec, err)) {
        return false;
    }

    // 3. Batched context pass helper (reads fc_w and per-layer k_proj/v_proj ONCE across all active slots).
    auto record_batch_ctx = [&](cudaStream_t st, bool emit_meta_copy) -> bool {
        try {
            if (emit_meta_copy) {
                copy_i32_kernel<<<1, 256, 0, st>>>(bw->d_meta, bw->m_meta, bw->meta_words);
            }
            poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) ctx_exec), dim3(64), 0, st,
                            bw->d_meta + bw->off_ctx_pos, ctx_exec, impl_->rope_inv, bw->rt_ctx);
            if (!bf16) {
                poly_launch_pdl(quant_rows_kernel, dim3((unsigned) ((tap_n / 32 + 7) / 8), (unsigned) ctx_exec),
                                dim3(256), 0, st, bw->taps, (int) tap_n, reinterpret_cast<int8_t*>(bw->xqc), bw->xdc);
            }
            if (is_nv4) {
                df2_nvfp4_detail::nv4_matmul_fc(impl_->nv4, bw->taps, bw->fcy, ctx_exec, st, 0);
            } else {
                const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
                float* fco[1] = {bw->fcy};
                impl_->launch_gemm(fcm, fco, 1, bw->taps, bw->xqc, bw->xdc, ctx_exec, st);
            }
            poly_launch_pdl(rms_quant_kernel, dim3((unsigned) ctx_exec), dim3(256), 0, st, bw->fcy, impl_->hidden_norm,
                            bf16 ? bw->hctx : (float*) nullptr, N, impl_->cfg.rms_norm_eps,
                            bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(bw->xqc),
                            bf16 ? (float*) nullptr : bw->xdc);
            const uint8_t* d_row_slot = reinterpret_cast<const uint8_t*>(bw->d_meta + bw->off_row_slot);
            for (int l = 0; l < impl_->cfg.num_layers; ++l) {
                const auto& L = impl_->layers[(size_t) l];
                if (is_nv4) {
                    df2_nvfp4_detail::nv4_matmul_kv(impl_->nv4, l, bw->hctx, bw->nv4_kv_tmp, bw->kc, bw->vc,
                                                    ctx_exec, KV, st, 0);
                } else {
                    const Impl::MatSlot* ms[2] = {&L.k_proj, &L.v_proj};
                    float* os[2] = {bw->kc, bw->vc};
                    impl_->launch_gemm(ms, os, 2, bw->hctx, bw->xqc, bw->xdc, ctx_exec, st);
                }
                if (use_indirect_wide) {
                    const Df2KvSlotsDescDev* kv_desc_dev = &bw->d_descs[l].kv;
                    if (impl_->kv_bf16) {
                        poly_launch_pdl(kv_ring_slots_indirect_kernel<true>,
                                        dim3((unsigned) ctx_exec, (unsigned) impl_->cfg.num_kv_heads), dim3(kHd), 0,
                                        st, bw->kc, bw->vc, L.k_norm, bw->d_meta + bw->off_ctx_pos, bw->rt_ctx,
                                        kv_desc_dev, d_row_slot, kRing, impl_->cfg.num_kv_heads,
                                        impl_->cfg.rms_norm_eps, bw->d_meta + bw->off_epoch);
                    } else {
                        poly_launch_pdl(kv_ring_slots_indirect_kernel<false>,
                                        dim3((unsigned) ctx_exec, (unsigned) impl_->cfg.num_kv_heads), dim3(kHd), 0,
                                        st, bw->kc, bw->vc, L.k_norm, bw->d_meta + bw->off_ctx_pos, bw->rt_ctx,
                                        kv_desc_dev, d_row_slot, kRing, impl_->cfg.num_kv_heads,
                                        impl_->cfg.rms_norm_eps, bw->d_meta + bw->off_epoch);
                    }
                } else {
                    Df2KvSlotsDesc kv_desc{};
                    for (int i = 0; i < n_items; ++i) {
                        const auto& sr = impl_->ring_of(items[i].slot);
                        kv_desc.kring[i] = sr.kring[l];
                        kv_desc.vring[i] = sr.vring[l];
                        kv_desc.kring_b[i] = sr.kring_b[l];
                        kv_desc.vring_b[i] = sr.vring_b[l];
                        kv_desc.tag[i] = (l == 0) ? sr.tag : nullptr;
                    }
                    if (impl_->kv_bf16) {
                        poly_launch_pdl(kv_ring_slots_kernel<true>,
                                        dim3((unsigned) ctx_exec, (unsigned) impl_->cfg.num_kv_heads), dim3(kHd), 0,
                                        st, bw->kc, bw->vc, L.k_norm, bw->d_meta + bw->off_ctx_pos, bw->rt_ctx,
                                        kv_desc, d_row_slot, kRing, impl_->cfg.num_kv_heads, impl_->cfg.rms_norm_eps,
                                        bw->d_meta + bw->off_epoch);
                    } else {
                        poly_launch_pdl(kv_ring_slots_kernel<false>,
                                        dim3((unsigned) ctx_exec, (unsigned) impl_->cfg.num_kv_heads), dim3(kHd), 0,
                                        st, bw->kc, bw->vc, L.k_norm, bw->d_meta + bw->off_ctx_pos, bw->rt_ctx,
                                        kv_desc, d_row_slot, kRing, impl_->cfg.num_kv_heads, impl_->cfg.rms_norm_eps,
                                        bw->d_meta + bw->off_epoch);
                    }
                }
                check_kernel("draft_slots_kv_ring");
            }
        } catch (const std::exception& e) {
            err = std::string("dflash2_poly: draft_slots ctx: ") + e.what();
            return false;
        }
        return true;
    };

    // 4. Batched Block + Head + TopK + Selector pass helper.
    auto record_batch_block = [&](cudaStream_t st, bool emit_meta_copy) -> bool {
        try {
            const int B_all = n_items * B_eff;
            const int M_head = n_items * nd;
            if (emit_meta_copy) {
                copy_i32_kernel<<<1, 256, 0, st>>>(bw->d_meta, bw->m_meta, bw->meta_words);
            }
            poly_launch_pdl(rope_table_inv_kernel, dim3((unsigned) B_all), dim3(64), 0, st,
                            bw->d_meta + bw->off_blk_pos, B_all, impl_->rope_inv, bw->rt_blk);
            if (impl_->embed_kind == Impl::EmbedKind::kDeviceBuf) {
                poly_launch_pdl(embed_gather_kernel, dim3((unsigned) ((N + 255) / 256), (unsigned) B_all), dim3(256),
                                0, st, static_cast<const uint8_t*>(impl_->tok_embd_dev), impl_->tok_embd_type,
                                impl_->tok_embd_vocab, bw->d_meta + bw->off_blk_tok, N, bw->h);
            } else if (impl_->embed_kind == Impl::EmbedKind::kCallback) {
                impl_->embed_fn(bw->d_meta + bw->off_blk_tok, B_all, bw->h, st);
            } else {
                poly_launch_pdl(host_embed_fill_slots_kernel, dim3((unsigned) ((N + 255) / 256), (unsigned) n_items),
                                dim3(256), 0, st, bw->m_anchor_embs, impl_->mask_emb_dev, bw->h, N, B_eff, n_items);
            }
            poly_launch_pdl(rms_quant_kernel, dim3((unsigned) B_all), dim3(256), 0, st, bw->h,
                            impl_->layers[0].input_norm, bw->xn, N, impl_->cfg.rms_norm_eps,
                            bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(bw->xqp),
                            bf16 ? (float*) nullptr : bw->xdp);
            for (int l = 0; l < impl_->cfg.num_layers; ++l) {
                const auto& L = impl_->layers[(size_t) l];
                {
                    const Impl::MatSlot* m[1] = {&L.attn_conv_proj};
                    float* y[1] = {bw->dyn};
                    impl_->launch_gemm(m, y, 1, bw->xn, bw->xqp, bw->xdp, B_all, st);
                }
                poly_launch_pdl(conv_quant_kernel, dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) B_all), dim3(256), 0,
                                st, bw->xn, bw->dyn, dyn_stride, L.attn_conv_base, N, G,
                                bf16 ? bw->xc : (float*) nullptr,
                                bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(bw->xqp),
                                bf16 ? (float*) nullptr : bw->xdp, B_eff);
                if (is_nv4) {
                    df2_nvfp4_detail::nv4_matmul_qkv(impl_->nv4, l, bw->xc, bw->gate, bw->q, bw->k, bw->v, B_all, HQ,
                                                     KV, st, 0);
                } else {
                    const Impl::MatSlot* m[3] = {&L.q_proj, &L.k_proj, &L.v_proj};
                    float* y[3] = {bw->q, bw->k, bw->v};
                    impl_->launch_gemm(m, y, 3, bw->xc, bw->xqp, bw->xdp, B_all, st);
                }
                poly_launch_pdl(norm_rope_qk_kernel,
                                dim3((unsigned) B_all, (unsigned) (impl_->cfg.num_heads + impl_->cfg.num_kv_heads)),
                                dim3(kHd), 0, st, bw->q, bw->k, L.q_norm, L.k_norm, bw->rt_blk, bw->qn, bw->kblk,
                                impl_->cfg.num_heads, impl_->cfg.num_kv_heads, impl_->cfg.rms_norm_eps);
#if defined(__HIP_PLATFORM_AMD__)
                if (impl_->hip_wmma && ((n_items > 1 && B_eff <= 8) || (impl_->kv_bf16 && B_eff <= 4))) {
                    const int gqa = impl_->cfg.num_heads / impl_->cfg.num_kv_heads;
                    const int q_tiles = (gqa + 3) / 4;
                    const int n_tiles = impl_->cfg.num_kv_heads * q_tiles;
                    const int win = impl_->cfg.use_sliding_window ? impl_->cfg.sliding_window : 0;
                    const int causal = impl_->cfg.is_causal ? 1 : 0;
                    const int max_keys = (win > 0 ? win : kRing) + B_eff;
                    // Target ~96 total CTAs (2.4 waves on 40-CU Strix Halo) instead of 33*4*8 = 1056 CTAs:
                    // shrinks part_all write+read traffic up to 11x (88 MB -> 8 MB at C=8) with exact math.
                    int n_chunks = std::clamp(96 / std::max(1, n_tiles * n_items), 1, kMaxAttnChunks);
                    int chunk_tokens = ((max_keys + n_chunks - 1) / n_chunks + 31) & ~31;
                    if (chunk_tokens < 64) chunk_tokens = 64;
                    n_chunks = std::min(kMaxAttnChunks, std::max(1, (max_keys + chunk_tokens - 1) / chunk_tokens));
                    const bool use_q16 = impl_->kv_bf16 && (B_eff <= 4);
                    const size_t q_stride = use_q16 ? 16u : 32u;
                    const size_t part_stride = (size_t) n_chunks * (size_t) n_tiles * q_stride * 130u;
                    Df2AttnSlotsDesc desc{};
                    for (int i = 0; i < n_items; ++i) {
                        const auto& sr = impl_->ring_of(items[i].slot);
                        desc.kring[i] = impl_->kv_bf16 ? (const void*) sr.kring_b[l] : (const void*) sr.kring[l];
                        desc.vring[i] = impl_->kv_bf16 ? (const void*) sr.vring_b[l] : (const void*) sr.vring[l];
                        desc.tag[i] = sr.tag;
                    }
                    if (use_q16) {
                        attn_part_wmma_gfx11_batch_q16_kernel<<<dim3((unsigned) n_tiles, (unsigned) n_chunks,
                                                                     (unsigned) n_items),
                                                                128, 0, st>>>(
                            bw->qn, desc, bw->kblk, bw->v, bw->d_meta + bw->off_anchor_pos, kRing, win,
                            impl_->cfg.num_heads, impl_->cfg.num_kv_heads, q_tiles, B_eff, causal, chunk_tokens,
                            bw->part, part_stride, bw->d_meta + bw->off_epoch);
                        check_kernel("attn_part_wmma_gfx11_batch_q16");
                        poly_launch_pdl(attn_merge_batch_kernel<16>,
                                        dim3((unsigned) (n_tiles * 16), 1u, (unsigned) n_items), dim3(kHd), 0, st,
                                        bw->part, part_stride, bw->d_meta + bw->off_anchor_pos, win,
                                        impl_->cfg.num_heads, impl_->cfg.num_kv_heads, q_tiles, B_eff, chunk_tokens,
                                        n_chunks, bf16 ? bw->ao : (float*) nullptr,
                                        bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(bw->xqp),
                                        bf16 ? (float*) nullptr : bw->xdp);
                    } else {
                        if (impl_->kv_bf16) {
                            attn_part_wmma_gfx11_batch_kernel<true><<<dim3((unsigned) n_tiles, (unsigned) n_chunks,
                                                                           (unsigned) n_items),
                                                                      128, 0, st>>>(
                                bw->qn, desc, bw->kblk, bw->v, bw->d_meta + bw->off_anchor_pos, kRing, win,
                                impl_->cfg.num_heads, impl_->cfg.num_kv_heads, q_tiles, B_eff, causal, chunk_tokens,
                                bw->part, part_stride, bw->d_meta + bw->off_epoch);
                        } else {
                            attn_part_wmma_gfx11_batch_kernel<false><<<dim3((unsigned) n_tiles, (unsigned) n_chunks,
                                                                            (unsigned) n_items),
                                                                       128, 0, st>>>(
                                bw->qn, desc, bw->kblk, bw->v, bw->d_meta + bw->off_anchor_pos, kRing, win,
                                impl_->cfg.num_heads, impl_->cfg.num_kv_heads, q_tiles, B_eff, causal, chunk_tokens,
                                bw->part, part_stride, bw->d_meta + bw->off_epoch);
                        }
                        check_kernel("attn_part_wmma_gfx11_batch");
                        poly_launch_pdl(attn_merge_batch_kernel<32>,
                                        dim3((unsigned) (n_tiles * 32), 1u, (unsigned) n_items), dim3(kHd), 0, st,
                                        bw->part, part_stride, bw->d_meta + bw->off_anchor_pos, win,
                                        impl_->cfg.num_heads, impl_->cfg.num_kv_heads, q_tiles, B_eff, chunk_tokens,
                                        n_chunks, bf16 ? bw->ao : (float*) nullptr,
                                        bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(bw->xqp),
                                        bf16 ? (float*) nullptr : bw->xdp);
                    }
                    check_kernel("attn_merge_batch");
                } else
#else
                if (use_indirect_wide) {
                    const int gqa = impl_->cfg.num_heads / impl_->cfg.num_kv_heads;
                    const int q_tiles = (gqa + 3) / 4;
                    const int n_tiles = impl_->cfg.num_kv_heads * q_tiles;
                    const int gz = (B_eff > 8) ? 2 : 1;
                    const int pq = (B_eff > 8) ? 64 : 32;
                    const int win = impl_->cfg.use_sliding_window ? impl_->cfg.sliding_window : 0;
                    const int causal = impl_->cfg.is_causal ? 1 : 0;
                    const int max_prev = (win > 0) ? std::min(win, kRing) : kRing;
                    const int max_keys = max_prev + B_eff;
                    int chunk_tokens = kAttnChunk;
                    const int n_chunks = compute_cuda_batch_attn_chunks(n_items, n_tiles, max_keys, impl_->sm_count,
                                                                        chunk_tokens, gz);
                    const size_t part_stride = (size_t) n_chunks * (size_t) n_tiles * (size_t) pq * 130u;
                    const Df2AttnSlotsDescDev* attn_desc_dev = &bw->d_descs[l].attn;
                    if (impl_->kv_bf16) {
                        poly_launch_pdl(attn_part_tc_batch_kernel<true>,
                                        dim3((unsigned) n_tiles, (unsigned) n_chunks, (unsigned) (n_items * gz)),
                                        dim3(128), 0, st, bw->qn, attn_desc_dev, bw->kblk, bw->v,
                                        bw->d_meta + bw->off_anchor_pos, kRing, win, impl_->cfg.num_heads,
                                        impl_->cfg.num_kv_heads, q_tiles, B_eff, causal, chunk_tokens, bw->part,
                                        part_stride, bw->d_meta + bw->off_epoch);
                    } else {
                        poly_launch_pdl(attn_part_tc_batch_kernel<false>,
                                        dim3((unsigned) n_tiles, (unsigned) n_chunks, (unsigned) (n_items * gz)),
                                        dim3(128), 0, st, bw->qn, attn_desc_dev, bw->kblk, bw->v,
                                        bw->d_meta + bw->off_anchor_pos, kRing, win, impl_->cfg.num_heads,
                                        impl_->cfg.num_kv_heads, q_tiles, B_eff, causal, chunk_tokens, bw->part,
                                        part_stride, bw->d_meta + bw->off_epoch);
                    }
                    check_kernel("attn_part_tc_batch");
                    poly_launch_pdl(attn_merge_batch_kernel<0>, dim3((unsigned) (n_tiles * pq), 1u, (unsigned) n_items),
                                    dim3(kHd), 0, st, bw->part, part_stride, bw->d_meta + bw->off_anchor_pos, win,
                                    impl_->cfg.num_heads, impl_->cfg.num_kv_heads, q_tiles, B_eff, chunk_tokens,
                                    n_chunks, bf16 ? bw->ao : (float*) nullptr,
                                    bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(bw->xqp),
                                    bf16 ? (float*) nullptr : bw->xdp);
                    check_kernel("attn_merge_batch");
                } else
#endif
                for (int i = 0; i < n_items; ++i) {
                    const auto& sr = impl_->ring_of(items[i].slot);
                    const float* qn_i = bw->qn + (size_t) i * (size_t) B_eff * (size_t) HQ;
                    const float* kblk_i = bw->kblk + (size_t) i * (size_t) B_eff * (size_t) KV;
                    const float* v_i = bw->v + (size_t) i * (size_t) B_eff * (size_t) KV;
                    float* ao_i = bw->ao + (size_t) i * (size_t) B_eff * (size_t) HQ;
                    uint8_t* xqp_i = bw->xqp ? (bw->xqp + (size_t) i * (size_t) B_eff * (size_t) HQ) : nullptr;
                    float* xdp_i = bw->xdp ? (bw->xdp + (size_t) i * (size_t) B_eff * (size_t) (HQ / 32)) : nullptr;
                    impl_->launch_attention_for(l, sr, qn_i, kblk_i, v_i, bw->d_meta + bw->off_anchor_pos + i,
                                                bw->d_meta + bw->off_epoch + i, bw->part, /*part_buf_floats=*/0,
                                                ao_i, xqp_i, xdp_i, st, 0, B_eff);
                }
                if (is_nv4) {
                    df2_nvfp4_detail::nv4_matmul_o(impl_->nv4, l, bw->ao, bw->o, B_all, st, 0);
                } else {
                    const Impl::MatSlot* m[1] = {&L.o_proj};
                    float* y[1] = {bw->o};
                    impl_->launch_gemm(m, y, 1, bw->ao, bw->xqp, bw->xdp, B_all, st);
                }
#if defined(__HIP_PLATFORM_AMD__)
                constexpr unsigned kBatchConvRmsThreads = 256u;
#else
                constexpr unsigned kBatchConvRmsThreads = 1024u;
#endif
                poly_launch_pdl(conv_rms_quant_kernel, dim3((unsigned) B_all), dim3(kBatchConvRmsThreads), 0, st, bw->o,
                                bw->dyn + dyn_half, dyn_stride, L.attn_conv_base + 2 * N, bw->h, L.post_attn_norm,
                                bw->xn, N, G, impl_->cfg.rms_norm_eps,
                                bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(bw->xqp),
                                bf16 ? (float*) nullptr : bw->xdp, B_eff);
                {
                    const Impl::MatSlot* m[1] = {&L.mlp_conv_proj};
                    float* y[1] = {bw->dyn};
                    impl_->launch_gemm(m, y, 1, bw->xn, bw->xqp, bw->xdp, B_all, st);
                }
                poly_launch_pdl(conv_quant_kernel, dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) B_all), dim3(256), 0,
                                st, bw->xn, bw->dyn, dyn_stride, L.mlp_conv_base, N, G,
                                bf16 ? bw->xc : (float*) nullptr,
                                bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(bw->xqp),
                                bf16 ? (float*) nullptr : bw->xdp, B_eff);
                if (is_nv4 && df2_nvfp4_detail::nv4_layer_has_gate_up(impl_->nv4, l)) {
                    df2_nvfp4_detail::nv4_matmul_gate_up_down(impl_->nv4, l, bw->xc, bw->gate, bw->swi, bw->mlp, B_all,
                                                              I, st, 0);
                } else if (is_nv4) {
                    df2_nvfp4_detail::nv4_matmul_gate_up_sep(impl_->nv4, l, bw->xc, bw->gate, bw->up, B_all, st, 0);
                    poly_launch_pdl(swiglu_quant_kernel, dim3((unsigned) ((I / 32 + 7) / 8), (unsigned) B_all),
                                    dim3(256), 0, st, bw->gate, bw->up, I, bw->swi, (int8_t*) nullptr,
                                    (float*) nullptr);
                    df2_nvfp4_detail::nv4_matmul_down(impl_->nv4, l, bw->swi, bw->mlp, B_all, st, 0);
                } else {
                    {
                        const Impl::MatSlot* m[2] = {&L.gate_proj, &L.up_proj};
                        float* y[2] = {bw->gate, bw->up};
                        impl_->launch_gemm(m, y, 2, bw->xc, bw->xqp, bw->xdp, B_all, st);
                    }
                    poly_launch_pdl(swiglu_quant_kernel, dim3((unsigned) ((I / 32 + 7) / 8), (unsigned) B_all),
                                    dim3(256), 0, st, bw->gate, bw->up, I, bf16 ? bw->swi : (float*) nullptr,
                                    bf16 ? (int8_t*) nullptr : reinterpret_cast<int8_t*>(bw->xqp),
                                    bf16 ? (float*) nullptr : bw->xdp);
                    {
                        const Impl::MatSlot* m[1] = {&L.down_proj};
                        float* y[1] = {bw->mlp};
                        impl_->launch_gemm(m, y, 1, bw->swi, bw->xqp, bw->xdp, B_all, st);
                    }
                }
                const float* next_gamma =
                    (l + 1 < impl_->cfg.num_layers) ? impl_->layers[(size_t) (l + 1)].input_norm : impl_->final_norm;
                float* next_out = (l + 1 < impl_->cfg.num_layers) ? bw->xn : bw->fn;
                const bool quant_next = (!bf16) && (l + 1 < impl_->cfg.num_layers);
                poly_launch_pdl(conv_rms_quant_kernel, dim3((unsigned) B_all), dim3(kBatchConvRmsThreads), 0, st, bw->mlp,
                                bw->dyn + dyn_half, dyn_stride, L.mlp_conv_base + 2 * N, bw->h, next_gamma, next_out, N,
                                G, impl_->cfg.rms_norm_eps,
                                quant_next ? reinterpret_cast<int8_t*>(bw->xqp) : (int8_t*) nullptr,
                                quant_next ? bw->xdp : (float*) nullptr, B_eff);
            }

            poly_launch_pdl(gather_slot_rows_kernel, dim3((unsigned) M_head), dim3(256), 0, st, bw->fn, B_eff, 1, nd, N,
                            bw->fn_draft);
            if (!bf16) {
                poly_launch_pdl(quant_rows_kernel, dim3((unsigned) ((N / 32 + 7) / 8), (unsigned) M_head), dim3(256), 0,
                                st, bw->fn_draft, N, reinterpret_cast<int8_t*>(bw->xqp), bw->xdp);
            }
            auto quantize_q8_1_batched = [&](const float* src, void* dst, int cols) {
                if (use_indirect_wide) {
                    kernels::native_quantize_q8_1(src, dst, N * cols, 1, st);
                    return;
                }
                const size_t xq_col_bytes = (size_t) (N / 32) * 36u;
                for (int c0 = 0; c0 < cols; c0 += 8) {
                    const int nc = std::min(8, cols - c0);
                    kernels::native_quantize_q8_1(src + (size_t) c0 * N,
                                                  static_cast<uint8_t*>(dst) + (size_t) c0 * xq_col_bytes, N, nc, st);
                }
            };
            if (df2_nvfp4_detail::nv4_has_head(impl_->nv4) && df2_nvfp4_detail::nv4_has_ctx(impl_->nv4)) {
                const int kHeadChunk = (bw->head_chunk > 0) ? bw->head_chunk : 256;
                const int chunk_cap = std::min(M_head, kHeadChunk);
                float* cval = reinterpret_cast<float*>(bw->topscratch);
                int32_t* cidx = reinterpret_cast<int32_t*>(bw->topscratch + (size_t) chunk_cap * kTopBlocks * kTopK);
                const bool head_f32 = df2_nvfp4_detail::nv4_head_f32_enabled();
                for (int h0 = 0; h0 < M_head; h0 += kHeadChunk) {
                    const int hc = std::min(kHeadChunk, M_head - h0);
                    df2_nvfp4_detail::nv4_matmul_head(impl_->nv4, bw->fn_draft + (size_t) h0 * (size_t) N, bw->logits,
                                                      hc, st, 0, head_f32);
                    poly_launch_pdl(topk_part_kernel, dim3((unsigned) hc, (unsigned) kTopBlocks), dim3(256), 0, st,
                                    bw->logits, (int) impl_->n_dvocab, cval, cidx);
                    poly_launch_pdl(topk_merge_kernel, dim3((unsigned) hc), dim3(256), 0, st, cval, cidx, nullptr,
                                    kTopBlocks, bw->topval + (size_t) h0 * kTopK, bw->toptok + (size_t) h0 * kTopK);
                }
            } else if (impl_->screen_table != nullptr) {
                quantize_q8_1_batched(bw->fn_draft, bw->xq_head, M_head);
                draft_head_screen_topk(impl_->screen_table, impl_->head_w, impl_->head_type, bw->xq_head, bw->fn_draft,
                                       N, impl_->n_dvocab, M_head, kTopK, impl_->head_scale, impl_->dvocab,
                                       bw->screen_scratch, bw->topval, bw->toptok, st);
            } else {
                if (impl_->q4_head != nullptr) {
                    q4_draft_head_gemv(impl_->q4_head, bw->fn_draft, bw->q4_act, bw->logits, N, impl_->n_dvocab, M_head,
                                       impl_->head_scale, st);
                } else if (impl_->head_type == 0u) {
                    for (int c0 = 0; c0 < M_head; c0 += 8) {
                        const int nc = std::min(8, M_head - c0);
                        gemv_f32(static_cast<const float*>(impl_->head_w), bw->fn_draft + (size_t) c0 * N,
                                 bw->logits + (size_t) c0 * impl_->n_dvocab, N, (int) impl_->n_dvocab,
                                 (int) impl_->n_dvocab, nc, st);
                    }
                    if (impl_->head_scale != 1.0f)
                        axpy(bw->logits, impl_->head_scale, bw->logits, (int) (M_head * impl_->n_dvocab), false, st);
                } else if (impl_->head_type == 30u) {
                    for (int c0 = 0; c0 < M_head; c0 += 8) {
                        const int nc = std::min(8, M_head - c0);
                        gemv_bf16(static_cast<const uint16_t*>(impl_->head_w), bw->fn_draft + (size_t) c0 * N,
                                  bw->logits + (size_t) c0 * impl_->n_dvocab, N, (int) impl_->n_dvocab,
                                  (int) impl_->n_dvocab, nc, st);
                    }
                    if (impl_->head_scale != 1.0f)
                        axpy(bw->logits, impl_->head_scale, bw->logits, (int) (M_head * impl_->n_dvocab), false, st);
                } else {
                    const size_t bw_gate_bytes =
                        (size_t) bw->max_blk *
                        (is_nv4 ? std::max<size_t>(2u * (size_t) I, (size_t) (HQ + 2 * KV)) : (size_t) I) *
                        sizeof(float);
                    bool head_scaled = false;
                    if (impl_->head_gemm_fn &&
                        impl_->head_gemm_fn(impl_->head_w, impl_->head_scale, bw->fn_draft, bw->logits, M_head,
                                            (int) impl_->n_dvocab, N, st, bw->gate, bw_gate_bytes)) {
                        head_scaled = true;
                    } else {
                        quantize_q8_1_batched(bw->fn_draft, bw->xq_head, M_head);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
                        static const bool head_mma_on = env::env_flag_default("STRATA_POLY_DF2_HEAD_MMA", true);
                        if (!(head_mma_on && wide_mmvq::enabled() &&
                              wide_mmvq::run((int) impl_->head_type, impl_->head_w, bw->xq_head, bw->logits, N,
                                             (int) impl_->n_dvocab, M_head, st)))
#endif
                        {
#if defined(STRATA_POLY_HIP_F16_WMMA)
                            if (impl_->head_type == 14u &&
                                hip_q6k_head_mul(impl_->head_w, bw->xq_head, bw->logits, N, (int) impl_->n_dvocab,
                                                 M_head, st)) {
                                // gfx1151 1-pass Q6_K LM head for multi-slot DFlash2
                            } else
#endif
                            {
                                const size_t xq_col_bytes = (size_t) (N / 32) * 36u;
                                for (int c0 = 0; c0 < M_head; c0 += 8) {
                                    const int nc = std::min(8, M_head - c0);
                                    kernels::native_mmvq((int) impl_->head_type, impl_->head_w,
                                                         static_cast<const uint8_t*>(bw->xq_head) +
                                                             (size_t) c0 * xq_col_bytes,
                                                         bw->logits + (size_t) c0 * impl_->n_dvocab, N,
                                                         (int) impl_->n_dvocab, nc, st);
                                }
                            }
                        }
                    }
                    if (!head_scaled && impl_->head_scale != 1.0f) {
                        axpy(bw->logits, impl_->head_scale, bw->logits, (int) (M_head * impl_->n_dvocab), false, st);
                    }
                }
                float* cval = reinterpret_cast<float*>(bw->topscratch);
                int32_t* cidx = reinterpret_cast<int32_t*>(bw->topscratch + (size_t) M_head * kTopBlocks * kTopK);
                poly_launch_pdl(topk_part_kernel, dim3((unsigned) M_head, (unsigned) kTopBlocks), dim3(256), 0, st,
                                bw->logits, (int) impl_->n_dvocab, cval, cidx);
                poly_launch_pdl(topk_merge_kernel, dim3((unsigned) M_head), dim3(256), 0, st, cval, cidx, impl_->dvocab,
                                kTopBlocks, bw->topval, bw->toptok);
            }
            {
                const Impl::MatSlot* m[1] = {&impl_->sel_proj_w};
                float* y[1] = {bw->hsel};
                impl_->launch_gemm(m, y, 1, bw->fn_draft, bw->xqp, bw->xdp, M_head, st);
            }
            const int32_t* d_draw_meta = use_batch_lev ? (bw->d_meta + bw->off_draw_meta) : nullptr;
            int32_t* d_q_ids = use_batch_lev ? bw->d_q_ids : nullptr;
            float* d_q_p = use_batch_lev ? bw->d_q_p : nullptr;
            if (impl_->cb_q4) {
                poly_launch_pdl(select_batch_kernel<true>, dim3((unsigned) n_items), dim3(256), 0, st, bw->hsel,
                                bw->topval, bw->toptok, impl_->pred_cb, impl_->succ_cb, impl_->cfg.selector_rank, nd,
                                impl_->cfg.vocab_size, impl_->cfg.output_multiplier, impl_->cfg.logit_softcap,
                                bw->d_meta + bw->off_anchor_tok, bw->out_tok, bw->out_prob,
                                Impl::BatchSlotsWork::kOutStride, d_draw_meta, d_q_ids, d_q_p);
            } else {
                poly_launch_pdl(select_batch_kernel<false>, dim3((unsigned) n_items), dim3(256), 0, st, bw->hsel,
                                bw->topval, bw->toptok, impl_->pred_cb, impl_->succ_cb, impl_->cfg.selector_rank, nd,
                                impl_->cfg.vocab_size, impl_->cfg.output_multiplier, impl_->cfg.logit_softcap,
                                bw->d_meta + bw->off_anchor_tok, bw->out_tok, bw->out_prob,
                                Impl::BatchSlotsWork::kOutStride, d_draw_meta, d_q_ids, d_q_p);
            }
            check_kernel("draft_slots_block");
        } catch (const std::exception& e) {
            err = std::string("dflash2_poly: draft_slots block: ") + e.what();
            return false;
        }
        return true;
    };

    if (use_indirect_wide) {
        auto record_fused = [&](cudaStream_t st) -> bool {
            copy_i32_kernel<<<1, 256, 0, st>>>(bw->d_meta, bw->m_meta, bw->meta_words);
            if (ctx_exec > 0 && !record_batch_ctx(st, /*emit_meta_copy=*/false)) return false;
            return record_batch_block(st, /*emit_meta_copy=*/false);
        };
        const size_t desc_bytes = (size_t) impl_->cfg.num_layers * sizeof(Df2LayerDescPair);
        if (impl_->graphs_on) {
            cudaGraphExec_t exec = nullptr;
            for (size_t idx = 0; idx < bw->graphs.size(); ++idx) {
                const auto& ge = bw->graphs[idx];
                if (ge.indirect && ge.n_slots == n_items && ge.nd == nd && ge.total_ctx == ctx_exec &&
                    ge.batch_leviathan == use_batch_lev) {
                    exec = ge.exec;
                    if (idx + 1 < bw->graphs.size()) {
                        std::rotate(bw->graphs.begin() + (ptrdiff_t) idx, bw->graphs.begin() + (ptrdiff_t) idx + 1,
                                    bw->graphs.end());
                    }
                    ++batch_slot_graph_hits;
                    break;
                }
            }
            if (exec == nullptr) {
                const Clock::time_point tc = Clock::now();
                if (cudaStreamBeginCapture(impl_->cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    err = "dflash2_poly: draft_slots begin capture failed";
                    return false;
                }
                bool ok = false;
                {
                    Df2PdlScope pdl(impl_->pdl_on);
                    ok = record_fused(impl_->cs);
                }
                cudaGraph_t graph = nullptr;
                cudaError_t ce = cudaStreamEndCapture(impl_->cs, &graph);
                if (!ok) {
                    if (graph) cudaGraphDestroy(graph);
                    return false;
                }
                if (ce == cudaSuccess) ce = cudaGraphInstantiate(&exec, graph, 0);
                if (graph) cudaGraphDestroy(graph);
                if (ce != cudaSuccess) {
                    err = std::string("dflash2_poly: draft_slots capture: ") + cudaGetErrorString(ce);
                    return false;
                }
                if (cudaGraphUpload(exec, impl_->cs) != cudaSuccess || cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
                    (void) cudaGetLastError();
                }
                constexpr size_t kWideGraphCap = 64u;
                if (bw->graphs.size() >= kWideGraphCap) {
                    if (bw->graphs.front().exec) cudaGraphExecDestroy(bw->graphs.front().exec);
                    bw->graphs.erase(bw->graphs.begin());
                }
                Impl::BatchSlotsWork::GraphEntry ge{};
                ge.n_slots = n_items;
                ge.nd = nd;
                ge.total_ctx = ctx_exec;
                ge.indirect = true;
                ge.batch_leviathan = use_batch_lev;
                ge.exec = exec;
                bw->graphs.push_back(ge);
                ++batch_slot_graph_captures;
                ms_capture += ms_since(tc);
            }
            if (cudaMemcpyAsync(bw->d_descs, bw->h_descs, desc_bytes, cudaMemcpyHostToDevice, impl_->cs) !=
                cudaSuccess) {
                err = std::string("dflash2_poly: draft_slots desc upload: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (cudaGraphLaunch(exec, impl_->cs) != cudaSuccess) {
                err = std::string("dflash2_poly: draft_slots graph launch: ") + cudaGetErrorString(cudaGetLastError());
                (void) cudaStreamSynchronize(impl_->cs);
                return false;
            }
        } else {
            if (cudaMemcpyAsync(bw->d_descs, bw->h_descs, desc_bytes, cudaMemcpyHostToDevice, impl_->cs) !=
                cudaSuccess) {
                err = std::string("dflash2_poly: draft_slots desc upload: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (!record_fused(impl_->cs)) {
                (void) cudaStreamSynchronize(impl_->cs);
                return false;
            }
        }
    } else {
        if (ctx_exec > 0 && !record_batch_ctx(impl_->cs, /*emit_meta_copy=*/true)) return false;

        if (impl_->graphs_on) {
            cudaGraphExec_t exec = nullptr;
            for (const auto& ge : bw->graphs) {
                if (!ge.indirect && ge.n_slots == n_items && ge.nd == nd &&
                    ge.batch_leviathan == use_batch_lev) {
                    bool same = true;
                    for (int i = 0; i < n_items; ++i) {
                        if (ge.slots[i] != items[i].slot) {
                            same = false;
                            break;
                        }
                    }
                    if (same) {
                        exec = ge.exec;
                        ++batch_slot_graph_hits;
                        break;
                    }
                }
            }
            if (exec == nullptr) {
                if (ctx_exec > 0 && cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
                    err = std::string("dflash2_poly: draft_slots pre-capture sync: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                const Clock::time_point tc = Clock::now();
                if (cudaStreamBeginCapture(impl_->cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    err = "dflash2_poly: draft_slots begin capture failed";
                    return false;
                }
                bool ok = false;
                {
                    Df2PdlScope pdl(impl_->pdl_on);
                    ok = record_batch_block(impl_->cs, /*emit_meta_copy=*/true);
                }
                cudaGraph_t graph = nullptr;
                cudaError_t ce = cudaStreamEndCapture(impl_->cs, &graph);
                if (!ok) {
                    if (graph) cudaGraphDestroy(graph);
                    return false;
                }
                if (ce == cudaSuccess) ce = cudaGraphInstantiate(&exec, graph, 0);
                if (graph) cudaGraphDestroy(graph);
                if (ce != cudaSuccess) {
                    err = std::string("dflash2_poly: draft_slots capture: ") + cudaGetErrorString(ce);
                    return false;
                }
                if (cudaGraphUpload(exec, impl_->cs) != cudaSuccess || cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
                    (void) cudaGetLastError();
                }
                if (bw->graphs.size() >= 16) {
                    if (bw->graphs.front().exec) cudaGraphExecDestroy(bw->graphs.front().exec);
                    bw->graphs.erase(bw->graphs.begin());
                }
                Impl::BatchSlotsWork::GraphEntry ge{};
                ge.n_slots = n_items;
                ge.nd = nd;
                ge.total_ctx = -1;
                ge.indirect = false;
                ge.batch_leviathan = use_batch_lev;
                for (int i = 0; i < n_items; ++i) ge.slots[i] = items[i].slot;
                ge.exec = exec;
                bw->graphs.push_back(ge);
                ++batch_slot_graph_captures;
                ms_capture += ms_since(tc);
            }
            if (cudaGraphLaunch(exec, impl_->cs) != cudaSuccess) {
                err = std::string("dflash2_poly: draft_slots graph launch: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        } else {
            if (!record_batch_block(impl_->cs, /*emit_meta_copy=*/true)) return false;
        }
    }

    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: draft_slots sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }

    const float* hp = reinterpret_cast<const float*>(bw->h_out + (size_t) bw->cap_slots * Impl::BatchSlotsWork::kOutStride);
    const int k_max = B - 1;
    for (int i = 0; i < n_items; ++i) {
        for (int j = 0; j < k_max; ++j) {
            const bool made = j < nd;
            items[i].out_drafts[j] = made ? bw->h_out[i * Impl::BatchSlotsWork::kOutStride + j] : 0;
            if (items[i].out_probs) {
                items[i].out_probs[j] = made ? hp[i * Impl::BatchSlotsWork::kOutStride + j] : 0.0f;
            }
        }
    }
    if (use_batch_lev) {
        const size_t src_req_stride = size_t(nd) * size_t(kTopK);
        const size_t dst_req_stride = size_t(bctx_stride_d) * size_t(kTopK);
        const int n_copy = std::min(nd, bctx_stride_d);
        const size_t copy_elems = size_t(n_copy) * size_t(kTopK);
        for (int i = 0; i < n_items; ++i) {
            const int dst_req = bctx.chunk_off + i;
            if (std::isfinite(bctx.draw_temp[dst_req]) && bctx.draw_temp[dst_req] > 0.0f) {
                const int32_t* sq_ids = bw->h_q_ids + size_t(i) * src_req_stride;
                const float* sq_p = bw->h_q_p + size_t(i) * src_req_stride;
                int32_t* dq_ids = bctx.q_ids + size_t(dst_req) * dst_req_stride;
                float* dq_p = bctx.q_p + size_t(dst_req) * dst_req_stride;
                std::memcpy(dq_ids, sq_ids, copy_elems * sizeof(int32_t));
                std::memcpy(dq_p, sq_p, copy_elems * sizeof(float));
                if (n_copy < bctx_stride_d) {
                    const size_t tail = size_t(bctx_stride_d - n_copy) * size_t(kTopK);
                    std::memset(dq_ids + copy_elems, 0, tail * sizeof(int32_t));
                    std::memset(dq_p + copy_elems, 0, tail * sizeof(float));
                }
            }
        }
        bctx.stride_d = bctx_stride_d;
        bctx.top_k = kTopK;
        bctx.valid = true;
        if (bctx.capture_unary) {
            bctx.unary_valid = false;
            bctx.unary_failed = true;
        }
        lev_committed = true;
    }
    ms_batch_slots += ms_since(t0);
    ++batch_slot_rounds;
    ++batch_calls;
    return true;
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
namespace cuda_df2_test {

bool dispatch_attn_tc_single(bool kv_bf16, const float* q, const void* kring, const void* vring,
                             const float* kblk, const float* vblk, const int32_t* anchor_pos,
                             const int64_t* tag, const int32_t* epoch_ptr, int ring_slots, int window,
                             int n_heads, int n_kv, int n_blk, int is_causal, float* part,
                             float* ao_out, void* stream, std::string& err) {
    if (n_kv <= 0 || n_heads <= 0 || (n_heads % n_kv) != 0 || (n_heads % 4) != 0 || n_blk < 1 ||
        n_blk > DFlash2Drafter::kMaxBlockRows) {
        err = "dispatch_attn_tc_single: invalid shape";
        return false;
    }
    const int gqa = n_heads / n_kv;
    const int q_tiles = (gqa + 3) / 4;
    const int n_tiles = n_kv * q_tiles;
    const int gz = (n_blk > 8) ? 2 : 1;
    const int pq = (n_blk > 8) ? 64 : 32;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (kv_bf16) {
        attn_part_tc_kernel<true><<<dim3((unsigned) n_tiles, (unsigned) kMaxAttnChunks, (unsigned) gz), 128, 0, st>>>(
            q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, n_heads, n_kv, q_tiles, n_blk, is_causal,
            part, tag, epoch_ptr);
    } else {
        attn_part_tc_kernel<false><<<dim3((unsigned) n_tiles, (unsigned) kMaxAttnChunks, (unsigned) gz), 128, 0, st>>>(
            q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, n_heads, n_kv, q_tiles, n_blk, is_causal,
            part, tag, epoch_ptr);
    }
    attn_merge_kernel<<<dim3((unsigned) (n_tiles * pq)), kHd, 0, st>>>(
        part, anchor_pos, window, n_heads, n_kv, q_tiles, n_blk, ao_out, nullptr, nullptr, kAttnChunk, kMaxAttnChunks);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dispatch_attn_tc_single: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool dispatch_attn_tc_batch(bool kv_bf16, const float* q_all, const void* const* kring_host,
                            const void* const* vring_host, const int64_t* const* tag_host,
                            const float* kblk_all, const float* vblk_all, const int32_t* anchor_pos_all,
                            const int32_t* epoch_all, int n_items, int ring_slots, int window,
                            int n_heads, int n_kv, int n_blk, int is_causal, int sm_count,
                            float* part_all, size_t part_floats, float* ao_all, void* stream, std::string& err) {
    if (n_items < 1 || n_items > DFlash2Drafter::kMaxBatchReqs || n_kv <= 0 || n_heads <= 0 ||
        (n_heads % n_kv) != 0 || (n_heads % 4) != 0 || n_blk < 1 || n_blk > DFlash2Drafter::kMaxBlockRows) {
        err = "dispatch_attn_tc_batch: invalid shape";
        return false;
    }
    const int gqa = n_heads / n_kv;
    const int q_tiles = (gqa + 3) / 4;
    const int n_tiles = n_kv * q_tiles;
    const int gz = (n_blk > 8) ? 2 : 1;
    const int pq = (n_blk > 8) ? 64 : 32;
    const int max_prev = (window > 0) ? std::min(window, ring_slots) : ring_slots;
    const int max_keys = max_prev + n_blk;
    int chunk_tokens = kAttnChunk;
    const int n_chunks = compute_cuda_batch_attn_chunks(n_items, n_tiles, max_keys, sm_count, chunk_tokens, gz);
    const size_t part_stride = (size_t) n_chunks * (size_t) n_tiles * (size_t) pq * 130u;
    if ((size_t) n_items * part_stride > part_floats) {
        err = "dispatch_attn_tc_batch: part_all buffer too small";
        return false;
    }
    Df2AttnSlotsDescDev h_desc{};
    for (int i = 0; i < n_items; ++i) {
        h_desc.kring[i] = kring_host[i];
        h_desc.vring[i] = vring_host[i];
        h_desc.tag[i] = tag_host ? tag_host[i] : nullptr;
    }
    Df2AttnSlotsDescDev* d_desc = nullptr;
    if (cudaMalloc((void**) &d_desc, sizeof(Df2AttnSlotsDescDev)) != cudaSuccess) {
        err = std::string("dispatch_attn_tc_batch malloc: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    cudaError_t ce = cudaMemcpyAsync(d_desc, &h_desc, sizeof(Df2AttnSlotsDescDev), cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) {
        if (kv_bf16) {
            attn_part_tc_batch_kernel<true><<<dim3((unsigned) n_tiles, (unsigned) n_chunks,
                                                   (unsigned) (n_items * gz)),
                                              128, 0, st>>>(
                q_all, d_desc, kblk_all, vblk_all, anchor_pos_all, ring_slots, window, n_heads, n_kv, q_tiles, n_blk,
                is_causal, chunk_tokens, part_all, part_stride, epoch_all);
        } else {
            attn_part_tc_batch_kernel<false><<<dim3((unsigned) n_tiles, (unsigned) n_chunks,
                                                    (unsigned) (n_items * gz)),
                                               128, 0, st>>>(
                q_all, d_desc, kblk_all, vblk_all, anchor_pos_all, ring_slots, window, n_heads, n_kv, q_tiles, n_blk,
                is_causal, chunk_tokens, part_all, part_stride, epoch_all);
        }
        attn_merge_batch_kernel<0><<<dim3((unsigned) (n_tiles * pq), 1u, (unsigned) n_items), kHd, 0, st>>>(
            part_all, part_stride, anchor_pos_all, window, n_heads, n_kv, q_tiles, n_blk, chunk_tokens, n_chunks,
            ao_all, nullptr, nullptr);
        ce = cudaStreamSynchronize(st);
    }
    cudaFree(d_desc);
    if (ce != cudaSuccess) {
        err = std::string("dispatch_attn_tc_batch: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool dispatch_kv_ring_slots(bool kv_bf16, bool indirect, const float* kin, const float* vin, const float* gk,
                            const int32_t* pos, const float* table, void* const* kring_host,
                            void* const* vring_host, int64_t* const* tag_host, const uint8_t* row_slot,
                            const int32_t* epochs, int n_items, int total_ctx, int ring_slots, int heads,
                            float eps, void* stream, std::string& err) {
    if (n_items < 1 || total_ctx < 1 || heads < 1) {
        err = "dispatch_kv_ring_slots: invalid shape";
        return false;
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (indirect) {
        if (n_items > DFlash2Drafter::kMaxBatchReqs) {
            err = "dispatch_kv_ring_slots: n_items > kMaxBatchReqs";
            return false;
        }
        Df2KvSlotsDescDev h_desc{};
        for (int i = 0; i < n_items; ++i) {
            if (kv_bf16) {
                h_desc.kring_b[i] = static_cast<uint16_t*>(kring_host[i]);
                h_desc.vring_b[i] = static_cast<uint16_t*>(vring_host[i]);
            } else {
                h_desc.kring[i] = static_cast<float*>(kring_host[i]);
                h_desc.vring[i] = static_cast<float*>(vring_host[i]);
            }
            h_desc.tag[i] = tag_host ? tag_host[i] : nullptr;
        }
        Df2KvSlotsDescDev* d_desc = nullptr;
        if (cudaMalloc((void**) &d_desc, sizeof(Df2KvSlotsDescDev)) != cudaSuccess) {
            err = std::string("dispatch_kv_ring_slots malloc: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        cudaError_t ce = cudaMemcpyAsync(d_desc, &h_desc, sizeof(Df2KvSlotsDescDev), cudaMemcpyHostToDevice, st);
        if (ce == cudaSuccess) {
            if (kv_bf16) {
                kv_ring_slots_indirect_kernel<true><<<dim3((unsigned) total_ctx, (unsigned) heads), kHd, 0, st>>>(
                    kin, vin, gk, pos, table, d_desc, row_slot, ring_slots, heads, eps, epochs);
            } else {
                kv_ring_slots_indirect_kernel<false><<<dim3((unsigned) total_ctx, (unsigned) heads), kHd, 0, st>>>(
                    kin, vin, gk, pos, table, d_desc, row_slot, ring_slots, heads, eps, epochs);
            }
            ce = cudaStreamSynchronize(st);
        }
        cudaFree(d_desc);
        if (ce != cudaSuccess) {
            err = std::string("dispatch_kv_ring_slots indirect: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
    if (n_items > kLegacyBatchSlots) {
        err = "dispatch_kv_ring_slots: legacy n_items > 8";
        return false;
    }
    Df2KvSlotsDesc desc{};
    for (int i = 0; i < n_items; ++i) {
        if (kv_bf16) {
            desc.kring_b[i] = static_cast<uint16_t*>(kring_host[i]);
            desc.vring_b[i] = static_cast<uint16_t*>(vring_host[i]);
        } else {
            desc.kring[i] = static_cast<float*>(kring_host[i]);
            desc.vring[i] = static_cast<float*>(vring_host[i]);
        }
        desc.tag[i] = tag_host ? tag_host[i] : nullptr;
    }
    if (kv_bf16) {
        kv_ring_slots_kernel<true><<<dim3((unsigned) total_ctx, (unsigned) heads), kHd, 0, st>>>(
            kin, vin, gk, pos, table, desc, row_slot, ring_slots, heads, eps, epochs);
    } else {
        kv_ring_slots_kernel<false><<<dim3((unsigned) total_ctx, (unsigned) heads), kHd, 0, st>>>(
            kin, vin, gk, pos, table, desc, row_slot, ring_slots, heads, eps, epochs);
    }
    const cudaError_t ce = cudaStreamSynchronize(st);
    if (ce != cudaSuccess) {
        err = std::string("dispatch_kv_ring_slots legacy: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool dispatch_gemm_batch_tc(bool is_q4, int n_segs, const void* const* q_ptrs, const void* const* d_ptrs,
                            float* const* y_ptrs, const int* n_outs, const int8_t* xq, const float* xd,
                            int n_in, int ncols, void* stream, const char*& kernel_tag_out, std::string& err) {
    if (n_segs < 1 || n_segs > 3 || n_in <= 0 || (n_in & 511) != 0 || ncols <= 8) {
        err = "dispatch_gemm_batch_tc: bad dimensions";
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !cuda_sm80_or_newer(dev)) {
        err = "dispatch_gemm_batch_tc: requires sm_80+";
        return false;
    }
    Df2Segs segs{};
    df2_batch_tc_detail::Df2BatchTcSegs btc_segs{};
    segs.n = n_segs;
    btc_segs.n = n_segs;
    int total_rows = 0;
    for (int i = 0; i < n_segs; ++i) {
        if (!q_ptrs[i] || !d_ptrs[i] || !y_ptrs[i] || n_outs[i] <= 0 || (n_outs[i] & 15) != 0) {
            err = "dispatch_gemm_batch_tc: bad segment";
            return false;
        }
        segs.s[i] = Df2Seg{q_ptrs[i], static_cast<const __half*>(d_ptrs[i]), y_ptrs[i], n_outs[i], total_rows};
        btc_segs.s[i] = df2_batch_tc_detail::Df2BatchTcSeg{q_ptrs[i], d_ptrs[i], y_ptrs[i], n_outs[i], total_rows};
        total_rows += n_outs[i];
    }
    segs.total_rows = total_rows;
    btc_segs.total_rows = total_rows;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const char* btc_tag = nullptr;
    if (df2_batch_tc_detail::launch_df2_gemm_batch_tc(is_q4, true, btc_segs, xq, xd, n_in, ncols, stream, btc_tag)) {
        kernel_tag_out = btc_tag;
    } else {
        const dim3 grid((unsigned) (total_rows / 16), (unsigned) ((ncols + 63) / 64));
        if (is_q4) {
            gemm_batch_tc_kernel<true><<<grid, 128, 0, st>>>(segs, xq, xd, n_in, ncols);
            kernel_tag_out = "gemm4_batch_tc_legacy";
        } else {
            gemm_batch_tc_kernel<false><<<grid, 128, 0, st>>>(segs, xq, xd, n_in, ncols);
            kernel_tag_out = "gemm8_batch_tc_legacy";
        }
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dispatch_gemm_batch_tc: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

}  // namespace cuda_df2_test
#endif

#if defined(STRATA_DF2_HAS_CUBLAS)
bool df2_ctx_cublas_enabled() noexcept {
    return df2_ctx_cublas_enabled_impl();
}

void set_df2_ctx_cublas_for_test(int mode) noexcept {
    g_df2_ctx_cublas_override.store(mode, std::memory_order_relaxed);
}
#endif

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
namespace df2_q4_sm120 {
bool maybe_launch_for_test(bool hw_ok, bool autotune_on, bool gemm_tc_on, bool sm80, bool is_q4, bool on_main_stream,
                           const Df2Q4Segs& segs, const int8_t* xq, const float* xd,
                           float* part, size_t part_elems, int n_in, int ncols, void* stream) {
    return maybe_launch(hw_ok, autotune_on, gemm_tc_on, sm80, is_q4, on_main_stream, segs, xq, xd, part, part_elems,
                        n_in, ncols, static_cast<cudaStream_t>(stream));
}
}  // namespace df2_q4_sm120
namespace df2_sm120_ng {
bool attn_for_test(bool hw_ok, bool autotune_on, bool is_nv4, bool attn_tc, bool kv_bf16, bool on_main_stream,
                   const float* q, const void* kring, const void* vring, const float* kblk, const float* vblk,
                   const int32_t* pos_dev, int ring_slots, int window, int n_heads, int n_kv, int q_tiles, int n_blk,
                   int is_causal, float* part_buf, size_t part_floats, const int64_t* tag, const int32_t* epoch_ptr,
                   const uint16_t* spec_k, const uint16_t* spec_v, int n_spec,
                   float* ao_out, int8_t* xq, float* xd, void* stream) {
    return maybe_launch_attn(hw_ok, autotune_on, is_nv4, attn_tc, kv_bf16, on_main_stream, q, kring, vring, kblk, vblk,
                             pos_dev, ring_slots, window, n_heads, n_kv, q_tiles, n_blk, is_causal, part_buf,
                             part_floats, tag, epoch_ptr, spec_k, spec_v, n_spec, ao_out, xq, xd,
                             static_cast<cudaStream_t>(stream));
}
bool topk_for_test(bool hw_ok, bool autotune_on, bool is_nv4, bool on_main_stream,
                   const float* logits, int ndraft, int n, int n_blocks,
                   float* cval, int32_t* cidx, const int32_t* idx_map,
                   float* topval, int32_t* toptok, void* stream) {
    return maybe_launch_topk(hw_ok, autotune_on, is_nv4, on_main_stream, logits, ndraft, n, n_blocks, cval, cidx,
                             idx_map, topval, toptok, static_cast<cudaStream_t>(stream));
}
bool conv_rms_for_test(bool hw_ok, bool autotune_on, bool is_nv4, bool on_main_stream,
                       int B, const float* x, const float* dyn, int dyn_stride,
                       const float* base, float* h, const float* gamma, float* xn,
                       int H, int group, float eps, int8_t* xq, float* xd, int block_len, void* stream) {
    return maybe_launch_conv_rms_quant(hw_ok, autotune_on, is_nv4, on_main_stream, B, x, dyn, dyn_stride, base, h,
                                       gamma, xn, H, group, eps, xq, xd, block_len,
                                       static_cast<cudaStream_t>(stream));
}
bool norm_rope_fused_for_test(bool hw_ok, bool autotune_on, bool is_nv4, bool on_main_stream,
                              bool save_spec_kv, bool attn_tc, int B,
                              const float* q, const float* k, const float* v_in,
                              const float* gq, const float* gk, const float* table,
                              float* qo, float* ko, uint16_t* sk, uint16_t* sv,
                              int q_heads, int k_heads, float eps, void* stream) {
    return maybe_launch_norm_rope_save_spec(hw_ok, autotune_on, is_nv4, on_main_stream, save_spec_kv, attn_tc, B, q, k,
                                            v_in, gq, gk, table, qo, ko, sk, sv, q_heads, k_heads, eps,
                                            static_cast<cudaStream_t>(stream));
}
void attn_base_for_test(const float* q, const void* kring, const void* vring, const float* kblk, const float* vblk,
                        const int32_t* pos_dev, int ring_slots, int window, int n_heads, int n_kv, int q_tiles,
                        int n_blk, int is_causal, float* part_buf, const int64_t* tag, const int32_t* epoch_ptr,
                        const uint16_t* spec_k, const uint16_t* spec_v, int n_spec,
                        float* ao_out, int8_t* xq, float* xd, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int n_tiles = n_kv * q_tiles;
    const int max_keys = (window > 0 ? window : ring_slots) + n_blk;
    const int attn_n_chunks = std::min(kMaxAttnChunks, std::max(1, (max_keys + 127) / 128));
    attn_part_tc_kernel<true><<<dim3((unsigned) n_tiles, (unsigned) attn_n_chunks, 1u), 128, 0, st>>>(
        q, kring, vring, kblk, vblk, pos_dev, ring_slots, window, n_heads, n_kv, q_tiles, n_blk, is_causal,
        part_buf, tag, epoch_ptr, spec_k, spec_v, n_spec, 128);
    attn_merge_kernel<<<dim3((unsigned) (n_tiles * 32)), kHd, 0, st>>>(
        part_buf, pos_dev, window, n_heads, n_kv, q_tiles, n_blk, ao_out, xq, xd, 128, attn_n_chunks);
}
void topk_base_for_test(const float* logits, int ndraft, int n, int n_blocks,
                        float* cval, int32_t* cidx, const int32_t* idx_map,
                        float* topval, int32_t* toptok, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    topk_part_kernel<<<dim3((unsigned) ndraft, (unsigned) n_blocks), 256, 0, st>>>(logits, n, cval, cidx);
    topk_merge_kernel<<<dim3((unsigned) ndraft), 256, 0, st>>>(cval, cidx, idx_map, n_blocks, topval, toptok);
}
void conv_rms_base_for_test(int B, const float* x, const float* dyn, int dyn_stride,
                            const float* base, float* h, const float* gamma, float* xn,
                            int H, int group, float eps, int8_t* xq, float* xd, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    conv_rms_quant_kernel<<<dim3((unsigned) B), 1024, 0, st>>>(x, dyn, dyn_stride, base, h, gamma, xn, H, group, eps,
                                                               xq, xd, 0);
}
void norm_rope_base_for_test(int B, const float* q, const float* k, const float* v_in,
                             const float* gq, const float* gk, const float* table,
                             float* qo, float* ko, uint16_t* sk, uint16_t* sv,
                             int q_heads, int k_heads, float eps, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    norm_rope_qk_kernel<<<dim3((unsigned) B, (unsigned) (q_heads + k_heads)), kHd, 0, st>>>(
        q, k, gq, gk, table, qo, ko, q_heads, k_heads, eps);
    if (B > 1 && sk != nullptr && sv != nullptr) {
        const int cnt = (B - 1) * k_heads * kHd;
        save_spec_kv_bf16_kernel<<<dim3((unsigned) ((cnt + 255) / 256)), 256, 0, st>>>(ko, v_in, sk, sv, cnt);
    }
}
}  // namespace df2_sm120_ng
#endif

}  // namespace strata::poly
