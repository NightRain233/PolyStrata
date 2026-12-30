// src/poly/muse_prefill_fuse.cu - Standalone fused SM121 GB10 UMA L2-hot N-paired FFN
// and non-GEMM prefill kernels for native ModelOpt NVFP4 Muse-Glimmer-1.5-30B.
//
// All kernels compile with 0 B stack frame (STACK:0 LOCAL:0) and preserve FP32 residual r_.
// Compiles cleanly as no-op stubs on HIP and CUDA < 12.8.
#include "muse_prefill_fuse.hpp"

#ifndef STRATA_MUSE_NVFP4_DENSE_ENABLED
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && defined(STRATA_CUBLASLT_MXFP8)

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
    defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR >= 13 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 8))
#  if defined(__has_include)
#    if __has_include(<cuda_fp4.h>)
#      define STRATA_MUSE_NVFP4_DENSE_ENABLED 1
#    endif
#  else
#    define STRATA_MUSE_NVFP4_DENSE_ENABLED 1
#  endif
#endif

#if defined(STRATA_MUSE_NVFP4_DENSE_ENABLED) && STRATA_MUSE_NVFP4_DENSE_ENABLED
#  include <cuda_fp4.h>
#endif

#endif  // !HIP && STRATA_CUBLASLT_MXFP8
#endif  // !STRATA_MUSE_NVFP4_DENSE_ENABLED

#ifndef STRATA_MUSE_NVFP4_DENSE_ENABLED
#  define STRATA_MUSE_NVFP4_DENSE_ENABLED 0
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::poly::muse_prefill_fuse {

#if !STRATA_MUSE_NVFP4_DENSE_ENABLED

void swiglu_pair_bf16_slice_to_nvfp4(const void*, uint8_t*, uint8_t*, int, int, int, int, int, int, int, float,
                                     void*) {}
void swiglu_paired_m1_f32(const float*, float*, int, int, void*) {}
void swiglu_paired_bf16_to_nvfp4(const void*, uint8_t*, uint8_t*, int, int, int, int, int, int, float, const float*,
                                 void*) {}
void swiglu_paired_bf16_amax_reduce_u32(const void*, int, int, int, uint32_t*, void*) {}
void muse_post_add_pre_norm_to_nvfp4_static(const void*, bool, const float*, float, float*, const float*, float,
                                            uint8_t*, uint8_t*, int, int, int, int, int, float, void*) {}
void muse_post_add_pre_norm_amax_bf16(const void*, bool, const float*, float, float*, const float*, float, void*,
                                      uint32_t*, int, int, void*) {}
void muse_pre_norm_amax_bf16(const float*, const float*, float, void*, uint32_t*, int, int, void*) {}
void muse_post_norm_add_r_bf16(const void*, const float*, float, float*, int, int, void*) {}
void quant_bf16_to_nvfp4_swizzled(const void*, uint8_t*, uint8_t*, int, int, int, int, int, float, const float*,
                                  void*) {}
void amax_bf16_reduce_u32(const void*, size_t, uint32_t*, void*) {}
void muse_qk_norm_rope_v_extract_bf16_strided(const void*, int, const float*, const float*, float*, float*, float*, int,
                                              int, int, int, float, const float*, long long, int, float, void*) {}
void muse_mul_sigmoid_bf16_gate_to_bf16_amax(const float*, const void*, int, int, void*, uint32_t*, int, int, void*) {}

#else  // STRATA_MUSE_NVFP4_DENSE_ENABLED

namespace {

inline cudaStream_t as_stream(void* s) noexcept { return static_cast<cudaStream_t>(s); }

inline void ck_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("muse_prefill_fuse: ") + what + ": " + cudaGetErrorString(e));
    }
}

struct RopeInvFreq64 {
    float f[64];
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

__device__ __host__ __forceinline__ size_t sf_swizzle_128x4(int r, int k_blk, int k_sc_pad16) noexcept {
    const size_t tile_r = static_cast<size_t>(r) >> 7;
    const size_t tile_k = static_cast<size_t>(k_blk) >> 2;
    const size_t r_mod = static_cast<size_t>(r) & 31u;
    const size_t r_grp = (static_cast<size_t>(r) >> 5) & 3u;
    const size_t k_in = static_cast<size_t>(k_blk) & 3u;
    const size_t tiles_per_row = static_cast<size_t>(k_sc_pad16) >> 2;
    return (tile_r * tiles_per_row + tile_k) * 512u + r_mod * 16u + r_grp * 4u + k_in;
}

__device__ __forceinline__ uint8_t dev_encode_ue4m3(float x, float& decoded) {
    if (!(x > 0.0f)) {
        decoded = 0.0f;
        return 0u;
    }
    const __nv_fp8_e4m3 fp8(fminf(x, 448.0f));
    decoded = static_cast<float>(fp8);
    return fp8.__x;
}

#if !defined(__CUDA_ARCH_FEAT_SM120_ALL) && !defined(__CUDA_ARCH_FEAT_SM121_ALL)
__device__ __forceinline__ uint32_t cvt_f32_to_e2m1_fast(float v) {
    const float f = fabsf(v);
    const uint32_t s = (__float_as_uint(v) >> 28) & 8u;
    const uint32_t m =
        static_cast<uint32_t>(f > 0.25f) +
        static_cast<uint32_t>(f >= 0.75f) +
        static_cast<uint32_t>(f > 1.25f) +
        static_cast<uint32_t>(f >= 1.75f) +
        static_cast<uint32_t>(f > 2.5f) +
        static_cast<uint32_t>(f >= 3.5f) +
        static_cast<uint32_t>(f > 5.0f);
    return s | m;
}
#endif

__device__ __forceinline__ uint8_t dev_pack_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(lo, hi), __NV_E2M1, cudaRoundNearest));
#else
    return static_cast<uint8_t>(cvt_f32_to_e2m1_fast(lo) | (cvt_f32_to_e2m1_fast(hi) << 4));
#endif
}

__device__ __forceinline__ float dev_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ void dev_sincosf_nostack(float theta, float& s, float& c) {
    // Inline FP64 range reduction to [-pi, pi] + hardware __sincosf (MUFU.SIN/COS):
    // avoids libdevice's non-inlined Payne-Hanek slowpath (which forces STACK:32) while
    // preserving exact range reduction well past 1M context length.
    constexpr double kInv2Pi = 0.15915494309189533576888376337251436;
    constexpr double k2Pi = 6.28318530717958647692528676655900577;
    const double xd = static_cast<double>(theta);
    const double red = fma(-rint(xd * kInv2Pi), k2Pi, xd);
    __sincosf(static_cast<float>(red), &s, &c);
}

__device__ __forceinline__ float dev_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float dev_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float4 load_bf16x4_to_f32(const __nv_bfloat16* p) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
    __nv_bfloat162 b0, b1;
    std::memcpy(&b0, &raw.x, 4);
    std::memcpy(&b1, &raw.y, 4);
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float store_f32x4_to_bf16_and_amax(float4 v, __nv_bfloat16* dst) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 packed;
    std::memcpy(&packed.x, &b0, 4);
    std::memcpy(&packed.y, &b1, 4);
    *reinterpret_cast<uint2*>(dst) = packed;
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    return fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
}

// ------------------------------------------------------------------ 1. Streaming Paired-Tile SwiGLU -> NVFP4 Slice

__global__ void __launch_bounds__(256)
swiglu_pair_bf16_slice_to_nvfp4_kernel(const __nv_bfloat16* __restrict__ d_gu_pair,
                                       uint8_t* __restrict__ dst_fp4,
                                       uint8_t* __restrict__ dst_sf,
                                       int rows,
                                       int rows_gemm,
                                       int rows_pad128,
                                       int groups64_total,
                                       int g64_base,
                                       int groups64_pair,
                                       int ns_cur,
                                       int k_sc_pad16,
                                       float static_gx) {
    const size_t total_g = static_cast<size_t>(rows_pad128) * static_cast<size_t>(groups64_pair);
    const size_t gid = static_cast<size_t>(blockIdx.x) * 16u + static_cast<size_t>(threadIdx.x >> 4);
    if (gid >= total_g) return;

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int sub = lane & 15;
    const int t4 = sub & 3;
    const int row = static_cast<int>(gid / static_cast<size_t>(groups64_pair));
    const int g64_loc = static_cast<int>(gid - static_cast<size_t>(row) * static_cast<size_t>(groups64_pair));
    const int g64_dst = g64_base + g64_loc;

    const size_t row_bytes_fp4 = static_cast<size_t>(groups64_total) * 32u;
    const size_t fp4_off = static_cast<size_t>(row) * row_bytes_fp4 +
                           static_cast<size_t>(g64_dst) * 32u + static_cast<size_t>(sub >> 1) * 4u;

    if (row >= rows) {
        if (row < rows_gemm && (t4 & 1) == 0) {
            *reinterpret_cast<uint32_t*>(dst_fp4 + fp4_off) = 0u;
        }
        if (sub == 0) {
            *reinterpret_cast<uint32_t*>(dst_sf + sf_swizzle_128x4(row, g64_dst * 4, k_sc_pad16)) = 0u;
        }
        return;
    }

    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(2 * ns_cur);
    const size_t col_off = static_cast<size_t>(g64_loc) * 64u + static_cast<size_t>(sub) * 4u;
    const float4 g = load_bf16x4_to_f32(d_gu_pair + row_off + col_off);
    const float4 u = load_bf16x4_to_f32(d_gu_pair + row_off + static_cast<size_t>(ns_cur) + col_off);

    const float v0 = dev_silu(g.x) * u.x;
    const float v1 = dev_silu(g.y) * u.y;
    const float v2 = dev_silu(g.z) * u.z;
    const float v3 = dev_silu(g.w) * u.w;

    const unsigned hmask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
    float amax16 = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax16 = fmaxf(amax16, __shfl_xor_sync(hmask, amax16, 2));
    amax16 = fmaxf(amax16, __shfl_xor_sync(hmask, amax16, 1));

    const float inv_6_gx = (static_gx > 0.0f) ? (1.0f / (6.0f * static_gx)) : 0.0f;
    float s_sub = 0.0f;
    const uint8_t s_code = dev_encode_ue4m3(amax16 * inv_6_gx, s_sub);
    const float denom = static_gx * s_sub;
    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    const uint32_t lo8 = dev_pack_e2m1x2(v0 * inv, v1 * inv);
    const uint32_t hi8 = dev_pack_e2m1x2(v2 * inv, v3 * inv);
    const uint32_t p16 = lo8 | (hi8 << 8);
    const uint32_t partner16 = __shfl_xor_sync(hmask, p16, 1);
    if ((t4 & 1) == 0) {
        *reinterpret_cast<uint32_t*>(dst_fp4 + fp4_off) = p16 | (partner16 << 16);
    }

    const int hbase = lane & 16;
    const uint32_t su = static_cast<uint32_t>(s_code);
    const uint32_t s0 = __shfl_sync(hmask, su, hbase + 0);
    const uint32_t s1 = __shfl_sync(hmask, su, hbase + 4);
    const uint32_t s2 = __shfl_sync(hmask, su, hbase + 8);
    const uint32_t s3 = __shfl_sync(hmask, su, hbase + 12);
    if (sub == 0) {
        *reinterpret_cast<uint32_t*>(dst_sf + sf_swizzle_128x4(row, g64_dst * 4, k_sc_pad16)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// ------------------------------------------------------------------ 2. Decode / Full-Width Paired SwiGLU Kernels

__global__ void __launch_bounds__(256)
swiglu_paired_m1_f32_kernel(const float* __restrict__ gate_up_paired,
                            float* __restrict__ dst_h,
                            int n_ff_f4,
                            int pair_n_f4) {
    const int i4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i4 >= n_ff_f4) return;
    const int p = i4 / pair_n_f4;
    const int loc4 = i4 - p * pair_n_f4;
    const int rem4 = n_ff_f4 - p * pair_n_f4;
    const int ns_p4 = (rem4 < pair_n_f4) ? rem4 : pair_n_f4;
    const size_t base4 = static_cast<size_t>(p) * static_cast<size_t>(2 * pair_n_f4);
    const float4* src4 = reinterpret_cast<const float4*>(gate_up_paired);
    const float4 g = __ldg(src4 + base4 + static_cast<size_t>(loc4));
    const float4 u = __ldg(src4 + base4 + static_cast<size_t>(ns_p4) + static_cast<size_t>(loc4));
    reinterpret_cast<float4*>(dst_h)[i4] =
        make_float4(dev_silu(g.x) * u.x, dev_silu(g.y) * u.y, dev_silu(g.z) * u.z, dev_silu(g.w) * u.w);
}

template <bool DevGx>
__global__ void __launch_bounds__(256)
swiglu_paired_bf16_to_nvfp4_kernel(const __nv_bfloat16* __restrict__ gate_up_paired,
                                   uint8_t* __restrict__ dst_fp4,
                                   uint8_t* __restrict__ dst_sf,
                                   int rows,
                                   int rows_gemm,
                                   int rows_pad128,
                                   int groups64_total,
                                   int groups64_pair,
                                   int n_ff,
                                   int pair_n,
                                   int k_sc_pad16,
                                   float static_gx,
                                   const float* __restrict__ d_gx_ptr) {
    const size_t total_g = static_cast<size_t>(rows_pad128) * static_cast<size_t>(groups64_total);
    const size_t gid = static_cast<size_t>(blockIdx.x) * 16u + static_cast<size_t>(threadIdx.x >> 4);
    if (gid >= total_g) return;

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int sub = lane & 15;
    const int t4 = sub & 3;
    const int row = static_cast<int>(gid / static_cast<size_t>(groups64_total));
    const int g64 = static_cast<int>(gid - static_cast<size_t>(row) * static_cast<size_t>(groups64_total));

    const size_t row_bytes_fp4 = static_cast<size_t>(groups64_total) * 32u;
    const size_t fp4_off = static_cast<size_t>(row) * row_bytes_fp4 +
                           static_cast<size_t>(g64) * 32u + static_cast<size_t>(sub >> 1) * 4u;

    if (row >= rows) {
        if (row < rows_gemm && (t4 & 1) == 0) {
            *reinterpret_cast<uint32_t*>(dst_fp4 + fp4_off) = 0u;
        }
        if (sub == 0) {
            *reinterpret_cast<uint32_t*>(dst_sf + sf_swizzle_128x4(row, g64 * 4, k_sc_pad16)) = 0u;
        }
        return;
    }

    const float g_x = DevGx ? __ldg(d_gx_ptr) : static_gx;
    const int p = g64 / groups64_pair;
    const int g64_loc = g64 - p * groups64_pair;
    const int rem = n_ff - p * pair_n;
    const int ns_p = (rem < pair_n) ? rem : pair_n;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(2 * n_ff);
    const size_t pair_off = static_cast<size_t>(p) * static_cast<size_t>(2 * pair_n);
    const size_t col_loc = static_cast<size_t>(g64_loc) * 64u + static_cast<size_t>(sub) * 4u;

    const float4 g = load_bf16x4_to_f32(gate_up_paired + row_off + pair_off + col_loc);
    const float4 u = load_bf16x4_to_f32(gate_up_paired + row_off + pair_off + static_cast<size_t>(ns_p) + col_loc);

    const float v0 = dev_silu(g.x) * u.x;
    const float v1 = dev_silu(g.y) * u.y;
    const float v2 = dev_silu(g.z) * u.z;
    const float v3 = dev_silu(g.w) * u.w;

    const unsigned hmask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
    float amax16 = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax16 = fmaxf(amax16, __shfl_xor_sync(hmask, amax16, 2));
    amax16 = fmaxf(amax16, __shfl_xor_sync(hmask, amax16, 1));

    const float inv_6_gx = (g_x > 0.0f) ? (1.0f / (6.0f * g_x)) : 0.0f;
    float s_sub = 0.0f;
    const uint8_t s_code = dev_encode_ue4m3(amax16 * inv_6_gx, s_sub);
    const float denom = g_x * s_sub;
    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    const uint32_t lo8 = dev_pack_e2m1x2(v0 * inv, v1 * inv);
    const uint32_t hi8 = dev_pack_e2m1x2(v2 * inv, v3 * inv);
    const uint32_t p16 = lo8 | (hi8 << 8);
    const uint32_t partner16 = __shfl_xor_sync(hmask, p16, 1);
    if ((t4 & 1) == 0) {
        *reinterpret_cast<uint32_t*>(dst_fp4 + fp4_off) = p16 | (partner16 << 16);
    }

    const int hbase = lane & 16;
    const uint32_t su = static_cast<uint32_t>(s_code);
    const uint32_t s0 = __shfl_sync(hmask, su, hbase + 0);
    const uint32_t s1 = __shfl_sync(hmask, su, hbase + 4);
    const uint32_t s2 = __shfl_sync(hmask, su, hbase + 8);
    const uint32_t s3 = __shfl_sync(hmask, su, hbase + 12);
    if (sub == 0) {
        *reinterpret_cast<uint32_t*>(dst_sf + sf_swizzle_128x4(row, g64 * 4, k_sc_pad16)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

__global__ void __launch_bounds__(256)
swiglu_paired_bf16_amax_reduce_u32_kernel(const __nv_bfloat16* __restrict__ gate_up_paired,
                                          int rows,
                                          int n_ff_f4,
                                          int pair_n_f4,
                                          uint32_t* __restrict__ d_amax_u32) {
    __shared__ float sm[8];
    const int tid = static_cast<int>(threadIdx.x);
    const size_t total_f4 = static_cast<size_t>(rows) * static_cast<size_t>(n_ff_f4);
    const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
    const size_t row_elems = static_cast<size_t>(n_ff_f4) * 8u;  // 2 * n_ff BF16 elements
    float mx = 0.0f;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(tid); idx < total_f4;
         idx += stride) {
        const size_t row = idx / static_cast<size_t>(n_ff_f4);
        const int col4 = static_cast<int>(idx - row * static_cast<size_t>(n_ff_f4));
        const int p = col4 / pair_n_f4;
        const int loc4 = col4 - p * pair_n_f4;
        const int rem4 = n_ff_f4 - p * pair_n_f4;
        const int ns_p4 = (rem4 < pair_n_f4) ? rem4 : pair_n_f4;
        const size_t base = row * row_elems + static_cast<size_t>(p) * static_cast<size_t>(pair_n_f4) * 8u;
        const float4 g = load_bf16x4_to_f32(gate_up_paired + base + static_cast<size_t>(loc4) * 4u);
        const float4 u =
            load_bf16x4_to_f32(gate_up_paired + base + static_cast<size_t>(ns_p4 + loc4) * 4u);
        const float v0 = fabsf(dev_silu(g.x) * u.x);
        const float v1 = fabsf(dev_silu(g.y) * u.y);
        const float v2 = fabsf(dev_silu(g.z) * u.z);
        const float v3 = fabsf(dev_silu(g.w) * u.w);
        const float a = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        if (isfinite(a)) mx = fmaxf(mx, a);
    }
    mx = dev_warp_max(mx);
    if ((tid & 31) == 0) sm[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float bmax = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) bmax = fmaxf(bmax, sm[w]);
        if (bmax > 0.0f) atomicMax(d_amax_u32, __float_as_uint(bmax));
    }
}

// ------------------------------------------------------------------ 3. Fused Norm + Residual + NVFP4 / BF16 Kernels

template <bool YIsBf16, int MAX_ITERS>
__global__ void __launch_bounds__(256)
muse_post_add_pre_norm_to_nvfp4_static_kernel(const void* __restrict__ y_in,
                                              const float* __restrict__ w_post,
                                              float post_eps,
                                              float* __restrict__ r,
                                              const float* __restrict__ w_pre,
                                              float pre_eps,
                                              uint8_t* __restrict__ dst_fp4,
                                              uint8_t* __restrict__ dst_sf,
                                              int n_embd,
                                              int rows,
                                              int rows_gemm,
                                              int k_sc_pad16,
                                              float static_gx) {
    __shared__ float sm_post[8];
    __shared__ float sm_pre[8];

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int t4 = sub & 3;
    const int groups64 = n_embd >> 6;
    const size_t row_bytes_fp4 = static_cast<size_t>(groups64) * 32u;

    if (row >= rows) {
        for (int g64 = tid >> 4; g64 < groups64; g64 += 16) {
            if (row < rows_gemm && (t4 & 1) == 0) {
                const size_t fp4_off = static_cast<size_t>(row) * row_bytes_fp4 +
                                       static_cast<size_t>(g64) * 32u + static_cast<size_t>(sub >> 1) * 4u;
                *reinterpret_cast<uint32_t*>(dst_fp4 + fp4_off) = 0u;
            }
            if (sub == 0) {
                *reinterpret_cast<uint32_t*>(dst_sf + sf_swizzle_128x4(row, g64 * 4, k_sc_pad16)) = 0u;
            }
        }
        return;
    }

    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_embd);

    // Pass 1: load y_in (BF16 or FP32) into registers and compute post-norm inverse RMS.
    float4 v[MAX_ITERS];
    float ss_post = 0.0f;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int col = it * 1024 + tid * 4;
        if (col < n_embd) {
            float4 yv;
            if constexpr (YIsBf16) {
                yv = load_bf16x4_to_f32(static_cast<const __nv_bfloat16*>(y_in) + row_off + col);
            } else {
                yv = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(y_in) + row_off + col));
            }
            v[it] = yv;
            ss_post = __fmaf_rn(yv.x, yv.x, __fmaf_rn(yv.y, yv.y, __fmaf_rn(yv.z, yv.z, __fmaf_rn(yv.w, yv.w, ss_post))));
        } else {
            v[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    ss_post = dev_warp_sum(ss_post);
    if (lane == 0) sm_post[warp] = ss_post;
    __syncthreads();
    float sum_post = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum_post = __fadd_rn(sum_post, sm_post[w]);
    const float inv_post =
        __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_post, static_cast<float>(n_embd)), post_eps)));

    // Pass 2: update FP32 residual r[] in-place and compute pre-norm inverse RMS.
    float ss_pre = 0.0f;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int col = it * 1024 + tid * 4;
        if (col < n_embd) {
            const float4 wp = __ldg(reinterpret_cast<const float4*>(w_post + col));
            const float4 rv = *reinterpret_cast<const float4*>(r + row_off + col);
            float4 rn;
            rn.x = __fadd_rn(rv.x, __fmul_rn(__fmul_rn(v[it].x, inv_post), wp.x));
            rn.y = __fadd_rn(rv.y, __fmul_rn(__fmul_rn(v[it].y, inv_post), wp.y));
            rn.z = __fadd_rn(rv.z, __fmul_rn(__fmul_rn(v[it].z, inv_post), wp.z));
            rn.w = __fadd_rn(rv.w, __fmul_rn(__fmul_rn(v[it].w, inv_post), wp.w));
            *reinterpret_cast<float4*>(r + row_off + col) = rn;
            v[it] = rn;
            ss_pre = __fmaf_rn(rn.x, rn.x, __fmaf_rn(rn.y, rn.y, __fmaf_rn(rn.z, rn.z, __fmaf_rn(rn.w, rn.w, ss_pre))));
        }
    }
    ss_pre = dev_warp_sum(ss_pre);
    if (lane == 0) sm_pre[warp] = ss_pre;
    __syncthreads();
    float sum_pre = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum_pre = __fadd_rn(sum_pre, sm_pre[w]);
    const float inv_pre =
        __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_pre, static_cast<float>(n_embd)), pre_eps)));

    // Pass 3: compute pre-norm in registers and quantize directly to NVFP4 + 128x4 swizzled scales (zero xn_ write).
    const unsigned hmask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
    const int hbase = lane & 16;
    const float inv_6_gx = (static_gx > 0.0f) ? (1.0f / (6.0f * static_gx)) : 0.0f;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int g64 = it * 16 + (tid >> 4);
        if (g64 < groups64) {
            const int col = g64 * 64 + sub * 4;
            const float4 wr = __ldg(reinterpret_cast<const float4*>(w_pre + col));
            const float x0 = __fmul_rn(__fmul_rn(v[it].x, inv_pre), wr.x);
            const float x1 = __fmul_rn(__fmul_rn(v[it].y, inv_pre), wr.y);
            const float x2 = __fmul_rn(__fmul_rn(v[it].z, inv_pre), wr.z);
            const float x3 = __fmul_rn(__fmul_rn(v[it].w, inv_pre), wr.w);

            float amax16 = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
            amax16 = fmaxf(amax16, __shfl_xor_sync(hmask, amax16, 2));
            amax16 = fmaxf(amax16, __shfl_xor_sync(hmask, amax16, 1));

            float s_sub = 0.0f;
            const uint8_t s_code = dev_encode_ue4m3(amax16 * inv_6_gx, s_sub);
            const float denom = static_gx * s_sub;
            const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

            const uint32_t lo8 = dev_pack_e2m1x2(x0 * inv, x1 * inv);
            const uint32_t hi8 = dev_pack_e2m1x2(x2 * inv, x3 * inv);
            const uint32_t p16 = lo8 | (hi8 << 8);
            const uint32_t partner16 = __shfl_xor_sync(hmask, p16, 1);
            if ((t4 & 1) == 0) {
                const size_t fp4_off = static_cast<size_t>(row) * row_bytes_fp4 +
                                       static_cast<size_t>(g64) * 32u + static_cast<size_t>(sub >> 1) * 4u;
                *reinterpret_cast<uint32_t*>(dst_fp4 + fp4_off) = p16 | (partner16 << 16);
            }

            const uint32_t su = static_cast<uint32_t>(s_code);
            const uint32_t s0 = __shfl_sync(hmask, su, hbase + 0);
            const uint32_t s1 = __shfl_sync(hmask, su, hbase + 4);
            const uint32_t s2 = __shfl_sync(hmask, su, hbase + 8);
            const uint32_t s3 = __shfl_sync(hmask, su, hbase + 12);
            if (sub == 0) {
                *reinterpret_cast<uint32_t*>(dst_sf + sf_swizzle_128x4(row, g64 * 4, k_sc_pad16)) =
                    s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            }
        }
    }
}

template <bool YIsBf16, int MAX_ITERS>
__global__ void __launch_bounds__(256)
muse_post_add_pre_norm_amax_bf16_kernel(const void* __restrict__ y_in,
                                        const float* __restrict__ w_post,
                                        float post_eps,
                                        float* __restrict__ r,
                                        const float* __restrict__ w_pre,
                                        float pre_eps,
                                        __nv_bfloat16* __restrict__ dst_bf16,
                                        uint32_t* __restrict__ d_amax_u32,
                                        int n_embd) {
    __shared__ float sm_post[8];
    __shared__ float sm_pre[8];
    __shared__ float sm_max[8];

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_embd);

    float4 v[MAX_ITERS];
    float ss_post = 0.0f;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int col = it * 1024 + tid * 4;
        if (col < n_embd) {
            float4 yv;
            if constexpr (YIsBf16) {
                yv = load_bf16x4_to_f32(static_cast<const __nv_bfloat16*>(y_in) + row_off + col);
            } else {
                yv = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(y_in) + row_off + col));
            }
            v[it] = yv;
            ss_post = __fmaf_rn(yv.x, yv.x, __fmaf_rn(yv.y, yv.y, __fmaf_rn(yv.z, yv.z, __fmaf_rn(yv.w, yv.w, ss_post))));
        } else {
            v[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    ss_post = dev_warp_sum(ss_post);
    if (lane == 0) sm_post[warp] = ss_post;
    __syncthreads();
    float sum_post = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum_post = __fadd_rn(sum_post, sm_post[w]);
    const float inv_post =
        __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_post, static_cast<float>(n_embd)), post_eps)));

    float ss_pre = 0.0f;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int col = it * 1024 + tid * 4;
        if (col < n_embd) {
            const float4 wp = __ldg(reinterpret_cast<const float4*>(w_post + col));
            const float4 rv = *reinterpret_cast<const float4*>(r + row_off + col);
            float4 rn;
            rn.x = __fadd_rn(rv.x, __fmul_rn(__fmul_rn(v[it].x, inv_post), wp.x));
            rn.y = __fadd_rn(rv.y, __fmul_rn(__fmul_rn(v[it].y, inv_post), wp.y));
            rn.z = __fadd_rn(rv.z, __fmul_rn(__fmul_rn(v[it].z, inv_post), wp.z));
            rn.w = __fadd_rn(rv.w, __fmul_rn(__fmul_rn(v[it].w, inv_post), wp.w));
            *reinterpret_cast<float4*>(r + row_off + col) = rn;
            v[it] = rn;
            ss_pre = __fmaf_rn(rn.x, rn.x, __fmaf_rn(rn.y, rn.y, __fmaf_rn(rn.z, rn.z, __fmaf_rn(rn.w, rn.w, ss_pre))));
        }
    }
    ss_pre = dev_warp_sum(ss_pre);
    if (lane == 0) sm_pre[warp] = ss_pre;
    __syncthreads();
    float sum_pre = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum_pre = __fadd_rn(sum_pre, sm_pre[w]);
    const float inv_pre =
        __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_pre, static_cast<float>(n_embd)), pre_eps)));

    float mx = 0.0f;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int col = it * 1024 + tid * 4;
        if (col < n_embd) {
            const float4 wr = __ldg(reinterpret_cast<const float4*>(w_pre + col));
            float4 xn;
            xn.x = __fmul_rn(__fmul_rn(v[it].x, inv_pre), wr.x);
            xn.y = __fmul_rn(__fmul_rn(v[it].y, inv_pre), wr.y);
            xn.z = __fmul_rn(__fmul_rn(v[it].z, inv_pre), wr.z);
            xn.w = __fmul_rn(__fmul_rn(v[it].w, inv_pre), wr.w);
            const float a = store_f32x4_to_bf16_and_amax(xn, dst_bf16 + row_off + col);
            if (isfinite(a)) mx = fmaxf(mx, a);
        }
    }
    if (d_amax_u32 != nullptr) {
        mx = dev_warp_max(mx);
        if (lane == 0) sm_max[warp] = mx;
        __syncthreads();
        if (tid == 0) {
            float bmax = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) bmax = fmaxf(bmax, sm_max[w]);
            if (bmax > 0.0f) atomicMax(d_amax_u32, __float_as_uint(bmax));
        }
    }
}

template <int MAX_ITERS>
__global__ void __launch_bounds__(256)
muse_pre_norm_amax_bf16_kernel(const float* __restrict__ r,
                               const float* __restrict__ w_pre,
                               float pre_eps,
                               __nv_bfloat16* __restrict__ dst_bf16,
                               uint32_t* __restrict__ d_amax_u32,
                               int n_embd) {
    __shared__ float sm_pre[8];
    __shared__ float sm_max[8];

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_embd);

    float4 v[MAX_ITERS];
    float ss_pre = 0.0f;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int col = it * 1024 + tid * 4;
        if (col < n_embd) {
            const float4 rv = __ldg(reinterpret_cast<const float4*>(r + row_off + col));
            v[it] = rv;
            ss_pre = __fmaf_rn(rv.x, rv.x, __fmaf_rn(rv.y, rv.y, __fmaf_rn(rv.z, rv.z, __fmaf_rn(rv.w, rv.w, ss_pre))));
        } else {
            v[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    ss_pre = dev_warp_sum(ss_pre);
    if (lane == 0) sm_pre[warp] = ss_pre;
    __syncthreads();
    float sum_pre = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum_pre = __fadd_rn(sum_pre, sm_pre[w]);
    const float inv_pre =
        __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_pre, static_cast<float>(n_embd)), pre_eps)));

    float mx = 0.0f;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int col = it * 1024 + tid * 4;
        if (col < n_embd) {
            const float4 wr = __ldg(reinterpret_cast<const float4*>(w_pre + col));
            float4 xn;
            xn.x = __fmul_rn(__fmul_rn(v[it].x, inv_pre), wr.x);
            xn.y = __fmul_rn(__fmul_rn(v[it].y, inv_pre), wr.y);
            xn.z = __fmul_rn(__fmul_rn(v[it].z, inv_pre), wr.z);
            xn.w = __fmul_rn(__fmul_rn(v[it].w, inv_pre), wr.w);
            const float a = store_f32x4_to_bf16_and_amax(xn, dst_bf16 + row_off + col);
            if (isfinite(a)) mx = fmaxf(mx, a);
        }
    }
    if (d_amax_u32 != nullptr) {
        mx = dev_warp_max(mx);
        if (lane == 0) sm_max[warp] = mx;
        __syncthreads();
        if (tid == 0) {
            float bmax = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) bmax = fmaxf(bmax, sm_max[w]);
            if (bmax > 0.0f) atomicMax(d_amax_u32, __float_as_uint(bmax));
        }
    }
}

template <int MAX_ITERS>
__global__ void __launch_bounds__(256)
muse_post_norm_add_r_bf16_kernel(const __nv_bfloat16* __restrict__ y_in_bf16,
                                 const float* __restrict__ w_post,
                                 float post_eps,
                                 float* __restrict__ r,
                                 int n_embd) {
    __shared__ float sm_post[8];

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_embd);

    float4 v[MAX_ITERS];
    float ss_post = 0.0f;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int col = it * 1024 + tid * 4;
        if (col < n_embd) {
            const float4 yv = load_bf16x4_to_f32(y_in_bf16 + row_off + col);
            v[it] = yv;
            ss_post = __fmaf_rn(yv.x, yv.x, __fmaf_rn(yv.y, yv.y, __fmaf_rn(yv.z, yv.z, __fmaf_rn(yv.w, yv.w, ss_post))));
        } else {
            v[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    ss_post = dev_warp_sum(ss_post);
    if (lane == 0) sm_post[warp] = ss_post;
    __syncthreads();
    float sum_post = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum_post = __fadd_rn(sum_post, sm_post[w]);
    const float inv_post =
        __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_post, static_cast<float>(n_embd)), post_eps)));

#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int col = it * 1024 + tid * 4;
        if (col < n_embd) {
            const float4 wp = __ldg(reinterpret_cast<const float4*>(w_post + col));
            const float4 rv = *reinterpret_cast<const float4*>(r + row_off + col);
            float4 rn;
            rn.x = __fadd_rn(rv.x, __fmul_rn(__fmul_rn(v[it].x, inv_post), wp.x));
            rn.y = __fadd_rn(rv.y, __fmul_rn(__fmul_rn(v[it].y, inv_post), wp.y));
            rn.z = __fadd_rn(rv.z, __fmul_rn(__fmul_rn(v[it].z, inv_post), wp.z));
            rn.w = __fadd_rn(rv.w, __fmul_rn(__fmul_rn(v[it].w, inv_post), wp.w));
            *reinterpret_cast<float4*>(r + row_off + col) = rn;
        }
    }
}

template <bool DevGx>
__global__ void __launch_bounds__(256)
quant_bf16_to_nvfp4_swizzled_kernel(const __nv_bfloat16* __restrict__ src,
                                    uint8_t* __restrict__ dst_fp4,
                                    uint8_t* __restrict__ dst_sf,
                                    int rows,
                                    int rows_gemm,
                                    int rows_pad128,
                                    int groups64_per_row,
                                    int k_sc_pad16,
                                    float static_gx,
                                    const float* __restrict__ d_gx_ptr) {
    const size_t total_g = static_cast<size_t>(rows_pad128) * static_cast<size_t>(groups64_per_row);
    const size_t gid = static_cast<size_t>(blockIdx.x) * 16u + static_cast<size_t>(threadIdx.x >> 4);
    if (gid >= total_g) return;

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int sub = lane & 15;
    const int t4 = sub & 3;
    const int row = static_cast<int>(gid / static_cast<size_t>(groups64_per_row));
    const int g64 = static_cast<int>(gid - static_cast<size_t>(row) * static_cast<size_t>(groups64_per_row));

    const size_t row_bytes_fp4 = static_cast<size_t>(groups64_per_row) * 32u;
    const size_t fp4_off = static_cast<size_t>(row) * row_bytes_fp4 +
                           static_cast<size_t>(g64) * 32u + static_cast<size_t>(sub >> 1) * 4u;

    if (row >= rows) {
        if (row < rows_gemm && (t4 & 1) == 0) {
            *reinterpret_cast<uint32_t*>(dst_fp4 + fp4_off) = 0u;
        }
        if (sub == 0) {
            *reinterpret_cast<uint32_t*>(dst_sf + sf_swizzle_128x4(row, g64 * 4, k_sc_pad16)) = 0u;
        }
        return;
    }

    const float g_x = DevGx ? __ldg(d_gx_ptr) : static_gx;
    const size_t elem_off = static_cast<size_t>(row) * static_cast<size_t>(groups64_per_row) * 64u +
                            static_cast<size_t>(g64) * 64u + static_cast<size_t>(sub) * 4u;
    const float4 v = load_bf16x4_to_f32(src + elem_off);

    const unsigned hmask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
    float amax16 = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax16 = fmaxf(amax16, __shfl_xor_sync(hmask, amax16, 2));
    amax16 = fmaxf(amax16, __shfl_xor_sync(hmask, amax16, 1));

    const float inv_6_gx = (g_x > 0.0f) ? (1.0f / (6.0f * g_x)) : 0.0f;
    float s_sub = 0.0f;
    const uint8_t s_code = dev_encode_ue4m3(amax16 * inv_6_gx, s_sub);
    const float denom = g_x * s_sub;
    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    const uint32_t lo8 = dev_pack_e2m1x2(v.x * inv, v.y * inv);
    const uint32_t hi8 = dev_pack_e2m1x2(v.z * inv, v.w * inv);
    const uint32_t p16 = lo8 | (hi8 << 8);
    const uint32_t partner16 = __shfl_xor_sync(hmask, p16, 1);
    if ((t4 & 1) == 0) {
        *reinterpret_cast<uint32_t*>(dst_fp4 + fp4_off) = p16 | (partner16 << 16);
    }

    const int hbase = lane & 16;
    const uint32_t su = static_cast<uint32_t>(s_code);
    const uint32_t s0 = __shfl_sync(hmask, su, hbase + 0);
    const uint32_t s1 = __shfl_sync(hmask, su, hbase + 4);
    const uint32_t s2 = __shfl_sync(hmask, su, hbase + 8);
    const uint32_t s3 = __shfl_sync(hmask, su, hbase + 12);
    if (sub == 0) {
        *reinterpret_cast<uint32_t*>(dst_sf + sf_swizzle_128x4(row, g64 * 4, k_sc_pad16)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

__global__ void __launch_bounds__(256)
amax_bf16_reduce_u32_kernel(const __nv_bfloat16* __restrict__ src, size_t n_f4, uint32_t* __restrict__ d_amax_u32) {
    __shared__ float sm[8];
    const int tid = static_cast<int>(threadIdx.x);
    const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
    float mx = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(tid); i < n_f4; i += stride) {
        const float4 v = load_bf16x4_to_f32(src + i * 4u);
        const float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        if (isfinite(a)) mx = fmaxf(mx, a);
    }
    mx = dev_warp_max(mx);
    if ((tid & 31) == 0) sm[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float bmax = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) bmax = fmaxf(bmax, sm[w]);
        if (bmax > 0.0f) atomicMax(d_amax_u32, __float_as_uint(bmax));
    }
}

// ------------------------------------------------------------------ 4. Strided BF16 QKV / Gate Kernels

template <bool DO_ROPE>
__global__ void __launch_bounds__(32)
muse_qk_norm_rope_v_extract_bf16_strided_kernel(const __nv_bfloat16* __restrict__ qkvg,
                                                int qkvg_stride,
                                                const float* __restrict__ q_norm_w,
                                                const float* __restrict__ k_norm_w,
                                                float* __restrict__ q_out,
                                                float* __restrict__ k_out,
                                                float* __restrict__ v_out,
                                                int n_head,
                                                int n_kv,
                                                RopeInvFreq64 inv_f,
                                                const float* __restrict__ freq,
                                                long long pos,
                                                float eps) {
    const int t = static_cast<int>(threadIdx.x);
    const int tot_h = n_head + 2 * n_kv;
    const int blk = static_cast<int>(blockIdx.x);
    const int tok = blk / tot_h;
    const int h = blk - tok * tot_h;
    const __nv_bfloat16* row_in = qkvg + static_cast<size_t>(tok) * static_cast<size_t>(qkvg_stride);

    if (h >= n_head + n_kv) {
        const int vh = h - (n_head + n_kv);
        const float4 xv = load_bf16x4_to_f32(row_in + static_cast<size_t>(n_head + n_kv + vh) * 128u + t * 4);
        *reinterpret_cast<float4*>(v_out + (static_cast<size_t>(tok) * static_cast<size_t>(n_kv) + vh) * 128u +
                                   t * 4) = xv;
        return;
    }

    const __nv_bfloat16* xr = nullptr;
    const float* w = nullptr;
    float* yr = nullptr;
    if (h < n_head) {
        xr = row_in + static_cast<size_t>(h) * 128u;
        w = q_norm_w;
        yr = q_out + (static_cast<size_t>(tok) * static_cast<size_t>(n_head) + h) * 128u;
    } else {
        const int kh = h - n_head;
        xr = row_in + static_cast<size_t>(n_head + kh) * 128u;
        w = k_norm_w;
        yr = k_out + (static_cast<size_t>(tok) * static_cast<size_t>(n_kv) + kh) * 128u;
    }

    const float4 xv = load_bf16x4_to_f32(xr + t * 4);
    float scale = 1.0f;
    if (eps >= 0.0f) {
        float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        ss = dev_warp_sum(ss);
        scale = 1.0f / sqrtf(ss * (1.0f / 128.0f) + eps);
    }

    float a0 = xv.x * scale, a1 = xv.y * scale, b0 = xv.z * scale, b1 = xv.w * scale;
    if (w != nullptr) {
        const float4 wv = __ldg(reinterpret_cast<const float4*>(w + t * 4));
        a0 *= wv.x;
        a1 *= wv.y;
        b0 *= wv.z;
        b1 *= wv.w;
    }

    if constexpr (DO_ROPE) {
        const float own = static_cast<float>(pos + static_cast<long long>(tok));
        const int j0 = t * 2;
        const int j1 = j0 + 1;

        const float turn0 = own * inv_f.f[j0];
        const float theta0 = freq ? (turn0 / __ldg(freq + j0)) : turn0;
        float s0, c0;
        dev_sincosf_nostack(theta0, s0, c0);

        const float turn1 = own * inv_f.f[j1];
        const float theta1 = freq ? (turn1 / __ldg(freq + j1)) : turn1;
        float s1, c1;
        dev_sincosf_nostack(theta1, s1, c1);

        float4 out;
        out.x = a0 * c0 - a1 * s0;
        out.y = a0 * s0 + a1 * c0;
        out.z = b0 * c1 - b1 * s1;
        out.w = b0 * s1 + b1 * c1;
        *reinterpret_cast<float4*>(yr + t * 4) = out;
    } else {
        (void) inv_f;
        (void) freq;
        (void) pos;
        *reinterpret_cast<float4*>(yr + t * 4) = make_float4(a0, a1, b0, b1);
    }
}

__global__ void __launch_bounds__(256)
muse_mul_sigmoid_bf16_gate_to_bf16_amax_kernel(const float* __restrict__ att_f32,
                                               const __nv_bfloat16* __restrict__ qkvg_bf16,
                                               int qkvg_stride,
                                               int gate_col_offset,
                                               __nv_bfloat16* __restrict__ dst_bf16,
                                               uint32_t* __restrict__ d_amax_u32,
                                               int q_dim_f4,
                                               int rows) {
    __shared__ float sm[8];
    const int tid = static_cast<int>(threadIdx.x);
    const size_t total_f4 = static_cast<size_t>(rows) * static_cast<size_t>(q_dim_f4);
    const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
    const float4* att4 = reinterpret_cast<const float4*>(att_f32);
    float mx = 0.0f;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(tid); idx < total_f4;
         idx += stride) {
        const size_t row = idx / static_cast<size_t>(q_dim_f4);
        const size_t col4 = idx - row * static_cast<size_t>(q_dim_f4);
        const float4 a = __ldg(att4 + idx);
        const float4 g = load_bf16x4_to_f32(
            qkvg_bf16 + row * static_cast<size_t>(qkvg_stride) + static_cast<size_t>(gate_col_offset) + col4 * 4u);
        float4 prod;
        prod.x = a.x / (1.0f + expf(-g.x));
        prod.y = a.y / (1.0f + expf(-g.y));
        prod.z = a.z / (1.0f + expf(-g.z));
        prod.w = a.w / (1.0f + expf(-g.w));
        const float am = store_f32x4_to_bf16_and_amax(prod, dst_bf16 + idx * 4u);
        if (isfinite(am)) mx = fmaxf(mx, am);
    }
    if (d_amax_u32 != nullptr) {
        mx = dev_warp_max(mx);
        if ((tid & 31) == 0) sm[tid >> 5] = mx;
        __syncthreads();
        if (tid == 0) {
            float bmax = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) bmax = fmaxf(bmax, sm[w]);
            if (bmax > 0.0f) atomicMax(d_amax_u32, __float_as_uint(bmax));
        }
    }
}

}  // namespace

// ------------------------------------------------------------------ Host Launch Wrappers

void swiglu_pair_bf16_slice_to_nvfp4(const void* d_gu_pair_bf16,
                                     uint8_t* dst_fp4,
                                     uint8_t* dst_sf,
                                     int rows,
                                     int rows_gemm,
                                     int rows_pad128,
                                     int n_ff,
                                     int col_offset,
                                     int ns_cur,
                                     int k_sc_pad16,
                                     float static_gx,
                                     void* stream) {
    if (rows <= 0 || ns_cur <= 0) return;
    if (!d_gu_pair_bf16 || !dst_fp4 || !dst_sf || (n_ff & 63) != 0 || (ns_cur & 63) != 0 ||
        col_offset < 0 || (col_offset & 63) != 0 || col_offset + ns_cur > n_ff ||
        rows_gemm < rows || rows_pad128 < rows_gemm) {
        throw std::invalid_argument("muse_prefill_fuse::swiglu_pair_bf16_slice_to_nvfp4: invalid arguments");
    }
    const int g64_total = n_ff >> 6;
    const int g64_base = col_offset >> 6;
    const int g64_pair = ns_cur >> 6;
    const size_t total_g = static_cast<size_t>(rows_pad128) * static_cast<size_t>(g64_pair);
    const unsigned grid = static_cast<unsigned>((total_g + 15u) / 16u);
    swiglu_pair_bf16_slice_to_nvfp4_kernel<<<grid, 256, 0, as_stream(stream)>>>(
        static_cast<const __nv_bfloat16*>(d_gu_pair_bf16), dst_fp4, dst_sf,
        rows, rows_gemm, rows_pad128, g64_total, g64_base, g64_pair, ns_cur, k_sc_pad16, static_gx);
    ck_cuda(cudaGetLastError(), "swiglu_pair_bf16_slice_to_nvfp4");
}

void swiglu_paired_m1_f32(const float* gate_up_paired, float* dst_h, int n_ff, int pair_n, void* stream) {
    if (n_ff <= 0) return;
    if (!gate_up_paired || !dst_h || (n_ff & 3) != 0 || pair_n <= 0 || (pair_n & 3) != 0) {
        throw std::invalid_argument("muse_prefill_fuse::swiglu_paired_m1_f32: invalid arguments");
    }
    const int n_ff_f4 = n_ff >> 2;
    const int pair_n_f4 = pair_n >> 2;
    const unsigned grid = static_cast<unsigned>((n_ff_f4 + 255) / 256);
    swiglu_paired_m1_f32_kernel<<<grid, 256, 0, as_stream(stream)>>>(gate_up_paired, dst_h, n_ff_f4, pair_n_f4);
    ck_cuda(cudaGetLastError(), "swiglu_paired_m1_f32");
}

void swiglu_paired_bf16_to_nvfp4(const void* gate_up_paired_bf16,
                                 uint8_t* dst_fp4,
                                 uint8_t* dst_sf,
                                 int rows,
                                 int rows_gemm,
                                 int rows_pad128,
                                 int n_ff,
                                 int pair_n,
                                 int k_sc_pad16,
                                 float static_gx,
                                 const float* d_gx_ptr,
                                 void* stream) {
    if (rows <= 0 || n_ff <= 0) return;
    if (!gate_up_paired_bf16 || !dst_fp4 || !dst_sf || (n_ff & 63) != 0 || pair_n <= 0 || (pair_n & 63) != 0 ||
        rows_gemm < rows || rows_pad128 < rows_gemm) {
        throw std::invalid_argument("muse_prefill_fuse::swiglu_paired_bf16_to_nvfp4: invalid arguments");
    }
    const int g64_total = n_ff >> 6;
    const int g64_pair = pair_n >> 6;
    const size_t total_g = static_cast<size_t>(rows_pad128) * static_cast<size_t>(g64_total);
    const unsigned grid = static_cast<unsigned>((total_g + 15u) / 16u);
    if (d_gx_ptr != nullptr) {
        swiglu_paired_bf16_to_nvfp4_kernel<true><<<grid, 256, 0, as_stream(stream)>>>(
            static_cast<const __nv_bfloat16*>(gate_up_paired_bf16), dst_fp4, dst_sf,
            rows, rows_gemm, rows_pad128, g64_total, g64_pair, n_ff, pair_n, k_sc_pad16, 0.0f, d_gx_ptr);
    } else {
        swiglu_paired_bf16_to_nvfp4_kernel<false><<<grid, 256, 0, as_stream(stream)>>>(
            static_cast<const __nv_bfloat16*>(gate_up_paired_bf16), dst_fp4, dst_sf,
            rows, rows_gemm, rows_pad128, g64_total, g64_pair, n_ff, pair_n, k_sc_pad16, static_gx, nullptr);
    }
    ck_cuda(cudaGetLastError(), "swiglu_paired_bf16_to_nvfp4");
}

void swiglu_paired_bf16_amax_reduce_u32(const void* gate_up_paired_bf16,
                                        int rows,
                                        int n_ff,
                                        int pair_n,
                                        uint32_t* d_amax_u32,
                                        void* stream) {
    if (rows <= 0 || n_ff <= 0) return;
    if (!gate_up_paired_bf16 || !d_amax_u32 || (n_ff & 3) != 0 || pair_n <= 0 || (pair_n & 3) != 0) {
        throw std::invalid_argument("muse_prefill_fuse::swiglu_paired_bf16_amax_reduce_u32: invalid arguments");
    }
    const int n_ff_f4 = n_ff >> 2;
    const int pair_n_f4 = pair_n >> 2;
    const size_t total_f4 = static_cast<size_t>(rows) * static_cast<size_t>(n_ff_f4);
    const unsigned grid = static_cast<unsigned>(std::min<size_t>(256u, (total_f4 + 255u) / 256u));
    swiglu_paired_bf16_amax_reduce_u32_kernel<<<grid, 256, 0, as_stream(stream)>>>(
        static_cast<const __nv_bfloat16*>(gate_up_paired_bf16), rows, n_ff_f4, pair_n_f4, d_amax_u32);
    ck_cuda(cudaGetLastError(), "swiglu_paired_bf16_amax_reduce_u32");
}

void muse_post_add_pre_norm_to_nvfp4_static(const void* y_in,
                                            bool y_is_bf16,
                                            const float* w_post,
                                            float post_eps,
                                            float* r,
                                            const float* w_pre,
                                            float pre_eps,
                                            uint8_t* dst_fp4,
                                            uint8_t* dst_sf,
                                            int n_embd,
                                            int rows,
                                            int rows_gemm,
                                            int rows_pad128,
                                            int k_sc_pad16,
                                            float static_gx,
                                            void* stream) {
    if (rows <= 0) return;
    if (!y_in || !w_post || !r || !w_pre || !dst_fp4 || !dst_sf || n_embd <= 0 || n_embd > 8192 ||
        (n_embd & 63) != 0 || rows_gemm < rows || rows_pad128 < rows_gemm) {
        throw std::invalid_argument("muse_prefill_fuse::muse_post_add_pre_norm_to_nvfp4_static: invalid arguments");
    }
    const unsigned grid = static_cast<unsigned>(rows_pad128);
    cudaStream_t st = as_stream(stream);
    if (n_embd <= 4096) {
        if (y_is_bf16) {
            muse_post_add_pre_norm_to_nvfp4_static_kernel<true, 4><<<grid, 256, 0, st>>>(
                y_in, w_post, post_eps, r, w_pre, pre_eps, dst_fp4, dst_sf, n_embd, rows, rows_gemm, k_sc_pad16,
                static_gx);
        } else {
            muse_post_add_pre_norm_to_nvfp4_static_kernel<false, 4><<<grid, 256, 0, st>>>(
                y_in, w_post, post_eps, r, w_pre, pre_eps, dst_fp4, dst_sf, n_embd, rows, rows_gemm, k_sc_pad16,
                static_gx);
        }
    } else {
        if (y_is_bf16) {
            muse_post_add_pre_norm_to_nvfp4_static_kernel<true, 8><<<grid, 256, 0, st>>>(
                y_in, w_post, post_eps, r, w_pre, pre_eps, dst_fp4, dst_sf, n_embd, rows, rows_gemm, k_sc_pad16,
                static_gx);
        } else {
            muse_post_add_pre_norm_to_nvfp4_static_kernel<false, 8><<<grid, 256, 0, st>>>(
                y_in, w_post, post_eps, r, w_pre, pre_eps, dst_fp4, dst_sf, n_embd, rows, rows_gemm, k_sc_pad16,
                static_gx);
        }
    }
    ck_cuda(cudaGetLastError(), "muse_post_add_pre_norm_to_nvfp4_static");
}

void muse_post_add_pre_norm_amax_bf16(const void* y_in,
                                      bool y_is_bf16,
                                      const float* w_post,
                                      float post_eps,
                                      float* r,
                                      const float* w_pre,
                                      float pre_eps,
                                      void* dst_bf16,
                                      uint32_t* d_amax_u32,
                                      int n_embd,
                                      int rows,
                                      void* stream) {
    if (rows <= 0) return;
    if (!y_in || !w_post || !r || !w_pre || !dst_bf16 || n_embd <= 0 || n_embd > 8192 || (n_embd & 63) != 0) {
        throw std::invalid_argument("muse_prefill_fuse::muse_post_add_pre_norm_amax_bf16: invalid arguments");
    }
    const unsigned grid = static_cast<unsigned>(rows);
    cudaStream_t st = as_stream(stream);
    auto* dst = static_cast<__nv_bfloat16*>(dst_bf16);
    if (n_embd <= 4096) {
        if (y_is_bf16) {
            muse_post_add_pre_norm_amax_bf16_kernel<true, 4><<<grid, 256, 0, st>>>(
                y_in, w_post, post_eps, r, w_pre, pre_eps, dst, d_amax_u32, n_embd);
        } else {
            muse_post_add_pre_norm_amax_bf16_kernel<false, 4><<<grid, 256, 0, st>>>(
                y_in, w_post, post_eps, r, w_pre, pre_eps, dst, d_amax_u32, n_embd);
        }
    } else {
        if (y_is_bf16) {
            muse_post_add_pre_norm_amax_bf16_kernel<true, 8><<<grid, 256, 0, st>>>(
                y_in, w_post, post_eps, r, w_pre, pre_eps, dst, d_amax_u32, n_embd);
        } else {
            muse_post_add_pre_norm_amax_bf16_kernel<false, 8><<<grid, 256, 0, st>>>(
                y_in, w_post, post_eps, r, w_pre, pre_eps, dst, d_amax_u32, n_embd);
        }
    }
    ck_cuda(cudaGetLastError(), "muse_post_add_pre_norm_amax_bf16");
}

void muse_pre_norm_amax_bf16(const float* r,
                             const float* w_pre,
                             float pre_eps,
                             void* dst_bf16,
                             uint32_t* d_amax_u32,
                             int n_embd,
                             int rows,
                             void* stream) {
    if (rows <= 0) return;
    if (!r || !w_pre || !dst_bf16 || n_embd <= 0 || n_embd > 8192 || (n_embd & 63) != 0) {
        throw std::invalid_argument("muse_prefill_fuse::muse_pre_norm_amax_bf16: invalid arguments");
    }
    const unsigned grid = static_cast<unsigned>(rows);
    cudaStream_t st = as_stream(stream);
    auto* dst = static_cast<__nv_bfloat16*>(dst_bf16);
    if (n_embd <= 4096) {
        muse_pre_norm_amax_bf16_kernel<4><<<grid, 256, 0, st>>>(r, w_pre, pre_eps, dst, d_amax_u32, n_embd);
    } else {
        muse_pre_norm_amax_bf16_kernel<8><<<grid, 256, 0, st>>>(r, w_pre, pre_eps, dst, d_amax_u32, n_embd);
    }
    ck_cuda(cudaGetLastError(), "muse_pre_norm_amax_bf16");
}

void muse_post_norm_add_r_bf16(const void* y_in_bf16,
                               const float* w_post,
                               float post_eps,
                               float* r,
                               int n_embd,
                               int rows,
                               void* stream) {
    if (rows <= 0) return;
    if (!y_in_bf16 || !w_post || !r || n_embd <= 0 || n_embd > 8192 || (n_embd & 63) != 0) {
        throw std::invalid_argument("muse_prefill_fuse::muse_post_norm_add_r_bf16: invalid arguments");
    }
    const unsigned grid = static_cast<unsigned>(rows);
    cudaStream_t st = as_stream(stream);
    const auto* y_in = static_cast<const __nv_bfloat16*>(y_in_bf16);
    if (n_embd <= 4096) {
        muse_post_norm_add_r_bf16_kernel<4><<<grid, 256, 0, st>>>(y_in, w_post, post_eps, r, n_embd);
    } else {
        muse_post_norm_add_r_bf16_kernel<8><<<grid, 256, 0, st>>>(y_in, w_post, post_eps, r, n_embd);
    }
    ck_cuda(cudaGetLastError(), "muse_post_norm_add_r_bf16");
}

void quant_bf16_to_nvfp4_swizzled(const void* src_bf16,
                                  uint8_t* dst_fp4,
                                  uint8_t* dst_sf,
                                  int rows,
                                  int rows_gemm,
                                  int rows_pad128,
                                  int n_in,
                                  int k_sc_pad16,
                                  float static_gx,
                                  const float* d_gx_ptr,
                                  void* stream) {
    if (rows <= 0 || n_in <= 0) return;
    if (!src_bf16 || !dst_fp4 || !dst_sf || (n_in & 63) != 0 || rows_gemm < rows || rows_pad128 < rows_gemm) {
        throw std::invalid_argument("muse_prefill_fuse::quant_bf16_to_nvfp4_swizzled: invalid arguments");
    }
    const int gpr64 = n_in >> 6;
    const size_t total_g = static_cast<size_t>(rows_pad128) * static_cast<size_t>(gpr64);
    const unsigned grid = static_cast<unsigned>((total_g + 15u) / 16u);
    if (d_gx_ptr != nullptr) {
        quant_bf16_to_nvfp4_swizzled_kernel<true><<<grid, 256, 0, as_stream(stream)>>>(
            static_cast<const __nv_bfloat16*>(src_bf16), dst_fp4, dst_sf,
            rows, rows_gemm, rows_pad128, gpr64, k_sc_pad16, 0.0f, d_gx_ptr);
    } else {
        quant_bf16_to_nvfp4_swizzled_kernel<false><<<grid, 256, 0, as_stream(stream)>>>(
            static_cast<const __nv_bfloat16*>(src_bf16), dst_fp4, dst_sf,
            rows, rows_gemm, rows_pad128, gpr64, k_sc_pad16, static_gx, nullptr);
    }
    ck_cuda(cudaGetLastError(), "quant_bf16_to_nvfp4_swizzled");
}

void amax_bf16_reduce_u32(const void* src_bf16, size_t n_elems, uint32_t* d_amax_u32, void* stream) {
    if (n_elems == 0) return;
    if (!src_bf16 || !d_amax_u32 || (n_elems & 3u) != 0u) {
        throw std::invalid_argument("muse_prefill_fuse::amax_bf16_reduce_u32: invalid arguments");
    }
    const size_t n_f4 = n_elems >> 2;
    const unsigned grid = static_cast<unsigned>(std::min<size_t>(256u, (n_f4 + 255u) / 256u));
    amax_bf16_reduce_u32_kernel<<<grid, 256, 0, as_stream(stream)>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), n_f4, d_amax_u32);
    ck_cuda(cudaGetLastError(), "amax_bf16_reduce_u32");
}

void muse_qk_norm_rope_v_extract_bf16_strided(const void* qkvg_bf16,
                                              int qkvg_stride,
                                              const float* q_norm_w,
                                              const float* k_norm_w,
                                              float* q_out,
                                              float* k_out,
                                              float* v_out,
                                              int n_head,
                                              int n_kv,
                                              int head_dim,
                                              int rot,
                                              float theta_scale,
                                              const float* freq,
                                              long long pos,
                                              int rows,
                                              float eps,
                                              void* stream) {
    if (rows <= 0) return;
    if (!qkvg_bf16 || !q_out || !k_out || !v_out || head_dim != 128 || n_head <= 0 || n_kv <= 0 ||
        (rot != 0 && rot != -128) || (qkvg_stride & 3) != 0 || qkvg_stride < (n_head + 2 * n_kv) * 128) {
        throw std::invalid_argument("muse_prefill_fuse::muse_qk_norm_rope_v_extract_bf16_strided: invalid arguments");
    }
    const unsigned grid = static_cast<unsigned>(rows * (n_head + 2 * n_kv));
    cudaStream_t st = as_stream(stream);
    const auto* src = static_cast<const __nv_bfloat16*>(qkvg_bf16);
    if (rot == -128) {
        const RopeInvFreq64& tbl = rope_inv_freq64(theta_scale);
        muse_qk_norm_rope_v_extract_bf16_strided_kernel<true><<<grid, 32, 0, st>>>(
            src, qkvg_stride, q_norm_w, k_norm_w, q_out, k_out, v_out, n_head, n_kv, tbl, freq, pos, eps);
    } else {
        const RopeInvFreq64 dummy{};
        muse_qk_norm_rope_v_extract_bf16_strided_kernel<false><<<grid, 32, 0, st>>>(
            src, qkvg_stride, q_norm_w, k_norm_w, q_out, k_out, v_out, n_head, n_kv, dummy, nullptr, pos, eps);
    }
    ck_cuda(cudaGetLastError(), "muse_qk_norm_rope_v_extract_bf16_strided");
}

void muse_mul_sigmoid_bf16_gate_to_bf16_amax(const float* att_f32,
                                             const void* qkvg_bf16,
                                             int qkvg_stride,
                                             int gate_col_offset,
                                             void* dst_bf16,
                                             uint32_t* d_amax_u32,
                                             int q_dim,
                                             int rows,
                                             void* stream) {
    if (rows <= 0 || q_dim <= 0) return;
    if (!att_f32 || !qkvg_bf16 || !dst_bf16 || (q_dim & 3) != 0 || (qkvg_stride & 3) != 0 ||
        gate_col_offset < 0 || (gate_col_offset & 3) != 0 || gate_col_offset + q_dim > qkvg_stride) {
        throw std::invalid_argument("muse_prefill_fuse::muse_mul_sigmoid_bf16_gate_to_bf16_amax: invalid arguments");
    }
    const int q_dim_f4 = q_dim >> 2;
    const size_t total_f4 = static_cast<size_t>(rows) * static_cast<size_t>(q_dim_f4);
    const unsigned grid = static_cast<unsigned>(std::min<size_t>(512u, (total_f4 + 255u) / 256u));
    muse_mul_sigmoid_bf16_gate_to_bf16_amax_kernel<<<grid, 256, 0, as_stream(stream)>>>(
        att_f32, static_cast<const __nv_bfloat16*>(qkvg_bf16), qkvg_stride, gate_col_offset,
        static_cast<__nv_bfloat16*>(dst_bf16), d_amax_u32, q_dim_f4, rows);
    ck_cuda(cudaGetLastError(), "muse_mul_sigmoid_bf16_gate_to_bf16_amax");
}

#endif  // STRATA_MUSE_NVFP4_DENSE_ENABLED

}  // namespace strata::poly::muse_prefill_fuse
