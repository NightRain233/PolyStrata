// src/poly/prefill_nvfp4_kernels.cu - Blackwell sm_120+ CUDA device kernels for dynamic NVFP4 (VEC16_UE4M3)
// dense prefill: GGUF (Q4_K, Q5_K, Q6_K, Q8_0) -> NVFP4 weight dequant, FP32/SwiGLU/fused-Norm -> NVFP4
// activation quantization, and coalesced BF16 -> FP32 output epilogue.
//
// Compiles cleanly as an empty translation unit on HIP and CUDA < 12.8.
#include "prefill_nvfp4_internal.cuh"

#if STRATA_CUBLASLT_NVFP4

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::poly::nvfp4_prefill::detail {
namespace {

// ============================================================================
// 1. Device Math Helpers & cuBLASLt 128x4 Swizzled UE4M3 Layout
// ============================================================================

// cuBLASLt VEC16_UE4M3 128x4 macro-tile swizzle (CUTLASS Sm1xxBlkScaledConfig: Step<_2, _1, _3>).
// Outer dim r in [0, R_pad), K-block dim k_blk in [0, K/16).
__device__ __host__ __forceinline__ size_t nvfp4_scale_offset(int r, int k_blk, int k_sc_pad) noexcept {
    const size_t tile_r = static_cast<size_t>(r) >> 7;
    const size_t tile_k = static_cast<size_t>(k_blk) >> 2;
    const size_t r_mod  = static_cast<size_t>(r) & 31u;
    const size_t r_grp  = (static_cast<size_t>(r) >> 5) & 3u;
    const size_t k_in   = static_cast<size_t>(k_blk) & 3u;
    const size_t tiles_per_row = static_cast<size_t>(k_sc_pad) >> 2;
    return (tile_r * tiles_per_row + tile_k) * 512u + r_mod * 16u + r_grp * 4u + k_in;
}

template <bool ALIGNED16>
__device__ __forceinline__ uint4 ld_u4(const uint8_t* p) {
    if constexpr (ALIGNED16) {
        return __ldg(reinterpret_cast<const uint4*>(p));
    } else {
        const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
        uint4 v;
        v.x = static_cast<uint32_t>(__ldg(q + 0)) | (static_cast<uint32_t>(__ldg(q + 1)) << 16);
        v.y = static_cast<uint32_t>(__ldg(q + 2)) | (static_cast<uint32_t>(__ldg(q + 3)) << 16);
        v.z = static_cast<uint32_t>(__ldg(q + 4)) | (static_cast<uint32_t>(__ldg(q + 5)) << 16);
        v.w = static_cast<uint32_t>(__ldg(q + 6)) | (static_cast<uint32_t>(__ldg(q + 7)) << 16);
        return v;
    }
}

template <bool ALIGNED8>
__device__ __forceinline__ uint2 ld_u2(const uint16_t* p) {
    if constexpr (ALIGNED8) {
        return __ldg(reinterpret_cast<const uint2*>(p));
    } else {
        uint2 v;
        v.x = static_cast<uint32_t>(__ldg(p + 0)) | (static_cast<uint32_t>(__ldg(p + 1)) << 16);
        v.y = static_cast<uint32_t>(__ldg(p + 2)) | (static_cast<uint32_t>(__ldg(p + 3)) << 16);
        return v;
    }
}

template <bool ALIGNED16>
__device__ __forceinline__ float4 ld_f4(const float* p) {
    if constexpr (ALIGNED16) {
        return __ldg(reinterpret_cast<const float4*>(p));
    } else {
        return make_float4(__ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
    }
}

__device__ __forceinline__ void decode_q4k_hdr(const uint4& hdr, int gi, float& d1, float& m1) {
    const uint16_t d_bits    = static_cast<uint16_t>(hdr.x & 0xFFFFu);
    const uint16_t dmin_bits = static_cast<uint16_t>(hdr.x >> 16);
    const float d    = __half2float(__ushort_as_half(d_bits));
    const float dmin = __half2float(__ushort_as_half(dmin_bits));
    uint32_t sc = 0u, mn = 0u;
    if (gi < 4) {
        const int sh = gi * 8;
        sc = (hdr.y >> sh) & 63u;
        mn = (hdr.z >> sh) & 63u;
    } else {
        const int sh = (gi - 4) * 8;
        const uint32_t lo = (hdr.w >> sh) & 0xFFu;
        const uint32_t hs = (hdr.y >> sh) & 0xFFu;
        const uint32_t hm = (hdr.z >> sh) & 0xFFu;
        sc = (lo & 0xFu) | ((hs >> 6) << 4);
        mn = (lo >> 4)   | ((hm >> 6) << 4);
    }
    d1 = d * static_cast<float>(sc);
    m1 = dmin * static_cast<float>(mn);
}

// NVFP4 UE4M3 scale encoder (unsigned E4M3FN: [0, 448], 0x7F is NaN -> NEVER emit 0x7F!).
__device__ __forceinline__ uint8_t encode_ue4m3(float x, float& decoded_scale) {
    if (!(x > 0.0f)) {
        decoded_scale = 0.0f;
        return 0u;
    }
    const float clamped = fminf(x, 448.0f);
    const __nv_fp8_e4m3 fp8(clamped);
    decoded_scale = static_cast<float>(fp8);
    return fp8.__x;
}

#if !defined(__CUDA_ARCH_FEAT_SM120_ALL) && !defined(__CUDA_ARCH_FEAT_SM121_ALL)
// Exact branchless round-to-nearest-even (satfinite) FP32 -> E2M1 converter for portable targets (e.g. 120-real)
// where <cuda_fp4.h>'s __nv_fp4x2_e2m1 falls back to a slow ~200-instruction software emulation loop.
// Tie points to even E2M1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}: 0.25->0, 0.75->1, 1.25->1, 1.75->2, 2.5->2,
// 3.5->4, 5.0->4; handles -0.0, NaN->0, +-inf->+-6.0 identically to cvt.rn.satfinite.e2m1x2.f32.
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

// NVFP4 E2M1 pair packer: low nibble = v_lo (even element), high nibble = v_hi (odd element).
__device__ __forceinline__ uint8_t pack_e2m1x2(float v_lo, float v_hi) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    const __nv_fp4x2_e2m1 q2(make_float2(v_lo, v_hi));
    return q2.__x;
#else
    return static_cast<uint8_t>(cvt_f32_to_e2m1_fast(v_lo) | (cvt_f32_to_e2m1_fast(v_hi) << 4));
#endif
}

// Coalesced epilogue for 16-threads-per-256-elem GGUF weight dequant -> NVFP4:
// each thread owns ONE exact 16-element NVFP4 block (zero shuffles for amax16!), writes 8B packed E2M1 (uint2)
// into a contiguous 128B cache line, and 1 thread per 4 packs 4 UE4M3 scales into a 4B swizzled uint32 store.
__device__ __forceinline__ void finalize_weight_16_to_nvfp4(
    const float vals[16], float amax16, size_t blk_idx, int t,
    int blocks_per_row, int k_sc_pad16, float g_w,
    uint8_t* __restrict__ dst_fp4, uint8_t* __restrict__ dst_scales) {
    const float inv_6_gw = (g_w > 0.0f) ? (1.0f / (6.0f * g_w)) : 0.0f;
    float s_sub = 0.0f;
    const uint8_t s_code = encode_ue4m3(amax16 * inv_6_gw, s_sub);
    const float denom = g_w * s_sub;
    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    const uint32_t b0 = pack_e2m1x2(vals[0]  * inv, vals[1]  * inv);
    const uint32_t b1 = pack_e2m1x2(vals[2]  * inv, vals[3]  * inv);
    const uint32_t b2 = pack_e2m1x2(vals[4]  * inv, vals[5]  * inv);
    const uint32_t b3 = pack_e2m1x2(vals[6]  * inv, vals[7]  * inv);
    const uint32_t b4 = pack_e2m1x2(vals[8]  * inv, vals[9]  * inv);
    const uint32_t b5 = pack_e2m1x2(vals[10] * inv, vals[11] * inv);
    const uint32_t b6 = pack_e2m1x2(vals[12] * inv, vals[13] * inv);
    const uint32_t b7 = pack_e2m1x2(vals[14] * inv, vals[15] * inv);

    uint2 out_fp4;
    out_fp4.x = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    out_fp4.y = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
    *reinterpret_cast<uint2*>(dst_fp4 + blk_idx * 128u + static_cast<size_t>(t) * 8u) = out_fp4;

    const int grp_base = static_cast<int>(threadIdx.x & 31) & ~3;
    const uint32_t su = static_cast<uint32_t>(s_code);
    const uint32_t s0 = __shfl_sync(0xffffffffu, su, grp_base + 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, su, grp_base + 1);
    const uint32_t s2 = __shfl_sync(0xffffffffu, su, grp_base + 2);
    const uint32_t s3 = __shfl_sync(0xffffffffu, su, grp_base + 3);
    if ((t & 3) == 0) {
        const int row = static_cast<int>(blk_idx / static_cast<size_t>(blocks_per_row));
        const int kb256 = static_cast<int>(blk_idx - static_cast<size_t>(row) * static_cast<size_t>(blocks_per_row));
        const int kb16 = kb256 * 16 + t;
        *reinterpret_cast<uint32_t*>(dst_scales + nvfp4_scale_offset(row, kb16, k_sc_pad16)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// Common 4-element activation epilogue for 16-threads-per-64-elem NVFP4 quantizers (F32 / SwiGLU F32 / SwiGLU BF16).
__device__ __forceinline__ void finalize_act_4_to_nvfp4(
    float v0, float v1, float v2, float v3, int lane, int sub, int t4,
    int row, int g64, int k_sc_pad16, size_t fp4_off, float g_x,
    uint8_t* __restrict__ dst_fp4, uint8_t* __restrict__ dst_scales) {
    float amax16 = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 2));
    amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 1));

    const float inv_6_gx = (g_x > 0.0f) ? (1.0f / (6.0f * g_x)) : 0.0f;
    float s_sub = 0.0f;
    const uint8_t s_code = encode_ue4m3(amax16 * inv_6_gx, s_sub);
    const float denom = g_x * s_sub;
    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    const uint32_t lo8 = pack_e2m1x2(v0 * inv, v1 * inv);
    const uint32_t hi8 = pack_e2m1x2(v2 * inv, v3 * inv);
    const uint32_t p16 = lo8 | (hi8 << 8);
    const uint32_t partner16 = __shfl_xor_sync(0xffffffffu, p16, 1);
    if ((t4 & 1) == 0) {
        *reinterpret_cast<uint32_t*>(dst_fp4 + fp4_off) = p16 | (partner16 << 16);
    }

    const int hbase = lane & 16;
    const uint32_t su = static_cast<uint32_t>(s_code);
    const uint32_t s0 = __shfl_sync(0xffffffffu, su, hbase + 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, su, hbase + 4);
    const uint32_t s2 = __shfl_sync(0xffffffffu, su, hbase + 8);
    const uint32_t s3 = __shfl_sync(0xffffffffu, su, hbase + 12);
    if (sub == 0) {
        *reinterpret_cast<uint32_t*>(dst_scales + nvfp4_scale_offset(row, g64 * 4, k_sc_pad16)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// Safe SiLU(g) * u: prevents (-inf / (1 + +inf)) = NaN when g <= -80 (expf(-g) overflows to +inf).
__device__ __forceinline__ float safe_swiglu(float g, float u) {
    return (g <= -80.0f) ? 0.0f : (g / (1.0f + expf(-g))) * u;
}

// Warp-level NVFP4 emitter for 1024-thread fused norm kernels (n_embd <= 8192, n_embd % 256 == 0).
// Every active warp covers 32 consecutive elements = 2 exact 16-element NVFP4 blocks;
// produces 0-ULP / 0-byte identical (dst_fp4, dst_scales) to quant_f32_to_nvfp4_kernel.
__device__ __forceinline__ void emit_warp32_to_nvfp4(
    float xi, int row, int i, int lane, int k_sc_pad16, size_t fp4_row_bytes, float g_x,
    uint8_t* __restrict__ dst_fp4, uint8_t* __restrict__ dst_scales) {
    float amax16 = fabsf(xi);
    amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 8));
    amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 4));
    amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 2));
    amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 1));

    const float inv_6_gx = (g_x > 0.0f) ? (1.0f / (6.0f * g_x)) : 0.0f;
    float s_sub = 0.0f;
    const uint8_t s_code = encode_ue4m3(amax16 * inv_6_gx, s_sub);
    const float denom = g_x * s_sub;
    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    const float q_self = xi * inv;
    const float q_odd = __shfl_xor_sync(0xffffffffu, q_self, 1);
    const uint32_t b0 = ((lane & 1) == 0) ? static_cast<uint32_t>(pack_e2m1x2(q_self, q_odd)) : 0u;
    const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 2);
    const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 4);
    const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b1, 4);
    if ((lane & 7) == 0) {
        *reinterpret_cast<uint32_t*>(
            dst_fp4 + static_cast<size_t>(row) * fp4_row_bytes + (static_cast<size_t>(i) >> 1)) =
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }

    // kb16 at lane 0 is always even (k*64 + warp*2), so (kb16, kb16+1) are 2 contiguous bytes at 2B alignment.
    const uint32_t su = static_cast<uint32_t>(s_code);
    const uint32_t s_hi = __shfl_xor_sync(0xffffffffu, su, 16);
    if (lane == 0) {
        const int kb16 = i >> 4;
        *reinterpret_cast<uint16_t*>(dst_scales + nvfp4_scale_offset(row, kb16, k_sc_pad16)) =
            static_cast<uint16_t>(su | (s_hi << 8));
    }
}

// ============================================================================
// 2. Direct GGUF -> NVFP4 Weight Dequant Kernels (Q4_K, Q5_K, Q6_K, Q8_0)
// ============================================================================
// Every kernel uses 16 threads per 256 elements (2 blocks/warp, 16 blocks/256-thread CTA).
// Each thread owns one exact 16-element NVFP4 sub-block; caller guarantees rows % 128 == 0, K % 256 == 0.

template <bool ALIGNED16>
__global__ void __launch_bounds__(256)
dequant_q4k_nvfp4_kernel(const uint8_t* __restrict__ src,
                         uint8_t* __restrict__ dst_fp4,
                         uint8_t* __restrict__ dst_scales,
                         size_t total_blocks,
                         int blocks_per_row,
                         int k_sc_pad16,
                         float g_w) {
    const size_t blk_idx = static_cast<size_t>(blockIdx.x) * 16u + static_cast<size_t>(threadIdx.x >> 4);
    if (blk_idx >= total_blocks) return;
    const int t = static_cast<int>(threadIdx.x & 15);
    const int gi = t >> 1;
    const int half32 = t & 1;
    const int j64 = gi >> 1;
    const int hi = gi & 1;

    const uint8_t* blk = src + blk_idx * 144u;
    const uint4 hdr = ld_u4<ALIGNED16>(blk);
    float d1 = 0.0f, m1 = 0.0f;
    decode_q4k_hdr(hdr, gi, d1, m1);
    const float neg_m1 = -m1;

    const uint4 qv = ld_u4<ALIGNED16>(blk + 16 + 32 * j64 + 16 * half32);
    const uint32_t u[4] = {
        hi ? ((qv.x >> 4) & 0x0F0F0F0Fu) : (qv.x & 0x0F0F0F0Fu),
        hi ? ((qv.y >> 4) & 0x0F0F0F0Fu) : (qv.y & 0x0F0F0F0Fu),
        hi ? ((qv.z >> 4) & 0x0F0F0F0Fu) : (qv.z & 0x0F0F0F0Fu),
        hi ? ((qv.w >> 4) & 0x0F0F0F0Fu) : (qv.w & 0x0F0F0F0Fu),
    };

    float vals[16];
    float amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float f0 = fmaf(static_cast<float>(u[w] & 0xFu), d1, neg_m1);
        const float f1 = fmaf(static_cast<float>((u[w] >> 8) & 0xFu), d1, neg_m1);
        const float f2 = fmaf(static_cast<float>((u[w] >> 16) & 0xFu), d1, neg_m1);
        const float f3 = fmaf(static_cast<float>((u[w] >> 24) & 0xFu), d1, neg_m1);
        vals[w * 4 + 0] = f0;
        vals[w * 4 + 1] = f1;
        vals[w * 4 + 2] = f2;
        vals[w * 4 + 3] = f3;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
    }
    finalize_weight_16_to_nvfp4(vals, amax, blk_idx, t, blocks_per_row, k_sc_pad16, g_w, dst_fp4, dst_scales);
}

template <bool ALIGNED16>
__global__ void __launch_bounds__(256)
dequant_q5k_nvfp4_kernel(const uint8_t* __restrict__ src,
                         uint8_t* __restrict__ dst_fp4,
                         uint8_t* __restrict__ dst_scales,
                         size_t total_blocks,
                         int blocks_per_row,
                         int k_sc_pad16,
                         float g_w) {
    // Q5_K (176 B / 256 elems): d[2], dmin[2], scales[12], qh[32], qs[128]
    const size_t blk_idx = static_cast<size_t>(blockIdx.x) * 16u + static_cast<size_t>(threadIdx.x >> 4);
    if (blk_idx >= total_blocks) return;
    const int t = static_cast<int>(threadIdx.x & 15);
    const int gi = t >> 1;      // 0..7, also bit index in qh
    const int half32 = t & 1;
    const int j64 = gi >> 1;
    const int hi = gi & 1;

    const uint8_t* blk = src + blk_idx * 176u;
    const uint4 hdr = ld_u4<ALIGNED16>(blk);
    float d1 = 0.0f, m1 = 0.0f;
    decode_q4k_hdr(hdr, gi, d1, m1);
    const float neg_m1 = -m1;

    const uint4 qh = ld_u4<ALIGNED16>(blk + 16 + 16 * half32);
    const uint4 ql = ld_u4<ALIGNED16>(blk + 48 + 32 * j64 + 16 * half32);
    const uint32_t ul[4] = {
        hi ? ((ql.x >> 4) & 0x0F0F0F0Fu) : (ql.x & 0x0F0F0F0Fu),
        hi ? ((ql.y >> 4) & 0x0F0F0F0Fu) : (ql.y & 0x0F0F0F0Fu),
        hi ? ((ql.z >> 4) & 0x0F0F0F0Fu) : (ql.z & 0x0F0F0F0Fu),
        hi ? ((ql.w >> 4) & 0x0F0F0F0Fu) : (ql.w & 0x0F0F0F0Fu),
    };
    const uint32_t uh[4] = {
        ((qh.x >> gi) & 0x01010101u) << 4,
        ((qh.y >> gi) & 0x01010101u) << 4,
        ((qh.z >> gi) & 0x01010101u) << 4,
        ((qh.w >> gi) & 0x01010101u) << 4,
    };

    float vals[16];
    float amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t q5 = ul[w] | uh[w];
        const float f0 = fmaf(static_cast<float>(q5 & 0x1Fu), d1, neg_m1);
        const float f1 = fmaf(static_cast<float>((q5 >> 8) & 0x1Fu), d1, neg_m1);
        const float f2 = fmaf(static_cast<float>((q5 >> 16) & 0x1Fu), d1, neg_m1);
        const float f3 = fmaf(static_cast<float>((q5 >> 24) & 0x1Fu), d1, neg_m1);
        vals[w * 4 + 0] = f0;
        vals[w * 4 + 1] = f1;
        vals[w * 4 + 2] = f2;
        vals[w * 4 + 3] = f3;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
    }
    finalize_weight_16_to_nvfp4(vals, amax, blk_idx, t, blocks_per_row, k_sc_pad16, g_w, dst_fp4, dst_scales);
}

__global__ void __launch_bounds__(256)
dequant_q6k_nvfp4_kernel(const uint8_t* __restrict__ src,
                         uint8_t* __restrict__ dst_fp4,
                         uint8_t* __restrict__ dst_scales,
                         size_t total_blocks,
                         int blocks_per_row,
                         int k_sc_pad16,
                         float g_w) {
    // Q6_K (210 B / 256 elems, 2-byte aligned): ql[128], qh[64], int8 scales[16], fp16 d
    const size_t blk_idx = static_cast<size_t>(blockIdx.x) * 16u + static_cast<size_t>(threadIdx.x >> 4);
    if (blk_idx >= total_blocks) return;
    const int t = static_cast<int>(threadIdx.x & 15);
    const int gi = t >> 1;      // 0..7
    const int half32 = t & 1;   // 0..1 (matches Q6_K 16-element sub-scale)
    const int n = gi >> 2;      // 0..1
    const int qu = gi & 3;      // 0..3

    const uint8_t* blk = src + blk_idx * 210u;
    const uint16_t d_bits = __ldg(reinterpret_cast<const uint16_t*>(blk + 208));
    const float d = __half2float(__ushort_as_half(d_bits));
    const int8_t sc = static_cast<int8_t>(__ldg(blk + 192 + 8 * n + 2 * qu + half32));
    const float ds = d * static_cast<float>(sc);

    const uint4 ql = ld_u4<false>(blk + 64 * n + ((qu & 1) ? 32 : 0) + 16 * half32);
    const uint4 qh = ld_u4<false>(blk + 128 + 32 * n + 16 * half32);
    const uint32_t ul[4] = {
        (qu >= 2) ? ((ql.x >> 4) & 0x0F0F0F0Fu) : (ql.x & 0x0F0F0F0Fu),
        (qu >= 2) ? ((ql.y >> 4) & 0x0F0F0F0Fu) : (ql.y & 0x0F0F0F0Fu),
        (qu >= 2) ? ((ql.z >> 4) & 0x0F0F0F0Fu) : (ql.z & 0x0F0F0F0Fu),
        (qu >= 2) ? ((ql.w >> 4) & 0x0F0F0F0Fu) : (ql.w & 0x0F0F0F0Fu),
    };
    const int hsh = 2 * qu;
    const uint32_t uh[4] = {
        ((qh.x >> hsh) & 0x03030303u) << 4,
        ((qh.y >> hsh) & 0x03030303u) << 4,
        ((qh.z >> hsh) & 0x03030303u) << 4,
        ((qh.w >> hsh) & 0x03030303u) << 4,
    };

    float vals[16];
    float amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t q6 = ul[w] | uh[w];
        const float f0 = ds * static_cast<float>(static_cast<int>(q6 & 0x3Fu) - 32);
        const float f1 = ds * static_cast<float>(static_cast<int>((q6 >> 8) & 0x3Fu) - 32);
        const float f2 = ds * static_cast<float>(static_cast<int>((q6 >> 16) & 0x3Fu) - 32);
        const float f3 = ds * static_cast<float>(static_cast<int>((q6 >> 24) & 0x3Fu) - 32);
        vals[w * 4 + 0] = f0;
        vals[w * 4 + 1] = f1;
        vals[w * 4 + 2] = f2;
        vals[w * 4 + 3] = f3;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
    }
    finalize_weight_16_to_nvfp4(vals, amax, blk_idx, t, blocks_per_row, k_sc_pad16, g_w, dst_fp4, dst_scales);
}

__global__ void __launch_bounds__(256)
dequant_q8_0_nvfp4_kernel(const uint8_t* __restrict__ src,
                          uint8_t* __restrict__ dst_fp4,
                          uint8_t* __restrict__ dst_scales,
                          size_t total_blocks256,
                          int blocks_per_row,
                          int k_sc_pad16,
                          float g_w) {
    // 8 x Q8_0 (34 B / 32 elems) = 272 B / 256 elems, 2-byte aligned
    const size_t blk_idx = static_cast<size_t>(blockIdx.x) * 16u + static_cast<size_t>(threadIdx.x >> 4);
    if (blk_idx >= total_blocks256) return;
    const int t = static_cast<int>(threadIdx.x & 15);
    const int gi = t >> 1;      // 0..7 (which Q8_0 block)
    const int half32 = t & 1;   // 0..1 (16 int8s)

    const uint8_t* qblk = src + (blk_idx * 8u + static_cast<size_t>(gi)) * 34u;
    const uint16_t d_bits = __ldg(reinterpret_cast<const uint16_t*>(qblk));
    const float d = __half2float(__ushort_as_half(d_bits));
    const uint4 qv = ld_u4<false>(qblk + 2 + 16 * half32);
    const uint32_t uw[4] = {qv.x, qv.y, qv.z, qv.w};

    float vals[16];
    float amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float f0 = d * static_cast<float>(static_cast<int8_t>(uw[w] & 0xFFu));
        const float f1 = d * static_cast<float>(static_cast<int8_t>((uw[w] >> 8) & 0xFFu));
        const float f2 = d * static_cast<float>(static_cast<int8_t>((uw[w] >> 16) & 0xFFu));
        const float f3 = d * static_cast<float>(static_cast<int8_t>((uw[w] >> 24) & 0xFFu));
        vals[w * 4 + 0] = f0;
        vals[w * 4 + 1] = f1;
        vals[w * 4 + 2] = f2;
        vals[w * 4 + 3] = f3;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
    }
    finalize_weight_16_to_nvfp4(vals, amax, blk_idx, t, blocks_per_row, k_sc_pad16, g_w, dst_fp4, dst_scales);
}

// ============================================================================
// 3. Activation, Fused SwiGLU & Fused Norm -> NVFP4 Kernels + BF16 Epilogue
// ============================================================================

// Fused FP32 [rows, K] -> NVFP4 (packed E2M1 [rows_gemm, K/2] + 128x4 swizzled UE4M3 [rows_pad128, k_sc_pad16]):
// 16 threads (half-warp) per 64-element group (4 x 16-elem NVFP4 blocks).
// Padding rows write 0 E2M1 codes and 0x00000000u UE4M3 scales (0.0f, NEVER 0x7F NaN!).
template <bool ALIGNED16>
__global__ void __launch_bounds__(256)
quant_f32_to_nvfp4_kernel(const float* __restrict__ src,
                          uint8_t* __restrict__ dst_fp4,
                          uint8_t* __restrict__ dst_scales,
                          int rows,
                          int rows_gemm,
                          int rows_pad128,
                          int groups64_per_row,
                          int k_sc_pad16,
                          float g_x) {
    const size_t total_g = static_cast<size_t>(rows_pad128) * static_cast<size_t>(groups64_per_row);
    const size_t gid = static_cast<size_t>(blockIdx.x) * 16u + static_cast<size_t>(threadIdx.x >> 4);
    if (gid >= total_g) return;

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int sub  = lane & 15;
    const int t4   = sub & 3;
    const int row  = static_cast<int>(gid / static_cast<size_t>(groups64_per_row));
    const int g64  = static_cast<int>(gid - static_cast<size_t>(row) * static_cast<size_t>(groups64_per_row));

    const size_t row_bytes_fp4 = static_cast<size_t>(groups64_per_row) * 32u;
    const size_t fp4_off = static_cast<size_t>(row) * row_bytes_fp4 +
                           static_cast<size_t>(g64) * 32u + static_cast<size_t>(sub >> 1) * 4u;

    if (row >= rows) {
        if (row < rows_gemm && (t4 & 1) == 0) {
            *reinterpret_cast<uint32_t*>(dst_fp4 + fp4_off) = 0u;
        }
        if (sub == 0) {
            *reinterpret_cast<uint32_t*>(dst_scales + nvfp4_scale_offset(row, g64 * 4, k_sc_pad16)) = 0x00000000u;
        }
        return;
    }

    const size_t elem_off = static_cast<size_t>(row) * static_cast<size_t>(groups64_per_row) * 64u +
                            static_cast<size_t>(g64) * 64u + static_cast<size_t>(sub) * 4u;
    const float4 v = ld_f4<ALIGNED16>(src + elem_off);
    finalize_act_4_to_nvfp4(v.x, v.y, v.z, v.w, lane, sub, t4, row, g64, k_sc_pad16, fp4_off, g_x,
                            dst_fp4, dst_scales);
}

// Fused FP32 silu(gate) * up -> NVFP4 (for run_swiglu_down).
template <bool ALIGNED16>
__global__ void __launch_bounds__(256)
swiglu_f32_to_nvfp4_kernel(const float* __restrict__ gate,
                           const float* __restrict__ up,
                           uint8_t* __restrict__ dst_fp4,
                           uint8_t* __restrict__ dst_scales,
                           int rows,
                           int rows_gemm,
                           int rows_pad128,
                           int groups64_per_row,
                           int k_sc_pad16,
                           float g_x) {
    const size_t total_g = static_cast<size_t>(rows_pad128) * static_cast<size_t>(groups64_per_row);
    const size_t gid = static_cast<size_t>(blockIdx.x) * 16u + static_cast<size_t>(threadIdx.x >> 4);
    if (gid >= total_g) return;

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int sub  = lane & 15;
    const int t4   = sub & 3;
    const int row  = static_cast<int>(gid / static_cast<size_t>(groups64_per_row));
    const int g64  = static_cast<int>(gid - static_cast<size_t>(row) * static_cast<size_t>(groups64_per_row));

    const size_t row_bytes_fp4 = static_cast<size_t>(groups64_per_row) * 32u;
    const size_t fp4_off = static_cast<size_t>(row) * row_bytes_fp4 +
                           static_cast<size_t>(g64) * 32u + static_cast<size_t>(sub >> 1) * 4u;

    if (row >= rows) {
        if (row < rows_gemm && (t4 & 1) == 0) {
            *reinterpret_cast<uint32_t*>(dst_fp4 + fp4_off) = 0u;
        }
        if (sub == 0) {
            *reinterpret_cast<uint32_t*>(dst_scales + nvfp4_scale_offset(row, g64 * 4, k_sc_pad16)) = 0x00000000u;
        }
        return;
    }

    const size_t elem_off = static_cast<size_t>(row) * static_cast<size_t>(groups64_per_row) * 64u +
                            static_cast<size_t>(g64) * 64u + static_cast<size_t>(sub) * 4u;
    const float4 g = ld_f4<ALIGNED16>(gate + elem_off);
    const float4 u = ld_f4<ALIGNED16>(up + elem_off);
    const float v0 = safe_swiglu(g.x, u.x);
    const float v1 = safe_swiglu(g.y, u.y);
    const float v2 = safe_swiglu(g.z, u.z);
    const float v3 = safe_swiglu(g.w, u.w);
    finalize_act_4_to_nvfp4(v0, v1, v2, v3, lane, sub, t4, row, g64, k_sc_pad16, fp4_off, g_x,
                            dst_fp4, dst_scales);
}

// Fused BF16 silu(gate) * up -> NVFP4 (for run_ffn_swiglu).
template <bool ALIGNED8>
__global__ void __launch_bounds__(256)
swiglu_bf16_to_nvfp4_kernel(const uint16_t* __restrict__ gate_bf16,
                            const uint16_t* __restrict__ up_bf16,
                            uint8_t* __restrict__ dst_fp4,
                            uint8_t* __restrict__ dst_scales,
                            int rows,
                            int rows_gemm,
                            int rows_pad128,
                            int groups64_per_row,
                            int k_sc_pad16,
                            float g_x) {
    const size_t total_g = static_cast<size_t>(rows_pad128) * static_cast<size_t>(groups64_per_row);
    const size_t gid = static_cast<size_t>(blockIdx.x) * 16u + static_cast<size_t>(threadIdx.x >> 4);
    if (gid >= total_g) return;

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int sub  = lane & 15;
    const int t4   = sub & 3;
    const int row  = static_cast<int>(gid / static_cast<size_t>(groups64_per_row));
    const int g64  = static_cast<int>(gid - static_cast<size_t>(row) * static_cast<size_t>(groups64_per_row));

    const size_t row_bytes_fp4 = static_cast<size_t>(groups64_per_row) * 32u;
    const size_t fp4_off = static_cast<size_t>(row) * row_bytes_fp4 +
                           static_cast<size_t>(g64) * 32u + static_cast<size_t>(sub >> 1) * 4u;

    if (row >= rows) {
        if (row < rows_gemm && (t4 & 1) == 0) {
            *reinterpret_cast<uint32_t*>(dst_fp4 + fp4_off) = 0u;
        }
        if (sub == 0) {
            *reinterpret_cast<uint32_t*>(dst_scales + nvfp4_scale_offset(row, g64 * 4, k_sc_pad16)) = 0x00000000u;
        }
        return;
    }

    const size_t elem_off = static_cast<size_t>(row) * static_cast<size_t>(groups64_per_row) * 64u +
                            static_cast<size_t>(g64) * 64u + static_cast<size_t>(sub) * 4u;
    const uint2 gb = ld_u2<ALIGNED8>(gate_bf16 + elem_off);
    const uint2 ub = ld_u2<ALIGNED8>(up_bf16 + elem_off);
    const float g0 = __uint_as_float((gb.x & 0xFFFFu) << 16);
    const float g1 = __uint_as_float(gb.x & 0xFFFF0000u);
    const float g2 = __uint_as_float((gb.y & 0xFFFFu) << 16);
    const float g3 = __uint_as_float(gb.y & 0xFFFF0000u);
    const float u0 = __uint_as_float((ub.x & 0xFFFFu) << 16);
    const float u1 = __uint_as_float(ub.x & 0xFFFF0000u);
    const float u2 = __uint_as_float((ub.y & 0xFFFFu) << 16);
    const float u3 = __uint_as_float(ub.y & 0xFFFF0000u);

    const float v0 = safe_swiglu(g0, u0);
    const float v1 = safe_swiglu(g1, u1);
    const float v2 = safe_swiglu(g2, u2);
    const float v3 = safe_swiglu(g3, u3);
    finalize_act_4_to_nvfp4(v0, v1, v2, v3, lane, sub, t4, row, g64, k_sc_pad16, fp4_off, g_x,
                            dst_fp4, dst_scales);
}

// Single-launch fused Muse post-norm + residual add + pre-norm + NVFP4 quantization:
//   r[row]       += rms_norm(y_in[row], w_post, post_eps)
//   (x_fp4, x_sf) = quant_nvfp4(rms_norm(r[row], w_pre, pre_eps), g_x)
// Exact 0-ULP arithmetic match to `muse_post_add_pre_rms_norm_f32` + `quant_f32_to_nvfp4_kernel`.
__launch_bounds__(1024, 1)
__global__ void muse_post_add_pre_rms_norm_nvfp4_kernel(
    const float* __restrict__ y_in, const float* __restrict__ w_post, float post_eps,
    float* __restrict__ r, const float* __restrict__ w_pre, float pre_eps,
    uint8_t* __restrict__ dst_fp4, uint8_t* __restrict__ dst_scales,
    int n_embd, int rows, int rows_pad16, int k_sc_pad16, float g_x) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x);
    const size_t fp4_row_bytes = static_cast<size_t>(n_embd) >> 1;

    if (row >= rows) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = k * 1024 + tid;
            if (i < n_embd) {
                if (row < rows_pad16 && (lane & 7) == 0) {
                    *reinterpret_cast<uint32_t*>(
                        dst_fp4 + static_cast<size_t>(row) * fp4_row_bytes + (static_cast<size_t>(i) >> 1)) = 0u;
                }
                if (lane == 0) {
                    const int kb16 = i >> 4;
                    *reinterpret_cast<uint16_t*>(dst_scales + nvfp4_scale_offset(row, kb16, k_sc_pad16)) = 0u;
                }
            }
        }
        return;
    }

    __shared__ float s_post[32];
    __shared__ float s_pre[32];
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_embd);

    float wp[8], wr[8], v[8];
    float ss_post = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = k * 1024 + tid;
        if (i < n_embd) {
            wp[k] = w_post[i];
            wr[k] = w_pre[i];
            const float yv = y_in[row_off + i];
            v[k] = yv;
            ss_post = __fmaf_rn(yv, yv, ss_post);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss_post += __shfl_xor_sync(0xffffffffu, ss_post, off);
    if (lane == 0) s_post[warp] = ss_post;
    __syncthreads();

    float sum_post = 0.0f;
#pragma unroll
    for (int wb = 0; wb < 32; ++wb) sum_post = __fadd_rn(sum_post, s_post[wb]);
    const float inv_post = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_post, static_cast<float>(n_embd)), post_eps)));

    float ss_pre = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = k * 1024 + tid;
        if (i < n_embd) {
            const float normed = __fmul_rn(__fmul_rn(v[k], inv_post), wp[k]);
            const float rn = __fadd_rn(r[row_off + i], normed);
            r[row_off + i] = rn;
            v[k] = rn;
            ss_pre = __fmaf_rn(rn, rn, ss_pre);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss_pre += __shfl_xor_sync(0xffffffffu, ss_pre, off);
    if (lane == 0) s_pre[warp] = ss_pre;
    __syncthreads();

    float sum_pre = 0.0f;
#pragma unroll
    for (int wb = 0; wb < 32; ++wb) sum_pre = __fadd_rn(sum_pre, s_pre[wb]);
    const float inv_pre = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_pre, static_cast<float>(n_embd)), pre_eps)));

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = k * 1024 + tid;
        if (i < n_embd) {
            const float xi = __fmul_rn(__fmul_rn(v[k], inv_pre), wr[k]);
            emit_warp32_to_nvfp4(xi, row, i, lane, k_sc_pad16, fp4_row_bytes, g_x, dst_fp4, dst_scales);
        }
    }
}

// Single-launch fused optional residual add + RMSNorm + NVFP4 quantization (layer 0 / non-deferred transitions).
// Exact 0-ULP arithmetic match to `add_rms_norm_f32` + `quant_f32_to_nvfp4_kernel`.
template <bool HAS_ADD>
__launch_bounds__(1024, 1)
__global__ void add_rms_norm_nvfp4_kernel(
    float* __restrict__ r, const float* __restrict__ add, const float* __restrict__ w, float eps,
    uint8_t* __restrict__ dst_fp4, uint8_t* __restrict__ dst_scales,
    int n_embd, int rows, int rows_pad16, int k_sc_pad16, float g_x) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x);
    const size_t fp4_row_bytes = static_cast<size_t>(n_embd) >> 1;

    if (row >= rows) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = k * 1024 + tid;
            if (i < n_embd) {
                if (row < rows_pad16 && (lane & 7) == 0) {
                    *reinterpret_cast<uint32_t*>(
                        dst_fp4 + static_cast<size_t>(row) * fp4_row_bytes + (static_cast<size_t>(i) >> 1)) = 0u;
                }
                if (lane == 0) {
                    const int kb16 = i >> 4;
                    *reinterpret_cast<uint16_t*>(dst_scales + nvfp4_scale_offset(row, kb16, k_sc_pad16)) = 0u;
                }
            }
        }
        return;
    }

    __shared__ float s_sum[32];
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_embd);

    float wr[8], v[8];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = k * 1024 + tid;
        if (i < n_embd) {
            if (w != nullptr) wr[k] = w[i];
            float rn = r[row_off + i];
            if constexpr (HAS_ADD) {
                rn = __fadd_rn(rn, add[row_off + i]);
                r[row_off + i] = rn;
            }
            v[k] = rn;
            ss = __fmaf_rn(rn, rn, ss);
        }
    }
    if constexpr (!HAS_ADD) (void) add;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();

    float sum = 0.0f;
#pragma unroll
    for (int wb = 0; wb < 32; ++wb) sum = __fadd_rn(sum, s_sum[wb]);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, static_cast<float>(n_embd)), eps)));

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = k * 1024 + tid;
        if (i < n_embd) {
            const float scaled = __fmul_rn(v[k], inv);
            const float xi = (w != nullptr) ? __fmul_rn(scaled, wr[k]) : scaled;
            emit_warp32_to_nvfp4(xi, row, i, lane, k_sc_pad16, fp4_row_bytes, g_x, dst_fp4, dst_scales);
        }
    }
}

// Coalesced BF16 -> FP32 (+ optional scale) fallback converter:
// Each thread converts 8 BF16s (16B uint4 load) into 8 FP32s (2 x 16B float4 stores).
// Caller guarantees m_out % 128 == 0 and ldy % 128 == 0; grid-strided over Y to support rows_valid > 65535.
__global__ void __launch_bounds__(256)
bf16_to_f32_scale_kernel(const uint16_t* __restrict__ src,
                         float* __restrict__ dst,
                         int rows_valid,
                         int m_out,
                         int ldy,
                         float scale) {
    const int c8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int n8 = m_out >> 3;
    if (c8 >= n8) return;

    for (int row = static_cast<int>(blockIdx.y); row < rows_valid; row += static_cast<int>(gridDim.y)) {
        const uint4 b =
            __ldg(reinterpret_cast<const uint4*>(src + static_cast<size_t>(row) * static_cast<size_t>(m_out)) + c8);
        float4 o0, o1;
        o0.x = __uint_as_float((b.x & 0xFFFFu) << 16);
        o0.y = __uint_as_float(b.x & 0xFFFF0000u);
        o0.z = __uint_as_float((b.y & 0xFFFFu) << 16);
        o0.w = __uint_as_float(b.y & 0xFFFF0000u);
        o1.x = __uint_as_float((b.z & 0xFFFFu) << 16);
        o1.y = __uint_as_float(b.z & 0xFFFF0000u);
        o1.z = __uint_as_float((b.w & 0xFFFFu) << 16);
        o1.w = __uint_as_float(b.w & 0xFFFF0000u);
        if (scale != 1.0f) {
            o0.x *= scale; o0.y *= scale; o0.z *= scale; o0.w *= scale;
            o1.x *= scale; o1.y *= scale; o1.z *= scale; o1.w *= scale;
        }
        float4* dp = reinterpret_cast<float4*>(dst + static_cast<size_t>(row) * static_cast<size_t>(ldy)) + (c8 * 2);
        dp[0] = o0;
        dp[1] = o1;
    }
}

}  // namespace

// ============================================================================
// 4. Cross-TU Host Launchers
// ============================================================================

bool launch_dequant_weight_nvfp4(int ggml_type, const void* w_base, int row0, int m_out, int n_in,
                                 uint8_t* dst_fp4, uint8_t* dst_sf, int k_sc_pad16, float g_w,
                                 cudaStream_t s) noexcept {
    const int bpr = n_in / 256;
    const size_t total_blocks = static_cast<size_t>(m_out) * static_cast<size_t>(bpr);
    const unsigned grid = static_cast<unsigned>((total_blocks + 15u) / 16u);
    const uint8_t* src = static_cast<const uint8_t*>(w_base) +
                         static_cast<size_t>(row0) * row_bytes_for_type(ggml_type, n_in);
    const bool aligned16 = (reinterpret_cast<uintptr_t>(src) & 15u) == 0u;

    if (ggml_type == kTypeQ4_K) {
        if (aligned16) {
            dequant_q4k_nvfp4_kernel<true><<<grid, 256, 0, s>>>(
                src, dst_fp4, dst_sf, total_blocks, bpr, k_sc_pad16, g_w);
        } else {
            dequant_q4k_nvfp4_kernel<false><<<grid, 256, 0, s>>>(
                src, dst_fp4, dst_sf, total_blocks, bpr, k_sc_pad16, g_w);
        }
    } else if (ggml_type == kTypeQ5_K) {
        if (aligned16) {
            dequant_q5k_nvfp4_kernel<true><<<grid, 256, 0, s>>>(
                src, dst_fp4, dst_sf, total_blocks, bpr, k_sc_pad16, g_w);
        } else {
            dequant_q5k_nvfp4_kernel<false><<<grid, 256, 0, s>>>(
                src, dst_fp4, dst_sf, total_blocks, bpr, k_sc_pad16, g_w);
        }
    } else if (ggml_type == kTypeQ6_K) {
        dequant_q6k_nvfp4_kernel<<<grid, 256, 0, s>>>(
            src, dst_fp4, dst_sf, total_blocks, bpr, k_sc_pad16, g_w);
    } else if (ggml_type == kTypeQ8_0) {
        dequant_q8_0_nvfp4_kernel<<<grid, 256, 0, s>>>(
            src, dst_fp4, dst_sf, total_blocks, bpr, k_sc_pad16, g_w);
    } else {
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_quant_f32_to_nvfp4(const float* src, uint8_t* dst_fp4, uint8_t* dst_sf,
                               int rows, int rows_gemm, int rows_pad128, int n_in, int k_sc_pad16,
                               float g_x, cudaStream_t s) noexcept {
    const bool aligned16 = (reinterpret_cast<uintptr_t>(src) & 15u) == 0u;
    const int gpr64 = n_in / 64;
    const size_t total_g = static_cast<size_t>(rows_pad128) * static_cast<size_t>(gpr64);
    const unsigned grid = static_cast<unsigned>((total_g + 15u) / 16u);
    if (aligned16) {
        quant_f32_to_nvfp4_kernel<true><<<grid, 256, 0, s>>>(
            src, dst_fp4, dst_sf, rows, rows_gemm, rows_pad128, gpr64, k_sc_pad16, g_x);
    } else {
        quant_f32_to_nvfp4_kernel<false><<<grid, 256, 0, s>>>(
            src, dst_fp4, dst_sf, rows, rows_gemm, rows_pad128, gpr64, k_sc_pad16, g_x);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_swiglu_f32_to_nvfp4(const float* gate, const float* up, uint8_t* dst_fp4, uint8_t* dst_sf,
                                int rows, int rows_gemm, int rows_pad128, int n_ff, int k_sc_pad16,
                                float g_x, cudaStream_t s) noexcept {
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up)) & 15u) == 0u;
    const int gpr64 = n_ff / 64;
    const size_t total_g = static_cast<size_t>(rows_pad128) * static_cast<size_t>(gpr64);
    const unsigned grid = static_cast<unsigned>((total_g + 15u) / 16u);
    if (aligned16) {
        swiglu_f32_to_nvfp4_kernel<true><<<grid, 256, 0, s>>>(
            gate, up, dst_fp4, dst_sf, rows, rows_gemm, rows_pad128, gpr64, k_sc_pad16, g_x);
    } else {
        swiglu_f32_to_nvfp4_kernel<false><<<grid, 256, 0, s>>>(
            gate, up, dst_fp4, dst_sf, rows, rows_gemm, rows_pad128, gpr64, k_sc_pad16, g_x);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_swiglu_bf16_to_nvfp4(const uint16_t* gate_bf16, const uint16_t* up_bf16, uint8_t* dst_fp4,
                                 uint8_t* dst_sf, int rows, int rows_gemm, int rows_pad128, int n_ff,
                                 int k_sc_pad16, float g_x, cudaStream_t s) noexcept {
    const bool aligned8 =
        ((reinterpret_cast<uintptr_t>(gate_bf16) | reinterpret_cast<uintptr_t>(up_bf16)) & 7u) == 0u;
    const int gpr64 = n_ff / 64;
    const size_t total_g = static_cast<size_t>(rows_pad128) * static_cast<size_t>(gpr64);
    const unsigned grid = static_cast<unsigned>((total_g + 15u) / 16u);
    if (aligned8) {
        swiglu_bf16_to_nvfp4_kernel<true><<<grid, 256, 0, s>>>(
            gate_bf16, up_bf16, dst_fp4, dst_sf, rows, rows_gemm, rows_pad128, gpr64, k_sc_pad16, g_x);
    } else {
        swiglu_bf16_to_nvfp4_kernel<false><<<grid, 256, 0, s>>>(
            gate_bf16, up_bf16, dst_fp4, dst_sf, rows, rows_gemm, rows_pad128, gpr64, k_sc_pad16, g_x);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_muse_post_add_pre_rms_norm_nvfp4(const float* y_in, const float* w_post, float post_eps,
                                             float* r, const float* w_pre, float pre_eps,
                                             uint8_t* dst_fp4, uint8_t* dst_sf, int n_embd, int rows,
                                             int rows_pad16, int rows_pad128, int k_sc_pad16, float g_x,
                                             cudaStream_t s) noexcept {
    muse_post_add_pre_rms_norm_nvfp4_kernel<<<dim3(static_cast<unsigned>(rows_pad128)), 1024, 0, s>>>(
        y_in, w_post, post_eps, r, w_pre, pre_eps, dst_fp4, dst_sf, n_embd, rows, rows_pad16, k_sc_pad16, g_x);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_add_rms_norm_nvfp4(float* r, const float* add, const float* w, float eps,
                               uint8_t* dst_fp4, uint8_t* dst_sf, int n_embd, int rows,
                               int rows_pad16, int rows_pad128, int k_sc_pad16, float g_x,
                               cudaStream_t s) noexcept {
    if (add != nullptr) {
        add_rms_norm_nvfp4_kernel<true><<<dim3(static_cast<unsigned>(rows_pad128)), 1024, 0, s>>>(
            r, add, w, eps, dst_fp4, dst_sf, n_embd, rows, rows_pad16, k_sc_pad16, g_x);
    } else {
        add_rms_norm_nvfp4_kernel<false><<<dim3(static_cast<unsigned>(rows_pad128)), 1024, 0, s>>>(
            r, add, w, eps, dst_fp4, dst_sf, n_embd, rows, rows_pad16, k_sc_pad16, g_x);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_bf16_to_f32_scale(const uint16_t* src, float* dst, int rows_valid, int m_out, int ldy,
                              float scale, cudaStream_t s) noexcept {
    const dim3 grid(static_cast<unsigned>(((m_out >> 3) + 255) / 256),
                    static_cast<unsigned>(std::min(rows_valid, 65535)));
    bf16_to_f32_scale_kernel<<<grid, 256, 0, s>>>(src, dst, rows_valid, m_out, ldy, scale);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::poly::nvfp4_prefill::detail

#endif  // STRATA_CUBLASLT_NVFP4
