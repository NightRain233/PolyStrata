// src/poly/dense_q8_requant.cu - On-the-fly quantized dense weight -> q8_planes (int8 codes +
// transposed FP16 scales) requantizer for CUDA SM80+ INT8 Tensor Core prefill GEMM.
//
// GGML superblock layouts match ggml/src/ggml-quants.c (MIT), engine/src/quant/dequant.cpp,
// and engine/src/kernels/cuda/dequant_bf16.cu:
//  - Q2_K    (10):  84 B / 256 vals (scales[16], qs[64], d f16, dmin f16)
//  - Q3_K    (11): 110 B / 256 vals (hmask[32], qs[64], scales[12], d f16; 2-byte aligned)
//  - Q4_K    (12): 144 B / 256 vals (d f16, dmin f16, scales[12], qs[128])
//  - Q5_K    (13): 176 B / 256 vals (d f16, dmin f16, scales[12], qh[32], qs[128])
//  - Q6_K    (14): 210 B / 256 vals (ql[128], qh[64], scales[16] int8, d f16; 2-byte aligned)
//  - IQ2_XXS (16):  66 B / 256 vals (d f16, qs[32] u16; 2-byte aligned; zero-requant exact path on gsize=32)
//  - IQ2_XS  (17):  74 B / 256 vals (d f16, qs[32] u16, scales[8]; 2-byte aligned)
//  - IQ3_XXS (18):  98 B / 256 vals (d f16, qs[96]; 2-byte aligned; zero-requant exact path on gsize=32)
//  - IQ1_S   (19):  50 B / 256 vals (d f16, qs[32], qh[8] u16; 2-byte aligned)
//  - IQ3_S   (21): 110 B / 256 vals (d f16, qs[64], qh[8], signs[32], scales[4]; 2-byte aligned; zero-requant exact path on gsize=32)
//  - IQ2_S   (22):  82 B / 256 vals (d f16, qs[64], qh[8], scales[8]; 2-byte aligned)
//  - IQ4_XS  (23): 136 B / 256 vals (d f16, scales_h u16, scales_l[4], qs[128]; zero-requant exact path on gsize=32)
//  - IQ1_M   (29):  56 B / 256 vals (qs[32], qh[16], scales[8]; 2-byte aligned)
//  - NVFP4   (40): 144 B / 256 vals (4 x 36 B block_nvfp4: d[4] UE4M3, qs[32] split-half E2M1; 4-byte aligned)
#include "dense_q8_requant.hpp"
#include "prefill_q8_gemm.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_NO_GPU)
#define STRATA_DENSE_Q8_REQUANT_CUDA 1
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
#endif

namespace strata::poly::dense_q8_requant {

bool supported_type(int ggml_type) noexcept {
    switch (ggml_type) {
        case 10:  // Q2_K
        case 11:  // Q3_K
        case 12:  // Q4_K
        case 13:  // Q5_K
        case 14:  // Q6_K
        case 16:  // IQ2_XXS
        case 17:  // IQ2_XS
        case 18:  // IQ3_XXS
        case 19:  // IQ1_S
        case 21:  // IQ3_S
        case 22:  // IQ2_S
        case 23:  // IQ4_XS
        case 29:  // IQ1_M
        case 40:  // NVFP4
            return true;
        default:
            return false;
    }
}

size_t row_bytes(int ggml_type, int64_t cols) noexcept {
    if (cols <= 0 || (cols & 255) != 0) return 0;
    const size_t nsb = static_cast<size_t>(cols >> 8);
    switch (ggml_type) {
        case 10: return nsb * 84u;
        case 11: return nsb * 110u;
        case 12: return nsb * 144u;
        case 13: return nsb * 176u;
        case 14: return nsb * 210u;
        case 16: return nsb * 66u;
        case 17: return nsb * 74u;
        case 18: return nsb * 98u;
        case 19: return nsb * 50u;
        case 21: return nsb * 110u;
        case 22: return nsb * 82u;
        case 23: return nsb * 136u;
        case 29: return nsb * 56u;
        case 40: return nsb * 144u;
        default: return 0;
    }
}

#if !defined(STRATA_DENSE_Q8_REQUANT_CUDA)

void dequant_to_q8_planes(int, const void*, int64_t, int64_t, int64_t, int8_t*, uint16_t*, void*) {}
void dequant_to_q8_planes_grp(int, const void*, int64_t, int64_t, int64_t, int, int8_t*, uint16_t*, void*) {}
void preload_cubins_impl() noexcept {}

#else

namespace {

static_assert(sizeof(block_q2_K) == 84, "block_q2_K must be 84 bytes");
static_assert(sizeof(block_q3_K) == 110, "block_q3_K must be 110 bytes");
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");
static_assert(sizeof(block_q5_K) == 176, "block_q5_K must be 176 bytes");
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be 210 bytes");
static_assert(sizeof(block_iq2_xxs) == 66, "block_iq2_xxs must be 66 bytes");
static_assert(sizeof(block_iq2_xs) == 74, "block_iq2_xs must be 74 bytes");
static_assert(sizeof(block_iq3_xxs) == 98, "block_iq3_xxs must be 98 bytes");
static_assert(sizeof(block_iq1_s) == 50, "block_iq1_s must be 50 bytes");
static_assert(sizeof(block_iq3_s) == 110, "block_iq3_s must be 110 bytes");
static_assert(sizeof(block_iq2_s) == 82, "block_iq2_s must be 82 bytes");
static_assert(sizeof(block_iq4_xs) == 136, "block_iq4_xs must be 136 bytes");
static_assert(sizeof(block_iq1_m) == 56, "block_iq1_m must be 56 bytes");

// Superblocks with 4-byte-multiple byte sizes (Q2_K 84B, Q4_K 144B, Q5_K 176B, IQ4_XS 136B, NVFP4 144B).
// All 2-byte-aligned superblocks (Q3_K 110B, Q6_K 210B, IQ2_XXS 66B, IQ2_XS 74B, IQ3_XXS 98B,
// IQ1_S 50B, IQ3_S 110B, IQ2_S 82B, IQ1_M 56B) MUST always run with ALIGNED4 = false.
constexpr bool is_aligned4_type(int ggml_type) noexcept {
    return ggml_type == 10 || ggml_type == 12 || ggml_type == 13 || ggml_type == 23 || ggml_type == 40;
}

// Host-computed Granlund-Montgomery exact 32-bit unsigned division magic for non-power-of-2 divisors.
// - Power-of-2 d: mul_out = 0, shift_out = log2(d) >= 0 (exact for all 64-bit g).
// - Non-power-of-2 d with d <= UINT32_MAX && total_groups <= UINT32_MAX:
//   mul_out > 0, shift_out = ceil(log2(d)) - 1 (exact for all g in [0, UINT32_MAX]).
// - Otherwise: mul_out = 0, shift_out = -1 (64-bit division fallback).
void compute_fast_div(int64_t d, int64_t total_groups, uint32_t& mul_out, int& shift_out) noexcept {
    mul_out = 0u;
    shift_out = -1;
    if (d <= 0) return;
    if ((d & (d - 1)) == 0) {
        int s = 0;
        int64_t t = d;
        while (t > 1) {
            t >>= 1;
            ++s;
        }
        shift_out = s;
        return;
    }
    constexpr int64_t kMaxU32 = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    if (d <= kMaxU32 && total_groups <= kMaxU32) {
        int l = 0;
        uint64_t t = static_cast<uint64_t>(d - 1);
        while (t > 0) {
            t >>= 1;
            ++l;
        }
        const uint64_t rem_pow = (uint64_t(1) << l) - static_cast<uint64_t>(d);
        mul_out = static_cast<uint32_t>((rem_pow << 32) / static_cast<uint64_t>(d) + 1u);
        shift_out = l - 1;
    }
}

__device__ __forceinline__ void fast_divmod_group(int64_t g, int64_t d, uint32_t div_mul, int div_shift,
                                                  int64_t& r, int64_t& gi) {
    if (div_mul != 0u) {
        const uint32_t g32 = static_cast<uint32_t>(g);
        const uint32_t t = __umulhi(g32, div_mul);
        const uint32_t r32 = (((g32 - t) >> 1) + t) >> div_shift;
        r = static_cast<int64_t>(r32);
        gi = static_cast<int64_t>(g32 - r32 * static_cast<uint32_t>(d));
    } else if (div_shift >= 0) {
        r = g >> div_shift;
        gi = g & (d - 1);
    } else {
        r = g / d;
        gi = g - r * d;
    }
}

// Exact ggml kvalues_iq4nl: {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
// Register-immediate 64-bit LUT avoids 16-way __constant__ cache serialization on divergent nibble lookups.
constexpr uint64_t kIq4Lo = 0xf6eaddcfbfad9881ull;
constexpr uint64_t kIq4Hi = 0x7159453526190d01ull;

__host__ __device__ __forceinline__ constexpr int8_t iq4_lut(int q) noexcept {
    const uint64_t w = (q & 8) ? kIq4Hi : kIq4Lo;
    return static_cast<int8_t>(static_cast<uint8_t>(w >> ((q & 7) << 3)));
}

static_assert(iq4_lut(0) == -127 && iq4_lut(1) == -104 && iq4_lut(2) == -83 && iq4_lut(3) == -65 &&
                  iq4_lut(4) == -49 && iq4_lut(5) == -35 && iq4_lut(6) == -22 && iq4_lut(7) == -10 &&
                  iq4_lut(8) == 1 && iq4_lut(9) == 13 && iq4_lut(10) == 25 && iq4_lut(11) == 38 &&
                  iq4_lut(12) == 53 && iq4_lut(13) == 69 && iq4_lut(14) == 89 && iq4_lut(15) == 113,
              "kIq4Lo/kIq4Hi must match ggml kvalues_iq4nl");

// Exact ggml kvalues_fp4 / kvalues_mxfp4 (E2M1 values doubled):
// {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
// Register-immediate 64-bit LUT avoids __constant__ bank conflicts on divergent nibble lookups.
constexpr uint64_t kFp4Lo = 0x0c08060403020100ull;
constexpr uint64_t kFp4Hi = 0xf4f8fafcfdfeff00ull;

__host__ __device__ __forceinline__ constexpr int8_t fp4_lut(int q) noexcept {
    const uint64_t w = (q & 8) ? kFp4Hi : kFp4Lo;
    return static_cast<int8_t>(static_cast<uint8_t>(w >> ((q & 7) << 3)));
}

static_assert(fp4_lut(0) == 0 && fp4_lut(1) == 1 && fp4_lut(2) == 2 && fp4_lut(3) == 3 &&
                  fp4_lut(4) == 4 && fp4_lut(5) == 6 && fp4_lut(6) == 8 && fp4_lut(7) == 12 &&
                  fp4_lut(8) == 0 && fp4_lut(9) == -1 && fp4_lut(10) == -2 && fp4_lut(11) == -3 &&
                  fp4_lut(12) == -4 && fp4_lut(13) == -6 && fp4_lut(14) == -8 && fp4_lut(15) == -12,
              "kFp4Lo/kFp4Hi must match ggml kvalues_fp4 / kvalues_mxfp4");

static_assert(sizeof(block_nvfp4) == 36 && QK_NVFP4 == 64 && QK_NVFP4_SUB == 16 &&
                  offsetof(block_nvfp4, d) == 0 && offsetof(block_nvfp4, qs) == 4,
              "block_nvfp4 layout must be 36 B (d[4] + qs[32]) per 64 values");

// Halved UE4M3 scale decoder matching engine/src/quant/internal.hpp ue4m3_to_fp32() (for doubled
// kvalues_mxfp4) and engine/src/kernels/cuda/iq_kernels.cu ue4m3_to_f32_half() (0x00/0x7F/0xFF -> 0.0f).
__device__ __forceinline__ float ue4m3_to_f32_half(uint8_t x) {
    if (x == 0u || x == 0x7Fu || x == 0xFFu) return 0.0f;
    const uint32_t exp = (x >> 3) & 0xFu;
    const uint32_t man = x & 0x7u;
    return exp == 0u ? static_cast<float>(man) * 0.0009765625f
                     : __uint_as_float(((exp + 119u) << 23) | (man << 20));
}

__device__ __forceinline__ uint16_t ld2(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ float h2f_u16(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

// 32-bit load: single aligned LDG.E.U32 for 4-byte aligned superblocks (Q2_K 84B, Q4_K 144B, Q5_K 176B,
// IQ4_XS 136B, NVFP4 144B), or 2-byte-safe pair of uint16_t loads for 2-byte-aligned superblocks and unaligned pointers.
template <bool ALIGNED4>
__device__ __forceinline__ uint32_t ld4(const uint8_t* p) {
    if constexpr (ALIGNED4) {
        return *reinterpret_cast<const uint32_t*>(p);
    } else {
        const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
        return static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
    }
}

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Branchless 6-bit signed Q3_K sub-scale decode (matches dequant_q3_K & moe_grouped.cu q3_k_scale_at, 0 stack).
__device__ __forceinline__ int q3_k_scale_at(const uint8_t* scales, int is) {
    const int is0 = is & 7;
    const int lo = (is < 8) ? (scales[is0] & 0xF) : (scales[is0] >> 4);
    const int hi = (scales[8 + (is0 & 3)] >> (((is >> 2) & 3) * 2)) & 3;
    return (lo | (hi << 4)) - 32;
}

// Exact match to ksigns_iq2xs[v7]: 7 stored sign bits + even-parity 8th sign bit (0 memory loads).
__device__ __forceinline__ uint32_t iq_even_signs(uint32_t v7) {
    return v7 | ((static_cast<uint32_t>(__popc(v7)) & 1u) << 7);
}

// Branchless two's-complement negation of 4 packed positive bytes in [1, 127] (zero inter-byte carry).
__device__ __forceinline__ uint32_t iq_swar_neg(uint32_t g, uint32_t nib) {
    const uint32_t b = ((nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (g ^ m) + b;
}

__device__ __forceinline__ void unpack_s8x4_scaled(uint32_t sg, float dl,
                                                   float& v0, float& v1, float& v2, float& v3) {
    v0 = dl * static_cast<float>(static_cast<int8_t>(sg & 0xFFu));
    v1 = dl * static_cast<float>(static_cast<int8_t>((sg >> 8) & 0xFFu));
    v2 = dl * static_cast<float>(static_cast<int8_t>((sg >> 16) & 0xFFu));
    v3 = dl * static_cast<float>(static_cast<int8_t>(sg >> 24));
}

__device__ __forceinline__ void load_iq2_xxs_sub4(const uint8_t* row_blocks, int64_t sb, int sub_g, int sl,
                                                  float& dl, uint32_t& g, uint32_t& sign_nib) {
    const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 66u;
    const float d = h2f_u16(ld2(b));
    const uint32_t aux1 = ld4<false>(b + 6 + 8 * sub_g);
    dl = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
    if (!isfinite(dl) || dl == 0.0f) {
        g = 0u;
        sign_nib = 0u;
        return;
    }
    const int l = sl >> 1;
    const uint32_t half = static_cast<uint32_t>(sl & 1);
    const uint32_t grid_idx = b[2 + 8 * sub_g + l];
    g = reinterpret_cast<const uint32_t*>(iq2xxs_grid)[(grid_idx << 1) | half];
    const uint32_t signs8 = iq_even_signs((aux1 >> (7 * l)) & 0x7Fu);
    sign_nib = half ? (signs8 >> 4) : (signs8 & 0xFu);
}

__device__ __forceinline__ void load_iq3_xxs_sub4(const uint8_t* row_blocks, int64_t sb, int sub_g, int sl,
                                                  const uint32_t* grid_lut, float& dl, uint32_t& g,
                                                  uint32_t& sign_nib) {
    const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 98u;
    const float d = h2f_u16(ld2(b));
    const uint32_t aux32 = ld4<false>(b + 66 + 4 * sub_g);
    dl = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    if (!isfinite(dl) || dl == 0.0f) {
        g = 0u;
        sign_nib = 0u;
        return;
    }
    const int l = sl >> 1;
    const int half = sl & 1;
    g = grid_lut[b[2 + 8 * sub_g + sl]];
    const uint32_t signs8 = iq_even_signs((aux32 >> (7 * l)) & 0x7Fu);
    sign_nib = half ? (signs8 >> 4) : (signs8 & 0xFu);
}

__device__ __forceinline__ void load_iq3_s_sub4(const uint8_t* row_blocks, int64_t sb, int sub_g, int sl,
                                                const uint32_t* grid_lut, float& dl, uint32_t& g,
                                                uint32_t& sign_nib) {
    const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 110u;
    const float d = h2f_u16(ld2(b));
    const int ls = (b[106 + (sub_g >> 1)] >> (4 * (sub_g & 1))) & 0xF;
    dl = d * static_cast<float>(1 + 2 * ls);
    if (!isfinite(dl) || dl == 0.0f) {
        g = 0u;
        sign_nib = 0u;
        return;
    }
    const uint32_t qh = b[66 + sub_g];
    const uint32_t grid_idx = static_cast<uint32_t>(b[2 + 8 * sub_g + sl]) | (((qh >> sl) & 1u) << 8);
    g = grid_lut[grid_idx];
    sign_nib = (b[74 + 4 * sub_g + (sl >> 1)] >> (4 * (sl & 1))) & 0xFu;
}

__device__ __forceinline__ int8_t quant_s8_finite(float v, float id) {
    const float qf = fminf(fmaxf(rintf(v * id), -127.0f), 127.0f);
    return static_cast<int8_t>(__float2int_rn(qf));
}

template <int TYPE, bool ALIGNED4>
__device__ __forceinline__ void decode_sub4(const uint8_t* row_blocks, int64_t sb, int sub_g, int sl,
                                            const uint32_t* grid_lut,
                                            float& v0, float& v1, float& v2, float& v3) {
    (void) grid_lut;
    const int l0 = sl * 4;
    if constexpr (TYPE == 10) {
        // Q2_K: scales[16] qs[64] d dmin (84 B, 4-byte aligned)
        const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 84u;
        const int n = sub_g >> 2;
        const int shift = (sub_g & 3) * 2;
        const uint32_t hdr = ld4<ALIGNED4>(b + 80);
        const float d = h2f_u16(static_cast<uint16_t>(hdr & 0xffffu));
        const float dmin = h2f_u16(static_cast<uint16_t>(hdr >> 16));
        const uint8_t sc = b[2 * sub_g + (sl >> 2)];
        const float dl = d * static_cast<float>(sc & 0xFu);
        const float ml = dmin * static_cast<float>(sc >> 4);
        const uint32_t q = ld4<ALIGNED4>(b + 16 + 32 * n + l0);
        v0 = dl * static_cast<float>((q >> shift) & 3u) - ml;
        v1 = dl * static_cast<float>((q >> (8 + shift)) & 3u) - ml;
        v2 = dl * static_cast<float>((q >> (16 + shift)) & 3u) - ml;
        v3 = dl * static_cast<float>((q >> (24 + shift)) & 3u) - ml;
    } else if constexpr (TYPE == 11) {
        // Q3_K: hmask[32] qs[64] scales[12] d (110 B: 2-byte aligned, always uses ld4<false>)
        const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 110u;
        const int n = sub_g >> 2;
        const int shift = (sub_g & 3) * 2;
        const int is = 2 * sub_g + (sl >> 2);
        const float d_all = h2f_u16(ld2(b + 108));
        const float dl = d_all * static_cast<float>(q3_k_scale_at(b + 96, is));
        const uint32_t ql = ld4<false>(b + 32 + 32 * n + l0);
        const uint32_t hm = ld4<false>(b + l0);
        auto dec3 = [&](int k) -> float {
            const int q2 = static_cast<int>((ql >> (8 * k + shift)) & 3u);
            const int hb = static_cast<int>((hm >> (8 * k + sub_g)) & 1u);
            return dl * static_cast<float>((q2 | (hb << 2)) - 4);
        };
        v0 = dec3(0);
        v1 = dec3(1);
        v2 = dec3(2);
        v3 = dec3(3);
    } else if constexpr (TYPE == 12) {
        // Q4_K: d dmin scales[12] qs[128]
        const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 144u;
        const int j64 = sub_g >> 1;
        const int hi = sub_g & 1;
        const uint32_t hdr = ld4<ALIGNED4>(b);
        const float d = h2f_u16(static_cast<uint16_t>(hdr & 0xffffu));
        const float dmin = h2f_u16(static_cast<uint16_t>(hdr >> 16));
        int sc = 0, m = 0;
        scale_min_k4(sub_g, b + 4, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = dmin * static_cast<float>(m);
        const uint32_t q = ld4<ALIGNED4>(b + 16 + 32 * j64 + l0);
        const int lb0 = static_cast<int>(q & 0xFFu);
        const int lb1 = static_cast<int>((q >> 8) & 0xFFu);
        const int lb2 = static_cast<int>((q >> 16) & 0xFFu);
        const int lb3 = static_cast<int>((q >> 24) & 0xFFu);
        v0 = d1 * static_cast<float>(hi ? (lb0 >> 4) : (lb0 & 0xF)) - m1;
        v1 = d1 * static_cast<float>(hi ? (lb1 >> 4) : (lb1 & 0xF)) - m1;
        v2 = d1 * static_cast<float>(hi ? (lb2 >> 4) : (lb2 & 0xF)) - m1;
        v3 = d1 * static_cast<float>(hi ? (lb3 >> 4) : (lb3 & 0xF)) - m1;
    } else if constexpr (TYPE == 13) {
        // Q5_K: d dmin scales[12] qh[32] qs[128]
        const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 176u;
        const int j64 = sub_g >> 1;
        const int hi = sub_g & 1;
        const uint32_t hdr = ld4<ALIGNED4>(b);
        const float d = h2f_u16(static_cast<uint16_t>(hdr & 0xffffu));
        const float dmin = h2f_u16(static_cast<uint16_t>(hdr >> 16));
        int sc = 0, m = 0;
        scale_min_k4(sub_g, b + 4, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = dmin * static_cast<float>(m);
        const uint32_t qh = ld4<ALIGNED4>(b + 16 + l0);
        const uint32_t ql = ld4<ALIGNED4>(b + 48 + 32 * j64 + l0);
        const int ub = sub_g;  // 2 * j64 + hi
        auto dec5 = [&](int shift) -> float {
            const int lb = static_cast<int>((ql >> shift) & 0xFFu);
            const int hb = static_cast<int>((qh >> shift) & 0xFFu);
            const int nib = hi ? (lb >> 4) : (lb & 0xF);
            return d1 * static_cast<float>(nib + (((hb >> ub) & 1) ? 16 : 0)) - m1;
        };
        v0 = dec5(0);
        v1 = dec5(8);
        v2 = dec5(16);
        v3 = dec5(24);
    } else if constexpr (TYPE == 14) {
        // Q6_K: ql[128] qh[64] scales[16] d (210 B: 2-byte aligned, always uses ld4<false>)
        const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 210u;
        const int n = sub_g >> 2;
        const int qu = sub_g & 3;
        const uint32_t ql = ld4<false>(b + 64 * n + ((qu & 1) ? 32 : 0) + l0);
        const uint32_t qh = ld4<false>(b + 128 + 32 * n + l0);
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
        const float d = h2f_u16(ld2(b + 208));
        const float ds = d * static_cast<float>(sc[(l0 >> 4) + 2 * qu]);
        const int qh_shift = 2 * qu;
        auto dec6 = [&](int shift) -> float {
            const int lb = static_cast<int>((ql >> shift) & 0xFFu);
            const int hb = static_cast<int>((qh >> shift) & 0xFFu);
            const int q = ((qu >= 2) ? (lb >> 4) : (lb & 0xF)) | (((hb >> qh_shift) & 3) << 4);
            return ds * static_cast<float>(q - 32);
        };
        v0 = dec6(0);
        v1 = dec6(8);
        v2 = dec6(16);
        v3 = dec6(24);
    } else if constexpr (TYPE == 16) {
        // IQ2_XXS: d qs[32] u16 (66 B: 2-byte aligned)
        float dl = 0.0f;
        uint32_t g = 0u, sign_nib = 0u;
        load_iq2_xxs_sub4(row_blocks, sb, sub_g, sl, dl, g, sign_nib);
        if (!isfinite(dl) || dl == 0.0f) {
            v0 = v1 = v2 = v3 = 0.0f;
        } else {
            unpack_s8x4_scaled(iq_swar_neg(g, sign_nib), dl, v0, v1, v2, v3);
        }
    } else if constexpr (TYPE == 17) {
        // IQ2_XS: d qs[32] u16 scales[8] (74 B: 2-byte aligned)
        const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 74u;
        const float d = h2f_u16(ld2(b));
        const uint8_t sc_byte = b[66 + sub_g];
        const int ls = (sl >= 4) ? (sc_byte >> 4) : (sc_byte & 0xF);
        const float dl = d * (0.5f + static_cast<float>(ls)) * 0.25f;
        if (!isfinite(dl) || dl == 0.0f) {
            v0 = v1 = v2 = v3 = 0.0f;
        } else {
            const int l = sl >> 1;
            const uint32_t half = static_cast<uint32_t>(sl & 1);
            const uint16_t qs16 = ld2(b + 2 + 8 * sub_g + 2 * l);
            const uint32_t grid_idx = static_cast<uint32_t>(qs16 & 511u);
            const uint32_t g = reinterpret_cast<const uint32_t*>(iq2xs_grid)[(grid_idx << 1) | half];
            const uint32_t signs8 = iq_even_signs(static_cast<uint32_t>(qs16 >> 9));
            const uint32_t sign_nib = half ? (signs8 >> 4) : (signs8 & 0xFu);
            unpack_s8x4_scaled(iq_swar_neg(g, sign_nib), dl, v0, v1, v2, v3);
        }
    } else if constexpr (TYPE == 18) {
        // IQ3_XXS: d qs[96] (98 B: 2-byte aligned)
        float dl = 0.0f;
        uint32_t g = 0u, sign_nib = 0u;
        load_iq3_xxs_sub4(row_blocks, sb, sub_g, sl, grid_lut, dl, g, sign_nib);
        if (!isfinite(dl) || dl == 0.0f) {
            v0 = v1 = v2 = v3 = 0.0f;
        } else {
            unpack_s8x4_scaled(iq_swar_neg(g, sign_nib), dl, v0, v1, v2, v3);
        }
    } else if constexpr (TYPE == 19) {
        // IQ1_S: d qs[32] qh[8] u16 (50 B: 2-byte aligned)
        const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 50u;
        const float d = h2f_u16(ld2(b));
        const uint16_t qh = ld2(b + 34 + 2 * sub_g);
        const float dl = d * static_cast<float>(2 * static_cast<int>((qh >> 12) & 7u) + 1);
        if (!isfinite(dl) || dl == 0.0f) {
            v0 = v1 = v2 = v3 = 0.0f;
        } else {
            const float delta_m1 = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
            const int l = sl >> 1;
            const int half = sl & 1;
            const uint32_t grid_idx = static_cast<uint32_t>(b[2 + 4 * sub_g + l]) |
                                      (((static_cast<uint32_t>(qh) >> (3 * l)) & 7u) << 8);
            const uint32_t w4 = (iq1s_grid_gpu[grid_idx] >> (4 * half)) & 0x0F0F0F0Fu;
            v0 = dl * (static_cast<float>(w4 & 0xFu) + delta_m1);
            v1 = dl * (static_cast<float>((w4 >> 8) & 0xFu) + delta_m1);
            v2 = dl * (static_cast<float>((w4 >> 16) & 0xFu) + delta_m1);
            v3 = dl * (static_cast<float>((w4 >> 24) & 0xFu) + delta_m1);
        }
    } else if constexpr (TYPE == 21) {
        // IQ3_S: d qs[64] qh[8] signs[32] scales[4] (110 B: 2-byte aligned)
        float dl = 0.0f;
        uint32_t g = 0u, sign_nib = 0u;
        load_iq3_s_sub4(row_blocks, sb, sub_g, sl, grid_lut, dl, g, sign_nib);
        if (!isfinite(dl) || dl == 0.0f) {
            v0 = v1 = v2 = v3 = 0.0f;
        } else {
            unpack_s8x4_scaled(iq_swar_neg(g, sign_nib), dl, v0, v1, v2, v3);
        }
    } else if constexpr (TYPE == 22) {
        // IQ2_S: d qs[64] qh[8] scales[8] (82 B: 2-byte aligned)
        const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 82u;
        const float d = h2f_u16(ld2(b));
        const uint8_t sc_byte = b[74 + sub_g];
        const int ls = (sl >= 4) ? (sc_byte >> 4) : (sc_byte & 0xF);
        const float dl = d * (0.5f + static_cast<float>(ls)) * 0.25f;
        if (!isfinite(dl) || dl == 0.0f) {
            v0 = v1 = v2 = v3 = 0.0f;
        } else {
            const int l = sl >> 1;
            const uint32_t half = static_cast<uint32_t>(sl & 1);
            const uint32_t qh = b[66 + sub_g];
            const uint32_t grid_idx = static_cast<uint32_t>(b[2 + 4 * sub_g + l]) |
                                      (((qh >> (2 * l)) & 3u) << 8);
            const uint32_t g = reinterpret_cast<const uint32_t*>(iq2s_grid)[(grid_idx << 1) | half];
            const uint32_t sign_byte = b[34 + 4 * sub_g + l];
            const uint32_t sign_nib = half ? (sign_byte >> 4) : (sign_byte & 0xFu);
            unpack_s8x4_scaled(iq_swar_neg(g, sign_nib), dl, v0, v1, v2, v3);
        }
    } else if constexpr (TYPE == 23) {
        const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 136u;
        const int ib = sub_g;
        const uint32_t hdr = ld4<ALIGNED4>(b);
        const float d = h2f_u16(static_cast<uint16_t>(hdr & 0xffffu));
        const uint16_t scales_h = static_cast<uint16_t>(hdr >> 16);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        if (!isfinite(dl) || dl == 0.0f) {
            v0 = v1 = v2 = v3 = 0.0f;
        } else {
            const uint32_t qs = ld4<ALIGNED4>(b + 8 + 16 * ib + (sl & 3) * 4);
            const bool hi = (sl >= 4);
            const int q0 = hi ? static_cast<int>((qs >> 4) & 0xfu) : static_cast<int>(qs & 0xfu);
            const int q1 = hi ? static_cast<int>((qs >> 12) & 0xfu) : static_cast<int>((qs >> 8) & 0xfu);
            const int q2 = hi ? static_cast<int>((qs >> 20) & 0xfu) : static_cast<int>((qs >> 16) & 0xfu);
            const int q3 = hi ? static_cast<int>((qs >> 28) & 0xfu) : static_cast<int>((qs >> 24) & 0xfu);
            v0 = dl * static_cast<float>(iq4_lut(q0));
            v1 = dl * static_cast<float>(iq4_lut(q1));
            v2 = dl * static_cast<float>(iq4_lut(q2));
            v3 = dl * static_cast<float>(iq4_lut(q3));
        }
    } else if constexpr (TYPE == 29) {
        // IQ1_M: qs[32] qh[16] scales[8] (56 B: 2-byte aligned)
        const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 56u;
        const uint16_t s0 = ld2(b + 48);
        const uint16_t s1 = ld2(b + 50);
        const uint16_t s2 = ld2(b + 52);
        const uint16_t s3 = ld2(b + 54);
        const uint16_t d_bits = static_cast<uint16_t>(
            (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        const float d = h2f_u16(d_bits);
        const uint16_t sc_w = (sub_g < 2) ? s0 : ((sub_g < 4) ? s1 : ((sub_g < 6) ? s2 : s3));
        const int ls = static_cast<int>((sc_w >> (6 * (sub_g & 1) + 3 * (sl >> 2))) & 7u);
        const float dl = d * static_cast<float>(2 * ls + 1);
        if (!isfinite(dl) || dl == 0.0f) {
            v0 = v1 = v2 = v3 = 0.0f;
        } else {
            const int l = sl >> 1;
            const int half = sl & 1;
            const uint32_t qhl = static_cast<uint32_t>(b[32 + 2 * sub_g + (l >> 1)]) >> (4 * (l & 1));
            const uint32_t grid_idx = static_cast<uint32_t>(b[4 * sub_g + l]) | ((qhl & 7u) << 8);
            const float delta_m1 = (qhl & 8u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA);
            const uint32_t w4 = (iq1s_grid_gpu[grid_idx] >> (4 * half)) & 0x0F0F0F0Fu;
            v0 = dl * (static_cast<float>(w4 & 0xFu) + delta_m1);
            v1 = dl * (static_cast<float>((w4 >> 8) & 0xFu) + delta_m1);
            v2 = dl * (static_cast<float>((w4 >> 16) & 0xFu) + delta_m1);
            v3 = dl * (static_cast<float>((w4 >> 24) & 0xFu) + delta_m1);
        }
    } else if constexpr (TYPE == 40) {
        // NVFP4: 4 x 36 B block_nvfp4 per 256-value superblock (d[4] UE4M3, qs[32] split-half E2M1).
        const int blk = sub_g >> 1;
        const int sub_half = sub_g & 1;
        const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 144u + static_cast<size_t>(blk) * 36u;
        const int s = (sub_half << 1) | (sl >> 2);
        const float d = ue4m3_to_f32_half(b[s]);
        if (d == 0.0f) {
            v0 = v1 = v2 = v3 = 0.0f;
        } else {
            const int q_off = 4 + (s << 3) + ((sl & 1) << 2);
            const uint32_t qs = ld4<ALIGNED4>(b + q_off) >> ((sl & 2) ? 4 : 0);
            v0 = d * static_cast<float>(fp4_lut(static_cast<int>(qs & 0xfu)));
            v1 = d * static_cast<float>(fp4_lut(static_cast<int>((qs >> 8) & 0xfu)));
            v2 = d * static_cast<float>(fp4_lut(static_cast<int>((qs >> 16) & 0xfu)));
            v3 = d * static_cast<float>(fp4_lut(static_cast<int>((qs >> 24) & 0xfu)));
        }
    }
    if (!isfinite(v0)) v0 = 0.0f;
    if (!isfinite(v1)) v1 = 0.0f;
    if (!isfinite(v2)) v2 = 0.0f;
    if (!isfinite(v3)) v3 = 0.0f;
}

// 8 lanes = 1 group of 32 values (4 groups/warp, 32 groups per 256-thread block).
// Grid covers `sc_ld * nb` groups so tail rows `[rows, sc_ld)` zero-pad `scales_t_out` in the same launch.
template <int TYPE, bool ALIGNED4>
__global__ void __launch_bounds__(256)
dequant_to_q8_planes_kernel(const uint8_t* __restrict__ blocks, int64_t row_bytes_stride, int64_t row0,
                            int64_t rows, int64_t cols, int64_t nb, uint32_t nb_mul, int nb_shift, int64_t sc_ld,
                            int8_t* __restrict__ codes_out, uint16_t* __restrict__ scales_t_out) {
    const uint32_t* grid_lut = nullptr;
    if constexpr (TYPE == 21) {
        __shared__ uint32_t s_grid[512];
        const int tid = static_cast<int>(threadIdx.x);
        s_grid[tid] = iq3s_grid[tid];
        s_grid[tid + 256] = iq3s_grid[tid + 256];
        __syncthreads();
        grid_lut = s_grid;
    } else if constexpr (TYPE == 18) {
        __shared__ uint32_t s_grid[256];
        const int tid = static_cast<int>(threadIdx.x);
        s_grid[tid] = iq3xxs_grid[tid];
        __syncthreads();
        grid_lut = s_grid;
    }

    const int64_t g = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 3;
    if (g >= sc_ld * nb) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int sub = lane >> 3;
    const int sl = lane & 7;
    const int l0 = sl * 4;
    int64_t r = 0, gi = 0;
    fast_divmod_group(g, nb, nb_mul, nb_shift, r, gi);
    if (r >= rows) {
        if (sl == 0) scales_t_out[gi * sc_ld + r] = 0u;
        return;
    }

    const uint8_t* row_blocks = blocks + (row0 + r) * row_bytes_stride;
    const int64_t sb = gi >> 3;
    const int sub_g = static_cast<int>(gi & 7);

    if constexpr (TYPE == 16 || TYPE == 18 || TYPE == 21) {
        // IQ2_XXS / IQ3_XXS / IQ3_S: zero-requant exact path (one shared scale per 32-element group,
        // codebook magnitudes strictly in [1, 62]). Shift into full int8 range when dl / 2^SHIFT stays
        // FP16 normal (>= 2^-14), otherwise emit unshifted exact codebook integers to avoid subnormal loss.
        float dl = 0.0f;
        uint32_t g_word = 0u, sign_nib = 0u;
        if constexpr (TYPE == 16) {
            load_iq2_xxs_sub4(row_blocks, sb, sub_g, sl, dl, g_word, sign_nib);
        } else if constexpr (TYPE == 18) {
            load_iq3_xxs_sub4(row_blocks, sb, sub_g, sl, grid_lut, dl, g_word, sign_nib);
        } else {
            load_iq3_s_sub4(row_blocks, sb, sub_g, sl, grid_lut, dl, g_word, sign_nib);
        }
        constexpr int kShift = (TYPE == 21) ? 3 : 1;
        constexpr float kInvMul = (TYPE == 21) ? 0.125f : 0.5f;
        constexpr float kNormalThresh = (TYPE == 21) ? 4.8828125e-4f : 1.220703125e-4f;

        uint32_t out_u32 = 0u;
        uint16_t sc_bits = 0u;
        if (isfinite(dl) && dl != 0.0f) {
            if (fabsf(dl) >= kNormalThresh) {
                const float dl_sc = fminf(fmaxf(dl * kInvMul, -65504.0f), 65504.0f);
                sc_bits = __half_as_ushort(__float2half_rn(dl_sc));
                out_u32 = iq_swar_neg(g_word << kShift, sign_nib);
            } else {
                sc_bits = __half_as_ushort(__float2half_rn(dl));
                out_u32 = iq_swar_neg(g_word, sign_nib);
            }
        }
        *reinterpret_cast<uint32_t*>(codes_out + r * cols + (gi << 5) + l0) = out_u32;
        if (sl == 0) scales_t_out[gi * sc_ld + r] = sc_bits;
        return;
    }

    if constexpr (TYPE == 23) {
        // IQ4_XS: zero-requant exact path (codebook values already lie in [-127, 113] int8_t).
        const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 136u;
        const int ib = sub_g;
        const uint32_t hdr = ld4<ALIGNED4>(b);
        const float d = h2f_u16(static_cast<uint16_t>(hdr & 0xffffu));
        const uint16_t scales_h = static_cast<uint16_t>(hdr >> 16);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        char4 out_q;
        uint16_t sc_bits;
        if (!isfinite(dl) || dl == 0.0f) {
            out_q = make_char4(0, 0, 0, 0);
            sc_bits = 0u;
        } else {
            const float dl_clamped = fminf(fmaxf(dl, -65504.0f), 65504.0f);
            const __half dh = __float2half_rn(dl_clamped);
            sc_bits = __half_as_ushort(dh);
            const uint32_t qs = ld4<ALIGNED4>(b + 8 + 16 * ib + (sl & 3) * 4);
            const bool hi = (sl >= 4);
            const int q0 = hi ? static_cast<int>((qs >> 4) & 0xfu) : static_cast<int>(qs & 0xfu);
            const int q1 = hi ? static_cast<int>((qs >> 12) & 0xfu) : static_cast<int>((qs >> 8) & 0xfu);
            const int q2 = hi ? static_cast<int>((qs >> 20) & 0xfu) : static_cast<int>((qs >> 16) & 0xfu);
            const int q3 = hi ? static_cast<int>((qs >> 28) & 0xfu) : static_cast<int>((qs >> 24) & 0xfu);
            out_q = make_char4(iq4_lut(q0), iq4_lut(q1), iq4_lut(q2), iq4_lut(q3));
        }
        *reinterpret_cast<char4*>(codes_out + r * cols + (gi << 5) + l0) = out_q;
        if (sl == 0) scales_t_out[gi * sc_ld + r] = sc_bits;
        return;
    }

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    decode_sub4<TYPE, ALIGNED4>(row_blocks, sb, sub_g, sl, grid_lut, v0, v1, v2, v3);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    const unsigned mask = 0xffu << (sub * 8);
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));

    const float scale_f = fminf(amax * (1.0f / 127.0f), 65504.0f);
    const __half dh = __float2half_rn(scale_f);
    const float df = __half2float(dh);
    const float id = (df > 0.0f && isfinite(df)) ? (1.0f / df) : 0.0f;

    *reinterpret_cast<char4*>(codes_out + r * cols + (gi << 5) + l0) =
        make_char4(quant_s8_finite(v0, id), quant_s8_finite(v1, id),
                   quant_s8_finite(v2, id), quant_s8_finite(v3, id));
    if (sl == 0) scales_t_out[gi * sc_ld + r] = __half_as_ushort(dh);
}

// 1 warp (32 lanes) = 1 group of GSIZE values (128 -> 4 vals/lane, 256 -> 8 vals/lane; 8 groups/CTA).
// Grid covers `sc_ld * ng` groups so tail rows `[rows, sc_ld)` zero-pad `scales_t_out` in the same launch.
template <int TYPE, int GSIZE, bool ALIGNED4>
__global__ void __launch_bounds__(256)
dequant_to_q8_planes_grp_kernel(const uint8_t* __restrict__ blocks, int64_t row_bytes_stride, int64_t row0,
                                int64_t rows, int64_t cols, int64_t ng, uint32_t ng_mul, int ng_shift, int64_t sc_ld,
                                int8_t* __restrict__ codes_out, uint16_t* __restrict__ scales_t_out) {
    static_assert(GSIZE == 128 || GSIZE == 256, "GSIZE must be 128 or 256");
    const uint32_t* grid_lut = nullptr;
    if constexpr (TYPE == 21) {
        __shared__ uint32_t s_grid[512];
        const int tid = static_cast<int>(threadIdx.x);
        s_grid[tid] = iq3s_grid[tid];
        s_grid[tid + 256] = iq3s_grid[tid + 256];
        __syncthreads();
        grid_lut = s_grid;
    } else if constexpr (TYPE == 18) {
        __shared__ uint32_t s_grid[256];
        const int tid = static_cast<int>(threadIdx.x);
        s_grid[tid] = iq3xxs_grid[tid];
        __syncthreads();
        grid_lut = s_grid;
    }

    const int64_t g = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (g >= sc_ld * ng) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    int64_t r = 0, gi = 0;
    fast_divmod_group(g, ng, ng_mul, ng_shift, r, gi);
    if (r >= rows) {
        if (lane == 0) scales_t_out[gi * sc_ld + r] = 0u;
        return;
    }

    const uint8_t* row_blocks = blocks + (row0 + r) * row_bytes_stride;
    const int sub = lane >> 3;
    const int sl = lane & 7;

    if constexpr (GSIZE == 128) {
        const int64_t sb = gi >> 1;
        const int half_idx = static_cast<int>(gi & 1);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        decode_sub4<TYPE, ALIGNED4>(row_blocks, sb, half_idx * 4 + sub, sl, grid_lut, v0, v1, v2, v3);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float scale_f = fminf(amax * (1.0f / 127.0f), 65504.0f);
        const __half dh = __float2half_rn(scale_f);
        const float df = __half2float(dh);
        const float id = (df > 0.0f && isfinite(df)) ? (1.0f / df) : 0.0f;
        *reinterpret_cast<char4*>(codes_out + r * cols + (gi << 7) + lane * 4) =
            make_char4(quant_s8_finite(v0, id), quant_s8_finite(v1, id),
                       quant_s8_finite(v2, id), quant_s8_finite(v3, id));
        if (lane == 0) scales_t_out[gi * sc_ld + r] = __half_as_ushort(dh);
    } else {
        const int64_t sb = gi;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if constexpr (TYPE == 11) {
            // Q3_K (110 B): hoist d_all, hmask[l0], and paired scales bytes across halves sub and 4 + sub (0-ULP).
            const uint8_t* b = row_blocks + static_cast<size_t>(sb) * 110u;
            const int l0 = sl * 4;
            const int shift = sub * 2;
            const int is0 = 2 * sub + (sl >> 2);  // in [0..7]; second half is is0 + 8 in [8..15]
            const float d_all = h2f_u16(ld2(b + 108));
            const int s_lo = static_cast<int>(b[96 + is0]);
            const int s_hi = static_cast<int>(b[104 + (is0 & 3)]);
            const int hi_sh = (is0 >> 2) << 1;
            const float dl0 = d_all * static_cast<float>(((s_lo & 0xF) | (((s_hi >> hi_sh) & 3) << 4)) - 32);
            const float dl1 = d_all * static_cast<float>(((s_lo >> 4) | (((s_hi >> (hi_sh + 4)) & 3) << 4)) - 32);
            const uint32_t hm = ld4<false>(b + l0);
            const uint32_t ql0 = ld4<false>(b + 32 + l0);
            const uint32_t ql1 = ld4<false>(b + 64 + l0);
            auto dec3 = [](uint32_t ql, uint32_t hmv, int sh, int hbit, float dl, int k) -> float {
                const int q2 = static_cast<int>((ql >> (8 * k + sh)) & 3u);
                const int hb = static_cast<int>((hmv >> (8 * k + hbit)) & 1u);
                const float v = dl * static_cast<float>((q2 | (hb << 2)) - 4);
                return isfinite(v) ? v : 0.0f;
            };
            a0 = dec3(ql0, hm, shift, sub, dl0, 0);
            a1 = dec3(ql0, hm, shift, sub, dl0, 1);
            a2 = dec3(ql0, hm, shift, sub, dl0, 2);
            a3 = dec3(ql0, hm, shift, sub, dl0, 3);
            b0 = dec3(ql1, hm, shift, 4 + sub, dl1, 0);
            b1 = dec3(ql1, hm, shift, 4 + sub, dl1, 1);
            b2 = dec3(ql1, hm, shift, 4 + sub, dl1, 2);
            b3 = dec3(ql1, hm, shift, 4 + sub, dl1, 3);
        } else {
            decode_sub4<TYPE, ALIGNED4>(row_blocks, sb, sub, sl, grid_lut, a0, a1, a2, a3);
            decode_sub4<TYPE, ALIGNED4>(row_blocks, sb, 4 + sub, sl, grid_lut, b0, b1, b2, b3);
        }
        float amax = fmaxf(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))),
                           fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3))));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float scale_f = fminf(amax * (1.0f / 127.0f), 65504.0f);
        const __half dh = __float2half_rn(scale_f);
        const float df = __half2float(dh);
        const float id = (df > 0.0f && isfinite(df)) ? (1.0f / df) : 0.0f;
        *reinterpret_cast<char4*>(codes_out + r * cols + (gi << 8) + lane * 4) =
            make_char4(quant_s8_finite(a0, id), quant_s8_finite(a1, id),
                       quant_s8_finite(a2, id), quant_s8_finite(a3, id));
        *reinterpret_cast<char4*>(codes_out + r * cols + (gi << 8) + 128 + lane * 4) =
            make_char4(quant_s8_finite(b0, id), quant_s8_finite(b1, id),
                       quant_s8_finite(b2, id), quant_s8_finite(b3, id));
        if (lane == 0) scales_t_out[gi * sc_ld + r] = __half_as_ushort(dh);
    }
}

template <int GSIZE>
void launch_dequant_grp(int ggml_type, bool aligned4, const uint8_t* bp, int64_t rb, int64_t row0, int64_t rows,
                        int64_t cols, int64_t ng, uint32_t ng_mul, int ng_shift, int64_t sc_ld, int8_t* codes_out,
                        uint16_t* scales_t_out, cudaStream_t st) {
    const int64_t total_groups = sc_ld * ng;
    const unsigned grid = static_cast<unsigned>((total_groups + 7) / 8);
    switch (ggml_type) {
        case 10:
            if (aligned4) {
                dequant_to_q8_planes_grp_kernel<10, GSIZE, true><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            } else {
                dequant_to_q8_planes_grp_kernel<10, GSIZE, false><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            }
            break;
        case 11:
            dequant_to_q8_planes_grp_kernel<11, GSIZE, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 12:
            if (aligned4) {
                dequant_to_q8_planes_grp_kernel<12, GSIZE, true><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            } else {
                dequant_to_q8_planes_grp_kernel<12, GSIZE, false><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            }
            break;
        case 13:
            if (aligned4) {
                dequant_to_q8_planes_grp_kernel<13, GSIZE, true><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            } else {
                dequant_to_q8_planes_grp_kernel<13, GSIZE, false><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            }
            break;
        case 14:
            dequant_to_q8_planes_grp_kernel<14, GSIZE, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 16:
            dequant_to_q8_planes_grp_kernel<16, GSIZE, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 17:
            dequant_to_q8_planes_grp_kernel<17, GSIZE, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 18:
            dequant_to_q8_planes_grp_kernel<18, GSIZE, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 19:
            dequant_to_q8_planes_grp_kernel<19, GSIZE, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 21:
            dequant_to_q8_planes_grp_kernel<21, GSIZE, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 22:
            dequant_to_q8_planes_grp_kernel<22, GSIZE, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 23:
            if (aligned4) {
                dequant_to_q8_planes_grp_kernel<23, GSIZE, true><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            } else {
                dequant_to_q8_planes_grp_kernel<23, GSIZE, false><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            }
            break;
        case 29:
            dequant_to_q8_planes_grp_kernel<29, GSIZE, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 40:
            if (aligned4) {
                dequant_to_q8_planes_grp_kernel<40, GSIZE, true><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            } else {
                dequant_to_q8_planes_grp_kernel<40, GSIZE, false><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld, codes_out, scales_t_out);
            }
            break;
        default:
            throw std::invalid_argument("dense_q8_requant dequant_to_q8_planes_grp: unsupported type");
    }
}

}  // namespace

void dequant_to_q8_planes(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols,
                          int8_t* codes_out, uint16_t* scales_t_out, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if (!supported_type(ggml_type) || (cols & 255) != 0 || row0 < 0 || !blocks || !codes_out || !scales_t_out) {
        throw std::invalid_argument("dense_q8_requant dequant_to_q8_planes: invalid type, shape, or pointer");
    }
    if (((reinterpret_cast<uintptr_t>(blocks) & 1u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(codes_out) & 3u) != 0u)) {
        throw std::invalid_argument("dense_q8_requant dequant_to_q8_planes: unaligned buffer");
    }

    const int64_t rb = static_cast<int64_t>(row_bytes(ggml_type, cols));
    const int64_t nb = cols >> 5;
    const int64_t sc_ld = prefill_q8::scale_plane_ld(rows);
    const int64_t total_groups = sc_ld * nb;
    uint32_t nb_mul = 0u;
    int nb_shift = -1;
    compute_fast_div(nb, total_groups, nb_mul, nb_shift);
    const unsigned grid = static_cast<unsigned>((total_groups + 31) / 32);
    const uint8_t* bp = static_cast<const uint8_t*>(blocks);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool aligned4 = is_aligned4_type(ggml_type) && ((reinterpret_cast<uintptr_t>(blocks) & 3u) == 0u);

    switch (ggml_type) {
        case 10:
            if (aligned4) {
                dequant_to_q8_planes_kernel<10, true><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            } else {
                dequant_to_q8_planes_kernel<10, false><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            }
            break;
        case 11:
            dequant_to_q8_planes_kernel<11, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 12:
            if (aligned4) {
                dequant_to_q8_planes_kernel<12, true><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            } else {
                dequant_to_q8_planes_kernel<12, false><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            }
            break;
        case 13:
            if (aligned4) {
                dequant_to_q8_planes_kernel<13, true><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            } else {
                dequant_to_q8_planes_kernel<13, false><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            }
            break;
        case 14:
            dequant_to_q8_planes_kernel<14, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 16:
            dequant_to_q8_planes_kernel<16, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 17:
            dequant_to_q8_planes_kernel<17, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 18:
            dequant_to_q8_planes_kernel<18, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 19:
            dequant_to_q8_planes_kernel<19, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 21:
            dequant_to_q8_planes_kernel<21, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 22:
            dequant_to_q8_planes_kernel<22, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 23:
            if (aligned4) {
                dequant_to_q8_planes_kernel<23, true><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            } else {
                dequant_to_q8_planes_kernel<23, false><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            }
            break;
        case 29:
            dequant_to_q8_planes_kernel<29, false><<<grid, 256, 0, st>>>(
                bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            break;
        case 40:
            if (aligned4) {
                dequant_to_q8_planes_kernel<40, true><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            } else {
                dequant_to_q8_planes_kernel<40, false><<<grid, 256, 0, st>>>(
                    bp, rb, row0, rows, cols, nb, nb_mul, nb_shift, sc_ld, codes_out, scales_t_out);
            }
            break;
        default:
            throw std::invalid_argument("dense_q8_requant dequant_to_q8_planes: unsupported type");
    }

    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        throw std::runtime_error(std::string("dense_q8_requant dequant_to_q8_planes: ") + cudaGetErrorString(e));
    }
}

void dequant_to_q8_planes_grp(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols,
                              int gsize, int8_t* codes_out, uint16_t* scales_t_out, void* stream) {
    if (gsize == 32) {
        dequant_to_q8_planes(ggml_type, blocks, row0, rows, cols, codes_out, scales_t_out, stream);
        return;
    }
    if (rows <= 0 || cols <= 0) return;
    if (!supported_type(ggml_type) || (gsize != 128 && gsize != 256) || (cols & 255) != 0 || row0 < 0 ||
        !blocks || !codes_out || !scales_t_out) {
        throw std::invalid_argument("dense_q8_requant dequant_to_q8_planes_grp: invalid type, gsize, shape, or pointer");
    }
    if (((reinterpret_cast<uintptr_t>(blocks) & 1u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(codes_out) & 3u) != 0u)) {
        throw std::invalid_argument("dense_q8_requant dequant_to_q8_planes_grp: unaligned buffer");
    }

    const int64_t rb = static_cast<int64_t>(row_bytes(ggml_type, cols));
    const int64_t ng = (gsize == 128) ? (cols >> 7) : (cols >> 8);
    const int64_t sc_ld = prefill_q8::scale_plane_ld(rows);
    const int64_t total_groups = sc_ld * ng;
    uint32_t ng_mul = 0u;
    int ng_shift = -1;
    compute_fast_div(ng, total_groups, ng_mul, ng_shift);
    const uint8_t* bp = static_cast<const uint8_t*>(blocks);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool aligned4 = is_aligned4_type(ggml_type) && ((reinterpret_cast<uintptr_t>(blocks) & 3u) == 0u);

    if (gsize == 128) {
        launch_dequant_grp<128>(ggml_type, aligned4, bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld,
                                codes_out, scales_t_out, st);
    } else {
        launch_dequant_grp<256>(ggml_type, aligned4, bp, rb, row0, rows, cols, ng, ng_mul, ng_shift, sc_ld,
                                codes_out, scales_t_out, st);
    }

    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        throw std::runtime_error(std::string("dense_q8_requant dequant_to_q8_planes_grp: ") + cudaGetErrorString(e));
    }
}

void preload_cubins_impl() noexcept {
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dequant_to_q8_planes_kernel<12, true>));
}

#endif  // STRATA_DENSE_Q8_REQUANT_CUDA

}  // namespace strata::poly::dense_q8_requant

namespace strata::poly::qwen4_preload_detail {
void preload_dense_q8_requant_cubins() noexcept { dense_q8_requant::preload_cubins_impl(); }
}  // namespace strata::poly::qwen4_preload_detail
