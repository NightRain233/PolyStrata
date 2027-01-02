// src/poly/tree_leviathan.cpp - Bilinear DFlash2 candidate scoring (BF16 & Q4_0), without-replacement
// proposal sampling, and F_0-measurable cross-lane adaptive PolyTreeSpec16 residual tree planner.
#include "tree_leviathan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if !defined(__SYCL_DEVICE_ONLY__) && \
    ((defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))) || \
     (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))))
#include <immintrin.h>
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace strata::poly {
namespace {

constexpr double kWorMinRemMass = 1e-7;
constexpr float kMinExpandGain = 0.01f;
constexpr float kContDecay = 0.90f;

inline float bf16_to_f32(uint16_t h) noexcept {
    const uint32_t u = static_cast<uint32_t>(h) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp = (h >> 10u) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            // Subnormal binary16: value = (-1)^s * frac * 2^-24.
            float v = static_cast<float>(frac) * (1.0f / 16777216.0f);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (frac << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline void prefetch_row(const void* ptr, size_t row_bytes) noexcept {
    const auto* p = static_cast<const char*>(ptr);
#if !defined(__SYCL_DEVICE_ONLY__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_prefetch(p, 0, 1);
    if (row_bytes > 64u) __builtin_prefetch(p + 64u, 0, 1);
    if (row_bytes > 128u) __builtin_prefetch(p + 128u, 0, 1);
    if (row_bytes > 192u) __builtin_prefetch(p + 192u, 0, 1);
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(p, _MM_HINT_T0);
    if (row_bytes > 64u) _mm_prefetch(p + 64u, _MM_HINT_T0);
    if (row_bytes > 128u) _mm_prefetch(p + 128u, _MM_HINT_T0);
    if (row_bytes > 192u) _mm_prefetch(p + 192u, _MM_HINT_T0);
#else
    (void) p;
    (void) row_bytes;
#endif
}

// Block-of-32 scalar fallback (decodes fp16 scale once per 32-elem Q4_0 block).
inline void pred_q4_mul_scalar(const uint8_t* __restrict pr, const float* __restrict hp,
                               float* __restrict vp, int n_blks) noexcept {
    for (int b = 0; b < n_blks; ++b) {
        const uint8_t* blk = pr + static_cast<size_t>(b) * 18u;
        const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8u);
        const float d = fp16_to_f32(d_bits);
        const int base = b << 5;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = blk[2 + j];
            vp[base + j] = (static_cast<float>(static_cast<int>(byte & 15u) - 8) * d) * hp[base + j];
            vp[base + 16 + j] = (static_cast<float>(static_cast<int>(byte >> 4u) - 8) * d) * hp[base + 16 + j];
        }
    }
}

inline float dot_q4_scalar(const uint8_t* __restrict sr, const float* __restrict vp, int n_blks) noexcept {
    float acc = 0.0f;
    for (int b = 0; b < n_blks; ++b) {
        const uint8_t* blk = sr + static_cast<size_t>(b) * 18u;
        const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8u);
        const float d = fp16_to_f32(d_bits);
        const int base = b << 5;
        float bsum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = blk[2 + j];
            bsum = std::fma(static_cast<float>(static_cast<int>(byte & 15u) - 8), vp[base + j], bsum);
            bsum = std::fma(static_cast<float>(static_cast<int>(byte >> 4u) - 8), vp[base + 16 + j], bsum);
        }
        acc = std::fma(d, bsum, acc);
    }
    return acc;
}

inline void pred_bf16_mul_scalar(const uint16_t* __restrict pr, const float* __restrict hp,
                                 float* __restrict vp, int rank) noexcept {
    for (int d = 0; d < rank; ++d) {
        vp[d] = bf16_to_f32(pr[d]) * hp[d];
    }
}

inline float dot_bf16_scalar(const uint16_t* __restrict sr, const float* __restrict vp, int rank) noexcept {
    float acc = 0.0f;
    for (int d = 0; d < rank; ++d) {
        acc = std::fma(bf16_to_f32(sr[d]), vp[d], acc);
    }
    return acc;
}

#if !defined(__SYCL_DEVICE_ONLY__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))

enum class SimdTier : uint8_t { kScalar = 0, kAvx2 = 1, kAvx512 = 2 };

SimdTier detect_x86_simd_tier() noexcept {
    static const SimdTier tier = []() noexcept -> SimdTier {
        __builtin_cpu_init();
        const bool has_avx2 =
            __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
        if (!has_avx2) return SimdTier::kScalar;
        const bool has_avx512 =
            __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
        return has_avx512 ? SimdTier::kAvx512 : SimdTier::kAvx2;
    }();
    return tier;
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")))
void pred_q4_mul_avx512(const uint8_t* __restrict pr, const float* __restrict hp,
                        float* __restrict vp, int n_blks) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i eight = _mm_set1_epi8(8);
    for (int b = 0; b < n_blks; ++b, pr += 18u, hp += 32, vp += 32) {
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, pr, sizeof(d_bits));
        const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(d_bits))));
        const __m512 vd = _mm512_set1_ps(d);
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + 2));
        const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(q, mask0f), eight);
        const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask0f), eight);
        const __m512 lo_f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8));
        const __m512 hi_f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8));
        _mm512_storeu_ps(vp + 0,  _mm512_mul_ps(_mm512_mul_ps(lo_f, vd), _mm512_loadu_ps(hp + 0)));
        _mm512_storeu_ps(vp + 16, _mm512_mul_ps(_mm512_mul_ps(hi_f, vd), _mm512_loadu_ps(hp + 16)));
    }
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")))
float dot_q4_avx512(const uint8_t* __restrict sr, const float* __restrict vp, int n_blks) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i eight = _mm_set1_epi8(8);
    __m512 vsum = _mm512_setzero_ps();
    for (int b = 0; b < n_blks; ++b, sr += 18u, vp += 32) {
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, sr, sizeof(d_bits));
        const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(d_bits))));
        const __m512 vd = _mm512_set1_ps(d);
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + 2));
        const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(q, mask0f), eight);
        const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask0f), eight);
        const __m512 lo_f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8));
        const __m512 hi_f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8));
        const __m512 prod = _mm512_fmadd_ps(hi_f, _mm512_loadu_ps(vp + 16),
                                            _mm512_mul_ps(lo_f, _mm512_loadu_ps(vp + 0)));
        vsum = _mm512_fmadd_ps(vd, prod, vsum);
    }
    return _mm512_reduce_add_ps(vsum);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")))
void pred_bf16_mul_avx512(const uint16_t* __restrict pr, const float* __restrict hp,
                          float* __restrict vp, int rank) noexcept {
    int d = 0;
    for (; d + 16 <= rank; d += 16) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pr + d));
        const __m512 wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
        _mm512_storeu_ps(vp + d, _mm512_mul_ps(wf, _mm512_loadu_ps(hp + d)));
    }
    for (; d < rank; ++d) {
        vp[d] = bf16_to_f32(pr[d]) * hp[d];
    }
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")))
float dot_bf16_avx512(const uint16_t* __restrict sr, const float* __restrict vp, int rank) noexcept {
    __m512 vsum0 = _mm512_setzero_ps();
    __m512 vsum1 = _mm512_setzero_ps();
    int d = 0;
    for (; d + 32 <= rank; d += 32) {
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sr + d));
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sr + d + 16));
        const __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(r0), 16));
        const __m512 w1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(r1), 16));
        vsum0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(vp + d), vsum0);
        vsum1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(vp + d + 16), vsum1);
    }
    for (; d + 16 <= rank; d += 16) {
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sr + d));
        const __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(r0), 16));
        vsum0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(vp + d), vsum0);
    }
    float acc = _mm512_reduce_add_ps(_mm512_add_ps(vsum0, vsum1));
    for (; d < rank; ++d) {
        acc = std::fma(bf16_to_f32(sr[d]), vp[d], acc);
    }
    return acc;
}

#endif

#if !defined(__SYCL_DEVICE_ONLY__) && \
    ((defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))) || \
     (defined(_MSC_VER) && defined(__AVX2__) && defined(__F16C__)))

#if defined(__GNUC__) || defined(__clang__)
#define STRATA_TL_AVX2_FN __attribute__((target("avx2,fma,f16c")))
#else
#define STRATA_TL_AVX2_FN
#endif

STRATA_TL_AVX2_FN
inline float hsum256_ps(__m256 v) noexcept {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(v), hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 0x55));
    return _mm_cvtss_f32(sum);
}

STRATA_TL_AVX2_FN
void pred_q4_mul_avx2(const uint8_t* __restrict pr, const float* __restrict hp,
                      float* __restrict vp, int n_blks) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i eight = _mm_set1_epi8(8);
    for (int b = 0; b < n_blks; ++b, pr += 18u, hp += 32, vp += 32) {
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, pr, sizeof(d_bits));
        const __m256 vd = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(d_bits))));
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + 2));
        const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(q, mask0f), eight);
        const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask0f), eight);
        const __m256 lo0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
        const __m256 lo1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
        const __m256 hi0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
        const __m256 hi1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));
        _mm256_storeu_ps(vp + 0,  _mm256_mul_ps(_mm256_mul_ps(lo0, vd), _mm256_loadu_ps(hp + 0)));
        _mm256_storeu_ps(vp + 8,  _mm256_mul_ps(_mm256_mul_ps(lo1, vd), _mm256_loadu_ps(hp + 8)));
        _mm256_storeu_ps(vp + 16, _mm256_mul_ps(_mm256_mul_ps(hi0, vd), _mm256_loadu_ps(hp + 16)));
        _mm256_storeu_ps(vp + 24, _mm256_mul_ps(_mm256_mul_ps(hi1, vd), _mm256_loadu_ps(hp + 24)));
    }
}

STRATA_TL_AVX2_FN
float dot_q4_avx2(const uint8_t* __restrict sr, const float* __restrict vp, int n_blks) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i eight = _mm_set1_epi8(8);
    __m256 vsum0 = _mm256_setzero_ps();
    __m256 vsum1 = _mm256_setzero_ps();
    for (int b = 0; b < n_blks; ++b, sr += 18u, vp += 32) {
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, sr, sizeof(d_bits));
        const __m256 vd = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(d_bits))));
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + 2));
        const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(q, mask0f), eight);
        const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask0f), eight);
        const __m256 lo0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
        const __m256 lo1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
        const __m256 hi0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
        const __m256 hi1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));
        const __m256 p0 = _mm256_fmadd_ps(hi0, _mm256_loadu_ps(vp + 16), _mm256_mul_ps(lo0, _mm256_loadu_ps(vp + 0)));
        const __m256 p1 = _mm256_fmadd_ps(hi1, _mm256_loadu_ps(vp + 24), _mm256_mul_ps(lo1, _mm256_loadu_ps(vp + 8)));
        vsum0 = _mm256_fmadd_ps(vd, p0, vsum0);
        vsum1 = _mm256_fmadd_ps(vd, p1, vsum1);
    }
    return hsum256_ps(_mm256_add_ps(vsum0, vsum1));
}

STRATA_TL_AVX2_FN
void pred_bf16_mul_avx2(const uint16_t* __restrict pr, const float* __restrict hp,
                        float* __restrict vp, int rank) noexcept {
    int d = 0;
    for (; d + 8 <= rank; d += 8) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + d));
        const __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
        _mm256_storeu_ps(vp + d, _mm256_mul_ps(wf, _mm256_loadu_ps(hp + d)));
    }
    for (; d < rank; ++d) {
        vp[d] = bf16_to_f32(pr[d]) * hp[d];
    }
}

STRATA_TL_AVX2_FN
float dot_bf16_avx2(const uint16_t* __restrict sr, const float* __restrict vp, int rank) noexcept {
    __m256 vsum0 = _mm256_setzero_ps();
    __m256 vsum1 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 16 <= rank; d += 16) {
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + d));
        const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + d + 8));
        const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(r0), 16));
        const __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(r1), 16));
        vsum0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(vp + d), vsum0);
        vsum1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(vp + d + 8), vsum1);
    }
    for (; d + 8 <= rank; d += 8) {
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + d));
        const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(r0), 16));
        vsum0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(vp + d), vsum0);
    }
    float acc = hsum256_ps(_mm256_add_ps(vsum0, vsum1));
    for (; d < rank; ++d) {
        acc = std::fma(bf16_to_f32(sr[d]), vp[d], acc);
    }
    return acc;
}

#undef STRATA_TL_AVX2_FN

#elif !defined(__SYCL_DEVICE_ONLY__) && defined(__aarch64__)

inline float neon_fp16_to_f32(uint16_t d_bits) noexcept {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__APPLE__)
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(d_bits))), 0);
#else
    return fp16_to_f32(d_bits);
#endif
}

inline void pred_q4_mul_neon(const uint8_t* __restrict pr, const float* __restrict hp,
                             float* __restrict vp, int n_blks) noexcept {
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const int8x16_t eight = vdupq_n_s8(8);
    for (int b = 0; b < n_blks; ++b, pr += 18u, hp += 32, vp += 32) {
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, pr, sizeof(d_bits));
        const float32x4_t vd = vdupq_n_f32(neon_fp16_to_f32(d_bits));
        const uint8x16_t q = vld1q_u8(pr + 2);
        const int8x16_t lo_i8 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask0f)), eight);
        const int8x16_t hi_i8 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), eight);
        const int16x8_t lo0 = vmovl_s8(vget_low_s8(lo_i8));
        const int16x8_t lo1 = vmovl_s8(vget_high_s8(lo_i8));
        const int16x8_t hi0 = vmovl_s8(vget_low_s8(hi_i8));
        const int16x8_t hi1 = vmovl_s8(vget_high_s8(hi_i8));
        vst1q_f32(vp + 0,  vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),  vd), vld1q_f32(hp + 0)));
        vst1q_f32(vp + 4,  vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vd), vld1q_f32(hp + 4)));
        vst1q_f32(vp + 8,  vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))),  vd), vld1q_f32(hp + 8)));
        vst1q_f32(vp + 12, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vd), vld1q_f32(hp + 12)));
        vst1q_f32(vp + 16, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),  vd), vld1q_f32(hp + 16)));
        vst1q_f32(vp + 20, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vd), vld1q_f32(hp + 20)));
        vst1q_f32(vp + 24, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))),  vd), vld1q_f32(hp + 24)));
        vst1q_f32(vp + 28, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vd), vld1q_f32(hp + 28)));
    }
}

inline float dot_q4_neon(const uint8_t* __restrict sr, const float* __restrict vp, int n_blks) noexcept {
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const int8x16_t eight = vdupq_n_s8(8);
    float32x4_t vsum0 = vdupq_n_f32(0.0f);
    float32x4_t vsum1 = vdupq_n_f32(0.0f);
    float32x4_t vsum2 = vdupq_n_f32(0.0f);
    float32x4_t vsum3 = vdupq_n_f32(0.0f);
    for (int b = 0; b < n_blks; ++b, sr += 18u, vp += 32) {
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, sr, sizeof(d_bits));
        const float d = neon_fp16_to_f32(d_bits);
        const uint8x16_t q = vld1q_u8(sr + 2);
        const int8x16_t lo_i8 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask0f)), eight);
        const int8x16_t hi_i8 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), eight);
        const int16x8_t lo0 = vmovl_s8(vget_low_s8(lo_i8));
        const int16x8_t lo1 = vmovl_s8(vget_high_s8(lo_i8));
        const int16x8_t hi0 = vmovl_s8(vget_low_s8(hi_i8));
        const int16x8_t hi1 = vmovl_s8(vget_high_s8(hi_i8));
        const float32x4_t p0 = vfmaq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),  vld1q_f32(vp + 0)),
                                         vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),  vld1q_f32(vp + 16));
        const float32x4_t p1 = vfmaq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vld1q_f32(vp + 4)),
                                         vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vld1q_f32(vp + 20));
        const float32x4_t p2 = vfmaq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))),  vld1q_f32(vp + 8)),
                                         vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))),  vld1q_f32(vp + 24));
        const float32x4_t p3 = vfmaq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vld1q_f32(vp + 12)),
                                         vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vld1q_f32(vp + 28));
        vsum0 = vfmaq_n_f32(vsum0, p0, d);
        vsum1 = vfmaq_n_f32(vsum1, p1, d);
        vsum2 = vfmaq_n_f32(vsum2, p2, d);
        vsum3 = vfmaq_n_f32(vsum3, p3, d);
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(vsum0, vsum1), vaddq_f32(vsum2, vsum3)));
}

inline void pred_bf16_mul_neon(const uint16_t* __restrict pr, const float* __restrict hp,
                               float* __restrict vp, int rank) noexcept {
    int d = 0;
    for (; d + 8 <= rank; d += 8) {
        const uint16x8_t raw = vld1q_u16(pr + d);
        const float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
        const float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(raw), 16));
        vst1q_f32(vp + d,     vmulq_f32(w0, vld1q_f32(hp + d)));
        vst1q_f32(vp + d + 4, vmulq_f32(w1, vld1q_f32(hp + d + 4)));
    }
    for (; d < rank; ++d) {
        vp[d] = bf16_to_f32(pr[d]) * hp[d];
    }
}

inline float dot_bf16_neon(const uint16_t* __restrict sr, const float* __restrict vp, int rank) noexcept {
    float32x4_t vsum0 = vdupq_n_f32(0.0f);
    float32x4_t vsum1 = vdupq_n_f32(0.0f);
    int d = 0;
    for (; d + 8 <= rank; d += 8) {
        const uint16x8_t raw = vld1q_u16(sr + d);
        const float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
        const float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(raw), 16));
        vsum0 = vfmaq_f32(vsum0, w0, vld1q_f32(vp + d));
        vsum1 = vfmaq_f32(vsum1, w1, vld1q_f32(vp + d + 4));
    }
    float acc = vaddvq_f32(vaddq_f32(vsum0, vsum1));
    for (; d < rank; ++d) {
        acc = std::fma(bf16_to_f32(sr[d]), vp[d], acc);
    }
    return acc;
}

#endif

struct NormalizedDist {
    int32_t ids[16]{};
    double p[16]{};
    int n = 0;
};

inline bool normalize_proposal(const int32_t* raw_ids, const float* raw_p, int raw_n,
                               NormalizedDist& out) noexcept {
    out.n = 0;
    if (!raw_ids || !raw_p || raw_n <= 0) return false;
    const int lim = std::min(raw_n, 16);
    double sum = 0.0;
    for (int j = 0; j < lim; ++j) {
        const int32_t id = raw_ids[j];
        const float qp = raw_p[j];
        if (id < 0 || !(qp > 0.0f) || !std::isfinite(qp)) continue;
        sum += static_cast<double>(qp);
        int at = -1;
        for (int k = 0; k < out.n; ++k) {
            if (out.ids[k] == id) {
                at = k;
                break;
            }
        }
        if (at >= 0) {
            out.p[at] += static_cast<double>(qp);
        } else if (out.n < 16) {
            out.ids[out.n] = id;
            out.p[out.n] = static_cast<double>(qp);
            ++out.n;
        }
    }
    if (!(sum > 0.0) || !std::isfinite(sum) || out.n <= 0) {
        out.n = 0;
        return false;
    }
    const double inv = 1.0 / sum;
    for (int k = 0; k < out.n; ++k) out.p[k] *= inv;
    return true;
}

inline void fill_onehot_proposal(int32_t tok, TreeNodeProposal& out) noexcept {
    out = TreeNodeProposal{};
    if (tok >= 0) {
        out.q_ids[0] = tok;
        out.q_p[0] = 1.0f;
        out.q_n = 1;
    }
}

inline void copy_norm_to_proposal(const NormalizedDist& d, TreeNodeProposal& out) noexcept {
    out = TreeNodeProposal{};
    out.q_n = d.n;
    for (int k = 0; k < d.n; ++k) {
        out.q_ids[k] = d.ids[k];
        out.q_p[k] = static_cast<float>(d.p[k]);
    }
}

inline float dist_collision_prob(const NormalizedDist& d) noexcept {
    double s = 0.0;
    for (int i = 0; i < d.n; ++i) s += d.p[i] * d.p[i];
    return static_cast<float>(s);
}

inline float lookup_prob(const NormalizedDist& d, int32_t tok) noexcept {
    for (int k = 0; k < d.n; ++k) {
        if (d.ids[k] == tok) return static_cast<float>(d.p[k]);
    }
    return 0.0f;
}

// Compute remaining mass S and top-1 renormalized probability of `d` excluding `excluded[0..n_excl-1]`,
// without consuming RNG (purely F_0-measurable).
inline bool wor_stats(const NormalizedDist& d, const int32_t* excluded, int n_excl,
                      float& rem_mass_out, float& top1_wor_out) noexcept {
    double rem_sum = 0.0;
    double max_p = 0.0;
    for (int k = 0; k < d.n; ++k) {
        bool skip = false;
        for (int e = 0; e < n_excl; ++e) {
            if (d.ids[k] == excluded[e]) {
                skip = true;
                break;
            }
        }
        if (skip) continue;
        rem_sum += d.p[k];
        if (d.p[k] > max_p) max_p = d.p[k];
    }
    if (!(rem_sum > kWorMinRemMass) || !std::isfinite(rem_sum)) {
        rem_mass_out = 0.0f;
        top1_wor_out = 0.0f;
        return false;
    }
    rem_mass_out = static_cast<float>(rem_sum);
    top1_wor_out = static_cast<float>(max_p / rem_sum);
    return true;
}

inline float top1_prob(const TreeNodeProposal& prop) noexcept {
    float mx = 0.0f;
    const int lim = std::min(prop.q_n, 16);
    for (int k = 0; k < lim; ++k) {
        if (std::isfinite(prop.q_p[k]) && prop.q_p[k] > mx) mx = prop.q_p[k];
    }
    return mx;
}

inline bool sample_from_proposal(const TreeNodeProposal& prop, std::mt19937_64& rng,
                                 int32_t& tok_out) noexcept {
    NormalizedDist nd{};
    if (!normalize_proposal(prop.q_ids, prop.q_p, prop.q_n, nd)) return false;
    const double u = std::generate_canonical<double, 53>(rng);
    double cum = 0.0;
    int last_pos = 0;
    for (int k = 0; k < nd.n; ++k) {
        if (nd.p[k] > 0.0) {
            last_pos = k;
            cum += nd.p[k];
            if (u < cum) {
                tok_out = nd.ids[k];
                return true;
            }
        }
    }
    tok_out = nd.ids[last_pos];
    return true;
}

enum class ExpandKind : uint8_t {
    kSpine = 0,
    kR2_0 = 1,
    kR2_1 = 2,
    kR2_2 = 3,
    kD1_0 = 4,
    kD1_1 = 5,
    kR3_0 = 6,
    kR3_1 = 7,
    kD1_3 = 8,
};

struct SlotBuildState {
    int spine_n = 1;
    int cur_n = 1;
    int max_nodes = 1;
    int max_depth = 0;
    int elig_idx = -1;
    float draw_temp = 0.0f;
    std::mt19937_64* rng = nullptr;

    const int32_t* main_toks = nullptr;
    int nd_clamped = 0;
    NormalizedDist q_step[7]{};
    bool has_q_step[7]{};
    float a_step[7]{};
    int spine_node_idx[8]{};
    int spine_cur = 1;
    int last_spine_node = 0;
    float spine_surv = 1.0f;

    int8_t raw_par[16]{};
    int32_t raw_tok[16]{};
    TreeNodeProposal raw_prop[16]{};

    NormalizedDist q0{};
    NormalizedDist q1{};
    bool has_q0 = false;
    bool has_q1 = false;
    float q0_main = 1.0f;
    float q1_main = 1.0f;

    // Added branch raw node indices (-1 = not yet added)
    int idx_r2_0 = -1;
    int idx_r2_1 = -1;
    int idx_r2_2 = -1;
    int idx_d1_0 = -1;
    int idx_d1_1 = -1;
    int idx_r3_0 = -1;
    int idx_r3_1 = -1;
    int idx_d1_3 = -1;

    // Gains recorded when parent node is added
    float gain_r2_0 = 0.0f;
    float gain_r2_1 = 0.0f;
    float gain_d1_0 = 0.0f;
    float gain_r3_0 = 0.0f;

    // Cached continuation distributions (computed strictly from already-selected parent token,
    // before sampling the child token itself -> 100% filtration-exact!)
    bool tried_r2_1 = false, have_r2_1 = false;
    TreeNodeProposal prop_r2_1{};
    float cand_gain_r2_1 = 0.0f;

    bool tried_r2_2 = false, have_r2_2 = false;
    TreeNodeProposal prop_r2_2{};
    float cand_gain_r2_2 = 0.0f;

    bool tried_d1_1 = false, have_d1_1 = false;
    TreeNodeProposal prop_d1_1{};
    float cand_gain_d1_1 = 0.0f;

    bool tried_r3_1 = false, have_r3_1 = false;
    TreeNodeProposal prop_r3_1{};
    float cand_gain_r3_1 = 0.0f;
};

}  // namespace

bool score_df2_bilinear_row(const Df2BatchSelectorView& view, int req_idx, int step_i,
                            int32_t prev_tok, float draw_temp, TreeNodeProposal& out_prop) noexcept {
    out_prop = TreeNodeProposal{};
    if (!view.valid_for(req_idx, step_i)) return false;
    if (prev_tok < 0 || prev_tok >= view.vocab_size) return false;

    const int rank = view.rank;
    const int top_k = view.top_k;
    const size_t row_idx = static_cast<size_t>(req_idx) * static_cast<size_t>(view.stride_d) +
                           static_cast<size_t>(step_i);
    const float* hp = view.hsel + row_idx * static_cast<size_t>(rank);
    const float* unary = view.topval + row_idx * static_cast<size_t>(top_k);
    const int32_t* tok = view.toptok + row_idx * static_cast<size_t>(top_k);

    float vp_stack[512];
    std::vector<float> vp_heap;
    float* vp = vp_stack;
    if (rank > 512) {
        vp_heap.resize(static_cast<size_t>(rank));
        vp = vp_heap.data();
    }

    const int n_blks = rank >> 5;
    const size_t q4_row_bytes = view.cb_q4 ? (static_cast<size_t>(n_blks) * 18u) : 0u;
    const size_t bf16_row_bytes = static_cast<size_t>(rank) * sizeof(uint16_t);
    const uint8_t* succ_u8 = static_cast<const uint8_t*>(view.succ_cb);
    const uint16_t* succ_u16 = static_cast<const uint16_t*>(view.succ_cb);

    // Prefetch first two candidate successor rows while computing pred_cb * hsel.
    for (int pf = 0; pf < std::min(top_k, 2); ++pf) {
        const int32_t pt = tok[pf];
        if (pt >= 0 && pt < view.vocab_size) {
            if (view.cb_q4) {
                prefetch_row(succ_u8 + static_cast<size_t>(pt) * q4_row_bytes, q4_row_bytes);
            } else {
                prefetch_row(succ_u16 + static_cast<size_t>(pt) * static_cast<size_t>(rank), bf16_row_bytes);
            }
        }
    }

#if !defined(__SYCL_DEVICE_ONLY__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const SimdTier simd = detect_x86_simd_tier();
#endif

    if (view.cb_q4) {
        const uint8_t* pr = static_cast<const uint8_t*>(view.pred_cb) + static_cast<size_t>(prev_tok) * q4_row_bytes;
#if !defined(__SYCL_DEVICE_ONLY__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (simd == SimdTier::kAvx512) {
            pred_q4_mul_avx512(pr, hp, vp, n_blks);
        } else if (simd == SimdTier::kAvx2) {
            pred_q4_mul_avx2(pr, hp, vp, n_blks);
        } else {
            pred_q4_mul_scalar(pr, hp, vp, n_blks);
        }
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(_MSC_VER) && defined(__AVX2__) && defined(__F16C__)
        pred_q4_mul_avx2(pr, hp, vp, n_blks);
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(__aarch64__)
        pred_q4_mul_neon(pr, hp, vp, n_blks);
#else
        pred_q4_mul_scalar(pr, hp, vp, n_blks);
#endif
    } else {
        const uint16_t* pr = static_cast<const uint16_t*>(view.pred_cb) +
                             static_cast<size_t>(prev_tok) * static_cast<size_t>(rank);
#if !defined(__SYCL_DEVICE_ONLY__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (simd == SimdTier::kAvx512) {
            pred_bf16_mul_avx512(pr, hp, vp, rank);
        } else if (simd == SimdTier::kAvx2) {
            pred_bf16_mul_avx2(pr, hp, vp, rank);
        } else {
            pred_bf16_mul_scalar(pr, hp, vp, rank);
        }
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(_MSC_VER) && defined(__AVX2__) && defined(__F16C__)
        pred_bf16_mul_avx2(pr, hp, vp, rank);
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(__aarch64__)
        pred_bf16_mul_neon(pr, hp, vp, rank);
#else
        pred_bf16_mul_scalar(pr, hp, vp, rank);
#endif
    }

    float sc[16];
    int bj = -1;
    float bv = -std::numeric_limits<float>::infinity();

    for (int j = 0; j < top_k; ++j) {
        if (j + 2 < top_k) {
            const int32_t pt = tok[j + 2];
            if (pt >= 0 && pt < view.vocab_size) {
                if (view.cb_q4) {
                    prefetch_row(succ_u8 + static_cast<size_t>(pt) * q4_row_bytes, q4_row_bytes);
                } else {
                    prefetch_row(succ_u16 + static_cast<size_t>(pt) * static_cast<size_t>(rank), bf16_row_bytes);
                }
            }
        }
        const int32_t t = tok[j];
        const bool valid = (t >= 0 && t < view.vocab_size);
        if (!valid) {
            sc[j] = -std::numeric_limits<float>::infinity();
            continue;
        }
        float acc = 0.0f;
        if (view.cb_q4) {
            const uint8_t* sr = succ_u8 + static_cast<size_t>(t) * q4_row_bytes;
#if !defined(__SYCL_DEVICE_ONLY__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (simd == SimdTier::kAvx512) {
                acc = dot_q4_avx512(sr, vp, n_blks);
            } else if (simd == SimdTier::kAvx2) {
                acc = dot_q4_avx2(sr, vp, n_blks);
            } else {
                acc = dot_q4_scalar(sr, vp, n_blks);
            }
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(_MSC_VER) && defined(__AVX2__) && defined(__F16C__)
            acc = dot_q4_avx2(sr, vp, n_blks);
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(__aarch64__)
            acc = dot_q4_neon(sr, vp, n_blks);
#else
            acc = dot_q4_scalar(sr, vp, n_blks);
#endif
        } else {
            const uint16_t* sr = succ_u16 + static_cast<size_t>(t) * static_cast<size_t>(rank);
#if !defined(__SYCL_DEVICE_ONLY__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (simd == SimdTier::kAvx512) {
                acc = dot_bf16_avx512(sr, vp, rank);
            } else if (simd == SimdTier::kAvx2) {
                acc = dot_bf16_avx2(sr, vp, rank);
            } else {
                acc = dot_bf16_scalar(sr, vp, rank);
            }
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(_MSC_VER) && defined(__AVX2__) && defined(__F16C__)
            acc = dot_bf16_avx2(sr, vp, rank);
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(__aarch64__)
            acc = dot_bf16_neon(sr, vp, rank);
#else
            acc = dot_bf16_scalar(sr, vp, rank);
#endif
        }
        float s = unary[j] * view.out_mult + acc;
        if (view.softcap > 0.0f) {
            s = view.softcap * std::tanh(s / view.softcap);
        }
        sc[j] = s;
        if (std::isfinite(s) && (bj < 0 || s > bv || (s == bv && t < tok[bj]))) {
            bv = s;
            bj = j;
        }
    }

    if (bj < 0 || !std::isfinite(bv)) return false;

    out_prop.q_n = top_k;
    for (int j = 0; j < top_k; ++j) out_prop.q_ids[j] = tok[j];

    if (draw_temp > 0.0f && std::isfinite(draw_temp)) {
        const double inv_t = 1.0 / static_cast<double>(draw_temp);
        double qw[16]{};
        double zt = 0.0;
        for (int j = 0; j < top_k; ++j) {
            if (!std::isfinite(sc[j])) {
                qw[j] = 0.0;
            } else {
                const double e = (sc[j] == bv) ? 1.0 : std::exp((static_cast<double>(sc[j]) - static_cast<double>(bv)) * inv_t);
                qw[j] = std::isfinite(e) ? e : 0.0;
            }
            zt += qw[j];
        }
        if (zt > 0.0 && std::isfinite(zt)) {
            const double inv_zt = 1.0 / zt;
            for (int j = 0; j < top_k; ++j) out_prop.q_p[j] = static_cast<float>(qw[j] * inv_zt);
            return true;
        }
    }

    for (int j = 0; j < top_k; ++j) out_prop.q_p[j] = (j == bj) ? 1.0f : 0.0f;
    return true;
}

bool sample_wor_distribution(const int32_t* base_ids, const float* base_p, int base_n,
                             const int32_t* excluded, int n_excl,
                             std::mt19937_64& rng,
                             int32_t& tok_out, TreeNodeProposal& out_prop) noexcept {
    out_prop = TreeNodeProposal{};
    NormalizedDist norm{};
    if (!normalize_proposal(base_ids, base_p, base_n, norm)) return false;

    int32_t rem_ids[16]{};
    double rem_p[16]{};
    int rem_n = 0;
    double rem_sum = 0.0;
    for (int k = 0; k < norm.n; ++k) {
        bool skip = false;
        for (int e = 0; e < n_excl; ++e) {
            if (excluded && norm.ids[k] == excluded[e]) {
                skip = true;
                break;
            }
        }
        if (skip) continue;
        rem_ids[rem_n] = norm.ids[k];
        rem_p[rem_n] = norm.p[k];
        rem_sum += norm.p[k];
        ++rem_n;
    }

    if (rem_n <= 0 || !(rem_sum > kWorMinRemMass) || !std::isfinite(rem_sum)) return false;

    const double inv_s = 1.0 / rem_sum;
    out_prop.q_n = rem_n;
    for (int k = 0; k < rem_n; ++k) {
        rem_p[k] *= inv_s;
        out_prop.q_ids[k] = rem_ids[k];
        out_prop.q_p[k] = static_cast<float>(rem_p[k]);
    }

    const double u = std::generate_canonical<double, 53>(rng);
    double cum = 0.0;
    int last_pos = 0;
    for (int k = 0; k < rem_n; ++k) {
        if (rem_p[k] > 0.0) {
            last_pos = k;
            cum += rem_p[k];
            if (u < cum) {
                tok_out = rem_ids[k];
                return true;
            }
        }
    }
    tok_out = rem_ids[last_pos];
    return true;
}

int build_batch_residual_trees16(const ResidualTree16LaneInput* lanes, int n_act,
                                 const Df2BatchSelectorView* sel_view, int r_target,
                                 std::vector<ResidualTree16Slot>& out_slots,
                                 int slot_budget,
                                 int xlane_max_m) {
    out_slots.clear();
    if (!lanes || n_act <= 0) return 0;
    out_slots.resize(static_cast<size_t>(n_act));

    std::vector<SlotBuildState> st(static_cast<size_t>(n_act));

    auto ensure_cont = [&](SlotBuildState& s, int step_i, int32_t prev_tok, float parent_gain,
                           bool& tried, bool& have, TreeNodeProposal& prop, float& cand_gain) {
        if (tried) return;
        tried = true;
        have = false;
        cand_gain = 0.0f;
        if (!sel_view || s.elig_idx < 0 || s.rng == nullptr || !(s.draw_temp > 0.0f)) return;
        if (!sel_view->valid_for(s.elig_idx, step_i)) return;
        if (!score_df2_bilinear_row(*sel_view, s.elig_idx, step_i, prev_tok, s.draw_temp, prop)) return;
        const float t1 = top1_prob(prop);
        if (!(t1 > 0.0f)) return;
        have = true;
        cand_gain = parent_gain * (kContDecay * t1);
    };

    if (slot_budget >= 4 && slot_budget <= 8) {
        auto init_fixed_slot = [&](int i, int cap_i, bool add_spine1) {
            const auto& in = lanes[i];
            auto& s = st[static_cast<size_t>(i)];
            s.max_nodes = cap_i;
            s.max_depth = std::clamp(in.max_depth_cap, 0, 7);
            s.main_toks = in.main_toks;
            s.nd_clamped = (in.main_toks != nullptr) ? std::clamp(in.nd, 0, 7) : 0;
            s.elig_idx = in.elig_idx;
            s.draw_temp = (std::isfinite(in.draw_temp) && in.draw_temp > 0.0f) ? in.draw_temp : 0.0f;
            s.rng = in.rng;

            for (int k = 0; k < 16; ++k) s.raw_par[k] = -1;
            s.raw_par[0] = -1;
            s.raw_tok[0] = in.anchor;
            s.raw_prop[0] = TreeNodeProposal{};

            const int qk = std::clamp(in.q_stride_k, 1, 16);
            for (int j = 0; j < s.nd_clamped; ++j) {
                if (in.main_q_ids && in.main_q_p &&
                    normalize_proposal(in.main_q_ids + static_cast<size_t>(j) * static_cast<size_t>(qk),
                                       in.main_q_p + static_cast<size_t>(j) * static_cast<size_t>(qk), qk,
                                       s.q_step[j])) {
                    s.has_q_step[j] = true;
                }
                // F_{j-1}-measurable prior acceptance proxy: E_{X~q_j}[q_j(X)] = sum q_j(x)^2,
                // strictly independent of realized in.main_toks[j] so spine inclusion never leaks.
                const float q_prior = s.has_q_step[j] ? dist_collision_prob(s.q_step[j]) : 1.0f;
                const float clamped_q = std::clamp(q_prior, 0.05f, 0.96f);
                s.a_step[j] = (j == 0) ? std::clamp(0.54f + 0.38f * clamped_q, 0.56f, 0.92f)
                                       : std::clamp(0.46f + 0.42f * clamped_q, 0.48f, 0.88f);
                if (j == 0 && s.has_q_step[0]) {
                    s.q0 = s.q_step[0];
                    s.has_q0 = true;
                    s.q0_main = lookup_prob(s.q_step[0], in.main_toks[0]);
                } else if (j == 1 && s.has_q_step[1]) {
                    s.q1 = s.q_step[1];
                    s.has_q1 = true;
                    s.q1_main = 0.0f;
                }
            }

            for (int k = 0; k < 8; ++k) s.spine_node_idx[k] = -1;
            s.spine_node_idx[0] = 0;
            s.spine_cur = 1;
            s.last_spine_node = 0;
            s.spine_surv = 1.0f;
            s.cur_n = 1;
            if (add_spine1 && s.nd_clamped >= 1 && cap_i >= 2 && s.max_depth >= 1) {
                s.raw_par[1] = 0;
                s.raw_tok[1] = in.main_toks[0];
                if (s.has_q_step[0]) copy_norm_to_proposal(s.q_step[0], s.raw_prop[1]);
                else fill_onehot_proposal(s.raw_tok[1], s.raw_prop[1]);
                s.spine_node_idx[1] = 1;
                s.last_spine_node = 1;
                s.spine_cur = 2;
                s.spine_surv = s.a_step[0];
                s.cur_n = 2;
            }
        };

        auto eval_slot = [&](SlotBuildState& s, ExpandKind& best_kind, float& best_gain) -> bool {
            best_kind = ExpandKind::kSpine;
            best_gain = 0.0f;
            bool found = false;

            auto consider = [&](ExpandKind kind, float g) {
                if (g > 0.0f && (!found || g > best_gain)) {
                    found = true;
                    best_gain = g;
                    best_kind = kind;
                }
            };

            // 1. Next spine extension (k = spine_cur, depth = k)
            if (s.spine_cur >= 2 && s.spine_cur <= s.nd_clamped && s.spine_cur <= 7 &&
                s.spine_cur <= s.max_depth) {
                consider(ExpandKind::kSpine, s.spine_surv * s.a_step[s.spine_cur - 1]);
            }

            if (s.rng != nullptr) {
                // 2. R2_0 / R2_1 / R2_2
                if (s.idx_r2_0 < 0) {
                    if (s.spine_cur >= 2 && s.has_q0 && s.max_depth >= 1) {
                        const int32_t excl[1] = {s.raw_tok[1]};
                        float rem1 = 0.0f, top1_w = 0.0f;
                        if (wor_stats(s.q0, excl, 1, rem1, top1_w)) {
                            consider(ExpandKind::kR2_0, (1.0f - s.a_step[0]) * top1_w);
                        }
                    }
                } else if (s.idx_r2_1 < 0 && s.max_depth >= 2) {
                    ensure_cont(s, 1, s.raw_tok[s.idx_r2_0], s.gain_r2_0,
                                s.tried_r2_1, s.have_r2_1, s.prop_r2_1, s.cand_gain_r2_1);
                    if (s.have_r2_1) consider(ExpandKind::kR2_1, s.cand_gain_r2_1);
                } else if (s.idx_r2_1 >= 0 && s.idx_r2_2 < 0 && s.max_depth >= 3) {
                    ensure_cont(s, 2, s.raw_tok[s.idx_r2_1], s.gain_r2_1,
                                s.tried_r2_2, s.have_r2_2, s.prop_r2_2, s.cand_gain_r2_2);
                    if (s.have_r2_2) consider(ExpandKind::kR2_2, s.cand_gain_r2_2);
                }

                // 3. D1_0 / D1_1 (requires spine_cur >= 3 so spine_node_idx[2] already precedes D1_0)
                if (s.idx_d1_0 < 0) {
                    if (s.spine_cur >= 3 && s.has_q1 && s.max_depth >= 2) {
                        const int32_t excl[1] = {s.raw_tok[s.spine_node_idx[2]]};
                        float rem1 = 0.0f, top1_w = 0.0f;
                        if (wor_stats(s.q1, excl, 1, rem1, top1_w)) {
                            consider(ExpandKind::kD1_0, s.a_step[0] * (1.0f - s.a_step[1]) * top1_w);
                        }
                    }
                } else if (s.idx_d1_1 < 0 && s.max_depth >= 3) {
                    ensure_cont(s, 2, s.raw_tok[s.idx_d1_0], s.gain_d1_0,
                                s.tried_d1_1, s.have_d1_1, s.prop_d1_1, s.cand_gain_d1_1);
                    if (s.have_d1_1) consider(ExpandKind::kD1_1, s.cand_gain_d1_1);
                }

                // 4. R3_0 / R3_1 (requires R2_0 chosen)
                if (s.idx_r2_0 >= 0) {
                    if (s.idx_r3_0 < 0 && s.has_q0 && s.max_depth >= 1) {
                        const int32_t excl[2] = {s.raw_tok[1], s.raw_tok[s.idx_r2_0]};
                        float rem2 = 0.0f, top1_w = 0.0f;
                        if (wor_stats(s.q0, excl, 2, rem2, top1_w)) {
                            const float rem1 = std::max(1.0f - s.q0_main, 1e-4f);
                            consider(ExpandKind::kR3_0,
                                     (1.0f - s.a_step[0]) * std::min(1.0f, rem2 / rem1) * top1_w);
                        }
                    } else if (s.idx_r3_0 >= 0 && s.idx_r3_1 < 0 && s.max_depth >= 2) {
                        ensure_cont(s, 1, s.raw_tok[s.idx_r3_0], s.gain_r3_0,
                                    s.tried_r3_1, s.have_r3_1, s.prop_r3_1, s.cand_gain_r3_1);
                        if (s.have_r3_1) consider(ExpandKind::kR3_1, s.cand_gain_r3_1);
                    }
                }

                // 5. D1_3 (requires D1_0 chosen)
                if (s.idx_d1_0 >= 0 && s.idx_d1_3 < 0 && s.spine_cur >= 3 && s.has_q1 && s.max_depth >= 2) {
                    const int32_t excl[2] = {s.raw_tok[s.spine_node_idx[2]], s.raw_tok[s.idx_d1_0]};
                    float rem2 = 0.0f, top1_w = 0.0f;
                    if (wor_stats(s.q1, excl, 2, rem2, top1_w)) {
                        const float rem1 = std::max(1.0f - s.q1_main, 1e-4f);
                        consider(ExpandKind::kD1_3,
                                 s.a_step[0] * (1.0f - s.a_step[1]) * std::min(1.0f, rem2 / rem1) * top1_w);
                    }
                }
            }
            return found;
        };

        auto apply_expand = [&](SlotBuildState& s, ExpandKind kind, float gain) -> bool {
            const int u = s.cur_n;
            switch (kind) {
                case ExpandKind::kSpine: {
                    const int j = s.spine_cur - 1;
                    s.raw_par[u] = static_cast<int8_t>(s.last_spine_node);
                    s.raw_tok[u] = s.main_toks[j];
                    if (s.has_q_step[j]) copy_norm_to_proposal(s.q_step[j], s.raw_prop[u]);
                    else fill_onehot_proposal(s.raw_tok[u], s.raw_prop[u]);
                    if (j == 1 && s.has_q1) s.q1_main = lookup_prob(s.q1, s.raw_tok[u]);
                    s.spine_node_idx[s.spine_cur] = u;
                    s.last_spine_node = u;
                    s.spine_surv *= s.a_step[j];
                    ++s.spine_cur;
                    return true;
                }
                case ExpandKind::kR2_0: {
                    const int32_t excl[1] = {s.raw_tok[1]};
                    int32_t tok = -1;
                    TreeNodeProposal prop{}, q0_prop{};
                    copy_norm_to_proposal(s.q0, q0_prop);
                    if (sample_wor_distribution(q0_prop.q_ids, q0_prop.q_p, q0_prop.q_n, excl, 1, *s.rng, tok,
                                                prop)) {
                        s.raw_par[u] = 0;
                        s.raw_tok[u] = tok;
                        s.raw_prop[u] = prop;
                        s.idx_r2_0 = u;
                        s.gain_r2_0 = gain;
                        return true;
                    }
                    return false;
                }
                case ExpandKind::kR2_1: {
                    int32_t tok = -1;
                    if (sample_from_proposal(s.prop_r2_1, *s.rng, tok)) {
                        s.raw_par[u] = static_cast<int8_t>(s.idx_r2_0);
                        s.raw_tok[u] = tok;
                        s.raw_prop[u] = s.prop_r2_1;
                        s.idx_r2_1 = u;
                        s.gain_r2_1 = gain;
                        return true;
                    }
                    return false;
                }
                case ExpandKind::kR2_2: {
                    int32_t tok = -1;
                    if (sample_from_proposal(s.prop_r2_2, *s.rng, tok)) {
                        s.raw_par[u] = static_cast<int8_t>(s.idx_r2_1);
                        s.raw_tok[u] = tok;
                        s.raw_prop[u] = s.prop_r2_2;
                        s.idx_r2_2 = u;
                        return true;
                    }
                    return false;
                }
                case ExpandKind::kD1_0: {
                    const int32_t excl[1] = {s.raw_tok[s.spine_node_idx[2]]};
                    int32_t tok = -1;
                    TreeNodeProposal prop{}, q1_prop{};
                    copy_norm_to_proposal(s.q1, q1_prop);
                    if (sample_wor_distribution(q1_prop.q_ids, q1_prop.q_p, q1_prop.q_n, excl, 1, *s.rng, tok,
                                                prop)) {
                        s.raw_par[u] = static_cast<int8_t>(s.spine_node_idx[1]);
                        s.raw_tok[u] = tok;
                        s.raw_prop[u] = prop;
                        s.idx_d1_0 = u;
                        s.gain_d1_0 = gain;
                        return true;
                    }
                    return false;
                }
                case ExpandKind::kD1_1: {
                    int32_t tok = -1;
                    if (sample_from_proposal(s.prop_d1_1, *s.rng, tok)) {
                        s.raw_par[u] = static_cast<int8_t>(s.idx_d1_0);
                        s.raw_tok[u] = tok;
                        s.raw_prop[u] = s.prop_d1_1;
                        s.idx_d1_1 = u;
                        return true;
                    }
                    return false;
                }
                case ExpandKind::kR3_0: {
                    const int32_t excl[2] = {s.raw_tok[1], s.raw_tok[s.idx_r2_0]};
                    int32_t tok = -1;
                    TreeNodeProposal prop{}, q0_prop{};
                    copy_norm_to_proposal(s.q0, q0_prop);
                    if (sample_wor_distribution(q0_prop.q_ids, q0_prop.q_p, q0_prop.q_n, excl, 2, *s.rng, tok,
                                                prop)) {
                        s.raw_par[u] = 0;
                        s.raw_tok[u] = tok;
                        s.raw_prop[u] = prop;
                        s.idx_r3_0 = u;
                        s.gain_r3_0 = gain;
                        return true;
                    }
                    return false;
                }
                case ExpandKind::kR3_1: {
                    int32_t tok = -1;
                    if (sample_from_proposal(s.prop_r3_1, *s.rng, tok)) {
                        s.raw_par[u] = static_cast<int8_t>(s.idx_r3_0);
                        s.raw_tok[u] = tok;
                        s.raw_prop[u] = s.prop_r3_1;
                        s.idx_r3_1 = u;
                        return true;
                    }
                    return false;
                }
                case ExpandKind::kD1_3: {
                    const int32_t excl[2] = {s.raw_tok[s.spine_node_idx[2]], s.raw_tok[s.idx_d1_0]};
                    int32_t tok = -1;
                    TreeNodeProposal prop{}, q1_prop{};
                    copy_norm_to_proposal(s.q1, q1_prop);
                    if (sample_wor_distribution(q1_prop.q_ids, q1_prop.q_p, q1_prop.q_n, excl, 2, *s.rng, tok,
                                                prop)) {
                        s.raw_par[u] = static_cast<int8_t>(s.spine_node_idx[1]);
                        s.raw_tok[u] = tok;
                        s.raw_prop[u] = prop;
                        s.idx_d1_3 = u;
                        return true;
                    }
                    return false;
                }
            }
            return false;
        };

        const bool use_xlane = (xlane_max_m > slot_budget && xlane_max_m <= 8 && n_act >= 2);
        if (use_xlane) {
            // Fixed-R cross-lane waterfill: bring every slot up to min(min_m, s.max_nodes), then
            // allocate remaining rows globally by highest F_{j-1}-measurable marginal gain up to xlane_max_m.
            const int total_budget = std::min((r_target > 0) ? r_target : (slot_budget * n_act), 64);
            const int min_m = std::clamp(slot_budget - 1, 2, slot_budget);
            const int max_m = std::min(xlane_max_m, 8);
            int total_used = n_act;
            for (int i = 0; i < n_act; ++i) {
                const int cap_i = std::min(max_m, std::clamp(lanes[i].max_nodes_cap, 1, PolyTreeSpec16::kMaxN));
                init_fixed_slot(i, cap_i, /*add_spine1=*/false);
            }
            for (int i = 0; i < n_act && total_used < total_budget; ++i) {
                auto& s = st[static_cast<size_t>(i)];
                if (s.nd_clamped >= 1 && s.max_nodes >= 2 && s.max_depth >= 1) {
                    s.raw_par[1] = 0;
                    s.raw_tok[1] = s.main_toks[0];
                    if (s.has_q_step[0]) copy_norm_to_proposal(s.q_step[0], s.raw_prop[1]);
                    else fill_onehot_proposal(s.raw_tok[1], s.raw_prop[1]);
                    s.spine_node_idx[1] = 1;
                    s.last_spine_node = 1;
                    s.spine_cur = 2;
                    s.spine_surv = s.a_step[0];
                    s.cur_n = 2;
                    ++total_used;
                }
            }
            std::vector<uint8_t> stuck(static_cast<size_t>(n_act), 0);
            auto run_waterfill = [&](bool floor_only) {
                while (total_used < total_budget) {
                    int best_slot = -1;
                    ExpandKind best_kind = ExpandKind::kSpine;
                    float best_gain = 0.0f;
                    for (int i = 0; i < n_act; ++i) {
                        if (stuck[static_cast<size_t>(i)]) continue;
                        auto& s = st[static_cast<size_t>(i)];
                        const int lim = floor_only ? std::min(min_m, s.max_nodes) : s.max_nodes;
                        if (s.cur_n >= lim) continue;
                        ExpandKind k = ExpandKind::kSpine;
                        float g = 0.0f;
                        if (eval_slot(s, k, g) && (best_slot < 0 || g > best_gain)) {
                            best_slot = i;
                            best_kind = k;
                            best_gain = g;
                        }
                    }
                    if (best_slot < 0) break;
                    auto& s = st[static_cast<size_t>(best_slot)];
                    if (apply_expand(s, best_kind, best_gain)) {
                        ++s.cur_n;
                        ++total_used;
                    } else {
                        stuck[static_cast<size_t>(best_slot)] = 1;
                    }
                }
            };
            run_waterfill(/*floor_only=*/true);
            run_waterfill(/*floor_only=*/false);
        } else {
            // Per-slot fixed-budget unified marginal-gain spine-vs-branch allocation (keeps total rows
            // constant for Metal ICB graph replay while trading dead spine tail for residual branches).
            std::vector<int> slot_cap(static_cast<size_t>(n_act), 1);
            int sum_cap = 0;
            for (int i = 0; i < n_act; ++i) {
                const int mn = std::clamp(lanes[i].max_nodes_cap, 1, PolyTreeSpec16::kMaxN);
                slot_cap[static_cast<size_t>(i)] = std::min(slot_budget, mn);
                sum_cap += slot_cap[static_cast<size_t>(i)];
            }
            if (r_target > 0 && sum_cap > r_target) {
                bool trimmed = true;
                while (sum_cap > r_target && trimmed) {
                    trimmed = false;
                    for (int i = n_act - 1; i >= 0 && sum_cap > r_target; --i) {
                        if (slot_cap[static_cast<size_t>(i)] > 1) {
                            --slot_cap[static_cast<size_t>(i)];
                            --sum_cap;
                            trimmed = true;
                        }
                    }
                }
            }

            for (int i = 0; i < n_act; ++i) {
                init_fixed_slot(i, slot_cap[static_cast<size_t>(i)], /*add_spine1=*/true);
                auto& s = st[static_cast<size_t>(i)];
                while (s.cur_n < s.max_nodes) {
                    ExpandKind best_kind = ExpandKind::kSpine;
                    float best_gain = 0.0f;
                    if (!eval_slot(s, best_kind, best_gain)) break;
                    if (!apply_expand(s, best_kind, best_gain)) break;
                    ++s.cur_n;
                }
            }
        }
    } else {
        int sum_spine = 0;

        // Step 1: Preserve full main spine for every lane (never truncate spine for branches).
        for (int i = 0; i < n_act; ++i) {
            const auto& in = lanes[i];
            auto& s = st[static_cast<size_t>(i)];
            s.max_nodes = std::clamp(in.max_nodes_cap, 1, PolyTreeSpec16::kMaxN);
            s.max_depth = std::clamp(in.max_depth_cap, 0, 7);
            const int nd_clamped = (in.main_toks != nullptr) ? std::clamp(in.nd, 0, 7) : 0;
            s.spine_n = std::min({nd_clamped + 1, 8, s.max_nodes, s.max_depth + 1});
            if (s.spine_n < 1) s.spine_n = 1;
            s.cur_n = s.spine_n;
            s.elig_idx = in.elig_idx;
            s.draw_temp = (std::isfinite(in.draw_temp) && in.draw_temp > 0.0f) ? in.draw_temp : 0.0f;
            s.rng = in.rng;

            for (int k = 0; k < 16; ++k) s.raw_par[k] = -1;
            s.raw_par[0] = -1;
            s.raw_tok[0] = in.anchor;
            s.raw_prop[0] = TreeNodeProposal{};

            const int qk = std::clamp(in.q_stride_k, 1, 16);
            for (int k = 1; k < s.spine_n; ++k) {
                const int j = k - 1;
                s.raw_par[k] = static_cast<int8_t>(k - 1);
                s.raw_tok[k] = in.main_toks[j];
                NormalizedDist nd_j{};
                if (in.main_q_ids && in.main_q_p &&
                    normalize_proposal(in.main_q_ids + static_cast<size_t>(j) * static_cast<size_t>(qk),
                                       in.main_q_p + static_cast<size_t>(j) * static_cast<size_t>(qk), qk, nd_j)) {
                    copy_norm_to_proposal(nd_j, s.raw_prop[k]);
                    if (j == 0) {
                        s.q0 = nd_j;
                        s.has_q0 = true;
                        s.q0_main = lookup_prob(nd_j, s.raw_tok[1]);
                    } else if (j == 1) {
                        s.q1 = nd_j;
                        s.has_q1 = true;
                        s.q1_main = lookup_prob(nd_j, s.raw_tok[2]);
                    }
                } else {
                    fill_onehot_proposal(s.raw_tok[k], s.raw_prop[k]);
                }
            }
            sum_spine += s.spine_n;
        }

        // Step 2: Cross-lane F_0-measurable waterfill over remaining budget B_extra = r_target - sum_spine.
        int b_extra = (r_target > sum_spine) ? (r_target - sum_spine) : 0;

        while (b_extra > 0) {
            int best_slot = -1;
            ExpandKind best_kind = ExpandKind::kR2_0;
            float best_gain = 0.0f;

            for (int i = 0; i < n_act; ++i) {
                auto& s = st[static_cast<size_t>(i)];
                if (s.cur_n >= s.max_nodes || s.rng == nullptr) continue;

                auto consider = [&](ExpandKind kind, float g) {
                    if (g >= kMinExpandGain && g > best_gain) {
                        best_gain = g;
                        best_slot = i;
                        best_kind = kind;
                    }
                };

                // 1. R2 chain (root sibling #2, parent = 0, depth = 1..3)
                if (s.idx_r2_0 < 0) {
                    if (s.spine_n >= 2 && s.has_q0 && s.max_depth >= 1) {
                        const int32_t excl[1] = {s.raw_tok[1]};
                        float rem_m = 0.0f, top1_w = 0.0f;
                        if (wor_stats(s.q0, excl, 1, rem_m, top1_w)) {
                            const float g = std::max(0.0f, 1.0f - s.q0_main) * top1_w;
                            consider(ExpandKind::kR2_0, g);
                        }
                    }
                } else {
                    if (s.idx_r2_1 < 0 && s.max_depth >= 2) {
                        ensure_cont(s, 1, s.raw_tok[s.idx_r2_0], s.gain_r2_0,
                                    s.tried_r2_1, s.have_r2_1, s.prop_r2_1, s.cand_gain_r2_1);
                        if (s.have_r2_1) consider(ExpandKind::kR2_1, s.cand_gain_r2_1);
                    } else if (s.idx_r2_1 >= 0 && s.idx_r2_2 < 0 && s.max_depth >= 3) {
                        ensure_cont(s, 2, s.raw_tok[s.idx_r2_1], s.gain_r2_1,
                                    s.tried_r2_2, s.have_r2_2, s.prop_r2_2, s.cand_gain_r2_2);
                        if (s.have_r2_2) consider(ExpandKind::kR2_2, s.cand_gain_r2_2);
                    }
                }

                // 2. D1 chain (depth-1 sibling #2, parent = 1, depth = 2..3)
                if (s.idx_d1_0 < 0) {
                    if (s.spine_n >= 3 && s.has_q1 && s.max_depth >= 2) {
                        const int32_t excl[1] = {s.raw_tok[2]};
                        float rem_m = 0.0f, top1_w = 0.0f;
                        if (wor_stats(s.q1, excl, 1, rem_m, top1_w)) {
                            const float w0 = std::clamp(s.q0_main, 0.15f, 0.98f);
                            const float g = w0 * std::max(0.0f, 1.0f - s.q1_main) * top1_w;
                            consider(ExpandKind::kD1_0, g);
                        }
                    }
                } else if (s.idx_d1_1 < 0 && s.max_depth >= 3) {
                    ensure_cont(s, 2, s.raw_tok[s.idx_d1_0], s.gain_d1_0,
                                s.tried_d1_1, s.have_d1_1, s.prop_d1_1, s.cand_gain_d1_1);
                    if (s.have_d1_1) consider(ExpandKind::kD1_1, s.cand_gain_d1_1);
                }

                // 3. R3 chain (root sibling #3, parent = 0, requires R2 chosen; adds 0 branch slots!)
                if (s.idx_r2_0 >= 0) {
                    if (s.idx_r3_0 < 0 && s.has_q0 && s.max_depth >= 1) {
                        const int32_t excl[2] = {s.raw_tok[1], s.raw_tok[s.idx_r2_0]};
                        float rem_m = 0.0f, top1_w = 0.0f;
                        if (wor_stats(s.q0, excl, 2, rem_m, top1_w)) {
                            consider(ExpandKind::kR3_0, rem_m * top1_w);
                        }
                    } else if (s.idx_r3_0 >= 0 && s.idx_r3_1 < 0 && s.max_depth >= 2) {
                        ensure_cont(s, 1, s.raw_tok[s.idx_r3_0], s.gain_r3_0,
                                    s.tried_r3_1, s.have_r3_1, s.prop_r3_1, s.cand_gain_r3_1);
                        if (s.have_r3_1) consider(ExpandKind::kR3_1, s.cand_gain_r3_1);
                    }
                }

                // 4. D1_3 leaf (depth-1 sibling #3, parent = 1, requires D1 chosen; adds 0 branch slots!)
                if (s.idx_d1_0 >= 0 && s.idx_d1_3 < 0 && s.has_q1 && s.max_depth >= 2) {
                    const int32_t excl[2] = {s.raw_tok[2], s.raw_tok[s.idx_d1_0]};
                    float rem_m = 0.0f, top1_w = 0.0f;
                    if (wor_stats(s.q1, excl, 2, rem_m, top1_w)) {
                        const float w0 = std::clamp(s.q0_main, 0.15f, 0.98f);
                        consider(ExpandKind::kD1_3, w0 * rem_m * top1_w);
                    }
                }
            }

            if (best_slot < 0) break;
            auto& s = st[static_cast<size_t>(best_slot)];
            const int u = s.cur_n;
            bool added = false;

            switch (best_kind) {
                case ExpandKind::kSpine:
                    break;
                case ExpandKind::kR2_0: {
                    const int32_t excl[1] = {s.raw_tok[1]};
                    int32_t tok = -1;
                    TreeNodeProposal prop{};
                    TreeNodeProposal q0_prop{};
                    copy_norm_to_proposal(s.q0, q0_prop);
                    if (sample_wor_distribution(q0_prop.q_ids, q0_prop.q_p, q0_prop.q_n, excl, 1, *s.rng, tok, prop)) {
                        s.raw_par[u] = 0;
                        s.raw_tok[u] = tok;
                        s.raw_prop[u] = prop;
                        s.idx_r2_0 = u;
                        s.gain_r2_0 = best_gain;
                        added = true;
                    }
                    break;
                }
                case ExpandKind::kR2_1: {
                    int32_t tok = -1;
                    if (sample_from_proposal(s.prop_r2_1, *s.rng, tok)) {
                        s.raw_par[u] = static_cast<int8_t>(s.idx_r2_0);
                        s.raw_tok[u] = tok;
                        s.raw_prop[u] = s.prop_r2_1;
                        s.idx_r2_1 = u;
                        s.gain_r2_1 = best_gain;
                        added = true;
                    }
                    break;
                }
                case ExpandKind::kR2_2: {
                    int32_t tok = -1;
                    if (sample_from_proposal(s.prop_r2_2, *s.rng, tok)) {
                        s.raw_par[u] = static_cast<int8_t>(s.idx_r2_1);
                        s.raw_tok[u] = tok;
                        s.raw_prop[u] = s.prop_r2_2;
                        s.idx_r2_2 = u;
                        added = true;
                    }
                    break;
                }
                case ExpandKind::kD1_0: {
                    const int32_t excl[1] = {s.raw_tok[2]};
                    int32_t tok = -1;
                    TreeNodeProposal prop{};
                    TreeNodeProposal q1_prop{};
                    copy_norm_to_proposal(s.q1, q1_prop);
                    if (sample_wor_distribution(q1_prop.q_ids, q1_prop.q_p, q1_prop.q_n, excl, 1, *s.rng, tok, prop)) {
                        s.raw_par[u] = 1;
                        s.raw_tok[u] = tok;
                        s.raw_prop[u] = prop;
                        s.idx_d1_0 = u;
                        s.gain_d1_0 = best_gain;
                        added = true;
                    }
                    break;
                }
                case ExpandKind::kD1_1: {
                    int32_t tok = -1;
                    if (sample_from_proposal(s.prop_d1_1, *s.rng, tok)) {
                        s.raw_par[u] = static_cast<int8_t>(s.idx_d1_0);
                        s.raw_tok[u] = tok;
                        s.raw_prop[u] = s.prop_d1_1;
                        s.idx_d1_1 = u;
                        added = true;
                    }
                    break;
                }
                case ExpandKind::kR3_0: {
                    const int32_t excl[2] = {s.raw_tok[1], s.raw_tok[s.idx_r2_0]};
                    int32_t tok = -1;
                    TreeNodeProposal prop{};
                    TreeNodeProposal q0_prop{};
                    copy_norm_to_proposal(s.q0, q0_prop);
                    if (sample_wor_distribution(q0_prop.q_ids, q0_prop.q_p, q0_prop.q_n, excl, 2, *s.rng, tok, prop)) {
                        s.raw_par[u] = 0;
                        s.raw_tok[u] = tok;
                        s.raw_prop[u] = prop;
                        s.idx_r3_0 = u;
                        s.gain_r3_0 = best_gain;
                        added = true;
                    }
                    break;
                }
                case ExpandKind::kR3_1: {
                    int32_t tok = -1;
                    if (sample_from_proposal(s.prop_r3_1, *s.rng, tok)) {
                        s.raw_par[u] = static_cast<int8_t>(s.idx_r3_0);
                        s.raw_tok[u] = tok;
                        s.raw_prop[u] = s.prop_r3_1;
                        s.idx_r3_1 = u;
                        added = true;
                    }
                    break;
                }
                case ExpandKind::kD1_3: {
                    const int32_t excl[2] = {s.raw_tok[2], s.raw_tok[s.idx_d1_0]};
                    int32_t tok = -1;
                    TreeNodeProposal prop{};
                    TreeNodeProposal q1_prop{};
                    copy_norm_to_proposal(s.q1, q1_prop);
                    if (sample_wor_distribution(q1_prop.q_ids, q1_prop.q_p, q1_prop.q_n, excl, 2, *s.rng, tok, prop)) {
                        s.raw_par[u] = 1;
                        s.raw_tok[u] = tok;
                        s.raw_prop[u] = prop;
                        s.idx_d1_3 = u;
                        added = true;
                    }
                    break;
                }
            }

            if (added) {
                ++s.cur_n;
                --b_extra;
            } else {
                break;
            }
        }
    }

    // Step 3: Canonical spine-first pre-order DFS numbering via rebuild_poly_tree16_dfs().
    int total_rows = 0;
    for (int i = 0; i < n_act; ++i) {
        const auto& s = st[static_cast<size_t>(i)];
        auto& dst = out_slots[static_cast<size_t>(i)];
        dst = ResidualTree16Slot{};
        int new_to_old[16]{};
        rebuild_poly_tree16_dfs(s.raw_par, s.cur_n, &dst.tree, nullptr, new_to_old);
        const int n_dfs = static_cast<int>(dst.tree.n);
        for (int b = 0; b < n_dfs; ++b) {
            const int old_u = new_to_old[b];
            dst.toks[b] = s.raw_tok[old_u];
            dst.prop[b] = s.raw_prop[old_u];
        }
        total_rows += n_dfs;
    }
    return total_rows;
}

}  // namespace strata::poly
