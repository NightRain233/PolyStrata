// src/poly/solo_tree16_leviathan.cpp - Lossless C=1 Solo Multi-Branch Residual Tree16-Leviathan (TVD == 0).
#include "solo_tree16_leviathan.hpp"
#include "poly_env.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#if !defined(__SYCL_DEVICE_ONLY__) && \
    ((defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))) || \
     (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))))
#include <immintrin.h>
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(STRATA_GPU_METAL) && !defined(STRATA_POLY_SOLO_TREE16_STANDALONE)
#include "muse_glimmer.hpp"
#include "qwen4.hpp"
#endif

namespace strata::poly {

namespace {

constexpr int kDf2TopK = 16;
constexpr int kMaxSelectorRank = 1024;

inline float bf16_to_f32(uint16_t u) noexcept {
    const uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    if (exp == 0u) {
        if (frac == 0u) {
            float f = 0.0f;
            std::memcpy(&f, &sign, sizeof(f));
            return f;
        }
        const float v = static_cast<float>(frac) * (1.0f / 16777216.0f);
        return sign ? -v : v;
    }
    const uint32_t bits = (exp == 31u) ? (sign | 0x7F800000u | (frac << 13))
                                       : (sign | ((exp + 112u) << 23) | (frac << 13));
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

inline void pred_q4_mul_scalar(const uint8_t* __restrict pr, const float* __restrict hrow,
                               float* __restrict vp, int n_blks) noexcept {
    for (int b = 0; b < n_blks; ++b) {
        const uint8_t* blk = pr + static_cast<size_t>(b) * 18u;
        const uint16_t d16 = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float d = f16_to_f32(d16);
        const int base = b << 5;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = blk[2 + j];
            vp[base + j] = (static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8) * d) * hrow[base + j];
            vp[base + 16 + j] = (static_cast<float>(static_cast<int>(byte >> 4) - 8) * d) * hrow[base + 16 + j];
        }
    }
}

inline float dot_q4_scalar(const uint8_t* __restrict sr, const float* __restrict vp, int n_blks) noexcept {
    float acc = 0.0f;
    for (int b = 0; b < n_blks; ++b) {
        const uint8_t* blk = sr + static_cast<size_t>(b) * 18u;
        const uint16_t d16 = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float d = f16_to_f32(d16);
        const int base = b << 5;
        float bsum = 0.0f;
        for (int e = 0; e < 16; ++e) {
            const uint8_t byte = blk[2 + e];
            bsum = std::fma(static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8), vp[base + e], bsum);
            bsum = std::fma(static_cast<float>(static_cast<int>(byte >> 4) - 8), vp[base + 16 + e], bsum);
        }
        acc = std::fma(d, bsum, acc);
    }
    return acc;
}

inline void pred_bf16_mul_scalar(const uint16_t* __restrict pr, const float* __restrict hrow,
                                 float* __restrict vp, int rank) noexcept {
    for (int k = 0; k < rank; ++k) {
        vp[k] = bf16_to_f32(pr[k]) * hrow[k];
    }
}

inline float dot_bf16_scalar(const uint16_t* __restrict sr, const float* __restrict vp, int rank) noexcept {
    float acc = 0.0f;
    for (int k = 0; k < rank; ++k) {
        acc = std::fma(bf16_to_f32(sr[k]), vp[k], acc);
    }
    return acc;
}

#if !defined(__SYCL_DEVICE_ONLY__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))

enum class SoloSimdTier : uint8_t { kScalar = 0, kAvx2 = 1, kAvx512 = 2 };

SoloSimdTier detect_solo_x86_simd_tier() noexcept {
    static const SoloSimdTier tier = []() noexcept -> SoloSimdTier {
        __builtin_cpu_init();
        const bool has_avx2 =
            __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
        if (!has_avx2) return SoloSimdTier::kScalar;
        const bool has_avx512 =
            __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
        return has_avx512 ? SoloSimdTier::kAvx512 : SoloSimdTier::kAvx2;
    }();
    return tier;
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")))
void pred_q4_mul_avx512(const uint8_t* __restrict pr, const float* __restrict hrow,
                        float* __restrict vp, int n_blks) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i eight = _mm_set1_epi8(8);
    for (int b = 0; b < n_blks; ++b, pr += 18u, hrow += 32, vp += 32) {
        uint16_t d16 = 0;
        std::memcpy(&d16, pr, sizeof(d16));
        const __m512 vd = _mm512_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(d16)))));
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + 2));
        const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(q, mask0f), eight);
        const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask0f), eight);
        const __m512 lo_f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8));
        const __m512 hi_f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8));
        _mm512_storeu_ps(vp + 0,  _mm512_mul_ps(_mm512_mul_ps(lo_f, vd), _mm512_loadu_ps(hrow + 0)));
        _mm512_storeu_ps(vp + 16, _mm512_mul_ps(_mm512_mul_ps(hi_f, vd), _mm512_loadu_ps(hrow + 16)));
    }
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")))
float dot_q4_avx512(const uint8_t* __restrict sr, const float* __restrict vp, int n_blks) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i eight = _mm_set1_epi8(8);
    __m512 vsum = _mm512_setzero_ps();
    for (int b = 0; b < n_blks; ++b, sr += 18u, vp += 32) {
        uint16_t d16 = 0;
        std::memcpy(&d16, sr, sizeof(d16));
        const __m512 vd = _mm512_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(d16)))));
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
void pred_bf16_mul_avx512(const uint16_t* __restrict pr, const float* __restrict hrow,
                          float* __restrict vp, int rank) noexcept {
    int k = 0;
    for (; k + 16 <= rank; k += 16) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pr + k));
        const __m512 wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
        _mm512_storeu_ps(vp + k, _mm512_mul_ps(wf, _mm512_loadu_ps(hrow + k)));
    }
    for (; k < rank; ++k) vp[k] = bf16_to_f32(pr[k]) * hrow[k];
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")))
float dot_bf16_avx512(const uint16_t* __restrict sr, const float* __restrict vp, int rank) noexcept {
    __m512 vsum0 = _mm512_setzero_ps();
    __m512 vsum1 = _mm512_setzero_ps();
    int k = 0;
    for (; k + 32 <= rank; k += 32) {
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sr + k));
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sr + k + 16));
        const __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(r0), 16));
        const __m512 w1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(r1), 16));
        vsum0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(vp + k), vsum0);
        vsum1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(vp + k + 16), vsum1);
    }
    for (; k + 16 <= rank; k += 16) {
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sr + k));
        const __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(r0), 16));
        vsum0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(vp + k), vsum0);
    }
    float acc = _mm512_reduce_add_ps(_mm512_add_ps(vsum0, vsum1));
    for (; k < rank; ++k) acc = std::fma(bf16_to_f32(sr[k]), vp[k], acc);
    return acc;
}

#endif

#if !defined(__SYCL_DEVICE_ONLY__) && \
    ((defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))) || \
     (defined(_MSC_VER) && defined(__AVX2__) && defined(__F16C__)))

#if defined(__GNUC__) || defined(__clang__)
#define STRATA_SOLO_AVX2_FN __attribute__((target("avx2,fma,f16c")))
#else
#define STRATA_SOLO_AVX2_FN
#endif

STRATA_SOLO_AVX2_FN
inline float hsum256_ps(__m256 v) noexcept {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(v), hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 0x55));
    return _mm_cvtss_f32(sum);
}

STRATA_SOLO_AVX2_FN
void pred_q4_mul_avx2(const uint8_t* __restrict pr, const float* __restrict hrow,
                      float* __restrict vp, int n_blks) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i eight = _mm_set1_epi8(8);
    for (int b = 0; b < n_blks; ++b, pr += 18u, hrow += 32, vp += 32) {
        uint16_t d16 = 0;
        std::memcpy(&d16, pr, sizeof(d16));
        const __m256 vd = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(d16))));
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + 2));
        const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(q, mask0f), eight);
        const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask0f), eight);
        const __m256 lo0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
        const __m256 lo1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
        const __m256 hi0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
        const __m256 hi1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));
        _mm256_storeu_ps(vp + 0,  _mm256_mul_ps(_mm256_mul_ps(lo0, vd), _mm256_loadu_ps(hrow + 0)));
        _mm256_storeu_ps(vp + 8,  _mm256_mul_ps(_mm256_mul_ps(lo1, vd), _mm256_loadu_ps(hrow + 8)));
        _mm256_storeu_ps(vp + 16, _mm256_mul_ps(_mm256_mul_ps(hi0, vd), _mm256_loadu_ps(hrow + 16)));
        _mm256_storeu_ps(vp + 24, _mm256_mul_ps(_mm256_mul_ps(hi1, vd), _mm256_loadu_ps(hrow + 24)));
    }
}

STRATA_SOLO_AVX2_FN
float dot_q4_avx2(const uint8_t* __restrict sr, const float* __restrict vp, int n_blks) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i eight = _mm_set1_epi8(8);
    __m256 vsum0 = _mm256_setzero_ps();
    __m256 vsum1 = _mm256_setzero_ps();
    for (int b = 0; b < n_blks; ++b, sr += 18u, vp += 32) {
        uint16_t d16 = 0;
        std::memcpy(&d16, sr, sizeof(d16));
        const __m256 vd = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(d16))));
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

STRATA_SOLO_AVX2_FN
void pred_bf16_mul_avx2(const uint16_t* __restrict pr, const float* __restrict hrow,
                        float* __restrict vp, int rank) noexcept {
    int k = 0;
    for (; k + 8 <= rank; k += 8) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + k));
        const __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
        _mm256_storeu_ps(vp + k, _mm256_mul_ps(wf, _mm256_loadu_ps(hrow + k)));
    }
    for (; k < rank; ++k) vp[k] = bf16_to_f32(pr[k]) * hrow[k];
}

STRATA_SOLO_AVX2_FN
float dot_bf16_avx2(const uint16_t* __restrict sr, const float* __restrict vp, int rank) noexcept {
    __m256 vsum0 = _mm256_setzero_ps();
    __m256 vsum1 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 16 <= rank; k += 16) {
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + k));
        const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + k + 8));
        const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(r0), 16));
        const __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(r1), 16));
        vsum0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(vp + k), vsum0);
        vsum1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(vp + k + 8), vsum1);
    }
    for (; k + 8 <= rank; k += 8) {
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + k));
        const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(r0), 16));
        vsum0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(vp + k), vsum0);
    }
    float acc = hsum256_ps(_mm256_add_ps(vsum0, vsum1));
    for (; k < rank; ++k) acc = std::fma(bf16_to_f32(sr[k]), vp[k], acc);
    return acc;
}

#undef STRATA_SOLO_AVX2_FN

#elif !defined(__SYCL_DEVICE_ONLY__) && defined(__aarch64__)

inline float neon_fp16_to_f32(uint16_t d16) noexcept {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__APPLE__)
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(d16))), 0);
#else
    return f16_to_f32(d16);
#endif
}

inline void pred_q4_mul_neon(const uint8_t* __restrict pr, const float* __restrict hrow,
                             float* __restrict vp, int n_blks) noexcept {
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const int8x16_t eight = vdupq_n_s8(8);
    for (int b = 0; b < n_blks; ++b, pr += 18u, hrow += 32, vp += 32) {
        uint16_t d16 = 0;
        std::memcpy(&d16, pr, sizeof(d16));
        const float32x4_t vd = vdupq_n_f32(neon_fp16_to_f32(d16));
        const uint8x16_t q = vld1q_u8(pr + 2);
        const int8x16_t lo_i8 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask0f)), eight);
        const int8x16_t hi_i8 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), eight);
        const int16x8_t lo0 = vmovl_s8(vget_low_s8(lo_i8));
        const int16x8_t lo1 = vmovl_s8(vget_high_s8(lo_i8));
        const int16x8_t hi0 = vmovl_s8(vget_low_s8(hi_i8));
        const int16x8_t hi1 = vmovl_s8(vget_high_s8(hi_i8));
        vst1q_f32(vp + 0,  vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),  vd), vld1q_f32(hrow + 0)));
        vst1q_f32(vp + 4,  vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vd), vld1q_f32(hrow + 4)));
        vst1q_f32(vp + 8,  vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))),  vd), vld1q_f32(hrow + 8)));
        vst1q_f32(vp + 12, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vd), vld1q_f32(hrow + 12)));
        vst1q_f32(vp + 16, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),  vd), vld1q_f32(hrow + 16)));
        vst1q_f32(vp + 20, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vd), vld1q_f32(hrow + 20)));
        vst1q_f32(vp + 24, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))),  vd), vld1q_f32(hrow + 24)));
        vst1q_f32(vp + 28, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vd), vld1q_f32(hrow + 28)));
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
        uint16_t d16 = 0;
        std::memcpy(&d16, sr, sizeof(d16));
        const float d = neon_fp16_to_f32(d16);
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

inline void pred_bf16_mul_neon(const uint16_t* __restrict pr, const float* __restrict hrow,
                               float* __restrict vp, int rank) noexcept {
    int k = 0;
    for (; k + 8 <= rank; k += 8) {
        const uint16x8_t raw = vld1q_u16(pr + k);
        const float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
        const float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(raw), 16));
        vst1q_f32(vp + k,     vmulq_f32(w0, vld1q_f32(hrow + k)));
        vst1q_f32(vp + k + 4, vmulq_f32(w1, vld1q_f32(hrow + k + 4)));
    }
    for (; k < rank; ++k) vp[k] = bf16_to_f32(pr[k]) * hrow[k];
}

inline float dot_bf16_neon(const uint16_t* __restrict sr, const float* __restrict vp, int rank) noexcept {
    float32x4_t vsum0 = vdupq_n_f32(0.0f);
    float32x4_t vsum1 = vdupq_n_f32(0.0f);
    int k = 0;
    for (; k + 8 <= rank; k += 8) {
        const uint16x8_t raw = vld1q_u16(sr + k);
        const float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
        const float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(raw), 16));
        vsum0 = vfmaq_f32(vsum0, w0, vld1q_f32(vp + k));
        vsum1 = vfmaq_f32(vsum1, w1, vld1q_f32(vp + k + 4));
    }
    float acc = vaddvq_f32(vaddq_f32(vsum0, vsum1));
    for (; k < rank; ++k) acc = std::fma(bf16_to_f32(sr[k]), vp[k], acc);
    return acc;
}

#endif

/// Deterministic Philox-4x32-10 53-bit uniform double in [0, 1) with stream tag "TR16".
inline double philox_uniform_f64(uint64_t seed, uint64_t counter, uint32_t step) noexcept {
    uint32_t c0 = static_cast<uint32_t>(counter & 0xFFFFFFFFULL);
    uint32_t c1 = static_cast<uint32_t>(counter >> 32);
    uint32_t c2 = 0x54523136u;  // "TR16" domain separation tag
    uint32_t c3 = step;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(c0) * 0xD2511F53ULL;
        const uint64_t p1 = static_cast<uint64_t>(c2) * 0xCD9E8D57ULL;
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const uint64_t bits64 = (static_cast<uint64_t>(c0) << 32) | static_cast<uint64_t>(c1);
    return static_cast<double>(bits64 >> 11) * (1.0 / 9007199254740992.0);
}

}  // namespace

SoloTree16Mode parse_metal_tree_verify_env(const char* raw) noexcept {
    const int tri = parse_metal_tree_verify_tri_env(raw);
    return (tri >= 0) ? static_cast<SoloTree16Mode>(tri) : SoloTree16Mode::kOff;
}

bool metal_tree_verify_residual_env_enabled() noexcept {
    return parse_metal_tree_verify_env(strata::poly::env::env_str("STRATA_METAL_TREE_VERIFY")) ==
           SoloTree16Mode::kResidual;
}

#if !defined(STRATA_GPU_METAL) || defined(STRATA_POLY_SOLO_TREE16_STANDALONE)
SoloTree16Mode resolve_metal_tree_verify_mode() noexcept {
    const int tri = parse_metal_tree_verify_tri_env(strata::poly::env::env_str("STRATA_METAL_TREE_VERIFY"));
    return (tri >= 0) ? static_cast<SoloTree16Mode>(tri) : SoloTree16Mode::kOff;
}

bool metal_tree_verify_residual_active() noexcept {
    return resolve_metal_tree_verify_mode() == SoloTree16Mode::kResidual;
}
#endif

int resolve_solo_tree16_max_nodes(SoloTree16Mode mode, const char* max_n_raw) noexcept {
    (void) mode;
    if (max_n_raw && *max_n_raw) {
        const int raw_n = std::atoi(max_n_raw);
        return (raw_n >= 14) ? 16 : ((raw_n >= 10) ? 12 : 8);
    }
    return 8;
}

int solo_tree16_width_cap_for_depth(int dep, int max_width) noexcept {
    const int w = std::clamp(max_width, 2, 4);
    if (dep <= 1) return w;
    return std::min(w, 2);
}

void score_df2_bilinear_row(const DFlash2Drafter::SoloDf2SelectorView& view, int32_t prev_tok, int depth_row,
                            float out_scores[16]) noexcept {
    for (int j = 0; j < kDf2TopK; ++j) out_scores[j] = -std::numeric_limits<float>::infinity();
    if (!view.valid() || depth_row < 0 || depth_row >= view.ndraft) return;
    if (prev_tok < 0 || static_cast<int64_t>(prev_tok) >= view.vocab_size) return;
    if (view.rank <= 0 || view.rank > kMaxSelectorRank || (view.rank & 31) != 0) return;

    const int rank = view.rank;
    const int n_blks = rank >> 5;
    const size_t q4_row_bytes = static_cast<size_t>(n_blks) * 18u;
    const size_t bf16_row_bytes = static_cast<size_t>(rank) * sizeof(uint16_t);
    const float* hrow = view.hsel + static_cast<size_t>(depth_row) * static_cast<size_t>(rank);
    const int32_t* toptok = view.toptok + static_cast<size_t>(depth_row) * kDf2TopK;
    const float* topval = view.topval + static_cast<size_t>(depth_row) * kDf2TopK;
    const uint8_t* succ_u8 = static_cast<const uint8_t*>(view.succ_cb);
    const uint16_t* succ_u16 = static_cast<const uint16_t*>(view.succ_cb);
    float vp[kMaxSelectorRank];

    for (int pf = 0; pf < 2; ++pf) {
        const int32_t pt = toptok[pf];
        if (pt >= 0 && static_cast<int64_t>(pt) < view.vocab_size) {
            if (view.cb_q4) prefetch_row(succ_u8 + static_cast<size_t>(pt) * q4_row_bytes, q4_row_bytes);
            else prefetch_row(succ_u16 + static_cast<size_t>(pt) * static_cast<size_t>(rank), bf16_row_bytes);
        }
    }

#if !defined(__SYCL_DEVICE_ONLY__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const SoloSimdTier simd = detect_solo_x86_simd_tier();
#endif

    if (view.cb_q4) {
        const uint8_t* pr = static_cast<const uint8_t*>(view.pred_cb) + static_cast<size_t>(prev_tok) * q4_row_bytes;
#if !defined(__SYCL_DEVICE_ONLY__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (simd == SoloSimdTier::kAvx512) pred_q4_mul_avx512(pr, hrow, vp, n_blks);
        else if (simd == SoloSimdTier::kAvx2) pred_q4_mul_avx2(pr, hrow, vp, n_blks);
        else pred_q4_mul_scalar(pr, hrow, vp, n_blks);
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(_MSC_VER) && defined(__AVX2__) && defined(__F16C__)
        pred_q4_mul_avx2(pr, hrow, vp, n_blks);
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(__aarch64__)
        pred_q4_mul_neon(pr, hrow, vp, n_blks);
#else
        pred_q4_mul_scalar(pr, hrow, vp, n_blks);
#endif
    } else {
        const uint16_t* pr = static_cast<const uint16_t*>(view.pred_cb) +
                             static_cast<size_t>(prev_tok) * static_cast<size_t>(rank);
#if !defined(__SYCL_DEVICE_ONLY__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (simd == SoloSimdTier::kAvx512) pred_bf16_mul_avx512(pr, hrow, vp, rank);
        else if (simd == SoloSimdTier::kAvx2) pred_bf16_mul_avx2(pr, hrow, vp, rank);
        else pred_bf16_mul_scalar(pr, hrow, vp, rank);
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(_MSC_VER) && defined(__AVX2__) && defined(__F16C__)
        pred_bf16_mul_avx2(pr, hrow, vp, rank);
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(__aarch64__)
        pred_bf16_mul_neon(pr, hrow, vp, rank);
#else
        pred_bf16_mul_scalar(pr, hrow, vp, rank);
#endif
    }

    for (int j = 0; j < kDf2TopK; ++j) {
        if (j + 2 < kDf2TopK) {
            const int32_t pt = toptok[j + 2];
            if (pt >= 0 && static_cast<int64_t>(pt) < view.vocab_size) {
                if (view.cb_q4) prefetch_row(succ_u8 + static_cast<size_t>(pt) * q4_row_bytes, q4_row_bytes);
                else prefetch_row(succ_u16 + static_cast<size_t>(pt) * static_cast<size_t>(rank), bf16_row_bytes);
            }
        }
        const int32_t tok = toptok[j];
        if (tok < 0 || static_cast<int64_t>(tok) >= view.vocab_size) {
            out_scores[j] = -std::numeric_limits<float>::infinity();
            continue;
        }
        float acc = 0.0f;
        if (view.cb_q4) {
            const uint8_t* sr = succ_u8 + static_cast<size_t>(tok) * q4_row_bytes;
#if !defined(__SYCL_DEVICE_ONLY__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (simd == SoloSimdTier::kAvx512) acc = dot_q4_avx512(sr, vp, n_blks);
            else if (simd == SoloSimdTier::kAvx2) acc = dot_q4_avx2(sr, vp, n_blks);
            else acc = dot_q4_scalar(sr, vp, n_blks);
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(_MSC_VER) && defined(__AVX2__) && defined(__F16C__)
            acc = dot_q4_avx2(sr, vp, n_blks);
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(__aarch64__)
            acc = dot_q4_neon(sr, vp, n_blks);
#else
            acc = dot_q4_scalar(sr, vp, n_blks);
#endif
        } else {
            const uint16_t* sr = succ_u16 + static_cast<size_t>(tok) * static_cast<size_t>(rank);
#if !defined(__SYCL_DEVICE_ONLY__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (simd == SoloSimdTier::kAvx512) acc = dot_bf16_avx512(sr, vp, rank);
            else if (simd == SoloSimdTier::kAvx2) acc = dot_bf16_avx2(sr, vp, rank);
            else acc = dot_bf16_scalar(sr, vp, rank);
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(_MSC_VER) && defined(__AVX2__) && defined(__F16C__)
            acc = dot_bf16_avx2(sr, vp, rank);
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(__aarch64__)
            acc = dot_bf16_neon(sr, vp, rank);
#else
            acc = dot_bf16_scalar(sr, vp, rank);
#endif
        }
        float val = topval[j] * view.out_mult + acc;
        if (view.softcap > 0.0f) val = view.softcap * std::tanh(val / view.softcap);
        out_scores[j] = val;
    }
}

void rebuild_solo_tree16_dfs_preserve_order(int n_nodes, const int8_t* raw_par, const uint8_t raw_ch[16][16],
                                            const uint8_t* raw_nch, const int32_t* raw_tok, const float* raw_prob,
                                            const SoloTree16Proposal* raw_prop,
                                            SoloResidualTree16Result& out) noexcept {
    out = SoloResidualTree16Result{};
    if (!raw_par || !raw_nch || !raw_tok || !raw_prob || !raw_prop || n_nodes < 1) return;
    if (n_nodes > PolyTreeSpec16::kMaxN) n_nodes = PolyTreeSpec16::kMaxN;

    int stk[16] = {};
    int dfs_to_raw[16] = {};
    int raw_to_dfs[16] = {};
    int valid_nch[16] = {};
    bool visited[16] = {};
    for (int i = 0; i < 16; ++i) raw_to_dfs[i] = -1;

    int top = 0;
    int n_dfs = 0;
    stk[top++] = 0;
    visited[0] = true;
    while (top > 0) {
        const int r = stk[--top];
        raw_to_dfs[r] = n_dfs;
        dfs_to_raw[n_dfs] = r;
        ++n_dfs;
        const int nc = std::min<int>(raw_nch[r], 16);
        // Push children in reverse chronological draw order so DFS visits them in exact draw order:
        // raw_ch[r][0], raw_ch[r][1], ..., raw_ch[r][nc - 1]. NEVER sort by probability!
        for (int i = nc - 1; i >= 0; --i) {
            const int c = static_cast<int>(raw_ch[r][i]);
            if (c > 0 && c < n_nodes && !visited[c] && static_cast<int>(raw_par[c]) == r) {
                visited[c] = true;
                ++valid_nch[r];
                stk[top++] = c;
            }
        }
    }

    PolyTreeSpec16& ts = out.tree;
    ts.n = static_cast<uint8_t>(n_dfs);
    for (int i = 0; i < 5; ++i) ts._pad[i] = 0;
    for (int i = 0; i < 8; ++i) ts._tail_pad[i] = 0;

    int next_bslot = 0;
    int is_lin = 1;
    for (int b = 0; b < 16; ++b) {
        if (b >= n_dfs) {
            ts.parent[b] = static_cast<int8_t>(-1);
            ts.depth[b] = 0u;
            ts.branch_slot[b] = static_cast<int8_t>(-1);
            ts.mask[b] = 0u;
            for (int d = 0; d < 16; ++d) ts.anc[b][d] = 0u;
            for (int k = 0; k < 3; ++k) ts.gdn_anc[b][k] = static_cast<int8_t>(-1);
            for (int k = 0; k < 3; ++k) ts.ple_anc[b][k] = static_cast<int8_t>(-1);
            out.tokens[b] = 0;
            out.probs[b] = 0.0f;
            out.prop[b] = SoloTree16Proposal{};
            continue;
        }
        const int r = dfs_to_raw[b];
        out.tokens[b] = raw_tok[r];
        out.probs[b] = (b == 0) ? 1.0f : raw_prob[r];
        out.prop[b] = (b == 0) ? SoloTree16Proposal{} : raw_prop[r];

        const int8_t par = (b == 0) ? static_cast<int8_t>(-1) : static_cast<int8_t>(raw_to_dfs[static_cast<int>(raw_par[r])]);
        const int dep = (b == 0) ? 0 : (static_cast<int>(ts.depth[static_cast<int>(par)]) + 1);
        ts.parent[b] = par;
        ts.depth[b] = static_cast<uint8_t>(dep);
        if (b > 0 && static_cast<int>(par) != b - 1) is_lin = 0;
        ts.branch_slot[b] = (valid_nch[r] >= 2) ? static_cast<int8_t>(next_bslot++) : static_cast<int8_t>(-1);
        if (b == 0) {
            ts.mask[0] = 1u;
            ts.anc[0][0] = 0u;
            for (int d = 1; d < 16; ++d) ts.anc[0][d] = 0u;
        } else {
            ts.mask[b] = static_cast<uint16_t>(ts.mask[static_cast<int>(par)] | (1u << b));
            for (int d = 0; d < dep; ++d) ts.anc[b][d] = ts.anc[static_cast<int>(par)][d];
            ts.anc[b][dep] = static_cast<uint8_t>(b);
            for (int d = dep + 1; d < 16; ++d) ts.anc[b][d] = 0u;
        }
        ts.gdn_anc[b][0] = (dep >= 3) ? static_cast<int8_t>(ts.anc[b][dep - 3]) : static_cast<int8_t>(dep - 3);
        ts.gdn_anc[b][1] = (dep >= 2) ? static_cast<int8_t>(ts.anc[b][dep - 2]) : static_cast<int8_t>(dep - 2);
        ts.gdn_anc[b][2] = (dep >= 1) ? static_cast<int8_t>(ts.anc[b][dep - 1]) : static_cast<int8_t>(dep - 1);
        ts.ple_anc[b][0] = (dep >= 9) ? static_cast<int8_t>(ts.anc[b][dep - 9]) : static_cast<int8_t>(dep - 9);
        ts.ple_anc[b][1] = (dep >= 6) ? static_cast<int8_t>(ts.anc[b][dep - 6]) : static_cast<int8_t>(dep - 6);
        ts.ple_anc[b][2] = (dep >= 3) ? static_cast<int8_t>(ts.anc[b][dep - 3]) : static_cast<int8_t>(dep - 3);
    }
    ts.is_linear = static_cast<uint8_t>(is_lin);
    ts.max_branch_slot = static_cast<uint8_t>(next_bslot);
    out.valid = (n_dfs >= 2);
}

bool build_solo_residual_tree16(const DFlash2Drafter::SoloDf2SelectorView& view, int32_t anchor, int max_nodes,
                                int max_width, float depth_decay, float draw_temp, uint64_t seed, uint64_t counter,
                                SoloResidualTree16Result& out) noexcept {
    out = SoloResidualTree16Result{};
    if (!view.valid() || view.ndraft < 1) return false;
    if (anchor < 0 || static_cast<int64_t>(anchor) >= view.vocab_size) return false;

    const int target_nodes = std::clamp(max_nodes, 2, PolyTreeSpec16::kMaxN);
    const int eff_width = std::clamp(max_width, 2, 4);
    const double eff_decay = static_cast<double>(std::clamp(depth_decay, 0.50f, 1.0f));
    const double eff_temp = static_cast<double>(std::clamp(draw_temp, 0.05f, 4.0f));
    const double inv_temp = 1.0 / eff_temp;

    int32_t raw_tok[16] = {};
    int8_t raw_par[16] = {};
    uint8_t raw_dep[16] = {};
    uint8_t raw_ch[16][16] = {};
    uint8_t raw_nch[16] = {};
    float raw_prob[16] = {};
    SoloTree16Proposal raw_prop[16]{};

    double est_reach[16] = {};
    uint16_t used_mask[16] = {};

    bool base_ready[16] = {};
    int32_t base_ids[16][kDf2TopK] = {};
    double base_p[16][kDf2TopK] = {};
    int base_n[16] = {};
    double coll_p[16] = {};

    raw_tok[0] = anchor;
    raw_par[0] = static_cast<int8_t>(-1);
    raw_dep[0] = 0u;
    raw_prob[0] = 1.0f;
    est_reach[0] = 1.0;

    auto ensure_node_base = [&](int u) noexcept {
        if (base_ready[u]) return;
        base_ready[u] = true;
        base_n[u] = 0;
        coll_p[u] = 0.0;
        const int du = static_cast<int>(raw_dep[u]);
        if (du < 0 || du >= view.ndraft) return;
        float scores[kDf2TopK];
        score_df2_bilinear_row(view, raw_tok[u], du, scores);

        const int32_t* toptok = view.toptok + static_cast<size_t>(du) * kDf2TopK;
        float mx = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < kDf2TopK; ++j) {
            const int32_t tok = toptok[j];
            if (tok >= 0 && static_cast<int64_t>(tok) < view.vocab_size && std::isfinite(scores[j])) {
                if (scores[j] > mx) mx = scores[j];
            }
        }
        if (!std::isfinite(mx)) return;

        double w_sum = 0.0;
        int m = 0;
        for (int j = 0; j < kDf2TopK; ++j) {
            const int32_t tok = toptok[j];
            if (tok < 0 || static_cast<int64_t>(tok) >= view.vocab_size || !std::isfinite(scores[j])) continue;
            const double w = std::exp((static_cast<double>(scores[j]) - static_cast<double>(mx)) * inv_temp);
            if (!(w > 0.0) || !std::isfinite(w)) continue;
            int at = -1;
            for (int k = 0; k < m; ++k) {
                if (base_ids[u][k] == tok) {
                    at = k;
                    break;
                }
            }
            if (at >= 0) {
                base_p[u][at] += w;
            } else {
                base_ids[u][m] = tok;
                base_p[u][m] = w;
                ++m;
            }
            w_sum += w;
        }
        if (m <= 0 || !(w_sum > 0.0) || !std::isfinite(w_sum)) {
            base_n[u] = 0;
            coll_p[u] = 0.0;
            return;
        }
        const double inv_w = 1.0 / w_sum;
        double c_sum = 0.0;
        for (int k = 0; k < m; ++k) {
            base_p[u][k] *= inv_w;
            c_sum += base_p[u][k] * base_p[u][k];
        }
        base_n[u] = m;
        coll_p[u] = c_sum;
    };

    // Strictly F_{t-1}-measurable first-child Leviathan acceptance proxy (depends only on coll_p[u] and depth).
    auto a_first_for = [&](int u) noexcept -> double {
        const double clamped_c = std::clamp(coll_p[u], 0.05, 0.96);
        const int du = static_cast<int>(raw_dep[u]);
        return (du == 0) ? std::clamp(0.54 + 0.38 * clamped_c, 0.56, 0.92)
                         : std::clamp(0.46 + 0.42 * clamped_c, 0.48, 0.88);
    };

    int n_nodes = 1;
    int n_branch_nodes = 0;
    uint32_t draw_step = 0;

    // Shared filtration-safe without-replacement child draw from node u.
    // `child_reach` MUST be F_{t-1}-measurable (computed before drawing child v; never scaled by base_p[chosen_k]).
    auto draw_child_from_node = [&](int u, double child_reach) noexcept -> int {
        double unused_sum = 0.0;
        int best_unused_k = -1;
        double best_unused_p = -1.0;
        for (int k = 0; k < base_n[u]; ++k) {
            if ((used_mask[u] & static_cast<uint16_t>(1u << k)) != 0u) continue;
            if (base_p[u][k] > 0.0) {
                unused_sum += base_p[u][k];
                if (base_p[u][k] > best_unused_p) {
                    best_unused_p = base_p[u][k];
                    best_unused_k = k;
                }
            }
        }
        if (best_unused_k < 0 || !(unused_sum > 0.0)) return -1;

        SoloTree16Proposal q_prop{};
        int cand_k_map[kDf2TopK] = {};
        const double inv_unused = 1.0 / unused_sum;
        for (int k = 0; k < base_n[u]; ++k) {
            if ((used_mask[u] & static_cast<uint16_t>(1u << k)) != 0u) continue;
            if (!(base_p[u][k] > 0.0)) continue;
            const float qp_f = static_cast<float>(base_p[u][k] * inv_unused);
            if (qp_f > 0.0f && std::isfinite(qp_f)) {
                q_prop.q_ids[q_prop.q_n] = base_ids[u][k];
                q_prop.q_p[q_prop.q_n] = qp_f;
                cand_k_map[q_prop.q_n] = k;
                ++q_prop.q_n;
            }
        }
        if (q_prop.q_n == 0) {
            q_prop.q_ids[0] = base_ids[u][best_unused_k];
            q_prop.q_p[0] = 1.0f;
            cand_k_map[0] = best_unused_k;
            q_prop.q_n = 1;
        }

        // Sample child from the EXACT double-normalized stored float q_prop.q_p so draft law == verifier q_j
        // to full 53-bit IEEE-754 double precision.
        double q_sum = 0.0;
        for (int m = 0; m < q_prop.q_n; ++m) q_sum += static_cast<double>(q_prop.q_p[m]);
        const double u_draw = philox_uniform_f64(seed, counter, draw_step++);
        const double target = u_draw * q_sum;
        double cum = 0.0;
        int chosen_m = q_prop.q_n - 1;
        for (int m = 0; m < q_prop.q_n; ++m) {
            cum += static_cast<double>(q_prop.q_p[m]);
            if (target < cum) {
                chosen_m = m;
                break;
            }
        }
        const int chosen_k = cand_k_map[chosen_m];

        const int v = n_nodes++;
        raw_tok[v] = base_ids[u][chosen_k];
        raw_par[v] = static_cast<int8_t>(u);
        raw_dep[v] = static_cast<uint8_t>(raw_dep[u] + 1u);
        raw_prob[v] = static_cast<float>(base_p[u][chosen_k]);
        raw_prop[v] = q_prop;
        if (raw_nch[u] == 1) ++n_branch_nodes;
        raw_ch[u][raw_nch[u]++] = static_cast<uint8_t>(v);
        used_mask[u] |= static_cast<uint16_t>(1u << chosen_k);
        est_reach[v] = child_reach;
        return v;
    };

    // Phase 1 (unified across M=8/12/16): draw root's first child 0 -> 1 with est_reach[1] = a_first_for(0).
    // All remaining target_nodes - 2 nodes compete fairly in Phase 2 on expected accepted-token marginal gain:
    // high-confidence steps naturally grow a full depth-7 spine first, while uncertain steps allocate slots to
    // high-value residual siblings and their continuations instead of wasting budget on low-survival tail depth.
    ensure_node_base(0);
    (void) draw_child_from_node(0, a_first_for(0));

    // Phase 2: Unified F_{t-1}-measurable marginal gain expansion (no 1e-6 rem_mass cutoff so sharp long-ctx
    // distributions still fill the fixed ICB bucket).
    while (n_nodes < target_nodes) {
        int best_u = -1;
        double best_gain = -1.0;
        double best_next_reach = 0.0;

        for (int u = 0; u < n_nodes; ++u) {
            const int du = static_cast<int>(raw_dep[u]);
            if (du >= view.ndraft) continue;
            if (static_cast<int>(raw_nch[u]) >= solo_tree16_width_cap_for_depth(du, eff_width)) continue;
            if (raw_nch[u] == 1 && n_branch_nodes >= 7) continue;
            ensure_node_base(u);

            double unused_sum = 0.0;
            int best_unused_k = -1;
            double best_unused_p = -1.0;
            for (int k = 0; k < base_n[u]; ++k) {
                if ((used_mask[u] & static_cast<uint16_t>(1u << k)) != 0u) continue;
                if (base_p[u][k] > 0.0) {
                    unused_sum += base_p[u][k];
                    if (base_p[u][k] > best_unused_p) {
                        best_unused_p = base_p[u][k];
                        best_unused_k = k;
                    }
                }
            }
            if (best_unused_k < 0 || !(unused_sum > 0.0)) continue;

            const double top1_wor = std::clamp(best_unused_p / unused_sum, 0.0, 1.0);
            const double decay_pow = std::pow(eff_decay, static_cast<double>(du));
            double next_reach = 0.0;
            if (raw_nch[u] == 0) {
                next_reach = est_reach[u] * a_first_for(u);
            } else {
                const double a1 = a_first_for(u);
                const double fail_rate = (1.0 - a1) / std::max(0.25, 1.0 - coll_p[u]);
                const double p_wor_accept = std::min(1.0, unused_sum * fail_rate) * (0.45 + 0.55 * top1_wor);
                next_reach = est_reach[u] * p_wor_accept;
            }
            const double gain = next_reach * decay_pow;
            if (gain > best_gain) {
                best_gain = gain;
                best_u = u;
                best_next_reach = next_reach;
            }
        }

        if (best_u < 0) break;
        if (draw_child_from_node(best_u, best_next_reach) < 0) break;
    }

    if (n_nodes < 2) return false;
    rebuild_solo_tree16_dfs_preserve_order(n_nodes, raw_par, raw_ch, raw_nch, raw_tok, raw_prob, raw_prop, out);
    return out.valid;
}

#if defined(STRATA_GPU_METAL) && !defined(STRATA_POLY_SOLO_TREE16_STANDALONE)
bool Qwen4::build_solo_residual_tree16(int32_t anchor, int max_nodes, float draw_temp, uint64_t seed,
                                       uint64_t counter, SoloResidualTree16Result& out) const {
    out = SoloResidualTree16Result{};
    if (!tree16_residual_en_ || !df2_ || !tree16_verify_supported()) return false;
    const DFlash2Drafter::SoloDf2SelectorView view = df2_->solo_selector_view();
    if (!view.valid() || view.ndraft < 2) return false;
    return strata::poly::build_solo_residual_tree16(
        view, anchor, max_nodes, tree16_width_, tree16_decay_, draw_temp, seed, counter, out);
}

bool MuseGlimmer::build_solo_residual_tree16(int32_t anchor, int max_nodes, float draw_temp, uint64_t seed,
                                             uint64_t counter, SoloResidualTree16Result& out) const {
    out = SoloResidualTree16Result{};
    if (!tree16_residual_en_ || !df2_ || !tree16_verify_supported()) return false;
    const DFlash2Drafter::SoloDf2SelectorView view = df2_->solo_selector_view();
    if (!view.valid() || view.ndraft < 2) return false;
    return strata::poly::build_solo_residual_tree16(
        view, anchor, max_nodes, tree16_width_, tree16_decay_, draw_temp, seed, counter, out);
}
#endif

}  // namespace strata::poly
