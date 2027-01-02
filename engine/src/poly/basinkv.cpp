// src/poly/basinkv.cpp - host-side configuration, partitioning, footprint estimation,
// WHT sign generation, and CPU-only stub lifecycle for BasinKV.
#include "basinkv.hpp"

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstring>
#include <stdexcept>
#include <string>

#if !defined(__SYCL_DEVICE_ONLY__) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#if defined(__x86_64__) || defined(_M_X64)
#define STRATA_BASINKV_X86_SIMD 1
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define STRATA_BASINKV_TARGET_AVX2 __declspec(noinline)
#define STRATA_BASINKV_TARGET_AVX512 __declspec(noinline)
#define STRATA_BASINKV_INLINE_AVX2 __forceinline
#define STRATA_BASINKV_INLINE_AVX512 __forceinline
#else
#include <cpuid.h>
#define STRATA_BASINKV_TARGET_AVX2 __attribute__((noinline, target("avx2,f16c")))
#define STRATA_BASINKV_TARGET_AVX512 __attribute__((noinline, target("avx512f,avx2,f16c")))
#define STRATA_BASINKV_INLINE_AVX2 inline __attribute__((always_inline, target("avx2,f16c")))
#define STRATA_BASINKV_INLINE_AVX512 inline __attribute__((always_inline, target("avx512f,avx2,f16c")))
#endif
#elif defined(__aarch64__) && defined(__ARM_NEON)
#define STRATA_BASINKV_NEON_SIMD 1
#include <arm_neon.h>
#endif
#endif

namespace strata::poly {

namespace {

constexpr int32_t kMaxSparseSlots = 2048;
constexpr int32_t kMaxTransferCap = 64;

uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Pure standard C++ IEEE-754 binary16 -> binary32 conversion (normal, subnormal, zero, Inf, NaN).
float f16_bits_to_f32(uint16_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp  = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x03FFu;
    uint32_t f32 = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f32 = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            const uint32_t f32_exp = static_cast<uint32_t>(e + 127);
            f32 = sign | (f32_exp << 23) | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        f32 = sign | 0x7F800000u | (mant << 13);
        if (mant != 0u) f32 |= 0x00400000u;
    } else {
        const uint32_t f32_exp = exp + (127u - 15u);
        f32 = sign | (f32_exp << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f32, sizeof(float));
    return out;
}

uint16_t f32_to_f16_bits(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp_u = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp_u == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? (0x0200u | (mant >> 13)) : 0u));
    }
    const int32_t exp = static_cast<int32_t>(exp_u) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t mask = (1u << shift) - 1u;
        const uint32_t rem = mant & mask;
        uint32_t half_m = mant >> shift;
        if (rem > round_bit || (rem == round_bit && (half_m & 1u))) ++half_m;
        return static_cast<uint16_t>(sign | half_m);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t half_m = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        ++half_m;
        if (half_m == 0x0400u) {
            half_m = 0u;
            if (exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_m);
}

void fwht_inplace_f32(float* v, int32_t n) noexcept {
    for (int32_t len = 1; len < n; len <<= 1) {
        for (int32_t i = 0; i < n; i += (len << 1)) {
            for (int32_t j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

#if defined(STRATA_BASINKV_X86_SIMD)

enum class BasinSimdLevel : int {
    kScalar = 0,
    kAvx2   = 1,
    kAvx512 = 2,
};

BasinSimdLevel detect_simd_level() noexcept {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
#if defined(_MSC_VER) && !defined(__clang__)
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    const unsigned int max_leaf = static_cast<unsigned int>(regs[0]);
    if (max_leaf < 7u) return BasinSimdLevel::kScalar;
    __cpuid(regs, 1);
    ecx = static_cast<unsigned int>(regs[2]);
    // Require AVX (28), OSXSAVE (27), and F16C (29).
    if ((ecx & ((1u << 27) | (1u << 28) | (1u << 29))) != ((1u << 27) | (1u << 28) | (1u << 29))) {
        return BasinSimdLevel::kScalar;
    }
    const uint64_t xcr0 = _xgetbv(0u);
    if ((xcr0 & 0x6ULL) != 0x6ULL) return BasinSimdLevel::kScalar;
    __cpuidex(regs, 7, 0);
    ebx = static_cast<unsigned int>(regs[1]);
#else
    const unsigned int max_leaf = __get_cpuid_max(0u, nullptr);
    if (max_leaf < 7u) return BasinSimdLevel::kScalar;
    if (!__get_cpuid(1u, &eax, &ebx, &ecx, &edx)) return BasinSimdLevel::kScalar;
    if ((ecx & ((1u << 27) | (1u << 28) | (1u << 29))) != ((1u << 27) | (1u << 28) | (1u << 29))) {
        return BasinSimdLevel::kScalar;
    }
    unsigned int xlo = 0, xhi = 0;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0u));
    const uint64_t xcr0 = (static_cast<uint64_t>(xhi) << 32) | static_cast<uint64_t>(xlo);
    if ((xcr0 & 0x6ULL) != 0x6ULL) return BasinSimdLevel::kScalar;
    if (!__get_cpuid_count(7u, 0u, &eax, &ebx, &ecx, &edx)) return BasinSimdLevel::kScalar;
#endif
    if ((ebx & (1u << 5)) == 0u) return BasinSimdLevel::kScalar;  // AVX2
    if ((ebx & (1u << 16)) != 0u && (xcr0 & 0xE6ULL) == 0xE6ULL) {
        return BasinSimdLevel::kAvx512;  // AVX-512F + OS ZMM state
    }
    return BasinSimdLevel::kAvx2;
}

BasinSimdLevel active_simd_level() noexcept {
    static const BasinSimdLevel level = detect_simd_level();
    return level;
}

STRATA_BASINKV_INLINE_AVX2 float hmax_ps_256(const __m256& v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, 0x55));
    return _mm_cvtss_f32(m);
}

STRATA_BASINKV_INLINE_AVX512 float hmax_ps_512(const __m512& v) noexcept {
    const __m256 lo = _mm512_castps512_ps256(v);
    const __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
    const __m256 m8 = _mm256_max_ps(lo, hi);
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 0x55));
    return _mm_cvtss_f32(m4);
}

STRATA_BASINKV_INLINE_AVX2 void butterfly_from_8_avx2(float* buf, int32_t n) noexcept {
    for (int32_t len = 8; len < n; len <<= 1) {
        for (int32_t i = 0; i < n; i += (len << 1)) {
            for (int32_t j = 0; j < len; j += 8) {
                const __m256 a = _mm256_loadu_ps(buf + i + j);
                const __m256 b = _mm256_loadu_ps(buf + i + j + len);
                _mm256_storeu_ps(buf + i + j, _mm256_add_ps(a, b));
                _mm256_storeu_ps(buf + i + j + len, _mm256_sub_ps(a, b));
            }
        }
    }
}

STRATA_BASINKV_INLINE_AVX512 void fwht16_inplace_avx512(__m512& x, const __m512i& sign1, const __m512i& sign2,
                                                        const __m512i& sign4, const __m512i& sign8) noexcept {
    x = _mm512_add_ps(_mm512_moveldup_ps(x),
                      _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(_mm512_movehdup_ps(x)), sign1)));
    x = _mm512_add_ps(
        _mm512_shuffle_ps(x, x, 0x44),
        _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(_mm512_shuffle_ps(x, x, 0xEE)), sign2)));
    x = _mm512_add_ps(
        _mm512_shuffle_f32x4(x, x, 0xA0),
        _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(_mm512_shuffle_f32x4(x, x, 0xF5)), sign4)));
    x = _mm512_add_ps(
        _mm512_shuffle_f32x4(x, x, 0x44),
        _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(_mm512_shuffle_f32x4(x, x, 0xEE)), sign8)));
}

STRATA_BASINKV_INLINE_AVX2 void quant_q8_8_avx2(const __m256& f, const __m256& vinv, const __m256& vneg127,
                                                const __m256& vpos127, __m256i& out) noexcept {
    const __m256 r = _mm256_round_ps(_mm256_mul_ps(f, vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    out = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(r, vneg127), vpos127));
}

STRATA_BASINKV_TARGET_AVX2 void quantize_vec_f16_int8_avx2(const uint16_t* src_f16, int32_t head_dim,
                                                           int8_t* dst_q, float* out_scale) noexcept {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vneg127 = _mm256_set1_ps(-127.0f);
    const __m256 vpos127 = _mm256_set1_ps(127.0f);
    __m256 vmax = _mm256_setzero_ps();
    float vals[2048];
    const bool cached = head_dim <= 2048;

    int32_t d = 0;
    for (; d + 8 <= head_dim; d += 8) {
        const __m256 x = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_f16 + d)));
        if (cached) _mm256_storeu_ps(vals + d, x);
        // x86 VMAXPS returns the second operand when the first is NaN, matching scalar `if (a > mk) mk = a`.
        vmax = _mm256_max_ps(_mm256_and_ps(x, absmask), vmax);
    }
    float mk = hmax_ps_256(vmax);
    for (; d < head_dim; ++d) {
        const float x = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(src_f16[d]))));
        if (cached) vals[d] = x;
        const float a = std::fabs(x);
        if (a > mk) mk = a;
    }

    const float scale = std::fmax(mk / 127.0f, 1e-7f);
    const float inv = 1.0f / scale;
    *out_scale = scale;
    const __m256 vinv = _mm256_set1_ps(inv);

    d = 0;
    for (; d + 16 <= head_dim; d += 16) {
        const __m256 x0 = cached ? _mm256_loadu_ps(vals + d)
                                 : _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_f16 + d)));
        const __m256 x1 = cached ? _mm256_loadu_ps(vals + d + 8)
                                 : _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_f16 + d + 8)));
        const __m256 q0 = _mm256_min_ps(
            _mm256_max_ps(_mm256_round_ps(_mm256_mul_ps(x0, vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                          vneg127),
            vpos127);
        const __m256 q1 = _mm256_min_ps(
            _mm256_max_ps(_mm256_round_ps(_mm256_mul_ps(x1, vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                          vneg127),
            vpos127);
        const __m256i i0 = _mm256_cvttps_epi32(q0);
        const __m256i i1 = _mm256_cvttps_epi32(q1);
        const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        const __m128i p8 = _mm_packs_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_q + d), p8);
    }
    for (; d < head_dim; ++d) {
        const float x = cached ? vals[d]
                               : _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(src_f16[d]))));
        const float q = std::fmin(std::fmax(std::rintf(x * inv), -127.0f), 127.0f);
        dst_q[d] = static_cast<int8_t>(static_cast<int>(q));
    }
}

STRATA_BASINKV_TARGET_AVX512 void quantize_vec_f16_int8_avx512(const uint16_t* src_f16, int32_t head_dim,
                                                               int8_t* dst_q, float* out_scale) noexcept {
    const __m512i absmask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512 vneg127 = _mm512_set1_ps(-127.0f);
    const __m512 vpos127 = _mm512_set1_ps(127.0f);
    __m512 vmax = _mm512_setzero_ps();
    float vals[2048];
    const bool cached = head_dim <= 2048;

    int32_t d = 0;
    for (; d + 16 <= head_dim; d += 16) {
        const __m512 x = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_f16 + d)));
        if (cached) _mm512_storeu_ps(vals + d, x);
        const __m512 ax = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x), absmask));
        vmax = _mm512_max_ps(ax, vmax);
    }
    float mk = hmax_ps_512(vmax);
    for (; d < head_dim; ++d) {
        const float x = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(src_f16[d]))));
        if (cached) vals[d] = x;
        const float a = std::fabs(x);
        if (a > mk) mk = a;
    }

    const float scale = std::fmax(mk / 127.0f, 1e-7f);
    const float inv = 1.0f / scale;
    *out_scale = scale;
    const __m512 vinv = _mm512_set1_ps(inv);

    d = 0;
    for (; d + 16 <= head_dim; d += 16) {
        const __m512 x = cached ? _mm512_loadu_ps(vals + d)
                                : _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_f16 + d)));
        const __m512 q = _mm512_min_ps(
            _mm512_max_ps(_mm512_roundscale_ps(_mm512_mul_ps(x, vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                          vneg127),
            vpos127);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_q + d), _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(q)));
    }
    for (; d < head_dim; ++d) {
        const float x = cached ? vals[d]
                               : _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(src_f16[d]))));
        const float q = std::fmin(std::fmax(std::rintf(x * inv), -127.0f), 127.0f);
        dst_q[d] = static_cast<int8_t>(static_cast<int>(q));
    }
}

STRATA_BASINKV_TARGET_AVX2 void quantize_vec_f16_wht4_avx2(const uint16_t* src_f16, const float* wht_signs,
                                                           int32_t head_dim, uint8_t* dst_packed,
                                                           float* out_scale) noexcept {
    const __m256 sign1 = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 sign2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 sign4 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);

    float v[512];
    // Load FP16, apply signs, and run stages len=1, 2, 4 in registers per 8-element chunk.
    for (int32_t d = 0; d < head_dim; d += 8) {
        __m256 x = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_f16 + d))),
                                 _mm256_loadu_ps(wht_signs + d));
        x = _mm256_add_ps(_mm256_moveldup_ps(x), _mm256_xor_ps(_mm256_movehdup_ps(x), sign1));
        x = _mm256_add_ps(_mm256_shuffle_ps(x, x, 0x44), _mm256_xor_ps(_mm256_shuffle_ps(x, x, 0xEE), sign2));
        x = _mm256_add_ps(_mm256_permute2f128_ps(x, x, 0x00), _mm256_xor_ps(_mm256_permute2f128_ps(x, x, 0x11), sign4));
        _mm256_storeu_ps(v + d, x);
    }

    float inv_sqrt = 0.125f;
    if (head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512) {
        butterfly_from_8_avx2(v, head_dim);
        inv_sqrt = (head_dim == 512) ? 0.04419417382415922f :
                   (head_dim == 256) ? 0.0625f :
                   (head_dim == 128) ? 0.08838834764831845f :
                                       0.125f;
    } else {
        for (int32_t off = 0; off < head_dim; off += 64) {
            butterfly_from_8_avx2(v + off, 64);
        }
        inv_sqrt = 0.125f;
    }

    const __m256 vinv_sqrt = _mm256_set1_ps(inv_sqrt);
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 vmax = _mm256_setzero_ps();
    __m256 nan_any = _mm256_setzero_ps();
    for (int32_t d = 0; d < head_dim; d += 8) {
        const __m256 x = _mm256_mul_ps(_mm256_loadu_ps(v + d), vinv_sqrt);
        _mm256_storeu_ps(v + d, x);
        nan_any = _mm256_or_ps(nan_any, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
        vmax = _mm256_max_ps(_mm256_and_ps(x, absmask), vmax);
    }
    const bool has_nan = _mm256_movemask_ps(nan_any) != 0;
    const float scale = has_nan ? 1e-30f : std::fmax(hmax_ps_256(vmax) / 7.0f, 1e-30f);
    *out_scale = scale;

    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 vneg7 = _mm256_set1_ps(-7.0f);
    const __m256 vpos7 = _mm256_set1_ps(7.0f);
    const __m256i v8 = _mm256_set1_epi32(8);
    const __m128i nib_mul = _mm_set1_epi16(0x1001);
    for (int32_t d = 0; d < head_dim; d += 16) {
        const __m256 q0 = _mm256_min_ps(
            _mm256_max_ps(_mm256_round_ps(_mm256_div_ps(_mm256_loadu_ps(v + d), vscale),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                          vneg7),
            vpos7);
        const __m256 q1 = _mm256_min_ps(
            _mm256_max_ps(_mm256_round_ps(_mm256_div_ps(_mm256_loadu_ps(v + d + 8), vscale),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                          vneg7),
            vpos7);
        const __m256i i0 = _mm256_add_epi32(_mm256_cvttps_epi32(q0), v8);
        const __m256i i1 = _mm256_add_epi32(_mm256_cvttps_epi32(q1), v8);
        const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        const __m128i nibs = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
        const __m128i pairs = _mm_maddubs_epi16(nibs, nib_mul);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_packed + (d >> 1)), _mm_packus_epi16(pairs, pairs));
    }
}

STRATA_BASINKV_TARGET_AVX512 void quantize_vec_f16_wht4_avx512(const uint16_t* src_f16, const float* wht_signs,
                                                               int32_t head_dim, uint8_t* dst_packed,
                                                               float* out_scale) noexcept {
    constexpr int32_t kS = static_cast<int32_t>(0x80000000u);
    const __m512i sign1 = _mm512_setr_epi32(0, kS, 0, kS, 0, kS, 0, kS, 0, kS, 0, kS, 0, kS, 0, kS);
    const __m512i sign2 = _mm512_setr_epi32(0, 0, kS, kS, 0, 0, kS, kS, 0, 0, kS, kS, 0, 0, kS, kS);
    const __m512i sign4 = _mm512_setr_epi32(0, 0, 0, 0, kS, kS, kS, kS, 0, 0, 0, 0, kS, kS, kS, kS);
    const __m512i sign8 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, kS, kS, kS, kS, kS, kS, kS, kS);

    float v[512];
    // Complete each 64-element block (stages len=1..32) purely in 4 ZMM registers.
    for (int32_t off = 0; off < head_dim; off += 64) {
        __m512 r0 = _mm512_mul_ps(
            _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_f16 + off))),
            _mm512_loadu_ps(wht_signs + off));
        __m512 r1 = _mm512_mul_ps(
            _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_f16 + off + 16))),
            _mm512_loadu_ps(wht_signs + off + 16));
        __m512 r2 = _mm512_mul_ps(
            _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_f16 + off + 32))),
            _mm512_loadu_ps(wht_signs + off + 32));
        __m512 r3 = _mm512_mul_ps(
            _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_f16 + off + 48))),
            _mm512_loadu_ps(wht_signs + off + 48));
        fwht16_inplace_avx512(r0, sign1, sign2, sign4, sign8);
        fwht16_inplace_avx512(r1, sign1, sign2, sign4, sign8);
        fwht16_inplace_avx512(r2, sign1, sign2, sign4, sign8);
        fwht16_inplace_avx512(r3, sign1, sign2, sign4, sign8);
        // Stage len=16
        const __m512 a0 = _mm512_add_ps(r0, r1), a1 = _mm512_sub_ps(r0, r1);
        const __m512 a2 = _mm512_add_ps(r2, r3), a3 = _mm512_sub_ps(r2, r3);
        // Stage len=32
        _mm512_storeu_ps(v + off,      _mm512_add_ps(a0, a2));
        _mm512_storeu_ps(v + off + 16, _mm512_add_ps(a1, a3));
        _mm512_storeu_ps(v + off + 32, _mm512_sub_ps(a0, a2));
        _mm512_storeu_ps(v + off + 48, _mm512_sub_ps(a1, a3));
    }

    float inv_sqrt = 0.125f;
    if (head_dim == 128 || head_dim == 256 || head_dim == 512) {
        for (int32_t len = 64; len < head_dim; len <<= 1) {
            for (int32_t i = 0; i < head_dim; i += (len << 1)) {
                for (int32_t j = 0; j < len; j += 16) {
                    const __m512 a = _mm512_loadu_ps(v + i + j);
                    const __m512 b = _mm512_loadu_ps(v + i + j + len);
                    _mm512_storeu_ps(v + i + j, _mm512_add_ps(a, b));
                    _mm512_storeu_ps(v + i + j + len, _mm512_sub_ps(a, b));
                }
            }
        }
        inv_sqrt = (head_dim == 512) ? 0.04419417382415922f :
                   (head_dim == 256) ? 0.0625f :
                                       0.08838834764831845f;
    }

    const __m512 vinv_sqrt = _mm512_set1_ps(inv_sqrt);
    const __m512i absmask = _mm512_set1_epi32(0x7FFFFFFF);
    __m512 vmax = _mm512_setzero_ps();
    __mmask16 nan_mask = 0;
    for (int32_t d = 0; d < head_dim; d += 16) {
        const __m512 x = _mm512_mul_ps(_mm512_loadu_ps(v + d), vinv_sqrt);
        _mm512_storeu_ps(v + d, x);
        nan_mask = static_cast<__mmask16>(nan_mask | _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q));
        vmax = _mm512_max_ps(_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x), absmask)), vmax);
    }
    const float scale = (nan_mask != 0) ? 1e-30f : std::fmax(hmax_ps_512(vmax) / 7.0f, 1e-30f);
    *out_scale = scale;

    const __m512 vscale = _mm512_set1_ps(scale);
    const __m512 vneg7 = _mm512_set1_ps(-7.0f);
    const __m512 vpos7 = _mm512_set1_ps(7.0f);
    const __m512i v8 = _mm512_set1_epi32(8);
    const __m128i nib_mul = _mm_set1_epi16(0x1001);
    for (int32_t d = 0; d < head_dim; d += 16) {
        const __m512 q = _mm512_min_ps(
            _mm512_max_ps(_mm512_roundscale_ps(_mm512_div_ps(_mm512_loadu_ps(v + d), vscale),
                                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                          vneg7),
            vpos7);
        const __m128i nibs = _mm512_cvtepi32_epi8(_mm512_add_epi32(_mm512_cvttps_epi32(q), v8));
        const __m128i pairs = _mm_maddubs_epi16(nibs, nib_mul);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_packed + (d >> 1)), _mm_packus_epi16(pairs, pairs));
    }
}

STRATA_BASINKV_TARGET_AVX2 void dequant_q8_rows_to_f16_avx2(const int8_t* codes, const uint16_t* scales,
                                                            int64_t n_groups, uint16_t* dst_f16) noexcept {
    for (int64_t g = 0; g < n_groups; ++g) {
        const __m256 vsc = _mm256_set1_ps(
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(scales[static_cast<size_t>(g)])))));
        const int8_t* c = codes + static_cast<size_t>(g) * 32u;
        uint16_t* o = dst_f16 + static_cast<size_t>(g) * 32u;
        for (int j = 0; j < 32; j += 8) {
            const __m256 f = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c + j)))),
                vsc);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o + j), _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT));
        }
    }
}

STRATA_BASINKV_TARGET_AVX512 void dequant_q8_rows_to_f16_avx512(const int8_t* codes, const uint16_t* scales,
                                                                int64_t n_groups, uint16_t* dst_f16) noexcept {
    for (int64_t g = 0; g < n_groups; ++g) {
        const __m512 vsc = _mm512_set1_ps(
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(scales[static_cast<size_t>(g)])))));
        const int8_t* c = codes + static_cast<size_t>(g) * 32u;
        uint16_t* o = dst_f16 + static_cast<size_t>(g) * 32u;
        const __m512 f0 = _mm512_mul_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c)))), vsc);
        const __m512 f1 = _mm512_mul_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 16)))), vsc);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(o), _mm512_cvtps_ph(f0, _MM_FROUND_TO_NEAREST_INT));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(o + 16), _mm512_cvtps_ph(f1, _MM_FROUND_TO_NEAREST_INT));
    }
}

STRATA_BASINKV_TARGET_AVX2 void quantize_f16_rows_to_q8_avx2(const uint16_t* src_f16, int64_t n_groups,
                                                             int8_t* dst_codes, uint16_t* dst_scales) noexcept {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vneg127 = _mm256_set1_ps(-127.0f);
    const __m256 vpos127 = _mm256_set1_ps(127.0f);
    const __m256 vzero = _mm256_setzero_ps();
    for (int64_t g = 0; g < n_groups; ++g) {
        const uint16_t* s = src_f16 + static_cast<size_t>(g) * 32u;
        const __m256 f0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s)));
        const __m256 f1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 8)));
        const __m256 f2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16)));
        const __m256 f3 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 24)));
        __m256 vmax = _mm256_max_ps(_mm256_and_ps(f0, absmask), vzero);
        vmax = _mm256_max_ps(_mm256_and_ps(f1, absmask), vmax);
        vmax = _mm256_max_ps(_mm256_and_ps(f2, absmask), vmax);
        vmax = _mm256_max_ps(_mm256_and_ps(f3, absmask), vmax);
        const float d = hmax_ps_256(vmax) / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst_scales[static_cast<size_t>(g)] = static_cast<uint16_t>(
            _mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT)));
        const __m256 vinv = _mm256_set1_ps(inv);
        __m256i i0, i1, i2, i3;
        quant_q8_8_avx2(f0, vinv, vneg127, vpos127, i0);
        quant_q8_8_avx2(f1, vinv, vneg127, vpos127, i1);
        quant_q8_8_avx2(f2, vinv, vneg127, vpos127, i2);
        quant_q8_8_avx2(f3, vinv, vneg127, vpos127, i3);
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        int8_t* c = dst_codes + static_cast<size_t>(g) * 32u;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(c),
                         _mm_packs_epi16(_mm256_castsi256_si128(p01), _mm256_extracti128_si256(p01, 1)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(c + 16),
                         _mm_packs_epi16(_mm256_castsi256_si128(p23), _mm256_extracti128_si256(p23, 1)));
    }
}

STRATA_BASINKV_TARGET_AVX512 void quantize_f16_rows_to_q8_avx512(const uint16_t* src_f16, int64_t n_groups,
                                                                 int8_t* dst_codes, uint16_t* dst_scales) noexcept {
    const __m512i absmask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512 vneg127 = _mm512_set1_ps(-127.0f);
    const __m512 vpos127 = _mm512_set1_ps(127.0f);
    const __m512 vzero = _mm512_setzero_ps();
    for (int64_t g = 0; g < n_groups; ++g) {
        const uint16_t* s = src_f16 + static_cast<size_t>(g) * 32u;
        const __m512 f0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s)));
        const __m512 f1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 16)));
        __m512 vmax = _mm512_max_ps(_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(f0), absmask)), vzero);
        vmax = _mm512_max_ps(_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(f1), absmask)), vmax);
        const float d = hmax_ps_512(vmax) / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst_scales[static_cast<size_t>(g)] = static_cast<uint16_t>(
            _mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT)));
        const __m512 vinv = _mm512_set1_ps(inv);
        const __m512 q0 = _mm512_min_ps(
            _mm512_max_ps(_mm512_roundscale_ps(_mm512_mul_ps(f0, vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                          vneg127),
            vpos127);
        const __m512 q1 = _mm512_min_ps(
            _mm512_max_ps(_mm512_roundscale_ps(_mm512_mul_ps(f1, vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                          vneg127),
            vpos127);
        int8_t* c = dst_codes + static_cast<size_t>(g) * 32u;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(c), _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(q0)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(c + 16), _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(q1)));
    }
}

#elif defined(STRATA_BASINKV_NEON_SIMD)

inline float32x4_t load_f16x4_neon(const uint16_t* p) noexcept {
    float16x4_t h;
    std::memcpy(&h, p, sizeof(h));
    return vcvt_f32_f16(h);
}

inline void store_f16x4_neon(uint16_t* p, float32x4_t v) noexcept {
    const float16x4_t h = vcvt_f16_f32(v);
    std::memcpy(p, &h, sizeof(h));
}

void quantize_vec_f16_int8_neon(const uint16_t* src_f16, int32_t head_dim,
                                int8_t* dst_q, float* out_scale) noexcept {
    float vals[2048];
    const bool cached = head_dim <= 2048;
    float32x4_t vmax = vdupq_n_f32(0.0f);
    int32_t d = 0;
    for (; d + 4 <= head_dim; d += 4) {
        const float32x4_t x = load_f16x4_neon(src_f16 + d);
        if (cached) vst1q_f32(vals + d, x);
        vmax = vmaxnmq_f32(vmax, vabsq_f32(x));
    }
    float mk = vmaxnmvq_f32(vmax);
    for (; d < head_dim; ++d) {
        const float x = f16_bits_to_f32(src_f16[d]);
        if (cached) vals[d] = x;
        const float a = std::fabs(x);
        if (a > mk) mk = a;
    }
    const float scale = std::fmax(mk / 127.0f, 1e-7f);
    const float inv = 1.0f / scale;
    *out_scale = scale;
    const float32x4_t vinv = vdupq_n_f32(inv);
    const float32x4_t vneg127 = vdupq_n_f32(-127.0f);
    const float32x4_t vpos127 = vdupq_n_f32(127.0f);
    d = 0;
    for (; d + 8 <= head_dim; d += 8) {
        const float32x4_t x0 = cached ? vld1q_f32(vals + d) : load_f16x4_neon(src_f16 + d);
        const float32x4_t x1 = cached ? vld1q_f32(vals + d + 4) : load_f16x4_neon(src_f16 + d + 4);
        const int32x4_t i0 = vcvtq_s32_f32(vminnmq_f32(vmaxnmq_f32(vrndnq_f32(vmulq_f32(x0, vinv)), vneg127), vpos127));
        const int32x4_t i1 = vcvtq_s32_f32(vminnmq_f32(vmaxnmq_f32(vrndnq_f32(vmulq_f32(x1, vinv)), vneg127), vpos127));
        const int16x8_t p16 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        vst1_s8(dst_q + d, vqmovn_s16(p16));
    }
    for (; d < head_dim; ++d) {
        const float x = cached ? vals[d] : f16_bits_to_f32(src_f16[d]);
        const float q = std::fmin(std::fmax(std::rintf(x * inv), -127.0f), 127.0f);
        dst_q[d] = static_cast<int8_t>(static_cast<int>(q));
    }
}

void dequant_q8_rows_to_f16_neon(const int8_t* codes, const uint16_t* scales,
                                 int64_t n_groups, uint16_t* dst_f16) noexcept {
    for (int64_t g = 0; g < n_groups; ++g) {
        const float32x4_t vsc = vdupq_n_f32(f16_bits_to_f32(scales[static_cast<size_t>(g)]));
        const int8_t* c = codes + static_cast<size_t>(g) * 32u;
        uint16_t* o = dst_f16 + static_cast<size_t>(g) * 32u;
        for (int j = 0; j < 32; j += 8) {
            const int16x8_t s16 = vmovl_s8(vld1_s8(c + j));
            const float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16))), vsc);
            const float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16))), vsc);
            store_f16x4_neon(o + j, f0);
            store_f16x4_neon(o + j + 4, f1);
        }
    }
}

void quantize_f16_rows_to_q8_neon(const uint16_t* src_f16, int64_t n_groups,
                                  int8_t* dst_codes, uint16_t* dst_scales) noexcept {
    const float32x4_t vneg127 = vdupq_n_f32(-127.0f);
    const float32x4_t vpos127 = vdupq_n_f32(127.0f);
    for (int64_t g = 0; g < n_groups; ++g) {
        const uint16_t* s = src_f16 + static_cast<size_t>(g) * 32u;
        float32x4_t f[8];
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int k = 0; k < 8; ++k) {
            f[k] = load_f16x4_neon(s + k * 4);
            vmax = vmaxnmq_f32(vmax, vabsq_f32(f[k]));
        }
        const float d = vmaxnmvq_f32(vmax) / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst_scales[static_cast<size_t>(g)] = f32_to_f16_bits(d);
        const float32x4_t vinv = vdupq_n_f32(inv);
        int8_t* c = dst_codes + static_cast<size_t>(g) * 32u;
        for (int k = 0; k < 8; k += 2) {
            const int32x4_t i0 = vcvtq_s32_f32(vminnmq_f32(vmaxnmq_f32(vrndnq_f32(vmulq_f32(f[k], vinv)), vneg127), vpos127));
            const int32x4_t i1 = vcvtq_s32_f32(vminnmq_f32(vmaxnmq_f32(vrndnq_f32(vmulq_f32(f[k + 1], vinv)), vneg127), vpos127));
            vst1_s8(c + k * 4, vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))));
        }
    }
}

#endif

}  // namespace

bool basinkv_wht_dim_supported(int32_t head_dim) noexcept {
    return head_dim == 64 || head_dim == 128 || head_dim == 192 ||
           head_dim == 256 || head_dim == 320 || head_dim == 512;
}

void basinkv_generate_wht_signs(int32_t head_dim, uint64_t seed, std::vector<float>& out) {
    out.resize(head_dim > 0 ? static_cast<size_t>(head_dim) : 0u);
    uint64_t st = seed;
    for (int32_t d = 0; d < head_dim; ++d) {
        const uint64_t r = splitmix64_next(st);
        out[static_cast<size_t>(d)] = (r & 1ULL) ? -1.0f : 1.0f;
    }
}

size_t basinkv_packed_row_bytes(int32_t n_head_kv, int32_t head_dim, BasinHostQuant host_quant) noexcept {
    if (n_head_kv <= 0 || head_dim <= 0) return 0u;
    const size_t hd = (host_quant == BasinHostQuant::kWhtInt4)
        ? static_cast<size_t>(head_dim / 2)
        : static_cast<size_t>(head_dim);
    return 2u * static_cast<size_t>(n_head_kv) * (hd + sizeof(float));
}

void basinkv_quantize_vec_f16_int8(const uint16_t* src_f16, int32_t head_dim,
                                   int8_t* dst_q, float* out_scale) noexcept {
    if (!src_f16 || !dst_q || !out_scale || head_dim <= 0) return;
#if defined(STRATA_BASINKV_X86_SIMD)
    const BasinSimdLevel lvl = active_simd_level();
    if (lvl == BasinSimdLevel::kAvx512) {
        quantize_vec_f16_int8_avx512(src_f16, head_dim, dst_q, out_scale);
        return;
    }
    if (lvl == BasinSimdLevel::kAvx2) {
        quantize_vec_f16_int8_avx2(src_f16, head_dim, dst_q, out_scale);
        return;
    }
#elif defined(STRATA_BASINKV_NEON_SIMD)
    quantize_vec_f16_int8_neon(src_f16, head_dim, dst_q, out_scale);
    return;
#endif
    float mk = 0.0f;
    for (int32_t d = 0; d < head_dim; ++d) {
        const float a = std::fabs(f16_bits_to_f32(src_f16[d]));
        if (a > mk) mk = a;
    }
    const float scale = std::fmax(mk / 127.0f, 1e-7f);
    const float inv = 1.0f / scale;
    *out_scale = scale;
    for (int32_t d = 0; d < head_dim; ++d) {
        const float x = f16_bits_to_f32(src_f16[d]);
        const float q = std::fmin(std::fmax(std::rintf(x * inv), -127.0f), 127.0f);
        dst_q[d] = static_cast<int8_t>(static_cast<int>(q));
    }
}

void basinkv_quantize_vec_f16_wht4(const uint16_t* src_f16, const float* wht_signs, int32_t head_dim,
                                   uint8_t* dst_packed, float* out_scale) noexcept {
    if (!src_f16 || !wht_signs || !dst_packed || !out_scale || !basinkv_wht_dim_supported(head_dim)) return;
#if defined(STRATA_BASINKV_X86_SIMD)
    const BasinSimdLevel lvl = active_simd_level();
    if (lvl == BasinSimdLevel::kAvx512) {
        quantize_vec_f16_wht4_avx512(src_f16, wht_signs, head_dim, dst_packed, out_scale);
        return;
    }
    if (lvl == BasinSimdLevel::kAvx2) {
        quantize_vec_f16_wht4_avx2(src_f16, wht_signs, head_dim, dst_packed, out_scale);
        return;
    }
#endif
    float v[512];
    for (int32_t d = 0; d < head_dim; ++d) {
        v[d] = f16_bits_to_f32(src_f16[d]) * wht_signs[d];
    }
    float inv_sqrt = 0.125f;
    if (head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512) {
        fwht_inplace_f32(v, head_dim);
        inv_sqrt = (head_dim == 512) ? 0.04419417382415922f :
                   (head_dim == 256) ? 0.0625f :
                   (head_dim == 128) ? 0.08838834764831845f :
                                       0.125f;
    } else {
        // 64-element block-diagonal orthonormal FWHT for D in {192, 320}
        for (int32_t off = 0; off < head_dim; off += 64) {
            fwht_inplace_f32(v + off, 64);
        }
        inv_sqrt = 0.125f;
    }
    float lm = 0.0f;
    for (int32_t d = 0; d < head_dim; ++d) {
        v[d] *= inv_sqrt;
        const float a = std::fabs(v[d]);
        if (std::isnan(a) || a > lm) lm = a;
    }
    const float scale = std::fmax(lm / 7.0f, 1e-30f);
    *out_scale = scale;
    const int32_t half_d = head_dim / 2;
    for (int32_t p = 0; p < half_d; ++p) {
        const int q0 = static_cast<int>(std::fmin(std::fmax(std::rintf(v[2 * p] / scale), -7.0f), 7.0f));
        const int q1 = static_cast<int>(std::fmin(std::fmax(std::rintf(v[2 * p + 1] / scale), -7.0f), 7.0f));
        dst_packed[p] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

void basinkv_partition_window(int32_t resident_tokens, int32_t block_size,
                              int32_t& sink_blocks, int32_t& sparse_blocks, int32_t& local_blocks) {
    if (block_size <= 0) block_size = 16;
    if (resident_tokens < 256 || resident_tokens % 256 != 0)
        throw std::invalid_argument("--basinkv-resident must be a positive multiple of 256 (e.g. 2048, 4096)");
    const int32_t W = resident_tokens / block_size;
    if (W < 8)
        throw std::invalid_argument("--basinkv-resident is too small for block_size");
    if (W >= 24) {
        sink_blocks   = 4;
        local_blocks  = 12;
        sparse_blocks = W - sink_blocks - local_blocks;
    } else {
        // Compact window (e.g. 256 tokens -> W = 16 blocks at B = 16): 2 sink + 10 sparse + 4 local
        sink_blocks   = std::min<int32_t>(4, std::max<int32_t>(1, W / 8));
        local_blocks  = std::min<int32_t>(12, std::max<int32_t>(2, W / 4));
        sparse_blocks = W - sink_blocks - local_blocks;
    }
    if (sparse_blocks < 1 || sparse_blocks > kMaxSparseSlots)
        throw std::invalid_argument("--basinkv-resident yields unsupported sparse block count (1..2048)");
}

BasinIndexMode basinkv_parse_index_mode(const std::string& name) {
    if (name == "quest" || name == "quest_int8" || name == "int8") return BasinIndexMode::kQuestInt8;
    if (name == "sphere" || name == "sphere_int4") return BasinIndexMode::kSphereInt4;
    throw std::invalid_argument("--basinkv-index " + name + ": unknown mode (use quest or sphere)");
}

BasinHostQuant basinkv_parse_host_quant(const std::string& name) {
    if (name == "int8") return BasinHostQuant::kInt8;
    if (name == "wht_int4" || name == "wht4") return BasinHostQuant::kWhtInt4;
    throw std::invalid_argument("--basinkv-kv-quant " + name + ": unknown format (use int8 or wht_int4)");
}

BasinHotQuant basinkv_parse_hot_quant(const std::string& name) {
    if (name == "fp16" || name == "f16") return BasinHotQuant::kF16;
    if (name == "q8_0" || name == "q8") return BasinHotQuant::kQ8_0;
    throw std::invalid_argument("--basinkv-hot-quant " + name + ": unknown format (use fp16 or q8_0)");
}

const char* basinkv_index_mode_name(BasinIndexMode mode) noexcept {
    return mode == BasinIndexMode::kSphereInt4 ? "sphere" : "quest";
}

const char* basinkv_host_quant_name(BasinHostQuant mode) noexcept {
    return mode == BasinHostQuant::kWhtInt4 ? "wht_int4" : "int8";
}

const char* basinkv_hot_quant_name(BasinHotQuant mode) noexcept {
    return mode == BasinHotQuant::kQ8_0 ? "q8_0" : "fp16";
}

void basinkv_dequant_q8_rows_to_f16(const int8_t* codes, const uint16_t* scales, int32_t n_rows,
                                    int32_t n_head_kv, int32_t head_dim, uint16_t* dst_f16) noexcept {
    if (!codes || !scales || !dst_f16 || n_rows <= 0 || n_head_kv <= 0 || head_dim <= 0 || (head_dim % 32) != 0)
        return;
    const int64_t n_groups = static_cast<int64_t>(n_rows) * static_cast<int64_t>(n_head_kv) * static_cast<int64_t>(head_dim / 32);
#if defined(STRATA_BASINKV_X86_SIMD)
    const BasinSimdLevel lvl = active_simd_level();
    if (lvl == BasinSimdLevel::kAvx512) {
        dequant_q8_rows_to_f16_avx512(codes, scales, n_groups, dst_f16);
        return;
    }
    if (lvl == BasinSimdLevel::kAvx2) {
        dequant_q8_rows_to_f16_avx2(codes, scales, n_groups, dst_f16);
        return;
    }
#elif defined(STRATA_BASINKV_NEON_SIMD)
    dequant_q8_rows_to_f16_neon(codes, scales, n_groups, dst_f16);
    return;
#endif
    for (int64_t g = 0; g < n_groups; ++g) {
        const float sc = f16_bits_to_f32(scales[static_cast<size_t>(g)]);
        const int8_t* c = codes + static_cast<size_t>(g) * 32u;
        uint16_t* o = dst_f16 + static_cast<size_t>(g) * 32u;
        for (int j = 0; j < 32; ++j) {
            o[j] = f32_to_f16_bits(static_cast<float>(c[j]) * sc);
        }
    }
}

void basinkv_quantize_f16_rows_to_q8(const uint16_t* src_f16, int32_t n_rows, int32_t n_head_kv,
                                     int32_t head_dim, int8_t* dst_codes, uint16_t* dst_scales) noexcept {
    if (!src_f16 || !dst_codes || !dst_scales || n_rows <= 0 || n_head_kv <= 0 || head_dim <= 0 || (head_dim % 32) != 0)
        return;
    const int64_t n_groups = static_cast<int64_t>(n_rows) * static_cast<int64_t>(n_head_kv) * static_cast<int64_t>(head_dim / 32);
#if defined(STRATA_BASINKV_X86_SIMD)
    const BasinSimdLevel lvl = active_simd_level();
    if (lvl == BasinSimdLevel::kAvx512) {
        quantize_f16_rows_to_q8_avx512(src_f16, n_groups, dst_codes, dst_scales);
        return;
    }
    if (lvl == BasinSimdLevel::kAvx2) {
        quantize_f16_rows_to_q8_avx2(src_f16, n_groups, dst_codes, dst_scales);
        return;
    }
#elif defined(STRATA_BASINKV_NEON_SIMD)
    quantize_f16_rows_to_q8_neon(src_f16, n_groups, dst_codes, dst_scales);
    return;
#endif
    for (int64_t g = 0; g < n_groups; ++g) {
        const uint16_t* s = src_f16 + static_cast<size_t>(g) * 32u;
        float vals[32];
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            vals[j] = f16_bits_to_f32(s[j]);
            const float a = std::fabs(vals[j]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst_scales[static_cast<size_t>(g)] = f32_to_f16_bits(d);
        int8_t* c = dst_codes + static_cast<size_t>(g) * 32u;
        for (int j = 0; j < 32; ++j) {
            const float q = std::fmin(std::fmax(std::rintf(vals[j] * inv), -127.0f), 127.0f);
            c[j] = static_cast<int8_t>(static_cast<int>(q));
        }
    }
}

void basinkv_validate_config(const BasinKvConfig& cfg) {
    if (cfg.n_layers < 1) throw std::invalid_argument("BasinKV: n_layers must be >= 1");
    if (cfg.n_head_kv < 1 || cfg.n_head_q < cfg.n_head_kv || (cfg.n_head_q % cfg.n_head_kv) != 0)
        throw std::invalid_argument("BasinKV: n_head_q must be a positive multiple of n_head_kv");
    if (cfg.head_dim < 16 || cfg.head_dim > 2048 || (cfg.head_dim % 4) != 0)
        throw std::invalid_argument("BasinKV: head_dim must be a multiple of 4 in [16, 2048]");
    if (cfg.block_size < 1 || cfg.block_size > 256)
        throw std::invalid_argument("BasinKV: block_size must be in [1, 256]");
    if (cfg.sink_blocks < 0)
        throw std::invalid_argument("BasinKV: sink_blocks must be >= 0");
    if (cfg.local_blocks < 2)
        throw std::invalid_argument("BasinKV: local_blocks must be >= 2 (at least 1 ring + 1 tail)");
    if (cfg.sparse_blocks < 0 || cfg.sparse_blocks > kMaxSparseSlots)
        throw std::invalid_argument("BasinKV: sparse_blocks must be in [0, 2048]");
    if (cfg.resident_blocks() < 3)
        throw std::invalid_argument("BasinKV: resident_blocks must be >= 3");
    if (cfg.max_seq_len < cfg.block_size)
        throw std::invalid_argument("BasinKV: max_seq_len must be >= block_size");
    if (cfg.transfer_cap < 1 || cfg.transfer_cap > kMaxTransferCap)
        throw std::invalid_argument("BasinKV: transfer_cap must be in [1, 64]");
    if (cfg.quest_alpha >= 0.0f && (!std::isfinite(cfg.quest_alpha) || cfg.quest_alpha > 1.0f))
        throw std::invalid_argument("BasinKV: quest_alpha must be in [0, 1] or negative (auto)");
    if (!std::isfinite(cfg.sphere_beta) || cfg.sphere_beta < 0.0f)
        throw std::invalid_argument("BasinKV: sphere_beta must be finite and >= 0");
    if ((cfg.index_mode == BasinIndexMode::kSphereInt4 || cfg.host_quant == BasinHostQuant::kWhtInt4) &&
        !basinkv_wht_dim_supported(cfg.head_dim)) {
        throw std::invalid_argument("BasinKV: SphereIndex / WHT-INT4 require head_dim in {64, 128, 192, 256, 320, 512}");
    }
    if (cfg.hot_quant == BasinHotQuant::kQ8_0 && (cfg.head_dim % 32) != 0) {
        throw std::invalid_argument("BasinKV: Q8_0 hot slab requires head_dim to be a multiple of 32");
    }
}

BasinKvFootprint basinkv_estimate_footprint(const BasinKvConfig& cfg) noexcept {
    BasinKvFootprint fp;
    if (cfg.n_layers <= 0 || cfg.n_head_kv <= 0 || cfg.head_dim <= 0 || cfg.block_size <= 0 || cfg.max_seq_len <= 0)
        return fp;
    const size_t L  = static_cast<size_t>(cfg.n_layers);
    const size_t Hq = static_cast<size_t>(cfg.n_head_q);
    const size_t Hk = static_cast<size_t>(cfg.n_head_kv);
    const size_t D  = static_cast<size_t>(cfg.head_dim);
    const size_t B  = static_cast<size_t>(cfg.block_size);
    const size_t W  = static_cast<size_t>(cfg.resident_blocks());
    const size_t M  = static_cast<size_t>(cfg.max_blocks());
    const size_t C  = static_cast<size_t>(cfg.transfer_cap);
    const size_t plan_cap = std::max<size_t>(C, static_cast<size_t>(kMaxTransferCap));

    // GPU hot slab: K and V, [W * B, H_kv, D] per layer in FP16 or Q8_0 (1 B/elem + 2 B/32 elems)
    if (cfg.hot_quant == BasinHotQuant::kQ8_0) {
        const size_t n_groups = D / 32u;
        fp.gpu_hot_kv_bytes = L * 2u * W * B * Hk * (D * sizeof(int8_t) + n_groups * sizeof(uint16_t));
    } else {
        fp.gpu_hot_kv_bytes = L * 2u * W * B * Hk * D * sizeof(uint16_t);
    }

    // GPU block summary index. Only layers at or above `summary_first_layer` keep one: trunk layers
    // under --basinkv-qsa are scored with the model's own indexer and never read the summary.
    const size_t Ls = static_cast<size_t>(std::max<int32_t>(0, L - std::min<int32_t>(L, cfg.summary_first_layer)));
    if (cfg.index_mode == BasinIndexMode::kSphereInt4) {
        fp.gpu_index_bytes = Ls * Hk * M * (D / 2u + sizeof(float) + 2u * sizeof(uint16_t)) + D * sizeof(float);
    } else {
        fp.gpu_index_bytes = Ls * Hk * M * (2u * D + 2u * sizeof(float)) + Ls * 2u * Hk * D * sizeof(float);
    }

    // Metadata: page tables, LRS, transfer plans, q_staging, optional per-layer external scores, scores scratch
    const size_t per_layer_meta =
        Hk * W * (sizeof(int32_t) + sizeof(int64_t)) +             // gpu_to_cpu + last_selected_step
        Hk * M * sizeof(int32_t) +                                 // cpu_to_gpu
        Hk * plan_cap * (2u * sizeof(int32_t) + sizeof(uint8_t)) + // src/dst/valid plan (sized for cap_override <= 64)
        Hq * D * sizeof(float) +                                   // q_staging
        (cfg.external_scores ? Hk * M * sizeof(float) : 0u) +      // per-layer external score plane (--basinkv-qsa)
        64u;                                                       // device scalars
    const size_t shared_meta = Hk * M * sizeof(float);      // shared scores scratch
    fp.gpu_meta_bytes  = L * per_layer_meta + shared_meta;
    fp.gpu_total_bytes = fp.gpu_hot_kv_bytes + fp.gpu_index_bytes + fp.gpu_meta_bytes;

    // Pinned host KV: [H_kv, M, B, host_kv_dim] + scales [H_kv, M, B] for both K and V
    const size_t hd = static_cast<size_t>(cfg.host_kv_dim());
    fp.host_pinned_bytes = L * 2u * Hk * M * B * (hd + sizeof(float));
    return fp;
}

BasinKvFootprint basinkv_estimate_footprint(const BasinKvConfig& cfg, bool paged) noexcept {
    BasinKvFootprint fp = basinkv_estimate_footprint(cfg);
    if (!paged || fp.gpu_total_bytes == 0u) return fp;
    const size_t L  = static_cast<size_t>(cfg.n_layers);
    const size_t M  = static_cast<size_t>(cfg.max_blocks());
    // Cold tier moves to the shared BasinKvBlockStore. Each layer adds its block table [M] and one
    // flush staging block (codes + scales for K and V).
    fp.host_pinned_bytes = 0u;
    fp.gpu_meta_bytes += L * (M * sizeof(int32_t) + cfg.phys_block_bytes());
    fp.gpu_total_bytes = fp.gpu_hot_kv_bytes + fp.gpu_index_bytes + fp.gpu_meta_bytes;
    return fp;
}

int64_t basinkv_parse_pool_mib(const std::string& value) {
    if (value == "auto") return -1;
    if (value == "0" || value == "off" || value == "none") return 0;
    const std::string bad = "--basinkv-pool-mib " + value + ": expected 0, off, auto or a positive number of MiB";
    if (value.empty() || value.size() > 12) throw std::invalid_argument(bad);
    int64_t parsed = 0;
    for (char c : value) {
        if (c < '0' || c > '9') throw std::invalid_argument(bad);
        parsed = parsed * 10 + (c - '0');
    }
    return parsed;
}

int32_t basinkv_resolve_pool_blocks(const BasinKvConfig& cfg, int32_t n_seqs, int64_t pool_mib,
                                    int32_t pool_blocks) {
    const size_t blk_bytes = cfg.phys_block_bytes();
    if (blk_bytes == 0u || n_seqs < 1 || cfg.n_layers < 1 || cfg.max_blocks() < 1)
        throw std::invalid_argument("BasinKV: invalid geometry for paged pool sizing");
    if (pool_blocks < 0) throw std::invalid_argument("BasinKV: pool_blocks must be >= 0");
    if (pool_mib < -1) throw std::invalid_argument("--basinkv-pool-mib must be 0, auto (-1) or a positive MiB count");

    const int64_t S = n_seqs;
    const int64_t L = cfg.n_layers;
    const int64_t M = cfg.max_blocks();
    const int64_t W = cfg.resident_blocks();
    const int64_t static_total = S * L * M;
    const int64_t floor_blks   = std::min<int64_t>(static_total, L * std::min<int64_t>(M, W + 4));

    int64_t cap = 0;
    if (pool_blocks > 0) {
        cap = pool_blocks;
        const int64_t test_floor = std::min<int64_t>(static_total, L * 2);
        if (cap < test_floor)
            throw std::invalid_argument("BasinKV: pool_blocks is below the minimum usable floor (" +
                                        std::to_string(test_floor) + " blocks)");
        cap = std::min<int64_t>(cap, static_total);
    } else if (pool_mib == -1) {
        // Auto: 1.5x one sequence's full cold tier, clamped to [256, 512] MiB, at most the static total.
        const uint64_t one_seq = static_cast<uint64_t>(L) * static_cast<uint64_t>(M) * blk_bytes;
        const uint64_t raw_mib = ((one_seq * 3ULL / 2ULL) + ((1ULL << 20) - 1ULL)) >> 20;
        const uint64_t mib     = std::clamp<uint64_t>(raw_mib, 256ULL, 512ULL);
        cap = static_cast<int64_t>((mib << 20) / blk_bytes);
        cap = std::max<int64_t>(std::min<int64_t>(cap, static_total), floor_blks);
    } else if (pool_mib > 0) {
        if (static_cast<uint64_t>(pool_mib) > (UINT64_MAX >> 21))
            throw std::invalid_argument("--basinkv-pool-mib " + std::to_string(pool_mib) + " is too large");
        cap = static_cast<int64_t>((static_cast<uint64_t>(pool_mib) << 20) / blk_bytes);
        if (cap < floor_blks) {
            const uint64_t min_mib = ((static_cast<uint64_t>(floor_blks) * blk_bytes) + ((1ULL << 20) - 1ULL)) >> 20;
            throw std::invalid_argument("--basinkv-pool-mib " + std::to_string(pool_mib) +
                                        " is too small for this geometry (need at least " +
                                        std::to_string(std::max<uint64_t>(1ULL, min_mib)) + " MiB / " +
                                        std::to_string(floor_blks) + " physical blocks)");
        }
        cap = std::min<int64_t>(cap, static_total);
    } else {
        throw std::invalid_argument("BasinKV: paged pool needs --basinkv-pool-mib auto or a MiB count");
    }
    if (cap < 1 || cap > INT32_MAX)
        throw std::invalid_argument("BasinKV: resolved pool_blocks out of int32 range");
    return static_cast<int32_t>(cap);
}

#if defined(STRATA_BASINKV_HOST_ONLY)
// Host-only stub for CPU-only unit tests (Metal links engine/metal/src/poly/basinkv.cpp;
// CUDA and HIP link engine/src/poly/basinkv.cu).
struct BasinKvPool::Impl {
    BasinKvConfig cfg;
};

bool basinkv_gpu_available() noexcept { return false; }

BasinKvPool::BasinKvPool() : impl_(std::make_unique<Impl>()) {}
BasinKvPool::~BasinKvPool() = default;

void BasinKvPool::init(const BasinKvConfig&) {
    throw std::runtime_error("BasinKV requires a CUDA, HIP, or Metal build");
}
void BasinKvPool::init(const BasinKvConfig& cfg, std::shared_ptr<BasinKvBlockStore> store) {
    if (store) throw std::runtime_error("paged BasinKV requires a CUDA or Metal build");
    init(cfg);
}
void BasinKvPool::destroy() {}
bool BasinKvPool::is_paged() const noexcept { return false; }
const std::shared_ptr<BasinKvBlockStore>& BasinKvPool::store() const noexcept {
    static const std::shared_ptr<BasinKvBlockStore> none;
    return none;
}
int32_t BasinKvPool::blocks_needed(int32_t) const noexcept { return 0; }
int32_t BasinKvPool::blocks_needed_to(int32_t) const noexcept { return 0; }
void BasinKvPool::set_seq_tag(int32_t) noexcept {}
int32_t BasinKvPool::seq_tag() const noexcept { return -1; }
uint64_t BasinKvPool::capture_prefix_cow(int32_t, void*) { return 0; }
bool BasinKvPool::mount_prefix_cow(uint64_t, int32_t, void*) { return false; }
void BasinKvPool::read_block_table(int32_t, std::vector<int32_t>& table, void*) { table.clear(); }
#if !defined(STRATA_GPU_METAL)
void BasinKvPool::preflight_import_all_layers(int32_t, int32_t, int32_t, void*) {}
#endif

struct BasinKvBlockStore::Impl {};
BasinKvBlockStore::BasinKvBlockStore() = default;
BasinKvBlockStore::~BasinKvBlockStore() = default;
std::shared_ptr<BasinKvBlockStore> BasinKvBlockStore::create(const BasinKvConfig&, int32_t, int64_t, int32_t) {
    throw std::runtime_error("paged BasinKV requires a CUDA or Metal build");
}
int32_t BasinKvBlockStore::capacity_blocks() const noexcept { return 0; }
int32_t BasinKvBlockStore::free_blocks(void*) { return 0; }
size_t BasinKvBlockStore::host_bytes() const noexcept { return 0; }
void BasinKvBlockStore::reserve(int32_t, void*, bool) {}
#if !defined(STRATA_GPU_METAL)
void BasinKvBlockStore::reserve_for_pools(const std::vector<BasinKvPool*>&, const std::vector<int32_t>&, void*) {}
#endif
bool BasinKvBlockStore::has_prefix(uint64_t) const noexcept { return false; }
size_t BasinKvBlockStore::prefix_bytes(uint64_t) const noexcept { return 0; }
void BasinKvBlockStore::release_prefix(uint64_t, void*) {}
bool BasinKvBlockStore::evict_lru_prefix(void*) { return false; }
void BasinKvBlockStore::test_fail_commit_after(int32_t, int32_t) noexcept {}
std::vector<int32_t> BasinKvBlockStore::take_lost() noexcept { return {}; }
void BasinKvBlockStore::defer_lost(const std::vector<int32_t>&) {}
BasinKvBlockStore::Accounting BasinKvBlockStore::verify(void*) { return {}; }
bool BasinKvPool::is_initialized() const noexcept { return false; }
bool BasinKvPool::is_using_uva() const noexcept { return false; }
const BasinKvConfig& BasinKvPool::config() const noexcept { return impl_->cfg; }
BasinKvFootprint BasinKvPool::footprint() const noexcept { return {}; }
uint64_t BasinKvPool::vram_bytes() const noexcept { return 0; }
void BasinKvPool::reset_all(void*) {}
void BasinKvPool::reset_layer(int32_t, void*) {}
void BasinKvPool::truncate_all(int32_t, void*) {}
void BasinKvPool::truncate_layer(int32_t, int32_t, void*) {}
uint16_t* BasinKvPool::hot_k(int32_t) const noexcept { return nullptr; }
uint16_t* BasinKvPool::hot_v(int32_t) const noexcept { return nullptr; }
BasinHotQuant BasinKvPool::hot_quant() const noexcept { return impl_ ? impl_->cfg.hot_quant : BasinHotQuant::kF16; }
int8_t*   BasinKvPool::hot_k_q8(int32_t) const noexcept { return nullptr; }
int8_t*   BasinKvPool::hot_v_q8(int32_t) const noexcept { return nullptr; }
uint16_t* BasinKvPool::hot_k_scale(int32_t) const noexcept { return nullptr; }
uint16_t* BasinKvPool::hot_v_scale(int32_t) const noexcept { return nullptr; }
const long long* BasinKvPool::d_eff_pos(int32_t) const noexcept { return nullptr; }
const int32_t* BasinKvPool::d_gpu_to_cpu(int32_t) const noexcept { return nullptr; }
int64_t BasinKvPool::effective_pos(int64_t pos) const noexcept { return pos; }
int32_t BasinKvPool::seq_len(int32_t) const noexcept { return 0; }
int32_t BasinKvPool::resident_tokens() const noexcept { return 0; }
void BasinKvPool::wait_layer_ready(int32_t, void*) {}
void BasinKvPool::join_all_pending(void*) {}
void BasinKvPool::join_bg_in_capture(void*) {}
void BasinKvPool::mark_device_state_dirty() noexcept {}
void BasinKvPool::sync_host_state(void*) {}
void BasinKvPool::prepare_for_graph(void*) {}
void BasinKvPool::sync_background() {}
void BasinKvPool::append_prefill_chunk_f32(int32_t, const float*, const float*, int32_t, int32_t, void*, bool) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::materialize_range_f16(int32_t, int32_t, int32_t, uint16_t*, uint16_t*, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::materialize_blocks_f16(int32_t, const int32_t*, int32_t, uint16_t*, uint16_t*, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::append_decode_token_f32(int32_t, const float*, const float*, int32_t, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::submit_lookahead_f32(int32_t, const float*, void*, int32_t, int32_t) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
float* BasinKvPool::external_scores_buffer(int32_t) const noexcept { return nullptr; }
void BasinKvPool::submit_select_from_scores(int32_t, const float*, void*, int32_t, int32_t) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void basinkv_qsa_reduce_blocks(const float*, int32_t, float*, int32_t, int32_t, int32_t, int32_t, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::append_decode_token_graph_f32(int32_t, const float*, const float*, const long long*, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::submit_lookahead_graph_f32(int32_t, const float*, void*, int32_t, int32_t) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::export_rows_f16(int32_t, int32_t, int32_t, uint16_t*, uint16_t*, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::import_rows_f16(int32_t, const uint16_t*, const uint16_t*, int32_t, int32_t, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::pad_zeros_to(int32_t, int32_t, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::copy_from(const BasinKvPool&, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
size_t BasinKvPool::packed_row_bytes() const noexcept {
    return basinkv_packed_row_bytes(impl_->cfg.n_head_kv, impl_->cfg.head_dim, impl_->cfg.host_quant);
}
void BasinKvPool::export_rows_packed(int32_t, int32_t, int32_t, uint8_t*, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::import_rows_packed(int32_t, const uint8_t*, int32_t, int32_t, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::score_layer_f32(int32_t, const float*, float*, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::run_select_from_scores(int32_t, const float*, int32_t, int32_t, int64_t, int32_t, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::read_page_tables(int32_t, std::vector<int32_t>&, std::vector<int32_t>&, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::read_quest_index(int32_t, std::vector<int8_t>&, std::vector<int8_t>&,
                                   std::vector<float>&, std::vector<float>&, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
void BasinKvPool::read_sphere_index(int32_t, std::vector<uint8_t>&, std::vector<float>&,
                                    std::vector<uint16_t>&, void*) {
    throw std::runtime_error("BasinKV is not supported on this backend");
}
uint64_t BasinKvPool::read_admitted_count(int32_t, void*) { return 0; }
#endif

}  // namespace strata::poly
