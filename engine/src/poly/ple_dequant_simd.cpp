// src/poly/ple_dequant_simd.cpp - 0-ULP bit-exact SIMD IQ4_NL (GGUF type 20) PLE row & inline gather dequant.
#include "ple_dequant_simd.hpp"

#include <cstring>

#if !defined(__SYCL_DEVICE_ONLY__) && \
    ((defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))) || \
     (defined(_MSC_VER) && defined(__AVX2__) && defined(__F16C__)))
#include <immintrin.h>
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace strata::poly {

namespace {

constexpr uint32_t kTypeIQ4NL = 20u;
constexpr int kQk4Nl = 32;
constexpr size_t kBlockBytes = 18u;  // uint16_t fp16 scale d + uint8_t qs[16]
constexpr size_t kPrefetchAhead = 16u;

alignas(16) constexpr int8_t kValuesIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

#if !defined(__SYCL_DEVICE_ONLY__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))

bool cpu_has_avx2_f16c() noexcept {
    static const bool supported = []() noexcept -> bool {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
    }();
    return supported;
}

__attribute__((target("avx2,f16c")))
inline void dequant_row_avx2_f16c_impl(const uint8_t* __restrict src, float* __restrict dst, int nb,
                                       __m128i lut, __m128i mask0f) noexcept {
    for (int b = 0; b < nb; ++b, src += kBlockBytes, dst += kQk4Nl) {
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, src, sizeof(d_bits));
        const __m256 vd = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(d_bits))));
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2));
        const __m128i lo_idx = _mm_and_si128(q, mask0f);
        const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(q, 4), mask0f);
        const __m128i lo_i8 = _mm_shuffle_epi8(lut, lo_idx);
        const __m128i hi_i8 = _mm_shuffle_epi8(lut, hi_idx);
        _mm256_storeu_ps(dst + 0,  _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8))));
        _mm256_storeu_ps(dst + 8,  _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)))));
        _mm256_storeu_ps(dst + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8))));
        _mm256_storeu_ps(dst + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)))));
    }
}

__attribute__((target("avx2,f16c")))
void dequant_iq4_nl_row_avx2_f16c(const uint8_t* src, float* dst, int nb) noexcept {
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kValuesIq4Nl));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    dequant_row_avx2_f16c_impl(src, dst, nb, lut, mask0f);
}

__attribute__((target("avx2,f16c")))
void gather_dequant_iq4_nl_avx2_f16c(const uint8_t* table, size_t table_rows, size_t row_bytes,
                                     const int64_t* idx, size_t total_rows, int head_dim, int nb,
                                     float* dst) noexcept {
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kValuesIq4Nl));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const size_t hdim = static_cast<size_t>(head_dim);
    const size_t dst_row_bytes = hdim * sizeof(float);
    const bool pf_second_line = row_bytes > 64u;

    const size_t init_pf = total_rows < kPrefetchAhead ? total_rows : kPrefetchAhead;
    for (size_t p = 0; p < init_pf; ++p) {
        const int64_t row = idx[p];
        if (row >= 0 && static_cast<size_t>(row) < table_rows) {
            const uint8_t* pf = table + static_cast<size_t>(row) * row_bytes;
            __builtin_prefetch(pf, 0, 0);
            if (pf_second_line) __builtin_prefetch(pf + 64u, 0, 0);
        }
    }

    for (size_t r = 0; r < total_rows; ++r) {
        const size_t pf_r = r + kPrefetchAhead;
        if (pf_r < total_rows) {
            const int64_t pf_idx = idx[pf_r];
            if (pf_idx >= 0 && static_cast<size_t>(pf_idx) < table_rows) {
                const uint8_t* pf = table + static_cast<size_t>(pf_idx) * row_bytes;
                __builtin_prefetch(pf, 0, 0);
                if (pf_second_line) __builtin_prefetch(pf + 64u, 0, 0);
            }
        }
        float* const out_r = dst + r * hdim;
        const int64_t row = idx[r];
        if (row < 0 || static_cast<size_t>(row) >= table_rows) {
            std::memset(out_r, 0, dst_row_bytes);
            continue;
        }
        dequant_row_avx2_f16c_impl(table + static_cast<size_t>(row) * row_bytes, out_r, nb, lut, mask0f);
    }
}

#elif !defined(__SYCL_DEVICE_ONLY__) && defined(_MSC_VER) && defined(__AVX2__) && defined(__F16C__)

inline void dequant_row_avx2_f16c_impl(const uint8_t* __restrict src, float* __restrict dst, int nb,
                                       __m128i lut, __m128i mask0f) noexcept {
    for (int b = 0; b < nb; ++b, src += kBlockBytes, dst += kQk4Nl) {
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, src, sizeof(d_bits));
        const __m256 vd = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(d_bits))));
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2));
        const __m128i lo_idx = _mm_and_si128(q, mask0f);
        const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(q, 4), mask0f);
        const __m128i lo_i8 = _mm_shuffle_epi8(lut, lo_idx);
        const __m128i hi_i8 = _mm_shuffle_epi8(lut, hi_idx);
        _mm256_storeu_ps(dst + 0,  _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8))));
        _mm256_storeu_ps(dst + 8,  _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)))));
        _mm256_storeu_ps(dst + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8))));
        _mm256_storeu_ps(dst + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)))));
    }
}

void gather_dequant_iq4_nl_msvc(const uint8_t* table, size_t table_rows, size_t row_bytes,
                                const int64_t* idx, size_t total_rows, int head_dim, int nb,
                                float* dst) noexcept {
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kValuesIq4Nl));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const size_t hdim = static_cast<size_t>(head_dim);
    const size_t dst_row_bytes = hdim * sizeof(float);
    const bool pf_second_line = row_bytes > 64u;

    const size_t init_pf = total_rows < kPrefetchAhead ? total_rows : kPrefetchAhead;
    for (size_t p = 0; p < init_pf; ++p) {
        const int64_t row = idx[p];
        if (row >= 0 && static_cast<size_t>(row) < table_rows) {
            const char* pf = reinterpret_cast<const char*>(table + static_cast<size_t>(row) * row_bytes);
            _mm_prefetch(pf, _MM_HINT_NTA);
            if (pf_second_line) _mm_prefetch(pf + 64, _MM_HINT_NTA);
        }
    }

    for (size_t r = 0; r < total_rows; ++r) {
        const size_t pf_r = r + kPrefetchAhead;
        if (pf_r < total_rows) {
            const int64_t pf_idx = idx[pf_r];
            if (pf_idx >= 0 && static_cast<size_t>(pf_idx) < table_rows) {
                const char* pf = reinterpret_cast<const char*>(table + static_cast<size_t>(pf_idx) * row_bytes);
                _mm_prefetch(pf, _MM_HINT_NTA);
                if (pf_second_line) _mm_prefetch(pf + 64, _MM_HINT_NTA);
            }
        }
        float* const out_r = dst + r * hdim;
        const int64_t row = idx[r];
        if (row < 0 || static_cast<size_t>(row) >= table_rows) {
            std::memset(out_r, 0, dst_row_bytes);
            continue;
        }
        dequant_row_avx2_f16c_impl(table + static_cast<size_t>(row) * row_bytes, out_r, nb, lut, mask0f);
    }
}

#elif !defined(__SYCL_DEVICE_ONLY__) && defined(__aarch64__)

inline void dequant_row_neon_impl(const uint8_t* __restrict src, float* __restrict dst, int nb,
                                  int8x16_t lut, uint8x16_t mask0f) noexcept {
    for (int b = 0; b < nb; ++b, src += kBlockBytes, dst += kQk4Nl) {
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, src, sizeof(d_bits));
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(d_bits)));
        const uint8x16_t q = vld1q_u8(src + 2);
        const uint8x16_t lo_idx = vandq_u8(q, mask0f);
        const uint8x16_t hi_idx = vshrq_n_u8(q, 4);
        const int8x16_t lo_i8 = vqtbl1q_s8(lut, lo_idx);
        const int8x16_t hi_i8 = vqtbl1q_s8(lut, hi_idx);
        const int16x8_t lo0 = vmovl_s8(vget_low_s8(lo_i8));
        const int16x8_t lo1 = vmovl_s8(vget_high_s8(lo_i8));
        const int16x8_t hi0 = vmovl_s8(vget_low_s8(hi_i8));
        const int16x8_t hi1 = vmovl_s8(vget_high_s8(hi_i8));
        vst1q_f32(dst + 0,  vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0)))));
        vst1q_f32(dst + 4,  vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0)))));
        vst1q_f32(dst + 8,  vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1)))));
        vst1q_f32(dst + 12, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1)))));
        vst1q_f32(dst + 16, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0)))));
        vst1q_f32(dst + 20, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0)))));
        vst1q_f32(dst + 24, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1)))));
        vst1q_f32(dst + 28, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1)))));
    }
}

void gather_dequant_iq4_nl_neon(const uint8_t* table, size_t table_rows, size_t row_bytes,
                                const int64_t* idx, size_t total_rows, int head_dim, int nb,
                                float* dst) noexcept {
    const int8x16_t lut = vld1q_s8(kValuesIq4Nl);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const size_t hdim = static_cast<size_t>(head_dim);
    const size_t dst_row_bytes = hdim * sizeof(float);
    const bool pf_second_line = row_bytes > 64u;

    const size_t init_pf = total_rows < kPrefetchAhead ? total_rows : kPrefetchAhead;
    for (size_t p = 0; p < init_pf; ++p) {
        const int64_t row = idx[p];
        if (row >= 0 && static_cast<size_t>(row) < table_rows) {
            const uint8_t* pf = table + static_cast<size_t>(row) * row_bytes;
            __builtin_prefetch(pf, 0, 0);
            if (pf_second_line) __builtin_prefetch(pf + 64u, 0, 0);
        }
    }

    for (size_t r = 0; r < total_rows; ++r) {
        const size_t pf_r = r + kPrefetchAhead;
        if (pf_r < total_rows) {
            const int64_t pf_idx = idx[pf_r];
            if (pf_idx >= 0 && static_cast<size_t>(pf_idx) < table_rows) {
                const uint8_t* pf = table + static_cast<size_t>(pf_idx) * row_bytes;
                __builtin_prefetch(pf, 0, 0);
                if (pf_second_line) __builtin_prefetch(pf + 64u, 0, 0);
            }
        }
        float* const out_r = dst + r * hdim;
        const int64_t row = idx[r];
        if (row < 0 || static_cast<size_t>(row) >= table_rows) {
            std::memset(out_r, 0, dst_row_bytes);
            continue;
        }
        dequant_row_neon_impl(table + static_cast<size_t>(row) * row_bytes, out_r, nb, lut, mask0f);
    }
}

#endif

}  // namespace

bool ple_dequant_iq4_nl_row(uint32_t ple_type, const uint8_t* src, float* dst, int head_dim) noexcept {
    if (ple_type != kTypeIQ4NL || !src || !dst || head_dim <= 0 || (head_dim % kQk4Nl) != 0) return false;
    const int nb = head_dim / kQk4Nl;
#if !defined(__SYCL_DEVICE_ONLY__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!cpu_has_avx2_f16c()) return false;
    dequant_iq4_nl_row_avx2_f16c(src, dst, nb);
    return true;
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(_MSC_VER) && defined(__AVX2__) && defined(__F16C__)
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kValuesIq4Nl));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    dequant_row_avx2_f16c_impl(src, dst, nb, lut, mask0f);
    return true;
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(__aarch64__)
    const int8x16_t lut = vld1q_s8(kValuesIq4Nl);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    dequant_row_neon_impl(src, dst, nb, lut, mask0f);
    return true;
#else
    (void) nb;
    return false;
#endif
}

bool ple_gather_dequant_iq4_nl_inline(uint32_t ple_type, const uint8_t* table, size_t table_rows,
                                      size_t row_bytes, const int64_t* idx, int n_tok, int n_heads,
                                      int head_dim, int ple_dim, float* dst) noexcept {
    if (ple_type != kTypeIQ4NL || !table || !idx || !dst || n_tok <= 0 || n_heads <= 0 ||
        head_dim <= 0 || (head_dim % kQk4Nl) != 0 || ple_dim <= 0) {
        return false;
    }
    if (static_cast<int64_t>(n_heads) * static_cast<int64_t>(head_dim) != static_cast<int64_t>(ple_dim)) {
        return false;
    }
    const int nb = head_dim / kQk4Nl;
    if (row_bytes != static_cast<size_t>(nb) * kBlockBytes) return false;
    const size_t total_rows = static_cast<size_t>(n_tok) * static_cast<size_t>(n_heads);
#if !defined(__SYCL_DEVICE_ONLY__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!cpu_has_avx2_f16c()) return false;
    gather_dequant_iq4_nl_avx2_f16c(table, table_rows, row_bytes, idx, total_rows, head_dim, nb, dst);
    return true;
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(_MSC_VER) && defined(__AVX2__) && defined(__F16C__)
    gather_dequant_iq4_nl_msvc(table, table_rows, row_bytes, idx, total_rows, head_dim, nb, dst);
    return true;
#elif !defined(__SYCL_DEVICE_ONLY__) && defined(__aarch64__)
    gather_dequant_iq4_nl_neon(table, table_rows, row_bytes, idx, total_rows, head_dim, nb, dst);
    return true;
#else
    (void) table_rows;
    (void) total_rows;
    (void) nb;
    return false;
#endif
}

}  // namespace strata::poly
