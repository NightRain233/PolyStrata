// src/poly/cpu_nemo_avx2.inc - Shared implementation for AVX2 (VNNI=0) and AVX-VNNI (VNNI=1)
// 4-weight-row (x4) and exact zero-skipping sparse-down CPU expert kernels.
//
// Supported GGML weight types:
//   10 = Q2_K    (84 B / 256, Q8_K)
//   16 = IQ2_XXS (66 B / 256, Q8_K)
//   17 = IQ2_XS  (74 B / 256, Q8_K)
//   19 = IQ1_S   (50 B / 256, Q8_K)
//   22 = IQ2_S   (82 B / 256, Q8_K)
//   39 = MXFP4   (17 B / 32,  Q8_0)
//
// ZERO static constructors. Bit-exact (0 ULP diff) vs strata::quant AVX2 single-row kernels.

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace strata::poly::detail {
namespace {

inline int ctz32(uint32_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return static_cast<int>(idx);
#else
    return __builtin_ctz(x);
#endif
}

inline float h2f(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline float e8m0_to_fp32_half_local(uint8_t x) noexcept {
    uint32_t bits;
    if (x < 2) {
        bits = 0x00200000u << x;
    } else {
        bits = static_cast<uint32_t>(x - 1u) << 23;
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t u16_le(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline uint32_t u32_le(const uint8_t* p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline uint64_t u64_le(const uint8_t* p) noexcept {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

inline float hsum8(__m256 v) noexcept {
    __m128 s = _mm256_extractf128_ps(v, 1);
    s = _mm_add_ps(s, _mm256_castps256_ps128(v));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

inline __m256i madd_acc(__m256i acc, __m256i prod16, __m256i scale16) noexcept {
#if STRATA_POLY_NEMO_VNNI
    return _mm256_dpwssd_avx_epi32(acc, prod16, scale16);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, scale16));
#endif
}

inline __m256i mul_add_epi8_signed(__m256i a, __m256i b) noexcept {
    const __m256i ax = _mm256_sign_epi8(a, a);
    const __m256i bx = _mm256_sign_epi8(b, a);
    return _mm256_maddubs_epi16(ax, bx);
}

struct EvenSignsTableNemo {
    uint64_t v[128];
    constexpr EvenSignsTableNemo() : v{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int k = 0; k < 7; ++k) par ^= (i >> k) & 1;
            const int s = i | (par << 7);
            uint64_t r = 0;
            for (int k = 0; k < 8; ++k) {
                r |= static_cast<uint64_t>(((s >> k) & 1) ? 0xFF : 0x01) << (8 * k);
            }
            v[i] = r;
        }
    }
};
static constexpr EvenSignsTableNemo kEvenSigns{};

inline __m256i sgn_vec32(uint32_t m) noexcept {
    const __m256i bits = _mm256_shuffle_epi8(
        _mm256_set1_epi32(static_cast<int>(m)),
        _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i sel = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                                         1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                                         1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                                         1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80));
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel);
    return _mm256_or_si256(nz, _mm256_set1_epi8(1));
}

// ============================================================================
// 1. IQ2_XXS (type 16, 66 B / 256, Q8_K) - NR in {1, 4}
// ============================================================================
template <int NR, bool SPARSE>
void dot_iq2_xxs_nr(int n, float* __restrict out, const uint8_t* __restrict w_base, size_t row_bytes,
                    const block_q8_K* __restrict y, const ActSparseMask* __restrict mask) noexcept {
    const int nb = n / QK_K;
    const uint8_t* w[NR];
    __m256 accf[NR];
    for (int r = 0; r < NR; ++r) {
        w[r] = w_base + static_cast<size_t>(r) * row_bytes;
        accf[r] = _mm256_setzero_ps();
    }
    const int n_iter = SPARSE ? mask->nb_nz : nb;
    for (int bi = 0; bi < n_iter; ++bi) {
        const int i = SPARSE ? static_cast<int>(mask->nz_blk[bi]) : bi;
        if (bi + 2 < n_iter) {
            const int pf_i = SPARSE ? static_cast<int>(mask->nz_blk[bi + 2]) : (bi + 2);
            for (int r = 0; r < NR; ++r)
                _mm_prefetch(reinterpret_cast<const char*>(w[r] + static_cast<size_t>(pf_i) * 66u), _MM_HINT_T0);
        }
        const float yd = y[i].d;
        __m256i sumi[NR];
        for (int r = 0; r < NR; ++r) sumi[r] = _mm256_setzero_si256();

        auto do_group = [&](int g) {
            const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].qs + 32 * g));
            const size_t goff = static_cast<size_t>(i) * 66u + 2u + static_cast<size_t>(g) * 8u;
            for (int r = 0; r < NR; ++r) {
                const uint8_t* q = w[r] + goff;
                const uint32_t w0 = u32_le(q);
                const uint32_t w1 = u32_le(q + 4);
                const __m256i grid = _mm256_set_epi64x(
                    static_cast<long long>(iq2xxs_grid[w0 >> 24]),
                    static_cast<long long>(iq2xxs_grid[(w0 >> 16) & 255u]),
                    static_cast<long long>(iq2xxs_grid[(w0 >> 8) & 255u]),
                    static_cast<long long>(iq2xxs_grid[w0 & 255u]));
                const __m256i sgn = _mm256_set_epi64x(
                    static_cast<long long>(kEvenSigns.v[(w1 >> 21) & 127u]),
                    static_cast<long long>(kEvenSigns.v[(w1 >> 14) & 127u]),
                    static_cast<long long>(kEvenSigns.v[(w1 >> 7) & 127u]),
                    static_cast<long long>(kEvenSigns.v[w1 & 127u]));
                const __m256i sc = _mm256_set1_epi16(static_cast<short>(2 * static_cast<int>(w1 >> 28) + 1));
                const __m256i q8s = _mm256_sign_epi8(q8, sgn);
                sumi[r] = madd_acc(sumi[r], _mm256_maddubs_epi16(grid, q8s), sc);
            }
        };
        if constexpr (SPARSE) {
            uint32_t m32 = static_cast<uint32_t>(mask->nz32[i]);
            while (m32) {
                const int g = ctz32(m32);
                m32 &= (m32 - 1u);
                do_group(g);
            }
        } else {
            for (int g = 0; g < 8; ++g) do_group(g);
        }
        for (int r = 0; r < NR; ++r) {
            const float d = h2f(u16_le(w[r] + static_cast<size_t>(i) * 66u)) * yd;
            accf[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[r]), accf[r]);
        }
    }
    for (int r = 0; r < NR; ++r) out[r] = 0.125f * hsum8(accf[r]);
}

// ============================================================================
// 2. IQ1_S (type 19, 50 B / 256, Q8_K) - 13 of 28 W_down layers in UD-IQ2_XXS!
// ============================================================================
template <int NR, bool SPARSE>
void dot_iq1_s_nr(int n, float* __restrict out, const uint8_t* __restrict w_base, size_t row_bytes,
                  const block_q8_K* __restrict y, const ActSparseMask* __restrict mask) noexcept {
    const int nb = n / QK_K;
    const uint8_t* w[NR];
    __m256 accf[NR];
    float acc1[NR];
    for (int r = 0; r < NR; ++r) {
        w[r] = w_base + static_cast<size_t>(r) * row_bytes;
        accf[r] = _mm256_setzero_ps();
        acc1[r] = 0.0f;
    }
    const int n_iter = SPARSE ? mask->nb_nz : nb;
    for (int bi = 0; bi < n_iter; ++bi) {
        const int i = SPARSE ? static_cast<int>(mask->nz_blk[bi]) : bi;
        if (bi + 2 < n_iter) {
            const int pf_i = SPARSE ? static_cast<int>(mask->nz_blk[bi + 2]) : (bi + 2);
            for (int r = 0; r < NR; ++r)
                _mm_prefetch(reinterpret_cast<const char*>(w[r] + static_cast<size_t>(pf_i) * 50u), _MM_HINT_T0);
        }
        const float yd = y[i].d;
        __m256i sumi[NR];
        int delta_i[NR];
        for (int r = 0; r < NR; ++r) {
            sumi[r] = _mm256_setzero_si256();
            delta_i[r] = 0;
        }
        auto do_group = [&](int g) {
            const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].qs + 32 * g));
            const int bsum_g = static_cast<int>(y[i].bsums[2 * g]) + static_cast<int>(y[i].bsums[2 * g + 1]);
            const size_t blk_off = static_cast<size_t>(i) * 50u;
            for (int r = 0; r < NR; ++r) {
                const uint8_t* blk = w[r] + blk_off;
                const uint8_t* qs = blk + 2 + 4 * g;
                const uint16_t qh = u16_le(blk + 34 + 2 * g);
                const int ls = 2 * static_cast<int>((qh >> 12) & 7u) + 1;
                delta_i[r] += (qh & 0x8000u) ? (-ls * bsum_g) : (ls * bsum_g);
                const uint32_t i0 = qs[0] | ((static_cast<uint32_t>(qh) & 7u) << 8);
                const uint32_t i1 = qs[1] | (((static_cast<uint32_t>(qh) >> 3) & 7u) << 8);
                const uint32_t i2 = qs[2] | (((static_cast<uint32_t>(qh) >> 6) & 7u) << 8);
                const uint32_t i3 = qs[3] | (((static_cast<uint32_t>(qh) >> 9) & 7u) << 8);
                const __m256i grid = _mm256_set_epi64x(static_cast<long long>(iq1s_grid[i3]),
                                                       static_cast<long long>(iq1s_grid[i2]),
                                                       static_cast<long long>(iq1s_grid[i1]),
                                                       static_cast<long long>(iq1s_grid[i0]));
                const __m256i dot16 = mul_add_epi8_signed(grid, q8);
                sumi[r] = madd_acc(sumi[r], dot16, _mm256_set1_epi16(static_cast<short>(ls)));
            }
        };
        if constexpr (SPARSE) {
            uint32_t m32 = static_cast<uint32_t>(mask->nz32[i]);
            while (m32) {
                const int g = ctz32(m32);
                m32 &= (m32 - 1u);
                do_group(g);
            }
        } else {
            for (int g = 0; g < 8; ++g) do_group(g);
        }
        for (int r = 0; r < NR; ++r) {
            const float d = yd * h2f(u16_le(w[r] + static_cast<size_t>(i) * 50u));
            accf[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[r]), accf[r]);
            acc1[r] += d * static_cast<float>(delta_i[r]);
        }
    }
    for (int r = 0; r < NR; ++r) out[r] = hsum8(accf[r]) + IQ1S_DELTA * acc1[r];
}

// ============================================================================
// 3. IQ2_XS (type 17, 74 B / 256, Q8_K)
// ============================================================================
template <int NR, bool SPARSE>
void dot_iq2_xs_nr(int n, float* __restrict out, const uint8_t* __restrict w_base, size_t row_bytes,
                   const block_q8_K* __restrict y, const ActSparseMask* __restrict mask) noexcept {
    const int nb = n / QK_K;
    const uint8_t* w[NR];
    __m256 accf[NR];
    for (int r = 0; r < NR; ++r) {
        w[r] = w_base + static_cast<size_t>(r) * row_bytes;
        accf[r] = _mm256_setzero_ps();
    }
    const int n_iter = SPARSE ? mask->nb_nz : nb;
    for (int bi = 0; bi < n_iter; ++bi) {
        const int i = SPARSE ? static_cast<int>(mask->nz_blk[bi]) : bi;
        if (bi + 2 < n_iter) {
            const int pf_i = SPARSE ? static_cast<int>(mask->nz_blk[bi + 2]) : (bi + 2);
            for (int r = 0; r < NR; ++r)
                _mm_prefetch(reinterpret_cast<const char*>(w[r] + static_cast<size_t>(pf_i) * 74u), _MM_HINT_T0);
        }
        const float yd = y[i].d;
        __m256i sumi[NR];
        for (int r = 0; r < NR; ++r) sumi[r] = _mm256_setzero_si256();
        auto do_group = [&](int g) {
            const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].qs + 32 * g));
            const size_t blk_off = static_cast<size_t>(i) * 74u;
            for (int r = 0; r < NR; ++r) {
                const uint8_t* blk = w[r] + blk_off;
                const uint8_t* qp = blk + 2 + 8 * g;
                const uint16_t q0 = u16_le(qp + 0);
                const uint16_t q1 = u16_le(qp + 2);
                const uint16_t q2 = u16_le(qp + 4);
                const uint16_t q3 = u16_le(qp + 6);
                const __m256i grid = _mm256_set_epi64x(static_cast<long long>(iq2xs_grid[q3 & 511u]),
                                                       static_cast<long long>(iq2xs_grid[q2 & 511u]),
                                                       static_cast<long long>(iq2xs_grid[q1 & 511u]),
                                                       static_cast<long long>(iq2xs_grid[q0 & 511u]));
                const __m256i sgn = _mm256_set_epi64x(static_cast<long long>(kEvenSigns.v[q3 >> 9]),
                                                      static_cast<long long>(kEvenSigns.v[q2 >> 9]),
                                                      static_cast<long long>(kEvenSigns.v[q1 >> 9]),
                                                      static_cast<long long>(kEvenSigns.v[q0 >> 9]));
                const uint8_t sb = blk[66 + g];
                const __m256i sc = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_set1_epi16(static_cast<short>(2 * (sb & 15) + 1))),
                    _mm_set1_epi16(static_cast<short>(2 * (sb >> 4) + 1)), 1);
                const __m256i q8s = _mm256_sign_epi8(q8, sgn);
                sumi[r] = madd_acc(sumi[r], _mm256_maddubs_epi16(grid, q8s), sc);
            }
        };
        if constexpr (SPARSE) {
            uint32_t m32 = static_cast<uint32_t>(mask->nz32[i]);
            while (m32) {
                const int g = ctz32(m32);
                m32 &= (m32 - 1u);
                do_group(g);
            }
        } else {
            for (int g = 0; g < 8; ++g) do_group(g);
        }
        for (int r = 0; r < NR; ++r) {
            const float d = h2f(u16_le(w[r] + static_cast<size_t>(i) * 74u)) * yd;
            accf[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[r]), accf[r]);
        }
    }
    for (int r = 0; r < NR; ++r) out[r] = 0.125f * hsum8(accf[r]);
}

// ============================================================================
// 4. IQ2_S (type 22, 82 B / 256, Q8_K)
// ============================================================================
template <int NR, bool SPARSE>
void dot_iq2_s_nr(int n, float* __restrict out, const uint8_t* __restrict w_base, size_t row_bytes,
                  const block_q8_K* __restrict y, const ActSparseMask* __restrict mask) noexcept {
    const int nb = n / QK_K;
    const uint8_t* w[NR];
    __m256 accf[NR];
    for (int r = 0; r < NR; ++r) {
        w[r] = w_base + static_cast<size_t>(r) * row_bytes;
        accf[r] = _mm256_setzero_ps();
    }
    const int n_iter = SPARSE ? mask->nb_nz : nb;
    for (int bi = 0; bi < n_iter; ++bi) {
        const int i = SPARSE ? static_cast<int>(mask->nz_blk[bi]) : bi;
        if (bi + 2 < n_iter) {
            const int pf_i = SPARSE ? static_cast<int>(mask->nz_blk[bi + 2]) : (bi + 2);
            for (int r = 0; r < NR; ++r)
                _mm_prefetch(reinterpret_cast<const char*>(w[r] + static_cast<size_t>(pf_i) * 82u), _MM_HINT_T0);
        }
        const float yd = y[i].d;
        __m256i sumi[NR];
        for (int r = 0; r < NR; ++r) sumi[r] = _mm256_setzero_si256();
        auto do_group = [&](int g) {
            const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].qs + 32 * g));
            const size_t blk_off = static_cast<size_t>(i) * 82u;
            for (int r = 0; r < NR; ++r) {
                const uint8_t* blk = w[r] + blk_off;
                const uint8_t* qs = blk + 2 + 4 * g;
                const uint32_t h = blk[66 + g];
                const __m256i grid = _mm256_set_epi64x(
                    static_cast<long long>(iq2s_grid[qs[3] | ((h << 2) & 0x300u)]),
                    static_cast<long long>(iq2s_grid[qs[2] | ((h << 4) & 0x300u)]),
                    static_cast<long long>(iq2s_grid[qs[1] | ((h << 6) & 0x300u)]),
                    static_cast<long long>(iq2s_grid[qs[0] | ((h << 8) & 0x300u)]));
                const __m256i sgn = sgn_vec32(u32_le(blk + 34 + 4 * g));
                const uint8_t sb = blk[74 + g];
                const __m256i sc = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_set1_epi16(static_cast<short>(2 * (sb & 15) + 1))),
                    _mm_set1_epi16(static_cast<short>(2 * (sb >> 4) + 1)), 1);
                const __m256i q8s = _mm256_sign_epi8(q8, sgn);
                sumi[r] = madd_acc(sumi[r], _mm256_maddubs_epi16(grid, q8s), sc);
            }
        };
        if constexpr (SPARSE) {
            uint32_t m32 = static_cast<uint32_t>(mask->nz32[i]);
            while (m32) {
                const int g = ctz32(m32);
                m32 &= (m32 - 1u);
                do_group(g);
            }
        } else {
            for (int g = 0; g < 8; ++g) do_group(g);
        }
        for (int r = 0; r < NR; ++r) {
            const float d = h2f(u16_le(w[r] + static_cast<size_t>(i) * 82u)) * yd;
            accf[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[r]), accf[r]);
        }
    }
    for (int r = 0; r < NR; ++r) out[r] = 0.125f * hsum8(accf[r]);
}

// ============================================================================
// 5. Q2_K (type 10, 84 B / 256, Q8_K)
// ============================================================================
template <int NR, bool SPARSE>
void dot_q2_k_nr(int n, float* __restrict out, const uint8_t* __restrict w_base, size_t row_bytes,
                 const block_q8_K* __restrict y, const ActSparseMask* __restrict mask) noexcept {
    const int nb = n / QK_K;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const uint8_t* w[NR];
    __m256 accf[NR];
    for (int r = 0; r < NR; ++r) {
        w[r] = w_base + static_cast<size_t>(r) * row_bytes;
        accf[r] = _mm256_setzero_ps();
    }
    const int n_iter = SPARSE ? mask->nb_nz : nb;
    for (int bi = 0; bi < n_iter; ++bi) {
        const int i = SPARSE ? static_cast<int>(mask->nz_blk[bi]) : bi;
        if (bi + 2 < n_iter) {
            const int pf_i = SPARSE ? static_cast<int>(mask->nz_blk[bi + 2]) : (bi + 2);
            for (int r = 0; r < NR; ++r)
                _mm_prefetch(reinterpret_cast<const char*>(w[r] + static_cast<size_t>(pf_i) * 84u), _MM_HINT_T0);
        }
        const float yd = y[i].d;
        const __m256i bsums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].bsums));
        const uint32_t m32 = SPARSE ? static_cast<uint32_t>(mask->nz32[i]) : 0xFFu;
        __m256i sumi[NR];
        for (int r = 0; r < NR; ++r) {
            const block_q2_K* blk = reinterpret_cast<const block_q2_K*>(w[r] + static_cast<size_t>(i) * 84u);
            const float dmin = -yd * h2f(blk->dmin);
            const __m128i ms = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk->scales));
            const __m256i mins = _mm256_cvtepi8_epi16(_mm_and_si128(_mm_srli_epi16(ms, 4), m4));
            const __m256i prod = _mm256_madd_epi16(mins, bsums);
            accf[r] = _mm256_fmadd_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(prod), accf[r]);
            sumi[r] = _mm256_setzero_si256();
        }
        for (int j = 0; j < 2; ++j) {
            const uint32_t mj = (m32 >> (4 * j)) & 0xFu;
            if (SPARSE && mj == 0u) continue;
            const __m256i q8_0 = (mj & 1u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].qs + 128 * j + 0)) : _mm256_setzero_si256();
            const __m256i q8_1 = (mj & 2u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].qs + 128 * j + 32)) : _mm256_setzero_si256();
            const __m256i q8_2 = (mj & 4u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].qs + 128 * j + 64)) : _mm256_setzero_si256();
            const __m256i q8_3 = (mj & 8u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].qs + 128 * j + 96)) : _mm256_setzero_si256();
            for (int r = 0; r < NR; ++r) {
                const block_q2_K* blk = reinterpret_cast<const block_q2_K*>(w[r] + static_cast<size_t>(i) * 84u);
                const uint8_t* sc_b = blk->scales + 8 * j;
                const __m256i q2bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk->qs + 32 * j));
                if (!SPARSE || (mj & 1u)) {
                    const __m256i sc = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm_set1_epi16(static_cast<short>(sc_b[0] & 0xF))),
                        _mm_set1_epi16(static_cast<short>(sc_b[1] & 0xF)), 1);
                    sumi[r] = madd_acc(sumi[r], _mm256_maddubs_epi16(_mm256_and_si256(q2bits, m3), q8_0), sc);
                }
                if (!SPARSE || (mj & 2u)) {
                    const __m256i sc = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm_set1_epi16(static_cast<short>(sc_b[2] & 0xF))),
                        _mm_set1_epi16(static_cast<short>(sc_b[3] & 0xF)), 1);
                    sumi[r] = madd_acc(sumi[r], _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q2bits, 2), m3), q8_1), sc);
                }
                if (!SPARSE || (mj & 4u)) {
                    const __m256i sc = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm_set1_epi16(static_cast<short>(sc_b[4] & 0xF))),
                        _mm_set1_epi16(static_cast<short>(sc_b[5] & 0xF)), 1);
                    sumi[r] = madd_acc(sumi[r], _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q2bits, 4), m3), q8_2), sc);
                }
                if (!SPARSE || (mj & 8u)) {
                    const __m256i sc = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm_set1_epi16(static_cast<short>(sc_b[6] & 0xF))),
                        _mm_set1_epi16(static_cast<short>(sc_b[7] & 0xF)), 1);
                    sumi[r] = madd_acc(sumi[r], _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q2bits, 6), m3), q8_3), sc);
                }
            }
        }
        for (int r = 0; r < NR; ++r) {
            const block_q2_K* blk = reinterpret_cast<const block_q2_K*>(w[r] + static_cast<size_t>(i) * 84u);
            const float d = yd * h2f(blk->d);
            accf[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[r]), accf[r]);
        }
    }
    for (int r = 0; r < NR; ++r) out[r] = hsum8(accf[r]);
}

// ============================================================================
// 6. MXFP4 (type 39, 17 B / 32, Q8_0) - true zero-DRAM-read block skip, 0-ULP!
// Matches dot_mxfp4_q8_0's even/odd 2-accumulator split + odd-nb scalar tail.
// ============================================================================
inline __m256i mxfp4_quads(__m256i q4, __m256i q8) noexcept {
#if STRATA_POLY_NEMO_VNNI
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(q4, q4), _mm256_sign_epi8(q8, q4));
#else
    return _mm256_madd_epi16(mul_add_epi8_signed(q4, q8), _mm256_set1_epi16(1));
#endif
}

template <int NR, bool SPARSE>
void dot_mxfp4_nr(int n, float* __restrict out, const uint8_t* __restrict w_base, size_t row_bytes,
                  const block_q8_0* __restrict y, const ActSparseMask* __restrict mask) noexcept {
    const int nb = n / QK_MXFP4;
    const int nb_even = nb & ~1;
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_fp4));
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const uint8_t* w[NR];
    __m256 accf0[NR], accf1[NR];
    for (int r = 0; r < NR; ++r) {
        w[r] = w_base + static_cast<size_t>(r) * row_bytes;
        accf0[r] = _mm256_setzero_ps();
        accf1[r] = _mm256_setzero_ps();
    }
    bool have_tail = false;
    if constexpr (!SPARSE) {
        for (int ib = 0; ib < nb_even; ib += 2) {
            if (ib + 4 < nb_even) {
                for (int r = 0; r < NR; ++r)
                    _mm_prefetch(reinterpret_cast<const char*>(w[r] + static_cast<size_t>(ib + 4) * 17u), _MM_HINT_T0);
            }
            const float yd0 = h2f(y[ib + 0].d);
            const float yd1 = h2f(y[ib + 1].d);
            const __m256i q8_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[ib + 0].qs));
            const __m256i q8_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[ib + 1].qs));
            for (int r = 0; r < NR; ++r) {
                const block_mxfp4* b0 = reinterpret_cast<const block_mxfp4*>(w[r] + static_cast<size_t>(ib + 0) * 17u);
                const block_mxfp4* b1 = reinterpret_cast<const block_mxfp4*>(w[r] + static_cast<size_t>(ib + 1) * 17u);
                const __m128i q4b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0->qs));
                const __m128i q4b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1->qs));
                const __m256i q4_0 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_shuffle_epi8(lut, _mm_and_si128(q4b0, m4))),
                    _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q4b0, 4), m4)), 1);
                const __m256i q4_1 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_shuffle_epi8(lut, _mm_and_si128(q4b1, m4))),
                    _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q4b1, 4), m4)), 1);
                const __m256i p0 = mxfp4_quads(q4_0, q8_0);
                const __m256i p1 = mxfp4_quads(q4_1, q8_1);
                accf0[r] = _mm256_fmadd_ps(_mm256_set1_ps(yd0 * e8m0_to_fp32_half_local(b0->e)), _mm256_cvtepi32_ps(p0), accf0[r]);
                accf1[r] = _mm256_fmadd_ps(_mm256_set1_ps(yd1 * e8m0_to_fp32_half_local(b1->e)), _mm256_cvtepi32_ps(p1), accf1[r]);
            }
        }
        have_tail = (nb & 1) != 0;
    } else {
        const int n_iter = mask->nb_nz;
        for (int bi = 0; bi < n_iter; ++bi) {
            const int ib = static_cast<int>(mask->nz_blk[bi]);
            if (ib >= nb_even) {
                have_tail = true;
                continue;
            }
            if (bi + 4 < n_iter) {
                const int pf_ib = static_cast<int>(mask->nz_blk[bi + 4]);
                for (int r = 0; r < NR; ++r)
                    _mm_prefetch(reinterpret_cast<const char*>(w[r] + static_cast<size_t>(pf_ib) * 17u), _MM_HINT_T0);
            }
            const float yd = h2f(y[ib].d);
            const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[ib].qs));
            for (int r = 0; r < NR; ++r) {
                const block_mxfp4* blk = reinterpret_cast<const block_mxfp4*>(w[r] + static_cast<size_t>(ib) * 17u);
                const __m128i q4bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk->qs));
                const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q4bits, m4));
                const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q4bits, 4), m4));
                const __m256i q4 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                const __m256i p32 = mxfp4_quads(q4, q8);
                const __m256 sc = _mm256_set1_ps(yd * e8m0_to_fp32_half_local(blk->e));
                if ((ib & 1) == 0) accf0[r] = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(p32), accf0[r]);
                else accf1[r] = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(p32), accf1[r]);
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        float sumf = hsum8(_mm256_add_ps(accf0[r], accf1[r]));
        if (have_tail) {
            const int ib = nb - 1;
            const block_mxfp4* blk = reinterpret_cast<const block_mxfp4*>(w[r] + static_cast<size_t>(ib) * 17u);
            const float d = h2f(y[ib].d) * e8m0_to_fp32_half_local(blk->e);
            int sumi1 = 0, sumi2 = 0;
            for (int j = 0; j < QK_MXFP4 / 2; ++j) {
                sumi1 += y[ib].qs[j] * kvalues_fp4[blk->qs[j] & 0xF];
                sumi2 += y[ib].qs[j + QK_MXFP4 / 2] * kvalues_fp4[blk->qs[j] >> 4];
            }
            sumf += d * static_cast<float>(sumi1 + sumi2);
        }
        out[r] = sumf;
    }
}

template <int NR>
void dispatch_nr(int type, int n, float* out, const void* w_base, size_t row_bytes,
                 const void* act, const ActSparseMask* mask) noexcept {
    const auto* wb = static_cast<const uint8_t*>(w_base);
    const bool sp = mask != nullptr && mask->valid;
    switch (type) {
        case 16:  // IQ2_XXS
            if (sp) dot_iq2_xxs_nr<NR, true>(n, out, wb, row_bytes, static_cast<const block_q8_K*>(act), mask);
            else dot_iq2_xxs_nr<NR, false>(n, out, wb, row_bytes, static_cast<const block_q8_K*>(act), nullptr);
            return;
        case 19:  // IQ1_S
            if (sp) dot_iq1_s_nr<NR, true>(n, out, wb, row_bytes, static_cast<const block_q8_K*>(act), mask);
            else dot_iq1_s_nr<NR, false>(n, out, wb, row_bytes, static_cast<const block_q8_K*>(act), nullptr);
            return;
        case 17:  // IQ2_XS
            if (sp) dot_iq2_xs_nr<NR, true>(n, out, wb, row_bytes, static_cast<const block_q8_K*>(act), mask);
            else dot_iq2_xs_nr<NR, false>(n, out, wb, row_bytes, static_cast<const block_q8_K*>(act), nullptr);
            return;
        case 22:  // IQ2_S
            if (sp) dot_iq2_s_nr<NR, true>(n, out, wb, row_bytes, static_cast<const block_q8_K*>(act), mask);
            else dot_iq2_s_nr<NR, false>(n, out, wb, row_bytes, static_cast<const block_q8_K*>(act), nullptr);
            return;
        case 10:  // Q2_K
            if (sp) dot_q2_k_nr<NR, true>(n, out, wb, row_bytes, static_cast<const block_q8_K*>(act), mask);
            else dot_q2_k_nr<NR, false>(n, out, wb, row_bytes, static_cast<const block_q8_K*>(act), nullptr);
            return;
        case 39:  // MXFP4
            if (sp) dot_mxfp4_nr<NR, true>(n, out, wb, row_bytes, static_cast<const block_q8_0*>(act), mask);
            else dot_mxfp4_nr<NR, false>(n, out, wb, row_bytes, static_cast<const block_q8_0*>(act), nullptr);
            return;
        default:
            return;
    }
}

#if !STRATA_POLY_NEMO_VNNI
// Fast accurate AVX2 expm1(x) for x in [0, 18.0f] (< 2 ULP relative error across all x >= 0, zero cancellation near 0).
inline __m256 fast_expm1_pos8(__m256 x) noexcept {
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, ln2_hi, x);
    r = _mm256_fnmadd_ps(kf, ln2_lo, r);
    // Degree-6 minimax/Taylor polynomial for (exp(r) - 1 - r) / r^2 on [-ln2/2, ln2/2]
    __m256 p = _mm256_set1_ps(1.9841269841e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3888888889e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3333333333e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1666666667e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666666667e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000000000e-1f));
    const __m256 em1_r = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r);
    const __m256i ki = _mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127));
    const __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
    const __m256 exp_x = _mm256_mul_ps(_mm256_add_ps(em1_r, _mm256_set1_ps(1.0f)), pow2k);
    const __m256 em1_hi = _mm256_sub_ps(exp_x, _mm256_set1_ps(1.0f));
    const __m256 is_k0 = _mm256_cmp_ps(kf, _mm256_setzero_ps(), _CMP_EQ_OQ);
    return _mm256_blendv_ps(em1_hi, em1_r, is_k0);
}
#endif

}  // namespace

void STRATA_POLY_NEMO_X4_FN(int type, int n, float* out4, const void* w_base, size_t row_bytes,
                            const void* act, const ActSparseMask* mask) noexcept {
    dispatch_nr<4>(type, n, out4, w_base, row_bytes, act, mask);
}

void STRATA_POLY_NEMO_1S_FN(int type, int n, float* out1, const void* w_row,
                            const void* act, const ActSparseMask& mask) noexcept {
    dispatch_nr<1>(type, n, out1, w_row, 0, act, &mask);
}

// ============================================================================
// 7. IQ1_S Multi-Token (1..8 activation rows per weight decode, 0-ULP bit-exact!)
// ============================================================================
namespace {

template <int NT>
void dot_iq1_s_nt(int n, float* __restrict out, const uint8_t* __restrict w_row,
                  const block_q8_K* const* __restrict y) noexcept {
    const int nb = n / QK_K;
    __m256 accf[NT];
    float acc1[NT];
    for (int t = 0; t < NT; ++t) {
        accf[t] = _mm256_setzero_ps();
        acc1[t] = 0.0f;
    }
    for (int i = 0; i < nb; ++i) {
        if (i + 3 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(w_row + static_cast<size_t>(i + 3) * 50u), _MM_HINT_T0);
        }
        const uint8_t* blk = w_row + static_cast<size_t>(i) * 50u;
        const float dw = h2f(u16_le(blk));
        __m256i sumi[NT];
        int delta_i[NT];
        for (int t = 0; t < NT; ++t) {
            sumi[t] = _mm256_setzero_si256();
            delta_i[t] = 0;
        }
        for (int g = 0; g < 8; ++g) {
            const uint8_t* qs = blk + 2 + 4 * g;
            const uint16_t qh = u16_le(blk + 34 + 2 * g);
            const int ls = 2 * static_cast<int>((qh >> 12) & 7u) + 1;
            const int ls_signed = (qh & 0x8000u) ? -ls : ls;
            const __m256i v_ls = _mm256_set1_epi16(static_cast<short>(ls));
            const uint32_t i0 = qs[0] | ((static_cast<uint32_t>(qh) & 7u) << 8);
            const uint32_t i1 = qs[1] | (((static_cast<uint32_t>(qh) >> 3) & 7u) << 8);
            const uint32_t i2 = qs[2] | (((static_cast<uint32_t>(qh) >> 6) & 7u) << 8);
            const uint32_t i3 = qs[3] | (((static_cast<uint32_t>(qh) >> 9) & 7u) << 8);
            const __m256i grid = _mm256_set_epi64x(static_cast<long long>(iq1s_grid[i3]),
                                                   static_cast<long long>(iq1s_grid[i2]),
                                                   static_cast<long long>(iq1s_grid[i1]),
                                                   static_cast<long long>(iq1s_grid[i0]));
            const __m256i grid_abs = _mm256_sign_epi8(grid, grid);
            for (int t = 0; t < NT; ++t) {
                const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].qs + 32 * g));
                const __m256i q8s = _mm256_sign_epi8(q8, grid);
                sumi[t] = madd_acc(sumi[t], _mm256_maddubs_epi16(grid_abs, q8s), v_ls);
                const int bsum_g = static_cast<int>(y[t][i].bsums[2 * g]) + static_cast<int>(y[t][i].bsums[2 * g + 1]);
                delta_i[t] += ls_signed * bsum_g;
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float d = y[t][i].d * dw;
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
            acc1[t] += d * static_cast<float>(delta_i[t]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum8(accf[t]) + IQ1S_DELTA * acc1[t];
}

}  // namespace

void STRATA_POLY_NEMO_IQ1S_ROWS_FN(int n, int rows, float* s, const void* w, const void* const* a) noexcept {
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* ys = reinterpret_cast<const block_q8_K* const*>(a);
    int k = 0;
    while (k < rows) {
        const int take = (rows - k >= 8) ? 8 : (rows - k);
        switch (take) {
            case 8: dot_iq1_s_nt<8>(n, s + k, wb, ys + k); break;
            case 7: dot_iq1_s_nt<7>(n, s + k, wb, ys + k); break;
            case 6: dot_iq1_s_nt<6>(n, s + k, wb, ys + k); break;
            case 5: dot_iq1_s_nt<5>(n, s + k, wb, ys + k); break;
            case 4: dot_iq1_s_nt<4>(n, s + k, wb, ys + k); break;
            case 3: dot_iq1_s_nt<3>(n, s + k, wb, ys + k); break;
            case 2: dot_iq1_s_nt<2>(n, s + k, wb, ys + k); break;
            default: dot_iq1_s_nt<1>(n, s + k, wb, ys + k); break;
        }
        k += take;
    }
}

#if !STRATA_POLY_NEMO_VNNI
void cpu_nemo_sqrelu_avx2(int span, const float* us, float up_scale, float limit, float* dst) noexcept {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 vscale = _mm256_set1_ps(up_scale);
    const __m256 vlim = _mm256_set1_ps(limit);
    const __m256 vinv_lim2 = _mm256_set1_ps(2.0f / limit);
    const __m256 vmax2y = _mm256_set1_ps(18.0f);
    const __m256 vtwo = _mm256_set1_ps(2.0f);
    int q = 0;
    for (; q + 8 <= span; q += 8) {
        const __m256 s = _mm256_mul_ps(_mm256_loadu_ps(us + q), vscale);
        const __m256 pos = _mm256_cmp_ps(s, zero, _CMP_GT_OQ);
        if (_mm256_movemask_ps(pos) == 0) {
            _mm256_storeu_ps(dst + q, zero);
            continue;
        }
        const __m256 x2 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(s, vinv_lim2), zero), vmax2y);
        const __m256 em1 = fast_expm1_pos8(x2);
        const __m256 th = _mm256_div_ps(em1, _mm256_add_ps(em1, vtwo));
        const __m256 z = _mm256_and_ps(pos, _mm256_mul_ps(th, vlim));
        _mm256_storeu_ps(dst + q, _mm256_mul_ps(z, z));
    }
    for (; q < span; ++q) {
        const float s = us[q] * up_scale;
        if (s <= 0.0f) {
            dst[q] = 0.0f;
        } else {
            const float x2 = (s * (2.0f / limit)) < 18.0f ? (s * (2.0f / limit)) : 18.0f;
            const __m256 em1v = fast_expm1_pos8(_mm256_set1_ps(x2));
            const float em1 = _mm_cvtss_f32(_mm256_castps256_ps128(em1v));
            const float z = (em1 / (em1 + 2.0f)) * limit;
            dst[q] = z * z;
        }
    }
}
#endif

}  // namespace strata::poly::detail
