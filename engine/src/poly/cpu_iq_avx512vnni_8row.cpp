// src/poly/cpu_iq_avx512vnni_8row.cpp - EVEX AVX-512 VNNI + VBMI 8-token IQ/K-quant CPU expert dot kernels.
//
// Compiled with -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512vnni -mavx512vbmi -mavx2 -mfma -mf16c (GCC/Clang)
// or /arch:AVX512 (MSVC; plus /clang:-mavx512vnni /clang:-mavx512vbmi on clang-cl).
//
// ZERO startup static constructors: every global table is constexpr or plain C POD static const from
// strata-quant-common.h.  The two VBMI byte-plane tables (Iq3sPlanes, Iq3xxsPlanes) are built lazily on first call
// after runtime CPUID + OS XCR0 verification, so non-AVX-512 CPUs never SIGILL.
//
// Each 256-value super-block is decoded ONCE into 512-bit ZMM registers (64 values/step = 4 steps/block) and applied
// across up to 8 tokens simultaneously.  With 32 AVX-512 vector registers, all 8 float accumulators (YMM) and all 8
// int32 accumulators (ZMM) remain resident with zero spills.  Reducing each ZMM int32 accumulator to YMM before the
// per-block FMADD preserves bit-for-bit (0-ULP) parity with cpu_iq8_dot_rows_avx2 across all 10 formats:
//   Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22),
//   IQ4_XS (23).

#if !defined(__AVX512F__) || !defined(__AVX512DQ__) || !defined(__AVX512BW__) || !defined(__AVX512VL__)
#error "cpu_iq_avx512vnni_8row.cpp needs AVX-512 F, DQ, BW and VL"
#endif

#if (!defined(_MSC_VER) || defined(__clang__)) && (!defined(__AVX512VNNI__) || !defined(__AVX512VBMI__))
#error "cpu_iq_avx512vnni_8row.cpp needs AVX-512 VNNI and VBMI"
#endif

#include "cpu_iq_avx2_8row.hpp"

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::poly::detail {
namespace {

#if defined(_MSC_VER)
#define STRATA_IQ8_NOINLINE __declspec(noinline)
#else
#define STRATA_IQ8_NOINLINE __attribute__((noinline))
#endif

inline float h2f(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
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

// Compile-time even-parity 8-bit sign mask table (bit k == 1 iff element k is negative). Zero runtime constructor.
struct EvenSignMask8Table {
    uint8_t v[128];
    constexpr EvenSignMask8Table() : v{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int k = 0; k < 7; ++k) par ^= (i >> k) & 1;
            v[i] = static_cast<uint8_t>(i | (par << 7));
        }
    }
};
static constexpr EvenSignMask8Table kEvenSignMask8{};
static_assert(kEvenSignMask8.v[0] == 0x00u && kEvenSignMask8.v[1] == 0x81u && kEvenSignMask8.v[2] == 0x82u &&
                  kEvenSignMask8.v[3] == 0x03u && kEvenSignMask8.v[127] == 0xFFu,
              "kEvenSignMask8 parity table mismatch");

// Lookup permutation for 64 grid words across 4 ZMM byte planes so in-lane unpacklo/hi_epi8/16 yields linear g[0..3].
struct alignas(64) Iq3Order {
    uint8_t v[64];
    constexpr Iq3Order() : v{} {
        for (int L = 0; L < 4; ++L) {
            for (int c = 0; c < 4; ++c) {
                for (int m = 0; m < 4; ++m) {
                    v[16 * L + 4 * c + m] = static_cast<uint8_t>(16 * c + 4 * L + m);
                }
            }
        }
    }
};
static constexpr Iq3Order kIq3Order{};

// VBMI byte-plane tables for IQ3_S (512 words = 4 quarters x 128B per byte plane) and IQ3_XXS (256 words = 2 halves).
// Initialized lazily on first call (never at process startup) and shared across all NT template instantiations.
struct alignas(64) Iq3sPlanes {
    uint8_t t[4][4][128];
    Iq3sPlanes() noexcept : t{} {
        for (int b = 0; b < 4; ++b) {
            for (int q = 0; q < 4; ++q) {
                for (int i = 0; i < 128; ++i) {
                    t[b][q][i] = static_cast<uint8_t>(iq3s_grid[128 * q + i] >> (8 * b));
                }
            }
        }
    }
};

inline const Iq3sPlanes& iq3s_planes() noexcept {
    static const Iq3sPlanes p{};
    return p;
}

struct alignas(64) Iq3xxsPlanes {
    uint8_t t[4][2][128];
    Iq3xxsPlanes() noexcept : t{} {
        for (int b = 0; b < 4; ++b) {
            for (int q = 0; q < 2; ++q) {
                for (int i = 0; i < 128; ++i) {
                    t[b][q][i] = static_cast<uint8_t>(iq3xxs_grid[128 * q + i] >> (8 * b));
                }
            }
        }
    }
};

inline const Iq3xxsPlanes& iq3xxs_planes() noexcept {
    static const Iq3xxsPlanes p{};
    return p;
}

alignas(64) static constexpr uint8_t kScaleShuffleK4Zmm[256] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,  8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
};

alignas(16) static constexpr uint8_t kScaleShuffle16[128] = {
     0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
     2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,
     4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,
     6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,
     8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,
    10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
    12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
    14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15,
};

alignas(64) static constexpr uint8_t kHbitMaskZmm[256] = {
    0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01, 0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,
    0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01, 0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,
    0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02, 0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02,
    0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02, 0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02,
    0x04,0x04,0x04,0x04,0x04,0x04,0x04,0x04, 0x04,0x04,0x04,0x04,0x04,0x04,0x04,0x04,
    0x04,0x04,0x04,0x04,0x04,0x04,0x04,0x04, 0x04,0x04,0x04,0x04,0x04,0x04,0x04,0x04,
    0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08, 0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,
    0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08, 0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,
    0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10, 0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,
    0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10, 0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,
    0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20, 0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,
    0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20, 0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,
    0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40, 0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,
    0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40, 0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,
    0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,
    0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,
};

alignas(16) static constexpr uint8_t kAbsIq4nl[16] = {
    127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113,
};

// Keep read-only 1-2 KB VBMI LUT pointers inside the block loop so LICM does not hoist 16-32 ZMM loads onto the stack.
inline const uint8_t* no_hoist_ptr(const uint8_t* p) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    volatile std::uintptr_t v = reinterpret_cast<std::uintptr_t>(p);
    return reinterpret_cast<const uint8_t*>(v);
#elif defined(__GNUC__) || defined(__clang__)
    __asm__ volatile("" : "+r"(p));
    return p;
#else
    return p;
#endif
}

inline float hsum8(__m256 v) noexcept {
    // Match cpu_iq_avx2_8row.inc / quant hsum_float_8() reduction order for bit-exact parity.
    __m128 s = _mm256_extractf128_ps(v, 1);
    s = _mm_add_ps(s, _mm256_castps256_ps128(v));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

inline __m256i sum512_to_256(__m512i v) noexcept {
    return _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
}

// Build a 512-bit int16 scale vector with s0 in the low 256 bits (16 lanes) and s1 in the high 256 bits (16 lanes).
inline __m512i sc32x2(int s0, int s1) noexcept {
    return _mm512_mask_set1_epi16(_mm512_set1_epi16(static_cast<short>(s0)),
                                   static_cast<__mmask32>(0xFFFF0000u), static_cast<short>(s1));
}

// Build a 512-bit int16 scale vector for four 16-element groups packed into two scale bytes (sb0, sb1).
inline __m512i sc16x4(uint8_t sb0, uint8_t sb1) noexcept {
    __m512i sc = _mm512_set1_epi16(static_cast<short>(2 * (sb0 & 15) + 1));
    sc = _mm512_mask_set1_epi16(sc, static_cast<__mmask32>(0x0000FF00u), static_cast<short>(2 * (sb0 >> 4) + 1));
    sc = _mm512_mask_set1_epi16(sc, static_cast<__mmask32>(0x00FF0000u), static_cast<short>(2 * (sb1 & 15) + 1));
    sc = _mm512_mask_set1_epi16(sc, static_cast<__mmask32>(0xFF000000u), static_cast<short>(2 * (sb1 >> 4) + 1));
    return sc;
}

inline __mmask64 even_sign_mask64(uint32_t w0, uint32_t w1) noexcept {
    const uint64_t m =
        static_cast<uint64_t>(kEvenSignMask8.v[(w0 >>  0) & 127u])        |
        (static_cast<uint64_t>(kEvenSignMask8.v[(w0 >>  7) & 127u]) <<  8) |
        (static_cast<uint64_t>(kEvenSignMask8.v[(w0 >> 14) & 127u]) << 16) |
        (static_cast<uint64_t>(kEvenSignMask8.v[(w0 >> 21) & 127u]) << 24) |
        (static_cast<uint64_t>(kEvenSignMask8.v[(w1 >>  0) & 127u]) << 32) |
        (static_cast<uint64_t>(kEvenSignMask8.v[(w1 >>  7) & 127u]) << 40) |
        (static_cast<uint64_t>(kEvenSignMask8.v[(w1 >> 14) & 127u]) << 48) |
        (static_cast<uint64_t>(kEvenSignMask8.v[(w1 >> 21) & 127u]) << 56);
    return static_cast<__mmask64>(m);
}

constexpr int kPrefetchAhead = 2048;

inline void prefetch_ahead(const uint8_t* p) noexcept {
    _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(p + 64), _MM_HINT_T0);
}

// ---- IQ3_S (21, 110 B): VBMI vpermi2b full-block grid decode + raw 64-bit sign mask + 512-bit VPDPWSSD ----
inline void decode_iq3s_block(const uint8_t* blk, __m512i order, const uint8_t* planes_raw, __m512i g[4]) noexcept {
    const __m512i qs = _mm512_permutexvar_epi8(order, _mm512_loadu_si512(static_cast<const void*>(blk + 2)));
    const uint64_t qh = u64_le(blk + 66);
    const __mmask64 hi = _mm512_movepi8_mask(
        _mm512_permutexvar_epi8(order, _mm512_movm_epi8(static_cast<__mmask64>(qh))));
    const __mmask64 b7 = _mm512_movepi8_mask(qs);
    const uint8_t* pbase = no_hoist_ptr(planes_raw);

    __m512i P[4];
    for (int b = 0; b < 4; ++b) {
        const __m512i* pt = reinterpret_cast<const __m512i*>(pbase + static_cast<size_t>(b) * 512);
        const __m512i r0 = _mm512_permutex2var_epi8(_mm512_load_si512(pt + 0), qs, _mm512_load_si512(pt + 1));
        const __m512i r1 = _mm512_permutex2var_epi8(_mm512_load_si512(pt + 2), qs, _mm512_load_si512(pt + 3));
        const __m512i r2 = _mm512_permutex2var_epi8(_mm512_load_si512(pt + 4), qs, _mm512_load_si512(pt + 5));
        const __m512i r3 = _mm512_permutex2var_epi8(_mm512_load_si512(pt + 6), qs, _mm512_load_si512(pt + 7));
        P[b] = _mm512_mask_blend_epi8(hi, _mm512_mask_blend_epi8(b7, r0, r1), _mm512_mask_blend_epi8(b7, r2, r3));
    }
    const __m512i l01 = _mm512_unpacklo_epi8(P[0], P[1]);
    const __m512i h01 = _mm512_unpackhi_epi8(P[0], P[1]);
    const __m512i l23 = _mm512_unpacklo_epi8(P[2], P[3]);
    const __m512i h23 = _mm512_unpackhi_epi8(P[2], P[3]);
    g[0] = _mm512_unpacklo_epi16(l01, l23);
    g[1] = _mm512_unpackhi_epi16(l01, l23);
    g[2] = _mm512_unpacklo_epi16(h01, h23);
    g[3] = _mm512_unpackhi_epi16(h01, h23);
}

template <int NT>
STRATA_IQ8_NOINLINE void row_dot_iq3s(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res,
                                      const Iq3sPlanes& planes) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i order = _mm512_load_si512(static_cast<const void*>(kIq3Order.v));
    const uint8_t* planes_raw = reinterpret_cast<const uint8_t*>(planes.t);

    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + static_cast<size_t>(i) * 110;
        prefetch_ahead(blk + kPrefetchAhead);

        __m512i g[4];
        decode_iq3s_block(blk, order, planes_raw, g);

        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = zero;
        for (int p = 0; p < 4; ++p) {
            const __mmask64 sg = static_cast<__mmask64>(u64_le(blk + 74 + 8 * p));
            const uint8_t ls = blk[106 + p];
            const __m512i sc = sc32x2(2 * (ls & 15) + 1, 2 * (ls >> 4) + 1);
            const int off = 64 * p;
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512(static_cast<const void*>(y[t][i].qs + off));
                const __m512i ys = _mm512_mask_sub_epi8(yv, sg, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g[p], ys), sc);
            }
        }
        const float dx = h2f(u16_le(blk));
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sum512_to_256(acci[t])),
                                      accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

// ---- IQ3_XXS (18, 98 B): VBMI vpermi2b full-block grid decode + 8-bit even-sign mask + 512-bit VPDPWSSD ----
inline void decode_iq3xxs_block(const uint8_t* blk, __m512i order, const uint8_t* planes_raw, __m512i g[4]) noexcept {
    const __m512i qs = _mm512_permutexvar_epi8(order, _mm512_loadu_si512(static_cast<const void*>(blk + 2)));
    const __mmask64 b7 = _mm512_movepi8_mask(qs);
    const uint8_t* pbase = no_hoist_ptr(planes_raw);

    __m512i P[4];
    for (int b = 0; b < 4; ++b) {
        const __m512i* pt = reinterpret_cast<const __m512i*>(pbase + static_cast<size_t>(b) * 256);
        const __m512i r0 = _mm512_permutex2var_epi8(_mm512_load_si512(pt + 0), qs, _mm512_load_si512(pt + 1));
        const __m512i r1 = _mm512_permutex2var_epi8(_mm512_load_si512(pt + 2), qs, _mm512_load_si512(pt + 3));
        P[b] = _mm512_mask_blend_epi8(b7, r0, r1);
    }
    const __m512i l01 = _mm512_unpacklo_epi8(P[0], P[1]);
    const __m512i h01 = _mm512_unpackhi_epi8(P[0], P[1]);
    const __m512i l23 = _mm512_unpacklo_epi8(P[2], P[3]);
    const __m512i h23 = _mm512_unpackhi_epi8(P[2], P[3]);
    g[0] = _mm512_unpacklo_epi16(l01, l23);
    g[1] = _mm512_unpackhi_epi16(l01, l23);
    g[2] = _mm512_unpacklo_epi16(h01, h23);
    g[3] = _mm512_unpackhi_epi16(h01, h23);
}

template <int NT>
STRATA_IQ8_NOINLINE void row_dot_iq3xxs(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res,
                                        const Iq3xxsPlanes& planes) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i order = _mm512_load_si512(static_cast<const void*>(kIq3Order.v));
    const uint8_t* planes_raw = reinterpret_cast<const uint8_t*>(planes.t);

    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + static_cast<size_t>(i) * 98;
        prefetch_ahead(blk + kPrefetchAhead);

        __m512i g[4];
        decode_iq3xxs_block(blk, order, planes_raw, g);

        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = zero;
        for (int p = 0; p < 4; ++p) {
            const uint32_t w0 = u32_le(blk + 66 + 8 * p);
            const uint32_t w1 = u32_le(blk + 70 + 8 * p);
            const __mmask64 sg = even_sign_mask64(w0, w1);
            const __m512i sc = sc32x2(2 * static_cast<int>(w0 >> 28) + 1, 2 * static_cast<int>(w1 >> 28) + 1);
            const int off = 64 * p;
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512(static_cast<const void*>(y[t][i].qs + off));
                const __m512i ys = _mm512_mask_sub_epi8(yv, sg, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g[p], ys), sc);
            }
        }
        const float dx = h2f(u16_le(blk));
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sum512_to_256(acci[t])),
                                      accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = 0.25f * hsum8(accf[t]);
}

// ---- Opt-in nr-row L1-packed IQ3_S / IQ3_XXS kernels (single outer frame, single planes() lookup) ----
template <int NT>
inline void pack_q8k_blocks(int nblocks, const block_q8_K* const* y, int8_t* qs_pack, float* d_pack) noexcept {
    for (int i = 0; i < nblocks; ++i) {
        for (int t = 0; t < NT; ++t) {
            const int idx = i * NT + t;
            d_pack[idx] = y[t][i].d;
            const int8_t* src = y[t][i].qs;
            int8_t* dst = qs_pack + static_cast<size_t>(idx) * 256;
            for (int c = 0; c < 8; ++c) {
                _mm256_store_si256(
                    reinterpret_cast<__m256i*>(dst + 32 * c),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32 * c)));
            }
        }
    }
}

template <int TY, int NT, bool Packed, bool Prefetch>
inline void nr_rows_iq3_body(int nblocks, int nr, float* out, int out_stride, const uint8_t* w,
                             size_t row_bytes, const block_q8_K* const* y, const int8_t* qs_pack,
                             const float* d_pack, const uint8_t* pbase) noexcept {
    static_assert(TY == 21 || TY == 18, "nr_rows_iq3_body supports only IQ3_S (21) and IQ3_XXS (18)");
    constexpr size_t kBlkBytes = (TY == 21) ? 110 : 98;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i order = _mm512_load_si512(static_cast<const void*>(kIq3Order.v));
    for (int r = 0; r < nr; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * row_bytes;
        const size_t total_rem = static_cast<size_t>(nr - r) * row_bytes;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nblocks; ++i) {
            const size_t blk_off = static_cast<size_t>(i) * kBlkBytes;
            const uint8_t* blk = row + blk_off;
            if constexpr (Prefetch) {
                if (total_rem > blk_off && total_rem - blk_off > 512u) {
                    _mm_prefetch(reinterpret_cast<const char*>(blk + 512), _MM_HINT_T0);
                }
            }
            __m512i g[4];
            if constexpr (TY == 21) {
                decode_iq3s_block(blk, order, pbase, g);
            } else {
                decode_iq3xxs_block(blk, order, pbase, g);
            }
            __m512i acci[NT];
            for (int t = 0; t < NT; ++t) acci[t] = zero;
            for (int p = 0; p < 4; ++p) {
                __mmask64 sg;
                __m512i sc;
                if constexpr (TY == 21) {
                    sg = static_cast<__mmask64>(u64_le(blk + 74 + 8 * p));
                    const uint8_t ls = blk[106 + p];
                    sc = sc32x2(2 * (ls & 15) + 1, 2 * (ls >> 4) + 1);
                } else {
                    const uint32_t w0 = u32_le(blk + 66 + 8 * p);
                    const uint32_t w1 = u32_le(blk + 70 + 8 * p);
                    sg = even_sign_mask64(w0, w1);
                    sc = sc32x2(2 * static_cast<int>(w0 >> 28) + 1, 2 * static_cast<int>(w1 >> 28) + 1);
                }
                const int off = 64 * p;
                for (int t = 0; t < NT; ++t) {
                    __m512i yv;
                    if constexpr (Packed) {
                        yv = _mm512_load_si512(static_cast<const void*>(qs_pack + static_cast<size_t>(i * NT + t) * 256 + off));
                    } else {
                        yv = _mm512_loadu_si512(static_cast<const void*>(y[t][i].qs + off));
                    }
                    const __m512i ys = _mm512_mask_sub_epi8(yv, sg, zero, yv);
                    acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g[p], ys), sc);
                }
            }
            const float dx = h2f(u16_le(blk));
            for (int t = 0; t < NT; ++t) {
                float dy;
                if constexpr (Packed) {
                    dy = d_pack[i * NT + t];
                } else {
                    dy = y[t][i].d;
                }
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * dy), _mm256_cvtepi32_ps(sum512_to_256(acci[t])),
                                          accf[t]);
            }
        }
        float* dst = out + static_cast<size_t>(r) * out_stride;
        for (int t = 0; t < NT; ++t) {
            if constexpr (TY == 21) {
                dst[t] = hsum8(accf[t]);
            } else {
                dst[t] = 0.25f * hsum8(accf[t]);
            }
        }
    }
}

template <int TY, int NT, int PackBlocks, bool Prefetch>
STRATA_IQ8_NOINLINE void nr_rows_iq3_tier(int nblocks, int nr, float* out, int out_stride, const uint8_t* w,
                                          size_t row_bytes, const void* const* act_rows,
                                          const uint8_t* pbase) noexcept {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = static_cast<const block_q8_K*>(act_rows[t]);
    if constexpr (PackBlocks > 0) {
        alignas(64) int8_t qs_pack[PackBlocks * NT * 256];
        float d_pack[PackBlocks * NT];
        pack_q8k_blocks<NT>(nblocks, y, qs_pack, d_pack);
        nr_rows_iq3_body<TY, NT, true, Prefetch>(nblocks, nr, out, out_stride, w, row_bytes, y, qs_pack, d_pack, pbase);
    } else {
        nr_rows_iq3_body<TY, NT, false, Prefetch>(nblocks, nr, out, out_stride, w, row_bytes, y, nullptr, nullptr,
                                                  pbase);
    }
}

template <int TY, int NT>
inline void nr_rows_iq3(int nblocks, int nr, float* out, int out_stride, const uint8_t* w, size_t row_bytes,
                        const void* const* act_rows, const uint8_t* pbase) noexcept {
    if (nblocks <= 2) {
        nr_rows_iq3_tier<TY, NT, 2, true>(nblocks, nr, out, out_stride, w, row_bytes, act_rows, pbase);
    } else if (nblocks <= 8) {
        nr_rows_iq3_tier<TY, NT, 8, false>(nblocks, nr, out, out_stride, w, row_bytes, act_rows, pbase);
    } else {
        nr_rows_iq3_tier<TY, NT, 0, false>(nblocks, nr, out, out_stride, w, row_bytes, act_rows, pbase);
    }
}

template <int TY>
inline void dispatch_nr_rows_iq3(int nblocks, int nr, int m, float* out, int out_stride, const uint8_t* w_base,
                                 size_t row_bytes, const void* const* act_rows, const uint8_t* pbase) noexcept {
    for (int t0 = 0; t0 < m;) {
        const int k = (m - t0) < 8 ? (m - t0) : 8;
        switch (k) {
            case 1: nr_rows_iq3<TY, 1>(nblocks, nr, out + t0, out_stride, w_base, row_bytes, act_rows + t0, pbase); break;
            case 2: nr_rows_iq3<TY, 2>(nblocks, nr, out + t0, out_stride, w_base, row_bytes, act_rows + t0, pbase); break;
            case 3: nr_rows_iq3<TY, 3>(nblocks, nr, out + t0, out_stride, w_base, row_bytes, act_rows + t0, pbase); break;
            case 4: nr_rows_iq3<TY, 4>(nblocks, nr, out + t0, out_stride, w_base, row_bytes, act_rows + t0, pbase); break;
            case 5: nr_rows_iq3<TY, 5>(nblocks, nr, out + t0, out_stride, w_base, row_bytes, act_rows + t0, pbase); break;
            case 6: nr_rows_iq3<TY, 6>(nblocks, nr, out + t0, out_stride, w_base, row_bytes, act_rows + t0, pbase); break;
            case 7: nr_rows_iq3<TY, 7>(nblocks, nr, out + t0, out_stride, w_base, row_bytes, act_rows + t0, pbase); break;
            default: nr_rows_iq3<TY, 8>(nblocks, nr, out + t0, out_stride, w_base, row_bytes, act_rows + t0, pbase); break;
        }
        t0 += k;
    }
}

// ---- IQ4_XS (23, 136 B): 512-bit ZMM nibble LUT + bit3 sign mask + VPDPWSSD ----
template <int NT>
STRATA_IQ8_NOINLINE void row_dot_iq4xs(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) noexcept {
    const __m512i abs_values512 = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kAbsIq4nl)));
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i bit3 = _mm512_set1_epi8(0x08);
    const __m512i zero = _mm512_setzero_si512();

    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + static_cast<size_t>(i) * 136;
        prefetch_ahead(blk + kPrefetchAhead);
        const uint16_t sh = u16_le(blk + 2);

        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = zero;
        for (int j = 0; j < 4; ++j) {
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8 + 32 * j));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8 + 32 * j + 16));
            const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), _mm_srli_epi16(b0, 4), 1);
            const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(b1), _mm_srli_epi16(b1, 4), 1);
            const __m512i nib = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1), m4);
            const __m512i g = _mm512_shuffle_epi8(abs_values512, nib);
            const __mmask64 sg = _mm512_testn_epi8_mask(nib, bit3);

            const uint8_t sl = blk[4 + j];
            const int ls0 = (sl & 0x0f) | (((sh >> (4 * j)) & 3) << 4);
            const int ls1 = (sl >> 4) | (((sh >> (4 * j + 2)) & 3) << 4);
            const __m512i sc = sc32x2(ls0 - 32, ls1 - 32);

            const int off = 64 * j;
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512(static_cast<const void*>(y[t][i].qs + off));
                const __m512i ys = _mm512_mask_sub_epi8(yv, sg, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        const float dx = h2f(u16_le(blk));
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sum512_to_256(acci[t])),
                                      accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

// ---- IQ2_XXS (16, 66 B): 512-bit ZMM grid decode + 8-bit even-sign mask + VPDPWSSD ----
template <int NT>
STRATA_IQ8_NOINLINE void row_dot_iq2xxs(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) noexcept {
    const __m512i zero = _mm512_setzero_si512();

    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + static_cast<size_t>(i) * 66;
        prefetch_ahead(blk + kPrefetchAhead);

        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = zero;
        for (int j = 0; j < 4; ++j) {
            const uint8_t* q = blk + 2 + 16 * j;
            const uint32_t w0_0 = u32_le(q);
            const uint32_t w1_0 = u32_le(q + 4);
            const uint32_t w0_1 = u32_le(q + 8);
            const uint32_t w1_1 = u32_le(q + 12);
            const __m512i g = _mm512_set_epi64(
                static_cast<long long>(iq2xxs_grid[w0_1 >> 24]),
                static_cast<long long>(iq2xxs_grid[(w0_1 >> 16) & 255u]),
                static_cast<long long>(iq2xxs_grid[(w0_1 >>  8) & 255u]),
                static_cast<long long>(iq2xxs_grid[w0_1 & 255u]),
                static_cast<long long>(iq2xxs_grid[w0_0 >> 24]),
                static_cast<long long>(iq2xxs_grid[(w0_0 >> 16) & 255u]),
                static_cast<long long>(iq2xxs_grid[(w0_0 >>  8) & 255u]),
                static_cast<long long>(iq2xxs_grid[w0_0 & 255u]));
            const __mmask64 sg = even_sign_mask64(w1_0, w1_1);
            const __m512i sc = sc32x2(2 * static_cast<int>(w1_0 >> 28) + 1, 2 * static_cast<int>(w1_1 >> 28) + 1);
            const int off = 64 * j;
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512(static_cast<const void*>(y[t][i].qs + off));
                const __m512i ys = _mm512_mask_sub_epi8(yv, sg, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        const float dx = h2f(u16_le(blk));
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sum512_to_256(acci[t])),
                                      accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = 0.125f * hsum8(accf[t]);
}

// ---- IQ2_XS (17, 74 B): 512-bit ZMM grid decode + 8-bit even-sign mask + VPDPWSSD ----
template <int NT>
STRATA_IQ8_NOINLINE void row_dot_iq2xs(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) noexcept {
    const __m512i zero = _mm512_setzero_si512();

    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + static_cast<size_t>(i) * 74;
        prefetch_ahead(blk + kPrefetchAhead);

        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = zero;
        for (int j = 0; j < 4; ++j) {
            uint16_t q[8];
            std::memcpy(q, blk + 2 + 16 * j, 16);
            const __m512i g = _mm512_set_epi64(
                static_cast<long long>(iq2xs_grid[q[7] & 511u]),
                static_cast<long long>(iq2xs_grid[q[6] & 511u]),
                static_cast<long long>(iq2xs_grid[q[5] & 511u]),
                static_cast<long long>(iq2xs_grid[q[4] & 511u]),
                static_cast<long long>(iq2xs_grid[q[3] & 511u]),
                static_cast<long long>(iq2xs_grid[q[2] & 511u]),
                static_cast<long long>(iq2xs_grid[q[1] & 511u]),
                static_cast<long long>(iq2xs_grid[q[0] & 511u]));
            const uint64_t sg_u64 =
                static_cast<uint64_t>(kEvenSignMask8.v[q[0] >> 9])        |
                (static_cast<uint64_t>(kEvenSignMask8.v[q[1] >> 9]) <<  8) |
                (static_cast<uint64_t>(kEvenSignMask8.v[q[2] >> 9]) << 16) |
                (static_cast<uint64_t>(kEvenSignMask8.v[q[3] >> 9]) << 24) |
                (static_cast<uint64_t>(kEvenSignMask8.v[q[4] >> 9]) << 32) |
                (static_cast<uint64_t>(kEvenSignMask8.v[q[5] >> 9]) << 40) |
                (static_cast<uint64_t>(kEvenSignMask8.v[q[6] >> 9]) << 48) |
                (static_cast<uint64_t>(kEvenSignMask8.v[q[7] >> 9]) << 56);
            const __mmask64 sg = static_cast<__mmask64>(sg_u64);
            const __m512i sc = sc16x4(blk[66 + 2 * j], blk[67 + 2 * j]);
            const int off = 64 * j;
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512(static_cast<const void*>(y[t][i].qs + off));
                const __m512i ys = _mm512_mask_sub_epi8(yv, sg, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        const float dx = h2f(u16_le(blk));
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sum512_to_256(acci[t])),
                                      accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = 0.125f * hsum8(accf[t]);
}

// ---- IQ2_S (22, 82 B): 512-bit ZMM grid decode + raw 64-bit sign mask + VPDPWSSD ----
template <int NT>
STRATA_IQ8_NOINLINE void row_dot_iq2s(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) noexcept {
    const __m512i zero = _mm512_setzero_si512();

    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + static_cast<size_t>(i) * 82;
        prefetch_ahead(blk + kPrefetchAhead);

        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = zero;
        for (int j = 0; j < 4; ++j) {
            const uint8_t* qs = blk + 2 + 8 * j;
            const uint32_t h0 = blk[66 + 2 * j];
            const uint32_t h1 = blk[67 + 2 * j];
            const __m512i g = _mm512_set_epi64(
                static_cast<long long>(iq2s_grid[qs[7] | ((h1 << 2) & 0x300u)]),
                static_cast<long long>(iq2s_grid[qs[6] | ((h1 << 4) & 0x300u)]),
                static_cast<long long>(iq2s_grid[qs[5] | ((h1 << 6) & 0x300u)]),
                static_cast<long long>(iq2s_grid[qs[4] | ((h1 << 8) & 0x300u)]),
                static_cast<long long>(iq2s_grid[qs[3] | ((h0 << 2) & 0x300u)]),
                static_cast<long long>(iq2s_grid[qs[2] | ((h0 << 4) & 0x300u)]),
                static_cast<long long>(iq2s_grid[qs[1] | ((h0 << 6) & 0x300u)]),
                static_cast<long long>(iq2s_grid[qs[0] | ((h0 << 8) & 0x300u)]));
            const __mmask64 sg = static_cast<__mmask64>(u64_le(blk + 34 + 8 * j));
            const __m512i sc = sc16x4(blk[74 + 2 * j], blk[75 + 2 * j]);
            const int off = 64 * j;
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512(static_cast<const void*>(y[t][i].qs + off));
                const __m512i ys = _mm512_mask_sub_epi8(yv, sg, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        const float dx = h2f(u16_le(blk));
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sum512_to_256(acci[t])),
                                      accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = 0.125f * hsum8(accf[t]);
}

// ---- Q3_K (11, 110 B): 512-bit ZMM decode + VPDPWSSD ----
template <int NT>
STRATA_IQ8_NOINLINE void row_dot_q3k(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) noexcept {
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m512i m4 = _mm512_set1_epi8(4);
    const __m128i m32 = _mm_set1_epi8(32);
    const __m128i* sc_shuf = reinterpret_cast<const __m128i*>(kScaleShuffle16);

    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const block_q3_K* blk = reinterpret_cast<const block_q3_K*>(row) + i;
        prefetch_ahead(reinterpret_cast<const uint8_t*>(blk) + kPrefetchAhead);
        const float dw = h2f(blk->d);

        uint32_t aux[3];
        std::memcpy(aux, blk->scales, 12);
        __m128i scales128 = _mm_set_epi32(
            static_cast<int>(((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
            static_cast<int>(((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
            static_cast<int>((aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4)),
            static_cast<int>((aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4)));
        scales128 = _mm_sub_epi8(scales128, m32);
        const __m512i hbits512 = _mm512_broadcast_i64x4(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk->hmask)));

        __m512i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = zero;
        for (int p = 0; p < 4; ++p) {
            const int j = p >> 1;
            const int pair = p & 1;
            const __m256i q3bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk->qs + 32 * j));
            const __m256i q3_lo = (pair == 0) ? q3bits : _mm256_srli_epi16(q3bits, 4);
            const __m256i q3_hi = (pair == 0) ? _mm256_srli_epi16(q3bits, 2) : _mm256_srli_epi16(q3bits, 6);
            const __m512i q3l = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(q3_lo), q3_hi, 1), m3);
            const __m512i hm = _mm512_load_si512(static_cast<const void*>(kHbitMaskZmm + 64 * p));
            const __m512i q3h = _mm512_maskz_mov_epi8(_mm512_testn_epi8_mask(hbits512, hm), m4);

            const __m256i sc256 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_shuffle_epi8(scales128, _mm_load_si128(sc_shuf + 2 * p))),
                _mm_shuffle_epi8(scales128, _mm_load_si128(sc_shuf + 2 * p + 1)), 1);
            const __m512i sc = _mm512_cvtepi8_epi16(sc256);

            const int off = 64 * p;
            for (int t = 0; t < NT; ++t) {
                const __m512i q8 = _mm512_loadu_si512(static_cast<const void*>(y[t][i].qs + off));
                const __m512i p16 = _mm512_sub_epi16(_mm512_maddubs_epi16(q3l, q8), _mm512_maddubs_epi16(q3h, q8));
                sumi[t] = _mm512_dpwssd_epi32(sumi[t], p16, sc);
            }
        }
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(y[t][i].d * dw), _mm256_cvtepi32_ps(sum512_to_256(sumi[t])),
                                      accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

// ---- Q4_K (12, 144 B): 512-bit ZMM decode + VPDPWSSD ----
template <int NT>
STRATA_IQ8_NOINLINE void row_dot_q4k(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) noexcept {
    constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    constexpr uint32_t kmask3 = 0x03030303u;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i m4 = _mm512_set1_epi8(0x0F);

    __m256 accf[NT];
    __m128 accm[NT];
    for (int t = 0; t < NT; ++t) {
        accf[t] = _mm256_setzero_ps();
        accm[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nblocks; ++i) {
        const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(row) + i;
        prefetch_ahead(reinterpret_cast<const uint8_t*>(blk) + kPrefetchAhead);
        const float dx = h2f(blk->d);
        const float dminx = h2f(blk->dmin);

        uint32_t utmp[4];
        std::memcpy(utmp, blk->scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            static_cast<int>(utmp[3]), static_cast<int>(utmp[2]), static_cast<int>(utmp[1]), static_cast<int>(utmp[0])));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m512i scales512 = _mm512_broadcast_i32x4(_mm256_castsi256_si128(mins_and_scales));
        for (int t = 0; t < NT; ++t) {
            const float dmin = -y[t][i].d * dminx;
            const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].bsums));
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            accm[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins, q8s)), accm[t]);
        }

        __m512i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = zero;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (int j = 0; j < 4; ++j) {
            const __m512i shuf = _mm512_load_si512(static_cast<const void*>(kScaleShuffleK4Zmm + 64 * j));
            const __m512i scale_lh = _mm512_shuffle_epi8(scales512, shuf);
            const __m256i q4bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk->qs + 32 * j));
            const __m512i q4_lh = _mm512_and_si512(
                _mm512_inserti64x4(_mm512_castsi256_si512(q4bits), _mm256_srli_epi16(q4bits, 4), 1), m4);
            const int off = 64 * j;
            for (int t = 0; t < NT; ++t) {
                const __m512i q8_lh = _mm512_loadu_si512(static_cast<const void*>(y[t][i].qs + off));
                sumi[t] = _mm512_dpwssd_epi32(sumi[t], _mm512_maddubs_epi16(q4_lh, q8_lh), scale_lh);
            }
        }
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(y[t][i].d * dx), _mm256_cvtepi32_ps(sum512_to_256(sumi[t])),
                                      accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = _mm_add_ps(accm[t], _mm_movehl_ps(accm[t], accm[t]));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum8(accf[t]) + _mm_cvtss_f32(m);
    }
}

// ---- Q5_K (13, 176 B): 512-bit ZMM decode + VPDPWSSD ----
template <int NT>
STRATA_IQ8_NOINLINE void row_dot_q5k(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) noexcept {
    constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    constexpr uint32_t kmask3 = 0x03030303u;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i m16 = _mm512_set1_epi8(0x10);

    __m256 accf[NT];
    __m128 accm[NT];
    for (int t = 0; t < NT; ++t) {
        accf[t] = _mm256_setzero_ps();
        accm[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nblocks; ++i) {
        const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(row) + i;
        prefetch_ahead(reinterpret_cast<const uint8_t*>(blk) + kPrefetchAhead);
        _mm_prefetch(reinterpret_cast<const char*>(blk) + kPrefetchAhead + 128, _MM_HINT_T0);
        const float dx = h2f(blk->d);
        const float dminx = h2f(blk->dmin);

        uint32_t utmp[4];
        std::memcpy(utmp, blk->scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            static_cast<int>(utmp[3]), static_cast<int>(utmp[2]), static_cast<int>(utmp[1]), static_cast<int>(utmp[0])));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m512i scales512 = _mm512_broadcast_i32x4(_mm256_castsi256_si128(mins_and_scales));
        for (int t = 0; t < NT; ++t) {
            const float dmin = -y[t][i].d * dminx;
            const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].bsums));
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            accm[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins, q8s)), accm[t]);
        }

        const __m512i hbits512 = _mm512_broadcast_i64x4(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk->qh)));
        __m512i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = zero;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (int j = 0; j < 4; ++j) {
            const __m512i shuf = _mm512_load_si512(static_cast<const void*>(kScaleShuffleK4Zmm + 64 * j));
            const __m512i scale_lh = _mm512_shuffle_epi8(scales512, shuf);
            const __m256i q5bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk->qs + 32 * j));
            const __m512i q5_lo = _mm512_and_si512(
                _mm512_inserti64x4(_mm512_castsi256_si512(q5bits), _mm256_srli_epi16(q5bits, 4), 1), m4);
            const __m512i hm = _mm512_load_si512(static_cast<const void*>(kHbitMaskZmm + 64 * j));
            const __mmask64 hb = _mm512_test_epi8_mask(hbits512, hm);
            const __m512i q5_lh = _mm512_mask_add_epi8(q5_lo, hb, q5_lo, m16);
            const int off = 64 * j;
            for (int t = 0; t < NT; ++t) {
                const __m512i q8_lh = _mm512_loadu_si512(static_cast<const void*>(y[t][i].qs + off));
                sumi[t] = _mm512_dpwssd_epi32(sumi[t], _mm512_maddubs_epi16(q5_lh, q8_lh), scale_lh);
            }
        }
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(y[t][i].d * dx), _mm256_cvtepi32_ps(sum512_to_256(sumi[t])),
                                      accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = _mm_add_ps(accm[t], _mm_movehl_ps(accm[t], accm[t]));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum8(accf[t]) + _mm_cvtss_f32(m);
    }
}

// ---- Q6_K (14, 210 B): 512-bit ZMM decode + VPDPWSSD ----
template <int NT>
STRATA_IQ8_NOINLINE void row_dot_q6k(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i m15 = _mm512_set1_epi8(15);
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m12 = _mm256_set1_epi8(12);
    const __m256i m48 = _mm256_set1_epi8(48);
    const __m256i m192 = _mm256_set1_epi8(static_cast<char>(0xC0));
    const __m128i* sc_shuf = reinterpret_cast<const __m128i*>(kScaleShuffle16);

    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const block_q6_K* blk = reinterpret_cast<const block_q6_K*>(row) + i;
        prefetch_ahead(reinterpret_cast<const uint8_t*>(blk) + kPrefetchAhead);
        _mm_prefetch(reinterpret_cast<const char*>(blk) + kPrefetchAhead + 128, _MM_HINT_T0);
        const float dx = h2f(blk->d);
        const __m128i sc8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk->scales));
        const __m256i all_scales = _mm256_cvtepi8_epi16(sc8);

        __m512i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = zero;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (int j = 0; j < 2; ++j) {
            const __m512i q4bits12 = _mm512_loadu_si512(static_cast<const void*>(blk->ql + 64 * j));
            const __m256i q4bitsH = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk->qh + 32 * j));
            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m12), 2);
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, m48);
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, m192), 2);

            const __m512i q4_01 = _mm512_or_si512(
                _mm512_and_si512(q4bits12, m15), _mm512_inserti64x4(_mm512_castsi256_si512(q4h_0), q4h_1, 1));
            const __m512i q4_23 = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi16(q4bits12, 4), m15),
                _mm512_inserti64x4(_mm512_castsi256_si512(q4h_2), q4h_3, 1));

            const int is = 4 * j;
            const __m256i sc_01_256 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_shuffle_epi8(sc8, _mm_load_si128(sc_shuf + is + 0))),
                _mm_shuffle_epi8(sc8, _mm_load_si128(sc_shuf + is + 1)), 1);
            const __m256i sc_23_256 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_shuffle_epi8(sc8, _mm_load_si128(sc_shuf + is + 2))),
                _mm_shuffle_epi8(sc8, _mm_load_si128(sc_shuf + is + 3)), 1);
            const __m512i sc_01 = _mm512_cvtepi8_epi16(sc_01_256);
            const __m512i sc_23 = _mm512_cvtepi8_epi16(sc_23_256);

            const int off = 128 * j;
            for (int t = 0; t < NT; ++t) {
                const __m512i q8_01 = _mm512_loadu_si512(static_cast<const void*>(y[t][i].qs + off));
                sumi[t] = _mm512_dpwssd_epi32(sumi[t], _mm512_maddubs_epi16(q4_01, q8_01), sc_01);
                const __m512i q8_23 = _mm512_loadu_si512(static_cast<const void*>(y[t][i].qs + off + 64));
                sumi[t] = _mm512_dpwssd_epi32(sumi[t], _mm512_maddubs_epi16(q4_23, q8_23), sc_23);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const __m256i bsums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].bsums));
            const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(all_scales, bsums), 5);
            const __m256i sumi256 = _mm256_sub_epi32(sum512_to_256(sumi[t]), q8sclsub);
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(y[t][i].d * dx), _mm256_cvtepi32_ps(sumi256), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
}

template <int TY, int NT>
inline void row_dot_nt(const uint8_t* row, int nblocks, const void* const* act_rows, float* res) noexcept {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = static_cast<const block_q8_K*>(act_rows[t]);
    if constexpr (TY == 11)      row_dot_q3k<NT>(row, nblocks, y, res);
    else if constexpr (TY == 12) row_dot_q4k<NT>(row, nblocks, y, res);
    else if constexpr (TY == 13) row_dot_q5k<NT>(row, nblocks, y, res);
    else if constexpr (TY == 14) row_dot_q6k<NT>(row, nblocks, y, res);
    else if constexpr (TY == 16) row_dot_iq2xxs<NT>(row, nblocks, y, res);
    else if constexpr (TY == 17) row_dot_iq2xs<NT>(row, nblocks, y, res);
    else if constexpr (TY == 18) row_dot_iq3xxs<NT>(row, nblocks, y, res, iq3xxs_planes());
    else if constexpr (TY == 21) row_dot_iq3s<NT>(row, nblocks, y, res, iq3s_planes());
    else if constexpr (TY == 22) row_dot_iq2s<NT>(row, nblocks, y, res);
    else if constexpr (TY == 23) row_dot_iq4xs<NT>(row, nblocks, y, res);
}

template <int TY>
STRATA_IQ8_NOINLINE void dot_rows_tiled8(int n, int m, float* out, const uint8_t* w_row,
                                         const void* const* act_rows) noexcept {
    const int nblocks = n / QK_K;
    for (int t0 = 0; t0 < m;) {
        const int k = (m - t0) < 8 ? (m - t0) : 8;
        switch (k) {
            case 1: row_dot_nt<TY, 1>(w_row, nblocks, act_rows + t0, out + t0); break;
            case 2: row_dot_nt<TY, 2>(w_row, nblocks, act_rows + t0, out + t0); break;
            case 3: row_dot_nt<TY, 3>(w_row, nblocks, act_rows + t0, out + t0); break;
            case 4: row_dot_nt<TY, 4>(w_row, nblocks, act_rows + t0, out + t0); break;
            case 5: row_dot_nt<TY, 5>(w_row, nblocks, act_rows + t0, out + t0); break;
            case 6: row_dot_nt<TY, 6>(w_row, nblocks, act_rows + t0, out + t0); break;
            case 7: row_dot_nt<TY, 7>(w_row, nblocks, act_rows + t0, out + t0); break;
            default: row_dot_nt<TY, 8>(w_row, nblocks, act_rows + t0, out + t0); break;
        }
        t0 += k;
    }
}

}  // namespace

void cpu_iq8_dot_rows_avx512vnni(int type, int n, int m, float* out, const uint8_t* w_row,
                                 const void* const* act_rows) noexcept {
    if (m <= 0 || n <= 0) return;
    switch (type) {
        case 11: dot_rows_tiled8<11>(n, m, out, w_row, act_rows); break;
        case 12: dot_rows_tiled8<12>(n, m, out, w_row, act_rows); break;
        case 13: dot_rows_tiled8<13>(n, m, out, w_row, act_rows); break;
        case 14: dot_rows_tiled8<14>(n, m, out, w_row, act_rows); break;
        case 16: dot_rows_tiled8<16>(n, m, out, w_row, act_rows); break;
        case 17: dot_rows_tiled8<17>(n, m, out, w_row, act_rows); break;
        case 18: dot_rows_tiled8<18>(n, m, out, w_row, act_rows); break;
        case 21: dot_rows_tiled8<21>(n, m, out, w_row, act_rows); break;
        case 22: dot_rows_tiled8<22>(n, m, out, w_row, act_rows); break;
        case 23: dot_rows_tiled8<23>(n, m, out, w_row, act_rows); break;
        default: break;
    }
}

void cpu_iq8_dot_nr_rows_avx512vnni(int type, int n, int nr, int m, float* out, int out_stride,
                                    const uint8_t* w_base, std::size_t row_bytes,
                                    const void* const* act_rows) noexcept {
    if (m <= 0 || n <= 0 || nr <= 0 || out_stride < m || (n % QK_K) != 0 || !out || !w_base || !act_rows) return;
    const int nblocks = n / QK_K;
    if (type == 21) {
        dispatch_nr_rows_iq3<21>(nblocks, nr, m, out, out_stride, w_base, row_bytes, act_rows,
                                 reinterpret_cast<const uint8_t*>(iq3s_planes().t));
    } else if (type == 18) {
        dispatch_nr_rows_iq3<18>(nblocks, nr, m, out, out_stride, w_base, row_bytes, act_rows,
                                 reinterpret_cast<const uint8_t*>(iq3xxs_planes().t));
    }
}

}  // namespace strata::poly::detail
