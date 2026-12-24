// src/poly/cpu_nvfp4_avx512.cpp - EVEX AVX-512 VNNI multi-token NVFP4 (type 40) CPU expert dot kernel.
//
// Compiled with -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512vnni -mavx2 -mfma -mf16c (GCC/Clang)
// or /arch:AVX512 (MSVC; plus /clang:-mavx512vnni on clang-cl).
//
// ZERO startup static constructors: kUe4m3 is constexpr so non-AVX-512 CPUs never execute AVX-512 instructions
// before main().
//
// Uses 1-row x M-token EVEX AVX-512 VNNI with a +12 unsigned E2M1 bias LUT and precomputed -12 * sum4(y), so
// VPDPBUSD evaluates exact signed int8 products (including y == -128) in one instruction per token per 64-value block.
// Activation tiles (up to 32 blocks x 4 tokens = 24 KiB) are pre-packed on the stack once per (K-tile, M-slice) and
// reused across all `nr` weight rows with zero ZMM register spills.

#if !defined(__AVX512F__) || !defined(__AVX512DQ__) || !defined(__AVX512BW__) || !defined(__AVX512VL__)
#error "cpu_nvfp4_avx512.cpp needs AVX-512 F, DQ, BW and VL"
#endif

#if (!defined(_MSC_VER) || defined(__clang__)) && !defined(__AVX512VNNI__)
#error "cpu_nvfp4_avx512.cpp needs AVX-512 VNNI"
#endif

#include "cpu_nvfp4_avx512.hpp"

#define GGML_COMMON_DECL_C
#include "strata/quant/strata-quant-common.h"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

namespace strata::poly::detail {
namespace {

#if defined(_MSC_VER)
#define STRATA_NVFP4_NOINLINE __declspec(noinline)
#else
#define STRATA_NVFP4_NOINLINE __attribute__((noinline))
#endif

struct Ue4m3Table {
    float v[256];
    constexpr Ue4m3Table() noexcept : v{} {
        for (int x = 0; x < 256; ++x) {
            v[x] = nvfp4_ue4m3_half_constexpr(static_cast<uint8_t>(x));
        }
    }
};

static constexpr Ue4m3Table kUe4m3{};
static_assert(kUe4m3.v[0x00] == 0.0f && kUe4m3.v[0x7F] == 0.0f && kUe4m3.v[0x38] == 0.5f &&
                  kUe4m3.v[0x40] == 1.0f && kUe4m3.v[0x01] == 1.0f / 1024.0f,
              "kUe4m3 compile-time table mismatch");

constexpr int kTileBlocks = 32;  // 2048 values per K-tile (32 * 4 * 192 B = 24 KiB <= 32 KiB L1D)
constexpr int kPrefetchAhead = 2048;

struct alignas(64) ActBlock {
    __m512i yv;
    __m512i neg12;
    __m512 dy;
};
static_assert(sizeof(ActBlock) == 192, "ActBlock must span 3 cache lines (192 B)");

inline float h2f(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

// Unpack 64 4-bit NVFP4 codes from 32 packed bytes into element order:
// sub-block s (0..3) lives in qs[8*s .. 8*s+7] with elements 0..7 in low nibbles and 8..15 in high nibbles.
inline __m512i codes64(const uint8_t* qs) noexcept {
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i lo = _mm256_and_si256(q, m4);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
    const __m256i ul = _mm256_unpacklo_epi64(lo, hi);
    const __m256i uh = _mm256_unpackhi_epi64(lo, hi);
    const __m256i s01 = _mm256_permute2x128_si256(ul, uh, 0x20);
    const __m256i s23 = _mm256_permute2x128_si256(ul, uh, 0x31);
    return _mm512_inserti64x4(_mm512_castsi256_si512(s01), s23, 1);
}

template <int NT>
STRATA_NVFP4_NOINLINE void nvfp4_rows_nt(int nb, int nr, float* out_slice, int out_row_stride, const uint8_t* w,
                                         size_t row_bytes, const void* const* act_slice) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i twelve = _mm512_set1_epi8(12);
    // Doubled E2M1 codebook {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12} biased by +12 into unsigned [0..24].
    const __m512i bias_lut = _mm512_broadcast_i32x4(
        _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
    const __m512i idx_s = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);

    const block_q8_0* acts[NT];
    for (int t = 0; t < NT; ++t) {
        acts[t] = reinterpret_cast<const block_q8_0*>(act_slice[t]);
    }

    ActBlock pack[kTileBlocks * NT];

    for (int ib0 = 0; ib0 < nb; ib0 += kTileBlocks) {
        const int rem = nb - ib0;
        const int tile_nb = rem < kTileBlocks ? rem : kTileBlocks;

        for (int b = 0; b < tile_nb; ++b) {
            const int ib = ib0 + b;
            ActBlock* dst = pack + b * NT;
            for (int t = 0; t < NT; ++t) {
                const block_q8_0* yb = acts[t] + 2 * ib;
                const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb[0].qs));
                const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb[1].qs));
                const __m512i yv = _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
                const __m512i sum4 = _mm512_dpbusd_epi32(zero, twelve, yv);
                dst[t].yv = yv;
                dst[t].neg12 = _mm512_sub_epi32(zero, sum4);
                dst[t].dy = _mm512_mask_blend_ps(static_cast<__mmask16>(0xFF00u),
                                                 _mm512_set1_ps(h2f(yb[0].d)),
                                                 _mm512_set1_ps(h2f(yb[1].d)));
            }
        }

        const bool first_tile = (ib0 == 0);
        for (int r = 0; r < nr; ++r) {
            const block_nvfp4* x =
                reinterpret_cast<const block_nvfp4*>(w + static_cast<size_t>(r) * row_bytes) + ib0;
            __m512 acc[NT];
            for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_ps();

            for (int b = 0; b < tile_nb; ++b) {
                _mm_prefetch(reinterpret_cast<const char*>(x + b) + kPrefetchAhead, _MM_HINT_T0);
                const __m512i codes = codes64(x[b].qs);
                const __m512i w0 = _mm512_shuffle_epi8(bias_lut, codes);
                const __m128 s4 = _mm_setr_ps(kUe4m3.v[x[b].d[0]], kUe4m3.v[x[b].d[1]],
                                              kUe4m3.v[x[b].d[2]], kUe4m3.v[x[b].d[3]]);
                const __m512 sw = _mm512_permutexvar_ps(idx_s, _mm512_castps128_ps512(s4));
                const ActBlock* pt = pack + b * NT;
                for (int t = 0; t < NT; ++t) {
                    const __m512i p = _mm512_dpbusd_epi32(pt[t].neg12, w0, pt[t].yv);
                    acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(sw, pt[t].dy), _mm512_cvtepi32_ps(p), acc[t]);
                }
            }

            float* dst = out_slice + static_cast<size_t>(r) * static_cast<size_t>(out_row_stride);
            if (first_tile) {
                for (int t = 0; t < NT; ++t) dst[t] = _mm512_reduce_add_ps(acc[t]);
            } else {
                for (int t = 0; t < NT; ++t) dst[t] += _mm512_reduce_add_ps(acc[t]);
            }
        }
    }
}

}  // namespace

void cpu_nvfp4_avx512_rows_impl(int n, int nr, int m, float* out, int out_row_stride, const uint8_t* w,
                                size_t row_bytes, const void* const* act_rows) noexcept {
    if (n <= 0 || nr <= 0 || m <= 0 || out_row_stride < m || (n % QK_NVFP4) != 0) return;
    const int nb = n / QK_NVFP4;
    // Balanced slices of width <= 4 keep ActBlock pack[] <= 24 KiB (L1D-resident) and prevent ZMM spills.
    const int k = (m + 3) / 4;
    for (int i = 0, t0 = 0; i < k; ++i) {
        const int tw = m / k + (i < m % k ? 1 : 0);
        float* out_slice = out + t0;
        const void* const* act_slice = act_rows + t0;
        switch (tw) {
            case 1: nvfp4_rows_nt<1>(nb, nr, out_slice, out_row_stride, w, row_bytes, act_slice); break;
            case 2: nvfp4_rows_nt<2>(nb, nr, out_slice, out_row_stride, w, row_bytes, act_slice); break;
            case 3: nvfp4_rows_nt<3>(nb, nr, out_slice, out_row_stride, w, row_bytes, act_slice); break;
            default: nvfp4_rows_nt<4>(nb, nr, out_slice, out_row_stride, w, row_bytes, act_slice); break;
        }
        t0 += tw;
    }
}

}  // namespace strata::poly::detail
