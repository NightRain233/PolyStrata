// src/poly/cpu_iq3_fast_avx512.cpp - Opt-in EVEX AVX-512 VNNI+VBMI fast IQ3_XXS / IQ3_S multi-row kernels.
//
// Compiled with -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512vnni -mavx512vbmi -mavx2 -mfma -mf16c (GCC/Clang)
// or /arch:AVX512 (MSVC; plus /clang:-mavx512vnni /clang:-mavx512vbmi on clang-cl).
//
// ZERO startup static constructors: all global lookup tables are constexpr or lazy function-local static const values
// initialized only after runtime cpu_iq8_has_avx512vnni() succeeds, so non-AVX-512 CPUs never SIGILL.
//
// GFNI (_mm256_gf2p8affine_epi64_epi8) is guarded both at compile time (__GFNI__ or MSVC non-clang) and at runtime
// (CPUID leaf 7 subleaf 0 ECX[8]), falling back cleanly to pure VBMI VPMULTISHIFTQB+VPERMI2B otherwise.

#if !defined(__AVX512F__) || !defined(__AVX512DQ__) || !defined(__AVX512BW__) || !defined(__AVX512VL__)
#error "cpu_iq3_fast_avx512.cpp needs AVX-512 F, DQ, BW and VL"
#endif

#if (!defined(_MSC_VER) || defined(__clang__)) && (!defined(__AVX512VNNI__) || !defined(__AVX512VBMI__))
#error "cpu_iq3_fast_avx512.cpp needs AVX-512 VNNI and VBMI"
#endif

#include "cpu_iq3_fast_avx512.hpp"

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include <immintrin.h>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__GFNI__) || (defined(_MSC_VER) && !defined(__clang__))
#define STRATA_IQ3_HAVE_GFNI_COMPILE 1
#else
#define STRATA_IQ3_HAVE_GFNI_COMPILE 0
#endif

namespace strata::poly::detail {
namespace {

#if defined(_MSC_VER)
#define STRATA_IQ3_NOINLINE __declspec(noinline)
#else
#define STRATA_IQ3_NOINLINE __attribute__((noinline))
#endif

constexpr int kPackMaxBlocks = 8;
constexpr size_t kIq3xxsBlockBytes = 98;
constexpr size_t kIq3sBlockBytes = 110;

bool detect_gfni() noexcept {
#if STRATA_IQ3_HAVE_GFNI_COMPILE
#if defined(_MSC_VER)
    int r[4] = {};
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuidex(r, 7, 0);
    return (r[2] & (1 << 8)) != 0;
#elif defined(__x86_64__) || defined(__i386__)
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    __cpuid_count(0, 0, eax, ebx, ecx, edx);
    if (eax < 7u) return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return (ecx & (1u << 8)) != 0;
#else
    return false;
#endif
#else
    return false;
#endif
}

inline float h2f(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline uint16_t u16_le(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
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

inline __m256i sum512_to_256(__m512i v) noexcept {
    return _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
}

inline __m512i sc32x2(int s0, int s1) noexcept {
    return _mm512_mask_set1_epi16(_mm512_set1_epi16(static_cast<short>(s0)),
                                  static_cast<__mmask32>(0xFFFF0000u), static_cast<short>(s1));
}

// Keep read-only 4-plane LUT base pointer inside the block loop so LICM does not hoist ZMM loads onto the stack.
inline const uint8_t* no_hoist_ptr(const uint8_t* p) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    volatile uintptr_t v = reinterpret_cast<uintptr_t>(p);
    return reinterpret_cast<const uint8_t*>(v);
#else
    __asm__ volatile("" : "+r"(p));
    return p;
#endif
}

struct alignas(64) EvenSignMask8Table {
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

// Unpacks IQ3_XXS nibble indices {1,3,5,7,9,11,13,15} back to {4,12,20,28,36,44,52,62}.
alignas(64) static constexpr uint8_t kXxsLut16[16] = {
    0, 4, 0, 12, 0, 20, 0, 28, 0, 36, 0, 44, 0, 52, 0, 62
};

// 4-plane VBMI table for IQ3_XXS (used at NT=5..8 to avoid 8-ZMM register spill).
struct alignas(64) Iq3xxs4P {
    uint8_t t[4][2][128];
    Iq3xxs4P() noexcept : t{} {
        for (int b = 0; b < 4; ++b) {
            for (int q = 0; q < 2; ++q) {
                for (int i = 0; i < 128; ++i) {
                    t[b][q][i] = static_cast<uint8_t>(iq3xxs_grid[128 * q + i] >> (8 * b));
                }
            }
        }
    }
};

// 2-plane nibble LUT for IQ3_XXS: every grid byte is in {4,12,20,28,36,44,52,62}, so (b >> 2) fits in an odd nibble
// {1,3,5,7,9,11,13,15}. Exhaustively covered by cpu_iq8_test across all 256 grid entries.
struct alignas(64) Iq3xxs2P {
    uint8_t p01[2][128];
    uint8_t p23[2][128];
    Iq3xxs2P() noexcept : p01{}, p23{} {
        for (int q = 0; q < 2; ++q) {
            for (int i = 0; i < 128; ++i) {
                const uint32_t w = iq3xxs_grid[128 * q + i];
                const uint8_t b0 = static_cast<uint8_t>(w >> 0);
                const uint8_t b1 = static_cast<uint8_t>(w >> 8);
                const uint8_t b2 = static_cast<uint8_t>(w >> 16);
                const uint8_t b3 = static_cast<uint8_t>(w >> 24);
                p01[q][i] = static_cast<uint8_t>((b0 >> 2) | ((b1 >> 2) << 4));
                p23[q][i] = static_cast<uint8_t>((b2 >> 2) | ((b3 >> 2) << 4));
            }
        }
    }
};

// 2-plane nibble LUT for IQ3_S: every grid byte is in {1,3,5,7,9,11,13,15}, fitting directly in 4-bit nibbles.
// Exhaustively covered by cpu_iq8_test across all 512 grid entries.
struct alignas(64) Iq3s2P {
    uint8_t p01[4][128];
    uint8_t p23[4][128];
    Iq3s2P() noexcept : p01{}, p23{} {
        for (int q = 0; q < 4; ++q) {
            for (int i = 0; i < 128; ++i) {
                const uint32_t w = iq3s_grid[128 * q + i];
                const uint8_t b0 = static_cast<uint8_t>(w >> 0);
                const uint8_t b1 = static_cast<uint8_t>(w >> 8);
                const uint8_t b2 = static_cast<uint8_t>(w >> 16);
                const uint8_t b3 = static_cast<uint8_t>(w >> 24);
                p01[q][i] = static_cast<uint8_t>(b0 | (b1 << 4));
                p23[q][i] = static_cast<uint8_t>(b2 | (b3 << 4));
            }
        }
    }
};

inline const Iq3xxs4P& g_xxs4p() noexcept {
    static const Iq3xxs4P t{};
    return t;
}

inline const Iq3xxs2P& g_xxs2p() noexcept {
    static const Iq3xxs2P t{};
    return t;
}

inline const Iq3s2P& g_s2p() noexcept {
    static const Iq3s2P t{};
    return t;
}

inline void sign_all4_vpmulti(const uint8_t* gas, __m256i sctrl, __m256i m7f, __m512i slut0, __m512i slut1,
                              uint64_t out_sg[4], uint32_t out_sc[4][2]) noexcept {
    const __m256i gw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gas));
    const __m256i idx256 = _mm256_and_si256(_mm256_multishift_epi64_epi8(sctrl, gw), m7f);
    const __m256i sg256 = _mm512_castsi512_si256(
        _mm512_permutex2var_epi8(slut0, _mm512_castsi256_si512(idx256), slut1));
    std::memcpy(out_sg, &sg256, 32);
    std::memcpy(out_sc, gas, 32);
}

#if STRATA_IQ3_HAVE_GFNI_COMPILE
inline void sign_all4_gfni(const uint8_t* gas, __m256i sctrl, __m256i m7f, __m256i gf_mat,
                           uint64_t out_sg[4], uint32_t out_sc[4][2]) noexcept {
    const __m256i gw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gas));
    const __m256i idx256 = _mm256_and_si256(_mm256_multishift_epi64_epi8(sctrl, gw), m7f);
    const __m256i sg256 = _mm256_gf2p8affine_epi64_epi8(idx256, gf_mat, 0);
    std::memcpy(out_sg, &sg256, 32);
    std::memcpy(out_sc, gas, 32);
}
#endif

// ---- IQ3_XXS fast kernel ----
// PLANE_MODE: 0 = 4-plane VBMI L1 loads (NT=5..8), 1 = 2-plane 8-ZMM register-resident nibble LUT (NT=1..4)
// SIGN_MODE:  1 = VPMULTISHIFTQB+VPERMI2B (VBMI-only), 3 = GFNI gf2p8affine
// PREFETCH:   0 = none, 1 = r+2 cross-row prefetch (strictly NT==1 && nblocks<=2)
// PACKED:     true = L1-aligned stack qs_pack/d_pack (NT>1 && nblocks<=8), false = direct load from y[t][i]
template <int NT, int PLANE_MODE, int SIGN_MODE, int PREFETCH, bool PACKED>
STRATA_IQ3_NOINLINE void iq3xxs_fast_nr(int nblocks, int nr, float* out, int out_stride, const uint8_t* w, size_t rb,
                                        const void* const* act_rows, const uint8_t* p4base,
                                        const Iq3xxs2P* p2) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i order = _mm512_load_si512(static_cast<const void*>(kIq3Order.v));
    const __m256i sctrl = _mm256_set1_epi64x(0x352E2720150E0700ll);
    const __m256i m7f = _mm256_set1_epi8(0x7F);

    __m512i slut0, slut1;
    if constexpr (SIGN_MODE == 1) {
        slut0 = _mm512_load_si512(static_cast<const void*>(kEvenSignMask8.v));
        slut1 = _mm512_load_si512(static_cast<const void*>(kEvenSignMask8.v + 64));
    }
#if STRATA_IQ3_HAVE_GFNI_COMPILE
    __m256i gf_mat;
    if constexpr (SIGN_MODE == 3) {
        gf_mat = _mm256_set1_epi64x(0x010204081020407Fll);
    }
#endif

    __m512i m0f, lut16;
    __m512i p01_lo0, p01_lo1, p01_hi0, p01_hi1;
    __m512i p23_lo0, p23_lo1, p23_hi0, p23_hi1;
    if constexpr (PLANE_MODE == 1) {
        m0f = _mm512_set1_epi8(0x0F);
        lut16 = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kXxsLut16)));
        const auto* t01 = reinterpret_cast<const __m512i*>(p2->p01);
        const auto* t23 = reinterpret_cast<const __m512i*>(p2->p23);
        p01_lo0 = _mm512_load_si512(t01 + 0);
        p01_lo1 = _mm512_load_si512(t01 + 1);
        p01_hi0 = _mm512_load_si512(t01 + 2);
        p01_hi1 = _mm512_load_si512(t01 + 3);
        p23_lo0 = _mm512_load_si512(t23 + 0);
        p23_lo1 = _mm512_load_si512(t23 + 1);
        p23_hi0 = _mm512_load_si512(t23 + 2);
        p23_hi1 = _mm512_load_si512(t23 + 3);
    }

    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = static_cast<const block_q8_K*>(act_rows[t]);

    alignas(64) int8_t qs_pack[PACKED ? kPackMaxBlocks * NT * 256 : 1];
    float d_pack[PACKED ? kPackMaxBlocks * NT : 1];
    if constexpr (PACKED) {
        for (int i = 0; i < nblocks; ++i) {
            for (int t = 0; t < NT; ++t) {
                std::memcpy(qs_pack + (i * NT + t) * 256, y[t][i].qs, 256);
                d_pack[i * NT + t] = y[t][i].d;
            }
        }
    }

    const size_t pf_bytes = static_cast<size_t>(nblocks) * kIq3xxsBlockBytes;
    for (int r = 0; r < nr; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * rb;
        if constexpr (PREFETCH == 1) {
            if (nr - r > 2) {
                const uint8_t* pr = row + 2 * rb;
                for (size_t off = 0; off < pf_bytes; off += 64) {
                    _mm_prefetch(reinterpret_cast<const char*>(pr + off), _MM_HINT_T0);
                }
            }
        }
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nblocks; ++i) {
            const uint8_t* blk = row + static_cast<size_t>(i) * kIq3xxsBlockBytes;
            const __m512i qs = _mm512_permutexvar_epi8(order, _mm512_loadu_si512(static_cast<const void*>(blk + 2)));
            const __mmask64 b7 = _mm512_movepi8_mask(qs);

            __m512i P[4];
            if constexpr (PLANE_MODE == 0) {
                const uint8_t* pb = no_hoist_ptr(p4base);
                for (int b = 0; b < 4; ++b) {
                    const __m512i* pt = reinterpret_cast<const __m512i*>(pb + static_cast<size_t>(b) * 256);
                    const __m512i r0 = _mm512_permutex2var_epi8(_mm512_load_si512(pt + 0), qs, _mm512_load_si512(pt + 1));
                    const __m512i r1 = _mm512_permutex2var_epi8(_mm512_load_si512(pt + 2), qs, _mm512_load_si512(pt + 3));
                    P[b] = _mm512_mask_blend_epi8(b7, r0, r1);
                }
            } else {
                const __m512i q01_lo = _mm512_permutex2var_epi8(p01_lo0, qs, p01_lo1);
                const __m512i q01_hi = _mm512_permutex2var_epi8(p01_hi0, qs, p01_hi1);
                const __m512i q01 = _mm512_mask_blend_epi8(b7, q01_lo, q01_hi);
                const __m512i q23_lo = _mm512_permutex2var_epi8(p23_lo0, qs, p23_lo1);
                const __m512i q23_hi = _mm512_permutex2var_epi8(p23_hi0, qs, p23_hi1);
                const __m512i q23 = _mm512_mask_blend_epi8(b7, q23_lo, q23_hi);
                P[0] = _mm512_shuffle_epi8(lut16, _mm512_and_si512(q01, m0f));
                P[1] = _mm512_shuffle_epi8(lut16, _mm512_and_si512(_mm512_srli_epi16(q01, 4), m0f));
                P[2] = _mm512_shuffle_epi8(lut16, _mm512_and_si512(q23, m0f));
                P[3] = _mm512_shuffle_epi8(lut16, _mm512_and_si512(_mm512_srli_epi16(q23, 4), m0f));
            }
            const __m512i l01 = _mm512_unpacklo_epi8(P[0], P[1]);
            const __m512i h01 = _mm512_unpackhi_epi8(P[0], P[1]);
            const __m512i l23 = _mm512_unpacklo_epi8(P[2], P[3]);
            const __m512i h23 = _mm512_unpackhi_epi8(P[2], P[3]);
            const __m512i g[4] = {
                _mm512_unpacklo_epi16(l01, l23),
                _mm512_unpackhi_epi16(l01, l23),
                _mm512_unpacklo_epi16(h01, h23),
                _mm512_unpackhi_epi16(h01, h23),
            };

            uint64_t sg_arr[4];
            uint32_t sc_arr[4][2];
            if constexpr (SIGN_MODE == 1) {
                sign_all4_vpmulti(blk + 66, sctrl, m7f, slut0, slut1, sg_arr, sc_arr);
            }
#if STRATA_IQ3_HAVE_GFNI_COMPILE
            else if constexpr (SIGN_MODE == 3) {
                sign_all4_gfni(blk + 66, sctrl, m7f, gf_mat, sg_arr, sc_arr);
            }
#endif

            __m512i acci[NT];
            for (int t = 0; t < NT; ++t) acci[t] = zero;
            for (int p = 0; p < 4; ++p) {
                const __mmask64 sg = static_cast<__mmask64>(sg_arr[p]);
                const __m512i sc = sc32x2(2 * static_cast<int>(sc_arr[p][0] >> 28) + 1,
                                          2 * static_cast<int>(sc_arr[p][1] >> 28) + 1);
                const int off = 64 * p;
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = PACKED
                        ? _mm512_load_si512(static_cast<const void*>(qs_pack + (i * NT + t) * 256 + off))
                        : _mm512_loadu_si512(static_cast<const void*>(y[t][i].qs + off));
                    const __m512i ys = _mm512_mask_sub_epi8(yv, sg, zero, yv);
                    acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g[p], ys), sc);
                }
            }
            const float dx = h2f(u16_le(blk));
            for (int t = 0; t < NT; ++t) {
                const float dy = PACKED ? d_pack[i * NT + t] : y[t][i].d;
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * dy),
                                          _mm256_cvtepi32_ps(sum512_to_256(acci[t])), accf[t]);
            }
        }
        float* dst = out + static_cast<size_t>(r) * static_cast<size_t>(out_stride);
        for (int t = 0; t < NT; ++t) dst[t] = 0.25f * hsum8(accf[t]);
    }
}

// ---- IQ3_S 2-plane 16-ZMM register-resident nibble LUT kernel (no prefetch) ----
template <int NT, bool PACKED>
STRATA_IQ3_NOINLINE void iq3s_2p_nr(int nblocks, int nr, float* out, int out_stride, const uint8_t* w, size_t rb,
                                    const void* const* act_rows, const Iq3s2P& p2) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i order = _mm512_load_si512(static_cast<const void*>(kIq3Order.v));
    const __m512i m0f = _mm512_set1_epi8(0x0F);

    __m512i r01[8], r23[8];
    const auto* t01 = reinterpret_cast<const __m512i*>(p2.p01);
    const auto* t23 = reinterpret_cast<const __m512i*>(p2.p23);
    for (int k = 0; k < 8; ++k) {
        r01[k] = _mm512_load_si512(t01 + k);
        r23[k] = _mm512_load_si512(t23 + k);
    }

    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = static_cast<const block_q8_K*>(act_rows[t]);

    alignas(64) int8_t qs_pack[PACKED ? kPackMaxBlocks * NT * 256 : 1];
    float d_pack[PACKED ? kPackMaxBlocks * NT : 1];
    if constexpr (PACKED) {
        for (int i = 0; i < nblocks; ++i) {
            for (int t = 0; t < NT; ++t) {
                std::memcpy(qs_pack + (i * NT + t) * 256, y[t][i].qs, 256);
                d_pack[i * NT + t] = y[t][i].d;
            }
        }
    }

    for (int r = 0; r < nr; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nblocks; ++i) {
            const uint8_t* blk = row + static_cast<size_t>(i) * kIq3sBlockBytes;
            const __m512i qs = _mm512_permutexvar_epi8(order, _mm512_loadu_si512(static_cast<const void*>(blk + 2)));
            const uint64_t qh = u64_le(blk + 66);
            const __mmask64 hi = _mm512_movepi8_mask(
                _mm512_permutexvar_epi8(order, _mm512_movm_epi8(static_cast<__mmask64>(qh))));
            const __mmask64 b7 = _mm512_movepi8_mask(qs);

            const __m512i a0 = _mm512_permutex2var_epi8(r01[0], qs, r01[1]);
            const __m512i a1 = _mm512_permutex2var_epi8(r01[2], qs, r01[3]);
            const __m512i a2 = _mm512_permutex2var_epi8(r01[4], qs, r01[5]);
            const __m512i a3 = _mm512_permutex2var_epi8(r01[6], qs, r01[7]);
            const __m512i q01 = _mm512_mask_blend_epi8(hi, _mm512_mask_blend_epi8(b7, a0, a1),
                                                       _mm512_mask_blend_epi8(b7, a2, a3));
            const __m512i c0 = _mm512_permutex2var_epi8(r23[0], qs, r23[1]);
            const __m512i c1 = _mm512_permutex2var_epi8(r23[2], qs, r23[3]);
            const __m512i c2 = _mm512_permutex2var_epi8(r23[4], qs, r23[5]);
            const __m512i c3 = _mm512_permutex2var_epi8(r23[6], qs, r23[7]);
            const __m512i q23 = _mm512_mask_blend_epi8(hi, _mm512_mask_blend_epi8(b7, c0, c1),
                                                       _mm512_mask_blend_epi8(b7, c2, c3));

            const __m512i P0 = _mm512_and_si512(q01, m0f);
            const __m512i P1 = _mm512_and_si512(_mm512_srli_epi16(q01, 4), m0f);
            const __m512i P2 = _mm512_and_si512(q23, m0f);
            const __m512i P3 = _mm512_and_si512(_mm512_srli_epi16(q23, 4), m0f);
            const __m512i l01 = _mm512_unpacklo_epi8(P0, P1);
            const __m512i h01 = _mm512_unpackhi_epi8(P0, P1);
            const __m512i l23 = _mm512_unpacklo_epi8(P2, P3);
            const __m512i h23 = _mm512_unpackhi_epi8(P2, P3);
            const __m512i g[4] = {
                _mm512_unpacklo_epi16(l01, l23),
                _mm512_unpackhi_epi16(l01, l23),
                _mm512_unpacklo_epi16(h01, h23),
                _mm512_unpackhi_epi16(h01, h23),
            };
            __m512i acci[NT];
            for (int t = 0; t < NT; ++t) acci[t] = zero;
            for (int p = 0; p < 4; ++p) {
                const __mmask64 sg = static_cast<__mmask64>(u64_le(blk + 74 + 8 * p));
                const uint8_t ls = blk[106 + p];
                const __m512i sc = sc32x2(2 * (ls & 15) + 1, 2 * (ls >> 4) + 1);
                const int off = 64 * p;
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = PACKED
                        ? _mm512_load_si512(static_cast<const void*>(qs_pack + (i * NT + t) * 256 + off))
                        : _mm512_loadu_si512(static_cast<const void*>(y[t][i].qs + off));
                    const __m512i ys = _mm512_mask_sub_epi8(yv, sg, zero, yv);
                    acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g[p], ys), sc);
                }
            }
            const float dx = h2f(u16_le(blk));
            for (int t = 0; t < NT; ++t) {
                const float dy = PACKED ? d_pack[i * NT + t] : y[t][i].d;
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * dy),
                                          _mm256_cvtepi32_ps(sum512_to_256(acci[t])), accf[t]);
            }
        }
        float* dst = out + static_cast<size_t>(r) * static_cast<size_t>(out_stride);
        for (int t = 0; t < NT; ++t) dst[t] = hsum8(accf[t]);
    }
}

template <int SIGN_MODE>
void dispatch_iq3xxs_sign(int k, int nblocks, int nr, float* out, int out_stride, const uint8_t* w, size_t rb,
                          const void* const* act_rows) noexcept {
    const bool packed = (k > 1) && (nblocks <= kPackMaxBlocks);
    if (k == 1) {
        const auto& p2 = g_xxs2p();
        if (nblocks <= 2) {
            iq3xxs_fast_nr<1, 1, SIGN_MODE, 1, false>(nblocks, nr, out, out_stride, w, rb, act_rows, nullptr, &p2);
        } else {
            iq3xxs_fast_nr<1, 1, SIGN_MODE, 0, false>(nblocks, nr, out, out_stride, w, rb, act_rows, nullptr, &p2);
        }
        return;
    }
    if (k <= 4) {
        const auto& p2 = g_xxs2p();
        auto call2p = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            if (packed) {
                iq3xxs_fast_nr<NT, 1, SIGN_MODE, 0, true>(nblocks, nr, out, out_stride, w, rb, act_rows, nullptr, &p2);
            } else {
                iq3xxs_fast_nr<NT, 1, SIGN_MODE, 0, false>(nblocks, nr, out, out_stride, w, rb, act_rows, nullptr, &p2);
            }
        };
        switch (k) {
            case 2: call2p(std::integral_constant<int, 2>{}); break;
            case 3: call2p(std::integral_constant<int, 3>{}); break;
            default: call2p(std::integral_constant<int, 4>{}); break;
        }
        return;
    }
    const uint8_t* p4 = reinterpret_cast<const uint8_t*>(g_xxs4p().t);
    auto call4p = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        if (packed) {
            iq3xxs_fast_nr<NT, 0, SIGN_MODE, 0, true>(nblocks, nr, out, out_stride, w, rb, act_rows, p4, nullptr);
        } else {
            iq3xxs_fast_nr<NT, 0, SIGN_MODE, 0, false>(nblocks, nr, out, out_stride, w, rb, act_rows, p4, nullptr);
        }
    };
    switch (k) {
        case 5: call4p(std::integral_constant<int, 5>{}); break;
        case 6: call4p(std::integral_constant<int, 6>{}); break;
        case 7: call4p(std::integral_constant<int, 7>{}); break;
        default: call4p(std::integral_constant<int, 8>{}); break;
    }
}

void dispatch_iq3s(int k, int nblocks, int nr, float* out, int out_stride, const uint8_t* w, size_t rb,
                   const void* const* act_rows) noexcept {
    const auto& p2 = g_s2p();
    if (k == 1) {
        iq3s_2p_nr<1, false>(nblocks, nr, out, out_stride, w, rb, act_rows, p2);
        return;
    }
    const bool packed = nblocks <= kPackMaxBlocks;
    auto call = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        if (packed) {
            iq3s_2p_nr<NT, true>(nblocks, nr, out, out_stride, w, rb, act_rows, p2);
        } else {
            iq3s_2p_nr<NT, false>(nblocks, nr, out, out_stride, w, rb, act_rows, p2);
        }
    };
    switch (k) {
        case 2: call(std::integral_constant<int, 2>{}); break;
        case 3: call(std::integral_constant<int, 3>{}); break;
        case 4: call(std::integral_constant<int, 4>{}); break;
        case 5: call(std::integral_constant<int, 5>{}); break;
        case 6: call(std::integral_constant<int, 6>{}); break;
        case 7: call(std::integral_constant<int, 7>{}); break;
        default: call(std::integral_constant<int, 8>{}); break;
    }
}

}  // namespace

bool cpu_iq3_fast_vbmi_has_gfni() noexcept {
    static const bool ok = detect_gfni();
    return ok;
}

void cpu_iq3_fast_vbmi_rows_mode_impl(int type, int n, int nr, int m, float* out, int out_row_stride,
                                      const uint8_t* w, size_t row_bytes, const void* const* act_rows,
                                      bool allow_gfni) noexcept {
    if (!out || !w || !act_rows || nr <= 0 || m <= 0 || n <= 0 || (n % QK_K) != 0 || out_row_stride < m) return;
    if (type != 18 && type != 21) return;
    for (int t = 0; t < m; ++t) {
        if (!act_rows[t]) return;
    }
    const int nblocks = n / QK_K;
    const size_t blk_bytes = (type == 18) ? kIq3xxsBlockBytes : kIq3sBlockBytes;
    if (nr > 1 && row_bytes != 0 && row_bytes < static_cast<size_t>(nblocks) * blk_bytes) return;
    const bool use_gfni = allow_gfni && cpu_iq3_fast_vbmi_has_gfni();
    for (int t0 = 0; t0 < m;) {
        const int k = (m - t0) < 8 ? (m - t0) : 8;
        if (type == 18) {
#if STRATA_IQ3_HAVE_GFNI_COMPILE
            if (use_gfni) {
                dispatch_iq3xxs_sign<3>(k, nblocks, nr, out + t0, out_row_stride, w, row_bytes, act_rows + t0);
            } else
#endif
            {
                (void) use_gfni;
                dispatch_iq3xxs_sign<1>(k, nblocks, nr, out + t0, out_row_stride, w, row_bytes, act_rows + t0);
            }
        } else {
            dispatch_iq3s(k, nblocks, nr, out + t0, out_row_stride, w, row_bytes, act_rows + t0);
        }
        t0 += k;
    }
}

void cpu_iq3_fast_vbmi_rows_impl(int type, int n, int nr, int m, float* out, int out_row_stride, const uint8_t* w,
                                 size_t row_bytes, const void* const* act_rows) noexcept {
    cpu_iq3_fast_vbmi_rows_mode_impl(type, n, nr, m, out, out_row_stride, w, row_bytes, act_rows,
                                     cpu_iq3_fast_vbmi_has_gfni());
}

}  // namespace strata::poly::detail
