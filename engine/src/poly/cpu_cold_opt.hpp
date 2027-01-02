// src/poly/cpu_cold_opt.hpp - CPU cold-expert optimizations:
//   1. Defrag-safe Linux THP policy parser (/sys/kernel/mm/transparent_hugepage/defrag)
//   2. Runtime-dispatched AVX-512 / AVX2 FP64-accurate vectorized clamped SwiGLU activation
//   3. Windows uniform-SMT default thread cap helper (keeps strata/poly/cpu_topology.hpp 0-byte diff)
#pragma once

#include "strata/poly/cpu_topology.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string_view>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::poly {

/// Windows default worker thread recommendation: preserves hybrid P/E and quota rules from
/// recommend_poly_threads(), while capping uniform-SMT CPUs (!is_hybrid && physical_cores > 1 &&
/// total_logical > physical_cores) at physical_cores to avoid hyperthread sibling contention on
/// cold-expert kernels. Requiring physical_cores > 1 preserves the 70% rule if the Win32 topology
/// API falls back to a synthetic single-core {physical_cores=1, total_logical=hw} summary.
inline int recommend_poly_win_default_threads(const CpuTopologySummary& topo,
                                              bool quota_set = false,
                                              int quota_cpus = 0) noexcept {
    const int base = recommend_poly_threads(topo, quota_set, quota_cpus);
    if (quota_set && quota_cpus > 0) return base;
    if (!topo.is_hybrid && topo.physical_cores > 1 && topo.total_logical > topo.physical_cores) {
        return std::min(base, topo.physical_cores);
    }
    return base;
}

/// Parse Linux `/sys/kernel/mm/transparent_hugepage/defrag` contents (e.g.
/// "always defer defer+madvise [madvise] never"). Returns true ONLY when the
/// active bracketed policy is "never" or "defer", so MADV_HUGEPAGE will never
/// stall page faults in synchronous memory compaction.
inline bool linux_thp_defrag_policy_safe(std::string_view defrag_text) noexcept {
    const size_t lb = defrag_text.find('[');
    if (lb == std::string_view::npos) return false;
    const size_t rb = defrag_text.find(']', lb + 1);
    if (rb == std::string_view::npos || rb <= lb + 1) return false;
    const std::string_view active = defrag_text.substr(lb + 1, rb - lb - 1);
    return active == "never" || active == "defer";
}

/// True when 2 MiB host allocations on Linux may safely request MADV_HUGEPAGE
/// without synchronous compaction stalls (reads sysfs defrag policy once).
inline bool linux_host_thp_allowed() noexcept {
#if defined(__linux__)
    static const bool allowed = []() noexcept -> bool {
        std::FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/defrag", "r");
        if (!f) return false;
        char buf[128] = {};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        if (n == 0) return false;
        return linux_thp_defrag_policy_safe(std::string_view(buf, n));
    }();
    return allowed;
#else
    return false;
#endif
}

/// Compile-time flag: true when runtime-dispatched x86-64 AVX2/AVX-512 SwiGLU kernels are compiled in.
#if ((defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)) || (defined(_MSC_VER) && defined(_M_X64))
inline constexpr bool kCpuFastSwigluSimd = true;
#else
inline constexpr bool kCpuFastSwigluSimd = false;
#endif

#if defined(_MSC_VER)
#define STRATA_COLD_RESTRICT __restrict
#else
#define STRATA_COLD_RESTRICT __restrict__
#endif

inline void cpu_swiglu_clamped_scalar(int span, const float* STRATA_COLD_RESTRICT gs,
                                      const float* STRATA_COLD_RESTRICT us, float gate_scale, float up_scale,
                                      float limit, float* STRATA_COLD_RESTRICT dst) noexcept {
    for (int q = 0; q < span; ++q) {
        const float g = std::min(gs[q] * gate_scale, limit);
        const float uv = std::clamp(us[q] * up_scale, -limit, limit);
        dst[q] = g / (1.0f + std::exp(-g)) * uv;
    }
}

namespace detail {

#if ((defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)) || (defined(_MSC_VER) && defined(_M_X64))

#if defined(_MSC_VER) && !defined(__clang__)
#define STRATA_SWIGLU_AVX2_EXP __forceinline
#define STRATA_SWIGLU_AVX2_FN __declspec(noinline) inline
#define STRATA_SWIGLU_AVX512_EXP __forceinline
#define STRATA_SWIGLU_AVX512_FN __declspec(noinline) inline
#else
#define STRATA_SWIGLU_AVX2_EXP __attribute__((target("avx2,fma"))) inline
#define STRATA_SWIGLU_AVX2_FN __attribute__((target("avx2,fma"))) inline
#define STRATA_SWIGLU_AVX512_EXP __attribute__((target("avx512f,avx2,fma"))) inline
#define STRATA_SWIGLU_AVX512_FN __attribute__((target("avx512f,avx2,fma"))) inline
#endif

// FP64 vector exp(x) clamped to [-104.0, 104.0] (|k| <= 150 << 1022): degree-12 Taylor polynomial on
// r in [-ln2/2, ln2/2] gives < 4e-16 max rel error (0 bitwise diffs vs (float)exp(-(double)g)). Narrowing
// to float naturally overflows exp(>= 88.723) to +inf (giving (-inf)/(+inf) = NaN and finite (-100)/(+inf) = -0.0f)
// and underflows exp(<= -104) to +0.0f, preserving exact IEEE-754 special/boundary parity and NaN propagation.
STRATA_SWIGLU_AVX2_EXP __m256d fast_exp_pd_avx2(__m256d x) noexcept {
    const __m256d c_lo = _mm256_set1_pd(-104.0);
    const __m256d c_hi = _mm256_set1_pd(104.0);
    x = _mm256_max_pd(c_lo, _mm256_min_pd(c_hi, x));
    const __m256d log2e = _mm256_set1_pd(1.44269504088896340736);
    const __m256d ln2_hi = _mm256_set1_pd(0.69314718055994530942);
    const __m256d ln2_lo = _mm256_set1_pd(2.3190468138462995584e-17);
    const __m256d k = _mm256_round_pd(_mm256_mul_pd(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256d r = _mm256_fnmadd_pd(k, ln2_lo, _mm256_fnmadd_pd(k, ln2_hi, x));
    const __m256d one = _mm256_set1_pd(1.0);
    __m256d p = _mm256_set1_pd(1.0 / 479001600.0);
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 39916800.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 3628800.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 362880.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 40320.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 5040.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 720.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 120.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 24.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 6.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.5));
    p = _mm256_fmadd_pd(p, r, one);
    p = _mm256_fmadd_pd(p, r, one);
    const __m128i ki32 = _mm256_cvtpd_epi32(k);
    const __m256i ki64 = _mm256_cvtepi32_epi64(ki32);
    const __m256i pow2i = _mm256_slli_epi64(_mm256_add_epi64(ki64, _mm256_set1_epi64x(1023)), 52);
    return _mm256_mul_pd(p, _mm256_castsi256_pd(pow2i));
}

STRATA_SWIGLU_AVX2_FN void cpu_swiglu_clamped_avx2(int span, const float* STRATA_COLD_RESTRICT gs,
                                                   const float* STRATA_COLD_RESTRICT us, float gate_scale,
                                                   float up_scale, float limit,
                                                   float* STRATA_COLD_RESTRICT dst) noexcept {
    // Use strictly 256-bit VEX AVX2 ops (zero legacy 128-bit SSE ops) + explicit _mm256_zeroupper()
    // on exit so MSVC builds without /arch:AVX2 never suffer AVX-SSE transition stalls.
    const __m256 vgs = _mm256_set1_ps(gate_scale);
    const __m256 vus = _mm256_set1_ps(up_scale);
    const __m256 vlim = _mm256_set1_ps(limit);
    const __m256 vnlim = _mm256_set1_ps(-limit);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256d vzero_d = _mm256_setzero_pd();
    int q = 0;
    for (; q + 8 <= span; q += 8) {
        // Input in operand 2 preserves NaN propagation matching scalar std::min / std::clamp.
        const __m256 g = _mm256_min_ps(vlim, _mm256_mul_ps(_mm256_loadu_ps(gs + q), vgs));
        const __m256 uv = _mm256_max_ps(vnlim, _mm256_min_ps(vlim, _mm256_mul_ps(_mm256_loadu_ps(us + q), vus)));
        const __m256d gd_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(g));
        const __m256d gd_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(g, 1));
        const __m128 emg_lo = _mm256_cvtpd_ps(fast_exp_pd_avx2(_mm256_sub_pd(vzero_d, gd_lo)));
        const __m128 emg_hi = _mm256_cvtpd_ps(fast_exp_pd_avx2(_mm256_sub_pd(vzero_d, gd_hi)));
        const __m256 emg = _mm256_insertf128_ps(_mm256_castps128_ps256(emg_lo), emg_hi, 1);
        const __m256 res = _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(vone, emg)), uv);
        _mm256_storeu_ps(dst + q, res);
    }
    _mm256_zeroupper();
    if (q < span) {
        cpu_swiglu_clamped_scalar(span - q, gs + q, us + q, gate_scale, up_scale, limit, dst + q);
    }
}

STRATA_SWIGLU_AVX512_EXP __m512d fast_exp_pd_avx512(__m512d x) noexcept {
    const __m512d c_lo = _mm512_set1_pd(-104.0);
    const __m512d c_hi = _mm512_set1_pd(104.0);
    x = _mm512_max_pd(c_lo, _mm512_min_pd(c_hi, x));
    const __m512d log2e = _mm512_set1_pd(1.44269504088896340736);
    const __m512d ln2_hi = _mm512_set1_pd(0.69314718055994530942);
    const __m512d ln2_lo = _mm512_set1_pd(2.3190468138462995584e-17);
    const __m512d k = _mm512_roundscale_pd(_mm512_mul_pd(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512d r = _mm512_fnmadd_pd(k, ln2_lo, _mm512_fnmadd_pd(k, ln2_hi, x));
    const __m512d one = _mm512_set1_pd(1.0);
    __m512d p = _mm512_set1_pd(1.0 / 479001600.0);
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 39916800.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 3628800.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 362880.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 40320.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 5040.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 720.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 120.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 24.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 6.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(0.5));
    p = _mm512_fmadd_pd(p, r, one);
    p = _mm512_fmadd_pd(p, r, one);
    const __m256i ki32 = _mm512_cvtpd_epi32(k);
    const __m512i ki64 = _mm512_cvtepi32_epi64(ki32);
    const __m512i pow2i = _mm512_slli_epi64(_mm512_add_epi64(ki64, _mm512_set1_epi64(1023)), 52);
    return _mm512_mul_pd(p, _mm512_castsi512_pd(pow2i));
}

STRATA_SWIGLU_AVX512_FN void cpu_swiglu_clamped_avx512(int span, const float* STRATA_COLD_RESTRICT gs,
                                                       const float* STRATA_COLD_RESTRICT us, float gate_scale,
                                                       float up_scale, float limit,
                                                       float* STRATA_COLD_RESTRICT dst) noexcept {
    const __m256 vgs = _mm256_set1_ps(gate_scale);
    const __m256 vus = _mm256_set1_ps(up_scale);
    const __m256 vlim = _mm256_set1_ps(limit);
    const __m256 vnlim = _mm256_set1_ps(-limit);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m512d vzero_d = _mm512_setzero_pd();
    int q = 0;
    for (; q + 8 <= span; q += 8) {
        const __m256 g = _mm256_min_ps(vlim, _mm256_mul_ps(_mm256_loadu_ps(gs + q), vgs));
        const __m256 uv = _mm256_max_ps(vnlim, _mm256_min_ps(vlim, _mm256_mul_ps(_mm256_loadu_ps(us + q), vus)));
        const __m512d gd = _mm512_cvtps_pd(g);
        const __m256 emg = _mm512_cvtpd_ps(fast_exp_pd_avx512(_mm512_sub_pd(vzero_d, gd)));
        const __m256 res = _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(vone, emg)), uv);
        _mm256_storeu_ps(dst + q, res);
    }
    _mm256_zeroupper();
    if (q < span) {
        cpu_swiglu_clamped_scalar(span - q, gs + q, us + q, gate_scale, up_scale, limit, dst + q);
    }
}

#undef STRATA_SWIGLU_AVX2_EXP
#undef STRATA_SWIGLU_AVX2_FN
#undef STRATA_SWIGLU_AVX512_EXP
#undef STRATA_SWIGLU_AVX512_FN

#endif

}  // namespace detail

/// Runtime-dispatched FP64-accurate clamped SwiGLU matching correctly-rounded (float)std::exp(-(double)g) to 0 ULP.
/// Pass `use_avx512` (requires AVX-512F + AVX2 + FMA) and `use_avx2` (requires AVX2 + FMA) from caller's ISA detection.
inline void cpu_swiglu_clamped_vec(int span, const float* STRATA_COLD_RESTRICT gs,
                                   const float* STRATA_COLD_RESTRICT us, float gate_scale, float up_scale,
                                   float limit, float* STRATA_COLD_RESTRICT dst, bool use_avx512,
                                   bool use_avx2) noexcept {
#if ((defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)) || (defined(_MSC_VER) && defined(_M_X64))
    if (use_avx512 && use_avx2 && span >= 8) {
        detail::cpu_swiglu_clamped_avx512(span, gs, us, gate_scale, up_scale, limit, dst);
        return;
    }
    if (use_avx2 && span >= 8) {
        detail::cpu_swiglu_clamped_avx2(span, gs, us, gate_scale, up_scale, limit, dst);
        return;
    }
#else
    (void) use_avx512;
    (void) use_avx2;
#endif
    cpu_swiglu_clamped_scalar(span, gs, us, gate_scale, up_scale, limit, dst);
}

#undef STRATA_COLD_RESTRICT

}  // namespace strata::poly
