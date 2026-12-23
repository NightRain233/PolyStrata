// src/poly/cpu_iq_avx2_8row.hpp - Poly-owned 8-token AVX2 / AVX-VNNI / AVX-512 VNNI+VBMI IQ/K-quant CPU expert dot kernels.
//
// Each 256-value weight block is decoded ONCE and applied across up to 8 tokens simultaneously, eliminating duplicate
// block decode on multi-token tiles.  Zero startup static constructors in the SIMD translation units so non-AVX2 /
// non-AVX-512 CPUs never SIGILL.
#pragma once

#include <cstdint>

namespace strata::poly {

/// True unless STRATA_POLY_CPU_IQ8=0 (default ON), or forced via cpu_iq8_override().
bool cpu_iq8_enabled() noexcept;

/// Test / benchmark override: -1 = read STRATA_POLY_CPU_IQ8 (default ON), 0 = force OFF, 1 = force ON.
void cpu_iq8_override(int mode) noexcept;

/// True when this build compiled the EVEX AVX-512 VNNI+VBMI 8-row unit AND the host CPU/OS supports AVX-512
/// F + DQ + BW + VL + VBMI + VNNI (cached CPUID + XCR0 probe; respects STRATA_FORCE_ISA / STRATA_FORCE_AVX2).
bool cpu_iq8_has_avx512vnni() noexcept;

/// True when this CPU has AVX2+FMA+F16C (and this build compiled the x86-64 8-row kernels) AND `type` is one of
/// Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23).
bool cpu_iq8_supported(int type) noexcept;

/// Computes out[k] = dot(w_row, act_rows[k]) for k in [0, m) where `act_rows[k]` are Q8_K activation rows of length n
/// (n % 256 == 0).  Tiles by 8 tokens per pass so multi-token batches decode each weight block once.
/// Caller must verify cpu_iq8_supported(type) before calling.
void cpu_iq8_dot_rows(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept;

#ifdef STRATA_POLY_HAVE_CPU_IQ8
namespace detail {
void cpu_iq8_dot_rows_avx2(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept;
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
void cpu_iq8_dot_rows_avxvnni(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept;
#endif
#ifdef STRATA_POLY_HAVE_CPU_IQ8_AVX512VNNI
void cpu_iq8_dot_rows_avx512vnni(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept;
#endif
}  // namespace detail
#endif

}  // namespace strata::poly
