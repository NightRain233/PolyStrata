// src/poly/cpu_iq_avx2_8row.hpp - Poly-owned 8-token AVX2 / AVX-VNNI / AVX-512 VNNI+VBMI IQ/K-quant CPU expert dot kernels.
//
// Each 256-value weight block is decoded ONCE and applied across up to 8 tokens simultaneously, eliminating duplicate
// block decode on multi-token tiles.  Zero startup static constructors in the SIMD translation units so non-AVX2 /
// non-AVX-512 CPUs never SIGILL.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// True unless STRATA_POLY_CPU_IQ8=0 (default ON), or forced via cpu_iq8_override().
bool cpu_iq8_enabled() noexcept;

/// Test / benchmark override: -1 = read STRATA_POLY_CPU_IQ8 (default ON), 0 = force OFF, 1 = force ON.
void cpu_iq8_override(int mode) noexcept;

/// True when STRATA_POLY_CPU_IQ8_NR is explicitly enabled (default OFF; accepts "1", "true", "on", "yes",
/// ASCII case-insensitive), or forced via cpu_iq8_nr_override().
bool cpu_iq8_nr_enabled() noexcept;

/// Test / benchmark override: -1 = read STRATA_POLY_CPU_IQ8_NR (default OFF), 0 = force OFF, 1 = force ON.
void cpu_iq8_nr_override(int mode) noexcept;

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

/// Computes out[q * out_stride + k] = dot(w_base + q * row_bytes, act_rows[k]) for 0 <= q < nr, 0 <= k < m.
/// No-op if nr <= 0, m <= 0, n <= 0, (n % 256) != 0, out_stride < m, or any pointer is null.
/// Routes to the opt-in AVX-512 VNNI+VBMI nr-row L1-packed kernel only when cpu_iq8_enabled() && cpu_iq8_nr_enabled()
/// && (type == 21 || type == 18) && cpu_iq8_has_avx512vnni(); otherwise falls back row-by-row to cpu_iq8_dot_rows
/// (caller must verify cpu_iq8_supported(type) and apply cpu_iq8_min_m policy).
/// Unused columns [m, out_stride) in each row are left untouched.
void cpu_iq8_dot_nr_rows(int type, int n, int nr, int m, float* out, int out_stride, const uint8_t* w_base,
                         std::size_t row_bytes, const void* const* act_rows) noexcept;

#ifdef STRATA_POLY_HAVE_CPU_IQ8
namespace detail {
void cpu_iq8_dot_rows_avx2(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept;
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
void cpu_iq8_dot_rows_avxvnni(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept;
#endif
#ifdef STRATA_POLY_HAVE_CPU_IQ8_AVX512VNNI
void cpu_iq8_dot_rows_avx512vnni(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept;
void cpu_iq8_dot_nr_rows_avx512vnni(int type, int n, int nr, int m, float* out, int out_stride,
                                    const uint8_t* w_base, std::size_t row_bytes,
                                    const void* const* act_rows) noexcept;
#endif
}  // namespace detail
#endif

}  // namespace strata::poly
