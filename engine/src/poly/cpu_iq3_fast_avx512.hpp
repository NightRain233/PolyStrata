// src/poly/cpu_iq3_fast_avx512.hpp - Opt-in EVEX AVX-512 VNNI+VBMI fast IQ3_XXS / IQ3_S CPU expert dot kernels.
//
// Guarded behind STRATA_POLY_CPU_IQ3_FAST_VBMI=1 (default OFF; also gated by STRATA_POLY_CPU_IQ8 so setting
// STRATA_POLY_CPU_IQ8=0 disables all poly IQ fast paths).  Zero startup static constructors in the AVX-512 translation
// unit so non-AVX-512 CPUs never fault before main().
//
// Exact winning matrix (0-ULP bitwise parity vs cpu_iq8_dot_rows_avx2, including q8_K qs == -128):
//   - IQ3_XXS (18), m >= 1 (tiled <= 8): NT=1..4 uses 2-plane register-resident 8-ZMM nibble LUT + zero-load parallel
//     sign parity (GFNI when compiled+supported, else VPMULTISHIFTQB+VPERMI2B), with r+2 cross-row prefetch strictly
//     for NT==1 && nblocks<=2; NT=5..8 uses 4-plane VBMI LUT + zero-load parallel sign parity.
//   - IQ3_S (21), m >= 2 (tiled <= 8): 2-plane 16-ZMM register-resident nibble LUT (NT==1 instantiated for m > 8
//     tail chunks; top-level cpu_experts() gates entry on m >= 2).  No prefetch.
#pragma once

#include "cpu_nvfp4_avx512.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Strict ASCII case-insensitive opt-in env parser: accepts only "1", "true", "on", "yes"; default false.
inline bool parse_cpu_iq3_fast_vbmi_env(const char* val) noexcept {
    return parse_cpu_nvfp4_avx512_env(val);
}

/// True when STRATA_POLY_CPU_IQ3_FAST_VBMI is explicitly enabled (default OFF) OR forced via
/// cpu_iq3_fast_vbmi_override(), AND cpu_iq8_enabled() is true.
bool cpu_iq3_fast_vbmi_enabled() noexcept;

/// Test / benchmark override: -1 = read STRATA_POLY_CPU_IQ3_FAST_VBMI (default OFF), 0 = force OFF, 1 = force ON.
void cpu_iq3_fast_vbmi_override(int mode) noexcept;

/// True when this build compiled the AVX-512 VNNI+VBMI unit AND the host CPU/OS supports AVX2 + AVX-512
/// F/DQ/BW/VL + VBMI + VNNI (respecting STRATA_FORCE_ISA and STRATA_FORCE_AVX2 via cpu_iq8_has_avx512vnni()).
bool cpu_iq3_fast_vbmi_available() noexcept;

/// True when cpu_iq3_fast_vbmi_available() holds AND (type, m) hits the winning matrix (IQ3_XXS: m >= 1,
/// IQ3_S: m >= 2).
bool cpu_iq3_fast_vbmi_supported(int type, int m) noexcept;

/// Computes out[r * out_row_stride + k] = dot(w + r * row_bytes, act_rows[k]) for 0 <= r < nr, 0 <= k < m,
/// where `w` holds IQ3_XXS (18) or IQ3_S (21) weight rows and `act_rows[k]` holds Q8_K activation rows of length n
/// (n % 256 == 0).  Columns [m, out_row_stride) are left untouched.  No-op on unsupported args or unavailable ISA.
void cpu_iq3_fast_vbmi_rows(int type, int n, int nr, int m, float* out, int out_row_stride, const uint8_t* w,
                            size_t row_bytes, const void* const* act_rows) noexcept;

#ifdef STRATA_POLY_HAVE_CPU_IQ8_AVX512VNNI
namespace detail {
/// True when GFNI was enabled at compile time AND CPUID leaf 7 subleaf 0 reports ECX[8].
bool cpu_iq3_fast_vbmi_has_gfni() noexcept;

/// Production entry point using runtime-detected GFNI (or VPMULTISHIFTQB+VPERMI2B fallback).
void cpu_iq3_fast_vbmi_rows_impl(int type, int n, int nr, int m, float* out, int out_row_stride, const uint8_t* w,
                                 size_t row_bytes, const void* const* act_rows) noexcept;

/// Internal entry point allowing tests to exercise the VPMULTISHIFTQB+VPERMI2B-only path even on GFNI-capable CPUs.
void cpu_iq3_fast_vbmi_rows_mode_impl(int type, int n, int nr, int m, float* out, int out_row_stride,
                                      const uint8_t* w, size_t row_bytes, const void* const* act_rows,
                                      bool allow_gfni) noexcept;
}  // namespace detail
#endif

}  // namespace strata::poly
