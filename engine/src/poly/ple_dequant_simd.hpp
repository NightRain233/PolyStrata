// src/poly/ple_dequant_simd.hpp - Fast 0-ULP bit-exact SIMD IQ4_NL (GGUF type 20) PLE dequantization
// and 1-thread software-prefetched gather+dequant for warmed inline PLE tables.
//
// Intentionally kept free of SIMD/OS headers so shared headers and callers stay light (Check 4 clean).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Fast 0-ULP bit-exact IQ4_NL (GGUF type 20) PLE row dequantization.
/// Returns true if handled (type == 20, head_dim > 0 && head_dim % 32 == 0, runtime SIMD available).
bool ple_dequant_iq4_nl_row(uint32_t ple_type, const uint8_t* src, float* dst, int head_dim) noexcept;

/// Fast 0-ULP bit-exact 1-thread prefetched IQ4_NL PLE gather + dequant across [n_tok, n_heads].
/// Requires ple_dim == n_heads * head_dim and row_bytes == (head_dim / 32) * 18.
/// Out-of-bounds indices (<0 or >= table_rows) zero-fill their head output safely.
/// Returns true if handled; false falls back to caller's generic type_to_floats loop.
bool ple_gather_dequant_iq4_nl_inline(uint32_t ple_type, const uint8_t* table, size_t table_rows,
                                      size_t row_bytes, const int64_t* idx, int n_tok, int n_heads,
                                      int head_dim, int ple_dim, float* dst) noexcept;

}  // namespace strata::poly
