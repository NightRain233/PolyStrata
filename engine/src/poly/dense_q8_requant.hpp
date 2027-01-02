// src/poly/dense_q8_requant.hpp - On-the-fly quantized dense weight -> q8_planes (int8 codes +
// transposed FP16 scales) requantizer for CUDA SM80+ INT8 Tensor Core prefill GEMM
// (STRATA_POLY_DENSE_Q8_REQUANT=1, opt-in default OFF).
//
// Supported GGML superblock types (256 values/superblock):
//  - Q2_K    (10):  84 B / 256 vals
//  - Q3_K    (11): 110 B / 256 vals (2-byte aligned)
//  - Q4_K    (12): 144 B / 256 vals
//  - Q5_K    (13): 176 B / 256 vals
//  - Q6_K    (14): 210 B / 256 vals (2-byte aligned)
//  - IQ2_XXS (16):  66 B / 256 vals (2-byte aligned, zero-requant exact path on gsize=32)
//  - IQ2_XS  (17):  74 B / 256 vals (2-byte aligned)
//  - IQ3_XXS (18):  98 B / 256 vals (2-byte aligned, zero-requant exact path on gsize=32)
//  - IQ1_S   (19):  50 B / 256 vals (2-byte aligned)
//  - IQ3_S   (21): 110 B / 256 vals (2-byte aligned, zero-requant exact path on gsize=32)
//  - IQ2_S   (22):  82 B / 256 vals (2-byte aligned)
//  - IQ4_XS  (23): 136 B / 256 vals (zero-requant exact path on gsize=32)
//  - IQ1_M   (29):  56 B / 256 vals (2-byte aligned)
//  - NVFP4   (40): 144 B / 256 vals (4 x 36 B block_nvfp4, 4-byte aligned)
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::dense_q8_requant {

/// True for GGML quantized types handled by dequant_to_q8_planes():
/// Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14), IQ2_XXS(16), IQ2_XS(17),
/// IQ3_XXS(18), IQ1_S(19), IQ3_S(21), IQ2_S(22), IQ4_XS(23), IQ1_M(29), NVFP4(40).
bool supported_type(int ggml_type) noexcept;

/// Bytes of one row of `cols` values (`cols` a positive multiple of 256), or 0 if unsupported/invalid.
size_t row_bytes(int ggml_type, int64_t cols) noexcept;

/// Dequantizes/requantizes rows `[row0, row0 + rows)` of `blocks` (`cols` values/row, multiple of 256)
/// into contiguous `int8_t` codes `[rows][cols]` and transposed zero-padded FP16 scales
/// `[cols / 32][prefill_q8::scale_plane_ld(rows)]` in a single CUDA launch.
void dequant_to_q8_planes(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols,
                          int8_t* codes_out, uint16_t* scales_t_out, void* stream);

/// Group-aware dequantizer/requantizer into contiguous `int8_t` codes `[rows][cols]` and transposed
/// zero-padded FP16 scales `[cols / gsize][prefill_q8::scale_plane_ld(rows)]`.
/// Supports `gsize == 32` (delegates to dequant_to_q8_planes), `128`, and `256` across all supported types.
void dequant_to_q8_planes_grp(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols,
                              int gsize, int8_t* codes_out, uint16_t* scales_t_out, void* stream);

}  // namespace strata::poly::dense_q8_requant
