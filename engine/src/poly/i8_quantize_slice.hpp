#pragma once

#include <cstdint>

namespace strata::poly {

// Quantize a pack_rows slice into a pre-sized total_rows int8-MMA activation buffer at row_offset.
// Layout and rounding are 0-byte bit-exact to strata::kernels::gemm_iq_i8_quantize:
//   q  [total_rows][cols / 4]  (uint32_t) at byte offset 0
//   d  [total_rows][cols / 32] (float)    at byte offset total_rows * cols
//   ds [total_rows][cols / 32] (float)    at byte offset total_rows * cols + total_rows * (cols / 32) * sizeof(float)
void i8_quantize_slice(const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t pack_rows,
                       int64_t row_offset, int64_t total_rows, void* stream);

// BF16-input counterpart of i8_quantize_slice: bit-exact to converting BF16 -> FP32 then calling i8_quantize_slice.
void i8_quantize_slice_bf16(const uint16_t* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld,
                            int64_t pack_rows, int64_t row_offset, int64_t total_rows, void* stream);

}  // namespace strata::poly
