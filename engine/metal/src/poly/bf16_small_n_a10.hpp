// metal/src/poly/bf16_small_n_a10.hpp - Standalone Apple10 high-occupancy 1-row/TG K_SG=4
// BF16 x FP16 -> FP32 kernel for narrow-N projections (indexer.k_proj [128,2048], indexer.q_proj,
// ssm_beta_alpha [64,2048]) during decode (rows in [1, 8]).
// Eliminates 8-TG under-occupancy on 64-core Apple10 (32 GB/s -> >500 GB/s), 0 B scratch, IEEE-exact.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Gate (STRATA_METAL_BF16_SMALL_N, tri-state -1=auto/0=off/1=on; default ON on Apple10 when
/// metal_dense_a10_bf16_enabled() is true, OFF elsewhere). 0 B GPU scratch always.
bool metal_bf16_small_n_a10_enabled() noexcept;

/// Test-only runtime override (-1 = env default, 0 = off, 1 = on).
void metal_bf16_small_n_a10_set_override(int v) noexcept;

/// Eagerly compile pipelines when enabled (no-op when OFF).
void warm_bf16_small_n_a10_pipelines();

/// True iff 1 or 2 BF16 weights with total_no <= 512, ni >= 1024 (ni % 256 == 0), rows in [1, 8].
bool metal_bf16_small_n_a10_fits(int ni, int total_no, int rows) noexcept;

/// Single narrow BF16 matrix multiply: y[rows, no] = x_h[rows, ni] @ w_bf16[no, ni]^T.
bool metal_bf16_small_n_a10_mul1(const void* w_bf16, const void* x_h, float* y,
                                 int ni, int no, int rows, void* stream);

/// Paired narrow BF16 matrix multiply sharing x_h in 1 dispatch (e.g. idx_q_proj + idx_k_proj).
bool metal_bf16_small_n_a10_mul2(const void* w0_bf16, const void* w1_bf16, const void* x_h,
                                 float* y0, float* y1, int ni, int no0, int no1, int rows, void* stream);

namespace metal_detail {

const std::string& bf16_small_n_a10_source();
bool bf16_small_n_a10_flag_on() noexcept;
bool bf16_small_n_a10_raw(const void* w0, const void* w1, const void* x_h,
                          float* y0, float* y1, int ni, int no0, int no1, int rows, void* stream);

}  // namespace metal_detail
}  // namespace strata::poly
