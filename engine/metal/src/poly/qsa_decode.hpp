// metal/src/poly/qsa_decode.hpp - Opt-in Wave 4 Track 1 long-context QSA Decode accelerators:
//   1) Multi-TG parallel bit-exact radix Top-K (q4_qsa_topk_p1..p4)
//   2) 4-block ILP/MLP FP32 QSA indexer scoring (q4_qsa_score_decode_4b_*)
//   3) Higher-occupancy vectorized QSA split-K Q8_0 attend (q4_qsa_attend_split_fast_q8_8)
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Validate STRATA_METAL_QSA_{DECODE,TOPK,SCORE,ATTEND}_FAST environment variables.
/// Throws std::runtime_error immediately on any invalid value.
void qsa_decode_validate_env();

/// Runtime test overrides for the three QSA decode fast paths:
///   < 0 : inherit from environment (default OFF)
///   == 0: force OFF
///   > 0 : force ON
void set_qsa_decode_override_for_test(int topk, int score, int attend) noexcept;

/// Effective opt-in enable flags after test overrides and fail-fast env validation.
bool qsa_topk_fast_enabled();
bool qsa_score_fast_enabled();
bool qsa_attend_fast_enabled();

/// Ensure all qsa_decode.metal pipelines compile and meet required threadgroup sizes (for tests).
bool qsa_decode_pipelines_ready();

/// Sub-1: Multi-TG parallel bit-exact radix Top-K.
/// Returns true if launched, false to fall back to baseline q4_qsa_topk_kernel.
bool q4_qsa_topk_fast_try(const float* score, int score_stride, int32_t* sel_ids, int sel_cap,
                          int32_t* sel_count, int top_blocks, int idx_block, int64_t pos,
                          int rows, void* stream, const long long* at = nullptr);

/// Sub-2: 4-block ILP/MLP QSA indexer scoring (idx_dim == 128, rows <= 4, max_blocks >= 256).
/// Returns true if launched, false to fall back to baseline q4_qsa_score.
bool q4_qsa_score_fast_try(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                           int max_blocks, int idx_heads, int idx_dim, int idx_block,
                           int64_t pos, int rows, void* stream, const long long* at = nullptr);

/// Sub-3: Higher-occupancy vectorized QSA split-K attend (Q8_0, dim == 256, G <= 8, chunk = 32).
/// Launches the split pass and writes the chunk count to *out_n_chunks so the caller runs q4_qsa_merge_kernel.
/// Returns true if launched, false to fall back to baseline q4_qsa_attend split/batch path.
bool q4_qsa_attend_split_fast_try(const float* q, Kvq8 kq8, Kvq8 vq8,
                                  const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                  float* part_buf, size_t part_floats,
                                  int dim, int n_head, int n_kv, int rows, float scale, int ring,
                                  void* stream, int* out_n_chunks);

}  // namespace strata::poly
