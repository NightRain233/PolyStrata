#pragma once

#include "strata/poly/kernels.hpp"
#include <cstdint>

namespace strata::poly::metal_detail {

/// Direct Metal dim=128, GQA <= 3 (1 <= n_head / kv_heads <= 3), rows in [1..8] Split-K attention
/// entry point with optional prefix sink tokens (sink_len >= 0, incompatible with ring > 0) and
/// optional softmax statistics output (ml_out: [rows, n_head, 2] as {max_ln, sum_exp}).
void attend_128_g3(const float* q, const uint16_t* kcache, const uint16_t* vcache, Kvq8 kq, Kvq8 vq,
                   int64_t pos, int rows, float* out, int dim, int n_head, int kv_heads, float scale,
                   int window, int ring, bool whole, const long long* at, int room, int sink_len,
                   float* ml_out, void* stream);

/// Opt-in vectorized dim=128 FP16 decode/multi-row attention toggle (STRATA_METAL_ATTN128_F16_FAST, default OFF).
bool attn128_f16_fast_enabled() noexcept;

/// Test-only runtime override for attn128_f16_fast_enabled(): -1 = env, 0 = off, 1 = on.
void set_attn128_f16_fast_for_test(int mode) noexcept;

/// Opt-in Metal dim=128, per<=3, rows 1..8 Split-K attention toggle (STRATA_METAL_ATTN128_G3, default OFF).
bool attn128_g3_enabled() noexcept;

/// Test-only runtime override for attn128_g3_enabled(): -1 = env, 0 = off, 1 = on.
void set_attn128_g3_for_test(int mode) noexcept;

}  // namespace strata::poly::metal_detail
