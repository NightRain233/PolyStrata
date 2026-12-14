// metal/src/poly/qsa_mpp_v2.hpp - Opt-in Metal 4 direct device FP16 matmul2d QSA indexer (Part 3A).
#pragma once

#include <cstdint>

namespace strata::poly {

/// Test override for Part 3A (Metal 4 direct device FP16 matmul2d QSA indexer scoring):
///   mode < 0  : read STRATA_METAL_QSA_SCORE_MPP env var (default 0 = OFF)
///   mode == 0 : force OFF
///   mode > 0  : force ON
///   force     : if true, bypass Apple10 architecture check (equivalent to STRATA_METAL_QSA_MPP_FORCE=1)
void set_qsa_score_mpp_mode(int mode, bool force = false) noexcept;

/// Effective Part 3A mode after env/override + device check: 0 = OFF, 1 = ON.
int qsa_score_mpp_active_mode() noexcept;

/// Attempt Metal 4 direct device FP16 matmul2d QSA indexer scoring (Part 3A).
/// Returns true if launched, false to fall back to baseline q4_qsa_score.
bool q4_qsa_score_mpp_try(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                          int max_blocks, int idx_heads, int idx_dim, int idx_block,
                          int64_t pos, int rows, void* stream, const long long* at = nullptr);

}  // namespace strata::poly
