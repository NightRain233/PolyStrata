#pragma once
// src/poly/settled_mmq_policy.hpp - Pure C++17 policy helper for reconciling CUDA MMQ work
// reservations once CudaTierDefaults settle after fill_expert_cache().
//
// Zero CUDA/HIP/Metal/SYCL/Windows headers so all backends and standalone host unit tests
// share the exact logic.

#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::poly {

struct SettledMmqWorkPlan {
    size_t floats_bytes = 0;
    size_t halves_bytes = 0;
    size_t raw_work_bytes = 0;
    size_t aligned_work_bytes = 0;
    bool release_all = false;
    bool shrink_reserve = false;
};

/// Decide whether an existing VMM `work_map_` reservation (`current_work_bytes`) can be
/// completely released or shrunk after CUDA tier defaults settle.
///
/// Mirrors `Engine::alloc()`'s 256-byte alignment for `floats` and `halves` and rounds the
/// non-zero total up to `grain`. Never grows; returns a no-op plan on zero `current_work_bytes`,
/// zero `grain`, arithmetic overflow, or when `aligned_work_bytes >= current_work_bytes`.
inline constexpr SettledMmqWorkPlan plan_settled_mmq_work_reconcile(
    size_t current_work_bytes, size_t settled_floats, size_t settled_halves, size_t grain) noexcept {
    SettledMmqWorkPlan plan{};
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    if (settled_floats > (kMax - 255u) / sizeof(float)) return plan;
    if (settled_halves > (kMax - 255u) / sizeof(uint16_t)) return plan;
    const size_t floats_raw = settled_floats * sizeof(float);
    const size_t halves_raw = settled_halves * sizeof(uint16_t);
    const size_t floats_bytes = ((floats_raw + 255u) / 256u) * 256u;
    const size_t halves_bytes = ((halves_raw + 255u) / 256u) * 256u;
    if (floats_bytes > kMax - halves_bytes) return plan;
    const size_t raw_work_bytes = floats_bytes + halves_bytes;
    plan.floats_bytes = floats_bytes;
    plan.halves_bytes = halves_bytes;
    plan.raw_work_bytes = raw_work_bytes;
    if (current_work_bytes == 0 || grain == 0) return plan;
    if (raw_work_bytes == 0) {
        plan.release_all = true;
        plan.aligned_work_bytes = 0;
        return plan;
    }
    const size_t rem = raw_work_bytes % grain;
    const size_t pad = (rem == 0) ? 0 : (grain - rem);
    if (raw_work_bytes > kMax - pad) return plan;
    const size_t aligned = raw_work_bytes + pad;
    plan.aligned_work_bytes = aligned;
    if (aligned < current_work_bytes) {
        plan.shrink_reserve = true;
    }
    return plan;
}

}  // namespace strata::poly
