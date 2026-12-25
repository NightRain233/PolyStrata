#pragma once

#include <cstdint>

#include "phase_prof.hpp"
#include "strata/gpu/metal.hpp"

namespace strata::poly {

/// Snapshot Metal runtime counters via atomic loads (0-byte runtime.cpp diff).
PhaseCounterSnap metal_prof_snapshot_counters() noexcept;

/// Current STRATA_METAL_PROF level (0 = off, 1 = counters/CB timing, 2 = per-dispatch CB split).
int metal_prof_level_now() noexcept;

/// Ensure Metal counter snapshot hook is registered with the cross-backend phase profiler.
void metal_prof_ensure_hooks() noexcept;

/// Record kernel work (bytes, flops) into the active thread-local phase work accumulator
/// when STRATA_POLY_PHASE_PROF or STRATA_POLY_PHASE_PROF_JSON is enabled (no-op when off).
void metal_prof_record_kernel_work(uint64_t bytes, uint64_t flops) noexcept;

/// True when either STRATA_METAL_PROF > 0 or observer-free phase profiling is active.
/// Predicted-not-taken when both are off.
inline bool metal_prof_any_active() noexcept {
    return STRATA_PHASE_PROF_UNLIKELY(gpu::metal::prof_level() > 0 || phase_prof_enabled());
}

/// Push a Metal profiling hint (when STRATA_METAL_PROF > 0) and record E_uniq-corrected
/// work bytes/FLOPs into the observer-free phase profiler (when STRATA_POLY_PHASE_PROF is on).
inline void metal_prof_hint(gpu::metal::ProfCat cat, uint64_t bytes, uint64_t flops) noexcept {
    if (STRATA_PHASE_PROF_UNLIKELY(gpu::metal::prof_level() > 0)) {
        gpu::metal::prof_push_hint({cat, bytes, flops});
    }
    if (STRATA_PHASE_PROF_UNLIKELY(phase_prof_enabled())) {
        metal_prof_record_kernel_work(bytes, flops);
    }
}

}  // namespace strata::poly
