#include "poly_prof.hpp"

namespace strata::poly {

PhaseCounterSnap metal_prof_snapshot_counters() noexcept {
    const gpu::metal::Stats st = gpu::metal::stats();
    PhaseCounterSnap snap{};
    snap.dispatches = st.dispatches;
    snap.command_buffers = st.command_buffers;
    snap.blits = st.blits;
    snap.host_syncs = st.host_syncs;
    return snap;
}

int metal_prof_level_now() noexcept {
    return gpu::metal::prof_level();
}

namespace {
bool metal_prof_defer_async_end(void* stream, void (*cb)(void*), void* arg) noexcept {
    if (!stream || !cb) return false;
    return gpu::launch_host_func(static_cast<gpu::Stream>(stream), cb, arg) == gpu::kSuccess;
}
}  // namespace

void metal_prof_ensure_hooks() noexcept {
    phase_prof_register_counter_snapshot(&metal_prof_snapshot_counters);
    phase_prof_register_async_end_hook(&metal_prof_defer_async_end);
}

void metal_prof_record_kernel_work(uint64_t bytes, uint64_t flops) noexcept {
    if (STRATA_PHASE_PROF_UNLIKELY(phase_prof_enabled())) {
        phase_prof_add_work(bytes, flops);
    }
}

namespace {
struct MetalProfHookRegistrar {
    MetalProfHookRegistrar() noexcept {
        metal_prof_ensure_hooks();
    }
} g_metal_prof_hook_registrar;
}  // namespace

}  // namespace strata::poly
