// metal/src/poly/metal_bell_adapt.hpp - Adaptive Metal Doorbell (BELL) hysteresis controller
// and auto router command-buffer flush policy for Apple10 8-core <= 18 GiB unified memory.
#pragma once

#include "a10_16g_policy.hpp"

#include <cstdint>

namespace strata::poly::metal_detail {

/// Verified Apple10 8-core <= 18 GiB unified-memory tier (delegates to is_apple10_8c_16g_streaming_tier()).
inline bool is_apple10_m5_16g_bell_tier(const MetalHwTopo& topo, uint64_t ram_bytes) noexcept {
    return is_apple10_8c_16g_streaming_tier(topo, ram_bytes);
}

inline bool is_apple10_m5_16g_bell_tier(const MetalHwTopo& topo) noexcept {
    return is_apple10_8c_16g_streaming_tier(topo);
}

struct MetalBellAdaptConfig {
    double ema_alpha = 0.25;            // smooths single-step hit spikes while adapting in 1-2 passes
    double off_below = 0.955;           // disable doorbell when EMA GPU hit rate falls below 95.5%
    double on_at_or_above = 0.975;      // re-enable doorbell when EMA GPU hit rate reaches >= 97.5%
    int64_t min_experts = 64;           // ignore tiny/non-MoE passes (e.g. 1-layer draft_step)
    int64_t min_prefill_reset_rows = 64; // reset EMA only on genuine multi-token prompt prefill
};

struct MetalBellAdaptState {
    bool bell_enabled = true;
    bool ema_initialized = false;
    double ema_hit = 1.0;
    int64_t updates = 0;
    int64_t switches = 0;

    void reset_for_workload(bool initial_bell_on) noexcept {
        bell_enabled = initial_bell_on;
        ema_initialized = false;
        ema_hit = initial_bell_on ? 1.0 : 0.0;
        updates = 0;
        switches = 0;
    }

    /// Re-arm EMA initialization after a genuine multi-token prompt prefill; ignores short/decode commits.
    bool on_prompt_prefill(int64_t prompt_rows, const MetalBellAdaptConfig& cfg = {}) noexcept {
        if (prompt_rows > 0 && prompt_rows >= cfg.min_prefill_reset_rows) {
            ema_initialized = false;
            return true;
        }
        return false;
    }

    /// Observe one completed decode pass's GPU vs CPU routed expert counts; returns true iff bell_enabled flipped.
    bool observe_pass(int64_t gpu_experts, int64_t cpu_experts,
                      const MetalBellAdaptConfig& cfg = {}) noexcept {
        if (gpu_experts < 0 || cpu_experts < 0) return false;
        const uint64_t total_u =
            static_cast<uint64_t>(gpu_experts) + static_cast<uint64_t>(cpu_experts);
        if (total_u == 0) return false;
        if (cfg.min_experts > 0 && total_u < static_cast<uint64_t>(cfg.min_experts)) return false;

        const double pass_hit = static_cast<double>(gpu_experts) / static_cast<double>(total_u);
        if (!ema_initialized) {
            ema_hit = pass_hit;
            ema_initialized = true;
        } else {
            ema_hit = cfg.ema_alpha * pass_hit + (1.0 - cfg.ema_alpha) * ema_hit;
        }
        ++updates;

        const bool prev = bell_enabled;
        if (bell_enabled && ema_hit < cfg.off_below) {
            bell_enabled = false;
        } else if (!bell_enabled && ema_hit >= cfg.on_at_or_above) {
            bell_enabled = true;
        }
        if (bell_enabled != prev) {
            ++switches;
            return true;
        }
        return false;
    }
};

/// Returns true iff a single-token decode pass visits enough MoE experts to satisfy min_experts
/// (excludes dense models and tiny synthetic test fixtures that cannot drive observe_pass()).
inline bool metal_bell_adapt_model_eligible(int n_moe, int n_used,
                                            const MetalBellAdaptConfig& cfg = {}) noexcept {
    if (n_moe <= 0 || n_used <= 0) return false;
    return static_cast<int64_t>(n_moe) * static_cast<int64_t>(n_used) >= cfg.min_experts;
}

/// Warm-biased or deferred workloads start with BELL ON; cold streaming workloads start OFF to avoid
/// wasted graph capture.
inline bool metal_bell_adapt_initial_state(float cache_bias, float skip_weight,
                                           int defer_rank = -1) noexcept {
    return cache_bias > 0.f || skip_weight > 0.f || defer_rank >= 0;
}

/// Tri-state policy resolution for STRATA_METAL_BELL_ADAPT (-1=auto, 0=off, 1=on).
/// Explicit STRATA_METAL_BELL=0 or =1, or STRATA_METAL_BELL_FORCE=1, always disables adaptive switching
/// so manual overrides are deterministic.
inline bool metal_bell_adapt_policy(int adapt_env_tri, int bell_env_tri, bool autotune_on,
                                    const MetalHwTopo& topo, bool bell_force = false) noexcept {
    if (bell_env_tri >= 0 || bell_force) return false;
    if (adapt_env_tri >= 0) return adapt_env_tri != 0;
    return autotune_on && is_apple10_m5_16g_bell_tier(topo);
}

/// Tri-state policy resolution for STRATA_METAL_ROUTER_FLUSH (-1=auto, 0=off, 1=on).
inline bool metal_router_flush_auto_policy(int flush_env_tri, bool autotune_on,
                                           const MetalHwTopo& topo) noexcept {
    if (flush_env_tri >= 0) return flush_env_tri != 0;
    return autotune_on && is_apple10_8c_16g_streaming_tier(topo);
}

/// Overload taking explicit autotune and metal_optimize flags alongside a10_16g_policy.hpp's 1-arg helper.
inline bool metal_router_flush_policy(int flush_env_tri, bool autotune_on, bool metal_optimize,
                                      const MetalHwTopo& topo) noexcept {
    return metal_router_flush_auto_policy(flush_env_tri, autotune_on && metal_optimize, topo);
}

}  // namespace strata::poly::metal_detail
