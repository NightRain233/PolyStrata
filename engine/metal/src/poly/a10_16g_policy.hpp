// metal/src/poly/a10_16g_policy.hpp - Header-only Metal policy helpers for the
// Apple10 8-core <= 18 GiB streaming tier and opt-in router event flush.
#pragma once

#include "hw_topo.hpp"

#include <cstdint>

namespace strata::poly::metal_detail {

/// Verified Apple10 8-core <= 18 GiB streaming tier (gpu_gen == 17, 8 GPU cores, <= 18 GiB host RAM).
/// Excludes Apple11, non-17 gpu_gen, 10+ core SKUs, and > 18 GiB SKUs.
inline bool is_apple10_8c_16g_streaming_tier(const MetalHwTopo& topo, uint64_t ram_bytes) noexcept {
    return is_apple10_m5_16g_tier(topo, ram_bytes);
}

inline bool is_apple10_8c_16g_streaming_tier(const MetalHwTopo& topo) noexcept {
    return is_apple10_m5_16g_tier(topo, topo.host_ram_bytes);
}

/// Tri-state policy resolution for STRATA_METAL_DF2_COMPACT_HEAD.
/// Avoids duplicating a compact draft LM head across Apple10 streaming SKUs (8..16c <= 36 GiB),
/// follows MetalTierDefaults::df2_compact_head on Apple10 High-RAM SKUs (>= 16c >= 64 GiB),
/// and preserves explicit overrides, tile_q6k_n8, AUTOTUNE=0, and baseline fallback.
inline bool df2_compact_head_policy(int compact_env, bool dense_a10_on, bool want_tile_q6k_n8_env,
                                    bool autotune_on, const MetalHwTopo& topo) noexcept {
    if (compact_env >= 0) return compact_env != 0;
    if (want_tile_q6k_n8_env) return true;
    if (autotune_on && is_apple10_stream_base_tier(topo)) return false;
    if (autotune_on && is_apple10_highram_base_tier(topo))
        return dense_a10_on && metal_tier_defaults(topo, true).df2_compact_head;
    return dense_a10_on;
}

/// Tri-state policy resolution for STRATA_METAL_SCRATCH_SHRINK (-1=auto, 0=off, 1=on).
inline bool metal_scratch_shrink_policy(int env_tri, bool autotune_on,
                                        const MetalHwTopo& topo,
                                        bool m3_broad_opt = false) noexcept {
    if (env_tri >= 0) return env_tri != 0;
    return autotune_on &&
           (is_apple9_stream_base_tier(topo) || is_apple10_stream_base_tier(topo) ||
            (m3_broad_opt && is_apple7_8_stream_base_tier(topo)));
}

/// Default-off opt-in policy resolution for STRATA_METAL_ROUTER_FLUSH.
inline bool metal_router_flush_policy(int env_tri) noexcept {
    return env_tri > 0;
}

}  // namespace strata::poly::metal_detail
