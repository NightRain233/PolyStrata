// metal/src/poly/a10_16g_policy.hpp - Header-only Metal policy helpers for the
// Apple10 8-core <= 18 GiB streaming tier and opt-in router event flush.
#pragma once

#include "hw_topo.hpp"

#include <cstdint>

namespace strata::poly::metal_detail {

/// Verified Apple10 8-core <= 18 GiB streaming tier (gpu_gen == 17, 8 GPU cores, <= 18 GiB host RAM).
/// Excludes Apple11, non-17 gpu_gen, 10+ core SKUs, and > 18 GiB SKUs.
inline bool is_apple10_8c_16g_streaming_tier(const MetalHwTopo& topo, uint64_t ram_bytes) noexcept {
    return topo.is_apple10 && !topo.is_apple11 && topo.gpu_gen == 17 &&
           topo.gpu_cores == 8 && ram_bytes > 0 && ram_bytes <= (uint64_t(18) << 30);
}

inline bool is_apple10_8c_16g_streaming_tier(const MetalHwTopo& topo) noexcept {
    return is_apple10_8c_16g_streaming_tier(topo, topo.host_ram_bytes);
}

/// Tri-state policy resolution for STRATA_METAL_DF2_COMPACT_HEAD.
/// Avoids duplicating a +170 MiB compact draft LM head on 8-core <= 18 GiB Apple10 streaming tier
/// while keeping explicit overrides, tile_q6k_n8, AUTOTUNE=0, and all other tiers unchanged.
inline bool df2_compact_head_policy(int compact_env, bool dense_a10_on, bool want_tile_q6k_n8_env,
                                    bool autotune_on, const MetalHwTopo& topo) noexcept {
    if (compact_env >= 0) return compact_env != 0;
    if (want_tile_q6k_n8_env) return true;
    if (autotune_on && is_apple10_8c_16g_streaming_tier(topo)) return false;
    return dense_a10_on;
}

/// Tri-state policy resolution for STRATA_METAL_SCRATCH_SHRINK (-1=auto, 0=off, 1=on).
inline bool metal_scratch_shrink_policy(int env_tri, bool autotune_on,
                                        const MetalHwTopo& topo) noexcept {
    if (env_tri >= 0) return env_tri != 0;
    return autotune_on &&
           (is_apple9_verified_tier(topo) || is_apple10_8c_16g_streaming_tier(topo));
}

/// Default-off opt-in policy resolution for STRATA_METAL_ROUTER_FLUSH.
inline bool metal_router_flush_policy(int env_tri) noexcept {
    return env_tri > 0;
}

}  // namespace strata::poly::metal_detail
