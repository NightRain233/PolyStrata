// metal/src/poly/hw_topo.hpp - Apple Silicon Metal physical topology probe (IOKit AGXAccelerator),
// closed-form occupancy scaling equations, and STRATA_METAL_AUTOTUNE escape hatch.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly::metal_detail {

struct MetalHwTopo {
    int gpu_cores = 0;              // AGXAccelerator "gpu-core-count" (fallback: is_apple10 ? 10 : 8)
    int num_mgpus = 0;              // GPUConfigurationVariable["num_mgpus"]
    int num_gps = 0;                // GPUConfigurationVariable["num_gps"]
    int gpu_gen = 0;                // GPUConfigurationVariable["gpu_gen"]
    char gpu_var = '\0';            // GPUConfigurationVariable["gpu_var"] ('G','S','C','D')
    uint64_t host_ram_bytes = 0;    // sysctl hw.memsize
    uint64_t working_set_bytes = 0; // prop.totalGlobalMem
    bool is_apple10 = false;        // prop.gcnArchName == "apple10"
    bool is_apple11 = false;        // device supports MTL::GPUFamilyApple11 (1011) / Metal 4.1
    bool has_sme = false;           // sysctl hw.optional.arm.FEAT_SME
    bool from_iokit = false;        // true if gpu_cores read from AGXAccelerator
    std::string device_name;        // prop.name
};

/// Process-cached physical topology (lock-free fast path; honors set_hw_topo_override_for_test()).
const MetalHwTopo& hw_topo() noexcept;

/// Test-only runtime topology override (copies *topo; pass nullptr to reset to real hardware).
void set_hw_topo_override_for_test(const MetalHwTopo* topo);

/// Parse STRATA_METAL_TEST_GPU_CORES: returns 0 when null/empty, positive int clamped to [1, 512],
/// or throws std::runtime_error on invalid input.
int parse_test_gpu_cores_env(const char* raw);

/// Parse STRATA_METAL_AUTOTUNE: unset/empty/1/on/true/yes/auto/refresh -> true; 0/off/false/no -> false;
/// throws std::runtime_error on invalid input.
bool parse_metal_autotune_env(const char* raw);

/// Global capability auto-promotion switch (default true; STRATA_METAL_AUTOTUNE=0 disables all auto-promotion).
bool metal_autotune_enabled() noexcept;

/// Eager startup validation for STRATA_METAL_AUTOTUNE, STRATA_METAL_TEST_GPU_CORES, and STRATA_METAL_SERVE_WARMUP.
void metal_autotune_validate_env();

/// Parse STRATA_METAL_SERVE_WARMUP: unset/empty -> -1 (follow metal_autotune_enabled());
/// 1/on/true/yes/auto -> 1; 0/off/false/no -> 0; throws std::runtime_error on invalid input.
int parse_metal_serve_warmup_env(const char* raw);

/// Startup 1-token Metal serve graph warmup switch (STRATA_METAL_SERVE_WARMUP): explicit env > metal_autotune_enabled().
bool metal_serve_warmup_enabled() noexcept;

/// Test-only runtime override for metal_autotune_enabled(): -1 = env, 0 = off, 1 = on.
void set_metal_autotune_override_for_test(int mode);

/// Unified pure Metal 3 fallback toggle (STRATA_METAL_FORCE_M3, default off).
/// When enabled, suppresses all Metal 4 MPP library compilations across strata-poly.
bool metal_force_m3_enabled() noexcept;

/// Test-only runtime override for metal_force_m3_enabled(): -1 = env, 0 = off, 1 = on.
void set_metal_force_m3_override_for_test(int mode) noexcept;

/// Hardware-tier eligibility predicate for the native Metal 4 (MTL4) command backend:
/// strictly verified Apple10 >= 64 GiB tiers (apple10-64g+ Pro 16..24c >= 64 GiB and
/// apple10-ultra-96g+ Ultra >= 48c >= 96 GiB; zero extrapolation to unmeasured tiers).
bool metal_mtl4_tier_eligible(const MetalHwTopo& topo) noexcept;

/// Native Metal 4 (MTL4) command backend policy (STRATA_METAL_MTL4).
/// Default ON strictly on verified Apple10 >= 64 GiB tiers (apple10-64g+ Pro 16..24c >= 64 GiB and
/// apple10-ultra-96g+ Ultra >= 48c >= 96 GiB; zero extrapolation to unmeasured tiers) under
/// metal_autotune_enabled() && !metal_force_m3_enabled()
/// (runtime enable_mtl4(true) further verifies macOS 26+, GPUFamilyMetal4, and residency set creation).
/// Explicit STRATA_METAL_MTL4=0/1 overrides metal_autotune_enabled(), while still gated by
/// metal_mtl4_tier_eligible(hw_topo()) && !metal_force_m3_enabled().
/// Instant rollback via STRATA_METAL_MTL4=0, STRATA_METAL_AUTOTUNE=0, or STRATA_METAL_FORCE_M3=1.
bool metal_mtl4_enabled() noexcept;

/// Test-only runtime override for metal_mtl4_enabled(): -1 = env/tier default, 0 = off, 1 = on.
/// Still respects metal_mtl4_tier_eligible(hw_topo()) && !metal_force_m3_enabled().
void set_metal_mtl4_override_for_test(int mode) noexcept;

/// Opt-in broad Apple Silicon (Apple7-Apple10) pure Metal 3 capability profile toggle
/// (STRATA_METAL_M3_BROAD_OPT, default off; graduation-candidate).
bool metal_m3_broad_opt_enabled() noexcept;

/// Test-only runtime override for metal_m3_broad_opt_enabled(): -1 = env, 0 = off, 1 = on.
void set_metal_m3_broad_opt_override_for_test(int mode) noexcept;

/// Pure tri-state boolean parser for a raw string: nullptr/empty -> -1,
/// 1/on/true/yes (case-insensitive) -> 1, any other non-empty string -> 0.
inline int parse_optional_bool_str(const char* v) noexcept {
    if (!v || !*v) return -1;
    auto eq = [&](const char* lit) noexcept {
        for (size_t i = 0;; ++i) {
            unsigned char a = static_cast<unsigned char>(v[i]);
            unsigned char b = static_cast<unsigned char>(lit[i]);
            if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
            if (a != b) return false;
            if (b == 0) return true;
        }
    };
    if (eq("1") || eq("on") || eq("true") || eq("yes")) return 1;
    return 0;
}

/// Shared tri-state boolean env helper: -1 = unset/empty, 1 = truthy (1/on/true/yes), 0 = falsy.
int parse_optional_bool_env(const char* name) noexcept;

/// Resolve a tri-state boolean env override (-1 = unset/empty, 0 = off, 1 = on) against a tier default.
inline bool resolve_metal_bool_override(int env_state, bool tier_default) noexcept {
    return (env_state >= 0) ? (env_state != 0) : tier_default;
}

/// Unified master prefill-fusion switch (STRATA_METAL_PREFILL_FUSE): explicit env > metal_autotune_enabled().
bool metal_prefill_fuse_enabled() noexcept;

/// Unified Apple10 decode fast-path switch (STRATA_METAL_M5_DECODE): explicit env > (autotune && is_apple10_gen17).
bool metal_m5_decode_enabled() noexcept;

/// Test-only runtime override for metal_m5_decode_enabled(): -1 = env/auto, 0 = off, 1 = on.
void set_m5_decode_for_test(int mode) noexcept;

/// Default MPP policy. Dispatch also requires a successful cooperative layout probe.
bool auto_moe_mpp(const MetalHwTopo& topo, bool optimize) noexcept;

// ---- Two-layer Apple Silicon hardware-tier predicates (strict hard boundaries: Apple9 gen 15/16, Apple10 gen 17) ----

/// Strict Apple10 generation 17 predicate (excludes Apple11 / gpu_gen >= 18 and Apple7..9).
inline bool is_apple10_gen17(const MetalHwTopo& topo) noexcept {
    return topo.is_apple10 && !topo.is_apple11 && topo.gpu_gen == 17;
}

/// Strict Apple9 generation 15/16 predicate (excludes Apple7/8 gpu_gen < 15, Apple10, and Apple11).
inline bool is_apple9_gen(const MetalHwTopo& topo) noexcept {
    return !topo.is_apple10 && !topo.is_apple11 && (topo.gpu_gen == 15 || topo.gpu_gen == 16);
}

/// Strict Apple7/8 generation 13/14 predicate (M1/M2; excludes Apple9/10/11 and unknown arch).
inline bool is_apple7_8_gen(const MetalHwTopo& topo) noexcept {
    return !topo.is_apple10 && !topo.is_apple11 && (topo.gpu_gen == 13 || topo.gpu_gen == 14);
}

// ---- Layer 1: Generation + memory-regime architectural base tiers ----

/// Apple7/8 base tier (gen 13/14, >= 7 GPU cores: 7c M1 Air through 76c M2 Ultra).
inline bool is_apple7_8_base_tier(const MetalHwTopo& topo) noexcept {
    return is_apple7_8_gen(topo) && topo.gpu_cores >= 7;
}

/// Apple7/8 streaming base tier (gen 13/14, 7..16 GPU cores, <= 24 GiB host RAM).
inline bool is_apple7_8_stream_base_tier(const MetalHwTopo& topo, uint64_t ram_bytes) noexcept {
    return is_apple7_8_gen(topo) && topo.gpu_cores >= 7 && topo.gpu_cores <= 16 &&
           ram_bytes > 0 && ram_bytes <= (uint64_t(24) << 30);
}

inline bool is_apple7_8_stream_base_tier(const MetalHwTopo& topo) noexcept {
    return is_apple7_8_stream_base_tier(topo, topo.host_ram_bytes);
}

/// Layer 1 Apple9 base tier (gen 15/16, >= 8 GPU cores): zero-VRAM universal wins only.
inline bool is_apple9_base_tier(const MetalHwTopo& topo) noexcept {
    return is_apple9_gen(topo) && topo.gpu_cores >= 8;
}

/// Broad pure Metal 3 capability eligibility (Apple7/8 >= 7c, Apple9 >= 8c, Apple10 gen17 >= 8c).
/// Strictly excludes Apple11 (is_apple11 || gpu_gen >= 18), unknown arch (gpu_gen == 0), and <7c (<8c on Apple9/10).
inline bool is_metal3_broad_eligible(const MetalHwTopo& topo) noexcept {
    return is_apple7_8_base_tier(topo) || is_apple9_base_tier(topo) ||
           (is_apple10_gen17(topo) && topo.gpu_cores >= 8);
}

/// Broad pure Metal 3 High-RAM tier (eligible Apple7..10, >= 14 GPU cores, >= 32 GiB host RAM).
/// Keeps <= 24 GiB strictly streaming and 8..10c 32 GiB non-Pro SKUs out of the High-RAM batch suite.
inline bool is_metal3_broad_highram_tier(const MetalHwTopo& topo, uint64_t ram_bytes) noexcept {
    return is_metal3_broad_eligible(topo) && topo.gpu_cores >= 14 &&
           ram_bytes >= (uint64_t(32) << 30);
}

inline bool is_metal3_broad_highram_tier(const MetalHwTopo& topo) noexcept {
    return is_metal3_broad_highram_tier(topo, topo.host_ram_bytes);
}

/// Pure predicate for Metal-3-safe system optimizations (default on Apple10 gen17 under autotune,
/// opt-in on broad Apple7..10 under STRATA_METAL_M3_BROAD_OPT=1 + autotune).
inline bool metal_m3_system_opt_enabled_for(const MetalHwTopo& topo, bool autotune,
                                            bool m3_broad_opt) noexcept {
    if (!autotune) return false;
    return is_apple10_gen17(topo) || (m3_broad_opt && is_metal3_broad_eligible(topo));
}

/// Dynamic runtime predicate for Metal-3-safe system optimizations.
inline bool metal_m3_system_opt_enabled() noexcept {
    return metal_m3_system_opt_enabled_for(hw_topo(), metal_autotune_enabled(),
                                           metal_m3_broad_opt_enabled());
}

/// Layer 1 Apple9 streaming base tier (gen 15/16, 8..16 GPU cores, <= 24 GiB host RAM).
inline bool is_apple9_stream_base_tier(const MetalHwTopo& topo, uint64_t ram_bytes) noexcept {
    return is_apple9_gen(topo) && topo.gpu_cores >= 8 && topo.gpu_cores <= 16 &&
           ram_bytes > 0 && ram_bytes <= (uint64_t(24) << 30);
}

inline bool is_apple9_stream_base_tier(const MetalHwTopo& topo) noexcept {
    return is_apple9_stream_base_tier(topo, topo.host_ram_bytes);
}

/// Layer 1 Apple10 streaming base tier (gen 17, 8..16 GPU cores, <= 36 GiB host RAM).
inline bool is_apple10_stream_base_tier(const MetalHwTopo& topo, uint64_t ram_bytes) noexcept {
    return is_apple10_gen17(topo) && topo.gpu_cores >= 8 && topo.gpu_cores <= 16 &&
           ram_bytes > 0 && ram_bytes <= (uint64_t(36) << 30);
}

inline bool is_apple10_stream_base_tier(const MetalHwTopo& topo) noexcept {
    return is_apple10_stream_base_tier(topo, topo.host_ram_bytes);
}

/// Layer 1 Apple10 high-RAM base tier (gen 17, >= 16 GPU cores, >= 64 GiB host RAM).
/// Note: 48 GiB Apple10 SKUs fail both <= 36 GiB and >= 64 GiB and remain on baseline.
inline bool is_apple10_highram_base_tier(const MetalHwTopo& topo, uint64_t ram_bytes) noexcept {
    return is_apple10_gen17(topo) && topo.gpu_cores >= 16 &&
           ram_bytes >= (uint64_t(64) << 30);
}

inline bool is_apple10_highram_base_tier(const MetalHwTopo& topo) noexcept {
    return is_apple10_highram_base_tier(topo, topo.host_ram_bytes);
}

// ---- Layer 2: Hardware-verified exact SKU whitelist overlays ----

/// Verified Apple10 8-core <= 18 GiB streaming overlay (gpu_gen == 17, 8 GPU cores, <= 18 GiB host RAM).
inline bool is_apple10_m5_16g_tier(const MetalHwTopo& topo, uint64_t ram_bytes) noexcept {
    return is_apple10_gen17(topo) && topo.gpu_cores == 8 &&
           ram_bytes > 0 && ram_bytes <= (uint64_t(18) << 30);
}

inline bool is_apple10_m5_16g_tier(const MetalHwTopo& topo) noexcept {
    return is_apple10_m5_16g_tier(topo, topo.host_ram_bytes);
}

/// Verified Apple10 Pro >= 64 GiB overlay (gpu_gen == 17, 16..24 GPU cores, >= 64 GiB host RAM).
inline bool is_apple10_pro_64g_tier(const MetalHwTopo& topo) noexcept {
    return is_apple10_gen17(topo) &&
           topo.gpu_cores >= 16 && topo.gpu_cores <= 24 &&
           topo.host_ram_bytes >= (uint64_t(64) << 30);
}

/// Verified Apple10 Ultra >= 96 GiB overlay (gpu_gen == 17, >= 48 GPU cores, >= 96 GiB host RAM).
inline bool is_apple10_ultra_96g_tier(const MetalHwTopo& topo, uint64_t ram_bytes) noexcept {
    return is_apple10_gen17(topo) &&
           topo.gpu_cores >= 48 &&
           ram_bytes >= (uint64_t(96) << 30);
}

inline bool is_apple10_ultra_96g_tier(const MetalHwTopo& topo) noexcept {
    return is_apple10_ultra_96g_tier(topo, topo.host_ram_bytes);
}

/// Verified Apple10 Ultra >= 192 GiB overlay (gpu_gen == 17, >= 48 GPU cores, >= 192 GiB host RAM).
/// Exact measured 256 GiB M5 Ultra band; keeps unmeasured 96..191 GiB Ultra and <= 64 GiB Pro tiers byte-identical.
inline bool is_apple10_ultra_192g_tier(const MetalHwTopo& topo, uint64_t ram_bytes) noexcept {
    return is_apple10_ultra_96g_tier(topo, ram_bytes) &&
           ram_bytes >= (uint64_t(192) << 30);
}

inline bool is_apple10_ultra_192g_tier(const MetalHwTopo& topo) noexcept {
    return is_apple10_ultra_192g_tier(topo, topo.host_ram_bytes);
}

/// Large prompt-batch (8192/16384) scratch-cap unlock (256 MiB DqStore, 131072 MoE slc4 entries):
/// strictly non-Muse apple10-ultra-192g+ under autotune and !STRATA_METAL_FORCE_M3.
/// All other tiers, Muse-Glimmer, and rollback paths stay at 64 MiB / 65536 (byte-identical).
inline bool metal_large_prompt_batch_scratch_enabled(const MetalHwTopo& topo,
                                                     bool autotune,
                                                     bool force_m3,
                                                     bool is_muse_glimmer = false) noexcept {
    return autotune && !force_m3 && !is_muse_glimmer && is_apple10_ultra_192g_tier(topo);
}

inline bool metal_large_prompt_batch_scratch_enabled() noexcept;

/// Memory-safe FP16 N-slice cap predicate: true on non-Apple10 or <= 24 GiB host RAM so transient
/// DqStore slices stay bounded (<= 16 MiB for K <= 8192, <= 24 MiB for K > 8192) and avoid swap spikes.
inline bool is_fp16_slice_low_ram_or_non_a10(const MetalHwTopo& topo, uint64_t ram_bytes) noexcept {
    return !topo.is_apple10 || (ram_bytes > 0 && ram_bytes <= (uint64_t(24) << 30));
}

/// Union of hardware-verified Apple10 >= 64 GiB overlays (Pro 16..24c >= 64 GiB and Ultra >= 48c >= 96 GiB).
inline bool is_apple10_verified_tier(const MetalHwTopo& topo) noexcept {
    return is_apple10_pro_64g_tier(topo) || is_apple10_ultra_96g_tier(topo);
}

/// Verified Apple10 >= 64 GiB tier predicate for verified Apple10 fast paths (dim=256 Q8_0
/// dequant-once flash prefill and fused GDN+Conv decode). Honors STRATA_METAL_AUTOTUNE=0
/// rollback and keeps all unmeasured tiers byte-identical to baseline.
inline bool metal_apple10_64g_fast_enabled(const MetalHwTopo& topo, bool autotune) noexcept {
    return autotune && is_apple10_verified_tier(topo);
}

inline bool metal_apple10_64g_fast_enabled() noexcept {
    return metal_apple10_64g_fast_enabled(hw_topo(), metal_autotune_enabled());
}

/// Verified Apple10 >= 64 GiB tier predicate (Pro 16..24c >= 64 GiB and Ultra >= 48c >= 96 GiB;
/// non-Muse only) for zero-copy direct-INT8 MoE gather and direct-INT8 prefill producers
/// (GDN / QSA / ShExp). Honors STRATA_METAL_AUTOTUNE=0 and STRATA_METAL_FORCE_M3=1 rollback;
/// Muse-Glimmer and unmeasured tiers stay byte-identical to baseline.
inline bool metal_a10_direct_i8_prefill_enabled_for(const MetalHwTopo& topo, bool autotune,
                                                    bool force_m3,
                                                    bool is_muse_glimmer = false) noexcept {
    return autotune && !force_m3 && !is_muse_glimmer && is_apple10_verified_tier(topo);
}

/// Verified Apple9 gen 16 <= 18 GiB streaming overlay (8..16 GPU cores, <= 18 GiB host RAM).
/// Unmeasured gen 16 > 18..<= 24 GiB SKUs route to Layer 1 apple9-stream-base without Layer 2 overlays.
inline bool is_apple9_m4_tier(const MetalHwTopo& topo, uint64_t ram_bytes) noexcept {
    return !topo.is_apple10 && !topo.is_apple11 && topo.gpu_gen == 16 &&
           topo.gpu_cores >= 8 && topo.gpu_cores <= 16 &&
           ram_bytes > 0 && ram_bytes <= (uint64_t(18) << 30);
}

inline bool is_apple9_m4_tier(const MetalHwTopo& topo) noexcept {
    return is_apple9_m4_tier(topo, topo.host_ram_bytes);
}

/// Verified Apple9 gen 15 24 GiB streaming overlay (8..10 GPU cores, > 18..<= 24 GiB host RAM).
inline bool is_apple9_m3_24g_tier(const MetalHwTopo& topo, uint64_t ram_bytes) noexcept {
    return !topo.is_apple10 && !topo.is_apple11 && topo.gpu_gen == 15 &&
           topo.gpu_cores >= 8 && topo.gpu_cores <= 10 &&
           ram_bytes > (uint64_t(18) << 30) && ram_bytes <= (uint64_t(24) << 30);
}

inline bool is_apple9_m3_24g_tier(const MetalHwTopo& topo) noexcept {
    return is_apple9_m3_24g_tier(topo, topo.host_ram_bytes);
}

/// Union of hardware-verified Apple9 streaming overlays (gen 16 <= 18 GiB and gen 15 24 GiB).
inline bool is_apple9_verified_tier(const MetalHwTopo& topo, uint64_t ram_bytes) noexcept {
    return is_apple9_m4_tier(topo, ram_bytes) || is_apple9_m3_24g_tier(topo, ram_bytes);
}

inline bool is_apple9_verified_tier(const MetalHwTopo& topo) noexcept {
    return is_apple9_verified_tier(topo, topo.host_ram_bytes);
}

// ---- Chip-agnostic RAM-band classification & verified streaming memory-layer whitelists ----

/// Chip-agnostic host unified-memory band for Metal policy composition.
/// Matches `metal_aimd_is_24gb_band()` in metal_balanced_budget.hpp: kBand24G covers (18, 28] GiB.
enum class MetalRamBand : uint8_t {
    kUnknown = 0,
    kBand16G,
    kBand24G,
    kBand32G,
    kBand64G,
    kBand96GPlus,
};

constexpr MetalRamBand classify_metal_ram_band(uint64_t ram_bytes) noexcept {
    if (ram_bytes == 0) return MetalRamBand::kUnknown;
    if (ram_bytes <= (uint64_t(18) << 30)) return MetalRamBand::kBand16G;
    if (ram_bytes <= (uint64_t(28) << 30)) return MetalRamBand::kBand24G;
    if (ram_bytes < (uint64_t(64) << 30)) return MetalRamBand::kBand32G;
    if (ram_bytes < (uint64_t(96) << 30)) return MetalRamBand::kBand64G;
    return MetalRamBand::kBand96GPlus;
}

/// Hardware-verified 16 GiB-band Metal memory-layer whitelist (strict zero extrapolation).
/// Matches only measured 16 GiB tiers: apple9-m4-16g and apple10-m5-16g.
inline bool is_verified_metal_16g_memory_tier(const MetalHwTopo& topo, uint64_t ram_bytes) noexcept {
    return is_apple9_m4_tier(topo, ram_bytes) || is_apple10_m5_16g_tier(topo, ram_bytes);
}

inline bool is_verified_metal_16g_memory_tier(const MetalHwTopo& topo) noexcept {
    return is_verified_metal_16g_memory_tier(topo, topo.host_ram_bytes);
}

/// Hardware-verified 24 GiB-band Metal closed-loop memory-layer whitelist (strict zero extrapolation).
/// Strictly matches ONLY apple9-m3-24g; never extrapolates to unmeasured 24 GiB SKUs (M4 24 GB,
/// M4 Pro 24 GB, M5 24 GB, M3 Pro 24 GB, M2 24 GB, Apple11 24 GB). Any future 24 GiB SKU validated
/// by real-hardware A-B-A benchmarks can be appended here to inherit the full orthogonal 24 GiB
/// closed-loop memory layer.
inline bool is_verified_metal_24g_memory_tier(const MetalHwTopo& topo, uint64_t ram_bytes) noexcept {
    return is_apple9_m3_24g_tier(topo, ram_bytes);
}

inline bool is_verified_metal_24g_memory_tier(const MetalHwTopo& topo) noexcept {
    return is_verified_metal_24g_memory_tier(topo, topo.host_ram_bytes);
}

/// Shared backend eligibility predicate for graduated Metal 3 (MSL 3.1) `gdn_wy_m3`:
/// eligible on Metal3Simdgroup and on Metal4Mpp strictly on verified Apple9 tiers
/// (`apple9-m4-16g` and `apple9-m3-24g`, where Apple10 Metal 4 `gdn_mpp` is OFF).
/// Strictly false on unmeasured Apple9 tiers, Apple10 under Metal4Mpp, and scalar (`MmBackend::None`).
inline bool metal_gdn_wy_m3_backend_eligible(const MetalHwTopo& topo,
                                             bool m3_backend,
                                             bool m4_backend) noexcept {
    return m3_backend || (m4_backend && is_apple9_verified_tier(topo));
}

/// Tri-state policy resolution for STRATA_METAL_KV_COLD_INTERLEAVE (-1=auto, 0=off, 1=on).
inline bool metal_kv_cold_interleave_policy(int env_tri, bool autotune_on,
                                            const MetalHwTopo& topo,
                                            bool m3_broad_opt = false) noexcept {
    if (env_tri >= 0) return env_tri != 0;
    return autotune_on &&
           (is_apple9_stream_base_tier(topo) || is_apple10_stream_base_tier(topo) ||
            (m3_broad_opt && is_apple7_8_stream_base_tier(topo)));
}

/// Centralized, declarative per-tier defaults for Metal opt-in features.
/// All fields default-initialize to the exact pre-Phase-4 baseline (off / legacy modes).
struct MetalTierDefaults {
    // Zero-VRAM & Load
    bool skip_unused_mmq = false;
    bool qsa_topk_part_release = false;
    bool fast_load_auto = false;
    bool full_graph = false;

    // Apple10 Decode Core (Dense / MoE / GR / Router / Planar)
    bool dense_a10 = false;
    bool dense_a10_pad_arrive = false;
    bool dense_a10_tn32_hoist = false;
    bool dense_a10_fast_math = false;
    int dense_a10_no_sk2_mode = 0;       // 0 = off, 2 = m17
    int dense_a10_q6k_v2_mode = 0;       // 0 = off, 1 = nw4_pipe
    bool dense_a10_bf16 = false;
    bool dense_a10_bf16_k8_r16 = false;
    bool dense_a10_bf16_k8_r32 = false;
    bool dense_a10_tm32_large = false;
    bool dense_a10_simt_k8 = false;
    bool moe_a10_q3 = false;             // STRATA_METAL_MOE_A10_Q3 (Q2_K/IQ2_*/Q3_K/IQ3_*/IQ4_XS decode)
    int a10_small_n_mode = 0;            // 0 = off, 3 = full small-N unlock
    bool step_parallel_wave = false;
    bool widem_verify = false;
    bool gr_a10_v5 = false;
    bool gr_a10_v5_gz2 = false;
    bool gr_a10_pad_arrive = false;
    bool gr_a10_down_inj_simt_k8 = false;
    bool gr_a10_allow_xq = false;
    bool router_a10_v3 = false;
    bool route_desc_v3 = false;
    int planar_q8_k8_mode = 0;           // 0 = kPlanarQ8K8Off, 2 = kPlanarQ8K8Dense
    int planar_q6k_mode = 0;             // 0 = kPlanarQ6KOff, 3 = kPlanarQ6KAll
    bool planar_q6k_tm32_ft1 = false;
    bool df2_head_tile_q6k_n8 = false;
    bool df2_compact_head = false;

    // Apple10 GDN / DF2 / QSA Decode
    int gdn_a10_mode = 1;                // pre-Phase-4 default 1; apple10-64g+ = 2
    bool gdn_commit_v2 = false;
    bool gdn_a10_pad_head_done = false;
    bool gdn_a10_seqs = false;
    bool gdn_a10_tree_adjoint = false;
    bool gdn_a10_seqs_adjoint = false;
    bool gdn_conv_adjoint_fused = false;  // Single-dispatch fused conv+SiLU+L2+gates+adjoint (apple10-64g+ & apple10-ultra-96g+ only)
    bool df2_a10 = false;
    bool df2_q8_v2 = false;
    bool df2_conv_vec = false;
    bool df2_kv_fp16 = false;
    bool qsa_a10_fast = false;
    bool qsa_a10_fexp = false;
    bool qsa_a10_merge_v2 = false;
    bool qsa_topk_decode_par = false;
    bool qsa_decode_shared_pfx = false;
    bool qsa_decode_u16 = false;
    int qsa_seqs_split_boost = 0;        // 0 = off, 1 = auto
    bool qsa_a10_cow = false;

    // Apple10 INT8 / MPP Prefill Suite
    bool prefill_a10 = false;
    bool prefill_gr_f16 = false;         // lossless FP16 GR up+gate-mean Metal 4 MPP (apple9-m4-16g)
    int prefill_a10_moe_mode = 2;        // pre-Phase-4 default 2; apple10-64g+ = 4
    bool gr_prefill_i8 = false;
    bool gr_prefill_i8_v2 = false;
    bool gdn_v2_fp16_out = false;
    bool gdn_wy_v3 = false;
    bool qsa_prefill_v3 = false;
    bool qsa_prefill_v3_fast = false;
    bool qsa_score_v3 = false;
    bool qsa_score_v4 = false;
    bool qsa_score_v3_stream = false;    // Metal 4 uint16 QSA score V3/V4 in attn_stream_qsa (apple9-m4-16g, apple9-m3-24g)
    bool dense_i8_splitk_small_n = false;
    bool df2_ctx_mpp = false;
    bool align_cache_every = false;

    // Apple10 Concurrent Batch DFlash2 + Mini-Tree Suite (Metal-only)
    bool batch_df2 = false;
    bool batch_adapt_budget = false;
    bool batch_df2_adapt_nd = false;
    bool batch_budget_waterfill = false;
    bool radix_tail_mark = false;
    bool prefix_zero_copy = false;
    bool bco_fuse_first_step = false;
    bool bco_df2_taps = false;
    bool pack_head_batch = false;
    bool pack_qsa_par = false;
    bool copy_seq_batch = false;
    bool df2_attn_batch = false;
    bool batch_overlap = false;
    bool batch_mini_tree = false;
    bool batch_tree16_residual = false;
    int batch_tree16_m = 0;              // STRATA_POLY_BATCH_MINI_TREE_M for mode==2 (0 = fallback clamp(16/n_act, 4, 8))
    int batch_tree16_max_n_act = 6;      // max concurrent sequences for auto residual Tree16 (6 preserves legacy opt-in)
    int batch_tree16_xlane_max_m = 0;    // cross-lane fixed-R waterfill max nodes/slot when slot_budget==4 (0 = uniform)
    size_t max_win_graphs = 16;          // step_windows() whole-step ICB LRU capacity (96 on Ultra prevents 19-shape thrash)
    int batch_mini_tree_m = 5;           // pre-Phase-4 default 5; apple10-64g+ = 4
    bool batch_idx_seqs = false;

    // Verified Apple9 M4 <= 24 GiB Streaming & Multi-Concurrency Suite
    bool end_read_swap_reclaim = false;   // STRATA_METAL_END_READ_SWAP_RECLAIM
    bool bell_card_rows = false;          // STRATA_METAL_BELL_CARD_ROWS
    int kv_cold_io_threads = 0;           // STRATA_METAL_KV_COLD_IO_THREADS (0 = legacy workers_)
    bool qsa_hk_qkv_overlap = false;      // STRATA_METAL_QSA_HK_QKV_OVERLAP
    int short_read_no_stage_max = 0;      // STRATA_METAL_SHORT_READ_NO_STAGE_MAX (0 = off)
    bool scratch_sized_regrow = false;    // STRATA_METAL_SCRATCH_SIZED_REGROW
    bool mmq_sized_alloc = false;         // STRATA_METAL_MMQ_SIZED_ALLOC
    int stream_warmup_rounds = 0;         // STRATA_METAL_STREAM_WARMUP_ROUNDS (0 = legacy)
    int partial_auto_window = 0;          // STRATA_METAL_PARTIAL_AUTO_WINDOW (0 = legacy cap 2)
    bool step_bell = false;               // STRATA_METAL_STEP_BELL
    int batch_df2_max_rows = 0;           // STRATA_METAL_BATCH_DF2_MAX_ROWS (0 = uncapped)
    bool df2_q4 = false;                  // STRATA_POLY_DF2_QUANT (false = kQ8_0, true = kQ4_0)
    bool df2_cb_q4 = false;               // STRATA_POLY_DF2_CB_Q4 (false = BF16, true = Q4_0)
    bool end_read_stage_free = false;     // STRATA_METAL_END_READ_STAGE_FREE (bypasses <=18 GiB cap on verified tiers)
    bool end_read_unclamp = false;        // STRATA_METAL_END_READ_UNCLAMP (bypasses <=18 GiB cap on verified tiers)
    bool fast_topp = false;               // STRATA_POLY_FAST_TOPP (Metal tier default)
    bool bco_warm_resume = false;         // STRATA_POLY_BCO_WARM_RESUME (Metal tier default)
    bool grow_fast_load = false;          // STRATA_METAL_GROW_FAST_LOAD (apple9-m4-16g, apple9-m3-24g, apple10-m5-16g, and apple10-64g+)
    bool hk_flat_prefill = false;         // STRATA_METAL_HK_FLAT_PREFILL (apple9-m4-16g, apple9-m3-24g, apple10-m5-16g)
    bool bco_multi_wave = false;          // STRATA_POLY_BCO_MULTI_WAVE (apple9-m4-16g, apple10-m5-16g)
    bool metal_agg_bco = false;           // STRATA_POLY_METAL_AGG_BCO (apple9-m4-16g, apple10-m5-16g)
    bool bco_cold_prefix_split = false;   // STRATA_POLY_BCO_COLD_PREFIX_SPLIT (apple9-m4-16g, apple10-m5-16g, non-Muse default-ON; opt-in on other tiers)
    bool aimd_uma = false;                // STRATA_METAL_AIMD_UMA (apple9-m4-16g, apple9-m3-24g, apple10-m5-16g)
    bool disk_kv_direct_mount = false;    // STRATA_METAL_DISK_KV_DIRECT_MOUNT (apple9-m4-16g, apple9-m3-24g, apple10-m5-16g)
    bool pool_uncached_512 = false;       // auto --pool-uncached --ram-experts-mib 512 (apple10-m5-16g non-Muse only)
    bool batch_mtp_auto = false;          // auto --batch-mtp=auto for --batch 2 (apple10-m5-16g non-Muse only)
    int moe_agg_window = 0;               // STRATA_METAL_MOE_AGG_WINDOW tier default (0 = baseline 8192 / Apple10 high-RAM; apple9-m3-24g = 12288)
    bool auto_ple_direct = false;         // STRATA_PLE_DIRECT (auto --ple-direct for qwen4exp on verified >18 GiB Metal tier: apple9-m3-24g)
    bool ple_global_prefetch = false;     // STRATA_PLE_GLOBAL_PREFETCH (default-ON with --ple-direct on verified >18 GiB Metal tier: apple9-m3-24g)

    // Apple10 Phase 4B Verified Suite (apple10-64g+ and apple10-ultra-96g+)
    bool gr_a10_widem = false;            // STRATA_METAL_GR_A10_WIDEM
    bool gr_a10_sk_fuse = false;          // STRATA_METAL_GR_A10_SK_FUSE
    bool gr_a10_b32 = false;              // STRATA_METAL_GR_A10_B32
    bool dense_a10_b32 = false;           // STRATA_METAL_DENSE_A10_B32
    bool moe_a10_b64 = false;             // STRATA_METAL_MOE_A10_B64
    bool gdn_wy_batch = false;            // STRATA_METAL_GDN_WY_BATCH
    bool bf16_gemv_wide = false;          // STRATA_METAL_BF16_GEMV_WIDE
    bool tree16_overlap = false;          // STRATA_METAL_TREE16_OVERLAP
    bool df2_attn_mpp = false;            // STRATA_METAL_DF2_ATTN_MPP
    bool df2_select_fast = false;         // STRATA_METAL_DF2_SELECT_FAST
    bool df2_batch_a10_mpp = false;       // STRATA_METAL_DF2_BATCH_A10_MPP
    bool qsa_v3_cow = false;              // STRATA_METAL_QSA_V3_COW
    bool qsa_a10_solo_cow = false;        // STRATA_METAL_QSA_A10_SOLO_COW
    bool qsa_tree_shared_pfx = false;     // STRATA_METAL_QSA_TREE_SHARED_PFX
    bool gdn_step_adjoint = false;        // STRATA_METAL_GDN_STEP_ADJOINT
    bool qsa_a10_nvfp4_seqs = false;      // STRATA_METAL_QSA_A10_NVFP4_SEQS
    bool qsa_a10_nvfp4_mpp = false;       // STRATA_METAL_QSA_A10_NVFP4_MPP
    bool qsa_a10_dense_nvfp4 = false;     // Apple10 Split-K dense NVFP4 QSA attend (verified apple10-64g+ & apple10-ultra-96g+ default-ON; gated by STRATA_METAL_AUTOTUNE, STRATA_METAL_FORCE_M3=0, and STRATA_METAL_QSA_A10_FAST)
    bool pack_head_nvfp4 = false;         // STRATA_METAL_PACK_HEAD_NVFP4
    bool pack_head_cow_par = false;       // STRATA_METAL_PACK_HEAD_COW_PAR
    bool copy_seq_df2_batch = false;      // STRATA_METAL_COPY_SEQ_DF2_BATCH
    bool batch_df2_in_prefill = false;    // STRATA_POLY_BATCH_DF2_IN_PREFILL
    bool batch_df2_single_in_prefill = false; // STRATA_POLY_BATCH_DF2_SINGLE_IN_PREFILL
    bool df2_batch_early_commit = false;  // STRATA_METAL_DF2_BATCH_EARLY_COMMIT

    // Apple10 Pro >= 64 GiB Verified Suite (apple10-64g+ only: 16..24c, >= 64 GiB)
    bool moe_slc4_echunk_auto = false;    // STRATA_METAL_MOE_SLC4_ECHUNK (< 96 GiB 24 MiB SLC window)
    int batch_prefill_chunk_burst = 0;    // Auto writing chunk under C>=3 / co_wait prefill bursts (0 = default 2048/512)
    int radix_checkpoints_min = 0;        // Minimum auto --prompt-cache checkpoints when --radix-prefix is on (0 = unchanged)
    bool gr_a10_b32_devlo = false;        // STRATA_METAL_GR_A10_B32_DEVLO
    bool bco_no_split_mark = false;       // STRATA_POLY_BCO_NO_SPLIT_MARK
    bool gr_a10_down_inj_simt_k8_cap8 = false; // cap gr_a10_down_inj_simt_k8 to rows <= 8 on apple10-64g+
    bool serve_warmup_spec = false;       // extended serve warmup (draft + window 4/8) on apple10-64g+
    bool planar_moe_n16 = false;          // STRATA_METAL_PLANAR_MOE_N16 (apple10-64g+ mode=1; apple10-ultra-96g+ mode=2)
    bool planar_moe_n16_midbatch = false; // STRATA_METAL_PLANAR_MOE_N16=2 mid-batch dispatch (apple10-ultra-96g+ only)
    // Apple10 Pro >= 64 GiB Non-Muse Qwen4 Verified Suite (apple10-64g+ only, !is_apple10_ultra_96g_tier, !is_muse_glimmer)
    bool draft_screen = false;            // STRATA_POLY_DRAFT_SCREEN
    bool df2_screen_slice = false;        // Dynamic 2-segment Qwen4 2-bit draft_head_screen_topk slice (apple10-64g+ non-Muse only; +0 switches)
    bool dense_a10_pro_tail = false;      // STRATA_METAL_DENSE_A10_PRO_TAIL
    bool gdn_a10_nax_f32 = false;         // STRATA_METAL_GDN_A10_NAX_F32
    bool gr_a10_sk2_4sg = false;          // STRATA_METAL_GR_A10_SK2_4SG
    bool moe_n16_v2_ind = false;          // Indirect non-persistent planar N=16 MoE V2_s3_ind (+0 switches)
    bool q6n8_smallm = false;             // TileQ6K_N8 small-M (1..8) fast path (+0 switches)

    // Apple10 Phase 4B Ultra-only High-RAM Suite (apple10-ultra-96g+ only: >= 48c, >= 96 GiB)
    bool dense_a10_widem = false;         // STRATA_METAL_DENSE_A10_WIDEM
    bool tree16_adapt = false;            // STRATA_METAL_TREE16_ADAPT
    bool step_r64 = false;                // STRATA_METAL_STEP_R64
    bool step_r256 = false;               // STRATA_METAL_STEP_R256
    bool dense_i8_wcache = false;         // STRATA_METAL_DENSE_I8_WCACHE
    bool dense_i8_r256_opt = false;       // STRATA_METAL_DENSE_I8_R256_OPT
    bool df2_large_m = false;             // STRATA_METAL_DF2_LARGE_M
    bool df2_ring_cache = false;          // STRATA_METAL_DF2_RING_CACHE (apple10-64g+ and apple10-ultra-96g+)
    bool gdn_ro_seqs_p8 = false;          // STRATA_METAL_GDN_RO_SEQS_P8
    bool gdn_lazy_commit = false;         // Lossless FP32 wide-batch (n >= 48, R > 64) fused lazy GDN commit (apple10-ultra-96g+ only)
    bool qsa_score_r256 = false;          // STRATA_METAL_QSA_SCORE_R256
    bool qsa_score_r256_grouped = false;  // STRATA_METAL_QSA_SCORE_R256_GROUPED
    bool df2_attn_1pass = false;          // STRATA_METAL_DF2_ATTN_1PASS
    bool df2_ring_cow = false;            // STRATA_METAL_DF2_RING_COW (apple10-64g+ Muse and apple10-ultra-96g+)
    bool moe_a10_b64_indirect = false;    // STRATA_METAL_MOE_A10_B64_INDIRECT
    bool q6n8_wide_head = false;          // STRATA_METAL_Q6N8_WIDE_HEAD
    bool q6n8_wide_head_r256 = false;     // STRATA_METAL_Q6N8_WIDE_HEAD_R256
    bool df2_head_q6k_n8_wide = false;    // STRATA_METAL_DF2_HEAD_Q6K_N8_WIDE
    bool moe_gu_f16_tn16 = false;         // STRATA_METAL_MOE_GU_F16_TN16
    bool moe_gu_f16_k256 = false;         // STRATA_METAL_MOE_GU_F16_K256
    bool dense_a10_b64 = false;           // STRATA_METAL_DENSE_A10_B64
    bool gr_a10_b32_r127 = false;         // STRATA_METAL_GR_A10_B32_R127
    bool qsa_a10_q8_mpp = false;          // STRATA_METAL_QSA_A10_Q8_MPP
    bool df2_large_m_sk = false;          // STRATA_METAL_DF2_LARGE_M_SK
    bool df2_topk_vec4 = false;           // STRATA_METAL_DF2_TOPK_VEC4
    int a10_serial_fuse_auto_mask = 0;    // STRATA_METAL_A10_SERIAL_FUSE (bit 0=qsa, bit 1=gdn; never gr)
    int a10_serial_fuse_auto_min_rows = 0;// row threshold for auto serial fuse (32 on Ultra; 0 = none)
    int a10_serial_fuse_qsa_auto_min_rows = 0;// QSA-only row threshold for auto serial fuse (16 on Ultra; 0 = follow a10_serial_fuse_auto_min_rows)
    bool a10_1pass_fuse = false;          // STRATA_METAL_A10_1PASS_FUSE
    bool qsa_nvfp4_pfx_f16 = false;       // STRATA_METAL_QSA_NVFP4_PFX_F16
    bool gpu_topk = false;                // STRATA_POLY_GPU_TOPK
    bool metal_kv_cow = false;            // STRATA_METAL_KV_COW (verified apple10-64g+ & apple10-ultra-96g+ default-ON)
    bool df2_causal_trim_blk = false;     // STRATA_METAL_DF2_CAUSAL_TRIM_BLK
    bool solo_tree16_residual = false;    // STRATA_METAL_TREE_VERIFY=2 (solo residual Tree16-Leviathan)
    bool want_leviathan = false;          // STRATA_POLY_LEVIATHAN
    float batch_draw_temp_scale = 0.0f;   // default draw_temp_scale for batch Leviathan/Tree16 (0.0f = baseline 0.4f)
    bool bco_in_pass_mark = false;        // STRATA_POLY_IN_PASS_MARK=2 (BCO in-pass mark single-pack merge)
    bool coalesce_wait_wake = false;      // STRATA_COALESCE_WAIT_WAKE (via INFO coalesce_wait_wake_auto=1)
    int coalesce_wait_ms_auto = 0;        // STRATA_COALESCE_WAIT_MS auto default (via INFO coalesce_wait_ms_auto=<ms>)
    bool shared_prefix_preindex = false;  // STRATA_SHARED_PREFIX_PREINDEX (via INFO shared_prefix_preindex_auto=1)
    bool df2_planar_q8_k8 = false;        // STRATA_METAL_DF2_PLANAR_Q8_K8 (apple10-64g+ (non-Muse) and apple10-ultra-96g+)
    bool ul_prefill_drain_decode = false; // Bounded drain-decode-first interleave for ultra-long prefill (apple10-64g+ (non-Muse) and apple10-ultra-96g+)
    int ul_prefill_wave_slots = 1;        // Micro-wave batch size for UL prefill drain (4 on apple10-ultra-96g+ only; 1 = off)
    bool uma_active_kv_reclaim = false;   // High-RAM UMA active finished-slot KV shrink & anti-swap guard (apple10-ultra-96g+ only)
    float linear_guess_unmeasured = 0.0f; // Guesses::wants() unmeasured marginal slope (0.0f = baseline 0.35)
    float linear_guess_clamp_lo = 0.0f;   // Guesses::wants() measured slope lower clamp (0.0f = baseline 0.20)
    bool qsa_decode_v4 = false;           // Apple10 Ultra QSA Decode V4 (CoW split-K V4 + Solo Dense Tree16 s_lut split; apple10-ultra-96g+ only)
    bool qsa_solo_nvfp4_v4 = false;       // Apple10 Ultra solo sparse NVFP4 QSA V4 MPP + fused FP16 wo_xh (apple10-ultra-96g+ only)
    bool verify_cb_chunk = false;         // Front-loaded geometric verify CB chunking & async batch DF2 graph eviction (apple10-ultra-96g+ only)
    bool df2_head_slice_2seg = false;     // Dynamic 2-segment contiguous-offset Qwen4 DF2 LM head slice (apple10-ultra-96g+ non-Muse only; +0 switches)

    // Pure Metal 3 (MSL 3.1) Compute Opt-ins
    bool m3_bf16_f16 = false;             // STRATA_METAL_M3_BF16_F16 (pure MSL 3.1 simdgroup_half8x8 F16_BF16 GEMM)
    bool gdn_wy_m3 = false;               // STRATA_METAL_GDN_WY_M3 (pure MSL 3.1 simdgroup_half8x8 chunkwise WY GDN prefill)
    bool qsa_score_m3_u16 = false;        // STRATA_METAL_QSA_SCORE_M3_U16 (pure MSL 3.1 32x32 uint16 QSA score; apple9-m4-16g, apple9-m3-24g)
    bool m3_ops_opt = false;              // STRATA_METAL_M3_OPS_OPT (apple9-m3-24g)
    bool df2_q4_mma32_r16 = false;        // Pure MSL 3.1 16-col 256-K planar Q4_0 MMA (apple9-m3-24g only; +0 switches)
    bool lowbit_mma256 = false;           // Pure Metal 3 mma256[_32] for 7 low-bit formats (Q2_K/Q3_K/IQ2_*/IQ1_*; apple9-m3-24g only)
    bool iq3_mma = false;                 // STRATA_METAL_IQ3_MMA (lossless pure Metal 3 IQ3_XXS/IQ3_S MMA decode; apple9-m3-24g & Apple10 >=16c)
    // Apple10 Ultra verified causal pre-sampling waterfill (strictly apple10-ultra-96g+ only)
    bool batch_lev_causal_wf = false;     // STRATA_POLY_BATCH_BUDGET_WATERFILL=2|causal (causal pre-sampling waterfill)

    // Muse-Glimmer-1.5-30B verified Metal defaults (strictly is_muse_glimmer only:
    // all 15 Muse defaults ON + prefill_a10=false on verified apple10-64g+ and apple10-ultra-96g+;
    // non-Muse models and unmeasured tiers remain untouched)
    bool muse_q4k_mpp = false;            // Muse Q4_K MPP hoist
    bool muse_q4k_m5u = false;            // Muse Q4_K M5U decode
    bool muse_q4k_wide = false;           // Muse Q4_K wide GEMM
    bool muse_attn_batch = false;         // Muse batched attention
    bool muse_kv_cow = false;             // Muse 2-seg KV CoW
    bool muse_batch_df2 = false;          // Muse batched DFlash2
    int muse_batch_df2_max_c = 0;         // Muse batch DFlash2 max active seqs (0 = default 8; 16 on apple10-ultra-96g+ only)
    int muse_batch_df2_max_r = 0;         // Muse batch DFlash2 max verify rows (0 = default 64; 32 on apple10-ultra-96g+ only)
    bool df2_a10_q4 = false;              // Apple10 Q4_0 DFlash2 GEMM
    bool muse_df2_q4 = false;             // Muse-only default WeightQuant::kQ4_0 (keeps Qwen4 d.df2_q4 unchanged)
    bool fp16_slice_gemm = false;         // Muse FP16 slice GEMM
    bool flash128_gqa_dkv = false;        // Muse Flash128 GQA dKV attention
    bool attn_q8_mpp = false;             // Muse Q8_0 MPP attention
    bool bco_prefix_restore = false;      // BCO prefix restore
    bool coalesce_warm_unread = false;    // Coalesce warm unread
    bool coalesce_shared_prefix = false;  // Coalesce shared prefix
    bool muse_pack_prefill = false;       // Muse packed prefill

    // Muse-Glimmer-1.5-30B Ultra-only verified Metal defaults (strictly is_muse_glimmer && is_apple10_ultra_96g_tier)
    bool muse_planar_q4k_n16 = false;       // Muse planar Q4_K N=16
    bool muse_planar_q4k_n16_head = false;  // Muse planar Q4_K N=16 head
    bool muse_attn_batch_devq = false;      // Muse batched attention dev-Q
    bool muse_q4k_w4 = false;               // Muse Wave 4 Q4_K TileQ4K_N16 GEMM & fused GU+SwiGLU
    bool df2_b16_adapt = false;             // DFlash2 B=16 adaptive dispatch
    int df2_q4_occ_route = 0;               // DFlash2 Q4 occupancy routing (0=off, 2=strict 4*cores)
    bool df2_batch_b_eff = false;           // DFlash2 batch B_eff routing
    bool muse_co_df2 = false;               // Metal co-read DF2 tap capture & df2_step_capture_
};

/// Register or update `owner` on the mutex-protected MuseGlimmer model-owner stack
/// and publish the stack top to metal_muse_glimmer_active().
void register_metal_muse_glimmer_owner(const void* owner, bool is_muse) noexcept;

/// Remove `owner` from the MuseGlimmer model-owner stack (reverting to previous owner or false).
void unregister_metal_muse_glimmer_owner(const void* owner) noexcept;

/// Lookup `owner`'s registered flag on the MuseGlimmer owner stack; returns false if not registered.
bool find_metal_muse_glimmer_owner(const void* owner, bool& out) noexcept;

/// True iff test override is 1, or test override is -1 and the owner stack top is MuseGlimmer.
bool metal_muse_glimmer_active() noexcept;

inline bool metal_large_prompt_batch_scratch_enabled() noexcept {
    return metal_large_prompt_batch_scratch_enabled(
        hw_topo(), metal_autotune_enabled(), metal_force_m3_enabled(),
        metal_muse_glimmer_active());
}

/// Test-only runtime override for metal_muse_glimmer_active(): -1 = owner stack, 0 = false, 1 = true.
void set_metal_muse_glimmer_override_for_test(int mode) noexcept;

/// Resolve tier defaults for a given hardware topology, autotune state, broad Metal 3 opt-in, and model scope.
/// `is_muse_glimmer` defaults to false so non-matching models and 3-arg callers see all Muse fields strictly OFF.
MetalTierDefaults metal_tier_defaults(const MetalHwTopo& topo, bool autotune, bool m3_broad_opt,
                                      bool is_muse_glimmer = false) noexcept;

/// Resolve tier defaults for a given hardware topology and autotune state (pure 0-env default: m3_broad_opt = false, is_muse_glimmer = false).
MetalTierDefaults metal_tier_defaults(const MetalHwTopo& topo, bool autotune) noexcept;

/// Resolve tier defaults dynamically for the active hw_topo(), metal_autotune_enabled(), and metal_m3_broad_opt_enabled().
MetalTierDefaults metal_tier_defaults_now() noexcept;

/// Tri-state policy resolution for STRATA_METAL_DISK_KV_DIRECT_MOUNT (-1=auto, 0=off, 1=on).
/// Explicit env overrides tier default; autotune=false forces OFF when env is unset; otherwise
/// follows MetalTierDefaults::disk_kv_direct_mount (apple9-m4-16g, apple9-m3-24g, apple10-m5-16g).
bool metal_disk_kv_direct_mount_policy(int env_override, bool autotune_enabled,
                                       const MetalHwTopo& topo, bool m3_broad_opt = false) noexcept;

/// Resolve Metal STRATA_POLY_BCO_WARM_RESUME for a raw env value: explicit env > metal_tier_defaults_now().bco_warm_resume.
inline bool metal_bco_warm_resume_enabled_for_env(const char* raw) noexcept {
    return resolve_metal_bool_override(parse_optional_bool_str(raw), metal_tier_defaults_now().bco_warm_resume);
}

/// Pure tri-state resolver for STRATA_POLY_BCO_COLD_PREFIX_SPLIT:
/// Trims ASCII whitespace (matching parse_bco_cold_prefix_split_env); explicit ASCII case-insensitive
/// "1"/"true"/"yes"/"on" -> true, "0"/"false"/"no"/"off" -> false; unset, empty/whitespace-only,
/// or unrecognized tokens fall back to `defaults.bco_cold_prefix_split`.
inline bool metal_bco_cold_prefix_split_enabled_for_env(const char* env_raw,
                                                        const MetalTierDefaults& defaults) noexcept {
    if (!env_raw) return defaults.bco_cold_prefix_split;
    auto is_ws = [](unsigned char ch) noexcept {
        return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f';
    };
    const char* p = env_raw;
    while (*p && is_ws(static_cast<unsigned char>(*p))) ++p;
    const char* end = p;
    while (*end) ++end;
    while (end > p && is_ws(static_cast<unsigned char>(end[-1]))) --end;
    const size_t n = static_cast<size_t>(end - p);
    if (n == 0 || n > 5) return defaults.bco_cold_prefix_split;
    auto eq = [&](const char* lit) noexcept {
        for (size_t i = 0; i < n; ++i) {
            unsigned char a = static_cast<unsigned char>(p[i]);
            unsigned char b = static_cast<unsigned char>(lit[i]);
            if (b == 0) return false;
            if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
            if (a != b) return false;
        }
        return lit[n] == 0;
    };
    if (eq("1") || eq("true") || eq("yes") || eq("on")) return true;
    if (eq("0") || eq("false") || eq("no") || eq("off")) return false;
    return defaults.bco_cold_prefix_split;
}

/// Human-readable tier profile label: "off", "apple10-ultra-96g+", "apple10-64g+", "apple10-base-64g+",
/// "apple10-m5-16g", "apple10-stream-base", "apple9-m4-16g", "apple9-m3-24g", "apple9-stream-base",
/// "apple9-base", "m3-broad-highram", "m3-broad-stream", "m3-broad-base", or "baseline".
const char* metal_tier_profile_name(const MetalHwTopo& topo, bool autotune, bool m3_broad_opt) noexcept;

const char* metal_tier_profile_name(const MetalHwTopo& topo, bool autotune) noexcept;

/// Comma-separated list of precision/quantization-affecting tier defaults enabled in `d`
/// (empty string when none are enabled). Pure/deterministic helper for unit tests.
std::string format_metal_tier_precision_flags(const MetalTierDefaults& d);

/// Effective precision/quantization-affecting tier defaults after applying `metal_optimize`,
/// `force_m3` (STRATA_METAL_FORCE_M3=1 disables Metal 4 / Apple10 MPP paths), `m3_backend`
/// (Metal3Simdgroup matrix backend active), and explicit per-flag environment overrides.
std::string format_effective_metal_precision_flags(const MetalTierDefaults& d,
                                                   bool metal_optimize = true,
                                                   bool force_m3 = false,
                                                   bool m3_backend = false);

/// Unified Metal STRATA_POLY_BATCH_DF2 resolver: explicit env > metal_tier_defaults_now().batch_df2.
bool metal_batch_df2_enabled() noexcept;

/// Metal tier default for STRATA_POLY_DRAFT_SCREEN (!metal_force_m3_enabled() && metal_tier_defaults_now().draft_screen).
bool metal_draft_screen_tier_default() noexcept;

/// Metal tier default writing chunk under C>=3 / co_wait prefill bursts (0 = unchanged).
int metal_batch_prefill_chunk_burst() noexcept;

/// Bounded drain-decode-first interleave policy for ultra-long prefill (strictly apple10-64g+ (non-Muse) and apple10-ultra-96g+ under autotune && !FORCE_M3).
bool metal_ul_prefill_drain_decode_enabled() noexcept;

/// Micro-wave batch size for ultra-long prefill drain (4 strictly on apple10-ultra-96g+ under autotune && !FORCE_M3; 1 = off).
int metal_ul_prefill_wave_slots() noexcept;

/// Active high-RAM Metal UMA KV reclaim guard (strictly apple10-ultra-96g+ under autotune and !FORCE_M3).
bool metal_uma_active_kv_reclaim_enabled() noexcept;

/// Same as metal_uma_active_kv_reclaim_enabled(), also validating `ram_bytes` against the >= 96 GiB tier floor.
bool metal_uma_active_kv_reclaim_enabled_for_ram(uint64_t ram_bytes) noexcept;

/// Active Metal tier defaults for linear Guesses::wants()/takes() slope bounds.
/// Returns true and writes positive (unmeasured, clamp_lo) strictly on apple10-ultra-96g+ under autotune
/// and !FORCE_M3; otherwise writes (0.0, 0.0) and returns false.
bool metal_linear_guess_slope_defaults(double& unmeasured, double& clamp_lo) noexcept;

/// Apple10 Ultra QSA Decode V4 policy (strictly apple10-ultra-96g+ under autotune && !FORCE_M3; +0 env switches).
bool metal_qsa_decode_v4_enabled() noexcept;

/// Test-only runtime override for metal_qsa_decode_v4_enabled(): -1 = tier policy, 0 = force OFF, 1 = force ON.
void set_metal_qsa_decode_v4_override_for_test(int mode) noexcept;

/// Front-loaded geometric verify CB submit schedule (`rel = il - lo_`) for Apple10 Ultra.
/// Keeps CB 0 to a single layer (`rel == 1`) so the GPU starts immediately while subsequent
/// ICB segments complete `useResource` registration behind GPU execution. Bounded to 4
/// boundaries (`{1, 6, 16, 28}`) on full-depth spans (`span >= 32`) and decode verify
/// batches `n in [1, 256]`.
inline bool metal_verify_cb_should_submit(bool enabled, int rel, int span, int n) noexcept {
    if (!enabled || n <= 0 || n > 256 || span < 32 || rel <= 0 || rel >= span) return false;
    return rel == 1 || rel == 6 || rel == 16 || rel == 28;
}

/// Dynamic runtime gate for Apple10 Ultra verify CB chunking & async batch DF2 graph eviction:
/// requires `metal_tier_defaults_now().verify_cb_chunk` and `!metal_force_m3_enabled()`.
inline bool metal_verify_cb_chunk_enabled() noexcept {
    return !metal_force_m3_enabled() && metal_tier_defaults_now().verify_cb_chunk;
}

/// Resolved Metal CLI defaults for Leviathan and DFlash2 batch draw temperature scale.
struct MetalCliSpecDefaults {
    bool want_leviathan = false;
    float draw_temp_scale = 0.4f;
    bool draw_temp_explicit = false;
};

/// Pure precedence resolver for Metal CLI Leviathan and draw_temp_scale:
/// - `lev_env`: tri-state (-1 unset, 0 explicit off, 1 explicit on)
/// - `stoch_mtp_forces_lev`: true when STRATA_POLY_STOCHASTIC_MTP was explicitly set & truthy
/// - `tree_verify_residual_active`: true when resolve_metal_tree_verify_mode() == kResidual
/// - `draw_temp_env_present`: true when STRATA_POLY_DRAW_TEMP was set non-empty
/// - `draw_temp_env_valid`: true when STRATA_POLY_DRAW_TEMP parsed to finite >= 0 (value in `draw_temp_env_val`)
/// - `force_m3`: metal_force_m3_enabled()
/// - `td`: metal_tier_defaults_now()
inline MetalCliSpecDefaults resolve_metal_cli_spec_defaults(
    int lev_env, bool stoch_mtp_forces_lev, bool tree_verify_residual_active,
    bool draw_temp_env_present, bool draw_temp_env_valid, float draw_temp_env_val,
    bool force_m3, const MetalTierDefaults& td) noexcept {
    MetalCliSpecDefaults r{};
    r.want_leviathan = (lev_env == 1) || stoch_mtp_forces_lev;
    if (lev_env != 0 && (tree_verify_residual_active || (!force_m3 && td.want_leviathan))) {
        r.want_leviathan = true;
    }
    if (draw_temp_env_valid) {
        r.draw_temp_scale = draw_temp_env_val;
        r.draw_temp_explicit = true;
    } else if (!draw_temp_env_present && !force_m3 && td.batch_draw_temp_scale > 0.0f) {
        r.draw_temp_scale = td.batch_draw_temp_scale;
        r.draw_temp_explicit = false;
    }
    return r;
}

/// Format active Metal tier auto-coalesce / preindex INFO flags (empty when STRATA_METAL_FORCE_M3=1).
std::string format_metal_info_auto_flags();

/// Emit active Metal tier auto-coalesce / preindex INFO flags to stdout (no-op when STRATA_METAL_FORCE_M3=1).
void print_metal_info_auto_flags() noexcept;

/// Print one concise startup topology summary line (and active autotune precision flags) to stderr.
void log_metal_hw_topo(bool metal_optimize = true);

// ---- Pure closed-form occupancy scaling equations (parameterized by physical GPU core count) ----

inline uint64_t topo_nr4_min(int gpu_cores) noexcept {
    return std::max<uint64_t>(2048ULL, uint64_t(std::max(gpu_cores, 1)) * 128ULL);
}

inline uint32_t topo_mma256_nt2_min_no(int gpu_cores) noexcept {
    return std::max<uint32_t>(2048u, uint32_t(std::max(gpu_cores, 1)) * 128u);
}

inline uint32_t topo_mma256_nt1_min_no(int gpu_cores) noexcept {
    return std::max<uint32_t>(2048u, uint32_t(std::max(gpu_cores, 1)) * 64u);
}

inline uint32_t topo_fast_mulr2_min_no(int gpu_cores) noexcept {
    return gpu_cores >= 32 ? uint32_t(gpu_cores) * 32u : 0u;
}

inline uint64_t topo_gemm_min_tgs(int gpu_cores) noexcept {
    return std::max<uint64_t>(16ULL, uint64_t(std::max(gpu_cores, 1)) * 2ULL);
}

inline int topo_default_prompt_batch(const MetalHwTopo& topo,
                                     bool is_muse_glimmer = false) noexcept {
    if (!is_muse_glimmer && is_apple10_ultra_192g_tier(topo)) return 16384;
    return (is_apple10_gen17(topo) && topo.host_ram_bytes >= (uint64_t(64) << 30)) ? 4096 : 1024;
}

/// Pure policy resolver for tier-graduated 1-step `--batch-mtp auto` enablement on Metal:
/// strictly verified for `batch == 2` only (zero extrapolation to `batch == 1` or `batch >= 3`),
/// when `--batch-mtp` / `STRATA_BATCH_MTP` was not explicitly configured, the active tier enables
/// `batch_mtp_auto`, drafting is enabled, chained batch MTP (`STRATA_METAL_BATCH_MTP_K >= 2`) is off,
/// and none of the fail-closed exclusions apply.
inline constexpr bool should_metal_auto_enable_batch_mtp(bool explicit_mode, bool tier_batch_mtp_auto,
                                                         bool draft_enabled,
                                                         bool has_active_external_drafter,
                                                         bool has_loop_adapter, bool split, bool dump,
                                                         bool basinkv, int batch,
                                                         bool batch_mtp_chain_off) noexcept {
    return !explicit_mode && tier_batch_mtp_auto && draft_enabled && batch == 2 && !split && !dump &&
           !basinkv && !has_active_external_drafter && !has_loop_adapter && batch_mtp_chain_off;
}

/// Pure policy resolver for partial-cache `--batch-mtp auto` hard preconditions in Engine::should_draft_step():
/// - Non-graduated tiers (`!tier_batch_mtp_auto`): requires `defer_rank >= 0` and
///   `0 < active_seqs <= max(1, opt_max_seqs)` (baseline behavior).
/// - Graduated tier (`tier_batch_mtp_auto == true`, apple10-m5-16g non-Muse): bypasses `defer_rank >= 0`
///   and caps default (non-explicit) concurrency at `min(max(1, opt_max_seqs), 2)`.
inline constexpr bool resolve_metal_partial_batch_mtp_gate(int active_seqs, int defer_rank,
                                                           int opt_max_seqs, bool opt_max_seqs_explicit,
                                                           bool tier_batch_mtp_auto) noexcept {
    const int max_seqs = opt_max_seqs > 1 ? opt_max_seqs : 1;
    if (!tier_batch_mtp_auto) {
        return defer_rank >= 0 && active_seqs > 0 && active_seqs <= max_seqs;
    }
    const int eff_max = opt_max_seqs_explicit ? max_seqs : (max_seqs < 2 ? max_seqs : 2);
    return active_seqs > 0 && active_seqs <= eff_max;
}

}  // namespace strata::poly::metal_detail

namespace strata::poly {

/// Single centralized Metal resolver for STRATA_METAL_MAX_WIN_GRAPHS: explicit env (> 0) >
/// (!STRATA_METAL_FORCE_M3 && allow_tier_promo && metal_batch_mini_tree_mode() == 2
///      ? metal_tier_defaults_now().max_win_graphs : 16).
size_t metal_max_win_graphs(bool allow_tier_promo = true) noexcept;

/// Test override for STRATA_METAL_MAX_WIN_GRAPHS: -1 = cached process env / tier default,
/// 0 = pretend env unset (test tier default cleanly), > 0 = force explicit cap.
void metal_max_win_graphs_set_override_for_test(int n) noexcept;

}  // namespace strata::poly
