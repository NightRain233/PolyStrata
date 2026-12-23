// metal/src/poly/hw_topo.hpp - Apple Silicon Metal physical topology probe (IOKit AGXAccelerator),
// closed-form occupancy scaling equations, and STRATA_METAL_AUTOTUNE escape hatch.
#pragma once

#include <algorithm>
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

/// Unified master prefill-fusion switch (STRATA_METAL_PREFILL_FUSE): explicit env > metal_autotune_enabled().
bool metal_prefill_fuse_enabled() noexcept;

/// Default MPP policy. Dispatch also requires a successful cooperative layout probe.
bool auto_moe_mpp(const MetalHwTopo& topo, bool optimize) noexcept;

/// Verified Apple9 M4 hardware tier (gpu_gen >= 16, 8..16 GPU cores, <= 24 GiB host RAM).
inline bool is_apple9_m4_tier(const MetalHwTopo& topo) noexcept {
    const uint64_t ram_bytes = topo.host_ram_bytes;
    return !topo.is_apple10 && topo.gpu_gen >= 16 &&
           topo.gpu_cores >= 8 && topo.gpu_cores <= 16 &&
           ram_bytes > 0 && ram_bytes <= (uint64_t(24) << 30);
}

/// Tri-state policy resolution for STRATA_METAL_KV_COLD_INTERLEAVE (-1=auto, 0=off, 1=on).
inline bool metal_kv_cold_interleave_policy(int env_tri, bool autotune_on,
                                            const MetalHwTopo& topo) noexcept {
    if (env_tri >= 0) return env_tri != 0;
    return autotune_on && is_apple9_m4_tier(topo);
}

/// Print one concise startup topology summary line to stderr.
void log_metal_hw_topo();

// ---- Pure closed-form occupancy scaling equations (parameterized by physical GPU core count) ----

inline uint64_t topo_nr4_min(int gpu_cores) noexcept {
    return std::max<uint64_t>(2048ULL, uint64_t(std::max(gpu_cores, 1)) * 128ULL);
}

inline uint64_t topo_planar_q8_nr4_min(int gpu_cores) noexcept {
    return std::max<uint64_t>(512ULL, uint64_t(std::max(gpu_cores, 1)) * 64ULL);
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

inline int topo_default_prompt_batch(const MetalHwTopo& topo) noexcept {
    return (topo.is_apple10 && topo.host_ram_bytes >= (uint64_t(64) << 30)) ? 4096 : 1024;
}

}  // namespace strata::poly::metal_detail
