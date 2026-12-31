// src/poly/auto_profile.hpp - Opt-in `--auto-profile <name>` policy module for `strata-poly`.
//
// Pure, unit-testable C++20 policy header with zero GPU dependencies.
// When `--auto-profile` is omitted, no function here runs and all existing CLI defaults remain byte-identical.
// Explicitly passed CLI flags (and explicit env overrides like STRATA_PLE_DIRECT) always take precedence.
#pragma once

#include "model_probe.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifdef far
#undef far
#endif
#ifdef near
#undef near
#endif
#elif defined(__linux__)
#include <sys/sysinfo.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace strata::poly {

// Integer mirrors of `KvFmt` in `engine.hpp` (verified via static_assert in main.cpp) so pure host unit
// tests can validate auto-profile policies without pulling in GPU/engine headers.
inline constexpr int kAutoProfileKvAuto = -1;
inline constexpr int kAutoProfileKvFp16 = 0;
inline constexpr int kAutoProfileKvQ8_0 = 1;
inline constexpr int kAutoProfileKvInt8 = 2;
inline constexpr int kAutoProfileKvInt8K = 3;
inline constexpr int kAutoProfileKvQ4_0 = 4;
inline constexpr int kAutoProfileKvFp8 = 5;
inline constexpr int kAutoProfileKvNvfp4 = 6;
inline constexpr int kAutoProfileKvK8V4 = 7;

inline const char* auto_profile_kv_name(int kv_fmt) noexcept {
    switch (kv_fmt) {
        case kAutoProfileKvFp16: return "fp16";
        case kAutoProfileKvQ8_0: return "q8_0";
        case kAutoProfileKvInt8: return "int8";
        case kAutoProfileKvInt8K: return "int8k";
        case kAutoProfileKvQ4_0: return "q4_0";
        case kAutoProfileKvFp8: return "fp8";
        case kAutoProfileKvNvfp4: return "nvfp4";
        case kAutoProfileKvK8V4: return "k8v4";
        default: return "auto";
    }
}

inline bool is_known_auto_profile(const std::string& name) noexcept {
    return name == "linger";
}

/// Lightweight host physical RAM query (no GPU calls; cross-platform macOS/Linux/Windows).
inline uint64_t probe_host_total_ram_bytes() noexcept {
#if defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return static_cast<uint64_t>(st.ullTotalPhys);
    return 0;
#elif defined(__linux__)
    struct sysinfo si{};
    if (sysinfo(&si) == 0) {
        return static_cast<uint64_t>(si.totalram) * static_cast<uint64_t>(si.mem_unit);
    }
    return 0;
#elif defined(__APPLE__)
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && len == sizeof(mem)) return mem;
    return 0;
#else
    return 0;
#endif
}

struct AutoProfileHostInfo {
    std::string backend;            // "metal", "cuda", "hip", "sycl", "cpu"
    bool is_windows = false;
    uint64_t total_ram_bytes = 0;
    uint64_t avail_ram_bytes = 0;
    uint64_t total_vram_bytes = 0;  // 0 on unified memory or when unknown
    uint64_t free_vram_bytes = 0;   // 0 on unified memory or when unknown
};

struct AutoProfileExplicitFlags {
    bool kv_explicit = false;
    bool metal_memory_explicit = false;
    bool ple_direct_explicit = false;
    bool vram_reserve_explicit = false;
    bool ram_experts_explicit = false;
};

struct AutoProfileOptions {
    // Tunable fields (mirrored to/from engine Options in main.cpp):
    bool metal_balanced = true;
    int kv_format = kAutoProfileKvFp16;
    int ple_direct = 0;
    int vram_reserve_mib = -1;
    int64_t ram_experts_mib = -2;
    // Read-only context from CLI:
    int batch = 0;
    bool basinkv = false;
    bool kv_grow = true;
    int kv_block_cache = 0;
};

struct AutoProfileDecision {
    bool ok = true;
    bool applied = false;
    std::string error;
    std::vector<std::string> notes;
};

inline bool probe_supports_kv_format(const ModelProbeResult& probe, const char* fmt) noexcept {
    for (const auto& s : probe.supported_kv_formats) {
        if (s == fmt) return true;
    }
    return false;
}

/// Select a safe, legal KV cache format for `--auto-profile linger` that never violates
/// `Engine::open()` or architecture-specific restrictions (including multi-slot `--batch`, `--basinkv`, and SYCL).
inline int select_linger_kv_format(const ModelProbeResult& probe, int batch, bool basinkv,
                                   const std::string& backend_override = {}) noexcept {
    if (basinkv) return kAutoProfileKvFp16;
    const std::string& be = backend_override.empty() ? probe.backend : backend_override;
    if (be == "sycl") return kAutoProfileKvFp16;

    const std::string& arch = probe.arch;
    const bool is_inkling = (arch == "inkling2_loop" || arch == "inkling2");
    if (is_inkling) {
        // Inkling 2 multi-slot (`--batch > 0`) drops --batch under q8_0/q4_0; keep fp16 for multi-slot.
        if (batch > 0) return kAutoProfileKvFp16;
        return probe_supports_kv_format(probe, "q8_0") ? kAutoProfileKvQ8_0 : kAutoProfileKvFp16;
    }

    if (arch == "gemma4") {
        // Gemma 4 rejects q8_0; fp16 is universally legal across all head dimensions and backends.
        return kAutoProfileKvFp16;
    }

    if (arch == "qwen4exp" || arch == "qwen35moe" || arch == "clover_moe" ||
        arch == "muse-glimmer" || arch == "muse_glimmer" ||
        arch == "kolibri1" || arch == "flint" || arch == "lfm2moe" ||
        arch == "nemochonk" || arch == "laguna") {
        return probe_supports_kv_format(probe, "q8_0") ? kAutoProfileKvQ8_0 : kAutoProfileKvFp16;
    }

    // glm5-next, glm5next, deepseek4, qwen3next, or unknown: fp16 only.
    return kAutoProfileKvFp16;
}

/// Apply an opt-in `--auto-profile <name>` to `opt`.
/// - When `profile_name` is empty, does nothing and returns `{ok=true, applied=false}`.
/// - When `profile_name` is unknown, leaves `opt` untouched and returns `{ok=false, error=...}`.
/// - Explicit flags in `explicit_flags` are never overwritten.
inline AutoProfileDecision apply_auto_profile(const std::string& profile_name,
                                              const ModelProbeResult& probe,
                                              const AutoProfileHostInfo& host,
                                              const AutoProfileExplicitFlags& explicit_flags,
                                              AutoProfileOptions& opt) {
    AutoProfileDecision dec;
    if (profile_name.empty()) {
        dec.ok = true;
        dec.applied = false;
        return dec;
    }
    if (!is_known_auto_profile(profile_name)) {
        dec.ok = false;
        dec.applied = false;
        dec.error = "unknown --auto-profile '" + profile_name + "' (supported: linger)";
        return dec;
    }

    dec.ok = true;
    dec.applied = true;

    constexpr uint64_t k4GiB = uint64_t(4) << 30;
    constexpr uint64_t k24GiB = uint64_t(24) << 30;
    constexpr uint64_t k256MiB = uint64_t(256) << 20;

    const std::string& backend = host.backend.empty() ? probe.backend : host.backend;

    if (backend == "metal") {
        if (!explicit_flags.metal_memory_explicit) {
            opt.metal_balanced = true;
            dec.notes.push_back("metal-memory=balanced");
        }
        if (!explicit_flags.kv_explicit && !opt.basinkv) {
            opt.kv_format = select_linger_kv_format(probe, opt.batch, opt.basinkv, backend);
            dec.notes.push_back(std::string("kv=") + auto_profile_kv_name(opt.kv_format));
        }
        if (!explicit_flags.ple_direct_explicit && probe.arch == "qwen4exp" && probe.ple_bytes > 0) {
            const bool small_unified = (host.total_ram_bytes > 0 && host.total_ram_bytes <= k24GiB);
            const bool tight_avail =
                (host.avail_ram_bytes > 0 &&
                 host.avail_ram_bytes < probe_sat_add_u64(probe.total_file_bytes, k4GiB));
            if (small_unified || tight_avail) {
                opt.ple_direct = 1;
                dec.notes.push_back("ple-direct=1");
            }
        }
        return dec;
    }

    if (backend == "cuda") {
        if (!explicit_flags.kv_explicit && !opt.basinkv) {
            opt.kv_format = select_linger_kv_format(probe, opt.batch, opt.basinkv, backend);
            dec.notes.push_back(std::string("kv=") + auto_profile_kv_name(opt.kv_format));
        }

        const uint64_t eff_ram = host.avail_ram_bytes > 0 ? host.avail_ram_bytes : host.total_ram_bytes;
        const bool ram_tight =
            (eff_ram > 0 && eff_ram < probe_sat_add_u64(probe.total_file_bytes, k4GiB));

        int safe_reserve_mib = -1;
        if (host.total_vram_bytes > 0) {
            const int base = ram_tight
                                 ? static_cast<int>(std::clamp<uint64_t>(host.total_vram_bytes >> 24, 512ULL, 1024ULL))
                                 : static_cast<int>(std::clamp<uint64_t>(host.total_vram_bytes >> 25, 256ULL, 768ULL));
            if (host.is_windows) {
                const int wddm_floor = opt.batch > 0 ? 512 : 384;
                safe_reserve_mib = (std::max)(base, wddm_floor);
            } else {
                safe_reserve_mib = base;
            }
        } else if (host.is_windows) {
            safe_reserve_mib = 512;
        }

        if (!explicit_flags.vram_reserve_explicit && safe_reserve_mib > 0) {
            opt.vram_reserve_mib = safe_reserve_mib;
            dec.notes.push_back("vram-reserve-mib=" + std::to_string(safe_reserve_mib));
        }

        if (!explicit_flags.ple_direct_explicit && probe.arch == "qwen4exp" && probe.ple_bytes > 0) {
            const int eff_res_mib =
                opt.vram_reserve_mib > 0 ? opt.vram_reserve_mib : (safe_reserve_mib > 0 ? safe_reserve_mib : 512);
            const uint64_t vram_budget =
                host.free_vram_bytes > 0 ? host.free_vram_bytes : host.total_vram_bytes;
            const uint64_t min_ctx =
                (probe.n_ctx_train > 0) ? (std::min<uint64_t>)(static_cast<uint64_t>(probe.n_ctx_train), 4096ULL)
                                        : 4096ULL;
            const uint64_t kv_est = probe_sat_mul_u64(min_ctx, probe.kv_per_token_f16_bytes);
            const uint64_t vram_non_expert = probe_sat_add_u64(
                probe.dense_bytes,
                probe_sat_add_u64(static_cast<uint64_t>(eff_res_mib) << 20, probe_sat_add_u64(kv_est, k256MiB)));
            const uint64_t vram_for_experts =
                (vram_budget > vram_non_expert)
                    ? (std::min<uint64_t>)(probe.expert_bytes, vram_budget - vram_non_expert)
                    : 0ULL;
            const uint64_t cold_experts = probe.expert_bytes - vram_for_experts;
            const uint64_t dense_plus_cold_plus_ple =
                probe_sat_add_u64(probe.dense_bytes, probe_sat_add_u64(cold_experts, probe.ple_bytes));
            if (eff_ram > 0 && eff_ram < probe_sat_add_u64(dense_plus_cold_plus_ple, k4GiB)) {
                opt.ple_direct = 1;
                dec.notes.push_back("ple-direct=1");
            }
        }

        if (!explicit_flags.ram_experts_explicit) {
            if (opt.ram_experts_mib >= -1) opt.ram_experts_mib = -2;
            dec.notes.push_back("ram-experts-mib=auto");
        }
        return dec;
    }

    if (backend == "hip" || backend == "sycl") {
        if (!explicit_flags.kv_explicit && !opt.basinkv) {
            opt.kv_format = select_linger_kv_format(probe, opt.batch, opt.basinkv, backend);
            dec.notes.push_back(std::string("kv=") + auto_profile_kv_name(opt.kv_format));
        }
        if (!explicit_flags.ple_direct_explicit && probe.arch == "qwen4exp" && probe.ple_bytes > 0) {
            if (backend == "sycl") {
                opt.ple_direct = 1;
                dec.notes.push_back("ple-direct=1");
            } else {
                const uint64_t eff_ram = host.avail_ram_bytes > 0 ? host.avail_ram_bytes : host.total_ram_bytes;
                const uint64_t vram_budget =
                    host.free_vram_bytes > 0 ? host.free_vram_bytes : host.total_vram_bytes;
                const uint64_t vram_non_expert = probe_sat_add_u64(probe.dense_bytes, uint64_t(768) << 20);
                const uint64_t vram_for_experts =
                    (vram_budget > vram_non_expert)
                        ? (std::min<uint64_t>)(probe.expert_bytes, vram_budget - vram_non_expert)
                        : 0ULL;
                const uint64_t cold_experts = probe.expert_bytes - vram_for_experts;
                const uint64_t dense_plus_cold_plus_ple =
                    probe_sat_add_u64(probe.dense_bytes, probe_sat_add_u64(cold_experts, probe.ple_bytes));
                if (eff_ram > 0 && eff_ram < probe_sat_add_u64(dense_plus_cold_plus_ple, k4GiB)) {
                    opt.ple_direct = 1;
                    dec.notes.push_back("ple-direct=1");
                }
            }
        }
        if (!explicit_flags.ram_experts_explicit && opt.ram_experts_mib >= -1) {
            opt.ram_experts_mib = -2;
        }
        return dec;
    }

    return dec;
}

}  // namespace strata::poly
