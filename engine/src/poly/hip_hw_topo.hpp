// src/poly/hip_hw_topo.hpp - Centralized AMD HIP hardware topology, capability predicates,
// and verified tier defaults (Strix Halo gfx1151 UMA, RDNA3/4 discrete, Windows WDDM vs Linux).
//
// Pure C++17 header with zero HIP or platform headers so host unit tests and cross-backend
// builds share one clean source of truth without scattered chip magic or raw getenv() calls.
#pragma once

#include "poly_env.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

namespace strata::poly::hip_detail {

struct HipGfxArch {
    int major = 0;     // e.g. 11 for gfx1151, 12 for gfx1201, 10 for gfx1030, 9 for gfx906
    int minor = 0;     // e.g. 5 for gfx1151, 0 for gfx1100
    int stepping = 0;  // e.g. 1 for gfx1151, 0 for gfx1150
    bool valid = false;

    constexpr int packed() const noexcept { return valid ? (major * 100 + minor * 10 + stepping) : 0; }
    constexpr bool is_gfx11() const noexcept { return valid && major == 11; }
    constexpr bool is_gfx12() const noexcept { return valid && major == 12; }
    constexpr bool is_gfx906() const noexcept { return valid && major == 9 && minor == 0 && stepping == 6; }
    constexpr bool is_strix_halo() const noexcept { return valid && major == 11 && minor == 5 && stepping == 1; }
    constexpr bool is_strix_point() const noexcept { return valid && major == 11 && minor == 5 && stepping == 0; }
    constexpr bool is_phoenix() const noexcept { return valid && major == 11 && minor == 0 && stepping == 3; }
    constexpr bool has_wave32_wmma() const noexcept {
        return valid && (major == 11 || major == 12);
    }
    constexpr bool has_gfx11_mall_bypass() const noexcept {
        return valid && major == 11 &&
               ((minor == 0 && stepping >= 0 && stepping <= 3) ||
                (minor == 5 && (stepping == 0 || stepping == 1)));
    }
};

/// Parse ROCm gcnArchName strings such as "gfx1151", "gfx1151:sramecc-:xnack-", "gfx1201",
/// or "gfx906:sramecc+:xnack-" into numeric (major, minor, stepping).
inline HipGfxArch parse_gcn_arch_name(const char* raw) noexcept {
    HipGfxArch out{};
    if (!raw) return out;
    const char* p = raw;
    while (*p == ' ' || *p == '\t') ++p;
    if (p[0] != 'g' && p[0] != 'G') return out;
    if (p[1] != 'f' && p[1] != 'F') return out;
    if (p[2] != 'x' && p[2] != 'X') return out;
    p += 3;

    // Collect hex/decimal target digits before any ':' feature suffix or end of string.
    const char* start = p;
    while ((*p >= '0' && *p <= '9') || (*p >= 'a' && *p <= 'f') || (*p >= 'A' && *p <= 'F')) ++p;
    const size_t len = static_cast<size_t>(p - start);
    if (len < 3 || len > 4) return out;
    if (*p != '\0' && *p != ':' && *p != ' ' && *p != '\t') return out;

    auto digit_val = [](char c) noexcept -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };

    const int stepping = digit_val(start[len - 1]);
    const int minor = digit_val(start[len - 2]);
    int major = 0;
    for (size_t i = 0; i < len - 2; ++i) {
        const int d = digit_val(start[i]);
        if (d < 0 || d > 9) return out;
        major = major * 10 + d;
    }
    if (major <= 0 || minor < 0 || stepping < 0) return out;
    out.major = major;
    out.minor = minor;
    out.stepping = stepping;
    out.valid = true;
    return out;
}

/// Map a parsed HIP architecture to PolyStrata's release family slug (matching terminal/setup.py).
inline const char* hip_release_family_name(HipGfxArch a) noexcept {
    if (!a.valid) return "unknown";
    if (a.major == 12 && a.minor == 0 && (a.stepping == 0 || a.stepping == 1)) return "rdna4";
    if (a.major == 11 && ((a.minor == 0 && a.stepping >= 0 && a.stepping <= 2) ||
                          (a.minor == 5 && a.stepping == 1))) {
        return "rdna3";
    }
    if (a.major == 11 && ((a.minor == 0 && a.stepping == 3) || (a.minor == 5 && a.stepping == 0))) {
        return "igpu";
    }
    if (a.major == 10 && a.minor == 3 && a.stepping >= 0 && a.stepping <= 2) return "rdna2";
    if (a.major == 10 && a.minor == 1 && (a.stepping == 0 || a.stepping == 2)) return "rdna1";
    if (a.is_gfx906()) return "gfx906";
    return "unknown";
}

struct HipHwTopo {
    HipGfxArch arch{};
    int cu_count = 0;
    int wave_size = 32;
    uint64_t total_vram_bytes = 0;
    uint64_t host_ram_bytes = 0;
    bool is_integrated = false;
    bool is_windows = false;
    bool is_wddm = false;
};

struct HipTierContext {
    bool all_cached = false;
    bool split = false;
    bool ple_direct = false;
    int batch = 0;
    uint64_t free_vram_bytes = 0;
};

struct HipTierDefaults {
    const char* tier_name = "generic-hip";
    bool full_graph = true;               ///< Enable whole-step/full-window HIP graph capture
    bool defer_ple_batch_split = false;   ///< Split Layer 0 before PLE gather for batch overlap
    bool fold_h2d_in_graph = false;       ///< Fold copy2/copy3 H2D uploads into whole-step graph (Win32 WDDM)
    bool shexp_side_stream_overlap = true;  ///< Overlap SharedExpert on side_st_ (default off on Win32 WDDM)
    bool gdn_z_side_stream_overlap = true;  ///< Overlap GDN z projection on side_st_ (default off on Win32 WDDM)
    int warm_mmap_ple_inline_uniq = 16;   ///< Inline warm-mmap PLE gather threshold (64 on Win32 WDDM)
    bool df2_codebook_q4 = false;         ///< Compact Q4 DFlash2 selector codebooks for multi-user serving
    bool df2_prefer_q8_weights = false;   ///< Prefer Q8_0 DFlash2 weights on multi-user HIP with >= 4 GiB headroom
    bool mtp_cum_discount_default = false;  ///< Use RAM-spill MTP cumulative table only when partial-cached
    double dcut_min_slope = 0.22;         ///< Default DFlash2 adaptive cut minimum slope on WMMA HIP
    bool suffix_draft_default = true;     ///< Prompt-lookup suffix drafting default (off on Win32 gfx12 #10781)
};

/// True when the device is an AMD Strix Halo (gfx1151) unified-memory APU.
inline constexpr bool is_hip_strix_halo_uma(const HipHwTopo& t) noexcept {
    return t.arch.is_strix_halo();
}

/// Centralized resolution of HIP runtime defaults across Strix Halo (Linux & Win32 WDDM)
/// and discrete RDNA1-4 / gfx906 GPUs. Pure function; zero side effects.
inline HipTierDefaults resolve_hip_tier_defaults(const HipHwTopo& topo, const HipTierContext& ctx,
                                                 bool autotune_enabled = true) noexcept {
    HipTierDefaults d{};
    // Windows RDNA4 driver lookup-window crash guard (#10781/#12274) applies even when autotune is
    // disabled; explicit CLI --lookup N still overrides.
    d.suffix_draft_default = !(topo.is_windows && topo.arch.is_gfx12());
    if (!autotune_enabled) {
        d.tier_name = "hip-autotune-off";
        d.full_graph = false;
        d.defer_ple_batch_split = false;
        d.fold_h2d_in_graph = false;
        d.shexp_side_stream_overlap = false;
        d.gdn_z_side_stream_overlap = false;
        d.warm_mmap_ple_inline_uniq = 16;
        d.df2_codebook_q4 = false;
        d.df2_prefer_q8_weights = false;
        d.mtp_cum_discount_default = true;
        d.dcut_min_slope = 0.20;
        return d;
    }

    if (topo.arch.is_gfx906()) {
        d.tier_name = "hip-gfx906";
        d.full_graph = false;
        d.dcut_min_slope = 0.16;
    } else if (is_hip_strix_halo_uma(topo)) {
        d.tier_name = topo.is_windows ? "hip-gfx1151-win-uma" : "hip-gfx1151-linux-uma";
        d.full_graph = true;
        d.dcut_min_slope = 0.22;
    } else if (topo.arch.has_wave32_wmma()) {
        d.tier_name = topo.arch.is_gfx12() ? "hip-rdna4" : "hip-rdna3";
        d.full_graph = true;
        d.dcut_min_slope = 0.22;
    } else {
        d.tier_name = "hip-generic";
        d.full_graph = true;
        d.dcut_min_slope = 0.20;
    }

    // Windows WDDM command-queue serialization avoidance (verified on Win11 Strix Halo):
    // - Disable side-stream SharedExpert/GDN overlap by default (env-overridable).
    // - Raise warm-mmap inline PLE gather threshold from 16 to 64 to skip thread-pool wakeups.
    // - Gate batch PLE Layer-0 graph split on --ple-direct so warm mmap stays in a single graph.
    // - Fold copy2/copy3 H2D uploads into whole-step graphs when !defer_ple_batch_split.
    if (topo.is_windows) {
        d.shexp_side_stream_overlap = false;
        d.gdn_z_side_stream_overlap = false;
        d.warm_mmap_ple_inline_uniq = 64;
        d.defer_ple_batch_split = (ctx.batch > 0) && ctx.ple_direct;
        d.fold_h2d_in_graph = d.full_graph && !d.defer_ple_batch_split;
    } else {
        d.shexp_side_stream_overlap = true;
        d.gdn_z_side_stream_overlap = true;
        d.warm_mmap_ple_inline_uniq = 16;
        d.defer_ple_batch_split = (ctx.batch > 0);
        d.fold_h2d_in_graph = false;
    }

    // Multi-user DFlash2 defaults on HIP:
    // - Compact Q4 selector codebooks (229 vs 403 MiB) under --batch > 0; exact BF16 for solo.
    // - Prefer Q8_0 drafter weights under --batch > 0 when >= 4 GiB VRAM headroom is free.
    constexpr uint64_t kDf2Q8MinFreeBytes = uint64_t(4096) << 20;
    d.df2_codebook_q4 = (ctx.batch > 0);
    d.df2_prefer_q8_weights = (ctx.batch > 0) && (ctx.free_vram_bytes >= kDf2Q8MinFreeBytes);

    // All-cached HIP runs do not suffer RAM-spill verify latency; skip the RAM-spill MTP discount table.
    d.mtp_cum_discount_default = !ctx.all_cached;
    return d;
}

/// Centralized env-aware helpers built on strata::poly::env (zero raw getenv() calls, zero new switch debt).
inline bool hip_autotune_enabled() noexcept {
    return env::env_flag_default("STRATA_GFX1151_DEFAULTS", true, env::BoolParse::NonZeroFirst);
}

inline bool hip_shexp_overlap_enabled(bool is_windows) noexcept {
    return env::env_flag_default("STRATA_POLY_HIP_SHEXP_OVERLAP", !is_windows, env::BoolParse::NonZeroFirst);
}

inline int hip_shexp_overlap_mode(bool is_windows) noexcept {
    const char* v = env::env_nonempty_str("STRATA_POLY_HIP_SHEXP_OVERLAP");
    if (!v) return is_windows ? 0 : -1;
    return v[0] == '0' ? 0 : 1;
}

inline bool hip_gdn_z_overlap_enabled(bool is_windows) noexcept {
    return env::env_flag_default("STRATA_POLY_HIP_GDN_Z_OVERLAP", !is_windows, env::BoolParse::NonZeroFirst);
}

inline bool hip_df2_codebook_q4_enabled(int batch) noexcept {
    return env::env_flag_default("STRATA_POLY_DF2_CB_Q4", batch > 0, env::BoolParse::OneFirst);
}

inline bool hip_df2_prefer_q8_auto(int batch, uint64_t free_vram_bytes) noexcept {
    if (batch <= 0) return false;
    if (env::env_nonempty_str("STRATA_POLY_DF2_QUANT") != nullptr) return false;
    return free_vram_bytes >= (uint64_t(4096) << 20);
}

inline constexpr int hip_warm_ple_inline_uniq(bool is_windows) noexcept {
    return is_windows ? 64 : 16;
}

inline constexpr bool hip_defer_ple_for_step(bool is_windows, bool ple_direct, int split_layers, int batch,
                                             int rows, int stage_min_rows, bool batch_heads_ok = true) noexcept {
    if (is_windows && !ple_direct) return false;
    return split_layers > 0 && batch > 0 && batch_heads_ok && rows >= 4 && rows < stage_min_rows;
}

/// Linux AMDKFD GPU UTCL2 TLB flush probe sizes: both strictly exceed ROCr SimpleHeap's 2 MiB
/// block_cache_ so hipMalloc+hipFree reaches the KFD kernel ioctl and flushes stale PTEs after
/// VMM remap or lazy host-KV userptr registration.
inline constexpr size_t kHipTlbFlushPrimaryBytes = size_t(4) << 20;
inline constexpr size_t kHipTlbFlushFallbackBytes = (size_t(2) << 20) + (size_t(64) << 10);

/// Throttles Windows WDDM DXGI `QueryVideoMemoryInfo` syscalls (`gpu_local_memory_budget`)
/// strictly on routine non-grow mid-gen polls when free VRAM is healthy and has not shifted
/// >= 64 MiB in either direction since the last clean probe (5 s TTL, matching vram_midgen_poll).
/// Forces an immediate probe on any grow/sizing/shrink/reclaim query, `extra_need_bytes > 0`,
/// `pending_reclaim_bytes > 0`, low headroom, >= 64 MiB free shift, prior near-pressure, or reset.
struct HipDxgiThrottleState {
    static constexpr int64_t kHealthyTtlMs = 5000;
    static constexpr uint64_t kDeltaBypassBytes = uint64_t(64) << 20;

    int64_t last_probe_ms = -1;
    uint64_t last_free_bytes = 0;
    uint64_t last_budget_bytes = 0;
    uint64_t last_usage_bytes = 0;
    bool last_valid = false;
    bool last_pressure = false;

    void reset() noexcept {
        last_probe_ms = -1;
        last_free_bytes = 0;
        last_budget_bytes = 0;
        last_usage_bytes = 0;
        last_valid = false;
        last_pressure = false;
    }

    bool should_probe(int64_t now_ms, uint64_t free_bytes, uint64_t reserve_bytes,
                      size_t extra_need_bytes = 0, uint64_t pending_reclaim_bytes = 0) const noexcept {
        if (extra_need_bytes > 0 || pending_reclaim_bytes > 0) return true;
        if (last_probe_ms < 0 || !last_valid || last_pressure) return true;
        if (now_ms < last_probe_ms || (now_ms - last_probe_ms) >= kHealthyTtlMs) return true;
        // Immediate probe whenever free VRAM is below 2x reserve floor (or reserve + 128 MiB).
        const uint64_t pad = std::max<uint64_t>(reserve_bytes, uint64_t(128) << 20);
        const uint64_t safe_floor =
            (reserve_bytes > std::numeric_limits<uint64_t>::max() - pad)
                ? std::numeric_limits<uint64_t>::max()
                : (reserve_bytes + pad);
        if (free_bytes < safe_floor) return true;
        // Immediate probe whenever free VRAM shifted >= 64 MiB in either direction (drop or post-unmap rise).
        const uint64_t delta =
            (free_bytes >= last_free_bytes) ? (free_bytes - last_free_bytes) : (last_free_bytes - free_bytes);
        if (delta >= kDeltaBypassBytes) return true;
        return false;
    }

    bool try_reuse(int64_t now_ms, uint64_t free_bytes, uint64_t reserve_bytes, size_t extra_need_bytes,
                   uint64_t pending_reclaim_bytes, uint64_t& budget_out, uint64_t& usage_out) const noexcept {
        if (should_probe(now_ms, free_bytes, reserve_bytes, extra_need_bytes, pending_reclaim_bytes)) return false;
        budget_out = last_budget_bytes;
        usage_out = last_usage_bytes;
        return true;
    }

    void record(int64_t now_ms, uint64_t free_bytes, uint64_t budget_bytes, uint64_t usage_bytes,
                bool pressure) noexcept {
        last_probe_ms = now_ms;
        last_free_bytes = free_bytes;
        last_budget_bytes = budget_bytes;
        last_usage_bytes = usage_bytes;
        last_valid = true;
        last_pressure = pressure;
    }
};

}  // namespace strata::poly::hip_detail
