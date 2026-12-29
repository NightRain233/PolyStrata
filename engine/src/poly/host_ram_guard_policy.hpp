#pragma once
// src/poly/host_ram_guard_policy.hpp - Opt-in host-RAM pressure guard and checkpoint-buffer retention policy.
//
// Pure C++17 header with no OS or GPU headers so CUDA/HIP/Metal/SYCL builds and standalone host unit tests
// share the exact same policy decisions. Guarded by STRATA_POLY_HOST_RAM_GUARD_OPT=1 (default OFF).

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::poly {

// Strict ASCII case-insensitive match for "1", "true", "on", "yes". Unset or any other value returns false.
inline bool parse_host_ram_guard_opt_env(const char* val) noexcept {
    if (!val || !val[0]) return false;
    const auto ieq = [](const char* a, const char* b) noexcept -> bool {
        while (*a && *b) {
            const unsigned char ca = static_cast<unsigned char>(*a++);
            const unsigned char cb = static_cast<unsigned char>(*b++);
            const unsigned char la =
                (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + ('a' - 'A')) : ca;
            if (la != cb) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    return ieq(val, "1") || ieq(val, "true") || ieq(val, "on") || ieq(val, "yes");
}

inline bool host_ram_guard_opt_explicit_env_on() noexcept {
    const char* v = strata::poly::env::env_str("STRATA_POLY_HOST_RAM_GUARD_OPT");
    return parse_host_ram_guard_opt_env(v);
}

inline bool host_ram_guard_opt_enabled() noexcept {
    static const int env = []() noexcept {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_HOST_RAM_GUARD_OPT");
        if (!v) return -1;
        return parse_host_ram_guard_opt_env(v) ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return cuda_detail::active_cuda_tier_defaults().host_ram_guard_opt;
#else
    return false;
#endif
}

// Whether shrink_host_ram() should free pinned checkpoint staging buffers (h_marks_).
// Legacy (guard_opt == false): always drop.
// Opt-in (guard_opt == true): preserve during non-emergency shrink on discrete-VRAM hosts only while held
// checkpoint staging stays <= 128 MiB; always drop on UMA (e.g. Metal), on emergency SIZE_MAX shrink, or
// when held_marks_bytes exceeds 128 MiB.
inline bool should_shrink_drop_marks(bool guard_opt, bool is_uma, size_t target_bytes,
                                     size_t held_marks_bytes) noexcept {
    if (!guard_opt || is_uma || target_bytes == SIZE_MAX || held_marks_bytes > (size_t(128) << 20)) {
        return true;
    }
    return false;
}

// Minimum free host RAM headroom required by mark_buffers() before allocating pinned checkpoint buffers.
// Legacy (guard_opt == false): full host_min_free_bytes.
// Opt-in (guard_opt == true): half floor when total checkpoint staging stays <= 128 MiB, else full floor.
inline size_t mark_buffer_min_free_floor(bool guard_opt, size_t host_min_free_bytes,
                                         size_t total_marks_bytes) noexcept {
    if (!guard_opt) return host_min_free_bytes;
    return total_marks_bytes <= (size_t(128) << 20) ? (host_min_free_bytes / 2) : host_min_free_bytes;
}

// Whether shrink_host_ram() should drop read-only memory-mapped pages (cold LUT and mapped routed experts).
// On Windows, read-only file mappings consume physical working set (ullAvailPhys), never pagefile commit
// (ullAvailPageFile); VirtualUnlock on them frees zero commit bytes. When opt-in is enabled on Windows and
// physical RAM still meets host_min_free_bytes, skip dropping read-only mmap pages.
inline bool should_shrink_drop_readonly_mmap(bool guard_opt, bool is_windows, size_t host_min_free_bytes,
                                             size_t avail_phys_bytes) noexcept {
    if (!guard_opt || !is_windows) return true;
    if (host_min_free_bytes > 0 && avail_phys_bytes >= host_min_free_bytes) return false;
    return true;
}

// Cooldown gate for calling Engine::shrink_host_ram() from the host RAM pressure loop.
// Legacy (guard_opt == false): !mild_empty_cooldown && (severe || force || !has_mild_shrink || ms_since_mild >= 5000.0).
// Opt-in (guard_opt == true): track severe cooldowns independently of mild cooldowns so mild->severe
// escalation fires emergency SIZE_MAX shrink immediately, while consecutive severe shrinks are rate-limited
// to 2000 ms (or 5000 ms after an empty severe shrink).
inline bool should_run_engine_shrink(bool guard_opt, bool force, bool severe, bool mild_empty_cooldown,
                                     bool has_mild_shrink, double ms_since_mild, bool severe_empty_cooldown,
                                     bool has_severe_shrink, double ms_since_severe) noexcept {
    if (!guard_opt) {
        return !mild_empty_cooldown && (severe || force || !has_mild_shrink || ms_since_mild >= 5000.0);
    }
    if (severe) {
        if (severe_empty_cooldown) return false;
        return force || !has_severe_shrink || ms_since_severe >= 2000.0;
    }
    if (mild_empty_cooldown) return false;
    return force || !has_mild_shrink || ms_since_mild >= 5000.0;
}

// Outside-VRAM expert bytes that still rely on OS file-cache / mmap residency for Windows prefill read-ahead.
// Legacy (guard_opt == false): full outside_bytes.
// Opt-in (guard_opt == true): subtract host-pinned mirror bytes already resident in RAM, saturating at 0.
inline uint64_t effective_read_ahead_outside_bytes(bool guard_opt, uint64_t outside_bytes,
                                                   uint64_t pinned_mirror_bytes) noexcept {
    if (!guard_opt) return outside_bytes;
    return outside_bytes > pinned_mirror_bytes ? (outside_bytes - pinned_mirror_bytes) : 0;
}

}  // namespace strata::poly
