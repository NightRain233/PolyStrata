// src/poly/stage_rest_coalesce.hpp - opt-in planar host packing and contiguous-run H2D coalescing
// for Engine::stage_rest() (STRATA_POLY_STAGE_REST_COALESCE=1, default OFF).
#pragma once

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace strata::poly {

inline bool stage_rest_iequals_ascii(const char* a, const char* b) noexcept {
    if (!a || !b) return false;
    while (*a && *b) {
        unsigned char ca = static_cast<unsigned char>(*a++);
        unsigned char cb = static_cast<unsigned char>(*b++);
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + ('a' - 'A'));
        if (ca != cb) return false;
    }
    return *a == '\0' && *b == '\0';
}

/// Strict parser for STRATA_POLY_STAGE_REST_COALESCE (default OFF; enabled only for "1", "true", "on", "yes",
/// ASCII case-insensitively).
inline bool parse_stage_rest_coalesce_env(const char* val) noexcept {
    if (!val || !*val) return false;
    return stage_rest_iequals_ascii(val, "1") || stage_rest_iequals_ascii(val, "true") ||
           stage_rest_iequals_ascii(val, "on") || stage_rest_iequals_ascii(val, "yes");
}

/// Pure precedence resolver for planar + coalesced H2D staging in Engine::stage_rest():
/// explicit non-empty `env_val` always wins (allowing `=0`/`off`/`false` rollback even when
/// `default_on` or `tier_default` is true); when unset/empty, `default_on` enables coalescing
/// (e.g. when `!bulk_pin_empty()`), otherwise falls back to `tier_default`.
inline bool resolve_stage_rest_coalesce(const char* env_val, bool tier_default,
                                        bool default_on = false) noexcept {
    if (env_val && *env_val != '\0') return parse_stage_rest_coalesce_env(env_val);
    return default_on || tier_default;
}

/// Process-wide opt-in flag for planar + coalesced H2D staging in Engine::stage_rest()
/// (explicit env overrides both `default_on` and CudaTierDefaults).
inline bool stage_rest_coalesce_enabled(bool default_on = false) noexcept {
    static const int env = []() noexcept {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_STAGE_REST_COALESCE");
        if (!v) return -1;
        return parse_stage_rest_coalesce_env(v) ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    if (default_on) return true;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return cuda_detail::active_cuda_tier_defaults().stage_rest_coalesce;
#else
    return false;
#endif
}

/// A maximal contiguous ascending run of destination slot indices j = j0 .. j0 + count - 1
/// starting at chunk offset k0 in a stage_rest() chunk.
struct StageRestRun {
    size_t k0 = 0;
    int j0 = 0;
    size_t count = 0;
};

/// Groups which_slice[0..c) into maximal contiguous ascending runs (which_slice[k] == prev + 1).
/// Any gap, duplicate, or decreasing index starts a new run. Reuses `out` capacity across calls.
inline void build_stage_rest_runs(const int* which_slice, size_t c, std::vector<StageRestRun>& out) {
    out.clear();
    if (c == 0 || !which_slice) return;
    size_t k0 = 0;
    int j0 = which_slice[0];
    int prev = j0;
    for (size_t k = 1; k < c; ++k) {
        const int cur = which_slice[k];
        if (static_cast<int64_t>(cur) == static_cast<int64_t>(prev) + 1) {
            prev = cur;
        } else {
            out.push_back(StageRestRun{k0, j0, k - k0});
            k0 = k;
            j0 = cur;
            prev = cur;
        }
    }
    out.push_back(StageRestRun{k0, j0, c - k0});
}

/// Byte span of a coalesced gate+up H2D transfer covering `count` contiguous slots of stride `step`.
/// Matches `gu2` for singleton runs and avoids overwriting trailing padding past the final slot of any run.
inline size_t stage_rest_gu_run_bytes(size_t count, size_t step, size_t gu2) noexcept {
    if (count == 0) return 0;
    return (count - 1) * step + gu2;
}

/// Maximum experts per pinned staging chunk for planar packing (gu plane of stride `step` + down plane of stride
/// `d_bytes`). Returns 0 if inputs are invalid or `chunk_bytes` cannot hold even one slot, signaling fallback to the
/// legacy interleaved loop without overflowing h_stage_.
inline size_t stage_rest_planar_chunk_cap(size_t chunk_bytes, size_t step, size_t d_bytes) noexcept {
    if (step == 0 || d_bytes > std::numeric_limits<size_t>::max() - step) return 0;
    const size_t slot_bytes = step + d_bytes;
    if (slot_bytes == 0 || chunk_bytes < slot_bytes) return 0;
    return chunk_bytes / slot_bytes;
}

}  // namespace strata::poly
