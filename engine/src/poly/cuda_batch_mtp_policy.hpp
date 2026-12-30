// Host-only policy helpers for opt-in CUDA chained multi-way Batch MTP (step_multi path):
//   - strict env parsing and STRATA_CUDA_AUTOTUNE rollback for STRATA_CUDA_BATCH_MTP_K
//   - per-concurrency chain depth resolution (fixed K=2|3 and auto mode)
//   - bounded scratch / RO-stash row sizing for Engine::alloc(), Engine::card_rows(), and Qwen4::batch_ro_max_rows()
//   - bucketed chunk sizing for keep_step_multi() store-only draft_rows_of() CUDA graph cache stability
#pragma once

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iterator>

namespace strata::poly {

enum class CudaBatchMtpMode : int {
    kOff = 0,
    kFixed = 1,
    kAuto = 2,
};

struct CudaBatchMtpConfig {
    CudaBatchMtpMode mode = CudaBatchMtpMode::kOff;
    int fixed_k = 1;

    constexpr bool enabled() const noexcept { return mode != CudaBatchMtpMode::kOff; }
};

/// Strict parser for STRATA_CUDA_BATCH_MTP_K.
/// - Null/empty -> {kOff, 1} (default OFF).
/// - Case-insensitive "auto" (after ASCII whitespace trim) -> {kAuto, 3}.
/// - Strict base-10 integer (no +/- sign, no trailing junk, no overflow):
///   0 or 1 -> {kOff, 1}; 2 -> {kFixed, 2}; 3 -> {kFixed, 3}; anything else -> {kOff, 1}.
inline constexpr CudaBatchMtpConfig parse_cuda_batch_mtp_k_env(const char* raw) noexcept {
    if (!raw) return {};
    auto is_ascii_space = [](char c) constexpr noexcept -> bool {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    };
    const char* begin = raw;
    while (*begin && is_ascii_space(*begin)) ++begin;
    const char* end = begin;
    while (*end) ++end;
    while (end > begin && is_ascii_space(end[-1])) --end;
    if (begin == end) return {};

    if (end - begin == 4) {
        auto lower = [](char c) constexpr noexcept -> char {
            return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
        };
        if (lower(begin[0]) == 'a' && lower(begin[1]) == 'u' &&
            lower(begin[2]) == 't' && lower(begin[3]) == 'o') {
            return {CudaBatchMtpMode::kAuto, 3};
        }
    }

    int val = 0;
    for (const char* p = begin; p < end; ++p) {
        if (*p < '0' || *p > '9') return {};
        const int d = *p - '0';
        if (val > 4) return {};   // >= 40: fail closed without signed overflow
        val = val * 10 + d;
    }
    if (val == 2) return {CudaBatchMtpMode::kFixed, 2};
    if (val == 3) return {CudaBatchMtpMode::kFixed, 3};
    return {};
}

/// Resolves effective CUDA chained Batch MTP configuration.
/// - When `autotune_enabled` is false (STRATA_CUDA_AUTOTUNE=0), forces {kOff, 1} for instant rollback.
/// - Explicit non-empty `raw_env` (after ASCII whitespace trim) overrides `tier_k_mode` strictly.
/// - When `raw_env` is null/empty/whitespace, `tier_k_mode == 2` maps to {kAuto, 3}, else {kOff, 1}.
inline constexpr CudaBatchMtpConfig resolve_cuda_batch_mtp_config(const char* raw_env,
                                                                  bool autotune_enabled,
                                                                  int tier_k_mode = 0) noexcept {
    if (!autotune_enabled) return {};
    if (raw_env) {
        const char* p = raw_env;
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
        if (*p != '\0') return parse_cuda_batch_mtp_k_env(raw_env);
    }
    if (tier_k_mode == static_cast<int>(CudaBatchMtpMode::kAuto)) {
        return {CudaBatchMtpMode::kAuto, 3};
    }
    return {};
}

/// Strict parser for STRATA_CUDA_BATCH_MTP_WIDE: active iff exact "1".
inline constexpr bool parse_cuda_batch_mtp_wide_env(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

/// Pure tri-state resolver for STRATA_CUDA_BATCH_MTP_WIDE honoring STRATA_CUDA_AUTOTUNE=0 atomic rollback.
inline constexpr bool resolve_cuda_batch_mtp_wide_enabled(const char* raw_env,
                                                          bool autotune_enabled,
                                                          bool tier_default = false) noexcept {
    if (!autotune_enabled) return false;
    if (raw_env && *raw_env) return parse_cuda_batch_mtp_wide_env(raw_env);
    return tier_default;
}

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

inline void cuda_batch_mtp_wide_override(int mode) noexcept { (void) mode; }

inline void cuda_batch_mtp_wide_reset_env_cache_for_test() noexcept {}

inline bool cuda_batch_mtp_wide_enabled() noexcept { return false; }

#else

namespace detail {
inline std::atomic<int>& cuda_batch_mtp_wide_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
inline std::atomic<int>& cuda_batch_mtp_wide_env_cache_ref() noexcept {
    static std::atomic<int> c{-2};  // -2 = uninit, -1 = unset/empty, 0 = explicit off, 1 = explicit on
    return c;
}
}  // namespace detail

/// Test override for STRATA_CUDA_BATCH_MTP_WIDE: -1 = read env + tier default, 0 = force OFF, 1 = force ON on CUDA.
inline void cuda_batch_mtp_wide_override(int mode) noexcept {
    detail::cuda_batch_mtp_wide_override_ref().store(mode, std::memory_order_relaxed);
}

/// Resets cached STRATA_CUDA_BATCH_MTP_WIDE env state for unit tests mutating process environment variables.
inline void cuda_batch_mtp_wide_reset_env_cache_for_test() noexcept {
    detail::cuda_batch_mtp_wide_env_cache_ref().store(-2, std::memory_order_relaxed);
}

/// True on CUDA when STRATA_CUDA_BATCH_MTP_WIDE=1 or active tier defaults enable it (default ON on verified
/// sm120-96g-linux; forced OFF when STRATA_CUDA_AUTOTUNE=0; explicit env 0/1 overrides tier default).
inline bool cuda_batch_mtp_wide_enabled() noexcept {
    const int ov = detail::cuda_batch_mtp_wide_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    int tri = detail::cuda_batch_mtp_wide_env_cache_ref().load(std::memory_order_relaxed);
    if (tri == -2) {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_CUDA_BATCH_MTP_WIDE");
        tri = v ? (parse_cuda_batch_mtp_wide_env(v) ? 1 : 0) : -1;
        detail::cuda_batch_mtp_wide_env_cache_ref().store(tri, std::memory_order_relaxed);
    }
    if (tri >= 0) return tri != 0;
    return cuda_detail::active_cuda_tier_defaults().cuda_batch_mtp_wide;
}

#endif

/// Resolves per-sequence chained MTP draft count (2 or 3) for `active_slots` concurrent sequences
/// under `row_budget`, or returns 0 to stay on the legacy K=1 step() path.
inline constexpr int compute_cuda_batch_mtp_k(CudaBatchMtpConfig cfg, int active_slots, int row_budget,
                                              int max_slots = 16, bool wide_auto_nvfp4 = false) noexcept {
    if (!cfg.enabled() || max_slots < 1 || active_slots < 1 || active_slots > max_slots ||
        row_budget < active_slots) {
        return 0;
    }
    const int max_row_k = std::max(0, (row_budget / active_slots) - 1);
    int want_k = 1;
    if (cfg.mode == CudaBatchMtpMode::kFixed) {
        want_k = std::clamp(cfg.fixed_k, 1, 3);
    } else if (wide_auto_nvfp4) {
        if (active_slots <= 32) want_k = 3;
        else if (active_slots <= 64) want_k = 2;
        else want_k = 1;
    } else {
        if (active_slots <= 4) want_k = 3;
        else if (active_slots <= 8) want_k = 2;
        else want_k = 1;
    }
    const int eff_k = std::min(want_k, max_row_k);
    return eff_k >= 2 ? eff_k : 0;
}

/// Maximum aggregate verify rows to reserve for opt-in CUDA chained Batch MTP (0 when disabled).
inline constexpr int cuda_batch_mtp_alloc_rows(CudaBatchMtpConfig cfg, int opt_batch, int engine_rows,
                                               int max_slots = 16, int max_rows = 64,
                                               bool wide_auto_nvfp4 = false) noexcept {
    if (!cfg.enabled() || opt_batch <= 0 || engine_rows <= 0 || max_slots < 1 || max_rows < 1) return 0;
    if (cfg.mode == CudaBatchMtpMode::kFixed) {
        const int fk = std::clamp(cfg.fixed_k, 1, 3);
        if (fk < 2) return 0;
        const int slots = std::min(opt_batch, max_slots);
        return std::min({engine_rows, max_rows, slots * (1 + fk)});
    }
    const int max_c = std::min(opt_batch, max_slots);
    int max_r = 0;
    for (int c = 1; c <= max_c; ++c) {
        const int k = compute_cuda_batch_mtp_k(cfg, c, max_rows, max_slots, wide_auto_nvfp4);
        if (k >= 2) max_r = std::max(max_r, c * (1 + k));
    }
    return std::min({engine_rows, max_rows, max_r});
}

/// Returns false when chained Batch MTP with RO-verify handles all steps up to `opt_batch`
/// (and compact step_snap_ handles any fallback), so the state-sized zero-copy swap pool is unused.
inline constexpr bool cuda_gdn_zero_copy_snap_needed(CudaBatchMtpConfig cfg, int opt_batch,
                                                     int engine_rows) noexcept {
    if (cfg.enabled() && opt_batch > 0 && engine_rows > 0 &&
        compute_cuda_batch_mtp_k(cfg, opt_batch, std::min(engine_rows, 64)) >= 2) {
        return false;
    }
    return true;
}

/// Bucketed chunk size for keep_step_multi() store-only draft_rows_of() CUDA graph capture.
/// Bounds store-only graph cache keys while keeping total chunks minimal (`max_bucket` = 32 default, 64 wide).
inline constexpr int next_keep_multi_draft_chunk(int remaining, int max_bucket = 32) noexcept {
    if (remaining <= 0 || max_bucket <= 0) return 0;
    constexpr int kBuckets[] = {64, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1};
    for (int b : kBuckets) {
        if (b <= max_bucket && b <= remaining) return b;
    }
    return 1;
}

/// Bounded map pruner for deferred CUDA Graph capture hit tables (`step_wkey_hits_`, `draft_rows_graph_seen_`,
/// `draft_chain_gkey_hits_`): evicts entries below `min_keep` once `hits.size() >= cap` (clearing if still full).
template <class Map, class Key>
inline void prune_deferred_gkey_hits(Map& hits, const Key& key, size_t cap, uint32_t min_keep) {
    if (hits.size() < cap || hits.count(key)) return;
    for (auto it = hits.begin(); it != hits.end();) {
        it = (it->second < min_keep) ? hits.erase(it) : std::next(it);
    }
    if (hits.size() >= cap) hits.clear();
}

/// Multi-hit CUDA Graph capture gate for wide indirect steps and draft rows (default `min_hits = 2u`;
/// `step_multi`/`step_batch` pass `3u` to avoid capturing transient 2-hit ramp-down shapes).
/// Returns true iff graph capture should be deferred on this call (run eager instead of capturing/evicting).
inline constexpr bool cuda_batch_mtp_wide_defer_graph_capture(bool wide_enabled, bool is_indirect,
                                                              bool already_cached,
                                                              uint32_t hit_count_after_inc,
                                                              uint32_t min_hits = 2u) noexcept {
    return wide_enabled && is_indirect && !already_cached && (hit_count_after_inc < min_hits);
}

}  // namespace strata::poly
