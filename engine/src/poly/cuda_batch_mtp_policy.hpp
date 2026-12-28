// Host-only policy helpers for opt-in CUDA chained multi-way Batch MTP (step_multi path):
//   - strict env parsing and STRATA_CUDA_AUTOTUNE rollback for STRATA_CUDA_BATCH_MTP_K
//   - per-concurrency chain depth resolution (fixed K=2|3 and auto mode)
//   - bounded scratch / RO-stash row sizing for Engine::alloc(), Engine::card_rows(), and Qwen4::batch_ro_max_rows()
//   - bucketed chunk sizing for keep_step_multi() store-only draft_rows_of() CUDA graph cache stability
#pragma once

#include <algorithm>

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
/// When `autotune_enabled` is false (STRATA_CUDA_AUTOTUNE=0), forces {kOff, 1} for instant rollback.
inline constexpr CudaBatchMtpConfig resolve_cuda_batch_mtp_config(const char* raw_env,
                                                                  bool autotune_enabled) noexcept {
    if (!autotune_enabled) return {};
    return parse_cuda_batch_mtp_k_env(raw_env);
}

/// Resolves per-sequence chained MTP draft count (2 or 3) for `active_slots` concurrent sequences
/// under `row_budget`, or returns 0 to stay on the legacy K=1 step() path.
inline constexpr int compute_cuda_batch_mtp_k(CudaBatchMtpConfig cfg, int active_slots, int row_budget) noexcept {
    if (!cfg.enabled() || active_slots < 1 || active_slots > 16 || row_budget < active_slots) return 0;
    const int max_row_k = std::max(0, (row_budget / active_slots) - 1);
    int want_k = 1;
    if (cfg.mode == CudaBatchMtpMode::kFixed) {
        want_k = std::clamp(cfg.fixed_k, 1, 3);
    } else {
        if (active_slots <= 4) want_k = 3;
        else if (active_slots <= 8) want_k = 2;
        else want_k = 1;
    }
    const int eff_k = std::min(want_k, max_row_k);
    return eff_k >= 2 ? eff_k : 0;
}

/// Maximum aggregate verify rows to reserve for opt-in CUDA chained Batch MTP (0 when disabled).
inline constexpr int cuda_batch_mtp_alloc_rows(CudaBatchMtpConfig cfg, int opt_batch, int engine_rows) noexcept {
    if (!cfg.enabled() || opt_batch <= 0 || engine_rows <= 0) return 0;
    if (cfg.mode == CudaBatchMtpMode::kFixed) {
        const int fk = std::clamp(cfg.fixed_k, 1, 3);
        if (fk < 2) return 0;
        const int slots = std::min(opt_batch, 16);
        return std::min({engine_rows, 64, slots * (1 + fk)});
    }
    const int max_c = std::min(opt_batch, 16);
    int max_r = 0;
    for (int c = 1; c <= max_c; ++c) {
        const int k = compute_cuda_batch_mtp_k(cfg, c, 64);
        if (k >= 2) max_r = std::max(max_r, c * (1 + k));
    }
    return std::min({engine_rows, 64, max_r});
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
/// Bounds store-only graph cache keys to 10 sizes while keeping total chunks minimal.
inline constexpr int next_keep_multi_draft_chunk(int remaining) noexcept {
    if (remaining <= 0) return 0;
    constexpr int kBuckets[] = {32, 24, 16, 12, 8, 6, 4, 3, 2, 1};
    for (int b : kBuckets) {
        if (b <= remaining) return b;
    }
    return 1;
}

}  // namespace strata::poly
