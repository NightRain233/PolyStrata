// src/poly/swap_accept_accounting.hpp - pure helpers for (A) scale-aligning the MTP draft layer's
// prefill accounting against trunk layers during shrink_cache() / grow_cache(), and (B) recording
// speculative window expert picks so only accepted tokens count toward d_use_ / use_ / recent_ and
// follow() decay.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace strata::poly {

/// Aggregate trunk vs. draft expert accounting statistics over all cacheable MoE experts.
struct DraftPrefillInputs {
    double trunk_prior_sum = 0.0;
    double trunk_use_sum = 0.0;
    double trunk_recent_sum = 0.0;
    double trunk_prompt_use_sum = 0.0;
    int64_t trunk_count = 0;

    double draft_prior_sum = 0.0;
    double draft_use_sum = 0.0;
    double draft_recent_sum = 0.0;
    int64_t draft_count = 0;

    bool has_prior = false;
};

/// Scale-alignment factors applied to cacheable draft-layer experts (il == n_layer_) when prefill
/// has incremented trunk counters while the draft layer did not run.
struct DraftPrefillScale {
    bool active = false;
    double use_scale = 1.0;
    double use_add_base = 0.0;
    double recent_add_base = 0.0;
    double prompt_use_add_base = 0.0;
    double mean_draft_prior = 0.0;
    bool use_prior_weight = false;

    double prior_weight(double prior_e) const noexcept {
        if (!use_prior_weight || mean_draft_prior <= 0.0) return 1.0;
        const double p = (std::isfinite(prior_e) && prior_e > 0.0) ? prior_e : 0.0;
        return p / mean_draft_prior;
    }

    double aligned_prior_plus_use(double prior_e, double use_e) const noexcept {
        const double p = (std::isfinite(prior_e) && prior_e > 0.0) ? prior_e : 0.0;
        const double u = (std::isfinite(use_e) && use_e > 0.0) ? use_e : 0.0;
        const double base = p + u;
        if (!active) return base;
        return base * use_scale + use_add_base;
    }

    double recent_add(double prior_e) const noexcept {
        if (!active || recent_add_base <= 0.0) return 0.0;
        return recent_add_base * prior_weight(prior_e);
    }

    double prompt_use_add(double prior_e) const noexcept {
        if (!active || prompt_use_add_base <= 0.0) return 0.0;
        return prompt_use_add_base * prior_weight(prior_e);
    }

    void apply_to_held(double prior_e, double use_e, bool has_recent, float& rec, int64_t& pr) const noexcept {
        if (!active) return;
        constexpr double kMaxI64Safe = 4.6116860184273879e18;   // 2^62, safely inside int64_t
        const double aligned_pr = aligned_prior_plus_use(prior_e, use_e);
        pr = static_cast<int64_t>(std::llround(std::clamp(aligned_pr, 0.0, kMaxI64Safe)));
        if (has_recent) rec += static_cast<float>(recent_add(prior_e));
    }

    double grow_used(bool align, double prior_e, double use_e, bool add_prompt, double prompt_e,
                     bool add_recent, double recent_e) const noexcept {
        const bool do_align = active && align;
        double used = do_align ? aligned_prior_plus_use(prior_e, use_e) : (prior_e + use_e);
        if (add_prompt) {
            used += 10.0 * (prompt_e + (do_align ? prompt_use_add(prior_e) : 0.0));
        }
        if (add_recent) {
            used += recent_e + (do_align ? recent_add(prior_e) : 0.0);
        }
        return used;
    }
};

inline double sanitize_nonneg_sum(double x) noexcept {
    return (std::isfinite(x) && x > 0.0) ? x : 0.0;
}

/// Computes neutral scale alignment so draft-layer experts compete on the same scale as trunk
/// experts after prefill without suppressing trunk hotness or over-boosting draft experts above
/// the trunk mean.
inline DraftPrefillScale compute_draft_prefill_scale(const DraftPrefillInputs& in) noexcept {
    DraftPrefillScale out{};
    if (in.trunk_count <= 0 || in.draft_count <= 0) return out;

    const double t_prior = sanitize_nonneg_sum(in.trunk_prior_sum);
    const double t_use = sanitize_nonneg_sum(in.trunk_use_sum);
    const double t_recent = sanitize_nonneg_sum(in.trunk_recent_sum);
    const double t_prompt_use = sanitize_nonneg_sum(in.trunk_prompt_use_sum);

    const double d_prior = sanitize_nonneg_sum(in.draft_prior_sum);
    const double d_use = sanitize_nonneg_sum(in.draft_use_sum);
    const double d_recent = sanitize_nonneg_sum(in.draft_recent_sum);

    const double t_cnt = static_cast<double>(in.trunk_count);
    const double d_cnt = static_cast<double>(in.draft_count);

    const double trunk_use_per_exp = t_use / t_cnt;
    const double trunk_recent_per_exp = t_recent / t_cnt;
    const double trunk_prompt_use_per_exp = t_prompt_use / t_cnt;
    const double draft_use_per_exp = d_use / d_cnt;
    const double draft_recent_per_exp = d_recent / d_cnt;

    if (draft_use_per_exp >= trunk_use_per_exp && draft_recent_per_exp >= trunk_recent_per_exp) {
        return out;
    }

    if (in.has_prior && t_prior > 0.0 && d_prior > 0.0) {
        const double trunk_ratio = (t_prior + t_use) / t_prior;
        const double draft_ratio = (d_prior + d_use) / d_prior;
        const double denom = draft_ratio > 1.0 ? draft_ratio : 1.0;
        const double raw_scale = trunk_ratio / denom;
        out.active = true;
        out.use_scale = std::clamp(std::isfinite(raw_scale) ? raw_scale : 1.0, 1.0, 1000.0);
        out.use_add_base = 0.0;
        out.recent_add_base = std::max(0.0, trunk_recent_per_exp - draft_recent_per_exp);
        out.prompt_use_add_base = std::max(0.0, trunk_prompt_use_per_exp);
        out.mean_draft_prior = d_prior / d_cnt;
        out.use_prior_weight = true;
        return out;
    }

    // Unprofiled fallback (including multi-turn prefills after earlier decode tokens):
    // align draft experts to trunk mean whenever trunk has been observed more than draft.
    if (trunk_use_per_exp > draft_use_per_exp || trunk_recent_per_exp > draft_recent_per_exp) {
        out.active = true;
        out.use_scale = 1.0;
        out.use_add_base = std::max(0.0, trunk_use_per_exp - draft_use_per_exp);
        out.recent_add_base = std::max(0.0, trunk_recent_per_exp - draft_recent_per_exp);
        out.prompt_use_add_base = std::max(0.0, trunk_prompt_use_per_exp);
        out.mean_draft_prior = 0.0;
        out.use_prior_weight = false;
        return out;
    }

    return out;
}

static constexpr int kWinKeepMaxRows = 16;

/// Trivially copyable accepted-row index list passed by value into the GPU pick-counting kernel.
struct WinKeepRows {
    int n = 0;
    int8_t idx[kWinKeepMaxRows] = {};
};
static_assert(std::is_trivially_copyable_v<WinKeepRows>,
              "WinKeepRows must be trivially copyable for pass-by-value kernel launch");

inline WinKeepRows build_win_keep_rows(int n, bool tree_verify, const int8_t* path_idx) noexcept {
    WinKeepRows kr{};
    const int clamped = n <= 0 ? 0 : (n < kWinKeepMaxRows ? n : kWinKeepMaxRows);
    kr.n = clamped;
    for (int i = 0; i < clamped; ++i) {
        kr.idx[i] = (tree_verify && path_idx != nullptr) ? path_idx[i] : static_cast<int8_t>(i);
    }
    return kr;
}

inline bool win_keep_contains_row(const WinKeepRows& kr, int row) noexcept {
    const int kn = kr.n <= 0 ? 0 : (kr.n < kWinKeepMaxRows ? kr.n : kWinKeepMaxRows);
    for (int i = 0; i < kn; ++i) {
        if (static_cast<int>(kr.idx[i]) == row) return true;
    }
    return false;
}

/// Deferred host-routed expert pick recorded during Engine::window() until Engine::keep() commits.
struct WinHostPick {
    int il = 0;
    int row = 0;
    int32_t e = 0;
};

/// Returns the token count to pass to Engine::follow() for recent_ exponential decay.
inline int compute_follow_decay_tokens(bool windowed, int run_n, int moe_stage_min_rows,
                                       int last_kept_tokens) noexcept {
    if (run_n <= 0 || run_n >= moe_stage_min_rows) return 0;
    if (windowed && last_kept_tokens > 0) return last_kept_tokens;
    return run_n;
}

/// Returns the predicted written-token count for kick_async_rank() during Engine::draft().
inline int compute_draft_pred_written(int draft_step_i, int opt_window, int last_kept_tokens) noexcept {
    if (last_kept_tokens > 0) return last_kept_tokens;
    const int cap = opt_window > 1 ? opt_window : 1;
    const int guess = draft_step_i + 2;
    return guess < 1 ? 1 : (guess < cap ? guess : cap);
}

/// GPU window-pick deferral kernels (defined in kernels.cu; SYCL stubs in sycl/src/poly/unported.cpp).
void record_window_picks(const int32_t* ids, int rr, int32_t* win_layer_ids, void* stream);
void count_window_picks_accepted(int32_t* d_win_ids, int n_layers, int max_rows, int n_used, int n_expert,
                                 WinKeepRows keep, int32_t* d_use, void* stream);

}  // namespace strata::poly
