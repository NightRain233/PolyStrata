// src/poly/batch_leviathan_ctx.hpp - Thread-local batch DFlash2 Leviathan stochastic draw bridge.
#pragma once

#include "dflash2_poly.hpp"

#include <cstdint>

namespace strata::poly {

/// Thread-local Leviathan stochastic draw bridge between Session (`main.cpp`), `Qwen4::draft_batch_blocks`,
/// and `DFlash2Drafter::draft_batch` (Metal).
/// Header-only (`inline`) so all backends compile cleanly without changing `Engine` or `Qwen4` signatures.
/// When `active == false` (default), `DFlash2Drafter::draft_batch` allocates 0 extra bytes and dispatches
/// the exact original 7-resource greedy selector kernel.
struct BatchDFlash2DrawContext {
    static constexpr int kMaxReqs = 64;
    static constexpr int kMaxDrafts = DFlash2Drafter::kMaxBlockDrafts;
    static constexpr int kTopK = DFlash2Drafter::kTopK;

    // Request inputs (written by caller before Engine::draft_batch_blocks):
    bool active = false;
    bool capture_unary = false;       ///< opt-in: capture F0 pre-sampling unary max-prob per (req, draft)
    int n_reqs = 0;
    int chunk_off = 0;                ///< chunk offset set per chunk by Qwen4::draft_batch_blocks
    float draw_temp[kMaxReqs] = {};   ///< >0: stochastic top-16 draw; <=0: greedy argmax in mixed batch
    uint64_t seed[kMaxReqs] = {};
    uint64_t counter[kMaxReqs] = {};

    // Draft outputs (populated by DFlash2Drafter::draft_batch when active):
    bool valid = false;
    bool unary_valid = false;
    bool unary_failed = false;
    int stride_d = 0;
    int top_k = kTopK;
    int32_t q_ids[kMaxReqs * kMaxDrafts * kTopK] = {};
    float q_p[kMaxReqs * kMaxDrafts * kTopK] = {};
    float unary_max[kMaxReqs * kMaxDrafts] = {};

    void clear() noexcept {
        if (active || n_reqs > 0) {
            const int m = (n_reqs > 0 && n_reqs <= kMaxReqs) ? n_reqs : kMaxReqs;
            for (int i = 0; i < m; ++i) {
                draw_temp[i] = 0.0f;
                seed[i] = 0;
                counter[i] = 0;
            }
        }
        if (capture_unary || unary_valid || unary_failed) {
            const int m = (n_reqs > 0 && n_reqs <= kMaxReqs) ? n_reqs : kMaxReqs;
            const int sd = (stride_d > 0 && stride_d <= kMaxDrafts) ? stride_d : kMaxDrafts;
            const size_t n_clear = size_t(m) * size_t(sd);
            for (size_t j = 0; j < n_clear; ++j) unary_max[j] = 0.0f;
        }
        active = false;
        capture_unary = false;
        n_reqs = 0;
        chunk_off = 0;
        valid = false;
        unary_valid = false;
        unary_failed = false;
        stride_d = 0;
        top_k = kTopK;
    }
};

inline BatchDFlash2DrawContext& batch_dflash2_draw_context() noexcept {
    thread_local BatchDFlash2DrawContext ctx;
    return ctx;
}

/// RAII guard that unconditionally clears the calling thread's `BatchDFlash2DrawContext` on scope exit.
struct BatchDFlash2DrawGuard {
    BatchDFlash2DrawGuard() noexcept = default;
    ~BatchDFlash2DrawGuard() noexcept { batch_dflash2_draw_context().clear(); }
    BatchDFlash2DrawGuard(const BatchDFlash2DrawGuard&) = delete;
    BatchDFlash2DrawGuard& operator=(const BatchDFlash2DrawGuard&) = delete;
};

/// Constant pre-draft probability proxy used by `BatchBudgetAllocator` and `MultiLaneDepthCalibrator`
/// on stochastic batch Leviathan steps (when `STRATA_POLY_LEVIATHAN_DCUT` is OFF).
/// Keeps per-lane `win_counts` strictly independent of current-step stochastic draft draws (zero
/// post-selection bias) while allowing prior-step calibration and cost modeling to optimize row budgets.
inline constexpr float kBatchLeviathanCausalProbs[16] = {
    0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f,
    0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f,
};

}  // namespace strata::poly
