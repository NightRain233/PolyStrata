// src/poly/hip_batch_df2_adapt.hpp - Modular multi-user DFlash2 adaptive width/cost tracker
// and HIP Wave32 WMMA tile-lock policy extracted from main.cpp.
//
// Keeps main.cpp cleanly below monolith LOC caps while centralizing the (P, R) / (P, W) EMA cost
// tables for AMD HIP RDNA3/3.5 and the linear fallback model for CUDA/Metal/SYCL.
#pragma once

#include "dflash2_poly.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::poly {

struct BatchDf2Adaptive {
    enum : size_t { kBins = 14 };
    std::array<double, kBins> seen{};
    std::array<double, kBins> hit{};
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    enum : int { kMaxP = 8, kMaxR = 64, kMaxW = 8 };
    double draft_base_ms = 1.50;
    double draft_per_slot_ms = 0.50;
    double verify_base_ms = 15.5;
    double verify_per_slot_ms = 1.15;
    double verify_per_row_ms = 0.60;
    double verify_bias_ms = 0.0;
    std::array<std::array<double, kMaxR + 1>, kMaxP + 1> v_ema{};
    std::array<std::array<uint16_t, kMaxR + 1>, kMaxP + 1> v_seen{};
    std::array<std::array<double, kMaxW + 1>, kMaxP + 1> d_ema{};
    std::array<std::array<uint16_t, kMaxW + 1>, kMaxP + 1> d_seen{};
#else
    double draft_base_ms = 3.2;
    double draft_per_slot_ms = 0.40;
    double verify_base_ms = 17.5;
    double verify_per_row_ms = 0.80;
#endif
    std::array<int, DFlash2Drafter::kMaxBatchSlots + 1> last_w{};

    BatchDf2Adaptive() {
        constexpr std::array<double, kBins> kPrior{0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65,
                                                   0.75, 0.85, 0.92, 0.96, 0.98, 0.99, 0.997};
        for (size_t b = 0; b < kBins; ++b) {
            seen[b] = 16.0;
            hit[b] = 16.0 * kPrior[b];
        }
    }

    static size_t bin_of(float p) {
        if (!std::isfinite(p) || p < 0.0f) p = 0.0f;
        if (p < 0.9f) return static_cast<size_t>(std::clamp(static_cast<int>(p * 10.0f), 0, 8));
        constexpr std::array<float, 4> edge{0.95f, 0.98f, 0.99f, 0.998f};
        size_t b = 9;
        for (float e : edge) b += (p >= e ? 1u : 0u);
        return b;
    }

    double est(float p) const {
        const size_t b = bin_of(p);
        return hit[b] / seen[b];
    }

    void observe_tok(float p, bool acc) {
        const size_t b = bin_of(p);
        seen[b] += 1.0;
        hit[b] += acc ? 1.0 : 0.0;
        if (seen[b] > 1024.0) {
            seen[b] *= 0.5;
            hit[b] *= 0.5;
        }
    }

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    double fallback_verify_cost(int n_act, int R) const {
        const int p = std::max(1, n_act);
        const int extra = std::max(0, R - p);
        return std::max(8.0, verify_base_ms + verify_bias_ms + verify_per_slot_ms * static_cast<double>(p) +
                                 verify_per_row_ms * static_cast<double>(extra));
    }

    double verify_cost(int n_act, int R) const {
        if (n_act >= 1 && n_act <= kMaxP && R >= 1 && R <= kMaxR) {
            if (v_seen[static_cast<size_t>(n_act)][static_cast<size_t>(R)] > 0) {
                return v_ema[static_cast<size_t>(n_act)][static_cast<size_t>(R)];
            }
            int best_r = -1;
            int best_dist = INT_MAX;
            for (int r = 1; r <= kMaxR; ++r) {
                if (v_seen[static_cast<size_t>(n_act)][static_cast<size_t>(r)] > 0) {
                    const int dist = std::abs(r - R);
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_r = r;
                    }
                }
            }
            if (best_r > 0) {
                return std::max(8.0, v_ema[static_cast<size_t>(n_act)][static_cast<size_t>(best_r)] +
                                         verify_per_row_ms * static_cast<double>(R - best_r));
            }
        }
        return fallback_verify_cost(n_act, R);
    }

    double fallback_draft_cost(int n_act, int w) const {
        const int p = std::max(1, n_act);
        const int ww = std::max(1, w);
        return std::max(0.5, draft_base_ms +
                                 draft_per_slot_ms * static_cast<double>(p - 1) * (0.55 + 0.22 * static_cast<double>(ww)));
    }

    double draft_cost(int n_act, int w = 2) const {
        const int ww = std::clamp(w, 1, static_cast<int>(kMaxW));
        if (n_act >= 1 && n_act <= kMaxP) {
            if (d_seen[static_cast<size_t>(n_act)][static_cast<size_t>(ww)] > 0) {
                return d_ema[static_cast<size_t>(n_act)][static_cast<size_t>(ww)];
            }
            int best_w = -1;
            int best_dist = INT_MAX;
            for (int cw = 1; cw <= kMaxW; ++cw) {
                if (d_seen[static_cast<size_t>(n_act)][static_cast<size_t>(cw)] > 0) {
                    const int dist = std::abs(cw - ww);
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_w = cw;
                    }
                }
            }
            if (best_w > 0) {
                const double scale =
                    fallback_draft_cost(n_act, ww) / std::max(0.5, fallback_draft_cost(n_act, best_w));
                return std::max(0.5, d_ema[static_cast<size_t>(n_act)][static_cast<size_t>(best_w)] * scale);
            }
        }
        return fallback_draft_cost(n_act, ww);
    }

    void observe_verify(int n_act, int R, double ms, bool recorded = false) {
        if (recorded || n_act <= 0 || R <= 0 || ms <= 2.0 || ms > 80.0) return;
        const double fb = fallback_verify_cost(n_act, R);
        if (n_act <= kMaxP && R <= kMaxR) {
            uint16_t& cnt = v_seen[static_cast<size_t>(n_act)][static_cast<size_t>(R)];
            double& ema = v_ema[static_cast<size_t>(n_act)][static_cast<size_t>(R)];
            if (cnt == 0) {
                if (ms > std::max(60.0, 1.60 * fb)) return;
                ema = std::min(ms, 1.45 * fb);
                cnt = 1;
            } else {
                const double clamped = std::min(ms, 1.60 * ema);
                ema += 0.20 * (clamped - ema);
                if (cnt < 65000) ++cnt;
            }
            for (int r2 = 1; r2 <= kMaxR; ++r2) {
                if (r2 == R || v_seen[static_cast<size_t>(n_act)][static_cast<size_t>(r2)] < 2 || cnt < 2) continue;
                const double obs_slope = (ema - v_ema[static_cast<size_t>(n_act)][static_cast<size_t>(r2)]) /
                                         static_cast<double>(R - r2);
                if (obs_slope > 0.05 && obs_slope < 2.0) {
                    verify_per_row_ms =
                        std::clamp(verify_per_row_ms + 0.08 * (obs_slope - verify_per_row_ms), 0.20, 1.20);
                }
                break;
            }
            if (cnt >= 2) {
                const double base_fb = verify_base_ms + verify_per_slot_ms * static_cast<double>(n_act) +
                                       verify_per_row_ms * static_cast<double>(std::max(0, R - n_act));
                verify_bias_ms = std::clamp(verify_bias_ms + 0.05 * ((ema - base_fb) - verify_bias_ms), -4.0, 20.0);
            }
        }
    }

    void observe_draft(int n_act, int w, double ms) {
        if (n_act <= 0 || ms <= 0.2 || ms > 35.0) return;
        const int ww = std::clamp(w, 1, static_cast<int>(kMaxW));
        const double fb = fallback_draft_cost(n_act, ww);
        if (n_act <= kMaxP) {
            uint16_t& cnt = d_seen[static_cast<size_t>(n_act)][static_cast<size_t>(ww)];
            double& ema = d_ema[static_cast<size_t>(n_act)][static_cast<size_t>(ww)];
            if (cnt == 0) {
                if (ms > std::max(30.0, 2.20 * fb)) return;
                ema = std::min(ms, 1.80 * fb);
                cnt = 1;
            } else {
                const double clamped = std::min(ms, 1.80 * ema);
                ema += 0.20 * (clamped - ema);
                if (cnt < 65000) ++cnt;
            }
        }
    }
#else
    double verify_cost(int /*n_act*/, int R) const { return verify_base_ms + verify_per_row_ms * static_cast<double>(R); }
    double draft_cost(int n_act, int /*w*/ = 2) const {
        return draft_base_ms + draft_per_slot_ms * static_cast<double>(std::max(0, n_act - 1));
    }
    void observe_verify(int /*n_act*/, int R, double ms, bool /*recorded*/ = false) {
        if (R <= 0 || ms <= 2.0 || ms > 150.0) return;
        const double pred = verify_cost(1, R);
        const double err = ms - pred;
        verify_base_ms = std::clamp(verify_base_ms + 0.04 * err, 8.0, 40.0);
        if (R >= 4) {
            verify_per_row_ms = std::clamp(verify_per_row_ms + 0.002 * err, 0.35, 2.5);
        }
    }
    void observe_draft(int n_act, int /*w*/, double ms) {
        if (n_act <= 0 || ms <= 0.2 || ms > 40.0) return;
        const double pred = draft_cost(n_act, 2);
        const double err = ms - pred;
        draft_base_ms = std::clamp(draft_base_ms + 0.08 * err, 0.8, 12.0);
        if (n_act > 1) {
            draft_per_slot_ms = std::clamp(draft_per_slot_ms + 0.02 * err, 0.05, 3.0);
        }
    }
#endif
};

inline int batch_df2_max_neural_draft(int slots_p, int block_cap) noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (slots_p <= 2) return std::min(block_cap, 3);  // C=2: W<=3 -> R<=8 (moe_grouped<8> + k2048_lds + vhead<8>)
    if (slots_p <= 4) return std::min(block_cap, 3);  // C=4: W<=3 -> R<=16 (exact 16-row WMMA tiles + vhead<16>)
    return std::min(block_cap, 1);                    // C=6/8: W=1 -> R=12/16 (single 16-row WMMA tile)
#else
    if (slots_p <= 2) return std::min(block_cap, 5);
    if (slots_p <= 4) return std::min(block_cap, 4);
    return std::min(block_cap, 3);
#endif
}

inline bool batch_df2_skip_candidate_width(int slots_p, int cand_w, int draft_w) noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (slots_p == 2 && cand_w < 3 && draft_w >= 3) return true;
    if (slots_p == 4 && cand_w < 2 && draft_w >= 2) return true;
#else
    (void) slots_p; (void) cand_w; (void) draft_w;
#endif
    return false;
}

}  // namespace strata::poly
