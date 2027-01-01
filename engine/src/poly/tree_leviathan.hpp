// src/poly/tree_leviathan.hpp - Adaptive cross-lane PolyTreeSpec16 without-replacement residual
// Tree-Leviathan speculative drafting & mathematically lossless multi-sibling verification (TVD == 0).
//
// Pure C++20, zero GPU dependencies, zero heavy headers.
#pragma once

#include "poly_tree.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace strata::poly {

/// Pure ASCII, locale-independent quad-state parser for STRATA_POLY_BATCH_MINI_TREE:
/// - nullptr / empty / whitespace / "auto" / unrecognized -> -1 (use tier defaults)
/// - "0" / "off" / "false" / "no"                         -> 0  (off)
/// - "1" / "on" / "true" / "yes"                          -> 1  (legacy B <= 8 greedy mini-tree)
/// - "2" / "residual16" / "tree16" / "leviathan"          -> 2  (lossless residual PolyTreeSpec16 Tree-Leviathan)
inline int parse_batch_mini_tree_env(const char* v) noexcept {
    if (!v) return -1;
    auto is_sp = [](unsigned char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
    };
    while (*v && is_sp(static_cast<unsigned char>(*v))) ++v;
    const char* end = v;
    while (*end) ++end;
    while (end > v && is_sp(static_cast<unsigned char>(end[-1]))) --end;
    const size_t len = static_cast<size_t>(end - v);
    if (len == 0 || len >= 32) return -1;

    char buf[32];
    for (size_t i = 0; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(v[i]);
        buf[i] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
    }
    buf[len] = '\0';

    if (std::strcmp(buf, "auto") == 0) return -1;
    if (std::strcmp(buf, "0") == 0 || std::strcmp(buf, "off") == 0 ||
        std::strcmp(buf, "false") == 0 || std::strcmp(buf, "no") == 0) {
        return 0;
    }
    if (std::strcmp(buf, "1") == 0 || std::strcmp(buf, "on") == 0 ||
        std::strcmp(buf, "true") == 0 || std::strcmp(buf, "yes") == 0) {
        return 1;
    }
    if (std::strcmp(buf, "2") == 0 || std::strcmp(buf, "residual16") == 0 ||
        std::strcmp(buf, "tree16") == 0 || std::strcmp(buf, "leviathan") == 0) {
        return 2;
    }
    return -1;
}

/// Resolve effective batch mini-tree mode (0 = off, 1 = B<=8 mini-tree, 2 = residual PolyTreeSpec16).
/// Explicit env_mode in {0, 1, 2} always wins over tier defaults; otherwise tier_residual16 takes
/// precedence over tier_mini_tree.
inline int resolve_batch_mini_tree_mode(int env_mode, bool tier_mini_tree, bool tier_residual16) noexcept {
    if (env_mode >= 0 && env_mode <= 2) return env_mode;
    return tier_residual16 ? 2 : (tier_mini_tree ? 1 : 0);
}

/// Resolve whether greedy (T == 0) B<=8 batch mini-tree verify is enabled:
/// true when mode == 1 OR when tier default promoted mode to 2 (eff_env != 2) while
/// tier_mini_tree is also true (so default Ultra serves greedy T==0 with mini-tree and
/// stochastic T>0 with residual Tree16, while explicit STRATA_POLY_BATCH_MINI_TREE=2 keeps
/// legacy opt-in semantics).
inline bool resolve_batch_mini_tree_greedy_enabled(int eff_env, int mode, bool tier_mini_tree) noexcept {
    return mode == 1 || (mode == 2 && eff_env != 2 && tier_mini_tree);
}

/// Parse optional per-slot node budget override from STRATA_POLY_BATCH_MINI_TREE_M for mode == 2.
/// Accepts any positive integer >= 1 and clamps it to [4, 16]; returns 0 if null, empty,
/// non-positive, or unparseable (meaning use default graph-friendly budget).
inline int parse_batch_tree16_m_override(const char* v) noexcept {
    if (!v) return 0;
    auto is_sp = [](unsigned char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
    };
    while (*v && is_sp(static_cast<unsigned char>(*v))) ++v;
    if (*v < '0' || *v > '9') return 0;
    int val = 0;
    while (*v >= '0' && *v <= '9') {
        const int d = static_cast<int>(*v - '0');
        if (val < 1000) val = val * 10 + d;
        ++v;
    }
    while (*v && is_sp(static_cast<unsigned char>(*v))) ++v;
    if (*v != '\0' || val <= 0) return 0;
    return std::clamp(val, 4, 16);
}

/// Tri-state parser for STRATA_POLY_BATCH_MINI_TREE_M (mode == 2):
/// - nullptr / empty / whitespace-only -> -1 (use tier default)
/// - non-whitespace                    -> parse_batch_tree16_m_override(v) (0 or clamped [4, 16])
inline int parse_batch_tree16_m_env(const char* v) noexcept {
    if (!v) return -1;
    auto is_sp = [](unsigned char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
    };
    while (*v && is_sp(static_cast<unsigned char>(*v))) ++v;
    if (*v == '\0') return -1;
    return parse_batch_tree16_m_override(v);
}

/// Resolve effective per-slot node budget for STRATA_POLY_BATCH_MINI_TREE=2 (0 = auto fallback).
/// Explicit non-negative env_val always wins over tier_m and force_m3; otherwise force_m3 clears tier_m.
inline int resolve_batch_tree16_m(int env_val, bool force_m3, int tier_m) noexcept {
    if (env_val >= 0) return env_val;
    return force_m3 ? 0 : tier_m;
}

/// Resolve max concurrent sequences `n_act` for residual PolyTreeSpec16 (mode == 2):
/// explicit STRATA_POLY_BATCH_MINI_TREE=2 preserves the legacy [2..6] opt-in range;
/// otherwise STRATA_METAL_FORCE_M3 reverts to 6, and auto follows `tier_max_n_act`.
inline int resolve_batch_tree16_max_n_act(int env_mode, bool force_m3, int tier_max_n_act) noexcept {
    if (env_mode == 2) return 6;
    return force_m3 ? 6 : tier_max_n_act;
}

/// Resolve cross-lane fixed-R waterfill max nodes per slot for residual Tree16:
/// disabled (0) when STRATA_POLY_BATCH_MINI_TREE_M is explicitly set or STRATA_METAL_FORCE_M3 is on.
inline int resolve_batch_tree16_xlane_max_m(int env_m, bool force_m3, int tier_xlane_max_m) noexcept {
    if (env_m >= 0 || force_m3) return 0;
    return tier_xlane_max_m;
}

/// Resolved per-step Tree16 node budget, cross-lane ceiling, and DF2 draft-depth budget.
struct BatchTree16BudgetCfg {
    int m_target = 0;
    int xlane_max_m = 0;
    int nd_m = 0;
};

inline BatchTree16BudgetCfg resolve_batch_tree16_budget(bool active, int n_act, int m_ov,
                                                        int tier_xlane_max_m) noexcept {
    BatchTree16BudgetCfg c{};
    if (!active) return c;
    c.m_target = (m_ov >= 4 && m_ov <= 16) ? m_ov : std::clamp(16 / std::max(1, n_act), 4, 8);
    c.xlane_max_m = (c.m_target == 4) ? tier_xlane_max_m : 0;
    c.nd_m = (c.xlane_max_m > c.m_target && c.m_target == 4) ? c.xlane_max_m : c.m_target;
    return c;
}

/// Exact draft proposal distribution q used when sampling a speculative tree node u (u >= 1).
struct TreeNodeProposal {
    int32_t q_ids[16]{};
    float q_p[16]{};
    int q_n = 0;
};

/// Verified-ready per-slot residual Tree16 topology, tokens, and exact per-node proposal distributions.
struct ResidualTree16Slot {
    PolyTreeSpec16 tree{};
    int32_t toks[16]{};          ///< toks[0] = anchor; toks[1..tree.n-1] = drafts in DFS order
    TreeNodeProposal prop[16]{}; ///< prop[u] (u >= 1) = exact distribution q used to draw toks[u] from parent[u]
};

/// Read-only UMA/host view into the most recent completed batched DFlash2 selector state.
struct Df2BatchSelectorView {
    const float* hsel = nullptr;     ///< [n_reqs, stride_d, rank]
    const float* topval = nullptr;   ///< [n_reqs, stride_d, top_k]
    const int32_t* toptok = nullptr; ///< [n_reqs, stride_d, top_k]
    const void* pred_cb = nullptr;   ///< [vocab_size, rank] BF16 or Q4_0 (18B per 32 elems)
    const void* succ_cb = nullptr;   ///< [vocab_size, rank] BF16 or Q4_0 (18B per 32 elems)
    bool cb_q4 = false;
    int n_reqs = 0;
    int stride_d = 0;
    int rank = 0;
    int top_k = 16;
    int vocab_size = 0;
    float out_mult = 1.0f;
    float softcap = 0.0f;

    bool valid_for(int req_idx, int step_i) const noexcept {
        return hsel != nullptr && topval != nullptr && toptok != nullptr &&
               pred_cb != nullptr && succ_cb != nullptr &&
               req_idx >= 0 && req_idx < n_reqs &&
               step_i >= 0 && step_i < stride_d &&
               rank > 0 && (!cb_q4 || (rank & 31) == 0) &&
               top_k > 0 && top_k <= 16 && vocab_size > 0;
    }
};

/// Per-slot input to build_batch_residual_trees16().
struct ResidualTree16LaneInput {
    int32_t anchor = 0;
    const int32_t* main_toks = nullptr;  ///< [nd] main-spine draft tokens
    const int32_t* main_q_ids = nullptr; ///< [nd * q_stride_k] optional main-spine proposal token IDs
    const float* main_q_p = nullptr;     ///< [nd * q_stride_k] optional main-spine proposal probabilities
    int nd = 0;                          ///< main-spine draft count (0..7)
    int q_stride_k = 16;                 ///< top_k stride per draft step in main_q_ids / main_q_p (<= 16)
    float draw_temp = 1.0f;              ///< temperature for bilinear continuation softmax (> 0)
    int max_nodes_cap = 16;              ///< per-slot total node limit (1..16, bounded by rem_ctx / rem_new)
    int max_depth_cap = 7;               ///< per-slot max node depth (0..7, bounded by rem_new - 1 / rem_ctx - 1)
    int elig_idx = -1;                   ///< index in Df2BatchSelectorView [0..n_reqs-1], or -1 if unavailable
    std::mt19937_64* rng = nullptr;      ///< per-slot RNG for WoR sibling and continuation draws
};

/// Outcome of verifying K ordered sibling proposals against a single target distribution.
struct ResidualVerifyResult {
    bool accepted = false;
    int accepted_child_idx = -1; ///< index in [0..n_sibs-1] when accepted == true, else -1
    int32_t token = 0;           ///< accepted sibling token or exact residual replacement token
};

/// Exact bilinear row scoring matching dflash2.metal's df2_select_batch_kernel (both BF16 and Q4_0).
/// Computes logits for candidate row (req_idx, step_i) given predecessor token `prev_tok`, applies
/// `out_mult` and `softcap`, and runs temperature softmax at `draw_temp` into normalized `out_prop`.
bool score_df2_bilinear_row(const Df2BatchSelectorView& view, int req_idx, int step_i,
                            int32_t prev_tok, float draw_temp, TreeNodeProposal& out_prop) noexcept;

/// Exact without-replacement categorical draw from normalized base distribution `(base_ids, base_p, base_n)`
/// excluding `excluded[0..n_excl-1]`.
/// Returns false (without mutating `rng`) if remaining normalized probability mass <= 1e-7.
/// Otherwise samples `tok_out` using `rng` and writes the exact renormalized WoR distribution into `out_prop`.
bool sample_wor_distribution(const int32_t* base_ids, const float* base_p, int base_n,
                             const int32_t* excluded, int n_excl,
                             std::mt19937_64& rng,
                             int32_t& tok_out, TreeNodeProposal& out_prop) noexcept;

/// Build F_0-measurable adaptive without-replacement residual PolyTreeSpec16 trees across `n_act`
/// active lanes within total row budget `r_target`.
///
/// Modes:
/// - When `slot_budget` is in [4, 8] and `xlane_max_m > slot_budget` (`<= 8`, `n_act >= 2`):
///   fixed-`R` cross-lane waterfill with per-slot bounds `[max(2, slot_budget - 1), xlane_max_m]`
///   (e.g., `slot_budget=4, xlane_max_m=5` -> `n_i in [3, 5]`, `sum(n_i) == 16`).
/// - When `slot_budget` is in [4, 8] and `xlane_max_m <= slot_budget`: per-slot fixed-budget unified
///   marginal-gain spine-vs-branch allocation (`cap_i = min(slot_budget, max_nodes_cap)`), keeping
///   total rows constant for Metal ICB graph replay while dynamically trading dead spine tail for
///   high-value residual branches.
/// - Otherwise (`slot_budget <= 0 || slot_budget > 8`): full main-spine preservation + cross-lane
///   marginal-gain waterfill up to `r_target`.
///
/// Guarantees:
/// - All branch parent nodes are restricted to {0, 1} => max_branch_slot <= 2 and depth <= 7 (n_keep <= 8).
/// - Filtration-exact: every off-spine token is drawn strictly AFTER its node is chosen for inclusion,
///   and its exact proposal distribution q^(u) is stored in out_slots[i].prop[u].
/// - Canonical spine-first pre-order DFS ordering via rebuild_poly_tree16_dfs() preserving exact
///   WOR sibling order [main, R2, R3] at root and [Spine2, D1, D1_3] at depth-1.
/// Returns total row count across all `n_act` slots.
int build_batch_residual_trees16(const ResidualTree16LaneInput* lanes, int n_act,
                                 const Df2BatchSelectorView* sel_view, int r_target,
                                 std::vector<ResidualTree16Slot>& out_slots,
                                 int slot_budget = 0,
                                 int xlane_max_m = 0);

/// Strictly lossless (TVD == 0) multi-sibling sequential residual Tree-Leviathan verifier.
/// Given a normalized double-precision target distribution `(cand_ids[0..n_cand-1], target_p[0..n_cand-1])`
/// and `n_sibs` ordered sibling drafts `(sib_toks[m], sib_props[m])`:
/// - Iterates m = 0..n_sibs-1 against running residual target `cur_p`:
///   - Accepts sib_toks[m] with exact probability min(1, cur_p(d_m) / q^(m)(d_m)).
///   - On rejection, replaces cur_p <- norm(max(0, cur_p - q^(m))).
/// - If all siblings reject (or numerical tie exhausts residual mass), draws the replacement token
///   directly from the final normalized `cur_p`.
inline ResidualVerifyResult verify_residual_siblings_dist(
    const int32_t* cand_ids, const double* target_p, int n_cand, int n_vocab,
    const int32_t* sib_toks, const TreeNodeProposal* sib_props, int n_sibs,
    std::mt19937_64& rng) {
    ResidualVerifyResult out{};
    if (!cand_ids || !target_p || n_cand <= 0) return out;

    constexpr int kStackCand = 128;
    double cur_stack[kStackCand];
    double res_stack[kStackCand];
    std::vector<double> cur_heap;
    std::vector<double> res_heap;
    double* cur_p = cur_stack;
    double* res_p = res_stack;
    if (n_cand > kStackCand) {
        cur_heap.resize(static_cast<size_t>(n_cand));
        res_heap.resize(static_cast<size_t>(n_cand));
        cur_p = cur_heap.data();
        res_p = res_heap.data();
    }

    double cur_sum = 0.0;
    for (int i = 0; i < n_cand; ++i) {
        const double pv = (std::isfinite(target_p[i]) && target_p[i] > 0.0) ? target_p[i] : 0.0;
        cur_p[i] = pv;
        cur_sum += pv;
    }
    if (!(cur_sum > 0.0) || !std::isfinite(cur_sum)) {
        out.token = cand_ids[0];
        return out;
    }
    if (std::abs(cur_sum - 1.0) > 1e-12) {
        const double inv = 1.0 / cur_sum;
        for (int i = 0; i < n_cand; ++i) cur_p[i] *= inv;
    }

    auto sample_from = [&](const double* dist, int n) -> int32_t {
        double tot = 0.0;
        int last_pos = 0;
        for (int i = 0; i < n; ++i) {
            if (dist[i] > 0.0) {
                tot += dist[i];
                last_pos = i;
            }
        }
        if (!(tot > 0.0) || !std::isfinite(tot)) return cand_ids[0];
        const double target = std::generate_canonical<double, 53>(rng) * tot;
        double cum = 0.0;
        for (int i = 0; i < n; ++i) {
            if (dist[i] > 0.0) {
                cum += dist[i];
                if (target < cum) return cand_ids[i];
            }
        }
        return cand_ids[last_pos];
    };

    if (sib_toks != nullptr && n_sibs > 0) {
        for (int m = 0; m < n_sibs; ++m) {
            const int32_t d_m = sib_toks[m];
            int32_t q_id[16]{};
            double q_p[16]{};
            int q_cnt = 0;
            double q_sum = 0.0;
            int32_t q_min_id = INT32_MAX;
            int32_t q_max_id = -1;

            if (sib_props != nullptr && sib_props[m].q_n > 0) {
                const int lim = std::min(sib_props[m].q_n, 16);
                for (int j = 0; j < lim; ++j) {
                    const int32_t id = sib_props[m].q_ids[j];
                    const float qp = sib_props[m].q_p[j];
                    if (id < 0 || (n_vocab > 0 && id >= n_vocab) || !(qp > 0.0f) || !std::isfinite(qp)) continue;
                    q_sum += static_cast<double>(qp);
                    int at = -1;
                    for (int k = 0; k < q_cnt; ++k) {
                        if (q_id[k] == id) {
                            at = k;
                            break;
                        }
                    }
                    if (at >= 0) {
                        q_p[at] += static_cast<double>(qp);
                    } else if (q_cnt < 16) {
                        q_id[q_cnt] = id;
                        q_p[q_cnt] = static_cast<double>(qp);
                        ++q_cnt;
                        if (id < q_min_id) q_min_id = id;
                        if (id > q_max_id) q_max_id = id;
                    }
                }
            }

            if (!(q_sum > 0.0) || !std::isfinite(q_sum)) {
                q_cnt = 0;
                if (d_m >= 0 && (n_vocab <= 0 || d_m < n_vocab)) {
                    q_id[0] = d_m;
                    q_p[0] = 1.0;
                    q_cnt = 1;
                    q_min_id = q_max_id = d_m;
                }
            } else {
                const double inv_q = 1.0 / q_sum;
                for (int k = 0; k < q_cnt; ++k) q_p[k] *= inv_q;
            }

            double p_d = 0.0;
            for (int i = 0; i < n_cand; ++i) {
                if (cand_ids[i] == d_m) {
                    p_d = cur_p[i];
                    break;
                }
            }
            double q_d = 0.0;
            for (int k = 0; k < q_cnt; ++k) {
                if (q_id[k] == d_m) {
                    q_d = q_p[k];
                    break;
                }
            }

            const double u_acc = std::generate_canonical<double, 53>(rng);
            if (q_d > 0.0 && p_d > 0.0 && (p_d >= q_d || u_acc * q_d < p_d)) {
                out.accepted = true;
                out.accepted_child_idx = m;
                out.token = d_m;
                return out;
            }

            // Compute exact normalized residual cur_p <- norm(max(0, cur_p - q^(m))).
            double z = 0.0;
            if (q_cnt == 1) {
                const int32_t qid0 = q_id[0];
                const double qp0 = q_p[0];
                for (int i = 0; i < n_cand; ++i) {
                    const double r = (cand_ids[i] == qid0) ? std::max(0.0, cur_p[i] - qp0) : cur_p[i];
                    res_p[i] = r;
                    z += r;
                }
            } else {
                for (int i = 0; i < n_cand; ++i) {
                    const int32_t id = cand_ids[i];
                    double qx = 0.0;
                    if (id >= q_min_id && id <= q_max_id) {
                        for (int k = 0; k < q_cnt; ++k) {
                            if (q_id[k] == id) {
                                qx = q_p[k];
                                break;
                            }
                        }
                    }
                    const double r = std::max(0.0, cur_p[i] - qx);
                    res_p[i] = r;
                    z += r;
                }
            }

            if (z > 0.0 && std::isfinite(z)) {
                const double inv_z = 1.0 / z;
                for (int i = 0; i < n_cand; ++i) cur_p[i] = res_p[i] * inv_z;
            } else {
                // Degenerate numerical tie (cur_p == q^(m) everywhere): stop and draw from current cur_p.
                break;
            }
        }
    }

    out.accepted = false;
    out.accepted_child_idx = -1;
    out.token = sample_from(cur_p, n_cand);
    return out;
}

}  // namespace strata::poly
