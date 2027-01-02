// src/poly/solo_tree16_leviathan.hpp - Lossless C=1 Solo Multi-Branch Residual Tree16-Leviathan (TVD == 0).
//
// Filtration-safe without-replacement tree construction from Metal UMA DFlash2 selector buffers and
// multi-sibling residual rejection sampling verification (SpecInfer Theorem 4.2). Zero new Metal shaders,
// zero new engine switches (reuses STRATA_METAL_TREE_VERIFY=2|residual, STRATA_METAL_TREE_MAX_N,
// STRATA_POLY_TREE_WIDTH, STRATA_POLY_TREE_DECAY, and draw_temp_scale).
#pragma once

#include "dflash2_poly.hpp"
#include "poly_tree.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace strata::poly {

enum class SoloTree16Mode {
    kOff = 0,
    kGreedyOnly = 1,
    kResidual = 2,
};

/// Exact without-replacement proposal distribution q_j from which a tree child token was drawn.
struct SoloTree16Proposal {
    int32_t q_ids[16] = {};
    float q_p[16] = {};
    int q_n = 0;
};

/// Built B<=16 DFS-ordered residual speculative tree and per-node exact proposal distributions.
struct SoloResidualTree16Result {
    bool valid = false;
    PolyTreeSpec16 tree{};
    int32_t tokens[PolyTreeSpec16::kMaxN] = {};       ///< [0] = anchor, [1..n-1] = DFS draft tokens
    float probs[PolyTreeSpec16::kMaxN] = {};          ///< [0] = 1.0f, [1..n-1] = base conditional prob
    SoloTree16Proposal prop[PolyTreeSpec16::kMaxN]{}; ///< prop[v] = exact q_j from which tokens[v] was drawn (v >= 1)
};

/// Pure tri-state parser for STRATA_METAL_TREE_VERIFY:
/// - nullptr / "" / whitespace-only -> -1 (unset; follow tier default)
/// - "1" / "on" / "true" (case-insensitive, trimmed) -> static_cast<int>(SoloTree16Mode::kGreedyOnly)
/// - "2" / "residual" / "leviathan" (case-insensitive, trimmed) -> static_cast<int>(SoloTree16Mode::kResidual)
/// - any other non-empty token ("0", "off", "false", invalid) -> static_cast<int>(SoloTree16Mode::kOff)
inline int parse_metal_tree_verify_tri_env(const char* raw) noexcept {
    if (!raw) return -1;
    auto is_sp = [](unsigned char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (*raw && is_sp(static_cast<unsigned char>(*raw))) ++raw;
    const char* end = raw;
    while (*end) ++end;
    while (end > raw && is_sp(static_cast<unsigned char>(end[-1]))) --end;
    const size_t len = static_cast<size_t>(end - raw);
    if (len == 0) return -1;
    if (len >= 16) return static_cast<int>(SoloTree16Mode::kOff);

    auto ieq = [&](const char* lower_lit) noexcept {
        for (size_t i = 0; i < len; ++i) {
            if (lower_lit[i] == '\0') return false;
            const char c = raw[i];
            const char lo = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
            if (lo != lower_lit[i]) return false;
        }
        return lower_lit[len] == '\0';
    };
    if (ieq("1") || ieq("on") || ieq("true")) return static_cast<int>(SoloTree16Mode::kGreedyOnly);
    if (ieq("2") || ieq("residual") || ieq("leviathan")) return static_cast<int>(SoloTree16Mode::kResidual);
    return static_cast<int>(SoloTree16Mode::kOff);
}

/// Parse STRATA_METAL_TREE_VERIFY:
/// - nullptr / "" / "0" / "off" / "false" -> kOff
/// - "1" / "on" / "true" -> kGreedyOnly (byte-identical legacy greedy Tree16)
/// - "2" / "residual" / "leviathan" (case-insensitive) -> kResidual (greedy T<=0 + residual Leviathan T>0)
/// - any other value -> kOff (fail closed)
SoloTree16Mode parse_metal_tree_verify_env(const char* raw) noexcept;

/// True when process env STRATA_METAL_TREE_VERIFY parses to SoloTree16Mode::kResidual.
bool metal_tree_verify_residual_env_enabled() noexcept;

/// Effective Metal solo Tree16 mode: explicit non-empty STRATA_METAL_TREE_VERIFY > Metal tier default.
SoloTree16Mode resolve_metal_tree_verify_mode() noexcept;

/// True iff resolve_metal_tree_verify_mode() == SoloTree16Mode::kResidual.
bool metal_tree_verify_residual_active() noexcept;

/// Resolve target Tree16 node cap in {8, 12, 16}:
/// - explicit STRATA_METAL_TREE_MAX_N: >=14 -> 16, >=10 -> 12, else 8
/// - unset: default 8 across all modes (zero extra verify latency on M=8; explicit 12/16 still honored)
int resolve_solo_tree16_max_nodes(SoloTree16Mode mode, const char* max_n_raw) noexcept;

/// Depth-aware sibling width cap for filtration-safe without-replacement expansion.
int solo_tree16_width_cap_for_depth(int dep, int max_width) noexcept;

/// Host bilinear candidate scorer matching dflash2.metal's df2_score_candidates<Q4> for BF16 and Q4_0 codebooks.
void score_df2_bilinear_row(const DFlash2Drafter::SoloDf2SelectorView& view, int32_t prev_tok, int depth_row,
                            float out_scores[16]) noexcept;

/// Pre-order DFS renumbering that strictly preserves chronological child draw order (`raw_ch[r][0..raw_nch[r]-1]`).
/// NEVER sorts siblings by probability (preserving filtration safety / TVD == 0).
void rebuild_solo_tree16_dfs_preserve_order(int n_nodes, const int8_t* raw_par, const uint8_t raw_ch[16][16],
                                            const uint8_t* raw_nch, const int32_t* raw_tok, const float* raw_prob,
                                            const SoloTree16Proposal* raw_prop,
                                            SoloResidualTree16Result& out) noexcept;

/// Build a filtration-safe without-replacement residual Tree16 of up to `max_nodes` nodes (`2..16`)
/// directly from DFlash2's Metal UMA selector inputs (`hsel`, `topval`, `toptok`, `pred_cb`, `succ_cb`).
bool build_solo_residual_tree16(const DFlash2Drafter::SoloDf2SelectorView& view, int32_t anchor, int max_nodes,
                                int max_width, float depth_decay, float draw_temp, uint64_t seed, uint64_t counter,
                                SoloResidualTree16Result& out) noexcept;

/// Outcome of walking a built residual Tree16 with multi-sibling residual rejection sampling.
struct SoloResidualTree16VerifyResult {
    int32_t next_token = 0;
    int kept_n = 1;
    int right = 0;
    bool more = true;
    bool any_override = false;
    PolyCommitPath cpath{};
    int32_t acc_toks[PolyTreeSpec16::kMaxN] = {};
};

/// Exact multi-sibling residual tree verification loop shared by `serve()` (`emit_on_reject == false`)
/// and `serve_batch()` solo (`emit_on_reject == true`).
///
/// Precondition:
/// - `w[0..n-1]` holds the verified window tokens (`w[0]` = anchor, `w[1..n-1]` = DFS draft tokens matching `res_tree`).
/// - Every parent's children in `res_tree.tree` appear at ascending DFS indices in exact chronological draw order.
///
/// Callbacks:
/// - `next_forced(int32_t& forced) -> bool`: true if think-budget forces `forced` at the current step.
/// - `verify_siblings(int row, const int32_t* child_toks, const int32_t* const* q_ids, const float* const* q_p,
///                    const int* q_n, int n_children, int32_t& tok_out, int& acc_idx) -> bool`:
///   executes multi-sibling residual rejection sampling (or bonus token draw when `n_children == 0`).
/// - `observe_tok(int32_t tok_out)`: observes each verified/bonus token once into think-budget/grammar.
/// - `emit_tok(int32_t tok_out) -> bool`: emits token and returns false if generation ends (EOS/max_new/cancel).
/// - `on_accept_keep(int32_t tok_out)`: called when an accepted child is committed into kept history (`more == true`).
template <class NextForcedFn, class VerifySiblingsFn, class ObserveTokenFn, class EmitTokenFn, class OnAcceptKeepFn>
inline SoloResidualTree16VerifyResult run_solo_residual_tree16_verify(
    const SoloResidualTree16Result& res_tree, const int32_t* w, int n, bool emit_on_reject,
    NextForcedFn&& next_forced, VerifySiblingsFn&& verify_siblings, ObserveTokenFn&& observe_tok,
    EmitTokenFn&& emit_tok, OnAcceptKeepFn&& on_accept_keep) {
    SoloResidualTree16VerifyResult out{};
    out.cpath.idx[0] = 0;
    out.acc_toks[0] = w[0];
    out.kept_n = 1;
    out.right = 0;
    out.more = true;
    out.any_override = false;

    const PolyTreeSpec16& tree = res_tree.tree;
    const int lim = (n < (int) tree.n) ? n : (int) tree.n;
    int cur = 0;

    while (true) {
        int ch_idx[PolyTreeSpec16::kMaxN];
        int32_t ch_tok[PolyTreeSpec16::kMaxN];
        const int32_t* ch_q_ids[PolyTreeSpec16::kMaxN];
        const float* ch_q_p[PolyTreeSpec16::kMaxN];
        int ch_q_n[PolyTreeSpec16::kMaxN];
        int nc = 0;
        for (int b = cur + 1; b < lim; ++b) {
            if ((int) tree.parent[b] == cur) {
                ch_idx[nc] = b;
                ch_tok[nc] = w[b];
                ch_q_ids[nc] = res_tree.prop[b].q_ids;
                ch_q_p[nc] = res_tree.prop[b].q_p;
                ch_q_n[nc] = res_tree.prop[b].q_n;
                ++nc;
            }
        }

        int32_t forced = -1;
        int32_t tok_out = 0;
        int acc_idx = -1;
        bool acc = false;
        if (next_forced(forced)) {
            out.any_override = true;
            tok_out = forced;
            for (int j = 0; j < nc; ++j) {
                if (ch_tok[j] == forced) {
                    acc_idx = j;
                    acc = true;
                    break;
                }
            }
        } else {
            acc = verify_siblings(cur, ch_tok, ch_q_ids, ch_q_p, ch_q_n, nc, tok_out, acc_idx);
        }

        observe_tok(tok_out);
        out.next_token = tok_out;

        if (emit_on_reject) {
            out.more = emit_tok(tok_out);
            if (acc && acc_idx >= 0 && acc_idx < nc) {
                ++out.right;
                if (!out.more) break;
                const int matched = ch_idx[acc_idx];
                on_accept_keep(tok_out);
                out.cpath.idx[out.kept_n] = static_cast<int8_t>(matched);
                out.acc_toks[out.kept_n] = w[matched];
                ++out.kept_n;
                cur = matched;
            } else {
                break;
            }
        } else {
            if (acc && acc_idx >= 0 && acc_idx < nc) {
                out.more = emit_tok(tok_out);
                if (!out.more) break;
                const int matched = ch_idx[acc_idx];
                on_accept_keep(tok_out);
                out.cpath.idx[out.kept_n] = static_cast<int8_t>(matched);
                out.acc_toks[out.kept_n] = w[matched];
                ++out.kept_n;
                ++out.right;
                cur = matched;
            } else {
                break;
            }
        }
    }
    return out;
}

/// Host-side input descriptor for `Engine::arm_solo_tree16_presubmit()`.
/// Left uninitialized on default construction so `try_arm_solo_tree16_presubmit()` avoids
/// zero-filling 2.6 KB of unused `q_ids`/`q_p`/`u_hi`/`u_lo` every decode step.
struct SoloTree16PresubmitInput {
    int t;                                         ///< Tree16 node count (2..16)
    int mode;                                      ///< 0 = Greedy (d_picks), 1 = Residual Leviathan (d_topk)
    int top_k;                                     ///< active top_k (1..64 for mode == 1)
    float temperature;                             ///< sampling temperature (> 0 for mode == 1)
    float top_p;                                   ///< top_p threshold
    float min_p;                                   ///< min_p threshold
    int max_emit;                                  ///< maximum kept_n allowed by remaining token budget
    int n_stops;                                   ///< number of stop token IDs (0..32)
    int32_t stop_toks[32];                         ///< EOS / stop token IDs triggering CPU fallback
    int32_t win_tok[PolyTreeSpec16::kMaxN];        ///< window tokens [0..t-1]
    int8_t parent[PolyTreeSpec16::kMaxN];          ///< DFS parent array matching PolyTreeSpec16::parent
    int32_t q_n[PolyTreeSpec16::kMaxN];            ///< proposal support size per node (mode == 1)
    int32_t q_ids[PolyTreeSpec16::kMaxN][16];      ///< proposal token IDs per node (mode == 1)
    float q_p[PolyTreeSpec16::kMaxN][16];          ///< proposal probabilities per node (mode == 1)
    float u_hi[32];                                ///< high float part of pre-drawn canonical uniforms
    float u_lo[32];                                ///< low float part of pre-drawn canonical uniforms
};

/// Certified GPU verify outcome returned by `Engine::consume_solo_tree16_presubmit()`.
struct SoloTree16PresubmitResult {
    int kept_n = 1;
    int32_t next_token = 0;
    int right = 0;
    int emitted_right = 0;
    int rng_draws = 0;
    bool cancelled_mid_step = false;
    PolyCommitPath cpath{};
    int32_t acc_toks[PolyTreeSpec16::kMaxN] = {};
};

/// Host-side input descriptor for Stage-2 (T2) bidirectional cross-queue pre-submit
/// (`Engine::try_solo_tree16_t2_presubmit_step()`).
struct SoloTree16T2Input {
    int t = 0;
    int mode = 0;                  ///< 0 = Greedy (d_picks), 1 = Residual Leviathan (d_topk)
    int32_t anchor = 0;
    int top_k = 0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int max_emit = 0;
    int n_stops = 0;
    int32_t stop_toks[32] = {};
    float res_draw_temp = 1.0f;
    uint64_t res_draw_seed = 0;
    uint64_t res_draw_counter = 0;
    float u_hi[32] = {};
    float u_lo[32] = {};
    bool picks = false;
    bool keep_logits = false;
    bool use_topk = false;
};

/// Outcome of `Engine::try_solo_tree16_t2_presubmit_step()`.
enum class SoloTree16T2Status : int {
    kNotEligible = 0,         ///< untouched state; caller falls back to T1 finish_solo_tree16_presubmit_draft()
    kVerified = 1,            ///< Stage(k)->Verify(k+1)->ver_stage(k+1)->Keep(k+1)||Draft(k+1) completed & ev_vd synced
    kStageFallbackRetry = 2,  ///< Stage(k) hit degenerate tree (0 mutation); caller runs normal engine.draft()+window()
};
static_assert(static_cast<int>(SoloTree16T2Status::kNotEligible) == 0);

/// Feed already-staged solo Tree16 draft probabilities `draft_probs[0..n_drafts-1]` into `Guesses`
/// while preserving `asked_ > 0`, `asked_at_` freshness, and `Guesses::gate` accounting (preventing
/// `seen[0]` AR-bucket poisoning under T2 `ask_ms = 0.0`).
template <class GuessesT>
inline int consume_solo_tree16_presubmit_draft_probs(GuessesT& guesses, const float* draft_probs, int n_drafts,
                                                     double ask_ms, bool use_dcut, float df2_conf_cut,
                                                     int& dcut_sent_out) {
    if (!draft_probs || n_drafts <= 0) return 0;
    const double first_ask_ms = (ask_ms > 0.0 || guesses.has_ask_ms()) ? ask_ms : 0.05;
    if (use_dcut) {
        const int n_d = guesses.choose_block(draft_probs, n_drafts, first_ask_ms, df2_conf_cut);
        dcut_sent_out = n_d;
        return n_d;
    }
    int n_d = 0;
    double df2_chain = 1.0;
    for (int i = 0; i < n_drafts; ++i) {
        const bool want = guesses.wants(n_d);
        if (i > 0 && !want) break;
        const float p = draft_probs[i];
        if (!guesses.takes(n_d, p, i == 0 ? first_ask_ms : 0.0)) break;
        if (df2_conf_cut > 0.f) {
            if (!std::isfinite(p) || p <= 0.f) break;
            df2_chain *= std::min((double) p, 1.0);
            if (df2_chain < (double) df2_conf_cut) break;
        }
        ++n_d;
    }
    return n_d;
}

/// Consume an already-finished solo Tree16 pre-submitted draft into `(d_out, dp_out)` while
/// keeping `Guesses` state (`asked_`, `round_ask_ms_`, `asked_at_`, `gate`) 100% consistent for
/// both `use_dcut == true` (AngelSpec `choose_block`) and `use_dcut == false` (`wants`/`takes` + `df2_conf_cut`).
template <class EngineT, class GuessesT>
inline int consume_solo_tree16_presubmit_draft(EngineT& engine, GuessesT& guesses, int max_d, double ask_ms,
                                               bool use_dcut, float df2_conf_cut, int32_t* d_out, float* dp_out,
                                               int& dcut_sent_out, bool& did_draft_out,
                                               bool force_full_win = false) {
    did_draft_out = false;
    const int avail = std::min(max_d, engine.block_drafts());
    if (avail <= 0) return 0;
    if (use_dcut) {
        for (int i = 0; i < avail; ++i) {
            d_out[i] = engine.block_token(i);
            dp_out[i] = engine.block_prob(i);
        }
        did_draft_out = true;
        const int n_d = guesses.choose_block(dp_out, avail, ask_ms, df2_conf_cut, false, force_full_win);
        dcut_sent_out = n_d;
        return n_d;
    }
    int n_d = 0;
    double df2_chain = 1.0;
    for (int i = 0; i < avail && guesses.wants(n_d); ++i) {
        const float p = engine.block_prob(i);
        d_out[n_d] = engine.block_token(i);
        dp_out[n_d] = p;
        did_draft_out = true;
        if (!guesses.takes(n_d, p, i == 0 ? ask_ms : 0.0)) break;
        if (df2_conf_cut > 0.f) {
            if (!std::isfinite(p) || p <= 0.f) break;
            df2_chain *= std::min((double) p, 1.0);
            if (df2_chain < (double) df2_conf_cut) break;
        }
        ++n_d;
    }
    return n_d;
}

/// Shared greedy Tree16 selection helper used by both `serve()` and `serve_batch()` solo.
template <class EngineT, class GuessesT>
inline const PolyTreeSpec16* select_solo_greedy_tree16(EngineT& engine, GuessesT& guesses, int32_t anchor,
                                                       int t16_cap, int64_t avail_ctx, int64_t avail_new,
                                                       int tb_lim, bool adapt_on, PolyTreeSpec16& pruned_out,
                                                       int32_t* d_out, float* dp_out, int& use_t_out,
                                                       bool check_avail_new = true) {
    const PolyTreeSpec16* bt16 = (t16_cap >= 2) ? engine.block_tree16() : nullptr;
    if (!bt16 || bt16->is_linear) return nullptr;
    const int tn = (int) bt16->n;
    if (tn - 1 > engine.block_drafts()) return nullptr;
    if (adapt_on) {
        if (tn < 4 || tn > t16_cap) return nullptr;
        const int max_allowed =
            (int) std::min<int64_t>({(int64_t) t16_cap, (int64_t) tb_lim, avail_ctx, avail_new});
        int32_t bt_tok[PolyTreeSpec16::kMaxN] = {};
        float bt_prob[PolyTreeSpec16::kMaxN] = {};
        bt_tok[0] = anchor;
        bt_prob[0] = 1.0f;
        for (int b = 1; b < tn; ++b) {
            bt_tok[b] = engine.block_token(b - 1);
            bt_prob[b] = engine.block_prob(b - 1);
        }
        int32_t sel_d[PolyTreeSpec16::kMaxN] = {};
        float sel_dp[PolyTreeSpec16::kMaxN] = {};
        int sel_t = 0;
        const PolyTreeSpec16* sel = select_and_prune_tree16_bucket(*bt16, bt_tok, bt_prob, max_allowed, guesses,
                                                                   pruned_out, sel_d, sel_dp, sel_t);
        if (!sel || sel_t < 2 || !engine.can_tree16_verify(sel_t)) return nullptr;
        for (int b = 1; b < sel_t; ++b) {
            d_out[b - 1] = sel_d[b - 1];
            dp_out[b - 1] = sel_dp[b - 1];
        }
        use_t_out = sel_t;
        return sel;
    }
    if (tn != t16_cap || tn > tb_lim || tn > avail_ctx || (check_avail_new && tn > avail_new)) return nullptr;
    for (int b = 1; b < tn; ++b) {
        d_out[b - 1] = engine.block_token(b - 1);
        dp_out[b - 1] = engine.block_prob(b - 1);
    }
    use_t_out = tn;
    return bt16;
}

/// Shared greedy Tree16 verification loop used by both `serve()` (`emit_on_reject == false`)
/// and `serve_batch()` solo (`emit_on_reject == true`).
struct SoloGreedyTree16VerifyResult {
    int32_t next_token = 0;
    int kept_n = 1;
    int right = 0;
    int last_matched = 0;
    bool more = true;
    bool any_override = false;
    PolyCommitPath cpath{};
    int32_t acc_toks[PolyTreeSpec16::kMaxN] = {};
};

template <class PickRowFn, class EmitTokenFn, class OnAcceptKeepFn>
inline SoloGreedyTree16VerifyResult run_solo_greedy_tree16_verify(
    const int8_t* tree_parent, const int32_t* w, int n, bool emit_on_reject,
    PickRowFn&& pick_row, EmitTokenFn&& emit_tok, OnAcceptKeepFn&& on_accept_keep) {
    SoloGreedyTree16VerifyResult out{};
    out.cpath.idx[0] = 0;
    out.acc_toks[0] = w[0];
    int cur = 0;
    out.next_token = pick_row(0, out.any_override);
    if (emit_on_reject) {
        out.more = emit_tok(out.next_token);
        while (true) {
            int matched = -1;
            for (int b = cur + 1; b < n; ++b) {
                if ((int) tree_parent[b] == cur && w[b] == out.next_token) {
                    matched = b;
                    break;
                }
            }
            if (matched < 0) break;
            if (!out.more) {
                out.last_matched = 1;
                break;
            }
            on_accept_keep(out.next_token);
            out.cpath.idx[out.kept_n] = static_cast<int8_t>(matched);
            out.acc_toks[out.kept_n] = w[matched];
            ++out.right;
            ++out.kept_n;
            cur = matched;
            out.next_token = pick_row(cur, out.any_override);
            out.more = emit_tok(out.next_token);
        }
    } else {
        while (out.more) {
            int matched = -1;
            for (int b = cur + 1; b < n; ++b) {
                if ((int) tree_parent[b] == cur && w[b] == out.next_token) {
                    matched = b;
                    break;
                }
            }
            if (matched < 0) break;
            out.more = emit_tok(out.next_token);
            if (!out.more) break;
            on_accept_keep(out.next_token);
            out.cpath.idx[out.kept_n] = static_cast<int8_t>(matched);
            out.acc_toks[out.kept_n] = w[matched];
            ++out.kept_n;
            cur = matched;
            out.next_token = pick_row(cur, out.any_override);
        }
        out.right = out.kept_n - 1;
    }
    return out;
}

/// Arm solo Tree16 cross-queue pre-submit when all request-level preconditions hold.
template <class EngineT, class SamplingT>
inline bool try_arm_solo_tree16_presubmit(EngineT& engine, const PolyTreeSpec16* active_tree16,
                                          const SoloResidualTree16Result* res_tree16, bool use_res_tree16,
                                          const int32_t* w, int t, int mode, const SamplingT& s,
                                          int64_t avail_new, int64_t avail_ctx,
                                          const std::vector<int32_t>& eos_toks, const std::mt19937_64* rng) {
    if (!engine.can_arm_solo_tree16_presubmit()) return false;
    if (!active_tree16 || t < 2 || t > PolyTreeSpec16::kMaxN || t != (int) active_tree16->n) return false;
    const bool pen = s.penalty_last_n != 0 &&
                     (s.penalty_repeat != 1.0f || s.penalty_freq != 0.0f || s.penalty_present != 0.0f);
    if (pen || !s.logit_bias.empty()) return false;
    if (avail_new <= t || avail_ctx < (int64_t) t + (int64_t) engine.draft_block_cap()) return false;
    if (eos_toks.size() > 32u) return false;
    if (mode == 1) {
        if (!use_res_tree16 || !res_tree16 || !res_tree16->valid || !rng) return false;
        if (!(s.temperature > 0.0f) || !std::isfinite(s.temperature) || s.top_k <= 0 || s.top_k > 64) return false;
        if (!std::isfinite(s.top_p) || !(s.top_p > 0.0f) || s.top_p > 1.0f) return false;
        if (!std::isfinite(s.min_p) || s.min_p < 0.0f || s.min_p > 1.0f) return false;
    } else if (mode != 0) {
        return false;
    }

    SoloTree16PresubmitInput in;
    in.t = t;
    in.mode = mode;
    in.top_k = s.top_k;
    in.temperature = s.temperature;
    in.top_p = s.top_p;
    in.min_p = s.min_p;
    in.max_emit = (int) std::min<int64_t>(avail_new - 1, PolyTreeSpec16::kMaxN);
    in.n_stops = (int) eos_toks.size();
    for (int i = 0; i < in.n_stops; ++i) in.stop_toks[i] = eos_toks[(size_t) i];
    for (int i = 0; i < t; ++i) {
        in.win_tok[i] = w[i];
        in.parent[i] = active_tree16->parent[i];
    }
    if (mode == 1) {
        for (int i = 0; i < t; ++i) {
            const int qn = std::clamp(res_tree16->prop[i].q_n, 0, 16);
            in.q_n[i] = qn;
            for (int k = 0; k < qn; ++k) {
                in.q_ids[i][k] = res_tree16->prop[i].q_ids[k];
                in.q_p[i][k] = res_tree16->prop[i].q_p[k];
            }
        }
        const int n_draws = std::min(32, t + 2);
        std::mt19937_64 rng_snap = *rng;
        for (int i = 0; i < n_draws; ++i) {
            const double u = std::generate_canonical<double, 53>(rng_snap);
            const float hi = static_cast<float>(u);
            const float lo = static_cast<float>(u - static_cast<double>(hi));
            in.u_hi[i] = hi;
            in.u_lo[i] = lo;
        }
    }
    return engine.arm_solo_tree16_presubmit(in);
}

/// Consume a certified GPU solo Tree16 pre-submit step, advance `rng`, emit tokens, and finalize Engine state.
/// Returns true iff the GPU step was certified (caller skips legacy CPU verify + `engine.keep()`).
template <class EngineT, class EmitTokenFn, class OnAcceptKeepFn>
inline bool consume_solo_tree16_presubmit_step(EngineT& engine, bool emit_on_reject, std::mt19937_64& rng,
                                               EmitTokenFn&& emit_tok, OnAcceptKeepFn&& on_accept_keep,
                                               SoloTree16PresubmitResult& res_out, bool& more_out) {
    if (!engine.consume_solo_tree16_presubmit(res_out)) return false;
    for (int i = 0; i < res_out.rng_draws; ++i) {
        (void) std::generate_canonical<double, 53>(rng);
    }
    res_out.cancelled_mid_step = false;
    res_out.emitted_right = 0;
    bool more = true;
    int emitted_acc = 0;
    for (int i = 1; i < res_out.kept_n; ++i) {
        more = emit_tok(res_out.acc_toks[i]);
        if (!more) {
            res_out.cancelled_mid_step = true;
            break;
        }
        on_accept_keep(res_out.acc_toks[i]);
        ++emitted_acc;
    }
    res_out.emitted_right = emitted_acc;
    if (emit_on_reject && more) {
        more = emit_tok(res_out.next_token);
    }
    engine.finalize_solo_tree16_presubmit_keep(res_out.kept_n, res_out.cpath, !more);
    more_out = more;
    return true;
}

/// Request-level wrapper for Stage-2 (T2) bidirectional pure public MTL4 cross-queue pre-submit.
/// Populates `SoloTree16T2Input` (including RNG snapshot for mode==1) and invokes
/// `engine.try_solo_tree16_t2_presubmit_step()`. Returns `kNotEligible` without mutating state when
/// preconditions do not hold.
template <class EngineT, class SamplingT>
inline SoloTree16T2Status try_run_solo_tree16_t2_presubmit(
    EngineT& engine, int t, int mode, int32_t anchor, const SamplingT& s,
    int64_t avail_new, int64_t avail_ctx, const std::vector<int32_t>& eos_toks,
    const std::mt19937_64* rng, float res_draw_temp, uint64_t res_draw_seed, uint64_t res_draw_counter,
    bool picks, bool keep_logits, bool use_topk,
    int32_t* out_w, float* out_probs, PolyTreeSpec16* out_tree, SoloResidualTree16Result* out_res_tree) {
    if (!engine.can_arm_solo_tree16_presubmit()) return SoloTree16T2Status::kNotEligible;
    if (t < 2 || t > PolyTreeSpec16::kMaxN) return SoloTree16T2Status::kNotEligible;
    const bool pen = s.penalty_last_n != 0 &&
                     (s.penalty_repeat != 1.0f || s.penalty_freq != 0.0f || s.penalty_present != 0.0f);
    if (pen || !s.logit_bias.empty()) return SoloTree16T2Status::kNotEligible;
    if (avail_new <= t || avail_ctx < (int64_t) t + (int64_t) engine.draft_block_cap()) {
        return SoloTree16T2Status::kNotEligible;
    }
    if (eos_toks.size() > 32u) return SoloTree16T2Status::kNotEligible;
    if (mode == 1) {
        if (!rng || !use_topk || picks || keep_logits) return SoloTree16T2Status::kNotEligible;
        if (!(s.temperature > 0.0f) || !std::isfinite(s.temperature) || s.top_k <= 0 || s.top_k > 64) {
            return SoloTree16T2Status::kNotEligible;
        }
        if (!std::isfinite(s.top_p) || !(s.top_p > 0.0f) || s.top_p > 1.0f) return SoloTree16T2Status::kNotEligible;
        if (!std::isfinite(s.min_p) || s.min_p < 0.0f || s.min_p > 1.0f) return SoloTree16T2Status::kNotEligible;
        if (!(res_draw_temp > 0.0f) || !std::isfinite(res_draw_temp)) return SoloTree16T2Status::kNotEligible;
    } else if (mode == 0) {
        if (!picks || keep_logits || use_topk) return SoloTree16T2Status::kNotEligible;
    } else {
        return SoloTree16T2Status::kNotEligible;
    }

    SoloTree16T2Input in;
    in.t = t;
    in.mode = mode;
    in.anchor = anchor;
    in.top_k = s.top_k;
    in.temperature = s.temperature;
    in.top_p = s.top_p;
    in.min_p = s.min_p;
    in.max_emit = (int) std::min<int64_t>(avail_new - 1, PolyTreeSpec16::kMaxN);
    in.n_stops = (int) eos_toks.size();
    for (int i = 0; i < in.n_stops; ++i) in.stop_toks[i] = eos_toks[(size_t) i];
    in.res_draw_temp = res_draw_temp;
    in.res_draw_seed = res_draw_seed;
    in.res_draw_counter = res_draw_counter;
    in.picks = picks;
    in.keep_logits = keep_logits;
    in.use_topk = use_topk;
    if (mode == 1) {
        const int n_draws = std::min(32, t + 2);
        std::mt19937_64 rng_snap = *rng;
        for (int i = 0; i < n_draws; ++i) {
            const double u = std::generate_canonical<double, 53>(rng_snap);
            const float hi = static_cast<float>(u);
            const float lo = static_cast<float>(u - static_cast<double>(hi));
            in.u_hi[i] = hi;
            in.u_lo[i] = lo;
        }
    }
    return engine.try_solo_tree16_t2_presubmit_step(in, out_w, out_probs, out_tree, out_res_tree);
}

/// Combined Stage-2 (T2) dispatch + `Guesses` accounting + `(d, dp)` copy helper shared by
/// `serve()` and `serve_batch()` solo.
template <class EngineT, class GuessesT, class SamplingT>
inline SoloTree16T2Status try_solo_tree16_t2_step_and_account(
    EngineT& engine, GuessesT& guesses, int t, int mode, int32_t anchor, const SamplingT& s,
    int64_t avail_new, int64_t avail_ctx, const std::vector<int32_t>& eos_toks,
    const std::mt19937_64* rng, float res_draw_temp, uint64_t res_draw_seed, uint64_t res_draw_counter,
    bool picks, bool keep_logits, bool use_topk, bool use_dcut, float df2_conf_cut,
    int32_t* w_out, int32_t* d_out, float* dp_out, PolyTreeSpec16* tree_out,
    SoloResidualTree16Result* res_tree_out, int& dcut_sent_out) {
    float t2_probs[PolyTreeSpec16::kMaxN] = {};
    const SoloTree16T2Status st = try_run_solo_tree16_t2_presubmit(
        engine, t, mode, anchor, s, avail_new, avail_ctx, eos_toks, rng,
        res_draw_temp, res_draw_seed, res_draw_counter, picks, keep_logits, use_topk,
        w_out, t2_probs, tree_out, res_tree_out);
    if (st == SoloTree16T2Status::kVerified) {
        dflash2_draw_context().clear();
        (void) consume_solo_tree16_presubmit_draft_probs(
            guesses, t2_probs + 1, t - 1, /*ask_ms=*/0.0, use_dcut, df2_conf_cut, dcut_sent_out);
        dcut_sent_out = 0;
        for (int b = 1; b < t; ++b) {
            d_out[b - 1] = w_out[b];
            dp_out[b - 1] = t2_probs[b];
        }
    }
    return st;
}

/// Full caller-side Stage-2 (T2) attempt + state update shared by `serve()` and `serve_batch()` solo.
/// Preserves exact RNG state on `kNotEligible` and keeps `main.cpp` call sites concise.
template <class EngineT, class GuessesT, class SamplingT>
inline SoloTree16T2Status dispatch_solo_tree16_t2_presubmit(
    EngineT& engine, GuessesT& guesses, bool want_res_tree16, bool use_topk_avail, bool allow_greedy,
    int32_t anchor, const SamplingT& s, int64_t avail_new, int64_t avail_ctx, int tb_max_win,
    const std::vector<int32_t>& eos_toks, std::mt19937_64& rng, bool draw_temp_explicit, float draw_temp_scale,
    uint64_t fixed_seed, bool seed_from_rng_if_zero, uint64_t draft_pos, uint64_t round_ctr,
    bool keep_logits, bool use_dcut, float df2_conf_cut,
    int32_t* w_out, int32_t* d_out, float* dp_out, PolyTreeSpec16& tree_out,
    SoloResidualTree16Result& res_tree_out, int& dcut_sent_out,
    int& use_t_out, const PolyTreeSpec16*& active_tree16_out, bool& use_res_tree16_out,
    bool& t2_verified_out, bool& use_presubmit_draft_eff) {
    const int t16_cap = engine.tree16_window_cap();
    const int ps_mode = (want_res_tree16 && use_topk_avail) ? 1 : (allow_greedy ? 0 : -1);
    if (ps_mode < 0 || t16_cap < 2 || t16_cap > tb_max_win || !engine.can_tree16_verify(t16_cap)) {
        return SoloTree16T2Status::kNotEligible;
    }
    const float res_scale = draw_temp_explicit ? (draw_temp_scale > 0.f ? draw_temp_scale : 1.0f) : 1.0f;
    const float res_draw_temp = (ps_mode == 1) ? (s.temperature * res_scale) : 1.0f;
    std::mt19937_64 rng_after_seed = rng;
    const bool draw_seed_from_rng = (ps_mode == 1 && seed_from_rng_if_zero && fixed_seed == 0);
    const uint64_t t2_seed = (ps_mode == 1) ? (draw_seed_from_rng ? rng_after_seed() : fixed_seed) : 0;
    const uint64_t t2_counter = (ps_mode == 1) ? ((draft_pos << 4) + (round_ctr << 3)) : 0;
    const std::mt19937_64* snap_rng = draw_seed_from_rng ? &rng_after_seed : &rng;
    const SoloTree16T2Status st = try_solo_tree16_t2_step_and_account(
        engine, guesses, t16_cap, ps_mode, anchor, s, avail_new, avail_ctx, eos_toks, snap_rng,
        res_draw_temp, t2_seed, t2_counter, /*picks=*/(ps_mode == 0), keep_logits, /*use_topk=*/(ps_mode == 1),
        use_dcut, df2_conf_cut, w_out, d_out, dp_out, &tree_out, &res_tree_out, dcut_sent_out);
    if (st == SoloTree16T2Status::kVerified) {
        if (draw_seed_from_rng) rng = rng_after_seed;
        t2_verified_out = true;
        use_t_out = t16_cap;
        active_tree16_out = &tree_out;
        use_res_tree16_out = (ps_mode == 1);
    } else if (st == SoloTree16T2Status::kStageFallbackRetry) {
        if (draw_seed_from_rng) rng = rng_after_seed;
        use_presubmit_draft_eff = false;
    }
    return st;
}

}  // namespace strata::poly
