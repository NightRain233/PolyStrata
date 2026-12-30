// src/poly/solo_tree16_leviathan.hpp - Lossless C=1 Solo Multi-Branch Residual Tree16-Leviathan (TVD == 0).
//
// Filtration-safe without-replacement tree construction from Metal UMA DFlash2 selector buffers and
// multi-sibling residual rejection sampling verification (SpecInfer Theorem 4.2). Zero new Metal shaders,
// zero new engine switches (reuses STRATA_METAL_TREE_VERIFY=2|residual, STRATA_METAL_TREE_MAX_N,
// STRATA_POLY_TREE_WIDTH, STRATA_POLY_TREE_DECAY, and draw_temp_scale).
#pragma once

#include "dflash2_poly.hpp"
#include "poly_tree.hpp"

#include <cstddef>
#include <cstdint>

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

}  // namespace strata::poly
