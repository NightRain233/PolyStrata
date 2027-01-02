// src/poly/think_budget_verify.hpp - Shared solo/batch Leviathan verification helpers with ThinkBudgetState.
//
// Unifies hard-forced closing token injection (`next_forced_token`) and soft-tail logit bias
// (`pending_soft_bias`) across all solo and batch Leviathan verification sites (linear and
// multi-sibling residual trees) with zero heavy headers.
#pragma once

#include "think_budget.hpp"

#include <cstdint>

namespace strata::poly {

/// Verify a single linear draft token with exact solo/batch ThinkBudgetState semantics.
///
/// Order of operations:
///   1. If `think_budget->next_forced_token(forced)` is active, emit `forced` directly without
///      invoking `verify_fn` (so no sampling / RNG consumption occurs) and accept iff `forced == draft_tok`.
///   2. Else if `think_budget->pending_soft_bias(soft_tok, soft_bias)` is active, append the temporary
///      logit bias onto a local copy of `s` (never mutating `s`) and invoke `verify_fn(s_eff, tok_out)`.
///   3. Else invoke `verify_fn(s, tok_out)` directly with zero copy overhead.
template <typename SamplingT, typename VerifyFn>
inline bool verify_leviathan_with_think_budget(const ThinkBudgetState* think_budget, const SamplingT& s,
                                               int32_t draft_tok, int32_t& tok_out, VerifyFn&& verify_fn) {
    int32_t forced = -1;
    if (think_budget && think_budget->next_forced_token(forced)) {
        tok_out = forced;
        return forced == draft_tok;
    }
    int32_t soft_tok = -1;
    float soft_bias = 0.0f;
    if (think_budget && think_budget->pending_soft_bias(soft_tok, soft_bias)) {
        SamplingT s_eff = s;
        s_eff.logit_bias.emplace_back(soft_tok, soft_bias);
        return verify_fn(s_eff, tok_out);
    }
    return verify_fn(s, tok_out);
}

/// Verify multi-sibling residual tree drafts with exact solo/batch ThinkBudgetState semantics.
///
/// Returns the accepted sibling index in `[0, n_sibs)` or `-1` on rejection, writing the emitted
/// token into `tok_out`.
template <typename SamplingT, typename VerifySiblingsFn>
inline int verify_leviathan_siblings_with_think_budget(const ThinkBudgetState* think_budget, const SamplingT& s,
                                                       const int32_t* sib_toks, int n_sibs, int32_t& tok_out,
                                                       VerifySiblingsFn&& verify_siblings_fn) {
    int32_t forced = -1;
    if (think_budget && think_budget->next_forced_token(forced)) {
        tok_out = forced;
        for (int m = 0; m < n_sibs; ++m) {
            if (sib_toks && sib_toks[m] == forced) return m;
        }
        return -1;
    }
    int32_t soft_tok = -1;
    float soft_bias = 0.0f;
    if (think_budget && think_budget->pending_soft_bias(soft_tok, soft_bias)) {
        SamplingT s_eff = s;
        s_eff.logit_bias.emplace_back(soft_tok, soft_bias);
        return verify_siblings_fn(s_eff, tok_out);
    }
    return verify_siblings_fn(s, tok_out);
}

}  // namespace strata::poly
