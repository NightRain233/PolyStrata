// src/poly/sampler.hpp - token sampling, repetition penalties, and per-request logit_bias (#436) for strata-poly.
#pragma once

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#ifndef STRATA_POLY_SAMPLER_STANDALONE
#include "engine.hpp"
#endif
#if defined(STRATA_GPU_METAL) && !defined(STRATA_POLY_SAMPLER_STANDALONE)
#include "../../metal/src/poly/hw_topo.hpp"
#endif
#include "gpu_topk.hpp"
#include "tree_leviathan.hpp"

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::poly {

#ifdef STRATA_POLY_SAMPLER_STANDALONE
int most_likely(const float* logits, int n);
#endif

/// Thrown when all candidate logits are non-finite (NaN / +Inf) or GPU greedy pick reports prob <= 0 / NaN,
/// preventing silent token-0 or uniform-garbage collapse on numerical corruption.
struct NonFiniteLogitsError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct NonFiniteLogitStats {
    /// Rows where >=1 NaN/+Inf logit was actively excluded on a scanned candidate path and finite decoding continued.
    /// Hot-path 8-wide fast-skip loops (most_likely_guarded and top_k < n_vocab) ignore below-threshold partial NaNs
    /// with zero extra instructions and do not increment sanitized_rows / sanitized_values.
    uint64_t sanitized_rows = 0;
    uint64_t sanitized_values = 0;  ///< total NaN/+Inf candidate logits excluded on sanitized rows
    uint64_t collapse_aborts = 0;   ///< rows aborted because zero finite candidates remained (or GPU prob <= 0)
};

namespace detail {
struct NonFiniteCounters {
    std::atomic<uint64_t> sanitized_rows{0};
    std::atomic<uint64_t> sanitized_values{0};
    std::atomic<uint64_t> collapse_aborts{0};
    std::atomic<bool> warnings_enabled{true};
};

inline NonFiniteCounters& nonfinite_counters() noexcept {
    static NonFiniteCounters c;
    return c;
}
}  // namespace detail

inline NonFiniteLogitStats nonfinite_logit_stats() noexcept {
    const auto& c = detail::nonfinite_counters();
    return NonFiniteLogitStats{
        c.sanitized_rows.load(std::memory_order_relaxed),
        c.sanitized_values.load(std::memory_order_relaxed),
        c.collapse_aborts.load(std::memory_order_relaxed),
    };
}

inline void reset_nonfinite_logit_stats() noexcept {
    auto& c = detail::nonfinite_counters();
    c.sanitized_rows.store(0, std::memory_order_relaxed);
    c.sanitized_values.store(0, std::memory_order_relaxed);
    c.collapse_aborts.store(0, std::memory_order_relaxed);
}

inline void set_nonfinite_logit_warnings(bool enabled) noexcept {
    detail::nonfinite_counters().warnings_enabled.store(enabled, std::memory_order_relaxed);
}

inline void record_nonfinite_sanitized(const char* where, uint64_t bad_values,
                                       NonFiniteLogitStats* local = nullptr) noexcept {
    auto& c = detail::nonfinite_counters();
    const uint64_t rows = c.sanitized_rows.fetch_add(1, std::memory_order_relaxed) + 1;
    c.sanitized_values.fetch_add(bad_values, std::memory_order_relaxed);
    if (local) {
        ++local->sanitized_rows;
        local->sanitized_values += bad_values;
    }
    if (c.warnings_enabled.load(std::memory_order_relaxed) && (rows <= 8 || (rows & (rows - 1)) == 0)) {
        std::fprintf(stderr,
                     "strata-poly: warning: non-finite logits sanitized in %s "
                     "(excluded=%llu, total_sanitized_rows=%llu)\n",
                     where ? where : "unknown", (unsigned long long) bad_values, (unsigned long long) rows);
    }
}

inline void record_nonfinite_collapse(const char* where, uint64_t bad_values,
                                      NonFiniteLogitStats* local = nullptr) noexcept {
    auto& c = detail::nonfinite_counters();
    const uint64_t aborts = c.collapse_aborts.fetch_add(1, std::memory_order_relaxed) + 1;
    if (local) ++local->collapse_aborts;
    if (c.warnings_enabled.load(std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "strata-poly: error: non-finite logits collapse in %s "
                     "(nonfinite=%llu, total_collapse_aborts=%llu)\n",
                     where ? where : "unknown", (unsigned long long) bad_values, (unsigned long long) aborts);
    }
}

/// Zero-overhead guarded CPU greedy argmax: 8-lane SIMD fast path on finite logits (bit-identical tie-breaking
/// to lowest token ID), with a cold fallback that excludes +Inf/NaN when finite candidates exist and throws
/// NonFiniteLogitsError when all candidates are NaN/+Inf (preserving legacy fallback for legal all-(-INFINITY)).
inline int most_likely_guarded(const float* logits, int n, NonFiniteLogitStats* local = nullptr) {
    if (n <= 0 || !logits) return 0;
    constexpr int kLanes = 8;
    float mx[kLanes];
    std::fill(mx, mx + kLanes, -INFINITY);
    int i = 0;
    for (; i + kLanes <= n; i += kLanes)
        for (int j = 0; j < kLanes; ++j) mx[j] = std::max(mx[j], logits[i + j]);
    float best = -INFINITY;
    for (int j = 0; j < kLanes; ++j) best = std::max(best, mx[j]);
    for (; i < n; ++i) best = std::max(best, logits[i]);

    if (std::isfinite(best)) {
        const float* at = std::find(logits, logits + n, best);
        return at == logits + n ? 0 : (int) (at - logits);
    }

    // Cold path: +Inf present OR every element is NaN / -INFINITY.
    uint64_t bad_nonfinite = 0;
    float best_v = -INFINITY;
    int best_id = -1;
    for (int j = 0; j < n; ++j) {
        const float v = logits[j];
        if (std::isfinite(v)) {
            if (best_id < 0 || v > best_v) {
                best_v = v;
                best_id = j;
            }
        } else if (v != -INFINITY) {
            ++bad_nonfinite;
        }
    }
    if (best_id >= 0) {
        if (bad_nonfinite > 0) record_nonfinite_sanitized("most_likely", bad_nonfinite, local);
        return best_id;
    }
    if (bad_nonfinite > 0) {
        record_nonfinite_collapse("most_likely", bad_nonfinite, local);
        throw NonFiniteLogitsError("non-finite logits collapse in greedy decode (" + std::to_string(bad_nonfinite) +
                                   "/" + std::to_string(n) + " NaN/+Inf, no finite candidates)");
    }
    return 0;
}

struct Sampling {
    float temperature = 0.f;   // 0: the most likely token
    float top_p = 1.f, min_p = 0.f;
    int top_k = 20;            // 0: no limit
    int penalty_last_n = 0;
    size_t penalty_from = 0;   // first history index eligible for penalties (excludes prompt tokens [0, penalty_from))
    float penalty_repeat = 1.f, penalty_freq = 0.f, penalty_present = 0.f;
    unsigned long long seed = 0;
    std::vector<std::pair<int32_t, float>> logit_bias;   ///< per-request (token_id, bias) pairs (#436); <= -100 excludes
};

/// Parse non-negative decimal integer `pen_from=<int64>` wire parameter.
/// Rejects empty strings, leading whitespace/signs, non-digits, trailing garbage, or int64 overflow.
inline bool parse_pen_from(const char* v, int64_t& out) noexcept {
    if (!v || v[0] < '0' || v[0] > '9') return false;
    errno = 0;
    char* end = nullptr;
    const long long val = std::strtoll(v, &end, 10);
    if (errno == ERANGE || end == v || *end != '\0' || val < 0) return false;
    out = static_cast<int64_t>(val);
    return true;
}

/// Parse `id:bias,id:bias,...` into `out`. Empty string succeeds with empty `out`.
/// Rejects malformed syntax, negative/overflow IDs, or non-finite biases.
inline bool parse_logit_bias(const char* s, std::vector<std::pair<int32_t, float>>& out) {
    out.clear();
    if (!s || *s == '\0') return true;
    while (*s != '\0') {
        char* end = nullptr;
        const long long id = std::strtoll(s, &end, 10);
        if (end == s || *end != ':' || id < 0 || id > INT32_MAX) {
            out.clear();
            return false;
        }
        s = end + 1;
        const float bias = std::strtof(s, &end);
        if (end == s || !std::isfinite(bias)) {
            out.clear();
            return false;
        }
        out.emplace_back((int32_t) id, bias);
        s = end;
        if (*s == ',') {
            ++s;
            if (*s == '\0') {
                out.clear();
                return false;
            }
        } else if (*s != '\0') {
            out.clear();
            return false;
        }
    }
    return true;
}

// llama.cpp's sampler chain in its default order: logit_bias, penalties, top-k, top-p, min-p, temperature, then the draw.
class Sampler {
public:
    /// Half-open `[begin, end)` range in `history` eligible for repetition/frequency/presence penalties.
    /// Prompt tokens `[0, min(hist_len, s.penalty_from))` are never penalized.
    static std::pair<size_t, size_t> penalty_window_range(const Sampling& s, size_t hist_len) noexcept {
        const size_t base = std::min(hist_len, s.penalty_from);
        const size_t avail = hist_len - base;
        if (s.penalty_last_n == 0 || avail == 0) return {hist_len, hist_len};
        const size_t n = s.penalty_last_n < 0 ? avail : std::min(avail, static_cast<size_t>(s.penalty_last_n));
        return {hist_len - n, hist_len};
    }

    /// pick() is most_likely() of the logits as they are: no temperature, no penalty, and no logit_bias.
    static bool greedy(const Sampling& s) { return s.temperature <= 0.f && !penalizes(s) && s.logit_bias.empty(); }

    NonFiniteLogitStats nonfinite_stats() const noexcept { return nonfinite_stats_; }
    void reset_nonfinite_stats() noexcept { nonfinite_stats_ = {}; }

    static bool fast_topp_enabled_for_env(const char* raw) noexcept {
#if defined(STRATA_GPU_METAL) && !defined(STRATA_POLY_SAMPLER_STANDALONE)
        const int env = metal_detail::parse_optional_bool_str(raw);
        return metal_detail::resolve_metal_bool_override(env, metal_detail::metal_tier_defaults_now().fast_topp);
#else
        int env = -1;
        if (raw && *raw) {
            env = (raw[0] == '1' || raw[0] == 't' || raw[0] == 'T' || raw[0] == 'y' || raw[0] == 'Y') ? 1 : 0;
        }
        if (env >= 0) return env != 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        return cuda_detail::active_cuda_tier_defaults().fast_topp;
#else
        return false;
#endif
#endif
    }

    static bool fast_topp_enabled() noexcept {
#if defined(STRATA_GPU_METAL) && !defined(STRATA_POLY_SAMPLER_STANDALONE)
        static const int env = metal_detail::parse_optional_bool_str(strata::poly::env::env_str("STRATA_POLY_FAST_TOPP"));
        return metal_detail::resolve_metal_bool_override(env, metal_detail::metal_tier_defaults_now().fast_topp);
#else
        static const int env = []() noexcept {
            const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_FAST_TOPP");
            if (!v) return -1;
            return (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') ? 1 : 0;
        }();
        if (env >= 0) return env != 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        return cuda_detail::active_cuda_tier_defaults().fast_topp;
#else
        return false;
#endif
#endif
    }

    void set_fast_topp(bool on) noexcept { fast_topp_mode_ = on ? 1 : 0; }

    int pick(const float* logits, int n_vocab, const Sampling& s, const std::vector<int32_t>& history,
             std::mt19937_64& rng, const int32_t* grammar_mask = nullptr) {
        int32_t greedy_tok = 0;
        if (!build_target_dist(logits, n_vocab, s, history, greedy_tok, grammar_mask)) return greedy_tok;
        return cand_[std::discrete_distribution<size_t>(p_.begin(), p_.end())(rng)].id;
    }

    /// Lossless O(64) fast path over GPU exact top-64 candidates.
    /// Returns true and writes exact sampled token to `tok_out` (with identical RNG consumption to pick())
    /// whenever the strict boundary certificate holds; returns false without touching `rng` so the caller
    /// can transparently fall back to full-vocab logits.
    bool try_pick_from_topk(const TopKRow& tk, int n_vocab, const Sampling& s, const std::vector<int32_t>& history,
                            std::mt19937_64& rng, int32_t& tok_out, const int32_t* grammar_mask = nullptr) {
        int32_t greedy_tok = 0;
        bool dist_ready = false;
        if (!try_build_target_dist_from_topk(tk, n_vocab, s, history, greedy_tok, dist_ready, grammar_mask))
            return false;
        if (!dist_ready) {
            tok_out = greedy_tok;
            return true;
        }
        tok_out = (int32_t) cand_[std::discrete_distribution<size_t>(p_.begin(), p_.end())(rng)].id;
        return true;
    }

    /// Exact Leviathan lossless speculative rejection sampling (Basalt 0a8fc0ca / b8953f40 / #1485).
    /// Computes the exact filtered target distribution p(x) (after logit_bias, repetition/freq/presence penalties,
    /// top_k, top_p, min_p, temperature), accepts `draft_token` with probability min(1, p(d) / q(d)), and on
    /// rejection draws `tok_out` from the exact residual distribution proportional to max(0, p(x) - q(x)).
    /// Works identically for multi-candidate DFlash2 proposals (q_n <= 16) and one-hot MTP/lookup proposals
    /// (q_n == 1 with q_ids[0] == draft_token, q_p[0] == 1.0f, or q_ids == nullptr).
    /// Returns true if `draft_token` was accepted (and sets `tok_out = draft_token`), false on rejection (setting
    /// `tok_out` to the exact residual-sampled replacement token).
    bool verify_leviathan(const float* logits, int n_vocab, const Sampling& s, const std::vector<int32_t>& history,
                          std::mt19937_64& rng, int32_t draft_token, const int32_t* q_ids, const float* q_p, int q_n,
                          int32_t& tok_out, const int32_t* grammar_mask = nullptr) {
        int32_t greedy_tok = 0;
        if (!build_target_dist(logits, n_vocab, s, history, greedy_tok, grammar_mask)) {
            tok_out = greedy_tok;
            return tok_out == draft_token;
        }
        return verify_leviathan_built(n_vocab, rng, draft_token, q_ids, q_p, q_n, tok_out);
    }

    /// Lossless O(64) fast path for verify_leviathan() over GPU exact top-64 candidates.
    /// Returns true and writes `tok_out` / `accepted_out` (with bit-identical RNG consumption to verify_leviathan())
    /// when the strict boundary certificate holds; returns false without touching `rng` to trigger fallback.
    bool try_verify_leviathan_from_topk(const TopKRow& tk, int n_vocab, const Sampling& s,
                                        const std::vector<int32_t>& history, std::mt19937_64& rng,
                                        int32_t draft_token, const int32_t* q_ids, const float* q_p, int q_n,
                                        int32_t& tok_out, bool& accepted_out,
                                        const int32_t* grammar_mask = nullptr) {
        int32_t greedy_tok = 0;
        bool dist_ready = false;
        if (!try_build_target_dist_from_topk(tk, n_vocab, s, history, greedy_tok, dist_ready, grammar_mask))
            return false;
        if (!dist_ready) {
            tok_out = greedy_tok;
            accepted_out = (tok_out == draft_token);
            return true;
        }
        accepted_out = verify_leviathan_built(n_vocab, rng, draft_token, q_ids, q_p, q_n, tok_out);
        return true;
    }

    /// Exact lossless multi-sibling residual Tree-Leviathan verification (TVD == 0).
    /// Verifies ordered sibling drafts `(sib_toks[0..n_sibs-1], sib_props[0..n_sibs-1])` sequentially against
    /// the running residual target distribution built from `logits` (with full grammar_mask / penalties / filters).
    ResidualVerifyResult verify_leviathan_siblings(const float* logits, int n_vocab, const Sampling& s,
                                                   const std::vector<int32_t>& history, std::mt19937_64& rng,
                                                   const int32_t* sib_toks, const TreeNodeProposal* sib_props,
                                                   int n_sibs, const int32_t* grammar_mask = nullptr) {
        int32_t greedy_tok = 0;
        if (!build_target_dist(logits, n_vocab, s, history, greedy_tok, grammar_mask)) {
            const double one = 1.0;
            return verify_residual_siblings_dist(&greedy_tok, &one, 1, n_vocab, sib_toks, sib_props, n_sibs, rng);
        }
        return verify_leviathan_siblings_built(n_vocab, rng, sib_toks, sib_props, n_sibs);
    }

    /// Lossless O(64) fast path for verify_leviathan_siblings() over GPU exact top-64 candidates.
    /// Returns true and writes `res_out` when the strict boundary certificate holds; returns false without
    /// touching `rng` so the caller can fall back transparently to full-vocab logits.
    bool try_verify_leviathan_siblings_from_topk(const TopKRow& tk, int n_vocab, const Sampling& s,
                                                 const std::vector<int32_t>& history, std::mt19937_64& rng,
                                                 const int32_t* sib_toks, const TreeNodeProposal* sib_props,
                                                 int n_sibs, ResidualVerifyResult& res_out,
                                                 const int32_t* grammar_mask = nullptr) {
        int32_t greedy_tok = 0;
        bool dist_ready = false;
        if (!try_build_target_dist_from_topk(tk, n_vocab, s, history, greedy_tok, dist_ready, grammar_mask))
            return false;
        if (!dist_ready) {
            const double one = 1.0;
            res_out = verify_residual_siblings_dist(&greedy_tok, &one, 1, n_vocab, sib_toks, sib_props, n_sibs, rng);
            return true;
        }
        res_out = verify_leviathan_siblings_built(n_vocab, rng, sib_toks, sib_props, n_sibs);
        return true;
    }

    /// Exact multi-sibling lossless residual rejection sampling (SpecInfer Theorem 4.2, TVD == 0).
    /// Evaluates siblings `j = 0..n_children-1` sequentially in chronological draw order against evolving
    /// normalized residual distributions `cur_p_{j+1} = norm(max(0, cur_p_j - q_j))`.
    /// When `n_children == 1`, executes bit-identically to `verify_leviathan()`.
    /// When `n_children <= 0`, draws directly from the exact target distribution `p_` (`accepted_child_idx = -1`).
    bool verify_leviathan_siblings(const float* logits, int n_vocab, const Sampling& s,
                                   const std::vector<int32_t>& history, std::mt19937_64& rng,
                                   const int32_t* child_tokens, const int32_t* const* child_q_ids,
                                   const float* const* child_q_p, const int* child_q_n, int n_children,
                                   int32_t& tok_out, int& accepted_child_idx,
                                   const int32_t* grammar_mask = nullptr) {
        int32_t greedy_tok = 0;
        if (!build_target_dist(logits, n_vocab, s, history, greedy_tok, grammar_mask)) {
            tok_out = greedy_tok;
            accepted_child_idx = -1;
            if (child_tokens && n_children > 0) {
                for (int j = 0; j < n_children; ++j) {
                    if (child_tokens[j] == greedy_tok) {
                        accepted_child_idx = j;
                        return true;
                    }
                }
            }
            return false;
        }
        return verify_leviathan_siblings_built(n_vocab, rng, child_tokens, child_q_ids, child_q_p, child_q_n,
                                               n_children, tok_out, accepted_child_idx);
    }

    /// Lossless O(64) fast path for `verify_leviathan_siblings()` over GPU exact top-64 candidates.
    /// Returns true and writes `tok_out` / `accepted_out` / `accepted_child_idx` with bit-identical RNG
    /// consumption to `verify_leviathan_siblings()` whenever the strict boundary certificate holds; returns false
    /// without touching `rng` to trigger transparent full-vocab fallback.
    bool try_verify_leviathan_siblings_from_topk(const TopKRow& tk, int n_vocab, const Sampling& s,
                                                 const std::vector<int32_t>& history, std::mt19937_64& rng,
                                                 const int32_t* child_tokens, const int32_t* const* child_q_ids,
                                                 const float* const* child_q_p, const int* child_q_n, int n_children,
                                                 int32_t& tok_out, bool& accepted_out, int& accepted_child_idx,
                                                 const int32_t* grammar_mask = nullptr) {
        int32_t greedy_tok = 0;
        bool dist_ready = false;
        if (!try_build_target_dist_from_topk(tk, n_vocab, s, history, greedy_tok, dist_ready, grammar_mask))
            return false;
        if (!dist_ready) {
            tok_out = greedy_tok;
            accepted_child_idx = -1;
            if (child_tokens && n_children > 0) {
                for (int j = 0; j < n_children; ++j) {
                    if (child_tokens[j] == greedy_tok) {
                        accepted_child_idx = j;
                        break;
                    }
                }
            }
            accepted_out = (accepted_child_idx >= 0);
            return true;
        }
        accepted_out = verify_leviathan_siblings_built(n_vocab, rng, child_tokens, child_q_ids, child_q_p, child_q_n,
                                                       n_children, tok_out, accepted_child_idx);
        return true;
    }

private:
    ResidualVerifyResult verify_leviathan_siblings_built(int n_vocab, std::mt19937_64& rng,
                                                         const int32_t* sib_toks, const TreeNodeProposal* sib_props,
                                                         int n_sibs) {
        constexpr int kStackIds = 128;
        int32_t ids_stack[kStackIds];
        std::vector<int32_t> ids_heap;
        const int n_cand = static_cast<int>(cand_.size());
        int32_t* ids = ids_stack;
        if (n_cand > kStackIds) {
            ids_heap.resize(static_cast<size_t>(n_cand));
            ids = ids_heap.data();
        }
        for (int i = 0; i < n_cand; ++i) ids[i] = static_cast<int32_t>(cand_[static_cast<size_t>(i)].id);
        return verify_residual_siblings_dist(ids, p_.data(), n_cand, n_vocab, sib_toks, sib_props, n_sibs, rng);
    }
    bool verify_leviathan_built(int n_vocab, std::mt19937_64& rng, int32_t draft_token,
                                const int32_t* q_ids, const float* q_p, int q_n, int32_t& tok_out) {
        // Normalize proposal distribution q in double precision (merging any duplicate ids).
        // Fast stack path for q_n <= 32 (covers both MTP one-hot q_n==1 and DFlash2 q_n==16 with zero heap alloc).
        constexpr int kSmallQ = 32;
        int32_t q_small_id[kSmallQ];
        double q_small_p[kSmallQ];
        int q_cnt = 0;
        double q_sum = 0.0;
        bool use_q_map = false;
        uint32_t q_gen = 0u;
        int32_t q_min_id = INT32_MAX, q_max_id = -1;

        if (q_ids != nullptr && q_p != nullptr && q_n > 0) {
            if (q_n <= kSmallQ) {
                for (int j = 0; j < q_n; ++j) {
                    const int32_t id = q_ids[j];
                    const float qp = q_p[j];
                    if (id < 0 || id >= n_vocab || !(qp > 0.f) || !std::isfinite(qp)) continue;
                    q_sum += (double) qp;
                    int at = -1;
                    for (int m = 0; m < q_cnt; ++m) {
                        if (q_small_id[m] == id) {
                            at = m;
                            break;
                        }
                    }
                    if (at >= 0) {
                        q_small_p[at] += (double) qp;
                    } else {
                        q_small_id[q_cnt] = id;
                        q_small_p[q_cnt] = (double) qp;
                        ++q_cnt;
                        if (id < q_min_id) q_min_id = id;
                        if (id > q_max_id) q_max_id = id;
                    }
                }
            } else {
                use_q_map = true;
                q_gen = next_vocab_stamp((size_t) n_vocab);
                if (q_prob_.size() < (size_t) n_vocab) q_prob_.resize((size_t) n_vocab);
                q_touched_.clear();
                uint32_t* stamp = topk_stamp_.data();
                double* qprob = q_prob_.data();
                for (int j = 0; j < q_n; ++j) {
                    const int32_t id = q_ids[j];
                    const float qp = q_p[j];
                    if (id < 0 || id >= n_vocab || !(qp > 0.f) || !std::isfinite(qp)) continue;
                    q_sum += (double) qp;
                    if (stamp[(size_t) id] != q_gen) {
                        stamp[(size_t) id] = q_gen;
                        qprob[(size_t) id] = (double) qp;
                        q_touched_.push_back(id);
                    } else {
                        qprob[(size_t) id] += (double) qp;
                    }
                    if (id < q_min_id) q_min_id = id;
                    if (id > q_max_id) q_max_id = id;
                }
            }
        }

        // Fall back to one-hot q = delta(draft_token) when caller passed null/empty q (MTP / lookup path).
        if (!(q_sum > 0.0) || !std::isfinite(q_sum)) {
            use_q_map = false;
            q_cnt = 0;
            if (draft_token >= 0 && draft_token < n_vocab) {
                q_small_id[0] = draft_token;
                q_small_p[0] = 1.0;
                q_cnt = 1;
                q_min_id = q_max_id = draft_token;
            }
        } else {
            const double inv_q = 1.0 / q_sum;
            if (use_q_map) {
                double* qprob = q_prob_.data();
                for (const int32_t id : q_touched_) qprob[(size_t) id] *= inv_q;
            } else {
                for (int m = 0; m < q_cnt; ++m) q_small_p[m] *= inv_q;
            }
        }

        // Look up p(draft_token) and q(draft_token) for the exact acceptance test min(1, p(d) / q(d)).
        double p_d = 0.0;
        for (size_t i = 0; i < cand_.size(); ++i) {
            if (cand_[i].id == draft_token) {
                p_d = p_[i];
                break;
            }
        }
        double q_d = 0.0;
        if (use_q_map) {
            if (draft_token >= 0 && draft_token < n_vocab && topk_stamp_[(size_t) draft_token] == q_gen) {
                q_d = q_prob_[(size_t) draft_token];
            }
        } else {
            for (int m = 0; m < q_cnt; ++m) {
                if (q_small_id[m] == draft_token) {
                    q_d = q_small_p[m];
                    break;
                }
            }
        }

        const double u_acc = std::generate_canonical<double, 53>(rng);
        if (q_d > 0.0 && p_d > 0.0 && (p_d >= q_d || u_acc * q_d < p_d)) {
            tok_out = draft_token;
            return true;
        }

        // Rejection: draw exact replacement token from residual proportional to max(0, p(x) - q(x)).
        res_.resize(cand_.size());
        double res_sum = 0.0;
        if (!use_q_map && q_cnt == 1) {
            const int32_t qid0 = q_small_id[0];
            const double qp0 = q_small_p[0];
            for (size_t i = 0; i < cand_.size(); ++i) {
                const double r = (cand_[i].id == qid0) ? std::max(0.0, p_[i] - qp0) : p_[i];
                res_[i] = r;
                res_sum += r;
            }
        } else if (!use_q_map) {
            for (size_t i = 0; i < cand_.size(); ++i) {
                const int32_t id = cand_[i].id;
                double qx = 0.0;
                if (id >= q_min_id && id <= q_max_id) {
                    for (int m = 0; m < q_cnt; ++m) {
                        if (q_small_id[m] == id) {
                            qx = q_small_p[m];
                            break;
                        }
                    }
                }
                const double r = std::max(0.0, p_[i] - qx);
                res_[i] = r;
                res_sum += r;
            }
        } else {
            const uint32_t* stamp = topk_stamp_.data();
            const double* qprob = q_prob_.data();
            for (size_t i = 0; i < cand_.size(); ++i) {
                const int32_t id = cand_[i].id;
                double qx = 0.0;
                if (id >= q_min_id && id <= q_max_id && stamp[(size_t) id] == q_gen) {
                    qx = qprob[(size_t) id];
                }
                const double r = std::max(0.0, p_[i] - qx);
                res_[i] = r;
                res_sum += r;
            }
        }

        if (!(res_sum > 0.0) || !std::isfinite(res_sum)) {
            // Degenerate numerical tie where p == q everywhere; sample directly from p_.
            tok_out = cand_[std::discrete_distribution<size_t>(p_.begin(), p_.end())(rng)].id;
            return false;
        }

        const double target = std::generate_canonical<double, 53>(rng) * res_sum;
        double cum = 0.0;
        size_t pick_idx = 0;
        size_t last_pos = 0;
        bool picked = false;
        for (size_t i = 0; i < res_.size(); ++i) {
            if (res_[i] > 0.0) {
                last_pos = i;
                cum += res_[i];
                if (!picked && target < cum) {
                    pick_idx = i;
                    picked = true;
                    break;
                }
            }
        }
        tok_out = cand_[picked ? pick_idx : last_pos].id;
        return false;
    }

    bool verify_leviathan_siblings_built(int n_vocab, std::mt19937_64& rng, const int32_t* child_tokens,
                                         const int32_t* const* child_q_ids, const float* const* child_q_p,
                                         const int* child_q_n, int n_children, int32_t& tok_out,
                                         int& accepted_child_idx) {
        accepted_child_idx = -1;
        if (n_children <= 0 || child_tokens == nullptr) {
            tok_out = cand_[std::discrete_distribution<size_t>(p_.begin(), p_.end())(rng)].id;
            return false;
        }

        constexpr int kSmallQ = 32;
        int32_t q_small_id[kSmallQ];
        double q_small_p[kSmallQ];

        cur_p_.assign(p_.begin(), p_.end());
        res_.resize(cand_.size());
        bool have_unnorm_res = false;
        double last_res_sum = 0.0;

        for (int j = 0; j < n_children; ++j) {
            const int32_t draft_token = child_tokens[j];
            const int32_t* q_ids = child_q_ids ? child_q_ids[j] : nullptr;
            const float* q_p = child_q_p ? child_q_p[j] : nullptr;
            const int q_n = child_q_n ? child_q_n[j] : 0;

            int q_cnt = 0;
            double q_sum = 0.0;
            bool use_q_map = false;
            uint32_t q_gen = 0u;
            int32_t q_min_id = INT32_MAX, q_max_id = -1;

            if (q_ids != nullptr && q_p != nullptr && q_n > 0) {
                if (q_n <= kSmallQ) {
                    for (int m = 0; m < q_n; ++m) {
                        const int32_t id = q_ids[m];
                        const float qp = q_p[m];
                        if (id < 0 || id >= n_vocab || !(qp > 0.f) || !std::isfinite(qp)) continue;
                        q_sum += (double) qp;
                        int at = -1;
                        for (int k = 0; k < q_cnt; ++k) {
                            if (q_small_id[k] == id) {
                                at = k;
                                break;
                            }
                        }
                        if (at >= 0) {
                            q_small_p[at] += (double) qp;
                        } else {
                            q_small_id[q_cnt] = id;
                            q_small_p[q_cnt] = (double) qp;
                            ++q_cnt;
                            if (id < q_min_id) q_min_id = id;
                            if (id > q_max_id) q_max_id = id;
                        }
                    }
                } else {
                    use_q_map = true;
                    q_gen = next_vocab_stamp((size_t) n_vocab);
                    if (q_prob_.size() < (size_t) n_vocab) q_prob_.resize((size_t) n_vocab);
                    q_touched_.clear();
                    uint32_t* stamp = topk_stamp_.data();
                    double* qprob = q_prob_.data();
                    for (int m = 0; m < q_n; ++m) {
                        const int32_t id = q_ids[m];
                        const float qp = q_p[m];
                        if (id < 0 || id >= n_vocab || !(qp > 0.f) || !std::isfinite(qp)) continue;
                        q_sum += (double) qp;
                        if (stamp[(size_t) id] != q_gen) {
                            stamp[(size_t) id] = q_gen;
                            qprob[(size_t) id] = (double) qp;
                            q_touched_.push_back(id);
                        } else {
                            qprob[(size_t) id] += (double) qp;
                        }
                        if (id < q_min_id) q_min_id = id;
                        if (id > q_max_id) q_max_id = id;
                    }
                }
            }

            if (!(q_sum > 0.0) || !std::isfinite(q_sum)) {
                use_q_map = false;
                q_cnt = 0;
                if (draft_token >= 0 && draft_token < n_vocab) {
                    q_small_id[0] = draft_token;
                    q_small_p[0] = 1.0;
                    q_cnt = 1;
                    q_min_id = q_max_id = draft_token;
                }
            } else {
                const double inv_q = 1.0 / q_sum;
                if (use_q_map) {
                    double* qprob = q_prob_.data();
                    for (const int32_t id : q_touched_) qprob[(size_t) id] *= inv_q;
                } else {
                    for (int k = 0; k < q_cnt; ++k) q_small_p[k] *= inv_q;
                }
            }

            double p_d = 0.0;
            for (size_t i = 0; i < cand_.size(); ++i) {
                if (cand_[i].id == draft_token) {
                    p_d = cur_p_[i];
                    break;
                }
            }
            double q_d = 0.0;
            if (use_q_map) {
                if (draft_token >= 0 && draft_token < n_vocab && topk_stamp_[(size_t) draft_token] == q_gen) {
                    q_d = q_prob_[(size_t) draft_token];
                }
            } else {
                for (int k = 0; k < q_cnt; ++k) {
                    if (q_small_id[k] == draft_token) {
                        q_d = q_small_p[k];
                        break;
                    }
                }
            }

            const double u_acc = std::generate_canonical<double, 53>(rng);
            if (q_d > 0.0 && p_d > 0.0 && (p_d >= q_d || u_acc * q_d < p_d)) {
                tok_out = draft_token;
                accepted_child_idx = j;
                return true;
            }

            double res_sum = 0.0;
            if (!use_q_map && q_cnt == 1) {
                const int32_t qid0 = q_small_id[0];
                const double qp0 = q_small_p[0];
                for (size_t i = 0; i < cand_.size(); ++i) {
                    const double r = (cand_[i].id == qid0) ? std::max(0.0, cur_p_[i] - qp0) : cur_p_[i];
                    res_[i] = r;
                    res_sum += r;
                }
            } else if (!use_q_map) {
                for (size_t i = 0; i < cand_.size(); ++i) {
                    const int32_t id = cand_[i].id;
                    double qx = 0.0;
                    if (id >= q_min_id && id <= q_max_id) {
                        for (int k = 0; k < q_cnt; ++k) {
                            if (q_small_id[k] == id) {
                                qx = q_small_p[k];
                                break;
                            }
                        }
                    }
                    const double r = std::max(0.0, cur_p_[i] - qx);
                    res_[i] = r;
                    res_sum += r;
                }
            } else {
                const uint32_t* stamp = topk_stamp_.data();
                const double* qprob = q_prob_.data();
                for (size_t i = 0; i < cand_.size(); ++i) {
                    const int32_t id = cand_[i].id;
                    double qx = 0.0;
                    if (id >= q_min_id && id <= q_max_id && stamp[(size_t) id] == q_gen) {
                        qx = qprob[(size_t) id];
                    }
                    const double r = std::max(0.0, cur_p_[i] - qx);
                    res_[i] = r;
                    res_sum += r;
                }
            }

            if (!(res_sum > 0.0) || !std::isfinite(res_sum)) {
                have_unnorm_res = false;
                break;
            }
            if (j + 1 < n_children) {
                const double inv_r = 1.0 / res_sum;
                for (size_t i = 0; i < cand_.size(); ++i) cur_p_[i] = res_[i] * inv_r;
            } else {
                have_unnorm_res = true;
                last_res_sum = res_sum;
            }
        }

        if (!have_unnorm_res) {
            tok_out = cand_[std::discrete_distribution<size_t>(cur_p_.begin(), cur_p_.end())(rng)].id;
            return false;
        }

        const double target = std::generate_canonical<double, 53>(rng) * last_res_sum;
        double cum = 0.0;
        size_t pick_idx = 0;
        size_t last_pos = 0;
        bool picked = false;
        for (size_t i = 0; i < res_.size(); ++i) {
            if (res_[i] > 0.0) {
                last_pos = i;
                cum += res_[i];
                if (!picked && target < cum) {
                    pick_idx = i;
                    picked = true;
                    break;
                }
            }
        }
        tok_out = cand_[picked ? pick_idx : last_pos].id;
        return false;
    }

    struct Cand {
        float logit;
        int id;
    };

    static inline int ctz32(uint32_t w) noexcept {
#if defined(_MSC_VER)
        unsigned long idx = 0;
        _BitScanForward(&idx, w);
        return (int) idx;
#else
        return __builtin_ctz(w);
#endif
    }

    static inline int popcount32(uint32_t w) noexcept {
#if defined(__aarch64__) || defined(__POPCNT__)
        return __builtin_popcount(w);
#else
        w = w - ((w >> 1) & 0x55555555u);
        w = (w & 0x33333333u) + ((w >> 2) & 0x33333333u);
        return (int) ((((w + (w >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
#endif
    }

    static inline float sanitize_cand_logit(float v, uint64_t& bad_count) noexcept {
        if (std::isfinite(v)) return v;
        if (v == -INFINITY) return -INFINITY;
        ++bad_count;
        return -INFINITY;
    }

    bool use_fast_topp() const noexcept {
        return fast_topp_mode_ < 0 ? fast_topp_enabled() : (fast_topp_mode_ != 0);
    }

    /// Exact O(V) interval-certified top_p nucleus reduction for unconstrained top_k == 0 sampling.
    /// Mirrors legacy sanitize_cand_logit, by_logit tie-breaking, and (double)(v - m) softmax arithmetic.
    /// On return true, cand_ holds the exact retained finite prefix sorted by by_logit and bad_count is set.
    /// On return false, bad_count is untouched and the caller runs the exact legacy full sort + top_p path.
    template <typename Cmp>
    bool try_build_fast_topp_dist(const float* logits, int n_vocab, float top_p, uint64_t& bad_count, Cmp by_logit) {
        // Pass 1: find finite maximum (lowest id on tie) and count non-finite logits != -INFINITY.
        float m = -INFINITY;
        int32_t m_id = -1;
        uint64_t bc = 0;
        for (int i = 0; i < n_vocab; ++i) {
            const float v = logits[i];
            if (std::isfinite(v)) {
                if (v > m) {
                    m = v;
                    m_id = i;
                }
            } else if (v != -INFINITY) {
                ++bc;
            }
        }
        if (m_id < 0) return false;
        if (top_p <= 0.f) {
            cand_.resize(1);
            cand_[0] = {m, m_id};
            bad_count = bc;
            return true;
        }

        // Pass 2: interval-certified threshold scan over widening bands with a 64-bin 0.5-wide tail upper-bound
        // histogram so heavy-tail distributions certify at tight deltas instead of overflowing kMaxHot.
        static constexpr float kDeltas[4] = {10.0f, 14.0f, 20.0f, 34.0f};
        static constexpr size_t kMaxHot = 16384;
        const float eps_m = m - std::nextafter(m, -INFINITY);
        for (float delta : kDeltas) {
            const float cut = m - delta;
            if (!std::isfinite(cut) || !(cut < m)) return false;
            const float eps_cut = std::max(eps_m, cut - std::nextafter(cut, -INFINITY));
            const bool use_hist = std::isfinite(eps_cut) && eps_cut <= 0.0625f;
            const double exp_cut = std::exp((double) (cut - m)) * (1.0 + 1e-12);

            cand_hot_.clear();
            double z_hot = 0.0;
            size_t n_tail = 0;
            size_t bins[64] = {};
            size_t n_far = 0;
            bool overflow = false;
            for (int i = 0; i < n_vocab; ++i) {
                const float v = logits[i];
                if (v >= cut) {
                    if (std::isfinite(v)) {
                        if (cand_hot_.size() >= kMaxHot) {
                            overflow = true;
                            break;
                        }
                        cand_hot_.push_back({v, i});
                        z_hot += std::exp((double) (v - m));
                    }
                } else if (v > -INFINITY) {
                    if (use_hist) {
                        const float diff = cut - v;
                        if (diff < 32.0f) {
                            int b = (int) (diff * 2.0f);
                            if (b < 0) b = 0;
                            if (b > 63) b = 63;
                            ++bins[b];
                        } else {
                            ++n_far;
                        }
                    } else {
                        ++n_tail;
                    }
                }
            }
            if (overflow) return false;
            if (cand_hot_.empty() || !std::isfinite(z_hot) || !(z_hot > 0.0)) return false;

            std::sort(cand_hot_.begin(), cand_hot_.end(), by_logit);

            double z_tail_ub = 0.0;
            if (use_hist) {
                // 4 * max(eps_cut, 1e-4f) bounds IEEE-754 RN-even rounding in m-delta, cut-v, and v-m.
                const double bin_pad = (double) (4.0f * std::max(eps_cut, 1e-4f));
                for (int b = 0; b < 64; ++b) {
                    if (bins[b] == 0) continue;
                    const double ub =
                        std::min(1.0, std::exp(-((double) delta + 0.5 * (double) b) + bin_pad) * (1.0 + 1e-12));
                    z_tail_ub += (double) bins[b] * ub;
                }
                if (n_far > 0) {
                    const double far_ub = std::min(1.0, std::exp(-((double) delta + 32.0) + bin_pad) * (1.0 + 1e-12));
                    z_tail_ub += (double) n_far * far_ub;
                }
            } else {
                z_tail_ub = (double) n_tail * exp_cut;
            }
            const double z_lb = z_hot;
            const double z_ub = z_hot + z_tail_ub;
            if (!std::isfinite(z_ub)) return false;

            // Margin bounds FP64 summation-order drift (index order vs descending order over n_vocab terms)
            // plus division/accumulation rounding in legacy softmax() and the top_p cumulative scan.
            const double margin = (1e-11 + (double) n_vocab * 5e-16) * z_ub + 1e-14;
            const double target_hi = (double) top_p * z_ub + margin;
            const double target_lo = (double) top_p * z_lb - margin;

            double cum_w = 0.0;
            double prev_cum_w = 0.0;
            for (size_t i = 0; i < cand_hot_.size(); ++i) {
                cum_w += std::exp((double) (cand_hot_[i].logit - m));
                if (cum_w >= target_hi) {
                    if (i == 0 || prev_cum_w < target_lo) {
                        cand_.assign(cand_hot_.data(), cand_hot_.data() + i + 1);
                        bad_count = bc;
                        return true;
                    }
                    break;  // Certified boundary ambiguity; retry wider band or fall back to legacy.
                }
                prev_cum_w = cum_w;
            }
        }
        return false;
    }

    /// Builds filtered target distribution in `cand_` / `p_`.
    /// Returns false when `s.temperature <= 0.f` (writing greedy argmax into `greedy_tok`).
    bool build_target_dist(const float* logits, int n_vocab, const Sampling& s, const std::vector<int32_t>& history,
                           int32_t& greedy_tok, const int32_t* grammar_mask = nullptr) {
        if (n_vocab <= 0 || !logits) {
            greedy_tok = 0;
            return false;
        }
        const bool biased = !s.logit_bias.empty();
        const bool pen = penalizes(s);
        if (biased || pen) {
            pen_.assign(logits, logits + n_vocab);
            if (biased) apply_logit_bias(s);
            if (pen) penalize(s, history);
            logits = pen_.data();
        }
        uint64_t bad_count = 0;
        bool top_p_applied = false;
        auto by_logit = [](const Cand& a, const Cand& b) { return a.logit != b.logit ? a.logit > b.logit : a.id < b.id; };
        if (grammar_mask == nullptr) {
            if (s.temperature <= 0.f) {
                greedy_tok = (int32_t) most_likely_guarded(logits, n_vocab, &nonfinite_stats_);
                return false;
            }

            // The k best, the best first and of equals the lower id.  A token is a candidate only when it beats the
            // worst of the k so far, which is the heap's first; most of a vocabulary never does.
            const size_t k = s.top_k > 0 ? std::min((size_t) s.top_k, (size_t) n_vocab) : (size_t) n_vocab;
            if (use_fast_topp() && k == (size_t) n_vocab && s.top_p < 1.f && n_vocab > 128 &&
                try_build_fast_topp_dist(logits, n_vocab, s.top_p, bad_count, by_logit)) {
                top_p_applied = true;
            } else {
                bad_count = 0;
                cand_.resize(k);
                if (k == (size_t) n_vocab) {
                    for (int i = 0; i < n_vocab; ++i)
                        cand_[(size_t) i] = {sanitize_cand_logit(logits[i], bad_count), i};
                    std::sort(cand_.begin(), cand_.end(), by_logit);
                } else {
                    for (int i = 0; i < (int) k; ++i)
                        cand_[(size_t) i] = {sanitize_cand_logit(logits[i], bad_count), i};
                    std::make_heap(cand_.begin(), cand_.end(), by_logit);
                    float worst = cand_.front().logit;
                    int i = (int) k;
                    // 8-wide branchless fast-skip (IEEE-754 NaN-safe; bit-identical tie-breaking to scalar scan).
                    for (; i + 8 <= n_vocab; i += 8) {
                        const float* p = logits + i;
                        const int any = (int) (p[0] > worst) | (int) (p[1] > worst) | (int) (p[2] > worst) |
                                        (int) (p[3] > worst) | (int) (p[4] > worst) | (int) (p[5] > worst) |
                                        (int) (p[6] > worst) | (int) (p[7] > worst);
                        if (!any) continue;
                        for (int j = 0; j < 8; ++j) {
                            const float v = p[j];
                            if (v > worst) {
                                if (!std::isfinite(v)) {
                                    ++bad_count;
                                    continue;
                                }
                                std::pop_heap(cand_.begin(), cand_.end(), by_logit);
                                cand_.back() = {v, i + j};
                                std::push_heap(cand_.begin(), cand_.end(), by_logit);
                                worst = cand_.front().logit;
                            }
                        }
                    }
                    for (; i < n_vocab; ++i) {
                        const float v = logits[i];
                        if (v > worst) {
                            if (!std::isfinite(v)) {
                                ++bad_count;
                                continue;
                            }
                            std::pop_heap(cand_.begin(), cand_.end(), by_logit);
                            cand_.back() = {v, i};
                            std::push_heap(cand_.begin(), cand_.end(), by_logit);
                            worst = cand_.front().logit;
                        }
                    }
                    std::sort_heap(cand_.begin(), cand_.end(), by_logit);
                }
            }
        } else {
            // Zero-copy 32-bit word-skipping scan over grammar-allowed tokens only.
            const int n_words = (n_vocab + 31) >> 5;
            const int rem = n_vocab & 31;
            const uint32_t tail_mask = rem == 0 ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            if (s.temperature <= 0.f) {
                int32_t first_allowed = -1;
                int32_t best_id = -1;
                float best_v = -INFINITY;
                for (int wi = 0; wi < n_words; ++wi) {
                    uint32_t w = static_cast<uint32_t>(grammar_mask[wi]);
                    if (wi == n_words - 1) w &= tail_mask;
                    if (w == 0u) continue;
                    const int base = wi << 5;
                    if (first_allowed < 0) first_allowed = base + ctz32(w);
                    if (base + 32 <= n_vocab && popcount32(w) > 4) {
                        const float* p = logits + base;
                        for (int g = 0; g < 32; g += 8) {
                            const float* q = p + g;
                            const int any = (int) (q[0] > best_v) | (int) (q[1] > best_v) | (int) (q[2] > best_v) |
                                            (int) (q[3] > best_v) | (int) (q[4] > best_v) | (int) (q[5] > best_v) |
                                            (int) (q[6] > best_v) | (int) (q[7] > best_v);
                            if (!any) continue;
                            if (w == 0xFFFFFFFFu) {
                                for (int b = 0; b < 8; ++b) {
                                    const float v = q[b];
                                    if (v > best_v) {
                                        if (!std::isfinite(v)) {
                                            ++bad_count;
                                            continue;
                                        }
                                        best_v = v;
                                        best_id = base + g + b;
                                    }
                                }
                            } else {
                                uint32_t sub = (w >> g) & 0xFFu;
                                while (sub != 0u) {
                                    const int b = ctz32(sub);
                                    sub &= sub - 1u;
                                    const float v = q[b];
                                    if (v > best_v) {
                                        if (!std::isfinite(v)) {
                                            ++bad_count;
                                            continue;
                                        }
                                        best_v = v;
                                        best_id = base + g + b;
                                    }
                                }
                            }
                        }
                    } else {
                        while (w != 0u) {
                            const int b = ctz32(w);
                            w &= w - 1u;
                            const float v = logits[base + b];
                            if (v > best_v) {
                                if (!std::isfinite(v)) {
                                    ++bad_count;
                                    continue;
                                }
                                best_v = v;
                                best_id = base + b;
                            }
                        }
                    }
                }
                if (best_id < 0) {
                    uint64_t bad_allowed = 0;
                    for (int wi = 0; wi < n_words; ++wi) {
                        uint32_t w = static_cast<uint32_t>(grammar_mask[wi]);
                        if (wi == n_words - 1) w &= tail_mask;
                        if (w == 0u) continue;
                        const int base = wi << 5;
                        while (w != 0u) {
                            const int b = ctz32(w);
                            w &= w - 1u;
                            const float v = logits[base + b];
                            if (!std::isfinite(v) && v != -INFINITY) ++bad_allowed;
                        }
                    }
                    if (bad_allowed > 0) {
                        record_nonfinite_collapse("sampler_grammar_greedy", bad_allowed, &nonfinite_stats_);
                        throw NonFiniteLogitsError(
                            "non-finite logits collapse in grammar-constrained greedy decode (" +
                            std::to_string(bad_allowed) + " NaN/+Inf, no finite allowed candidates)");
                    }
                    greedy_tok = (first_allowed >= 0) ? first_allowed : 0;
                    return false;
                }
                if (bad_count > 0) record_nonfinite_sanitized("sampler_grammar_greedy", bad_count, &nonfinite_stats_);
                greedy_tok = best_id;
                return false;
            }

            const size_t k = s.top_k > 0 ? std::min((size_t) s.top_k, (size_t) n_vocab) : (size_t) n_vocab;
            cand_.clear();
            if (k == (size_t) n_vocab) {
                for (int wi = 0; wi < n_words; ++wi) {
                    uint32_t w = static_cast<uint32_t>(grammar_mask[wi]);
                    if (wi == n_words - 1) w &= tail_mask;
                    if (w == 0u) continue;
                    const int base = wi << 5;
                    if (w == 0xFFFFFFFFu) {
                        const float* p = logits + base;
                        for (int b = 0; b < 32; ++b)
                            cand_.push_back({sanitize_cand_logit(p[b], bad_count), base + b});
                    } else {
                        while (w != 0u) {
                            const int b = ctz32(w);
                            w &= w - 1u;
                            cand_.push_back({sanitize_cand_logit(logits[base + b], bad_count), base + b});
                        }
                    }
                }
                if (cand_.empty()) {
                    greedy_tok = 0;
                    return false;
                }
                std::sort(cand_.begin(), cand_.end(), by_logit);
            } else {
                cand_.reserve(k);
                bool heap_ready = false;
                float worst = -INFINITY;
                auto consider = [&](float v, int id) {
                    if (!heap_ready) {
                        cand_.push_back({sanitize_cand_logit(v, bad_count), id});
                        if (cand_.size() == k) {
                            std::make_heap(cand_.begin(), cand_.end(), by_logit);
                            worst = cand_.front().logit;
                            heap_ready = true;
                        }
                    } else if (v > worst) {
                        if (!std::isfinite(v)) {
                            ++bad_count;
                            return;
                        }
                        std::pop_heap(cand_.begin(), cand_.end(), by_logit);
                        cand_.back() = {v, id};
                        std::push_heap(cand_.begin(), cand_.end(), by_logit);
                        worst = cand_.front().logit;
                    }
                };
                for (int wi = 0; wi < n_words; ++wi) {
                    uint32_t w = static_cast<uint32_t>(grammar_mask[wi]);
                    if (wi == n_words - 1) w &= tail_mask;
                    if (w == 0u) continue;
                    const int base = wi << 5;
                    if (heap_ready && base + 32 <= n_vocab && popcount32(w) > 4) {
                        const float* p = logits + base;
                        for (int g = 0; g < 32; g += 8) {
                            const float* q = p + g;
                            const int any = (int) (q[0] > worst) | (int) (q[1] > worst) | (int) (q[2] > worst) |
                                            (int) (q[3] > worst) | (int) (q[4] > worst) | (int) (q[5] > worst) |
                                            (int) (q[6] > worst) | (int) (q[7] > worst);
                            if (!any) continue;
                            if (w == 0xFFFFFFFFu) {
                                for (int b = 0; b < 8; ++b) {
                                    const float v = q[b];
                                    if (v > worst) {
                                        if (!std::isfinite(v)) {
                                            ++bad_count;
                                            continue;
                                        }
                                        std::pop_heap(cand_.begin(), cand_.end(), by_logit);
                                        cand_.back() = {v, base + g + b};
                                        std::push_heap(cand_.begin(), cand_.end(), by_logit);
                                        worst = cand_.front().logit;
                                    }
                                }
                            } else {
                                uint32_t sub = (w >> g) & 0xFFu;
                                while (sub != 0u) {
                                    const int b = ctz32(sub);
                                    sub &= sub - 1u;
                                    const float v = q[b];
                                    if (v > worst) {
                                        if (!std::isfinite(v)) {
                                            ++bad_count;
                                            continue;
                                        }
                                        std::pop_heap(cand_.begin(), cand_.end(), by_logit);
                                        cand_.back() = {v, base + g + b};
                                        std::push_heap(cand_.begin(), cand_.end(), by_logit);
                                        worst = cand_.front().logit;
                                    }
                                }
                            }
                        }
                    } else if (w == 0xFFFFFFFFu) {
                        const float* p = logits + base;
                        for (int b = 0; b < 32; ++b) consider(p[b], base + b);
                    } else {
                        while (w != 0u) {
                            const int b = ctz32(w);
                            w &= w - 1u;
                            consider(logits[base + b], base + b);
                        }
                    }
                }
                if (cand_.empty()) {
                    greedy_tok = 0;
                    return false;
                }
                if (heap_ready) std::sort_heap(cand_.begin(), cand_.end(), by_logit);
                else std::sort(cand_.begin(), cand_.end(), by_logit);
            }
        }

        if (cand_.empty()) {
            greedy_tok = 0;
            return false;
        }
        if (!std::isfinite(cand_[0].logit)) {
            uint64_t bad_total = 0;
            if (grammar_mask == nullptr) {
                for (int i = 0; i < n_vocab; ++i) {
                    const float v = logits[i];
                    if (!std::isfinite(v) && v != -INFINITY) ++bad_total;
                }
            } else {
                const int n_words = (n_vocab + 31) >> 5;
                const int rem = n_vocab & 31;
                const uint32_t tail_mask = rem == 0 ? 0xFFFFFFFFu : ((1u << rem) - 1u);
                for (int wi = 0; wi < n_words; ++wi) {
                    uint32_t w = static_cast<uint32_t>(grammar_mask[wi]);
                    if (wi == n_words - 1) w &= tail_mask;
                    if (w == 0u) continue;
                    const int base = wi << 5;
                    while (w != 0u) {
                        const int b = ctz32(w);
                        w &= w - 1u;
                        const float v = logits[base + b];
                        if (!std::isfinite(v) && v != -INFINITY) ++bad_total;
                    }
                }
            }
            if (bad_total > 0) {
                record_nonfinite_collapse("sampler", bad_total, &nonfinite_stats_);
                throw NonFiniteLogitsError("non-finite logits collapse in sampler (" + std::to_string(bad_total) +
                                           " NaN/+Inf, no finite candidates)");
            }
        } else {
            while (cand_.size() > 1 && !std::isfinite(cand_.back().logit)) cand_.pop_back();
            if (bad_count > 0) record_nonfinite_sanitized("sampler", bad_count, &nonfinite_stats_);
        }

        finalize_target_dist(s, top_p_applied);
        return true;
    }

    void finalize_target_dist(const Sampling& s, bool top_p_applied = false) {
        if (s.top_p < 1.f && !top_p_applied) {
            softmax();
            double cum = 0.0;
            size_t keep = cand_.size();
            for (size_t i = 0; i < cand_.size(); ++i) {
                cum += p_[i];
                if (cum >= s.top_p) {
                    keep = i + 1;
                    break;
                }
            }
            cand_.resize(keep);
        }
        if (s.min_p > 0.f) {
            const float floor = cand_[0].logit + std::log(s.min_p);
            size_t keep = 1;
            while (keep < cand_.size() && cand_[keep].logit >= floor) ++keep;
            cand_.resize(keep);
        }
        for (Cand& c : cand_) c.logit /= s.temperature;
        softmax();
    }

    bool try_build_target_dist_from_topk(const TopKRow& tk, int n_vocab, const Sampling& s,
                                         const std::vector<int32_t>& history, int32_t& greedy_tok,
                                         bool& dist_ready, const int32_t* grammar_mask = nullptr) {
        if (grammar_mask != nullptr) return false;
        if ((tk.flags & (kTopKOverflow | kTopKNonFinite)) != 0u) return false;
        if (n_vocab <= 0 || tk.count <= 0 || tk.count > TopKRow::kCap || tk.count > n_vocab) return false;
        const int m = tk.count;
        const bool unbounded_k = (s.temperature > 0.f && (s.top_k <= 0 || s.top_k > m));
        if (unbounded_k && (!std::isfinite(s.temperature) || !std::isfinite(s.top_p) || !std::isfinite(s.min_p)))
            return false;

        const bool pen = penalizes(s);
        if (pen && (!std::isfinite(s.penalty_repeat) || !std::isfinite(s.penalty_freq) ||
                    !std::isfinite(s.penalty_present) || !(s.penalty_repeat >= 1.f) || !(s.penalty_freq >= 0.f) ||
                    !(s.penalty_present >= 0.f)))
            return false;

        const bool biased = !s.logit_bias.empty();
        const bool use_stamp = pen || s.logit_bias.size() > 8u;

        cand_.resize((size_t) m);
        uint32_t gen = 0u;
        if (use_stamp) {
            gen = next_vocab_stamp((size_t) n_vocab);
            if (topk_slot_.size() < (size_t) n_vocab) topk_slot_.resize((size_t) n_vocab);
        }

        for (int i = 0; i < m; ++i) {
            const int32_t id = tk.ids[i];
            const float val = tk.vals[i];
            if (id < 0 || id >= n_vocab || !std::isfinite(val)) return false;
            if (unbounded_k && i > 0 && val > tk.vals[i - 1]) return false;
            if (use_stamp) {
                if (topk_stamp_[(size_t) id] == gen) return false;
                topk_stamp_[(size_t) id] = gen;
                topk_slot_[(size_t) id] = (uint8_t) i;
            }
            cand_[(size_t) i] = {val, id};
        }

        bool tail_biased = false;
        if (biased) {
            for (const auto& [id, bias] : s.logit_bias) {
                if (!std::isfinite(bias) || id < 0 || id >= n_vocab) continue;
                int slot = -1;
                if (use_stamp) {
                    if (topk_stamp_[(size_t) id] == gen) slot = (int) topk_slot_[(size_t) id];
                } else {
                    for (int i = 0; i < m; ++i) {
                        if (cand_[(size_t) i].id == id) {
                            if (slot >= 0) return false;
                            slot = i;
                            if (!unbounded_k) break;
                        }
                    }
                }
                if (slot >= 0) {
                    float& l = cand_[(size_t) slot].logit;
                    l = (bias <= -100.f) ? -INFINITY : (l + bias);
                } else if (bias > 0.f) {
                    return false;
                } else if (bias < 0.f) {
                    tail_biased = true;
                }
            }
        }

        bool tail_penalized = false;
        if (pen) {
            const auto [pen_beg, pen_end] = penalty_window_range(s, history.size());
            int counts[TopKRow::kCap] = {};
            for (size_t i = pen_beg; i < pen_end; ++i) {
                const int32_t id = history[i];
                if (id >= 0 && id < n_vocab) {
                    if (topk_stamp_[(size_t) id] == gen) {
                        ++counts[topk_slot_[(size_t) id]];
                    } else {
                        tail_penalized = true;
                    }
                }
            }
            for (int i = 0; i < m; ++i) {
                const int count = counts[i];
                if (count == 0) continue;
                float& l = cand_[(size_t) i].logit;
                if (!std::isfinite(l)) continue;
                if (s.penalty_repeat > 0.f && s.penalty_repeat != 1.f) {
                    l = l <= 0.f ? l * s.penalty_repeat : l / s.penalty_repeat;
                }
                l -= (float) count * s.penalty_freq + s.penalty_present;
            }
        }

        if (biased || pen) {
            for (int i = 0; i < m; ++i) {
                const float l = cand_[(size_t) i].logit;
                if (!std::isfinite(l) && l != -INFINITY) return false;
            }
        }

        auto by_logit = [](const Cand& a, const Cand& b) {
            return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
        };
        std::sort(cand_.begin(), cand_.end(), by_logit);

        if (!unbounded_k) {
            const int k_req = (s.temperature <= 0.f) ? 1 : std::min(s.top_k, n_vocab);
            if (k_req <= 0 || (int) cand_.size() < k_req) return false;
            const float kth_logit = cand_[(size_t) (k_req - 1)].logit;
            if (!std::isfinite(kth_logit)) return false;
            if (m < n_vocab && !(kth_logit > tk.vals[m - 1])) return false;

            cand_.resize((size_t) k_req);
            if (s.temperature <= 0.f) {
                greedy_tok = (int32_t) cand_[0].id;
                dist_ready = false;
                return true;
            }
            finalize_target_dist(s);
            dist_ready = true;
            return true;
        }

        // Lossless interval certificate for unbounded top_k (top_k <= 0 or top_k > m).
        const float m_raw = tk.vals[0];
        const float l_cut = tk.vals[m - 1];
        const float m_post = cand_[0].logit;
        if (!std::isfinite(m_post)) return false;

        if (m == n_vocab) {
            if (!use_stamp) {
                for (int i = 0; i < m; ++i) {
                    const int id_i = cand_[(size_t) i].id;
                    for (int j = i + 1; j < m; ++j) {
                        if (cand_[(size_t) j].id == id_i) return false;
                    }
                }
            }
            while (cand_.size() > 1 && !std::isfinite(cand_.back().logit)) cand_.pop_back();
            finalize_target_dist(s, /*top_p_applied=*/false);
            dist_ready = true;
            return true;
        }

        if (!(m_post > l_cut)) return false;

        // Case A: top_p < 1.0 (sandwich interval certificate over Z = Z_hot + Z_tail).
        if (s.top_p < 1.f) {
            if (s.top_p <= 0.f) {
                cand_.resize(1);
                finalize_target_dist(s, /*top_p_applied=*/true);
                dist_ready = true;
                return true;
            }
            double z_hot = 0.0;
            int n_above_cut = 0;
            for (int i = 0; i < m; ++i) {
                const float l = cand_[(size_t) i].logit;
                if (std::isfinite(l)) {
                    z_hot += std::exp((double) (l - m_post));
                    if (l > l_cut) ++n_above_cut;
                }
            }
            if (!(z_hot > 0.0) || !std::isfinite(z_hot)) return false;

            double z_tail_ub = (double) (n_vocab - m) * std::exp((double) (l_cut - m_post)) * (1.0 + 1e-12);
            if (s.top_k > m) {
                // At least n_above_cut tokens in cand_ strictly beat l_cut, so at most (k_eff - n_above_cut)
                // tail tokens can enter the top-k_eff set (handles penalized/excluded tokens in cand_).
                const int k_eff = std::min(s.top_k, n_vocab);
                const int max_tail_in_k = std::max(0, std::min(k_eff - n_above_cut, n_vocab - m));
                const double ub_topk = (double) max_tail_in_k * std::exp((double) (l_cut - m_post)) * (1.0 + 1e-12);
                z_tail_ub = std::min(z_tail_ub, ub_topk);
            }
            double z_tail_lb = 0.0;
            if ((tk.flags & kTopKHasExpSum) != 0u) {
                if (!std::isfinite(tk.total_exp_sum) || !(tk.total_exp_sum > 0.f)) return false;
                // Guard shift_diff <= 50.0 so FP32 subnormal FTZ on GPU (<= 2^-126 at m_raw) never amplifies past abs_pad.
                const double shift_diff = (double) m_raw - (double) m_post;
                if (shift_diff <= 50.0) {
                    double head_raw_sum = 0.0;
                    for (int i = 0; i < m; ++i) {
                        head_raw_sum += std::exp((double) (tk.vals[i] - m_raw));
                    }
                    // Pass-2 non-rescaled GPU sum has worst-case relative error < 2e-5; 2e-4 + n_vocab*1e-10 gives >11x safety margin.
                    const double rel_pad = 2e-4 + (double) n_vocab * 1e-10;
                    const double abs_pad = (double) n_vocab * 1e-12;
                    const double total_ub = (double) tk.total_exp_sum * (1.0 + rel_pad) + abs_pad;
                    if (total_ub < head_raw_sum * (1.0 - 1e-12)) return false;
                    const double ub_gpu_raw = std::max(0.0, total_ub - head_raw_sum * (1.0 - 1e-12));
                    const double ub_gpu = (ub_gpu_raw > 0.0) ? (ub_gpu_raw * std::exp(shift_diff)) : 0.0;
                    if (std::isfinite(ub_gpu)) {
                        z_tail_ub = std::min(z_tail_ub, ub_gpu);
                    }
                    // When no tail token was modified by penalties/bias, no top_k truncation drops tail tokens,
                    // and m_post == m_raw, GPU total_exp_sum also gives a rigorous lower bound on Z_tail so
                    // medium-entropy steps with non-trivial tail mass still certify without knife-edge false fallbacks.
                    if (!tail_penalized && !tail_biased && (s.top_k <= 0 || s.top_k >= n_vocab) && m_post == m_raw) {
                        const double total_lb = (double) tk.total_exp_sum * (1.0 - rel_pad) - abs_pad;
                        z_tail_lb = std::max(0.0, total_lb - head_raw_sum * (1.0 + 1e-12));
                    }
                }
            }
            if (!std::isfinite(z_tail_ub) || !std::isfinite(z_tail_lb) || z_tail_lb > z_tail_ub) return false;
            const double z_lb = z_hot + z_tail_lb;
            const double z_ub = z_hot + z_tail_ub;
            if (!std::isfinite(z_ub) || !(z_lb > 0.0)) return false;

            const double margin = (1e-11 + (double) n_vocab * 5e-16) * z_ub + 1e-14;
            const double target_hi = (double) s.top_p * z_ub + margin;
            const double target_lo = (double) s.top_p * z_lb - margin;

            double cum_w = 0.0;
            for (int i = 0; i < m; ++i) {
                const float l = cand_[(size_t) i].logit;
                if (!std::isfinite(l) || !(l > l_cut)) return false;
                const double prev_cum = cum_w;
                cum_w += std::exp((double) (l - m_post));
                if (cum_w >= target_hi) {
                    if (i > 0 && !(prev_cum < target_lo)) return false;
                    cand_.resize((size_t) (i + 1));
                    finalize_target_dist(s, /*top_p_applied=*/true);
                    dist_ready = true;
                    return true;
                }
            }
            return false;
        }

        // Case B: top_p >= 1.0 && min_p > 0.0.
        if (s.min_p > 0.f) {
            const float floor = m_post + std::log(s.min_p);
            if (!std::isfinite(floor)) return false;
            if (!(l_cut < std::nextafter(floor, -INFINITY))) return false;
            size_t keep = 1;
            while (keep < (size_t) m && cand_[keep].logit >= floor) ++keep;
            cand_.resize(keep);
            finalize_target_dist(s, /*top_p_applied=*/true);
            dist_ready = true;
            return true;
        }

        // Case C: top_p >= 1.0 && min_p <= 0.0 (unbounded full-vocab softmax).
        return false;
    }

    static bool penalizes(const Sampling& s) {
        return s.penalty_last_n != 0 &&
               (s.penalty_repeat != 1.f || s.penalty_freq != 0.f || s.penalty_present != 0.f);
    }

    // on pen_, the logits' copy (before penalties, matching docs/LOGIT_BIAS.md)
    void apply_logit_bias(const Sampling& s) {
        for (const auto& [id, bias] : s.logit_bias) {
            if (id < 0 || (size_t) id >= pen_.size() || !std::isfinite(bias)) continue;
            pen_[(size_t) id] = (bias <= -100.f) ? -INFINITY : (pen_[(size_t) id] + bias);
        }
    }

    uint32_t next_vocab_stamp(size_t n_vocab) {
        if (topk_stamp_.size() < n_vocab) topk_stamp_.resize(n_vocab, 0u);
        ++topk_gen_;
        if (topk_gen_ == 0u) {
            std::fill(topk_stamp_.begin(), topk_stamp_.end(), 0u);
            topk_gen_ = 1u;
        }
        return topk_gen_;
    }

    // on pen_, the logits' copy
    void penalize(const Sampling& s, const std::vector<int32_t>& history) {
        const auto [start, end] = penalty_window_range(s, history.size());
        if (start >= end) return;
        const size_t v_sz = pen_.size();
        if (v_sz == 0u) return;
        const uint32_t gen = next_vocab_stamp(v_sz);
        uint32_t* stamp = topk_stamp_.data();
        float* pen_data = pen_.data();
        const int32_t* hist = history.data();
        const bool do_repeat = (s.penalty_repeat > 0.f && s.penalty_repeat != 1.f);
        const float rep = s.penalty_repeat;
        const float freq = s.penalty_freq;
        const float pres = s.penalty_present;

        if (freq == 0.f) {
            // Single-pass zero-allocation path for presence_penalty / repetition_penalty.
            // `1.f * freq + pres` preserves IEEE-754 signed-zero parity with `(float) count * freq + pres`.
            const float sub = 1.f * freq + pres;
            for (size_t i = start; i < end; ++i) {
                const int32_t id = hist[i];
                if (id >= 0 && (size_t) id < v_sz && stamp[(size_t) id] != gen) {
                    stamp[(size_t) id] = gen;
                    float& l = pen_data[(size_t) id];
                    if (!std::isfinite(l)) continue;
                    if (do_repeat) {
                        l = l <= 0.f ? l * rep : l / rep;
                    }
                    l -= sub;
                }
            }
            return;
        }

        if (pen_count_.size() < v_sz) pen_count_.resize(v_sz);
        pen_touched_.clear();
        int32_t* counts = pen_count_.data();
        for (size_t i = start; i < end; ++i) {
            const int32_t id = hist[i];
            if (id >= 0 && (size_t) id < v_sz) {
                if (stamp[(size_t) id] != gen) {
                    stamp[(size_t) id] = gen;
                    counts[(size_t) id] = 1;
                    pen_touched_.push_back(id);
                } else {
                    ++counts[(size_t) id];
                }
            }
        }
        for (const int32_t id : pen_touched_) {
            float& l = pen_data[(size_t) id];
            if (!std::isfinite(l)) continue;
            if (do_repeat) {
                l = l <= 0.f ? l * rep : l / rep;
            }
            l -= (float) counts[(size_t) id] * freq + pres;
        }
    }

    void softmax() {
        p_.resize(cand_.size());
        float mx = cand_[0].logit;
        for (const Cand& c : cand_) mx = std::max(mx, c.logit);
        double sum = 0.0;
        if (std::isfinite(mx)) {
            for (size_t i = 0; i < cand_.size(); ++i) sum += p_[i] = std::exp((double) (cand_[i].logit - mx));
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) {
            const double u = 1.0 / (double) cand_.size();
            for (double& p : p_) p = u;
            return;
        }
        for (double& p : p_) p /= sum;
    }

    std::vector<Cand> cand_;
    std::vector<Cand> cand_hot_;
    std::vector<float> pen_;
    std::vector<double> p_;
    std::vector<double> cur_p_;
    std::vector<double> res_;
    std::vector<int32_t> pen_count_;
    std::vector<int32_t> pen_touched_;
    std::vector<double> q_prob_;
    std::vector<int32_t> q_touched_;
    std::vector<uint32_t> topk_stamp_;
    std::vector<uint8_t> topk_slot_;
    uint32_t topk_gen_ = 0;
    NonFiniteLogitStats nonfinite_stats_;
    int fast_topp_mode_ = -1;
};

}  // namespace strata::poly
