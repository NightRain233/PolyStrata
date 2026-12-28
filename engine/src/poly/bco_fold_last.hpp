// src/poly/bco_fold_last.hpp - eligibility, buffer bounds, and logits pool for BCO final-token folding.
//
// Header-only, GPU-free C++20 helpers used under opt-in STRATA_POLY_BCO_FOLD_LAST=1 so
// BCO lead and non-exact follower prompts fold their final token directly into Engine::read()
// and evaluate their batched LM-head logits once at the end of the last layer.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace strata::poly {

struct BcoFoldLastPrereqs {
    bool env_enabled = false;
    bool decision_empty = false;
    bool admit_valid = false;
    bool prefill_only = false;
    bool ephemeral = false;
    bool pictures_empty = false;
    bool co_set_non_empty = false;
    bool any_co_non_exact = false;
    bool engine_co_reads = false;
    bool basinkv_paged = false;
    bool stable = false;
    bool bco_split_active = false;
    int64_t max_new = 0;
    int64_t prompt_len = 0;
    int64_t lead_resumed = 0;
    int64_t max_read = 0;
    int64_t first_most = 0;
    bool can_bco_read_with_logits = false;
};

inline bool bco_fold_last_eligible(const BcoFoldLastPrereqs& p) noexcept {
    if (!p.env_enabled || !p.decision_empty || !p.admit_valid || p.prefill_only || p.ephemeral ||
        !p.pictures_empty || !p.co_set_non_empty || !p.any_co_non_exact || !p.engine_co_reads ||
        p.basinkv_paged || p.stable || p.bco_split_active ||
        p.max_new != 1 || p.prompt_len < 2 || !p.can_bco_read_with_logits) {
        return false;
    }
    if (p.lead_resumed < 0 || p.max_read < 1 || p.first_most < 1) {
        return false;
    }
    const int64_t lead_rem = p.prompt_len - p.lead_resumed;
    return lead_rem >= 1 && lead_rem <= p.max_read && lead_rem <= p.first_most;
}

struct BcoFoldChunkCheck {
    bool bco_fold_this = false;
    bool has_co_read = false;
    bool text = false;
    bool last = false;
    bool bco_split_active = false;
    bool stable = false;
    bool can_bco_read_with_logits = false;
    int64_t pos = 0;
    int64_t chunk_m = 0;
    int64_t prompt_len = 0;
};

enum class BcoFoldChunkAction {
    normal,        // bco_fold_this == false: run standard non-folded path
    fold_execute,  // safe to execute folded Engine::read(..., want_bco_logits=true)
    abort_fold,    // fail-closed: disarm fold, clear co_read, set co_done=false, retry solo iter
};

/// Ironclad chunk-loop guard for BCO final-token folding: never allow folded `co_read` entries to run
/// without `want_bco_logits=true` when any chunk split (`stable`, `bco_split_active`, `max_lead` truncation,
/// piece budget, etc.) prevents a single-pass final-chunk alignment (`pos + chunk_m == prompt_len`).
inline BcoFoldChunkAction bco_fold_last_chunk_action(const BcoFoldChunkCheck& c) noexcept {
    if (!c.bco_fold_this) return BcoFoldChunkAction::normal;
    const bool aligned_final =
        c.has_co_read && c.text && !c.last && !c.bco_split_active && !c.stable &&
        c.can_bco_read_with_logits && c.pos >= 0 && c.prompt_len >= 2 && c.pos < c.prompt_len &&
        c.chunk_m > 0 && c.chunk_m == (c.prompt_len - c.pos);
    return aligned_final ? BcoFoldChunkAction::fold_execute : BcoFoldChunkAction::abort_fold;
}

/// Pass 1 resident/RAM prefix-restored followers (`STRATA_POLY_BCO_PREFIX_RESTORE=1`) are explicitly excluded
/// from final-token folding so their suffix stops at `len - 1` and their final token runs through `engine.step()`.
inline bool bco_follower_fold_allowed(bool bco_fold_active, bool prefix_restore) noexcept {
    return bco_fold_active && !prefix_restore;
}

inline int64_t bco_follower_read_len(int64_t prompt_len, int64_t start_pos, bool fold_follower) noexcept {
    return fold_follower ? (prompt_len - start_pos) : (prompt_len - start_pos - 1);
}

enum class BcoFoldResolveKind {
    copy_exact_lead,
    use_folded_logits,
    step_last_token,
    drop_invalid,
};

/// Resolve how each admitted BCO follower obtains its first-token logits after a folded `Engine::read()`:
/// - exact prompts copy the leader's final state & folded logits;
/// - folded followers (`folded_read_idx >= 0`) move `co_folded_logits[folded_read_idx]` directly;
/// - explicitly non-folded followers (`folded_read_idx < 0`, e.g., Pass 1 prefix-restored) run `engine.step()`
///   for their final token with zero dropped tokens and zero misaligned logits.
inline BcoFoldResolveKind bco_fold_resolve_follower(bool is_exact,
                                                    int folded_read_idx,
                                                    size_t co_folded_logits_size,
                                                    bool folded_slot_valid,
                                                    bool lead_at_n,
                                                    bool lead_logits_valid) noexcept {
    if (is_exact) {
        return (lead_at_n && lead_logits_valid) ? BcoFoldResolveKind::copy_exact_lead
                                                : BcoFoldResolveKind::drop_invalid;
    }
    if (folded_read_idx >= 0) {
        return (static_cast<size_t>(folded_read_idx) < co_folded_logits_size && folded_slot_valid)
                   ? BcoFoldResolveKind::use_folded_logits
                   : BcoFoldResolveKind::drop_invalid;
    }
    return BcoFoldResolveKind::step_last_token;
}

inline bool bco_fold_last_can_fit_logits(bool next, bool split, bool draft, bool dump, bool co_reads,
                                         bool has_wlogits, int total_seqs, int wlogits_rows, int rows,
                                         int buf_rows, int streams, int n_embd, int n_vocab) noexcept {
    if (next || split || draft || dump || !co_reads || !has_wlogits) return false;
    if (total_seqs < 1 || total_seqs > wlogits_rows || total_seqs > rows || total_seqs > buf_rows) return false;
    if (streams < 1 || n_embd < 1 || n_vocab < 1) return false;
    // Non-UMA staging temporarily holds `total_seqs * streams * n_embd` floats inside `wlogits_`
    // (`wlogits_rows * n_vocab` floats) before copying to `r0` and running LM-head projection.
    const uint64_t seqs_u = static_cast<uint64_t>(total_seqs);
    const uint64_t streams_u = static_cast<uint64_t>(streams);
    const uint64_t embd_u = static_cast<uint64_t>(n_embd);
    const uint64_t wrows_u = static_cast<uint64_t>(wlogits_rows);
    const uint64_t vocab_u = static_cast<uint64_t>(n_vocab);
    if (seqs_u > UINT64_MAX / streams_u) return false;
    const uint64_t row_streams = seqs_u * streams_u;
    if (row_streams > UINT64_MAX / embd_u) return false;
    const uint64_t need_floats = row_streams * embd_u;
    if (wrows_u > UINT64_MAX / vocab_u) return true;
    const uint64_t cap_floats = wrows_u * vocab_u;
    return need_floats <= cap_floats;
}

struct BcoLogitsPool {
    size_t max_cap = 0;
    std::vector<std::vector<float>> free_list;

    void set_max_cap(size_t cap) {
        max_cap = cap;
        if (free_list.size() > max_cap) free_list.resize(max_cap);
    }

    std::vector<float> acquire_copy(const float* src, size_t n_vocab) {
        std::vector<float> buf;
        if (!free_list.empty()) {
            buf = std::move(free_list.back());
            free_list.pop_back();
        }
        if (n_vocab == 0) {
            buf.clear();
            return buf;
        }
        if (src != nullptr) {
            buf.assign(src, src + n_vocab);
        } else {
            buf.assign(n_vocab, 0.0f);
        }
        return buf;
    }

    void recycle(std::vector<float>& buf) {
        if (buf.capacity() > 0 && free_list.size() < max_cap) {
            buf.clear();
            free_list.push_back(std::move(buf));
        } else {
            std::vector<float>{}.swap(buf);
        }
    }

    void recycle_all(std::vector<std::vector<float>>& bufs) {
        for (auto& b : bufs) recycle(b);
        bufs.clear();
    }
};

namespace detail {

constexpr char bco_mw_ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

constexpr bool bco_mw_ieq(const char* a, const char* b) noexcept {
    if (a == nullptr || b == nullptr) return false;
    while (*a != '\0' && *b != '\0') {
        if (bco_mw_ascii_lower(*a) != *b) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

}  // namespace detail

/// Strict ASCII case-insensitive opt-in parser for STRATA_POLY_BCO_MULTI_WAVE:
/// accepts "1", "true", "on", "yes" only; nullptr/empty/"0"/"false"/"off"/"no"/other -> false.
constexpr bool parse_bco_multi_wave_env(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return false;
    return detail::bco_mw_ieq(v, "1") || detail::bco_mw_ieq(v, "true") ||
           detail::bco_mw_ieq(v, "on") || detail::bco_mw_ieq(v, "yes");
}

/// Tri-state resolver for STRATA_POLY_BCO_MULTI_WAVE: explicit env > tier_default.
constexpr bool resolve_bco_multi_wave_env(const char* raw, bool tier_default) noexcept {
    if (raw == nullptr || raw[0] == '\0') return tier_default;
    return parse_bco_multi_wave_env(raw);
}

/// Strict ASCII case-insensitive opt-in parser for STRATA_POLY_METAL_AGG_BCO:
/// accepts "1", "true", "on", "yes" only; nullptr/empty/"0"/"false"/"off"/"no"/other -> false.
constexpr bool parse_metal_agg_bco_env(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return false;
    return detail::bco_mw_ieq(v, "1") || detail::bco_mw_ieq(v, "true") ||
           detail::bco_mw_ieq(v, "on") || detail::bco_mw_ieq(v, "yes");
}

/// Tri-state resolver for STRATA_POLY_METAL_AGG_BCO: explicit env > tier_default.
constexpr bool resolve_metal_agg_bco_env(const char* raw, bool tier_default) noexcept {
    if (raw == nullptr || raw[0] == '\0') return tier_default;
    return parse_metal_agg_bco_env(raw);
}

/// Tri-state check for STRATA_POLY_METAL_AGG_BCO (explicit env > tier_default; Metal only).
inline bool metal_agg_bco_enabled(bool tier_default = false) noexcept {
#if defined(STRATA_GPU_METAL)
    const char* raw = std::getenv("STRATA_POLY_METAL_AGG_BCO");
    return resolve_metal_agg_bco_env((raw && *raw) ? raw : nullptr, tier_default);
#else
    (void) tier_default;
    return false;
#endif
}

struct BcoMultiWaveAdmission {
    bool env_enabled = false;
    bool bco_fold_active = false;
    bool is_split_stage = false;
    bool cold_prefix_split = false;
    bool basinkv_paged = false;
    bool has_pictures = false;
    bool prefill_only = false;
    bool ephemeral = false;
    bool no_preempt = false;
};

/// Unified admission gate for opt-in multi-wave chunked BCO prefill (STRATA_POLY_BCO_MULTI_WAVE=1).
constexpr bool bco_multi_wave_admissible(const BcoMultiWaveAdmission& p) noexcept {
    return p.env_enabled && !p.bco_fold_active && !p.is_split_stage && !p.cold_prefix_split &&
           !p.basinkv_paged && !p.has_pictures && !p.prefill_only && !p.ephemeral && !p.no_preempt;
}

/// Effective wave count for opt-in multi-wave chunked BCO prefill: keeps `base_waves` (4) on large
/// `max_read` tiers (e.g. 40,960 -> 4) while scaling up to `max_waves_cap` (16) on smaller `max_read`
/// tiers (e.g. Metal 8,192 -> 16) so at least `min_total_rows` (131,072) fit across waves.
constexpr int bco_multi_wave_effective_waves(int64_t max_read, int base_waves = 4,
                                             int64_t min_total_rows = 131072,
                                             int max_waves_cap = 16) noexcept {
    if (max_read <= 0 || base_waves <= 0 || max_waves_cap <= 0) return 0;
    const int clamped_base = std::min(base_waves, max_waves_cap);
    if (min_total_rows <= 0) return clamped_base;
    const int64_t need = (min_total_rows / max_read) + ((min_total_rows % max_read) != 0 ? 1 : 0);
    if (need <= clamped_base) return clamped_base;
    if (need >= max_waves_cap) return max_waves_cap;
    return static_cast<int>(need);
}

/// Admission total-row budget across all streams for opt-in multi-wave chunked BCO prefill.
/// Overflow-safe: returns 0 on non-positive inputs, saturates to INT64_MAX on overflow.
constexpr int64_t bco_multi_wave_max_total_rows(int64_t max_read, int max_waves = 4) noexcept {
    if (max_read <= 0 || max_waves <= 0) return 0;
    const int64_t w = static_cast<int64_t>(max_waves);
    if (max_read > std::numeric_limits<int64_t>::max() / w) return std::numeric_limits<int64_t>::max();
    return max_read * w;
}

struct BcoWaveSlice {
    int64_t lead_n = 0;
    std::vector<int64_t> co_n;
};

/// Plans one Engine::read() wave slice across the lead stream (`lead_rem`, clamped by `lead_cap`)
/// and `co_rems` followers subject to `lead_n + sum(co_n) <= max_read`.
/// - Single-wave fit: takes all of `min(lead_rem, lead_cap)` and all `co_rems[j]`.
/// - Multi-wave: gives each active stream a balanced share aligned down to `win_align` (when
///   `share >= win_align`) or `1024` (when `share >= 1024`), tops up unsatisfied streams within
///   the alignment cap when shorter streams leave unused budget, and always guarantees forward progress.
inline BcoWaveSlice plan_bco_wave_slice(int64_t lead_rem, const std::vector<int64_t>& co_rems,
                                        int64_t max_read, int64_t lead_cap, int64_t win_align) {
    BcoWaveSlice out{};
    out.co_n.assign(co_rems.size(), 0);
    if (max_read <= 0) return out;

    const int64_t eff_lead = (lead_rem > 0 && lead_cap > 0) ? std::min(lead_rem, lead_cap) : 0;
    int64_t active = eff_lead > 0 ? 1 : 0;
    bool fits_one_wave = (eff_lead <= max_read);
    int64_t co_sum = 0;
    for (int64_t r : co_rems) {
        if (r <= 0) continue;
        ++active;
        if (fits_one_wave) {
            if (r > (max_read - eff_lead) - co_sum) {
                fits_one_wave = false;
            } else {
                co_sum += r;
            }
        }
    }
    if (active == 0) return out;

    // Case 1: entire remaining batch fits in one wave (identical to single-wave BCO).
    if (fits_one_wave) {
        out.lead_n = eff_lead;
        for (size_t j = 0; j < co_rems.size(); ++j) {
            out.co_n[j] = co_rems[j] > 0 ? co_rems[j] : 0;
        }
        return out;
    }

    // Case 2: multi-wave slicing.
    const auto align_share = [&](int64_t s) noexcept -> int64_t {
        if (win_align > 0 && s >= win_align) return (s / win_align) * win_align;
        if (s >= 1024) return (s / 1024) * 1024;
        return s;
    };

    const int64_t base_share = max_read / active;
    const int64_t target = align_share(base_share);

    if (target <= 0) {
        // Degenerate tiny max_read (< active): guarantee forward progress starting with lead.
        int64_t budget = max_read;
        if (eff_lead > 0 && budget > 0) {
            out.lead_n = 1;
            --budget;
        }
        for (size_t j = 0; j < co_rems.size() && budget > 0; ++j) {
            if (co_rems[j] > 0) {
                out.co_n[j] = 1;
                --budget;
            }
        }
        return out;
    }

    int64_t used = 0;
    if (eff_lead > 0) {
        out.lead_n = std::min(eff_lead, target);
        used += out.lead_n;
    }
    for (size_t j = 0; j < co_rems.size(); ++j) {
        if (co_rems[j] > 0) {
            out.co_n[j] = std::min(co_rems[j], target);
            used += out.co_n[j];
        }
    }

    // If short streams left unused budget, top up remaining streams up to the per-stream alignment cap
    // (preserves exact win_align windows like 17,408 on 2x32K while avoiding extra waves on asymmetric mixes).
    const int64_t stream_cap =
        (win_align > 0 && max_read >= win_align) ? std::max(target, win_align) : max_read;
    const int64_t topup_unit = (win_align > 0 && max_read >= 1024) ? 1024 : 1;
    int64_t budget = max_read - used;
    while (budget > 0) {
        int64_t unsat = 0;
        if (eff_lead > out.lead_n && out.lead_n < stream_cap) ++unsat;
        for (size_t j = 0; j < co_rems.size(); ++j) {
            if (co_rems[j] > out.co_n[j] && out.co_n[j] < stream_cap) ++unsat;
        }
        if (unsat == 0) break;
        int64_t extra_each = budget / unsat;
        if (topup_unit > 1) extra_each = (extra_each / topup_unit) * topup_unit;
        if (extra_each <= 0) break;
        int64_t added_any = 0;
        if (eff_lead > out.lead_n && out.lead_n < stream_cap && budget > 0) {
            const int64_t want = std::min({eff_lead - out.lead_n, stream_cap - out.lead_n, extra_each, budget});
            if (want > 0) {
                out.lead_n += want;
                budget -= want;
                added_any += want;
            }
        }
        for (size_t j = 0; j < co_rems.size() && budget > 0; ++j) {
            if (co_rems[j] > out.co_n[j] && out.co_n[j] < stream_cap) {
                const int64_t want =
                    std::min({co_rems[j] - out.co_n[j], stream_cap - out.co_n[j], extra_each, budget});
                if (want > 0) {
                    out.co_n[j] += want;
                    budget -= want;
                    added_any += want;
                }
            }
        }
        if (added_any == 0) break;
    }

    return out;
}

}  // namespace strata::poly
