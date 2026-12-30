// src/poly/bco_fold_last.hpp - logits pool and multi-wave BCO prefill helpers.
#pragma once

#include "poly_env.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace strata::poly {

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
    return resolve_metal_agg_bco_env(env::env_nonempty_str("STRATA_POLY_METAL_AGG_BCO"), tier_default);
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

struct BcoMultiWaveAutoInfoGate {
    size_t batch_slots = 0;
    bool co_reads = false;
    bool basinkv_paged = false;
    bool tier_bco_multi_wave = false;
    bool bco_multi_wave_on = false;
    int64_t max_read = 0;
};

/// Returns the advertised `bco_max_rows` (> 0) when CUDA or Metal `INFO` should emit
/// `bco_multi_wave_auto=1 bco_max_rows=<N>`, or `0` when it must not be advertised.
/// Intentionally does not gate on `!bco_cold_prefix_split_enabled()` so verified CUDA
/// (e.g. sm120-8g-wddm-32g) and Metal (e.g. apple10-m5-16g, or any Mac with explicit
/// STRATA_POLY_BCO_COLD_PREFIX_SPLIT=1) tiers can run two-stage cold-prefix split on shared
/// prompts while falling through to multi-wave BCO overlap on disjoint prompts.
constexpr int64_t bco_multi_wave_auto_info_max_rows(const BcoMultiWaveAutoInfoGate& g) noexcept {
    if (g.batch_slots <= 1 || !g.co_reads || g.basinkv_paged || !g.tier_bco_multi_wave ||
        !g.bco_multi_wave_on || g.max_read <= 0) {
        return 0;
    }
    return bco_multi_wave_max_total_rows(g.max_read, bco_multi_wave_effective_waves(g.max_read));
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
