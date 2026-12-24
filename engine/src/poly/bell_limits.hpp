// A doorbell job is one routed expert, not one token. Both the mailbox
// and the device products (notably Engine::d_) must hold all the picks.
#pragma once

#include <cstdint>

namespace strata::poly {

constexpr bool bell_jobs_fit(int rows, int used, int card_rows, int job_cap) {
    const auto jobs = 1LL * rows * used;
    return rows > 0 && used > 0 && jobs <= card_rows && jobs <= job_cap;
}

// Metal doorbell capacity: per-token scratch holds buf_rows tokens while
// Engine::d_ holds card_rows routed expert products. When use_card_rows is
// false, preserves the legacy min(card_rows, buf_rows) bound.
constexpr bool metal_bell_jobs_fit(int rows, int used, int card_rows, int buf_rows,
                                   int job_cap, bool use_card_rows) {
    if (rows <= 0 || used <= 0 || card_rows <= 0 || buf_rows <= 0 || job_cap <= 0) return false;
    if (!use_card_rows) {
        const int lim = card_rows < buf_rows ? card_rows : buf_rows;
        return bell_jobs_fit(rows, used, lim, job_cap);
    }
    return rows <= buf_rows && bell_jobs_fit(rows, used, card_rows, job_cap);
}

// Metal step() doorbell admission policy (pure predicate, cross-backend testable).
// Unlike STRATA_METAL_BELL_FORCE=1, opt-in STRATA_METAL_STEP_BELL=1 lifts only the
// low-worker (< 12) non-deferred (!defer_requested) step() gate, while still requiring
// metal_bell_cache_ok() and either graph recording (will_record) or chunked direct
// doorbell (will_direct).
constexpr bool metal_bell_step_allowed(bool in_step, bool low_workers, bool defer_step_ok,
                                       bool step_bell_optin, bool bell_force,
                                       bool will_record, bool will_direct,
                                       bool defer_requested) {
    const bool step_bell_ok = !in_step || defer_step_ok || !low_workers ||
                              (step_bell_optin && !defer_requested) || bell_force;
    if (!step_bell_ok) return false;
    if (!bell_force && !will_record && !will_direct && (in_step || (defer_requested && low_workers))) {
        return false;
    }
    return true;
}

// A verify window shares its best rank for each expert. Unrelated sequences
// have independent deadlines even when two of them miss the same expert.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr bool defer_miss(const int32_t* experts, const int32_t* ranks, int count, int i, int from,
                          bool independent) {
    if (ranks[i] < from) return false;
    if (!independent)
        for (int j = 0; j < count; ++j)
            if (experts[j] == experts[i] && ranks[j] < from) return false;
    return true;
}

}  // namespace strata::poly
