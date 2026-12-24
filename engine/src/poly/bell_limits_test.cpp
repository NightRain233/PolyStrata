#include "bell_limits.hpp"

#include <climits>
#include <cstdio>

using strata::poly::bell_jobs_fit;
using strata::poly::defer_miss;
using strata::poly::metal_bell_jobs_fit;
using strata::poly::metal_bell_step_allowed;

// 13a: 4 picks/token, 32 device product rows, 128 mailbox entries.
// The 11-token prompt must still copy its router scores and input to the host.
static_assert(bell_jobs_fit(2, 4, 32, 128));
static_assert(bell_jobs_fit(7, 4, 32, 128));
static_assert(bell_jobs_fit(8, 4, 32, 128));
static_assert(!bell_jobs_fit(9, 4, 32, 128));
static_assert(!bell_jobs_fit(11, 4, 32, 128));
static_assert(bell_jobs_fit(11, 4, 44, 128));
static_assert(!bell_jobs_fit(11, 4, 64, 43));
static_assert(!bell_jobs_fit(17, 8, 256, 128));
static_assert(bell_jobs_fit(17, 8, 256, 256));

// Metal doorbell capacity after shrinking per-token scratch (buf_rows=31, card_rows=248, used=8, job_cap=128).
// Legacy mode (use_card_rows=false) keeps min(card_rows, buf_rows)=31: rows 1..3 fit, rows 4..16 do not.
// Opt-in mode (use_card_rows=true) checks rows <= buf_rows and rows*used <= card_rows/job_cap: rows 1..16 fit, 17 does not.
constexpr bool check_metal_bell_shrunk_scratch() {
    for (int r = 1; r <= 3; ++r) {
        if (!metal_bell_jobs_fit(r, 8, 248, 31, 128, false)) return false;
    }
    for (int r = 4; r <= 16; ++r) {
        if (metal_bell_jobs_fit(r, 8, 248, 31, 128, false)) return false;
    }
    for (int r = 1; r <= 16; ++r) {
        if (!metal_bell_jobs_fit(r, 8, 248, 31, 128, true)) return false;
    }
    if (metal_bell_jobs_fit(17, 8, 248, 31, 128, true)) return false;
    return true;
}
static_assert(check_metal_bell_shrunk_scratch());
static_assert(metal_bell_jobs_fit(15, 8, 248, 31, 128, true));
static_assert(metal_bell_jobs_fit(16, 8, 248, 31, 128, true));
static_assert(!metal_bell_jobs_fit(17, 8, 248, 31, 128, true));

// Token-row cap (buf_rows) respected when use_card_rows=true.
static_assert(metal_bell_jobs_fit(10, 8, 248, 10, 128, true));
static_assert(!metal_bell_jobs_fit(11, 8, 248, 10, 128, true));

// Routed expert slot cap (card_rows) respected when use_card_rows=true.
static_assert(metal_bell_jobs_fit(8, 8, 64, 31, 128, true));
static_assert(!metal_bell_jobs_fit(9, 8, 64, 31, 128, true));

// Zero, negative, and overflow inputs must always fail closed.
static_assert(!metal_bell_jobs_fit(0, 8, 248, 31, 128, false));
static_assert(!metal_bell_jobs_fit(0, 8, 248, 31, 128, true));
static_assert(!metal_bell_jobs_fit(-1, 8, 248, 31, 128, false));
static_assert(!metal_bell_jobs_fit(-1, 8, 248, 31, 128, true));
static_assert(!metal_bell_jobs_fit(1, 0, 248, 31, 128, false));
static_assert(!metal_bell_jobs_fit(1, 0, 248, 31, 128, true));
static_assert(!metal_bell_jobs_fit(1, -1, 248, 31, 128, true));
static_assert(!metal_bell_jobs_fit(1, 8, 0, 31, 128, false));
static_assert(!metal_bell_jobs_fit(1, 8, 0, 31, 128, true));
static_assert(!metal_bell_jobs_fit(1, 8, -1, 31, 128, true));
static_assert(!metal_bell_jobs_fit(1, 8, 248, 0, 128, false));
static_assert(!metal_bell_jobs_fit(1, 8, 248, 0, 128, true));
static_assert(!metal_bell_jobs_fit(1, 8, 248, -1, 128, true));
static_assert(!metal_bell_jobs_fit(1, 8, 248, 31, 0, false));
static_assert(!metal_bell_jobs_fit(1, 8, 248, 31, 0, true));
static_assert(!metal_bell_jobs_fit(1, 8, 248, 31, -1, true));
static_assert(!metal_bell_jobs_fit(INT_MAX, 8, 248, 31, 128, false));
static_assert(!metal_bell_jobs_fit(INT_MAX, 8, 248, 31, 128, true));
static_assert(!metal_bell_jobs_fit(INT_MAX, 2, INT_MAX, INT_MAX, INT_MAX, false));
static_assert(!metal_bell_jobs_fit(INT_MAX, 2, INT_MAX, INT_MAX, INT_MAX, true));
static_assert(!metal_bell_jobs_fit(INT_MAX, INT_MAX, INT_MAX, INT_MAX, INT_MAX, false));
static_assert(!metal_bell_jobs_fit(INT_MAX, INT_MAX, INT_MAX, INT_MAX, INT_MAX, true));
static_assert(!metal_bell_jobs_fit(8, INT_MAX, INT_MAX, 31, INT_MAX, true));
static_assert(!metal_bell_jobs_fit(INT_MIN, 8, 248, 31, 128, false));
static_assert(!metal_bell_jobs_fit(INT_MIN, 8, 248, 31, 128, true));

// Metal step() doorbell admission policy (STRATA_METAL_STEP_BELL opt-in vs default OFF vs force).
// Default OFF (step_bell_optin=false, bell_force=false):
//   low-worker non-deferred step() blocked even when will_record/will_direct is true.
static_assert(!metal_bell_step_allowed(true, true, false, false, false, true, false, false));
static_assert(!metal_bell_step_allowed(true, true, false, false, false, false, true, false));
static_assert(!metal_bell_step_allowed(true, true, false, false, false, true, true, true));
static_assert(!metal_bell_step_allowed(true, true, false, false, false, false, false, false));
//   low-worker deferred step() allowed when will_record or will_direct, blocked when both false.
static_assert(metal_bell_step_allowed(true, true, true, false, false, true, false, true));
static_assert(metal_bell_step_allowed(true, true, true, false, false, false, true, true));
static_assert(metal_bell_step_allowed(true, true, true, false, false, true, true, true));
static_assert(!metal_bell_step_allowed(true, true, true, false, false, false, false, true));
//   high-worker (low_workers=false) step() allowed when will_record or will_direct, blocked when both false.
static_assert(metal_bell_step_allowed(true, false, false, false, false, true, false, false));
static_assert(metal_bell_step_allowed(true, false, false, false, false, false, true, false));
static_assert(!metal_bell_step_allowed(true, false, false, false, false, false, false, false));
//   solo (in_step=false, defer_requested=false) allowed regardless of will_record/will_direct/low_workers.
static_assert(metal_bell_step_allowed(false, true, false, false, false, false, false, false));
static_assert(metal_bell_step_allowed(false, false, false, false, false, false, false, false));
static_assert(metal_bell_step_allowed(false, true, false, false, false, true, false, false));
//   solo deferred (in_step=false, defer_requested=true, low_workers=true) requires will_record or will_direct.
static_assert(!metal_bell_step_allowed(false, true, false, false, false, false, false, true));
static_assert(metal_bell_step_allowed(false, true, false, false, false, true, false, true));
static_assert(metal_bell_step_allowed(false, true, false, false, false, false, true, true));
static_assert(metal_bell_step_allowed(false, false, false, false, false, false, false, true));

// Opt-in ON (step_bell_optin=true, bell_force=false):
//   low-worker non-deferred step() allowed when will_record or will_direct, still blocked when both false.
static_assert(metal_bell_step_allowed(true, true, false, true, false, true, false, false));
static_assert(metal_bell_step_allowed(true, true, false, true, false, false, true, false));
static_assert(metal_bell_step_allowed(true, true, false, true, false, true, true, false));
static_assert(!metal_bell_step_allowed(true, true, false, true, false, false, false, false));
static_assert(!metal_bell_step_allowed(true, true, false, true, false, false, false, true));
//   low-worker deferred step() with defer_step_ok=false (e.g. tail_by_rows()) stays blocked even with opt-in ON.
static_assert(!metal_bell_step_allowed(true, true, false, true, false, true, false, true));
static_assert(!metal_bell_step_allowed(true, true, false, true, false, false, true, true));
static_assert(!metal_bell_step_allowed(true, true, false, true, false, true, true, true));
//   solo (in_step=false) stays identical to default OFF, including solo deferred low-worker guard.
static_assert(metal_bell_step_allowed(false, true, false, true, false, false, false, false));
static_assert(!metal_bell_step_allowed(false, true, false, true, false, false, false, true));
static_assert(metal_bell_step_allowed(false, true, false, true, false, true, false, true));
static_assert(metal_bell_step_allowed(false, true, false, true, false, false, true, true));

// Force ON (bell_force=true): overrides both step_bell_ok and !will_record && !will_direct.
static_assert(metal_bell_step_allowed(true, true, false, false, true, false, false, false));
static_assert(metal_bell_step_allowed(false, true, false, false, true, false, false, true));

// Exhaustive invariants: solo & deferred invariance under step_bell_optin, default-OFF equivalence, and force override.
constexpr bool check_metal_bell_step_invariants() {
    for (int mask = 0; mask < (1 << 7); ++mask) {
        const bool in_step = (mask & 1) != 0;
        const bool low_workers = (mask & 2) != 0;
        const bool defer_step_ok = (mask & 4) != 0;
        const bool bell_force = (mask & 8) != 0;
        const bool will_record = (mask & 16) != 0;
        const bool will_direct = (mask & 32) != 0;
        const bool defer_requested = (mask & 64) != 0;

        const bool off = metal_bell_step_allowed(in_step, low_workers, defer_step_ok, false, bell_force,
                                                 will_record, will_direct, defer_requested);
        const bool on = metal_bell_step_allowed(in_step, low_workers, defer_step_ok, true, bell_force,
                                                will_record, will_direct, defer_requested);

        // Default OFF must match the original Engine::bell_on() gate exactly.
        const bool legacy_step_ok = !in_step || defer_step_ok || !low_workers || bell_force;
        const bool legacy_blocked =
            !bell_force && !will_record && !will_direct && (in_step || (defer_requested && low_workers));
        if (off != (legacy_step_ok && !legacy_blocked)) return false;

        // Solo (in_step=false) must be identical regardless of step_bell_optin.
        if (!in_step && on != off) return false;

        // Deferred requests (--defer-rank >= 0) must be unaffected by step_bell_optin.
        if (defer_requested && on != off) return false;

        // Force ON always allows admission.
        if (bell_force && (!off || !on)) return false;
    }
    return true;
}
static_assert(check_metal_bell_step_invariants());

// The same cold expert is third in slot A and first in slot B.
constexpr int32_t experts[] = {4, 7, 4}, ranks[] = {2, 3, 0};
static_assert(defer_miss(experts, ranks, 3, 0, 2, true));
static_assert(!defer_miss(experts, ranks, 3, 2, 2, true));
static_assert(!defer_miss(experts, ranks, 3, 0, 2, false));
static_assert(defer_miss(experts, ranks, 3, 1, 2, false));
static_assert(!defer_miss(experts, ranks, 3, 1, 4, true));

int main() {
    std::puts("PASS bell capacity: 28/32 and 32/32 fit, 44/32 falls back despite a 128-job mailbox");
    std::puts("PASS metal bell card_rows: legacy bounds rows=1..3 on buf_rows=31, opt-in fits rows=1..16 and enforces buf_rows/card_rows/job_cap");
    std::puts("PASS metal bell step admission: default OFF matches legacy gate, opt-in lifts only low-worker non-deferred step() while preserving recording/direct, deferred, and solo guards");
    std::puts("PASS independent rank-2 miss stays deferred when another slot ranks it first");
}
