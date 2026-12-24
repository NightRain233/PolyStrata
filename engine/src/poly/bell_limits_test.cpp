#include "bell_limits.hpp"

#include <climits>
#include <cstdio>

using strata::poly::bell_jobs_fit;
using strata::poly::defer_miss;
using strata::poly::metal_bell_jobs_fit;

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
    std::puts("PASS independent rank-2 miss stays deferred when another slot ranks it first");
}
