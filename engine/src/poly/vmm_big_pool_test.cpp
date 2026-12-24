// src/poly/vmm_big_pool_test.cpp - host-only unit tests for the opt-in two-tier CUDA VMM handle pool policy.
#include "vmm_big_pool.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using namespace strata::poly;

constexpr size_t kMiB = size_t(1) << 20;
constexpr size_t kSmallPg = 2 * kMiB;
constexpr size_t kBigPg = 16 * kMiB;

int failed = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            ++failed;                                                                    \
        }                                                                                \
    } while (0)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

struct ScopedEnv {
    std::string name;
    bool had_old = false;
    std::string old_val;

    explicit ScopedEnv(const char* k) : name(k) {
        if (const char* v = std::getenv(k)) {
            had_old = true;
            old_val = v;
        }
    }
    ~ScopedEnv() {
        if (had_old) {
            set_env_var(name.c_str(), old_val.c_str());
        } else {
            set_env_var(name.c_str(), nullptr);
        }
    }
};

void test_env_and_size_bytes() {
    // Strict Default-OFF: only exact "1" enables.
    CHECK(!parse_vmm_big_pool_enabled(nullptr));
    CHECK(!parse_vmm_big_pool_enabled(""));
    CHECK(!parse_vmm_big_pool_enabled("0"));
    CHECK(!parse_vmm_big_pool_enabled("2"));
    CHECK(!parse_vmm_big_pool_enabled("10"));
    CHECK(!parse_vmm_big_pool_enabled("1a"));
    CHECK(!parse_vmm_big_pool_enabled("true"));
    CHECK(parse_vmm_big_pool_enabled("1"));

    // Disabled always returns 0.
    CHECK(parse_vmm_big_pool_size_bytes(false, nullptr, kSmallPg) == 0);
    CHECK(parse_vmm_big_pool_size_bytes(false, "16", kSmallPg) == 0);
    CHECK(parse_vmm_big_pool_size_bytes(false, "32", kSmallPg) == 0);

    // Defaults when enabled.
    CHECK(parse_vmm_big_pool_size_bytes(true, nullptr, kSmallPg) == 16 * kMiB);
    CHECK(parse_vmm_big_pool_size_bytes(true, "", kSmallPg) == 16 * kMiB);

    // Valid power-of-2 values in [8, 64] MiB.
    CHECK(parse_vmm_big_pool_size_bytes(true, "8", kSmallPg) == 8 * kMiB);
    CHECK(parse_vmm_big_pool_size_bytes(true, "16", kSmallPg) == 16 * kMiB);
    CHECK(parse_vmm_big_pool_size_bytes(true, "32", kSmallPg) == 32 * kMiB);
    CHECK(parse_vmm_big_pool_size_bytes(true, "64", kSmallPg) == 64 * kMiB);

    // Clamping below 8 MiB and above 64 MiB.
    CHECK(parse_vmm_big_pool_size_bytes(true, "1", kSmallPg) == 8 * kMiB);
    CHECK(parse_vmm_big_pool_size_bytes(true, "4", kSmallPg) == 8 * kMiB);
    CHECK(parse_vmm_big_pool_size_bytes(true, "7", kSmallPg) == 8 * kMiB);
    CHECK(parse_vmm_big_pool_size_bytes(true, "128", kSmallPg) == 64 * kMiB);
    CHECK(parse_vmm_big_pool_size_bytes(true, "1024", kSmallPg) == 64 * kMiB);
    CHECK(parse_vmm_big_pool_size_bytes(true, "999999999999999999999999", kSmallPg) == 64 * kMiB);

    // Non-power-of-2 positive values snap down to power-of-2 in [8, 64] MiB.
    CHECK(parse_vmm_big_pool_size_bytes(true, "12", kSmallPg) == 8 * kMiB);
    CHECK(parse_vmm_big_pool_size_bytes(true, "24", kSmallPg) == 16 * kMiB);
    CHECK(parse_vmm_big_pool_size_bytes(true, "48", kSmallPg) == 32 * kMiB);

    // Invalid strings fall back to default 16 MiB.
    CHECK(parse_vmm_big_pool_size_bytes(true, "0", kSmallPg) == 16 * kMiB);
    CHECK(parse_vmm_big_pool_size_bytes(true, "-16", kSmallPg) == 16 * kMiB);
    CHECK(parse_vmm_big_pool_size_bytes(true, "abc", kSmallPg) == 16 * kMiB);
    CHECK(parse_vmm_big_pool_size_bytes(true, "16m", kSmallPg) == 16 * kMiB);
    CHECK(parse_vmm_big_pool_size_bytes(true, " 32", kSmallPg) == 16 * kMiB);

    // Must be strictly greater than small_pg and an exact multiple of small_pg.
    CHECK(parse_vmm_big_pool_size_bytes(true, "16", 0) == 0);
    CHECK(parse_vmm_big_pool_size_bytes(true, "16", 16 * kMiB) == 0);
    CHECK(parse_vmm_big_pool_size_bytes(true, "32", 16 * kMiB) == 32 * kMiB);
    CHECK(parse_vmm_big_pool_size_bytes(true, "64", 64 * kMiB) == 0);
    CHECK(parse_vmm_big_pool_size_bytes(true, "16", 3 * kMiB) == 0);

    // Live process env checks (restored via RAII).
    ScopedEnv g_en("STRATA_POLY_VMM_BIG_POOL");
    ScopedEnv g_mib("STRATA_POLY_VMM_BIG_MIB");
    set_env_var("STRATA_POLY_VMM_BIG_POOL", nullptr);
    set_env_var("STRATA_POLY_VMM_BIG_MIB", nullptr);
    CHECK(!vmm_big_pool_enabled());
    CHECK(vmm_big_pool_size_bytes(kSmallPg) == 0);

    set_env_var("STRATA_POLY_VMM_BIG_POOL", "0");
    set_env_var("STRATA_POLY_VMM_BIG_MIB", "32");
    CHECK(!vmm_big_pool_enabled());
    CHECK(vmm_big_pool_size_bytes(kSmallPg) == 0);

    set_env_var("STRATA_POLY_VMM_BIG_POOL", "1");
    set_env_var("STRATA_POLY_VMM_BIG_MIB", nullptr);
    CHECK(vmm_big_pool_enabled());
    CHECK(vmm_big_pool_size_bytes(kSmallPg) == 16 * kMiB);

    set_env_var("STRATA_POLY_VMM_BIG_MIB", "32");
    CHECK(vmm_big_pool_size_bytes(kSmallPg) == 32 * kMiB);
}

void test_plan_vmm_pool_claim() {
    // 4.5 GiB (4608 MiB) with 512 MiB small reserve -> exact 256 x 2 MiB + 256 x 16 MiB, zero byte loss.
    {
        const VmmClaimSplit p = plan_vmm_pool_claim(4608 * kMiB, 0, 512 * kMiB, kSmallPg, kBigPg);
        CHECK(p.n_small == 256);
        CHECK(p.n_big == 256);
        CHECK(p.n_small * kSmallPg + p.n_big * kBigPg == 4608 * kMiB);
    }

    // Stepped 256 MiB claiming (as in vpool_claim_to_budget) reaches the exact same split.
    {
        size_t total_small = 0;
        size_t total_big = 0;
        for (int step = 0; step < 18; ++step) {
            const VmmClaimSplit s =
                plan_vmm_pool_claim(256 * kMiB, total_small * kSmallPg, 512 * kMiB, kSmallPg, kBigPg);
            total_small += s.n_small;
            total_big += s.n_big;
        }
        CHECK(total_small == 256);
        CHECK(total_big == 256);
        CHECK(total_small * kSmallPg + total_big * kBigPg == 4608 * kMiB);
    }

    // Small claim (< reserve) -> 100% small handles.
    {
        const VmmClaimSplit p = plan_vmm_pool_claim(200 * kMiB, 0, 512 * kMiB, kSmallPg, kBigPg);
        CHECK(p.n_small == 100);
        CHECK(p.n_big == 0);
        CHECK(p.n_small * kSmallPg == 200 * kMiB);
    }

    // Non-multiple-of-16 MiB tail -> filled with 2 MiB handles, zero rounding loss.
    {
        const VmmClaimSplit p = plan_vmm_pool_claim(600 * kMiB, 512 * kMiB, 512 * kMiB, kSmallPg, kBigPg);
        CHECK(p.n_big == 37);
        CHECK(p.n_small == 4);
        CHECK(p.n_small * kSmallPg + p.n_big * kBigPg == 600 * kMiB);
    }

    // Unaligned input rounds down strictly to small_pg granularity.
    {
        const VmmClaimSplit p = plan_vmm_pool_claim(601 * kMiB, 512 * kMiB, 512 * kMiB, kSmallPg, kBigPg);
        CHECK(p.n_big == 37);
        CHECK(p.n_small == 4);
        CHECK(p.n_small * kSmallPg + p.n_big * kBigPg == (601 * kMiB / kSmallPg) * kSmallPg);
    }

    // Disabled big tier -> 100% small handles.
    {
        const VmmClaimSplit p = plan_vmm_pool_claim(100 * kMiB, 0, 512 * kMiB, kSmallPg, 0);
        CHECK(p.n_small == 50);
        CHECK(p.n_big == 0);
    }

    // Sub-page / zero claim -> {0, 0}.
    {
        const VmmClaimSplit p0 = plan_vmm_pool_claim(0, 0, 512 * kMiB, kSmallPg, kBigPg);
        const VmmClaimSplit p1 = plan_vmm_pool_claim(kMiB, 0, 512 * kMiB, kSmallPg, kBigPg);
        CHECK(p0.n_small == 0 && p0.n_big == 0);
        CHECK(p1.n_small == 0 && p1.n_big == 0);
    }
}

void test_plan_vmm_map_pieces() {
    // Bulk 930 MiB map -> 58 x 16 MiB + 1 x 2 MiB (59 pieces vs 465).
    {
        const VmmMapPlan p = plan_vmm_map_pieces(930 * kMiB, /*allow_big=*/true, 256, 256, kSmallPg, kBigPg);
        CHECK(p.ok);
        CHECK(p.n_big == 58);
        CHECK(p.n_small == 1);
        CHECK(p.n_big_to_split == 0);
        CHECK(p.n_big * kBigPg + p.n_small * kSmallPg == 930 * kMiB);
    }

    // Small KV 6 MiB map -> 3 x 2 MiB, 0 big handles used or split.
    {
        const VmmMapPlan p = plan_vmm_map_pieces(6 * kMiB, /*allow_big=*/false, 256, 256, kSmallPg, kBigPg);
        CHECK(p.ok);
        CHECK(p.n_big == 0);
        CHECK(p.n_small == 3);
        CHECK(p.n_big_to_split == 0);
    }

    // Small KV 6 MiB map when small pool is empty -> splits 1 big handle transparently.
    {
        const VmmMapPlan p = plan_vmm_map_pieces(6 * kMiB, /*allow_big=*/false, 0, 10, kSmallPg, kBigPg);
        CHECK(p.ok);
        CHECK(p.n_big == 0);
        CHECK(p.n_small == 3);
        CHECK(p.n_big_to_split == 1);
    }

    // Small KV 20 MiB map when only 1 small handle exists -> splits 2 big handles (1 + 16 >= 10).
    {
        const VmmMapPlan p = plan_vmm_map_pieces(20 * kMiB, /*allow_big=*/false, 1, 10, kSmallPg, kBigPg);
        CHECK(p.ok);
        CHECK(p.n_big == 0);
        CHECK(p.n_small == 10);
        CHECK(p.n_big_to_split == 2);
    }

    // Bulk 18 MiB map when small pool is empty and 2 big handles exist -> uses 1 big + splits 1 big for 2 MiB tail.
    {
        const VmmMapPlan p = plan_vmm_map_pieces(18 * kMiB, /*allow_big=*/true, 0, 2, kSmallPg, kBigPg);
        CHECK(p.ok);
        CHECK(p.n_big == 1);
        CHECK(p.n_small == 1);
        CHECK(p.n_big_to_split == 1);
    }

    // Insufficient total bytes -> ok == false.
    {
        const VmmMapPlan p1 = plan_vmm_map_pieces(34 * kMiB, /*allow_big=*/true, 0, 2, kSmallPg, kBigPg);
        CHECK(!p1.ok);
        const VmmMapPlan p2 = plan_vmm_map_pieces(930 * kMiB, /*allow_big=*/true, 100, 40, kSmallPg, kBigPg);
        CHECK(!p2.ok);
        const VmmMapPlan p3 = plan_vmm_map_pieces(6 * kMiB, /*allow_big=*/false, 2, 0, kSmallPg, kBigPg);
        CHECK(!p3.ok);
    }

    // Zero bytes succeeds trivially.
    {
        const VmmMapPlan p = plan_vmm_map_pieces(0, /*allow_big=*/true, 0, 0, kSmallPg, kBigPg);
        CHECK(p.ok && p.n_big == 0 && p.n_small == 0 && p.n_big_to_split == 0);
    }

    // Exhaustive fungibility invariant check across tier combinations.
    constexpr size_t kRatio = kBigPg / kSmallPg;
    for (size_t avail_s = 0; avail_s <= 16; ++avail_s) {
        for (size_t avail_b = 0; avail_b <= 8; ++avail_b) {
            const size_t total_u = avail_s + avail_b * kRatio;
            for (size_t need_u = 0; need_u <= 40; ++need_u) {
                for (int ab = 0; ab < 2; ++ab) {
                    const bool allow_big = (ab != 0);
                    const VmmMapPlan p =
                        plan_vmm_map_pieces(need_u * kSmallPg, allow_big, avail_s, avail_b, kSmallPg, kBigPg);
                    CHECK(p.ok == (total_u >= need_u));
                    if (p.ok) {
                        CHECK(p.n_big * kRatio + p.n_small == need_u);
                        CHECK(allow_big || p.n_big == 0);
                        CHECK(p.n_big + p.n_big_to_split <= avail_b);
                        CHECK(avail_s + p.n_big_to_split * kRatio >= p.n_small);
                        if (p.n_big_to_split > 0) {
                            CHECK(avail_s + (p.n_big_to_split - 1) * kRatio < p.n_small);
                        }
                    }
                }
            }
        }
    }
}

void test_plan_vmm_pool_release() {
    // Exact big-first release.
    {
        const VmmReleasePlan p = plan_vmm_pool_release(48 * kMiB, 20, 10, kSmallPg, kBigPg);
        CHECK(p.n_big == 3);
        CHECK(p.n_small == 0);
        CHECK(p.n_big * kBigPg + p.n_small * kSmallPg == 48 * kMiB);
    }

    // Big-first + tail small release.
    {
        const VmmReleasePlan p = plan_vmm_pool_release(50 * kMiB, 20, 10, kSmallPg, kBigPg);
        CHECK(p.n_big == 3);
        CHECK(p.n_small == 1);
        CHECK(p.n_big * kBigPg + p.n_small * kSmallPg == 50 * kMiB);
    }

    // Unaligned tail rounds up to cover target.
    {
        const VmmReleasePlan p = plan_vmm_pool_release(49 * kMiB, 20, 10, kSmallPg, kBigPg);
        CHECK(p.n_big == 3);
        CHECK(p.n_small == 1);
        CHECK(p.n_big * kBigPg + p.n_small * kSmallPg >= 49 * kMiB);
    }

    // Final big fallback when small pool is empty.
    {
        const VmmReleasePlan p = plan_vmm_pool_release(50 * kMiB, 0, 10, kSmallPg, kBigPg);
        CHECK(p.n_big == 4);
        CHECK(p.n_small == 0);
        CHECK(p.n_big * kBigPg >= 50 * kMiB);
    }

    // Final big fallback when small pool is exhausted mid-tail.
    {
        const VmmReleasePlan p = plan_vmm_pool_release(26 * kMiB, 2, 5, kSmallPg, kBigPg);
        CHECK(p.n_big == 2);
        CHECK(p.n_small == 2);
        CHECK(p.n_big * kBigPg + p.n_small * kSmallPg >= 26 * kMiB);
    }

    // Target larger than entire pool drains everything cleanly.
    {
        const VmmReleasePlan p = plan_vmm_pool_release(1000 * kMiB, 5, 3, kSmallPg, kBigPg);
        CHECK(p.n_big == 3);
        CHECK(p.n_small == 5);
    }

    // Disabled big tier releases only small handles.
    {
        const VmmReleasePlan p = plan_vmm_pool_release(10 * kMiB, 10, 5, kSmallPg, 0);
        CHECK(p.n_big == 0);
        CHECK(p.n_small == 5);
    }

    // Zero target releases nothing.
    {
        const VmmReleasePlan p = plan_vmm_pool_release(0, 10, 10, kSmallPg, kBigPg);
        CHECK(p.n_big == 0 && p.n_small == 0 && p.n_big_to_split == 0 && p.n_small_after_split == 0);
    }
}

void test_capped_vmm_pool_release_and_fail_fast() {
    // Exact reviewer scenario: ensure_vram_for_kv() needs more = 18 MiB, pool has 2 x 16 MiB (0 small),
    // rel_target = 6 MiB, spare = 14 MiB -> splits 1 big handle, releases 6 MiB, leaves 26 MiB >= 18 MiB.
    for (size_t cap : {6 * kMiB, 14 * kMiB}) {
        size_t avail_s = 0;
        size_t avail_b = 2;
        const VmmReleasePlan p = plan_vmm_pool_release(6 * kMiB, avail_s, avail_b, kSmallPg, kBigPg, cap);
        CHECK(p.n_big == 0);
        CHECK(p.n_small == 0);
        CHECK(p.n_big_to_split == 1);
        CHECK(p.n_small_after_split == 3);

        // Execute split + release and verify vpool_bytes() never drops below more (18 MiB).
        avail_b -= p.n_big + p.n_big_to_split;
        avail_s += p.n_big_to_split * (kBigPg / kSmallPg);
        avail_s -= p.n_small + p.n_small_after_split;
        const size_t released = p.n_big * kBigPg + (p.n_small + p.n_small_after_split) * kSmallPg;
        const size_t remain = avail_b * kBigPg + avail_s * kSmallPg;
        CHECK(released == 6 * kMiB);
        CHECK(released <= cap);
        CHECK(avail_b == 1 && avail_s == 5);
        CHECK(remain == 26 * kMiB);
        CHECK(remain >= 18 * kMiB);
    }

    // Exact spare boundary: more = 18 MiB, pool = 32 MiB (2 big), target = 14 MiB, max = 14 MiB
    // -> splits 1 big handle, releases 7 x 2 MiB = 14 MiB, leaves exact 18 MiB == more.
    {
        const VmmReleasePlan p = plan_vmm_pool_release(14 * kMiB, 0, 2, kSmallPg, kBigPg, 14 * kMiB);
        CHECK(p.n_big == 0 && p.n_small == 0);
        CHECK(p.n_big_to_split == 1 && p.n_small_after_split == 7);
        CHECK(32 * kMiB - 14 * kMiB == 18 * kMiB);
    }

    // When rounded split would release all ratio handles and max_bytes allows 1 whole big handle,
    // release the whole big handle directly with 0 splits.
    {
        const VmmReleasePlan p = plan_vmm_pool_release(15 * kMiB, 0, 2, kSmallPg, kBigPg, 16 * kMiB);
        CHECK(p.n_big == 1 && p.n_small == 0 && p.n_big_to_split == 0 && p.n_small_after_split == 0);
    }

    // Unaligned target (5 MiB) with larger spare cap (14 MiB) rounds up to 6 MiB without overshooting 14 MiB.
    {
        const VmmReleasePlan p = plan_vmm_pool_release(5 * kMiB, 0, 2, kSmallPg, kBigPg, 14 * kMiB);
        CHECK(p.n_big == 0 && p.n_small == 0 && p.n_big_to_split == 1 && p.n_small_after_split == 3);
    }

    // Sub-page cap (< 2 MiB) releases 0 bytes (never overshoots max_bytes).
    {
        const VmmReleasePlan p = plan_vmm_pool_release(1 * kMiB, 10, 2, kSmallPg, kBigPg, 1 * kMiB);
        CHECK(p.n_big == 0 && p.n_small == 0 && p.n_big_to_split == 0 && p.n_small_after_split == 0);
    }

    // Combined whole-big + existing small + capped split (26 MiB = 16 + 4 + 6 MiB).
    {
        const VmmReleasePlan p = plan_vmm_pool_release(26 * kMiB, 2, 5, kSmallPg, kBigPg, 26 * kMiB);
        CHECK(p.n_big == 1 && p.n_small == 2 && p.n_big_to_split == 1 && p.n_small_after_split == 3);
        CHECK(p.n_big * kBigPg + (p.n_small + p.n_small_after_split) * kSmallPg == 26 * kMiB);
    }

    // Single-tier capped release never overshoots max_bytes.
    {
        const VmmReleasePlan p = plan_vmm_pool_release(5 * kMiB, 10, 0, kSmallPg, 0, 5 * kMiB);
        CHECK(p.n_big == 0 && p.n_small == 2 && p.n_big_to_split == 0 && p.n_small_after_split == 0);
    }

    // Exhaustive no-overshoot invariant sweep for capped plan_vmm_pool_release.
    constexpr size_t kRatio = kBigPg / kSmallPg;
    for (size_t avail_s = 0; avail_s <= 10; ++avail_s) {
        for (size_t avail_b = 0; avail_b <= 4; ++avail_b) {
            const size_t total_b = avail_s * kSmallPg + avail_b * kBigPg;
            for (size_t target_m = 0; target_m <= 40; target_m += 3) {
                for (size_t cap_m = 0; cap_m <= 40; cap_m += 5) {
                    const size_t target = target_m * kMiB;
                    const size_t cap = cap_m * kMiB;
                    const VmmReleasePlan p =
                        plan_vmm_pool_release(target, avail_s, avail_b, kSmallPg, kBigPg, cap);
                    const size_t rel = p.n_big * kBigPg + (p.n_small + p.n_small_after_split) * kSmallPg;
                    CHECK(rel <= cap);
                    CHECK(rel <= total_b);
                    CHECK(p.n_big + p.n_big_to_split <= avail_b);
                    CHECK(p.n_small <= avail_s);
                    CHECK(p.n_big_to_split <= 1);
                    if (p.n_big_to_split == 0) {
                        CHECK(p.n_small_after_split == 0);
                    } else {
                        CHECK(p.n_small_after_split > 0 && p.n_small_after_split < kRatio);
                    }
                    // Remaining bytes after capped release stay >= total_b - cap whenever total_b >= cap.
                    if (total_b >= cap) {
                        CHECK(total_b - rel >= total_b - cap);
                    }
                }
            }
        }
    }

    // Fail-fast capacity pre-check: doomed non-bulk (KV) and bulk non-arena maps fail before
    // splitting a single big handle.
    {
        size_t avail_s = 0;
        size_t avail_b = 4;  // 64 MiB total
        size_t splits = 0;
        auto try_non_arena_map = [&](size_t need_bytes, bool allow_big) -> bool {
            const VmmMapPlan plan =
                plan_vmm_map_pieces(need_bytes, allow_big, avail_s, avail_b, kSmallPg, kBigPg);
            if (!plan.ok) return false;
            splits += plan.n_big_to_split;
            avail_b -= plan.n_big + plan.n_big_to_split;
            avail_s += plan.n_big_to_split * kRatio;
            avail_s -= plan.n_small;
            return true;
        };

        // Doomed KV map (66 MiB > 64 MiB) and doomed stage/prompt map (80 MiB > 64 MiB) fail fast
        // with 0 big handles shattered.
        CHECK(!try_non_arena_map(66 * kMiB, /*allow_big=*/false));
        CHECK(splits == 0 && avail_b == 4 && avail_s == 0);
        CHECK(!try_non_arena_map(80 * kMiB, /*allow_big=*/true));
        CHECK(splits == 0 && avail_b == 4 && avail_s == 0);

        // Subsequent valid KV map (6 MiB <= 64 MiB) succeeds cleanly by splitting 1 big handle.
        CHECK(try_non_arena_map(6 * kMiB, /*allow_big=*/false));
        CHECK(splits == 1 && avail_b == 3 && avail_s == 5);
    }
}

void test_small_reserve_and_arena_bottom_small_top_big() {
    // Tight 64 MiB small-region reserve cap.
    CHECK(compute_vmm_small_reserve_bytes(0) == 64 * kMiB);
    CHECK(compute_vmm_small_reserve_bytes(32 * kMiB) == 32 * kMiB);
    CHECK(compute_vmm_small_reserve_bytes(64 * kMiB) == 64 * kMiB);
    CHECK(compute_vmm_small_reserve_bytes(2048 * kMiB) == 64 * kMiB);

    // Helper simulating vmm_map(arena_) piece sequence and LIFO vmm_unmap() tail pop.
    auto sim_arena_map = [](size_t need_bytes, size_t& avail_small, size_t& avail_big,
                            std::vector<size_t>& pieces) -> size_t {
        const size_t start_mapped = [&]() {
            size_t s = 0;
            for (size_t sz : pieces) s += sz;
            return s;
        }();
        const size_t target = start_mapped + need_bytes;
        const size_t small_head =
            plan_vmm_arena_small_head_bytes(need_bytes, avail_small, avail_big, kSmallPg, kBigPg);
        const size_t small_head_end = start_mapped + small_head;
        size_t mapped = start_mapped;
        while (mapped < target) {
            const bool want_small = (mapped < small_head_end);
            const size_t rem = target - mapped;
            if (!want_small && rem >= kBigPg && avail_big > 0) {
                --avail_big;
                pieces.push_back(kBigPg);
                mapped += kBigPg;
            } else {
                const size_t n = std::min(want_small ? (small_head_end - mapped) : rem, kSmallPg);
                if (avail_small > 0) {
                    --avail_small;
                } else if (avail_big > 0) {
                    --avail_big;
                    avail_small += (kBigPg / kSmallPg) - 1;
                } else {
                    break;
                }
                pieces.push_back(n);
                mapped += n;
            }
        }
        return mapped;
    };

    auto sim_shrink_tail = [](std::vector<size_t>& pieces, size_t shrink_bytes, size_t& avail_small,
                              size_t& avail_big, size_t& popped_big, size_t& popped_small) {
        popped_big = 0;
        popped_small = 0;
        size_t freed = 0;
        while (!pieces.empty() && freed < shrink_bytes) {
            const size_t sz = pieces.back();
            pieces.pop_back();
            freed += sz;
            if (sz == kBigPg) {
                ++avail_big;
                ++popped_big;
            } else {
                ++avail_small;
                ++popped_small;
            }
        }
    };

    // Case 1: 4.5 GiB pool with tight 64 MiB small reserve -> 32 x 2 MiB + 284 x 16 MiB.
    // Full 4.5 GiB arena maps 32 x 2 MiB at bottom and 284 x 16 MiB at top; shrinking 500 MiB
    // pops 32 x 16 MiB (0 small handles unmapped) straight into vpool_big_.
    {
        const size_t reserve = compute_vmm_small_reserve_bytes(1024 * kMiB);
        CHECK(reserve == 64 * kMiB);
        const VmmClaimSplit claim = plan_vmm_pool_claim(4608 * kMiB, 0, reserve, kSmallPg, kBigPg);
        CHECK(claim.n_small == 32);
        CHECK(claim.n_big == 284);

        size_t avail_s = claim.n_small;
        size_t avail_b = claim.n_big;
        std::vector<size_t> pieces;
        const size_t mapped = sim_arena_map(4608 * kMiB, avail_s, avail_b, pieces);
        CHECK(mapped == 4608 * kMiB);
        CHECK(pieces.size() == 316);
        for (size_t i = 0; i < 32; ++i) CHECK(pieces[i] == kSmallPg);
        for (size_t i = 32; i < 316; ++i) CHECK(pieces[i] == kBigPg);

        size_t pb = 0, ps = 0;
        sim_shrink_tail(pieces, 500 * kMiB, avail_s, avail_b, pb, ps);
        CHECK(pb == 32);
        CHECK(ps == 0);
        CHECK(avail_b == 32);
        CHECK(avail_s == 0);
    }

    // Case 2: Large small-pool backlog (256 x 2 MiB + 256 x 16 MiB = 4608 MiB):
    // Even with 512 MiB of small handles, all 256 small handles go to the bottom of arena_
    // and all 256 big handles sit at the top LIFO tail; shrinking 930 MiB pops 59 x 16 MiB, 0 small.
    {
        size_t avail_s = 256;
        size_t avail_b = 256;
        std::vector<size_t> pieces;
        const size_t mapped = sim_arena_map(4608 * kMiB, avail_s, avail_b, pieces);
        CHECK(mapped == 4608 * kMiB);
        for (size_t i = 0; i < 256; ++i) CHECK(pieces[i] == kSmallPg);
        for (size_t i = 256; i < 512; ++i) CHECK(pieces[i] == kBigPg);

        size_t pb = 0, ps = 0;
        sim_shrink_tail(pieces, 930 * kMiB, avail_s, avail_b, pb, ps);
        CHECK(pb == 59);
        CHECK(ps == 0);
        CHECK(avail_b == 59);
    }

    // Case 3: Non-multiple-of-16 MiB arena when bytes <= avail_big * big_pg (e.g. 4314 MiB
    // leaving 134 MiB for stage_slack): 5 x 2 MiB go to bottom, 269 x 16 MiB sit at top.
    {
        size_t avail_s = 32;
        size_t avail_b = 274;
        CHECK(plan_vmm_arena_small_head_bytes(4314 * kMiB, avail_s, avail_b, kSmallPg, kBigPg) == 10 * kMiB);
        std::vector<size_t> pieces;
        const size_t mapped = sim_arena_map(4314 * kMiB, avail_s, avail_b, pieces);
        CHECK(mapped == 4314 * kMiB);
        CHECK(pieces.size() == 274);
        for (size_t i = 0; i < 5; ++i) CHECK(pieces[i] == kSmallPg);
        for (size_t i = 5; i < 274; ++i) CHECK(pieces[i] == kBigPg);
        CHECK(avail_s == 27);
        CHECK(avail_b == 5);

        size_t pb = 0, ps = 0;
        sim_shrink_tail(pieces, 500 * kMiB, avail_s, avail_b, pb, ps);
        CHECK(pb == 32);
        CHECK(ps == 0);
    }

    // Case 4: Exact multiple of 16 MiB covered by avail_big -> 0 small head, small pool untouched.
    {
        CHECK(plan_vmm_arena_small_head_bytes(4400 * kMiB, 32, 275, kSmallPg, kBigPg) == 0);
    }

    // Case 5: Non-multiple-of-16 MiB arena with avail_small == 0 and 1 spare big handle ->
    // splits 1 big handle for bottom 6 MiB head, leaving 274 x 16 MiB on top.
    {
        size_t avail_s = 0;
        size_t avail_b = 275;
        CHECK(plan_vmm_arena_small_head_bytes(4390 * kMiB, avail_s, avail_b, kSmallPg, kBigPg) == 6 * kMiB);
        std::vector<size_t> pieces;
        const size_t mapped = sim_arena_map(4390 * kMiB, avail_s, avail_b, pieces);
        CHECK(mapped == 4390 * kMiB);
        CHECK(pieces.size() == 277);
        for (size_t i = 0; i < 3; ++i) CHECK(pieces[i] == kSmallPg);
        for (size_t i = 3; i < 277; ++i) CHECK(pieces[i] == kBigPg);
        CHECK(avail_s == 5);
        CHECK(avail_b == 0);
    }

    // Case 6: Partial pool exhaustion on arena_ (need 4450 MiB, pool has 4448 MiB = 32 small + 274 big):
    // Maps all 32 small at bottom and all 274 big on top before running out cleanly at 4448 MiB.
    {
        size_t avail_s = 32;
        size_t avail_b = 274;
        CHECK(plan_vmm_arena_small_head_bytes(4450 * kMiB, avail_s, avail_b, kSmallPg, kBigPg) == 64 * kMiB);
        std::vector<size_t> pieces;
        const size_t mapped = sim_arena_map(4450 * kMiB, avail_s, avail_b, pieces);
        CHECK(mapped == 4448 * kMiB);
        CHECK(avail_s == 0 && avail_b == 0);
        for (size_t i = 0; i < 32; ++i) CHECK(pieces[i] == kSmallPg);
        for (size_t i = 32; i < 306; ++i) CHECK(pieces[i] == kBigPg);
    }

    // Case 7: Grow after shrink (m.mapped > 0) also places any small remainder below big handles
    // so the subsequent shrink_cache() again pops 100% big handles.
    {
        size_t avail_s = 27;
        size_t avail_b = 58;
        std::vector<size_t> pieces(200, kBigPg);
        const size_t mapped = sim_arena_map(930 * kMiB, avail_s, avail_b, pieces);
        CHECK(mapped == 200 * kBigPg + 930 * kMiB);
        CHECK(pieces[200] == kSmallPg);
        for (size_t i = 201; i < pieces.size(); ++i) CHECK(pieces[i] == kBigPg);

        size_t pb = 0, ps = 0;
        sim_shrink_tail(pieces, 500 * kMiB, avail_s, avail_b, pb, ps);
        CHECK(pb == 32);
        CHECK(ps == 0);
    }

    // Disabled / invalid granularity -> 0.
    CHECK(plan_vmm_arena_small_head_bytes(0, 32, 100, kSmallPg, kBigPg) == 0);
    CHECK(plan_vmm_arena_small_head_bytes(100 * kMiB, 32, 100, kSmallPg, 0) == 0);
    CHECK(plan_vmm_arena_small_head_bytes(100 * kMiB, 32, 100, 0, kBigPg) == 0);
}

}  // namespace

int main() {
    test_env_and_size_bytes();
    test_plan_vmm_pool_claim();
    test_plan_vmm_map_pieces();
    test_plan_vmm_pool_release();
    test_capped_vmm_pool_release_and_fail_fast();
    test_small_reserve_and_arena_bottom_small_top_big();
    if (failed > 0) {
        std::fprintf(stderr, "vmm_big_pool_test: %d checks failed\n", failed);
        return 1;
    }
    std::printf("vmm_big_pool_test: ALL PASSED\n");
    return 0;
}
