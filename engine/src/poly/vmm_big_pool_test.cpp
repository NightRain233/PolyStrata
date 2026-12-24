// src/poly/vmm_big_pool_test.cpp - host-only unit tests for the opt-in two-tier CUDA VMM handle pool policy.
#include "vmm_big_pool.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>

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
        CHECK(p.n_big == 0 && p.n_small == 0);
    }
}

}  // namespace

int main() {
    test_env_and_size_bytes();
    test_plan_vmm_pool_claim();
    test_plan_vmm_map_pieces();
    test_plan_vmm_pool_release();
    if (failed > 0) {
        std::fprintf(stderr, "vmm_big_pool_test: %d checks failed\n", failed);
        return 1;
    }
    std::printf("vmm_big_pool_test: ALL PASSED\n");
    return 0;
}
