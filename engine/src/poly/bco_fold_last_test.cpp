// src/poly/bco_fold_last_test.cpp - host-only tests for BCO logits pool and multi-wave helpers (bco_fold_last.hpp).
#include "bco_fold_last.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using strata::poly::bco_multi_wave_admissible;
using strata::poly::bco_multi_wave_auto_info_max_rows;
using strata::poly::bco_multi_wave_effective_waves;
using strata::poly::bco_multi_wave_max_total_rows;
using strata::poly::BcoLogitsPool;
using strata::poly::BcoMultiWaveAdmission;
using strata::poly::BcoMultiWaveAutoInfoGate;
using strata::poly::BcoWaveSlice;
using strata::poly::metal_agg_bco_enabled;
using strata::poly::parse_bco_multi_wave_env;
using strata::poly::parse_metal_agg_bco_env;
using strata::poly::plan_bco_wave_slice;
using strata::poly::resolve_bco_multi_wave_env;
using strata::poly::resolve_metal_agg_bco_env;

namespace {

int failures = 0;

void check(bool ok, const char* what, int line) {
    if (ok) return;
    std::fprintf(stderr, "bco_fold_last_test:%d: FAILED: %s\n", line, what);
    ++failures;
}
#define CHECK(x) check((x), #x, __LINE__)

void test_logits_pool() {
    // Lazy 0-alloc initial state.
    BcoLogitsPool pool;
    CHECK(pool.max_cap == 0);
    CHECK(pool.free_list.empty());

    // Recycling with max_cap == 0 releases heap capacity without growing free_list.
    std::vector<float> tmp{1.0f, 2.0f};
    pool.recycle(tmp);
    CHECK(tmp.empty());
    CHECK(tmp.capacity() == 0);
    CHECK(pool.free_list.empty());

    // Configure cap = 2.
    pool.set_max_cap(2);
    CHECK(pool.max_cap == 2);
    CHECK(pool.free_list.empty());

    // Recycling empty / zero-capacity vector does not enqueue into free_list.
    std::vector<float> zero_cap;
    CHECK(zero_cap.capacity() == 0);
    pool.recycle(zero_cap);
    CHECK(pool.free_list.empty());

    // Bit-exact copy (including -0.0f and subnormal).
    const float src1[4] = {-0.0f, 3.25f, -12345.5f, 1.0e-40f};
    std::vector<float> a = pool.acquire_copy(src1, 4);
    CHECK(a.size() == 4);
    CHECK(std::memcmp(a.data(), src1, sizeof(src1)) == 0);

    const float* const ptr_a = a.data();
    const size_t cap_a = a.capacity();
    pool.recycle(a);
    CHECK(a.empty());
    CHECK(pool.free_list.size() == 1);

    // Next acquire_copy reuses the exact same heap buffer without reallocating.
    const float src2[4] = {42.0f, -7.5f, 0.0f, 99.125f};
    std::vector<float> b = pool.acquire_copy(src2, 4);
    CHECK(pool.free_list.empty());
    CHECK(b.size() == 4);
    CHECK(b.data() == ptr_a);
    CHECK(b.capacity() == cap_a);
    CHECK(std::memcmp(b.data(), src2, sizeof(src2)) == 0);

    // Respects max_cap == 2 when recycling 3 buffers.
    std::vector<float> c = pool.acquire_copy(src1, 4);
    std::vector<float> d = pool.acquire_copy(src2, 4);
    std::vector<std::vector<float>> batch;
    batch.push_back(std::move(b));
    batch.push_back(std::move(c));
    batch.push_back(std::move(d));
    pool.recycle_all(batch);
    CHECK(batch.empty());
    CHECK(pool.free_list.size() == 2);

    // When pool is full (free_list.size() == max_cap), recycle() releases heap capacity.
    std::vector<float> extra(16, 1.5f);
    CHECK(extra.capacity() >= 16);
    pool.recycle(extra);
    CHECK(extra.empty());
    CHECK(extra.capacity() == 0);
    CHECK(pool.free_list.size() == 2);

    // Shrinking max_cap trims free_list.
    pool.set_max_cap(1);
    CHECK(pool.free_list.size() == 1);

    // Zero-length and nullptr acquire_copy stay safe.
    std::vector<float> e = pool.acquire_copy(nullptr, 0);
    CHECK(e.empty());
    std::vector<float> z = pool.acquire_copy(nullptr, 3);
    CHECK(z.size() == 3 && z[0] == 0.0f && z[1] == 0.0f && z[2] == 0.0f);
}

void test_bco_multi_wave_env_and_budget() {
    // Compile-time constexpr checks.
    static_assert(!parse_bco_multi_wave_env(nullptr));
    static_assert(!parse_bco_multi_wave_env(""));
    static_assert(!parse_bco_multi_wave_env("0"));
    static_assert(parse_bco_multi_wave_env("1"));
    static_assert(!parse_metal_agg_bco_env(nullptr));
    static_assert(!parse_metal_agg_bco_env(""));
    static_assert(!parse_metal_agg_bco_env("0"));
    static_assert(parse_metal_agg_bco_env("1"));
    static_assert(parse_metal_agg_bco_env("TRUE"));
    static_assert(parse_metal_agg_bco_env("on"));
    static_assert(parse_metal_agg_bco_env("Yes"));
    static_assert(!parse_metal_agg_bco_env("off"));
    static_assert(!resolve_bco_multi_wave_env(nullptr, false));
    static_assert(resolve_bco_multi_wave_env(nullptr, true));
    static_assert(!resolve_bco_multi_wave_env("", false));
    static_assert(resolve_bco_multi_wave_env("", true));
    static_assert(!resolve_bco_multi_wave_env("0", true));
    static_assert(!resolve_bco_multi_wave_env("false", true));
    static_assert(!resolve_bco_multi_wave_env("off", true));
    static_assert(!resolve_bco_multi_wave_env("no", true));
    static_assert(resolve_bco_multi_wave_env("1", false));
    static_assert(resolve_bco_multi_wave_env("true", false));
    static_assert(resolve_bco_multi_wave_env("on", false));
    static_assert(resolve_bco_multi_wave_env("yes", false));
    static_assert(!resolve_metal_agg_bco_env(nullptr, false));
    static_assert(resolve_metal_agg_bco_env(nullptr, true));
    static_assert(!resolve_metal_agg_bco_env("", false));
    static_assert(resolve_metal_agg_bco_env("", true));
    static_assert(!resolve_metal_agg_bco_env("0", true));
    static_assert(!resolve_metal_agg_bco_env("false", true));
    static_assert(!resolve_metal_agg_bco_env("off", true));
    static_assert(!resolve_metal_agg_bco_env("no", true));
    static_assert(resolve_metal_agg_bco_env("1", false));
    static_assert(resolve_metal_agg_bco_env("true", false));
    static_assert(resolve_metal_agg_bco_env("on", false));
    static_assert(resolve_metal_agg_bco_env("yes", false));
    static_assert(bco_multi_wave_max_total_rows(40960) == 163840);
    static_assert(bco_multi_wave_max_total_rows(0) == 0);
    static_assert(bco_multi_wave_max_total_rows(INT64_MAX, 4) == INT64_MAX);
    static_assert(bco_multi_wave_effective_waves(40960) == 4);
    static_assert(bco_multi_wave_effective_waves(16384) == 8);
    static_assert(bco_multi_wave_effective_waves(8192) == 16);
    static_assert(bco_multi_wave_effective_waves(1024) == 16);
    static_assert(bco_multi_wave_effective_waves(0) == 0);
    static_assert(bco_multi_wave_effective_waves(-8192) == 0);
    static_assert(bco_multi_wave_effective_waves(8192, 0) == 0);
    static_assert(bco_multi_wave_effective_waves(8192, 4, 131072, 0) == 0);
    static_assert(bco_multi_wave_effective_waves(INT64_MAX) == 4);
    static_assert(bco_multi_wave_effective_waves(1, 4, INT64_MAX, 16) == 16);
    static_assert(bco_multi_wave_effective_waves(40960, 20, 131072, 16) == 16);
    static_assert(bco_multi_wave_effective_waves(8192, 4, 0, 16) == 4);
    static_assert(bco_multi_wave_max_total_rows(40960, bco_multi_wave_effective_waves(40960)) == 163840);
    static_assert(bco_multi_wave_max_total_rows(16384, bco_multi_wave_effective_waves(16384)) == 131072);
    static_assert(bco_multi_wave_max_total_rows(8192, bco_multi_wave_effective_waves(8192)) == 131072);

    // Strict ASCII case-insensitive bool parser (default OFF).
    CHECK(!parse_bco_multi_wave_env(nullptr));
    CHECK(!parse_bco_multi_wave_env(""));
    CHECK(!parse_bco_multi_wave_env("0"));
    CHECK(!parse_bco_multi_wave_env("false"));
    CHECK(!parse_bco_multi_wave_env("FALSE"));
    CHECK(!parse_bco_multi_wave_env("off"));
    CHECK(!parse_bco_multi_wave_env("no"));
    CHECK(!parse_bco_multi_wave_env("2"));
    CHECK(!parse_bco_multi_wave_env(" 1"));
    CHECK(!parse_bco_multi_wave_env("1 "));
    CHECK(!parse_bco_multi_wave_env("true "));
    CHECK(parse_bco_multi_wave_env("1"));
    CHECK(parse_bco_multi_wave_env("true"));
    CHECK(parse_bco_multi_wave_env("TRUE"));
    CHECK(parse_bco_multi_wave_env("True"));
    CHECK(parse_bco_multi_wave_env("on"));
    CHECK(parse_bco_multi_wave_env("ON"));
    CHECK(parse_bco_multi_wave_env("yes"));
    CHECK(parse_bco_multi_wave_env("Yes"));
    CHECK(parse_bco_multi_wave_env("YES"));

    // Strict ASCII case-insensitive bool parser for STRATA_POLY_METAL_AGG_BCO (default OFF).
    CHECK(!parse_metal_agg_bco_env(nullptr));
    CHECK(!parse_metal_agg_bco_env(""));
    CHECK(!parse_metal_agg_bco_env("0"));
    CHECK(!parse_metal_agg_bco_env("false"));
    CHECK(!parse_metal_agg_bco_env("FALSE"));
    CHECK(!parse_metal_agg_bco_env("off"));
    CHECK(!parse_metal_agg_bco_env("no"));
    CHECK(!parse_metal_agg_bco_env("2"));
    CHECK(!parse_metal_agg_bco_env(" 1"));
    CHECK(!parse_metal_agg_bco_env("1 "));
    CHECK(!parse_metal_agg_bco_env("true "));
    CHECK(parse_metal_agg_bco_env("1"));
    CHECK(parse_metal_agg_bco_env("true"));
    CHECK(parse_metal_agg_bco_env("TRUE"));
    CHECK(parse_metal_agg_bco_env("True"));
    CHECK(parse_metal_agg_bco_env("on"));
    CHECK(parse_metal_agg_bco_env("ON"));
    CHECK(parse_metal_agg_bco_env("yes"));
    CHECK(parse_metal_agg_bco_env("Yes"));
    CHECK(parse_metal_agg_bco_env("YES"));
#if !defined(STRATA_GPU_METAL)
    CHECK(!metal_agg_bco_enabled());
    CHECK(!metal_agg_bco_enabled(true));
#endif

    // Tri-state resolvers: nullptr/empty inherit tier_default; explicit falsy overrides true -> false;
    // explicit truthy overrides false -> true.
    CHECK(!resolve_bco_multi_wave_env(nullptr, false));
    CHECK(resolve_bco_multi_wave_env(nullptr, true));
    CHECK(!resolve_bco_multi_wave_env("", false));
    CHECK(resolve_bco_multi_wave_env("", true));
    CHECK(!resolve_metal_agg_bco_env(nullptr, false));
    CHECK(resolve_metal_agg_bco_env(nullptr, true));
    CHECK(!resolve_metal_agg_bco_env("", false));
    CHECK(resolve_metal_agg_bco_env("", true));
    for (const char* f : {"0", "false", "FALSE", "off", "OFF", "no", "NO", "2", " 1"}) {
        CHECK(!resolve_bco_multi_wave_env(f, true));
        CHECK(!resolve_bco_multi_wave_env(f, false));
        CHECK(!resolve_metal_agg_bco_env(f, true));
        CHECK(!resolve_metal_agg_bco_env(f, false));
    }
    for (const char* t : {"1", "true", "TRUE", "True", "on", "ON", "yes", "Yes", "YES"}) {
        CHECK(resolve_bco_multi_wave_env(t, false));
        CHECK(resolve_bco_multi_wave_env(t, true));
        CHECK(resolve_metal_agg_bco_env(t, false));
        CHECK(resolve_metal_agg_bco_env(t, true));
    }

    // Effective wave scaling + admission total-row budget + overflow safety.
    CHECK(bco_multi_wave_effective_waves(40960) == 4);
    CHECK(bco_multi_wave_effective_waves(32768) == 4);
    CHECK(bco_multi_wave_effective_waves(24576) == 6);
    CHECK(bco_multi_wave_effective_waves(16384) == 8);
    CHECK(bco_multi_wave_effective_waves(8192) == 16);
    CHECK(bco_multi_wave_effective_waves(4096) == 16);
    CHECK(bco_multi_wave_effective_waves(1024) == 16);
    CHECK(bco_multi_wave_effective_waves(0) == 0);
    CHECK(bco_multi_wave_effective_waves(-512) == 0);
    CHECK(bco_multi_wave_effective_waves(8192, 0) == 0);
    CHECK(bco_multi_wave_effective_waves(8192, -4) == 0);
    CHECK(bco_multi_wave_effective_waves(8192, 4, 131072, 0) == 0);
    CHECK(bco_multi_wave_effective_waves(8192, 4, 131072, -1) == 0);
    CHECK(bco_multi_wave_effective_waves(8192, 4, 0, 16) == 4);
    CHECK(bco_multi_wave_effective_waves(8192, 4, -1024, 16) == 4);
    CHECK(bco_multi_wave_effective_waves(40960, 20, 131072, 16) == 16);
    CHECK(bco_multi_wave_effective_waves(40960, 20, 0, 16) == 16);
    CHECK(bco_multi_wave_effective_waves(INT64_MAX, 4, INT64_MAX, 16) == 4);
    CHECK(bco_multi_wave_effective_waves(INT64_MAX - 1, 4, INT64_MAX, 16) == 4);
    CHECK(bco_multi_wave_effective_waves(1, 4, INT64_MAX, 16) == 16);
    CHECK(bco_multi_wave_max_total_rows(40960, bco_multi_wave_effective_waves(40960)) == 163840);
    CHECK(bco_multi_wave_max_total_rows(16384, bco_multi_wave_effective_waves(16384)) == 131072);
    CHECK(bco_multi_wave_max_total_rows(8192, bco_multi_wave_effective_waves(8192)) == 131072);
    CHECK(bco_multi_wave_max_total_rows(1024, bco_multi_wave_effective_waves(1024)) == 16384);
    CHECK(bco_multi_wave_max_total_rows(40960) == 163840);
    CHECK(bco_multi_wave_max_total_rows(40960, 2) == 81920);
    CHECK(bco_multi_wave_max_total_rows(8192, 4) == 32768);
    CHECK(bco_multi_wave_max_total_rows(0, 4) == 0);
    CHECK(bco_multi_wave_max_total_rows(-1024, 4) == 0);
    CHECK(bco_multi_wave_max_total_rows(40960, 0) == 0);
    CHECK(bco_multi_wave_max_total_rows(40960, -2) == 0);
    CHECK(bco_multi_wave_max_total_rows(INT64_MAX, 4) == INT64_MAX);
    CHECK(bco_multi_wave_max_total_rows(INT64_MAX / 2 + 1, 2) == INT64_MAX);
    CHECK(bco_multi_wave_max_total_rows(INT64_MAX / 4, 4) == (INT64_MAX / 4) * 4);

    // Unified multi-wave admission gate: constexpr + every single boolean blocker tested independently.
    constexpr BcoMultiWaveAdmission kDefaultOff{};
    static_assert(!bco_multi_wave_admissible(kDefaultOff));
    constexpr BcoMultiWaveAdmission kValid{
        /*env_enabled=*/true,
        /*bco_fold_active=*/false,
        /*is_split_stage=*/false,
        /*cold_prefix_split=*/false,
        /*basinkv_paged=*/false,
        /*has_pictures=*/false,
        /*prefill_only=*/false,
        /*ephemeral=*/false,
        /*no_preempt=*/false,
    };
    static_assert(bco_multi_wave_admissible(kValid));
    CHECK(bco_multi_wave_admissible(kValid));
    {
        auto p = kValid;
        p.env_enabled = false;
        CHECK(!bco_multi_wave_admissible(p));
    }
    {
        auto p = kValid;
        p.bco_fold_active = true;
        CHECK(!bco_multi_wave_admissible(p));
    }
    {
        auto p = kValid;
        p.is_split_stage = true;
        CHECK(!bco_multi_wave_admissible(p));
    }
    {
        auto p = kValid;
        p.cold_prefix_split = true;
        CHECK(!bco_multi_wave_admissible(p));
    }
    {
        auto p = kValid;
        p.basinkv_paged = true;
        CHECK(!bco_multi_wave_admissible(p));
    }
    {
        auto p = kValid;
        p.has_pictures = true;
        CHECK(!bco_multi_wave_admissible(p));
    }
    {
        auto p = kValid;
        p.prefill_only = true;
        CHECK(!bco_multi_wave_admissible(p));
    }
    {
        auto p = kValid;
        p.ephemeral = true;
        CHECK(!bco_multi_wave_admissible(p));
    }
    {
        auto p = kValid;
        p.no_preempt = true;
        CHECK(!bco_multi_wave_admissible(p));
    }

    // Coexistence with bco_cold_prefix_split on sm120-8g-wddm-32g:
    // attach_bco_followers sets cold_prefix_split = (bco_split_at > 0) so disjoint cold prompts
    // (bco_split_at == 0, is_split_stage == false) admit multi-wave while shared cold prompts
    // (bco_split_at > 0, Stage 2) keep multi-wave strictly OFF.
    {
        const int64_t disjoint_split_at = 0;
        auto p_disjoint = kValid;
        p_disjoint.is_split_stage = false;
        p_disjoint.cold_prefix_split = (disjoint_split_at > 0);
        CHECK(bco_multi_wave_admissible(p_disjoint));

        const int64_t shared_split_at = 32768;
        auto p_shared_stage2 = kValid;
        p_shared_stage2.is_split_stage = true;
        p_shared_stage2.cold_prefix_split = (shared_split_at > 0);
        CHECK(!bco_multi_wave_admissible(p_shared_stage2));

        auto p_shared_only_split_at = kValid;
        p_shared_only_split_at.is_split_stage = false;
        p_shared_only_split_at.cold_prefix_split = (shared_split_at > 0);
        CHECK(!bco_multi_wave_admissible(p_shared_only_split_at));
    }

    // CUDA + Metal `INFO` emission gate (`bco_multi_wave_auto=1 bco_max_rows=<N>`):
    // constexpr + runtime checks covering coexistence with bco_cold_prefix_split=true,
    // STRATA_CUDA_AUTOTUNE=0 / STRATA_METAL_AUTOTUNE=0 and STRATA_POLY_BCO_MULTI_WAVE=0 rollbacks,
    // and every blocker.
    {
        constexpr BcoMultiWaveAutoInfoGate kInfoOff{};
        static_assert(bco_multi_wave_auto_info_max_rows(kInfoOff) == 0);
        constexpr BcoMultiWaveAutoInfoGate kInfoWin8g{
            /*batch_slots=*/2,
            /*co_reads=*/true,
            /*basinkv_paged=*/false,
            /*tier_bco_multi_wave=*/true,
            /*bco_multi_wave_on=*/true,
            /*max_read=*/40960,
        };
        static_assert(bco_multi_wave_auto_info_max_rows(kInfoWin8g) == 163840);
        CHECK(bco_multi_wave_auto_info_max_rows(kInfoWin8g) == 163840);

        // Coexistence with bco_cold_prefix_split=true (both CUDA sm120-8g-wddm-32g and Metal
        // apple10-m5-16g / apple9-m4-16g + STRATA_POLY_BCO_COLD_PREFIX_SPLIT=1): gate intentionally
        // omits any cold-prefix-split blocker, and supports batch_slots=2/4 and Metal max_read tiers
        // (8192 / 16384 / 32768 -> 131072 rows each).
        for (size_t slots : {size_t{2}, size_t{4}}) {
            for (int64_t mr : {int64_t{8192}, int64_t{16384}, int64_t{32768}}) {
                BcoMultiWaveAutoInfoGate g{};
                g.batch_slots = slots;
                g.co_reads = true;
                g.basinkv_paged = false;
                g.tier_bco_multi_wave = true;
                g.bco_multi_wave_on = resolve_bco_multi_wave_env(nullptr, /*tier_default=*/true);
                g.max_read = mr;
                CHECK(bco_multi_wave_auto_info_max_rows(g) == 131072);
            }
        }
        {
            auto g = kInfoWin8g;
            g.batch_slots = 4;
            CHECK(bco_multi_wave_auto_info_max_rows(g) == 163840);
        }
        // Rollback under STRATA_CUDA_AUTOTUNE=0 / STRATA_METAL_AUTOTUNE=0
        // (tier_bco_multi_wave == false, even with explicit STRATA_POLY_BCO_MULTI_WAVE=1).
        for (int64_t mr : {int64_t{8192}, int64_t{16384}, int64_t{32768}, int64_t{40960}}) {
            auto g = kInfoWin8g;
            g.max_read = mr;
            g.tier_bco_multi_wave = false;
            g.bco_multi_wave_on = resolve_bco_multi_wave_env("1", /*tier_default=*/false);
            CHECK(bco_multi_wave_auto_info_max_rows(g) == 0);
        }
        // Rollback under STRATA_POLY_BCO_MULTI_WAVE=0 (tier_bco_multi_wave == true, env overrides OFF).
        for (int64_t mr : {int64_t{8192}, int64_t{16384}, int64_t{32768}, int64_t{40960}}) {
            auto g = kInfoWin8g;
            g.max_read = mr;
            g.bco_multi_wave_on = resolve_bco_multi_wave_env("0", /*tier_default=*/true);
            CHECK(bco_multi_wave_auto_info_max_rows(g) == 0);
        }
        // Independent blockers: slots <= 1, !co_reads, basinkv_paged, max_read <= 0.
        {
            auto g = kInfoWin8g;
            g.batch_slots = 0;
            CHECK(bco_multi_wave_auto_info_max_rows(g) == 0);
            g.batch_slots = 1;
            CHECK(bco_multi_wave_auto_info_max_rows(g) == 0);
        }
        {
            auto g = kInfoWin8g;
            g.co_reads = false;
            CHECK(bco_multi_wave_auto_info_max_rows(g) == 0);
        }
        {
            auto g = kInfoWin8g;
            g.basinkv_paged = true;
            CHECK(bco_multi_wave_auto_info_max_rows(g) == 0);
        }
        {
            auto g = kInfoWin8g;
            g.max_read = 0;
            CHECK(bco_multi_wave_auto_info_max_rows(g) == 0);
            g.max_read = -40960;
            CHECK(bco_multi_wave_auto_info_max_rows(g) == 0);
        }
    }
}

void test_plan_bco_wave_slice() {
    auto check_invariants = [](const BcoWaveSlice& s, int64_t lead_rem, const std::vector<int64_t>& co_rems,
                               int64_t max_read, int64_t lead_cap) {
        CHECK(s.co_n.size() == co_rems.size());
        const int64_t eff_lead = (lead_rem > 0 && lead_cap > 0) ? std::min(lead_rem, lead_cap) : 0;
        CHECK(s.lead_n >= 0 && s.lead_n <= eff_lead);
        int64_t total = s.lead_n;
        bool any_co_rem = false;
        for (size_t j = 0; j < co_rems.size(); ++j) {
            const int64_t r = std::max<int64_t>(0, co_rems[j]);
            if (r > 0) any_co_rem = true;
            CHECK(s.co_n[j] >= 0 && s.co_n[j] <= r);
            CHECK(s.co_n[j] <= max_read - total);
            total += s.co_n[j];
        }
        CHECK(total <= std::max<int64_t>(0, max_read));
        if (max_read >= 1 && eff_lead > 0) CHECK(s.lead_n >= 1);
        if (max_read >= 1 && eff_lead == 0 && any_co_rem) CHECK(total >= 1);
    };

    // 1. Single-wave fit (e.g. 2x8K <= 40,960): identical to single-wave BCO.
    {
        const std::vector<int64_t> co = {8192};
        const BcoWaveSlice s = plan_bco_wave_slice(8192, co, 40960, 8192, 17408);
        check_invariants(s, 8192, co, 40960, 8192);
        CHECK(s.lead_n == 8192 && s.co_n[0] == 8192);
    }

    // 2. 2x32K (33,956 + 34,055) @ max_read=40,960, win_align=17,408: exact aligned 2-wave plan!
    {
        int64_t lrem = 33956;
        std::vector<int64_t> crems = {34055};
        const BcoWaveSlice w1 = plan_bco_wave_slice(lrem, crems, 40960, lrem, 17408);
        check_invariants(w1, lrem, crems, 40960, lrem);
        CHECK(w1.lead_n == 17408 && w1.co_n[0] == 17408);
        lrem -= w1.lead_n;
        crems[0] -= w1.co_n[0];
        CHECK(lrem == 16548 && crems[0] == 16647);

        const BcoWaveSlice w2 = plan_bco_wave_slice(lrem, crems, 40960, lrem, 17408);
        check_invariants(w2, lrem, crems, 40960, lrem);
        CHECK(w2.lead_n == 16548 && w2.co_n[0] == 16647);
        lrem -= w2.lead_n;
        crems[0] -= w2.co_n[0];
        CHECK(lrem == 0 && crems[0] == 0);
    }

    // 3. Asymmetric 8K + 32K (8192 + 32768 == 40960 -> 1 wave; 9000 + 34000 -> 2 clean waves).
    {
        const std::vector<int64_t> co = {32768};
        const BcoWaveSlice s = plan_bco_wave_slice(8192, co, 40960, 8192, 17408);
        check_invariants(s, 8192, co, 40960, 8192);
        CHECK(s.lead_n == 8192 && s.co_n[0] == 32768);
    }
    {
        int64_t lrem = 9000;
        std::vector<int64_t> crems = {34000};
        const BcoWaveSlice w1 = plan_bco_wave_slice(lrem, crems, 40960, lrem, 17408);
        check_invariants(w1, lrem, crems, 40960, lrem);
        CHECK(w1.lead_n == 9000 && w1.co_n[0] == 17408);
        lrem -= w1.lead_n;
        crems[0] -= w1.co_n[0];
        // Drain remaining follower cleanly with lead_rem == 0.
        const BcoWaveSlice w2 = plan_bco_wave_slice(lrem, crems, 40960, 0, 17408);
        check_invariants(w2, lrem, crems, 40960, 0);
        CHECK(w2.lead_n == 0 && w2.co_n[0] == 16592);
    }
    // Asymmetric 4K + 34K + 34K finishes in 2 aligned waves via top-up to win_align=17408.
    {
        int64_t lrem = 4096;
        std::vector<int64_t> crems = {34000, 34000};
        const BcoWaveSlice w1 = plan_bco_wave_slice(lrem, crems, 40960, lrem, 17408);
        check_invariants(w1, lrem, crems, 40960, lrem);
        CHECK(w1.lead_n == 4096 && w1.co_n[0] == 17408 && w1.co_n[1] == 17408);
        lrem -= w1.lead_n;
        crems[0] -= w1.co_n[0];
        crems[1] -= w1.co_n[1];
        const BcoWaveSlice w2 = plan_bco_wave_slice(lrem, crems, 40960, 0, 17408);
        check_invariants(w2, lrem, crems, 40960, 0);
        CHECK(w2.lead_n == 0 && w2.co_n[0] == 16592 && w2.co_n[1] == 16592);
    }

    // 4. 4x32K (33,956 + 34,055 + 33,800 + 34,100) @ max_read=40,960 -> exact 4 waves!
    {
        int64_t lrem = 33956;
        std::vector<int64_t> crems = {34055, 33800, 34100};
        int waves = 0;
        while (lrem > 0 || crems[0] > 0 || crems[1] > 0 || crems[2] > 0) {
            const BcoWaveSlice s = plan_bco_wave_slice(lrem, crems, 40960, lrem, 17408);
            check_invariants(s, lrem, crems, 40960, lrem);
            if (waves < 3) {
                CHECK(s.lead_n == 10240 && s.co_n[0] == 10240 && s.co_n[1] == 10240 && s.co_n[2] == 10240);
            }
            lrem -= s.lead_n;
            for (size_t j = 0; j < crems.size(); ++j) crems[j] -= s.co_n[j];
            ++waves;
            CHECK(waves <= 8);
        }
        CHECK(waves == 4 && lrem == 0 && crems[0] == 0 && crems[1] == 0 && crems[2] == 0);
    }

    // 5. lead_rem == 0 multi-wave drain (e.g. r.resume == n with 2x32K followers).
    {
        std::vector<int64_t> crems = {34055, 34055};
        const BcoWaveSlice w1 = plan_bco_wave_slice(0, crems, 40960, 0, 17408);
        check_invariants(w1, 0, crems, 40960, 0);
        CHECK(w1.lead_n == 0 && w1.co_n[0] == 17408 && w1.co_n[1] == 17408);
        crems[0] -= w1.co_n[0];
        crems[1] -= w1.co_n[1];
        const BcoWaveSlice w2 = plan_bco_wave_slice(0, crems, 40960, 0, 17408);
        check_invariants(w2, 0, crems, 40960, 0);
        CHECK(w2.lead_n == 0 && w2.co_n[0] == 16647 && w2.co_n[1] == 16647);
    }

    // 6. lead_cap clamping & active-decode ITL wave_budget == min(max_read, most) bounding:
    //    even when lead_cap + co_rem <= engine.max_read() (e.g. 4096 + 34055 <= 40960), passing
    //    wave_budget = min(max_read, most) keeps lead_n + sum(co_n) <= most on both lead+co and drain waves.
    {
        const std::vector<int64_t> crems = {34055, 34055};
        const BcoWaveSlice s = plan_bco_wave_slice(33956, crems, 40960, /*lead_cap=*/1024, 17408);
        check_invariants(s, 33956, crems, 40960, 1024);
        CHECK(s.lead_n <= 1024 && s.lead_n >= 1);
        CHECK(s.lead_n + s.co_n[0] + s.co_n[1] <= 40960);
    }
    for (int64_t most : {int64_t{4096}, int64_t{512}}) {
        const int64_t wave_budget = std::max<int64_t>(1, std::min<int64_t>(40960, most));
        const std::vector<int64_t> crems = {34055};
        // Note: most + 34055 <= 40960 would have triggered single-wave fit if engine.max_read() were passed!
        const BcoWaveSlice s = plan_bco_wave_slice(most, crems, wave_budget, most, 17408);
        check_invariants(s, most, crems, wave_budget, most);
        CHECK(s.lead_n >= 1 && s.co_n[0] >= 1);
        CHECK(s.lead_n + s.co_n[0] <= most);

        // Drain wave under the same active-decode budget.
        const BcoWaveSlice d = plan_bco_wave_slice(0, crems, wave_budget, 0, 17408);
        check_invariants(d, 0, crems, wave_budget, 0);
        CHECK(d.lead_n == 0 && d.co_n[0] >= 1 && d.co_n[0] <= most);
    }

    // 7. Degenerate / boundary cases: tiny max_read < active, zero max_read, zero rems, INT64_MAX rems.
    {
        const std::vector<int64_t> crems = {10, 10, 10, 10};
        const BcoWaveSlice s = plan_bco_wave_slice(10, crems, /*max_read=*/3, 10, 17408);
        check_invariants(s, 10, crems, 3, 10);
        CHECK(s.lead_n == 1 && s.co_n[0] == 1 && s.co_n[1] == 1 && s.co_n[2] == 0 && s.co_n[3] == 0);
    }
    {
        const std::vector<int64_t> crems = {100, 200};
        const BcoWaveSlice s = plan_bco_wave_slice(100, crems, /*max_read=*/0, 100, 17408);
        CHECK(s.lead_n == 0 && s.co_n.size() == 2 && s.co_n[0] == 0 && s.co_n[1] == 0);
    }
    {
        const std::vector<int64_t> crems = {0, -5};
        const BcoWaveSlice s = plan_bco_wave_slice(0, crems, 40960, 0, 17408);
        CHECK(s.lead_n == 0 && s.co_n[0] == 0 && s.co_n[1] == 0);
    }
    {
        const std::vector<int64_t> crems = {INT64_MAX, INT64_MAX};
        const BcoWaveSlice s = plan_bco_wave_slice(INT64_MAX, crems, 40960, INT64_MAX, 17408);
        check_invariants(s, INT64_MAX, crems, 40960, INT64_MAX);
        CHECK(s.lead_n == 13312 && s.co_n[0] == 13312 && s.co_n[1] == 13312);
    }

    // 8. End-to-end multi-wave loop simulation verifying exact token order, zero double-feed,
    //    checkpoint mark containment (at < m), and strict co_done==false on mid-wave cancel/BYIELD.
    auto run_mw_sim = [&](int64_t lead_len, const std::vector<int64_t>& co_lens, int cancel_after_wave) {
        std::vector<int32_t> lead_ids((size_t) lead_len);
        for (int64_t i = 0; i < lead_len; ++i) lead_ids[(size_t) i] = (int32_t) (100000 + i);
        std::vector<std::vector<int32_t>> co_ids(co_lens.size());
        struct CoState {
            size_t idx;
            const int32_t* tok;
            int64_t n;
            int64_t start_pos;
        };
        std::vector<CoState> co_read;
        for (size_t j = 0; j < co_lens.size(); ++j) {
            co_ids[j].resize((size_t) co_lens[j]);
            for (int64_t k = 0; k < co_lens[j]; ++k) co_ids[j][(size_t) k] = (int32_t) ((j + 2) * 100000 + k);
            co_read.push_back({j, co_ids[j].data(), co_lens[j] - 1, 0});
        }
        std::vector<int32_t> lead_fed;
        std::vector<std::vector<int32_t>> co_fed(co_lens.size());
        bool co_done = false;
        bool cancelled = false;
        int wave_count = 0;
        constexpr int64_t kMaxRead = 40960;
        constexpr int64_t kWinAlign = 17408;

        for (int64_t i = 0; i < lead_len;) {
            const bool last = (i == lead_len - 1);
            if (!last) {
                int64_t m = std::min<int64_t>(lead_len - 1 - i, kMaxRead);
                BcoWaveSlice sl{};
                if (!co_read.empty()) {
                    std::vector<int64_t> rems(co_read.size());
                    for (size_t j = 0; j < co_read.size(); ++j) rems[j] = co_read[j].n;
                    sl = plan_bco_wave_slice(m, rems, kMaxRead, m, kWinAlign);
                    m = sl.lead_n;
                    // Verify checkpoint mark strictly inside (0, m) when m > 1.
                    if (m > 1) {
                        const int64_t mark_at = m / 2;
                        CHECK(mark_at > 0 && mark_at < m);
                    }
                }
                ++wave_count;
                for (int64_t k = 0; k < m; ++k) lead_fed.push_back(lead_ids[(size_t) (i + k)]);
                if (!co_read.empty()) {
                    for (size_t j = 0; j < co_read.size(); ++j) {
                        const int64_t take = sl.co_n[j];
                        CHECK((int64_t) co_fed[co_read[j].idx].size() == co_read[j].start_pos);
                        for (int64_t k = 0; k < take; ++k) co_fed[co_read[j].idx].push_back(co_read[j].tok[k]);
                        co_read[j].tok += take;
                        co_read[j].start_pos += take;
                        co_read[j].n -= take;
                    }
                    co_read.erase(std::remove_if(co_read.begin(), co_read.end(),
                                                 [](const CoState& c) { return c.n <= 0; }),
                                  co_read.end());
                    if (co_read.empty()) co_done = true;
                }
                i += m;
                if (cancel_after_wave > 0 && wave_count == cancel_after_wave) {
                    cancelled = true;
                    break;
                }
            } else {
                while (!co_read.empty()) {
                    std::vector<int64_t> rems(co_read.size());
                    for (size_t j = 0; j < co_read.size(); ++j) rems[j] = co_read[j].n;
                    const BcoWaveSlice sl = plan_bco_wave_slice(0, rems, kMaxRead, 0, kWinAlign);
                    for (size_t j = 0; j < co_read.size(); ++j) {
                        const int64_t take = sl.co_n[j];
                        for (int64_t k = 0; k < take; ++k) co_fed[co_read[j].idx].push_back(co_read[j].tok[k]);
                        co_read[j].tok += take;
                        co_read[j].start_pos += take;
                        co_read[j].n -= take;
                    }
                    co_read.erase(std::remove_if(co_read.begin(), co_read.end(),
                                                 [](const CoState& c) { return c.n <= 0; }),
                                  co_read.end());
                }
                co_done = true;
                lead_fed.push_back(lead_ids[(size_t) i]);
                ++i;
            }
        }
        if (!cancelled) {
            CHECK(co_done);
            CHECK(lead_fed == lead_ids);
            for (size_t j = 0; j < co_lens.size(); ++j) {
                CHECK((int64_t) co_fed[j].size() == co_lens[j] - 1);
                CHECK(std::equal(co_fed[j].begin(), co_fed[j].end(), co_ids[j].begin()));
            }
        } else {
            CHECK(!co_done);  // mid-wave cancel MUST leave co_done == false -> release_unused_bco()
        }
    };
    run_mw_sim(33957, {34056}, /*cancel_after_wave=*/0);
    run_mw_sim(33957, {34056}, /*cancel_after_wave=*/1);
    run_mw_sim(9001, {34001}, /*cancel_after_wave=*/0);
    run_mw_sim(33957, {34056, 33801, 34101}, /*cancel_after_wave=*/0);
    run_mw_sim(33957, {34056, 33801, 34101}, /*cancel_after_wave=*/2);

    // 9. Metal small max_read (8,192, win_align=1,024) 8-9 wave simulation for conc_2x32k:
    //    verifies admission budget coverage, exact token order, zero double-feed, co_done==true
    //    on completion, and co_done==false on mid-wave cancel.
    auto run_metal_mw_sim = [&](int64_t lead_len, const std::vector<int64_t>& co_lens,
                                int cancel_after_wave, int expected_waves) {
        constexpr int64_t kMaxRead = 8192;
        constexpr int64_t kWinAlign = 1024;
        const int eff_waves = bco_multi_wave_effective_waves(kMaxRead);
        const int64_t budget = bco_multi_wave_max_total_rows(kMaxRead, eff_waves);
        CHECK(eff_waves == 16 && budget == 131072);
        int64_t total_prefill = lead_len - 1;
        for (int64_t cl : co_lens) total_prefill += cl - 1;
        CHECK(total_prefill <= budget);

        std::vector<int32_t> lead_ids((size_t) lead_len);
        for (int64_t i = 0; i < lead_len; ++i) lead_ids[(size_t) i] = (int32_t) (200000 + i);
        std::vector<std::vector<int32_t>> co_ids(co_lens.size());
        struct CoState {
            size_t idx;
            const int32_t* tok;
            int64_t n;
            int64_t start_pos;
        };
        std::vector<CoState> co_read;
        for (size_t j = 0; j < co_lens.size(); ++j) {
            co_ids[j].resize((size_t) co_lens[j]);
            for (int64_t k = 0; k < co_lens[j]; ++k) co_ids[j][(size_t) k] = (int32_t) ((j + 4) * 200000 + k);
            co_read.push_back({j, co_ids[j].data(), co_lens[j] - 1, 0});
        }
        std::vector<int32_t> lead_fed;
        std::vector<std::vector<int32_t>> co_fed(co_lens.size());
        bool co_done = false;
        bool cancelled = false;
        int wave_count = 0;

        for (int64_t i = 0; i < lead_len;) {
            const bool last = (i == lead_len - 1);
            if (!last) {
                int64_t m = std::min<int64_t>(lead_len - 1 - i, kMaxRead);
                BcoWaveSlice sl{};
                if (!co_read.empty()) {
                    std::vector<int64_t> rems(co_read.size());
                    for (size_t j = 0; j < co_read.size(); ++j) rems[j] = co_read[j].n;
                    sl = plan_bco_wave_slice(m, rems, kMaxRead, m, kWinAlign);
                    check_invariants(sl, m, rems, kMaxRead, m);
                    m = sl.lead_n;
                }
                ++wave_count;
                for (int64_t k = 0; k < m; ++k) lead_fed.push_back(lead_ids[(size_t) (i + k)]);
                if (!co_read.empty()) {
                    for (size_t j = 0; j < co_read.size(); ++j) {
                        const int64_t take = sl.co_n[j];
                        CHECK((int64_t) co_fed[co_read[j].idx].size() == co_read[j].start_pos);
                        for (int64_t k = 0; k < take; ++k) co_fed[co_read[j].idx].push_back(co_read[j].tok[k]);
                        co_read[j].tok += take;
                        co_read[j].start_pos += take;
                        co_read[j].n -= take;
                    }
                    co_read.erase(std::remove_if(co_read.begin(), co_read.end(),
                                                 [](const CoState& c) { return c.n <= 0; }),
                                  co_read.end());
                    if (co_read.empty()) co_done = true;
                }
                i += m;
                if (cancel_after_wave > 0 && wave_count == cancel_after_wave) {
                    cancelled = true;
                    break;
                }
            } else {
                while (!co_read.empty()) {
                    std::vector<int64_t> rems(co_read.size());
                    for (size_t j = 0; j < co_read.size(); ++j) rems[j] = co_read[j].n;
                    const BcoWaveSlice sl = plan_bco_wave_slice(0, rems, kMaxRead, 0, kWinAlign);
                    check_invariants(sl, 0, rems, kMaxRead, 0);
                    ++wave_count;
                    for (size_t j = 0; j < co_read.size(); ++j) {
                        const int64_t take = sl.co_n[j];
                        for (int64_t k = 0; k < take; ++k) co_fed[co_read[j].idx].push_back(co_read[j].tok[k]);
                        co_read[j].tok += take;
                        co_read[j].start_pos += take;
                        co_read[j].n -= take;
                    }
                    co_read.erase(std::remove_if(co_read.begin(), co_read.end(),
                                                 [](const CoState& c) { return c.n <= 0; }),
                                  co_read.end());
                }
                co_done = true;
                lead_fed.push_back(lead_ids[(size_t) i]);
                ++i;
            }
        }
        if (!cancelled) {
            CHECK(co_done);
            CHECK(wave_count == expected_waves);
            CHECK(lead_fed == lead_ids);
            for (size_t j = 0; j < co_lens.size(); ++j) {
                CHECK((int64_t) co_fed[j].size() == co_lens[j] - 1);
                CHECK(std::equal(co_fed[j].begin(), co_fed[j].end(), co_ids[j].begin()));
            }
        } else {
            CHECK(!co_done);
        }
    };
    run_metal_mw_sim(32770, {32749}, /*cancel_after_wave=*/0, /*expected_waves=*/8);
    run_metal_mw_sim(32770, {32749}, /*cancel_after_wave=*/4, /*expected_waves=*/0);
    run_metal_mw_sim(33957, {34056}, /*cancel_after_wave=*/0, /*expected_waves=*/9);
    run_metal_mw_sim(33957, {34056}, /*cancel_after_wave=*/5, /*expected_waves=*/0);
}

}  // namespace

int main() {
    test_logits_pool();
    test_bco_multi_wave_env_and_budget();
    test_plan_bco_wave_slice();
    if (failures != 0) {
        std::fprintf(stderr, "bco_fold_last_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("bco_fold_last_test: PASS\n");
    return 0;
}
