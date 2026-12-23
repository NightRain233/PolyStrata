#include "wddm_hysteresis.hpp"

#include <cstdio>
#include <limits>
#include <vector>

using namespace strata::poly;

namespace {

int failed = 0;
#define CHECK(x)                                                                             \
    do {                                                                                     \
        if (!(x)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                \
            ++failed;                                                                        \
        }                                                                                    \
    } while (0)

constexpr uint64_t MiB = uint64_t(1) << 20;
constexpr size_t kMiB = size_t(1) << 20;

void test_post_shrink_cooldown_and_stepped_grow() {
    WddmCacheHysteresis h;

    // Before any shrink, steady step cap (512 MiB) applies and smaller requests pass through unchanged.
    CHECK(!h.has_shrunk());
    CHECK(h.shrink_seq() == 0);
    CHECK(!h.in_shrink_cooldown(0));
    CHECK(h.filter_grow_bytes(0, 0) == 0);
    CHECK(h.filter_grow_bytes(100, 128 * kMiB) == 128 * kMiB);
    CHECK(h.filter_grow_bytes(100, 1024 * kMiB) == 512 * kMiB);

    // Record a shrink at t = 10,000 ms -> 4 s cooldown blocks GrowCache completely.
    h.note_shrink(10000);
    CHECK(h.has_shrunk());
    CHECK(h.shrink_seq() == 1);
    CHECK(h.consecutive_grows() == 0);
    CHECK(h.in_shrink_cooldown(10000));
    CHECK(h.filter_grow_bytes(10000, 1024 * kMiB) == 0);
    CHECK(h.filter_grow_bytes(13999, 1024 * kMiB) == 0);

    // Right at t = 14,000 ms (4,000 ms elapsed), cooldown ends and first grow is capped at 256 MiB.
    CHECK(!h.in_shrink_cooldown(14000));
    CHECK(h.filter_grow_bytes(14000, 1024 * kMiB) == 256 * kMiB);
    CHECK(h.filter_grow_bytes(14000, 128 * kMiB) == 128 * kMiB);

    // Zero-byte grow does not advance ramp counter.
    h.note_grow(14000, 0);
    CHECK(h.consecutive_grows() == 0);
    CHECK(h.filter_grow_bytes(14100, 1024 * kMiB) == 256 * kMiB);

    // Grow #1 succeeds -> still capped at 256 MiB for grow #2.
    h.note_grow(14100, 256 * kMiB);
    CHECK(h.consecutive_grows() == 1);
    CHECK(h.filter_grow_bytes(14500, 1024 * kMiB) == 256 * kMiB);

    // Grow #2 succeeds -> climbs to 512 MiB steady step cap for grow #3+.
    h.note_grow(14500, 256 * kMiB);
    CHECK(h.consecutive_grows() == 2);
    CHECK(h.filter_grow_bytes(15000, 1024 * kMiB) == 512 * kMiB);
    h.note_grow(15000, 512 * kMiB);
    CHECK(h.consecutive_grows() == 2);
    CHECK(h.filter_grow_bytes(15500, 1024 * kMiB) == 512 * kMiB);

    // M3: Another shrink (even at the exact same cliff value) increments monotonic shrink_seq().
    const uint64_t seq_before = h.shrink_seq();
    h.note_shrink(20000);
    CHECK(h.shrink_seq() == seq_before + 1);
    CHECK(h.consecutive_grows() == 0);
    CHECK(h.filter_grow_bytes(23999, 1024 * kMiB) == 0);
    CHECK(h.filter_grow_bytes(24000, 1024 * kMiB) == 256 * kMiB);

    // Reset restores clean cooldown/ramp state while keeping shrink_seq() strictly monotonic.
    const uint64_t seq_before_reset = h.shrink_seq();
    h.reset();
    CHECK(!h.has_shrunk());
    CHECK(h.shrink_seq() == seq_before_reset);
    CHECK(h.filter_grow_bytes(24000, 1024 * kMiB) == 512 * kMiB);
    h.note_shrink(25000);
    CHECK(h.shrink_seq() == seq_before_reset + 1);
}

void test_vpool_stepped_grow_no_deadlock_b1() {
    // B1 regression: --vram-pool with large slack (2 * cur_kv_step = 600 MiB > 512 MiB steady step cap).
    // Capping total vpool_bytes() to 256/512 MiB would deadlock forever since vpool could never reach
    // slack + 16 MiB = 616 MiB. Capping only per-poll incremental claim and remap reaches 616+ MiB smoothly.
    WddmCacheHysteresis h;
    h.note_shrink(1000);

    const size_t full_grow_budget = 1400 * kMiB;
    const size_t slack = 600 * kMiB;
    const size_t min_remap = 16 * kMiB;
    const size_t pool_cap = 2048 * kMiB;
    size_t vpool = 0;
    size_t arena = 0;

    // During cooldown (t = 3000 ms), step_cap == 0 -> neither claim nor remap occurs.
    {
        const size_t step = h.filter_grow_bytes(3000, full_grow_budget);
        CHECK(step == 0);
        const WddmVpoolGrowStep v = plan_wddm_vpool_grow_step(full_grow_budget, vpool, pool_cap, step);
        CHECK(v.claim_add_bytes == 0);
        CHECK(v.remap_cap_bytes == 0);
    }

    // After cooldown, simulate stepped polls:
    // Poll 1: claims 256 MiB (vpool=256 < 616, no remap yet).
    // Poll 2: claims 256 MiB (vpool=512 < 616, no remap yet).
    // Poll 3: claims 256 MiB (vpool=768 >= 616 -> remaps min(768 - 600, 256) = 168 MiB into arena!).
    int64_t t = 5000;
    size_t remapped_total = 0;
    for (int poll = 1; poll <= 6; ++poll) {
        t += 200;
        const size_t step = h.filter_grow_bytes(t, full_grow_budget);
        CHECK(step > 0);
        const size_t room_cap = pool_cap - (arena + vpool);
        const WddmVpoolGrowStep v = plan_wddm_vpool_grow_step(full_grow_budget, vpool, room_cap, step);
        CHECK(v.claim_add_bytes <= step);
        vpool += v.claim_add_bytes;
        if (vpool >= slack + min_remap) {
            const size_t want = std::min(vpool - slack, v.remap_cap_bytes);
            CHECK(want <= step);
            if (want >= min_remap) {
                vpool -= want;
                arena += want;
                remapped_total += want;
                h.note_grow(t, want);
            }
        }
        if (poll == 1) {
            CHECK(vpool == 256 * kMiB && arena == 0);
        } else if (poll == 2) {
            CHECK(vpool == 512 * kMiB && arena == 0);
        } else if (poll == 3) {
            CHECK(vpool == 600 * kMiB && arena == 168 * kMiB);
            CHECK(h.consecutive_grows() == 1);
        }
    }
    CHECK(remapped_total > 512 * kMiB);
    CHECK(h.consecutive_grows() == 2);
    // Once vpool already meets full_grow_budget, claim_add_bytes is 0 while remap_cap_bytes remains step_cap.
    const WddmVpoolGrowStep already_full =
        plan_wddm_vpool_grow_step(512 * kMiB, 512 * kMiB, 1024 * kMiB, 256 * kMiB);
    CHECK(already_full.claim_add_bytes == 0);
    CHECK(already_full.remap_cap_bytes == 256 * kMiB);
}

void test_stale_cliff_cap_recovery_and_clear_guard() {
    WddmCacheHysteresis h;
    constexpr uint64_t kLatchedCliff = 3689 * MiB;
    constexpr uint64_t kCollapsedBudget = 3700 * MiB;
    constexpr uint64_t kRecoveredBudget = 7131 * MiB;

    // Shrink latches cliff at t = 1,000 ms.
    h.note_shrink(1000);
    uint64_t cap = kLatchedCliff;

    // During 10 s cooldown, even recovered raw DXGI budget cannot relax the cliff cap.
    for (int i = 0; i < 10; ++i) {
        cap = h.maybe_relax_cliff_cap(1000 + static_cast<int64_t>(i) * 1000, cap, kRecoveredBudget, 3400 * MiB, false,
                                      1000 * MiB);
        CHECK(cap == kLatchedCliff);
        CHECK(h.cliff_stable_polls() == 0);
    }
    CHECK(h.maybe_relax_cliff_cap(10999, cap, kRecoveredBudget, 3400 * MiB, false, 1000 * MiB) == kLatchedCliff);
    CHECK(h.cliff_stable_polls() == 0);

    // After 10 s cooldown, while raw DXGI budget stays low (< cliff + 512 MiB), cap stays latched.
    for (int i = 0; i < 8; ++i) {
        cap = h.maybe_relax_cliff_cap(11000 + static_cast<int64_t>(i) * 500, cap, kCollapsedBudget, 3400 * MiB, false,
                                      1000 * MiB);
        CHECK(cap == kLatchedCliff);
        CHECK(h.cliff_stable_polls() == 0);
    }
    // Just below cliff + 512 MiB headroom threshold (4200 < 4201) still does not advance.
    CHECK(h.maybe_relax_cliff_cap(16000, cap, (3689 + 511) * MiB, 3400 * MiB, false, 1000 * MiB) == kLatchedCliff);
    CHECK(h.cliff_stable_polls() == 0);

    // M2: 500 ms mid-gen polls advance stability smoothly once raw DXGI recovers to 7,131 MiB.
    for (int p = 1; p <= 4; ++p) {
        cap = h.maybe_relax_cliff_cap(16000 + static_cast<int64_t>(p) * 500, cap, kRecoveredBudget, 3500 * MiB, false,
                                      1000 * MiB);
        CHECK(cap == kLatchedCliff);
        CHECK(h.cliff_stable_polls() == p);
    }
    // Under-pressure interrupt resets stable counter immediately.
    cap = h.maybe_relax_cliff_cap(18500, cap, kRecoveredBudget, 3500 * MiB, /*under_pressure=*/true, 1000 * MiB);
    CHECK(cap == kLatchedCliff);
    CHECK(h.cliff_stable_polls() == 0);

    // Usage >= budget also resets stable counter.
    for (int p = 1; p <= 3; ++p) {
        cap = h.maybe_relax_cliff_cap(19000 + static_cast<int64_t>(p) * 500, cap, kRecoveredBudget, 3500 * MiB, false,
                                      1000 * MiB);
    }
    CHECK(h.cliff_stable_polls() == 3);
    cap = h.maybe_relax_cliff_cap(21000, cap, kRecoveredBudget, kRecoveredBudget, false, 1000 * MiB);
    CHECK(cap == kLatchedCliff);
    CHECK(h.cliff_stable_polls() == 0);

    // Step upward cleanly through intermediate caps: 3689 -> 4201 -> 4713 -> 5225 -> 5737 -> 6249 -> 6761.
    const std::vector<uint64_t> intermediate_steps = {
        4201 * MiB, 4713 * MiB, 5225 * MiB, 5737 * MiB, 6249 * MiB, 6761 * MiB,
    };
    int64_t t = 22000;
    for (uint64_t exp_cap : intermediate_steps) {
        const uint64_t prev = cap;
        for (int p = 1; p <= 4; ++p) {
            t += 500;
            const uint64_t usage = prev - 200 * MiB;
            cap = h.maybe_relax_cliff_cap(t, cap, kRecoveredBudget, usage, false, 600 * MiB);
            CHECK(cap == prev);
            CHECK(h.cliff_stable_polls() == p);
        }
        t += 500;
        cap = h.maybe_relax_cliff_cap(t, cap, kRecoveredBudget, prev - 200 * MiB, false, 600 * MiB);
        CHECK(cap == exp_cap);
        CHECK(h.cliff_stable_polls() == 0);
    }
    CHECK(cap == 6761 * MiB);

    // m1: At final clear step (6761 + 512 >= 7131), clearing to 0 MUST NOT fire if raw DXGI free < 512 MiB
    // (usage = 6700 -> free = 431 MiB < 512 MiB), preventing recoil ShrinkAndFree when shrink floor jumps up.
    for (int p = 1; p <= 5; ++p) {
        t += 500;
        cap = h.maybe_relax_cliff_cap(t, cap, kRecoveredBudget, 6700 * MiB, false, 600 * MiB);
    }
    CHECK(cap == 6761 * MiB);
    CHECK(h.cliff_stable_polls() == 0);

    // m1: Clearing to 0 MUST ALSO NOT fire if cuda_free_bytes < 384 MiB even when raw DXGI free >= 512 MiB.
    for (int p = 1; p <= 5; ++p) {
        t += 500;
        cap = h.maybe_relax_cliff_cap(t, cap, kRecoveredBudget, 6500 * MiB, false, 300 * MiB);
    }
    CHECK(cap == 6761 * MiB);
    CHECK(h.cliff_stable_polls() == 0);

    // Once both raw DXGI free >= 512 MiB (7131 - 6500 = 631 >= 512) and cuda_free >= 384 MiB, clears cleanly to 0.
    for (int p = 1; p <= 4; ++p) {
        t += 500;
        cap = h.maybe_relax_cliff_cap(t, cap, kRecoveredBudget, 6500 * MiB, false, 384 * MiB);
        CHECK(cap == 6761 * MiB);
        CHECK(h.cliff_stable_polls() == p);
    }
    t += 500;
    cap = h.maybe_relax_cliff_cap(t, cap, kRecoveredBudget, 6500 * MiB, false, 384 * MiB);
    CHECK(cap == 0);
    CHECK(h.cliff_stable_polls() == 0);

    // Calling with cliff_cap == 0 stays 0.
    CHECK(h.maybe_relax_cliff_cap(t + 500, 0, kRecoveredBudget, 5000 * MiB, false, 1000 * MiB) == 0);

    // Mid-relaxation re-shrink resets stable counter and cooldown cleanly.
    cap = kLatchedCliff;
    h.note_shrink(100000);
    for (int p = 1; p <= 5; ++p) {
        cap = h.maybe_relax_cliff_cap(111000 + static_cast<int64_t>(p) * 500, cap, kRecoveredBudget, 3500 * MiB, false,
                                      1000 * MiB);
    }
    CHECK(cap == 4201 * MiB);
    for (int p = 1; p <= 3; ++p) {
        cap = h.maybe_relax_cliff_cap(114000 + static_cast<int64_t>(p) * 500, cap, kRecoveredBudget, 3900 * MiB, false,
                                      1000 * MiB);
    }
    CHECK(h.cliff_stable_polls() == 3);
    h.note_shrink(116000);
    cap = 3500 * MiB;
    CHECK(h.cliff_stable_polls() == 0);
    CHECK(h.maybe_relax_cliff_cap(125999, cap, kRecoveredBudget, 3200 * MiB, false, 1000 * MiB) == 3500 * MiB);
    CHECK(h.cliff_stable_polls() == 0);
    CHECK(h.maybe_relax_cliff_cap(127000, cap, 4000 * MiB, 3200 * MiB, false, 1000 * MiB) == 3500 * MiB);
    CHECK(h.cliff_stable_polls() == 0);

    // Exact multiple of step (3689 + 512 == 4201) clears straight to 0 when clear headroom is met.
    WddmCacheHysteresis h_exact;
    uint64_t exact_cap = 3689 * MiB;
    for (int p = 1; p <= 5; ++p) {
        exact_cap = h_exact.maybe_relax_cliff_cap(20000 + static_cast<int64_t>(p) * 500, exact_cap, 4201 * MiB,
                                                  3400 * MiB, false, 512 * MiB);
    }
    CHECK(exact_cap == 0);
}

void test_plan_fallback_demote_layout_preserves_bypass_b2() {
    // B2 + #730 reproduction: 2048 ring + 4*(4096 + 512) = 20480 rows requested,
    // GPU filled at mapped = 12288 rows (< 20480).
    // First plan MUST fit inside 12288 with 0 new VRAM AND keep bypass_blocks == 512 verbatim!
    {
        const int ring = 2048, cur_cache = 4096, bypass = 512;
        const int cur_res = ring + 4 * (cur_cache + bypass);
        CHECK(cur_res == 20480);
        const auto plans = plan_fallback_demote_layout(ring, cur_cache, bypass, /*mapped_kv_rows=*/12288);
        CHECK(plans.size() == 2);
        CHECK(plans[0].cache_blocks == 2048 && plans[0].bypass_blocks == 512 && plans[0].resident_rows == 12288);
        CHECK(plans[1].cache_blocks == 1024 && plans[1].bypass_blocks == 512 && plans[1].resident_rows == 8192);

        int prev_res = cur_res;
        for (const DemoteCacheLayout& layout : plans) {
            CHECK(layout.ring_rows == ring);
            CHECK(layout.bypass_blocks == bypass);   // B2 hard invariant: bypass never reduced
            CHECK(layout.cache_blocks >= 1024);
            CHECK(layout.cache_blocks < cur_cache);
            CHECK((layout.cache_blocks % 32) == 0);
            CHECK(layout.resident_rows == ring + 4 * (layout.cache_blocks + bypass));
            CHECK(layout.resident_rows < prev_res);
            prev_res = layout.resident_rows;
        }
    }

    // Default CLI ring (4096 ring + 4*(4096 + 512) = 22528), mapped = 12288.
    // Zero-VRAM fit: (12288 - 4096)/4 - 512 = 1536 blocks (32-aligned), resident = 12288, bypass = 512!
    {
        const auto plans = plan_fallback_demote_layout(4096, 4096, 512, /*mapped_kv_rows=*/12288);
        CHECK(plans.size() == 2);
        CHECK(plans[0].cache_blocks == 1536 && plans[0].bypass_blocks == 512 && plans[0].resident_rows == 12288);
        CHECK(plans[1].cache_blocks == 1024 && plans[1].bypass_blocks == 512 && plans[1].resident_rows == 10240);
    }

    // Mapped rows below even minimum safe layout (6144 < 10240) -> halving chain down to (1024, 512).
    {
        const auto plans = plan_fallback_demote_layout(4096, 4096, 512, /*mapped_kv_rows=*/6144);
        CHECK(plans.size() == 2);
        CHECK(plans[0].cache_blocks == 2048 && plans[0].bypass_blocks == 512 && plans[0].resident_rows == 14336);
        CHECK(plans[1].cache_blocks == 1024 && plans[1].bypass_blocks == 512 && plans[1].resident_rows == 10240);
    }

    // Mapped rows exactly at minimal safe layout (10240) -> single zero-VRAM plan at (1024, 512).
    {
        const auto plans = plan_fallback_demote_layout(4096, 4096, 512, /*mapped_kv_rows=*/10240);
        CHECK(plans.size() == 1);
        CHECK(plans[0].cache_blocks == 1024 && plans[0].bypass_blocks == 512 && plans[0].resident_rows == 10240);
    }

    // B2: Already at minimum cache (1024) with bypass 512 -> MUST return empty (NEVER shrink bypass!).
    CHECK(plan_fallback_demote_layout(4096, 1024, 512, 8192).empty());

    // Invalid inputs -> empty plan, no UB.
    CHECK(plan_fallback_demote_layout(64, 4096, 512, 12288).empty());    // ring < 128
    CHECK(plan_fallback_demote_layout(4096, 16, 512, 12288).empty());    // cache < 32
    CHECK(plan_fallback_demote_layout(4096, 4096, -1, 12288).empty());   // bypass < 0
    CHECK(plan_fallback_demote_layout(4096, 4096, 512, 0).size() == 2);  // mapped == 0 generates halving chain
}

void test_should_proactive_demote_kv_b3() {
    constexpr int64_t kDemoteRes = 22528;

    // B3: Short context where target_whole_rows <= demote_resident_rows MUST ALWAYS return false
    // (even with 0 free VRAM and 0 expert cache) so demotion never inflates short-context KV!
    CHECK(!should_proactive_demote_kv(2048, 4096, kDemoteRes, 1024, 512 * kMiB, 0, 0, 0));
    CHECK(!should_proactive_demote_kv(12288, 16384, kDemoteRes, 1024, 512 * kMiB, 0, 0, 0));
    CHECK(!should_proactive_demote_kv(20000, kDemoteRes, kDemoteRes, 1024, 512 * kMiB, 0, 0, 0));
    CHECK(!should_proactive_demote_kv(24576, 28672, /*demote_resident_rows=*/0, 1024, 512 * kMiB, 0, 0, 0));

    // Below kv_stage_above -> false even if target_whole_rows > demote_resident_rows.
    CHECK(!should_proactive_demote_kv(512, 28672, kDemoteRes, /*kv_stage_above=*/1024, 512 * kMiB, 0, 512 * kMiB,
                                      256 * kMiB));

    // Disabled staging (kv_stage_above <= 0) or zero growth -> false.
    CHECK(!should_proactive_demote_kv(24576, 28672, kDemoteRes, 0, 512 * kMiB, 0, 512 * kMiB, 256 * kMiB));
    CHECK(!should_proactive_demote_kv(24576, 28672, kDemoteRes, 1024, 0, 0, 512 * kMiB, 256 * kMiB));
    CHECK(!should_proactive_demote_kv(0, 28672, kDemoteRes, 1024, 512 * kMiB, 0, 512 * kMiB, 256 * kMiB));

    // Plenty of free VRAM above headroom -> false.
    CHECK(!should_proactive_demote_kv(24576, 28672, kDemoteRes, 1024, 256 * kMiB, 1024 * kMiB, 1000 * kMiB,
                                      256 * kMiB));

    // Exact free headroom match (usable = 512 - 256 = 256 >= 256) -> false.
    CHECK(!should_proactive_demote_kv(24576, 28672, kDemoteRes, 1024, 256 * kMiB, 512 * kMiB, 1000 * kMiB, 256 * kMiB));

    // Shortfall <= 25% of expert cache (shortfall = 250 MiB, 25% of 1000 MiB = 250 MiB) -> false.
    CHECK(!should_proactive_demote_kv(24576, 28672, kDemoteRes, 1024, 250 * kMiB, 256 * kMiB, 1000 * kMiB, 256 * kMiB));

    // Shortfall > 25% of expert cache (shortfall = 251 MiB > 250 MiB) AND target > demote_resident -> true.
    CHECK(should_proactive_demote_kv(24576, 28672, kDemoteRes, 1024, 251 * kMiB, 256 * kMiB, 1000 * kMiB, 256 * kMiB));

    // Pool mode (min_headroom = 0): idle vpool covers part of growth, remainder forces >25% eviction -> true.
    CHECK(should_proactive_demote_kv(24576, 28672, kDemoteRes, 1024, 400 * kMiB, 100 * kMiB, 1000 * kMiB, 0));
    CHECK(!should_proactive_demote_kv(24576, 28672, kDemoteRes, 1024, 300 * kMiB, 100 * kMiB, 1000 * kMiB, 0));

    // Zero expert cache remaining and shortfall > 0 when target > demote_resident -> true.
    CHECK(should_proactive_demote_kv(24576, 28672, kDemoteRes, 1024, 64 * kMiB, 128 * kMiB, 0, 256 * kMiB));
}

void test_overflow_zero_and_monotonic_edge_cases() {
    // Timestamp 0 is a valid shrink time (must not be confused with an uninitialized sentinel).
    WddmCacheHysteresis h0;
    h0.note_shrink(0);
    CHECK(h0.has_shrunk());
    CHECK(h0.in_shrink_cooldown(0));
    CHECK(h0.filter_grow_bytes(0, 512 * kMiB) == 0);
    CHECK(h0.filter_grow_bytes(3999, 512 * kMiB) == 0);
    CHECK(h0.filter_grow_bytes(4000, 512 * kMiB) == 256 * kMiB);

    // Non-monotonic timestamp (now_ms < last_shrink_ms) stays fail-safe in cooldown and does not relax cliff.
    WddmCacheHysteresis h_mono;
    h_mono.note_shrink(50000);
    CHECK(h_mono.in_shrink_cooldown(49999));
    CHECK(h_mono.filter_grow_bytes(1000, 512 * kMiB) == 0);
    CHECK(h_mono.maybe_relax_cliff_cap(1000, 3689 * MiB, 7131 * MiB, 3400 * MiB, false, 1000 * MiB) == 3689 * MiB);
    CHECK(h_mono.cliff_stable_polls() == 0);

    // Extreme int64_t timestamp span (INT64_MIN -> INT64_MAX) must not trigger signed overflow.
    WddmCacheHysteresis h_ext;
    h_ext.note_shrink(std::numeric_limits<int64_t>::min());
    CHECK(!h_ext.in_shrink_cooldown(std::numeric_limits<int64_t>::max()));
    CHECK(h_ext.filter_grow_bytes(std::numeric_limits<int64_t>::max(), 1024 * kMiB) == 256 * kMiB);
    uint64_t ext_cap = 3689 * MiB;
    for (int p = 0; p < 5; ++p) {
        ext_cap = h_ext.maybe_relax_cliff_cap(std::numeric_limits<int64_t>::max(), ext_cap, 7131 * MiB, 3400 * MiB,
                                              false, 1000 * MiB);
    }
    CHECK(ext_cap == 4201 * MiB);

    // Near-UINT64_MAX cliff cap & raw DXGI budget must evaluate headroom exactly without saturation aliasing or wrap.
    WddmCacheHysteresis h_u64;
    const uint64_t huge_budget = std::numeric_limits<uint64_t>::max();
    const uint64_t close_cap = huge_budget - 128 * MiB;
    // Only 128 MiB below UINT64_MAX (< 512 MiB relax headroom) -> must stay latched, never saturate to true.
    uint64_t stay_cap = close_cap;
    for (int p = 0; p < 5; ++p) {
        stay_cap = h_u64.maybe_relax_cliff_cap(20000 + static_cast<int64_t>(p) * 500, stay_cap, huge_budget,
                                               huge_budget - 600 * MiB, false, 1000 * MiB);
    }
    CHECK(stay_cap == close_cap);
    CHECK(h_u64.cliff_stable_polls() == 0);

    // Exactly 512 MiB below UINT64_MAX: tight usage (< 512 MiB free) blocks clear; ample usage (>= 512 MiB free) clears to 0.
    const uint64_t exact_u64_cap = huge_budget - 512 * MiB;
    uint64_t tight_max = exact_u64_cap;
    for (int p = 0; p < 5; ++p) {
        tight_max = h_u64.maybe_relax_cliff_cap(25000 + static_cast<int64_t>(p) * 500, tight_max, huge_budget,
                                                huge_budget - 400 * MiB, false, 1000 * MiB);
    }
    CHECK(tight_max == exact_u64_cap);
    uint64_t clear_max = exact_u64_cap;
    for (int p = 0; p < 5; ++p) {
        clear_max = h_u64.maybe_relax_cliff_cap(30000 + static_cast<int64_t>(p) * 500, clear_max, huge_budget,
                                                huge_budget - 600 * MiB, false, 512 * MiB);
    }
    CHECK(clear_max == 0);

    // Large mapped_kv_rows (INT64_MAX) in plan_fallback_demote_layout must not overflow.
    const auto big_plans = plan_fallback_demote_layout(2048, 4096, 512, std::numeric_limits<int64_t>::max());
    CHECK(big_plans.size() == 2);
    CHECK(big_plans[0].cache_blocks == 2048 && big_plans[0].bypass_blocks == 512);
    CHECK(big_plans[1].cache_blocks == 1024 && big_plans[1].bypass_blocks == 512);

    // Near-SIZE_MAX values in should_proactive_demote_kv must not wrap or overflow.
    const size_t smax = std::numeric_limits<size_t>::max();
    CHECK(!should_proactive_demote_kv(24576, 28672, 22528, 1024, 1024, smax, smax, 1024));
    CHECK(should_proactive_demote_kv(24576, 28672, 22528, 1024, smax, 0, smax, 0));
}

}  // namespace

int main() {
    test_post_shrink_cooldown_and_stepped_grow();
    test_vpool_stepped_grow_no_deadlock_b1();
    test_stale_cliff_cap_recovery_and_clear_guard();
    test_plan_fallback_demote_layout_preserves_bypass_b2();
    test_should_proactive_demote_kv_b3();
    test_overflow_zero_and_monotonic_edge_cases();
    if (failed != 0) {
        std::fprintf(stderr, "wddm_hysteresis_test: %d checks failed\n", failed);
        return 1;
    }
    std::fprintf(stderr, "wddm_hysteresis_test: all checks passed\n");
    return 0;
}
