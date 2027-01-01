#include "metal_uma_reclaim.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

using namespace strata::poly;

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(expr)                                                                     \
    do {                                                                                \
        ++g_checks;                                                                     \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);        \
            ++g_failed;                                                                 \
        }                                                                               \
    } while (0)

constexpr uint64_t MiB = uint64_t(1) << 20;
constexpr uint64_t GiB = uint64_t(1) << 30;

static_assert(noexcept(metal_uma_highram_host_reserve_bytes(0, false)),
              "metal_uma_highram_host_reserve_bytes must be noexcept");
static_assert(noexcept(metal_uma_post_finish_headroom_margin_bytes(0)),
              "metal_uma_post_finish_headroom_margin_bytes must be noexcept");
static_assert(noexcept(metal_uma_pressure_early_warning(MetalUmaReclaimInput{})),
              "metal_uma_pressure_early_warning must be noexcept");
static_assert(noexcept(metal_uma_pressure_reclaim_need_bytes(MetalUmaReclaimInput{})),
              "metal_uma_pressure_reclaim_need_bytes must be noexcept");
static_assert(noexcept(metal_uma_post_finish_reclaim_need_bytes(MetalUmaReclaimInput{})),
              "metal_uma_post_finish_reclaim_need_bytes must be noexcept");
static_assert(noexcept(metal_uma_pending_is_expired(MetalUmaPendingFree{}, 0)),
              "metal_uma_pending_is_expired must be noexcept");
static_assert(noexcept(metal_uma_pending_record(std::declval<MetalUmaPendingFree&>(), 0, 0, std::nullopt, MetalVmSample{})),
              "metal_uma_pending_record must be noexcept");
static_assert(noexcept(metal_uma_pending_consume(std::declval<MetalUmaPendingFree&>(), 0, 0)),
              "metal_uma_pending_consume must be noexcept");

void test_highram_host_reserve_whitelist() {
    // Disabled (!active_reclaim_on): 100% byte-identical to metal_host_reserve_for_ram_calc across all RAM tiers.
    for (uint64_t ram : {uint64_t(0), 16 * GiB, 24 * GiB, 36 * GiB, 64 * GiB, 96 * GiB, 192 * GiB, 256 * GiB}) {
        CHECK(metal_uma_highram_host_reserve_bytes(ram, /*active_reclaim_on=*/false) ==
              metal_host_reserve_for_ram_calc(ram));
    }

    // Enabled (apple10-ultra-96g+): max(16 GiB, 8% RAM).
    CHECK(metal_uma_highram_host_reserve_bytes(96 * GiB, true) == size_t(16) * GiB);
    CHECK(metal_uma_highram_host_reserve_bytes(128 * GiB, true) == size_t(16) * GiB);
    CHECK(metal_uma_highram_host_reserve_bytes(192 * GiB, true) == size_t(16) * GiB);
    CHECK(metal_uma_highram_host_reserve_bytes(256 * GiB, true) == size_t(metal_pct_u64(256 * GiB, 8)));
    CHECK((metal_uma_highram_host_reserve_bytes(256 * GiB, true) >> 20) == 20971u);  // 20.48 GiB
    CHECK(metal_uma_highram_host_reserve_bytes(512 * GiB, true) == size_t(metal_pct_u64(512 * GiB, 8)));
}

void test_disabled_always_returns_zero() {
    MetalUmaReclaimInput in{};
    in.total_ram_bytes = 256 * GiB;
    in.avail_bytes = 1 * GiB;
    in.host_reserve_bytes = metal_uma_highram_host_reserve_bytes(256 * GiB, true);
    in.peak_alloc_bytes = size_t(2) * GiB;
    in.swap_used_bytes = 30 * GiB;
    in.prev_swap_used_bytes = 24 * GiB;
    in.swapout_bytes = 10 * GiB;
    in.prev_swapout_bytes = 0;
    in.compressor_bytes = 80 * GiB;
    in.prev_compressor_bytes = 60 * GiB;
    in.pressure_level = kMetalVmPressureCritical;
    in.vm_valid = true;
    in.active_reclaim_on = false;

    CHECK(!metal_uma_pressure_early_warning(in));
    CHECK(metal_uma_pressure_reclaim_need_bytes(in) == 0);
    CHECK(metal_uma_post_finish_reclaim_need_bytes(in) == 0);
}

void test_static_historical_swap_no_false_eviction() {
    // Shared 256 GiB host with 24.77 GiB pre-existing static swap, swapout_delta == 0,
    // NORMAL pressure, and plenty of free RAM (> 30 GiB) -> 0 evictions (warm multi-turn cache preserved).
    constexpr uint64_t ram = 256 * GiB;
    const size_t reserve = metal_uma_highram_host_reserve_bytes(ram, true);
    const uint64_t static_swap = 25364 * MiB;  // ~24.77 GiB

    MetalVmSample vm{};
    vm.valid = true;
    vm.swap_used_bytes = static_swap;
    vm.swapout_bytes = 40 * GiB;
    vm.compressor_bytes = 60 * GiB;  // > 20% RAM, but constant (delta == 0)
    vm.pressure_level = kMetalVmPressureNormal;

    MetalUmaReclaimBaseline base{};
    metal_uma_baseline_observe(base, vm);

    // First check after baseline seed + repeated calm checks with 90 GiB free RAM.
    for (int turn = 0; turn < 5; ++turn) {
        const MetalUmaReclaimInput cover_in =
            make_metal_uma_reclaim_input(ram, 90 * GiB, reserve, size_t(2170) * MiB, vm, base, true);
        const MetalUmaReclaimInput finish_in =
            make_metal_uma_reclaim_input(ram, 90 * GiB, reserve, 0, vm, base, true);
        CHECK(!metal_uma_pressure_early_warning(cover_in));
        CHECK(metal_uma_pressure_reclaim_need_bytes(cover_in) == 0);
        CHECK(metal_uma_post_finish_reclaim_need_bytes(finish_in) == 0);
    }

    // Even with uninitialized UINT64_MAX prev_* baselines (before seed), unsigned wraparound must never trigger.
    MetalUmaReclaimInput uninit{};
    uninit.total_ram_bytes = ram;
    uninit.avail_bytes = 90 * GiB;
    uninit.host_reserve_bytes = reserve;
    uninit.peak_alloc_bytes = size_t(2) * GiB;
    uninit.swap_used_bytes = static_swap;
    uninit.swapout_bytes = 40 * GiB;
    uninit.compressor_bytes = 60 * GiB;
    uninit.pressure_level = kMetalVmPressureNormal;
    uninit.vm_valid = true;
    uninit.active_reclaim_on = true;
    CHECK(!metal_uma_pressure_early_warning(uninit));
    CHECK(metal_uma_pressure_reclaim_need_bytes(uninit) == 0);
    CHECK(metal_uma_post_finish_reclaim_need_bytes(uninit) == 0);
}

void test_pressure_and_headroom_reclaim_triggers() {
    constexpr uint64_t ram = 256 * GiB;
    const size_t reserve = metal_uma_highram_host_reserve_bytes(ram, true);  // 20.48 GiB
    const size_t peak = size_t(2170) * MiB;                                 // ~2.12 GiB (1x 256K slot)

    MetalUmaReclaimInput calm{};
    calm.total_ram_bytes = ram;
    calm.avail_bytes = 90 * GiB;
    calm.host_reserve_bytes = reserve;
    calm.peak_alloc_bytes = peak;
    calm.swap_used_bytes = 25 * GiB;
    calm.prev_swap_used_bytes = 25 * GiB;
    calm.swapout_bytes = 40 * GiB;
    calm.prev_swapout_bytes = 40 * GiB;
    calm.compressor_bytes = 60 * GiB;
    calm.prev_compressor_bytes = 60 * GiB;
    calm.pressure_level = kMetalVmPressureNormal;
    calm.vm_valid = true;
    calm.active_reclaim_on = true;

    // 1. Headroom deficit when avail < reserve + peak (including unclamped avail < reserve shortfall).
    {
        MetalUmaReclaimInput low = calm;
        low.avail_bytes = reserve + peak - 600 * MiB;
        CHECK(!metal_uma_pressure_early_warning(low));
        CHECK(metal_uma_pressure_reclaim_need_bytes(low) == size_t(600) * MiB);

        MetalUmaReclaimInput below_res = calm;
        below_res.avail_bytes = reserve - 2 * GiB;
        CHECK(metal_uma_pressure_reclaim_need_bytes(below_res) == size_t(2) * GiB + peak);
    }

    // 2. XNU WARN (2) and CRITICAL (4) trigger >= max(peak, 4 GiB) on cover and >= 2 GiB on post-finish.
    for (uint32_t lvl : {kMetalVmPressureWarn, kMetalVmPressureCritical}) {
        MetalUmaReclaimInput p = calm;
        p.pressure_level = lvl;
        CHECK(metal_uma_pressure_early_warning(p));
        CHECK(metal_uma_pressure_reclaim_need_bytes(p) == kMetalUmaPressureMinReclaimBytes);
        CHECK(metal_uma_post_finish_reclaim_need_bytes(p) == kMetalUmaPostFinishMinReclaimBytes);
    }

    // 3. Positive swapout delta: exact 4 MiB boundary does not trigger; 4 MiB + 1 byte triggers.
    {
        CHECK(kMetalUmaSwapDeltaTriggerBytes == 4 * MiB);
        MetalUmaReclaimInput eq = calm;
        eq.swapout_bytes = eq.prev_swapout_bytes + kMetalUmaSwapDeltaTriggerBytes;
        CHECK(!metal_uma_pressure_early_warning(eq));
        CHECK(metal_uma_pressure_reclaim_need_bytes(eq) == 0);

        MetalUmaReclaimInput gt = calm;
        gt.swapout_bytes = gt.prev_swapout_bytes + kMetalUmaSwapDeltaTriggerBytes + 1;
        CHECK(metal_uma_pressure_early_warning(gt));
        CHECK(metal_uma_pressure_reclaim_need_bytes(gt) == kMetalUmaPressureMinReclaimBytes);
        CHECK(metal_uma_post_finish_reclaim_need_bytes(gt) == kMetalUmaPostFinishMinReclaimBytes);
    }

    // 4. Positive swap_used delta: > 4 MiB triggers; <= 4 MiB does not.
    {
        MetalUmaReclaimInput eq = calm;
        eq.swap_used_bytes = eq.prev_swap_used_bytes + kMetalUmaSwapDeltaTriggerBytes;
        CHECK(!metal_uma_pressure_early_warning(eq));

        MetalUmaReclaimInput gt = calm;
        gt.swap_used_bytes = gt.prev_swap_used_bytes + kMetalUmaSwapDeltaTriggerBytes + 1;
        CHECK(metal_uma_pressure_early_warning(gt));
        CHECK(metal_uma_pressure_reclaim_need_bytes(gt) == kMetalUmaPressureMinReclaimBytes);
        CHECK(metal_uma_post_finish_reclaim_need_bytes(gt) == kMetalUmaPostFinishMinReclaimBytes);
    }

    // 5. Compressor spike: requires delta > 512 MiB, total compressor > 20% RAM (51.2 GiB on 256 GiB),
    //    AND low headroom (avail < reserve + 16 GiB = 36.48 GiB on 256 GiB, or !avail_bytes).
    {
        MetalUmaReclaimInput low_pool = calm;
        low_pool.avail_bytes = 30 * GiB;
        low_pool.prev_compressor_bytes = 40 * GiB;
        low_pool.compressor_bytes = 42 * GiB;  // +2 GiB jump, but <= 20% RAM (51.2 GiB)
        CHECK(!metal_uma_pressure_early_warning(low_pool));

        MetalUmaReclaimInput small_jump = calm;
        small_jump.avail_bytes = 30 * GiB;
        small_jump.prev_compressor_bytes = 60 * GiB;
        small_jump.compressor_bytes = 60 * GiB + kMetalUmaCompDeltaTriggerBytes;  // exact 512 MiB
        CHECK(!metal_uma_pressure_early_warning(small_jump));

        // High headroom (100 GiB >> 36.48 GiB): bystander compressor jitter (+600 MiB above 55 GiB / 21.5% RAM)
        // with swap_delta == 0 & pressure == NORMAL MUST NOT evict warm prefixes!
        MetalUmaReclaimInput high_headroom_comp = calm;
        high_headroom_comp.avail_bytes = 100 * GiB;
        high_headroom_comp.prev_compressor_bytes = 55 * GiB;
        high_headroom_comp.compressor_bytes = 55 * GiB + 600 * MiB;
        CHECK(!metal_uma_pressure_early_warning(high_headroom_comp));
        CHECK(metal_uma_pressure_reclaim_need_bytes(high_headroom_comp) == 0);
        CHECK(metal_uma_post_finish_reclaim_need_bytes(high_headroom_comp) == 0);

        // Exact boundary avail == reserve + 16 GiB does not trigger; below 36.48 GiB (30 GiB) or !avail_bytes triggers.
        MetalUmaReclaimInput at_boundary = high_headroom_comp;
        at_boundary.avail_bytes = uint64_t(reserve) + kMetalUmaCompHeadroomMarginBytes;
        CHECK(!metal_uma_pressure_early_warning(at_boundary));

        // Between post-finish high_wm (35.84 GiB) and comp margin (36.48 GiB): early warning fires with 0 deficit -> 2 GiB floor.
        MetalUmaReclaimInput spike = high_headroom_comp;
        spike.avail_bytes = 36 * GiB;  // >= 35.84 GiB high_wm, < 36.48 GiB comp ceiling
        CHECK(metal_uma_pressure_early_warning(spike));
        CHECK(metal_uma_pressure_reclaim_need_bytes(spike) == kMetalUmaPressureMinReclaimBytes);
        CHECK(metal_uma_post_finish_reclaim_need_bytes(spike) == kMetalUmaPostFinishMinReclaimBytes);

        // Below high_wm (30 GiB < 35.84 GiB): post-finish returns the larger headroom deficit.
        const uint64_t high_wm_256 =
            uint64_t(reserve) + uint64_t(metal_uma_post_finish_headroom_margin_bytes(ram));
        spike.avail_bytes = 30 * GiB;
        CHECK(metal_uma_pressure_early_warning(spike));
        CHECK(metal_uma_post_finish_reclaim_need_bytes(spike) == size_t(high_wm_256 - 30 * GiB));

        MetalUmaReclaimInput spike_no_avail = high_headroom_comp;
        spike_no_avail.avail_bytes = std::nullopt;
        CHECK(metal_uma_pressure_early_warning(spike_no_avail));
        CHECK(metal_uma_pressure_reclaim_need_bytes(spike_no_avail) == kMetalUmaPressureMinReclaimBytes);
    }

    // 6. Larger peak > 4 GiB raises the early-warning floor to peak.
    {
        MetalUmaReclaimInput huge = calm;
        huge.peak_alloc_bytes = size_t(6) * GiB;
        huge.pressure_level = kMetalVmPressureWarn;
        CHECK(metal_uma_pressure_reclaim_need_bytes(huge) == size_t(6) * GiB);
    }

    // 7. Invalid VM stats suppress delta checks while still respecting XNU pressure and avail deficit.
    {
        MetalUmaReclaimInput bad_vm = calm;
        bad_vm.vm_valid = false;
        bad_vm.swapout_bytes = bad_vm.prev_swapout_bytes + GiB;
        bad_vm.swap_used_bytes = bad_vm.prev_swap_used_bytes + GiB;
        CHECK(!metal_uma_pressure_early_warning(bad_vm));
        bad_vm.pressure_level = kMetalVmPressureWarn;
        CHECK(metal_uma_pressure_early_warning(bad_vm));
    }

    // 8. Missing avail_bytes (std::nullopt): 0 when calm, early-warning floor when pressure/swapout fires.
    {
        MetalUmaReclaimInput no_avail = calm;
        no_avail.avail_bytes = std::nullopt;
        CHECK(metal_uma_pressure_reclaim_need_bytes(no_avail) == 0);
        CHECK(metal_uma_post_finish_reclaim_need_bytes(no_avail) == 0);
        no_avail.pressure_level = kMetalVmPressureWarn;
        CHECK(metal_uma_pressure_reclaim_need_bytes(no_avail) == kMetalUmaPressureMinReclaimBytes);
        CHECK(metal_uma_post_finish_reclaim_need_bytes(no_avail) == kMetalUmaPostFinishMinReclaimBytes);
    }
}

void test_post_finish_watermark_and_xnu_lag_credit() {
    // Post-finish headroom margin scaling: max(8 GiB, 6% RAM).
    CHECK(metal_uma_post_finish_headroom_margin_bytes(0) == size_t(8) * GiB);
    CHECK(metal_uma_post_finish_headroom_margin_bytes(96 * GiB) == size_t(8) * GiB);
    CHECK(metal_uma_post_finish_headroom_margin_bytes(128 * GiB) == size_t(8) * GiB);
    CHECK(metal_uma_post_finish_headroom_margin_bytes(192 * GiB) == size_t(metal_pct_u64(192 * GiB, 6)));
    CHECK((metal_uma_post_finish_headroom_margin_bytes(192 * GiB) >> 20) == 11796u);  // 11.52 GiB
    CHECK(metal_uma_post_finish_headroom_margin_bytes(256 * GiB) == size_t(metal_pct_u64(256 * GiB, 6)));
    CHECK((metal_uma_post_finish_headroom_margin_bytes(256 * GiB) >> 20) == 15728u);  // 15.36 GiB

    constexpr uint64_t ram = 256 * GiB;
    const size_t reserve = metal_uma_highram_host_reserve_bytes(ram, true);  // 20.48 GiB
    const size_t margin = metal_uma_post_finish_headroom_margin_bytes(ram);  // 15.36 GiB
    const uint64_t high_wm = uint64_t(reserve) + uint64_t(margin);           // 35.84 GiB
    CHECK((high_wm >> 20) == 36700u);                                        // 35.84 GiB

    MetalUmaReclaimInput in{};
    in.total_ram_bytes = ram;
    in.host_reserve_bytes = reserve;
    in.pressure_level = kMetalVmPressureNormal;
    in.vm_valid = true;
    in.active_reclaim_on = true;

    // Warm multi-turn with ample free RAM (100 GiB, swap_delta == 0): 0 reclaim.
    in.swap_used_bytes = 25 * GiB;
    in.prev_swap_used_bytes = 25 * GiB;
    in.swapout_bytes = 40 * GiB;
    in.prev_swapout_bytes = 40 * GiB;
    in.avail_bytes = 100 * GiB;
    CHECK(metal_uma_post_finish_reclaim_need_bytes(in) == 0);

    // At or above high watermark (35.84 GiB): 0 reclaim.
    in.avail_bytes = high_wm;
    CHECK(metal_uma_post_finish_reclaim_need_bytes(in) == 0);
    in.avail_bytes = high_wm + 10 * GiB;
    CHECK(metal_uma_post_finish_reclaim_need_bytes(in) == 0);

    // Between legacy 28.48 GiB and scaled 35.84 GiB (e.g. 32 GiB free on 256 GiB): proactively reclaims!
    in.avail_bytes = 32 * GiB;
    CHECK(metal_uma_post_finish_reclaim_need_bytes(in) == size_t(high_wm - 32 * GiB));

    // On 96 GiB UMA, margin stays at 8 GiB floor -> high_wm = 16 + 8 = 24 GiB.
    {
        MetalUmaReclaimInput in96 = in;
        in96.total_ram_bytes = 96 * GiB;
        in96.host_reserve_bytes = metal_uma_highram_host_reserve_bytes(96 * GiB, true);  // 16 GiB
        in96.avail_bytes = 24 * GiB;
        CHECK(metal_uma_post_finish_reclaim_need_bytes(in96) == 0);
        in96.avail_bytes = 23 * GiB;
        CHECK(metal_uma_post_finish_reclaim_need_bytes(in96) == kMetalUmaPostFinishMinReclaimBytes);
    }

    // Small dip (500 MiB below watermark): returns 2 GiB minimum floor (releases >= 1 finished 256K slot).
    in.avail_bytes = high_wm - 500 * MiB;
    CHECK(metal_uma_post_finish_reclaim_need_bytes(in) == kMetalUmaPostFinishMinReclaimBytes);

    // Large dip (5 GiB below watermark): returns exact 5 GiB deficit.
    in.avail_bytes = high_wm - 5 * GiB;
    CHECK(metal_uma_post_finish_reclaim_need_bytes(in) == size_t(5) * GiB);

    // Pending-free XNU counter lag: back-to-back slot finish credits just-freed 2.12 GiB so slot 2 does not
    // over-evict, and auto-clears once XNU reclaims the freed bytes.
    MetalVmSample pre_vm{};
    pre_vm.valid = true;
    pre_vm.wired_bytes = 120 * GiB;
    pre_vm.reclaimable_bytes = 27 * GiB;
    const uint64_t raw_pre = high_wm - 1500 * MiB;  // ~27.0 GiB
    MetalUmaPendingFree pending{};
    metal_uma_pending_record(pending, /*now_ms=*/1000, size_t(2170) * MiB, raw_pre, pre_vm);

    // XNU still lagging within TTL -> eff_avail = raw_pre + 2170 MiB > high_wm -> pending stays armed, 0 extra reclaim.
    const auto lag_avail = metal_uma_pending_resolve_avail(raw_pre, ram, 0, pre_vm, pending, /*now_ms=*/1500);
    CHECK(lag_avail.has_value() && *lag_avail == raw_pre + 2170 * MiB);
    CHECK(pending.has_pending());
    in.avail_bytes = lag_avail;
    CHECK(metal_uma_post_finish_reclaim_need_bytes(in) == 0);

    // XNU catches up (wired dropped by 2170 MiB, raw_avail rose by 2170 MiB) -> pending auto-clears!
    MetalVmSample post_vm = pre_vm;
    post_vm.wired_bytes -= 2170 * MiB;
    post_vm.reclaimable_bytes += 2170 * MiB;
    const auto caught_up =
        metal_uma_pending_resolve_avail(raw_pre + 2170 * MiB, ram, 0, post_vm, pending, /*now_ms=*/1800);
    CHECK(caught_up.has_value() && *caught_up == raw_pre + 2170 * MiB);
    CHECK(!pending.has_pending());
}

void test_closed_loop_pending_free_ttl_reanchor_and_unclamped_admission() {
    constexpr uint64_t ram = 256 * GiB;
    const size_t reserve = metal_uma_highram_host_reserve_bytes(ram, true);  // 20.48 GiB (20971 MiB)
    const uint64_t raw_base = 18 * GiB;                                      // < 20.48 GiB reserve

    MetalVmSample vm{};
    vm.valid = true;
    vm.wired_bytes = 130 * GiB;
    vm.reclaimable_bytes = 18 * GiB;
    vm.pressure_level = kMetalVmPressureNormal;
    MetalUmaReclaimBaseline base{};
    metal_uma_baseline_observe(base, vm);

    // (a) Post-finish frees 6.36 GiB (~3x 256K slots) while XNU counters lag completely ->
    //     immediate KV admission query sees full 18 + 6.36 = 24.36 GiB (> 20.48 + 2.12 GiB),
    //     yielding 0 extra eviction and 0 KvFull!
    {
        MetalUmaPendingFree pf{};
        constexpr size_t freed_3slots = size_t(6510) * MiB;  // ~6.36 GiB
        metal_uma_pending_record(pf, /*now_ms=*/10000, freed_3slots, raw_base, vm);

        const auto eff_avail = metal_uma_pending_resolve_avail(raw_base, ram, 0, vm, pf, /*now_ms=*/10200);
        CHECK(eff_avail.has_value() && *eff_avail == raw_base + freed_3slots);
        const size_t room = *eff_avail > reserve ? size_t(*eff_avail - reserve) : 0;
        constexpr size_t peak_256k = size_t(2170) * MiB;
        CHECK(room >= peak_256k);  // 0 KvFull

        const MetalUmaReclaimInput adm_in =
            make_metal_uma_reclaim_input(ram, eff_avail, reserve, peak_256k, vm, base, true);
        CHECK(metal_uma_pressure_reclaim_need_bytes(adm_in) == 0);  // 0 extra eviction!
    }

    // (b) 256K incremental kKvGrow: after reclaiming 2.12 GiB (2170 MiB), 3 consecutive 66 MiB growths
    //     proportionally deduct from pending free instead of wiping it to 0 on the first migration,
    //     so all 3 steps stay admitted with 0 repeated evictions!
    {
        MetalUmaPendingFree pf{};
        constexpr size_t freed_1slot = size_t(2170) * MiB;
        constexpr size_t step_alloc = size_t(66) * MiB;
        // Raw avail right at reserve + 200 MiB (no pending -> room 200 MiB); after 2170 MiB free -> 2370 MiB.
        const uint64_t tight_raw = uint64_t(reserve) - 100 * MiB;  // below reserve without pending!
        metal_uma_pending_record(pf, /*now_ms=*/20000, freed_1slot, tight_raw, vm);

        for (int step = 0; step < 3; ++step) {
            const uint64_t t = 20100 + uint64_t(step) * 100;
            const auto eff = metal_uma_pending_resolve_avail(tight_raw, ram, 0, vm, pf, t);
            CHECK(eff.has_value());
            const size_t expected_rem = freed_1slot - size_t(step) * step_alloc;
            CHECK(*eff == tight_raw + expected_rem);
            const MetalUmaReclaimInput in =
                make_metal_uma_reclaim_input(ram, eff, reserve, step_alloc, vm, base, true);
            CHECK(metal_uma_pressure_reclaim_need_bytes(in) == 0);
            const size_t room = *eff > reserve ? size_t(*eff - reserve) : 0;
            CHECK(room >= step_alloc);
            metal_uma_pending_consume(pf, t, step_alloc);
            CHECK(pf.has_pending() && pf.snap.freed_bytes == expected_rem - step_alloc);
        }
        // Exhausting remaining credit clears pending cleanly.
        metal_uma_pending_consume(pf, /*now_ms=*/20500, size_t(4) * GiB);
        CHECK(!pf.has_pending());
    }

    // (c) Unclamped admission shortfall when raw avail = 18.0 GiB < 20.48 GiB reserve:
    //     both ensure_vram_for_kv(128 MiB) and capture_kv_cow_prefix_keep_live(128 MiB) MUST compute
    //     the full unclamped (20.48 GiB + 128 MiB) - 18.0 GiB = ~2.60 GiB shortfall, NOT 128 MiB!
    {
        constexpr size_t small_req = size_t(128) * MiB;
        const size_t clamped_room = raw_base > reserve ? size_t(raw_base - reserve) : 0;
        CHECK(clamped_room == 0);
        const size_t legacy_clamped_need = small_req - clamped_room;
        CHECK(legacy_clamped_need == small_req);

        const MetalUmaReclaimInput adm_in =
            make_metal_uma_reclaim_input(ram, raw_base, reserve, small_req, vm, base, true);
        const size_t unclamped_need = metal_uma_pressure_reclaim_need_bytes(adm_in);
        const size_t expected_need = size_t((uint64_t(reserve) + small_req) - raw_base);
        CHECK(unclamped_need == expected_need);
        CHECK((unclamped_need >> 20) == 2667u);  // (20971 - 18432) + 128 = 2667 MiB (~2.60 GiB)
        CHECK(unclamped_need > legacy_clamped_need * 20);
    }

    // (d) TTL expiry (>= 2500 ms) AND fresh re-anchoring under concurrent external allocations on a shared host:
    //     zero phantom credit ratcheting!
    {
        MetalUmaPendingFree pf{};
        // 1. TTL boundary: active at +2499 ms, auto-expired at +2500 ms (and on backward clock jump).
        metal_uma_pending_record(pf, /*now_ms=*/30000, size_t(2) * GiB, raw_base, vm);
        CHECK(!metal_uma_pending_is_expired(pf, 32499));
        CHECK(metal_uma_pending_is_expired(pf, 32500));
        CHECK(metal_uma_pending_is_expired(pf, 29999));
        const auto exp_avail = metal_uma_pending_resolve_avail(raw_base, ram, 0, vm, pf, /*now_ms=*/32500);
        CHECK(exp_avail.has_value() && *exp_avail == raw_base);
        CHECK(!pf.has_pending());

        // 2. Concurrent bystander allocates 4 GiB between two frees (raw_avail drops 22 -> 18 GiB, wired rises +4 GiB,
        //    meanwhile XNU already reclaimed 1.5 GiB of our first 2 GiB free -> only 0.5 GiB unreclaimed).
        //    Fresh re-anchoring must NOT keep the stale 22 GiB pre_avail or ratchet phantom 4 GiB credit!
        const uint64_t t0 = 40000;
        MetalVmSample vm0 = vm;
        vm0.wired_bytes = 120 * GiB;
        vm0.reclaimable_bytes = 22 * GiB;
        metal_uma_pending_record(pf, t0, size_t(2) * GiB, 22 * GiB, vm0);

        // Next event at t0 + 300 ms: XNU has reclaimed 1.5 GiB (wired dropped 1.5 GiB before bystander wired +0,
        // or reclaimable rose by 1.5 GiB), then second free releases 1 GiB at current raw_avail = 18 GiB.
        MetalVmSample vm1 = vm0;
        vm1.wired_bytes = vm0.wired_bytes - 1536 * MiB;
        vm1.reclaimable_bytes = 18 * GiB;
        metal_uma_pending_record(pf, t0 + 300, size_t(1) * GiB, 18 * GiB, vm1);
        // Only 512 MiB remained unreclaimed from the first 2 GiB free -> new total = 512 MiB + 1024 MiB = 1536 MiB,
        // anchored freshly at (18 GiB, vm1, t0 + 300)!
        CHECK(pf.recorded_ms == t0 + 300);
        CHECK(pf.snap.pre_file_backed.has_value() && *pf.snap.pre_file_backed == 18 * GiB);
        CHECK(pf.snap.pre_vm.wired_bytes == vm1.wired_bytes);
        CHECK(pf.snap.freed_bytes == size_t(1536) * MiB);

        // Even if raw_avail later rises by 2 GiB (bystander exits), credit is strictly bounded to <= 1536 MiB and
        // immediately drops to 0 once raw_avail reaches 18 GiB + 1536 MiB (no stale pre_avail ratchet!).
        const auto after_bystander_exit =
            metal_uma_pending_resolve_avail(20 * GiB, ram, 0, vm1, pf, t0 + 500);
        CHECK(after_bystander_exit.has_value() && *after_bystander_exit == 20 * GiB);
        CHECK(!pf.has_pending());

        // 3. Expired previous snapshot contributes 0 remainder when recording a new free.
        metal_uma_pending_record(pf, 50000, size_t(4) * GiB, raw_base, vm);
        metal_uma_pending_record(pf, 53000, size_t(1) * GiB, raw_base, vm);  // +3000 ms >= 2500 ms TTL
        CHECK(pf.recorded_ms == 53000 && pf.snap.freed_bytes == size_t(1) * GiB);
    }

    // (e) Scoped kv_free_guard composition preserves prior non-expired UMA pending-free credit (zero short-circuit loss)
    //     and never double-counts once metal_uma_pending_record accounts for net (kv_freed - alloc) afterward:
    //     raw_avail = 18.0 GiB + 2.12 GiB (prior post-finish, 50 ms ago) + 2.12 GiB (new kv_freed) = 22.24 GiB >= 21.48 GiB.
    {
        constexpr size_t slot_256k = size_t(2170) * MiB;  // ~2.12 GiB
        constexpr size_t peak_req = size_t(1024) * MiB;   // 1.00 GiB -> want 20.48 + 1.00 = 21.48 GiB
        MetalUmaPendingFree uma_pf{};
        metal_uma_pending_record(uma_pf, /*now_ms=*/60000, slot_256k, raw_base, vm);

        // Before invoke_kv_reclaim_hook: effective avail is 18.0 + 2.12 = 20.12 GiB (< 21.48 GiB).
        const auto pre_eff = metal_uma_pending_resolve_avail(raw_base, ram, 0, vm, uma_pf, /*now_ms=*/60050);
        CHECK(pre_eff.has_value() && *pre_eff == raw_base + slot_256k);

        // invoke_kv_reclaim_hook frees another 2.12 GiB -> scoped snapshot must carry 2.12 + 2.12 = 4.24 GiB!
        const MetalPendingFreeSnapshot empty_scoped{};
        const MetalPendingFreeSnapshot scoped = metal_uma_compose_scoped_kv_free_pending(
            empty_scoped, uma_pf, /*active_reclaim_on=*/true, /*now_ms=*/60050, slot_256k, raw_base, vm);
        CHECK(scoped.freed_bytes == 2 * slot_256k);
        const auto post_scoped_avail = metal_avail_with_pending_free_calc(
            raw_base, ram, ram, vm, /*use_small_ram_vm=*/false, scoped);
        CHECK(post_scoped_avail.has_value() && *post_scoped_avail == raw_base + 2 * slot_256k);
        CHECK(*post_scoped_avail >= uint64_t(reserve) + peak_req);  // 22.24 GiB >= 21.48 GiB -> 0 KvFull!

        // After exiting scoped guard and allocating peak_req (1.00 GiB), net persistent credit must be
        // 2.12 (prior) + (2.12 - 1.00) = 3.24 GiB (exact, zero double-counting of prior 2.12 GiB!).
        metal_uma_pending_record(uma_pf, /*now_ms=*/60060, slot_256k - peak_req, raw_base, vm);
        CHECK(uma_pf.snap.freed_bytes == 2 * slot_256k - peak_req);

        // When an outer scoped snapshot already exists, keep composing against scoped_base (never double-add uma_pf).
        const MetalPendingFreeSnapshot already_merged = metal_uma_compose_scoped_kv_free_pending(
            scoped, uma_pf, /*active_reclaim_on=*/true, /*now_ms=*/60070, size_t(512) * MiB, raw_base, vm);
        CHECK(already_merged.freed_bytes == 2 * slot_256k + size_t(512) * MiB);

        // When disabled (!active_reclaim_on), never pulls from uma_pf.
        const MetalPendingFreeSnapshot disabled_scoped = metal_uma_compose_scoped_kv_free_pending(
            empty_scoped, uma_pf, /*active_reclaim_on=*/false, /*now_ms=*/60070, slot_256k, raw_base, vm);
        CHECK(disabled_scoped.freed_bytes == slot_256k);
    }

    // (f) ensure_vram_for_kv() -> N x metal_cover(): ensure_vram_for_kv(1024 MiB) does NOT pre-deduct `more`
    //     (it performs admission/reclaim only, zero allocation); 8 subsequent metal_cover(net_delta=66 MiB)
    //     calls deduct exactly 8 * 66 = 528 MiB with zero false KvFull during XNU counter lag.
    {
        constexpr size_t ensure_more = size_t(1024) * MiB;
        constexpr size_t slot_delta = size_t(66) * MiB;
        constexpr size_t reclaimed_1slot = size_t(2170) * MiB;  // ~2.12 GiB
        // Raw avail is 500 MiB below reserve; after 2170 MiB reclaim -> 1670 MiB above reserve (> 1024 MiB).
        const uint64_t tight_raw = uint64_t(reserve) - 500 * MiB;
        MetalUmaPendingFree pf{};

        // 1. ensure_vram_for_kv(1024 MiB) frees 2170 MiB and records alloc_bytes = 0 (no pre-deduction!).
        metal_uma_pending_record(pf, /*now_ms=*/70000, reclaimed_1slot, tight_raw, vm);
        CHECK(pf.snap.freed_bytes == reclaimed_1slot);
        const auto after_ensure = metal_uma_pending_resolve_avail(tight_raw, ram, 0, vm, pf, /*now_ms=*/70010);
        CHECK(after_ensure.has_value() && *after_ensure >= uint64_t(reserve) + ensure_more);

        // 2. 8 consecutive per-slot metal_cover() calls each migrate net_delta = 66 MiB (528 MiB total):
        //    every slot stays admitted above reserve + 66 MiB (0 KvFull), leaving exact 2170 - 528 = 1642 MiB credit.
        for (int slot = 0; slot < 8; ++slot) {
            const uint64_t t = 70020 + uint64_t(slot) * 10;
            const auto eff = metal_uma_pending_resolve_avail(tight_raw, ram, 0, vm, pf, t);
            CHECK(eff.has_value());
            const size_t room = *eff > reserve ? size_t(*eff - reserve) : 0;
            CHECK(room >= slot_delta);  // 0 KvFull!
            metal_uma_pending_consume(pf, t, slot_delta);
        }
        CHECK(pf.has_pending());
        CHECK(pf.snap.freed_bytes == reclaimed_1slot - 8 * slot_delta);  // 2170 - 528 = 1642 MiB exact
    }
}

void test_baseline_slow_creep_and_reset() {
    constexpr uint64_t ram = 256 * GiB;
    const size_t reserve = metal_uma_highram_host_reserve_bytes(ram, true);
    MetalUmaReclaimBaseline base{};
    MetalVmSample vm{};
    vm.valid = true;
    vm.swap_used_bytes = 24 * GiB;
    vm.swapout_bytes = 10 * GiB;
    vm.compressor_bytes = 30 * GiB;
    vm.pressure_level = kMetalVmPressureNormal;
    metal_uma_baseline_observe(base, vm);

    // Downward movement tightens the low-water baseline.
    vm.swap_used_bytes = 23 * GiB;
    metal_uma_baseline_observe(base, vm);
    CHECK(base.swap_used_bytes == 23 * GiB);

    // Slow +1 MiB/step swapout creep accumulates across calls until crossing > 4 MiB on step 5 (+5 MiB).
    for (int step = 1; step <= 4; ++step) {
        vm.swapout_bytes += 1 * MiB;
        metal_uma_baseline_observe(base, vm);
        const MetalUmaReclaimInput in = make_metal_uma_reclaim_input(ram, 90 * GiB, reserve, 0, vm, base, true);
        CHECK(!metal_uma_pressure_early_warning(in));
    }
    vm.swapout_bytes += 1 * MiB;  // +5 MiB total > 4 MiB
    metal_uma_baseline_observe(base, vm);
    const MetalUmaReclaimInput fired = make_metal_uma_reclaim_input(ram, 90 * GiB, reserve, 0, vm, base, true);
    CHECK(metal_uma_pressure_early_warning(fired));
    CHECK(metal_uma_post_finish_reclaim_need_bytes(fired) == kMetalUmaPostFinishMinReclaimBytes);

    // Reset after reclaim clears warning until another > 4 MiB jump occurs.
    metal_uma_baseline_reset(base, vm);
    const MetalUmaReclaimInput after = make_metal_uma_reclaim_input(ram, 90 * GiB, reserve, 0, vm, base, true);
    CHECK(!metal_uma_pressure_early_warning(after));
    CHECK(metal_uma_post_finish_reclaim_need_bytes(after) == 0);
}

void test_post_finish_orchestration_helper() {
    struct MockSlot {
        int seq = -1;
        bool active = false;
        uint64_t bco_lock_gen = 0;
    };
    struct MockEngine {
        bool active_on = true;
        size_t need = 0;
        bool early_warn = false;
        int note_calls = 0;
        size_t last_noted_freed = 0;
        bool last_noted_sync = false;
        bool metal_uma_active_kv_reclaim_on() const noexcept { return active_on; }
        size_t metal_uma_post_finish_reclaim_need(bool* ew) {
            if (ew) *ew = early_warn;
            return need;
        }
        void metal_uma_note_reclaim(size_t freed, bool sync_mem) {
            ++note_calls;
            last_noted_freed = freed;
            last_noted_sync = sync_mem;
        }
    };
    struct MockConvs {
        bool multi_gpu = true;
        size_t return_freed = 0;
        bool throw_err = false;
        int evict_calls = 0;
        size_t last_need = 0;
        int last_protect = -1;
        bool last_release_kv = false;
        bool last_allow_park = true;
        std::vector<int> last_extra;
        bool multi_gpu_enabled() const noexcept { return multi_gpu; }
        size_t evict_idle_gpu_for_vram(size_t need, int protect_seq, bool release_kv, bool allow_park,
                                       const int* extra, int n_extra) {
            ++evict_calls;
            last_need = need;
            last_protect = protect_seq;
            last_release_kv = release_kv;
            last_allow_park = allow_park;
            last_extra.assign(extra, extra + n_extra);
            if (throw_err) throw std::runtime_error("mock error");
            return return_freed;
        }
    };

    std::vector<MockSlot> slots = {
        {1, true, 0},    // active decode slot -> protected
        {2, false, 7},   // pending bcok slot -> protected
        {3, false, 0},   // idle finished slot -> NOT in extra_protect
        {-1, true, 0},   // invalid seq -> ignored
    };
    int err_calls = 0;
    auto on_err = [&](const std::exception&) { ++err_calls; };

    // 1. Disabled engine -> zero calls.
    {
        MockEngine eng;
        eng.active_on = false;
        eng.need = size_t(2) * GiB;
        MockConvs convs;
        CHECK(metal_uma_try_post_finish_reclaim(eng, convs, 5, slots, on_err) == 0);
        CHECK(convs.evict_calls == 0 && eng.note_calls == 0);
    }
    // 2. Warm RAM (need == 0) -> zero eviction, zero note_reclaim.
    {
        MockEngine eng;
        eng.need = 0;
        MockConvs convs;
        CHECK(metal_uma_try_post_finish_reclaim(eng, convs, 5, slots, on_err) == 0);
        CHECK(convs.evict_calls == 0 && eng.note_calls == 0);
    }
    // 3. Pressure active -> evicts with release_kv=true, allow_park_to_ram=false, protects prefill_seq + active/bcok.
    {
        MockEngine eng;
        eng.need = size_t(2) * GiB;
        MockConvs convs;
        convs.return_freed = size_t(2170) * MiB;
        const size_t freed = metal_uma_try_post_finish_reclaim(eng, convs, /*protect_seq=*/5, slots, on_err);
        CHECK(freed == size_t(2170) * MiB);
        CHECK(convs.evict_calls == 1 && convs.last_need == size_t(2) * GiB && convs.last_protect == 5);
        CHECK(convs.last_release_kv && !convs.last_allow_park);
        CHECK(convs.last_extra.size() == 2 && convs.last_extra[0] == 1 && convs.last_extra[1] == 2);
        CHECK(eng.note_calls == 1 && eng.last_noted_freed == size_t(2170) * MiB && eng.last_noted_sync);
    }
    // 4. Early warning with 0 victims freed still resets baseline (without sync) so stale spike cannot linger.
    {
        MockEngine eng;
        eng.need = size_t(2) * GiB;
        eng.early_warn = true;
        MockConvs convs;
        convs.return_freed = 0;
        CHECK(metal_uma_try_post_finish_reclaim(eng, convs, -1, slots, on_err) == 0);
        CHECK(eng.note_calls == 1 && eng.last_noted_freed == 0 && !eng.last_noted_sync);
    }
    // 5. Non-fatal exception in evict is routed to on_error cleanly.
    {
        MockEngine eng;
        eng.need = size_t(2) * GiB;
        MockConvs convs;
        convs.throw_err = true;
        err_calls = 0;
        CHECK(metal_uma_try_post_finish_reclaim(eng, convs, -1, slots, on_err) == 0);
        CHECK(err_calls == 1 && eng.note_calls == 0);
    }
    // 6. Micro-wave staged slot (ul_wave_staged=true, active=false, bco_lock_gen=0, seq>=0) is protected.
    {
        struct MockWaveSlot {
            int seq = -1;
            bool active = false;
            uint64_t bco_lock_gen = 0;
            bool ul_wave_staged = false;
        };
        std::vector<MockWaveSlot> wslots = {
            {1, true,  0, false},  // active decode -> protected
            {2, false, 9, false},  // pending bcok -> protected
            {4, false, 0, true},   // staged UL wave -> protected
            {6, false, 0, false},  // idle finished -> NOT protected
            {-1, false, 0, true},  // invalid seq -> ignored
        };
        MockEngine eng;
        eng.need = size_t(2) * GiB;
        MockConvs convs;
        convs.return_freed = size_t(2170) * MiB;
        const size_t freed = metal_uma_try_post_finish_reclaim(eng, convs, /*protect_seq=*/5, wslots, on_err);
        CHECK(freed == size_t(2170) * MiB);
        CHECK(convs.last_extra.size() == 3 &&
              convs.last_extra[0] == 1 && convs.last_extra[1] == 2 && convs.last_extra[2] == 4);
    }
}

void test_64x256k_s0_and_warm_multiturn_simulations() {
    // Simulation A: Shared 256 GiB host (126 GiB free after bystanders, 22 GiB model -> 104 GiB free for KV),
    // 64 requests x 256K S0 (2.12 GiB/slot) at C=16 concurrent slots.
    // Must complete 64/64 while keeping available RAM strictly >= 20.48 GiB reserve (zero XNU swap).
    constexpr uint64_t ram = 256 * GiB;
    const size_t reserve = metal_uma_highram_host_reserve_bytes(ram, true);  // 20.48 GiB
    constexpr uint64_t slot_kv = 2170 * MiB;                                 // ~2.12 GiB
    uint64_t avail = 104 * GiB;
    uint64_t min_avail = avail;
    int active_slots = 0;
    int idle_slots = 0;
    int evicted_total = 0;
    MetalVmSample vm{};
    vm.valid = true;
    vm.swap_used_bytes = 25364 * MiB;
    vm.pressure_level = kMetalVmPressureNormal;
    MetalUmaReclaimBaseline base{};
    metal_uma_baseline_observe(base, vm);

    for (int req = 0; req < 64; ++req) {
        // Pre-growth admission in metal_cover(): reclaim idle slots if needed before dmalloc().
        const MetalUmaReclaimInput cover_in =
            make_metal_uma_reclaim_input(ram, avail, reserve, size_t(slot_kv), vm, base, true);
        const size_t cover_need = metal_uma_pressure_reclaim_need_bytes(cover_in);
        size_t cover_freed = 0;
        while (cover_freed < cover_need && idle_slots > 0) {
            --idle_slots;
            avail += slot_kv;
            cover_freed += size_t(slot_kv);
            ++evicted_total;
        }
        CHECK(avail >= uint64_t(reserve) + slot_kv);
        avail -= slot_kv;
        ++active_slots;
        if (avail < min_avail) min_avail = avail;

        // Maintain concurrency C=16: finish oldest active slot once wave reaches 16.
        if (active_slots >= 16 || req == 63) {
            --active_slots;
            ++idle_slots;
            const MetalUmaReclaimInput fin_in =
                make_metal_uma_reclaim_input(ram, avail, reserve, 0, vm, base, true);
            const size_t fin_need = metal_uma_post_finish_reclaim_need_bytes(fin_in);
            size_t fin_freed = 0;
            while (fin_freed < fin_need && idle_slots > 0) {
                --idle_slots;
                avail += slot_kv;
                fin_freed += size_t(slot_kv);
                ++evicted_total;
            }
        }
    }
    CHECK(min_avail >= uint64_t(reserve));
    CHECK(evicted_total > 0);

    // Simulation B: 16x32K warm multi-turn workload on the same 256 GiB shared host (~270 MiB/slot):
    // avail stays ~99 GiB >> 35.84 GiB -> strictly 0 evictions across all 16 conversations!
    uint64_t warm_avail = 104 * GiB;
    int warm_evictions = 0;
    for (int req = 0; req < 16; ++req) {
        const size_t s32 = size_t(270) * MiB;
        const MetalUmaReclaimInput cin = make_metal_uma_reclaim_input(ram, warm_avail, reserve, s32, vm, base, true);
        if (metal_uma_pressure_reclaim_need_bytes(cin) > 0) ++warm_evictions;
        warm_avail -= s32;
        const MetalUmaReclaimInput fin = make_metal_uma_reclaim_input(ram, warm_avail, reserve, 0, vm, base, true);
        if (metal_uma_post_finish_reclaim_need_bytes(fin) > 0) ++warm_evictions;
    }
    CHECK(warm_evictions == 0);
}

}  // namespace

int main() {
    test_highram_host_reserve_whitelist();
    test_disabled_always_returns_zero();
    test_static_historical_swap_no_false_eviction();
    test_pressure_and_headroom_reclaim_triggers();
    test_post_finish_watermark_and_xnu_lag_credit();
    test_closed_loop_pending_free_ttl_reanchor_and_unclamped_admission();
    test_baseline_slow_creep_and_reset();
    test_post_finish_orchestration_helper();
    test_64x256k_s0_and_warm_multiturn_simulations();
    if (g_failed != 0) {
        std::fprintf(stderr, "metal_uma_reclaim_test: %d/%d checks failed\n", g_failed, g_checks);
        return 1;
    }
    std::printf("metal_uma_reclaim_test: OK (%d checks)\n", g_checks);
    return 0;
}
