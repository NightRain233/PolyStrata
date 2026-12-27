#include "metal_balanced_budget.hpp"

#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>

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

// Reproduces the exact 24 GiB balanced Metal lifecycle observed on hardware:
//   1. Initial load under --vram-reserve-mib 512 (calm swap ~6.0 GiB -> 11028 MiB working-set cap)
//   2. Elastic vision up: VRAM 1536 (+1024 MiB) + post-cache audit (+144 MiB -> 1680 MiB reserve)
//      immediately after cudaFree(exp_) while XNU VM counters still lag (wired+comp = 72.4% > 65%)
//   3. Steady-state multi-image generation while the external vision encoder holds ~782 MiB
//   4. Idle vision teardown: bare VRAM / VRAM 512 restoring the expert cache back toward baseline
void test_24gib_elastic_vision_full_lifecycle() {
    constexpr uint64_t total_24g = 24 * GiB;
    constexpr size_t metal_rec_max = size_t(18) * GiB;      // 75% of 24 GiB unified memory
    constexpr size_t load_non_cache = size_t(2733 + 76) * MiB;
    constexpr size_t steady_metal_non_cache = size_t(3306) * MiB;
    constexpr size_t steady_host_own = size_t(76) * MiB;
    constexpr size_t steady_non_cache = steady_metal_non_cache + steady_host_own; // 3382 MiB
    constexpr int startup_reserve_mib = 512;
    constexpr int elastic_vram_mib = 1536;
    constexpr size_t post_cache_audit = size_t(144) * MiB;

    // 1. Initial load (--vram-reserve-mib 512, calm swap ~5.95 GiB): cap = 11028 MiB, host reserve = 3072 MiB.
    const size_t base_host_res = metal_host_reserve_for_ram_calc(total_24g);
    CHECK(base_host_res == size_t(3072) * MiB);
    const size_t ext_load = metal_external_reserve_bytes_calc(startup_reserve_mib, startup_reserve_mib);
    CHECK(ext_load == 0);
    const size_t cap_load = metal_small_ram_cap_for_calc(total_24g, 6094 * MiB, /*swap_growing=*/false);
    CHECK((cap_load >> 20) == 11028);
    const size_t eff_cap_load = metal_effective_small_cap_calc(cap_load, ext_load);
    CHECK(eff_cap_load == cap_load);
    const size_t load_headroom = eff_cap_load - load_non_cache;
    CHECK((load_headroom >> 20) == 8219 || (load_headroom >> 20) == 8218);

    // 2a. VRAM 1536 (Cycle 1: 6000 MiB cache freed, XNU VM lags completely with wired=11915, comp=5887 -> w+c=72.4%).
    // Previously: host_reserve inflated to 4096 MiB and freed cache was forgotten -> 2974 - 4096 = 0 MiB (0 experts!).
    const size_t ext_up = metal_external_reserve_bytes_calc(elastic_vram_mib, startup_reserve_mib);
    CHECK(ext_up == size_t(1024) * MiB);
    const MetalVmSample stale_c1_vm{11915 * MiB, 5887 * MiB, 2974 * MiB, 4462 * MiB, true};
    const MetalPendingFreeSnapshot pending_c1{size_t(6000) * MiB, 2974 * MiB, stale_c1_vm};
    const auto avail_c1 = metal_avail_with_pending_free_calc(
        2974 * MiB, total_24g, total_24g, stale_c1_vm, /*use_small_ram_vm=*/true, pending_c1);
    CHECK(avail_c1.has_value());
    const size_t cap_c1 = metal_small_ram_cap_for_calc(total_24g, stale_c1_vm.swap_used_bytes, false);
    const size_t eff_cap_c1 = metal_effective_small_cap_calc(cap_c1, ext_up);
    const size_t hres_c1 = metal_effective_host_reserve_calc(base_host_res, ext_up, cap_c1, /*for_runtime_mind=*/false);
    CHECK(hres_c1 == size_t(3072) * MiB); // <= 24 GiB must NOT double-deduct ext on host_reserve
    const size_t host_room_c1 = *avail_c1 > hres_c1 ? size_t(*avail_c1 - hres_c1) : 0;
    const size_t cap_room_c1 = eff_cap_c1 - steady_non_cache;
    const size_t metal_free_after_free = metal_rec_max - steady_metal_non_cache; // 15126 MiB
    const size_t vram_room_c1 = metal_free_after_free - ((size_t(elastic_vram_mib) << 20) + post_cache_audit);
    const size_t arena_c1 = std::min({vram_room_c1, host_room_c1, cap_room_c1});
    CHECK(arena_c1 >= size_t(5800) * MiB); // keeps ~5,000+ experts instead of dropping to 0!

    // 2b. VRAM 1536 (Cycle 2: full 7460 MiB / 6141 experts freed, XNU VM lags completely with wired=12127, comp=5299).
    // Shrinks by ONLY ~1024 MiB (keeping ~6.4-6.6 GiB resident), NEVER 0!
    const MetalVmSample stale_c2_vm{12127 * MiB, 5299 * MiB, 2974 * MiB, 5149 * MiB, true};
    const MetalPendingFreeSnapshot pending_c2{size_t(7460) * MiB, 2974 * MiB, stale_c2_vm};
    const auto avail_c2 = metal_avail_with_pending_free_calc(
        2974 * MiB, total_24g, total_24g, stale_c2_vm, /*use_small_ram_vm=*/true, pending_c2);
    CHECK(avail_c2.has_value());
    const size_t cap_c2 = metal_small_ram_cap_for_calc(total_24g, stale_c2_vm.swap_used_bytes, false);
    const size_t eff_cap_c2 = metal_effective_small_cap_calc(cap_c2, ext_up);
    const size_t host_room_c2 = *avail_c2 > hres_c1 ? size_t(*avail_c2 - hres_c1) : 0;
    const size_t cap_room_c2 = eff_cap_c2 - steady_non_cache;
    const size_t arena_c2 = std::min({vram_room_c1, host_room_c2, cap_room_c2});
    CHECK(arena_c2 == cap_room_c2);
    CHECK(arena_c2 >= size_t(6500) * MiB && arena_c2 <= size_t(7100) * MiB);

    // 3. Steady-state continuous vision workload while external vision encoder holds ~782 MiB.
    // Even after refill cushion (-256 MiB) and with wired+comp temporarily > 65% (file-backed fallback ~2750 MiB),
    // metal_evaluate_mind_calc MUST NOT shrink or grow-oscillate!
    const size_t held_steady = arena_c2 - kMetalRefillCushionBytes;
    const MetalVmSample steady_wired_vm{12600 * MiB, 4200 * MiB, 2800 * MiB, 5149 * MiB, true};
    const auto steady_host = metal_small_ram_avail_from_vm_calc(
        2750 * MiB, total_24g, steady_wired_vm.wired_bytes, steady_wired_vm.reclaimable_bytes,
        steady_wired_vm.compressor_bytes, steady_wired_vm.swap_used_bytes);
    CHECK(steady_host.has_value() && *steady_host == 2750 * MiB);

    MetalMindInput steady_in{};
    steady_in.free_vram_bytes = metal_rec_max - (steady_metal_non_cache + held_steady);
    steady_in.reserve_bytes = size_t(elastic_vram_mib) << 20;
    steady_in.external_reserve_bytes = ext_up;
    steady_in.base_host_reserve_bytes = base_host_res;
    steady_in.total_ram_bytes = total_24g;
    steady_in.vm = steady_wired_vm;
    steady_in.host_avail_bytes = steady_host;
    steady_in.held_cache_bytes = held_steady;
    steady_in.metal_allocated_bytes = steady_metal_non_cache + held_steady;
    steady_in.host_footprint_bytes = steady_host_own;
    steady_in.allow_grow = true;
    steady_in.swap_growing = false;

    const MetalMindResult steady_between = metal_evaluate_mind_calc(steady_in);
    CHECK(steady_between.host_reserve_bytes == size_t(3072) * MiB);
    CHECK(steady_between.action == MetalMindAction::None);

    // Mid-generation check (allow_grow=false, mid_gen=true):
    //   a) Must NEVER grow mid-generation even if cache is severely underfilled and RAM is plentiful.
    MetalMindInput midgen_under = steady_in;
    midgen_under.allow_grow = false;
    midgen_under.mid_gen = true;
    midgen_under.held_cache_bytes = size_t(3000) * MiB;
    midgen_under.metal_allocated_bytes = steady_metal_non_cache + midgen_under.held_cache_bytes;
    midgen_under.free_vram_bytes = metal_rec_max - midgen_under.metal_allocated_bytes;
    midgen_under.vm = {3200 * MiB, 3000 * MiB, 9000 * MiB, 1000 * MiB, true};
    midgen_under.host_avail_bytes = 9000 * MiB;
    midgen_under.growth_samples = 1;
    const MetalMindResult midgen_no_grow = metal_evaluate_mind_calc(midgen_under);
    CHECK(midgen_no_grow.action == MetalMindAction::None);
    CHECK(midgen_no_grow.next_growth_samples == 1);

    // Missing VM counters or excessive wired memory must block growth even with ample host headroom.
    MetalMindInput unsafe = midgen_under;
    unsafe.allow_grow = true;
    unsafe.mid_gen = false;
    unsafe.vm.pressure_level = 1;
    unsafe.vm.valid = false;
    CHECK(metal_evaluate_mind_calc(unsafe).action == MetalMindAction::None);
    unsafe.vm.valid = true;
    unsafe.vm.wired_bytes = 14 * GiB;
    unsafe.vm.compressor_bytes = 0;
    CHECK(metal_evaluate_mind_calc(unsafe).action == MetalMindAction::None);

    //   b) Defer a nonzero trim during mid-generation (mid_gen=true) unless XNU reports CRITICAL pressure.
    MetalMindInput midgen_spike = steady_in;
    midgen_spike.allow_grow = false;
    midgen_spike.mid_gen = true;
    midgen_spike.host_avail_bytes = 2000 * MiB; // 1072 MiB below reserve
    for (uint32_t pressure : {0u, 1u, 2u}) {
        midgen_spike.vm.pressure_level = pressure;
        const MetalMindResult r = metal_evaluate_mind_calc(midgen_spike);
        CHECK(r.action == MetalMindAction::None && std::strcmp(r.reason, "defer-midgen") == 0);
    }
    midgen_spike.vm.pressure_level = 4;
    CHECK(metal_evaluate_mind_calc(midgen_spike).action == MetalMindAction::Shrink);
    midgen_spike.vm.pressure_level = 2;
    midgen_spike.mid_gen = false;
    midgen_spike.allow_grow = false; // request boundary with allow_grow=false MUST still shrink!
    const MetalMindResult at_boundary = metal_evaluate_mind_calc(midgen_spike);
    CHECK(at_boundary.action == MetalMindAction::Shrink);
    CHECK(at_boundary.target_bytes == held_steady - size_t(1072) * MiB);

    // Hard target == 0 shrinks immediately even during mid-generation.
    MetalMindInput midgen_zero = midgen_spike;
    midgen_zero.allow_grow = false;
    midgen_zero.mid_gen = true;
    midgen_zero.held_cache_bytes = size_t(400) * MiB;
    midgen_zero.metal_allocated_bytes = steady_metal_non_cache + midgen_zero.held_cache_bytes;
    midgen_zero.host_avail_bytes = 0;
    const MetalMindResult midgen_emerg = metal_evaluate_mind_calc(midgen_zero);
    CHECK(midgen_emerg.action == MetalMindAction::Shrink && midgen_emerg.target_bytes == 0);

    // 4. Idle vision teardown (bare VRAM / VRAM 512): ext returns to 0 and lagging XNU VM credits freed 6.35 GiB cache,
    //    restoring cleanly back toward ~7.5+ GiB baseline in ONE resize (never crippled at 2.68 GiB!).
    const size_t ext_down = metal_external_reserve_bytes_calc(startup_reserve_mib, startup_reserve_mib);
    CHECK(ext_down == 0);
    const MetalVmSample stale_down_vm{11200 * MiB, 4600 * MiB, 5200 * MiB, 4446 * MiB, true};
    const MetalPendingFreeSnapshot pending_down{held_steady, 2800 * MiB, stale_down_vm};
    const auto avail_down = metal_avail_with_pending_free_calc(
        2800 * MiB, total_24g, total_24g, stale_down_vm, /*use_small_ram_vm=*/true, pending_down);
    CHECK(avail_down.has_value());
    const size_t cap_down = metal_small_ram_cap_for_calc(total_24g, stale_down_vm.swap_used_bytes, false);
    const size_t eff_cap_down = metal_effective_small_cap_calc(cap_down, ext_down);
    const size_t host_room_down = *avail_down > base_host_res ? size_t(*avail_down - base_host_res) : 0;
    const size_t cap_room_down = eff_cap_down - steady_non_cache;
    const size_t restored_arena = std::min(host_room_down, cap_room_down);
    CHECK(restored_arena >= size_t(7500) * MiB); // restores full baseline instead of crippling to 2741 MiB!
}

void test_pending_free_partial_and_full_reclaim() {
    constexpr uint64_t total_24g = 24 * GiB;
    const MetalVmSample pre_vm{12000 * MiB, 5000 * MiB, 3000 * MiB, 4500 * MiB, true};
    const MetalPendingFreeSnapshot pending{size_t(6000) * MiB, 3000 * MiB, pre_vm};

    // No reclaim yet -> full 6000 MiB credited.
    CHECK(metal_unreclaimed_free_bytes_calc(pending, 3000 * MiB, pre_vm) == 6000 * MiB);

    // XNU already reclaimed 3500 MiB (wired dropped 3500 MiB, reclaimable rose 3500 MiB) -> only 2500 MiB credited.
    const MetalVmSample half_vm{8500 * MiB, 5000 * MiB, 6500 * MiB, 4500 * MiB, true};
    CHECK(metal_unreclaimed_free_bytes_calc(pending, 4000 * MiB, half_vm) == 2500 * MiB);

    // XNU already reclaimed all 6000+ MiB -> 0 credited (never double-counts!).
    const MetalVmSample full_vm{5500 * MiB, 5000 * MiB, 9200 * MiB, 4500 * MiB, true};
    CHECK(metal_unreclaimed_free_bytes_calc(pending, 9000 * MiB, full_vm) == 0);

    // Result never exceeds cap_ram (cgroup or total_ram).
    const MetalPendingFreeSnapshot pending_high{size_t(6000) * MiB, 20 * GiB, pre_vm};
    const auto capped = metal_avail_with_pending_free_calc(
        20 * GiB, total_24g, total_24g, pre_vm, /*use_small_ram_vm=*/false, pending_high);
    CHECK(capped.has_value() && *capped == total_24g);
}

void test_16gib_and_above_24gib_host_reserve_rules() {
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr uint64_t total_36g = 36 * GiB;
    const size_t ext = size_t(1024) * MiB;

    // 16 GiB: small_cap != SIZE_MAX -> small_cap shrinks by 1024 MiB, host_reserve stays 1536 MiB everywhere.
    const size_t cap16 = metal_small_ram_cap_for_calc(total_16g, 0, false);
    const size_t hres16 = metal_host_reserve_for_ram_calc(total_16g);
    CHECK(hres16 == size_t(1536) * MiB);
    CHECK(metal_effective_small_cap_calc(cap16, ext) == cap16 - ext);
    CHECK(metal_effective_host_reserve_calc(hres16, ext, cap16, /*for_runtime_mind=*/false) == hres16);
    CHECK(metal_effective_host_reserve_calc(hres16, ext, cap16, /*for_runtime_mind=*/true) == hres16);

    // 36 GiB (> 24 GiB): small_cap == SIZE_MAX -> pre-launch sizing reserves base + ext (5 GiB),
    // runtime metal_mind_memory keeps base (4 GiB) so resident vision encoder is not double-deducted.
    const size_t cap36 = metal_small_ram_cap_for_calc(total_36g, 0, false);
    const size_t hres36 = metal_host_reserve_for_ram_calc(total_36g);
    CHECK(cap36 == SIZE_MAX && hres36 == size_t(4) * GiB);
    CHECK(metal_effective_small_cap_calc(cap36, ext) == SIZE_MAX);
    CHECK(metal_effective_host_reserve_calc(hres36, ext, cap36, /*for_runtime_mind=*/false) == hres36 + ext);
    CHECK(metal_effective_host_reserve_calc(hres36, ext, cap36, /*for_runtime_mind=*/true) == hres36);
}

void test_24gib_m4_oscillation_replay() {
    constexpr uint64_t total_24g = 24 * GiB;
    constexpr size_t metal_rec_max = size_t(18) * GiB;
    constexpr size_t non_cache_metal = size_t(3600) * MiB;
    constexpr size_t host_own = size_t(128) * MiB;
    constexpr size_t base_host_res = size_t(3072) * MiB;

    // 24 GiB M4 at calm 5.5 GiB swap (pressure = WARN(2)): cap = 11796 - 768 = 11028 MiB -> cap_target ~7300 MiB.
    const size_t cap_calm = metal_small_ram_cap_for_calc(total_24g, 5632 * MiB, /*swap_growing=*/false, 2);
    const size_t cap_mild_grow = metal_small_ram_cap_for_calc(total_24g, 5664 * MiB, /*swap_growing=*/true, 2, false);
    CHECK(cap_calm > cap_mild_grow);
    // Smooth swap_growing trim drops cap by only 256 MiB (inside 512 MiB deadband), NOT a 1.25 GiB cliff!
    CHECK(cap_calm - cap_mild_grow <= size_t(256) * MiB);

    // Start at held = 5849 MiB (observed pre-grow state on 24 GiB M4).
    MetalMindInput in{};
    in.held_cache_bytes = size_t(5849) * MiB;
    in.metal_allocated_bytes = non_cache_metal + in.held_cache_bytes;
    in.free_vram_bytes = metal_rec_max - in.metal_allocated_bytes;
    in.reserve_bytes = size_t(512) * MiB;
    in.base_host_reserve_bytes = base_host_res;
    in.total_ram_bytes = total_24g;
    in.vm = {6000 * MiB, 4000 * MiB, 8500 * MiB, 5632 * MiB, true, 2, 100 * MiB};
    in.host_avail_bytes = 8500 * MiB;
    in.host_footprint_bytes = host_own;
    in.allow_grow = true;
    in.growth_samples = 0;

    // 1st calm sample arms confirmation only.
    const MetalMindResult s1 = metal_evaluate_mind_calc(in);
    CHECK(s1.action == MetalMindAction::None && s1.next_growth_samples == 1);

    // 2nd calm sample grows with >= 512 MiB headroom below cap_target and <= 1 GiB step.
    in.growth_samples = s1.next_growth_samples;
    in.growth_sample_due = true;
    const MetalMindResult s2 = metal_evaluate_mind_calc(in);
    CHECK(s2.action == MetalMindAction::Grow);
    CHECK(s2.target_bytes <= s2.cap_target - kMetalGrowHeadroomBytes);
    CHECK(s2.target_bytes <= in.held_cache_bytes + kMetalMaxGrowStepBytes);

    // Replay 32 MiB swap_growing jitter immediately after grow (both with and without shrink_cooldown):
    // ZERO grow->shrink oscillation!
    const size_t post_grow_held = s2.target_bytes;
    for (bool cd : {true, false}) {
        MetalMindInput jitter = in;
        jitter.held_cache_bytes = post_grow_held;
        jitter.metal_allocated_bytes = non_cache_metal + post_grow_held;
        jitter.free_vram_bytes = metal_rec_max - jitter.metal_allocated_bytes;
        jitter.vm.swap_used_bytes = 5664 * MiB; // +32 MiB jitter
        jitter.swap_growing = true;
        jitter.severe_swap_thrash = false;
        jitter.shrink_cooldown = cd;
        jitter.growth_samples = 0;
        const MetalMindResult r = metal_evaluate_mind_calc(jitter);
        CHECK(r.action == MetalMindAction::None);
    }
}

void test_grow_headroom_and_damped_step() {
    constexpr uint64_t total_24g = 24 * GiB;
    constexpr size_t metal_rec_max = size_t(18) * GiB;
    constexpr size_t non_cache = size_t(3000) * MiB;
    const size_t cap24 = metal_small_ram_cap_for_calc(total_24g, 0, false, 1);
    const size_t cap_target = cap24 - non_cache;

    auto make_in = [&](size_t held) {
        MetalMindInput in{};
        in.held_cache_bytes = held;
        in.metal_allocated_bytes = non_cache + held;
        in.free_vram_bytes = metal_rec_max - in.metal_allocated_bytes;
        in.reserve_bytes = size_t(512) * MiB;
        in.base_host_reserve_bytes = size_t(3072) * MiB;
        in.total_ram_bytes = total_24g;
        in.vm = {4000 * MiB, 2000 * MiB, 14 * GiB, 0, true, 1, 0};
        in.host_avail_bytes = 14 * GiB;
        in.allow_grow = true;
        in.growth_samples = 1;
        in.growth_sample_due = true;
        return in;
    };

    // Gap of 850 MiB (< 512 MiB headroom + 512 MiB growth margin = 1024 MiB) must NOT grow.
    const MetalMindResult too_close = metal_evaluate_mind_calc(make_in(cap_target - size_t(850) * MiB));
    CHECK(too_close.action == MetalMindAction::None);

    // Exact 1024 MiB gap grows by 512 MiB, leaving exactly 512 MiB headroom below cap_target.
    const size_t held_1g = cap_target - size_t(1024) * MiB;
    const MetalMindResult exact_1g = metal_evaluate_mind_calc(make_in(held_1g));
    CHECK(exact_1g.action == MetalMindAction::Grow);
    CHECK(exact_1g.target_bytes == cap_target - kMetalGrowHeadroomBytes);
    CHECK(exact_1g.target_bytes - held_1g == kMetalGrowthMarginBytes);

    // Large 3 GiB gap is damped to a single 1 GiB step (kMetalMaxGrowStepBytes).
    const size_t held_3g = cap_target - size_t(3072) * MiB;
    const MetalMindResult damped = metal_evaluate_mind_calc(make_in(held_3g));
    CHECK(damped.action == MetalMindAction::Grow);
    CHECK(damped.target_bytes == held_3g + kMetalMaxGrowStepBytes);
    CHECK(cap_target - damped.target_bytes >= kMetalGrowHeadroomBytes);
}

void test_small_ram_never_bypasses_2sample_confirmation() {
    for (uint64_t total_ram : {16 * GiB, 24 * GiB}) {
        MetalMindInput in{};
        in.held_cache_bytes = size_t(1024) * MiB;
        in.metal_allocated_bytes = size_t(3000) * MiB;
        in.free_vram_bytes = size_t(10) * GiB;
        in.reserve_bytes = size_t(256) * MiB;
        in.base_host_reserve_bytes = metal_host_reserve_for_ram_calc(total_ram);
        in.total_ram_bytes = total_ram;
        in.vm = {2000 * MiB, 1000 * MiB, 10 * GiB, 0, true, 1, 0};
        in.host_avail_bytes = 10 * GiB;
        in.allow_grow = true;
        in.growth_samples = 0;
        in.growth_sample_due = true;

        // Even with 0 swap and >= 3 GiB gap, <= 24 GiB MUST NOT bypass 2-sample confirmation.
        const MetalMindResult r1 = metal_evaluate_mind_calc(in);
        CHECK(r1.action == MetalMindAction::None && r1.next_growth_samples == 1);

        in.growth_samples = 1;
        in.growth_sample_due = false;
        const MetalMindResult r_early = metal_evaluate_mind_calc(in);
        CHECK(r_early.action == MetalMindAction::None && r_early.next_growth_samples == 1);

        in.growth_sample_due = true;
        const MetalMindResult r2 = metal_evaluate_mind_calc(in);
        CHECK(r2.action == MetalMindAction::Grow);
        CHECK(r2.target_bytes == in.held_cache_bytes + kMetalMaxGrowStepBytes);
    }

    // > 24 GiB (36 GiB, eff_small_cap == SIZE_MAX) STILL permits 1-sample severe_underfill, damped to 1 GiB step.
    MetalMindInput big{};
    big.held_cache_bytes = size_t(2048) * MiB;
    big.free_vram_bytes = size_t(16) * GiB;
    big.reserve_bytes = size_t(512) * MiB;
    big.base_host_reserve_bytes = size_t(4) * GiB;
    big.total_ram_bytes = 36 * GiB;
    big.vm = {4 * GiB, 2 * GiB, 20 * GiB, 0, true, 1, 0};
    big.host_avail_bytes = 20 * GiB;
    big.allow_grow = true;
    big.growth_samples = 0;
    const MetalMindResult rb = metal_evaluate_mind_calc(big);
    CHECK(rb.action == MetalMindAction::Grow);
    CHECK(rb.target_bytes == big.held_cache_bytes + kMetalMaxGrowStepBytes);
}

void test_grow_shrink_cooldown_and_oom_invariants() {
    constexpr uint64_t total_24g = 24 * GiB;
    MetalMindInput in{};
    in.held_cache_bytes = size_t(5000) * MiB;
    in.metal_allocated_bytes = size_t(8000) * MiB;
    in.free_vram_bytes = size_t(10) * GiB;
    in.reserve_bytes = size_t(512) * MiB;
    in.base_host_reserve_bytes = size_t(3072) * MiB;
    in.total_ram_bytes = total_24g;
    in.vm = {6000 * MiB, 4000 * MiB, 2000 * MiB, 2000 * MiB, true, 2, 0};
    in.host_avail_bytes = 2000 * MiB; // 1072 MiB below host_reserve -> target = 3928 MiB (< held by > 512 MiB)
    in.allow_grow = true;
    in.shrink_cooldown = true;

    // 1. Non-emergency shrink during post-grow cooldown is suppressed under NORMAL/WARN.
    for (uint32_t lvl : {1u, 2u}) {
        in.vm.pressure_level = lvl;
        const MetalMindResult suppressed = metal_evaluate_mind_calc(in);
        CHECK(suppressed.action == MetalMindAction::None);
    }

    // 2. XNU CRITICAL pressure (4) MUST STILL shrink immediately even during shrink_cooldown!
    in.vm.pressure_level = kMetalVmPressureCritical;
    const MetalMindResult crit = metal_evaluate_mind_calc(in);
    CHECK(crit.action == MetalMindAction::Shrink);

    // 3. Hard reserve deficit (target == 0) MUST STILL shrink immediately even during shrink_cooldown and NORMAL pressure!
    MetalMindInput zero_in = in;
    zero_in.vm.pressure_level = kMetalVmPressureNormal;
    zero_in.held_cache_bytes = size_t(400) * MiB;
    zero_in.metal_allocated_bytes = size_t(3400) * MiB;
    zero_in.host_avail_bytes = 0;
    zero_in.shrink_cooldown = true;
    const MetalMindResult z = metal_evaluate_mind_calc(zero_in);
    CHECK(z.action == MetalMindAction::Shrink && z.target_bytes == 0);

    // 4. Severe swapout thrash (> 128 MiB) still applies full 2 GiB cap trim on 16/24 GiB Macs.
    const size_t cap24_base = metal_small_ram_cap_for_calc(total_24g, 0, false, 2);
    const size_t cap24_thrash =
        metal_small_ram_cap_for_calc(total_24g, 7 * GiB, /*swap_growing=*/true, 2, /*severe_swap_thrash=*/true);
    CHECK(cap24_thrash == cap24_base - size_t(2) * GiB);
}

void test_mid_gen_vs_request_boundary_separation() {
    constexpr uint64_t total_24g = 24 * GiB;
    constexpr size_t metal_rec_max = size_t(18) * GiB;
    constexpr size_t non_cache = size_t(3000) * MiB;

    MetalMindInput base{};
    base.held_cache_bytes = size_t(6000) * MiB;
    base.metal_allocated_bytes = non_cache + base.held_cache_bytes;
    base.free_vram_bytes = metal_rec_max - base.metal_allocated_bytes;
    base.reserve_bytes = size_t(512) * MiB;
    base.base_host_reserve_bytes = size_t(3072) * MiB;
    base.total_ram_bytes = total_24g;
    base.vm = {5000 * MiB, 3000 * MiB, 2000 * MiB, 2000 * MiB, true, 2, 0};
    base.host_avail_bytes = 2000 * MiB; // 1072 MiB below host_reserve -> shrink-host
    base.allow_grow = false;

    // 1. Request boundary (mid_gen=false, allow_grow=false): MUST execute non-emergency shrink-host!
    base.mid_gen = false;
    const MetalMindResult rb_host = metal_evaluate_mind_calc(base);
    CHECK(rb_host.action == MetalMindAction::Shrink);
    CHECK(std::strcmp(rb_host.reason, "shrink-host") == 0);
    CHECK(rb_host.target_bytes == base.held_cache_bytes - size_t(1072) * MiB);

    // 2. Request boundary (mid_gen=false, allow_grow=false): MUST execute non-emergency shrink-cap!
    MetalMindInput cap_in = base;
    cap_in.host_avail_bytes = 12 * GiB;
    cap_in.vm = {4000 * MiB, 2000 * MiB, 12 * GiB, 7 * GiB, true, 2, 0};
    cap_in.swap_growing = true;
    cap_in.severe_swap_thrash = true; // -2 GiB cap trim -> cap_target ~ 6748 MiB
    cap_in.held_cache_bytes = size_t(7800) * MiB;
    cap_in.metal_allocated_bytes = non_cache + cap_in.held_cache_bytes;
    cap_in.free_vram_bytes = metal_rec_max - cap_in.metal_allocated_bytes;
    const MetalMindResult rb_cap = metal_evaluate_mind_calc(cap_in);
    CHECK(rb_cap.action == MetalMindAction::Shrink);
    CHECK(std::strcmp(rb_cap.reason, "shrink-cap") == 0);

    // 3. Request boundary (mid_gen=false, allow_grow=false): MUST still suppress growth when surplus exists!
    MetalMindInput grow_in = base;
    grow_in.held_cache_bytes = size_t(2000) * MiB;
    grow_in.metal_allocated_bytes = non_cache + grow_in.held_cache_bytes;
    grow_in.free_vram_bytes = metal_rec_max - grow_in.metal_allocated_bytes;
    grow_in.vm = {3000 * MiB, 1000 * MiB, 14 * GiB, 0, true, 1, 0};
    grow_in.host_avail_bytes = 14 * GiB;
    grow_in.growth_samples = 1;
    grow_in.growth_sample_due = true;
    grow_in.mid_gen = false;
    grow_in.allow_grow = false;
    const MetalMindResult rb_no_grow = metal_evaluate_mind_calc(grow_in);
    CHECK(rb_no_grow.action == MetalMindAction::None);
    CHECK(std::strcmp(rb_no_grow.reason, "allow-grow-off") == 0);
    CHECK(rb_no_grow.next_growth_samples == 1);

    // 4. Mid-generation (mid_gen=true, allow_grow=false): defers non-emergency shrink-host & shrink-cap,
    //    but STILL shrinks immediately on CRITICAL (P=4) and target == 0.
    base.mid_gen = true;
    const MetalMindResult mg_defer = metal_evaluate_mind_calc(base);
    CHECK(mg_defer.action == MetalMindAction::None && std::strcmp(mg_defer.reason, "defer-midgen") == 0);
    cap_in.mid_gen = true;
    const MetalMindResult mg_cap_defer = metal_evaluate_mind_calc(cap_in);
    CHECK(mg_cap_defer.action == MetalMindAction::None && std::strcmp(mg_cap_defer.reason, "defer-midgen") == 0);
    base.vm.pressure_level = kMetalVmPressureCritical;
    const MetalMindResult mg_crit = metal_evaluate_mind_calc(base);
    CHECK(mg_crit.action == MetalMindAction::Shrink && std::strcmp(mg_crit.reason, "critical") == 0);
    base.vm.pressure_level = kMetalVmPressureNormal;
    base.held_cache_bytes = size_t(300) * MiB;
    base.host_avail_bytes = 0;
    const MetalMindResult mg_zero = metal_evaluate_mind_calc(base);
    CHECK(mg_zero.action == MetalMindAction::Shrink && mg_zero.target_bytes == 0 &&
          std::strcmp(mg_zero.reason, "hard-deficit") == 0);
}

void test_max_cache_bytes_clamps_grow_and_shrink() {
    constexpr uint64_t total_36g = 36 * GiB;
    MetalMindInput in{};
    in.held_cache_bytes = size_t(2000) * MiB;
    in.free_vram_bytes = size_t(20) * GiB;
    in.reserve_bytes = size_t(512) * MiB;
    in.base_host_reserve_bytes = size_t(4) * GiB;
    in.total_ram_bytes = total_36g;
    in.vm = {4 * GiB, 2 * GiB, 20 * GiB, 0, true, 1, 0};
    in.host_avail_bytes = 20 * GiB;
    in.allow_grow = true;
    in.growth_samples = 1;
    in.growth_sample_due = true;

    // 1. max_cache_bytes clamps growth: cap = 3200 MiB -> safe_grow_target = 2688 MiB (<= 3200 - 512).
    in.max_cache_bytes = size_t(3200) * MiB;
    const MetalMindResult clamped_grow = metal_evaluate_mind_calc(in);
    CHECK(clamped_grow.action == MetalMindAction::Grow);
    CHECK(clamped_grow.target_bytes == size_t(3200) * MiB - kMetalGrowHeadroomBytes);

    // 2. When already within headroom+margin of max_cache_bytes, growth is blocked.
    in.max_cache_bytes = size_t(2900) * MiB; // 2900 - 512 = 2388 -> delta 388 < 512 MiB
    const MetalMindResult blocked_grow = metal_evaluate_mind_calc(in);
    CHECK(blocked_grow.action == MetalMindAction::None);

    // 3. max_cache_bytes below held - 512 MiB triggers shrink-max-vram (even when allow_grow=false at request boundary).
    in.held_cache_bytes = size_t(4000) * MiB;
    in.max_cache_bytes = size_t(2500) * MiB;
    in.allow_grow = false;
    in.mid_gen = false;
    const MetalMindResult shrunk = metal_evaluate_mind_calc(in);
    CHECK(shrunk.action == MetalMindAction::Shrink);
    CHECK(shrunk.target_bytes == size_t(2500) * MiB);
    CHECK(std::strcmp(shrunk.reason, "shrink-max-vram") == 0);
}

void test_pending_free_snapshot_composition_and_host_reclaim() {
    constexpr uint64_t total_16g = 16 * GiB;
    const size_t hres16 = metal_host_reserve_for_ram_calc(total_16g);
    CHECK(hres16 == size_t(1536) * MiB);

    // 1. Fresh pageable snapshot composition when no outer pending free is active.
    const MetalVmSample pre_vm{5500 * MiB, 5100 * MiB, 1600 * MiB, 3000 * MiB, true, kMetalVmPressureWarn, 0};
    const MetalPendingFreeSnapshot empty{};
    CHECK(!metal_compose_pending_free_snapshot(empty, 0, 0, 1600 * MiB, pre_vm).has_pending());

    const MetalPendingFreeSnapshot host_snap =
        metal_compose_pending_free_snapshot(empty, /*wired=*/0, /*pageable=*/size_t(400) * MiB, 1600 * MiB, pre_vm);
    CHECK(host_snap.freed_bytes == 0 && host_snap.pageable_freed_bytes == size_t(400) * MiB && host_snap.has_pending());
    CHECK(host_snap.pre_file_backed.has_value() && *host_snap.pre_file_backed == 1600 * MiB);
    CHECK(host_snap.pre_vm.wired_bytes == pre_vm.wired_bytes &&
          host_snap.pre_vm.reclaimable_bytes == pre_vm.reclaimable_bytes);

    // 2. Dense-model 16 GiB KV growth headroom recovery (pageable frees ONLY):
    //    wired (5600) + comp (5200) = 10800 MiB > 65% of 16 GiB (10649 MiB) -> falls back to file_backed = 1600 MiB.
    const MetalVmSample tight_vm{5600 * MiB, 5200 * MiB, 1600 * MiB, 3000 * MiB, true, kMetalVmPressureWarn, 0};
    const auto avail_before = metal_small_ram_avail_from_vm_calc(
        1600 * MiB, total_16g, tight_vm.wired_bytes, tight_vm.reclaimable_bytes,
        tight_vm.compressor_bytes, tight_vm.swap_used_bytes, tight_vm.pressure_level);
    CHECK(avail_before.has_value() && *avail_before == 1600 * MiB);
    const size_t room_before = size_t(*avail_before - hres16);
    CHECK(room_before == size_t(64) * MiB);

    const size_t peak = size_t(400) * MiB;
    const MetalPendingFreeSnapshot reclaim_snap =
        metal_compose_pending_free_snapshot(empty, /*wired=*/0, /*pageable=*/size_t(400) * MiB, 1600 * MiB, tight_vm);

    // 2a. XNU VM counters completely lag -> full 400 MiB pageable credited onto file_backed -> 2000 MiB (room 464 MiB).
    const auto avail_lag = metal_avail_with_pending_free_calc(
        1600 * MiB, total_16g, total_16g, tight_vm, /*use_small_ram_vm=*/true, reclaim_snap);
    CHECK(avail_lag.has_value() && *avail_lag == 2000 * MiB);
    CHECK(size_t(*avail_lag - hres16) == size_t(464) * MiB && size_t(*avail_lag - hres16) >= peak);

    // 2b. XNU partially reflected 250 MiB in file_backed -> unreturned = 150 MiB -> exact 2000 MiB (no double-count).
    const MetalVmSample partial_vm{5600 * MiB, 5200 * MiB, 1850 * MiB, 3000 * MiB, true, kMetalVmPressureWarn, 0};
    const MetalUnreclaimedFree split_partial = metal_unreclaimed_free_split_calc(reclaim_snap, 1850 * MiB, partial_vm);
    CHECK(split_partial.wired_bytes == 0 && split_partial.pageable_bytes == 150 * MiB);
    const auto avail_partial = metal_avail_with_pending_free_calc(
        1850 * MiB, total_16g, total_16g, partial_vm, /*use_small_ram_vm=*/true, reclaim_snap);
    CHECK(avail_partial.has_value() && *avail_partial == 2000 * MiB);

    // 2c. XNU fully reflected all 400 MiB -> unreturned = 0 -> exact 2000 MiB (no double-count).
    const MetalVmSample done_vm{5600 * MiB, 5200 * MiB, 2000 * MiB, 3000 * MiB, true, kMetalVmPressureWarn, 0};
    CHECK(metal_unreclaimed_free_bytes_calc(reclaim_snap, 2000 * MiB, done_vm) == 0);
    const auto avail_done = metal_avail_with_pending_free_calc(
        2000 * MiB, total_16g, total_16g, done_vm, /*use_small_ram_vm=*/true, reclaim_snap);
    CHECK(avail_done.has_value() && *avail_done == 2000 * MiB);

    // 2d. Insufficient host reclaim (100 MiB freed for 336 MiB deficit) stays below peak (still fails with KvFull).
    const MetalPendingFreeSnapshot small_snap =
        metal_compose_pending_free_snapshot(empty, /*wired=*/0, /*pageable=*/size_t(100) * MiB, 1600 * MiB, tight_vm);
    const auto avail_short = metal_avail_with_pending_free_calc(
        1600 * MiB, total_16g, total_16g, tight_vm, /*use_small_ram_vm=*/true, small_snap);
    CHECK(avail_short.has_value() && size_t(*avail_short - hres16) == size_t(164) * MiB &&
          size_t(*avail_short - hres16) < peak);

    // 2e. CRITICAL OOM GUARD INVARIANT: pageable heap frees MUST NEVER lower effective wired_bytes or
    //     disengage the 65% (wired + compressor) or 55% (wired) hard guards to jump to reclaimable_bytes!
    {
        // Counterexample 1: wired=6000 MiB, comp=4800 MiB (10800 > 65% = 10649 MiB), file_backed=1200, reclaim=4500.
        // Freeing 200 MiB pageable heap MUST yield 1400 MiB (file_backed + 200), NEVER 4700 MiB!
        const MetalVmSample guard65_vm{6000 * MiB, 4800 * MiB, 4500 * MiB, 2000 * MiB, true, kMetalVmPressureWarn, 0};
        const MetalPendingFreeSnapshot pag200 =
            metal_compose_pending_free_snapshot(empty, /*wired=*/0, /*pageable=*/size_t(200) * MiB, 1200 * MiB, guard65_vm);
        const auto res65 = metal_avail_with_pending_free_calc(
            1200 * MiB, total_16g, total_16g, guard65_vm, /*use_small_ram_vm=*/true, pag200);
        CHECK(res65.has_value() && *res65 == 1400 * MiB);

        // Counterexample 2: wired=9100 MiB (> 55% = 9011 MiB), comp=0, file_backed=1200, reclaim=4500.
        // Freeing 100 MiB pageable heap MUST keep wired > 55% and yield 1300 MiB, NEVER 4600 MiB!
        const MetalVmSample guard55_vm{9100 * MiB, 0, 4500 * MiB, 1000 * MiB, true, kMetalVmPressureWarn, 0};
        const MetalPendingFreeSnapshot pag100 =
            metal_compose_pending_free_snapshot(empty, /*wired=*/0, /*pageable=*/size_t(100) * MiB, 1200 * MiB, guard55_vm);
        const auto res55 = metal_avail_with_pending_free_calc(
            1200 * MiB, total_16g, total_16g, guard55_vm, /*use_small_ram_vm=*/true, pag100);
        CHECK(res55.has_value() && *res55 == 1300 * MiB);

        // Pageable frees also ignore unrelated wired_bytes drops (only reconcile against file_backed/reclaimable).
        const MetalVmSample wired_dropped_vm{8800 * MiB, 0, 4500 * MiB, 1000 * MiB, true, kMetalVmPressureWarn, 0};
        const MetalUnreclaimedFree split_wd = metal_unreclaimed_free_split_calc(pag100, 1200 * MiB, wired_dropped_vm);
        CHECK(split_wd.wired_bytes == 0 && split_wd.pageable_bytes == 100 * MiB);
    }

    // 3. Nested composition of wired outer free (1000 MiB) + pageable inner free (400 MiB):
    //    preserves outer baseline, tracks wired and pageable independently, and never double-counts reclamation.
    {
        const MetalVmSample outer_vm{7000 * MiB, 4500 * MiB, 1400 * MiB, 2500 * MiB, true, kMetalVmPressureWarn, 0};
        const MetalPendingFreeSnapshot outer{size_t(1000) * MiB, 1400 * MiB, outer_vm};
        const MetalVmSample inner_vm{6400 * MiB, 4500 * MiB, 2000 * MiB, 2500 * MiB, true, kMetalVmPressureWarn, 0};
        const MetalPendingFreeSnapshot composed =
            metal_compose_pending_free_snapshot(outer, /*wired=*/0, /*pageable=*/size_t(400) * MiB, 2000 * MiB, inner_vm);
        CHECK(composed.freed_bytes == size_t(1000) * MiB && composed.pageable_freed_bytes == size_t(400) * MiB);
        CHECK(composed.pre_file_backed.has_value() && *composed.pre_file_backed == 1400 * MiB);
        CHECK(composed.pre_vm.wired_bytes == outer_vm.wired_bytes &&
              composed.pre_vm.reclaimable_bytes == outer_vm.reclaimable_bytes);
        // XNU already reclaimed 600 MiB (wired dropped 600, file_backed & reclaimable rose 600):
        // wired unreturned = 400 MiB, pageable unreturned = 400 MiB, total = 800 MiB.
        const MetalUnreclaimedFree sp1 = metal_unreclaimed_free_split_calc(composed, 2000 * MiB, inner_vm);
        CHECK(sp1.wired_bytes == 400 * MiB && sp1.pageable_bytes == 400 * MiB && sp1.total_bytes() == 800 * MiB);

        // XNU reclaimed 1150 MiB in file_backed/reclaimable (covers all 1000 MiB wired + 150 MiB pageable):
        // wired unreturned = 0, pageable unreturned = 250 MiB (no double-counting!).
        const MetalVmSample post_both{6000 * MiB, 4500 * MiB, 2550 * MiB, 2500 * MiB, true, kMetalVmPressureWarn, 0};
        const MetalUnreclaimedFree sp2 = metal_unreclaimed_free_split_calc(composed, 2550 * MiB, post_both);
        CHECK(sp2.wired_bytes == 0 && sp2.pageable_bytes == 250 * MiB && sp2.total_bytes() == 250 * MiB);
    }

    // 4. Saturation on size_t overflow for both wired and pageable fields.
    const MetalVmSample sat_vm{7000 * MiB, 4500 * MiB, 1400 * MiB, 2500 * MiB, true, kMetalVmPressureWarn, 0};
    const MetalPendingFreeSnapshot near_max{SIZE_MAX - 10, 1400 * MiB, sat_vm, SIZE_MAX - 5};
    const MetalPendingFreeSnapshot sat = metal_compose_pending_free_snapshot(near_max, 100, 50, 2000 * MiB, sat_vm);
    CHECK(sat.freed_bytes == SIZE_MAX && sat.pageable_freed_bytes == SIZE_MAX);
}

void test_kv_growth_reclaim_plan() {
    constexpr uint64_t total_16g = 16 * GiB;
    const size_t hres16 = metal_host_reserve_for_ram_calc(total_16g);
    CHECK(hres16 == size_t(1536) * MiB);

    // 1. Exact 16 GiB clamped-zero shortfall: avail = 1273 MiB < host_reserve = 1536 MiB (room clamps to 0),
    //    peak = 306 MiB, parked = 347 MiB + auto_prefix = 249 MiB = 596 MiB.
    //    Target MUST include the 263 MiB shortfall below host_reserve: 263 + 306 = 569 MiB (NOT clamped 306 MiB!).
    {
        const size_t peak = size_t(306) * MiB;
        const size_t vram_room = size_t(5000) * MiB;
        const size_t cap_room = size_t(3000) * MiB;
        const uint64_t avail_before = 1273 * MiB;
        const MetalKvGrowthReclaimPlan plan =
            metal_kv_growth_reclaim_plan(peak, vram_room, avail_before, hres16, cap_room);
        CHECK(plan.host_cache_target == size_t(569) * MiB);
        CHECK(plan.metal_or_cap_need == 0);
        CHECK(plan.engine_scratch_target == size_t(569) * MiB);

        // Parked alone (347 MiB) is < 569 MiB, so Conversations continues into Stage 2 auto-prefixes (+249 MiB = 596 MiB).
        CHECK(size_t(347) * MiB < plan.host_cache_target);
        const size_t host_cache_freed = size_t(347 + 249) * MiB; // 596 MiB
        CHECK(host_cache_freed >= plan.host_cache_target);
        CHECK(plan.scratch_target_after_host_cache(host_cache_freed) == 0);

        // Pending-free headroom recovery under lagging XNU counters: 1273 + 596 = 1869 -> room = 333 MiB >= 306 MiB!
        const MetalVmSample lag_vm{5800 * MiB, 5100 * MiB, avail_before, 3000 * MiB, true, kMetalVmPressureWarn, 0};
        const MetalPendingFreeSnapshot snap = metal_compose_pending_free_snapshot(
            MetalPendingFreeSnapshot{}, /*wired=*/0, /*pageable=*/host_cache_freed, avail_before, lag_vm);
        const auto avail_after = metal_avail_with_pending_free_calc(
            avail_before, total_16g, total_16g, lag_vm, /*use_small_ram_vm=*/true, snap);
        CHECK(avail_after.has_value() && *avail_after == 1869 * MiB);
        const size_t room_after = size_t(*avail_after - hres16);
        CHECK(room_after == size_t(333) * MiB && room_after >= peak);
    }

    // 2. Process-local <= 24 GiB cap (`cap_room`) ONLY bottleneck:
    //    vram_room and avail have ample headroom -> host_cache_target MUST be 0 (do NOT evict parked conversations!),
    //    while engine_scratch_target / scratch_target_after_host_cache(0) asks shrink_host_ram for cap_need.
    {
        const size_t peak = size_t(400) * MiB;
        const MetalKvGrowthReclaimPlan plan = metal_kv_growth_reclaim_plan(
            peak, /*vram_room=*/size_t(5000) * MiB, /*avail_opt=*/4000 * MiB, hres16, /*cap_room=*/size_t(200) * MiB);
        CHECK(plan.host_cache_target == 0);
        CHECK(plan.metal_or_cap_need == size_t(200) * MiB);
        CHECK(plan.engine_scratch_target == size_t(200) * MiB);
        CHECK(plan.scratch_target_after_host_cache(0) == size_t(200) * MiB);
    }

    // 3. Metal-only VRAM (`vram_room`) bottleneck: Conversations holds C++ heap (zero MTLBuffers),
    //    so host_cache_target MUST be 0 and scratch_target_after_host_cache(0) MUST equal vram_need!
    {
        const size_t peak = size_t(400) * MiB;
        const MetalKvGrowthReclaimPlan plan = metal_kv_growth_reclaim_plan(
            peak, /*vram_room=*/size_t(200) * MiB, /*avail_opt=*/4000 * MiB, hres16, /*cap_room=*/size_t(3000) * MiB);
        CHECK(plan.host_cache_target == 0);
        CHECK(plan.metal_or_cap_need == size_t(200) * MiB);
        CHECK(plan.engine_scratch_target == size_t(200) * MiB);
        CHECK(plan.scratch_target_after_host_cache(0) == size_t(200) * MiB);
    }

    // 4. Combined avail_need + metal_or_cap_need bottlenecks:
    //    External conversation eviction reduces avail_need, NOT vram_need or cap_need.
    {
        // 4a: avail_need (100 MiB) < cap_need (200 MiB); freeing 150 MiB of parked convs clears avail_need,
        //     yet shrink_host_ram MUST still be asked for the full 200 MiB cap_need!
        const size_t peak = size_t(400) * MiB;
        const uint64_t avail = uint64_t(hres16) + uint64_t(300) * MiB; // avail_need = 100 MiB
        const MetalKvGrowthReclaimPlan p1 = metal_kv_growth_reclaim_plan(
            peak, /*vram_room=*/size_t(5000) * MiB, avail, hres16, /*cap_room=*/size_t(200) * MiB);
        CHECK(p1.host_cache_target == size_t(100) * MiB);
        CHECK(p1.metal_or_cap_need == size_t(200) * MiB);
        CHECK(p1.engine_scratch_target == size_t(200) * MiB);
        CHECK(p1.scratch_target_after_host_cache(size_t(150) * MiB) == size_t(200) * MiB);

        // 4b: avail_need (100 MiB) < vram_need (200 MiB); freeing 150 MiB of parked convs clears avail_need,
        //     yet shrink_host_ram MUST still be asked for the full 200 MiB vram_need!
        const MetalKvGrowthReclaimPlan p_vr = metal_kv_growth_reclaim_plan(
            peak, /*vram_room=*/size_t(200) * MiB, avail, hres16, /*cap_room=*/size_t(3000) * MiB);
        CHECK(p_vr.host_cache_target == size_t(100) * MiB);
        CHECK(p_vr.metal_or_cap_need == size_t(200) * MiB);
        CHECK(p_vr.scratch_target_after_host_cache(size_t(150) * MiB) == size_t(200) * MiB);

        // 4c: avail_need (300 MiB) > cap_need (200 MiB); freeing 50 MiB of parked convs leaves rem_host = 250 MiB,
        //     so shrink_host_ram is asked for max(250, 200) = 250 MiB.
        const uint64_t avail2 = uint64_t(hres16) + uint64_t(100) * MiB; // avail_need = 300 MiB
        const MetalKvGrowthReclaimPlan p2 = metal_kv_growth_reclaim_plan(
            peak, /*vram_room=*/size_t(5000) * MiB, avail2, hres16, /*cap_room=*/size_t(200) * MiB);
        CHECK(p2.host_cache_target == size_t(300) * MiB);
        CHECK(p2.metal_or_cap_need == size_t(200) * MiB);
        CHECK(p2.engine_scratch_target == size_t(300) * MiB);
        CHECK(p2.scratch_target_after_host_cache(size_t(50) * MiB) == size_t(250) * MiB);
    }

    // 5. Host availability unavailable (std::nullopt): vram_need goes only to engine scratch, not host cache.
    {
        const MetalKvGrowthReclaimPlan p_vram = metal_kv_growth_reclaim_plan(
            size_t(400) * MiB, /*vram_room=*/size_t(150) * MiB, std::nullopt, hres16, SIZE_MAX);
        CHECK(p_vram.host_cache_target == 0 && p_vram.metal_or_cap_need == size_t(250) * MiB &&
              p_vram.engine_scratch_target == size_t(250) * MiB);

        const MetalKvGrowthReclaimPlan p_ok = metal_kv_growth_reclaim_plan(
            size_t(400) * MiB, /*vram_room=*/size_t(500) * MiB, std::nullopt, hres16, SIZE_MAX);
        CHECK(p_ok.host_cache_target == 0 && p_ok.metal_or_cap_need == 0 && p_ok.engine_scratch_target == 0);
    }

    // 6. No deficit anywhere: all targets 0.
    {
        const MetalKvGrowthReclaimPlan p_none = metal_kv_growth_reclaim_plan(
            size_t(306) * MiB, size_t(5000) * MiB, 2000 * MiB, hres16, size_t(3000) * MiB);
        CHECK(p_none.host_cache_target == 0 && p_none.metal_or_cap_need == 0 && p_none.engine_scratch_target == 0);
    }
}

void test_end_read_reclaim_policy() {
    // 1. Exact 16 GiB 256K scenario: mid-prefill hard-deficit wiped 2,157 MiB (held = 0),
    //    while freed_prompt = 1,226 MiB and safe target = 2,157 MiB.
    //    MUST grow to full safe target (2,157 MiB), NEVER artificially truncated to held + freed_prompt (1,226 MiB)!
    {
        MetalEndReadReclaimInput in{};
        in.allow_refill = true;
        in.held_cache_bytes = 0;
        in.target_cache_bytes = size_t(2157) * MiB;
        in.freed_prompt_bytes = size_t(1226) * MiB;
        in.peak_cache_bytes = size_t(2157) * MiB;
        in.eff_pressure = kMetalVmPressureWarn;
        in.swap_growing = false;
        in.all_cached = false;
        const MetalEndReadReclaimResult r = metal_evaluate_end_read_reclaim_calc(in);
        CHECK(r.should_grow);
        CHECK(r.target_bytes == size_t(2157) * MiB);
        CHECK(std::strcmp(r.reason, "end-read-reclaim") == 0);

        // unclamp = false (STRATA_METAL_END_READ_UNCLAMP=0 rollback or > 18 GiB) preserves strict held + freed_prompt clamp.
        MetalEndReadReclaimInput clamped_in = in;
        clamped_in.unclamp = false;
        const MetalEndReadReclaimResult rcl = metal_evaluate_end_read_reclaim_calc(clamped_in);
        CHECK(rcl.should_grow && rcl.target_bytes == size_t(1226) * MiB);

        // allow_refill = false (cancel / BYIELD) must skip SSD reload completely.
        MetalEndReadReclaimInput cancel_in = in;
        cancel_in.allow_refill = false;
        const MetalEndReadReclaimResult rc = metal_evaluate_end_read_reclaim_calc(cancel_in);
        CHECK(!rc.should_grow && rc.target_bytes == 0 && std::strcmp(rc.reason, "refill-disabled") == 0);

        // CRITICAL pressure must skip.
        MetalEndReadReclaimInput crit_in = in;
        crit_in.eff_pressure = kMetalVmPressureCritical;
        const MetalEndReadReclaimResult rcrit = metal_evaluate_end_read_reclaim_calc(crit_in);
        CHECK(!rcrit.should_grow && std::strcmp(rcrit.reason, "critical") == 0);

        // swap_growing must skip.
        MetalEndReadReclaimInput sg_in = in;
        sg_in.swap_growing = true;
        const MetalEndReadReclaimResult rsg = metal_evaluate_end_read_reclaim_calc(sg_in);
        CHECK(!rsg.should_grow && std::strcmp(rsg.reason, "swap-growing") == 0);

        // all_cached must skip.
        MetalEndReadReclaimInput ac_in = in;
        ac_in.all_cached = true;
        const MetalEndReadReclaimResult rac = metal_evaluate_end_read_reclaim_calc(ac_in);
        CHECK(!rac.should_grow && std::strcmp(rac.reason, "all-cached") == 0);
    }

    // 2. Grow-only guard: target < held or target - held < 32 MiB must NEVER shrink or thrash.
    {
        MetalEndReadReclaimInput shrink_in{};
        shrink_in.allow_refill = true;
        shrink_in.held_cache_bytes = size_t(2000) * MiB;
        shrink_in.target_cache_bytes = size_t(1500) * MiB;
        shrink_in.freed_prompt_bytes = size_t(300) * MiB;
        shrink_in.peak_cache_bytes = size_t(2000) * MiB;
        shrink_in.eff_pressure = kMetalVmPressureNormal;
        const MetalEndReadReclaimResult rs = metal_evaluate_end_read_reclaim_calc(shrink_in);
        CHECK(!rs.should_grow && rs.target_bytes == shrink_in.held_cache_bytes &&
              std::strcmp(rs.reason, "no-headroom") == 0);

        MetalEndReadReclaimInput tiny_in = shrink_in;
        tiny_in.target_cache_bytes = size_t(2031) * MiB;  // +31 MiB < 32 MiB min grow
        CHECK(!metal_evaluate_end_read_reclaim_calc(tiny_in).should_grow);

        tiny_in.target_cache_bytes = size_t(2032) * MiB;  // exact +32 MiB triggers
        const MetalEndReadReclaimResult rok = metal_evaluate_end_read_reclaim_calc(tiny_in);
        CHECK(rok.should_grow && rok.target_bytes == size_t(2032) * MiB);
    }

    // 3. Trigger guards: freed_prompt >= 64 MiB (e.g. temp stage_ release) OR shrunk >= 64 MiB.
    {
        MetalEndReadReclaimInput in{};
        in.allow_refill = true;
        in.held_cache_bytes = size_t(1000) * MiB;
        in.target_cache_bytes = size_t(1500) * MiB;
        in.freed_prompt_bytes = size_t(63) * MiB;
        in.peak_cache_bytes = size_t(1063) * MiB;
        in.eff_pressure = kMetalVmPressureNormal;
        CHECK(!metal_evaluate_end_read_reclaim_calc(in).should_grow);

        // Freed temp stage_ (300 MiB) with 0 shrink triggers cleanly.
        MetalEndReadReclaimInput stage_only = in;
        stage_only.freed_prompt_bytes = size_t(300) * MiB;
        stage_only.peak_cache_bytes = size_t(1000) * MiB;
        const MetalEndReadReclaimResult rstage = metal_evaluate_end_read_reclaim_calc(stage_only);
        CHECK(rstage.should_grow && rstage.target_bytes == size_t(1500) * MiB);

        // Mid-prefill shrink (512 MiB) with 0 freed_prompt triggers cleanly when unclamp=true,
        // and does NOT trigger when unclamp=false (matches #939 baseline).
        MetalEndReadReclaimInput shrunk_only = in;
        shrunk_only.freed_prompt_bytes = 0;
        shrunk_only.peak_cache_bytes = size_t(1512) * MiB;
        const MetalEndReadReclaimResult rsh = metal_evaluate_end_read_reclaim_calc(shrunk_only);
        CHECK(rsh.should_grow && rsh.target_bytes == size_t(1500) * MiB);
        shrunk_only.unclamp = false;
        CHECK(!metal_evaluate_end_read_reclaim_calc(shrunk_only).should_grow);
    }
}

void test_end_read_swap_reclaim_policy() {
    // 0. STRATA_METAL_END_READ_SWAP_RECLAIM is strictly opt-in (off on all tiers unless env > 0).
    CHECK(!metal_end_read_swap_reclaim_enabled_calc(/*metal_balanced=*/true, /*all_cached=*/false, /*env=*/-1));
    CHECK(!metal_end_read_swap_reclaim_enabled_calc(/*metal_balanced=*/true, /*all_cached=*/false, /*env=*/0));
    CHECK(metal_end_read_swap_reclaim_enabled_calc(/*metal_balanced=*/true, /*all_cached=*/false, /*env=*/1));
    CHECK(!metal_end_read_swap_reclaim_enabled_calc(/*metal_balanced=*/false, /*all_cached=*/false, /*env=*/1));
    CHECK(!metal_end_read_swap_reclaim_enabled_calc(/*metal_balanced=*/true, /*all_cached=*/true, /*env=*/1));

    const size_t kHeld = size_t(2360) * MiB;
    auto make_base = [&]() {
        MetalEndReadReclaimInput in{};
        in.allow_refill = true;
        in.held_cache_bytes = kHeld;
        in.target_cache_bytes = kHeld + size_t(2000) * MiB;
        in.freed_prompt_bytes = size_t(1117) * MiB;
        in.peak_cache_bytes = kHeld;
        in.eff_pressure = kMetalVmPressureWarn;
        in.swap_growing = true;
        in.all_cached = false;
        in.unclamp = true;
        in.allow_swap_reclaim = false;
        in.vm_valid = true;
        in.swap_used_bytes = 4 * GiB;
        in.settled_from_critical = false;
        return in;
    };

    // 1. Legacy default (allow_swap_reclaim = false) preserves exact legacy veto.
    {
        const MetalEndReadReclaimResult r = metal_evaluate_end_read_reclaim_calc(make_base());
        CHECK(!r.should_grow && r.target_bytes == kHeld && std::strcmp(r.reason, "swap-growing") == 0);

        MetalEndReadReclaimInput crit_default = make_base();
        crit_default.swap_growing = false;
        crit_default.settled_from_critical = true;
        const MetalEndReadReclaimResult rc = metal_evaluate_end_read_reclaim_calc(crit_default);
        CHECK(!rc.should_grow && rc.target_bytes == kHeld && std::strcmp(rc.reason, "critical") == 0);
    }

    // 2. Opt-in 1117 MiB freed -> net_margin = 1117 MiB / 4 (279.25 MiB > 256 MiB) -> cap = held + 837.75 MiB.
    {
        MetalEndReadReclaimInput in = make_base();
        in.allow_swap_reclaim = true;
        const size_t expected_max_grow = in.freed_prompt_bytes - (in.freed_prompt_bytes / 4);
        const MetalEndReadReclaimResult r = metal_evaluate_end_read_reclaim_calc(in);
        CHECK(r.should_grow);
        CHECK(r.target_bytes == kHeld + expected_max_grow);
        CHECK(std::strcmp(r.reason, "end-read-swap-reclaim") == 0);

        // When raw target is tighter than net_cap, respects raw target.
        MetalEndReadReclaimInput tighter = in;
        tighter.target_cache_bytes = kHeld + size_t(500) * MiB;
        const MetalEndReadReclaimResult rt = metal_evaluate_end_read_reclaim_calc(tighter);
        CHECK(rt.should_grow && rt.target_bytes == kHeld + size_t(500) * MiB &&
              std::strcmp(rt.reason, "end-read-swap-reclaim") == 0);
    }

    // 3. Opt-in 600 MiB freed -> 25% (150 MiB) < 256 MiB floor -> leaves exact 256 MiB returned (344 MiB cap).
    {
        MetalEndReadReclaimInput in = make_base();
        in.allow_swap_reclaim = true;
        in.freed_prompt_bytes = size_t(600) * MiB;
        const MetalEndReadReclaimResult r = metal_evaluate_end_read_reclaim_calc(in);
        CHECK(r.should_grow);
        CHECK(r.target_bytes == kHeld + size_t(344) * MiB);
        CHECK(std::strcmp(r.reason, "end-read-swap-reclaim") == 0);

        // Exact 512 MiB minimum freed -> leaves 256 MiB returned (256 MiB cap).
        in.freed_prompt_bytes = size_t(512) * MiB;
        const MetalEndReadReclaimResult r512 = metal_evaluate_end_read_reclaim_calc(in);
        CHECK(r512.should_grow && r512.target_bytes == kHeld + size_t(256) * MiB &&
              std::strcmp(r512.reason, "end-read-swap-reclaim") == 0);

        // 511 MiB freed (< 512 MiB minimum) -> veto "swap-growing".
        in.freed_prompt_bytes = size_t(511) * MiB;
        const MetalEndReadReclaimResult r511 = metal_evaluate_end_read_reclaim_calc(in);
        CHECK(!r511.should_grow && r511.target_bytes == kHeld &&
              std::strcmp(r511.reason, "swap-growing") == 0);
    }

    // 4. Persistent CRITICAL, swap ceiling (NORMAL/WARN 12 GiB, unknown 6.5 GiB), and !vm_valid vetoes.
    {
        MetalEndReadReclaimInput crit = make_base();
        crit.allow_swap_reclaim = true;
        crit.eff_pressure = kMetalVmPressureCritical;
        const MetalEndReadReclaimResult rc = metal_evaluate_end_read_reclaim_calc(crit);
        CHECK(!rc.should_grow && std::strcmp(rc.reason, "critical") == 0);

        for (uint32_t lvl : {kMetalVmPressureNormal, kMetalVmPressureWarn}) {
            MetalEndReadReclaimInput ceil_in = make_base();
            ceil_in.allow_swap_reclaim = true;
            ceil_in.eff_pressure = lvl;
            ceil_in.swap_used_bytes = kMetalNormalPressureSwapCeilingBytes;
            const MetalEndReadReclaimResult rhit = metal_evaluate_end_read_reclaim_calc(ceil_in);
            CHECK(!rhit.should_grow && std::strcmp(rhit.reason, "swap-ceiling") == 0);

            ceil_in.swap_used_bytes = kMetalNormalPressureSwapCeilingBytes - 1;
            const MetalEndReadReclaimResult rok = metal_evaluate_end_read_reclaim_calc(ceil_in);
            CHECK(rok.should_grow && std::strcmp(rok.reason, "end-read-swap-reclaim") == 0);
        }

        MetalEndReadReclaimInput unk = make_base();
        unk.allow_swap_reclaim = true;
        unk.eff_pressure = 0;
        unk.swap_used_bytes = kMetalCalmSwapCeilingBytes;
        const MetalEndReadReclaimResult runk = metal_evaluate_end_read_reclaim_calc(unk);
        CHECK(!runk.should_grow && std::strcmp(runk.reason, "swap-ceiling") == 0);
        unk.swap_used_bytes = kMetalCalmSwapCeilingBytes - 1;
        CHECK(metal_evaluate_end_read_reclaim_calc(unk).should_grow);

        MetalEndReadReclaimInput novm = make_base();
        novm.allow_swap_reclaim = true;
        novm.vm_valid = false;
        const MetalEndReadReclaimResult rnovm = metal_evaluate_end_read_reclaim_calc(novm);
        CHECK(!rnovm.should_grow && std::strcmp(rnovm.reason, "vm-unavailable") == 0);
    }

    // 5. settled_from_critical = true STILL enforces net-negative cap even when swap_growing = false.
    {
        MetalEndReadReclaimInput settled = make_base();
        settled.allow_swap_reclaim = true;
        settled.swap_growing = false;
        settled.settled_from_critical = true;
        const size_t expected_max_grow = settled.freed_prompt_bytes - (settled.freed_prompt_bytes / 4);
        const MetalEndReadReclaimResult r = metal_evaluate_end_read_reclaim_calc(settled);
        CHECK(r.should_grow && r.target_bytes == kHeld + expected_max_grow &&
              std::strcmp(r.reason, "end-read-swap-reclaim") == 0);

        MetalEndReadReclaimInput settled_small = settled;
        settled_small.freed_prompt_bytes = size_t(511) * MiB;
        const MetalEndReadReclaimResult rsmall = metal_evaluate_end_read_reclaim_calc(settled_small);
        CHECK(!rsmall.should_grow && std::strcmp(rsmall.reason, "critical") == 0);

        MetalEndReadReclaimInput settled_novm = settled;
        settled_novm.vm_valid = false;
        const MetalEndReadReclaimResult rnovm = metal_evaluate_end_read_reclaim_calc(settled_novm);
        CHECK(!rnovm.should_grow && std::strcmp(rnovm.reason, "vm-unavailable") == 0);

        MetalEndReadReclaimInput settled_ceil = settled;
        settled_ceil.swap_used_bytes = kMetalNormalPressureSwapCeilingBytes;
        const MetalEndReadReclaimResult rceil = metal_evaluate_end_read_reclaim_calc(settled_ceil);
        CHECK(!rceil.should_grow && std::strcmp(rceil.reason, "swap-ceiling") == 0);

        // Unknown pressure (0, e.g. sysctl failure) must never satisfy settled_from_critical (neither calm nor swap_growing).
        MetalEndReadReclaimInput settled_unk = settled;
        settled_unk.eff_pressure = 0;
        const MetalEndReadReclaimResult runk = metal_evaluate_end_read_reclaim_calc(settled_unk);
        CHECK(!runk.should_grow && std::strcmp(runk.reason, "critical") == 0);
        settled_unk.swap_growing = true;
        const MetalEndReadReclaimResult runk_sg = metal_evaluate_end_read_reclaim_calc(settled_unk);
        CHECK(!runk_sg.should_grow && std::strcmp(runk_sg.reason, "critical") == 0);

        // Confirmed NORMAL pressure also settles cleanly within net-negative cap.
        MetalEndReadReclaimInput settled_norm = settled;
        settled_norm.eff_pressure = kMetalVmPressureNormal;
        const MetalEndReadReclaimResult rnorm = metal_evaluate_end_read_reclaim_calc(settled_norm);
        CHECK(rnorm.should_grow && rnorm.target_bytes == kHeld + expected_max_grow &&
              std::strcmp(rnorm.reason, "end-read-swap-reclaim") == 0);
    }

    // 6. SIZE_MAX overflow guard on held + max_grow and no-headroom deadband (< 32 MiB).
    {
        MetalEndReadReclaimInput hi = make_base();
        hi.allow_swap_reclaim = true;
        hi.freed_prompt_bytes = size_t(1024) * MiB;
        hi.held_cache_bytes = SIZE_MAX - size_t(64) * MiB;
        hi.target_cache_bytes = SIZE_MAX;
        const MetalEndReadReclaimResult rhi = metal_evaluate_end_read_reclaim_calc(hi);
        CHECK(rhi.should_grow && rhi.target_bytes == SIZE_MAX &&
              std::strcmp(rhi.reason, "end-read-swap-reclaim") == 0);

        MetalEndReadReclaimInput hi_tiny = hi;
        hi_tiny.held_cache_bytes = SIZE_MAX - size_t(16) * MiB;
        const MetalEndReadReclaimResult rht = metal_evaluate_end_read_reclaim_calc(hi_tiny);
        CHECK(!rht.should_grow && rht.target_bytes == hi_tiny.held_cache_bytes &&
              std::strcmp(rht.reason, "no-headroom") == 0);

        MetalEndReadReclaimInput small_delta = make_base();
        small_delta.allow_swap_reclaim = true;
        small_delta.target_cache_bytes = kHeld + size_t(31) * MiB;
        const MetalEndReadReclaimResult rsd = metal_evaluate_end_read_reclaim_calc(small_delta);
        CHECK(!rsd.should_grow && std::strcmp(rsd.reason, "no-headroom") == 0);

        small_delta.target_cache_bytes = kHeld + size_t(32) * MiB;
        const MetalEndReadReclaimResult rsd_ok = metal_evaluate_end_read_reclaim_calc(small_delta);
        CHECK(rsd_ok.should_grow && rsd_ok.target_bytes == kHeld + size_t(32) * MiB &&
              std::strcmp(rsd_ok.reason, "end-read-swap-reclaim") == 0);
    }

    // 7. Healthy non-swap path with allow_swap_reclaim = true stays uncapped with reason "end-read-reclaim".
    {
        MetalEndReadReclaimInput healthy = make_base();
        healthy.allow_swap_reclaim = true;
        healthy.swap_growing = false;
        healthy.settled_from_critical = false;
        healthy.freed_prompt_bytes = size_t(600) * MiB;
        healthy.target_cache_bytes = kHeld + size_t(1500) * MiB;
        const MetalEndReadReclaimResult r = metal_evaluate_end_read_reclaim_calc(healthy);
        CHECK(r.should_grow && r.target_bytes == kHeld + size_t(1500) * MiB &&
              std::strcmp(r.reason, "end-read-reclaim") == 0);
    }
}

void test_dq_store_release_tier_gate() {
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr uint64_t total_18g = 18 * GiB;
    constexpr uint64_t total_18g_plus = 18 * GiB + 1;
    constexpr uint64_t total_24g = 24 * GiB;

    // Unset (-1): strictly <= 18 GiB defaults ON regardless of #955 flags.
    CHECK(metal_dq_store_release_enabled_calc(total_16g, -1, false));
    CHECK(metal_dq_store_release_enabled_calc(total_16g, -1, true));
    CHECK(metal_dq_store_release_enabled_calc(total_18g, -1, false));
    CHECK(metal_dq_store_release_enabled_calc(total_18g, -1, true));

    // Unset (-1): > 18 GiB or unknown RAM (0) preserves exact #955 condition.
    CHECK(!metal_dq_store_release_enabled_calc(total_18g_plus, -1, false));
    CHECK(metal_dq_store_release_enabled_calc(total_18g_plus, -1, true));
    CHECK(!metal_dq_store_release_enabled_calc(total_24g, -1, false));
    CHECK(metal_dq_store_release_enabled_calc(total_24g, -1, true));
    CHECK(!metal_dq_store_release_enabled_calc(0, -1, false));
    CHECK(metal_dq_store_release_enabled_calc(0, -1, true));

    // Explicit rollback (=0) disables everywhere; explicit opt-in (=1) enables everywhere.
    for (uint64_t ram : {uint64_t(0), total_16g, total_18g, total_18g_plus, total_24g}) {
        CHECK(!metal_dq_store_release_enabled_calc(ram, 0, false));
        CHECK(!metal_dq_store_release_enabled_calc(ram, 0, true));
        CHECK(metal_dq_store_release_enabled_calc(ram, 1, false));
        CHECK(metal_dq_store_release_enabled_calc(ram, 1, true));
    }
}

void test_elastic_vision_return_and_refill_cushion() {
    // 1. metal_elastic_vision_skip_cushion_calc and metal_elastic_vision_return_bytes_calc guards:
    //    strictly scoped to vision_return=true, <= 24 GiB (is_small_ram_tier=true), old_ext > new_ext,
    //    vm_valid=true, non-critical pressure (NORMAL/WARN only), swap < calm ceiling, and post-shrink
    //    wired baseline delta capped at (old_ext - new_ext).
    const size_t ext_1g = size_t(1024) * MiB;
    const uint64_t pre_wired = uint64_t(5176) * MiB;
    const uint64_t calm_swap = uint64_t(2000) * MiB;
    const uint64_t warn_ceil = metal_calm_swap_ceiling(kMetalVmPressureWarn);
    const uint64_t norm_ceil = metal_calm_swap_ceiling(kMetalVmPressureNormal);

    // Non-vision POST /v1/vram (vision_return=false) -> 0 credit, skip_cushion=false (byte-identical).
    CHECK(!metal_elastic_vision_skip_cushion_calc(ext_1g, 0, true, false, true, kMetalVmPressureNormal, calm_swap));
    CHECK(metal_elastic_vision_return_bytes_calc(
              ext_1g, 0, true, false, true, kMetalVmPressureNormal, calm_swap,
              true, pre_wired, pre_wired + ext_1g) == 0);

    // > 24 GiB (is_small_ram_tier=false) -> 0 credit, skip_cushion=false (byte-identical).
    CHECK(!metal_elastic_vision_skip_cushion_calc(ext_1g, 0, false, true, true, kMetalVmPressureNormal, calm_swap));
    CHECK(metal_elastic_vision_return_bytes_calc(
              ext_1g, 0, false, true, true, kMetalVmPressureNormal, calm_swap,
              true, pre_wired, pre_wired + ext_1g) == 0);

    // Unknown pressure (0), CRITICAL (4), and invalid VM counters -> 0 credit, skip_cushion=false.
    for (uint32_t bad_p : {0u, kMetalVmPressureCritical}) {
        CHECK(!metal_elastic_vision_skip_cushion_calc(ext_1g, 0, true, true, true, bad_p, calm_swap));
        CHECK(metal_elastic_vision_return_bytes_calc(
                  ext_1g, 0, true, true, true, bad_p, calm_swap,
                  true, pre_wired, pre_wired + ext_1g) == 0);
    }
    CHECK(!metal_elastic_vision_skip_cushion_calc(ext_1g, 0, true, true, false, kMetalVmPressureNormal, calm_swap));
    CHECK(metal_elastic_vision_return_bytes_calc(
              ext_1g, 0, true, true, false, kMetalVmPressureNormal, calm_swap,
              true, pre_wired, pre_wired + ext_1g) == 0);

    // Swap >= pressure-aware calm ceiling -> 0 credit, skip_cushion=false.
    CHECK(!metal_elastic_vision_skip_cushion_calc(ext_1g, 0, true, true, true, kMetalVmPressureWarn, warn_ceil));
    CHECK(metal_elastic_vision_return_bytes_calc(
              ext_1g, 0, true, true, true, kMetalVmPressureWarn, warn_ceil,
              true, pre_wired, pre_wired + ext_1g) == 0);
    CHECK(!metal_elastic_vision_skip_cushion_calc(ext_1g, 0, true, true, true, kMetalVmPressureNormal, norm_ceil));
    CHECK(metal_elastic_vision_return_bytes_calc(
              ext_1g, 0, true, true, true, kMetalVmPressureNormal, norm_ceil,
              true, pre_wired, pre_wired + ext_1g) == 0);

    // Idempotent repeat / vision start (old_ext <= new_ext) -> 0 credit, skip_cushion=false.
    CHECK(!metal_elastic_vision_skip_cushion_calc(ext_1g, ext_1g, true, true, true, kMetalVmPressureNormal, calm_swap));
    CHECK(!metal_elastic_vision_skip_cushion_calc(0, 0, true, true, true, kMetalVmPressureNormal, calm_swap));
    CHECK(!metal_elastic_vision_skip_cushion_calc(0, ext_1g, true, true, true, kMetalVmPressureNormal, calm_swap));
    CHECK(!metal_elastic_vision_skip_cushion_calc(
        size_t(512) * MiB, ext_1g, true, true, true, kMetalVmPressureNormal, calm_swap));

    // Missing pre-vision baseline (has_pre_vision_vm=false) -> 0 credit, while skip_cushion stays true.
    CHECK(metal_elastic_vision_skip_cushion_calc(ext_1g, 0, true, true, true, kMetalVmPressureWarn, calm_swap));
    CHECK(metal_elastic_vision_return_bytes_calc(
              ext_1g, 0, true, true, true, kMetalVmPressureWarn, calm_swap,
              false, pre_wired, pre_wired + ext_1g) == 0);

    // Clean exit (post_exit_wired_bytes <= pre_vision_wired_bytes) -> 0 credit (no double-count), skip_cushion=true.
    CHECK(metal_elastic_vision_return_bytes_calc(
              ext_1g, 0, true, true, true, kMetalVmPressureNormal, calm_swap,
              true, pre_wired, pre_wired) == 0);
    CHECK(metal_elastic_vision_return_bytes_calc(
              ext_1g, 0, true, true, true, kMetalVmPressureNormal, calm_swap,
              true, pre_wired, pre_wired - size_t(128) * MiB) == 0);

    // Partial lag (+782 MiB wired delta vs 1024 MiB ask) -> returns exact 782 MiB (never over-credits 1024 MiB).
    const size_t lag_782 = size_t(782) * MiB;
    CHECK(metal_elastic_vision_return_bytes_calc(
              ext_1g, 0, true, true, true, kMetalVmPressureWarn, calm_swap,
              true, pre_wired, pre_wired + lag_782) == lag_782);

    // Full lag (+1400 MiB wired delta vs 1024 MiB ask) -> capped strictly at old_ext - new_ext (1024 MiB).
    CHECK(metal_elastic_vision_return_bytes_calc(
              ext_1g, 0, true, true, true, kMetalVmPressureNormal, calm_swap,
              true, pre_wired, pre_wired + size_t(1400) * MiB) == ext_1g);
    CHECK(metal_elastic_vision_return_bytes_calc(
              ext_1g, 0, true, true, true, kMetalVmPressureWarn, warn_ceil - 1,
              true, pre_wired, pre_wired + ext_1g) == ext_1g);

    // 2. metal_apply_refill_cushion_calc: legacy (-256 MiB), skip (0 loss), and cache_limit clamp.
    const size_t held = size_t(1024) * MiB;
    const size_t target = size_t(3072) * MiB;
    CHECK(metal_apply_refill_cushion_calc(target, held, SIZE_MAX, false, false) ==
          target - kMetalRefillCushionBytes);
    CHECK(metal_apply_refill_cushion_calc(target, held, SIZE_MAX, false, true) == target);
    CHECK(metal_apply_refill_cushion_calc(target, held, SIZE_MAX, true, true) == target);
    CHECK(metal_apply_refill_cushion_calc(target, held, size_t(2500) * MiB, false, false) ==
          size_t(2500) * MiB);
    CHECK(metal_apply_refill_cushion_calc(target, held, size_t(2500) * MiB, false, true) ==
          size_t(2500) * MiB);
    CHECK(metal_apply_refill_cushion_calc(size_t(400) * MiB, 0, SIZE_MAX, false, false) ==
          size_t(400) * MiB);
    CHECK(metal_apply_refill_cushion_calc(size_t(400) * MiB, 0, SIZE_MAX, true, false) ==
          size_t(400) * MiB - kMetalRefillCushionBytes);
    CHECK(metal_apply_refill_cushion_calc(size_t(400) * MiB, 0, SIZE_MAX, true, true) ==
          size_t(400) * MiB);

    // 3. Full 16 GiB elastic-vision return replay with stale XNU wired + compressor > 65%:
    //    returned_ext pending-free snapshot + skip_refill_cushion=true restores full pre-vision capacity.
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr size_t base_host_res = size_t(1536) * MiB;
    constexpr size_t non_cache = size_t(3200) * MiB;
    constexpr size_t old_ext = size_t(1024) * MiB;
    constexpr size_t new_ext = 0;
    const size_t cap16 = metal_small_ram_cap_for_calc(total_16g, 0, false, kMetalVmPressureWarn);
    const size_t pre_vision_target = cap16 - non_cache;
    const size_t held_with_vision = metal_effective_small_cap_calc(cap16, old_ext) - non_cache;
    CHECK(pre_vision_target - held_with_vision == old_ext);

    // Stale XNU VM right after vision child exits: wired (6200) + comp (4800) = 11000 MiB (> 65% of 16 GiB = 10649 MiB),
    // file_backed = 1200 MiB (< host_reserve 1536 MiB), reclaimable = 2600 MiB.
    // Legacy falls back strictly to file_backed (1200 MiB) because wired + comp > 65%, losing cache capacity.
    const MetalVmSample stale_vm{6200 * MiB, 4800 * MiB, 2600 * MiB, calm_swap, true, kMetalVmPressureWarn, 0};
    const size_t legacy_avail = *metal_small_ram_avail_from_vm_calc(
        1200 * MiB, total_16g, stale_vm.wired_bytes, stale_vm.reclaimable_bytes,
        stale_vm.compressor_bytes, stale_vm.swap_used_bytes, stale_vm.pressure_level);
    CHECK(legacy_avail == 1200 * MiB);
    const size_t legacy_host_room =
        legacy_avail + held_with_vision > base_host_res ? (legacy_avail + held_with_vision) - base_host_res : 0;
    const size_t legacy_target = metal_apply_refill_cushion_calc(
        std::min(pre_vision_target, legacy_host_room), held_with_vision, SIZE_MAX, false, false);
    CHECK(legacy_target < held_with_vision);
    CHECK(legacy_target < pre_vision_target);

    // With pre-vision baseline wired = 5176 MiB (1024 MiB lower than stale post-exit 6200 MiB):
    // returned_ext = 1024 MiB drops effective wired+comp to 9976 MiB (<= 65%) and raises reclaimable to 3624 MiB,
    // so host_room exceeds pre_vision_target; skip_refill_cushion=false still loses 256 MiB,
    // while skip_refill_cushion=true restores exact pre_vision_target (0 MiB loss).
    const bool skip_cushion = metal_elastic_vision_skip_cushion_calc(
        old_ext, new_ext, /*is_small_ram_tier=*/true, /*vision_return=*/true,
        stale_vm.valid, stale_vm.pressure_level, stale_vm.swap_used_bytes);
    CHECK(skip_cushion);
    const size_t returned_ext = metal_elastic_vision_return_bytes_calc(
        old_ext, new_ext, /*is_small_ram_tier=*/true, /*vision_return=*/true,
        stale_vm.valid, stale_vm.pressure_level, stale_vm.swap_used_bytes,
        /*has_pre_vision_vm=*/true, pre_wired, stale_vm.wired_bytes);
    CHECK(returned_ext == old_ext);
    const MetalPendingFreeSnapshot snap = metal_compose_pending_free_snapshot(
        MetalPendingFreeSnapshot{}, returned_ext, /*pageable_freed_bytes=*/0, 1200 * MiB, stale_vm);
    const auto avail_credited = metal_avail_with_pending_free_calc(
        1200 * MiB, total_16g, total_16g, stale_vm, /*use_small_ram_vm=*/true, snap);
    CHECK(avail_credited.has_value());
    const size_t credited_host_total = size_t(*avail_credited) + held_with_vision;
    const size_t credited_host_room =
        credited_host_total > base_host_res ? credited_host_total - base_host_res : 0;
    CHECK(credited_host_room >= pre_vision_target);
    const size_t credited_with_cushion = metal_apply_refill_cushion_calc(
        std::min(pre_vision_target, credited_host_room), held_with_vision, SIZE_MAX, false, /*skip=*/false);
    CHECK(credited_with_cushion == pre_vision_target - kMetalRefillCushionBytes);
    const size_t restored_target = metal_apply_refill_cushion_calc(
        std::min(pre_vision_target, credited_host_room), held_with_vision, SIZE_MAX, false, skip_cushion);
    CHECK(restored_target == pre_vision_target);
}

void test_elastic_uma_default_off_byte_identical() {
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr uint64_t total_64g = 64 * GiB;

    // 12 GiB static swap still clamps availability to file_backed when elastic_uma == false.
    const auto clamped_64 = metal_small_ram_avail_from_vm_calc(
        2 * GiB, total_64g, uint64_t(26552) * MiB, uint64_t(16896) * MiB,
        uint64_t(4997) * MiB, uint64_t(37263) * MiB, kMetalVmPressureNormal, /*elastic_uma=*/false);
    CHECK(clamped_64.has_value() && *clamped_64 == 2 * GiB);
    const auto clamped_64_default = metal_small_ram_avail_from_vm_calc(
        2 * GiB, total_64g, uint64_t(26552) * MiB, uint64_t(16896) * MiB,
        uint64_t(4997) * MiB, uint64_t(37263) * MiB, kMetalVmPressureNormal);
    CHECK(clamped_64_default == clamped_64);

    // 16 GiB keeps exact 48% cap (7,864 MiB) when elastic_uma == false.
    const size_t cap16_off = metal_small_ram_cap_for_calc(total_16g, 0, false, kMetalVmPressureNormal, false, false);
    const size_t cap16_def = metal_small_ram_cap_for_calc(total_16g, 0, false, kMetalVmPressureNormal);
    CHECK(cap16_off == cap16_def && (cap16_off >> 20) == 7864);
    const size_t cap16_sw6_off =
        metal_small_ram_cap_for_calc(total_16g, 6 * GiB, false, kMetalVmPressureNormal, false, false);
    CHECK(cap16_sw6_off < cap16_off);

    // +489 MiB swap_used fluctuation with swapout_delta = 0 still flags swap_growing when elastic_uma == false.
    const MetalVmSample jitter_vm{6000 * MiB, 3000 * MiB, 4000 * MiB, 6489 * MiB, true, kMetalVmPressureNormal, 100 * MiB};
    CHECK(metal_swap_is_growing_calc(jitter_vm, 6000 * MiB, 6000 * MiB, 100 * MiB, /*elastic_uma=*/false));
    CHECK(metal_swap_is_growing_calc(jitter_vm, 6000 * MiB, 6000 * MiB, 100 * MiB));

    // metal_used_non_cache_calc ignores process_phys_footprint when elastic_uma == false.
    CHECK(metal_used_non_cache_calc(size_t(5053) * MiB, size_t(4000) * MiB, size_t(128) * MiB,
                                    size_t(6095) * MiB, /*elastic_uma=*/false) == size_t(1181) * MiB);
}

void test_elastic_uma_64gib_replay() {
    constexpr uint64_t total_64g = 64 * GiB;
    constexpr uint64_t wired = uint64_t(26552) * MiB;       // ~25.93 GiB (40.5%)
    constexpr uint64_t compressor = uint64_t(4997) * MiB;   // ~4.88 GiB (7.6%)
    constexpr uint64_t swap_used = uint64_t(37263) * MiB;   // idle background swap >= 12 GiB
    constexpr uint64_t file_backed = 2 * GiB;               // < 4 GiB reserve -> deadlock without elastic UMA
    constexpr uint64_t reclaimable = uint64_t(16896) * MiB; // 16.5 GiB

    // Off: clamped to file_backed (2 GiB < 4 GiB reserve -> 0 MiB host room deadlock).
    const auto off_avail = metal_small_ram_avail_from_vm_calc(
        file_backed, total_64g, wired, reclaimable, compressor, swap_used, kMetalVmPressureNormal, false);
    CHECK(off_avail.has_value() && *off_avail == file_backed);
    CHECK(*off_avail < kMetalHostReserveBytes);

    // On: decouples static swap -> returns 16.5 GiB (> 12 GiB headroom).
    const auto on_avail = metal_elastic_host_avail_from_vm_calc(
        file_backed, total_64g, wired, reclaimable, compressor, swap_used, kMetalVmPressureNormal);
    CHECK(on_avail.has_value() && *on_avail == reclaimable);
    CHECK(*on_avail - kMetalHostReserveBytes > 12 * GiB);

    // Pending-free helper forwards elastic_uma seamlessly on 64 GiB.
    const MetalVmSample vm_64g{wired, compressor, reclaimable, swap_used, true, kMetalVmPressureNormal, 50 * MiB};
    const MetalPendingFreeSnapshot pfree{size_t(512) * MiB, file_backed, vm_64g};
    const auto pf_off = metal_avail_with_pending_free_calc(
        file_backed, total_64g, total_64g, vm_64g, /*use_small_ram_vm=*/true, pfree, /*elastic_uma=*/false);
    const auto pf_on = metal_avail_with_pending_free_calc(
        file_backed, total_64g, total_64g, vm_64g, /*use_small_ram_vm=*/true, pfree, /*elastic_uma=*/true);
    CHECK(pf_off.has_value() && *pf_off == file_backed + size_t(512) * MiB);
    CHECK(pf_on.has_value() && *pf_on == reclaimable + size_t(512) * MiB);

    // Hard OOM fallbacks STILL clamp strictly to file_backed even when elastic_uma == true:
    //   1) pressure == CRITICAL (4)
    CHECK(*metal_elastic_host_avail_from_vm_calc(
              file_backed, total_64g, wired, reclaimable, compressor, swap_used, kMetalVmPressureCritical) ==
          file_backed);
    //   2) wired > 55% (35.2 GiB)
    CHECK(*metal_elastic_host_avail_from_vm_calc(
              file_backed, total_64g, 36 * GiB, reclaimable, 2 * GiB, swap_used, kMetalVmPressureNormal) ==
          file_backed);
    //   3) wired + compressor > 65% (41.6 GiB)
    CHECK(*metal_elastic_host_avail_from_vm_calc(
              file_backed, total_64g, 30 * GiB, reclaimable, 12 * GiB, swap_used, kMetalVmPressureNormal) ==
          file_backed);

    // Small-RAM cap remains SIZE_MAX on 64 GiB.
    CHECK(metal_small_ram_cap_for_calc(total_64g, swap_used, false, kMetalVmPressureNormal, false, true) == SIZE_MAX);

    // Growth evaluation on 64 GiB with 37 GiB static swap: off blocks with vm-pressure; on grows cleanly (<= 1 GiB step).
    MetalMindInput in{};
    in.held_cache_bytes = 20 * GiB;
    in.free_vram_bytes = 24 * GiB;
    in.reserve_bytes = size_t(512) * MiB;
    in.base_host_reserve_bytes = kMetalHostReserveBytes;
    in.total_ram_bytes = total_64g;
    in.vm = vm_64g;
    in.host_avail_bytes = on_avail;
    in.allow_grow = true;
    in.growth_samples = 0;
    in.elastic_uma = false;
    const MetalMindResult r_off = metal_evaluate_mind_calc(in);
    CHECK(r_off.action == MetalMindAction::None && std::strcmp(r_off.reason, "vm-pressure") == 0);
    in.elastic_uma = true;
    const MetalMindResult r_on = metal_evaluate_mind_calc(in);
    CHECK(r_on.action == MetalMindAction::Grow);
    CHECK(r_on.target_bytes == in.held_cache_bytes + kMetalMaxGrowStepBytes);
}

void test_elastic_uma_16gib_and_18_to_24gib_tier() {
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr uint64_t total_18g = 18 * GiB;
    constexpr uint64_t total_24g = 24 * GiB;

    // 16 GiB calibrated cap with static 6 GiB swap: 55% = 9,011 MiB (<= 9,216 MiB / 9.00 GiB).
    for (uint32_t lvl : {kMetalVmPressureNormal, kMetalVmPressureWarn}) {
        const size_t cap = metal_small_ram_cap_for_calc(total_16g, 6 * GiB, /*swap_growing=*/false, lvl, false, true);
        CHECK((cap >> 20) == 9011);
        CHECK(cap <= kMetalElastic16GbMaxFootprintBytes);
        CHECK(cap < size_t(9216) * MiB);
    }

    // Untracked footprint guard: metal_non_cache=1,053 MiB, host_own=128 MiB, phys_footprint=2,095 MiB + held.
    constexpr size_t held = size_t(6700) * MiB;
    constexpr size_t metal_alloc = held + size_t(1053) * MiB;
    constexpr size_t host_own = size_t(128) * MiB;
    constexpr size_t phys_fp = held + size_t(2095) * MiB;
    CHECK(metal_used_non_cache_calc(metal_alloc, held, host_own, phys_fp, true) == size_t(2095) * MiB);
    // When phys_fp is 0 or below tracked, falls back to tracked (1,181 MiB).
    CHECK(metal_used_non_cache_calc(metal_alloc, held, host_own, 0, true) == size_t(1181) * MiB);
    CHECK(metal_used_non_cache_calc(metal_alloc, held, host_own, held + size_t(1000) * MiB, true) ==
          size_t(1181) * MiB);
    // Overflow saturation check.
    CHECK(metal_used_non_cache_calc(SIZE_MAX, 0, size_t(128) * MiB, 0, true) == SIZE_MAX);

    // Exact cap_target matches 9,011 - 2,095 = 6,916 MiB.
    MetalMindInput in{};
    in.held_cache_bytes = held;
    in.metal_allocated_bytes = metal_alloc;
    in.host_footprint_bytes = host_own;
    in.process_phys_footprint_bytes = phys_fp;
    in.free_vram_bytes = 10 * GiB;
    in.reserve_bytes = size_t(256) * MiB;
    in.base_host_reserve_bytes = metal_host_reserve_for_ram_calc(total_16g);
    in.total_ram_bytes = total_16g;
    in.vm = {5000 * MiB, 3000 * MiB, 8000 * MiB, 6 * GiB, true, kMetalVmPressureNormal, 100 * MiB};
    in.host_avail_bytes = 8000 * MiB;
    in.allow_grow = false;
    in.elastic_uma = true;
    const MetalMindResult res = metal_evaluate_mind_calc(in);
    CHECK((res.cap_target >> 20) == 6916);
    CHECK(res.action == MetalMindAction::None);

    // Static +489 MiB swap_used jump with swapout_delta = 0: zero swap_growing, zero expert cliff!
    const MetalVmSample jump_vm{5000 * MiB, 3000 * MiB, 8000 * MiB, 6489 * MiB, true, kMetalVmPressureNormal, 100 * MiB};
    CHECK(!metal_swap_is_growing_calc(jump_vm, 6000 * MiB, 6000 * MiB, 100 * MiB, /*elastic_uma=*/true));
    const size_t cap_after_jump =
        metal_small_ram_cap_for_calc(total_16g, jump_vm.swap_used_bytes, false, kMetalVmPressureNormal, false, true);
    CHECK((cap_after_jump >> 20) == 9011);

    // CRITICAL under static 12 GiB swap (no active swapout/thrash): trims 1 GiB, not 2 GiB.
    const size_t cap_crit_calm =
        metal_small_ram_cap_for_calc(total_16g, 12 * GiB, false, kMetalVmPressureCritical, false, true);
    const size_t cap_crit_thrash =
        metal_small_ram_cap_for_calc(total_16g, 12 * GiB, true, kMetalVmPressureCritical, true, true);
    CHECK((cap_crit_calm >> 20) == 9011 - 1024);
    CHECK((cap_crit_thrash >> 20) == 9011 - 2048);

    // 18..24 GiB stays conservative 48% while decoupling static swap.
    for (uint64_t ram : {total_18g, total_24g}) {
        const size_t expected_48 = size_t((ram / 100) * 48 + ((ram % 100) * 48) / 100);
        const size_t cap = metal_small_ram_cap_for_calc(ram, 12 * GiB, false, kMetalVmPressureNormal, false, true);
        CHECK(cap == expected_48);
    }
}

void test_elastic_uma_perturbation_and_anti_sawtooth_replay() {
    constexpr uint64_t total_16g = 16 * GiB;
    const size_t base_cap =
        metal_small_ram_cap_for_calc(total_16g, 6 * GiB, false, kMetalVmPressureNormal, false, true);
    constexpr size_t non_cache_metal = size_t(1053) * MiB;
    constexpr size_t host_own = size_t(128) * MiB;
    constexpr size_t non_cache_phys = size_t(2095) * MiB;
    const size_t steady_held = base_cap - non_cache_phys; // ~6,916 MiB -> ~8.80 GiB footprint

    auto make_in = [&](size_t held, uint64_t swapout_b, uint32_t pressure, bool severe) {
        MetalMindInput in{};
        in.held_cache_bytes = held;
        in.metal_allocated_bytes = held + non_cache_metal;
        in.host_footprint_bytes = host_own;
        in.process_phys_footprint_bytes = held + non_cache_phys;
        in.free_vram_bytes = 12 * GiB;
        in.reserve_bytes = size_t(256) * MiB;
        in.base_host_reserve_bytes = metal_host_reserve_for_ram_calc(total_16g);
        in.total_ram_bytes = total_16g;
        in.vm = {5000 * MiB, 3000 * MiB, 8000 * MiB, 6 * GiB, true, pressure, swapout_b};
        in.host_avail_bytes = 8000 * MiB;
        in.allow_grow = true;
        in.swap_growing = metal_swap_is_growing_calc(in.vm, 6 * GiB, 6 * GiB, 100 * MiB, /*elastic_uma=*/true);
        in.severe_swap_thrash = severe;
        in.elastic_uma = true;
        return in;
    };

    // Step 1: mid_gen = true, swapout_delta = 64 MiB, pressure = 2 -> defer-midgen!
    MetalMindInput s1 = make_in(steady_held, 164 * MiB, kMetalVmPressureWarn, false);
    CHECK(s1.swap_growing);
    s1.mid_gen = true;
    const MetalMindResult r1 = metal_evaluate_mind_calc(s1);
    CHECK(r1.action == MetalMindAction::None && std::strcmp(r1.reason, "defer-midgen") == 0);

    // Step 2a: mid_gen = true, pressure = 4 (CRITICAL) -> shrinks immediately!
    MetalMindInput s2a = make_in(steady_held, 164 * MiB, kMetalVmPressureCritical, false);
    s2a.mid_gen = true;
    const MetalMindResult r2a = metal_evaluate_mind_calc(s2a);
    CHECK(r2a.action == MetalMindAction::Shrink && std::strcmp(r2a.reason, "critical") == 0);
    CHECK(r2a.target_bytes == steady_held - size_t(2) * GiB);

    // Step 2b: mid_gen = true, target == 0 -> shrinks immediately!
    MetalMindInput s2b = make_in(size_t(400) * MiB, 164 * MiB, kMetalVmPressureWarn, false);
    s2b.mid_gen = true;
    s2b.host_avail_bytes = 0;
    const MetalMindResult r2b = metal_evaluate_mind_calc(s2b);
    CHECK(r2b.action == MetalMindAction::Shrink && std::strcmp(r2b.reason, "hard-deficit") == 0 &&
          r2b.target_bytes == 0);

    // Step 3: mid_gen = false, swapout_delta = 64 MiB, pressure = 2 -> smooth 768 MiB cap trim.
    MetalMindInput s3 = make_in(steady_held, 164 * MiB, kMetalVmPressureWarn, false);
    s3.mid_gen = false;
    const MetalMindResult r3 = metal_evaluate_mind_calc(s3);
    CHECK(r3.action == MetalMindAction::Shrink && std::strcmp(r3.reason, "shrink-cap") == 0);
    CHECK(r3.target_bytes == steady_held - size_t(kMetalElasticMildSwapTrimBytes));

    // Step 4: mid_gen = false, swapout_delta = 256 MiB severe -> full 2 GiB cap trim.
    MetalMindInput s4 = make_in(steady_held, 356 * MiB, kMetalVmPressureWarn, true);
    s4.mid_gen = false;
    const MetalMindResult r4 = metal_evaluate_mind_calc(s4);
    CHECK(r4.action == MetalMindAction::Shrink && std::strcmp(r4.reason, "shrink-cap") == 0);
    CHECK(r4.target_bytes == steady_held - size_t(2) * GiB);

    // Step 5: post-grow jitter with shrink_cooldown = true (45s) -> blocks non-emergency shrink.
    MetalMindInput s5 = make_in(steady_held, 164 * MiB, kMetalVmPressureWarn, false);
    s5.shrink_cooldown = true;
    const MetalMindResult r5 = metal_evaluate_mind_calc(s5);
    CHECK(r5.action == MetalMindAction::None && std::strcmp(r5.reason, "grow-shrink-cooldown") == 0);

    // Step 6: external exits (held = r4.target_bytes): 30s growth cooldown -> 2x calm samples -> <= 1 GiB grow with >= 512 MiB cliff margin.
    MetalMindInput s6 = make_in(r4.target_bytes, 100 * MiB, kMetalVmPressureNormal, false);
    CHECK(!s6.swap_growing);
    s6.growth_cooldown = true;
    const MetalMindResult r6_cd = metal_evaluate_mind_calc(s6);
    CHECK(r6_cd.action == MetalMindAction::None && std::strcmp(r6_cd.reason, "cooldown") == 0);

    s6.growth_cooldown = false;
    s6.growth_samples = 0;
    const MetalMindResult r6_c1 = metal_evaluate_mind_calc(s6);
    CHECK(r6_c1.action == MetalMindAction::None && std::strcmp(r6_c1.reason, "confirm-sample") == 0 &&
          r6_c1.next_growth_samples == 1);

    s6.growth_samples = 1;
    s6.growth_sample_due = false;
    const MetalMindResult r6_wait = metal_evaluate_mind_calc(s6);
    CHECK(r6_wait.action == MetalMindAction::None && std::strcmp(r6_wait.reason, "confirm-sample") == 0);

    s6.growth_sample_due = true;
    const MetalMindResult r6_grow = metal_evaluate_mind_calc(s6);
    CHECK(r6_grow.action == MetalMindAction::Grow);
    CHECK(r6_grow.target_bytes == s6.held_cache_bytes + kMetalMaxGrowStepBytes);
    CHECK(r6_grow.cap_target - r6_grow.target_bytes >= kMetalGrowHeadroomBytes);
}

void test_elastic_uma_end_read_reclaim_high_static_swap() {
    constexpr size_t kHeld = size_t(2000) * MiB;
    MetalEndReadReclaimInput in{};
    in.allow_refill = true;
    in.held_cache_bytes = kHeld;
    in.target_cache_bytes = kHeld + size_t(2000) * MiB;
    in.freed_prompt_bytes = size_t(1024) * MiB;
    in.peak_cache_bytes = kHeld;
    in.eff_pressure = kMetalVmPressureNormal;
    in.swap_growing = false;
    in.all_cached = false;
    in.unclamp = true;
    in.allow_swap_reclaim = true;
    in.vm_valid = true;
    in.swap_used_bytes = uint64_t(37263) * MiB;
    in.settled_from_critical = false;
    in.elastic_uma = true;

    // Healthy non-growing static high swap: allowed.
    const MetalEndReadReclaimResult r_calm = metal_evaluate_end_read_reclaim_calc(in);
    CHECK(r_calm.should_grow && r_calm.target_bytes == kHeld + size_t(2000) * MiB &&
          std::strcmp(r_calm.reason, "end-read-reclaim") == 0);

    // Active swap_growing with high static swap at NORMAL pressure: elastic_uma skips swap-ceiling, keeps net-negative cap.
    MetalEndReadReclaimInput sg = in;
    sg.swap_growing = true;
    sg.eff_pressure = kMetalVmPressureNormal;
    const MetalEndReadReclaimResult r_sg_on = metal_evaluate_end_read_reclaim_calc(sg);
    CHECK(r_sg_on.should_grow && r_sg_on.target_bytes == kHeld + size_t(768) * MiB &&
          std::strcmp(r_sg_on.reason, "end-read-swap-reclaim") == 0);
    sg.elastic_uma = false;
    const MetalEndReadReclaimResult r_sg_off = metal_evaluate_end_read_reclaim_calc(sg);
    CHECK(!r_sg_off.should_grow && std::strcmp(r_sg_off.reason, "swap-ceiling") == 0);

    // Still blocks CRITICAL, !vm_valid, and freed_prompt < 512 MiB under elastic_uma.
    MetalEndReadReclaimInput crit = in;
    crit.eff_pressure = kMetalVmPressureCritical;
    CHECK(!metal_evaluate_end_read_reclaim_calc(crit).should_grow);

    MetalEndReadReclaimInput novm = in;
    novm.swap_growing = true;
    novm.vm_valid = false;
    const MetalEndReadReclaimResult r_novm = metal_evaluate_end_read_reclaim_calc(novm);
    CHECK(!r_novm.should_grow && std::strcmp(r_novm.reason, "vm-unavailable") == 0);

    MetalEndReadReclaimInput small = in;
    small.swap_growing = true;
    small.freed_prompt_bytes = size_t(511) * MiB;
    CHECK(!metal_evaluate_end_read_reclaim_calc(small).should_grow);

    // settled_from_critical with high static swap at NORMAL pressure still enforces net-negative cap.
    MetalEndReadReclaimInput settled = in;
    settled.settled_from_critical = true;
    settled.eff_pressure = kMetalVmPressureNormal;
    const MetalEndReadReclaimResult r_settled = metal_evaluate_end_read_reclaim_calc(settled);
    CHECK(r_settled.should_grow && r_settled.target_bytes == kHeld + size_t(768) * MiB &&
          std::strcmp(r_settled.reason, "end-read-swap-reclaim") == 0);
}

void test_elastic_uma_review_fixes() {
    // 1. metal_swapout_calm_for_rebaseline_calc:
    //    - elastic_uma = true blocks re-baseline on continuous <= 32 MiB/poll swapout (+30 MiB).
    CHECK(!metal_swapout_calm_for_rebaseline_calc(
        /*elastic_uma=*/true, 130 * MiB, 100 * MiB, 6 * GiB, 6 * GiB));
    //    - elastic_uma = true allows re-baseline when swapout is flat even with +16 MiB static swap_used jitter.
    CHECK(metal_swapout_calm_for_rebaseline_calc(
        /*elastic_uma=*/true, 100 * MiB, 100 * MiB, 6 * GiB + 16 * MiB, 6 * GiB));
    //    - elastic_uma = true allows first sample (prev_swapout == UINT64_MAX) and falling swapout.
    CHECK(metal_swapout_calm_for_rebaseline_calc(
        /*elastic_uma=*/true, 100 * MiB, UINT64_MAX, 6 * GiB + 16 * MiB, UINT64_MAX));
    CHECK(metal_swapout_calm_for_rebaseline_calc(
        /*elastic_uma=*/true, 90 * MiB, 100 * MiB, 6 * GiB + 16 * MiB, 6 * GiB));
    //    - elastic_uma = false preserves legacy behavior (+30 MiB swapout with flat swap_used -> true; jitter -> false).
    CHECK(metal_swapout_calm_for_rebaseline_calc(
        /*elastic_uma=*/false, 130 * MiB, 100 * MiB, 6 * GiB, 6 * GiB));
    CHECK(!metal_swapout_calm_for_rebaseline_calc(
        /*elastic_uma=*/false, 100 * MiB, 100 * MiB, 6 * GiB + 16 * MiB, 6 * GiB));
    CHECK(!metal_swapout_calm_for_rebaseline_calc(
        /*elastic_uma=*/false, 133 * MiB, 100 * MiB, 6 * GiB, 6 * GiB));

    // 2. end_read() swap-trimmed cap clamp simulation (elastic_uma = true, 16 GiB, swap_growing = true, non_cache = 2,095 MiB):
    //    raw_target starts at calm 6,916 MiB and MUST be clamped to 6,148 MiB (768 MiB mild trim).
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr size_t held = size_t(6000) * MiB;
    constexpr size_t metal_alloc = held + size_t(1053) * MiB;
    constexpr size_t host_own = size_t(128) * MiB;
    constexpr size_t phys_fp = held + size_t(2095) * MiB;
    const size_t calm_cap =
        metal_small_ram_cap_for_calc(total_16g, 6 * GiB, /*swap_growing=*/false, kMetalVmPressureWarn, false, true);
    const size_t used_non_cache = metal_used_non_cache_calc(metal_alloc, held, host_own, phys_fp, true);
    const size_t calm_raw_target = calm_cap > used_non_cache ? calm_cap - used_non_cache : 0;
    CHECK((calm_raw_target >> 20) == 6916);
    const size_t trimmed_cap =
        metal_small_ram_cap_for_calc(total_16g, 6 * GiB, /*swap_growing=*/true, kMetalVmPressureWarn, false, true);
    const size_t trimmed_cap_target = trimmed_cap > used_non_cache ? trimmed_cap - used_non_cache : 0;
    const size_t clamped_raw_target = std::min(calm_raw_target, trimmed_cap_target);
    CHECK((clamped_raw_target >> 20) == 6148);

    // 3. Lower phys_footprint inputs never drop used_non_cache below tracked (metal_non_cache + host_own = 1,181 MiB).
    const size_t tracked = size_t(1181) * MiB;
    const uint64_t unreturned_large = 3000 * MiB;
    const size_t adj_phys_partial =
        uint64_t(phys_fp) > size_t(500) * MiB ? phys_fp - size_t(500) * MiB : 0;
    CHECK(metal_used_non_cache_calc(metal_alloc, held, host_own, adj_phys_partial, true) ==
          size_t(1595) * MiB);
    const size_t adj_phys_floor =
        uint64_t(phys_fp) > unreturned_large ? phys_fp - size_t(unreturned_large) : 0;
    CHECK(metal_used_non_cache_calc(metal_alloc, held, host_own, adj_phys_floor, true) == tracked);
    CHECK(metal_used_non_cache_calc(metal_alloc, held, host_own, 0, true) == tracked);
}

void test_elastic_uma_warn_and_compressor_grow_pause() {
    constexpr uint64_t total_16g = 16 * GiB;
    const uint64_t comp_limit_16g =
        (total_16g / 100) * kMetalElasticGrowMaxCompPct +
        ((total_16g % 100) * kMetalElasticGrowMaxCompPct) / 100;
    const uint64_t comp_36pct = (total_16g / 100) * 36 + ((total_16g % 100) * 36) / 100;
    const uint64_t comp_40pct = (total_16g / 100) * 40 + ((total_16g % 100) * 40) / 100;

    auto make_mind = [&](bool elastic_uma, size_t held, uint32_t pressure, uint64_t comp_b, uint64_t wired_b) {
        MetalMindInput in{};
        in.held_cache_bytes = held;
        in.metal_allocated_bytes = held + size_t(1000) * MiB;
        in.host_footprint_bytes = size_t(128) * MiB;
        in.process_phys_footprint_bytes = held + size_t(1128) * MiB;
        in.free_vram_bytes = 10 * GiB;
        in.reserve_bytes = size_t(256) * MiB;
        in.base_host_reserve_bytes = metal_host_reserve_for_ram_calc(total_16g);
        in.total_ram_bytes = total_16g;
        in.vm = {wired_b, comp_b, 8000 * MiB, 0, true, pressure, 100 * MiB};
        in.host_avail_bytes = 8000 * MiB;
        in.allow_grow = true;
        in.growth_samples = 1;
        in.growth_sample_due = true;
        in.elastic_uma = elastic_uma;
        return in;
    };

    // 1. elastic_uma == true does NOT shrink at WARN (2) or compressor == 40% (wired + comp <= 65%, !swap_growing).
    const MetalMindResult no_shrink =
        metal_evaluate_mind_calc(make_mind(true, size_t(7500) * MiB, kMetalVmPressureWarn, comp_40pct, 3000 * MiB));
    CHECK(no_shrink.action == MetalMindAction::None);

    // 2. elastic_uma == true blocks grow-headroom ("vm-pressure", next_growth_samples == 0) at WARN even with comp == 0.
    const MetalMindResult block_warn =
        metal_evaluate_mind_calc(make_mind(true, size_t(3000) * MiB, kMetalVmPressureWarn, 0, 3000 * MiB));
    CHECK(block_warn.action == MetalMindAction::None && block_warn.next_growth_samples == 0 &&
          std::strcmp(block_warn.reason, "vm-pressure") == 0);

    // 3. elastic_uma == true blocks growth at NORMAL with compressor == 36% and resumes at exact 35% boundary.
    const MetalMindResult block_comp =
        metal_evaluate_mind_calc(make_mind(true, size_t(3000) * MiB, kMetalVmPressureNormal, comp_36pct, 3000 * MiB));
    CHECK(block_comp.action == MetalMindAction::None && block_comp.next_growth_samples == 0 &&
          std::strcmp(block_comp.reason, "vm-pressure") == 0);
    const MetalMindResult block_comp_plus1 = metal_evaluate_mind_calc(
        make_mind(true, size_t(3000) * MiB, kMetalVmPressureNormal, comp_limit_16g + 1, 3000 * MiB));
    CHECK(block_comp_plus1.action == MetalMindAction::None && block_comp_plus1.next_growth_samples == 0 &&
          std::strcmp(block_comp_plus1.reason, "vm-pressure") == 0);
    const MetalMindResult allow_comp_exact = metal_evaluate_mind_calc(
        make_mind(true, size_t(3000) * MiB, kMetalVmPressureNormal, comp_limit_16g, 3000 * MiB));
    CHECK(allow_comp_exact.action == MetalMindAction::Grow &&
          std::strcmp(allow_comp_exact.reason, "grow-headroom") == 0);

    // 4. elastic_uma == false stays unchanged (still allows grow at WARN and comp == 40% when wired + comp <= 65%).
    const MetalMindResult legacy_grow =
        metal_evaluate_mind_calc(make_mind(false, size_t(3000) * MiB, kMetalVmPressureWarn, comp_40pct, 3000 * MiB));
    CHECK(legacy_grow.action == MetalMindAction::Grow && std::strcmp(legacy_grow.reason, "grow-headroom") == 0);

    // 5. metal_evaluate_end_read_reclaim_calc() under elastic_uma:
    //    blocks at WARN or compressor == 36%, allows at NORMAL + exact 35%, skips pct check when total_ram_bytes == 0.
    constexpr size_t kHeld = size_t(2000) * MiB;
    MetalEndReadReclaimInput rin{};
    rin.allow_refill = true;
    rin.held_cache_bytes = kHeld;
    rin.target_cache_bytes = kHeld + size_t(2000) * MiB;
    rin.freed_prompt_bytes = size_t(1024) * MiB;
    rin.peak_cache_bytes = kHeld;
    rin.eff_pressure = kMetalVmPressureWarn;
    rin.swap_growing = false;
    rin.all_cached = false;
    rin.unclamp = true;
    rin.allow_swap_reclaim = true;
    rin.vm_valid = true;
    rin.swap_used_bytes = 6 * GiB;
    rin.settled_from_critical = false;
    rin.elastic_uma = true;
    rin.compressor_bytes = 0;
    rin.total_ram_bytes = total_16g;

    const MetalEndReadReclaimResult er_warn = metal_evaluate_end_read_reclaim_calc(rin);
    CHECK(!er_warn.should_grow && std::strcmp(er_warn.reason, "vm-pressure") == 0);

    rin.eff_pressure = kMetalVmPressureNormal;
    rin.compressor_bytes = comp_36pct;
    const MetalEndReadReclaimResult er_comp36 = metal_evaluate_end_read_reclaim_calc(rin);
    CHECK(!er_comp36.should_grow && std::strcmp(er_comp36.reason, "vm-pressure") == 0);

    rin.compressor_bytes = comp_limit_16g;
    const MetalEndReadReclaimResult er_comp35 = metal_evaluate_end_read_reclaim_calc(rin);
    CHECK(er_comp35.should_grow && std::strcmp(er_comp35.reason, "end-read-reclaim") == 0);

    rin.compressor_bytes = comp_40pct;
    rin.total_ram_bytes = 0;
    const MetalEndReadReclaimResult er_zero_ram = metal_evaluate_end_read_reclaim_calc(rin);
    CHECK(er_zero_ram.should_grow && std::strcmp(er_zero_ram.reason, "end-read-reclaim") == 0);

    // elastic_uma == false ignores WARN / comp_40pct.
    rin.elastic_uma = false;
    rin.eff_pressure = kMetalVmPressureWarn;
    rin.total_ram_bytes = total_16g;
    const MetalEndReadReclaimResult er_legacy = metal_evaluate_end_read_reclaim_calc(rin);
    CHECK(er_legacy.should_grow && std::strcmp(er_legacy.reason, "end-read-reclaim") == 0);
}

// Seam #1: 16 GiB 64K elastic-vision return replay under STRATA_METAL_ELASTIC_UMA=1.
// Verifies that vision_return enforces the exact WARN / compressor > 35% grow-pause guard,
// never skips kMetalRefillCushionBytes (0-cushion refill), respects kMetalElastic16GbMaxFootprintBytes
// (9.00 GiB) + live phys_footprint non-cache accounting, and never reverse-grows on ext increase.
void test_elastic_uma_seam1_vision_return_warn_comp_and_footprint_cap() {
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr size_t old_ext = size_t(1024) * MiB;
    constexpr size_t new_ext = 0;
    constexpr size_t held = size_t(5250) * MiB;             // ~4,727 experts resident during vision
    constexpr size_t used_non_cache = size_t(3194) * MiB;   // 2,996 MiB Metal non-cache + 197 MiB host
    constexpr uint64_t pre_wired = uint64_t(5176) * MiB;
    constexpr uint64_t post_wired = uint64_t(6200) * MiB;   // +1,024 MiB lagging post-vision wired
    constexpr uint64_t comp_ok = uint64_t(4800) * MiB;      // 29.3% <= 35%
    const uint64_t comp_limit =
        (total_16g / 100) * kMetalElasticGrowMaxCompPct +
        ((total_16g % 100) * kMetalElasticGrowMaxCompPct) / 100;
    const uint64_t comp_36pct = (total_16g / 100) * 36 + ((total_16g % 100) * 36) / 100;
    const size_t cap16 = metal_small_ram_cap_for_calc(total_16g, 6232 * MiB, false, kMetalVmPressureNormal, false, true);
    CHECK((cap16 >> 20) == 9011);
    CHECK(cap16 <= kMetalElastic16GbMaxFootprintBytes);
    const size_t cap_target = cap16 - used_non_cache;       // 5,817 MiB (un-cushioned 55% cap)

    auto make_resize_in = [&](uint32_t pressure, uint64_t comp_b, uint64_t wired_b, size_t ret_ext) {
        MetalResizeCacheActionInput in{};
        in.old_ext_bytes = old_ext;
        in.new_ext_bytes = new_ext;
        in.vision_return = true;
        in.elastic_uma = true;
        in.total_ram_bytes = total_16g;
        in.vm = {wired_b, comp_b, 2600 * MiB, 6232 * MiB, true, pressure, 100 * MiB};
        in.swap_growing = false;
        in.severe_swap_thrash = false;
        in.returned_ext_bytes = ret_ext;
        in.held_cache_bytes = held;
        in.raw_target_bytes = cap_target; // even if caller passes untrimmed/un-cushioned 55% cap target
        in.elastic_cap_target_bytes = cap_target;
        in.cache_limit_bytes = SIZE_MAX;
        return in;
    };

    // 1. Live 16 GiB 64K vision-return repro at pressure == WARN (2), swap == 6,232 MiB:
    //    - skip_cushion MUST be FALSE (never 0-cushion under elastic_uma).
    //    - returned_ext IS decoupled from Grow pause (still credits lagging post-vision wired bytes so
    //      stale wired+comp > 65% does not trigger spurious Shrink!).
    //    - Grow itself MUST pause at held ("vm-pressure").
    CHECK(!metal_elastic_vision_skip_cushion_calc(
        old_ext, new_ext, /*is_small=*/true, /*vision_return=*/true, /*vm_valid=*/true,
        kMetalVmPressureWarn, 6232 * MiB, /*elastic_uma=*/true, /*swap_growing=*/false, comp_ok, total_16g));
    const size_t ret_warn = metal_elastic_vision_return_bytes_calc(
        old_ext, new_ext, /*is_small=*/true, /*vision_return=*/true, /*vm_valid=*/true,
        kMetalVmPressureWarn, 6232 * MiB, /*has_pre=*/true, pre_wired, post_wired,
        /*elastic_uma=*/true, /*swap_growing=*/false, comp_ok, total_16g);
    CHECK(ret_warn == old_ext);
    const MetalResizeCacheActionResult r_warn =
        metal_evaluate_resize_cache_action_calc(make_resize_in(kMetalVmPressureWarn, comp_ok, post_wired, ret_warn));
    CHECK(r_warn.action == MetalMindAction::None);
    CHECK(r_warn.target_bytes == held);
    CHECK(std::strcmp(r_warn.reason, "vm-pressure") == 0);

    // 2. CRITICAL (4), unknown (0), and !vm.valid block BOTH wired credit and regrowth strictly.
    for (uint32_t bad_p : {0u, kMetalVmPressureCritical}) {
        CHECK(metal_elastic_vision_return_bytes_calc(
                  old_ext, new_ext, true, true, true, bad_p, 6232 * MiB,
                  true, pre_wired, post_wired, true, false, comp_ok, total_16g) == 0);
        const MetalResizeCacheActionResult rb =
            metal_evaluate_resize_cache_action_calc(make_resize_in(bad_p, comp_ok, pre_wired, 0));
        CHECK(rb.action == MetalMindAction::None && rb.target_bytes == held &&
              std::strcmp(rb.reason, "vm-pressure") == 0);
    }
    MetalResizeCacheActionInput inv_vm = make_resize_in(kMetalVmPressureNormal, comp_ok, pre_wired, 0);
    inv_vm.vm.valid = false;
    const MetalResizeCacheActionResult r_inv = metal_evaluate_resize_cache_action_calc(inv_vm);
    CHECK(r_inv.action == MetalMindAction::None && r_inv.target_bytes == held &&
          std::strcmp(r_inv.reason, "vm-unavailable") == 0);

    // 3. NORMAL pressure with compressor > 35% (36% and comp_limit + 1):
    //    returned_ext still credits lagging wired bytes (prevents spurious Shrink), while Grow stays paused!
    for (uint64_t bad_comp : {comp_36pct, comp_limit + 1}) {
        const size_t ret_comp = metal_elastic_vision_return_bytes_calc(
            old_ext, new_ext, true, true, true, kMetalVmPressureNormal, 6232 * MiB,
            true, pre_wired, post_wired, true, false, bad_comp, total_16g);
        CHECK(ret_comp == old_ext);
        const MetalResizeCacheActionResult r_comp =
            metal_evaluate_resize_cache_action_calc(make_resize_in(kMetalVmPressureNormal, bad_comp, post_wired, ret_comp));
        CHECK(r_comp.action == MetalMindAction::None && r_comp.target_bytes == held &&
              std::strcmp(r_comp.reason, "vm-pressure") == 0);
    }

    // 4. NORMAL pressure + exact 35% compressor boundary + !swap_growing:
    //    - skip_cushion stays FALSE (NEVER regrow with 0 cushion under elastic_uma!).
    //    - returned_ext credits lagging post-vision wired bytes (1,024 MiB), bringing eff_wired + comp <= 65%.
    //    - Growth is strictly capped at cap_target - kMetalRefillCushionBytes (256 MiB cushion),
    //      keeping projected footprint (used_non_cache + target) strictly <= 8,755 MiB < 9.00 GiB!
    CHECK(!metal_elastic_vision_skip_cushion_calc(
        old_ext, new_ext, true, true, true, kMetalVmPressureNormal, 6232 * MiB,
        /*elastic_uma=*/true, /*swap_growing=*/false, comp_limit, total_16g));
    const size_t ret_ok = metal_elastic_vision_return_bytes_calc(
        old_ext, new_ext, true, true, true, kMetalVmPressureNormal, 6232 * MiB,
        true, pre_wired, post_wired, /*elastic_uma=*/true, /*swap_growing=*/false, comp_limit, total_16g);
    CHECK(ret_ok == old_ext);
    // Note: pre_wired (5,176 MiB) + comp_limit (5,734 MiB) = 10,910 MiB > 65% (10,649 MiB) so test both:
    //   4a) eff_wired + comp > 65% still pauses growth!
    const MetalResizeCacheActionResult r_wc_over =
        metal_evaluate_resize_cache_action_calc(make_resize_in(kMetalVmPressureNormal, comp_limit, post_wired, ret_ok));
    CHECK(r_wc_over.action == MetalMindAction::None && std::strcmp(r_wc_over.reason, "vm-pressure") == 0);
    //   4b) eff_wired (4,800 MiB) + comp_limit (5,734 MiB) = 10,534 MiB <= 65% -> grows with 256 MiB cushion!
    const MetalResizeCacheActionResult r_norm =
        metal_evaluate_resize_cache_action_calc(
            make_resize_in(kMetalVmPressureNormal, comp_limit, 4800 * MiB + old_ext, ret_ok));
    CHECK(r_norm.action == MetalMindAction::Grow);
    CHECK(r_norm.cap_clamped);
    CHECK(r_norm.target_bytes == cap_target - kMetalRefillCushionBytes);
    CHECK(used_non_cache + r_norm.target_bytes <= cap16 - kMetalRefillCushionBytes);
    CHECK(used_non_cache + r_norm.target_bytes < kMetalElastic16GbMaxFootprintBytes);
    CHECK(std::strcmp(r_norm.reason, "vram-resize-vision-return") == 0);
    //   4c) Without returned_ext credit, stale post_wired (6,200) + comp_ok (4,800) = 11,000 > 65% pauses,
    //       whereas with returned_ext = 1,024 MiB, eff_wired (5,176) + comp_ok (4,800) = 9,976 <= 65% succeeds!
    const MetalResizeCacheActionResult r_no_credit =
        metal_evaluate_resize_cache_action_calc(make_resize_in(kMetalVmPressureNormal, comp_ok, post_wired, 0));
    CHECK(r_no_credit.action == MetalMindAction::None && std::strcmp(r_no_credit.reason, "vm-pressure") == 0);
    const MetalResizeCacheActionResult r_with_credit =
        metal_evaluate_resize_cache_action_calc(make_resize_in(kMetalVmPressureNormal, comp_ok, post_wired, ret_ok));
    CHECK(r_with_credit.action == MetalMindAction::Grow &&
          r_with_credit.target_bytes == cap_target - kMetalRefillCushionBytes);

    // 5. High live phys_footprint bound:
    //    5a) phys_footprint = 8,800 MiB (held = 4,600, used_non_cache = 4,200 -> cap_target = 4,811):
    //        cap_with_cushion = max(4,600, 4,811 - 256) = 4,600 == held -> no-op (zero overshoot past 9.00 GiB!).
    {
        MetalResizeCacheActionInput fp_hi = make_resize_in(kMetalVmPressureNormal, comp_ok, pre_wired, 0);
        const size_t fp_non_cache =
            metal_used_non_cache_calc(size_t(4600 + 3000) * MiB, size_t(4600) * MiB, size_t(197) * MiB,
                                      size_t(8800) * MiB, /*elastic_uma=*/true);
        CHECK(fp_non_cache == size_t(4200) * MiB);
        fp_hi.held_cache_bytes = size_t(4600) * MiB;
        fp_hi.elastic_cap_target_bytes = cap16 - fp_non_cache; // 4,811 MiB
        fp_hi.raw_target_bytes = size_t(4811) * MiB;
        const MetalResizeCacheActionResult r_hi = metal_evaluate_resize_cache_action_calc(fp_hi);
        CHECK(r_hi.action == MetalMindAction::None && r_hi.target_bytes == fp_hi.held_cache_bytes);
        CHECK(fp_non_cache + r_hi.target_bytes < kMetalElastic16GbMaxFootprintBytes);
    }
    //    5b) phys_footprint already > 9.00 GiB (9,400 MiB, held = 4,600, used_non_cache = 4,800 -> cap_target = 4,211):
    //        MUST shrink back under the elastic 55% / 9.00 GiB ceiling!
    {
        MetalResizeCacheActionInput fp_over = make_resize_in(kMetalVmPressureNormal, comp_ok, pre_wired, 0);
        fp_over.held_cache_bytes = size_t(4600) * MiB;
        fp_over.elastic_cap_target_bytes = cap16 - size_t(4800) * MiB; // 4,211 MiB
        fp_over.raw_target_bytes = size_t(5000) * MiB;
        const MetalResizeCacheActionResult r_over = metal_evaluate_resize_cache_action_calc(fp_over);
        CHECK(r_over.action == MetalMindAction::Shrink && r_over.cap_clamped &&
              r_over.target_bytes == cap16 - size_t(4800) * MiB);
        CHECK(size_t(4800) * MiB + r_over.target_bytes <= kMetalElastic16GbMaxFootprintBytes);
    }

    // 6. Vision enter (new_ext > old_ext) under elastic_uma MUST NEVER reverse-grow when target > held,
    //    while still shrinking normally when target < held.
    {
        MetalResizeCacheActionInput enter = make_resize_in(kMetalVmPressureNormal, comp_ok, pre_wired, 0);
        enter.old_ext_bytes = 0;
        enter.new_ext_bytes = old_ext;
        enter.vision_return = false;
        enter.held_cache_bytes = size_t(4200) * MiB;
        enter.elastic_cap_target_bytes = (cap16 - old_ext) - used_non_cache; // 4,793 MiB > held
        enter.raw_target_bytes = enter.elastic_cap_target_bytes - kMetalRefillCushionBytes;
        const MetalResizeCacheActionResult r_enter_hold = metal_evaluate_resize_cache_action_calc(enter);
        CHECK(r_enter_hold.action == MetalMindAction::None &&
              r_enter_hold.target_bytes == enter.held_cache_bytes &&
              std::strcmp(r_enter_hold.reason, "vram-resize-ext-increase") == 0);

        enter.held_cache_bytes = size_t(5200) * MiB; // exceeds reduced cap_target (4,793 MiB) -> must shrink!
        enter.raw_target_bytes = enter.elastic_cap_target_bytes;
        const MetalResizeCacheActionResult r_enter_shrink = metal_evaluate_resize_cache_action_calc(enter);
        CHECK(r_enter_shrink.action == MetalMindAction::Shrink &&
              r_enter_shrink.target_bytes == enter.elastic_cap_target_bytes);
    }

    // 7. elastic_uma == false preserves legacy behavior identically (skip_cushion == true at WARN + calm swap).
    CHECK(metal_elastic_vision_skip_cushion_calc(
        old_ext, new_ext, true, true, true, kMetalVmPressureWarn, 6232 * MiB, /*elastic_uma=*/false));
    CHECK(metal_elastic_vision_return_bytes_calc(
              old_ext, new_ext, true, true, true, kMetalVmPressureWarn, 6232 * MiB,
              true, pre_wired, post_wired, /*elastic_uma=*/false) == old_ext);
}

// Seam #2: high static historical swap during vision_return on both 64 GiB (36 GiB static swap)
// and 16 GiB (5.5 GiB and 13 GiB static swap). Under elastic_uma == true, vision_return decouples
// static swap_used_bytes and gates on live NORMAL pressure, comp <= 35%, !swap_growing, and wired budget;
// under elastic_uma == false, the legacy static swap ceiling gate stays byte-identical.
void test_elastic_uma_seam2_vision_return_high_static_swap_decoupled() {
    constexpr size_t ext_1g = size_t(1024) * MiB;

    // 1. 64 GiB tier with 36 GiB static swap, file_backed = 2 GiB (< 4 GiB reserve), reclaimable = 16.5 GiB,
    //    pressure = NORMAL, comp = 8 GiB (12.5% <= 35%), !swap_growing, lagging post-exit wired = 34 GiB
    //    (wired + comp = 42 GiB > 65% = 41.6 GiB; pre-vision wired = 33 GiB -> returned_ext = 1 GiB -> 41 GiB <= 65%).
    {
        constexpr uint64_t total_64g = 64 * GiB;
        constexpr uint64_t static_swap_36g = 36 * GiB;
        constexpr uint64_t pre_wired_64g = 33 * GiB;
        constexpr uint64_t post_wired_64g = 34 * GiB;
        constexpr uint64_t comp_64g = 8 * GiB;
        constexpr uint64_t file_backed = 2 * GiB;
        constexpr uint64_t reclaimable = uint64_t(16896) * MiB;
        const MetalVmSample vm_64g{
            post_wired_64g, comp_64g, reclaimable, static_swap_36g, true, kMetalVmPressureNormal, 50 * MiB};

        // Legacy (elastic_uma == false): is_small == false and swap >= 12 GiB -> 0 credit, file-backed clamped.
        CHECK(!metal_elastic_vision_skip_cushion_calc(
            ext_1g, 0, /*is_small=*/false, true, true, kMetalVmPressureNormal, static_swap_36g, false));
        CHECK(metal_elastic_vision_return_bytes_calc(
                  ext_1g, 0, /*is_small=*/false, true, true, kMetalVmPressureNormal, static_swap_36g,
                  true, pre_wired_64g, post_wired_64g, false) == 0);
        const auto legacy_avail = metal_small_ram_avail_from_vm_calc(
            file_backed, total_64g, post_wired_64g, reclaimable, comp_64g, static_swap_36g,
            kMetalVmPressureNormal, /*elastic_uma=*/false);
        CHECK(legacy_avail.has_value() && *legacy_avail == file_backed);

        // Elastic UMA (elastic_uma == true): decouples 36 GiB static swap across all tiers (including 64 GiB),
        // credits 1 GiB lagging wired pages, recovers 17.5 GiB host avail, and allows vision_return growth cleanly!
        CHECK(!metal_elastic_vision_skip_cushion_calc(
            ext_1g, 0, /*is_small=*/false, true, true, kMetalVmPressureNormal, static_swap_36g,
            /*elastic_uma=*/true, /*swap_growing=*/false, comp_64g, total_64g));
        const size_t ret_64g = metal_elastic_vision_return_bytes_calc(
            ext_1g, 0, /*is_small=*/false, true, true, kMetalVmPressureNormal, static_swap_36g,
            true, pre_wired_64g, post_wired_64g, /*elastic_uma=*/true, /*swap_growing=*/false, comp_64g, total_64g);
        CHECK(ret_64g == ext_1g);
        const MetalPendingFreeSnapshot snap_64g = metal_compose_pending_free_snapshot(
            MetalPendingFreeSnapshot{}, ret_64g, /*pageable_freed_bytes=*/0, file_backed, vm_64g);
        const auto avail_64g = metal_avail_with_pending_free_calc(
            file_backed, total_64g, total_64g, vm_64g, /*use_small_ram_vm=*/true, snap_64g, /*elastic_uma=*/true);
        CHECK(avail_64g.has_value() && *avail_64g == reclaimable + ext_1g);

        MetalResizeCacheActionInput in_64g{};
        in_64g.old_ext_bytes = ext_1g;
        in_64g.new_ext_bytes = 0;
        in_64g.vision_return = true;
        in_64g.elastic_uma = true;
        in_64g.total_ram_bytes = total_64g;
        in_64g.vm = vm_64g;
        in_64g.swap_growing = false;
        in_64g.severe_swap_thrash = false;
        in_64g.returned_ext_bytes = ret_64g;
        in_64g.held_cache_bytes = 20 * GiB;
        in_64g.raw_target_bytes = 21 * GiB - kMetalRefillCushionBytes;
        in_64g.elastic_cap_target_bytes = SIZE_MAX;
        const MetalResizeCacheActionResult r_64g = metal_evaluate_resize_cache_action_calc(in_64g);
        CHECK(r_64g.action == MetalMindAction::Grow);
        CHECK(r_64g.target_bytes == in_64g.raw_target_bytes);
        CHECK(std::strcmp(r_64g.reason, "vram-resize-vision-return") == 0);
    }

    // 2. 16 GiB tier with static swap = 5.5 GiB and 13 GiB (>= legacy 12 GiB calm ceiling),
    //    pressure = NORMAL, comp = 4,600 MiB (28.1% <= 35%), !swap_growing.
    {
        constexpr uint64_t total_16g = 16 * GiB;
        constexpr uint64_t pre_wired_16g = 5000 * MiB;
        constexpr uint64_t post_wired_16g = 6024 * MiB; // +1,024 MiB lag -> wired+comp = 10,624 <= 65%
        constexpr uint64_t comp_16g = 4600 * MiB;
        constexpr size_t used_non_cache = size_t(3200) * MiB;
        constexpr size_t held_16g = size_t(5000) * MiB;
        const size_t cap16 = metal_small_ram_cap_for_calc(total_16g, 13 * GiB, false, kMetalVmPressureNormal, false, true);
        const size_t cap_target = cap16 - used_non_cache; // 5,811 MiB

        // Legacy (elastic_uma == false) at 13 GiB static swap rejects vision_return strictly via static swap gate!
        CHECK(!metal_elastic_vision_skip_cushion_calc(
            ext_1g, 0, /*is_small=*/true, true, true, kMetalVmPressureNormal, 13 * GiB, /*elastic_uma=*/false));
        CHECK(metal_elastic_vision_return_bytes_calc(
                  ext_1g, 0, /*is_small=*/true, true, true, kMetalVmPressureNormal, 13 * GiB,
                  true, pre_wired_16g, post_wired_16g, /*elastic_uma=*/false) == 0);

        // Elastic UMA (elastic_uma == true) succeeds cleanly at BOTH 5.5 GiB and 13 GiB static swap!
        for (uint64_t static_swap : {uint64_t(5632) * MiB, 13 * GiB}) {
            const size_t ret_16g = metal_elastic_vision_return_bytes_calc(
                ext_1g, 0, /*is_small=*/true, true, true, kMetalVmPressureNormal, static_swap,
                true, pre_wired_16g, post_wired_16g, /*elastic_uma=*/true, /*swap_growing=*/false,
                comp_16g, total_16g);
            CHECK(ret_16g == ext_1g);
            const MetalVmSample vm_16g{
                post_wired_16g, comp_16g, 3500 * MiB, static_swap, true, kMetalVmPressureNormal, 80 * MiB};
            const MetalPendingFreeSnapshot snap_16g = metal_compose_pending_free_snapshot(
                MetalPendingFreeSnapshot{}, ret_16g, 0, 1200 * MiB, vm_16g);
            const auto avail_16g = metal_avail_with_pending_free_calc(
                1200 * MiB, total_16g, total_16g, vm_16g, /*use_small_ram_vm=*/true, snap_16g, /*elastic_uma=*/true);
            CHECK(avail_16g.has_value() && *avail_16g >= 4500 * MiB);

            MetalResizeCacheActionInput in_16g{};
            in_16g.old_ext_bytes = ext_1g;
            in_16g.new_ext_bytes = 0;
            in_16g.vision_return = true;
            in_16g.elastic_uma = true;
            in_16g.total_ram_bytes = total_16g;
            in_16g.vm = vm_16g;
            in_16g.swap_growing = false;
            in_16g.severe_swap_thrash = false;
            in_16g.returned_ext_bytes = ret_16g;
            in_16g.held_cache_bytes = held_16g;
            in_16g.raw_target_bytes = cap_target - kMetalRefillCushionBytes;
            in_16g.elastic_cap_target_bytes = cap_target;
            const MetalResizeCacheActionResult r_16g = metal_evaluate_resize_cache_action_calc(in_16g);
            CHECK(r_16g.action == MetalMindAction::Grow);
            CHECK(r_16g.target_bytes == cap_target - kMetalRefillCushionBytes);
            CHECK(used_non_cache + r_16g.target_bytes < kMetalElastic16GbMaxFootprintBytes);

            // Live swap_growing = true immediately blocks both wired credit and regrowth.
            CHECK(metal_elastic_vision_return_bytes_calc(
                      ext_1g, 0, true, true, true, kMetalVmPressureNormal, static_swap,
                      true, pre_wired_16g, post_wired_16g, /*elastic_uma=*/true, /*swap_growing=*/true,
                      comp_16g, total_16g) == 0);
            in_16g.swap_growing = true;
            in_16g.returned_ext_bytes = 0;
            const MetalResizeCacheActionResult r_sg = metal_evaluate_resize_cache_action_calc(in_16g);
            CHECK(r_sg.action == MetalMindAction::None && r_sg.target_bytes == held_16g &&
                  std::strcmp(r_sg.reason, "swap-growing") == 0);
        }
    }
}

// Seam #3: active swap_growing / severe_swap_thrash trim during resize_card_cache under elastic_uma
// and strict cooldown invariant (kMetalGrowShrinkCooldownMs armed ONLY on actual cap transition).
void test_elastic_uma_seam3_swap_thrash_trim_and_cooldown_invariant() {
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr size_t used_non_cache = size_t(3194) * MiB;
    const size_t base_cap =
        metal_small_ram_cap_for_calc(total_16g, 6 * GiB, false, kMetalVmPressureNormal, false, true);
    CHECK((base_cap >> 20) == 9011);

    // 1. metal_swap_activity_calc detects mild swapout jump (+64 MiB), window creep (+160 MiB),
    //    severe jump (+200 MiB), and severe window (+300 MiB) consistently under elastic_uma.
    const MetalVmSample vm_mild_jump{5000 * MiB, 3000 * MiB, 6000 * MiB, 6 * GiB, true, kMetalVmPressureNormal, 164 * MiB};
    const MetalSwapActivity act_mild =
        metal_swap_activity_calc(vm_mild_jump, 6 * GiB, 6 * GiB, 100 * MiB, 100 * MiB, /*elastic_uma=*/true);
    CHECK(act_mild.swap_growing && !act_mild.severe_swap_thrash);

    const MetalVmSample vm_creep{5000 * MiB, 3000 * MiB, 6000 * MiB, 6 * GiB, true, kMetalVmPressureNormal, 260 * MiB};
    const MetalSwapActivity act_creep =
        metal_swap_activity_calc(vm_creep, 6 * GiB, 6 * GiB, 250 * MiB, 100 * MiB, /*elastic_uma=*/true);
    CHECK(act_creep.swap_growing && !act_creep.severe_swap_thrash);

    const MetalVmSample vm_sev_jump{5000 * MiB, 3000 * MiB, 6000 * MiB, 6 * GiB, true, kMetalVmPressureNormal, 300 * MiB};
    const MetalSwapActivity act_sev_jump =
        metal_swap_activity_calc(vm_sev_jump, 6 * GiB, 6 * GiB, 100 * MiB, 100 * MiB, /*elastic_uma=*/true);
    CHECK(act_sev_jump.swap_growing && act_sev_jump.severe_swap_thrash);

    const MetalVmSample vm_sev_win{5000 * MiB, 3000 * MiB, 6000 * MiB, 6 * GiB, true, kMetalVmPressureNormal, 400 * MiB};
    const MetalSwapActivity act_sev_win =
        metal_swap_activity_calc(vm_sev_win, 6 * GiB, 6 * GiB, 390 * MiB, 100 * MiB, /*elastic_uma=*/true);
    CHECK(act_sev_win.swap_growing && act_sev_win.severe_swap_thrash);

    // Calm static 13 GiB swap with 0 swapout delta -> NOT swap_growing and NOT severe_swap_thrash under elastic_uma
    // (whereas elastic_uma == false marks severe_swap_thrash = true at >= 12 GiB calm ceiling).
    const MetalVmSample vm_calm_13g{5000 * MiB, 3000 * MiB, 6000 * MiB, 13 * GiB, true, kMetalVmPressureNormal, 100 * MiB};
    const MetalSwapActivity act_calm_on =
        metal_swap_activity_calc(vm_calm_13g, 13 * GiB, 13 * GiB, 100 * MiB, 100 * MiB, /*elastic_uma=*/true);
    CHECK(!act_calm_on.swap_growing && !act_calm_on.severe_swap_thrash);
    const MetalSwapActivity act_calm_off =
        metal_swap_activity_calc(vm_calm_13g, 13 * GiB, 13 * GiB, 100 * MiB, 100 * MiB, /*elastic_uma=*/false);
    CHECK(!act_calm_off.swap_growing && act_calm_off.severe_swap_thrash);

    // 2. Active swap_growing trims small_cap by 768 MiB (9,011 -> 8,243 MiB) and severe_swap_thrash by 2 GiB
    //    (9,011 -> 6,963 MiB, even if severe_swap_thrash is passed with swap_growing == false).
    const size_t cap_mild = metal_small_ram_cap_for_calc(
        total_16g, 6 * GiB, act_mild.swap_growing, kMetalVmPressureNormal, act_mild.severe_swap_thrash, true);
    CHECK(cap_mild == base_cap - size_t(kMetalElasticMildSwapTrimBytes));
    const size_t cap_sev = metal_small_ram_cap_for_calc(
        total_16g, 6 * GiB, act_sev_jump.swap_growing, kMetalVmPressureNormal, act_sev_jump.severe_swap_thrash, true);
    CHECK(cap_sev == base_cap - size_t(2) * GiB);
    const size_t cap_sev_only = metal_small_ram_cap_for_calc(
        total_16g, 6 * GiB, /*swap_growing=*/false, kMetalVmPressureNormal, /*severe_swap_thrash=*/true, true);
    CHECK(cap_sev_only == base_cap - size_t(2) * GiB);

    // 3. During resize_card_cache under active mild swap_growing:
    //    3a) held (4,500 MiB) < trimmed_cap_target (5,049 MiB): MUST NOT expand! Cooldown MUST stay None.
    const size_t mild_cap_target = cap_mild - used_non_cache; // 5,049 MiB
    {
        MetalResizeCacheActionInput in{};
        in.old_ext_bytes = size_t(1024) * MiB;
        in.new_ext_bytes = 0;
        in.vision_return = true;
        in.elastic_uma = true;
        in.total_ram_bytes = total_16g;
        in.vm = vm_mild_jump;
        in.swap_growing = act_mild.swap_growing;
        in.severe_swap_thrash = act_mild.severe_swap_thrash;
        in.held_cache_bytes = size_t(4500) * MiB;
        in.raw_target_bytes = base_cap - used_non_cache; // simulate untrimmed raw target
        in.elastic_cap_target_bytes = mild_cap_target;
        const MetalResizeCacheActionResult r = metal_evaluate_resize_cache_action_calc(in);
        CHECK(r.action == MetalMindAction::None && r.target_bytes == in.held_cache_bytes &&
              std::strcmp(r.reason, "swap-growing") == 0);
        CHECK(metal_cache_cooldown_update_calc(
                  r.action, in.held_cache_bytes, in.held_cache_bytes, 4500, 4500) ==
              MetalCacheCooldownUpdate::None);
    }
    //    3b) held (6,200 MiB) > trimmed_cap_target (5,049 MiB): MUST shrink to trimmed cap (5,049 MiB),
    //        arming ArmShrinkCooldown (NOT ArmGrowCooldown).
    {
        MetalResizeCacheActionInput in{};
        in.old_ext_bytes = size_t(1024) * MiB;
        in.new_ext_bytes = 0;
        in.vision_return = true;
        in.elastic_uma = true;
        in.total_ram_bytes = total_16g;
        in.vm = vm_mild_jump;
        in.swap_growing = act_mild.swap_growing;
        in.severe_swap_thrash = act_mild.severe_swap_thrash;
        in.held_cache_bytes = size_t(6200) * MiB;
        in.raw_target_bytes = base_cap - used_non_cache;
        in.elastic_cap_target_bytes = mild_cap_target;
        const MetalResizeCacheActionResult r = metal_evaluate_resize_cache_action_calc(in);
        CHECK(r.action == MetalMindAction::Shrink && r.cap_clamped && r.target_bytes == mild_cap_target &&
              std::strcmp(r.reason, "vram-resize-cap-trim") == 0);
        CHECK(metal_cache_cooldown_update_calc(
                  r.action, in.held_cache_bytes, r.target_bytes, 5500, 5200) ==
              MetalCacheCooldownUpdate::ArmShrinkCooldown);
    }

    // 4. Severe swap thrash during resize_card_cache: trimmed cap = 6,963 - 3,194 = 3,769 MiB.
    const size_t sev_cap_target = cap_sev - used_non_cache; // 3,769 MiB
    {
        MetalResizeCacheActionInput in{};
        in.old_ext_bytes = size_t(1024) * MiB;
        in.new_ext_bytes = 0;
        in.vision_return = true;
        in.elastic_uma = true;
        in.total_ram_bytes = total_16g;
        in.vm = vm_sev_jump;
        in.swap_growing = act_sev_jump.swap_growing;
        in.severe_swap_thrash = act_sev_jump.severe_swap_thrash;
        in.held_cache_bytes = size_t(5356) * MiB;
        in.raw_target_bytes = base_cap - used_non_cache;
        in.elastic_cap_target_bytes = sev_cap_target;
        const MetalResizeCacheActionResult r_sh = metal_evaluate_resize_cache_action_calc(in);
        CHECK(r_sh.action == MetalMindAction::Shrink && r_sh.cap_clamped && r_sh.target_bytes == sev_cap_target);

        // When held is already below trimmed cap (3,200 MiB < 3,769 MiB), MUST pause growth (zero expansion).
        in.held_cache_bytes = size_t(3200) * MiB;
        const MetalResizeCacheActionResult r_no = metal_evaluate_resize_cache_action_calc(in);
        CHECK(r_no.action == MetalMindAction::None && r_no.target_bytes == in.held_cache_bytes &&
              std::strcmp(r_no.reason, "swap-growing") == 0);
        CHECK(metal_cache_cooldown_update_calc(
                  r_no.action, in.held_cache_bytes, in.held_cache_bytes, 3600, 3600) ==
              MetalCacheCooldownUpdate::None);
    }

    // 5. Complete cooldown transition matrix (metal_cache_cooldown_update_calc):
    //    - Paused / no-op -> None (never arms 45s kMetalGrowShrinkCooldownMs!)
    CHECK(metal_cache_cooldown_update_calc(MetalMindAction::None, 5000 * MiB, 5000 * MiB, 4500, 4500) ==
          MetalCacheCooldownUpdate::None);
    CHECK(metal_cache_cooldown_update_calc(MetalMindAction::None, 5000 * MiB, 5000 * MiB, 4500, 4510) ==
          MetalCacheCooldownUpdate::None);
    //    - Planned Grow with 0 byte & 0 expert change (e.g. all_cached()) -> None
    CHECK(metal_cache_cooldown_update_calc(MetalMindAction::Grow, 5000 * MiB, 5000 * MiB, 4500, 4500) ==
          MetalCacheCooldownUpdate::None);
    //    - Planned Shrink with 0 byte change (slab granularity / planar skip) -> None
    CHECK(metal_cache_cooldown_update_calc(MetalMindAction::Shrink, 5000 * MiB, 5000 * MiB, 4500, 4500) ==
          MetalCacheCooldownUpdate::None);
    //    - Planned Grow with actual byte increase -> ArmGrowCooldown
    CHECK(metal_cache_cooldown_update_calc(MetalMindAction::Grow, 5000 * MiB, 5500 * MiB, 4500, 4900) ==
          MetalCacheCooldownUpdate::ArmGrowCooldown);
    //    - Planned Grow with recycled-slot expert increase (same slab bytes, more experts) -> ArmGrowCooldown
    CHECK(metal_cache_cooldown_update_calc(MetalMindAction::Grow, 5000 * MiB, 5000 * MiB, 4500, 4600) ==
          MetalCacheCooldownUpdate::ArmGrowCooldown);
    //    - Planned Shrink with actual byte decrease -> ArmShrinkCooldown
    CHECK(metal_cache_cooldown_update_calc(MetalMindAction::Shrink, 5000 * MiB, 4200 * MiB, 4500, 3800) ==
          MetalCacheCooldownUpdate::ArmShrinkCooldown);

    // 6. Legacy (elastic_uma == false) resize action stays 100% pass-through byte-identical.
    {
        MetalResizeCacheActionInput leg{};
        leg.elastic_uma = false;
        leg.held_cache_bytes = size_t(5000) * MiB;
        leg.raw_target_bytes = size_t(6000) * MiB;
        const MetalResizeCacheActionResult rg = metal_evaluate_resize_cache_action_calc(leg);
        CHECK(rg.action == MetalMindAction::Grow && rg.target_bytes == size_t(6000) * MiB && !rg.cap_clamped);
        leg.raw_target_bytes = size_t(4000) * MiB;
        const MetalResizeCacheActionResult rs = metal_evaluate_resize_cache_action_calc(leg);
        CHECK(rs.action == MetalMindAction::Shrink && rs.target_bytes == size_t(4000) * MiB && !rs.cap_clamped);
        leg.raw_target_bytes = size_t(5000) * MiB;
        const MetalResizeCacheActionResult rn = metal_evaluate_resize_cache_action_calc(leg);
        CHECK(rn.action == MetalMindAction::None && rn.target_bytes == size_t(5000) * MiB);
    }

    // 7. P2 #4: When metal_compute_target_cache_bytes() already pre-clamped raw_target_bytes to
    //    elastic_cap_target_bytes (equal, not strictly greater), cap_clamped MUST still report true
    //    and shrinking MUST report reason "vram-resize-cap-trim".
    {
        MetalResizeCacheActionInput pre_clamped{};
        pre_clamped.old_ext_bytes = size_t(1024) * MiB;
        pre_clamped.new_ext_bytes = 0;
        pre_clamped.vision_return = true;
        pre_clamped.elastic_uma = true;
        pre_clamped.total_ram_bytes = total_16g;
        pre_clamped.vm = vm_mild_jump;
        pre_clamped.swap_growing = true;
        pre_clamped.held_cache_bytes = size_t(6200) * MiB;
        pre_clamped.raw_target_bytes = mild_cap_target;          // already pre-clamped by compute_target
        pre_clamped.elastic_cap_target_bytes = mild_cap_target;
        const MetalResizeCacheActionResult r_pc = metal_evaluate_resize_cache_action_calc(pre_clamped);
        CHECK(r_pc.action == MetalMindAction::Shrink && r_pc.cap_clamped &&
              r_pc.target_bytes == mild_cap_target &&
              std::strcmp(r_pc.reason, "vram-resize-cap-trim") == 0);

        // Calm pre-clamped grow also reports cap_clamped == true.
        const size_t calm_cap_target = base_cap - used_non_cache;
        const size_t calm_cushioned = calm_cap_target - kMetalRefillCushionBytes;
        MetalResizeCacheActionInput calm_pc{};
        calm_pc.old_ext_bytes = size_t(1024) * MiB;
        calm_pc.new_ext_bytes = 0;
        calm_pc.vision_return = true;
        calm_pc.elastic_uma = true;
        calm_pc.total_ram_bytes = total_16g;
        calm_pc.vm = {4800 * MiB, 3000 * MiB, 6000 * MiB, 6 * GiB, true, kMetalVmPressureNormal, 100 * MiB};
        calm_pc.held_cache_bytes = size_t(5000) * MiB;
        calm_pc.raw_target_bytes = calm_cushioned;               // already pre-clamped + cushioned
        calm_pc.elastic_cap_target_bytes = calm_cap_target;
        const MetalResizeCacheActionResult r_cg = metal_evaluate_resize_cache_action_calc(calm_pc);
        CHECK(r_cg.action == MetalMindAction::Grow && r_cg.cap_clamped &&
              r_cg.target_bytes == calm_cushioned &&
              std::strcmp(r_cg.reason, "vram-resize-vision-return") == 0);
    }

    // 8. P2 #3: Shared metal_elastic_grow_allowed_calc() used by metal_cover() transient refill.
    {
        const MetalVmSample ok_vm{4800 * MiB, 3000 * MiB, 6000 * MiB, 6 * GiB, true, kMetalVmPressureNormal, 100 * MiB};
        CHECK(metal_elastic_grow_allowed_calc(ok_vm, total_16g, false, false, 0));
        // WARN blocks transient refill.
        MetalVmSample warn_vm = ok_vm;
        warn_vm.pressure_level = kMetalVmPressureWarn;
        CHECK(!metal_elastic_grow_allowed_calc(warn_vm, total_16g, false, false, 0));
        // Compressor > 35% blocks transient refill.
        MetalVmSample comp_vm = ok_vm;
        comp_vm.compressor_bytes = (total_16g / 100) * 36;
        CHECK(!metal_elastic_grow_allowed_calc(comp_vm, total_16g, false, false, 0));
        // Active swap_growing / severe_swap_thrash blocks transient refill.
        CHECK(!metal_elastic_grow_allowed_calc(ok_vm, total_16g, true, false, 0));
        CHECK(!metal_elastic_grow_allowed_calc(ok_vm, total_16g, false, true, 0));
        // Credited net_wired_freed brings lagging wired+comp <= 65% to allow calm transient refill.
        MetalVmSample lag_vm = ok_vm;
        lag_vm.wired_bytes = 7800 * MiB; // 7800 + 3000 = 10800 > 65% (10649 MiB)
        CHECK(!metal_elastic_grow_allowed_calc(lag_vm, total_16g, false, false, 0));
        CHECK(metal_elastic_grow_allowed_calc(lag_vm, total_16g, false, false, size_t(512) * MiB));
    }
}

// P1 #1: End-to-end verification that decoupling returned_ext lagging-wired credit from the Grow-pause
// guard prevents spurious Shrink when vision exits under WARN (or compressor > 35%) on BOTH 16 GiB and 64 GiB,
// while still keeping Grow paused at held with zero cooldown mutation.
void test_elastic_uma_p1_decoupled_returned_ext_prevents_spurious_shrink_under_warn() {
    constexpr size_t ext_1g = size_t(1024) * MiB;

    // 1. 16 GiB under WARN (2) and lagging post-vision wired + comp > 65%:
    //    wired = 6,200 MiB (pre-vision 5,176 MiB, +1,024 MiB lag), comp = 4,800 MiB (29.3%),
    //    file_backed = 800 MiB (< host_reserve 1,536 MiB), reclaimable = 3,200 MiB, held = 5,250 MiB.
    {
        constexpr uint64_t total_16g = 16 * GiB;
        constexpr size_t hres16 = size_t(1536) * MiB;
        constexpr size_t held = size_t(5250) * MiB;
        constexpr size_t used_non_cache = size_t(3194) * MiB;
        constexpr uint64_t file_backed = 800 * MiB;
        constexpr uint64_t pre_wired = 5176 * MiB;
        const MetalVmSample warn_vm{6200 * MiB, 4800 * MiB, 3200 * MiB, 6232 * MiB, true, kMetalVmPressureWarn, 100 * MiB};
        const size_t cap16 = metal_small_ram_cap_for_calc(total_16g, warn_vm.swap_used_bytes, false, kMetalVmPressureWarn, false, true);
        const size_t cap_target = cap16 - used_non_cache; // 5,817 MiB

        // Baseline (old coupled bug: returned_ext = 0): avail collapses to file_backed (800 MiB) ->
        // host_target = 800 + 5,250 - 1,536 = 4,514 MiB < held (5,250 MiB) -> spurious 736 MiB Shrink!
        const auto avail_bug = metal_small_ram_avail_from_vm_calc(
            file_backed, total_16g, warn_vm.wired_bytes, warn_vm.reclaimable_bytes,
            warn_vm.compressor_bytes, warn_vm.swap_used_bytes, warn_vm.pressure_level, /*elastic_uma=*/true);
        CHECK(avail_bug.has_value() && *avail_bug == file_backed);
        const size_t host_target_bug = size_t(*avail_bug) + held - hres16; // 4,514 MiB
        CHECK(host_target_bug == held - size_t(736) * MiB);
        MetalResizeCacheActionInput bug_in{};
        bug_in.old_ext_bytes = ext_1g;
        bug_in.new_ext_bytes = 0;
        bug_in.vision_return = true;
        bug_in.elastic_uma = true;
        bug_in.total_ram_bytes = total_16g;
        bug_in.vm = warn_vm;
        bug_in.held_cache_bytes = held;
        bug_in.raw_target_bytes = std::min(host_target_bug, cap_target);
        bug_in.elastic_cap_target_bytes = cap_target;
        const MetalResizeCacheActionResult r_bug = metal_evaluate_resize_cache_action_calc(bug_in);
        CHECK(r_bug.action == MetalMindAction::Shrink && r_bug.target_bytes == host_target_bug);

        // Fixed (decoupled returned_ext = 1,024 MiB under WARN): pending-free drops eff_wired to 5,176 MiB
        // (eff_wired + comp = 9,976 <= 65%) -> avail recovers to 4,224 MiB -> host_target = 7,938 MiB ->
        // raw_target = cap_target - 256 = 5,561 MiB > held -> Grow paused under WARN -> Action::None at held!
        const size_t ret_16g = metal_elastic_vision_return_bytes_calc(
            ext_1g, 0, /*is_small=*/true, /*vision_return=*/true, warn_vm.valid,
            warn_vm.pressure_level, warn_vm.swap_used_bytes, /*has_pre=*/true, pre_wired, warn_vm.wired_bytes,
            /*elastic_uma=*/true, /*swap_growing=*/false, warn_vm.compressor_bytes, total_16g);
        CHECK(ret_16g == ext_1g);
        const MetalPendingFreeSnapshot snap_16g = metal_compose_pending_free_snapshot(
            MetalPendingFreeSnapshot{}, ret_16g, /*pageable_freed_bytes=*/0, file_backed, warn_vm);
        const auto avail_fix = metal_avail_with_pending_free_calc(
            file_backed, total_16g, total_16g, warn_vm, /*use_small_ram_vm=*/true, snap_16g, /*elastic_uma=*/true);
        CHECK(avail_fix.has_value() && *avail_fix == 4224 * MiB);
        const size_t host_target_fix = size_t(*avail_fix) + held - hres16; // 7,938 MiB
        const size_t raw_target_fix = metal_apply_refill_cushion_calc(
            std::min(host_target_fix, cap_target), held, SIZE_MAX, /*force_refill_cushion=*/true,
            /*skip_refill_cushion=*/false);
        CHECK(raw_target_fix == cap_target - kMetalRefillCushionBytes && raw_target_fix > held);

        MetalResizeCacheActionInput fix_in = bug_in;
        fix_in.returned_ext_bytes = ret_16g;
        fix_in.raw_target_bytes = raw_target_fix;
        const MetalResizeCacheActionResult r_fix = metal_evaluate_resize_cache_action_calc(fix_in);
        CHECK(r_fix.action == MetalMindAction::None && r_fix.target_bytes == held &&
              std::strcmp(r_fix.reason, "vm-pressure") == 0);
        CHECK(metal_cache_cooldown_update_calc(r_fix.action, held, held, 4727, 4727) ==
              MetalCacheCooldownUpdate::None);

        // Same 16 GiB end-to-end check under NORMAL pressure + compressor == 36% (> 35%):
        // wired = 5,200 (pre 4,176, +1,024 lag), comp = 5,898 (36%) -> 11,098 > 65%, after credit 10,074 <= 65%.
        const uint64_t comp_36 = (total_16g / 100) * 36 + ((total_16g % 100) * 36) / 100;
        const MetalVmSample comp_vm{5200 * MiB, comp_36, 3200 * MiB, 6232 * MiB, true, kMetalVmPressureNormal, 100 * MiB};
        const size_t ret_comp = metal_elastic_vision_return_bytes_calc(
            ext_1g, 0, true, true, comp_vm.valid, comp_vm.pressure_level, comp_vm.swap_used_bytes,
            true, 4176 * MiB, comp_vm.wired_bytes, /*elastic_uma=*/true, /*swap_growing=*/false,
            comp_vm.compressor_bytes, total_16g);
        CHECK(ret_comp == ext_1g);
        const MetalPendingFreeSnapshot snap_comp = metal_compose_pending_free_snapshot(
            MetalPendingFreeSnapshot{}, ret_comp, 0, file_backed, comp_vm);
        const auto avail_comp = metal_avail_with_pending_free_calc(
            file_backed, total_16g, total_16g, comp_vm, /*use_small_ram_vm=*/true, snap_comp, /*elastic_uma=*/true);
        CHECK(avail_comp.has_value() && *avail_comp == 4224 * MiB);
        const size_t raw_comp = metal_apply_refill_cushion_calc(
            std::min(size_t(*avail_comp) + held - hres16, cap_target), held, SIZE_MAX, true, false);
        MetalResizeCacheActionInput comp_in = fix_in;
        comp_in.vm = comp_vm;
        comp_in.returned_ext_bytes = ret_comp;
        comp_in.raw_target_bytes = raw_comp;
        const MetalResizeCacheActionResult r_comp = metal_evaluate_resize_cache_action_calc(comp_in);
        CHECK(r_comp.action == MetalMindAction::None && r_comp.target_bytes == held &&
              std::strcmp(r_comp.reason, "vm-pressure") == 0);
    }

    // 2. 64 GiB under WARN (2) with 36 GiB static swap and lagging post-vision wired + comp > 65%:
    //    wired = 34 GiB (pre 33 GiB, +1 GiB lag), comp = 8 GiB -> 42 GiB > 65% (41.6 GiB),
    //    file_backed = 2 GiB (< 4 GiB reserve), reclaimable = 16.5 GiB, held = 20 GiB.
    {
        constexpr uint64_t total_64g = 64 * GiB;
        constexpr size_t hres64 = kMetalHostReserveBytes; // 4 GiB
        constexpr size_t held_64g = 20 * GiB;
        constexpr uint64_t file_backed = 2 * GiB;
        constexpr uint64_t reclaimable = uint64_t(16896) * MiB;
        const MetalVmSample warn_64g{34 * GiB, 8 * GiB, reclaimable, 36 * GiB, true, kMetalVmPressureWarn, 50 * MiB};

        // Without returned_ext: avail collapses to 2 GiB -> host_target = 18 GiB < 20 GiB -> spurious 2 GiB Shrink!
        const auto avail_bug_64 = metal_small_ram_avail_from_vm_calc(
            file_backed, total_64g, warn_64g.wired_bytes, warn_64g.reclaimable_bytes,
            warn_64g.compressor_bytes, warn_64g.swap_used_bytes, warn_64g.pressure_level, /*elastic_uma=*/true);
        CHECK(avail_bug_64.has_value() && *avail_bug_64 == file_backed);
        CHECK(size_t(*avail_bug_64) + held_64g - hres64 == held_64g - 2 * GiB);

        // With decoupled returned_ext = 1 GiB under WARN: avail recovers to 17.5 GiB -> host_target = 33.5 GiB ->
        // Grow paused under WARN -> Action::None at held_64g (ZERO spurious 2 GiB Shrink, ZERO unsafe Grow!).
        const size_t ret_64g = metal_elastic_vision_return_bytes_calc(
            ext_1g, 0, /*is_small=*/false, /*vision_return=*/true, warn_64g.valid,
            warn_64g.pressure_level, warn_64g.swap_used_bytes, /*has_pre=*/true, 33 * GiB, warn_64g.wired_bytes,
            /*elastic_uma=*/true, /*swap_growing=*/false, warn_64g.compressor_bytes, total_64g);
        CHECK(ret_64g == ext_1g);
        const MetalPendingFreeSnapshot snap_64g = metal_compose_pending_free_snapshot(
            MetalPendingFreeSnapshot{}, ret_64g, 0, file_backed, warn_64g);
        const auto avail_fix_64 = metal_avail_with_pending_free_calc(
            file_backed, total_64g, total_64g, warn_64g, /*use_small_ram_vm=*/true, snap_64g, /*elastic_uma=*/true);
        CHECK(avail_fix_64.has_value() && *avail_fix_64 == reclaimable + ext_1g);
        const size_t host_target_64 = size_t(*avail_fix_64) + held_64g - hres64;
        const size_t raw_64 = metal_apply_refill_cushion_calc(
            std::min(host_target_64, size_t(21 * GiB)), held_64g, SIZE_MAX, true, false);
        CHECK(raw_64 > held_64g);

        MetalResizeCacheActionInput in_64g{};
        in_64g.old_ext_bytes = ext_1g;
        in_64g.new_ext_bytes = 0;
        in_64g.vision_return = true;
        in_64g.elastic_uma = true;
        in_64g.total_ram_bytes = total_64g;
        in_64g.vm = warn_64g;
        in_64g.returned_ext_bytes = ret_64g;
        in_64g.held_cache_bytes = held_64g;
        in_64g.raw_target_bytes = raw_64;
        in_64g.elastic_cap_target_bytes = SIZE_MAX;
        const MetalResizeCacheActionResult r_64g = metal_evaluate_resize_cache_action_calc(in_64g);
        CHECK(r_64g.action == MetalMindAction::None && r_64g.target_bytes == held_64g &&
              std::strcmp(r_64g.reason, "vm-pressure") == 0);
        CHECK(metal_cache_cooldown_update_calc(r_64g.action, held_64g, held_64g, 9000, 9000) ==
              MetalCacheCooldownUpdate::None);
    }
}

// P1 #2: Under STRATA_METAL_ELASTIC_UMA=1, ri_phys_footprint counts in-process Conversations C++ heap
// snapshots against cap_room; metal_kv_growth_reclaim_plan() must include min(cap_need, phys_untracked_excess)
// in host_cache_target so Conversations eviction runs instead of shrinking experts to 0 and throwing KvFull,
// while keeping elastic_uma == false byte-identical (host_cache_target == 0 when avail_need == 0).
void test_elastic_uma_p1_kv_growth_reclaim_plan_conversations_phys_excess() {
    constexpr uint64_t total_16g = 16 * GiB;
    const size_t hres16 = metal_host_reserve_for_ram_calc(total_16g);

    // 1. Exact 16 GiB Conversations 2,800 MiB untracked excess scenario:
    //    metal_allocated = 6,500 MiB, host_own = 500 MiB (tracked = 7,000 MiB), ri_phys_footprint = 9,800 MiB
    //    -> phys_untracked_excess = 2,800 MiB; peak = 400 MiB, cap_room = 30 MiB (cap_need = 370 MiB), avail_need = 0.
    constexpr size_t metal_alloc = size_t(6500) * MiB;
    constexpr size_t host_own = size_t(500) * MiB;
    constexpr size_t phys_fp = size_t(9800) * MiB;
    const size_t excess_on = metal_phys_untracked_excess_calc(metal_alloc, host_own, phys_fp, /*elastic_uma=*/true);
    const size_t excess_off = metal_phys_untracked_excess_calc(metal_alloc, host_own, phys_fp, /*elastic_uma=*/false);
    CHECK(excess_on == size_t(2800) * MiB);
    CHECK(excess_off == 0);
    // Phys <= tracked or phys == 0 -> 0 excess.
    CHECK(metal_phys_untracked_excess_calc(metal_alloc, host_own, size_t(7000) * MiB, true) == 0);
    CHECK(metal_phys_untracked_excess_calc(metal_alloc, host_own, size_t(6000) * MiB, true) == 0);
    CHECK(metal_phys_untracked_excess_calc(metal_alloc, host_own, 0, true) == 0);

    constexpr size_t peak = size_t(400) * MiB;
    constexpr size_t vram_room = size_t(5000) * MiB;
    constexpr uint64_t avail = 6000 * MiB; // avail_need == 0
    constexpr size_t cap_room = size_t(30) * MiB; // cap_need == 370 MiB

    // elastic_uma == true: host_cache_target == 370 MiB (Conversations evicted cleanly!).
    const MetalKvGrowthReclaimPlan plan_on =
        metal_kv_growth_reclaim_plan(peak, vram_room, avail, hres16, cap_room, excess_on);
    CHECK(plan_on.host_cache_target == size_t(370) * MiB);
    CHECK(plan_on.engine_scratch_target == size_t(370) * MiB);
    CHECK(plan_on.scratch_target_after_host_cache(0) == size_t(370) * MiB);
    CHECK(plan_on.scratch_target_after_host_cache(size_t(150) * MiB) == size_t(220) * MiB);
    CHECK(plan_on.scratch_target_after_host_cache(size_t(370) * MiB) == 0);
    CHECK(plan_on.scratch_target_after_host_cache(size_t(400) * MiB) == 0);

    // elastic_uma == false (excess == 0 / default 5-arg call): host_cache_target == 0 (byte-identical!).
    const MetalKvGrowthReclaimPlan plan_off =
        metal_kv_growth_reclaim_plan(peak, vram_room, avail, hres16, cap_room, excess_off);
    const MetalKvGrowthReclaimPlan plan_def =
        metal_kv_growth_reclaim_plan(peak, vram_room, avail, hres16, cap_room);
    CHECK(plan_off.host_cache_target == 0 && plan_def.host_cache_target == 0);
    CHECK(plan_off.engine_scratch_target == size_t(370) * MiB);
    CHECK(plan_off.scratch_target_after_host_cache(0) == size_t(370) * MiB);

    // 2. Partial excess (200 MiB < cap_need 370 MiB): Conversations can cover at most 200 MiB of cap_need;
    //    the remaining 170 MiB still goes to engine scratch even if Conversations frees > 200 MiB.
    const MetalKvGrowthReclaimPlan plan_partial =
        metal_kv_growth_reclaim_plan(peak, vram_room, avail, hres16, cap_room, size_t(200) * MiB);
    CHECK(plan_partial.host_cache_target == size_t(200) * MiB);
    CHECK(plan_partial.engine_scratch_target == size_t(370) * MiB);
    CHECK(plan_partial.scratch_target_after_host_cache(0) == size_t(370) * MiB);
    CHECK(plan_partial.scratch_target_after_host_cache(size_t(100) * MiB) == size_t(270) * MiB);
    CHECK(plan_partial.scratch_target_after_host_cache(size_t(250) * MiB) == size_t(170) * MiB);

    // 3. Combined vram_need (250 MiB) + cap_need (370 MiB) + excess (500 MiB):
    //    evicting 400 MiB of Conversations clears cap_need, yet vram_need (250 MiB) stays untouched!
    const MetalKvGrowthReclaimPlan plan_vram =
        metal_kv_growth_reclaim_plan(peak, /*vram_room=*/size_t(150) * MiB, avail, hres16, cap_room, size_t(500) * MiB);
    CHECK(plan_vram.host_cache_target == size_t(370) * MiB);
    CHECK(plan_vram.scratch_target_after_host_cache(size_t(400) * MiB) == size_t(250) * MiB);
}

}  // namespace

int main() {
    test_24gib_elastic_vision_full_lifecycle();
    test_pending_free_partial_and_full_reclaim();
    test_16gib_and_above_24gib_host_reserve_rules();
    test_24gib_m4_oscillation_replay();
    test_grow_headroom_and_damped_step();
    test_small_ram_never_bypasses_2sample_confirmation();
    test_grow_shrink_cooldown_and_oom_invariants();
    test_mid_gen_vs_request_boundary_separation();
    test_max_cache_bytes_clamps_grow_and_shrink();
    test_pending_free_snapshot_composition_and_host_reclaim();
    test_kv_growth_reclaim_plan();
    test_end_read_reclaim_policy();
    test_end_read_swap_reclaim_policy();
    test_dq_store_release_tier_gate();
    test_elastic_vision_return_and_refill_cushion();
    test_elastic_uma_default_off_byte_identical();
    test_elastic_uma_64gib_replay();
    test_elastic_uma_16gib_and_18_to_24gib_tier();
    test_elastic_uma_perturbation_and_anti_sawtooth_replay();
    test_elastic_uma_end_read_reclaim_high_static_swap();
    test_elastic_uma_review_fixes();
    test_elastic_uma_warn_and_compressor_grow_pause();
    test_elastic_uma_seam1_vision_return_warn_comp_and_footprint_cap();
    test_elastic_uma_seam2_vision_return_high_static_swap_decoupled();
    test_elastic_uma_seam3_swap_thrash_trim_and_cooldown_invariant();
    test_elastic_uma_p1_decoupled_returned_ext_prevents_spurious_shrink_under_warn();
    test_elastic_uma_p1_kv_growth_reclaim_plan_conversations_phys_excess();
    std::printf("poly_metal_balanced_budget_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
